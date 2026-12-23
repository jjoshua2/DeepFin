"""Run HS's reader (docs/experiments/2026-12-22-hard-starts-replay.md) on a synthetic run directory: the difference and its
interval, every outcome, the harm guards before them, and one planted failure for each check that makes the run INVALID. Then
the choice of the start games and the way into the training rows."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from collections.abc import Callable
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.simple_rl.common import is_holdout_game

RECORDS = Path(__file__).resolve().parents[1] / "docs/experiments"
SLUG = "2026-12-22-hard-starts-replay"
WINDOWS = 12
MISTAKES = SOUNDS = 300
GAMES, PLIES = 200, 5  # ordinary held-out games, rows a game
SEEDS = ("1", "2", "3", "4", "5")


def _gain(mean: float, spread: float) -> dict[str, float]:
    """The shift of every run's margin: S around ``mean``, P around zero; the first two seeds lie apart."""
    off = {"1": 1.0, "2": -1.0}
    return {f"{group}_{r}": level + off.get(r, 0.0) * apart for r in SEEDS for group, level, apart in (("S", mean, spread), ("P", 0.0, 0.001))}


GAIN = _gain(0.030, 0.001)


def _load(name: str, path: Path) -> Any:
    loader = SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.fixture
def tool(monkeypatch: pytest.MonkeyPatch) -> Any:
    borrowed = RECORDS / "source/2026-12-21-grow-12-blocks-replay/gr_tool.py.txt"
    module = _load("hs_tool", RECORDS / "source" / SLUG / "hs_tool.py.txt")
    assert hashlib.sha256(borrowed.read_bytes()).hexdigest() == module.GR_SHA256  # main still holds the file it borrows from
    gr = _load("gr_tool", borrowed)
    vars(gr)["BOOT"] = 1000  # the interval's sampling error needs no more here
    monkeypatch.setitem(sys.modules, "gr_tool", gr)
    return module


def _edit(path: Path, change: Callable[[Any], None]) -> None:
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


class Run:
    """The files that the reader opens, as a finished run leaves them."""

    def __init__(self, tool: Any, bank: Path, gain: dict[str, float]) -> None:
        self.tool, self.bank, self.scores = tool, bank, bank / "run" / "scores"
        self.scores.mkdir(parents=True)
        (bank / "inputs").mkdir()
        rng = np.random.default_rng(0)
        deciding = bank / "inputs" / "deciding.jsonl"
        deciding.write_text("".join(json.dumps({"id": f"{kind}{i}", "kind": kind, "game": i, "sf_better": 0.55, "sf_other": other}) + "\n"
                                    for kind, n, other in (("mistake", MISTAKES, 0.35), ("sound", SOUNDS, 0.545)) for i in range(n)))
        digest = hashlib.sha256(deciding.read_bytes()).hexdigest()
        (bank / "inputs" / "plan.json").write_text(json.dumps({**tool.REGISTERED, "files": {"deciding.jsonl": digest}}))
        self.margin = np.concatenate([rng.normal(-0.02, 0.07, MISTAKES), np.full(SOUNDS, -0.030)])  # Stockfish: +0.005
        self.loss = rng.normal(1.2, 0.5, GAMES * PLIES)
        np.savez(self.scores / "rows.npz", generation=np.full(GAMES * PLIES, 440), has_policy=np.ones(GAMES * PLIES, dtype=bool),
                 game_id=np.repeat(np.arange(GAMES), PLIES))
        np.savez(self.scores / "visited.npz", book=np.repeat([1, 2], 40), game_id=np.arange(80), sf=np.repeat([0.6, 0.5], 40))
        self.score("start", loss=0.03)
        self.score("F447")
        (self.scores / "checks.json").write_text(json.dumps({"S_1_w12": {
            "policy_ce": 1.2, "loop_policy_ce": 1.2, "value_nll": 0.8, "loop_value_nll": 0.8}}))
        for arm, value in gain.items():
            for window in tool.REGISTERED["score_windows"]:
                self.score(f"{arm}_w{window:02d}", mistakes=value)
            for window in range(1, WINDOWS + 1):
                order = np.random.default_rng([int(arm[-1]), window]).permutation(30)
                self.serve(arm, window, order + (np.arange(30) >= 15)[order] * (7 if arm[0] == "S" else 3))
                (self.train(arm, window) / "manifest.json").write_text(json.dumps({"summary": {
                    "updates": 260, "optimizer_continued": window > 1, "heldout_before": {"policy_ce": 1.25, "value_nll": 0.82}}}))
            (bank / "run" / arm / "arm.json").write_text(json.dumps({"windows": [{"updates": 260}] * WINDOWS}))
            (bank / "run" / arm / "run" / "presentation_ledger.json").write_text(json.dumps({"generations": {
                str(k): {"holdout_presented": 0} for k in range(1, WINDOWS + 1)}}))

    def score(self, name: str, mistakes: float = 0.0, sound: float = 0.0, loss: float = 0.0, value: float = 0.0,
              mean: float = 0.0, shrink: float = 1.0) -> None:
        margin = self.margin * shrink + np.concatenate([np.full(MISTAKES, mistakes), np.full(SOUNDS, sound)])
        np.savez(self.scores / f"{name}.npz", better=0.4 + margin / 2, other=0.4 - margin / 2, visited=np.repeat([0.45, 0.42] if name[0] == "S" else [0.40, 0.41], 40),
                 ce=self.loss + loss, nll=self.loss + value, q=np.full(self.loss.size, 2 * mean))

    def group(self, group: str, **values: float) -> None:
        for r in SEEDS:
            self.score(f"{group}_{r}_w12", mistakes=GAIN[f"{group}_{r}"], **values)

    def train(self, arm: str, window: int) -> Path:
        path = self.bank / "run" / arm / "run" / f"gen_{window:04d}" / "train"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def serve(self, arm: str, window: int, rows: np.ndarray) -> None:
        np.savez(self.train(arm, window) / "presented.npz", gen=np.full(rows.size, window), row=rows)

    def summary(self, arm: str, window: int, **values: Any) -> None:
        _edit(self.train(arm, window) / "manifest.json", lambda m: m["summary"].update(values))

    def read(self) -> dict[str, Any]:
        out = self.bank / "run" / "decision.json"
        self.tool.cmd_read(self.tool.argparse.Namespace(bank=str(self.bank), out=str(out)))
        return json.loads(out.read_text())


def test_the_difference_its_interval_and_the_word_for_a_clear_gain(tool: Any, tmp_path: Path) -> None:
    got = Run(tool, tmp_path, GAIN).read()
    d = got["deciding"]
    assert (got["problems"], got["registered_plan"], got["guards_broken"], got["verdict"]) == ([], True, [], "CARRIES OVER")
    assert d["difference"] == pytest.approx(0.030, abs=1e-9)
    assert d["run_scatter"] == pytest.approx(0.001 / math.sqrt(2), abs=1e-9)
    assert d["half_width"] == pytest.approx(math.hypot(1.96 * d["sampling_standard_error"], 2.306 * d["run_scatter"] * math.sqrt(2 / 5)))
    assert (d["n"], d["games"]) == (MISTAKES, MISTAKES)
    assert got["by_window"]["12"]["sound_margin"]["difference"] == pytest.approx(0.0, abs=1e-9)
    assert got["reference_reported_only"]["Stockfish"] == {
        "better_move": pytest.approx(0.55), "wrong_move": pytest.approx(0.35), "value_at_S_starts": pytest.approx(0.6), "value_at_P_starts": pytest.approx(0.5)}
    assert got["reference_reported_only"]["start"]["value_at_S_starts"] == pytest.approx(0.40)
    assert got["by_window"]["12"]["value_at_S_starts"]["difference"] == pytest.approx(0.05)
    assert got["by_window"]["12"]["value_at_P_starts"]["difference"] == pytest.approx(0.01)


@pytest.mark.parametrize(("gain", "word"), [
    (_gain(0.012, 0.001), "CARRIES OVER"),
    (_gain(0.030, 0.050), "UNRESOLVED"),  # as large a gain as the clear one, but the runs disagree
    (_gain(0.009, 0.002), "UNRESOLVED"),  # above zero, below the point, and still able to be more
    (_gain(0.0, 0.001), "DOES NOT"),
    (_gain(-0.030, 0.001), "DOES NOT")])
def test_the_other_words(tool: Any, tmp_path: Path, gain: dict[str, float], word: str) -> None:
    assert Run(tool, tmp_path, gain).read()["verdict"] == word


@pytest.mark.parametrize(("low", "high", "word"), [
    (0.001, 0.019, "CARRIES OVER"), (0.0, 0.020, "UNRESOLVED"), (0.001, 0.0189, "UNRESOLVED"), (-0.030, 0.010, "UNRESOLVED"),
    (-0.030, 0.0099, "DOES NOT"), (0.001, 0.0099, "DOES NOT")])
def test_the_rule_at_its_edges(tool: Any, low: float, high: float, word: str) -> None:
    d = {"low": low, "high": high, "difference": (low + high) / 2}
    assert tool.verdict(d, [], tool.REGISTERED["point"]) == word
    assert tool.verdict(d, ["value_loss"], tool.REGISTERED["point"]) == "HARM"


@pytest.mark.parametrize(("change", "name"), [
    ({"loss": 0.008}, "policy_loss"), ({"value": 0.008}, "value_loss"), ({"mean": 0.006}, "mean_value"),
    ({"mean": -0.006}, "mean_value"), ({"sound": 0.076}, "sound_distance"), ({"sound": -0.006}, "sound_distance")])
def test_each_guard_comes_before_the_gain(tool: Any, tmp_path: Path, change: dict[str, float], name: str) -> None:
    run = Run(tool, tmp_path, GAIN)
    run.group("S", **change)
    got = run.read()
    assert (got["verdict"], got["guards_broken"]) == ("HARM", [name])


def test_lower_losses_and_small_moves_break_no_guard(tool: Any, tmp_path: Path) -> None:
    run = Run(tool, tmp_path, GAIN)
    run.group("S", loss=-0.02, value=-0.02, mean=0.004, sound=0.070)  # past Stockfish's margin, by as much as it lay below
    assert run.read()["guards_broken"] == []
    run.group("P", sound=0.060)  # what P does at sound moves is no fault of S
    assert run.read()["guards_broken"] == []


def test_a_gain_that_changes_no_order_is_named_a_change_of_calibration(tool: Any, tmp_path: Path) -> None:
    run = Run(tool, tmp_path, GAIN)
    clear = run.read()
    assert (clear["verdict"], clear["only_calibration_shown"]) == ("CARRIES OVER", False)
    for r in SEEDS:
        run.score(f"S_{r}_w12", shrink=0.1)
    got = run.read()
    assert got["by_window"]["12"]["order_right"]["difference"] == pytest.approx(0.0, abs=1e-9)
    assert (got["verdict"], got["only_calibration_shown"]) == ("CARRIES OVER", True)


def _one_order(run: Run) -> None:
    for arm in ("S_2", "P_2"):
        for window in range(1, WINDOWS + 1):
            run.serve(arm, window, np.random.default_rng([1, window]).permutation(30))


@pytest.mark.parametrize(("plant", "problem"), [
    (lambda run: (run.train("S_1", 7) / "manifest.json").unlink(), "S_1: window 7 is not sealed"),
    (lambda run: run.summary("P_2", 5, updates=259), "P_2: window 5 made 259 updates, not the planned number"),
    (lambda run: (run.summary("P_2", 5, updates=259), _edit(run.bank / "run" / "P_2" / "arm.json", lambda a: a["windows"].__setitem__(
        4, {"updates": 259}))), "the arms did not make equal updates"),
    (lambda run: run.summary("S_3", 3, optimizer_continued=False), "S_3: window 3 did not carry the optimizer as planned"),
    (lambda run: _edit(run.bank / "run" / "P_1" / "run" / "presentation_ledger.json",
                       lambda x: x["generations"]["4"].update(holdout_presented=1)), "P_1: a held-out row was presented"),
    (lambda run: run.summary("S_2", 1, heldout_before={"policy_ce": 1.252, "value_nll": 0.82}),
     "S_2 did not start at the held-out loss of S_1"),
    (lambda run: run.serve("S_2", 6, np.arange(30)), "seed 2: the two groups did not fill the same places in the same order"),
    (_one_order, "two seeds served the rows in one order"),
    (lambda run: _edit(run.scores / "checks.json", lambda c: c["S_1_w12"].update(policy_ce=1.5)),
     "S_1_w12: this scorer and the loop's own held-out reading differ"),
    (lambda run: run.group("P", loss=0.016), "the placebo group did not learn as the main line did"),
    (lambda run: (run.bank / "inputs" / "deciding.jsonl").open("a").write("\n"), "deciding.jsonl does not match plan.json")])
def test_each_failed_check_makes_the_run_invalid_and_hides_the_difference(
        tool: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str], plant: Callable[[Run], Any], problem: str) -> None:
    run = Run(tool, tmp_path, GAIN)
    plant(run)
    got = run.read()
    assert got["verdict"] == "INVALID"
    assert problem in got["problems"]
    assert not {"deciding", "by_window", "guards_broken"} & set(got)
    assert capsys.readouterr().out.startswith("INVALID: no reading")


def test_places_are_ranks_so_other_games_in_one_shard_keep_the_order(tool: Any, tmp_path: Path) -> None:
    gen = np.array([1, 2, 1, 2, 1])
    np.savez(tmp_path / "presented.npz", gen=gen, row=np.array([5, 3, 9, 8, 7]))
    first = tool.place_digest(tmp_path)
    np.savez(tmp_path / "presented.npz", gen=gen, row=np.array([0, 1, 2, 2, 1]))
    assert tool.place_digest(tmp_path) == first
    np.savez(tmp_path / "presented.npz", gen=gen, row=np.array([1, 1, 2, 2, 0]))
    assert tool.place_digest(tmp_path) != first


def test_each_game_serves_one_purpose(tool: Any) -> None:
    games: set[tuple[int, int]] = set()
    for name, generation, first, count in tool.wanted(tool.REGISTERED):
        mine = {(generation, i) for i in range(first, first + count)}
        assert not mine & games, name
        assert first + count <= 3840
        games |= mine


def test_matching_takes_the_nearest_unused_position_of_the_same_phase(tool: Any) -> None:
    first = [{"men": 30, "sf": 0.50}, {"men": 30, "sf": 0.51}, {"men": 10, "sf": 0.20}, {"men": 15, "sf": 0.50}]
    second = [{"men": 25, "sf": 0.52, "n": 0}, {"men": 24, "sf": 0.60, "n": 1}, {"men": 9, "sf": 0.50, "n": 2}]
    pairs, distance = tool.match(first, second, "sf", 0.15, np.random.default_rng(0))
    assert [(a["sf"], b["n"]) for a, b in pairs] == [(0.50, 0), (0.51, 1)]  # the third is too far, the fourth has no phase mate
    assert distance == [pytest.approx(0.02), pytest.approx(0.09)]


def test_the_replaced_shard_goes_round_all_six(tool: Any) -> None:
    out = [tool.replaced_shard(g, 6) for g in tool.REGISTERED["generations"]]
    assert sorted(out) == sorted([*range(6), *range(6)])


OPENING = f"{chess.STARTING_FEN} | "


def _picks() -> list[dict[str, Any]]:
    """One mistake and one sound move after each of twelve first moves, each from a game of its own."""
    picks = []
    for i, first in enumerate(("e2e4", "d2d4", "c2c4", "g1f3", "b1c3", "g2g3", "b2b3", "f2f4", "a2a3", "h2h3", "d2d3", "e2e3")):
        picks += [{"id": f"{kind}{i}", "kind": kind, "line": f"{OPENING}{first} {reply}", "game_id": 2 * i + k, "sf": 0.5 + i / 1000, "men": 32,
                   "ply": 1} for k, (kind, reply) in enumerate((("mistake", "e7e5"), ("sound", "d7d5")))]
    return picks


def _starts(tool: Any, picks: list[dict[str, Any]], raw: dict[str, float], **given: Any) -> list[dict[str, Any]]:
    """The list made from these picks; the net rates every start 0.3 unless ``raw`` says otherwise."""
    def value(lines: list[str]) -> np.ndarray:
        return np.asarray([raw.get(line, 0.3) for line in lines])

    rows, _ = tool.choose_starts(tool.REGISTERED, 436, [{"picks": picks}], given.get("deciding", []), given.get("used", set()), value)
    return rows


def test_a_list_pairs_each_vetted_mistake_with_a_sound_move(tool: Any) -> None:
    picks = _picks()
    fine = {picks[0]["line"]: 0.401, picks[2]["line"]: 0.400}  # 0.099 and 0.101 below Stockfish
    rows = _starts(tool, picks, fine)
    s, p = ([r for r in rows if r["book"] == tool.GROUPS[group]] for group in ("S", "P"))
    assert {r["id"] for r in s} == {f"mistake{i}" for i in range(1, 12)}
    assert (len(p), {r["kind"] for r in p}) == (11, {"sound"})
    assert [r["pair"] for r in s] == [r["pair"] for r in p] == list(range(11))


def test_no_list_takes_a_game_a_position_or_a_line_that_is_spoken_for(tool: Any) -> None:
    picks = _picks()
    names = {p["id"]: p for p in picks}
    other_way = f"{OPENING}e2e4 e7e5 d2d4 d7d5"  # after its first move the board of mistake0
    deciding = [{"game": names["mistake3"]["game_id"], "line": f"{OPENING}a2a4", "better": "a7a5", "other": "a7a6"},
                {"game": 999, "line": f"{OPENING}e2e4", "better": "e7e5", "other": "c7c5"},  # after its better move: mistake0's start
                {"game": 998, "line": f"{OPENING}d2d4", "better": "g8f6", "other": "d7d5"}]  # after the move played: sound1's start
    rows = _starts(tool, [*picks, {**names["mistake5"], "id": "other", "line": other_way, "game_id": 500}], {}, deciding=deciding,
                   used={names["mistake7"]["line"]})
    ids = {r["id"] for r in rows}
    assert not {"mistake0", "mistake3", "sound1", "mistake7"} & ids
    assert {"mistake1", "mistake2", "other"} <= ids


def test_each_group_gets_the_games_of_its_own_starts_only(tool: Any) -> None:
    lines = [{"id": f"{group}{k}", "book": tool.GROUPS[group]} for k in range(30) for group in ("S", "P")]
    games: list[dict[str, Any]] = [{"opening_id": line["id"], "game_id": 1000 + k} for k, line in enumerate(lines)]
    shards = [np.repeat([g["game_id"] for g in games[k::4]], 3) for k in range(4)]
    held = {g["game_id"] for g in games if is_holdout_game(g["game_id"], 0.2)}
    assert held
    got = {group: tool.played_rows(games, shards, lines, group, 0.2) for group in tool.GROUPS}
    for group, rows in got.items():
        want = [g for g in games if g["opening_id"].startswith(group) and g["game_id"] not in held]
        assert [game["game_id"] for game, _, _ in rows] == [g["game_id"] for g in want]
        assert all(where.size == 3 and set(shards[k][where]) == {game["game_id"]} for game, k, where in rows)


def test_the_record_states_the_tools_constants(tool: Any) -> None:
    text = (RECORDS / f"{SLUG}.md").read_text()
    plan = tool.REGISTERED
    assert f"at least +{plan['point']:.3f}" in text
    assert f"below +{plan['point']:.3f}" in text
    assert "2.306" in text
    assert tool.QUANTILE == 2.306
    assert tuple(plan["seeds"]) == tool.REPEATS == SEEDS
    assert plan["guards"] == {"policy_loss": 0.0075, "value_loss": 0.0075, "mean_value": 0.005, "sound_distance": 0.005}
    assert text.count("reaches +0.0075 nats") == 2
    assert "reaches ±0.005" in text
    assert "reaches +0.005 more than F-435's" in text
    assert plan["generations"] == list(range(436, 448))
    assert "generations 436 to 447" in text
    assert plan["deciding"]["generations"] == list(range(428, 434))
    assert "generations 428 to 433" in text
    for seed in (*plan["seeds"].values(), plan["play_seed"]):
        assert str(seed) in text
    for word in ("INVALID", "HARM", "CARRIES OVER", "DOES NOT", "UNRESOLVED"):
        assert f"**{word}**" in text


def test_the_verdict_agrees_with_the_published_evidence(tool: Any) -> None:
    text = (RECORDS / f"{SLUG}.md").read_text()
    raw = (RECORDS / "source" / SLUG / "decision.json").read_bytes()
    decision, identity = json.loads(raw), json.loads((RECORDS / "source" / SLUG / "identity.json").read_text())
    files = identity["files_sha256"]
    assert files["run/decision.json"] == hashlib.sha256(raw).hexdigest()
    assert files["scripts/hs_tool.py"] == hashlib.sha256((RECORDS / "source" / SLUG / "hs_tool.py.txt").read_bytes()).hexdigest()
    for digest in (files["inputs/deciding.jsonl"], *identity["lists_sha256"].values()):
        assert f"`{digest}`" in text  # the table of the frozen inputs, written before the run

    got, d = decision["by_window"]["12"], decision["deciding"]
    assert decision["registered_plan"] is True
    assert decision["problems"] == decision["guards_broken"] == tool.guards_broken(got, tool.REGISTERED["guards"]) == []
    assert decision["verdict"] == tool.verdict(d, [], tool.REGISTERED["point"]) == "DOES NOT"
    assert f"**{decision['verdict']}:**" in text

    def number(x: float, digits: int = 4) -> str:
        return f"{x:+.{digits}f}".replace("-", "\N{MINUS SIGN}")

    def interval(r: dict[str, Any], scale: int = 1, digits: int = 4) -> str:
        return f"{number(scale * r['difference'], digits)} [{number(scale * r['low'], digits)}, {number(scale * r['high'], digits)}]"

    readings = {name: r for name, r in got.items() if name not in ("sound_distance", "order_right")}
    assert len(readings) == 9
    for name, r in readings.items():
        assert interval(r) in text, name
    assert interval(got["order_right"], 100, 1) in text
    assert f"S − F-435 | {number(got['sound_distance']['difference'])} |" in text
    for group, runs in d["by_run"].items():
        assert f"| {group} | " + " | ".join(number(x) for x in runs) + " |" in text
    mixes = identity["mixes"]
    assert f"{mixes['S']['start_games']:,} games in S and {mixes['P']['start_games']:,} in P" in text
    assert mixes["S"]["start_rows"] == mixes["S"]["places"] == mixes["P"]["start_rows"] == mixes["P"]["places"]
    assert {arm: run["updates"] for arm, run in identity["arms"].items()} == decision["updates_per_arm"]
