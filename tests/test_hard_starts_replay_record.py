"""Run HS's reader (docs/experiments/2026-12-22-hard-starts-replay.md) on a synthetic run directory: the difference and its
interval, every outcome, the harm guards before them, and one planted failure for each check that makes the run INVALID. Numpy only."""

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

import numpy as np
import pytest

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
              mean: float = 0.0) -> None:
        margin = self.margin + np.concatenate([np.full(MISTAKES, mistakes), np.full(SOUNDS, sound)])
        np.savez(self.scores / f"{name}.npz", better=0.4 + margin / 2, other=0.4 - margin / 2, ce=self.loss + loss,
                 nll=self.loss + value, q=np.full(self.loss.size, 2 * mean))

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
    assert got["reference_reported_only"]["Stockfish"] == {"better_move": pytest.approx(0.55), "wrong_move": pytest.approx(0.35)}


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
    ({"mean": -0.006}, "mean_value"), ({"sound": 0.046}, "sound_overshoot")])
def test_each_guard_comes_before_the_gain(tool: Any, tmp_path: Path, change: dict[str, float], name: str) -> None:
    run = Run(tool, tmp_path, GAIN)
    run.group("S", **change)
    got = run.read()
    assert (got["verdict"], got["guards_broken"]) == ("HARM", [name])


def test_lower_losses_and_small_moves_break_no_guard(tool: Any, tmp_path: Path) -> None:
    run = Run(tool, tmp_path, GAIN)
    run.group("S", loss=-0.02, value=-0.02, mean=0.004, sound=0.044)  # a correction, to just above Stockfish's own margin
    assert run.read()["guards_broken"] == []
    run.group("P", sound=0.060)  # what P does at sound moves is no fault of S
    assert run.read()["guards_broken"] == []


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
    first = [{"men": 30, "sf": 0.50}, {"men": 30, "sf": 0.51}, {"men": 10, "sf": 0.50}, {"men": 15, "sf": 0.50}]
    second = [{"men": 25, "sf": 0.52, "n": 0}, {"men": 24, "sf": 0.60, "n": 1}, {"men": 9, "sf": 0.80, "n": 2}]
    pairs, distance = tool.match(first, second, "sf", 0.15, np.random.default_rng(0))
    assert [(a["sf"], b["n"]) for a, b in pairs] == [(0.50, 0), (0.51, 1)]  # the third is too far, the fourth has no phase mate
    assert distance == [pytest.approx(0.02), pytest.approx(0.09)]


def test_the_record_states_the_tools_constants(tool: Any) -> None:
    text = (RECORDS / f"{SLUG}.md").read_text()
    plan = tool.REGISTERED
    assert f"at least +{plan['point']:.3f}" in text
    assert f"below +{plan['point']:.3f}" in text
    assert "2.306" in text
    assert tool.QUANTILE == 2.306
    assert tuple(plan["seeds"]) == tool.REPEATS == SEEDS
    assert plan["guards"] == {"policy_loss": 0.0075, "value_loss": 0.0075, "mean_value": 0.005, "sound_overshoot": 0.010}
    assert text.count("reaches +0.0075 nats") == 2
    assert "reaches ±0.005" in text
    assert "reaches +0.010 above Stockfish's own" in text
    assert plan["generations"] == list(range(436, 448))
    assert "generations 436 to 447" in text
    assert plan["deciding"]["generations"] == list(range(428, 434))
    assert "generations 428 to 433" in text
    for seed in (*plan["seeds"].values(), plan["play_seed"]):
        assert str(seed) in text
    for word in ("INVALID", "HARM", "CARRIES OVER", "DOES NOT", "UNRESOLVED"):
        assert f"**{word}**" in text
