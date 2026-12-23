"""Run BN's reader (docs/experiments/2026-12-23-bigger-net-stage1.md) on a synthetic run directory: the cost and the lines that follow
from it, every outcome of the rule, whether a match is owed, and one planted failure for each check that makes the run INVALID."""

from __future__ import annotations

import argparse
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

SOURCE = Path(__file__).resolve().parents[1] / "docs/experiments/source"
ROWS, GAMES, UPDATES = 1200, 300, 300
GUMBEL = {"c_scale": 1.0, "c_visit": 50.0, "topk": 16, "policy_temp": 1.0, "repetition_draw": "in_tree_twofold", "q_spread_floor": 2.0, "full_tree": True}
SEARCH = {"shape": "training", "source": "x", "gumbel": GUMBEL, "vloss_weight": 1, "target_batch": 0, "tree_reuse": "cold"}
PANEL = {"draw_rule": "threefold", "max_plies": 600, "ours": {
    "search_shape": "training", "sims": 256, "temperature": 0.1, "eval_max_batch": 4096, "syzygy": "tb", "gumbel_add_noise": False, "search": SEARCH,
    "gumbel_spec": "c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold,q_spread_floor=2.0"}}


def _load(name: str, path: Path) -> Any:
    loader = SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.fixture
def bn(monkeypatch: pytest.MonkeyPatch) -> Any:
    gr = _load("gr_tool", SOURCE / "2026-12-21-grow-12-blocks-replay/gr_tool.py.txt")
    vars(gr)["BOOT"] = 500
    monkeypatch.setitem(sys.modules, "gr_tool", gr)
    return _load("bn_tool", SOURCE / "2026-12-23-bigger-net-stage1/bn_tool.py.txt")


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _edit(path: Path, change: Callable[[Any], None]) -> None:
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


def _measured(searches: float, updates: float, second: float | None = None) -> dict[str, Any]:
    """One net's part of speed.json: two readings of self-play and the updates a second."""
    return {"readings": [{"searches_per_second": s, "active_seconds": 100.0} for s in (searches, second or searches)], "updates_per_second": updates}


class Run:
    """A finished run of four windows; ``lead`` is the large net's lead in policy loss, ``wins`` its won pairs of 20."""

    def __init__(self, bn: Any, root: Path, lead: float = 0.03, wins: int = 14) -> None:
        self.bn, self.run, self.inputs = bn, root / "run", root / "inputs"
        self.plan: dict[str, Any] = {**bn.REGISTERED, "generations": [1, 2, 3, 4], "deciding_generations": [3, 4], "score_windows": [1, 2, 3, 4],
                     "last_windows": 1, "match": {**bn.REGISTERED["match"], "pairs": 20}, "files": {"openings.pgn": "book"}}
        _write(self.inputs / "sources.json", [])
        _write(self.inputs / "panel_settings.json", PANEL)
        self.plan["sources_sha256"] = bn.sha(self.inputs / "sources.json")
        _write(self.inputs / "plan.json", self.plan)
        for arm in bn.ARMS:
            self._train(arm)
        rng = np.random.default_rng(1)
        game, noise = np.repeat(np.arange(GAMES), ROWS // GAMES), rng.normal(0, 0.1, ROWS)
        (self.run / "scores").mkdir()
        np.savez(self.run / "scores/rows.npz", game_id=game, generation=np.full(ROWS, 4), has_policy=np.ones(ROWS, dtype=bool))
        for name in ["line", *(f"{arm}_w{k:02d}" for arm in bn.ARMS for k in (1, 2, 3, 4))]:
            level = 1.3 if name == "line" else 1.8 - 0.1 * int(name[-1]) - (lead if name.startswith("large") else 0.0)
            np.savez(self.run / f"scores/{name}.npz", ce=level + noise, nll=0.8 + noise)
        same = {"loop_policy_ce": 1.4, "policy_ce": 1.4, "loop_value_nll": 0.8, "value_nll": 0.8}
        _write(self.run / "scores/checks.json", dict.fromkeys(bn.ARMS, same))
        speed = {"small": _measured(38000.0, 7.8), "large": _measured(20700.0, 4.5)}
        self.measure(speed["small"], speed["large"])
        self.wins = wins

    def measure(self, small: dict[str, Any], large: dict[str, Any]) -> None:
        nets = {arm: {"net_sha256": self.bn.final_net(self.run, self.plan, arm)[1], **x} for arm, x in (("small", small), ("large", large))}
        _write(self.run / "speed/speed.json", {**nets, **self.bn.cost(small, large)})

    def _train(self, arm: str) -> None:
        windows = [{"window": k, "updates": UPDATES, "lr": self.bn.rate(self.plan, k)} for k in (1, 2, 3, 4)]
        _write(self.run / arm / "arm.json", {"windows": windows})
        for w in windows:
            k, train = w["window"], self.run / arm / f"run/gen_{w['window']:04d}/train"
            train.mkdir(parents=True)
            (train / "model_avg.pt").write_text(f"{arm} {k}")
            np.savez(train / "presented.npz", gen=np.full(50, k), row=np.arange(50))
            lr = w["lr"] * min(1.0, k * UPDATES / 500)
            _write(train / "manifest.json", {"outputs": {"model_avg": {"sha256": self.bn.sha(train / "model_avg.pt")}}, "summary": {
                "updates": UPDATES, "end_step": k * UPDATES, "optimizer_continued": k > 1, "realised_lr_param_groups": [lr, lr]}})
        _write(self.run / arm / "run/presentation_ledger.json", {"generations": {"1": {"holdout_presented": 0}}})

    def play(self) -> None:
        """What the driver does: seal the lines, then play."""
        assert self.owed() == 0
        d, wins = self.run / "match/try_1", self.wins
        d.mkdir(parents=True)
        _write(d / "command.json", {"command": [], "owed_sha256": self.bn.sha(self.run / "owed.json")})
        games, pgn = [], []
        for pair in range(20):
            for white in (True, False):
                won = pair < wins if white else True   # the large net wins every game with black, so half a pair is the least
                result = "1-0" if won is white else "0-1"
                games.append({"kind": "game", "pair_id": pair, "a_is_white": white, "result": result, "score_candidate": float(won), "opening_uci": [f"m{pair}"]})
                names = ("large", "small") if white else ("small", "large")
                pgn += [f'[White "{names[0]}"]', f'[Black "{names[1]}"]', f'[Result "{result}"]']
        (d / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
        (d / "match.pgn").write_text("\n".join(pgn) + "\n")
        (d / "match.rc").write_text("0\n")
        m = self.plan["match"]
        nets = {arm: self.bn.final_net(self.run, self.plan, arm)[1] for arm in self.bn.ARMS}
        _write(d / "match.jsonl", {
            "candidate_sha256": nets["large"], "reference_sha256": nets["small"], "openings_sha256": "book", "truncated": False, "resumed_pairs": 0,
            "game_log_agrees": True, "games": 40, "pairs": 20, "sims_candidate": 256, "sims_reference": 256, "seed": m["seed"], "draw_rule": "threefold",
            "temperature": 0.1, "gumbel_add_noise": False, "search_candidate": SEARCH, "search_reference": {**SEARCH, "source": "elsewhere"},
            "max_plies": 600, "max_plies_unresolved": 0, "score": (wins + 20) / 40})

    def owed(self) -> int:
        return self.bn.cmd_owed(argparse.Namespace(run=str(self.run), inputs=str(self.inputs)))

    def read(self) -> dict[str, Any]:
        out = self.run / "decision.json"
        assert self.bn.cmd_read(argparse.Namespace(run=str(self.run), inputs=str(self.inputs), out=str(out))) == 0
        return json.loads(out.read_text())


@pytest.mark.parametrize(("t", "u", "need", "go"), [(1.5, 1.73, 68, 35), (1.6, 1.73, 77, 40), (1.84, 1.73, 96, 50), (2.0, 1.73, 108, 55), (2.2, 1.73, 122, 60), (1.05, 1.0, 7, 30)])
def test_the_lines_follow_from_the_measured_cost(bn: Any, t: float, u: float, need: float, go: float) -> None:
    c = bn.cost(_measured(38000.0, 7.8), _measured(38000.0 / t, 7.8 / u))
    assert (round(c["need_elo"]), c["go_elo"], c["stop_elo"], c["not_quiet"]) == (need, go, go - 20, [])


@pytest.mark.parametrize(("small", "large"), [
    (_measured(32000.0, 7.8), _measured(21000.0, 4.5)),            # collection slowed by other work
    (_measured(38000.0, 5.0), _measured(25000.0, 4.5)),            # training slowed by other work
    (_measured(39000.0, 7.8, 36000.0), _measured(25000.0, 4.5)),   # two readings of a net 8% apart
    (_measured(38000.0, 7.8), _measured(25000.0, 4.5, 23000.0))])
def test_on_a_busy_machine_the_lines_do_not_fall_below_the_planned_ones(bn: Any, small: dict[str, Any], large: dict[str, Any]) -> None:
    c = bn.cost(small, large)
    assert len(c["not_quiet"]) == 1
    assert (c["go_elo"], c["stop_elo"]) == (50, 30)
    assert bn.cost(_measured(32000.0, 7.8), _measured(14000.0, 4.0))["go_elo"] == 65   # they may still rise
    assert bn.cost(_measured(39000.0, 7.8, 36800.0), _measured(25000.0, 4.5))["not_quiet"] == []


def test_the_two_readings_count_by_their_time(bn: Any) -> None:
    small = {"readings": [{"searches_per_second": 40000.0, "active_seconds": 100.0}, {"searches_per_second": 38000.0, "active_seconds": 300.0}], "updates_per_second": 7.0}
    assert bn.cost(small, _measured(20000.0, 7.0))["time_per_search"] == pytest.approx(38500 / 20000)


@pytest.mark.parametrize(("point", "lead", "want"), [(None, 0.004, "STOP"), (50, 0.005, "GO ON"), (49, 0.0149, "STOP"), (49, 0.015, "GO ON"), (30, 0.05, "STOP"), (31, 0.05, "GO ON")])
def test_verdict(bn: Any, point: float | None, lead: float, want: str) -> None:
    assert bn.verdict(point, lead, 50, 30) == want


def test_a_clear_lead_goes_on_and_the_record_s_plan_is_told_apart(bn: Any, tmp_path: Path) -> None:
    r = Run(bn, tmp_path)
    r.play()
    d = r.read()
    assert (d["verdict"], d["problems"], d["registered_plan"]) == ("GO ON", [], False)
    assert d["match"]["elo"] == pytest.approx(-400 * math.log10(40 / 34 - 1))
    assert d["match"]["wins_draws_losses"] == [34, 0, 6]
    assert d["losses"]["policy_lead"][-1]["lead"] == pytest.approx(0.03)


def test_the_reading_names_a_full_machine(bn: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = Run(bn, tmp_path)
    r.play()
    r.read()
    assert "full machine" not in capsys.readouterr().out
    small, large = _measured(26000.0, 3.0), _measured(18000.0, 2.5)
    for x in (*small["readings"], *large["readings"]):
        x["load"] = [29.0, 31.0]
    busy = Run(bn, tmp_path / "busy")
    busy.measure(small, large)
    busy.play()
    assert busy.read()["speed"]["go_elo"] == 50
    assert "measured on a full machine (load 29 to 31): the ratio 1.44 is probably too low" in capsys.readouterr().out


def test_an_even_match_stops(bn: Any, tmp_path: Path) -> None:
    r = Run(bn, tmp_path, wins=1)
    r.play()
    assert r.read()["verdict"] == "STOP"


def test_without_a_lead_in_loss_no_match_is_owed(bn: Any, tmp_path: Path) -> None:
    r = Run(bn, tmp_path, lead=0.004)
    assert r.owed() == 10
    d = r.read()
    assert (d["verdict"], d["match"]) == ("STOP", None)
    with pytest.raises(SystemExit, match="no match is owed"):
        bn.cmd_match(argparse.Namespace(run=str(r.run), inputs=str(r.inputs), pin="x", device="cpu", syzygy="x"))


def _summary(arm: str, window: int, key: str, value: Any) -> Callable[[Run], None]:
    return lambda r: _edit(r.run / arm / f"run/gen_{window:04d}/train/manifest.json", lambda m: m["summary"].update({key: value}))


def _row(key: str, value: Any) -> Callable[[Run], None]:
    return lambda r: _edit(r.run / "match/try_1/match.jsonl", lambda m: m.update({key: value}))


def _speed(key: str, value: Any) -> Callable[[Run], None]:
    return lambda r: _edit(r.run / "speed/speed.json", lambda s: s.update({key: value}))


FAILURES: dict[str, tuple[Callable[[Run], object], str]] = {
    "updates": (_summary("large", 2, "updates", 299), "planned updates"),
    "optimizer": (_summary("small", 3, "optimizer_continued", False), "carry the optimizer"),
    "rate not lowered": (_summary("large", 4, "realised_lr_param_groups", [0.001, 0.001]), "ended at the rates"),
    "unsealed": (lambda r: (r.run / "small/run/gen_0002/train/manifest.json").unlink(), "not sealed"),
    "order": (lambda r: np.savez(r.run / "large/run/gen_0003/train/presented.npz", gen=np.full(50, 3), row=np.arange(50)[::-1]), "same order"),
    "held-out row": (lambda r: _write(r.run / "small/run/presentation_ledger.json", {"generations": {"1": {"holdout_presented": 1}}}), "held-out row"),
    "scorer": (lambda r: _edit(r.run / "scores/checks.json", lambda c: c["large"].update(policy_ce=1.402)), "scorer"),
    "learned": (lambda r: np.savez(r.run / "scores/small_w04.npz", ce=np.full(ROWS, 1.75), nll=np.full(ROWS, 0.8)), "did not learn"),
    "speed of another net": (_speed("small", {"net_sha256": "x", **_measured(38000.0, 7.8)}), "another net"),
    "speed the wrong way": (lambda r: r.measure(_measured(38000.0, 7.8), _measured(39000.0, 4.5)), "faster than the small one"),
    "lines edited in speed.json": (_speed("go_elo", 10), "do not follow from its readings"),
    "speed measured again after the lines": (lambda r: r.measure(_measured(38000.0, 7.8), _measured(25000.0, 4.5)), "do not come from this measurement"),
    "lines changed after the match": (lambda r: _edit(r.run / "owed.json", lambda o: o.update(go_elo=10)), "not those that were sealed"),
    "seats": (_row("candidate_sha256", "x"), "nets"),
    "book": (_row("openings_sha256", "x"), "openings"),
    "resumed": (_row("resumed_pairs", 3), "whole"),
    "searches": (_row("sims_reference", 128), "searches"),
    "noise": (_row("gumbel_add_noise", True), "rules"),
    "old Q scale": (_row("search_reference", {**SEARCH, "gumbel": {**GUMBEL, "q_spread_floor": 1e-8}}), "search_reference"),
    "other batch": (_row("search_candidate", {**SEARCH, "target_batch": 64}), "search_candidate"),
    "score": (_row("score", 0.6), "score"),
    "exit code": (lambda r: (r.run / "match/try_1/match.rc").write_text("1\n"), "exit code"),
    "PGN": (lambda r: (r.run / "match/try_1/match.pgn").write_text('[White "large"]\n[Black "small"]\n[Result "0-1"]\n'), "PGN"),
}


@pytest.mark.parametrize("name", FAILURES)
def test_every_check_makes_the_run_invalid(bn: Any, tmp_path: Path, name: str) -> None:
    r = Run(bn, tmp_path)
    r.play()
    plant, why = FAILURES[name]
    plant(r)
    d = r.read()
    assert d["verdict"] == "INVALID"
    assert any(why in p for p in d["problems"]), d["problems"]
    assert not {"match", "losses"} & set(d)   # no reading, printed or written


def test_a_repeated_opening_is_refused(bn: Any, tmp_path: Path) -> None:
    r = Run(bn, tmp_path)
    r.play()
    log = r.run / "match/try_1/games.jsonl"
    log.write_text(log.read_text().replace('"m1"', '"m0"'))
    assert "match: openings all different" in r.read()["problems"]


def test_the_lines_are_sealed_before_the_match_and_a_second_try_keeps_them(bn: Any, tmp_path: Path) -> None:
    r = Run(bn, tmp_path)
    r.play()
    sealed = (r.run / "owed.json").read_bytes()
    assert r.owed() == 0   # the driver asks again after a try that failed
    assert (r.run / "owed.json").read_bytes() == sealed
    r.measure(_measured(38000.0, 7.8), _measured(25000.0, 4.5))
    assert r.owed() == 1
    assert (r.run / "owed.json").read_bytes() == sealed


@pytest.mark.parametrize(("change", "rc"), [({}, 0), ({"max_plies_unresolved": 40}, 0), ({"resumed_pairs": 1}, 1), ({"search_candidate": {**SEARCH, "vloss_weight": 3}}, 1)])
def test_the_trial_of_the_match_uses_the_reader(bn: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, Any], rc: int) -> None:
    tiny, real = Run(bn, tmp_path / "tiny"), Run(bn, tmp_path / "real")
    tiny.play()

    def runner(cmd: list[str], d: Path, _pin: Path, _stage: str) -> int:
        assert cmd[cmd.index("--candidate") + 1].startswith(str(tiny.run / "large"))
        for f in (tiny.run / "match/try_1").iterdir():
            (d / f.name).write_bytes(f.read_bytes())
        _edit(d / "match.jsonl", lambda m: m.update(change))
        return 0

    monkeypatch.setattr(bn, "play_match", runner)
    args = argparse.Namespace(inputs=str(real.inputs), run=str(real.run), pin="x", device="cpu", syzygy="tb", tiny=str(tmp_path / "tiny"))
    assert bn.cmd_trial(args) == rc
    assert (real.run / "trial/trial.json").exists() == (rc == 0)
    monkeypatch.setattr(bn, "play_match", lambda *_: 7)
    assert bn.cmd_trial(args) == (0 if rc == 0 else 1)   # done once is done; a runner that fails is a failed trial


CHANGES = {"--cand-gumbel": "c_scale=0.1", "--ref-gumbel": "c_scale=0.1", "--sims": "100", "--temperature": "0.2", "--draw-rule": "claimable", "--max-plies": "300",
           "--syzygy": "x", "--search-shape": "play", "--eval-max-batch": "512", "--mode": "matched_time"}


def test_the_match_has_the_panel_s_settings_on_both_sides(bn: Any) -> None:
    cmd = bn.match_command(bn.REGISTERED, Path("i"), Path("p"), Path("d"), {"small": Path("s"), "large": Path("l")}, "cuda", "tb")
    assert bn.panel_differences(cmd, PANEL) == []
    for flag, value in CHANGES.items():
        other = list(cmd)
        other[cmd.index(flag) + 1] = value
        assert len(bn.panel_differences(other, PANEL)) == 1, flag
    assert bn.panel_differences([x for x in cmd if x != "--no-gumbel-noise"], PANEL) == ["the panel played without noise"]
    assert bn.panel_differences([*cmd, "--volatility", "1"], PANEL) == ["--volatility is not a setting of the panel"]


def test_self_play_keeps_the_recorded_engine_and_refuses_without_it(bn: Any, tmp_path: Path) -> None:
    engine = tmp_path / "stockfish"
    engine.write_text("#!/bin/sh\n")
    engine.chmod(0o755)
    recorded = {"games": 3840, "concurrency": 128, "collect_procs": 6, "q_spread_floor": 2.0, "book_mix": [0.95, 0.05], "resign_threshold": -0.93, "sf_path": str(engine)}
    _write(tmp_path / "line_collect_manifest.json", {"config": {"settings": recorded}})
    speed = bn.collect_settings(tmp_path, "cuda", **bn.REGISTERED["speed"])
    assert (speed.sf_path, speed.games, speed.q_spread_floor, speed.book_mix, speed.resign_threshold) == (str(engine), 1536, 2.0, (0.95, 0.05), -0.93)
    shapes = bn.collect_settings(tmp_path, "cuda", **bn.shape_change(bn.REGISTERED))
    assert (shapes.sf_path, shapes.games, shapes.max_plies, shapes.resign_threshold) == (str(engine), 768, 48, None)
    engine.unlink()
    with pytest.raises(SystemExit, match="recorded Stockfish"):
        bn.collect_settings(tmp_path, "cuda", **bn.REGISTERED["speed"])


def test_the_registered_plan(bn: Any) -> None:
    plan = bn.REGISTERED
    gens = [g for _, first, last in plan["sources"] for g in range(first, last + 1) if g not in plan["leave_out"]]
    assert len(gens) == 71 == plan["score_windows"][-1]
    assert gens[0] == 421
    assert gens[-8:] == plan["deciding_generations"]
    full = {**plan, "generations": gens}
    assert [bn.rate(full, k) for k in (1, 53, 54, 71)] == [0.001, 0.001, 0.00025, 0.00025]
    assert hashlib.sha256((SOURCE / "2026-12-21-grow-12-blocks-replay/gr_tool.py.txt").read_bytes()).hexdigest() == bn.GR_SHA256


def test_the_verdict_agrees_with_the_published_evidence(bn: Any) -> None:
    slug = "2026-12-23-bigger-net-stage1"
    text, raw = (SOURCE.parent / f"{slug}.md").read_text(), (SOURCE / slug / "decision.json").read_bytes()
    decision, identity = json.loads(raw), json.loads((SOURCE / slug / "identity.json").read_text())
    files, arms, speed, match = identity["files_sha256"], identity["arms"], decision["speed"], decision["match"]
    assert files["run/decision.json"] == hashlib.sha256(raw).hexdigest()
    assert files["scripts/bn_tool.py"] == hashlib.sha256((SOURCE / slug / "bn_tool.py.txt").read_bytes()).hexdigest()
    assert files["scripts/gr_tool.py"] == bn.GR_SHA256
    assert f"`{hashlib.sha256((SOURCE / slug / 'identity.json').read_bytes()).hexdigest()}`" in text

    def signed(x: float, digits: int) -> str:
        return f"{x:+.{digits}f}".replace("-", "\N{MINUS SIGN}")

    def lead(r: dict[str, Any]) -> str:
        return f"{signed(r['lead'], 4)} [{signed(r['low'], 4)}, {signed(r['high'], 4)}]"

    # the word, and what would have changed it
    small, large = speed["small"], speed["large"]
    assert {k: speed[k] for k in bn.cost(small, large)} == bn.cost(small, large)
    policy, value = decision["losses"]["policy_lead"], decision["losses"]["value_lead"]
    go, stop, need, elo, by = speed["go_elo"], speed["stop_elo"], speed["need_elo"], match["elo"], policy[-1]["lead"]
    assert (decision["registered_plan"], decision["problems"], decision["match_owed"], (go, stop)) == (True, [], True, (50, 30))
    assert decision["rule"] == bn.RULE
    assert decision["verdict"] == bn.verdict(elo, by, go, stop) == "GO ON"
    assert bn.verdict(elo, bn.RULE["between"] - 1e-6, go, stop) == "STOP"  # "With a lead under 0.015 ..."
    planned = math.log(0.88 * 1.84 + 0.12 * 1.73) * bn.RULE["law"]
    assert f"the need is {planned:+.0f} instead of {need:+.0f}" in text

    def lines(t: float, u: float) -> tuple[int, int]:
        c = bn.cost(_measured(38000.0, 7.0), _measured(38000.0 / t, 7.0 / u))
        assert c["not_quiet"] == []
        return c["go_elo"], c["stop_elo"]

    assert lines(speed["time_per_search"], speed["time_per_update"]) == (35, 15)  # "The formula alone ..."
    assert bn.verdict(elo, 0.0, 35, 15) == "GO ON"
    assert bn.verdict(elo, by, *lines(1.84, 1.73)) == "GO ON"  # "At the planned 1.84 it stays."
    assert lines(2.1, 1.73) == lines(2.15, speed["time_per_update"]) == (60, 40)
    assert lines(2.09, 1.73) == lines(2.14, speed["time_per_update"]) == (55, 35)
    assert bn.verdict(elo, by, 60, 40) == "STOP"

    for sentence in (
        f"were {go:+d} to go on and {stop:+d} to stop",
        f"the rule asks for {bn.RULE['between']}. **With a lead under {bn.RULE['between']} the same match would have read STOP.**",
        f"a generation costs the large net {speed['generation_cost']:.2f} times as much, and the tool's need for that is {need:+.0f}. The whole interval lies below\n  {need:+.0f}.",
        "The formula alone would have given +35 and +15, and the match alone would have read GO ON.",
        "At the planned 1.84 it stays. From about `t` = 2.1 on (2.15 with the `u` measured here), the formula gives +60 and +40, and this match would be a STOP.",
    ):
        assert sentence in text
    assert match["high"] < need

    # the match, counted again from the results of its pairs
    results = identity["match_pairs"]["results"]
    points = np.array([[{"W": 1.0, "D": 0.5, "L": 0.0}[x] for x in pair] for pair in results])
    assert points.shape == (match["pairs"], 2) == (400, 2)
    wins, draws, losses = (int((points == x).sum()) for x in (1.0, 0.5, 0.0))
    assert [wins, draws, losses] == match["wins_draws_losses"]
    p, se = points.mean(), points.mean(axis=1).std(ddof=1) / math.sqrt(len(points))
    assert elo == pytest.approx(bn.elo(p))
    assert match["high"] - elo == pytest.approx(elo - match["low"]) == pytest.approx(1.96 * se * 400 / math.log(10) / (p * (1 - p)), rel=1e-3)
    interval = f"{elo:+.1f} [{match['low']:+.1f}, {match['high']:+.1f}]"
    assert f"Large minus small is **{interval} Elo** at 256 searches each: {wins} games won, {draws} drawn, {losses} lost, in 400 opening pairs." in text
    assert f"searches: {interval} Elo. **That it pays for its time is not shown:**" in text  # the head of the record
    luck = 1.96 * math.hypot(match["elo_se"], 10.0)
    assert f"it becomes [{elo - luck:+.0f}, {elo + luck:+.0f}], still below" in text
    assert elo + luck < need

    # the two currencies
    low, mid, high = 0.26, 0.50, 0.73
    assert f"**{need / mid:+.0f} in direct Elo** ({need / high:.0f} to {need / low:.0f} over that interval)" in text
    assert f"{elo:+.1f} is worth about {elo * mid:+.0f} against Stockfish ({elo * low:.0f} to {elo * high:.0f})" in text
    assert f"**{need / mid / 2.2:+.0f} to {need / mid / 1.5:+.0f} in direct Elo** would be needed now" in text
    least, most = need / high / 2.2, need / low / 1.5
    assert f"{least:+.0f} to {most:+.0f} over the whole range of the slope" in text
    assert f"The measured {elo:+.1f} is below even the {least:+.0f}. The upper end of its interval, {match['high']:+.1f}, is not." in text
    assert elo < least < match["high"]

    # the speed
    (s1, s2), (l1, l2) = ([r["searches_per_second"] for r in x["readings"]] for x in (small, large))
    assert f"| Searches a second, first pair | {s1:,.0f} | {l1:,.0f} | {s1 / l1:.2f} |" in text
    assert f"| Searches a second, second pair | {s2:,.0f} | {l2:,.0f} | {s2 / l2:.2f} |" in text
    assert f"| **Time per search, `t`** | | | **{speed['time_per_search']:.2f}** |" in text
    assert f"| {small['updates_per_second']:.2f} | {large['updates_per_second']:.2f} | {speed['time_per_update']:.2f} |" in text
    assert f"| **Cost of a generation, `c`** | | | **{speed['generation_cost']:.2f}** |" in text
    played = [(r["searches_per_second"] * r["active_seconds"], r["active_seconds"]) for r in small["readings"]]
    assert f"made {sum(s for s, _ in played) / sum(s for _, s in played):,.0f} searches a second; on a quiet machine it makes at least {bn.QUIET['searches_per_second']:,.0f}." in text
    loads = [x for net in (small, large) for r in net["readings"] for x in r["load"]]
    assert f"stood between {min(loads):.0f} and {max(loads):.0f}**" in text
    shapes = {s["shape"].replace("x", " × "): s for s in identity["shapes"]["shapes"]}
    order = ["256 × 8", "384 × 8", "256 × 16", "512 × 8", "384 × 12"]
    assert "| Shape | " + " | ".join(order) + " |" in text
    assert "| Searches a second | " + " | ".join(f"{shapes[s]['searches_per_second']:,.0f}" for s in order) + " |" in text
    times = [shapes["256 × 8"]["searches_per_second"] / shapes[s]["searches_per_second"] for s in order]
    assert "| Time per search | 1 | " + " | ".join(f"{t:.2f}" for t in times[1:]) + " |" in text
    assert f"Two other readings are higher: 1.84, extrapolated from earlier quiet runs, and {times[-1]:.2f}, from the untrained" in text
    assert f"768 short games each, load {min(s['load'] for s in shapes.values()):.0f} to {max(s['load'] for s in shapes.values()):.0f}." in text
    assert (shapes["256 × 8"]["parameters"]["all"], shapes["384 × 12"]["parameters"]["all"]) == (16_001_237, 32_800_677)

    # the losses
    scored = identity["scored_rows"]
    assert f"On {scored['rows']:,} held-out rows of generations {scored['generations'][0]} to {scored['generations'][-1]}, weight averages:" in text
    level = decision["losses"]["level"]
    for kind in ("policy", "value"):
        for arm in bn.ARMS:
            after = [level[f"{arm}_w{r['window']}"][kind] for r in policy]
            assert f"| {kind.capitalize()} loss, {arm} | " + " | ".join(f"{x:.4f}" for x in after) + " |" in text
    for kind, readings in (("policy", policy), ("value", value)):
        *before, last = map(lead, readings)
        assert f"| **Lead of the large net, {kind}** | " + " | ".join(before) + f" | **{last}** |" in text
    assert f"lower by {lead(policy[-1])} nats" in text
    behind = {arm: level[f"{arm}_w71"]["policy"] - level["line"]["policy"] for arm in bn.ARMS}
    assert f"their policy losses are {behind['small']:.3f} and {behind['large']:.3f} behind it" in text
    assert f"It is {by / behind['small']:.0%} of the small net's distance to A-495, which reads {level['line']['policy']:.4f}." in text
    distance = level["small_w71"]["value"] - level["line"]["value"]
    assert f"the upper end is {value[-1]['high'] / distance:.0%} of the small net's distance to A-495 ({level['line']['value']:.4f})" in text
    assert [r["low"] > 0 for r in value] == [True, True, False, False]  # "By generation 53 that lead was gone."
    trained = {kind: np.subtract(arms["small"][f"training_{kind}_loss"], arms["large"][f"training_{kind}_loss"])[-18:].mean() for kind in ("policy", "value")}
    assert f"led by {trained['policy']:.4f} in policy and was behind by {-trained['value']:.4f} in value" in text

    # the checks
    assert "| 71 and 9,606 in each net, in every generation the planned number |" in text
    assert "| 0.001 up to generation 53, 0.00025 from generation 54 |" in text
    for arm, run in arms.items():
        assert (run["windows"], run["updates"], run["optimizer_carried_windows"], run["held_out_rows_presented"]) == (71, 9606, 70, 0)
        assert (run["seed"], len(run["training_policy_loss"])) == (bn.REGISTERED["seed"], 71)
        assert [run["rate_after_window"][k] for k in ("53", "54", "71")] == [0.001, 0.00025, 0.00025]
        assert run["last_net_sha256"] == speed[arm]["net_sha256"]  # the nets that were scored and played are the ones whose speed was measured
        check = identity["scorer_against_the_loop"][arm]
        assert max(abs(check[key] - check[f"loop_{key}"]) for key in ("policy_ce", "value_nll")) < 1e-7
        assert f"{run['rows_served']:,} for each net" in text
    assert arms["small"]["served_order_sha256"] == arms["large"]["served_order_sha256"]
    index = next(line for line in (SOURCE.parent / "README.md").read_text().splitlines() if f"({slug}.md" in line)
    assert "**GO ON (2026-12-23)" in index
    assert f"Large − small is {interval} Elo" in index
    assert f"it needs about {need:+.0f}, counted against Stockfish" in index
