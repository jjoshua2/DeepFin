"""Run BTS's reader (docs/experiments/2026-12-23-small-bt6.md) on a synthetic run directory: which net is owed next, every outcome of the
rule, one planted failure for each check that makes the run INVALID; and the nets themselves against their registered sizes."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections.abc import Callable
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

SOURCE = Path(__file__).resolve().parents[1] / "docs/experiments/source"
ROWS, GAMES, UPDATES = 1200, 300, 300
QUIET = {"searches_per_second": [38000.0, 37500.0], "updates_per_second": [7.0, 6.9]}


def _load(name: str, path: Path) -> Any:
    loader = SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.fixture
def bts(monkeypatch: pytest.MonkeyPatch) -> Any:
    gr = _load("gr_tool", SOURCE / "2026-12-21-grow-12-blocks-replay/gr_tool.py.txt")
    vars(gr)["BOOT"] = 500
    monkeypatch.setitem(sys.modules, "gr_tool", gr)
    monkeypatch.setitem(sys.modules, "bn_tool", _load("bn_tool", SOURCE / "2026-12-23-bigger-net-stage1/bn_tool.py.txt"))
    return _load("bts_tool", SOURCE / "2026-12-23-small-bt6/bts_tool.py.txt")


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _edit(path: Path, change: Callable[[Any], None]) -> None:
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


class Run:
    """A run of four windows whose nets are written, not trained. ``lead`` maps a net to its policy loss minus ours."""

    def __init__(self, bts: Any, root: Path, **lead: float) -> None:
        self.bts, self.run, self.inputs, self.lead = bts, root / "run", root / "inputs", {"ours": 0.0, **lead}
        self.plan: dict[str, Any] = {**bts.REGISTERED, "generations": [1, 2, 3, 4], "deciding_generations": [3, 4], "score_windows": [1, 2, 3, 4],
                                     "last_windows": 1, "half": 2, "match": {**bts.REGISTERED["match"], "pairs": 20}, "files": {"openings.pgn": "book"}}
        _write(self.inputs / "sources.json", [])
        _write(self.inputs / "panel_settings.json", {"ours": {"search": {}}})
        self.plan["sources_sha256"] = bts.sha(self.inputs / "sources.json")
        _write(self.inputs / "plan.json", self.plan)
        cost = dict.fromkeys(bts.SPEED_NETS, 1.0)
        _write(self.run / "depth/depth.json", {"nets": ["b7", "e6", "k"], "generation_cost": cost})
        (self.run / "scores").mkdir()
        np.savez(self.run / "scores/rows.npz", game_id=np.repeat(np.arange(GAMES), ROWS // GAMES), generation=np.full(ROWS, 4),
                 has_policy=np.ones(ROWS, dtype=bool), seen_has_policy=np.ones(50, dtype=bool))

    def train(self, *arms: str, value: float = 0.0, largest: float = 20.0) -> None:
        for arm in arms:
            net, seed, _ = self.bts.split_arm(arm)
            last = self.bts.windows_of(self.plan, arm)
            windows = [{"window": k, "updates": UPDATES, "lr": self.bts.bn.rate(self.plan, k)} for k in (1, 2, 3, 4)]
            _write(self.run / arm / "arm.json", {"windows": windows, "seed": self.plan["seeds"][seed], "sources_sha256": self.plan["sources_sha256"],
                                                 "flags": ["--seed", "x", *self.plan["train_flags"]]})
            looks = [{"window": w["window"], "largest_scores": [3.0, largest if w["window"] == 2 else 20.0]} for w in windows[:last]]
            (self.run / arm / "windows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in looks))
            noise = np.random.default_rng(int(seed)).normal(0, 0.1, ROWS)
            for w in windows[:last]:
                k, train = w["window"], self.run / arm / f"run/gen_{w['window']:04d}/train"
                train.mkdir(parents=True)
                (train / "model_avg.pt").write_text(f"{arm} {k}")
                np.savez(train / "presented.npz", gen=np.full(50, k), row=np.arange(50) + int(seed))
                lr = w["lr"] * min(1.0, k * UPDATES / 500)
                _write(train / "manifest.json", {"outputs": {"model_avg": {"sha256": self.bts.sha(train / "model_avg.pt")}}, "summary": {
                    "updates": UPDATES, "end_step": k * UPDATES, "optimizer_continued": k > 1, "realised_lr_param_groups": [lr, lr]}})
                ce = 1.8 - 0.1 * k + self.lead[net] + 0.0005 * int(seed) + noise
                more: dict[str, Any] = {"check": np.array([1.4, 1.4, 0.8, 0.8])} if k == 4 else {}
                np.savez(self.run / f"scores/{arm}_w{k:02d}.npz", ce=ce, nll=0.8 + noise + value, seen_ce=np.full(50, 1.3), seen_nll=np.full(50, 0.7), **more)
            _write(self.run / arm / "run/presentation_ledger.json", {"generations": {"1": {"holdout_presented": 0}}})

    def next(self, capsys: pytest.CaptureFixture[str], parts: bool = False) -> list[str]:
        capsys.readouterr()
        rc = self.bts.cmd_next(argparse.Namespace(run=str(self.run), inputs=str(self.inputs), parts=parts))
        arms = capsys.readouterr().out.split()
        assert rc == (0 if arms else 10)
        return arms

    def read(self) -> dict[str, Any]:
        out = self.run / "decision.json"
        assert self.bts.cmd_read(argparse.Namespace(run=str(self.run), inputs=str(self.inputs), out=str(out))) == 0
        return json.loads(out.read_text())

    def play(self, monkeypatch: pytest.MonkeyPatch, elo: float, problems: tuple[str, ...] = ()) -> None:
        """A finished match, as BN's reader (tested with BN's record) would read it."""
        _write(self.run / "match/try_1/match.jsonl", {})

        def read_match(_d: Path, _plan: Any, seats: tuple[str, str], _panel: Any) -> dict[str, Any]:
            winner = self.bts.standing(self.run, self.plan)["winner"]
            assert seats == tuple(self.bts.sha(self.run / f"{arm}_1/run/gen_0004/train/model_avg.pt") for arm in (winner, "ours"))
            return {"elo": elo, "problems": list(problems)}

        monkeypatch.setattr(self.bts.bn, "read_match", read_match)


def test_first_seeds_then_second_seeds_then_the_match(bts: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    r = Run(bts, tmp_path, b7=-0.03, e6=-0.02, k=0.02)
    assert r.next(capsys) == ["ours_1", "b7_1", "e6_1", "k_1"]
    r.train("ours_1")                                          # run BN's net
    assert r.next(capsys) == ["b7_1", "e6_1", "k_1"]
    r.train("b7_1", "e6_1", "k_1")
    assert r.next(capsys) == ["ours_2", "b7_2", "e6_2"]         # k is 0.02 worse and gets no second seed
    r.train("ours_2", "b7_2", "e6_2")
    assert r.next(capsys) == []
    d = r.read()
    assert (d["verdict"], d["standing"]["words"]) == ("MATCH OWED: b7", {"b7": "WINS", "e6": "WINS", "k": "LOSES"})
    assert d["standing"]["compared"]["b7"]["policy"] == pytest.approx(-0.03)
    assert d["registered_plan"] is False
    assert r.next(capsys, parts=True) == []                    # no take-outs before the match
    r.play(monkeypatch, 29.9)
    assert r.read()["verdict"] == "STOP: b7"
    assert r.next(capsys, parts=True) == []
    r.play(monkeypatch, 30.0)
    assert r.read()["verdict"] == "GO ON: b7"
    assert r.next(capsys, parts=True) == ["b7-blank_1h", "b7-shared_1h", "b7-nogate_1h", "b7-mish_1h", "b7-postnorm_1h", "e7_1h"]
    r.lead["b7-blank"] = 0.01
    r.train("b7-blank_1h")
    part = r.read()["reported"]["take_outs"]["b7-blank_1h"]
    assert (part["against"], part["policy"]) == ("b7_1", pytest.approx(0.04))
    r.play(monkeypatch, 90.0, ("match: seed",))
    assert r.read()["verdict"] == "INVALID"


def test_when_the_links_nets_lose_ours_with_links_gets_one_try(bts: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The rule as registered; ``swap`` was left out later."""
    vars(bts)["LEFT_OUT"] = {}
    r = Run(bts, tmp_path, b7=0.05, e6=0.05, k=0.05, swap=0.012)
    r.train("ours_1", "b7_1", "e6_1", "k_1")
    assert r.next(capsys) == ["swap_1"]
    r.train("swap_1")
    assert r.next(capsys) == []
    assert r.read()["verdict"] == "NO WINNER"


@pytest.mark.parametrize("folder", [False, True], ids=["", "swap_1 was set up"])
def test_without_swap_the_run_comes_to_its_end(bts: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, folder: bool) -> None:
    """Every net with links has lost. The run ends with k: also its match is played, and a folder that the driver made before it was held is no net."""
    assert set(bts.LEFT_OUT) == {"swap"}
    r = Run(bts, tmp_path, b7=0.05, e6=0.05, k=-0.02)
    if folder:
        _write(r.run / "swap_1/arm.json", {"windows": []})
    r.train("ours_1", "b7_1", "e6_1", "k_1")
    assert r.next(capsys) == ["ours_2", "k_2"]
    assert r.read()["verdict"] == "NOT FINISHED"
    r.train("ours_2", "k_2")
    assert r.next(capsys) == []
    d = r.read()
    assert (d["verdict"], d["standing"]["words"]) == ("MATCH OWED: k", {"b7": "LOSES", "e6": "LOSES", "k": "WINS"})
    assert d["left_out"] == bts.LEFT_OUT
    r.play(monkeypatch, 45.0)
    assert r.read()["verdict"] == "GO ON: k"
    r.play(monkeypatch, 5.0)
    assert r.read()["verdict"] == "STOP: k"


def test_without_swap_a_run_whose_nets_all_lost_is_finished(bts: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = Run(bts, tmp_path, b7=0.05, e6=0.05, k=0.05)
    r.train("ours_1", "b7_1", "e6_1", "k_1")
    assert r.next(capsys) == []
    assert r.read()["verdict"] == "NO WINNER"
    assert "swap: not trained" in capsys.readouterr().out


def test_a_net_in_between_gets_a_third_seed_and_then_no_more(bts: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = Run(bts, tmp_path, b7=-0.004, e6=0.05, k=0.05)
    r.train("ours_1", "b7_1", "e6_1", "k_1")
    assert r.next(capsys) == ["ours_2", "b7_2"]
    r.train("ours_2", "b7_2")
    assert r.next(capsys) == ["ours_3", "b7_3"]
    r.train("ours_3", "b7_3")
    assert r.next(capsys) == []
    d = r.read()
    assert (d["verdict"], d["standing"]["words"]["b7"]) == ("NO WINNER", "NOT SHOWN")


def test_a_net_whose_scores_run_away_has_lost(bts: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    r = Run(bts, tmp_path, b7=-0.05, e6=-0.05, k=0.05)
    r.train("ours_1", "k_1")
    r.train("e6_1")
    r.train("b7_1", largest=61.0)
    assert r.next(capsys) == ["ours_2", "e6_2"]
    assert r.read()["standing"]["words"]["b7"] == "LOSES"
    assert bts.ran_away(r.run, "b7_1")
    (r.run / "k_1/windows.jsonl").write_text(json.dumps({"largest_scores": [100.0]}) + "\n")
    assert not bts.ran_away(r.run, "k_1")                       # today's kind of net is only watched
    (r.run / "e6_1/windows.jsonl").write_text('{"largest_scores": [3.0, NaN]}\n')
    assert bts.ran_away(r.run, "e6_1")


def _two(policy: float, half: float, value: float = 0.0, seeds: int = 2) -> dict[str, Any]:
    return {"seeds": seeds, "policy": policy, "low": policy - half, "high": policy + half, "value": value}


@pytest.mark.parametrize(("x", "want"), [
    (None, "owed 1"), ({"seeds": 1, "policy": 0.0099}, "owed 2"), ({"seeds": 1, "policy": 0.01}, "LOSES"),
    (_two(-0.010, 0.009), "WINS"), (_two(-0.0099, 0.005), "owed 3"), (_two(-0.03, 0.031), "owed 3"), (_two(-0.03, 0.005, 0.0031), "owed 3"),
    (_two(0.004, 0.003), "LOSES"), (_two(0.004, 0.005), "owed 3"), (_two(-0.005, 0.003, seeds=3), "NOT SHOWN"),
    (_two(-0.02, 0.003, seeds=3), "WINS"), (_two(0.02, 0.003, seeds=3), "LOSES")])
def test_the_words(bts: Any, x: dict[str, Any] | None, want: str) -> None:
    assert bts.word(x, away=False) == want
    assert bts.word(x, away=True) == "LOSES"


def test_the_interval_holds_the_scatter_between_seeds(bts: Any, tmp_path: Path) -> None:
    r = Run(bts, tmp_path, b7=-0.02)
    r.train("ours_1", "ours_2", "b7_1", "b7_2")
    x = bts.contrast(r.run, ["b7_1", "b7_2"], ["ours_1", "ours_2"], 4)
    scatter = float(np.sqrt(np.mean([np.var([np.load(r.run / f"scores/{net}_{s}_w04.npz")["ce"].mean() for s in "12"], ddof=1) for net in ("b7", "ours")])))
    assert x["run_scatter"] == pytest.approx(scatter)
    assert x["high"] - x["policy"] == pytest.approx(np.hypot(1.96 * x["games_standard_error"], 4.303 * scatter))
    assert "low" not in bts.contrast(r.run, ["b7_1"], ["ours_1"], 4)


def _times(bts: Any, **slower: float) -> dict[str, Any]:
    """Six rounds of replays, two readings of a training pass and the launches; ``slower`` stretches a net's GPU time."""
    size, slower = {64: 1.8, 128: 3.0, 185: 4.2, 256: 5.4, 512: 9.4}, {"b6": 0.85, "b7": 0.95, **slower}
    return {"ms": {n: [{b: (t * slower.get(n, 1.0) * (1 + 0.002 * k), 0.9) for b, t in size.items()} for k in range(6)] for n in bts.SPEED_NETS},
            "passes": {n: [(50.0 * slower.get(n, 1.0), 0.9), (50.5 * slower.get(n, 1.0), 0.9)] for n in bts.SPEED_NETS},
            "launch": {n: {"passes": 2000, "optimizer": 270} for n in bts.SPEED_NETS}, "control": [(9.5, 0.9)] * 6, "want": bts.REGISTERED["depth"]}


def _stretch(times: dict[str, Any], net: str, by: float, rounds: tuple[int, ...] = tuple(range(6)), sizes: tuple[int, ...] = (64, 128, 185, 256, 512),
             share: float = 0.9) -> None:
    for k in rounds:
        times["ms"][net][k].update({b: (times["ms"][net][k][b][0] * by, share) for b in sizes})


@pytest.mark.parametrize(("slower", "nets"), [
    ({"b8": 1.06}, ["b8", "e6", "k"]), ({"b8": 1.07}, ["b7", "e6", "k"]), ({"b8": 1.2, "b7": 1.1, "e6": 1.11}, ["b6", "e6", "k"]),
    ({"b8": 1.2, "b7": 1.05, "e6": 1.13}, ["b7", "k"]), ({"b8": 1.3, "b7": 1.2, "b6": 1.07}, [])])
def test_the_gpu_time_chooses_the_depth(bts: Any, slower: dict[str, float], nets: list[str]) -> None:
    got = bts.choose(**_times(bts, **slower))
    assert (got["nets"], got["problems"]) == (nets, [])
    assert got["generation_cost"]["b8"] == pytest.approx(0.18 + 0.82 * slower["b8"])   # the card is not what an update waits for
    assert got["time_per_update"]["b8"] == pytest.approx(1.0)


def test_the_batch_sizes_of_self_play_weigh_the_times(bts: Any) -> None:
    times = _times(bts)
    _stretch(times, "b8", 1.3, sizes=(64,))   # slower at small batches only
    assert bts.choose(**times)["time_per_search"]["b8"] == pytest.approx(1.0366, abs=1e-4)   # the reviewer's own sum


@pytest.mark.parametrize(("slower", "word"), [({"b7": 1.05, "b8": 1.0}, "6, 7 and 8 blocks"), ({"k": 1.04}, "a smaller smolgen")])
def test_an_impossible_order_of_the_nets_chooses_nothing(bts: Any, slower: dict[str, float], word: str) -> None:
    got = bts.choose(**_times(bts, **slower))
    assert got["nets"] == []
    assert word in got["problems"][0]


def test_an_update_costs_its_launches_or_the_card_whichever_is_longer(bts: Any) -> None:
    ours = {"passes": 2000, "optimizer": 270}
    assert bts.update_ms(ours, ours, 60.0) == pytest.approx(122.6)
    assert bts.update_ms({"passes": 2400, "optimizer": 135}, ours, 60.0) == pytest.approx(78.8 * 1.2 + 27.2 / 2 + 16.6)
    assert bts.update_ms(ours, ours, 100.0) == pytest.approx(100.0 + 27.2 + 16.6)
    slow_card = _times(bts, b8=1.5)
    slow_card["passes"] = {n: [(2 * x, share) for x, share in v] for n, v in slow_card["passes"].items()}
    got = bts.choose(**slow_card)["time_per_update"]
    assert (got["ours"], got["b8"]) == (pytest.approx(1.0), pytest.approx((150.75 + 43.8) / (100.5 + 43.8)))   # against ours, also when the card is the slower part
    assert bts.cost(2.0, 1.0) == pytest.approx(1.82)


@pytest.mark.parametrize(("fault", "word"), [
    (lambda t: t.update(control=[(10.7, 0.9)] * 6), "54800 are known"), (lambda t: t.update(control=[(8.4, 0.9)] * 6), "54800 are known"),
    (lambda t: t["passes"]["b7"].append((60.0, 0.9)), "b7: two readings of a training pass"),
    (lambda t: _stretch(t, "b8", 1.05, rounds=(3,)), "b8: the rounds differ"),
    (lambda t: _stretch(t, "b8", 1.5, rounds=(0, 2, 5), sizes=(64,), share=0.1), "b8: only 3 rounds without launch gaps"),
    (lambda t: t["passes"].update(k=[(50.0, 0.1), (50.0, 0.2)]), "k: no training pass without launch gaps"),
    (lambda t: t.update(control=[(9.5, 0.0)] * 6), "never read without launch gaps")])
def test_a_failed_check_of_the_gpu_times_chooses_nothing(bts: Any, fault: Callable[[dict[str, Any]], None], word: str) -> None:
    times = _times(bts)
    fault(times)
    got = bts.choose(**times)
    assert got["nets"] == []
    assert len(got["problems"]) == 1
    assert word in got["problems"][0]


def test_a_few_readings_with_launch_gaps_are_named_and_not_used(bts: Any) -> None:
    times = _times(bts)
    _stretch(times, "b8", 1.5, rounds=(1, 4), sizes=(64,), share=0.1)
    _stretch(times, "ours", 1.5, rounds=(4,), sizes=(64,), share=0.1)   # so round 5 counts for no net
    times["passes"]["b8"][1], times["control"][2] = (90.0, 0.2), (30.0, 0.0)
    got = bts.choose(**times)
    assert (got["nets"], got["problems"]) == (["b8", "e6", "k"], [])
    assert got["generation_cost"]["b8"] == pytest.approx(1.0)
    assert got["readings_with_gaps"] == ["ours, round 5, 64 rows: 10% waited", "b8, round 2, 64 rows: 10% waited", "b8, round 5, 64 rows: 10% waited", "b8, training pass 2: 20% waited",
                                         "ours with all heads, round 3: 0% waited"]


class _Mark:
    """An event on a pretended card: 2 ms a replay, launched ``gap`` ms apart."""

    now, gap = 0.0, 0.1
    card = 0.0

    def __init__(self, enable_timing: bool = False) -> None:
        assert enable_timing
        self.at = 0.0

    def record(self) -> None:
        self.at = max(_Mark.card, _Mark.now)

    def query(self) -> bool:
        return self.at <= _Mark.now

    def synchronize(self) -> None:
        _Mark.now = max(_Mark.now, self.at)

    def elapsed_time(self, other: _Mark) -> float:
        return other.at - self.at


@pytest.mark.parametrize(("gap", "ms", "waits"), [(0.1, 2.0, True), (3.0, 3.0, False)])
def test_a_replay_time_without_a_queue_is_seen(bts: Any, monkeypatch: pytest.MonkeyPatch, gap: float, ms: float, waits: bool) -> None:
    """With launches slower than the card, the time between two events is the launch, and hardly a replay waits."""
    monkeypatch.setattr(torch.cuda, "Event", _Mark)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    _Mark.now, _Mark.card = 0.0, 0.0

    def replay() -> None:
        _Mark.now += gap
        _Mark.card = max(_Mark.card, _Mark.now) + 2.0

    got, waiting = bts.replay_ms(replay, 30, replay, 3, True)
    assert got == pytest.approx(ms)
    assert (waiting >= bts.REGISTERED["depth"]["waiting"]) is waits


def test_a_reading_of_a_full_machine_does_not_count(bts: Any) -> None:
    """A full machine adds time to every net, so the slow net looks cheap: 1.0 here, and truly 1.4."""
    quiet = bts.REGISTERED["quiet"]
    res = {net: {**QUIET, "others": [2.0, 5.0]} for net in ("ours", "b7", "k")}
    res["b7"] = {"searches_per_second": [38000.0, 27000.0], "updates_per_second": [7.0, 5.0], "others": [21.0, 5.9]}
    got = bts.wall_cost(res, quiet)
    assert got["loud"] == []
    assert got["generation_cost"]["b7"] == pytest.approx(0.82 * 38 / 27 + 0.18 * 7 / 5)
    res["b7"]["others"] = [21.0, 6.1]
    assert bts.wall_cost(res, quiet) == {"generation_cost": {}, "loud": ["b7: other programs used 6.1 processors or more"]}
    res["b7"]["others"], res["ours"]["updates_per_second"] = [1.0, 1.0], [3.3, 3.6]   # what BN's net made beside two large jobs
    assert "ours made 3.6 updates a second" in bts.wall_cost(res, quiet)["loud"][0]


def test_the_processors_of_other_programs_are_counted_without_our_own(bts: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    before = bts.busy()
    subprocess.run([sys.executable, "-IS", "-c", "import time\nwhile time.process_time() < 0.4: pass"], check=True)
    now = bts.busy()
    assert now[2] - before[2] >= 0.35   # an ended child is ours
    assert now[1] - before[1] >= 0.35   # and the machine's total has it too
    monkeypatch.setattr(bts, "busy", lambda: (110.0, 5800.0, 340.0))
    assert bts.others((10.0, 5000.0, 40.0)) == pytest.approx(5.0)


@pytest.mark.parametrize("link", [True, False])
@pytest.mark.parametrize(("changed", "bad"), [(None, []), ("arm.json", ["ours_1: not the net that run BN sealed"]),
                                              ("model_avg.pt", ["ours_1: not the net that run BN sealed"])])
def test_the_control_must_be_the_net_that_bn_sealed(bts: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link: bool, changed: str | None,
                                                    bad: list[str]) -> None:
    r = Run(bts, tmp_path)
    r.train("ours_1")
    if link:
        (r.run / "ours_1").rename(tmp_path / "small")
        (r.run / "ours_1").symlink_to(tmp_path / "small")
    monkeypatch.setattr(bts, "REGISTERED", bts.core(r.plan))
    last = json.loads((r.run / "ours_1/run/gen_0004/train/manifest.json").read_text())["outputs"]["model_avg"]["sha256"]
    sealed = {"arm.json": bts.sha(r.run / "ours_1/arm.json"), "model_avg.pt": last}
    monkeypatch.setattr(bts, "CONTROL", sealed if changed is None else {**sealed, changed: "another"})
    assert bts.check_arms(r.run, r.plan, ["ours_1"]) == bad
    (r.run / "ours_1/windows.jsonl").write_text('{"window": 4}\n')   # as run BN logged it: no scores
    assert bts.finished(r.run, r.plan, "ours_1") is link


def test_reading_right_after_step_0_works(bts: Any, tmp_path: Path) -> None:
    r = Run(bts, tmp_path)
    (r.run / "scores/rows.npz").unlink()
    assert r.read()["verdict"] == "NOT FINISHED"
    _edit(r.run / "depth/depth.json", lambda d: d.update(nets=[]))
    assert r.read()["verdict"] == "TOO SLOW"


def test_swap_is_tried_when_all_links_nets_lost_also_when_k_has_won(bts: Any) -> None:
    """The rule as registered; ``swap`` was left out later."""
    vars(bts)["LEFT_OUT"] = {}
    nets = ["b7", "e6", "k"]
    assert bts.owed(nets, {"b7": "LOSES", "e6": "LOSES", "k": "WINS"}) == ["swap_1"]
    assert bts.owed(nets, {"b7": "LOSES", "e6": "LOSES", "k": "WINS", "swap": "owed 2"}) == ["ours_2", "swap_2"]
    assert bts.owed(nets, {"b7": "LOSES", "e6": "LOSES", "k": "WINS", "swap": "owed 3"}) == []   # a net has won: no third seeds
    assert bts.owed(nets, {"b7": "LOSES", "e6": "NOT SHOWN", "k": "WINS"}) == []


def test_a_window_counts_only_after_the_look_at_its_scores(bts: Any, tmp_path: Path) -> None:
    r = Run(bts, tmp_path, b7=0.0)
    r.train("ours_1", "b7_1")
    assert bts.finished(r.run, r.plan, "b7_1")
    log = r.run / "b7_1/windows.jsonl"
    log.write_text("".join(log.read_text().splitlines(keepends=True)[:3]))   # stopped between the seal of window 4 and the look
    assert not bts.finished(r.run, r.plan, "b7_1")
    assert "b7_1" not in bts.scored_arms(r.run, r.plan)


def test_a_slower_net_must_win_by_more(bts: Any) -> None:
    assert bts.match_go(0.9) == 30
    assert bts.match_go(1.05) == pytest.approx(37.8, abs=0.05)


def _summary(arm: str, window: int, key: str, value: Any) -> Callable[[Run], None]:
    return lambda r: _edit(r.run / arm / f"run/gen_{window:04d}/train/manifest.json", lambda m: m["summary"].update({key: value}))


def _other_check(r: Run) -> None:
    path = r.run / "scores/b7_1_w04.npz"
    with np.load(path) as z:
        arrays: dict[str, Any] = {k: z[k] for k in z.files}
    arrays["check"] = np.array([1.4, 1.402, 0.8, 0.8])
    np.savez(path, **arrays)


FAILURES: dict[str, tuple[Callable[[Run], object], str]] = {
    "updates": (_summary("b7_1", 2, "updates", 299), "planned updates"),
    "optimizer": (_summary("ours_1", 3, "optimizer_continued", False), "carry the optimizer"),
    "rate": (_summary("b7_1", 4, "realised_lr_param_groups", [0.001, 0.001]), "ended at the rates"),
    "order": (lambda r: np.savez(r.run / "b7_1/run/gen_0003/train/presented.npz", gen=np.full(50, 3), row=np.arange(50)), "other rows than"),
    "held-out row": (lambda r: _write(r.run / "b7_1/run/presentation_ledger.json", {"generations": {"1": {"holdout_presented": 1}}}), "held-out row"),
    "seed": (lambda r: _edit(r.run / "ours_1/arm.json", lambda m: m.update(seed=1)), "another seed"),
    "sources": (lambda r: _edit(r.run / "ours_1/arm.json", lambda m: m.update(sources_sha256="x")), "other rows"),
    "flags": (lambda r: _edit(r.run / "ours_1/arm.json", lambda m: m["flags"].remove("sqrt")), "other training flags"),
    "scorer": (_other_check, "this scorer"),
}


@pytest.mark.parametrize("name", FAILURES)
def test_every_check_makes_the_run_invalid(bts: Any, tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]) -> None:
    r = Run(bts, tmp_path, b7=0.0, e6=0.0, k=0.0)
    r.train("ours_1", "b7_1", "e6_1", "k_1")
    assert r.read()["verdict"] == "NOT FINISHED"
    plant, why = FAILURES[name]
    plant(r)
    d = r.read()
    assert d["verdict"] == "INVALID"
    assert any(why in p for p in d["problems"]), d["problems"]
    assert "standing" not in d
    assert bts.cmd_next(argparse.Namespace(run=str(r.run), inputs=str(r.inputs), parts=False)) == 1
    assert not capsys.readouterr().out.count("_2")   # nothing more is trained on a broken run


def test_the_nets_have_their_registered_sizes(bts: Any, tmp_path: Path) -> None:
    from chess_anti_engine.model import build_model, trunk_parts_of
    from scripts.simple_rl_loop import random_init_arch

    ours = json.loads((SOURCE / "2026-12-23-small-bt6/ours.json.txt").read_text())
    for net, count in bts.PARAMETERS.items():
        path = tmp_path / f"{net}.json"
        path.write_text(json.dumps(bts.net_spec(ours, net)))
        cfg = random_init_arch(model_config=str(path), arch_from=None)[1]
        with torch.device("meta"):
            named = dict(build_model(cfg).named_parameters())
        assert sum(p.numel() for p in named.values()) == count, net
        parts = trunk_parts_of(cfg)
        assert (parts is None) == (net in ("ours", "k")) == any("smolgen" in name for name in named)
        if parts is not None:
            assert (parts.blank_board, parts.link_query_key) == (net.endswith("-blank"), not net.endswith("-shared"))
            assert cfg.use_smolgen is False
            assert cfg.use_deepnorm is not parts.pre_norm
    for bad in ("b", "x7", "k-blank", "b7-all", "ours-mish"):
        with pytest.raises(SystemExit, match="unknown net"):
            bts.net_spec(ours, bad)


def test_the_registered_plan(bts: Any) -> None:
    plan, bn = bts.REGISTERED, bts.bn.REGISTERED
    assert all(plan[k] == bn[k] for k in ("sources", "leave_out", "deciding_generations", "lr", "lr_last", "last_windows", "score_windows", "train_flags"))
    assert plan["seeds"]["1"] == bn["seed"]              # so BN's small net is the first control
    assert len({*plan["seeds"].values(), plan["speed"]["seed"], plan["speed"]["seed"] + 1, plan["match"]["seed"], bn["match"]["seed"]}) == 7
    assert plan["half"] in plan["score_windows"]
    assert plan["half"] <= plan["score_windows"][-1] - plan["last_windows"]   # a take-out stops before the rate falls
    assert (plan["speed"]["games"], plan["speed"]["max_plies"], plan["speed"]["resign_threshold"]) == (768, 48, None)
    assert hashlib.sha256((SOURCE / "2026-12-23-bigger-net-stage1/bn_tool.py.txt").read_bytes()).hexdigest() == bts.BN_SHA256


class _Evaluator:
    """An evaluator with a fault on one batch size, from its second call on (a wrong replay, not a wrong capture)."""

    def __init__(self, fault: float = 0.0) -> None:
        self.fault, self.buffer, self.calls = fault, np.zeros((8, 3)), dict.fromkeys(range(9), 0)

    def get_input_buffer(self, n: int) -> np.ndarray:
        return self.buffer[:n]

    def evaluate_inplace(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        self.calls[n] += 1
        out = self.buffer[:n] * 2.0
        if n == 4 and self.calls[n] == 2:
            out[1, 1] += self.fault
        return self.buffer[:n].copy(), out


@pytest.mark.parametrize("fault", [0.0, 0.5, float("nan")])
def test_a_wrong_replay_shows_in_the_graph_check(bts: Any, fault: float) -> None:
    apart = bts.outputs_apart(_Evaluator(), _Evaluator(fault), np.random.default_rng(0).random((6, 3)), [1, 4, 6])
    assert (apart <= bts.RULE["graph_apart"]) == (fault == 0.0)
