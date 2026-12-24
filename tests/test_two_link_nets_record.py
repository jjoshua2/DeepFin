"""Run LK's tool (docs/experiments/2026-12-23-two-link-nets.md) on a synthetic run directory: every step and every outcome of the rule, a driver's loop with
failures planted everywhere that must still end, the stop for a burst, the warning, the check of the controls, the cost cell's choice, and the nets' sizes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.test_small_bt6_record import FAILURES, SOURCE, Run, _edit, _load, _write

STUDY = {"free8": 6968661, "free9": 7496421, "bt6w6": 6017637, "bt6w7": 6562813}


@pytest.fixture
def lk(monkeypatch: pytest.MonkeyPatch) -> Any:
    gr = _load("gr_tool", SOURCE / "2026-12-21-grow-12-blocks-replay/gr_tool.py.txt")
    vars(gr)["BOOT"] = 100
    monkeypatch.setitem(sys.modules, "gr_tool", gr)
    monkeypatch.setitem(sys.modules, "bn_tool", _load("bn_tool", SOURCE / "2026-12-23-bigger-net-stage1/bn_tool.py.txt"))
    monkeypatch.setitem(sys.modules, "bts_tool", _load("bts_tool", SOURCE / "2026-12-23-small-bt6/bts_tool.py.txt"))
    return _load("lk_tool", SOURCE / "2026-12-23-two-link-nets/lk_tool.py.txt")


class Bank(Run):
    """A run of four windows whose nets are written, not trained. The controls ours_1 and ours_2 lie in folders of their own, as BN's and BTS's do."""

    def __init__(self, lk: Any, root: Path, nets: tuple[str, ...] = ("free8", "bt6w6"), kept: bool = True, ready: bool = True, **lead: float) -> None:
        super().__init__(lk.bts, root, **{"free8": 0.0, "bt6w6": 0.0, **lead})
        self.lk, self.nets, self.away = lk, nets, root / "away"
        self.plan = {**lk.REGISTERED, **{k: self.plan[k] for k in ("generations", "deciding_generations", "score_windows", "last_windows", "files", "sources_sha256")},
                     "match": {**lk.REGISTERED["match"], "pairs": 20}, "controls": {}, "controls_at": {}, "scores_at": str(self.away / "scores")}
        self.away.mkdir()
        (self.away / "scores").mkdir()
        shutil.rmtree(self.run / "depth")
        for arm in ("ours_1", "ours_2"):
            self.train(arm)
            (self.run / arm).rename(self.away / arm)
            for f in (self.run / "scores").glob(f"{arm}_w*.npz"):
                f.rename(self.away / "scores" / f.name)
            log = self.away / arm / "windows.jsonl"      # BN's run did not log the scores of its net
            log.write_text("".join(json.dumps({"window": k}) + "\n" for k in (1, 2, 3, 4)))
            self.plan["controls_at"][arm] = str(self.away / arm)
            self.plan["controls"][arm] = {"arm.json": lk.sha(self.away / arm / "arm.json"), "first": lk.sealed_average(self.away / arm, 1),
                                          "last": lk.sealed_average(self.away / arm, 4)}
        _write(self.inputs / "plan.json", self.plan)
        if ready:
            self.cost()
            _write(self.run / "trial/trial.json", {})
            self.compared(kept)
            self.score()

    def cost(self, *problems: str) -> None:
        folder = self.run / "cost"
        name = f"bad_{len(list(folder.glob('bad_*.json'))) + 1}" if problems else "cost"
        _write(folder / f"{name}.json", {"nets": [] if problems else self.nets, "problems": problems, "generation_cost": {} if problems else dict.fromkeys(self.nets, 1.05)})

    def compared(self, kept: bool) -> None:
        for arm in self.plan["controls"]:
            if kept:
                (self.run / arm).symlink_to(self.away / arm)
        _write(self.run / "check/check.json", {"kept": kept})

    def trains(self, *arms: str, squares: float = 18.0, saturated: float = 0.005, value: float = 0.0) -> None:
        """Trained, looked at, not scored."""
        self.train(*arms, value=value)
        for arm in arms:
            self.log(arm, *[{"window": k, "largest_scores": [20.0, 80.0], "average": {"squares": [30.0, squares], "saturated": [0.0, saturated]}} for k in (1, 2, 3, 4)])
            for f in (self.run / "scores").glob(f"{arm}_w*.npz"):
                f.rename(self.away / "scores" / f.name)

    def log(self, arm: str, *records: dict[str, Any]) -> None:
        (self.run / arm).mkdir(exist_ok=True)
        (self.run / arm / "windows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in records))

    def breaks(self, arm: str, times: int = 2) -> None:
        self.log(arm, *[{"window": 3, "not_a_number": "a gradient"}] * times)

    def score(self) -> None:
        for arm in self.lk.bts.trained_arms(self.run, self.plan):
            for f in (self.away / "scores").glob(f"{arm}_w*.npz"):
                shutil.copy(f, self.run / "scores" / f.name)

    def done(self, *arms: str, **look: float) -> None:
        self.trains(*arms, **look)
        self.score()

    def state(self) -> dict[str, Any]:
        return self.lk.state(self.run, self.inputs, self.plan)

    def reads(self) -> dict[str, Any]:
        out = self.run / "decision.json"
        assert self.lk.cmd_read(argparse.Namespace(run=str(self.run), inputs=str(self.inputs), out=str(out))) == 0
        return json.loads(out.read_text())

    def match(self, monkeypatch: pytest.MonkeyPatch, elo: float, problems: tuple[str, ...] = ()) -> None:
        _write(self.run / "match/try_1/match.jsonl", {})

        def read_match(_d: Path, _plan: Any, seats: tuple[str, str], _panel: Any) -> dict[str, Any]:
            assert seats[1] == self.plan["controls"]["ours_1"]["last"] or not (self.run / "ours_1").is_symlink()
            return {"elo": elo, "problems": list(problems)}

        monkeypatch.setattr(self.lk.bn, "read_match", read_match)


def test_the_steps_in_their_order(lk: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    r = Bank(lk, tmp_path, ready=False, free8=-0.03, bt6w6=-0.02)
    assert r.state()["step"] == ["cost"]
    r.cost("the rounds differ")
    assert r.state()["step"] == ["cost"]                       # once more
    r.cost()
    assert r.state()["step"] == ["trial"]
    _write(r.run / "trial/trial.json", {})
    assert r.state()["step"] == ["check", "ours_1", "ours_2"]
    for arm in ("ours_1", "ours_2"):
        _write(r.run / "check" / arm / "windows.jsonl", {"window": 1, "largest_scores": [1.0]})
    assert r.state()["step"] == ["compare"]
    r.compared(True)
    assert r.state()["step"] == ["score"]                      # the controls, on this run's code
    r.score()
    assert r.state()["step"] == ["train", "free8_1", "bt6w6_1"]
    r.trains("free8_1", "bt6w6_1")
    assert r.state()["step"] == ["score"]
    r.score()
    assert r.state()["step"] == ["train", "free8_2", "bt6w6_2"]
    r.done("free8_2", "bt6w6_2")
    assert r.state()["step"] == ["train", "ours_3", "free8_3", "bt6w6_3"]      # nobody wins with two seeds
    r.done("ours_3", "free8_3", "bt6w6_3")
    x = r.state()
    assert (x["step"], x["winner"], x["words"]) == (["match", "free8"], "free8", {"free8": "WINS", "bt6w6": "WINS"})
    assert lk.cmd_next(argparse.Namespace(run=str(r.run), inputs=str(r.inputs))) == 0
    assert capsys.readouterr().out.startswith("match free8 at ")
    assert r.reads()["verdict"] == "NOT FINISHED: match free8"
    go = 30 + 160 * math.log(1.05)
    r.match(monkeypatch, go - 0.1)
    assert r.reads()["verdict"] == "STOP: free8"
    r.match(monkeypatch, go + 0.1)
    d = r.reads()
    assert (d["verdict"], d["registered_plan"]) == ("GO ON: free8", False)
    assert d["reported"]["bt6w_minus_free"]["2"]["policy"] == pytest.approx(0.01)
    assert lk.cmd_next(argparse.Namespace(run=str(r.run), inputs=str(r.inputs))) == 0
    assert "end GO ON: free8 at " in capsys.readouterr().out
    r.match(monkeypatch, 90.0, ("match: seed",))
    assert r.reads()["verdict"] == "INVALID"


def test_no_net_wins_before_its_third_seed(lk: Any, tmp_path: Path) -> None:
    r = Bank(lk, tmp_path, free8=-0.03, bt6w6=-0.004)
    r.done("free8_1", "bt6w6_1", "free8_2", "bt6w6_2")
    x = r.state()
    assert lk.bts.word(x["compared"]["free8"], away=False) == "WINS"                     # by BTS's rule it would have won here
    assert (x["words"], x["step"]) == ({"free8": "owed 3", "bt6w6": "owed 3"}, ["train", "ours_3", "free8_3", "bt6w6_3"])
    r.done("ours_3", "free8_3", "bt6w6_3")
    x = r.state()
    assert (x["words"], x["step"]) == ({"free8": "WINS", "bt6w6": "NOT SHOWN"}, ["match", "free8"])


def test_a_net_still_loses_early_by_the_first_rule(lk: Any, tmp_path: Path) -> None:
    r = Bank(lk, tmp_path, free8=0.02, bt6w6=0.005)
    r.done("free8_1", "bt6w6_1")
    assert r.state()["words"] == {"free8": "LOSES", "bt6w6": "owed 2"}
    r.done("bt6w6_2")
    x = r.state()
    assert (x["words"], x["verdict"]) == ({"free8": "LOSES", "bt6w6": "LOSES"}, "NO WINNER")
    two, runs = x["compared"]["bt6w6"], lk.bts.contrast(r.run, ["bt6w6_1", "bt6w6_2"], ["ours_1", "ours_2"], 4)
    assert two == runs                                                                      # two seeds: BTS's interval, over the runs


@pytest.mark.parametrize(("ours", "leads", "words"), [
    ((0.0, 0.03, -0.03), (-0.015, -0.017, -0.016), ("NOT SHOWN", "WINS")),       # both nets of a seed move together: only the differences see the lead
    ((0.0, 0.0, 0.0), (-0.38, -0.98, -0.68), ("WINS", "NOT SHOWN")),              # the differences scatter (far more than a seed's own noise): t is wider
    ((0.0, 0.03, -0.03), (0.008, 0.009, 0.007), ("NOT SHOWN", "LOSES")),
    ((0.0, 0.03, -0.03), (-0.009, -0.0091, -0.0089), ("NOT SHOWN", "NOT SHOWN"))])     # sure, but a lead under 0.010
def test_three_seeds_are_judged_by_their_differences(lk: Any, tmp_path: Path, ours: tuple[float, ...], leads: tuple[float, ...], words: tuple[str, str]) -> None:
    r = Bank(lk, tmp_path, nets=("free8",), kept=False)
    for s, (level, lead) in enumerate(zip(ours, leads, strict=True), 1):
        r.lead |= {"ours": level, "free8": level + lead}
        r.done(f"ours_{s}", f"free8_{s}")
    x = r.state()
    c, runs = x["compared"]["free8"], lk.bts.contrast(r.run, ["free8_1", "free8_2", "free8_3"], ["ours_1", "ours_2", "ours_3"], 4)
    assert c["by_seed"] == pytest.approx(leads)
    half = math.hypot(1.96 * c["games_standard_error"], 4.303 * float(np.std(leads, ddof=1)) / math.sqrt(3))
    assert (c["policy"], c["high"] - c["policy"], c["policy"] - c["low"]) == pytest.approx((float(np.mean(leads)), half, half))
    assert c["interval_over_runs"] == [runs["low"], runs["high"]]
    assert (lk.bts.word(runs, away=False), x["words"]["free8"]) == words


def test_the_games_error_is_in_the_interval_of_three_seeds(lk: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """With differences that agree to the last bit, the games alone make the interval; else both errors are added in squares."""
    for by_seed, half in (([-0.012] * 3, 1.96 * 0.002), ([-0.010, -0.012, -0.014], math.sqrt((1.96 * 0.002) ** 2 + (4.303 * 0.002) ** 2 / 3))):
        x = {"seeds": 3, "policy": -0.012, "by_seed": by_seed, "games_standard_error": 0.002, "low": 0.0, "high": 0.0}
        monkeypatch.setattr(lk.bts, "contrast", lambda *_, x=x: dict(x))
        assert lk.against_ours(tmp_path, "free8", ["1", "2", "3"], 4)["high"] == pytest.approx(-0.012 + half)


def test_a_net_that_lags_behind_catches_up_first(lk: Any, tmp_path: Path) -> None:
    r = Bank(lk, tmp_path, free8=-0.004, bt6w6=-0.004)
    r.done("free8_1", "bt6w6_1", "free8_2")                               # the training of bt6w6_2 failed
    assert r.state()["words"] == {"free8": "owed 3", "bt6w6": "owed 2"}
    assert r.state()["step"] == ["train", "bt6w6_2"]


def test_a_net_that_lags_behind_gets_its_third_seed_although_the_other_has_won(lk: Any, tmp_path: Path) -> None:
    r = Bank(lk, tmp_path, free8=-0.02, bt6w6=-0.03)
    r.done("free8_1", "bt6w6_1", "free8_2", "bt6w6_2", "ours_3", "free8_3")               # the training of bt6w6_3 failed
    x = r.state()
    assert (x["words"], x["step"]) == ({"free8": "WINS", "bt6w6": "owed 3"}, ["train", "bt6w6_3"])


def test_every_finished_piece_of_work_is_progress_and_a_failure_is_none(lk: Any, tmp_path: Path) -> None:
    """Else the driver would give up a run that goes on slowly, or never give up one that does not."""
    r = Bank(lk, tmp_path)
    seen = [lk.progress(r.run)]

    def grew() -> bool:
        seen.append(lk.progress(r.run))
        return seen[-1] > seen[-2]

    windows = [{"window": k, "largest_scores": [1.0]} for k in (1, 2, 3)]
    for n in (1, 2, 3):                                                    # stopped after every generation
        r.log("free8_1", *windows[:n])
        assert grew()
    r.log("free8_1", *windows, {"window": 4, "not_a_number": "a gradient"})
    assert not grew()
    r.done("bt6w6_1")
    assert grew()
    (r.run / "match/try_1").mkdir(parents=True)
    assert grew()
    _write(r.run / "check/ours_1/windows.jsonl", windows[0])
    assert grew()
    assert not grew()


def test_the_lowest_loss_plays_the_match(lk: Any, tmp_path: Path) -> None:
    r = Bank(lk, tmp_path, free8=-0.02, bt6w6=-0.03)
    r.done("free8_1", "bt6w6_1", "free8_2", "bt6w6_2", "ours_3", "free8_3", "bt6w6_3")
    assert r.state()["step"] == ["match", "bt6w6"]


def test_one_net_alone(lk: Any, tmp_path: Path) -> None:
    r = Bank(lk, tmp_path, nets=("free8",), free8=0.02)
    assert r.state()["step"] == ["train", "free8_1"]
    r.done("free8_1")
    d = r.reads()
    assert (d["verdict"], d["words"]) == ("NO WINNER", {"bt6w": "TOO DEAR", "free8": "LOSES"})
    assert d["about_the_links"]["forms"] == {"bt6w": "too dear to train: nothing is said about this form", "free": "dropped at our size and time"}
    assert d["about_the_links"]["links"] == "not dropped"


def test_controls_that_this_code_does_not_repeat_are_trained_again(lk: Any, tmp_path: Path) -> None:
    r = Bank(lk, tmp_path, kept=False)
    assert r.state()["step"] == ["train", "ours_1", "free8_1", "bt6w6_1"]
    r.done("ours_1", "free8_1", "bt6w6_1")
    assert r.state()["step"] == ["train", "ours_2", "free8_2", "bt6w6_2"]
    assert r.reads()["verdict"].startswith("NOT FINISHED")       # its own ours_1 is not held to BN's hash


def test_the_cost_ends_the_run_when_it_cannot_be_read_or_is_too_high(lk: Any, tmp_path: Path) -> None:
    r = Bank(lk, tmp_path / "a", ready=False)
    r.cost("one")
    r.cost("two")
    d = r.reads()
    assert (d["verdict"], d["problems"]) == ("INVALID", ["the second reading of the cost does not count either: two"])
    r = Bank(lk, tmp_path / "b", ready=False, nets=())
    r.cost()
    d = r.reads()
    assert (d["verdict"], d["words"], d["about_the_links"]["links"]) == ("TOO DEAR", {"free": "TOO DEAR", "bt6w": "TOO DEAR"}, "not dropped")


def test_two_matches_without_a_result_end_the_run(lk: Any, tmp_path: Path) -> None:
    r = Bank(lk, tmp_path, free8=-0.03, bt6w6=0.02)
    r.done("free8_1", "bt6w6_1", "free8_2", "ours_3", "free8_3")
    (r.run / "match/try_1").mkdir(parents=True)
    assert r.state()["step"] == ["match", "free8"]
    (r.run / "match/try_2").mkdir()
    assert r.reads()["verdict"] == "INVALID"
    (r.run / "match/try_2/match.jsonl").write_text("")          # ended without a row
    assert "cannot be read" in r.reads()["problems"][0]


@pytest.mark.parametrize(("free", "bt6w", "forms", "links"), [
    ({}, {}, ("dropped", "dropped"), "dropped at our size and time"),
    ({"squares": 9.9}, {}, ("open: no better", "dropped"), "not dropped"),
    ({}, {"saturated": 0.031}, ("dropped", "open: no better"), "not dropped"),
    ({"squares": 10.0, "saturated": 0.03}, {}, ("dropped", "dropped"), "dropped at our size and time"),
    ({}, None, ("dropped", "open: its training broke"), "not dropped")])
def test_links_are_dropped_only_when_both_forms_lost_healthy(lk: Any, tmp_path: Path, free: dict[str, float], bt6w: dict[str, float] | None,
                                                             forms: tuple[str, str], links: str) -> None:
    r = Bank(lk, tmp_path, free8=0.02, bt6w6=0.02)
    r.trains("free8_1", **free)
    if bt6w is None:
        r.breaks("bt6w6_1")
    else:
        r.trains("bt6w6_1", **bt6w)
    r.score()
    d = r.reads()
    assert (d["verdict"], d["words"]) == ("NO WINNER", {"free8": "LOSES", "bt6w6": "LOSES"})
    got = d["about_the_links"]
    assert got["forms"]["free"].startswith(forms[0])
    assert got["forms"]["bt6w"].startswith(forms[1])
    assert got["links"] == links
    assert (len(got["warnings"]), len(got["broke"])) == (sum("no better" in f for f in forms), sum("broke" in f for f in forms))


def test_only_the_reading_after_the_last_generation_warns_in_any_seed(lk: Any, tmp_path: Path) -> None:
    r = Bank(lk, tmp_path, free8=0.004)
    r.done("free8_1", "bt6w6_1")
    healthy, sharp = {"squares": [18.0], "saturated": [0.0]}, {"squares": [3.0], "saturated": [0.3]}
    r.log("free8_1", *[{"window": k, "largest_scores": [1.0], "average": sharp if k < 4 else healthy} for k in (1, 2, 3, 4)])
    assert lk.warning(r.run, r.plan, "free8_1") is None
    r.log("free8_2", *[{"window": k, "largest_scores": [1.0], "average": sharp if k == 4 else healthy} for k in (1, 2, 3, 4)])
    assert "3.0 squares" in lk.warning(r.run, r.plan, "free8_2")
    r.log("free8_3", {"window": 3, "largest_scores": [1.0], "average": sharp})
    assert lk.warning(r.run, r.plan, "free8_3") is None                    # not after its last generation
    assert lk.about_the_links(r.run, r.plan, {"free8": "LOSES"})["forms"]["free"].startswith("open: no better")


def _log(scores: dict[int, list[float]]) -> list[dict[str, Any]]:
    return [{"window": k, "largest_scores": s} for k, s in scores.items()]


@pytest.mark.parametrize(("arm", "records", "why"), [
    ("free8_1", _log({k: [20.0, 80.0] for k in range(1, 72)}), None),                                         # above BTS's limit of 60, and steady
    ("free8_1", _log({k: [20.0, 30.0 * 1.3 ** k] for k in range(1, 20)}), None),                                 # grows without end: 2.2 times over three generations
    ("free8_1", _log({**{k: [20.0, 33.0] for k in range(1, 8)}, 8: [20.0, 100.0]}), None),                     # not above 100
    ("free8_1", _log({**{k: [20.0, 33.0] for k in range(1, 8)}, 8: [20.0, 100.1]}), "window 8: the largest score of block 2 went from 33 to 100"),
    ("bt6w6_1", _log({**{k: [20.0, 35.0] for k in range(1, 8)}, 8: [104.9, 104.9]}), "window 8: the largest score of block 1 went from 20 to 105"),
    ("free8_1", _log({1: [30.0], 2: [30.0], 3: [60.0], 4: [60.0], 5: [120.0], 6: [180.0]}), None),              # 60 is the lowest of the three before
    ("free8_1", _log({1: [30.0], 2: [30.0], 3: [60.0], 4: [120.0], 5: [120.0], 6: [181.0]}), "window 6: the largest score of block 1 went from 60 to 181"),
    ("free8_1", _log({1: [10.0], 2: [10.0], 3: [10.0], 4: [10.0], 5: [500.0]}), None),                            # not before the sixth generation
    ("free8_1", _log({1: [10.0], 2: [float("nan")]}), "window 2: a score was not a number"),
    ("free8_1", _log({1: [float("inf"), 1.0]}), "window 1: a score was not a number"),
    ("free8_1", [{"window": 3, "not_a_number": "x"}], None),
    ("free8_1", [{"window": 3, "not_a_number": "x"}, {"window": 9, "not_a_number": "x"}], None),                    # never twice in one place
    ("free8_1", [{"window": 3, "not_a_number": "x"}] * 2, "window 3: a gradient was not a number, twice"),
    ("ours_3", _log({k: [20.0, 1e6 if k == 9 else 1.0] for k in range(1, 12)}), None)])                            # our own kind of net is only read
def test_a_net_is_stopped_only_for_a_burst(lk: Any, tmp_path: Path, arm: str, records: list[dict[str, Any]], why: str | None) -> None:
    (tmp_path / arm).mkdir()
    (tmp_path / arm / "windows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in records))
    assert lk.broke(tmp_path, arm) == why
    assert lk.broke(tmp_path, "free9_1") is None               # nothing was trained


class Training:
    """cmd_train with a pretended trainer and a pretended look: 12 generations."""

    def __init__(self, lk: Any, monkeypatch: pytest.MonkeyPatch, root: Path, arm: str, largest: Callable[[int], float] = lambda _: 80.0) -> None:
        self.lk, self.arm, self.run, self.trained, self.looks = lk, arm, root / "run", list[int](), list[tuple[str, int]]()
        self.fault: Callable[[int], Exception | None] = lambda _: None
        self.context = {"loop": self, "plan": {**lk.REGISTERED}, "inputs": root, "run_dir": self.run / arm / "run", "arm_dir": self.run / arm,
                        "run": self.run, "args": {0.001: argparse.Namespace()}, "settings": {0.001: None}}
        _write(root / "sources.json", [{"path": "x"}])
        (self.run / arm).mkdir(parents=True)
        windows = [{"window": k, "lr": 0.001, "updates": 5} for k in range(1, 13)]
        monkeypatch.setattr(lk.bts, "arm_context", lambda a: {**self.context, "run": Path(a.run), "arm_dir": Path(a.run) / arm, "run_dir": Path(a.run) / arm / "run"})
        monkeypatch.setattr(lk.bn, "sealed_arm", lambda _c: {"windows": windows, "parameters": {"all": 1}})
        monkeypatch.setattr(lk.bn, "gate", lambda _device: None)
        monkeypatch.setattr(lk.gr, "heldout_rows", lambda _path, _frac: ({"x": np.zeros((600, 1))}, None))
        monkeypatch.setattr("chess_anti_engine.simple_rl.learn.planned_phase_updates", lambda *_: 5)

        def look(model_file: Path, rows: np.ndarray, _device: str) -> dict[str, list[float]]:
            self.looks.append((model_file.name, len(rows)))
            return {"largest_scores": [1.0, largest(int(model_file.parents[1].name[4:]))], "squares": [18.0, 18.0], "saturated": [float(len(rows)), 0.0]}

        monkeypatch.setattr(lk, "look", look)

    def do_train(self, _args: Any, run_dir: Path, k: int) -> None:
        if exc := self.fault(k):
            raise exc
        self.trained.append(k)
        _write(run_dir / f"gen_{k:04d}/train/manifest.json", {})

    def go(self, check: bool = False) -> int:
        return self.lk.cmd_train(argparse.Namespace(run=str(self.run), arm=self.arm, device="cpu", threads=0, check=check))


NOT_A_NUMBER = "exact without-replacement training cannot discard a non-finite-gradient update after consuming its rows"


def test_a_net_with_scores_of_80_trains_to_its_end(lk: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    t = Training(lk, monkeypatch, tmp_path, "free8_1")
    assert t.go() == 0
    assert t.trained == list(range(1, 13))
    assert t.looks == [("model.pt", 512), ("model_avg.pt", 256)] * 12      # live weights for the stop, averages for the warning
    assert {x["average"]["saturated"][0] for x in lk.lines(t.run, "free8_1")} == {256.0}
    assert t.go() == 0
    assert len(t.trained) == 12                                            # nothing left to do


def test_a_burst_ends_a_net_and_not_the_control(lk: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def burst(k: int) -> float:
        return 26.0 if k < 8 else 12277.0

    t = Training(lk, monkeypatch, tmp_path / "a", "bt6w6_1", burst)
    assert t.go() == 0
    assert t.trained == list(range(1, 9))
    assert t.go() == 0
    assert len(t.trained) == 8
    t = Training(lk, monkeypatch, tmp_path / "b", "ours_3", burst)
    assert t.go() == 0
    assert len(t.trained) == 12


def test_a_gradient_that_is_not_a_number_ends_a_net_only_when_it_comes_again(lk: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    t = Training(lk, monkeypatch, tmp_path / "a", "free8_1")
    t.fault = lambda k: RuntimeError(NOT_A_NUMBER) if k == 5 else None
    with pytest.raises(RuntimeError, match="non-finite-gradient"):
        t.go()
    assert lk.broke(t.run, "free8_1") is None
    assert t.go() == 0                                                     # the driver's second start
    assert "window 5" in lk.broke(t.run, "free8_1")
    assert t.trained == [1, 2, 3, 4]
    t = Training(lk, monkeypatch, tmp_path / "b", "free8_1")
    t.fault = lambda k: RuntimeError(NOT_A_NUMBER) if k == 5 and not lk.lines(t.run, "free8_1")[-1].get("not_a_number") else None
    with pytest.raises(RuntimeError, match="non-finite-gradient"):
        t.go()
    assert t.go() == 0                                                     # it did not come again
    assert t.trained == list(range(1, 13))
    t = Training(lk, monkeypatch, tmp_path / "c", "ours_3")
    t.fault = lambda k: RuntimeError(NOT_A_NUMBER) if k == 5 else None
    for _ in range(3):
        with pytest.raises(RuntimeError, match="non-finite-gradient"):
            t.go()                                                         # a control without a result: the driver ends
    t = Training(lk, monkeypatch, tmp_path / "d", "free8_1")
    t.fault = lambda _: RuntimeError("CUDA out of memory")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="out of memory"):
            t.go()
    assert lk.broke(t.run, "free8_1") is None


def test_the_check_trains_one_generation_beside_the_run(lk: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    t = Training(lk, monkeypatch, tmp_path, "ours_1")
    (t.run / "ours_1").rmdir()
    (t.run / "ours_1").symlink_to(tmp_path)                                # also when BN's net already stands in the run
    (t.run / "check/ours_1").mkdir(parents=True)
    assert t.go(check=True) == 0
    assert t.trained == [1]
    assert (t.run / "check/ours_1/run/gen_0001/train/manifest.json").exists()
    (tmp_path / "HOLD").write_text("")                                     # the bank's, not one in the folder check
    (t.run / "check/ours_1/windows.jsonl").unlink()
    monkeypatch.setattr(lk.bn, "gate", lambda _device: pytest.fail("asked for the card in spite of HOLD"))
    assert t.go(check=True) == 9


@pytest.mark.parametrize("fault", [None, "first", "score", "missing"])
def test_the_controls_are_taken_only_when_everything_repeats(lk: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str | None) -> None:
    r = Bank(lk, tmp_path, ready=False)
    for arm in ("ours_1", "ours_2"):
        shutil.copytree(r.away / arm / "run/gen_0001", r.run / "check" / arm / "run/gen_0001")
    if fault == "first":
        _edit(r.run / "check/ours_2/run/gen_0001/train/manifest.json", lambda m: m["outputs"]["model_avg"].update(sha256="x"))

    def score(a: argparse.Namespace) -> int:                               # this code's scores of the sealed net
        assert (Path(a.run) / "ours_1").resolve() == r.away / "ours_1"
        for f in (r.away / "scores").glob("ours_1_w*.npz"):
            _write(Path(a.run) / "scores/x.json", {})
            with np.load(f) as z:
                arrays: dict[str, Any] = {k: z[k] for k in z.files}
            if fault == "score" and f.name == "ours_1_w03.npz":
                arrays["nll"] = np.nextafter(arrays["nll"], 9.0)           # the last bit
            np.savez(Path(a.run) / "scores" / f.name, **arrays)
        if fault == "missing":
            (r.away / "scores/ours_1_w02.npz").unlink()
        return 0

    monkeypatch.setattr(lk.bts, "cmd_score", score)
    assert lk.cmd_compare(argparse.Namespace(run=str(r.run), inputs=str(r.inputs), device="cpu", pin="x")) == 0
    assert json.loads((r.run / "check/check.json").read_text())["kept"] is (fault is None)
    assert [(r.run / arm).is_symlink() for arm in ("ours_1", "ours_2")] == [fault is None] * 2


def test_the_plan_takes_only_the_sealed_controls_and_names_them_from_the_root(lk: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = Bank(lk, tmp_path, ready=False)
    (r.inputs / "plan.json").rename(tmp_path / "core.json")
    for name in lk.bts.FILES:
        (r.inputs / name).write_text(name)
    monkeypatch.chdir(tmp_path)

    def plan(*controls: str) -> int:
        return lk.cmd_plan(argparse.Namespace(inputs="inputs", plan_core="core.json", scores="away/scores", control=[lk.named(c) for c in controls]))

    with pytest.raises(SystemExit, match="--control is needed"):
        plan("ours_1=away/ours_1")
    with pytest.raises(SystemExit, match=r"ours_2: arm.json, first, last not as sealed"):
        plan("ours_1=away/ours_1", "ours_2=away/ours_1")
    (r.away / "scores/ours_1_w02.npz").rename(tmp_path / "kept.npz")
    with pytest.raises(SystemExit, match=r"has no ours_1_w02\.npz"):
        plan("ours_1=away/ours_1", "ours_2=away/ours_2")
    (tmp_path / "kept.npz").rename(r.away / "scores/ours_1_w02.npz")
    assert plan("ours_1=away/ours_1", "ours_2=away/ours_2") == 0
    got = json.loads((r.inputs / "plan.json").read_text())
    assert (got["controls_at"], got["scores_at"]) == ({arm: str(r.away / arm) for arm in ("ours_1", "ours_2")}, str(r.away / "scores"))


def test_a_control_that_changed_after_its_check_makes_the_run_invalid(lk: Any, tmp_path: Path) -> None:
    r = Bank(lk, tmp_path)
    r.done("free8_1", "bt6w6_1")
    assert r.reads()["verdict"].startswith("NOT FINISHED")
    _edit(r.away / "ours_2/run/gen_0004/train/manifest.json", lambda m: m["outputs"]["model_avg"].update(sha256="x"))
    d = r.reads()
    assert (d["verdict"], d["problems"]) == ("INVALID", ["ours_2: last not as sealed"])


@pytest.mark.parametrize("name", FAILURES)
def test_every_check_of_bts_still_makes_the_run_invalid(lk: Any, tmp_path: Path, name: str) -> None:
    r = Bank(lk, tmp_path, kept=False)                                     # BTS's planted failures write into the control too
    r.done("ours_1", "free8_1", "bt6w6_1")
    for f in (r.run / "scores").glob("free8_1_w*.npz"):                    # they are planted in b7_1: let it be a second name of free8_1
        (r.run / "scores" / f.name.replace("free8", "b7")).symlink_to(f)
    (r.run / "b7_1").symlink_to(r.run / "free8_1")
    plant, why = FAILURES[name]
    plant(r)
    bad = lk.bts.check_arms(r.run, {**r.plan, "cost": None}, ["ours_1", "free8_1", "bt6w6_1", "b7_1"])
    assert any(why in p for p in bad), bad


# ------------------------------------------------------------------------------------------------ the driver's loop


def _drive(r: Bank, rng: np.random.Generator, trouble: float, monkeypatch: pytest.MonkeyPatch, never: str = "") -> tuple[list[str], str]:
    """The loop of drive.sh: do the one step that is owed, until there is an outcome or the same step is owed a third time without progress. Every step may end
    without any result, or half done. The net ``never`` meets a gradient that is not a number at every start."""
    steps: list[str] = []
    last, same = None, 0

    def fails() -> bool:
        return bool(rng.random() < trouble)

    while (x := r.state())["step"] is not None:
        now = (x["step"], r.lk.progress(r.run))
        last, same = now, same + 1 if now == last else 1
        if same > 2:
            return steps, "gave up"
        step, arms = x["step"][0], x["step"][1:]
        steps.append(" ".join(x["step"]))
        assert len(steps) < 60
        if step == "cost" and not fails():
            r.cost(*(["a reading that does not count"] if fails() else []))
        elif step == "trial" and not fails():
            _write(r.run / "trial/trial.json", {})
        elif step == "check":
            for arm in arms:
                if arm == never:
                    _fails_again(r.run / "check", arm)
                elif not fails():
                    _write(r.run / "check" / arm / "windows.jsonl", {"window": 1, "largest_scores": [1.0]})
        elif step == "compare" and not fails():
            r.compared(not fails())
        elif step == "score" and not fails():
            r.score()
        elif step == "train":
            for arm in arms:
                if arm == never:
                    _fails_again(r.run, arm)
                elif not fails():
                    r.trains(arm)
                elif not arm.startswith("ours") and rng.random() < 0.5:
                    r.breaks(arm, len(r.lk.lines(r.run, arm)) + 1)
        elif step == "match":
            (r.run / f"match/try_{len(r.lk.bn.tries(r.run)) + 1}").mkdir(parents=True)
            if not fails():
                r.match(monkeypatch, float(rng.normal(35, 20)), ("match: seed",) if fails() else ())
    return steps, x["verdict"]


def _fails_again(run: Path, arm: str) -> None:
    (run / arm).mkdir(parents=True, exist_ok=True)
    with (run / arm / "windows.jsonl").open("a") as fh:
        fh.write(json.dumps({"window": 1, "not_a_number": "a gradient"}) + "\n")


@pytest.mark.parametrize(("never", "ready", "kept", "ends"), [
    ("ours_2", False, True, "gave up"), ("ours_1", True, False, "gave up"), ("ours_3", True, True, "gave up"), ("free8_1", True, True, "NO WINNER")])
def test_a_net_that_fails_at_every_start_does_not_keep_the_driver(lk: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, never: str, ready: bool, kept: bool,
                                                                  ends: str) -> None:
    """A control in its check, a control that trains here, the third one, and a net of the run: only that one has lost by it."""
    r = Bank(lk, tmp_path, ready=ready, kept=kept, free8=-0.004, bt6w6=0.02)
    steps, verdict = _drive(r, np.random.default_rng(0), 0.0, monkeypatch, never)
    assert verdict == ends
    assert sum(never in s.split() for s in steps) == (3 if ends == "gave up" else 2)      # beside nets that finish, then twice without any progress
    assert r.reads()["verdict"].startswith("NOT FINISHED" if ends == "gave up" else ends)


def test_the_driver_ends_on_every_path(lk: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ends: dict[str, int] = {}
    for n in range(60):
        rng = np.random.default_rng(n)
        trouble = (0.0, 0.1, 0.4)[n % 3]
        nets = tuple(net for net in ("free8", "bt6w6") if rng.random() < 0.8)
        r = Bank(lk, tmp_path / str(n), ready=False, nets=nets, free8=float(rng.normal(-0.01, 0.015)), bt6w6=float(rng.normal(-0.005, 0.015)))
        steps, verdict = _drive(r, rng, trouble, monkeypatch)
        assert trouble > 0 or verdict not in ("gave up", "INVALID"), (n, steps)
        assert verdict == "gave up" or r.reads()["verdict"] == verdict      # the reading says what the driver ended on
        shutil.rmtree(tmp_path / str(n))
        ends[verdict.partition(":")[0]] = ends.get(verdict.partition(":")[0], 0) + 1
    assert set(ends) == {"GO ON", "STOP", "NO WINNER", "TOO DEAR", "INVALID", "gave up"}, ends


# ------------------------------------------------------------------------------------------------ the cost cell


def _times(lk: Any, **search: float) -> dict[str, Any]:
    known = {"ours": 1.0, "k": 0.914, "b7": 1.226, "free8": 0.99, "free9": 1.05, "bt6w6": 1.0, "bt6w7": 1.1, **search}
    size = {64: 1.8, 128: 3.0, 185: 4.2, 256: 5.4, 512: 9.4}
    return {"ms": {n: [{b: (t * known[n] * (1 + 0.002 * k), 0.9) for b, t in size.items()} for k in range(6)] for n in lk.COST_NETS},
            "passes": {n: [(50.0, 0.9), (50.5, 0.9)] for n in lk.COST_NETS}, "launch": {n: {"passes": 2000, "optimizer": 270} for n in lk.COST_NETS},
            "want": lk.REGISTERED["cost"]}


@pytest.mark.parametrize(("search", "nets"), [
    ({}, ["free9", "bt6w6"]), ({"free9": 1.0609}, ["free9", "bt6w6"]), ({"free9": 1.0611}, ["free8", "bt6w6"]), ({"bt6w7": 1.06, "bt6w6": 0.9}, ["free9", "bt6w7"]),
    ({"bt6w6": 1.07}, ["free9"]), ({"free8": 1.07, "free9": 1.2}, ["bt6w6"]), ({"free8": 1.07, "free9": 1.2, "bt6w6": 1.07}, [])])
def test_each_form_gets_the_most_blocks_that_are_not_too_dear(lk: Any, search: dict[str, float], nets: list[str]) -> None:
    times = _times(lk, **search)
    times["passes"]["bt6w6"] = [(50.0, 0.9), (52.9, 0.9)]                  # two passes may differ by 6 %, rounds by 3 %
    got = lk.costs(**times)
    assert (got["nets"], got["problems"]) == (nets, [])
    assert got["generation_cost"]["k"] == pytest.approx(0.82 * 0.914 + 0.18)


def _stretch(t: dict[str, Any], net: str, by: float, rounds: tuple[int, ...], share: float = 0.9) -> None:
    for k in rounds:
        t["ms"][net][k] = {b: (x * by, share) for b, (x, _) in t["ms"][net][k].items()}


@pytest.mark.parametrize(("fault", "why"), [
    (lambda t: _stretch(t, "k", 1.031, (0, 1, 2, 3, 4, 5)), "k takes 0.942"), (lambda t: _stretch(t, "b7", 0.969, (0, 1, 2, 3, 4, 5)), "b7 takes 1.188"),
    (lambda t: _stretch(t, "free8", 1.04, (2,)), "free8: the rounds differ"), (lambda t: t["passes"].update(bt6w7=[(50.0, 0.9), (53.1, 0.9)]), "bt6w7: two training passes"),
    (lambda t: _stretch(t, "ours", 1.0, (0, 1, 2), 0.1), "ours: only 3 rounds"), (lambda t: t["passes"].update(k=[(50.0, 0.9), (50.0, 0.1)]), "k: 1 training passes")])
def test_a_reading_that_does_not_count_chooses_no_net(lk: Any, fault: Callable[[dict[str, Any]], None], why: str) -> None:
    times = _times(lk)
    fault(times)
    got = lk.costs(**times)
    assert got["nets"] == []
    assert any(why in p for p in got["problems"]), got["problems"]


# ------------------------------------------------------------------------------------------------ the nets


def _model(lk: Any, tmp_path: Path, net: str, **smaller: int) -> Any:
    from chess_anti_engine.model import build_model
    from scripts.simple_rl_loop import random_init_arch

    ours = json.loads((SOURCE / "2026-12-23-small-bt6/ours.json.txt").read_text())
    path = tmp_path / f"{net}.json"
    path.write_text(json.dumps({**lk.net_spec(ours, net), **smaller}))
    return build_model(random_init_arch(model_config=str(path), arch_from=None)[1])


def test_the_nets_are_the_registered_ones(lk: Any, tmp_path: Path) -> None:
    from chess_anti_engine.model import trunk_parts_of

    assert {net: lk.PARAMETERS[net] for net in STUDY} == STUDY
    for net, count in lk.PARAMETERS.items():
        with torch.device("meta"):
            model = _model(lk, tmp_path, net)
        named = dict(model.named_parameters())
        assert sum(p.numel() for p in named.values()) == count, net
        if (form := lk.form_of(net)) is None:
            continue
        parts = trunk_parts_of(model.cfg) if hasattr(model, "cfg") else None
        assert len(model.blocks) == int(net[-1])
        assert not any("smolgen" in name for name in named)
        assert ("pair_links.query" in named, "pair_links.scale" in named) == (form == "bt6w",) * 2
        assert any(name.startswith("input_norm.") for name in named)
        if form == "bt6w":
            assert named["pair_links.query"].shape[-1] == 34                 # the attack channels; the 16 mixed ones go by constants alone
        assert parts is None or parts.input_norm


def test_the_look_reads_what_the_softmax_gets(lk: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Scores of zero look at all 64 squares alike; a link of 200 to one square leaves one."""
    model = _model(lk, tmp_path, "bt6w6", embed_dim=16, num_heads=2, aux_policy_head_dim=16)
    monkeypatch.setattr("chess_anti_engine.uci.model_loader.load_model_from_checkpoint", lambda _path, device: model)
    named = dict(model.named_parameters())
    rows = np.zeros((300, 175, 8, 8), dtype=np.float32)                      # more than one piece of 256
    with torch.no_grad():
        for name, p in named.items():
            if (name.startswith("pair_links.") and name != "pair_links.scale") or "qkv" in name:
                p.zero_()
    got = lk.look(tmp_path, rows, "cpu")
    assert got["largest_scores"] == [0.0] * 6
    assert got["squares"] == pytest.approx([64.0] * 6)
    assert got["saturated"] == [0.0] * 6
    fused = torch.nn.functional.scaled_dot_product_attention
    extra = torch.zeros(64, 64)
    extra[:, 5] = 200.0
    calls = []

    def pushed(q: Any, k: Any, v: Any, attn_mask: Any = None, **kw: Any) -> Any:
        return fused(q, k, v, attn_mask=attn_mask, **kw)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", pushed)
    block = type(model.blocks[0])
    forward = block.forward

    def with_push(self: Any, *args: Any, **kw: Any) -> Any:
        if self is not model.blocks[2]:
            return forward(self, *args, **kw)
        noted = torch.nn.functional.scaled_dot_product_attention

        def push(q: Any, k: Any, v: Any, attn_mask: Any = None, **more: Any) -> Any:
            calls.append(len(q))
            here = extra * (len(q) == 256)                                   # only in the first piece
            return noted(q, k, v, attn_mask=here if attn_mask is None else attn_mask + here, **more)

        torch.nn.functional.scaled_dot_product_attention = push
        try:
            return forward(self, *args, **kw)
        finally:
            torch.nn.functional.scaled_dot_product_attention = noted

    monkeypatch.setattr(block, "forward", with_push)
    got = lk.look(tmp_path, rows, "cpu")
    assert calls == [256, 44]
    assert got["largest_scores"] == [0.0, 0.0, 200.0, 0.0, 0.0, 0.0]
    assert got["squares"][2] == pytest.approx(64.0 ** (44 / 300))              # the entropy's mean over all rows, not over the pieces
    assert got["saturated"] == pytest.approx([0.0, 0.0, 256 / 300, 0.0, 0.0, 0.0])


def test_the_registered_plan(lk: Any) -> None:
    plan, before = lk.REGISTERED, _load("bts_again", SOURCE / "2026-12-23-small-bt6/bts_tool.py.txt").REGISTERED
    assert all(plan[k] == before[k] for k in ("sources", "leave_out", "deciding_generations", "lr", "lr_last", "last_windows", "score_windows", "train_flags", "seeds"))
    assert {**plan["match"], "seed": 0} == {**before["match"], "seed": 0}
    of_run_wf = {2026122331, 2026122332, 2026122333, 2026122334}             # it plays the same openings, partly with the same nets
    assert plan["match"]["seed"] not in {*of_run_wf, before["match"]["seed"], *before["seeds"].values(), before["speed"]["seed"], before["speed"]["seed"] + 1}
    assert plan["controls"]["ours_1"]["last"] == lk.bts.CONTROL["model_avg.pt"]
    assert plan["controls"]["ours_1"]["arm.json"] == lk.bts.CONTROL["arm.json"]
    assert hashlib.sha256((SOURCE / "2026-12-23-small-bt6/bts_tool.py.txt").read_bytes()).hexdigest() == lk.BTS_SHA256
    assert [lk.RULE[k] for k in ("most", "drop", "win", "value", "win_seeds", "pairs")] == [1.05, 0.010, -0.010, 0.003, 3, 4.303]
