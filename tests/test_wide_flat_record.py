"""The rule of run WF in docs/experiments/2026-12-23-wide-flat-net.md, as its tool applies it to made-up nets and matches."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

RECORDS = Path(__file__).resolve().parents[1] / "docs/experiments"
SOURCE = RECORDS / "source"
ROWS, GAMES, UPDATES = 4000, 200, 100
COSTS = {"ours": 1.0, "k": 0.93, "k384x6": 1.02, "k384x5": 0.88, "k384x8": 1.31}
Patch = pytest.MonkeyPatch


def _load(name: str, path: Path) -> Any:
    loader = SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.fixture
def wf(monkeypatch: Patch) -> Any:
    for name, slug in (("gr_tool", "2026-12-21-grow-12-blocks-replay"), ("bn_tool", "2026-12-23-bigger-net-stage1"), ("bts_tool", "2026-12-23-small-bt6"),
                       ("read_cell", "2026-12-23-nets-side-by-side")):
        monkeypatch.setitem(sys.modules, name, _load(name, SOURCE / slug / f"{name}.py.txt"))
    vars(sys.modules["gr_tool"])["BOOT"] = 500
    return _load("wf_tool", SOURCE / "2026-12-23-wide-flat-net/wf_tool.py.txt")


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _pairs(elo: float, seed: str) -> dict[tuple[str, ...], float]:
    """Scores from 400 openings whose match has a standard error of 10.9 Elo; those of the two seeds have nothing to do with each other."""
    return {(f"o{i}",): 1 / (1 + 10 ** (-elo / 400)) + 0.3137 * (1 if (i // int(seed)) % 2 else -1) for i in range(400)}


class Run:
    """A run of four windows whose nets are written, not trained. ``lead`` maps a net to its policy loss minus ours, ``luck`` a trained net to its own part. The
    larger net takes part, as first registered: its rule is still there."""

    def __init__(self, wf: Any, root: Path, monkeypatch: Patch, opponent: str = "ours", **lead: float) -> None:
        self.wf, self.run, self.inputs, self.opponent, self.lead = wf, root / "run", root / "inputs", opponent, {"ours": 0.0, "k": 0.0, **lead}
        self.plan: dict[str, Any] = {**wf.REGISTERED, "generations": [1, 2, 3, 4], "deciding_generations": [3, 4], "score_windows": [4], "last_windows": 1,
                                     "files": {"openings.pgn": "book"}}
        self.problems: dict[str, list[str]] = {}
        self.luck: dict[str, float] = {}
        monkeypatch.setattr(wf, "LEFT_OUT", {})
        _write(self.inputs / "sources.json", [])
        _write(self.inputs / "panel_settings.json", {"ours": {"search": {}}})
        self.plan["sources_sha256"] = wf.sha(self.inputs / "sources.json")
        _write(self.inputs / "plan.json", self.plan)
        _write(self.run / "depth/depth.json", wf.choose({"nets": {n: {"generation_cost": c} for n, c in COSTS.items()}, "notes": []}, "k", opponent))
        (self.run / "scores").mkdir()
        np.savez(self.run / "scores/rows.npz", game_id=np.repeat(np.arange(GAMES), ROWS // GAMES), generation=np.full(ROWS, 4),
                 has_policy=np.ones(ROWS, dtype=bool), seen_has_policy=np.ones(50, dtype=bool))
        monkeypatch.setattr(wf.bn, "read_match", self._read_match)

    def _read_match(self, d: Path, plan: dict[str, Any], seats: tuple[str, str], _panel: Any) -> dict[str, Any]:
        arm = d.parents[1].name
        net, _, seed = arm.rpartition("_")
        assert seats == tuple(self.wf.sha(self.run / f"{n}_{seed}/run/gen_0004/train/model_avg.pt") for n in (net, self.opponent))
        assert plan["match"]["seed"] == {"1": 2026122331, "2": 2026122332}[seed]
        elo = json.loads((d / "match.jsonl").read_text())["elo"]
        return {"elo": elo, "low": elo - 21.4, "high": elo + 21.4, "problems": self.problems.get(arm, [])}

    def train(self, *arms: str, value: float = 0.0, flags: tuple[str, ...] = ()) -> None:
        for arm in arms:
            net, seed, _ = self.wf.bts.split_arm(arm)
            windows = [{"window": k, "updates": UPDATES, "lr": self.wf.bn.rate(self.plan, k)} for k in (1, 2, 3, 4)]
            _write(self.run / arm / "arm.json", {"windows": windows, "seed": self.plan["seeds"][seed], "sources_sha256": self.plan["sources_sha256"],
                                                 "flags": ["--seed", "x", *self.plan["train_flags"], *flags]})
            (self.run / arm / "windows.jsonl").write_text("".join(json.dumps({"window": k, "largest_scores": [75.0]}) + "\n" for k in (1, 2, 3, 4)))
            noise = np.random.default_rng(int(seed)).normal(0, 0.1, ROWS)
            noise -= noise.mean()                              # the seeds differ by what a test says, and by 0.0005
            for w in windows:
                k, train = w["window"], self.run / arm / f"run/gen_{w['window']:04d}/train"
                train.mkdir(parents=True)
                (train / "model_avg.pt").write_text(f"{arm} {k}")
                np.savez(train / "presented.npz", gen=np.full(50, k), row=np.arange(50) + int(seed))
                lr = w["lr"] * min(1.0, k * UPDATES / 500)
                _write(train / "manifest.json", {"outputs": {"model_avg": {"sha256": self.wf.sha(train / "model_avg.pt")}}, "summary": {
                    "updates": UPDATES, "end_step": k * UPDATES, "optimizer_continued": k > 1, "realised_lr_param_groups": [lr, lr]}})
            np.savez(self.run / f"scores/{arm}_w04.npz", ce=1.4 + self.lead[net] + self.luck.get(arm, 0.0) + 0.0005 * int(seed) + noise, nll=0.8 + noise + value,
                     seen_ce=np.full(50, 1.3), seen_nll=np.full(50, 0.7), check=np.array([1.4, 1.4, 0.8, 0.8]))
            _write(self.run / arm / "run/presentation_ledger.json", {"generations": {"1": {"holdout_presented": 0}}})

    def next(self, capsys: pytest.CaptureFixture[str]) -> list[str]:
        capsys.readouterr()
        rc = self.wf.cmd_next(argparse.Namespace(run=str(self.run), inputs=str(self.inputs)))
        arms = capsys.readouterr().out.split()
        assert rc == (0 if arms else 10)
        return arms

    def play(self, arm: str, elo: float) -> str:
        """A finished match, whose summary BN's reader (tested with BN's record) would give, and the verdict after it."""
        d = self.run / f"matches/{arm}/match/try_1"
        _write(d / "match.jsonl", {"elo": elo})
        games = [{"kind": "game", "opening_uci": list(k), "score_candidate": v} for k, v in _pairs(elo, arm[-1]).items() for _ in range(2)]
        (d / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in [{"kind": "header"}, *games]))
        return self.read()["verdict"]

    def read(self) -> dict[str, Any]:
        out = self.run / "decision.json"
        assert self.wf.cmd_read(argparse.Namespace(run=str(self.run), inputs=str(self.inputs), out=str(out))) == 0
        return json.loads(out.read_text())


def _end(verdict: str, k: str = "WINS", high: float = 5.0, registered: bool = True) -> dict[str, Any]:
    return {"verdict": verdict, "registered_plan": registered, "standing": {"words": {"b6": "WINS", "k": k}}, "match": {"high": high}}


def test_every_end_of_run_bts_leads_to_one_design_and_one_opponent(wf: Any) -> None:
    assert wf.branch_of(_end("GO ON: b6")) == wf.branch_of(_end("GO ON: b6", k="LOSES")) == ("links", "b6")
    assert wf.branch_of(_end("GO ON: k")) == ("k", "k")
    for verdict in ("STOP: b6", "STOP: swap", "NO WINNER"):
        assert wf.branch_of(_end(verdict, k="LOSES")) == ("ours", "ours")
        assert wf.branch_of(_end(verdict, k="NOT SHOWN", high=-1.0)) == ("k", "ours")   # that match was not k's
    assert wf.branch_of(_end("STOP: k", high=0.5)) == ("k", "ours")
    assert wf.branch_of(_end("STOP: k", high=-0.5)) == ("ours", "ours")
    no_end = [_end(v, k="LOSES") for v in ("NOT FINISHED", "MATCH OWED: b6", "TOO SLOW", "INVALID", "INVALID: k", "GO ON: swap")] + [_end("GO ON: b6", registered=False)]
    for waits in no_end:
        with pytest.raises(SystemExit):
            wf.branch_of(waits)


def test_the_flat_net_is_the_deepest_that_is_cheap_enough(wf: Any, monkeypatch: Patch) -> None:
    def choose(design: str, notes: tuple[str, ...] = (), **costs: float) -> dict[str, Any]:
        return wf.choose({"nets": {n: {"generation_cost": c} for n, c in {**COSTS, **costs}.items()}, "notes": list(notes)}, design, "ours")

    got = [choose("k"), choose("k", k384x6=1.051), choose("k", k384x6=1.2, k384x5=1.06)]
    assert [(x["nets"], x["big"], x["problems"]) for x in got] == [(["k384x6"], "k384x8", []), (["k384x5"], "k384x8", []), ([], "k384x8", [])]
    assert list(got[0]["left_out"]) == ["big"]                 # it is timed all the same: without its time the reading does not count
    monkeypatch.setattr(wf, "LEFT_OUT", {})
    assert choose("k")["nets"] == choose("k", k384x6=1.05)["nets"] == ["k384x6", "k384x8"]
    assert choose("k", k384x6=1.0501)["nets"] == ["k384x5", "k384x8"]
    assert choose("k", k384x6=1.2, k384x5=1.06)["nets"] == ["k384x8"]
    assert choose("links", links384x6=1.36, links384x5=1.18, links384x4=1.01)["nets"] == ["links384x4", "links384x6"]
    assert choose("k", ("k384x5: 1 rounds with launch gaps are left out",))["nets"] == ["k384x6", "k384x8"]
    for note in ("k384x5: 3 rounds with launch gaps are left out; fewer than four are left: DO NOT USE", "CHECK FAILED: k reads 1.0"):
        got = choose("k", (note,))
        assert (got["nets"], got["problems"]) == ([], [note])
    assert choose("ours")["problems"] == ["ours384x6: no time", "ours384x5: no time", "ours384x8: no time"]


def test_the_nets_are_ours_made_wider(wf: Any) -> None:
    ours = {"embed_dim": 256, "num_heads": 8, "num_layers": 8, "use_smolgen": True, "smolgen_hidden_channels": 32, "ffn_mult": 1.5}
    assert wf.net_spec(ours, "ours384x6") == {**ours, "embed_dim": 384, "num_heads": 12, "num_layers": 6}
    small = {"smolgen_hidden_channels": 16, "smolgen_hidden_sz": 128, "smolgen_gen_sz": 64}
    assert wf.net_spec(ours, "k384x8") == {**ours, **small, "embed_dim": 384, "num_heads": 12}
    links = wf.net_spec(ours, "links384x4")
    assert (links["num_layers"], links["num_heads"], links["use_smolgen"], links["trunk_parts"]["pair_links"]) == (4, 12, False, True)
    assert wf.net_spec(ours, "ours") == ours
    with pytest.raises(SystemExit):
        wf.net_spec(ours, "b6")
    assert {n for flats, big in wf.NETS.values() for n in (*flats, big)} | {"ours", "k"} == set(wf.PARAMETERS)


def test_first_seeds_second_seeds_and_the_flat_nets_two_matches(wf: Any, tmp_path: Path, monkeypatch: Patch, capsys: pytest.CaptureFixture[str]) -> None:
    r = Run(wf, tmp_path, monkeypatch, k384x6=-0.02, k384x8=-0.005)
    assert r.next(capsys) == ["ours_1", "k384x6_1", "k384x8_1"]
    r.train("ours_1", "k384x6_1", "k384x8_1")
    assert r.next(capsys) == ["ours_2", "k384x6_2", "ours_3", "k384x6_3"]   # the larger net leads by 0.005 only: 0.015 behind, and out after one seed
    assert r.read()["verdict"] == "NOT FINISHED"
    r.train("ours_2", "k384x6_2")
    assert r.next(capsys) == ["ours_3", "k384x6_3"]            # two seeds are not enough to win
    r.train("ours_3", "k384x6_3")
    assert r.next(capsys) == []
    got = r.read()
    assert (got["standing"]["words"], got["verdict"]) == ({"k384x6": "WINS", "k384x8": "LOSES"}, "MATCH OWED: k384x6_1")
    assert r.play("k384x6_1", 9.9) == "STOP: k384x6"
    assert r.play("k384x6_1", 10.0) == "MATCH OWED: k384x6_2"
    assert r.play("k384x6_2", 16.0) == "STOP: k384x6"          # pooled +13, its interval holds zero
    assert r.play("k384x6_2", 37.0) == "NOT SHOWN IN PLAY: k384x6"     # pooled about +23.5
    assert r.play("k384x6_2", 39.0) == "GO ON: k384x6"
    r.problems["k384x6_2"] = ["match: seed"]
    assert r.read()["verdict"] == "INVALID"


def test_the_larger_net_needs_more_in_loss_and_in_both_matches(wf: Any, tmp_path: Path, monkeypatch: Patch) -> None:
    r = Run(wf, tmp_path, monkeypatch, k384x6=-0.02, k384x8=-0.031)
    r.train(*(f"{n}_{s}" for s in (1, 2, 3) for n in ("ours", "k384x6", "k384x8")))
    assert r.read()["standing"]["winners"] == ["k384x6", "k384x8"]
    assert r.play("k384x6_1", 40.0) == "MATCH OWED: k384x8_1"  # all first matches before a second one
    assert r.play("k384x8_1", 49.0) == "MATCH OWED: k384x6_2"
    assert r.play("k384x6_2", -20.0) == "STOP: k384x6; NOT SHOWN IN PLAY: k384x8"
    assert r.play("k384x8_1", 20.0) == "STOP: k384x6; STOP: k384x8"
    assert r.play("k384x8_1", 55.0) == "MATCH OWED: k384x8_2"
    assert r.play("k384x8_2", 44.0) == "STOP: k384x6; NOT SHOWN IN PLAY: k384x8"
    assert r.play("k384x8_2", 46.0) == "GO ON: k384x8"
    assert r.play("k384x6_2", 20.0) == "GO ON: k384x6"         # both go on: the flat one is cheaper


def test_the_match_step_plays_what_is_owed(wf: Any, tmp_path: Path, monkeypatch: Patch, capsys: pytest.CaptureFixture[str]) -> None:
    r = Run(wf, tmp_path, monkeypatch, opponent="k", k384x6=-0.02, k384x8=-0.031, k=-0.005)
    r.train("k_1", "k_2", *(f"{n}_{s}" for s in (1, 2, 3) for n in ("ours", "k384x6", "k384x8")))
    calls: list[list[str]] = []
    ends = {"rc": 0, "elo": 30.0}

    def play_match(cmd: list[str], d: Path, _pin: Path, _stage: str) -> int:
        calls.append(cmd)
        if ends["rc"] == 0:
            r.play(d.parents[1].name, ends["elo"])
        return int(ends["rc"])

    monkeypatch.setattr(wf.bn, "play_match", play_match)

    def step() -> int:
        return wf.cmd_match(argparse.Namespace(inputs=str(r.inputs), run=str(r.run), pin=str(tmp_path), device="cuda", syzygy="tb"))

    def last(flag: str) -> str:
        return calls[-1][calls[-1].index(flag) + 1]

    for net, seed in (("k384x6", 1), ("k384x8", 1), ("k384x6", 2)):      # 30 Elo is not enough for a second match of the larger net
        assert step() == 0
        assert last("--candidate") == str(r.run / f"{net}_{seed}/run/gen_0004/train/model_avg.pt")
        assert last("--reference") == str(r.run / f"k_{seed}/run/gen_0004/train/model_avg.pt")
        assert (last("--seed"), last("--label"), last("--games"), last("--sims")) == (str(2026122330 + seed), "wide-flat", "800", "256")
    assert (step(), len(calls)) == (10, 3)
    assert r.read()["verdict"] == "GO ON: k384x6"
    (r.run / "matches/k384x6_2/match/try_1/match.jsonl").unlink()        # ended without its result: one more try, not two
    ends["rc"] = 1
    assert step() == 1
    got = r.read()                                                       # two tries without a result: no reading, and nothing is played beside it
    assert (got["verdict"], got["problems"], step()) == ("INVALID", ["k384x6: two matches with seed 2 ended without a result"], 10)
    (r.run / "matches/k384x6_2/match/try_2").rename(tmp_path / "try_2")
    ends["rc"] = 8                                                       # the gate refused before any game: no try is used up
    assert (step(), len(wf.bn.tries(r.run / "matches/k384x6_2"))) == (8, 1)
    arm = r.run / "k384x8_2/arm.json"
    good = arm.read_text()
    _write(arm, json.loads(good) | {"seed": 5})
    assert step() == 10                                                  # and nothing is played while a check of the nets fails
    arm.write_text(good)
    r.problems["k384x6_1"] = ["match: seed"]
    assert step() == 10                                                  # nothing goes on beside a match that does not count
    got = r.read()
    assert (got["verdict"], got["matches"]["k384x6"]["word"]) == ("INVALID", "INVALID")
    capsys.readouterr()


def test_a_winner_of_run_bts_is_the_opponent(wf: Any, tmp_path: Path, monkeypatch: Patch) -> None:
    r = Run(wf, tmp_path, monkeypatch, opponent="k", k384x6=-0.02, k384x8=0.0, k=-0.015)
    r.train("k384x8_1", *(f"{n}_{s}" for s in (1, 2, 3) for n in ("ours", "k", "k384x6")))
    assert r.play("k384x6_1", 30.0) == "MATCH OWED: k384x6_2"  # the seats are checked in _read_match
    got = r.read()
    assert got["standing"]["compared"]["k384x6"]["policy"] == pytest.approx(-0.02, abs=1e-6)
    assert got["reported"]["minus_the_opponent"]["k384x6"]["policy"] == pytest.approx(-0.005, abs=1e-6)


@pytest.mark.parametrize(("flat", "big", "words"), [(-0.02, -0.029, ("WINS", "NOT SHOWN")), (-0.009, -0.031, ("NOT SHOWN", "WINS")),
                                                    (-0.02, -0.005, ("WINS", "LOSES")), (0.02, -0.005, ("LOSES", "LOSES"))])
def test_each_nets_seeds_depend_on_itself(wf: Any, tmp_path: Path, monkeypatch: Patch, flat: float, big: float, words: tuple[str, str]) -> None:
    r = Run(wf, tmp_path, monkeypatch, k384x6=flat, k384x8=big)
    r.train("ours_1", "k384x6_1", "k384x8_1", "ours_2", "ours_3")
    got = wf.standing(r.run, r.plan)
    left = [n for n, w in zip(("k384x6", "k384x8"), words, strict=True) if w != "LOSES"]
    assert got["words"] == {n: "owed 2" if n in left else "LOSES" for n in ("k384x6", "k384x8")}
    assert got["owed"] == ([f"{n}_2" for n in left] if len(left) == 2 else [f"{n}_{s}" for n in left for s in (2, 3)])
    assert got["compared"]["k384x8"]["policy"] == pytest.approx(big, abs=1e-6)   # the reading itself stays as it is
    r.train(*(f"{n}_2" for n in left))
    got = wf.standing(r.run, r.plan)
    assert (got["owed"], got["winners"]) == ([f"{n}_3" for n in left], [])       # whatever the lead: no win from two seeds
    assert r.read()["verdict"] == ("NOT FINISHED" if left else "NO WINNER")
    r.train(*(f"{n}_3" for n in left))
    after = r.read()["standing"]
    assert (tuple(after["words"].values()), after["winners"]) == (words, [n for n, w in after["words"].items() if w == "WINS"])


def test_a_stop_in_a_pair_of_seeds_does_not_decide(wf: Any, tmp_path: Path, monkeypatch: Patch, capsys: pytest.CaptureFixture[str]) -> None:
    for done, missing in ((3, 2), (2, 3)):
        r = Run(wf, tmp_path / str(done), monkeypatch, k384x6=0.009, k384x8=0.0)
        r.train("k384x8_1", "ours_1", "ours_2", "ours_3", "k384x6_1", f"k384x6_{done}")
        x = r.read()
        assert x["standing"]["compared"]["k384x6"]["low"] > 0             # by the first rule it would have lost here, and the other seed been forgotten
        assert (x["standing"]["words"]["k384x6"], r.next(capsys), x["verdict"]) == ("owed 3", [f"k384x6_{missing}"], "NOT FINISHED")
        _write(r.run / f"k384x6_{missing}/broke.jsonl", {"generation": 7})
        assert r.next(capsys) == [f"k384x6_{missing}"]                    # a single bad gradient is not the end either
        (r.run / f"k384x6_{missing}/broke.jsonl").write_text('{"generation": 7}\n' * 2)
        assert (r.next(capsys), r.read()["standing"]["words"]["k384x6"]) == ([], "LOSES")
        (r.run / f"k384x6_{missing}/broke.jsonl").unlink()
        r.train(f"k384x6_{missing}")
        assert (r.next(capsys), r.read()["standing"]["words"]["k384x6"]) == ([], "LOSES")   # now by its three differences


def test_three_seeds_are_judged_by_their_differences(wf: Any, tmp_path: Path, monkeypatch: Patch) -> None:
    nets = [f"{n}_{s}" for s in (1, 2, 3) for n in ("ours", "k384x6")]
    r = Run(wf, tmp_path / "together", monkeypatch, k384x6=-0.012, k384x8=0.0)
    r.luck = {"ours_2": 0.008, "k384x6_2": 0.009, "ours_3": -0.004, "k384x6_3": -0.005}      # the seeds differ much, the two nets of a seed little
    r.train("k384x8_1", *nets)
    x = r.read()["standing"]
    flat = x["compared"]["k384x6"]
    assert (x["words"]["k384x6"], flat["interval_over_runs"][1] > 0) == ("WINS", True)       # by the first rule it was NOT SHOWN
    assert flat["spread_of_differences"] == pytest.approx(0.001, abs=1e-6)
    assert flat["high"] - flat["policy"] == pytest.approx(math.hypot(1.96 * flat["games_standard_error"], 4.303 * 0.001 / math.sqrt(3)), abs=1e-6)
    r = Run(wf, tmp_path / "apart", monkeypatch, k384x6=-0.012, k384x8=0.0)
    r.luck = {"k384x6_2": 0.009, "k384x6_3": -0.009}
    r.train("k384x8_1", *nets)
    assert r.read()["standing"]["words"]["k384x6"] == "NOT SHOWN"
    r = Run(wf, tmp_path / "worse", monkeypatch, k384x6=0.009, k384x8=0.0)
    r.luck = {"ours_2": 0.008, "k384x6_2": 0.009, "ours_3": -0.008, "k384x6_3": -0.009}
    r.train("k384x8_1", *nets)
    got = r.read()["standing"]
    assert (got["words"]["k384x6"], got["compared"]["k384x6"]["interval_over_runs"][0] < 0) == ("LOSES", True)


def test_what_is_owed_with_two_nets_or_a_missing_control(wf: Any, tmp_path: Path, monkeypatch: Patch) -> None:
    first, both = {"ours_1", "ours_2", "ours_3", "flat_1", "big_1"}, {"flat": "owed 2", "big": "owed 2"}
    assert wf.owed(both, first) == ["flat_2", "big_2"]         # two nets go on together, one seed at a time
    assert wf.owed({"flat": "owed 2", "big": "owed 3"}, first | {"big_2"}) == ["flat_2"]   # a seed that one net has is not asked for again
    assert wf.owed({"flat": "owed 2", "big": "LOSES"}, first - {"ours_2"} | {"flat_2"}) == ["ours_2", "flat_3"]   # a net without its control is no pair
    r = Run(wf, tmp_path, monkeypatch, k384x6=-0.02, k384x8=-0.031)
    r.train(*(f"{n}_{s}" for s in (1, 2, 3) for n in ("ours", "k384x6")), "k384x8_1", "k384x8_2")
    got = r.read()["standing"]
    assert (got["words"], got["owed"], got["winners"]) == ({"k384x6": "WINS", "k384x8": "owed 3"}, ["k384x8_3"], [])   # no match before every seed is there


def test_a_net_alone_trains_two_seeds_at_once_and_none_is_forgotten(wf: Any, tmp_path: Path, monkeypatch: Patch, capsys: pytest.CaptureFixture[str]) -> None:
    r = Run(wf, tmp_path, monkeypatch, k384x6=-0.02, k384x8=0.0)
    monkeypatch.setattr(wf, "LEFT_OUT", {"big": "not trained"})
    chosen = wf.choose({"nets": {n: {"generation_cost": c} for n, c in COSTS.items()}, "notes": []}, "k", "ours")
    _write(r.run / "depth/depth.json", chosen | {"branch": {"k_minus_ours": [0.01, 0.014, 0.012]}})
    r.train("ours_1", "ours_2", "ours_3")                      # run BTS trained all three controls
    assert r.next(capsys) == ["k384x6_1"]
    (r.run / "k384x6_1").mkdir()
    (r.run / "k384x6_1/broke.jsonl").write_text('{"generation": 7}\n' * 2)   # it breaks in its first seed: no loss to compare with k's
    got = r.read()
    assert (got["verdict"], got["standing"]["words"], got["reported"]["minus_k_of_bts"]) == ("NO WINNER", {"k384x6": "LOSES"}, {})
    (r.run / "k384x6_1/broke.jsonl").unlink()
    r.train("k384x6_1")
    assert r.next(capsys) == ["k384x6_2", "k384x6_3"]
    r.train("k384x6_3")                                        # its second seed has failed, or was stopped
    assert (r.next(capsys), r.read()["verdict"]) == (["k384x6_2"], "NOT FINISHED")
    assert r.read()["reported"]["minus_k_of_bts"]["k384x6"] == pytest.approx({"1": -0.03, "3": -0.032}, abs=1e-6)   # each seed with BTS's own
    r.train("k384x6_2")
    got = r.read()
    assert (got["verdict"], list(got["left_out"]), got["standing"]["words"]) == ("MATCH OWED: k384x6_1", ["big"], {"k384x6": "WINS"})
    assert got["reported"]["minus_k_of_bts"]["k384x6"] == pytest.approx({"1": -0.03, "2": -0.034, "3": -0.032}, abs=1e-6)
    _write(r.run / "depth/depth.json", {"nets": [], "big": "k384x8", "opponent": "ours", "generation_cost": {}})
    assert (r.next(capsys), r.read()["verdict"]) == ([], "NO WINNER")   # no shape was cheap enough: nothing trains


def test_a_worse_value_loss_does_not_win_and_big_scores_do_not_matter_without_links(wf: Any, tmp_path: Path, monkeypatch: Patch) -> None:
    r = Run(wf, tmp_path, monkeypatch, k384x6=-0.03, k384x8=0.0)
    r.train("ours_1", "k384x8_1", "ours_2", "ours_3")
    r.train("k384x6_1", "k384x6_2", "k384x6_3", value=0.004)   # every net here has attention scores of 75, above BTS's limit for links
    assert r.read()["standing"]["words"] == {"k384x6": "NOT SHOWN", "k384x8": "LOSES"}
    assert not wf.ran_away(r.run, "k384x6_1")
    (r.run / "k384x6_1").rename(r.run / "links384x4_1")
    assert wf.ran_away(r.run, "links384x4_1")
    _write(r.run / "depth/depth.json", {"nets": ["links384x4"], "big": None, "opponent": "ours", "generation_cost": {}})
    assert r.read()["standing"]["words"] == {"links384x4": "LOSES"}


def test_a_gradient_that_is_not_a_number_twice_in_one_place_ends_the_net(wf: Any, tmp_path: Path, monkeypatch: Patch, capsys: pytest.CaptureFixture[str]) -> None:
    r = Run(wf, tmp_path, monkeypatch, k384x6=-0.02, k384x8=-0.05)
    r.train("ours_1", "k384x6_1", "k384x8_1", "ours_2", "ours_3")
    (r.run / "scores/k384x8_1_w04.npz").unlink()
    for k in (3, 4):
        (r.run / f"k384x8_1/run/gen_000{k}/train/manifest.json").unlink()
    error, starts = "cannot discard a non-finite-gradient update", 0

    def bts_train(_a: argparse.Namespace) -> int:
        nonlocal starts
        starts += 1
        raise RuntimeError(error)

    monkeypatch.setattr(wf.bts, "cmd_train", bts_train)

    def start(arm: str) -> int:
        return wf.cmd_train(argparse.Namespace(run=str(r.run), arm=arm))

    assert (start("k384x8_1"), r.next(capsys)) == (6, ["k384x8_1"])       # once: it is started again, and the flat net waits for its second seed
    manifest = r.run / "k384x8_1/run/gen_0003/train/manifest.json"
    _write(manifest, {})
    assert (start("k384x8_1"), r.next(capsys)) == (6, ["k384x8_1"])       # another generation: not the same place
    manifest.unlink()
    assert (start("k384x8_1"), start("k384x8_1"), starts) == (0, 0, 3)    # twice in generation 3: ended, and not trained again
    assert r.next(capsys) == ["k384x6_2", "k384x6_3"]
    r.train("k384x6_2", "k384x6_3")
    got = r.read()
    assert (got["standing"]["words"], got["standing"]["winners"]) == ({"k384x6": "WINS", "k384x8": "LOSES"}, ["k384x6"])
    assert list(got["standing"]["broke"]) == ["k384x8_1"]
    assert "k384x8_1 has lost: a gradient was not a number, twice in generation 3" in capsys.readouterr().out
    (r.run / "k384x6_2/broke.jsonl").write_text((r.run / "k384x8_1/broke.jsonl").read_text())
    assert r.read()["standing"]["words"]["k384x6"] == "LOSES"             # also in its second seed, whatever the losses say
    (r.run / "k384x6_2/broke.jsonl").unlink()
    (r.run / "ours_2/run/gen_0004/train/manifest.json").unlink()
    assert [start("ours_2") for _ in range(3)] == [6, 6, 6]               # a control does not lose; the driver stops there
    error = "out of memory"
    with pytest.raises(RuntimeError, match="out of memory"):
        start("k384x6_2")
    assert not (r.run / "k384x6_2/broke.jsonl").exists()


def _pair(r: Run, net: str, form: str, *, weight: float = 1.0, row: int = 0, replays: tuple[int, int] | None = None, seconds: float = 20.0) -> None:
    """One half of a pair: two generations of 100 updates. ``replays``: how many updates of the pass and of the average were replayed."""
    folder = r.wf.pair_folder(r.run, net, form)
    (folder / f"{net}_1").mkdir(parents=True, exist_ok=True)
    (folder / "seconds.jsonl").write_text("".join(json.dumps({"window": k, "seconds": seconds}) + "\n" for k in (1, 2)))
    for k in (1, 2):
        train = folder / f"{net}_1/run/gen_000{k}/train"
        counts = {} if replays is None else {"cuda_graphs": {"replayed": replays[0], "average": {"replayed": replays[1]}}}
        _write(train / "manifest.json", {"summary": {"updates": 100, **counts}})
        np.savez(train / "presented.npz", gen=np.full(50, k), row=np.arange(50) + row)
        for name in ("model.pt", "model_avg.pt", "weight_average_state.pt"):
            torch.save({"w": torch.full((3,), weight if name != "model.pt" else 1.0), "step": k}, train / name)


def test_a_pair_decides_whether_a_shape_uses_the_recorded_pass(wf: Any, tmp_path: Path, monkeypatch: Patch, capsys: pytest.CaptureFixture[str]) -> None:
    r = Run(wf, tmp_path, monkeypatch, k384x6=-0.02, k384x8=0.0)
    where = argparse.Namespace(run=str(r.run), inputs=str(r.inputs))
    assert (wf.pair_nets(r.run, r.inputs), wf.cmd_agree(where), wf.cmd_pair_nets(where)) == ([], 10, 10)      # no permission
    (r.inputs / "recorded_pass").write_text("")
    assert wf.pair_nets(r.run, r.inputs) == ["k384x6", "k384x8", "ours"]
    (r.run / "ours_2").mkdir()
    assert wf.pair_nets(r.run, r.inputs) == ["k384x6", "k384x8"]
    good: dict[str, Any] = {"replays": (98, 100), "seconds": 15.0}
    _pair(r, "k384x6", "plain")
    assert not wf.compare(r.run, "k384x6")["graphs"]           # one half only
    _pair(r, "k384x6", "graphs", **good)
    assert wf.compare(r.run, "k384x6")["graphs"]
    cases: list[tuple[dict[str, Any], str]] = [
        ({"weight": 1.0001}, "2 of 6 values differ"), ({"row": 1}, "other rows"), ({"replays": (97, 100)}, "wrong replays"),
        ({"replays": (98, 99)}, "wrong replays"), ({"replays": None}, "wrong replays"), ({"seconds": 20.0}, "not faster")]
    for wrong, why in cases:
        _pair(r, "k384x8", "plain")
        _pair(r, "k384x8", "graphs", **{**good, **wrong})
        got = wf.compare(r.run, "k384x8")
        assert (got["graphs"], got["why"]) == (False, why)
    _pair(r, "k384x8", "plain", replays=(98, 100))
    _pair(r, "k384x8", "graphs", **good)
    assert wf.compare(r.run, "k384x8")["why"] == "wrong replays"   # a plain half that was not plain
    _pair(r, "k384x8", "plain")
    halves = {form: wf.pair_folder(r.run, "k384x8", form) / "k384x8_1/run/gen_0002/train" for form in ("plain", "graphs")}
    _write(halves["graphs"] / "manifest.json", {"summary": {"updates": 100, "cuda_graphs": {"replayed": 98, "average": {"replayed": 99}}}})
    assert wf.compare(r.run, "k384x8")["why"] == "wrong replays"   # in one of the two windows
    for more in halves.values():                                   # a value that only one half has
        _pair(r, "k384x8", "plain")
        _pair(r, "k384x8", "graphs", **good)
        torch.save({"w": torch.ones(3), "step": 2, "more": 1}, more / "model.pt")
        assert wf.compare(r.run, "k384x8")["why"].startswith("1 of ")
    _pair(r, "k384x8", "plain")
    (halves["graphs"] / "manifest.json").unlink()
    assert wf.compare(r.run, "k384x8") == {"graphs": False, "why": "the pair is not complete"}
    assert not wf.with_graphs(r.run, "k384x6")                 # nothing is decided yet
    assert wf.cmd_agree(where) == 0
    assert [wf.with_graphs(r.run, net) for net in ("k384x6", "k384x8", "ours")] == [True, False, False]
    assert wf.pair_nets(r.run, r.inputs) == []
    (r.run / "pairs/pairs.json").unlink()
    r.train("ours_1")
    (r.run / "ours_1").rename(tmp_path / "earlier")
    (r.run / "ours_1").symlink_to(tmp_path / "earlier")
    assert wf.pair_nets(r.run, r.inputs) == ["k384x6", "k384x8"]
    r.train("k384x6_1")
    assert wf.pair_nets(r.run, r.inputs) == []                 # too late: a net of this run has begun
    capsys.readouterr()


def test_the_pair_step_trains_two_windows_in_the_asked_form(wf: Any, tmp_path: Path, monkeypatch: Patch, capsys: pytest.CaptureFixture[str]) -> None:
    ran: list[tuple[str, int, bool]] = []

    def do_train(args: argparse.Namespace, run_dir: Path, k: int) -> None:
        ran.append((args.command, k, args.cuda_graphs))
        _write(run_dir / f"gen_{k:04d}/train/manifest.json", {})

    def context(y: argparse.Namespace) -> dict[str, Any]:
        args = argparse.Namespace(command="setup", cuda_graphs=False)
        return {"first": y.first, "run_dir": Path(y.run) / y.arm / "run", "args": {1e-3: args}, "plan": {"lr": 1e-3}, "loop": argparse.Namespace(do_train=do_train)}

    monkeypatch.setattr(wf.bts, "arm_context", context)
    monkeypatch.setattr(wf.bn, "arm_context", None)
    monkeypatch.setattr(wf.bn, "gate", lambda _device: None)
    monkeypatch.setattr(wf.bn, "cmd_setup", lambda y: Path(y.run).mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(wf.bn, "sealed_arm", lambda c: {"windows": [{"window": k} for k in range(1, c["first"] + 1)]})

    def pair(form: str, *, prepare: bool = False) -> int:
        return wf.cmd_pair(argparse.Namespace(run=str(tmp_path), arm="k384x6", form=form, prepare=prepare, device="cpu"))

    assert (pair("plain", prepare=True), ran) == (0, [])
    (tmp_path / "STOP").touch()
    assert (pair("plain"), ran) == (9, [])
    (tmp_path / "STOP").unlink()
    assert (pair("plain"), pair("graphs"), pair("graphs")) == (0, 0, 0)       # what has been trained is not trained again
    assert ran == [("train", 1, False), ("train", 2, False), ("train", 1, True), ("train", 2, True)]
    assert len((wf.pair_folder(tmp_path, "k384x6", "graphs") / "seconds.jsonl").read_text().splitlines()) == 2
    capsys.readouterr()


def test_the_switch_is_set_for_the_training_only_and_checked_afterwards(wf: Any, tmp_path: Path, monkeypatch: Patch) -> None:
    r = Run(wf, tmp_path, monkeypatch, k384x6=-0.02, k384x8=0.0)
    _write(r.run / "pairs/pairs.json", {"graphs": {"k384x6": True, "k384x8": False}})
    monkeypatch.setattr(wf, "bts_arm_context", lambda _a: {"args": {lr: argparse.Namespace(cuda_graphs=False) for lr in (1e-3, 2.5e-4)}})

    def switched(command: str, arm: str) -> set[bool]:
        c = wf.arm_context(argparse.Namespace(command=command, run=str(r.run), arm=arm))
        return {args.cuda_graphs for args in c["args"].values()}

    assert (switched("train", "k384x6_2"), switched("train", "k384x8_1"), switched("train", "ours_2")) == ({True}, {False}, {False})
    assert switched("setup", "k384x6_1") == switched("wall", "k384x6_1") == {False}
    r.train("ours_1", "k384x6_1", "k384x8_1")
    assert r.read()["problems"] == [f"k384x6_1: window {k} did not train with the recorded pass" for k in (1, 2, 3, 4)]

    def write_counts(arm: str, average: int) -> None:
        for f in sorted((r.run / arm).glob("run/gen_*/train/manifest.json")):
            m = json.loads(f.read_text())
            _write(f, m | {"summary": m["summary"] | {"cuda_graphs": {"replayed": UPDATES - 2, "average": {"replayed": average}}}})

    write_counts("k384x6_1", UPDATES)
    got = r.read()
    assert (got["problems"], got["recorded_pass"]["graphs"]) == ([], {"k384x6": True, "k384x8": False})
    (r.run / "ours_1").rename(tmp_path / "earlier")            # a net of an earlier run trained as that run decided
    (r.run / "ours_1").symlink_to(tmp_path / "earlier")
    write_counts("ours_1", UPDATES)
    assert r.read()["problems"] == []
    write_counts("k384x8_1", UPDATES)
    assert r.read()["problems"] == [f"k384x8_1: window {k} did not train plainly" for k in (1, 2, 3, 4)]


def test_the_table_of_false_passes(wf: Any) -> None:
    """The record's table, computed from the tool's lines: the first match and the mean of both are jointly normal."""
    text = (RECORDS / "2026-12-23-wide-flat-net.md").read_text()
    x = np.linspace(-9, 9, 20001)
    weight = np.exp(-x * x / 2) / math.sqrt(2 * math.pi) * (x[1] - x[0])

    def passes(lead: float, lines: dict[str, float], luck: float = 10.0) -> float:
        se = math.sqrt(10.9**2 + 2 * luck**2)                  # a match holds two trained nets
        first = lead + se * x
        tail = np.array([0.5 * math.erfc(z / math.sqrt(2)) for z in (2 * lines["both"] - first - lead) / se])
        return float((weight * tail)[first >= lines["first"]].sum())

    flat, big, leads = wf.RULE["flat"], wf.RULE["big"], (0, 15, 30, 45, 60)
    assert [100 * passes(z, flat) for z in leads] == pytest.approx([2.6, 22.4, 65.8, 93.9, 99.6], abs=0.06)
    assert "| **`flat`: +10, then pooled +24** | **2.6%** | 22% | **66%** | 94% | 99.6% |" in text
    assert [100 * passes(z, big) for z in leads] == pytest.approx([0, 0.17, 3.7, 24.9, 64.7], abs=0.06)
    assert "| **`big`: +50, then pooled +50** | 0.00% | 0.2% | 4% | 25% | 65% |" in text
    other = [passes(z, flat, luck) for luck in (5.0, 15.0) for z in (0, 30)]
    assert "With 5 Elo a net, the two numbers for `flat` are {:.1%} and {:.0%}, with 15 Elo {:.1%} and {:.0%}.".format(*other) in text
    lower, higher = ([passes(z, {"first": 10.0, "both": line}) for z in (0, 30)] for line in (20.0, 29.0))
    assert "+20 gives {:.1%} and {:.0%}, +29 gives {:.1%} and {:.0%}".format(*lower, *higher) in text


def test_the_record_and_the_tool_agree(wf: Any, monkeypatch: Patch) -> None:
    text = (RECORDS / "2026-12-23-wide-flat-net.md").read_text()
    rule = wf.RULE
    assert (rule["most"], rule["behind"], rule["flat"], rule["big"]) == (1.05, 0.020, {"first": 10.0, "both": 24.0}, {"first": 50.0, "both": 50.0})
    assert "| First match, seed 1: go on to the second from | +10 | +50 |" in text
    assert "give **at least +24**, and their interval lies above zero | both pooled give **at least +50**" in text
    assert "`big` starts 0.020 behind" in text
    assert (rule["win_seeds"], rule["pairs"], list(wf.LEFT_OUT)) == (3, 4.303, ["big"])
    assert "is 4.303 times their standard deviation divided by √3, and 1.96 standard errors over whole games, added in squares" in text
    k = [0.009170566062401742, 0.013808856478596976, 0.012299174188910023]                    # run BTS's k minus ours, seed by seed
    monkeypatch.setattr(wf.bts, "contrast", lambda *_a: {"seeds": 3, "by_seed": k, "policy": sum(k) / 3, "games_standard_error": 0.0012531249, "low": 0, "high": 0})
    x = wf.against(Path(), "k", "ours", ["1", "2", "3"], 71)
    assert f"({x['policy']:+.4f} [{x['low']:+.4f}, {x['high']:+.4f}])" in text
    assert wf.bts.RULE["drop"] - rule["behind"] == pytest.approx(-0.010)
    rows = [line for line in text.splitlines() if line[:4] in ("| 2.", "| 3.", "| 4.", "| 5.")]
    for row, (design, opponent) in zip(rows, (("links", "b6"), ("k", "k"), ("ours", "ours"), ("k", "ours")), strict=True):
        cells = row.split("|")
        flats, big = wf.NETS[design]
        for nets, cell in ((flats, cells[3]), ((big,), cells[4])):
            assert [f"{w} × {b}" for _, w, b in map(wf.parts_of, nets)] == [s.split(" (")[0].strip() for s in cell.split(",") if "×" in s]
        assert cells[5].strip(" *`") == opponent
    assert ", ".join(map(str, wf.REGISTERED["seeds"].values())) in text
    assert wf.bts.REGISTERED is wf.REGISTERED
    assert wf.REGISTERED["train_flags"] == wf.bn.REGISTERED["train_flags"]
    for cost, need in ((1.05, "7 to 10"), (1.313, "40 to 58"), (1.359, "45 to 65"), (1.413, "50 to 74")):
        now = 2 * 160 * math.log(cost)
        assert f"{now / 2.2:.0f} to {now / 1.5:.0f}" == need
        assert need in text


def test_two_matches_are_pooled_over_their_openings(wf: Any) -> None:
    one, two = _pairs(20.0, "1"), _pairs(30.0, "2")
    both = wf.pooled([one, two])
    assert (both["pairs"], round(both["elo"], 1)) == (800, 25.0)
    assert both["elo"] - both["low"] == pytest.approx(15.2, abs=0.1)
    same = wf.pooled([one, _pairs(30.0, "1")])                 # the same openings went well in both: that is one observation, not two
    assert same["elo"] - same["low"] == pytest.approx(21.4, abs=0.2)
    assert wf.match_word([{"elo": 24.0, "low": 2.0, "problems": []}] * 2, {"elo": 24.1, "low": -1.0}, wf.RULE["flat"]) == "STOP"
    with pytest.raises(SystemExit):
        wf.pooled([one, {("other",): 0.5}])


# ---------------------------------------------------------------- the verdict

EVIDENCE = SOURCE / "2026-12-23-wide-flat-net"
SEEDS = "123"


def _evidence(name: str) -> dict[str, Any]:
    return json.loads((EVIDENCE / f"{name}.json").read_text())


def _verdict() -> str:
    return (RECORDS / "2026-12-23-wide-flat-net.md").read_text().split("\n## Verdict, 2026-12-24: NO WINNER\n")[1]


def _signed(x: float, digits: int = 4) -> str:
    return f"{x:+.{digits}f}".replace("-", "−")


def _cells(text: str, start: str) -> list[str]:
    (line,) = [x for x in text.splitlines() if x.startswith(start)]
    return [x.strip(" *") for x in line.strip("|").split("|")]


def test_the_verdicts_losses_are_those_of_the_readings(wf: Any) -> None:
    """Every number of the two tables of losses, from the losses of the single nets; and the run's own decision says the same."""
    read, decision, text = _evidence("readings"), _evidence("decision"), _verdict()
    losses = read["loss_on_new_rows_after_generation"]

    def apart(net: str, other: str, kind: str = "policy", after: int = 71) -> list[float]:
        return [losses[f"{net}_{s}"][str(after)][kind] - losses[f"{other}_{s}"][str(after)][kind] for s in SEEDS]

    def interval(d: list[float], games: float) -> str:
        mean, half = statistics.mean(d), math.hypot(1.96 * games, wf.RULE["pairs"] * statistics.stdev(d) / math.sqrt(3))
        return f"{_signed(mean)} [{_signed(mean - half)}, {_signed(mean + half)}]"

    def level(net: str, kind: str) -> str:
        return f"{statistics.mean(losses[f'{net}_{s}']['71'][kind] for s in SEEDS):.4f}"

    games = read["games_standard_error"]
    flat, k = apart("k384x6", "ours"), apart("k384x6", "k")
    assert _cells(text, "| policy |") == ["policy", level("ours", "policy"), level("k384x6", "policy"), ", ".join(map(_signed, flat)), interval(flat, games["k384x6 minus ours"])]
    value = apart("k384x6", "ours", "value")
    assert _cells(text, "| value |") == ["value", level("ours", "value"), level("k384x6", "value"), ", ".join(map(_signed, value)), _signed(statistics.mean(value))]
    assert _cells(text, "| on new rows |") == ["on new rows", level("k", "policy"), level("k384x6", "policy"), ", ".join(map(_signed, k)), interval(k, games["k384x6 minus k"])]
    trend = [_signed(statistics.mean(apart("k384x6", "ours", after=n))) for n in (18, 36, 53, 71)]
    assert f"the mean difference was {', '.join(trend[:3])} and {trend[3]}" in text
    gaps = {n: statistics.mean(losses[f"{n}_{s}"]["71"]["policy"] - read["policy_loss_on_trained_rows"][f"{n}_{s}"] for s in SEEDS) for n in ("k384x6", "ours", "k")}
    assert "by {k384x6:.4f} in `flat`, {ours:.4f} in `ours` and {k:.4f} in `k`".format(**gaps) in text
    assert f"varied by {statistics.stdev(flat):.4f} from seed to seed" in text
    top = read["largest_attention_score"]["k384x6_3"]
    assert f"was above 60 in {top['generations_above_60']} of 71 generations and reached {top['most']:.1f} in the {top['in_generation']}th" in text

    ran = decision["standing"]["compared"]["k384x6"]
    assert (decision["verdict"], decision["problems"], decision["matches"], decision["standing"]["words"]) == ("NO WINNER", [], {}, {"k384x6": "NOT SHOWN"})
    assert ran["by_seed"] == pytest.approx(flat, abs=1e-6)
    assert list(decision["reported"]["minus_k_of_bts"]["k384x6"].values()) == pytest.approx(k, abs=1e-6)
    assert interval(flat, games["k384x6 minus ours"]) == f"{_signed(ran['policy'])} [{_signed(ran['low'])}, {_signed(ran['high'])}]"     # the run drew games, the readings did not
    low, high = ran["interval_over_runs"]
    assert f"[{_signed(low)}, {_signed(high)}]" in text


def test_the_verdicts_costs_are_those_of_the_readings(wf: Any) -> None:
    cost, text = _evidence("readings")["cost"], _verdict()
    sizes, bts = cost["forward_batch_sizes"], wf.bts

    def search(net: str) -> float:
        rounds = [[sum(k * float(np.interp(n, sizes, r)) for n, k in bts.MIX.items()) for r in cost["forward_ms_by_round"][x]] for x in (net, "ours")]
        return statistics.median(a / b for a, b in zip(*rounds, strict=True))

    def update(net: str) -> float:
        return bts.update_ms(cost["launches"][net], cost["launches"]["ours"], statistics.median(cost["training_pass_ms"][net]))

    c = {n: bts.cost(search(n), update(n) / update("ours")) for n in cost["launches"]}
    assert c == pytest.approx(_evidence("decision")["standing"]["generation_cost"], abs=1e-4)
    assert f"`flat` {c['k384x6']:.3f}, 384 × 5 with the small smolgen {c['k384x5']:.3f}, `big` {c['k384x8']:.3f}" in text
    assert _cells(text, "| cost of a generation |")[1:3] == [f"{c['k']:.2f}", f"{c['k384x6']:.2f}"]
    assert f"it costs {c['k384x6'] / c['k'] - 1:.0%} more" in text
    assert all(abs(search(n) / known - 1) < 0.01 for n, known in wf.KNOWN.items() if n in c)
    card = statistics.median(cost["training_pass_ms"]["k384x6"]) / statistics.median(cost["training_pass_ms"]["ours"])
    assert f"takes {card:.2f} times as long as ours" in text
    assert f"would cost {bts.cost(search('k384x6'), card):.2f}, above the limit of 1.05" in text
    blocks = cost["learned_numbers_in_blocks"]
    assert f"with {blocks['k384x6'] / blocks['ours']:.1f} times the numbers in its blocks" in text
    assert cost["learned_numbers"] == {n: wf.PARAMETERS[n] for n in cost["learned_numbers"]}


def test_the_raw_files_are_named_by_what_they_are() -> None:
    """The tools that ran are the copies in this repository, and the files that the verdict rests on are in the manifest."""
    ids, text = _evidence("identities"), _verdict()

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    sealed, raw = ids["seal"]["files"], ids["raw_files"]
    for name, slug in (("gr_tool", "2026-12-21-grow-12-blocks-replay"), ("bn_tool", "2026-12-23-bigger-net-stage1"), ("bts_tool", "2026-12-23-small-bt6"),
                       ("read_cell", "2026-12-23-nets-side-by-side"), ("wf_tool", EVIDENCE.name)):
        assert digest(SOURCE / slug / f"{name}.py.txt") == sealed[f"scripts/{name}.py"], name
    assert digest(EVIDENCE / "decision.json") == raw["run/decision.json"]["sha256"]
    assert f"(sha256 `{raw['run/decision.json']['sha256'][:16]}…`)" in text
    assert all(f"`{ids[x]}`" in text for x in ("bank", "pin"))
    assert {x["sha"] for n, x in _evidence("decision")["code"].items() if n.startswith("k384x6")} == {ids["pin"]}
    scores = {f"run/scores/{n}_{s}_w{w}.npz" for n in ("k384x6", "ours") for s in SEEDS for w in (18, 36, 53, 71)}
    assert scores | {"run/scores/rows.npz", "run/depth/cost_1.json"} <= set(raw)
    others = ids["read_from_other_runs"]["SMALL-BT6-20261223"]
    assert others["run/scores/rows.npz"] == raw["run/scores/rows.npz"]
    assert others["run/decision.json"]["sha256"] == digest(SOURCE / "2026-12-23-small-bt6/decision.json")
    assert all(len(f["sha256"]) == 64 for f in (*raw.values(), *others.values()))
