"""docs/experiments/2026-12-24-share-card.md: its numbers and words are the record's, no bad word is played away, and its driver goes that way with stand-in children."""
from __future__ import annotations

import argparse
import errno
import fcntl
import importlib.util
import json
import os
import random
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests._child_env import gpu_free_env

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs/experiments/2026-12-24-share-card.md"
SOURCES = {"sharecard": "2026-12-24-share-card", "turnlog": "2026-12-24-share-card", "playcount": "2026-12-24-player-count"}
KNOWN: list[dict[str, Any]] = [{"generation": 5 + h, "learn": 4 + h, "games": 3840, "rows": 74000, "net_sha256": f"net{h}", "digest": f"rows{h}", "games_sha256": f"games{h}", "openings": f"openings{h}",
          "updates": 274} for h in (0, 1)]
NEVER = float("inf")


def _bank(folder: Path) -> Path:
    """The scripts under the names that they have in the bank."""
    for name, record in SOURCES.items():
        shutil.copyfile(ROOT / f"docs/experiments/source/{record}/{name}.py.txt", folder / f"{name}.py")
    return folder


def _load(folder: Path, name: str) -> Any:
    loader = SourceFileLoader(f"{name}_of_the_share_card_record", str(folder / f"{name}.py"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def share(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    """The driver and its rule. The free memory of the machine that runs the tests is no part of them: a CI runner has less than the driver asks for."""
    bank = _bank(tmp_path_factory.mktemp("bank"))
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(bank))
        module = _load(bank, "sharecard")
        patch.delitem(sys.modules, "playcount")
        assert module.pc.free_mib() > 0
        patch.setattr(module.pc, "free_mib", lambda: 40_000)
        yield module


# ---------------------------------------------------------------- made-up cells

def _turns(first: float, *speeds: tuple[float, float]) -> list[list[float]]:
    """The turns of six players that play in step: 160 of them, each a second long for a crew alone. ``speeds``: (until, how fast)."""
    out, now, left = [], first, 1.0
    for until, speed in speeds:
        while len(out) < 160 and now + left / speed <= until:
            now, left = now + left / speed, 1.0
            out.append(now)
        if len(out) < 160:
            left, now = left - (until - now) * speed, until
    return [out] * 6


def _crew(h: int, launched: float, first: float, turns: list[list[float]]) -> dict[str, Any]:
    known, played = KNOWN[h], turns[0][-1]
    return {"launched": launched, "ready": [first - 2.0] * 6, "first": [first - 1.0, first - 1.0, first, first, first + 1.0, first + 1.0], "played": played, "sealed": played + 3.0,
            "turns": turns, "generation": known["generation"], "games": known["games"], "net": known["net_sha256"], "digest": known["digest"], "games_sha256": known["games_sha256"],
            "openings": known["openings"], "forward_form_realised": "lean16_compiled", "compiled_forward": [{"programs": 7, "from_disk": 7}] * 6, "timing_independent": True,
            "paused_seconds": 0.0, "buffer_full_flushes": 0, "collect_procs": 6, "rows": 74000, "plies": 300000, "draw_rate": 0.1, "leaf_cache": None}


def _learner(h: int, released: float, seconds: float) -> dict[str, Any]:
    return {"generation": KNOWN[h]["learn"], "updates": KNOWN[h]["updates"], "rows_ahead": [KNOWN[h]["learn"] - 1], "ledger_ahead": True, "released": released, "build": released + 9.0,
            "updating": released + 15.0, "updated": released + seconds - 7.0, "done": released + seconds, "net": {"values": 800, "different": 0, "some": []}}


def _programs(share: Any, folder: Path) -> str:
    """The line's compiled programs, as small as can be: a graph, a kernel whose list names its files where they were once made, and the graphics driver's store. -> the digest"""
    (folder / "inductor").mkdir(parents=True)
    (folder / "inductor/graph").write_text("a graph")
    (folder / "cuda").mkdir()
    (folder / "cuda/index").write_text("finished code")
    (folder / "triton/k1").mkdir(parents=True)
    (folder / "triton/k1/k1.cubin").write_text("a kernel")
    (folder / "triton/k1/__grp__k1.json").write_text('{"child_paths": {"k1.cubin": "/gone/forward-cache/triton/k1/k1.cubin"}}')
    return share.tree(folder)


def _cell(name: str, crews: dict[str, Any], learner: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"cell": name, "finished": True, "why": "", "others": False, "zero": 0.0, "crews": crews, "learner": learner, "silent": [], "neighbours": {},
            "card": {"card_peak_mib": 16000, "card_before_mib": 3400, "looks": 300, "load": 5.0}, "least_free_mib": 50000, "over_the_card_limit_mib": 0}


def _half(h: int, *, r: float = 1.0, v: float = 41.0 / 47.0, learn: tuple[float, float] = (65.0, 75.0), loading: float = 1.0, slow: float = 1.0) -> dict[str, dict[str, Any]]:
    """One half in which a crew plays for 160 s alone, two crews do ``r`` times the work of one, and a crew has the speed ``v`` beside a learn step that takes so long
    alone and beside a crew, and ``loading`` beside a crew that loads. As given here: the numbers of the record's example. ``slow``: the speed of the whole machine
    during T and L."""
    a = _turns(27.0, (120.0, slow), (148.0, slow * loading), (NEVER, slow * r / 2.0))
    b = _turns(148.0, (a[0][-1], slow * r / 2.0), (NEVER, slow))
    beside = _turns(28.0, (learn[1], slow * v), (NEVER, slow))
    return {f"S{h}": _cell(f"S{h}", {"a": _crew(h, 0.0, 27.0, _turns(27.0, (NEVER, 1.0)))}, _learner(h, 191.0, learn[0])),
            f"T{h}": _cell(f"T{h}", {"a": _crew(h, 0.0, 27.0, a), "b": _crew(h, 120.0, 148.0, b)}),
            f"L{h}": _cell(f"L{h}", {"a": _crew(h, 0.0, 28.0, beside)}, _learner(h, 0.0, learn[1]))}


def _cells(**what: Any) -> dict[str, dict[str, Any]]:
    return {**_half(0, **what), **_half(1, **what)}


def _timeline(share: Any, half: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return share.timeline(*(half[f"{k}0"] for k in "STL"))


# ---------------------------------------------------------------- the numbers

def test_the_records_example_worked_by_hand(share: Any) -> None:
    """A crew alone plays for 160 s. In T the first plays from 27 to 226 and the second from 148 to 347: while both play, each has half the speed. In L the crew has 41/47
    of its speed until the learn step is over, and ends at 194."""
    half = _half(0)
    assert [half["T0"]["crews"][w]["played"] for w in "ab"] == pytest.approx([226.0, 347.0])
    assert half["L0"]["crews"]["a"]["played"] == pytest.approx(194.0)
    got, check = _timeline(share, half), share.CHECK_S
    assert got["play_alone_s"] == 160.0
    assert got["r"] == pytest.approx(1.0)
    assert got["crew_beside_the_learner"] == pytest.approx(41.0 / 47.0)
    assert got["crew_beside_a_loading_crew"] == pytest.approx(1.0)
    assert got["a_job_without_its_play_s"] == pytest.approx({"load": 28.0, "seal": 3.0, "check": check, "learn": 75.0, "all": 106.0 + check})
    today, beside, lanes = (got["seconds_a_generation"][k] for k in share.SETTINGS)
    assert share.BLOCK == 12
    assert today == pytest.approx(190.0 + check + 65.0)
    # check and learn step end before the crew, which is slowed by them from its first move on
    assert beside == pytest.approx(191.0 + 6.0 / 47.0 * (check + 75.0 - 28.0) + (check + 65.0) / 12)
    # with r = 1 what a job does without its crew's play costs nothing, but at the ends of a block
    assert lanes == pytest.approx(160.0 + 6.0 / 47.0 * (check + 75.0) + (106.0 + check) / 12)
    text = RECORD.read_text()
    assert f"| {round(today)} | {round(beside)} | {round(lanes)} |" in text, (today, beside, lanes)
    rest = 106.0 + check
    needed = (160.0 + 6.0 / 47.0 * (check + 75.0) - rest) / (beside / share.MARGIN - rest - rest / 12)
    assert f"need `r` of about {needed:.2f}" in text, needed


def test_the_estimated_check_hardly_matters(share: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ratios = []
    for check in (2.0, share.CHECK_S, 8.0):
        monkeypatch.setattr(share, "CHECK_S", check)
        today, beside, lanes = _timeline(share, _half(0))["seconds_a_generation"].values()
        ratios.append((today / beside, today / lanes, beside / lanes))
    assert ratios[0] == pytest.approx(ratios[1], rel=0.01)
    assert ratios[2] == pytest.approx(ratios[1], rel=0.01)


def test_a_slower_machine_in_one_cell_does_not_change_the_speeds(share: Any) -> None:
    """The same games once took a tenth longer in another cell. So a speed is read against a crew alone in the same cell. What is left here is that a turn during
    which the speed changed is taken as even: these turns are a second long and more, and the shortest time that is read is about 70 s."""
    got, same = _timeline(share, _half(0, r=0.9, slow=0.88)), _timeline(share, _half(0, r=0.9))
    speeds = [(x["r"], x["crew_beside_the_learner"], x["crew_beside_a_loading_crew"]) for x in (got, same)]
    assert speeds[0] == pytest.approx((0.9, 41.0 / 47.0, 1.0), abs=5e-3)
    assert speeds[1] == pytest.approx(speeds[0], abs=5e-3)
    assert got["alone_over_S"] == pytest.approx({"T": 0.88, "L": 0.88}, abs=5e-3)
    assert got["seconds_a_generation"] == pytest.approx(same["seconds_a_generation"], abs=1.0)


def test_a_time_alone_counts_from_five_seconds_on(share: Any) -> None:
    """In T there are two, and each of them may be missing: the second when one player of the second crew ends long before the others, as in a tiny crew. S stands for both."""
    half = _half(0, r=0.9, slow=0.9)
    crews = half["T0"]["crews"]
    assert [x[0] for x in share.spans(half["T0"])["alone"]] == ["a", "b"]
    for k in "STL":
        for crew in half[f"{k}0"]["crews"].values():
            crew["turns"] = [*crew["turns"][:5], crew["turns"][5][:50]]
    first_end = crews["a"]["turns"][5][-1]
    assert first_end < crews["b"]["launched"]
    assert crews["b"]["turns"][5][-1] < crews["a"]["played"]
    assert share.spans(half["T0"])["alone"] == [("a", share.at_play(crews["a"])[0], first_end)]
    assert not [p for p in share.problems("T0", half["T0"], KNOWN[0]) if "alone" in p]
    crews["b"]["launched"] = share.at_play(crews["a"])[0] + 4.9
    assert share.spans(half["T0"])["alone"] == []
    assert share.speeds(half["T0"], half["S0"]["crews"]["a"]["turns"])["alone"] == 1.0


def test_the_work_of_both_crews_counts_when_one_is_slower(share: Any) -> None:
    """The first has 0.6 of its speed while both play, the second 0.3."""
    half = _half(0)
    a = _turns(27.0, (148.0, 1.0), (NEVER, 0.6))
    b = _turns(148.0, (a[0][-1], 0.3), (NEVER, 1.0))
    half["T0"]["crews"] = {"a": _crew(0, 0.0, 27.0, a), "b": _crew(0, 120.0, 148.0, b)}
    assert _timeline(share, half)["r"] == pytest.approx(0.9, abs=0.02)          # these turns last up to 3 s, and one that is cut is taken as even


def test_both_play_only_until_one_of_them_ends(share: Any) -> None:
    """The second crew takes nearly all of the card and ends first; the other then plays on alone."""
    cells = _cells()
    a, b = _turns(27.0, (148.0, 1.0), (348.0, 0.01), (NEVER, 1.0)), _turns(148.0, (NEVER, 0.8))
    assert (a[0][-1], b[0][-1]) == pytest.approx((385.0, 348.0))
    cells["T0"]["crews"] = {"a": _crew(0, 0.0, 27.0, a), "b": _crew(0, 120.0, 148.0, b)}
    got = share.decide(cells, {}, KNOWN)
    assert got["problems"] == []
    assert got["halves"][0]["r"] == pytest.approx(0.81, abs=0.01)
    assert got["halves"][0]["alone_over_S"]["T"] == pytest.approx(1.0, abs=0.01)
    assert [x[0] for x in share.spans(cells["T0"])["alone"]] == ["a", "a"]
    assert next(iter(share.another_way(Path(), cells, KNOWN))).startswith("half 0: by the stamps alone r 0.81 and")


def test_a_first_crew_that_loads_for_longer_than_the_lag_gives_no_speed_beside_a_loading_one(share: Any) -> None:
    """It begins to play at 180 s, when the second has long begun: nobody played while that one loaded."""
    a = _turns(180.0, (NEVER, 0.5))
    b = _turns(148.0, (180.0, 1.0), (a[0][-1], 0.5), (NEVER, 1.0))
    cell = _cell("T0", {"a": _crew(0, 0.0, 180.0, a), "b": _crew(0, 120.0, 148.0, b)})
    assert share.problems("T0", cell, KNOWN[0]) == ["T0: a speed was read for less than 5 s: loading"]
    begins, ends = share.at_play(cell["crews"]["a"])
    assert all(x >= begins and y <= ends for v in share.spans(cell).values() for who, x, y in v if who == "a")
    assert {x for _, x, _ in share.spans(cell)["both"]} == {begins}


def test_the_time_beside_the_learn_step_begins_with_its_word(share: Any) -> None:
    """In a rehearsal that comes when every player has made a turn."""
    half = _half(0)
    half["L0"] = _cell("L0", {"a": _crew(0, 0.0, 28.0, _turns(28.0, (60.0, 1.0), (135.0, 0.5), (NEVER, 1.0)))}, _learner(0, 60.0, 75.0))
    assert _timeline(share, half)["crew_beside_the_learner"] == pytest.approx(0.5, abs=5e-3)


def test_a_learn_step_that_ends_before_the_play_begins_costs_the_crew_nothing(share: Any) -> None:
    half = _half(0)
    half["L0"] = _cell("L0", {"a": _crew(0, 0.0, 28.0, _turns(28.0, (NEVER, 1.0)))}, _learner(0, 0.0, 20.0))
    got = _timeline(share, half)
    assert got["seconds_a_generation"]["LEARNER BESIDE PLAY"] == pytest.approx(191.0 + (share.CHECK_S + 65.0) / 12)
    assert got["alone_over_S"]["L"] == pytest.approx(1.0)


def test_a_learn_step_that_takes_longer_than_the_play_sets_the_pace(share: Any) -> None:
    """Then the crew is never alone in that cell, and the cell counts all the same: S stands for a crew alone."""
    cells = _cells(v=0.8, learn=(65.0, 260.0))
    assert cells["L0"]["crews"]["a"]["played"] == pytest.approx(28.0 + 160.0 / 0.8)
    got = share.decide(cells, {}, KNOWN)
    assert got["problems"] == []
    for h in got["halves"]:
        assert h["crew_beside_the_learner"] == pytest.approx(0.8)
        assert h["seconds_a_generation"]["LEARNER BESIDE PLAY"] == pytest.approx(share.CHECK_S + 260.0 + (share.CHECK_S + 65.0) / 12)
    assert got["verdict"] == "TODAY'S ORDER"


def test_a_loading_crew_that_slows_the_other_costs_the_lanes(share: Any) -> None:
    got, before = _timeline(share, _half(0, loading=0.5)), _timeline(share, _half(0))
    assert got["crew_beside_a_loading_crew"] == pytest.approx(0.5, abs=5e-3)
    assert got["r"] == pytest.approx(before["r"], abs=5e-3)
    assert got["seconds_a_generation"]["TWO LANES"] == pytest.approx(before["seconds_a_generation"]["TWO LANES"] + 0.5 * 28.0, abs=1.0)


def test_how_far_a_crew_came_is_the_mean_of_its_players(share: Any) -> None:
    alone = [[10.0, 11.0, 12.0, 13.0], [10.5, 12.5, 14.5, 16.5]]
    turns = [[20.0, 22.0, 24.0, 26.0], [21.0, 22.0, 23.0, 24.0]]
    assert share.got_done(alone, turns, 22.0, 24.0) == ((12.0 - 11.0) + (16.5 - 12.5)) / 2
    assert share.got_done(alone, turns, 22.5, 23.0) == pytest.approx((0.25 * 1.0 + 0.5 * 2.0) / 2)       # a quarter of a turn of 1 s in S, half a turn of 2 s
    assert share.got_done(alone, turns, 0.0, 99.0) == (3.0 + 6.0) / 2          # before its first turn and after its last a player gets nothing done


def _noisy(rng: random.Random, first: float, work: list[list[float]], speed: Callable[[float], float]) -> dict[str, Any]:
    """A crew whose speed depends on the moment. Every turn takes up to some 10 % more or less than its work."""
    turns = []
    for mine in work:
        now, ends = first + rng.uniform(-1.0, 1.0), []
        for x in mine:
            left = x * rng.lognormvariate(0.0, 0.1)
            while left > 0.0:
                step = min(left / speed(now), 0.5)
                left, now = left - step * speed(now), now + step
            ends.append(now)
        turns.append(ends)
    played = max(t[-1] for t in turns)
    return {"launched": first - 28.0, "first": [first] * 6, "turns": turns, "played": played, "sealed": played + 3.0}


@pytest.mark.parametrize(("r", "v", "q"), [(1.0, 0.87, 1.0), (0.7, 0.7, 0.9)])
def test_known_speeds_are_found_among_uneven_and_noisy_players(share: Any, r: float, v: float, q: float) -> None:
    """Six players that make 470 to 660 turns and end some seconds apart, on a machine that has another speed in every cell and loses 7 % in half an hour."""
    found = []
    for seed in range(4):
        rng = random.Random(seed)
        work = [[rng.lognormvariate(0.0, 0.35) for _ in range(rng.randint(470, 660))] for _ in range(6)]
        work = [[x * (160.0 - rng.uniform(0.0, 8.0)) / sum(mine) for x in mine] for mine in work]
        s, t, x = (lambda now, start=start, base=rng.gauss(1.0, 0.03): base * (1.0 - 0.00004 * (start + now)) for start in (0.0, 260.0, 610.0))
        one = _noisy(rng, 27.0, work, s)
        a = _noisy(rng, 27.0, work, lambda now, t=t: t(now) * (1.0 if now < 120.0 else q if now < 148.0 else r / 2.0))
        b = _noisy(rng, 148.0, work, lambda now, t=t, a=a: t(now) * (r / 2.0 if now < a["played"] else 1.0))
        beside = _noisy(rng, 28.0, work, lambda now, x=x: x(now) * (v if now < 75.0 else 1.0))
        got = share.timeline(_cell("S0", {"a": one}, _learner(0, 191.0, 65.0)), _cell("T0", {"a": a, "b": b}), _cell("L0", {"a": beside}, _learner(0, 0.0, 75.0)))
        found.append((got["r"] / r, got["crew_beside_the_learner"] / v, got["crew_beside_a_loading_crew"] / q))
    for speed in zip(*found, strict=True):
        assert sum(speed) / len(speed) == pytest.approx(1.0, abs=0.01)
        assert speed == pytest.approx((1.0,) * 4, abs=0.03)


def _block(share: Any, work: float, load: float, seal: float, learn: float, v: float, r: float, apart: float) -> float:
    """Seconds a generation of a block in two lanes, worked through in small steps. A job loads, plays, seals and learns. It begins when the last but one has ended,
    and not before ``apart`` seconds after the last one began."""
    step, now, began, jobs, ended = 0.02, 0.0, -apart, [], 0
    order = [("load", load), ("play", work), ("seal", seal), ("learn", learn)]
    while ended < share.BLOCK:
        if ended + len(jobs) < share.BLOCK and len(jobs) < 2 and now >= began + apart:
            jobs.append([0, order[0][1]])
            began = now
        now += step
        at = [order[k][0] for k, _ in jobs]
        for i, job in enumerate(jobs):
            other = at[1 - i] if len(at) == 2 else ""
            job[1] -= step * ({"play": r / 2.0, "learn": v}.get(other, 1.0) if at[i] == "play" else 1.0)
            if job[1] <= 0.0:
                job[0] += 1
                job[1] += order[job[0]][1] if job[0] < 4 else 0.0
        ended += sum(k == 4 for k, _ in jobs)
        jobs = [j for j in jobs if j[0] < 4]
    return now / share.BLOCK


@pytest.mark.parametrize(("r", "v"), [(1.0, 0.87), (0.9, 0.87), (0.8, 0.8), (1.3, 1.0)])
def test_the_seconds_of_two_lanes_are_those_of_a_block_worked_through(share: Any, r: float, v: float) -> None:
    load, seal, learn, work = 28.0, 3.0, 82.0, 160.0
    rest = load + seal + learn
    got = share.two_lanes(work, rest, (1.0 - v) * learn, r)
    assert got == pytest.approx(_block(share, work, load, seal, learn, v, r, apart=got - rest / share.BLOCK), rel=0.015)
    assert got < _block(share, work, load, seal, learn, v, r, apart=60.0) * 1.01        # lanes that are not held apart rest at the same time, and lose


def test_two_lanes_whose_crews_hardly_meet(share: Any) -> None:
    assert share.two_lanes(60.0, 120.0, 0.0, 0.8) == 120.0 + 10.0       # a crew that has played waits until the other lane has rested: never both at once
    assert share.two_lanes(60.0, 120.0, 0.0, 0.2) == 120.0 + 10.0       # and nothing is shared, so it does not matter what sharing costs
    assert share.two_lanes(120.0, 120.0, 0.0, 0.8) == 120.0 + 10.0
    assert share.two_lanes(160.0, 100.0, 0.0, -0.1) == NEVER


# ---------------------------------------------------------------- the words

def test_the_rule_is_the_records(share: Any) -> None:
    text = RECORD.read_text()
    assert (share.MARGIN, share.CACHE, share.pc.CARD_LIMIT_MIB, share.SILENT_S, share.MEET_S) == (1.065, 16384, 24 * 1024, 5.0, 5.0)
    assert "at least 1.065 times the generations a day of every simpler setting" in text
    assert "The mean of the two halves decides" in text
    assert f"check {share.CHECK_S:g} s" in text
    assert f"blocks of {share.BLOCK} generations" in text
    assert (share.LAG_S, share.BOTH_S, share.pc.BLIND_S, share.SHARED_BLIND_S) == (45.0, 30.0, 20.0, 60.0)
    assert "**The second crew starts 45 s after the first, not 120.**" in text
    assert "**The joint speed of two crews counts from 30 s on, not 5.**" in text
    assert "**While two crews run, the card's memory may go unread for 60 s, not 20.**" in text
    assert "Above 24 GiB the cell is stopped" in text
    assert "16,384 entries" in text
    assert "no turn for 5 s" in text
    assert "read for less than 5 s" in text
    assert "less than 8 GiB of the machine's memory" in text
    assert share.HOST_LEAST_FREE_MIB == 8 * 1024
    assert f"`{' '.join(share.ORDER)}`" in text
    assert set(share.FOLLOWS) == {*share.SETTINGS, *share.FINAL, "UNREAD"}
    assert all(f"| **{word}** |" in text for word in share.FOLLOWS)
    for half in "01":
        assert sorted(c[0] for c in share.ORDER if c[1] == half) == ["D", "L", "S", "T"]
    rule = [c for c in share.ORDER if c[0] != "D"]
    assert [c[0] for c in rule] == [c[0] for c in rule][::-1]           # the second half is the mirror of the first
    assert share.ORDER[-2:] == ("D1", "D0")                             # and what the rule does not need comes last


@pytest.mark.parametrize(("what", "word"), [
    ({}, "TWO LANES"), ({"r": 1.3}, "TWO LANES"), ({"r": 0.86}, "TWO LANES"), ({"r": 0.81}, "LEARNER BESIDE PLAY"), ({"r": 0.5}, "LEARNER BESIDE PLAY"),
    ({"v": 1.0, "learn": (250.0, 300.0)}, "LEARNER BESIDE PLAY"),               # two lanes would have to train at the same time to be faster
    ({"r": 0.5, "v": 0.3, "learn": (65.0, 110.0)}, "TODAY'S ORDER"),            # both ways to share cost more than they save
    ({"r": 0.7, "v": 0.5, "learn": (65.0, 230.0)}, "TODAY'S ORDER")])           # the learn step beside a crew takes longer than the whole of today's order allows
def test_the_words(share: Any, what: dict[str, Any], word: str) -> None:
    got = share.decide(_cells(**what), {}, KNOWN)
    assert (got["verdict"], got["each_half"]) == (word, [word, word])
    assert got["problems"] == got["other_games"] == got["other_nets"] == got["no_room"] == []
    assert got["the_card_repeats_a_training"]


def test_the_mean_of_the_two_halves_decides(share: Any) -> None:
    for r, word in ((0.76, "TWO LANES"), (0.70, "LEARNER BESIDE PLAY")):
        for first, second in ((1.0, r), (r, 1.0)):
            got = share.decide({**_half(0, r=first), **_half(1, r=second)}, {}, KNOWN)
            assert got["verdict"] == word
            assert sorted(got["each_half"]) == ["LEARNER BESIDE PLAY", "TWO LANES"]
            for k in share.SETTINGS:
                assert got["seconds_a_generation"][k] == pytest.approx(sum(h["seconds_a_generation"][k] for h in got["halves"]) / 2)


def test_a_step_must_be_worth_it_against_every_simpler_setting(share: Any) -> None:
    def takes(*seconds: float) -> str:
        return share.SETTINGS[share.takes(dict(zip(share.SETTINGS, seconds, strict=True)))]
    assert takes(213.0, 213.0, 200.0) == "TWO LANES"
    assert takes(212.9, 212.9, 200.0) == "TODAY'S ORDER"
    assert takes(300.0, 212.9, 200.0) == "LEARNER BESIDE PLAY"
    assert takes(212.9, 230.0, 200.0) == "TODAY'S ORDER"                # two lanes beat the one beside play, but not today's order by enough
    assert takes(213.0, 200.0, 199.0) == "LEARNER BESIDE PLAY"
    assert takes(200.0, 300.0, 300.0) == "TODAY'S ORDER"


def _change(name: str, part: str = "", **what: Any) -> Any:
    def apply(cells: dict[str, Any]) -> None:
        cell = cells[name]
        (cell["learner"] if part == "learner" else cell["crews"][part] if part else cell).update(what)
    return apply


@pytest.mark.parametrize(("spoil", "said"), [
    (lambda c: c.pop("T1"), "T1 was not played"), (_change("S1", finished=False, why="time limit"), "S1 did not finish: time limit"),
    (lambda cells: cells.update(L0={"cell": "L0", "finished": False, "why": "the driver ended", "zero": 0.0, "over_the_card_limit_mib": 0}), "L0 did not finish: the driver ended"),
    (_change("T0", "b", forward_form_realised="module"), "T0, crew b ran the forward module"), (_change("S0", "a", timing_independent=False), "paused or resumed"),
    (_change("L1", "a", paused_seconds=2.0), "paused or resumed"), (_change("T1", "b", net="net0"), "T1, crew b did not play generation 6"),
    (_change("S1", "a", games=3839), "did not play generation 6"), (_change("T0", "a", buffer_full_flushes=1), "flushed a full buffer"),
    (_change("T0", "b", compiled_forward=[{"programs": 7, "from_disk": 7}] * 5 + [{"programs": 7, "from_disk": 6}]), "T0, crew b compiled programs anew"),
    (_change("S1", "a", compiled_forward=[None] * 6), "S1, crew a compiled programs anew"), (_change("T1", "a", first=[27.0] * 5), "T1, crew a: not every player is on record"),
    (_change("T1", "a", turns=[[28.0, 226.0]] * 5), "not every player is on record"), (_change("S0", "a", turns=[[28.0, 187.0]] * 5 + [[]]), "not every player is on record"),
    (lambda c: c["L1"]["crews"]["a"].pop("first"), "not every player is on record"), (lambda c: c["S0"]["crews"]["a"].pop("sealed"), "not every player is on record"),
    (lambda c: c["T0"]["crews"].pop("b"), "T0: not everything that belongs to it ran"), (_change("L0", learner=None), "L0: not everything that belongs to it ran"),
    (_change("T0", "a", turns=_turns(27.0, (NEVER, 1.3))), "T0: a speed was read for less than 30 s: both"),
    (_change("T1", made_anew=["triton/k1/k1.cubin"]), "T1 compiled programs anew: 1 files"),
    (_change("L0", "learner", done=33.0), "L0: a speed was read for less than 5 s: beside"),
    (_change("T1", "b", turns=[t[:-1] for t in _turns(148.0, (NEVER, 0.8))]), "half 1: the players did not make the same number of turns in every cell"),
    (_change("S0", "learner", updates=273), "S0: the learn step made 273 updates"), (_change("L1", "learner", generation=4), "of generation 4"),
    (_change("L1", "learner", rows_ahead=[]), "did not have its older rows in memory"), (_change("S1", "learner", ledger_ahead=False), "did not have its older rows in memory"),
    (_change("L0", "learner", net=None), "L0: the net of the learn step was not compared"), (_change("S1", "learner", net=None), "S1: the net of the learn step"),
    (_change("L0", card=None), "L0: the memory of the card and the machine was not watched"), (_change("L0", least_free_mib=None), "L0: the memory"),
    (_change("T1", card={"card_peak_mib": 16000, "looks": 40}), "T1: the memory")])      # it was read for a part of the time only
def test_what_makes_it_unread(share: Any, spoil: Any, said: str) -> None:
    cells = _cells()
    assert share.decide(cells, {}, KNOWN)["verdict"] == "TWO LANES"
    spoil(cells)
    got = share.decide(cells, {}, KNOWN)
    assert got["verdict"] == "UNREAD"
    assert said in "; ".join(got["problems"])
    assert len(got["halves"]) == 1          # the other half is still worked out for the reader
    assert "seconds_a_generation" not in got


def test_two_crews_must_play_together_for_half_a_minute(share: Any) -> None:
    for together, counts in ((29.0, False), (31.0, True)):
        ends = 148.0 + together
        cell = _cell("T0", {"a": _crew(0, 0.0, 27.0, [[27.0, ends]] * 6), "b": _crew(0, 120.0, 148.0, _turns(148.0, (NEVER, 1.0)))})
        assert share.problems("T0", cell, KNOWN[0]) == ([] if counts else ["T0: a speed was read for less than 30 s: both"])


def test_a_tiny_line_may_name_another_limit_for_a_speed(share: Any) -> None:
    cells = _cells()
    _change("L0", "learner", done=33.0)(cells)
    assert share.problems("L0", cells["L0"], KNOWN[0]) == ["L0: a speed was read for less than 5 s: beside"]
    assert share.problems("L0", cells["L0"], {**KNOWN[0], "meet_s": 0.3}) == []


@pytest.mark.parametrize("cell", ["S0", "T1", "L1"])
@pytest.mark.parametrize("what", [{"digest": "other"}, {"games_sha256": "other"}])
def test_a_crew_must_give_the_sealed_games(share: Any, cell: str, what: dict[str, str]) -> None:
    cells = _cells()
    _change(cell, "b" if cell[0] == "T" else "a", **what)(cells)
    got = share.decide(cells, {}, KNOWN)
    assert got["verdict"] == "NOT THE SAME DATA"
    assert [x.partition(":")[0] for x in got["other_games"]] == [cell]
    # as the first try of a cell that was played again it still counts, and so it does while the run is not complete, and if something else of the cell failed
    for finished in (True, False):
        cells[cell]["finished"] = finished
        assert share.decide(_cells(), {cell: cells[cell]}, KNOWN)["verdict"] == "NOT THE SAME DATA"
        assert share.decide({cell: cells[cell]}, {}, KNOWN)["verdict"] == "NOT THE SAME DATA"


def test_the_net_beside_a_crew_counts_where_the_card_repeats_a_training(share: Any) -> None:
    other = {"values": 800, "different": 3, "some": []}
    for beside in ("L0", "L1"):
        cells = _cells()
        _change(beside, "learner", net=other)(cells)
        got = share.decide(cells, {}, KNOWN)
        assert (got["verdict"], got["the_card_repeats_a_training"]) == ("NOT THE SAME DATA", True)
        assert got["other_nets"] == [f"{beside}: beside a crew the learn step ended on another net than the line's"]
        assert share.decide(_cells(), {beside: cells[beside]}, KNOWN)["verdict"] == "NOT THE SAME DATA"        # a repeat does not take it away
        for alone in ("S0", "S1"):
            # without this control it is no word yet, and it is written down
            got = share.decide({n: c for n, c in cells.items() if n != alone}, {}, KNOWN)
            assert (got["verdict"], got["other_nets"], got["the_card_repeats_a_training"]) == ("UNREAD", [], False)
            assert f"{beside}: 3" in got["numbers_of_a_net_that_are_not_the_lines"]
            # not even alone, if only once: then the other net beside a crew says nothing about sharing
            spoiled = json.loads(json.dumps(cells))
            _change(alone, "learner", net=other)(spoiled)
            for got in (share.decide(spoiled, {}, KNOWN), share.decide(cells, {alone: spoiled[alone]}, KNOWN)):
                assert (got["verdict"], got["the_card_repeats_a_training"]) == ("TWO LANES", False)


def test_a_full_card_counts_where_something_shares_it(share: Any) -> None:
    for name, word in (("T0", "NOT USABLE"), ("L1", "NOT USABLE"), ("S1", "UNREAD")):
        cells = _cells()
        _change(name, finished=False, why="25000 MiB", over_the_card_limit_mib=25000)(cells)
        assert share.decide(cells, {}, KNOWN)["verdict"] == word
        assert share.decide(_cells(), {name: cells[name]}, KNOWN)["verdict"] == (word if word != "UNREAD" else "TWO LANES")


def test_the_cache_has_no_part_in_the_word(share: Any) -> None:
    d = _cell("D0", {"a": {**_crew(0, 0.0, 27.0, _turns(27.0, (NEVER, 1.25))), "digest": "other", "leaf_cache": {"hits": 17, "leaves": 100}, "leaf_cache_never_hit": [], "plies": 310000}})
    cells = {**_cells(), "D0": d, "D1": {}}
    assert share.decide(cells, {}, KNOWN)["verdict"] == "TWO LANES"
    lines = list(share.cache(Path(), cells, KNOWN))
    assert "17.0 % of the leaves" in lines[0]
    assert f"took {128.0 / 310000 / (160.0 / 300000):.3f} times as long" in lines[0]
    assert lines[1] == "half 1: D1 was not played"
    for what in ({"openings": "others"}, {"leaf_cache": {"hits": 0, "leaves": 100}}, {"leaf_cache_never_hit": [3]}, {"leaf_cache": None}):
        spoiled = json.loads(json.dumps(cells))
        _change("D0", "a", **what)(spoiled)
        assert "did not play the same openings with a cache that works" in next(iter(share.cache(Path(), spoiled, KNOWN)))


# ---------------------------------------------------------------- turns

def test_a_silent_player_is_found(share: Any) -> None:
    turns = {f"a{p}": [float(x) for x in range(30, 60)] for p in range(5)}
    turns["a5"] = [30.0, 31.0, 38.5, 39.0, 59.0]
    turns["b0"] = [50.0, 51.0]                      # it began later and did not see the first pause
    got = share.silences(turns)
    assert got == [{"player": "a5", "from": 31.0, "seconds": 7.5, "others_at_play": 5, "of_them_moved": 5},
                   {"player": "a5", "from": 39.0, "seconds": 20.0, "others_at_play": 6, "of_them_moved": 6}]
    waiting = {f"a{p}": [30.0, 31.0, 45.0] for p in range(5)} | {"a5": [float(x) for x in range(30, 46)]}
    assert [(s["others_at_play"], s["of_them_moved"]) for s in share.silences(waiting)] == [(5, 1)] * 5        # five wait for one


def test_only_a_crew_that_was_cut_off_is_silent_after_its_last_turn(share: Any) -> None:
    crews = {"a": {"launched": 0.0, "played": 31.0, "turns": [[30.0, 31.0]]}, "b": {"launched": 5.0, "turns": [[30.0, 31.0], [30.0, 39.0], []]}}
    assert share.by_player(crews, 40.0) == {"a0": [30.0, 31.0], "b0": [30.0, 31.0, 40.0], "b1": [30.0, 39.0, 40.0], "b2": [5.0, 40.0]}
    assert [(s["player"], s["from"], s["seconds"]) for s in share.silences(share.by_player(crews, 40.0))] == [("b2", 5.0, 35.0), ("b1", 30.0, 9.0), ("b0", 31.0, 9.0)]


def test_the_turn_log_is_written_beside_the_real_call(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl import collect
    manager: Any = importlib.import_module("chess_anti_engine.selfplay.manager")            # stand-ins with other arguments take its function's place
    turnlog = _load(Path(share.__file__).parent, "turnlog")
    logs = tmp_path / "a_turns"
    logs.mkdir()
    monkeypatch.setenv("SHARE_TURNS", str(logs))
    monkeypatch.setattr(manager, "run_network_turn", lambda state, net_idxs, *, evaluator=None: (state, list(net_idxs), evaluator))

    def play(spec: Any) -> list[Any]:
        return [manager.run_network_turn("state", range(n), evaluator=spec.proc) for n in (128, 128, 3)]
    got = []
    monkeypatch.setattr(collect, "_play_proc", play)
    monkeypatch.setattr(collect, "_proc_main", lambda spec: got.extend(collect._play_proc(spec)))
    before = time.monotonic_ns()
    turnlog.player_main(SimpleNamespace(proc=4))
    assert got == [("state", list(range(n)), 4) for n in (128, 128, 3)]
    log = logs / "player_4.csv"
    assert [x.partition(",")[2] for x in log.read_text().splitlines()] == ["128", "128", "3"]
    with log.open("a") as f:
        f.write("12345")                            # a player that was stopped while it wrote
    (logs / "player_10.csv").write_text(f"{before},1\n")
    turns = share.turns_of(tmp_path, "a", before / 1e9)
    assert [len(t) for t in turns] == [3, 1]        # in the order of the players' numbers
    assert 0.0 <= turns[0][0] <= turns[0][1] <= turns[0][2] < 60.0


# ---------------------------------------------------------------- what the children do with files

def test_every_number_of_a_learn_step_is_compared(share: Any, tmp_path: Path) -> None:
    import numpy as np
    import torch

    def train(name: str, **change: Any) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        net = {"model": {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3), "half": torch.ones(3, dtype=torch.bfloat16), "none": torch.empty(0)}, "step": 7, **change}
        torch.save(net, folder / "model.pt")
        for other in ("model_avg.pt", "weight_average_state.pt"):
            torch.save({"w": torch.ones(2, dtype=torch.float64), "groups": [{"lr": 0.1}]}, folder / other)
        np.savez(folder / "presented.npz", rows=np.arange(5))
        return folder
    sealed = share.values(train("sealed"))
    assert len(sealed) == 4 + 2 * 2 + 1
    assert share.values(train("again")) == sealed
    bit = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    bit[1, 2] = 5.0000005
    for n, change in enumerate(({"model": {"w": bit, "half": torch.ones(3, dtype=torch.bfloat16), "none": torch.empty(0)}}, {"step": 8})):
        got = share.values(train(f"other{n}", **change))
        assert [k for k in sealed if got[k] != sealed[k]] == [["model.pt/model/w", "model.pt/step"][n]]


def test_an_answer_of_the_look_is_kept_when_another_part_cannot_be_read(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gates: Any = importlib.import_module("scripts.simple_rl_collect_gates")
    for part in ("a/gen_0005/collect", "b/gen_0005/collect", "learner/gen_0004/train"):
        (tmp_path / part).mkdir(parents=True)
        (tmp_path / part / "manifest.json").touch()
        (tmp_path / part / "games.jsonl").write_text('{"total_plies": 90, "start_ply": 10, "opening_id": "o1"}\n')

    def digest(folder: Path) -> dict[str, str]:
        if folder.parts[-3] == "a":
            raise OSError("not readable")
        return {"content_sha256": "other", "games_sha256": "games0"}
    monkeypatch.setattr(share, "begin", lambda: None)
    monkeypatch.setattr(share, "inputs", lambda _: (tmp_path, {"halves": KNOWN}))
    monkeypatch.setattr(gates, "content_digest", digest)
    monkeypatch.setattr(share, "values", lambda folder: {"w": str("learner" in folder.parts), "step": "7"})
    args = argparse.Namespace(half=0, cell=str(tmp_path), out=str(tmp_path / "check.json"), dry="")
    with pytest.raises(SystemExit, match=r"^a: OSError: not readable$"):
        share.check(args)
    got = share.pc.load(tmp_path / "check.json")
    assert (sorted(got), got["b"]["digest"], got["b"]["plies"]) == (["b", "net"], "other", 80)
    assert got["net"] == {"values": 2, "different": 1, "some": ["w"]}

    def cut_off(_: Path) -> dict[str, str]:
        raise SystemExit("cut off")
    monkeypatch.setattr(gates, "content_digest", lambda _: {"content_sha256": "other", "games_sha256": "games0"})
    monkeypatch.setattr(share, "values", cut_off)
    with pytest.raises(SystemExit, match="cut off"):
        share.check(args)
    assert sorted(share.pc.load(tmp_path / "check.json")) == ["a", "b"]         # each answer was on the disk before the next was sought
    (tmp_path / "learner/gen_0004/train/manifest.json").unlink()
    (tmp_path / "a/gen_0005/collect/manifest.json").unlink()
    share.check(args)
    assert sorted(share.pc.load(tmp_path / "check.json")) == ["b"]              # what was not sealed is not asked


def test_the_learn_step_finds_the_line_as_it_was(share: Any, tmp_path: Path) -> None:
    line, run = tmp_path / "line", tmp_path / "run/learner"
    for g in (1, 2, 3, 4):
        for part in ("collect", "train"):
            (line / f"gen_{g:04d}/{part}").mkdir(parents=True)
    (line / "probe.npz").touch()
    share.the_line(run, line, 3)
    assert sorted(p.name for p in run.iterdir()) == ["gen_0001", "gen_0002", "gen_0003", "probe.npz"]       # nothing of a later generation
    assert (run / "gen_0002/train").is_dir()
    assert (run / "gen_0003/collect").is_dir()
    assert not (run / "gen_0003/train").exists()        # it is still to be learned, and it is written here and not into the copies
    (run / "gen_0003/train").mkdir()
    assert not list((line / "gen_0003/train").iterdir())
    assert not (run / "gen_0003").is_symlink()


# ---------------------------------------------------------------- the driver over stand-in children

STAND_IN = """
import json, os, sys, time
from pathlib import Path
words = [x for x in sys.argv[2:] if x != "--cache"]
job, a, t0 = sys.argv[1], dict(zip(words[::2], words[1::2])), time.monotonic_ns()
out = Path(a["--out"])
cell, who = out.parent.name, out.stem
plan = json.loads(Path(os.environ["STAND_IN_PLAN"]).read_text())
seen = Path(os.environ["STAND_IN_PLAN"]).with_name("played")
nth = seen.read_text().split().count(f"{cell}/{who}") if seen.exists() else 0
with seen.open("a") as f:
    f.write(f"{cell}/{who}\\n")
faults = plan["faults"].get(f"{cell}/{who}", [])
fault = faults[nth] if nth < len(faults) else None
if fault == "stop":
    sys.exit(3)
if fault == "hang":
    time.sleep(60)
if fault == "freeze":
    while time.monotonic_ns() < t0 + 60 * 10**9:
        for p in range(6):
            if p or time.monotonic_ns() < t0 + 10**8:
                with (Path(os.environ["SHARE_TURNS"]) / f"player_{p}.csv").open("a") as f:
                    f.write(f"{time.monotonic_ns()},128\\n")
        time.sleep(0.05)
known = plan["known"][int(a.get("--half", 0))]
def stamp(name, at, more=""):
    print(f"[simple_rl] stamp {name} generation=1 mono_ns={t0 + int(at * 1e9)} wall_ns=1 pid=1{more}", flush=True)
if job == "crew":
    programs = Path(a["--programs"])
    assert programs == out.parents[1] / "programs"
    kernel = json.loads((programs / "triton/k1/__grp__k1.json").read_text())["child_paths"]["k1.cubin"]
    assert Path(kernel) == programs / "triton/k1/k1.cubin"
    out.with_suffix(".found").write_text(Path(kernel).read_text() + ", " + (programs / "cuda/index").read_text())
    (programs / "cuda" / f"{cell}-{who}").write_text("more of it")             # the graphics driver adds to its store as it likes
    if fault == "compiles":
        Path(kernel).write_text("made again")
        (programs / "inductor/another").write_text("a graph")
        fault = None
    c = plan["crews"][f"{cell[0]}/{who}"]
    for p, turns in enumerate(c["turns"]):
        stamp("collect_net_ready", c["first"] - 2, f" proc={p}/6")
        stamp("collect_first_move", c["first"], f" proc={p}/6")
        (Path(os.environ["SHARE_TURNS"]) / f"player_{p}.csv").write_text("".join(f"{t0 + int(t * 1e9)},128\\n" for t in turns))
    stamp("collect_played", c["played"])
    stamp("collect_sealed", c["sealed"])
    told = {k: known[k] for k in ("generation", "games", "rows")} | {"net": known["net_sha256"], "forward_form_realised": "lean16_compiled", "timing_independent": True,
        "paused_seconds": 0.0, "buffer_full_flushes": 0, "collect_procs": 6, "compiled_forward": [{"programs": 7, "from_disk": 7}] * 6, "draw_rate": 0.1,
        "leaf_cache": {"hits": 17, "leaves": 100} if "--cache" in sys.argv else None, "leaf_cache_never_hit": []}
elif job == "learn":
    out.with_suffix(".primed").touch()
    assert sys.stdin.readline() == "go\\n"
    t0, s = time.monotonic_ns(), plan["learn"][cell[0]]
    print("[simple_rl] generation 5: window rows: 12 shards (6 read ahead) copied on 1 thread(s) in 4.0 s")
    for name, at in (("trainer_build_started", 9), ("updates_started", 15), ("last_update", s - 7), ("post_train_readings", s - 1)):
        stamp(name, at)
    told = {"generation": known["learn"], "updates": known["updates"], "rows_ahead": [known["learn"] - 1], "ledger_ahead": True, "released_ns": t0, "done_ns": t0 + int(s * 1e9)}
else:
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    same = {"digest": known["digest"], "games_sha256": known["games_sha256"], "openings": known["openings"], "plies": 300000}
    told = {"a": dict(same), "net": {"values": 800, "different": 0, "some": []}} | ({"b": dict(same)} if cell[0] == "T" else {})
    if isinstance(fault, dict):
        for part, what in fault.items():
            told[part].update(what)
        fault = None
out.write_text(json.dumps({**told, **(fault or {})}))
"""


class _Run:
    """The real driver and reading over stand-in children that write what they would have seen, launch after launch. ``faults``: what a child does the first, second, ...
    time that it is started: "stop", "hang", "compiles", or other values in what it tells."""

    def __init__(self, share: Any, tmp: Path, monkeypatch: pytest.MonkeyPatch, faults: dict[str, list[Any]]) -> None:
        self.share, self.tmp, self.launches = share, tmp, 0
        (tmp / "known.json").write_text(json.dumps({"halves": KNOWN, "programs": _programs(share, tmp / "programs"), "lag_s": 0.1, "players": 6}))
        half = {**_half(0), "D0": _cell("D0", {"a": _crew(0, 0.0, 27.0, _turns(27.0, (NEVER, 1.05)))})}
        # here the second crew is started at once and not after two minutes: so it tells its times two minutes earlier, and the first crew does too. Some of them lie before
        # the start, and on a machine that came up only now this clock, which begins at zero then, would not have them yet
        time.sleep(max(0.0, 150.0 - time.monotonic()))
        crews = {f"{cell[0]}/{who}": {"first": c["first"][2] - early, "played": c["played"] - early, "sealed": c["sealed"] - early, "turns": [[t - early for t in x] for x in c["turns"]]}
                 for cell, early in (("S0", 0.0), ("T0", 120.0), ("L0", 0.0), ("D0", 0.0)) for who, c in half[cell]["crews"].items()}
        (tmp / "plan.json").write_text(json.dumps({"known": KNOWN, "faults": faults, "learn": {"S": 65, "L": 75}, "crews": crews}))
        script = _bank(tmp) / "stand_in.py"
        script.write_text(STAND_IN)
        monkeypatch.setenv("STAND_IN_PLAN", str(tmp / "plan.json"))
        monkeypatch.setattr(share, "HERE", script)
        monkeypatch.setattr(share.pc.Card, "EVERY_S", 0.02)
        monkeypatch.setattr(share.pc, "LOOKS_A_SECOND", 0.0)            # these cells take a tenth of a second and say that they took minutes
        monkeypatch.setattr(share.signal, "signal", lambda *_: None)
        monkeypatch.setattr(share, "adopt", (tmp / "adopted").touch)    # the driver runs in the tests' own process, which must stay as it is

    def args(self, n: int, **more: Any) -> argparse.Namespace:
        return argparse.Namespace(**{"out": str(self.tmp / f"bank/run-{n}"), "code": str(ROOT), "dry": str(self.tmp / "known.json"), "minutes": 45.0, "rule_only": False, "hold": "",
                                     "since": 0, **more})

    def launch(self, **more: Any) -> tuple[str, list[str], dict[str, Any]]:
        """-> the verdict, the cells that this launch played in their order, the decision"""
        before, self.launches = len(self.played()), self.launches + 1
        self.share.run(self.args(self.launches, **more))
        got = json.loads((self.tmp / f"bank/run-{self.launches}/decision.json").read_text())
        return got["verdict"], self.played()[before:], got

    def played(self) -> list[str]:
        file = self.tmp / "played"
        return [x.partition("/")[0] for x in file.read_text().split() if x.endswith("/a")] if file.exists() else []


ALL = ["S0", "T0", "L0", "L1", "T1", "S1", "D1", "D0"]


def test_a_whole_run_and_a_second_launch(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    run = _Run(share, tmp_path, monkeypatch, {})
    verdict, played, got = run.launch()
    assert (verdict, played) == ("TWO LANES", ALL)
    assert (tmp_path / "adopted").exists()
    assert got["first_tries_that_do_not_count"] == got["silent"] == got["earlier_launches"] == []
    assert got["halves"][0]["r"] == pytest.approx(1.0, abs=0.03)
    assert [got["seconds_a_generation"][k] for k in share.SETTINGS] == pytest.approx([260.0, 203.0, 179.0], abs=2.5)
    assert got["times_todays_generations"]["TWO LANES"] == pytest.approx(260.0 / 179.0, abs=0.03)
    printed = capsys.readouterr().out
    assert " == TWO LANES -> two generation jobs at a time" in printed.splitlines()[-2]
    assert " broke: " not in printed
    assert printed.count("17.0 % of the leaves came from the cache") == 2
    # the learn step's own part: 9 s before the trainer less the 4 of copying, and 1 s after the last reading
    assert printed.count(f"so the check is {share.AROUND_S - 5.0 - 1.0:.1f} s; the rule takes {share.CHECK_S:g}") == 4
    said = re.findall(r"half \d: by the stamps alone r ([\d.]+) and beside the learn step ([\d.]+)\. A crew alone in T ([\d.]+) times as fast as in S; "
                      r"in L, while the learner updates ([\d.]+), reads out ([\d.]+), is done ([\d.]+)", printed)
    assert len(said) == 2
    assert [float(x) for x in said[0]] == pytest.approx([1.0, 0.87, 1.0, 0.87, 0.87, 1.0], abs=0.04)
    # what a launch leaves is read as its own, and its word is not played away
    calls = run.played()
    with pytest.raises(SystemExit):
        run.launch()
    assert "not started: run-1 ended with TWO LANES" in capsys.readouterr().out
    assert run.played() == calls
    assert not (tmp_path / "bank/run-2").exists()


def test_a_cell_with_a_problem_is_played_once_more_and_both_are_kept(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run(share, tmp_path, monkeypatch, {"T0/b": ["stop"], "S1/learner": [{"updates": 1}]})
    verdict, played, got = run.launch()
    assert (verdict, played) == ("TWO LANES", ["S0", "T0", "T0", "L0", "L1", "T1", "S1", "S1", "D1", "D0"])
    assert ["T0 did not finish: b ended with 3" in x or "S1: the learn step made 1 updates" in x for x in got["first_tries_that_do_not_count"]] == [True, True]
    assert (tmp_path / "bank/run-1/T0.first/cell.json").exists()
    assert (tmp_path / "bank/run-1/T0/cell.json").exists()


def test_every_launch_has_its_own_copy_of_the_lines_programs(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-ins look: a crew gets the launch's folder, and the kernels' lists name files in it, whatever they named where the programs were made. After a cell in which a
    kernel was compiled again, the next crews find the sealed one all the same."""
    run, bank = _Run(share, tmp_path, monkeypatch, {"T0/b": ["compiles"]}), tmp_path / "bank"
    sealed = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (tmp_path / "programs").rglob("*") if p.is_file()}
    verdict, played, got = run.launch()
    assert (verdict, played) == ("TWO LANES", ["S0", "T0", "T0", "L0", "L1", "T1", "S1", "D1", "D0"])
    assert got["first_tries_that_do_not_count"] == ["T0 compiled programs anew: 2 files, inductor/another first"]
    assert (bank / "run-1/T0.first/programs/triton/k1/k1.cubin").read_text() == "made again"
    assert [p.read_text() for p in bank.glob("run-1/*/*.found") if p.parent.name != "T0.first"] == ["a kernel, finished code"] * 10
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (tmp_path / "programs").rglob("*") if p.is_file()} == sealed


@pytest.mark.parametrize("spoil", ["another byte", "a file less", "a file more"])
def test_programs_that_are_not_the_sealed_ones_are_not_started(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], spoil: str) -> None:
    run, kernel = _Run(share, tmp_path, monkeypatch, {}), tmp_path / "programs/triton/k1/k1.cubin"
    if spoil == "a file less":
        kernel.unlink()
    else:
        (kernel if spoil == "another byte" else kernel.with_name("k2.cubin")).write_text("another kernel")
    monkeypatch.setattr(share, "Driver", lambda *_: pytest.fail("it was started"))
    with pytest.raises(SystemExit) as stopped:
        run.launch()
    assert stopped.value.code == 1
    assert "not started: the copy of the line's compiled programs is not the sealed one" in capsys.readouterr().out
    assert not (tmp_path / "bank/run-1").exists()


def test_the_leaf_cache_can_be_left_out(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _Run(share, tmp_path, monkeypatch, {}).launch(rule_only=True)[:2] == ("TWO LANES", ALL[:-2])


def test_a_problem_that_comes_again_ends_the_run_and_the_next_launch_has_its_own_word(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                                      capsys: pytest.CaptureFixture[str]) -> None:
    run = _Run(share, tmp_path, monkeypatch, {"L0/learner": ["stop", {"rows_ahead": []}]})
    verdict, played, _ = run.launch()
    assert (verdict, played) == ("UNREAD", ["S0", "T0", "L0"])           # the first time the learn step stopped before a crew was started
    capsys.readouterr()
    verdict, played, got = run.launch()
    assert (verdict, played) == ("TWO LANES", ALL)
    assert [(x["run"], x["word"]) for x in got["earlier_launches"]] == [("run-1", "UNREAD")]
    assert "UNREAD" not in capsys.readouterr().out.splitlines()[-2]


def test_other_games_end_the_run_and_block_the_next_until_somebody_explains_them(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run(share, tmp_path, monkeypatch, {"T0/check": [{"b": {"digest": "other"}}]})
    verdict, played, got = run.launch()
    assert (verdict, played) == ("NOT THE SAME DATA", ["S0", "T0"])
    assert got["other_games"] == ["T0: crew b gave other games than the line sealed"]
    with pytest.raises(SystemExit):
        run.launch()
    run.launches -= 1
    (tmp_path / "bank/run-1/EXPLAINED").write_text("the copy was damaged\n")
    verdict, _, got = run.launch()
    assert verdict == "TWO LANES"
    assert got["earlier_launches"] == [{"run": "run-1", "word": "NOT THE SAME DATA", "explained": "the copy was damaged"}]


def test_what_a_crew_sealed_is_looked_at_also_when_the_other_crew_fails(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run(share, tmp_path, monkeypatch, {"T0/b": ["stop"], "T0/check": [{"a": {"digest": "other"}}]})
    verdict, played, got = run.launch()
    assert (verdict, played) == ("NOT THE SAME DATA", ["S0", "T0"])             # and not played once more
    assert got["other_games"] == ["T0: crew a gave other games than the line sealed"]
    assert share.pc.load(tmp_path / "bank/run-1/T0/cell.json")["why"] == "b ended with 3, see b.log"


def test_a_look_that_was_made_counts_even_if_the_driver_ends_before_it_has_judged_the_cell(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run(share, tmp_path, monkeypatch, {"T0/check": [{"a": {"digest": "other"}}]})

    def ask_gate(self: Any) -> list[str]:
        if (self.out / "T0").exists():
            raise RuntimeError("the gate cannot be asked")
        return []
    monkeypatch.setattr(share.Driver, "ask_gate", ask_gate)
    with pytest.raises(RuntimeError, match="the gate cannot be asked"):
        run.launch()
    got = json.loads((tmp_path / "bank/run-1/decision.json").read_text())
    assert "crews" not in json.loads((tmp_path / "bank/run-1/T0/cell.json").read_text())
    assert (got["verdict"], got["other_games"]) == ("NOT THE SAME DATA", ["T0: crew a gave other games than the line sealed"])
    assert "T0 did not finish: the driver ended before it had judged it" in got["problems"]


def test_a_player_that_falls_silent_for_good_is_named(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Its crew never ends, so its cell is cut off, and no turn comes after the silence."""
    run = _Run(share, tmp_path, monkeypatch, {"T0/a": ["freeze"] * 2})
    monkeypatch.setattr(share, "SILENT_S", 1.0)
    monkeypatch.setattr(share.Driver, "left", lambda self: share.LOOK_S + 3.0 if (self.out / "T0").exists() else 1e9)
    monkeypatch.setitem(share.NEED_S, "T", 0.0)
    verdict, _, got = run.launch()
    assert verdict == "UNREAD"
    silent = [x for x in got["silent"] if x["cell"] == "T0" and x["player"][0] == "a"]
    assert [x["player"] for x in silent] == ["a0"]              # the others of its crew made turns until the end
    assert silent[0]["seconds"] > 1.0
    assert "SILENT: T0, player a0: no turn for" in capsys.readouterr().out


def test_another_net_beside_a_crew_is_judged_when_both_learn_steps_alone_are_known(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    other = {"net": {"different": 3}}
    for n, (faults, word, cells) in enumerate((({"L0/check": [other]}, "NOT THE SAME DATA", ALL[:-2]), ({"L1/check": [other], "S1/check": [other]}, "TWO LANES", ALL))):
        (tmp_path / str(n)).mkdir()
        verdict, played, got = _Run(share, tmp_path / str(n), monkeypatch, faults).launch()
        assert (verdict, played) == (word, cells)
        assert ("NOT SHOWN: that a learn step beside a crew ends on the line's net" in capsys.readouterr().out) == (word == "TWO LANES")
        assert "L0: 3" in got["numbers_of_a_net_that_are_not_the_lines"] or "L1: 3" in got["numbers_of_a_net_that_are_not_the_lines"]


def _watched(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: Any) -> tuple[Any, _Run]:
    """A driver whose crews would run for a minute, and a card that reads as given."""
    run = _Run(share, tmp_path, monkeypatch, {"T0/a": ["hang"], "T0/b": ["hang"]})
    driver = share.Driver(run.args(1), share.pc.load(tmp_path / "known.json"))
    driver.given["players"] = 0             # nothing waits for the moves of these crews, because they never make one
    driver.card.read, driver.card.seen = read, time.monotonic()
    threading.Thread(target=driver.card.run, daemon=True).start()
    return driver, run


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "another job"])
def test_a_card_above_the_limit_stops_the_running_cell_for_good(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, beside: bool) -> None:
    used = iter([9000] * 20 + [24 * 1024, 24 * 1024 + 1])
    driver, run = _watched(share, tmp_path, monkeypatch, lambda: f"{next(used, 9000)}, 90, 300, 2000, 60")
    monkeypatch.setattr(driver, "ask_gate", lambda: ["another job"] if beside else [])
    began = time.monotonic()
    assert not driver.next("T0")
    driver.card.stop.set()
    assert time.monotonic() - began < 30
    assert driver.kids
    assert all(k.p.poll() is not None for k in driver.kids)             # nothing of it runs on
    got = share.pc.load(tmp_path / "bank/run-1/T0/cell.json")
    assert (got["finished"], got["card"]["card_peak_mib"]) == (False, 24 * 1024 + 1)
    # what stood beside somebody else's job says nothing about sharing, and may be played again
    word = share.decide({"T0": got}, {}, KNOWN)["verdict"]
    assert (got["over_the_card_limit_mib"], word) == ((0, "UNREAD") if beside else (24 * 1024 + 1, "NOT USABLE"))
    run.launches = 1
    if not beside:
        monkeypatch.setattr(share, "Driver", lambda *_: pytest.fail("it was played again"))
        with pytest.raises(SystemExit):
            run.launch()


@pytest.mark.parametrize("where", ["attend", "end_kids", "look_at", "ask_gate"])
def test_a_stop_right_after_a_full_card_takes_no_word_away(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str) -> None:
    """A signal ends the driver as soon as the card was seen above the limit: still in the cell, while its children are ended, during the look at it, or while the gate
    is asked."""
    driver, _ = _watched(share, tmp_path, monkeypatch, lambda: "25000, 90, 300, 2000, 60")
    end_kids = driver.end_kids

    def signal(*_: Any) -> None:
        while not driver.card.over:
            time.sleep(0.01)
        raise SystemExit(143)
    monkeypatch.setattr(driver, where, signal)
    with pytest.raises(SystemExit):
        driver.next("T0")
    end_kids()
    driver.card.stop.set()
    got = share.decide(*share.cells_of(tmp_path / "bank/run-1"), KNOWN)
    assert (got["verdict"], got["no_room"]) == ("NOT USABLE", ["T0: 25000 MiB on the card, the limit is 24576"])
    assert "T0 did not finish: the driver ended before it had judged it" in got["problems"]
    assert share.blocked(tmp_path / "bank/run-2", KNOWN) == "run-1 ended with NOT USABLE"


def test_a_full_card_between_two_cells_is_not_the_next_cells(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    driver = share.Driver(_Run(share, tmp_path, monkeypatch, {}).args(1), share.pc.load(tmp_path / "known.json"))
    driver.card.over = 25000            # somebody had it for a moment after the last cell
    got = driver.play("T0")
    assert (got["why"], got["finished"], got["over_the_card_limit_mib"]) == ("", True, 0)


# ---------------------------------------------------------------- who else is on the card

Look = tuple[int, dict[int, tuple[int, str]]]


def _asked(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *looks: Look) -> tuple[list[str], int]:
    """What the driver, process 500, makes of the real gate's answers on a made-up machine, and how often it asks. A look: the card's memory in MiB, and who holds the card, by
    process: its parent and its command. The last look stays."""
    from chess_anti_engine.utils import gpu_gate
    asked = 0

    def check(tool: str, *, env: dict[str, str]) -> Any:
        nonlocal asked
        used, holders = looks[min(asked, len(looks) - 1)]
        proc, asked = tmp_path / f"look{asked}", asked + 1
        for pid, (parent, command) in {1: (0, "init"), 500: (1, "the driver"), **holders}.items():
            (proc / f"{pid}/fd").mkdir(parents=True)
            (proc / f"{pid}/status").write_text(f"Name:\tx\nUid:\t4242\t4242\nPPid:\t{parent}\n")
            (proc / f"{pid}/cmdline").write_bytes(command.replace(" ", "\0").encode())
            if pid in holders:
                (proc / f"{pid}/fd/3").touch()

        def fd_stat(fd: Path) -> Any:
            if "locked" in (fd.parents[1] / "cmdline").read_text():
                raise PermissionError(errno.EACCES, "denied")
            return SimpleNamespace(st_mode=stat.S_IFCHR, st_rdev=7)
        assert not {gpu_gate.ENV_ALLOW, gpu_gate.ENV_PASSED} & set(env)
        seams = gpu_gate.Seams(proc_root=proc, dev_root=tmp_path, home=tmp_path, uid=4242, pid=500, nvidia_smi=lambda a: str(used if "memory" in a[0] else 0), sleep=lambda _: None,
                               gpu_rdevs=lambda: {7}, fd_stat=fd_stat)
        return gpu_gate.check(tool, env={}, seams=seams)
    monkeypatch.setenv(gpu_gate.ENV_ALLOW, "yes")
    monkeypatch.setenv(gpu_gate.ENV_PASSED, "1:share_card")
    monkeypatch.setattr(share.time, "sleep", lambda _: None)
    gate = SimpleNamespace(check=check, ENV_ALLOW=gpu_gate.ENV_ALLOW, ENV_PASSED=gpu_gate.ENV_PASSED)
    return share.Driver.ask_gate(SimpleNamespace(gate=gate)), asked


FREE: Look = (3000, {})


@pytest.mark.parametrize(("looks", "said", "asked"), [
    ([FREE], "", 1),
    ([(9000, {}), (9000, {}), FREE], "", 3),                                                            # our own memory is still being given back
    ([(9000, {}), (3000, {700: (1, "python physics.py")}), FREE], "a process holds the GPU device: pid 700 via fd 3: python physics.py", 2),
    ([(3000, {700: (1, "python -m chess_anti_engine.run")}), FREE], "GPU work is running: pid 700", 1),
    ([(9000, {700: (500, "python player")}), (3000, {700: (500, "python player")})], "", 2),            # a player of ours that is not quite gone
    ([(3000, {700: (1, "/usr/lib/wsl/lib/nvidia-smi --query")}), FREE], "", 2),                         # somebody looks at the card
    ([(3000, {700: (1, "locked")}), FREE], "", 2),                                                      # it cannot be told what this one does, so the gate is asked again
    ([(9000, {})], "GPU memory.used 9000 MiB", 12)],                                                    # nobody accounts for it, and it stays
    ids=["free", "ours leaves", "a job that leaves", "a job by its name", "our player", "a look", "unreadable", "it stays"])
def test_a_job_that_the_gate_names_was_there_even_if_it_has_left(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, looks: list[Look], said: str, asked: int) -> None:
    got, times = _asked(share, tmp_path, monkeypatch, *looks)
    assert times == asked
    assert [r[:len(said)] for r in got] == ([said] if said else [])


def test_a_player_whose_crew_was_killed_stays_ours(share: Any) -> None:
    """With real processes: else the gate would call it somebody else's, and what the card held in that cell would not count."""
    player = "import subprocess as s, sys; print(s.Popen(['sleep', '5'], stdin=s.DEVNULL, stdout=s.DEVNULL, stderr=s.DEVNULL).pid, flush=True); sys.stdin.read()"
    code = f"""
import os, subprocess, sys
import sharecard
sharecard.adopt()
crew = subprocess.Popen([sys.executable, "-c", {player!r}], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
player = crew.stdout.readline().strip()
crew.kill()
crew.wait()
print(["PPid:", str(os.getpid())] in [x.split() for x in open(f"/proc/{{player}}/status")])
"""
    env = gpu_free_env({**os.environ, "PYTHONPATH": str(Path(share.__file__).parent)})
    assert subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, check=True).stdout == "True\n"


def test_a_card_that_cannot_be_read_stops_the_cell_and_is_no_finding(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(share.pc, "BLIND_S", 1.0)
    monkeypatch.setattr(share, "SHARED_BLIND_S", 1.0)
    answers = iter(["9000, 90, 300, 2000, 60"] * 5)

    def read() -> str:
        try:
            return next(answers)
        except StopIteration:
            raise subprocess.TimeoutExpired("nvidia-smi", 20) from None
    driver, _ = _watched(share, tmp_path, monkeypatch, read)
    got = driver.play("T0")
    driver.card.stop.set()
    assert "could not be read" in got["why"]
    assert all(k.p.poll() is not None for k in driver.kids)
    assert share.decide({"T0": got}, {}, KNOWN)["verdict"] == "UNREAD"


def test_for_how_long_the_card_may_go_unread(share: Any) -> None:
    """20 s, and 60 while two crews run: a crew that loads beside one that plays keeps the card's memory from being read. When one of them ends, the 20 s begin, but not a new 60."""
    assert [share.blind(now, seen=0.0, two=0.0) for now in (20.0, 20.1)] == [False, True]                # nobody shares
    assert [share.blind(now, seen=0.0, two=now) for now in (60.0, 60.1)] == [False, True]
    assert [share.blind(now, seen=0.0, two=15.0) for now in (35.0, 35.1)] == [False, True]
    assert [share.blind(now, seen=0.0, two=55.0) for now in (60.0, 60.1)] == [False, True]
    assert [share.blind(now, seen=90.0, two=15.0) for now in (110.0, 110.1)] == [False, True]            # a look begins it anew


def test_two_crews_hide_the_card_for_longer(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The real driver, and a card that is never read. The crews that hang make no move: one alone, two, and one whose neighbour has ended."""
    monkeypatch.setattr(share.pc, "BLIND_S", 1.0)
    monkeypatch.setattr(share, "SHARED_BLIND_S", 5.0)
    took = []
    for n, hang in enumerate((["S0/a"], ["T0/a", "T0/b"], ["T0/b"])):
        (tmp_path / str(n)).mkdir()
        run = _Run(share, tmp_path / str(n), monkeypatch, {x: ["hang"] for x in hang})
        driver = share.Driver(run.args(1), {**share.pc.load(tmp_path / str(n) / "known.json"), "players": 0})
        got = driver.play(hang[0][:2])          # no thread looks at the card
        assert "the card's memory could not be read for " in got["why"]
        took.append(float(got["why"].partition(" read for ")[2].partition(" s")[0]))
    assert 1.0 <= took[0] < 4.5
    assert 5.0 <= took[1] < 15.0
    assert 1.0 <= took[2] < 4.5


@pytest.mark.parametrize("what", ["touched", "gone"])
@pytest.mark.parametrize(("hangs", "cells"), [(["T0/a", "T0/b"], ["S0", "T0"]), (["S0/check"], ["S0"])], ids=["while two crews play", "while the games are looked at"])
def test_a_game_ends_the_run_at_once(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], hangs: list[str], cells: list[str],
                                     what: str) -> None:
    """The line's play.sh touches its hold file, which lies there since the gap was opened; its back.sh takes the file away."""
    run, hold, made = _Run(share, tmp_path, monkeypatch, {x: ["hang"] for x in hangs}), tmp_path / "LO-HOLD", []
    known = tmp_path / "known.json"
    known.write_text(json.dumps({**share.pc.load(known), "players": 0}))        # nothing waits for the moves of these crews, because they never make one
    hold.touch()
    kid = share.Driver.kid

    def follow(self: Any, name: str, *a: Any, **k: Any) -> Any:
        made.append(kid(self, name, *a, **k))
        if name == hangs[-1].partition("/")[2]:
            threading.Timer(0.5, hold.touch if what == "touched" else hold.unlink).start()
        return made[-1]
    monkeypatch.setattr(share.Driver, "kid", follow)
    began, since = time.monotonic(), time.time_ns() + 10**7            # a file's clock may be some milliseconds behind
    with pytest.raises(SystemExit) as stopped:
        run.launch(hold=str(hold), since=since)
    assert (stopped.value.code, run.played()) == (3, cells)
    assert time.monotonic() - began < 30
    assert all(k.p.poll() is not None for k in made)
    got = share.pc.load(tmp_path / "bank/run-1/decision.json")
    assert (got["verdict"], got["problems"][0]) == ("UNREAD", f"{cells[-1]} did not finish: the driver ended before it had judged it")
    printed = capsys.readouterr().out
    assert ("LO-HOLD was touched after the launch: somebody wants the card" if what == "touched" else "LO-HOLD is gone: the line has the card back") in printed
    assert " == UNREAD -> " in printed.splitlines()[-1]


def test_a_game_between_two_cells_lets_no_other_begin(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, hold = _Run(share, tmp_path, monkeypatch, {}), tmp_path / "LO-HOLD"
    hold.touch()
    monkeypatch.setattr(share.Driver, "ask_gate", lambda self: hold.touch() or [])
    with pytest.raises(SystemExit) as stopped:
        run.launch(hold=str(hold), since=time.time_ns() + 10**7)
    assert stopped.value.code == 3
    assert (tmp_path / "bank/run-1/S0/cell.json").exists()
    assert not (tmp_path / "bank/run-1/T0").exists()


def test_a_cell_leaves_time_for_the_look_and_the_look_ends_with_the_run(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    driver, _ = _watched(share, tmp_path, monkeypatch, lambda: "9000, 90, 300, 2000, 60")
    monkeypatch.setattr(driver, "left", lambda: share.LOOK_S + 1.0)
    began = time.monotonic()
    got = driver.play("T0")
    driver.card.stop.set()
    assert (got["finished"], got["why"]) == (False, "time limit")
    assert got["crews"]["a"]["digest"] == KNOWN[0]["digest"]            # it was looked at all the same
    assert time.monotonic() - began < 30
    (tmp_path / "2").mkdir()
    run = _Run(share, tmp_path / "2", monkeypatch, {"S0/check": ["hang"]})
    driver = share.Driver(run.args(1), share.pc.load(tmp_path / "2/known.json"))
    (driver.out / "S0").mkdir()
    made, kid = [], driver.kid
    monkeypatch.setattr(driver, "kid", lambda *a, **k: made.append(kid(*a, **k)) or made[-1])
    monkeypatch.setattr(driver, "left", lambda: 0.5)
    began = time.monotonic()
    assert driver.look_at("S0") == "the look at it took too long"
    assert time.monotonic() - began < 30
    assert made[0].p.poll() is not None
    assert min(share.NEED_S.values()) > share.LOOK_S + 200.0            # a cell that begins has the time that it takes, and the look's


@pytest.mark.parametrize("in_time", [False, True], ids=["stuck", "in time"])
def test_the_time_ends_whatever_still_runs_but_not_the_reading(share: Any, tmp_path: Path, in_time: bool) -> None:
    """With a real clock and a second left: a driver that is stuck in a cell for a minute, and one that is done at once but then reads for longer than the second."""
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs/generations.json").write_text(json.dumps({"halves": KNOWN, "programs": _programs(share, tmp_path / "inputs/programs")}))
    code = f"""
import argparse, threading, time
from pathlib import Path
from types import SimpleNamespace
import sharecard as share
class Driver:
    budget = 1.0
    def __init__(self, a, given):
        self.out, self.card = Path(a.out), SimpleNamespace(seen=0.0, run=lambda: None, stop=threading.Event())
        self.out.mkdir()
    def left(self):
        return 1.0
    def next(self, cell):
        time.sleep({0 if in_time else 60})
        return False
def table(res):
    time.sleep(1.5)
    yield "read"
share.BANK, share.Driver, share.table = Path({str(tmp_path)!r}), Driver, table
share.run(argparse.Namespace(out={str(tmp_path / "run-1")!r}, code="", dry="", minutes=1.0, hold="", rule_only=False))
"""
    env = gpu_free_env({**os.environ, "PYTHONPATH": str(Path(share.__file__).parent)})
    p = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=40, check=False)
    assert (p.returncode, "the time is up : stopped, with the running cell" in p.stdout) == ((0, False) if in_time else (128 + 14, True)), p.stderr
    assert "\nread \n" in p.stdout
    assert "== UNREAD ->" in p.stdout


def test_a_machine_without_memory_stops_the_cell(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    driver, _ = _watched(share, tmp_path, monkeypatch, lambda: "9000, 90, 300, 2000, 60")
    monkeypatch.setattr(share.pc, "free_mib", lambda: 8 * 1024 - 1)
    fast = SimpleNamespace(**{k: getattr(time, k) for k in ("sleep", "strftime", "time_ns")}, monotonic=lambda: 50.0 * time.monotonic())       # it looks every 5 s
    monkeypatch.setattr(share, "time", fast)
    monkeypatch.setattr(share.pc, "BLIND_S", 1e12)
    got = driver.play("T0")
    driver.card.stop.set()
    assert got["why"].startswith("only 8191 MiB of the machine's memory are free")
    assert all(k.p.poll() is not None for k in driver.kids)


def test_no_cell_begins_that_cannot_end_in_time_and_the_cache_is_the_first_to_go(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run, last = _Run(share, tmp_path, monkeypatch, {}), ["L0"]
    monkeypatch.setattr(share.Driver, "left", lambda _: 229.0 if last[0] in run.played() else 1e9)
    verdict, played, got = run.launch()
    assert (verdict, played) == ("UNREAD", ["S0", "T0", "L0"])
    assert got["problems"] == ["L1 was not played", "T1 was not played", "S1 was not played"]
    (tmp_path / "played").unlink()
    last[0] = "S1"
    assert run.launch()[:2] == ("TWO LANES", ["S0", "T0", "L0", "L1", "T1", "S1"])


def test_a_rehearsal_gives_the_lock_away_only_when_its_piece_is_over(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock, stands = tmp_path / "lock", _Run(share, tmp_path, monkeypatch, {})
    lock.touch()
    waiters: list[threading.Thread] = []
    # while the lock is free, whoever waits for it has as much time as he needs
    monkeypatch.setattr(share, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: waiters[-1].join(20.0), strftime=time.strftime))
    with lock.open() as ours, lock.open() as others:
        fcntl.flock(ours, fcntl.LOCK_EX)
        monkeypatch.setenv("SHARE_LOCK_FD", str(ours.fileno()))
        for n, (held, given_away) in enumerate(((share.PIECE_S - 60.0, False), (share.PIECE_S + 1.0, True))):
            monkeypatch.setenv("SHARE_LOCKED_AT", str(time.monotonic() - held))
            driver = share.Driver(_Run.args(stands, n), {"halves": KNOWN})
            had = []
            waiters.append(threading.Thread(target=lambda had=had: (fcntl.flock(others, fcntl.LOCK_EX), had.append(1), fcntl.flock(others, fcntl.LOCK_UN)), daemon=True))
            waiters[-1].start()
            driver.my_turn()
            assert bool(had) == given_away
            with lock.open() as third, pytest.raises(BlockingIOError):
                fcntl.flock(third, fcntl.LOCK_EX | fcntl.LOCK_NB)            # in either case it is ours again
        fcntl.flock(ours, fcntl.LOCK_UN)
        for w in waiters:
            w.join(5.0)


def test_a_reading_that_breaks_does_not_hide_the_word(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    run = _Run(share, tmp_path, monkeypatch, {})
    run.launch()
    capsys.readouterr()

    def parts(*_: Any) -> Iterator[str]:
        yield "half of it"
        raise KeyError("played")
    monkeypatch.setattr(share, "parts", parts)
    share.read(run.args(1))
    printed = capsys.readouterr().out
    assert "the reading parts broke: KeyError: 'played'" in printed
    assert "by the stamps alone r" in printed
    assert " == TWO LANES -> " in printed.splitlines()[-1]


@pytest.mark.parametrize("end", [SystemExit(143), RuntimeError("a fault of the driver")])
def test_whatever_ends_the_cells_the_word_is_printed(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], end: BaseException) -> None:
    run, following = _Run(share, tmp_path, monkeypatch, {}), share.Driver.next

    def stop(driver: Any, cell: str) -> bool:
        if cell == "D1":
            raise end
        return following(driver, cell)
    monkeypatch.setattr(share.Driver, "next", stop)
    with pytest.raises(type(end)):
        run.launch()
    assert " == TWO LANES -> " in capsys.readouterr().out.splitlines()[-1]
    assert json.loads((tmp_path / "bank/run-1/decision.json").read_text())["verdict"] == "TWO LANES"


def test_hold_stops_a_launch_and_the_next_cell(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run(share, tmp_path, monkeypatch, {})
    monkeypatch.setattr(share, "BANK", tmp_path)
    (tmp_path / "inputs").mkdir()
    shutil.copyfile(tmp_path / "known.json", tmp_path / "inputs/generations.json")
    driver = share.Driver(run.args(1), share.pc.load(tmp_path / "known.json"))
    driver.dry = ""
    (tmp_path / "HOLD").touch()
    with pytest.raises(SystemExit) as stopped:
        driver.play("S0")
    assert stopped.value.code == 3
    assert not (tmp_path / "bank/run-1/S0").exists()
    monkeypatch.setattr(share, "Driver", lambda *_: pytest.fail("it was started"))
    args = run.args(2)
    args.dry = ""
    with pytest.raises(SystemExit) as stopped:
        share.run(args)
    assert stopped.value.code == 1


def test_the_look_at_a_cell_never_sees_the_card(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run(share, tmp_path, monkeypatch, {})
    driver = share.Driver(run.args(1), share.pc.load(tmp_path / "known.json"))
    driver.env["CUDA_VISIBLE_DEVICES"] = "0"            # as in a real run, whose crews and learn steps do see it
    (driver.out / "S0").mkdir()
    assert driver.look_at("S0") == ""                   # the stand-in ends with an error if it sees a card
    assert share.pc.load(driver.out / "S0/check.json")["net"]["different"] == 0


def test_no_child_asks_for_2_mib_pages(share: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run(share, tmp_path, monkeypatch, {})
    monkeypatch.setenv("NUMPY_MADVISE_HUGEPAGE", "1")           # numpy's default: the driver's word has to replace it
    driver = share.Driver(run.args(1), share.pc.load(tmp_path / "known.json"))
    asks = "from numpy._core import multiarray; print(bool(multiarray._get_madvise_hugepage()))"
    assert subprocess.run([sys.executable, "-c", asks], env=gpu_free_env(driver.env), capture_output=True, text=True, check=True).stdout == "False\n"


def test_a_child_runs_the_worktree_that_the_driver_was_given(share: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The runs' Python has the live checkout installed: without this look a wrong path would play other code without a word."""
    monkeypatch.setattr(share.pc, "tie_to_driver", lambda: None)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    share.begin()
    monkeypatch.setenv("PYTHONPATH", str(ROOT.parent))
    with pytest.raises(SystemExit, match="this process runs the code of"):
        share.begin()
