"""VN's Stockfish panel: each arm read against its own control at the same elapsed job time (either side cut back),
the registered cells (the union of what every reading needs), the held-out pilot on the last unused chunks, the
equal-generation readings beside it, each UNREAD cause, and the choice of the next main line in every registered
case. No game is played; cell files are synthetic."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from scripts import vk_panel as kp
from scripts import vm_panel as vp
from scripts import vn_checks
from scripts import vn_panel as np_

B = 375
N_H = 13
RUNGS = {"100": "e2350", "256": "n768"}


def _start(lines: tuple[str, ...], stopped: dict | None = None, n_h: int = N_H, totals: dict[str, int] | None = None,
           unknown: tuple[str, ...] = (), per: dict[str, list[int]] | None = None) -> dict:
    """A sealed run's start record as the panel reads it. Every line takes 2,400 x n_h time units in all (one
    generation of M, W, T, P is 100 x n_h), so every reading is at each line's last four, unless ``totals`` gives
    a line another total (spread evenly, the remainder on its first generation) or ``per`` its generations' times.
    ``unknown``: lines with a generation whose job time is unknown."""
    n = {x: (n_h if x == "H" else 24) for x in lines}
    ns: dict[str, dict] = {}
    for x in lines:
        total = (totals or {}).get(x, 2400 * n_h)
        ns[x] = {B + k: total // n[x] for k in range(1, n[x] + 1)}
        ns[x][B + 1] += total - sum(ns[x].values())
        if per and x in per:
            ns[x] = dict(enumerate(per[x], B + 1))
    for x in unknown:
        ns[x][B + 2] = None
    made = {x: {"job_ns": None if x in unknown else sum(ns[x].values()), "generations": n[x], "lost_ns": 0}
            for x in lines}
    return np_.with_matches({"base": B, "lines": list(lines), "n": n, "stopped": stopped or {}, "rungs": RUNGS,
                             "elapsed": made, "generation_ns": ns})


C_TOTAL = 2400 * N_H  # every line's total in _start, unless given
PER = 100 * N_H  # one generation of a line other than H
TM, HM = ("T", "M"), ("H", "M")


SMALL, WITH_W, FULL = ("M", "T", "H"), ("M", "W", "T", "H"), ("M", "W", "T", "P", "H")


# ── The time match: both sides of every contrast at the same elapsed job time ──


@pytest.mark.parametrize(("h_total", "g"), [
    (C_TOTAL, B + 24),                # H took exactly the control's whole time
    (20 * PER, B + 20),               # exactly the control's time after 20 generations
    (20 * PER + PER // 2 - 1, B + 20),  # nearer 20 than 21
    (20 * PER + PER // 2 + 1, B + 21),  # nearer 21
    (20 * PER + PER // 2, B + 21),    # a tie goes to the later generation
    (4 * PER, B + 4),                 # the lower end: the first generation with four behind it
    (10 * PER - PER // 2, B + 10),    # a tie among the early generations
])
def test_a_faster_arm_keeps_its_last_four_and_cuts_the_control_back(h_total, g):
    m = _start(SMALL, totals={"H": h_total})["matched"][HM]
    assert m == {"arm_total_ns": h_total, "control_total_ns": C_TOTAL, "t_ns": h_total, "arm_g": B + N_H,
                 "control_g": g, "arm_ns": h_total, "control_ns": (g - B) * PER,
                 "gap": (h_total - (g - B) * PER) / h_total, "cause": None}


@pytest.mark.parametrize(("line", "total", "m_total", "g", "arm_ns"), [
    ("T", 24 * 1378, C_TOTAL, B + 23, 23 * 1378),        # 6% slower a generation: one generation fewer
    ("T", 24 * 1404, C_TOTAL, B + 22, 22 * 1404),        # 8%: two fewer
    ("T", 24 * 1326, C_TOTAL, B + 24, 24 * 1326),        # 2%: still nearest at its last
    ("T", 24 * 200, 4100, B + 21, 4200),                 # a tie (4,000 and 4,200 about 4,100): the later one
    ("T", 24 * 200, 4099, B + 20, 4000),                 # just nearer the earlier one
    ("H", 13 * 2880, C_TOTAL, B + 11, 11 * 2880),        # H over the control's total is cut, not unread
    ("H", 13 * 2450, C_TOTAL, B + 13, 13 * 2450),        # H 2% over: its last four stand
])
def test_a_slower_arm_is_cut_back_and_the_control_keeps_its_last_four(line, total, m_total, g, arm_ns):
    m = _start(SMALL, totals={line: total, "M": m_total})["matched"][line, "M"]
    assert m == {"arm_total_ns": total, "control_total_ns": m_total, "t_ns": m_total, "arm_g": g, "control_g": B + 24,
                 "arm_ns": arm_ns, "control_ns": m_total, "gap": (arm_ns - m_total) / m_total, "cause": None}


def _nearest(ns: list[int], t: int) -> int:
    """Written out a second time, as a walk from the last generation down: later wins a tie."""
    best, at = None, 0
    for g in range(len(ns), 3, -1):
        d = abs(sum(ns[:g]) - t)
        if best is None or d < best:
            best, at = d, g
    return at


def test_the_match_is_the_rule_on_random_traces_and_the_same_from_either_side():
    rng = random.Random(20261219)
    cut = {"arm": 0, "control": 0, "neither": 0, "unread": 0}
    for _ in range(400):
        n_h = rng.randint(6, 24)
        t, m = ([rng.randint(50, 150) for _ in range(24)] for _ in range(2))
        h = [rng.randint(50, 150) * 24 // n_h for _ in range(n_h)]
        start = _start(SMALL, n_h=n_h, per={"T": t, "M": m, "H": h})
        for line, ns in (("T", t), ("H", h)):
            out = start["matched"][line, "M"]
            least = min(sum(ns), sum(m))
            assert (out["arm_g"], out["control_g"]) == (B + _nearest(ns, least), B + _nearest(m, least))
            assert least in (out["arm_ns"], out["control_ns"])  # the faster line is read at its own end
            gap = (sum(ns[:out["arm_g"] - B]) - sum(m[:out["control_g"] - B])) / least
            assert out["gap"] == gap
            assert (out["cause"] is None) is (abs(gap) <= 0.10)
            back = np_.match_time(start, "M", line)  # the sides swapped: the same two generations, the gap negated
            assert (back["arm_g"], back["control_g"], back["gap"]) == (out["control_g"], out["arm_g"], -gap)
            cut["unread" if out["cause"] else "arm" if out["arm_g"] < B + len(ns)
                else "control" if out["control_g"] < B + 24 else "neither"] += 1
    assert min(cut["arm"], cut["control"], cut["neither"]) > 50  # every case is met, most traces are read
    assert cut["unread"] < 10


def test_a_gap_above_the_tolerance_or_an_unknown_time_is_the_only_unread_on_time():
    assert np_.MATCH_TOLERANCE == 0.10
    # T's generation 22 ends 3,120 (10% of M's 31,200) short of M's total and generation 23 far past it: still read
    at = [1000] * 21 + [7080, 20000, 1000]
    m = _start(SMALL, per={"T": at})["matched"][TM]
    assert (m["arm_g"], m["arm_ns"], m["gap"], m["cause"]) == (B + 22, 28080, -0.10, None)
    at[0] -= 1  # one unit further apart
    m = _start(SMALL, per={"T": at})["matched"][TM]
    assert m["cause"] is not None
    assert "within 10%" in m["cause"]
    assert "amendment" in m["cause"]
    assert (m["arm_g"], m["control_g"], m["arm_ns"]) == (B + 22, B + 24, 28079)  # what it found is still recorded
    over = _start(SMALL, per={"T": [1000] * 21 + [13320, 1000, 1000]})["matched"][TM]
    assert (over["arm_g"], over["gap"], over["cause"]) == (B + 22, 0.10, None)  # the same limit above t*
    over = _start(SMALL, per={"T": [1001] + [1000] * 20 + [13320, 1000, 1000]})["matched"][TM]
    assert over["cause"] is not None
    # the arm's whole run shorter than the control's first four generations: nothing to read it against
    assert "within 10%" in _start(SMALL, totals={"H": 3 * PER})["matched"][HM]["cause"]
    for line, pairs in (("M", (TM, HM)), ("H", (HM,))):
        start = _start(SMALL, unknown=(line,))
        for pair in (TM, HM):
            m = start["matched"][pair]
            if pair in pairs:
                assert f"line {line} unknown" in m["cause"]
                assert (m["arm_g"], m["control_g"], m["gap"]) == (None, None, None)
                assert m["control_total_ns" if line == "M" else "arm_total_ns"] is None
                assert m["arm_total_ns" if line == "M" else "control_total_ns"] == C_TOTAL
            else:
                assert m["cause"] is None


def test_the_normal_gap_is_half_a_generation_of_the_slower_line_at_most():
    """Evenly paced lines, any speed ratio a run could show: never near the tolerance at the registered counts."""
    worst = 0.0
    for pct in range(60, 161):
        start = _start(SMALL, totals={"T": 24 * 13 * pct, "H": 13 * 24 * pct})
        for pair, n in ((TM, 24), (HM, N_H)):
            m = start["matched"][pair]
            assert m["cause"] is None
            slower = 1 / n if pct > 100 else 1 / 24
            assert abs(m["gap"]) <= slower * max(pct, 100) / min(pct, 100) / 2 + 1e-12
            if 85 <= pct <= 115:
                worst = max(worst, abs(m["gap"]))
    assert worst < np_.MATCH_TOLERANCE / 2


def test_every_contrast_of_the_roster_is_matched_on_its_own_two_lines():
    start = _start(FULL, totals={"W": 18 * PER, "T": 22 * PER, "P": 20 * PER, "H": 15 * PER})
    ends = {k: (m["arm_g"] - B, m["control_g"] - B) for k, m in start["matched"].items()}
    assert ends == {("W", "M"): (24, 18),
                    ("T", "W"): (20, 24), ("P", "W"): (22, 24), ("H", "W"): (13, 20),
                    ("T", "M"): (24, 22), ("P", "M"): (24, 20), ("H", "M"): (13, 15)}
    assert set(_start(SMALL)["matched"]) == {TM, HM}
    assert set(_start(WITH_W, stopped={"H": 380})["matched"]) == {("W", "M"), ("T", "W"), ("T", "M")}
    assert set(_start(WITH_W, stopped={"W": 380})["matched"]) == {("T", "M"), ("H", "M")}


# ── Plan: the union of the cells every reading needs ───────────────────────


def _cells(line: str, g: int) -> set[tuple]:
    """The 32 cells of ``line``'s four generations ending at ``B + g``: (line, generation, depth, chunk)."""
    return {(line, B + g - 3 + j, s, k) for j, block in enumerate(np_.tm.BLOCKS) for k in block for s in (100, 256)}


def _planned(start: dict) -> set[tuple]:
    rows = np_.plan(start, RUNGS)
    out = {(r["line"], r["generation"], r["sims"], r["chunk"]) for r in rows}
    assert len(out) == len({r["label"] for r in rows}) == len(rows)  # each cell once
    for r in rows:
        assert r["rung"] == RUNGS[str(r["sims"])]
        assert set(r) == {"label", "line", "generation", "sims", "rung", "chunk"}  # VK's cell row, nothing added
    return out


@pytest.mark.parametrize(("lines", "c"), [(SMALL, "M"), (WITH_W, "W"), (FULL, "W")])
def test_at_equal_times_the_panel_is_every_lines_last_four_and_cs_nets_at_hs_generations(lines, c):
    start = _start(lines)
    assert np_.control_line(start) == c
    want = set().union(*(_cells(x, N_H if x == "H" else 24) for x in lines), _cells(c, N_H))
    assert _planned(start) == want
    assert len(want) == 32 * len(lines) + 32
    rows = np_.plan(start, RUNGS)
    assert rows[0]["label"] == "e2350_M-396_s100_c0"
    assert [r["chunk"] for r in rows[:len(lines) + 1]] == [0] * (len(lines) + 1)
    assert {(r["line"], r["generation"] - B) for r in rows[:len(lines) + 1]} == {
        *((x, 10 if x == "H" else 21) for x in lines), (c, 10)}


@pytest.mark.parametrize(("totals", "extra", "cells"), [
    ({}, [], 128),
    ({"T": 24 * 1378}, [("T", 23)], 160),                                 # T 6% slower: its own nets one back
    ({"T": 24 * 1378, "H": 23 * PER}, [("T", 23), ("M", 23)], 192),
    ({"H": 18 * PER}, [("M", 18)], 160),
    ({"H": 13 * PER}, [], 128),                                           # g = B+13: the equal-generation cells
    ({"H": 13 * 2880}, [("H", 11)], 160),                                 # H cut back
    ({"T": 22 * PER, "H": 18 * PER}, [("M", 22), ("M", 18)], 192),        # M slowest: two fours of M
    ({"T": 22 * PER, "H": 22 * PER}, [("M", 22)], 160),                   # both matched to the same four of M
    ({"T": 2 * C_TOTAL, "H": 13 * 2880}, [("T", 12), ("H", 11)], 192),
])
def test_the_plan_is_the_union_of_every_readings_cells_each_once(totals, extra, cells):
    want = set().union(_cells("M", 24), _cells("T", 24), _cells("H", 13), _cells("M", 13), *(_cells(x, g) for x, g in extra))
    got = _planned(_start(SMALL, totals=totals))
    assert got == want
    assert len(got) == cells


def test_the_worst_case_is_one_extra_four_a_contrast():
    """Reached when M is the slowest line and C the next: every contrast then cuts its control at another place."""
    small = _start(SMALL, totals={"T": 22 * PER, "H": 18 * PER})
    with_w = _start(WITH_W, totals={"W": 23 * PER, "T": 21 * PER, "H": 18 * PER})
    full = _start(FULL, totals={"W": 23 * PER, "T": 21 * PER, "P": 19 * PER, "H": 17 * PER})
    assert [len(_planned(x)) for x in (small, with_w, full)] == [192, 320, 416]
    rng = random.Random(7)
    for lines, most in ((SMALL, 192), (WITH_W, 320), (FULL, 416)):
        for _ in range(60):
            totals = {x: rng.randint(int(0.6 * C_TOTAL), int(1.6 * C_TOTAL)) for x in lines}
            assert 32 * (len(lines) + 1) <= len(_planned(_start(lines, totals=totals))) <= most


def test_equal_generation_cells_are_listed_once_for_every_count_of_h():
    assert len(_planned(_start(SMALL, n_h=24))) == 96  # C's nets at H's generations are its own last four
    assert len(_planned(_start(SMALL, n_h=20))) == 128  # B+17..B+20 against B+21..B+24: no overlap
    assert len(_planned(_start(SMALL, n_h=4))) == 128
    # A partial overlap: C's B+21 and B+22 are read on their own blocks' chunks and, for the equal-generation
    # reading, on the chunks of H's blocks. Other chunks, so other cells: nothing is dropped or shared.
    got = _planned(_start(SMALL, n_h=22))
    assert len(got) == 128
    blocks = np_.tm.BLOCKS
    assert {k for x, g, _, k in got if (x, g) == ("M", B + 21)} == {*blocks[0], *blocks[2]}


def test_the_panel_plans_exactly_the_generation_counts_the_schedule_accepts():
    """One definition of the valid counts, used by the schedule (so by the claim) and by the panel."""
    for n_h in range(-1, 27):
        ok = 4 <= n_h <= 24
        assert vn_checks.valid_n_h(n_h) is ok
        lines = {**vn_checks.roster("M", False), "H": {"source": "M", "n": n_h}}
        if ok:
            assert len(vn_checks.schedule(B, lines)) == 48 + n_h
            assert np_.plan(_start(SMALL, n_h=n_h), RUNGS)
        else:
            with pytest.raises(ValueError, match="generation counts"):
                vn_checks.schedule(B, lines)
            if n_h > 24:
                with pytest.raises(ValueError, match="H's generation count"):
                    np_.plan(_start(SMALL, n_h=n_h), RUNGS)
    start = _start(SMALL)
    for n_h in (0, 3, 25):
        with pytest.raises(ValueError, match="H's generation count"):
            np_.plan({**start, "n": {**start["n"], "H": n_h}}, RUNGS)
    assert not vn_checks.valid_n_h(13.0)
    assert not vn_checks.valid_n_h(True)


def test_a_contrast_unread_on_time_plans_no_matched_cells_and_a_stopped_line_none_at_all():
    # T's time unknown: the equal-generation cells and H's matched ones stay
    assert _planned(_start(SMALL, unknown=("T",), totals={"H": 18 * PER})) == set().union(
        _cells("M", 24), _cells("T", 24), _cells("M", 13), _cells("H", 13), _cells("M", 18))
    # no generation of T near M's total: the generations the rule found are recorded, and none of their cells played
    start = _start(SMALL, per={"T": [PER] * 18 + [12 * PER] + [PER] * 5})
    assert (start["matched"][TM]["arm_g"], start["matched"][TM]["cause"] is None) == (B + 19, False)
    assert _planned(start) == set().union(_cells("M", 24), _cells("T", 24), _cells("M", 13), _cells("H", 13))
    start = _start(WITH_W, stopped={"H": 380})
    assert _planned(start) == set().union(*(_cells(x, 24) for x in ("M", "W", "T")))
    assert {r["line"] for r in np_.pilot_rows(start, "100", "e2350")} == {"M", "W", "T"}
    # C stopped: no equal-generation reading against it, and T and H are still read against M, time-matched
    start = _start(WITH_W, stopped={"W": 380}, totals={"H": 18 * PER})
    assert _planned(start) == set().union(_cells("M", 24), _cells("T", 24), _cells("H", 13), _cells("M", 18))


def test_pilot_is_on_the_last_unused_chunks_at_each_lines_last_generation():
    start = _start(FULL, totals={"T": 24 * 1404})
    rows = np_.pilot_rows(start, "256", "n768")
    assert len(rows) == 10
    assert np_.PILOT_CHUNKS == (22, 23)
    assert {r["chunk"] for r in rows} == {22, 23}
    assert {(r["line"], r["generation"]) for r in rows} == {("M", B + 24), ("W", B + 24), ("T", B + 24),
                                                           ("P", B + 24), ("H", B + 13)}
    assert not {r["label"] for r in rows} & {r["label"] for r in np_.plan(start, RUNGS)}
    used = {*range(16), *vp.PILOT_CHUNKS, 18, 19, *kp.PILOT_CHUNKS}  # the panel, VM's, VM2's and VK's pilots
    assert not set(np_.PILOT_CHUNKS) & used
    assert used | set(np_.PILOT_CHUNKS) == set(range(24))  # the book's 2,400 openings are now exhausted
    assert rows[0]["label"] == "pilot_n768_M-399_s256_c22"


def test_cells_are_vks_arguments_under_this_runs_event(monkeypatch, tmp_path):
    model = (tmp_path / "model_avg.pt", "ab" * 32, tmp_path / "manifest.json", "2.10.0")
    monkeypatch.setattr(kp, "_inputs", lambda run, bank, start, row: model)
    start = {**_start(SMALL), "syzygy": "/tb/a:/tb/b"}
    row = np_.plan(start, RUNGS)[1]
    ours = np_.argv(tmp_path, tmp_path / "bank", tmp_path / "out", start, row)
    theirs = kp.argv(tmp_path, tmp_path / "bank", tmp_path / "out", start, row)
    differing = [(a, b) for a, b in zip(ours, theirs, strict=True) if a != b]
    assert differing == [("scratch-vn", "scratch-vk")]
    assert row["label"] in ours
    assert np_.find({**start}, row["label"]) == row
    with pytest.raises(ValueError, match="unplanned cell"):
        np_.find(start, "e2350_T-380_s100_c0")


# ── Contrasts and words ────────────────────────────────────────────────────

BASE = [0.5, 0.0, 0.5, 1.0]  # mean 0.5
CYCLES = {
    "gain": [0.5, 1.0, 0.5, 1.0],  # mean 0.75
    "more": [0.5, 1.0, 0.5, 0.5, 1.0, 1.0, 0.5, 0.5],  # mean 0.6875
    "harm": [0.5, 0.0, 0.5, 0.0],  # mean 0.25
    "same": [0.0, 0.5, 1.0, 0.5],  # mean 0.5
    "base": BASE,
}


def _scores(cycle: list[float]) -> dict:
    return {s: {i: cycle[i % len(cycle)] for i in range(1600)} for s in np_.tm.DEPTHS}


def _panel(arm: str, control: str, a: str, c: str = "base") -> dict:
    return {(s, key): v for key, cyc in ((arm, CYCLES[a]), (control, CYCLES[c])) for s, v in _scores(cyc).items()}


@pytest.mark.parametrize(("a", "c", "word", "sign"), [
    ("gain", "base", "CLEAR GAIN", 1), ("harm", "base", "HARM", -1), ("same", "base", "NO CLEAR GAIN", 0),
    ("base", "gain", "HARM", -1), ("gain", "gain", "NO CLEAR GAIN", 0),
])
def test_contrast_reads_the_arm_against_the_named_control(a, c, word, sign):
    out = np_.contrast("T", "W", _panel("T", "W", a, c), RUNGS)
    assert (out["verdict"], out["control"], out["reported_100"]) == (word, "W", word)
    point = out["256"]["point"]
    assert (point > 0) - (point < 0) == sign
    assert out["256"]["bound"] == kp.bound(out["256"]["se"])
    assert "word" not in out["readout"]


def test_256_simulations_decide_and_100_is_reported():
    panel = {(100, "T"): _scores(CYCLES["gain"])[100], (256, "T"): _scores(BASE)[256],
             (100, "M"): _scores(BASE)[100], (256, "M"): _scores(BASE)[256]}
    out = np_.contrast("T", "M", panel, RUNGS)
    assert (out["verdict"], out["reported_100"]) == ("NO CLEAR GAIN", "CLEAR GAIN")
    panel[256, "T"], panel[100, "T"] = panel[100, "T"], panel[256, "T"]
    out = np_.contrast("T", "M", panel, RUNGS)
    assert (out["verdict"], out["reported_100"]) == ("CLEAR GAIN", "NO CLEAR GAIN")


def test_a_validity_band_leaves_the_contrast_unread():
    big = {(s, "T"): {i: [1.0, 1.0, 0.5, 1.0][i % 4] for i in range(1600)} for s in np_.tm.DEPTHS}  # mean 0.875
    out = np_.contrast("T", "M", {**_panel("T", "M", "gain"), **big}, RUNGS)
    assert out["verdict"] == "UNREAD"
    assert "validity band" in out["unread"][0]


# ── decide: every contrast against its own control ─────────────────────────


def _decide_on(monkeypatch, tmp_path: Path, lines: tuple[str, ...], cycles: dict[Any, str], *,
               skip: tuple[str, ...] = (), **start_kw) -> dict:
    """decide over sealed markers on disk, with the cell audit replaced by synthetic pair scores. ``cycles``: four
    generations of a line -> their score cycle (default "base"). A key is (line, k) for the four ending at
    generation B + k, or a line alone for its own last four. The same net scores differently in two fours, so a
    reading that took another four's cells shows it."""
    start = _start(lines, **start_kw)
    monkeypatch.setattr(np_, "_start", lambda run, rungs, end_sha: start)
    monkeypatch.setattr(np_, "pilot", lambda run, bank, out, end_sha: {s: {"chosen": RUNGS[s]} for s in RUNGS})

    def audit(_run, _bank, _out, _start, row, **_commit):
        block = next(j for j, b in enumerate(np_.tm.BLOCKS) if row["chunk"] in b)
        k = row["generation"] + 3 - block - B
        own = k == (N_H if row["line"] == "H" else 24)
        cyc = CYCLES[cycles.get((row["line"], k), cycles.get(row["line"], "base") if own else "base")]
        lo = 100 * row["chunk"]
        return {i: cyc[i % len(cyc)] for i in range(lo, lo + 100)}, {}

    monkeypatch.setattr(np_, "_audit", audit)
    for r in np_.plan(start, RUNGS):
        if r["label"] not in skip:
            (tmp_path / "cells" / r["label"]).mkdir(parents=True, exist_ok=True)
            (tmp_path / "cells" / r["label"] / "DONE").write_text("{}")
    return np_.decide(tmp_path, tmp_path, tmp_path, RUNGS, "e" * 64)


def _words(data: dict) -> dict[str, str]:
    return {a: v["verdict"] for a, v in data["arms"].items()}


def _equal(data: dict) -> dict[str, str]:
    return {a: v["verdict"] for a, v in data["reported"]["equal_generations"].items()}


def _four(k: int) -> list[int]:
    return [B + k - 3, B + k - 2, B + k - 1, B + k]


def test_decide_reads_each_arm_against_its_own_control(monkeypatch, tmp_path):
    """W against M; T, H and P against W. W gains over M and T equals W: T reads NO CLEAR GAIN (against M it would
    read CLEAR GAIN), and H below W reads HARM though it equals M."""
    data = _decide_on(monkeypatch, tmp_path, FULL, {"W": "gain", "T": "gain", "P": "gain"})
    assert _words(data) == {"W": "CLEAR GAIN", "T": "NO CLEAR GAIN", "P": "NO CLEAR GAIN", "H": "HARM"}
    assert {a: v["control"] for a, v in data["arms"].items()} == {"W": "M", "T": "W", "P": "W", "H": "W"}
    assert data["arms"]["T"]["vs_m"]["verdict"] == "CLEAR GAIN"
    assert data["arms"]["H"]["vs_m"]["verdict"] == "NO CLEAR GAIN"
    assert "vs_m" not in data["arms"]["W"]
    assert data["w_established"] is True
    assert data["next_main_line"] == "W"
    assert data["unread_arms"] == []
    assert (data["rule"]["snapshot_variance"], data["rule"]["match_tolerance"]) == (50.0, 0.10)
    assert json.loads(json.dumps(data)) == json.loads(json.dumps(data))  # JSON-serialisable


def test_a_slower_arm_is_read_where_it_had_used_the_controls_time(monkeypatch, tmp_path):
    """T is 7.6% slower than M (the gap that left one of VK's arms unread): T is read at B+19 .. B+22 against M's
    last four. Its own last four, which had more time, only make the reported equal-generation reading."""
    data = _decide_on(monkeypatch, tmp_path, SMALL, {"T": "harm", ("T", 22): "gain"}, totals={"T": int(C_TOTAL * 1.076)})
    t = data["arms"]["T"]
    assert (t["verdict"], t["control"]) == ("CLEAR GAIN", "M")
    assert t["generations"] == {"T": _four(22), "M": _four(24)}
    m = t["matched"]
    assert (m["arm_g"], m["control_g"], m["arm_total_ns"], m["control_total_ns"]) == (
        B + 22, B + 24, int(C_TOTAL * 1.076), C_TOTAL)
    assert m["t_ns"] == m["control_ns"] == C_TOTAL
    assert m["gap"] == (m["arm_ns"] - C_TOTAL) / C_TOTAL
    assert abs(m["gap"]) < 0.02
    equal = data["reported"]["equal_generations"]["T"]
    assert (equal["verdict"], equal["control"]) == ("HARM", "M")
    assert equal["generations"] == {"T": _four(24), "M": _four(24)}
    assert "matched" not in equal
    assert (data["next_main_line"], data["clear_gains"], data["unread_arms"]) == ("T", ["T"], [])
    # and the other way round: a gain of T's last four alone is reported and decides nothing
    data = _decide_on(monkeypatch, tmp_path / "b", SMALL, {"T": "gain"}, totals={"T": int(C_TOTAL * 1.076)})
    assert (_words(data)["T"], _equal(data)["T"], data["next_main_line"]) == ("NO CLEAR GAIN", "CLEAR GAIN", "M")


def test_h_over_the_controls_total_is_cut_back_and_read(monkeypatch, tmp_path):
    data = _decide_on(monkeypatch, tmp_path, SMALL, {"H": "harm", ("H", 11): "gain", ("M", 13): "gain"},
                      totals={"H": 13 * 2880})
    h = data["arms"]["H"]
    assert (h["verdict"], h["generations"]) == ("CLEAR GAIN", {"H": _four(11), "M": _four(24)})
    assert data["reported"]["equal_generations"]["H"]["generations"] == {"H": _four(13), "M": _four(13)}
    assert _equal(data)["H"] == "HARM"
    assert data["next_main_line"] == "H"


def test_h_at_the_controls_full_time_is_read_against_its_last_four(monkeypatch, tmp_path):
    """H took the control's whole time: both sides are read at their last four. Against C's nets at H's own
    generation numbers it is only reported: here H loses to the finished C and beats the C of its own count."""
    data = _decide_on(monkeypatch, tmp_path, SMALL, {"M": "gain", ("M", 13): "harm"})
    assert (data["arms"]["H"]["verdict"], data["arms"]["H"]["control"]) == ("HARM", "M")
    assert data["arms"]["H"]["generations"] == {"H": _four(13), "M": _four(24)}
    equal = data["reported"]["equal_generations"]["H"]
    assert (equal["verdict"], equal["control"]) == ("CLEAR GAIN", "M")
    assert equal["generations"] == {"H": _four(13), "M": _four(13)}
    assert data["next_main_line"] == "M"
    assert data["clear_gains"] == []
    # and the other way round: the reported reading never makes H the next main line
    data = _decide_on(monkeypatch, tmp_path, SMALL, {("M", 13): "harm"})
    assert data["arms"]["H"]["verdict"] == "NO CLEAR GAIN"
    assert _equal(data)["H"] == "CLEAR GAIN"
    assert data["next_main_line"] == "M"


def test_a_faster_h_is_read_against_the_controls_earlier_generations(monkeypatch, tmp_path):
    """H's total is the control's time after 18 generations: H's last four are read against C's B+15 .. B+18.
    Here C's last four are far ahead of H (HARM if they were the control), its time-matched nets are behind
    (CLEAR GAIN), and its nets at H's generation numbers are level."""
    data = _decide_on(monkeypatch, tmp_path, SMALL, {"M": "gain", ("M", 18): "harm"}, totals={"H": 18 * PER})
    h = data["arms"]["H"]
    assert (h["verdict"], h["control"]) == ("CLEAR GAIN", "M")
    assert h["matched"] == {"arm_g": B + 13, "control_g": B + 18, "arm_total_ns": 18 * PER, "t_ns": 18 * PER,
                            "arm_ns": 18 * PER, "control_ns": 18 * PER, "control_total_ns": C_TOTAL, "gap": 0.0,
                            "cause": None}
    assert _equal(data) == {"T": "HARM", "H": "NO CLEAR GAIN"}
    assert (data["next_main_line"], data["clear_gains"]) == ("H", ["H"])
    assert json.loads(json.dumps(data))["arms"]["H"]["matched"]["control_g"] == B + 18
    # a missing time-matched cell leaves H unread and nothing else
    lost = "n768_M-391_s256_c2"
    data = _decide_on(monkeypatch, tmp_path / "b", SMALL, {"T": "gain", ("M", 18): "harm"}, totals={"H": 18 * PER},
                      skip=(lost,))
    assert (data["arms"]["H"]["verdict"], data["arms"]["H"]["missing"]) == ("UNREAD", [lost])
    assert data["arms"]["T"]["verdict"] == "CLEAR GAIN"
    assert _equal(data) == {"T": "CLEAR GAIN", "H": "NO CLEAR GAIN"}


def test_a_net_in_two_readings_is_read_on_each_readings_own_chunks(monkeypatch, tmp_path):
    """H matched to C's B+19 .. B+22: C's B+21 and B+22 are in its own last four (blocks 0, 1) and in the matched
    four (blocks 2, 3), on different chunks. A missing matched cell of B+21 leaves H unread and T - C read: T's
    reading does not take that net's cells from the other reading's block."""
    lost = "n768_M-396_s256_c4"  # C's B+21 on a block-2 chunk
    kw: dict[str, Any] = {"totals": {"H": 22 * PER}}
    data = _decide_on(monkeypatch, tmp_path, SMALL, {"T": "gain", "H": "gain"}, skip=(lost,), **kw)
    assert data["arms"]["H"]["matched"]["control_g"] == B + 22
    assert (data["arms"]["H"]["verdict"], data["arms"]["H"]["missing"]) == ("UNREAD", [lost])
    assert data["arms"]["T"]["verdict"] == "CLEAR GAIN"
    data = _decide_on(monkeypatch, tmp_path / "b", SMALL, {"T": "gain", "H": "gain"}, **kw)
    assert _words(data) == {"T": "CLEAR GAIN", "H": "CLEAR GAIN"}
    # the same for the arm's own two fours: a missing cell of T's cut four leaves the equal reading alone
    lost = "n768_T-398_s256_c6"  # T's B+23 on block 3: the last of the four ending at B+23
    data = _decide_on(monkeypatch, tmp_path / "c", SMALL, {"T": "gain"}, totals={"T": 24 * 1378}, skip=(lost,))
    assert (data["arms"]["T"]["missing"], _equal(data)["T"]) == ([lost], "CLEAR GAIN")


def test_every_contrast_is_time_matched_when_w_runs(monkeypatch, tmp_path):
    """M is the slowest line, W next: each arm is read against its own cut of its own control. Every four that no
    reading should use scores as a gain of the control, so a wrong four reads HARM."""
    totals = {"W": 23 * PER, "T": 21 * PER, "P": 19 * PER, "H": 18 * PER}
    start = _start(FULL, totals=totals)
    ends = {k: (m["arm_g"] - B, m["control_g"] - B) for k, m in start["matched"].items()}
    cycles: dict[Any, str] = {(x, k): "gain" for x in ("M", "W") for k in range(4, 25)}
    for (_, control), (_, k) in ends.items():
        cycles[control, k] = "harm"
    data = _decide_on(monkeypatch, tmp_path, FULL, cycles, totals=totals)
    for arm in ("T", "P", "H"):
        for reading, control in ((data["arms"][arm], "W"), (data["arms"][arm]["vs_m"], "M")):
            a, c = ends[arm, control]
            assert (reading["verdict"], reading["control"]) == ("CLEAR GAIN", control)
            assert reading["generations"] == {arm: _four(a), control: _four(c)}
            assert reading["matched"] == start["matched"][arm, control]
    w = data["arms"]["W"]
    assert w["generations"] == {"W": _four(24), "M": _four(23)}
    assert w["verdict"] == "CLEAR GAIN"  # W's last four ("gain") against M's cut four ("harm")
    assert _equal(data) == {"W": "NO CLEAR GAIN", "T": "HARM", "P": "HARM", "H": "HARM"}


def test_an_arm_with_no_generation_near_the_controls_time_is_unread_alone(monkeypatch, tmp_path):
    """One generation of T took as long as twelve: no generation of T ends within 10% of M's total."""
    stalled = [PER] * 18 + [12 * PER] + [PER] * 5
    data = _decide_on(monkeypatch, tmp_path, WITH_W, {"H": "gain", "T": "gain"}, per={"T": stalled})
    t = data["arms"]["T"]
    assert t["verdict"] == "UNREAD"
    assert "amendment" in t["unread"][0]
    assert (t["matched"]["arm_g"], t["matched"]["control_g"], t["matched"]["arm_total_ns"]) == (B + 19, B + 24, 35 * PER)
    assert t["matched"]["gap"] == pytest.approx(0.25)
    assert t["vs_m"]["verdict"] == "UNREAD"
    assert _equal(data)["T"] == "CLEAR GAIN"  # no time rule on the reported reading
    assert data["arms"]["H"]["verdict"] == "CLEAR GAIN"  # another arm is not affected
    assert data["unread_arms"] == ["T"]
    assert data["next_main_line"] == "H"


def test_unknown_time_on_the_control_leaves_its_arms_unread(monkeypatch, tmp_path):
    data = _decide_on(monkeypatch, tmp_path, WITH_W, {"T": "gain"}, unknown=("W",))
    assert _words(data) == {"W": "UNREAD", "T": "UNREAD", "H": "UNREAD"}
    assert "unknown" in data["arms"]["H"]["unread"][0]
    assert data["arms"]["H"]["vs_m"]["verdict"] == "NO CLEAR GAIN"  # M's and H's times are known
    assert data["arms"]["T"]["vs_m"]["verdict"] == "CLEAR GAIN"
    assert _equal(data) == {"W": "NO CLEAR GAIN", "T": "CLEAR GAIN", "H": "NO CLEAR GAIN"}
    assert data["next_main_line"] == "M"


def test_a_missing_cell_leaves_unread_exactly_the_contrasts_that_read_it(monkeypatch, tmp_path):
    lost = "n768_T-398_s256_c4"
    data = _decide_on(monkeypatch, tmp_path, WITH_W, {"T": "gain", "W": "same"}, skip=(lost,))
    assert data["arms"]["T"]["verdict"] == "UNREAD"
    assert data["arms"]["T"]["missing"] == [lost]
    assert _words(data)["H"] == "NO CLEAR GAIN"
    assert data["unread_arms"] == ["T"]
    # a cell of C: every arm read against C, and W's own contrast
    data = _decide_on(monkeypatch, tmp_path / "b", WITH_W, {"T": "gain"}, skip=("e2350_W-396_s100_c0",))
    assert _words(data) == {"W": "UNREAD", "T": "UNREAD", "H": "UNREAD"}
    assert data["arms"]["T"]["vs_m"]["verdict"] == "CLEAR GAIN"
    assert data["next_main_line"] == "M"
    # an equal-generation cell: only the reported reading
    data = _decide_on(monkeypatch, tmp_path / "c", WITH_W, {"T": "gain"}, skip=("n768_W-385_s256_c0",))
    assert _equal(data) == {"W": "NO CLEAR GAIN", "T": "CLEAR GAIN", "H": "UNREAD"}
    assert _words(data) == {"W": "NO CLEAR GAIN", "T": "CLEAR GAIN", "H": "NO CLEAR GAIN"}
    assert data["unread_arms"] == []


def test_a_stopped_line_is_unread_and_so_is_what_is_read_against_it(monkeypatch, tmp_path):
    data = _decide_on(monkeypatch, tmp_path, WITH_W, {"T": "gain"}, stopped={"H": 380})
    assert data["arms"]["H"]["verdict"] == "UNREAD"
    assert "false-resignation" in data["arms"]["H"]["unread"][0]
    assert _equal(data)["H"] == "UNREAD"
    assert data["arms"]["T"]["verdict"] == "CLEAR GAIN"
    data = _decide_on(monkeypatch, tmp_path / "b", WITH_W, {"T": "gain"}, stopped={"W": 380})
    assert _words(data) == {"W": "UNREAD", "T": "UNREAD", "H": "UNREAD"}
    assert data["arms"]["T"]["vs_m"]["verdict"] == "CLEAR GAIN"
    assert data["next_main_line"] == "M"  # not established, and T's reading against C is unread


def test_a_seal_outside_the_plan_and_foreign_rungs_raise(monkeypatch, tmp_path):
    (tmp_path / "cells/stray").mkdir(parents=True)
    (tmp_path / "cells/stray/DONE").write_text("{}")
    with pytest.raises(ValueError, match="DONE outside the plan"):
        _decide_on(monkeypatch, tmp_path, SMALL, {})
    monkeypatch.setattr(np_, "pilot", lambda *a: {"100": {"chosen": "e2200"}, "256": {"chosen": "n768"}})
    with pytest.raises(ValueError, match="rungs not the pilot's"):
        np_.decide(tmp_path, tmp_path, tmp_path, RUNGS, "e" * 64)


def test_check_recounts_the_time_choice_the_decision_records(monkeypatch, tmp_path, capsys):
    """The stored decision carries every contrast's totals, generations and gap, and ``check`` derives them again."""
    _decide_on(monkeypatch, tmp_path, SMALL, {"T": "gain"}, totals={"T": 24 * 1378})
    stored = tmp_path / "decision.json"
    base = ["vn_panel.py", "--run", str(tmp_path), "--bank", str(tmp_path), "--out", str(tmp_path),
            "--end-sha256", "e" * 64, "--rungs", json.dumps(RUNGS), "--decision-out", str(stored)]

    def run(action: str) -> int:
        monkeypatch.setattr("sys.argv", [base[0], action, *base[1:]])
        return np_.main()

    assert run("decide") == 0
    data = json.loads(stored.read_text())
    for arm, g in (("T", B + 23), ("H", B + 13)):
        m = data["arms"][arm]["matched"]
        assert set(m) == {"arm_total_ns", "control_total_ns", "t_ns", "arm_g", "control_g", "arm_ns", "control_ns",
                          "gap", "cause"}
        assert (m["arm_g"], m["control_g"]) == (g, B + 24)
    assert run("check") == 0
    assert "decision recounts" in capsys.readouterr().out
    for key, value in (("arm_g", B + 24), ("gap", 0.0), ("arm_total_ns", C_TOTAL)):
        edited = json.loads(json.dumps(data))
        edited["arms"]["T"]["matched"][key] = value
        stored.write_text(json.dumps(edited))
        with pytest.raises(ValueError, match="does not recount"):
            run("check")


# ── The next main line, case by case ───────────────────────────────────────


def _arm(verdict: str, point: float = 0.0, vs_m: str | None = None) -> dict:
    out: dict = {"verdict": verdict, "256": {"point": point}}
    if vs_m is not None:
        out["vs_m"] = {"verdict": vs_m, "256": {"point": point}}
    return out


G, N, H, U = "CLEAR GAIN", "NO CLEAR GAIN", "HARM", "UNREAD"


@pytest.mark.parametrize(("roster", "arms", "line", "established", "combine"), [
    # no W ran (no VK arm gained): C is M
    (SMALL, {"T": _arm(N), "H": _arm(N)}, "M", None, []),
    (SMALL, {"T": _arm(G, 30), "H": _arm(N)}, "T", None, []),
    (SMALL, {"T": _arm(H), "H": _arm(G, 25)}, "H", None, []),
    (SMALL, {"T": _arm(G, 30), "H": _arm(G, 40)}, "H", None, ["T", "H"]),   # both gain: the larger point
    (SMALL, {"T": _arm(G, 40), "H": _arm(G, 30)}, "T", None, ["T", "H"]),
    (SMALL, {"T": _arm(G, 30), "H": _arm(G, 30)}, "T", None, ["T", "H"]),   # a tie: the order T, H, P
    (SMALL, {"T": _arm(U), "H": _arm(U)}, "M", None, []),
    # W repeated its gain over M: C = W is established
    (FULL, {"W": _arm(G, 30), "T": _arm(N, 0, G), "P": _arm(N, 0, G), "H": _arm(H, 0, N)}, "W", True, []),
    (FULL, {"W": _arm(G, 30), "T": _arm(G, 25, G), "P": _arm(N, 0, G), "H": _arm(N, 0, G)}, "T", True, []),
    (FULL, {"W": _arm(G, 30), "T": _arm(G, 25, G), "P": _arm(G, 35, G), "H": _arm(G, 28, G)}, "P", True,
     ["T", "H", "P"]),
    # W - M did not repeat: a candidate must also read CLEAR GAIN against M, else the line goes back to M
    (FULL, {"W": _arm(N, 5), "T": _arm(N, 0, N), "P": _arm(N, 0, N), "H": _arm(N, 0, N)}, "M", False, []),
    (FULL, {"W": _arm(N, 5), "T": _arm(G, 25, N), "P": _arm(N, 0, N), "H": _arm(N, 0, N)}, "M", False, []),
    (FULL, {"W": _arm(N, 5), "T": _arm(G, 25, G), "P": _arm(N, 0, N), "H": _arm(N, 0, N)}, "T", False, []),
    (FULL, {"W": _arm(N, 5), "T": _arm(G, 25, G), "P": _arm(N, 0, N), "H": _arm(G, 40, N)}, "T", False, []),
    (FULL, {"W": _arm(N, 5), "T": _arm(G, 25, G), "P": _arm(N, 0, N), "H": _arm(G, 40, G)}, "H", False, ["T", "H"]),
    (FULL, {"W": _arm(H, -30), "T": _arm(G, 50, N), "P": _arm(G, 45, U), "H": _arm(G, 40, H)}, "M", False, []),
    (FULL, {"W": _arm(U), "T": _arm(U, 0, G), "P": _arm(U, 0, G), "H": _arm(U, 0, G)}, "M", False, []),
])
def test_next_main_line(roster, arms, line, established, combine):
    assert np_.established(arms, list(roster)) is established
    assert np_.next_main_line(arms, list(roster)) == line
    out = np_.decision(arms, {}, list(roster), {}, {})
    assert (out["next_main_line"], out["w_established"], out["combine"]) == (line, established, combine)
    assert out["clear_gains"] == [x for x in roster if x != "M" and arms[x]["verdict"] == G]
    assert out["unread_arms"] == [x for x in roster if x != "M" and arms[x]["verdict"] == U]


def test_the_next_main_line_from_decide_descends_from_c(monkeypatch, tmp_path):
    """T and H both gain over C = W, which repeated: the larger 256 point wins and both are named to combine."""
    data = _decide_on(monkeypatch, tmp_path, WITH_W, {"M": "harm", "W": "base", "T": "more", "H": "gain"})
    assert _words(data) == {"W": "CLEAR GAIN", "T": "CLEAR GAIN", "H": "CLEAR GAIN"}
    assert data["arms"]["H"]["256"]["point"] > data["arms"]["T"]["256"]["point"]
    assert (data["next_main_line"], data["combine"], data["w_established"]) == ("H", ["T", "H"], True)
    # W fails to repeat and T gains over W but not clearly over M: back to M
    data = _decide_on(monkeypatch, tmp_path / "b", WITH_W, {"M": "gain", "W": "base", "T": "gain", "H": "base"})
    assert _words(data) == {"W": "HARM", "T": "CLEAR GAIN", "H": "NO CLEAR GAIN"}
    assert data["arms"]["T"]["vs_m"]["verdict"] == "NO CLEAR GAIN"
    assert (data["next_main_line"], data["w_established"]) == ("M", False)


# ── Pilot walk over this run's lines ───────────────────────────────────────


def _seal_pilot(monkeypatch, tmp_path: Path, lines: tuple[str, ...], scores: dict[str, dict[str, float]],
                skip: tuple[str, ...] = ()) -> dict:
    """Seal pilot cells of the rungs in ``scores`` (256 simulations; the 100-simulation start rung in band)."""
    start = _start(lines)
    monkeypatch.setattr(np_, "_start", lambda run, rungs, end_sha: start)
    by_rung = {**scores, vp.START_RUNG["100"]: dict.fromkeys(lines, 0.5)}

    def audit(_run, _bank, _out, _start, row, **_commit):
        lo = 100 * row["chunk"]
        return dict.fromkeys(range(lo, lo + 100), by_rung[row["rung"]][row["line"]]), {}

    monkeypatch.setattr(np_, "_audit", audit)
    for s, rungs in (("100", [vp.START_RUNG["100"]]), ("256", list(scores))):
        for rung in rungs:
            for r in np_.pilot_rows(start, s, rung):
                if r["label"] not in skip:
                    (tmp_path / "pilot" / r["label"]).mkdir(parents=True, exist_ok=True)
                    (tmp_path / "pilot" / r["label"] / "DONE").write_text("{}")
    return np_.pilot(tmp_path, tmp_path, tmp_path, "e" * 64)


def test_pilot_chooses_a_rung_when_every_lines_score_is_in_band(monkeypatch, tmp_path):
    first = vp.START_RUNG["256"]
    out = _seal_pilot(monkeypatch, tmp_path, FULL, {first: {"M": 0.4, "W": 0.5, "T": 0.5, "P": 0.6, "H": 0.35}})
    assert out["256"]["chosen"] == first
    assert set(out["256"]["scores"][first]) == set(FULL)
    assert out["100"]["chosen"] == vp.START_RUNG["100"]


def test_pilot_steps_when_one_line_is_out_of_band_and_names_an_interrupted_rung_again(monkeypatch, tmp_path):
    first = vp.START_RUNG["256"]
    high = {"M": 0.5, "W": 0.5, "T": 0.5, "P": 0.5, "H": 0.75}  # only H is above the band
    out = _seal_pilot(monkeypatch, tmp_path, FULL, {first: high})
    stronger = out["256"]["next"]
    assert stronger == np_.next_rung("256", {first: high})["next"] != first
    partly = f"pilot_{stronger}_H-388_s256_c23"
    out = _seal_pilot(monkeypatch, tmp_path, FULL, {first: high, stronger: dict.fromkeys(FULL, 0.5)}, skip=(partly,))
    assert out["256"]["next"] == stronger  # a partly sealed rung is the walk's next rung again
    out = _seal_pilot(monkeypatch, tmp_path, FULL, {first: high, stronger: dict.fromkeys(FULL, 0.5)})
    assert out["256"]["chosen"] == stronger


def test_start_record_checks(tmp_path):
    """_start refuses a run that is not this table's, a wrong end seal, and a stopped control."""
    from scripts.tied_prepare import sha, write

    lines = vn_checks.roster("M", False)
    si: dict[str, Any] = {"base": B, "lines": list(lines), "n": {k: v["n"] for k, v in lines.items()},
          "source": {k: v["source"] for k, v in lines.items()}, "t_weight": vn_checks.T_WEIGHT,
          "horizons": vn_checks.HORIZONS, "deep": vn_checks.DEEP, "syzygy": "/tb/a:/tb/b",
          "parent": {"winner": "M", "pair": False, "base": B,
                     "lines": {k: {"source": v["source"]} for k, v in lines.items()}}}
    write(tmp_path / "start.json", si)
    job: dict[str, Any] = {"name": "H-376_a00_0", "code": 0, "ns": 9, "recovered": None}
    write(tmp_path / "end.json", {"stopped": {"H": 380}, "jobs": [job]})
    end = sha(tmp_path / "end.json")
    out = np_._start(tmp_path, RUNGS, end)
    assert out["stopped"] == {"H": 380}
    assert out["elapsed"]["H"] == {"job_ns": 9, "generations": 1, "lost_ns": 0}
    assert set(out["elapsed"]) == {"M", "T", "H"}
    assert set(out["matched"]) == {TM}  # H stopped
    assert "line T and M unknown" in out["matched"][TM]["cause"]  # no sealed job of theirs in this trace
    with pytest.raises(ValueError, match="end seal"):
        np_._start(tmp_path, RUNGS, "0" * 64)
    with pytest.raises(ValueError, match="rungs"):
        np_._start(tmp_path, {"100": "e2350"}, end)
    (tmp_path / "start.json").unlink()
    write(tmp_path / "start.json", {**si, "n": {**si["n"], "H": 24}})
    with pytest.raises(ValueError, match="tablebases or lines"):
        np_._start(tmp_path, RUNGS, end)
    (tmp_path / "start.json").unlink()
    write(tmp_path / "start.json", si)
    (tmp_path / "end.json").unlink()
    write(tmp_path / "end.json", {"stopped": {"M": 380}, "jobs": []})
    with pytest.raises(ValueError, match="stopped lines"):
        np_._start(tmp_path, RUNGS, sha(tmp_path / "end.json"))


def test_times_prints_every_match_and_fails_before_any_game_when_one_is_unread(monkeypatch, tmp_path, capsys):
    """The action the operator runs on the end seal before the pilot: it reads no cell and no rung."""
    monkeypatch.setattr("sys.argv", ["vn_panel.py", "times", "--run", str(tmp_path), "--bank", str(tmp_path), "--out",
                                     str(tmp_path / "no_panel_yet"), "--end-sha256", "e" * 64])
    monkeypatch.setattr(np_, "pilot", lambda *a: pytest.fail("a pilot cell was read"))
    for kw, code in (({"totals": {"T": 24 * 1378}}, 0), ({"unknown": ("H",)}, 1), ({"unknown": ("M",)}, 1),
                     ({"per": {"T": [PER] * 18 + [12 * PER] + [PER] * 5}}, 1)):
        start = _start(SMALL, **kw)  # pyright: ignore[reportArgumentType]
        seen = []
        monkeypatch.setattr(np_, "_start", lambda run, rungs, end_sha, s=start, seen=seen: seen.append(end_sha) or s)
        assert np_.main() == code
        assert seen == ["e" * 64]
        out = json.loads(capsys.readouterr().out)
        assert out == {"T-M": start["matched"][TM], "H-M": start["matched"][HM]}
        assert code == int(any(m["cause"] is not None for m in out.values()))


def test_the_time_choice_comes_from_the_sealed_trace_alone(tmp_path):
    """The start record the panel works on is rebuilt from the end seal's jobs: whole-job times of the jobs that
    produced each sealed generation, refusals and failed attempts left out."""
    from scripts.tied_prepare import sha, write

    lines = vn_checks.roster("M", False)
    write(tmp_path / "start.json", {
        "base": B, "lines": list(lines), "n": {k: v["n"] for k, v in lines.items()},
        "source": {k: v["source"] for k, v in lines.items()}, "t_weight": vn_checks.T_WEIGHT,
        "horizons": vn_checks.HORIZONS, "deep": vn_checks.DEEP, "syzygy": "/tb/a:/tb/b",
        "parent": {"winner": "M", "pair": False, "base": B, "lines": {k: {"source": v["source"]} for k, v in lines.items()}}})

    def matched(t_ns: int) -> dict:
        ns = {"M": 1000, "T": t_ns, "H": 24000 // lines["H"]["n"]}
        jobs = []
        for line, g in vn_checks.schedule(B, lines):
            name = f"{line}-{g}"
            if g == B + 3:  # a refusal and a failed attempt before the job that counts
                jobs += [{"name": f"{name}_a00_0", "code": 8, "ns": 5000, "recovered": None},
                         {"name": f"{name}_a00_1", "code": 1, "ns": 9000, "recovered": None}]
            jobs.append({"name": f"{name}_a01_0", "code": 0, "ns": ns[line], "recovered": None})
        (tmp_path / "end.json").unlink(missing_ok=True)
        write(tmp_path / "end.json", {"stopped": {}, "jobs": jobs})
        return np_._start(tmp_path, RUNGS, sha(tmp_path / "end.json"))["matched"]

    m = matched(1060)[TM]
    assert (m["arm_g"], m["control_g"], m["arm_total_ns"], m["control_total_ns"], m["arm_ns"]) == (
        B + 23, B + 24, 24 * 1060, 24000, 23 * 1060)
    assert matched(1000)[TM]["arm_g"] == B + 24
    assert matched(900)[TM]["control_g"] == B + 22  # 21,600 against 21,000 or 22,000: the nearer, 22
