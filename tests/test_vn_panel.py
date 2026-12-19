"""VN's Stockfish panel: the registered cells (each line's own last four generations, and C's nets at H's generation
numbers for the equal-generation reading), the held-out pilot on the last unused chunks, each contrast against its
own control, the equal-time rule, each UNREAD cause, and the choice of the next main line in every registered
case. No game is played; cell files are synthetic."""

from __future__ import annotations

import json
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


def _start(lines: tuple[str, ...], stopped: dict | None = None, elapsed: dict | None = None, n_h: int = N_H,
           h_total: int | None = None, unknown: tuple[str, ...] = ()) -> dict:
    """A sealed run's start record as the panel reads it. Every generation of M, W, T, P takes 100 x n_h time
    units and, unless ``h_total`` says otherwise, H's generations take 2,400 each: H's total equals the others'
    24-generation total, so the time match is the control's last generation. ``unknown``: lines with a
    generation whose job time is unknown."""
    n = {x: (n_h if x == "H" else 24) for x in lines}
    per: dict[str, dict] = {x: {B + k: 100 * n_h for k in range(1, 25)} for x in lines if x != "H"}
    if "H" in lines:
        total = 2400 * n_h if h_total is None else h_total
        per["H"] = {B + k: total // n_h for k in range(1, n_h + 1)}
        per["H"][B + 1] += total - sum(per["H"].values())
    for x in unknown:
        per[x][B + 2] = None
    made = {x: {"job_ns": None if x in unknown else sum(per[x].values()), "generations": n[x], "lost_ns": 0}
            for x in lines}
    return np_.with_matches({"base": B, "lines": list(lines), "n": n, "stopped": stopped or {}, "rungs": RUNGS,
                             "elapsed": {**made, **(elapsed or {})}, "generation_ns": per})


C_TOTAL = 2400 * N_H  # the 24-generation total of every line but H in _start, and H's default total
PER = 100 * N_H  # one generation of a line other than H


SMALL, WITH_W, FULL = ("M", "T", "H"), ("M", "W", "T", "H"), ("M", "W", "T", "P", "H")


# ── Plan ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("lines", "c"), [(SMALL, "M"), (WITH_W, "W"), (FULL, "W")])
def test_panel_is_every_lines_last_four_and_cs_nets_at_hs_generations(lines, c):
    start = _start(lines)
    rows = np_.plan(start, RUNGS)
    assert np_.control_line(start) == c
    assert len(rows) == 32 * len(lines) + 32
    assert len({r["label"] for r in rows}) == len(rows)
    depth_chunks = {(s, k) for s in (100, 256) for k in range(16)}
    for line in lines:
        mine = [r for r in rows if r["line"] == line]
        last = B + (N_H if line == "H" else 24)
        own = [r for r in mine if r["generation"] > last - 4]
        assert {r["generation"] for r in own} == {last - 3, last - 2, last - 1, last}
        assert {(r["sims"], r["chunk"]) for r in own} == depth_chunks
        extra = [r for r in mine if r["generation"] <= last - 4]
        if line == c:  # the equal-generation cells: C's nets at H's generation numbers, on the same chunks
            assert {r["generation"] for r in extra} == {B + 10, B + 11, B + 12, B + 13}
            assert {(r["sims"], r["chunk"]) for r in extra} == depth_chunks
        else:
            assert extra == []
    for r in rows:  # block j pairs each line's own generation last-3+j (and C's B+N_H-3+j) on VM's block-j chunks
        j = next(i for i, b in enumerate(np_.tm.BLOCKS) if r["chunk"] in b)
        last = B + (N_H if r["line"] == "H" else 24)
        assert r["generation"] in (last - 3 + j, B + N_H - 3 + j)
        assert r["rung"] == RUNGS[str(r["sims"])]
        assert set(r) == {"label", "line", "generation", "sims", "rung", "chunk"}  # VK's cell row, nothing added
    assert rows[0]["label"] == "e2350_M-396_s100_c0"
    first = [(r["line"], r["generation"]) for r in rows[:len(lines) + 1]]
    assert first == [*((x, B + (10 if x == "H" else 21)) for x in lines), (c, B + 10)]


def test_equal_generation_cells_are_listed_once_when_h_runs_all_24():
    rows = np_.plan(_start(SMALL, n_h=24), RUNGS)
    assert len(rows) == 96  # C's nets at H's generations are its own last four
    assert len(np_.plan(_start(SMALL, n_h=20), RUNGS)) == 128  # B+17..B+20 against B+21..B+24: no overlap
    assert len(np_.plan(_start(SMALL, n_h=4), RUNGS)) == 128
    # A partial overlap: C's B+21 and B+22 are read on their own blocks' chunks and, for the equal-generation
    # reading, on the chunks of H's blocks. Other chunks, so other cells: nothing is dropped or shared.
    rows = np_.plan(_start(SMALL, n_h=22), RUNGS)
    assert len(rows) == 128
    blocks = np_.tm.BLOCKS
    assert {r["chunk"] for r in rows if (r["line"], r["generation"]) == ("M", B + 21)} == {*blocks[0], *blocks[2]}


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
            if n_h > 0:
                with pytest.raises(ValueError, match="H's generation count"):
                    np_.plan(_start(SMALL, n_h=n_h), RUNGS)
    assert not vn_checks.valid_n_h(13.0)
    assert not vn_checks.valid_n_h(True)


# ── The time match: H's last four against the control generations of the same elapsed time ──


@pytest.mark.parametrize(("h_total", "g", "gap"), [
    (C_TOTAL, B + 24, 0.0),                           # H took exactly the control's whole time
    (20 * PER, B + 20, 0.0),                          # exactly the control's time after 20 generations
    (20 * PER + PER // 2 - 1, B + 20, None),          # nearer 20 than 21
    (20 * PER + PER // 2 + 1, B + 21, None),          # nearer 21
    (20 * PER + PER // 2, B + 21, None),              # a tie goes to the later generation
    (4 * PER, B + 4, 0.0),                            # the lower end: the first generation with four behind it
    (PER, B + 4, None),                               # far below: still the first matchable generation
    (4 * PER + PER // 2, B + 5, None),                # a tie at the lower end
    (C_TOTAL + PER // 2, B + 24, None),               # above the total but within 5%: the last generation
    (int(C_TOTAL * 1.05), B + 24, None),              # exactly 5% over: still matched
])
def test_time_match_names_the_control_generation_nearest_hs_total(h_total, g, gap):
    start = _start(SMALL, h_total=h_total)
    m = start["matched"]["M"]
    assert m["g"] == g
    assert (m["h_ns"], m["control_total_ns"], m["control_ns"]) == (h_total, C_TOTAL, (g - B) * PER)
    assert m["gap"] == pytest.approx((h_total - (g - B) * PER) / ((g - B) * PER))
    if gap is not None:
        assert m["gap"] == gap
    assert set(start["matched"]) == {"M"}


def test_time_match_is_unread_only_above_five_percent_over_the_whole_total_or_when_unknown():
    over = _start(SMALL, h_total=int(C_TOTAL * 1.05) + 1)["matched"]["M"]
    assert over["g"] is None
    assert "exceeds M's whole total by more than 5%" in over["cause"]
    assert "amendment" in over["cause"]
    assert over["gap_to_total"] == pytest.approx(0.05, abs=1e-4)
    for line in ("M", "H"):
        unknown = _start(SMALL, unknown=(line,))["matched"]["M"]
        assert unknown["g"] is None
        assert "unknown" in unknown["cause"]
    # H far below the control's total is matched, not unread: there is always an earlier generation
    assert _start(SMALL, h_total=10)["matched"]["M"]["g"] == B + 4


def test_time_match_is_against_c_and_also_against_m_when_w_runs():
    start = _start(WITH_W, h_total=18 * PER)
    assert {k: v["g"] for k, v in start["matched"].items()} == {"W": B + 18, "M": B + 18}
    assert list(start["matched"]) == ["W", "M"]
    start["generation_ns"]["W"] = {g: 2 * ns for g, ns in start["generation_ns"]["W"].items()}  # a slower C
    again = np_.with_matches(start)["matched"]
    assert (again["W"]["g"], again["M"]["g"]) == (B + 9, B + 18)
    assert np_.with_matches(_start(WITH_W, stopped={"H": 380}))["matched"] == {}
    assert set(_start(WITH_W, stopped={"W": 380})["matched"]) == {"M"}


def test_time_matched_cells_are_planned_once_each():
    base = len(np_.plan(_start(SMALL), RUNGS))
    assert base == 128  # g* = B+24: the matched cells are C's own last four
    assert len(np_.plan(_start(SMALL, h_total=13 * PER), RUNGS)) == 128  # g* = B+13: the equal-generation cells
    rows = np_.plan(_start(SMALL, h_total=18 * PER), RUNGS)  # g* = B+18: 32 further cells of C
    assert len(rows) == 160
    assert len({r["label"] for r in rows}) == 160
    extra = [r for r in rows if r["line"] == "M" and B + 14 < r["generation"] < B + 19]
    assert {r["generation"] for r in extra} == {B + 15, B + 16, B + 17, B + 18}
    for r in extra:  # generation g* - 3 + j on block j's chunks
        assert r["chunk"] in np_.tm.BLOCKS[r["generation"] - (B + 15)]
    # g* = B+22: B+21 and B+22 sit in C's own last four on other blocks' chunks; each cell is still listed once
    rows = np_.plan(_start(SMALL, h_total=22 * PER), RUNGS)
    assert len(rows) == len({r["label"] for r in rows}) == 160
    assert len(np_.plan(_start(WITH_W, h_total=18 * PER), RUNGS)) == 160 + 32 + 32  # matched cells of W and of M
    assert len(np_.plan(_start(SMALL, h_total=2 * C_TOTAL), RUNGS)) == 128  # no match: no matched cells


def test_256_simulations_decide_and_100_is_reported():
    panel = {(100, "T"): _scores(CYCLES["gain"])[100], (256, "T"): _scores(BASE)[256],
             (100, "M"): _scores(BASE)[100], (256, "M"): _scores(BASE)[256]}
    out = np_.contrast("T", "M", panel, RUNGS, 0.0)
    assert (out["verdict"], out["reported_100"]) == ("NO CLEAR GAIN", "CLEAR GAIN")
    panel[256, "T"], panel[100, "T"] = panel[100, "T"], panel[256, "T"]
    out = np_.contrast("T", "M", panel, RUNGS, 0.0)
    assert (out["verdict"], out["reported_100"]) == ("CLEAR GAIN", "NO CLEAR GAIN")


def test_a_stopped_line_has_no_cells_and_a_stopped_h_no_equal_cells():
    start = _start(WITH_W, stopped={"H": 380})
    rows = np_.plan(start, RUNGS)
    assert len(rows) == 96
    assert {r["line"] for r in rows} == {"M", "W", "T"}
    assert all(r["generation"] > B + 20 for r in rows)
    assert {r["line"] for r in np_.pilot_rows(start, "100", "e2350")} == {"M", "W", "T"}
    rows = np_.plan(_start(WITH_W, stopped={"W": 380}), RUNGS)
    assert len(rows) == 96  # C stopped: no equal-generation cells either
    assert {r["line"] for r in rows} == {"M", "T", "H"}


def test_pilot_is_on_the_last_unused_chunks_at_each_lines_last_generation():
    start = _start(FULL)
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
    out = np_.contrast("T", "W", _panel("T", "W", a, c), RUNGS, 0.0)
    assert (out["verdict"], out["control"], out["reported_100"]) == (word, "W", word)
    point = out["256"]["point"]
    assert (point > 0) - (point < 0) == sign
    assert out["256"]["bound"] == kp.bound(out["256"]["se"])
    assert "word" not in out["readout"]


@pytest.mark.parametrize(("gap", "verdict"), [
    (0.0, "CLEAR GAIN"), (0.05, "CLEAR GAIN"), (-0.05, "CLEAR GAIN"), (0.0501, "UNREAD"), (-0.06, "UNREAD"),
    (None, "UNREAD"), (False, "CLEAR GAIN"),
])
def test_the_five_percent_rule(gap, verdict):
    out = np_.contrast("H", "M", _panel("H", "M", "gain"), RUNGS, gap)
    assert out["verdict"] == verdict
    if verdict == "UNREAD":
        assert len(out["unread"]) == 1
        assert out["256"]["readable"] is True  # the numbers are still reported
        assert gap is None or "amendment" in out["unread"][0]
    assert out["time_gap"] == (None if gap is False else gap)


def test_time_gap_is_against_the_named_control():
    elapsed = {"M": {"job_ns": 1000}, "W": {"job_ns": 1100}, "H": {"job_ns": 1045}, "T": {"job_ns": None}}
    assert np_.time_gap(elapsed, "H", "M") == pytest.approx(0.045)
    assert np_.time_gap(elapsed, "H", "W") == pytest.approx(-0.05)
    assert np_.time_gap(elapsed, "T", "M") is None
    assert np_.time_gap(elapsed, "H", "T") is None


def test_a_validity_band_leaves_the_contrast_unread():
    big = {(s, "T"): {i: [1.0, 1.0, 0.5, 1.0][i % 4] for i in range(1600)} for s in np_.tm.DEPTHS}  # mean 0.875
    out = np_.contrast("T", "M", {**_panel("T", "M", "gain"), **big}, RUNGS, 0.0)
    assert out["verdict"] == "UNREAD"
    assert "validity band" in out["unread"][0]


# ── decide: every contrast against its own control ─────────────────────────


def _decide_on(monkeypatch, tmp_path: Path, lines: tuple[str, ...], cycles: dict[str, str], *, stopped=None,
               elapsed=None, skip: tuple[str, ...] = (), equal: str = "base", matched: str = "base",
               h_total: int | None = None, unknown: tuple[str, ...] = ()) -> dict:
    """decide over sealed markers on disk, with the cell audit replaced by synthetic pair scores. ``cycles``: a
    line -> its score cycle over its own last four generations; ``equal``: a control's cycle at H's generation
    numbers; ``matched``: its cycle at any other generation (the time-matched ones, when they are neither)."""
    start = _start(lines, stopped=stopped, elapsed=elapsed, h_total=h_total, unknown=unknown)
    monkeypatch.setattr(np_, "_start", lambda run, rungs, end_sha: start)
    monkeypatch.setattr(np_, "pilot", lambda run, bank, out, end_sha: {s: {"chosen": RUNGS[s]} for s in RUNGS})

    def audit(_run, _bank, _out, _start, row, **_commit):
        g = row["generation"]
        if g > B + (N_H if row["line"] == "H" else 24) - 4:
            cyc = CYCLES[cycles.get(row["line"], "base")]
        else:
            cyc = CYCLES[equal if B + N_H - 4 < g <= B + N_H else matched]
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


def test_decide_reads_each_arm_against_its_own_control(monkeypatch, tmp_path):
    """W against M; T, H and P against W. W gains over M and T equals W: T reads NO CLEAR GAIN (against M it would
    read CLEAR GAIN), and H below W reads HARM though it equals M."""
    data = _decide_on(monkeypatch, tmp_path, FULL, {"W": "gain", "T": "gain", "P": "gain", "H": "base"}, equal="gain")
    assert _words(data) == {"W": "CLEAR GAIN", "T": "NO CLEAR GAIN", "P": "NO CLEAR GAIN", "H": "HARM"}
    assert {a: v["control"] for a, v in data["arms"].items()} == {"W": "M", "T": "W", "P": "W", "H": "W"}
    assert data["arms"]["T"]["vs_m"]["verdict"] == "CLEAR GAIN"
    assert data["arms"]["H"]["vs_m"]["verdict"] == "NO CLEAR GAIN"
    assert "vs_m" not in data["arms"]["W"]
    assert data["w_established"] is True
    assert data["next_main_line"] == "W"
    assert data["unread_arms"] == []
    assert data["rule"]["snapshot_variance"] == 50.0
    assert json.loads(json.dumps(data)) == json.loads(json.dumps(data))  # JSON-serialisable


def test_h_at_the_controls_full_time_is_read_against_its_last_four(monkeypatch, tmp_path):
    """H took the control's whole time: g* is the control's last generation. Against C's nets at H's own
    generation numbers it is only reported: here H loses to the finished C and beats the C of its own count."""
    data = _decide_on(monkeypatch, tmp_path, SMALL, {"M": "gain", "H": "base"}, equal="harm")
    assert data["arms"]["H"]["verdict"] == "HARM"
    assert data["arms"]["H"]["control"] == "M"
    assert data["arms"]["H"]["matched"]["g"] == B + 24
    equal = data["reported"]["H_equal_generations"]
    assert (equal["verdict"], equal["control"], equal["time_gap"]) == ("CLEAR GAIN", "M", None)
    assert data["next_main_line"] == "M"
    assert data["clear_gains"] == []
    # and the other way round: the reported reading never makes H the next main line
    data = _decide_on(monkeypatch, tmp_path, SMALL, {"H": "base"}, equal="harm")
    assert data["arms"]["H"]["verdict"] == "NO CLEAR GAIN"
    assert data["reported"]["H_equal_generations"]["verdict"] == "CLEAR GAIN"
    assert data["next_main_line"] == "M"


def test_h_is_read_against_the_time_matched_generations_not_the_last_four(monkeypatch, tmp_path):
    """H's total is the control's time after 18 generations: H's last four are read against C's B+15 .. B+18.
    Here C's last four are far ahead of H (HARM if they were the control), its time-matched nets are behind
    (CLEAR GAIN), and its nets at H's generation numbers are level."""
    data = _decide_on(monkeypatch, tmp_path, SMALL, {"M": "gain", "H": "base"}, matched="harm", equal="base",
                      h_total=18 * PER)
    h = data["arms"]["H"]
    assert (h["verdict"], h["control"]) == ("CLEAR GAIN", "M")
    assert h["matched"] == {"g": B + 18, "h_ns": 18 * PER, "control_ns": 18 * PER, "control_total_ns": C_TOTAL,
                            "gap": 0.0}
    assert h["time_gap"] is None  # the 5% rule on the last four does not apply to H
    assert data["reported"]["H_equal_generations"]["verdict"] == "NO CLEAR GAIN"
    assert (data["next_main_line"], data["clear_gains"]) == ("H", ["H"])
    assert json.loads(json.dumps(data))["arms"]["H"]["matched"]["g"] == B + 18
    # a missing time-matched cell leaves H unread and nothing else
    lost = "n768_M-391_s256_c2"
    data = _decide_on(monkeypatch, tmp_path / "b", SMALL, {"T": "gain", "H": "base"}, matched="harm",
                      h_total=18 * PER, skip=(lost,))
    assert (data["arms"]["H"]["verdict"], data["arms"]["H"]["missing"]) == ("UNREAD", [lost])
    assert data["arms"]["T"]["verdict"] == "CLEAR GAIN"
    assert data["reported"]["H_equal_generations"]["verdict"] == "NO CLEAR GAIN"


def test_a_net_in_two_readings_is_read_on_each_readings_own_chunks(monkeypatch, tmp_path):
    """g* = B+22: C's B+21 and B+22 are in its own last four (blocks 0, 1) and in the time-matched four (blocks
    2, 3), on different chunks. A missing time-matched cell of B+21 leaves H unread and T - C read: T's reading
    does not take that net's cells from the other reading's block."""
    lost = "n768_M-396_s256_c4"  # C's B+21 on a block-2 chunk
    data = _decide_on(monkeypatch, tmp_path, SMALL, {"T": "gain", "H": "gain"}, h_total=22 * PER, skip=(lost,))
    assert data["arms"]["H"]["matched"]["g"] == B + 22
    assert (data["arms"]["H"]["verdict"], data["arms"]["H"]["missing"]) == ("UNREAD", [lost])
    assert data["arms"]["T"]["verdict"] == "CLEAR GAIN"
    data = _decide_on(monkeypatch, tmp_path / "b", SMALL, {"T": "gain", "H": "gain"}, h_total=22 * PER)
    assert _words(data) == {"T": "CLEAR GAIN", "H": "CLEAR GAIN"}


def test_h_against_m_is_time_matched_too_when_w_runs(monkeypatch, tmp_path):
    data = _decide_on(monkeypatch, tmp_path, WITH_W, {"H": "base", "W": "gain", "M": "gain"}, matched="harm",
                      h_total=18 * PER)
    h = data["arms"]["H"]
    assert (h["verdict"], h["control"], h["matched"]["g"]) == ("CLEAR GAIN", "W", B + 18)
    assert (h["vs_m"]["verdict"], h["vs_m"]["control"], h["vs_m"]["matched"]["g"]) == ("CLEAR GAIN", "M", B + 18)


def test_h_is_unread_on_time_only_when_no_control_generation_matches(monkeypatch, tmp_path):
    over = int(C_TOTAL * 1.08)
    data = _decide_on(monkeypatch, tmp_path, WITH_W, {"H": "gain", "T": "gain"}, h_total=over)
    h = data["arms"]["H"]
    assert h["verdict"] == "UNREAD"
    assert "amendment" in h["unread"][0]
    assert h["matched"]["g"] is None
    assert (h["matched"]["h_ns"], h["matched"]["control_total_ns"]) == (over, C_TOTAL)
    assert h["vs_m"]["verdict"] == "UNREAD"
    assert data["reported"]["H_equal_generations"]["verdict"] == "CLEAR GAIN"  # no time rule on the reported reading
    assert data["arms"]["T"]["verdict"] == "CLEAR GAIN"  # another arm is not affected
    assert data["unread_arms"] == ["H"]
    # 4% over: matched to the last generation, read, and the gap is in the decision
    data = _decide_on(monkeypatch, tmp_path / "b", WITH_W, {"H": "gain"}, h_total=int(C_TOTAL * 1.04))
    assert data["arms"]["H"]["verdict"] == "CLEAR GAIN"
    assert data["arms"]["H"]["matched"]["g"] == B + 24
    assert data["arms"]["H"]["matched"]["gap"] == pytest.approx(0.04)
    # far under (a 7.7% step short, or half the time): matched to an earlier generation, never unread
    data = _decide_on(monkeypatch, tmp_path / "c", WITH_W, {"H": "gain"}, h_total=C_TOTAL // 2)
    assert (data["arms"]["H"]["verdict"], data["arms"]["H"]["matched"]["g"]) == ("CLEAR GAIN", B + 12)


def test_unknown_time_on_the_control_leaves_its_arms_unread(monkeypatch, tmp_path):
    data = _decide_on(monkeypatch, tmp_path, WITH_W, {"T": "gain"}, unknown=("W",))
    assert _words(data) == {"W": "UNREAD", "T": "UNREAD", "H": "UNREAD"}
    assert "unknown" in data["arms"]["H"]["unread"][0]
    assert data["arms"]["H"]["vs_m"]["verdict"] == "NO CLEAR GAIN"  # M's times are known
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
    assert data["reported"]["H_equal_generations"]["verdict"] == "UNREAD"
    assert _words(data) == {"W": "NO CLEAR GAIN", "T": "CLEAR GAIN", "H": "NO CLEAR GAIN"}
    assert data["unread_arms"] == []


def test_a_stopped_line_is_unread_and_so_is_what_is_read_against_it(monkeypatch, tmp_path):
    data = _decide_on(monkeypatch, tmp_path, WITH_W, {"T": "gain"}, stopped={"H": 380})
    assert data["arms"]["H"]["verdict"] == "UNREAD"
    assert "false-resignation" in data["arms"]["H"]["unread"][0]
    assert data["reported"]["H_equal_generations"]["verdict"] == "UNREAD"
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
    job = {"name": "H-376_a00_0", "code": 0, "ns": 9, "recovered": None}
    write(tmp_path / "end.json", {"stopped": {"H": 380}, "jobs": [job]})
    end = sha(tmp_path / "end.json")
    out = np_._start(tmp_path, RUNGS, end)
    assert out["stopped"] == {"H": 380}
    assert out["elapsed"]["H"] == {"job_ns": 9, "generations": 1, "lost_ns": 0}
    assert set(out["elapsed"]) == {"M", "T", "H"}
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
