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


def _start(lines: tuple[str, ...], stopped: dict | None = None, elapsed: dict | None = None, n_h: int = N_H) -> dict:
    n = {x: (n_h if x == "H" else 24) for x in lines}
    return {"base": B, "lines": list(lines), "n": n, "stopped": stopped or {}, "rungs": RUNGS,
            "elapsed": elapsed or {x: {"job_ns": 1000, "generations": n[x], "lost_ns": 0} for x in lines}}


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
    for n_h in (21, 22, 23):  # one net of C would sit on two blocks' chunks
        with pytest.raises(ValueError, match="partly overlap"):
            np_.plan(_start(SMALL, n_h=n_h), RUNGS)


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
               elapsed=None, skip: tuple[str, ...] = (), equal: str = "base") -> dict:
    """decide over sealed markers on disk, with the cell audit replaced by synthetic pair scores. ``cycles``: a
    line -> its score cycle over its own last four generations; ``equal``: C's cycle at H's generation numbers."""
    start = _start(lines, stopped=stopped, elapsed=elapsed)
    monkeypatch.setattr(np_, "_start", lambda run, rungs, end_sha: start)
    monkeypatch.setattr(np_, "pilot", lambda run, bank, out, end_sha: {s: {"chosen": RUNGS[s]} for s in RUNGS})

    def audit(_run, _bank, _out, _start, row, **_commit):
        own = row["generation"] > B + (N_H if row["line"] == "H" else 24) - 4
        cyc = CYCLES[cycles.get(row["line"], "base") if own else equal]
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


def test_h_is_decided_at_equal_time_and_reported_at_equal_generations(monkeypatch, tmp_path):
    """H's last four against C's last four decides. Against C's nets at H's own generation numbers it is only
    reported: here H loses to the finished C and beats the C of its own generation count."""
    data = _decide_on(monkeypatch, tmp_path, SMALL, {"M": "gain", "H": "base"}, equal="harm")
    assert data["arms"]["H"]["verdict"] == "HARM"
    assert data["arms"]["H"]["control"] == "M"
    equal = data["reported"]["H_equal_generations"]
    assert (equal["verdict"], equal["control"], equal["time_gap"]) == ("CLEAR GAIN", "M", None)
    assert data["next_main_line"] == "M"
    assert data["clear_gains"] == []
    # and the other way round: the reported reading never makes H the next main line
    data = _decide_on(monkeypatch, tmp_path, SMALL, {"H": "base"}, equal="harm")
    assert data["arms"]["H"]["verdict"] == "NO CLEAR GAIN"
    assert data["reported"]["H_equal_generations"]["verdict"] == "CLEAR GAIN"
    assert data["next_main_line"] == "M"


def test_hs_time_rule_is_against_c_and_does_not_touch_the_equal_generation_reading(monkeypatch, tmp_path):
    elapsed = {x: {"job_ns": 1000, "generations": 24, "lost_ns": 0} for x in WITH_W}
    elapsed["H"] = {"job_ns": 1080, "generations": 13, "lost_ns": 0}
    data = _decide_on(monkeypatch, tmp_path, WITH_W, {"H": "gain", "T": "gain"}, elapsed=elapsed)
    assert data["arms"]["H"]["verdict"] == "UNREAD"
    assert "amendment" in data["arms"]["H"]["unread"][0]
    assert data["arms"]["H"]["time_gap"] == pytest.approx(0.08)
    assert data["reported"]["H_equal_generations"]["verdict"] == "CLEAR GAIN"  # no time rule on the reported reading
    assert data["arms"]["T"]["verdict"] == "CLEAR GAIN"  # another arm is not affected
    assert data["unread_arms"] == ["H"]
    elapsed["W"] = {"job_ns": 1040, "generations": 24, "lost_ns": 0}  # within 5% of C (= W), though not of M
    data = _decide_on(monkeypatch, tmp_path, WITH_W, {"H": "gain"}, elapsed=elapsed)
    assert data["arms"]["H"]["verdict"] == "CLEAR GAIN"
    assert data["arms"]["H"]["vs_m"]["verdict"] == "UNREAD"


def test_unknown_time_on_the_control_leaves_its_arms_unread(monkeypatch, tmp_path):
    elapsed: dict[str, dict] = {x: {"job_ns": 1000, "generations": 24, "lost_ns": 0} for x in WITH_W}
    elapsed["W"] = {"job_ns": None, "generations": 24, "lost_ns": 0}
    data = _decide_on(monkeypatch, tmp_path, WITH_W, {"T": "gain"}, elapsed=elapsed)
    assert _words(data) == {"W": "UNREAD", "T": "UNREAD", "H": "UNREAD"}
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
