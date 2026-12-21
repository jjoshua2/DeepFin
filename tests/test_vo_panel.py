"""VO's Stockfish panel: the time match counted from VN's fork across lines that fork at different generations, the
cells and pilot under each line's own generation numbers, the host losses shown beside the match and kept out of it,
every UNREAD cause, and the next main line. No game is played; cell files are synthetic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import vk_panel, vm_panel, vn_panel, vo_checks
from scripts import vo_panel as op
from scripts.tied_prepare import sha, write
from tests.test_vn_panel import CYCLES

ORIGIN, RUNGS = 375, {"100": "e2350", "256": "n768"}
# read at import, before any test changes them; typed wide, so the checks below hold at either registered value
REGISTERED: tuple[dict[str, dict], str, float, int] = (op.SEARCHES, op.DECIDES, vo_checks.F_FLOOR, vo_checks.F_TOPK)
BASES, N = {"M": 399, "F": 399, "L": 399, "H": 388}, {"M": 48, "F": 48, "L": 48, "H": 29}
S = 10**9
# Seconds a generation: VN's own means in its part, and the pace after its restart in this run's.
VN_PACE, PACE = {"M": 385, "F": 385, "L": 385, "H": 654}, {"M": 357, "F": 380, "L": 357, "H": 603}
HM, FM = ("H", "M"), ("F", "M")


def _run_start(lines: tuple[str, ...] = ("M", "H"), vn_pace: dict | None = None) -> dict:
    """A VO start record as the claim writes it, reduced to what the panel and the table check read."""
    table = {k: json.loads(json.dumps(vo_checks.TABLE[k])) for k in lines}
    pace = vn_pace or VN_PACE
    return {"origin": ORIGIN, "lines": list(lines), "table": table, "n": {k: N[k] for k in lines},
            "bases": {k: BASES[k] for k in lines}, "source": {k: v["source"] for k, v in table.items()},
            "lr": {k: vo_checks.rate(v) for k, v in table.items()}, "syzygy": "/tb/a:/tb/b", "revision": "d" * 40,
            "parent": {"origin": ORIGIN, "lines": {k: {
                "source": table[k]["source"], "base": BASES[k], "history_lost_ns": [], "history_unrecorded": [],
                "history_ns": [[g, pace[k] * S] for g in range(ORIGIN + 1, BASES[k] + 1)]} for k in lines}}}


def _jobs(lines: tuple[str, ...], pace: dict | None = None, upto: dict[str, int] | None = None) -> list[dict]:
    pace = {**PACE, **(pace or {})}
    return [{"name": f"{x}-{g}_a00_0", "code": 0, "ns": pace[x] * S, "recovered": None, "interrupted": None}
            for x in lines for g in range(BASES[x] + 1, (upto or {}).get(x, BASES[x] + N[x]) + 1)]


def _start(lines: tuple[str, ...] = ("M", "H"), pace: dict | None = None, *, stopped: dict | None = None,
           losses: tuple[dict, ...] = (), jobs: list[dict] | None = None, vn_pace: dict | None = None,
           history: dict | None = None) -> dict:
    si = _run_start(lines, vn_pace)
    for line, extra in (history or {}).items():
        si["parent"]["lines"][line].update(extra)
    trace = _jobs(lines, pace) if jobs is None else jobs
    return op.with_matches(dict(si, rungs=RUNGS, stopped=stopped or {}, host_losses=list(losses),
                                elapsed=vo_checks.elapsed(si, trace, list(losses)),
                                generation_ns=vo_checks.job_times(si, trace),
                                lost_ns={x: vo_checks.lost_ns(trace, x) for x in lines}))


@pytest.fixture(autouse=True)
def l_off(monkeypatch):
    """These tests name the roster they need, so they hold whatever the pinned revision registers."""
    monkeypatch.setattr(vo_checks, "ON", ("M", "H"))


@pytest.fixture
def l_on(l_off, monkeypatch):
    del l_off  # after it, not instead of it
    monkeypatch.setattr(vo_checks, "ON", ("M", "L", "H"))


@pytest.fixture
def f_on(l_off, monkeypatch):
    """This run's own roster."""
    del l_off
    monkeypatch.setattr(vo_checks, "ON", ("M", "F"))


@pytest.fixture(autouse=True)
def fixed_at_two(monkeypatch):
    """F's floor is fixed shortly before the claim; these tests hold whatever it is."""
    monkeypatch.setattr(op, "SEARCHES", {"fixed": {"q_spread_floor": 2.0}, "stock": {}})
    monkeypatch.setattr(op, "DECIDES", "fixed")
    monkeypatch.setitem(vo_checks.TABLE, "F", vo_checks.row("M", 48, **vo_checks.search_change(2.0, 64)))


def test_the_deciding_panel_plays_with_fs_own_scale():
    searches, decides, floor, topk = REGISTERED
    width = {"topk": topk} if topk != 16 else {}  # F's topk only if F changes it
    assert searches == {"fixed": {"q_spread_floor": floor, **width}, "stock": {}}
    assert decides == ("stock" if (floor, topk) == (1e-8, 16) else "fixed")  # at M's floor and width they are one search


@pytest.mark.parametrize(("floor", "topk", "fixed", "decides"), [
    (2.0, 16, {"q_spread_floor": 2.0}, "fixed"), (2.0, 8, {"q_spread_floor": 2.0, "topk": 8}, "fixed"),
    (1e-8, 8, {"q_spread_floor": 1e-8, "topk": 8}, "fixed"),  # the width alone tells the two panels apart
    (1e-8, 16, {"q_spread_floor": 1e-8}, "stock")])
def test_the_panel_that_decides_is_fs_own_search_unless_f_searches_as_m(floor, topk, fixed, decides):
    assert op.searches(floor, topk) == {"fixed": fixed, "stock": {}}
    assert op.deciding(floor, topk) == decides


@pytest.mark.usefixtures("f_on")
def test_an_f_that_changes_only_the_width_is_decided_in_the_fixed_panel(monkeypatch, tmp_path):
    """F at M's floor, M's batch and topk 8: the panel at F's width decides and names the next main line; the stock panel
    at M's width is reported and names none."""
    monkeypatch.setattr(op, "SEARCHES", op.searches(1e-8, 8))
    monkeypatch.setattr(op, "DECIDES", op.deciding(1e-8, 8))
    monkeypatch.setitem(vo_checks.TABLE, "F", vo_checks.row("M", 48, **vo_checks.search_change(1e-8, 0, 8)))
    assert vo_checks.TABLE["F"]["collect"] == {"topk": 8}
    start = _start(("M", "F"))
    data = _decide(monkeypatch, tmp_path, {"F": "gain"}, start=start)
    assert (data["arms"]["F"]["verdict"], data["next_main_line"], data["basis"]) == ("CLEAR GAIN", "F", "clear gain")
    assert data["search"] == {"name": "fixed", "overrides": {"q_spread_floor": 1e-8, "topk": 8}}
    assert data["equal_generations"]["F"]["generations"] == {"F": [444, 445, 446, 447], "M": [444, 445, 446, 447]}
    reported = _decide(monkeypatch, tmp_path, {"F": "gain"}, start=start, search="stock")
    assert (reported["next_main_line"], reported["equal_generations"]) == (None, {})


# ── Time, counted from VN's fork ───────────────────────────────────────────


def test_the_totals_run_from_generation_375_and_each_side_keeps_its_own_numbers():
    m = _start()["matched"][HM]
    h, c = 13 * 654 + 29 * 603, 24 * 385 + 48 * 357
    assert (m["arm_total_ns"], m["control_total_ns"], m["t_ns"]) == (h * S, c * S, h * S)
    assert (m["arm_g"], m["control_g"], m["cause"]) == (417, 446, None)  # M's cumulative at 446 is the nearer
    assert (m["arm_ns"], m["control_ns"]) == (h * S, (24 * 385 + 47 * 357) * S)
    assert m["gap"] == (m["arm_ns"] - m["control_ns"]) / m["t_ns"]


def test_vns_part_of_the_time_moves_the_choice():
    """The same run after a VN whose H had been 100 s a generation slower: H is cut back by it. Counting from this
    run's own start would read both alike."""
    slow = _start(vn_pace={**VN_PACE, "H": 754})["matched"][HM]
    assert slow["arm_total_ns"] - _start()["matched"][HM]["arm_total_ns"] == 13 * 100 * S
    assert (slow["arm_g"], slow["control_g"]) == (415, 447)


@pytest.mark.parametrize(("h_pace", "arm_g", "control_g"), [(603, 417, 446), (560, 417, 442), (640, 416, 447), (700, 414, 447)])
def test_the_slower_side_is_cut_back_in_this_runs_generations(h_pace, arm_g, control_g):
    start = _start(pace={"H": h_pace})
    m = start["matched"][HM]
    assert (m["arm_g"], m["control_g"], m["cause"]) == (arm_g, control_g, None)
    # VN's registered rule, written out: the generation whose cumulative time is nearest the smaller total
    for line, g in (("H", arm_g), ("M", control_g)):
        cum, total = {}, 0
        for k in sorted(start["generation_ns"][line]):
            total += start["generation_ns"][line][k]
            cum[k] = total
        assert min(abs(v - m["t_ns"]) for v in cum.values()) == abs(cum[g] - m["t_ns"])


def test_a_match_that_needs_vns_nets_is_unread():
    """H far behind: the time match names a four that reaches back into VN's generations, whose games stay out."""
    start = _start(jobs=_jobs(("M",), {"M": 20}) + _jobs(("H",)))
    m = start["matched"][HM]
    assert m["arm_g"] < 388 + 4
    assert f"H-{m['arm_g']}" in m["cause"]
    assert "amendment" in m["cause"]
    assert op.plan(start, RUNGS) == []


def test_an_unknown_time_leaves_the_contrast_unread():
    jobs = _jobs(("M", "H"))
    jobs[3].update(code=None, ns=None, recovered="launch log mtime only; start unknown")
    start = _start(jobs=jobs)
    assert "line M unknown" in start["matched"][HM]["cause"]
    assert start["elapsed"]["M"]["since_origin"]["job_ns"] is None


VN_LOSS = {"label": "H-383", "line": "H", "generation": 383, "at_least_ns": 506 * S, "at_most_ns": 689 * S}


def test_a_host_loss_is_shown_and_never_moves_the_match():
    """VN's real loss on H, and a larger one in this run. The registered choice is the one without them; what the
    same rule would have named with them charged is printed beside it."""
    plain = _start()["matched"][HM]
    assert plain["if_losses_charged"]["at_most_ns"] == {
        k: plain[k] for k in ("arm_g", "control_g", "gap", "arm_total_ns", "control_total_ns")}
    start = _start(history={"H": {"history_unrecorded": [VN_LOSS]}})
    m = start["matched"][HM]
    assert {k: v for k, v in m.items() if k != "if_losses_charged"} == {
        k: v for k, v in plain.items() if k != "if_losses_charged"}
    low, high = (m["if_losses_charged"][k] for k in ("at_least_ns", "at_most_ns"))
    assert (low["arm_total_ns"], high["arm_total_ns"]) == (plain["arm_total_ns"] + 506 * S, plain["arm_total_ns"] + 689 * S)
    assert low["control_total_ns"] == plain["control_total_ns"]
    assert (low["arm_g"], low["control_g"], high["arm_g"], high["control_g"]) == (417, 447, 416, 447)
    assert start["elapsed"]["H"]["since_origin"]["unrecorded_lost_ns"] == [506 * S, 689 * S]
    own = {**VN_LOSS, "label": "H-400", "generation": 400, "at_least_ns": 3000 * S, "at_most_ns": 3000 * S}
    jobs = [*_jobs(("M", "H")), {"name": "M-401_a00_0", "code": -15, "ns": 50 * S, "recovered": None, "interrupted": "marker"}]
    both = _start(losses=(own,), jobs=jobs, history={"H": {"history_unrecorded": [VN_LOSS], "history_lost_ns": [[380, S]]}})
    m = both["matched"][HM]
    assert (m["arm_g"], m["control_g"]) == (417, 446)
    charged = m["if_losses_charged"]["at_least_ns"]
    assert charged["arm_total_ns"] == plain["arm_total_ns"] + (3000 + 506 + 1) * S
    assert charged["control_total_ns"] == plain["control_total_ns"] + 50 * S
    assert json.loads(json.dumps(m)) == m


def test_a_loss_that_names_no_job_leaves_the_upper_charged_match_open():
    """It must not print the loss-free match as if nothing were in doubt; the registered match does not move."""
    plain = _start()["matched"][HM]
    unknown = {**VN_LOSS, "label": "unknown", "line": None, "generation": None, "at_least_ns": 0}
    identity = {**unknown, "label": "0_2_T"}  # the identity collect is no line's time
    for start, at_most in ((_start(losses=(unknown,)), None), (_start(history={"H": {"history_unrecorded": [unknown]}}), None),
                           (_start(losses=(identity,)), plain["if_losses_charged"]["at_most_ns"])):
        m = start["matched"][HM]
        assert m["if_losses_charged"] == {"at_least_ns": plain["if_losses_charged"]["at_least_ns"], "at_most_ns": at_most}
        assert (m["arm_g"], m["control_g"], m["cause"]) == (plain["arm_g"], plain["control_g"], plain["cause"])


# ── The cells ──────────────────────────────────────────────────────────────


def test_the_plan_holds_each_lines_matched_four_under_its_own_numbers():
    start = _start()
    rows = op.plan(start, RUNGS)
    assert len(rows) == len({r["label"] for r in rows}) == 64
    for line, g in (("H", 417), ("M", 446)):
        for j, block in enumerate(op.tm.BLOCKS):
            assert {(r["sims"], r["chunk"]) for r in rows if (r["line"], r["generation"]) == (line, g - 3 + j)} == {
                (s, c) for s in (100, 256) for c in block}
    assert rows[0]["label"] == "e2350_M-443_s100_c0"
    assert {r["rung"] for r in rows if r["sims"] == 256} == {"n768"}
    assert min(r["generation"] for r in rows if r["line"] == "H") >= 389
    assert min(r["generation"] for r in rows if r["line"] == "M") >= 400


@pytest.mark.usefixtures("l_on")
def test_with_l_the_control_is_read_at_both_matches():
    rows = op.plan(_start(("M", "L", "H")), RUNGS)  # L and M at 447; H at 417 against M at 446
    assert {r["line"] for r in rows} == {"M", "L", "H"}
    assert len(rows) == len({r["label"] for r in rows}) == 128
    same = op.plan(_start(("M", "L", "H"), {"H": 640}), RUNGS)  # both matched to M's last four: listed once
    assert len(same) == 96


def test_the_pilot_is_off_the_panel_at_each_lines_last_generation():
    assert op.PILOT_CHUNKS == (18, 19)
    used = {c for block in op.tm.BLOCKS for c in block} | {*vm_panel.PILOT_CHUNKS, *vk_panel.PILOT_CHUNKS,
                                                          *vn_panel.PILOT_CHUNKS}
    assert used == set(range(24)) - set(op.PILOT_CHUNKS)  # the only pair of the book VM, VK and VN left
    rows = op.pilot_rows(_start(), "256", "n768")
    assert [r["label"] for r in rows] == ["pilot_n768_M-447_s256_c18", "pilot_n768_H-417_s256_c18",
                                          "pilot_n768_M-447_s256_c19", "pilot_n768_H-417_s256_c19"]
    assert op.find(_start(), rows[1]["label"]) == rows[1]
    with pytest.raises(ValueError, match="unplanned cell"):
        op.find(_start(), "e2350_M-447_s100_c0")  # M's last net is in no four of this match


def test_each_cells_producer_is_its_own_lines_first_generation(monkeypatch, tmp_path):
    """VK's cell audit reads the torch stack from the line's first own generation: 400 for M, 389 for H. The search both
    the arguments and the audit hold is the one the output directory names."""
    seen, searches = [], []
    monkeypatch.setattr(vk_panel, "_audit", lambda run, bank, out, start, row, *, commit: searches.append(
        row["gumbel"]) or seen.append((row["line"], start["base"] + 1, commit)) or ({}, {}))
    monkeypatch.setattr(vk_panel, "_inputs", lambda run, bank, start, row: seen.append(
        (row["line"], start["base"] + 1, None)) or (Path("/m.pt"), "d" * 64, Path("/x"), "t"))
    monkeypatch.setattr(op.tm, "match_argv", lambda *args: list(args))
    start = _start()
    for label, line, first in (("e2350_M-443_s100_c0", "M", 400), ("e2350_H-414_s100_c0", "H", 389)):
        row = op.find(start, label)
        for search, overrides in (("fixed", {"q_spread_floor": 2.0}), ("stock", {})):
            op._audit(tmp_path, tmp_path, tmp_path / search, start, row, commit=True)
            argv: Any = op.argv(tmp_path, tmp_path, tmp_path / search, start, row)
            assert seen[-2:] == [(line, first, True), (line, first, None)]
            assert argv[-2:] == ["/tb/a:/tb/b", f"scratch-vo-{search}"]
            assert searches[-1] == argv[2]["gumbel"] == overrides
        assert "gumbel" not in row
        for act in (op.argv, lambda *a: op._audit(*a, commit=True)):
            with pytest.raises(ValueError, match="must be named one of"):
                act(tmp_path, tmp_path, tmp_path, start, row)
    assert "base" not in start


def test_the_players_search_is_the_stock_one_with_the_panels_floor_and_nothing_else(tmp_path):
    """The arguments and the audit of a cell, on the match script's own parser of the spec: a cell played with the other
    panel's search, or with any further change, is refused."""
    from scripts.arena_standard import SideSearch, apply_search_overrides

    base = SideSearch(shape="training", source="yaml", gumbel={"volatility_q_scale": 0.0}, vloss_weight=1, target_batch=0)
    stock = apply_search_overrides(base, spec=op.tm.GUMBEL)
    ref = tmp_path / op.tm.REF
    ref.parent.mkdir(parents=True)
    ref.write_text(json.dumps({"search_candidate": stock.as_record()}) + "\n")
    start = {"syzygy": "/tb/a:/tb/b", "revision": "d" * 40}

    def refused(played: dict, required: dict) -> str:
        """What the audit of a cell played with the overrides ``played`` says when its panel requires ``required``."""
        row = {"label": "x", "rung": "n768", "chunk": 0, "sims": 256}
        argv = op.tm.match_argv(tmp_path, tmp_path, {**row, "gumbel": played}, Path("/m.pt"), "e" * 64, "/tb/a:/tb/b", "ev")
        spec = argv[argv.index("--gumbel") + 1]
        side = apply_search_overrides(base, spec=spec)
        st = {"label": "x", "git_head": "d" * 40, "torch": "t", "draw_rule": "threefold", "max_plies": 600,
              "adjudication": "is_game_over_for_rule, then rule50_match_result <= 6 men; both sides, every ply",
              "openings": {"file": str(tmp_path / op.tm.BOOK), "sha256": op.tm.BOOK_SHA, "pair_offset": 0, "pairs": 100, "ids": []},
              "ours": {"checkpoint": "/m.pt", "sha256": "e" * 64, "sims": 256, "device": "cuda", "cuda_graphs": True,
                       "syzygy": "/tb/a:/tb/b", "tb_max_pieces": 6, "eval_max_batch": 4096, "seed": op.tm.SEED,
                       "rng": f"default_rng([{op.tm.SEED}, 0])", "temperature": 0.1, "gumbel_add_noise": False,
                       "search": side.as_record(), "gumbel_spec": spec, "mode": "arena matched_sims side",
                       "search_shape": "training", "vloss_weight": side.vloss_weight, "target_batch": side.target_batch,
                       "tree_reuse": side.tree_reuse, "gumbel": side.realized_gumbel()},
              "lc0": {}}
        try:
            op.tm._settings(tmp_path, {**row, "gumbel": required}, start, (Path("/m.pt"), "e" * 64, None, "t"), st, [])
        except (ValueError, KeyError) as exc:
            return str(exc)
        return ""

    fixed, stock_ = op.SEARCHES["fixed"], op.SEARCHES["stock"]
    assert (fixed, stock_) == ({"q_spread_floor": 2.0}, {})
    assert refused(stock_, stock_) == refused(fixed, fixed) == "'binary'"  # past the search, at the (absent) Stockfish record
    for played, required in ((stock_, fixed), (fixed, stock_), ({"q_spread_floor": 1.0}, fixed), ({**fixed, "topk": 8}, fixed)):
        assert refused(played, required) == "search"


# ── The verdict ────────────────────────────────────────────────────────────


def _decide(monkeypatch, tmp_path: Path, cycles: dict[str, Any], *, skip: tuple[str, ...] = (), start: dict | None = None,
            search: str = "fixed") -> dict:
    """decide over sealed markers on disk, with the cell audit replaced by synthetic pair scores per line."""
    start = start or _start()
    monkeypatch.setattr(op, "_start", lambda run, rungs, end_sha: start)
    monkeypatch.setattr(op, "pilot", lambda run, bank, out, end_sha: {s: {"chosen": RUNGS[s]} for s in RUNGS})

    def audit(_run, _bank, _out, _start, row, **_commit):
        cycle = cycles.get(row["line"], "base")  # one for both depths, or one for each
        cyc = CYCLES[cycle[row["sims"]] if isinstance(cycle, dict) else cycle]
        lo = 100 * row["chunk"]
        return {i: cyc[i % len(cyc)] for i in range(lo, lo + 100)}, {}

    monkeypatch.setattr(op, "_audit", audit)
    out = tmp_path / search
    for r in op.plan(start, RUNGS, search):
        if r["label"] not in skip:
            (out / "cells" / r["label"]).mkdir(parents=True, exist_ok=True)
            (out / "cells" / r["label"] / "DONE").write_text("{}")
    return op.decide(tmp_path, tmp_path, out, RUNGS, "e" * 64)


@pytest.mark.parametrize(("cycle", "word", "line"), [
    ("gain", "CLEAR GAIN", "H"), ("same", "NO CLEAR GAIN", "M"), ("harm", "HARM", "M")])
def test_h_is_read_against_m_by_vns_estimator(monkeypatch, tmp_path, cycle, word, line):
    data = _decide(monkeypatch, tmp_path, {"H": cycle})
    h = data["arms"]["H"]
    assert (h["verdict"], h["control"], data["next_main_line"]) == (word, "M", line)
    assert h["generations"] == {"H": [414, 415, 416, 417], "M": [443, 444, 445, 446]}
    assert h["256"]["bound"] == vk_panel.bound(h["256"]["se"])
    assert (h["matched"]["arm_g"], h["matched"]["control_g"]) == (417, 446)
    assert set(h["matched"]["if_losses_charged"]) == {"at_least_ns", "at_most_ns"}
    assert (data["unread_arms"], data["combine"]) == ([], [])
    assert (data["rule"]["origin"], data["rule"]["snapshot_variance"], data["rule"]["match_tolerance"]) == (375, 50.0, 0.10)
    # VN's estimator and bound: the same scores give the same reading
    panel = {(s, x): {i: CYCLES[c][i % len(CYCLES[c])] for i in range(1600)} for s in (100, 256)
             for x, c in (("H", cycle), ("M", "base"))}
    assert h["256"] == vn_panel.contrast("H", "M", panel, RUNGS)["256"]


@pytest.mark.usefixtures("l_on")
@pytest.mark.parametrize(("larger", "smaller"), [("L", "H"), ("H", "L")])
def test_with_l_the_larger_gain_is_next_and_both_are_named(monkeypatch, tmp_path, larger, smaller):
    data = _decide(monkeypatch, tmp_path, {larger: "gain", smaller: "more"}, start=_start(("M", "L", "H")))
    points = {k: v["256"]["point"] for k, v in data["arms"].items()}
    assert points[larger] > points[smaller]
    assert {k: v["verdict"] for k, v in data["arms"].items()} == {"L": "CLEAR GAIN", "H": "CLEAR GAIN"}
    assert (data["next_main_line"], data["combine"]) == (larger, ["L", "H"])
    assert data["arms"]["L"]["generations"]["M"] == [444, 445, 446, 447]


@pytest.mark.usefixtures("f_on")
def test_f_is_read_at_equal_time_and_reported_at_equal_generations():
    """F 6% slower: its matched four end three generations before its last, M's are its last. The deciding panel also
    holds F's last four; the reported one does not."""
    start = _start(("M", "F"))
    m = start["matched"][FM]
    assert (m["arm_g"], m["control_g"], m["cause"]) == (444, 447, None)
    assert op.needed(start, "fixed") == [("M", 447), ("F", 444), ("F", 447)]
    assert op.needed(start, "stock") == [("M", 447), ("F", 444)]
    assert (len(op.plan(start, RUNGS, "fixed")), len(op.plan(start, RUNGS, "stock"))) == (96, 64)
    even = _start(("M", "F"), {"F": 357})  # as fast as M: the two readings are one
    assert len(op.plan(even, RUNGS, "fixed")) == 64
    h = _start()  # H forks elsewhere: M's nets of its numbers are VN's, and there is no such reading
    assert op.equal(h, "H", "fixed") is None


@pytest.mark.usefixtures("f_on")
@pytest.mark.parametrize(("cycle", "word", "at_100", "line", "basis"), [
    ("gain", "CLEAR GAIN", "CLEAR GAIN", "F", "clear gain"),
    ({256: "gain", 100: "harm"}, "CLEAR GAIN", "HARM", "M", "harm at 100 simulations"),
    ({256: "gain", 100: "out"}, "CLEAR GAIN", "UNREAD", "F", "clear gain"),
    ({256: "slight", 100: "base"}, "NO CLEAR GAIN", "NO CLEAR GAIN", "F", "point estimate"),
    ({256: "slight", 100: "harm"}, "NO CLEAR GAIN", "HARM", "M", "harm at 100 simulations"),
    ({256: "slight", 100: "out"}, "NO CLEAR GAIN", "UNREAD", "F", "point estimate"),
    ("same", "NO CLEAR GAIN", "NO CLEAR GAIN", "M", "no arm ahead"),
    ({256: "same", 100: "harm"}, "NO CLEAR GAIN", "HARM", "M", "no arm ahead"),
    ("harm", "HARM", "HARM", "M", "no arm ahead")])
def test_fs_consequence_is_the_registered_one(monkeypatch, tmp_path, cycle, word, at_100, line, basis):
    monkeypatch.setitem(CYCLES, "slight", _slight())
    monkeypatch.setitem(CYCLES, "out", [1.0])  # outside the validity band
    start = _start(("M", "F"))
    data = _decide(monkeypatch, tmp_path, {"F": cycle}, start=start)
    f = data["arms"]["F"]
    assert (f["verdict"], f["reported_100"], data["next_main_line"], data["basis"]) == (word, at_100, line, basis)
    assert f["generations"] == {"F": [441, 442, 443, 444], "M": [444, 445, 446, 447]}
    e = data["equal_generations"]["F"]
    assert e["generations"] == {"F": [444, 445, 446, 447], "M": [444, 445, 446, 447]}
    assert data["search"] == {"name": "fixed", "overrides": {"q_spread_floor": 2.0}}
    reported = _decide(monkeypatch, tmp_path, {"F": cycle}, start=start, search="stock")
    assert (reported["arms"]["F"]["verdict"], reported["next_main_line"]) == (word, None)  # it names no line
    assert (reported["equal_generations"], reported["search"]["overrides"]) == ({}, {})


@pytest.mark.usefixtures("f_on")
def test_an_unread_f_changes_nothing_and_a_lost_equal_cell_costs_only_that_reading(monkeypatch, tmp_path):
    start = _start(("M", "F"))
    data = _decide(monkeypatch, tmp_path / "a", {"F": "gain"}, start=start, skip=("n768_F-441_s256_c0",))
    assert (data["arms"]["F"]["verdict"], data["next_main_line"], data["unread_arms"]) == ("UNREAD", "M", ["F"])
    data = _decide(monkeypatch, tmp_path / "b", {"F": "gain"}, start=start, skip=("n768_F-447_s256_c6",))
    assert (data["arms"]["F"]["verdict"], data["equal_generations"]["F"]["verdict"]) == ("CLEAR GAIN", "UNREAD")
    assert (data["next_main_line"], data["unread_arms"]) == ("F", [])


def test_the_point_estimate_is_enough_for_f_alone(monkeypatch, tmp_path):
    """H ahead inside the bound: the first registration's rule stands for it, and M stays."""
    monkeypatch.setitem(CYCLES, "slight", _slight())
    data = _decide(monkeypatch, tmp_path, {"H": {256: "slight", 100: "base"}})
    assert data["arms"]["H"]["256"]["point"] > 0
    assert (data["arms"]["H"]["verdict"], data["next_main_line"], data["basis"]) == ("NO CLEAR GAIN", "M", "no arm ahead")


def _slight() -> list[float]:
    """The control's pair scores with one in 32 raised: ahead, and inside the bound."""
    base = list(CYCLES["base"])
    long = base * (32 // len(base) + 1)
    k = long.index(min(long))
    return [*long[:k], long[k] + 0.25, *long[k + 1:]]


def test_only_the_pilots_own_rungs_are_read(monkeypatch, tmp_path):
    _decide(monkeypatch, tmp_path, {})
    with pytest.raises(ValueError, match="rungs not the pilot's"):
        op.decide(tmp_path, tmp_path, tmp_path / "fixed", {**RUNGS, "256": "n1024"}, "e" * 64)


def test_unread_causes(monkeypatch, tmp_path):
    lost = "n768_H-416_s256_c4"
    data = _decide(monkeypatch, tmp_path / "a", {"H": "gain"}, skip=(lost,))
    assert (data["arms"]["H"]["verdict"], data["arms"]["H"]["missing"]) == ("UNREAD", [lost])
    assert (data["unread_arms"], data["next_main_line"]) == (["H"], "M")
    stopped = _start(jobs=_jobs(("M", "H"), upto={"H": 395}), stopped={"H": 395})
    assert stopped["matched"] == {}
    assert op.plan(stopped, RUNGS) == []
    data = _decide(monkeypatch, tmp_path / "b", {}, start=stopped)
    assert "false-resignation" in data["arms"]["H"]["unread"][0]
    late = _start(jobs=_jobs(("M",), {"M": 20}) + _jobs(("H",)))
    data = _decide(monkeypatch, tmp_path / "c", {"H": "gain"}, start=late)
    assert data["arms"]["H"]["verdict"] == "UNREAD"
    assert "amendment" in data["arms"]["H"]["unread"][0]
    assert data["arms"]["H"]["matched"]["arm_g"] < 392
    (tmp_path / "d/fixed/cells/n768_H-388_s256_c0").mkdir(parents=True)  # a cell of VN's net
    (tmp_path / "d/fixed/cells/n768_H-388_s256_c0/DONE").write_text("{}")
    with pytest.raises(ValueError, match="DONE outside the plan"):
        _decide(monkeypatch, tmp_path / "d", {})


# ── From the sealed files ──────────────────────────────────────────────────


def _sealed(tmp: Path, start: dict, end: dict) -> str:
    for name, data in (("start.json", start), ("end.json", end)):
        (tmp / name).unlink(missing_ok=True)
        write(tmp / name, data)
    return sha(tmp / "end.json")


def test_the_start_record_is_rebuilt_from_the_two_seals(tmp_path):
    si = _run_start()
    si["parent"]["lines"]["H"]["history_unrecorded"] = [VN_LOSS]
    end: dict[str, Any] = {"stopped": {}, "jobs": _jobs(("M", "H")), "host_losses": []}
    out = op._start(tmp_path, RUNGS, _sealed(tmp_path, si, end))
    assert out["lines"] == ["M", "H"]
    assert (out["matched"][HM]["arm_g"], out["matched"][HM]["control_g"]) == (417, 446)
    assert out["matched"][HM] == _start(history={"H": {"history_unrecorded": [VN_LOSS]}})["matched"][HM]
    with pytest.raises(ValueError, match="end seal"):
        op._start(tmp_path, RUNGS, "0" * 64)
    with pytest.raises(ValueError, match="rungs"):
        op._start(tmp_path, {"100": "e2350"}, sha(tmp_path / "end.json"))
    for edit in ({"bases": {"M": 399, "H": 399}}, {"n": {"M": 48, "H": 28}}, {"origin": 388}):
        with pytest.raises(ValueError, match="tablebases or lines"):
            op._start(tmp_path, RUNGS, _sealed(tmp_path, {**si, **edit}, end))
    with pytest.raises(ValueError, match="stopped lines"):
        op._start(tmp_path, RUNGS, _sealed(tmp_path, si, {**end, "stopped": {"M": 401}}))
    seal = _sealed(tmp_path, si, end)
    (tmp_path / "stopped.json").write_text("{}")
    with pytest.raises(ValueError, match="stopped run"):
        op._start(tmp_path, RUNGS, seal)


def test_the_commands_are_vns_over_this_module(monkeypatch, tmp_path, capsys):
    """``times`` from the seals, then ``decide`` and ``check`` through the stored file."""
    si = _run_start()
    end = {"stopped": {}, "jobs": _jobs(("M", "H")), "host_losses": [dict(VN_LOSS, generation=400, label="H-400")]}
    seal = _sealed(tmp_path, si, end)
    base = ["--run", str(tmp_path), "--bank", str(tmp_path), "--out", str(tmp_path / "fixed"), "--end-sha256", seal]

    def run(*action: str) -> int:
        monkeypatch.setattr("sys.argv", ["vo_panel.py", action[0], *base, *action[1:]])
        return op.main()

    assert run("times") == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"H-M"}
    assert out["H-M"]["if_losses_charged"]["at_least_ns"]["arm_total_ns"] == out["H-M"]["arm_total_ns"] + 506 * S
    jobs = _jobs(("M",), {"M": 20}) + _jobs(("H",))
    base[-1] = _sealed(tmp_path, si, {**end, "jobs": jobs})
    assert run("times") == 1  # known from the end seal alone, before any game
    capsys.readouterr()
    base[-1] = _sealed(tmp_path, si, end)
    _decide(monkeypatch, tmp_path, {"H": "gain"})  # writes the cells and replaces the audit
    stored = tmp_path / "decision.json"
    tail = ("--rungs", json.dumps(RUNGS), "--decision-out", str(stored))
    assert run("decide", *tail) == 0
    assert json.loads(stored.read_text())["next_main_line"] == "H"
    assert run("check", *tail) == 0
    assert "decision recounts" in capsys.readouterr().out
    data = json.loads(stored.read_text())
    data["arms"]["H"]["matched"]["control_g"] = 447
    stored.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="does not recount"):
        run("check", *tail)
