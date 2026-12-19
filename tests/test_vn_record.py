"""The record of run VN against the code's table: the pre-launch amendment block (the constants, the flag, and every
figure of the record that follows from them, the panel's size included) is recomputed here. In the records suite, so
a pull request that edits only the record still runs it. No torch."""

from __future__ import annotations

from pathlib import Path

from scripts import vn_checks, vn_control, vn_panel

RECORD = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md"
# What the record takes from the pre-launch smoke and from VK's verdict, and the figures below rest on.
R_JOB = 1.82  # whole-job seconds of one 32/200 generation over one 16/100 one
T_SLOWER = (1.04, 1.08)  # T's job time over C's
MINUTES = {100: 1.2, 256: 2.0}  # one panel cell


def _amendment_block() -> dict[str, str]:
    """The record's "Pre-launch amendment" table: first cell (without backticks) -> second cell."""
    text = RECORD.read_text()
    section = text.split("<!-- PRE-LAUNCH AMENDMENT BLOCK (3 of 3: the record) -->", 1)[1]
    section = section.split("<!-- END OF THE PRE-LAUNCH AMENDMENT BLOCK -->", 1)[0]
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in section.splitlines() if line.startswith("| ")]
    assert rows[0] == ["Quantity", "Value"]
    return {r[0].strip("`"): r[1] for r in rows[1:]}


def _panel(roster: dict[str, dict], job_time: dict[str, float]) -> tuple[dict, list[dict]]:
    """(the time matches, the planned cells) of a sealed run of ``roster`` whose generations took ``job_time`` times
    a C generation each, on base 0."""
    ns = {x: {g: round(1_000_000 * job_time.get(x, 1.0)) for g in range(1, v["n"] + 1)} for x, v in roster.items()}
    start = vn_panel.with_matches({"base": 0, "lines": list(roster), "n": {x: v["n"] for x, v in roster.items()},
                                   "stopped": {}, "generation_ns": ns})
    return start["matched"], vn_panel.plan(start, {"100": "e2350", "256": "n768"})


def _hours(rows: list[dict]) -> float:
    return sum(MINUTES[r["sims"]] for r in rows) / 60


def _four(g: int) -> str:
    return f"B+{g - 3} … B+{g}"


def test_the_records_amendment_block_is_the_table_and_what_follows_from_it():
    """The record's third copy of the constants, and every figure in the record that depends on them, computed here
    from the table: an amendment that edits the table and not the record's block (or the reverse) fails."""
    block = _amendment_block()
    assert block["T_WEIGHT"] == str(vn_checks.T_WEIGHT)
    assert block["N_H"] == str(vn_checks.N_H)
    assert block["COVERAGE_FLOOR"] == str(vn_checks.COVERAGE_FLOOR)
    assert block["SMOKE_CONFIRMED"] == str(vn_checks.SMOKE_CONFIRMED)
    n_h = vn_checks.N_H
    assert n_h == int(24 / R_JOB)  # the registered rule, floor(24 / r)
    rosters = [vn_checks.roster(w, p) for w, p in (("M", False), ("A", False), ("A", True))]
    rounds, r = [], 0
    for line, _ in vn_checks.schedule(0, rosters[0]):
        r += line == "M"
        if line == "H":
            rounds.append(r)
    assert block["H's generations follow rounds"] == ", ".join(map(str, rounds))
    assert block["H's generations"] == f"B+1 … B+{n_h}"
    assert block["H's own last four"] == _four(n_h)
    jobs = [vn_control.plan(0, x) for x in rosters]
    assert block["Generation jobs (M, T, H / with W / with W and P)"] == " / ".join(str(len(j) - 1) for j in jobs)
    # a 16/100 generation takes 5.6 to 7 minutes and an H generation R_JOB times that (the record's Budget section)
    hours = [[(m * (len(j) - 1 - n_h) + R_JOB * m * n_h) / 60 for m in (5.6, 7.0)] for j in jobs]
    assert block["GPU hours (same three rosters)"] == " / ".join(f"{lo:.1f}–{hi:.1f}" for lo, hi in hours)
    gib = 2**30
    disk = [vn_control.claim_bytes(j, dict.fromkeys(x, int(5.5 * gib))) / gib for j, x in zip(jobs, rosters, strict=True)]
    assert block["Claim disk at 5.5 GiB a lineage copy, GiB (same three rosters)"] == " / ".join(f"{d:.0f}" for d in disk)
    assert block["H's elapsed time over C's at r = 1.82"] == f"{R_JOB * n_h / 24:.3f}"
    # the panel, from its own time match and plan over a synthetic sealed trace
    expected = [_panel(rosters[0], {"T": t, "H": R_JOB}) for t in T_SLOWER]
    h = [m["H", "M"] for m, _ in expected]
    assert {x["arm_g"] for x in h} == {n_h}  # H at its own last four, both times
    assert {block["C's generations H is read against at r = 1.82"]} == {_four(x["control_g"]) for x in h}
    assert block["T's generations read at 4% / 8% more time a generation than C"] == " / ".join(
        _four(m["T", "M"]["arm_g"]) for m, _ in expected)
    # M slowest, W next, the others apart: every contrast cuts its control at another place
    apart = {"W": 0.96, "T": 0.88, "P": 0.8, "H": 0.72 * 24 / n_h}
    worst = [_panel(roster, apart)[1] for roster in rosters]
    assert [len(x) for x in worst] == [32 * n for n in (6, 10, 13)]
    sizes = {len(rows) for _, rows in expected}
    assert len(sizes) == 1
    assert block["Panel cells, expected / worst case (M, T, H)"] == f"{sizes.pop()} / {len(worst[0])}"
    assert block["Panel GPU hours, expected / worst case (M, T, H)"] == f"{_hours(expected[0][1]):.1f} / {_hours(worst[0]):.1f}"
    assert block["Panel cells, worst case with W / with W and P"] == f"{len(worst[1])} / {len(worst[2])}"
    assert len(block) == 16  # every row is bound above
