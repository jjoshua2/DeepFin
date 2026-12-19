"""The record of run VN against the code's table: the pre-launch amendment block (the two provisional constants,
the flag, and every figure of the record that follows from them) is recomputed here. In the records suite, so a
pull request that edits only the record still runs it. No torch."""

from __future__ import annotations

from pathlib import Path

from scripts import vn_checks, vn_control

RECORD = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md"


def _amendment_block() -> dict[str, str]:
    """The record's "Pre-launch amendment" table: first cell (without backticks) -> second cell."""
    text = RECORD.read_text()
    section = text.split("<!-- PRE-LAUNCH AMENDMENT BLOCK (3 of 3: the record) -->", 1)[1]
    section = section.split("<!-- END OF THE PRE-LAUNCH AMENDMENT BLOCK -->", 1)[0]
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in section.splitlines() if line.startswith("| ")]
    assert rows[0] == ["Quantity", "Value"]
    return {r[0].strip("`"): r[1] for r in rows[1:]}


def test_the_records_amendment_block_is_the_table_and_what_follows_from_it():
    """The record's third copy of the two constants, and every figure in the record that depends on them, computed
    here from the table: an amendment that edits the table and not the record's block (or the reverse) fails."""
    block = _amendment_block()
    assert block["T_WEIGHT"] == str(vn_checks.T_WEIGHT)
    assert block["N_H"] == str(vn_checks.N_H)
    assert block["SMOKE_CONFIRMED"] == str(vn_checks.SMOKE_CONFIRMED)
    n_h = vn_checks.N_H
    rosters = [vn_checks.roster(w, p) for w, p in (("M", False), ("A", False), ("A", True))]
    rounds, r = [], 0
    for line, _ in vn_checks.schedule(0, rosters[0]):
        r += line == "M"
        if line == "H":
            rounds.append(r)
    assert block["H's generations follow rounds"] == ", ".join(map(str, rounds))
    assert block["H's generations"] == f"B+1 … B+{n_h}"
    assert block["H's own last four (panel)"] == f"B+{n_h - 3} … B+{n_h}"
    jobs = [vn_control.plan(0, x) for x in rosters]
    assert block["Generation jobs (M, T, H / with W / with W and P)"] == " / ".join(str(len(j) - 1) for j in jobs)
    # a 16/100 generation takes 5.6 to 7 minutes and an H generation 1.9 times that (the record's Budget section)
    hours = [[(m * (len(j) - 1 - n_h) + 1.9 * m * n_h) / 60 for m in (5.6, 7.0)] for j in jobs]
    assert block["GPU hours (same three rosters)"] == " / ".join(f"{lo:.1f}–{hi:.1f}" for lo, hi in hours)
    gib = 2**30
    disk = [vn_control.claim_bytes(j, dict.fromkeys(x, int(5.5 * gib))) / gib for j, x in zip(jobs, rosters, strict=True)]
    assert block["Claim disk at 5.5 GiB a lineage copy, GiB (same three rosters)"] == " / ".join(f"{d:.0f}" for d in disk)
    assert block["H's elapsed time over C's at r = 1.9"] == f"{1.9 * n_h / 24:.3f}"
    assert len(block) == 10  # every row is bound above
