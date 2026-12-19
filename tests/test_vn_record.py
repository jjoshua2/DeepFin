"""The record of run VN against the code's table. Bound here: every row of the pre-launch amendment block; the figures
in that section's prose that follow from the constants, the time tolerance and the smoke's job times; the constants in
the index line; and the texts that must change when ``SMOKE_CONFIRMED`` does. Not bound: the smoke's and VK's own
measurements (they are the inputs, written out below) and the prose of the other sections. In the records suite, so a
pull request that edits only the record still runs it. No torch."""

from __future__ import annotations

from pathlib import Path

from scripts import vn_checks, vn_control, vn_panel

RECORDS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = RECORDS / "2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md"
# What the record takes from the pre-launch smoke and from VK's verdict, and the figures below rest on.
JOB_S, COLLECT_S = 354.6, 258.6  # line M in VK: a generation's job, and its collect
H_COLLECT_S, OWN_COLLECT_S = 521.5, 246.1  # the smoke's 32/200 collect, and generation 375's sealed 16/100 one
H_OVER_OWN = round(H_COLLECT_S / OWN_COLLECT_S, 3)
R = 1 + (H_OVER_OWN - 1) * COLLECT_S / JOB_S  # whole-job time of one H generation over one of C's
R_OTHER = 1 + (H_COLLECT_S / COLLECT_S - 1) * COLLECT_S / JOB_S  # the same against line M's mean collect
R_JOB = 1.82  # R as the record rounds it
M2_S, T2_S, H2_S = 332.55, (349.16, 345.16), 595.81  # the second smoke's whole jobs
T_SLOWER = (1.04, 1.08)  # T's job time over C's
MINUTES = {100: 1.2, 256: 2.0}  # one panel cell
ELO_A_GENERATION = 0.58  # the main line's, VM's verdict
# Out of date once the second smoke is recorded: present exactly while SMOKE_CONFIRMED is False.
OPEN_TEXTS = ("**The run cannot start yet.**", "**Still open before launch:**", "**Open:")
OPEN_INDEX_TEXT = "the claim refuses until a second smoke"


def _amendment_block() -> dict[str, str]:
    """The record's "Pre-launch amendment" table: first cell (without backticks) -> second cell."""
    text = RECORD.read_text()
    section = text.split("<!-- PRE-LAUNCH AMENDMENT BLOCK (3 of 3: the record) -->", 1)[1]
    section = section.split("<!-- END OF THE PRE-LAUNCH AMENDMENT BLOCK -->", 1)[0]
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in section.splitlines() if line.startswith("| ")]
    assert rows[0] == ["Quantity", "Value"]
    return {r[0].strip("`"): r[1] for r in rows[1:]}


def _prose(start: str, end: str) -> str:
    """The record from heading ``start`` to heading ``end``, on one line."""
    return " ".join(RECORD.read_text().split(f"\n{start}\n", 1)[1].split(f"\n{end}\n", 1)[0].split())


def _index_line() -> str:
    (line,) = [x for x in (RECORDS / "README.md").read_text().splitlines() if "· VN ·" in x]
    return line


def _panel(roster: dict[str, dict], job_time: dict[str, float]) -> tuple[dict, list[dict]]:
    """(the time matches, the planned cells) of a sealed run of ``roster`` whose generations took ``job_time`` times
    a C generation each, on base 0."""
    ns = {x: {g: round(1_000_000 * job_time.get(x, 1.0)) for g in range(1, v["n"] + 1)} for x, v in roster.items()}
    start = vn_panel.with_matches({"base": 0, "lines": list(roster), "n": {x: v["n"] for x, v in roster.items()},
                                   "stopped": {}, "generation_ns": ns})
    return start["matched"], vn_panel.plan(start, {"100": "e2350", "256": "n768"})


def _averages(arm: str, job_time: float) -> tuple[float, float, float]:
    """``arm`` against C when its generations take ``job_time`` of C's: the arm's elapsed time minus C's at the last of
    the two fours (a share of t*), on average over the four (a share of t*), and that average in C generations."""
    m = _panel(vn_checks.roster("M", False), {arm: job_time})[0][arm, "M"]
    ours = sum(job_time * (m["arm_g"] - j) for j in range(4)) / 4
    theirs = sum(m["control_g"] - j for j in range(4)) / 4
    return m["gap"], (ours - theirs) / (m["t_ns"] / 1_000_000), ours - theirs


def _hours(rows: list[dict]) -> float:
    return sum(MINUTES[r["sims"]] for r in rows) / 60


def _four(g: int) -> str:
    return f"B+{g - 3} … B+{g}"


def test_the_records_amendment_block_is_the_table_and_what_follows_from_it():
    """The record's third copy of the constants, and every other row of its table, computed here from the code: an
    amendment that edits the table and not the record's block (or the reverse) fails."""
    block = _amendment_block()
    assert block["T_WEIGHT"] == str(vn_checks.T_WEIGHT)
    assert block["N_H"] == str(vn_checks.N_H)
    assert block["COVERAGE_FLOOR"] == str(vn_checks.COVERAGE_FLOOR)
    assert block["SMOKE_CONFIRMED"] == str(vn_checks.SMOKE_CONFIRMED)
    n_h = vn_checks.N_H
    assert round(R, 2) == R_JOB
    assert n_h == int(24 / R_JOB) == int(24 / R) == int(24 / R_OTHER)  # the registered rule, floor(24 / r)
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
    at_r, at_other = ([_panel(rosters[0], {"T": t, "H": h}) for t in T_SLOWER] for h in (R_JOB, R_OTHER))
    for matches in (at_r, at_other):
        assert {m["H", "M"]["arm_g"] for m, _ in matches} == {n_h}  # H at its own last four
    assert block["C's generations H is read against at r = 1.82 / 1.74"] == " / ".join(
        _four(x[0][0]["H", "M"]["control_g"]) for x in (at_r, at_other))
    assert block["T's generations read at 4% / 8% more time a generation than C"] == " / ".join(
        _four(m["T", "M"]["arm_g"]) for m, _ in at_r)
    # M slowest, W next, the others apart: every contrast cuts its control at another place
    apart = {"W": 0.96, "T": 0.88, "P": 0.8, "H": 0.72 * 24 / n_h}
    worst = [_panel(roster, apart)[1] for roster in rosters]
    assert [len(x) for x in worst] == [32 * n for n in (6, 10, 13)]
    assert {len(rows) for _, rows in at_other} == {len(worst[0])}  # the other estimate of r already needs the worst case
    sizes = {len(rows) for _, rows in at_r}
    assert len(sizes) == 1
    assert block["Panel cells (M, T, H), to budget (worst case) / at r = 1.82"] == f"{len(worst[0])} / {sizes.pop()}"
    assert block["Panel GPU hours (M, T, H), to budget / at r = 1.82"] == f"{_hours(worst[0]):.1f} / {_hours(at_r[0][1]):.1f}"
    assert block["Panel cells, worst case with W / with W and P"] == f"{len(worst[1])} / {len(worst[2])}"
    assert len(block) == 16  # every row is bound above


def test_the_amendment_sections_prose_states_the_computed_figures():
    text = _prose("## Pre-launch amendment", "## Hypotheses")
    n, tol = vn_checks.N_H, vn_panel.MATCH_TOLERANCE
    tol_text = f"{tol:.0%}"
    hi, lo = 24 / n, 24 / (n + 1)  # the floor is n for lo < r <= hi

    def in_collect(r: float) -> float:
        return 1 + (r - 1) * JOB_S / COLLECT_S

    rows = _panel(vn_checks.roster("M", False), {"T": 1.06, "H": 1.5 * 24 / n})[1]
    # H's contrast adds cells unless 24 of C's generations are nearest H's total and H's last is nearest C's
    edges = [(24 - 0.5) / n, 24 / (n - 0.5)]
    assert edges[0] > R_OTHER  # the two estimates of r lie on both sides of the lower edge
    assert edges[0] < R < edges[1]
    last, average, generations = _averages("H", R)
    t_average = [_averages("T", 1.04 + k / 1000) for k in range(41)]
    t_most = max(abs(a) for _, a, _ in t_average)
    assert min(a for _, a, _ in t_average) < 0 < max(a for _, a, _ in t_average)  # "in either direction"
    assert max(abs(g) for _, _, g in t_average) * ELO_A_GENERATION < 0.4
    for figure in (
            f"**`T_WEIGHT` = {vn_checks.T_WEIGHT}.**", f"**`N_H` = {n}.**",
            f"r = ({JOB_S} + {H_OVER_OWN - 1:.3f} × {COLLECT_S}) / {JOB_S} = {R:.2f}, 24 / {R:.2f} = {24 / R_JOB:.1f}, floor = {n}.",
            f"The floor gives {n - 1} for r above 24/{n} = {hi:.3f} and {n + 1} for r at or below 24/{n + 1} = {lo:.3f}",
            f"({H_OVER_OWN} measured) that is above {in_collect(hi):.3f} and at or below {in_collect(lo):.3f}",
            f"is a ratio of {H_COLLECT_S / COLLECT_S:.3f}, r = {R_OTHER:.2f}, and the floor is {int(24 / R_OTHER)} as well",
            f"The upper margin is {hi / R - 1:.1%} in r",
            f"{0.5 * R / 24:.1%} of the matched time when that is H, {0.5 * 1.06 / 24:.1%} when it is T and "
            f"{0.5 / 24:.1%} when it is C, against the {tol_text} at which a contrast is unread",
            f"at r = {R:.3f} the last ones differ by {abs(last):.1%} of t* and the averages by {abs(average):.1%}, "
            f"{abs(generations):.1f} of C's generations, about {abs(generations) * ELO_A_GENERATION:.1f} Elo against H at "
            f"the main line's +{ELO_A_GENERATION} a generation",
            f"the averages differ by at most {t_most:.1%}, under 0.4 Elo, in either direction",
            f"plan for {len(rows)} cells, {_hours(rows):.1f} GPU hours",
            f"{n} × {R:.3f} = {n * R:.1f} of C's 24 generations of time",
            f"when r is below {edges[0]:.2f} or above {edges[1]:.2f}, and the two estimates of r, {R_JOB} and {R_OTHER:.2f},",
            f"Hours are at {MINUTES[100]} minutes a cell at 100 simulations and {MINUTES[256]} at 256"):
        assert figure in text, figure
    assert average < last < 0  # H had less time, and less still on average
    assert f"only when it exceeds **{tol_text} of t\\*** (`MATCH_TOLERANCE`)" in _prose(
        "## Deciding yardstick", "## Mechanism readings (reported in the verdict, deciding nothing)")


def test_the_second_smokes_job_times_give_the_figures_the_record_draws_from_them():
    text = _prose("### The second smoke (2026-12-19, at main f77d825ad)", "### What a smoke must show before the claim")
    same, other = H2_S / M2_S, H2_S / JOB_S  # r within the session, and over line M's mean in VK
    assert int(24 / same) == vn_checks.N_H
    matched, rows = _panel(vn_checks.roster("M", False), {"T": T2_S[0] / M2_S, "H": same})
    for figure in (
            f"**`N_H` stays {vn_checks.N_H}.**", f"M {M2_S}, T {T2_S[0]} and {T2_S[1]}, H {H2_S}.",
            f"r is {same:.3f} and the floor {int(24 / same)}; over line M's mean job in VK ({JOB_S} s) it is {other:.2f}, "
            f"which would give {int(24 / other)}",
            f"M's job here took {1 - M2_S / JOB_S:.1%} less than VK's mean, and T's two took {1 - T2_S[0] / JOB_S:.1%} and "
            f"{1 - T2_S[1] / JOB_S:.1%} less",
            f"T's jobs took {T2_S[0] / M2_S - 1:.1%} and {T2_S[1] / M2_S - 1:.1%} longer than M's",
            f"At r = {same:.3f} C is read at {_four(matched['H', 'M']['control_g'])}, so the panel needs the budgeted {len(rows)} cells"):
        assert figure in text, figure


def test_the_index_line_carries_the_constants():
    line = _index_line()
    for figure in (f"the short-term value weight ({vn_checks.T_WEIGHT})", f"H's generation count ({vn_checks.N_H})",
                   f"T's target ({vn_checks.COVERAGE_FLOOR}:"):
        assert figure in line, figure


def test_the_registered_panel_block_reads_the_time_match_before_any_game():
    """``P times`` exits 1 when a contrast is unread on time and ``set -e`` stops the block there. A cell played
    first would show scores to whoever then writes that contrast's amendment."""
    blocks = [x.split("\n```", 1)[0] for x in RECORD.read_text().split("\n```bash\n")[1:]]
    (block,) = [x for x in blocks if "scripts/vn_panel.py" in x]
    steps = [x.strip() for x in block.splitlines()]
    assert steps[0] == "set -euo pipefail"
    times = steps.index('[[ -n "${TIMES_READ:-}" ]] || P times')
    pilot = steps.index('rung=$(next "$s")')
    played = [i for i, x in enumerate(steps) if "; do cell " in x]
    assert len(played) == 2  # the pilot's cells and the panel's
    assert times < pilot < played[0] < played[1]


def test_the_texts_that_say_the_run_cannot_start_stand_exactly_while_the_flag_is_false():
    """The commit that sets SMOKE_CONFIRMED must rewrite them; one that rewrites them must set it."""
    text = RECORD.read_text()
    waiting = vn_checks.SMOKE_CONFIRMED is not True
    for phrase in OPEN_TEXTS:
        assert (phrase in text) is waiting, phrase
    assert (OPEN_INDEX_TEXT in _index_line()) is waiting
    assert "PENDING_" not in text + _index_line()  # a figure still to be filled in
