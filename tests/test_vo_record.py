"""The record of run VO against the code's table: every row of its registered-values block, the power table, the claim
disk, the interleave, the panel's size and pilot, the operator's commands, and the texts that stand exactly while the
smoke is waived and line L is off. In the records suite, so a pull request that edits only the record still runs it. No torch."""

from __future__ import annotations

import math
import re
import shlex
from pathlib import Path

from scripts import vm_panel, vn_checks, vn_control, vo_checks, vo_operator, vo_panel

RECORDS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = RECORDS / "2026-12-20-rl-scratch-vo-deeper-collection-second-look.md"
# Measured on the sealed VN run, and what the record's figures rest on.
LINEAGE_GIB = {"M": 5.631, "L": 5.631, "H": 5.490}
VN_TOTAL_S = {"M": (24, 9237.3), "L": (24, 9237.3), "H": (13, 8507.7)}
PACE_S = {"M": (357.4, 384.9), "L": (357.4, 384.9), "H": (603.4, 654.4)}  # after VN's restart, and its whole mean
MINUTES = {100: 2.70 * 60 / 96, 256: 4.43 * 60 / 96}  # one cell of VN's panel
SE = 8.0  # H's at 256 in VN
WAIVED = ("**No pre-launch smoke was run: it is [waived](#the-smoke-is-waived), not passed**", "## The smoke is waived",
          "**No pre-launch smoke was run and none passed.**")
OPEN_L = "**L is pending the owner.**"


def _text() -> str:
    return RECORD.read_text()


def _block() -> dict[str, str]:
    section = _text().split("<!-- REGISTERED VALUES (checked against the code by tests/test_vo_record.py) -->", 1)[1]
    section = section.split("<!-- END OF THE REGISTERED VALUES -->", 1)[0]
    rows = [[c.strip() for c in x.strip("|").split("|")] for x in section.splitlines() if x.startswith("| ")]
    assert rows[0] == ["Quantity", "Value"]
    return {r[0].strip("`"): r[1] for r in rows[1:]}


def _table(with_l: bool) -> dict[str, dict]:
    return {k: v for k, v in vo_checks.TABLE.items() if with_l or k not in vo_checks.OPTIONAL}


BASES = {"M": 399, "L": 399, "H": 388}


def _jobs(with_l: bool) -> list[tuple[str, int]]:
    table = _table(with_l)
    return vo_checks.schedule(table, {k: BASES[k] for k in table})


def _cells(with_l: bool, pace: dict[str, float]) -> int:
    """Panel cells when VN's lines kept their totals and this run's generations take ``pace`` seconds."""
    table = _table(with_l)
    ns = {}
    for x, v in table.items():
        n, total = VN_TOTAL_S[x]
        own = range(BASES[x] + 1, BASES[x] + v["n"] + 1)
        ns[x] = {**{375 + k: round(total * 1e9 / n) for k in range(1, n + 1)}, **{g: round(pace[x] * 1e9) for g in own}}
    start = vo_panel.with_matches({
        "origin": 375, "lines": list(table), "n": {k: v["n"] for k, v in table.items()}, "stopped": {}, "host_losses": [],
        "bases": {k: BASES[k] for k in table}, "generation_ns": ns, "lost_ns": {k: {} for k in table},
        "parent": {"lines": {k: {"history_unrecorded": [], "history_lost_ns": []} for k in table}}})
    assert all(m["cause"] is None for m in start["matched"].values())
    return len(vo_panel.plan(start, vm_panel.START_RUNG))


def _span(lo: float, hi: float, digits: int) -> str:
    a, b = (f"{x:.{digits}f}" for x in (lo, hi))
    return a if a == b else f"{a}–{b}"


def test_the_registered_values_are_the_codes():
    block = _block()

    def line(name: str) -> str:
        v, b = vo_checks.TABLE[name], BASES[name]
        return f"VN's {v['source']}, generations {b + 1}–{b + v['n']} ({v['n']}), learning rate {vo_checks.rate(v)}"

    disk = {}
    for with_l in (False, True):
        table, jobs = _table(with_l), [{"kind": "identity"}, *({"kind": "generation"} for _ in _jobs(with_l))]
        disk[with_l] = vn_control.claim_bytes(jobs, {k: round(LINEAGE_GIB[k] * 2**30) for k in table}) / 2**30
    hours = {w: [sum(v["n"] * PACE_S[k][i] for k, v in _table(w).items()) / 3600 for i in (0, 1)] for w in (False, True)}
    paces = [{"M": m, "L": m * extra, "H": h} for m in PACE_S["M"] for extra in (1.0, 1.05) for h in PACE_S["H"]]
    cells = {w: sorted({_cells(w, pace) for pace in paces}) for w in (False, True)}
    cell_h = sum(MINUTES.values()) / 2 / 60
    assert block == {
        "Lines that run": ", ".join(vo_checks.roster()),
        "M": line("M"), "H": line("H"), f"L ({'on' if vo_checks.L_ON else 'off'})": line("L"),
        "L_ON": str(vo_checks.L_ON), "SMOKE_WAIVED` (no smoke was run)": str(vo_checks.SMOKE_WAIVED),
        "Elapsed time counted from generation": "375",
        "H's generations follow rounds": ", ".join(str(math.ceil(48 * k / 29)) for k in range(1, 30)),
        "Generation jobs (M, H / with L)": f"{len(_jobs(False))} / {len(_jobs(True))}",
        "Claim disk, GiB (M, H / with L)": f"{disk[False]:.1f} / {disk[True]:.1f}",
        "GPU hours of generations (M, H / with L)": " / ".join(_span(hours[w][0], hours[w][1], 1) for w in (False, True)),
        "Panel cells (M, H / with L)": f"{cells[False][0]} / {cells[True][0]}–{cells[True][-1]}",
        "Panel GPU hours (M, H / with L)":
            f"{cells[False][0] * cell_h:.1f} / {cells[True][0] * cell_h:.1f}–{cells[True][-1] * cell_h:.1f}",
        "Pilot chunks": ", ".join(map(str, vo_panel.PILOT_CHUNKS)),
    }
    assert cells[False] == [64]
    rounds, seen = [], 0
    for name, _ in _jobs(False):
        seen += name == "M"
        if name == "H":
            rounds.append(seen)
    assert block["H's generations follow rounds"] == ", ".join(map(str, rounds))


def test_the_power_table_is_the_rules():
    sd = math.sqrt(SE**2 + 50)
    bound = 1.96 * sd

    def chance(true: float) -> float:
        return 50 * (1 + math.erf((true - bound) / sd / math.sqrt(2)))

    rows = dict(re.findall(r"^\| \+?(\d+) \| ([\d.]+)% \|$", _text(), re.M))
    assert rows == {"0": "2.5", **{str(x): f"{chance(x):.0f}" for x in (10, 15, 20, 30)}}
    assert f"(bound ±{bound:.1f})" in _text()
    assert (f"{chance(0):.1f}", int(chance(39)), int(chance(49))) == ("2.5", 95, 99)
    assert "at least 95% of cases" in _text()
    assert (round(chance(25)), round(chance(31))) == (65, 83)
    assert "about +25 to +31 and the chance 65 to 83%" in " ".join(_text().split())


def test_the_open_texts_stand_exactly_while_the_constants_say_so():
    text, (index,) = _text(), [x for x in (RECORDS / "README.md").read_text().splitlines() if "· VO ·" in x]
    for x in WAIVED:
        assert (x in text) is vo_checks.SMOKE_WAIVED, x
    assert ("No smoke was run: it is waived" in index) is vo_checks.SMOKE_WAIVED
    # nothing of this run may be read as a passed smoke
    assert not hasattr(vo_checks, "SMOKE_CONFIRMED")
    assert "SMOKE_CONFIRMED" not in text + index
    assert (OPEN_L in text) is (not vo_checks.L_ON)
    assert ("off, pending the owner" in index) is (not vo_checks.L_ON)


def _source() -> str:
    """scripts/vo_checks.py with its comments' line breaks taken out."""
    return " ".join(Path(vo_checks.__file__).read_text().replace("\n# ", " ").split())


def test_the_waived_smokes_text_counts_this_runs_own_first_jobs():
    jobs = _jobs(vo_checks.L_ON)
    first = jobs[:jobs.index(("H", 389)) + 1]
    names = [vn_checks.job_label(line, g) for line, g in first]
    word = {3: "three", 5: "five"}[len(first)]
    minutes = math.ceil(sum(PACE_S[line][1] for line, _ in first) / 60 / 5) * 5
    gib = round(sum(LINEAGE_GIB[line] for line in _table(vo_checks.L_ON)))
    text, (index,) = " ".join(_text().split()), [x for x in (RECORDS / "README.md").read_text().splitlines() if "· VO ·" in x]
    assert (f"Its GPU jobs would have been {', '.join(names[:-1])} and {names[-1]} on the real VN boundaries, and those are "
            f"this run's first {word} generation jobs. A fault they can show is found after the same {minutes} minutes of GPU "
            "time either way.") in text
    assert f"a spent permit, about {gib} GiB of lineage copies, and a new run name" in text
    assert f"the first {word} generations are read in its place" in index
    assert f"its GPU jobs are this run's first {word} (" in _source()


def test_line_l_is_off_everywhere_or_on_everywhere_with_the_date_of_its_approval():
    text, (index,) = " ".join(_text().split()), [x for x in (RECORDS / "README.md").read_text().splitlines() if "· VO ·" in x]
    assert ("L is in the table and off" in text) is (not vo_checks.L_ON)
    for where in (text, index, _source()):
        assert not re.search(r"\bDATE\b", where)  # the prepared change for L carries this placeholder
        assert bool(re.search(r"approved (it|L|by the owner) on \d{4}-\d\d-\d\d", where)) is vo_checks.L_ON


def test_vm2_is_withdrawn_so_its_pilot_openings_are_not_registered_twice():
    assert vm_panel.PARENT_PILOT_CHUNKS == vo_panel.PILOT_CHUNKS
    assert "**WITHDRAWN 2026-12-20, never launched" in (
        RECORDS / "2026-12-18-rl-scratch-vm2-main-line-continuation.md").read_text()


def test_the_registered_panel_block_reads_the_time_match_before_any_game():
    block = _text().split("```bash\n", 1)[1].split("\n```", 1)[0]
    vn = (RECORDS / "2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md").read_text()
    other = vn.split("```bash\n", 1)[1].split("\n```", 1)[0].replace("vn_panel", "vo_panel")
    drop = "# Panel: every registered cell"  # its comment differs: there are no equal-generation cells here
    assert [x for x in block.splitlines() if not x.startswith(drop)] == [
        x for x in other.splitlines() if not x.startswith(drop)]
    assert block.index("P times") < block.index("plan pilot \"$s\"") < block.index("plan panel \"$RUNGS\"")


def test_the_records_operator_commands_are_the_scripts():
    """Each command block parses with the script's own parser, its variables standing for themselves."""
    blocks = [x.split("\n```", 1)[0] for x in _text().split("```sh\n")[1:]]
    words = [shlex.split(x.replace("\\\n", " ")) for x in blocks if "vo_operator.py" in x]
    assert [w[:4] for w in words] == [["$CPU_PY", "-IB", "$ROOT/scripts/vo_operator.py", x] for x in ("before-permit", "first")]
    assert words[0][-2:] == [">", "$CHECKED"]
    a = vo_operator.parser().parse_args(words[0][3:-2])
    assert (str(a.run), str(a.parent), a.end_sha256, a.decision_sha256) == ("$NEW_RUN", "$VN", "$VN_END", "$VN_DECISION")
    assert str(vo_operator.parser().parse_args(words[1][3:]).run) == "$RUN"


def test_vns_own_registration_is_untouched():
    assert (vn_checks.N_H, vn_checks.SMOKE_CONFIRMED) == (13, True)
