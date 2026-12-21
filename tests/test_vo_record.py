"""The record of run VO against the code's table: every row of its registered-values block (F's two values among them), the
power and batch-cost tables, the claim disk, the panels' size and pilot, the operator's commands, and the texts that stand
exactly while the smoke is waived and lines L and H are off. In the records suite, so a pull request that edits only the record still runs it. No torch."""

from __future__ import annotations

import math
import re
import shlex
from pathlib import Path

from scripts import vm_panel, vn_checks, vn_control, vo_checks, vo_operator, vo_panel, vo_search

RECORDS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = RECORDS / "2026-12-20-rl-scratch-vo-deeper-collection-second-look.md"
# Measured on the sealed VN run, and what the record's figures rest on.
LINEAGE_GIB, VN_TOTAL_S = 5.631, (24, 9237.3)
PACE_S = (357.4, 384.9)  # M's, after VN's restart, and its whole mean
# F's pace is an estimate: the seconds a generation of F takes above one of M, lowest and highest, by (gumbel_target_batch,
# topk). 64 and 1 at 16 from the model of a whole collect the record describes, 0 a judgement, topk 8 the same as 16.
EXTRA_S = {(64, 16): (79, 152), (64, 8): (79, 152), (1, 16): (229, 294), (0, 16): (0, 15)}
# GPU time alone: the simulated forwards and rows of one lockstep round of 128 boards, priced at 0.95 ms a forward and
# 0.023 ms a row; by gumbel_target_batch, with the calls a ply.
ROUND = {0: (0.069, 15.4, 5198), 256: (0.120, 18.3, 5330), 128: (0.160, 23.4, 5402), 64: (0.218, 30.9, 5381),
         32: (0.275, 38.2, 5468), 16: (0.308, 42.4, 5463), 1: (0.557, 74.2, 5911)}
MINUTES = {100: 2.70 * 60 / 96, 256: 4.43 * 60 / 96}  # one cell of VN's panel
SE = 8.0  # H's at 256 in VN
WAIVED = ("**No pre-launch smoke was run: it is [waived](#the-smoke-is-waived), not passed**", "## The smoke is waived",
          "**No pre-launch smoke was run and none passed.**")


def _text() -> str:
    return RECORD.read_text()


def _block() -> dict[str, str]:
    section = _text().split("<!-- REGISTERED VALUES (checked against the code by tests/test_vo_record.py) -->", 1)[1]
    section = section.split("<!-- END OF THE REGISTERED VALUES -->", 1)[0]
    rows = [[c.strip() for c in x.strip("|").split("|")] for x in section.splitlines() if x.startswith("| ")]
    assert rows[0] == ["Quantity", "Value"]
    return {r[0].strip("`"): r[1] for r in rows[1:]}


def _extra(batch: int) -> float:
    """The estimated extra GPU time of ``batch`` as a share of M's collect."""
    ms = {b: 0.95 * forwards + 0.023 * rows for b, (_, forwards, rows) in ROUND.items()}
    return ms[batch] / ms[0] - 1


def _jobs() -> list[tuple[str, int]]:
    table = vo_checks.roster()
    return vo_checks.schedule(table, dict.fromkeys(table, 399))


def _cells(pace: dict[str, float], search: str) -> int:
    """Cells of the panel played with ``search`` when this run's generations take ``pace`` seconds."""
    table = vo_checks.roster()
    n, total = VN_TOTAL_S
    ns = {x: {**{375 + k: round(total * 1e9 / n) for k in range(1, n + 1)},
              **{g: round(pace[x] * 1e9) for g in range(400, 400 + v["n"])}} for x, v in table.items()}
    start = vo_panel.with_matches({
        "origin": 375, "lines": list(table), "n": {k: v["n"] for k, v in table.items()}, "stopped": {}, "host_losses": [],
        "bases": dict.fromkeys(table, 399), "generation_ns": ns, "lost_ns": {k: {} for k in table},
        "parent": {"lines": {k: {"history_unrecorded": [], "history_lost_ns": []} for k in table}}})
    assert all(m["cause"] is None for m in start["matched"].values())
    return len(vo_panel.plan(start, vm_panel.START_RUNG, search))


def _span(lo: float, hi: float, digits: int) -> str:
    a, b = (f"{x:.{digits}f}" for x in (lo, hi))
    return a if a == b else f"{a}–{b}"


def _figures(batch: int, topk: int) -> tuple[str, dict[str, str]]:
    """The GPU hours of the generations, and each panel's cells and GPU hours, when F collects at ``batch`` and ``topk``."""
    paces = [{"M": m, "F": m + extra} for m, extra in zip(PACE_S, EXTRA_S[batch, topk], strict=True)]
    hours = [sum(v["n"] * pace[k] for k, v in vo_checks.roster().items()) / 3600 for pace in paces]
    cell_h = sum(MINUTES.values()) / 2 / 60
    panels = {}
    for s in vo_panel.SEARCHES:
        lo, hi = sorted(_cells(pace, s) for pace in paces)
        panels[s] = f"{_span(lo, hi, 0)} / {_span(lo * cell_h, hi * cell_h, 1)}"
    return _span(hours[0], hours[1], 1), panels


def test_the_registered_values_are_the_codes():
    def line(name: str) -> str:
        v = vo_checks.TABLE[name]
        return f"VN's {v['source']}, generations 400–{399 + v['n']} ({v['n']}), learning rate {vo_checks.rate(v)}"

    table, jobs = vo_checks.roster(), [{"kind": "identity"}, *({"kind": "generation"} for _ in _jobs())]
    disk = vn_control.claim_bytes(jobs, {k: round(LINEAGE_GIB * 2**30) for k in table}) / 2**30
    hours, panels = _figures(vo_checks.F_BATCH, vo_checks.F_TOPK)  # a KeyError here: no estimate of F's pace
    assert _block() == {
        "Lines that run": ", ".join(table), "M": line("M"), "F": line("F"),
        "F_FLOOR` (F's `q_spread_floor`; M's is 1e-08)": str(vo_checks.F_FLOOR),
        "F_BATCH` (F's `gumbel_target_batch`; M's is 0)": str(vo_checks.F_BATCH),
        "F_TOPK` (F's `topk`; M's is 16)": str(vo_checks.F_TOPK),
        "SMOKE_WAIVED` (no smoke was run)": str(vo_checks.SMOKE_WAIVED),
        "Elapsed time counted from generation": "375",
        "Generation jobs": str(len(_jobs())),
        "Claim disk, GiB": f"{disk:.1f}",
        "GPU hours of generations (F's pace is an estimate)": hours,
        "Deciding panel, cells / GPU hours": panels[vo_panel.DECIDES],
        "Reported panel, cells / GPU hours": "none" if vo_panel.DECIDES == "stock" else panels["stock"],
        "Pilot chunks": ", ".join(map(str, vo_panel.PILOT_CHUNKS)),
    }


def test_the_cost_of_every_candidate_is_the_codes():
    """The table the registered rows are taken from when F's two values are fixed: one row for each pair that may be."""
    text = _text()
    rows = re.findall(r"^\| ([\d.]+), (\d+), (\d+) \| [^|]+ \| \+?(\d+) to \+(\d+) \| ([\d.–]+) \| ([\d.–]+ / [\d.–]+) \|$",
                      text, re.M)
    assert {(int(r[1]), int(r[2])) for r in rows} == set(EXTRA_S)
    for floor, batch, topk, lo, hi, hours, panel in rows:
        figures = _figures(int(batch), int(topk))
        assert (float(floor), int(lo), int(hi)) == (vo_search.FIXED_SCALE, *EXTRA_S[int(batch), int(topk)])
        assert (hours, panel) == (figures[0], figures[1]["fixed"]), batch
        assert figures[1]["stock"] == "64 / 2.4"


def test_the_batch_table_is_the_cost_models():
    rows = re.findall(r"^\| (\d+) \| ([\d.]+) \| ([\d.]+) \| (–|\+\d+%) \|$", _text(), re.M)
    assert {int(r[0]): (float(r[1]), float(r[2])) for r in rows} == {b: v[:2] for b, v in ROUND.items()}
    for batch, _, _, share in rows:
        assert share == ("–" if batch == "0" else f"+{100 * _extra(int(batch)):.0f}%")
    # every batch the table may register is expected above the proof's bound
    assert min(v[0] for b, v in ROUND.items() if b) / ROUND[0][0] > 1.2 * vo_search.CALLS_MORE
    (low, high), (f_low, f_high) = vo_search.CALLS_SAME, vo_search.CALLS_SAME_FIXED
    assert (f"M: within {low} to {high}. F with `F_BATCH` at 0: within {f_low} to {f_high}, because the fixed scale alone raises "
            f"them. F with a smaller batch: above {vo_search.CALLS_MORE},") in " ".join(_text().split())


def test_the_odds_of_fs_rule_are_the_normal_models():
    """CLEAR GAIN, and F taken (its point above 0; the clause on 100 simulations only lowers this)."""
    sd = math.sqrt(SE**2 + 50)
    rows = re.findall(r"^\| ([−+]?)(\d+) \| ([\d.]+)% \| (\d+)% \|$", _text(), re.M)
    assert [s + x for s, x, _, _ in rows] == ["−20", "−10", "0", "+10", "+20", "+30"]
    for sign, x, gain, taken in rows:
        true = int(x) * (-1 if sign == "−" else 1)
        p = [50 * (1 + math.erf(z / math.sqrt(2))) for z in ((true - 1.96 * sd) / sd, true / sd)]
        assert (float(gain), int(taken)) == (round(p[0], 1 if true == 0 else 0), round(p[1])), true
    assert f"standard deviation of\n{sd:.1f} Elo" in _text()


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
    off = "L (half the learning rate) | off, pending the owner | **off: the owner declined it on 2026-12-20** |"
    assert (off in text) is ("L" not in vo_checks.ON)
    assert ("is off, declined by the owner" in index) is ("L" not in vo_checks.ON)
    assert ("H is off and not read" in index) is ("H" not in vo_checks.ON)


def _source() -> str:
    """scripts/vo_checks.py with its comments' line breaks taken out."""
    return " ".join(Path(vo_checks.__file__).read_text().replace("\n# ", " ").split())


def test_the_waived_smokes_text_counts_this_runs_own_first_jobs():
    names, word = [vn_checks.job_label(line, g) for line, g in _jobs()[:2]], "two"  # each line's first generation
    assert names == ["M-400", "F-400"]
    for lo, hi in EXTRA_S.values():  # "about 15 minutes" at every value F may get
        assert all(abs((2 * pace + extra) / 60 - 15) < 3.5 for pace, extra in zip(PACE_S, (lo, hi), strict=True))
    gib = round(LINEAGE_GIB * len(vo_checks.roster()))
    text, (index,) = " ".join(_text().split()), [x for x in (RECORDS / "README.md").read_text().splitlines() if "· VO ·" in x]
    assert (f"Its GPU jobs would have been {' and '.join(names)} on the real VN boundaries, and those are this run's first {word} "
            "generation jobs. A fault they can show costs about 15 minutes of GPU time either way.") in text
    assert "the coordinator has confirmed it for F as well" in text
    assert f"a spent permit, about {gib} GiB of lineage copies, and a new run name" in text
    assert f"the first {word} generations are read in its place" in index
    assert f"its GPU jobs are this run's first {word} (" in _source()


def test_line_l_is_declined_everywhere():
    text = " ".join(_text().split())
    assert "### Line L (off: declined by the owner on 2026-12-20)" in text
    assert "The owner declined L on 2026-12-20" in _source()
    assert "approved" not in _source()
    assert "pending the owner" not in text.replace("| off, pending the owner |", "")


def test_both_panels_of_the_record_are_the_codes():
    text = _text()
    for name in vo_panel.SEARCHES:
        assert f"| `{name}` | the loop's player" in text
        assert f"`/{name}`" in text
    assert vo_panel.ON_POINT == ("F",)


def test_vm2_is_withdrawn_so_its_pilot_openings_are_not_registered_twice():
    assert vm_panel.PARENT_PILOT_CHUNKS == vo_panel.PILOT_CHUNKS
    assert "**WITHDRAWN 2026-12-20, never launched" in (
        RECORDS / "2026-12-18-rl-scratch-vm2-main-line-continuation.md").read_text()


def test_the_registered_panel_block_reads_the_time_match_before_any_game():
    block = _text().split("```bash\n", 1)[1].split("\n```", 1)[0]
    vn = (RECORDS / "2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md").read_text()
    other = vn.split("```bash\n", 1)[1].split("\n```", 1)[0].replace("vn_panel", "vo_panel")
    # the plan takes the panel's name from its output directory
    for a, b in (("v.plan(s, json.loads(sys.argv[4]))", "v.plan(s, json.loads(sys.argv[4]), v.search_of(Path(sys.argv[5])))"),
                 ('"$RUN" "$END" "$@"', '"$RUN" "$END" "$@" "$O"')):
        assert other.count(a) == 1
        other = other.replace(a, b)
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
