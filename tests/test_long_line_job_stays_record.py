"""docs/experiments/2026-12-28-rl-long-line-job-stays.md: LS is LQ with one job for each block, and with nothing else; the line may go on in it from LQ's link 3, in LT from its link 4, and
back from either in LU, which is LQ again. That each registered block is its table is tests/test_run_table_record.py's."""

from __future__ import annotations

import re
from pathlib import Path
from statistics import mean

import pytest

from scripts import run_block, run_chain, run_checks, run_table

RECORD = Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-28-rl-long-line-job-stays.md"


@pytest.mark.parametrize(("name", "after", "base", "links"), [("LS", 3, 1695, 4), ("LT", 4, 1815, 3)])
def test_it_is_lq_with_one_job_for_a_block_and_there_is_a_way_back(name, after, base, links):
    lq, new = run_table.load("LQ"), run_table.load(name)
    assert {k for k in {*lq, *new} if lq.get(k) != new.get(k)} == {"name", "record", "parent", "block"}
    assert new["block"] == {**lq["block"], "trainer_holds": True, "stays": "at_seal"}
    assert new["parent"] == {"kind": f"LQ-{after:02d}", "line": "A", "chosen_by": "continues"}
    run_chain.goes_on(run_checks.Checks(lq, after), run_table.Table(new))
    assert 1335 + 120 * after == base
    assert base + 120 * links == 2175
    back = run_table.load("LU")
    assert {k for k in {*lq, *back} if lq.get(k) != back.get(k)} == {"name", "record", "parent"}
    assert back["parent"] == {"kind": "LS-01", "line": "A", "chosen_by": "continues"}
    if name != "LS":  # by an amendment
        back = {**back, "parent": {**back["parent"], "kind": f"{name}-01"}}
    run_chain.goes_on(run_checks.Checks(new, 1), run_table.Table(back))
    assert not run_block.players_stay({"block": back["block"]})
    assert "LU" > name > "LQ"
    text = RECORD.read_text()
    assert f"A-{base:,}".replace(",", "") in text
    assert (f"{links} of 120 in the permit" if name == "LS" else f"with {links} links in its permit") in text


def test_the_reading_of_the_first_blocks_follows_from_its_own_numbers():
    text = RECORD.read_text().partition("## The first blocks: LS stays")[2].partition("## Verdict")[0]

    def numbers(row: str, column: int) -> list[float]:
        return [float(x) for x in re.findall(r"\d+\.?\d*", next(x for x in text.splitlines() if x.startswith(f"| {row}")).split("|")[column])]

    (limit, share, before, *quick), (*seen, above) = numbers("The median from seal to seal", 2), numbers("The median from seal to seal", 3)
    assert before == pytest.approx(mean(quick), abs=0.006)
    assert limit == pytest.approx(share * before, abs=0.006)
    assert above == pytest.approx(seen[0] - limit, abs=0.001)
    assert [x <= limit for x in seen] == [False, True, True, True, True]
    (new, now), means = (numbers(row, 2) for row in ("LS, the five whole blocks", "LQ's link 3, the six")), [numbers(row, 3)[0] for row in ("LS, the five whole blocks", "LQ's link 3, the six")]
    assert (len(new), len(now)) == (5, 6)
    assert means == [pytest.approx(mean(x), abs=0.5) for x in (new, now)]
    faster = f"{means[1] / means[0]:.2f} times as fast"
    assert faster in text
    assert 480 * means[0] / 3600 == pytest.approx(26, abs=0.5)
    index = (RECORD.parent / "README.md").read_text()
    assert faster in next(x for x in index.splitlines() if x.startswith("- ") and f"({RECORD.name}) — " in x)
