"""docs/experiments/2026-12-29-rl-long-line-goes-on.md and 2026-12-29-rl-long-line-bridge.md: LV and LW are form A and the bridge of the plan for the time after A-2175, and all that the
plan does not name is LS's, as it runs. One of the two begins, by LS's closing reading. That each registered block is its table is tests/test_run_table_record.py's; the step itself is walked in
tests/test_run_way_back.py."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from scripts import run_block, run_chain, run_checks, run_table

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
PLAN = DOCS / "2026-12-24-rl-long-line-after-2175.md"
RECORDS = {"LV": DOCS / "2026-12-29-rl-long-line-goes-on.md", "LW": DOCS / "2026-12-29-rl-long-line-bridge.md"}
IN_THE_PERMIT = "30165ee5eff3ced6a336107aa34d74d0ec60d3ac103ac0840c0ee10e707b95ec"  # the digest of LS's table in the permit under which it runs
ENDS = 2175


def _table(name: str) -> run_table.Table:
    return run_table.Table(run_table.load(name))


@pytest.mark.parametrize("name", RECORDS)
def test_all_that_the_plan_does_not_name_is_lss(name):
    """Every value but these, one by one, and none is left out: a key that is missing goes back to an old setting without a word."""
    ls, new = (dict(run_table.leaves(run_table.load(x))) for x in ("LS", name))
    assert _table("LS").digest == IN_THE_PERMIT
    other = {".".join(k) for k in {**ls, **new} if k not in ls or k not in new or ls[k] != new[k]}
    assert other == {"name", "record", "parent.kind", "parent.chosen_by", "parent.last_reading", "chain.links", "chain.days", "chain.readings",
                     "panel.start_rungs.100", "panel.start_rungs.256"}
    t = run_table.load(name)
    assert t["block"] == {"generations": 12, "lanes": 1, "players_ahead": True, "older_net": True, "trainer_first": True, "trainer_holds": True, "stays": "at_seal"}
    assert (t["seal_beside_ends"], t["run_change"]) == (True, {"forward_form": "lean16_compiled", "forward_helpers": False})
    assert _table(name).lines["A"].settings["collect_procs"] == 6
    assert run_block.players_stay({"block": t["block"]})


def test_the_chains_are_the_plans():
    """Form A's is LP's, and the bridge's is that of the plan's table, in its column for A-2175."""
    lp, a, bridge = (run_table.load(x) for x in ("LP", "LV", "LW"))
    assert (a["chain"], a["panel"]) == (lp["chain"], lp["panel"])
    assert a["parent"] == {**lp["parent"], "kind": "LS-04"} == {"kind": "LS-04", "line": "A", "chosen_by": "anew", "last_reading": [30.0, None]}
    rows = {x.split("|")[1].strip().replace("`", ""): x.split("|")[3].strip().replace("`", "") for x in PLAN.read_text().splitlines() if x.startswith("| `") and x.count("|") == 4}
    assert bridge["parent"] == {**a["parent"], "last_reading": json.loads(rows["parent.last_reading"].split(" / ")[2])}
    assert f"{bridge['chain']['links']}, {bridge['chain']['days']}" == rows["chain.links, chain.days"]
    assert (rows["chain.readings"], bridge["chain"]) == ("none", {**a["chain"], "links": 4, "days": 4, "readings": []})
    assert bridge["panel"] == a["panel"]


def test_their_names_come_after_all_names_of_the_line_before():
    """The packer takes the last link by name for the newest."""
    names = sorted(p.stem.upper() for p in (run_table.ROOT / "scripts/runs").iterdir() if re.fullmatch(r"l[a-z]\.py", p.name))
    parent = {x: run_table.load(x)["parent"]["kind"][:2] for x in names}
    before = [x for x in names if x not in RECORDS and not (parent[x] in names and parent[x] >= "LV")]  # a later table goes on from one of these two
    assert before == ["LL", "LM", "LO", "LP", "LQ", "LS", "LT", "LU"]
    assert max(before) < "LV" < "LW"


def _ended(reading: float | None) -> tuple[dict, dict]:
    """The line's chain with LS's fourth link sealed, and its closing reading."""
    links = [("LO", i, 855 + 120 * (i - 1)) for i in range(1, 5)] + [("LQ", i, 1335 + 120 * (i - 1)) for i in range(1, 4)] + [("LS", i, 1695 + 120 * (i - 1)) for i in range(1, 5)]
    made = [{"run": f"/o/{name}-{i:02d}-20261231", "end_sha256": "e", "revision": "f" * 40, "claimed": 1, "base": base, "n": 120, "closed": None, "resignations": None} for name, i, base in links]
    chain: dict[str, Any] = {"fork": {"run": "/o/VP-20261222", "base": 495}, "links": made,
                             "readings": [{"reading": i + 1, "generation": g, "goes_on": True} for i, g in enumerate((975, 1455))]}
    return chain, {"run": made[-1]["run"], "generation": ENDS, "point": reading, "closing": True}


@pytest.mark.parametrize(("point", "begins"), [(195.0, "LV"), (30.0, "LV"), (29.9, "LW"), (0.0, "LW"), (-12.0, "LW"), (None, None)])
def test_one_of_them_begins_by_the_closing_reading_and_none_without_a_point(point, begins):
    chain, closing = _ended(point)
    ls = _table("LS")
    assert (run_chain.generation(chain), run_chain.due(chain, ls)) == (ENDS, None)
    assert run_checks.of_parent("LS-04").t.digest == ls.digest
    for name in RECORDS:
        if name == begins:
            new = run_chain.begun_anew(chain, ls, closing, {}, _table(name))
            assert (new["fork"]["base"], new["fork"]["tables"], new["links"], new["readings"]) == (ENDS, ["LO", "LQ", "LS"], [], [])
        else:
            with pytest.raises(ValueError, match=rf"the last reading at generation 2175 says {point}, and {name} begins only {'from 30.0 on' if name == 'LV' else 'below 30.0'}"):
                run_chain.begun_anew(chain, ls, closing, {}, _table(name))


def _after(name: str, links: int, held: tuple[int, ...] = ()) -> tuple[int, int | None]:
    """The line's generation after so many links of the table, and the reading that is due there."""
    chain, closing = _ended(30.0 if name == "LV" else 0.0)
    new = run_chain.begun_anew(chain, _table("LS"), closing, {}, _table(name))
    new["links"] = [{"run": f"/o/{name}-{i:02d}-20261231", "base": ENDS + 120 * (i - 1), "n": 120} for i in range(1, links + 1)]
    new["readings"] = [{"reading": i + 1, "generation": g, "goes_on": True} for i, g in enumerate(held)]
    return run_chain.generation(new), run_chain.due(new, _table(name))


def test_the_readings_are_held_where_the_records_say():
    text = RECORDS["LV"].read_text()
    assert [_after("LV", 8), _after("LV", 9), _after("LV", 22, (3255,)), _after("LV", 23, (3255,))] == [(3135, None), (3255, 0), (4815, None), (4935, 1)]
    rows = [x for x in text.splitlines() if x.startswith("| after link ")]
    assert [re.findall(r"after link (\d+), A-(\d+)", x)[0] for x in rows] == [("9", "3255"), ("23", "4935")]
    plan = [x.replace("*", "").split("|") for x in PLAN.read_text().splitlines() if x.startswith("| after link ")]
    assert [x.replace("*", "").split("|")[3:5] for x in rows] == [x[4:6] for x in plan]  # what the law gives, and the limit
    assert _after("LW", 4) == (2655, None)
    assert "| Links and days | 23 and 14 | **4 and 4,** to A-2655 |" in RECORDS["LW"].read_text()


@pytest.mark.parametrize("name", RECORDS)
def test_which_net_plays_first(name):
    """The first two generations by A-2175, every other one by the net before the last: as in every link of LS."""
    start = {"bases": {"A": ENDS}, "block": run_table.load(name)["block"]}
    assert [run_checks.net_of(start, "A", g) for g in range(2176, 2181)] == [2175, 2175, 2176, 2177, 2178]


def test_the_room_that_the_claims_will_find():
    """Carried on from LS's four claims: the last step of the free space, and the mean step of the need."""
    text = RECORDS["LV"].read_text()
    rows = [[float(y) for y in x.split("|")[2:4]] for x in text.splitlines() if re.match(r"\| A-\d+ \| 1", x)]
    assert len(rows) == 4
    need, free = zip(*rows, strict=True)
    more, less = (need[-1] - need[0]) / 3, free[-2] - free[-1]
    assert f"The need grows by {more:.1f} GiB a link, so A-{ENDS} wants about {need[-1] + more:.1f}" in text
    assert f"the free space fell by {less:.1f} GiB.** If that goes on, about {free[-1] - less:.0f} GiB are free at A-{ENDS}" in text
    left = [free[-1] - need[-1] - k * (less + more) for k in range(24)]
    assert f"so {left[1]:.0f} more than needed. It would be {left[2]:.0f} more at A-2295 and **{-left[3]:.0f} too few at A-2415**" in text
    assert f"about {less + more:.0f} GiB a link have to come from elsewhere,** {-left[23]:.0f} up to the last claim" in text
    assert f"the third and the fourth claim are {-left[3]:.0f} and {-left[4]:.0f} GiB short" in RECORDS["LW"].read_text()


def test_the_plan_the_line_that_runs_and_the_index_name_both():
    plan, index = PLAN.read_text(), (DOCS / "README.md").read_text().splitlines()
    assert "**Form A is [`LV`](2026-12-29-rl-long-line-goes-on.md), the bridge is [`LW`](2026-12-29-rl-long-line-bridge.md).**" in plan
    assert "Both begin at `LS-04`" in plan
    assert "[`LV`](2026-12-29-rl-long-line-goes-on.md) from +30 on, [`LW`](2026-12-29-rl-long-line-bridge.md) below." in (DOCS / "2026-12-28-rl-long-line-job-stays.md").read_text()
    chain = run_table.load("LV")["chain"]
    row, = [x for x in index if f"({RECORDS['LV'].name}) — " in x]
    assert f"to A-{ENDS + 120 * chain['links']} as a chain that begins anew, in {chain['links']} links and at most {chain['days']} days" in row
    assert "with a reading after {:,} and after {:,} generations more, +30 each".format(*(x["generations"] for x in chain["readings"])) in row
    assert len([x for x in index if f"({RECORDS['LW'].name}) — " in x]) == 1
