"""docs/experiments/2026-12-30-rl-long-line-bridge-at-3255.md: LX is the bridge LW one reading later, with six links. It begins at LV's ninth link, only after LV's registered reading there, and only below its
limit. That its registered block is its table is tests/test_run_table_record.py's; that a registered reading recounts for a bridge, tests/test_run_reading.py's."""

from __future__ import annotations

import importlib.util
import json
import math
import re
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import pytest

from scripts import run_chain, run_checks, run_table

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
PLAN = DOCS / "2026-12-24-rl-long-line-after-2175.md"
RECORD = DOCS / "2026-12-30-rl-long-line-bridge-at-3255.md"
IN_THE_PERMIT = "1f5a83b2d3b3b9aa17e76c6f073b23391a3ee6c6a5d7eb068a49b82d84284c26"  # the digest of LV's table in the permit under which it runs
STARTS, ENDS, LINK = 2175, 3255, 120


@pytest.fixture(scope="module")
def study() -> Any:
    """The plan's own calculation."""
    loader = SourceFileLoader("after_2175_study_for_lx", str(DOCS / "source/2026-12-24-rl-long-line-after-2175/study.py.txt"))
    spec = importlib.util.spec_from_loader("after_2175_study_for_lx", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _table(name: str) -> run_table.Table:
    return run_table.Table(run_table.load(name))


def _other(name: str) -> set[str]:
    """Where LX's table and this one differ, value by value; a key that one of them leaves out counts."""
    old, new = (dict(run_table.leaves(run_table.load(x))) for x in (name, "LX"))
    return {".".join(k) for k in {**old, **new} if k not in old or k not in new or old[k] != new[k]}


def test_it_is_lws_table_at_another_link_and_else_lvs():
    assert _table("LV").digest == IN_THE_PERMIT
    assert _other("LW") == {"name", "record", "parent.kind", "chain.links"}
    assert _other("LV") == {"name", "record", "parent.kind", "parent.last_reading", "chain.links", "chain.days", "chain.readings"}
    t = run_table.load("LX")
    assert t["parent"] == {"kind": "LV-09", "line": "A", "chosen_by": "anew", "last_reading": [None, 30.0]}
    assert (t["chain"]["links"], t["chain"]["days"], t["chain"]["readings"]) == (6, 4, [])


def test_every_table_with_a_later_name_was_made_later():
    """The packer takes the last link by name for the newest."""
    names = [p.stem.upper() for p in (run_table.ROOT / "scripts/runs").iterdir() if re.fullmatch(r"l[a-z]\.py", p.name)]
    day = {x: Path(run_table.load(x)["record"]).name[:10] for x in names}
    assert {"LL", "LM", "LO", "LP", "LQ", "LS", "LT", "LU", "LV", "LW"} <= {x for x in names if x < "LX"}
    assert all(day[x] >= day["LX"] for x in names if x > "LX")


def _ended(links: int = 9) -> dict[str, Any]:
    """LV's chain with so many sealed links."""
    made = [{"run": f"/o/LV-{i:02d}-20270101", "end_sha256": "e", "revision": "f" * 40, "claimed": 1, "base": STARTS + LINK * (i - 1), "n": LINK, "closed": None, "resignations": None}
            for i in range(1, links + 1)]
    return {"fork": {"run": "/o/LS-04-20261229", "base": STARTS, "tables": ["LO", "LQ", "LS"]}, "links": made, "readings": []}


def _reading(chain: dict[str, Any], point: float | None, **other: Any) -> dict[str, Any]:
    d = {"run": chain["links"][-1]["run"], "generation": run_chain.generation(chain), "point": point}
    return {**d, **(other or {"reading": 1, "least": 30.0, "goes_on": None if point is None else point >= 30.0})}


@pytest.mark.parametrize(("point", "begins"), [(29.9, True), (0.0, True), (-12.0, True), (30.0, False), (51.1, False), (None, False)])
def test_it_begins_only_after_a_low_reading_at_a_3255_and_then_lv_does_not_go_on(point, begins):
    chain, lv, lx = _ended(), _table("LV"), _table("LX")
    assert (run_chain.generation(chain), run_chain.due(chain, lv), run_chain.due(_ended(8), lv)) == (ENDS, 0, None)
    parent = run_checks.of_parent(lx.parent_kind)
    assert (parent.t.digest, parent.RUN_PREFIX) == (lv.digest, Path(chain["links"][-1]["run"]).name[:5])
    d = {**_reading(chain, point), "opponents": {}}
    if not begins:
        with pytest.raises(ValueError, match=f"the last reading at generation 3255 says {point}, and LX begins only below 30.0"):
            run_chain.begun_anew(chain, lv, d, {}, lx)
        assert run_chain.with_reading(chain, d, {})["readings"][0]["goes_on"] is d["goes_on"]  # LV's next link may be claimed
        return
    new = run_chain.begun_anew(chain, lv, d, {}, lx)
    assert (new["fork"]["base"], new["fork"]["tables"], new["links"], new["readings"]) == (ENDS, ["LO", "LQ", "LS", "LV"], [], [])
    with pytest.raises(ValueError, match="the reading at generation 3255 ends the line"):
        run_chain.with_reading(chain, d, {})


def test_a_closing_reading_does_not_take_the_registered_ones_place():
    chain = _ended()
    with pytest.raises(ValueError, match="at generation 3255 a reading of LV was due, and the permit names a closing one"):
        run_chain.begun_anew(chain, _table("LV"), _reading(chain, 0.0, closing=True), {}, _table("LX"))


def test_it_ends_at_a_3975_without_a_reading_on_the_way():
    lx, chain = _table("LX"), _ended()
    new = run_chain.begun_anew(chain, _table("LV"), _reading(chain, 0.0), {}, lx)
    assert lx.chain is not None
    for k in range(1, lx.chain.links + 1):
        new["links"].append({"run": f"/o/LX-{k:02d}-20270102", "base": ENDS + LINK * (k - 1), "n": LINK})
        assert run_chain.due(new, lx) is None
    assert run_chain.generation(new) == 3975
    text = RECORD.read_text()
    assert "| Links and days | 4 and 4, to A-2655 | **6** and 4, **to A-3975** |" in text
    assert "compares the last four nets with 3,252–3,255. After six links these are 3,972–3,975." in text
    assert "at the latest at A-3975." in text
    assert "ready before A-3975." in text
    assert "| The line's permit | table, pin, folder, 6 links, 4 days |" in text


def test_the_lines_permit_may_name_fewer_links_than_the_table_and_never_more(tmp_path):
    lx, file = _table("LX"), tmp_path / "permit.json"
    said = {"line": "LX", "table": lx.digest, "revision": "f" * 40, "folder": "/o", "days": 4, "skipped": [], "repinned": [], "goes_on_unread": []}
    for links in (4, 6, 7):
        file.write_text(json.dumps({**said, "links": links}))
        entry = {"file": str(file), "sha256": run_checks.sha(file)}
        if links > 6:
            with pytest.raises(ValueError, match="goes beyond the table's 6 links and 4 days"):
                run_chain.permitted(entry, "f" * 40, lx, {"sha256": lx.digest}, 1)
        else:
            assert run_chain.permitted(entry, "f" * 40, lx, {"sha256": lx.digest}, links)["links"] == links


def test_which_net_plays_first():
    """The first two generations by A-3255, every other one by the net before the last: as in every link of LV."""
    start = {"bases": {"A": ENDS}, "block": run_table.load("LX")["block"]}
    assert [run_checks.net_of(start, "A", g) for g in range(3256, 3261)] == [3255, 3255, 3256, 3257, 3258]


@pytest.mark.parametrize(("path", "value"), [("run_change", {"sims": 200}), ("run_change", {"value_search_weight": 0.5}), ("line", {"sims": 200, "fast_sims": 32}), ("line", {"value_search_weight": 0.5})])
def test_no_chain_changes_the_recipe_so_no_stage_of_the_queue_can_begin(path, value):
    """What the plan says that the tool cannot do yet, and every stage of form B needs. When this fails, the records have to say so."""
    t = run_table.load("LX")
    new = {**t, "run_change": {**t["run_change"], **value}} if path == "run_change" else {**t, "lines": {"A": {**t["lines"]["A"], "change": value}}}
    with pytest.raises(ValueError, match=r"nothing reads run_change\." if path == "run_change" else "the control changes nothing"):
        run_table.Table(new)


def test_the_records_numbers_are_the_plans_study(study):
    text = RECORD.read_text()
    assert study.stage(ENDS) == 6 * LINK
    for k, row in ((4, "| 4, as first registered | A-{} | +{:.0f} | {:.0f}% | {:.0f}% |"), (6, "| **6, the length of a stage from here** | **A-{}** | **+{:.0f}** | **{:.0f}%** | **{:.0f}%** |")):
        law, stands = (x * study.ends(ENDS, ENDS + k * LINK) for x in (study.LAW, 10))
        assert row.format(ENDS + k * LINK, law, 100 * study.above(study.AGAIN, law), 100 * study.above(study.AGAIN, stands)) in text
    assert f"which gives +{study.LAW * study.ends(ENDS, 3975):.0f} over this distance [C]" in text
    first, second = (float(x) for x in re.findall(r"asked for ([\d.]+) and ([\d.]+) \[M\]", text)[0])
    assert f"about {first + 9 * (second - first):.0f} GiB, and {second - first:.1f} more for each later claim [C]" in text
    assert f"So the sixth asks for about {first + 14 * (second - first):.0f} [C]" in text
    fell = [float(x) for x in re.findall(r"the free space fell by ([\d.]+) GiB at the end of LS, by ([\d.]+) from LV's first claim to its second and by ([\d.]+) from", text)[0]]
    assert f"wants about {min(fell) + second - first:.0f} to {max(fell) + second - first:.0f} GiB made free elsewhere** [C]" in text
    fast, slow = (int(x) for x in re.findall(r"ran at (\d+) generations a day, and the first 90 of link 2 at (\d+)", text)[0])
    hours = "{:.0f} to {:.0f} hours".format(*(720 / x * 24 for x in (fast, slow)))
    assert text.count(hours) == 3


def _after_a_low_reading(study: Any, rate: float, links: int) -> float:
    """How often LX's closing reading is +19 or more, given that the one at A-3255 is below +30. Both hold the luck of the four nets there: summed over it."""
    rest = math.hypot(study.GAMES, study.LUCK)
    first, second = rate * study.ends(STARTS, ENDS), rate * study.ends(ENDS, ENDS + links * LINK)
    low = both = 0.0
    for i in range(-300, 301):
        luck = study.LUCK * i / 50
        w = math.exp(-0.5 * (i / 50) ** 2) * (1 - study.above(30.0, first + luck, rest))
        low, both = low + w, both + w * study.above(study.AGAIN, second - luck, rest)
    return both / low


def test_the_chances_after_a_low_reading(study):
    text = RECORD.read_text()
    for says, rate in (("by the old law", study.LAW), ("at half of it", study.LAW / 2), ("10 Elo an e-fold, so it stands", 10)):
        four, six = (100 * _after_a_low_reading(study, rate, k) for k in (4, 6))
        assert f"| {says} | {four:.0f}% | {six:.0f}% |" in text


def test_the_plan_lvs_record_and_the_index_name_it(study):
    plan, link = PLAN.read_text(), f"[`LX`]({RECORD.name})"
    assert f"**The bridge from A-3255 is registered: {link},** four links from `LV-09` to A-3735." in plan
    assert f"for the length of a stage, {study.stage(3735)} generations from A-3735 [C]" in plan
    assert "**Amendment of 2026-12-31, before the reading at A-3255: the bridge from there has six links, not four.** It ends at A-3975 at the latest." in plan
    assert study.stage(3975) == study.stage(3735)
    assert f"has {study.stage(3975)} generations from A-3975 [C], as many as from A-3735" in plan
    rows = [x.split("|")[1].strip(" *")[:1] for x in plan.partition("#### What the queue waits for\n")[2].partition("\n## ")[0].splitlines() if x.startswith("| ")]
    assert rows == ["S", "1", "2", "3", "4", "a"]  # the four stages of the queue, and what all of them wait for
    lv = (DOCS / "2026-12-29-rl-long-line-goes-on.md").read_text()
    assert f"after a reading below +30 at A-3255 the line runs on as {link},**" in lv
    assert f"**Since 2026-12-31 it has [six]({RECORD.name}#amendment-of-2026-12-31-six-links),** to A-3975." in lv
    row, = [x for x in (DOCS / "README.md").read_text().splitlines() if f"({RECORD.name}) — " in x]
    assert "**REGISTERED before the reading at A-3255, not launched.**" in row
    assert "for six links in at most four days, to A-3975" in row


def test_the_room_that_the_claim_after_a_3255_wants():
    """From LV's first four claims: six more until A-3255."""
    text = (DOCS / "2026-12-29-rl-long-line-goes-on.md").read_text()
    numbers = re.findall(r"asked for ([\d.]+), ([\d.]+), ([\d.]+) and ([\d.]+) GiB, and ([\d.]+), ([\d.]+), ([\d.]+) and ([\d.]+) were free \[measured\]", text)[0]
    needs, free = [float(x) for x in numbers[:4]], [float(x) for x in numbers[4:]]
    want = needs[0] + 9 * (needs[3] - needs[0]) / 3
    fall = free[2] - free[3]
    assert f"fell by {fall:.1f} GiB" in text
    assert f"The claim after A-3255 wants about {want:.0f} GiB" in text
    least, most = (free[3] - 6 * x for x in (fall, 10))
    assert f"falls by 10 to {fall:.1f} GiB at each of the six claims until then, {least:.0f} to {most:.0f} are free." in text
    assert f"So {want - most:.0f} to {want - least:.0f} GiB have to be made free before" in text
