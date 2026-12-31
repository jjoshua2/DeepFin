"""docs/experiments/2026-12-31-rl-long-line-faster.md and 2026-12-31-rl-long-line-faster-back.md: LY is LV with the two settings of the next pin's record that a table asks for, from LV's ninth link on, and
LZ is LV again after LY's first link. That each registered block is its table is tests/test_run_table_record.py's; the steps themselves are walked in tests/test_run_way_back.py."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.simple_rl.collect import MAX_GUMBEL_LEAF_CACHE_ENTRIES
from scripts import run_chain, run_checks, run_table

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORDS = {"LY": DOCS / "2026-12-31-rl-long-line-faster.md", "LZ": DOCS / "2026-12-31-rl-long-line-faster-back.md"}
NEXT_PIN = DOCS / "2026-12-30-shorter-generation-next-pin.md"
IN_THE_PERMIT = "1f5a83b2d3b3b9aa17e76c6f073b23391a3ee6c6a5d7eb068a49b82d84284c26"  # the digest of LV's table in the permit under which it runs
FORK, STARTS, LINK, ENDS = 2175, 3255, 120, 4935
LYS_PIN, ANOTHER_PIN = "a" * 40, "b" * 40


def _table(name: str) -> run_table.Table:
    return run_table.Table(run_table.load(name))


def _other(name: str, than: str) -> dict[str, tuple[Any, Any]]:
    """Where the two tables differ, value by value; a key that one of them leaves out counts."""
    old, new = (dict(run_table.leaves(run_table.load(x))) for x in (than, name))
    return {".".join(k): (old.get(k), new.get(k)) for k in {**old, **new} if k not in old or k not in new or old[k] != new[k]}


def test_ly_is_lv_with_the_two_settings_and_nothing_else():
    assert _table("LV").digest == IN_THE_PERMIT
    other = _other("LY", "LV")
    assert {k: x for k, x in other.items() if k not in ("name", "record")} == {
        "parent.kind": ("LS-04", "LV-09"), "parent.chosen_by": ("anew", "continues"), "parent.last_reading": ([30.0, None], None),
        "run_change.gumbel_leaf_cache_entries": (None, 16384), "run_change.drop_unread": (None, True),
        "lines.A.limits.measured_at.line.gumbel_leaf_cache_entries": (0, 16384)}
    assert _table("LY").lines["A"].settings == {**_table("LV").lines["A"].settings, "gumbel_leaf_cache_entries": 16384}
    assert MAX_GUMBEL_LEAF_CACHE_ENTRIES >= 16384
    asked = NEXT_PIN.read_text()
    assert "a chain's table: `run_change.gumbel_leaf_cache_entries: 16384`" in asked
    assert "a chain's table: `run_change.drop_unread: true`" in asked


def test_lz_is_lv_again_after_ly():
    other = _other("LZ", "LV")
    assert {k: x for k, x in other.items() if k not in ("name", "record")} == {
        "parent.kind": ("LS-04", "LY-01"), "parent.chosen_by": ("anew", "continues"), "parent.last_reading": ([30.0, None], None),
        "base_settings.gumbel_leaf_cache_entries": (0, 16384), "lines.A.limits.measured_at.fork.gumbel_leaf_cache_entries": (0, 16384),
        "run_change.gumbel_leaf_cache_entries": (None, 0), "run_change.drop_unread": (None, False)}
    assert _table("LZ").lines["A"].settings == _table("LV").lines["A"].settings
    assert _table("LZ").base == _table("LY").lines["A"].settings


def test_every_table_with_a_later_name_was_made_later():
    """The packer takes the last link by name for the newest."""
    names = [p.stem.upper() for p in (run_table.ROOT / "scripts/runs").iterdir() if re.fullmatch(r"l[a-z]\.py", p.name)]
    assert sorted(names)[-3:] == ["LX", "LY", "LZ"]
    assert run_table.load("LX")["record"] < run_table.load("LY")["record"]


def _link(name: str, i: int, base: int) -> dict[str, Any]:
    return {"run": f"/o/{name}-{i:02d}-20270101", "end_sha256": "e", "revision": "f" * 40, "claimed": 1, "base": base, "n": LINK, "closed": None, "resignations": None}


def _lv(links: int = 9) -> dict[str, Any]:
    """LV's chain with so many sealed links."""
    return {"fork": {"run": "/o/LS-04-20261229", "base": FORK, "tables": ["LO", "LQ", "LS"]}, "links": [_link("LV", i, FORK + LINK * (i - 1)) for i in range(1, links + 1)], "readings": []}


def _reading(chain: dict[str, Any], point: float | None) -> dict[str, Any]:
    return {"run": chain["links"][-1]["run"], "generation": run_chain.generation(chain), "point": point, "reading": 1, "least": 30.0, "goes_on": None if point is None else point >= 30.0,
            "opponents": {}}


def test_ly_takes_over_the_chain_with_its_days_and_the_reading_that_is_left():
    lv, ly, lz, chain = _table("LV"), _table("LY"), _table("LZ"), _lv()
    assert (run_chain.generation(chain), run_chain.due(chain, ly)) == (STARTS, 0)  # the claim has to name the reading there
    run_chain.goes_on(run_checks.of_parent("LV-09"), ly)
    run_chain.goes_on(run_checks.of_parent("LY-01"), lz)
    assert run_checks.of_parent(ly.parent_kind).t.digest == lv.digest
    chain = run_chain.with_reading(chain, _reading(chain, 30.0), {})
    due = []
    for i in range(1, 15):
        chain["links"].append(_link("LY", i, STARTS + LINK * (i - 1)))
        due.append(run_chain.due(chain, ly))
        assert run_chain.due(chain, lz) == due[-1]
    assert due == [None] * 13 + [1]
    assert run_chain.generation(chain) == ENDS
    assert chain["fork"]["base"] == FORK


def test_a_low_reading_lets_neither_of_them_go_on():
    chain = _lv()
    for point in (29.9, 0.0):
        with pytest.raises(ValueError, match="the reading at generation 3255 ends the line"):
            run_chain.with_reading(chain, _reading(chain, point), {})
    assert run_chain.with_reading(chain, _reading(chain, None), {})["readings"][0]["goes_on"] is None  # the code would go on after UNREAD, and only the record does not
    text = RECORDS["LY"].read_text()
    assert "**The code would let LY go on after UNREAD, too.** This record does not" in text
    assert "| UNREAD | not played | LV, by its own rule |" in text


def test_the_lines_permit_ends_it_where_lv_would_have_ended(tmp_path):
    text, file = RECORDS["LY"].read_text(), tmp_path / "permit.json"
    links = int(re.findall(r"\*\*(\d+) of 120, also to A-4935\.\*\* The table says 23", text)[0])
    assert (links, STARTS + LINK * links) == (14, ENDS)
    assert f"| The line's permit | table, pin, folder, **{links} links,** 14 days |" in text
    ly = _table("LY")
    assert ly.chain is not None
    assert (ly.chain.links, ly.chain.days) == (23, 14)
    file.write_text(json.dumps({"line": "LY", "table": ly.digest, "revision": "f" * 40, "folder": "/o", "links": links, "days": 14, "skipped": [], "repinned": [], "goes_on_unread": []}))
    entry = {"file": str(file), "sha256": run_checks.sha(file)}
    assert run_chain.permitted(entry, "f" * 40, ly, {"sha256": ly.digest}, links)["links"] == links
    with pytest.raises(ValueError, match="link 15: the line's permit is for 14"):
        run_chain.permitted(entry, "f" * 40, ly, {"sha256": ly.digest}, 15)
    back = RECORDS["LZ"].read_text()
    assert f"| **{links - 1} of 120,** so it also ends at A-{ENDS}." in back
    assert f"**A-{STARTS + LINK},** the end of LY's link 1" in back


def _lzs_first_claim(at: Path, k: int, cause: str | None, generations: bool, named: str = "", repinned: bool = False) -> dict[str, Any]:
    """What the claim of LZ's first link would say after LY's link ``k``: that ended whole (no ``cause``), or was closed for ``cause`` by a permit that names the pin ``named``."""
    chain = json.loads(json.dumps(_lv()).replace("/o/", f"{at}/"))
    last = {**_link("LY", k, STARTS + LINK * (k - 1)), "run": f"{at}/LY-{k:02d}-20270101", "revision": LYS_PIN}
    chain["links"] += [{**_link("LY", i, STARTS + LINK * (i - 1)), "run": f"{at}/LY-{i:02d}-20270101", "revision": LYS_PIN} for i in range(1, k)]
    closed = None if cause is None else {"cause": cause, "revision": named, "rejected": cause == "rejection"}
    if generations:
        chain["links"].append({**last, "closed": closed})
    else:  # it is in no chain and stands beside the links
        run = Path(last["run"])
        run.mkdir()
        (run / "start.json").write_text(json.dumps({"lines": ["A"], "bases": {"A": last["base"]}, "wall": 1, "revision": LYS_PIN, "parent": {"run": chain["links"][-1]["run"]}}))
        (run / "closed.json").write_text(json.dumps(closed))
    (at / "permit.json").write_text(json.dumps({"folder": str(at), "days": 14, "skipped": [], "repinned": [Path(last["run"]).name] if repinned else [], "goes_on_unread": []}))
    return {"run": f"{at}/LZ-01-20270101", "line_permit": {"file": str(at / "permit.json")}, "parent": {"chain": chain}}


@pytest.mark.parametrize(("k", "generations"), [(1, True), (2, True), (2, False), (5, True), (5, False)])
def test_the_way_back_runs_at_lys_pin_only_where_nothing_was_rejected(tmp_path, k, generations):
    """The table of LZ's record. LY's next own link is refused at that pin, too."""
    lz = _table("LZ")

    def claims(pin: str, **ended: Any) -> None:
        at = tmp_path / f"{len(list(tmp_path.iterdir()))}"
        at.mkdir()
        run_chain.may_claim({**_lzs_first_claim(at, k, generations=generations, **ended), "revision": pin}, lz, 2)

    if generations:
        claims(LYS_PIN, cause=None)
    for cause in ("failures", "budget"):
        claims(LYS_PIN, cause=cause, named=LYS_PIN)
    claims(ANOTHER_PIN, cause="rejection", named=ANOTHER_PIN)
    for repinned in (False, True):  # the line's permit cannot allow it either
        with pytest.raises(ValueError, match="a rejected generation is not played again at the same pin" if repinned else f"was closed for the pin {ANOTHER_PIN}, and this is {LYS_PIN}"):
            claims(LYS_PIN, cause="rejection", named=ANOTHER_PIN, repinned=repinned)
    text = RECORDS["LZ"].read_text()
    assert "| **a close for a rejection** | **the merge commit,** never LY's pin | the amendment's commit |" in text
    assert "**no later claim runs at the pin at which a generation was rejected, LZ's neither.**" in RECORDS["LY"].read_text()


def test_the_way_back_has_as_many_links_as_its_record_says():
    """From wherever LY ends to the first change of link at which the second reading is due."""
    text, lz = RECORDS["LZ"].read_text(), _table("LZ")
    for row in ("| whole | link `k` | 14 − `k` | at A-4935 |", "| closed, with generations of its own | link `k` | 15 − `k` | later than A-4935,", "| closed without one, `k` from 2 on | link `k` − 1 | 15 − `k` | at A-4935 |"):
        assert row in text
    for k in range(1, 15):
        for sealed in (0, 1, 60, LINK - 1, LINK):
            links = 14 - k if sealed == LINK else 15 - k
            if links == 0 or (k, sealed) == (1, 0):  # LY's own end, or LV's own link 10
                continue
            chain = run_chain.with_reading(_lv(), _reading(_lv(), 30.0), {})
            chain["links"] += [_link("LY", i, STARTS + LINK * (i - 1)) for i in range(1, k)]
            if sealed:
                chain["links"].append({**_link("LY", k, STARTS + LINK * (k - 1)), "n": sealed})
            due = []
            for i in range(1, links + 1):
                chain["links"].append(_link("LZ", i, run_chain.generation(chain)))
                due.append(run_chain.due(chain, lz))
            assert due == [None] * (links - 1) + [1], (k, sealed)
            assert run_chain.generation(chain) == ENDS + sealed % LINK


def test_which_net_plays_first():
    """The first two generations by A-3255, every other one by the net before the last: as in every link of LV."""
    start = {"bases": {"A": STARTS}, "block": run_table.load("LY")["block"]}
    assert [run_checks.net_of(start, "A", g) for g in range(3256, 3261)] == [3255, 3255, 3256, 3257, 3258]


def test_the_proofs_are_those_of_the_next_pins_record():
    """The same three, in the same order, and with the limits that stand there."""
    ours, theirs = RECORDS["LY"].read_text(), NEXT_PIN.read_text()
    assert [x[:3] for x in ours.partition("### The proofs on the card\n")[2].partition("\n## ")[0].splitlines() if x.startswith("| ")] == ["| |", "| 1", "| 2", "| 3"]
    assert re.findall(r"^\| (\d)\. ", theirs.partition("## What the card has to show\n")[2].partition("\n## ")[0], re.MULTILINE) == ["1", "2", "3"]
    for text in (ours, theirs):
        assert "3.4%" in text
        assert "shorter by less than 10%" in text
        assert "`leaf_cache_never_hit` is empty" in text


def test_the_records_name_each_other():
    link, back = f"[`LY`]({RECORDS['LY'].name})", f"[`LZ`]({RECORDS['LZ'].name})"
    assert f"from +30 on the line may go on faster, as {link}.**" in (DOCS / "2026-12-24-rl-long-line-after-2175.md").read_text()
    assert f"after a reading of +30 or more at A-3255 {link} may go on in LV's place,**" in (DOCS / "2026-12-29-rl-long-line-goes-on.md").read_text()
    assert f"the table that asks for 1 and 2 is {link},**" in NEXT_PIN.read_text()
    assert back in RECORDS["LY"].read_text()
    assert link in RECORDS["LZ"].read_text()
    index = (DOCS / "README.md").read_text().splitlines()
    for file in RECORDS.values():
        row, = [x for x in index if f"({file.name}) — " in x]
        assert "**REGISTERED" in row
