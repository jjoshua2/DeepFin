"""The way back from one job for each block (``block.stays``) to a job for each generation, with the real supervisor, conductor, jobs and players of a tiny line (tests/block_tiny.py):
the walk that the long line takes from LS to LU, by the record of LU. The next link's generations must be those of a line that never had ``stays``.

That the registered tables allow the step is tests/test_long_line_job_stays_record.py's. The walks were first made by the reviewer of #2240.

And the way on when the line's table has ended: a chain that begins anew with one job for each block, as the long line goes from LS to LV or LW
(the record of line LV, 2026-12-29). Its generations must be those that the next link would have made.

And a shorter generation that comes in after a reading and goes again, as the line goes from LV to LY and from there to LZ (the records of 2026-12-31)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import run_block, run_chain
from scripts.tied_prepare import read, sha, write
from scripts.vm_control import EXIT_PAUSED, EXIT_STOPPED
from tests import block_tiny as bt
from tests import run_tiny as rt
from tests import vp_tiny
from tests.test_job_stays import _bits, _places, _stays
from tests.test_run_block_line import _made
from tests.test_run_block_line import vp as vp
from tests.test_run_older_net import _ledgers, _nets, _next, _older, _thinned

LQS = {"generations": 3, "lanes": 1, "players_ahead": True, "older_net": True, "trainer_first": True}


def _goes_back(before: bt.World, vp: SimpleNamespace) -> bt.World:
    """The link that goes on from this one with LQ's block, made."""
    old = read(before.file)["tables"]["TB"]
    back = {**old, "name": "TU", "parent": {"kind": "TB-01", "line": "A", "chosen_by": "continues"}, "block": LQS, "run_change": {},
            "base_settings": {**old["base_settings"], "collect_procs": 2}}
    back = rt.changed(back, ("lines", "A", "limits", "measured_at", "fork", "collect_procs"), 2)
    return _made(_next(before, vp, rt.changed(back, ("lines", "A", "generations"), 3), 1, {"TB": old}), [0])


@pytest.fixture(scope="module")
def never(vp, tmp_path_factory) -> dict[str, str]:
    """What the second link makes, of a line that has LQ's block in the first one too."""
    first = _made(_older(vp, tmp_path_factory.mktemp("never") / "w", 3, trainer_first=True, beside=True), [0])
    return _bits(_goes_back(first, vp))


def _is_as_if_never(last: bt.World, never: dict[str, str]) -> None:
    start = read(last.run / "start.json")
    assert start["block"] == LQS
    assert not run_block.players_stay(start)
    assert [plays for *_, plays in _places(last)] == [None] * 3  # every generation had players of its own
    assert _ledgers(last) == ["counted", "carried", "carried"]
    _nets(last)
    assert _bits(last) == never


def test_back_from_a_sealed_link(vp, never, tmp_path):
    """The new link still verifies when the packer has thinned the one before it."""
    before = _made(_stays(vp, tmp_path / "w", 3), [0])
    assert _places(before) == [(1, 0, 1), (1, 1, 2), (1, 2, 3)]
    last = _goes_back(before, vp)
    _is_as_if_never(last, never)
    _thinned(before)
    assert last.verified()["seal"]


def test_back_from_a_link_that_stopped_for_good_and_was_closed(vp, never, tmp_path):
    """Its fourth generation fails twice, so the link ends with its third."""
    before = _stays(vp, tmp_path / "w", 4, kills=(("last_update", 4, "job"),) * 2)
    assert [before.does("run"), before.resumes()] == [EXIT_PAUSED, EXIT_STOPPED], before.said[-4000:]
    permit = before.at / "close.json"
    write(permit, {"run": str(before.run), "cause": "failures", "stopped_sha256": sha(before.run / "stopped.json"), "revision": vp_tiny.REVISION["sha"], "amendment": None})
    assert before.does("close", "--start-sha256", sha(before.run / "start.json"), "--close-permit", str(permit), "--close-sha256", sha(permit)) == 0, before.said[-4000:]
    assert read(before.run / run_chain.CLOSED)["last"] == before.base + 3
    last = _goes_back(before, vp)
    assert last.base == before.base + 3
    _is_as_if_never(last, never)


def test_a_chain_that_begins_anew_makes_what_the_next_link_would_have_made(vp, tmp_path):
    """After a closing reading, with the same block, and under a table that names the two players as its own."""
    made: dict[str, bt.World] = {}
    for how in ("goes on", "begins anew"):
        before = _made(_stays(vp, tmp_path / how.replace(" ", "-"), 3), [0])
        old = read(before.file)["tables"]["TB"]
        if how == "goes on":
            made[how] = _made(_next(before, vp, old, 2, {}), [0])
            continue
        new = {**old, "name": "TV", "parent": {"kind": "TB-01", "line": "A", "chosen_by": "anew", "last_reading": [30.0, None]}, "run_change": {},
               "base_settings": {**old["base_settings"], "collect_procs": 2}, "chain": {**old["chain"], "links": 4, "days": 4, "readings": []}}
        new = rt.changed(new, ("lines", "A", "limits", "measured_at", "fork", "collect_procs"), 2)
        closing = {"run": str(before.run), "generation": before.base + 3, "closing": True, "point": 31.0, "opponents": {"100": ["n1024"], "256": ["n1536"]}}
        made[how] = _made(_next(before, vp, new, 1, {"TB": old}, closing), [0])
    on, anew = made["goes on"], made["begins anew"]
    chain = read(anew.run / "start.json")["parent"]["chain"]
    assert (Path(chain["fork"]["run"]).name[:5], chain["fork"]["base"], chain["fork"]["tables"], chain["links"]) == ("TB-01", anew.base, ["TB"], [])
    assert len(read(on.run / "start.json")["parent"]["chain"]["links"]) == 1
    assert _places(anew) == _places(on) == [(1, 0, 1), (1, 1, 2), (1, 2, 3)]
    assert _ledgers(anew) == _ledgers(on)
    _nets(anew)
    assert _bits(anew) == _bits(on)


def test_a_leaf_cache_and_the_work_left_out_come_in_after_a_reading_and_go_again(vp, tmp_path):
    """The step from LV to LY and from there to LZ (the records of 2026-12-31): a link that ends at a reading, one of a table that goes on from there with both settings, and one of a table with
    neither. The players of the middle one find answers, and none of the net before is left. They hold none either: the tiny net is not compiled, and a loaded one goes with its
    generation (tests/test_players_stay.py has a compiled one)."""
    chained = rt.a_chain
    with patch.object(rt, "a_chain", lambda probe="", n=2, **more: chained(probe, n, ((n, 30.0), (2 * n, 30.0)), **more)):
        first = _made(_stays(vp, tmp_path / "w", 3), [0])
    old = read(first.file)["tables"]["TB"]
    a: dict = {**old["lines"]["A"], "limits": {**old["lines"]["A"]["limits"], "calls": {"least": 0.1, "most": 10.0}}}
    line, cached = a["limits"]["measured_at"]["line"], {**a["limits"]["measured_at"]["line"], "gumbel_leaf_cache_entries": 4096}

    def goes_on(name: str, parent: str, base: dict, new: dict, drop: bool) -> dict:
        return {**old, "name": name, "parent": {"kind": parent, "line": "A", "chosen_by": "continues"}, "base_settings": base,
                "run_change": {"gumbel_leaf_cache_entries": new["gumbel_leaf_cache_entries"], "drop_unread": drop},
                "lines": {"A": {**a, "limits": {**a["limits"], "measured_at": {"fork": base, "line": new}}}}}

    faster, back = goes_on("TY", "TB-01", line, cached, True), goes_on("TZ", "TY-01", cached, line, False)
    reading = {"run": str(first.run), "generation": first.base + 3, "reading": 1, "point": 51.0, "least": 30.0, "goes_on": True, "opponents": {"100": ["n1024"], "256": ["n1536"]}}
    second = _made(_next(first, vp, faster, 1, {"TB": old}, reading), [0])
    chain = read(second.run / "start.json")["parent"]["chain"]
    assert ([Path(x["run"]).name[:5] for x in chain["links"]], [(x["reading"], x["generation"], x["goes_on"]) for x in chain["readings"]]) == (["TB-01"], [(1, second.base, True)])
    assert _places(second) == [(1, 0, 1), (1, 1, 2), (1, 2, 3)]
    _nets(second)
    said = [read(d / "collect/stats.json") for d in second.generations()]
    assert all(min(p["leaf_cache"]["hits"] for p in s["procs"]) > 0 and s["leaf_cache_never_hit"] == [] and s["unread_dropped"]["turns"] > 0 for s in said)
    kept = [[p["stays"]["leaf_cache"] for p in s["procs"]] for s in said]
    assert [k for ks in kept for k in ks] == [{"held": 0, "left": 0}] * 6
    silent = _next(second, vp, {**back, "name": "TX", "run_change": {"gumbel_leaf_cache_entries": 0}}, 1, {"TB": old, "TY": faster})
    assert silent.does("run") not in (0, EXIT_PAUSED)
    assert "drop_unread: the base line recorded True, and the table changes it to None" in silent.said
    assert not (silent.run / "start.json").exists()
    third = _made(_next(second, vp, back, 1, {"TB": old, "TY": faster}), [0])
    settings = [read(w.generations()[-1] / "collect/manifest.json")["config"]["settings"] for w in (first, second, third)]
    assert [(s.get("gumbel_leaf_cache_entries", 0), s.get("drop_unread", False)) for s in settings] == [(0, False), (4096, True), (0, False)]
    assert settings[0] == settings[2]
    assert not any("unread_dropped" in read(d / "collect/stats.json") or any((read(d / "collect/stats.json")["leaf_cache"] or {}).values()) for d in third.generations())
