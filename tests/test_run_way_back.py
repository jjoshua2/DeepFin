"""The way back from one job for each block (``block.stays``) to a job for each generation, with the real supervisor, conductor, jobs and players of a tiny line (tests/block_tiny.py):
the walk that the long line takes from LS to LU, by the record of LU. The next link's generations must be those of a line that never had ``stays``.

That the registered tables allow the step is tests/test_long_line_job_stays_record.py's. The walks were first made by the reviewer of #2240.

And the way on when the line's table has ended: a chain that begins anew with one job for each block, as the long line goes from LS to LV or LW
(docs/experiments/2026-12-29-rl-long-line-goes-on.md). Its generations must be those that the next link would have made."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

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
