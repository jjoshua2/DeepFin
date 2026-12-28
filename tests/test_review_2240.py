"""This branch only: a reviewer's walk of the way back. A link with ``stays`` is sealed, or stops for good and is closed; the next link has the block that LQ has. Its generations must be
those of a line that never had ``stays``."""
from __future__ import annotations

import json
from typing import Any

import pytest

from scripts import run_block, run_chain, run_close, run_control, run_table
from scripts.tied_prepare import read, sha, write
from scripts.vm_control import EXIT_PAUSED, EXIT_STOPPED
from tests import block_tiny as bt
from tests import vp_tiny
from tests import run_tiny as rt
from tests.test_job_stays import _bits, _places, _stays
from tests.test_run_block_line import _made
from tests.test_run_block_line import vp as vp
from tests.test_run_older_net import _ledgers, _nets, _next, _older, _thinned

LQS = {"generations": 3, "lanes": 1, "players_ahead": True, "older_net": True, "trainer_first": True}


def _back(w: bt.World) -> tuple[dict, dict]:
    """(the table of the first link, the table that goes on from it with LQ's block)."""
    first = read(w.file)["tables"]["TB"]
    back = {**first, "name": "TU", "base_settings": {**first["base_settings"], "collect_procs": 2}, "run_change": {}, "block": LQS,
            "parent": {"kind": "TB-01", "line": "A", "chosen_by": "continues"}}
    back = rt.changed(back, ("lines", "A", "limits", "measured_at", "fork", "collect_procs"), 2)
    return first, rt.changed(back, ("lines", "A", "generations"), 3)


def _goes_back(w: bt.World, vp: Any) -> bt.World:
    first, back = _back(w)
    return _made(_next(w, vp, back, 1, {"TB": first}), [0])


@pytest.fixture(scope="module")
def never(vp, tmp_path_factory) -> dict[int, dict[str, str]]:
    """{how many generations the first link has: what the second link makes after it} of a line that has LQ's block all the time."""
    out = {}
    for n in (3, 2):
        w = _made(_older(vp, tmp_path_factory.mktemp(f"never{n}") / "w", n, trainer_first=True, beside=True), [0])
        out[n] = _bits(_goes_back(w, vp))
    return out


def _is_lqs(last: bt.World) -> None:
    start = read(last.run / "start.json")
    assert start["block"] == LQS
    assert not run_block.players_stay(start)
    assert [x[2] for x in _places(last)] == [None] * 3  # no players that stayed
    assert _ledgers(last) == ["counted", "carried", "carried"]
    _nets(last)
    assert last.verified()["seal"]


def test_back_from_a_sealed_link_with_one_job_for_a_block(vp, never, tmp_path):
    w = _made(_stays(vp, tmp_path / "w", 3), [0])
    assert [x[2] for x in _places(w)] == [1, 2, 3]
    last = _goes_back(w, vp)
    _is_lqs(last)
    assert _bits(last) == never[3]
    _thinned(w)
    assert last.verified()["seal"]


def test_back_from_a_link_that_stopped_for_good_and_was_closed(vp, never, tmp_path):
    """Its third generation fails twice. So the link is sealed after two."""
    w = _stays(vp, tmp_path / "w", 3, kills=(("last_update", 3, "job"), ("last_update", 3, "job")))
    codes = [w.does("run")]
    while codes[-1] == EXIT_PAUSED and len(codes) < 4:
        codes.append(w.resumes())
    assert codes == [EXIT_PAUSED, EXIT_STOPPED], w.said[-3000:]
    print(json.dumps(read(w.run / "stopped.json"))[:600])
    first, back = _back(w)
    permit = w.at / "close.json"
    write(permit, {"run": str(w.run), "cause": "failures", "stopped_sha256": sha(w.run / "stopped.json"), "revision": vp_tiny.REVISION["sha"], "amendment": None})
    assert w.does("close", "--start-sha256", sha(w.run / "start.json"), "--close-permit", str(permit), "--close-sha256", sha(permit)) == 0, w.said[-3000:]
    assert read(w.run / run_chain.CLOSED)["last"] == w.base + 2
    last = _made(_next(w, vp, back, 1, {"TB": first}), [0])
    assert last.base == w.base + 2
    _is_lqs(last)
    assert _bits(last) == never[2]
