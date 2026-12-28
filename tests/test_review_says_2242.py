"""This branch only: what a failing conductor says and what it leaves alone, for the cases that the pull request's tests do not cover."""
from __future__ import annotations

import json
import sys
import time

import pytest

from tests import block_tiny as bt
from tests.test_run_block import ADMITTED
from tests.test_run_block import bench as bench
from tests.test_run_stays import KEEPS
from tests.test_run_stays import stays as stays


def _next(b, log: str):
    label = f"A-{b.n + 1}"
    return b.walk.block.begins(label, [sys.executable, "-c", KEEPS, str(b.n + 1)], log, next=b.walk.next_job(label), folder=str(b.run / f"gen-{b.n + 1}"))


def _gone(b, capsys) -> None:
    """Their conductor was reaped by the test itself, so ``Block.end`` does not look at its group. Who is left, and for how long?"""
    since, first = time.monotonic(), bt.left(b.run)
    while bt.left(b.run) and time.monotonic() - since < 30:
        time.sleep(0.05)
    with capsys.disabled():
        print(f"\nLEFT at first {first}, after {time.monotonic() - since:.2f} s {bt.left(b.run)}")
    assert not bt.left(b.run)


def test_a_staying_jobs_last_log_is_left_alone(stays, capsys):
    b = stays(fails=1)
    first = b.makes()
    assert first.code == 0
    why = _next(b, str(b.run / "jobs/A-2_a00_0.log"))
    assert isinstance(why, str)
    assert why.startswith("its conductor failed: RuntimeError: made up")
    assert b.walk.block.process.wait(60) == 1
    assert first.file.read_text() == first.text
    b.walk.end_block(why)
    _gone(b, capsys)


def test_a_staying_jobs_conductor_that_fails_in_a_turn_is_no_success(stays, capsys):
    b = stays()
    first = b.makes()
    b.walk.playing = job = _next(b, str(b.run / "jobs/none.log"))
    assert (job.wait(), job.returncode) == (1, 1)
    assert b.walk.block.why.startswith("its conductor failed: FileNotFoundError: ")
    assert first.file.read_text() == first.text
    b.walk.end_block(b.walk.block.why)
    _gone(b, capsys)


@pytest.mark.parametrize("kind", ["job", "stays"])
def test_a_conductor_that_fails_before_it_has_told_a_jobs_end(bench, stays, capsys, kind):
    """The whole way through ``launch``: the job made its generation, and its conductor fails before it says so."""
    b = stays() if kind == "stays" else bench()
    b.world.write_text(json.dumps({**json.loads(b.world.read_text()), "fails_after": True}))
    r = b.makes() if kind == "stays" else b.launch(ADMITTED)
    out = capsys.readouterr().out
    with capsys.disabled():
        print(f"\nSAID {kind}: code {r.code}, interrupted {r.interrupted}: {out!r}\nSAID     the log ends: {r.text[-160:]!r}")
    assert (r.code, r.interrupted) == (1, None)
    assert "after 1 of at most 3 generations: its conductor failed: RuntimeError: after the job (" in out
    assert out.count("its conductor failed") == 1
    assert "RuntimeError: after the job" in r.text  # this log is not final yet, and holds the whole traceback
    b.world.write_text(json.dumps({**json.loads(b.world.read_text()), "fails_after": False}))
    again = b.makes() if kind == "stays" else b.launch(ADMITTED)
    assert (again.code, again.place["index"]) == (0, 0)
