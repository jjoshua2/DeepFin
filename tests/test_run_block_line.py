"""A line by blocks and the same line by single jobs, with the real supervisor, conductor and jobs as processes (tests/block_tiny.py): the same bits, also
after a kill at any stage. By default two generations with the loaded net. The slow part, which no default run holds, makes four with the net that torch
compiles and four collect processes, as the long line does with six:

    python -m pytest -m slow tests/test_run_block_line.py
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from scripts import run_control
from scripts.tied_prepare import read
from scripts.vm_control import EXIT_PAUSED
from tests import block_tiny as bt
from tests import run_tiny as rt
from tests import vp_tiny
from tests.test_collect_compiled_forward import DESIGN

Kills = tuple[tuple[str, int, str], ...]
LOST = -9  # the supervisor's exit code when it is killed itself


@pytest.fixture(scope="module")
def vp(tmp_path_factory) -> Iterator[SimpleNamespace]:
    """The sealed tiny VP run, one generation a line, of a net that both forwards can run."""
    with patch("tests.test_simple_rl_resume.TINY_ARCH", {**DESIGN, "num_layers": 1}), \
            patch.object(vp_tiny, "RECIPE", [*vp_tiny.RECIPE, "--eval-chunk-rows", "96"]), patch.object(vp_tiny, "N", {"A": 1, "B": 1, "H": 1}), \
            rt.sealed_vp(tmp_path_factory.mktemp("vp").resolve()) as made:
        yield made


def _line(vp: SimpleNamespace, at: Path, n: int, block: int = 0, kills: Kills = (), compiled: bool = False) -> bt.World:
    """``n`` generations of the line, not yet made: after VP's A with one collect process, or after its H with four and the compiled net.
    ``kills`` counts the generations from 1."""
    table: dict[str, Any] = {**(rt.a_chain(vp.probe, n=n, line="H", base=rt.BASE_H) if compiled else rt.a_chain(vp.probe, n=n)), "name": "TB"}
    if compiled:
        table["run_change"] = {"forward_form": "lean16_compiled"}
    if block:
        table["block"] = {"generations": block, "lanes": 1}
    at.mkdir()
    w = bt.World(at, vp, table)
    w.kills([{"stage": stage, "generation": w.base + g, "who": who} for stage, g, who in kills])
    return w


def _made(w: bt.World, codes: list[int]) -> bt.World:
    assert w.to_its_end() == codes, w.said[-4000:]
    assert w.verified()["seal"]
    return w


def test_a_block_makes_the_bits_that_single_jobs_make(vp, tmp_path):
    """Also when it loses its conductor in the middle of a play, and then the supervisor, which leaves a generation that is made and has no record."""
    single = _made(_line(vp, tmp_path / "s", 2), [0])
    block = _made(_line(vp, tmp_path / "b", 2, 2, (("in play", 1, "conductor"), ("ended", 2, "supervisor"))), [EXIT_PAUSED, LOST, 0])
    assert [(j["block"]["index"], j["code"], j["recovered"] is not None) for j in block.jobs()] == [(0, LOST, False), (0, 0, False), (1, None, True)]
    assert block.broken_off() == [(block.base + 1, "failed")]
    assert len(block.generations()) == 2
    assert block.bits() == single.bits()


# ── Four generations, compiled, in four processes ──────────────────────────

# The gate, each stage that a job stamps, the middle of a play and the supervisor's steps after a job are in one of the two, each with one or two of the
# processes. Left out: ``validation_passed``, which follows on ``gate_passed`` at once here, and the two stamps of the collect processes, which come before
# ``in play``. A job or a conductor that is lost after its first move is a failure, of which a generation may have one and a run three
# (vm_control.MAX_JOB_FAILURES); one lost before it, or with the supervisor, is none.
# (moment, generation, who is lost, the exit code of the supervisor's command or None when it goes on, the job record's word if it has one)
Loss = tuple[str, int, str, int | None, str | None]
FIRST: tuple[Loss, ...] = (
    ("gate", 1, "conductor", EXIT_PAUSED, run_control.NOT_PLAYED), ("collect_started", 1, "job", EXIT_PAUSED, run_control.NOT_PLAYED),
    ("in play", 1, "conductor", EXIT_PAUSED, "failed"), ("updates_started", 1, "all", LOST, None), ("ended", 1, "supervisor", LOST, None),
    ("gate_passed", 2, "job", EXIT_PAUSED, run_control.NOT_PLAYED), ("collect_played", 2, "job", EXIT_PAUSED, "failed"),
    ("trainer_built", 2, "supervisor", LOST, None), ("recorded", 2, "supervisor", LOST, None),
    ("collect_sealed", 3, "conductor", EXIT_PAUSED, "failed"), ("first_update", 3, "all", LOST, None),
    ("receipt_written", 3, "conductor", None, run_control.CONDUCTOR), ("validated", 3, "supervisor", LOST, None), ("in play", 4, "all", LOST, None))
SECOND: tuple[Loss, ...] = (
    ("trainer_build_started", 1, "conductor", EXIT_PAUSED, "failed"), ("receipt_written", 1, "all", LOST, None),
    ("last_update", 2, "job", EXIT_PAUSED, "failed"), ("receipt_written", 2, "supervisor", LOST, None),
    ("collect_started", 3, "supervisor", LOST, None), ("post_train_readings", 3, "conductor", EXIT_PAUSED, "failed"), ("recorded", 3, "conductor", None, None),
    ("in play", 4, "supervisor", LOST, None), ("collect_played", 4, "all", LOST, None))


@pytest.fixture(scope="module")
def single(vp, tmp_path_factory) -> dict[str, str]:
    """What single jobs make."""
    w = _made(_line(vp, tmp_path_factory.mktemp("single") / "w", 4, compiled=True), [0])
    assert all("block" not in j for j in w.jobs())
    forms = [read(d / "collect/stats.json")["forward_form_realised"] for d in w.generations()]
    assert forms == ["lean16_compiled"] * 4
    return w.bits()


@pytest.mark.slow
def test_a_block_of_four(vp, single, tmp_path):
    w = _made(_line(vp, tmp_path / "w", 4, 4, compiled=True), [0])
    assert [j["block"]["index"] for j in w.jobs()] == [0, 1, 2, 3]
    assert len({j["block"]["conductor"] for j in w.jobs()}) == 1
    assert w.bits() == single


@pytest.mark.slow
@pytest.mark.parametrize("kills", [FIRST, SECOND])
def test_blocks_that_lose_a_process_at_every_stage(vp, single, tmp_path, kills):
    w = _line(vp, tmp_path / "w", 4, 4, tuple(x[:3] for x in kills), compiled=True)
    _made(w, [*(code for *_, code, _word in kills if code is not None), 0])
    assert [len(x) > 0 for x in w.killed()] == [True] * len(kills)
    assert w.broken_off() == [(w.base + g, word) for _, g, _, _, word in kills if word is not None]
    assert w.bits() == single


@pytest.mark.slow
def test_a_hold_and_a_foreign_job_between_two_generations(vp, single, tmp_path):
    """Both let the job that runs come to its end, and nothing of the block holds the card then."""
    w = _line(vp, tmp_path / "w", 4, 4, compiled=True)
    marker, run = w.run.parent / "TB-HOLD", w.begins("run")
    w.until(lambda: w.in_play(1), run)
    marker.touch()
    w.until(lambda: "the block is over after 1 of at most 4 generations: TB-HOLD lies beside the run" in w.said, run)
    assert (w.folder(1) / "phase.json").exists()
    assert not bt.left(w.run)
    marker.unlink()
    w.until(lambda: w.in_play(2), run)
    bt.shows(w.card, memory_used=9000)
    w.until(lambda: f"the GPU for H-{w.base + 3}, refused 1 times" in w.said, run)
    assert (w.folder(2) / "phase.json").exists()
    assert not w.folder(3).exists()
    assert not bt.left(w.run)
    bt.shows(w.card)
    assert w.waits(run) == 0
    assert "the block is over after 1 of at most 4 generations: GPU memory.used 9000 MiB > ceiling" in w.said
    assert [(j["block"]["first"], j["block"]["index"]) for j in w.jobs() if j["code"] == 0] == [
        (f"H-{w.base + 1}", 0), (f"H-{w.base + 2}", 0), (f"H-{w.base + 3}", 0), (f"H-{w.base + 3}", 1)]
    assert w.verified()["seal"]
    assert w.bits() == single
