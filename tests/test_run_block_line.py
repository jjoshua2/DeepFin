"""A line by blocks and the same line by single jobs, with the real supervisor, conductor and jobs as processes (tests/block_tiny.py): the same bits, also
after a kill at any stage, and also when the players of a generation load while the one before it learns. By default two or three generations with the loaded
net. The slow part, which no default run holds, makes four with the net that torch compiles and four collect processes, as the long line does with six, and
loses players that load ahead, and what stands around them, at every stage:

    python -m pytest -m slow tests/test_run_block_line.py
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from scripts import run_block, run_control
from scripts.tied_prepare import read, sha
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


def _line(vp: SimpleNamespace, at: Path, n: int, block: int = 0, kills: Kills = (), compiled: bool = False, two: bool = False, ahead: dict[int, str] | None = None,
          older: bool = False, trainer_first: bool = False, beside: bool = False, holds: bool = False, stays: str | None = None, helpers: bool = True, cache: int = 0,
          drop: bool = False, rest: int = 0, later: int = 0) -> bt.World:
    """``n`` generations of the line, not yet made: after VP's A with one collect process, or ``two``, or after its H with four and the compiled net.
    ``kills`` counts the generations from 1. ``ahead``: players load ahead. It says when the learn step of a generation goes on: not before the job that was
    started beside it has come so far (block_tiny.plays); of one that it does not name when that job's players have loaded. ``older``: each generation is played by
    the net of the one before the last, so they play already; and of one that ``ahead`` does not name it goes on when one of their games has ended. ``trainer_first``: they begin after its first
    update, so it waits for them at its last. ``holds``: and that trainer takes its memory before they do. ``stays``: and one job makes the whole block.
    ``helpers``: of a compiled net, whether torch's own compile helpers may run in its players. ``cache``: how many answers of the net each player keeps. ``drop``: they
    leave out what nothing reads. ``rest``: the seconds for which the card rests after each generation. ``later``: and by how many more the trainer waits than the players."""
    table: dict[str, Any] = {**(rt.a_chain(vp.probe, n=n, line="H", base=rt.BASE_H) if compiled else rt.a_chain(vp.probe, n=n)), "name": "TB"}
    if compiled:
        table["run_change"] = {"forward_form": "lean16_compiled", **({} if helpers else {"forward_helpers": False})}
    if two:
        table = rt.changed({**table, "run_change": {"collect_procs": 2}}, ("lines", "A", "limits", "measured_at", "line", "collect_procs"), 2)
    if cache:
        table = rt.changed(rt.changed({**table, "run_change": {**table["run_change"], "gumbel_leaf_cache_entries": cache}}, ("lines", table["control"], "limits", "measured_at", "line", "gumbel_leaf_cache_entries"), cache),
                           ("lines", table["control"], "limits", "calls"), {"least": 0.1, "most": 1.25})
    if drop:
        table["run_change"] = {**table["run_change"], "drop_unread": True}
    if block:
        table["block"] = {"generations": block, "lanes": 1, **({} if ahead is None else {"players_ahead": True}), **({"older_net": True} if older else {}),
                          **({"trainer_first": True} if trainer_first else {}), **({"trainer_holds": True} if holds else {}), **({} if stays is None else {"stays": stays}), **({"rest_s": rest} if rest else {}), **({"trainer_later_s": later} if later else {})}
    if beside:  # each job seals its collect beside the ends of its players
        table["seal_beside_ends"] = True
    at.mkdir()
    w = bt.World(at, vp, table)
    w.has(kills=[{"stage": stage, "generation": w.base + g, "who": who} for stage, g, who in kills],
          meets={} if ahead is None else {str(w.base + g): f"{w.base + g + 1}-{ahead.get(g, 'early game' if older else 'waits')}" for g in range(1, n)},
          **({"meets_at": "last_update"} if trainer_first else {}))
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


def _loaded_ahead(w: bt.World) -> list[int]:
    """How many players of each sealed generation had loaded before its turn: by the end seal, which the recount has compared with the logs and the collects."""
    sealed = [j for j in w.jobs() if j["code"] == 0 or j["recovered"]]
    for d, j in zip(w.generations(), sealed, strict=True):
        players = read(d / "collect/stats.json")["procs"]
        stood_in = sha(d.with_name(f"gen_{int(d.name[4:]) - 2:04d}") / "train/model_avg.pt") if j["players_ahead"] else None
        assert [p["loaded_ahead"]["net_sha256"] for p in players if "loaded_ahead" in p] == [stood_in] * j["players_ahead"]
        assert run_block.ahead((w.run / f"jobs/{j['name']}.log").read_text(), "RUN") == j["players_ahead"]
    return [j["players_ahead"] for j in sealed]


def _by_single_jobs(vp, at: Path, n: int) -> dict[str, str]:
    """The bits of ``n`` generations of two players with the loaded net. Nothing there speaks of players that load ahead."""
    w = _made(_line(vp, at, n, two=True), [0])
    assert not any("RUN_AHEAD" in (w.run / f"jobs/{j['name']}.log").read_text() or "players_ahead" in j for j in w.jobs())
    assert not any("loaded_ahead" in (d / "collect/stats.json").read_text() for d in w.generations())
    return w.bits()


def test_players_that_load_ahead_play_the_games_that_others_play(vp, tmp_path):
    """Three generations: the bits of single jobs."""
    single = _by_single_jobs(vp, tmp_path / "s", 3)
    w = _made(_line(vp, tmp_path / "w", 3, 3, two=True, ahead={}), [0])
    assert _loaded_ahead(w) == [0, 2, 2]
    assert [j["block"]["index"] for j in w.jobs()] == [0, 1, 2]
    assert w.bits() == single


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
    w.until(lambda: not bt.left(w.run), run)  # the reason is said before anything is ended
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


# ── Four generations whose players load ahead ──────────────────────────────

# (moment, generation, who is lost, the exit code of the supervisor's command or None when it goes on, the generation of the job record that says why, and its word).
# A job that was started ahead has moments of its own (block_tiny.plays), at which the generation before it is in its learn step: ``loading`` and ``waits``. At its
# ``turn`` it has been told to go on. A ``player`` is one of its collect processes.
Loss2 = tuple[str, int, str, int | None, tuple[int, str] | None]
WAITING: tuple[Loss2, ...] = (
    ("loading", 2, "job", None, None), ("waits", 3, "conductor", EXIT_PAUSED, (2, "failed")), ("turn", 3, "job", EXIT_PAUSED, (3, run_control.NOT_PLAYED)),
    ("waits", 4, "player", None, None))
LOADING: tuple[Loss2, ...] = (
    ("loading", 2, "player", None, None), ("waits", 3, "supervisor", LOST, None), ("turn", 3, "conductor", EXIT_PAUSED, (3, run_control.NOT_PLAYED)),
    ("waits", 4, "all", LOST, None))
BESIDE: tuple[Loss2, ...] = (  # the first: a learn step that fails beside players that wait
    ("first_update", 1, "job", EXIT_PAUSED, (1, "failed")), ("collect_started", 2, "player", EXIT_PAUSED, (2, run_control.NOT_PLAYED)),
    ("turn", 3, "supervisor", LOST, None), ("turn", 4, "player", None, None))


@pytest.fixture(scope="module")
def pair(vp, tmp_path_factory) -> dict[str, str]:
    """What single jobs make of four generations of two players."""
    return _by_single_jobs(vp, tmp_path_factory.mktemp("pair") / "w", 4)


@pytest.mark.slow
def test_a_block_of_four_whose_players_load_ahead(vp, single, tmp_path):
    w = _made(_line(vp, tmp_path / "w", 4, 4, compiled=True, ahead={}), [0])
    assert _loaded_ahead(w) == [0, 4, 4, 4]
    assert w.bits() == single
    filled = [read(d / "collect/stats.json").get("forward_fill") is not None for d in w.generations()]
    assert filled == [True, False, False, False]


@pytest.mark.slow
@pytest.mark.parametrize(("kills", "loaded"), [(WAITING, [0, 0, 0, 0]), (LOADING, [0, 0, 0, 2]), (BESIDE, [0, 0, 0, 0])])
def test_players_that_load_ahead_and_a_loss_at_every_stage(vp, pair, tmp_path, kills, loaded):
    """How the network runs makes no difference to who ends whom: with the loaded net."""
    w = _line(vp, tmp_path / "w", 4, 4, tuple(x[:3] for x in kills), two=True, ahead={g - 1: "loading" for moment, g, *_ in kills if moment == "loading"})
    _made(w, [*(code for *_, code, _record in kills if code is not None), 0])
    assert [len(x) > 0 for x in w.killed()] == [True] * len(kills)
    assert w.broken_off() == [(w.base + record[0], record[1]) for *_, record in kills if record is not None]
    assert _loaded_ahead(w) == loaded
    assert w.bits() == pair


@pytest.mark.slow
def test_a_hold_and_a_pause_while_players_wait(vp, pair, tmp_path):
    """A hold ends them at once, and lets the generation before them come to its end. A pause ends both."""
    w = _line(vp, tmp_path / "w", 4, 4, two=True, ahead={})
    marker, held = w.run.parent / "TB-HOLD", w.met(f"{w.base + 2}-held")
    w.has(meets={**read(w.file)["meets"], str(w.base + 1): held.name.removeprefix("met-")})  # the first learn step waits for this test

    def waiting(g: int) -> list[int]:
        """The job of the ``g``th generation, which waits, and its players."""
        w.until(lambda: w.met(f"{w.base + g}-waits").exists(), run)
        return list(read(w.met(f"{w.base + g}-waits")))

    run = w.begins("run")
    pids = waiting(2)
    assert len(pids) == 3
    assert set(pids) <= set(bt.left(w.run))
    marker.touch()
    w.until(lambda: not set(pids) & set(bt.left(w.run)), run)
    assert not (w.folder(1) / "phase.json").exists()
    held.touch()
    w.until(lambda: "the block is over after 1 of at most 4 generations: TB-HOLD lies beside the run" in w.said, run)
    assert (w.folder(1) / "phase.json").exists()
    w.until(lambda: not bt.left(w.run), run)  # the reason is said before anything is ended
    marker.unlink()
    assert len(waiting(3)) == 3
    (w.run / "PAUSE").touch()
    assert w.waits(run) == EXIT_PAUSED
    assert not bt.left(w.run)
    (w.run / "PAUSE").unlink()
    assert w.resumes() == 0
    assert _loaded_ahead(w)[0] == 0
    assert w.verified()["seal"]
    assert w.bits() == pair
