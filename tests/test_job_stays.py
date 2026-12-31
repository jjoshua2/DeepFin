"""One job that makes a whole block and keeps its players (``block.stays``), with the real supervisor, conductor and job as processes (tests/block_tiny.py): the bits that a job
for each generation makes, also after the loss of any process at any stage. The slow part, which no default run holds, makes four generations and uses the net that torch compiles:

    python -m pytest -m slow tests/test_job_stays.py
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.simple_rl import phase_stamps
from scripts import run_block, run_control
from scripts.tied_prepare import read
from scripts.vm_control import EXIT_PAUSED
from tests import block_tiny as bt
from tests.test_run_block_line import LOST, _made
from tests.test_run_block_line import vp as vp
from tests.test_run_older_net import _control, _early, _ledgers, _lost, _nets, _older


def _stays(vp: SimpleNamespace, at: Path, n: int, order: str = "at_seal", **more: Any) -> bt.World:
    return _older(vp, at, n, trainer_first=True, beside=True, holds=True, stays=order, **more)


def _bits(w: bt.World) -> dict[str, str]:
    """All but what says how the players came to rest or ended, which the control has not."""
    return {k: x for k, x in w.bits().items() if not k.endswith((run_block.PLAYERS_IDLE, run_block.PLAYERS_ENDED))}


def _log(w: bt.World, k: int) -> str:
    """Of the ``k``th sealed generation."""
    return (w.run / f"jobs/{[j for j in w.jobs() if j['code'] == 0 or j['recovered']][k]['name']}.log").read_text()


def _places(w: bt.World) -> list[tuple[int, int, int | None]]:
    """Of every sealed generation: the block's first one, the place in the block, and which generation of its players it was."""
    sealed = [j for j in w.jobs() if j["code"] == 0 or j["recovered"]]
    return [(int(j["block"]["first"].partition("-")[2]) - w.base, j["block"]["index"], read(d / "collect/stats.json").get("stays", {}).get("plays"))
            for d, j in zip(w.generations(), sealed, strict=True)]


def _cuts(w: bt.World) -> list[tuple[int, str]]:
    """The generations that began a block because the one before had ended early, or that had no players who stay, and why."""
    return [(int(x["name"].partition("_")[0].partition("-")[2]) - w.base, x.get("cut") or x["no_players"]) for x in read(w.run / "end.json")["cut_short"]]


def _said(w: bt.World, k: int, phase: str) -> phase_stamps.Stamp:
    """The first stamp of this phase in the log of the ``k``th sealed generation."""
    return next(s for x in _log(w, k).splitlines() if (s := phase_stamps.parse_line(x)) is not None and s.phase == phase)


@pytest.fixture(scope="module")
def control(vp, tmp_path_factory) -> dict[str, str]:
    return _control(vp, tmp_path_factory.mktemp("control") / "w", 3)


@pytest.mark.parametrize("order", run_block.STAYS)
def test_one_job_makes_the_bits_that_a_job_for_each_generation_makes(vp, control, tmp_path, order):
    """The second play begins after the first trainer's first update. The third begins at the seal, before the second trainer is made, or again after its first update."""
    w = _made(_stays(vp, tmp_path / "w", 3, order), [0])
    assert _bits(w) == control
    _nets(w)
    assert _places(w) == [(1, 0, 1), (1, 1, 2), (1, 2, 3)]
    assert (_early(w), _lost(w), _cuts(w)) == ([False, True, True], [], [])
    assert w.verified()["cut_short"] == {"times": 0, "why": {}}
    assert _ledgers(w) == ["counted", "carried", "carried"]
    assert [j["players_ahead"] for j in w.jobs()] == [2, 2, 2]
    assert len({_said(w, k, "receipt_written").pid for k in range(3)}) == 1
    # The job says it itself, by one clock and in one thread: when its players had been given the next generation.
    began = {g: w.met(f"{w.base + g}-plays").stat().st_mtime_ns for g in (2, 3)}
    assert _said(w, 0, "updates_started").wall_ns < began[2] < _said(w, 0, "first_update").wall_ns
    before, after = ("collect_sealed", "trainer_build_started") if order == "at_seal" else ("updates_started", "first_update")
    assert _said(w, 1, before).wall_ns < began[3] < _said(w, 1, after).wall_ns
    held = [read(d / "train/metrics.json")["summary"]["trainer_holds"] for d in w.generations()]
    assert [x.get("asked_in_step") for x in held] == [None, *[{"card": 0, "pinned": 0}] * 2]
    for k, d in enumerate(w.generations()):
        assert json.loads(next(x for x in _log(w, k).splitlines() if x.startswith("RUN_HELD ")).partition(" ")[2])["anon_mib"] > 0
        idle = read(d / "collect" / run_block.PLAYERS_IDLE)["idle"]
        assert [x["plays"] for x in idle.values()] == [k + 1] * 2


@pytest.mark.parametrize("more", [{"drop": True}, {"drop": True, "cache": 4096}], ids=["what nothing reads is left out", "and answers of the net are kept"])
def test_a_shorter_play_makes_the_same_games_rows_and_nets(vp, control, tmp_path, more):
    """By a table that asks for it, through the claim, the job, the audit and the recount. Only the reports differ, which name the settings and what was counted."""
    w = _made(_stays(vp, tmp_path / "w", 3, **more), [0])
    made = _bits(w)
    assert made.keys() == control.keys()
    other = {k.partition("/")[2] for k in made if made[k] != control[k]}
    assert "collect/stats.json" in other
    if "cache" not in more:  # a leaf that is answered from the cache makes its batch smaller, and with the size of a batch the last bits of its answers may change
        assert all(k.endswith(".json") for k in other), other
    assert _places(w) == [(1, 0, 1), (1, 1, 2), (1, 2, 3)]
    for d in w.generations():
        stats = read(d / "collect/stats.json")
        assert stats["unread_dropped"]["plies"] > 0
        assert (stats["leaf_cache"]["hits"] > 0) is ("cache" in more)


def test_players_that_are_lost_beside_the_trainer_or_at_the_turn_are_replaced_by_new_ones(vp, control, tmp_path):
    """The generation that learns is made. The next one begins a block, and says why. The supervisor stops for neither."""
    w = _stays(vp, tmp_path / "w", 3, kills=(("early game", 2, "player"), ("asked", 3, "player")))
    _made(w, [0])
    assert [len(x) for x in w.killed()] == [1, 1]
    assert _bits(w) == control
    assert _places(w) == [(1, 0, 1), (2, 0, 1), (3, 0, 1)]
    assert [g for g, _ in _cuts(w)] == [2, 3]
    assert all("collect process(es) ended while they" in why for _, why in _cuts(w)), _cuts(w)
    assert _lost(w) == [(2, 0, False), (3, 0, False)]
    assert w.verified()["cut_short"]["times"] == 2


@pytest.mark.parametrize("who", ["job", "conductor", "all"])
def test_a_loss_between_the_turn_and_the_gate_is_a_pause(vp, control, tmp_path, who):
    """The players have moved already, and the gate has not let the job in for this generation. No move may stand in its log then as if it had: a log with moves and without an admission is
    a loss that no resume takes."""
    w = _stays(vp, tmp_path / "w", 3, kills=(("told", 3, who),))
    assert w.to_its_end() == [LOST if who == "all" else EXIT_PAUSED, 0], w.said[-4000:]
    assert [len(x) > 0 for x in w.killed()] == [True]
    assert w.verified()["seal"]
    assert _bits(w) == control
    assert _places(w) == [(1, 0, 1), (1, 1, 2), (3, 0, 1)]
    assert w.broken_off() == ([] if who == "all" else [(w.base + 3, run_control.NOT_PLAYED)])


def test_players_that_were_told_another_plan_are_not_gone_on_with(vp, control, tmp_path):
    """At the turn the job draws the generation anew, and says what differs. New players make it."""
    w = _stays(vp, tmp_path / "w", 3)
    w.has(other_plan=w.base + 3)
    _made(w, [0])
    assert _bits(w) == control
    assert _cuts(w) == [(3, "it was played by another plan than the one at its turn, which differs in plan.opening_cursor_before")]


def test_a_hold_and_a_pause_during_the_play_beside_the_trainer(vp, control, tmp_path):
    """A hold ends the players at once, and the trainer comes to its end. A pause ends all of them, and the resume begins a block."""
    w = _stays(vp, tmp_path / "w", 3)
    marker, waits = w.run.parent / "TB-HOLD", {str(w.base + g): f"{w.base + g}-held" for g in (1, 2)}
    w.has(meets=waits)  # each learn step waits for this test after its last update

    def playing(g: int) -> tuple[int, set[int]]:
        """The job, and its players, which play the ``g``th generation before its turn."""
        w.until(lambda: w.met(f"{w.base + g}-early game").exists(), run)
        job, *players = read(w.met(f"{w.base + g}-early game"))
        assert {job, *players} <= set(bt.left(w.run))
        return job, set(players)

    run = w.begins("run")
    job, players = playing(2)
    marker.touch()
    w.until(lambda: not players & set(bt.left(w.run)), run)
    assert job in bt.left(w.run)
    assert not (w.folder(1) / "phase.json").exists()
    w.met(f"{w.base + 1}-held").touch()
    w.until(lambda: "the block is over after 1 of at most 3 generations: TB-HOLD lies beside the run" in w.said, run)
    assert (w.folder(1) / "phase.json").exists()
    w.until(lambda: not bt.left(w.run), run)  # the reason is said before anything is ended
    marker.unlink()
    playing(3)
    (w.run / "PAUSE").touch()
    assert w.waits(run) == EXIT_PAUSED
    assert not bt.left(w.run)
    (w.run / "PAUSE").unlink()
    w.has(meets={})
    assert w.resumes() == 0
    assert w.verified()["seal"]
    assert _bits(w) == control
    assert _cuts(w) == [(2, "TB-HOLD lies beside the run")]
    assert _places(w) == [(1, 0, 1), (2, 0, 1), (2, 1, 2)]
    assert [x[:2] for x in _lost(w)] == [(2, 0), (3, 0)]


# ── Four generations ───────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def four(vp, tmp_path_factory) -> dict[str, str]:
    return _control(vp, tmp_path_factory.mktemp("four") / "w", 4)


# (moment, generation, who is lost, the exit code of the supervisor's command or None when it goes on, the generation of the job record that says why, and its word)
Loss = tuple[str, int, str, int | None, tuple[int, str] | None]
JOB: tuple[Loss, ...] = (
    ("loading", 1, "job", EXIT_PAUSED, (1, run_control.NOT_PLAYED)), ("early game", 2, "job", EXIT_PAUSED, (1, "failed")), ("asked", 3, "job", None, None), ("unmarked", 4, "job", EXIT_PAUSED, (4, "failed")))
JOB_LATER: tuple[Loss, ...] = (("told", 2, "job", EXIT_PAUSED, (2, run_control.NOT_PLAYED)), ("let in", 4, "job", EXIT_PAUSED, (4, "failed")))
CONDUCTOR_LATER: tuple[Loss, ...] = (("told", 2, "conductor", EXIT_PAUSED, (2, run_control.NOT_PLAYED)), ("let in", 4, "conductor", EXIT_PAUSED, (4, run_control.NOT_PLAYED)))
CONDUCTOR: tuple[Loss, ...] = (
    ("gate", 1, "conductor", EXIT_PAUSED, (1, run_control.NOT_PLAYED)), ("receipt_written", 1, "conductor", None, (1, run_control.CONDUCTOR)), ("asked", 3, "conductor", None, None),
    ("early game", 4, "conductor", EXIT_PAUSED, (3, "failed")), ("unmarked", 4, "conductor", EXIT_PAUSED, (4, "failed")))
SUPERVISOR: tuple[Loss, ...] = (
    ("in play", 1, "supervisor", LOST, None), ("early game", 2, "supervisor", LOST, None), ("recorded", 2, "supervisor", LOST, None), ("asked", 4, "supervisor", LOST, None))
SUPERVISOR_LATER: tuple[Loss, ...] = (("told", 2, "supervisor", LOST, None), ("let in", 4, "supervisor", LOST, None))
ALL: tuple[Loss, ...] = (
    ("early game", 2, "all", LOST, None), ("receipt_written", 2, "all", LOST, None), ("unmarked", 4, "all", LOST, None), ("last_update", 4, "all", LOST, None))
ALL_LATER: tuple[Loss, ...] = (("told", 2, "all", LOST, None), ("let in", 4, "all", LOST, None))
PLAYER_LATER: tuple[Loss, ...] = (("told", 2, "player", EXIT_PAUSED, (2, "failed")), ("let in", 4, "player", EXIT_PAUSED, (4, "failed")))
PLAYER: tuple[Loss, ...] = (
    ("loading", 1, "player", None, None), ("in play", 2, "player", EXIT_PAUSED, (2, "failed")), ("unmarked", 3, "player", EXIT_PAUSED, (3, "failed")), ("plays", 4, "player", None, None))


@pytest.mark.slow
@pytest.mark.parametrize("kills", [JOB, CONDUCTOR, SUPERVISOR, ALL, PLAYER, JOB_LATER, CONDUCTOR_LATER, SUPERVISOR_LATER, ALL_LATER, PLAYER_LATER],
                         ids=[f"{who}{later}" for later in ("", ", at its turn") for who in ("job", "conductor", "supervisor", "all", "player")])
def test_a_loss_at_every_stage(vp, four, tmp_path, kills):
    w = _stays(vp, tmp_path / "w", 4, kills=tuple(x[:3] for x in kills))
    codes = w.to_its_end()
    print(json.dumps({"codes": codes, "broken off": w.broken_off(), "places": _places(w), "cuts": _cuts(w), "lost": _lost(w)}))
    assert codes == [*(code for *_, code, _record in kills if code is not None), 0], w.said[-4000:]
    assert w.verified()["seal"]
    assert [len(x) > 0 for x in w.killed()] == [True] * len(kills)
    assert w.broken_off() == [(w.base + record[0], record[1]) for *_, record in kills if record is not None]
    assert _bits(w) == four


@pytest.mark.slow
@pytest.mark.parametrize("order", run_block.STAYS)
def test_four_generations_with_the_compiled_net(vp, tmp_path, order):
    """The first generation of a new set of programs has players of its own, which make them. Then the players that stay load them, and change the net in them in place."""
    control = _control(vp, tmp_path / "c", 4, compiled=True, helpers=False)
    w = _made(_stays(vp, tmp_path / "w", 4, order, compiled=True, helpers=False), [0])
    assert _bits(w) == control
    assert _places(w) == [(1, 0, None), *((2, k, k + 1) for k in range(3))]
    (g, why), again = _cuts(w)
    assert (g, why) == (1, "the compiled programs are due to be made anew: there was none")
    assert again == (2, f"no players that stay: {why}")
