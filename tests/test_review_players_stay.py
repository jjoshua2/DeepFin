"""Side branch only: what a reviewer asked of the players that stay, beside the tests of the change. Each prints what it saw; a failure is an answer, too."""
from __future__ import annotations

import os
import signal
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.simple_rl import collect, players_ahead
from chess_anti_engine.simple_rl import compiled_forward as cf
from chess_anti_engine.simple_rl.common import stage_done
from chess_anti_engine.simple_rl.players_ahead import Crew
from tests import test_players_stay as t
from tests.test_players_stay import before as before
from tests.test_players_stay import fresh as fresh
from tests.test_players_stay import sealed as sealed

REAL_MAIN = players_ahead._main
GO = "go"


def _status(pid: int, key: str) -> int:
    return int(next(x for x in Path(f"/proc/{pid}/status").read_text().splitlines() if x.startswith(key + ":")).split()[1])


def _children(pid: int) -> int:
    return sum(len((p / "children").read_text().split()) for p in Path(f"/proc/{pid}/task").iterdir())


@pytest.mark.parametrize("sealed", cf.FORMS, indirect=True)
def test_threads_and_children_of_an_idle_player(before: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    at, seen = t._copy(before, tmp_path / "at"), []
    with t._crew(before, at) as crew:
        assert crew.unfit() is None
        for g in range(2, 8):
            t._collects(before, at, g, crew, beside=g % 2 == 0)
            seen.append([(_status(c.pid, "Threads"), _children(c.pid), len(os.listdir(f"/proc/{c.pid}/fd"))) for c in crew.children if c.pid])
    with capsys.disabled():
        print("\nSAW threads, children, files of each player after each generation:", seen)
    assert seen[1] == seen[-1]


@t.loaded_net
def test_given_at_its_turn_without_a_log_of_its_own(before: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Does ``plays`` refuse the log of the generation before, as ``begins`` does?"""
    at, log = t._copy(before, tmp_path / "at"), tmp_path / "2.log"
    log.touch()
    with t._crew(before, at) as crew:
        assert crew.unfit() is None
        crew.says(str(log))
        t._collects(before, at, 2, crew)
        was, refused = log.read_text(), None
        try:
            t._collects(before, at, 3, crew)
        except (RuntimeError, ValueError) as exc:
            refused = str(exc)
        more = log.read_text()[len(was):]
    with capsys.disabled():
        print("\nSAW refused:", refused, "| sealed:", stage_done(t._gen(at, 3)), "| of generation 3 in the log of generation 2:", more.count("generation=3"), "stamps")
    assert refused is not None


def _says_it_twice(spec: Any, link: Any, *a: Any) -> None:
    class Link:
        def send(self, word: Any) -> None:
            if "plays" in word:
                while not (Path(spec.run_dir) / GO).exists():
                    time.sleep(0.01)
            link.send(word)
            if "plays" in word and spec.proc == 1:
                link.send(word)

        def recv(self) -> Any:
            return link.recv()

        def close(self) -> None:
            link.close()

    REAL_MAIN(spec, Link(), *a)  # type: ignore[arg-type]


@t.loaded_net
def test_a_loss_that_a_look_has_seen_stays_one(before: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """``lost`` takes the word that is out of its turn off the link and says so once. ``looks`` asks it, and then lets ``gone`` ask again."""
    monkeypatch.setattr(players_ahead, "_main", _says_it_twice)
    at, raised = t._copy(before, tmp_path / "at"), None
    with t._crew(before, at) as crew:
        with collect.Leaving() as leaving:
            collect.collect_generation(**t._asks(before, at, 2), crew=crew, leaving=leaving)
            assert stage_done(t._gen(at, 2))
            (at / "run" / GO).touch()
            time.sleep(2)
            real, said = crew.lost, []
            monkeypatch.setattr(crew, "lost", lambda: said.append(real()) or said[-1])
            try:
                leaving.looks()
            except RuntimeError as exc:
                raised = str(exc)
    with capsys.disabled():
        print("\nSAW lost() say in turn:", said, "| raised:", raised, "| still sealed:", stage_done(t._gen(at, 2)), "| idle:", (t._gen(at, 2) / collect.PLAYERS_IDLE).exists())
    assert raised is not None


@t.loaded_net
def test_a_large_part_for_a_player_that_hangs(before: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """More than a pipe holds: does anybody wait for the player that does not read it, and is everything over in the end?"""
    monkeypatch.setattr(players_ahead, "SILENT_S", 6.0)
    at = t._copy(before, tmp_path / "at")
    with t._crew(before, at) as crew:
        assert crew.lost() is None
        t._collects(before, at, 2, crew)
        part = t._drawn(before, at, 3)
        part = replace(part, specs=[replace(s, pause_markers=tuple(f"/nowhere/{i:060d}" for i in range(4000))) for s in part.specs])
        child = crew.children[1]
        assert child.pid is not None
        os.kill(child.pid, signal.SIGSTOP)
        t0 = time.monotonic()
        crew.begins(part)
        gave, why = time.monotonic() - t0, None
        while (why := crew.lost()) is None and time.monotonic() - t0 < 60:
            time.sleep(0.1)
        found, t1 = time.monotonic() - t0, time.monotonic()
        crew.end()
        ended = time.monotonic() - t1
    with capsys.disabled():
        print(f"\nSAW given in {gave:.2f} s, lost after {found:.1f} s ({why}), ended in {ended:.1f} s, alive: {[c.is_alive() for c in crew.children]}")
    assert gave < 5
    assert why is not None
    assert ended < 15
    assert not any(c.is_alive() for c in crew.children)


@t.loaded_net
def test_a_healthy_player_is_not_taken_for_one_that_hangs(before: SimpleNamespace, fresh: dict[int, dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    """A play that lasts much longer than the limit, with turns all the time."""
    at = t._copy(before, tmp_path / "at")
    slow = SimpleNamespace(nets=before.nets, settings=replace(before.settings, sims=1500))
    with t._crew(slow, at) as crew:
        assert crew.lost() is None
        monkeypatch.setattr(players_ahead, "SILENT_S", 3.0)
        t0 = time.monotonic()
        stats = t._collects(slow, at, 2, crew)
    with capsys.disabled():
        print(f"\nSAW a play of {time.monotonic() - t0:.1f} s under a limit of 3 s: sealed {stage_done(t._gen(at, 2))}, {stats['games']} games")
    assert time.monotonic() - t0 > 6, "too short to say anything"


@t.loaded_net
def test_carried_games_leave_no_sign_of_life(before: SimpleNamespace, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Are carried games, which write no journal, refused to players that stay?"""
    with Crew.of(t._gen(before.root, 1), 1, before.nets[0], before.settings) as crew:
        specs = crew.specs
    refused = None
    try:
        Crew([replace(s, settings=replace(s.settings, carry_games=True)) for s in specs], stays=True).end()
    except ValueError as exc:
        refused = str(exc)
    with capsys.disabled():
        print("\nSAW refused:", refused)
    assert refused is not None
