"""Commands must not reuse a live worker; ponderhit starts the real clock."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any, cast
from unittest.mock import MagicMock

import chess
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.position import Position
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import (
    CmdGo, CmdPonderHit, CmdPosition, CmdQuit, CmdSetOption, CmdStop,
    CmdUciNewGame, GoArgs,
)
from chess_anti_engine.uci.search import SearchResult
from tests.uci_println_capture import capture_into
from tests.position_as_board import board_of

# #1794: close the engine objects each test builds (tests/_thread_owners.py).
pytestmark = pytest.mark.usefixtures("close_thread_owners")


def _result(root: Position | chess.Board) -> SearchResult:
    # The search root is a `Position` (#1831 slice 7), whose `legal_moves` is a
    # method: read it as a board, or every mocked search raises and the engine
    # answers with its fallback move instead of this result.
    move = next(iter(board_of(root).legal_moves)).uci()
    return SearchResult(move, None, 1, (move,), 0)


@pytest.fixture
def held_engine(monkeypatch):
    monkeypatch.setattr("chess_anti_engine.uci.engine._JOIN_TIMEOUT_S", 0.005)
    entered, release = threading.Event(), threading.Event()
    worker = MagicMock()
    threads: list[threading.Thread] = []

    def run(board, **_kwargs):
        threads.append(threading.current_thread())
        entered.set()
        assert release.wait(2), "test did not release its held worker"
        return _result(board)

    worker.run.side_effect = run
    worker.advance_root.return_value = True
    engine = Engine(worker, options=EngineOptions(hash_mb=1024))
    engine.dispatch(CmdGo(GoArgs(nodes=1)))
    assert entered.wait(1)
    worker.reset_tree.reset_mock()
    worker.advance_root.reset_mock()
    worker.set_max_tree_mb.reset_mock()
    try:
        yield engine, worker, release, threads
    finally:
        release.set()
        for thread in threads:
            thread.join(2)
            assert not thread.is_alive()


@pytest.mark.parametrize("command", ["position", "newgame", "setoption", "go"])
def test_timeout_rejects_mutation_and_second_run_until_quiescent(held_engine, command, capsys):
    engine, worker, release, threads = held_engine
    cmd = {
        "position": CmdPosition(None, ("e2e4",)),
        "newgame": CmdUciNewGame(),
        "setoption": CmdSetOption("Hash", "2048"),
        "go": CmdGo(GoArgs(nodes=1)),
    }[command]
    old_thread, old_stop = engine._search_thread, engine._stop_event
    old_fen, old_gen = board_of(engine._position).fen(), engine._search_gen
    engine.dispatch(cmd)
    if command == "position":
        # `position` records the board and never waits on or touches the worker.
        assert engine._search_thread is old_thread
        assert engine._stop_event is old_stop
        assert engine._search_gen == old_gen
        assert board_of(engine._position).peek().uci() == "e2e4"
        assert "rejected" not in capsys.readouterr().out
    else:
        # The held search missed its stop: parked ONCE as an orphan (still
        # owning the worker), its late result silenced by a new generation.
        assert engine._search_gen > old_gen
        assert engine._orphan_threads == [old_thread]
    if command == "go":
        # A rejected go is still answered exactly once, from a reply thread;
        # the busy worker's evaluator is not touched.
        reply = engine._search_thread
        assert reply is not None
        assert reply is not old_thread
        reply.join(2)
        worker.fresh_root_policy_bestmove.assert_not_called()
        out = capsys.readouterr().out
        assert "rejected" in out
        assert len([ln for ln in out.splitlines() if ln.startswith("bestmove ")]) == 1
    elif command != "position":
        assert engine._search_thread is None
    if command not in ("position", "newgame"):
        assert board_of(engine._position).fen() == old_fen
    assert worker.run.call_count == 1
    worker.reset_tree.assert_not_called()
    worker.advance_root.assert_not_called()
    worker.set_max_tree_mb.assert_not_called()
    assert engine._options.hash_mb == 1024
    if command in ("setoption",):
        assert "rejected" in capsys.readouterr().out
    if command == "newgame":
        assert engine._force_tree_reset is True  # tree reset deferred to a free go
        assert "tree reset deferred" in capsys.readouterr().out
    release.set()
    threads[0].join(2)
    held_out = capsys.readouterr().out
    if command != "position":
        # The held search finished under a stale generation: it must not answer.
        assert "bestmove" not in held_out
    engine.dispatch(cmd)
    if command == "position":
        assert board_of(engine._position).peek().uci() == "e2e4"
    elif command == "newgame":
        worker.reset_tree.assert_called_once()
    elif command == "setoption":
        assert engine._options.hash_mb == 2048
    else:
        thread = engine._search_thread
        assert thread is not None
        thread.join(2)
        assert not thread.is_alive()
        assert worker.run.call_count == 2


def test_close_refuses_live_worker_and_quit_is_terminal(held_engine, capsys):
    engine, worker, release, threads = held_engine
    engine.dispatch(CmdQuit())
    assert engine.quit_requested
    with pytest.raises(TimeoutError):
        engine.close()
    worker.close.assert_not_called()
    engine.dispatch(CmdGo(GoArgs(nodes=1)))
    assert worker.run.call_count == 1
    release.set()
    threads[0].join(2)
    assert "bestmove " not in capsys.readouterr().out
    engine.close()
    engine.close()
    worker.close.assert_called_once()


class _HeldTimer:
    """A `threading.Timer` that records how the engine uses it and never fires.

    The engine arms one for a real phase with ``deadline.remaining_ms()``; under
    `_ponder_engine`'s fake clock that is ~29 ms of *wall* time, so a real timer
    set the phase's stop event whenever the search thread was descheduled that
    long between arming and cancelling it (1 run in 5 on one contended core)."""

    def __init__(self, interval: float, function: Callable[[], object]) -> None:
        self.interval, self.function = interval, function
        self.name, self.daemon = "", False
        self.started = self.cancelled = self.joined = False

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True

    def join(self, timeout: float | None = None) -> None:
        del timeout
        self.joined = True


class _HeldTimers:
    """engine.py's `threading`, with `Timer` replaced by `_HeldTimer` (each one kept in ``armed``)."""

    def __init__(self) -> None:
        self.armed: list[_HeldTimer] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(threading, name)

    def Timer(self, interval: float, function: Callable[[], object]) -> _HeldTimer:
        timer = _HeldTimer(interval, function)
        self.armed.append(timer)
        return timer


def _ponder_engine(monkeypatch, *, advance_ms=0):
    monkeypatch.setattr("chess_anti_engine.uci.engine._JOIN_TIMEOUT_S", 0.005)
    now = [100.0]
    monkeypatch.setattr("chess_anti_engine.uci.engine.time.monotonic", lambda: now[0])
    timers = _HeldTimers()
    monkeypatch.setattr(engine_module, "threading", timers)
    entered, release = threading.Event(), threading.Event()
    worker = MagicMock()
    calls: list[dict[str, Any]] = []

    def run(board, **kwargs):
        calls.append({"board": board.copy(), **kwargs})
        if len(calls) == 1:
            entered.set()
            assert release.wait(2)
        return _result(board)

    def advance(_board, _moves):
        now[0] += advance_ms / 1000
        return True

    worker.run.side_effect = run
    worker.advance_root.side_effect = advance
    worker.root_policy_bestmove.return_value = None
    engine = Engine(worker, options=EngineOptions(move_overhead_ms=0))
    # These tests step a fake clock past the deadline while the worker is held
    # at a gate: to the deadline watchdog that is a stall, and it would answer
    # before the search reaches the path under test. The watchdog's ponderhit
    # behaviour is tested in tests/test_uci_deadline_watchdog.py.
    monkeypatch.setattr(engine._watchdog, "arm", lambda _entry: None)
    engine.dispatch(CmdPosition(None, ("e2e4", "e7e5")))
    # movetime 128 with no overhead: a 100 ms real deadline (capped 8 + 20 ms
    # before the watchdog's last moment; see `_fit_movetime_limits`).
    engine.dispatch(CmdGo(GoArgs(ponder=True, movetime_ms=128)))
    assert entered.wait(1)
    assert engine._pending_real_limits is not None
    worker.advance_root.reset_mock()
    return engine, worker, now, release, calls, timers


def _join(engine, release):
    release.set()
    threads = [t for t in (engine._search_thread, *engine._orphan_threads) if t is not None]
    assert threads
    for thread in threads:
        thread.join(2)
        assert not thread.is_alive()


def test_ponderhit_charges_drain_and_advance_time_from_first_hit(monkeypatch):
    engine, _worker, now, release, calls, timers = _ponder_engine(monkeypatch, advance_ms=30)
    try:
        engine.dispatch(CmdPonderHit())
        now[0] += 0.01
        engine.dispatch(CmdPonderHit())  # Repeated hit must not restart the clock.
        now[0] += 0.03
    finally:
        _join(engine, release)
    assert len(calls) == 2
    deadline = calls[1]["deadline"]
    assert 28 <= deadline.remaining_ms() <= 30
    assert 69 <= deadline.elapsed_ms() <= 71
    assert not calls[1]["stop_event"].is_set()
    assert calls[1]["board"].turn == chess.WHITE
    # The real phase armed one deadline timer for what was left of its clock,
    # bound to its own stop event, and cancelled and joined it when it ended.
    [timer] = timers.armed
    assert 0.028 <= timer.interval <= 0.030
    assert timer.function == calls[1]["stop_event"].set
    assert (timer.started, timer.cancelled, timer.joined) == (True, True, True)


@pytest.mark.parametrize("reason", ["stop", "deadline"])
def test_ponder_transition_does_not_start_real_search_when_cancelled_or_expired(monkeypatch, reason, capsys):
    engine, worker, now, release, calls, timers = _ponder_engine(monkeypatch)
    try:
        engine.dispatch(CmdPonderHit())
        if reason == "stop":
            engine.dispatch(CmdStop())
        else:
            now[0] += 0.15
    finally:
        _join(engine, release)
    assert len(calls) == 1
    assert timers.armed == []   # no real phase, so no deadline timer
    worker.advance_root.assert_not_called()
    output = capsys.readouterr().out
    real_board = chess.Board()
    real_board.push_uci("e2e4")
    real_board.push_uci("e7e5")
    bestmoves = [line.split()[1] for line in output.splitlines() if line.startswith("bestmove ")]
    assert len(bestmoves) == 1
    assert chess.Move.from_uci(bestmoves[0]) in real_board.legal_moves
    if reason == "stop":
        # The 5 ms join parks the search and the fallback answers the go; the
        # orphan's later transition line would land after that answer, so it
        # is silenced (a parked search prints nothing).
        assert "ponder_transition_" not in output
    else:
        assert "ponder_transition_" in output


def test_stop_during_root_advance_survives_phase_event_replacement(monkeypatch):
    engine, worker, _now, release, calls, _timers = _ponder_engine(monkeypatch)
    advancing, finish_advance = threading.Event(), threading.Event()

    def advance(_board, _moves):
        advancing.set()
        assert finish_advance.wait(2)
        return True

    worker.advance_root.side_effect = advance
    try:
        engine.dispatch(CmdPonderHit())
        release.set()
        assert advancing.wait(1)
        engine.dispatch(CmdStop())
    finally:
        finish_advance.set()
        _join(engine, release)
    assert len(calls) == 1


def test_root_advance_can_exhaust_ponderhit_budget(monkeypatch, capsys):
    engine, worker, _now, release, calls, _timers = _ponder_engine(monkeypatch, advance_ms=150)
    engine.dispatch(CmdPonderHit())
    _join(engine, release)
    assert len(calls) == 1
    worker.advance_root.assert_called_once()
    assert "ponder_transition_deadline" in capsys.readouterr().out


def test_main_reports_shutdown_failure_without_claiming_success(monkeypatch, capsys):
    from types import SimpleNamespace
    from chess_anti_engine.uci import __main__ as main
    from chess_anti_engine.uci.engine import SearchNotQuiescent

    engine = Engine(MagicMock())
    monkeypatch.setattr(engine, "warmup_search", lambda: None)
    close = MagicMock(side_effect=SearchNotQuiescent("held worker"))
    monkeypatch.setattr(engine, "close", close)
    monkeypatch.setattr(main, "_load_models", lambda *_a, **_kw: [SimpleNamespace()])
    monkeypatch.setattr(main, "_make_evaluator_factory", lambda *_a, **_kw: lambda *_a, **_kw: None)
    monkeypatch.setattr(main, "_build_engine", lambda **_kw: engine)
    monkeypatch.setattr(main.sys, "argv", ["deepfin", "--checkpoint", "fake.pt", "--device", "cpu"])
    monkeypatch.setattr(main.sys, "stdin", iter(["isready\n", "quit\n"]))
    assert main.main() == 1
    assert engine.quit_requested
    assert "engine shutdown failed" in capsys.readouterr().out
    close.assert_called_once()


@pytest.mark.parametrize("warmup_failure", [False, True])
def test_quit_during_actual_warmup_keeps_builder_ownership_until_drain(monkeypatch, warmup_failure):
    from types import SimpleNamespace
    from chess_anti_engine.uci import __main__ as main

    entered, release, built, closed = [threading.Event() for _ in range(4)]
    worker = MagicMock()
    worker._chunk_sims = 1
    worker._pucv_pool = worker._rpg_pool = None
    closed_while_running = []
    build_threads: list[threading.Thread] = []

    def run(board, **_kwargs):
        build_threads.append(threading.current_thread())
        entered.set()
        assert release.wait(2)
        return _result(board)

    def close():
        closed_while_running.append(not release.is_set())
        closed.set()

    worker.run.side_effect, worker.close.side_effect = run, close
    engine = Engine(worker)
    original_warmup = engine.warmup_search

    def warmup():
        try:
            original_warmup()
            if warmup_failure:
                raise RuntimeError("warmup failed after drain")
        finally:
            built.set()

    def stdin():
        assert entered.wait(2)
        yield "quit\n"

    monkeypatch.setattr(engine, "warmup_search", warmup)
    monkeypatch.setattr(main, "_load_models", lambda *_a, **_kw: [SimpleNamespace()])
    monkeypatch.setattr(main, "_make_evaluator_factory", lambda *_a, **_kw: lambda *_a, **_kw: None)
    monkeypatch.setattr(main, "_build_engine", lambda **_kw: engine)
    monkeypatch.setattr(main.sys, "argv", ["deepfin", "--checkpoint", "fake.pt", "--device", "cpu"])
    monkeypatch.setattr(main.sys, "stdin", stdin())
    # The builder is held inside warmup past main's bounded join, so main takes
    # its hard-exit path; record it instead of letting it end pytest.
    hard_exits: list[int] = []
    monkeypatch.setattr(main, "_BUILDER_JOIN_TIMEOUT_S", 0.0)
    monkeypatch.setattr(main, "_hard_exit", hard_exits.append)
    try:
        assert main.main() == 0
        assert hard_exits == [0]
        worker.close.assert_not_called()
    finally:
        release.set()
        assert built.wait(2)
        assert closed.wait(2)
        build_threads[0].join(2)
        assert not build_threads[0].is_alive()
    assert closed_while_running == [False]
    assert engine._closed
    worker.close.assert_called_once()


def test_repeated_ponderhit_cannot_signal_the_replacement_cancel_event(monkeypatch):
    engine, worker, _now, release, calls, _timers = _ponder_engine(monkeypatch)
    advancing, finish_advance = threading.Event(), threading.Event()

    def advance(_board, _moves):
        advancing.set()
        assert finish_advance.wait(2)
        return True

    engine.dispatch(CmdPonderHit())
    worker.advance_root.side_effect = advance
    original = engine._ponderhit_event

    class HandoffEvent:
        def is_set(self):
            return original.is_set()

        def clear(self):
            original.clear()

        def set(self):
            original.set()
            release.set()
            assert advancing.wait(2)

    engine._ponderhit_event = cast(threading.Event, cast(object, HandoffEvent()))
    try:
        engine.dispatch(CmdPonderHit())
        assert not engine._cancel_event.is_set()
    finally:
        finish_advance.set()
        _join(engine, release)
    assert len(calls) == 2


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("fen", [None, "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1"])
def test_bare_position_ponderhit_releases_and_searches_same_real_board(monkeypatch, fen, held):
    lines = []
    monkeypatch.setattr("chess_anti_engine.uci.engine._println", capture_into(lines))
    entered = threading.Event()
    calls = []
    released = []  # held: (whether ponderhit set the ponder phase's stop event, when the wait returned)
    worker = MagicMock()
    worker.advance_root.return_value = True

    def run(board, **kwargs):
        calls.append({"board": board.copy(), **kwargs})
        if len(calls) == 1:
            entered.set()
            if held:
                released.append((kwargs["stop_event"].wait(5), time.monotonic()))
        return _result(board)

    worker.run.side_effect = run
    engine = Engine(worker, options=EngineOptions(move_overhead_ms=0))
    engine.dispatch(CmdPosition(fen, ()))
    engine.dispatch(CmdGo(GoArgs(ponder=True, movetime_ms=5000)))
    assert entered.wait(1)
    thread = engine._search_thread
    assert thread is not None
    try:
        hit_at = time.monotonic()
        engine.dispatch(CmdPonderHit())
        # Bounded by the condition, not by a tight clock: the go ends once its
        # real phase has answered (a 0.2 s join here failed on a loaded CI
        # runner). A ponderhit that does not release a held ponder phase leaves
        # it waiting the full 5 s, seen in ``released``; one that releases it
        # only seconds later fails the generous latency bound below.
        thread.join(30)
        assert not thread.is_alive()
        assert [ok for ok, _at in released] == ([True] if held else [])
        assert all(at - hit_at < 2.0 for _ok, at in released), [at - hit_at for _ok, at in released]
        assert len(calls) == 2
        expected = chess.Board(fen) if fen is not None else chess.Board()
        assert calls[1]["board"].fen() == expected.fen()
        assert calls[0]["deadline"].remaining_ms() is None
        assert calls[1]["deadline"].remaining_ms() is not None
        assert not calls[1]["stop_event"].is_set()
        assert len([v for v in lines if v.startswith("bestmove ")]) == 1
        # Both phases searched: neither raised into the fallback move.
        assert not [v for v in lines if "search error" in v or "bestmove_fallback_used" in v], lines
    finally:
        engine.dispatch(CmdStop())
        thread.join(2)
        assert not thread.is_alive()
