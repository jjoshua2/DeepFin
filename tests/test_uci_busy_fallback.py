"""#1756: the busy-worker / failed-search fallback and what a go waits for.

- The fallback and the at-once gate are one function (`_unsearched_move`):
  mate in one -> tablebase -> tree -> previous tree -> root policy -> fresh
  eval -> first legal. The fallback's table probe is bounded, on at most one
  helper thread at a time, and safe beside a running search.
- A go whose worker is held only by something already answered (a search the
  watchdog answered, an orphan, an overrun fresh-eval helper) waits for it up
  to what is left of its deadline, so a following go is not answered busy
  first-legal merely because the previous one overran.
"""
from __future__ import annotations

import gc
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import pytest

from chess_anti_engine.position import Position, startpos
import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.uci.engine import Engine, EngineOptions, SearchNotQuiescent
from chess_anti_engine.uci.protocol import CmdGo, parse_command, stamp_received
from chess_anti_engine.uci.search import SearchResult
from chess_anti_engine.uci.search import _as_position
from tests.position_as_board import board_of
from tests.test_uci_time_forfeits import _mock_worker, _Out, _start_stuck_search
from tests.test_uci_time_forfeits import out as out  # the fixture

_FIXTURE = str(Path(__file__).resolve().parent / "fixtures" / "syzygy_3man")

# Each tier offers a different legal Black reply after 1. e4 and after
# 1. e4 e5 2. Nf3; a tier set to None has nothing to offer.
_TIER_MOVES = {"mate_in_one": "a7a6", "tablebase": "b8c6", "prev_tree": "c7c5",
               "root_policy": "d7d5"}
_READERS = {"mate_in_one": "mate_in_one_bestmove", "tablebase": "tablebase_root_bestmove",
            "prev_tree": "reply_book_bestmove", "root_policy": "root_policy_bestmove"}


def _go_cmd(text: str) -> CmdGo:
    cmd = parse_command(text)
    assert isinstance(cmd, CmdGo)
    return cmd


def _result(move: str) -> SearchResult:
    return SearchResult(move, None, 8, (move,), 0)


def _first_legal(root: Position) -> SearchResult:
    """A mocked search's answer: ``root``'s first legal move. (`Position.legal_moves`
    is a method: read as python-chess's attribute it raises, and the mocked
    search ends in the engine's fallback instead of returning.)"""
    return _result(next(iter(board_of(root).legal_moves)).uci())


def _after_first_answer(out: _Out) -> str:
    return out.text().split("\nbestmove ", 1)[1]


@pytest.mark.parametrize(("offered", "expect"), [
    (("mate_in_one", "tablebase", "prev_tree", "root_policy"), "mate_in_one"),
    (("tablebase", "prev_tree", "root_policy"), "tablebase"),
    (("tablebase", "root_policy"), "tablebase"),
    (("prev_tree", "root_policy"), "prev_tree"),
    (("root_policy",), "root_policy"),
    ((), "first_legal"),
])
def test_the_busy_worker_route_takes_the_first_tier_that_has_a_move(
    out: _Out, offered: tuple[str, ...], expect: str,
) -> None:
    """The issue's case: a stuck search still owns the worker when the next go
    arrives, so that go is answered from the busy-worker fallback. Its tiers
    are the at-once gate's order: a mate in one and the table come before the
    previous tree's choice and the cached prior (on main the fallback had no
    mate or table tier at all)."""
    release, entered = threading.Event(), threading.Event()

    def stuck_run(root: Position, **_kw: Any) -> SearchResult:
        entered.set()
        assert release.wait(20)
        return _first_legal(root)

    worker = _mock_worker()
    worker.run.side_effect = stuck_run
    for tier, name in _READERS.items():
        getattr(worker, name).return_value = _TIER_MOVES[tier] if tier in offered else None
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        _start_stuck_search(engine, entered, out)
        assert worker.run.call_count == 1
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5 g1f3"))
        engine.dispatch(parse_command("go movetime 100"))
        moves = out.wait_bestmoves(2)
        second = _after_first_answer(out)
        assert "search not started" in second, out.text()
        assert f"source={expect} " in second, out.text()
        if expect != "first_legal":
            assert moves[1] == _TIER_MOVES[expect]
    finally:
        release.set()
        engine.close()
    # The watchdog's answer and the busy one. The released search returned: one
    # that raises is counted a third time.
    assert engine.bestmove_fallback_used == 2, out.text()


@pytest.mark.parametrize("controlled", [False, True])
def test_stuck_worker_admission_does_not_race_a_host_pause(
    out: _Out, monkeypatch: pytest.MonkeyPatch, controlled: bool,
) -> None:
    """Inject the same 60 ms admission delay, without sleeping.

    A 100 ms go has a 70 ms search deadline at default overhead, and the
    queued-go gate needs 20 ms left. The real gate must answer at once when
    the command clock advances; the stuck-worker fixture must instead reach
    the worker and let the real watchdog answer. Neither changes the engine's
    production timing policy.
    """
    entered, release = threading.Event(), threading.Event()

    def stuck_run(root: Position, **_kw: Any) -> SearchResult:
        entered.set()
        assert release.wait(20)
        return _first_legal(root)

    worker = _mock_worker()
    worker.run.side_effect = stuck_run
    worker.root_policy_bestmove.return_value = _TIER_MOVES["root_policy"]
    offset = 0.0

    def delayed_clock() -> float:
        return time.monotonic() + offset

    engine = Engine(worker, options=EngineOptions(), clock=delayed_clock)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        wait = engine._wait_for_search

        def delayed_wait(*args: Any, **kwargs: Any) -> None:
            nonlocal offset
            wait(*args, **kwargs)
            offset += 0.060

        monkeypatch.setattr(engine, "_wait_for_search", delayed_wait)
        if controlled:
            _start_stuck_search(engine, entered, out)
            assert worker.run.call_count == 1
            assert engine._clock is delayed_clock
        else:
            engine.dispatch(parse_command("go movetime 100"))
            assert out.wait_bestmoves(1) == [_TIER_MOVES["root_policy"]], out.text()
            assert "go waited" in out.text(), out.text()
            assert "answering at once" in out.text(), out.text()
            assert worker.run.call_count == 0
            assert not entered.is_set()
        assert offset == pytest.approx(0.060)
    finally:
        release.set()
        engine.close()


def test_a_slow_table_probe_does_not_hold_the_busy_answer(out: _Out) -> None:
    """The fallback's table probe is bounded (`_FALLBACK_TB_*`): a probe that
    takes a second (a cold table behind a search's own root probe) is skipped,
    and the next tier answers inside the go's deadline."""
    release, entered = threading.Event(), threading.Event()

    def stuck_run(root: Position, **_kw: Any) -> SearchResult:
        entered.set()
        assert release.wait(20)
        return _first_legal(root)

    def slow_table(_board: chess.Board, **_kw: Any) -> str:
        time.sleep(1.0)
        return _TIER_MOVES["tablebase"]

    worker = _mock_worker()
    worker.run.side_effect = stuck_run
    worker.tablebase_root_bestmove.side_effect = slow_table
    worker.root_policy_bestmove.return_value = _TIER_MOVES["root_policy"]
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        _start_stuck_search(engine, entered, out, timeout=5.0)
        assert worker.run.call_count == 1
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5 g1f3"))
        start = time.monotonic()
        engine.dispatch(parse_command("go movetime 100"))
        moves = out.wait_bestmoves(2, timeout=5.0)
        took = time.monotonic() - start
        assert moves[1] == _TIER_MOVES["root_policy"], out.text()
        assert took < 0.1, f"busy answer took {took:.3f}s for a 100 ms movetime"
    finally:
        release.set()
        engine.close()
    assert engine.bestmove_fallback_used == 2, out.text()  # the released search returned


@pytest.mark.parametrize(("kwargs", "bound_s"), [
    ({"allow_fresh_eval": False}, 0.003),               # the watchdog, park, ponder miss
    ({"allow_fresh_eval": False, "budget_s": 1.0}, 0.03),  # a clocked busy go
    ({"allow_fresh_eval": True}, 0.03),                # a failed go with the worker free
    ({"allow_fresh_eval": True, "budget_s": 0.002}, 0.002),  # a budget smaller than the cap
])
def test_the_fallbacks_table_probe_bound_follows_its_route(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any], bound_s: float,
) -> None:
    """The clocked bound (`_FALLBACK_TB_TIMEOUT_S`, 30 ms, at most the budget)
    and the 3 ms one kept for routes with no budget and no fresh eval -- the
    watchdog answers 8 ms before the flag. Read off the probe call itself
    (a wall-clock version raced the scheduler under load)."""
    worker = _mock_worker()
    worker.tablebase_root_bestmove.return_value = _TIER_MOVES["tablebase"]
    engine = Engine(worker, options=EngineOptions())
    bounds: list[float] = []

    def record(_reader: Any, _board: chess.Board, _sm: tuple[str, ...], timeout_s: float) -> str:
        bounds.append(timeout_s)
        return _TIER_MOVES["tablebase"]

    monkeypatch.setattr(engine, "_bounded_tb_probe", record)
    board = chess.Board()
    board.push_uci("e2e4")
    try:
        assert engine._bestmove_fallback(_as_position(board), (), **kwargs)[1] == "tablebase"
        assert bounds == [pytest.approx(bound_s)]
    finally:
        engine.close()


def test_a_bounded_fresh_eval_reads_its_own_position_copy() -> None:
    """The fresh-eval helper thread (`_bounded_fresh_eval`) may outlive the
    caller's wait; it reads its own copy of the root, never the caller's
    `Position` (which fills its tables lazily: two threads must not share
    one; #1831 slice 7)."""
    root = startpos()
    root.push("e2e4")
    seen: list[Position] = []
    worker = _mock_worker()

    def fresh(b: Position, **_kw: Any) -> str:
        seen.append(b)
        b.push("e7e5")  # the helper's own copy: the caller's root must not move
        return "e7e5"

    worker.fresh_root_policy_bestmove.side_effect = fresh
    engine = Engine(worker, options=EngineOptions())
    try:
        assert engine._bounded_fresh_eval(root, (), 1.0) == "e7e5"
    finally:
        engine.close()
    assert len(seen) == 1
    assert seen[0] is not root
    assert root.move_history() == ["e2e4"]


def test_a_bounded_probe_reads_its_own_board_copy() -> None:
    """The probe may still be pushing moves on its position after the caller
    gave up on it; the caller's `Position` is never that one (#1831 slice 7:
    the reader gets the helper's own copy)."""
    root = startpos()
    seen: list[Position] = []
    done = threading.Event()

    def pushing_reader(b: Position, **_kw: Any) -> str:
        seen.append(b)
        b.push("e2e4")
        time.sleep(0.05)
        done.set()
        return "e2e4"

    engine = Engine(_mock_worker(), options=EngineOptions())
    try:
        assert engine._bounded_tb_probe(pushing_reader, root, (), 0.005) is None
        assert done.wait(2)
        assert seen
        assert seen[0] is not root
        assert root.fen() == chess.STARTING_FEN
        assert not root.move_history()
    finally:
        engine.close()


def test_the_probe_guard_reads_the_last_probes_completion() -> None:
    """The one-probe guard asks whether the last probe RETURNED (its event),
    not whether its thread is alive: a helper that answered is still alive
    for a moment while it exits, and a fallback right behind it skipped the
    table (the race behind review E's F-4 failure)."""
    worker = _mock_worker()
    engine = Engine(worker, options=EngineOptions())
    calls: list[int] = []

    def reader(_board: chess.Board, **_kw: Any) -> str:
        calls.append(1)
        return _TIER_MOVES["tablebase"]

    try:
        engine._tb_probe_done = threading.Event()  # a probe that has not returned
        assert engine._bounded_tb_probe(reader, startpos(), (), 0.5) is None
        assert not calls
        engine._tb_probe_done.set()  # it returned (its thread may still be exiting)
        assert engine._bounded_tb_probe(reader, startpos(), (), 0.5) == _TIER_MOVES["tablebase"]
        assert calls == [1]
    finally:
        engine.close()


def test_a_raising_probe_does_not_block_the_next_one() -> None:
    """Review E, L-1: a probe that RAISES still marks itself done; the next
    fallback probes the table again instead of skipping the tier for good."""
    worker = _mock_worker()
    engine = Engine(worker, options=EngineOptions())

    def broken(_board: chess.Board, **_kw: Any) -> str:
        raise RuntimeError("probe failed")

    def good(_board: chess.Board, **_kw: Any) -> str:
        return _TIER_MOVES["tablebase"]

    try:
        assert engine._bounded_tb_probe(broken, startpos(), (), 0.5) is None
        assert engine._bounded_tb_probe(good, startpos(), (), 0.5) == _TIER_MOVES["tablebase"]
    finally:
        engine.close()


def test_an_at_once_answer_does_not_wait_behind_an_abandoned_probe() -> None:
    """Review E / Codex P2 (#1775): the at-once gate probes the table inline.
    Behind an abandoned fallback probe that probe waits on the C root-probe
    mutex the helper holds -- unbounded, stop / quit unread (E: 974 ms for a
    20 ms answer). With a probe pending the inline table tier is skipped and
    the next tier answers within the deadline."""
    release = threading.Event()

    def held(_board: chess.Board, **_kw: Any) -> str:
        release.wait(10)  # the C mutex, held by the abandoned helper
        return _TIER_MOVES["tablebase"]

    worker = _mock_worker()
    worker.tablebase_root_bestmove.side_effect = held
    worker.tree_root_bestmove.return_value = None
    worker.reply_book_bestmove.return_value = None
    worker.root_policy_bestmove.return_value = _TIER_MOVES["root_policy"]
    engine = Engine(worker, options=EngineOptions())
    board = chess.Board()
    board.push_uci("e2e4")
    try:
        assert engine._bestmove_fallback(_as_position(board), (), allow_fresh_eval=False, budget_s=1.0)[1] != "tablebase"
        assert engine._tb_probe_pending()
        start = time.monotonic()
        move, source = engine._clock_exhausted_move(_as_position(board), (), 20.0, engine._clock())
        took = time.monotonic() - start
        assert (move, source) == (_TIER_MOVES["root_policy"], "root_policy")
        assert took < 0.1, took
    finally:
        release.set()
        engine.close()


def test_two_racing_fallbacks_start_one_probe() -> None:
    """Codex P2 4806176443: the pending check and the reservation were not
    atomic, and the event was installed only after `start()`. Two fallbacks
    released together (here both stop inside their board copy, after their
    check, until both arrive or 0.5 s passes) started two helpers, and the
    untracked one made the at-once path wait out its probe. Now exactly one
    probe starts, and the at-once path does not wait."""
    barrier = threading.Barrier(2)

    class _MeetingBoard(chess.Board):
        def copy(self, *, stack: bool | int = True) -> chess.Board:  # type: ignore[override]
            try:
                barrier.wait(0.5)
            except threading.BrokenBarrierError:
                pass
            return super().copy(stack=stack)

    release = threading.Event()
    calls: list[int] = []

    def held(_board: chess.Board, **_kw: Any) -> str:
        calls.append(1)
        release.wait(10)
        return _TIER_MOVES["tablebase"]

    worker = _mock_worker()
    worker.tablebase_root_bestmove.side_effect = held
    worker.tree_root_bestmove.return_value = None
    worker.reply_book_bestmove.return_value = None
    worker.root_policy_bestmove.return_value = _TIER_MOVES["root_policy"]
    engine = Engine(worker, options=EngineOptions())
    board = _MeetingBoard()
    board.push_uci("e2e4")
    racers = [threading.Thread(target=engine._bounded_tb_probe,
                               args=(held, board, (), 0.05)) for _ in range(2)]
    try:
        for t in racers:
            t.start()
        for t in racers:
            t.join(5)
        deadline = time.monotonic() + 1.0
        while len(calls) < 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.05)
        assert len(calls) == 1, calls
        plain = chess.Board()
        plain.push_uci("e2e4")
        start = time.monotonic()
        assert engine._clock_exhausted_move(_as_position(plain), (), 20.0, engine._clock())[1] == "root_policy"
        assert time.monotonic() - start < 0.1
        assert len(calls) == 1, calls
    finally:
        release.set()
        engine.close()


def test_no_helper_starts_beside_an_inline_probe() -> None:
    """The at-once gate's inline probe takes the same reservation: while it
    runs, a fallback skips the table instead of starting a helper that would
    queue on the C root-probe mutex behind it."""
    entered, release = threading.Event(), threading.Event()
    calls: list[int] = []

    def slow(_board: chess.Board, **_kw: Any) -> str:
        calls.append(1)
        entered.set()
        release.wait(10)
        return _TIER_MOVES["tablebase"]

    worker = _mock_worker()
    worker.tablebase_root_bestmove.side_effect = slow
    engine = Engine(worker, options=EngineOptions())
    board = chess.Board()
    board.push_uci("e2e4")
    inline = threading.Thread(
        target=engine._clock_exhausted_move,
        args=(_as_position(board), (), 5000.0, engine._clock()))
    try:
        inline.start()
        assert entered.wait(5)
        assert engine._bounded_tb_probe(slow, _as_position(board), (), 0.05) is None
        assert calls == [1]
    finally:
        release.set()
        inline.join(5)
        engine.close()


def test_an_inline_probe_that_raises_does_not_block_the_next_one() -> None:
    """Review E, E1: the at-once inline probe releases its reservation when
    its reader raises; the next at-once answer probes the table again."""
    calls: list[int] = []

    def broken(_board: chess.Board, **_kw: Any) -> str:
        calls.append(1)
        raise RuntimeError("probe failed")

    worker = _mock_worker()
    worker.tablebase_root_bestmove.side_effect = broken
    worker.root_policy_bestmove.return_value = _TIER_MOVES["root_policy"]
    engine = Engine(worker, options=EngineOptions())
    board = chess.Board()
    board.push_uci("e2e4")
    try:
        engine._clock_exhausted_move(_as_position(board), (), 5000.0, engine._clock())
        assert not engine._tb_probe_pending()
        engine._clock_exhausted_move(_as_position(board), (), 5000.0, engine._clock())
        assert calls == [1, 1]
    finally:
        engine.close()


@pytest.mark.parametrize("where", ["start_runtime", "start_memory", "constructor"])
def test_a_helper_that_cannot_start_releases_the_reservation(
    monkeypatch: pytest.MonkeyPatch, where: str,
) -> None:
    """Review E, E2 and the LOW nit: a helper thread that cannot be made or
    started (RuntimeError, MemoryError from `start()`, or a failing
    constructor) releases the reservation and falls to the next tier; once
    threads can start again the next probe answers."""
    real_thread = threading.Thread
    real_start = threading.Thread.start

    def failing_start(self: threading.Thread) -> None:
        if self.name == engine_module._TB_PROBE_THREAD_NAME:
            raise RuntimeError("can't start new thread") if where == "start_runtime" else MemoryError()
        real_start(self)

    def failing_thread(*args: Any, **kwargs: Any) -> threading.Thread:
        if kwargs.get("name") == engine_module._TB_PROBE_THREAD_NAME:
            raise MemoryError()
        return real_thread(*args, **kwargs)

    worker = _mock_worker()
    engine = Engine(worker, options=EngineOptions())

    def good(_board: chess.Board, **_kw: Any) -> str:
        return _TIER_MOVES["tablebase"]

    try:
        if where == "constructor":
            monkeypatch.setattr(engine_module.threading, "Thread", failing_thread)
        else:
            monkeypatch.setattr(threading.Thread, "start", failing_start)
        assert engine._bounded_tb_probe(good, startpos(), (), 0.5) is None
        assert not engine._tb_probe_pending()
        monkeypatch.undo()
        assert engine._bounded_tb_probe(good, startpos(), (), 0.5) == _TIER_MOVES["tablebase"]
    finally:
        engine.close()


def test_abandoned_table_probes_cannot_pile_up() -> None:
    """A probe that outlives its wait is abandoned (it holds no evaluator and
    no engine lock). While it is still probing, later fallbacks skip the tier
    instead of starting another helper: at most one is ever alive, over any
    number of gos."""
    release = threading.Event()
    calls = [0]

    def stuck_table(_board: chess.Board, **_kw: Any) -> str:
        calls[0] += 1
        release.wait(10)
        return _TIER_MOVES["tablebase"]

    worker = _mock_worker()
    worker.tablebase_root_bestmove.side_effect = stuck_table
    worker.root_policy_bestmove.return_value = _TIER_MOVES["root_policy"]
    engine = Engine(worker, options=EngineOptions())
    board = chess.Board()
    board.push_uci("e2e4")
    before = {t for t in threading.enumerate() if t.name == engine_module._TB_PROBE_THREAD_NAME}
    try:
        for _ in range(20):
            assert engine._bestmove_fallback(_as_position(board), (), allow_fresh_eval=False, budget_s=1.0) == (
                _TIER_MOVES["root_policy"], "root_policy")
        alive = [t for t in threading.enumerate()
                 if t.name == engine_module._TB_PROBE_THREAD_NAME and t.is_alive()
                 and t not in before]
        assert calls[0] == 1
        assert len(alive) == 1
        release.set()
        alive[0].join(5)
        # Once it has ended, the next fallback probes again.
        worker.tablebase_root_bestmove.side_effect = None
        worker.tablebase_root_bestmove.return_value = _TIER_MOVES["tablebase"]
        assert engine._bestmove_fallback(_as_position(board), (), allow_fresh_eval=False, budget_s=1.0)[1] == (
            "tablebase")
    finally:
        release.set()
        engine.close()


def test_a_failed_search_answers_a_mate_in_one_first(out: _Out) -> None:
    """The in-search failure route uses the same fallback: a search that
    raised answers the mate in one before the cached prior."""
    worker = _mock_worker()
    worker.run.side_effect = RuntimeError("boom")
    worker.mate_in_one_bestmove.return_value = _TIER_MOVES["mate_in_one"]
    worker.root_policy_bestmove.return_value = _TIER_MOVES["root_policy"]
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go movetime 500"))
        assert out.wait_bestmoves(1) == [_TIER_MOVES["mate_in_one"]], out.text()
        assert "search error" in out.text()
    finally:
        engine.close()


def _overrunning_engine(leftover_s: float) -> tuple[Engine, Any, threading.Event]:
    """An engine whose FIRST search runs one uninterruptible "batch" of
    ``leftover_s`` past its watchdog answer (the too-slow machine of #1763's
    review), then later searches answer at once with g8f6."""
    entered = threading.Event()
    calls = [0]

    def run(root: Position, **_kw: Any) -> SearchResult:
        calls[0] += 1
        if calls[0] == 1:
            entered.set()
            time.sleep(leftover_s)  # one network batch: stop cannot cut it
            return _first_legal(root)
        return _result("g8f6")

    worker = _mock_worker()
    worker.run.side_effect = run
    worker.root_policy_bestmove.return_value = _TIER_MOVES["root_policy"]
    return Engine(worker, options=EngineOptions()), worker, entered


@pytest.fixture
def no_full_gc_pause() -> Iterator[None]:
    """Keep a full collection off the first `go movetime 100`'s clock.

    That go's deadline is 70 ms (100 less the default `MoveOverheadMs` 30),
    and `_handle_go`'s queued-go gate answers it "clock exhausted" -- without
    calling `run`, so `entered` never fires -- once it has waited at least
    1 ms and less than the 20 ms minimum search is left: a stall of about
    50 ms in the handler. A generation-2 collection in a long one-process
    pytest run (the validator's serial phase, which keeps every earlier
    test's leftovers) can take that long. As the engine itself does after
    start-up (`gc_policy.settle_after_startup`), collect once and freeze what
    is left, so a collection during the test walks only its own objects."""
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


@pytest.mark.usefixtures("no_full_gc_pause")
@pytest.mark.parametrize("gap_s", [0.0, 0.1])
def test_a_go_right_after_an_overrun_waits_for_the_leftover_batch(out: _Out, gap_s: float) -> None:
    """Review C on #1763: after a go answered by the watchdog, the NEXT go was
    answered busy first-legal when it came within about 0.5 s (11, 4, 1, 0 of
    them at a 0, 0.1, 0.3, 0.7 s gap). The leftover is one batch; the next go
    now waits for it up to what is left of its deadline (less
    `_ANSWERED_OWNER_RESERVE_S`), and then searches. Here the batch outlasts
    the old wait (a share of the deadline, 93 ms for `movetime 400`) but not
    the new one."""
    engine, worker, entered = _overrunning_engine(0.4)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go movetime 100"))
        assert entered.wait(5), out.text()
        assert len(out.wait_bestmoves(1)) == 1  # the watchdog answered move 1
        time.sleep(gap_s)
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5 g1f3"))
        engine.dispatch(parse_command("go movetime 400"))
        moves = out.wait_bestmoves(2)
        second = _after_first_answer(out)
        assert "search not started" not in second, out.text()
        assert moves[1] == "g8f6", out.text()
        assert worker.run.call_count == 2
    finally:
        engine.close()
    # Only the watchdog's answer: the leftover batch ended in a result, not a fault.
    assert engine.bestmove_fallback_used == 1, out.text()


@pytest.mark.usefixtures("no_full_gc_pause")
def test_a_batch_longer_than_the_next_deadline_still_gets_a_busy_answer_in_time(
    out: _Out,
) -> None:
    """The limit: a leftover batch that outlasts the next go's whole deadline
    cannot be waited for; that go is answered from the busy fallback, inside
    its deadline."""
    engine, _worker, entered = _overrunning_engine(1.5)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go movetime 100"))
        assert entered.wait(5), out.text()
        assert len(out.wait_bestmoves(1)) == 1
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5 g1f3"))
        start = time.monotonic()
        engine.dispatch(parse_command("go movetime 100"))
        moves = out.wait_bestmoves(2)
        took = time.monotonic() - start
        assert "search not started" in _after_first_answer(out)
        assert moves[1] == _TIER_MOVES["root_policy"]
        assert took < 0.1, f"busy answer {took:.3f}s after go movetime 100"
    finally:
        engine.close()
    # The watchdog's answer and the busy one; the leftover batch did not raise.
    assert engine.bestmove_fallback_used == 2, out.text()


def _orphan_a_fresh_eval(engine: Engine, worker: Any, eval_s: float) -> threading.Thread:
    def slow_eval(_board: chess.Board, **_kw: Any) -> str:
        time.sleep(eval_s)
        return "g8f6"

    worker.fresh_root_policy_bestmove.side_effect = slow_eval
    board = chess.Board()
    board.push_uci("e2e4")
    assert engine._bounded_fresh_eval(_as_position(board), (), 0.01) is None  # timed out: orphaned
    (orphan,) = engine._orphan_threads
    return orphan


def test_a_go_behind_an_overrun_fresh_eval_waits_for_it(out: _Out) -> None:
    """#1756's table: a fresh eval that overran its 150 ms cap left its helper
    owning the worker, and the next gos were rejected busy. The next go now
    waits for it (it ends after its one eval) and searches."""
    worker = _mock_worker()
    worker.run.side_effect = lambda board, **_kw: _result("g8f6")
    engine = Engine(worker, options=EngineOptions())
    try:
        orphan = _orphan_a_fresh_eval(engine, worker, 0.2)
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go movetime 500"))
        assert out.wait_bestmoves(1) == ["g8f6"], out.text()
        assert "search not started" not in out.text()
        assert not orphan.is_alive()
    finally:
        engine.close()


def test_a_rejection_names_an_overrun_fresh_eval_as_such() -> None:
    """The rejection said "an earlier search that missed its stop deadline"
    for a fresh-eval helper too (#1756 (b))."""
    worker = _mock_worker()
    engine = Engine(worker, options=EngineOptions())
    try:
        orphan = _orphan_a_fresh_eval(engine, worker, 0.3)
        with pytest.raises(SearchNotQuiescent, match="fresh root-eval fallback that overran"):
            engine._wait_for_search(timeout_s=0.0)
        orphan.join(2)
    finally:
        engine.close()


# -- one order on both routes ----------------------------------------------------------

_ALL_TIERS = ("mate_in_one", "tablebase", "tree", "prev_tree", "root_policy", "fresh_root_eval")
_EQ_MOVES = {"mate_in_one": "a7a6", "tablebase": "b8c6", "tree": "e7e5", "prev_tree": "c7c5",
             "root_policy": "d7d5", "fresh_root_eval": "g8f6"}
_EQ_READERS = {"mate_in_one": "mate_in_one_bestmove", "tablebase": "tablebase_root_bestmove",
               "tree": "tree_root_bestmove", "prev_tree": "reply_book_bestmove",
               "root_policy": "root_policy_bestmove"}


def _route(engine: Engine, route: str, board: chess.Board,
           searchmoves: tuple[str, ...] = (), *, budget_s: float | None = 1.0) -> tuple[str, str]:
    """``route``'s answer: the at-once gate, or the fallback (worker free,
    clocked by ``budget_s``; None: no clock)."""
    if route == "at_once":
        return engine._clock_exhausted_move(
            _as_position(board), searchmoves, answer_by_ms=10_000.0, go_received_at=engine._clock(),
        )
    return engine._bestmove_fallback(
        _as_position(board), searchmoves, allow_fresh_eval=True, budget_s=budget_s, live_tree=True,
    )


@pytest.mark.parametrize("first", range(len(_ALL_TIERS) + 1))
def test_both_routes_take_the_same_first_tier(monkeypatch: pytest.MonkeyPatch, first: int) -> None:
    """Every tier from ``first`` on offers a (different) move: both routes
    answer the same tier -- mate in one -> tablebase -> tree -> previous tree
    -> root policy -> fresh eval -> first legal (review of #1756, point 3)."""
    offered = _ALL_TIERS[first:]
    worker = _mock_worker()
    for tier, name in _EQ_READERS.items():
        getattr(worker, name).return_value = _EQ_MOVES[tier] if tier in offered else None
    engine = Engine(worker, options=EngineOptions())
    fresh = _EQ_MOVES["fresh_root_eval"] if "fresh_root_eval" in offered else None
    monkeypatch.setattr(engine, "_bounded_fresh_eval", lambda *_a: fresh)
    board = chess.Board()
    board.push_uci("e2e4")
    try:
        at_once, fallback = _route(engine, "at_once", board), _route(engine, "fallback", board)
        expect = offered[0] if offered else "first_legal"
        assert at_once == fallback
        assert at_once[1] == expect
    finally:
        engine.close()


_KRK = "7k/8/8/8/8/8/8/KR6 w - - 0 1"
_KRK_REPEAT = ("8/8/8/4k3/8/8/3K4/3R4 w - - 0 1", ("d2e2", "e5f6", "e2d2", "f6e5", "d2c2", "e5f5"))


@pytest.mark.parametrize(("fen", "moves", "searchmoves", "source", "best"), [
    (_KRK, (), (), "tablebase", "b1g1"),
    (_KRK, (), ("b1b2", "b1b7", "a1a2"), "tablebase", "b1b7"),
    # #1748's threefold-safe pick: c2d2 ties c2b2 on DTZ but lets Black repeat.
    (_KRK_REPEAT[0], _KRK_REPEAT[1], ("c2b2", "c2d2"), "tablebase", "c2b2"),
    # KQvK, a mate in one before the table's DTZ move.
    ("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", (), (), "mate_in_one", None),
    # Outside the tables, no tree, no cache: one fresh eval, the same on both.
    (chess.STARTING_FEN, ("e2e4",), (), "fresh_root_eval", None),
])
def test_both_routes_answer_real_roots_alike(
    monkeypatch: pytest.MonkeyPatch,
    fen: str, moves: tuple[str, ...], searchmoves: tuple[str, ...], source: str, best: str | None,
) -> None:
    """The same, on a real worker with the 3-man tables: the table's
    DTZ-optimal move (among searchmoves, and threefold-safe), a mate in one,
    and a fresh eval come out the same from both routes.

    Both routes bound the fresh eval by `_FRESH_EVAL_TIMEOUT_S` (150 ms),
    whatever budget they pass, and the fallback route bounds its table probe
    by `_FALLBACK_TB_TIMEOUT_S` (30 ms): on a loaded host a cold worker
    missed one and that route answered from a later tier (first_legal; review
    of #1854). Those wall-clock bounds are not what this test compares, so
    both are lifted and the fallback route runs unclocked; the at-once route
    keeps its own 10 s answer_by."""
    from tests.test_uci_compliance_p2 import _tiny_worker

    monkeypatch.setattr(engine_module, "_FRESH_EVAL_TIMEOUT_S", 60.0)
    monkeypatch.setattr(engine_module, "_FALLBACK_TB_TIMEOUT_S", 60.0)

    board = chess.Board(fen)
    for mv in moves:
        board.push_uci(mv)
    # One fresh worker per route (the same seeded net): a route's fresh eval
    # fills the root-policy cache the other would then read.
    answers = []
    for route in ("at_once", "fallback"):
        worker = _tiny_worker()
        engine = Engine(worker, options=EngineOptions())
        try:
            engine.dispatch(parse_command(f"setoption name SyzygyPath value {_FIXTURE}"))
            answers.append(_route(engine, route, board.copy(), searchmoves, budget_s=None))
        finally:
            engine.close()
            worker.close()
    at_once, fallback = answers
    assert at_once == fallback
    assert at_once[1] == source
    if best is not None:
        assert at_once[0] == best
    if source == "mate_in_one":
        board.push_uci(at_once[0])
        assert board.is_checkmate()


def test_the_table_probe_is_safe_beside_a_live_search(out: _Out) -> None:
    """Review point 2: the busy route probes the root table while a search
    runs on the same worker and tables -- here `go infinite` on a 4-man root
    whose captures lead into the 3-man tables (its leaves probe them), with a
    second thread hammering the C root probe at the same time. Every probe
    answers the table's move; the C root probe serialises behind the other
    (`_tb_ext.probe_root`'s mutex), nothing crashes, and the search answers
    `stop` normally."""
    from tests.test_uci_compliance_p2 import _tiny_worker

    worker = _tiny_worker()
    engine = Engine(worker, options=EngineOptions())
    krk = chess.Board(_KRK)
    hammer_board = chess.Board(_KRK)  # its own: the fallback's mate scan pushes on krk
    errors: list[BaseException] = []
    answers: list[object] = []
    stop_hammer = threading.Event()

    def hammer() -> None:
        try:
            while not stop_hammer.is_set():
                answers.append(worker.tablebase_root_bestmove(hammer_board.copy()))
        except BaseException as exc:  # recorded for the assertion below
            errors.append(exc)

    try:
        engine.dispatch(parse_command(f"setoption name SyzygyPath value {_FIXTURE}"))
        engine.dispatch(parse_command("position fen k7/8/8/8/8/8/1r6/K6R w - - 0 1"))
        engine.dispatch(parse_command("go infinite"))
        search = engine._search_thread
        assert search is not None
        time.sleep(0.3)
        assert search.is_alive()
        other = threading.Thread(target=hammer, daemon=True)
        other.start()
        got = [engine._bestmove_fallback(_as_position(krk), (), allow_fresh_eval=False, budget_s=1.0)
               for _ in range(50)]
        stop_hammer.set()
        other.join(10)
        assert search.is_alive()  # every probe above ran beside the live search
        assert not errors, errors
        assert answers
        assert set(answers) == {"b1g1"}
        # Under load a probe can overrun its 30 ms bound (review E, F-4): that
        # answer is skipped to the next tier (first_legal here), never a wrong
        # table move; most answer from the table.
        table = [g for g in got if g[1] == "tablebase"]
        assert all(g == ("b1g1", "tablebase") for g in table), got
        assert all(chess.Move.from_uci(m) in krk.legal_moves for m, _src in got), got
        assert len(table) >= len(got) // 2, got
        engine.dispatch(parse_command("stop"))
        assert len(out.wait_bestmoves(1, timeout=30.0)) == 1, out.text()
    finally:
        stop_hammer.set()
        engine.close()
        worker.close()


def test_the_answered_owner_wait_follows_the_searchs_own_deadline() -> None:
    """Codex P2 on #1775: the longer wait is sized from the deadline the search
    itself runs under -- here TimeBudgetScale 0.5 halves it -- not from the
    bare clock split, or a slow owner would eat the whole search budget."""
    from chess_anti_engine.uci.engine import _ANSWERED_OWNER_RESERVE_S
    from chess_anti_engine.uci.time_manager import limits_from_go

    worker = _mock_worker()
    worker.measured_min_chunk_ms.return_value = None
    engine = Engine(worker, options=EngineOptions(time_budget_scale=0.5))
    try:
        orphan = _orphan_a_fresh_eval(engine, worker, 0.3)
        cmd = _go_cmd("go wtime 30000 btime 30000 winc 100 binc 100")
        searched = engine._effective_go_limits(cmd.args, engine._position.cboard())
        bare = limits_from_go(cmd.args, side_to_move_is_white=True,
                              move_overhead_ms=engine._options.move_overhead_ms)
        assert searched.deadline_ms is not None
        assert bare.deadline_ms is not None
        assert searched.deadline_ms < bare.deadline_ms  # the scale binds
        budget = engine._go_wait_budget_s(cmd)
        assert budget == pytest.approx(searched.deadline_ms / 1000.0 - _ANSWERED_OWNER_RESERVE_S)
        orphan.join(2)
    finally:
        engine.close()


def test_a_late_failing_probe_keeps_a_newer_table_handle() -> None:
    """Codex P2 on #1775: an abandoned fallback probe that fails late (its
    table set was re-initialised) must not clear the handle `SyzygyPath`
    installed meanwhile -- only its own."""
    from chess_anti_engine.uci.search import SearchWorker
    from chess_anti_engine.uci.tb_root import RootTablebaseError
    from chess_anti_engine.uci.time_manager import Deadline

    worker: Any = object.__new__(SearchWorker)
    newer = object()

    class _StaleHandle:
        tables = SimpleNamespace(largest=7)  # within the tables' men (#1831 slice 7)

        def root_move(self, _board: chess.Board, **_kw: Any) -> None:
            worker._tb_root = newer  # SyzygyPath re-set while this probe ran
            raise RootTablebaseError("re-initialised")

    stale = _StaleHandle()
    worker._tb_root = stale
    worker._tb_root_notice = None
    board = chess.Board(_KRK)
    assert worker._try_tb_shortcut(_as_position(board), Deadline(None), None, include_ponder=False) is None
    assert worker._tb_root is newer
    # Its own handle failing still drops it.

    class _OwnStale:
        tables = SimpleNamespace(largest=7)  # within the tables' men (#1831 slice 7)

        def root_move(self, _board: chess.Board, **_kw: Any) -> None:
            raise RootTablebaseError("re-initialised")

    own = _OwnStale()
    worker._tb_root = own
    assert worker._try_tb_shortcut(_as_position(board), Deadline(None), None, include_ponder=False) is None
    assert worker._tb_root is None


# -- review E, F-1: the answered-owner wait is bounded and gives way ------------------


def _never_ending_orphan(engine: Engine, worker: Any) -> tuple[threading.Thread, threading.Event]:
    """A fresh-eval helper that never returns (a wedge): answered, orphaned."""
    release = threading.Event()

    def wedged(_board: chess.Board, **_kw: Any) -> str:
        release.wait(60)
        return "g8f6"

    worker.fresh_root_policy_bestmove.side_effect = wedged
    board = chess.Board()
    board.push_uci("e2e4")
    assert engine._bounded_fresh_eval(_as_position(board), (), 0.01) is None
    (orphan,) = engine._orphan_threads
    return orphan, release


@pytest.mark.parametrize(("min_chunk_ms", "expect_s"), [(None, 1.0), (50.0, 0.2), (400.0, 1.0)])
def test_the_expected_leftover_is_a_few_chunks_at_most_a_second(
    min_chunk_ms: float | None, expect_s: float,
) -> None:
    worker = _mock_worker()
    worker.measured_min_chunk_ms.return_value = min_chunk_ms
    engine = Engine(worker, options=EngineOptions())
    try:
        assert engine._expected_leftover_s() == pytest.approx(expect_s)
    finally:
        engine.close()


def test_a_wedged_owner_costs_the_share_from_the_second_move(out: _Out) -> None:
    """Review E, F-1: behind a never-ending answered owner at 60 + 1 the first
    go waits the expected leftover (1 s, no chunk measured) -- not its 2 s hard
    deadline -- and answers busy. The owner is then remembered: the next go
    behind it waits only the share (main's cost), not the leftover again."""
    worker = _mock_worker()
    worker.measured_min_chunk_ms.return_value = None
    worker.root_policy_bestmove.return_value = _TIER_MOVES["root_policy"]
    engine = Engine(worker, options=EngineOptions())
    orphan, release = _never_ending_orphan(engine, worker)
    go = "go wtime 60000 btime 60000 winc 1000 binc 1000"
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        start = time.monotonic()
        engine.dispatch(parse_command(go))
        first = time.monotonic() - start
        assert out.wait_bestmoves(1) == [_TIER_MOVES["root_policy"]], out.text()
        assert "search not started" in out.text()
        assert 0.9 <= first < 1.5, first
        assert engine._owners_waited_out()
        share = engine._go_wait_budget_s(_go_cmd(go))
        assert share < 0.5
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5 g1f3"))
        start = time.monotonic()
        engine.dispatch(parse_command(go))
        second = time.monotonic() - start
        assert len(out.wait_bestmoves(2)) == 2
        assert second < share + 0.2, (second, share)
    finally:
        release.set()
        orphan.join(5)
        engine.close()


@pytest.mark.parametrize("command", ["stop", "quit"])
def test_a_waiting_command_ends_the_wait_at_once(out: _Out, command: str) -> None:
    """Review E, F-1: a line arriving during the wait (`input_waiting`, set by
    `__main__` from the stdin reader) ends it at once: the go is answered
    busy, and the command is read next -- `stop` then has nothing to stop,
    `quit` exits. A wait that gave way does not mark the owner as wedged."""
    worker = _mock_worker()
    worker.measured_min_chunk_ms.return_value = None
    engine = Engine(worker, options=EngineOptions())
    orphan, release = _never_ending_orphan(engine, worker)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        start = time.monotonic()
        engine.input_waiting = lambda: time.monotonic() - start > 0.05
        engine.dispatch(parse_command("go wtime 60000 btime 60000 winc 1000 binc 1000"))
        took = time.monotonic() - start
        assert len(out.wait_bestmoves(1)) == 1
        assert took < 0.3, took
        assert not engine._owners_waited_out()
        engine.dispatch(parse_command(command))
        time.sleep(0.1)
        assert len(out.wait_bestmoves(1)) == 1  # no second bestmove
    finally:
        release.set()
        orphan.join(5)
        engine.close()


def test_quit_during_a_wait_on_a_never_ending_owner_exits_in_bound(tmp_path: Path) -> None:
    """Review E, F-1, end to end: a real engine process. A fresh eval that
    never returns is orphaned by an at-once `go movetime 5`; the next
    `go wtime 60000 ...` waits behind it; `quit` sent 0.1 s into that wait
    ends it at once (the go is rejected busy; after `quit` its reply is
    superseded, as for any go on main) and the process exits within the
    quit bound for a stuck helper, as on main: `close()` waits
    `_SHUTDOWN_JOIN_S` (3 s) for it, then the process hard-exits. Without the
    give-way the wait alone added 1 s (up to 30 s at a classical clock before
    the bound, review E)."""
    from tests.test_uci_quit_blocked_stdout import _Engine, _ready
    from tests.test_uci_smoke import _make_tiny_checkpoint

    launcher = tmp_path / "launch_engine.py"
    launcher.write_text(
        "import os, sys, threading\n"
        "sys.path.insert(0, os.getcwd())\n"
        "import chess_anti_engine.uci.search as s\n"
        "def _wedged(self, *a, **k):\n"
        "    threading.Event().wait()\n"
        "s.SearchWorker.fresh_root_policy_bestmove = _wedged\n"
        # The warmup times a small chunk; pin the expected leftover at its
        # 1 s cap so the wait is still running when `quit` arrives.
        "import chess_anti_engine.uci.engine as e\n"
        "e._ANSWERED_OWNER_CHUNKS = 1e6\n"
        "from chess_anti_engine.uci.cli import main\n"
        "raise SystemExit(main())\n"
    )
    eng = _Engine(_make_tiny_checkpoint(tmp_path), tmp_path / "engine.stderr", launcher=launcher)
    try:
        _ready(eng)
        eng.send("position startpos moves e2e4")
        eng.send("go movetime 5")  # at once: the fresh eval times out and is orphaned
        eng.read_until("bestmove", 30)
        eng.send("position startpos moves e2e4 e7e5 g1f3")
        eng.send("go wtime 60000 btime 60000 winc 1000 binc 1000")
        time.sleep(0.1)
        sent = time.monotonic()
        eng.send("quit")
        eng.read_until("info string command rejected (CmdGo)", 10)
        gave_way = time.monotonic() - sent
        took = eng.wait_exit(10)
        assert took is not None, (tmp_path / "engine.stderr").read_text()[-2000:]
        assert gave_way < 0.5, gave_way
        assert time.monotonic() - sent < engine_module._SHUTDOWN_JOIN_S + 1.5
    finally:
        eng.close()


def test_an_aged_short_go_behind_a_wedged_orphan_keeps_the_reply_reserve(out: _Out) -> None:
    """Review E, F-5: at 2 s + 20 ms, MoveOverheadMs 30 (a deadline of about
    26 ms), a go that waited even 2 ms behind earlier commands takes the aged
    branch. Behind a never-ending orphan it waited to the stop floor -- 21 ms,
    then 25 ms, every move of the wedge answered 1-5 ms before the hard
    deadline. Now it is exactly main: no wait behind an orphan, go 1 and go 2."""
    worker = _mock_worker()
    worker.measured_min_chunk_ms.return_value = None
    engine = Engine(worker, options=EngineOptions(move_overhead_ms=30))
    orphan, release = _never_ending_orphan(engine, worker)
    text = "go wtime 2000 btime 2000 winc 20 binc 20"
    try:
        for n, moves in enumerate(("e2e4", "e2e4 e7e5 g1f3"), start=1):
            engine.dispatch(parse_command(f"position startpos moves {moves}"))
            cmd = _go_cmd(text)
            limits = engine._effective_go_limits(cmd.args, engine._position.cboard())
            assert limits.deadline_ms is not None
            assert limits.deadline_ms < 40, limits.deadline_ms  # the aged branch
            reply = engine._search_thread  # go 1's busy-answer thread, exiting
            if reply is not None:
                reply.join(5)  # (while it exits, main's rule waits for it too)
            assert engine._go_wait_budget_s(cmd, age_s=0.002) == 0.0
            sent = time.monotonic()
            engine.dispatch(stamp_received(cmd, sent - 0.002))
            assert len(out.wait_bestmoves(n)) == n, out.text()
            assert time.monotonic() - sent < 0.015
    finally:
        release.set()
        orphan.join(5)
        engine.close()
