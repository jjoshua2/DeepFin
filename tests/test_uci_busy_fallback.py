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

import threading
import time
from pathlib import Path
from typing import Any

import chess
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.uci.engine import Engine, EngineOptions, SearchNotQuiescent
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchResult
from tests.test_uci_time_forfeits import _mock_worker, _Out
from tests.test_uci_time_forfeits import out as out  # the fixture

_FIXTURE = str(Path(__file__).resolve().parent / "fixtures" / "syzygy_3man")

# Each tier offers a different legal Black reply after 1. e4 and after
# 1. e4 e5 2. Nf3; a tier set to None has nothing to offer.
_TIER_MOVES = {"mate_in_one": "a7a6", "tablebase": "b8c6", "prev_tree": "c7c5",
               "root_policy": "d7d5"}
_READERS = {"mate_in_one": "mate_in_one_bestmove", "tablebase": "tablebase_root_bestmove",
            "prev_tree": "reply_book_bestmove", "root_policy": "root_policy_bestmove"}


def _result(move: str) -> SearchResult:
    return SearchResult(move, None, 8, (move,), 0)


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

    def stuck_run(board: chess.Board, **_kw: Any) -> SearchResult:
        entered.set()
        assert release.wait(20)
        return _result(next(iter(board.legal_moves)).uci())

    worker = _mock_worker()
    worker.run.side_effect = stuck_run
    for tier, name in _READERS.items():
        getattr(worker, name).return_value = _TIER_MOVES[tier] if tier in offered else None
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go movetime 100"))
        assert entered.wait(5)
        assert len(out.wait_bestmoves(1)) == 1  # the watchdog answered move 1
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


def test_a_slow_table_probe_does_not_hold_the_busy_answer(out: _Out) -> None:
    """The fallback's table probe is bounded (`_FALLBACK_TB_*`): a probe that
    takes a second (a cold table behind a search's own root probe) is skipped,
    and the next tier answers inside the go's deadline."""
    release, entered = threading.Event(), threading.Event()

    def stuck_run(board: chess.Board, **_kw: Any) -> SearchResult:
        entered.set()
        assert release.wait(20)
        return _result(next(iter(board.legal_moves)).uci())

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
        engine.dispatch(parse_command("go movetime 100"))
        assert entered.wait(5)
        assert len(out.wait_bestmoves(1, timeout=5.0)) == 1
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


@pytest.mark.parametrize(("kwargs", "answered"), [
    ({"allow_fresh_eval": False}, False),               # the watchdog, park, ponder miss
    ({"allow_fresh_eval": False, "budget_s": 1.0}, True),  # a clocked busy go
    ({"allow_fresh_eval": True}, True),                # a failed go with the worker free
    ({"allow_fresh_eval": True, "budget_s": 0.002}, False),  # a budget smaller than the probe
])
def test_the_fallbacks_table_probe_bound_follows_its_route(
    kwargs: dict[str, Any], answered: bool,
) -> None:
    """A warm probe (10 ms here) fits the clocked bound (`_FALLBACK_TB_TIMEOUT_S`,
    30 ms, at most the budget) but not the 3 ms one kept for routes with no
    budget and no fresh eval -- the watchdog answers 8 ms before the flag."""
    def warm_table(_board: chess.Board, **_kw: Any) -> str:
        time.sleep(0.01)
        return _TIER_MOVES["tablebase"]

    worker = _mock_worker()
    worker.tablebase_root_bestmove.side_effect = warm_table
    engine = Engine(worker, options=EngineOptions())
    board = chess.Board()
    board.push_uci("e2e4")
    try:
        move, source = engine._bestmove_fallback(board, (), **kwargs)
        assert (source == "tablebase") is answered, (move, source)
    finally:
        engine.close()


def test_a_bounded_probe_reads_its_own_board_copy() -> None:
    """The probe may still be pushing moves on its board after the caller gave
    up on it; the caller's board is never that board."""
    board = chess.Board()
    seen: list[chess.Board] = []
    done = threading.Event()

    def pushing_reader(b: chess.Board, **_kw: Any) -> str:
        seen.append(b)
        b.push_uci("e2e4")
        time.sleep(0.05)
        done.set()
        return "e2e4"

    engine = Engine(_mock_worker(), options=EngineOptions())
    try:
        assert engine._bounded_tb_probe(pushing_reader, board, (), 0.005) is None
        assert done.wait(2)
        assert seen
        assert seen[0] is not board
        assert board.fen() == chess.STARTING_FEN
        assert not board.move_stack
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
            assert engine._bestmove_fallback(board, (), allow_fresh_eval=False, budget_s=1.0) == (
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
        assert engine._bestmove_fallback(board, (), allow_fresh_eval=False, budget_s=1.0)[1] == (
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

    def run(board: chess.Board, **_kw: Any) -> SearchResult:
        calls[0] += 1
        if calls[0] == 1:
            entered.set()
            time.sleep(leftover_s)  # one network batch: stop cannot cut it
            return _result(next(iter(board.legal_moves)).uci())
        return _result("g8f6")

    worker = _mock_worker()
    worker.run.side_effect = run
    worker.root_policy_bestmove.return_value = _TIER_MOVES["root_policy"]
    return Engine(worker, options=EngineOptions()), worker, entered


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
        assert entered.wait(5)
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
        assert entered.wait(5)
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


def _orphan_a_fresh_eval(engine: Engine, worker: Any, eval_s: float) -> threading.Thread:
    def slow_eval(_board: chess.Board, **_kw: Any) -> str:
        time.sleep(eval_s)
        return "g8f6"

    worker.fresh_root_policy_bestmove.side_effect = slow_eval
    board = chess.Board()
    board.push_uci("e2e4")
    assert engine._bounded_fresh_eval(board, (), 0.01) is None  # timed out: orphaned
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
           searchmoves: tuple[str, ...] = ()) -> tuple[str, str]:
    """``route``'s answer: the at-once gate, or the fallback (worker free, clocked)."""
    if route == "at_once":
        return engine._clock_exhausted_move(
            board, searchmoves, answer_by_ms=10_000.0, go_received_at=engine._clock(),
        )
    return engine._bestmove_fallback(
        board, searchmoves, allow_fresh_eval=True, budget_s=1.0, live_tree=True,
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
    fen: str, moves: tuple[str, ...], searchmoves: tuple[str, ...], source: str, best: str | None,
) -> None:
    """The same, on a real worker with the 3-man tables: the table's
    DTZ-optimal move (among searchmoves, and threefold-safe), a mate in one,
    and a fresh eval come out the same from both routes."""
    from tests.test_uci_compliance_p2 import _tiny_worker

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
            answers.append(_route(engine, route, board.copy(), searchmoves))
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
    errors: list[BaseException] = []
    answers: list[object] = []
    stop_hammer = threading.Event()

    def hammer() -> None:
        try:
            while not stop_hammer.is_set():
                answers.append(worker.tablebase_root_bestmove(krk.copy()))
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
        got = [engine._bestmove_fallback(krk, (), allow_fresh_eval=False, budget_s=1.0)
               for _ in range(50)]
        stop_hammer.set()
        other.join(10)
        assert search.is_alive()  # every probe above ran beside the live search
        assert not errors, errors
        assert answers
        assert set(answers) == {"b1g1"}
        assert set(got) == {("b1g1", "tablebase")}
        engine.dispatch(parse_command("stop"))
        assert len(out.wait_bestmoves(1, timeout=30.0)) == 1, out.text()
    finally:
        stop_hammer.set()
        engine.close()
        worker.close()
