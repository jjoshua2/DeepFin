"""A clocked go that cannot pay for one minimal chunk is answered at once (#1750).

The classic chunk cannot be interrupted, and on a loaded CPU ONE NN batch
outlasted `go movetime 100`'s whole deadline (300-400 ms per 16-sim batch
against 70 ms): the search could only end in the stall watchdog's unsearched
answer, 12 of 12 clocked gos at `movetime 50/100` on CPU. So a clocked go
whose deadline cannot pay for one minimal chunk, at the fastest this process
has timed, is answered at once from what is known instead of searched.

The between-batch deadline cut this PR first carried was dropped after GPU
window 12 (main reached the watchdog in none of 432 short gos there; the cut
only cost nodes). Its watchdog-anchored redesign is a follow-up.
"""
from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchResult, SearchWorker
from tests.test_uci_info_line_protocol import _SpreadEvaluator
from tests.test_uci_time_forfeits import _mock_worker, _Out

FEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R2QKB1R w KQ - 0 9"
# A machine too slow for `go movetime 100` whose single NN batch still fits
# its deadline (the G1 test): a timed minimal chunk spans several batches.
SLOW_BATCH_S = 0.035
SLOW_MINIBATCH = 2


class _SlowEvaluator(_SpreadEvaluator):
    """`_SpreadEvaluator` that takes ``delay_s`` per NN batch (a slow device)."""

    def __init__(self, delay_s: float) -> None:
        self.delay_s = delay_s
        self.calls = 0

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> Any:
        time.sleep(self.delay_s)
        self.calls += 1
        return super().evaluate_encoded(x, relations)


def _worker(ev: _SpreadEvaluator, *, chunk: int = 2048, root_full_width: bool = False,
            minibatch: int | None = 16) -> SearchWorker:
    w = SearchWorker(
        ev, device="cpu", chunk_sims=chunk, n_walkers=1,
        gumbel_cfg=GumbelConfig(simulations=chunk, topk=16, temperature=0.0, add_noise=False,
                                root_full_width=root_full_width),
    )
    if minibatch is not None:
        w._minibatch_size = minibatch  # many NN batches per chunk
    return w


# -- the engine: a deadline that cannot pay for one minimal chunk -------------


@pytest.fixture
def out(monkeypatch: pytest.MonkeyPatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


@pytest.mark.parametrize(("go", "min_chunk_ms", "at_once"), [
    # movetime 100 here: a 70 ms deadline plus the 20 ms finish slack = 90 ms,
    # against one minimal chunk plus the 8 ms per-search cost.
    ("go movetime 100", 350.0, True),    # a loaded CPU's NN batch: no search fits
    ("go movetime 100", 85.0, True),     # 90 < 93
    ("go movetime 100", 80.0, False),    # 90 >= 88: searched
    ("go movetime 50", 40.0, True),      # about 40 < 48
    ("go movetime 1000", 350.0, False),  # a long clock is searched
    ("go nodes 64", 350.0, False),       # a node bound has no deadline
])
def test_a_go_that_cannot_pay_for_one_chunk_is_answered_at_once(
    out: _Out, go: str, min_chunk_ms: float, at_once: bool,
) -> None:
    """#1750: on a loaded CPU one NN batch outlasted `go movetime 100`'s whole
    deadline, so the search could only end in the stall watchdog's unsearched
    answer. A clocked go whose deadline (plus its finish slack) cannot pay for
    one minimal chunk, at the fastest this process timed, is answered at once from
    what is known (here the tree), never searched."""
    worker = _mock_worker()
    worker.fastest_min_chunk_ms.return_value = min_chunk_ms
    worker.tree_root_bestmove.return_value = "e7e5"
    worker.run.return_value = SearchResult("c7c5", None, 16, ("c7c5",), 0)
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command(go))
        moves = out.wait_bestmoves(1)
        if at_once:
            assert moves == ["e7e5"], out.text()
            assert "no time for one search chunk" in out.text()
            assert worker.run.call_count == 0
            assert engine.bestmove_fallback_used == 0
        else:
            assert "no time for one search chunk" not in out.text()
            assert worker.run.call_count == 1
    finally:
        engine.close()


def test_the_fastest_minimal_chunk_is_the_cheapest_timed_one() -> None:
    """The gate's price: the fastest 16- to 32-sim chunk timed on the current
    topology, scaled to 16 sims. Larger chunks do not count (the chunk-model
    fit priced a 16-sim chunk at 28 s from loaded 2048-sim chunks); a new
    topology starts over."""
    w = _worker(_SlowEvaluator(0.0))
    try:
        assert w.fastest_min_chunk_ms() is None
        w._note_chunk_time(2048, 90_000.0)
        assert w.fastest_min_chunk_ms() is None  # not a minimal chunk
        w._note_chunk_time(16, 380.0)
        w._note_chunk_time(16, 330.0)
        w._note_chunk_time(32, 600.0)  # 300 ms per 16 sims
        w._note_chunk_time(16, 1800.0)
        assert w.fastest_min_chunk_ms() == pytest.approx(300.0)
        w._chunk_rate_topology = lambda: (-1,)
        assert w.fastest_min_chunk_ms() is None
        w._note_chunk_time(16, 20.0)
        assert w.fastest_min_chunk_ms() == pytest.approx(20.0)
    finally:
        w.close()


def _let_through_schedule(gaps: list[int]) -> list[bool]:
    return [r for gap in gaps for r in [True] * gap + [False]]


def test_refused_gos_are_let_through_with_a_back_off_and_the_price_is_kept() -> None:
    """#1763 review C, F1 / G1 / back-off: a refused go times nothing, so
    after `_MIN_CHUNK_PRICE_REFUSALS` refusals the next go is let through to be
    searched -- and the price is KEPT (only a completed minimal chunk
    replaces it). While let-throughs time nothing (a machine that really is
    too slow) the interval doubles to `_MIN_CHUNK_PRICE_REFUSALS_MAX`: 8, 16,
    32, 64, 64. An affordable go (`note_min_chunk_affordable`: the price
    healed), or a new topology, resets count and interval; a new sample alone
    does not (a too-slow machine's let-through times one as slow as the price)."""
    from chess_anti_engine.uci.search import _MIN_CHUNK_PRICE_REFUSALS as n
    from chess_anti_engine.uci.search import _MIN_CHUNK_PRICE_REFUSALS_MAX as cap

    w = _worker(_SlowEvaluator(0.0))
    try:
        w._note_chunk_time(16, 300.0)
        gaps = [n, 2 * n, 4 * n, cap, cap]
        pattern = [w.min_chunk_gate_refuses() for _ in range(sum(gaps) + len(gaps))]
        assert pattern == _let_through_schedule(gaps)
        assert w.fastest_min_chunk_ms() == pytest.approx(300.0)
        for _ in range(n - 1):
            assert w.min_chunk_gate_refuses()
        w._note_chunk_time(16, 310.0)  # a fresh sample, as slow: the back-off goes on
        left = [w.min_chunk_gate_refuses() for _ in range(cap - (n - 1) + 1)]
        assert left == [True] * (cap - (n - 1)) + [False]
        assert [w.min_chunk_gate_refuses() for _ in range(cap + 1)] == _let_through_schedule([cap])
        w.note_min_chunk_affordable()  # a go was affordable: start over
        assert [w.min_chunk_gate_refuses() for _ in range(n + 1)] == [True] * n + [False]
        assert [w.min_chunk_gate_refuses() for _ in range(2 * n + 1)] == _let_through_schedule([2 * n])
        assert w.fastest_min_chunk_ms() == pytest.approx(300.0)
        for _ in range(n - 1):
            assert w.min_chunk_gate_refuses()
        w._chunk_rate_topology = lambda: (-1,)
        w._note_chunk_time(16, 20.0)  # a new topology: its own price, count and interval
        assert [w.min_chunk_gate_refuses() for _ in range(n + 1)] == [True] * n + [False]
    finally:
        w.close()


def _latched_engine() -> tuple[Engine, SearchWorker, _SlowEvaluator]:
    """A real engine whose price was timed on a contended machine (300 ms per
    16 sims) and whose evaluator is now fast (no delay). Default minibatch."""
    ev = _SlowEvaluator(0.0)
    w = _worker(ev, chunk=256, minibatch=None)
    w._note_chunk_time(16, 300.0)
    engine = Engine(w, options=EngineOptions())
    return engine, w, ev


def _go_once(engine: Engine, out: _Out, go: str) -> bool:
    """Send one go; True when the gate answered it at once."""
    before = out.text().count("no time for one search chunk")
    answered = sum(1 for ln in out.text().splitlines() if ln.startswith("bestmove "))
    engine.dispatch(parse_command("position startpos moves e2e4"))
    engine.dispatch(parse_command(go))
    assert len(out.wait_bestmoves(answered + 1, timeout=60.0)) == answered + 1, out.text()
    return out.text().count("no time for one search chunk") > before


def test_a_latched_price_heals_without_a_ucinewgame(out: _Out) -> None:
    """#1763 review C's reproduction (a contended startup price, then a fast
    machine) under a fixed-movetime match, which sends no `ucinewgame` between
    moves: after `_MIN_CHUNK_PRICE_REFUSALS` refusals the next go is let
    through, its search times a minimal chunk far under the stale price, and
    every go after it is searched."""
    from chess_anti_engine.uci.search import _MIN_CHUNK_PRICE_REFUSALS

    engine, w, _ev = _latched_engine()
    try:
        refused = [_go_once(engine, out, "go movetime 100") for _ in range(_MIN_CHUNK_PRICE_REFUSALS)]
        assert all(refused), out.text()
        searched = [_go_once(engine, out, "go movetime 100") for _ in range(4)]
        assert not any(searched), out.text()
        price = w.fastest_min_chunk_ms()
        assert price is not None
        assert price < 100.0
    finally:
        engine.close()


def test_a_latched_price_is_re_timed_at_the_next_game_boundary(out: _Out) -> None:
    """After a refusal, the next free `isready` at a game boundary times one
    minimal chunk: the next game's first move is searched at once, not after
    `_MIN_CHUNK_PRICE_REFUSALS` more refusals."""
    engine, w, _ev = _latched_engine()
    try:
        assert _go_once(engine, out, "go movetime 100")
        engine.dispatch(parse_command("ucinewgame"))
        engine.dispatch(parse_command("isready"))
        deadline = time.monotonic() + 60.0
        while "readyok" not in out.text() and time.monotonic() < deadline:
            time.sleep(0.01)
        price = w.fastest_min_chunk_ms()
        assert price is not None
        assert price < 100.0
        assert not _go_once(engine, out, "go movetime 100")
    finally:
        engine.close()


def test_debug_on_reports_the_price_on_every_clocked_go(out: _Out) -> None:
    """For a GPU game log (#1763 review C): `debug on` prints the gate's price
    and its decision on every clocked go."""
    worker = _mock_worker()
    worker.fastest_min_chunk_ms.return_value = 12.5
    worker.run.return_value = SearchResult("c7c5", None, 16, ("c7c5",), 0)
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command("debug on"))
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go movetime 100"))
        out.wait_bestmoves(1)
        assert "info string debug: minimal chunk price 12.5 ms" in out.text()
        assert "searching" in out.text()
    finally:
        engine.dispatch(parse_command("debug off"))
        engine.close()


@pytest.mark.parametrize(("price_ms", "fresh"), [(5000.0, False), (50.0, True)])
def test_the_at_once_answer_starts_no_eval_the_price_says_cannot_fit(
    monkeypatch: pytest.MonkeyPatch, price_ms: float, fresh: bool,
) -> None:
    """#1763 review C, N3: when the gate answered, its price is the cost of
    one minimal chunk on this machine; a fresh root eval with a budget under
    it is not started (one left running turned the next go away busy, #1756)."""
    worker = _mock_worker()
    engine = Engine(worker, options=EngineOptions())
    calls: list[float] = []

    def fake_eval(_board: chess.Board, _moves: tuple[str, ...], budget_s: float) -> str:
        calls.append(budget_s)
        return "d7d5"

    monkeypatch.setattr(engine, "_bounded_fresh_eval", fake_eval)
    try:
        board = chess.Board()
        board.push_uci("e2e4")
        move, source = engine._clock_exhausted_move(
            board, (), 200.0, engine._clock(), eval_over_ms=price_ms)
        assert (source == "fresh_root_eval") is fresh, (move, source)
        assert bool(calls) is fresh
    finally:
        engine.close()


def test_a_machine_too_slow_for_the_gate_lets_gos_through_ever_more_rarely(out: _Out) -> None:
    """#1763 review C, G1: a machine that really is too slow for `go movetime
    100` (its timed minimal chunk spans several NN batches and is over the
    deadline; one batch fits). 60 gos in one game, no `ucinewgame`: searched
    exactly at gos 9, 26 and 59 (the back-off: 8, 16, 32 refusals). Each
    let-through runs one minimal chunk, which times as slow as the price, so
    the next go is refused again. That chunk outlasts the deadline: the
    watchdog answers each let-through (3 counted fallbacks, the cost of
    re-timing on such a machine) -- and nothing else. Dropping the price
    instead turned the gate off for the rest of the game."""
    from chess_anti_engine.uci.search import _MIN_CHUNK_PRICE_REFUSALS as n

    ev = _SlowEvaluator(SLOW_BATCH_S)
    w = _worker(ev, chunk=256, minibatch=SLOW_MINIBATCH)
    w.calibrate_chunk_model()
    price = w.fastest_min_chunk_ms()
    assert price is not None
    assert price > 85.0, price  # over movetime 100's 82 ms threshold: refused
    engine = Engine(w, options=EngineOptions())
    try:
        refused = []
        for _ in range(60):
            refused.append(_go_once(engine, out, "go movetime 100"))
            # A let-through's overrun ends before the next go (its busy
            # answer is #1756's, not this test's).
            time.sleep(0.02 if refused[-1] else 0.6)
        searched = [i for i, r in enumerate(refused) if not r]
        assert searched == [n, 3 * n + 1, 7 * n + 2], (searched, out.text()[-2000:])
        assert engine.bestmove_fallback_used == 3, out.text()[-2000:]
        now = w.fastest_min_chunk_ms()
        assert now is not None
        assert now > 85.0, now  # re-timed, still too slow: the gate still refuses
    finally:
        engine.close()




# -- GPU window 12 (#1763): the heal on production chunk sizes; a stale-low price --


def test_a_let_through_times_a_minimal_chunk_on_production_chunk_sizes(out: _Out) -> None:
    """GPU window 12, (d): the price was made stale (300 ms) AFTER a fast
    calibration, as the window's driver did -- so the chunk-time model is fast
    and sized the let-through's first chunk far above 32 sims (303 sims in
    69 ms on the GPU). No chunk landed in the 16-32-sim window
    `_note_chunk_time` prices from, the price stayed 300 ms and gos 10-20 were
    refused. The let-through's FIRST chunk is now a minimal chunk: the price
    heals at go 9 and every later go is searched."""
    from chess_anti_engine.uci.search import _MIN_CHUNK_PRICE_REFUSALS as n
    from chess_anti_engine.uci.search import _MIN_TIME_CAPPED_CHUNK

    w = _worker(_SlowEvaluator(0.0), chunk=2048, minibatch=None)
    w.calibrate_chunk_model()
    w._fastest_min_chunk = 300.0  # the stale price, as the window induced it
    chunks: list[int] = []
    real_note = w._note_chunk_time

    def note(completed: int, dt_ms: float) -> None:
        chunks.append(completed)
        real_note(completed, dt_ms)

    w._note_chunk_time = note  # type: ignore[method-assign]
    engine = Engine(w, options=EngineOptions())
    try:
        refused = [_go_once(engine, out, "go movetime 100") for _ in range(n + 1)]
        let_through = list(chunks)  # go 9's chunks
        refused += [_go_once(engine, out, "go movetime 100") for _ in range(20 - n - 1)]
        searched = [i for i, r in enumerate(refused) if not r]
        assert searched == list(range(n, 20)), (searched, chunks)
        assert let_through[0] == _MIN_TIME_CAPPED_CHUNK, let_through
        price = w.fastest_min_chunk_ms()
        assert price is not None
        assert price < 20.0, price
    finally:
        engine.close()


def test_a_healed_price_starts_the_schedule_over(out: _Out) -> None:
    """After a let-through heals the price, the next affordable go starts the
    gate's schedule over (`note_min_chunk_affordable`): a price that goes
    stale AGAIN is let through after 8 refusals, not after a doubled 16 (the
    healing let-through is not mistaken for one that timed nothing)."""
    from chess_anti_engine.uci.search import _MIN_CHUNK_PRICE_REFUSALS as n

    engine, w, _ev = _latched_engine()
    try:
        assert all(_go_once(engine, out, "go movetime 100") for _ in range(n))
        assert not _go_once(engine, out, "go movetime 100")  # the let-through heals
        assert not _go_once(engine, out, "go movetime 100")  # affordable
        w._fastest_min_chunk = 300.0  # stale again
        again = [_go_once(engine, out, "go movetime 100") for _ in range(n + 1)]
        assert again == [True] * n + [False], again
    finally:
        engine.close()


def test_only_the_let_throughs_first_chunk_is_minimal() -> None:
    """The cap is one chunk: the rest of a let-through search is sized as
    usual, and the next search is not capped (deterministic: a node bound
    under a long deadline)."""
    from chess_anti_engine.uci.search import _MIN_TIME_CAPPED_CHUNK
    from chess_anti_engine.uci.time_manager import Deadline

    w = _worker(_SlowEvaluator(0.0), chunk=256, minibatch=None)
    w.calibrate_chunk_model()
    chunks: list[int] = []
    real_note = w._note_chunk_time

    def note(completed: int, dt_ms: float) -> None:
        chunks.append(completed)
        real_note(completed, dt_ms)

    w._note_chunk_time = note  # type: ignore[method-assign]
    board = chess.Board(FEN)
    try:
        w._min_chunk_probe_pending = True  # the gate let this go through
        w.run(board, stop_event=threading.Event(), deadline=Deadline(60_000), max_nodes=600)
        assert chunks[0] == _MIN_TIME_CAPPED_CHUNK, chunks
        assert max(chunks[1:]) > 2 * _MIN_TIME_CAPPED_CHUNK, chunks
        w._min_chunk_probe_pending = False
        chunks.clear()
        w.reset_tree()
        w.run(board, stop_event=threading.Event(), deadline=Deadline(60_000), max_nodes=600)
        assert chunks[0] > 2 * _MIN_TIME_CAPPED_CHUNK, chunks
    finally:
        w.close()


def test_a_stale_low_price_refuses_nothing(out: _Out) -> None:
    """The price is the fastest minimal chunk ever timed: nothing re-prices
    it UPWARD. Calibrated fast, then the machine slows (35 ms per NN batch,
    a minimal chunk about 280 ms, over `go movetime 100`'s deadline): the gate
    refuses no go, and each is searched -- and overruns -- exactly as on main.
    The gate only ever removes searches main would make, never adds a refusal
    main would not; a stale-low price costs what main costs."""
    ev = _SlowEvaluator(0.0)
    w = _worker(ev, chunk=256, minibatch=SLOW_MINIBATCH)
    w.calibrate_chunk_model()
    low = w.fastest_min_chunk_ms()
    assert low is not None
    assert low < 60.0, low
    ev.delay_s = SLOW_BATCH_S  # the slowdown
    engine = Engine(w, options=EngineOptions())
    try:
        refused = []
        for _ in range(3):
            refused.append(_go_once(engine, out, "go movetime 100"))
            time.sleep(0.6)
        assert refused == [False, False, False], out.text()[-2000:]
        assert w.fastest_min_chunk_ms() == pytest.approx(low)
    finally:
        engine.close()
