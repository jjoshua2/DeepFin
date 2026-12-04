"""A clocked classic Gumbel chunk honours the deadline (#1750).

The deadline was checked only between chunks, and the classic chunk could not
be interrupted. A chunk sized from a wrong nps estimate -- the first chunk of
a fresh tree above all, which has no estimate of its own -- ran past the
deadline into the stall watchdog: 12 of 12 clocked gos at `movetime 50/100`
on CPU (two 7-man roots, with and without Syzygy). Now a clocked chunk gets a
`_DeadlineAbandon` handle: polled after each NN batch, it stops the chunk once
the next batch would end past the deadline.

That cannot help when ONE batch outlasts the deadline (a loaded CPU: 300-400 ms
per 16-sim batch against `go movetime 100`'s 70 ms). So a clocked go whose
deadline cannot pay for one minimal chunk, at the fastest this process has
timed, is answered at once from what is known instead of searched.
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
from chess_anti_engine.uci.search import (
    SearchResult,
    SearchWorker,
    _DeadlineAbandon,
    _deadline_cut_at,
)
from chess_anti_engine.uci.time_manager import Deadline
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


def test_the_abandon_handle_follows_the_phase() -> None:
    """A clocked phase gets the deadline handle; an open-ended phase keeps its
    stop event; an untimed or node-bounded chunk and `root_full_width` get
    none (their drain is unchanged)."""
    ev = _SlowEvaluator(0.0)
    w = _worker(ev)
    stop = threading.Event()
    try:
        clocked = w._chunk_abandon_event(stop, False, Deadline(100))
        assert isinstance(clocked, _DeadlineAbandon)
        assert w._deadline_abandon is clocked
        assert w._chunk_abandon_event(stop, True, Deadline(100)) is stop
        assert w._chunk_abandon_event(stop, False, Deadline(None)) is None
        assert w._chunk_abandon_event(stop, False) is None
    finally:
        w.close()
    full = _worker(ev, root_full_width=True)
    try:
        assert full._chunk_abandon_event(stop, False, Deadline(100)) is None
    finally:
        full.close()


def test_the_handle_fires_when_the_next_batch_would_end_past_the_deadline() -> None:
    """Fires once what is left before the deadline is no more than the reserve
    plus the last batch's duration (the time since the previous poll);
    otherwise the chunk goes on. Not on the go's stop: a timed move reads that
    between chunks, as before."""
    far = _DeadlineAbandon(Deadline(10_000), 5.0)
    time.sleep(0.03)  # a 30 ms "batch"
    assert not far.is_set()  # ~10 s left
    assert not far.fired
    near = _DeadlineAbandon(Deadline(60), 5.0)
    time.sleep(0.03)  # ~30 ms left <= 5 + ~30: the next batch would end past it
    assert near.is_set()
    assert near.fired
    stop = threading.Event()
    w = _worker(_SlowEvaluator(0.0))
    try:
        handle = w._chunk_abandon_event(stop, False, Deadline(10_000))
        assert isinstance(handle, _DeadlineAbandon)
        stop.set()
        assert not handle.is_set()  # the go's stop is read between chunks
        assert not handle.fired
    finally:
        w.close()


@pytest.mark.parametrize("deadline_ms", [50, 100])
def test_an_oversized_first_chunk_ends_by_its_deadline(
    monkeypatch: pytest.MonkeyPatch, deadline_ms: int,
) -> None:
    """The #1750 shape: the first chunk of a fresh tree is sized far beyond
    the clock (here the time cap is bypassed, as a wrong nps estimate does)
    and every NN batch takes 5 ms. The 2048-sim chunk is 128 batches, about
    640 ms; the search must answer by its deadline instead, with the chunk
    stopped for time and its completed simulations kept."""
    ev = _SlowEvaluator(0.005)
    w = _worker(ev)
    monkeypatch.setattr(w, "_time_capped_chunk", lambda chunk, _deadline, _nodes: chunk)
    board = chess.Board(FEN)
    try:
        t0 = time.monotonic()
        result = w.run(board, stop_event=threading.Event(), deadline=Deadline(deadline_ms),
                       max_nodes=None)
        wall_ms = (time.monotonic() - t0) * 1000.0
        assert chess.Move.from_uci(result.bestmove_uci) in board.legal_moves
        assert result.nodes > 0
        # Far below the uncut chunk's ~640 ms; loose enough for a loaded host.
        assert wall_ms < deadline_ms + 150, (wall_ms, result.nodes, ev.calls)
        assert ev.calls < 2048 // 16
        # The handle cut the chunk. The reason is `time_margin`, or `external`
        # when the deadline had already passed at the poll (a loaded host):
        # diagnostic only, nothing branches on the difference.
        assert w._deadline_abandon is not None
        assert w._deadline_abandon.fired
        assert w.last_stop_reason in ("time_margin", "external")
    finally:
        w.close()


class _ClockedEvaluator(_SpreadEvaluator):
    """Each NN batch advances a fake clock by ``batch_ms`` (no sleep): the cut
    point depends on the handle's rule only, never on the host's load."""

    def __init__(self, clock: list[float], batch_ms: float) -> None:
        self.clock, self.batch_s, self.calls = clock, batch_ms / 1000.0, 0

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> Any:
        self.clock[0] += self.batch_s
        self.calls += 1
        return super().evaluate_encoded(x, relations)


def test_a_cut_chunk_uses_its_deadline_less_the_reserve(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1763 review C, F3, on a fake clock (5 ms per batch, a 500 ms deadline,
    a 10 ms reserve): the oversized chunk is cut where the NEXT batch would
    end inside the reserve, i.e. at 485-490 ms -- not at about half the
    deadline (a handle that timed the whole chunk as "the last batch") and
    not past the reserve (a handle that ignored it: 495-500 ms)."""
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    ev = _ClockedEvaluator(clock, 5.0)
    w = _worker(ev)
    monkeypatch.setattr(w, "_time_capped_chunk", lambda chunk, _deadline, _nodes: chunk)
    board = chess.Board(FEN)
    try:
        start = clock[0]
        deadline = Deadline(500)
        result = w.run(board, stop_event=threading.Event(), deadline=deadline, max_nodes=None)
        used_ms = (clock[0] - start) * 1000.0
        assert w._deadline_abandon is not None
        assert w._deadline_abandon.fired
        assert 400.0 <= used_ms <= 492.0, (used_ms, result.nodes, ev.calls)
        assert result.nodes >= 0.8 * 500 / 5 * 16 * 0.9, result.nodes
    finally:
        w.close()


def test_an_untimed_chunk_runs_to_its_size() -> None:
    """Control: the same chunk under a node bound (no deadline) is not cut."""
    ev = _SlowEvaluator(0.0)
    w = _worker(ev, chunk=256)
    board = chess.Board(FEN)
    try:
        result = w.run(board, stop_event=threading.Event(), deadline=Deadline(None),
                       max_nodes=256)
        assert result.nodes >= 250
        assert w._deadline_abandon is None
    finally:
        w.close()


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
    32, 64, 64. A new sample, or a new topology, resets count and interval."""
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
        w._note_chunk_time(16, 310.0)  # a fresh sample (slower: the minimum stays)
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


def test_a_cut_chunk_that_proved_the_mate_is_a_mate_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1763 review C, N2: `go mate N` has a deadline (its implicit cap), so
    its chunks get the handle. A chunk the handle cut that proved the mate is
    a `mate` stop -- the witness restriction applies -- not `time_margin`."""
    from chess_anti_engine.moves import move_to_index

    board = chess.Board("8/8/8/7k/4RQ2/2K5/8/8 w - - 0 1")
    witness = int(move_to_index(next(iter(board.legal_moves)), board))

    def cut_at_once(handle: _DeadlineAbandon) -> bool:
        handle.fired = True
        return True

    def proven(self: SearchWorker, *_args: Any) -> int:
        self._mate_witness_action = witness
        return 2

    monkeypatch.setattr(_DeadlineAbandon, "is_set", cut_at_once)
    monkeypatch.setattr(SearchWorker, "_proven_mate_within", proven)
    w = _worker(_SlowEvaluator(0.0))
    try:
        w.run(board, stop_event=threading.Event(), deadline=Deadline(5_000), max_nodes=None,
              mate_moves=3)
        assert w._deadline_abandon is not None
        assert w._deadline_abandon.fired
        assert w.last_stop_reason == "mate"
    finally:
        w.close()


def test_a_machine_too_slow_for_the_gate_lets_gos_through_ever_more_rarely(out: _Out) -> None:
    """#1763 review C, G1: a machine that really is too slow for `go movetime
    100` (its timed minimal chunk spans several NN batches and is over the
    deadline; one batch fits). 60 gos in one game, no `ucinewgame`: searched
    exactly at gos 9, 26 and 59 (the back-off: 8, 16, 32 refusals) -- each
    searched go is cut by the deadline handle before it completes a minimal
    chunk, so the price stands and the gate goes on refusing. No go reaches
    the stall watchdog (no counted fallback). Dropping the price instead
    turned the gate off for the rest of the game."""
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
            time.sleep(0.02)
        searched = [i for i, r in enumerate(refused) if not r]
        assert searched == [n, 3 * n + 1, 7 * n + 2], (searched, out.text()[-2000:])
        assert engine.bestmove_fallback_used == 0, out.text()[-2000:]
        assert w.fastest_min_chunk_ms() == pytest.approx(price)
    finally:
        engine.close()


def _cutting_engine(monkeypatch: pytest.MonkeyPatch) -> tuple[Engine, SearchWorker]:
    """A real engine whose every clocked chunk is oversized (the time cap
    bypassed, as a wrong nps estimate does) on a 5 ms-per-batch evaluator:
    the deadline handle must cut it."""
    w = _worker(_SlowEvaluator(0.005))
    monkeypatch.setattr(w, "_time_capped_chunk", lambda chunk, _deadline, _nodes: chunk)
    return Engine(w, options=EngineOptions()), w


@pytest.mark.parametrize("go", [
    "go movetime 300",
    "go wtime 3000 btime 3000",
    "go wtime 3000 btime 3000 winc 100 binc 100",
    "go nodes 100000 movetime 300",
    "go depth 40 movetime 300",
    "go mate 9 movetime 300",
])
def test_every_clocked_route_records_a_deadline_cut(
    monkeypatch: pytest.MonkeyPatch, out: _Out, go: str,
) -> None:
    """#1763 review C, H1 (Codex P2): `last_deadline_cut` -- which the GPU
    window reads -- is set by the handle itself when it fires. It was set only
    where the run loop relabelled the stop reason, so under `go movetime`
    (`fixed_time_margin`: the loop already reads `time_margin`) a cut was
    never recorded (C: 10 of 10)."""
    engine, w = _cutting_engine(monkeypatch)
    try:
        assert not _go_once(engine, out, go)
        assert w._deadline_abandon is not None
        assert w._deadline_abandon.fired
        assert w.last_deadline_cut is True
    finally:
        engine.close()


def test_a_cut_after_ponderhit_is_recorded(monkeypatch: pytest.MonkeyPatch, out: _Out) -> None:
    """H1, the ponder route: the phase after `ponderhit` is clocked and gets
    the handle; its cut is recorded too."""
    engine, w = _cutting_engine(monkeypatch)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5"))
        engine.dispatch(parse_command("go ponder movetime 300"))
        time.sleep(0.1)
        engine.dispatch(parse_command("ponderhit"))
        assert len(out.wait_bestmoves(1, timeout=60.0)) == 1, out.text()
        assert w.last_deadline_cut is True
    finally:
        engine.close()


def test_the_debug_line_reports_the_previous_cut(monkeypatch: pytest.MonkeyPatch, out: _Out) -> None:
    """The per-go debug line says whether the previous search was cut."""
    engine, _w = _cutting_engine(monkeypatch)
    try:
        engine.dispatch(parse_command("debug on"))
        _go_once(engine, out, "go movetime 300")
        _go_once(engine, out, "go movetime 300")
        lines = [ln for ln in out.text().splitlines() if "debug: minimal chunk price" in ln]
        assert lines[-1].endswith("previous search cut at its deadline: yes"), lines
    finally:
        engine.dispatch(parse_command("debug off"))
        engine.close()


# -- GPU window 12 (#1763): the heal on production chunk sizes; the cut at the watchdog --


def test_a_let_through_times_a_minimal_chunk_on_production_chunk_sizes(out: _Out) -> None:
    """GPU window 12, (d): the price was made stale (300 ms) AFTER a fast
    calibration, as the window's driver did -- so the chunk-time model is fast
    and sizes the let-through's first chunk far above 32 sims (303 sims in
    69 ms on the GPU). No chunk landed in the 16-32-sim window
    `_note_chunk_time` prices from, the price stayed 300 ms and gos 10-20 were
    refused. The let-through's first chunk is now a minimal chunk itself: the
    price heals at go 9 and every later go is searched."""
    from chess_anti_engine.uci.search import _MIN_CHUNK_PRICE_REFUSALS as n
    from chess_anti_engine.uci.search import _MIN_TIME_CAPPED_CHUNK

    w = _worker(_SlowEvaluator(0.0), chunk=2048, minibatch=None)
    w.calibrate_chunk_model()
    w._fastest_min_chunk = 300.0  # the stale price, as the window induced it
    first_chunks: list[int] = []
    real_note = w._note_chunk_time

    def note(completed: int, dt_ms: float) -> None:
        if len(first_chunks) < 64:
            first_chunks.append(completed)
        real_note(completed, dt_ms)

    w._note_chunk_time = note  # type: ignore[method-assign]
    engine = Engine(w, options=EngineOptions())
    try:
        refused = [_go_once(engine, out, "go movetime 100") for _ in range(n + 1)]
        let_through = list(first_chunks)  # go 9's chunks
        refused += [_go_once(engine, out, "go movetime 100") for _ in range(20 - n - 1)]
        searched = [i for i, r in enumerate(refused) if not r]
        assert searched == list(range(n, 20)), (searched, first_chunks)
        # Only its FIRST chunk is minimal; the rest of the search is sized as usual.
        assert let_through[0] == _MIN_TIME_CAPPED_CHUNK, let_through
        assert max(let_through[1:]) > 2 * _MIN_TIME_CAPPED_CHUNK, let_through
        price = w.fastest_min_chunk_ms()
        assert price is not None
        assert price < 20.0, price
    finally:
        engine.close()


def _deadline(deadline_ms: int, *, watchdog_ms: float | None, floor_ms: float | None,
              start: float = 100.0) -> Deadline:
    return Deadline(
        deadline_ms, now=start,
        watchdog_at=None if watchdog_ms is None else start + watchdog_ms / 1000.0,
        stall_floor_s=None if floor_ms is None else floor_ms / 1000.0,
    )


@pytest.mark.parametrize(("deadline_ms", "watchdog_ms", "floor_ms", "base_ms", "reserve_ms", "cut_ms"), [
    (20, None, None, 0.0, 0.4, 19.6),      # no watchdog known: the deadline less the reserve
    (20, 42.0, 300.0, 0.0, 0.4, 31.0),     # movetime 50 at overhead 30: 42 - 11
    (22, 42.0, 300.0, 0.0, 0.44, 32.0),    # movetime 50 at overhead 16: 42 - 10
    (60, 1962.0, 300.0, 0.0, 1.2, 275.0),  # 2 s clock, first chunk: the stall rule, 300 - 25
    (2000, 9000.0, 300.0, 1900.0, 25.0, 2175.0),  # long move, last chunk began at 1.9 s
    (20, 20.0, 300.0, 0.0, 0.4, 19.6),     # the watchdog AT the deadline: as before
])
def test_the_cut_point_is_the_watchdogs_moment_less_a_finish_margin(
    deadline_ms: int, watchdog_ms: float | None, floor_ms: float | None,
    base_ms: float, reserve_ms: float, cut_ms: float,
) -> None:
    d = _deadline(deadline_ms, watchdog_ms=watchdog_ms, floor_ms=floor_ms)
    cut = _deadline_cut_at(d, reserve_ms, d.start_s + base_ms / 1000.0)
    assert cut is not None
    assert (cut - d.start_s) * 1000.0 == pytest.approx(cut_ms, abs=1e-6)


def test_a_chunk_runs_past_its_soft_deadline_until_the_watchdogs_moment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPU window 12, (b), on a fake clock (5 ms per batch): `movetime 50` at
    overhead 30 -- deadline 20 ms, the watchdog's last moment 42 ms. The
    oversized chunk is now cut where the next batch would end past 31 ms
    (42 less an 11 ms finish margin), not at the 20 ms deadline: main's
    chunks ran to 29 ms there and the watchdog answered none of them."""
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    ev = _ClockedEvaluator(clock, 5.0)
    w = _worker(ev)
    monkeypatch.setattr(w, "_time_capped_chunk", lambda chunk, _deadline, _nodes: chunk)
    board = chess.Board(FEN)
    try:
        start = clock[0]
        deadline = _deadline(20, watchdog_ms=42.0, floor_ms=300.0, start=start)
        w.run(board, stop_event=threading.Event(), deadline=deadline, max_nodes=None)
        used_ms = (clock[0] - start) * 1000.0
        assert w._deadline_abandon is not None
        assert w._deadline_abandon.fired
        assert 26.0 <= used_ms <= 31.5, used_ms
    finally:
        w.close()


@pytest.mark.parametrize(("go", "lo_ms", "hi_ms"), [
    ("go movetime 300", 275.0, 290.0),            # 292 - 11; was 270 - 5.4
    ("go wtime 3000 btime 3000", 270.0, 280.0),   # the stall rule: 300 - 25
])
def test_the_engine_hands_its_watchdog_to_the_chunk_cut(
    monkeypatch: pytest.MonkeyPatch, out: _Out, go: str, lo_ms: float, hi_ms: float,
) -> None:
    """The go's Deadline carries the armed watchdog's last moment and stall
    floor, so the production cut point is the watchdog's, on each route."""
    engine, w = _cutting_engine(monkeypatch)
    seen: list[Deadline] = []
    real_run = w.run

    def run(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["deadline"])
        return real_run(*args, **kwargs)

    monkeypatch.setattr(w, "run", run)
    try:
        assert not _go_once(engine, out, go)
        (deadline,) = seen
        assert deadline.watchdog_at is not None
        assert deadline.stall_floor_s == pytest.approx(0.3)
        handle = w._deadline_abandon
        assert handle is not None
        assert handle.fired
        assert handle.cut_at is not None
        cut_ms = (handle.cut_at - deadline.start_s) * 1000.0
        assert lo_ms <= cut_ms <= hi_ms, cut_ms
        assert engine.bestmove_fallback_used == 0, out.text()
    finally:
        engine.close()


def test_a_later_chunks_stall_rule_counts_from_the_last_completed_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watchdog's stall rule counts from the last completed chunk (its
    heartbeat), so the cut does too. Fake clock, 5 ms per 16-sim batch,
    1024-sim chunks (320 ms), deadline 500 ms, watchdog far: chunk 1 ends at
    320 ms; chunk 2 may run to the stall moment 320 + 300 = 620 ms less the
    25 ms margin, not to 500 ms (a base frozen at the clock start)."""
    clock = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    ev = _ClockedEvaluator(clock, 5.0)
    w = _worker(ev, chunk=1024)
    monkeypatch.setattr(w, "_time_capped_chunk", lambda chunk, _deadline, _nodes: chunk)
    board = chess.Board(FEN)
    try:
        start = clock[0]
        deadline = _deadline(500, watchdog_ms=5000.0, floor_ms=300.0, start=start)
        w.run(board, stop_event=threading.Event(), deadline=deadline, max_nodes=None)
        used_ms = (clock[0] - start) * 1000.0
        assert w._deadline_abandon is not None
        assert w._deadline_abandon.fired
        assert 585.0 <= used_ms <= 601.0, used_ms  # a frozen base: about 490
    finally:
        w.close()
