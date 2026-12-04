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
from chess_anti_engine.uci.search import SearchResult, SearchWorker, _DeadlineAbandon
from chess_anti_engine.uci.time_manager import Deadline
from tests.test_uci_info_line_protocol import _SpreadEvaluator
from tests.test_uci_time_forfeits import _mock_worker, _Out

FEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R2QKB1R w KQ - 0 9"


class _SlowEvaluator(_SpreadEvaluator):
    """`_SpreadEvaluator` that takes ``delay_s`` per NN batch (a slow device)."""

    def __init__(self, delay_s: float) -> None:
        self.delay_s = delay_s
        self.calls = 0

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> Any:
        time.sleep(self.delay_s)
        self.calls += 1
        return super().evaluate_encoded(x, relations)


def _worker(ev: _SlowEvaluator, *, chunk: int = 2048, root_full_width: bool = False) -> SearchWorker:
    w = SearchWorker(
        ev, device="cpu", chunk_sims=chunk, n_walkers=1,
        gumbel_cfg=GumbelConfig(simulations=chunk, topk=16, temperature=0.0, add_noise=False,
                                root_full_width=root_full_width),
    )
    w._minibatch_size = 16  # many NN batches per chunk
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
        assert w.last_stop_reason == "time_margin"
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
