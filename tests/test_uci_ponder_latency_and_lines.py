"""Pondering, as the GUI sees it: how fast ``ponderhit`` / ``stop`` are
answered, and what the ponder phase prints.

1. Latency. A ponder phase has no deadline, so its chunks were never
   time-capped: a ``ponderhit`` or ``stop`` landing mid-chunk waited for the
   whole uninterruptible chunk -- 300-550 ms of a 2048-sim chunk on CPU, on a
   clock that is already running. Ponderhit at 1000 ms left (at-once
   territory) answered 287 ms later. The ponder phase now sizes every chunk to
   fit the deadline of the move that ponderhit would start.
2. Info lines. The ponder search's root is the board BEFORE the predicted
   reply, and its lines were printed as they were: a PV starting with the
   opponent's move (illegal in the position the GUI sent) and a score from the
   opponent's side. They are now re-expressed for the GUI's position.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import chess
import pytest

from chess_anti_engine.mcts.gumbel_c import _realized_candidate_width
from chess_anti_engine.moves import index_to_move
from chess_anti_engine.position import from_fen, startpos
from chess_anti_engine.uci.engine import Engine, _ponder_line_for_gui
from chess_anti_engine.uci.search import (
    _BOOTSTRAP_NPS_PER_MS,
    _MIN_TIME_CAPPED_CHUNK,
    SearchResult,
    SearchWorker,
)
from chess_anti_engine.uci.subprocess_client import LineReader
from chess_anti_engine.uci.subprocess_client import send_line as send
from chess_anti_engine.uci.time_manager import Deadline, SearchLimits
from tests.test_uci_smoke import _make_tiny_checkpoint, _spawn_engine
from tests.test_uci_time_forfeits import _bare_worker, _feed, _tiny_worker

# -- latency ------------------------------------------------------------------


def test_the_latency_cap_fits_chunks_to_the_cap() -> None:
    w = _bare_worker(2048)
    # No model yet: this search's own nps, then the bootstrap rate.
    assert w._latency_capped_chunk(2048, 50.0, total_nodes=1000, elapsed_ms=1000) == 50
    assert w._latency_capped_chunk(2048, 50.0, 0, 0) == int(_BOOTSTRAP_NPS_PER_MS * 50.0)
    # A fitted model: 6 ms fixed + 0.5 ms per sim.
    _feed(w, [(16, 14.0), (64, 38.0), (256, 134.0), (32, 22.0), (128, 70.0)])
    fit = w._latency_capped_chunk(2048, 100.0, 0, 0)
    assert fit == w._sims_for_ms(100.0 / w._chunk_overrun_hi())
    assert _MIN_TIME_CAPPED_CHUNK < fit < 200
    # Never below the minimal chunk, never above the chunk asked for.
    assert w._latency_capped_chunk(2048, 0.0, 0, 0) == _MIN_TIME_CAPPED_CHUNK
    assert w._latency_capped_chunk(64, 10_000.0, 0, 0) == 64
    # With a Gumbel config the floor is the full-width chunk: the smallest
    # chunk whose sequential halving still ranks all topk root candidates
    # (a 16-sim chunk ranks 8 -- the same 8 top-prior moves every chunk).
    w._cfg = SimpleNamespace(topk=32)
    assert w._latency_capped_chunk(2048, 0.0, 0, 0) == 63
    assert w._latency_capped_chunk(48, 0.0, 0, 0) == 48
    assert _realized_candidate_width(63, 32, 40) == 32 > _realized_candidate_width(62, 32, 40)
    w._cfg = SimpleNamespace(topk=4)
    assert w._latency_capped_chunk(2048, 0.0, 0, 0) == _MIN_TIME_CAPPED_CHUNK
    # Root-parallel Gumbel keeps its schedule-sized chunk.
    w._rpg_pool = object()
    assert w._latency_capped_chunk(8192, 0.0, 0, 0) == 8192


def test_a_capped_open_ended_search_runs_small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _tiny_worker()
    asked: list[int] = []
    real = worker._run_one_chunk

    def spy(chunk: int, *a: Any, **kw: Any) -> Any:
        asked.append(int(chunk))
        return real(chunk, *a, **kw)

    monkeypatch.setattr(worker, "_run_one_chunk", spy)
    stop = threading.Event()

    def on_chunk(_total: int) -> None:
        if len(asked) >= 6:
            stop.set()

    try:
        # Calibrate the model, then a ponder-like search: no deadline, no node bound.
        worker.calibrate_chunk_model()
        cap_ms = 5.0
        limit = max(worker._full_width_chunk_sims(),
                    worker._sims_for_ms(cap_ms / worker._chunk_overrun_hi()) or 0)
        asked.clear()
        worker.run(chess.Board(), stop_event=stop, deadline=Deadline(None), max_nodes=None,
                   on_chunk=on_chunk, chunk_ms_cap=cap_ms)
        assert asked
        assert max(asked) <= limit < 64  # ChunkSims is 64: every chunk was capped
        # Uncapped, the same search asks for whole ChunkSims chunks.
        asked.clear()
        stop.clear()
        worker.reset_tree()
        worker.run(chess.Board(), stop_event=stop, deadline=Deadline(None), max_nodes=None,
                   on_chunk=on_chunk)
        assert max(asked) == 64
    finally:
        worker.close()


def _engine_with_recording_worker() -> tuple[Engine, MagicMock]:
    worker = MagicMock(spec=SearchWorker)
    worker.run.return_value = SearchResult(bestmove_uci="e7e5", ponder_uci=None, nodes=16,
                                           pv=("e7e5",), score_cp=0)
    return Engine(worker=worker), worker


def test_a_ponder_phase_caps_its_chunks_at_the_real_moves_deadline_and_clock_share() -> None:
    engine, worker = _engine_with_recording_worker()
    engine._pending_real_limits = SearchLimits(deadline_ms=37, optimum_ms=25)
    engine._pending_real_budget_ms = 470  # the clock less MoveOverheadMs
    engine._run_one_phase(SearchLimits(ponder=True), is_ponder=True, root=startpos())
    # A low clock: the move's own deadline binds (a quarter of the clock, 117 ms,
    # let the wait overspend a 37 ms move).
    assert worker.run.call_args.kwargs["chunk_ms_cap"] == 37.0
    # A deadline above a quarter of the clock: the quarter binds.
    engine._pending_real_limits = SearchLimits(deadline_ms=4000, optimum_ms=2500)
    engine._pending_real_budget_ms = 10_000
    engine._run_one_phase(SearchLimits(ponder=True), is_ponder=True, root=startpos())
    assert worker.run.call_args.kwargs["chunk_ms_cap"] == pytest.approx(0.25 * 10_000)
    engine._pending_real_limits = SearchLimits(deadline_ms=37, optimum_ms=25)
    # No budget recorded: the real move's deadline.
    engine._pending_real_budget_ms = None
    engine._run_one_phase(SearchLimits(ponder=True), is_ponder=True, root=startpos())
    assert worker.run.call_args.kwargs["chunk_ms_cap"] == 37.0
    # Ponder with no clock to come (`go ponder nodes N`, `go ponder infinite`): uncapped.
    engine._pending_real_limits = SearchLimits(max_nodes=100)
    engine._run_one_phase(SearchLimits(ponder=True), is_ponder=True, root=startpos())
    assert worker.run.call_args.kwargs["chunk_ms_cap"] is None
    # The real phase is capped by its own deadline, not by this.
    engine._pending_real_limits = SearchLimits(deadline_ms=37)
    engine._pending_real_budget_ms = 470
    engine._run_one_phase(SearchLimits(deadline_ms=500), is_ponder=False, root=startpos())
    assert worker.run.call_args.kwargs["chunk_ms_cap"] is None


def test_a_ponder_phase_ranks_the_predicted_reply_first_in_its_info() -> None:
    engine, worker = _engine_with_recording_worker()
    engine._popped_ponder_move = chess.Move.from_uci("e7e5")
    engine._run_one_phase(SearchLimits(ponder=True), is_ponder=True, root=from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"))
    assert worker.run.call_args.kwargs["info_lead_move"] == "e7e5"
    engine._run_one_phase(SearchLimits(deadline_ms=500), is_ponder=False, root=startpos())
    assert worker.run.call_args.kwargs["info_lead_move"] is None


def test_info_lines_rank_the_lead_move_first_with_its_own_line() -> None:
    """The search ranks lines by visits; with ``info_lead_move`` the named root
    move's own line (its Q, its PV) is rank 1 -- the line a ponder phase needs
    while the opponent's favourite is another reply. Search unchanged."""
    after_e4 = chess.Board()
    after_e4.push_uci("e2e4")
    runs = {}
    lead_move = ""
    for lead in (None, "lead"):
        worker = _tiny_worker()
        lines: list[tuple[tuple[str, ...], int]] = []

        def info_cb(**kw: Any) -> None:
            if kw.get("pv") and kw.get("multipv") in (None, 1):
                lines.append((tuple(kw["pv"]), int(kw["score_cp"])))  # noqa: B023

        try:
            if lead is None:
                result = worker.run(after_e4, stop_event=threading.Event(), deadline=Deadline(None),
                                    max_nodes=512, info_cb=info_cb)
                assert worker._tree is not None
                assert worker._root_id is not None
                acts, vis = worker._tree.get_children_visits(worker._root_id)
                ranked = sorted(zip(vis.tolist(), acts.tolist(), strict=True), reverse=True)
                # A reply the search visited well but does not prefer.
                lead_move = next(
                    index_to_move(int(a), after_e4).uci() for v, a in ranked[1:] if v >= 4
                )
            else:
                result = worker.run(after_e4, stop_event=threading.Event(), deadline=Deadline(None),
                                    max_nodes=512, info_cb=info_cb,
                                    info_lead_move=lead_move)
            runs[lead] = (result, lines)
        finally:
            worker.close()
    assert lead_move
    plain, led = runs[None], runs["lead"]
    assert plain[0].bestmove_uci == led[0].bestmove_uci != lead_move  # search unchanged
    assert plain[1][-1][0][0] != lead_move
    assert led[1], "no info line"
    assert led[1][-1][0][0] == lead_move
    assert len(led[1][-1][0]) >= 2  # its own continuation, re-expressible for the GUI


# -- info lines ---------------------------------------------------------------


def test_a_ponder_line_is_re_expressed_for_the_guis_position() -> None:
    # Led by the predicted reply: stripped, and from our side.
    assert _ponder_line_for_gui(
        "e7e5", pv=("e7e5", "g1f3", "b8c6"), score_cp=-40, score_mate=None,
        wdl=(200, 500, 300), seldepth=5,
    ) == (("g1f3", "b8c6"), 40, None, (300, 500, 200), 4)
    # They mate in 3 (the reply is their first move): we are mated in 2.
    assert _ponder_line_for_gui(
        "e7e5", pv=("e7e5", "a2a3", "d8h4"), score_cp=0, score_mate=3, wdl=None, seldepth=None,
    ) == (("a2a3", "d8h4"), 0, -2, None, None)
    # They are mated in 2: we mate in 2.
    assert _ponder_line_for_gui(
        "g8h8", pv=("g8h8", "a1a8"), score_cp=0, score_mate=-2, wdl=None, seldepth=2,
    ) == (("a1a8",), 0, 2, None, 1)
    # The reply alone: no continuation to print.
    assert _ponder_line_for_gui(
        "e7e5", pv=("e7e5",), score_cp=10, score_mate=None, wdl=None, seldepth=1,
    ) is None
    # Led by another reply: not this position's line.
    assert _ponder_line_for_gui(
        "e7e5", pv=("d7d5", "e4d5"), score_cp=10, score_mate=None, wdl=None, seldepth=2,
    ) is None
    assert _ponder_line_for_gui(
        "e7e5", pv=(), score_cp=10, score_mate=None, wdl=None, seldepth=None,
    ) is None


def test_ponder_info_lines_are_legal_in_the_guis_position(tmp_path: Path) -> None:
    """The reply ``g8h8`` is forced, so every ponder line is led by it: the GUI
    must see the continuation ``a1a8`` and White's ``mate 1``, not Black's
    ``g8h8 a1a8`` / ``mate -1``."""
    proc = _spawn_engine(_make_tiny_checkpoint(tmp_path))
    reader = LineReader(proc)
    try:
        send(proc, "uci")
        reader.read_until("uciok")
        send(proc, "setoption name Ponder value true")
        send(proc, "isready")
        reader.read_until("readyok", timeout_s=120.0)
        fen = "6k1/8/6K1/8/8/8/8/R7 b - - 0 1"
        send(proc, f"position fen {fen} moves g8h8")
        send(proc, "go ponder wtime 10000 btime 10000")
        time.sleep(1.5)
        send(proc, "stop")
        lines = reader.read_until("bestmove", timeout_s=30.0)
        gui = chess.Board(fen)
        gui.push_uci("g8h8")
        pv_lines = [line for line in lines if line.startswith("info ") and " pv " in line]
        assert pv_lines, lines
        for line in pv_lines:
            board = gui.copy()
            for uci in line.split(" pv ")[1].split():
                assert chess.Move.from_uci(uci) in board.legal_moves, (line, board.fen())
                board.push_uci(uci)
        assert any(" score mate 1 pv a1a8" in line for line in pv_lines), pv_lines
        assert not any(" score mate -" in line for line in pv_lines), pv_lines
        send(proc, "quit")
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)
