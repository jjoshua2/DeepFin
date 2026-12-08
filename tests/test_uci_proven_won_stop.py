"""What survives of the proven-won-root stop (#1747) after the walker pool's
deletion (#1786).

The stop itself fired only on the walker path (the walker pool kept expanding
below a tablebase node, so the #1734 no-growth stop never fired) and is deleted
with it. Two guarantees it shared with the classic path stay pinned here: a
growing classic proven root keeps its clock, and a stop's note survives the
final emissions' dedup.
"""
from __future__ import annotations
from chess_anti_engine.uci.search import _as_position

import threading
import time
from typing import Any

import chess
import pytest

from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.time_manager import Deadline
from tests.test_uci_mate_witness import _mate_worker

# Kxb2 goes into KRvK (the 3-man fixture): the only proving move.
TB_ONE = "k7/8/8/8/8/8/1r6/K6R w - - 0 1"


def test_a_growing_classic_proven_root_keeps_its_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review D, F-3: #1734 Q5's growing classic proven root (a shorter mate
    could still change `score mate N`) keeps its clock."""
    from tests.test_uci_mate_witness import _proven_root_worker

    worker, board = _proven_root_worker()
    nodes = [worker._tree_node_count()]

    def growing_chunk(_self: SearchWorker, *_args: Any, **_kwargs: Any) -> tuple[float, int]:
        nodes[0] += 8
        return 0.9, 8

    monkeypatch.setattr(SearchWorker, "_run_one_chunk", growing_chunk)
    monkeypatch.setattr(SearchWorker, "_tree_node_count", lambda _self: nodes[0])
    try:
        start = time.monotonic()
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(300),
                   max_nodes=None, root_moves=tuple(m.uci() for m in board.legal_moves))
        assert worker.last_stop_reason != "solved_root"
        assert time.monotonic() - start > 0.2
    finally:
        worker.close()


def test_a_note_survives_the_final_emissions_dedup() -> None:
    """Review D, F-2 (Codex P2 x2): when the stopping chunk also hit the
    periodic emission, the final emission repeats the same lines and was
    dropped as a duplicate -- with the stop's note (or #1747's measurement)
    in it. A new note is always printed; a repeat without one still is not."""
    worker = _mate_worker(fen=TB_ONE)
    board = chess.Board(TB_ONE)
    try:
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(None),
                   max_nodes=200)
        shown: list[dict[str, Any]] = []

        def show(**fields: Any) -> None:
            shown.append(fields)

        # The same lines as a periodic emission just showed (same ranking).
        worker._emit_pv_info(show, _as_position(board), 0.9, 200, 10, None, lead_move="a1b2")
        assert shown
        before = len(shown)
        worker._emit_pv_info(show, _as_position(board), 0.9, 200, 10, None, lead_move="a1b2")
        assert len(shown) == before  # same lines, no note: deduplicated as before
        worker._emit_pv_info(show, _as_position(board), 0.9, 200, 10, None, lead_move="a1b2",
                             note="proven won root: the proof fixes the move")
        assert any("proof fixes the move" in (f.get("string") or "") for f in shown[before:]), (
            shown[before:])
    finally:
        worker.close()
