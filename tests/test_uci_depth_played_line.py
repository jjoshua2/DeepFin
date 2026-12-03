"""`go depth N` on the classic path answers with a line of the depth asked.

The depth bound measured the visit leader's line while bestmove plays the
Gumbel survivor (#1707); the crafted-tree pins are in
`test_uci_solved_root_stops.py`. This is the deterministic end-to-end case
(its own module: importing `test_uci_mate_witness` from there is an import
cycle).
"""
from __future__ import annotations

import dataclasses
import threading

import chess
import pytest

from chess_anti_engine.mcts.gumbel import REPETITION_DRAW_RULES
from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.time_manager import Deadline
from tests.test_uci_mate_witness import _CheckSeeker, _gumbel

# Classic path, deterministic evaluator: on main the survivor d2e3 answered
# `go depth 6` with the 4-ply line d2e3 Kxe3 Re2 Kxe2 (K vs K) while the depth
# bound had measured the visit leader's line.
SURVIVOR_HANGS_THE_QUEEN = "8/5K2/8/8/8/5k2/1R1Q4/8 w - - 0 1"


@pytest.mark.parametrize("rule", sorted(REPETITION_DRAW_RULES))
def test_classic_go_depth_answers_with_a_line_of_the_depth_asked(rule: str) -> None:
    worker = SearchWorker(
        _CheckSeeker(), device="cpu", chunk_sims=64,
        gumbel_cfg=dataclasses.replace(_gumbel(), repetition_draw=rule),
    )
    try:
        result = worker.run(
            chess.Board(SURVIVOR_HANGS_THE_QUEEN), stop_event=threading.Event(),
            deadline=Deadline(60_000), max_nodes=6_000, max_depth=6,
        )
        assert worker.last_stop_reason == "max_depth"
        assert worker._root_solved_status() == 0
        assert len(result.pv) >= 6, result.pv
    finally:
        worker.close()
