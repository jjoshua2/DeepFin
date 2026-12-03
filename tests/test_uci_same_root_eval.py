"""#1729: an identical `position` re-sent keeps the root's cached NN eval.

Re-sending the same position re-roots the tree on the same node
(`advance_root` with no move). That used to drop the root eval, so a `go`
with no time to search or evaluate (`go wtime 1`) found no prior for a board
the engine had just evaluated and played its first legal move.
"""
from __future__ import annotations

import sys
import threading
from types import SimpleNamespace

import chess
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.moves import move_to_index
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.time_manager import Deadline
from tests.test_uci_mate_witness import _CheckSeeker, _gumbel
from tests.test_uci_time_forfeits import _Out

_NET_MOVE = "e2e4"  # the prior's argmax; the first legal move is g1h3


@pytest.fixture
def out(monkeypatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


def _worker() -> SearchWorker:
    board = chess.Board()
    return SearchWorker(_CheckSeeker(board, {_NET_MOVE: 6.0}), device="cpu", chunk_sims=8,
                        n_walkers=1, gumbel_cfg=_gumbel())


def test_a_no_move_reroot_keeps_the_root_eval_and_a_move_drops_it() -> None:
    board = chess.Board()
    assert next(iter(board.legal_moves)).uci() != _NET_MOVE
    worker = _worker()
    try:
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(30_000),
                   max_nodes=256)
        assert worker._root_pol_key == board.fen()
        assert worker.advance_root(board.copy(), [])
        assert worker._root_pol_key == board.fen()
        assert worker._root_pol_logits is not None
        assert worker._root_wdl_logits is not None
        assert worker.root_policy_bestmove(board) == _NET_MOVE
        # A real move re-roots on another position: its eval is not this one's.
        tree, root = worker._tree, worker._root_id
        assert tree is not None
        assert root is not None
        expanded = [m for m in board.legal_moves
                    if (cid := tree.find_child(root, int(move_to_index(m, board)))) >= 0
                    and tree.is_expanded(cid)]
        assert expanded
        assert worker.advance_root(board.copy(), [expanded[0]])
        assert worker._root_pol_key is None
        assert worker._root_pol_logits is None
    finally:
        worker.close()


def test_go_wtime_1_on_a_resent_position_answers_from_its_prior(out) -> None:
    """The issue's sequence: a short search caches the root eval, the same
    position is re-sent, then a go with 1 ms on the clock (no search, no time
    for a fresh eval). Main answered `source=first_legal move=g1h3`."""
    engine = Engine(_worker())
    try:
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go nodes 4"))
        assert len(out.wait_bestmoves(1)) == 1
        start = len(out.lines)
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go wtime 1 btime 1 winc 0 binc 0"))
        assert out.wait_bestmoves(2)[-1] == _NET_MOVE, out.text()
        text = "\n".join(out.lines[start:])
        assert "clock too short to search" in text
        assert f"source=root_policy move={_NET_MOVE}" in text
    finally:
        engine.close()
