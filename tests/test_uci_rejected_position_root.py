"""A rejected FEN must never be searched: the next go answers 0000 without
touching the tree, and the next VALID position is served normally.

The search intercepted is the UseVL PUCT chunker (it was the walker pool until
that was deleted, #1786): a PUCT descent expands the tree the checks below read.
"""
from __future__ import annotations

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding import input_plane_count
from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.moves.encode import move_to_index
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchWorker
from tests.position_as_board import board_of

_OLD_FEN = "rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 2"
_INVALID_FENS = ["invalid w - - 0 1", "8/8/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1"]


class _Evaluator:
    def __init__(self):
        child = chess.Board(_OLD_FEN)
        child.push_uci("g1f3")
        self.black_action = move_to_index(chess.Move.from_uci("e5e4"), child)

    def evaluate_encoded(self, x, relations=None):
        del relations
        pol = np.zeros((len(x), 4672), np.float32)
        pol[:, self.black_action] = 12
        return pol, np.zeros((len(x), 3), np.float32)

    # The 2-slot in-place API the UseVL chunker needs.
    n_slots = 2
    _bufs = tuple(np.zeros((64, input_plane_count("v1"), 8, 8), np.float32) for _ in range(2))

    def get_input_buffer(self, bsz, slot=0):
        return self._bufs[slot][:bsz]

    def evaluate_inplace_async(self, bsz, *, slot=0):
        pol, wdl = self.evaluate_encoded(self._bufs[slot][:bsz])
        return pol, wdl, None


def _join(engine):
    assert engine._search_thread is not None
    engine._search_thread.join(timeout=10)
    assert not engine._search_thread.is_alive()


def _searched_engine(mode):
    worker = SearchWorker(
        _Evaluator(), device="cpu", chunk_sims=16,
        gumbel_cfg=GumbelConfig(input_extra_features="v1", input_history_encoding=mode,
                                add_noise=False),
    )
    engine = Engine(worker)
    engine.dispatch(parse_command("setoption name UseVL value true"))
    assert worker.realized_search_path() == "pucv"
    engine.dispatch(parse_command("position fen " + _OLD_FEN))
    engine.dispatch(parse_command("go nodes 64"))
    _join(engine)
    assert worker._tree is not None
    assert worker._root_id is not None
    child = worker._tree.find_child(
        worker._root_id, move_to_index(chess.Move.from_uci("g1f3"), chess.Board(_OLD_FEN)),
    )
    assert child >= 0
    assert worker._tree.is_expanded(child)
    black_board = chess.Board(_OLD_FEN)
    black_board.push_uci("g1f3")
    action = move_to_index(chess.Move.from_uci("e5e4"), black_board)
    assert worker._tree.find_child(child, action) >= 0
    actions, _ = worker._tree.get_children_visits(worker._root_id)
    assert len(actions) == 20
    assert set(map(int, actions)) == set(map(int, CBoard.from_board(chess.Board()).legal_move_indices()))
    return engine, worker


@pytest.mark.parametrize("mode", ["legacy", "lc0_root", "lc0_root_legacy_meta"])
@pytest.mark.parametrize("fen", _INVALID_FENS)
def test_rejected_fen_answers_0000_and_never_reaches_the_tree(mode, fen, monkeypatch, capsys):
    engine, worker = _searched_engine(mode)
    old_board = board_of(engine._position).copy()
    captured = []
    try:
        capsys.readouterr()
        engine.dispatch(parse_command("position fen " + fen))
        assert board_of(engine._position) == old_board  # the previous position, kept
        assert engine._force_tree_reset is False
        assert "position: rejected" in capsys.readouterr().out
        assert worker._pucv is not None

        def capture(*, tree, root_cboard, **_kw):
            captured.append((tree, root_cboard.fen()))
            raise RuntimeError("intercept before native descent")

        monkeypatch.setattr(worker._pucv, "run", capture)
        engine.dispatch(parse_command("go nodes 1"))
        out = capsys.readouterr().out
        assert "go refused: the last position command was rejected" in out
        assert out.strip().splitlines()[-1] == "bestmove 0000"
        assert captured == []  # nothing was searched
        # The next valid position is served by a normal search again.
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go nodes 1"))
        _join(engine)
        assert len(captured) == 1
        assert captured[0][1] == CBoard.from_board(chess.Board()).fen()
    finally:
        engine.close()


def test_valid_same_fen_keeps_useful_tree_reuse(monkeypatch):
    engine, worker = _searched_engine("legacy")
    old_tree = worker._tree
    captured = []
    try:
        engine.dispatch(parse_command("position fen " + _OLD_FEN))
        assert worker._pucv is not None

        def capture(*, tree, root_cboard, **_kw):
            captured.append((tree, root_cboard.fen()))
            raise RuntimeError("intercept before native descent")

        monkeypatch.setattr(worker._pucv, "run", capture)
        engine.dispatch(parse_command("go nodes 1"))
        _join(engine)
        assert len(captured) == 1
        assert captured[0][0] is old_tree
        assert captured[0][1] == CBoard.from_board(chess.Board(_OLD_FEN)).fen()
    finally:
        engine.close()
