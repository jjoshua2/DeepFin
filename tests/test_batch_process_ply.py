"""Tests for the C per-ply recorder ``batch_process_ply``.

Checked against python-chess for game facts and against the identities that
define each numeric column; there is no in-tree Python reference recorder.
"""
from __future__ import annotations

from typing import Any, cast

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding import encode_position
from chess_anti_engine.encoding.cboard_encode import cboard_from_board_fast
from chess_anti_engine.moves import (
    POLICY_SIZE,
    move_to_index,
)

try:
    from chess_anti_engine.mcts._mcts_tree import batch_process_ply as _batch_process_ply
    HAS_C = True
except ImportError:
    _batch_process_ply = None
    HAS_C = False


def _require_batch_process_ply():
    assert _batch_process_ply is not None
    return _batch_process_ply


@pytest.mark.skipif(not HAS_C, reason="C extension not available")
def test_single_game_outputs_follow_their_definitions():
    """Each per-ply output of one game checked against its definition.

    Game facts (ply, side to move, legal moves, game over after the move) come
    from python-chess; the numeric columns are checked as the identities that
    define them, not against a second implementation.
    """
    board = chess.Board()
    cb = cboard_from_board_fast(board)
    legal_moves = list(board.legal_moves)
    legal_idx = sorted(move_to_index(m, board) for m in legal_moves)
    action = int(legal_idx[5])  # Pick an arbitrary legal move

    pol = np.random.RandomState(42).randn(POLICY_SIZE).astype(np.float32)
    wdl = np.array([0.3, 0.4, 0.3], dtype=np.float32)
    value = 0.05
    probs = np.abs(np.random.RandomState(43).randn(POLICY_SIZE).astype(np.float32))
    probs /= probs.sum()

    df_q_w, df_pol_s, df_min, df_slope = 4.8, 3.8, 0.09, 1.0

    batch_process_ply = _require_batch_process_ply()
    result = cast(Any, batch_process_ply(
        [cb],
        pol.reshape(1, -1), wdl.reshape(1, -1),
        np.array([action], dtype=np.int32),
        np.array([value], dtype=np.float64),
        probs.reshape(1, -1),
        1, df_q_w, df_pol_s, df_min, df_slope,
    ))
    (_c_x, _c_probs, c_wdl_net, c_wdl_search, c_priority,
     c_kl, c_q_delta, c_keep, c_mask, c_ply, c_pov, c_over) = result[:12]

    after = board.copy()
    after.push(next(m for m in legal_moves if move_to_index(m, board) == action))
    assert c_ply[0] == len(board.move_stack)
    assert c_pov[0] == (1 if board.turn == chess.WHITE else 0)
    assert c_over[0] == (1 if after.is_game_over() else 0)
    assert sorted(np.flatnonzero(c_mask[0]).tolist()) == legal_idx

    e = np.exp(wdl.astype(np.float64) - wdl.max())
    net = e / e.sum()
    np.testing.assert_allclose(c_wdl_net[0], net, atol=1e-6)

    # search WDL keeps the net's draw and clamps q to +-(1 - d)
    d = float(c_wdl_net[0][1])
    sw = c_wdl_search[0].astype(np.float64)
    assert float(sw[1]) == pytest.approx(d, abs=1e-7)
    assert float(sw.sum()) == pytest.approx(1.0, abs=1e-6)
    assert float(sw[0] - sw[2]) == pytest.approx(
        max(-(1.0 - d), min(1.0 - d, value)), abs=1e-6,
    )

    q_delta = value - float(net[0] - net[2])
    kl = float(c_kl[0])
    assert float(c_q_delta[0]) == pytest.approx(q_delta, abs=1e-5)
    assert kl >= 0.0
    priority = abs(q_delta) * df_q_w + kl * df_pol_s
    assert float(c_priority[0]) == pytest.approx(priority, rel=1e-5, abs=1e-5)
    assert float(c_keep[0]) == pytest.approx(
        max(df_min, min(1.0, priority * df_slope)), rel=1e-5, abs=1e-6,
    )


@pytest.mark.skipif(not HAS_C, reason="C extension not available")
def test_multi_game():
    """C function processes multiple games correctly."""
    n = 8
    boards = [chess.Board() for _ in range(n)]
    cboards = [cboard_from_board_fast(b) for b in boards]
    legal = cboards[0].legal_move_indices()

    pol = np.random.randn(n, POLICY_SIZE).astype(np.float32)
    wdl = np.random.randn(n, 3).astype(np.float32)
    actions = np.array([int(legal[i % len(legal)]) for i in range(n)], dtype=np.int32)
    values = np.random.randn(n).astype(np.float64) * 0.1
    probs = np.abs(np.random.randn(n, POLICY_SIZE).astype(np.float32))
    probs /= probs.sum(axis=1, keepdims=True)

    batch_process_ply = _require_batch_process_ply()
    result = batch_process_ply(
        cboards, pol, wdl, actions, values, probs,
        1, 4.8, 3.8, 0.09, 1.0,
    )
    x, p = result[0], result[1]
    mask, ply, pov = result[-4], result[-3], result[-2]

    assert x.shape == (n, 146, 8, 8)
    assert p.shape == (n, POLICY_SIZE)
    assert mask.shape == (n, POLICY_SIZE)
    assert ply.shape == (n,)
    assert all(mask[i].sum() == 20 for i in range(n))  # Starting position has 20 legal moves
    assert all(ply[i] == 0 for i in range(n))
    assert all(pov[i] == 1 for i in range(n))  # White to move


@pytest.mark.skipif(not HAS_C, reason="C extension not available")
def test_lc0_root_record_encoding_flag():
    """C fused record writer can store LC0-root input planes."""
    board = chess.Board()
    cb = cboard_from_board_fast(board)
    for uci in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]:
        move = chess.Move.from_uci(uci)
        cb.push_index(move_to_index(move, board))
        board.push(move)
    action = int(move_to_index(next(iter(board.legal_moves)), board))

    pol = np.zeros((1, POLICY_SIZE), dtype=np.float32)
    wdl = np.array([[0.2, 0.6, 0.2]], dtype=np.float32)
    probs = np.zeros((1, POLICY_SIZE), dtype=np.float32)
    probs[0, action] = 1.0

    batch_process_ply = _require_batch_process_ply()
    x, *_rest = batch_process_ply(
        [cb], pol, wdl,
        np.array([action], dtype=np.int32),
        np.array([0.0], dtype=np.float64),
        probs,
        0, 4.8, 3.8, 0.09, 1.0,
        1,
    )

    expected = encode_position(board, add_features=True, input_history_encoding="lc0_root")
    legacy = encode_position(board, add_features=True, input_history_encoding="legacy")
    np.testing.assert_allclose(x[0], expected, atol=0.0)
    assert not np.array_equal(x[0, :112], legacy[:112])


@pytest.mark.skipif(not HAS_C, reason="C extension not available")
def test_lc0_root_legacy_meta_mode_is_not_coerced_to_boolean():
    board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 37 1")
    cb = cboard_from_board_fast(board)
    action = int(move_to_index(next(iter(board.legal_moves)), board))
    pol = np.zeros((1, POLICY_SIZE), dtype=np.float32)
    wdl = np.zeros((1, 3), dtype=np.float32)
    probs = np.zeros((1, POLICY_SIZE), dtype=np.float32)
    probs[0, action] = 1.0

    batch_process_ply = _require_batch_process_ply()
    x, *_ = batch_process_ply(
        [cb], pol, wdl,
        np.array([action], dtype=np.int32),
        np.array([0.0], dtype=np.float64),
        probs,
        0, 4.8, 3.8, 0.09, 1.0,
        2,
    )

    ref = encode_position(board, add_features=True, input_history_encoding="lc0_root_legacy_meta")
    np.testing.assert_array_equal(x[0], ref)


@pytest.mark.skipif(not HAS_C, reason="C extension not available")
def test_game_over_detection():
    """C function detects checkmate."""
    # Scholar's mate position: 1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6 4. Qxf7#
    board = chess.Board()
    for uci in ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6"]:
        board.push(chess.Move.from_uci(uci))

    cb = cboard_from_board_fast(board)
    # Qxf7# is the checkmate move
    action = int(move_to_index(chess.Move.from_uci("h5f7"), board))

    pol = np.zeros((1, POLICY_SIZE), dtype=np.float32)
    wdl = np.array([[0.9, 0.05, 0.05]], dtype=np.float32)
    probs = np.zeros((1, POLICY_SIZE), dtype=np.float32)
    probs[0, action] = 1.0

    batch_process_ply = _require_batch_process_ply()
    result = batch_process_ply(
        [cb], pol, wdl,
        np.array([action], dtype=np.int32),
        np.array([0.9], dtype=np.float64),
        probs,
        0, 4.8, 3.8, 0.09, 1.0,
    )
    assert result[-1][0] == 1  # game_over = True
