"""Encoding helpers for CBoard objects (C-accelerated chess boards)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

import chess_anti_engine.encoding._lc0_ext as _lc0_ext
from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.encoding.features import extra_feature_plane_count
from chess_anti_engine.ext_check import refuse_fallback
from chess_anti_engine.encoding.lc0 import (
    c_input_history_mode as lc0_root_history_mode,
    normalize_lc0_history_encoding,
)

if TYPE_CHECKING:
    import chess
else:  # python-chess only when a chess.<name> is first used (utils/lazy_chess)
    from chess_anti_engine.utils import lazy_chess as chess


def cboard_from_board_fast(board: chess.Board) -> CBoard:
    """Fast CBoard construction from python-chess Board via from_raw.

    Extracts board state as raw integers on the Python side, then passes
    them to CBoard.from_raw() which skips all Python attribute access in C.
    History is not populated — use for MCTS hot paths where history is built
    incrementally via copy() + push_index().
    """
    cr = int(board.castling_rights)
    castling = 0
  # Column-aligned bitfield decoding; keep single-line form intentionally.
    if cr & (1 << 7):  castling |= 1  # noqa: E701  WK_CASTLE — H1
    if cr & (1 << 0):  castling |= 2  # noqa: E701  WQ_CASTLE — A1
    if cr & (1 << 63): castling |= 4  # noqa: E701  BK_CASTLE — H8
    if cr & (1 << 56): castling |= 8  # noqa: E701  BQ_CASTLE — A8
    return CBoard.from_raw(
        int(board.pawns), int(board.knights), int(board.bishops),
        int(board.rooks), int(board.queens), int(board.kings),
        int(board.occupied_co[chess.WHITE]),
        int(board.occupied_co[chess.BLACK]),
        1 if board.turn else 0,
        castling,
        -1 if board.ep_square is None else int(board.ep_square),
        int(board.halfmove_clock),
    )


def encode_cboard(
    cb: CBoard,
    *,
    input_history_encoding: str | None = None,
    input_extra_features: str | None = None,
) -> np.ndarray:
    """Encode a CBoard into (C, 8, 8) float32 (C = 146 v1 / 175 v2_threats).

    Uses the fused ``CBoard.encode_full()``. A board without it (a stale
    build) is refused. (The reference composition ``CBoard.encode_planes()``
    + the features extension that used to stand in for it was removed with
    the Python reference route, 2026-12-16.)
    """
    hist_enc = normalize_lc0_history_encoding(input_history_encoding)
    n_extra = extra_feature_plane_count(input_extra_features)
    encode_full = getattr(cb, "encode_full", None)
    if encode_full is None:
        refuse_fallback(
            "encode_cboard", "CBoard.encode_full",
            "CBoard.encode_planes() + per-board feature planes",
        )
    return encode_full(lc0_root_history_mode(hist_enc), n_extra)


def encode_cboard_batch(
    boards: Sequence[CBoard],
    *,
    input_history_encoding: str | None = None,
    input_extra_features: str | None = None,
) -> np.ndarray:
    """Encode N CBoards into (N, C, 8, 8) float32 (C = 146 v1 / 175 v2_threats).

    Uses the module-level C ``encode_full_batch`` (one Python->C call into a
    contiguous buffer). A stale build that lacks the symbol is refused.
    """
    n_extra = extra_feature_plane_count(input_extra_features)
    n_planes = 112 + n_extra
    n = len(boards)
    if n == 0:
        return np.empty((0, n_planes, 8, 8), dtype=np.float32)

    hist_mode = lc0_root_history_mode(input_history_encoding)
    encode_full_batch = getattr(_lc0_ext, "encode_full_batch", None)
    if encode_full_batch is None:
        refuse_fallback(
            "encode_cboard_batch", "_lc0_ext.encode_full_batch",
            "stacking per-board encode_cboard results",
        )
    out = np.empty((n, n_planes, 8, 8), dtype=np.float32)
    encode_full_batch(boards, out, hist_mode, n_extra)
    return out
