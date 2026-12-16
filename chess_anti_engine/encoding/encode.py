from __future__ import annotations
# C extensions are imported under `if TYPE_CHECKING or _HAS_*_C_EXT:` guards.
# Every call site re-checks the matching `_HAS_*_C_EXT` flag — pylint cannot
# model this coupled invariant.
from typing import TYPE_CHECKING

import numpy as np

from chess_anti_engine.ext_check import CCoreIncompleteError, incomplete_message

from .lc0 import (
    _HAS_LC0_C_EXT,
    encode_lc0_reduced,
    normalize_lc0_history_encoding,
    uses_lc0_root_history,
)

if TYPE_CHECKING:
    import chess
else:  # python-chess only when a chess.<name> is first used (utils/lazy_chess)
    from chess_anti_engine.utils import lazy_chess as chess

if TYPE_CHECKING or _HAS_LC0_C_EXT:
    from .lc0 import encode_lc0_full_c
from .features import (
    _HAS_C_EXT,
    EXTRA_FEATURE_VERSIONS,
    extra_feature_plane_count,
    normalize_extra_features_encoding,
)

if TYPE_CHECKING or _HAS_C_EXT:
    from .features import extra_feature_planes_c

# Module-level imports for fused C path (avoid per-call import overhead)
if TYPE_CHECKING or _HAS_LC0_C_EXT:
    from .lc0 import _c_encode_piece_planes, _check_repetitions, _write_metadata_planes
if TYPE_CHECKING or _HAS_C_EXT:
    from .features import _c_compute


def _encode_lc0_planes(
    board: chess.Board,
    *,
    use_full_lc0: bool,
    input_history_encoding: str | None = None,
) -> np.ndarray:
    if use_full_lc0:
        if _HAS_LC0_C_EXT:
            return encode_lc0_full_c(board, input_history_encoding=input_history_encoding)
        # No stand-in: the pure-Python piece-plane fallback was removed with
        # the Python route (restore commit 1eb529ca).
        raise CCoreIncompleteError(incomplete_message(
            "encode_position", ["_lc0_ext.encode_piece_planes"],
        ))
    return encode_lc0_reduced(board)


def input_plane_count(input_extra_features: str | None = None) -> int:
    """Total input channels: 112 LC0 planes + the extra-feature block."""
    return 112 + extra_feature_plane_count(input_extra_features)


def check_encode_buffer_planes(
    out: np.ndarray, input_extra_features: str | None, *, where: str,
) -> None:
    """Assert an encode output buffer has the channel count the config implies.

    The C batch encoders take the number of feature planes from the OUTPUT
    BUFFER (``n_extra = PyArray_DIM(out, 1) - 112``) and never see
    ``input_extra_features`` at all; the shape check in C accepts either 146 or
    175 and then trusts the buffer. So a buffer sized by one source of truth and
    a config saying something else produce a silently different encoding rather
    than an error — the exact "value accepted, then ignored" shape (encoding
    audit E4). Call this wherever the buffer comes from somewhere other than the
    config: the evaluator's pinned slot pool, a shared-memory view, a caller.

    ``where`` names the call site in the message; it is the only thing that
    distinguishes one failure from another.
    """
    want = input_plane_count(input_extra_features)
    got = int(out.shape[1]) if out.ndim >= 2 else -1
    if got != want:
        raise ValueError(
            f"{where}: encode buffer has {got} planes but "
            f"input_extra_features={input_extra_features!r} implies {want}. "
            "The C batch encoders infer the feature version from the buffer, so "
            "this would encode a different plane layout instead of failing "
            "(encoding audit E4)."
        )


def version_for_input_planes(n: int) -> str:
    """Reverse of :func:`input_plane_count`: the extra-features version at ``n`` planes.

    Searches the registered ``EXTRA_FEATURE_VERSIONS`` for the one whose total
    input-plane count equals ``n`` (146→v1, 175→v2_threats, 179→v3_checks).
    Raises ``ValueError`` for any plane count no registered version produces.
    """
    target = int(n)
    for version in EXTRA_FEATURE_VERSIONS:
        if input_plane_count(version) == target:
            return version
    known = {input_plane_count(v): v for v in EXTRA_FEATURE_VERSIONS}
    raise ValueError(
        f"no extra-features version has {target} input planes; "
        f"known counts {known}"
    )


def _extra_feature_planes(
    board: chess.Board, *, input_extra_features: str | None = None,
) -> np.ndarray:
    if _HAS_C_EXT:
        return extra_feature_planes_c(board, version=input_extra_features)
    # No stand-in: ``features.extra_feature_planes_fast`` is a test/golden
    # oracle only since the Python route was removed (restore commit 1eb529ca).
    raise CCoreIncompleteError(incomplete_message(
        "encode_position", ["_features_ext.compute_extra_features"],
    ))


def _apply_feature_dropout(
    planes: np.ndarray,
    *,
    feature_dropout_p: float,
    rng: np.random.Generator | None,
) -> None:
    if feature_dropout_p <= 0.0:
        return
    if rng is None:
        rng = np.random.default_rng()
    if float(rng.random()) < float(feature_dropout_p):
        planes[...] = 0.0


def encode_position(
    board: chess.Board,
    *,
    add_features: bool = True,
    feature_dropout_p: float = 0.0,
    rng: np.random.Generator | None = None,
    use_full_lc0: bool = True,
    input_history_encoding: str | None = None,
    input_extra_features: str | None = None,
) -> np.ndarray:
    """Encode a position into (C, 8, 8) float32.

    By default this produces the spec target shape:
    - LC0 full 112-plane input (8 history steps)
    - plus the extra classical feature planes (34 for v1, 63 for v2_threats)
    => total 146 (v1) or 175 (v2_threats) planes.

    `use_full_lc0=False` keeps the earlier reduced encoder for debugging.

    Parameters
    - feature_dropout_p: probability of zeroing ALL extra feature planes.
    - input_extra_features: extra-feature version ("v1" default, "v2_threats").
    """
    base = _encode_lc0_planes(
        board,
        use_full_lc0=use_full_lc0,
        input_history_encoding=input_history_encoding,
    )
    if not add_features:
        return base

    feat_arr = _extra_feature_planes(board, input_extra_features=input_extra_features)
    _apply_feature_dropout(
        feat_arr,
        feature_dropout_p=feature_dropout_p,
        rng=rng,
    )

    return np.concatenate([base, feat_arr], axis=0)


def encode_position_into(
    board: chess.Board,
    out: np.ndarray,
    *,
    add_features: bool = True,
    feature_dropout_p: float = 0.0,
    rng: np.random.Generator | None = None,
    use_full_lc0: bool = True,
    input_history_encoding: str | None = None,
    input_extra_features: str | None = None,
) -> None:
    """Encode a position directly into a pre-allocated (C, 8, 8) buffer
    (C = 146 for v1, 175 for v2_threats).

    Avoids intermediate allocations and np.concatenate.  When C extensions
    are available, extracts bitboards once and passes them to both the LC0
    encoder and the features encoder, halving Python attribute access overhead.
    """
    out[...] = 0.0

    hist_enc = normalize_lc0_history_encoding(input_history_encoding)
    extra_version = normalize_extra_features_encoding(input_extra_features)
    if (
        use_full_lc0
        and not uses_lc0_root_history(hist_enc)
        and _HAS_LC0_C_EXT
        and _HAS_C_EXT
        and add_features
    ):
  # Fast fused path: extract bitboards once, pass to both C extensions.
        _encode_fused_c(board, out, feature_dropout_p=feature_dropout_p, rng=rng,
                        input_extra_features=extra_version)
        return

  # Fallback: delegate to existing functions, copy into out.
    base = _encode_lc0_planes(
        board,
        use_full_lc0=use_full_lc0,
        input_history_encoding=hist_enc,
    )
    base_planes = base.shape[0]
    out[:base_planes] = base

    if not add_features:
        return

    feat = _extra_feature_planes(board, input_extra_features=extra_version)
    _apply_feature_dropout(
        feat,
        feature_dropout_p=feature_dropout_p,
        rng=rng,
    )

    out[base_planes:base_planes + feat.shape[0]] = feat


def encode_position_fused(
    board: chess.Board, *, input_extra_features: str | None = None,
) -> np.ndarray:
    """Fused encode_position: single allocation, no concatenate."""
    out = np.zeros((input_plane_count(input_extra_features), 8, 8), dtype=np.float32)
    encode_position_into(board, out, add_features=True,
                         input_extra_features=input_extra_features)
    return out


def encode_positions_batch(
    boards: list[chess.Board],
    *,
    add_features: bool = True,
    feature_dropout_p: float = 0.0,
    rng: np.random.Generator | None = None,
    input_history_encoding: str | None = None,
    input_extra_features: str | None = None,
) -> np.ndarray:
    """Encode multiple positions into a single pre-allocated (N, C, 8, 8) array.

    Avoids N per-position allocations + np.stack overhead.
    """
    n = len(boards)
    c = input_plane_count(input_extra_features) if add_features else 112
    out = np.zeros((n, c, 8, 8), dtype=np.float32)
    for i, b in enumerate(boards):
        if add_features:
            encode_position_into(b, out[i], add_features=True,
                                 feature_dropout_p=feature_dropout_p, rng=rng,
                                 input_history_encoding=input_history_encoding,
                                 input_extra_features=input_extra_features)
        else:
            out[i] = encode_position(b, add_features=add_features,
                                     feature_dropout_p=feature_dropout_p, rng=rng,
                                     input_history_encoding=input_history_encoding,
                                     input_extra_features=input_extra_features)
    return out


def _encode_fused_c(
    board: chess.Board,
    out: np.ndarray,
    *,
    feature_dropout_p: float = 0.0,
    rng: np.random.Generator | None = None,
    input_extra_features: str | None = None,
) -> None:
    """Fused C-accelerated encoding: extract bitboards once for both LC0 + features.

    Writes 112 + n_extra planes into out (must be (C, 8, 8) float32).
    """
    turn = board.turn
    us = turn

  # ── Extract bitboards once for current position ──
    occ_w = int(board.occupied_co[chess.WHITE])
    occ_b = int(board.occupied_co[chess.BLACK])
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    kings = board.kings
    ep_square = board.ep_square

    stack = board._stack
    stack_len = len(stack)

  # ── LC0 piece planes (history) ──
    bbs_list: list[int] = []
    turns_list: list[int] = []
    n_steps = 0

    for hist_idx in range(8):
        if hist_idx == 0:
            turn_h = turn
            h_occ_w, h_occ_b = occ_w, occ_b
            h_pawns, h_knights, h_bishops = pawns, knights, bishops
            h_rooks, h_queens, h_kings = rooks, queens, kings
        else:
            si = stack_len - hist_idx
            if si < 0:
                break
            s = stack[si]
            turn_h = s.turn
            h_occ_w = s.occupied_w
            h_occ_b = s.occupied_b
            h_pawns, h_knights, h_bishops = s.pawns, s.knights, s.bishops
            h_rooks, h_queens, h_kings = s.rooks, s.queens, s.kings

        turns_list.append(1 if turn_h == chess.WHITE else 0)
        us_occ = h_occ_w if turn_h == chess.WHITE else h_occ_b
        them_occ = h_occ_b if turn_h == chess.WHITE else h_occ_w
        bbs_list.extend(
            bb & occ
            for occ in (us_occ, them_occ)
            for bb in (h_pawns, h_knights, h_bishops, h_rooks, h_queens, h_kings)
        )
        n_steps += 1

    bbs_arr = np.array(bbs_list, dtype=np.uint64)
    turns_arr = np.array(turns_list, dtype=np.int32)
    planes = _c_encode_piece_planes(bbs_arr, turns_arr, n_steps)
    out[:n_steps * 12] = planes

  # ── Repetition planes ──
    _check_repetitions(board, stack, stack_len, n_steps, out, 103)

  # ── Metadata planes ──
    _write_metadata_planes(out, board)

  # ── Feature planes (reuse already-extracted bitboards) ──
    us_occ_cur = occ_w if us == chess.WHITE else occ_b
    them_occ_cur = occ_b if us == chess.WHITE else occ_w

    piece_types_bb = (pawns, knights, bishops, rooks, queens, kings)
    pieces_us = np.array(
        [bb & us_occ_cur for bb in piece_types_bb], dtype=np.uint64
    )
    pieces_them = np.array(
        [bb & them_occ_cur for bb in piece_types_bb], dtype=np.uint64
    )

    occupied = occ_w | occ_b
    us_kings_bb = kings & us_occ_cur
    them_kings_bb = kings & them_occ_cur
    king_sq_us = int(us_kings_bb).bit_length() - 1 if us_kings_bb else -1
    king_sq_them = int(them_kings_bb).bit_length() - 1 if them_kings_bb else -1
    turn_white = (turn == chess.WHITE)
    ep_sq_int = ep_square if ep_square is not None else -1

    feat = _c_compute(pieces_us, pieces_them, occupied,
                      king_sq_us, king_sq_them, turn_white, ep_sq_int,
                      extra_feature_plane_count(input_extra_features))

    _apply_feature_dropout(
        feat,
        feature_dropout_p=feature_dropout_p,
        rng=rng,
    )

    out[112:] = feat
