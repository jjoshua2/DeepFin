"""The C encoders write EVERY element of their output row.

The leaf encoders used to memset the whole (112 + n_extra) x 64 row before
filling it (18% of the C search's samples). They now write each plane in full
instead -- constant planes with a fill, absent history slots and unused planes
as zeros -- so the output must not depend on what the buffer held before.

The classic failure of partial zeroing is a stale value from the PREVIOUS
leaf in a reused row: a plane that is set only conditionally (castling, ep,
repetition, colour, a sparse feature plane) and is not cleared in the other
case. So every entry point is run into a zeroed buffer, a NaN-filled buffer
and a row that last held a busy position with every element nonzero; all
three must be byte-identical. Values themselves are pinned against the Python
reference elsewhere (test_encode_optimization, test_encode_full_batch).
"""
from __future__ import annotations

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding import rep_fix
from chess_anti_engine.encoding._lc0_ext import CBoard, encode_full_batch
from chess_anti_engine.mcts import _mcts_tree as mt

_WIDTHS = (34, 63, 65, 67, 69, 71)  # v1, v2_threats, v3_see, v3_checks, v3_xray, v3_passers

# (start fen, uci moves); every prefix of each line is a test position, so
# history slots fill one at a time and the side to move alternates.
_LINES: tuple[tuple[str, str], ...] = (
    # repetition history: two- and threefold inside the 7-slot window
    (chess.STARTING_FEN, "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8 g1f3"),
    # en passant, both colours
    (chess.STARTING_FEN, "e2e4 a7a6 e4e5 d7d5 e5d6"),
    (chess.STARTING_FEN, "a2a3 e7e5 a3a4 e5e4 d2d4 e4d3"),
    # castling rights lost one by one, both sides castle
    ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", "e1g1 e8c8 g1h1 c8b8"),
    ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", "h8g8 a1b1 g8h8 b1a1 e8c8"),
    # promotions and under-promotions, both colours
    ("8/P6k/8/8/8/8/p6K/8 w - - 0 1", "a7a8q a2a1n a8a4 a1b3"),
    ("1n6/P7/7k/8/8/8/7p/K5N1 w - - 0 1", "a7b8r h2g1b b8b7 g1f2"),
    # long 50-move counters, both sides to move
    ("8/8/4k3/8/8/4K3/8/7R w - - 99 120", "h1h2 e6e7 h2h1"),
    ("8/8/4k3/8/8/4K3/7r/7R w - - 150 200", "h1g1 h2g2 g1h1 g2h2 h1g1"),
    # a busy middlegame (pins, hanging pieces, pawn tension, passers)
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
     "e2a6 b4c3 d2c3 e7c5 e1c1"),
    # sparse: bare kings
    ("8/8/4k3/8/8/4K3/8/8 b - - 0 1", "e6d6 e3d3"),
)


def _boards() -> list[CBoard]:
    out: list[CBoard] = []
    for fen, line in _LINES:
        b = chess.Board(fen)
        out.append(CBoard.from_board(b))
        for uci in line.split():
            b.push_uci(uci)
            out.append(CBoard.from_board(b))
    # busy first, then sparse, then busy again: a reused row must forget each
    out.sort(key=lambda cb: -bin(int(cb.occ_white) | int(cb.occ_black)).count("1"))
    return out[:3] + out[-3:] + out[3:-3]


@pytest.fixture(params=[False, True], ids=["rep_default", "rep_fix"])
def history_rep_fix(request: pytest.FixtureRequest):
    rep_fix.apply(request.param, boards_discarded=True)
    yield request.param
    rep_fix.apply(False, boards_discarded=True)


def _fill_nan(buf: np.ndarray) -> None:
    if buf.dtype == np.float32:
        buf.view(np.uint32)[...] = 0x7FC00001
    else:
        buf[...] = 0x7FC1  # a bf16 NaN


def _three_ways(encode, boards: list[CBoard], shape: tuple[int, ...], dtype) -> None:
    """encode(boards, out) into zeros, NaNs, and a row reused from a busy encode."""
    n = len(boards)
    zero = np.zeros((n, *shape), dtype)
    encode(boards, zero)
    nan = np.empty((n, *shape), dtype)
    _fill_nan(nan)
    encode(boards, nan)
    np.testing.assert_array_equal(nan.view(np.uint8), zero.view(np.uint8))

    # the busiest board's row with every zero replaced: no element is zero
    fill = np.float32(0.625) if dtype == np.float32 else np.uint16(0x3F20)
    junk = np.where(zero[0] == 0, fill, zero[0]).astype(dtype)
    row = np.empty((1, *shape), dtype)
    for i, cb in enumerate(boards):
        row[0] = junk
        encode([cb], row)
        assert row.tobytes() == zero[i].tobytes(), f"stale plane in reused row, board {i}: {cb.fen()}"
    # and the plain sequence: one row, encoded back to back (busy -> sparse -> busy)
    row[0] = junk
    for i, cb in enumerate(boards):
        encode([cb], row)
        assert row.tobytes() == zero[i].tobytes(), f"stale plane after board {i - 1}: {cb.fen()}"


@pytest.mark.usefixtures("history_rep_fix")
@pytest.mark.parametrize("hist_mode", [0, 1, 2])
@pytest.mark.parametrize("n_extra", list(_WIDTHS))
def test_encode_full_batch_ignores_prior_buffer_contents(hist_mode: int, n_extra: int) -> None:
    _three_ways(lambda bs, out: encode_full_batch(bs, out, hist_mode, n_extra),
                _boards(), (112 + n_extra, 8, 8), np.float32)


_MT_ENCODERS = (
    "batch_encode_146",
    "batch_encode_146_lc0_root",
    "batch_encode_146_lc0_root_legacy_meta",
    "batch_encode_146_bf16",
    "batch_encode_146_lc0_root_bf16",
    "batch_encode_146_lc0_root_legacy_meta_bf16",
)


@pytest.mark.usefixtures("history_rep_fix")
@pytest.mark.parametrize("name", list(_MT_ENCODERS))
@pytest.mark.parametrize("n_extra", [34, 63])
def test_search_module_batch_encoders_ignore_prior_buffer_contents(name: str, n_extra: int) -> None:
    """The _mcts_tree encoders (the C search's leaf path) are a separate
    compilation of the same fills; check them the same way."""
    dtype = np.uint16 if name.endswith("_bf16") else np.float32
    _three_ways(getattr(mt, name), _boards(), (112 + n_extra, 8, 8), dtype)
