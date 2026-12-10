"""python-chess's board constants as plain integers, without python-chess
(#1831 slice 9).

The modules that bind ``chess`` lazily (`chess_anti_engine.utils.lazy_chess`)
read these instead at import time, so building their tables does not import
python-chess. Each value is python-chess's own definition: squares
``a1 = 0 .. h8 = 63`` (file-major within a rank), ``WHITE = True``,
piece types ``PAWN = 1 .. KING = 6``. ``tests/test_uci_no_pychess.py`` checks
every name against python-chess.
"""
from __future__ import annotations

WHITE = True
BLACK = False

PAWN = 1
KNIGHT = 2
BISHOP = 3
ROOK = 4
QUEEN = 5
KING = 6
PIECE_TYPES = (PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING)

A1, H1, A8, H8 = 0, 7, 56, 63
SQUARES = tuple(range(64))
BB_SQUARES = tuple(1 << sq for sq in SQUARES)
BB_FILES = tuple(0x0101_0101_0101_0101 << f for f in range(8))


def square(file_index: int, rank_index: int) -> int:
    """python-chess ``chess.square``."""
    return rank_index * 8 + file_index


def square_file(sq: int) -> int:
    """python-chess ``chess.square_file``."""
    return sq & 7


def square_rank(sq: int) -> int:
    """python-chess ``chess.square_rank``."""
    return sq >> 3
