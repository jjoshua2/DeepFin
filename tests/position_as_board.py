"""``board_of``: a `Position` (the search root since #1831 slice 7) replayed as
a python-chess board -- its root FEN, then every move -- for test doubles and
oracles that still speak python-chess. A python-chess board is copied as is."""
from __future__ import annotations

import chess

from chess_anti_engine.position import Position


def board_of(root: Position | chess.Board) -> chess.Board:
    if isinstance(root, chess.Board):
        return root.copy(stack=True)
    start = root.copy()
    for _ in root.move_history():
        start.pop()
    board = chess.Board(start.fen(en_passant="fen"))
    for uci in root.move_history():
        board.push_uci(uci)
    return board
