"""A UCI engine for tests: what it says of a position follows from the position and the node count alone. ``write`` makes an executable
that speaks as Stockfish does to python-chess. ``CAE_STUB_DIES`` names a FEN's board part at which it dies."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path


def write(path: Path) -> Path:
    path.write_text(f"#!/bin/sh\nexec '{sys.executable}' -IB '{Path(__file__).resolve()}'\n")
    path.chmod(0o755)
    return path


def said(epd: str, nodes: int, moves: list[str]) -> tuple[int, str]:
    """(centipawns of the side to move, its move): the deeper search moves the score a little."""
    h = hashlib.sha256(epd.encode()).digest()
    return h[0] * 8 - 1024 + (nodes >= 20_000) * (h[1] % 21 - 10), sorted(moves)[h[2] % len(moves)]


def main() -> None:
    import chess

    board = chess.Board()
    for text in sys.stdin:
        word, _, rest = text.strip().partition(" ")
        if word == "uci":
            print("id name stub\nid author tests\noption name Threads type spin default 1 min 1 max 8\noption name Hash type spin default 16 min 1 max 64"
                  "\noption name SyzygyPath type string default <empty>\nuciok", flush=True)
        elif word == "isready":
            print("readyok", flush=True)
        elif word == "position":
            where, _, moves = rest.partition(" moves ")
            board = chess.Board() if where.startswith("startpos") else chess.Board(where.removeprefix("fen "))
            for u in moves.split():
                board.push_uci(u)
        elif word == "go":
            if os.environ.get("CAE_STUB_DIES") == board.board_fen():
                os._exit(9)
            nodes = int(rest.split()[rest.split().index("nodes") + 1])
            cp, move = said(board.epd(), nodes, [m.uci() for m in board.legal_moves])
            print(f"info depth 1 score cp {cp} nodes {nodes} pv {move}\nbestmove {move}", flush=True)
        elif word == "quit":
            return


if __name__ == "__main__":
    main()
