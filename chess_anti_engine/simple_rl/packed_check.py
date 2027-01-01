"""What a player whose net is fed packed rows looks at before its first game: the planes that its compiled program makes of them.

The program gives out the planes that it has made and reads (``packed_forward.UNPACKED``). They are held, bit by bit, against what the live float
encoder writes for the same boards: for every batch size, because each has a program of its own, and on the device that the player plays on. The
answers of the net would not show a wrong bit of one plane: their limits are far wider than what it changes.

The boards are the collect's own openings and ``boards``: what openings do not have. Every plane is set somewhere and empty somewhere among them
(tests/test_packed_row.py)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import chess
import numpy as np

SHUFFLE = ("g1f3", "g8f6", "f3g1", "f6g8")
#: Nine attack e4, and four of the others: the counts stop at seven.
CROWD = "k7/8/2QNQ1Q1/2n3n1/2Q3Q1/2n3n1/2Q1Q1Q1/K7 w - - 0 1"
#: Random games from here: castling, captures and promotions, and a clock that runs to 100 and over.
STARTS = (chess.STARTING_FEN, "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", "4k3/P6P/8/8/8/8/p6p/4K3 w - - 0 1", "8/5k2/8/3R4/8/2K5/8/8 w - - 80 90")


def special() -> dict[str, chess.Board]:
    """Boards of which each has something that a plane tells."""
    found: dict[str, chess.Board] = {"start": chess.Board()}
    for rights in ("K", "Q", "k", "q", "KQkq", "Kq"):
        for side in "wb":
            found[f"castling {rights} {side}"] = chess.Board(f"r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R {side} {rights} - 3 9")
    for file in range(8):   # a pawn that can take on every file
        beside = "a" if file == 1 else "abcdefgh"[file - 1] if file else "b"
        for side, rank, back in (("b", 4, 2), ("w", 5, 7)):
            b = chess.Board(None)
            b.set_piece_at(chess.E1, chess.Piece.from_symbol("K"))
            b.set_piece_at(chess.E8, chess.Piece.from_symbol("k"))
            b.turn = side == "w"
            mover, taker = ("P", "p") if side == "b" else ("p", "P")
            square = chess.parse_square(f"{'abcdefgh'[file]}{rank}")
            b.set_piece_at(square, chess.Piece.from_symbol(mover))
            b.set_piece_at(chess.parse_square(f"{beside}{rank}"), chess.Piece.from_symbol(taker))
            b.ep_square = (square + chess.parse_square(f"{'abcdefgh'[file]}{back}")) // 2
            found[f"en passant {file} {side}"] = b
    for clock in (0, 1, 49, 50, 98, 99, 100, 101, 150):
        for side in "wb":
            found[f"clock {clock} {side}"] = chess.Board(f"8/5k2/8/3R4/8/2K5/8/8 {side} - - {clock} 120")
    for moves in range(1, 12):  # short histories, and repetitions of each slot
        b = chess.Board()
        for i in range(moves):
            b.push_uci(SHUFFLE[i % 4])
        found[f"shuffled {moves}"] = b
    b = chess.Board()
    for uci in (*SHUFFLE, *SHUFFLE, "e2e4", "g8f6", "g1f3", "f6g8", "f3g1"):   # repetitions from before a move that cannot be taken back
        b.push_uci(uci)
    found["repeated before a pawn move"] = b
    found |= {"a crowd": chess.Board(CROWD), "a crowd, black": chess.Board(CROWD.replace(" w ", " b ")),
              "pins": chess.Board("3rk3/8/b2q2b1/8/1b1PP3/2N1R3/3BK2r/3Rr3 w - - 0 1"), "discoveries": chess.Board("4k3/4N3/8/4R3/b7/1n6/2K5/8 w - - 0 1"),
              "double check": chess.Board("4k3/8/3N4/8/4R3/8/8/4K3 b - - 0 1"), "in check": chess.Board("4k3/8/8/8/4r3/8/3P1P2/4K3 w - - 0 1"),
              "pawns": chess.Board("4k3/pp3ppp/2p5/1P1pP3/P2P2pP/2P5/5PP1/4K3 w - - 0 1"), "pawns, black": chess.Board("4k3/pp3ppp/2p5/1P1pP3/P2P2pP/2P5/5PP1/4K3 b - - 0 1")}
    return found


def played(games: int, plies: int, seed: int, fens: Sequence[str] = (chess.STARTING_FEN,)) -> list[Any]:
    """Every position of random games, pushed in C as the search pushes: with the history, the clock and the repetitions of real play."""
    from chess_anti_engine.encoding._lc0_ext import CBoard

    rng, out = np.random.default_rng(seed), []
    for g in range(games):
        board = CBoard.from_board(chess.Board(fens[g % len(fens)]))
        for _ in range(plies):
            out.append(board.copy())
            legal = board.legal_move_indices()
            if not len(legal):
                break
            board.push_index(int(rng.choice(legal)))
    return out


def boards() -> list[Any]:
    """The same boards every time, about 480: the special ones, four random games, and short histories that are filled up."""
    from chess_anti_engine.encoding._lc0_ext import CBoard

    filled = played(1, 9, seed=2)
    for b in filled:
        b.set_history_fill(True)
    return [CBoard.from_board(b) for b in special().values()] + played(len(STARTS), 100, seed=1, fens=STARTS) + filled


class Unpacking:
    """Rows, and what every program has to make of them."""

    def __init__(self, openings: Sequence[chess.Board]) -> None:
        from chess_anti_engine.encoding._lc0_ext import CBoard
        from chess_anti_engine.encoding.packed_row import PLANES, encode_rows
        from chess_anti_engine.mcts._mcts_tree import batch_encode_146_lc0_root_legacy_meta

        held = [CBoard.from_board(b) for b in openings] + boards()
        self.words = encode_rows(held)
        self.live = np.empty((len(held), PLANES, 8, 8), dtype=np.float32)
        batch_encode_146_lc0_root_legacy_meta(held, self.live)

    def wrong(self, evaluator: Any, rows: int) -> list[int]:
        """The rows, by their number, of which the program for ``rows`` rows that ``evaluator`` plays with makes other planes than the encoder."""
        import torch

        kinds = {2: torch.int16, 4: torch.int32}
        found: list[int] = []
        for first in range(0, len(self.words), rows):
            at = np.arange(first, first + rows) % len(self.words)   # the last batch goes on with the first rows
            got = evaluator.unpacked(self.words[at])
            want = torch.from_numpy(self.live[at]).flatten(2).to(got.dtype)
            if got.shape != want.shape:
                raise ValueError(f"the net made planes of the shape {tuple(got.shape)}, and the encoder writes {tuple(want.shape)}")
            kind = kinds[got.element_size()]                        # by the bits: also the sign of a zero, and what is no number
            found += at[(got.contiguous().view(kind) != want.contiguous().view(kind)).flatten(1).any(1).numpy()].tolist()
        return sorted(set(found))
