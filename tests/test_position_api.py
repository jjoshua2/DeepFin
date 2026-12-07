"""Differential tests: chess_anti_engine.position against python-chess (#1831).

python-chess is the oracle here and ONLY here: the module under test must not
import it (``test_module_runs_with_chess_unimportable`` proves that in a child
process). Every comparison asks python-chess's public API the same question
and requires the same answer, after every ply of seeded random games from the
start position and the published perft positions, and on hand-built castling,
en-passant, promotion, clock, repetition and FEN-admission cases.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import chess
import pytest

from chess_anti_engine import position as P
from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.moves.encode import move_to_index

REPO_ROOT = Path(__file__).resolve().parents[1]

# https://www.chessprogramming.org/Perft_Results: Kiwipete (position 2), 3, 4,
# 4 mirrored (Black to move), 5 and 6.
PERFT_FENS = (
    "r3k2r/p1ppqpb1/bn2pnp1/3pP3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/3P1N2/PPP1NPPP/R4RK1 w - - 0 10",
)
START_FENS = (chess.STARTING_FEN, *PERFT_FENS)
GAMES_PER_START = 30
MAX_PLIES = 100


def _status_names(status: int, flags: type[chess.Status] | type[P.Status]) -> set[str]:
    return {str(flag.name) for flag in flags if flag and flag & status}


def _repetition_count(board: chess.Board) -> int:
    """python-chess has no count; the largest k with is_repetition(k)."""
    k = 1
    while board.is_repetition(k + 1):
        k += 1
    return k


def assert_same(pos: P.Position, board: chess.Board, *, claims: bool = False) -> None:
    """Every per-ply observable of the position API equals python-chess's."""
    where = board.fen(en_passant="fen")
    assert pos.fen() == board.fen(), where
    assert pos.fen(en_passant="fen") == board.fen(en_passant="fen"), where
    assert pos.board_fen() == board.board_fen(), where
    assert pos.turn == board.turn, where
    assert pos.halfmove_clock == board.halfmove_clock, where
    assert pos.fullmove_number == board.fullmove_number, where
    assert pos.ply() == board.ply(), where
    assert pos.ep_square == board.ep_square, where
    ucis = pos.legal_moves()
    assert len(ucis) == len(set(ucis)), where
    assert set(ucis) == {m.uci() for m in board.legal_moves}, where
    actions = pos.legal_actions()
    assert actions == sorted(actions), where
    # The action map against the repo's independent Python encoder.
    for move in board.legal_moves:
        assert pos.parse_uci(move.uci()) == move_to_index(move, board), (where, move.uci())
    assert [pos.uci(a) for a in actions] == ucis, where
    assert pos.is_check() == board.is_check(), where
    assert pos.is_checkmate() == board.is_checkmate(), where
    assert pos.is_stalemate() == board.is_stalemate(), where
    assert pos.is_insufficient_material() == board.is_insufficient_material(), where
    for color in (chess.WHITE, chess.BLACK):
        assert pos.has_insufficient_material(color) == board.has_insufficient_material(color), where
    assert pos.repetition_count() == _repetition_count(board), where
    assert pos.is_fifty_moves() == board.is_fifty_moves(), where
    assert pos.is_seventyfive_moves() == board.is_seventyfive_moves(), where
    assert pos.is_fivefold_repetition() == board.is_fivefold_repetition(), where
    assert pos.checkers() == int(board.checkers_mask()), where
    assert pos.move_history() == [m.uci() for m in board.move_stack], where
    if claims:
        assert pos.can_claim_fifty_moves() == board.can_claim_fifty_moves(), where
        assert pos.can_claim_threefold_repetition() == board.can_claim_threefold_repetition(), where
    for square in range(64):
        piece = board.piece_at(square)
        assert pos.piece_at(square) == (None if piece is None else piece.symbol()), (where, square)


def _play(pos: P.Position, board: chess.Board, uci: str, *, by_action: bool = False) -> None:
    move = chess.Move.from_uci(uci)
    if by_action:
        pos.push(move_to_index(move, board))
    else:
        pos.push(uci)
    board.push(move)


def _replay(fen: str, moves: list[str], *, claims: bool = True) -> tuple[P.Position, chess.Board]:
    pos, board = P.from_fen(fen), chess.Board(fen)
    assert_same(pos, board, claims=claims)
    for uci in moves:
        _play(pos, board, uci)
        assert_same(pos, board, claims=claims)
    return pos, board


# ── seeded random games ──────────────────────────────────────────────────────


@pytest.mark.parametrize("start", START_FENS)
def test_random_games_match_python_chess(start: str) -> None:
    rng = random.Random(f"position-api:{start}")
    plies = 0
    for game in range(GAMES_PER_START):
        pos, board = P.from_fen(start), chess.Board(start)
        fens = [board.fen(en_passant="fen")]
        assert_same(pos, board, claims=True)
        for ply in range(MAX_PLIES):
            if board.is_game_over(claim_draw=False):
                break
            legal = list(board.legal_moves)
            # Favour pawn moves a little, so double pushes and promotions come up.
            pawn_moves = [m for m in legal if board.piece_type_at(m.from_square) == chess.PAWN]
            move = rng.choice(pawn_moves if pawn_moves and rng.random() < 0.3 else legal)
            _play(pos, board, move.uci(), by_action=bool(ply % 2))
            fens.append(board.fen(en_passant="fen"))
            assert_same(pos, board, claims=board.halfmove_clock >= 98 or pos.repetition_count() > 1)
            plies += 1
            if rng.random() < 0.05:
                # pop + re-push restores the same position, and a copy is independent.
                twin = pos.copy()
                assert pos.pop() == move.uci()
                assert pos.fen(en_passant="fen") == fens[-2]
                pos.push(move.uci())
                assert twin.fen(en_passant="fen") == pos.fen(en_passant="fen")
                if twin.legal_actions():
                    twin.push(twin.legal_actions()[0])
                assert pos.fen(en_passant="fen") == fens[-1]
                assert_same(pos, board)
        # Unwind the whole game: every earlier position comes back exactly.
        for expected in reversed(fens[:-1]):
            pos.pop()
            assert pos.fen(en_passant="fen") == expected
        with pytest.raises(IndexError):
            pos.pop()
        del game
    assert plies >= GAMES_PER_START * 20, plies


# ── castling ────────────────────────────────────────────────────────────────

CASTLE_FEN = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
OPEN_CASTLE_FEN = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"


@pytest.mark.parametrize(("fen", "moves"), [
    (CASTLE_FEN, ["e1g1", "e8g8"]),
    (CASTLE_FEN, ["e1c1", "e8c8"]),
    (CASTLE_FEN, ["e1g1", "e8c8"]),
    (CASTLE_FEN, ["e1c1", "e8g8"]),
    # King moves lose both rights; a rook move loses its own.
    (OPEN_CASTLE_FEN, ["e1f1", "e8d8", "f1e1", "d8e8"]),
    (OPEN_CASTLE_FEN, ["h1g1", "a8b8", "g1h1", "b8a8"]),
    (OPEN_CASTLE_FEN, ["a1b1", "h8g8"]),
    # Rook captures on the corners remove the captured side's rights.
    (OPEN_CASTLE_FEN, ["a1a8", "e8d7", "h1h8"]),
    (OPEN_CASTLE_FEN, ["h1h8", "e8d7", "a1a8"]),
    (OPEN_CASTLE_FEN.replace(" w ", " b "), ["h8h1", "e1d2", "a8a1"]),
])
def test_castling_rights_and_moves(fen: str, moves: list[str]) -> None:
    _replay(fen, moves)


@pytest.mark.parametrize(("fen", "illegal"), [
    # Through check (f1 attacked), out of check, into check.
    ("4k3/8/8/8/8/8/5r2/4K2R w K - 0 1", "e1g1"),
    ("4k3/8/8/8/8/8/4r3/R3K3 w Q - 0 1", "e1c1"),
    ("4k3/8/8/8/8/8/6r1/4K2R w K - 0 1", "e1g1"),
    ("r3k3/8/8/8/8/8/8/3RK3 b q - 0 1", "e8c8"),
    # A piece between king and rook.
    ("4k3/8/8/8/8/8/8/R2QK3 w Q - 0 1", "e1c1"),
    ("4k3/8/8/8/8/8/8/RN2K3 w Q - 0 1", "e1c1"),
    # King-to-rook notation is not standard UCI castling (python-chess takes it).
    (OPEN_CASTLE_FEN, "e1h1"),
    (OPEN_CASTLE_FEN, "e1a1"),
])
def test_illegal_castling_is_rejected(fen: str, illegal: str) -> None:
    pos, board = _replay(fen, [])
    with pytest.raises(P.IllegalMoveError):
        pos.parse_uci(illegal)
    if illegal not in ("e1h1", "e1a1"):
        assert chess.Move.from_uci(illegal) not in board.legal_moves
    else:
        # Pinned divergence: python-chess reads king-to-rook as castling.
        assert chess.Move.from_uci(illegal) in board.legal_moves


def test_castling_through_a_full_game_prefix() -> None:
    _replay(chess.STARTING_FEN, ["e2e4", "e7e5", "f1c4", "f8c5", "g1f3", "g8f6", "e1g1", "d7d6",
                         "d2d3", "c8g4", "b1c3", "b8c6", "c1e3", "d8d7", "d1d2", "e8c8"])


# ── en passant ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("fen", "moves"), [
    # Plain capture, both colours.
    (chess.STARTING_FEN, ["e2e4", "a7a6", "e4e5", "d7d5", "e5d6"]),
    (chess.STARTING_FEN, ["a2a3", "e7e5", "a3a4", "e5e4", "d2d4", "e4d3"]),
    # Double push next to no capturer: square stored, not "legal".
    (chess.STARTING_FEN, ["e2e4"]),
    # Horizontal pin: both pawns leave the rank and expose the king.
    ("8/8/8/K2pP2r/8/8/8/7k w - d6 0 1", ["a5b6"]),
    ("8/2p5/8/KP5r/8/8/8/7k b - - 0 1", ["c7c5"]),
    # Capturer pinned on a diagonal: off the pin line illegal, along it legal.
    ("7b/8/8/3pP3/8/8/8/K6k w - d6 0 1", []),
    ("7b/8/8/4Pp2/8/8/8/K6k w - f6 0 1", ["e5f6"]),
    # The captured pawn shielded the king on a diagonal.
    ("b6k/8/8/3pP3/8/8/8/7K w - d6 0 1", []),
    # The ep capture removes the checking pawn.
    ("8/8/8/2k5/3Pp3/8/8/4K3 b - d3 0 1", ["e4d3"]),
    # Discovered check by the ep capture (rook behind the capturer's file).
    ("4k3/8/8/3pP3/8/8/8/4RK2 w - d6 0 1", ["e5d6"]),
    # Discovered check through the captured pawn's square.
    ("3qk3/8/8/3pP3/8/8/8/3K4 w - d6 0 1", []),
    # Double push that gives check; ep capture is the only non-king answer.
    ("8/8/8/8/1p6/8/P7/1K5k w - - 0 1", ["a2a4", "b4a3"]),
])
def test_en_passant_cases(fen: str, moves: list[str]) -> None:
    _replay(fen, moves)


# ── promotions ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("promotion", ["q", "r", "b", "n"])
@pytest.mark.parametrize(("fen", "move"), [
    ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8"),
    ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8"),
    ("4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1", "a2a1"),
    ("4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1", "a2b1"),
])
def test_every_promotion_with_and_without_capture(fen: str, move: str, promotion: str) -> None:
    pos, _board = _replay(fen, [move + promotion])
    assert pos.move_history() == [move + promotion]
    pos.pop()
    with pytest.raises(P.IllegalMoveError):
        pos.parse_uci(move)  # a promotion needs its piece


# ── clocks ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("fen", "moves"), [
    # 98 -> 99 -> 100 -> 101 by reversible moves.
    ("4k3/8/8/8/8/8/8/R3K3 w Q - 98 60", ["a1a2", "e8e7", "a2a1", "e7e8"]),
    # 99 where every legal move zeroes the clock: no claim.
    ("7k/5Q2/8/8/8/8/p7/K7 b - - 99 80", []),
    # Mate delivered at 100: not a fifty-move draw.
    ("7k/8/6K1/8/8/8/8/R7 w - - 99 80", ["a1a8"]),
    # Stalemate at 100.
    ("7k/8/5QK1/8/8/8/8/8 w - - 99 80", ["f6f7"]),
    # 148 -> 151 by reversible moves.
    ("4k3/8/8/8/8/8/8/R3K3 w - - 148 90", ["a1a2", "e8e7", "a2a1", "e7e8"]),
    # A capture and a pawn move zero the clock from 149.
    ("4k3/8/8/8/8/8/4p3/R3K3 w - - 149 90", ["e1e2"]),
    ("4k3/4p3/8/8/8/8/8/R3K3 b - - 149 90", ["e7e6"]),
    # Huge counters stay exact.
    ("4k3/8/8/8/8/8/8/R3K3 w - - 300 99999999999999999999", ["a1a2", "e8e7"]),
])
def test_halfmove_clock_boundaries(fen: str, moves: list[str]) -> None:
    _replay(fen, moves)


# ── repetitions past the C board's 128-entry stack ──────────────────────────


def test_repetition_count_is_exact_over_long_histories() -> None:
    pos, board = P.startpos(), chess.Board()
    cycles = (["g1f3", "g8f6", "f3g1", "f6g8"], ["b1c3", "b8c6", "c3b1", "c6b8"],
              ["g1h3", "g8h6", "h3g1", "h6g8"])
    plies = 0
    for i in range(45):
        for uci in cycles[i % 3]:
            _play(pos, board, uci, by_action=bool(plies % 3 == 0))
            plies += 1
            # The claim scan replays every legal move: check it at a stride.
            assert_same(pos, board, claims=plies % 16 == 0)
    assert plies == 180
    assert pos.repetition_count() == 46  # the start position, now on the 46th visit
    assert pos.halfmove_clock == 180
    # And unwinding past ply 128 keeps the count exact on the way back.
    for _ in range(60):
        pos.pop()
        board.pop()
    assert_same(pos, board, claims=True)


@pytest.mark.parametrize(("fen", "count"), [
    # After e2e4 Black can take en passant: that first occurrence is a
    # different position from the later ones with the same placement.
    ("4k3/8/8/8/3p4/8/4P3/4K1N1 w - - 0 1", 2),
    # No black pawn: the stored e3 square is unusable, so it does not count.
    ("4k3/8/8/8/8/8/4P3/4K1N1 w - - 0 1", 3),
])
def test_repetition_keys_on_a_legal_en_passant_only(fen: str, count: int) -> None:
    moves = ["e2e4", "e8e7", "g1f3", "e7e8", "f3g1", "e8e7", "g1f3", "e7e8", "f3g1"]
    pos, _board = _replay(fen, moves)
    assert pos.repetition_count() == count


# ── FEN admission ───────────────────────────────────────────────────────────

MALFORMED_FENS = (
    "",
    "   ",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1 extra",
    "4k3/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/8/4K2 w - - 0 1",
    "4k3/8/8/8/8/8/8/4K4 w - - 0 1",
    "4k3/8/8/8/8/8/8/44 w - - 0 1",
    "4k3/8/8/8/8/8/8/0K7 w - - 0 1",
    "4k3/8/8/8/8/8/8/9 w - - 0 1",
    "4k3/8/8/8/8/8/8/4X3 w - - 0 1",
    "4k3/8/8/8/8/8/8/4K3[] w - - 0 1",
    "4k3/8/8/8/8/8//4K3 w - - 0 1",
    "4k3/8/8/8/8/8/8/4K3 W - - 0 1",
    "4k3/8/8/8/8/8/8/4K3 x - - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w X - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w qkQK - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w KQ-kq - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w -- - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - e9 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - E3 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - e 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - - -1 1",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 -1",
    "4k3/8/8/8/8/8/8/4K3 w - - 0x1 1",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1;",
    "4k3/8/8/8/8/8/8/4K3 w - - a 1",
)

# Accepted by both, with the same fen() and status().
UNUSUAL_ACCEPTED_FENS = (
    "4k3/8/8/8/8/8/8/4K3",
    "4k3/8/8/8/8/8/8/4K3 b",
    "4k3/8/8/8/8/8/8/4K3 w -",
    "4k3/8/8/8/8/8/8/4K3 w - -",
    "4k3/8/8/8/8/8/8/4K3 w - - 7",
    "  4k3/8/8/8/8/8/8/4K3\tw  -  -  0   1 \n",
    "4k3/8/8/8/8/8/8/4K3 w - - 007 012",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 0",
    "4k3/8/8/8/8/8/8/4K3 w - - 300 99999999999999999999",
    "8/8/8/8/8/8/8/8 w - - 0 1",
    "K7/K7/8/8/8/8/8/8 w - - 0 1",
    "K7/K7/8/8/8/8/8/7k w - - 0 1",
    "4k3/8/8/8/8/8/8/R3K3 w K - 0 1",
    "4k3/8/8/8/8/8/8/R3K3 w KQkq - 0 1",
    "4k3/8/8/8/8/8/3K4/8 w KQ - 0 1",
    "4k3/8/8/8/8/8/R7/4K2R w KQ - 0 1",
    "r7/8/8/8/8/8/3k4/4K3 w q - 0 1",
    "8/8/8/8/8/8/8/4K3 w q - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - e3 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - e4 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - a8 0 1",
    "4k3/8/8/8/3pP3/8/4P3/4K3 b - e3 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "P3k3/8/8/8/8/8/8/4K2p w - - 0 1",
    "4k3/pppppppp/p7/8/8/8/8/4K3 w - - 0 1",
    "qqqqkqqq/qqqqqqqq/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/8/R3K2q w - - 0 1",
    "4k3/4R3/8/8/8/8/8/4K3 w - - 0 1",
    "4k3/8/8/8/8/2b5/3n4/r3K2r w - - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
)

# python-chess accepts these; this module rejects them on purpose (module doc).
STRICTER_THAN_PYTHON_CHESS = (
    "4k3/8/8/8/8/8/8/4K3 w - - +1 1",
    "4k3/8/8/8/8/8/8/4K3 w - - 1_0 1",
    "4k3/8/8/8/8/8/8/4K3 w - - ٣ 1",
    "4k3/8/8/8/8/8/8/R3K2R w KK - 0 1",
    "4k3/8/8/8/8/8/8/R3K2R w QK - 0 1",
    "4k3/8/8/8/8/8/8/R3K2R w HA - 0 1",
    "4k3/8/8/8/8/8/8/4K~3 w - - 0 1",
)


@pytest.mark.parametrize("fen", MALFORMED_FENS)
def test_malformed_fens_are_rejected_like_python_chess(fen: str) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 -- python-chess raises plain ValueError
        chess.Board(fen)
    with pytest.raises(P.FenError):
        P.from_fen(fen)


@pytest.mark.parametrize("fen", UNUSUAL_ACCEPTED_FENS)
def test_unusual_fens_are_accepted_like_python_chess(fen: str) -> None:
    board, pos = chess.Board(fen), P.from_fen(fen)
    assert pos.fen() == board.fen()
    assert pos.fen(en_passant="fen") == board.fen(en_passant="fen")
    assert _status_names(pos.status(), P.Status) == _status_names(board.status(), chess.Status)
    assert pos.is_valid() == board.is_valid()
    assert pos.clean_castling_rights() == sum(
        bit for bit, sq in ((1, chess.H1), (2, chess.A1), (4, chess.H8), (8, chess.A8))
        if board.clean_castling_rights() & chess.BB_SQUARES[sq])
    one_king_each = all(len(board.pieces(chess.KING, c)) == 1 for c in chess.COLORS)
    if one_king_each and not board.status() & (chess.STATUS_OPPOSITE_CHECK | chess.STATUS_INVALID_EP_SQUARE):
        assert_same(pos, board, claims=True)


@pytest.mark.parametrize("fen", STRICTER_THAN_PYTHON_CHESS)
def test_deliberately_stricter_admission(fen: str) -> None:
    chess.Board(fen)  # still accepted by python-chess: the list must not go stale
    with pytest.raises(P.FenError):
        P.from_fen(fen)


def test_check_flags_are_not_computed_without_one_king_each() -> None:
    """Pinned divergence (module doc): with two white kings python-chess picks
    one and reports OPPOSITE_CHECK; this module reports only the king flags."""
    fen = "K7/K7/k7/8/8/8/8/8 w - - 0 1"
    assert _status_names(chess.Board(fen).status(), chess.Status) == {"TOO_MANY_KINGS", "OPPOSITE_CHECK"}
    assert _status_names(P.from_fen(fen).status(), P.Status) == {"TOO_MANY_KINGS"}


def _random_fen(rng: random.Random, *, odd_kings: bool) -> str:
    board = chess.Board(None)
    squares = rng.sample(range(64), rng.randint(2, 14))
    kings = ["K", "k"] if not odd_kings else [rng.choice("Kk."), rng.choice("Kk."), rng.choice("Kk.")]
    for square, symbol in zip(squares, kings, strict=False):
        if symbol != ".":
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    for square in squares[len(kings):]:
        board.set_piece_at(square, chess.Piece.from_symbol(rng.choice("PNBRQpnbrqNBnb")))
    castling = rng.choice(["-", "-", "KQkq", "K", "Q", "kq", "Kq"])
    ep = rng.choice("abcdefgh") + rng.choice("36" if rng.random() < 0.7 else "12345678")
    return f"{board.board_fen()} {rng.choice('wb')} {castling} {ep if rng.random() < 0.4 else '-'} 0 1"


@pytest.mark.parametrize("odd_kings", [False, True])
def test_status_and_material_match_on_random_placements(odd_kings: bool) -> None:
    """Arbitrary (mostly unreachable) placements: status flags, clean rights
    and insufficient material. Check-derived flags are compared only where each
    side has one king (the module doc says why)."""
    rng = random.Random(f"status:{odd_kings}")
    check_flags = {"OPPOSITE_CHECK", "TOO_MANY_CHECKERS", "IMPOSSIBLE_CHECK"}
    seen: set[str] = set()
    for _ in range(4000):
        fen = _random_fen(rng, odd_kings=odd_kings)
        board, pos = chess.Board(fen), P.from_fen(fen)
        theirs = _status_names(board.status(), chess.Status)
        ours = _status_names(pos.status(), P.Status)
        if odd_kings:
            theirs -= check_flags
            ours -= check_flags
        assert ours == theirs, fen
        seen |= ours
        assert pos.fen(en_passant="fen") == board.fen(en_passant="fen"), fen
        if "INVALID_EP_SQUARE" not in theirs:
            assert pos.fen() == board.fen(), fen
        for color in chess.COLORS:
            assert pos.has_insufficient_material(color) == board.has_insufficient_material(color), fen
    # The sweep reached the flags it exists to compare.
    expected = {"BAD_CASTLING_RIGHTS", "INVALID_EP_SQUARE"} | (
        {"NO_WHITE_KING", "NO_BLACK_KING", "TOO_MANY_KINGS"} if odd_kings else
        {"OPPOSITE_CHECK", "TOO_MANY_CHECKERS", "IMPOSSIBLE_CHECK"})
    assert expected <= seen, expected - seen


@pytest.mark.parametrize("fen", [
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1", "4k3/8/8/8/8/8/8/3NK3 w - - 0 1",
    "4k3/8/8/8/8/8/8/3BK3 w - - 0 1", "4k3/8/8/8/8/8/8/2NNK3 w - - 0 1",
    "4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1", "4k1b1/8/8/8/8/8/8/2B1K3 w - - 0 1",
    "4kn2/8/8/8/8/8/8/3NK3 w - - 0 1", "4kq2/8/8/8/8/8/8/3NK3 w - - 0 1",
    "4kr2/8/8/8/8/8/8/3NK3 w - - 0 1", "4kr2/8/8/8/8/8/8/3BK3 w - - 0 1",
    "4kq2/8/8/8/8/8/8/3BK3 w - - 0 1", "4kn2/8/8/8/8/8/8/3BK3 w - - 0 1",
    "4k3/7p/8/8/8/8/8/3BK3 w - - 0 1", "4k3/8/8/8/8/8/8/1BB1K3 w - - 0 1",
    "4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1", "2b1kb2/8/8/8/8/8/8/2B1KB2 w - - 0 1",
    "4k3/8/8/8/8/8/8/2NBK3 w - - 0 1", "4kb2/8/8/8/8/8/8/3NK3 w - - 0 1",
])
def test_insufficient_material_table(fen: str) -> None:
    board, pos = chess.Board(fen), P.from_fen(fen)
    for color in chess.COLORS:
        assert pos.has_insufficient_material(color) == board.has_insufficient_material(color), color
    assert pos.is_insufficient_material() == board.is_insufficient_material()


# ── move parsing and checked push ───────────────────────────────────────────


@pytest.mark.parametrize("text", [
    "", "e2", "e2e", "e2e4e", "e2e9", "i2i4", "E2E4", "e2-e4", " e2e4", "e2e4 ",
    "e7e8k", "e7e8Q", "e7e8p", "N@e4", "0000", "e2e4qq",
])
def test_parse_uci_rejects_malformed(text: str) -> None:
    pos = P.from_fen("4k3/4P3/8/8/8/8/4P3/4K3 w - - 0 1")
    with pytest.raises(P.MalformedMoveError):
        pos.parse_uci(text)
    board = chess.Board("4k3/4P3/8/8/8/8/4P3/4K3 w - - 0 1")
    try:
        move = chess.Move.from_uci(text)
    except ValueError:
        return
    assert move not in board.legal_moves  # python-chess parses it, but it is never legal


@pytest.mark.parametrize("text", [
    "e2e5", "e1e3", "a1a1", "e2e3q", "e7e8", "e7e8q", "e1g1", "h1h2", "e8e7", "e7f8n",
])
def test_parse_uci_rejects_illegal(text: str) -> None:
    fen = "3qk3/4P3/8/8/8/8/4P3/4K3 w - - 0 1"
    pos = P.from_fen(fen)
    with pytest.raises(P.IllegalMoveError):
        pos.parse_uci(text)
    board = chess.Board(fen)
    try:
        assert chess.Move.from_uci(text) not in board.legal_moves
    except ValueError:
        pass


def test_push_checks_membership_before_touching_the_board() -> None:
    pos = P.startpos()
    before = pos.fen(en_passant="fen")
    # e2e5: the native push_index would accept it (index in range, source
    # square occupied) and corrupt the board; push must refuse first.
    board = chess.Board()
    bogus = move_to_index(chess.Move.from_uci("e2e5"), board)
    cb = CBoard.from_board(board)
    cb.push_index(bogus)  # the native call does NOT refuse: that is the hazard
    with pytest.raises(P.IllegalMoveError):
        pos.push(bogus)
    for bad in (-1, 4672, True, 3.0, "e2e5", "zz"):
        with pytest.raises((P.IllegalMoveError, P.MalformedMoveError)):
            pos.push(bad)  # pyright: ignore[reportArgumentType]
    assert pos.fen(en_passant="fen") == before
    assert pos.move_history() == []
    with pytest.raises(P.IllegalMoveError):
        pos.uci(bogus)


def test_actions_and_ucis_round_trip_in_documented_order() -> None:
    pos = P.from_fen(PERFT_FENS[0])
    cb = CBoard.from_board(chess.Board(PERFT_FENS[0]))
    assert pos.legal_actions() == [int(a) for a in cb.legal_move_indices()]
    for action, uci in zip(pos.legal_actions(), pos.legal_moves(), strict=True):
        assert pos.parse_uci(uci) == action
        assert pos.uci(action) == uci


def test_move_rules_refuse_positions_without_one_king_each() -> None:
    for fen in ("8/8/8/8/8/8/8/4K3 w - - 0 1", "4k3/8/8/8/8/8/8/K3K3 w - - 0 1"):
        pos = P.from_fen(fen)
        for query in (pos.legal_moves, pos.is_check, pos.is_checkmate, pos.is_stalemate):
            with pytest.raises(P.PositionError):
                query()
        assert pos.status() != P.Status.VALID


# ── copy / history ──────────────────────────────────────────────────────────


def test_copy_with_and_without_history() -> None:
    pos = P.startpos()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
        pos.push(uci)
    assert pos.repetition_count() == 2
    full = pos.copy()
    root = pos.copy(history=False)
    assert full.move_history() == pos.move_history()
    assert full.repetition_count() == 2
    assert root.move_history() == []
    assert root.repetition_count() == 1
    assert root.fen() == pos.fen()
    with pytest.raises(IndexError):
        root.pop()
    full.push("e2e4")
    assert pos.move_history() == ["g1f3", "g8f6", "f3g1", "f6g8"]
    full.pop()
    full.pop()
    pos.push("e2e4")
    assert full.fen() != pos.fen()
    assert len(full.action_history()) == 3


# ── the native additions ────────────────────────────────────────────────────


def test_from_raw_seeds_ply_like_from_board() -> None:
    for fen in (chess.STARTING_FEN, PERFT_FENS[3], PERFT_FENS[4], PERFT_FENS[5]):
        board = chess.Board(fen)
        assert P.from_fen(fen)._board.ply == CBoard.from_board(board).ply == board.ply()
    # Twelve arguments: unchanged, ply 0.
    assert CBoard.from_raw(0, 0, 0, 0, 0, 0x1000000000000010, 0x10, 0x1000000000000000,
                           1, 0, -1, 0).ply == 0
    with pytest.raises(ValueError, match="ply"):
        CBoard.from_raw(0, 0, 0, 0, 0, 0x1000000000000010, 0x10, 0x1000000000000000,
                        1, 0, -1, 0, 70000)


def test_native_attackers_and_check_match_python_chess() -> None:
    from chess_anti_engine.encoding import _lc0_ext

    rng = random.Random("attackers")
    for _ in range(300):
        fen = _random_fen(rng, odd_kings=False)
        board = chess.Board(fen)
        cb = P.from_fen(fen)._board
        assert _lc0_ext.position_in_check(cb) == board.is_check(), fen
        for square in rng.sample(range(64), 8):
            for color in chess.COLORS:
                assert _lc0_ext.position_attackers(cb, color, square) == int(
                    board.attackers_mask(color, square)), (fen, square, color)
    with pytest.raises(TypeError):
        _lc0_ext.position_legal_moves(object())  # pyright: ignore[reportArgumentType]


# ── the import contract ─────────────────────────────────────────────────────

_SCRIPTED_GAME = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "e1g1", "a6b5", "d2d4",
                  "e5d4", "f3d4", "c6d4", "d1d4", "d7d6", "c2c4", "b5c4", "b2b4", "c4c3"]

_NO_CHESS_GAME = textwrap.dedent("""
    import json
    import sys

    class _BlockChess:
        def find_spec(self, name, path=None, target=None):
            if name == "chess" or name.startswith("chess."):
                raise ImportError(f"python-chess import blocked: {name}")
            return None

    sys.meta_path.insert(0, _BlockChess())
    try:
        import chess  # noqa: F401
    except ImportError:
        pass
    else:
        raise SystemExit("the blocker does not block python-chess")
    from chess_anti_engine import position as P

    pos = P.startpos()
    for i, uci in enumerate(json.loads(sys.argv[1])):
        pos.push(uci if i % 2 else pos.parse_uci(uci))
    loaded = sorted(m for m in sys.modules if m == "chess" or m.startswith("chess."))
    print(json.dumps({
        "fen": pos.fen(), "raw_fen": pos.fen(en_passant="fen"), "legal": pos.legal_moves(),
        "status": int(pos.status()), "check": pos.is_check(), "chess_modules": loaded,
    }))
""")


def _child_env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(REPO_ROOT), "CUDA_VISIBLE_DEVICES": ""}


def test_module_runs_with_chess_unimportable() -> None:
    """A child process that cannot import python-chess imports the module and
    plays a short game (castling, en passant); the parent checks the result
    against python-chess."""
    result = subprocess.run(
        [sys.executable, "-c", _NO_CHESS_GAME, json.dumps(_SCRIPTED_GAME)],
        capture_output=True, text=True, env=_child_env(), cwd=REPO_ROOT, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    got = json.loads(result.stdout)
    board = chess.Board()
    for uci in _SCRIPTED_GAME:
        board.push_uci(uci)
    assert got["chess_modules"] == []
    assert got["fen"] == board.fen()
    assert got["raw_fen"] == board.fen(en_passant="fen")
    assert set(got["legal"]) == {m.uci() for m in board.legal_moves}
    assert got["status"] == int(P.Status.VALID)
    assert got["check"] == board.is_check()


def test_extension_loaded_first_is_the_type_everyone_imports() -> None:
    """Importing the position module first (no encoding package) and the
    extension the ordinary way afterwards gives one CBoard type, and the
    ordinary import still runs the package's __init__."""
    code = textwrap.dedent("""
        import sys
        from chess_anti_engine import position as P
        assert "chess_anti_engine.encoding" not in sys.modules
        import chess_anti_engine.encoding._lc0_ext as ext
        import chess_anti_engine.encoding as enc
        from chess_anti_engine.encoding._lc0_ext import CBoard
        assert CBoard is P._CBoardType and ext.CBoard is P._CBoardType
        assert enc.encode_position is not None
        import chess
        cb = CBoard.from_board(chess.Board())
        assert type(cb) is type(P.startpos()._board)
        assert list(cb.legal_move_indices()) == P.startpos().legal_actions()
        print("OK")
    """)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            env=_child_env(), cwd=REPO_ROOT, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK", result.stdout
