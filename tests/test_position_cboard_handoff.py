"""`Position.cboard()` is the native board `CBoard.from_board` rebuilds from
python-chess (#1831 slice 3: the search's root comes from `Position`).

Differential: seeded games from positions chosen for the history planes'
hard cases (a legal en-passant capture at the root and later, a raw
en-passant square with no capture, castling, rule-50 near 100, knight and
king shuffles that repeat positions, games past 128 plies), compared after
every ply on everything the search reads from a root board: the position,
the hash and transposition key, the legal moves, the repetition and
game-over predicates, the root terminal scan with and without draw
detection, every input encoding, and one ply deeper for the first moves.
Both settings of the history repetition-flag candidate are covered.
"""
from __future__ import annotations

import random
from collections.abc import Iterator

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding import _lc0_ext
from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.position import Position, from_fen, startpos

_SHUFFLES = {
    True: ("g1f3", "f3g1", "b1c3", "c3b1", "e1e2", "e2e1"),
    False: ("g8f6", "f6g8", "b8c6", "c6b8", "e8e7", "e7e8"),
}
_ROOTS = (
    None,
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
    "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",
    "4k3/8/8/8/4P3/8/4P3/4K3 b - e3 0 1",
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "r1bqkbnr/pppppppp/2n5/8/8/2N5/PPPPPPPP/R1BQKBNR w KQkq - 96 49",
    "8/8/8/8/k2pP2R/8/4P3/4K3 b - e3 0 1",
)


def _views(cb: CBoard) -> dict[str, object]:
    out: dict[str, object] = {name: getattr(cb, name) for name in (
        "pawns", "knights", "bishops", "rooks", "queens", "kings", "occ_white", "occ_black",
        "zobrist_hash", "transposition_key", "hist_len", "ply")}
    out["fen"] = cb.fen()
    legal = cb.legal_move_indices()
    out["legal"] = legal.tolist()
    for name in ("is_repetition", "is_threefold_repetition", "repetition_free_since_zeroing",
                 "has_legal_en_passant", "is_game_over", "is_checkmate", "is_stalemate"):
        out[name] = getattr(cb, name)()
    for detect_draws in (False, True):
        count, actions = cb.root_terminal_actions(legal, detect_draws)
        out[f"terminal_{detect_draws}"] = (count, np.asarray(actions).tolist())
    for name in ("encode_planes", "encode_146", "encode_146_lc0_root", "encode_planes_lc0_root"):
        out[name] = np.asarray(getattr(cb, name)()).tobytes()
    for hist_mode in (0, 1, 2):
        out[f"full_{hist_mode}"] = np.asarray(cb.encode_full(hist_mode)).tobytes()
    children = []
    for action in legal.tolist()[:8]:
        child = cb.copy()
        child.push_index(int(action))
        children.append((child.zobrist_hash, child.is_repetition(), child.is_threefold_repetition(),
                         np.asarray(child.encode_full(1)).tobytes()))
    out["children"] = children
    return out


@pytest.fixture(params=[False, True], ids=["rep_fix_off", "rep_fix_on"])
def rep_fix(request: pytest.FixtureRequest) -> Iterator[bool]:
    _lc0_ext.set_history_rep_fix(request.param)
    try:
        yield request.param
    finally:
        _lc0_ext.set_history_rep_fix(False)


def _games(seed: str, count: int) -> Iterator[tuple[Position, chess.Board]]:
    """After every ply of ``count`` seeded games: the position and the
    python-chess board of the same moves (70% shuffles where one is legal)."""
    rng = random.Random(seed)
    for _ in range(count):
        root = rng.choice(_ROOTS)
        pos = startpos() if root is None else from_fen(root)
        board = chess.Board() if root is None else chess.Board(root)
        for _ in range(rng.randint(10, 170)):
            yield pos, board
            legal = pos.legal_moves()
            if not legal:
                break
            shuffles = [m for m in _SHUFFLES[board.turn] if m in legal]
            move = rng.choice(shuffles) if shuffles and rng.random() < 0.7 else rng.choice(legal)
            pos.push(move)
            board.push_uci(move)


def test_the_position_board_is_the_board_from_board_rebuilds(rep_fix: bool) -> None:
    states = repeated = beyond_128 = legal_ep = 0
    for pos, board in _games(f"handoff-{rep_fix}", 24):
        mine, theirs = _views(pos.cboard()), _views(CBoard.from_board(board))
        assert mine == theirs, (board.fen(), len(board.move_stack),
                                [k for k in mine if mine[k] != theirs[k]])
        states += 1
        repeated += bool(mine["is_repetition"])
        beyond_128 += len(board.move_stack) > 128
        legal_ep += bool(mine["has_legal_en_passant"])
    # The hard cases were reached, not just the easy ones.
    reached = (states, repeated, beyond_128, legal_ep)
    assert states > 1500, reached
    assert repeated > 100, reached
    assert beyond_128 > 20, reached
    assert legal_ep > 0, reached


def test_the_copy_is_independent() -> None:
    pos = startpos()
    pos.push("e2e4")
    cb = pos.cboard()
    cb.push_index(int(cb.legal_move_indices()[0]))
    assert pos.fen() == chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").fen()
    assert pos.cboard().fen() != cb.fen()


_QUIET = ("e2e3", "a8b8", "e3e4", "b8a8", "e4e5", "a8b8", "e5e6", "b8a8", "e6e7", "a8b8")


@pytest.mark.parametrize(("clock", "plies"), [(300, 1), (250, 10), (254, 2), (255, 1)])
def test_the_native_clock_saturates_as_from_board_clamps(clock: int, plies: int) -> None:
    """Review of #1854: the native board's 8-bit rule-50 clock wrapped on
    push (FEN clock 300 + one quiet move read 0; 250 + 10 read 4) where
    `CBoard.from_board` clamps at 255 -- since slice 3 the search got the
    wrapped clock for such positions. The push saturates now: after every
    move, and after every pop, `Position.cboard()` holds `from_board`'s clock
    while `Position` keeps the true one (python-chess's)."""
    fen = f"k7/8/8/8/8/8/4R3/4K3 w - - {clock} 200"
    position, board = from_fen(fen), chess.Board(fen)
    for move in _QUIET[:plies]:
        position.push(move)
        board.push_uci(move)
        assert position.halfmove_clock == board.halfmove_clock
        assert position.cboard().halfmove_clock == CBoard.from_board(board).halfmove_clock == min(
            board.halfmove_clock, 255)
    for _ in range(plies):  # the round trip: pop restores the clamped clock
        position.pop()
        board.pop()
        assert position.halfmove_clock == board.halfmove_clock
        assert position.cboard().halfmove_clock == CBoard.from_board(board).halfmove_clock
    position.push("e2d2")
    assert position.cboard().halfmove_clock == min(clock + 1, 255)


def test_a_zeroing_move_resets_a_saturated_clock() -> None:
    position = from_fen("k7/8/8/8/8/8/3PR3/4K3 w - - 300 200")
    position.push("d2d4")
    assert position.halfmove_clock == 0
    assert position.cboard().halfmove_clock == 0
