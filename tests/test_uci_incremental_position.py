"""`position` validates only the moves a game added (#1779).

Every `position` used to replay and legality-check its whole move list:
about 1 ms per 100 plies on CPU, which the following `go` waited behind --
enough, at a deadline equal to the minimum search, to answer it at once.
A `position` that extends the last accepted one now checks only its new
moves, from a copy of the cached board. Validation is a pure function of
(FEN, moves), so the incremental result must be the full path's exactly:
these tests compare the two differentially.
"""
from __future__ import annotations

import random

import chess
import pytest

from chess_anti_engine.position import Position
from chess_anti_engine.uci.engine import Engine, EngineOptions, _ValidatedPosition
from chess_anti_engine.uci.protocol import CmdPosition, parse_command
from tests.test_uci_time_forfeits import _mock_worker
from tests.position_as_board import board_of

# Knights out and back: a threefold claim needs the full move stack.
_SHUFFLE = ["g1f3", "g8f6", "f3g1", "f6g8"] * 3


def _cmd(fen: str | None, moves: list[str]) -> CmdPosition:
    line = "position " + ("startpos" if fen is None else f"fen {fen}")
    if moves:
        line += " moves " + " ".join(moves)
    cmd = parse_command(line)
    assert isinstance(cmd, CmdPosition)
    return cmd


def _state(v: _ValidatedPosition | str) -> object:
    """Everything a validated position hands the engine, comparable."""
    if isinstance(v, str):
        return ("rejected", v)
    b = board_of(v.position)
    return (
        b.fen(), tuple(m.uci() for m in b.move_stack), len(b._stack),
        b.is_repetition(2), b.can_claim_threefold_repetition(), b.is_fivefold_repetition(),
        tuple(v.parsed), v.root_fen, v.notes, v.tolerated,
        v.fen, v.moves,
    )


def _random_game(rng: random.Random, plies: int, board: chess.Board | None = None) -> list[str]:
    b = chess.Board() if board is None else board.copy()
    out: list[str] = []
    while len(out) < plies and not b.is_game_over():
        m = rng.choice(list(b.legal_moves))
        b.push(m)
        out.append(m.uci())
    return out


def _commands(rng: random.Random, n: int) -> list[CmdPosition]:
    """A GUI's `position` stream with every shape the cache must handle:
    extensions, takebacks (a prefix), a divergence mid-list, a changed root
    FEN, the same list again, an illegal move (alone, or after new legal
    ones), a malformed move, a repetition."""
    fen_board = chess.Board()
    for mv in _random_game(rng, 12):
        fen_board.push_uci(mv)
    other_fen = fen_board.fen()
    game = _random_game(rng, 160)
    fen: str | None = None
    moves: list[str] = []
    out: list[CmdPosition] = []
    for _ in range(n):
        kind = rng.choice(["extend"] * 6 + ["prefix", "diverge", "fen", "same",
                                           "illegal", "late_illegal", "garbage", "shuffle"])
        if kind == "extend":
            base = chess.Board() if fen is None else chess.Board(fen)
            for mv in moves:
                base.push_uci(mv)
            moves = moves + _random_game(rng, rng.randint(1, 3), base)
        elif kind == "prefix" and moves:
            moves = moves[:rng.randrange(len(moves))]
        elif kind == "diverge" and len(moves) > 2:
            k = rng.randrange(len(moves) - 1)
            base = chess.Board() if fen is None else chess.Board(fen)
            for mv in moves[:k]:
                base.push_uci(mv)
            moves = moves[:k] + _random_game(rng, rng.randint(1, 4), base)
        elif kind == "fen":
            fen, moves = (other_fen if fen is None else None), []
        elif kind == "illegal":
            out.append(_cmd(fen, [*moves, "a1a1" if rng.random() < 0.5 else "e1e8"]))
            continue
        elif kind == "late_illegal":
            # New legal moves, THEN an illegal one: rejected as a whole, and
            # the cached board must not keep the legal ones.
            base = chess.Board() if fen is None else chess.Board(fen)
            for mv in moves:
                base.push_uci(mv)
            out.append(_cmd(fen, [*moves, *_random_game(rng, 2, base), "a1a1"]))
            continue
        elif kind == "garbage":
            out.append(_cmd(fen, [*moves, "zz99"]))
            continue
        elif kind == "shuffle" and fen is None and not moves:
            moves = list(_SHUFFLE)
        elif kind == "same":
            pass
        else:
            moves = game[:min(len(game), len(moves) + 2)] if fen is None else moves
        out.append(_cmd(fen, moves))
    return out


@pytest.mark.parametrize("seed", range(6))
def test_the_incremental_validator_equals_the_full_one(seed: int) -> None:
    """For every command of a random stream, validated with the last accepted
    position as the prefix and without one: identical accept / reject, board,
    move stack, repetition state, parsed moves, root FEN and notes."""
    rng = random.Random(seed)
    last: _ValidatedPosition | None = None
    incremental_uses = 0
    for cmd in _commands(rng, 120):
        full = Engine._validate_position(cmd)
        inc = Engine._validate_position(cmd, prefix=last)
        assert _state(inc) == _state(full), (cmd, last.moves if last else None)
        if last is not None and cmd.fen == last.fen and tuple(cmd.moves[:len(last.moves)]) == last.moves:
            incremental_uses += 1
        if isinstance(inc, _ValidatedPosition):
            last = inc
    assert incremental_uses > 40, incremental_uses


def _engine_state(engine: Engine) -> object:
    b = board_of(engine._position)
    return (
        b.fen(), tuple(m.uci() for m in b.move_stack), b.can_claim_threefold_repetition(),
        engine._pending_fen, tuple(engine._pending_moves),
        engine._position_error,
    )


@pytest.mark.parametrize("seed", range(3))
def test_an_engine_with_the_cache_ends_where_one_without_it_does(seed: int) -> None:
    """Through `dispatch`: the board, the pending root and moves (what the
    tree-reuse decision in `_sync_tree_root` reads) and the rejection state
    match an engine that validates every `position` in full, after every
    command, including `ucinewgame`."""
    rng = random.Random(100 + seed)
    cached = Engine(_mock_worker(), options=EngineOptions())
    full = Engine(_mock_worker(), options=EngineOptions())
    try:
        for i, cmd in enumerate(_commands(rng, 80)):
            if i % 37 == 36:
                for e in (cached, full):
                    e.dispatch(parse_command("ucinewgame"))
                assert cached._last_validated is None
            full._last_validated = None  # always the full path
            cached.dispatch(cmd)
            full.dispatch(cmd)
            assert _engine_state(cached) == _engine_state(full), cmd
    finally:
        cached.close()
        full.close()


def test_a_threefold_is_seen_through_the_cached_prefix() -> None:
    """The repetition history lives in the board's move stack: a cached board
    extended by the last moves of a knight shuffle can claim the threefold,
    as the full replay can."""
    engine = Engine(_mock_worker(), options=EngineOptions())
    try:
        engine.dispatch(_cmd(None, _SHUFFLE[:6]))
        engine.dispatch(_cmd(None, _SHUFFLE[:8]))
        assert board_of(engine._position).can_claim_threefold_repetition()
        assert len(board_of(engine._position).move_stack) == 8
    finally:
        engine.close()


def test_an_extension_checks_only_the_new_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cost: a `position` two plies longer than the last pushes two moves,
    not the whole game -- and no python-chess move at all (#1831 slice 8: no
    projection is kept)."""
    rng = random.Random(7)
    game = _random_game(rng, 202)
    engine = Engine(_mock_worker(), options=EngineOptions())
    pushes = [0]
    board_pushes = [0]
    real_push = Position.push
    real_board_push = chess.Board.push

    def counting_push(self: Position, move: int | str) -> None:
        pushes[0] += 1
        real_push(self, move)

    def counting_board_push(self: chess.Board, move: chess.Move) -> None:
        board_pushes[0] += 1
        real_board_push(self, move)

    try:
        engine.dispatch(_cmd(None, game[:200]))
        monkeypatch.setattr(Position, "push", counting_push)
        monkeypatch.setattr(chess.Board, "push", counting_board_push)
        engine.dispatch(_cmd(None, game[:202]))
        assert pushes[0] == 2, pushes
        assert board_pushes[0] == 0, board_pushes
        monkeypatch.undo()
        full = Engine._validate_position(_cmd(None, game[:202]))
        assert isinstance(full, _ValidatedPosition)
        assert engine._position.fen() == full.position.fen()
        assert engine._position.move_history() == full.position.move_history()
    finally:
        engine.close()


def test_a_tolerated_root_always_takes_the_full_path() -> None:
    """An unreachable root (here nine white pawns) is accepted only while the
    C board agrees on every board; the cache never skips that check."""
    fen = "4k3/8/8/8/8/P7/PPPPPPPP/4K3 w - - 0 1"
    first = Engine._validate_position(_cmd(fen, ["e1d1"]))
    assert isinstance(first, _ValidatedPosition)
    assert first.tolerated
    again = Engine._validate_position(_cmd(fen, ["e1d1", "e8d8"]), prefix=first)
    assert _state(again) == _state(Engine._validate_position(_cmd(fen, ["e1d1", "e8d8"])))
