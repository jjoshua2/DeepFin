"""The UCI engine's position admission runs on `position.Position` (#1831 slice 2).

python-chess is the test oracle only. Two nets:

* `test_admission_matches_the_python_chess_engine_except_where_stated`: every
  edge-case `position` line gives the outcome the python-chess admission gave
  (accept / reject, the rejection text, root FEN, notes, tolerance, the
  resulting board and parsed moves), banked from origin/main before this
  change in ``fixtures/uci_admission_before_slice2.json``. The only allowed
  differences are the stated ones: FEN parse-error wording, king-takes-rook
  castling played as the two-square move, and the by-design refusals.
* `test_engine_root_equals_python_chess_after_every_position`: random games
  from varied starts, sent the way a GUI sends them (each `position` extends
  the last, with takebacks and king-takes-rook castling mixed in), through the
  real handler; after every command the engine's root -- both FEN modes,
  clocks, repetition count, legal-move set, the python-chess projection and
  the moves handed to the tree -- equals python-chess's for the same command.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from unittest.mock import MagicMock

import chess
import pytest

from chess_anti_engine.position import Status
from chess_anti_engine.uci.engine import Engine, _status_names, _ValidatedPosition
from chess_anti_engine.uci.protocol import CmdPosition, parse_command

_GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures" / "uci_admission_before_slice2.json").read_text(),
)["rows"]

_KING_TAKES_ROOK = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}

# FENs python-chess read loosely (it took `+1` as 1, `1_0` as 10, `QK` as KQ)
# that admission now refuses, naming the reason, instead of answering for a
# position the GUI may not have meant.
_REFUSED_BY_DESIGN = {
    "4k3/8/8/8/8/8/8/4K2R w K - +1 1": "halfmove clock must be a non-negative decimal integer, got '+1'",
    "4k3/8/8/8/8/8/8/4K2R w K - 1_0 1": "halfmove clock must be a non-negative decimal integer, got '1_0'",
    "r3k2r/8/8/8/8/8/8/R3K2R w QK - 0 1": "castling field must be '-' or a subsequence of 'KQkq' in that order",
    "4k3/8/8/8/8/8/8/4K~2R w K - 0 1": "'~' is not a piece letter",
}


def _cmd(line: str) -> CmdPosition:
    cmd = parse_command(line)
    assert isinstance(cmd, CmdPosition)
    return cmd


def _outcome(line: str) -> dict[str, object]:
    v = Engine._validate_position(_cmd(line))
    if not isinstance(v, _ValidatedPosition):
        return {"line": line, "accepted": False, "message": v, "root_fen": None, "notes": [],
                "tolerated": False, "fen": None, "fen_raw": None, "parsed": []}
    return {"line": line, "accepted": True, "message": None, "root_fen": v.root_fen,
            "notes": list(v.notes), "tolerated": v.tolerated, "fen": v.board.fen(),
            "fen_raw": v.board.fen(en_passant="fen"), "parsed": [m.uci() for m in v.parsed]}


def _fen_of(line: str) -> str | None:
    cmd = _cmd(line)
    return cmd.fen


@pytest.mark.parametrize("before", _GOLDEN, ids=[row["line"][9:60] for row in _GOLDEN])
def test_admission_matches_the_python_chess_engine_except_where_stated(before: dict[str, object]) -> None:
    line = str(before["line"])
    now = _outcome(line)
    fen = _fen_of(line)
    if fen in _REFUSED_BY_DESIGN:
        chess.Board(fen)  # python-chess still reads it: the refusal is ours
        assert now["accepted"] is False
        assert f"FEN {fen!r}: " in str(now["message"])
        assert _REFUSED_BY_DESIGN[fen] in str(now["message"])
        return
    message = before["message"]
    if isinstance(message, str) and message.startswith(f"FEN {fen!r}: ") and " is not a legal position" not in message:
        # A FEN neither parser reads: still refused, in `Position`'s words.
        assert now["accepted"] is False
        assert str(now["message"]).startswith(f"FEN {fen!r}: ")
        return
    parsed = before["parsed"]
    assert isinstance(parsed, list)
    expected = dict(before, parsed=[_KING_TAKES_ROOK.get(m, m) for m in parsed])
    assert now == expected


def test_the_golden_table_covers_each_stated_difference() -> None:
    """The exceptions above are each exercised, so none of them is dead."""
    lines = [str(row["line"]) for row in _GOLDEN]
    assert {fen for fen in map(_fen_of, lines) if fen in _REFUSED_BY_DESIGN} == set(_REFUSED_BY_DESIGN)
    normalised = {m for row in _GOLDEN if row["accepted"] for m in row["parsed"]} & set(_KING_TAKES_ROOK)
    assert normalised == set(_KING_TAKES_ROOK)


# ── king-takes-rook castling ────────────────────────────────────────────────


@pytest.mark.parametrize(("fen", "sent", "played"), [
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1h1", "e1g1"),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1a1", "e1c1"),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8h8", "e8g8"),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8a8", "e8c8"),
])
def test_king_takes_rook_castling_is_played_as_the_two_square_move(fen: str, sent: str, played: str) -> None:
    """What the GUI sent python-chess accepted; the engine now plays the
    standard move it means, and every consumer sees that move."""
    board = chess.Board(fen)
    assert chess.Move.from_uci(sent) in board.legal_moves
    board.push(chess.Move.from_uci(sent))
    engine = Engine(worker=MagicMock())
    engine._handle_position(CmdPosition(fen=fen, moves=(sent,)))
    assert engine._position_error is None
    assert engine._position.move_history() == [played]
    assert engine._position.fen(en_passant="fen") == board.fen(en_passant="fen")
    assert engine._board.fen(en_passant="fen") == board.fen(en_passant="fen")
    assert [m.uci() for m in engine._board.move_stack] == [played]
    assert engine._pending_moves == [chess.Move.from_uci(played)]


@pytest.mark.parametrize(("fen", "sent"), [
    ("r3k2r/8/8/8/8/8/8/R3K2R w Qkq - 0 1", "e1h1"),  # no kingside right
    ("r3k2r/8/8/8/8/8/8/R3K1R1 w KQkq - 0 1", "e1h1"),  # no rook in the corner
    ("r3k2r/8/8/8/8/8/5r2/R3K2R w KQkq - 0 1", "e1h1"),  # f1 attacked
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e1h1"),  # not White's move
])
def test_king_takes_rook_castling_is_refused_where_python_chess_refused_it(fen: str, sent: str) -> None:
    assert chess.Move.from_uci(sent) not in chess.Board(fen).legal_moves
    v = Engine._validate_position(CmdPosition(fen=fen, moves=(sent,)))
    assert isinstance(v, str)
    assert v.startswith(f"move 1 {sent!r} is illegal in ")


# ── refused by design ───────────────────────────────────────────────────────


@pytest.mark.parametrize("fen", sorted(_REFUSED_BY_DESIGN))
def test_a_fen_python_chess_read_loosely_is_refused_visibly_and_nothing_replaces_it(
    fen: str, capsys: pytest.CaptureFixture[str],
) -> None:
    chess.Board(fen)  # python-chess accepted it
    engine = Engine(worker=MagicMock())
    engine._handle_position(_cmd("position startpos moves e2e4"))
    before = (engine._position.fen(en_passant="fen"), engine._board.fen(), list(engine._pending_moves))
    capsys.readouterr()
    engine._handle_position(CmdPosition(fen=fen, moves=()))
    out = capsys.readouterr().out
    assert out.startswith("info string position: rejected (FEN ")
    assert _REFUSED_BY_DESIGN[fen] in out
    assert "keeping the previous position" in out
    assert engine._position_error is not None
    after = (engine._position.fen(en_passant="fen"), engine._board.fen(), list(engine._pending_moves))
    assert after == before


# ── status names ────────────────────────────────────────────────────────────


def test_status_names_read_as_python_chess_rendered_them() -> None:
    """Flags are compared by name (the integer values differ), and a
    rejection lists them in python-chess's order, as before."""
    flags = [flag for flag in Status if flag]
    combos = [Status(flag) for flag in flags] + [flags[i] | flags[j] for i in range(len(flags))
                                                for j in range(i + 1, len(flags))]
    for combo in combos:
        theirs = 0
        for flag in flags:
            if flag & combo:
                theirs |= int(chess.Status[str(flag.name)])
        rendered = ", ".join(
            str(flag.name).lower().replace("_", " ") for flag in chess.Status if flag and flag & theirs
        )
        assert _status_names(combo) == rendered, combo


# ── the engine's root against python-chess, command by command ─────────────

_STARTS = [
    None,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 95 60",
    "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1",
]


def _repetition_count(board: chess.Board) -> int:
    k = 1
    while board.is_repetition(k + 1):
        k += 1
    return k


def _random_game(rng: random.Random, start: chess.Board, plies: int) -> list[str]:
    """Moves as a GUI might send them: castling sometimes as king-takes-rook."""
    board = start.copy()
    sent: list[str] = []
    while len(sent) < plies and not board.is_game_over(claim_draw=False):
        move = rng.choice(sorted(board.legal_moves, key=chess.Move.uci))
        uci = move.uci()
        if board.is_castling(move) and rng.random() < 0.5:
            uci = {v: k for k, v in _KING_TAKES_ROOK.items()}[uci]
        board.push(move)
        sent.append(uci)
    return sent


def _assert_root_matches(engine: Engine, oracle: chess.Board, sent: list[str]) -> None:
    where = (oracle.fen(en_passant="fen"), sent[-3:])
    pos = engine._position
    assert engine._position_error is None, (engine._position_error, where)
    assert pos.fen() == oracle.fen(), where
    assert pos.fen(en_passant="fen") == oracle.fen(en_passant="fen"), where
    assert pos.halfmove_clock == oracle.halfmove_clock, where
    assert pos.fullmove_number == oracle.fullmove_number, where
    assert pos.turn == oracle.turn, where
    assert pos.repetition_count() == _repetition_count(oracle), where
    assert set(pos.legal_moves()) == {m.uci() for m in oracle.legal_moves}, where
    played = [_KING_TAKES_ROOK.get(m, m) if oracle_is_castle else m
              for m, oracle_is_castle in zip(sent, _castles(oracle), strict=True)]
    assert pos.move_history() == played, where
    # The projection the unconverted consumers read, and the tree's moves.
    assert engine._board.fen() == oracle.fen(), where
    assert engine._board.fen(en_passant="fen") == oracle.fen(en_passant="fen"), where
    assert [m.uci() for m in engine._board.move_stack] == played, where
    assert [m.uci() for m in engine._pending_moves] == played, where
    assert engine._board.can_claim_threefold_repetition() == oracle.can_claim_threefold_repetition(), where


def _castles(board: chess.Board) -> list[bool]:
    """For each move in the stack, whether it was castling (replayed)."""
    replay = board.root()
    out: list[bool] = []
    for move in board.move_stack:
        out.append(replay.is_castling(move))
        replay.push(move)
    return out


@pytest.mark.parametrize("start_index", range(len(_STARTS)))
def test_engine_root_equals_python_chess_after_every_position(start_index: int) -> None:
    fen = _STARTS[start_index]
    rng = random.Random(f"slice2-{start_index}")
    start = chess.Board() if fen is None else chess.Board(fen)
    engine = Engine(worker=MagicMock())
    commands = 0
    takebacks = 0
    for _ in range(6):
        game = _random_game(rng, start, 70)
        n = 0
        while n <= len(game):
            sent = game[:n]
            engine._handle_position(CmdPosition(fen=fen, moves=tuple(sent)))
            oracle = start.copy()
            for uci in sent:
                oracle.push(chess.Move.from_uci(uci))
            _assert_root_matches(engine, oracle, sent)
            commands += 1
            if n > 4 and rng.random() < 0.08:
                n -= rng.randint(1, 4)  # a takeback: the full path
                takebacks += 1
            else:
                n += rng.choice((1, 1, 2))
    assert commands > 200, commands
    assert takebacks > 3, takebacks


def test_a_rejected_extension_leaves_the_cached_prefix_as_it_was() -> None:
    """The prefix path pushes onto the cached projection rather than copying
    it: a rejected extension pops its moves back, and a prefix an accepted
    extension already took over falls back to the full path."""
    first = Engine._validate_position(_cmd("position startpos moves e2e4 e7e5"))
    assert isinstance(first, _ValidatedPosition)
    bad = Engine._validate_position(_cmd("position startpos moves e2e4 e7e5 g1f3 b8c6 e1e3"), prefix=first)
    assert isinstance(bad, str)
    assert [m.uci() for m in first.board.move_stack] == ["e2e4", "e7e5"]
    for line in ("position startpos moves e2e4 e7e5 g1f3",
                 "position startpos moves e2e4 e7e5 d2d4"):  # second: `first` was taken over
        again = Engine._validate_position(_cmd(line), prefix=first)
        full = Engine._validate_position(_cmd(line))
        assert isinstance(again, _ValidatedPosition)
        assert isinstance(full, _ValidatedPosition)
        assert again.board.fen() == full.board.fen()
        assert [m.uci() for m in again.board.move_stack] == [m.uci() for m in full.board.move_stack]
        assert again.position.move_history() == full.position.move_history()
