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

from chess_anti_engine.position import Position, Status
from chess_anti_engine.uci.engine import Engine, _status_names, _ValidatedPosition
from chess_anti_engine.uci.protocol import CmdPosition, parse_command

_GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures" / "uci_admission_before_slice2.json").read_text(),
)["rows"]

_KING_TAKES_ROOK = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}

_SHREDDER_HINT = "Chess960 is not supported"

# FENs python-chess read loosely that admission now refuses, naming the
# reason, instead of answering for a position the GUI may not have meant:
# python-chess took `+1` as 1, `1_0` as 10, `\u0663` (ARABIC-INDIC THREE) as 3,
# `KK` and `HK` as K and `KQkk` as KQk (a right named twice), a `Bb` (inner
# rooks: Chess960) as nothing, and the KELVIN SIGN as a king.
_REFUSED_BY_DESIGN = {
    "4k3/8/8/8/8/8/8/4K2R w K - +1 1": "halfmove clock must be a non-negative decimal integer, got '+1'",
    "4k3/8/8/8/8/8/8/4K2R w K - 1_0 1": "halfmove clock must be a non-negative decimal integer, got '1_0'",
    "4k3/8/8/8/8/8/8/4K2R w K - \u0663 1": "halfmove clock must be a non-negative decimal integer",
    "r3k2r/8/8/8/8/8/8/R3K2R w KK - 0 1": "castling field 'KK' names the K right twice",
    "r3k2r/8/8/8/8/8/8/R3K2R w HK - 0 1": "castling field 'HK' names the K right twice",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkk - 0 1": "castling field 'KQkk' names the k right twice",
    "r3k2r/8/8/8/8/8/8/R3K2R w Bb - 0 1": _SHREDDER_HINT,
    "4k3/8/8/8/8/8/8/4K~2R w K - 0 1": "'~' is not a piece letter",
    "r3k2r/8/8/8/8/8/8/R3\u212a2R w - - 0 1": "is not a piece letter",
}

# Castling fields respelled as their KQkq subsequence (a note says so):
# Shredder letters for the a/h files, and letters in another order within a
# side -- python-chess accepted both, and neither changes which rights are
# named. A right whose rook or king has left is then dropped with the same note
# as a stale KQkq right, as main did. A VALID root's FEN carries the KQkq field.
_SHREDDER = "normalised Shredder castling field"
_ORDER = "normalised castling field order"
_CASTLING_NORMALISED = {
    "r3k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1": ("KQkq", _SHREDDER),
    "r3k2r/8/8/8/8/8/8/R3K2R w AHah - 0 1": ("KQkq", _SHREDDER),
    "r3k2r/8/8/8/8/8/8/R3K2R b Hk - 0 1": ("Kk", _SHREDDER),
    "r3k2r/8/8/8/8/8/8/1R2K2R w HAha - 0 1": ("KQkq", _SHREDDER),
    "1r2k2r/8/8/8/8/8/8/R3K2R w HAha - 0 1": ("KQkq", _SHREDDER),
    "r3k2r/8/8/8/8/8/8/1R2K2R w A - 0 1": ("Q", _SHREDDER),
    "r3k2r/8/8/8/8/8/8/R3K2R w AK - 0 1": ("KQ", _SHREDDER),
    "r3k2r/8/8/8/8/8/8/R3K2R w HQ - 0 1": ("KQ", _SHREDDER),
    "r3k2r/8/8/8/8/8/8/R3K2R w ah - 0 1": ("kq", _SHREDDER),
    "r3k2r/8/8/8/8/8/8/R3K2R w QK - 0 1": ("KQ", _ORDER),
    "r3k2r/8/8/8/8/8/8/R3K2R w Kqk - 0 1": ("Kkq", _ORDER),
    "r3k2r/8/8/8/8/8/8/R3K2R w QKqk - 0 1": ("KQkq", _ORDER),
}

# `Position.status()` computes no check flag without exactly one king per side
# (slice 1's documented divergence), so such a rejection no longer lists them.
_CHECK_FLAG_NAMES = (", opposite check", ", too many checkers", ", impossible check")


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


def _kings_per_side(fen: str) -> tuple[int, int]:
    placement = fen.split()[0]
    return placement.count("K"), placement.count("k")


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
    if fen in _CASTLING_NORMALISED:
        fields = fen.split()
        (fields[2], style), field = _CASTLING_NORMALISED[fen], fields[2]
        if before["root_fen"] == fen:  # a VALID root: main kept the sent FEN
            expected["root_fen"] = " ".join(fields)
        notes = before["notes"]
        assert isinstance(notes, list)
        expected["notes"] = [f"{style} {field} -> {fields[2]}", *notes]
    if isinstance(message, str) and fen is not None and _kings_per_side(fen) != (1, 1):
        for name in _CHECK_FLAG_NAMES:
            message = message.replace(name, "")
        expected["message"] = message
    assert now == expected


def test_the_golden_table_covers_each_stated_difference() -> None:
    """The exceptions above are each exercised, so none of them is dead."""
    fens = [_fen_of(str(row["line"])) for row in _GOLDEN]
    assert {fen for fen in fens if fen in _REFUSED_BY_DESIGN} == set(_REFUSED_BY_DESIGN)
    assert {fen for fen in fens if fen in _CASTLING_NORMALISED} == set(_CASTLING_NORMALISED)
    normalised = {m for row in _GOLDEN if row["accepted"] for m in row["parsed"]} & set(_KING_TAKES_ROOK)
    assert normalised == set(_KING_TAKES_ROOK)
    dropped = [row for row in _GOLDEN if isinstance(row["message"], str)
               and any(name in row["message"] for name in _CHECK_FLAG_NAMES)
               and _kings_per_side(str(_fen_of(str(row["line"])))) != (1, 1)]
    assert dropped, "no golden row exercises the dropped check flags"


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


# ── refusals always set the position error ─────────────────────────────────


@pytest.mark.parametrize("field", ["halfmove", "fullmove"])
def test_a_counter_past_the_int_string_limit_is_refused_and_go_answers_0000(
    field: str, capsys: pytest.CaptureFixture[str],
) -> None:
    """Codex P2 on #1841: 5,000 digits made `int()` raise a plain ValueError
    that escaped admission, so `_position_error` stayed unset and the next
    `go` searched the PREVIOUS position. As on main, the command is refused and
    the `go` after it answers `bestmove 0000` without searching."""
    from tests.test_uci_time_forfeits import _mock_worker

    from chess_anti_engine.uci.engine import EngineOptions

    digits = "1" * 5000
    counters = f"{digits} 1" if field == "halfmove" else f"0 {digits}"
    worker = _mock_worker()
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        capsys.readouterr()
        engine.dispatch(parse_command(f"position fen 4k3/8/8/8/8/8/8/4K2R w K - {counters}"))
        out = capsys.readouterr().out
        assert out.startswith("info string position: rejected (FEN ")
        assert "has 5000 digits, more than 4300" in out
        assert "error handling" not in out
        assert engine._position_error is not None
        assert engine._position.move_history() == ["e2e4"]  # kept, and flagged
        engine.dispatch(parse_command("go nodes 1"))
        out = capsys.readouterr().out
        assert "go refused: the last position command was rejected" in out
        assert out.strip().splitlines()[-1] == "bestmove 0000"
        worker.run.assert_not_called()
    finally:
        engine.close()


def _garbage(rng: random.Random) -> tuple[str, tuple[str, ...]]:
    """A FEN-ish string and move list: valid FENs mangled character by
    character, odd field counts, long and non-ASCII counters, random castling
    and en-passant fields, and random move tokens."""
    alphabet = "pnbrqkPNBRQK12345678/ -wbKQkqabcdefghAH0123456789~+_@#K٣é\t"
    base = rng.choice([chess.STARTING_FEN, *[s for s in _STARTS if s is not None]])
    chars = list(base)
    for _ in range(rng.randint(0, 6)):
        i = rng.randrange(len(chars) + 1)
        op = rng.random()
        if op < 0.4 and chars:
            chars[min(i, len(chars) - 1)] = rng.choice(alphabet)
        elif op < 0.7:
            chars.insert(i, rng.choice(alphabet))
        elif chars:
            del chars[min(i, len(chars) - 1)]
    fen = "".join(chars)
    fields = fen.split()
    roll = rng.random()
    if roll < 0.1 and len(fields) >= 4:
        fields[rng.choice([4, 5]) if len(fields) >= 6 else -1] = rng.choice(["9" * rng.choice([4299, 4301, 6000]), "٣", "-0", "1e3"])
    elif roll < 0.2 and len(fields) >= 3:
        fields[2] = "".join(rng.choice("KQkqHAhaBbXx-") for _ in range(rng.randint(1, 6)))
    elif roll < 0.3 and len(fields) >= 4:
        fields[3] = rng.choice(["e3", "e6", "a9", "z1", "-", "--", "e"])
    fen = " ".join(fields[:rng.choice([1, 2, 4, 6, 7])]) if rng.random() < 0.15 else " ".join(fields)
    tokens = ["e2e4", "e7e5", "g1f3", "e1h1", "e1g1", "0000", "P@e4", "e7e8k", "a7a8q", "zz11",
              "e2e2", "e2", "K1e2", "e1e2e3", "", "a1a8", "h7h8n"]
    moves = tuple(rng.choice(tokens) for _ in range(rng.randint(0, 5)))
    return fen, moves


def test_admission_answers_garbage_with_a_refusal_never_an_exception() -> None:
    """Whatever arrives, `_validate_position` returns a validated position or
    the reason it refuses -- through the full path and the prefix path."""
    rng = random.Random("slice2-garbage")
    prefix = Engine._validate_position(_cmd("position startpos moves e2e4 e7e5"))
    assert isinstance(prefix, _ValidatedPosition)
    accepted = refused = 0
    for _ in range(3000):
        fen, moves = _garbage(rng)
        for cmd in (CmdPosition(fen=fen, moves=moves), CmdPosition(fen=None, moves=("e2e4", "e7e5", *moves))):
            v = Engine._validate_position(cmd, prefix=prefix)
            assert isinstance(v, (str, _ValidatedPosition)), (cmd, v)
            if isinstance(v, str):
                refused += 1
            else:
                accepted += 1
                assert v.board.fen() == v.position.fen(), cmd
        assert [m.uci() for m in prefix.board.move_stack] == ["e2e4", "e7e5"] or len(
            prefix.board.move_stack) > 2  # popped back, or taken over by an accepted extension
        if len(prefix.board.move_stack) != len(prefix.moves):
            prefix = Engine._validate_position(_cmd("position startpos moves e2e4 e7e5"))
            assert isinstance(prefix, _ValidatedPosition)
    assert accepted > 300, accepted
    assert refused > 1500, refused


def test_an_exception_during_an_extension_is_refused_and_leaves_the_pair_consistent(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture,
) -> None:
    """The reviewer's injection: one exception between the projection's push
    and the return. The command is refused (so a `go` answers 0000), the
    cached projection is popped back, and re-sending the accepted line
    installs a projection holding exactly the position's moves."""
    from chess_anti_engine.uci import engine as engine_module

    engine = Engine(worker=MagicMock())
    engine._handle_position(_cmd("position startpos moves e2e4 e7e5"))
    real = engine_module._king_count_reason
    calls = [0]

    def fail_once(position: Position) -> str | None:
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("injected")
        return real(position)

    monkeypatch.setattr(engine_module, "_king_count_reason", fail_once)
    capsys.readouterr()
    engine._handle_position(_cmd("position startpos moves e2e4 e7e5 g1f3"))
    out = capsys.readouterr().out
    assert "position: rejected (internal error while validating it (RuntimeError: injected))" in out
    assert engine._position_error is not None
    # Logged with its traceback, not only refused: a bug must not pass for a bad FEN.
    records = [r for r in caplog.records if r.getMessage().startswith("position admission failed for ")]
    assert len(records) == 1, caplog.records
    assert records[0].levelname == "ERROR"
    assert records[0].exc_info is not None
    assert isinstance(records[0].exc_info[1], RuntimeError)
    assert "injected" in str(records[0].exc_info[1])
    last = engine._last_validated
    assert last is not None
    assert [m.uci() for m in last.board.move_stack] == ["e2e4", "e7e5"]
    engine._handle_position(_cmd("position startpos moves e2e4 e7e5"))
    assert engine._position_error is None
    assert engine._position.move_history() == ["e2e4", "e7e5"]
    assert [m.uci() for m in engine._board.move_stack] == ["e2e4", "e7e5"]
    assert [m.uci() for m in engine._pending_moves] == ["e2e4", "e7e5"]


def test_an_identical_command_never_hands_out_a_projection_ahead_of_its_position() -> None:
    """Defence in depth: a cached prefix whose projection holds more moves
    than it validated is not returned for an identical command."""
    first = Engine._validate_position(_cmd("position startpos moves e2e4 e7e5"))
    assert isinstance(first, _ValidatedPosition)
    first.board.push(chess.Move.from_uci("g1f3"))  # as if an extension had raised mid-way
    again = Engine._validate_position(_cmd("position startpos moves e2e4 e7e5"), prefix=first)
    assert isinstance(again, _ValidatedPosition)
    assert again is not first
    assert [m.uci() for m in again.board.move_stack] == ["e2e4", "e7e5"]
    assert again.position.move_history() == ["e2e4", "e7e5"]


# ── Shredder castling letters ──────────────────────────────────────────────


@pytest.mark.parametrize(("field", "expected"), [("HAha", "KQkq"), ("AHah", "KQkq"), ("Ha", "Kq"), ("Ah", "Qk")])
def test_shredder_letters_for_the_standard_rooks_are_played_as_kqkq(field: str, expected: str) -> None:
    fen = f"r3k2r/8/8/8/8/8/8/R3K2R w {field} - 0 1"
    board = chess.Board(fen)  # python-chess's reading, the behaviour kept
    v = Engine._validate_position(CmdPosition(fen=fen, moves=()))
    assert isinstance(v, _ValidatedPosition)
    assert v.position.fen().split()[2] == expected == board.castling_xfen()
    assert v.root_fen == f"r3k2r/8/8/8/8/8/8/R3K2R w {expected} - 0 1"
    assert v.notes == (f"normalised Shredder castling field {field} -> {expected}",)
    assert set(v.position.legal_moves()) == {m.uci() for m in board.legal_moves}


@pytest.mark.parametrize(("field", "reason"), [
    ("hA", "White's letters must come before Black's"),
    ("kqKQ", "White's letters must come before Black's"),
    ("HAhaH", "White's letters must come before Black's"),
    ("HH", "names the K right twice"),
    ("HK", "names the K right twice"),
    ("Qa", None),  # accepted: Q and q, each once, White first
    ("Hb", "file letter 'b' names an inner rook; Shredder file letters are read only for the a/h rooks (H/A/h/a) and Chess960 is not supported"),
    ("BHah", "file letter 'B' names an inner rook"),
])
def test_each_refused_castling_field_names_its_own_reason(field: str, reason: str | None) -> None:
    """Review on #1841: a right named twice (`HK`), Black's letters first
    (`hA`) and an inner rook's file (`b`) are different faults, each named."""
    fen = f"r3k2r/8/8/8/8/8/8/R3K2R w {field} - 0 1"
    v = Engine._validate_position(CmdPosition(fen=fen, moves=()))
    if reason is None:
        assert isinstance(v, _ValidatedPosition), v
        return
    assert isinstance(v, str)
    assert v.startswith(f"FEN {fen!r}: castling field {field!r}")
    assert reason in v


@pytest.mark.parametrize(("field", "expected"), [
    ("QK", "KQ"), ("AK", "KQ"), ("HQ", "KQ"), ("KH", None), ("qk", "kq"), ("ah", "kq"), ("QKqk", "KQkq"),
])
def test_order_and_letter_style_are_one_rule(field: str, expected: str | None) -> None:
    """Review on #1841: `AK` was re-sorted and accepted while `QK` was
    refused. Order within a side and letter style carry no meaning, so both
    are respelled as the KQkq subsequence (as python-chess accepted both) --
    and the same right in two styles (`KH`) is a right named twice."""
    fen = f"r3k2r/8/8/8/8/8/8/R3K2R w {field} - 0 1"
    v = Engine._validate_position(CmdPosition(fen=fen, moves=()))
    if expected is None:
        assert v == f"FEN {fen!r}: castling field {field!r} names the K right twice"
        return
    assert isinstance(v, _ValidatedPosition), v
    assert v.position.fen().split()[2] == expected == chess.Board(fen).castling_xfen()
    style = "Shredder castling field" if any(ch in "HAha" for ch in field) else "castling field order"
    assert v.notes == (f"normalised {style} {field} -> {expected}",)


@pytest.mark.parametrize(("fen", "dropped"), [
    ("1r2k2r/8/8/8/8/8/8/R3K2R w {} - 0 1", "KQk"),  # no rook on a8: q dropped
    ("r3k2r/8/8/8/8/8/8/1R2K2R w {} - 0 1", "Kkq"),  # no rook on a1: Q dropped
])
def test_a_stale_right_reads_the_same_in_shredder_and_kqkq_letters(fen: str, dropped: str) -> None:
    """Review round 2: `HAha` names the rights `KQkq` names, so a right whose
    rook has left is dropped with a note in both spellings, as main did --
    not refused in one and forgiven in the other."""
    kqkq = Engine._validate_position(CmdPosition(fen=fen.format("KQkq"), moves=()))
    shredder = Engine._validate_position(CmdPosition(fen=fen.format("HAha"), moves=()))
    assert isinstance(kqkq, _ValidatedPosition)
    assert isinstance(shredder, _ValidatedPosition)
    assert kqkq.position.fen().split()[2] == shredder.position.fen().split()[2] == dropped
    assert kqkq.root_fen == shredder.root_fen
    assert shredder.notes == (
        "normalised Shredder castling field HAha -> KQkq",
        f"normalised castling rights HAha -> {dropped} (a right without its king/rook on the home square)",
    )
    assert kqkq.notes == (
        f"normalised castling rights KQkq -> {dropped} (a right without its king/rook on the home square)",
    )


@pytest.mark.parametrize(("fen", "reason"), [
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN w kqKQ - 0 1", "placement rank 1 covers 7 files, not 8"),
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN w KK - 0 1", "placement rank 1 covers 7 files, not 8"),
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x hA - 0 1", "side to move must be 'w' or 'b', got 'x'"),
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w hA z9 0 1",
     "castling field 'hA': White's letters must come before Black's"),
])
def test_faults_are_named_in_field_order(fen: str, reason: str) -> None:
    """Review on #1850: the castling rule runs before `from_fen`, so a FEN
    with a bad placement or side to move AND a bad castling field named only
    the castling field. Faults are named in field order, as `from_fen` names
    every other one (python-chess checked castling before the placement; the
    golden rows keep its readings)."""
    v = Engine._validate_position(CmdPosition(fen=fen, moves=()))
    assert v == f"FEN {fen!r}: {reason}: {fen!r}" or (
        reason.startswith("castling") and v == f"FEN {fen!r}: {reason}"), v
