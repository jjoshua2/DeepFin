"""The Stockfish driver's move checks must read FENs and moves as python-chess did.

`_validated_searchmoves` and `_validated_position_history` used to read the
position with python-chess (``chess.Board(fen)``, ``board.is_legal``,
``board.push``, ``board.fen()``). They now read it with the native `Position`.
This file keeps the python-chess definitions as the oracle and compares the two
on a fixed, seeded set: random games from several roots (castling, en passant,
promotion), king-takes-own-rook castling, illegal and malformed tokens, final
FENs the history does not reach, and a grid of FEN spellings python-chess took
(castling-field letters and order, counter spellings, placement markers),
and en-passant squares whatever stands behind them.

What still differs is pinned at the end: a king marked promoted (``K~``); the
searchmoves legality check on a FEN where a side does not have exactly one
king; and, on positions python-chess itself calls invalid, moves its generator
allowed and the native one does not (a back-rank pawn's double push, capturing
the king).
"""
from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Sequence

import chess
import pytest

from chess_anti_engine.stockfish import uci as sf_uci
from chess_anti_engine.stockfish.uci import _validated_position_history, _validated_searchmoves

# ── the python-chess definitions (as of main 2a86205), uncached ─────────────


def _oracle_searchmoves(fen: str, searchmoves: Sequence[str]) -> list[str]:
    tokens = [str(move) for move in searchmoves]
    for token in tokens:
        if not sf_uci._UCI_MOVE_RE.match(token):
            raise ValueError(
                f"searchmoves contains a malformed UCI move: {token!r} "
                "(expected long algebraic, e.g. 'e2e4' or 'e7e8q')",
            )
    try:
        board = chess.Board(fen)
    except ValueError:
        return tokens
    for token in tokens:
        if not board.is_legal(chess.Move.from_uci(token)):
            raise ValueError(
                f"searchmoves contains a move that is not legal in this "
                f"position: {token!r} (fen {fen!r})",
            )
    return tokens


def _oracle_history(fen: str, root_fen: str, moves: tuple[object, ...]) -> tuple[str, tuple[object, ...]]:
    try:
        requested = chess.Board(fen)
        board = chess.Board(root_fen)
    except ValueError as exc:
        raise ValueError("history requires valid root and requested FENs") from exc
    if not board.is_valid():
        raise ValueError("history root is not a valid standard-chess position")
    root = board.fen(en_passant="fen")
    for token in moves:
        if not isinstance(token, str) or not sf_uci._UCI_MOVE_RE.fullmatch(token):
            raise ValueError(f"history contains a malformed UCI move: {token!r}")
        move = chess.Move.from_uci(token)
        if not board.is_legal(move):
            raise ValueError(f"history contains an illegal move: {token!r}")
        board.push(move)
    if board.fen() != requested.fen():
        raise ValueError("history does not reproduce the requested final FEN")
    return root, moves


# ── helpers ─────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _empty_cache():
    sf_uci._prefix_cache.clear()
    yield
    sf_uci._prefix_cache.clear()


def _outcome(fn: Callable[..., object], *args: object) -> tuple[str, object]:
    try:
        return ("ok", fn(*args))
    except ValueError as exc:
        return ("err", str(exc))


def _history(fen: str, root: str, moves: tuple[str, ...]) -> object:
    return _validated_position_history(fen, root_fen=root, root_moves=moves)


def _check_history(fen: str, root: str, moves: tuple[str, ...]) -> None:
    expected = _outcome(_oracle_history, fen, root, moves)
    # Twice: cold, then through the validated-prefix cache.
    for _ in range(2):
        assert _outcome(_history, fen, root, moves) == expected, (fen, root, moves)


def _check_searchmoves(fen: str, tokens: Sequence[str]) -> None:
    assert _outcome(_validated_searchmoves, fen, tokens) == _outcome(_oracle_searchmoves, fen, tokens), (
        fen, tokens)


_KING_TAKES_ROOK = ("e1h1", "e1a1", "e8h8", "e8a8")

_ROOTS = (
    chess.STARTING_FEN,
    "r3k2r/pp3ppp/8/8/8/8/PP3PPP/R3K2R w KQkq - 0 1",
    "r3k2r/1pp1pppp/8/3pP3/8/8/PPPP1PPP/R3K2R w KQkq d6 0 9",
    "4k3/1P4P1/8/8/8/8/1p4p1/4K3 w - - 0 40",
    "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 17 30",
)


# ── random games ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("seed", "root"), list(enumerate(_ROOTS)) + [(s + 10, r) for s, r in enumerate(_ROOTS)])
def test_random_games_match_python_chess(seed: int, root: str) -> None:
    rng = random.Random(seed)
    board = chess.Board(root)
    moves: list[str] = []
    for _ply in range(100):
        legal = [m.uci() for m in board.legal_moves]
        if not legal:
            break
        fen = board.fen()
        snap = tuple(moves)
        _check_history(fen, root, snap)
        # Searchmoves: a legal subset, king-takes-own-rook spellings, every
        # pseudo-legal-looking token on a few squares, and a malformed one.
        _check_searchmoves(fen, rng.sample(legal, min(3, len(legal))))
        for token in _KING_TAKES_ROOK:
            _check_searchmoves(fen, [token])
            _check_history(fen, root, (*snap, token))
        own = [chess.square_name(sq) for sq in chess.SquareSet(board.occupied_co[board.turn])]
        for origin in rng.sample(own, min(2, len(own))):
            for target in rng.sample(chess.SQUARE_NAMES, 6):
                if origin != target:
                    _check_searchmoves(fen, [origin + target])
                    _check_searchmoves(fen, [origin + target + "q"])
        _check_searchmoves(fen, [legal[0], "e2e4x"])
        # Errors past a cached prefix, and final FENs the history misses.
        _check_history(fen, root, (*snap, "a1a1"))
        _check_history(fen, root, (*snap, "zz"))
        _check_history(chess.STARTING_FEN if fen != chess.STARTING_FEN else root, root, snap)
        _check_history(fen.rsplit(" ", 2)[0] + " 99 99", root, snap)
        if _ply % 5 == 0:
            # Requested FENs naming every square of the rank a double push
            # skips: python-chess printed such a square, pawn behind it or not,
            # whenever a capture onto it looked legal.
            fields = fen.split()
            for file in "abcdefgh":
                fields[3] = file + ("6" if board.turn else "3")
                _check_history(" ".join(fields), root, snap)
                rank = "5" if board.turn else "4"
                for side in (-1, 1):
                    origin = "abcdefgh"[("abcdefgh".index(file) + side) % 8] + rank
                    _check_searchmoves(" ".join(fields), [origin + fields[3]])
        move = rng.choice(legal)
        # Play the king-takes-own-rook spelling of a castle when it has one.
        spelled = {"e1g1": "e1h1", "e1c1": "e1a1", "e8g8": "e8h8", "e8c8": "e8a8"}
        if board.is_castling(chess.Move.from_uci(move)) and rng.random() < 0.5:
            move = spelled[move]
        board.push(chess.Move.from_uci(move))
        moves.append(move)
    _check_history(board.fen(), root, tuple(moves))


# ── FEN spellings python-chess took ─────────────────────────────────────────

_PLACEMENTS = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
    "r3k2r/8/8/8/8/8/8/R3K2R",
    "r3k2r/8/8/8/8/8/8/R4K1R",  # white king off e1
    "1r2k1r1/8/8/8/8/8/8/1R2K1R1",  # rooks off the corners
    "4k3/8/8/8/8/8/8/4K3",  # no rooks
    "4k2r/8/8/8/8/8/8/R3K3",  # one rook a side
    "2r1k1r1/8/8/8/8/8/8/R1R1K2R",  # inner and corner rooks
    "r3k2r/8/8/8/8/8/8/R2K3R",  # king left of e1
)
_WHITE_LETTERS = ["".join(p) for n in range(3) for p in itertools.product("KQAHB", repeat=n)]
_BLACK_LETTERS = ["".join(p) for n in range(3) for p in itertools.product("kqahb", repeat=n)]
# Every one- and two-letter spelling of one side's rights against a few of the
# other side's (the two sides are read by the same code, mirrored).
_FEW = ("", "K", "Q", "KQ", "H", "A", "HA", "B")
_CASTLING_FIELDS = sorted(
    {(w + b) or "-" for w in _WHITE_LETTERS for b in (f.lower() for f in _FEW)}
    | {(w + b) or "-" for w in _FEW for b in _BLACK_LETTERS}
    | {"kqKQ", "KQkq-", "KQkqK", "kK", "--", "X", "KQkqkq"})


def _fen_checks(fen: str, *, castling_only: bool = False) -> None:
    try:
        board = chess.Board(fen)
    except ValueError:
        board = None
    tokens = [*_KING_TAKES_ROOK, "e1g1", "e1c1", "e8g8", "e8c8"]
    if not castling_only:
        tokens.append("a2a3")
        if board is not None:
            tokens += [m.uci() for m in board.legal_moves][:6]
            tokens += [m.uci() for m in board.generate_pseudo_legal_ep()]
    for token in tokens:
        _check_searchmoves(fen, [token])
    _check_history(fen, fen, ())
    if board is not None:
        _check_history(board.fen(), fen, ())
        if board.is_valid():
            legal = list(board.legal_moves)
            moves = [m for m in legal if board.is_castling(m)]
            if not castling_only:
                moves = legal[:3] + moves
            for move in moves:
                after = board.copy(stack=False)
                after.push(move)
                _check_history(after.fen(), fen, (move.uci(),))


@pytest.mark.parametrize("placement", _PLACEMENTS)
@pytest.mark.parametrize("turn", ["w", "b"])
def test_castling_field_spellings_match_python_chess(placement: str, turn: str) -> None:
    for field in _CASTLING_FIELDS:
        _fen_checks(f"{placement} {turn} {field} - 0 1", castling_only=True)


_COUNTERS = ("0 1", "+0 1", "0 +1", "1_0 2", "\u0663 \u0664", "0 0", "-1 1", "0 -1", "a 1", "00 01",
             "7", "", "5 6 7")


@pytest.mark.parametrize("counters", _COUNTERS)
def test_counter_spellings_match_python_chess(counters: str) -> None:
    for root in _ROOTS:
        fields = root.split()[:4]
        _fen_checks(" ".join(fields) + (" " + counters if counters else ""))


@pytest.mark.parametrize("fen", [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e3 0 1",  # phantom EP square
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq z9 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 extra",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR   w  KQkq  -  0  1",
    "rnbq~kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",  # '~' after a black queen
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNQ~QKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQ~KBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQ~~KBNR w KQkq - 0 1",
    "~rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQ\u212aBNR w KQkq - 0 1",  # KELVIN SIGN king
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQ\u212aBNR w KQkq - 0 1".replace("8/8/8/8", "8/8/8/7Q"),
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNRR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/44/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
    "4k3/8/8/8/8/8/8/4K2R w KQ - 0 1",
    "4k3/8/8/8/8/8/8/R3K3 w K - 0 1",
    "1n2k3/8/8/8/8/8/8/4K3 b - - 0 1",
    "4k3/4R3/8/8/8/8/8/4K3 w - - 0 1",  # side not to move in check
    "4k3/8/8/3P4/8/8/8/4K3 w - e6 0 1",  # en-passant square with no pawn behind it
    "4k3/8/8/3P1P2/8/8/8/4K3 w - e6 0 1",
    "4k3/8/8/r2P3K/8/8/8/8 w - e6 0 1",  # ... where the capture would expose the king
    "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1",
    "4k3/8/8/8/3p4/8/8/4K3 b - e3 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
])
def test_odd_fens_match_python_chess(fen: str) -> None:
    _fen_checks(fen)


# ── en passant, whatever stands behind the square ──────────────────────────
#
# python-chess generated a capture onto an empty en-passant square whatever
# stood behind it and judged it with its own king-safety rules; an opposing
# piece standing there still counted (a rook there gave check across the rank,
# and could pin or skewer). These are the cases a review found, and a seeded
# scan of random placements around such a square.


@pytest.mark.parametrize("fen", [
    "4k3/8/8/2KPr3/8/8/8/8 w - e6 0 1",  # a rook behind the square, beside the king
    "4k3/8/8/3Pr2K/8/8/8/8 w - e6 0 1",
    "7K/8/8/3Pb3/8/8/8/4k3 w - e6 0 1",  # a bishop behind it, on the king's diagonal
    "2b1k3/8/8/3Pn3/6K1/8/8/8 w - e6 0 1",  # a knight behind it, giving check
    "8/8/8/8/2kpR3/8/8/4K3 b - e3 0 1",
    "8/8/4K3/2Pk4/3n4/8/r7/8 w kq d6 48 71",  # a king behind it
    "4k3/8/8/3PK3/8/8/8/8 w - e6 0 1",
])
def test_en_passant_onto_occupied_landing_matches_python_chess(fen: str) -> None:
    _fen_checks(fen)


@pytest.mark.parametrize(("fen", "root", "moves"), [
    ("4k3/8/8/2KPr3/8/8/8/8 w - e6 1 2", "4k3/8/8/2KP4/8/8/8/4r3 b - - 0 1", ("e1e5",)),
    ("2b1k3/8/8/3Pn3/6K1/8/8/8 w - e6 1 2", "2b1k3/3n4/8/3P4/6K1/8/8/8 b - - 0 1", ("d7e5",)),
])
def test_history_final_fen_with_occupied_landing_matches_python_chess(
    fen: str, root: str, moves: tuple[str, ...],
) -> None:
    _check_history(fen, root, moves)


def _random_en_passant_fen(rng: random.Random) -> str:
    white = rng.random() < 0.5
    file = rng.randrange(8)
    ep = (40 if white else 16) + file
    landing = ep - 8 if white else ep + 8
    squares: list[str | None] = [None] * 64
    for side in (file - 1, file + 1):
        if 0 <= side < 8 and rng.random() < 0.7:
            squares[landing // 8 * 8 + side] = "P" if white else "p"
    squares[landing] = rng.choice([None, "N", "B", "R", "Q", "n", "b", "r", "q", "K", "k", "P", "p"])
    for king in "Kk":
        while king not in squares:
            square = rng.choice([landing // 8 * 8 + rng.randrange(8), rng.randrange(64)])
            if squares[square] is None and square != ep:
                squares[square] = king
    for _ in range(rng.randint(0, 6)):
        square, piece = rng.randrange(64), rng.choice("PNBRQpnbrq")
        if squares[square] is None and square != ep and not (piece in "Pp" and square // 8 in (0, 7)):
            squares[square] = piece
    board = chess.Board(None)
    for square, piece in enumerate(squares):
        if piece is not None:
            board.set_piece_at(square, chess.Piece.from_symbol(piece))
    return board.board_fen() + (" w - " if white else " b - ") + chess.square_name(ep) + " 0 1"


@pytest.mark.parametrize("seed", range(4))
def test_random_en_passant_placements_match_python_chess(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(150):
        fen = _random_en_passant_fen(rng)
        for move in chess.Board(fen).generate_pseudo_legal_ep():
            _check_searchmoves(fen, [move.uci()])
        fields = fen.split()
        fields[3] = "-"
        root = " ".join(fields)
        if chess.Board(root).is_valid():
            _check_history(fen, root, ())


# ── what still differs ──────────────────────────────────────────────────────


def test_promoted_king_marker_is_refused() -> None:
    """python-chess read ``K~`` as a king it then did not treat as the king
    (its ``king()`` skips promoted kings): a crazyhouse spelling. It is
    refused here as an unreadable FEN, so the history check says so and the
    searchmoves legality check is skipped, as for any unreadable FEN."""
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQK~BNR w KQkq - 0 1"
    chess.Board(fen)  # python-chess took it
    with pytest.raises(ValueError, match="history requires valid root and requested FENs"):
        _validated_position_history(fen, root_fen=fen, root_moves=())
    assert _validated_searchmoves(fen, ["a2a5"]) == ["a2a5"]


@pytest.mark.parametrize("fen", [
    "8/8/8/8/8/8/8/R3K3 w - - 0 1",  # no black king
    "4k3/8/8/8/8/8/8/R7 w - - 0 1",  # no white king
    "4k3/8/8/8/8/8/8/R1K1K3 w - - 0 1",  # two white kings
])
def test_searchmoves_skip_legality_without_one_king_a_side(fen: str) -> None:
    """The native move generator needs exactly one king per side; python-chess
    checked such a FEN's moves without the king-safety rule. The legality
    check is skipped (Stockfish cannot search such a FEN either); the history
    check still refuses it as an invalid root, as python-chess did."""
    assert _validated_searchmoves(fen, ["a1a8", "h7h8"]) == ["a1a8", "h7h8"]
    with pytest.raises(ValueError, match="history root is not a valid standard-chess position"):
        _validated_position_history(fen, root_fen=fen, root_moves=())
    with pytest.raises(ValueError, match="history root is not a valid standard-chess position"):
        _oracle_history(fen, fen, ())


@pytest.mark.parametrize(("fen", "token"), [
    ("4k3/8/8/8/8/8/8/P3K3 w - - 0 1", "a1a3"),  # a pawn on its own back rank
    ("8/8/2kK4/8/Q7/8/8/8 w - - 0 1", "a4c6"),  # capturing the king
    ("8/8/8/8/8/8/4K3/4Qk2 w - - 0 1", "e1f1"),
])
def test_searchmoves_refuse_what_python_chess_allowed_on_invalid_positions(fen: str, token: str) -> None:
    """python-chess calls these positions invalid (a pawn on its back rank, the
    side not to move in check) and its generator still allowed these moves;
    the native generator does not, and the token is refused."""
    assert not chess.Board(fen).is_valid()
    assert _oracle_searchmoves(fen, [token]) == [token]
    with pytest.raises(ValueError, match="not legal in this position"):
        _validated_searchmoves(fen, [token])
