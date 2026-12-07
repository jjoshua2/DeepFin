"""An engine-owned chess position that does not import python-chess.

Slice 1 of #1831 (remove python-chess from the match runtime): the position
API the UCI engine will be rewired onto. Nothing in the engine uses it yet.
python-chess is the TEST-ONLY oracle for it (``tests/test_position_api.py``);
no rule here was transcribed from python-chess's source -- the move generator,
policy map, attack tables, check/mate/stalemate and en-passant legality are the
C core's (``encoding/_lc0_ext.c`` / ``_cboard_impl.h``), and the rest (FEN
admission, counters, history, status, draw predicates) is written from the
rules of chess and checked against python-chess as a black box.

Import contract: importing this module, and everything it imports at run
time, never imports ``chess``. ``chess_anti_engine.encoding``'s package
``__init__`` imports python-chess (through ``encode.py``), so the compiled
``_lc0_ext`` is loaded here WITHOUT executing that ``__init__``
(`_load_lc0_ext`), under its normal dotted name but without registering it in
``sys.modules`` (registering it would let a later ``import
chess_anti_engine.encoding._lc0_ext`` skip importing its parent package). A
later ordinary import then initialises nothing twice: CPython hands back the
same single-phase extension's cached contents, so the ``CBoard`` type is ONE
object either way. The native symbols this module needs
(`_NATIVE_SYMBOLS`) are refused at import when missing -- no fallback. They are
deliberately NOT in ``ext_check.REQUIRED_SYMBOLS`` yet: no production entry
point uses this module; the rewire that makes one use it must add them.

Model
-----
A `Position` is a root (from `startpos` / `from_fen`) plus the moves pushed
since, and keeps ALL of that history itself -- distinct from the C board's
7-position encoder ring and its 128-entry repetition stack -- so
`repetition_count` is exact over the whole game. Halfmove clock and fullmove
number are exact Python integers (the C board stores the clock in 8 bits).

Squares are 0..63, a1 = 0, b1 = 1, ..., h8 = 63 (python-chess's numbering).
Moves are given either as UCI strings (``e2e4``, ``e7e8n``; castling as the
king's two-square move ``e1g1``) or as the engine's 4672 action indices (the
search's move ids: ``from_square_oriented * 73 + plane``, oriented so the side
to move plays "up" the board). Legal moves are ALWAYS listed in ascending
action-index order (the order ``CBoard.legal_move_indices`` returns).

FEN admission (`from_fen`)
--------------------------
Mirrors python-chess's ``Board(fen)``: a STRUCTURAL parse. A FEN that parses
is accepted whatever its legality; `status` then reports what is wrong with
it, with the same flag names as python-chess's ``Board.status()``. Accepted,
as python-chess accepts them:

* 1 to 6 whitespace-separated fields; missing trailing fields default to
  ``w - - 0 1``; any run of whitespace separates fields, and leading or
  trailing whitespace is ignored;
* counters with leading zeros (``007``), of any size; a fullmove number of 0
  reads as 1;
* castling rights whose king or rook is not on its home square (status
  ``BAD_CASTLING_RIGHTS``; `fen` prints only the rights that survive, as
  python-chess does; `clean_castling_rights` gives them). A ``Q`` / ``q``
  whose side has a king but no rook anywhere on its back rank is dropped at
  parse time, because python-chess drops it too (so it reports such a FEN as
  VALID); the exercisable rights are the same either way;
* any en-passant square a1..h8 (status ``INVALID_EP_SQUARE`` when it is not one
  a double push could have left; ``fen(en_passant="fen")`` prints it as given);
* any number of pieces, pawns or kings, pawns on the back rank, the side not
  to move in check (each reported by `status`).

Rejected (`FenError`, a ``ValueError``), as python-chess rejects them: more
than six fields; a placement without exactly 8 ranks of exactly 8 squares; a
character outside ``PNBRQKpnbrqk1-8``; two consecutive digits (``44``); a turn
other than ``w`` / ``b``; an en-passant field other than ``-`` or a square
name; a negative or non-numeric counter. Rejected DELIBERATELY although
python-chess accepts them (standard FEN for standard chess only):

* a counter that is not plain ASCII digits (python-chess's ``int()`` also takes
  ``+1``, ``1_0`` and non-ASCII digits);
* a castling field other than ``-`` or a non-empty subsequence of ``KQkq`` in
  that order (python-chess also takes duplicates such as ``KK``, other orders
  such as ``QK``, and Shredder/X-FEN file letters such as ``AH``);
* the crazyhouse promoted-piece marker ``~`` (python-chess ignores it on the
  board but then reports a ``K~`` king as no king at all).

Domain of the move rules
------------------------
Move generation, `push`, `parse_uci`, `uci`, `is_check` / `is_checkmate` /
`is_stalemate` and the fifty/seventy-five-move and claim predicates need
exactly one king of each colour and raise `PositionError` otherwise (the C
generator has no defined answer there). `status` is defined everywhere, but
computes its check-derived flags (``OPPOSITE_CHECK``, ``TOO_MANY_CHECKERS``,
``IMPOSSIBLE_CHECK``) only with one king per side: python-chess picks one of
several kings there, and such a position is already flagged ``NO_*_KING`` /
``TOO_MANY_KINGS``. Castling is accepted only as the king's two-square move:
python-chess also reads king-takes-own-rook (``e1h1``) as castling in standard
chess, which this class rejects as illegal. An en-passant square is handed to
the move generator only when it is
pawn-consistent -- on the third/sixth rank for the side that just moved, the
square itself empty, and that side's pawn on the square beyond it -- because
the C board resolves an en-passant capture by removing a PAWN from that
square. python-chess also generates a "capture" onto a FEN's en-passant square
with no pawn (or a non-pawn) behind it; this class does not (such a square is
always ``INVALID_EP_SQUARE``, and the engine's admission drops it). Positions
flagged ``OPPOSITE_CHECK`` are accepted but outside the tested domain.
"""
from __future__ import annotations

import enum
import importlib
import importlib.machinery
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chess_anti_engine.encoding._lc0_ext import CBoard

__all__ = [
    "STARTING_FEN",
    "FenError",
    "IllegalMoveError",
    "MalformedMoveError",
    "Position",
    "PositionError",
    "Status",
    "from_fen",
    "square_name",
    "startpos",
]

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

_LC0_EXT = "chess_anti_engine.encoding._lc0_ext"
_NATIVE_SYMBOLS = ("CBoard", "position_legal_moves", "position_in_check", "position_attackers")


def _load_lc0_ext() -> ModuleType:
    """The compiled ``_lc0_ext``, loaded without ``chess_anti_engine.encoding``'s
    ``__init__`` (which imports python-chess) unless that package is already
    imported. Same file, same loader, same module name as an ordinary import,
    so whichever comes first, there is one ``CBoard`` type."""
    loaded = sys.modules.get(_LC0_EXT)
    if loaded is not None:
        return loaded
    if "chess_anti_engine.encoding" in sys.modules:
        return importlib.import_module(_LC0_EXT)
    encoding_dir = Path(__file__).resolve().parent / "encoding"
    found = importlib.machinery.PathFinder.find_spec("_lc0_ext", [str(encoding_dir)])
    origin = None if found is None else found.origin
    if origin is None or not origin.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)):
        raise ImportError(f"{_LC0_EXT} is not built: no compiled extension in {encoding_dir}")
    spec = importlib.util.spec_from_file_location(_LC0_EXT, origin)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {_LC0_EXT} from {origin}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # CPython's single-phase extension init files the module in sys.modules
    # itself; take it out again (see the module doc).
    if sys.modules.get(_LC0_EXT) is module:
        del sys.modules[_LC0_EXT]
    return module


_ext = _load_lc0_ext()
_missing_native = [name for name in _NATIVE_SYMBOLS if name not in vars(_ext)]
if _missing_native:
    raise ImportError(
        f"{_LC0_EXT} lacks {', '.join(_missing_native)}: rebuild the extensions "
        "(scripts/build_production_extensions.py)"
    )
_CBoardType = _ext.CBoard
_native_legal_moves = _ext.position_legal_moves
_native_in_check = _ext.position_in_check
_native_attackers = _ext.position_attackers


class FenError(ValueError):
    """A FEN string that is not structurally valid."""


class MalformedMoveError(ValueError):
    """A move that is not a well-formed UCI string or action index."""


class IllegalMoveError(ValueError):
    """A well-formed move that is not legal in the position."""


class PositionError(ValueError):
    """A query outside the position's defined domain (see the module doc)."""


class Status(enum.IntFlag):
    """What makes a position unreachable or unplayable. The flag NAMES (and
    meanings, as measured against python-chess 1.11.2) are python-chess's
    ``chess.Status`` names; the numeric values are this module's own."""

    VALID = 0
    EMPTY = enum.auto()
    NO_WHITE_KING = enum.auto()
    NO_BLACK_KING = enum.auto()
    TOO_MANY_KINGS = enum.auto()
    TOO_MANY_WHITE_PAWNS = enum.auto()
    TOO_MANY_BLACK_PAWNS = enum.auto()
    PAWNS_ON_BACKRANK = enum.auto()
    TOO_MANY_WHITE_PIECES = enum.auto()
    TOO_MANY_BLACK_PIECES = enum.auto()
    BAD_CASTLING_RIGHTS = enum.auto()
    INVALID_EP_SQUARE = enum.auto()
    OPPOSITE_CHECK = enum.auto()
    TOO_MANY_CHECKERS = enum.auto()
    IMPOSSIBLE_CHECK = enum.auto()


_FILES = "abcdefgh"
_SQUARE_NAMES = tuple(f + r for r in "12345678" for f in _FILES)
_SQUARE_INDEX = {name: i for i, name in enumerate(_SQUARE_NAMES)}
_PIECE_SYMBOLS = "pnbrqk"  # index = the C board's piece type (PAWN=0 .. KING=5)
_PROMOTION_SUFFIX = ("", "", "n", "b", "r", "q")  # by the C board's promotion code
_PROMOTION_CODE = {"n": 2, "b": 3, "r": 4, "q": 5}

# The C board's castling bits.
_WK, _WQ, _BK, _BQ = 1, 2, 4, 8
# (bit, FEN letter, king home square, rook home square, white?)
_CASTLING = (
    (_WK, "K", 4, 7, True),
    (_WQ, "Q", 4, 0, True),
    (_BK, "k", 60, 63, False),
    (_BQ, "q", 60, 56, False),
)

_RANK_1 = 0xFF
_RANK_8 = 0xFF << 56
_LIGHT_SQUARES = 0x55AA55AA55AA55AA
_DARK_SQUARES = ~_LIGHT_SQUARES & (2**64 - 1)


def square_name(square: int) -> str:
    """``0`` -> ``"a1"`` ... ``63`` -> ``"h8"``."""
    return _SQUARE_NAMES[square]


def _bit(square: int) -> int:
    return 1 << square


def _popcount(bb: int) -> int:
    return bin(bb).count("1")


def _squares(bb: int) -> list[int]:
    out: list[int] = []
    while bb:
        low = bb & -bb
        out.append(low.bit_length() - 1)
        bb ^= low
    return out


def _parse_counter(text: str, what: str, fen: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise FenError(f"{what} must be a non-negative decimal integer, got {text!r}: {fen!r}")
    return int(text)


def _parse_placement(text: str, fen: str) -> tuple[list[int], int, int]:
    """(piece bitboards by C piece type, white occupancy, black occupancy)."""
    rows = text.split("/")
    if len(rows) != 8:
        raise FenError(f"expected 8 ranks in the piece placement, got {len(rows)}: {fen!r}")
    pieces = [0] * 6
    occ_white = occ_black = 0
    for row_index, row in enumerate(rows):
        rank = 7 - row_index
        file = 0
        previous_digit = False
        for ch in row:
            if ch in "12345678":
                if previous_digit:
                    raise FenError(f"two consecutive digits in rank {rank + 1} {row!r}: {fen!r}")
                file += int(ch)
                previous_digit = True
            elif ch.lower() in _PIECE_SYMBOLS and ch.isascii():
                if file >= 8:
                    raise FenError(f"rank {rank + 1} {row!r} has more than 8 squares: {fen!r}")
                square = rank * 8 + file
                pieces[_PIECE_SYMBOLS.index(ch.lower())] |= _bit(square)
                if ch.isupper():
                    occ_white |= _bit(square)
                else:
                    occ_black |= _bit(square)
                file += 1
                previous_digit = False
            else:
                raise FenError(f"invalid character {ch!r} in the piece placement: {fen!r}")
            if file > 8:
                raise FenError(f"rank {rank + 1} {row!r} has more than 8 squares: {fen!r}")
        if file != 8:
            raise FenError(f"rank {rank + 1} {row!r} has {file} squares, expected 8: {fen!r}")
    return pieces, occ_white, occ_black


def _parse_castling(text: str, fen: str) -> int:
    if text == "-":
        return 0
    rights = 0
    position = 0
    for ch in text:
        index = "KQkq".find(ch, position)
        if index < 0:
            raise FenError(
                f"castling field must be '-' or a subsequence of 'KQkq' in that order, "
                f"got {text!r}: {fen!r}"
            )
        rights |= _CASTLING[index][0]
        position = index + 1
    return rights


class _Move:
    __slots__ = ("action", "from_square", "promotion", "to_square", "uci")

    def __init__(self, action: int, from_square: int, to_square: int, promotion: int) -> None:
        self.action = action
        self.from_square = from_square
        self.to_square = to_square
        self.promotion = promotion
        self.uci = _SQUARE_NAMES[from_square] + _SQUARE_NAMES[to_square] + _PROMOTION_SUFFIX[promotion]


class Position:
    """A chess position plus the full game history that led to it.

    Build one with `startpos`, `from_fen` or `copy`; never directly."""

    __slots__ = (
        "_actions", "_board", "_by_action", "_by_uci", "_fullmove", "_halfmove",
        "_keys", "_moves", "_raw_ep", "_stack",
    )

    # ── construction ────────────────────────────────────────────────────────

    def __init__(
        self, board: CBoard, halfmove: int, fullmove: int, raw_ep: int | None, *,
        stack: list[tuple[CBoard, int, int, int | None]] | None = None,
        keys: list[tuple[object, ...]] | None = None,
        moves: list[str] | None = None, actions: list[int] | None = None,
    ) -> None:
        """Internal: use `startpos`, `from_fen` or `copy`. ``board`` becomes
        this object's own (it is mutated in place by `push`)."""
        self._board = board
        self._halfmove = halfmove
        self._fullmove = fullmove
        self._raw_ep = raw_ep
        # (board before the move, halfmove, fullmove, stored ep) per pushed move.
        # The snapshots are never mutated (pop installs a COPY of one), so
        # copies may share them.
        self._stack: list[tuple[CBoard, int, int, int | None]] = [] if stack is None else stack
        self._moves: list[str] = [] if moves is None else moves
        self._actions: list[int] = [] if actions is None else actions
        self._by_action: dict[int, _Move] | None = None
        self._by_uci: dict[str, int] | None = None
        # One repetition key per position since the root, root first.
        self._keys: list[tuple[object, ...]] = [self._repetition_key()] if keys is None else keys

    @classmethod
    def _root(
        cls, pieces: list[int], occ_white: int, occ_black: int, white_to_move: bool,
        castling: int, raw_ep: int | None, halfmove: int, fullmove: int,
    ) -> Position:
        ply = (fullmove - 1) * 2 + (0 if white_to_move else 1)
        board_ep = raw_ep if raw_ep is not None and _ep_is_pawn_consistent(
            raw_ep, white_to_move, pieces[0], occ_white, occ_black) else -1
        board = _CBoardType.from_raw(
            pieces[0], pieces[1], pieces[2], pieces[3], pieces[4], pieces[5],
            occ_white, occ_black, 1 if white_to_move else 0, castling, board_ep,
            min(halfmove, 255), ply % 65536,
        )
        return cls(board, halfmove, fullmove, raw_ep)

    def copy(self, *, history: bool = True) -> Position:
        """An independent copy. ``history=False`` makes the current position the
        new root: no moves to pop, and repetitions counted from here."""
        b = self._board
        if not history:
            return Position._root(
                [b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings],
                b.occ_white, b.occ_black, bool(b.turn), b.castling, self._raw_ep,
                self._halfmove, self._fullmove,
            )
        other = Position(
            b.copy(), self._halfmove, self._fullmove, self._raw_ep,
            stack=list(self._stack), keys=list(self._keys),
            moves=list(self._moves), actions=list(self._actions),
        )
        other._by_action = self._by_action
        other._by_uci = self._by_uci
        return other

    # ── FEN ────────────────────────────────────────────────────────────────

    def board_fen(self) -> str:
        """The piece-placement field."""
        return self._board.fen().split(" ", 1)[0]

    def fen(self, *, en_passant: str = "legal") -> str:
        """The FEN. ``en_passant="legal"`` (the default, python-chess's default
        too) prints the en-passant square only when an en-passant capture is
        legal; ``"fen"`` prints the square as stored (set after every double
        push, or as the root FEN gave it). Castling prints the rights that
        survive `clean_castling_rights`. Counters are exact."""
        if en_passant == "legal":
            ep = self._board.ep_square if self._board.has_legal_en_passant() else None
        elif en_passant == "fen":
            ep = self._raw_ep
        else:
            raise ValueError(f"en_passant must be 'legal' or 'fen', got {en_passant!r}")
        rights = self.clean_castling_rights()
        castling = "".join(letter for bit, letter, *_ in _CASTLING if rights & bit) or "-"
        return " ".join((
            self.board_fen(), "w" if self.turn else "b", castling,
            "-" if ep is None else _SQUARE_NAMES[ep], str(self._halfmove), str(self._fullmove),
        ))

    # ── simple state ───────────────────────────────────────────────────────

    @property
    def turn(self) -> bool:
        """True when White is to move."""
        return bool(self._board.turn)

    @property
    def halfmove_clock(self) -> int:
        return self._halfmove

    @property
    def fullmove_number(self) -> int:
        return self._fullmove

    @property
    def ep_square(self) -> int | None:
        """The stored en-passant square (see ``fen(en_passant="fen")``)."""
        return self._raw_ep

    def ply(self) -> int:
        """Half-moves since the game start implied by the fullmove number."""
        return (self._fullmove - 1) * 2 + (0 if self.turn else 1)

    def piece_at(self, square: int) -> str | None:
        """The FEN letter of the piece on ``square`` (upper case White), or None."""
        b = self._board
        bit = _bit(square)
        if b.occ_white & bit:
            white = True
        elif b.occ_black & bit:
            white = False
        else:
            return None
        for symbol, bb in zip(_PIECE_SYMBOLS, (b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings),
                              strict=True):
            if bb & bit:
                return symbol.upper() if white else symbol
        return None

    def castling_rights(self) -> int:
        """The stored castling bits (K=1, Q=2, k=4, q=8), possibly including
        rights whose king or rook is not at home."""
        return self._board.castling

    def clean_castling_rights(self) -> int:
        """The stored rights whose king AND rook still stand on their home
        squares; only these can ever be exercised."""
        b = self._board
        rights = 0
        for bit, _letter, king_square, rook_square, white in _CASTLING:
            own = b.occ_white if white else b.occ_black
            if (self._board.castling & bit and b.kings & own & _bit(king_square)
                    and b.rooks & own & _bit(rook_square)):
                rights |= bit
        return rights

    # ── moves ──────────────────────────────────────────────────────────────

    def _require_kings(self) -> None:
        b = self._board
        if _popcount(b.kings & b.occ_white) != 1 or _popcount(b.kings & b.occ_black) != 1:
            raise PositionError(f"move rules need exactly one king per side: {self.fen(en_passant='fen')}")

    def _legal(self) -> dict[int, _Move]:
        if self._by_action is None:
            self._require_kings()
            moves = {a: _Move(a, f, t, p) for a, f, t, p in _native_legal_moves(self._board)}
            self._by_action = moves
            self._by_uci = {m.uci: a for a, m in moves.items()}
        return self._by_action

    def legal_actions(self) -> list[int]:
        """The legal moves as 4672 action indices, ascending."""
        return list(self._legal())

    def legal_moves(self) -> list[str]:
        """The legal moves as UCI strings, in ascending action-index order."""
        return [m.uci for m in self._legal().values()]

    def parse_uci(self, uci: str) -> int:
        """The action index of a LEGAL move given in UCI. Raises
        `MalformedMoveError` for a string that is not a UCI move (the null move
        ``0000`` included: it is never legal) and `IllegalMoveError` for a
        well-formed move that is not legal here."""
        if uci == "0000":
            raise MalformedMoveError("the null move 0000 is not a legal move")
        if not (len(uci) in (4, 5) and uci[0] in _FILES and uci[1] in "12345678"
                and uci[2] in _FILES and uci[3] in "12345678"
                and (len(uci) == 4 or uci[4] in _PROMOTION_CODE)):
            raise MalformedMoveError(f"{uci!r} is not a UCI move (e.g. e2e4, e7e8q)")
        self._legal()
        assert self._by_uci is not None
        action = self._by_uci.get(uci)
        if action is None:
            raise IllegalMoveError(f"{uci} is illegal in {self.fen()}")
        return action

    def uci(self, action: int) -> str:
        """The UCI string of a LEGAL action index."""
        move = self._legal().get(self._checked_action(action))
        if move is None:
            raise IllegalMoveError(f"action {action} is illegal in {self.fen()}")
        return move.uci

    @staticmethod
    def _checked_action(action: object) -> int:
        if isinstance(action, bool) or not isinstance(action, int):
            raise MalformedMoveError(f"an action index must be an int, got {type(action).__name__}")
        if not 0 <= action < 4672:
            raise MalformedMoveError(f"action index {action} is outside 0..4671")
        return action

    def push(self, move: int | str) -> None:
        """Play a LEGAL move, given as a UCI string or an action index. The move
        is checked against the legal set before anything changes."""
        if isinstance(move, str):
            action = self.parse_uci(move)
        else:
            action = self._checked_action(move)
        record = self._legal().get(action)
        if record is None:
            raise IllegalMoveError(f"action {action} is illegal in {self.fen()}")
        b = self._board
        mover_white = bool(b.turn)
        theirs = b.occ_black if mover_white else b.occ_white
        zeroing = bool(b.pawns & _bit(record.from_square)) or bool(theirs & _bit(record.to_square))
        snapshot = b.copy()
        b.push_index(action)
        self._stack.append((snapshot, self._halfmove, self._fullmove, self._raw_ep))
        self._halfmove = 0 if zeroing else self._halfmove + 1
        if not mover_white:
            self._fullmove += 1
        self._raw_ep = b.ep_square
        self._moves.append(record.uci)
        self._actions.append(action)
        self._by_action = None
        self._by_uci = None
        self._keys.append(self._repetition_key())

    def pop(self) -> str:
        """Take back the last move; returns its UCI string."""
        if not self._stack:
            raise IndexError("pop from a position with no moves")
        snapshot, self._halfmove, self._fullmove, self._raw_ep = self._stack.pop()
        self._board = snapshot.copy()
        self._keys.pop()
        self._actions.pop()
        self._by_action = None
        self._by_uci = None
        return self._moves.pop()

    def move_history(self) -> list[str]:
        """The moves pushed since the root, oldest first, as UCI strings."""
        return list(self._moves)

    def action_history(self) -> list[int]:
        """The moves pushed since the root, oldest first, as action indices."""
        return list(self._actions)

    # ── check, mate, material ──────────────────────────────────────────────

    def is_check(self) -> bool:
        self._require_kings()
        return bool(_native_in_check(self._board))

    def checkers(self) -> int:
        """Bitboard of the pieces giving check to the side to move (0 when the
        side to move does not have exactly one king)."""
        b = self._board
        own = b.occ_white if b.turn else b.occ_black
        kings = b.kings & own
        if _popcount(kings) != 1:
            return 0
        return int(_native_attackers(b, not b.turn, kings.bit_length() - 1))

    def is_checkmate(self) -> bool:
        self._require_kings()
        return bool(self._board.is_checkmate())

    def is_stalemate(self) -> bool:
        self._require_kings()
        return bool(self._board.is_stalemate())

    def has_insufficient_material(self, white: bool) -> bool:
        """True when ``white``'s side (False: Black) cannot deliver mate by any
        sequence of legal moves, judged from material alone (sound, not
        complete: True only when mate is impossible)."""
        b = self._board
        own, theirs = (b.occ_white, b.occ_black) if white else (b.occ_black, b.occ_white)
        if own & (b.pawns | b.rooks | b.queens):
            return False
        if own & b.knights:
            # A lone knight mates only a king boxed in by its own men. A queen
            # cannot do the boxing: on any square next to a cornered king it
            # also attacks both of the knight's checking squares.
            return _popcount(own) <= 2 and not theirs & ~b.kings & ~b.queens
        if own & b.bishops:
            # Bishops on one square colour never attack the other, so the mated
            # king's flight squares of that other colour must be filled by its
            # own men -- ones that cannot then interpose on the checking
            # diagonal. A pawn or a knight can be such a blocker (as can a
            # bishop of the other colour, which the same-colour test already
            # excludes). A rook or queen does not count: in the corner
            # patterns a mate needs, such a blocker can interpose on the
            # checking diagonal. (python-chess's rule, measured, is the same.)
            same_colour = not b.bishops & _DARK_SQUARES or not b.bishops & _LIGHT_SQUARES
            return same_colour and not theirs & (b.pawns | b.knights)
        return True

    def is_insufficient_material(self) -> bool:
        """Neither side can mate (`has_insufficient_material` for both)."""
        return self.has_insufficient_material(True) and self.has_insufficient_material(False)

    # ── repetition and move-count rules ────────────────────────────────────

    def _repetition_key(self) -> tuple[object, ...]:
        """What identifies a position for repetition: placement, side to move,
        exercisable castling rights, and the en-passant square only when an
        en-passant capture is legal. Exact (no hash)."""
        b = self._board
        ep = b.ep_square if b.has_legal_en_passant() else None
        return (b.occ_white, b.occ_black, b.pawns, b.knights, b.bishops, b.rooks, b.queens,
                b.kings, b.turn, self.clean_castling_rights(), ep)

    def repetition_count(self) -> int:
        """How many times the current position has occurred in this game,
        counting the current occurrence and every earlier one since the root."""
        return self._keys.count(self._keys[-1])

    def is_repetition(self, count: int = 3) -> bool:
        return self.repetition_count() >= count

    def is_fivefold_repetition(self) -> bool:
        return self.repetition_count() >= 5

    def can_claim_threefold_repetition(self) -> bool:
        """The position has occurred three times, or some legal move produces
        a position that then has occurred three times."""
        if self.repetition_count() >= 3:
            return True
        for action in self.legal_actions():
            self.push(action)
            try:
                if self.repetition_count() >= 3:
                    return True
            finally:
                self.pop()
        return False

    def _has_legal_move(self) -> bool:
        return bool(self._legal())

    def is_fifty_moves(self) -> bool:
        """100 or more half-moves without a capture or pawn move, and the game
        has not already ended by mate or stalemate."""
        return self._halfmove >= 100 and self._has_legal_move()

    def is_seventyfive_moves(self) -> bool:
        """150 or more half-moves without a capture or pawn move, and the game
        has not already ended by mate or stalemate."""
        return self._halfmove >= 150 and self._has_legal_move()

    def can_claim_fifty_moves(self) -> bool:
        """`is_fifty_moves`, or some legal move makes it true."""
        if self.is_fifty_moves():
            return True
        if self._halfmove < 99:
            return False
        for action in self.legal_actions():
            self.push(action)
            try:
                if self.is_fifty_moves():
                    return True
            finally:
                self.pop()
        return False

    # ── status ─────────────────────────────────────────────────────────────

    def _ep_square_is_valid(self) -> bool:
        """The stored en-passant square is one a double push could have left:
        on the right rank, empty, the pushing side's pawn beyond it, and the
        push's start square empty."""
        ep = self._raw_ep
        if ep is None:
            return True
        b = self._board
        white_to_move = bool(b.turn)
        if not _ep_is_pawn_consistent(ep, white_to_move, b.pawns, b.occ_white, b.occ_black):
            return False
        start = ep + 8 if white_to_move else ep - 8
        return not (b.occ_white | b.occ_black) & _bit(start)

    def _impossible_check(self, checkers: int, king: int) -> bool:
        """Could the last move have produced this check at all? (Called only
        with one or two checkers.)"""
        b = self._board
        if self._raw_ep is not None and self._ep_square_is_valid():
            # The last move was the double push that left the en-passant
            # square: the pushed pawn checks, or the slider it uncovered by
            # leaving its start square does -- never both, never anything else.
            pushed = self._raw_ep - 8 if b.turn else self._raw_ep + 8
            start = self._raw_ep + 8 if b.turn else self._raw_ep - 8
            if checkers == _bit(pushed):
                return False
            if _popcount(checkers) == 1:
                slider = checkers.bit_length() - 1
                return not _strictly_between(slider, king, start)
            return True
        if _popcount(checkers) == 2:
            first, second = _squares(checkers)
            # Two checkers on one line through the king, on opposite sides of
            # it: no single move uncovers one and delivers the other.
            return _aligned(first, second, king)
        return False

    def status(self) -> Status:
        """Every reason the position is unreachable or unplayable (see `Status`)."""
        b = self._board
        flags = Status.VALID
        occupied = b.occ_white | b.occ_black
        if not occupied:
            flags |= Status.EMPTY
        if not b.kings & b.occ_white:
            flags |= Status.NO_WHITE_KING
        if not b.kings & b.occ_black:
            flags |= Status.NO_BLACK_KING
        if _popcount(b.kings) > 2:
            flags |= Status.TOO_MANY_KINGS
        if _popcount(b.pawns & b.occ_white) > 8:
            flags |= Status.TOO_MANY_WHITE_PAWNS
        if _popcount(b.pawns & b.occ_black) > 8:
            flags |= Status.TOO_MANY_BLACK_PAWNS
        if b.pawns & (_RANK_1 | _RANK_8):
            flags |= Status.PAWNS_ON_BACKRANK
        if _popcount(b.occ_white) > 16:
            flags |= Status.TOO_MANY_WHITE_PIECES
        if _popcount(b.occ_black) > 16:
            flags |= Status.TOO_MANY_BLACK_PIECES
        if self.clean_castling_rights() != b.castling:
            flags |= Status.BAD_CASTLING_RIGHTS
        if not self._ep_square_is_valid():
            flags |= Status.INVALID_EP_SQUARE
        if flags & (Status.NO_WHITE_KING | Status.NO_BLACK_KING | Status.TOO_MANY_KINGS):
            # The check-derived flags need one king per side. Without that the
            # position is already unplayable, and python-chess's own answers
            # there depend on which of several kings it happens to pick.
            return flags
        own_king = (b.kings & (b.occ_white if b.turn else b.occ_black)).bit_length() - 1
        their_king = (b.kings & (b.occ_black if b.turn else b.occ_white)).bit_length() - 1
        if _native_attackers(b, bool(b.turn), their_king):
            flags |= Status.OPPOSITE_CHECK
        checkers = int(_native_attackers(b, not b.turn, own_king))
        if _popcount(checkers) > 2:
            # No single move gives three checks; python-chess also sets both.
            flags |= Status.TOO_MANY_CHECKERS | Status.IMPOSSIBLE_CHECK
        elif checkers and self._impossible_check(checkers, own_king):
            flags |= Status.IMPOSSIBLE_CHECK
        return flags

    def is_valid(self) -> bool:
        return self.status() == Status.VALID

    def __repr__(self) -> str:
        return f"Position({self.fen()!r}, moves={len(self._moves)})"


def _ep_is_pawn_consistent(ep: int, white_to_move: bool, pawns: int, occ_white: int, occ_black: int) -> bool:
    """On the sixth rank (White to move) / third rank (Black to move), empty,
    and the side that just moved has a pawn on the square beyond it."""
    if white_to_move:
        return ep // 8 == 5 and not (occ_white | occ_black) & _bit(ep) and bool(pawns & occ_black & _bit(ep - 8))
    return ep // 8 == 2 and not (occ_white | occ_black) & _bit(ep) and bool(pawns & occ_white & _bit(ep + 8))


def _direction(a: int, b: int) -> tuple[int, int] | None:
    """The unit step from square a towards square b along a rank, file or
    diagonal, or None when they share none."""
    df, dr = b % 8 - a % 8, b // 8 - a // 8
    if (df, dr) == (0, 0) or (df and dr and abs(df) != abs(dr)):
        return None
    return (df > 0) - (df < 0), (dr > 0) - (dr < 0)


def _strictly_between(a: int, b: int, square: int) -> bool:
    """``square`` lies on the line from a to b, strictly between them."""
    step = _direction(a, b)
    if step is None:
        return False
    f, r = a % 8 + step[0], a // 8 + step[1]
    while (f, r) != (b % 8, b // 8):
        if r * 8 + f == square:
            return True
        f, r = f + step[0], r + step[1]
    return False


def _aligned(first: int, second: int, king: int) -> bool:
    """The king stands on the line through both checkers, between them."""
    return _strictly_between(first, second, king)


def startpos() -> Position:
    """The standard starting position."""
    return from_fen(STARTING_FEN)


def from_fen(fen: str) -> Position:
    """Parse a FEN (see the module doc for exactly what is accepted)."""
    fields = fen.split()
    if not fields:
        raise FenError("empty FEN")
    if len(fields) > 6:
        raise FenError(f"a FEN has at most 6 fields, got {len(fields)}: {fen!r}")
    fields += ["w", "-", "-", "0", "1"][len(fields) - 1:]
    placement, turn, castling_text, ep_text, half_text, full_text = fields
    pieces, occ_white, occ_black = _parse_placement(placement, fen)
    if turn not in ("w", "b"):
        raise FenError(f"side to move must be 'w' or 'b', got {turn!r}: {fen!r}")
    castling = _parse_castling(castling_text, fen)
    # Mirrored python-chess quirk (measured, 1.11.2): it reads a castling
    # letter as a rook on the current back rank and silently DROPS a Q / q
    # whose side has a king but no rook on its back rank, so such a FEN is
    # VALID there rather than BAD_CASTLING_RIGHTS. Dropping it here too keeps
    # `status` equal; the exercisable rights are the same either way.
    if pieces[5] & occ_white and not pieces[3] & occ_white & _RANK_1:
        castling &= ~_WQ
    if pieces[5] & occ_black and not pieces[3] & occ_black & _RANK_8:
        castling &= ~_BQ
    if ep_text == "-":
        raw_ep = None
    elif ep_text in _SQUARE_INDEX:
        raw_ep = _SQUARE_INDEX[ep_text]
    else:
        raise FenError(f"en-passant field must be '-' or a square name, got {ep_text!r}: {fen!r}")
    halfmove = _parse_counter(half_text, "halfmove clock", fen)
    fullmove = max(1, _parse_counter(full_text, "fullmove number", fen))
    return Position._root(pieces, occ_white, occ_black, turn == "w", castling, raw_ep, halfmove, fullmove)
