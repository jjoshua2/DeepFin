"""An engine-owned chess position that does not import python-chess.

Slice 1 of #1831 (remove python-chess from the match runtime): the position
API the UCI engine is rewired onto. Since slice 2 the engine admits
`position` commands on it; since slice 3 the search's root board is
`Position.cboard()`.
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
chess_anti_engine.encoding._lc0_ext`` skip importing its parent package).
The file is located from this module's own ``__file__`` (not a resolved
path), so it is the same path string an ordinary import of the extension
derives, symlinked ``sys.path`` entries included. On that condition a later
ordinary import initialises nothing twice: CPython keys its single-phase
extension cache on (name, path) and hands back the cached contents, so the
``CBoard`` type is ONE object either way. (Were the paths to differ, the
extension's init would run again; it is idempotent and the type is static,
so even then there is one ``CBoard`` type.) The native symbols this module needs
(`_NATIVE_SYMBOLS`) are refused at import when missing -- no fallback -- and are
listed in ``ext_check.REQUIRED_SYMBOLS``, so the startup gate refuses a build
without them before the UCI engine (whose position admission runs here) starts.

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
* counters with leading zeros (``007``), up to 4,300 digits (CPython's default
  int-from-string limit, where python-chess's ``int()`` stopped too); a
  fullmove number of 0 reads as 1;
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
name; a negative or non-numeric counter, or one longer than 4,300 digits
(always `FenError`, never the interpreter's own ValueError). Rejected
DELIBERATELY although
python-chess accepts them (standard FEN for standard chess only):

* a counter that is not plain ASCII digits (python-chess's ``int()`` also takes
  ``+1``, ``1_0`` and non-ASCII digits);
* a castling field other than ``-`` or a non-empty subsequence of ``KQkq`` in
  that order (python-chess also takes duplicates such as ``KK``, other orders
  such as ``QK``, and Shredder/X-FEN file letters such as ``AH``);
* the crazyhouse promoted-piece marker ``~`` (python-chess ignores it on the
  board but then reports a ``K~`` king as no king at all);
* a non-ASCII piece letter (python-chess reads U+212A KELVIN SIGN as a king).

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

Further known differences from python-chess, all on positions today's engine
admission rejects outright (each pinned by a test):

* a pawn on its own back rank (``PAWNS_ON_BACKRANK``) gets no double push here;
  python-chess generates one (``a1a3`` from ``P3K3`` on rank 1);
* with zero or several kings on a side (``NO_*_KING`` / ``TOO_MANY_KINGS``),
  `fen`'s castling and en-passant fields, `clean_castling_rights` and
  ``BAD_CASTLING_RIGHTS`` can differ: python-chess reads castling letters
  against whichever king it picks, and calls an en-passant capture legal when
  the capturer has no king, where the C board has no king to test it against.

`Status` carries python-chess's flag NAMES, not its integer values: compare
flags by name, never as integers.

``VALID`` does not mean reachable. `status` matches python-chess's flags,
including where python-chess's ``IMPOSSIBLE_CHECK`` test after a double push
stops short of the rules of chess. Two such gaps are known, and both are pinned
by a test as parity with python-chess, not as chess:

* the pawn back on its start square would itself have attacked the king
  (``8/K7/8/2n5/6P1/5p1k/8/5B2 b - g3 0 1``: with the pawn on g2 the black
  king on h3 was in check with White to move);
* the pushed pawn gives check, but before the push the king was already
  attacked along a line the pawn now blocks
  (``3q4/8/8/6p1/5N1K/8/2bk4/8 w - g6 0 1``: Qd8 attacked h4 through g5).

Getting the rules' answer would take two changes in `_check_is_impossible`:
count the start-square pawn's attack, and apply the pre-push test to a check
by the pushed pawn as well.
"""
from __future__ import annotations

import enum
import importlib
import importlib.machinery
import importlib.util
import os
import sys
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
    "castling_as_two_square_move",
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
    # Unresolved on purpose: the ordinary import derives the path from the
    # same sys.path entry this module's __file__ came from.
    encoding_dir = os.path.join(os.path.dirname(__file__), "encoding")
    found = importlib.machinery.PathFinder.find_spec("_lc0_ext", [encoding_dir])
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
    ``chess.Status`` names; the integer values are this module's own and
    differ from python-chess's, so compare flags by name."""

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
    return bb.bit_count()


def _squares(bb: int) -> list[int]:
    out: list[int] = []
    while bb:
        low = bb & -bb
        out.append(low.bit_length() - 1)
        bb ^= low
    return out


# The longest counter `from_fen` converts: CPython's default limit on
# int-from-string conversion (``sys.int_info.default_max_str_digits``), past
# which python-chess's `int()` refused the FEN too. Bounded before converting,
# so a lowered interpreter limit cannot turn a long counter into a plain
# ValueError either (that is caught below as well).
_MAX_COUNTER_DIGITS = 4300


def _parse_counter(text: str, what: str, fen: str) -> int:
    if not (text.isascii() and text.isdigit()):
        raise FenError(f"{what} must be a non-negative decimal integer, got {text!r}: {fen!r}")
    if len(text) > _MAX_COUNTER_DIGITS:
        raise FenError(f"{what} has {len(text)} digits, more than {_MAX_COUNTER_DIGITS}: {fen[:80]!r}...")
    try:
        return int(text)
    except ValueError as exc:  # an interpreter limit set below the bound above
        raise FenError(f"{what} cannot be read ({exc}): {fen[:80]!r}...") from exc


# FEN piece letter -> (C board piece type, white?). ASCII letters only.
_PLACEMENT_LETTERS = {
    letter: (kind, letter.isupper())
    for kind, lower in enumerate(_PIECE_SYMBOLS) for letter in (lower, lower.upper())
}


def _parse_placement(text: str, fen: str) -> tuple[list[int], int, int]:
    """(piece bitboards by C piece type, white occupancy, black occupancy).

    One left-to-right pass with a cursor that starts on a8: a letter puts a
    man on the cursor square and steps one file, a digit 1-8 skips that many
    files, ``/`` moves to the a-file of the rank below once the current rank
    is exactly full. An empty-square count must be a single digit (``44`` is
    refused, as python-chess refuses it)."""
    pieces = [0] * 6
    by_colour = [0, 0]  # [black, white]
    rank, file = 7, 0
    counted_gap = False  # was the last character an empty-square count?
    for ch in text:
        if ch == "/":
            if file != 8:
                raise FenError(f"placement rank {rank + 1} covers {file} files, not 8: {fen!r}")
            if rank == 0:
                raise FenError(f"placement has more than 8 ranks: {fen!r}")
            rank, file, counted_gap = rank - 1, 0, False
        elif "1" <= ch <= "8":
            if counted_gap:
                raise FenError(f"placement rank {rank + 1}: a run of empty squares must be one digit: {fen!r}")
            file += int(ch)
            counted_gap = True
        elif ch in _PLACEMENT_LETTERS:
            if file == 8:
                raise FenError(f"placement rank {rank + 1} runs past the h-file: {fen!r}")
            kind, white = _PLACEMENT_LETTERS[ch]
            square_bit = _bit(rank * 8 + file)
            pieces[kind] |= square_bit
            by_colour[white] |= square_bit
            file += 1
            counted_gap = False
        else:
            raise FenError(f"placement: {ch!r} is not a piece letter, a digit 1-8 or '/': {fen!r}")
        if file > 8:
            raise FenError(f"placement rank {rank + 1} runs past the h-file: {fen!r}")
    if rank != 0:
        raise FenError(f"placement has {8 - rank} ranks, not 8: {fen!r}")
    if file != 8:
        raise FenError(f"placement rank 1 covers {file} files, not 8: {fen!r}")
    return pieces, by_colour[1], by_colour[0]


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


# (from_square << 9 | to_square << 3 | promotion) -> UCI string, filled as
# moves are first seen (a few thousand distinct keys at most). Building the
# legal-move table is on every `push`, so its strings are looked up, not built.
_UCI_BY_KEY: dict[int, str] = {}


def _uci_string(from_square: int, to_square: int, promotion: int) -> str:
    key = from_square << 9 | to_square << 3 | promotion
    uci = _UCI_BY_KEY.get(key)
    if uci is None:
        uci = _UCI_BY_KEY[key] = (
            _SQUARE_NAMES[from_square] + _SQUARE_NAMES[to_square] + _PROMOTION_SUFFIX[promotion])
    return uci


def _require_well_formed(uci: str) -> None:
    """`MalformedMoveError` unless ``uci`` is a UCI move string (the null move
    ``0000`` is refused too: it is never legal)."""
    if uci == "0000":
        raise MalformedMoveError("the null move 0000 is not a legal move")
    if not (len(uci) in (4, 5) and uci[0] in _FILES and uci[1] in "12345678"
            and uci[2] in _FILES and uci[3] in "12345678"
            and (len(uci) == 4 or uci[4] in _PROMOTION_CODE)):
        raise MalformedMoveError(f"{uci!r} is not a UCI move (e.g. e2e4, e7e8q)")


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
        # The legal moves, built on first use after each change: UCI ->
        # (action, from square, to square), in ascending action order; and its
        # inverse, action -> UCI, built only when an action is looked up.
        self._by_uci: dict[str, tuple[int, int, int]] | None = None
        self._by_action: dict[int, str] | None = None
        # Repetition keys of the positions BEFORE each pushed move (root
        # first), filled lazily from the snapshots by `_earlier_keys`: a key
        # costs a legal-en-passant test, and only repetition queries need one.
        self._keys: list[tuple[object, ...]] = [] if keys is None else keys

    @classmethod
    def _root(
        cls, pieces: list[int], occ_white: int, occ_black: int, white_to_move: bool,
        castling: int, raw_ep: int | None, halfmove: int, fullmove: int,
    ) -> Position:
        ply = (fullmove - 1) * 2 + (0 if white_to_move else 1)
        board_ep = raw_ep if raw_ep is not None and _ep_usable_by_generator(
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

    # ── the native board ───────────────────────────────────────────────────

    def cboard(self) -> CBoard:
        """An independent copy of this position's native board, as the search
        builds its root from (#1831 slice 3): the pieces, side, castling bits,
        the en-passant square the move generator uses, the rule-50 clock, the
        ply, and the 7-position history ring and repetition stack the native
        pushes since the root recorded -- what ``CBoard.from_board`` rebuilds
        from python-chess's move stack, without the walk. Its repetition stack
        holds the positions since the last zeroing move; ``from_board`` also
        keeps the position just before that move, which no later position can
        repeat (tests/test_position_cboard_handoff.py)."""
        return self._board.copy()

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
        return _clean_castling_rights(self._board)

    # ── moves ──────────────────────────────────────────────────────────────

    def king_counts(self) -> tuple[int, int]:
        """(white kings, black kings) on the board."""
        b = self._board
        return (b.kings & b.occ_white).bit_count(), (b.kings & b.occ_black).bit_count()

    def _require_kings(self) -> None:
        if self.king_counts() != (1, 1):
            raise PositionError(f"move rules need exactly one king per side: {self.fen(en_passant='fen')}")

    def _legal(self) -> dict[str, tuple[int, int, int]]:
        table = self._by_uci
        if table is None:
            self._require_kings()
            table = self._by_uci = {
                _uci_string(f, t, p): (a, f, t) for a, f, t, p in _native_legal_moves(self._board)
            }
        return table

    def _legal_by_action(self) -> dict[int, str]:
        inverse = self._by_action
        if inverse is None:
            inverse = self._by_action = {entry[0]: uci for uci, entry in self._legal().items()}
        return inverse

    def legal_actions(self) -> list[int]:
        """The legal moves as 4672 action indices, ascending."""
        return [entry[0] for entry in self._legal().values()]

    def legal_moves(self) -> list[str]:
        """The legal moves as UCI strings, in ascending action-index order."""
        return list(self._legal())

    def parse_uci(self, uci: str) -> int:
        """The action index of a LEGAL move given in UCI. Raises
        `MalformedMoveError` for a string that is not a UCI move (the null move
        ``0000`` included: it is never legal) and `IllegalMoveError` for a
        well-formed move that is not legal here."""
        _require_well_formed(uci)
        return self._lookup(uci)[0]

    def _lookup(self, uci: str) -> tuple[int, int, int]:
        """(action, from square, to square) of the well-formed move ``uci``,
        or `IllegalMoveError`. Reads the legal-move table when it is built,
        else scans the native move list without building it: `push` by UCI
        string, once per ply of every `position` the engine admits, then
        costs one native call and no table."""
        table = self._by_uci
        if table is not None:
            entry = table.get(uci)
        else:
            self._require_kings()
            from_square, to_square, suffix = _SQUARE_INDEX[uci[:2]], _SQUARE_INDEX[uci[2:4]], uci[4:]
            entry = None
            for a, f, t, p in _native_legal_moves(self._board):
                if f == from_square and t == to_square and _PROMOTION_SUFFIX[p] == suffix:
                    entry = (a, f, t)
                    break
        if entry is None:
            raise IllegalMoveError(f"{uci} is illegal in {self.fen()}")
        return entry

    def uci(self, action: int) -> str:
        """The UCI string of a LEGAL action index."""
        uci = self._legal_by_action().get(self._checked_action(action))
        if uci is None:
            raise IllegalMoveError(f"action {action} is illegal in {self.fen()}")
        return uci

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
            _require_well_formed(move)
            uci = move
        else:
            found = self._legal_by_action().get(self._checked_action(move))
            if found is None:
                raise IllegalMoveError(f"action {move} is illegal in {self.fen()}")
            uci = found
        action, from_square, to_square = self._lookup(uci)
        b = self._board
        mover_white = bool(b.turn)
        theirs = b.occ_black if mover_white else b.occ_white
        zeroing = bool(b.pawns & _bit(from_square)) or bool(theirs & _bit(to_square))
        snapshot = b.copy()
        b.push_index(action)
        self._stack.append((snapshot, self._halfmove, self._fullmove, self._raw_ep))
        self._halfmove = 0 if zeroing else self._halfmove + 1
        if not mover_white:
            self._fullmove += 1
        self._raw_ep = b.ep_square
        self._moves.append(uci)
        self._actions.append(action)
        self._by_uci = None
        self._by_action = None

    def pop(self) -> str:
        """Take back the last move; returns its UCI string."""
        if not self._stack:
            raise IndexError("pop from a position with no moves")
        snapshot, self._halfmove, self._fullmove, self._raw_ep = self._stack.pop()
        self._board = snapshot.copy()
        del self._keys[len(self._stack):]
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
        """True when ``white``'s side (False: Black) can never give mate,
        judged from material alone -- sound, not complete. The dead cases
        recognised (each one a FIDE dead position for that side):

        1. bare king: the side has no man but its king;
        2. lone knight: the side has a knight and at most one other man (its
           king), and the opponent has no man but kings and queens. A knight
           mates only a king walled in by its own men, and a queen used as that
           wall can always take the knight on its checking square (python-chess
           draws the same line; measured);
        3. one-colour bishops: the side's men besides its king are all
           bishops, every bishop on the board stands on one square colour, and
           the opponent has no pawn or knight. Such bishops never attack the
           other colour, so the mated king's flight squares of that colour must
           be walled by men that then cannot interpose on the checking
           diagonal, and only a pawn or a knight manages that.
        """
        b = self._board
        own, theirs = (b.occ_white, b.occ_black) if white else (b.occ_black, b.occ_white)
        if own & (b.pawns | b.rooks | b.queens):
            return False  # a pawn, rook or queen can always force or help mate
        knights = _popcount(own & b.knights)
        bishops = _popcount(own & b.bishops)
        if not knights and not bishops:
            return True  # case 1
        if not knights:
            bishops_on_light = bool(b.bishops & _LIGHT_SQUARES)
            bishops_on_dark = bool(b.bishops & _DARK_SQUARES)
            walls = theirs & (b.pawns | b.knights)
            return bishops_on_light != bishops_on_dark and not walls  # case 3
        men = _popcount(own)
        return men <= 2 and not theirs & ~(b.kings | b.queens)  # case 2

    def is_insufficient_material(self) -> bool:
        """Neither side can mate (`has_insufficient_material` for both)."""
        return self.has_insufficient_material(True) and self.has_insufficient_material(False)

    # ── repetition and move-count rules ────────────────────────────────────

    def _earlier_keys(self) -> list[tuple[object, ...]]:
        """The repetition key of every position before the current one, root
        first (one per pushed move), computing the missing ones from the
        stack's snapshots, which are never mutated."""
        keys = self._keys
        for snapshot, *_ in self._stack[len(keys):]:
            keys.append(_repetition_key(snapshot))
        return keys

    def repetition_count(self) -> int:
        """How many times the current position has occurred in this game,
        counting the current occurrence and every earlier one since the root."""
        return self._earlier_keys().count(_repetition_key(self._board)) + 1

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

    def _real_double_push(self) -> tuple[int, int] | None:
        """(start, landing) of the double push by the side that just moved that
        left the stored en-passant square -- when one could have: the square is
        on the rank such a push skips, it and the start square are empty, and
        that side's pawn stands on the landing square. Otherwise None."""
        ep = self._raw_ep
        if ep is None:
            return None
        b = self._board
        push = _double_push_squares(ep, bool(b.turn))
        if push is None:
            return None
        start, landing = push
        mover = b.occ_black if b.turn else b.occ_white
        empty = ~(b.occ_white | b.occ_black)
        if empty & _bit(start) and empty & _bit(ep) and b.pawns & mover & _bit(landing):
            return push
        return None

    def _check_is_impossible(self, checkers: int, king: int) -> bool:
        """No single legal move by the side that just moved produces these
        (one or two) checkers on ``king``."""
        b = self._board
        push = self._real_double_push()
        if push is not None:
            # That move was the double push. Two checkers cannot come from it
            # (the pushed pawn checks from a square no line through its start
            # square reaches the king from). A check by the pushed pawn itself
            # is accepted as it stands. Any other single checker must have been
            # uncovered by the push, and the king must not have been attacked
            # before it: rebuild the board as it stood -- start square filled,
            # landing square empty -- and look for the mover's attackers. The
            # pawn's own attack from its start square is not counted (a
            # stand-in of the defending side fills that square), which is where
            # python-chess draws the line (measured). Both shortcuts are
            # tolerances that match python-chess, not rules of chess (module
            # notes, "VALID does not mean reachable").
            if _popcount(checkers) == 2:
                return True
            start, landing = push
            if checkers == _bit(landing):
                return False
            mover_white = not b.turn
            stand_in = _bit(start)
            occ_white, occ_black = b.occ_white, b.occ_black
            if mover_white:
                occ_white &= ~_bit(landing)
                occ_black |= stand_in
            else:
                occ_black &= ~_bit(landing)
                occ_white |= stand_in
            pawns = (b.pawns & ~_bit(landing)) | stand_in
            before = _CBoardType.from_raw(
                pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings,
                occ_white, occ_black, 1 if mover_white else 0, 0, -1, 0)
            return bool(_native_attackers(before, mover_white, king))
        if _popcount(checkers) == 2:
            # Two checkers with the king between them on one line: whichever
            # moved last, the other's line already ran through the king.
            first, second = _squares(checkers)
            return _strictly_between(first, second, king)
        return False

    def status(self) -> Status:
        """The reasons python-chess's `status` would give for the position
        being unreachable or unplayable (see `Status`). Grouped by subject:
        kings, pawns, men per side, castling, en passant, check.

        ``VALID`` does not mean reachable: like python-chess, this misses some
        impossible checks after a double push (see the module notes)."""
        b = self._board
        flags = Status.VALID
        white_kings = _popcount(b.kings & b.occ_white)
        black_kings = _popcount(b.kings & b.occ_black)
        # Kings.
        if not white_kings:
            flags |= Status.NO_WHITE_KING
        if not black_kings:
            flags |= Status.NO_BLACK_KING
        if white_kings + black_kings > 2:
            flags |= Status.TOO_MANY_KINGS
        # Pawns.
        if _popcount(b.pawns & b.occ_white) > 8:
            flags |= Status.TOO_MANY_WHITE_PAWNS
        if _popcount(b.pawns & b.occ_black) > 8:
            flags |= Status.TOO_MANY_BLACK_PAWNS
        if b.pawns & (_RANK_1 | _RANK_8):
            flags |= Status.PAWNS_ON_BACKRANK
        # Men per side.
        if not b.occ_white | b.occ_black:
            flags |= Status.EMPTY
        if _popcount(b.occ_white) > 16:
            flags |= Status.TOO_MANY_WHITE_PIECES
        if _popcount(b.occ_black) > 16:
            flags |= Status.TOO_MANY_BLACK_PIECES
        # Castling.
        if b.castling != self.clean_castling_rights():
            flags |= Status.BAD_CASTLING_RIGHTS
        # En passant.
        if self._raw_ep is not None and self._real_double_push() is None:
            flags |= Status.INVALID_EP_SQUARE
        # Check -- only with one king a side: otherwise the position is already
        # unplayable, and python-chess's answers depend on which of several
        # kings it picks.
        if white_kings != 1 or black_kings != 1:
            return flags
        mover_king = (b.kings & (b.occ_white if b.turn else b.occ_black)).bit_length() - 1
        other_king = (b.kings & (b.occ_black if b.turn else b.occ_white)).bit_length() - 1
        if _native_attackers(b, bool(b.turn), other_king):
            flags |= Status.OPPOSITE_CHECK
        checkers = int(_native_attackers(b, not b.turn, mover_king))
        if _popcount(checkers) >= 3:
            # No single move gives three checks; python-chess sets both flags.
            flags |= Status.TOO_MANY_CHECKERS | Status.IMPOSSIBLE_CHECK
        elif checkers and self._check_is_impossible(checkers, mover_king):
            flags |= Status.IMPOSSIBLE_CHECK
        return flags

    def is_valid(self) -> bool:
        return self.status() == Status.VALID

    def __repr__(self) -> str:
        return f"Position({self.fen()!r}, moves={len(self._moves)})"


def _clean_castling_rights(b: CBoard) -> int:
    """`Position.clean_castling_rights` of a C board."""
    rights = 0
    for bit, _letter, king_square, rook_square, white in _CASTLING:
        own = b.occ_white if white else b.occ_black
        if b.castling & bit and b.kings & own & _bit(king_square) and b.rooks & own & _bit(rook_square):
            rights |= bit
    return rights


def _repetition_key(b: CBoard) -> tuple[object, ...]:
    """What identifies a position for repetition: placement, side to move,
    exercisable castling rights, and the en-passant square only when an
    en-passant capture is legal. Exact (no hash)."""
    ep = b.ep_square if b.has_legal_en_passant() else None
    return (b.occ_white, b.occ_black, b.pawns, b.knights, b.bishops, b.rooks, b.queens,
            b.kings, b.turn, _clean_castling_rights(b), ep)


def _double_push_squares(ep: int, white_to_move: bool) -> tuple[int, int] | None:
    """(start, landing) of the opponent's double push that skips ``ep``, or
    None when ``ep`` is not on the rank such a push skips."""
    if white_to_move:
        return (ep + 8, ep - 8) if ep // 8 == 5 else None
    return (ep - 8, ep + 8) if ep // 8 == 2 else None


def _ep_usable_by_generator(ep: int, white_to_move: bool, pawns: int, occ_white: int, occ_black: int) -> bool:
    """The C generator resolves an en-passant capture by taking a pawn off the
    landing square, so it gets the square only when that pawn is there (and
    the square itself is empty)."""
    push = _double_push_squares(ep, white_to_move)
    if push is None:
        return False
    landing = push[1]
    mover = occ_black if white_to_move else occ_white
    return not (occ_white | occ_black) & _bit(ep) and bool(pawns & mover & _bit(landing))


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


# King-takes-own-rook castling (``e1h1``), which python-chess accepted from a
# GUI in standard chess: the move -> (the king's home square, the rook's
# corner, the standard two-square move).
_KING_TAKES_ROOK = {
    "e1h1": (4, 7, "e1g1"), "e1a1": (4, 0, "e1c1"),
    "e8h8": (60, 63, "e8g8"), "e8a8": (60, 56, "e8c8"),
}


def castling_as_two_square_move(position: Position, uci: str) -> str:
    """``uci`` as python-chess's standard-chess ``Move.from_uci`` + legality
    read it: king-takes-own-rook castling (``e1h1``) becomes the standard
    two-square move (``e1g1``) when the side to move's king is on its home
    square and its own rook on that corner -- where the king-takes-rook move
    could mean nothing else (Chess960 is not supported). Whether the castle is
    LEGAL is still `Position.push`'s call; every other string comes back
    unchanged."""
    entry = _KING_TAKES_ROOK.get(uci)
    if entry is None:
        return uci
    king_square, rook_square, standard = entry
    king, rook = ("K", "R") if position.turn else ("k", "r")
    if (king_square < 8) != position.turn:
        return uci
    if position.piece_at(king_square) == king and position.piece_at(rook_square) == rook:
        return standard
    return uci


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
