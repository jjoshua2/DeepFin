"""Selfplay label and adjudication table probes on the C prober (vendored Fathom).

The label functions in :mod:`chess_anti_engine.tablebase` (in-play
adjudication, game rescoring, the DTZ policy target) read WDL and DTZ through
:func:`get_label_tablebase`. It hands back a handle with python-chess's
``probe_wdl(board)`` / ``probe_dtz(board)`` contract that answers from
``_tb_ext`` (Fathom), so the labels no longer need python-chess's Syzygy
reader. The rule code on top (``rule50_match_status`` and friends) is
unchanged; only the table reads move.

**The answers are python-chess's, exactly.** Where the C prober answers a
position, its WDL and DTZ equal python-chess's (docs/tablebase_prober.md,
"Evidence"). Where it does not, python-chess sometimes still does: for a
position with MORE men than the loaded tables (a label walk probes every
position of up to 7 men), python-chess's ``probe_ab`` searches the captures
first and answers when one reaches the tables and wins outright (WDL 2, DTZ 1).
Fathom never answers above its largest table. :class:`FathomLabelTablebase`
therefore runs python-chess's own search above the tables -- a line-for-line
port of ``Tablebase.probe_wdl`` / ``probe_ab`` / ``probe_dtz_no_ep`` /
``probe_dtz`` (python-chess 1.11, GPL-3.0, the project's licence), in
python-chess's move order and with its alpha-beta windows -- and asks the C
prober at every node it can answer. The proof that the labels are identical is
``docs/experiments/2026-12-16-tb-labels-native-fathom.md``.

That port is exact only on a table set where "the C prober has no answer" can
mean nothing but "this position's own table is absent": every table has both
files, every table a capture or promotion reaches is present, and Fathom
registered every table file python-chess would open. Any other set (and any
second table set in one process, below) keeps python-chess's reader, so its
labels are unchanged by construction.

**One C table set per process.** Fathom's tables are process-global. The first
label path a process asks for loads them, unless something else (a UCI engine
in the same process) already holds a C table set, which is never replaced.
Every other path, and this one too once anything else re-initialises the C
set (detected per probe by the set's ``generation``, before and after it),
probes through python-chess, with one warning.
"""
from __future__ import annotations

import itertools
import logging
import os
import threading
from typing import TYPE_CHECKING

from chess_anti_engine.tb import _tb_ext

if TYPE_CHECKING:
    from collections.abc import Callable

    import chess
    import chess.syzygy

    from chess_anti_engine.encoding._lc0_ext import CBoard

    # tablebase.get_tablebase: python-chess's reader for a path, or None.
    PythonOpener = Callable[[str], chess.syzygy.Tablebase | None]
else:  # python-chess only when a chess.<name> is first used (utils/lazy_chess)
    from chess_anti_engine.utils import lazy_chess as chess

_log = logging.getLogger(__name__)

#: python-chess's ``chess.syzygy.TBPIECES``: the largest man count any Syzygy
#: table holds. Its probe searches one man above it (``probe_ab``).
TBPIECES = 7

#: python-chess ``chess.syzygy.WDL_TO_DTZ``.
_WDL_TO_DTZ = (-1, -101, 0, 101, 1)


class LabelTableMiss(KeyError):
    """No table answer: python-chess's ``KeyError`` / ``MissingTableError``.

    Every label caller already catches ``KeyError`` (``MissingTableError`` is
    one), so this is raised exactly where python-chess raises either."""


class _CNotExact(RuntimeError):
    """The C prober cannot give python-chess's answer here: the handle drops
    to python-chess for good and that probe is answered by python-chess."""


class _CRefusesPosition(Exception):
    """Fathom refuses this position as illegal; python-chess answers this one
    probe and the handle stays on the C prober."""


class _StaleCTables(_CNotExact):
    """The C table set changed under this handle (another loader re-initialised it)."""

    def __init__(self, path: str) -> None:
        super().__init__(f"the C table set was re-initialised by another loader (label path {path!r})")


def _dtz_before_zeroing(wdl: int) -> int:
    """python-chess ``chess.syzygy.dtz_before_zeroing``."""
    return ((wdl > 0) - (wdl < 0)) * (1 if abs(wdl) == 2 else 101)


class FathomLabelTablebase:
    """python-chess's ``Tablebase.probe_wdl`` / ``probe_dtz`` on the C tables.

    Holds the C set's ``generation`` from when it was loaded and checks it
    around every C read; a change raises :class:`_StaleCTables`, which
    :class:`LabelTablebase` turns into a switch to python-chess (the C tables
    may then be another path's, and an answer from them would be wrong)."""

    backend = "fathom"

    def __init__(self, path: str, generation: int) -> None:
        self.path = path
        self._generation = generation

    # -- C reads ------------------------------------------------------------

    def _c(self, fn, board: chess.Board) -> int | None:
        if _tb_ext.generation() != self._generation:
            raise _StaleCTables(self.path)
        try:
            value = fn(board.fen())
        except ValueError:
            # Fathom's legality gate (docs/tablebase_prober.md, "Where the two
            # probers answer differently", 1 and 2): no legal game reaches it,
            # but python-chess may answer, so python-chess answers this probe.
            raise _CRefusesPosition(board.fen()) from None
        if _tb_ext.generation() != self._generation:
            raise _StaleCTables(self.path)
        return value

    def _c_wdl(self, board: chess.Board) -> int | None:
        return self._c(_tb_ext.probe_wdl_fen, board)

    def _c_dtz(self, board: chess.Board) -> int | None:
        return self._c(_tb_ext.probe_dtz_fen, board)

    def probe_wdl_dtz_cboard(
        self, board: CBoard, *, wdl_decides: Callable[[int], bool] | None = None,
    ) -> tuple[int, int | None] | None:
        """WDL and DTZ of a castling-free CBoard with at most the loaded men,
        read in place (no FEN, no python-chess board), or None where the C
        prober gives no answer for it: no table (python-chess may still
        answer through its capture search, or raise) or a position it refuses
        (an illegal one, the refused ep class; python-chess may answer). The
        caller then asks python-chess, so a None never changes an answer.

        Where it answers, the values are python-chess's ``probe_wdl`` /
        ``probe_dtz`` of ``chess.Board(board.fen())``: the CBoard path reads the
        same position the FEN path does (it drops an ep square no pawn can
        capture onto, as the FEN printer does; docs/tablebase_prober.md, "API"),
        and C and python-chess agree wherever C answers (same document,
        "Evidence"). A castling right is the caller's to exclude: python-chess
        refuses one, the CBoard path would probe the board without it.

        ``wdl_decides``: whether a WDL is all that the caller needs; the DTZ is
        then not read, and None."""
        if _tb_ext.generation() != self._generation:
            raise _StaleCTables(self.path)
        try:
            wdl = _tb_ext.probe_wdl(board)
            decided = wdl is not None and wdl_decides is not None and wdl_decides(wdl)
            dtz = _tb_ext.probe_dtz(board) if wdl is not None and not decided else None
        except ValueError:
            return None
        if _tb_ext.generation() != self._generation:
            raise _StaleCTables(self.path)
        if wdl is None or (dtz is None and not decided):
            return None
        return wdl, dtz

    # -- python-chess's contract -------------------------------------------

    @staticmethod
    def _preconditions(board: chess.Board) -> None:
        # python-chess ``probe_ab``'s checks, in its order, before anything else.
        if board.uci_variant != "chess":
            raise LabelTableMiss(f"tablebase has been opened for chess, probed with: {board.uci_variant}")
        if board.castling_rights:
            # The RAW rights: python-chess refuses a stale corner right that
            # ``board.fen()`` would drop.
            raise LabelTableMiss(f"syzygy tables do not contain positions with castling rights: {board.fen()}")

    def probe_wdl(self, board: chess.Board) -> int:
        self._preconditions(board)
        value = self._c_wdl(board)
        if value is not None:
            return value
        return self._port_probe_wdl(board)

    def probe_dtz(self, board: chess.Board) -> int:
        self._preconditions(board)
        value = self._c_dtz(board)
        if value is not None:
            return value
        return self._port_probe_dtz(board)

    # -- python-chess's search, for positions the C prober does not answer ----
    #
    # Line for line ``chess.syzygy.Tablebase`` (python-chess 1.11.2), variant
    # branches removed (standard chess only). Its table reads become: a node
    # the C prober answers returns that exact value (a valid alpha-beta answer
    # for every window: the parent only compares it with its bounds, and the
    # root window (-2, 2) holds every value); at a node it does not answer the
    # node's own table is absent on a complete, closed set, so the table read
    # raises as python-chess's does.

    def _table_wdl(self, board: chess.Board) -> int:
        """``probe_wdl_table`` at a node whose table the C set lacks."""
        if board.kings == board.occupied:
            return 0  # KvK
        if chess.popcount(board.occupied) > TBPIECES:
            raise LabelTableMiss(
                f"syzygy tables support up to {TBPIECES} pieces, not "
                f"{chess.popcount(board.occupied)}: {board.fen()}")
        raise LabelTableMiss(f"did not find wdl table: {board.fen()}")

    def _probe_ab(self, board: chess.Board, alpha: int, beta: int, *, top: bool = False) -> tuple[int, int]:
        self._preconditions(board)
        if chess.popcount(board.occupied) > TBPIECES + 1:
            raise LabelTableMiss(
                f"syzygy tables support up to {TBPIECES} pieces, not "
                f"{chess.popcount(board.occupied)}: {board.fen()}")
        if not top:
            # A node reached by a capture (no ep square) the C prober answers:
            # its exact value. ``top`` nodes were already asked.
            value = self._c_wdl(board)
            if value is not None:
                return value, 1
        for move in board.generate_legal_moves(to_mask=board.occupied_co[not board.turn]):
            board.push(move)
            try:
                v_plus, _ = self._probe_ab(board, -beta, -alpha)
                v = -v_plus
            finally:
                board.pop()
            if v > alpha:
                if v >= beta:
                    return v, 2
                alpha = v
        v = self._table_wdl(board)
        if alpha >= v:
            return alpha, 1 + int(alpha > 0)
        return v, 1

    def _ep_children_value(self, board: chess.Board) -> int:
        """python-chess's en-passant scan: best ``-probe_ab`` over legal ep captures, -3 if none."""
        v1 = -3
        for move in board.generate_legal_ep():
            board.push(move)
            try:
                v0_plus, _ = self._probe_ab(board, -2, 2)
                v0 = -v0_plus
            finally:
                board.pop()
            if v0 > v1:
                v1 = v0
        return v1

    def _port_probe_wdl(self, board: chess.Board) -> int:
        v, _ = self._probe_ab(board, -2, 2, top=True)
        if not board.ep_square:
            return v
        v1 = self._ep_children_value(board)
        # python-chess: ``if v1 > -3:`` then ``if v1 >= v`` / ``elif v == 0`` and
        # every legal move is an en-passant capture.
        only_ep = v == 0 and all(board.is_en_passant(m) for m in board.generate_legal_moves())
        if v1 > -3 and (v1 >= v or only_ep):
            v = v1
        return v

    def _port_probe_dtz_no_ep(self, board: chess.Board) -> int:
        if self._c_wdl(board) is not None:
            # On a complete set every WDL table has its DTZ table, so a C WDL
            # with no C DTZ cannot happen; python-chess would read the DTZ
            # table here, which this port cannot.
            raise _CNotExact(f"the C prober answered WDL but not DTZ for {board.fen()}")
        wdl, success = self._probe_ab(board, -2, 2, top=True)
        if wdl == 0:
            return 0
        if success == 2 or not board.occupied_co[board.turn] & ~board.pawns:
            return _dtz_before_zeroing(wdl)
        if wdl > 0:
            # (python-chess's ``success == 3`` exists only for variants.)
            for move in board.generate_legal_moves(board.pawns, ~board.occupied):
                if board.is_capture(move):
                    continue  # en passant
                board.push(move)
                try:
                    v = -self.probe_wdl(board)
                finally:
                    board.pop()
                if v == wdl:
                    return 1 if v == 2 else 101
        # ``probe_dtz_table``: this node's table is absent.
        raise LabelTableMiss(f"did not find dtz table: {board.fen()}")

    def _port_probe_dtz(self, board: chess.Board) -> int:
        v = self._port_probe_dtz_no_ep(board)
        if not board.ep_square:
            return v
        v1 = self._ep_children_value(board)
        if v1 > -3:
            v1 = _WDL_TO_DTZ[v1 + 2]
            if v < -100:
                if v1 >= 0:
                    v = v1
            elif v < 0:
                if v1 >= 0 or v1 < -100:
                    v = v1
            elif v > 100:
                if v1 > 0:
                    v = v1
            elif v > 0:
                if v1 == 1:
                    v = v1
            elif v1 >= 0:
                v = v1
            else:
                if all(board.is_en_passant(move) for move in board.generate_legal_moves()):
                    v = v1
        return v


class LabelTablebase:
    """The handle :func:`get_label_tablebase` returns: the C prober while it
    can answer for ``path``, python-chess's reader otherwise.

    ``backend`` is ``"fathom"`` or ``"python-chess"``. A switch to
    python-chess (the C set was re-initialised by something else) is
    permanent for this handle and logged once; the probe that saw it is
    answered by python-chess."""

    def __init__(
        self, path: str, fathom: FathomLabelTablebase | None, reason: str | None,
        python_opener: PythonOpener,
    ) -> None:
        self.path = path
        self._fathom = fathom
        self._python_opener = python_opener
        self._python: chess.syzygy.Tablebase | None = None
        self._lock = threading.Lock()
        self.fallback_reason = reason

    @property
    def backend(self) -> str:
        return "fathom" if self._fathom is not None else "python-chess"

    def _python_handle(self) -> chess.syzygy.Tablebase:
        if self._python is None:
            tb = self._python_opener(self.path)
            if tb is None:  # the directories vanished since the check
                raise LabelTableMiss(f"python-chess opened no table from {self.path!r}")
            self._python = tb
        return self._python

    def _demote(self, why: str) -> None:
        with self._lock:
            if self._fathom is None:
                return
            self._fathom = None
            self.fallback_reason = why
        _log.warning("tablebase labels for %r now probe through python-chess: %s", self.path, why)

    def probe_wdl(self, board: chess.Board) -> int:
        fathom = self._fathom
        if fathom is not None:
            try:
                return fathom.probe_wdl(board)
            except _CRefusesPosition:
                pass
            except _CNotExact as exc:
                self._demote(str(exc))
        return int(self._python_handle().probe_wdl(board))

    def probe_dtz(self, board: chess.Board) -> int:
        fathom = self._fathom
        if fathom is not None:
            try:
                return fathom.probe_dtz(board)
            except _CRefusesPosition:
                pass
            except _CNotExact as exc:
                self._demote(str(exc))
        return int(self._python_handle().probe_dtz(board))

    def probe_wdl_dtz_cboard(
        self, board: CBoard, *, wdl_decides: Callable[[int], bool] | None = None,
    ) -> tuple[int, int | None] | None:
        """:meth:`FathomLabelTablebase.probe_wdl_dtz_cboard` while this handle
        is on the C prober; None otherwise (python-chess answers then). A C set
        re-initialised under the handle demotes it, as the other probes do."""
        fathom = self._fathom
        if fathom is None:
            return None
        try:
            return fathom.probe_wdl_dtz_cboard(board, wdl_decides=wdl_decides)
        except _CNotExact as exc:
            self._demote(str(exc))
            return None


# ---- the per-process registry ------------------------------------------------

_lock = threading.Lock()
_handles: dict[str, LabelTablebase] = {}
#: (generation, normalised path) of the C set THIS module loaded, in ``_pid``.
_owned: tuple[int, str] | None = None
_pid = os.getpid()


def _normalise(path: str) -> str:
    return os.pathsep.join(p.strip() for p in path.split(os.pathsep) if p.strip())


def _after_fork_locked() -> bool:
    """Forget the parent's handles in a forked child. True when the C set the
    child inherited is the one this module loaded (it is re-initialised here,
    as docs/tablebase_prober.md asks of a forked child). Caller holds ``_lock``."""
    global _pid, _owned
    if os.getpid() == _pid:
        return False
    inherited = _owned is not None and _tb_ext.generation() == _owned[0]
    _pid = os.getpid()
    _handles.clear()
    _owned = None
    return inherited


_PIECES = "QRBNP"


def _side_key(side: str) -> str:
    return "".join(sorted(side.lstrip("K"), key=_PIECES.index))


def _missing_materials(stems: set[str], up_to: int) -> list[str]:
    """Materials with 3..``up_to`` men that no table of ``stems`` covers, as
    ``KXvKY`` names (a stem counts for either side order)."""
    have = {tuple(sorted((_side_key(w), _side_key(b)))) for w, b in
            (stem.split("v", 1) for stem in stems if "v" in stem)}
    wanted: set[tuple[str, ...]] = set()
    for men in range(3, up_to + 1):
        for n in range(men - 1):
            for w in itertools.combinations_with_replacement(_PIECES, n):
                for b in itertools.combinations_with_replacement(_PIECES, men - 2 - n):
                    wanted.add(tuple(sorted(("".join(w), "".join(b)))))
    def name(pair: tuple[str, ...]) -> str:
        strong, weak = sorted(pair, key=lambda side: (-len(side), [_PIECES.index(c) for c in side]))
        return f"K{strong}vK{weak}"

    return sorted(name(pair) for pair in wanted - have)


def _why_not_fathom(path: str) -> str | None:
    """None when ``path`` is a set the port is exact on, else why not.

    Complete and closed (``utils.syzygy.require_complete_table_set``): every
    table has both files and every table a capture or promotion reaches is
    present. Also FULL up to its largest table: every material with that many
    men or fewer has a table. Without that, Fathom answers some positions
    python-chess refuses (a root en-passant capture into a present table from a
    material whose own table is absent: Fathom's root search counts it,
    python-chess's ``probe_ab`` skips it and then misses the table). The
    C-load half (Fathom registered every table, each header parses) is checked
    after ``init`` in :func:`_load_locked`."""
    from chess_anti_engine.utils.syzygy import (
        SEPARATOR,
        _loadable_stems,
        _table_stems,
        require_complete_table_set,
    )

    try:
        require_complete_table_set(path, what="syzygy_path")
    except ValueError as exc:
        return f"not a complete, closed table set ({exc})"
    # Fathom opens a table's first copy along the path, python-chess its last.
    seen: dict[tuple[str, str], str] = {}
    for part in (p.strip() for p in path.split(SEPARATOR) if p.strip()):
        for ext, stems in zip(("rtbw", "rtbz"), _loadable_stems(part)):
            for stem in stems:
                if (stem, ext) in seen:
                    return f"{stem}.{ext} is in both {seen[stem, ext]!r} and {part!r}"
                seen[stem, ext] = part
    wdl, _dtz = _table_stems(path)
    largest = max((len(stem) - 1 for stem in wdl), default=0)  # stem minus the 'v'
    missing = _missing_materials(wdl, largest)
    if missing:
        shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        return f"not every material up to {largest} men has a table ({len(missing)} missing: {shown})"
    return None


def _load_locked(path: str, *, replace_inherited: bool) -> tuple[FathomLabelTablebase | None, str | None]:
    """Load ``path`` into the C prober for labels, or say why not. Caller holds ``_lock``."""
    global _owned
    if _owned is not None:
        if _tb_ext.generation() != _owned[0]:
            return None, "the C table set was re-initialised by another loader"
        if _owned[1] != path:
            return None, f"the C table set already holds the label path {_owned[1]!r} (one per process)"
        return FathomLabelTablebase(path, _owned[0]), None
    if _tb_ext.path() is not None and not replace_inherited:
        # Loaded by something else (a UCI engine in this process): never replaced.
        return None, f"the C table set is held by another loader ({_tb_ext.path()!r})"
    reason = _why_not_fathom(path)
    if reason is not None:
        return None, reason
    from chess_anti_engine.utils.syzygy import _table_stems

    try:
        _tb_ext.init(path)
    except ValueError as exc:
        return None, f"the C prober refused the path ({exc})"
    wdl, dtz = _table_stems(path)
    n_wdl, n_dtz, _ = _tb_ext.table_counts()
    problem: str | None = None
    if (n_wdl, n_dtz) != (len(wdl), len(dtz)):
        problem = (f"the C prober registered {n_wdl} WDL / {n_dtz} DTZ tables where "
                   f"python-chess opens {len(wdl)} / {len(dtz)}")
    else:
        # Fathom initialises a table on its first probe and can crash on a
        # corrupt header; parse every header now (uci/tb_root.validate_loaded).
        for i in range(len(_tb_ext.table_names())):
            failed = _tb_ext.validate_table(i)
            if failed is not None:
                problem = f"table {failed} does not parse"
                break
    if problem is not None:
        _tb_ext.free()
        return None, problem
    _owned = (_tb_ext.generation(), path)
    return FathomLabelTablebase(path, _owned[0]), None


def get_label_tablebase(path: str | None, python_opener: PythonOpener) -> LabelTablebase | None:
    """The label handle for ``path``, cached per path, or None exactly where
    ``python_opener`` (``tablebase.get_tablebase``) returns None: an empty
    path, or no directory of it could be added. Callers go through
    ``tablebase.get_label_tablebase``, which passes the opener; taking it as an
    argument keeps this module from importing ``tablebase``."""
    if not path:
        return None
    wanted = _normalise(path)
    if not wanted:
        return None
    with _lock:
        replace_inherited = _after_fork_locked()
        handle = _handles.get(path)
        if handle is not None:
            return handle
        fathom, reason = _load_locked(wanted, replace_inherited=replace_inherited)
        if fathom is None:
            if python_opener(path) is None:
                return None
            _log.warning("tablebase labels for %r probe through python-chess: %s", path, reason)
        handle = LabelTablebase(path, fathom, reason, python_opener)
        _handles[path] = handle
        return handle


def get_c_label_tablebase(path: str, python_opener: PythonOpener) -> tuple[LabelTablebase | None, str | None]:
    """``(handle, None)`` when ``path``'s label handle probes through the C
    prober, else ``(None, why not)``; never opens python-chess's reader.

    For a caller with its own python-chess handle (the strict selfplay
    search probe) that wants the C prober only where it is exact. A refusal
    is not cached, so the next call checks again; a handle that loads is the
    same one :func:`get_label_tablebase` hands out for ``path``
    (``python_opener`` is kept for its demotion, never called here)."""
    if not path or not _normalise(path):
        return None, "no path"
    with _lock:
        replace_inherited = _after_fork_locked()
        handle = _handles.get(path)
        if handle is None:
            fathom, reason = _load_locked(_normalise(path), replace_inherited=replace_inherited)
            if fathom is None:
                return None, reason
            handle = LabelTablebase(path, fathom, None, python_opener)
            _handles[path] = handle
    if handle.backend != "fathom":
        return None, handle.fallback_reason
    return handle, None


def reset_for_tests() -> None:
    """Forget every handle and free the C set this module loaded (tests only)."""
    global _owned
    with _lock:
        _after_fork_locked()
        _handles.clear()
        if _owned is not None and _tb_ext.generation() == _owned[0]:
            _tb_ext.free()
        _owned = None
