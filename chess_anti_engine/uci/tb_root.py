"""UCI root Syzygy shortcut on the vendored C prober (Fathom, ``tb._tb_ext``).

The engine's root DTZ shortcut used to probe every child through python-chess
(``tablebase.try_tb_root_move``). It now asks Fathom's ``probe_root`` for the
per-move DTZ of every legal root move in one C call, then applies the repo's
own move-choice rules on top, unchanged:

* the claim rules of ``tablebase._dtz_of_played_move``: a mating move is
  distance 1, and a move into stalemate, insufficient material, threefold
  repetition (read from the position's history) or -- with
  ``Syzygy50MoveRule`` on -- a run-out 50-move counter is distance 0. Fathom
  knows none of these claims (docs/tablebase_prober.md, "the one root
  difference"), so they are decided here, from the engine's `Position`;
* the ranking of ``tablebase._select_dtz_move``: ``_rule50_dtz_key`` (or
  ``_plain_dtz_key`` with the rule off) over python-chess's legal-move order
  (`legal_in_generation_order`), first best move wins, so ties break exactly
  as before;
* the reported WDL of ``tablebase.try_tb_root_move``.

Two documented differences from ``try_tb_root_move`` (both make the engine
SEARCH a root python-chess answered; neither changes an answered move):

* a root with more men than the loaded tables (e.g. a 7-man root with only
  6-man tables, ``8/8/8/2br4/3P2k1/4B3/2p5/4K3 w - - 95 40``) is not
  answered: python-chess sometimes resolved one through a capture into the
  tables, the C prober never answers above ``largest()``;
* a root whose material has a WDL table but no DTZ table (e.g. a 6-man root
  with only the first directory of the production pair,
  ``7n/8/4k3/8/6P1/5p1K/1p6/8 w - - 5 40``) is not answered, while
  python-chess could still rank it when every child resolved through zeroing
  moves. The engine warns at load when WDL tables lack DTZ.

One deliberate difference that changes an answered move (#1748): when the
DTZ-best move is a win the opponent can turn into a threefold with one reply
(read from the position's history), another win of the same class is played,
and when there is none the DTZ-best move is played with a DRAW result
(:meth:`RootTablebase.pick`). A root with no such history -- every FEN-only
root among them -- gets the ``try_tb_root_move`` move and result.

Every reader takes the engine's `Position` (#1831 slice 8): its C move
generator and its claim rules decide the moves and the claims, and Fathom is
handed its FEN. python-chess is not used at all: a refused file is explained
in ``_why_dropped`` by ``utils.syzygy_names`` (python-chess's table-NAME
rules, transcribed from python-chess (GPL-3.0); nothing is opened or probed). The search's leaf and root-eval
WDL overrides use the same table set through ``uci/tb_leaf.py``.

Fathom's table set is one per process (``_tb_ext`` is a singleton). This module
owns it for the engine: :func:`load` (re)initialises it, :func:`unload` frees
it. Engines sharing one ``SyzygyPath`` share one generation, so each engine
loads and releases as an OWNER (``owner=``): the set is freed only when its
last owner releases it, never under another engine still using it. Every :class:`RootTablebase` handle remembers the generation it was
built for, so a handle that outlived a re-init refuses to probe instead of
answering from somebody else's tables. ``_tb_ext.probe_root`` serialises
concurrent calls itself (a C mutex); the engine probes only from its single
search thread and changes options only between searches.
"""
from __future__ import annotations

import contextlib
import logging
import os
import threading
import weakref
from collections.abc import Callable, Collection, Generator
from dataclasses import dataclass

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.position import Position
from chess_anti_engine.tablebase import (
    _plain_dtz_key,
    _rule50_dtz_key,
    _wdl_adjusted_for_rule50,
    rule50_leaf_status,
)
from chess_anti_engine.tb import _tb_ext
from chess_anti_engine.utils import syzygy_names

_log = logging.getLogger(__name__)

#: What the engine's load line calls this prober (asserted by the tests).
PROBER_NAME = "C Fathom"


class RootTablebaseError(RuntimeError):
    """The C prober cannot serve the configured SyzygyPath."""


@dataclass(frozen=True)
class LoadedTables:
    """One successful ``_tb_ext.init``: what was asked for and what loaded."""

    configured: str
    resolved: str
    largest: int
    n_wdl: int
    n_dtz: int
    largest_dtz: int
    generation: int
    #: ``_tb_ext.generation()`` right after this set was initialised: the C
    #: module's own identity of the table set, which the leaf probe hands to
    #: ``probe_wdl_batch`` so a re-init can never answer it (``uci/tb_leaf.py``).
    c_generation: int = 0
    #: Largest man count among the registered WDL tables (``table_names()``),
    #: i.e. what python-chess's ``SyzygyProbe`` derived from its ``wdl`` keys.
    #: ``largest`` is Fathom's ``TB_LARGEST``, which also counts DTM tables.
    largest_wdl: int = 0

    def describe(self) -> str:
        return (f"{PROBER_NAME} ({_tb_ext.FATHOM_COMMIT[:8]}): {self.n_wdl} WDL + "
                f"{self.n_dtz} DTZ tables, WDL up to {self.largest}-man, "
                f"DTZ up to {self.largest_dtz}-man")


_state_lock = threading.Lock()
_loaded: LoadedTables | None = None
_generation = 0
# Every engine holding the loaded generation (see ``load``), by WEAK reference:
# an engine garbage-collected without ``close()`` stops counting (pruned at the
# next release), so it can never pin the tables for the rest of the process,
# and a recycled ``id()`` cannot impersonate it (the dead reference is replaced).
_owners: dict[int, weakref.ref[object]] = {}


def _add_owner(owner: object) -> None:
    _owners[id(owner)] = weakref.ref(owner)


def _live_owners() -> list[object]:
    """Prune collected owners; the live ones (caller holds ``_state_lock``)."""
    live: list[object] = []
    for key, ref in list(_owners.items()):
        obj = ref()
        if obj is None:
            del _owners[key]
        else:
            live.append(obj)
    return live


def normalise_path(path: str) -> str:
    """The component list ``tablebase.get_tablebase`` reads, joined for Fathom.

    Components are split on ``os.pathsep`` and stripped, and empty ones are
    dropped, exactly as the python-chess opener the leaf probes use does, so
    both probers are given the same directories.
    """
    return os.pathsep.join(p.strip() for p in path.split(os.pathsep) if p.strip())


def loaded() -> LoadedTables | None:
    with _state_lock:
        return _loaded


def _is_current_locked(wanted: str) -> bool:
    """``wanted`` (normalised) is the C table set loaded now: `load` keeps
    it without re-initialising. Caller holds ``_state_lock``."""
    return (_loaded is not None and _loaded.configured == wanted
            and _tb_ext.path() == _loaded.resolved
            and _tb_ext.generation() == _loaded.c_generation)


def changes_tables(path: str) -> bool:
    """Whether loading ``path`` (``""``: clearing) takes the C table set's
    write lock -- a (re)initialisation or a free -- rather than keeping the
    set already loaded. `setoption SyzygyPath` waits for an in-flight root
    probe only then (#1781): the write lock waits for that probe, the kept
    set does not."""
    wanted = normalise_path(path)
    with _state_lock:
        if not wanted:
            return _loaded is not None
        return not _is_current_locked(wanted)


def _table_files(path: str) -> dict[str, list[str]]:
    """Every ``.rtbw`` / ``.rtbz`` file name in ``path``'s directories -> its full paths."""
    files: dict[str, list[str]] = {}
    for part in path.split(os.pathsep):
        try:
            names = sorted(os.listdir(part))
        except OSError:
            continue
        for name in names:
            if name.endswith((".rtbw", ".rtbz")):
                files.setdefault(name, []).append(os.path.join(part, name))
    return files


#: Incomplete-size files named before "and N more" (a truncated download can
#: drop hundreds; the fix for all of them is the same re-download).
_INCOMPLETE_SHOWN = 20


def _why_dropped(full: str) -> tuple[str, str]:
    """(category, reason) for a table file the C prober did not register.

    The name is judged by `utils.syzygy_names` (python-chess's rules,
    transcribed from python-chess, GPL-3.0), so a stray, mirrored or lower-case name is named as such --
    and its report is the same -- whether or not python-chess is installed
    (#1889 delta review: without it an orphan stray ``.rtbz`` left the
    tables on)."""
    name = os.path.basename(full)
    stem = name.rsplit(".", 1)[0]
    if os.path.islink(full) and not os.path.exists(full):
        return "stray", f"{full} (broken symlink -> {os.readlink(full)})"
    if not syzygy_names.is_tablename(stem):
        try:
            canonical = syzygy_names.normalize_tablename(stem)
        except ValueError:
            canonical = None
        if canonical and canonical != stem and syzygy_names.is_tablename(canonical):
            return "stray", f"{full} (mirrored name; the table is {canonical}{name[len(stem):]})"
        return "stray", f"{full} (not a Syzygy table name)"
    try:
        size = os.path.getsize(full)
    except OSError as exc:
        return "unreadable", f"{full} ({exc.strerror or exc})"
    if size % 64 != 16:
        return "incomplete", f"{full} ({size} bytes, not 16 mod 64: incomplete)"
    return "unreadable", f"{full} (not opened by the prober: unreadable?)"


def _refusal(what: str, names: list[str]) -> str:
    shown = ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")
    return f"{len(names)} table file(s) {what}: {shown}"


def validate_loaded(
    path: str, progress: Callable[[str], None] | None = None,
) -> list[str]:
    """Initialise EVERY loaded table now and list what is wrong with the set.

    Fathom initialises a table on the first probe of its material, so a
    corrupt file used to fail (or crash) in the middle of a game. Here each
    WDL and DTZ file is parsed up front (``_tb_ext.validate_table``, with the
    bounds checks of the local Fathom patch). ``progress`` is called with each
    table's name before it is initialised, so a caller running this in a
    child process knows which table a crash happened on.

    Also lists table files present in the directories that Fathom did not
    register (it drops a file whose size is not 16 mod 64 with only an
    ``info string Incomplete tablebase file`` on stdout).
    """
    problems: list[str] = []
    names = _tb_ext.table_names()
    corrupt: list[str] = []
    for i, (name, _has_dtz) in enumerate(names):
        if progress is not None:
            progress(name)
        failed = _tb_ext.validate_table(i)
        if failed is not None:
            corrupt.append(failed)
    if corrupt:
        problems.append(_refusal("are corrupt (their headers do not parse)", corrupt))
    files = _table_files(path)
    loaded_wdl = {name for name, _ in names}
    loaded_dtz = {name for name, has_dtz in names if has_dtz}
    dropped: list[str] = []
    for fname, paths in sorted(files.items()):
        stem, ext = fname.rsplit(".", 1)
        if (ext == "rtbw" and stem not in loaded_wdl) or (
                ext == "rtbz" and stem in loaded_wdl and stem not in loaded_dtz):
            dropped += paths
        elif ext == "rtbz" and stem not in loaded_wdl:
            # A DTZ file with no WDL partner: Fathom never opens it, so the
            # loaded set is the same as without it, and a VALID name is left
            # alone (a table whose WDL is absent is simply not in the set). A
            # stray name or a broken link is still the operator's to fix.
            dropped += [p for p in paths if _why_dropped(p)[0] == "stray"]
    by_kind: dict[str, list[str]] = {}
    for full in dropped:
        kind, reason = _why_dropped(full)
        by_kind.setdefault(kind, []).append(reason)
    # Every stray file is named: the operator must act on each one.
    if by_kind.get("stray"):
        stray = by_kind["stray"]
        problems.append(
            f"{len(stray)} file(s) in the table directories are not loadable Syzygy tables; "
            f"remove or rename each one (all tablebases stay OFF until then): "
            + ", ".join(stray))
    if by_kind.get("incomplete"):
        bad = by_kind["incomplete"]
        shown = ", ".join(bad[:_INCOMPLETE_SHOWN]) + (
            f" and {len(bad) - _INCOMPLETE_SHOWN} more" if len(bad) > _INCOMPLETE_SHOWN else "")
        problems.append(f"{len(bad)} table file(s) were not loaded by the C prober (incomplete "
                        f"download; re-download or remove each): {shown}")
    if by_kind.get("unreadable"):
        bad = by_kind["unreadable"]
        problems.append(f"{len(bad)} table file(s) were not loaded by the C prober; fix the "
                        f"permissions, or remove or rename each: " + ", ".join(bad))
    return problems


def load(path: str, *, owner: object | None = None) -> LoadedTables:
    """(Re)initialise the process's C table set from ``path`` and validate it.

    Raises :class:`RootTablebaseError` when a component is not a readable
    directory, nothing loads, a table file is corrupt or a table file in the
    directories was not loaded (:func:`validate_loaded`); the C table set is
    then empty (never a partial or stale set the caller did not ask for).
    Re-loading the path that is already loaded keeps the open tables.

    ``owner`` (an engine) is recorded as holding the returned generation; it
    must hand the same object to :func:`unload`. Loading a DIFFERENT path
    re-initialises the one C table set: every earlier owner's handles go stale
    (they refuse to probe) and their releases become no-ops.
    """
    global _loaded, _generation, _owners
    wanted = normalise_path(path)
    if not wanted:
        raise RootTablebaseError(f"SyzygyPath {path!r} names no directory")
    with _state_lock:
        if _loaded is not None and _is_current_locked(wanted):
            if owner is not None:
                _add_owner(owner)
            return _loaded
        _generation += 1
        _loaded = None
        _owners = {}
        try:
            largest = int(_tb_ext.init(wanted))
        except (ValueError, RuntimeError) as exc:
            _tb_ext.free()
            raise RootTablebaseError(str(exc)) from exc
        resolved = _tb_ext.path()
        if resolved is None or largest <= 0:  # init raises first; belt and braces
            _tb_ext.free()
            raise RootTablebaseError(f"no Syzygy tables found under {wanted}")
        problems = validate_loaded(wanted)
        if problems:
            _tb_ext.free()
            raise RootTablebaseError("; ".join(problems))
        n_wdl, n_dtz, largest_dtz = _tb_ext.table_counts()
        largest_wdl = max((len(name) - 1 for name, _ in _tb_ext.table_names()), default=0)
        _loaded = LoadedTables(
            configured=wanted, resolved=resolved, largest=largest,
            n_wdl=int(n_wdl), n_dtz=int(n_dtz), largest_dtz=int(largest_dtz),
            generation=_generation, c_generation=int(_tb_ext.generation()),
            largest_wdl=int(largest_wdl),
        )
        if owner is not None:
            _add_owner(owner)
        return _loaded


def unload(generation: int | None = None, *, owner: object | None = None) -> bool:
    """Free the C table set (``SyzygyPath`` cleared, or the engine closing).

    With ``generation``, only when that is still the loaded table set: an
    engine releasing ITS tables must not free a set another engine in the same
    process loaded after it. With ``owner`` too, that owner is released and the
    set is freed only if no other owner still holds it (two engines on one
    ``SyzygyPath``: the first to close must not take the second's tables).
    Without ``generation`` the set is freed unconditionally. Returns whether
    anything was freed.
    """
    global _loaded, _generation, _owners
    with _state_lock:
        if generation is not None and (_loaded is None or _loaded.generation != generation):
            return False
        if generation is not None and owner is not None:
            ref = _owners.get(id(owner))
            if ref is not None and ref() is owner:
                del _owners[id(owner)]
            if _live_owners():
                return False
        _owners = {}
        _generation += 1
        _loaded = None
        _tb_ext.free()
        return True


def _current_generation() -> int:
    with _state_lock:
        return _generation


def men(root: Position | CBoard) -> int:
    """Pieces on the board, kings and pawns included, of a `Position` or a
    native board: the engine's one count (the search's table gates, the
    time manager's piece count)."""
    cb = root.cboard() if isinstance(root, Position) else root
    return int(cb.occ_white | cb.occ_black).bit_count()


def is_eligible(root: Position) -> bool:
    """``tablebase.is_tb_eligible`` on a `Position`: at most 7 men and no
    castling right that can still be exercised (python-chess's
    ``has_castling_rights`` reads the clean rights too). Syzygy's index has
    no castling, so a root with one is never probed."""
    return men(root) <= 7 and not root.clean_castling_rights()


def _is_over(root: Position) -> bool:
    """python-chess ``is_game_over(claim_draw=False)``: mate, insufficient
    material, stalemate, the 75-move rule or a fivefold repetition."""
    return (root.is_checkmate() or root.is_insufficient_material() or not root.legal_actions()
            or root.is_seventyfive_moves() or root.is_fivefold_repetition())


def _square(name: str) -> int:
    return (ord(name[0]) - ord("a")) + 8 * (ord(name[1]) - ord("1"))


#: The order python-chess yields a pawn's promotions in.
_PROMOTION_ORDER = {"": 0, "q": 0, "r": 1, "b": 2, "n": 3}


def legal_in_generation_order(root: Position) -> list[str]:
    """``root``'s legal moves in the order python-chess generates them: the
    tie order every table pick here has always used ("first best wins", and
    the give-up screen's order before the prior is known), kept so no
    answer moves (#1831 slice 8). `Position` lists moves by action id.

    python-chess's ``generate_legal_moves`` yields, squares high to low:
    out of check, every non-pawn move by from square then to square, then
    castling (king side first), then pawn captures by from then to square
    (promotions Q, R, B, N), single pushes by to square, double pushes, and
    en-passant captures by from square; in check, the king's moves first by
    to square, then the same groups for every other man. Only the order is
    read here: the moves are `Position`'s."""
    in_check = root.checkers() != 0

    def key(uci: str) -> tuple[int, ...]:
        start, end = _square(uci[:2]), _square(uci[2:4])
        promotion = _PROMOTION_ORDER[uci[4:]]
        piece = (root.piece_at(start) or "").lower()
        if piece == "p":
            if start % 8 != end % 8:
                return (5, -start) if root.piece_at(end) is None else (2, -start, -end, promotion)
            return (4, -end) if abs(end - start) == 16 else (3, -end, promotion)
        if piece == "k" and abs(end - start) == 2:
            return (1, -end)
        if in_check:
            return (0, -end) if piece == "k" else (1, -start, -end)
        return (0, -start, -end)

    return sorted(root.legal_moves(), key=key)


def history_since_zeroing(root: Position) -> tuple[str, ...]:
    """The moves since the last zeroing one (all of them for a root whose
    clock was already running): the only history a repetition here can
    involve, since no position before a capture or pawn move recurs."""
    moves = root.move_history()
    clock = root.halfmove_clock
    return tuple(moves[max(0, len(moves) - clock):]) if clock else ()


def tables_root(root: Position) -> Position:
    """A copy of ``root`` holding only `history_since_zeroing`, replayed
    from the position before it: what the search hands the tables and
    their give-up screen. Their answers read no older history, and their
    repetition checks then walk at most the moves since the last capture
    or pawn move, not the game."""
    tail = history_since_zeroing(root)
    if len(tail) == len(root.move_history()):
        return root.copy()
    start = root.copy()
    for _ in tail:
        start.pop()
    start = start.copy(history=False)
    for uci in tail:
        start.push(uci)
    return start


def _claim_dtz(child: Position, *, rule50: bool) -> int | None:
    """``tablebase._dtz_of_played_move``'s short-circuits, or None for "ask the table"."""
    if child.is_checkmate():
        return 1
    if (
        child.is_stalemate()
        or child.is_insufficient_material()
        or (rule50 and child.is_fifty_moves())
        or child.is_repetition(3)
    ):
        return 0
    return None


def hands_back_a_threefold(root: Position, move: str) -> bool:
    """True when playing ``move`` (UCI) from ``root`` completes a threefold,
    or lets the opponent complete one with a single reply (#1748). Only the
    KNOWN history counts (the position's own moves); a zeroing move can
    repeat nothing.

    The exact one-move condition under which a table win becomes a draw by
    repetition before our next move: a reached twofold alone is not one (it
    is re-checked before our next move). It looks one reply deep only.
    ``root`` is left as given."""
    child = root.copy()
    child.push(move)
    if child.halfmove_clock == 0:
        return False
    if child.is_repetition(3):
        return True
    for reply in child.legal_actions():
        child.push(reply)
        try:
            if child.is_repetition(3):
                return True
        finally:
            child.pop()
    return False


@dataclass
class RootProbeStats:
    """What one root-shortcut answer cost on one thread (#1789), from the C
    entry (``_tb_ext.last_root_probe_stats``), summed over its root probes.

    ``wdl_lookups`` / ``dtz_lookups``: Fathom's table look-ups by kind during
    the probes -- every ``probe_wdl_table`` / ``probe_dtz_table``, the ones
    ``probe_dtz`` makes recursively included.
    ``major_faults``: the probing thread's major page faults meanwhile -- table
    pages read from disk, the cold cost (0 off Linux). ``root_dtz_calls``: the
    scalar root DTZ probes ``_wdl_adjusted_for_rule50`` made (no root lock;
    their look-ups are not in the counts)."""

    root_probes: int = 0
    wdl_lookups: int = 0
    dtz_lookups: int = 0
    major_faults: int = 0
    root_dtz_calls: int = 0
    lock_wait_ns: int = 0
    probe_ns: int = 0
    refused: bool = False


_STATS = threading.local()


@contextlib.contextmanager
def collecting_root_probe_stats() -> Generator[RootProbeStats]:
    """Collect :class:`RootProbeStats` for this thread's root probes inside
    the block (nested blocks restore the outer collector on exit)."""
    stats = RootProbeStats()
    outer = getattr(_STATS, "current", None)
    _STATS.current = stats
    try:
        yield stats
    finally:
        _STATS.current = outer


def _collector() -> RootProbeStats | None:
    return getattr(_STATS, "current", None)


class RootTablebase:
    """The root DTZ shortcut for one engine configuration.

    ``rule50`` is UCI ``Syzygy50MoveRule``; the engine builds a new handle
    whenever that or ``SyzygyPath`` changes.
    """

    def __init__(self, tables: LoadedTables, *, rule50: bool) -> None:
        self.tables = tables
        self.rule50 = bool(rule50)
        self.root_probes = 0  # C probe_root calls made through this handle

    @property
    def prober(self) -> str:
        return PROBER_NAME

    def _require_current(self) -> None:
        if (self.tables.generation != _current_generation()
                or _tb_ext.generation() != self.tables.c_generation
                or _tb_ext.path() != self.tables.resolved):
            raise RootTablebaseError(
                "the C Syzygy table set was re-initialised after this root handle was built"
            )

    def _root_dtz(self, root: Position) -> int | None:
        """The root position's own stored DTZ from C, or None (no DTZ table
        covers it, or Fathom refuses the position). Read only for a losing
        root exactly on the 50-move edge
        (``tablebase._wdl_adjusted_for_rule50``)."""
        self._require_current()
        stats = _collector()
        if stats is not None:
            stats.root_dtz_calls += 1
        try:
            return _tb_ext.probe_dtz_fen(root.fen())
        except ValueError:
            return None

    def _dtz_by_move(self, root: Position) -> dict[str, int] | None:
        self._require_current()
        self.root_probes += 1
        stats = _collector()
        if stats is not None:
            stats.root_probes += 1  # counted before the call: a raise still reports a line
        try:
            rows = _tb_ext.probe_root_fen(root.fen(), has_repeated=False, use_rule50=True)
        except ValueError as exc:
            # docs/tablebase_prober.md, wiring rule 1: an input the C prober
            # refuses (an illegal position or an impossible en-passant square a
            # GUI can still send) is "no TB" -- the search answers it.
            _log.debug("C root probe refused %s: %s", root.fen(), exc)
            if stats is not None:
                stats.refused = True
            return None
        finally:
            # Also after a refusal (Codex P2 on #1792): one inside the C core
            # waited for the root lock like any probe. The entry zeroes the
            # numbers first, so one refused before the core reads 0, never a
            # previous call's.
            if stats is not None:
                lock_wait_ns, probe_ns, wdl, dtz, faults = _tb_ext.last_root_probe_stats()
                stats.lock_wait_ns += lock_wait_ns
                stats.probe_ns += probe_ns
                stats.wdl_lookups += wdl
                stats.dtz_lookups += dtz
                stats.major_faults += faults
        if rows is None:
            return None
        return {uci: int(dtz) for uci, dtz, _rank, _score in rows}

    def rule50_status(self, root: Position) -> int | None:
        """``root``'s class from its side to move: +1 win, -1 loss, 2 draw,
        None unknown (not covered, refused, or exactly on the 50-move edge).
        One WDL look-up plus, for a decisive one at a positive clock, one DTZ
        (`tablebase.rule50_leaf_status`, the leaf's boundary); WDL only when
        `Syzygy50MoveRule` is off. Not the root mutex: the C probes take only
        the shared table lock, so this runs beside a root probe in flight (the
        give-up screen, `tb_screen`, #1795). Raises `RootTablebaseError` if
        the table set changed."""
        self._require_current()
        if not is_eligible(root) or men(root) > self.tables.largest:
            return None
        fen = root.fen()
        try:
            wdl = _tb_ext.probe_wdl_fen(fen)
        except ValueError:
            return None
        if wdl is None:
            return None
        wdl = int(wdl)
        if not self.rule50:
            status: int | None = 2 if wdl == 0 else (1 if wdl > 0 else -1)
        else:

            def dtz() -> int | None:
                try:
                    value = _tb_ext.probe_dtz_fen(fen)
                except ValueError:
                    return None
                return None if value is None else int(value)

            status = rule50_leaf_status(wdl, root.halfmove_clock, dtz)
        self._require_current()
        return status

    def could_answer(self, root: Position) -> bool:
        """`move_dtz`'s position checks, without probing: the root is one the
        C entry would be asked about (no castling rights, not over, within
        the loaded tables' men). The search's bounded shortcut starts a
        helper only for such a root (#1789)."""
        return (is_eligible(root) and not _is_over(root)
                and men(root) <= self.tables.largest)

    def move_dtz(self, root: Position) -> list[tuple[str, int]] | None:
        """Every legal move (UCI) with its DTZ from the mover's view, in
        python-chess legal-move order (`legal_in_generation_order`):
        ``tablebase._dtz_of_played_move`` per child, with the table distance
        from C. None when the root is not answerable (the same cases
        ``tablebase._select_dtz_move`` returns None for). ``root`` is left as
        given (its children are played on a copy)."""
        if not is_eligible(root):
            return None
        if _is_over(root):
            return None
        if men(root) > self.tables.largest:
            return None
        dtz_by_move = self._dtz_by_move(root)
        if dtz_by_move is None:
            return None
        legal = legal_in_generation_order(root)
        if len(legal) != len(dtz_by_move):
            _log.warning(
                "C root probe returned %d moves for %d legal moves at %s; no TB answer",
                len(dtz_by_move), len(legal), root.fen(),
            )
            return None
        child = root.copy()
        out: list[tuple[str, int]] = []
        for move in legal:
            table_dtz = dtz_by_move.get(move)
            if table_dtz is None:
                _log.warning("C root probe lacks legal move %s at %s; no TB answer",
                             move, root.fen())
                return None
            child.push(move)
            try:
                claimed = _claim_dtz(child, rule50=self.rule50)
            finally:
                child.pop()
            out.append((move, table_dtz if claimed is None else claimed))
        return out

    def pick(
        self, root: Position, *, allowed: Collection[str] | None = None,
    ) -> tuple[str, int, bool] | None:
        """``tablebase._select_dtz_move`` on C per-move DTZ: (best move, its
        DTZ, whether it hands back a threefold).

        ``allowed`` (UCI ``searchmoves``): the best of those moves only, or
        None when none of them is legal here (#1740).

        A win the opponent can turn into a draw by repetition is not played
        when another is available (#1748): when the DTZ-best move is a win and
        `hands_back_a_threefold` (the opponent completes a threefold with one
        reply -- the table cannot see the game's history), the DTZ-best move
        of the same win class that does not is played instead. When every
        such move does, the DTZ-best move is played anyway, flagged (the
        third field): every move then lets a perfect opponent draw (history
        only adds draws to the table's classes), the win stays if the
        opponent misses the claim, and the answer comes at once -- a search
        could find nothing better and can reach the watchdog under a short
        clock. The same rule applies over ``allowed`` (#1748: the restricted
        path used to decline to a search on any reachable twofold). A root
        whose DTZ-best move hands back nothing -- every root without history
        among them -- gets exactly the move it got before."""
        moves = self.move_dtz(root)
        if moves is None:
            return None
        if allowed is not None:
            moves = [(move, dtz) for move, dtz in moves if move in allowed]
        halfmove = root.halfmove_clock
        ranked: list[tuple[tuple[int, int], int, str, int]] = []
        for order, (move, dtz) in enumerate(moves):
            key = _rule50_dtz_key(dtz, halfmove) if self.rule50 else _plain_dtz_key(dtz)
            ranked.append((key, order, move, dtz))
        if not ranked:
            return None
        # Best key first; equal keys keep legal-move order (first best wins).
        ranked.sort(key=lambda r: (tuple(-k for k in r[0]), r[1]))
        best_key, _, best_move, best_dtz = ranked[0]
        if best_key[0] <= 0 or not hands_back_a_threefold(root, best_move):
            return best_move, best_dtz, False
        for key, _, move, dtz in ranked[1:]:
            if key[0] != best_key[0]:
                break
            if not hands_back_a_threefold(root, move):
                return move, dtz, False
        return best_move, best_dtz, True  # every win hands back: still the best try

    def select(
        self, root: Position, *, allowed: Collection[str] | None = None,
    ) -> tuple[str, int] | None:
        """:meth:`pick` without the hand-back flag: (move, its DTZ)."""
        picked = self.pick(root, allowed=allowed)
        return None if picked is None else picked[:2]

    def root_move(
        self, root: Position, *, allowed: Collection[str] | None = None,
    ) -> tuple[str, int] | None:
        """``tablebase.try_tb_root_move`` semantics: (DTZ-optimal move, WDL of it).

        WDL is from the side to move: with the 50-move rule, +2/-2 only while
        the chosen line certainly wins/loses at this counter and +1/-1 for a
        result the rule draws or one exactly on the edge at a positive
        counter (``tablebase._wdl_adjusted_for_rule50``; a loss there is
        still -2 when the root's own stored DTZ decides it, one extra DTZ
        probe); without it, +2/-2 for any win/loss and 0 for a draw. A move
        that hands back a threefold (:meth:`pick`, #1748) is 0 under either
        rule: the opponent can claim the draw next move.
        """
        picked = self.pick(root, allowed=allowed)
        if picked is None:
            return None
        move, dtz, handed_back = picked
        if handed_back:
            return move, 0  # the opponent can claim a threefold next move (#1748)
        if not self.rule50:
            return move, (2 if dtz > 0 else -2 if dtz < 0 else 0)
        child = root.copy(history=False)
        child.push(move)
        counter = 0 if child.halfmove_clock == 0 or child.is_checkmate() else root.halfmove_clock
        return move, _wdl_adjusted_for_rule50(
            dtz, counter, root_dtz=lambda: self._root_dtz(root))


#: Line prefixes of :func:`_validate_main`'s protocol (read by uci/selfcheck.py).
VALIDATE_START = "TBVALIDATE table "
VALIDATE_OK = "TBVALIDATE ok "
VALIDATE_FAIL = "TBVALIDATE fail "


def _validate_main(argv: list[str]) -> int:
    """``python -m chess_anti_engine.uci.tb_root <SyzygyPath>``: validate every
    table, naming each before it is initialised, so a parent that sees this
    process die knows the last table attempted (``deepfin --selfcheck``)."""
    import sys

    path = normalise_path(argv[0]) if argv else ""
    try:
        _tb_ext.init(path)
    except (ValueError, RuntimeError) as exc:
        print(f"{VALIDATE_FAIL}{exc}", flush=True)
        return 1

    def progress(name: str) -> None:
        sys.stdout.write(f"{VALIDATE_START}{name}\n")
        sys.stdout.flush()

    problems = validate_loaded(path, progress)
    if problems:
        print(f"{VALIDATE_FAIL}{'; '.join(problems)}", flush=True)
        return 1
    n_wdl, n_dtz, _ = _tb_ext.table_counts()
    print(f"{VALIDATE_OK}{n_wdl} WDL + {n_dtz} DTZ tables initialised", flush=True)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_validate_main(sys.argv[1:]))
