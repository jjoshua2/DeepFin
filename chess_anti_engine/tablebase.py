"""Shared Syzygy tablebase primitives.

Callers:
  - training / selfplay: game rescoring, DTZ-optimal policy targets,
    in-play TB adjudication (end the game at the first TB-eligible
    position), and optional in-search WDL overrides on MCTS leaves.
  - UCI search: in-search WDL overrides. (The UCI DTZ root-move shortcut
    probes through the C prober in ``uci/tb_root.py``, reusing the ranking
    helpers here; :func:`try_tb_root_move` is its python-chess reference.)

Both go through :func:`get_tablebase` so one opened handle is shared per
path. Eligibility, WDL label mapping, the DTZ move picker, the in-search
``SyzygyProbe`` class, and the small glue helpers used by UCI's root
shortcut and selfplay's adjudication path all live here — anything
tablebase-shaped rather than training- or search-shaped.

Outcome rules (``GameConfig.syzygy_outcome_mode``, recorded in shard meta):
  * ``rule50_v1`` (the default): ONE 50-move rule, :func:`rule50_status_from_wdl`
    inside :func:`rule50_match_status`. A cursed win / blessed loss (WDL ±1) is
    a draw; a win or loss (±2) is decisive only at a reset halfmove clock (at a
    positive clock even a short DTZ cannot rule out a threefold claim against
    earlier history, so the position is unresolved: adjudication plays on,
    rescoring skips it). In-play adjudication (:func:`outcome_result`) and
    label rescoring (:func:`rescore_game_samples`) use it, and the in-search
    :class:`SyzygyProbe` applies the same statuses (:func:`rule50_leaf_status`).
  * ``theoretical_wdl`` (legacy, opt-in): labels count cursed wins / blessed
    losses as decisive and ignore the clock (:func:`tb_adjudicate_result`,
    :func:`probe_wdl`), the theoretical game value.
  * ``rule50_match_v1``: the strict finite route (``selfplay/strict_tb.py``),
    the same :func:`rule50_match_status` with full-history witnesses.
  * ``syzygy_rescore_mode: rule_aware`` (opt-in, #1596; :func:`rescore_game_rule_aware`)
    is not a fourth rule: it keeps a result the board itself ended by rule,
    and otherwise takes the EARLIEST position :func:`rule50_match_status_given`
    decides, on a table set that is a parameter (possibly larger than the
    generating worker's).
"""
from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.utils.claimable_outcome import (
    DRAW_RULE_CLAIMABLE,
    DRAW_RULE_THREEFOLD,
    outcome_for_rule,
    validate_draw_rule,
)
from chess_anti_engine.utils.syzygy import require_complete_table_set
import contextlib

if TYPE_CHECKING:
    import chess
    import chess.syzygy

    from chess_anti_engine.tb.label_tables import LabelTablebase
else:  # python-chess only when a chess.<name> is first used (utils/lazy_chess)
    from chess_anti_engine.utils import lazy_chess as chess


class WdlDtzTablebase(Protocol):
    """What the label functions read from a table handle: python-chess's
    ``Tablebase`` contract, also met by ``tb.label_tables.LabelTablebase``."""

    def probe_wdl(self, board: chess.Board) -> int: ...

    def probe_dtz(self, board: chess.Board) -> int: ...


_log = logging.getLogger(__name__)


def is_tb_eligible(board: chess.Board) -> bool:
    """True iff ``board`` is probable with Syzygy.

    Requires ≤7 pieces total AND no castling rights — Syzygy's index doesn't
    encode castling, so positions with it must be excluded.
    """
    return (
        chess.popcount(board.occupied) <= 7
        and not board.has_castling_rights(chess.WHITE)
        and not board.has_castling_rights(chess.BLACK)
    )


# Lazy, path-keyed cache. ``path`` is the raw string the caller passed in
# (OS-separated multi-dir supported), so two callers with the same path
# string share the opened Tablebase. We keep old path handles open instead of
# closing on swap: callers probe the returned handle after this function
# releases its lock, so closing the previous global handle can invalidate an
# in-flight probe from another thread.
_tablebases: dict[str, chess.syzygy.Tablebase] = {}
_tablebase_lock = threading.Lock()


def new_tablebase() -> chess.syzygy.Tablebase:
    """An empty python-chess handle with LRU eviction OFF (``max_fds=None``).

    ⚑ Eviction must stay off on any handle more than one thread probes.
    python-chess 1.11's eviction inverts its own lock order: a prober counts
    itself into a table's ``read_count`` and then waits for that table's
    ``write_lock``, while ``Tablebase._bump_lru`` closes the evicted table
    *holding* ``lru_lock`` -- ``Table.close()`` takes ``write_lock`` and waits
    for ``read_count == 0``. A reader of the evicted table and the evictor then
    wait on each other forever and every later probe blocks on ``lru_lock``.
    Eviction starts once more distinct tables are touched than ``max_fds``
    (default 128); the production pair holds ~1000 distinct tables, and selfplay
    probes one cached handle from every ``--selfplay-threads`` thread.

    Cost: every table touched retains its read-only mapping until the handle
    closes. On Python's default Unix mmap settings the mapping also owns a
    duplicate file descriptor, even after the original fd closes. Budget both
    mappings and descriptors alongside other process resources; page cache is
    shared.
    """
    return chess.syzygy.Tablebase(max_fds=None)


class MatchTablebaseError(RuntimeError):
    """A required match tablebase component or eligible probe is unavailable."""


def _table_max_pieces(tables: Iterable[str]) -> int:
    return max((sum(ch.isupper() for ch in key) for key in tables), default=0)


def open_strict_match_tablebase(
    path: str, *, max_pieces: int = 6,
) -> chess.syzygy.Tablebase:
    """Open an owned match handle, refusing absent components and insufficient capacity.

    This checks *capacity*, not every material. A missing eligible material
    raises at its WDL/DTZ probe in :func:`rule50_match_status`. The caller must
    close the returned handle. Legacy cached/training openers are unchanged.
    """
    if type(max_pieces) is not int or not 3 <= max_pieces <= 7:
        raise ValueError("max_pieces must be an integer from 3 through 7")
    if not path or not path.strip():
        raise MatchTablebaseError("match Syzygy path is empty")
    parts = path.split(os.pathsep)
    if any(not part or part != part.strip() for part in parts):
        raise MatchTablebaseError("match Syzygy path has an empty or padded component")
    resolved: list[Path] = []
    for part in parts:
        directory = Path(part).resolve()
        if not directory.is_dir():
            raise MatchTablebaseError(f"match Syzygy directory is missing: {part}")
        if directory in resolved:
            raise MatchTablebaseError(f"duplicate match Syzygy directory: {part}")
        resolved.append(directory)
    tablebase = new_tablebase()
    try:
        for directory in resolved:
            before = len(tablebase.wdl) + len(tablebase.dtz)
            try:
                tablebase.add_directory(str(directory))
            except (OSError, ValueError) as exc:
                raise MatchTablebaseError(
                    f"could not open match Syzygy component: {directory}"
                ) from exc
            if len(tablebase.wdl) + len(tablebase.dtz) == before:
                raise MatchTablebaseError(
                    f"match Syzygy component opened no new tables: {directory}"
                )
        wdl_max = _table_max_pieces(tablebase.wdl)
        dtz_max = _table_max_pieces(tablebase.dtz)
        if wdl_max < max_pieces or dtz_max < max_pieces:
            raise MatchTablebaseError(
                f"match Syzygy capacity below {max_pieces}-man: "
                f"WDL max={wdl_max}, DTZ max={dtz_max}"
            )
        return tablebase
    except BaseException:
        tablebase.close()
        raise


#: ``GameConfig.syzygy_outcome_mode`` values (validated in
#: ``utils/syzygy_config.syzygy_outcome_mode``).
OUTCOME_RULE50 = "rule50_v1"
OUTCOME_THEORETICAL = "theoretical_wdl"
OUTCOME_RULE50_MATCH = "rule50_match_v1"


def rule50_status_from_wdl(wdl: int, halfmove_clock: int) -> int | None:
    """The 50-move rule on a WDL: STM +1 win, -1 loss, 2 draw, None unresolved.

    A cursed win / blessed loss (±1) and a draw are draws at any clock. A win
    or loss (±2) is decisive at a reset clock -- within 50 moves of a zeroing
    move it always converts -- and unresolved at a positive clock. The single
    decision behind :func:`rule50_match_status` (strict selfplay, arena and
    match adjudication), the default selfplay labels (:func:`outcome_result`)
    and the in-search probe (:func:`rule50_leaf_status`).
    """
    if wdl not in (-2, -1, 0, 1, 2):
        raise ValueError(f"invalid Syzygy WDL {wdl}")
    if abs(wdl) <= 1:
        return 2
    if halfmove_clock == 0:
        return 1 if wdl > 0 else -1
    return None


def rule50_leaf_status(
    wdl: int, halfmove_clock: int, dtz: Callable[[], int | None] | None = None,
) -> int | None:
    """:func:`rule50_status_from_wdl` for a search leaf, optionally DTZ-aware.

    With ``dtz`` (a thunk returning the leaf's DTZ, or None when no DTZ table
    covers it) a positive-clock win/loss is decided by the DTZ with the
    conservative bound: decisive when ``|dtz| + clock <= 99``, a draw when
    ``>= 101``, unresolved at exactly 100. Why: a stored DTZ can be one ply
    SHORT of the real distance, never long (Fathom ``tbprobe.c``,
    ``probe_dtz``: "a return value -n can mean a loss in n+1 ply and a return
    value +n can mean a win in n+1 ply"; certain only "if dtz +
    50-move-counter <= 99"). Reproduced on the production tables (reviewer D,
    #1619: 6 of 375 decisive positions one ply short, all losses, e.g.
    ``8/8/8/5K2/1nR4k/8/8/8 b - - 99``), and the root shortcut's former
    ``<= 100`` rule claimed a win at ``8/8/8/5K2/1n5k/8/8/2R5 w - - 98`` that a
    play-out shows is a draw (the root now shares this edge:
    :func:`_wdl_adjusted_for_rule50`).
    The UCI leaf probe (``uci/tb_leaf.CLeafProbe``) passes it. In this module
    only :func:`rule50_match_status_and_dtz_draw` does, the strict probe's
    DTZ, and it reads only the DRAW answer (2), as a search-leaf value under
    a non-legacy draw rule, never as an adjudication status or a solved
    node; it reaches the DTZ only at a positive clock, so the clock-0 clause
    of :func:`_rule50_dtz_edge` never applies to it. Without it (the legacy
    python-chess selfplay probe, where a DTZ probe per leaf is too slow) it
    stays unresolved: lc0's clock-0 rule. A DTZ that contradicts the WDL is
    unresolved.

    ⚑ The DTZ only bounds the 50-move rule. At a positive clock the game
    since the last zeroing move can still be repeated into a threefold claim
    (reviewer D on #1619: `8/8/8/4k3/8/8/3K4/3R4 w - - 0 1` then
    d2e2 e5f6 e2d2 f6e5 d2c2 e5f5 c2d2 reads LOSS by DTZ, yet f5e5 claims a
    draw). A repeat only adds draws, so a DRAW (2) from here stands; a
    decisive answer at a positive clock stands only where no position can
    reach a third occurrence, and is unresolved (the clock-0 rule) otherwise.
    ``CBoard.repetition_free_since_zeroing`` is a sufficient test: the whole
    run since the zeroing move (the window) is known and no position in it,
    the leaf included, occurs twice. Then, along play that is optimal by the
    EXACT DTZ, the exact |DTZ| strictly decreases every ply whatever the
    defender plays, so the future positions differ from one another and from
    the leaf; each can match at most one window position, so a window
    position may recur once but no position reaches a third occurrence. A
    defender's zeroing move restarts the argument at clock 0. The argument
    does not hold for the STORED DTZ, which can stay the same across a ply:
    ``8/8/8/5K2/1nR4k/8/8/8 b`` stores -1 and every reply leaves +1 (exact -2
    and +1).
    """
    status = rule50_status_from_wdl(wdl, halfmove_clock)
    if status is not None or dtz is None:
        return status
    d = dtz()
    if d is None or d == 0 or (d > 0) != (wdl > 0):
        return None
    return _rule50_dtz_edge(int(d), int(halfmove_clock))


def _rule50_dtz_edge(dtz: int, halfmove_clock: int) -> int | None:
    """The 50-move edge on a STORED, nonzero DTZ whose sign is the result:
    +1 / -1 (that result), 2 (a 50-move draw) or None (undecided).

    * Counter 0 (a root right after a zeroing move, or at clock 0): lc0's
      clock-0 rule, the leaf's too -- certain for ``|dtz| <= 100``, a draw
      beyond. Fathom (``tbprobe.c``, ``probe_dtz``) guarantees it: a stored
      DTZ is one ply short only in tables with no position exactly on the
      edge, and "n = 100 immediately after a capture or pawn move" is
      "certainly a win".
    * Positive counter: certain when ``|dtz| + clock <= 99``, a draw when
      ``>= 101``, None at exactly 100, which the stored value cannot decide:
      one ply short (exact ``|dtz| + 1``) it is a 50-move draw, exact it is
      the result (KRvK ``8/8/8/4k3/8/8/3K4/3R4 w - - 77``, stored and exact
      23, is a win: White mates on the move from clock 99).

    Shared by the leaf rule (:func:`rule50_leaf_status`, which decides a
    clock-0 leaf by its WDL before reaching this) and the root shortcut's
    reported WDL (:func:`_wdl_adjusted_for_rule50`). A leaf at clock 1 with
    ``|dtz| = 99`` (the child of a clock-0 root at DTZ 100) stays undecided,
    conservatively: the same Fathom guarantee would settle it, but an
    unanswered leaf only keeps the net's value and contradicts no root."""
    total = abs(dtz) + halfmove_clock
    if total <= (100 if halfmove_clock == 0 else 99):
        return 1 if dtz > 0 else -1
    if total >= 101:
        return 2
    return None


def rule50_match_status(
    board: chess.Board,
    tablebase: WdlDtzTablebase,
    *,
    max_pieces: int = 6,
    draw_rule: str = DRAW_RULE_CLAIMABLE,
) -> int | None:
    """Return STM +1 win, -1 loss, 2 draw, or unresolved ``None``.

    The game's natural outcome under ``draw_rule`` takes precedence (default
    the legacy claimable rule; a game played under ``threefold`` must pass it,
    or a merely claimable position would come back as a draw, #1604). At a covered nonterminal root,
    ±1 WDL is a 50-move draw. ±2 WDL is certified decisive only at a reset
    clock. At a positive clock, even a short DTZ does not rule out a future
    threefold claim against earlier game history, so the result stays unknown.
    DTZ is still required and checked for coverage and WDL-class consistency.
    Missing eligible WDL or DTZ is an error, not neural fallback.
    """
    return rule50_match_status_given(
        board, tablebase, outcome_for_rule(board, draw_rule), max_pieces=max_pieces,
    )


def rule50_match_status_given(
    board: chess.Board,
    tablebase: WdlDtzTablebase,
    natural: chess.Outcome | None,
    *,
    max_pieces: int = 6,
) -> int | None:
    """``rule50_match_status`` for a caller that already holds
    ``natural``, the position's outcome under the game's draw rule
    (``claimable_outcome.outcome_for_rule``), so it is not computed twice for
    one position."""
    return rule50_match_status_and_dtz_draw(board, tablebase, natural, max_pieces=max_pieces)[0]


def rule50_match_status_and_dtz_draw(
    board: chess.Board,
    tablebase: WdlDtzTablebase,
    natural: chess.Outcome | None,
    *,
    max_pieces: int = 6,
) -> tuple[int | None, bool]:
    """``rule50_match_status_given``'s status, plus whether an unresolved
    status (None) is nonetheless a certain draw by the DTZ already read.

    The second value is the draw direction of :func:`rule50_leaf_status`: a
    positive-clock ±2 whose ``|dtz| + clock >= 101`` cannot be won in the moves
    left (a stored DTZ is never long, so the real distance cannot be shorter).
    Only that direction: a repetition can only add draws, so it stays a draw
    under any game history, while the decisive direction (``<= 99``) does not
    (see there). At clock 99 it leaves only ``|dtz| == 1`` unresolved -- a mate
    or zeroing win on the next ply -- so it never calls a mate drawn that the
    fifty-move claim would deny, nor anything won.

    It is a search-leaf VALUE, never a status: adjudication does not use it
    (the game plays on, "positive-clock decisive results stay unresolved"), so
    a search that proved such a leaf solved could reach a root that strict
    adjudication leaves open with no proven move to play (review of the
    #1622 follow-up, MINOR 1: ``8/8/8/8/8/8/4PK1p/1k6 w - - 98``). Only
    :class:`SyzygyProbe` under a non-legacy rule reads it."""
    if natural is not None:
        return _natural_status(natural, board.turn), False
    if chess.popcount(board.occupied) > max_pieces or board.castling_rights:
        return None, False
    try:
        wdl = int(tablebase.probe_wdl(board))
        dtz = int(tablebase.probe_dtz(board))
    except (KeyError, IndexError, chess.syzygy.MissingTableError) as exc:
        raise MatchTablebaseError(f"missing eligible match Syzygy probe: {board.fen()}") from exc
    return rule50_status_from_probes(wdl, dtz, board.halfmove_clock, board.fen)


def _natural_status(natural: chess.Outcome, turn: bool) -> int:
    """STM status of a natural outcome: 2 draw, +1 won, -1 lost (mated)."""
    if natural.winner is None:
        return 2
    return 1 if natural.winner == turn else -1


def rule50_status_from_probes(
    wdl: int, dtz: int, halfmove_clock: int, fen: Callable[[], str],
) -> tuple[int | None, bool]:
    """:func:`rule50_match_status_and_dtz_draw` past the natural outcome and the
    eligibility test: the status and DTZ draw bound of a probed WDL/DTZ pair,
    after checking the pair is consistent (``fen`` names the position in the
    error). Shared by python-chess's tables and the C prober (the strict
    search probe's ``c_prober``)."""
    if wdl not in (-2, -1, 0, 1, 2):
        raise MatchTablebaseError(f"invalid match Syzygy WDL {wdl}: {fen()}")
    if wdl == 0:
        if dtz != 0:
            raise MatchTablebaseError(f"WDL/DTZ mismatch: {fen()}")
        return 2, False
    if (wdl > 0) != (dtz > 0) or dtz == 0:
        raise MatchTablebaseError(f"WDL/DTZ sign mismatch: {fen()}")
    if (abs(wdl) == 2 and abs(dtz) > 100) or (abs(wdl) == 1 and abs(dtz) <= 100):
        raise MatchTablebaseError(f"WDL/DTZ magnitude mismatch: {fen()}")
    status = rule50_status_from_wdl(wdl, halfmove_clock)
    dtz_draw = status is None and rule50_leaf_status(wdl, halfmove_clock, dtz=lambda: dtz) == 2
    return status, dtz_draw


def rule50_match_result(
    board: chess.Board,
    tablebase: WdlDtzTablebase,
    *,
    max_pieces: int = 6,
    draw_rule: str = DRAW_RULE_CLAIMABLE,
) -> str | None:
    """White-relative game result from :func:`rule50_match_status` (``draw_rule`` as there)."""
    status = rule50_match_status(board, tablebase, max_pieces=max_pieces, draw_rule=draw_rule)
    if status is None:
        return None
    if status == 2:
        return "1/2-1/2"
    white_wins = (status == 1) == (board.turn == chess.WHITE)
    return "1-0" if white_wins else "0-1"


def get_tablebase(path: str) -> chess.syzygy.Tablebase | None:
    """Return an opened Tablebase for ``path``, caching across calls.

    ``path`` is an OS-separated list of directories (``:`` on POSIX, ``;``
    on Windows). Returns ``None`` on empty path or if none of the listed
    directories could be added.

    Passing the same path returns the cached handle without reopening.
    Different paths keep independent handles so an option change cannot close
    a tablebase while another thread is still probing it.
    """
    if not path:
        return None
    with _tablebase_lock:
        cached = _tablebases.get(path)
        if cached is not None:
            return cached
        dirs = [p.strip() for p in path.split(os.pathsep) if p.strip()]
        if not dirs:
            return None
        tb = new_tablebase()
        added = 0
        for d in dirs:
            try:
                tb.add_directory(d)
                added += 1
            except (OSError, FileNotFoundError):
                continue
        if added == 0:
            with contextlib.suppress(OSError):
                tb.close()
            return None
        _tablebases[path] = tb
        return tb


def get_label_tablebase(path: str | None) -> LabelTablebase | None:
    """The table handle every selfplay label and adjudication function reads:
    the C prober (vendored Fathom) with python-chess's exact answers, or
    python-chess's reader where that cannot be guaranteed
    (``tb/label_tables.py``). None exactly where :func:`get_tablebase` is."""
    from chess_anti_engine.tb.label_tables import get_label_tablebase as _get

    def python_opener(p: str) -> chess.syzygy.Tablebase | None:
        # get_tablebase looked up at call time, so a test that patches it reaches it
        return get_tablebase(p)

    return _get(path, python_opener)


def get_c_label_tablebase(path: str) -> tuple[LabelTablebase | None, str | None]:
    """``path``'s label handle when it probes through the C prober (vendored
    Fathom) with python-chess's exact answers, else ``(None, why not)``.
    Unlike :func:`get_label_tablebase` it never opens python-chess's reader
    (``tb/label_tables.get_c_label_tablebase``)."""
    from chess_anti_engine.tb.label_tables import get_c_label_tablebase as _get

    def python_opener(p: str) -> chess.syzygy.Tablebase | None:
        return get_tablebase(p)

    return _get(path, python_opener)


def probe_wdl(board: chess.Board, syzygy_path: str) -> int | None:
    """Training-label flavor: returns 0=loss, 1=draw, 2=win from STM's
    perspective, or None if not eligible / not found.

    Cursed-win (+1) → 2 and blessed-loss (-1) → 0, so the returned label
    matches the theoretical game outcome even under the 50-move rule.
    UCI search calls a different wrapper (``SyzygyProbe``) that treats
    them as draws.
    """
    if not is_tb_eligible(board):
        return None
    tb = get_label_tablebase(syzygy_path)
    if tb is None:
        return None
    try:
        wdl = tb.probe_wdl(board)
    except (KeyError, chess.syzygy.MissingTableError):
        return None
    if wdl > 0:
        return 2
    if wdl < 0:
        return 0
    return 1


# DTZ of the move that just zeroed the counter, from the mover's point of
# view. Tables do not store a DTZ for the zeroing move itself; the next
# phase's DTZ is a different counter. Stockfish recovers it from the child
# WDL the same way (`dtz_before_zeroing`).
_DTZ_BEFORE_ZEROING = {2: 1, 1: 101, 0: 0, -1: -101, -2: -1}
def _tb_probe_errors() -> tuple[type[Exception], ...]:
    """What a python-chess table probe raises for a position it cannot answer.
    A function, not a module constant, so importing this module imports no
    python-chess: an ``except`` clause evaluates it only while matching an
    exception."""
    return (KeyError, chess.syzygy.MissingTableError, IndexError)


def _dtz_of_played_move(
    child: chess.Board, tablebase: WdlDtzTablebase, *, rule50: bool = True,
) -> int:
    """DTZ of the move that produced ``child``, from the mover's perspective.

    ``child`` is the position after the move. A zeroing move (counter already
    0) is distance 1 or 101, not the length of the following phase.
    Non-zeroing moves negate the child's DTZ and add the ply just played.
    Checkmate outranks a 50-move claim on the same position; a claimable
    draw is distance 0 because the tables assume a fresh counter and do not
    know this game's history.

    ``rule50=False`` (UCI ``Syzygy50MoveRule=false``): a child whose 50-move
    counter has run out is not a draw, so only stalemate, insufficient material
    and threefold repetition count as already drawn.
    """
    if child.is_checkmate():
        return 1
    # A claim the side to move could reach by playing on is not a draw yet:
    # can_claim_draw() is true at halfmove 99 whenever a quiet move exists.
    # Stockfish zeros DTZ only for a draw that has already happened
    # (is_draw / is_repetition at one ply).
    if (
        child.is_stalemate()
        or child.is_insufficient_material()
        or (rule50 and child.is_fifty_moves())
        or child.is_repetition(3)
    ):
        return 0
    if child.halfmove_clock == 0:
        our_wdl = -int(tablebase.probe_wdl(child))
        try:
            return _DTZ_BEFORE_ZEROING[our_wdl]
        except KeyError as exc:
            raise KeyError(f"invalid syzygy wdl {our_wdl}") from exc
    child_dtz = int(tablebase.probe_dtz(child))
    if child_dtz > 0:
        return -child_dtz - 1
    if child_dtz < 0:
        return -child_dtz + 1
    return 0


def _rule50_dtz_key(dtz: int, halfmove_clock: int) -> tuple[int, int]:
    """Higher is better. ``halfmove_clock`` is the counter before the move.

    These classes are Stockfish ``root_probe``'s rank buckets, not the
    score. A win with ``dtz + counter <= 99`` outranks every later win,
    including one at ``== 100`` (certain at counter 0; at a positive counter
    a win only if the stored DTZ is exact). A loss in the
    ``-dtz * 2 + counter < 100`` bucket outranks no softer loss; inside a
    losing bucket the longer distance is better. The score of the chosen
    move is :func:`_wdl_adjusted_for_rule50`.
    """
    if dtz > 0:
        strict = dtz + halfmove_clock <= 99
        return (2 if strict else 1, -dtz)
    if dtz < 0:
        hard_loss = (-dtz * 2 + halfmove_clock) < 100
        return (-2 if hard_loss else -1, -dtz)
    return (0, 0)


def _wdl_adjusted_for_rule50(
    dtz: int, halfmove_clock: int, *, root_dtz: Callable[[], int | None] | None = None,
) -> int:
    """The root shortcut's reported WDL for the chosen move: ±2 only when that
    result is certain at this counter, ±1 otherwise (the UCI score is then 0,
    no tablebase win or loss), 0 for a draw.

    ``dtz`` is the move's DTZ counted from the root (the child's stored DTZ
    plus the move) and ``halfmove_clock`` the counter before it (0 after a
    zeroing or mating move). The edge is :func:`_rule50_dtz_edge`'s, the leaf
    rule's: at counter 0 certain through ``|dtz| = 100`` (lc0's clock-0
    rule); at a positive counter certain at ``|dtz| + counter <= 99``, a
    50-move draw at ``>= 101``, and NOT certain at exactly 100, because a
    stored DTZ can be one ply short (Fathom ``probe_dtz``). Example
    ``8/8/8/5K2/1n5k/8/8/2R5 w - - 98``: c1c4 has DTZ 2 from the root (the
    child ``8/8/8/5K2/1nR4k/8/8/8 b - - 99`` stores -1, exact -2), 2 + 98 =
    100, and every Black reply reaches clock 100 with White still to zero:
    a 50-move draw, formerly reported as a win. Reporting the draw class at
    100 is a policy: on a table whose stored value is exact (KRvK
    ``8/8/8/4k3/8/8/3K4/3R4 w - - 77``, DTZ 23) it under-reports a real win.
    The move choice (:func:`_rule50_dtz_key`) does not read this.

    A LOSS exactly on the edge has a second witness: ``root_dtz`` (a thunk
    returning the root position's own stored DTZ, or None) is read only
    there, and a loss that the leaf rule decides on it
    (``_rule50_dtz_edge(root_dtz, counter) == -1``) is reported as -2. The
    root's exact distance is at most one ply longer than its stored one, so
    every defence then loses before the counter runs out, whichever move is
    chosen. Example KRvKN ``8/8/8/5K2/1nR4k/8/8/8 b - - 98``: the root stores
    -1 (1 + 98 = 99, a LOSS for the leaf rule), while every reply has DTZ -2
    from the root (2 + 98 = 100). A WIN is never decided this way: there the
    chosen move itself must convert, and two moves with the same stored DTZ
    may differ in exactness.
    """
    if dtz == 0:
        return 0
    status = _rule50_dtz_edge(dtz, halfmove_clock)
    if status in (1, -1):
        return 2 * status
    if status is None and dtz < 0 and root_dtz is not None:
        own = root_dtz()
        if own is not None and own < 0 and _rule50_dtz_edge(own, halfmove_clock) == -1:
            return -2
    return 1 if dtz > 0 else -1


def _probe_root_dtz(board: chess.Board, syzygy_path: str) -> int | None:
    """The root position's own stored DTZ on python-chess's tables, or None
    (no table covers it). The python-chess reference of
    ``uci/tb_root.RootTablebase._root_dtz``."""
    tablebase = get_tablebase(syzygy_path)
    if tablebase is None:
        return None
    try:
        return int(tablebase.probe_dtz(board))
    except _tb_probe_errors():
        return None


def _plain_dtz_key(dtz: int) -> tuple[int, int]:
    """Higher is better, with NO 50-move rule: any win beats any draw beats any
    loss, the shortest win and the longest loss first. Cursed wins / blessed
    losses (|dtz| > 100) are plain wins / losses here."""
    if dtz > 0:
        return (2, -dtz)
    if dtz < 0:
        return (-2, -dtz)
    return (0, 0)


def _select_dtz_move(
    board: chess.Board, syzygy_path: str, *, rule50: bool = True,
    opener: Callable[[str], WdlDtzTablebase | None] | None = None,
) -> tuple[chess.Move, int] | None:
    """Best legal move and its DTZ from the mover's perspective.

    ``rule50`` (default True, the selfplay / training convention): rank by the
    50-move-aware Stockfish buckets of :func:`_rule50_dtz_key`. False ranks by
    plain DTZ (:func:`_plain_dtz_key`) for 50-move-free play.

    ``opener`` opens the table handle for ``syzygy_path``: python-chess's
    :func:`get_tablebase` by default (the reference root logic), the label
    handle for :func:`probe_best_move`."""
    if not is_tb_eligible(board):
        return None
    # Automatic draws have already ended the game. A claimable draw may
    # still be declined in favor of a zeroing move or immediate mate.
    if board.is_game_over(claim_draw=False):
        return None
    tablebase = (get_tablebase if opener is None else opener)(syzygy_path)
    if tablebase is None:
        return None
    halfmove = board.halfmove_clock
    best_move: chess.Move | None = None
    best_key: tuple[int, int] | None = None
    best_dtz = 0
    for move in board.legal_moves:
        board.push(move)
        try:
            try:
                dtz = _dtz_of_played_move(board, tablebase, rule50=rule50)
            except _tb_probe_errors():
                # Incomplete children cannot prove this root shortcut optimal.
                return None
            except Exception as exc:
                _log.debug(
                    "syzygy move probe failed %s %s: %r", board.fen(), move, exc,
                )
                return None
        finally:
            board.pop()
        key = _rule50_dtz_key(dtz, halfmove) if rule50 else _plain_dtz_key(dtz)
        if best_key is None or key > best_key:
            best_key = key
            best_move = move
            best_dtz = dtz
    if best_move is None:
        return None
    return best_move, best_dtz


def probe_best_move(board: chess.Board, syzygy_path: str) -> chess.Move | None:
    """DTZ-optimal move that preserves a 50-move result when one is available.

    A capture or pawn move is ranked by the fact that it zeroed the counter,
    not by the next phase's DTZ. Non-zeroing moves add the root halfmove
    clock, so a short table distance that crosses the 50-move boundary loses
    to a zeroing move that keeps the win. Returns ``None`` if the position
    is ineligible, already finished, or any legal child probe fails.
    """
    picked = _select_dtz_move(board, syzygy_path, opener=get_label_tablebase)
    if picked is None:
        return None
    return picked[0]


def rule50_result(
    board: chess.Board, tablebase: WdlDtzTablebase, *, max_pieces: int = 7,
) -> str | None:
    """``rule50_v1`` result string for ``board`` on a GIVEN table set, or None:
    not covered, unresolved (a positive-clock win/loss), or a probe the strict
    rule refuses (a missing WDL or DTZ table, WDL and DTZ that disagree). It is
    :func:`rule50_match_status`, never a copy -- callers with their own table
    set (an offline rescore on larger tables) call this."""
    if chess.popcount(board.occupied) > max_pieces or board.castling_rights:
        return None
    try:
        status = rule50_match_status(board, tablebase, max_pieces=max_pieces)
    except MatchTablebaseError:
        return None
    if status is None:
        return None
    if status == 2:
        return "1/2-1/2"
    return "1-0" if (status == 1) == (board.turn == chess.WHITE) else "0-1"


def earliest_rule50_decision(
    boards: Iterable[chess.Board], tablebase: WdlDtzTablebase, *, max_pieces: int = 7,
) -> tuple[int, str] | None:
    """(index, result) of the FIRST board at which :func:`rule50_result` gives a
    decided result, or None. For callers that adjudicate a game at its earliest
    decided position (e.g. an offline rescore); ``rescore_game_samples`` uses
    the last one."""
    for index, board in enumerate(boards):
        result = rule50_result(board, tablebase, max_pieces=max_pieces)
        if result is not None:
            return index, result
    return None


def rule50_adjudicate_result(board: chess.Board, syzygy_path: str) -> str | None:
    """:func:`rule50_result` on the label handle for ``syzygy_path``."""
    if not is_tb_eligible(board):
        return None
    tb = get_label_tablebase(syzygy_path)
    if tb is None:
        return None
    return rule50_result(board, tb)


def outcome_result(
    board: chess.Board, syzygy_path: str, outcome_mode: str = OUTCOME_RULE50,
) -> str | None:
    """In-play adjudication / label result under ``outcome_mode``:
    :func:`rule50_adjudicate_result` for ``rule50_v1``, the legacy
    :func:`tb_adjudicate_result` for ``theoretical_wdl``."""
    if outcome_mode == OUTCOME_RULE50:
        return rule50_adjudicate_result(board, syzygy_path)
    if outcome_mode == OUTCOME_THEORETICAL:
        return tb_adjudicate_result(board, syzygy_path)
    raise ValueError(f"outcome_result: unsupported syzygy_outcome_mode {outcome_mode!r}")


def rescore_game_samples(
    boards_history: list[chess.Board],
    syzygy_path: str,
    outcome_mode: str = OUTCOME_RULE50,
) -> str | None:
    """Walk ``boards_history`` and relabel the whole game to the LAST
    TB-proven result (``"1-0"`` / ``"0-1"`` / ``"1/2-1/2"``).

    Using the last result (not the first) correctly handles games that
    transition through a drawn endgame into a winning one — e.g., KRvKR
    (drawn) → rook captured → KRvK (won). The first-eligible result would
    be the drawn KRvKR position; the last is the won KRvK, which is correct.

    Returns ``None`` if no board in the history was TB-eligible.

    ``outcome_mode`` picks the rule (:func:`outcome_result`). Under
    ``rule50_v1`` a cursed win is a draw and a positive-clock win/loss is
    unresolved (skipped), so the last RESOLVED position decides.
    """
    # The LAST decided position wins, so walk backwards and stop at the first
    # one: a rule50 probe (claim check + DTZ) costs ~2 ms, and a game that
    # played an endgame through holds dozens of eligible positions.
    for board in reversed(boards_history):
        result = outcome_result(board, syzygy_path, outcome_mode)
        if result is not None:
            return result
    return None


def tb_adjudicate_result(
    board: chess.Board, syzygy_path: str,
) -> str | None:
    """If ``board`` is TB-eligible and in a probable material, return the
    game result string ("1-0" / "0-1" / "1/2-1/2") from the TB's view.
    Cursed/blessed treated as decisive, clock ignored: the legacy
    ``theoretical_wdl`` rule (:func:`outcome_result`; the default
    ``rule50_v1`` is :func:`rule50_adjudicate_result`). Returns ``None`` if
    not TB-eligible or the probe fails.
    """
    wdl = probe_wdl(board, syzygy_path)
    if wdl is None:
        return None
    if wdl == 1:
        return "1/2-1/2"
    if wdl == 2:
        return "1-0" if board.turn == chess.WHITE else "0-1"
    return "0-1" if board.turn == chess.WHITE else "1-0"


# ── Rule-aware game rescoring (opt-in; #1596) ────────────────────────────────

RESCORE_MODE_LAST_WDL = "last_wdl"
RESCORE_MODE_RULE_AWARE = "rule_aware"
RESCORE_MODES = (RESCORE_MODE_LAST_WDL, RESCORE_MODE_RULE_AWARE)


def rule_aware_rescore_path(game: object) -> str | None:
    """The table set ``syzygy_rescore_mode: rule_aware`` probes, or None when
    that mode is off (``last_wdl``, the default): ``syzygy_rescore_path``, else
    ``syzygy_path``. GameConfig refuses rule_aware with neither. The ONE
    selection, shared by finalize's rescore and stamp and by the session check
    below, so the check is always on the set that is probed."""
    if getattr(game, "syzygy_rescore_mode", RESCORE_MODE_LAST_WDL) != RESCORE_MODE_RULE_AWARE:
        return None
    return getattr(game, "syzygy_rescore_path", None) or getattr(game, "syzygy_path", None) or None


def require_rule_aware_tables(game: object) -> None:
    """Refuse a ``rule_aware`` session whose table set cannot decide (no-op off it).

    Every directory must hold tables python-chess loads, every table both its
    WDL and its DTZ file, and the set every other table its tables reach by a
    capture (one man fewer) or a promotion (the same number of men)
    (:func:`utils.syzygy.require_complete_table_set`).
    Otherwise the tablebase opener accepts an EMPTY directory, a missing one
    fails only per game, and a WDL-only table, or a probe that reaches a
    table the set lacks, raises inside :func:`rule50_match_status_given` and
    is skipped, each reading ``no_deciding_position`` while every shard is
    still stamped ``+rule_aware`` (#1616 review m2, round-2 m1, round-3 m1).
    The set is read on its own: ``syzygy_rescore_path`` replaces
    ``syzygy_path`` rather than adding to it."""
    if getattr(game, "syzygy_rescore_mode", RESCORE_MODE_LAST_WDL) != RESCORE_MODE_RULE_AWARE:
        return
    require_complete_table_set(
        rule_aware_rescore_path(game), what="syzygy_rescore_path (syzygy_rescore_mode: rule_aware)",
    )

@dataclass(frozen=True)
class RuleAwareRescore:
    """What :func:`rescore_game_rule_aware` decided, and from where.

    ``reason`` is one of:
      * ``"rule_ended"`` -- the game ended ON THE BOARD under its draw rule
        (checkmate, stalemate, insufficient material, a threefold, the
        fifty-move rule); its natural result is kept and no tablebase position
        is consulted.
      * ``"tb_position"`` -- the earliest position the shared 50-move rule
        (:func:`rule50_match_status_given`) decides set ``result``; ``ply``,
        ``fen``, ``wdl``, ``dtz`` and ``halfmove_clock`` describe it.
      * ``"no_deciding_position"`` -- no position was decided (none covered by
        the table set, or each covered one was a positive-clock win/loss the
        rule leaves unresolved); the recorded result is kept.
      * ``"no_tablebase"`` -- the table set could not be opened.
    """

    result: str
    recorded_result: str
    reason: str
    ply: int | None = None
    fen: str | None = None
    wdl: int | None = None
    dtz: int | None = None
    halfmove_clock: int | None = None
    probed_positions: int = 0
    unresolved_positions: int = 0

    @property
    def rescored(self) -> bool:
        return self.result != self.recorded_result


def _probe_or_none(probe: Callable[[chess.Board], int], board: chess.Board) -> int | None:
    try:
        return int(probe(board))
    except _tb_probe_errors():
        return None


def rescore_game_rule_aware(
    start: chess.Board,
    moves: Iterable[chess.Move],
    recorded_result: str,
    syzygy_path: str,
    *,
    draw_rule: str = DRAW_RULE_THREEFOLD,
) -> RuleAwareRescore:
    """Relabel a finished game from the tablebase WITHOUT overriding its rules.

    The opt-in alternative to :func:`rescore_game_samples` (which takes the
    LAST decided position; under ``theoretical_wdl`` it also turns a threefold
    or fifty-move draw in a won ending into a win, #1596). It adds no rule of
    its own:

    * A game whose final position ended it under ``draw_rule``, the game-end
      draw rule it was PLAYED under (``claimable_outcome.DRAW_RULES``, read by
      ``claimable_outcome.outcome_for_rule``), keeps that result.
    * Otherwise the EARLIEST position (``start`` included) that the shared
      50-move rule decides sets the result: :func:`rule50_match_status_given`,
      the rule behind :func:`rule50_result`, called with the natural outcome
      under ``draw_rule`` instead of the claimable one, so a merely claimable
      repetition the game played through does not decide a ``threefold`` game.
      A cursed win / blessed loss (WDL ±1) and a draw decide as a draw; a win
      or loss (±2) decides only at a reset halfmove clock, and at a positive
      clock it is unresolved and skipped. A position the table set does not
      cover (or whose WDL and DTZ disagree) is skipped.
    * No decided position: the recorded result stands.

    ``start`` must carry its move stack (the repetition test reads it).
    ``syzygy_path`` is the table set and is a PARAMETER on purpose: rescoring
    a game with larger tables than its generating worker had (6- or 7-man
    over a 5-man worker) is the intended use, at finalize or offline.
    """
    draw_rule = validate_draw_rule(draw_rule)
    board = start.copy(stack=True)
    played = list(moves)
    for mv in played:
        board.push(mv)
    natural = outcome_for_rule(board, draw_rule)
    if natural is not None:
        return RuleAwareRescore(result=natural.result(), recorded_result=recorded_result, reason="rule_ended")
    tablebase = get_label_tablebase(syzygy_path)
    if tablebase is None:
        return RuleAwareRescore(
            result=recorded_result, recorded_result=recorded_result, reason="no_tablebase",
        )
    replay = start.copy(stack=True)
    probed = 0
    unresolved = 0
    for idx in range(len(played) + 1):
        if idx > 0:
            replay.push(played[idx - 1])
        if not is_tb_eligible(replay):
            continue
        try:
            status = rule50_match_status_given(
                replay, tablebase, outcome_for_rule(replay, draw_rule), max_pieces=7,
            )
        except MatchTablebaseError:
            continue  # not covered by this table set, or WDL/DTZ disagree
        probed += 1
        if status is None:
            unresolved += 1
            continue
        if status == 2:
            outcome = "1/2-1/2"
        else:
            outcome = "1-0" if (status == 1) == (replay.turn == chess.WHITE) else "0-1"
        return RuleAwareRescore(
            result=outcome, recorded_result=recorded_result, reason="tb_position",
            ply=int(replay.ply()), fen=replay.fen(),
            wdl=_probe_or_none(tablebase.probe_wdl, replay),
            dtz=_probe_or_none(tablebase.probe_dtz, replay),
            halfmove_clock=int(replay.halfmove_clock),
            probed_positions=probed, unresolved_positions=unresolved,
        )
    return RuleAwareRescore(
        result=recorded_result, recorded_result=recorded_result,
        reason="no_deciding_position", probed_positions=probed,
        unresolved_positions=unresolved,
    )


def try_tb_root_move(
    board: chess.Board, syzygy_path: str, *, rule50: bool = True,
) -> tuple[chess.Move, int] | None:
    """Return the DTZ-optimal move and the rule50-adjusted WDL of that move.

    The WDL is from the side to move. +2 means the chosen line certainly
    wins with this counter (``dtz + halfmove_clock <= 99``, or ``dtz <= 100``
    at counter 0); -2 means it certainly loses (the same bound on ``|dtz|``).
    +1 and -1 are results the 50-move rule draws, or that sit exactly on the
    edge at a positive counter (sum 100, where the stored DTZ cannot tell):
    UCI's root shortcut maps them to score 0
    (:func:`_wdl_adjusted_for_rule50`). A loss exactly on the edge is still
    -2 when the root's own stored DTZ decides it by the leaf rule.
    Zeroing moves reset the counter; immediate mate takes precedence over
    a draw reached by that move. Already finished roots return ``None``.
    Raw ``probe_wdl`` assumes the counter is zero and is not what this returns.

    No production caller: UCI's root shortcut runs the same choice on C table
    lookups (``uci/tb_root.py``). This stays as its python-chess reference
    (``tests/test_uci_tb_root_c.py``).

    ``rule50=False`` (UCI ``Syzygy50MoveRule=false``) picks by plain DTZ and
    returns +2 / -2 for any win / loss, cursed or blessed included, 0 for a
    draw: there is no counter to run out.
    """
    picked = _select_dtz_move(board, syzygy_path, rule50=rule50)
    if picked is None:
        return None
    move, dtz = picked
    if not rule50:
        return move, (2 if dtz > 0 else -2 if dtz < 0 else 0)
    child = board.copy(stack=False)
    child.push(move)
    # A zeroing move resets the counter; mate ends the game before a claim.
    counter = 0 if child.halfmove_clock == 0 or child.is_checkmate() else board.halfmove_clock
    return move, _wdl_adjusted_for_rule50(
        dtz, counter, root_dtz=lambda: _probe_root_dtz(board, syzygy_path))


# ---- In-search WDL overrides ------------------------------------------------
#
# Large-magnitude logits so softmax collapses to one-hot. 12.0 against zeros
# gives >0.999999 on the target bin — well inside what MCTS needs to pin Q.
_WIN_LOGITS = np.array([12.0, -12.0, -12.0], dtype=np.float32)
_LOSS_LOGITS = np.array([-12.0, -12.0, 12.0], dtype=np.float32)
_DRAW_LOGITS = np.array([-12.0, 12.0, -12.0], dtype=np.float32)


class SyzygyProbe:
    """Override NN wdl logits with TB truth for TB-eligible MCTS leaves.

    Consumes leaves as CBoard objects, writes directly into the wdl ndarray
    the evaluator returned. See ``gumbel_c.py:_tb_override`` for the hook
    points. Selfplay and the arena use this class; the UCI engine uses
    ``uci/tb_leaf.CLeafProbe`` (same interface and semantics, C prober, plus
    a DTZ for some positive-clock wins/losses, below).

    Cursed-win / blessed-loss treated as DRAWS here — matches 50-move-rule
    play — and (``rule50_clock=True``, the default) a win/loss is a result
    only at a reset halfmove clock (:func:`rule50_leaf_status`, the same
    statuses as the default ``rule50_v1`` labels); at a positive clock the leaf
    keeps the net's WDL. The UCI leaf probe applies the same rule but hands it
    the leaf's DTZ when the leaf's history is repetition-free since its zeroing
    move, so it also decides some positive-clock wins/losses (see "UCI leaf
    probe" in docs/tablebase_prober.md). ``rule50_clock=False`` is the
    legacy clock-blind probe (selfplay under ``theoretical_wdl``).

    Holds only the path string. The actual :class:`chess.syzygy.Tablebase`
    handle is fetched (and cached) via :func:`get_tablebase`, so multiple
    probes against the same path share one open instance.

    Opt-in ``rule50_aware=True`` instead uses a caller-owned strict handle and
    :func:`rule50_match_status`. CBoard FEN loses repetition history, so this
    mode abstains from decisive solved status at any positive halfmove clock;
    an immediate zeroing capture/pawn move still permits ±2 guidance. Even a
    full-board present claim check plus short DTZ cannot prove a future line
    will avoid repeating positions from earlier game history.

    That mode's natural-outcome check follows ``draw_rule``, the game's
    game-end rule (#1604): the leaf board is FEN-only, so no threefold can be
    seen there, but a fifty-move CLAIM can (clock 99, any non-zeroing move).
    Under ``claimable`` such a leaf is a proven draw, as the game would be;
    under ``threefold`` it is not (``6k1/8/6K1/8/8/8/8/R7 w - - 99`` still has
    Ra8#), so a strict selfplay or arena game under ``threefold`` must pass its
    rule or the search prunes wins its own game would allow. Under a non-legacy
    rule the probe also writes the DTZ draw bound's value
    (:func:`rule50_match_status_and_dtz_draw`): a positive-clock ±2 leaf whose
    ``|dtz| + clock >= 101`` gets the draw logits, so at clock 99 only
    ``|dtz| == 1`` keeps the net's WDL (``8/8/8/8/8/2k5/8/K6q w - - 99`` is
    valued a draw under both rules). It is not marked solved, as strict
    adjudication would not end the game there; under ``claimable`` the
    clock-99 leaf is still a solved claim draw, and every other leaf the
    bound covers keeps the net's WDL, as before.

    ``c_prober=True`` (rule50-aware only; strict selfplay sets it) reads that
    mode's WDL and DTZ through the C prober, from the CBoard in place, where
    the path's label handle is on it (``tb/label_tables``: a complete, closed
    set, and the process's C set is this path's). Answers are identical:
    :meth:`_rule50_aware_status` reaches python-chess's natural outcome on the
    native board where that is exact, and asks python-chess (board, outcome
    and tables) for every leaf it cannot answer. A path the C prober cannot
    serve exactly keeps python-chess for every leaf; the constructor logs
    which, and why. ``dtz_where_needed=True`` (with it only) reads a leaf's DTZ
    only for a win or loss at a positive clock, the one case in which the answer
    depends on it. What is lost is the comparison of the two tables at the other
    leaves, and the error of a DTZ table that is missing there.
    """

    def __init__(
        self,
        syzygy_path: str,
        max_pieces: int | None = None,
        *,
        cursed_as_draw: bool = True,
        rule50_aware: bool = False,
        tablebase: chess.syzygy.Tablebase | None = None,
        rule50_clock: bool = True,
        draw_rule: str | None = None,
        c_prober: bool = False,
        dtz_where_needed: bool = False,
    ) -> None:
        """``max_pieces`` caps the filter piece-count; if None (default) we
        detect it from the opened tables' material keys so a user with only
        3–5-man files gets 5 and we don't waste probes on 6–7-piece leaves
        that would always miss. Explicit values clamp lower.

        ``cursed_as_draw``: when True (default), cursed-win (+1) /
        blessed-loss (-1) results are treated as draws — correct for
        50-move-rule play. When False, they count as decisive — useful
        for analysis / correspondence positions without the 50-move rule.

        ``rule50_aware`` requires ``cursed_as_draw=True`` and an explicitly
        opened strict ``tablebase``. Legacy construction remains unchanged.

        ``draw_rule`` (``claimable_outcome.DRAW_RULES``) is read only by the
        rule50-aware probe; omitted there it is the legacy ``claimable``. The
        legacy probe has no natural-outcome check, so it refuses the argument
        rather than accept and ignore it.
        """
        if type(cast(object, rule50_aware)) is not bool:
            raise TypeError("rule50_aware must be a bool")
        if rule50_aware and not cursed_as_draw:
            raise ValueError("rule50-aware search requires cursed_as_draw=True")
        if draw_rule is not None and not rule50_aware:
            raise ValueError("draw_rule is read only by the rule50-aware probe (rule50_aware=True)")
        if type(cast(object, c_prober)) is not bool:
            raise TypeError("c_prober must be a bool")
        if c_prober and not rule50_aware:
            raise ValueError("c_prober is read only by the rule50-aware probe (rule50_aware=True)")
        if dtz_where_needed and not c_prober:
            raise ValueError("dtz_where_needed is read only by the C prober (c_prober=True)")
        self._dtz_where_needed = bool(dtz_where_needed)
        self.draw_rule = validate_draw_rule(DRAW_RULE_CLAIMABLE if draw_rule is None else draw_rule)
        self._path = syzygy_path
        self._cursed_as_draw = bool(cursed_as_draw)
        self._rule50_aware = bool(rule50_aware)
        # The clock-0 rule applies only under the 50-move rule.
        self._rule50_clock = bool(rule50_clock) and self._cursed_as_draw
        if self._rule50_aware and tablebase is None:
            raise MatchTablebaseError(
                "rule50-aware search requires an explicitly opened strict match tablebase"
            )
        self._tablebase = tablebase
        tb = tablebase if tablebase is not None else get_tablebase(syzygy_path)
        if tb is not None:
            self.n_wdl = len(tb.wdl)
            self.n_dtz = len(tb.dtz)
  # Material keys like "KQvK" / "KRPvKP" — piece letters are
  # uppercase, 'v' is lowercase; count uppercase only.
            available = max(
                (sum(c.isupper() for c in k) for k in tb.wdl),
                default=0,
            )
        else:
            self.n_wdl = 0
            self.n_dtz = 0
            available = 0
        self.max_pieces = (
            min(int(max_pieces), available) if max_pieces is not None else available
        )
        if self._rule50_aware:
            assert tb is not None
            if (
                max_pieces is None or self.max_pieces != int(max_pieces)
                or _table_max_pieces(tb.dtz) < int(max_pieces)
            ):
                raise MatchTablebaseError("rule50-aware search lacks requested WDL/DTZ capacity")
        self.hits = 0
        self.probes = 0
        #: The C label handle the rule50-aware leaves probe through, or None
        #: (python-chess for every leaf).
        self.c_tables: LabelTablebase | None = None
        if c_prober:
            self.c_tables, why_not = get_c_label_tablebase(syzygy_path)
            if self.c_tables is not None:
                _log.info("strict search leaves probe %r through the C prober (Fathom)", syzygy_path)
            else:
                _log.warning("strict search leaves probe %r through python-chess: %s", syzygy_path, why_not)

    @property
    def cursed_as_draw(self) -> bool:
        """True when cursed wins / blessed losses count as draws (50-move-rule
        play). UCI's root shortcut reads this, so the root and the leaves of
        one search always follow the same ``Syzygy50MoveRule``."""
        return self._cursed_as_draw

    def reset_counts(self) -> None:
        self.hits = 0
        self.probes = 0

    def apply(
        self,
        leaf_cboards: list[CBoard],
        wdl: np.ndarray,
        indices: np.ndarray | None = None,
        solved_out: np.ndarray | None = None,
    ) -> int:
        """Probe each leaf and overwrite its wdl row on a TB hit.

        When ``indices`` is provided, ``leaf_cboards`` are assumed to already
        satisfy :func:`is_tb_eligible` (the C-side ``get_pending_tb_leaves``
        path) and ``indices[j]`` is the row of ``wdl`` to write. When
        ``indices`` is None, each leaf is checked here — used at the root
        where leaves are a short explicit list, not pre-filtered.

        ``solved_out``: optional int8 array, same length as ``leaf_cboards``,
        receives the solved status for each hit (1=WIN, -1=LOSS, 2=DRAW from
        STM perspective; 0=no hit / skipped). Caller passes it to
        ``MCTSTree.mark_tb_solved`` to propagate proven values up the tree.
        """
        if not leaf_cboards:
            return 0
        tb = self._tablebase if self._tablebase is not None else get_tablebase(self._path)
        if tb is None:
            return 0
        hits = 0
        max_pieces = self.max_pieces
        for j, cb in enumerate(leaf_cboards):
            if indices is None:
                occ = int(cb.occ_white) | int(cb.occ_black)
                if occ.bit_count() > max_pieces or int(cb.castling) != 0:
                    continue
                i = j
            else:
                i = int(indices[j])
            self.probes += 1
            if self._rule50_aware:
                status, dtz_draw = self._rule50_aware_status(cb, tb, max_pieces)
                if status is None:
                    # Under a non-legacy rule the clock-99 claim no longer
                    # draws the leaf; the DTZ bound keeps the draws that are
                    # certain anyway (MINOR 1 of the #1622 review) -- as a
                    # value only, never solved_out: strict adjudication plays
                    # such a position on, so a solved one could become a
                    # reused root with no proven move (MINOR 1 of its
                    # follow-up's review). The legacy probe stays byte-identical.
                    if dtz_draw and self.draw_rule != DRAW_RULE_CLAIMABLE:
                        wdl[i] = _DRAW_LOGITS
                        hits += 1
                    continue
                if status == 1:
                    wdl[i] = _WIN_LOGITS
                elif status == -1:
                    wdl[i] = _LOSS_LOGITS
                else:
                    wdl[i] = _DRAW_LOGITS
                if solved_out is not None:
                    solved_out[j] = status
                hits += 1
                continue
            try:
                board = chess.Board(cb.fen())
                wdl_val = tb.probe_wdl(board)
            except (KeyError, chess.syzygy.MissingTableError, IndexError):
                continue
            except Exception as exc:
                _log.debug("syzygy probe failed on %s: %r", cb.fen(), exc)
                continue
            if self._rule50_clock:
                # The 50-move rule (rule50_leaf_status, clock-0 rule): ±1 is a
                # draw, ±2 decisive only at a reset clock; at a positive clock
                # the DTZ may not fit the moves left, so no TB answer (the
                # net's WDL stays), as the UCI leaf probe does.
                status = rule50_leaf_status(int(wdl_val), int(cb.halfmove_clock))
                if status is None:
                    continue
                wdl_val = 2 if status == 1 else -2 if status == -1 else 0
  # Decisive threshold depends on 50-move-rule semantics:
  # cursed_as_draw=True (default) => only ±2 counts as decisive;
  # cursed_as_draw=False          => ±1 counts too.
            win_thresh = 2 if self._cursed_as_draw else 1
            loss_thresh = -win_thresh
            if wdl_val >= win_thresh:
                wdl[i] = _WIN_LOGITS
                if solved_out is not None:
                    solved_out[j] = 1  # SOLVED_WIN
            elif wdl_val <= loss_thresh:
                wdl[i] = _LOSS_LOGITS
                if solved_out is not None:
                    solved_out[j] = -1  # SOLVED_LOSS
            else:
                wdl[i] = _DRAW_LOGITS
                if solved_out is not None:
                    solved_out[j] = 2  # SOLVED_DRAW
            hits += 1
        self.hits += hits
        return hits

    def _rule50_aware_status(
        self, cb: CBoard, tb: WdlDtzTablebase, max_pieces: int,
    ) -> tuple[int | None, bool]:
        """``rule50_match_status_and_dtz_draw`` of the FEN-only leaf
        ``chess.Board(cb.fen())`` under this probe's draw rule.

        With :attr:`c_tables` and no castling right on the leaf, the C prober
        answers what it can exactly, from the CBoard:

        * the natural outcome, at a clock below 99 with a pawn, rook or queen
          on the board: mate (-1), stalemate (2) or none. A FEN-only board has
          no repetition history and that much material is never insufficient
          (python-chess needs both sides bare of all three), so mate and
          stalemate are its only natural outcomes below the fifty-move claim
          (clock 99) under either rule. Any other leaf's natural outcome is
          python-chess's, on the FEN board, as before;
        * WDL and DTZ (:meth:`LabelTablebase.probe_wdl_dtz_cboard`; with
          ``dtz_where_needed`` the DTZ only where the WDL leaves the leaf open);
          where the C prober has no answer, python-chess answers the whole leaf.
        """
        c_tables = self.c_tables
        if c_tables is not None and int(cb.castling) == 0:
            if int(cb.halfmove_clock) < 99 and int(cb.pawns) | int(cb.rooks) | int(cb.queens):
                natural = -1 if cb.is_checkmate() else 2 if cb.is_stalemate() else None
            else:
                board = chess.Board(cb.fen())
                outcome = outcome_for_rule(board, self.draw_rule)
                natural = None if outcome is None else _natural_status(outcome, board.turn)
            if natural is not None:
                return natural, False
            if (int(cb.occ_white) | int(cb.occ_black)).bit_count() > max_pieces:
                return None, False
            clock = int(cb.halfmove_clock)
            probed = c_tables.probe_wdl_dtz_cboard(cb, wdl_decides=(
                (lambda wdl: rule50_status_from_wdl(wdl, clock) is not None) if self._dtz_where_needed else None))
            if probed is not None:
                wdl, dtz = probed
                if dtz is None:
                    return rule50_status_from_wdl(wdl, clock), False
                return rule50_status_from_probes(wdl, dtz, clock, cb.fen)
        board = chess.Board(cb.fen())
        return rule50_match_status_and_dtz_draw(
            board, tb, outcome_for_rule(board, self.draw_rule), max_pieces=max_pieces,
        )
