"""The board-era tables readers -- `uci/tb_root.py`, `uci/tb_screen.py` and
the tables' side of `uci/search.py` -- VERBATIM from 9906d3d (#1831 slice 7,
before slice 8 moved them onto `Position`), as the oracle
`test_uci_tables_on_position` compares the `Position` versions against. Not
production code: nothing imports this but that test. Only the imports, the
class names (``BoardEra`` prefix) and `BoardEraPrior`'s wrapper are new; the
C entry points and the shared module state are the production module's own.
"""
# ruff: noqa
# pyright: basic, reportAttributeAccessIssue=false, reportArgumentType=false, reportOptionalMemberAccess=false, reportUnusedImport=false, reportIncompatibleMethodOverride=false
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Collection, Sequence
from typing import Any

import chess
import numpy as np

from chess_anti_engine.mcts.gumbel import _policy_logits_to_full
from chess_anti_engine.moves import move_to_index
from chess_anti_engine.position import Position
from chess_anti_engine.tablebase import (
    _plain_dtz_key,
    _rule50_dtz_key,
    _wdl_adjusted_for_rule50,
    is_tb_eligible,
    rule50_leaf_status,
)
from chess_anti_engine.tb import _tb_ext
from chess_anti_engine.uci.search import (
    _TB_LOSS_CP,
    _TB_WIN_CP,
    SearchResult,
    _board_move_mate,
)
from chess_anti_engine.uci.tb_root import (
    PROBER_NAME,
    LoadedTables,
    RootTablebaseError,
    _collector,
    _current_generation,
)

_log = logging.getLogger(__name__)

THREAD_NAME = "tb-screen-board-era"

OrderFn = Callable[[chess.Board, Sequence[chess.Move]], "list[chess.Move] | None"]


# --- uci/tb_root.py ----------------------------------------------------------


def _claim_dtz(child: chess.Board, *, rule50: bool) -> int | None:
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


def hands_back_a_threefold(board: chess.Board, move: chess.Move) -> bool:
    """True when playing ``move`` from ``board`` completes a threefold, or lets
    the opponent complete one with a single reply (#1748). Only the KNOWN
    history counts (python-chess ``is_repetition`` walks the move stack back
    to the last irreversible move); a zeroing move can repeat nothing.

    The exact one-move condition under which a table win becomes a draw by
    repetition before our next move: a reached twofold alone is not one (it
    is re-checked before our next move). It looks one reply deep only.
    ``board`` is left as given."""
    child = board.copy()
    child.push(move)
    if child.halfmove_clock == 0:
        return False
    if child.is_repetition(3):
        return True
    for reply in list(child.legal_moves):
        child.push(reply)
        try:
            if child.is_repetition(3):
                return True
        finally:
            child.pop()
    return False


class BoardEraRootTablebase:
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

    def _root_dtz(self, board: chess.Board) -> int | None:
        """The root position's own stored DTZ from C, or None (no DTZ table
        covers it, or Fathom refuses the position). Read only for a losing
        root exactly on the 50-move edge
        (``tablebase._wdl_adjusted_for_rule50``)."""
        self._require_current()
        stats = _collector()
        if stats is not None:
            stats.root_dtz_calls += 1
        try:
            return _tb_ext.probe_dtz_fen(board.fen())
        except ValueError:
            return None

    def _dtz_by_move(self, board: chess.Board) -> dict[str, int] | None:
        self._require_current()
        self.root_probes += 1
        stats = _collector()
        if stats is not None:
            stats.root_probes += 1  # counted before the call: a raise still reports a line
        try:
            rows = _tb_ext.probe_root_fen(board.fen(), has_repeated=False, use_rule50=True)
        except ValueError as exc:
            # docs/tablebase_prober.md, wiring rule 1: an input the C prober
            # refuses (an illegal position or an impossible en-passant square a
            # GUI can still send) is "no TB" -- the search answers it.
            _log.debug("C root probe refused %s: %s", board.fen(), exc)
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

    def rule50_status(self, board: chess.Board) -> int | None:
        """``board``'s class from its side to move: +1 win, -1 loss, 2 draw,
        None unknown (not covered, refused, or exactly on the 50-move edge).
        One WDL look-up plus, for a decisive one at a positive clock, one DTZ
        (`tablebase.rule50_leaf_status`, the leaf's boundary); WDL only when
        `Syzygy50MoveRule` is off. Not the root mutex: the C probes take only
        the shared table lock, so this runs beside a root probe in flight (the
        give-up screen, `tb_screen`, #1795). Raises `RootTablebaseError` if
        the table set changed."""
        self._require_current()
        if not is_tb_eligible(board) or chess.popcount(board.occupied) > self.tables.largest:
            return None
        fen = board.fen()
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

            status = rule50_leaf_status(wdl, board.halfmove_clock, dtz)
        self._require_current()
        return status

    def could_answer(self, board: chess.Board) -> bool:
        """`move_dtz`'s position checks, without probing: the root is one the
        C entry would be asked about (no castling rights, not over, within
        the loaded tables' men). The search's bounded shortcut starts a
        helper only for such a root (#1789)."""
        return (is_tb_eligible(board) and not board.is_game_over(claim_draw=False)
                and chess.popcount(board.occupied) <= self.tables.largest)

    def move_dtz(self, board: chess.Board) -> list[tuple[chess.Move, int]] | None:
        """Every legal move with its DTZ from the mover's view, in python-chess
        legal-move order: ``tablebase._dtz_of_played_move`` per child, with the
        table distance from C. None when the root is not answerable (the same
        cases ``tablebase._select_dtz_move`` returns None for)."""
        if not is_tb_eligible(board):
            return None
        if board.is_game_over(claim_draw=False):
            return None
        if chess.popcount(board.occupied) > self.tables.largest:
            return None
        dtz_by_move = self._dtz_by_move(board)
        if dtz_by_move is None:
            return None
        legal = list(board.legal_moves)
        if len(legal) != len(dtz_by_move):
            _log.warning(
                "C root probe returned %d moves for %d legal moves at %s; no TB answer",
                len(dtz_by_move), len(legal), board.fen(),
            )
            return None
        out: list[tuple[chess.Move, int]] = []
        for move in legal:
            table_dtz = dtz_by_move.get(move.uci())
            if table_dtz is None:
                _log.warning("C root probe lacks legal move %s at %s; no TB answer",
                             move.uci(), board.fen())
                return None
            board.push(move)
            try:
                claimed = _claim_dtz(board, rule50=self.rule50)
            finally:
                board.pop()
            out.append((move, table_dtz if claimed is None else claimed))
        return out

    def pick(
        self, board: chess.Board, *, allowed: Collection[str] | None = None,
    ) -> tuple[chess.Move, int, bool] | None:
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
        moves = self.move_dtz(board)
        if moves is None:
            return None
        if allowed is not None:
            moves = [(move, dtz) for move, dtz in moves if move.uci() in allowed]
        halfmove = board.halfmove_clock
        ranked: list[tuple[tuple[int, int], int, chess.Move, int]] = []
        for order, (move, dtz) in enumerate(moves):
            key = _rule50_dtz_key(dtz, halfmove) if self.rule50 else _plain_dtz_key(dtz)
            ranked.append((key, order, move, dtz))
        if not ranked:
            return None
        # Best key first; equal keys keep legal-move order (first best wins).
        ranked.sort(key=lambda r: (tuple(-k for k in r[0]), r[1]))
        best_key, _, best_move, best_dtz = ranked[0]
        if best_key[0] <= 0 or not hands_back_a_threefold(board, best_move):
            return best_move, best_dtz, False
        for key, _, move, dtz in ranked[1:]:
            if key[0] != best_key[0]:
                break
            if not hands_back_a_threefold(board, move):
                return move, dtz, False
        return best_move, best_dtz, True  # every win hands back: still the best try

    def select(
        self, board: chess.Board, *, allowed: Collection[str] | None = None,
    ) -> tuple[chess.Move, int] | None:
        """:meth:`pick` without the hand-back flag: (move, its DTZ)."""
        picked = self.pick(board, allowed=allowed)
        return None if picked is None else picked[:2]

    def root_move(
        self, board: chess.Board, *, allowed: Collection[str] | None = None,
    ) -> tuple[chess.Move, int] | None:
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
        picked = self.pick(board, allowed=allowed)
        if picked is None:
            return None
        move, dtz, handed_back = picked
        if handed_back:
            return move, 0  # the opponent can claim a threefold next move (#1748)
        if not self.rule50:
            return move, (2 if dtz > 0 else -2 if dtz < 0 else 0)
        child = board.copy(stack=False)
        child.push(move)
        counter = 0 if child.halfmove_clock == 0 or child.is_checkmate() else board.halfmove_clock
        return move, _wdl_adjusted_for_rule50(
            dtz, counter, root_dtz=lambda: self._root_dtz(board))


# --- uci/tb_screen.py --------------------------------------------------------


def screen_key(board: chess.Board) -> tuple[str, tuple[str, ...]]:
    """What a screen is about: the position with its history (the threefold
    check of a keeping win reads it), as the shortcut's record key
    (`search._tb_root_key`) without `searchmoves` and ponder (the screen
    classes every legal move; its readers intersect) or the table epoch (an
    epoch bump drops the screen)."""
    return board.fen(), tuple(m.uci() for m in board.move_stack)


class BoardEraTbScreen:
    """One root's screen. Start with `start`; read `restrict`; `cancel` when
    the next root's shortcut begins (the helper ends after its current
    look-up, and publishes nothing more). ``key`` is `screen_key` of the
    root."""

    def __init__(self, board: chess.Board, tb_root: Any, order: OrderFn | None = None) -> None:
        self.board = board.copy()
        self.key = screen_key(board)
        self._tb_root = tb_root
        self._order = order
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self.done = threading.Event()
        self.root_status: int | None = None
        self.keeping: list[str] = []  # in the order they were found
        self.refuted: set[str] = set()
        self.started_at = time.monotonic()
        self.thread: threading.Thread | None = None

    def start(self) -> BoardEraTbScreen:
        thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)
        self.thread = thread
        thread.start()
        return self

    def cancel(self) -> None:
        # Under the publication lock: once this returns, the helper adds
        # nothing (it re-checks the flag under the same lock).
        with self._lock:
            self._cancel.set()

    def matches(self, board: chess.Board) -> bool:
        return screen_key(board) == self.key

    def _status(self, board: chess.Board) -> int | None:
        if board.is_checkmate():
            return -1
        if board.is_stalemate() or board.is_insufficient_material():
            return 2
        return self._tb_root.rule50_status(board)

    def _run(self) -> None:
        try:
            root = self._status(self.board)
            with self._lock:
                if self._cancel.is_set():
                    return
                self.root_status = root
            if root not in (1, 2):
                return
            remaining = list(self.board.legal_moves)
            ordered = False
            while remaining and not self._cancel.is_set():
                if not ordered and self._order is not None:
                    try:
                        by_prior = self._order(self.board, remaining)
                    except Exception:
                        by_prior = None
                    if by_prior:
                        remaining, ordered = list(by_prior), True
                move = remaining.pop(0)
                child = self.board.copy()
                child.push(move)
                status = self._status(child)
                if status is None:
                    continue
                keep = status == -1 if root == 1 else status != 1
                if keep and root == 1 and hands_back_a_threefold(self.board, move):
                    continue
                with self._lock:
                    if self._cancel.is_set():
                        return  # another root's shortcut began meanwhile
                    if keep:
                        self.keeping.append(move.uci())
                    else:
                        self.refuted.add(move.uci())
                if keep and ordered:
                    return  # the best-prior keeping move: nothing better to find
        except RootTablebaseError:
            return  # the table set changed: this screen knows nothing
        except Exception:
            _log.debug("tablebase screen failed", exc_info=True)
        finally:
            self.done.set()

    def restrict(self, board: chess.Board, legal: Sequence[str]) -> tuple[list[str], str]:
        """``(allowed, why)`` for ``board`` (must be the screened root):
        the moves an unsearched answer may play. The keeping moves when any is
        known (``why`` = ``keeping``); else the legal moves minus the refuted
        ones (``unrefuted``) while one remains; else ``legal`` unchanged
        (``none``)."""
        if not self.matches(board):
            return list(legal), "none"
        with self._lock:
            keeping = [m for m in self.keeping if m in legal]
            refuted = set(self.refuted)
        if keeping:
            return keeping, "keeping"
        rest = [m for m in legal if m not in refuted]
        if refuted and rest:
            return rest, "unrefuted"
        return list(legal), "none"

    def refuted_moves(self, board: chess.Board) -> frozenset[str]:
        """The moves from ``board`` (the screened root) known to drop its
        class; empty for any other board."""
        if not self.matches(board):
            return frozenset()
        with self._lock:
            return frozenset(self.refuted)

    def refutes(self, board: chess.Board, move: str) -> bool:
        """True when ``move`` from ``board`` (the screened root) is known to
        drop its class."""
        if not self.matches(board):
            return False
        with self._lock:
            return move in self.refuted

    def describe(self) -> str:
        with self._lock:
            return (f"root={self.root_status if self.root_status is not None else 'none'} "
                    f"keeping={len(self.keeping)} refuted={len(self.refuted)} "
                    f"done={int(self.done.is_set())} "
                    f"age_ms={(time.monotonic() - self.started_at) * 1000.0:.1f}")


# --- uci/search.py (the tables' side) ----------------------------------------


def _pychess_board(root: Position) -> chess.Board:
    """``root`` as a python-chess board for the root tablebase and its give-up
    screen (`tb_root`, `tb_screen`, which slice 8 of #1831 moves onto
    `Position`), with the history they read: the moves since the last zeroing
    one, from that position's FEN. Their repetition walks (python-chess
    ``is_repetition``) stop at an irreversible move, and every zeroing move is
    one, so the moves before it change no answer; their keys (`screen_key`)
    are only ever compared with keys of boards built here. Built only for a
    root those tables could answer (`SearchWorker._try_tb_shortcut`)."""
    moves = root.move_history()
    tail = moves[max(0, len(moves) - root.halfmove_clock):] if root.halfmove_clock else []
    start = root.copy()
    for _ in tail:
        start.pop()
    board = chess.Board(start.fen(en_passant="fen"))
    for uci in tail:
        board.push(chess.Move.from_uci(uci))
    return board


def _try_tb_root_bestmove(
    board: chess.Board, root: Position, tb_root: Any, *, include_ponder: bool,
    allowed: frozenset[str] | None = None,
) -> SearchResult | None:
    """Return a SearchResult built from the TB's DTZ-optimal move at root,
    or None if the position isn't TB-eligible (or the probe fails).

    ``board`` is ``root`` as `_pychess_board` builds it for the tables (slice
    8 moves them onto `Position`). The tables come from the C prober
    (``tb_root``); the move choice is ``tablebase.try_tb_root_move``'s.
    ``tb_root`` carries UCI ``Syzygy50MoveRule``; the engine builds it and the
    leaf probe from the same option, so the root shortcut and the leaves of
    one search follow one rule.
    """
    answer = tb_root.root_move(board, allowed=allowed)
    if answer is None:
        return None
    best, wdl_val = answer

  # tbhits of the shortcut's answer is the SearchResult's own `tbhits=1`
  # below (the root probe); no tree runs, so no leaf counter is involved.

    if wdl_val >= 2:
        score_cp = _TB_WIN_CP
    elif wdl_val <= -2:
        score_cp = _TB_LOSS_CP
    else:
        score_cp = 0  # draw (cursed/blessed too, unless Syzygy50MoveRule is off)

    ponder_uci = None
    if include_ponder:
        # Ponder move: after our best, what's the opponent's DTZ-optimal reply?
        # One more C root probe.
        board_after = board.copy(stack=False)
        board_after.push(best)
        ponder = tb_root.root_move(board_after)
        ponder_uci = ponder[0].uci() if ponder is not None else None

    return SearchResult(
        bestmove_uci=best.uci(),
        ponder_uci=ponder_uci,
        nodes=1,
        pv=(best.uci(),),
        score_cp=score_cp,
        tbhits=1,
        # Syzygy has no mate distances; the board gives the exact distance-1
        # cases (being mated next move most of all) at no table cost.
        score_mate=_board_move_mate(root, best.uci()),
    )


class BoardEraPrior:
    """`SearchWorker._prior_order` with the three fields it reads."""

    def __init__(self, root_pol_logits: Any, root_pol_key: Any, cfg: Any) -> None:
        self._root_pol_logits = root_pol_logits
        self._root_pol_key = root_pol_key
        self._cfg = cfg

    def _prior_order(self, board: chess.Board, moves: Sequence[chess.Move]) -> list[chess.Move] | None:
        """``moves`` by the cached root prior, best first, or None before the
        root eval of ``board`` is cached (the screen asks again later)."""
        logits = self._root_pol_logits
        if logits is None or self._root_pol_key != board.fen():
            return None
        row = np.asarray(
            _policy_logits_to_full(np.asarray(logits, dtype=np.float32), cfg=self._cfg),
            dtype=np.float32,
        ).reshape(-1)

        def prior(move: chess.Move) -> float:
            idx = int(move_to_index(move, board))
            return float(row[idx]) if 0 <= idx < row.size else -np.inf

        return sorted(moves, key=prior, reverse=True)
