"""The give-up screen: which root moves keep a tablebase root's class (#1795).

When the search's bounded root shortcut gives up on a cold table (#1789), the
root probe keeps running and a watchdog answer may come before it returns. The
acceptance cell on #1795 (C1, ``4kB2/8/2K1P3/8/2Bb4/8/8/8 w - - 2 78``, a 6-man
win) measured that probe at 44-52 ms from start against a watchdog at 42 ms of
a ``go movetime 50``: the answer came from the root policy, whose top move
(``e6e7``) draws, three times out of three. No wait inside the budget can hold
both the class and the movetime there: the probe returned past 50 ms once.

The screen runs beside the probe instead, on its own helper: the root's class
(one WDL look-up, one DTZ at a positive clock), then its children one at a time,
the net's prior order once the root eval is cached. Each look-up takes only the
C extension's shared table lock, never the root mutex, so it is not queued
behind the probe it shadows; it reads the table pages that probe is faulting in.
The unsearched answers (`Engine._unsearched_move`) then never play a move the
screen refutes, and play the best-prior move it has shown to keep the class
when the root-policy fallback would otherwise answer.

A move is ``keeping`` when its child, from the opponent's side, is a loss (the
root is a win) or not a win (the root is a draw), on the leaf's rule-50
boundary (`RootTablebase.rule50_status`), and, for a win, does not hand back a
threefold (`hands_back_a_threefold`). ``refuted`` when its child's class is
known and worse. Unknown children are neither. A losing or unknown root is not
screened (no move can drop it, or nothing is known).

The screen reads the engine's `Position` (#1831 slice 8): it is handed a
copy of the root, which only its helper then touches, and keeps python-chess's
legal-move order (`legal_in_generation_order`) for the moves it screens before
the prior is known, so the keeping move it finds first is the one it found
before.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence

from chess_anti_engine.position import Position
from chess_anti_engine.uci.tb_root import (
    RootTablebase,
    RootTablebaseError,
    hands_back_a_threefold,
    history_since_zeroing,
    legal_in_generation_order,
)

_log = logging.getLogger(__name__)

THREAD_NAME = "tb-screen"

# Prior order for the moves (UCI) still to screen (None: not known yet).
OrderFn = Callable[[Position, Sequence[str]], "list[str] | None"]


def screen_key(root: Position) -> tuple[str, tuple[str, ...]]:
    """What a screen is about: the position with the history its threefold
    check of a keeping win can read -- the moves since the last zeroing one
    (`history_since_zeroing`), the board the tables were handed before
    #1831 slice 8 held no other -- as the shortcut's record key
    (`search._tb_root_key`) without `searchmoves` and ponder (the screen
    classes every legal move; its readers intersect) or the table epoch (an
    epoch bump drops the screen)."""
    return root.fen(), history_since_zeroing(root)


class TbScreen:
    """One root's screen. Start with `start`; read `restrict`; `cancel` when
    the next root's shortcut begins (the helper ends after its current
    look-up, and publishes nothing more). ``key`` is `screen_key` of the
    root."""

    def __init__(self, root: Position, tb_root: RootTablebase, order: OrderFn | None = None) -> None:
        # The helper's own copy: a `Position` fills its move tables lazily,
        # so no other thread may touch the one it reads.
        self.root = root.copy()
        self.key = screen_key(root)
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

    def start(self) -> TbScreen:
        thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)
        self.thread = thread
        thread.start()
        return self

    def cancel(self) -> None:
        # Under the publication lock: once this returns, the helper adds
        # nothing (it re-checks the flag under the same lock).
        with self._lock:
            self._cancel.set()

    def matches(self, root: Position) -> bool:
        return screen_key(root) == self.key

    def _status(self, position: Position) -> int | None:
        if position.is_checkmate():
            return -1
        if position.is_stalemate() or position.is_insufficient_material():
            return 2
        return self._tb_root.rule50_status(position)

    def _run(self) -> None:
        try:
            root = self._status(self.root)
            with self._lock:
                if self._cancel.is_set():
                    return
                self.root_status = root
            if root not in (1, 2):
                return
            remaining = legal_in_generation_order(self.root)
            ordered = False
            while remaining and not self._cancel.is_set():
                if not ordered and self._order is not None:
                    try:
                        by_prior = self._order(self.root, remaining)
                    except Exception:
                        by_prior = None
                    if by_prior:
                        remaining, ordered = list(by_prior), True
                move = remaining.pop(0)
                child = self.root.copy()
                child.push(move)
                status = self._status(child)
                if status is None:
                    continue
                keep = status == -1 if root == 1 else status != 1
                if keep and root == 1 and hands_back_a_threefold(self.root, move):
                    continue
                with self._lock:
                    if self._cancel.is_set():
                        return  # another root's shortcut began meanwhile
                    if keep:
                        self.keeping.append(move)
                    else:
                        self.refuted.add(move)
                if keep and ordered:
                    return  # the best-prior keeping move: nothing better to find
        except RootTablebaseError:
            return  # the table set changed: this screen knows nothing
        except Exception:
            _log.debug("tablebase screen failed", exc_info=True)
        finally:
            self.done.set()

    def restrict(self, root: Position, legal: Sequence[str]) -> tuple[list[str], str]:
        """``(allowed, why)`` for ``root`` (must be the screened root):
        the moves an unsearched answer may play. The keeping moves when any is
        known (``why`` = ``keeping``); else the legal moves minus the refuted
        ones (``unrefuted``) while one remains; else ``legal`` unchanged
        (``none``)."""
        if not self.matches(root):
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

    def refuted_moves(self, root: Position) -> frozenset[str]:
        """The moves from ``root`` (the screened root) known to drop its
        class; empty for any other position."""
        if not self.matches(root):
            return frozenset()
        with self._lock:
            return frozenset(self.refuted)

    def refutes(self, root: Position, move: str) -> bool:
        """True when ``move`` from ``root`` (the screened root) is known to
        drop its class."""
        if not self.matches(root):
            return False
        with self._lock:
            return move in self.refuted

    def describe(self) -> str:
        with self._lock:
            return (f"root={self.root_status if self.root_status is not None else 'none'} "
                    f"keeping={len(self.keeping)} refuted={len(self.refuted)} "
                    f"done={int(self.done.is_set())} "
                    f"age_ms={(time.monotonic() - self.started_at) * 1000.0:.1f}")
