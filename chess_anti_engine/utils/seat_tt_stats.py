"""Transposition-table counters attributed to the arena seat whose search moved them.

``_mcts_tree.tt_stats()`` returns PROCESS-cumulative counters (``probe_hits``,
``reuse``, ``reject``, ``context_reject``). Both seats of an arena process share
them, so the process total cannot say which seat reused a donor. The arena
searches its seats one after the other -- one ``pick_moves_for_boards`` call per
seat per step, in one thread -- so the counter delta across one call belongs to
that call's seat. ``SeatTTStats`` sums those deltas per seat, with the number of
boards each seat searched (the record
``docs/experiments/2026-12-01-repetition-draw-in-tree-strength-check.md``,
reading R2d).

Read-only by construction, so banking cannot change a move:

* ``tt_stats()`` is called without ``reset``; the counters are never cleared,
  because another reader (``gumbel_c._report_guard_health``) shares them;
* nothing here draws from an RNG or touches the search configuration;
* the wrapped call receives exactly the arguments it was given, and its return
  value is passed back unchanged.

``cost_record`` adds what each seat's searches cost: wall seconds inside its calls
and, where a source is given, the evaluator calls and live rows
(``gumbel_c.forward_counts``). It is a separate record, so ``as_record`` keeps
its shape.

``counters`` is null, never zero, where these counters cannot see a seat's
search: on a build without ``tt_stats()``, and for a seat marked
``without_counters`` because it searches on the Python path (``--volatility-*``),
which has no transposition table. All-zero counters therefore mean the counters
were read around every one of the seat's calls and did not move.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

SEATS = ("candidate", "reference")

CounterReader = Callable[[], Mapping[str, int]]
ForwardReader = Callable[[], tuple[int, int]]


def counter_delta(before: Mapping[str, int], after: Mapping[str, int]) -> dict[str, int]:
    """Do not reset shared counters or turn a reset into plausible evidence."""
    if before.keys() != after.keys():
        raise RuntimeError("TT counter schema changed during search")
    delta = {key: after[key] - value for key, value in before.items()}
    if any(value < 0 for value in delta.values()):
        raise RuntimeError("TT counters decreased; another caller reset them")
    return delta


def native_tt_reader() -> CounterReader | None:
    """The compiled ``_mcts_tree.tt_stats``, or None where the C extension lacks it.

    Production search refuses such a build (``ext_check.refuse_fallback``). The
    record then says null for both seats, not zero.
    """
    try:
        from chess_anti_engine.mcts._mcts_tree import tt_stats
    except ImportError:
        return None
    return tt_stats


class SeatTTStats:
    """Per-seat sums of ``tt_stats()`` deltas across each seat's search calls."""

    def __init__(self, read: CounterReader | None, forwards: ForwardReader | None = None) -> None:
        self._read = read
        self._forwards = forwards
        self._seconds: dict[str, float] = dict.fromkeys(SEATS, 0.0)
        self._evals: dict[str, list[int]] = {seat: [0, 0] for seat in SEATS}
        # Keyed by str like ``_counters``: ``seat`` arrives as a str and
        # ``_check_seat`` is what holds it to SEATS, at run time.
        self._calls: dict[str, int] = dict.fromkeys(SEATS, 0)
        self._boards: dict[str, int] = dict.fromkeys(SEATS, 0)
        self._counters: dict[str, dict[str, int]] = {seat: {} for seat in SEATS}
        self._uncounted: set[str] = set()

    @classmethod
    def from_native(cls) -> SeatTTStats:
        from chess_anti_engine.mcts.gumbel_c import forward_counts

        return cls(native_tt_reader(), forward_counts)

    @staticmethod
    def _check_seat(seat: str) -> None:
        if seat not in SEATS:
            raise ValueError(f"seat must be one of {SEATS}, got {seat!r}")

    def without_counters(self, seat: str) -> None:
        """Mark ``seat`` as searching where ``tt_stats()`` cannot see: its ``counters`` become null.

        For a seat on the Python search, which has no transposition table, the
        native counters would stay at zero and read as "zero reuse". Its calls
        and searched moves are still counted; the counters are no longer read
        around them.
        """
        self._check_seat(seat)
        self._uncounted.add(seat)

    def _snapshot(self) -> dict[str, int] | None:
        if self._read is None:
            return None
        return {str(k): int(v) for k, v in dict(self._read()).items()}

    def call(self, seat: str, fn: Callable[..., Any], model: Any, sub_boards: list[Any],
             /, **kwargs: Any) -> Any:
        """Run ``fn(model, sub_boards, **kwargs)`` for ``seat`` and bank its counter delta.

        A searched move is one board in ``sub_boards``, counted whatever the
        search did with it (a root terminal or tablebase shortcut included).
        """
        self._check_seat(seat)
        counted = seat not in self._uncounted
        before = self._snapshot() if counted else None
        evals = self._forwards() if self._forwards is not None else None
        start = time.perf_counter()
        out = fn(model, sub_boards, **kwargs)
        self._seconds[seat] += time.perf_counter() - start
        if self._forwards is not None and evals is not None:
            for i, now in enumerate(self._forwards()):
                self._evals[seat][i] += now - evals[i]
        after = self._snapshot() if counted else None
        if before is not None and after is not None:
            totals = self._counters[seat]
            for key, value in counter_delta(before, after).items():
                totals[key] = totals.get(key, 0) + value
        self._calls[seat] += 1
        self._boards[seat] += len(sub_boards)
        return out

    def as_record(self) -> dict[str, Any]:
        """The result-row field: per seat, its calls, searched moves and counter sums.

        ``counters`` is null when no counter source sees the seat (a build without
        ``tt_stats()``, or a seat marked ``without_counters``), never zeros that
        would read as "zero reuse". A seat with no search call has ``{}``.
        """
        return {
            "source": "_mcts_tree.tt_stats() delta across each seat's pick_moves_for_boards call",
            "scope": "this process",
            **{
                seat: {
                    "search_calls": self._calls[seat],
                    "searched_moves": self._boards[seat],
                    "counters": (None if self._read is None or seat in self._uncounted
                                 else dict(sorted(self._counters[seat].items()))),
                }
                for seat in SEATS
            },
        }

    def cost_record(self) -> dict[str, Any]:
        """The result-row field: per seat, its searched moves and what they cost in this process.

        ``search_seconds`` is wall time inside the seat's search calls, tree work and
        tablebase probes included. ``forwards`` / ``rows`` are null without a source.
        """
        return {
            seat: {
                "searched_moves": self._boards[seat],
                "search_seconds": round(self._seconds[seat], 3),
                "forwards": None if self._forwards is None else self._evals[seat][0],
                "rows": None if self._forwards is None else self._evals[seat][1],
            }
            for seat in SEATS
        }
