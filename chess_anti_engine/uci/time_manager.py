"""Map ``go`` args to a budget the search worker can enforce.

Intentionally naive for v1: a single formula per clock type. Picking better
time-management heuristics (stability, ponder bonus, uncertainty-adaptive)
is a tuning exercise that should land after the engine plays at all.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

from .protocol import GoArgs

# Hard floor / ceiling guards on clock-derived deadlines. The floor never
# overrides the clock: a clocked deadline is also capped at what the clock
# allows (below), and a clock that leaves less than this floor is
# `clock_exhausted` (the engine answers at once, without a search).
_MIN_DEADLINE_MS = 20
# A clocked search's hard deadline sits at least this far before the remaining
# clock less MoveOverheadMs. That end point is where the deadline watchdog's
# last-moment answer goes out (`_WATCHDOG_LAST_MOMENT_MS`, 8 ms, before it), and
# a search answers up to one (small) chunk plus its result build after its
# deadline: ~8 ms on CPU for a 20 ms search. Without the slack a healthy search
# on a 60 ms clock lost the race to the watchdog and was answered unsearched.
_CLOCK_SEARCH_SLACK_MS = 25
# We never spend more than this fraction of remaining time on a single move,
# regardless of increment or movestogo claims.
_MAX_FRACTION_OF_REMAINING = 0.5
# Ceiling for the LAST move of a `movestogo` allotment, where a fresh allotment
# arrives immediately afterwards so there is nothing left to save for. Still
# below 1.0 so a GUI clock skew / pipe latency cannot flag us on the handover.
_LAST_MOVE_FRACTION_OF_REMAINING = 0.95
# Lc0-style allocation: divide the (reserved) base over an AGGRESSIVE estimate of
# the moves left, planning to deplete it by the hard middlegame, and rely on the
# visit-margin abort to bank most of that budget back on the many easy/booked
# moves — so in practice the clock lasts well past the nominal plan (no mid-search
# extension needed). `moves_left` is driven by PIECES rather than move number:
# material tracks phase + opening-book length robustly (a 10-move book leaves the
# board near its start, so it correctly reads as "early, long game ahead"), and it
# matches where this net is strong vs hard — booked 32->28, hardest middlegame down
# to ~16, then Syzygy takes over. Estimate ≈ (pieces - _ENDGAME_PIECES) * _MOVES_PER_PIECE.
_ENDGAME_PIECES = 12      # at/below this the game is ~decided by the endgame/TB; floor the estimate
_MOVES_PER_PIECE = 1.5    # planned moves remaining per piece above _ENDGAME_PIECES (32 pieces -> ~30)
# Floor on the moves estimate: never assume fewer than this many moves remain, so a
# long game can't dump the whole base into one move (the increment then carries it).
_MIN_MOVES_REMAINING = 8
# The same floor with NO increment (sudden death). Nothing refills the clock, so
# each move spends a fixed fraction of what is left and the clock decays
# geometrically over the endgame: at the 8-move floor (~6-9% of the clock per
# move) a 40-move endgame keeps ~3% of the clock it started with, and self-play
# at 10+0 reached 38 ms and 1 ms clocks. Endgames routinely run 30-60 moves;
# 20 keeps ~25% after 40 moves.
_MIN_MOVES_REMAINING_NO_INC = 20
# In sudden death (no increment, no `movestogo`, no explicit nodes / depth /
# mate bound), once the clock less MoveOverheadMs cannot pay for
# `_MIN_MOVES_REMAINING_NO_INC` more minimal searches (`minimal_search_cost_ms`),
# searching on would flag before those moves are played, so every move is
# answered at once (`clock_exhausted`) from the tree / previous search / root
# policy. Self-play at 10+0 drained the last 2 s at ~33 ms per minimal search and
# then flagged around move 150; an at-once answer costs ~1-7 ms. With an
# increment each search costs only what the increment does not pay back, and a
# `movestogo` refill caps how many searches the clock must fund
# (`_at_once_threshold_ms`).
_SUDDEN_DEATH_AT_ONCE_MOVES = _MIN_MOVES_REMAINING_NO_INC
# A minimal search: the `_MIN_DEADLINE_MS` deadline, then one smallest chunk
# (`MIN_SEARCH_CHUNK_SIMS` sims; its wall time from the engine's chunk-time
# model) and the per-search fixed cost (root eval, result build; ~8 ms on CPU)
# past it. Before any chunk is timed, `_MIN_DEADLINE_MS + _CLOCK_SEARCH_SLACK_MS`.
MIN_SEARCH_CHUNK_SIMS = 16
_MIN_SEARCH_FIXED_MS = 8.0


def unmeasured_min_chunk_ms() -> float:
    """The minimal chunk's wall time `minimal_search_cost_ms` assumes before
    any chunk is timed: its default price less the fixed per-search cost."""
    return float(_CLOCK_SEARCH_SLACK_MS) - _MIN_SEARCH_FIXED_MS


def minimal_search_cost_ms(min_chunk_ms: float | None) -> float:
    """Wall time of one minimal search, given the predicted wall time of one
    `MIN_SEARCH_CHUNK_SIMS`-sim chunk (None: not measured yet)."""
    if min_chunk_ms is None or min_chunk_ms <= 0.0:
        return float(_MIN_DEADLINE_MS + _CLOCK_SEARCH_SLACK_MS)
    return _MIN_DEADLINE_MS + float(min_chunk_ms) + _MIN_SEARCH_FIXED_MS
# Default upper cap on the moves estimate (a conservatism guard; the pieces formula
# tops out near 30, so this normally does not bind). Exposed as `moves_horizon`.
_DEFAULT_MOVES_REMAINING = 50
# Fixed divisor used ONLY by the `optimum_fraction <= 0` baseline path, which
# reproduces the pre-time-management allocation (no reserve, no pieces estimate) so
# an A/B gauntlet can compare old vs new on one binary. This is the old
# `_DEFAULT_MOVES_REMAINING`; the new path divides by the pieces-driven estimate.
_BASELINE_MOVES_REMAINING = 30
# Safety reserve carved off `remaining` before allocating, so the late game/endgame
# can't flag: max of a few increments and a few move-overheads, but never more than
# this fraction of remaining (keeps it sane at short TCs where the inc-multiple would
# otherwise exceed the whole clock). The increment refills it every move.
_RESERVE_INC_MULT = 10
_RESERVE_OVERHEAD_MULT = 80
_MAX_RESERVE_FRACTION = 0.3
# Fraction of the increment folded into each move's base budget (the rest is left to
# refill the clock — Lc0 spends only part of the increment up front).
_INCREMENT_SPEND_FRACTION = 0.5
# Soft target as a fraction of the hard budget for clock-based searches. The
# search aims to finish around here and stops early once the best move is
# stable, banking the rest; if the move is still changing it keeps going up to
# the hard `deadline_ms`. Because the soft stop only fires *before* the hard
# bound, it can never flag where the old (always-spend-the-budget) code did not.
# This is the main time-management tuning knob — sweep with arena validation.
# A value of 0 (or negative) is the documented OFF sentinel: no `optimum_ms` is
# set, the visit-margin abort is fully inert, and clock games spend the whole
# `deadline_ms` exactly like the pre-time-management build. That makes the
# baseline reachable on one binary so an A/B gauntlet can compare old vs new.
# Values are clamped to (0, 1]; 1.0 keeps the soft target at the hard deadline.
_OPTIMUM_FRACTION = 0.7
# `go mate N` with no other bound (no movetime / clock / nodes / depth, not
# infinite): UCI gives no stopping rule but "a mate was found", and an MCTS
# search may never prove one, so without a cap it searched forever and never
# answered. The search stops as soon as a mate in <= N is proven at the root,
# else at this cap. The same cap bounds a `go` whose only bound tokens could not
# be parsed (`go movetime abc`): the GUI asked for a bounded search.
GO_IMPLICIT_CAP_MS = 60_000
_BOUND_KEYWORDS = ("movetime", "wtime", "btime", "nodes", "depth", "mate")


@dataclass(frozen=True)
class SearchLimits:
    """Terminate the search as soon as ANY set bound is hit.

    ``None`` on every field means "infinite" — the search runs until an
    external ``stop`` / ``ponderhit`` arrives.
    """
    deadline_ms: int | None = None  # hard wall-clock budget in ms
    optimum_ms: int | None = None  # soft target; early-exit on a stable best move
    max_nodes: int | None = None  # total MCTS sims
    max_depth: int | None = None  # UCI depth: stop once the PV is this many plies
    infinite: bool = False
    ponder: bool = False  # no deadline until ponderhit
    searchmoves: tuple[str, ...] = ()
    # UCI `movetime`: an exact time budget. The engine asks the search for a
    # chunk-sized stop margin only then (never inferred from a missing
    # `optimum_ms`, which the time-management OFF arm also produces).
    fixed_time: bool = False
    # UCI `go mate N`: stop as soon as a mate in <= N moves is proven at the
    # root. Never set for ponder / infinite, which must run until stop.
    mate_moves: int | None = None
    # The deadline is GO_IMPLICIT_CAP_MS because the go named no usable bound.
    implicit_cap: bool = False
    # The side to move's clock, less MoveOverheadMs and `_CLOCK_SEARCH_SLACK_MS`,
    # leaves less than `_MIN_DEADLINE_MS`: there is no time to search. The
    # engine answers at once from what it already has (`deadline_ms` is that
    # remainder, possibly 0).
    clock_exhausted: bool = False

    def is_open_ended(self) -> bool:
        return self.infinite or self.ponder or (
            self.deadline_ms is None and self.max_nodes is None and self.max_depth is None
        )


def limits_from_go(
    args: GoArgs, *,
    side_to_move_is_white: bool,
    move_overhead_ms: int = 0,
    time_budget_scale: float = 1.0,
    optimum_fraction: float = _OPTIMUM_FRACTION,
    moves_horizon: int = _DEFAULT_MOVES_REMAINING,
    pieces: int = 32,
    min_chunk_ms: float | None = None,
) -> SearchLimits:
    """``min_chunk_ms``: the engine's predicted wall time of its smallest
    chunk (None before one is timed); it prices a minimal search for the
    sudden-death rule."""
    # Ponder is the current phase; infinite applies to the post-hit go args.
    if args.ponder:
  # Ponder still wants a fallback budget (for `ponderhit` latency bounds)
  # but until ponderhit flips it live, the search runs open-ended.
        return SearchLimits(
            ponder=True,
            max_nodes=args.nodes,
            max_depth=args.depth,
            searchmoves=tuple(args.searchmoves),
        )
    if args.infinite:
        return SearchLimits(infinite=True, searchmoves=tuple(args.searchmoves))

    deadline_ms: int | None = None
    implicit_cap = False
    # The latest hard deadline the clock allows (None: no clock).
    clock_cap_ms: int | None = None
    # Sudden death with too little clock left to keep searching (see above).
    sudden_death_low = False
    movetime_ms = args.movetime_ms
    is_movetime = movetime_ms is not None
    remaining, inc = _select_clock(args, side_to_move_is_white)
    if remaining is not None:
        # Also with `movetime`: a GUI that sends both must not see the
        # engine spend a movetime its clock does not have.
        clock_cap_ms = max(
            0, int(remaining) - max(0, int(move_overhead_ms)) - _CLOCK_SEARCH_SLACK_MS,
        )
    # The clock's own deadline for this move (None: no clock for the side to
    # move). With `movetime` too, the earlier of the two is used and the clock's
    # at-once rule applies: `go movetime 1000 wtime 500 movestogo 40` must not
    # spend 445 ms of a clock owed to 39 more moves.
    clock_deadline_ms: int | None = None
    if remaining is not None:
        inc_v = inc or 0
        sudden_death_low = (
            optimum_fraction > 0.0
            and args.nodes is None
            and args.depth is None
            and args.mate is None
            and int(remaining) - max(0, int(move_overhead_ms))
            < _at_once_threshold_ms(minimal_search_cost_ms(min_chunk_ms), inc_v, args.movestogo)
        )
        if optimum_fraction <= 0.0:
  # OFF sentinel: reproduce the pre-time-management allocation EXACTLY — fixed
  # divisor, full increment, NO reserve and NO pieces-driven split — so a baseline
  # binary is a true A/B against the old engine. Skipping only `optimum_ms` (below)
  # is not enough: the reserve + half-increment would still budget e.g. 2200ms vs
  # the old 4000ms at 30s+3s. A real `movestogo` from the GUI still wins.
            moves_left = (
                args.movestogo if args.movestogo and args.movestogo > 0
                else _BASELINE_MOVES_REMAINING
            )
  # The pre-change allocation scaled the whole budget by time_budget_scale too,
  # so honor it here — otherwise a sweep like optimum_fraction=0,scale=1.5 would
  # run the unscaled old budget and not test the no-abort engine at that spend.
            budget = time_budget_scale * (remaining / moves_left + inc_v)
        else:
  # Pieces-driven AGGRESSIVE allocation (a real `movestogo` from the GUI always
  # wins). Plan to spend the reserved base down by the hard middlegame; the
  # visit-margin abort banks most of it on easy moves, so the clock actually
  # lasts much longer (no extension mechanism needed). See the constants above.
            if args.movestogo and args.movestogo > 0:
                moves_left = args.movestogo
            else:
                est = round((max(0, int(pieces)) - _ENDGAME_PIECES) * _MOVES_PER_PIECE)
  # Clamp the horizon up to the floor first, so a small `--moves-horizon` (e.g. 1)
  # can't pull `moves_left` below `_MIN_MOVES_REMAINING` and dump the whole base
  # into one move; the floor is honored regardless of the horizon cap.
                floor = _MIN_MOVES_REMAINING if inc_v > 0 else _MIN_MOVES_REMAINING_NO_INC
                horizon = max(floor, int(moves_horizon))
                moves_left = min(horizon, max(floor, est))
  # Carve a safety reserve off the clock first so the endgame can't flag, capped
  # at a fraction of remaining so it stays sane at short TCs. The increment refills
  # it each move. Only part of the increment is spent up front (the rest rolls over).
            reserve = min(
                _MAX_RESERVE_FRACTION * remaining,
                max(_RESERVE_INC_MULT * inc_v, _RESERVE_OVERHEAD_MULT * move_overhead_ms),
            )
            usable = max(0.0, remaining - reserve)
  # time_budget_scale lets the engine schedule more time per move on the bet that
  # the visit-margin abort banks most of it back; the 50%-of-remaining ceiling
  # still caps any single move, so the clock cannot be flagged regardless of scale.
            budget = time_budget_scale * (
                usable / moves_left + _INCREMENT_SPEND_FRACTION * inc_v
            )
  # The ceiling exists to stop a LONG-HORIZON estimate from dumping the clock
  # into one move. `movestogo <= 1` is definitionally not that case: a fresh
  # allotment arrives right after this move, so halving the budget here threw
  # away half the thinking time on the most time-pressured move of a repeating
  # control. Raise the ceiling for the last move of an allotment; the reserve
  # and the move-overhead subtraction below still keep it off the flag.
  # `> 0` matters: `movestogo 0` is a GUI saying "no repeating control", and the
  # allocation above already ignores it in favour of the long-horizon pieces
  # estimate — exactly the case the ceiling is FOR.
  #
  # Gated on `optimum_fraction > 0` for two reasons. (1) Safety: what actually
  # keeps an un-interruptible GPU chunk off the flag is the batch-time clock
  # margin, and that is inert exactly when `optimum_ms is None`
  # (`search.py::_clock_time_margin_ms`) — so in the OFF-sentinel arm a 95%
  # ceiling spends 920 of a 1000 ms clock with neither the soft abort nor the
  # overrun guard behind it. (2) Contract: that branch promises to "reproduce
  # the pre-time-management allocation EXACTLY" so a baseline binary is a true
  # A/B; moving it at `movestogo=1` would silently make the baseline arm not the
  # old engine, which is the U4 defect over again.
        last_of_allotment = (
            optimum_fraction > 0.0
            and args.movestogo is not None
            and 0 < args.movestogo <= 1
        )
        ceiling = remaining * (
            _LAST_MOVE_FRACTION_OF_REMAINING if last_of_allotment
            else _MAX_FRACTION_OF_REMAINING
        )
        clock_deadline_ms = max(_MIN_DEADLINE_MS, int(min(budget, ceiling)))
    if movetime_ms is not None:
        deadline_ms = max(_MIN_DEADLINE_MS, int(movetime_ms))
        if clock_deadline_ms is not None:
            deadline_ms = min(deadline_ms, clock_deadline_ms)
    else:
        deadline_ms = clock_deadline_ms

  # Reserve time for UCI command + GUI overhead (bestmove emission, pipe
  # latency). Without this, engines lose on time in fast games.
    if deadline_ms is not None and move_overhead_ms > 0:
        deadline_ms = max(_MIN_DEADLINE_MS, deadline_ms - int(move_overhead_ms))
  # The floors above must never spend time the clock does not have: `go wtime 1`
  # was searched for the 20 ms floor and answered at ~21 ms. Cap at the clock
  # less MoveOverheadMs and the search slack; below the floor there is no time
  # to search at all and the engine answers at once (`clock_exhausted`).
    clock_exhausted = False
    if deadline_ms is not None and clock_cap_ms is not None:
        deadline_ms = min(deadline_ms, clock_cap_ms)
        clock_exhausted = deadline_ms < _MIN_DEADLINE_MS or sudden_death_low

    if deadline_ms is None and args.nodes is None and args.depth is None and (
        args.mate is not None
        or any(e.split()[0] in _BOUND_KEYWORDS for e in args.errors)
    ):
        deadline_ms = GO_IMPLICIT_CAP_MS
        implicit_cap = True

  # Soft target the visit-margin abort aims for. Only pure clock searches get
  # one: `movetime` is an explicit "search exactly this long" instruction, and
  # an explicit `nodes`/`depth` bound means the caller (a benchmark or GUI that
  # also keeps the clocks populated) wants a fixed-work search — the soft abort
  # must not stop it early before that bound is reached. Clock games target a
  # fraction of the hard budget and extend toward `deadline_ms` on unsettled
  # positions. The hard `deadline_ms` still applies as a safety bound in all
  # cases so the engine cannot flag.
  #
  # `optimum_fraction <= 0` is the OFF sentinel: leaving `optimum_ms` None makes
  # `_abort_ready` inert (it returns False with no optimum), so the search spends
  # the full `deadline_ms` — the pre-time-management baseline, reachable without
  # a separate binary. Otherwise clamp the fraction to (0, 1].
    optimum_ms: int | None = None
    if (
        deadline_ms is not None
        and not is_movetime
        and not implicit_cap  # a mate hunt must not bank on a settled best move
        and args.nodes is None
        and args.depth is None
        and optimum_fraction > 0.0
    ):
        frac = min(1.0, optimum_fraction)
        optimum_ms = min(deadline_ms, max(_MIN_DEADLINE_MS, int(deadline_ms * frac)))

    return SearchLimits(
        deadline_ms=deadline_ms,
        optimum_ms=optimum_ms,
        max_nodes=args.nodes,
        max_depth=args.depth,
        searchmoves=tuple(args.searchmoves),
        fixed_time=is_movetime,
        mate_moves=args.mate if args.mate is not None and args.mate > 0 else None,
        implicit_cap=implicit_cap,
        clock_exhausted=clock_exhausted,
    )


def _at_once_threshold_ms(search_cost_ms: float, inc_ms: int, movestogo: int | None) -> float:
    """The clock (less MoveOverheadMs) below which every move is answered at
    once: it must pay for one minimal search now, and for the searches it has
    to fund before anything refills it. That is `_SUDDEN_DEATH_AT_ONCE_MOVES`
    searches, or ``movestogo`` when the allotment refills sooner, each costing
    what the increment it earns does not pay back. Sudden death is the
    ``inc 0`` case. An increment at or above the search cost leaves only the
    one-search floor; before 2026-11-19 any increment or ``movestogo`` skipped
    the rule, so ``wtime 75 winc 10`` searched for 20 ms (a 68 ms minimal
    search on CPU) and ``wtime 500 movestogo 40`` searched 20 ms moves it
    could not pay for 40 of."""
    funded = _SUDDEN_DEATH_AT_ONCE_MOVES
    if movestogo is not None and movestogo > 0:
        funded = min(funded, int(movestogo))
    return max(search_cost_ms, funded * max(0.0, search_cost_ms - max(0, int(inc_ms))))


def fill_missing_own_clock(
    args: GoArgs, *, side_to_move_is_white: bool,
) -> tuple[GoArgs, str | None]:
    """``(args, note)``: a `go` that sends the OPPONENT's clock but not the
    side to move's, and no other bound, gets the side to move's clock as 0 ms;
    ``note`` says so (None: ``args`` unchanged).

    Without this, ``go wtime 5000 winc 100`` with Black to move named no bound
    for the search at all, ran open-ended, and never answered: a loss on time
    for a single dropped token. Stockfish reads the missing clock as 0 the same
    way, so the move is answered at once (`clock_exhausted`). A `go` with
    neither clock (``go winc 100 binc 100``) is left alone: UCI reads it, like
    a bare ``go``, as an untimed search that ends on ``stop``."""
    own, other = ("wtime", "btime") if side_to_move_is_white else ("btime", "wtime")
    own_ms = args.wtime_ms if side_to_move_is_white else args.btime_ms
    other_ms = args.btime_ms if side_to_move_is_white else args.wtime_ms
    if (own_ms is not None or other_ms is None or args.infinite
            or args.movetime_ms is not None or args.nodes is not None
            or args.depth is not None or args.mate is not None):
        return args, None
    filled = replace(args, **{f"{own}_ms": 0})
    side = "white" if side_to_move_is_white else "black"
    return filled, (
        f"go: no {own} for the side to move ({side}), only {other}; "
        f"treating {side}'s clock as 0 ms"
    )


def _select_clock(args: GoArgs, white: bool) -> tuple[int | None, int | None]:
    if white:
        return args.wtime_ms, args.winc_ms
    return args.btime_ms, args.binc_ms


class Deadline:
    """Monotonic-clock deadline tracker.

    ``remaining_ms`` is the basis for "should we stop?" checks between sim
    chunks. When ``deadline_ms`` is None the deadline is effectively infinite.
    """

    def __init__(
        self, deadline_ms: int | None, *, now: float | None = None,
        watchdog_at: float | None = None, stall_floor_s: float | None = None,
    ) -> None:
        self._start = now if now is not None else time.monotonic()
        self._deadline_s: float | None = (
            None if deadline_ms is None else self._start + deadline_ms / 1000.0
        )
        # The engine's deadline watchdog for this phase (#1763 GPU window 12),
        # when one is armed: its last moment (monotonic s) and the floor of its
        # stall limit (s). A clocked chunk's abandon handle cuts against the
        # watchdog's moment, not this deadline: the deadline is a soft target
        # the run loop already stops at between chunks.
        self.watchdog_at = watchdog_at
        self.stall_floor_s = stall_floor_s

    @property
    def start_s(self) -> float:
        """The monotonic moment the phase's clock started."""
        return self._start

    @property
    def deadline_at(self) -> float | None:
        """The deadline as a monotonic moment (s); None: no deadline."""
        return self._deadline_s

    def elapsed_ms(self, *, now: float | None = None) -> int:
        t = now if now is not None else time.monotonic()
        return int((t - self._start) * 1000.0)

    def remaining_ms(self, *, now: float | None = None) -> int | None:
        if self._deadline_s is None:
            return None
        t = now if now is not None else time.monotonic()
        return max(0, int((self._deadline_s - t) * 1000.0))

    def expired(self, *, now: float | None = None) -> bool:
        if self._deadline_s is None:
            return False
        t = now if now is not None else time.monotonic()
        return t >= self._deadline_s
