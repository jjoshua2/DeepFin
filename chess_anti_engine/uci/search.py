"""Chunked MCTS search worker.

Runs ``run_gumbel_root_many_c`` in small sim-chunks so we can check a stop
event between calls. Threads ``tree`` + ``root_node_ids`` across chunks so
each chunk continues the previous tree rather than starting over.

The worker is deliberately oblivious to UCI time control and ponder protocol;
``Engine`` wraps it with the cooperation protocol. This keeps search pure
and makes the v2 multi-GPU swap a local change.
"""
from __future__ import annotations

import dataclasses
import itertools
import statistics
import threading
from dataclasses import dataclass
import collections
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np

from chess_anti_engine.async_safety import note_cleanup
from chess_anti_engine.bounded_stderr import stderr_line
from chess_anti_engine.encoding import input_plane_count
from chess_anti_engine.encoding.cboard_encode import CBoard, encode_cboard
from chess_anti_engine.encoding.lc0 import uses_lc0_root_history
from chess_anti_engine.inference import BatchEvaluator
from chess_anti_engine.mcts import _mcts_tree as _mcts_tree_ext
from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.mcts.headroom import MAX_NODES_PER_SIM
from chess_anti_engine.mcts.gumbel import (
    PLAY_SEARCH_TARGET_BATCH,
    PLAY_SEARCH_VLOSS_WEIGHT,
    REPETITION_DRAW_IN_TREE_TWOFOLD,
    GumbelConfig,
    _policy_logits_to_full,
    repetition_rule_code,
)
from chess_anti_engine.mcts.gumbel_c import (
    _REQUIRED_MCTS_ABI,
    _ROOT_SUPPORT_EQUAL,
    _ROOT_SUPPORT_MISSING_ACTION,
    _classify_expanded_root_support,
    SolvedRootWitnessUnavailable,
    _SOLVED_ROOT_TB_CHECK_LIMIT,
    run_gumbel_root_many_c,
)
from chess_anti_engine.mcts.search_options import MAX_CHUNK_SIMS, SEARCH_OPTIONS, SearchValue
from chess_anti_engine.mcts.root_tactics import (
    forced_draw_actions_cboard,
    immediate_terminal_cboard_policy_or_draws,
)
from chess_anti_engine.mcts.puct import _value_scalar_from_wdl_logits
from chess_anti_engine.mcts.puct_vl import PucvChunker, PucvCounts
from .multi_gpu_pucv_pool import ALL_DEVICES_FAILED as MULTI_GPU_ALL_DEVICES_FAILED
from .multi_gpu_pucv_pool import (
    MultiGpuPucvConfig,
    MultiGpuPucvPool,
    MultiGpuPucvStats,
    MultiGpuPucvWorkerStats,
)
from .root_parallel_gumbel import (
    RootParallelGumbelConfig,
    RootParallelGumbelPool,
    RootParallelGumbelStats,
    RPGDeviceFailure,
    resolve_rpg_schedule_knobs,
)
from .device_guard import (
    DeviceCallRunner,
    DeviceStalled,
    GuardedPrimaryEvaluator,
    PoolRowsEvaluator,
    find_degrade_source,
    idle_survivor_threshold_s,
)
from chess_anti_engine.position import (
    IllegalMoveError, MalformedMoveError, Position, PositionError, from_fen, startpos,
)

from .protocol import uci_debug_enabled
from .score import q_to_cp
from .tb_leaf import CLeafProbe
from .tb_probe_gate import TbProbeGate
from .tb_screen import TbScreen
from .tb_root import (
    RootProbeStats,
    RootTablebase,
    RootTablebaseError,
    collecting_root_probe_stats,
    men as _men,  # the engine's one piece count
    tables_root,
)
from .time_manager import MIN_SEARCH_CHUNK_SIMS, Deadline, unmeasured_min_chunk_ms
from . import wedge
import contextlib
import logging as _logging
import time

_log = _logging.getLogger(__name__)

if TYPE_CHECKING:
    # Only the shim's annotation names python-chess (#1831 slice 8): the
    # search imports none of it to answer a root.
    import chess


_ADVANCE_ROOT_MISMATCH_WARNED = [False]


def _warn_advance_root_mismatch(tree_fen: str | None, root_fen: str) -> None:
    """Log, once per process, that `advance_root` was handed a root that is
    not the tree's."""
    if _ADVANCE_ROOT_MISMATCH_WARNED[0]:
        return
    _ADVANCE_ROOT_MISMATCH_WARNED[0] = True
    _log.warning("advance_root: root %r is not the tree's root %r; resetting the tree "
                 "(further mismatches are not logged)", root_fen, tree_fen)


def _as_position(root: Position | chess.Board) -> Position:
    """The search root as the engine's `Position` (#1831 slice 7: every root
    reader works on one). The engine hands one; a python-chess board (scripts,
    tools, the tests that predate the slice) is replayed onto one -- its root
    FEN, then every move of its stack -- so it keeps the history the
    repetition rules and the encoder's history planes read.

    A null move in the stack is refused by name: `Position` has none, and
    replaying from the board after it would silently drop the history before
    it (the repetitions and history planes the search reads)."""
    if isinstance(root, Position):
        return root
    for ply, move in enumerate(root.move_stack, start=1):
        if not move:
            raise ValueError(
                f"the board's move stack holds a null move at ply {ply}; the "
                "search root has no null move -- pass a board without one"
            )
    position = from_fen(root.root().fen(en_passant="fen"))
    for move in root.move_stack:
        position.push(move.uci())
    return position


def _legal_uci(root: Position, action: int) -> str | None:
    """The UCI string of root ``action`` when it is a legal move, else None."""
    try:
        return root.uci(int(action))
    except (MalformedMoveError, IllegalMoveError, PositionError):
        return None


def _after(root: Position, action: int | str, *, history: bool = False) -> Position | None:
    """``root`` after the legal move ``action`` (an action id or UCI), on a
    copy -- without the history unless ``history`` (only the repetition rules
    read it) -- or None when the move is not legal there."""
    after = root.copy(history=history)
    try:
        after.push(action)
    except (MalformedMoveError, IllegalMoveError, PositionError):
        return None
    return after


# _REQUIRED_MCTS_ABI is imported from gumbel_c (canonical owner of the C-path ABI
# contract), so the SearchWorker construction guard and the run_gumbel_root_many_c
# entry guard agree on one value. `_classify_expanded_root_support` and its two
# verdicts come from the same module for the same reason: the pool-side root
# guard below must decide "does this expanded root's child set match the support
# I am about to search?" by the SAME predicate the C Gumbel path uses, or the two
# can disagree about a root they both look at.

# Saturated cp for TB-decisive positions. Matches what the NN-backed path
# naturally emits when Q is pinned to ±1 by the SyzygyProbe's wdl override,
# so the two code paths report consistently.
_TB_WIN_CP = 41890
# The part of a go's deadline the root tablebase shortcut leaves to the search
# when its probe is slow (#1789): about a minimal chunk on the RTX 5090 (16
# sims, ~4 ms) plus the time manager's fixed 8 ms per search. A cold 6-man
# probe took 33-42+ ms against a 20 ms deadline; warm, ~4.5 ms.
_TB_SHORTCUT_RESERVE_MS = 12.0
# With a measured price (`fastest_min_chunk_ms`, #1791) the reserve is that
# price plus the same fixed finish the queued-go gate adds: 12 ms on the 5090
# (4 + 8), more on a slower host. Unlike the gate it is not capped: a high
# price only shrinks the wait toward its floor (half of what is left), it
# never skips the probe, so a stale-high price cannot latch anything.
_TB_SHORTCUT_FINISH_MS = 8.0
_TB_LOSS_CP = -41890


# Keep chunks small enough that a ``stop`` arriving mid-search is answered
# within ~50 ms on a warm GPU, but large enough that per-call overhead is
# amortized. 32 sims/chunk works well as a starting point.
_DEFAULT_CHUNK_SIMS = 32

# Info-line emission cadence. 1 Hz matches Lc0/Stockfish real-world behavior
# and avoids flooding terminal GUIs (cutechess-cli, engine logs) — at
# MultiPV=N this expands to N lines per tick, so 2Hz × MultiPV 5 = 10 lines/s
# gets noisy fast. PV extraction (tree walks) runs only on the tick.
_INFO_EMIT_INTERVAL_MS = 1000

# First-chunk size for a time-managed search of a forced root (one legal or
# `searchmoves` move); the visit-margin abort banks the move after that chunk.
# Only the pool / PUCT paths simulate a forced root at all (the classic Gumbel
# path returns the sole action without a simulation); this keeps them from
# spending a full `chunk_sims` chunk on a decided move. `run` emits the info
# line (score from the root evaluation / the visited child, pv = the move).
_FORCED_ROOT_CHUNK_SIMS = 64
# The default advertised for `LeafGather` / `--walker-gather`. Both are
# accepted for existing configs and have no effect: they sized the per-walker
# batch of the walker pool, which is deleted (#1786).
DEFAULT_LEAF_GATHER = 1
# `go mate N` on a forced root (one legal / `searchmoves` move): simulations
# spent looking for a mate for the mover behind the forced move, per mate move
# asked, before answering (`run`'s "mate_forced_root" stop). The move itself is
# decided; this only bounds the mate search behind it. A proven child ends the
# search sooner.
_FORCED_ROOT_MATE_SIMS_PER_MOVE = 4096
# Back-off after a chunk that completed no simulation (see `run`).
_IDLE_CHUNK_WAIT_S = 0.01
# A root-parallel Gumbel pool retired for a STALL is re-admitted at a later
# ``go`` once its stuck step came back (``_readmit_rpg_if_recovered``), at most
# this many times a session: a device that keeps stalling then stays out.
_RPG_STALL_READMIT_LIMIT = 3

# --- shared-tree concurrency: pre-grow to avoid mid-chunk realloc ------------
# The multi-GPU pucv / root-parallel pools mutate one MCTSTree from N threads. The C
# extension reads node/child arrays lock-free during descent, and `_mcts_tree.c`
# documents that a `tree_grow_*` realloc mid-descent can hand a concurrent
# reader a stale (freed) base pointer — a use-after-free. Its contract: callers
# "MUST call MCTSTree.reserve(max_nodes) upfront so no realloc fires during
# concurrent descent." A real-game search has no node cap (it runs to the time
# deadline), so node_count climbs past any fixed reserve and the arena reallocs
# mid-chunk. We instead reserve just-in-time *between* chunks — a quiescent
# point where the pool has joined its barrier and no worker is descending —
# sized to the next chunk's worst-case growth. reserve() grows via the same
# internal growth the mid-chunk realloc would have used, so node_cap /
# footprint_bytes() (and thus the Hash cap and advance_root reuse decision) are
# unchanged: we only move the realloc to a safe point.
#
# Worst-case nodes a single concurrent sim adds to the arena, so a chunk of S
# sims adds at most S * _TREE_MAX_LEAF_BRANCHING nodes (and the same number of
# child edges, since #edges == #nodes-1 in a tree). Two contributions:
#   - the leaf expansion eagerly creates one child per legal move, up to
#     _MAX_LEGAL_MOVES (the absolute maximum in any chess position); plus
#   - a descent through the C extension's `walker_descend_puct` (no Python
#     caller since the walker pool was deleted, #1786) first runs
#     try_forced_collapse for up to _FORCED_COLLAPSE_DEPTH plies, each expanding
#     one forced single-child node (the pools' batch_descend_puct omits forced
#     collapse, so only the leaf expansion applies there). Kept in the bound.
# 256 covers the worst case (218 + 16 = 234) with margin.
_MAX_LEGAL_MOVES = 218
_FORCED_COLLAPSE_DEPTH = 16  # try_forced_collapse depth cap in walker_descend_puct
_TREE_MAX_LEAF_BRANCHING = MAX_NODES_PER_SIM  # the pools reserve the same bound
# Hash-capped arena growth: one node-array growth adds at most
# min(Hash/64, 32 MiB) of node slots (MCTSTree.set_growth_step). The `tree_bytes`
# stop reserves the previous chunk's growth, so the tree FOOTPRINT ends within
# one growth step of Hash (measured: 1032.5 MB at Hash 1024, 259 MB at 256).
# Process RSS is higher than the footprint by memory Hash does not cover:
# per-search scratch (encode buffers, evaluator tensors, ~60 MB), the eval
# cache (EvalCacheEntries), and glibc heap slack from tree-array reallocs
# (measured RSS - footprint: ~+120 MB at Hash 64-1024 on CPU; malloc_trim
# returns all but ~20-30 MB of it, so it is slack, not live tree). Operators
# should provision about Hash + 150 MB + the eval cache. _TREE_NODE_BYTES
# mirrors TREE_NODE_BYTES in _mcts_tree.c (pinned by a test against
# memory_stats()["node_bytes"]).
_TREE_GROWTH_STEP_DIV = 64
_TREE_NODE_BYTES = 51
_MIN_TREE_GROWTH_STEP_NODES = 4096
# ... and at most 32 MiB of node slots: growth zero-fills the new slots inside
# an un-interruptible chunk, measured at ~1 GB/s (16 MiB 8 ms, 32 MiB 20-46 ms,
# 64 MiB 33-53 ms, 1 GiB ~960 ms per step), so an uncapped Hash/64 step at a
# 64 GB Hash stalled the search ~1 s in a chunk the batch-time margin never saw.
_MAX_TREE_GROWTH_STEP_BYTES = 32 * 1024 * 1024
# Node and child ids are int32. Stop (reason "tree_ids") while this many slots
# remain, which covers one worst-case chunk of any path (2^25 nodes = 131k sims
# x 256) — the C pools refuse to grow past INT32_MAX - 1.
_TREE_ID_HEADROOM = 1 << 25
_TREE_NODE_ID_LIMIT = (1 << 31) - 1 - _TREE_ID_HEADROOM
assert MAX_CHUNK_SIMS * _TREE_MAX_LEAF_BRANCHING <= _TREE_ID_HEADROOM
# Deferred reuse decision (see `_resolve_pending_compaction`). Measured
# `compact_to_subtree` cost on CPU: 86-142 ms/GiB of arena (keep 8%-100%),
# up to ~300 ms/GiB in the independent review's runs; the estimate uses a
# conservative 400 ms/GiB.
_COMPACTION_MS_PER_GIB = 400.0
# With a move budget and a measured growth rate, keep / compact / rebuild is
# chosen by projected effective search time (see the resolver). Without a rate
# (the previous search ran fewer than `_REUSE_RATE_MIN_VISITS` visits) the
# fallback is: compact if the estimate fits in 5% of the budget, else keep the
# tree uncompacted below 3/4 of Hash and rebuild above that.
_REUSE_RATE_MIN_VISITS = 1024
_COMPACTION_BUDGET_FRACTION = 0.05
_KEEP_UNCOMPACTED_FRACTION = 0.75
# Ponder (before ponderhit) and `go infinite`: `stop` / `ponderhit` cannot
# interrupt the C compaction, so a ponder miss would delay `bestmove` — and the
# next `go`'s clock — by the whole compaction. Compact only while the estimate
# is at most this; otherwise use the band fallback above. (`go nodes` / `go
# depth` have no clock and are not capped; see the resolver.)
_STOP_SENSITIVE_COMPACTION_MAX_MS = 250.0
# Compaction allocates the new child arrays (2 x int32 per kept child) and a
# CBoard owner map (int32 per cached board) before freeing the old ones, so
# RSS peaks at footprint + that transient. Compaction is not chosen when the
# peak would exceed Hash by more than this (the transient is ~13% of the kept
# footprint on the shared-tree paths, ~2 GB at a 16 GB keep-all, so an unchecked
# compaction near the cap would break the "Hash + ~150 MB" provisioning rule).
_COMPACTION_TRANSIENT_MARGIN_BYTES = 32 * 1024 * 1024
assert _TREE_MAX_LEAF_BRANCHING >= _MAX_LEGAL_MOVES + _FORCED_COLLAPSE_DEPTH

# Visit-margin early abort (Lc0 "smart pruning"). Once past the optimum budget
# the search stops as soon as the move it would play has any visit lead; before
# the optimum it can also stop early if that lead is large enough that the
# runner-up cannot overtake it within the remaining optimum budget. The default
# factor 1.0 is the (approximately) provable bound — the runner-up would need
# *every* remaining sim to catch up; factor < 1.0 is the aggressive Lc0-style
# bet that it won't, banking more time for harder moves. The move whose lead is
# measured is the one final selection emits (Gumbel survivor or visit leader),
# so on the Gumbel production path the abort tracks the played move.
_DEFAULT_ABORT_FACTOR = 1.0
# Complexity gate on the early abort (when to bank vs "use it all"). The aggressive
# Lc0-style allocation over-budgets and relies on the abort to reclaim the slack on
# EASY moves; these decide which moves count as easy. A move banks only when it is
# both VISIT-decisive (its share of root visits leads the best alternative by >= the
# margin) AND stable (the played move repeated for a few consecutive chunks). Hard
# positions (a near-tie in visit share, or a still-flipping choice) keep searching
# toward the hard deadline. Flag-safe: the allocation already bounds a single move's
# spend, so suppressing the abort only spends budget already deemed safe.
#
# The decisiveness feature is the VISIT-share gap, not the root Q gap: the time-value
# backtest (scripts/backtest_time_value.py) found visit-gap predicts "more search
# won't change the move" ~1.5-2x better than the Q gap across the calibrated search
# configs. 0.30 fired rarely in high-branching middlegames (the engine then searched
# to the deadline on most moves); 0.25 lets the abort bank a touch more readily while
# the consecutive-stable-chunks requirement still guards against premature banking.
# Heuristic — sweep with arena games (visit share is in [0, 1]).
_ABORT_VISIT_GAP_MARGIN = 0.25
_ABORT_MIN_STABLE_CHUNKS = 2

# First-chunk time bootstrap. Before any chunk has run there's no measured nps, so
# _time_capped_chunk can't size the first chunk to the budget. Cap it with a
# CONSERVATIVE nps (well under the ~17.6 sims/ms single-game ceiling, and below a
# cold first-forward rate) so a tight deadline (e.g. 100ms matched_time) shrinks the
# first chunk instead of overrunning, while a normal/long budget leaves it at the
# full _chunk_sims. Lower-bounding nps means we under-spend the budget, never over.
_BOOTSTRAP_NPS_PER_MS = 6.0
_MIN_FIRST_CHUNK = 64
# Chunk wall time is modelled per topology as ``fixed + sims * per_sim`` (ms):
# exponentially-weighted least squares over the chunks this worker has timed
# (`_note_chunk_time`, every completed chunk: warmup and node-bounded searches
# too). A single "slowest recent rate" was poisoned by small chunks, whose time
# is mostly fixed cost (tree sync, result build): 2-3 sims/ms measured against a
# real 5.2, which then sized every short search's chunks a factor 2 too small and
# could lock the sudden-death at-once rule in for the rest of a game. The decay
# lets the model recover toward recent measurements. Until the chunk sizes vary
# enough to separate the two terms (relative sd >= `_CHUNK_MODEL_MIN_SPREAD`,
# >= 3 chunks), it predicts conservatively from the mean chunk: never faster
# than the mean chunk for a smaller one, never faster per sim for a larger one.
# (`_price_chunk_ms` prices a smaller one from the last fit's fixed cost.)
_CHUNK_MODEL_DECAY = 0.85
# Chunk sizes `calibrate_chunk_model` times after the startup warmup: several
# sizes, so the model fits and the overrun bound has three judged chunks; the
# last is the minimal chunk itself, so its price is timed and not extrapolated.
_CALIBRATION_CHUNK_SIMS = (128, 32, 64, MIN_SEARCH_CHUNK_SIMS)
# The fit extrapolates to a minimal chunk, and one stalled chunk moves it far
# (28 s where timed 16-sim chunks took 320-410 ms, #1763). So the price the
# clock rule reads never exceeds the median of this many recent minimal chunks
# (`measured_min_chunk_ms`, #1765). A median, because one stalled chunk must not
# raise it and one that cost nothing (a solved root) must not lower it; three,
# because a machine that turned slow for good must raise it within two moves.
_MIN_CHUNK_SAMPLES = 3
# What the timed chunks leave behind besides `_recent_min_chunks`: the model,
# the overrun bound and the queued gate's price (`_chunk_timings`). Each is
# replaced on every chunk, never changed in place.
_CHUNK_TIMING_FIELDS = (
    "_cm_key", "_cm", "_cm_n", "_cm_last_fixed", "_cm_prior_fixed",
    "_overrun_n", "_overrun_mean", "_overrun_var", "_fastest_min_chunk",
)
_CHUNK_MODEL_MIN_SPREAD = 0.25
# The first chunk of a timed search (no running measurement of its own yet) is
# sized to at most 1 / max(B, this) of the usable time, B the overrun bound below.
_FIRST_CHUNK_MIN_OVERRUN = 2.0
# Every chunk is sized so that ``B * predicted_ms`` fits the remaining time less
# the finishing reserve, where B = `_chunk_overrun_hi()` bounds actual / predicted
# chunk time: mean + K*sd (K = ClockBatchMarginSigmas). A chunk sized to the
# WHOLE remainder at the expected time ends past it about half the time, and it
# cannot be interrupted. Until `_CHUNK_OVERRUN_MIN_SAMPLES` chunks are timed on
# this topology, B is `_DEFAULT_CHUNK_OVERRUN` and the older whole-chunk stop
# margin also applies: an uncalibrated worker, or one whose device just failed
# and halved its speed, must not bet the move on a full-size last chunk.
_DEFAULT_CHUNK_OVERRUN = 2.0
_MAX_CHUNK_OVERRUN = 2.0
# The stop margin also keeps this much for the work after the last chunk (final
# info, result build, bestmove), capped at `_STOP_RESERVE_SHARE` of the move's
# starting budget. Without it a search under CPU contention stopped ~15 ms before
# a 1470 ms deadline and the finish lost the race to the watchdog's last moment.
_STOP_RESERVE_MS = 25.0
_STOP_RESERVE_SHARE = 0.02
_CHUNK_OVERRUN_MIN_SAMPLES = 3
_CHUNK_OVERRUN_ALPHA = 0.2
# Smallest chunk a time cap may size once a model exists (first chunk or later).
# Lower than `_MIN_FIRST_CHUNK`: on a slow device (the production net on CPU
# measured ~15 sims/s) even 64 sims outlast a 2 s move.
_MIN_TIME_CAPPED_CHUNK = MIN_SEARCH_CHUNK_SIMS
# The minimal-chunk price `minimal_search_cost_ms` assumes before any chunk is
# timed; `measured_min_chunk_ms` never goes below it until a fit exists.
_UNMEASURED_MIN_CHUNK_MS = unmeasured_min_chunk_ms()
# The previous tree's choice (`reply_book_bestmove`): for the most-visited root
# moves, and the most-visited replies to each, the reply's most-visited answer --
# read between chunks, never during one, and kept for the busy-worker fallback
# (a search still inside a chunk owns the tree and the evaluator). Refreshed at
# search start and at most every `_REPLY_BOOK_INTERVAL_S` between chunks.
_REPLY_BOOK_OUR_MOVES = 4
_REPLY_BOOK_REPLIES = 8
_REPLY_BOOK_INTERVAL_S = 0.2
# `tree_root_bestmove` trusts the reused tree only when its best move has at
# least this many visits; fewer is noise next to the previous search's choice.
_TREE_ANSWER_MIN_VISITS = 8
# The unsearched root answer (`_unsearched_root_move`: the deadline watchdog
# before the first info line, a failed search, a clock too short to search)
# takes a move that forces a draw on the board only when the cached root value
# is at or below this, on the W-L scale (p(win) - p(loss) for the side to move,
# `_value_scalar_from_wdl_logits` of the cached root WDL). A JUDGMENT threshold
# for an answer no search has checked, not a proof: at 0 the rule followed the
# value's sign, and near 0 that sign is noise -- with random nets it threw away
# a Stockfish-won move in 436 of 841 substitutions (#1711 review), e.g. Qc7
# stalemating a bare king. The cached value is tablebase-corrected only when
# `run` cached it with a probe; `fresh_root_policy_bestmove` evaluates with no
# probe, so this value is the network's alone.
_UNSEARCHED_LOST_DRAW_Q = -0.5

# Where each PUCT path keeps the family it will actually descend on. All four
# snapshot the values at CONSTRUCTION, so these -- not the shared `GumbelConfig`
# a setter writes -- are the live objects `realized_search_values` must read.
# MultiGpuPucvConfig / RootParallelGumbelConfig share the
# dataclass field names; PucvChunker keeps them in private attributes.
_PUCT_DESCENT_FIELDS: tuple[str, ...] = (
    "c_puct", "cpuct_factor", "cpuct_base", "fpu_reduction", "vloss_weight",
)
_PUCV_CHUNKER_ATTRS: dict[str, str] = {
    "c_puct": "_c_puct",
    "cpuct_factor": "_cpuct_factor",
    "cpuct_base": "_cpuct_base",
    "fpu_reduction": "_fpu_red",
    "vloss_weight": "_vloss",
}

# Batch-time-variance clock margin. The deadline is only checked BETWEEN chunks,
# and a chunk (one GPU batch) can't be interrupted once launched — so a chunk that
# runs slower than the running-average nps can overrun a tight deadline. That is the
# time-forfeit mode a fixed MoveOverhead can't cover: batch wall-time varies with the
# position, tree state, and GPU load, so the right reserve is data-driven, not fixed.
# Once a few chunks have been timed this search, stop launching new ones when the
# remaining time is below mean + K*std of measured chunk durations, banking one
# worst-case batch as margin. Clock games only (``optimum_ms`` set) — movetime / nodes
# / depth searches asked for exact work and must not stop short. K=2 ≈ a one-sided
# 97.7% batch-fits bound under a normal approximation; tune via UCI
# ``ClockBatchMarginSigmas`` (0 disables, restoring the pre-margin behavior).
_BATCH_MARGIN_SIGMAS = 2.0
_BATCH_MARGIN_MIN_SAMPLES = 2
# Cap the reserve at this fraction of the move's starting budget so an
# anomalously slow early chunk (a transient stall inflating mean+K*std) can't
# reserve away the whole move and stop the search after one or two chunks — the
# opposite failure (weak near-instant moves). At normal TCs budget >> chunk so
# this never binds; it only guards the pathological short-TC / high-variance case.
_MAX_BATCH_MARGIN_FRACTION = 0.5


def _checked_chunk_sims(n: int) -> int:
    """Reject a chunk the int32 tree-id headroom cannot cover (see
    ``MAX_CHUNK_SIMS``): a classic Gumbel chunk cannot be shrunk once started."""
    n = int(n)
    if n > MAX_CHUNK_SIMS:
        raise ValueError(f"chunk_sims {n} exceeds the maximum {MAX_CHUNK_SIMS}")
    return n


def _visit_gap(actions: np.ndarray, visits: np.ndarray, best_action: int) -> float:
    """``best_action``'s share of the root visits minus the best alternative's share.
    A large gap means visits have concentrated on the played move (settled); a small
    gap means the search is still splitting them (hard). Single-move positions return
    the played move's full share; a best_action absent from ``actions`` returns 0."""
    total = float(visits.sum())
    if total <= 0.0 or actions.size == 0:
        return 0.0
    shares = visits.astype(np.float64) / total
    mask = actions == best_action
    if not bool(mask.any()):
        return 0.0
    best_share = float(shares[mask].max())
    others = shares[~mask]
    return best_share - (float(others.max()) if others.size else 0.0)


@dataclass
class PoolSearchCounts:
    """Multi-GPU PUCV pool counters summed over every chunk of one search.

    ``MultiGpuPucvStats`` (``last_multi_gpu_pucv_stats``) covers only the most
    recent chunk; these accumulate its fields over all chunks of a ``go`` that
    returned normally (a chunk that raised is not added: the pool's last stats
    could still be the previous chunk's). ``evals`` = rows forwarded to the
    device (cache misses only with the eval cache on, so evals + terminal +
    duplicate <= leaves); evals/terminal/duplicate count prepared batches,
    ``leaves`` integrated ones."""

    chunks: int = 0
    leaves: int = 0
    evals: int = 0
    terminal: int = 0
    duplicate: int = 0

    def add(self, stats: MultiGpuPucvStats) -> None:
        self.chunks += 1
        self.leaves += int(stats.leaves)
        self.evals += int(stats.evaluated_rows)
        self.terminal += int(stats.terminal_leaves)
        self.duplicate += int(stats.duplicate_leaves)


@dataclass
class SearchResult:
    bestmove_uci: str
    ponder_uci: str | None
    nodes: int
    pv: tuple[str, ...]
    score_cp: int
    tbhits: int = 0
  # When set, the PV terminates in checkmate; emit `score mate N` instead
  # of `score cp`. Sign: positive = root STM mates, negative = gets mated.
  # Units: UCI moves (ceil(plies/2) with sign).
    score_mate: int | None = None
  # Set (to a human reason) when the C Gumbel path REFUSED to build a tree for
  # this root, so `bestmove` is the raw cached policy prior and NO simulation
  # ran. `nodes` is 0 on such a result. `Engine` turns this into an
  # `info string` + a counter: an unsearched move that looks like a searched one
  # in a match log is exactly the class of defect this file keeps producing.
    root_declined: str | None = None
    search_incomplete: str | None = None


#: ``SearchResult.search_incomplete`` of a ``go depth 0`` (or below): no search
#: was asked for, so the move is the raw policy prior. Not a declined root.
GO_DEPTH_ZERO = "go_depth_0"


class InfoCallback(Protocol):
    def __call__(
        self, *,
        nodes: int, elapsed_ms: int, score_cp: int, pv: tuple[str, ...],
        tbhits: int, score_mate: int | None, multipv: int | None,
        wdl: tuple[int, int, int] | None, string: str | None = None,
        hashfull: int | None = None, seldepth: int | None = None,
    ) -> None:
        ...


_TOPOLOGY_SERIAL_ATTR = "_cae_topology_serial"
_TOPOLOGY_SERIALS = itertools.count(1)


def _topology_serial(obj: object) -> object:
    """A key for ``obj`` that a later object never shares: a serial stamped on
    it the first time it is seen. ``id()`` (tagged) for an object that cannot
    carry an attribute; 0 for None."""
    if obj is None:
        return 0
    try:
        serial = vars(obj).get(_TOPOLOGY_SERIAL_ATTR)
        if serial is None:
            serial = next(_TOPOLOGY_SERIALS)
            setattr(obj, _TOPOLOGY_SERIAL_ATTR, serial)
        return serial
    except (TypeError, AttributeError):
        return ("id", id(obj))


@dataclasses.dataclass
class _RestrictedTiming:
    """Classic chunks beside a different route, scoped to one go (#1809).

    Use one minimal timed chunk to learn the rate. Only count work from
    this route, since a mate hunt can switch paths partway through a go.
    """

    sims: int = 0
    ms: float = 0.0

    def predict(self, sims: int) -> float | None:
        return self.ms * sims / self.sims if self.sims else None

    def cap(self, chunk: int, budget_ms: float, floor: int) -> int:
        fit = int(budget_ms * self.sims / (self.ms * _DEFAULT_CHUNK_OVERRUN)) if self.ms else 0
        return min(chunk, max(floor, fit))


@dataclasses.dataclass(frozen=True)
class _ChunkRecord:
    """One chunk of a search, for the `debug on` chunk line (#1787).

    ``started`` / ``ended``: ``time.monotonic()`` seconds around
    `_run_one_chunk`; ``requested``: the sims it was launched with (after every
    cap); ``completed``: the sims it reported; ``pred_ms``: the chunk-time
    model's price for ``requested`` at launch (None: no model yet);
    ``raised``: the chunk exited by an exception (the go answers from its
    fallback), shown as ``done=raised``.
    """

    started: float
    ended: float
    requested: int
    completed: int
    pred_ms: float | None
    raised: bool = False


def _chunk_field(rec: _ChunkRecord, origin: float) -> str:
    """``req/done/start_ms/ms/pred_ms`` (times from the go's clock origin)."""
    pred = "none" if rec.pred_ms is None else f"{rec.pred_ms:.1f}"
    done = "raised" if rec.raised else rec.completed
    return (f"{rec.requested}/{done}/{(rec.started - origin) * 1000.0:.1f}/"
            f"{(rec.ended - rec.started) * 1000.0:.1f}/{pred}")


# The chunk log keeps the first `_CHUNK_LOG_HEAD` and the last
# `_CHUNK_LOG_TAIL` chunks, the longest and the one in flight at the deadline
# (review C on #1801): the line is composed on the answer path, and an hour of
# `go infinite` under `debug on` would otherwise hold a million records and
# print tens of MB before its bestmove.
_CHUNK_LOG_HEAD = 8
_CHUNK_LOG_TAIL = 40


class _ChunkLog:
    """A search's chunks for the `debug on` line, bounded (see above).

    ``expires_at``: the search's deadline (``time.monotonic()``), so the chunk
    in flight when it passed is kept whatever is elided."""

    def __init__(self, expires_at: float | None) -> None:
        self.n = 0
        self.head: list[_ChunkRecord] = []
        self.tail: collections.deque[_ChunkRecord] = collections.deque(maxlen=_CHUNK_LOG_TAIL)
        self.longest: _ChunkRecord | None = None
        self.at_deadline: _ChunkRecord | None = None
        # Chunks run on the classic path for a restricted (`searchmoves` /
        # mate-hunt) search, whatever is installed (Codex P2 on #1801).
        self.n_restricted = 0
        # The search reached its own stop-reason reset: a terminal / mate /
        # tablebase shortcut returns before it, and `last_stop_reason` is then
        # the previous search's (Codex P3 on #1801).
        self.searched = False
        self._expires_at = expires_at

    def append(self, rec: _ChunkRecord, *, restricted: bool = False) -> None:
        self.n += 1
        self.n_restricted += int(restricted)
        if len(self.head) < _CHUNK_LOG_HEAD:
            self.head.append(rec)
        else:
            self.tail.append(rec)
        if self.longest is None or rec.ended - rec.started > self.longest.ended - self.longest.started:
            self.longest = rec
        expires = self._expires_at
        if expires is not None and rec.started <= expires < rec.ended:
            self.at_deadline = rec

    @property
    def elided(self) -> int:
        return self.n - len(self.head) - len(self.tail)

    def records(self) -> list[_ChunkRecord]:
        return [*self.head, *self.tail]


def _chunk_at(log: _ChunkLog, at: float | None, origin: float) -> str:
    """The chunk in flight at the moment ``at``: its field, or ``none`` (no
    such moment, or it had not come by the end), ``before`` (ahead of the
    first chunk), ``gap`` (between two chunks), ``after`` (after the last) or
    ``elided`` (among the chunks the bounded log dropped)."""
    records = log.records()
    if at is None or not records:
        return "none"
    for rec in records:
        if rec.started <= at < rec.ended:
            return _chunk_field(rec, origin)
    if at < records[0].started:
        return "before"
    if at >= records[-1].ended:
        return "after"
    if log.elided and log.head[-1].ended <= at < log.tail[0].started:
        return "elided"
    return "gap"


def chunk_debug_line(
    log: _ChunkLog, deadline: Deadline, *,
    stop_at: float | None, now: float, reason: str | None, path: str | None = None,
) -> str:
    """The `debug on` chunk line (#1787): the chunk in flight when the
    internal deadline passed and when `stop` arrived, the last and the longest
    chunk, and the kept chunks. Times are ms from the go's clock origin (the
    deadline's); a chunk is ``req/done/start_ms/ms/pred_ms``.

    ``n`` counts every chunk; ``all`` holds the first `_CHUNK_LOG_HEAD` and the
    last `_CHUNK_LOG_TAIL`, with ``...`` where ``elided`` chunks were dropped,
    so the line stays bounded. ``at_deadline`` is ``none`` with no deadline or
    one that had not passed by ``end_ms``; ``at_stop`` is ``none`` without a
    `stop`. ``path``: the path the chunks ran on -- the installed one
    (`SearchWorker.realized_search_path`), ``gumbel`` when every chunk was a
    restricted classic one, ``<installed>+gumbel`` when some were. ``reason``
    is ``none`` for a search that returned before its stop-reason reset.
    """
    if log.n_restricted and path != "gumbel":
        path = "gumbel" if log.n_restricted == log.n else f"{path or 'none'}+gumbel"
    if not log.searched:
        reason = None
    origin = deadline.started_at
    expires = deadline.expires_at
    passed = expires if expires is not None and expires <= now else None

    def ms(t: float | None) -> str:
        return "none" if t is None else f"{(t - origin) * 1000.0:.1f}"

    if passed is None:
        at_deadline = "none"
    elif log.at_deadline is not None:
        at_deadline = _chunk_field(log.at_deadline, origin)
    else:
        at_deadline = _chunk_at(log, passed, origin)
    records = log.records()
    kept = [_chunk_field(r, origin) for r in log.head]
    if log.elided:
        kept.append("...")
    kept.extend(_chunk_field(r, origin) for r in log.tail)
    return (
        f"info string debug: chunks n={log.n} elided={log.elided} path={path or 'none'} "
        f"deadline_ms={ms(expires)} "
        f"stop_ms={ms(stop_at)} end_ms={ms(now)} reason={reason or 'none'} "
        f"at_deadline={at_deadline} "
        f"at_stop={_chunk_at(log, stop_at, origin)} "
        f"last={'none' if not records else _chunk_field(records[-1], origin)} "
        f"longest={'none' if log.longest is None else _chunk_field(log.longest, origin)} "
        f"all={';'.join(kept) or 'none'}"
    )


def _pucv_stats_string(
    stats: MultiGpuPucvStats | None,
    *,
    pending_mode: int,
    search: PoolSearchCounts | None = None,
) -> str | None:
    if stats is None or stats.leaves <= 0:
        return None
    workers: tuple[MultiGpuPucvWorkerStats, ...] = stats.workers
    if not workers:
        return None
    worker_leaves = ",".join(str(w.leaves) for w in workers)
    max_batch = max((w.max_batch for w in workers), default=0)
    mode = "virtual-mean" if pending_mode == 1 else "legacy"
    cache_part = ""
    if stats.cache_requests > 0:
        cache_part = (
            f" cache={stats.cache_hits}/{stats.cache_requests}"
            f"({stats.cache_hit_rate:.1%})"
        )
    # Fields up to `pending`/`cache` describe the LAST CHUNK (the pool's
    # stats object); from `search_chunks` on they are summed over every chunk
    # of this search (``PoolSearchCounts``; without one, this chunk alone).
    if search is None:
        search = PoolSearchCounts()
        search.add(stats)
    return (
        f"pucv leaves={stats.leaves} batches={stats.batches} "
        f"avg_batch={stats.avg_batch:.1f} max_batch={max_batch} "
        f"workers={worker_leaves} pending={mode}{cache_part} "
        f"search_chunks={search.chunks} search_leaves={search.leaves} "
        f"evals={search.evals} terminal={search.terminal} duplicate={search.duplicate}"
    )


def _single_pucv_cache_stats_string(
    stats: Any,
    *,
    pending_mode: int,
) -> str | None:
    if stats is None or stats.requests <= 0:
        return None
    mode = "virtual-mean" if pending_mode == 1 else "legacy"
    return (
        f"pucv pending={mode} "
        f"cache={stats.hits}/{stats.requests}({stats.hit_rate:.1%})"
    )


def _pucv_counts_string(pucv: PucvChunker) -> str | None:
    """What the search's single-thread PUCV batches did, and the settings they
    ran with, both read off the chunker; None if it did not count or ran none."""
    c = pucv.counts
    if c is None or c.batches == 0:
        return None
    return (
        f"pucv search nodes={c.nodes} batches={c.batches} "
        f"mean_batch={c.nodes / c.batches:.2f} forwards={c.forwards} evals={c.evals} "
        f"repeat={c.repeat} cached={c.cached} terminal={c.terminal} "
        f"collisions={c.collisions} "
        f"stop_at_pending={'true' if pucv.stop_at_pending else 'false'} "
        f"pending={'virtual-mean' if pucv.vloss_mode == 1 else 'legacy'} "
        f"vloss={pucv.vloss_weight} gather={pucv.gather}"
    )


# Pool-side root-support guard, observable. `_drop_pool_root_if_support_differs`
# rebuilds an expanded persistent root whose child set is not exactly the board's
# legal support. Both counters are process-cumulative so a run can be asked "did
# this ever fire?" — a guard nobody can observe is a guard nobody knows is dead
# (the same reason gumbel_c keeps `root_coverage_miss_count()` /
# `root_support_narrowed_count()`, whose naming these mirror).
#
# ⚑ The two verdicts mean the OPPOSITE things here that they mean in gumbel_c,
# because the pool asks the WIDEST question there is — the board's full legal
# support — while a Gumbel search can legitimately ask a narrower one:
#
#   * `_ROOT_SUPPORT_MISSING_ACTION` (the carried root lacks a legal move) is the
#     ROUTINE case here: it is exactly what a preceding `searchmoves` Gumbel
#     search leaves behind, and healing it is this guard's whole purpose. Counted
#     only, plus a debug line — warning on it would fire on ordinary UCI traffic.
#     In gumbel_c the same verdict is the W2 ALARM, because there the narrower
#     search should never want a move its carried root does not have.
#   * `_ROOT_SUPPORT_NARROWED` (every legal move is present and the root carries
#     something ELSE) is the ALARM here: the tree holds a root child that is not
#     a legal move of the position it claims to be, which no supported path
#     produces. Warn once, then count. In gumbel_c that verdict is the routine
#     one.
#
# `_POOL_ROOT_SUPPORT_CORRUPTIONS` counts a SUBSET of
# `_POOL_ROOT_SUPPORT_REBUILDS`: every rebuild bumps the rebuild counter, and the
# alarm-shaped ones bump both. Both verdicts still rebuild, so the counters are
# pure observation and change no behaviour.
_POOL_ROOT_SUPPORT_REBUILDS = 0
_POOL_ROOT_SUPPORT_CORRUPTIONS = 0
_POOL_ROOT_SUPPORT_CORRUPTION_WARNED = False


def _note_pool_root_support_rebuild(*, corrupt: bool) -> None:
    global _POOL_ROOT_SUPPORT_REBUILDS, _POOL_ROOT_SUPPORT_CORRUPTIONS
    global _POOL_ROOT_SUPPORT_CORRUPTION_WARNED
    _POOL_ROOT_SUPPORT_REBUILDS += 1
    if not corrupt:
        _log.debug(
            "uci: rebuilt an expanded pool root that was MISSING a legal move "
            "(routine searchmoves aftermath; the previous search narrowed the "
            "root and this one asks the full legal question). Rebuild %d.",
            _POOL_ROOT_SUPPORT_REBUILDS,
        )
        return
    _POOL_ROOT_SUPPORT_CORRUPTIONS += 1
    if not _POOL_ROOT_SUPPORT_CORRUPTION_WARNED:
        _POOL_ROOT_SUPPORT_CORRUPTION_WARNED = True
        _log.warning(
            "uci: rebuilt an expanded pool root that carried a child action "
            "which is NOT a legal move of this position. Every legal move was "
            "present, so this is not searchmoves aftermath — the tree disagrees "
            "with the rules and something upstream changed. Further occurrences "
            "are counted, not logged."
        )


def pool_root_support_rebuild_count() -> int:
    """Pool roots rebuilt for support mismatch since process start (all causes)."""
    return _POOL_ROOT_SUPPORT_REBUILDS


def pool_root_support_corruption_count() -> int:
    """Subset of the above whose root carried a NON-legal action (alarm)."""
    return _POOL_ROOT_SUPPORT_CORRUPTIONS



def _unique_labels(names: Any) -> tuple[str, ...]:
    """Device labels with repeats numbered (``cpu,cpu`` -> ``cpu#0, cpu#1``),
    so each announcement -- and the wedged-device registry -- names one device."""
    plain = [str(n) for n in names]
    return tuple(n if plain.count(n) == 1 else f"{n}#{k}" for k, n in enumerate(plain))

class SearchWorker:
    """Owns one MCTS tree + one evaluator. Single-search at a time."""

    # `_pv_info_key` of the last `_emit_pv_info` in this `run` (None: none yet).
    _last_pv_info_key: tuple[int, int, int, tuple[tuple[int, ...], ...]] | None = None
    # The ``note`` that emission carried (#1766: a new note is never deduplicated).
    _last_pv_info_note: str | None = None
    # bestmove of the last `run` when it is the proven-loss drawing escape.
    _drawing_escape_uci: str | None = None

    def __init__(
        self,
        evaluator: BatchEvaluator,
        *,
        device: str,
        gumbel_cfg: GumbelConfig | None = None,
        chunk_sims: int = _DEFAULT_CHUNK_SIMS,
        vloss_weight: int = PLAY_SEARCH_VLOSS_WEIGHT,
        pucv_vloss_mode: int = 0,
        eval_cache_entries: int = 0,
    ) -> None:
  # Fail fast on a stale compiled extension. Two ABI changes ship here that Python
  # relies on but can't detect by signature: `MCTSTree.node_capacity()` (used by
  # `_ensure_shared_tree_headroom`) and the new `start_gumbel_sims` root-scale args
  # (`c_scale_root`/`q_visit_exp_root`). An un-rebuilt `.so` would otherwise fail
  # mid-search (losing the game on time), and a node_capacity-only check wouldn't
  # catch a `.so` built between the two changes. The module ABI_VERSION marker covers
  # both — check it at construction and surface the rebuild command.
        _abi = getattr(_mcts_tree_ext, "ABI_VERSION", 0)
        _required = _REQUIRED_MCTS_ABI
        if _abi < _required:
            raise RuntimeError(
                f"compiled _mcts_tree ABI_VERSION={_abi} < required {_required} "
                "(missing node_capacity, the start_gumbel_sims root-scale args, "
                "the audit-W1 transposition-key fix, batch_process_ply's "
                "search_wdl draw-mode args and/or the ABI-10 Hash footprint API: "
                "footprint_bytes / set_growth_step / compact_to_subtree); "
                "rebuild the C extension: "
                "python3 scripts/build_production_extensions.py"
            )
        self._evaluator = evaluator
        self._device = device
        self._cfg = gumbel_cfg or GumbelConfig(
            simulations=chunk_sims,
            add_noise=False,  # no exploration noise at test time
            temperature=0.0,
        )
        self._chunk_sims = _checked_chunk_sims(chunk_sims)
        self._rng = np.random.default_rng()
        self._vloss_weight = int(vloss_weight)
        self._pucv_vloss_mode = 1 if int(pucv_vloss_mode) == 1 else 0
        self._eval_cache_entries = max(0, int(eval_cache_entries))
  # Async-pipeline batched-VL PUCT (single-thread, 2-slot CPU/GPU
  # overlap via batch_descend_puct + batch_integrate_leaves). Active
  # only when the evaluator exposes evaluate_inplace_async with
  # n_slots >= 2 and ``set_use_pucv(True)`` was called. Bench showed
  # +112% over sync evaluate_encoded -- the classic path's throughput
  # with classic PUCT visit counts.
        self._use_pucv: bool = False
        self._pucv_gather: int = 512
        self._pucv_stop_at_pending: bool = False
        self._pucv: PucvChunker | None = None
        self._pucv_cboard: CBoard | None = None
  # Multi-GPU pucv pool: one worker thread per GPU, each running its
  # own 2-slot pipeline against the shared tree. Active when set via
  # ``install_multi_gpu_pucv`` — overrides pucv.
  # Caller is responsible for building the per-GPU evaluators (typically
  # via ``_make_evaluator_factory`` repeated per device).
        self._pucv_pool: MultiGpuPucvPool | None = None
        # Pool workers still stuck in a device call after their pool closed.
        self._wedged_device_threads: list[threading.Thread] = []
        self._pucv_pool_evals: list[Any] = []
        # Indices of a closed pool's evaluators whose worker thread is still
        # alive (stuck inside it, or parked): never closed under that thread.
        self._pucv_evals_in_use: set[int] = set()
        self._pucv_pool_cboard: CBoard | None = None
  # Degrade-path announcements (a dropped device, a failed primary) waiting
  # for an `info string`. The emitter returns False when it could not print
  # (e.g. a parked search thread), so the note waits for the next search.
        self._device_notes: list[str] = []
        self._device_note_cb: Callable[[str], bool | None] | None = None
        self._device_labels: tuple[str, ...] = ()
  # The primary (root-eval) evaluator failed while a pool was live: root
  # evals go to a surviving pool device until the primary is replaced.
        self._primary_failed = False
        self._primary_failure_reason: str | None = None
  # With a pool live, primary calls run on this thread under the stall watch
  # (``_primary_call``), so a primary that stops answering is dropped like a
  # pool device instead of hanging the search thread. Created on first use.
        self._primary_runner: DeviceCallRunner | None = None
  # Set when the root-parallel Gumbel pool was retired after a device failure
  # (the search continues on the classic path); the per-go degraded line.
        self._rpg_retired_reason: str | None = None
        # A retired root-parallel Gumbel pool kept to serve the classic path
        # from a surviving group's thread (``_retire_rpg_after_failure``).
        self._rpg_rows_pool: Any = None
        # Retired root-parallel pools (and their evaluators) whose group threads
        # are parked after a device fault: kept referenced, never closed.
        self._rpg_retired_keepalive: list[tuple[Any, list[Any]]] = []
        # A root-parallel pool retired for a STALL, kept open (groups alive) so
        # it can be re-admitted once the stuck step comes back, and how many
        # times that happened this session.
        self._rpg_suspended: tuple[Any, list[Any]] | None = None
        self._rpg_readmits = 0
  # (evaluator id, its DegradingMultiGPUDispatcher or None): the routing
  # chain's degrade source, looked up once per evaluator.
        self._chain_source_cache: tuple[int, Any] | None = None
  # ``--device-startup-timeout``: passed to every multi-GPU pool install.
        self._device_startup_timeout_s: float | None = None
  # Root-parallel Gumbel pool (multi-GPU search v2, quality-preserving
  # alternative to the pucv pool): per-device evaluator groups run each
  # surviving Gumbel candidate's phase budget in its own subtree of the
  # shared tree; halving decisions happen at single-threaded phase
  # barriers. Installed via ``install_root_parallel_gumbel`` — mutually
  # exclusive with the pucv pool.
        self._rpg_pool: RootParallelGumbelPool | None = None
        self._rpg_pool_evals: list[Any] = []

  # Persistent tree across calls within a game. Reset on new position.
        self._tree: MCTSTree | None = None
        self._root_id: int | None = None
        self._tree_fen: str | None = None
  # Cache of the root's policy + WDL logits. Valid for as long as the
  # tree is valid (same position). Lets chunks after the first skip
  # the ~1ms root GPU call.
        self._root_pol_logits: np.ndarray | None = None
        self._root_wdl_logits: np.ndarray | None = None
  # FEN of the position `_root_pol_logits` was evaluated on. The bestmove
  # fallback reads the cached prior; without the key a failure on a NEW
  # position (before its root eval) picked a move from the PREVIOUS root.
        self._root_pol_key: str | None = None
  # Whether `_root_wdl_logits` carries the Syzygy root probe: the fresh-eval
  # fallback caches an unprobed one, which a kept cache (#1729) can hand on.
        self._root_wdl_tb_probed = False
        self._last_gumbel_action_idx: int | None = None
  # Best-move stability across chunks, for the complexity gate on the early abort
  # (see ``_abort_ready``). Reset at the start of every search.
        self._abort_last_best: int = -1
        self._abort_stable_chunks: int = 0
  # Optional Syzygy probe. When set, MCTS leaves in the TB range get
  # their NN wdl overridden with the TB-truth distribution.
        self._tb_probe = None
  # Root DTZ shortcut on the C prober (``tb_root``); the engine installs it
  # beside ``_tb_probe`` and clears both together.
        self._tb_root: RootTablebase | None = None
        self._tb_root_notice: Callable[[str], object] | None = None
        # One root table probe in flight per engine (#1781): the engine hands
        # its gate over (`set_tb_probe_gate`); a bare worker has its own.
        self._tb_gate = TbProbeGate()
        self._tb_inflight: _TbInflight | None = None
        # The give-up screen of the last root whose bounded shortcut gave up
        # (`tb_screen`, #1795): which moves keep its tablebase class, for the
        # unsearched answers (`root_policy_bestmove`, `tb_screen_refutes`).
        self._tb_screen: TbScreen | None = None
  # Every screen started and maybe not yet ended: a cancelled one still
  # finishes its current look-up in C (`quiesce_tb_screens`).
        self._tb_screens_started: list[TbScreen] = []
        # Failures of this engine's screens, by kind (`_tb_screen_problem`):
        # each kind is logged with its traceback the first time only.
        self._tb_screen_problems: dict[str, int] = {}
        self._tb_screen_problem_lock = threading.Lock()
        # Bumped whenever what a root probe would answer may change (a table
        # consumer installed, replaced or cleared: `SyzygyPath`,
        # `Syzygy50MoveRule`, a stale C set) and at `ucinewgame`; part of the
        # record's key, so a record from before can never match.
        self._tb_epoch = 0
        # Set while leaf tablebase probing is off because the C table set was
        # replaced under this engine; repeated before every search until
        # ``set_tb_probe`` installs (or explicitly clears) a probe.
        self._tb_leaf_disabled_notice: str | None = None
  # Soft memory cap (UCI ``Hash``) on the tree's RESIDENT footprint
  # (``MCTSTree.footprint_bytes()``): the search halts between chunks once the
  # footprint reaches it, and says so with an ``info string``. 0 = unbounded.
  # Not a hash table — tree growth is all or nothing, we stop adding rather
  # than evicting.
        self._max_tree_bytes: int = 0
  # Why the last `run()` stopped (`_should_stop_search` reason, or "tree_bytes"
  # from the shared-tree headroom check); None = budget/abort/early return.
        self.last_stop_reason: str | None = None
        # The path the last chunk ran on (`_run_one_chunk`), for the price key.
        self._last_chunk_route: str | None = None
        # `debug on` (#1787): the last search's chunks and its deadline.
        self._chunk_log: _ChunkLog | None = None
        self._chunk_log_deadline: Deadline | None = None
        # ``(elapsed_ms, nodes)`` when the last `run` first saw its root proven,
        # or None (#1747: what a proven root still costs the clock).
        self.root_proven_at: tuple[int, int] | None = None
        self._pool_search_counts = PoolSearchCounts()
  # `go mate N` bookkeeping (`_proven_mate_within`): the (tree, root, solved
  # status, node count) of the last mate walk, so an unchanged tree is not
  # re-walked; the root move whose proof met the bound on the last check that
  # did (None otherwise), which a `mate` stop plays; and the node visits that
  # walk spent (test / diagnostics read).
        self._mate_check_key: tuple[int, int, int, int] | None = None
        self._mate_witness_action: int | None = None
        self.last_mate_walk_visits: int = 0
  # Set by `advance_root` on every in-place reroot under a Hash cap; resolved
  # (keep / compact / rebuild) at the start of the next `run()`, which knows
  # the move budget. `last_reuse_inputs` records the numbers the decision used.
        self._compaction_pending: bool = False
        self.last_reuse_decision: str | None = None
        # `advance_root` refusals by reason ("unexpanded", "stale_status").
        self.reroots_refused: dict[str, int] = {}
        self.last_reuse_inputs: dict[str, float] = {}
  # Growth rate measured by the last `run()` that did enough visits: visits per
  # ms of search and resident tree bytes added per visit. Feeds the reuse rule.
        self._recent_visits_per_ms: float = 0.0
        self._recent_bytes_per_visit: float = 0.0
  # Minibatch target for the C gumbel state machine. 0 = use the
  # C-side GSS_GPU_BATCH default. Higher = better GPU util on large
  # batches; lower = faster stop latency + fresher tree state on
  # each leaf. Set via UCI `MinibatchSize`.
        self._minibatch_size: int = PLAY_SEARCH_TARGET_BATCH
  # Cross-ply leaf cache capacity of the classic Gumbel path, 0 = off
  # (mcts/leaf_cache.py; execution-only). Set via UCI `GumbelLeafCache`.
        self._gumbel_leaf_cache_entries: int = 0
  # Clock-margin width in std-devs of measured chunk wall-time (see
  # `_BATCH_MARGIN_SIGMAS`). Set via UCI `ClockBatchMarginSigmas`; 0 disables.
        self._batch_margin_sigmas: float = _BATCH_MARGIN_SIGMAS
  # Root Gumbel-noise strength, UCI `GumbelScale`. 0 = deterministic search,
  # which is what every build before this option did (the chunk hard-coded
  # `add_noise=False`). See `set_root_noise_scale` for why this is a worker
  # field and not `GumbelConfig.gumbel_scale`.
        self._root_noise_scale: float = 0.0
  # UCI `HistoryFill`: what the net sees before the oldest known position (see
  # `_root_cboard`).
        self._history_fill: bool = True
  # Per-search Welford accumulator of chunk durations (ms), reset in `run()`.
        self._batch_n: int = 0
        self._batch_mean_ms: float = 0.0
        self._batch_m2_ms: float = 0.0
        # Chunk-time model (see `_CHUNK_MODEL_DECAY`): decayed sums of
        # [1, s, t, s*s, s*t] over timed chunks on topology `_cm_key`.
        self._cm_key: tuple[object, ...] | None = None
        self._cm: list[float] = [0.0] * 5
        self._cm_n: int = 0
        # Fixed cost (ms) of the last separable fit on `_cm_key` (None: none
        # yet): prices a small chunk once only one chunk size is being timed.
        self._cm_last_fixed: float | None = None
        # The last separable fixed cost on ANY earlier topology: a prior for a
        # new topology (rebuilt evaluator, pool installed or degraded) until it
        # has its own fit.
        self._cm_prior_fixed: float | None = None
        # The fastest minimal chunk timed on `_cm_key`, scaled to 16 sims (ms;
        # None: none yet): the price of a minimal search (`fastest_min_chunk_ms`).
        self._fastest_min_chunk: float | None = None
        # The last minimal chunks timed on `_cm_key` (ms, NOT scaled to 16 sims:
        # each is at least what a 16-sim chunk costs), see `_MIN_CHUNK_SAMPLES`.
        self._recent_min_chunks: collections.deque[float] = collections.deque(maxlen=_MIN_CHUNK_SAMPLES)
  # Running (EWMA) mean/variance of actual / predicted chunk time.
        self._overrun_n: int = 0
        self._overrun_mean: float = 1.0
        self._overrun_var: float = 0.0
  # The previous tree's choices (`_snapshot_reply_book`): FEN -> UCI move.
  # Replaced whole, never mutated, so another thread reads it without a lock.
        # (root FEN, {FEN: UCI}) replaced as ONE object, so a reader on another
        # thread never pairs one snapshot's root with another's book.
        self._reply_book: tuple[str, dict[str, str]] | None = None
        self._reply_book_at: float = float("-inf")
  # MultiPV: emit this many top-ranked lines per info tick. 1 = one PV
  # (classic behavior). >1 triggers a loop that extracts each of the
  # top-N root children by visits, walks a most-visited PV from each,
  # and emits them all with ``multipv N`` fields.
        self._multi_pv: int = 1
  # Emit `wdl W D L` per-mille alongside score_cp. Derived per-line
  # from that line's Q plus a draw-rate estimate from the root NN
  # evaluation (all lines share the same draw rate — they're
  # different continuations of the same root position).
        self._show_wdl: bool = False
  # Selective depth: the deepest principal-variation length observed during
  # the current search (monotonic max, reset per `run()`). A real, climbing
  # number that GUIs/TCEC spectators expect alongside `depth`.
        self._seldepth: int = 0
        # `run`'s ``info_lead_move``: the root move info lines rank first (ponder).
        self._info_lead_move: str | None = None

    def set_show_wdl(self, enabled: bool) -> None:
        """Toggle WDL emission on info lines. Takes effect next emit."""
        self._show_wdl = bool(enabled)

    def concurrency_profile(self) -> tuple[str, int]:
        """Current search mode and Python worker-thread count for telemetry."""
        if self._rpg_pool is not None:
            return "root_parallel_gumbel", max(1, len(self._rpg_pool_evals))
        if self._pucv_pool is not None:
            return "multi_gpu_pucv", max(1, self._pucv_pool.n_devices)
        if self._pucv is not None:
            return "pucv", 1
        return "gumbel", 1

    def _tree_footprint_bytes(self) -> int:
        """Bytes the tree really holds resident (``MCTSTree.footprint_bytes``).

        This — not the allocated capacity ``memory_bytes()`` — is what the Hash
        cap, ``hashfull`` and the ``advance_root`` reuse decision measure. The
        capacity figure counted a per-node-id CBoard cache that was ~25x larger
        than the boards it held and over-reported the tree ~6x against RSS, so
        a search stopped at ~1/8 of Hash with the clock still full."""
        return 0 if self._tree is None else int(self._tree.footprint_bytes())

    def _tree_node_count(self) -> int:
        return 0 if self._tree is None else int(self._tree.node_count())

    def _tree_growth_step_nodes(self) -> int:
        """Node slots one arena growth may add under the Hash cap (0 = doubling).

        Node arrays are zero-filled on growth, so capacity is resident. Plain
        doubling at a multi-GB arena would add GBs in one step and blow past
        Hash; capping each step at ``min(Hash/64, 32 MiB)`` bounds that
        overshoot and keeps each step's zero-fill stall to tens of ms."""
        if self._max_tree_bytes <= 0:
            return 0
        step_bytes = min(self._max_tree_bytes // _TREE_GROWTH_STEP_DIV, _MAX_TREE_GROWTH_STEP_BYTES)
        return max(_MIN_TREE_GROWTH_STEP_NODES, step_bytes // _TREE_NODE_BYTES)

    def _sync_tree_growth_step(self) -> None:
        if self._tree is not None:
            self._tree.set_growth_step(self._tree_growth_step_nodes())

    def _hashfull_permille(self) -> int | None:
        """Tree-memory fill as per-mille of the soft cap (UCI ``hashfull``).

        The cap is ``set_max_tree_mb`` (UCI ``Hash``); the fill is the tree's
        resident footprint, the same quantity the ``tree_bytes`` stop checks.
        None when the cap is disabled (0) or no tree exists yet."""
        if self._max_tree_bytes <= 0 or self._tree is None:
            return None
        used = self._tree_footprint_bytes()
        return max(0, min(1000, used * 1000 // self._max_tree_bytes))

    def _tree_full_note(self, elapsed_ms: int, deadline: Deadline, reason: str = "tree_bytes") -> str:
        """``info string`` text for a search that stops because the tree is full."""
        rem = deadline.remaining_ms()
        left = "no deadline" if rem is None else f"{rem} ms left on the hard deadline"
        if reason == "tree_ids":
            nodes = 0 if self._tree is None else int(self._tree.node_count())
            return (
                f"tree node-id space full: {nodes} nodes of the int32 id limit at footprint "
                f"{self._tree_footprint_bytes() // (1024 * 1024)} MB; Hash beyond this cannot "
                f"be used by one tree; stopping search at {elapsed_ms} ms ({left})"
            )
        return (
            f"tree memory full: footprint {self._tree_footprint_bytes() // (1024 * 1024)} MB "
            f"of Hash {self._max_tree_bytes // (1024 * 1024)} MB (next chunk would exceed it); "
            f"stopping search at {elapsed_ms} ms ({left}); raise Hash to search longer"
        )

    def set_multi_pv(self, n: int) -> None:
        """Number of top-ranked lines to emit per info tick. 1 = classic
        single-PV behavior. Takes effect on the next info emission —
        no rebuild, no tree reset."""
        self._multi_pv = max(1, int(n))

    def install_multi_gpu_pucv(
        self,
        evaluators_or_factories: list[Any],
        *,
        gather: int = 384,
        as_factories: bool = False,
        device_labels: list[str] | None = None,
        info_string_cb: Callable[[str], bool | None] | None = None,
    ) -> None:
        """Install N per-GPU evaluators driven by ``MultiGpuPucvPool``.

        ``device_labels`` name the devices in degrade-path announcements;
        ``info_string_cb`` prints them (returning False = not printed, retry
        later). A factory that fails here leaves the pool DEGRADED on the rest
        (announced at once); only all factories failing raises.

        Two modes:
          - ``as_factories=False`` (default): pre-built evaluators. Only
            safe when evaluators don't use cudagraphs (CPU/eager/test
            paths). Each evaluator must expose ``evaluate_inplace_async``
            and ``n_slots >= 2``.
          - ``as_factories=True``: callables returning evaluators. Each
            factory is invoked on its own pool worker thread so any
            cudagraph state lives where it'll be replayed. **Required
            for production runs with torch.compile + cudagraphs** —
            building the compiled model on the main thread and replaying
            it from a worker thread crashes with a TLS-key assertion
            inside torch._inductor.cudagraph_trees.

        Replaces ``_pucv`` so this becomes the
        sole search path until ``clear_multi_gpu_pucv`` is called. Caller
        holds the search barrier (same as ``set_evaluator``).
        """
        if not evaluators_or_factories:
            raise ValueError("at least one evaluator/factory required")
        # Teardown only — do not rebuild a PUCV chunker that we immediately drop.
        self.clear_multi_gpu_pucv(restore_fallback=False)
        self.clear_root_parallel_gumbel()
        self._pucv = None
        cfg = MultiGpuPucvConfig(
            n_gpus=len(evaluators_or_factories),
            gather=int(gather),
            c_puct=float(self._cfg.c_puct),
            cpuct_factor=float(getattr(self._cfg, "cpuct_factor", 0.0) or 0.0),
            cpuct_base=float(getattr(self._cfg, "cpuct_base", 38739.0) or 38739.0),
            fpu_at_root=0.0,
            fpu_reduction=float(self._cfg.fpu_reduction),
            vloss_weight=self._vloss_weight,
            vloss_mode=self._pucv_vloss_mode,
            eval_cache_entries=self._eval_cache_entries,
            input_planes=input_plane_count(self._cfg.input_extra_features),
            compute_relations=bool(self._cfg.compute_relations),
            input_history_encoding=self._cfg.input_history_encoding,
            device_labels=_unique_labels(
                device_labels if device_labels is not None
                else getattr(self, "_device_labels", ())
            ),
            # UCI: one device failing to build must not cost the game -- start
            # on the rest (announced; --selfcheck reports it).
            degrade_on_startup_failure=True,
            # ... and one whose build HANGS is timed out the same way.
            startup_timeout_s=getattr(self, "_device_startup_timeout_s", None),
        )
        if info_string_cb is not None:
            self._device_note_cb = info_string_cb
        if as_factories:
            self._pucv_pool = MultiGpuPucvPool(
                cfg, evaluator_factories=evaluators_or_factories,
            )
  # Keep refs to evaluators built inside workers, for close() teardown.
            self._pucv_pool_evals = list(self._pucv_pool._evals)
        else:
            self._pucv_pool_evals = list(evaluators_or_factories)
            self._pucv_pool = MultiGpuPucvPool(
                cfg, evaluators=evaluators_or_factories,
            )
        self.reset_tree()
        if self._pucv_pool.n_devices > 0:
            self._ensure_primary_runner()
        self._flush_device_notes()

    def set_device_startup_timeout(self, seconds: float | None) -> None:
        """No-progress limit for a device's evaluator build / warm-up in every
        later pool install (``--device-startup-timeout``); None = unbounded."""
        self._device_startup_timeout_s = None if seconds is None else float(seconds)

    def configure_device_notes(
        self, info_string_cb: Callable[[str], bool | None] | None, device_labels: tuple[str, ...],
    ) -> None:
        """Set the degrade-note emitter and device names for every pool install."""
        self._device_note_cb = info_string_cb
        self._device_labels = tuple(str(d) for d in device_labels)

    def _chain_degrade_source(self) -> Any:
        """The routing chain's ``DegradingMultiGPUDispatcher`` (the
        ``--no-multi-gpu-pucv`` multi-device path), or None."""
        ev = getattr(self, "_evaluator", None)
        cached = getattr(self, "_chain_source_cache", None)
        if cached is not None and cached[0] == id(ev):
            return cached[1]
        src = find_degrade_source(ev)
        self._chain_source_cache = (id(ev), src)
        return src

    def _degrade_sources(self) -> list[Any]:
        """Every object that drops / restores devices and announces it."""
        out: list[Any] = []
        pool: Any = getattr(self, "_pucv_pool", None)
        if pool is not None:
            out.append(pool)
        chain = self._chain_degrade_source()
        if chain is not None:
            out.append(chain)
        return out

    def _flush_device_notes(self) -> None:
        """Print pending degrade-path notes; keep any the emitter could not print."""
        # getattr: unit tests build SearchWorker via object.__new__.
        notes: list[str] = getattr(self, "_device_notes", None) or []
        for source in self._degrade_sources():
            drain = getattr(source, "drain_notes", None)
            if callable(drain):
                notes.extend(cast("list[str]", drain()))
        for rpg in (getattr(self, "_rpg_pool", None), getattr(self, "_rpg_rows_pool", None)):
            drain = getattr(rpg, "drain_rows_notes", None)
            if callable(drain):
                notes.extend(cast("list[str]", drain()))
        self._device_notes = notes
        if not notes:
            return
        cb = getattr(self, "_device_note_cb", None)
        if cb is None:
            for note in self._device_notes:
                _log.warning("%s", note)
            self._device_notes = []
            return
        kept: list[str] = []
        for note in self._device_notes:
            try:
                printed = cb(note)
            except Exception:
                _log.debug("device note emitter raised", exc_info=True)
                printed = False
            if printed is False:
                kept.append(note)
        self._device_notes = kept

    def _close_pucv_pool_evals(self) -> None:
        """Close the closed pool's evaluators -- except one whose worker
        thread is still alive (stuck inside it, or parked by ``wedge``)."""
        keep = getattr(self, "_pucv_evals_in_use", set())
        for k, ev in enumerate(self._pucv_pool_evals):
            if k in keep:
                continue
            close = getattr(ev, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    close()
        self._pucv_pool_evals = []
        self._pucv_evals_in_use = set()

    def _close_pucv_pool(self, pool: Any) -> None:
        """Close a multi-GPU pool, remembering any worker still alive after
        it: stuck in a device call, or parked after a device fault -- told
        apart at quit (see ``has_wedged_device_threads``)."""
        pool.close()
        threads = list(getattr(pool, "_threads", ()))
        self._pucv_evals_in_use = {k for k, th in enumerate(threads) if th.is_alive()}
        live = getattr(pool, "live_worker_threads", None)
        if callable(live):
            wedged: list[threading.Thread] = list(getattr(self, "_wedged_device_threads", ()))
            wedged.extend(cast("list[threading.Thread]", live()))
            self._wedged_device_threads = wedged

    def has_wedged_device_threads(self) -> bool:
        """A closed pool left a worker stuck inside a device call, or a
        device-call thread (routing chain, guarded primary) is stuck in one.

        A remembered worker that has since parked (``wedge.park_if_wedged``,
        after a device fault) is not stuck: its call returned and it is blocked
        on purpose, so ``quit`` reports the fault, not a stuck call."""
        if wedge.any_wedged():
            return True
        parked = wedge.parked_threads()
        if any(th.is_alive() and th not in parked
               for th in getattr(self, "_wedged_device_threads", ())):
            return True
        chain = self._chain_degrade_source()
        if chain is not None and chain.wedged_threads():
            return True
        runner = getattr(self, "_primary_runner", None)
        return runner is not None and runner.wedged()

    def failed_pool_devices(self) -> tuple[str, ...]:
        """Devices the multi-GPU paths have dropped (empty when healthy)."""
        failed: list[str] = []
        for source in self._degrade_sources():
            failed.extend(source.failed_devices())
        if getattr(self, "_primary_failed", False) and self._pucv_pool is not None:
            failed.append("primary")
        if getattr(self, "_rpg_retired_reason", None) is not None:
            failed.append("root-parallel Gumbel")
        return tuple(failed)

    def pool_degraded_summary(self) -> str | None:
        """``multi-GPU degraded: k of n devices (...)`` while a device is
        dropped (pool, routing chain), the primary has failed beside a pool,
        or root-parallel Gumbel was retired; None when healthy. Read by the
        per-search line, ``isready`` and ``searchconfig``."""
        parts: list[str] = []
        for source in self._degrade_sources():
            summary = getattr(source, "degraded_summary", None)
            text = summary() if callable(summary) else None
            if isinstance(text, str):
                parts.append(text)
        if getattr(self, "_primary_failed", False) and getattr(self, "_pucv_pool", None) is not None:
            parts.append(
                "multi-GPU degraded: the primary evaluator is out "
                f"({getattr(self, '_primary_failure_reason', None) or 'unknown'}); "
                "root evaluations and searchmoves run on the pool devices"
            )
        rpg = getattr(self, "_rpg_retired_reason", None)
        if rpg is not None:
            parts.append(f"multi-GPU degraded: {rpg}")
            carrier = self._rpg_rows_carrier()
            if carrier is not None:
                # Truthful after a later failure: what carries classic Gumbel NOW.
                parts[-1] += f"; now searching classic Gumbel on {carrier}"
        # (Only devices out now: one re-admitted after its stall is serving.)
        failed_now = set(self.failed_pool_devices())
        out_for_session = [lab for lab in wedge.wedged_devices()
                           if lab in failed_now or rpg is not None]
        if parts and out_for_session:
            # A device that stopped answering is left out of every later
            # rebuild (``wedge.wedged_earlier``) until its stuck call comes back
            # and it is re-admitted; one that never answers again needs a
            # restart. Say so at every go.
            names = ", ".join(out_for_session)
            parts.append(f"device {names} out until it answers again (stopped answering this session; if it never does, restart between games to get it back)")  # one literal: quoted in docs/TCEC_SETUP.md
        return " | ".join(parts) if parts else None

    def _rpg_rows_carrier(self) -> str | None:
        """After a retirement that kept the root-parallel pool to carry
        classic Gumbel (the primary out): which groups carry it now, or that
        none is left. None when classic Gumbel runs on the primary."""
        rows = getattr(self, "_rpg_rows_pool", None)
        if rows is None or not getattr(self, "_primary_failed", False):
            return None
        usable = rows.usable_groups() if hasattr(rows, "usable_groups") else []
        if not usable:
            return "no device: every root-parallel device has failed"
        names = [rows.label(k) if hasattr(rows, "label") else str(k) for k in usable]
        return "device " + ", ".join(names)

    def _start_of_search_device_report(self) -> None:
        for source in self._degrade_sources():
            begin = getattr(source, "begin_search", None)
            arm = getattr(source, "arm", None)
            restore = getattr(source, "restore_recovered_devices", None)
            try:
                if callable(begin):
                    begin()
                # A routing chain built without the UCI warm-up (tests) is
                # armed here; production arms it when its warm-up finishes.
                if callable(arm) and not getattr(source, "armed", True):
                    arm()
                if callable(restore):
                    restore()
            except Exception:
                _log.exception("multi-GPU device restore failed")
        self._restore_primary_if_recovered()
        self._readmit_rpg_if_recovered()
        self._flush_device_notes()
        summary = self.pool_degraded_summary()
        cb = getattr(self, "_device_note_cb", None)
        if summary is None:
            return
        if cb is None:
            _log.warning("%s", summary)
            return
        try:
            cb(summary)
        except Exception:
            _log.debug("device note emitter raised", exc_info=True)

    def clear_multi_gpu_pucv(self, *, restore_fallback: bool = True) -> None:
        """Tear down the multi-GPU pool; optionally restore pucv routing.

        ``install_multi_gpu_pucv`` nulls ``_pucv`` so the pool is the sole
        search path. Dropping the pool without rebuilding that fallback leaves
        ``UseVL`` inert while ``_use_pucv`` is still set. Routing follows
        ``UseVL``, not ``Threads``.

        Pass ``restore_fallback=False`` from callers that immediately rebuild
        the path they want (``install_multi_gpu_pucv``, ``set_evaluator``) so
        we do not build a chunker only to drop it again. Default ``True`` is
        for UCI opt-out. Idempotent.
        """
        had_pool = self._pucv_pool is not None or bool(self._pucv_pool_evals)
        if self._pucv_pool is not None:
            self._close_pucv_pool(self._pucv_pool)
            self._pucv_pool = None
        self._close_pucv_pool_evals()
        self._pucv_pool_cboard = None
        if not had_pool or not restore_fallback:
            return
        # Restore the path install_multi_gpu_pucv tore down.
        self.restore_classic_search_path()

    def last_multi_gpu_pucv_stats(self) -> MultiGpuPucvStats | None:
        """Return stats from the most recent multi-GPU PUCV chunk."""
        if self._pucv_pool is None:
            return None
        return self._pucv_pool.last_stats()

    def pool_search_counts(self) -> PoolSearchCounts:
        """Pool counters summed over every chunk of the current (or last) search."""
        return self._pool_search_counts

    def take_chunk_debug_line(self, *, stop_at: float | None = None) -> str | None:
        """The last search's `debug on` chunk line (#1787), once: None with
        debug off at its start, or if already taken. ``stop_at``: when `stop`
        reached the engine (``time.monotonic()``), None without one."""
        # (getattr: a `SearchWorker.__new__` test double never ran `__init__`.)
        log = getattr(self, "_chunk_log", None)
        deadline = getattr(self, "_chunk_log_deadline", None)
        self._chunk_log = None
        if log is None or deadline is None:
            return None
        now = time.monotonic()
        try:
            path: str | None = self.realized_search_path()
        except Exception:
            path = None
        return chunk_debug_line(
            log, deadline, stop_at=stop_at, now=now,
            reason=self.last_stop_reason, path=path,
        )

    def last_single_pucv_cache_stats(self) -> Any | None:
        """Return cache stats for the active single-thread PUCV chunker."""
        if self._pucv is None:
            return None
        return self._pucv.cache_stats()

    def install_root_parallel_gumbel(
        self,
        evaluators_or_factories: list[Any],
        *,
        gather: int = 512,
        as_factories: bool = False,
        devices: list[str] | None = None,
        info_string_cb: Callable[[str], None] | None = None,
        # UCI schedule knobs (-1 = auto when multi-GPU; 0 = off; >0 = fixed).
        # See ``resolve_rpg_schedule_knobs``.
        open_vpa: int = -1,
        min_vpa: int = -1,
        min_keep: int = -1,
        open_budget_frac: float = 0.50,
    ) -> None:
        """Install N per-device evaluator groups driven by
        ``RootParallelGumbelPool`` (root-parallel Gumbel, design §2).

        Same factory-vs-prebuilt contract as ``install_multi_gpu_pucv``
        (factories are REQUIRED for torch.compile + cudagraphs; each is
        invoked on its group's own thread, with ``torch.cuda.set_device``
        first when ``devices`` is provided). Replaces every other search
        path until ``clear_root_parallel_gumbel``. Caller holds the search
        barrier.
        """
        if not evaluators_or_factories:
            raise ValueError("at least one evaluator/factory required")
        n_dev = len(evaluators_or_factories)
        labels = _unique_labels(devices if devices is not None else [f"#{k}" for k in range(n_dev)])
        wedged = [(lab, wedge.wedged_earlier(lab)) for lab in labels]
        wedged = [(lab, what) for lab, what in wedged if what is not None]
        if wedged:
            # A rebuild after a device wedged this session: root-parallel
            # Gumbel needs every group, and building on the wedged device would
            # hang (or fail) the startup. Stay on the classic path, announced.
            lab, what = wedged[0]
            self.clear_root_parallel_gumbel()
            self._rpg_retired_reason = (
                f"root-parallel Gumbel stays retired: device {lab} wedged earlier this "
                f"session ({what}); searching classic Gumbel on the primary evaluator"
            )
            self.restore_classic_search_path()
            return
        self.clear_root_parallel_gumbel()
        self._rpg_retired_reason = None
        # Teardown only — install immediately owns the path.
        self.clear_multi_gpu_pucv(restore_fallback=False)
        self._pucv = None
        n_groups = len(evaluators_or_factories)
        gath = max(1, int(gather))
        multi = n_groups > 1
        # Multi-GPU defaults (open/min_vpa = gather, min_keep = n_groups) keep
        # devices fed; UCI can force off (0) or a fixed value. Single-group
        # leaves schedule off for classic bit-identity.
        # See root_parallel_gumbel.RootParallelGumbelConfig / resolve_rpg_*.
        open_r, min_vpa_r, min_keep_r, frac_r = resolve_rpg_schedule_knobs(
            n_groups=n_groups,
            gather=gath,
            open_vpa=int(open_vpa),
            min_vpa=int(min_vpa),
            min_keep=int(min_keep),
            open_budget_frac=float(open_budget_frac),
        )
        cfg = RootParallelGumbelConfig(
            n_groups=n_groups,
            gather=gath,
            c_puct=float(self._cfg.c_puct),
            cpuct_factor=float(getattr(self._cfg, "cpuct_factor", 0.0) or 0.0),
            cpuct_base=float(getattr(self._cfg, "cpuct_base", 38739.0) or 38739.0),
            fpu_at_root=0.0,
            fpu_reduction=float(self._cfg.fpu_reduction),
            vloss_weight=self._vloss_weight,
            # Same PUCVPendingMode the pucv pool reads. RPG used to pin
            # virtual-mean here regardless, so an operator reading `legacy` off
            # the UCI option was reading a knob this pool never consulted —
            # while its descents re-walked the in-flight leaf (audit W3).
            vloss_mode=self._pucv_vloss_mode,
            split_idle_groups=multi,
            min_vpa=min_vpa_r,
            open_vpa=open_r,
            open_budget_frac=frac_r,
            min_keep=min_keep_r,
            eval_cache_entries=self._eval_cache_entries,
            input_planes=input_plane_count(self._cfg.input_extra_features),
            compute_relations=bool(self._cfg.compute_relations),
        )
        if as_factories:
            self._rpg_pool = RootParallelGumbelPool(
                cfg, self._cfg,
                evaluator_factories=evaluators_or_factories,
                devices=devices,
                info_string_cb=info_string_cb,
                startup_timeout_s=getattr(self, "_device_startup_timeout_s", None),
            )
  # Keep refs to evaluators built inside workers, for close() teardown.
            self._rpg_pool_evals = list(self._rpg_pool._evals)
        else:
            self._rpg_pool_evals = list(evaluators_or_factories)
            self._rpg_pool = RootParallelGumbelPool(
                cfg, self._cfg,
                evaluators=evaluators_or_factories,
                devices=devices,
                info_string_cb=info_string_cb,
                startup_timeout_s=getattr(self, "_device_startup_timeout_s", None),
            )
        self.reset_tree()
        if multi:
            # The primary is guarded beside the pool (a failure moves root
            # evaluations onto a surviving group): build its thread now.
            self._ensure_primary_runner()

    def clear_root_parallel_gumbel(self) -> None:
        """Tear down the root-parallel Gumbel pool and revert to the
        single-evaluator gumbel/pucv routing. Idempotent.

        Always resets the persistent tree: RPG updates only candidate-child
        N/W and never backprops into the root node (its scorer takes the
        FRESH root value), so it hands
        back a tree whose root ``W``/``N`` still sit at the initial eval while
        its children carry a full search. ``_run_*_chunk`` returns
        ``self._tree.node_q(self._root_id)`` as the REPORTED root value, so a
        carried RPG-shaped tree makes the reported score wrong.
        ⚑ That is now the only reason. The original one — classic
        ``gss_score_and_halve`` reading ``W[root]/N[root]`` — no longer holds:
        it takes the fresh ``root_qs``.
        """
        self._close_rpg_rows_pool()
        self._drop_suspended_rpg()
        had_pool = self._rpg_pool is not None
        in_use: set[int] = set()
        if self._rpg_pool is not None:
            self._rpg_pool.close()
            # A group thread still alive (stuck, or parked after a device
            # fault, see ``wedge``) keeps its evaluator: never close it.
            threads = list(getattr(self._rpg_pool, "_threads", ()))
            in_use = {k for k, th in enumerate(threads) if th.is_alive()}
            if in_use:
                self._rpg_retired_keepalive = [
                    *getattr(self, "_rpg_retired_keepalive", []),
                    (self._rpg_pool, list(self._rpg_pool_evals)),
                ]
            self._rpg_pool = None
        for k, ev in enumerate(self._rpg_pool_evals):
            if k in in_use:
                continue
            close = getattr(ev, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    close()
        self._rpg_pool_evals = []
        if had_pool:
            self.reset_tree()

    def restore_classic_search_path(self) -> None:
        """Rebuild the single-thread PUCV chunker after multi-GPU teardown.

        ``install_root_parallel_gumbel`` / ``install_multi_gpu_pucv`` clear
        ``_pucv`` without touching ``_use_pucv``, so ``set_use_pucv``
        early-returns and leaves the engine on the single-thread classic Gumbel
        path. Call this after ``clear_*`` when the configured non-multi-GPU
        path should come back.
        """
        # Build first, then swap: a failed build leaves the current path live.
        self._pucv = self._build_pucv() if self._use_pucv else None
        self.reset_tree()

    def realized_rpg_vloss_mode(self) -> tuple[int, ...] | None:
        """Per-group pending accounting the installed RPG pool descends with.

        ``None`` when no pool is installed. Sourced from the live chunkers, so
        it answers "did PUCVPendingMode reach the search" rather than "what was
        the pool configured with".
        """
        if self._rpg_pool is None:
            return None
        return self._rpg_pool.realized_vloss_mode()

    def last_root_parallel_gumbel_stats(self) -> RootParallelGumbelStats | None:
        """Return stats from the most recent root-parallel Gumbel chunk."""
        if self._rpg_pool is None:
            return None
        return self._rpg_pool.last_stats()

    def set_pucv_vloss_mode(self, mode: int) -> None:
        """Set batched-PUCV pending accounting.

        ``0`` keeps legacy absolute virtual-loss scoring. ``1`` uses
        virtual-mean pending samples during batched PUCT selection.

        Reaches all three batched consumers: the single-thread chunker (rebuilt),
        the multi-GPU pucv pool (reads ``_cfg`` per job) and the root-parallel
        Gumbel pool (whose per-group chunkers are built once at pool
        construction, so its config alone would not reach the descent).
        """
        mode = 1 if int(mode) == 1 else 0
        if mode == self._pucv_vloss_mode:
            return
        previous = self._pucv_vloss_mode
        self._pucv_vloss_mode = mode
        if self._pucv is not None:
            try:
                self._pucv = self._build_pucv()
            except BaseException:
                self._pucv_vloss_mode = previous  # old chunker untouched and live
                raise
        if self._pucv_pool is not None:
            self._pucv_pool._cfg.vloss_mode = mode
        if self._rpg_pool is not None:
            self._rpg_pool.set_vloss_mode(mode)
        self.reset_tree()

    def set_pucv_stop_at_pending(self, enabled: bool) -> None:
        """Single-thread PUCV only (UCI ``VLStopAtPending``): one batch in
        flight, ended by the first leaf already waiting in it. Resets the tree:
        visits made by repeated leaves do not blend with these."""
        enabled = bool(enabled)
        previous = self._pucv_stop_at_pending
        if enabled == previous:
            return
        self._pucv_stop_at_pending = enabled
        try:
            self._rebuild_classic_helpers()
        except BaseException:
            self._pucv_stop_at_pending = previous  # old chunker untouched and live
            raise
        self.reset_tree()

    def set_use_pucv(self, enabled: bool, *, gather: int | None = None) -> None:
        """Enable async-pipeline batched-VL PUCT (single-thread, 2-slot
        overlap). Requires an evaluator with
        ``evaluate_inplace_async`` + ``n_slots >= 2``. When the requirement
        isn't met or ``enabled`` is False, the classic gumbel path is used.
        Resets the tree because pucv accumulates vloss-adjusted Q/N stats
        that don't blend with gumbel's halving stats. Caller holds the
        search barrier.

        When a multi-GPU pool (RPG or multi-GPU PUCV) is installed, only the
        intended flag/gather are updated — materializing a live single-thread
        chunker beside those pools would be inert (dispatch prefers the pool)
        but wasteful. Leave-multi-GPU reinstall builds the chunker then.
        """
        enabled = bool(enabled)
        previous_gather = self._pucv_gather
        new_gather = previous_gather if gather is None else max(1, int(gather))
        if self._rpg_pool is not None or self._pucv_pool is not None:
            self._pucv_gather = new_gather
            self._use_pucv = enabled
            self._pucv = None
            return
        if (
            enabled == self._use_pucv
            and (self._pucv is not None) == enabled
            and previous_gather == new_gather
        ):
            # Disabling with a chunker still installed is NOT a no-op: the
            # last-resort fallback relies on this clearing a stray `_pucv`.
            return
        # Build first, flags after: a failed build must not leave `_use_pucv`
        # set, or a later rollback rebuilds the PUCV path the options say is off.
        self._pucv_gather = new_gather
        try:
            new_pucv = self._build_pucv() if enabled else None
        except BaseException:
            self._pucv_gather = previous_gather
            raise
        self._use_pucv = enabled
        self._pucv = new_pucv
        self.reset_tree()

    def _build_pucv(self) -> PucvChunker | None:
        ev = self._evaluator
        if not hasattr(ev, "evaluate_inplace_async"):
            return None
        if getattr(ev, "n_slots", 1) < 2:
            return None
        return PucvChunker(
            ev,
            gather=self._pucv_gather,
            c_puct=float(self._cfg.c_puct),
            fpu_at_root=0.0,
            fpu_reduction=float(self._cfg.fpu_reduction),
            vloss_weight=self._vloss_weight,
            vloss_mode=self._pucv_vloss_mode,
            cpuct_factor=float(getattr(self._cfg, "cpuct_factor", 0.0) or 0.0),
            cpuct_base=float(getattr(self._cfg, "cpuct_base", 38739.0) or 38739.0),
            eval_cache_entries=self._eval_cache_entries,
            input_planes=input_plane_count(self._cfg.input_extra_features),
            compute_relations=bool(self._cfg.compute_relations),
            input_history_encoding=self._cfg.input_history_encoding,
            stop_at_pending=self._pucv_stop_at_pending,
        )

    def _start_pucv_counts(self) -> None:
        """Count this search's batches when the operator can read them: with
        ``VLStopAtPending`` on (the line is its proof of effect) or `debug on`."""
        pucv = self._pucv
        if pucv is not None:
            wanted = self._pucv_stop_at_pending or uci_debug_enabled()
            pucv.counts = PucvCounts() if wanted else None

    def take_pucv_counts_line(self) -> str | None:
        """The last search's single-thread PUCV batch counts, once, as a UCI
        line; None when they were not asked for or no batch ran."""
        pucv = getattr(self, "_pucv", None)
        if pucv is None:
            return None
        line = _pucv_counts_string(pucv)
        pucv.counts = None
        return None if line is None else f"info string {line}"

  # ─── realized search configuration ─────────────────────────────────────────
  # The readback an operator uses to prove what the engine ran. Both methods
  # read the LIVE objects, never the requested options: `UseVL=true` against an
  # evaluator without the slot API is accepted and then falls through to
  # classic Gumbel, and an EngineOptions-derived answer would confidently
  # report a path that never ran.
  #
  # "Live object" has to mean the object the DESCENT dereferences, not the one
  # the setter writes. `realized_search_values` sourced the PUCT family from
  # `self._cfg` while every PUCT descent reads a construction-time snapshot in
  # its own pool/chunker config -- so the readback could not witness the very
  # defect `rebuild_puct_helpers` exists to fix, and printed `CPuct = 99.0
  # [LIVE]` byte-identically whether or not the rebuild ran. A readback that
  # re-reads the request is not evidence about the search. `_puct_descent_values`
  # below closes that; everything it does not cover is `self._cfg`, and that IS
  # the live source for those fields (see the docstring).

    # Worker-side search state a setoption can change. `Engine.dispatch`
    # snapshots it with `EngineOptions` so a failed setoption restores BOTH
    # (e.g. `set_gumbel_field` writes `_cfg.c_puct` before the helper rebuild
    # that can fail). The evaluator, pools and tablebase are not here: they
    # have their own build-then-swap ownership. Deliberately NOT here: the tree
    # and its reuse state (`_compaction_pending`, `last_reuse_*`) and the
    # measured growth rate (`_recent_visits_per_ms` / `_recent_bytes_per_visit`).
    # A setoption that drops them (via `reset_tree` / a Hash change) does not
    # get them back on rollback: the tree is gone either way, and a rate is
    # re-measured by the next search -- restoring it could resurrect a rate
    # measured under a configuration the failed setoption half-changed.
    _SEARCH_STATE_FIELDS: tuple[str, ...] = (
        "_use_pucv", "_pucv_gather", "_pucv_stop_at_pending",
        "_vloss_weight", "_eval_cache_entries", "_root_noise_scale", "_history_fill",
        "_chunk_sims", "_pucv_vloss_mode", "_minibatch_size",
        "_batch_margin_sigmas", "_multi_pv", "_show_wdl", "_max_tree_bytes",
        "_gumbel_leaf_cache_entries",
    )

    def search_state(self) -> tuple[dict[str, object], object]:
        """A restorable copy of the worker-side search state."""
        fields_ = {name: getattr(self, name) for name in self._SEARCH_STATE_FIELDS
                   if hasattr(self, name)}
        return fields_, dataclasses.replace(self._cfg)

    def restore_search_state(self, state: tuple[dict[str, object], object]) -> bool:
        """Put ``search_state()`` back; True if anything had changed.

        `_cfg` is restored field by field INTO the live object: the RPG pool
        reads it by reference, so replacing the object would detach it.
        """
        fields_, cfg = state
        changed = False
        for name, value in fields_.items():
            if getattr(self, name) != value:
                setattr(self, name, value)
                changed = True
        for f in dataclasses.fields(cfg):  # pyright: ignore[reportArgumentType]
            value = getattr(cfg, f.name)
            if getattr(self._cfg, f.name) != value:
                setattr(self._cfg, f.name, value)
                changed = True
        tree = self._tree
        if changed and tree is not None:
            tree.set_cpuct_scaling(
                float(getattr(self._cfg, "cpuct_factor", 0.0) or 0.0),
                float(getattr(self._cfg, "cpuct_base", 38739.0) or 38739.0),
            )
        if changed:
            # The live tree's growth step follows `_max_tree_bytes`
            # (`set_max_tree_mb`); a restored cap must re-sync it too.
            self._sync_tree_growth_step()
        return changed

    def classic_helpers_missing(self) -> bool:
        """The classic path the state names is not (or no longer) installed."""
        return self._use_pucv and self._pucv is None and self._build_pucv_supported()

    def _build_pucv_supported(self) -> bool:
        ev = self._evaluator
        return hasattr(ev, "evaluate_inplace_async") and getattr(ev, "n_slots", 1) >= 2

    def realized_search_path(self) -> str:
        """Which search path a `run()` right now would actually dispatch to.

        Mirrors `_run_one_chunk`'s branch order exactly. Note `searchmoves`
        routes that ONE move back onto the classic Gumbel path regardless of
        installed pools -- that is per-`go` and not part of the configuration,
        so it is not reported here.
        """
        if self._rpg_pool is not None:
            return "rpg"
        if self._pucv_pool is not None:
            return "pucv_pool"
        if self._pucv is not None:
            return "pucv"
        return "gumbel"

    def _puct_descent_values(self) -> dict[str, float | int]:
        """The PUCT family as the LIVE descent object holds it; `{}` on gumbel.

        Branch order mirrors `realized_search_path` so the readback can never
        answer off a pool the dispatch would not reach.
        """
        pool = self._rpg_pool if self._rpg_pool is not None else self._pucv_pool
        if pool is not None:
            cfg = pool._cfg
            return {f: getattr(cfg, f) for f in _PUCT_DESCENT_FIELDS}
        if self._pucv is not None:
            return {
                field: getattr(self._pucv, attr)
                for field, attr in _PUCV_CHUNKER_ATTRS.items()
            }
        return {}

    def realized_search_values(self) -> dict[str, SearchValue]:
        """Every registered search parameter's value as the search will read it.

        Keyed by `SearchOption.field`. The worker-level entries are not
        `GumbelConfig` fields at all -- `vloss_weight` and `minibatch_size` are
        function ARGUMENTS of `run_gumbel_root_many_c`, which is exactly why no
        `dataclasses.replace`-based override surface ever reached them and why
        every arena before 2026-07-28 silently ran `vloss_weight=0`.

        "As the search will read it" is meant literally, and it costs the
        `_puct_descent_values` override to be true. Every PUCT path snapshots
        `c_puct` / `cpuct_factor` / `cpuct_base` / `fpu_reduction` /
        `vloss_weight` into its own config at construction, so answering those
        from `self._cfg` would be re-reading the REQUEST -- and the readback
        would then certify `CPuct = 99.0 [LIVE]` on a pool still descending on
        2.5, which is exactly the failure it is supposed to expose. It stayed
        wrong for a reachable reason too: a rebuild that raises leaves the old
        helper installed with the old config, and a `_cfg`-sourced readback
        would certify the new value while the search descends on the old one.

        Everything not in that override does come off `self._cfg`, and for
        those fields `_cfg` IS the live object, not a proxy for it: the classic
        Gumbel chunk `dataclasses.replace`s `_cfg` per call, `RootParallelGumbelPool`
        dereferences the shared config at candidate-selection time, and
        `chunk_sims` / `minibatch_size` / `root_noise_scale` are read off the
        worker fields returned here.
        """
        cfg = self._cfg
        out: dict[str, SearchValue] = {
            "chunk_sims": int(self._chunk_sims),
            "vloss_weight": int(self._vloss_weight),
            "minibatch_size": int(self._minibatch_size),
            "root_noise_scale": float(self._root_noise_scale),
            "history_fill": self._history_fill,
            # Not an option: whether this net's encoding has missing frames to
            # fill (`inert_reason` for HistoryFill).
            "fills_history": self._net_history_can_be_filled(),
        }
        for opt in SEARCH_OPTIONS:
            if opt.field in out:
                continue
            value = getattr(cfg, opt.field)
            out[opt.field] = (
                str(value) if isinstance(value, str) else
                bool(value) if isinstance(value, bool) else
                int(value) if isinstance(value, int) else float(value)
            )
        for field, value in self._puct_descent_values().items():
            out[field] = (
                int(value) if isinstance(value, int) else float(value)
            )
        return out

    def set_gumbel_field(self, field: str, value: SearchValue) -> None:
        """Set one `GumbelConfig` field on the config the search reads.

        `self._cfg` is the object every path reads its shape off, and the
        classic Gumbel chunk `dataclasses.replace`s it per call, so a plain
        assignment IS live there. The PUCT helpers (PucvChunker / multi-GPU
        pool / RPG) copy c_puct & friends at CONSTRUCTION time, so
        for those the assignment alone is inert and something must rebuild
        them: `Engine._sync_cpuct_to_worker` routes RPG to
        `_reinstall_rpg_if_active`, the multi-GPU pool to
        `_install_multi_gpu_pucv_pool`, and the single-thread PucvChunker to
        `rebuild_puct_helpers` below.
        """
        previous = getattr(self._cfg, field)
        setattr(self._cfg, field, value)
        if (
            field == "policy_temp"
            and previous != value
            and self.realized_search_path() in ("gumbel", "rpg")
        ):
            # Rebuild priors seeded at the preceding temperature. Plain PUCT
            # advertises this option inert and retains its existing tree.
            self.reset_tree()
        elif field == "repetition_draw" and previous != value:
            # The carried tree holds terminal marks (or their absence) made
            # under the previous rule; reuse invalidation only reverts marks the
            # in-tree rule rejects, so start clean in either direction.
            self.reset_tree()

    def rebuild_puct_helpers(self) -> None:
        """Re-materialize the helpers that snapshot c_puct & friends at build.

        `PucvChunker` copies the family into `_c_puct` / `_fpu_red` /
        `_cpuct_*` at CONSTRUCTION. Writing `_cfg.c_puct` therefore does not
        reach its descent, which is the "accepted, certified realized, and then ignored"
        failure this whole option surface exists to prevent — and it is worse
        than dead, because the stale value silently lands later on the next
        command that happens to rebuild (`VLossWeight`, `MaxBatch`, ...).

        Deliberately does NOT reset the tree, and that is a TRADE-OFF, not a
        clean win -- measured, not asserted. On pucv with the tree reused
        across two `go`s (`test_a_mid_tree_puct_change_keeps_the_tree_and_is_a_hybrid`):

            A  default throughout                     go2 = (1921, 14753)
            B  c_puct=99 from construction            go2 = (1921, 15144)
            C  default go -> setoption 99 -> go       go2 = (1921, 15094)

        `C` equals NEITHER. The accumulated visit distribution is itself a
        function of the old constant, so until the tree turns over the search
        is a hybrid of two regimes rather than the one the operator configured.
        Q and N stay individually meaningful; the SELECTION they feed does not
        become the new configuration's selection immediately.

        Kept anyway: discarding a tree mid-game (or mid-ponder) to honour a
        `setoption` is the worse failure, and at handshake time -- the
        TCEC/cutechess case this surface exists for -- the tree is empty and the
        question does not arise. Note the asymmetry with the row directly above
        it in `searchconfig`: `VLossWeight` DOES reset, because vloss-adjusted Q
        is not comparable across weights, whereas these only bias selection.

        Also deliberately does not set `Engine._warmup_dirty`. Re-warming exists
        for knobs that RESHAPE the batch (Threads, VLGather, MinibatchSize); a rebuilt chunker reallocates the same shapes against
        the same evaluator, so the captured graph stays valid.
        """
        self._rebuild_classic_helpers()

    def _rebuild_classic_helpers(self) -> None:
        """Rebuild the installed PucvChunker from current state.

        BUILD, THEN SWAP: the replacement is constructed before the old one is
        dropped, so a raise leaves the old chunker in place and the caller
        reverts the field it changed.
        """
        if self._pucv is not None:
            self._pucv = self._build_pucv()

    def set_root_noise_scale(self, scale: float) -> None:
        """Root Gumbel-noise strength for match play. 0 = deterministic.

        The worker field, not `GumbelConfig.gumbel_scale`, is the source of
        truth: the classic chunk has always forced `add_noise=False`, so the
        dataclass field was unreadable from here, and its library default of
        1.0 would silently switch noise ON for every existing SearchWorker
        caller the moment the gate moved.

        The mirror into `_cfg` is what makes the option reach the OTHER Gumbel
        path: `RootParallelGumbelPool` reads `add_noise`/`gumbel_scale` off the
        shared config by reference at candidate-selection time, so writing them
        here reaches an installed RPG pool live, with no reinstall. Without the
        mirror this option would be a textbook silent null on `rpg`.
        """
        self._root_noise_scale = max(0.0, float(scale))
        self._cfg.add_noise = self._root_noise_scale > 0.0
        self._cfg.gumbel_scale = self._root_noise_scale

    def set_history_fill(self, enabled: bool) -> None:
        """UCI `HistoryFill`: see `_root_cboard`. A change drops the tree and
        the cached root evaluation, which were made from the other planes."""
        if bool(enabled) != self._history_fill:
            self._history_fill = bool(enabled)
            self.reset_tree()

    def set_chunk_sims(self, n: int) -> None:
        """Sims per search chunk. Read fresh by `_chunk_budget` each chunk."""
        self._chunk_sims = max(1, _checked_chunk_sims(n))

    def set_vloss_weight(self, n: int) -> None:
        """Virtual-loss weight. Live for the Gumbel chunk (passed per call);
        the pooled PUCT paths bake it into their config at construction, so
        rebuild whichever one is installed."""
        n = max(0, int(n))
        if n == self._vloss_weight:
            return
        previous = self._vloss_weight
        self._vloss_weight = n
        try:
            self._rebuild_classic_helpers()
        except BaseException:
            self._vloss_weight = previous  # old helpers untouched and live
            raise
        self.reset_tree()

    def set_eval_cache_entries(self, n: int) -> None:
        """Set eval-cache capacity for newly built search helpers.

        This is behavior-preserving, so changing it does not require a tree
        reset. If single-thread PUCV is active, rebuild the chunker so the
        capacity takes effect immediately.
        """
        n = max(0, int(n))
        if n == self._eval_cache_entries:
            return
        previous = self._eval_cache_entries
        self._eval_cache_entries = n
        if self._pucv is not None:
            try:
                self._pucv = self._build_pucv()
            except BaseException:
                self._eval_cache_entries = previous
                raise

    def set_gumbel_leaf_cache_entries(self, n: int) -> None:
        """Capacity of the classic Gumbel path's cross-ply leaf cache
        (``mcts/leaf_cache.py``); 0 = off. Execution-only (the search is the
        same, the network sees fewer rows), so no rebuild and no tree reset:
        read on the next ``run_gumbel_root_many_c`` call."""
        self._gumbel_leaf_cache_entries = max(0, int(n))

    def leaf_cache_identifiable(self) -> bool:
        """Whether the cache can identify the current evaluator's network. When
        it cannot, the classic Gumbel search runs without the cache."""
        from chess_anti_engine.mcts import leaf_cache

        return leaf_cache.identifiable(self._evaluator)

    def set_minibatch_size(self, n: int) -> None:
        """Set the minibatch accumulation target for the C gumbel state
        machine. 0 means fall back to the C-side default. Takes effect
        on the next ``run_gumbel_root_many_c`` call — no rebuild, no
        tree reset. Just read next time."""
        self._minibatch_size = max(0, int(n))

    def set_batch_margin_sigmas(self, sigmas: float) -> None:
        """Set the batch-time clock-margin width in std-devs (0 disables).

        Read live per stop-check; no rebuild or tree reset. See
        ``_BATCH_MARGIN_SIGMAS`` for the semantics.
        """
        self._batch_margin_sigmas = max(0.0, float(sigmas))

    def _reset_batch_timing(self) -> None:
        """Clear the per-search chunk-duration accumulator (call in ``run()``)."""
        self._batch_n = 0
        self._batch_mean_ms = 0.0
        self._batch_m2_ms = 0.0

    def _record_batch_ms(self, dt_ms: float) -> None:
        """Fold one chunk's wall-time into the online mean/variance (Welford)."""
        self._batch_n += 1
        delta = dt_ms - self._batch_mean_ms
        self._batch_mean_ms += delta / self._batch_n
        self._batch_m2_ms += delta * (dt_ms - self._batch_mean_ms)

    def _chunk_rate_topology(self) -> tuple[object, ...]:
        """Identity of what a chunk runs on: the evaluator and every search
        helper. A rate measured on one topology says nothing about another
        (a rebuilt evaluator, a PUCV chunker, a multi-GPU pool), nor on the same
        pool after one of its devices failed (the count of dropped devices is
        part of the key, so the rate and the overrun bound start over).

        Each member is keyed by a serial stamped on the object the first time
        it is seen (`_topology_serial`), not by ``id()``: a replacement
        evaluator allocated at a freed one's address would otherwise inherit
        the old price."""
        try:
            failed = len(self.failed_pool_devices())
        except Exception:
            failed = 0
        return (*(
            _topology_serial(getattr(self, name, None))
            for name in ("_evaluator", "_pucv", "_pucv_pool", "_rpg_pool")
        ), failed)

    def _installed_chunk_route(self) -> str:
        """The path an unrestricted chunk runs on (`_run_one_chunk`'s order)."""
        if getattr(self, "_rpg_pool", None) is not None:
            return "rpg"
        if getattr(self, "_pucv_pool", None) is not None:
            return "pucv_pool"
        if getattr(self, "_pucv", None) is not None:
            return "pucv"
        return "classic"

    def _note_chunk_time(self, completed: int, dt_ms: float) -> None:
        """Fold one completed chunk into the chunk-time model of the current
        topology (a new topology starts the model and the overrun bound over)."""
        if completed <= 0 or dt_ms <= 0.0:
            return
        key = self._chunk_rate_topology()
        if getattr(self, "_cm_key", None) != key:
            self._cm_key, self._cm, self._cm_n = key, [0.0] * 5, 0
            if getattr(self, "_cm_last_fixed", None) is not None:
                self._cm_prior_fixed = self._cm_last_fixed
            self._cm_last_fixed = None
            self._overrun_n, self._overrun_mean, self._overrun_var = 0, 1.0, 0.0
            self._fastest_min_chunk = None
            self._recent_min_chunks = collections.deque(maxlen=_MIN_CHUNK_SAMPLES)
        if _MIN_TIME_CAPPED_CHUNK <= completed <= 2 * _MIN_TIME_CAPPED_CHUNK:
            per_min = float(dt_ms) * _MIN_TIME_CAPPED_CHUNK / float(completed)
            best = self._fastest_min_chunk
            self._fastest_min_chunk = per_min if best is None else min(best, per_min)
            self._recent_min_chunks.append(float(dt_ms))
        d = _CHUNK_MODEL_DECAY
        x, t = float(completed), float(dt_ms)
        c = self._cm
        self._cm = [c[0] * d + 1.0, c[1] * d + x, c[2] * d + t, c[3] * d + x * x, c[4] * d + x * t]
        self._cm_n += 1
        model = self._chunk_model()
        if model is not None and model[0]:
            self._cm_last_fixed = model[1]

    def _chunk_model(self) -> tuple[bool, float, float, float, float] | None:
        """``(fitted, fixed_ms, per_sim_ms, mean_sims, mean_ms)`` for the current
        topology, or None before it has timed a chunk. ``fitted`` False: the two
        terms are not separable yet (see `_CHUNK_MODEL_MIN_SPREAD`)."""
        if getattr(self, "_cm_n", 0) <= 0 or self._cm_key != self._chunk_rate_topology():
            return None
        s0, sx, sy, sxx, sxy = self._cm
        mean_s, mean_t = sx / s0, sy / s0
        var = sxx / s0 - mean_s * mean_s
        if self._cm_n >= 3 and var > (_CHUNK_MODEL_MIN_SPREAD * mean_s) ** 2:
            per_sim = (sxy / s0 - mean_s * mean_t) / var
            fixed = mean_t - per_sim * mean_s
            if per_sim > 0.0:
                if fixed < 0.0:  # noise: all of it per-sim
                    fixed, per_sim = 0.0, mean_t / mean_s
                return True, fixed, per_sim, mean_s, mean_t
        return False, 0.0, 0.0, mean_s, mean_t

    def _predict_chunk_ms(self, sims: int) -> float | None:
        """Predicted wall time of a ``sims``-sim chunk, or None (no model)."""
        m = self._chunk_model()
        if m is None:
            return None
        fitted, fixed, per_sim, mean_s, mean_t = m
        if fitted:
            return fixed + per_sim * float(sims)
        return max(mean_t, mean_t * float(sims) / mean_s)

    def _sims_for_ms(self, ms: float) -> int | None:
        """Largest chunk predicted to fit ``ms`` (may be <= 0), or None."""
        m = self._chunk_model()
        if m is None:
            return None
        fitted, fixed, per_sim, mean_s, mean_t = m
        if fitted:
            return int((ms - fixed) / per_sim)
        return int(mean_s * ms / mean_t) if ms >= mean_t else 0

    def _small_chunk_fixed_ms(self) -> float | None:
        """The fixed cost to assume for a chunk smaller than the mean one while
        the model cannot separate its two terms, or None: no such chunk can be
        priced (never fitted on this topology), or the model is fitted.

        After about ten equal chunks `_predict_chunk_ms` prices a 16-simulation
        chunk like a whole one, so a move stopped with most of a whole chunk's
        time (~100 ms) unused. The dearer of the last fit's fixed cost and the
        median of the last minimal chunks timed, twice over: both date from
        before the row of equal chunks, and a last chunk that is too slow costs
        more than time left over. Never dearer than the mean chunk."""
        m = self._chunk_model()
        last_fixed = getattr(self, "_cm_last_fixed", None)
        if m is None or m[0] or last_fixed is None:
            return None
        timed = self._recent_min_chunks
        known = max(float(last_fixed), statistics.median_high(timed)) if timed else float(last_fixed)
        return min(m[4], _DEFAULT_CHUNK_OVERRUN * known)

    def _price_chunk_ms(self, sims: int) -> float | None:
        """`_predict_chunk_ms`, with a chunk smaller than the mean one priced
        from `_small_chunk_fixed_ms` when that is known."""
        fixed, m = self._small_chunk_fixed_ms(), self._chunk_model()
        if fixed is None or m is None or sims >= m[3]:
            return self._predict_chunk_ms(sims)
        return fixed + (m[4] - fixed) * float(sims) / m[3]

    def _sims_for_price(self, ms: float) -> int | None:
        """`_sims_for_ms` by the same price (`_price_chunk_ms`)."""
        fixed, m = self._small_chunk_fixed_ms(), self._chunk_model()
        if fixed is None or m is None or ms >= m[4]:
            return self._sims_for_ms(ms)
        return int(m[3] * (ms - fixed) / (m[4] - fixed)) if ms > fixed else 0

    def calibrate_chunk_model(self, *, abort_factor: float | None = None) -> None:
        """Time a few small real chunks (`_CALIBRATION_CHUNK_SIMS`, capped by
        ChunkSims), each from a fresh tree on the start position, so the
        chunk-time model can separate fixed cost from cost per simulation and
        the overrun bound has its judged chunks before the first ``go``. The
        engine calls this after the startup warmup: with only the one big
        warmup chunk timed, the model must price a 16-simulation chunk like the
        whole warmup chunk, and the first move at a short budget stopped after
        a single 16-sim chunk. Leaves no tree behind."""
        factor = _DEFAULT_ABORT_FACTOR if abort_factor is None else float(abort_factor)
        try:
            for sims in _CALIBRATION_CHUNK_SIMS:
                self.reset_tree()
                self.run(
                    startpos(), stop_event=threading.Event(),
                    deadline=Deadline(deadline_ms=None),
                    max_nodes=min(int(sims), int(self._chunk_sims)), optimum_ms=None,
                    abort_factor=factor,
                )
        finally:
            self.reset_tree()

    def retime_min_chunks(
        self, stop_event: threading.Event, *, abort_factor: float | None = None,
    ) -> None:
        """Time the minimal chunk again, between games, because its price may
        date from a machine that was busy when this engine started.

        Such a price does not come down by itself: when the clock cannot fund
        a search at that price, every move is answered unsearched and nothing
        is timed (`measured_min_chunk_ms`). Two chunks, a majority of the
        median's window; one when it is no cheaper than the price (the machine
        still is that slow). A chunk counts only when it ended, cost less than
        the price and did not raise it; after any other the timings are put
        back, so that a machine busy now cannot spoil a price timed when it
        was free. ``stop_event`` breaks a classic chunk off between two network
        batches; one that ended before it still counts, so chunks too slow for
        two in the caller's time bring the price down over two games. Leaves
        no tree behind."""
        price = self.measured_min_chunk_ms()
        if price is None:
            return
        factor = _DEFAULT_ABORT_FACTOR if abort_factor is None else float(abort_factor)
        kept = self._chunk_timings()
        try:
            for _ in range(_MIN_CHUNK_SAMPLES // 2 + 1):
                self.reset_tree()
                started = time.monotonic()
                self.run(
                    startpos(), stop_event=stop_event, stop_sensitive=True,
                    deadline=Deadline(deadline_ms=None),
                    max_nodes=MIN_SEARCH_CHUNK_SIMS, optimum_ms=None, abort_factor=factor,
                )
                took_ms = (time.monotonic() - started) * 1000.0
                now = self.measured_min_chunk_ms()
                if stop_event.is_set() or took_ms >= price or now is None or now > price:
                    break
                kept = self._chunk_timings()
        finally:
            for name, value in kept.items():
                setattr(self, name, value)
            self.reset_tree()

    def _chunk_timings(self) -> dict[str, object]:
        """All that the timed chunks left behind, to be put back by name."""
        # getattr: unit tests construct SearchWorker via object.__new__. A copy
        # of the samples: the only one of these changed in place.
        return {**{name: getattr(self, name, None) for name in _CHUNK_TIMING_FIELDS},
                "_recent_min_chunks": self._recent_min_chunks.copy()}

    def fastest_min_chunk_ms(self) -> float | None:
        """The fastest minimal chunk timed on the current topology: the wall
        time of a `MIN_SEARCH_CHUNK_SIMS` to twice that sim chunk, scaled to
        `MIN_SEARCH_CHUNK_SIMS` sims; None before one is timed (startup
        calibration times one, its 32-sim chunk). The cheapest a minimal
        search can be: it lowers the queued-go gate's threshold below the
        fixed 20 ms when this machine searches faster (#1779), and only ever
        down, so a price timed under contention cannot latch the gate; it
        merely leaves the fixed 20 ms in place. Not `measured_min_chunk_ms`:
        that fit priced a 16-sim chunk at 28 s on a loaded CPU whose timed
        16-sim chunks took 320-410 ms (#1763)."""
        if getattr(self, "_cm_key", None) != self._chunk_rate_topology():
            return None
        return self._fastest_min_chunk

    def measured_min_chunk_ms(self) -> float | None:
        """Wall time of the smallest time-capped chunk on the current topology,
        or None before it has timed a chunk. Prices the minimal search of the
        sudden-death at-once rule.

        The chunk-time model's price (`_modelled_min_chunk_ms`), but never more
        than the median of the last minimal chunks really timed (#1765). A
        price too high is not a passing error here: the rule then answers every
        move unsearched, no chunk is timed any more, and the price stays for
        the rest of the game. One banked session on a loaded CPU answered 91
        gos in a row that way, with a full second on the clock."""
        modelled = self._modelled_min_chunk_ms()
        timed = self._recent_min_chunks  # once: a search thread may start a new one
        if modelled is None or not timed:
            return modelled
        return min(modelled, statistics.median_low(timed))

    def _modelled_min_chunk_ms(self) -> float | None:
        """The chunk-time model's price of the smallest time-capped chunk, or
        None before the current topology has timed a chunk.

        Not `_predict_chunk_ms` once the model cannot separate fixed from
        per-sim cost: that prices a small chunk like the mean chunk, which is
        the safe side for sizing a chunk against a deadline but the wrong side
        here. Every chunk of a long think is ChunkSims, the decayed spread
        collapses within ~10 of them, and the 16-sim price became a whole
        2048-sim chunk (~550 ms on CPU): the at-once threshold rose to ~16 s,
        every later sudden-death move was answered unsearched, and with no
        chunk ever timed again the model could not recover for the rest of the
        game. Instead keep the last separable fit's fixed cost and take the
        per-sim cost from the current mean chunk.

        No fit yet on this topology: the fixed cost of the last fit on an
        earlier one (the per-search costs a topology change does not remove),
        else -- never fitted at all -- never cheaper than the price used before
        any chunk is timed (`_UNMEASURED_MIN_CHUNK_MS`). The mean chunk's rate
        alone priced a 16-sim chunk at 16/2048 of a whole chunk (~4 ms of
        ~15 ms on CPU) after a mid-game topology change, lowering the at-once
        threshold ~25 % below what the clock can fund."""
        m = self._chunk_model()
        if m is None:
            return None
        fitted, fixed, per_sim, mean_s, mean_t = m
        sims = float(_MIN_TIME_CAPPED_CHUNK)
        if fitted:
            return fixed + per_sim * sims
        if mean_s <= sims * (1.0 + _CHUNK_MODEL_MIN_SPREAD):
            return mean_t  # the chunks timed ARE minimal chunks
        last_fixed = getattr(self, "_cm_last_fixed", None)
        if last_fixed is None:
            last_fixed = getattr(self, "_cm_prior_fixed", None)
        if last_fixed is None:
            return max(_UNMEASURED_MIN_CHUNK_MS, mean_t * sims / mean_s)
        fixed = min(float(last_fixed), mean_t)
        return fixed + (mean_t - fixed) * sims / mean_s

    def _note_chunk_overrun(self, completed: int, dt_ms: float) -> None:
        """Fold actual / predicted time of one completed chunk into the running
        overrun estimate. Call BEFORE `_note_chunk_time` folds the same chunk
        into the model it is judged against."""
        if completed <= 0 or dt_ms <= 0.0:
            return
        pred = self._price_chunk_ms(completed)
        if pred is None or pred <= 0.0:
            return
        ratio = float(dt_ms) / pred
        n = getattr(self, "_overrun_n", 0)
        if n == 0:
            mean, var = ratio, 0.0
        else:
            mean = getattr(self, "_overrun_mean", 1.0)
            var = getattr(self, "_overrun_var", 0.0)
            delta = ratio - mean
            mean += _CHUNK_OVERRUN_ALPHA * delta
            var = (1.0 - _CHUNK_OVERRUN_ALPHA) * (var + _CHUNK_OVERRUN_ALPHA * delta * delta)
        self._overrun_n, self._overrun_mean, self._overrun_var = n + 1, mean, var

    def _chunk_overrun_hi(self) -> float:
        """Upper bound on actual / predicted chunk time: mean + K*sd with K =
        ClockBatchMarginSigmas, clamped to [1, `_MAX_CHUNK_OVERRUN`];
        `_DEFAULT_CHUNK_OVERRUN` before `_CHUNK_OVERRUN_MIN_SAMPLES` chunks."""
        if getattr(self, "_overrun_n", 0) < _CHUNK_OVERRUN_MIN_SAMPLES:
            return _DEFAULT_CHUNK_OVERRUN
        k = max(0.0, float(getattr(self, "_batch_margin_sigmas", _BATCH_MARGIN_SIGMAS)))
        hi = self._overrun_mean + k * max(0.0, self._overrun_var) ** 0.5
        return min(_MAX_CHUNK_OVERRUN, max(1.0, hi))

    def _timed_stop_margin_ms(
        self, optimum_ms: int | None, start_remaining_ms: int | None,
        deadline: Deadline, total_nodes: int, *, fixed_time: bool,
        restricted: _RestrictedTiming | None = None,
    ) -> float:
        """Stop launching chunks when not even a `_MIN_TIME_CAPPED_CHUNK` chunk
        fits before the deadline (its modelled time, or this search's nps before
        a model exists, times the overrun bound), plus `_STOP_RESERVE_MS` for
        finishing the move.
        Same gating as `_clock_time_margin_ms` (clock games, or ``movetime``
        when the engine opts in; ClockBatchMarginSigmas 0 disables); root-
        parallel Gumbel keeps that older batch-duration margin."""
        if restricted is None and getattr(self, "_rpg_pool", None) is not None:
            return self._clock_time_margin_ms(optimum_ms, start_remaining_ms, fixed_time=fixed_time)
        if optimum_ms is None and not (fixed_time and start_remaining_ms is not None):
            return 0.0
        if getattr(self, "_batch_margin_sigmas", _BATCH_MARGIN_SIGMAS) <= 0.0:
            return 0.0
        if restricted is not None:
            smallest = restricted.predict(_MIN_TIME_CAPPED_CHUNK)
            return (smallest or 0.0) * _DEFAULT_CHUNK_OVERRUN + _stop_reserve_ms(deadline)
        smallest = self._price_chunk_ms(_MIN_TIME_CAPPED_CHUNK)
        if smallest is None:
            elapsed = deadline.elapsed_ms()
            if total_nodes <= 0 or elapsed <= 0:
                return 0.0
            smallest = _MIN_TIME_CAPPED_CHUNK * elapsed / total_nodes
        margin = smallest * self._chunk_overrun_hi() + _stop_reserve_ms(deadline)
        if getattr(self, "_overrun_n", 0) < _CHUNK_OVERRUN_MIN_SAMPLES:
            margin = max(margin, self._clock_time_margin_ms(
                optimum_ms, start_remaining_ms, fixed_time=fixed_time))
        return margin

    def _batch_margin_ms(self, min_samples: int = _BATCH_MARGIN_MIN_SAMPLES) -> float:
        """Clock reserve = mean + K*std of measured chunk time.

        Returns 0 until ``min_samples`` chunks have run (no estimate yet) or
        when the margin is disabled (sigmas <= 0). With one sample the reserve
        is that chunk's time (no spread estimate yet)."""
        if (
            self._batch_margin_sigmas <= 0.0
            or self._batch_n < max(1, min_samples)
        ):
            return 0.0
        if self._batch_n < 2:
            return self._batch_mean_ms
        var = self._batch_m2_ms / (self._batch_n - 1)
        std = var ** 0.5 if var > 0.0 else 0.0
        return self._batch_mean_ms + self._batch_margin_sigmas * std

    def _clock_time_margin_ms(
        self, optimum_ms: int | None, start_remaining_ms: int | None,
        *, fixed_time: bool = False,
    ) -> float:
        """Capped batch-time reserve passed to the stop check.

        Zero unless this is a clock game (``optimum_ms`` set) or ``fixed_time``
        (UCI ``movetime``, opted in by the engine) — ``nodes`` / ``depth`` and
        other callers' fixed-deadline searches run their exact requested work. Capped at
        ``_MAX_BATCH_MARGIN_FRACTION`` of the move's starting budget so a bad
        early chunk estimate can't reserve away the whole move.
        """
        if optimum_ms is None:
            if not (fixed_time and start_remaining_ms is not None):
                return 0.0
            # A short movetime may fit only one or two chunks: reserve from the
            # first measured one rather than overrun the deadline by the second.
            m = self._batch_margin_ms(min_samples=1)
        else:
            m = self._batch_margin_ms()
        if m > 0.0 and start_remaining_ms is not None:
            m = min(m, _MAX_BATCH_MARGIN_FRACTION * float(start_remaining_ms))
        return m

    def close(self, *, close_evaluator: bool = True) -> None:
        """Close the current evaluator. Safe to call multiple times; no-op
        if the evaluator has no ``close`` method. Used at process shutdown
        to drain the evaluator chain's owner thread (``CUDAOwnerDispatcher``)
        before Python tears down PyTorch's CUDA context. Also tears down the
        owned search-pool threads. ``close_evaluator=False`` retires helpers
        for a failed construction while the caller retains the primary."""
        self.clear_root_parallel_gumbel()
        if self._pucv_pool is not None:
            self._close_pucv_pool(self._pucv_pool)
            self._pucv_pool = None
  # Each per-GPU evaluator may also need close() (its owner thread etc.).
        self._close_pucv_pool_evals()
        self._retire_primary_runner()
        if close_evaluator:
            ev = self._evaluator
            close = getattr(ev, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    close()
            self._close_chain_source(ev)

    def set_evaluator(self, evaluator: BatchEvaluator, *, keep_pools: bool = False) -> None:
        """Swap in a freshly-built (and warmed-up) evaluator. BUILD, THEN SWAP.

        The single-thread PUCV chunker is rebuilt against the new evaluator
        BEFORE anything is torn down. If that build raises, the worker is
        exactly as it was -- old evaluator, old helpers, old pools, all live --
        the replacement is closed (ownership passed to us with the call), and
        the error propagates. Only after a successful build are the multi-GPU
        pools cleared, the helper swapped and the old evaluator closed.

        ``keep_pools=True`` swaps only the primary under an already-installed
        multi-GPU pool (the pool owns search, so no PUCV helper is built beside
        it). Caller holds the search barrier.

        Closes the outgoing evaluator to release its background threads
        (notably ``CUDAOwnerDispatcher``'s owner thread). Without this,
        ``setoption MaxBatch`` repeatedly would leak one thread per rebuild
        and block process shutdown.
        """
        old = self._evaluator
        pools_kept = keep_pools and (self._rpg_pool is not None or self._pucv_pool is not None)
        self._evaluator = evaluator
        self._primary_failed = False
        self._primary_failure_reason = None
        self._retire_primary_runner()
        new_pucv: PucvChunker | None = None
        try:
            if not pools_kept:
                new_pucv = self._build_pucv() if self._use_pucv else None
        except BaseException as exc:
            self._evaluator = old
            if evaluator is not old:
                try:
                    close = getattr(evaluator, "close", None)
                    if callable(close):
                        close()
                except BaseException as cleanup:
                    note_cleanup(exc, f"replacement evaluator close failed: {cleanup!r}")
            raise
        if not pools_kept:
            self.clear_multi_gpu_pucv(restore_fallback=False)
            self.clear_root_parallel_gumbel()
            self._pucv = new_pucv
        self.reset_tree()
        if old is not evaluator:
            try:
                close = getattr(old, "close", None)
                if callable(close):
                    close()
            except Exception:
                pass  # the replacement is installed; a failed retire is not a failed swap
            self._close_chain_source(old)

    def _retire_primary_runner(self) -> None:
        """Drop the primary's call thread (a new primary gets a fresh one); a
        thread still stuck in a call is remembered for the quit-time exit."""
        runner = getattr(self, "_primary_runner", None)
        self._primary_runner = None
        if runner is None:
            return
        if runner.wedged():
            self._wedged_device_threads = list(getattr(self, "_wedged_device_threads", ()))
            self._wedged_device_threads.append(runner._thread)
        runner.close(0.5)

    def _close_chain_source(self, evaluator: Any) -> None:
        """Stop a retired routing chain's device threads (its outer wrappers do
        not close the dispatcher inside them); remember any wedged one."""
        src = find_degrade_source(evaluator)
        if src is None:
            return
        if src.wedged_threads():
            self._wedged_device_threads = list(getattr(self, "_wedged_device_threads", ()))
            self._wedged_device_threads.extend(
                r._thread for r in src._runners if r.wedged()
            )
        with contextlib.suppress(Exception):
            src.close()

    def reset_tree(self) -> None:
        self._compaction_pending = False
  # Every evaluator swap and search-topology change (MaxBatch / EvalCacheEntries
  # rebuild, Threads, VL, multi-GPU / RPG install or teardown) and
  # `ucinewgame` reset the tree, so a growth rate measured under the old
  # configuration is dropped here too. A rate measured on a slower setup
  # would inflate `carried` and keep a full arena.
        self._recent_visits_per_ms = 0.0
        self._recent_bytes_per_visit = 0.0
        self._tree = None
        self._root_id = None
        self._tree_fen = None
        self._invalidate_root_caches()

    def _invalidate_root_caches(self) -> None:
        self._root_pol_logits = None
        self._root_pol_key = None
        self._root_wdl_logits = None
        self._root_wdl_tb_probed = False
        self._last_gumbel_action_idx = None
        self._pucv_cboard = None
        self._pucv_pool_cboard = None

    def _emit_pv_info(
        self,
        info_cb: InfoCallback,
        root: Position,
        root_q: float,
        total_nodes: int,
        elapsed_ms: int,
        tb_probe,
        *,
        allowed_root_indices: set[int] | None = None,
        note: str | None = None,
        lead_move: str | None = None,
        after_line: str | None = None,
    ) -> None:
        """Emit one or more ``info`` lines, one per top-ranked PV.

        ``after_line`` (a move the caller has already reported as ``multipv
        1`` from outside this tree -- a carried mate): emit only ``multipv
        2..N``, this tree's lines ranked as an in-search set led by that move
        ranks them, minus that move's own line, and only lines whose first
        move this tree searched (an unvisited child's Q is the default, not a
        searched score). Fewer such moves, fewer lines; none, no lines.

        ``note`` (e.g. the tree-full stop reason) is appended to the first
        line's ``string`` field, so it reaches the GUI log next to the PV.

        ``lead_move`` (the final emission of ``run``): rank this root move
        first (see ``_multipv_lines``), and emit nothing when the previous
        emission of this ``run`` already showed exactly these lines.

        When ``self._multi_pv`` == 1 the ``multipv`` field is omitted
        (classic single-PV UCI). When > 1 each line gets ``multipv 1..N``.
        When ``self._show_wdl`` is on and the root NN eval has been cached,
        each line also gets a ``wdl W D L`` field derived from its Q plus
        the root's NN draw-rate estimate.
        """
        assert self._tree is not None
        assert self._root_id is not None
        # A ponder phase ranks the predicted reply first (`run`'s
        # ``info_lead_move``); otherwise the final emission's ``lead_move``.
        rank_lead = after_line or getattr(self, "_info_lead_move", None) or lead_move
        lead_action = None if rank_lead is None else _uci_to_index(root, rank_lead)
        escape: int | None = None
        if rank_lead is None:
            # An in-search line leads with the move the result would play NOW:
            # `Engine` publishes this line's first move as the deadline
            # watchdog's answer (`_pv_snapshot`), so a visit leader here was a
            # second chooser -- a stalled clocked go answered it instead of the
            # Gumbel survivor, the longest loss or the drawing escape.
            escape, lead_action = self._in_search_lead(root, allowed_root_indices)
        width = self._multi_pv
        if after_line is not None:
            # Rank the searched others only: the order of an in-search set led
            # by ``after_line``, minus that line, renumbered after it.
            actions, visits = self._tree.get_children_visits(self._root_id)
            allowed_root_indices = {
                int(a) for a, v in zip(actions.tolist(), visits.tolist(), strict=True)
                if v > 0 and int(a) != lead_action
                and (allowed_root_indices is None or int(a) in allowed_root_indices)
            }
            if not allowed_root_indices or width < 2:
                return
            width, lead_action = width - 1, None
        lines = _multipv_lines(
            self._tree,
            self._root_id,
            width,
            root_q,
            allowed_root_indices=allowed_root_indices,
            lead_action=lead_action,
        )
        if escape is not None:
            # The escape is not a tree child (a pruned draw): its line is the
            # move alone, scored as the exact draw it is (below).
            shifted = [(rank + 1, q, pv) for rank, q, pv in lines]
            lines = [(1, 0.0, [escape]), *shifted[:max(1, self._multi_pv) - 1]]
        if after_line is not None:
            lines = [(rank + 1, q, pv) for rank, q, pv in lines]
        if not lines:
            return
        if after_line is None:
            key = _pv_info_key(self._tree, self._root_id, total_nodes, lines)
            # The final emission repeats nothing already shown -- unless it
            # carries a new note (a stop's reason, #1747's measurement): when
            # the stopping chunk also hit the periodic emission, returning here
            # dropped the note (Codex P2 on #1766).
            new_note = note is not None and note != self._last_pv_info_note
            if lead_move is not None and not self._is_new_pv_emission(key) and not new_note:
                return
            self._last_pv_info_key = key
            self._last_pv_info_note = note
        emit_multipv = self._multi_pv > 1
        tbhits = tb_probe.hits if tb_probe is not None else 0
        draw_rate = (
            _root_draw_rate(self._root_wdl_logits[0])
            if self._show_wdl and self._root_wdl_logits is not None
            else 0.0
        )
        # Pool batch statistics are a diagnostic: UCI `debug on` only. Whatever
        # string survives is printed on its own `info string` line after the
        # PV line (`format_info`), never after `pv` on it.
        pucv_info: str | None = None
        if uci_debug_enabled():
            pucv_info = _pucv_stats_string(
                self.last_multi_gpu_pucv_stats(),
                pending_mode=self._pucv_vloss_mode,
                search=self._pool_search_counts,
            )
            if pucv_info is None:
                pucv_info = _single_pucv_cache_stats_string(
                    self.last_single_pucv_cache_stats(),
                    pending_mode=self._pucv_vloss_mode,
                )
        if note is not None:
            pucv_info = note if pucv_info is None else f"{pucv_info}; {note}"
        hashfull = self._hashfull_permille()
        root_key = _board_root_key(root)
        walk = _MateWalk()
        mates = _proven_line_mates(
            self._tree, self._root_id, root, [pv_idx[0] if pv_idx else None for _, _, pv_idx in lines],
            root_key, walk,
        )
        # A line with a mate score shows the line that delivers it.
        lines = [
            (rank, q, (_mate_line_pv(self._tree, self._root_id, root, pv_idx[0], mate, walk)
                       if pv_idx else None) or pv_idx)
            for (rank, q, pv_idx), mate in zip(lines, mates, strict=True)
        ]
  # seldepth is the deepest PV any emitted line reaches, kept monotonic across
  # the search so it climbs like a real selective-depth counter.
        self._seldepth = max(
            self._seldepth, max((len(pv_idx) for _, _, pv_idx in lines), default=0),
        )
        # A first move that ends the game in a draw on the board (stalemate,
        # insufficient material) scores exactly 0, whatever the tree's Q says.
        lines = [
            (rank, 0.0, pv_idx)
            if pv_idx and mate is None and _board_line_is_draw(root, pv_idx[0], root_key)
            else (rank, q, pv_idx)
            for (rank, q, pv_idx), mate in zip(lines, mates, strict=True)
        ]
        # A first move the search never visited (the classic Gumbel path returns
        # a forced root's sole move without a simulation) has no searched score:
        # its Q is the root's network evaluation. Say so instead of passing it off
        # as a search result; an exact mate or draw on the board is reported as such.
        if (lines[0][2] and mates[0] is None
                and not _board_line_is_draw(root, lines[0][2][0], root_key)
                and _root_action_visits(self._tree, self._root_id, lines[0][2][0]) == 0):
            unsearched = (
                "move unsearched (0 visits): score is the network's evaluation "
                "of this position, not a search result"
            )
            pucv_info = unsearched if pucv_info is None else f"{unsearched}; {pucv_info}"
        for (rank, q, pv_idx), score_mate in zip(lines, mates, strict=True):
            uci_pv = _uci_pv(root, pv_idx)
            wdl = _q_to_wdl_permille(q, draw_rate) if self._show_wdl else None
            info_cb(
                nodes=total_nodes,
                elapsed_ms=elapsed_ms,
                score_cp=q_to_cp(0.5 * (q + 1.0)),
                pv=uci_pv,
                tbhits=tbhits,
                score_mate=score_mate,
                multipv=rank if emit_multipv else None,
                wdl=wdl,
                string=pucv_info if rank == 1 else None,
                hashfull=hashfull,
                seldepth=self._seldepth,
            )

    def _is_new_pv_emission(
        self, key: tuple[int, int, int, tuple[tuple[int, ...], ...]],
    ) -> bool:
        """False when ``key`` is what the last `_emit_pv_info` already showed."""
        return key != self._last_pv_info_key

    def set_max_tree_mb(self, mb: int) -> None:
        """Soft cap on the tree's resident footprint; 0 disables. Checked
        between chunks; the live tree's growth step follows immediately."""
        new_cap = max(0, int(mb)) * 1024 * 1024
        if new_cap != self._max_tree_bytes:
            self._recent_visits_per_ms = 0.0
            self._recent_bytes_per_visit = 0.0
        self._max_tree_bytes = new_cap
        self._sync_tree_growth_step()

    def set_tb_probe(self, probe) -> None:
        """Install (or replace, or clear with None) the Syzygy probe used for
        leaf-batch WDL overrides.

        Changing the probe invalidates the persistent MCTS tree wholesale —
        Q/N stats along every path were computed under the old evaluation
        source (NN-only vs TB-corrected), so reusing the tree would mix
        regimes and could back-propagate stale values. Simpler and correct
        to reset and let the next search rebuild from scratch."""
        self._tb_probe = probe
        self._tb_leaf_disabled_notice = None
        self.drop_tb_answers()
        self.reset_tree()

    def _drop_stale_tb_probe(self) -> None:
        """Before a search: drop a C leaf probe whose table set was replaced.

        Another engine in the process (or anything else calling ``_tb_ext``)
        re-initialised or freed the one C table set after this probe was
        built. ``probe_wdl_batch`` already refuses such a probe atomically (no
        leaf is answered from the new set); this makes it visible and stops
        paying for refused batches. The tree goes too: it was grown with TB
        values from the old set. Same notice channel as the root shortcut.

        The notice is repeated before EVERY later search until ``SyzygyPath``
        is set again (like the refused-path line), so a GUI that logs only
        part of the session cannot miss that this engine plays without leaf
        tablebases. Re-installing automatically is not done: loading this
        engine's path again would re-initialise the one process-wide set and
        take it from the engine that loaded the newer one.
        """
        probe = self._tb_probe
        if isinstance(probe, CLeafProbe) and not probe.is_current():
            self.set_tb_probe(None)
            self._tb_leaf_disabled_notice = (
                "info string leaf tablebase probing disabled (the C Syzygy table set was "
                "re-initialised after it was installed); set SyzygyPath again to restore it")
            _log.warning("%s", self._tb_leaf_disabled_notice)
        if self._tb_leaf_disabled_notice is not None and self._tb_root_notice is not None:
            self._tb_root_notice(self._tb_leaf_disabled_notice)

    def set_tb_root(
        self, root: RootTablebase | None, *, notice: Callable[[str], object] | None = None,
    ) -> None:
        """Install (or clear) the root DTZ shortcut. It answers a tablebase
        root before any tree exists, so the tree is left alone. Caller holds
        the search barrier, as for ``set_tb_probe``. ``notice`` prints an
        ``info string`` line (the engine's printer) when the shortcut has to
        be dropped mid-session."""
        with _TB_ROOT_LOCK:
            self._tb_root = root
        self._tb_root_notice = notice
        self.drop_tb_answers()

    def drop_tb_answers(self) -> None:
        """Forget a given-up root probe's answer (review E's P2-A / Codex on
        #1795): called when the table consumers are installed, replaced or
        cleared -- `SyzygyPath`, `Syzygy50MoveRule` (the same tables under
        another rule), a stale C set -- and at `ucinewgame`. The epoch in the
        record's key is the second line: a search already running computed
        its key under the old epoch, so a record it leaves behind can never
        be adopted or reused by a later go."""
        self._tb_epoch += 1
        self._tb_inflight = None
        screen = self._tb_screen
        self._tb_screen = None  # its classes came from the old tables / rule
        if screen is not None:
            screen.cancel()

    def quiesce_tb_screens(self, timeout_s: float) -> bool:
        """Cancel the give-up screen and wait at most ``timeout_s`` until no
        screen is inside a table look-up; whether none is. A `SyzygyPath`
        change calls it before taking the C table set's write lock, which
        would otherwise wait, unbounded, for a look-up stuck in C (#1838
        review). The screen is forgotten (the next go starts a new one, for
        the tables then loaded); the shortcut's epoch is left alone, since
        a refused change keeps the tables."""
        screen = self._tb_screen
        self._tb_screen = None
        if screen is not None:
            screen.cancel()
        deadline = time.monotonic() + max(0.0, timeout_s)
        live = [s for s in self._tb_screens_started if not s.done.is_set()]
        for s in live:
            if not s.done.wait(max(0.0, deadline - time.monotonic())):
                self._tb_screens_started = [x for x in live if not x.done.is_set()]
                return False
        self._tb_screens_started = []
        return True

    def set_tb_probe_gate(self, gate: TbProbeGate) -> None:
        """Share the engine's root-probe reservation (`tb_probe_gate`): the
        search's root shortcut and the engine's fallback table tier then
        never run two root probes at once (#1781)."""
        self._tb_gate = gate

    def _tb_shortcut_limit_ms(self, deadline: Deadline, *, unpriced: bool = False) -> float | None:
        """How long the search's root shortcut may wait for its probe (#1789):
        what is left of the go's deadline minus the reserve for the search
        that follows a give-up (`_tb_shortcut_reserve_ms`: the measured price
        of a minimal chunk plus 8 ms), but at least half of what is left;
        0.0 when nothing is left; None (no limit) without a deadline -- and
        on a search path whose leaves do not see the tables
        (`leaf_tb_inactive_mode`), where a give-up would search blind (review
        E, B-1): there the probe is waited for, stop still honoured."""
        remaining = deadline.remaining_ms()
        if remaining is None or self.leaf_tb_inactive_mode() is not None:
            return None
        if remaining <= 0:
            return 0.0
        reserve = _TB_SHORTCUT_RESERVE_MS if unpriced else self._tb_shortcut_reserve_ms()
        return max(remaining - reserve, remaining / 2.0)

    def _tb_shortcut_reserve_ms(self) -> float:
        """What a give-up leaves the search: this process's measured minimal
        chunk plus `_TB_SHORTCUT_FINISH_MS`; `_TB_SHORTCUT_RESERVE_MS` (a 5090
        minimal chunk plus the finish) before one is timed or when the price
        is not a positive number."""
        try:
            price = self.fastest_min_chunk_ms()
        except Exception:
            price = None
        if not isinstance(price, (int, float)) or isinstance(price, bool) or not price > 0.0:
            return _TB_SHORTCUT_RESERVE_MS
        return float(price) + _TB_SHORTCUT_FINISH_MS

    def leaf_tb_inactive_mode(self) -> str | None:
        """The realized search path whose leaves never see the installed Syzygy probe.

        All five currently wired search paths receive ``tb_probe``. Keep an
        unknown future path visible until its leaf transport is implemented.
        ``None`` when no probe is installed or a leaf-enabled path is active.
        """
        if self._tb_probe is None:
            return None
        path = self.realized_search_path()
        return None if path in ("gumbel", "pucv", "pucv_pool", "rpg") else path

    def advance_root(self, root: Position, moves: Sequence[str]) -> bool:
        """Descend the current tree by ``moves`` (UCI) plies, making the
        last-reached node the new root. ``root`` is the position BEFORE the
        first move (#1831 slice 5: the engine's `Position`); each move is
        played on a local copy, which names its action index. A move that is
        not legal there falls off the tree.

        Returns True if the whole walk succeeded (tree reusable), False if any
        step fell off the expanded tree, or the new root is unexpanded or carries
        a solved status its children do not re-derive (``_reroot_refusal``);
        the caller must then call ``reset_tree``. Root-parallel Gumbel keeps no
        tree across moves: False, except True for an identical position
        re-sent (no move), with the tree dropped and the root eval kept.

        Rerooting in place only repoints ``self._root_id`` — the discarded
        sibling subtrees stay in the arena, so the footprint climbs across a
        game. Under a Hash cap the keep / compact / rebuild decision is
        scheduled for the next ``run()``, which knows the move budget, charges
        any compaction to the move clock and bounds its cost (see
        ``_resolve_pending_compaction``).
        """
        if self._rpg_pool is not None:
  # Root-parallel Gumbel v1: no cross-move tree reuse — fresh per-candidate
  # arenas each move (design §2 "Tree reuse across moves", v1 scope).
  # An identical position re-sent (no move; the engine has matched its FEN
  # and history) keeps its root eval, as the other paths' no-move reuse
  # does: an unsearched answer's `root_policy` tier reads it (#1729). The
  # tree is still dropped, so the next search builds fresh arenas.
            if not moves and self._tree_fen is not None and self._tree_fen == root.fen():
                kept = (self._root_pol_logits, self._root_wdl_logits, self._root_pol_key,
                        self._root_wdl_tb_probed)
                fen = self._tree_fen
                self.reset_tree()
                self._tree_fen = fen
                if kept[2] == fen:
                    (self._root_pol_logits, self._root_wdl_logits, self._root_pol_key,
                     self._root_wdl_tb_probed) = kept
                return True
            return False
        if self._tree is None or self._root_id is None or self._root_id < 0:
            return False
        if self._tree_fen != root.fen():
            # Not the tree's root (`child_bestmove` refuses the same): a walk
            # from it would graft another position's subtree. The caller resets.
            _warn_advance_root_mismatch(self._tree_fen, root.fen())
            return False
        b = root.copy(history=False)
        rid = self._root_id
        for uci in moves:
            try:
                idx = b.parse_uci(uci)
            except (MalformedMoveError, IllegalMoveError, PositionError):
                return False
            rid = self._tree.find_child(rid, idx)
            if rid < 0:
                return False
            b.push(idx)
  # The self-play reuse gate (`gumbel_c.py`, `is_expanded` + root context),
  # mirrored for the PUCT pool / pucv paths, which have none of their own.
  # A twofold repetition is a search terminal marked DRAW and never expanded,
  # and the mark is kept when the node becomes the root: the runner then
  # treated the root as solved with no child supporting it (a pool / pucv
  # root stayed DRAW through `go nodes 2000`; a hand-marked expanded node made
  # the classic runner play the repeating move with `score cp 0`). So refuse
  # (the caller resets the tree) a root that is unexpanded (nothing to reuse)
  # or whose solved status the kept subtree does not re-derive.
  # The root context needs no check here: reuse requires the same root FEN and
  # move prefix (`Engine._sync_tree_root`, ponderhit), so the history is equal
  # by construction. Before the next search, the bound board also lets
  # _revert_pre_root_draws check the history of a PUCT-built descendant.
        reason = _reroot_refusal(self._tree, int(rid))
        if reason is not None:
            self.reroots_refused[reason] = self.reroots_refused.get(reason, 0) + 1
            return False
  # The reuse decision is deferred to `run()`, which knows the move's time
  # budget and runs under its clock (see `_resolve_pending_compaction`). Even a
  # half-empty arena can starve this move if it grows faster than the room left.
        self._compaction_pending = self._max_tree_bytes > 0
        self._sync_tree_growth_step()
        self._root_id = rid
        self._tree_fen = b.fen()
        # No move: the same root, board and history (an identical `position`
        # re-sent). Its root NN eval still holds -- the at-once answer's
        # `root_policy` tier (#1729); everything else is re-derived as before.
        kept = (self._root_pol_logits, self._root_wdl_logits, self._root_pol_key,
                self._root_wdl_tb_probed)
        self._invalidate_root_caches()
        if not moves and kept[2] == self._tree_fen:
            (self._root_pol_logits, self._root_wdl_logits, self._root_pol_key,
             self._root_wdl_tb_probed) = kept
        return True

    def _resolve_pending_compaction(
        self, deadline: Deadline, optimum_ms: int | None, *,
        max_nodes: int | None = None, stop_sensitive: bool = False,
    ) -> str | None:
        """Carry out the keep / compact / rebuild decision ``advance_root``
        scheduled. Returns "kept" / "compacted" / "refused" / "rebuilt" (also
        ``last_reuse_decision``; inputs in ``last_reuse_inputs``), or None when
        nothing was pending.

        Inputs: arena footprint F, Hash H, compaction estimate
        ``est = F x _COMPACTION_MS_PER_GIB``, and the last search's growth
        rate under the current configuration: v visits/ms and b bytes/visit
        (r = v*b bytes/ms). The kept subtree holds N_k root visits, i.e.
        ``K = min(F, N_k * b)`` bytes after compaction.

        Time-budgeted search (``optimum_ms`` or a deadline). B = the budget
        (``optimum_ms``, else the deadline's remaining time); T = the horizon
        the search may really run for room purposes: the hard deadline's
        remaining time when there is one (a clocked search often runs past its
        optimum toward the hard deadline), else B. ``carried = min(B, N_k/v)``.
        Pick the largest projected effective search time; ties prefer keep,
        then compact:
        - keep:    carried + min(T, (H - F) / r)
        - compact: carried + min(T - est, (H - K) / r), only if est <= B and
                   the compaction transient fits (see below)
        - rebuild: min(T, H / r)
        No rate yet: compact if ``est <= 5% x B``.

        No time budget:
        - ponder / ``go infinite`` (``stop_sensitive``): compact only if
          ``est <= _STOP_SENSITIVE_COMPACTION_MAX_MS`` (stop cannot interrupt it);
        - ``go nodes N``: keep while ``F + N*b <= H`` (the move fits), else compact
          (no clock, so the cost only delays the start); without a rate keep
          below H/2;
        - ``go depth``: keep below H/2, else compact.

        A compaction is never chosen when ``F + transient > H + margin``
        (``_compaction_transient_bytes``). Whatever is not decided above (or a
        compaction ruled out) keeps the tree below 3/4 H and rebuilds above.
        """
        if not self._compaction_pending:
            return None
        self._compaction_pending = False
        tree, rid = self._tree, self._root_id
        if tree is None or rid is None or rid < 0 or self._max_tree_bytes <= 0:
            return None
        hash_bytes = float(self._max_tree_bytes)
        footprint = float(self._tree_footprint_bytes())
        est_ms = footprint / float(1 << 30) * _COMPACTION_MS_PER_GIB
        budget = optimum_ms if optimum_ms is not None else deadline.remaining_ms()
        hard = deadline.remaining_ms()
        horizon = float(max(budget, hard)) if budget is not None and hard is not None else (
            None if budget is None else float(budget)
        )
        v, b = self._recent_visits_per_ms, self._recent_bytes_per_visit
        carried_visits = float(self._kept_subtree_visits())
        kept_bytes = min(footprint, carried_visits * b) if b > 0.0 else footprint
        transient = self._compaction_transient_bytes(footprint, kept_bytes)
        can_compact = footprint + transient <= hash_bytes + _COMPACTION_TRANSIENT_MARGIN_BYTES
        inputs: dict[str, float] = {
            "footprint": footprint, "hash": hash_bytes, "est_ms": est_ms,
            "budget_ms": -1.0 if budget is None else float(budget),
            "horizon_ms": -1.0 if horizon is None else horizon,
            "visits_per_ms": v, "bytes_per_visit": b, "kept_bytes": kept_bytes,
            "transient_bytes": transient, "can_compact": float(can_compact),
        }
        decision = ""
        if budget is not None and horizon is not None and v > 0.0 and b > 0.0:
            rate = v * b
            carried = min(float(budget), carried_visits / v)
            options = [
                ("kept", carried + min(horizon, max(0.0, hash_bytes - footprint) / rate)),
                ("compacted", carried + min(max(0.0, horizon - est_ms),
                                            max(0.0, hash_bytes - kept_bytes) / rate)),
                ("rebuilt", min(horizon, hash_bytes / rate)),
            ]
            inputs["carried_ms"] = carried
            inputs.update({f"eff_{name}_ms": eff for name, eff in options})
            if not can_compact or est_ms > float(budget):
                options = [o for o in options if o[0] != "compacted"]
            choice = options[0]
            for option in options[1:]:
                if option[1] > choice[1] + 1.0:  # 1 ms tolerance: ties keep the earlier option
                    choice = option
            decision = choice[0]
        elif budget is not None:
            if est_ms <= _COMPACTION_BUDGET_FRACTION * float(budget):
                decision = "compacted"
        elif stop_sensitive:
            if est_ms <= _STOP_SENSITIVE_COMPACTION_MAX_MS:
                decision = "compacted"
        elif max_nodes is not None and b > 0.0:
            decision = "kept" if footprint + float(max_nodes) * b <= hash_bytes else "compacted"
        else:
            decision = "kept" if footprint < 0.5 * hash_bytes else "compacted"
        if decision == "compacted" and not can_compact:
            decision = ""
        if not decision:
            decision = "kept" if footprint < _KEEP_UNCOMPACTED_FRACTION * hash_bytes else "rebuilt"
        if decision == "compacted":
            new_rid = int(tree.compact_to_subtree(int(rid), int(self._max_tree_bytes)))
            if new_rid < 0:
                decision = "refused"
                self.reset_tree()
            else:
                self._root_id = new_rid
                self._invalidate_root_caches()
        elif decision == "rebuilt":
            self.reset_tree()
        self.last_reuse_decision = decision
        self.last_reuse_inputs = inputs
        return decision

    def _compaction_transient_bytes(self, footprint: float, kept_bytes: float) -> float:
        """Extra resident bytes while ``compact_to_subtree`` runs: the new child
        arrays (2 x int32 per kept child, pro rata of the arena's children) and
        the CBoard owner map (int32 per cached board), allocated before the old
        arrays are freed."""
        if self._tree is None or footprint <= 0.0:
            return 0.0
        stats = self._tree.memory_stats()
        kept_frac = min(1.0, kept_bytes / footprint)
        return 8.0 * float(stats["child_count"]) * kept_frac + 4.0 * float(stats["cb_pool_count"])

    def _kept_subtree_visits(self) -> int:
        """Root visits already searched under the current (rerooted) root."""
        if self._tree is None or self._root_id is None or self._root_id < 0:
            return 0
        _, visits = self._tree.get_children_visits(int(self._root_id))
        return int(np.asarray(visits, dtype=np.int64).sum())

    def _record_growth_rate(self, visits: int, nodes_before: int, search_ms: float) -> None:
        """Remember this search's visits/ms and resident bytes per visit for
        the next move's reuse decision (``_resolve_pending_compaction``).
        Bytes per visit = nodes added per visit x the arena's footprint per
        node, which is smooth where footprint growth itself is step-quantised."""
        if visits < _REUSE_RATE_MIN_VISITS or search_ms <= 0.0 or self._tree is None:
            return
        node_count = self._tree_node_count()
        added = node_count - nodes_before
        if added <= 0 or node_count <= 0:
            return
        self._recent_visits_per_ms = float(visits) / search_ms
        self._recent_bytes_per_visit = (
            float(added) / float(visits) * self._tree_footprint_bytes() / float(node_count)
        )

    def _try_tb_shortcut(
        self,
        root: Position,
        deadline: Deadline,
        info_cb: InfoCallback | None,
        *,
        include_ponder: bool,
        allowed_root_indices: set[int] | None = None,
        report: bool = False,
        stop_event: threading.Event | None = None,
    ) -> SearchResult | None:
        """If TB knows the answer at root, return DTZ-optimal move directly.

        MCTS picks by visits — in a TB-win with Q=1.0 everywhere that reduces
        to "most-popular NN prior" and yields valid but DTZ-suboptimal play.
        Bypassing MCTS here is a correctness win, not just a speed win.
        ``allowed_root_indices`` (UCI ``searchmoves``): the DTZ-optimal move
        among those, and the kept tree's lines keep to them too (#1740).
        Both answer under the same history rule (`RootTablebase.pick`, #1748):
        a win the opponent can turn into a threefold with one reply gives way
        to another win of its class, or is played with a draw score when none
        exists. Neither declines to a search on history.

        ``report`` (the search's own call): under UCI ``debug on``, a
        ``debug: tb_shortcut`` line (`_tb_shortcut_debug_line`) whenever the
        C root entry was reached or the bounded probe gave way, printed
        before the answer's info line.

        ``stop_event`` (the search's own call, #1789): the probe runs on a
        helper reserved through the engine's `TbProbeGate`, waited at most
        `_tb_shortcut_limit_ms` of the go's deadline (no limit without one)
        and given up on at ``stop``. A probe still pending from an earlier
        go is not waited for (#1781) -- unless it is THIS root's (the ponder
        phase's, after `ponderhit`), whose answer it waits for or reuses
        (`_TbInflight`; review E's P2-2 on #1795). Given up on, the root is SEARCHED: the
        search's leaf probes still see the tables, so the root's children
        carry their exact WDL. A probe that returns in time gives exactly
        the inline answer (the same call on a copy with the move stack).
        """
        tb_root = self._tb_root
        if tb_root is None:
            return None
        allowed = (
            None if allowed_root_indices is None
            else frozenset(uci for uci, action in zip(root.legal_moves(), root.legal_actions(), strict=True)
                           if action in allowed_root_indices)
        )
        want_line = report and uci_debug_enabled() and self._tb_root_notice is not None
        bounded = stop_event is not None
        key = _tb_root_key(root, allowed_root_indices, include_ponder, self._tb_epoch) if bounded else None
        previous = self._tb_inflight if bounded else None
        men = _men(root)
        # The tables get the root with the history they can read
        # (`tables_root`): built only for a root within the tables' men, the
        # first check of `RootTablebase.move_dtz`, which answers None above it
        # without probing (so no line, no screen, as before).
        tables = tables_root(root) if men <= tb_root.tables.largest else None
        if bounded:
            # Only this root's own probe may ever be adopted or reused.
            self._tb_inflight = previous if previous is not None and previous.key == key else None
            screen = self._tb_screen
            if screen is not None and (tables is None or not screen.matches(tables)):
                screen.cancel()  # another root: its helper ends after its current look-up
                self._tb_screen = None
        if tables is None or (bounded and not tb_root.could_answer(tables)):
            return None  # never sent to C: no helper, no line
        # The helper thread gets its own copies (a `Position` fills its tables
        # lazily, so no two threads may read one).
        probe_tables = tables.copy() if bounded else tables
        probe_root = root.copy() if bounded else root
        # The record a give-up leaves behind (bounded only). Whichever of the
        # helper and the caller comes second under its lock carries the C
        # numbers: the caller's line if the probe had just returned, else the
        # helper's own `late_return` line on stderr.
        record = _TbInflight(key if key is not None else ())

        def probe() -> tuple[SearchResult | None, RootProbeStats | None]:
            collect = collecting_root_probe_stats() if want_line else contextlib.nullcontext(None)
            probe_started = time.perf_counter()
            result: SearchResult | None = None
            with collect as pstats:
                try:
                    result = _try_tb_root_bestmove(probe_tables, probe_root, tb_root,
                                                   include_ponder=include_ponder, allowed=allowed)
                    return result, pstats
                finally:
                    with record.lock:
                        record.result = result
                        record.stats = pstats
                        late = record.gave_up
                        record.returned.set()
                    if late and pstats is not None:
                        _report_late_shortcut_line(_tb_shortcut_debug_line(
                            pstats, men, time.perf_counter() - probe_started,
                            outcome="late_return", ponder=include_ponder))

        outcome = "error"  # anything raised other than the handled cases below
        stats: RootProbeStats | None = None
        limit_ms: float | None = None
        short: SearchResult | None = None
        gave_up = False
        started = time.perf_counter()
        try:
            try:
                if not bounded:
                    short, stats = probe()
                    status = "done"
                else:
                    assert stop_event is not None
                    if allowed_root_indices is not None and self._installed_chunk_route() != "classic":
                        limit_ms = self._tb_shortcut_limit_ms(deadline, unpriced=True)
                    else:
                        limit_ms = self._tb_shortcut_limit_ms(deadline)
                    reuse = self._tb_inflight
                    if reuse is not None and reuse.returned.is_set():
                        # Returned since it was given up: its answer, if any
                        # and not yet used, is this root's exact answer.
                        short = reuse.take()
                        if short is None:
                            reuse = self._tb_inflight = None  # used or empty: probe afresh (warm now)
                    if short is not None:
                        status = "reused"
                    elif reuse is not None:
                        # The same root's probe is still in flight (the ponder
                        # phase gave it up at `ponderhit`): wait for IT within
                        # this phase's limit instead of skipping behind it.
                        # A give-up is named as in `TbProbeGate.run_bounded`.
                        until = None if limit_ms is None else time.monotonic() + limit_ms / 1000.0
                        if limit_ms != 0.0 and reuse.wait(
                                None if limit_ms is None else limit_ms / 1000.0, stop_event):
                            short = reuse.take()
                            status = "reused" if short is not None else "reused_none"
                        else:
                            status = "no_time" if limit_ms == 0.0 else (
                                "timeout" if until is not None and time.monotonic() >= until else "stopped")
                            gave_up = True  # still adoptable by this go's search
                    elif limit_ms == 0.0:
                        status = "no_time"
                    else:
                        status, value = self._tb_gate.run_bounded(
                            probe, None if limit_ms is None else limit_ms / 1000.0, stop=stop_event)
                        if status == "done":
                            short, stats = value
                        elif status in ("timeout", "stopped"):
                            with record.lock:
                                record.gave_up = True
                                stats = record.stats  # it returned just after the give-up
                            gave_up = True
                            self._tb_inflight = record
                left_ms = deadline.remaining_ms()
                if status == "stopped" and left_ms is not None and left_ms <= 0:
                    status = "timeout"  # the go's own timer set the event, not a `stop`
                outcome = (status if status != "done"
                           else "answered" if short is not None
                           else "refused" if stats is not None and stats.refused
                           else "none")
                if outcome == "reused_none":
                    outcome = "none"
            except RootTablebaseError:
                outcome = "disabled"
                raise
            finally:
                if bounded and (gave_up or outcome in ("no_time", "skipped_pending")):
                    # No table answer for this go: the give-up screen (#1795)
                    # for the unsearched answers. It takes no root mutex, so
                    # it also runs behind another root's pending probe.
                    self._start_tb_screen(tables, tb_root)
                if stats is None and not gave_up and outcome not in ("reused", "none"):
                    # The probe raised (its numbers never came back as a value),
                    # on this thread or a helper that has returned.
                    stats = record.stats
                notice = self._tb_root_notice
                if want_line and notice is not None and (
                        (stats is not None and stats.root_probes > 0) or (bounded and outcome != "none")):
                    _report_shortcut_line(notice, _tb_shortcut_debug_line(
                        stats or RootProbeStats(), men, time.perf_counter() - started,
                        outcome=outcome, ponder=include_ponder, limit_ms=limit_ms))
        except RootTablebaseError as exc:
            # The C table set changed under this handle (another engine in the
            # process re-loaded or freed it). Never answer from it: drop the
            # shortcut, say so once, and search this root normally.
            # Only THIS handle: a probe the busy-worker fallback abandoned can
            # fail late, after `SyzygyPath` installed a new one (#1775, Codex).
            with _TB_ROOT_LOCK:  # compare-and-clear, atomic with `set_tb_root`
                if self._tb_root is not tb_root:
                    return None
                self._tb_root = None
            message = (f"info string root tablebase shortcut disabled ({exc}); "
                       "answering without it; set SyzygyPath again to restore it")
            _log.warning("%s", message)
            if self._tb_root_notice is not None:
                self._tb_root_notice(message)
            return None
        if short is None:
            return None
        self._emit_tb_answer_info(info_cb, root, short, deadline, allowed_root_indices)
        return short

    def _start_tb_screen(self, tables: Position, tb_root: RootTablebase) -> None:
        """Start the give-up screen (`tb_screen`, #1795) of ``tables`` (the
        root as `tables_root` builds it; the screen takes its own copy)
        unless one for it is already running or done. Never raises: the
        screen is a safety net for the unsearched answers, not part of the
        search."""
        screen = self._tb_screen
        if screen is not None and screen.matches(tables):
            return
        try:
            self._tb_screen = TbScreen(
                tables, tb_root, self._prior_order, self._tb_screen_problem,
            ).start()
            self._tb_screens_started = [
                s for s in self._tb_screens_started if not s.done.is_set()
            ] + [self._tb_screen]
        except Exception:
            _log.debug("tablebase screen not started", exc_info=True)
            self._tb_screen = None

    def _tb_screen_problem(self, kind: str, exc: BaseException) -> None:
        """A give-up screen's failure (`TbScreen`): ``order`` -- the prior
        order raised a data error and the screen went on in generation order
        -- or ``failed`` -- anything else, which ended the screen. Counted per
        engine (`tb_screen_problems`) and logged with its traceback the first
        time each kind happens in this engine, never again: a malformed prior
        repeats on every screened move and every give-up. Runs on the
        screen's helper thread."""
        problems = getattr(self, "_tb_screen_problems", None)
        lock = getattr(self, "_tb_screen_problem_lock", None)
        if problems is None or lock is None:  # a bare worker built without __init__
            problems, lock = self._tb_screen_problems, self._tb_screen_problem_lock = {}, threading.Lock()
        with lock:
            seen = problems.get(kind, 0)
            problems[kind] = seen + 1
        if not seen:
            _log.warning(
                "tablebase give-up screen: %s (%s: %s); logged once per engine. Every "
                "occurrence is counted: `debug on` shows engine_order_errors= / "
                "engine_screen_failures= on the tb_screen line beside each unsearched answer",
                "the prior order raised, so it screened in generation order" if kind == "order"
                else "it failed and stopped", type(exc).__name__, exc, exc_info=exc,
            )

    def tb_screen_problems(self) -> dict[str, int]:
        """How often this engine's give-up screens failed, by kind
        (`_tb_screen_problem`)."""
        with self._tb_screen_problem_lock:
            return dict(self._tb_screen_problems)

    def _prior_order(self, root: Position, moves: Sequence[str]) -> list[str] | None:
        """``moves`` (UCI) by the cached root prior, best first (ties keep
        their order), or None before the root eval of ``root`` is cached
        (the screen asks again later). Runs on the screen's helper, on its
        own copy of the root."""
        logits = self._root_pol_logits
        if logits is None or self._root_pol_key != root.fen():
            return None
        # A row that cannot give an order raises ValueError (`ORDER_DATA_ERRORS`),
        # so the screen counts it instead of reading a silent generation order
        # (#1884 review): not numbers (numpy's TypeError, converted here and
        # only here -- a TypeError anywhere else is a programming error), not
        # exactly one position's row, or any NaN (NaN keys sort arbitrarily).
        try:
            raw = np.asarray(logits, dtype=np.float32)
        except TypeError as exc:
            raise ValueError(f"the cached root prior is not numeric ({exc})") from exc
        full = np.asarray(_policy_logits_to_full(raw, cfg=self._cfg), dtype=np.float32)
        if full.ndim != 2 or full.shape[0] != 1:
            raise ValueError(f"the cached root prior is not one position's row: shape {full.shape}")
        row = full.reshape(-1)
        if np.isnan(row).any():
            raise ValueError("the cached root prior holds NaN: it orders nothing")

        def prior(move: str) -> float:
            idx = root.parse_uci(move)
            return float(row[idx]) if 0 <= idx < row.size else -np.inf

        return sorted(moves, key=prior, reverse=True)

    def tb_screen_refutes(self, root: Position | chess.Board, move: str) -> bool:
        """True when the give-up screen of ``root`` has shown ``move`` to
        drop the root's tablebase class (`TbScreen.refutes`)."""
        screen = self._tb_screen
        return screen is not None and screen.refutes(_as_position(root), move)

    def tb_screen_refuted(self, root: Position | chess.Board) -> frozenset[str]:
        """Every move the give-up screen of ``root`` has shown to drop its
        tablebase class, in one call (`TbScreen.refuted_moves`): empty with
        no screen of ``root``. The unsearched tiers ask once per answer, not
        once per legal move."""
        screen = self._tb_screen
        return frozenset() if screen is None else screen.refuted_moves(_as_position(root))

    def tb_screen_bestmove(
        self, root: Position | chess.Board, *, searchmoves: tuple[str, ...] = (),
    ) -> str | None:
        """The first move the give-up screen of ``root`` has shown to keep
        its tablebase class (inside ``searchmoves`` when given), or None.
        The tier after the root policy (`Engine._unsearched_move`): read only
        when no prior is cached for ``root``. The screen keeps the order of
        the list it is handed: ``root``'s legal moves in `Position`'s action
        order."""
        root = _as_position(root)
        screen = self._tb_screen
        if screen is None or not screen.matches(root):
            return None
        allowed = _allowed_root_indices(root, searchmoves)
        legal = [uci for uci, action in zip(root.legal_moves(), root.legal_actions(), strict=True)
                 if allowed is None or action in allowed]
        kept, why = screen.restrict(root, legal)
        return kept[0] if why == "keeping" else None

    def tb_screen_note(self, root: Position | chess.Board) -> str | None:
        """The screen's state for a `debug on` line, or None (no screen of
        ``root``)."""
        screen = self._tb_screen
        if screen is None or not screen.matches(_as_position(root)):
            return None
        # The engine-wide counts (`tb_screen_problems`) -- what the once-only
        # WARNING points the operator to -- beside this screen's own state.
        problems = self.tb_screen_problems()
        return (f"{screen.describe()} engine_order_errors={problems.get('order', 0)} "
                f"engine_screen_failures={problems.get('failed', 0)}")

    def _emit_tb_answer_info(
        self, info_cb: InfoCallback | None, root: Position, short: SearchResult,
        deadline: Deadline, allowed_root_indices: set[int] | None,
    ) -> None:
        """The root tablebase answer's own `info` line (and MultiPV 2..N from a
        kept tree of this position)."""
        if info_cb is None:
            return
  # TB-decisive positions get saturated cp; no per-line q to derive
  # a wdl, so we omit the wdl field.
        info_cb(
            nodes=short.nodes,
            elapsed_ms=deadline.elapsed_ms(),
            score_cp=short.score_cp,
            pv=short.pv,
            tbhits=short.tbhits,
            score_mate=short.score_mate,
            multipv=1 if self._multi_pv > 1 else None,
            wdl=None,
  # TB shortcut bypasses MCTS, so there is no tree to report fill for.
            hashfull=None,
            seldepth=len(short.pv),
        )
        if self._kept_tree_can_follow():
            self._emit_kept_tree_lines_after(
                info_cb, root, short, deadline, allowed_root_indices,
            )

    def _adopt_late_tb_answer(
        self, key: tuple[Any, ...], root: Position, info_cb: InfoCallback | None,
        deadline: Deadline, allowed_root_indices: set[int] | None,
    ) -> SearchResult | None:
        """This go's given-up root probe's answer, if its helper has returned
        with one since (review E's P2-1 on #1795): called between the search's
        chunks and once more just before its result is returned, so only an
        answer that lands BEFORE the bestmove is adopted -- the result goes
        out through the same answer-once claim as any search result, so a
        `stop` or the watchdog's answer racing it still yields one bestmove.
        Emits the answer's `info` line (and, under `debug on`, an
        `outcome=adopted` line); None otherwise."""
        inflight = self._tb_inflight
        if inflight is None or inflight.key != key:
            return None
        short = inflight.take()
        if short is None:
            return None
        notice = self._tb_root_notice
        if uci_debug_enabled() and notice is not None:
            _report_shortcut_line(notice, (
                f"info string debug: tb_shortcut outcome=adopted men={_men(root)} "
                f"ms={deadline.elapsed_ms():.3f} move={short.bestmove_uci}"))
        self._emit_tb_answer_info(info_cb, root, short, deadline, allowed_root_indices)
        return short

    def _kept_tree_can_follow(self) -> bool:
        """A MultiPV answer that bypassed the search has a kept tree of this
        position to draw lines 2..N from (`run` drops a tree of another one)."""
        return self._multi_pv > 1 and self._tree is not None and self._root_id is not None

    def _emit_kept_tree_lines_after(
        self, info_cb: InfoCallback, root: Position, short: SearchResult,
        deadline: Deadline, allowed_root_indices: set[int] | None,
    ) -> None:
        """MultiPV 2..N after an answer that bypassed the search (a mate in one
        on the board, the root tablebase shortcut; #1728). A tree kept from an
        earlier search of this same position -- an analysis `go infinite`,
        then a limited `go` -- holds searched scores for other root moves, and
        #1713's rule prints them: the moves that tree visited, ranked after the
        answer, at the answer's node count; none for a move it never searched."""
        self._seldepth = 0
        self._emit_pv_info(
            info_cb, root, 0.0, short.nodes, deadline.elapsed_ms(), self._tb_probe,
            allowed_root_indices=allowed_root_indices, after_line=short.bestmove_uci,
        )

    def _root_cboard(self, root: Position) -> CBoard:
        """A fresh native board of ``root`` with its history
        (`Position.cboard`: what ``CBoard.from_board`` rebuilt from a
        python-chess move stack, without the walk).

        Every board the network sees in a search is this one or comes from it
        by `copy` and pushes, on every search path, so this is the one place
        that asks for `HistoryFill`: while fewer than seven earlier positions
        are known, the encoder shows the oldest known one in the missing
        frames. The board's own history, which the repetition rules and the
        50-move clock read, stays the real one."""
        cb = root.cboard()
        if self._history_fill and self._net_history_can_be_filled():
            cb.set_history_fill(True)
        return cb

    def _net_history_can_be_filled(self) -> bool:
        """The lc0_root encodings only. A legacy net's boards never get the
        flag, so its trees' contexts do not depend on it either."""
        return uses_lc0_root_history(self._cfg.input_history_encoding)

    def _ensure_root_eval_cached(self, root: Position, tb_probe) -> None:
        """Cache root NN eval once per search.

        The root position is the same every chunk; doing the eval once and
        passing pre_pol_logits/pre_wdl_logits into each chunk skips a ~1ms GPU
        call per chunk and lets us share the encoding across chunks.
        """
        if self._root_pol_logits is not None and self._root_wdl_logits is not None:
            if tb_probe is not None and not self._root_wdl_tb_probed:
                # Cached without the probe (the fresh-eval fallback's eval,
                # kept across an identical position): probe it now, so the
                # search's root starts from TB truth like a fresh eval's.
                wdl_np = np.asarray(self._root_wdl_logits, dtype=np.float32).copy()
                tb_probe.apply([self._root_cboard(root)], wdl_np)
                self._root_wdl_logits = wdl_np
                self._root_wdl_tb_probed = True
            return
        xs = np.empty(
            (1, input_plane_count(self._cfg.input_extra_features), 8, 8),
            dtype=np.float32,
        )
        root_cb = self._root_cboard(root)
        xs[0] = encode_cboard(
            root_cb,
            input_history_encoding=self._cfg.input_history_encoding,
            input_extra_features=self._cfg.input_extra_features,
        )
        rels = root_cb.compute_relations()[None, ...] if self._cfg.compute_relations else None
        pol, wdl = self._root_eval(xs, rels)
        pol_np = np.asarray(pol, dtype=np.float32)
        wdl_np = np.asarray(wdl, dtype=np.float32).copy()
  # Probe at root so score_cp reflects TB truth on the very first chunk's
  # info emission, before MCTS has back-propagated it.
        if tb_probe is not None:
            tb_probe.apply([root_cb], wdl_np)
        self._root_pol_logits = pol_np
        self._root_wdl_logits = wdl_np
        self._root_pol_key = root.fen()
        self._root_wdl_tb_probed = tb_probe is not None

    def _root_eval(
        self, xs: np.ndarray, rels: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One root evaluation: the primary, or a surviving pool device.

        In multi-GPU PUCV mode the primary lives on ``devices[0]`` beside that
        device's pool worker. If it raises while the pool still has a live
        device, the root prior comes from the pool instead (announced once),
        so losing the first GPU does not cost every later move its search.
        Without a live pool the primary's error propagates unchanged.
        """
        source = self._rows_source()
        primary_failed = getattr(self, "_primary_failed", False)
        if not (primary_failed and source is not None):
            ev = self._evaluator
            try:
                if rels is not None:
                    return self._primary_call(lambda: ev.evaluate_encoded(xs, relations=rels))
                return self._primary_call(lambda: ev.evaluate_encoded(xs))
            except Exception as exc:
                if source is None:
                    raise
                self._note_primary_failed(exc)
        source = self._rows_source()
        if source is None:
            raise RuntimeError(f"{MULTI_GPU_ALL_DEVICES_FAILED} (primary and every pool device)")
        try:
            if source is self._pucv_pool:
                return source.evaluate_root(xs, rels)
            # Nothing else progresses while the search waits on its root
            # evaluation: a stuck group is dropped at the idle-survivor
            # threshold when another group can take the batch.
            return source.evaluate_rows(xs, rels, idle_limit=True)
        finally:
            self._flush_device_notes()

    def _rows_source(self) -> Any:
        """What can evaluate rows on surviving devices' own threads once the
        primary is out: the live multi-GPU PUCV pool, else the root-parallel
        Gumbel pool (searching, or kept after retirement to serve the classic
        path); None when there is neither (single device, or all dead)."""
        pool = getattr(self, "_pucv_pool", None)
        n_pool = getattr(pool, "n_devices", 0) if pool is not None else 0
        if isinstance(n_pool, int) and n_pool > 0:
            return pool
        for rpg in (getattr(self, "_rpg_pool", None), getattr(self, "_rpg_rows_pool", None)):
            n = getattr(rpg, "n_devices", 0) if rpg is not None else 0
            if isinstance(n, int) and n > 0:
                return rpg
        return None

    def _primary_call(self, fn: Callable[[], Any]) -> Any:
        """One primary-evaluator call. With a live multi-GPU pool it runs on
        the primary's own thread under the pool's stall rule (the 1 s idle-
        survivor threshold: a surviving pool device can take over), so a
        primary that stops answering raises ``DeviceStalled`` instead of
        hanging the search thread. Without a live pool there is nothing to
        degrade onto and the call runs inline, exactly as before."""
        if self._rows_source() is None:
            return fn()
        runner = self._ensure_primary_runner()
        return runner.call(fn, limit_s=idle_survivor_threshold_s(runner.slowest_call_s), short=True)

    def _ensure_primary_runner(self) -> DeviceCallRunner:
        """The primary's call thread; built at pool install, never on a move's clock."""
        runner = getattr(self, "_primary_runner", None)
        if runner is None:
            # No Inductor TLS bootstrap: in pool mode the primary is eager (or
            # a CUDAOwnerDispatcher, which runs its calls on its own thread).
            runner = DeviceCallRunner(
                "primary", device=str(getattr(self, "_device", "") or "") or None, bootstrap=False,
            )
            runner.timing = True
            self._primary_runner = runner
        return runner

    def warm_primary_runner(self) -> None:
        """Run one root-sized call on the primary's guarded thread.

        The UCI engine calls this once the multi-GPU pool and the primary it
        guards are both installed (before ``readyok``): the thread's first
        device call (per-thread handle setup on a GPU) is not paid on a move's
        clock, and its stall limit is seeded from a measured call, as pool
        devices are. No-op without a pool beside the primary."""
        if self._rows_source() is None:
            return
        runner = self._ensure_primary_runner()
        if getattr(runner, "warmed", False):
            return
        ev = self._evaluator
        # The same inputs a real root evaluation sends (``_ensure_root_eval_cached``):
        # startpos encoded with this net's history encoding and extra planes,
        # plus relations when the net uses them -- so the warmed shape / graph
        # is the one real calls take.
        x = np.empty((1, input_plane_count(self._cfg.input_extra_features), 8, 8), dtype=np.float32)
        cb = startpos().cboard()
        x[0] = encode_cboard(
            cb,
            input_history_encoding=self._cfg.input_history_encoding,
            input_extra_features=self._cfg.input_extra_features,
        )
        rels = cb.compute_relations()[None, ...] if self._cfg.compute_relations else None

        def warm_call() -> Any:
            if rels is not None:
                return ev.evaluate_encoded(x, relations=rels)
            return ev.evaluate_encoded(x)

        try:
            runner.call(warm_call, limit_s=getattr(self, "_device_startup_timeout_s", None))
        except Exception as exc:
            # A primary that cannot answer one call at install is out from the
            # start: root evaluations go to the pool (announced at the first go).
            if self._rows_source() is not None:
                self._note_primary_failed(exc)
            else:
                _log.warning("primary warm call failed", exc_info=True)
            return
        runner.warmed = True

    def _restore_primary_if_recovered(self) -> None:
        """A primary dropped for a STALL whose late call came back clean is
        re-admitted at the next ``go`` (announced), like pool devices. One that
        raised, or was set aside with a failed device, stays out."""
        runner = getattr(self, "_primary_runner", None)
        if not getattr(self, "_primary_failed", False) or runner is None or not runner.restorable:
            return
        runner.restore()
        self._primary_failed = False
        self._primary_failure_reason = None
        self._device_notes = getattr(self, "_device_notes", None) or []
        self._device_notes.append(
            "multi-GPU RESTORED: the primary (root-eval) evaluator answered again after its "
            "stall; root evaluations return to it"
        )

    def _note_primary_failed(self, exc: BaseException) -> None:
        """The primary raised or stalled beside a live pool: route root evals
        and ``searchmoves`` to the pool from now on; announce once."""
        if getattr(self, "_primary_failed", False):
            return
        wedge.note_device_fault("the primary evaluator failed", stall=isinstance(exc, DeviceStalled))
        self._primary_failed = True
        what = "stopped answering" if isinstance(exc, DeviceStalled) else "failed"
        reason = " ".join(f"{type(exc).__name__}: {exc}".split())[:160]
        self._primary_failure_reason = f"{what}: {reason}"
        _log.error("primary evaluator %s; root evals move to the pool", what, exc_info=exc)
        self._device_notes = getattr(self, "_device_notes", None) or []
        self._device_notes.append(
            f"WARNING multi-GPU DEGRADED: the primary (root-eval) evaluator {what} "
            f"({reason}); root evaluations and searchmoves now run on the surviving pool devices"
        )

    def _root_policy_move(
        self, root: Position, allowed_root_indices: set[int] | None,
    ) -> int | None:
        """The action id of the argmax of the CACHED root policy prior over
        ``root``'s legal moves; of equal logits, the lowest action id (the
        legal moves in `Position`'s action order).

        ``None`` when no root eval has been cached (the failure happened before
        or inside ``_ensure_root_eval_cached``), when the cache belongs to a
        different position than ``root``, or nothing survives the
        ``searchmoves`` filter. Pure bookkeeping — no evaluator call, no tree.
        """
        logits = self._root_pol_logits
        if logits is None or self._root_pol_key != root.fen():
            return None
  # The cached logits are the RAW head output (compact lc0_1858 on the
  # production net); the C path converts them exactly here before indexing by
  # policy index, so use the same converter rather than indexing raw.
        row = np.asarray(
            _policy_logits_to_full(np.asarray(logits, dtype=np.float32), cfg=self._cfg),
            dtype=np.float32,
        ).reshape(-1)
        best: int | None = None
        best_logit = -np.inf
        for idx in root.legal_actions():
            if allowed_root_indices is not None and idx not in allowed_root_indices:
                continue
            if idx < 0 or idx >= row.size:
                continue
            value = float(row[idx])
            if value > best_logit:
                best_logit = value
                best = idx
        return best

    def root_policy_bestmove(
        self, root: Position | chess.Board, *, searchmoves: tuple[str, ...] = (),
    ) -> str | None:
        """The net's own top root move from the cached prior, or ``None``,
        corrected by the root rules a search would apply (`_unsearched_root_move`).

        ``Engine`` calls this when a search raises, and the deadline watchdog
        before the first info line: the root NN eval is cached once per search
        before the first chunk runs, so on essentially every in-search failure
        the prior that would name a decent move is already in memory. Returning
        it instead of the engine's last resort -- the first legal move in
        `Position`'s action order (`Engine._legal_fallback_move`), effectively
        a random move -- is the whole point; see the U2 entry in the wave-4
        UCI audit.
        """
        root = _as_position(root)
        allowed = _allowed_root_indices(root, searchmoves)
        if allowed is not None and not allowed:
            return None
        move = self._unsearched_root_move(root, self._screen_allowed(root, allowed))
        return None if move is None else root.uci(move)

    def _screen_allowed(self, root: Position, allowed: set[int] | None) -> set[int] | None:
        """``allowed`` narrowed by the give-up screen of ``root`` (#1795):
        its keeping moves when it knows one, else every move it has not
        refuted; unchanged without a screen of ``root``, or when it has
        refuted every allowed move (`TbScreen.restrict`)."""
        screen = self._tb_screen
        if screen is None or not screen.matches(root):
            return allowed
        by_uci = dict(zip(root.legal_moves(), root.legal_actions(), strict=True))
        legal = [uci for uci, action in by_uci.items() if allowed is None or action in allowed]
        kept, why = screen.restrict(root, legal)
        if why == "none":
            return allowed
        return {by_uci[u] for u in kept}

    def _unsearched_root_move(
        self, root: Position, allowed_root_indices: set[int] | None,
    ) -> int | None:
        """The cached prior's argmax (`_root_policy_move`), after the root rules
        every search applies before or instead of its tree, all board checks on
        the legal moves plus the cached root value (no evaluator call):

        - a move that mates at once (`_try_immediate_checkmate`);
        - the cached root value at or below `_UNSEARCHED_LOST_DRAW_Q` (clearly
          lost) and a move that forces a draw on the board
          (`forced_draw_actions_cboard`, not a reply-claim the opponent may
          decline): the one with the highest prior -- never when the side to
          move has mating material against a bare king, whatever the value;
        - the cached root value above 0 (winning-looking) and the prior's top
          move one the classic path prunes there (an immediate draw, or one the
          opponent may claim): the best other move by the prior, while at
          least two others remain (the prune's own condition).

        Returns an action id. ``None`` exactly when `_root_policy_move` is
        ``None`` (no cached eval for ``root``, or nothing allowed)."""
        prior = self._root_policy_move(root, allowed_root_indices)
        if prior is None:
            return None
        # One C pass over the legal moves (`CBoard.root_terminal_actions`, as
        # the search's own root shortcuts): the watchdog answers 8 ms before
        # the budget, and the python scan took ~1-2.4 ms of that.
        root_cb = self._root_cboard(root)
        legal = {
            int(a) for a in root_cb.legal_move_indices().tolist()
            if allowed_root_indices is None or int(a) in allowed_root_indices
        }
        if not legal:
            return prior
        mate, draws = immediate_terminal_cboard_policy_or_draws(root_cb, sorted(legal))
        if mate is not None:
            return int(mate[1])
        wdl = self._root_wdl_logits
        if wdl is None or self._root_pol_key != root.fen():
            return prior  # no value for this board: no value rule fires
        root_q = float(_value_scalar_from_wdl_logits(np.asarray(wdl).reshape(-1, 3)[0]))
        if (root_q <= _UNSEARCHED_LOST_DRAW_Q and draws
                and not _mating_material_against_a_bare_king(root)):
            # Only a move that ENDS the game drawn (or leaves every reply
            # drawn): the scan's set also holds moves after which the opponent
            # merely may claim, and can decline with a mate (Codex P2).
            forced = set(forced_draw_actions_cboard(root_cb, sorted(draws)))
            if forced:
                drawing = self._root_policy_move(root, forced)
                return prior if drawing is None else drawing
        if root_q > 0.0 and prior in draws and len(legal - draws) > 1:
            # The classic path's prune: those draws are left out while at least
            # two other moves remain.
            other = self._root_policy_move(root, legal - draws)
            return prior if other is None else other
        return prior

    def child_bestmove(
        self, root: Position, move: str, *, searchmoves: tuple[str, ...] = (),
        min_visits: int = 1,
    ) -> str | None:
        """The most-visited move at the node ``root`` + ``move`` (UCI) of the
        CURRENT tree (``root`` must be its root; #1831 slice 5: a `Position`),
        or ``None``: no tree for ``root``, no such child (an illegal ``move``
        included), or no child inside ``searchmoves`` with at least
        ``min_visits`` visits.

        Reads visit counts only -- no evaluation, no search. ``Engine`` uses it
        on a ponder miss: the ponder tree's root is the position BEFORE the
        predicted reply, and the reply's subtree is the GUI's position. Call
        only while no search runs on this worker."""
        tree, root_id = self._tree, self._root_id
        if tree is None or root_id is None or self._tree_fen != root.fen():
            return None
        after = root.copy(history=False)
        try:
            action = after.parse_uci(move)
            node = int(tree.find_child(root_id, action))
            if node < 0:
                return None
            actions, visits = tree.get_children_visits(node)
        except Exception:
            return None
        after.push(action)
        # As `_allowed_root_indices` reads them: the legal ones, by action.
        legal = set(after.legal_moves())
        allowed = None if not searchmoves else {after.parse_uci(u) for u in searchmoves if u in legal}
        best: int | None = None
        best_visits = 0
        for action, n in zip(actions.tolist(), visits.tolist(), strict=True):
            if allowed is not None and int(action) not in allowed:
                continue
            if int(n) > best_visits:
                best, best_visits = int(action), int(n)
        if best is None or best_visits < max(1, int(min_visits)):
            return None
        return after.uci(best)

    def mate_in_one_bestmove(
        self, root: Position | chess.Board, *, searchmoves: tuple[str, ...] = (),
    ) -> str | None:
        """A move that mates at once (among ``searchmoves`` when given), else
        None: the same `_try_immediate_checkmate` a limited search runs
        before its tablebase shortcut. The first at-once tier (#1749 review
        E, F-1): a DTZ-optimal move is often not the mate, so the table must
        not answer a root a search would mate from."""
        root = _as_position(root)
        allowed = _allowed_root_indices(root, searchmoves)
        if allowed is not None and not allowed:
            return None
        mate = _try_immediate_checkmate(root, allowed_root_indices=allowed)
        return None if mate is None else mate.bestmove_uci

    def tablebase_root_bestmove(
        self, root: Position | chess.Board, *, searchmoves: tuple[str, ...] = (),
    ) -> str | None:
        """The root tablebase shortcut's move for ``root`` (the same
        `_try_tb_shortcut` a search runs after its mate-in-one check:
        DTZ-optimal among ``searchmoves`` when given, under the threefold
        rule of `RootTablebase.pick`, #1748), else None: no tables, a root
        they do not cover, or no legal searchmove. The second at-once tier
        (#1749), after a mate in one as in a search: one C probe, an exact
        answer, so it comes before any tree, prior or fresh eval. Its probe
        has no latency bound, like the search's shortcut (first touch of a
        table 2.8-25.5 ms, warm 0.7-1.7 ms on CPU, review E). It reads only
        ``_tb_root`` and the C tables, whose root probe serialises behind a
        concurrent one (a C mutex), so the busy-worker fallback may call it
        beside a running search -- bounded there, for the latency (#1756)."""
        root = _as_position(root)
        allowed = _allowed_root_indices(root, searchmoves)
        if allowed is not None and not allowed:
            return None
        short = self._try_tb_shortcut(root, Deadline(None), None, include_ponder=False,
                                      allowed_root_indices=allowed)
        return None if short is None else short.bestmove_uci

    def tree_root_bestmove(
        self, root: Position | chess.Board, *, searchmoves: tuple[str, ...] = (),
    ) -> str | None:
        """The most-visited root move of the CURRENT tree when its root is
        ``root`` and that move has at least `_TREE_ANSWER_MIN_VISITS` visits,
        else ``None`` (the caller then prefers the previous search's choice or
        the prior over a near-unvisited tree). Ties go to the higher completed
        Q (the C tree keeps no per-child prior), then the lower action id.

        The root match is by FEN, which ignores repetition history: a tree
        reached through a different move order answers the same position. That
        is acceptable for an unsearched fallback move -- the engine re-checks
        legality, and history only changes which draws are claimable.
        On a root proven lost the visit leader is arbitrary, so the same
        proven-root choices as a finished search apply first, cheaply: a move
        that draws on the board when every searched move is proven lost (the
        drawing escape), else -- at any visit count -- the most-visited move
        after which the opponent has no mate in one, if there is one (the full
        longest-loss walk is too slow for an at-once answer). On a root proven
        won, a child proven lost for the opponent, at any visit count (the
        visit leader can be a move searched before the proof).
        Reads the tree only. Call only while no search runs on this worker."""
        root = _as_position(root)
        tree, root_id = self._tree, self._root_id
        if tree is None or root_id is None or root_id < 0 or self._tree_fen != root.fen():
            return None
        allowed = _allowed_root_indices(root, searchmoves)
        try:
            actions, visits, qs = tree.get_children_q(int(root_id), 0.0)
        except Exception:
            return None
        try:
            escape = self._drawing_escape_action(root, allowed)
            if escape is not None:
                return root.uci(int(escape))
            root_status = int(tree.get_solved_status(int(root_id)))
        except Exception:
            root_status = 0
        lost_root = root_status == -1
        if root_status == 1:
            # Proven won: the visit leader can predate the proof; play a
            # child proven lost for the opponent (the most-visited one, ties
            # as below), as `_book_answer` does. At any visit count.
            won: tuple[int, float, int] | None = None
            for a, n, q in zip(actions.tolist(), visits.tolist(), qs.tolist(), strict=True):
                if allowed is not None and int(a) not in allowed:
                    continue
                child = int(tree.find_child(int(root_id), int(a)))
                if child < 0 or int(tree.get_solved_status(child)) != -1:
                    continue
                key = (int(n), float(q), -int(a))
                if won is None or key > won:
                    won = key
            if won is not None:
                return root.uci(-won[2])
        if lost_root:
            longest: tuple[int, int, float, int] | None = None
            for a, n, q in zip(actions.tolist(), visits.tolist(), qs.tolist(), strict=True):
                if allowed is not None and int(a) not in allowed:
                    continue
                after = root.copy(history=False)
                after.push(int(a))
                key = (int(not _has_mate_in_one(after)), int(n), float(q), -int(a))
                if longest is None or key > longest:
                    longest = key
            if longest is not None:
                return root.uci(-longest[3])
        best: tuple[int, float, int] | None = None
        for a, n, q in zip(actions.tolist(), visits.tolist(), qs.tolist(), strict=True):
            if allowed is not None and int(a) not in allowed:
                continue
            key = (int(n), float(q), -int(a))
            if best is None or key > best:
                best = key
        if best is None or best[0] < _TREE_ANSWER_MIN_VISITS:
            return None
        return root.uci(-best[2])

    def reply_book_bestmove(
        self, root: Position | chess.Board, *, searchmoves: tuple[str, ...] = (),
        root_only: bool = False,
    ) -> str | None:
        """The previous tree's choice at ``root``, or ``None``.

        Safe from any thread, including while a search owns the worker: it
        reads only the snapshot `_snapshot_reply_book` took between chunks.
        That is what a busy-worker answer can use when the cached root prior
        belongs to the position the stuck search is still on: the GUI's board
        is then normally that position plus our answered move plus the reply.
        The caller re-validates legality; ``searchmoves`` is honoured here.
        ``root_only``: answer only when ``root`` is the snapshot's own root (the
        tree's most-visited move there, with at least `_TREE_ANSWER_MIN_VISITS`
        visits), which the engine prefers even over the cached prior."""
        root = _as_position(root)
        snap = getattr(self, "_reply_book", None)
        if not snap:
            return None
        root_fen, book = snap
        fen = root.fen()
        if root_only and fen != root_fen:
            return None
        uci = book.get(fen)
        if uci is None or (searchmoves and uci not in searchmoves):
            return None
        return uci

    def _snapshot_reply_book(self, root: Position, *, force: bool = False) -> None:
        """Record the tree's choices around ``root`` (the root) for
        `reply_book_bestmove`: the root itself, and the position after each of
        the `_REPLY_BOOK_OUR_MOVES` most-visited root moves and each of the
        `_REPLY_BOOK_REPLIES` most-visited replies to it. Runs between chunks
        on the search thread (the tree is quiescent); at most every
        `_REPLY_BOOK_INTERVAL_S` unless ``force``. A tree without a visited
        root leaves the previous snapshot in place."""
        now = time.monotonic()
        if not force and now - getattr(self, "_reply_book_at", float("-inf")) < _REPLY_BOOK_INTERVAL_S:
            return
        tree, root_id = self._tree, self._root_id
        if tree is None or root_id is None or root_id < 0 or self._tree_fen != root.fen():
            return
        try:
            ours = _most_visited_children(tree, root_id, _REPLY_BOOK_OUR_MOVES, None)
            if not ours:
                return
            book: dict[str, str] = {}
            root_answer = self.tree_root_bestmove(root)  # min visits, Q tie-break
            if root_answer is not None:
                book[root.fen()] = root_answer
            for action, node in ours:
                after = root.copy(history=False)
                after.push(action)
                for reply, reply_node in _most_visited_children(tree, node, _REPLY_BOOK_REPLIES, None):
                    pos = after.copy(history=False)
                    pos.push(reply)
                    answer = _book_answer(tree, reply_node, pos)
                    if answer is not None:
                        book[pos.fen()] = pos.uci(answer)
        except Exception:
            return  # a snapshot is an optimisation; never fail a search for it
        self._reply_book = (root.fen(), book)
        self._reply_book_at = now

    def fresh_root_policy_bestmove(
        self, root: Position | chess.Board, *, searchmoves: tuple[str, ...] = (),
    ) -> str | None:
        """One root NN eval of ``root`` (no search), then its top legal move
        under the same root rules (`_unsearched_root_move`).

        The bestmove fallback's second resort, for when the cached prior is
        missing or belongs to another position. Bounded: one forward call, no
        tree. Raises whatever the evaluator raises; the caller catches.
        """
        root = _as_position(root)
        allowed = _allowed_root_indices(root, searchmoves)
        if allowed is not None and not allowed:
            return None
        self._root_pol_logits = self._root_wdl_logits = None
        self._root_pol_key = None
        self._ensure_root_eval_cached(root, None)
        move = self._unsearched_root_move(root, self._screen_allowed(root, allowed))
        return None if move is None else root.uci(move)

    def _drop_pool_root_if_support_differs(self, root: Position) -> None:
        """Drop an expanded root a PUCT pool cannot safely widen in place.

        A searchmoves search is routed through classic Gumbel because the PUCV
        paths have no root filter. That Gumbel search can leave the
        persistent root expanded over only the requested actions. A later
        unrestricted pool search used to see an already-expanded root and adopt
        it verbatim, permanently hiding every excluded legal move.

        Pool roots are supposed to contain the board's full legal support. If
        an already-expanded root does not match it exactly, discard the tree
        and root and let ordinary pool prep rebuild from the cached root eval.
        The position is unchanged, so repeating the NN root call is unnecessary.

        The mismatch predicate is `gumbel_c._classify_expanded_root_support`, not
        a local copy: the C Gumbel path applies it to the same persistent root on
        alternating plies, and two hand-rolled comparisons drifting apart is how
        one of them silently stops rejecting. Its verdicts are read in the POOL
        direction — see the counter block above `SearchWorker` — and BOTH of them
        rebuild, so reusing the classifier changes nothing but observability.
        """
  # Exactly the paths `_run_one_chunk` dispatches an UNRESTRICTED search to that
  # adopt an already-expanded persistent root. `realized_search_path` is the
  # single source of truth for that dispatch (it mirrors `_run_one_chunk`'s
  # branch order); enumerating the pools by hand here is how this guard and the
  # dispatch would come to disagree about which one runs. "rpg" is excluded
  # because the RPG path never reuses a carried root — `run`'s go setup calls
  # `reset_tree()` before a searchmoves search while an RPG pool is installed,
  # and `advance_root` refuses cross-move reuse outright — and "gumbel" because
  # that path runs the classifier itself.
        if self.realized_search_path() not in ("pucv_pool", "pucv"):
            return
        if self._tree is None or self._root_id is None or self._root_id < 0:
            return
        if not self._tree.is_expanded(self._root_id):
            return

  # ⚑ Chess960 would make this equality UNSATISFIABLE as the code stands:
  # `CBoard.legal_move_indices()` omits 960 castling while `move_to_index()`
  # emits it, so every 960 root would rebuild on every ply. MEASURED over all
  # 960 back-rank layouts: of the 696 that can castle, 696 mismatch (the review
  # that asked for this note measured 140/140 on its own sample). Unreachable
  # today — the engine exposes no `UCI_Chess960` option, and 960 rook placement
  # is not recoverable from the input planes at all
  # (`moves/leela_index.py:125-128`) — but a future 960 effort must revisit this
  # comparison before it revisits anything else here.
        legal_actions = self._root_cboard(root).legal_move_indices().astype(
            np.int32, copy=False,
        )
        support = _classify_expanded_root_support(
            self._tree, self._root_id, legal_actions,
        )
        if support == _ROOT_SUPPORT_EQUAL:
            return
  # MISSING_ACTION here = the root lacks a legal move = searchmoves aftermath,
  # the routine case. Anything else = every legal move is present and the root
  # carries an extra, which is the corruption signal. ⚑ A root that is BOTH
  # missing a legal move AND carrying a non-legal one classifies as
  # MISSING_ACTION (the classifier ranks that verdict first), so the corruption
  # counter is a floor, not an exact census.
        _note_pool_root_support_rebuild(
            corrupt=support != _ROOT_SUPPORT_MISSING_ACTION,
        )

        self._tree = None
        self._root_id = None
        self._last_gumbel_action_idx = None
        self._pucv_cboard = None
        self._pucv_pool_cboard = None

    def _revert_pre_root_draws(self, root: Position) -> None:
        """Under `in_tree_twofold`: take back the draw marks of a kept tree that
        rested on a position now before the root (#1581). Here, before the
        first chunk is sized, the clock sees the time it takes; inside that
        chunk it came on top and went into the measured time of a chunk.
        `run_gumbel_root_many_c` then finds the root clean and does not walk."""
        tree, rid = self._tree, self._root_id
        in_tree = repetition_rule_code(REPETITION_DRAW_IN_TREE_TWOFOLD)
        if (tree is None or rid is None or repetition_rule_code(self._cfg.repetition_draw) != in_tree
                or int(tree.get_repetition_rule()) != in_tree or self._rpg_pool is not None):
            return
        root_cb = self._root_cboard(root)
        if tree.root_context_matches(rid, root_cb, True):
            tree.invalidate_repetition_draws(rid, root_cb)

    def _pre_expand_root_for_pool(
        self,
        root: Position,
        allowed_root_indices: set[int] | None,
        *,
        allow_terminal_shortcuts: bool = True,
    ) -> None:
        """Pool paths race on the root's first descent so it must be expanded
        upfront. The classic gumbel path does this internally."""
        if allowed_root_indices is not None:
            return
        self._drop_pool_root_if_support_differs(root)
        if self._rpg_pool is not None:
            self._ensure_rpg_root_prepared(
                root, allow_terminal_shortcuts=allow_terminal_shortcuts,
            )
        elif self._pucv_pool is not None:
            self._pucv_pool_cboard = self._root_cboard(root)
            self._ensure_pucv_root_expanded(self._pucv_pool_cboard)
        elif self._pucv is not None:
            self._pucv_cboard = self._root_cboard(root)
            self._ensure_pucv_root_expanded(self._pucv_cboard)

    def _run_one_chunk(
        self,
        chunk: int,
        root: Position,
        stop_event: threading.Event,
        tb_probe,
        allowed_root_indices: set[int] | None,
        allow_terminal_shortcuts: bool,
        witness_stop_fn: Callable[[], bool] | None = None,
        abandon_on_stop: bool = False,
    ) -> tuple[float, int]:
        """Returns ``(root_value, completed_sims)``.

        ``abandon_on_stop`` (a ponder / ``go infinite`` phase): the classic
        Gumbel chunk abandons its in-flight remainder between NN batches once
        ``stop_event`` is set (`_run_gumbel_chunk`'s ``abandon_event``), so
        ``stop`` / ``ponderhit`` waits for one batch, not the whole chunk. Every
        classic-chunk route takes its handle from `_chunk_abandon_event`: the
        direct chunk, `searchmoves` beside a multi-GPU pool (both runs) and the
        classic chunk after an RPG device failure.

        The multi-GPU pool reports real completed counts (it can stop
        mid-chunk on ``stop_event``). Single-thread PUCV and the
        gumbel C path do not report a count, so theirs is the root's visit
        growth over the chunk. Counting the REQUESTED ``chunk`` instead made a
        forced root (the Gumbel path returns its sole action without visiting
        it) print ~100M nodes at ~20M nps and fed that nps to
        ``_time_capped_chunk`` and the abort's provable-bank projection."""
        if allowed_root_indices is not None:
            # `searchmoves` restriction is only threaded through the classic
            # gumbel C path (via allowed_root_indices_batch). The pool / pucv
            # paths have no such filter, so routing here keeps `searchmoves` correct
            # even at Threads>1 — at the cost of single-threaded search for that move.
            # Do NOT "optimize" this back onto the pools without first teaching them to
            # honor allowed_root_indices, or the restriction is silently ignored.
            #
            # Beside a live multi-GPU pool the primary is one device among
            # several: ``_run_restricted_chunk_beside_pool`` keeps the
            # restriction when it fails, rerunning on the pool's devices.
            # Either way the chunk is a classic one, whatever is installed:
            # its time must not price the installed path (#1791 edge).
            self._last_chunk_route = "classic"
            if self._rows_source() is not None:
                return self._run_restricted_chunk_beside_pool(
                    chunk, root, tb_probe, allowed_root_indices,
                    allow_terminal_shortcuts=allow_terminal_shortcuts,
                    witness_stop_fn=witness_stop_fn,
                    abandon_event=self._chunk_abandon_event(stop_event, abandon_on_stop),
                )
            visits_before = self._root_visit_snapshot()
            value = self._run_gumbel_chunk(
                chunk, root, tb_probe, allowed_root_indices,
                allow_terminal_shortcuts=allow_terminal_shortcuts,
                witness_stop_fn=witness_stop_fn,
                abandon_event=self._chunk_abandon_event(stop_event, abandon_on_stop),
            )
            return value, self._root_visits_added(visits_before)
        tb_args = () if tb_probe is None else (tb_probe,)
        # The installed path runs it (an RPG chunk that fails over re-enters
        # below and records the classic route it then took).
        self._last_chunk_route = self._installed_chunk_route()
        if self._rpg_pool is not None:
            try:
                return self._run_rpg_chunk(chunk, stop_event, *tb_args)
            except Exception as exc:
                # One RPG device failed (raised, or stuck: RPGDeviceFailure):
                # retire the pool and carry on with the same search on the
                # classic path (announced; per-go line). Anything else is not
                # a device failure and propagates as before.
                failure = exc if isinstance(exc, RPGDeviceFailure) else None
                if failure is None:
                    last = getattr(self._rpg_pool, "last_group_failure", None)
                    failure = last() if callable(last) else None
                if not isinstance(failure, RPGDeviceFailure):
                    raise
                self._retire_rpg_after_failure(failure, root)
                self._pre_expand_root_for_pool(
                    root, allowed_root_indices,
                    allow_terminal_shortcuts=allow_terminal_shortcuts,
                )
                # RPG chunks are sized for a whole halving schedule across all
                # devices; the classic path takes its own (smaller) chunk.
                return self._run_one_chunk(
                    min(int(chunk), self._chunk_budget(allowed_root_indices)),
                    root, stop_event, tb_probe, allowed_root_indices,
                    allow_terminal_shortcuts=allow_terminal_shortcuts,
                    witness_stop_fn=witness_stop_fn,
                    abandon_on_stop=abandon_on_stop,
                )
        if self._pucv_pool is not None:
            return self._run_pucv_pool_chunk(chunk, stop_event, *tb_args)
        visits_before = self._root_visit_snapshot()
        if self._pucv is not None:
            value = self._run_pucv_chunk(chunk, *tb_args)
            return value, self._root_visits_added(visits_before)
        value = self._run_gumbel_chunk(
            chunk, root, tb_probe, allowed_root_indices,
            allow_terminal_shortcuts=allow_terminal_shortcuts,
            witness_stop_fn=witness_stop_fn,
            abandon_event=self._chunk_abandon_event(stop_event, abandon_on_stop),
        )
        return value, self._root_visits_added(visits_before)

    def _reset_tree_keep_root_eval(self, root: Position) -> None:
        """Drop the tree mid-search but keep this position's cached root eval
        (the fallback move and the next chunk's priors need it)."""
        pol, wdl, key, probed = (self._root_pol_logits, self._root_wdl_logits, self._root_pol_key,
                                 self._root_wdl_tb_probed)
        self.reset_tree()
        self._tree_fen = root.fen()
        if key == root.fen():
            self._root_pol_logits, self._root_wdl_logits = pol, wdl
            self._root_pol_key, self._root_wdl_tb_probed = key, probed

    def _chunk_abandon_event(
        self, stop_event: threading.Event, abandon_on_stop: bool,
    ) -> threading.Event | None:
        """The abandon handle EVERY classic Gumbel chunk call passes (one rule,
        so a new route cannot forget it): the phase's stop event for an
        open-ended phase (``abandon_on_stop``: ponder / `go infinite`), None for
        a clocked or node-bounded chunk -- and None under `root_full_width`
        (never set by UCI), whose prelude has no abandon point and which
        `run_gumbel_root_many_c` refuses to combine with a hook."""
        if not abandon_on_stop or bool(self._cfg.root_full_width):
            return None
        return stop_event

    def _run_restricted_chunk_beside_pool(
        self,
        chunk: int,
        root: Position,
        tb_probe,
        allowed_root_indices: set[int],
        *,
        allow_terminal_shortcuts: bool,
        witness_stop_fn: Callable[[], bool] | None,
        abandon_event: threading.Event | None = None,
    ) -> tuple[float, int]:
        """A ``searchmoves`` chunk (classic Gumbel, restriction honoured by the
        C path) while a multi-GPU pool is live. ``abandon_event``
        (`_chunk_abandon_event`) reaches both runs, so an open-ended phase's
        ``stop`` abandons this chunk between batches like any classic chunk.

        The primary runs it through ``_primary_call`` (stall-watched). If the
        primary raises or stalls, it is marked failed (announced once), the
        half-run tree is dropped, and the SAME restricted chunk is rerun with
        the pool's surviving devices evaluating the leaves
        (``PoolRowsEvaluator``); later restricted chunks go there directly.
        """
        if not self._primary_failed:
            guarded = GuardedPrimaryEvaluator(self._evaluator, self._primary_call)
            visits_before = self._root_visit_snapshot()
            try:
                value = self._run_gumbel_chunk(
                    chunk, root, tb_probe, allowed_root_indices,
                    allow_terminal_shortcuts=allow_terminal_shortcuts,
                    witness_stop_fn=witness_stop_fn,
                    evaluator=guarded,
                    abandon_event=abandon_event,
                )
                return value, self._root_visits_added(visits_before)
            except Exception:
                if guarded.failure is None or self._rows_source() is None:
                    raise  # not the primary's failure (or nothing to degrade onto)
                self._note_primary_failed(guarded.failure)
                self._flush_device_notes()
                self._reset_tree_keep_root_eval(root)
        source = self._rows_source()
        if source is None:
            raise RuntimeError(f"{MULTI_GPU_ALL_DEVICES_FAILED} (primary and every pool device)")
        visits_before = self._root_visit_snapshot()
        try:
            value = self._run_gumbel_chunk(
                chunk, root, tb_probe, allowed_root_indices,
                allow_terminal_shortcuts=allow_terminal_shortcuts,
                witness_stop_fn=witness_stop_fn,
                evaluator=PoolRowsEvaluator(source),
                abandon_event=abandon_event,
            )
        finally:
            self._flush_device_notes()
        return value, self._root_visits_added(visits_before)

    def _retire_rpg_after_failure(self, exc: RPGDeviceFailure, root: Position) -> None:
        """Retire a root-parallel Gumbel pool one of whose devices failed.

        Its candidate subtrees are half-updated and a stuck group may still
        hold one, so the pool cannot keep searching. The same ``go`` carries on
        with classic Gumbel:

        - on the primary evaluator, when the failed device is not the
          primary's (``devices[0]``) and the primary is healthy; the pool is
          closed (its group threads end -- or park while a device is wedged,
          see ``wedge``);
        - otherwise on a surviving group's own evaluator and thread
          (``evaluate_rows``): the pool is kept to serve those evaluations and
          the primary is set aside (root evaluations move there too).

        Announced once (naming the device that carries on), then on every go,
        isready and searchconfig until a rebuild reinstalls the pool."""
        pool = self._rpg_pool
        assert pool is not None
        abandoned: set[int] = {int(k) for k in getattr(pool, "_abandoned", ())}
        labels: list[str] = [str(lab) for lab in getattr(pool, "_labels", ())]
        failed_k = labels.index(exc.label) if exc.label in labels else -1
        primary_shares_device = failed_k == 0
        pol, wdl, key, probed = (self._root_pol_logits, self._root_wdl_logits, self._root_pol_key,
                                 self._root_wdl_tb_probed)
        self._rpg_pool = None
        evals = list(self._rpg_pool_evals)
        self._rpg_pool_evals = []
        usable = pool.usable_groups() if hasattr(pool, "usable_groups") else []
        readmits = int(getattr(self, "_rpg_readmits", 0))
        readmit_cap_reached = readmits >= _RPG_STALL_READMIT_LIMIT
        use_rows = (primary_shares_device or getattr(self, "_primary_failed", False)) and bool(usable)
        if use_rows:
            carrier = f"device {labels[usable[0]] if labels else usable[0]}"
            self._rpg_rows_pool = pool
            if not getattr(self, "_primary_failed", False):
                self._primary_failed = True
                self._primary_failure_reason = (
                    f"set aside: it shares device {exc.label}, which {exc.what}"
                )
        elif exc.what == "stopped answering" and not readmit_cap_reached:
            carrier = "the primary evaluator"
            # A stall, not a raise: keep the pool open (its groups idle, the
            # stuck one still inside its step) so it is re-admitted at a later
            # go once that step comes back (``_readmit_rpg_if_recovered``).
            self._rpg_suspended = (pool, evals)
        else:
            carrier = "the primary evaluator"
            # Stop without waiting for a stuck group (it is on this move's
            # clock). After a device fault the group threads park instead of
            # ending (``wedge``), so their evaluators are kept, not closed:
            # closing them (or letting the threads end) crashed the process.
            pool.close(abandoned_join_s=0.0)
            self._rpg_retired_keepalive = [*getattr(self, "_rpg_retired_keepalive", []), (pool, evals)]
        cap_note = (f" (it already came back after {readmits} stalls this session, the most re-admitted)"
                    if readmit_cap_reached and exc.what == "stopped answering" and not use_rows else "")
        reason = (f"root-parallel Gumbel retired after device {exc.label} {exc.what} "
                  f"({exc.reason}); searching classic Gumbel on {carrier}{cap_note}")
        _log.error("%s", reason)
        self._device_notes = getattr(self, "_device_notes", None) or []
        suspended = getattr(self, "_rpg_suspended", None) is not None
        self._device_notes.append(
            f"WARNING multi-GPU DEGRADED: root-parallel Gumbel device {exc.label} {exc.what} "
            f"({exc.reason}); this and later moves search classic Gumbel on {carrier} "
            + ("until the device answers again" if suspended else "until the pool is rebuilt")
            + cap_note
        )
        self._rpg_retired_reason = reason
        if not suspended:
            # A suspended pool's stuck group is still marked wedged (``wedge``)
            # until its step returns; then it is back in its loop, not stuck.
            threads = list(getattr(pool, "_threads", ()))
            self._wedged_device_threads = list(getattr(self, "_wedged_device_threads", ()))
            self._wedged_device_threads.extend(threads[k] for k in sorted(abandoned) if k < len(threads))
        if use_rows:
            # Single-thread PUCV would run on the primary.
            self._pucv = None
            self.reset_tree()
        else:
            self.restore_classic_search_path()
        self._tree_fen = root.fen()
        if key == root.fen():
            self._root_pol_logits, self._root_wdl_logits = pol, wdl
            self._root_pol_key, self._root_wdl_tb_probed = key, probed
        self._flush_device_notes()

    def _classic_evaluator(self) -> Any:
        """The evaluator classic Gumbel uses: the primary, or -- once the
        primary is out after a root-parallel Gumbel retirement -- a surviving
        group's own evaluator via ``evaluate_rows``."""
        rows = getattr(self, "_rpg_rows_pool", None)
        if rows is not None and getattr(self, "_primary_failed", False):
            return PoolRowsEvaluator(rows)
        return self._evaluator

    def _close_rpg_rows_pool(self) -> None:
        rows = getattr(self, "_rpg_rows_pool", None)
        self._rpg_rows_pool = None
        if rows is not None:
            rows.close(abandoned_join_s=0.0)

    def _drop_suspended_rpg(self) -> None:
        """A rebuild replaces the path: a pool suspended after a stall is
        retired for good (closed without waiting; kept referenced, as any
        retired pool whose threads may still be alive)."""
        suspended = getattr(self, "_rpg_suspended", None)
        self._rpg_suspended = None
        if suspended is None:
            return
        pool, evals = suspended
        pool.close(abandoned_join_s=0.0)
        self._rpg_retired_keepalive = [*getattr(self, "_rpg_retired_keepalive", []), (pool, evals)]

    def _readmit_rpg_if_recovered(self) -> None:
        """Between searches: a root-parallel pool retired for a STALL comes back
        once its stuck group's step has returned and nothing in it raised
        (``RootParallelGumbelPool.restore_recovered_groups``). The classic path
        built for the retirement is torn down, as an install does; announced
        once. Until then (or after ``_RPG_STALL_READMIT_LIMIT`` re-admissions)
        the classic path carries on."""
        suspended = getattr(self, "_rpg_suspended", None)
        if suspended is None or self._rpg_pool is not None:
            return
        pool, evals = suspended
        labels: tuple[str, ...] = tuple(str(x) for x in pool.restore_recovered_groups())
        if not labels:
            return
        # An option applied while it was suspended reached only the active
        # pool (none): carry the pending-accounting mode over before it searches.
        pool.set_vloss_mode(self._pucv_vloss_mode)
        self._rpg_suspended = None
        self._rpg_readmits = getattr(self, "_rpg_readmits", 0) + 1
        self._pucv = None
        self._rpg_pool = pool
        self._rpg_pool_evals = list(evals)
        self._rpg_retired_reason = None
        self.reset_tree()
        names = ", ".join(labels)
        _log.warning("root-parallel Gumbel re-admitted: device %s answered again", names)
        self._device_notes = getattr(self, "_device_notes", None) or []
        self._device_notes.append(
            f"multi-GPU RESTORED: root-parallel Gumbel device {names} answered again after its "
            "stall; root-parallel Gumbel resumes"
        )

    def _root_visit_total(self) -> int:
        """Visits summed over every root child (unfiltered); 0 without a root."""
        if self._tree is None or self._root_id is None or self._root_id < 0:
            return 0
        _actions, visits = self._tree.get_children_visits(self._root_id)
        return int(visits.sum())

    def _root_visit_snapshot(self) -> tuple[int, int | None, int | None, int]:
        """``(tree identity, root id, tree repetition rule, root visits)``
        before a chunk.

        ``id(tree)`` is a sound identity only because the measured tree stays
        alive until every comparison with it, so no tree built in between can
        take its address. Inside `_run_one_chunk`, `self._tree` holds it until
        the runner returns it (or a tree built while it was still held). The
        go loop's witness snapshot also spans the in-chunk resets: a failed
        primary's (`_run_restricted_chunk_beside_pool`; `guarded.failure`'s
        traceback still holds the runner frame and its tree, which holds only
        because `GuardedPrimaryEvaluator.evaluate_encoded` re-raises the same
        exception with a bare ``raise``) and a retired root-parallel pool's
        (the kept pool's `_state` holds it). Keeping the tree itself here would
        hold a dropped tree's memory past the chunk, and `MCTSTree` takes no
        weak references."""
        tree = self._tree
        rule = None if tree is None else int(tree.get_repetition_rule())
        return id(tree), self._root_id, rule, self._root_visit_total()

    def _root_visits_added(self, before: tuple[int, int | None, int | None, int]) -> int:
        """Simulations a chunk really completed: the root's visit growth.

        Every completed simulation backs up through exactly one root child, so
        this is the chunk's real node count. When the chunk searched a
        different root than the one measured before it — a fresh tree, or a
        fresh root the C runner allocated because the carried one was narrowed
        (`searchmoves`, winning-root draw prune), lost a legal action, or no
        longer matched the root history context — the new root's visits all
        came from this chunk, so count them from 0.

        A changed repetition rule is such a root even at the same tree object
        and root id: `run_gumbel_root_many_c` rebuilds a carried tree searched
        under the other rule IN PLACE (`tree.reset()`, ids renumbered from 0),
        so subtracting the old visit count can report zero progress."""
        tree_id, root_id, rule, visits = before
        tree = self._tree
        if (id(tree) != tree_id or self._root_id != root_id
                or (tree is not None and int(tree.get_repetition_rule()) != rule)):
            return self._root_visit_total()
        return max(0, self._root_visit_total() - int(visits))

    def _maybe_emit_pv_info(
        self,
        *,
        root: Position, deadline: Deadline,
        last_value: float, total_nodes: int,
        info_cb: InfoCallback | None, max_depth: int | None,
        last_info_ms: int, tb_probe,
        allowed_root_indices: set[int] | None,
    ) -> tuple[list[int], int, int]:
        """Extract PV (only when needed) and rate-limited emit-info side effect.

        Returns (pv_indices, last_info_ms, elapsed). ``pv_indices`` feeds only
        the ``go depth`` bound, so it is extracted only under ``max_depth`` (the
        info line walks its own PV) -- saves a handful of tree walks per second
        at chunk=512. It is the line of the move the engine would PLAY now
        (`_played_root_action`), not the visit-order leader: the two differ on a
        Gumbel survivor and differed on visit ties, so `go depth 10` completed
        on an 11-ply line of one move and answered another whose line was 4
        plies, ending with the defender taking the queen into K vs K.
        """
        elapsed = deadline.elapsed_ms() if info_cb is not None else 0
        info_due = info_cb is not None and elapsed - last_info_ms >= _INFO_EMIT_INTERVAL_MS
        pv_indices: list[int] = []
        if max_depth is not None:
            assert self._tree is not None
            assert self._root_id is not None
            played = self._played_root_action(root, allowed_root_indices)
            if played >= 0:
                pv_indices = _pv_from_root_action(self._tree, self._root_id, played)
        if info_due:
            assert info_cb is not None
            self._emit_pv_info(
                info_cb, root, float(last_value), total_nodes, elapsed, tb_probe,
                allowed_root_indices=allowed_root_indices,
            )
            last_info_ms = elapsed
        return pv_indices, last_info_ms, elapsed

    def _build_final_search_result(
        self, *,
        root: Position,
        total_nodes: int,
        last_value: float,
        tb_probe,
        allowed_root_indices: set[int] | None = None,
        include_ponder: bool = False,
        unsearched_reason: str | None = None,
    ) -> SearchResult:
        """Final snapshot of the searched tree → SearchResult.

        ``unsearched_reason``: the go asked for no search (`GO_DEPTH_ZERO`). A
        tree-less result is then that request, not a root the C path declined:
        it is reported under this reason, never as ``root_declined``."""
        if self._tree is None or self._root_id is None:
  # No tree to read: the C Gumbel path declined this root (see the
  # `root_ids[0] < 0` note in `_run_gumbel_chunk`). The cached root prior is
  # still in memory and names a far better move than "first legal" — but the
  # move is UNSEARCHED, so it must not be reported as if it were searched.
  # `nodes` is 0 (the caller has already discarded the fabricated chunk count)
  # and `root_declined` carries the reason up to `Engine`, which prints it.
            # The give-up screen narrows it as every unsearched answer (#1795).
            policy_action = self._root_policy_move(
                root, self._screen_allowed(root, allowed_root_indices),
            )
            policy_move = None if policy_action is None else root.uci(policy_action)
            return SearchResult(
                bestmove_uci=policy_move if policy_move is not None else "0000",
                ponder_uci=None,
                nodes=total_nodes,
                pv=(policy_move,) if policy_move is not None else (),
                score_cp=q_to_cp(0.5 * (last_value + 1.0)),
                tbhits=tb_probe.hits if tb_probe is not None else 0,
                score_mate=None,
                root_declined=None if unsearched_reason else _declined_root_reason(root),
                search_incomplete=unsearched_reason,
            )
        actions, visits = self._filtered_root_visits(allowed_root_indices)
        escape = self._drawing_escape_action(root, allowed_root_indices)
        if escape is not None:
            # Every searched move is proven lost, but a move left out of the
            # tree (a winning-looking root prunes terminal draws) ends the game
            # drawn: play it. The draw is exact, so the score is 0.
            escape_uci = _index_to_uci(root, escape)
            self._drawing_escape_uci = escape_uci
            return SearchResult(
                bestmove_uci=escape_uci,
                ponder_uci=None,
                nodes=total_nodes,
                pv=(escape_uci,),
                score_cp=q_to_cp(0.5),
                tbhits=tb_probe.hits if tb_probe is not None else 0,
                score_mate=None,
            )
        bestmove_idx = self._played_root_action(root, allowed_root_indices, actions, visits)
        walk = _MateWalk()
        score_mate = (
            _proven_line_mate(self._tree, self._root_id, root, bestmove_idx, walk)
            if bestmove_idx >= 0 else None
        )
        # A mate score's pv is the line that delivers it, not the visit line.
        pv_indices = (
            _mate_line_pv(self._tree, self._root_id, root, bestmove_idx, score_mate, walk)
            or (_pv_from_root_action(self._tree, self._root_id, bestmove_idx)
                if bestmove_idx >= 0 else [])
        )
        bestmove = _index_to_uci(root, bestmove_idx)
        ponder = None
        if include_ponder:
            # Ponder must be aligned with the actual bestmove, not with the
            # most-visited root child (they can differ in Gumbel paths).
            if len(pv_indices) >= 2:
                ponder_idx = int(pv_indices[1])
            else:
                ponder_idx = _reply_at_child(
                    self._tree, self._root_id, int(bestmove_idx),
                )
        else:
            ponder_idx = None
        if include_ponder and ponder_idx is not None:
            after_bestmove = _after(root, int(bestmove_idx))
            if after_bestmove is not None:
                ponder = _legal_uci(after_bestmove, int(ponder_idx))
        return SearchResult(
            bestmove_uci=bestmove,
            ponder_uci=ponder,
            nodes=total_nodes,
            pv=_uci_pv(root, pv_indices),
            score_cp=q_to_cp(0.5 * (last_value + 1.0)),
            tbhits=tb_probe.hits if tb_probe is not None else 0,
            score_mate=score_mate,
        )

    def _drawing_escape_action(
        self, root: Position, allowed_root_indices: set[int] | None,
    ) -> int | None:
        """A drawing move to play instead of a proven loss, or None.

        When the network thinks the root is winning, every search path prunes
        root moves that draw at once (classic `gumbel_c`, root-parallel
        `prepare_root`). If every move that WAS searched is then proven lost,
        the root is lost on the tree (classic, pool) or drawn only through the
        pruned draw (root-parallel), and the search would play a losing move.
        Only a move that ends the game drawn on the board counts
        (`forced_draw_actions_cboard`), not one the opponent may merely
        claim; of several, the lowest action id.

        The classic runner makes the same choice itself, before any proof,
        when every move it searched scored below 0 (`gumbel_c` pruned-draw
        fallback): its survivor is then a pruned draw that is not a tree child,
        which `_emitted_action` cannot select, so it is honoured here."""
        tree, root_id = self._tree, self._root_id
        if tree is None or root_id is None:
            return None
        # getattr: tree-only workers built without __init__ (the tests' and
        # tools' bare instances) have no classic survivor.
        gi = getattr(self, "_last_gumbel_action_idx", None)
        if (
            gi is not None
            and tree.find_child(root_id, int(gi)) == -1
            and (allowed_root_indices is None or int(gi) in allowed_root_indices)
            and int(gi) in root.legal_actions()
            and forced_draw_actions_cboard(root.cboard(), [int(gi)])
        ):
            return int(gi)
        status = int(tree.get_solved_status(root_id))
        if status not in (-1, 2):
            return None
        children, _ = tree.get_children_visits(root_id)
        child_status = [
            int(tree.get_solved_status(tree.find_child(root_id, int(a))))
            for a in children.tolist()
        ]
        if status == 2 and any(cs == 2 for cs in child_status):
            return None  # a searched move draws: normal proof-preserving choice
        if any(cs != 1 for cs in child_status):
            return None  # a searched move is not proven lost
        legal = [a for a in root.legal_actions()
                 if allowed_root_indices is None or a in allowed_root_indices]
        draws = forced_draw_actions_cboard(root.cboard(), legal)
        return draws[0] if draws else None

    def _longest_proven_loss(
        self, root: Position, actions: np.ndarray, visits: np.ndarray, chosen: int,
    ) -> int:
        """On a proven-lost root, the move that delays mate longest.

        Every child is proven lost, so the visit leader / halving survivor is
        arbitrary and can be the fastest loss (mated in 1 where another move
        survives longer). Each child is ranked by how many moves it is mated
        in: exactly 1 when the opponent has a mate in one on the board after
        it (checked first, a board fact that needs no tree); else the proven
        line's distance, measured by a mate walk with its own fair share of
        the node budget (`_MATE_WALK_NODE_LIMIT` over the children, so one
        child's large proof cannot leave the later ones unmeasured). A walk
        that runs out counts as mated in 2 -- all that is known, since mate in
        one was ruled out -- and ranks just above a measured mate in 2. A
        child whose proof has no mate distance (a tablebase loss, a proof the
        walk cannot measure) ranks first. Ties keep ``chosen``, then visits."""
        tree, root_id = self._tree, self._root_id
        if (tree is None or root_id is None or actions.size < 2 or chosen < 0
                or int(tree.get_solved_status(root_id)) != -1):
            return chosen
        share = max(1, _MATE_WALK_NODE_LIMIT // int(actions.size))
        walk = _MateWalk(share)  # the memo is shared: it holds finished answers only
        best_key: tuple[float, int, int, int] | None = None
        best = chosen
        for action, n in zip(actions.tolist(), visits.tolist(), strict=True):
            after = root.copy(history=False)
            after.push(int(action))
            exhausted = 0
            if _has_mate_in_one(after):
                moves = 1.0
            else:
                walk.visits, walk.exhausted = 0, False
                mate = _proven_line_mate(tree, root_id, root, int(action), walk)
                if walk.exhausted:
                    moves, exhausted = 2.0, 1
                else:
                    moves = float("inf") if mate is None else float(abs(mate))
            key = (moves, exhausted, int(int(action) == chosen), int(n))
            if best_key is None or key > best_key:
                best_key, best = key, int(action)
        return best

    def _depth_pv_len(self, pv_indices: list[int], max_depth: int | None) -> int:
        """PV length as the ``go depth`` bound sees it.

        A PV that ends on a proven node cannot be deepened, but that alone
        does not decide the move: the visit leader can sit on a drawn or lost
        line (a stalemate in a won KQK, an in-tree twofold repetition) while an
        unproven sibling is better. So the proven end counts as complete --
        ``max_depth`` -- only when nothing better can exist: the ROOT is proven
        won or lost, the root is proven drawn AND every one of its children is
        proven, or the PV's first move is a proven win for the side to move.
        A drawn root alone does not count: the C tree marks an in-tree twofold
        LEAF drawn, and after `advance_root` reroots onto such a node (status
        copied by compaction) the new root reads drawn with unproven children
        -- `go depth 4` then stopped after one chunk on an arbitrary move. With
        every child proven no further search can reach an unproven sibling or
        change the verdict (statuses are never cleared), so waiting cannot
        improve the move even when a child's draw rests on a twofold. (A
        position whose only move stalemates never answered `go depth 4` on the
        pool / pucv paths.) Otherwise the raw length, and a ``go depth`` the
        search cannot complete waits for ``stop`` as before. On the pool /
        pucv / root-parallel paths a proven root re-visits its proven lines
        forever, so without this the depth bound never ended."""
        n = len(pv_indices)
        tree, root = self._tree, self._root_id
        if max_depth is None or n == 0 or n >= max_depth or tree is None or root is None:
            return n
        first = int(tree.find_child(root, int(pv_indices[0])))
        root_status = int(tree.get_solved_status(root))
        decided = (
            root_status in (1, -1)
            or (root_status == 2 and _every_child_proven(tree, root))
            or (first >= 0 and int(tree.get_solved_status(first)) == -1)
        )
        if not decided:
            return n
        node = root
        for action in pv_indices:
            node = int(tree.find_child(node, int(action)))
            if node < 0:
                return n
        return int(max_depth) if int(tree.get_solved_status(node)) != 0 else n

    def _root_solved_status(self) -> int:
        tree, root_id = self._tree, self._root_id
        if tree is None or root_id is None:
            return 0
        return int(tree.get_solved_status(root_id))

    def _proven_mate_within(
        self, root: Position, mate_moves: int,
        allowed_root_indices: set[int] | None,
    ) -> int | None:
        """The shortest proven mate (in moves) at the root if it is <= ``mate_moves``,
        else None. Free unless the root itself is proven won; then one shared
        `_MateWalk` budget for all root actions, and no walk at all unless the
        root's solved status or the tree's size changed since the last check
        (an idle solved root -- nothing left to expand -- would otherwise re-walk
        every `_IDLE_CHUNK_WAIT_S`). Sets ``_mate_witness_action`` to the root
        move with that mate when one is returned, and clears it otherwise."""
        self._mate_witness_action = None
        tree, root_id = self._tree, self._root_id
        if tree is None or root_id is None:
            return None
        status = int(tree.get_solved_status(root_id))
        key = (id(tree), int(root_id), status, int(tree.node_count()))
        if key == self._mate_check_key:
            return None
        self._mate_check_key = key
        if status != 1:
            return None
        best, witness, self.last_mate_walk_visits = _shortest_proven_mate(
            tree, int(root_id), root, allowed_root_indices,
        )
        if best is not None and best <= mate_moves:
            self._mate_witness_action = witness
            return best
        return None

    def _mate_hunt_keeps_tree(self) -> bool:
        """Whether a hunt's chunks (restricted, so classic Gumbel) can search
        the current tree without rebuilding it. `run_gumbel_root_many_c`
        resets a carried tree IN PLACE when its repetition rule is not the
        configured one (#1593): same object, every node renumbered from 0. The
        saved mate witness would then name a different node. All UCI paths
        now install the same rule, but refuse a mismatched tree defensively."""
        tree = self._tree
        return tree is not None and (
            int(tree.get_repetition_rule()) == repetition_rule_code(self._cfg.repetition_draw))

    def _start_mate_hunt(
        self, root: Position, allowed_root_indices: set[int] | None, mate_moves: int,
        carried: _ProvenMate | None = None,
    ) -> _MateHunt:
        """`go mate N` on a root proven won with no mate in <= N: the search
        stops growing a solved root (classic Gumbel returns at once, the
        pucv / pool paths spend every visit on the proven child), so a
        shorter mate behind an unproven move is never found when the prior
        prefers the longer one (#1595). Hunt the moves not yet proven, in
        prior order, in groups of at most `topk` (all of a group are halving
        candidates) with at least two each (a one-move root is never
        simulated), each group a narrowed root of its own, round robin; the
        solved root is kept as it is for the honest answer. A lone leftover
        move is paired with a proven non-winning one when there is one, else
        not hunted. `go mate 1` hunts only the moves that mate on the board: a
        mate in one is a board fact, so nothing else could meet the bound.

        A group root lives only in the hunt: `_park_mate_hunt` puts the real
        answer (`best_root`) back after every chunk, so no info line, reply
        book snapshot or deadline-watchdog fallback ever reads a group root."""
        tree, home = self._tree, self._root_id
        assert tree is not None
        assert home is not None
        actions, home_visits = tree.get_children_visits(home)
        status = {
            int(a): int(tree.get_solved_status(tree.find_child(home, int(a))))
            for a in actions.tolist()
            if allowed_root_indices is None or int(a) in allowed_root_indices
        }
        # The cached logits are the raw head output (possibly compact): convert
        # before indexing by action id, as `_root_policy_move` does.
        prior = None if self._root_pol_logits is None else np.asarray(
            _policy_logits_to_full(
                np.asarray(self._root_pol_logits, dtype=np.float32), cfg=self._cfg),
            dtype=np.float32,
        ).reshape(-1)
        unproven = sorted(
            (a for a, st in status.items() if st == 0
             and (mate_moves > 1 or _mates_in_one(root, a))),
            key=lambda a: -float(prior[a]) if prior is not None else 0.0,
        )
        # Draws / losses for the mover, or (`go mate 1`) moves that cannot mate.
        pads = [a for a, st in status.items() if st in (1, 2) or (st == 0 and a not in unproven)]
        best, witness, _ = _shortest_proven_mate(tree, int(home), root, allowed_root_indices)
        hunt = _MateHunt(
            tree=tree, home_root=int(home), home_support=allowed_root_indices,
            pad=pads[:1], home_actions=frozenset(int(a) for a in actions.tolist()),
            home_visits=int(home_visits.sum()),
            best_mate=best, best_root=int(home), best_support=allowed_root_indices,
            # A carried mate's lead was set by the lost hunt, not by the caller.
            owns_lead=self._info_lead_move is None or (
                carried is not None and self._info_lead_move == carried.uci),
        )
        hunt.best_proof = _proven_mate_record(tree, int(home), root, witness, best)
        hunt.carried_lead = carried
        self._lead_mate_witness(root, hunt, witness)
        topk = max(2, int(getattr(self._cfg, "topk", 16) or 16))
        n_groups = max(1, -(-len(unproven) // topk))
        size, extra = divmod(len(unproven), n_groups)
        start = 0
        for g in range(n_groups):
            end = start + size + (1 if g < extra else 0)
            hunt.add_group(unproven[start:end])
            start = end
        return hunt

    def _lead_mate_witness(self, root: Position, hunt: _MateHunt, witness: int | None) -> None:
        """Rank the shortest proven mate's move first on every info line of
        the hunt: the deadline watchdog answers with the last line's head. A
        mate carried from a lost tree (`_MateHunt.carried_lead`) that is at
        least as short keeps the lead."""
        if not hunt.owns_lead:
            return
        carried = hunt.carried_lead
        if carried is not None and (hunt.best_mate is None or carried.mate <= hunt.best_mate):
            self._info_lead_move = carried.uci
        elif witness is not None:
            self._info_lead_move = root.uci(witness)

    def _park_mate_hunt(self, root: Position, hunt: _MateHunt) -> set[int] | None:
        """After a hunt chunk: record the group's root (the runner allocates a
        new one for a new group), take a shorter proven mate there as the
        answer, and point the worker back at the answer's root. Returns the
        answer's root support. A tree replaced under the hunt (device
        recovery drops it) or reset in place (gumbel_c on a repetition-rule
        mismatch: same object, nodes renumbered, so the solved root's id names
        another node) invalidates every saved id: the tree is dropped and
        ``hunt.lost`` set, and the caller ends the hunt (rebuilding a pool's
        root for the unrestricted search that follows)."""
        tree = self._tree
        if tree is None or tree is not hunt.tree or not _mate_hunt_home_intact(tree, hunt):
            hunt.lost, hunt.tree = True, None
            # The proof dies with the tree: carry the best proven mate, read
            # when it was recorded (after a completed chunk), not from the
            # dropped or renumbered tree (#1687).
            hunt.carried = _shorter_proof(hunt.carried_lead, hunt.best_proof)
            if hunt.owns_lead:
                self._info_lead_move = None if hunt.carried is None else hunt.carried.uci
            self._reset_tree_keep_root_eval(root)
            return hunt.home_support
        if hunt.current is not None and self._root_id is not None:
            rid = int(self._root_id)
            hunt.roots[hunt.current] = rid
            if int(tree.get_solved_status(rid)) == 1:
                mate, witness, _ = _shortest_proven_mate(tree, rid, root, set(hunt.current))
                # A group proof no shorter than a carried one stays in the hunt:
                # the group's support may not hold the carried move, so its
                # lines would lead the watchdog's seed with the longer mate.
                carried = hunt.carried_lead
                if mate is not None and (hunt.best_mate is None or mate < hunt.best_mate) and (
                        carried is None or mate < carried.mate):
                    hunt.best_mate, hunt.best_root = mate, rid
                    hunt.best_support = set(hunt.current)
                    hunt.best_proof = _proven_mate_record(tree, rid, root, witness, mate)
                    self._lead_mate_witness(root, hunt, witness)
        self._root_id = hunt.best_root
        return hunt.best_support

    def _mate_hunt_advance(self, hunt: _MateHunt, completed: int) -> set[int] | None:
        """Retire the group just searched once its root is solved (its
        unproven moves are regrouped) and pick the next group (round robin,
        each on its own root so progress carries). Returns its support, or
        None when nothing is left to hunt or a whole round made no progress.
        The worker's root stays the answer's; the chunk loop switches to the
        group's root only for the chunk itself."""
        tree = self._tree
        assert tree is not None
        if hunt.current is not None:
            hunt.idle = 0 if completed > 0 else hunt.idle + 1
            rid = hunt.roots.get(hunt.current)
            if rid is not None and int(tree.get_solved_status(rid)) != 0:
                hunt.groups.remove(hunt.current)
                actions, _ = tree.get_children_visits(rid)
                hunt.add_group([
                    int(a) for a in actions.tolist()
                    if int(tree.get_solved_status(tree.find_child(rid, int(a)))) == 0
                ])
        if not hunt.groups or hunt.idle > len(hunt.groups):
            hunt.current = None
            return None
        hunt.current = hunt.groups[hunt.turn % len(hunt.groups)]
        hunt.turn += 1
        return set(hunt.current)

    def _settle_mate_hunt(self, root: Position, hunt: _MateHunt) -> set[int] | None:
        """After a hunt that met no bound: answer from the root holding the
        shortest proven mate (the solved root, or a group's) -- with its real
        distance -- and return that root's support."""
        tree = self._tree
        assert tree is not None
        _, witness, _ = _shortest_proven_mate(tree, hunt.best_root, root, hunt.best_support)
        self._root_id = hunt.best_root
        self._mate_witness_action = witness
        return hunt.best_support

    def _should_stop_search(
        self,
        *,
        stop_event: threading.Event, deadline: Deadline,
        max_nodes: int | None, max_depth: int | None,
        total_nodes: int, pv_len: int,
        time_margin_ms: float = 0.0,
        tree_growth_bytes: int = 0,
    ) -> str | None:
        """Return the first-firing stop reason, or ``None`` to keep searching.

        Reasons are checked in priority order so the caller can match the
        original sequential-break semantics — ``"tree_bytes"`` only fires when
        no earlier budget/external/depth limit was already hit, which matters
        for the tree-bytes-only final info-cb emission in :meth:`run`.

        ``time_margin_ms`` (clock games only) stops one worst-case batch BEFORE
        the hard deadline so an un-interruptible chunk can't overrun it — the
        batch-time-variance guard (see ``_batch_margin_ms``). It ranks with the
        hard-deadline "external" stop, ahead of the work bounds.

        ``tree_growth_bytes`` is the footprint the previous chunk added; the
        ``"tree_bytes"`` stop fires once the footprint PLUS that projected
        next-chunk growth would reach the Hash cap, so the resident tree stays
        under Hash instead of overshooting it by one chunk.
        """
        if stop_event.is_set() or deadline.expired():
            return "external"
        if time_margin_ms > 0.0:
            rem = deadline.remaining_ms()
            if rem is not None and rem < time_margin_ms:
                return "time_margin"
        if max_nodes is not None and total_nodes >= max_nodes:
            return "max_nodes"
        if max_depth is not None and pv_len >= max_depth:
            return "max_depth"
        if (
            self._max_tree_bytes > 0
            and self._tree is not None
            and self._tree_footprint_bytes() + max(0, int(tree_growth_bytes))
            >= self._max_tree_bytes
        ):
            return "tree_bytes"
        if self._tree_node_count() >= _TREE_NODE_ID_LIMIT:
            return "tree_ids"
        return None

    def _is_shared_tree_path(self, allowed_root_indices: set[int] | None) -> bool:
        """True when the active chunk path mutates the shared tree from multiple
        threads (multi-GPU pucv pool, or the root-parallel Gumbel
        pool — its groups own disjoint candidate subtrees but still allocate
        nodes from the one shared arena). ``searchmoves`` forces the
        single-thread gumbel path, so it is never shared-tree."""
        if allowed_root_indices is not None:
            return False
        return self._pucv_pool is not None or self._rpg_pool is not None

    def _chunk_budget(self, allowed_root_indices: set[int] | None) -> int:
        """Sims to request from the active path for one chunk.

        The multi-GPU pucv pool splits a single ``run()``'s budget across all
        GPU workers via one shared semaphore. Each worker greedily grabs up to
        ``gather`` tokens, so the per-device share must be at least ``gather``;
        otherwise (e.g. ``VLGather`` > ``--chunk-sims``) a few workers drain the
        whole budget and the rest idle — the very starvation this scaling fixes.
        Use ``max(chunk_sims, gather)`` per device. The pool still polls
        ``stop_event`` between batches, so stop latency stays ~one batch rather
        than ~one (now larger) chunk.
        """
        if allowed_root_indices is None and self._pucv_pool is not None:
            per_device = max(self._chunk_sims, self._pucv_pool.gather)
            return per_device * max(1, self._pucv_pool.n_devices)
        if allowed_root_indices is None and self._rpg_pool is not None:
            # Root-parallel Gumbel re-runs a FULL sequential-halving schedule
            # per chunk. Tiny chunks (e.g. 512) force first-phase
            # visits_per_action ≈ 5 on 20 candidates — GPU batches of size 5
            # and near-zero multi-GPU speedup. Prefer one large schedule so
            # early-phase vpa fills gather-sized batches (at 8k sims, vpa≈80
            # on 20 cands). The run loop still min()s with remaining max_nodes
            # / time-capped chunk; workers poll stop_event between gather
            # batches so clock latency stays ~one batch, not ~one schedule.
            n_groups = max(1, int(self._rpg_pool.n_groups))
            gather = max(1, int(getattr(self._rpg_pool, "gather", 256) or 256))
            # Aim for first-phase vpa ≳ gather/2: budget ≳ n_cands * rounds * vpa
            # ≈ 20 * 5 * (gather/2). Use a generous floor; remaining-node cap
            # trims this for short go nodes searches.
            target = max(
                self._chunk_sims * max(8, n_groups * 4),
                20 * 5 * max(gather // 2, 64),
            )
            return int(target)
        return self._chunk_sims

    def _time_capped_chunk(
        self, chunk: int, deadline: Deadline, total_nodes: int,
    ) -> int:
        """Shrink ``chunk`` to the sims that fit in the remaining deadline.

        The hard deadline is only checked between chunks (the classic Gumbel
        chunk cannot be interrupted) and the pucv pool isn't handed the
        deadline, so a chunk sized without the clock runs past it. Once this
        search has an nps estimate (after its first chunk), cap the chunk at
        the modelled sims for ``(remaining_ms - reserve) / _chunk_overrun_hi()``
        (this search's own nps before a model exists), floored at
        `_MIN_TIME_CAPPED_CHUNK` -- NOT at
        ``_chunk_sims``: a deadline shorter than one base chunk used to overrun
        by a whole chunk (57 ms deadline, 365 ms wall on CPU). Root-parallel
        Gumbel keeps the ``_chunk_sims`` floor (its schedule needs the sims).
        No-op for open-ended (no deadline) searches, so ``go nodes`` / untimed
        searches are untouched."""
        remaining_ms = deadline.remaining_ms()
        if remaining_ms is None:
            return chunk
        # getattr: unit tests may construct SearchWorker via object.__new__
        # without running __init__.
        rpg = getattr(self, "_rpg_pool", None) is not None
        if total_nodes <= 0:
  # First chunk: no nps estimate for this search yet. A scaled multi-GPU chunk
  # (per_device * n_devices) could run unbounded past the deadline before the
  # between-chunks check — a time forfeit on move 1. Bound it to the base
  # single-GPU granularity AND to a time cap: the chunk-time model's fit to
  # 1 / max(B, `_FIRST_CHUNK_MIN_OVERRUN`) of the usable time, or before any
  # chunk has been timed on this topology a conservative bootstrap nps. A
  # normal/long budget leaves it at _chunk_sims.
  #
  # Exception: root-parallel Gumbel *requires* a large first schedule or
  # early-phase vpa collapses (vpa≈5 at 512 sims → GPU batch starvation).
  # Cap only by time, not by base _chunk_sims.
            usable = max(0.0, remaining_ms - _stop_reserve_ms(deadline))
            fit = self._sims_for_ms(
                usable / max(self._chunk_overrun_hi(), _FIRST_CHUNK_MIN_OVERRUN),
            )
            if fit is not None:
                time_bound = max(_MIN_TIME_CAPPED_CHUNK, fit)
            else:
                time_bound = max(_MIN_FIRST_CHUNK, int(_BOOTSTRAP_NPS_PER_MS * remaining_ms))
            if rpg:
                return min(chunk, time_bound)
            return min(chunk, self._chunk_sims, time_bound)
        elapsed = deadline.elapsed_ms()
        if elapsed <= 0:
            return chunk
        nps = total_nodes / elapsed
        if rpg:
            return min(chunk, max(self._chunk_sims, int(nps * remaining_ms)))
        usable_ms = max(0.0, remaining_ms - _stop_reserve_ms(deadline))
        time_cap = self._sims_for_price(usable_ms / self._chunk_overrun_hi())
        if time_cap is None:  # no model on this topology yet: this search's nps
            time_cap = int(nps * usable_ms / self._chunk_overrun_hi())
        return min(chunk, max(_MIN_TIME_CAPPED_CHUNK, time_cap))

    def _latency_capped_chunk(
        self, chunk: int, cap_ms: float, total_nodes: int, elapsed_ms: int,
    ) -> int:
        """Shrink ``chunk`` to the sims predicted to run in ``cap_ms`` of wall
        time (the chunk-time model with this topology's overrun bound; before a
        model exists, this search's own nps, then the bootstrap rate), floored
        at the full-width chunk (`_full_width_chunk_sims`).

        A ponder phase has no deadline, so `_time_capped_chunk` never shrinks
        its chunks, and a ``ponderhit`` or ``stop`` landing mid-chunk waits for
        the whole chunk: 300-550 ms of a full 2048-sim chunk on CPU, charged to
        a clock that is already running. Measured: ponderhit at 1000 ms on the
        clock (at-once territory) answered 287 ms later. Root-parallel Gumbel
        keeps its chunk (its schedule needs the sims).

        Why the floor is the full width and not `_MIN_TIME_CAPPED_CHUNK`: every
        chunk is its own sequential-halving search, which ranks only
        ``min(topk, (sims + 1) // 2)`` root candidates, picked by prior alone
        when root noise is off (the default). A ponder phase capped to 16-sim
        chunks ranks the same 8 top-prior moves for the opponent's whole think
        time; measured on the test net, the predicted reply (outside those 8)
        had 0-1 visits after 1200 nodes, so the ponder tree had no answer to
        it. A 2 * topk - 1 sim chunk ranks every candidate a full chunk would
        (63 sims at the play default topk 32)."""
        if getattr(self, "_rpg_pool", None) is not None:
            return chunk
        fit = self._sims_for_ms(float(cap_ms) / self._chunk_overrun_hi())
        if fit is None:
            fit = (int(total_nodes * float(cap_ms) / elapsed_ms) if total_nodes > 0 and elapsed_ms > 0
                   else int(_BOOTSTRAP_NPS_PER_MS * float(cap_ms)))
        return min(chunk, max(self._full_width_chunk_sims(), fit))

    def _full_width_chunk_sims(self) -> int:
        """The smallest chunk whose sequential halving ranks ``topk`` root
        candidates (``(sims + 1) // 2 >= topk``; see
        ``gumbel_c._realized_candidate_width``), never below
        `_MIN_TIME_CAPPED_CHUNK`."""
        # getattr: unit tests construct SearchWorker via object.__new__.
        topk = int(getattr(getattr(self, "_cfg", None), "topk", 0) or 0)
        return max(_MIN_TIME_CAPPED_CHUNK, 2 * topk - 1)

    def _survivor_visits(self) -> tuple[int, int] | None:
        """``(action, visits)`` of the current halving survivor, or None when
        no visited root child is one (a PUCT path, a pruned draw)."""
        gi = self._last_gumbel_action_idx
        if gi is None:
            return None
        actions, visits = self._filtered_root_visits(None)
        mine = visits[actions == int(gi)]
        return (int(gi), int(mine[0])) if mine.size and mine[0] > 0 else None

    def _survivor_was_not_ranked(self, held: tuple[int, int]) -> bool:
        """Whether the chunk just run left ``held`` (`_survivor_visits` before
        it) out of its candidates, so that its own survivor never competed with
        that move. Every ranked candidate gets at least one simulation, so an
        unranked move is one with the same visits as before (a tree replaced
        under the chunk has none for it). False on a solved root and for a move
        proven lost: there the proof decides, not this rule."""
        action, visits = held
        tree, root_id = self._tree, self._root_id
        if tree is None or root_id is None or int(tree.get_solved_status(root_id)) != 0:
            return False
        actions, now = self._filtered_root_visits(None)
        if int(now[actions == action].sum()) != visits:
            return False
        return int(tree.get_solved_status(tree.find_child(root_id, action))) != 1

    def _ensure_shared_tree_headroom(self, upcoming_sims: int) -> int:
        """Pre-grow the shared tree for the next concurrent chunk and return the
        sim budget that actually fits under the Hash cap (0 = stop the search).

        Reserving the chunk's worst-case growth between chunks is what stops a
        ``tree_grow_*`` realloc mid-descent (use-after-free; see
        ``_TREE_MAX_LEAF_BRANCHING``). Two bounds:

        - Slots already reserved but unused (``node_capacity - node_count``) are
          already resident (zero-filled on growth) and counted in
          ``footprint_bytes()``, so filling them costs only their child edges —
          they are always usable, even when the tree already sits at the Hash
          cap. This is what keeps a small ``Hash`` from starving the very first
          chunk to an unvisited root.
        - Growing *beyond* the reservation adds ``node_bytes`` (+ the CBoard
          slot index when that cache is on) per slot to the footprint, so that
          part is capped by the remaining Hash budget, with each slot priced
          at its full node + child-edge cost. ``reserve()`` grows in steps of at
          most ``_tree_growth_step_nodes``, so the cap stays soft by at most one
          step, but we never grow past it on purpose."""
        tree = self._tree
        if tree is None:
            return int(upcoming_sims)
        sims = max(0, int(upcoming_sims))
        node_count = tree.node_count()
        node_cap = tree.node_capacity()
  # int32 node/child ids: never reserve past the id limit (C refuses anyway).
        sims = min(sims, max(0, _TREE_NODE_ID_LIMIT - node_count) // _TREE_MAX_LEAF_BRANCHING)
        if sims <= 0:
            return 0
        free = max(0, node_cap - node_count)
  # One sim expands one leaf into up to _TREE_MAX_LEAF_BRANCHING nodes (256 >
  # 218, the absolute max legal moves), so a chunk adds at most this many nodes.
        need = sims * _TREE_MAX_LEAF_BRANCHING
        if self._max_tree_bytes > 0 and need > free:
            stats = tree.memory_stats()
            used = int(tree.footprint_bytes())
            remaining = self._max_tree_bytes - used
            bytes_per_new_node = int(stats["node_bytes"]) + int(stats["child_bytes"]) + (
                int(stats["cb_slot_bytes"]) if int(stats["cb_slot_cap"]) > 0 else 0
            )
            growable = int(remaining // bytes_per_new_node) if remaining > 0 else 0
  # Usable slots = already-reserved free slots (no memory growth) + what we can
  # still grow into under the cap. Free slots are usable even at/over the cap.
            budget = free + max(0, growable)
            sims = min(sims, budget // _TREE_MAX_LEAF_BRANCHING)
            if sims <= 0:
                return 0
            need = sims * _TREE_MAX_LEAF_BRANCHING
  # child edges grow 1:1 with nodes (#edges == #nodes-1), so the same target
  # bounds the child pool too. No-op when `need` already fits in `free`; the
  # doubling allocator supplies the slack that keeps re-reserves infrequent.
        tree.reserve(node_count + need, node_count + need)
        return sims

    def _filtered_root_visits(
        self, allowed_root_indices: set[int] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Root child ``(actions, visits)``, restricted to ``allowed_root_indices``
        when a ``searchmoves`` filter is active. Empty arrays when there is no
        tree/root or nothing survives the filter. One C read + one filter, shared
        by the best-action and visit-margin helpers (polled once per chunk)."""
  # `< 0` is defence in depth: `_run_gumbel_chunk` normalises the C sentinel to
  # None, and a negative id here would raise `node_id out of range` in C.
        if self._tree is None or self._root_id is None or self._root_id < 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        actions, visits = self._tree.get_children_visits(self._root_id)
        if actions.size == 0 or allowed_root_indices is None:
            return actions, visits
        keep = np.isin(actions, np.fromiter(allowed_root_indices, dtype=np.int32))
        return actions[keep], visits[keep]

    def _emitted_action(
        self,
        actions: np.ndarray,
        visits: np.ndarray,
        allowed_root_indices: set[int] | None,
    ) -> int:
        """The action final bestmove selection would emit given pre-fetched root
        ``(actions, visits)``, or -1 if none.

        Mirrors ``_build_final_search_result``: the Gumbel path plays the
        sequential-halving survivor (``_last_gumbel_action_idx``) when it is a
        legal root child, not the visit leader; other paths (pucv / pucv pool)
        leave the survivor unset and select by visits. A known WIN/DRAW proof
        takes priority over a survivor or visit leader that would discard it."""
        if actions.size == 0:
            return -1
        proof_mask = (
            _proof_preserving_mask(self._tree, self._root_id, actions)
            if self._tree is not None and self._root_id is not None else None
        )
        gi = self._last_gumbel_action_idx
        if (
            gi is not None
            and self._tree is not None
            and self._root_id is not None
            and (allowed_root_indices is None or int(gi) in allowed_root_indices)
            and self._tree.find_child(self._root_id, int(gi)) != -1
            and (proof_mask is None or bool(np.any(actions[proof_mask] == int(gi))))
        ):
            return int(gi)
        if proof_mask is not None:
            actions, visits = actions[proof_mask], visits[proof_mask]
        return int(actions[int(np.argmax(visits))])

    def _played_root_action(
        self, root: Position, allowed_root_indices: set[int] | None,
        actions: np.ndarray | None = None, visits: np.ndarray | None = None,
    ) -> int:
        """The root move the final result plays (before a drawing escape or a
        `go mate` witness override), or -1: `_emitted_action`, then on a proven
        lost root the longest loss. The ``go depth`` bound measures THIS move's
        line, so the two can never disagree. ``actions``/``visits`` are the
        caller's `_filtered_root_visits` read, when it already has one."""
        if actions is None or visits is None:
            actions, visits = self._filtered_root_visits(allowed_root_indices)
        chosen = self._emitted_action(actions, visits, allowed_root_indices)
        return self._longest_proven_loss(root, actions, visits, chosen)

    def _in_search_lead(
        self, root: Position, allowed_root_indices: set[int] | None,
    ) -> tuple[int | None, int | None]:
        """``(escape, lead)``: the move an in-search line leads with, the move
        the result would play now. ``escape`` is the drawing escape when there
        is one (`_drawing_escape_action`, not a tree child); otherwise ``lead``
        is `_played_root_action` (None: no move)."""
        escape = self._drawing_escape_action(root, allowed_root_indices)
        if escape is not None:
            return escape, None
        played = self._played_root_action(root, allowed_root_indices)
        return None, (played if played >= 0 else None)

    def _in_search_head_uci(
        self, root: Position, allowed_root_indices: set[int] | None,
    ) -> str | None:
        """The first move an in-search info line would lead with now, or None:
        ``_info_lead_move`` when set (a `go mate` hunt's proven witness, a
        mate carried from a lost tree, a ponder phase's predicted reply), as in
        `_emit_pv_info`; else the move the result would play
        (`_in_search_lead`). Polled once per chunk for `run`'s
        ``on_best_move``, so it always agrees with the line it stands in for."""
        info_lead = getattr(self, "_info_lead_move", None)
        if info_lead is not None:
            return info_lead
        escape, lead = self._in_search_lead(root, allowed_root_indices)
        action = escape if escape is not None else lead
        return None if action is None else _legal_uci(root, action)

    def _current_best_root_action(
        self, allowed_root_indices: set[int] | None,
    ) -> int:
        """The action final bestmove selection would emit right now, or -1 if
        none. Cheap (no full PV walk) so it can be polled once per chunk."""
        actions, visits = self._filtered_root_visits(allowed_root_indices)
        return self._emitted_action(actions, visits, allowed_root_indices)

    def _root_visit_lead(
        self, allowed_root_indices: set[int] | None,
    ) -> tuple[int, int]:
        """``(emitted_action, lead)`` where ``emitted_action`` is the move final
        selection would play right now and ``lead`` is its visit count minus the
        runner-up's. ``lead`` can be negative when the played move (a Gumbel
        survivor) is not the visit leader — the abort treats that as "not
        decided" and keeps searching. ``(-1, 0)`` when there is no move."""
        actions, visits = self._filtered_root_visits(allowed_root_indices)
        best = self._emitted_action(actions, visits, allowed_root_indices)
        if best < 0:
            return -1, 0
        best_mask = actions == best
        if not bool(best_mask.any()):
            return -1, 0
        best_visits = int(visits[best_mask].max())
        others = visits[~best_mask]
        runner_up = int(others.max()) if others.size else 0
        return best, best_visits - runner_up

    def _move_is_decided(
        self, best_action: int, allowed_root_indices: set[int] | None,
    ) -> bool:
        """Complexity gate deciding *easy vs hard*: the played move is "decided"
        (safe to bank) only when it is BOTH stable — the same move for
        ``_ABORT_MIN_STABLE_CHUNKS`` consecutive chunks — AND visit-decisive — its
        share of the root visits leads the best alternative by ``_ABORT_VISIT_GAP_MARGIN``.
        A still-flipping choice or a near-tie in visit share reads as a hard position,
        so the search keeps going and uses the (over-allocated) budget. Must be called
        once per chunk: it advances the stability counter."""
        if best_action == self._abort_last_best:
            self._abort_stable_chunks += 1
        else:
            self._abort_last_best = best_action
            self._abort_stable_chunks = 0
        if self._abort_stable_chunks < _ABORT_MIN_STABLE_CHUNKS:
            return False
        actions, visits = self._filtered_root_visits(allowed_root_indices)
        if actions.size < 2:
            return True
        return _visit_gap(actions, visits, best_action) >= _ABORT_VISIT_GAP_MARGIN

    def _abort_ready(
        self,
        optimum_ms: int | None,
        deadline: Deadline,
        total_nodes: int,
        allowed_root_indices: set[int] | None,
        abort_factor: float,
    ) -> bool:
        """Lc0-style early abort with a complexity gate. Banks the clock only when
        the move final selection would play is *settled* on three signals:

        - it leads the runner-up on visits (``_root_visit_lead``);
        - it is visit-decisive and stable (``_move_is_decided`` — visit-share gap +
          best-move stability across chunks); and
        - the optimum budget is spent, OR (before it) the visit lead is already
          insurmountable within the remaining optimum (``lead > factor * sims``).

        A hard position (still-flipping choice, near-tie in visit share, or trailing
        survivor) fails the gate and keeps searching toward the hard ``deadline``
        — "use it all" on the moves that matter, which is what makes the aggressive
        over-allocation pay off. Returns False when no optimum is set, so
        node/movetime/infinite searches and the hard ``deadline`` are unaffected."""
        if optimum_ms is None:
            return False
        best, lead = self._root_visit_lead(allowed_root_indices)
        if best < 0:
  # No legal/root move: nothing to bank, keep searching toward the hard deadline.
            return False
  # Exactly one legal (or `searchmoves`) move: nothing to decide, so bank now.
  # This used to fall through to `remaining_ms <= 0` and spend the whole soft
  # target (4.7 s of a 60 s clock) on a move that cannot change. `optimum_ms` is
  # None for ponder / infinite / movetime / nodes searches (checked above), so
  # those still run until stop / ponderhit / their own limit, as UCI requires.
        if self._filtered_root_visits(allowed_root_indices)[0].size == 1:
            return True
  # A forced position (exactly one legal/root move) is decided even with a zero
  # visit lead: the C Gumbel path returns the sole action WITHOUT visiting its
  # child, so `lead` is trivially 0 — bank it instead of spending the full
  # deadline. For the multi-move case a non-positive lead means the survivor isn't
  # the visit leader (hard/unsettled), so keep searching.
        if lead <= 0:
            actions, _ = self._filtered_root_visits(allowed_root_indices)
            if actions.size != 1:
  # Unsettled (the survivor isn't the visit leader). _move_is_decided — the only
  # updater of the per-chunk stability streak — is skipped on this early return, so
  # reset the streak here: a flicker (lead>0, then lead<=0, then lead>0 again) must
  # NOT count as consecutive stable chunks toward the stability-gated abort below.
                self._abort_stable_chunks = 0
                return False
        elapsed = deadline.elapsed_ms()
        remaining_ms = optimum_ms - elapsed
  # Provable bank: a visit lead the runner-up cannot overtake within the remaining
  # optimum (lead > factor * projected remaining sims) is decisive on its own — the
  # played move can't change — so bank it even before the optimum and regardless of
  # the stability streak.
        if remaining_ms > 0:
            nps = total_nodes / max(1, elapsed)
            if lead > abort_factor * nps * remaining_ms:
                return True
  # Not (yet) provable: require the complexity gate — visit-share gap + consecutive
  # best-move stability — and only bank once the optimum budget is actually spent.
        if not self._move_is_decided(best, allowed_root_indices):
            return False
        return remaining_ms <= 0

    def run(
        self,
        root: Position | chess.Board,
        *,
        stop_event: threading.Event,
        deadline: Deadline,
        max_nodes: int | None,
        max_depth: int | None = None,
        optimum_ms: int | None = None,
        abort_factor: float = _DEFAULT_ABORT_FACTOR,
        root_moves: tuple[str, ...] = (),
        info_cb: InfoCallback | None = None,
        include_ponder: bool = False,
        allow_terminal_shortcuts: bool = True,
        on_chunk: Callable[[int], None] | None = None,
        stop_sensitive: bool = False,
        fixed_time_margin: bool = False,
        mate_moves: int | None = None,
        final_info: bool = True,
        chunk_ms_cap: float | None = None,
        info_lead_move: str | None = None,
        on_best_move: Callable[[str], None] | None = None,
    ) -> SearchResult:
        """Search until any of: stop_event set, deadline expired, max_nodes hit,
        PV length ≥ max_depth, or (``optimum_ms`` set) the visit-margin abort
        fires (see ``_abort_ready``).

        Returns when at least one chunk has run (so bestmove is always
        backed by MCTS data, never a raw priors pick).

        ``fixed_time_margin``: apply the batch-time stop margin to a deadline
        with no ``optimum_ms`` too (UCI ``movetime``), so the search stops one
        measured chunk BEFORE the deadline instead of overrunning it by up to a
        chunk. Off by default: other callers keep their exact behaviour.

        ``mate_moves`` (UCI ``go mate N``): also stop as soon as a mate in
        <= N moves is proven at the root (see ``_proven_line_mate``).

        ``final_info`` (with ``info_cb``): after the last chunk, emit the info
        lines once more with the returned ``bestmove`` as rank 1 (its own Q and
        mate score), unless the last emission already showed exactly that. The
        in-search lines rank by visits; the Gumbel survivor can differ. Off for
        a ponder phase, whose root is the position before the predicted reply.

        ``chunk_ms_cap``: size every chunk to fit this many ms of wall time
        (`_latency_capped_chunk`). For an open-ended phase whose end is awaited
        on a running clock -- a ponder phase, ended by ``ponderhit`` or ``stop``
        -- since a chunk in flight cannot be interrupted.

        ``info_lead_move`` (a ponder phase: the predicted reply): every info
        emission ranks this root move's line first, with its own Q and PV, so
        the line the engine re-expresses for the GUI's position exists even
        while the search prefers another reply. Ranking only: the search, the
        result and ``bestmove`` are unchanged.

        ``on_best_move``: called after every chunk that ran, with the move an
        in-search info line would lead with now (`_in_search_head_uci`): the
        move the result would play, or a `go mate` hunt's proven witness. The
        engine publishes it as the deadline watchdog's answer
        (`Engine._pv_snapshot`), so a go whose last chunk stalls is answered
        with its search at most one chunk stale, not from the 1 Hz info line
        (none before 1 s into the move) or a fallback.
        """
        self._info_lead_move = info_lead_move
        # The root is the engine's `Position` (#1831 slice 7): the search's
        # native root board is its `cboard()` (`_root_cboard`), its legality,
        # mates, draws and repetitions are read on it. A python-chess board
        # (tools, older tests) is replayed onto one first. The worker never
        # moves the caller's object: every look-ahead is on a copy.
        root = _as_position(root)
        # `debug on` (#1787): every chunk this search runs, for the line the
        # engine prints before the answer (`take_chunk_debug_line`). None --
        # nothing recorded -- with debug off.
        chunk_log = _ChunkLog(deadline.expires_at) if uci_debug_enabled() else None
        self._chunk_log = chunk_log
        self._chunk_log_deadline = deadline
        fen = root.fen()
  # Multi-GPU degrade bookkeeping, once per search: re-admit devices whose
  # stalled call came back clean, print pending drop/restore notes (including
  # one a parked, silenced search could not print), then -- while still
  # degraded -- say so on EVERY search, not just once.
        if (getattr(self, "_device_notes", None) or self._pucv_pool is not None
                or getattr(self, "_rpg_retired_reason", None) is not None
                or self._chain_degrade_source() is not None):
            self._start_of_search_device_report()
  # A compaction `advance_root` scheduled runs here, on this move's clock.
  # `stop_sensitive`: ponder / `go infinite`, where an uninterruptible
  # compaction would delay the answer to `stop` / `ponderhit`.
        self._resolve_pending_compaction(
            deadline, optimum_ms, max_nodes=max_nodes, stop_sensitive=stop_sensitive,
        )
        self._drop_stale_tb_probe()
        if self._tree is None or self._tree_fen != fen:
            self._tree = None
            self._root_id = None
            self._tree_fen = fen
            self._invalidate_root_caches()
  # Fresh best-move stability tracking for this move's abort gate (tree may be
  # reused across the game, so reset here rather than only on a new position).
        self._abort_last_best = -1
        self._abort_stable_chunks = 0
  # Fresh chunk-duration stats for this move's batch-time clock margin.
        self._reset_batch_timing()
        self._start_pucv_counts()

        tb_probe = self._tb_probe
        if tb_probe is not None:
            tb_probe.reset_counts()

        allowed_root_indices = _allowed_root_indices(root, root_moves)

  # No legal move at the root: checkmate or stalemate. Answer immediately with
  # the UCI null move. Without this the classic-Gumbel path leaves the root id
  # at -1 and raises `node_id out of range`, while a PUCT pool descends
  # straight into the terminal root until the deadline expires and reports
  # tens of thousands of "nodes" for zero tree growth.
        if not root.legal_actions():
            return SearchResult(
                bestmove_uci="0000",
                ponder_uci=None,
                nodes=0,
                pv=(),
                score_cp=0,
                tbhits=tb_probe.hits if tb_probe is not None else 0,
                score_mate=0 if root.is_checkmate() else None,
            )

        if allow_terminal_shortcuts:
            # Answered without searching (a limited go only: open-ended ones
            # search). Under MultiPV the lines after it come only from a tree
            # kept from an earlier search of this same position; with none,
            # no other move has a score and only this line prints (#1728,
            # #1713's rule). `Engine` prints the line itself when we do not.
            mate = _try_immediate_checkmate(
                root, allowed_root_indices=allowed_root_indices,
            )
            if mate is not None:
                if info_cb is not None and self._kept_tree_can_follow():
                    info_cb(
                        nodes=mate.nodes, elapsed_ms=deadline.elapsed_ms(),
                        score_cp=mate.score_cp, pv=mate.pv, tbhits=mate.tbhits,
                        score_mate=mate.score_mate, multipv=1, wdl=None,
                    )
                    self._emit_kept_tree_lines_after(
                        info_cb, root, mate, deadline, allowed_root_indices,
                    )
                return mate

        # Under `searchmoves` too (#1740): the best tablebase move AMONG them.
        # A restricted TB root once went to the search, whose first
        # uninterruptible chunk ran past a 70 ms deadline into the watchdog.
        short = (
            None
            if allowed_root_indices is not None and not allowed_root_indices
            else self._try_tb_shortcut(
                root,
                deadline,
                info_cb,
                include_ponder=include_ponder,
                allowed_root_indices=allowed_root_indices,
                report=True,
                stop_event=stop_event,
            )
        )
        if short is not None:
            return short
        tb_key = _tb_root_key(root, allowed_root_indices, include_ponder, self._tb_epoch)

        if allowed_root_indices is not None and not allowed_root_indices:
            return SearchResult(
                bestmove_uci="0000",
                ponder_uci=None,
                nodes=0,
                pv=(),
                score_cp=0,
                tbhits=tb_probe.hits if tb_probe is not None else 0,
            )

        self._last_gumbel_action_idx = None
        self._seldepth = 0
        self._last_pv_info_key = None
        self._last_pv_info_note = None
        self._drawing_escape_uci = None
        self.last_stop_reason = None
        if chunk_log is not None:
            chunk_log.searched = True
        # When (ms, nodes) a clocked go first saw its root proven (#1747).
        self.root_proven_at = None
        self._pool_search_counts = PoolSearchCounts()
        self._mate_check_key = None
        self._ensure_root_eval_cached(root, tb_probe)
        if allowed_root_indices is not None and self._rpg_pool is not None:
            # Convert an RPG-shaped tree once for this restricted search.
            # Later classic chunks must retain their own tree progress. Keep
            # the current root heads for the declined-root prior fallback.
            pol, wdl, key, probed = (self._root_pol_logits, self._root_wdl_logits,
                                     self._root_pol_key, self._root_wdl_tb_probed)
            self.reset_tree()
            self._root_pol_logits, self._root_wdl_logits = pol, wdl
            self._root_pol_key, self._root_wdl_tb_probed = key, probed
        self._revert_pre_root_draws(root)
        _rate_nodes_before = self._tree_node_count()
        _rate_t0 = time.monotonic()
        self._pre_expand_root_for_pool(
            root,
            allowed_root_indices,
            allow_terminal_shortcuts=allow_terminal_shortcuts,
        )
        # Lc0-style visit-dependent Cpuct (no-op when factor<=0).
        if self._tree is not None:
            self._tree.set_cpuct_scaling(
                float(getattr(self._cfg, "cpuct_factor", 0.0) or 0.0),
                float(getattr(self._cfg, "cpuct_base", 38739.0) or 38739.0),
            )

        total_nodes = 0
        last_info_ms = -1
  # Track whether any info line went out (periodic tick, tree-full stop, ...).
        info_emitted = [False]
        if info_cb is not None:
            outer_info_cb = info_cb

            def _tracking_info_cb(**fields: Any) -> None:
                info_emitted[0] = True
                outer_info_cb(**fields)

            info_cb = cast("InfoCallback", _tracking_info_cb)
        last_value = 0.0
        pv_indices: list[int] = []
        elapsed = 0
  # Starting budget for this move — caps the batch-time margin so a bad early
  # estimate can't reserve away the whole move (see `_MAX_BATCH_MARGIN_FRACTION`).
        start_remaining_ms = deadline.remaining_ms()
        witness_checks_remaining = _SOLVED_ROOT_TB_CHECK_LIMIT
        witness_checks_total = 0
  # A time-managed search of a forced root banks after its first chunk (see
  # `_abort_ready`); keep that chunk small — it only has to produce the info
  # line's score/PV, not spend a full chunk of evaluations on one move.
        forced_root = optimum_ms is not None and _root_move_count(
            root, allowed_root_indices,
        ) == 1
        mate_forced_root = mate_moves is not None and _root_move_count(
            root, allowed_root_indices,
        ) == 1
        mate_hunt: _MateHunt | None = None
        # A proven mate of a hunt whose tree was replaced (#1687).
        carried_mate: _ProvenMate | None = None

        def witness_stop() -> bool:
            nonlocal witness_checks_remaining
            if stop_event.is_set() or deadline.expired() or witness_checks_remaining <= 0:
                return True
            witness_checks_remaining -= 1
            return False

  # The carried subtree's choices, before the first chunk can make this search
  # unreachable (see `reply_book_bestmove`).
        self._snapshot_reply_book(root, force=True)
  # Size of the chunk that chose the current halving survivor, counted up to the
  # full-width chunk: a wider one ranks no more root moves.
        survivor_width = 0
        adopted: SearchResult | None = None
        classic_timing: _RestrictedTiming | None = None
        while True:
            # A given-up root probe that has returned since: its exact answer
            # beats any search (the 50-move edge, P2-1 on #1795).
            adopted = self._adopt_late_tb_answer(tb_key, root, info_cb, deadline, allowed_root_indices)
            if adopted is not None:
                break
  # Hash-capped growth step on whatever tree the previous chunk left (the
  # classic Gumbel path creates its tree inside the first chunk).
            self._sync_tree_growth_step()
            chunk = self._chunk_budget(allowed_root_indices)
            if max_nodes is not None:
                remaining = max_nodes - total_nodes
                if remaining <= 0:
                    break
                chunk = min(chunk, remaining)
            # Restricted roots always run classic chunks, even beside RPG.
            # In that case neither the installed fit nor its schedule floor
            # describes this chunk. Recheck on every mate-hunt transition.
            restricted = None
            if allowed_root_indices is not None and self._installed_chunk_route() != "classic":
                if classic_timing is None:
                    classic_timing = _RestrictedTiming()
                restricted = classic_timing
                remaining_ms = deadline.remaining_ms()
                if remaining_ms is not None:
                    chunk = restricted.cap(chunk, max(0.0, remaining_ms - _stop_reserve_ms(deadline)),
                                           _MIN_TIME_CAPPED_CHUNK)
                if chunk_ms_cap is not None:
                    chunk = restricted.cap(chunk, chunk_ms_cap, self._full_width_chunk_sims())
            else:
                chunk = self._time_capped_chunk(chunk, deadline, total_nodes)
                if chunk_ms_cap is not None:
                    chunk = self._latency_capped_chunk(
                        chunk, chunk_ms_cap, total_nodes, deadline.elapsed_ms(),
                    )
            if forced_root:
                chunk = min(chunk, _FORCED_ROOT_CHUNK_SIMS)
            if max_depth is not None:
  # UCI `go depth N`: the PV length is checked only between chunks, so a first
  # chunk of ChunkSims ran 2048 sims for `go depth 3` (reported depth 5) and
  # `go depth 0` searched. No search for depth <= 0; otherwise the nodes at
  # most double per chunk, so the search stops within 2x the sims it needed.
                if max_depth <= 0:
                    self.last_stop_reason = "max_depth"
                    break
                chunk = min(chunk, max(_MIN_TIME_CAPPED_CHUNK, total_nodes))

  # Shared-tree (multi-GPU pucv / RPG) chunks descend lock-free from N
  # threads; grow the arena now, while quiescent, so the chunk can't realloc
  # mid-descent (use-after-free). The pre-grow is bounded by the Hash cap and
  # returns the sims that fit; 0 means we're at the cap, so stop (same final
  # info as the tree_bytes stop) rather than grow past the user's setting.
            if self._is_shared_tree_path(allowed_root_indices):
                chunk = self._ensure_shared_tree_headroom(chunk)
                if chunk <= 0:
                    tree_now = self._tree
                    self.last_stop_reason = (
                        "tree_ids"
                        if tree_now is not None
                        and int(tree_now.node_count()) + _TREE_MAX_LEAF_BRANCHING > _TREE_NODE_ID_LIMIT
                        else "tree_bytes"
                    )
                    if info_cb is not None and self._root_id is not None:
                        self._emit_pv_info(
                            info_cb, root, float(last_value), total_nodes,
                            deadline.elapsed_ms(), tb_probe,
                            allowed_root_indices=allowed_root_indices,
                            note=self._tree_full_note(
                                deadline.elapsed_ms(), deadline, self.last_stop_reason,
                            ),
                        )
                    break

            _chunk_pred_ms = None
            if chunk_log is not None:
                predict = restricted.predict if restricted is not None else self._price_chunk_ms
                _chunk_pred_ms = predict(int(chunk))
            _chunk_restricted = allowed_root_indices is not None
            _chunk_t0 = time.monotonic()
            _footprint_before = self._tree_footprint_bytes()
            _visits_before = self._root_visit_snapshot()
            _nodes_before_chunk = self._tree_node_count()
  # Each chunk is its own sequential halving over the top ``(sims + 1) // 2``
  # root moves by prior, so a small last chunk may not rank the move a wider one
  # chose: `go nodes 2049` ended on a 1-simulation chunk and played the top prior
  # move instead of the free queen 2048 simulations had found. Such a chunk adds
  # its simulations to the tree and leaves the chosen move alone.
            chunk_width = min(int(chunk), self._full_width_chunk_sims())
            held = self._survivor_visits() if chunk_width < survivor_width else None
            held_value = last_value
            try:
                if mate_hunt is not None and mate_hunt.current is not None:
                    # Only the chunk itself runs on the group's root (a new
                    # group narrows the solved root, which the runner
                    # rebuilds); switched inside the `try`, so a raise at any
                    # point is parked back on the answer's root.
                    self._root_id = mate_hunt.roots.get(mate_hunt.current, mate_hunt.home_root)
                    _visits_before = self._root_visit_snapshot()
                last_value, completed = self._run_one_chunk(
                    chunk, root, stop_event,
                    tb_probe, allowed_root_indices,
                    allow_terminal_shortcuts=allow_terminal_shortcuts,
                    witness_stop_fn=witness_stop,
                    abandon_on_stop=stop_sensitive,
                )
            except SolvedRootWitnessUnavailable as exc:
                self._tree = exc.partial_result[4]
                rid = int(exc.partial_result[5][0])
                self._root_id = rid if rid >= 0 else None
                self._last_gumbel_action_idx = None
                # Count what the interrupted native chunk really simulated
                # (root visit growth), not the requested chunk.
                # An incomplete chunk is not yet an exhausted whole go.
                _witness_grown = self._root_visits_added(_visits_before)
                if chunk_log is not None:
                    chunk_log.append(_ChunkRecord(_chunk_t0, time.monotonic(), int(chunk),
                                                  int(_witness_grown), _chunk_pred_ms),
                                     restricted=_chunk_restricted)
                if mate_hunt is not None:
                    allowed_root_indices = self._park_mate_hunt(root, mate_hunt)
                    if mate_hunt.lost:  # as after a normal chunk (below)
                        carried_mate, mate_hunt = mate_hunt.carried, None
                        self._pre_expand_root_for_pool(
                            root, allowed_root_indices,
                            allow_terminal_shortcuts=allow_terminal_shortcuts,
                        )
                        total_nodes += _witness_grown
                        continue
                total_nodes += _witness_grown
                witness_checks_total += exc.child_checks.get(0, 0)
                exc.child_checks[0] = witness_checks_total
                if _witness_grown > 0:
                    self._record_batch_ms((time.monotonic() - _chunk_t0) * 1000.0)
                if on_chunk is not None:
                    on_chunk(total_nodes)
                pv_indices, _, _ = self._maybe_emit_pv_info(
                    root=root, deadline=deadline, last_value=0.0,
                    total_nodes=total_nodes, info_cb=None, max_depth=max_depth,
                    last_info_ms=last_info_ms, tb_probe=tb_probe,
                    allowed_root_indices=allowed_root_indices,
                )
                if self._should_stop_search(
                    stop_event=stop_event, deadline=deadline,
                    max_nodes=max_nodes, max_depth=max_depth,
                    total_nodes=total_nodes, pv_len=self._depth_pv_len(pv_indices, max_depth),
                    time_margin_ms=self._clock_time_margin_ms(optimum_ms, start_remaining_ms, fixed_time=fixed_time_margin),
                ) is not None:
                    raise
                # Same zero-progress rule as a normal chunk (below): an
                # interrupted chunk that simulated nothing cannot move a node /
                # depth bound, so retrying would spin forever. Re-raise, which
                # ends the go with the engine's witness fallback move (the
                # pre-#1265 terminal behaviour); without a bound, idle on the
                # stop event instead of spinning a core.
                if _witness_grown == 0:
                    if max_nodes is not None or max_depth is not None:
                        raise
                    if not stop_event.is_set():
                        stop_event.wait(_IDLE_CHUNK_WAIT_S)
                # No preserving move exists yet to justify a visit-margin
                # abort or a proven-value PV. Continue within the original cap.
                continue
            except BaseException:
                if chunk_log is not None:  # the go answers from its fallback (Codex P2 on #1801)
                    chunk_log.append(_ChunkRecord(_chunk_t0, time.monotonic(), int(chunk), 0,
                                                  _chunk_pred_ms, raised=True),
                                     restricted=_chunk_restricted)
                if mate_hunt is not None:
                    self._park_mate_hunt(root, mate_hunt)  # never leave a group root behind
                raise
            if chunk_log is not None:
                chunk_log.append(_ChunkRecord(_chunk_t0, time.monotonic(), int(chunk),
                                              int(completed), _chunk_pred_ms),
                                 restricted=_chunk_restricted)
            if mate_hunt is not None:
                allowed_root_indices = self._park_mate_hunt(root, mate_hunt)
                if mate_hunt.lost:
                    # Device recovery replaced the tree: the saved roots are
                    # gone, so search the whole support afresh. That happens
                    # only beside a live multi-GPU pool, whose next
                    # (unrestricted) chunk needs an expanded root, and the
                    # go's one pre-expansion ran before the hunt: rebuild it,
                    # as the RPG retirement does. A no-op for a `searchmoves`
                    # support and on the classic path (its runner builds the
                    # tree). The proven mate it held is carried (#1687).
                    carried_mate, mate_hunt = mate_hunt.carried, None
                    self._pre_expand_root_for_pool(
                        root, allowed_root_indices,
                        allow_terminal_shortcuts=allow_terminal_shortcuts,
                    )
                    total_nodes += int(completed)
                    continue
            if held is not None and self._survivor_was_not_ranked(held):
                self._last_gumbel_action_idx, last_value = held[0], held_value
            else:
                survivor_width = chunk_width
  # Time the (un-interruptible) chunk so the batch-time clock margin below can
  # reserve one worst-case batch before the hard deadline. A chunk that did no
  # work (declined/forced root) took ~0 ms and would drag the batch-time
  # statistics toward zero, shrinking the margin for the real chunks.
            if int(completed) > 0:
                _chunk_ms = (time.monotonic() - _chunk_t0) * 1000.0
                self._record_batch_ms(_chunk_ms)
                # The price is the installed path's (#1791 edge): a chunk
                # that ran elsewhere -- a `searchmoves` chunk on the classic
                # path beside a pucv chunker or a pool -- is neither judged
                # against nor folded into it.
                if restricted is not None:
                    restricted.ms += _chunk_ms
                    restricted.sims += int(completed)
                elif getattr(self, "_last_chunk_route", None) == self._installed_chunk_route():
                    self._note_chunk_overrun(int(completed), _chunk_ms)  # judged first,
                    self._note_chunk_time(int(completed), _chunk_ms)  # then folded in
                self._snapshot_reply_book(root)
  # Count the sims actually completed, not the requested chunk: a pool chunk
  # cut short by stop_event would otherwise inflate reported nodes AND the nps
  # estimate `_time_capped_chunk` sizes later chunks with.
            total_nodes += int(completed)
  # The C Gumbel path declines roots `CBoard.is_game_over()` reports (claimable
  # draws included) and returns no root id — see `_run_gumbel_chunk`. There is
  # nothing to search or read, and another chunk would decline identically, so
  # stop now and let `_build_final_search_result` answer from the cached root
  # prior instead of walking a -1 node id.
            if self._root_id is None:
  # A declined root ran no simulation; `_run_one_chunk` now reports the root's
  # real visit growth, but keep the reset explicit — 0 is the truth, and it is
  # what makes this move findable in a banked per-move CSV.
                total_nodes = 0
                break
  # Per-chunk instrumentation hook (offline analysis of the accumulating tree —
  # the states the abort actually decides between). Fired after each chunk with
  # the cumulative node count; the callback reads worker root state itself.
            if on_chunk is not None:
                on_chunk(total_nodes)
            if on_best_move is not None:
                head_uci = self._in_search_head_uci(root, allowed_root_indices)
                if head_uci is not None:
                    on_best_move(head_uci)

            pv_indices, last_info_ms, elapsed = self._maybe_emit_pv_info(
                root=root, deadline=deadline,
                last_value=last_value, total_nodes=total_nodes,
                info_cb=info_cb, max_depth=max_depth,
                last_info_ms=last_info_ms, tb_probe=tb_probe,
                allowed_root_indices=allowed_root_indices,
            )

            if (
                allowed_root_indices is None
                and self._rpg_pool is not None
                and self._rpg_pool.last_stats().root_finished
            ):
                # Exact root / single-action completion is independent of
                # simulations. Do not spin until a budget or deadline expires.
                break

  # Batch-time-variance clock margin: clock games only, capped so a bad early
  # estimate can't reserve away the whole move (see `_clock_time_margin_ms`).
            time_margin_ms = self._timed_stop_margin_ms(
                optimum_ms, start_remaining_ms, deadline, total_nodes, fixed_time=fixed_time_margin,
                restricted=restricted,
            )
            stop_reason = self._should_stop_search(
                stop_event=stop_event, deadline=deadline,
                max_nodes=max_nodes, max_depth=max_depth,
                total_nodes=total_nodes, pv_len=self._depth_pv_len(pv_indices, max_depth),
                time_margin_ms=time_margin_ms,
                tree_growth_bytes=self._tree_footprint_bytes() - _footprint_before,
            )
            if stop_reason is None and mate_moves is not None:
                if self._proven_mate_within(root, mate_moves, allowed_root_indices) is not None:
                    stop_reason = "mate"
                elif not mate_forced_root and self._rpg_pool is None and (
                        mate_hunt is not None
                        or (self._root_solved_status() == 1 and self._mate_hunt_keeps_tree())):
                    # Won, but no mate in <= N proven: hunt the unproven moves
                    # instead of stopping on (or idling over) the solved root.
                    started = mate_hunt is None
                    if mate_hunt is None:
                        mate_hunt = self._start_mate_hunt(
                            root, allowed_root_indices, int(mate_moves), carried_mate,
                        )
                    support = self._mate_hunt_advance(mate_hunt, int(completed))
                    if info_cb is not None and (started or support is None):
                        self._emit_pv_info(
                            info_cb, root, float(last_value), total_nodes,
                            deadline.elapsed_ms(), tb_probe,
                            allowed_root_indices=allowed_root_indices,
                            note=_mate_hunt_note(mate_hunt, int(mate_moves), started=started),
                        )
                    if support is None:
                        stop_reason = "mate_solved_root"
                    else:
                        allowed_root_indices = support
                        continue
                elif int(completed) == 0 and self._root_solved_status() != 0:
                    # `go mate N` on a root already proven (won with no mate in
                    # <= N found, drawn, or lost) that the search cannot grow:
                    # no later chunk can prove anything new, so idling to the
                    # implicit cap would only burn the clock.
                    stop_reason = "mate_solved_root"
                elif mate_forced_root and (
                    int(completed) == 0
                    # Won / lost; a drawn forced root (no mate for the mover
                    # can exist) ends at the forced-root budget below.
                    or self._root_solved_status() in (1, -1)
                    or total_nodes >= _FORCED_ROOT_MATE_SIMS_PER_MOVE * int(mate_moves)
                ):
                    # A forced root: the move is decided, so the only open
                    # question is a mate for the mover behind it. Answer when
                    # the search cannot grow (the classic path returns the sole
                    # move without simulating), when the root is proven (its
                    # one child is: won with no mate <= N found, drawn, lost),
                    # or once the forced-root mate budget is spent. The pool /
                    # PUCT paths simulate a forced root (completed > 0) and
                    # would otherwise run to the implicit 60 s cap.
                    stop_reason = "mate_forced_root"
                elif self._root_solved_status() == -1:
                    # The side to move is proven lost: no mate for it can be
                    # found, and the pool / PUCT paths, which keep visiting
                    # the proven lines, would otherwise run to the implicit cap.
                    stop_reason = "mate_unreachable"
            if stop_reason is not None:
                self.last_stop_reason = stop_reason
  # Tree-bytes stops emit a final info line whose `string` names the reason —
  # a memory stop before the time budget is spent must never be silent. Other
  # stop reasons either already emitted via _maybe_emit_pv_info or want quiet exit.
                if stop_reason in ("tree_bytes", "tree_ids") and info_cb is not None:
                    assert self._root_id is not None
                    self._emit_pv_info(
                        info_cb, root, float(last_value),
                        total_nodes, elapsed, tb_probe,
                        allowed_root_indices=allowed_root_indices,
                        note=self._tree_full_note(elapsed, deadline, stop_reason),
                    )
                break

  # Visit-margin abort: bank the clock once the move we would play is decided
  # for the remaining optimum budget. Checked after the hard stop reasons so
  # the deadline / node / depth bounds always win, and a no-op when no optimum
  # is set (node / movetime / infinite searches).
            if self._abort_ready(
                optimum_ms, deadline, total_nodes, allowed_root_indices, abort_factor,
            ):
                break
            if (self.root_proven_at is None and deadline.remaining_ms() is not None
                    and self._root_solved_status() != 0):
                self.root_proven_at = (int(deadline.elapsed_ms()), int(total_nodes))
  # A chunk that completed nothing (forced root: the Gumbel path returns the
  # sole action without simulating) cannot make progress. Under a node or depth
  # bound that bound can then never be reached, so stop; otherwise (ponder /
  # infinite / movetime, which must run until stop or their deadline) idle
  # briefly on the stop event instead of spinning a core.
            if (not stop_event.is_set() and not stop_sensitive
                    and deadline.remaining_ms() is not None  # under a clock
                    and max_nodes is None and max_depth is None and mate_moves is None
                    and (int(completed) == 0 or self._tree_node_count() == _nodes_before_chunk)
                    and self._root_solved_status() != 0):
                # A proven root (won, drawn or lost) under a clock that the
                # chunk did not grow -- classic Gumbel completes nothing on it,
                # a PUCT pool only revisits the proven lines -- cannot
                # change the answer: answer from the proof now rather than run
                # to the deadline, where a slow last chunk let the watchdog
                # answer instead (#1727). Ponder / infinite (or no deadline)
                # still wait for their stop; node / depth bounds and `go mate`
                # keep theirs.
                # One such chunk is enough (#1741). A root proven by mate /
                # terminal lines cannot grow: selection returns a
                # proven-winning child outright (`_mcts_tree.c`, the solved
                # pre-pass), so every later descent follows the proven lines
                # into solved nodes and none expands -- more chunks cannot
                # find a shorter mate. A proof through a tablebase-solved node
                # is different: such a node is expanded with unproven children
                # and a PUCT descent keeps growing below it, so this stop does not
                # fire and the go keeps its clock. Either way the root move is
                # fixed by the proof. A rising `hashfull` on a mate-proven
                # root is the arena's growth-step reserve, not new nodes.
                self.last_stop_reason = "solved_root"
                break
            if int(completed) == 0 and not stop_event.is_set():
                if max_nodes is not None or max_depth is not None:
                    self.last_stop_reason = "no_progress"
                    break
                stop_event.wait(_IDLE_CHUNK_WAIT_S)

        self._record_growth_rate(
            total_nodes, _rate_nodes_before, (time.monotonic() - _rate_t0) * 1000.0,
        )
        if adopted is not None:
            if mate_hunt is not None:
                self._park_mate_hunt(root, mate_hunt)  # never leave a group root behind
            return adopted
  # A `go mate N` stop plays the root move whose proof met the bound. Final
  # selection is outcome-only (Gumbel survivor, then visits among the proven
  # wins), so it could otherwise answer another proven win with a longer mate
  # or no distance at all (root-parallel Gumbel proves several candidates at
  # once). The final info lines keep their full support: `lead_move` ranks the
  # witness first.
        if mate_hunt is not None and self.last_stop_reason != "mate":
            allowed_root_indices = self._settle_mate_hunt(root, mate_hunt)
        result_allowed = allowed_root_indices
        if ((self.last_stop_reason == "mate" or mate_hunt is not None)
                and self._mate_witness_action is not None):
            result_allowed = {self._mate_witness_action}
        result = self._build_final_search_result(
            root=root, total_nodes=total_nodes,
            last_value=last_value, tb_probe=tb_probe,
            allowed_root_indices=result_allowed,
            include_ponder=include_ponder,
            unsearched_reason=GO_DEPTH_ZERO if max_depth is not None and max_depth <= 0 else None,
        )
  # A mate proven before the tree was replaced outlives it (#1687): answer it
  # unless the search since proved one at least as short.
        # Re-checked against THIS board when answered, not only when recorded:
        # a guard against an illegal or non-mating line, NOT a proof -- on
        # another position the line may replay to mate while the defender has
        # other replies. What keeps a stale carry out is that it lives for one
        # go (`carried_mate` is local to this call).
        carried_answer = carried_mate is not None and (
            result.score_mate is None or result.score_mate <= 0
            or carried_mate.mate < result.score_mate
        ) and _delivers_mate(root, carried_mate.pv, carried_mate.mate)
        if (carried_mate is not None and not carried_answer
                and self._info_lead_move == carried_mate.uci):
            self._info_lead_move = None  # superseded: the final line leads with bestmove
        if carried_answer:
            assert carried_mate is not None
            result = dataclasses.replace(
                result, bestmove_uci=carried_mate.uci, pv=carried_mate.pv,
                score_mate=carried_mate.mate, score_cp=q_to_cp(1.0),  # a won root, not the fresh tree's
                ponder_uci=(carried_mate.pv[1] if include_ponder and len(carried_mate.pv) > 1
                            else None),
            )
  # Every search that reached the tree reports at least one info line (score +
  # pv) before bestmove: a forced root banks after one chunk, long before the
  # first 1 s info tick, and GUIs / broadcasts expect a line per move. With
  # `final_info` the last line set leads with the move `bestmove` plays: GUIs
  # and match logs show the last PV and score as the engine's choice.
        if info_cb is not None and carried_answer:
            # The proof's tree is gone, so its line cannot come from the tree.
            assert carried_mate is not None
            info_cb(
                nodes=total_nodes,
                elapsed_ms=deadline.elapsed_ms(),
                score_cp=result.score_cp,
                pv=carried_mate.pv,
                tbhits=tb_probe.hits if tb_probe is not None else 0,
                score_mate=carried_mate.mate,
                multipv=1 if self._multi_pv > 1 else None,
                wdl=(1000, 0, 0) if self._show_wdl else None,
                string="mate proven before the search tree was replaced",
                hashfull=self._hashfull_permille(),
                seldepth=max(self._seldepth, len(carried_mate.pv)),
            )
            if self._multi_pv > 1 and self._tree is not None and self._root_id is not None:
                # MultiPV 2..N (#1700): the fresh tree's searched lines, ranked
                # as the in-search set after the loss (led by the carried
                # move) ranks them. The lost tree's other lines went with it,
                # and a move the fresh tree has not searched has no score.
                self._emit_pv_info(
                    info_cb, root, float(last_value), total_nodes,
                    deadline.elapsed_ms(), tb_probe,
                    allowed_root_indices=allowed_root_indices,
                    after_line=carried_mate.uci,
                )
        elif info_cb is not None and self._drawing_escape_uci is not None:
            # The drawing escape is not a tree child, so the PV lines cannot
            # lead with it: report it on its own line, matching bestmove.
            info_cb(
                nodes=total_nodes,
                elapsed_ms=deadline.elapsed_ms(),
                score_cp=q_to_cp(0.5),
                pv=(self._drawing_escape_uci,),
                tbhits=tb_probe.hits if tb_probe is not None else 0,
                score_mate=None,
                multipv=1 if self._multi_pv > 1 else None,
                wdl=(0, 1000, 0) if self._show_wdl else None,
                string="every searched move is lost or below a draw; playing a move that draws",
                hashfull=self._hashfull_permille(),
                seldepth=max(self._seldepth, 1),
            )
        elif info_cb is not None and self._root_id is not None and (
                final_info or not info_emitted[0]):
            self._emit_pv_info(
                info_cb, root, float(last_value), total_nodes,
                deadline.elapsed_ms(), tb_probe,
                allowed_root_indices=allowed_root_indices,
                lead_move=result.bestmove_uci if final_info else None,
                note=self._proven_root_note(deadline, total_nodes) if final_info else None,
            )
        # Once more just before the result goes out (its `info` line then
        # follows the search's, so the last line matches the bestmove).
        late = self._adopt_late_tb_answer(tb_key, root, info_cb, deadline, allowed_root_indices)
        if late is not None:
            return late
        return result

    def _proven_root_note(self, deadline: Deadline, total_nodes: int) -> str | None:
        """The final line's ``string`` for a clocked go whose root was proven
        before it stopped, or None (#1747). A proven root searched on to its
        end says when it was proven and what it cost after that -- the measurement a rule for
        drawn / lost roots needs from a game log. Silent for the `solved_root`
        stop (nothing spent) and for an untimed go."""
        proven = self.root_proven_at
        if proven is None or self.last_stop_reason == "solved_root":
            return None
        status = {1: "won", 2: "drawn", -1: "lost"}.get(self._root_solved_status(), "proven")
        at_ms, at_nodes = proven
        return (f"proven {status} root searched on: proven at {at_ms} ms, then "
                f"{max(0, int(deadline.elapsed_ms()) - at_ms)} ms and "
                f"{max(0, int(total_nodes) - at_nodes)} nodes more "
                f"(stop: {self.last_stop_reason or 'deadline'})")

    def _run_gumbel_chunk(
        self,
        chunk: int,
        root: Position,
        tb_probe,
        allowed_root_indices: set[int] | None = None,
        allow_terminal_shortcuts: bool = True,
        witness_stop_fn: Callable[[], bool] | None = None,
        evaluator: Any = None,
        abandon_event: threading.Event | None = None,
    ) -> float:
        try:
            return self._run_gumbel_chunk_inner(
                chunk, root, tb_probe, allowed_root_indices,
                allow_terminal_shortcuts=allow_terminal_shortcuts,
                witness_stop_fn=witness_stop_fn,
                evaluator=evaluator if evaluator is not None else self._classic_evaluator(),
                abandon_event=abandon_event,
            )
        finally:
            # A routing-chain device, or a root-parallel group carrying classic
            # Gumbel after a retirement, dropped mid-chunk is announced here --
            # before this move's bestmove.
            if (self._chain_degrade_source() is not None
                    or getattr(self, "_rpg_rows_pool", None) is not None):
                self._flush_device_notes()

    def _run_gumbel_chunk_inner(
        self,
        chunk: int,
        root: Position,
        tb_probe,
        allowed_root_indices: set[int] | None,
        *,
        allow_terminal_shortcuts: bool,
        witness_stop_fn: Callable[[], bool] | None,
        evaluator: Any,
        abandon_event: threading.Event | None = None,
    ) -> float:
        # Opt-in abandon (ponder / `go infinite` only, `_run_one_chunk`'s
        # ``abandon_on_stop``): polled between NN batches; True discards the
        # in-flight remainder of this chunk. The action returned for an
        # abandoned chunk is the visit leader of its completed simulations,
        # ties broken by the halving score (`gumbel_c._abandoned_answer`).
        def _abandon() -> bool:
            assert abandon_event is not None
            return abandon_event.is_set()

        gumbel_result = run_gumbel_root_many_c(
            model=None,
            boards=None,
            cboards=[self._root_cboard(root)],
            device=self._device,
            rng=self._rng,
            cfg=dataclasses.replace(
                self._cfg,
                simulations=chunk,
  # `add_noise` was hard-coded False here, which made the whole root-noise
  # mechanism unreachable from the engine. Deriving the gate from the scale
  # keeps the default (scale 0.0) bit-identical to that while giving
  # `GumbelScale` somewhere to land. `temperature` stays 0: match play picks
  # the best-scored survivor, noise only perturbs which candidates get looked
  # at, not which of them is finally played.
                add_noise=self._root_noise_scale > 0.0,
                gumbel_scale=self._root_noise_scale,
                temperature=0.0,
            ),
            evaluator=evaluator,
            pre_pol_logits=self._root_pol_logits,
            pre_wdl_logits=self._root_wdl_logits,
            tree=self._tree,
            root_node_ids=[self._root_id] if self._root_id is not None else None,
            allowed_root_indices_batch=[allowed_root_indices],
            allow_terminal_root_shortcuts=allow_terminal_shortcuts,
            tb_probe=tb_probe,
            pre_wdl_logits_tb_probed=self._root_wdl_tb_probed,
            witness_stop_fn=witness_stop_fn,
            target_batch=self._minibatch_size,
  # C17: without this the classic-Gumbel UCI path runs the
  # PRE-virtual-loss search --- a later halving rep re-walks an unchanged tree
  # back onto a leaf already in the batch and back-propagates the same value
  # again. The PUCT / pool sibling call sites above all pass
  # `self._vloss_weight`; this one silently did not, so the knob (and its UCI
  # `--vloss-weight` flag) was dead on the only path that uses Gumbel.
            vloss_weight=self._vloss_weight,
            leaf_cache_entries=self._gumbel_leaf_cache_entries,
            # An evaluator the cache cannot identify (multi-GPU dispatcher, failover pool, AOT) searches without
            # it, with one warning, instead of failing every move.
            leaf_cache_unidentified="off",
            abandon_fn=_abandon if abandon_event is not None else None,
        )
        _, actions, values, _, tree, root_ids = gumbel_result[:6]
        self._tree = tree
  # `run_gumbel_root_many_c` leaves the root id at its -1 sentinel whenever it
  # declines the root — which `CBoard.is_game_over()` reports for CLAIMABLE
  # draws (halfmove>=100, threefold, insufficient material) that still have
  # legal moves and must still be played. Storing -1 verbatim made every later
  # `get_children_visits(self._root_id)` raise `ValueError: node_id out of
  # range`, and the engine answered that raise with the first legal move.
  # Normalise to None ("no root"), which every consumer here already handles;
  # `run` stops on it and `_build_final_search_result` answers from the cached
  # root prior. The action is a placeholder 0 in that case, so drop it too.
        rid = int(root_ids[0])
        if rid < 0:
            self._root_id = None
            self._last_gumbel_action_idx = None
        else:
            self._root_id = rid
            self._last_gumbel_action_idx = int(actions[0])
        return float(values[0])

    def _run_pucv_pool_chunk(
        self, chunk: int, stop_event: threading.Event, tb_probe=None,
    ) -> tuple[float, int]:
        assert self._tree is not None
        assert self._root_id is not None
        assert self._pucv_pool is not None
        assert self._pucv_pool_cboard is not None
        # Re-admit a device whose stalled call has since answered: a false
        # drop then costs one slow call, not the rest of the move. Lock-free
        # no-op on the healthy path (nothing restorable).
        restore = getattr(self._pucv_pool, "restore_recovered_devices", None)
        if callable(restore):
            restore()
        try:
            completed = self._pucv_pool.run(
                tree=self._tree,
                root_id=self._root_id,
                root_cboard=self._pucv_pool_cboard,
                target_sims=chunk,
                stop_event=stop_event, **({"tb_probe": tb_probe} if tb_probe is not None else {}),
            )
            self._pool_search_counts.add(self._pucv_pool.last_stats())
        finally:
            # A device dropped mid-chunk is announced here, on the search thread.
            self._flush_device_notes()
        return self._tree.node_q(self._root_id), int(completed)

    def _run_rpg_chunk(
        self, chunk: int, stop_event: threading.Event, tb_probe=None,
    ) -> tuple[float, int]:
        """One root-parallel Gumbel chunk. The pool runs a full sequential-
        halving schedule over ``chunk`` sims (identical budget shape to the
        classic single-GPU chunk — the per-chunk budget is deliberately NOT
        scaled by group count, so root decisions at equal total sims match
        serial Gumbel) and returns ``(root_value, completed_sims)``; the
        survivor feeds ``_last_gumbel_action_idx`` exactly like the classic
        Gumbel chunk so final selection semantics are unchanged."""
        assert self._rpg_pool is not None
        value, action = self._rpg_pool.run(
            target_sims=chunk, stop_event=stop_event, **({"tb_probe": tb_probe} if tb_probe is not None else {}),
        )
        if action >= 0:
            self._last_gumbel_action_idx = int(action)
        # Completed sims come from the pool's per-phase stats (a stop_event
        # can cut the schedule short), keeping nodes/nps accounting honest.
        stats = self._rpg_pool.last_stats()
        if stats.root_finished and action < 0:
            # The oracle declined expansion. Keep its returned value, but
            # select a legal cached policy move and report the existing
            # prior-only diagnostic, as on the classic declined-root path.
            self._root_id = None
            self._last_gumbel_action_idx = None
        completed = sum(p.sims_completed for p in stats.phases)
        return float(value), int(completed)

    def _ensure_rpg_root_prepared(
        self,
        root: Position,
        *,
        allow_terminal_shortcuts: bool = True,
    ) -> None:
        """Root prep for the root-parallel Gumbel pool: create the shared
        tree, then let the pool install + expand the root (classic-Gumbel
        priors from the cached root eval) and sample-ready state. Mirrors
        ``_ensure_pucv_root_expanded``'s contract; ``prepare_root`` is
        idempotent per (tree, position)."""
        assert self._rpg_pool is not None
        assert self._root_pol_logits is not None
        assert self._root_wdl_logits is not None
        if self._tree is None:
            self._tree = MCTSTree()
            self._tree.reserve(50_000, 500_000)
            self._root_id = None
        self._root_id = self._rpg_pool.prepare_root(
            tree=self._tree,
            root=root,
            pol_logits=self._root_pol_logits[0],
            wdl_logits=self._root_wdl_logits[0],
            allow_terminal_shortcuts=allow_terminal_shortcuts,
            root_cb=self._root_cboard(root),
        )

    def _run_pucv_chunk(self, chunk: int, tb_probe=None) -> float:
        assert self._tree is not None
        assert self._root_id is not None
        assert self._pucv is not None
        assert self._pucv_cboard is not None
        self._pucv.run(
            tree=self._tree,
            root_id=self._root_id,
            root_cboard=self._pucv_cboard,
            target_sims=chunk, **({"tb_probe": tb_probe} if tb_probe is not None else {}),
        )
        return self._tree.node_q(self._root_id)

    def _ensure_pucv_root_expanded(self, root_cb: CBoard) -> None:
        """Prepare the shared root before either PUCT path starts descending.

        Bind the history at allocation so a later move can validate the
        descendant and undo stale draw proofs before any worker visits it.
        A mismatched context cannot inherit the old visits or proofs.
        """
        assert self._root_pol_logits is not None
        rule = repetition_rule_code(self._cfg.repetition_draw)
        if (self._tree is None or self._tree.get_repetition_rule() != rule
                or (self._root_id is not None and not self._tree.root_context_matches(self._root_id, root_cb, True))):
            self._tree = MCTSTree()
            self._tree.set_repetition_rule(rule)
            self._tree.reserve(50_000, 500_000)
            self._root_id = None
        if self._root_id is None:
            assert self._root_wdl_logits is not None
            root_q = float(_value_scalar_from_wdl_logits(self._root_wdl_logits[0]))
            self._root_id = int(self._tree.add_root(1, root_q, root_cb))
        if not self._tree.is_expanded(self._root_id):
            legal_idx = root_cb.legal_move_indices()
            if legal_idx.size > 0:
                self._tree.expand_from_logits(
                    self._root_id,
                    legal_idx.astype(np.int32),
                    self._root_pol_logits[0],
                )



# --- tree + move helpers -----------------------------------------------------


def _root_draw_rate(wdl_logits: np.ndarray) -> float:
    """Softmax the root's raw NN [w, d, l] logits and return the draw
    probability. Used by UCI_ShowWDL to derive per-line WDL from per-line
    Q — the draw rate is shared across all multipv lines since they're
    all continuations of the same root position."""
    z = np.asarray(wdl_logits, dtype=np.float64).ravel()
    z = z - z.max()
    e = np.exp(z)
    return float(e[1] / e.sum())


def _q_to_wdl_permille(q: float, draw_rate: float) -> tuple[int, int, int]:
    """Split Q ∈ [-1, 1] into (W, D, L) per-mille using a fixed draw rate.
    Q = W - L after expected draws are removed. Clamps draw so W and L
    stay non-negative. The three always sum to exactly 1000 (lc0's
    ``UCI_ShowWDL`` convention, which GUIs rely on): rounding each share on
    its own printed 999 / 1001, so each is floored and the leftover permille
    go to the largest remainders."""
    q = max(-1.0, min(1.0, float(q)))
    d = max(0.0, min(1.0 - abs(q), float(draw_rate)))
    w = (q + 1.0 - d) / 2.0
    l = max(0.0, 1.0 - w - d)
    shares = [w * 1000.0, d * 1000.0, l * 1000.0]
    floors = [int(x) for x in shares]
    for i in sorted(range(3), key=lambda k: shares[k] - floors[k], reverse=True)[:1000 - sum(floors)]:
        floors[i] += 1
    return floors[0], floors[1], floors[2]


def _proof_preserving_mask(
    tree: MCTSTree, node_id: int, actions: np.ndarray,
) -> np.ndarray | None:
    """Prefer known witnesses within the supplied support of a WIN/DRAW node."""
    status = tree.get_solved_status(node_id)
    if status not in (1, 2):
        return None
    proof = -1 if status == 1 else 2
    keep = np.fromiter(
        (tree.get_solved_status(tree.find_child(node_id, int(action))) == proof
         for action in actions),
        dtype=np.bool_, count=actions.size,
    )
    return keep if bool(keep.any()) else None


# UCI `score mate N`. The tree stores proven OUTCOMES (the solved lattice:
# WIN / LOSS / DRAW per node, from checkmate / stalemate leaves and tablebase
# hits) but no distances, so a distance is only known where the proof can be
# walked down to checkmate leaves. A WIN node takes its shortest proven
# winning child; a LOSS node needs EVERY legal move expanded and proven, and
# takes the longest. Tablebase-solved leaves carry no distance (Syzygy has
# WDL/DTZ, not DTM), so a proof that rests on one gives no `score mate`. The
# result is the length of a forced mate the search has proven against every
# defence -- an upper bound on the true distance, exactly as an alpha-beta
# engine's mate score is. One exact shortcut: a WIN node whose side to move has
# a mate in one ON THE BOARD is distance 1 even if the search never expanded
# that edge (measured: without it a mated-in-1 root read "mate -3", the proof
# having found a longer mate first).
#
# Bounded: ONE `_MateWalk` budget of `_MATE_WALK_NODE_LIMIT` node visits is
# shared by everything one report needs (every multipv line of an info
# emission; every root action of a `go mate` check), so the cost on the search
# thread is bounded per report, not per line (per-line budgets measured 10 s on a
# fully expanded synthetic tree). Once the budget runs out the walk is
# EXHAUSTED: every line it has not already finished reports no distance (cp),
# never a distance from a partial walk. Past `_MATE_WALK_MAX_PLIES` a branch
# simply has no distance.
_MATE_WALK_NODE_LIMIT = 4_000
_MATE_WALK_MAX_PLIES = 128


def _shortest_proven_mate(
    tree: MCTSTree, root_id: int, root: Position, support: set[int] | None,
) -> tuple[int | None, int | None, int]:
    """``(moves, root action, walk visits)`` of the shortest proven mate for
    the mover at ``root_id`` among the actions in ``support`` (all when None);
    ``(None, None, visits)`` when there is none. One shared `_MateWalk` budget."""
    actions, _ = tree.get_children_visits(root_id)
    walk = _MateWalk()
    best: int | None = None
    witness: int | None = None
    for action in actions.tolist():
        if support is not None and int(action) not in support:
            continue
        mate = _proven_line_mate(tree, root_id, root, int(action), walk)
        if mate is not None and mate > 0 and (best is None or mate < best):
            best = mate
            witness = int(action)
    return best, witness, walk.visits


@dataclass(frozen=True)
class _ProvenMate:
    """A proven mate for the root's mover: its move, distance (moves) and the
    line that delivers it, as UCI strings, so it outlives its tree."""

    uci: str
    mate: int
    pv: tuple[str, ...]


def _proven_mate_record(
    tree: MCTSTree, root_id: int, root: Position, action: int | None, mate: int | None,
) -> _ProvenMate | None:
    """``action``'s proven mate at ``root_id`` as a `_ProvenMate`, or None.
    Kept only when its line replays on ``root`` as legal moves ending in
    checkmate after exactly ``2 * mate - 1`` plies."""
    if action is None or mate is None or mate <= 0:
        return None
    walk = _MateWalk()
    if _proven_line_mate(tree, root_id, root, action, walk) != mate:
        return None
    pv = _uci_pv(root, _mate_line_pv(tree, root_id, root, action, mate, walk) or [])
    return _ProvenMate(pv[0], mate, pv) if _delivers_mate(root, pv, mate) else None


def _delivers_mate(root: Position, pv: tuple[str, ...], mate: int) -> bool:
    """Whether ``pv`` is legal on ``root`` and checkmates in ``2 * mate - 1`` plies."""
    if len(pv) != 2 * mate - 1:
        return False
    b = root.copy(history=False)
    for uci in pv:
        try:
            b.push(uci)
        except (MalformedMoveError, IllegalMoveError, PositionError):
            return False
    return b.is_checkmate()


def _shorter_proof(a: _ProvenMate | None, b: _ProvenMate | None) -> _ProvenMate | None:
    """The shorter of two proven mates (``a`` on a tie)."""
    if a is None:
        return b
    if b is None or a.mate <= b.mate:
        return a
    return b


def _mate_hunt_note(hunt: _MateHunt, mate_moves: int, *, started: bool) -> str:
    """The `info string` for a `go mate N` hunt starting or giving up."""
    held = (f"a proven mate in {hunt.best_mate}" if hunt.best_mate is not None
            else "a proven win with no mate distance")
    if started and hunt.groups:
        moves = sum(len(g) for g in hunt.groups)
        return (f"go mate {mate_moves}: holding {held}, none in <= {mate_moves} yet; "
                f"searching the {moves} unproven root moves in {len(hunt.groups)} groups")
    return (f"go mate {mate_moves}: no mate in <= {mate_moves} found -- every root move is "
            f"proven or the hunt stalled; answering {held}")


def _mate_hunt_home_intact(tree: MCTSTree, hunt: _MateHunt) -> bool:
    """Whether ``hunt.home_root`` still names the solved root the hunt started
    from. Only group roots are searched during a hunt (each a node of its own,
    `add_root`), so nothing grows or rewires that node and its child actions
    and visit total are a fingerprint. After an in-place reset the id is past
    ``node_count`` (unexpanded) or names a rebuilt node -- with a fresh tree the
    first group's narrowed root, whose support is a strict subset (a group
    never holds the proven win); a deeper rebuilt node can be the same
    position by transposition, with the same actions, and is told apart by its
    visits."""
    home = hunt.home_root
    if not tree.is_expanded(home):
        return False
    actions, visits = tree.get_children_visits(home)
    return (frozenset(int(a) for a in actions.tolist()) == hunt.home_actions
            and int(visits.sum()) == hunt.home_visits)


def _mates_in_one(root: Position, action: int) -> bool:
    """Whether root ``action`` checkmates on ``root``."""
    after = _after(root, int(action))
    return after is not None and after.is_checkmate()


@dataclass
class _MateHunt:
    """`SearchWorker._start_mate_hunt` state for one `go mate N` search. Group
    roots and progress live here; the worker's ``_root_id`` is ``best_root``
    except while a hunt chunk runs."""

    # The tree object itself, not `id()`: a replacement tree can be allocated
    # at the dropped one's address.
    tree: MCTSTree | None
    home_root: int
    home_support: set[int] | None
    pad: list[int]
    # The solved root's child actions and their visit total at the start: an
    # in-place `tree.reset()` keeps the object but renumbers every node, so
    # `home_root` then names another node (`_mate_hunt_home_intact`). Required:
    # an empty default fingerprint would match no real root, and a forgotten
    # argument would read as a lost hunt rather than fail.
    home_actions: frozenset[int]
    home_visits: int
    best_mate: int | None = None
    best_root: int = -1
    best_support: set[int] | None = None
    owns_lead: bool = True
    lost: bool = False
    # ``best_mate``'s line, recorded with it; ``carried`` is what a lost hunt
    # hands on, ``carried_lead`` what an earlier lost hunt of the go handed in.
    best_proof: _ProvenMate | None = None
    carried: _ProvenMate | None = None
    carried_lead: _ProvenMate | None = None
    groups: list[frozenset[int]] = dataclasses.field(default_factory=list)
    roots: dict[frozenset[int], int] = dataclasses.field(default_factory=dict)
    stray: list[int] = dataclasses.field(default_factory=list)
    current: frozenset[int] | None = None
    turn: int = 0
    idle: int = 0

    def add_group(self, actions: list[int]) -> None:
        """Queue ``actions`` as a group; a single move waits for another
        leftover, or for the pad move once nothing else is queued."""
        moves = self.stray + list(actions)
        self.stray = []
        if len(moves) >= 2:
            self.groups.append(frozenset(moves))
        elif moves and not self.groups and self.pad:
            self.groups.append(frozenset(moves + self.pad))
            self.pad = []
        else:
            self.stray = moves


class _MateWalk:
    """Memo + node-visit budget shared by every line of one report."""

    __slots__ = ("budget", "exhausted", "memo", "visits")

    def __init__(self, budget: int = _MATE_WALK_NODE_LIMIT) -> None:
        self.memo: dict[int, int | None] = {}
        self.budget = int(budget)
        self.visits = 0
        self.exhausted = False


def _proven_mate_plies(
    tree: MCTSTree, node_id: int, position: Position,
    walk: _MateWalk, depth: int = 0,
) -> int | None:
    """Plies to checkmate from ``node_id`` inside its proven subtree, or None.

    ``position`` is the node's position (pushed and popped in place). Only
    SOLVED_WIN (1) / SOLVED_LOSS (-1) nodes have a distance; a leaf counts only
    if it really is checkmate. Returns None once ``walk`` is exhausted."""
    if walk.exhausted:
        return None
    if node_id in walk.memo:
        return walk.memo[node_id]
    status = tree.get_solved_status(node_id)
    if status not in (1, -1):
        return None
    if depth > _MATE_WALK_MAX_PLIES:
        return None
    if walk.visits >= walk.budget:
        walk.exhausted = True
        return None
    walk.visits += 1
    walk.memo[node_id] = None  # in progress: a transposition cycle proves nothing
    actions, _ = tree.get_children_visits(node_id)
    result: int | None
    if status == 1 and _has_mate_in_one(position):
        result = 1  # exact, expanded or not (a tablebase-solved leaf included)
    elif actions.size == 0:
        result = 0 if status == -1 and position.is_checkmate() else None
    elif status == 1:
        result = None
        for action in actions.tolist():
            child = tree.find_child(node_id, int(action))
            if child < 0 or tree.get_solved_status(child) != -1:
                continue
            position.push(int(action))
            try:
                d = _proven_mate_plies(tree, child, position, walk, depth + 1)
            finally:
                position.pop()
            if d is not None and (result is None or d + 1 < result):
                result = d + 1
    elif actions.size != len(position.legal_actions()):
        result = None  # a LOSS proof must cover every legal move
    else:
        result = 0
        for action in actions.tolist():
            child = tree.find_child(node_id, int(action))
            if child < 0 or tree.get_solved_status(child) != 1:
                result = None
                break
            position.push(int(action))
            try:
                d = _proven_mate_plies(tree, child, position, walk, depth + 1)
            finally:
                position.pop()
            if d is None:
                result = None
                break
            result = max(result, d + 1)
    if walk.exhausted:
        # A partial walk proves nothing about this node; drop the marker so no
        # later lookup reads it as a finished answer.
        walk.memo.pop(node_id, None)
        return None
    walk.memo[node_id] = result
    return result


def _has_mate_in_one(position: Position) -> bool:
    """Whether the side to move has a move that mates at once (one C pass,
    `CBoard.root_terminal_actions`; no game-over check, as before)."""
    legal = position.legal_actions()
    if not legal:
        return False
    mate, _ = immediate_terminal_cboard_policy_or_draws(position.cboard(), legal, detect_draws=False)
    return mate is not None


def _mate_in_one_action(position: Position, allowed: set[int] | None = None) -> int | None:
    """A legal action (inside ``allowed`` when given) that mates at once, or
    None -- None too for a game already over without a claim (the 75-move
    rule, a fivefold repetition, insufficient material), as
    `root_tactics.immediate_mate_move` read python-chess ``is_game_over``. One
    C pass (`CBoard.root_terminal_actions`, the search's own root shortcut):
    of several mates, the one with the lowest action id."""
    if (position.is_seventyfive_moves() or position.is_insufficient_material()
            or position.is_fivefold_repetition()):
        return None
    legal = [a for a in position.legal_actions() if allowed is None or a in allowed]
    if not legal:
        return None
    mate, _ = immediate_terminal_cboard_policy_or_draws(position.cboard(), legal, detect_draws=False)
    return None if mate is None else int(mate[1])


def _proven_line_mate(
    tree: MCTSTree, root_id: int, root: Position, action: int,
    walk: _MateWalk | None = None,
) -> int | None:
    """UCI ``score mate`` value for the line that starts with root ``action``:
    +N when the side to move mates in N moves along a proven line, -N when it
    is mated in N, None when the search has proven no distance for it -- or
    when ``walk`` (shared by the caller's other lines) ran out of budget."""
    walk = _MateWalk() if walk is None else walk
    if walk.exhausted:
        return None
    child = tree.find_child(root_id, int(action))
    if child < 0:
        return None
    status = tree.get_solved_status(child)
    if status not in (1, -1):
        return None
    after = root.copy(history=False)
    after.push(int(action))
    d = _proven_mate_plies(tree, child, after, walk)  # None whenever the walk ran out
    if d is None:
        return None
    plies = d + 1
    # The child is LOSS: we deliver mate on an odd ply. WIN: we are mated on an even one.
    return (plies + 1) // 2 if status == -1 else -(plies // 2)


def _proven_line_mates(
    tree: MCTSTree | None, root_id: int | None, root: Position,
    first_actions: list[int | None], root_key: object | None = None,
    walk: _MateWalk | None = None,
) -> list[int | None]:
    """`_proven_line_mate` for each line of one info emission (None for a line
    with no first move), all under ONE shared `_MateWalk` budget (``walk``, or
    a fresh one; pass it to read the lines back with `_mate_line_pv`)."""
    if tree is None or root_id is None:
        return [None] * len(first_actions)
    walk = _MateWalk() if walk is None else walk
    if root_key is None:
        root_key = _board_root_key(root)
    out: list[int | None] = []
    for action in first_actions:
        if action is None:
            out.append(None)
            continue
        mate = _proven_line_mate(tree, root_id, root, int(action), walk)
        if mate is None:
            # Exact distance-1 facts the tree may not have proven (a forced
            # move the classic path never visits; a pool tree whose PV missed
            # the opponent's mate).
            mate = _board_line_mate(root, int(action), root_key)
        out.append(mate)
    return out


def _mate_line_pv(
    tree: MCTSTree, root_id: int, root: Position, action: int,
    mate: int | None, walk: _MateWalk,
) -> list[int] | None:
    """The PV that delivers the ``score mate`` ``mate`` of root ``action``, or
    None (no mate, or a line this cannot rebuild: keep the visit PV).

    A visit PV need not be the mate line: below a WIN node it follows the most
    visited proven child, which may mate later than the shortest proof (or
    only by a tablebase WDL), so ``score mate 2`` could print a five-move pv.
    This follows the proof instead: ``walk`` is the walk that produced
    ``mate`` (`_proven_line_mate` / `_proven_line_mates`), and its memo holds
    the distance of every node on the line, so each step takes the child the
    node's distance was read from (the mover's shortest mate, the defender's
    longest) down to checkmate. A WIN node at distance 1 (the board shortcut,
    expanded or not) ends with its mating move. Exact board facts with no
    tree proof (`_board_move_mate`): +1 is ``action`` itself, -1 is ``action``
    and the opponent's mate in one."""
    if mate is None:
        return None
    child = tree.find_child(root_id, int(action))
    d = walk.memo.get(child) if child >= 0 else None
    after = root.copy(history=False)
    after.push(int(action))
    pv = [int(action)]
    if d is None:
        if mate == 1:
            return pv
        reply = _mate_in_one_action(after) if mate == -1 else None
        return [*pv, reply] if reply is not None else None
    node = child
    while d > 0:
        if d == 1 and int(tree.get_solved_status(node)) == 1:
            reply = _mate_in_one_action(after)
            return [*pv, reply] if reply is not None else None
        actions, _ = tree.get_children_visits(node)
        step: tuple[int, int] | None = None
        for a in actions.tolist():
            c = int(tree.find_child(node, int(a)))
            if c >= 0 and walk.memo.get(c) == d - 1:
                step = (int(a), c)
                break
        if step is None:
            return None
        after.push(step[0])
        pv.append(step[0])
        node, d = step[1], d - 1
    return pv


def _root_action_visits(tree: MCTSTree | None, root_id: int | None, action: int) -> int:
    """Visits of root ``action`` (0 when it has no edge or there is no tree)."""
    if tree is None or root_id is None:
        return 0
    actions, visits = tree.get_children_visits(root_id)
    hit = actions == int(action)
    return int(visits[hit].max()) if bool(hit.any()) else 0


# The board facts of a root move (exact distance-1 mate, drawn on the board)
# depend only on the root position and its reversible history, so they are
# computed once per (root, move) instead of once per info emission: at MultiPV
# 256 every emission asks for every legal move. Bounded; cleared when full.
_BOARD_FACTS_CACHE: dict[tuple[object, int], tuple[int | None, bool]] = {}
_BOARD_FACTS_CACHE_MAX = 8192


def _board_root_key(root: Position) -> tuple[str, tuple[str, ...]]:
    """Identifies ``root`` for the board-facts cache: the FEN plus the moves
    since the last irreversible one (what the repetition guard reads)."""
    moves = root.move_history()
    hm = root.halfmove_clock
    tail = tuple(moves[len(moves) - hm:]) if hm and moves else ()
    return root.fen(), tail


def _board_line_facts(
    root: Position, action: int, root_key: object | None = None,
) -> tuple[int | None, bool]:
    """``(_board_move_mate, _board_move_is_draw)`` for root policy index
    ``action``, cached per root position."""
    key = (_board_root_key(root) if root_key is None else root_key, int(action))
    facts = _BOARD_FACTS_CACHE.get(key)
    if facts is None:
        facts = (_board_move_mate(root, int(action)), _board_move_is_draw(root, int(action)))
        if len(_BOARD_FACTS_CACHE) >= _BOARD_FACTS_CACHE_MAX:
            _BOARD_FACTS_CACHE.clear()
        _BOARD_FACTS_CACHE[key] = facts
    return facts


def _board_line_mate(root: Position, action: int, root_key: object | None = None) -> int | None:
    """`_board_move_mate` for root policy index ``action``."""
    return _board_line_facts(root, action, root_key)[0]


def _board_move_mate(root: Position, move: int | str) -> int | None:
    """Exact ``score mate`` for ``move`` (an action id or UCI) from the board
    alone: 1 when it mates, -1 when the opponent then has a mate in one (the
    worst value a move can have, and one the opponent can always take), else
    None. None too when the move makes a draw claimable (50-move counter,
    threefold): the mover may claim it instead of facing the mate."""
    after = root.copy()  # the repetition check needs the history
    after.push(move)
    if after.is_checkmate():
        return 1
    if after.halfmove_clock >= 100 or not _has_mate_in_one(after):
        return None
    return None if after.is_repetition(3) else -1


def _board_line_is_draw(root: Position, action: int, root_key: object | None = None) -> bool:
    """`_board_move_is_draw` for root policy index ``action``."""
    return _board_line_facts(root, action, root_key)[1]


def _board_move_is_draw(root: Position, move: int | str) -> bool:
    """True when ``move`` ends the game drawn on the board: stalemate,
    insufficient material, or the 75-move rule (exact score 0). A draw that is
    merely claimable (threefold, 50-move) is not one: the game goes on."""
    after = root.copy(history=False)
    after.push(move)
    return (after.is_stalemate() or after.is_insufficient_material()
            or after.is_seventyfive_moves())


def _child_visit_order(
    tree: MCTSTree, node_id: int, actions: np.ndarray, visits: np.ndarray,
) -> np.ndarray:
    """Rank proof-preserving children first, retaining visit order within each group.

    Ties keep child order -- the first-maximum rule of `_best_child_action` and
    `_emitted_action` -- so rank 1 is the move bestmove plays. The default
    (unstable) argsort broke visit ties arbitrarily: rank 1 named another tied
    child, and `go depth` measured that child's line."""
    order = np.argsort(-visits, kind="stable")
    proof_mask = _proof_preserving_mask(tree, node_id, actions)
    if proof_mask is not None:
        order = np.concatenate((order[proof_mask[order]], order[~proof_mask[order]]))
    return order


def _best_child_action(
    tree: MCTSTree, node_id: int, actions: np.ndarray, visits: np.ndarray,
) -> int:
    """Choose a witness by visits, keeping the original first-maximum tie rule."""
    proof_mask = _proof_preserving_mask(tree, node_id, actions)
    if proof_mask is not None:
        actions, visits = actions[proof_mask], visits[proof_mask]
    return int(actions[int(np.argmax(visits))])


def _multipv_lines(
    tree: MCTSTree,
    root_id: int,
    n: int,
    root_q_default: float,
    allowed_root_indices: set[int] | None = None,
    lead_action: int | None = None,
) -> list[tuple[int, float, list[int]]]:
    """Return up to ``n`` (rank, q, pv_indices) triples, ranking known WIN/DRAW
    witnesses before visits. Rank is 1-based (UCI convention: ``multipv 1`` = best).
    Each pv_indices preserves known WIN/DRAW proofs before following most visits.

    ``lead_action`` (a root child) is moved to rank 1, the rest keep their order:
    the final emission puts the move ``bestmove`` plays first, since the Gumbel
    survivor need not be the visit leader. Absent from the children: no change.

    At n=1, without ``lead_action``, rank 1 is the visit / proof order's
    leader; the move a result PLAYS is `SearchWorker._played_root_action`.
    """
    actions, visits, qs = tree.get_children_q(root_id, root_q_default)
    if actions.size == 0:
        return []
    if allowed_root_indices is not None:
        keep = np.isin(actions, np.fromiter(allowed_root_indices, dtype=np.int32))
        actions = actions[keep]
        visits = visits[keep]
        qs = qs[keep]
        if actions.size == 0:
            return []
    order = _child_visit_order(tree, root_id, actions, visits)
    if lead_action is not None:
        at = np.flatnonzero(actions[order] == int(lead_action))
        if at.size:
            order = np.concatenate((order[at[:1]], np.delete(order, int(at[0]))))
    order = order[:max(1, int(n))]
    out: list[tuple[int, float, list[int]]] = []
    for rank, i in enumerate(order.tolist(), start=1):
        move = int(actions[i])
        q = float(qs[i])
        pv = [move]
        cid = tree.find_child(root_id, move)
        while cid != -1:
            a, vs = tree.get_children_visits(cid)
            if a.size == 0:
                break
            nxt = _best_child_action(tree, cid, a, vs)
            pv.append(nxt)
            cid = tree.find_child(cid, nxt)
        out.append((rank, q, pv))
    return out


def _pv_info_key(
    tree: MCTSTree, root_id: int, total_nodes: int,
    lines: list[tuple[int, float, list[int]]],
) -> tuple[int, int, int, tuple[tuple[int, ...], ...]]:
    """What one `_emit_pv_info` call showed: same tree, root and node count
    means the same Q/mate per line, so equal keys mean equal lines (bar time)."""
    return (id(tree), int(root_id), int(total_nodes), tuple(tuple(pv) for _, _, pv in lines))




def _root_move_count(root: Position, allowed_root_indices: set[int] | None) -> int:
    """Moves the root may play: the ``searchmoves`` set when given, else legal moves."""
    if allowed_root_indices is not None:
        return len(allowed_root_indices)
    return len(root.legal_actions())


def _allowed_root_indices(root: Position, root_moves: tuple[str, ...]) -> set[int] | None:
    """Convert UCI ``searchmoves`` to legal root policy indices: a string that
    names no legal move as `Position` spells it is dropped (the engine spells
    a king-takes-rook castle ``e1h1`` as the castle before any route sees the
    go, #1862)."""
    if not root_moves:
        return None
    legal = dict(zip(root.legal_moves(), root.legal_actions(), strict=True))
    return {legal[str(uci)] for uci in root_moves if str(uci) in legal}


# Makes `_try_tb_shortcut`'s compare-and-clear of a failed `_tb_root` atomic
# with `set_tb_root` (an abandoned fallback probe can fail on another thread).
_TB_ROOT_LOCK = threading.Lock()


class _TbInflight:
    """A bounded root probe the search gave up waiting for (#1789): its helper
    still runs, and what it returns stays usable for the SAME root until the
    answer has been emitted -- adopted between chunks of this go's search
    (review E's P2-1 on #1795: a timeout at halfmove 80-98 lost won roots to
    the 50-move rule, which the leaves do not recover), or reused by the next
    phase of the same go after `ponderhit` (P2-2). Never after the bestmove:
    the record is replaced by the next root's probe and consumed at most once."""

    def __init__(self, key: tuple[Any, ...]) -> None:
        self.key = key
        self.lock = threading.Lock()
        self.returned = threading.Event()
        self.gave_up = False
        self.result: SearchResult | None = None
        self.stats: RootProbeStats | None = None
        self.taken = False

    def take(self) -> SearchResult | None:
        """The helper's answer once it has returned with one, at most once."""
        with self.lock:
            if self.taken or not self.returned.is_set() or self.result is None:
                return None
            self.taken = True
            return self.result

    def wait(self, limit_s: float | None, stop: threading.Event) -> bool:
        """Wait for the helper to return, at most ``limit_s`` (None: no limit)
        or until ``stop``; True once it has returned."""
        end = None if limit_s is None else time.monotonic() + max(0.0, limit_s)
        while not self.returned.is_set():
            if stop.is_set() or (end is not None and time.monotonic() >= end):
                return False
            step = 0.002 if end is None else min(0.002, max(0.0, end - time.monotonic()))
            self.returned.wait(step)
        return True


def _tb_root_key(root: Position, allowed_root_indices: set[int] | None,
                 include_ponder: bool, tb_epoch: int) -> tuple[Any, ...]:
    """What makes two shortcut calls the same question: the position with its
    history (the threefold and 50-move rules read it), `searchmoves`, ponder,
    and the table epoch (`SearchWorker.drop_tb_answers`: every table or rule
    change and every new game). An epoch rather than the option values: it
    covers whatever reaches the table consumers, including an option added
    later, where a list of values would silently miss one."""
    return (root.fen(), tuple(root.move_history()),
            None if allowed_root_indices is None else frozenset(allowed_root_indices),
            include_ponder, tb_epoch)


def _report_shortcut_line(notice: Callable[[str], object], line: str) -> None:
    """Print the shortcut's `debug on` line, or -- when ``notice`` (the
    engine's `_println`) refuses it because this search thread has been
    silenced (the watchdog answered for it, or the next go parked it: the
    cold overruns #1789 is about) -- write it to stderr marked
    ``late=1 mono_ms=<time.monotonic()>``, so the measurement survives
    without anything reaching stdout after the go's bestmove (review E on
    #1792). ``mono_ms`` is the system monotonic clock a driver can join on."""
    if notice(line) is not False:
        return
    _report_late_shortcut_line(line)


def _report_late_shortcut_line(line: str) -> None:
    """Write a `tb_shortcut` line that may no longer reach stdout to stderr,
    marked ``late=1 mono_ms=<time.monotonic()>``, through the bounded writer:
    the caller is a silenced search thread or a shortcut helper that still
    holds the engine's probe reservation, and neither may raise or block.
    Only called for a line `debug on` asked for when the go started."""
    _stderr_line_bounded(f"{line} late=1 mono_ms={time.monotonic() * 1000.0:.3f}")


# `_stderr_line_bounded`: how long the writing thread (a silenced search thread
# that still owns the worker, or a probe helper holding the reservation) may
# wait on the write, and the longest line.
_LATE_WRITE_LIMIT_S = 0.05
_LATE_LINE_MAX_CHARS = 1000


def _stderr_line_bounded(line: str) -> None:
    """One diagnostic line on stderr that can neither raise nor block its
    caller (review E on #1792; the `__main__._stderr_note` pattern, #1757),
    through the process's one bounded stderr writer
    (`chess_anti_engine.bounded_stderr.stderr_line`, shared with the search's
    own diagnostics, #1821): no stderr -> skip; a regular file or /dev/null
    -> written inline; a pipe, pty or socket -> `poll` as a fast skip when it
    is full, then the write on a daemon thread waited at most
    `_LATE_WRITE_LIMIT_S`; a stream with no descriptor -> the daemon thread
    too. One write in flight at a time; once a wait on it times out, later
    lines drop at once until it returns. Longer than
    `_LATE_LINE_MAX_CHARS`, the head is kept. The line may be lost; the
    worker never is."""
    try:
        if len(line) > _LATE_LINE_MAX_CHARS:
            line = line[:_LATE_LINE_MAX_CHARS]
        stderr_line(line, limit_s=_LATE_WRITE_LIMIT_S, name="uci-late-stderr")
    except Exception:  # the line is lost, nothing else
        pass


def _tb_shortcut_debug_line(
    stats: RootProbeStats, men: int, elapsed_s: float, *, outcome: str, ponder: bool,
    limit_ms: float | None = None,
) -> str:
    """The `debug on` line for one search's root shortcut (#1789): outcome
    (answered / none / refused / disabled / error, and for the bounded probe
    timeout / stopped / skipped_pending / no_time / no_thread), ``men``, wall
    ms, the probe's limit, then the C entry's times and table look-ups
    (`RootProbeStats`; zeros when the probe did not return in time)."""
    limit = "none" if limit_ms is None else f"{limit_ms:.1f}"
    return (
        f"info string debug: tb_shortcut outcome={outcome} "
        f"men={men} ms={elapsed_s * 1000.0:.3f} limit_ms={limit} "
        f"root_probes={stats.root_probes} lock_wait_ms={stats.lock_wait_ns / 1e6:.3f} "
        f"c_probe_ms={stats.probe_ns / 1e6:.3f} wdl_lookups={stats.wdl_lookups} "
        f"dtz_lookups={stats.dtz_lookups} major_faults={stats.major_faults} "
        f"root_dtz_calls={stats.root_dtz_calls} "
        f"ponder={int(ponder)}"
    )


def _try_tb_root_bestmove(
    tables: Position, root: Position, tb_root: RootTablebase, *, include_ponder: bool,
    allowed: frozenset[str] | None = None,
) -> SearchResult | None:
    """Return a SearchResult built from the TB's DTZ-optimal move at root,
    or None if the position isn't TB-eligible (or the probe fails).

    ``tables`` is ``root`` as `tables_root` builds it (the history the
    tables read); ``root`` keeps the game's, for the mate check. Both are
    the caller's own (a helper's copies). The tables come from the C prober
    (``tb_root``); the move choice is ``tablebase.try_tb_root_move``'s.
    ``tb_root`` carries UCI ``Syzygy50MoveRule``; the engine builds it and the
    leaf probe from the same option, so the root shortcut and the leaves of
    one search follow one rule.
    """
    answer = tb_root.root_move(tables, allowed=allowed)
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
        after = tables.copy(history=False)
        after.push(best)
        ponder = tb_root.root_move(after)
        ponder_uci = ponder[0] if ponder is not None else None

    return SearchResult(
        bestmove_uci=best,
        ponder_uci=ponder_uci,
        nodes=1,
        pv=(best,),
        score_cp=score_cp,
        tbhits=1,
        # Syzygy has no mate distances; the board gives the exact distance-1
        # cases (being mated next move most of all) at no table cost.
        score_mate=_board_move_mate(root, best),
    )


def _declined_root_reason(root: Position) -> str:
    """Why `CBoard.is_game_over()` refused to expand this root.

    Mirrors `cboard_is_game_over` (`_cboard_impl.h`), which returns true for
    **claimable** draws — positions that still have legal moves and must still
    be played. Only the reason string differs between these; the consequence
    (no tree, answer from the prior) is the same, and naming it is the point:
    "threefold repetition" tells an operator the engine is shuffling unsearched,
    which is a different problem from a 50-move counter running out.

    Threefold is reached through the HISTORY, so it fires for any position
    the game actually repeated into — not a rare class in real match play.
    """
    if root.is_repetition(3):
        return "threefold repetition"
    if root.halfmove_clock >= 100:
        return f"50-move counter at {root.halfmove_clock}"
    if root.is_insufficient_material():
        return "insufficient material"
    return "CBoard.is_game_over()"


def _mating_material_against_a_bare_king(root: Position) -> bool:
    """The side to move can still force mate and the opponent has only its king:
    a drawing move then throws the win away, whatever a net value says (the
    #1711 review's Qc7, stalemating a bare king with a queen)."""
    cb = root.cboard()
    theirs = cb.occ_black if root.turn else cb.occ_white
    return theirs == cb.kings & theirs and not root.has_insufficient_material(root.turn)


def unsearched_mate_in_one(
    root: Position, searchmoves: tuple[str, ...] = (),
) -> str | None:
    """A legal move inside ``searchmoves`` that mates at once, or None: the
    value-free part of `SearchWorker._unsearched_root_move` (one C pass,
    `CBoard.root_terminal_actions`), for an answer with no cached evaluation.
    Read on ``root``'s native board (#1831 slice 6). A searchmove that is not
    one of its legal moves as `Position` spells them names nothing, as
    `_allowed_root_indices` reads it; the engine spells a king-takes-rook
    castle (``e1h1``) as the castle before any route sees the go (#1862,
    `Engine._with_castles_spelled`)."""
    wanted = set(searchmoves)
    legal = sorted(
        action for action, uci in zip(root.legal_actions(), root.legal_moves(), strict=True)
        if not wanted or uci in wanted
    )
    if not legal:
        return None
    mate, _ = immediate_terminal_cboard_policy_or_draws(root.cboard(), legal, detect_draws=False)
    return None if mate is None else root.uci(int(mate[1]))


def _try_immediate_checkmate(
    root: Position,
    *,
    allowed_root_indices: set[int] | None = None,
) -> SearchResult | None:
    """Return an immediate mating move before root candidate pruning.

    Gumbel search only expands its top-k root candidates. If the policy puts
    a mate-in-1 outside that set, the tree may never discover it and can even
    prefer a high-prior terminal draw. A legal mate is tactically decisive and
    cheap to detect directly at the root (`_mate_in_one_action`: of several,
    the lowest action id -- the same mate the C search's root shortcut and
    `_unsearched_root_move` pick).
    """
    action = _mate_in_one_action(root, allowed_root_indices)
    if action is None:
        return None
    uci = root.uci(action)
    return SearchResult(
        bestmove_uci=uci,
        ponder_uci=None,
        nodes=1,
        pv=(uci,),
        score_cp=q_to_cp(1.0),
        tbhits=0,
        score_mate=1,
    )


def _pv_from_root_action(
    tree: MCTSTree,
    root_id: int,
    action_idx: int,
) -> list[int]:
    """Build a PV starting from a known root action.

    Classic UCI Gumbel returns a sequential-halving survivor from the C search
    call. That action is not guaranteed to be the most-visited root child, so
    final bestmove must preserve it instead of rebuilding from visit counts.
    After the root action, preserve known WIN/DRAW proofs before most visits.
    """
    cid = tree.find_child(root_id, int(action_idx))
    if cid == -1:
        return []
    pv = [int(action_idx)]
    while cid != -1:
        a, vs = tree.get_children_visits(cid)
        if a.size == 0:
            break
        nxt = _best_child_action(tree, cid, a, vs)
        pv.append(nxt)
        cid = tree.find_child(cid, nxt)
    return pv


def _reply_at_child(
    tree: MCTSTree,
    root_id: int,
    action_idx: int,
) -> int | None:
    """Proof-preserving child by visits at the node reached by ``action_idx``.

    This is the opponent's predicted reply after OUR specific move,
    not after the globally most-visited root move.
    """
    cid = tree.find_child(root_id, int(action_idx))
    if cid == -1:
        return None
    a, vs = tree.get_children_visits(cid)
    if a.size == 0:
        return None
    return _best_child_action(tree, cid, a, vs)


def _uci_pv(root: Position, pv_indices: list[int]) -> tuple[str, ...]:
    b = root.copy(history=False)
    out: list[str] = []
    for idx in pv_indices:
        uci = _legal_uci(b, int(idx))
        if uci is None:
            break
        out.append(uci)
        b.push(uci)
    return tuple(out)


def _stop_reserve_ms(deadline: Deadline) -> float:
    """Time kept after the last chunk for finishing the move:
    min(`_STOP_RESERVE_MS`, `_STOP_RESERVE_SHARE` of the move's budget)."""
    remaining = deadline.remaining_ms()
    if remaining is None:
        return 0.0
    budget = float(deadline.elapsed_ms() + max(0, remaining))
    return min(_STOP_RESERVE_MS, _STOP_RESERVE_SHARE * budget)


def _reroot_refusal(tree: Any, node: int) -> str | None:
    """Why ``node`` must not be adopted as a reused root, or None.

    "unexpanded": no children (a twofold or other terminal leaf, or a node never
    searched): nothing to reuse. "stale_status": a nonzero solved status that
    `_resolve_from_children` (the C `tree_resolve_from_children` rule) does not
    re-derive from the children.
    """
    children, _ = tree.get_children_visits(int(node))
    if not tree.is_expanded(int(node)) or len(children) == 0:
        return "unexpanded"
    status = int(tree.get_solved_status(int(node)))
    if status == 0:
        return None
    child_statuses = []
    for a in children.tolist():
        child = int(tree.find_child(int(node), int(a)))
        child_statuses.append(0 if child < 0 else int(tree.get_solved_status(child)))
    return None if _resolve_from_children(child_statuses) == status else "stale_status"


def _resolve_from_children(child_statuses: list[int]) -> int:
    """The C `tree_resolve_from_children` (`_mcts_tree.c`), on the children's
    own statuses (1 win, -1 loss, 2 draw, 0 unknown, each from the child's side
    to move): WIN if any child is lost; else, with every child solved, DRAW if
    any child is drawn and LOSS if none is; else unknown."""
    if any(cs == -1 for cs in child_statuses):
        return 1
    if not child_statuses or any(cs == 0 for cs in child_statuses):
        return 0
    return 2 if any(cs == 2 for cs in child_statuses) else -1


def _every_child_proven(tree: Any, node: int) -> bool:
    """``node`` has children and every one has a nonzero solved status."""
    children, _ = tree.get_children_visits(int(node))
    if len(children) == 0:
        return False
    for a in children.tolist():
        child = int(tree.find_child(int(node), int(a)))
        if child < 0 or int(tree.get_solved_status(child)) == 0:
            return False
    return True


def _book_answer(tree: Any, node: int, position: Position) -> int | None:
    """The reply book's move at ``node`` (``position`` is its position): the
    most-visited child, except on a node the tree has proven. Proven won: the
    most-visited child proven lost for the opponent (the visit leader can be a
    move searched before the proof, which is not the win). Proven lost: the
    most-visited child after which the opponent has no mate in one, if there is
    one (the visit leader of a lost node is arbitrary and can be mated at once;
    `tree_root_bestmove` applies the same rule at the root). None: no visited
    child."""
    ranked = _most_visited_children(tree, node, 256, None)  # every visited child
    if not ranked:
        return None
    status = int(tree.get_solved_status(int(node)))
    if status == 1:
        for action, child in ranked:
            if int(tree.get_solved_status(int(child))) == -1:
                return action
    elif status == -1:
        # Worst case ~14 ms per fully scanned node (every visited child
        # checked for a mate in one), at most 4 x 8 = 32 nodes a snapshot;
        # proven-lost nodes are rare and the snapshot runs at most every
        # `_REPLY_BOOK_INTERVAL_S` between chunks.
        for action, _child in ranked:
            after = _after(position, action)
            if after is not None and not _has_mate_in_one(after):
                return action
    return ranked[0][0]


def _most_visited_children(
    tree: Any, node: int, k: int, allowed: set[int] | None,
) -> list[tuple[int, int]]:
    """Up to ``k`` visited children of ``node`` as ``(action, child_node)``,
    most visits first (ties: higher completed Q, then lower action id -- the
    same order as `SearchWorker.tree_root_bestmove`), restricted to ``allowed``."""
    actions, visits, qs = tree.get_children_q(int(node), 0.0)
    ranked = sorted(
        (
            (-int(n), -float(q), int(a))
            for a, n, q in zip(actions.tolist(), visits.tolist(), qs.tolist(), strict=True)
            if int(n) > 0 and (allowed is None or int(a) in allowed)
        ),
    )[:k]
    out: list[tuple[int, int]] = []
    for _, _, action in ranked:
        child = int(tree.find_child(int(node), action))
        if child >= 0:
            out.append((action, child))
    return out


def _index_to_uci(root: Position, idx: int) -> str:
    if idx < 0:
  # Fallback: any legal move. Should not happen except on game-ended positions.
        legal = root.legal_moves()
        return legal[0] if legal else "0000"
    return root.uci(int(idx))


def _uci_to_index(root: Position, uci: str) -> int | None:
    """Root action index of legal move ``uci``; None for "0000" or anything illegal."""
    try:
        return root.parse_uci(uci)
    except (MalformedMoveError, IllegalMoveError, PositionError):
        return None


