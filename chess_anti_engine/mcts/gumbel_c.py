"""Gumbel MCTS with C-accelerated tree + CBoard operations.

Uses MCTSTree (array-based C tree) for select/expand/backprop and CBoard
for board state management.  The entire tree traversal loop runs in C,
eliminating Python interpreter overhead that was the dominant CPU bottleneck.

Architecture:
  - MCTSTree: array-based C tree holding N/W/prior/children per node
  - CBoard: C chess board for encoding, legal moves, terminal detection
  - Gumbel simulation: C start_gumbel_sims / continue_gumbel_sims state machine
    (tree traversal + sequential-halving scoring all in C).
  - Expand: C expand_from_logits (softmax + tree insert)
  - Backprop: C backprop_many (batched value propagation)
"""
from __future__ import annotations

import logging as _logging
import os
import threading
import time as _time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple, cast, overload

import numpy as np
import torch
from numpy.typing import NDArray

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.encoding import check_encode_buffer_planes, input_plane_count
from chess_anti_engine.encoding.packed_row import ROW_WORDS, check_packed_input, takes_packed_rows
from chess_anti_engine.async_safety import drain_failed_receipts
from chess_anti_engine.bounded_stderr import stderr_line
from chess_anti_engine.ext_check import refuse_fallback
from chess_anti_engine.inference_dispatcher import supports_inplace_api
from chess_anti_engine.mcts._mcts_tree import batch_compute_relations
from chess_anti_engine.encoding.lc0 import (
    LC0_HISTORY_ROOT_LEGACY_META,
    c_input_history_mode,
    normalize_lc0_history_encoding,
    uses_lc0_root_history,
)
from chess_anti_engine.inference import (  # skylos: ignore (AsyncBatchEvaluator used via stringified cast)
    AsyncBatchEvaluator,
    BatchEvaluator,
    LocalModelEvaluator,
    _COMPILED_BATCH_BUCKETS,
    forward_live_rows_kwargs,
)
import chess_anti_engine.mcts._mcts_tree as _mcts_tree_ext
from chess_anti_engine.mcts._mcts_tree import (
    MCTSTree,
    batch_encode_146,
    batch_encode_146_lc0_root,
    batch_encode_146_lc0_root_legacy_meta,
    batch_encode_packed,
)

if TYPE_CHECKING:
    import chess

try:
    from chess_anti_engine.mcts._mcts_tree import (
        batch_encode_146_bf16,
        batch_encode_146_lc0_root_bf16,
        batch_encode_146_lc0_root_legacy_meta_bf16,
    )
except ImportError:  # pragma: no cover - older local extension fallback
    batch_encode_146_bf16 = None
    batch_encode_146_lc0_root_bf16 = None
    batch_encode_146_lc0_root_legacy_meta_bf16 = None
from chess_anti_engine.mcts.gumbel import (
    REPETITION_DRAW_IN_TREE_TWOFOLD,
    REPETITION_DRAW_RULES,
    GumbelConfig,
    _completed_q_transform,
    _gumbel,
    _policy_logits_to_full,
    policy_temp_active,
    assert_c_path_can_run,
    gumbel_policy_diagnostics,
    repetition_rule_code,
    target_log_prior,
)
from chess_anti_engine.mcts.root_tactics import (
    forced_draw_actions_cboard,
    immediate_terminal_cboard_policy_or_draws,
    one_hot_root_policy,
)
from chess_anti_engine.mcts.puct import _value_scalar_from_wdl_logits as _wdl_to_q
from chess_anti_engine.mcts.sampling import sample_action_with_temperature
from chess_anti_engine.utils.numpy_helpers import softmax_1d as _softmax
from chess_anti_engine.mcts.solved_root import SolvedRootWitnessUnavailable
from chess_anti_engine.mcts import leaf_cache as _leaf_cache
from chess_anti_engine.moves import POLICY_SIZE


def _apply_repetition_rule(tree: MCTSTree, code: int) -> None:
    """Hand ``GumbelConfig.repetition_draw`` (#1581) to a tree before its search.

    Set on EVERY call, not only off the default: the rule is tree-object state,
    so a caller-owned tree searched once under the in-tree rule would otherwise
    keep it for the next default-config search. The method is in
    ``ext_check.REQUIRED_MCTSTREE_METHODS``, so a build without it is refused
    at every entry point rather than silently running the legacy rule.
    """
    tree.set_repetition_rule(int(code))


def _zero_pad_rows(buf: np.ndarray, live: int, rows: int) -> None:
    """Zero the bucket padding ``buf[live:rows]`` before ``rows`` go to the evaluator.

    The C walk writes only a batch's ``live`` leaf rows; `_pad_for_bucket`
    rounds the forward up to a compiled bucket, and the rest of that slice was
    whatever the buffer last held: an earlier batch's leaves or, in a copying
    evaluator's ``np.empty`` buffer (and an unbucketed in-place evaluator's
    ``torch.empty`` slot), never-written memory, which reached evaluators as
    rows with NaN in them. The relation rows sent beside them with
    ``compute_relations`` on held an earlier batch's relations the same way.
    Every arm slices the outputs back to ``live`` rows, so no search result
    reads a padding row; this keeps garbage out of the forward, the reason
    `DirectGPUEvaluator` allocates its padded inputs zeroed.
    """
    if rows > live:
        buf[live:rows] = 0


# --- opt-in duplicate telemetry (audit C17) -------------------------------
# A GPU batch under `target_batch=0` accumulates the visits of one
# sequential-halving round, and within a round the tree cannot update -- so
# every visit allocated to a candidate descends to the SAME leaf and produces a
# byte-identical row. Measured on 8 boards / 256 sims: the final round sends 496
# rows for 16 distinct positions (31x). This counts that directly, at the only
# place it is unambiguous: the buffer actually handed to the evaluator.
#
# OFF unless CAE_DUP_STATS is set, because it hashes rows on the hot path.
# CAE_DUP_STRIDE subsamples each row. DEFAULT 1 = EXACT, and it must stay that
# way: the encoded planes are mostly zero, so a strided fingerprint collides
# constantly. Measured at stride 128 it read 52.3% duplication on an arm whose
# true rate is 0.0% -- collisions under-count distinct rows and so OVER-state
# duplication. Validated at stride 1 against an exact-hashing evaluator on four
# arms: 77.8/0.0/0.0/0.0 against 77.5/0.0/0.0/0.0 with bucketing disabled.
#
# With real bucketing ON the two disagree by design, and the gap is the whole
# reason pad rows are counted separately. The exact evaluator hashes the buffer
# it is HANDED, padding included; pad rows hold the PREVIOUS batch's content, so
# they are mostly distinct from the current one and DILUTE the ratio. Measured:
# 0.7783 here against 0.7684 there, and 0.0000 against 0.0139 on target_batch=1
# -- that 0.0139 is pure padding, not surviving search duplication. Bucket
# padding was UNDER-stating duplication, the reverse of the guess that prompted
# the split. (Measured before `_zero_pad_rows`: pad rows are zeros now, so such an
# evaluator would count them as duplicates of each other instead.)
_DUP_STATS = os.environ.get("CAE_DUP_STATS", "") not in ("", "0")
_DUP_STRIDE = max(1, int(os.environ.get("CAE_DUP_STRIDE", "1")))
# Hash every Nth batch. Exact hashing costs ~49% on a CPU-only benchmark where
# search dominates; sampling buys the rate back at 1/N the cost, and a rate
# estimated over hundreds of batches needs no more. 1 = every batch.
_DUP_SAMPLE = max(1, int(os.environ.get("CAE_DUP_SAMPLE", "1")))
_dup_seen = 0
_dup_rows = 0
_dup_dupes = 0
_dup_calls = 0
_dup_pad = 0


def _record_batch_dup(x: np.ndarray, n_real: int, padded: int) -> None:
    """Accumulate duplicate-row counts for one GPU batch. No-op when disabled.

    Hashes only the ``n_real`` rows the search actually produced. The GPU is
    handed ``padded`` rows because `_pad_for_bucket` rounds the batch up to a
    bucket size, and the pad rows are zeroed filler (`_zero_pad_rows`) -- they
    hash as duplicates of each other. Counting them would fold bucket padding into a
    number named "duplicate rate", which is this project's signature defect: a
    quantity that does not mean what its name says. They are real GPU work, so
    they are counted, but separately, as `pad_rows`.
    """
    global _dup_rows, _dup_dupes, _dup_calls, _dup_seen, _dup_pad
    if not _DUP_STATS:
        return
    _dup_seen += 1
    if _dup_seen % _DUP_SAMPLE:
        return
    arr = np.asarray(x)
    n = max(0, min(int(n_real), int(arr.shape[0])))
    _dup_calls += 1
    _dup_rows += n
    _dup_pad += max(0, int(padded) - n)
    if n <= 1:
        return
    flat = np.ascontiguousarray(arr[:n].reshape(n, -1)[:, ::_DUP_STRIDE])
    raw = flat.view(np.uint8).reshape(n, -1)
    _dup_dupes += n - len({raw[i].tobytes() for i in range(n)})


def duplicate_stats() -> tuple[int, int, int, int]:
    """``(rows, duplicate_rows, batches_hashed, pad_rows)`` since the last reset.

    ``rows`` counts only real search leaves; ``pad_rows`` is the bucket padding
    the GPU also evaluated. Redundant GPU work is ``duplicate_rows + pad_rows``,
    but only ``duplicate_rows`` is C17.

    ``batches_hashed`` is NOT decoration: under sampling it can be 0 while the
    search ran thousands of batches, and then ``duplicate_rows / rows`` is 0/0.
    A consumer that divides without checking it reports "no duplication" when
    it means "no observations" -- the same ambiguity that made a masked-mean
    loss unreadable until `has_sf_p0_frac` was added beside it. Use
    :func:`duplicate_rate`, which returns None instead of lying.
    """
    return (_dup_rows, _dup_dupes, _dup_calls, _dup_pad)


def duplicate_rate() -> float | None:
    """Duplicate share of hashed REAL rows, or None when nothing was sampled."""
    if _dup_calls == 0 or _dup_rows == 0:
        return None
    return _dup_dupes / _dup_rows


def pad_rate() -> float | None:
    """Bucket padding as a share of all rows sent, or None when unsampled."""
    if _dup_calls == 0 or (_dup_rows + _dup_pad) == 0:
        return None
    return _dup_pad / (_dup_rows + _dup_pad)


def reset_duplicate_stats() -> None:
    global _dup_rows, _dup_dupes, _dup_calls, _dup_seen, _dup_pad
    _dup_rows = _dup_dupes = _dup_calls = _dup_seen = _dup_pad = 0


# The former GumbelConfig.q_visit_exp / q_global_scale / q_visit_floor defaults.
#
# Those three DESCENT value-transform knobs were deleted (never promoted, absent
# from every config and from PLAY_SEARCH_DEFAULTS). The .c was deliberately NOT
# touched -- editing it would make the next `build_production_extensions.py` a
# silent deploy -- so `start_gumbel_sims` still takes all three as optional
# positional arguments, and the arguments AFTER them (halving_div, c_visit_root,
# c_scale_root, q_visit_exp_root, vloss_mode) are live. They therefore have to be
# passed positionally, and these are the values that make the C search identical
# to the pre-deletion default search:
#
#   q_visit_exp   1.0   linear max_visit term  (`_mcts_tree.c` mv_term arm)
#   q_global_scale  0   descent scales by the LOCAL node's max_visit
#   q_visit_floor -1.0  legacy coupled floor c_scale*(c_visit + mv_term)
#
# They are also exactly the C's OWN declared defaults for those parameters
# (`_mcts_tree.c` MCTSTree_start_gumbel_sims), so the two sides cannot drift
# apart silently: if the C defaults ever move, the literals here still pin the
# search this repo measured.
_DELETED_Q_VISIT_EXP = 1.0
_DELETED_Q_GLOBAL_SCALE = 0
_DELETED_Q_VISIT_FLOOR = -1.0

# The trailing positional block of `start_gumbel_sims`, after `enc_buf`:
#   vloss_weight, target_batch, input_history_mode, rel_buf,
#   q_visit_exp, q_global_scale, q_visit_floor,
#   halving_div, c_visit_root, c_scale_root, q_visit_exp_root, vloss_mode,
#   q_spread_floor, interior_raw_value, per_board_rounds,
#   leaf_cache, leaf_cache_token, leaf_cache_tb_pieces
# (the last three are `leaf_cache.start_args`'s, or (None, 0, 0): no cache)
_StartGumbelTrailingArgs = tuple[
    int, int, int, NDArray[np.uint8] | None,
    float, int, float,
    int, float, float, float, int, float, bool, bool,
    object, int, int,
]
_LeafCacheArgs = tuple[object, int, int]
# Evaluator classes already warned about (leaf_cache_unidentified="off"): one warning each per process.
_LEAF_CACHE_UNIDENTIFIED_WARNED: set[str] = set()


def _warn_leaf_cache_unidentified(evaluator: object) -> None:
    name = f"{type(evaluator).__module__}.{type(evaluator).__qualname__}"
    if name in _LEAF_CACHE_UNIDENTIFIED_WARNED:
        return
    _LEAF_CACHE_UNIDENTIFIED_WARNED.add(name)
    _log.warning("leaf cache: cannot identify the network behind %s; searching without the cache", name)
_NO_LEAF_CACHE: _LeafCacheArgs = (None, 0, 0)


def _start_gumbel_trailing_args(
    *,
    cfg: GumbelConfig,
    vloss_weight: int,
    target_batch: int,
    vloss_mode: int,
    rel_buf: NDArray[np.uint8] | None,
    per_board_rounds: bool,
    leaf_cache: _LeafCacheArgs | None = None,
) -> _StartGumbelTrailingArgs:
    """The trailing positional args both `start_gumbel_sims` sites pass. The
    last three are the cross-ply leaf cache's (``leaf_cache``), or
    ``(None, 0, 0)`` with it off, which the C reads as "no cache" (always
    passed, like the floor: ext_check requires GSS_LEAF_CACHE_ARG). They come
    after ``per_board_rounds`` (ext_check requires GSS_PER_BOARD_ROUNDS_ARG).

    ⚑ ONE definition on purpose, and the duplication it replaces is why.
    `run_gumbel_root_many_c` starts the C state machine from TWO places -- the
    pipelined 2-group path (`_trees[g].start_gumbel_sims`) and the sequential
    path (`tree.start_gumbel_sims`) -- and the block is seventeen positional
    arguments, three of which are the deleted descent q-knobs pinned at their
    former defaults (see the `_DELETED_Q_*` note above) while the rest are live.
    A dropped or reordered argument silently shifts every one that follows.

    The two sites cannot be covered by one spy when they are written out twice:
    a spy is installed by passing `tree=`, and passing `tree=` is exactly what
    turns the pipeline OFF (see the F5 tree-carry guard above), so a spy tree
    can only ever reach the sequential site. The group site is NOT dead code in
    that regime -- `selfplay/match.py` and `scripts/search_gain_probe.py` both
    call with no `tree=`, so an async evaluator plus >= 64 boards takes the
    pipeline. Building the tuple in one place makes a single observation of the
    sequential site cover both by construction.
    """
    cache, token, tb_pieces = _NO_LEAF_CACHE if leaf_cache is None else leaf_cache
    return (
        int(vloss_weight),
        int(target_batch),
        c_input_history_mode(cfg.input_history_encoding),
        rel_buf,
      # The three deleted descent q-knobs, pinned at the exact values their
      # GumbelConfig defaults carried (q_visit_exp 1.0 = linear, q_global_scale
      # 0 = local max_visit, q_visit_floor -1.0 = the legacy coupled floor).
      # The C still accepts them as optional positional args, and the args
      # AFTER them are live, so they must be passed rather than omitted.
        _DELETED_Q_VISIT_EXP,
        _DELETED_Q_GLOBAL_SCALE,
        _DELETED_Q_VISIT_FLOOR,
        int(cfg.halving_div),
        float(cfg.c_visit_root),
        float(cfg.c_scale_root),
        float(cfg.q_visit_exp_root),
        int(vloss_mode),
        # #1582. Always passed: a build that does not take it lacks
        # GSS_Q_SPREAD_FLOOR_ARG, which ext_check requires, so every entry
        # point refuses that build rather than running without the floor.
        float(cfg.q_spread_floor),
        # Always passed, like the floor: ext_check requires
        # GSS_INTERIOR_RAW_VALUE_ARG.
        bool(cfg.interior_raw_value),
        # Always passed too: ext_check requires GSS_PER_BOARD_ROUNDS_ARG.
        bool(per_board_rounds),
        cache,
        int(token),
        int(tb_pieces),
    )


# Minimum compiled-extension ABI the C search path requires. ABI 2 added the
# start_gumbel_sims c_scale_root/q_visit_exp_root args; calling an older compiled
# start_gumbel_sims with them raises a cryptic mid-search TypeError. CANONICAL
# definition (uci/search.py imports it) so the guard covers EVERY C-path consumer —
# selfplay/training and eval call run_gumbel_root_many_c directly, not just UCI.
# See _mcts_tree.c PyInit (ABI_VERSION). Raised to 3 for the audit-W1 fix: an
# un-rebuilt .so still keys the transposition table on the ep-blind repetition
# hash and copies donor child action lists unverified, which injects illegal
# moves into the tree. That failure is SILENT, so it gets the loud guard.
# Raised to 4 for batch_process_ply's search_wdl draw-mode args: selfplay passes
# them on EVERY ply, so a stale .so dies on the first ply of the first game with
# a TypeError about argument counts. Loud, but not actionable — the marker makes
# it say "rebuild" instead, at import, before any game starts.
# Raised to 5 for history-safe Gumbel TT reuse. ABI 4 can silently copy donor
# policy/Q across two structural transpositions whose lc0_root_legacy_meta
# history/search context differs, so this semantic correction gets the same
# fail-fast treatment as W1 rather than waiting for a routine rebuild.
# Raised to 6 for root history identity: add_root binds context even when a
# terminal shortcut completes before start_gumbel_sims, and reused roots expose
# root_context_matches so changed history cannot retain solved/evaluated state.
# Raised to 7 for outcome-preserving solved-root witnesses and exact native Q
# queries. Older extensions silently return an unsafe move or averaged proof.
# Raised to 8 for explicit incomplete survivors and bounded caller recovery.
# Raised to 9 for the shared extension's optional PUCT leaf history mode.
# Raised to 10 for the dense CBoard cache + Hash footprint API (UCI accounting).
# Raised to 11 for the buffer-full fix: an older extension backs a leaf that
# finds the encode buffer full with the ROOT's Q (wrong-signed at odd depths)
# instead of flushing, silently, whenever an evaluator cap binds; and it lacks
# gumbel_buffer_full_flushes(), which this module reads after every search.
# Raised to 12 for batch_process_ply's exact_draw flags (#1777): selfplay passes
# them on every ply, so a stale .so would die mid-collect on the argument count.
_REQUIRED_MCTS_ABI = 12

# Mirrors the VLOSS_MODE_* defines in _mcts_tree.c (205-206). LEGACY scores a
# pending leaf as a loss (parallel-PUCT pessimism); VIRTUAL_MEAN scores it at
# the child's existing mean. See the guard in run_gumbel_root_many_c: the
# Gumbel descent only implements LEGACY correctly.
VLOSS_MODE_LEGACY = 0
VLOSS_MODE_VIRTUAL_MEAN = 1

@dataclass(frozen=True)
class RootSearchStats:
    """Everything the stored improved policy was built from, for one root.

    ``legal`` is the searched support (full-4672 action ids, sorted); the three
    arrays are aligned with it. ``log_prior`` is the search's own prior, i.e.
    already divided by ``policy_temp`` when that is not 1.0 (the stored target
    undoes it only under ``target_untempered_prior``). ``completed_q`` holds
    the child Q for visited children and ``root_q`` for unvisited ones, exactly
    as handed to ``_completed_q_transform``. ``survivor`` is the
    sequential-halving survivor before any final-move temperature.

    Three DIFFERENT scalar values, named apart because they differ materially:

    * ``net_value`` -- the raw network value at the root, ``_wdl_to_q`` of
      ``net_wdl`` (the softmaxed root WDL head). This is the ``raw_value`` the
      completed-Q transform fills unvisited children with, so the rebuild
      takes it, not either search value.
    * ``survivor_q`` -- the completed Q of the survivor (the move the search
      settles on); NaN if the survivor fell outside the searched support.
    * ``node_q`` -- the tree's root-node Q after the search: a visit average
      over every candidate sequential halving is forced to try, so it sits
      BELOW ``survivor_q`` -- a biased value estimate, kept for diagnosis.

    ``start_visits`` is the summed child visits of the root BEFORE this
    search: nonzero only when the root was carried from an earlier ply (tree
    reuse), so the realised budget of the row is ``start_visits`` plus the
    simulations run now. ``completed_q``/``visits`` include the carried part.

    With these and the run's ``GumbelConfig``, the stored target is
    ``softmax(target_log_prior(log_prior) + _completed_q_transform(...))``
    -- see ``rebuild_improved_policy`` below, which is that formula.
    """

    legal: np.ndarray
    log_prior: np.ndarray
    completed_q: np.ndarray
    visits: np.ndarray
    net_value: float
    net_wdl: np.ndarray
    survivor: int
    survivor_q: float
    node_q: float
    start_visits: int
  # Simulations the full-width round 0 (`GumbelConfig.root_full_width`) spent
  # on this root before sequential halving, read off the tree (one per searched
  # legal child that had no visits; 0 on a playout-cap fast ply, which skips
  # round 0). None when the knob is off, so nothing new is stored. Included in
  # ``visits``: the root's visits are ``start_visits + prelude_visits`` plus the
  # halving budget.
    prelude_visits: int | None = None


def rebuild_improved_policy(
    *, log_prior: np.ndarray, completed_q: np.ndarray, visits: np.ndarray,
    net_value: float, cfg: GumbelConfig, store: bool = True,
) -> np.ndarray:
    """Re-derive the improved policy over ``log_prior``'s support.

    ``store=True`` returns the STORED-target arm (``target_max_visit_cap``,
    ``target_q_rescale`` and ``target_untempered_prior`` applied); ``False``
    the play arm. Same calls, in the same order, as the per-board block of
    ``run_gumbel_root_many_c``; no search is run.
    """
    lp = np.asarray(log_prior, dtype=np.float64)
    priors = np.exp(lp)
    actions = np.arange(lp.size)
    v = np.asarray(visits, dtype=np.float64)
    q = np.asarray(completed_q, dtype=np.float64)
    if not store:
        return _softmax(lp + _completed_q_transform(
            actions=actions, priors=priors, visits=v, qvalues=q, raw_value=float(net_value),
            cfg=cfg, root=True,
        ))
    q_store = _completed_q_transform(
        actions=actions, priors=priors, visits=v, qvalues=q, raw_value=float(net_value),
        cfg=cfg, root=True, max_visit_cap=int(cfg.target_max_visit_cap),
        rescale=bool(cfg.target_q_rescale),
    )
    return _softmax(target_log_prior(lp, cfg=cfg) + q_store)


GumbelManyCResult = tuple[list[np.ndarray], list[int], list[float], list[np.ndarray], MCTSTree, list[int]]
GumbelManyCDiagnosticsResult = tuple[
    list[np.ndarray],
    list[int],
    list[float],
    list[np.ndarray],
    MCTSTree,
    list[int],
    list[dict[str, float] | None],
]


def _batch_encoders(input_history_encoding: str | None):
    hist_enc = normalize_lc0_history_encoding(input_history_encoding)
    if hist_enc == LC0_HISTORY_ROOT_LEGACY_META:
        return batch_encode_146_lc0_root_legacy_meta, batch_encode_146_lc0_root_legacy_meta_bf16
    if uses_lc0_root_history(hist_enc):
        return batch_encode_146_lc0_root, batch_encode_146_lc0_root_bf16
    return batch_encode_146, batch_encode_146_bf16


_log = _logging.getLogger(__name__)
_EncodeBuffer = NDArray[np.float32] | NDArray[np.uint16] | NDArray[np.int64]


def _row_buffer(rows: int, cfg: GumbelConfig, *, bf16: bool, packed: bool) -> np.ndarray:
    """An encode buffer of ``rows`` rows in the form that the evaluator's net takes. The C encoders read the form off it."""
    if packed:
        return np.empty((rows, ROW_WORDS), dtype=np.int64)
    return np.empty((rows, input_plane_count(cfg.input_extra_features), 8, 8), dtype=np.uint16 if bf16 else np.float32)


def _check_row_buffer(buf: np.ndarray, cfg: GumbelConfig, *, packed: bool, where: str) -> None:
    """An evaluator's own buffer against the config (``check_encode_buffer_planes``); the C checks the shape of packed rows."""
    if not packed:
        check_encode_buffer_planes(buf, cfg.input_extra_features, where=where)

# One-shot flags for the two "this silently costs you something" warnings below
# (audit F5 tree-carry vs pipeline, F7 policy_temp vs compact-legal bf16).
# Module-level so a per-ply search does not re-log every move.
_PIPELINE_TREE_WARNED = False
_PIPELINE_FULL_WIDTH_WARNED = False
_LEGAL_BF16_TEMP_WARNED = False


def _mark_pipeline_full_width_warned() -> None:
    global _PIPELINE_FULL_WIDTH_WARNED
    _PIPELINE_FULL_WIDTH_WARNED = True


def _mark_pipeline_tree_warned() -> None:
    global _PIPELINE_TREE_WARNED
    _PIPELINE_TREE_WARNED = True


def _mark_legal_bf16_temp_warned() -> None:
    global _LEGAL_BF16_TEMP_WARNED
    _LEGAL_BF16_TEMP_WARNED = True


# The reuse gate rejects for two reasons that must NOT share a counter, because
# one is an alarm and the other is routine bookkeeping:
#
#   * MISSING ACTION (audit W2, the original event) — the carried root's child
#     set does not contain something this search is about to look at. That means
#     the tree disagrees with the rules about the position it is sitting on;
#     something upstream changed and it needs a human. Counted in
#     `_ROOT_COVERAGE_MISSES`, read with `root_coverage_miss_count()`.
#   * NARROWED SUPPORT — every action IS present, but the carried root ALSO
#     holds children this search has deliberately excluded (winning-root
#     terminal-draw prune, or `allowed_root_indices_batch`/`searchmoves`). The
#     tree is fine; the search simply asked a narrower question than the ply that
#     built the root. This fires as a matter of course in normal selfplay, so
#     folding it into the alarm would bury a corruption signal under routine
#     traffic. Counted in `_ROOT_NARROWED_REBUILDS`, read with
#     `root_support_narrowed_count()`.
#
# Both are process-cumulative so a run can be asked "did this ever fire?" — a
# guard nobody can observe is a guard nobody knows is dead.
#
# `_ROOT_COVERAGE_MISSES`, its accessor and the `root_coverage_miss=` token in
# the operator line below keep their names AND their original meaning: they are
# the greppable identity of the W2 alarm in shipped selfplay/UCI logs and in the
# ledger's W2 entry. The narrowed case is what is NEW, so it gets the new name
# rather than diluting the old one.
_ROOT_COVERAGE_MISSES = 0
_ROOT_COVERAGE_WARNED = False
_ROOT_NARROWED_REBUILDS = 0
_ROOT_NARROWED_WARNED = False


def _warn_root_coverage_miss() -> None:
    global _ROOT_COVERAGE_MISSES, _ROOT_COVERAGE_WARNED
    _ROOT_COVERAGE_MISSES += 1
    if not _ROOT_COVERAGE_WARNED:
        _ROOT_COVERAGE_WARNED = True
        _log.warning(
            "gumbel: discarded a reused root whose child set was MISSING an "
            "action this search needs (audit W2); rebuilding the root. The tree "
            "disagrees with the position's legal moves — something upstream "
            "changed. Further occurrences are counted, not logged."
        )


def _warn_root_support_narrowed() -> None:
    global _ROOT_NARROWED_REBUILDS, _ROOT_NARROWED_WARNED
    _ROOT_NARROWED_REBUILDS += 1
    if not _ROOT_NARROWED_WARNED:
        _ROOT_NARROWED_WARNED = True
        _log.warning(
            "gumbel: rebuilt a carried root because this search NARROWED its "
            "root support below the carried expansion (winning-root draw prune, "
            "or searchmoves). Routine, not a fault: reusing the wider root would "
            "let an excluded child skew the halving transform of the included "
            "ones. Cost is one ply of tree carry. Further occurrences are "
            "counted, not logged."
        )


def root_coverage_miss_count() -> int:
    """Reused roots rejected for MISSING an action, since process start (W2 alarm)."""
    return _ROOT_COVERAGE_MISSES


def root_support_narrowed_count() -> int:
    """Carried roots rebuilt because this search narrowed its support (routine)."""
    return _ROOT_NARROWED_REBUILDS


# Operator surface for the audit-W1/W2 guards. A counter no production path
# reads is the same defect the guards exist to fix — a value accepted and then
# silently ignored — so the shared C-path entry point emits a line when a guard
# has fired since the last report.
#
# ⚑ Only the two ALARMS re-trigger the line: `tt_donor_reject` and
# `root_coverage_miss`. `tt_context_reject` and `root_support_narrowed` are
# routine. The former means a valid structural transposition carried different
# network/search history and was deliberately re-evaluated; the latter is an
# intentionally narrowed root. Re-printing on either monotonically increasing
# routine counter would emit forever and train operators to ignore the alarms.
# Each routine counter is therefore announced ONCE (the first time it leaves
# zero) and thereafter only rides along in whatever an alarm prints.
#
# stderr, NOT stdout: this path is also the UCI engine's search, whose stdout is
# the protocol channel; an unsolicited line there desynchronises the GUI. Both
# production consumers capture stderr into their logs — the selfplay workers via
# `stderr=subprocess.STDOUT` (`tune/distributed_runtime.py`) and the trial itself
# via `> "$LOG" 2>&1` (`scripts/train.sh`) — and the trial actor has no logging
# handler, so a `_log.info` would reach nothing.
#
# Zero cost when the guards are silent: the interval check is one monotonic()
# compare, and the counters are not even read until it elapses.
_TT_HEALTH_INTERVAL_S = 60.0
_tt_health_next_check = 0.0
_tt_health_reported = (0, 0, 0, 0)


# Buffer-full flushes (``_mcts_tree.c``: a leaf that found the encode buffer
# full is now flushed-and-resumed instead of backed up with the root's Q). One
# count per flush, summed over every C Gumbel search in this process; a flush
# means the evaluator cap re-batched that search (valid, but a different search
# shape than the uncapped one). Read with ``buffer_full_flushes()``; callers that
# pin a search shape bank the delta around their own calls.
_BUFFER_FULL_FLUSHES = 0
_BUFFER_FULL_LOCK = threading.Lock()
_BUFFER_FULL_WARNED = False


def buffer_full_flushes() -> int:
    """Buffer-full flushes summed over every C Gumbel search since process start."""
    return _BUFFER_FULL_FLUSHES


# Network cost of every finished C Gumbel search in this process: evaluator calls
# and the live rows in them, the root batch included and bucket padding excluded.
# Only ever incremented, so a caller banks the delta around its own calls.
_FORWARD_COUNTS = [0, 0]
_FORWARD_COUNTS_LOCK = threading.Lock()


def forward_counts() -> tuple[int, int]:
    """``(evaluator calls, live rows)`` summed over every finished C Gumbel search."""
    with _FORWARD_COUNTS_LOCK:
        return _FORWARD_COUNTS[0], _FORWARD_COUNTS[1]


def _bank_forwards(calls: int, rows: int) -> None:
    with _FORWARD_COUNTS_LOCK:
        _FORWARD_COUNTS[0] += int(calls)
        _FORWARD_COUNTS[1] += int(rows)


# The C search's own count of the leaf batches it handed to the evaluator
# (``MCTSTree.gumbel_eval_batches``, one per batch, reset at each
# ``start_gumbel_sims``), summed over the C searches of every
# ``run_gumbel_root_many_c`` call that started one, with the number of such
# calls: ``(calls, leaf batches)``. The root batch is not a leaf batch and is
# not counted. Only ever incremented, so a caller banks the delta around its
# own calls. It is the evaluator-call count the per-board halving rounds
# (``per_board_rounds``) exist to cut, read from the C side rather than from
# the Python loop that drives it.
_LEAF_BATCHES = [0, 0]
_LEAF_BATCHES_LOCK = threading.Lock()


def leaf_batch_counts() -> tuple[int, int]:
    """``(search calls, C leaf batches)`` summed over every C Gumbel search call."""
    with _LEAF_BATCHES_LOCK:
        return _LEAF_BATCHES[0], _LEAF_BATCHES[1]


def _bank_leaf_batches(batches: int) -> None:
    with _LEAF_BATCHES_LOCK:
        _LEAF_BATCHES[0] += 1
        _LEAF_BATCHES[1] += int(batches)


# In-tree twofold rule (#1581) on carried trees: one count per reused root the
# rule asked to revert (``carried_roots``), the subtree walks that request ran
# (``walks``: ``MCTSTree.repetition_walks()``; an unmoved root is skipped, not
# walked), the twofold draw marks the walks reverted (``reverted``) and the
# carried roots whose tree READ BACK the in-tree rule (``tree_rule_in_tree``:
# ``MCTSTree.get_repetition_rule()``, the rule the C search ran, not the code
# the caller asked for; equal to ``carried_roots`` when the rule reached the
# tree). Summed
# over every C Gumbel search in this process and only ever incremented, so a
# caller banks the delta around its own calls (``repetition_reuse_counts()``).
# All zero under ``any_twofold``, which never calls the revert.
_REPETITION_REUSE = {"carried_roots": 0, "walks": 0, "reverted": 0, "tree_rule_in_tree": 0}
_REPETITION_REUSE_LOCK = threading.Lock()


def repetition_reuse_counts() -> dict[str, int]:
    """The process's in-tree-rule revert counters since process start (a copy)."""
    with _REPETITION_REUSE_LOCK:
        return dict(_REPETITION_REUSE)


def _invalidate_carried_repetition_draws(tree: MCTSTree, rid: int, cboard: CBoard) -> int:
    """``tree.invalidate_repetition_draws`` plus the process counters above."""
    walks_before = int(tree.repetition_walks())
    reverted = int(tree.invalidate_repetition_draws(rid, cboard))
    walked = int(tree.repetition_walks()) - walks_before
    in_tree = int(tree.get_repetition_rule()) == REPETITION_DRAW_RULES[REPETITION_DRAW_IN_TREE_TWOFOLD]
    with _REPETITION_REUSE_LOCK:
        _REPETITION_REUSE["carried_roots"] += 1
        _REPETITION_REUSE["walks"] += walked
        _REPETITION_REUSE["reverted"] += reverted
        _REPETITION_REUSE["tree_rule_in_tree"] += int(in_tree)
    return reverted


def _bank_buffer_full(trees: list[MCTSTree], *, buffer_rows: int, n_boards: int) -> int:
    """Read each tree's per-search counter (consumer-side), add it to the process total."""
    global _BUFFER_FULL_FLUSHES, _BUFFER_FULL_WARNED
    n = sum(int(t.gumbel_buffer_full_flushes()) for t in trees)
    if n <= 0:
        return 0
    with _BUFFER_FULL_LOCK:
        _BUFFER_FULL_FLUSHES += n
        first = not _BUFFER_FULL_WARNED
        _BUFFER_FULL_WARNED = True
    if first:
        stderr_line(f"[mcts] gumbel leaf buffer FULL: {n} flush(es) in one search of {n_boards} board(s) at "
                    f"{buffer_rows} buffer rows -- the evaluator's max batch is below what this search asks "
                    "for, so it was re-batched (every leaf is still evaluated). Counted in "
                    "buffer_full_flushes(); further occurrences are counted, not printed.")
    return n


def _report_guard_health() -> None:
    global _tt_health_next_check, _tt_health_reported
    now = _time.monotonic()
    if now < _tt_health_next_check:
        return

    # Presence check BEFORE arming the throttle: a refusal that a caller catches
    # must not buy 60 s of silent calls on the incomplete build.
    tt_stats = getattr(_mcts_tree_ext, "tt_stats", None)
    if tt_stats is None:
        refuse_fallback(
            "run_gumbel_root_many_c", "_mcts_tree.tt_stats",
            "skipping the transposition-guard health report",
        )
    _tt_health_next_check = now + _TT_HEALTH_INTERVAL_S
    try:
        tt = tt_stats()
        reject = int(tt["reject"])
        context_reject = int(tt.get("context_reject", 0))
    except (KeyError, TypeError):
        return  # pre-fix .so; the ABI guard above already covers that case
    current = (
        reject,
        _ROOT_COVERAGE_MISSES,
        context_reject,
        _ROOT_NARROWED_REBUILDS,
    )
    alarms_moved = current[:2] != (0, 0) and current[:2] != _tt_health_reported[:2]
    context_first_seen = current[2] > 0 and _tt_health_reported[2] == 0
    narrowed_first_seen = current[3] > 0 and _tt_health_reported[3] == 0
    if not (alarms_moved or context_first_seen or narrowed_first_seen):
        return
    _tt_health_reported = current
    stderr_line(
        f"[mcts] search guards FIRED since process start: "
        f"tt_donor_reject={current[0]} root_coverage_miss={current[1]} "
        f"tt_context_reject={current[2]} root_support_narrowed={current[3]}. "
        "ALARMS — tt_donor_reject>0 means the transposition key no longer "
        "implies the legal move set (audit W1); root_coverage_miss>0 means a "
        "carried tree root was MISSING an action the search needed (audit W2). "
        "Neither corrupts the search, but both mean something upstream changed. "
        "ROUTINE — tt_context_reject>0 means a structural transposition had a "
        "different history-sensitive network/search context and was correctly "
        "re-evaluated; root_support_narrowed>0 means the search intentionally "
        "narrowed its root support and rebuilt it. Routine counters are "
        "reported once, not per occurrence."
    )


# The root sequential-halving SEMANTIC is a compiled constant, and nothing else
# makes it observable. Merging the repo does not deploy it; rebuilding the .so
# for ANY unrelated .c change does. `ABI_VERSION` deliberately does not move
# (see the GSS_HALVING_REV comment in _mcts_tree.c), so without this line a
# regret-series step or an arena delta caused by the elimination rule changing
# under a routine rebuild has nothing to attribute it to — the exact
# "MERGED != DEPLOYED" trap, one level below the source.
#
# Announced from the CONSUMER's own parameter: the value comes off the loaded
# extension module, so the line reports which .so this process is running, not
# what the checkout says it should be. An .so predating the constant IS the old
# semantic, hence the default of 1 rather than "unknown".
#
# stderr and once per process, for the same reasons as _report_guard_health.
# All three of this file's search-path lines go through `stderr_line` (#1821):
# a plain print to a pipe nobody drains blocked the searching thread forever.
# Each latch is set BEFORE the write, so a dropped line is never retried.
_GSS_HALVING_REV_LEGACY = 1
_halving_rev_reported = False


def _report_halving_rev() -> None:
    global _halving_rev_reported
    if _halving_rev_reported:
        return
    # Latch only after the presence check: a refusal that a caller catches must
    # not make every later call on the incomplete build silent.
    if not hasattr(_mcts_tree_ext, "GSS_HALVING_REV"):
        refuse_fallback(
            "run_gumbel_root_many_c", "_mcts_tree.GSS_HALVING_REV",
            "assuming the legacy root-halving rule",
        )
    _halving_rev_reported = True
    rev = int(getattr(_mcts_tree_ext, "GSS_HALVING_REV", _GSS_HALVING_REV_LEGACY))
    if rev >= 3:
        rule = "fresh root_qs + current-search root priors (mctx / gumbel.py reference)"
    elif rev >= 2:
        rule = "fresh root_qs + carried root priors (pre-prior-refresh)"
    else:
        rule = "running W[root]/N[root] + carried root priors (pre-fix)"
    stderr_line(
        f"[mcts] gss_halving_rev={rev} loaded from {_mcts_tree_ext.__file__}: "
        f"root sequential-halving eliminates against the {rule}. "
        "Not gating — a stale .so runs, it just searches by the old rule."
    )


def _zero_root_output(value: float) -> tuple[np.ndarray, int, float, np.ndarray]:
    return (
        np.zeros((POLICY_SIZE,), dtype=np.float32),
        0,
        float(value),
        np.zeros(POLICY_SIZE, dtype=np.float64),
    )


# Verdicts from _classify_expanded_root_support. Ints rather than an Enum: this
# runs once per board per ply on the search's hot path.
_ROOT_SUPPORT_EQUAL = 0
_ROOT_SUPPORT_MISSING_ACTION = 1
_ROOT_SUPPORT_NARROWED = 2


def _classify_expanded_root_support(
    tree: MCTSTree, root_id: int, actions: np.ndarray,
) -> int:
    """How ``root_id``'s child ACTION SET relates to ``actions``, the support this
    search is about to look at. Reuse requires ``_ROOT_SUPPORT_EQUAL``.

    EQUALITY, not coverage. The predicate this replaced accepted any SUPERSET
    (``np.isin(actions, child_actions).all()``), on the reading that a carried
    root with spare children can only help. It cannot: the C halving scorer
    (``gss_score_and_halve``) derives ``max_visit``, ``total_visits``, the
    prior-weighted ``weighted_q``/``mixed_value`` and the ``min_q``/``max_q``
    normalisation from ALL of the root's children, so a child the CURRENT search
    has deliberately excluded still moves the Q transform every INCLUDED
    candidate is scored through, and can flip which of them survives sequential
    halving. Two production paths narrow the root support below the previous
    ply's expansion — winning-root terminal-draw pruning, and
    ``allowed_root_indices_batch`` (UCI ``searchmoves``) — and a carried root is
    exactly the wide expansion those narrowings just walked away from. The
    improved policy on top is built over the current support only, so accepting
    the superset leaves the eliminator and the returned target disagreeing about
    which moves exist.

    The two rejection verdicts are kept apart because they mean opposite things
    to an operator: ``MISSING_ACTION`` is the W2 alarm (the tree disagrees with
    the rules), ``NARROWED`` is routine (the search asked a narrower question).
    A root that is BOTH missing an action and carrying extras reports
    ``MISSING_ACTION`` — the alarm outranks the bookkeeping.

    Equality makes the reused root agree with the Python reference about WHICH
    MOVES EXIST. ``start_gumbel_sims`` also refreshes those surviving root
    edges' stored priors from the current search's dense root prior before
    halving, so the scorer's prior-weighted mixed value no longer inherits the
    previous ply's policy either.

    Order and visits are irrelevant — only membership. Sorted comparison rather
    than a two-way ``isin`` so a duplicated child action cannot read as a match
    on a set basis; both sides are duplicate-free by construction, and n <= 218.
    """
    child_actions, _visits = tree.get_children_visits(root_id)
    if child_actions.size == actions.size and (
        actions.size == 0
        or bool(np.array_equal(np.sort(child_actions), np.sort(actions)))
    ):
        return _ROOT_SUPPORT_EQUAL
    if actions.size and not bool(np.isin(actions, child_actions).all()):
        return _ROOT_SUPPORT_MISSING_ACTION
    # Every requested action is present and the sets are not equal, so the root
    # carries extras: this search narrowed its support. (An empty `actions`
    # against a root with children lands here too, and is narrowing taken to its
    # limit.)
    return _ROOT_SUPPORT_NARROWED


def _tb_override(tree: MCTSTree | None, probe, wdl: np.ndarray) -> None:
    if probe is None or tree is None:
        return
    indices, leaves = tree.get_pending_tb_leaves(probe.max_pieces)
    if not leaves:
        return
    # solved_out feeds mark_tb_solved so subtrees with proven WDL short-circuit
    # MCTS selection (and propagate up). 0 = no TB hit / skip.
    solved_out = np.zeros(len(leaves), dtype=np.int8)
    probe.apply(leaves, wdl, indices=indices, solved_out=solved_out)
    if (solved_out != 0).any():
        tree.mark_tb_solved(indices.astype(np.int32, copy=False), solved_out)


def leaf_buffer_rows(n_boards: int, *, topk: int, pipelined: bool) -> int:
    """Rows the C leaf encode buffer is sized to, BEFORE any evaluator cap.

    ⚑ THIS IS A SEARCH-SHAPE QUANTITY, not a memory knob. When the buffer
    fills, ``_mcts_tree.c`` flushes the batch for evaluation and resumes at the
    leaf that did not fit (counted: ``buffer_full_flushes()``). Every leaf is
    evaluated, but later leaves see a fresher tree than they would in one big
    batch, so a cap below what the search asks for changes the search the way
    a smaller ``target_batch`` does. Before ABI 11 the leaf was instead backed
    up with the ROOT's Q -- wrong-signed at every odd depth -- which is why
    results from capped runs on older builds are suspect.

    An evaluator's ``_max_batch`` is min'd against the value returned here, so a
    caller that sets ``max_batch`` below it is choosing a smaller search. This
    function exists so that a caller can compute, BEFORE playing anything, the
    value its cap will be compared against -- read from the search's own code
    rather than from a formula re-derived at the call site, which is exactly the
    kind of duplicate that drifts.

    ``pipelined`` selects the 2-group overlap path (used when the evaluator is
    async, ``n_boards >= 64``, and relations are off) or the single-buffer path.
    The two are not ordered: at topk 32 the single path at 63 boards wants 4032
    rows while the pipelined path at 64 boards wants 2048, so a caller bounding
    a RANGE of board counts must take the max over both regimes rather than
    evaluating either one at its largest n.
    """
    if pipelined:
        mid = n_boards // 2
        max_grp = max(mid, n_boards - mid)  # ceil half for odd splits
        return max(512, max_grp * max(2, int(topk)) * 2)
    return max(256, n_boards * max(2, int(topk))) * 2


def _noninplace_leaf_rows(eval_impl: object, single_leaf_rows: int) -> int:
    """Leaf encode-buffer rows on the copying (non-in-place) single path.

    Unchanged (``single_leaf_rows``) unless the evaluator advertises
    ``search_leaf_row_cap``: ``EncodedEvalCache`` declines the in-place path
    so that it sees every request, and reports the ``_max_batch`` cap its inner
    in-place evaluator would have imposed, so enabling the cache does not
    change where the search is re-batched (see ``leaf_buffer_rows``)
    nor hand the inner a batch above its max.
    """
    cap = getattr(eval_impl, "search_leaf_row_cap", None)
    if isinstance(cap, bool) or not isinstance(cap, int):
        return single_leaf_rows
    return min(single_leaf_rows, cap)


def _realized_candidate_width(game_budget: int, topk: int, n_legal: int) -> int:
    """Root candidates sequential halving will actually rank for one board.

    ``n_legal`` is the SEARCHED legal count -- i.e. after the winning-root
    terminal-draw prune and any ``allowed_root_indices`` narrowing, both of
    which only ever shrink it. Callers that only need an upper bound may pass
    the unpruned count.

    Sole definition of the width. It is the number compared against the
    compiled ``GSS_MAX_CANDS`` buffer AND the number handed to
    ``np.argpartition``; a second copy of this arithmetic is exactly how a
    refusal starts guarding a width the search does not run.
    """
    if game_budget <= 1:
        return 1
    m_cap = max(2, (game_budget + 1) // 2)
    return max(2, int(min(int(topk), int(n_legal), int(m_cap))))


def _candidate_cap_refusal(board_index: int, width: int, cap: int) -> ValueError:
    """Build the compiled-cap refusal raised by the batch gate and its backstop."""
    return ValueError(
        f"run_gumbel_root_many_c: board[{board_index}] realized {width} root "
        f"candidates, but the loaded _mcts_tree has GSS_MAX_CANDS={cap}. The C "
        "halving scorer would rank only the first compiled-cap candidates while "
        "the requested/recorded search stays wider. Lower topk or the "
        "per-position simulation budget, or set "
        "allow_candidate_cap_truncation=True only "
        "for an explicitly measured experiment."
    )


class _RootPrep(NamedTuple):
    """One board's root state, frozen BEFORE anything observable is mutated.

    Produced by the prep pass of ``run_gumbel_root_many_c``, which touches
    neither the caller's persistent ``MCTSTree`` nor ``rng``; consumed by the
    mutating pass, which does both. ``m`` is carried rather than recomputed so
    the width the compiled-cap gate refused and the width the search actually
    ranks are the same object, not two evaluations of the same formula.

    ``m`` is 0 for a board that never reaches candidate selection (an immediate
    root mate, or a single searched legal move) -- those boards realize no
    halving candidates at all, so the cap cannot bind on them.
    """

    legal_idx: np.ndarray
    priors: np.ndarray
    pri: np.ndarray
    terminal_mate: tuple[np.ndarray, int, float] | None
    m: int


# This allowance is outside the NN simulation budget, never another search.
# Each child check polls the caller's stop/deadline before one synchronous probe.
_SOLVED_ROOT_TB_CHECK_LIMIT = 32


def _recover_root_witness(tree, rid: int, cb, pri: np.ndarray, legal: np.ndarray, probe,
                          stop_fn: Callable[[], bool] | None) -> tuple[int | None, int | None, int]:
    status = tree.get_solved_status(rid)
    proof = -1 if status == 1 else 2
    actions, _ = tree.get_children_visits(rid)
    allowed = {int(a) for a in legal}
    supported = [int(a) for a in actions if int(a) in allowed]
    supported.sort(key=lambda a: -float(pri[a]))
    for action in supported:
        if tree.get_solved_status(tree.find_child(rid, action)) == proof:
            return action, None, 0
    checks = 0
    for action in supported:
        cid = tree.find_child(rid, action)
        if tree.get_solved_status(cid) != 0:
            continue
        if checks >= _SOLVED_ROOT_TB_CHECK_LIMIT or (stop_fn is not None and stop_fn()):
            break
        child = cb.copy()
        child.push_index(action)
        checks += 1
        solved = 0
        if child.is_game_over():
            value = child.terminal_value()
            solved = 2 if value == 0 else int(value)
        elif probe is not None:
            statuses = np.zeros(1, np.int8)
            probe.apply([child], np.zeros((1, 3), np.float32), solved_out=statuses)
            solved = int(statuses[0])
        else:
            break
        if solved:
            tree.mark_solved_path(np.array([rid, cid], np.int32), solved)
        if solved == proof:
            return action, None, checks
    fallback = next((a for a in supported
                     if tree.get_solved_status(tree.find_child(rid, a)) == 0), None)
    return None, fallback, checks


def _root_child_visit_sum(tree: MCTSTree, rid: int) -> int:
    return int(np.asarray(tree.get_children_visits(rid)[1]).sum())


def _abandoned_answer(
    survivor: int, ranked: Sequence[int], child_actions: np.ndarray,
    child_visits: np.ndarray, legal: np.ndarray, priors: np.ndarray,
) -> int:
    """The move of a search ``abandon_fn`` stopped mid-round: the visit leader
    among the completed simulations, visit ties broken by the halving score
    (``ranked``: the round's candidates best first, re-ranked on the completed
    simulations by `MCTSTree.abandon_gumbel_sims`); a tied child that is no
    longer a candidate ranks after every candidate, by prior. ``survivor`` (the
    top candidate) when nothing was visited. Never array order."""
    legal_set = {int(a) for a in legal}
    visits = {int(a): int(n) for a, n in zip(child_actions.tolist(), child_visits.tolist(), strict=True)
              if int(a) in legal_set}
    top = max(visits.values(), default=0)
    if top <= 0:
        return survivor
    rank = {int(a): r for r, a in enumerate(ranked)}
    leaders = [a for a, n in visits.items() if n == top]
    return min(leaders, key=lambda a: (rank.get(a, len(rank)), -float(priors[a]), a))


def _full_width_round0(
    *,
    tree: MCTSTree,
    n_boards: int,
    root_ids: list[int],
    candidates_per_board: list[list[int] | None],
    remaining_per_board: list[list[int] | None],
    root_prep: list[_RootPrep | None],
    root_pri: list[np.ndarray | None],
    gumbels_per_board: list[np.ndarray | None],
    root_qs: list[float],
    cfg: GumbelConfig,
    buffer_rows: int,
    candidate_cap: int,
    start: Callable[[list[list[int] | None], np.ndarray], int | None],
    drain: Callable[[int | None], None],
    prelude_visits: list[int],
    board_mask: list[bool] | None = None,
) -> None:
    """``GumbelConfig.root_full_width``: one simulation per unvisited root child,
    then re-choose the halving candidates with sigma(q).

    Round 0 drives the UNCHANGED C state machine: a board whose candidate list
    is its k unvisited children and whose budget is k gets exactly one forced
    visit per child in one rep, after which its budget is spent and the board
    goes inactive. So no C or ABI change is needed. The boards are packed into
    calls of at most ``buffer_rows`` leaves (and at most ``candidate_cap``
    children per board per call), so a round-0 call can never overflow the leaf
    buffer and register a buffer-full flush -- the buffer and ``check_vram`` keep
    their topk-based size; a wide batch takes one or a few more GPU calls.

    The halving candidates are then the top ``m`` of gumbel + log prior +
    sigma(completed q), with sigma the PLAY-arm root transform -- the one the
    played move's improved policy uses (``_completed_q_transform(root=True)``
    with no ``target_max_visit_cap``, ``target_q_rescale=False`` or untempered
    prior), which is the right one for choosing what to search. Its scale grows
    with the root's max child visit count: 1 on a fresh root, the carried count
    on a reused one, so at production ``c_visit`` a reused root's re-ranking is
    close to "rank by Q". The Gumbel draws are the ones the mutating pass already made, so the
    RNG streams consume exactly what they consume with the knob off. The
    halving call that follows still spends ``budget_remaining`` (unchanged);
    the realised round-0 simulations are written to ``prelude_visits`` from the
    tree's own visit counts, not from the plan.
    """
    boards: list[int] = []
    pieces: list[tuple[int, list[int]]] = []
    step = max(1, min(int(candidate_cap), int(buffer_rows)))
    for i in range(n_boards):
        prep = root_prep[i]
        rid = root_ids[i]
        if candidates_per_board[i] is None or prep is None or rid < 0:
            continue
        if board_mask is not None and not board_mask[i]:
            continue  # a playout-cap fast ply: no round 0, candidates unchanged
        boards.append(i)
        if tree.get_solved_status(rid) != 0:
            continue
        acts, vis = tree.get_children_visits(rid)
        searched = {int(a) for a in prep.legal_idx}
        todo = sorted(
            int(a) for a, n in zip(np.asarray(acts), np.asarray(vis))
            if int(n) == 0 and int(a) in searched
        )
        pieces.extend((i, todo[k:k + step]) for k in range(0, len(todo), step))

    before = {i: _root_child_visit_sum(tree, root_ids[i]) for i in boards}
  # First-fit packing: a board appears at most once per call (its list is its
  # candidate set for that call) and a call never asks for more leaves than
  # the buffer holds.
    calls: list[tuple[dict[int, list[int]], int]] = []
    for i, piece in pieces:
        for c, (members, size) in enumerate(calls):
            if i not in members and size + len(piece) <= buffer_rows:
                members[i] = piece
                calls[c] = (members, size + len(piece))
                break
        else:
            calls.append(({i: piece}, len(piece)))
    for members, _size in calls:
        remaining: list[list[int] | None] = [None] * n_boards
        budget = np.zeros(n_boards, dtype=np.int32)
        for i, piece in members.items():
          # A child found mate/a TB proof in an earlier call: the root is now
          # solved and the C's witness logic, not round 0, owns it.
            if tree.get_solved_status(root_ids[i]) != 0:
                continue
            remaining[i] = list(piece)
            budget[i] = len(piece)
        if budget.any():
            drain(start(remaining, budget))

    for i in boards:
        rid = root_ids[i]
        prelude_visits[i] = _root_child_visit_sum(tree, rid) - before[i]
        prep = root_prep[i]
        pri = root_pri[i]
        g_full = gumbels_per_board[i]
        assert prep is not None
        assert pri is not None
        assert g_full is not None
        legal = prep.legal_idx
        root_q = float(root_qs[i])
        acts, vis, q = tree.get_children_q(rid, root_q)
        slot = {int(a): j for j, a in enumerate(np.asarray(acts))}
        visits = np.zeros(legal.size, dtype=np.float64)
        qvalues = np.full(legal.size, root_q, dtype=np.float64)
        for j, a in enumerate(legal):
            sj = slot.get(int(a))
            if sj is not None and int(vis[sj]) > 0:
                visits[j] = float(vis[sj])
                qvalues[j] = float(q[sj])
        sigma = _completed_q_transform(
            actions=legal, priors=pri[legal], visits=visits, qvalues=qvalues,
            raw_value=root_q, cfg=cfg, root=True,
        )
        score: np.ndarray = g_full[legal] + np.log(np.maximum(pri[legal], 1e-12)) + sigma
        order = np.argsort(np.negative(score), kind="stable")[: int(prep.m)]
        cands = legal[order].astype(int).tolist()
        candidates_per_board[i] = list(cands)
        remaining_per_board[i] = list(cands)


def _value_is_proven_draw(tree: MCTSTree | None, rid: int, action: int | None, value: float) -> bool:
    """Whether a root's returned value is a PROVEN draw (#1777): the root is
    solved as a draw, or the value is the exact 0 of the returned move's child
    and that child is solved as a draw (a repetition, a tablebase draw, a
    stalemate). Solved status 2 is DRAW from either side's view."""
    if tree is None or rid < 0:
        return False
    if tree.get_solved_status(rid) == 2:
        return True
    if action is None or int(action) < 0 or float(value) != 0.0:
        return False
    child = tree.find_child(rid, int(action))
    return child >= 0 and tree.get_solved_status(child) == 2


@torch.no_grad()
@overload
def run_gumbel_root_many_c(
    model: torch.nn.Module | None,
    boards: list[chess.Board] | None,
    *,
    device: str,
    rng: np.random.Generator,
    cfg: GumbelConfig,
    evaluator: BatchEvaluator | None = None,
    pre_pol_logits: np.ndarray | None = None,
    pre_wdl_logits: np.ndarray | None = None,
    per_game_simulations: list[int] | None = None,
    per_game_add_noise: list[bool] | None = None,
    per_game_gumbel_scale: list[float] | None = None,
    cboards: list | None = None,
    tree: MCTSTree | None = None,
    root_node_ids: list[int] | None = None,
    allowed_root_indices_batch: Sequence[set[int] | None] | None = None,
    allow_candidate_cap_truncation: bool = False,
    allow_terminal_root_shortcuts: bool = True,
    tb_probe=None,
    pre_wdl_logits_tb_probed: bool = False,
    target_batch: int = 0,
    per_board_rounds: bool = False,
    vloss_weight: int = 0,
    vloss_mode: int = 0,
    leaf_cache_entries: int = 0,
    leaf_cache_unidentified: Literal["raise", "off"] = "raise",
    witness_stop_fn: Callable[[], bool] | None = None,
    abandon_fn: Callable[[], bool] | None = None,
    root_stats_out: list[RootSearchStats | None] | None = None,
    value_exact_draw_out: list[bool] | None = None,
    per_game_rng: Sequence[np.random.Generator] | None = None,
    per_game_root_full_width: Sequence[bool] | None = None,
    per_game_target: Sequence[bool] | None = None,
    per_game_root_stats: Sequence[bool] | None = None,
    return_diagnostics: Literal[False] = False,
) -> GumbelManyCResult: ...


@overload
def run_gumbel_root_many_c(
    model: torch.nn.Module | None,
    boards: list[chess.Board] | None,
    *,
    device: str,
    rng: np.random.Generator,
    cfg: GumbelConfig,
    evaluator: BatchEvaluator | None = None,
    pre_pol_logits: np.ndarray | None = None,
    pre_wdl_logits: np.ndarray | None = None,
    per_game_simulations: list[int] | None = None,
    per_game_add_noise: list[bool] | None = None,
    per_game_gumbel_scale: list[float] | None = None,
    cboards: list | None = None,
    tree: MCTSTree | None = None,
    root_node_ids: list[int] | None = None,
    allowed_root_indices_batch: Sequence[set[int] | None] | None = None,
    allow_candidate_cap_truncation: bool = False,
    allow_terminal_root_shortcuts: bool = True,
    tb_probe=None,
    pre_wdl_logits_tb_probed: bool = False,
    target_batch: int = 0,
    per_board_rounds: bool = False,
    vloss_weight: int = 0,
    vloss_mode: int = 0,
    leaf_cache_entries: int = 0,
    leaf_cache_unidentified: Literal["raise", "off"] = "raise",
    witness_stop_fn: Callable[[], bool] | None = None,
    abandon_fn: Callable[[], bool] | None = None,
    root_stats_out: list[RootSearchStats | None] | None = None,
    value_exact_draw_out: list[bool] | None = None,
    per_game_rng: Sequence[np.random.Generator] | None = None,
    per_game_root_full_width: Sequence[bool] | None = None,
    per_game_target: Sequence[bool] | None = None,
    per_game_root_stats: Sequence[bool] | None = None,
    return_diagnostics: Literal[True],
) -> GumbelManyCDiagnosticsResult: ...


def run_gumbel_root_many_c(
    model: torch.nn.Module | None,
    boards: list[chess.Board] | None,
    *,
    device: str,
    rng: np.random.Generator,
    cfg: GumbelConfig,
    evaluator: BatchEvaluator | None = None,
    pre_pol_logits: np.ndarray | None = None,
    pre_wdl_logits: np.ndarray | None = None,
    per_game_simulations: list[int] | None = None,
    per_game_add_noise: list[bool] | None = None,
    per_game_gumbel_scale: list[float] | None = None,
    cboards: list | None = None,
    tree: MCTSTree | None = None,
    root_node_ids: list[int] | None = None,
    allowed_root_indices_batch: Sequence[set[int] | None] | None = None,
    allow_candidate_cap_truncation: bool = False,
    allow_terminal_root_shortcuts: bool = True,
    tb_probe=None,
    pre_wdl_logits_tb_probed: bool = False,
    target_batch: int = 0,
    per_board_rounds: bool = False,
    vloss_weight: int = 0,
    vloss_mode: int = 0,
    leaf_cache_entries: int = 0,
    leaf_cache_unidentified: Literal["raise", "off"] = "raise",
    witness_stop_fn: Callable[[], bool] | None = None,
    abandon_fn: Callable[[], bool] | None = None,
    root_stats_out: list[RootSearchStats | None] | None = None,
    value_exact_draw_out: list[bool] | None = None,
    per_game_rng: Sequence[np.random.Generator] | None = None,
    per_game_root_full_width: Sequence[bool] | None = None,
    per_game_target: Sequence[bool] | None = None,
    per_game_root_stats: Sequence[bool] | None = None,
    return_diagnostics: bool = False,
) -> GumbelManyCResult | GumbelManyCDiagnosticsResult:
    """Gumbel root search with MCTSTree C tree + CBoard.

    ``boards`` may be None when ``cboards`` gives the roots: the C path reads
    only the native boards (the UCI search, whose root is a `Position`, hands
    its ``cboard()``; #1831 slice 7).

    Same API as the removed pure-Python ``run_gumbel_root_many`` (restore
    commit 1eb529ca), plus C-path controls that search had no equivalent for:

    A solved root without a move witness receives at most 32 additional child
    terminal/tablebase checks outside the NN node budget. ``witness_stop_fn``
    is polled before each synchronous check; UCI supplies stop and deadline,
    and selfplay supplies its stop callback. Exhaustion raises
    ``SolvedRootWitnessUnavailable`` with completed batch members preserved,
    rather than returning an unproven action as a successful search result.

    ``abandon_fn`` (opt-in; the UCI engine on ``stop`` / ``ponderhit``): polled
    after each NN batch is backed up, while the next batch is pending. A True
    answer abandons the search there -- the pending batch is discarded
    unevaluated and never backed up (`MCTSTree.abandon_gumbel_sims`), so every
    visit in the tree is a completed simulation -- and the result is built
    from the tree as it stands. Sequential halving may be mid-round then, so
    the returned action is the visit leader among the completed simulations,
    visit ties broken by the halving score (`_abandoned_answer`). Sequential
    single-tree path without ``root_full_width`` only: the pipelined
    multi-board path (64+ boards, async evaluator, no caller tree) and the
    full-width prelude raise ``ValueError`` rather than ignore it. None: the
    drain is unchanged.

    When ``tree`` and ``root_node_ids`` reuse an expanded root, its priors,
    visits, evaluations, and solved state are carried into this search. Reuse
    requires the same board *and repetition history*; matching legal moves
    alone is insufficient. Prefer creating reusable roots with
    ``tree.add_root(N, W, board)`` so the tree can check the context. The
    legacy ``tree.add_root(N, W)`` form leaves the root unbound: if such a root
    already has reusable state, passing it here is a caller assertion that the
    root belongs to the supplied board and history. If that cannot be
    guaranteed, omit that root id and let the runner create a fresh root.

    ``per_game_rng``
        One generator per board. When given, board ``i``'s Gumbel noise and
        temperature draw come from ``per_game_rng[i]`` and ``rng`` is not drawn
        from, so a game's draws depend only on its own positions, not on which
        other games share the batch or in what order (the simple_rl collect's
        per-game streams). None keeps the one shared ``rng``.

    ``per_game_root_full_width``
        Which boards run ``cfg.root_full_width``'s round 0. None = every board
        (when the knob is on). Selfplay passes its playout-cap ``is_full`` mask:
        a fast ply is played but stores no policy target, so spending round 0
        on it would defeat the cap. Ignored while the knob is off.

    ``per_game_target`` / ``per_game_root_stats``
        Which boards' improved policy, and which boards' ``root_stats_out``
        entry, the caller reads. None = every board's. Neither changes a
        search, an action, a value or a generator's draws: they only leave
        out what is worked out from the finished tree. A board whose target
        is not wanted has None in the returned policies, so whoever reads it
        all the same fails (an exact root's one-hot answer stays). Refused
        with ``cfg.temperature`` > 0: the action is then drawn from it.

    ``allow_candidate_cap_truncation``
        False by default. The compiled sequential-halving scorer owns a fixed
        ``GSS_MAX_CANDS`` score buffer. If this search realizes more candidates
        than that, refusing is the only generic behavior that does not bank a
        wider ``topk`` while silently ranking only the first compiled-cap
        candidates. True is reserved for callers that explicitly measure and
        report that truncation (the generation-zero ``--all-root-moves`` lane).

        The refusal is ATOMIC OVER THE BATCH: it is decided for every board
        before any of them creates or reuses a root in the caller's ``tree``
        and before any of them draws from ``rng``. A caller that catches the
        ValueError therefore still holds the exact tree and RNG stream it
        passed in, and can retry the same ply with a narrower ``topk``
        without an unrepeatable partial ply behind it.

    ``target_batch``
        Leaves to accumulate before handing a batch to the evaluator. 0 (the
        production default) means ``GSS_GPU_BATCH`` = 1024, which spans several
        sequential-halving reps. 1 flushes once per rep, exactly what the
        Python reference does.

    ``per_board_rounds``
        False (default): the boards share each sequential-halving round, so
        every board waits at a round boundary for the board with the most
        visits per candidate in that round. True: each board scores, halves
        and starts its next round as soon as its own visits are back, so the
        boards share evaluator batches across rounds and a search takes fewer
        of them. Only with ``target_batch=1`` (refused otherwise), where each
        board's visits are evaluated one rep at a time either way. Every
        board's search -- visits, values, improved policy -- is then the search
        it gets alone, and only which boards share a batch and how many batches
        there are (``leaf_batch_counts``) change, provided (a) no board takes a
        transposition donor from another board's subtree, which the in-tree
        twofold rule guarantees and ``any_twofold`` does not when two boards
        hold the same position and history, and (b) the evaluator's answer for
        a row does not depend on its batch-mates, which a GPU evaluator (bf16,
        CUDA-graph buckets) does not promise.

    ``vloss_weight``
        Virtual loss applied to a leaf's path while it awaits evaluation. 0
        (the production default) is bit-identical to the pre-virtual-loss code
        path -- and is the C17 defect: with no penalty a later rep re-walks an
        unchanged tree straight back to a leaf already in the batch and
        back-propagates the same value again. At the production shape that is
        38% of evaluated rows and a 37% deficit in distinct nodes. >0 removes
        the duplication while KEEPING the large cross-rep batches, which is
        what ``target_batch=1`` has to give up (~6x the GPU round trips).
        Flipping the default is data-affecting -- it changes every stored
        policy target -- so it needs its own ledger entry; see
        ``docs/rl_loop_audit.md`` C17.

    ``leaf_cache_entries``
        Capacity of the cross-ply leaf cache (``mcts/leaf_cache.py``,
        ``LeafEvalCache`` in ``_mcts_tree.c``). 0 (default) = off: the C search
        is handed ``(None, 0, 0)`` for the cache's three trailing arguments and
        runs as it did before the cache existed. > 0: leaves whose encoded input
        the same network evaluated in an earlier search (or earlier in this
        one) are answered from the cache, kept per network and bound to its
        identity on every call. Code that changes the weights in place must
        call ``leaf_cache.weights_changed`` between searches (the contract in
        ``mcts/leaf_cache.py``). An evaluator whose network cannot be
        identified is refused, unless ``leaf_cache_unidentified="off"`` asks
        for the search to run without the cache instead (one warning per
        evaluator class). EXECUTION-ONLY: a hit keeps its place in the batch and
        only loses its row, so with an evaluator that gives a row the same
        output in any batch the search is identical with the cache on or off,
        at every ``target_batch``; the evaluator sees fewer rows, and no
        forward at all for a batch the cache answers whole. Refused with
        ``cfg.compute_relations`` (the relations rows are not digested).
    """
  # Fail fast on a stale compiled extension at the shared C-path entry, so EVERY
  # consumer (selfplay/training + eval call this directly, not just UCI) gets a clear
  # rebuild message instead of a cryptic mid-search TypeError from start_gumbel_sims'
  # new c_scale_root/q_visit_exp_root args. Cheap int compare per call.
    _abi = getattr(_mcts_tree_ext, "ABI_VERSION", 0)
    if _abi < _REQUIRED_MCTS_ABI:
        raise RuntimeError(
            f"compiled _mcts_tree ABI_VERSION={_abi} < required {_REQUIRED_MCTS_ABI} "
            "(missing the start_gumbel_sims root-scale args, the audit-W1 "
            "transposition-key fix, history-safe TT evaluation reuse, "
            "batch_process_ply's search_wdl draw-mode args, bound root history or "
            "the ABI-10 dense CBoard cache / Hash footprint API, the ABI-11 "
            "buffer-full flush, or the ABI-12 exact-draw search-WDL flags); "
            "rebuild the C "
            "extension: "
            "python3 scripts/build_production_extensions.py"
        )
    _c_candidate_cap = int(_mcts_tree_ext.GSS_MAX_CANDS)
  # The bf16 encoders are imported under `try` (older builds lacked them);
  # without them the leaf transport would silently downgrade to fp32 inputs.
    if (
        batch_encode_146_bf16 is None
        or batch_encode_146_lc0_root_bf16 is None
        or batch_encode_146_lc0_root_legacy_meta_bf16 is None
    ):
        refuse_fallback(
            "run_gumbel_root_many_c", "batch_encode_146*_bf16",
            "fp32 encoder transport instead of the bf16 compact leaves",
        )

  # Operator surface for the audit-W1/W2 guards. Here rather than in a caller
  # because this is the choke point EVERY C-path consumer goes through —
  # selfplay, training-time eval and UCI all land on this function.
    _report_guard_health()
  # Same choke point, for the semantic that has no guard at all: which root
  # halving rule the LOADED .so implements (see _report_halving_rev).
    _report_halving_rev()
  # Same reasoning, for the OTHER silent-null shape: a GumbelConfig field this
  # path does not implement. Guarding the dispatch boundary rather than each
  # caller's CLI is the point — the CLI is not what chooses the C path, and a
  # caller that grew a python-only knob would otherwise get a clean, wrong,
  # perfectly reproducible measurement.
  #
  # This REPLACED a hand-written `if volatility_search_enabled(cfg): raise`
  # that sat a few lines below. Two guards for one rule is worse than one: the
  # hand-written one named the two fields it knew about, so a THIRD python-only
  # field would have been added to `GumbelConfig` and silently dropped here.
  # `PY_ONLY_GUMBEL_KNOBS` is the named set both this and the dispatchers read.
    assert_c_path_can_run(cfg, where="run_gumbel_root_many_c")
    if type(cast(object, per_board_rounds)) is not bool:
        raise ValueError(f"run_gumbel_root_many_c: per_board_rounds={per_board_rounds!r} is not a bool")
    if per_board_rounds and int(target_batch) != 1:
        raise ValueError(
            "run_gumbel_root_many_c: per_board_rounds needs target_batch=1, got "
            f"{target_batch!r}. A board's rounds advance after every evaluated rep, "
            "so a larger batch would be accepted and then not honoured."
        )
    if cfg.interior_raw_value and not cfg.full_tree:
        raise ValueError(
            "run_gumbel_root_many_c: interior_raw_value acts on the Gumbel descent "
            "only, and a false full_tree descends by PUCT, which never reads it. "
            "Turn one of the two off."
        )
    if int(vloss_mode) == VLOSS_MODE_VIRTUAL_MEAN:
        # `tree_gumbel_select_child` (_mcts_tree.c:2941-2944) mirrors
        # `tree_select_child`'s VIRTUAL_MEAN accounting for the CHILD term and
        # NOT for the PARENT term: there is no VIRTUAL_MEAN branch on
        # parent_N/parent_W, so parent_Q -- which is the FPU for every
        # unvisited child and the weighted_q fallback -- still carries exactly
        # the parallel-PUCT pessimism VIRTUAL_MEAN exists to remove. No caller
        # passes vloss_mode=1 to the Gumbel path today (play-path audit
        # 2026-08-03, F4), so this refuses the trap instead of silently
        # running a half-mirrored descent for whoever wires the knob through.
        # Lift it in the same commit that adds the C parent branch.
        raise ValueError(
            "vloss_mode=VLOSS_MODE_VIRTUAL_MEAN (1) is not implemented for the "
            "Gumbel descent: tree_gumbel_select_child mirrors tree_select_child's "
            "VIRTUAL_MEAN accounting for the child term only, leaving parent_Q "
            "(the FPU for unvisited children) with legacy virtual-loss pessimism "
            "(play-path audit 2026-08-03, F4). Use vloss_mode=0 until the C "
            "parent branch is mirrored."
        )
    if type(leaf_cache_entries) is not int or leaf_cache_entries < 0:
        raise ValueError(f"leaf_cache_entries must be a non-negative integer, got {leaf_cache_entries!r}")
    if leaf_cache_entries and cfg.compute_relations:
        raise ValueError(
            "run_gumbel_root_many_c: the leaf cache digests the encoded rows only, not the relations rows "
            "compute_relations sends beside them; turn one of the two off"
        )

    if leaf_cache_unidentified not in ("raise", "off"):  # untyped callers
        raise ValueError(f"leaf_cache_unidentified must be 'raise' or 'off', got {leaf_cache_unidentified!r}")  # pyright: ignore[reportUnreachable]
    _use_leaf_cache = bool(leaf_cache_entries)

    def _leaf_cache_args(transport: str) -> _LeafCacheArgs | None:
        # Read on EVERY call: the token binds this search's results to the
        # network the evaluator runs NOW (see mcts/leaf_cache.py).
        nonlocal _use_leaf_cache
        if not _use_leaf_cache:
            return None
        try:
            return _leaf_cache.start_args(
                eval_impl, capacity=leaf_cache_entries, policy_temp=float(getattr(cfg, "policy_temp", 1.0)),
                transport=transport, tb_probe=tb_probe,
            )
        except _leaf_cache.UnidentifiableNetwork:
            if leaf_cache_unidentified == "raise":
                raise
            # The engine's choice: a search without the cache beats a failed move.
            _use_leaf_cache = False
            _warn_leaf_cache_unidentified(eval_impl)
            return None
    _t_init = 0.0
    _t_prepare = 0.0
    _t_gpu = 0.0
    _t_finish = 0.0
    _t_score = 0.0
    _t_policy = 0.0
    _t_python_glue = 0.0
    _n_gpu_calls = 0
    _n_gpu_positions = 0
    # The C searches' own leaf-batch counts (leaf_batch_counts), and how many
    # C searches were drained to collect them.
    _c_leaf_batches = 0
    _c_searches = 0
    _t_func_start = _time.perf_counter()

    if boards is None and cboards is None:
        raise ValueError("run_gumbel_root_many_c needs boards or cboards")
    n_boards = len(boards) if boards is not None else len(cboards or ())
    if per_game_rng is not None and len(per_game_rng) != n_boards:
        raise ValueError(f"per_game_rng has {len(per_game_rng)} generators for {n_boards} boards")
    if per_game_root_full_width is not None and len(per_game_root_full_width) != n_boards:
        raise ValueError(f"per_game_root_full_width has {len(per_game_root_full_width)} entries for {n_boards} boards")
    for _name, _mask in (("per_game_target", per_game_target), ("per_game_root_stats", per_game_root_stats)):
        if _mask is not None and len(_mask) != n_boards:
            raise ValueError(f"{_name} has {len(_mask)} entries for {n_boards} boards")
    if per_game_target is not None and float(cfg.temperature) > 0.0:
        raise ValueError("per_game_target: at a temperature above 0 the action is drawn from the improved policy")
    if root_stats_out is not None:
        # Opt-in observation only: filled per board below, never read back.
        # A board whose result did not come from the ordinary completed-Q
        # arithmetic (terminal shortcut, solved root, unresolved witness)
        # keeps None, so no caller can mistake a one-hot proof for a search.
        root_stats_out[:] = [None] * n_boards
    if value_exact_draw_out is not None:
        # Opt-in observation (#1777): True where the returned value is a PROVEN
        # draw -- the root is solved as a draw, the value is a solved-draw
        # child's exact 0 (a repetition, a tablebase draw, a stalemate), or the
        # pruned-draw fallback played an on-board draw. Filled after step 4.
        value_exact_draw_out[:] = [False] * n_boards
    _pruned_draw_played: set[int] = set()
    # The move whose child supplied each returned value (-1: the value is the
    # root's own). The draw flag must describe the VALUE, and with runner
    # temperature > 0 the returned action is sampled, not the survivor.
    _value_action: dict[int, int] = {}
    start_visits_by_board = [0] * n_boards
    prelude_visits = [0] * n_boards
    if n_boards == 0:
        out_empty = ([], [], [], [], (tree if tree is not None else MCTSTree()), [])
        if return_diagnostics:
            return (*out_empty, [])
        return out_empty

    sim_budget = max(1, int(cfg.simulations))
    _, batch_encode_bf16 = _batch_encoders(cfg.input_history_encoding)

    eval_impl = evaluator
    if eval_impl is None:
        if model is None:
            raise ValueError("run_gumbel_root_many_c requires model or evaluator")
        eval_impl = LocalModelEvaluator(model, device=device)

  # -- 1. Batch root evaluation ------------------------------------------
    root_cboards = cboards if cboards is not None else [CBoard.from_board(b) for b in boards or ()]

  # The net's input form: planes, or packed rows that it unpacks itself (encoding/packed_row.py).
    _packed = takes_packed_rows(eval_impl)
    if _packed:
        check_packed_input(cfg.input_history_encoding, cfg.input_extra_features, where="run_gumbel_root_many_c")
        if cfg.compute_relations:
            raise ValueError("run_gumbel_root_many_c: a net that takes packed rows has no relations input")

    _has_async = hasattr(eval_impl, 'evaluate_encoded_async')
    _has_legal_bf16 = (
        hasattr(eval_impl, "evaluate_legal_bf16")
        and bool(getattr(eval_impl, "supports_legal_bf16", True))
    )
    _has_input_bf16 = (
        batch_encode_bf16 is not None
        and bool(getattr(eval_impl, "supports_input_bf16_bits", False))
    )
  # An evaluator that can take compact-legal bf16 leaves, on a tree that lacks
  # the C methods for them, used to fall back to dense fp32 leaves below with
  # no message (hasattr guards at the leaf loop). The evaluator lacking the
  # transport is legitimate and still runs fp32; the TREE lacking it is a stale
  # build and is refused.
  # Same instance-level probe as the leaf loop (wrappers forward attributes).
    _tree_probe: object = tree if tree is not None else MCTSTree
    if _has_legal_bf16 and not cfg.compute_relations:
        _missing_tree = [
            f"MCTSTree.{name}" for name in (
                "get_pending_legal_indices", "continue_gumbel_sims_legal_bf16",
            ) if not hasattr(_tree_probe, name)
        ]
        if _missing_tree:
            refuse_fallback(
                "run_gumbel_root_many_c", _missing_tree,
                "dense fp32 leaves for a compact-legal bf16 evaluator",
            )
  # All async-capable evaluators conform to the protocol; _has_async is the runtime check.
    _async_eval = cast("AsyncBatchEvaluator", eval_impl)
    _use_pipeline = _has_async and n_boards >= 64 and not cfg.compute_relations  # relations ride the single-loop fallback path
  # The pipeline builds its OWN ephemeral sub-trees, ignores the caller's
  # `tree`/`root_node_ids` entirely and returns root ids [-1]*n_boards, so a
  # caller that asked for a persistent tree silently lost every root for the
  # ply -- and lost it as a function of BATCH SIZE, so crossing 64 boards
  # turned tree reuse off with no signal (play-path audit 2026-08-03, F5).
  # A caller passing `tree` is asking for tree carry, which is a search-shape
  # property; the pipeline is a throughput optimisation. Honour the contract
  # and drop the optimisation, loudly, rather than discarding the argument.
  # Production distributed selfplay never reaches this: SlotInferenceClient has
  # no `evaluate_encoded_async`, so `_has_async` is False there.
    if _use_pipeline and tree is not None:
        if not _PIPELINE_TREE_WARNED:
            _log.warning(
                "gumbel_c: disabling the 2-group eval pipeline for this call because a "
                "persistent tree was supplied (n_boards=%d >= 64). The pipeline builds "
                "ephemeral sub-trees and would discard the caller's tree/root_node_ids "
                "(play-path audit 2026-08-03, F5). Pass tree=None to opt back into the "
                "pipeline and accept cold roots every ply.",
                n_boards,
            )
            _mark_pipeline_tree_warned()
        _use_pipeline = False
  # The full-width round 0 runs on the single shared tree before the halving
  # call (see `_full_width_round0`); the pipeline's ephemeral sub-trees have no
  # such step, so the knob takes the sequential path.
    if _use_pipeline and bool(cfg.root_full_width):
        if not _PIPELINE_FULL_WIDTH_WARNED:
            _log.warning(
                "gumbel_c: disabling the 2-group eval pipeline for this call because "
                "root_full_width is on (n_boards=%d >= 64). Round 0 runs on the single "
                "shared tree; the pipeline's ephemeral sub-trees have no such step and "
                "would silently search the plain topk root.",
                n_boards,
            )
            _mark_pipeline_full_width_warned()
        _use_pipeline = False
  # Refuse before any evaluation: the pipeline's drain has no abandon point.
    if _use_pipeline and abandon_fn is not None:
        raise ValueError("run_gumbel_root_many_c: abandon_fn is supported on the single-tree "
                         "path only, not the pipelined multi-board path")
  # The full-width prelude runs as several native searches, each finishing in
  # one batch, so a stop between its phases would need its own handling (and
  # an answer rule for a search that never started halving). UCI never sets
  # root_full_width; refuse the combination rather than half-support it.
    if abandon_fn is not None and (
        bool(cfg.root_full_width)
        or (per_game_root_full_width is not None and any(bool(x) for x in per_game_root_full_width))
    ):
        raise ValueError("run_gumbel_root_many_c: abandon_fn is not supported with root_full_width")

  # Zero-copy path: when the evaluator exposes get_input_buffer + evaluate_inplace_async
  # (DirectGPUEvaluator with n_slots>=needed), we route the C tree walks to write
  # encodes directly into pinned host memory. This eliminates one numpy memcpy per
  # rep AND lets H2D DMA start immediately when the C walk returns. Pipelined mode
  # also requires 2 slots so submit(g=0)+submit(g=1) don't share output buffers
  # (otherwise the next async submit overwrites pol/wdl before C reads them, forcing
  # a defensive .numpy().copy()).
    _slots_needed = 2 if _use_pipeline else 1
  # supports_inplace_api (not hasattr): dispatcher wrappers forward the
  # slot methods unconditionally, so hasattr lies when the wrapped inner
  # (e.g. MultiGPUDispatcher) has no slot API.
    _inplace = (
        supports_inplace_api(eval_impl)
        and getattr(eval_impl, "n_slots", 1) >= _slots_needed
    )

    def _root_legal_indices_for_eval(i: int) -> np.ndarray:
        legal_idx = root_cboards[i].legal_move_indices()
        if allowed_root_indices_batch is not None:
            allowed_root_indices = allowed_root_indices_batch[i]
            if allowed_root_indices is not None:
                if allowed_root_indices:
                    allowed_arr = np.fromiter(allowed_root_indices, dtype=np.int32)
                    legal_idx = legal_idx[np.isin(legal_idx, allowed_arr)]
                else:
                    legal_idx = legal_idx[:0]
        return legal_idx

    # Broker clients already support compact BF16 legal-policy transport for
    # leaves. Roots know their legal indices before the model call too, so an
    # evaluator can explicitly opt in and avoid returning all POLICY_SIZE
    # float32 logits. Direct/local evaluators keep their zero-copy dense path.
    _use_compact_root = (
        bool(getattr(eval_impl, "supports_compact_root_policy", False))
        and pre_pol_logits is None
        and pre_wdl_logits is None
        and _has_legal_bf16
        and _has_input_bf16
        and not _inplace
        and not cfg.compute_relations
        and not policy_temp_active(float(getattr(cfg, "policy_temp", 1.0)))
    )
    _root_eval_legal = (
        [_root_legal_indices_for_eval(i) for i in range(n_boards)]
        if _use_compact_root else None
    )
    _root_compact_logits: list[np.ndarray] | None = None
    pol_logits_batch: np.ndarray | None = None

    if pre_pol_logits is not None and pre_wdl_logits is not None:
        # Raw assignment only — the unconditional _policy_logits_to_full below
        # converts to full + applies policy_temp once for every path. Applying it
        # here too would divide cached root logits by policy_temp TWICE (T^2).
        pol_logits_batch = np.asarray(pre_pol_logits, dtype=np.float32)
        wdl_logits_batch = np.asarray(pre_wdl_logits, dtype=np.float32)
    elif _inplace:
        batch_enc, batch_enc_bf16 = _batch_encoders(cfg.input_history_encoding)
        if _has_input_bf16 and hasattr(eval_impl, "get_input_buffer_bf16_bits"):
            assert batch_enc_bf16 is not None
            root_buf = eval_impl.get_input_buffer_bf16_bits(n_boards, slot=0)  # pyright: ignore[reportAttributeAccessIssue]
            check_encode_buffer_planes(
                root_buf, cfg.input_extra_features,
                where="run_gumbel_many_c root inplace bf16",
            )
            batch_enc_bf16(root_cboards, root_buf)
        else:
            root_buf = eval_impl.get_input_buffer(n_boards, slot=0)  # pyright: ignore[reportAttributeAccessIssue]
            _check_row_buffer(root_buf, cfg, packed=_packed, where="run_gumbel_many_c root inplace")
            (batch_encode_packed if _packed else batch_enc)(root_cboards, root_buf)
        if cfg.compute_relations:
            _root_rel = np.empty((n_boards, 5, 64, 64), dtype=np.uint8)
            batch_compute_relations(root_cboards, _root_rel)
            pol_t, wdl_t, event = eval_impl.evaluate_inplace_async(n_boards, slot=0, relations=_root_rel)  # pyright: ignore[reportAttributeAccessIssue]
        else:
            pol_t, wdl_t, event = eval_impl.evaluate_inplace_async(n_boards, slot=0)  # pyright: ignore[reportAttributeAccessIssue]
        if event is not None:
            event.synchronize()
        pol_logits_batch = pol_t.numpy()
        wdl_logits_batch = wdl_t.numpy()
    else:
        batch_enc, batch_enc_bf16 = _batch_encoders(cfg.input_history_encoding)
        _bf16_roots = _has_input_bf16 and hasattr(eval_impl, "evaluate_encoded")
        xs = _row_buffer(n_boards, cfg, bf16=_bf16_roots, packed=_packed)
        if _packed:
            batch_encode_packed(root_cboards, xs)
        elif _bf16_roots:
            assert batch_enc_bf16 is not None
            batch_enc_bf16(root_cboards, xs)
        else:
            batch_enc(root_cboards, xs)
        root_rel = None
        if cfg.compute_relations:
            root_rel = np.empty((n_boards, 5, 64, 64), dtype=np.uint8)
            batch_compute_relations(root_cboards, root_rel)
        if _use_compact_root:
            assert _root_eval_legal is not None
            legal_counts = np.fromiter(
                (len(legal) for legal in _root_eval_legal),
                dtype=np.int32,
                count=n_boards,
            )
            legal_flat = np.concatenate(_root_eval_legal).astype(np.int32, copy=False)
            compact_bits, wdl_logits_batch = eval_impl.evaluate_legal_bf16(  # pyright: ignore[reportAttributeAccessIssue]
                xs, legal_flat, legal_counts,
            )
            compact_logits = (
                torch.from_numpy(np.asarray(compact_bits, dtype=np.uint16))
                .view(torch.bfloat16)
                .float()
                .numpy()
            )
            split_at = np.cumsum(legal_counts, dtype=np.int64)[:-1]
            _root_compact_logits = list(np.split(compact_logits, split_at))
        elif _has_async:
            pol_t, wdl_t, event = (
                _async_eval.evaluate_encoded_async(xs, relations=root_rel)
                if root_rel is not None else _async_eval.evaluate_encoded_async(xs)
            )
            if event is not None:
                event.synchronize()
            pol_logits_batch = pol_t.numpy()
            wdl_logits_batch = wdl_t.numpy()
        else:
            pol_logits_batch, wdl_logits_batch = (
                eval_impl.evaluate_encoded(xs, relations=root_rel)
                if root_rel is not None else eval_impl.evaluate_encoded(xs)
            )
    if _root_compact_logits is None:
        assert pol_logits_batch is not None
        pol_logits_batch = _policy_logits_to_full(pol_logits_batch, cfg=cfg)

  # Override root wdl_logits before root_qs is derived (root_qs seeds FPU
  # and the values_out initial pass). UCI may pass cached logits that already
  # include this override; selfplay passes raw batched model logits.
    if tb_probe is not None and not pre_wdl_logits_tb_probed:
        tb_probe.apply(root_cboards, wdl_logits_batch)

    root_qs = [_wdl_to_q(wdl_logits_batch[i]) for i in range(n_boards)]

  # -- 2. Init C tree + roots --------------------------------------------
    _own_tree = tree is None
    if _own_tree:
        tree = MCTSTree()
    _rep_code = repetition_rule_code(cfg.repetition_draw)
    _in_tree_rule = _rep_code == REPETITION_DRAW_RULES[REPETITION_DRAW_IN_TREE_TWOFOLD]
    if not _own_tree and root_node_ids is not None and tree.get_repetition_rule() != _rep_code:
        # The carried tree was searched under the OTHER repetition rule (#1581):
        # its expanded nodes were terminal-tested under that rule and are never
        # re-tested on descent, so reusing them would search stale draw scores.
        # Rebuild instead of reusing.
        tree.reset()
        root_node_ids = None
    _apply_repetition_rule(tree, _rep_code)

    probs_out: list[np.ndarray | None] = [None] * n_boards
    actions_out: list[int | None] = [None] * n_boards
    values_out: list[float] = list(root_qs)

    root_ids: list[int] = [-1] * n_boards  # node IDs in C tree
    root_legal: list[np.ndarray | None] = [None] * n_boards
    root_search_legal: list[np.ndarray | None] = [None] * n_boards
    root_pri: list[np.ndarray | None] = [None] * n_boards
    candidates_per_board: list[list[int] | None] = [None] * n_boards
    remaining_per_board: list[list[int] | None] = [None] * n_boards
    budget_remaining: list[int]
    if per_game_simulations is not None:
        budget_remaining = [max(1, int(s)) for s in per_game_simulations]
    else:
        budget_remaining = [sim_budget] * n_boards
    gumbels_per_board: list[np.ndarray | None] = [None] * n_boards

    _full_tree = bool(cfg.full_tree)
    _c_puct = float(cfg.c_puct)
    _fpu_reduction = float(cfg.fpu_reduction)
    _c_visit = float(cfg.c_visit)
    _c_scale = float(cfg.c_scale)

    _t0 = _time.perf_counter()
  # -- 2a. Root PREP pass: legal set, terminal shortcuts, priors and the
  # realized candidate width. Deliberately side-effect free with respect to the
  # two things a caller can observe across boards -- it never touches the
  # caller's persistent `tree` and never draws from `rng`. Splitting it out of
  # the mutating pass is what makes the compiled-cap refusal below atomic over
  # the WHOLE batch: raising from inside a single fused loop would already have
  # created/reused roots and consumed Gumbel draws for every earlier board, so
  # a refusal on board 1 left board 0's mutations behind.
  #
  # The prep pass runs `immediate_terminal_cboard_policy_or_draws` -- the only
  # non-trivial cost here -- exactly ONCE per board, same as before the split;
  # the mutating pass consumes `_root_preps` and recomputes nothing.
    _root_preps: list[_RootPrep | None] = [None] * n_boards
    root_pruned_draws: list[list[int]] = [[] for _ in range(n_boards)]
    for i in range(n_boards):
        root_cb = root_cboards[i]
        legal_idx = (
            _root_eval_legal[i]
            if _root_eval_legal is not None else _root_legal_indices_for_eval(i)
        )
        compact_ll = (
            _root_compact_logits[i]
            if _root_compact_logits is not None else None
        )

        if root_cb.is_game_over():
            probs_out[i], actions_out[i], values_out[i], root_pri[i] = (
                _zero_root_output(float(root_cb.terminal_value()))
            )
            root_qs[i] = values_out[i]
            continue

        if legal_idx.size == 0:
            probs_out[i], actions_out[i], values_out[i], root_pri[i] = (
                _zero_root_output(float(root_qs[i]))
            )
            continue

        root_legal[i] = legal_idx

        terminal_mate = None
        terminal_draws: set[int] = set()
        if allow_terminal_root_shortcuts:
  # Draw terminals are only consumed to prune them from a *winning* root
  # (the block below). Skip the draw scan otherwise so non-winning roots
  # don't pay for the reply-claim work whose result we'd discard. Mate is
  # always detected.
            want_draws = float(root_qs[i]) > 0.0 and legal_idx.size > 1
            terminal_mate, terminal_draws = immediate_terminal_cboard_policy_or_draws(
                root_cb, legal_idx, detect_draws=want_draws,
            )

        if float(root_qs[i]) > 0.0 and legal_idx.size > 1 and terminal_draws:
            draw_arr = np.fromiter(terminal_draws, dtype=np.int32)
            keep = ~np.isin(legal_idx, draw_arr)
            # Prune only while at least two moves survive. A single survivor
            # is not a forced move: the one-move shortcut below would return
            # it with zero simulations even when it loses and the pruned move
            # draws. Leaving the draws in makes this an ordinary unpruned root
            # (exactly what a root with root_q <= 0 searches), where each draw
            # competes on its exact terminal value 0.
            if np.count_nonzero(keep) > 1:
                # Remember the pruned moves that END the game drawn on the
                # board (not mere reply-claims) for the post-search check in
                # section 4: if every searched move comes back below 0, the
                # premise of the prune (root_q > 0) was wrong and the draw is
                # played instead.
                root_pruned_draws[i] = forced_draw_actions_cboard(
                    root_cb, legal_idx[~keep].tolist(),
                )
                legal_idx = legal_idx[keep]
                if compact_ll is not None:
                    compact_ll = compact_ll[keep]
        root_search_legal[i] = legal_idx

  # Softmax priors
        ll = (
            compact_ll.astype(np.float64)
            if compact_ll is not None
            else cast(np.ndarray, pol_logits_batch)[i][legal_idx].astype(np.float64)
        )
        ll -= ll.max()
        e = np.exp(ll)
        s = float(e.sum())
        priors = (e / s) if s > 0 else np.full_like(e, 1.0 / e.size)

        pri = np.zeros(POLICY_SIZE, dtype=np.float64)
        pri[legal_idx] = priors
        root_pri[i] = pri

  # Realized candidate width. 0 marks a board that never reaches candidate
  # selection: the mutating pass short-circuits on `terminal_mate` and on a
  # single searched legal move before any halving candidate exists, so the
  # compiled cap cannot bind on those boards.
        _realized_m = (
            _realized_candidate_width(
                budget_remaining[i], cfg.topk, int(legal_idx.size),
            )
            if terminal_mate is None and legal_idx.size > 1
            else 0
        )
        _root_preps[i] = _RootPrep(
            legal_idx=legal_idx,
            priors=priors,
            pri=pri,
            terminal_mate=terminal_mate,
            m=_realized_m,
        )

  # -- 2b. Compiled-cap gate, over the WHOLE batch, BEFORE the mutating pass.
  # `budget_remaining` is built once above and only read afterwards, and the
  # prep pass took no per-board decision that a later board could change, so
  # every width here is the width that board will actually search.
    if not allow_candidate_cap_truncation:
        for i, _prep in enumerate(_root_preps):
            if _prep is not None and _prep.m > _c_candidate_cap:
                raise _candidate_cap_refusal(i, _prep.m, _c_candidate_cap)

  # -- 2c. Root MUTATING pass: persistent-tree root reuse/creation and the
  # Gumbel draws, i.e. everything the refusal above must not have done yet.
  # It consumes `_root_preps` and recomputes nothing from it.
    for i in range(n_boards):
        _prep = _root_preps[i]
        if _prep is None:
            continue
        legal_idx = _prep.legal_idx
        priors = _prep.priors
        pri = _prep.pri
        terminal_mate = _prep.terminal_mate
        m = _prep.m

  # Reuse existing root from persistent tree, or create new one.
  # Skip when pipelining — pipeline creates its own sub-trees.
        if not _use_pipeline:
            _reused = False
            if root_node_ids is not None and root_node_ids[i] >= 0:
                rid = root_node_ids[i]
                # The support check runs on EVERY reuse, including selfplay
                # (audit W2). It used to be short-circuited by
                # `allowed_root_indices_batch is None`, which selfplay always
                # is — so the only path that carries a tree across plies was
                # the only path the check never ran on. A reused root whose
                # child set is missing an action we are about to search makes
                # tree_gumbel_collect_leaf bail at depth 1 (`child_id < 0`),
                # silently spending the whole simulation on the root.
                #
                # It demands EQUALITY, not coverage: `legal_idx` above may have
                # been NARROWED below the previous ply's expansion, by the
                # winning-root terminal-draw prune a few lines up or by
                # `allowed_root_indices_batch`. A carried root still holding the
                # excluded children feeds their visits and Q into the C halving
                # scorer's max_visit / mixed_value / min-max normalisation, so a
                # move this search says does not exist still decides which of the
                # moves that DO exist survives. See
                # _classify_expanded_root_support. Either rejection falls through
                # to the fresh-root build below, which expands exactly
                # `legal_idx` — the Python reference's semantic for a narrowed
                # root — but they are counted apart: MISSING is the alarm, and
                # NARROWED is routine and fires on ordinary winning-root plies.
                # Equal legal actions do not establish evaluation/search
                # identity: history affects input planes, repetition terminals
                # and already-propagated solved state. Keep the old subtree
                # intact and allocate a fresh root when that context changes.
                if (
                    tree.is_expanded(rid)
                    # Under the in-tree rule the absolute ply must match too:
                    # the subtree's cached boards carry the OLD numbering.
                    and tree.root_context_matches(rid, root_cboards[i], _in_tree_rule)
                ):
                    _support = _classify_expanded_root_support(tree, rid, legal_idx)
                    if _support == _ROOT_SUPPORT_EQUAL:
                        root_ids[i] = rid
                        _reused = True
                        # In-tree twofold rule (#1581): the carried subtree's
                        # twofold DRAW marks were computed against the OLD
                        # root. Revert the ones whose earlier occurrence is now
                        # pre-root, before anything below reads solved state.
                        if _in_tree_rule:
                            _invalidate_carried_repetition_draws(tree, rid, root_cboards[i])
                    elif _support == _ROOT_SUPPORT_MISSING_ACTION:
                        _warn_root_coverage_miss()
                    else:
                        _warn_root_support_narrowed()

            if not _reused:
                rid = tree.add_root(1, float(root_qs[i]), root_cboards[i])
                root_ids[i] = rid
                tree.expand(rid, legal_idx.astype(np.int32), priors)
            elif root_stats_out is not None:
                start_visits_by_board[i] = int(np.asarray(tree.get_children_visits(root_ids[i])[1]).sum())

        if terminal_mate is not None:
            probs_out[i], actions_out[i], values_out[i] = terminal_mate
            root_qs[i] = values_out[i]
            continue

        if legal_idx.size == 1:
            a0 = int(legal_idx[0])
            p = np.zeros((POLICY_SIZE,), dtype=np.float32)
            p[a0] = 1.0
            probs_out[i] = p
            actions_out[i] = a0
            if not _use_pipeline:
                solved = tree.get_solved_status(root_ids[i])
                if solved != 0:
                    values_out[i] = tree.node_q(root_ids[i])
            continue

  # Defense in depth. 2b already refused the whole batch on this condition, so
  # this cannot fire on the generic path -- it stays because it is the last
  # statement before a candidate set reaches the C scorer's fixed-size buffer,
  # and it reads the SAME `_prep.m` 2b checked.
        if m > _c_candidate_cap and not allow_candidate_cap_truncation:
            raise _candidate_cap_refusal(i, m, _c_candidate_cap)

  # Gumbel noise -> select top-m
        log_pri = np.log(np.maximum(pri[legal_idx], 1e-12))
        _noise_this = per_game_add_noise[i] if per_game_add_noise is not None else cfg.add_noise
        _gumbel_scale = (
            float(per_game_gumbel_scale[i])
            if per_game_gumbel_scale is not None
            else float(cfg.gumbel_scale)
        ) if _noise_this else 0.0
        g = (
            _gumbel_scale * _gumbel(rng if per_game_rng is None else per_game_rng[i], legal_idx.size)
            if _gumbel_scale > 0.0
            else np.zeros(legal_idx.size, dtype=np.float64)
        )
        score: np.ndarray = g + log_pri

        kth = min(m - 1, int(score.size) - 1)
        top_idx = np.argpartition(-score, kth)[:m]
        cands = legal_idx[top_idx].astype(int).tolist()

        candidates_per_board[i] = list(cands)
        remaining_per_board[i] = list(cands)
  # Store gumbel values indexed by legal_idx for scoring
        g_full = np.zeros(POLICY_SIZE, dtype=np.float64)
        g_full[legal_idx] = g
        gumbels_per_board[i] = g_full

    _t_init = _time.perf_counter() - _t0
  # -- 3. Sequential halving with C tree ---------------------------------

  # Floor at 256 so single-game UCI (n_boards=1) gets a usefully-sized GPU
  # batch. _enc_buf is this doubled, so it gives a 512-slot buffer minimum
  # (~19 MB). Without the floor, 1 board × topk=32 caps at 64 slots and
  # gss_step flushes the halving round across 4-5 tiny GPU calls.
    _single_leaf_rows = leaf_buffer_rows(n_boards, topk=cfg.topk, pipelined=False)
    _BUCKETS = _COMPILED_BATCH_BUCKETS

  # ---- Pipelined simulation: split games into 2 groups ----------------
  # While GPU evaluates group A's leaves, C does tree walks for group B,
  # and vice versa.  CPU (C tree walks) and GPU overlap on separate hardware.

    def _pad_for_bucket(nl, buf_len):
        for _b in _BUCKETS:
            if _b >= nl:
                return min(_b, buf_len)
        return min(nl, buf_len)

    _abandoned = False  # set by the sequential `_drain_single` when ``abandon_fn`` fires
    if _use_pipeline:
        mid = n_boards // 2
        _grp = [list(range(mid)), list(range(mid, n_boards))]
        _trees = [MCTSTree(), MCTSTree()]
        for _t in _trees:
            _apply_repetition_rule(_t, _rep_code)
        _leaf_cap = leaf_buffer_rows(n_boards, topk=cfg.topk, pipelined=True)
        if _inplace:
  # Pinned-host views: C writes encodes directly here, eval reads from the
  # same memory (no memcpy on submit). Two slots so g=0 / g=1 outputs don't
  # collide.
            _max_batch = getattr(eval_impl, "_max_batch", _leaf_cap)
            _leaf_cap = min(_leaf_cap, _max_batch)
            _enc_bufs = [
                eval_impl.get_input_buffer(_leaf_cap, slot=g)  # pyright: ignore[reportAttributeAccessIssue]
                for g in range(2)
            ]
            for _buf in _enc_bufs:
                _check_row_buffer(_buf, cfg, packed=_packed, where="run_gumbel_many_c split leaf inplace")
        else:
            _enc_bufs = [_row_buffer(_leaf_cap, cfg, bf16=_has_input_bf16, packed=_packed) for _ in range(2)]

  # Create fresh root nodes in each sub-tree and build local root_ids
        _sub_root_ids: list[list[int]] = [[], []]
        for g in range(2):
            for i in _grp[g]:
                _pri_i = root_pri[i]
                _legal_i = root_search_legal[i]
                if _pri_i is None or _legal_i is None:
                    _sub_root_ids[g].append(-1)
                    continue
                priors = _pri_i[_legal_i].astype(np.float64)
                rid = _trees[g].add_root(1, float(root_qs[i]))
                _trees[g].expand(rid, _legal_i.astype(np.int32), priors)
                _sub_root_ids[g].append(rid)

  # Start both groups
        _n_leaves: list[int | None] = [None, None]
        _pipe_leaf_args = _leaf_cache_args("dense")
        _tp0 = _time.perf_counter()
        for g in range(2):
            idx = _grp[g]
            ng = len(idx)
            if ng == 0:
                continue
            _cb_g = [root_cboards[i] for i in idx]
            _rid_g = np.array(_sub_root_ids[g], dtype=np.int32)
  # idx slots were populated in the init loop above, so items are non-None.
            _rem_g = cast("list[list[int]]", [remaining_per_board[i] for i in idx])
            _gum_g = cast("list[np.ndarray]", [gumbels_per_board[i] for i in idx])
            _pri_g = cast("list[np.ndarray]", [root_pri[i] for i in idx])
            _bud_g = np.array([budget_remaining[i] for i in idx], dtype=np.int32)
            _rqs_g = np.array([root_qs[i] for i in idx], dtype=np.float64)

            _n_leaves[g] = _trees[g].start_gumbel_sims(
                _cb_g, _rid_g, _rem_g, _gum_g, _pri_g, _bud_g, _rqs_g,
                _c_scale, _c_visit, _c_puct, _fpu_reduction, _full_tree,
                cast(_EncodeBuffer, _enc_bufs[g]),
              # Shared with the sequential site below; see the helper's note --
              # a spy tree cannot reach THIS call (passing `tree` disables the
              # pipeline), so the trailing args are built once.
              # `rel_buf=None`: the pipeline is gated off when
              # `cfg.compute_relations` is set.
                *_start_gumbel_trailing_args(
                    cfg=cfg, vloss_weight=vloss_weight, target_batch=target_batch,
                    vloss_mode=vloss_mode, rel_buf=None,
                    per_board_rounds=per_board_rounds, leaf_cache=_pipe_leaf_args,
                ),
            )
        _t_prepare += _time.perf_counter() - _tp0

  # Pipeline loop --------------------------------------------------
  # Each group independently cycles: GPU eval → C tree walks → GPU eval → ...
  # We overlap GPU(A) with C(B) by launching async GPU for one group,
  # then doing continue_gumbel_sims for the other.

        _pending_receipt = None

        def _drain_sequential(g):
            """Drain remaining simulation for group g without pipelining."""
            nonlocal _t_gpu, _t_prepare, _n_gpu_calls, _n_gpu_positions, _pending_receipt
            while _n_leaves[g] is not None:
                nl = int(_n_leaves[g])
                padded = _pad_for_bucket(nl, len(_enc_bufs[g]))
                _zero_pad_rows(_enc_bufs[g], nl, padded)
                _record_batch_dup(_enc_bufs[g], nl, padded)
                _live = forward_live_rows_kwargs(eval_impl, nl)
                _tg0 = _time.perf_counter()
                if _inplace:
                    _pending_receipt = eval_impl.evaluate_inplace_async(padded, slot=g, **_live)  # pyright: ignore[reportAttributeAccessIssue]
                else:
                    _pending_receipt = _async_eval.evaluate_encoded_async(_enc_bufs[g][:padded], **_live)
                pol_t, wdl_t, ev = _pending_receipt
                if ev is not None:
                    ev.synchronize()
                _pending_receipt = None
                _t_gpu += _time.perf_counter() - _tg0
                _n_gpu_calls += 1
                _n_gpu_positions += nl
                _tp0 = _time.perf_counter()
                _wdl_slice = wdl_t[:nl].numpy()
                _tb_override(_trees[g], tb_probe, _wdl_slice)
                _n_leaves[g] = _trees[g].continue_gumbel_sims(
                    _policy_logits_to_full(pol_t[:nl].numpy(), cfg=cfg),
                    _wdl_slice,
                )
                _t_prepare += _time.perf_counter() - _tp0

  # Main pipelined loop: GPU(g) overlaps with C tree walks(other).
  # The first iteration runs asymmetrically (no pending group 1 results
  # yet), then settles into a steady-state pattern:
  #   1. Submit GPU(0) async
  #   2. C tree walks for group 1 using previous GPU(1) results
  #   3. Sync GPU(0), copy results out of pinned buffers
  #   4. Submit GPU(1) async
  #   5. C tree walks for group 0 using copied GPU(0) results
  #   6. Sync GPU(1), copy results → _pending_g1 for next iteration
  #
  # We copy results from pinned buffers immediately after sync because
  # the next evaluate_encoded_async reuses the same _pinned_pol /
  # _pinned_wdl buffers, invalidating any views.
        _pending_g1 = None  # (pol_np, wdl_np) — synced + copied numpy

        _max_iters = n_boards * max(*budget_remaining, 1) + 100
        try:
            for _ in range(_max_iters):
                if _n_leaves[0] is None and _n_leaves[1] is None:
                    break

      # Only one group active → flush pending, then drain
                if _n_leaves[0] is None:
                    if _pending_g1 is not None:
                        _tp0 = _time.perf_counter()
                        _tb_override(_trees[1], tb_probe, _pending_g1[1])
                        _n_leaves[1] = _trees[1].continue_gumbel_sims(*_pending_g1)
                        _t_prepare += _time.perf_counter() - _tp0
                        _pending_g1 = None
                    _drain_sequential(1)
                    break
                if _n_leaves[1] is None and _pending_g1 is None:
                    _drain_sequential(0)
                    break

      # Both active — one pipelined iteration:

      # 1) Submit GPU for group 0 (async — GPU starts working)
                nl0 = int(_n_leaves[0])
                padded0 = _pad_for_bucket(nl0, len(_enc_bufs[0]))
                _zero_pad_rows(_enc_bufs[0], nl0, padded0)
                _record_batch_dup(_enc_bufs[0], nl0, padded0)
                _live0 = forward_live_rows_kwargs(eval_impl, nl0)
                _tg0 = _time.perf_counter()
                if _inplace:
                    _pending_receipt = eval_impl.evaluate_inplace_async(padded0, slot=0, **_live0)  # pyright: ignore[reportAttributeAccessIssue]
                else:
                    _pending_receipt = _async_eval.evaluate_encoded_async(_enc_bufs[0][:padded0], **_live0)
                pol_t0, wdl_t0, ev0 = _pending_receipt

      # 2) While GPU processes group 0, do C tree walks for group 1
      #    (continue_gumbel_sims releases GIL; CPU and GPU run in parallel)
                if _pending_g1 is not None:
                    _tp0 = _time.perf_counter()
                    _tb_override(_trees[1], tb_probe, _pending_g1[1])
                    _n_leaves[1] = _trees[1].continue_gumbel_sims(*_pending_g1)
                    _t_prepare += _time.perf_counter() - _tp0
                    _pending_g1 = None

                    if _n_leaves[1] is None:
      # Group 1 finished — wait for GPU(0) and drain group 0
                        if ev0 is not None:
                            ev0.synchronize()
                        _pending_receipt = None
                        _t_gpu += _time.perf_counter() - _tg0
                        _n_gpu_calls += 1
                        _n_gpu_positions += nl0
                        _tp0 = _time.perf_counter()
                        _wdl0 = wdl_t0[:nl0].numpy()
                        _tb_override(_trees[0], tb_probe, _wdl0)
                        _n_leaves[0] = _trees[0].continue_gumbel_sims(
                            _policy_logits_to_full(pol_t0[:nl0].numpy(), cfg=cfg),
                            _wdl0,
                        )
                        _t_prepare += _time.perf_counter() - _tp0
                        _drain_sequential(0)
                        break

      # 3) Wait for GPU(0). Slot-aware path: pinned slot 0 outputs stay live
      # until the next submit(slot=0), which happens at the *top* of next loop
      # iteration — well after step (5) reads them. Legacy path must copy
      # because both submits share one output buffer.
                if ev0 is not None:
                    ev0.synchronize()
                _pending_receipt = None
                _t_gpu += _time.perf_counter() - _tg0
                _n_gpu_calls += 1
                _n_gpu_positions += nl0
                if _inplace:
                    pol_np0 = pol_t0[:nl0].numpy()
                    wdl_np0 = wdl_t0[:nl0].numpy()
                else:
                    pol_np0 = pol_t0[:nl0].numpy().copy()
                    wdl_np0 = wdl_t0[:nl0].numpy().copy()
                pol_np0 = _policy_logits_to_full(pol_np0, cfg=cfg)

      # 4) Submit GPU for group 1 (async — safe: group 0 results consumed below)
                if _n_leaves[1] is not None:
                    nl1 = int(_n_leaves[1])
                    padded1 = _pad_for_bucket(nl1, len(_enc_bufs[1]))
                    _zero_pad_rows(_enc_bufs[1], nl1, padded1)
                    _record_batch_dup(_enc_bufs[1], nl1, padded1)
                    _live1 = forward_live_rows_kwargs(eval_impl, nl1)
                    _tg1 = _time.perf_counter()
                    if _inplace:
                        _pending_receipt = eval_impl.evaluate_inplace_async(padded1, slot=1, **_live1)  # pyright: ignore[reportAttributeAccessIssue]
                    else:
                        _pending_receipt = _async_eval.evaluate_encoded_async(_enc_bufs[1][:padded1], **_live1)
                    pol_t1, wdl_t1, ev1 = _pending_receipt

      # 5) While GPU processes group 1, do C tree walks for group 0
      #    (uses copied numpy arrays — safe from pinned buffer reuse)
                _tp0 = _time.perf_counter()
                _tb_override(_trees[0], tb_probe, wdl_np0)
                _n_leaves[0] = _trees[0].continue_gumbel_sims(pol_np0, wdl_np0)
                _t_prepare += _time.perf_counter() - _tp0

      # 6) Sync GPU(1), copy results for next iteration's step 2.
      # Same-condition re-check — ev1/_tg1/nl1/pol_t1/wdl_t1 are all bound
      # from step (4). Pyright can't narrow across the blocks.
                if _n_leaves[1] is not None:
                    _ev1 = ev1  # pyright: ignore[reportPossiblyUnboundVariable]
                    _tg1_l = _tg1  # pyright: ignore[reportPossiblyUnboundVariable]
                    _nl1 = nl1  # pyright: ignore[reportPossiblyUnboundVariable]
                    _pol1 = pol_t1  # pyright: ignore[reportPossiblyUnboundVariable]
                    _wdl1 = wdl_t1  # pyright: ignore[reportPossiblyUnboundVariable]
                    if _ev1 is not None:
                        _ev1.synchronize()
                    _pending_receipt = None
                    _t_gpu += _time.perf_counter() - _tg1_l
                    _n_gpu_calls += 1
                    _n_gpu_positions += _nl1
      # Inplace path: slot 1's pinned outputs persist until next submit(slot=1)
      # in step (4) of next iter — safe to alias. Legacy path shares one output
      # buffer across both submits, so we must clone before submit(slot=0).
                    if _inplace:
                        _pending_g1 = (
                            _policy_logits_to_full(_pol1[:_nl1].numpy(), cfg=cfg),
                            _wdl1[:_nl1].numpy(),
                        )
                    else:
                        _pending_g1 = (
                            _policy_logits_to_full(_pol1[:_nl1].numpy().copy(), cfg=cfg),
                            _wdl1[:_nl1].numpy().copy(),
                        )
            else:
                raise RuntimeError(f"pipeline loop did not converge in {_max_iters} iterations")
        except BaseException as error:
            # CPU work for one group can fail while the other owns a loan.
            if _pending_receipt is not None:
                drain_failed_receipts(eval_impl, eval_impl, [_pending_receipt], error)
            raise

  # Retrieve remaining candidates from both trees, merge back
        _bank_buffer_full(list(_trees), buffer_rows=len(_enc_bufs[0]), n_boards=n_boards)
        _c_leaf_batches += sum(int(t.gumbel_eval_batches()) for t in _trees)
        _c_searches += len(_trees)
        _rem_a = _trees[0].get_gumbel_remaining(True)
        _rem_b = _trees[1].get_gumbel_remaining(True)
        remaining_per_board = [None] * n_boards
        for gi, i in enumerate(_grp[0]):
            remaining_per_board[i] = _rem_a[gi] if gi < len(_rem_a) else None
        for gi, i in enumerate(_grp[1]):
            remaining_per_board[i] = _rem_b[gi] if gi < len(_rem_b) else None

  # Store tree refs + root IDs for policy extraction. `None` on the outer
  # type is reserved for the non-pipelined else-branch below (signals
  # "use single tree"); pipelined path always populates every slot.
        _tree_for_board: list[MCTSTree | None] | None = list[MCTSTree | None]([None] * n_boards)
        _rid_for_board: list[int] | None = [0] * n_boards
        for g in range(2):
            for gi, i in enumerate(_grp[g]):
                _tree_for_board[i] = _trees[g]
                _rid_for_board[i] = _sub_root_ids[g][gi]

    else:
  # Non-pipelined fallback (small batches or no async)
        _use_legal_bf16 = (
            _has_legal_bf16
            and not cfg.compute_relations  # compact-legal eval path has no relations input
            and hasattr(tree, "get_pending_legal_indices")
            and hasattr(tree, "continue_gumbel_sims_legal_bf16")
            # The legal-BF16 leaf path softmaxes raw BF16 logits in C with no
            # temperature hook; policy_temp!=1 would leave those leaf priors
            # untempered while root/dense priors are tempered. policy_temp is a
            # rare experiment knob (production=1.0), so fall back to the
            # tempering-aware path when it's set rather than re-pack BF16.
            and not policy_temp_active(float(getattr(cfg, "policy_temp", 1.0)))
        )
  # The gate above is correct, but its PRICE was invisible at the config
  # surface: setting policy_temp to anything but 1.0 costs ~1.9x end-to-end
  # search time (1.63 s -> 3.12 s over 40 searches x 8 boards x 256 sims on
  # CPU; play-path audit 2026-08-03 F7, scratchpad/code_audit_20260803/
  # profile_search.py), because the leaf transport falls back from compact
  # legal bf16 to dense float32 4672. Say so once per process so a
  # policy_temp sweep prices itself.
        if (
            not _use_legal_bf16
            and _has_legal_bf16
            and not cfg.compute_relations
            and hasattr(tree, "get_pending_legal_indices")
            and hasattr(tree, "continue_gumbel_sims_legal_bf16")
            and policy_temp_active(float(getattr(cfg, "policy_temp", 1.0)))
            and not _LEGAL_BF16_TEMP_WARNED
        ):
            _log.warning(
                "gumbel_c: policy_temp=%.6g != 1.0 disables the compact-legal bf16 leaf "
                "transport; leaves fall back to dense float32 %d-wide. The gate is "
                "deliberate (the C bf16 leaf softmax has no temperature hook) -- this "
                "is the price, not a bug. COST: the ~1.9x from the play-path audit "
                "(2026-08-03, F7) was measured on the DIRECT evaluator, which has no "
                "bf16 leaf transport to lose; on the broker path distributed selfplay "
                "actually runs it did NOT reproduce (0.87-1.01x, non-monotone in T, "
                "inside the instrument's own +/-13%% noise). See docs/"
                "experiment_ledger.md \"selfplay search policy temperature\" (e) -- "
                "re-measure on your own transport before budgeting for a slowdown.",
                float(getattr(cfg, "policy_temp", 1.0)), POLICY_SIZE,
            )
            _mark_legal_bf16_temp_warned()
        _use_input_bf16 = _has_input_bf16 and _use_legal_bf16
        if _inplace:
            _max_batch = getattr(eval_impl, "_max_batch", _single_leaf_rows)
            _cap = min(_single_leaf_rows, _max_batch)
            if _use_input_bf16 and hasattr(eval_impl, "get_input_buffer_bf16_bits"):
                _enc_buf = eval_impl.get_input_buffer_bf16_bits(_cap, slot=0)  # pyright: ignore[reportAttributeAccessIssue]
            else:
                _enc_buf = eval_impl.get_input_buffer(_cap, slot=0)  # pyright: ignore[reportAttributeAccessIssue]
            # Buffer-sourced plane count vs cfg's: the C encoder trusts the
            # buffer and never sees cfg.input_extra_features (audit E4).
            _check_row_buffer(_enc_buf, cfg, packed=_packed, where="run_gumbel_many_c leaf inplace")
        else:
            _enc_buf = _row_buffer(_noninplace_leaf_rows(eval_impl, _single_leaf_rows), cfg, bf16=_use_input_bf16, packed=_packed)
  # EncodedEvalCache opts in: rows past n_leaves are bucket padding it would
  # hash, evaluate and store. Every other evaluator keeps receiving the
  # bucket-padded slice it always has (padding zeroed by `_zero_pad_rows`).
  # Only the final sync arm sends live rows alone; the in-place and async arms
  # ahead of it always send `padded` rows, so an evaluator that takes either
  # of those arms keeps its padding zeroed and counted.
        _submit_live_rows_only = (
            not _inplace
            and not _has_async
            and getattr(eval_impl, "wants_unpadded_leaf_rows", False) is True
        )
        _root_ids_arr = np.array(root_ids, dtype=np.int32)
        _budget_arr = np.array(budget_remaining, dtype=np.int32)
        _root_qs_arr = np.array(root_qs, dtype=np.float64)

        _rel_buf = (
  # zeros (not empty), so no row is ever uninitialised; `_drain_single`
  # zeroes each batch's padding rows here as it does in `_enc_buf`.
            np.zeros((len(_enc_buf), 5, 64, 64), dtype=np.uint8)
            if cfg.compute_relations else None
        )
        _seq_tree = tree
        assert _seq_tree is not None
        _seq_leaf_args = _leaf_cache_args("legal_bf16" if _use_legal_bf16 else "dense")

        def _start_single(remaining: list[list[int] | None], budget_arr: np.ndarray) -> int | None:
            nonlocal _t_prepare
            _tp0 = _time.perf_counter()
            n = _seq_tree.start_gumbel_sims(
                root_cboards, _root_ids_arr,
                cast("list[list[int]]", remaining),
                cast("list[np.ndarray]", gumbels_per_board),
                cast("list[np.ndarray]", root_pri),
                budget_arr, _root_qs_arr,
                _c_scale, _c_visit, _c_puct, _fpu_reduction, _full_tree,
                cast(np.ndarray, _enc_buf),
              # Same trailing args as the group site above, from the same
              # helper: this is the only one of the two an argument spy can observe.
                *_start_gumbel_trailing_args(
                    cfg=cfg, vloss_weight=vloss_weight, target_batch=target_batch,
                    vloss_mode=vloss_mode, rel_buf=_rel_buf,
                    per_board_rounds=per_board_rounds, leaf_cache=_seq_leaf_args,
                ),
            )
            _t_prepare += _time.perf_counter() - _tp0
            return n

        def _drain_single(n_leaves: int | None) -> None:
            """Evaluate and back up leaves until the started C search is done
            (or ``abandon_fn`` abandons it between batches)."""
            nonlocal _t_gpu, _t_prepare, _n_gpu_calls, _n_gpu_positions, _abandoned
            nonlocal _c_leaf_batches, _c_searches
            tree = _seq_tree
            while n_leaves is not None:
                n_leaves = int(n_leaves)
                padded = _pad_for_bucket(n_leaves, len(_enc_buf))
                # Above the branch on purpose: every arm below sends the same
                # `_enc_buf` rows, and the zero-copy (`_inplace`) arm is the one
                # production actually takes -- wiring this only into the copying
                # arms would have made the instrument read nothing live.
                _record_batch_dup(
                    _enc_buf, n_leaves,
                    n_leaves if (_use_legal_bf16 or _submit_live_rows_only) else padded,
                )
                # The compact-legal and live-rows-only arms send only live rows.
                if not (_use_legal_bf16 or _submit_live_rows_only):
                    _zero_pad_rows(_enc_buf, n_leaves, padded)
                    if _rel_buf is not None:
                        _zero_pad_rows(_rel_buf, n_leaves, padded)
                # Every arm below that forwards `padded` rows reports the live
                # count (forward-size diagnostics only; empty when they are off).
                _live = forward_live_rows_kwargs(eval_impl, n_leaves)
                _tg0 = _time.perf_counter()
                if _use_legal_bf16:
                    legal_flat, legal_counts = tree.get_pending_legal_indices()
                    pol_all, wdl_all = eval_impl.evaluate_legal_bf16(  # pyright: ignore[reportAttributeAccessIssue]
                        _enc_buf[:n_leaves], legal_flat, legal_counts,
                    )
                elif _inplace:
                    if _rel_buf is not None:
                        pol_t, wdl_t, event = eval_impl.evaluate_inplace_async(  # pyright: ignore[reportAttributeAccessIssue]
                            padded, slot=0, relations=_rel_buf[:padded], **_live,
                        )
                    else:
                        pol_t, wdl_t, event = eval_impl.evaluate_inplace_async(padded, slot=0, **_live)  # pyright: ignore[reportAttributeAccessIssue]
                    if event is not None:
                        event.synchronize()
                    pol_all = pol_t[:n_leaves].numpy()
                    wdl_all = wdl_t[:n_leaves].numpy()
                elif _has_async:
                    pol_t, wdl_t, event = (
                        _async_eval.evaluate_encoded_async(
                            _enc_buf[:padded], relations=_rel_buf[:padded], **_live,
                        )
                        if _rel_buf is not None
                        else _async_eval.evaluate_encoded_async(_enc_buf[:padded], **_live)
                    )
                    if event is not None:
                        event.synchronize()
                    pol_all = pol_t[:n_leaves].numpy()
                    wdl_all = wdl_t[:n_leaves].numpy()
                else:
                    _rows = n_leaves if _submit_live_rows_only else padded
                    # The live selfplay path (slot clients at policy_temp != 1):
                    # `padded` rows go to the broker, `n_leaves` of them live.
                    pol_all, wdl_all = (
                        eval_impl.evaluate_encoded(
                            _enc_buf[:_rows], relations=_rel_buf[:_rows], **_live,
                        )
                        if _rel_buf is not None
                        else eval_impl.evaluate_encoded(_enc_buf[:_rows], **_live)
                    )
                    pol_all = pol_all[:n_leaves]
                    wdl_all = wdl_all[:n_leaves]
                _t_gpu += _time.perf_counter() - _tg0
                _n_gpu_calls += 1
                _n_gpu_positions += n_leaves

                _tp0 = _time.perf_counter()
                _tb_override(tree, tb_probe, wdl_all)
                if _use_legal_bf16:
                    n_leaves = tree.continue_gumbel_sims_legal_bf16(pol_all, wdl_all)
                else:
                    pol_all = _policy_logits_to_full(pol_all, cfg=cfg)
                    n_leaves = tree.continue_gumbel_sims(pol_all, wdl_all)
                _t_prepare += _time.perf_counter() - _tp0
                if abandon_fn is not None and n_leaves is not None and abandon_fn():
                    # The batch just encoded is discarded unevaluated.
                    tree.abandon_gumbel_sims()
                    _abandoned = True
                    n_leaves = None
            _bank_buffer_full([tree], buffer_rows=len(_enc_buf), n_boards=n_boards)
            _c_leaf_batches += int(tree.gumbel_eval_batches())
            _c_searches += 1

        if bool(cfg.root_full_width):
            _full_width_round0(
                tree=_seq_tree, n_boards=n_boards, root_ids=root_ids,
                candidates_per_board=candidates_per_board,
                remaining_per_board=remaining_per_board,
                root_prep=_root_preps, root_pri=root_pri,
                gumbels_per_board=gumbels_per_board, root_qs=root_qs,
                cfg=cfg,
                buffer_rows=len(_enc_buf), candidate_cap=_c_candidate_cap,
                start=_start_single, drain=_drain_single,
                prelude_visits=prelude_visits,
                board_mask=(None if per_game_root_full_width is None
                            else [bool(x) for x in per_game_root_full_width]),
            )

        _drain_single(_start_single(remaining_per_board, _budget_arr))
        tree = _seq_tree
        remaining_per_board = cast("list[list[int] | None]", tree.get_gumbel_remaining(True))
        _tree_for_board = None  # signal to use single tree
        _rid_for_board = None

  # -- 4. Build improved policies from C tree ----------------------------
    unresolved: dict[int, int] = {}
    fallback_actions: dict[int, int] = {}
    child_checks: dict[int, int] = {}
    _tp0 = _time.perf_counter()
    for i in range(n_boards):
        if probs_out[i] is not None:
            continue

        pri = root_pri[i]
        remaining = remaining_per_board[i]
        if _tree_for_board is not None and _rid_for_board is not None:
            _qtree = _tree_for_board[i]
            rid = _rid_for_board[i]
        else:
            assert tree is not None
            _qtree = tree
            rid = root_ids[i]
        if pri is None or remaining is None or rid < 0:
            probs_out[i] = np.zeros((POLICY_SIZE,), dtype=np.float32)
            actions_out[i] = 0
            continue

        assert _qtree is not None
        root_status = _qtree.get_solved_status(rid)
        if root_status in (1, 2) and not remaining:
            proven, fallback, checked = _recover_root_witness(
                _qtree, rid, root_cboards[i], pri, cast(np.ndarray, root_legal[i]),
                tb_probe, witness_stop_fn,
            )
            child_checks[i] = checked
            if proven is None:
                unresolved[i] = root_status
                if fallback is not None:
                    fallback_actions[i] = fallback
                probs_out[i] = np.zeros(POLICY_SIZE, np.float32)
                actions_out[i] = -1
                values_out[i] = _qtree.node_q(rid)
                continue
            remaining = [proven]
            remaining_per_board[i] = remaining
        solved = _qtree.get_solved_status(rid)
        if solved in (1, 2) and len(remaining) == 1:
            proven = int(remaining[0])
            child = _qtree.find_child(rid, proven)
            proof = -1 if solved == 1 else 2
            if child >= 0 and _qtree.get_solved_status(child) == proof:
                # The native stop recovers a proof from the full root. Neither
                # fresh priors nor positive-temperature sampling may undo it.
                probs = np.zeros((POLICY_SIZE,), dtype=np.float32)
                probs[proven] = 1.0
                probs_out[i] = probs
                actions_out[i] = proven
                values_out[i] = _qtree.node_q(rid)
                continue

        # Search support survives prior underflow and already includes allowed
        # moves and deliberate terminal-draw pruning. Sort for searchsorted.
        legal = np.sort(cast(np.ndarray, root_search_legal[i])).astype(int)
        root_q_i = float(root_qs[i])

  # Get children stats from C tree (completed_q already negated)
        child_actions, child_visits, child_q = _qtree.get_children_q(rid, root_q_i)
        action_to_slot = {}
        for j in range(child_actions.size):
            action_to_slot[int(child_actions[j])] = j

        completed_q = np.empty(legal.size, dtype=np.float64)
        visits = np.empty(legal.size, dtype=np.float64)
        for j, a in enumerate(legal):
            slot = action_to_slot.get(int(a))
            if slot is not None:
                completed_q[j] = float(child_q[slot])
                visits[j] = float(child_visits[slot])
            else:
                completed_q[j] = root_q_i
                visits[j] = 0.0

  # The C search returns the TREE; the improved policy on top of it is built
  # here, in Python. That is why the decoupled target sigma needs no .c change
  # and no extension rebuild -- both search paths converge on this arithmetic.
  # Mirrored _build_improved_policy_for_board in the removed Python search
  # (restore commit 1eb529ca) exactly.
        log_prior = np.log(np.maximum(pri[legal], 1e-12))
        want_target = per_game_target is None or bool(per_game_target[i])
        probs: np.ndarray | None = None
        imp_all: np.ndarray | None = None
        if want_target:
            q_play = _completed_q_transform(
                actions=legal,
                priors=pri[legal],
                visits=visits,
                qvalues=completed_q,
                raw_value=root_q_i,
                cfg=cfg,
                root=True,
            )
            imp_all = _softmax(log_prior + q_play)
            # The STORED row may use a smaller sigma than the PLAYED move did
            # (`target_max_visit_cap`, the Q term) and/or an UNTEMPERED prior
            # (`target_untempered_prior`, the log_prior term). Written out long-hand
            # rather than via a helper closure: this is inside the per-board loop, so a
            # closure captures loop variables (ruff B023) and widens their narrowed types
            # back to `| None`.
            target_cap = int(cfg.target_max_visit_cap)
            store_rescale = bool(cfg.target_q_rescale)
            log_prior_store = target_log_prior(log_prior, cfg=cfg)
            if target_cap <= 0 and store_rescale and log_prior_store is log_prior:
                imp_store = imp_all
            else:
                # The q_play reuse is only an identity while BOTH sigma knobs are off --
                # reusing it with `target_q_rescale` False would silently ignore the flag
                # (the accepted-then-ignored shape), so the reuse condition names both.
                q_store = q_play if (target_cap <= 0 and store_rescale) else _completed_q_transform(
                    actions=legal,
                    priors=pri[legal],
                    visits=visits,
                    qvalues=completed_q,
                    raw_value=root_q_i,
                    cfg=cfg,
                    root=True,
                    max_visit_cap=target_cap,
                    rescale=store_rescale,
                )
                imp_store = _softmax(log_prior_store + q_store)
            probs = np.zeros((POLICY_SIZE,), dtype=np.float32)
            probs[legal] = imp_store.astype(np.float32)

        best_a = int(remaining[0])
        if _abandoned:
            best_a = _abandoned_answer(best_a, remaining, child_actions, child_visits, legal, pri)
  # Gumbel sequential halving leaves the survivor at remaining[0]; map that
  # back to its position in the full ``legal`` array (= imp_all), as the
  # Python reference does (gumbel.py). This used to be an inlined
  # re-implementation of the shared primitive whose degenerate fallback was
  # `best_a` and which exponentiated out of log space with no isfinite guard
  # (play-path audit 2026-08-03, F10).
  #
  # ONE searchsorted, IN-RANGE-CHECKED, reused by the value lookup below --
  # which already carried that check, so the codebase has never treated
  # `best_a in legal` as guaranteed. Unchecked, an out-of-range hit would
  # silently select a DIFFERENT legal action, or IndexError when `best_a`
  # exceeds every entry. Candidates and output use the same explicit searched
  # support, including legal entries whose priors underflowed to zero.
        j_best = int(np.searchsorted(legal, best_a)) if legal.size > 0 else 0
        best_in_legal = j_best < legal.size and int(legal[j_best]) == best_a
        if best_in_legal and imp_all is not None:  # at temperature 0 this is the survivor, too
            action = sample_action_with_temperature(
                rng if per_game_rng is None else per_game_rng[i], legal, imp_all, float(cfg.temperature),
                argmax_idx=j_best,
            )
        else:
  # Pre-F10 behaviour at temperature <= 0. It also differs from pre-F10 at
  # temperature > 0, which sampled from `legal` (and consumed an rng draw):
  # a survivor outside the returned policy's support means the played-move
  # and returned-policy criteria have already diverged (audit F3), so the
  # draw carries no information and the survivor is the honest answer.
            action = best_a

        probs_out[i] = probs
        actions_out[i] = action
        if root_stats_out is not None and (per_game_root_stats is None or bool(per_game_root_stats[i])):
            root_stats_out[i] = RootSearchStats(
                legal=legal.astype(np.int32, copy=True),
                log_prior=np.array(log_prior, dtype=np.float64),
                completed_q=np.array(completed_q, dtype=np.float64),
                visits=np.array(visits, dtype=np.float64),
                net_value=float(root_q_i),
                net_wdl=_softmax(np.asarray(wdl_logits_batch[i], dtype=np.float64)),
                survivor=int(best_a),
                survivor_q=float(completed_q[j_best]) if best_in_legal else float("nan"),
                node_q=float(_qtree.node_q(rid)),
                start_visits=int(start_visits_by_board[i]),
                prelude_visits=int(prelude_visits[i]) if bool(cfg.root_full_width) else None,
            )

  # Value from child
        slot = action_to_slot.get(best_a)
        if solved == -1:
            values_out[i] = _qtree.node_q(rid)
            _value_action[i] = -1
        elif slot is not None and int(child_visits[slot]) > 0 and best_in_legal:
            values_out[i] = float(completed_q[j_best])
            _value_action[i] = int(best_a)
        else:
            values_out[i] = root_q_i
            _value_action[i] = -1

  # Pruned-draw fallback. A winning-looking root (root_q > 0) left its
  # on-board drawing moves out of the search. When every move the search DID
  # visit comes back below 0 (a proven-lost root is the extreme case), the
  # draw's exact 0 beats all of them by the search's own values, so it is
  # played (the lowest-index one if several) -- one-hot, value 0, like the
  # other exact root shortcuts. Fires only on roots that pruned a forced draw;
  # every other root is unchanged.
        _pruned = root_pruned_draws[i]
        if _pruned:
            _visited = visits > 0
            if _visited.any() and float(completed_q[_visited].max()) < 0.0:
                probs_out[i], actions_out[i], values_out[i] = one_hot_root_policy(
                    min(_pruned), value=0.0,
                )
                _pruned_draw_played.add(i)
                # The returned row is no longer the completed-Q arithmetic the
                # statistics describe (the draw is not a searched child), so
                # they are withdrawn, like every other exact shortcut's.
                if root_stats_out is not None:
                    root_stats_out[i] = None

    if value_exact_draw_out is not None:
        for i in range(n_boards):
            if _tree_for_board is not None and _rid_for_board is not None:
                _xtree, _xrid = _tree_for_board[i], _rid_for_board[i]
            else:
                _xtree, _xrid = tree, root_ids[i]
            value_exact_draw_out[i] = i in _pruned_draw_played or _value_is_proven_draw(
                _xtree, _xrid, _value_action.get(i, actions_out[i]), values_out[i])

  # Build legal masks
    legal_masks_out: list[np.ndarray] = []
    for i in range(n_boards):
        mask = np.zeros((POLICY_SIZE,), dtype=np.bool_)
        rl = root_legal[i]
        if rl is not None:
            mask[rl] = True
        legal_masks_out.append(mask)

    _t_policy = _time.perf_counter() - _tp0
    _t_total = _time.perf_counter() - _t_func_start
  # The root batch is a forward too, unless the caller handed its logits in.
    _root_rows = 0 if pre_pol_logits is not None and pre_wdl_logits is not None else n_boards
    _bank_forwards(_n_gpu_calls + (_root_rows > 0), _n_gpu_positions + _root_rows)
    if _c_searches:
        _bank_leaf_batches(_c_leaf_batches)
    _t_python_glue = _t_total - _t_init - _t_prepare - _t_gpu - _t_finish - _t_score - _t_policy
    if _log.isEnabledFor(_logging.DEBUG):
        _avg_batch = _n_gpu_positions / max(1, _n_gpu_calls)
        _log.debug(
            "gumbel profile (n_boards=%d): total=%.3fs init=%.3f prep=%.3f "
            "gpu=%.3f(%dcalls,%dpos,avg=%.1f) "
            "finish=%.3f score=%.3f policy=%.3f glue=%.3f%s",
            n_boards, _t_total, _t_init, _t_prepare,
            _t_gpu, _n_gpu_calls, _n_gpu_positions, _avg_batch,
            _t_finish, _t_score, _t_policy, _t_python_glue,
            " PIPELINE" if _use_pipeline else "",
        )
  # When pipelining, sub-trees are ephemeral — invalidate root IDs so
  # the caller doesn't try to reuse nodes that don't exist in the main tree.
    _ret_root_ids = root_ids if not _use_pipeline else [-1] * n_boards
    assert tree is not None
    if return_diagnostics:
        diagnostics_out: list[dict[str, float] | None] = [None] * n_boards
        for i in range(n_boards):
            probs = probs_out[i]
            action = actions_out[i]
            legal = root_legal[i]
            if i in unresolved or probs is None or action is None or legal is None:
                continue
            diagnostics_out[i] = gumbel_policy_diagnostics(
                probs=probs,
                action=int(action),
                legal=legal.astype(int, copy=False),
                candidates=candidates_per_board[i],
            )
        result = (
            cast("list[np.ndarray]", probs_out),
            cast("list[int]", actions_out),
            values_out,
            legal_masks_out,
            tree,
            _ret_root_ids,
            diagnostics_out,
        )
    else:
        result = (
            cast("list[np.ndarray]", probs_out),
            cast("list[int]", actions_out),
            values_out,
            legal_masks_out,
            tree,
            _ret_root_ids,
        )
    if unresolved:
        raise SolvedRootWitnessUnavailable(unresolved, result, fallback_actions, child_checks)
    return result
