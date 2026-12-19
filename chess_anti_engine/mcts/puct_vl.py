"""Single-thread batched virtual-loss PUCT with 2-slot async pipeline.

Drives N sims by alternating between two pinned-input slots so the GPU
forward of chunk K runs concurrently with the CPU descent of chunk K+1.
Bench at gather=512 hits ~54k nps on a 10-layer 384-dim model on RTX 5090,
matching the classic Gumbel path while giving classic PUCT visit counts.

The pipeline lives inside ``run`` — caller hands in (tree, root_id,
root_cboard, target_sims) and gets back when all sims are integrated. No
threading: the throughput comes from CPU/GPU overlap, not
parallelism. Buffers are pre-allocated once in ``__init__`` and reused
across calls.

``stop_at_pending`` trades that overlap for a search close to sequential PUCT at
small node budgets: one batch in flight, ended by the first descent that reaches
a leaf already waiting in it. Off (the default), such a leaf is evaluated again
and every copy is counted as a visit.

Evaluator must expose the inplace-async API:
    n_slots                        — must be ≥ 2
    get_input_buffer(bsz, slot)   — returns the slot's pinned input view
    evaluate_inplace_async(bsz, slot)
                                  — returns (pol_t, wdl_t, cuda_event).
                                    Caller waits on the event before reading
                                    pol_t / wdl_t.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import sys

import numpy as np

from chess_anti_engine.async_safety import drain_failed_receipts, ensure_usable, note_cleanup, pending_receipt, submit_async

from chess_anti_engine.encoding._lc0_ext import CBoard as _CBoard
from chess_anti_engine.encoding.features import RELATION_COUNT
from chess_anti_engine.inference_cache import PucvEvalCache, PucvEvalCacheStats
from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.mcts.gumbel import GumbelConfig, _policy_logits_to_full
from chess_anti_engine.mcts.puct_history import puct_history_args
from chess_anti_engine.mcts.puct_tb import (
    LeafSnapshots,
    descend_batch,
    descend_until_pending,
    mark_batch_solved,
    override_leaf_values,
)
from chess_anti_engine.tablebase import SyzygyProbe
from chess_anti_engine.mcts.vloss import MAX_PATH, release_batch_rows

# Stride constants matching the C extension's per-leaf write layout.
# _MAX_PATH lives in mcts.vloss because the failure-path release needs the same
# stride to slice a pending path back out of path_buf; one definition, so a
# future MCTS_MAX_PATH change cannot leave the cleanup indexing the old layout.
_MAX_PATH = MAX_PATH
_MAX_LEGAL = 256
_PLANES = 146


def _alloc_buffers(
    gather: int, planes: int = _PLANES, *, with_relations: bool = False,
) -> dict[str, np.ndarray]:
    bufs: dict[str, np.ndarray] = {
        "leaf_ids": np.empty(gather, dtype=np.int32),
        "path_buf": np.empty(gather * _MAX_PATH, dtype=np.int32),
        "path_lens": np.empty(gather, dtype=np.int32),
        "legal_buf": np.empty(gather * _MAX_LEGAL, dtype=np.int32),
        "legal_lens": np.empty(gather, dtype=np.int32),
        "term_qs": np.empty(gather, dtype=np.float64),
        "is_term": np.empty(gather, dtype=np.int8),
        "cache_keys": np.empty((gather, 2), dtype=np.uint64),
        "enc_rows": np.empty((gather, planes, 8, 8), dtype=np.float32),
    }
    if with_relations:
        # zeros (not empty): batch_descend_puct zeroes terminal rows itself,
        # but a fresh buffer should never carry garbage into the model.
        bufs["rel"] = np.zeros(
            (gather, RELATION_COUNT, 64, 64), dtype=np.uint8,
        )
    return bufs


@dataclass
class PucvCounts:
    """What one search's batches did (``PucvChunker.counts``).

    ``nodes`` are the visits counted, added when a batch is integrated; each is
    exactly one of ``evals`` (the first evaluation of its leaf), ``repeat`` (the
    leaf was already waiting in this or the other batch in flight, and was
    evaluated and counted again), ``cached`` (eval cache) or ``terminal``.
    ``forwards`` are the batches sent to the network. ``collisions`` are the
    batches `stop_at_pending` ended early, one skipped descent each.
    """

    nodes: int = 0
    batches: int = 0
    forwards: int = 0
    evals: int = 0
    repeat: int = 0
    cached: int = 0
    terminal: int = 0
    collisions: int = 0


class PucvChunker:
    """Pipelined batched-VL PUCT runner. One instance per ``SearchWorker``.

    Pre-allocates 2× per-slot CPU metadata buffers and reuses them across
    every ``run`` call. Encoding lands directly in the evaluator's pinned
    input via ``get_input_buffer`` — no extra copy.
    """

    def __init__(
        self,
        evaluator: Any,
        *,
        gather: int = 512,
        c_puct: float = 1.4,
        fpu_at_root: float = 0.0,
        fpu_reduction: float = 0.2,
        vloss_weight: int = 3,
        vloss_mode: int = 0,
        cpuct_factor: float = 0.0,
        cpuct_base: float = 38739.0,
        eval_cache_entries: int = 0,
        input_planes: int = _PLANES,
        compute_relations: bool = False,
        input_history_encoding: str = "legacy",
        stop_at_pending: bool = False,
    ) -> None:
        if not hasattr(evaluator, "evaluate_inplace_async"):
            raise TypeError(
                "evaluator must expose evaluate_inplace_async (async-pipeline path)",
            )
        if getattr(evaluator, "n_slots", 1) < 2:
            raise ValueError(
                f"evaluator needs n_slots >= 2 for pipelining, got {evaluator.n_slots}",
            )
        self._input_history_args = puct_history_args(input_history_encoding)
        self._ev = evaluator
        # RPG activates its policy transform per job; standalone PUCT keeps
        # its existing untempered transport and advertised inert option.
        self._policy_cfg: GumbelConfig | None = None
        self._gather = max(1, int(gather))
        self._c_puct = float(c_puct)
        self._fpu_root = float(fpu_at_root)
        self._fpu_red = float(fpu_reduction)
        self._vloss = int(vloss_weight)
        self._vloss_mode = int(vloss_mode)
        # One batch in flight, ended by the first leaf already waiting in it
        # (`_run_pipelined`). Off: two batches in flight and no such check.
        self._stop_at_pending = bool(stop_at_pending)
        # Filled only while a caller asks for it: None costs the search nothing.
        self.counts: PucvCounts | None = None
        self._cpuct_factor = float(cpuct_factor)
        self._cpuct_base = float(cpuct_base) if float(cpuct_base) >= 1.0 else 38739.0
        self._cache = (
            PucvEvalCache(max_entries=int(eval_cache_entries))
            if eval_cache_entries > 0
            else None
        )
  # Ping-pong CPU metadata buffer sets, one per slot. Encoding for slot
  # k goes into ev.get_input_buffer(_, slot=k); we don't dual that.
        self._planes = int(input_planes)
        self._relations = bool(compute_relations)
        self._bufs = [
            _alloc_buffers(self._gather, self._planes, with_relations=self._relations),
            _alloc_buffers(self._gather, self._planes, with_relations=self._relations),
        ]

    def cache_stats(self) -> PucvEvalCacheStats | None:
        return None if self._cache is None else self._cache.stats()

    @property
    def vloss_mode(self) -> int:
        """Pending accounting actually used by this chunker's descents.

        Read off the instance rather than the config that built it: callers
        that flip the mode on a live pool need an observation of the object
        the descent runs on, not of the value they passed in.
        """
        return self._vloss_mode

    @property
    def stop_at_pending(self) -> bool:
        return self._stop_at_pending

    @property
    def vloss_weight(self) -> int:
        return self._vloss

    @property
    def gather(self) -> int:
        return self._gather

    def _count_batch(
        self, counts: PucvCounts, b: dict[str, np.ndarray], n: int, asked: int,
        handle: tuple[Any, ...], in_flight: tuple[dict[str, np.ndarray], int] | None,
    ) -> None:
        """Count a prepared batch. ``in_flight``: the batch submitted before it
        and not integrated yet, whose leaves it may have selected again."""
        counts.batches += 1
        counts.forwards += handle[0] != "cache_only"
        counts.collisions += n < asked
        live = b["is_term"][:n] == 0
        counts.terminal += n - int(np.count_nonzero(live))
        if handle[0] != "gpu_full":
            hits = list(handle[3 if handle[0] == "cache_only" else 4])
            counts.cached += len(hits)
            live[hits] = False
        sent = b["leaf_ids"][:n][live]
        fresh = np.unique(sent)
        if in_flight is not None:
            other, rows = in_flight
            waiting = other["leaf_ids"][:rows][other["is_term"][:rows] == 0]
            fresh = np.setdiff1d(fresh, waiting, assume_unique=False)
        counts.evals += int(fresh.size)
        counts.repeat += int(sent.size - fresh.size)

    def set_vloss_mode(self, mode: int) -> None:
        """Switch pending accounting between legacy (0) and virtual-mean (1).

        Caller holds the search barrier — ``batch_descend_puct`` reads the
        mode per batch, so a mid-search flip would split one tree's descents
        across two regimes.
        """
        self._vloss_mode = 1 if int(mode) == 1 else 0

    def set_policy_temp(self, temperature: float) -> None:
        """Apply the RPG policy temperature to newly integrated leaf priors.

        Raw evaluator/cache outputs stay unchanged. The group worker calls
        this per job so a live option change reaches its persistent chunker.
        """
        if self._policy_cfg is None:
            self._policy_cfg = GumbelConfig(policy_temp=float(temperature))
        else:
            self._policy_cfg.policy_temp = float(temperature)


    def run(
        self,
        tree: MCTSTree,
        root_id: int,
        root_cboard: _CBoard,
        target_sims: int,
        *, tb_probe: SyzygyProbe | None = None,
        tb_path_prefix: tuple[int, ...] = (),
    ) -> int:
        """Drive ``target_sims`` simulations on (tree, root_id) under root_cboard.

        Returns the number of sims actually run (== target_sims unless the
        tree is solved/terminal at root, in which case 0).
        """
        ensure_usable(self)
        ensure_usable(self._ev)
        if target_sims <= 0:
            return 0

        # Apply visit-dependent Cpuct scaling to this tree (no-op when factor=0).
        tree.set_cpuct_scaling(self._cpuct_factor, self._cpuct_base)

        # buf_idx -> row count for batches whose vloss is APPLIED and not yet
        # integrated. The evaluator sits between those two C calls and can
        # raise (broker TimeoutError); without the finally below, that vloss
        # stays on a tree the caller reuses for the rest of the game
        # (SHARED_BROKER_AUDIT B7).
        outstanding: dict[int, int] = {}

        try:
            sims = self._run_pipelined(
                tree, root_id, root_cboard, target_sims, outstanding, tb_probe, tb_path_prefix,
            )
        finally:
            _release_outstanding(tree, self._bufs, outstanding, self._vloss, sys.exc_info()[1])
        return sims

    def _run_pipelined(
        self,
        tree: MCTSTree,
        root_id: int,
        root_cboard: _CBoard,
        target_sims: int,
        outstanding: dict[int, int],
        tb_probe: SyzygyProbe | None = None,
        tb_path_prefix: tuple[int, ...] = (),
    ) -> int:
        """The descend/evaluate/integrate pipeline. See ``run`` for the contract.

        ``outstanding`` is owned by ``run``'s ``finally``: every entry added
        here has vloss on the tree, and is removed only once
        ``batch_integrate_leaves`` (which removes vloss itself) has returned.

        With ``stop_at_pending`` the next batch is descended only after the last
        one is integrated, so no leaf can wait in a batch the C check cannot see.
        """
        ev = self._ev
        gather = self._gather
        one_in_flight = self._stop_at_pending
        counts = self.counts
        sims = 0
        pending_slot = -1
        pending_n = 0
        pending_buf_idx = -1
        pending_handle: Any = None

        receipts: dict[int, Any] = {}
        tb_batches: dict[int, LeafSnapshots | None] = {}
        # Own the exact async result before pending metadata or registration can fail.
        unregistered_receipt: list[Any] = [None]
        next_buf_idx = -1
        try:
            while sims < target_sims or pending_handle is not None:
                n = min(gather, target_sims - sims) if sims < target_sims else 0
                if one_in_flight and pending_handle is not None:
                    n = 0

                if n > 0:
                    asked = n
                    next_slot = 0 if pending_slot < 0 else (1 - pending_slot)
                    next_buf_idx = (
                        0 if pending_buf_idx < 0 else (1 - pending_buf_idx)
                    )
                    inp = ev.get_input_buffer(n, slot=next_slot)
                    inp_np = inp.numpy() if hasattr(inp, "numpy") else inp
                    enc_view = np.asarray(inp_np).reshape(n, self._planes, 8, 8)
                    b = self._bufs[next_buf_idx]
                    rel = b["rel"] if self._relations else None
                    descent = (
                        tree, root_id, root_cboard, n,
                        self._c_puct, self._fpu_root, self._fpu_red, self._vloss,
                        enc_view, b, self._vloss_mode,
                        b["cache_keys"] if self._cache is not None else None,
                        rel, self._input_history_args, tb_probe,
                    )
                    if one_in_flight:
                        snapshots, n = descend_until_pending(*descent)
                    else:
                        snapshots = descend_batch(*descent)
                    outstanding[next_buf_idx] = n
                    # One private snapshot set for each ping-pong metadata slot.
                    tb_batches[next_buf_idx] = snapshots
                    if one_in_flight and bool(np.all(b["is_term"][:n])):
                        # Every row is a finished game, already backed up.
                        next_handle = ("cache_only", next_buf_idx, n, {})
                    elif self._cache is None:
                        if rel is None:
                            handle = submit_async(ev, n, slot=next_slot)
                        else:
                            handle = submit_async(ev,
                                n, slot=next_slot, relations=rel[:n],
                            )
                        unregistered_receipt[0] = handle
                        next_handle = ("gpu_full", next_buf_idx, n, handle)
                    else:
                        next_handle = self._prepare_cached_submit(
                            ev, next_slot, next_buf_idx, n, enc_view, b, rel,
                            receipt_cell=unregistered_receipt,
                        )
                    if counts is not None:
                        self._count_batch(
                            counts, b, n, asked, next_handle,
                            None if pending_handle is None
                            else (self._bufs[pending_buf_idx], pending_n),
                        )
                else:
                    next_slot = -1
                    next_buf_idx = -1
                    next_handle = None

                if next_handle is not None and next_handle[0] != "cache_only":
                    receipts[next_buf_idx] = pending_receipt(next_handle)
                    unregistered_receipt[0] = None

                if pending_handle is not None:
                    b_cur, pending_n, pol, wdl = self._finish_pending(
                        pending_handle,
                    )
                    receipts.pop(pending_buf_idx, None)
                    if self._policy_cfg is not None:
                        # Transform after cache storage/materialization so cache
                        # hits can be reused at the next live temperature.
                        pol = _policy_logits_to_full(pol, cfg=self._policy_cfg)
                    wdl, solved = override_leaf_values(
                        tb_probe, tb_batches.get(pending_buf_idx), wdl,
                    )
                    tree.batch_integrate_leaves(
                        pending_n,
                        b_cur["path_buf"], b_cur["path_lens"],
                        b_cur["legal_buf"], b_cur["legal_lens"],
                        b_cur["is_term"], pol, wdl, self._vloss,
                    )
                    outstanding.pop(pending_buf_idx, None)
                    if counts is not None:
                        counts.nodes += pending_n
                    tb_batches.pop(pending_buf_idx, None)
                    mark_batch_solved(tree, b_cur, solved, path_prefix=tb_path_prefix)

                if next_handle is not None:
                    pending_slot = next_slot
                    pending_buf_idx = next_buf_idx
                    pending_n = n
                    pending_handle = next_handle
                    sims += n
                else:
                    pending_slot = -1
                    pending_buf_idx = -1
                    pending_n = 0
                    pending_handle = None

        except BaseException as error:
            if unregistered_receipt[0] is not None and receipts.get(next_buf_idx) is not unregistered_receipt[0]:
                drain_failed_receipts(ev, self, unregistered_receipt, error)
            drain_failed_receipts(ev, self, receipts.values(), error)
            raise

        return sims

    def _prepare_cached_submit(
        self,
        ev: Any,
        slot: int,
        buf_idx: int,
        n: int,
        enc_view: np.ndarray,
        b: dict[str, np.ndarray],
        rel: np.ndarray | None,
        *,
        receipt_cell: list[Any] | None = None,
    ) -> tuple[Any, ...]:
        cache = self._cache
        assert cache is not None
        hit_values: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        miss_indices: list[int] = []
        for i in range(n):
            if int(b["is_term"][i]) != 0:
                continue
            hit = cache.get(b["cache_keys"][i], enc_view[i])
            if hit is None:
                miss_indices.append(i)
            else:
                hit_values[i] = hit

        if not miss_indices:
            return ("cache_only", buf_idx, n, hit_values)

        miss_idx = np.asarray(miss_indices, dtype=np.int32)
        miss_n = int(miss_idx.size)
        b["enc_rows"][:n] = enc_view[:n]
        enc_view[:miss_n] = enc_view[miss_idx]
        if rel is None:
            handle = submit_async(ev, miss_n, slot=slot)
        else:
            # Compact relation rows alongside the encoding rows. Cache hits
            # stay valid: relations are a pure function of the position, so
            # position-keyed cached outputs already include the bias effect.
            rel[:miss_n] = rel[miss_idx]
            handle = submit_async(ev,
                miss_n, slot=slot, relations=rel[:miss_n],
            )
        if receipt_cell is not None:
            receipt_cell[0] = handle
        return ("gpu_miss", buf_idx, n, miss_idx, hit_values, handle)

    def _finish_pending(
        self,
        pending_handle: tuple[Any, ...],
    ) -> tuple[dict[str, np.ndarray], int, np.ndarray, np.ndarray]:
        kind = pending_handle[0]
        if kind == "gpu_full":
            _, buf_idx, n, handle = pending_handle
            pol_t, wdl_t, evt = handle
            if evt is not None:
                evt.synchronize()
            pol = pol_t.numpy() if hasattr(pol_t, "numpy") else np.asarray(pol_t)
            wdl = wdl_t.numpy() if hasattr(wdl_t, "numpy") else np.asarray(wdl_t)
            return self._bufs[buf_idx], int(n), pol, wdl

        if kind == "cache_only":
            _, buf_idx, n, hit_values = pending_handle
            b = self._bufs[buf_idx]
            pol, wdl = self._materialize_cached_outputs(int(n), hit_values, None, None)
            return b, int(n), pol, wdl

        _, buf_idx, n, miss_idx, hit_values, handle = pending_handle
        pol_t, wdl_t, evt = handle
        if evt is not None:
            evt.synchronize()
        pol_m = pol_t.numpy() if hasattr(pol_t, "numpy") else np.asarray(pol_t)
        wdl_m = wdl_t.numpy() if hasattr(wdl_t, "numpy") else np.asarray(wdl_t)
        b = self._bufs[buf_idx]
        cache = self._cache
        assert cache is not None
        for j, original_i in enumerate(miss_idx):
            i = int(original_i)
            cache.put(b["cache_keys"][i], b["enc_rows"][i], pol_m[j], wdl_m[j])
        pol, wdl = self._materialize_cached_outputs(
            int(n), hit_values, miss_idx, (pol_m, wdl_m),
        )
        return b, int(n), pol, wdl

    def _materialize_cached_outputs(
        self,
        n: int,
        hit_values: dict[int, tuple[np.ndarray, np.ndarray]],
        miss_idx: np.ndarray | None,
        miss_outputs: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        first_value = next(iter(hit_values.values()), None)
        if first_value is None and miss_outputs is not None:
            first_value = (miss_outputs[0][0], miss_outputs[1][0])
        if first_value is None:
            return (
                np.zeros((n, 4672), dtype=np.float32),
                np.zeros((n, 3), dtype=np.float32),
            )
        pol = np.zeros((n, *first_value[0].shape), dtype=first_value[0].dtype)
        wdl = np.zeros((n, *first_value[1].shape), dtype=first_value[1].dtype)
        for i, (pol_row, wdl_row) in hit_values.items():
            pol[i] = pol_row
            wdl[i] = wdl_row
        if miss_idx is not None and miss_outputs is not None:
            pol_m, wdl_m = miss_outputs
            for j, original_i in enumerate(miss_idx):
                i = int(original_i)
                pol[i] = pol_m[j]
                wdl[i] = wdl_m[j]
        return pol, wdl


def _release_outstanding(tree: Any, bufs: list[dict[str, np.ndarray]], outstanding: dict[int, int], vloss: int, primary: BaseException | None) -> None:
    for buf_idx, n_rows in outstanding.items():
        try:
            release_batch_rows(tree, bufs[buf_idx], n_rows, vloss_weight=vloss)
        except BaseException as cleanup:
            if primary is None:
                raise
            note_cleanup(primary, f"virtual-loss cleanup failed: {cleanup!r}")
