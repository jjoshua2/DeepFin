"""CLI entry point: ``python3 -m chess_anti_engine.uci --checkpoint PATH``.

Loads the checkpoint, constructs a DirectGPUEvaluator (CUDA if available,
CPU otherwise), and runs the UCI stdin loop until ``quit``. Model load +
evaluator construction run on a background thread so the ``uci`` handshake
can reply instantly; ``isready`` and later commands block until the
engine is actually ready.
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import contextlib
import io
from collections.abc import Callable, Iterable, Iterator, Mapping
import logging
import math
import os
import queue
import sys
import threading
import time
import traceback
from typing import Any, NoReturn, TypedDict, cast

if __name__ == "__main__":
  # `python -m chess_anti_engine.uci` lands here BEFORE the imports below, which
  # load torch and the C extensions. Hand over to the import-light launcher
  # (uci/cli.py), as the `deepfin` script does: it runs --selfcheck without the
  # engine and turns a missing/broken extension into the same refusal (exit 2,
  # nothing on stdout) instead of a raw ImportError traceback. It then imports
  # this file again as `chess_anti_engine.uci.__main__`, where this branch is
  # false, and calls `main()`. The imports below are therefore below a statement
  # (ruff E402 is waived for this file in pyproject.toml).
    from chess_anti_engine.uci.cli import main as _launch
    raise SystemExit(_launch())

import numpy as np

from chess_anti_engine.bounded_stderr import (
    BoundedStderrHandler,
    log_thread_exception,
    log_unraisable,
    route_stderr_loggers_to_root,
)
from chess_anti_engine.encoding.cboard_encode import encode_cboard
from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.inference import DirectGPUEvaluator as _RealDirectGPUEvaluator
from chess_anti_engine.inference_cache import EncodedEvalCache, PucvEvalCache
from chess_anti_engine.inference_dispatcher import (
    CUDAOwnerDispatcher,
    ThreadSafeGPUDispatcher,
    bootstrap_cudagraph_tls,
    supports_inplace_api,
)
from chess_anti_engine.mcts import leaf_cache
from chess_anti_engine.mcts.gumbel import (
    PLAY_PUCT_DEFAULTS,
    PLAY_SEARCH_DEFAULTS,
    PLAY_SEARCH_VLOSS_WEIGHT,
    REPETITION_DRAW_RULES,
    GumbelConfig,
)
from chess_anti_engine.position import startpos
from chess_anti_engine.mcts.search_options import (
    default_repetition_draw,
    MAX_CHUNK_SIMS,
    SEARCH_OPTIONS,
    SearchOption,
    SearchValue,
)
from chess_anti_engine.utils.thread_join import join_thread, os_joined

from .engine import (
    _SPIN_BOUNDS,
    DEFAULT_LEAF_GATHER,
    Engine,
    EngineOptions,
    SearchNotQuiescent,
    _emit_info_string,
    _println,
    _STDOUT_STUCK,
    _println_bounded,
    emit_handshake,
    print_lock_held,
    stdout_progress,
    stdout_stuck,
    walkers_retired_note,
)
from . import gc_policy, startup_progress, wedge
from .stderr_note import bounded_call, stderr_note
from .device_guard import DegradingMultiGPUDispatcher, find_degrade_source
from .model_loader import load_model_from_checkpoint
from .protocol import CmdQuit, CmdUci, parse_command, stamp_received
from .search import SearchWorker
from .selfcheck import enforce_startup_gate

# torch.compile modes that enable Inductor CUDA graphs (cudagraph_trees).
_CUDAGRAPH_COMPILE_MODES = frozenset({"reduce-overhead", "max-autotune"})
# Fallback when a cudagraph multi-GPU factory fails strict warmup: inductor
# fusion without graph capture. Prefer ``default`` over
# ``max-autotune-no-cudagraphs`` so a fallback path stays inside the
# tournament prewarm budget (max-autotune cold can exceed 10 min on
# mid-range GPUs). Disk cache still applies.
_MULTI_GPU_NO_CUDAGRAPH_MODE = "default"
# Serialize compile + first-forward capture across multi-GPU factory
# workers. Concurrent torch.compile/cudagraph capture on two threads
# races dynamo + the CUDA caching allocator even with per-thread TLS
# bootstrapped; serial capture is a few minutes cold and seconds warm.
# Concurrent REPLAY after capture is the multi-GPU NPS win.
# A ``StartupTurn``: a plain mutex, except that a device whose build makes no
# progress for ``--device-startup-timeout`` has its turn revoked and handed to
# the next device, so one hung GPU cannot starve the ones queued behind it.
_MULTI_GPU_COMPILE_LOCK = startup_progress.StartupTurn()


def resolve_multi_gpu_compile_mode(
    compile_mode: str | None,
    n_devices: int,
    *,
    announce: bool = True,
) -> str | None:
    """Return the compile mode used for multi-GPU worker factories.

    Default: keep the caller's mode (including CUDA-graph modes). Multi-GPU
    factories bootstrap cudagraph TLS and serialize first capture so
    reduce-overhead / max-autotune work on pool threads.

    Override with ``CAE_UCI_MULTI_GPU_COMPILE_MODE`` (empty → eager). Use
    ``max-autotune-no-cudagraphs`` or ``default`` to force a no-graph path.
    """
    if compile_mode is None or n_devices <= 1:
        return compile_mode
    override = os.environ.get("CAE_UCI_MULTI_GPU_COMPILE_MODE")
    if override is not None:
        chosen = override.strip() or None
        if announce:
            _println(
                "info string multi-GPU compile mode override via "
                f"CAE_UCI_MULTI_GPU_COMPILE_MODE={override!r} → {chosen!r}"
            )
        return chosen
    if announce and compile_mode in _CUDAGRAPH_COMPILE_MODES:
        _println(
            f"info string multi-GPU: using compile mode {compile_mode!r} with "
            "per-worker cudagraph TLS bootstrap + serialized capture "
            f"(fallback {_MULTI_GPU_NO_CUDAGRAPH_MODE!r} on warmup failure; "
            "override with CAE_UCI_MULTI_GPU_COMPILE_MODE)"
        )
    return compile_mode


def _one_line(exc: BaseException, limit: int = 200) -> str:
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def device_labels(devices) -> list[str]:
    """Per-device labels: the device name, or ``name#k`` when it is listed twice."""
    names = [str(d) for d in devices]
    return [n if names.count(n) == 1 else f"{n}#{k}" for k, n in enumerate(names)]


def _physical_device_key(device) -> str:
    name = str(device)
    return "cuda:0" if name == "cuda" else name


def graph_modes_per_device(mode: str | None, devices) -> list[str | None]:
    """The compile mode each listed device builds with.

    A CUDA-graph mode applies to the FIRST listing of each physical device
    only; its repeats build with ``_MULTI_GPU_NO_CUDAGRAPH_MODE``. Every
    evaluator of one net on one device replays the same compiled graphs
    through ONE cudagraph tree manager and memory pool (``cudagraph_threads``),
    which two evaluators cannot replay into at the same time. On a box with
    one entry per GPU (the tournament topology) nothing changes.
    """
    if mode not in _CUDAGRAPH_COMPILE_MODES:
        return [mode for _ in devices]
    seen: set[str] = set()
    out: list[str | None] = []
    for d in devices:
        key = _physical_device_key(d)
        # CUDA graphs exist only on CUDA devices; a repeated CPU entry (tests)
        # keeps the requested mode.
        out.append(_MULTI_GPU_NO_CUDAGRAPH_MODE if key in seen else mode)
        if key.startswith("cuda"):
            seen.add(key)
    return out


# Repeated-device notes already printed (once per label per process: the pool
# builder and the routing-chain factory would otherwise both say it, and every
# chain rebuild again).
_REPEAT_NOTES_PRINTED: set[str] = set()


def _announce_repeated_devices(labels, modes, mode: str | None) -> None:
    for lab, m in zip(labels, modes):
        if mode in _CUDAGRAPH_COMPILE_MODES and m != mode and lab not in _REPEAT_NOTES_PRINTED:
            _REPEAT_NOTES_PRINTED.add(lab)
            _println(
                f"info string multi-GPU: {lab} repeats a device already listed; CUDA graphs "
                "are captured once per device per process and two evaluators cannot replay "
                f"them at once, so {lab} compiles with mode {m!r} (no CUDA graphs)"
            )


def _pad_kw(mode: str | None) -> dict[str, Any]:
    """Compiled evaluators pad every forward to the bucket ladder (finite,
    warmable shape set); eager ones forward exact counts. Passed only when on,
    so evaluator stand-ins without the parameter keep working."""
    return {"pad_to_compiled_buckets": True} if mode else {}


def _release_cached_device_memory(devices) -> None:
    """Return the CUDA caching allocator's unused blocks before a rebuild.

    Every DirectGPUEvaluator launches on its own CUDA stream, and the caching
    allocator keeps a freed block for reuse on the stream that freed it only.
    A replaced evaluator's blocks (its H2D inputs; a no-graph worker's whole
    activation working set) therefore stayed reserved for the life of the
    process: on the real GPU each pool rebuild added ~0.3-0.8 GB of reserved
    VRAM while allocated memory and the live evaluator count stayed flat
    (2026-11-18). Called at the start of every rebuild, after the previous
    replacement was closed; CUDA-graph pools are not touched.
    """
    if not any(str(d).startswith("cuda") for d in devices):
        return
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        # cuBLAS keeps one workspace per (handle, stream); a replaced
        # evaluator's stream leaves its workspace allocated (~9 MB per pool
        # rebuild measured). Eager workspaces are recreated on demand; a
        # captured graph owns the one it captured with (Inductor clears these
        # before every capture itself).
        clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if callable(clear_workspaces):
            clear_workspaces()
        torch.cuda.empty_cache()


def _label_evaluator(evaluator, label: str) -> None:
    """Name ``evaluator`` in warm-up / cold-shape lines (``cuda:0#1``, not ``cuda:0``)."""
    ledger = getattr(evaluator, "shape_ledger", None)
    if ledger is not None:
        ledger.label = str(label)


def _close_chain(evaluator) -> None:
    """Close a primary chain that will not be installed: its owner / submitter
    thread and, on a routing chain, every per-device call thread."""
    source = find_degrade_source(evaluator)
    for ev in (evaluator, source):
        close = getattr(ev, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logging.getLogger(__name__).debug("closing a failed build raised", exc_info=True)


def direct_evaluators(chain) -> list:
    """Every bucket-padding ``DirectGPUEvaluator`` under a dispatcher chain.

    Walks the wrapper attributes the UCI chain is built from
    (``EncodedEvalCache._inner``, ``CUDAOwnerDispatcher._inner``,
    ``ThreadSafeGPUDispatcher._eval``,
    ``MultiGPUDispatcher._evals``). Only padding evaluators are returned:
    they are the ones whose shape set is finite and therefore warmable.
    """
    found: list = []
    seen: set[int] = set()
    stack = [chain]
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        # The real class, not the module name: tests swap ``DirectGPUEvaluator``
        # for fakes, which keep the endpoint-only warmup they were written for.
        if isinstance(node, _RealDirectGPUEvaluator):
            if node.pads_to_compiled_buckets:
                found.append(node)
            continue
        for attr in ("_inner", "_eval"):
            child = node.__dict__.get(attr) if hasattr(node, "__dict__") else None
            if child is not None:
                stack.append(child)
        # A degrading routing chain: only the devices still in service (a
        # device dropped during warm-up is not warmed and not checked).
        if isinstance(node, DegradingMultiGPUDispatcher):
            stack.extend(reversed(node.live_evaluators()))
            continue
        children = node.__dict__.get("_evals") if hasattr(node, "__dict__") else None
        if isinstance(children, list):
            stack.extend(reversed(children))
    return found


def _bucket_warm_progress(label: str, i: int, n: int, rows: int, started: float) -> None:
    # Each announced shape means the previous one finished: startup progress.
    startup_progress.beat()
    _println(
        f"info string warmup {label}: batch {rows} ({i}/{n}, "
        f"{time.monotonic() - started:.1f}s)"
    )


def _verify_and_arm(directs, max_rows_by_eval, *, legal: bool = False) -> None:
    """Strict: every reachable shape is in each ledger; then arm the guard.

    ``legal``: the compact legal-policy graph was warmed too, so its own shape
    set must be complete on every evaluator that supports it."""
    for ev in directs:
        want = set(ev.reachable_forward_rows(max_rows_by_eval(ev)))
        graphs = ["dense"]
        if legal and bool(getattr(ev, "supports_legal_bf16", False)):
            graphs.append("legal")
        for graph in graphs:
            missing = sorted(want - set(ev.shape_ledger.seen(graph)))
            if missing:
                which = "" if graph == "dense" else f" ({graph} graph)"
                raise RuntimeError(
                    f"evaluator warmup incomplete on {ev.shape_ledger.label}{which}: "
                    f"batch shapes {missing} were never run"
                )
    for ev in directs:
        ev.shape_ledger.arm()
    startup_progress.beat()
    # The observable proof the strict check ran (``--selfcheck`` requires it on
    # the compiled path): every evaluator, its shape count, guard armed.
    for ev in directs:
        n = len(ev.reachable_forward_rows(max_rows_by_eval(ev)))
        _println(
            f"info string warmup verified: {ev.shape_ledger.label} ran all {n} batch "
            f"shapes{' (dense + legal graphs)' if legal and getattr(ev, 'supports_legal_bf16', False) else ''}; "
            "first-seen-shape guard armed"
        )


def _warmup_evaluator(
    evaluator,
    *,
    n_devices: int = 1,
    input_history_encoding: str = "legacy",
    input_extra_features: str | None = None,
    compute_relations: bool = False,
    max_batch: int | None = None,
) -> None:
    """Trigger torch.compile + CUDA graph capture for the shapes the UCI
    search will actually hit, so the first `go` doesn't pay compile
    latency (~3-5s per new shape).

    The search hits batch=1 for root eval and batch=128 for the single-game
    bucket (gumbel_c._BUCKETS). We warm the endpoints -- intermediate sizes
    fall through the same compiled graph once the endpoints are captured.

    ``n_devices``: each shape is issued this many times so a routing chain
    containing ``MultiGPUDispatcher`` warms EVERY device, not just the
    first few. Sequential warmup calls always tie on in-flight count (0),
    and the dispatcher's round-robin tiebreaker cycles ties, so N calls
    visit all N devices deterministically. A cold device would otherwise
    pay its compile/capture stall on a mid-game root eval, on the clock
    and outside the chunk clock-guard.

    STRICT: a failure raises. At startup the builder turns that into a clear
    error and a non-zero exit before ``readyok``. Mid-session this factory is
    reached two ways: through ``Engine._rebuild_or_keep`` (``MaxBatch``,
    ``EvalCacheEntries``, the game-boundary health rebuild),
    which catches the raise and keeps the previous evaluator; or as the
    primary rebuild inside a multi-GPU pool install, where the raise unwinds
    to the setoption / health-rebuild transaction, which restores the
    previous configuration. This warms the PRIMARY chain only: the per-device
    pool evaluators are warmed (strictly) by ``_warmup_pucv_evaluator`` in the
    pool factory builder. Skipping silently used to hand a cold or broken
    evaluator to the first ``go``.
    """
    cb = startpos().cboard()
    encoded = encode_cboard(
        cb,
        input_history_encoding=input_history_encoding,
        input_extra_features=input_extra_features,
    )
    directs = direct_evaluators(evaluator)
    chain_source = find_degrade_source(evaluator)
    if directs:
        # Compiled chain: the padded shape set is finite, so warm ALL of it
        # (not the two endpoints) and arm the first-seen-shape guard.
        _warmup_compiled_buckets(
            evaluator, directs, cb=cb, encoded=encoded,
            n_devices=n_devices, compute_relations=compute_relations,
        )
        if chain_source is not None:
            chain_source.arm()
        return
  # Root eval at 1, bucket flushes at 128.
    batches = [1, 128]
  # The evaluator cannot take more than ``max_batch`` rows (the search never
  # submits more), so warm the cap instead of a shape it would refuse. While
  # warmup was best-effort, MaxBatch 64 silently skipped the 128 shape.
    if max_batch is not None:
        batches = sorted({min(int(b), int(max_batch)) for b in batches})
    rel_row = cb.compute_relations() if compute_relations else None
    for batch in batches:
        xs = np.broadcast_to(encoded, (batch, *encoded.shape)).astype(np.float32, copy=True)
        try:
            for _ in range(max(1, int(n_devices))):
                if rel_row is None:
                    evaluator.evaluate_encoded(xs)
                else:
  # Warm WITH relations so compile/cudagraph captures the graph the
  # real search will replay (relations change the traced forward).
                    rels = np.broadcast_to(rel_row, (batch, *rel_row.shape)).copy()
                    evaluator.evaluate_encoded(xs, relations=rels)
            # Compact UCI search uses a distinct compiled forward/gather graph.
            # Warm it before readyok as well; otherwise the first timed move
            # pays max-autotune compilation on the clock even though the dense
            # endpoint above was already warm.
            if (
                rel_row is None
                and bool(getattr(evaluator, "supports_legal_bf16", False))
                and hasattr(evaluator, "evaluate_legal_bf16")
            ):
                legal_one = cb.legal_move_indices().astype(np.int32, copy=False)
                legal_counts = np.full((batch,), legal_one.size, dtype=np.int32)
                legal_flat = np.tile(legal_one, batch)
                for _ in range(max(1, int(n_devices))):
                    evaluator.evaluate_legal_bf16(xs, legal_flat, legal_counts)
        except Exception as exc:
            raise RuntimeError(f"evaluator warmup failed at batch={batch}") from exc
        startup_progress.beat()
    if chain_source is not None:
        chain_source.arm()


def _warmup_compiled_buckets(
    chain, directs, *, cb, encoded, n_devices: int, compute_relations: bool,
) -> None:
    """Run every reachable padded batch shape through ``chain`` on every device.

    The shape set comes from the evaluators' own padding function
    (``DirectGPUEvaluator.reachable_forward_rows`` -> ``compiled_forward_rows``)
    over their full ``max_batch``, which bounds every search path that can
    reach this chain (classic Gumbel leaves, root evals, UseVL, the
    eval cache's misses). Each shape goes through the entry the search uses on
    this chain -- the pinned in-place async path when the chain has one, the
    synchronous path otherwise -- and batch 1 (root evals) always through the
    synchronous one. Already-seen shapes are skipped, so a re-warm of the same
    evaluator costs nothing. STRICT: a failure, or a shape that never reached
    a device, raises before ``readyok``.
    """
    shapes = sorted(set().union(*(ev.reachable_forward_rows() for ev in directs)))
    use_async = supports_inplace_api(chain)
    rel_row = cb.compute_relations() if compute_relations else None
    warm_legal = (
        rel_row is None
        and bool(getattr(chain, "supports_legal_bf16", False))
        and hasattr(chain, "evaluate_legal_bf16")
    )
    labels = ",".join(ev.shape_ledger.label for ev in directs)
    started = time.monotonic()

    def cold(rows: int) -> bool:
        for ev in directs:
            if rows not in ev.shape_ledger.seen():
                return True
            if warm_legal and ev.supports_legal_bf16 and rows not in ev.shape_ledger.seen("legal"):
                return True
        return False

    todo = [r for r in shapes if cold(r)]
    for i, rows in enumerate(todo, 1):
        _bucket_warm_progress(labels, i, len(todo), rows, started)
        try:
            _run_bucket_shape(
                chain, rows, cb=cb, encoded=encoded, rel_row=rel_row,
                use_async=use_async, warm_legal=warm_legal, n_devices=n_devices,
            )
        except Exception as exc:
            raise RuntimeError(f"evaluator warmup failed at batch={rows}") from exc
    # Re-walk the chain: a degrading routing chain may have dropped a device
    # during the warm-up; the strict check covers the devices still in service.
    _verify_and_arm(direct_evaluators(chain) or directs, lambda _ev: None, legal=warm_legal)


def _run_bucket_shape(
    chain, rows: int, *, cb, encoded, rel_row, use_async: bool, warm_legal: bool, n_devices: int,
) -> None:
    """One padded batch shape through ``chain``'s search entry, on every device."""
    xs = np.broadcast_to(encoded, (rows, *encoded.shape)).astype(np.float32, copy=True)
    rels = None if rel_row is None else np.broadcast_to(rel_row, (rows, *rel_row.shape)).copy()
    for _ in range(max(1, int(n_devices))):
        if use_async and rows != 1:
            buf = chain.get_input_buffer(rows, slot=0)
            buf[:] = xs
            if rels is None:
                _pol, _wdl, event = chain.evaluate_inplace_async(rows, slot=0)
            else:
                _pol, _wdl, event = chain.evaluate_inplace_async(rows, slot=0, relations=rels)
            if event is not None:
                event.synchronize()
        elif rels is None:
            chain.evaluate_encoded(xs)
        else:
            chain.evaluate_encoded(xs, relations=rels)
    if warm_legal:
        legal_one = cb.legal_move_indices().astype(np.int32, copy=False)
        legal_counts = np.full((rows,), legal_one.size, dtype=np.int32)
        legal_flat = np.tile(legal_one, rows)
        for _ in range(max(1, int(n_devices))):
            chain.evaluate_legal_bf16(xs, legal_flat, legal_counts)


def below_eval_cache(chain):
    """``chain`` without its ``EncodedEvalCache`` layer(s): what the factory warms.

    The cache dedupes identical rows and answers repeats without a forward, so
    a check run through it would run one batch-1 forward and call every other
    shape verified.
    """
    while isinstance(chain, EncodedEvalCache):
        chain = chain._inner
    return chain


def reverify_compiled_evaluator(
    chain,
    *,
    input_history_encoding: str = "legacy",
    input_extra_features: str | None = None,
    compute_relations: bool = False,
    passes: int = 2,
) -> int:
    """The health re-check's evaluator half: EVERY compiled shape, run again.

    Runs below any eval cache. Unlike the startup warm-up, already-seen shapes
    are not skipped: each reachable padded shape goes through the chain's
    search entry ``passes`` times on every device of a routing chain (a
    cudagraph tree warms a shape on one call and records it on a later one).
    The forwards are COUNTED on each evaluator's shape ledger, and a shape that
    did not really run ``passes`` times on a device still in service fails the
    check, as does any raise. Returns the number of shapes; 0, said plainly,
    when nothing under ``chain`` is compiled (an eager primary, e.g. beside a
    multi-GPU pool), where the real search alone decides.
    """
    target = below_eval_cache(chain)
    directs = direct_evaluators(target) if target is not None else []
    if not directs:
        _println(
            "info string health check: no compiled evaluator under the primary "
            "(eager), so no batch shapes were re-run; the real search decides "
            "(multi-GPU pool workers are covered by the DEGRADED path)"
        )
        return 0
    cb = startpos().cboard()
    encoded = encode_cboard(
        cb,
        input_history_encoding=input_history_encoding,
        input_extra_features=input_extra_features,
    )
    shapes = sorted(set().union(*(ev.reachable_forward_rows() for ev in directs)))
    rel_row = cb.compute_relations() if compute_relations else None
    warm_legal = (
        rel_row is None
        and bool(getattr(target, "supports_legal_bf16", False))
        and hasattr(target, "evaluate_legal_bf16")
    )
    n_devices = len(directs)
    use_async = supports_inplace_api(target)
    want = max(1, int(passes))
    for ev in directs:
        ev.shape_ledger.start_counting()
    counts: dict[int, dict[tuple[str, int], int]] = {}
    def run(rows: int, calls: int) -> None:
        try:
            _run_bucket_shape(
                target, rows, cb=cb, encoded=encoded, rel_row=rel_row,
                use_async=use_async, warm_legal=warm_legal, n_devices=calls,
            )
        except Exception as exc:
            raise RuntimeError(f"evaluator re-check failed at batch={rows}") from exc

    def short(rows: int) -> bool:
        """A live device that has not yet run ``rows`` ``want`` times."""
        for ev in direct_evaluators(target):
            if rows not in ev.reachable_forward_rows():
                continue
            graphs = ["dense"] + (["legal"] if warm_legal and ev.supports_legal_bf16 else [])
            if any(ev.shape_ledger.counted(rows, g) < want for g in graphs):
                return True
        return False

    try:
        for _ in range(want):
            for rows in shapes:
                run(rows, n_devices)
        # The router decides which device takes a call; on a degraded chain (or
        # under any routing) n calls need not reach each live device once. Keep
        # submitting a short shape, one call at a time, up to a bound; a live
        # device still short after that is a failure below.
        for rows in shapes:
            for _ in range(4 * want * n_devices):
                if not short(rows):
                    break
                run(rows, 1)
    finally:
        for ev in directs:
            counts[id(ev)] = ev.shape_ledger.stop_counting()
    live = direct_evaluators(target)  # a device dropped meanwhile is the DEGRADED path
    total = 0
    least: int | None = None
    for ev in live:
        got = counts.get(id(ev), {})
        graphs = ["dense"] + (["legal"] if warm_legal and ev.supports_legal_bf16 else [])
        for rows in ev.reachable_forward_rows():
            for graph in graphs:
                n = got.get((graph, rows), 0)
                if n < want:
                    raise RuntimeError(
                        f"evaluator re-check ran batch={rows} ({graph}) {n}x on "
                        f"{ev.shape_ledger.label}, not {want}x"
                    )
                least = n if least is None else min(least, n)
        total += sum(got.values())
    labels = ",".join(ev.shape_ledger.label for ev in live)
    _println(
        f"info string health check: re-ran {len(shapes)} compiled batch shapes on "
        f"{labels}: {total} real forwards, at least {least} per shape per device"
    )
    return len(shapes)


def clear_eval_caches(root, *, max_depth: int = 6) -> int:
    """Empty every eval cache reachable from ``root`` (the search worker).

    Walks instance attributes of this package's objects (and the lists, tuples
    and dicts holding them) -- the evaluator chain, a multi-GPU pool -- and clears each ``EncodedEvalCache`` / ``PucvEvalCache``;
    empties every cross-ply Gumbel leaf cache of the process too (``mcts/leaf_cache.py``). The
    health check's real search then evaluates on the evaluator instead of being
    answered from evals cached before it broke. Returns the caches cleared.
    """
    # The C Gumbel path's cross-ply leaf caches are kept per network in
    # mcts/leaf_cache.py, not on the worker; empty them all.
    cleared = leaf_cache.clear_all()
    seen: set[int] = set()
    stack: list[tuple[object, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if node is None or id(node) in seen or depth > max_depth:
            continue
        seen.add(id(node))
        if isinstance(node, (EncodedEvalCache, PucvEvalCache)):
            node.clear()
            cleared += 1
            continue
        if isinstance(node, (list, tuple)):
            children = list(node)
        elif isinstance(node, dict):
            children = list(node.values())
        elif type(node).__module__.startswith("chess_anti_engine") and hasattr(node, "__dict__"):
            children = list(vars(node).values())
        else:
            continue
        stack.extend((child, depth + 1) for child in children)
    return cleared


def health_check_evaluator(worker, **kwargs) -> int:
    """The engine's health re-check before its real search: every eval cache
    emptied, then every compiled shape re-run (``reverify_compiled_evaluator``)."""
    cleared = clear_eval_caches(worker)
    if cleared:
        _println(
            f"info string health check: emptied {cleared} eval cache(s) so the "
            "real search runs on the evaluator"
        )
    return reverify_compiled_evaluator(getattr(worker, "_evaluator", None), **kwargs)


def _pucv_warmup_batch_sizes(gather: int) -> list[int]:
    """Endpoint shapes {1, gather} for a NON-padding (eager) pool/RPG worker.

    Used only when the evaluator does not pad (no ``torch.compile``): an eager
    forward has no per-shape compile or CUDA-graph capture, so the endpoints
    just exercise the path. A compiled worker pads every submission through
    ``compiled_forward_rows`` and ``_warmup_pucv_evaluator`` warms its WHOLE
    finite ladder (``reachable_forward_rows(gather)``) instead, so no shape is
    first met on the search clock. Either way every shape is run twice: pass 1
    pays compile / capture, pass 2 is the steady-state timing that seeds the
    pool's stuck-device threshold (``warm_steady_call_s``).
    """
    g = max(1, int(gather))
    return sorted({1, g})


def _warmup_pucv_evaluator(
    evaluator,
    *,
    gather: int,
    input_history_encoding: str = "legacy",
    input_extra_features: str | None = None,
    compute_relations: bool = False,
    strict: bool = False,
) -> float | None:
    """Warm the exact inplace-async shapes used by MultiGpuPucvPool, TWICE.

    Pass 1 runs every shape once (compile / CUDA-graph capture happen here).
    Pass 2 runs the same shapes again and times each call (submit + wait):
    that is the device's steady-state cost, and the slowest pass-2 call is
    returned so the pool can seed its stuck-device threshold from it. Pass-1
    timings are never used -- a compile-inflated seed would make the threshold
    meaningless. Returns None when a non-strict warmup gave up.

    ``strict=True`` re-raises the first failure so multi-GPU factory install
    cannot silently return a cold evaluator that then crashes on the first
    real ``go`` (tournament clock). Non-strict keeps the historical best-
    effort path used by opportunistic warmups.
    """
    cb = startpos().cboard()
    encoded = encode_cboard(
        cb,
        input_history_encoding=input_history_encoding,
        input_extra_features=input_extra_features,
    )
    rel_row = cb.compute_relations() if compute_relations else None
    n_slots = min(2, int(getattr(evaluator, "n_slots", 1)))
    padded = isinstance(evaluator, _RealDirectGPUEvaluator) and evaluator.pads_to_compiled_buckets
    if padded:
        # Compiled pool/RPG worker: it submits 1..gather rows (budget
        # remainders, cache-miss subsets, RPG's batch-1 expansions), padded to
        # a finite ladder. Warm every shape of it on slot 0 and the historical
        # endpoints (1 and the full gather) on both slots, then arm the guard.
        shapes = evaluator.reachable_forward_rows(gather)
        endpoints = {shapes[0], shapes[-1]}
        work = [(b, s) for b in shapes for s in range(n_slots) if s == 0 or b in endpoints]
    else:
        work = [(b, s) for b in _pucv_warmup_batch_sizes(gather) for s in range(n_slots)]
    started = time.monotonic()
    n_shapes = len({b for b, _ in work})
    label = getattr(getattr(evaluator, "shape_ledger", None), "label", "pool")
    steady = 0.0
    for pass_no in (1, 2):
        shape_no = 0
        for batch, slot in work:
            if padded and slot == 0:
                shape_no += 1
                _bucket_warm_progress(f"{label} pass {pass_no}/2", shape_no, n_shapes, batch, started)
            try:
                buf = evaluator.get_input_buffer(batch, slot=slot)
                buf[:] = np.broadcast_to(encoded, (batch, *encoded.shape))
                t0 = time.monotonic()
                if rel_row is None:
                    _pol, _wdl, event = evaluator.evaluate_inplace_async(batch, slot=slot)
                else:
                    rels = np.broadcast_to(rel_row, (batch, *rel_row.shape)).copy()
                    _pol, _wdl, event = evaluator.evaluate_inplace_async(
                        batch, slot=slot, relations=rels,
                    )
                if event is not None:
                    event.synchronize()
                startup_progress.beat()
                if pass_no == 2:
                    steady = max(steady, time.monotonic() - t0)
            except Exception:
                if strict:
                    raise
                return None
    if padded:
        _verify_and_arm([evaluator], lambda _ev: gather)
    return steady


def _load_models(checkpoint: str, devices: list[str]):
    """Load one model per device. Cached at startup and reused across
    evaluator rebuilds (e.g., when the UCI ``MaxBatch`` option changes)."""
    if len(devices) > 1:
  # Parallel load — each is hundreds of MB of weight copy + CUDA init.
        # The loader threads ran torch (CUDA init): wait for their OS threads too.
        with os_joined(concurrent.futures.ThreadPoolExecutor(max_workers=len(devices))) as pool:
            return list(pool.map(
                lambda d: load_model_from_checkpoint(checkpoint, device=d),
                devices,
            ))
    return [load_model_from_checkpoint(checkpoint, device=devices[0])]


def _make_evaluator_factory(
    models, devices,
    *, compile_mode: str | None = None,
    device_startup_timeout_s: float | None = None,
):
    """Return a ``build(max_batch) -> evaluator`` closure. The models are
    captured once at startup; each call constructs fresh evaluator
    wrappers at the new max_batch and warms them at the shapes the
    search will actually hit.

    ``compile_mode`` (e.g. ``"reduce-overhead"``) wraps the model with
    ``torch.compile`` before warmup. Compile + cudagraph capture must happen
    on the same thread that later replays the graph. In UCI the search itself
    runs on worker threads, so compiled evaluators go through
    ``CUDAOwnerDispatcher``'s owner thread; eager ones keep the direct inplace
    evaluator path.
    """
    input_history_encoding = str(getattr(models[0], "input_history_encoding", "legacy"))
    input_extra_features = str(getattr(models[0], "input_extra_features", "v1"))
    use_relations = bool(getattr(models[0], "use_dynamic_relations", False))
    compact_bf16 = os.environ.get("CAE_UCI_COMPACT_BF16", "0") == "1"

    def build(
        max_batch: int,
        eval_cache_entries: int = 0,
        *,
        primary_only: bool = False,
    ):
        """Build a primary (root) evaluator stack.

        ``primary_only=True`` forces a single-device stack on ``devices[0]``
        even when multiple devices were loaded. Used when the multi-GPU PUCV
        pool owns search concurrency — root eval only needs one device, and
        building MultiGPUDispatcher *plus* pool factories was ≈2× per-device
        evaluator/buffer/cudagraph memory after auto-enable made the pool
        the multi-device default.
        """
        _release_cached_device_memory(devices)
        active_models = models
        active_devices = devices
        if primary_only and len(devices) > 1:
            active_models = models[:1]
            active_devices = devices[:1]

        # Multi-device routing chain: the multi-GPU compile-mode override
        # (CAE_UCI_MULTI_GPU_COMPILE_MODE) applies here as on the pool, and a
        # device listed twice gets CUDA graphs on its first listing only.
        multi = len(active_devices) > 1
        base_mode = (
            resolve_multi_gpu_compile_mode(compile_mode, len(active_devices), announce=False)
            if multi else compile_mode
        )

        chain_labels: list[str] = []
        if multi:
  # A rebuild after a device wedged this session leaves that device out
  # (building on it would likely hang until the startup timeout), announced.
            all_labels = device_labels(active_devices)
            keep = [k for k, lab in enumerate(all_labels) if wedge.wedged_earlier(lab) is None]
            chain_labels = all_labels
            if keep and len(keep) < len(all_labels):
                for k, lab in enumerate(all_labels):
                    if k not in keep:
                        _println(
                            f"info string WARNING multi-GPU DEGRADED: device {lab} left out of "
                            f"the rebuild: it wedged earlier this session ({wedge.wedged_earlier(lab)})"
                        )
                active_models = [active_models[k] for k in keep]
                active_devices = [active_devices[k] for k in keep]
                chain_labels = [all_labels[k] for k in keep]

        def assemble(modes: list[str | None]):
            """(evaluator, warm_target) for one compile mode per device."""
            compiled_models = []
            for m, mode in zip(active_models, modes):
                if mode:
                    import torch
                    from typing import cast
                    compiled_models.append(cast("torch.nn.Module", torch.compile(m, mode=mode)))
                else:
                    compiled_models.append(m)
            if len(active_devices) > 1:
                evaluators = []
                for m, d, mode, lab in zip(compiled_models, active_devices, modes, chain_labels):
  # Compiled evaluators pad every forward to the bucket ladder so the shape
  # set is finite and warmup can cover all of it (``_warmup_compiled_buckets``).
  # Eager evaluators forward exact counts, exactly as before. Passed only when
  # on, so evaluator stand-ins without the parameter keep working.
                    pad_kw = _pad_kw(mode)
                    ev = DirectGPUEvaluator(
                        m, device=d, max_batch=max_batch, n_slots=2,
                        input_bf16=compact_bf16, legal_bf16=compact_bf16,
                        **pad_kw,
                    )
                    _label_evaluator(ev, lab)
                    evaluators.append(ev)
  # The degrading dispatcher: a device that raises or stops answering is
  # dropped (announced) and its batch redone on another; during the warm-up
  # below a call may take up to the device startup timeout.
                evaluator = DegradingMultiGPUDispatcher(
                    evaluators, labels=list(chain_labels), devices=[str(d) for d in active_devices],
                    startup_timeout_s=device_startup_timeout_s,
                )
            else:
                pad_kw = _pad_kw(modes[0])
                evaluator = DirectGPUEvaluator(
                    compiled_models[0], device=active_devices[0],
                    max_batch=max_batch, n_slots=2, input_bf16=compact_bf16, legal_bf16=compact_bf16,
                    **pad_kw,
                )
  # Always wrap in ThreadSafeGPUDispatcher: the search thread and the
  # engine's own calls (root eval, health checks) may meet here. The lock
  # is uncontended at one caller -- overhead is ~10ns.
                evaluator = ThreadSafeGPUDispatcher(evaluator)
  # A persistent owner thread is mandatory for compiled evaluators: CUDA graph
  # capture and replay need to stay on the same thread. It forwards the direct
  # evaluator's pinned in-place API.
            if compile_mode is not None:
                evaluator = CUDAOwnerDispatcher(evaluator)
  # Warm BELOW the eval cache: EncodedEvalCache dedupes identical rows and
  # serves full-hit batches without touching the inner evaluator, so warming
  # through it would compile/capture only the first call's shape on one
  # device and leave every other shape/device cold. Warming the pre-cache
  # chain still runs on the persistent owner thread (the thread that
  # replays cudagraphs in real searches).
            warm_target = evaluator
            if eval_cache_entries > 0:
                evaluator = EncodedEvalCache(
                    evaluator, max_entries=int(eval_cache_entries),
  # The model, not the evaluator stack: it is what declares the
  # encoding, and reading it live means a reload behind the
  # evaluator cannot serve entries built under the old one.
                    encoding_source=models[0],
                )
            return evaluator, warm_target

        def warm(warm_target) -> None:
            _warmup_evaluator(
                warm_target,
                n_devices=len(active_devices), max_batch=max_batch,
                input_history_encoding=input_history_encoding,
                input_extra_features=input_extra_features,
                compute_relations=use_relations,
            )

        modes = graph_modes_per_device(base_mode, active_devices) if multi else [base_mode]
        if multi:
            _announce_repeated_devices(chain_labels, modes, base_mode)
        evaluator, warm_target = assemble(modes)
        failure: str | None = None
        try:
            warm(warm_target)
        except Exception as exc:
            # A failed build must not live on: its owner thread references the
            # whole chain (pinned buffers, per-device call threads) forever.
            _close_chain(evaluator)
            if not (multi and any(m in _CUDAGRAPH_COMPILE_MODES for m in modes)):
                raise
            failure = _one_line(exc)
        if failure is not None:
            # The fallback the multi-GPU announcement promises, on the chain
            # too: rebuild every device without CUDA graphs, said once.
            _println(
                f"info string multi-GPU: cudagraph warmup failed on the routing chain "
                f"({failure}); rebuilding it with compile mode {_MULTI_GPU_NO_CUDAGRAPH_MODE!r}"
            )
            evaluator, warm_target = assemble([_MULTI_GPU_NO_CUDAGRAPH_MODE] * len(active_devices))
            try:
                warm(warm_target)
            except Exception:
                _close_chain(evaluator)
                raise
            _println(
                f"info string multi-GPU: routing chain fell back to compile mode "
                f"{_MULTI_GPU_NO_CUDAGRAPH_MODE!r}"
            )
        return evaluator
    return build


def _make_multi_gpu_pucv_factory_builder(
    models,
    devices,
    *,
    compile_mode: str | None = None,
):
    """Return ``build(max_batch) -> list[factory]`` for MultiGpuPucvPool.

    Each factory compiles, constructs, and warms its evaluator on the pool
    worker thread that will later run search. Compile+warmup is serialized
    across workers (see ``_MULTI_GPU_COMPILE_LOCK``). The requested mode,
    CUDA graphs included, is kept for the first listing of each physical
    device; a device listed again builds without CUDA graphs
    (``graph_modes_per_device``): one device's compiled graphs replay through
    one cudagraph tree manager, which two concurrent workers cannot share.
    """
    input_history_encoding = str(getattr(models[0], "input_history_encoding", "legacy"))
    input_extra_features = str(getattr(models[0], "input_extra_features", "v1"))
    use_relations = bool(getattr(models[0], "use_dynamic_relations", False))
    compact_bf16 = os.environ.get("CAE_UCI_COMPACT_BF16", "0") == "1"
    # Resolve once at builder construction so every factory agrees and we
    # only emit the downgrade notice once (not once per device per rebuild).
    effective_compile_mode = resolve_multi_gpu_compile_mode(
        compile_mode, len(devices), announce=True,
    )
    labels = device_labels(devices)
    device_modes = graph_modes_per_device(effective_compile_mode, devices)
    if len(devices) > 1:
        _announce_repeated_devices(labels, device_modes, effective_compile_mode)

    def build(max_batch: int, gather: int):
        effective_gather = min(max(1, int(gather)), int(max_batch))
        factories = []
        for model, device, label, device_mode in zip(models, devices, labels, device_modes):
            def make_one(m=model, d=device, lab=label, mode=device_mode):
  # Bind this pool worker thread to its device BEFORE compile /
  # construction / warmup: threads inherit current-device cuda:0.
  # cpu devices (tests) skip set_device.
                import torch
                bootstrap_cudagraph_tls()
                # Multi-device compile reuses dynamo guards that key on
                # device index; raise the recompile ceiling so GPU 1..N-1
                # don't fall off the cache after GPU 0's shapes.
                try:
                    import torch._dynamo
                    torch._dynamo.config.cache_size_limit = max(
                        int(torch._dynamo.config.cache_size_limit),
                        64,
                    )
                except Exception:
                    pass
                dev = torch.device(d)
                if dev.type == "cuda":
  # bare "cuda" yields index None; `or 0` collapses None/0 to the default device.
                    torch.cuda.set_device(dev.index or 0)
                with _MULTI_GPU_COMPILE_LOCK:
                    # Under the turn: no other worker is capturing meanwhile.
                    _release_cached_device_memory([d])
                    if mode and _MULTI_GPU_COMPILE_LOCK.revoked_holder_running():
  # A device timed out holding this turn may still be compiling: compiling here
  # too would be the concurrent compile the turn exists to prevent. Build eager
  # (no Inductor compile, no CUDA-graph capture), announced.
                        _println(
                            f"info string WARNING multi-GPU DEGRADED: device {lab} builds without "
                            f"torch.compile (eager, slower): a device timed out at startup "
                            "may still be compiling"
                        )
                        mode = None
                    evaluator = _compile_and_warm_pucv_evaluator(
                        m, d,
                        max_batch=max_batch,
                        gather=effective_gather,
                        compile_mode=mode,
                        compact_bf16=compact_bf16,
                        input_history_encoding=input_history_encoding,
                        input_extra_features=input_extra_features,
                        use_relations=use_relations,
                        label=lab,
                    )
                return evaluator

            factories.append(make_one)
        return factories

    return build


def _compile_and_warm_pucv_evaluator(
    model,
    device: str,
    *,
    max_batch: int,
    gather: int,
    compile_mode: str | None,
    compact_bf16: bool,
    input_history_encoding: str,
    input_extra_features: str,
    use_relations: bool,
    label: str | None = None,
):
    """Compile + strict-warmup one multi-GPU worker evaluator.

    Caller holds ``_MULTI_GPU_COMPILE_LOCK`` and has already bound the
    CUDA device + bootstrapped cudagraph TLS. On cudagraph-mode warmup
    failure, retries once with ``_MULTI_GPU_NO_CUDAGRAPH_MODE`` so a
    single bad graph capture cannot take the whole tournament offline.
    """
    from typing import cast

    import torch

    modes: list[str | None]
    if compile_mode in _CUDAGRAPH_COMPILE_MODES:
        modes = [compile_mode, _MULTI_GPU_NO_CUDAGRAPH_MODE]
    else:
        modes = [compile_mode]
    name = label or str(device)

    for i, mode in enumerate(modes):
        failure: str | None = None
        try:
            if mode:
                compiled = cast(
                    "torch.nn.Module",
                    torch.compile(model, mode=mode),
                )
            else:
                compiled = model
            evaluator = DirectGPUEvaluator(
                compiled, device=device, max_batch=max_batch, n_slots=2,
                input_bf16=compact_bf16, legal_bf16=compact_bf16, **_pad_kw(mode),
            )
            _label_evaluator(evaluator, name)
            steady = _warmup_pucv_evaluator(
                evaluator,
                gather=gather,
                input_history_encoding=input_history_encoding,
                input_extra_features=input_extra_features,
                compute_relations=use_relations,
                strict=True,
            )
            if isinstance(steady, float):
                evaluator.warm_steady_call_s = steady
            if i > 0:
                _println(
                    f"info string multi-GPU: cudagraph warmup failed on "
                    f"{name}; fell back to compile mode {mode!r}"
                )
            return evaluator
        except BaseException as exc:
            if i + 1 >= len(modes):
                raise
            failure = _one_line(exc)
        # Outside the handler: the failed attempt's evaluator (referenced by
        # the traceback) is released before the retry builds another.
        evaluator = None
        _println(
            f"info string multi-GPU: compile/warmup failed on "
            f"{name} with mode {mode!r}: {failure}; retrying "
            f"{modes[i + 1]!r}"
        )
    raise AssertionError("unreachable: the last mode returns or raises")


def _build_engine(
    *,
    evaluator,
    primary_device: str,
    chunk_sims: int,
    topk: int,
    c_scale: float = 0.025,  # UCI/high-sim tuned default (was 0.1); see --c-scale help
    c_visit: float = 50.0,
    c_puct: float = 2.5,
    cpuct_factor: float = 3.89,
    cpuct_base: float = 38739.0,
    fpu_reduction: float = 1.2,
  # Gumbel root/descent split (legacy defaults; see main()'s --c-visit-root etc.)
    c_visit_root: float = -1.0,
  # Root-ONLY LOG value-transform (UCI default; the descent transform is fixed
  # linear -- its three knobs were deleted, see GumbelConfig).
  # Linear root q_scale=c_scale*(c_visit_root+max_visit) EXPLODES with max_visit
  # (~25000 at 1M nodes) -> the root saturates sigma(q) and blindly trusts the
  # overconfident value head, so deeper search REVERSES (audit: +3.8cp at 32k).
  # Log q_scale=c_scale_root*log1p(c_visit_root+max_visit) stays ~100 from 256 to
  # millions of nodes -> sim-invariant scaling (the TCEC regret curve keeps
  # dropping). Verified no-op/improvement 256->16k, fixes the 32k reversal.
    c_scale_root: float = 7.0,
    q_visit_exp_root: float = -1.0,
  # Search-time policy-prior temperature (UCI `PolicyTemperature`). 1.0 is a
  # no-op; it had no plumbing here at all before, which is why no play-path
  # config could set it. != 1.0 drops the compact-legal bf16 leaf transport;
  # the ~1.9x that was long quoted for it is a DIRECT-evaluator number that did
  # not reproduce on the broker path (0.87-1.01x) — see docs/operations.md
  # "The cost of PolicyTemperature != 1.0".
    policy_temp: float = 1.0,
    halving_div: int = 2,
  # Root Gumbel-noise strength (UCI `GumbelScale`). 0 = the deterministic
  # search every prior build ran.
    root_noise_scale: float = 0.0,
  # What the net sees before the oldest known position (UCI `HistoryFill`).
    history_fill: bool = True,
  # Search-time twofold rule (UCI `RepetitionDraw`, #1581); None = the rule of
  # the search that is built (`default_repetition_draw`).
    repetition_draw: str | None = None,
  # Completed-Q spread floor (UCI `QSpreadFloor`, #1582); 1e-8 = legacy.
    q_spread_floor: float = 1e-8,
  # The descent's own-value rule (UCI `InteriorRawValue`); False = W/N.
    interior_raw_value: bool = False,
    vloss_weight: int,
    pucv_vloss_mode: int,
    max_batch: int,
    vl_gather: int,
    eval_cache_entries: int,
    use_multi_gpu_pucv: bool,
    use_root_parallel_gumbel: bool = False,
    devices: tuple[str, ...] | None = None,
    input_history_encoding: str = "legacy",
    input_extra_features: str = "v1",
    policy_encoding: str = "lc0_1858",
    compute_relations: bool = False,
    rebuild_evaluator=None,
    rebuild_multi_gpu_pucv_factories=None,
    options: EngineOptions | None = None,
    gil_profile: bool = False,
    device_startup_timeout_s: float | None = None,
    verify_evaluator=None,
) -> Engine:
    if repetition_draw is None:
        pool = rebuild_multi_gpu_pucv_factories is not None and (use_multi_gpu_pucv or use_root_parallel_gumbel)
        repetition_draw = default_repetition_draw(classic=not pool)
    worker = SearchWorker(
        evaluator,
        device=primary_device,
        gumbel_cfg=GumbelConfig(
            simulations=chunk_sims,
            topk=topk,
            c_scale=c_scale,
            c_visit=c_visit,
            c_puct=c_puct,
            cpuct_factor=float(cpuct_factor),
            cpuct_base=float(cpuct_base),
            fpu_reduction=fpu_reduction,
            c_visit_root=c_visit_root,
            c_scale_root=c_scale_root,
            q_visit_exp_root=q_visit_exp_root,
            policy_temp=policy_temp,
            halving_div=halving_div,
            repetition_draw=str(repetition_draw),
            q_spread_floor=float(q_spread_floor),
            interior_raw_value=bool(interior_raw_value),
            add_noise=False,
            input_history_encoding=input_history_encoding,
            input_extra_features=input_extra_features,
            policy_encoding=policy_encoding,
            compute_relations=compute_relations,
        ),
        chunk_sims=chunk_sims,
        vloss_weight=vloss_weight,
        pucv_vloss_mode=pucv_vloss_mode,
        eval_cache_entries=eval_cache_entries,
    )
    try:
        # Every pool install (now and on later rebuilds) times out a device
        # whose build makes no progress, instead of hanging before readyok.
        worker.set_device_startup_timeout(device_startup_timeout_s)
        worker.set_root_noise_scale(root_noise_scale)
        worker.set_history_fill(history_fill)
        # Same default Engine applies when options is None; resolved here too so
        # the RPG install below reads concrete knobs.
        opts = options if options is not None else EngineOptions()
        engine = Engine(
            worker,
            rebuild_evaluator=rebuild_evaluator,
            rebuild_multi_gpu_pucv_factories=rebuild_multi_gpu_pucv_factories,
            search_devices=devices,
            options=opts,
            gil_profile=gil_profile,
            verify_evaluator=verify_evaluator,
        )
      # The two multi-GPU modes are mutually exclusive; the gumbel branch reuses
      # the same per-device evaluator factories as the pucv pool (identical
      # evaluator interface + warmup; only the search orchestration differs).
        if use_root_parallel_gumbel and rebuild_multi_gpu_pucv_factories is not None:
            effective_gather = min(vl_gather, max_batch)
            factories = rebuild_multi_gpu_pucv_factories(max_batch, effective_gather)
            if len(factories) >= 2:
                worker.install_root_parallel_gumbel(
                    factories, gather=effective_gather, as_factories=True,
                    devices=list(devices) if devices else None,
                    info_string_cb=_emit_info_string,
                    open_vpa=int(opts.rpg_open_vpa),
                    min_vpa=int(opts.rpg_min_vpa),
                    min_keep=int(opts.rpg_min_keep),
                    open_budget_frac=float(opts.rpg_open_budget_frac),
                )
        elif use_multi_gpu_pucv and rebuild_multi_gpu_pucv_factories is not None:
            effective_gather = min(vl_gather, max_batch)
            factories = rebuild_multi_gpu_pucv_factories(max_batch, effective_gather)
            if len(factories) >= 2:
                worker.install_multi_gpu_pucv(
                    factories, gather=effective_gather, as_factories=True,
                )
      # The primary is guarded beside a multi-GPU pool: warm its call thread now
      # (one measured call, before readyok) -- not on the first move's clock.
        warm = getattr(worker, "warm_primary_runner", None)
        if callable(warm):
            warm()
      # Advertise what was BUILT, not what EngineOptions happens to default to.
      # These knobs arrive as CLI args and land on the worker; the handshake reads
      # EngineOptions. Copying worker -> options here makes the worker the single
      # direction of truth, so `--c-scale 0.3` can never be advertised as 0.025.
      #
      # AFTER the pool installs, not before: `realized_search_values` answers the
      # PUCT family off the installed descent object, so a copy taken before
      # `install_root_parallel_gumbel` reads the classic-Gumbel config and then
      # advertises it for a search that is about to run on the RPG pool's.
        for _opt in SEARCH_OPTIONS:
            opts.set_search_value(_opt.field, worker.realized_search_values()[_opt.field])
      # Startup flags with no path-specific warning of their own: say NO EFFECT
      # when the realized path (pool installed above) cannot read them, or which
      # part of the search it does read them in.
        engine.announce_inert_startup_options(("repetition_draw", "interior_raw_value", "history_fill"))
        return engine
    except BaseException:
        # The caller retains the primary until a complete Engine is returned.
        # No search has started; retire only the partial worker's owned helpers.
        with contextlib.suppress(BaseException):
            worker.close(close_evaluator=False)
        raise


def _pick_device(arg: str) -> str:
    if arg != "auto":
        return arg
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _resolve_use_multi_gpu_pucv(
    flag: bool | None, n_devices: int, *, announce: bool = True,
) -> bool:
    """Decide whether the multi-GPU PUCV pool is active at startup.

    With one device the pool cannot install (needs >= 2 factories) — always
    False, keeping single-device behavior identical. With multiple devices
    the pool is the only path that runs the GPUs concurrently: the routing
    chain (one search thread over MultiGPUDispatcher) calls the inner
    evaluator synchronously, so
    exactly one GPU is busy at a time — worse than a single device once
    cache behavior is counted. Hence:

    - ``flag`` unset (None): AUTO-ENABLE the pool and say so on stderr.
    - ``flag`` explicitly False: honor it, but warn LOUDLY — the serialized
      routing path is a debugging configuration, not a performance one.
    """
    if n_devices <= 1:
        return False
    if flag is None:
        if announce:
            print(
                f"info: {n_devices} devices and UseMultiGpuPUCV not set — "
                "auto-enabling the multi-GPU PUCV pool (without it the routing "
                "dispatcher serializes GPU work; pass --no-multi-gpu-pucv to "
                "force that debug path)",
                file=sys.stderr, flush=True,
            )
        return True
    if not flag:
        if announce:
            print(
                "WARNING: --no-multi-gpu-pucv with multiple devices — the "
                "routing dispatcher's single submitter runs the GPUs ONE CALL "
                "AT A TIME (serialized, at or below single-GPU throughput). "
                "This configuration is for debugging only.",
                file=sys.stderr, flush=True,
            )
        return False
    return True


def _resolve_multi_gpu_startup(
    search_parallel: str, pucv_flag: bool | None, n_devices: int,
) -> tuple[bool, bool, bool]:
    """Return ``(root_gumbel, pucv_fallback, active_pucv)``.

    The two pools are mutually exclusive, but retaining the PUCV intent while
    root Gumbel is active lets a later UCI ``SearchParallel=pucv`` switch
    restore concurrent multi-GPU search instead of the serialized dispatcher.

    A multi-device mode asked for EXPLICITLY on one device cannot be honoured
    (both pools need at least two device factories) and refuses to start --
    running classic Gumbel under a flag that names another search is the
    silent fallback this engine does not do. ``--search-parallel pucv`` is the
    default, so only ``gumbel`` counts as asked for.
    """
    if n_devices <= 1:
        asked = [
            flag for flag, on in (
                ("--multi-gpu-pucv", pucv_flag is True),
                ("--search-parallel gumbel", search_parallel == "gumbel"),
            ) if on
        ]
        if asked:
            raise SystemExit(
                f"{' and '.join(asked)} with {n_devices} device: the multi-GPU "
                "search pools need --devices with at least two entries, and "
                "this engine does not fall back silently to classic Gumbel. "
                "Drop the flag for the single-device search, or list two or "
                "more --devices. Refusing to start."
            )
    root_gumbel = search_parallel == "gumbel" and n_devices > 1
    pucv_fallback = _resolve_use_multi_gpu_pucv(
        pucv_flag, n_devices, announce=not root_gumbel,
    )
    return root_gumbel, pucv_fallback, pucv_fallback and not root_gumbel


def _startup_timeout_arg(value: str) -> float | None:
    """``--device-startup-timeout``: seconds > 0, or 0 for no limit."""
    try:
        n = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number of seconds") from exc
    if not math.isfinite(n) or n < 0:
        raise argparse.ArgumentTypeError(f"{value!r} must be >= 0 (0 = no limit)")
    return None if n == 0 else n


def _chunk_sims_arg(value: str) -> int:
    """``--chunk-sims``: reject a chunk the int32 tree-id headroom cannot cover
    (the same ceiling as the ``ChunkSims`` spin option)."""
    n = int(value)
    if n > MAX_CHUNK_SIMS:
        raise argparse.ArgumentTypeError(f"{n} exceeds the maximum {MAX_CHUNK_SIMS}")
    return n


def _build_parser() -> argparse.ArgumentParser:
    """The CLI. Split out of ``main`` so a test can read the REAL defaults.

    ``_seed_search_options_from_args`` claims every registry option is seeded
    from a named argparse ``dest``; that claim is only checkable if the parser
    can be built without running the engine.
    """
    p = argparse.ArgumentParser(prog="chess-anti-engine-uci")
    p.add_argument("--selfcheck", action="store_true",
                   help="verify this install (torch/GPU, C extensions, optional --checkpoint/"
                        "--syzygy, a UCI exchange) and exit; see --selfcheck --help")
  # --checkpoint is required, but we accept DEEPFIN_CKPT as the default so
  # the `deepfin` console-script entry point (from pyproject.toml) can be
  # launched as a bare executable by chess GUIs that don't pass CLI args.
    p.add_argument("--checkpoint", default=os.environ.get("DEEPFIN_CKPT"),
                   help="path to trainer.pt or checkpoint dir (falls back to $DEEPFIN_CKPT)")
    p.add_argument("--device", default="auto", help="cpu|cuda|cuda:N (default: auto)")
    p.add_argument("--devices", default=None,
                   help="comma-separated device list for multi-GPU (e.g. 'cuda:0,cuda:1'). Overrides --device.")
  # Defaults from the 2026-04-21 bench sweep (bench_uci_engine.py --sweep):
  # chunk=512/topk=32/mb=1024 gave ~7.3x startpos nps vs 32/16/32. Chunk cap
  # of 512 (not the full node budget) keeps `stop` latency under ~400ms on
  # single-game CUDA searches.
    p.add_argument("--chunk-sims", type=_chunk_sims_arg, default=2048,
                   help="sims per start_gumbel_sims call (default: 2048). Higher = fuller GPU batches "
                        "(more NPS) at the cost of coarser stop/abort latency; 2048 favours throughput "
                        "for long time controls while leaving ample chunks per move for the abort.")
    p.add_argument("--topk", type=int, default=PLAY_SEARCH_DEFAULTS["topk"], help="Gumbel root candidates (default: 32)")
    p.add_argument("--c-scale", type=float, default=PLAY_SEARCH_DEFAULTS["c_scale"],
                   help="Gumbel value-transform scale in sigma(q): lower leans on the prior "
                        "policy, higher trusts the search Q more. Default 0.025 — tuned "
                        "2026-06-16 (was 0.1; +270 Elo). q_scale=c_scale*(c_visit+max_visit) "
                        "explodes at high sims, so 0.1 over-trusted the overconfident value head.")
    p.add_argument("--c-visit", type=float, default=PLAY_SEARCH_DEFAULTS["c_visit"], help="Gumbel c_visit constant (default: 50.0)")
    p.add_argument(
        "--policy-temp", type=float, default=float(PLAY_SEARCH_DEFAULTS["policy_temp"]),
        help="search-time temperature on the policy PRIOR (logits/T) before it "
             "seeds the tree. >1 softens, <1 sharpens, 1.0 (default) = no-op. "
             "Also UCI `PolicyTemperature`, range 0.5-5.0. != 1.0 disables the "
             "compact-legal bf16 leaf transport; the ~1.9x that cost was long "
             "quoted at was measured on the DIRECT evaluator (which has no bf16 "
             "transport to lose) and did NOT reproduce on the broker path "
             "(0.87-1.01x) — measure on your own transport, do not budget 1.9x. "
             "NOT policy_target_temp, which is a training-time knob on the "
             "policy TARGET and never runs during play.",
    )
    p.add_argument(
        "--repetition-draw", choices=tuple(REPETITION_DRAW_RULES),
        default=None,
        help="Search-time twofold rule (#1581): in_tree_twofold (lc0, the "
             "default: only an occurrence at or after the root is a draw) or "
             "any_twofold (legacy, the default when a multi-GPU pool starts: an "
             "earlier occurrence anywhere in the game, pre-root "
             "history included). The PUCT descents (UseVL, "
             "multi-GPU PUCT, root-parallel's intra-candidate search) keep "
             "any_twofold. Off classic Gumbel it reaches only the classic-"
             "Gumbel searches a go is routed to (`go ... searchmoves`, and on "
             "UseVL / multi-GPU PUCT the `go mate` hunt) and, on "
             "those two, the later gos that search a carried tree such a "
             "search rebuilt; which notice an option gets ignores that routing, "
             "so root-parallel's says NO EFFECT. On those two, under "
             "in_tree_twofold `go mate` hunts for a shorter mate only on a "
             "carried tree such a search rebuilt. "
             "Also UCI `RepetitionDraw`.",
    )
    p.add_argument(
        "--q-spread-floor", type=float, default=1e-8,
        help="Floor on the completed-Q spread the min-max rescale divides by "
             "(#1582). 1e-8 (default) is the legacy epsilon. Also UCI "
             "`QSpreadFloor`.",
    )
    p.add_argument(
        "--interior-raw-value", action="store_true",
        help="In the descent, complete unvisited moves from the node's raw "
             "network value (Gumbel MuZero paper, mctx) instead of its running "
             "mean W/N (default). Classic Gumbel only. Also UCI "
             "`InteriorRawValue`.",
    )
    p.add_argument(
        "--halving-div", type=int, default=2,
        help="Gumbel sequential-halving divisor: each round keeps "
             "ceil(n_cands/div). 2 = standard halving (default). Also UCI "
             "`HalvingDiv`.",
    )
    p.add_argument(
        "--gumbel-scale", type=float, default=0.0,
        help="root Gumbel-noise strength for match play (default 0.0 = the "
             "deterministic search every prior build ran). >0 re-enables root "
             "noise at that strength for opening diversity. Also UCI "
             "`GumbelScale`.",
    )
    p.add_argument(
        "--history-fill", action=argparse.BooleanOptionalAction, default=True,
        help="While fewer than seven earlier positions are known (a bare FEN, "
             "the first moves after a book FEN), show the network the oldest "
             "known position in the missing history frames, as lc0 does "
             "(default). --no-history-fill leaves them empty, as every earlier "
             "build did. Input planes only; repetitions and the 50-move clock "
             "are not touched. Also UCI `HistoryFill`.",
    )
  # PUCT-descent knobs (UseVL / multi-GPU PUCV). They do NOT reach the
  # Gumbel search -- see mcts.gumbel.INERT_GUMBEL_KNOBS -- which is why their
  # defaults come from PLAY_PUCT_DEFAULTS and not PLAY_SEARCH_DEFAULTS.
    p.add_argument(
        "--c-puct", type=float, default=PLAY_PUCT_DEFAULTS["c_puct"],
        help="PUCT init (Lc0 CPuct, default: 1.75). With --cpuct-factor>0 this is "
             "the init term in c(N)=c_puct+factor*log((N+base)/base). PUCT descents "
             "only -- inert in the Gumbel search.",
    )
    p.add_argument(
        "--cpuct-factor", type=float,
        default=float(PLAY_PUCT_DEFAULTS["cpuct_factor"]),
        help="Lc0 CPuctFactor (default: 3.89). 0 = fixed c_puct (no log ramp). "
             "PUCT descents only -- inert in the Gumbel search.",
    )
    p.add_argument(
        "--cpuct-base", type=float,
        default=float(PLAY_PUCT_DEFAULTS["cpuct_base"]),
        help="Lc0 CPuctBase in log((N+base)/base) (default: 38739). PUCT descents "
             "only -- inert in the Gumbel search.",
    )
    p.add_argument("--fpu-reduction", type=float, default=PLAY_PUCT_DEFAULTS["fpu_reduction"],
                   help="first-play-urgency reduction for unvisited children "
                        "(default: 0.33). PUCT descents only -- inert in the Gumbel search.")
  # Gumbel root/descent split params (merged dormant in #68; C path only —
  # run_gumbel_root_many_c). All default to legacy: a GumbelConfig built with
  # the defaults below reproduces the pre-#68 single-floor/linear behavior.
    p.add_argument("--c-visit-root", type=float, default=PLAY_SEARCH_DEFAULTS["c_visit_root"],
                   help="Gumbel root-halving c_visit override (value-transform floor at the "
                        "root sequential-halving site only; descent keeps --c-visit). A large "
                        "root floor (900, default) makes one c_scale fit every sim count's root "
                        "q_scale — the root/descent SPLIT that fixes search scaling (avoidable "
                        "regret +33%% vs legacy on the audit set; value scales coherently with "
                        "depth). <0 = use --c-visit at both sites (legacy, no split).")
    p.add_argument("--c-scale-root", type=float, default=PLAY_SEARCH_DEFAULTS["c_scale_root"],
                   help="ROOT-ONLY c_scale (descent keeps --c-scale). Pairs with "
                        "--q-visit-exp-root<0 for a LOG root q_scale=c_scale_root*log1p(c_visit_root"
                        "+max_visit), which needs a large c_scale (~7) vs the tiny descent (~0.025). "
                        "<0 = use --c-scale at the root too (legacy linear).")
    p.add_argument("--q-visit-exp-root", type=float, default=PLAY_SEARCH_DEFAULTS["q_visit_exp_root"],
                   help="ROOT-ONLY value-transform exponent (the descent is fixed linear). DEFAULT "
                        "-1 = LOG slow-growth: linear root q_scale explodes ~25000 at 1M nodes and "
                        "saturates sigma(q) (deeper search reverses, +3.8cp@32k audit); log stays "
                        "~100 from 256 to millions of nodes (sim-invariant). >=90 = LINEAR root.")
    p.add_argument("--max-batch", type=int, default=1024,
                   help="DirectGPUEvaluator max batch (default: 1024). Must be >= expected leaf count per wavefront.")
    p.add_argument("--eval-cache-entries", type=int, default=0,
                   help="LRU entries for encoded eval caches, including single-thread PUCV (default: 0/off). "
                        "NOT free: the encoded-row cache hashes every 44.8 KB row and assembles "
                        "outputs per row (~55-75 us/row of CPU, hit or miss), and on the "
                        "classic chain it gives up the zero-copy in-place path. It pays "
                        "only when a hit saves more evaluator time than that; measure first.")
    p.add_argument("--abort-factor", type=float, default=1.0,
                   help="visit-margin early-abort aggressiveness (Lc0 smart-pruning factor): "
                        "1.0 = ~provable bound (default); < 1.0 aborts earlier to bank time")
    p.add_argument("--time-budget-scale", type=float, default=1.0,
                   help="per-move time-budget multiplier (default: 1.0). > 1.0 schedules more "
                        "time per move, relying on --abort-factor to bank it back on easy moves; "
                        "still capped at 50%% of remaining time so it cannot flag.")
    p.add_argument("--optimum-fraction", type=float, default=0.7,
                   help="soft-target fraction of the clock budget at which a settled move banks "
                        "the rest (default: 0.7). 0 turns the visit-margin abort fully off "
                        "(spend the whole deadline — the pre-time-management baseline); clamped to (0, 1].")
    p.add_argument("--moves-horizon", type=int, default=50,
                   help="upper cap on the pieces-driven moves estimate (default: 50; the material "
                        "estimate tops out near 30 so this rarely binds). Time allocation is driven by "
                        "pieces on the board, not move number; ignored when the GUI sends movestogo.")
    p.add_argument("--log-level", default="WARNING",
                   help="stderr log level (DEBUG|INFO|WARNING). DEBUG enables per-search gumbel profile with GPU-calls/avg-batch.")
    p.add_argument(
        "--gil-profile", action="store_true",
        help="emit per-search delayed-GIL-reacquisition telemetry as UCI info strings",
    )
  # SearchWalkers / --walkers: accepted for existing configs; the walker pool a
  # value above 1 used to select is deleted (#1786), so any value runs as 1.
    p.add_argument("--walkers", type=int, default=1,
                   help="search walkers (UCI option SearchWalkers). Accepted for existing "
                        "configs; any value runs as 1 walker (the multi-walker pool was "
                        "16-24x slower on one GPU and is deleted, #1786). UseVL is the "
                        "batched-PUCT path.")
    p.add_argument("--vloss-weight", type=int, default=PLAY_SEARCH_VLOSS_WEIGHT,
                   help="virtual-loss weight, classic-Gumbel and PUCT modes "
                        f"(default: {PLAY_SEARCH_VLOSS_WEIGHT}, lc0 default)")
  # --walker-gather (UCI LeafGather): sized the deleted walker pool's batch
  # (#1786). Accepted for existing configs, announced as having no effect.
    p.add_argument("--walker-gather", type=int, default=DEFAULT_LEAF_GATHER,
                   help="no effect: the per-walker leaf gather of the deleted walker pool "
                        f"(#1786); accepted for existing configs (default: {DEFAULT_LEAF_GATHER})")
    p.add_argument("--vl-gather", type=int, default=512,
                   help="leaf gather for UseVL and UseMultiGpuPUCV (default: 512)")
  # Tri-state: None = unset (auto-enable with >1 devices), True/False =
  # explicit. See _resolve_use_multi_gpu_pucv for why unset defaults ON.
    p.add_argument("--multi-gpu-pucv", dest="multi_gpu_pucv",
                   action="store_true", default=None,
                   help="with --devices, use shared-tree per-GPU PUCV workers instead of the "
                        "routing dispatcher (default: auto-enabled when --devices lists more "
                        "than one device; with a single device it refuses to start)")
    p.add_argument("--no-multi-gpu-pucv", dest="multi_gpu_pucv",
                   action="store_false",
                   help="force the routing dispatcher even with multiple --devices "
                        "(DEBUG ONLY: its single submitter serializes GPU work)")
    p.add_argument("--search-parallel", choices=["pucv", "gumbel"], default="pucv",
                   help="multi-GPU search mode (requires --devices with >= 2 entries): "
                        "pucv = shared-tree PUCT+virtual-loss pool (default, throughput "
                        "baseline); gumbel = root-parallel Gumbel over evaluator groups "
                        "(quality-preserving — classic sequential-halving root decisions, "
                        "per-candidate subtrees parallelized across devices). With a single "
                        "device the default pucv leaves the classic search paths "
                        "untouched, and gumbel refuses to start (exit 1).")
    p.add_argument("--pucv-pending-mode", choices=["legacy", "virtual-mean"],
                   default="legacy",
                   help="pending accounting for batched PUCV paths (default: legacy)")
  # --no-coalesce: disabled the deleted walker pool's call coalescer (#1786).
  # Accepted for existing command lines, announced as having no effect.
    p.add_argument("--no-coalesce", dest="coalesce", action="store_false",
                   help="no effect: coalescing served only the deleted walker pool (#1786); "
                        "accepted for existing command lines")
    p.set_defaults(coalesce=True)
  # torch.compile + cudagraph wins are large for 384-dim/9-layer at small
  # batches (selfplay sees ~3-5x). Selfplay path uses ``reduce-overhead``;
  # we mirror that here. Cache lives at --compile-cache-dir so repeated
  # UCI launches reuse Inductor's FX graph cache + Triton kernels (cold
  # compile is ~30-90s; warm is ~1s).
    p.add_argument("--compile", dest="compile", action="store_true",
                   help="apply torch.compile to the model (default: on)")
    p.add_argument("--no-compile", dest="compile", action="store_false",
                   help="disable torch.compile (eager mode; useful for debugging)")
    p.set_defaults(compile=True)
  # 2026-04-28 sweep on 10-layer ckpt @ chunk=8192 mb=4096 walkers=1:
  # max-autotune = ~52k nps, reduce-overhead = ~44k nps. Cold compile is
  # ~2-3min slower under max-autotune but the FX graph + autotune cache
  # at --compile-cache-dir means second-run cost is ~seconds, not minutes.
    p.add_argument("--compile-mode", default="max-autotune",
                   help="torch.compile mode: max-autotune (default; ~52k nps benchmark) | "
                   "reduce-overhead (~44k nps; faster cold compile) | default (eager-ish)")
    p.add_argument("--device-startup-timeout", dest="device_startup_timeout_s",
                   type=_startup_timeout_arg,
                   default=startup_progress.DEFAULT_DEVICE_STARTUP_TIMEOUT_S,
                   help="seconds one device's evaluator build / warm-up may go WITHOUT "
                        "PROGRESS (no warm-up batch shape completed) before it is dropped "
                        "(multi-GPU: the engine starts on the other devices) or, with no "
                        "device left, startup fails with exit 1 instead of hanging; "
                        "0 = wait forever (default: "
                        f"{startup_progress.DEFAULT_DEVICE_STARTUP_TIMEOUT_S:.0f}, far above one "
                        "cold max-autotune compile step)")
    p.add_argument("--compile-cache-dir",
                   default=os.environ.get(
                       "DEEPFIN_COMPILE_CACHE",
                       os.path.expanduser("~/.cache/deepfin/worker_cache"),
                   ),
                   help="shared TorchInductor/Triton cache root (env: DEEPFIN_COMPILE_CACHE; "
                   "default: ~/.cache/deepfin/worker_cache)")
    return p


# Registry field -> the argparse `dest` that decides its value AT STARTUP.
# `None` means "no CLI argument": the worker is built at the registry default
# and the handshake already advertises it.
#
# This map exists because `uci` is answered from `startup_options` on the READER
# thread while the worker is still being built on the build thread, so the copy
# `_build_engine` makes worker -> options lands strictly AFTER the first
# handshake a GUI ever sees. Without seeding, `--c-scale 0.077 --topk 9` was
# advertised as 0.025 / 32 on that first `uci` and only corrected on a second
# one most GUIs never send. `_seed_search_options_from_args` REFUSES to run when
# a registry entry is missing here, so a new option cannot quietly go back to
# advertising a default the engine is not running.
_SEARCH_OPTION_ARG: Mapping[str, str | None] = {
    "policy_temp": "policy_temp",
    "c_scale": "c_scale",
    "c_visit": "c_visit",
    "c_scale_root": "c_scale_root",
    "c_visit_root": "c_visit_root",
    "q_visit_exp_root": "q_visit_exp_root",
    "halving_div": "halving_div",
    "topk": "topk",
    "root_noise_scale": "gumbel_scale",
    "history_fill": "history_fill",
    "chunk_sims": "chunk_sims",
    "vloss_weight": "vloss_weight",
  # No CLI flag: `run_gumbel_root_many_c(target_batch=...)` starts at 0 (the
  # C-side default) and only a `setoption` moves it.
    "minibatch_size": None,
    "c_puct": "c_puct",
    "cpuct_factor": "cpuct_factor",
    "cpuct_base": "cpuct_base",
    "fpu_reduction": "fpu_reduction",
    "repetition_draw": "repetition_draw",
    "q_spread_floor": "q_spread_floor",
    "interior_raw_value": "interior_raw_value",
}


class _EngineSearchKwargs(TypedDict):
    """Per-key types for the search kwargs, so `**`-splatting stays checked.

    A plain `dict[str, float | int | bool]` collapses `chunk_sims: int` and
    `c_scale: float` into one union, and `_build_engine(**that)` then type-errors
    on every int/bool parameter. Widening `_build_engine` or suppressing the
    diagnostic would both trade a real check for quiet — this keeps it.
    """

    chunk_sims: int
    topk: int
    c_scale: float
    c_visit: float
    c_puct: float
    cpuct_factor: float
    cpuct_base: float
    fpu_reduction: float
    c_visit_root: float
    c_scale_root: float
    q_visit_exp_root: float
    policy_temp: float
    halving_div: int
    root_noise_scale: float
    history_fill: bool
    vloss_weight: int
    repetition_draw: str
    q_spread_floor: float
    interior_raw_value: bool


def _engine_search_kwargs(args: argparse.Namespace) -> _EngineSearchKwargs:
    """The search kwargs ``main()`` hands ``_build_engine`` — the ENGINE's source.

    Extracted from ``main()``'s call so it can be read without starting an
    engine, and it is deliberately spelled out here rather than derived from
    ``_SEARCH_OPTION_ARG``: production really does pass every search value
    straight off ``args``, independently of that map, and a test asserting
    "the first handshake matches the engine that is about to be built" needs
    its two sides to come from two sources.

    ⚑ This is the fix for a control conditioned on its own outcome. The old
    test built its ``_build_engine`` kwargs from ``_SEARCH_OPTION_ARG``, so
    demoting an option to ``None`` (`_SEARCH_OPTION_ARG["cpuct_factor"] = None`,
    reviewer mutant `n2`) removed it from the EXPECTATION as well as from the
    seeding, and both sides fell back to the same default. The mutant survived
    all 193 tests while `--cpuct-factor 7.0` really did produce a first
    handshake of 3.89 against an engine running 7.0.
    """
    return {
        "chunk_sims": int(args.chunk_sims), "topk": int(args.topk),
        "c_scale": float(args.c_scale), "c_visit": float(args.c_visit),
        "c_puct": float(args.c_puct),
        "cpuct_factor": float(args.cpuct_factor),
        "cpuct_base": float(args.cpuct_base),
        "fpu_reduction": float(args.fpu_reduction),
        "c_visit_root": float(args.c_visit_root),
        "c_scale_root": float(args.c_scale_root),
        "q_visit_exp_root": float(args.q_visit_exp_root),
        "policy_temp": float(args.policy_temp),
        "halving_div": int(args.halving_div),
        "root_noise_scale": float(args.gumbel_scale),
        "history_fill": bool(args.history_fill),
        "vloss_weight": int(args.vloss_weight),
        "repetition_draw": args.repetition_draw,      # `_startup_engine_options` has filled in the default
        "q_spread_floor": float(args.q_spread_floor),
        "interior_raw_value": bool(args.interior_raw_value),
    }


def _seed_search_options_from_args(
    options: EngineOptions, args: argparse.Namespace,
) -> None:
    """Point ``options`` at the values the worker is ABOUT to be built with.

    Coerces through ``SearchOption.kind`` so the handshake prints the same type
    the ``setoption`` handler would parse back, and REFUSES a value outside the
    option's own advertised ``lo``/``hi``.

    ⚑ The range check is not decoration: seeding is what MAKES the handshake
    print the CLI value, so without it this helper is the thing that mints a
    self-contradictory declaration. Measured before the check:

        --topk 1        -> option name Topk type spin default 1 min 2 max 256
        --policy-temp 0 -> option name PolicyTemperature type string default 0.0

    ``Topk default 1 min 2`` is a declaration a GUI can be defeated by: echo the
    advertised default back and the engine answers ``info string Topk: 1 is out
    of range [2, 256]; keeping 1``. ``PolicyTemperature 0.0`` is worse -- it is
    a value the search does not run (``policy_temp_active(0.0)`` is False), so
    the artifact this whole commit exists to make truthful would be advertising
    a temperature the engine is not using. Before seeding, the first handshake
    printed the in-range registry default: wrong, but not self-inconsistent. The
    symptom is created here, so the fix belongs here.

    REFUSE rather than clamp: ``setoption`` refuses out-of-range and keeps the
    current value, and a startup that silently ran 2 for a requested 1 would be
    the same accepted-then-ignored defect with a friendlier face. Every argparse
    default is in band (``test_every_cli_default_is_inside_its_advertised_range``),
    so this cannot fire on an unmodified command line.
    """
    unmapped = [o.name for o in SEARCH_OPTIONS if o.field not in _SEARCH_OPTION_ARG]
    if unmapped:
        raise AssertionError(
            f"search options with no startup source: {unmapped}. Add them to "
            "_SEARCH_OPTION_ARG (or map them to None if no CLI flag sets "
            "them) — otherwise the first `uci` advertises a default the "
            "engine is not running."
        )
    for opt in SEARCH_OPTIONS:
        dest = _SEARCH_OPTION_ARG[opt.field]
        if dest is None:
            continue
        raw = getattr(args, dest)
        value: SearchValue
        if opt.kind == "check":
            value = bool(raw)
        elif opt.kind == "combo":
            value = str(raw)
        elif opt.kind == "spin":
            value = int(raw)
        else:
            value = float(raw)
        _refuse_out_of_range_startup_value(opt, dest, value)
        options.set_search_value(opt.field, value)


def _refuse_out_of_range_startup_value(
    opt: SearchOption, dest: str, value: SearchValue,
) -> None:
    """The startup half of the ``setoption`` range check, same bounds object.

    Reads ``opt.lo`` / ``opt.hi`` -- the very numbers ``declaration()`` prints
    in the ``min``/``max`` fields and ``_set_search_option`` enforces -- so the
    advertised range, the accepted range and the startup range cannot drift.

    ``check`` options have no range; float (``string``) options advertise theirs
    in the docs rather than on the handshake line, but the handler enforces it,
    so startup does too.
    """
    if isinstance(value, bool):
        return
    if isinstance(value, str):
        if value not in opt.choices:
            raise SystemExit(
                f"--{dest.replace('_', '-')} {value!r}: {opt.name} must be one of "
                f"{', '.join(opt.choices)}"
            )
        return
  # ⚑ Finiteness FIRST, before the "no bounds" early return. Every registered
  # float option has bounds today, so the chained comparison below already
  # refuses `nan`; the day one is added without them, this early return would
  # reopen exactly the hole the `setoption` half had -- `nan` stored, reported
  # LIVE, and searched as if the knob were off.
    # Keep arbitrary-size spin integers in their native domain.
    if isinstance(value, float) and not math.isfinite(value):
        raise SystemExit(
            f"--{dest.replace('_', '-')} {value!r}: {opt.name} must be finite. "
            "Every gate that reads it is a comparison, and a comparison against "
            "a non-finite value is False, so the engine would run as if the "
            "knob were unset while reporting your value as realized."
        )
    if opt.lo is None or opt.hi is None:
        return
    if opt.lo <= value <= opt.hi:
        return
    flag = "--" + dest.replace("_", "-")
    raise SystemExit(
        f"{flag} {value!r}: {opt.name} accepts [{opt.lo}, {opt.hi}]. The "
        "engine's own `setoption` handler refuses this value, so starting on "
        "it would advertise a default the engine would not accept back — and "
        f"for PolicyTemperature it is also a value the search does not run. "
        "Refusing to start."
    )


def _startup_walkers(n: int) -> int:
    """``--walkers`` above 1 runs as 1 (#1786), said once on stderr (stdout is
    not ready for UCI text at startup)."""
    if n <= 1:
        return n
    print("deepfin: " + walkers_retired_note(n, "--walkers").removeprefix("info string "),
          file=sys.stderr, flush=True)
    return 1


def _startup_retired_flags(args: argparse.Namespace) -> None:
    """``--walker-gather`` (non-default) and ``--no-coalesce`` are accepted and
    have no effect since the walker pool was deleted (#1786): said once each on
    stderr, never silently dropped."""
    if int(args.walker_gather) != DEFAULT_LEAF_GATHER:
        print(f"deepfin: --walker-gather {int(args.walker_gather)} accepted; no effect: it sized "
              "the walker pool's batch, which is deleted (#1786)", file=sys.stderr, flush=True)
    if not bool(args.coalesce):
        print("deepfin: --no-coalesce accepted; no effect: coalescing served only the "
              "walker pool, which is deleted (#1786)", file=sys.stderr, flush=True)


def _clamp_startup_spin(name: str, flag: str, raw: int) -> int:
    """A CLI value for spin option ``name``, clamped to its advertised range.

    The startup half of ``Engine._parse_clamped_int``, same ``_SPIN_BOUNDS``:
    the first ``uci`` advertises this value as the option's default, and a
    default outside its own ``min``/``max`` is one the engine would clamp if the
    GUI sent it back. stdout is not ready for UCI text yet, so say it on stderr.
    """
    requested = int(raw)
    lo, hi = _SPIN_BOUNDS[name]
    value = min(hi, max(lo, requested))
    if value != requested:
        print(
            f"deepfin: {flag} {requested} is outside {name}'s advertised range "
            f"[{lo}, {hi}]; using {value}",
            file=sys.stderr,
        )
    return value


def _startup_engine_options(
    args: argparse.Namespace,
    *,
    search_parallel: str,
    restore_multi_gpu_pucv: bool,
) -> EngineOptions:
    """The options object the pre-build ``uci`` handshake is answered from.

    Construction and search-option seeding live together on purpose: a separate
    ``_seed_search_options_from_args(...)`` call at the call site is a line
    somebody can drop, and the symptom would be a silently wrong handshake
    rather than an error.
    """
    _startup_retired_flags(args)
    options = EngineOptions(
        search_walkers=_startup_walkers(_clamp_startup_spin("SearchWalkers", "--walkers", args.walkers)),
        leaf_gather=_clamp_startup_spin("LeafGather", "--walker-gather", args.walker_gather),
        use_multi_gpu_pucv=restore_multi_gpu_pucv,
        pucv_pending_mode=str(args.pucv_pending_mode),
        search_parallel=search_parallel,
        vl_gather=_clamp_startup_spin("VLGather", "--vl-gather", args.vl_gather),
        max_batch=_clamp_startup_spin("MaxBatch", "--max-batch", args.max_batch),
        eval_cache_entries=_clamp_startup_spin(
            "EvalCacheEntries", "--eval-cache-entries", args.eval_cache_entries,
        ),
  # Clamp the time knobs (like the spin options above): a non-positive
  # time_budget_scale would collapse every move to the 20ms floor, and a
  # negative abort_factor would abort the instant the move leads. 0.0 is the
  # maximally-aggressive-but-valid abort_factor (stop on any positive lead).
        abort_factor=max(0.0, float(args.abort_factor)),
        time_budget_scale=max(0.1, float(args.time_budget_scale)),
  # <= 0 is the OFF sentinel (preserved through the clamp); positive values are
  # clamped to (0, 1] inside limits_from_go so an out-of-range soft target can't
  # exceed the hard deadline.
        optimum_fraction=min(1.0, float(args.optimum_fraction)),
        moves_horizon=max(1, int(args.moves_horizon)),
    )
    if args.repetition_draw is None:
        args.repetition_draw = default_repetition_draw(
            classic=search_parallel != "gumbel" and not restore_multi_gpu_pucv)
  # The whole search surface — including the CPuct family, which used to be
  # spelled out as three constructor keywords here.
    _seed_search_options_from_args(options, args)
    return options


def main(*, exit_process: bool = False) -> int:
    """The UCI engine. ``exit_process`` (`cli.main` for a process started AS
    the engine, #1739): a clean session end leaves the process from here,
    through `leave_process`, with the evaluators and their device-owner
    threads still alive -- they are never closed or joined (see
    `_end_session`). False (an in-process caller): everything is closed and
    joined, and the status is returned."""
    if "--selfcheck" in sys.argv[1:]:
        from .selfcheck import main as selfcheck_main
        return selfcheck_main(sys.argv[1:])
    p = _build_parser()
    args = p.parse_args()
  # Refuse a missing/stale/ABI-mismatched extension before any protocol line.
    refused = enforce_startup_gate()
    if refused is not None:
        return refused

    if not args.checkpoint:
        p.error(
            "--checkpoint is required (or set DEEPFIN_CKPT in the environment). "
            "GUI launchers typically set DEEPFIN_CKPT in the shell profile."
        )

    _configure_logging(args.log_level)

  # Configure shared inductor + triton cache before any torch.compile
  # call. Mirrors selfplay (worker._configure_shared_compile_cache) so a
  # `deepfin` UCI invocation reuses the same compiled kernels as training.
  # Imported from compile_cache, not worker: worker pulls in zarr/replay.
    # Start-up notes printed once, right after the first `uciok`: UCI expects
    # nothing on stdout before the engine's reply to `uci`.
    after_uciok: list[str] = []
    if args.compile:
        from chess_anti_engine.compile_cache import configure_shared_compile_cache
        from pathlib import Path
        compiler_note = configure_shared_compile_cache(
            cache_dir=Path(args.compile_cache_dir).expanduser(),
        )
        # Which C++ compiler Inductor's CPU kernels get, and why
        # (compile_cache.pin_compatible_cxx).
        after_uciok.append(f"info string compile: {compiler_note}")

  # UCI assumes line-buffered I/O. When a GUI pipes stdout, Python defaults
  # to block-buffered, which swallows our responses until the buffer fills.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)

  # --devices wins over --device when set (explicit multi-GPU list).
    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    else:
        devices = [_pick_device(args.device)]
  # gumbel mode requires >= 2 devices; with one device the new module is
  # never constructed and dispatch falls through to the classic paths.
    (
        use_root_parallel_gumbel,
        restore_multi_gpu_pucv,
        use_multi_gpu_pucv,
    ) = _resolve_multi_gpu_startup(
        str(args.search_parallel), args.multi_gpu_pucv, len(devices),
    )
    startup_options = _startup_engine_options(
        args,
        search_parallel="gumbel" if use_root_parallel_gumbel else "pucv",
        restore_multi_gpu_pucv=restore_multi_gpu_pucv,
    )

  # Background-build so `uci` can be answered before model load finishes.
  # Any command other than uci/quit blocks on `engine_ready` below, which
  # gives us correct `readyok` semantics (readyok only fires once the
  # engine truly exists) for free.
    device_startup_timeout_s = getattr(
        args, "device_startup_timeout_s", startup_progress.DEFAULT_DEVICE_STARTUP_TIMEOUT_S,
    )
    engine_ref: list[Engine | None] = [None]
    engine_error: list[BaseException | None] = [None]
    engine_ready = threading.Event()
    # When the engine became ready (`_receipt_clock`): the clock origin of a
    # `go` / `ponderhit` that arrived before it (`_clock_origin`).
    ready_at: list[float | None] = [None]
    engine_owner_lock = threading.Lock()
    shutdown_requested = threading.Event()

    def _build() -> None:
        building_engine: Engine | None = None
        building_evaluator = None
        try:
  # c_scale / c_visit shape the Gumbel sigma(q) value transform; the multi-GPU
  # pucv pool is plain PUCT, selects on raw Q and never reads them, so the
  # tuned c_scale win only lands on the classic Gumbel path. Warn so the inert
  # tuning isn't silent.
            if use_multi_gpu_pucv:
                _println(
                    "info string c-scale/c-visit are Gumbel-only and ignored "
                    "while the multi-GPU PUCV pool is active (plain PUCT); "
                    "run a single device for the c_scale-tuned classic Gumbel path"
                )
            models = _load_models(args.checkpoint, devices)
  # quit/EOF arrived while we were inside torch: stop between phases instead of
  # starting another multi-second build the main thread would have to outwait.
            if shutdown_requested.is_set():
                return
            input_history_encoding = str(getattr(models[0], "input_history_encoding", "legacy"))
            input_extra_features = str(getattr(models[0], "input_extra_features", "v1"))
            policy_encoding = str(getattr(models[0], "policy_encoding", "lc0_1858"))
            use_dynamic_relations = bool(getattr(models[0], "use_dynamic_relations", False))
            if use_dynamic_relations:
                _println(
                    "info string model uses dynamic relations; transporting "
                    "relation matrices through search"
                )
            compile_mode = str(args.compile_mode) if args.compile else None
  # When multi-GPU pool / RPG owns search, the primary stack is only for
  # rare root-eval / option-fallback. Compiling it with CUDA graphs first
  # (on the build / CUDA-owner thread) poisons subsequent pool-worker
  # captures on the same process ("captures_underway" / capture failures).
  # Keep primary eager (or explicitly no-graph) so pool workers own the
  # only cudagraph capture sequence under _MULTI_GPU_COMPILE_LOCK.
            multi_gpu_search = len(devices) > 1 and (
                use_multi_gpu_pucv or use_root_parallel_gumbel
            )
            primary_compile_mode = None if multi_gpu_search else compile_mode
            if multi_gpu_search and compile_mode is not None:
                _println(
                    "info string multi-GPU: primary evaluator left eager "
                    "(pool workers own compiled/cudagraph capture)"
                )
            build_eval = _make_evaluator_factory(
                models, devices,
                compile_mode=primary_compile_mode,
                device_startup_timeout_s=device_startup_timeout_s,
            )
            build_pucv_factories = (
                _make_multi_gpu_pucv_factory_builder(
                    models,
                    devices,
                    compile_mode=compile_mode,
                )
                if len(devices) > 1
                else None
            )
  # Primary stack: when the multi-GPU PUCV or RPG pool owns search, only device 0
  # is needed for root eval (and for the classic fallback after opt-out until
  # rebuild expands it). Avoid building MultiGPUDispatcher + pool factories
  # (≈2× per-device memory). rebuild_evaluator closes over startup_options so
  # MaxBatch / UseMultiGpuPUCV toggles keep the sizing correct.
            def rebuild_evaluator(max_batch: int, eval_cache_entries: int = 0):
                return build_eval(
                    max_batch,
                    eval_cache_entries,
                    primary_only=bool(
                        startup_options.search_parallel == "gumbel"
                        or (startup_options.use_multi_gpu_pucv
                            and startup_options.search_parallel == "pucv")
                    ),
                )

  # Initial build: warms the evaluator too (see factory body).
            building_evaluator = rebuild_evaluator(
                startup_options.max_batch, startup_options.eval_cache_entries,
            )
            if shutdown_requested.is_set():
                return
            building_engine = _build_engine(
                evaluator=building_evaluator, primary_device=devices[0],
                **_engine_search_kwargs(args),
                pucv_vloss_mode=1 if args.pucv_pending_mode == "virtual-mean" else 0,
                max_batch=startup_options.max_batch,
                vl_gather=startup_options.vl_gather,
                eval_cache_entries=startup_options.eval_cache_entries,
                use_multi_gpu_pucv=use_multi_gpu_pucv,
                use_root_parallel_gumbel=use_root_parallel_gumbel,
                devices=tuple(devices),
                input_history_encoding=input_history_encoding,
                input_extra_features=input_extra_features,
                policy_encoding=policy_encoding,
                compute_relations=use_dynamic_relations,
                rebuild_evaluator=rebuild_evaluator,
                rebuild_multi_gpu_pucv_factories=build_pucv_factories,
                options=startup_options,
                gil_profile=bool(args.gil_profile),
                device_startup_timeout_s=device_startup_timeout_s,
                verify_evaluator=lambda worker: health_check_evaluator(
                    worker,
                    input_history_encoding=input_history_encoding,
                    input_extra_features=input_extra_features,
                    compute_relations=use_dynamic_relations,
                ),
            )
  # Warm the SEARCH path (not just the evaluator) before reporting ready, so
  # the first real `go` doesn't pay cudagraph capture mid-move and forfeit on
  # the clock. readyok gates on engine_ready below, so a GUI that waits for
  # readyok (the standard handshake) never starts the clock until this returns.
            # Successful construction transfers the primary to this engine.
            building_evaluator = None
            if shutdown_requested.is_set():
                return
            # A compile (or a module first imported during warmup) can install
            # a logger with its own raw stderr handler after `_configure_logging`
            # ran: route those through the root handlers too, after this and
            # every later re-warm (#1774 review).
            building_engine.after_warmup = route_stderr_loggers_to_root
            building_engine.warmup_search()
            # Start-up is done: freeze its heap and raise the automatic
            # thresholds, before `ready_at`, so a go's clock runs only a
            # bounded young-generation collection, rarely (`gc_policy`; #1892,
            # #1897 reviews). `isready` collects with the worker free.
            # Only a process that IS the engine: a program running this entry
            # in-process (a runner, a test) keeps its own collector.
            if exit_process:
                gc_policy.settle_after_startup()
                # The production proof (`deepfin --selfcheck` requires it):
                # read back from the collector itself.
                _println(gc_policy.status_line())
            # Only a drained builder can transfer worker ownership to the loop.
            with engine_owner_lock:
                if not shutdown_requested.is_set():
                    engine_ref[0] = building_engine
                    building_engine = None
        except BaseException as exc:  # pragma: no cover — surfaced via readyok
            engine_error[0] = exc
        finally:
            if building_engine is not None:
                try:
                    building_engine.close()
                except BaseException as exc:
                    if engine_error[0] is None:
                        engine_error[0] = exc
                    _println(f"info string engine startup cleanup failed: {exc!r}")
            if building_evaluator is not None:
                try:
                    close = getattr(building_evaluator, "close", None)
                    if callable(close):
                        close()
                except BaseException as exc:
                    if engine_error[0] is None:
                        engine_error[0] = exc
                    _println(f"info string evaluator startup cleanup failed: {exc!r}")
            ready_at[0] = _receipt_clock()
            engine_ready.set()

    builder = threading.Thread(target=wedge.parking(_build), daemon=True, name="deepfin-build")
    builder.start()

    rc = 0
    feed = _StdinFeed(sys.stdin)
    # An exception unwinding through the loop (a stdin read error, SIGINT's
    # KeyboardInterrupt): `_end_session` must report it before an exit that
    # never returns (#1757 review B).
    unwinding: BaseException | None = None
    try:
        for raw, arrived_at in feed:
            cmd = parse_command(raw)
            if isinstance(cmd, CmdUci):
                emit_handshake(startup_options)
                for note in after_uciok:
                    _println(note)
                after_uciok.clear()
                continue
            if isinstance(cmd, CmdQuit):
                eng = engine_ref[0]
                if eng is not None and engine_ready.is_set():
                    eng.dispatch(cmd)
                break
            if not engine_ready.is_set():
                stalled = _await_builder(engine_ready, device_startup_timeout_s)
                if stalled is not None:
                    # The build is stuck inside a device call (no device made
                    # progress for the whole timeout): fail loudly, never hang.
                    # The builder thread cannot be interrupted, so leave
                    # without finalizing under it.
                    _report_startup_failure(stalled)
                    _hard_exit(1)
            if engine_error[0] is not None:
                _report_startup_failure(engine_error[0])
                rc = 1
                break
            engine = engine_ref[0]
            assert engine is not None
            engine.input_waiting = feed.input_waiting
            engine.quit_waiting = feed.quit_waiting
            cmd = stamp_received(cmd, _clock_origin(arrived_at, ready_at[0]))
            try:
                engine.dispatch(cmd)
            except Exception as exc:
  # `dispatch` already contains handler failures; this catches a failure in
  # its own reporting so that, too, cannot end the session.
                logging.getLogger(__name__).error("dispatch failed", exc_info=True)
                _println(f"info string command failed: {type(exc).__name__}; engine continues")
            if engine.quit_requested:
                break
    except BaseException as exc:
        unwinding = exc
        raise
    finally:
  # Close whatever evaluator is CURRENT at shutdown time, not a
  # one-shot snapshot — ``MaxBatch`` setoption rebuilds the evaluator
  # via ``SearchWorker.set_evaluator``, which already closes the old
  # one; ``engine.close()`` then closes the live one. An unfinished builder
  # retains its local engine and closes it only after its warmup drains.
        feed.arm_quit_guard()
        with engine_owner_lock:
            _request_builder_shutdown(shutdown_requested)
            eng = engine_ref[0]
        if eng is not None:
  # A failed in-play health re-check (see Engine._recheck_health) requested quit
  # before readyok; it must not look like a clean exit.
            code = getattr(eng, "exit_code", 0)
            if isinstance(code, int) and not isinstance(code, bool):
                rc = max(rc, code)
        wedged = _device_thread_wedged(eng)
        fault = wedge.device_fault()
        if wedged or fault is not None:
  # A device thread is stuck inside a device call, or a device failed this
  # session: closing pools would end evaluator-running worker threads, and
  # finalizing the interpreter can crash the process (see ``wedge``). Stop the
  # search (a search that never ended gives status 1, as ``close`` would),
  # say why, and leave without closing anything.
            quiesce = getattr(eng, "quiesce_for_exit", None) if eng is not None else None
            if callable(quiesce):
                try:
                    quiesce()
                except SearchNotQuiescent as exc:
                    _exit_println(f"info string engine shutdown failed: {exc}")
                    rc = 1
                except Exception:
                    pass
            if wedged or fault is None:
                _announce_wedged_exit(rc)
            else:
                _announce_fault_exit(fault, rc)
            _hard_exit(rc)
        rc = _end_session(eng, builder, feed, rc, exit_process=exit_process,
                          unwinding=unwinding)
    return rc


def _end_session(
    eng: Any, builder: threading.Thread, feed: _StdinFeed, rc: int, *, exit_process: bool,
    unwinding: BaseException | None = None,
) -> int:
    """Stop the engine at the end of a session; return the exit status, or --
    ``exit_process`` -- leave the process.

    In-process (``exit_process`` False): `Engine.close` stops the search and
    closes the evaluators, which joins their device-owner threads
    (`CUDAOwnerDispatcher`'s owner, pool workers)
    down to the OS thread's exit (`utils.thread_join`).

    A process started as the engine (#1739) never closes them. On the GPU a
    clean `quit` crashed (SIGSEGV, 1 in 68 long sessions on #1743's head): the
    main thread faulted inside that join -- `await_os_thread_exit` polling
    ``/proc/self/task/<tid>/stat`` while the owner thread ran its C++
    ``thread_local`` destructors (the race `utils.thread_join` describes;
    whether that teardown caused the fault is not established). So
    the search is stopped (`Engine.quiesce_for_exit`: the stop, the search
    join and the watchdog, with the same status as ``close``), the startup
    builder is drained, the quit guard is joined, and the process leaves
    through `leave_process` (the ``atexit`` handlers, both streams flushed,
    ``os._exit``) while the owner threads are still alive, idle on their
    queues. Skipped there, and left to the OS: closing the PUCV /
    multi-GPU pools and the evaluators (thread stops and joins), the GIL
    probe's thread, and freeing this engine's C tablebase handle. Nothing in
    them writes a log or a trace: the trace flushes and Inductor's
    compile-worker shutdown are ``atexit`` handlers and still run (see
    `leave_process` for the one that touches the device).

    ``unwinding``: an exception propagating through `main` (a stdin read
    error, SIGINT's ``KeyboardInterrupt``). The exit never returns, so its
    traceback goes to stderr here and the status is at least 1 (130 for
    SIGINT) -- never a clean 0 (#1757 review B).

    Owner threads still torn down in such a process: a `quit` / EOF before
    ``readyok`` (the startup builder closes what it built), a startup
    failure, and mid-session evaluator rebuilds (#1755)."""
    if eng is not None:
        try:
            if exit_process:
                eng.quiesce_for_exit()
            else:
                eng.close()
        except SearchNotQuiescent as exc:
            _exit_println(f"info string engine shutdown failed: {exc}")
            rc = 1
        except Exception:
            pass
    _drain_builder(builder, rc)
    if _device_thread_wedged(eng):
        _announce_wedged_exit(rc)
        _hard_exit(rc)
    if wedge.parked_threads() or wedge.device_fault() is not None:
  # A device failed during the close itself: workers parked, nothing is stuck.
        _announce_fault_exit(wedge.device_fault() or "a device call failed", rc)
        _hard_exit(rc)
    if eng is not None and getattr(eng, "has_live_threads", lambda: False)() is True:
  # A search that ignored its stop, or a fallback eval stuck in the evaluator:
  # finalizing the interpreter under it can abort (exit 134) after a clean quit.
  # The last line on each channel says why the process exits, and with what.
        why = ("a search that ignored stop, or a fallback eval stuck in the "
               "evaluator, is still running")
        if getattr(eng, "only_wedged_device_threads", lambda: False)() is True:
            why = "a multi-GPU worker is still stuck inside a dropped device's call"
        _exit_println(f"info string quit: {why}; exiting with status {rc} without waiting for it")
        _stderr_note(f"deepfin: {why} at shutdown; exiting with status {rc} without waiting for it")
        _hard_exit(rc)
    feed.disarm_quit_guard()
    if exit_process:
        if unwinding is not None:
            # The exit below never returns, so the exception would vanish
            # with a clean status: report it and set the status as the
            # interpreter would have -- SystemExit's own code (None -> 0, an
            # int & 0xFF, anything else printed -> 1) with no traceback; 130 for
            # SIGINT (128 + 2); 1 otherwise. The status first, and the note
            # can never stop the exit: a GUI that closed both pipes makes the
            # note's print raise, and an exception escaping here would skip
            # `leave_process` and finalize beside the owner threads
            # (#1757 review B).
            note: str | None
            if isinstance(unwinding, SystemExit):
                code = unwinding.code
                if code is None or isinstance(code, int):
                    status, note = int(code or 0) & 0xFF, None  # as the OS sees it
                else:
                    status, note = 1, str(code)
            else:
                status = 130 if isinstance(unwinding, KeyboardInterrupt) else 1
                note = "".join(traceback.format_exception(
                    type(unwinding), unwinding, unwinding.__traceback__)).rstrip("\n")
            rc = max(rc, status)
            if note is not None:
                with contextlib.suppress(BaseException):
                    _stderr_note(note)
        leave_process(rc)
    return rc


# How long `quit` / EOF waits for a startup build that is still running. The
# builder cannot be interrupted inside torch.compile / cudagraph capture, and a
# GUI that quits during startup usually kills us a few seconds later anyway.
_BUILDER_JOIN_TIMEOUT_S = 3.0

# The clock `_received_lines` stamps each line with (a seam for tests).
_receipt_clock = time.monotonic


# `quit` must end the process within a bound even when the GUI stopped reading
# our stdout. Then a printing thread -- the search's info line, the main
# thread's reply to `stop` -- sits in `write` holding the print lock (or waits
# for it), and the main thread may never read `quit` at all. So stdin is read on
# its own thread (each line stamped as it arrives, `_received_lines`: the move
# clock's origin, `_clock_origin`), and a
# `quit` command (or the main loop's end) arms a guard. The guard hard-exits with
# status 1 (`_exit_stdout_stuck`) only when a writer is actually blocked: the
# print lock was held at every look and no print completed for
# `_STDOUT_STALL_S`. A free lock or a completed print restarts the window, so a
# slow but progressing writer, a GUI that reads late, or a slow teardown with
# stdout idle never trips it. It uses no `select`: on Windows, `select` on a
# pipe raises, and the lock works the same there.
#
# The bound: about 2 s typical. The window runs from when a writer blocks, and
# `quit` is followed by a block at most about 1 s later (stop latency: `stop`
# waits `_GO_WAIT_NO_CLOCK_S` before parking the search), so by construction the
# exit is within about 3 s of `quit`. Measured: 1.87-2.09 s under two busy
# loops, about 2.4 s under heavier load. The window itself: a 2.0 s target, less
# the bounded stderr note (`_stderr_note`, 0.25 s) and one look
# (`_GUARD_LOOK_S`), leaves 1.7 s. A GUI may stop reading for up to that long
# and still get the clean exit (status 0, everything closed) -- longer than the
# 1.0 s our own `stop` gives a search before declaring it unresponsive.
_STDOUT_STALL_S = 1.7
# The same guard's window after stdin reached EOF while the main loop is still
# working (#1764, #1770 review B). After EOF nobody can send `quit`, so the
# process must not live forever on a stdout nobody reads; but a reader that
# merely pauses -- `engine < cmds | less`, a slow consumer, a script that
# closes stdin and reads later -- is legitimate and must get every line. So
# EOF waits 60 s with no stdout progress (any completed print restarts it).
# `quit` and a stdin read error keep `_STDOUT_STALL_S`; so does the main
# loop's own end (its `finally` tightens the window, as on main).
_EOF_STDOUT_STALL_S = 60.0
_GUARD_LOOK_S = 0.05
# `disarm_quit_guard`'s join: the guard leaves within one look once disarmed;
# the margin covers a look that is mid-iteration under load.
_GUARD_JOIN_S = 1.0


class _StdinFeed:
    """stdin's lines with their arrival times (`_received_lines`), read on a
    daemon thread and consumed in order by the main loop; ends after a `quit`
    command or EOF as the main loop does. A read error is raised in the main
    loop, where it was raised before.

    Every end of input -- `quit`, EOF, a read error -- arms the stdout-stall
    quit guard (#1764). Armed only on `quit`, a session that ended by EOF or
    a read error while the main thread was itself blocked writing to an
    undrained stdout never exited: the main thread never got back to its
    `finally`, and nothing else was watching. EOF arms it with the long
    window `_EOF_STDOUT_STALL_S` (a paused reader still gets its output);
    `quit` and a read error with `_STDOUT_STALL_S`."""

    _EOF = object()

    def __init__(self, stream: Iterable[str]) -> None:
        self._lines: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._disarmed = threading.Event()
        self._quit_read = threading.Event()
        self._guard_lock = threading.Lock()
        self._guard: threading.Thread | None = None
        # The armed guard's window; a later arm can only shorten it.
        self._stall_s = _STDOUT_STALL_S
        self._reader = threading.Thread(
            target=self._read, args=(stream,), daemon=True, name="deepfin-stdin",
        )
        self._reader.start()

    def _read(self, stream: Iterable[str]) -> None:
        try:
            for raw, arrived_at in _received_lines(stream):
                if isinstance(parse_command(raw), CmdQuit):
                    self._quit_read.set()
                    self._lines.put((raw, arrived_at))
                    self.arm_quit_guard()
                    return
                self._lines.put((raw, arrived_at))
        except BaseException as exc:  # handed to the main loop
            self._lines.put(exc)
            self.arm_quit_guard()
            return
        self._lines.put(self._EOF)
        self.arm_quit_guard(_EOF_STDOUT_STALL_S)

    def quit_waiting(self) -> bool:
        """A `quit` has been read (it may still be queued): a bounded wait in
        the engine gives way to it (`Engine.quit_waiting`)."""
        return self._quit_read.is_set()

    def input_waiting(self) -> bool:
        """A line (or the end of input) is queued and not yet consumed: a go
        waiting for an answered owner gives way to it (`Engine.input_waiting`)."""
        return not self._lines.empty()

    def __iter__(self) -> Iterator[tuple[str, float]]:
        while True:
            item = self._lines.get()
            if item is self._EOF:
                return
            if isinstance(item, BaseException):
                raise item
            yield cast(tuple[str, float], item)

    def arm_quit_guard(self, stall_s: float | None = None) -> None:
        """Arm the guard with window ``stall_s`` (default `_STDOUT_STALL_S`).
        Already armed: the window becomes the shorter of the two -- the main
        loop's `finally` after an EOF brings it back to `_STDOUT_STALL_S`."""
        stall_s = _STDOUT_STALL_S if stall_s is None else stall_s
        with self._guard_lock:
            if self._disarmed.is_set():
                return
            if self._guard is not None:
                self._stall_s = min(self._stall_s, stall_s)
                return
            self._stall_s = stall_s
            self._guard = threading.Thread(
                target=self._guard_quit, daemon=True, name="deepfin-quit-guard",
            )
            self._guard.start()

    def disarm_quit_guard(self) -> None:
        """`main` is returning normally: nothing left for the guard to rescue.

        Stops AND joins the guard (#1739), as hygiene: no thread of ours is
        left running once `main` returns. It is not the established cause of
        that crash -- once finalization starts, a daemon thread stops running
        Python; `leave_process` is what sidesteps the crash class. The join is
        bounded by one look: the guard exits as soon as its wait sees the
        event."""
        self._disarmed.set()
        with self._guard_lock:
            guard = self._guard
        if guard is not None and guard is not threading.current_thread():
            guard.join(_GUARD_JOIN_S)

    def _guard_quit(self) -> None:
        seen = stdout_progress()
        since = time.monotonic()
        while not self._disarmed.wait(_GUARD_LOOK_S):
            done = stdout_progress()
            if done != seen or not print_lock_held():
                seen, since = done, time.monotonic()  # a print completed, or nobody is blocked
                continue
            if time.monotonic() - since >= self._stall_s and not self._disarmed.is_set():
                _exit_stdout_stuck(1)


def _exit_stdout_stuck(rc: int) -> None:
    """Leave now: stdout is not being read, so a writer is blocked in `write` and
    no search or evaluator thread can be joined. The OS reclaims the evaluators,
    the device context and every thread. Status at least 1, as for any quit whose
    search could not be quiesced: 0 means every thread joined and every evaluator
    closed."""
    rc = max(rc, 1)
    _stderr_note(f"deepfin: stdout is not being read (a write is blocked); quit exits with "
                 f"status {rc} without closing the evaluators")
    _STDOUT_STUCK.set()
    _hard_exit(rc)


def _received_lines(stream: Iterable[str]) -> Iterator[tuple[str, float]]:
    """Each line of ``stream`` with the moment it was read off stdin (by
    `_StdinFeed`'s reader thread, as it arrives): the GUI starts our clock when
    it sends `go` / `ponderhit`, so time the line then waits behind an earlier
    command is this move's time (`_clock_origin`)."""
    for raw in stream:
        yield raw, _receipt_clock()


def _clock_origin(arrived_at: float, ready_at: float | None) -> float:
    """A `go` / `ponderhit`'s clock origin: when it arrived, or -- for one that
    arrived before the engine was ready -- when the engine became ready. A GUI
    must not send `go` before `readyok` (UCI: `isready` is answered once the
    engine can take commands); one that does gets its move timed from when the
    engine could first act on it, not charged for the model load."""
    return arrived_at if ready_at is None else max(arrived_at, ready_at)


def _report_startup_failure(exc: BaseException) -> None:
    """Say why startup failed, on both channels, before exiting non-zero.

    Exit, not "withhold readyok": cutechess-cli treats an engine that never
    answers `isready` as unresponsive only after its own timeout and then
    kills it, while a process that exits is reported at once as a failed
    engine start (the game is not played on a crippled engine). The TCEC GUI
    likewise sees a dead pipe immediately. An engine sitting silently on a
    broken warmup just burns the round's start-up time. Answering readyok over
    a broken search -- the old behaviour -- was worst of all: every move was
    then the unsearched fallback.
    """
    text = " ".join(f"{type(exc).__name__}: {exc}".split())[:500]
    # Every write here can meet a closed or undrained pipe, and an exit
    # follows: none may raise or block it (#1757 review B).
    _bounded_call(lambda: logging.getLogger(__name__).error("engine startup failed", exc_info=exc))
    _exit_println(f"info string engine startup failed: {text}")
    _stderr_note(f"deepfin: engine startup failed: {text}")


def _await_builder(ready: threading.Event, timeout_s: float | None) -> TimeoutError | None:
    """Wait for the startup build; a ``TimeoutError`` if it stops progressing.

    Progress is any ``startup_progress.beat()`` (a warm-up shape done on any
    device, a device dropped). The limit is the per-device timeout plus
    ``BUILDER_TIMEOUT_GRACE_S``, so a multi-GPU pool first gets to drop a hung
    device and start on the others; this fires only when the whole startup is
    stuck (one device, the primary evaluator, or every device hung)."""
    if timeout_s is None:
        ready.wait()
        return None
    limit = float(timeout_s) + startup_progress.BUILDER_TIMEOUT_GRACE_S
    startup_progress.beat()  # the clock starts when someone first waits
    while not ready.wait(min(1.0, limit)):
        idle = time.monotonic() - startup_progress.last_beat()
        if idle > limit:
            return TimeoutError(
                f"startup made no progress for {idle:.0f}s (device startup timeout "
                f"{float(timeout_s):g}s + {startup_progress.BUILDER_TIMEOUT_GRACE_S:g}s): "
                "an evaluator build or warm-up is stuck inside a device call"
            )
    return None


def _request_builder_shutdown(event: threading.Event) -> None:
    """Tell the startup builder to stop at its next phase boundary."""
    event.set()


def _device_thread_wedged(eng: Any) -> bool:
    """A device thread (pool worker, RPG group, device-call runner, startup
    build) is stuck inside a device call."""
    if wedge.any_wedged():
        return True
    check = getattr(eng, "only_wedged_device_threads", None) if eng is not None else None
    return callable(check) and check() is True


def _stderr_note(line: str, timeout_s: float = 0.25) -> None:
    """One diagnostic line on stderr for the exit path: `stderr_note.stderr_note`
    (shared with the search's late lines) -- never raises, skipped when stderr
    is gone, full or cannot be polled, the write waited at most ``timeout_s``,
    never longer than `NOTE_MAX_CHARS` (the tail is kept). It runs right before
    an exit (a hard exit, the exit-handler limit, an unwinding exception's
    report), where a raising or blocking print skipped or held the exit (#1757)."""
    stderr_note(line, timeout_s)


def _exit_println(line: str) -> None:
    """A UCI line on the exit path: `_println_bounded` (never waits on a stuck
    print lock), never raising -- a closed stdout made the write raise, which
    skipped the exit that follows (#1757 review B) -- and never waiting more
    than `_EXIT_FLUSH_LIMIT_S` for a write blocked on an undrained pipe (the
    quit guard is not armed on every such path: a startup that stalled)."""
    _bounded_call(lambda: _println_bounded(line), _EXIT_FLUSH_LIMIT_S)


def _bounded_call(fn: Callable[[], object], limit_s: float = 0.5) -> None:
    """Run ``fn`` on a daemon thread and wait at most ``limit_s`` for it, never
    raising: for an exit-path write (a log record, a stream flush) that an
    undrained pipe could block indefinitely (`stderr_note.bounded_call`)."""
    bounded_call(fn, limit_s)


def _announce_wedged_exit(rc: int) -> None:
    why = "a multi-GPU worker is still stuck inside a dropped device's call"
    _exit_println(f"info string quit: {why}; exiting with status {rc} without waiting for it")
    _stderr_note(f"deepfin: {why} at shutdown; exiting with status {rc} without waiting for it")


def _announce_fault_exit(fault: str, rc: int) -> None:
    # A stall whose device came back is not a failure (#1706): the exit stays
    # the fault path's (no interpreter teardown under threads that ran a
    # faulted call) and its status stays rc, but the line says what happened.
    if wedge.fault_recovered():
        _exit_println(f"info string quit: a device stalled this session and answered again ({fault}); "
                         f"exiting with status {rc} without closing the evaluators")
        _stderr_note(f"deepfin: a device stalled this session and answered again ({fault}); "
                     f"exiting with status {rc} without closing the evaluators")
        return
    _exit_println(f"info string quit: a device failed this session ({fault}); "
                     f"exiting with status {rc} without closing the evaluators")
    _stderr_note(f"deepfin: a device failed this session ({fault}); "
                 f"exiting with status {rc} without closing the evaluators")


def leave_process(rc: int) -> NoReturn:
    """End a UCI process whose `main` has returned, without finalizing the
    interpreter (#1739).

    By now the search and its helpers are stopped (`Engine.quiesce_for_exit`,
    or `main` already hard-exited), the startup builder is drained
    (`_drain_builder`) and the stdin quit guard is joined
    (`disarm_quit_guard`). The evaluators' device-owner threads are still
    alive and idle: they are deliberately never closed or joined here
    (`_end_session`; a clean `quit` crashed inside that join, #1739). What
    finalization would still do is free the rest -- torch, Inductor's
    compiled graphs and CUDA-graph trees, the C extensions' objects -- in an
    order nothing controls, while native threads we do not own (the CUDA
    driver's, Inductor / Triton workers, BLAS pools) are alive. A clean `quit`
    once ended in SIGSEGV on the GPU after every answer (exit -11, a NULL
    write inside the interpreter, no traceback). The exact culprit is not
    established -- those native threads and C-extension destructors are the
    likely suspects -- but every candidate runs during finalization, and
    `os._exit` skips finalization: the crash class every other exit path here
    already avoids with `_hard_exit`. So: run the `atexit` handlers here, at
    one point (logging, our trace flushes, torch's own shutdown hooks), flush
    both streams, and leave with ``rc``, within `_EXIT_HANDLERS_LIMIT_S`.

    The handlers now run beside the live, idle owner threads. torch's
    Python-level ``atexit`` registrations are log / statistics dumps,
    cache-file moves and Inductor's compile-worker pool shutdown; ours write
    trace files from buffers the idle owners no longer append to. One does
    touch the device: ``atexit`` also runs live ``weakref.finalize``
    callbacks, and Inductor's cudagraph-trees finalizer drops the tree
    manager from the main thread, freeing graph execs and the private
    memory pool that live in the owner thread's ``threading.local``
    (#1757 review B). Believed safe: the owner is idle on its queue, holding
    neither the tree lock nor any stream work; and the same finalizer ran
    at exit in every earlier clean session (with the owner already dead).
    Only for a process started as the engine
    (`cli.launched_as_engine_process`, no explicit ``argv``): an in-process
    caller keeps its interpreter."""
    # Nothing may hold the exit: Inductor's compile-worker shutdown alone can
    # wait up to 300 s per pool. Past `_EXIT_HANDLERS_LIMIT_S` the process
    # leaves without the handlers still running (#1757 review B).
    def _limit_reached() -> None:
        # The deadline never waits on a write: the note gets at most
        # `_LIMIT_NOTE_S` on its own daemon thread, and the exit follows
        # whatever the note did -- no flush, nothing that a stuck stream
        # (a handler blocked writing it) could hold (#1757 review B, Q4).
        _bounded_call(lambda: _stderr_note(
            f"deepfin: exit handlers still running after {_EXIT_HANDLERS_LIMIT_S:g} s; "
            f"exiting with status {rc} without them"), _LIMIT_NOTE_S)
        _exit_now(rc)

    limit = threading.Timer(_EXIT_HANDLERS_LIMIT_S, _limit_reached)
    limit.daemon = True
    limit.start()
    run_exitfuncs = getattr(atexit, "_run_exitfuncs", None)
    if callable(run_exitfuncs):
        with contextlib.suppress(BaseException):
            run_exitfuncs()
    limit.cancel()
    _hard_exit(rc)


# The bound on `leave_process`'s exit handlers (a seam for tests).
_EXIT_HANDLERS_LIMIT_S = 5.0
# The most the exit-handler limit waits for its note before it exits.
_LIMIT_NOTE_S = 0.25


def _hard_exit(rc: int) -> NoReturn:
    """Flush both streams, then leave without interpreter finalization.

    Not stdout once a quit-path print found it stuck: the flush would block on
    the same undrained pipe (or on the buffer lock its blocked writer holds)."""
    _flush_streams_bounded()
    _exit_now(rc)


def _flush_streams_bounded() -> None:
    """`_hard_exit`'s flushes, never longer than `_EXIT_FLUSH_LIMIT_S`: a
    writer blocked in `write` on an undrained pipe holds the stream's buffer
    lock, and a flush would wait for it with no end (#1757 review B's
    exit-path sweep)."""
    streams = (sys.stderr,) if stdout_stuck() else (sys.stdout, sys.stderr)

    def flush() -> None:
        for stream in streams:
            with contextlib.suppress(Exception):
                stream.flush()

    _bounded_call(flush, _EXIT_FLUSH_LIMIT_S)


# The bound on `_hard_exit`'s stream flushes.
_EXIT_FLUSH_LIMIT_S = 0.5


def _exit_now(rc: int) -> NoReturn:
    """``os._exit`` (a seam for tests)."""
    os._exit(rc)


def _configure_logging(level_name: str) -> None:
    """Logs go to stderr: stdout is reserved for the UCI protocol.

    Through `BoundedStderrHandler`, never a plain stream handler: a GUI that
    never reads stderr lets the pipe fill, and a log line written mid-session
    (a handler failure on the command thread, a search note) then blocked its
    thread with no bound -- on the command thread, every later command (#1774).
    A full stderr now drops the line instead. Warnings are routed through
    logging for the same reason: their default ``showwarning`` writes to
    ``sys.stderr`` directly, and so are torch's own loggers and the
    uncaught-exception hooks of threads and finalizers."""
    handler = BoundedStderrHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    logging.basicConfig(
        level=getattr(logging, level_name.upper(), logging.WARNING),
        handlers=[handler],
    )
    logging.captureWarnings(True)
    # A record on a logger with no handler of its own and propagation off
    # (torch's off-by-default artifact loggers, created with propagate=False
    # when their module is first imported) goes to `logging.lastResort`, a raw
    # stderr writer: bounded too, at its usual WARNING threshold.
    logging.lastResort = BoundedStderrHandler(logging.WARNING)
    # torch's loggers carry their own raw stderr handler (propagate off); a
    # thread's uncaught exception and an unraisable one print raw by default.
    # All of them now go through the root handlers: bounded, and a LogFile.
    route_stderr_loggers_to_root()
    threading.excepthook = log_thread_exception
    sys.unraisablehook = log_unraisable


def _drain_builder(builder: threading.Thread, rc: int) -> None:
    """Join the startup builder, bounded; hard-exit if it is still in torch.

    ``quit`` during compile/warmup used to return from ``main`` with the daemon
    builder still inside torch. Interpreter finalization then tore down state
    under a live C++ thread and the process sometimes died with "terminate
    called without an active exception" (SIGABRT, exit 134) -- a crash report
    for a clean quit. The builder was already signalled; give it a bounded
    chance to close what it built, and if it is still running, flush stdout and
    exit with ``rc`` without finalizing anything it holds.
    """
    # An already-ended builder returns at once from the join; the OS-thread wait
    # (utils/thread_join) still runs: it ran torch work and teardown follows.
    join_thread(builder, _BUILDER_JOIN_TIMEOUT_S)
    if builder.is_alive():
        _stderr_note("deepfin: startup build still running at shutdown; exiting without it")
        _hard_exit(rc)


if __name__ == "__main__":
    raise SystemExit(main())
