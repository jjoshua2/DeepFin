"""Dispatchers that wrap one or more GPU evaluators for concurrent access.

- ``ThreadSafeGPUDispatcher``: single evaluator + lock (minimum safety for
  multi-threaded callers sharing pinned buffers).
- ``CUDAOwnerDispatcher``: single producer + persistent CUDA owner thread,
  preserving the direct evaluator's pinned in-place API.
- ``MultiGPUDispatcher``: N evaluators, route each call to the device with
  the smallest in-flight call count (ties broken round-robin).

``ThreadSafeGPUDispatcher`` forwards the slot-pool inplace API
(``get_input_buffer`` / ``evaluate_inplace`` / ``evaluate_inplace_async``)
when the wrapped evaluator implements it. UCI single-game searches thus
skip the input + output memcpys.

Slot-pool API contract under the dispatcher: callers must hold a slot for
its full write→submit→read cycle. The lock serializes submits but does
not prevent two threads picking the same slot — that's the caller's job.
gumbel_c uses one Python thread (with two slots for its own pipeline), so
the constraint is satisfied.

``MultiGPUDispatcher`` deliberately does not forward the inplace API: its
value is in the dispatch logic, which slot-aliasing would route around.
"""
from __future__ import annotations

import contextlib
import importlib
import queue
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from chess_anti_engine.async_safety import CompletionEvent

import numpy as np
import torch

from chess_anti_engine.inference import BatchEvaluator, accepts_live_rows
from chess_anti_engine.uci import wedge


def live_rows_kw(live_rows: int | None) -> dict[str, Any]:
    """Forward ``live_rows`` only when given: a wrapper's call is unchanged
    otherwise, so an inner without the keyword still works untraced."""
    return {} if live_rows is None else {"live_rows": int(live_rows)}


def supports_inplace_api(evaluator: object) -> bool:
    """True when ``evaluator`` really implements the pinned slot-pool API.

    Wrappers (``ThreadSafeGPUDispatcher`` / ``CUDAOwnerDispatcher``) define
    the forwarder methods unconditionally, so a bare ``hasattr`` triple on a
    wrapper succeeds even when the wrapped inner (e.g. ``MultiGPUDispatcher``)
    lacks the slot API — the call then dies with AttributeError mid-search.
    Wrappers expose an explicit ``supports_inplace_api`` that recurses into
    their inner; plain evaluators fall back to the hasattr triple.
    """
    explicit = getattr(evaluator, "supports_inplace_api", None)
    if explicit is not None:
        return bool(explicit)
    return (
        hasattr(evaluator, "get_input_buffer")
        and hasattr(evaluator, "get_input_buffer_bf16_bits")
        and hasattr(evaluator, "evaluate_inplace_async")
    )


@dataclass(slots=True)
class _OwnerCall:
    callback: Callable[[], object]
    done: threading.Event
    result: list[object | BaseException | None]


class ThreadSafeGPUDispatcher:
    def __init__(self, evaluator: BatchEvaluator) -> None:
        self._eval = evaluator
        self._lock = threading.Lock()

    def evaluate_encoded(
        self, x: np.ndarray, relations: np.ndarray | None = None, *,
        live_rows: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        kw = live_rows_kw(live_rows)
        with self._lock:
            if relations is not None:
                return self._eval.evaluate_encoded(x, relations=relations, **kw)
            return self._eval.evaluate_encoded(x, **kw)

    def evaluate_legal_bf16(
        self, x: np.ndarray, legal_flat: np.ndarray, legal_counts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            return self._eval.evaluate_legal_bf16(  # pyright: ignore[reportAttributeAccessIssue]
                x, legal_flat, legal_counts,
            )

    @property
    def supports_input_bf16_bits(self) -> bool:
        return bool(getattr(self._eval, "supports_input_bf16_bits", False))

    @property
    def supports_legal_bf16(self) -> bool:
        # Honor the inner evaluator's opt-out (CAE_UCI_COMPACT_BF16 gate) —
        # a bare hasattr would re-enable the compact path the gate disabled.
        return bool(getattr(
            self._eval, "supports_legal_bf16",
            hasattr(self._eval, "evaluate_legal_bf16"),
        ))

    @property
    def max_batch(self) -> int:
        return int(getattr(self._eval, "_max_batch", getattr(self._eval, "max_batch", 0)))

  # Inplace API forwarders. Defined unconditionally, so hasattr() on the
  # wrapper always succeeds even when the inner lacks the slot API —
  # callers must probe via supports_inplace_api() (below), never hasattr.
    @property
    def supports_inplace_api(self) -> bool:
        return supports_inplace_api(self._eval)

    @property
    def n_slots(self) -> int:
        return int(getattr(self._eval, "n_slots", 1))

    @property
    def _max_batch(self) -> int:
        return self.max_batch

    @property
    def async_backend(self) -> Any:
        return self._eval

    def get_input_buffer(self, bsz: int, slot: int = 0) -> np.ndarray:
        return self._eval.get_input_buffer(bsz, slot=slot)  # pyright: ignore[reportAttributeAccessIssue]

    def get_input_buffer_bf16_bits(self, bsz: int, slot: int = 0) -> np.ndarray:
  # gumbel_c gates on supports_input_bf16_bits (forwarded above) AND
  # hasattr of this getter; without the forwarder the wrapped
  # AOTEvaluator/DirectGPUEvaluator bf16 zero-copy path silently fell
  # back to float32 staging.
        return self._eval.get_input_buffer_bf16_bits(bsz, slot=slot)  # pyright: ignore[reportAttributeAccessIssue]

    def evaluate_inplace(
        self, bsz: int, *, copy_out: bool = True, slot: int = 0,
        relations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            if relations is not None:
                return self._eval.evaluate_inplace(  # pyright: ignore[reportAttributeAccessIssue]
                    bsz, copy_out=copy_out, slot=slot, relations=relations,
                )
            return self._eval.evaluate_inplace(  # pyright: ignore[reportAttributeAccessIssue]
                bsz, copy_out=copy_out, slot=slot,
            )

    def evaluate_inplace_async(
        self, bsz: int, *, slot: int = 0, relations: np.ndarray | None = None,
        live_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, CompletionEvent | None]:
        kw = live_rows_kw(live_rows)
        with self._lock:
            if relations is not None:
                return self._eval.evaluate_inplace_async(bsz, slot=slot, relations=relations, **kw)  # pyright: ignore[reportAttributeAccessIssue]
            return self._eval.evaluate_inplace_async(bsz, slot=slot, **kw)  # pyright: ignore[reportAttributeAccessIssue]

    def evaluate_encoded_async(
        self, x: np.ndarray, relations: np.ndarray | None = None, *,
        live_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, CompletionEvent | None]:
        kw = live_rows_kw(live_rows)
        with self._lock:
            if relations is not None:
                return self._eval.evaluate_encoded_async(x, relations=relations, **kw)  # pyright: ignore[reportAttributeAccessIssue]
            return self._eval.evaluate_encoded_async(x, **kw)  # pyright: ignore[reportAttributeAccessIssue]

    @property
    def accepts_live_rows(self) -> bool:
        return accepts_live_rows(self._eval)


_CUDAGRAPH_TREES_MODULE = "torch._inductor.cudagraph_trees"
_cudagraph_import_lock = threading.Lock()
# The thread that imported ``torch._inductor.cudagraph_trees`` for this process
# when the first caller was not the main thread; it never ends (#1755).
_cudagraph_import_anchor: threading.Thread | None = None
# Set once the anchor's import attempt has finished. Every off-main caller that
# finds the anchor waits for it: returning while the anchor has not yet begun
# the import would let that caller's own import run the module first.
_cudagraph_anchor_imported = threading.Event()


def _cudagraph_import_anchor_main() -> None:
    try:
        # A failure is seen again by the caller's own import of the module.
        with contextlib.suppress(Exception):
            importlib.import_module(_CUDAGRAPH_TREES_MODULE)
    finally:
        _cudagraph_anchor_imported.set()
    # Never end: this thread's C++ thread-local store now holds the module's
    # stashed objects, which must not be torn down while the process runs.
    threading.Event().wait()


def import_cudagraph_trees_on_lasting_thread() -> None:
    """Import ``torch._inductor.cudagraph_trees`` on a thread that never ends
    while the process runs: the calling thread if it is the main thread,
    otherwise one parked daemon thread, started once per process.

    Why (#1755). At import the module stores its importing thread's
    ``threading.local`` dicts in that thread's C++ thread-local store
    (``torch._C._stash_obj_in_tls``). Before torch 2.12 that call does not take
    a reference (measured on 2.10: the refcount does not change). Upstream
    added the missing ``Py_INCREF`` in commit f6ef243ef8b0 (PyTorch PR 173568),
    first released in v2.12.0, so this workaround is needed for torch < 2.12
    only; on newer torch it just keeps the stash off ending threads and can be
    dropped once the floor is >= 2.12. When the importing thread ends, its
    thread state is cleared first and
    the dicts are freed; then, at the OS thread's exit, torch's thread-local
    destructor drops a reference to that freed memory. If the memory already
    holds a new object, that object loses a reference it owns and is freed
    while still in use. Before this function, the first importer was the first
    ``CUDAOwnerDispatcher`` owner thread (``bootstrap_cudagraph_tls``), which
    an evaluator rebuild or ``quit`` ends mid-process. On CPU (torch 2.10,
    CPython 3.10), threads that each stash a ``threading.local`` dict this way
    and end made a main-thread dict lose a reference within at most a few
    hundred threads, and the process then segfaulted, in 6 runs of 6; a thread
    that imports the module itself and ends did it in 1 process of 120.

    Imported here, the store is filled on a thread that does not end, and every
    evaluator thread gets its own Python-owned dicts from
    :func:`bootstrap_cudagraph_tls` instead, so its thread-local store has no
    Python objects to drop when it ends. If another thread imported the module
    first, this does nothing (it cannot move the store). One attempt per
    process."""
    global _cudagraph_import_anchor
    # Once the module is in ``sys.modules`` its importer has begun running it,
    # and a caller's own import waits on the module lock until it is done.
    if _CUDAGRAPH_TREES_MODULE in sys.modules:
        return
    if threading.current_thread() is threading.main_thread():
        with contextlib.suppress(Exception):
            importlib.import_module(_CUDAGRAPH_TREES_MODULE)
        return
    with _cudagraph_import_lock:
        if _cudagraph_import_anchor is None and _CUDAGRAPH_TREES_MODULE not in sys.modules:
            anchor = threading.Thread(
                target=_cudagraph_import_anchor_main,
                name="cudagraph-import-anchor", daemon=True,
            )
            anchor.start()
            _cudagraph_import_anchor = anchor
    if _cudagraph_import_anchor is not None:
        _cudagraph_anchor_imported.wait()


def bootstrap_cudagraph_tls() -> None:
    """Initialize Inductor cudagraph tree TLS on the *current* thread.

    ``torch._inductor.cudagraph_trees`` stashes tree managers via
    ``_stash_obj_in_tls`` so *autograd*-spawned threads inherit them, but
    ordinary ``threading.Thread`` workers (CUDA owner, multi-GPU pool /
    RPG groups) start with an empty ``threading.local()`` and hit
    ``assert _is_key_in_tls("tree_manager_containers")`` on first capture.

    Mirroring the module-level main-thread init — a per-thread empty
    container dict + lock map — makes reduce-overhead / max-autotune safe
    on those workers. Each thread owns its managers; multi-GPU factories
    still serialize first capture across devices.

    The module itself is imported on a thread that never ends
    (:func:`import_cudagraph_trees_on_lasting_thread`, #1755), never by the
    worker calling this, which usually ends before the process does.
    """
    from collections import defaultdict

    import_cudagraph_trees_on_lasting_thread()
    try:
        import torch._inductor.cudagraph_trees as ct
    except Exception:
        return
    local = getattr(ct, "local", None)
    if local is None:
        return
    if not hasattr(local, "tree_manager_containers"):
        local.tree_manager_containers = {}
    if not hasattr(local, "tree_manager_locks"):
        local.tree_manager_locks = defaultdict(threading.Lock)


_STASH_KEYS = ("tree_manager_containers", "tree_manager_locks")
_stash_probe_lock = threading.Lock()
# Does ``torch._C._stash_obj_in_tls`` take no reference (torch < 2.12, #1755)?
# One answer per function object the name was bound to when probed. The probe
# measures whatever is bound there: a wrapper that keeps its own reference (a
# test's, say) reads as "takes a reference", which is true of calls made
# through that wrapper and false of the native function. Keying on the bound
# object means no answer outlives the binding it measured (Codex P2 / review A
# on #1778). Production binds nothing over the native function.
_stash_steals_by_fn: dict[object, bool] = {}
# Process-lifetime objects: the probe objects, and what released keys point at.
_stash_lasting: list[object] = []
_stash_sentinels: dict[str, object] = {}


def _stash_steals_reference(stash: Any) -> bool:
    """Probe, once per binding ``stash`` of ``torch._C._stash_obj_in_tls``,
    whether the TLS stash takes a reference. Each probe object stays stashed,
    under its own key, on the probing thread, so it is kept alive for the
    process and, when the stash took no reference, given the store's one."""
    import ctypes

    with _stash_probe_lock:
        steals = _stash_steals_by_fn.get(stash)
        if steals is None:
            probe: dict[str, object] = {}
            key = f"cae_stash_reference_probe_{len(_stash_lasting)}"
            _stash_lasting.append(probe)
            before = sys.getrefcount(probe)
            stash(key, probe)
            steals = sys.getrefcount(probe) == before
            if steals:
                ctypes.pythonapi.Py_IncRef(ctypes.py_object(probe))
            _stash_steals_by_fn[stash] = steals
        return steals


def release_cudagraph_tls_stash() -> None:
    """Point this thread's stashed cudagraph objects at process-lifetime
    sentinels; call it on a thread that ran compiled TRAINING code, before the
    thread ends.

    Inference threads never stash (:func:`bootstrap_cudagraph_tls`). A training
    thread needs the stash: autograd copies it to the device threads that run
    the backward, where Inductor finds the tree managers only through it. On
    torch < 2.12 the stash holds no reference (#1755), so when such a thread
    ends, its thread-local destructor drops a reference to dicts its thread
    state already freed. Overwriting each key with a sentinel, after paying the
    reference the overwrite drops on such a torch, moves that: the thread's own
    dicts (and its tree managers) are freed by its thread-state teardown, with
    the interpreter, and the destructor only drops a reference to a sentinel
    that lives as long as the process. No-op on a thread with nothing stashed.
    """
    import ctypes
    from collections import defaultdict

    import torch

    if not any(torch._C._is_key_in_tls(key) for key in _STASH_KEYS):
        return
    # One binding for the probe and the overwrites, so the answer always
    # describes the function that does the overwrite.
    stash = torch._C._stash_obj_in_tls
    steals = _stash_steals_reference(stash)
    for key in _STASH_KEYS:
        if not torch._C._is_key_in_tls(key):
            continue
        with _stash_probe_lock:
            sentinel = _stash_sentinels.setdefault(
                key, {} if key == "tree_manager_containers" else defaultdict(threading.Lock),
            )
        old = torch._C._get_obj_in_tls(key)
        if old is sentinel:
            continue
        if steals:
            # The overwrite below destroys the old entry, which drops one
            # reference it never took: pay it. The new entry takes none either:
            # give it the sentinel's.
            ctypes.pythonapi.Py_IncRef(ctypes.py_object(old))
            ctypes.pythonapi.Py_IncRef(ctypes.py_object(sentinel))
        stash(key, sentinel)
        del old


class CUDAOwnerDispatcher:
    """Run every CUDA evaluator call on one persistent owner thread.

    This wrapper is for a single producer. It preserves torch.compile/cudagraph thread affinity while
    forwarding the evaluator's pinned in-place API directly, with no batch
    concatenate/slice machinery.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        # Before the owner exists, so the owner (which ends at close) never is
        # the module's importing thread (#1755); on the main thread this
        # imports here and starts no anchor thread.
        import_cudagraph_trees_on_lasting_thread()
        self._queue: queue.Queue[_OwnerCall | None] = queue.Queue()
        self._state_lock = threading.Lock()
        self._closed = False
        self._owner = threading.Thread(
            # Runs every evaluator call: after a device fault in the UCI
            # engine it parks instead of ending (``uci.wedge``; inert in
            # selfplay, which never notes a device fault).
            target=wedge.parking(self._owner_loop),
            name="cuda-owner-dispatcher",
            daemon=True,
        )
        self._owner.start()

    def _owner_loop(self) -> None:
        bootstrap_cudagraph_tls()
        while True:
            call = self._queue.get()
            if call is None:
                return
            try:
                call.result[0] = call.callback()
            except BaseException as exc:
                call.result[0] = exc
            finally:
                call.done.set()

    def _call(self, callback: Callable[[], object]) -> object:
        done = threading.Event()
        result: list[object | BaseException | None] = [None]
        call = _OwnerCall(callback=callback, done=done, result=result)
        with self._state_lock:
            if self._closed:
                raise RuntimeError("CUDAOwnerDispatcher is closed")
            self._queue.put(call)
        done.wait()
        got = result[0]
        if isinstance(got, BaseException):
            raise got
        return got

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        if self._owner.is_alive():
            # Returns once the owner ended, or parked after a UCI device fault.
            wedge.join_unless_wedged(self._owner, 30.0)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def evaluate_encoded(
        self, x: np.ndarray, relations: np.ndarray | None = None, *,
        live_rows: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        kw = live_rows_kw(live_rows)
        return cast(
            "tuple[np.ndarray, np.ndarray]",
            self._call(
                lambda: self._inner.evaluate_encoded(x, relations=relations, **kw)
                if relations is not None else self._inner.evaluate_encoded(x, **kw)
            ),
        )

    def evaluate_legal_bf16(
        self, x: np.ndarray, legal_flat: np.ndarray, legal_counts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        return cast(
            "tuple[np.ndarray, np.ndarray]",
            self._call(
                lambda: self._inner.evaluate_legal_bf16(x, legal_flat, legal_counts)
            ),
        )

    def evaluate_encoded_async(
        self, x: np.ndarray, relations: np.ndarray | None = None, *,
        live_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, CompletionEvent | None]:
        kw = live_rows_kw(live_rows)
        return cast(
            "tuple[torch.Tensor, torch.Tensor, CompletionEvent | None]",
            self._call(
                lambda: self._inner.evaluate_encoded_async(x, relations=relations, **kw)
                if relations is not None else self._inner.evaluate_encoded_async(x, **kw)
            ),
        )

    @property
    def accepts_live_rows(self) -> bool:
        return accepts_live_rows(self._inner)

    @property
    def async_backend(self) -> Any:
        return self._inner

    @property
    def search_leaf_row_cap(self) -> int | None:
        """Forward the inner's Gumbel leaf-row cap (see
        ``MultiGPUDispatcher.search_leaf_row_cap``); None when it has none."""
        cap = getattr(self._inner, "search_leaf_row_cap", None)
        if isinstance(cap, bool) or not isinstance(cap, int):
            return None
        return cap

    def get_input_buffer(self, bsz: int, slot: int = 0) -> np.ndarray:
        return self._inner.get_input_buffer(bsz, slot=slot)

    def get_input_buffer_bf16_bits(self, bsz: int, slot: int = 0) -> np.ndarray:
        return self._inner.get_input_buffer_bf16_bits(bsz, slot=slot)

    def evaluate_inplace_async(
        self, bsz: int, *, slot: int = 0, relations: np.ndarray | None = None,
        live_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, CompletionEvent | None]:
        kw = live_rows_kw(live_rows)
        return cast(
            "tuple[torch.Tensor, torch.Tensor, CompletionEvent | None]",
            self._call(
                lambda: self._inner.evaluate_inplace_async(
                    bsz, slot=slot, relations=relations, **kw,
                ) if relations is not None else self._inner.evaluate_inplace_async(
                    bsz, slot=slot, **kw,
                )
            ),
        )

    @property
    def supports_inplace_api(self) -> bool:
        return supports_inplace_api(self._inner)

    @property
    def n_slots(self) -> int:
        return int(getattr(self._inner, "n_slots", 1))

    @property
    def _max_batch(self) -> int:
        return self.max_batch

    @property
    def max_batch(self) -> int:
        return int(getattr(self._inner, "_max_batch", getattr(self._inner, "max_batch", 0)))

    @property
    def supports_input_bf16_bits(self) -> bool:
        return bool(getattr(self._inner, "supports_input_bf16_bits", False))

    @property
    def supports_legal_bf16(self) -> bool:
        return bool(getattr(self._inner, "supports_legal_bf16", False))


class MultiGPUDispatcher:
    """Route ``evaluate_encoded`` across N device-local evaluators.

    Each evaluator lives on its own CUDA device (or CPU, for testing)
    with its own pinned buffers, compiled graph, and lock. On every call
    the dispatcher picks the evaluator with the fewest in-flight calls
    (ties broken round-robin) and serializes that device's buffer access
    on its lock.
    """

    def __init__(self, evaluators: Sequence[BatchEvaluator]) -> None:
        if not evaluators:
            raise ValueError("MultiGPUDispatcher requires at least one evaluator")
        self._evals = list(evaluators)
        self._locks = [threading.Lock() for _ in self._evals]
        self._inflight = [0] * len(self._evals)
        self._select_lock = threading.Lock()
        self._rr = 0  # round-robin tiebreaker cursor

    @property
    def accepts_live_rows(self) -> bool:
        """Forwarded to the picked device, so every device must take it."""
        return all(accepts_live_rows(ev) for ev in self._evals)

    def evaluate_encoded(
        self, x: np.ndarray, relations: np.ndarray | None = None, *,
        live_rows: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        kw = live_rows_kw(live_rows)
        idx = self._pick_device()
        try:
            with self._locks[idx]:
                if relations is not None:
                    return self._evals[idx].evaluate_encoded(x, relations=relations, **kw)
                return self._evals[idx].evaluate_encoded(x, **kw)
        finally:
            with self._select_lock:
                self._inflight[idx] -= 1

    def evaluate_legal_bf16(
        self, x: np.ndarray, legal_flat: np.ndarray, legal_counts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        idx = self._pick_device()
        try:
            with self._locks[idx]:
                return self._evals[idx].evaluate_legal_bf16(  # pyright: ignore[reportAttributeAccessIssue]
                    x, legal_flat, legal_counts,
                )
        finally:
            with self._select_lock:
                self._inflight[idx] -= 1

    def evaluate_encoded_async(
        self, x: np.ndarray, relations: np.ndarray | None = None, *,
        live_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, CompletionEvent | None]:
        """The async entry, run SYNCHRONOUSLY: the result is copied out and no
        completion event is returned.

        ``CUDAOwnerDispatcher`` (the compiled single-submitter wrapper) always
        exposes ``evaluate_encoded_async`` and classic Gumbel takes its async
        path whenever that attribute exists, so ``--devices a,b --compile
        --no-multi-gpu-pucv`` died at startup with an AttributeError here. A
        true async hand-off would return views of the PICKED device's pinned
        slot after its lock is released, where a concurrent call routed to the
        same device could overwrite them; owned copies cannot race. The lost
        overlap only affects this non-default multi-device routing chain.
        """
        pol, wdl = self.evaluate_encoded(x, relations=relations, live_rows=live_rows)
        return (
            torch.from_numpy(np.array(pol, dtype=np.float32, copy=True)),
            torch.from_numpy(np.array(wdl, dtype=np.float32, copy=True)),
            None,
        )

    @property
    def search_leaf_row_cap(self) -> int | None:
        """The largest batch EVERY device accepts (its ``max_batch``).

        This dispatcher has no pinned in-place API, so classic Gumbel takes its
        copying path, where the leaf buffer is NOT capped at the evaluator's
        ``_max_batch`` unless the evaluator advertises this (as
        ``EncodedEvalCache`` does). Without it ``MaxBatch`` below the leaf
        buffer (e.g. ``--max-batch 256``) handed a device a 384-row batch and
        startup failed with ``batch 384 > max 256``. The cap is what the
        single-device in-place path already applies, so both chains run the
        same search shape; at ``MaxBatch`` >= the leaf buffer it changes nothing.
        """
        caps = [
            getattr(e, "_max_batch", getattr(e, "max_batch", None)) for e in self._evals
        ]
        ints = [int(c) for c in caps if isinstance(c, int) and not isinstance(c, bool) and c > 0]
        if len(ints) != len(caps):
            return None
        return min(ints)

    def _pick_device(self) -> int:
        with self._select_lock:
            best = 0
            best_load = self._inflight[0]
            for i in range(1, len(self._inflight)):
                if self._inflight[i] < best_load:
                    best = i
                    best_load = self._inflight[i]
            ties = [i for i, n in enumerate(self._inflight) if n == best_load]
            if len(ties) > 1:
                best = ties[self._rr % len(ties)]
                self._rr = (self._rr + 1) % len(self._evals)
            self._inflight[best] += 1
            return best

    @property
    def n_devices(self) -> int:
        return len(self._evals)

    @property
    def max_batch(self) -> int:
        return int(getattr(self._evals[0], "_max_batch",
                           getattr(self._evals[0], "max_batch", 0)))

    @property
    def supports_input_bf16_bits(self) -> bool:
        return all(
            bool(getattr(evaluator, "supports_input_bf16_bits", False))
            for evaluator in self._evals
        )

    @property
    def supports_legal_bf16(self) -> bool:
        return all(
            getattr(e, "supports_legal_bf16", hasattr(e, "evaluate_legal_bf16"))
            for e in self._evals
        )
