"""One evaluator owner for a collect attempt: CPU-only search workers, one model on one device.

``collect --collect-evaluator shared`` (default ``per-process``; ``collect.CollectSettings``). Each search worker
gets its own shared-memory slot (``inference._InferenceSlot``: input rows, dense fp32 policy, WDL) and its own
pipe. A worker writes a request's rows into its slot and sends ``(request_id, submitted)``; the owner forwards
the rows and answers with the request id once the outputs are in the slot. A worker has at most one request
outstanding, and it reads only rows of its own slot.

Batching. Without coalescing (``coalesce_rows`` 0) every request is forwarded alone, in arrival order, with its
own rows and chunk spans: the forwards the per-process evaluator would run, so the outputs are those of the
per-process collect for an evaluator whose output does not depend on anything but the forward's own rows. With
coalescing the owner packs the pending requests of all workers, in arrival (FIFO) order, into batches of at most
``coalesce_rows`` rows, and may split a request across batches; a worker gets its reply after its last row is
back. Latency is bounded: the oldest pending request waits at most ``coalesce_wait_ms`` for company (from its
submission), then everything queued goes, and every worker's request is at most K - 1 requests behind.

Transports (``transport`` in the owner record):
  ``host``    the owner gathers the requests' rows into its evaluator's input, forwards them, and scatters the
              outputs back into the slots: two host copies per row. The only transport on CPU.
  ``direct``  CUDA only. Every slot is page-locked once (``cudaHostRegister``); each forward chunk is copied by
              DMA from the slots into the evaluator's static graph input, and its outputs by DMA from the graph
              output straight into the slots (``inference.forward_parts``). No host copy of a row. It needs every
              slot registered and every chunk within a captured graph.
``CAE_COLLECT_OWNER_TRANSPORT`` picks one: ``auto`` (the default) runs ``direct`` where it can and otherwise ``host``,
with a printed warning and the reason in the record; ``direct`` fails the collect where it cannot run; ``host``
forces ``host`` (an A/B for the GPU qualification).
The per-request work is a pipe message each way and a few slot-header reads (Python, tens of microseconds);
the per-row work is the copies above. ``scripts/bench_collect_owner.py transport`` measures both on CPU.

Failure. An owner that exits closes every pipe: a waiting worker reads EOF, a worker between requests sees the
pipe readable (a live owner writes only in reply), and both raise ``SharedEvaluatorOwnerDied``. A worker that
waits ``CAE_COLLECT_OWNER_TIMEOUT_S`` (default 1800 s) for one reply raises ``SharedEvaluatorOwnerHung``. The
collect driver turns either into a failed, resumable collect (``collect._run_shared``). The owner never answers
a request it did not forward: an error in a forward ends the owner, and every worker with it. An owner whose network
is no longer the one it announced raises ``SharedEvaluatorNetworkChanged``: that attempt's rows are set aside, never
kept by a resume (``collect._set_changed_network_aside``).
"""
from __future__ import annotations

import json
import math
import os
import resource
import sys
import time
from collections import Counter, deque
from collections.abc import Callable
from contextlib import ExitStack, closing, nullcontext
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, wait
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import torch

from chess_anti_engine.inference import (
    _MODE_DENSE_F32,
    _REQUEST_ID_MASK,
    _STATE_IDLE,
    _STATE_REQUEST,
    _STATE_RESPONSE,
    _InferenceSlot,
    _SlotLayout,
    compiled_forward_rows,
)

TRANSPORT_ENV = "CAE_COLLECT_OWNER_TRANSPORT"
TRANSPORTS = ("auto", "direct", "host")
TIMEOUT_ENV = "CAE_COLLECT_OWNER_TIMEOUT_S"
DEFAULT_TIMEOUT_S = 1800.0
# The owner re-reads its network's identity (mcts/leaf_cache.network_identity) every this many batches and at the
# end; a change fails the collect (the workers' leaf caches would hold the old network's answers).
IDENTITY_CHECK_EVERY = 4096


class SharedEvaluatorOwnerDied(RuntimeError):
    """The collect owner closed its connection before the worker was done."""


class SharedEvaluatorOwnerHung(SharedEvaluatorOwnerDied):
    """The collect owner did not answer one request within the timeout."""


class SharedEvaluatorNetworkChanged(RuntimeError):
    """The owner's network is not the one its workers' leaf caches are bound to: no row of the attempt can be kept."""


@dataclass(frozen=True)
class OwnerHello:
    """The owner's answer to a worker's first message, after the model is loaded."""

    model_device: str
    cuda_graphs: bool
    heads_only: bool
    # The network the owner serves, fixed for the owner's life: the workers' leaf caches are bound to it.
    network: str


def owner_transport(*, cuda: bool) -> str:
    """The owner transport asked for: ``auto`` (``CAE_COLLECT_OWNER_TRANSPORT`` unset or ``auto``: ``direct`` where it
    can run, else ``host`` with a printed warning), ``direct`` (or the collect fails) or ``host``. Any other value is
    refused, and so is ``direct`` off CUDA, where there is nothing to register."""
    want = os.environ.get(TRANSPORT_ENV, "").strip() or "auto"
    if want not in TRANSPORTS:
        raise ValueError(f"{TRANSPORT_ENV} must be one of {', '.join(TRANSPORTS)}, got {want!r}")
    if want == "direct" and not cuda:
        raise ValueError(f"{TRANSPORT_ENV}=direct needs a CUDA collect: a CPU owner has no device to copy to")
    return want


def owner_timeout_s() -> float:
    raw = os.environ.get(TIMEOUT_ENV, "").strip()
    value = float(raw) if raw else DEFAULT_TIMEOUT_S
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{TIMEOUT_ENV} must be a positive number of seconds, got {raw!r}")
    return value


class SharedEvaluatorClient:
    """A search worker's evaluator: the per-process CPU evaluator's API (``LocalModelEvaluator``: dense encoded
    calls, synchronous completion), served by the owner. It must expose exactly the capabilities of the evaluator
    it replaces, so that ``gumbel_c`` and ``network_turn`` take the same code paths (and so make the same calls)
    as in the per-process collect."""

    # Per-call counters, not settings: the leaf cache (mcts/leaf_cache.py) puts every other plain attribute into
    # the network token, so an unlisted counter would empty the cache on every search.
    LEAF_CACHE_VOLATILE_ATTRS = frozenset({"request_id", "requests", "rows", "wait_seconds"})

    def __init__(self, slot: _InferenceSlot, pipe: Connection, capacity: int, *,
                 timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.slot = slot
        self.pipe = pipe
        self.capacity = int(capacity)
        self.timeout_s = float(timeout_s)
        self.request_id = 0
        self.requests = 0
        self.rows = 0
        self.wait_seconds = 0.0
        self.hello: OwnerHello | None = None

    def _exchange(self, message: Any) -> Any:
        try:
            self.pipe.send(message)
            if not self.pipe.poll(self.timeout_s) and not self.pipe.poll(0):
                raise SharedEvaluatorOwnerHung(f"collect evaluator owner sent no reply within {self.timeout_s:g} s "
                                               f"(set {TIMEOUT_ENV} to wait longer)")
            return self.pipe.recv()
        except (EOFError, OSError) as exc:
            raise SharedEvaluatorOwnerDied("collect evaluator owner disconnected") from exc

    def prepare(self) -> OwnerHello:
        """Block until the owner has loaded the model (the first worker's message starts the load)."""
        hello = self._exchange(None)
        if not isinstance(hello, OwnerHello):
            raise RuntimeError(f"collect evaluator owner answered prepare with {hello!r}")
        self.hello = hello
        return hello

    @property
    def leaf_cache_identity(self) -> str | None:
        """The network the owner serves (``OwnerHello.network``): the workers' leaf caches bind to it. The owner
        never changes its weights, and a new collect starts new workers (and so empty caches)."""
        return None if self.hello is None else self.hello.network

    @property
    def model_device(self) -> str | None:
        return None if self.hello is None else self.hello.model_device

    @property
    def cuda_graphs(self) -> bool:
        return bool(self.hello is not None and self.hello.cuda_graphs)

    def check_owner(self) -> None:
        """Between requests: a live owner writes only in reply, so a readable pipe is a closed one."""
        if self.pipe.poll():
            raise SharedEvaluatorOwnerDied("collect evaluator owner disconnected between requests")

    def stats(self) -> dict[str, Any]:
        return {"requests": self.requests, "rows": self.rows, "wait_seconds": self.wait_seconds}

    def _submit(self, rows: int, live_rows: int | None, *, copy_out: bool = True) -> tuple[np.ndarray, np.ndarray]:
        slot = self.slot
        if slot.state != _STATE_IDLE or not 0 < rows <= self.capacity:
            raise RuntimeError(f"invalid shared collect request for {rows} rows (capacity {self.capacity})")
        self.request_id = (self.request_id % _REQUEST_ID_MASK) + 1
        # The slot protocol's order (inference.py header map): payload and metadata, then the tag, then the state.
        slot.request_mode = _MODE_DENSE_F32
        slot.batch_size = rows
        slot.live_rows = 0 if live_rows is None else int(live_rows)  # 0: no count (inference.py header map)
        slot.request_id = self.request_id
        slot.state = _STATE_REQUEST
        t0 = time.monotonic()
        reply = self._exchange((self.request_id, t0))
        self.wait_seconds += time.monotonic() - t0
        if reply != self.request_id or slot.request_id != self.request_id or int(slot.state) != _STATE_RESPONSE:
            raise RuntimeError(f"shared collect response {reply!r} does not match request {self.request_id}")
        self.requests += 1
        self.rows += rows
        pol, wdl = slot.policy[:rows], slot.wdl[:rows]
        if copy_out:
            pol, wdl = pol.copy(), wdl.copy()
        slot.state = _STATE_IDLE
        return pol, wdl

    def _copy_input(self, x: np.ndarray, relations: np.ndarray | None) -> None:
        if relations is not None:
            raise ValueError("shared collect expects dense encodes without relation tensors")
        if x.dtype != np.float32:
            raise ValueError(f"shared collect expects float32 encodes, got {x.dtype}")
        self.slot.input[:len(x)] = x

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None, *,
                         live_rows: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        self._copy_input(x, relations)
        return self._submit(len(x), live_rows)

    def evaluate_encoded_async(self, x: np.ndarray, relations: np.ndarray | None = None, *,
                               live_rows: int | None = None) -> tuple[torch.Tensor, torch.Tensor, None]:
        # Complete on return. The outputs are copies: the 2-group pipeline holds two receipts at once.
        self._copy_input(x, relations)
        pol, wdl = self._submit(len(x), live_rows)
        return torch.from_numpy(pol), torch.from_numpy(wdl), None


class SharedCudaEvaluatorClient(SharedEvaluatorClient):
    """The per-process CUDA evaluator's API (``collect._evaluator``: a one-slot ``DirectGPUEvaluator`` without
    compact-legal or bf16-input transport), so the search keeps its batch shapes."""

    supports_inplace_api = True
    n_slots = 1

    def __init__(self, slot: _InferenceSlot, pipe: Connection, capacity: int, chunk_rows: int, *,
                 timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        super().__init__(slot, pipe, capacity, timeout_s=timeout_s)
        self._max_batch = int(capacity)
        self.forward_chunk_rows = int(chunk_rows)

    @property
    def accepts_live_rows(self) -> bool:
        """As ``DirectGPUEvaluator`` (the CPU client, like ``LocalModelEvaluator``, does not declare it: the search
        then passes no live count)."""
        return True

    def get_input_buffer(self, bsz: int, slot: int = 0) -> np.ndarray:
        if slot != 0 or not 0 <= bsz <= self.capacity:
            raise ValueError(f"invalid shared collect buffer: slot {slot}, {bsz} rows")
        return self.slot.input[:bsz]

    def _submit_inplace(self, bsz: int, slot: int, relations: np.ndarray | None,
                        live_rows: int | None, *, copy_out: bool = True) -> tuple[np.ndarray, np.ndarray]:
        if slot != 0 or relations is not None:
            raise ValueError("shared collect expects one dense input slot without relation tensors")
        return self._submit(bsz, live_rows, copy_out=copy_out)

    def evaluate_inplace(self, bsz: int, *, copy_out: bool = True, slot: int = 0,
                         relations: np.ndarray | None = None,
                         live_rows: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        return self._submit_inplace(bsz, slot, relations, live_rows, copy_out=copy_out)

    def evaluate_inplace_async(self, bsz: int, *, slot: int = 0, relations: np.ndarray | None = None,
                               live_rows: int | None = None) -> tuple[torch.Tensor, torch.Tensor, None]:
        pol, wdl = self._submit_inplace(bsz, slot, relations, live_rows)
        return torch.from_numpy(pol), torch.from_numpy(wdl), None


# --------------------------------------------------------------------------------------------------------------
# The owner
# --------------------------------------------------------------------------------------------------------------


@dataclass
class _Worker:
    proc: int
    pipe: Connection
    slot: _InferenceSlot
    # torch views of the slot (input, policy, wdl), for the "direct" transport
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    requests: int = 0
    rows: int = 0
    max_queue_seconds: float = 0.0


@dataclass
class _Request:
    worker: _Worker
    request_id: int
    submitted: float
    rows: int
    live: int | None  # the worker's count of rows that are not padding; None: it gave none
    received: float
    offset: int = 0
    started: float | None = None

    @classmethod
    def read(cls, worker: _Worker, request_id: int, submitted: float) -> _Request:
        slot = worker.slot
        # The tag first (inference.py header map), then the metadata.
        tag = slot.request_id
        rows, live = slot.batch_size, slot.live_rows
        if (tag != request_id or slot.state != _STATE_REQUEST or slot.request_mode != _MODE_DENSE_F32
                or not 0 < rows <= len(slot.input) or not 0 <= live <= rows):
            raise RuntimeError(f"collect worker {worker.proc}: invalid dense request {request_id} for {rows} rows "
                               f"({live} live, slot tag {tag})")
        return cls(worker, request_id, submitted, rows, live or None, time.monotonic())

    def live_in(self, rows: slice) -> int:
        """The live rows among this request's ``rows``: every one without a count, as in the evaluators' own
        forward-size records (a request without a count is an unpadded one, or no diagnostic is on)."""
        end = self.rows if self.live is None else self.live
        return max(0, min(rows.stop, end) - rows.start)


Part = tuple[_Request, slice, slice]


def take_batch(pending: deque[_Request], limit: int) -> list[Part]:
    """A FIFO prefix of the queued rows as one contiguous batch: (request, its rows, the batch rows)."""
    parts: list[Part] = []
    used = 0
    while pending and used < limit:
        request = pending[0]
        stop = min(request.rows, request.offset + limit - used)
        end = used + stop - request.offset
        parts.append((request, slice(request.offset, stop), slice(used, end)))
        request.offset = stop
        used = end
        if stop == request.rows:
            pending.popleft()
    return parts


def coalesced_forward_rows(rows: int, *, chunk: int | None, limit: int) -> int:
    """The rows a coalesced CUDA batch forwards: whole chunks, then the tail rounded up to a shape bucket
    (``compiled_forward_rows``) so the tail chunks reuse a bounded set of captured graphs."""
    if chunk is None or not limit:
        return rows
    full = (rows - 1) // chunk * chunk
    return full + compiled_forward_rows(rows - full, min(chunk, limit - full))


class _Percentiles:
    """Exact quantiles of a stream of values, all kept (a Python float each: a generation's owner answers some tens
    of thousands of requests)."""

    def __init__(self) -> None:
        self._values: list[float] = []

    def add(self, value: float) -> None:
        self._values.append(value)

    def summary(self) -> dict[str, float | None]:
        if not self._values:
            return {"p50": None, "p95": None, "p99": None, "max": None, "mean": None}
        a = np.asarray(self._values, dtype=np.float64)
        p50, p95, p99 = (float(v) for v in np.quantile(a, [0.5, 0.95, 0.99]))
        return {"p50": p50, "p95": p95, "p99": p99, "max": float(a.max()), "mean": float(a.mean())}


@dataclass
class _Phase:
    """Owner counters over one phase: ``steady`` while every worker is connected, ``drain`` after one left."""

    batches: int = 0
    requests: int = 0
    rows: int = 0
    forward_rows: int = 0
    busy_seconds: float = 0.0
    first: float | None = None
    last: float | None = None

    def add(self, started: float, finished: float, rows: int, forward_rows: int, requests: int) -> None:
        self.batches += 1
        self.requests += requests
        self.rows += rows
        self.forward_rows += forward_rows
        self.busy_seconds += finished - started
        self.first = started if self.first is None else self.first
        self.last = finished

    def record(self) -> dict[str, Any]:
        span = None if self.first is None or self.last is None else self.last - self.first
        return {"batches": self.batches, "requests": self.requests, "rows": self.rows,
                "forward_rows": self.forward_rows, "seconds": span, "busy_seconds": self.busy_seconds,
                "rows_per_s": self.rows / span if span else None,
                "forward_rows_per_s": self.forward_rows / span if span else None}


def _cpu_seconds() -> tuple[float, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime, usage.ru_stime


@dataclass
class OwnerStats:
    """What the owner did, for the collect's stats.json (``shared_owner``)."""

    workers: int
    coalesce_rows: int
    coalesce_wait_ms: float
    transport: str = "host"
    transport_reason: str | None = None
    batches: int = 0
    requests: int = 0
    rows: int = 0
    live_rows: int = 0
    live_counted: bool = False  # some request carried a live count (the search passes one only for a forward trace)
    forward_rows: int = 0
    chunks: int = 0
    syncs: int = 0
    split_requests: int = 0
    multi_worker_batches: int = 0
    identity_checks: int = 0
    spans: Counter[str] = field(default_factory=Counter)
    batch_rows_hist: Counter[int] = field(default_factory=Counter)
    queue: _Percentiles = field(default_factory=_Percentiles)
    service: _Percentiles = field(default_factory=_Percentiles)
    request_rows: _Percentiles = field(default_factory=_Percentiles)
    phases: dict[str, _Phase] = field(default_factory=lambda: {"steady": _Phase(), "drain": _Phase()})
    started: float = field(default_factory=time.monotonic)
    cpu_start: tuple[float, float] = field(default_factory=_cpu_seconds)

    def record(self, workers: list[_Worker]) -> dict[str, Any]:
        user, system = _cpu_seconds()
        wall = time.monotonic() - self.started
        busy = sum(p.busy_seconds for p in self.phases.values())
        return {
            "workers": self.workers, "transport": self.transport, "transport_reason": self.transport_reason,
            "coalesce_rows": self.coalesce_rows, "coalesce_wait_ms": self.coalesce_wait_ms,
            "batches": self.batches, "requests": self.requests, "rows": self.rows,
            # Null without a count: ``rows`` includes the search's padding, and nothing here could tell it apart.
            "live_rows": self.live_rows if self.live_counted else None,
            "forward_rows": self.forward_rows, "chunks": self.chunks, "gpu_syncs": self.syncs,
            "split_requests": self.split_requests, "multi_worker_batches": self.multi_worker_batches,
            "mean_batch_rows": self.rows / self.batches if self.batches else None,
            "requests_per_batch": self.requests / self.batches if self.batches else None,
            "identity_checks": self.identity_checks,
            "wall_seconds": wall, "busy_seconds": busy, "busy_fraction": busy / wall if wall > 0 else None,
            "cpu_user_seconds": user - self.cpu_start[0], "cpu_system_seconds": system - self.cpu_start[1],
            "span_seconds": dict(sorted(self.spans.items())),
            "queue_seconds": self.queue.summary(), "service_seconds": self.service.summary(),
            "request_rows": self.request_rows.summary(),
            "batch_rows_hist": {str(k): v for k, v in sorted(self.batch_rows_hist.items())},
            "phases": {name: phase.record() for name, phase in self.phases.items()},
            "per_worker": {str(w.proc): {"requests": w.requests, "rows": w.rows,
                                         "max_queue_seconds": w.max_queue_seconds} for w in workers},
        }


def _hist_bucket(rows: int) -> int:
    """A batch's row count rounded up to a power of two (the histogram's bucket)."""
    return 1 << max(0, int(rows) - 1).bit_length()


class _Transport(Protocol):
    """How one batch's rows reach the forward and its outputs reach the slots."""

    name: str

    def serve(self, parts: list[Part], rows: int, forward_rows: int, live: int, timings: dict[str, float], /) -> int:
        """Forward the batch (``forward_rows`` >= ``rows``: zero padding past ``rows``; ``live`` of them real) and
        leave every part's outputs in its slot. Returns the forward chunks it ran."""
        ...

    def close(self) -> None: ...


class _CpuHostTransport:
    """CPU: ``evaluate_encoded`` on the gathered rows (one request alone reads its slot without a copy)."""

    name = "host"

    def __init__(self, evaluator: Any, staging_rows: int, channels: int) -> None:
        self.evaluator = evaluator
        self.staging = np.empty((max(1, staging_rows), channels, 8, 8), dtype=np.float32) if staging_rows else None

    def close(self) -> None:
        return None

    def serve(self, parts: list[Part], rows: int, _forward_rows: int, _live: int, timings: dict[str, float], /) -> int:
        clock = time.perf_counter
        mark = clock()
        if len(parts) == 1:
            request, src, _ = parts[0]
            batch = request.worker.slot.input[src]
        else:
            batch = cast(np.ndarray, self.staging)[:rows]
            for request, src, dst in parts:
                batch[dst] = request.worker.slot.input[src]
        now = clock()
        timings["copy_in"] = now - mark
        pol, wdl = self.evaluator.evaluate_encoded(batch)
        mark, now = now, clock()
        timings["forward"] = now - mark
        for request, src, dst in parts:
            request.worker.slot.policy[src] = pol[dst]
            request.worker.slot.wdl[src] = wdl[dst]
        timings["copy_out"] = clock() - now
        return 1


class _CudaHostTransport:
    """CUDA, ``host``: gather into the evaluator's pinned input, forward, scatter from its pinned output."""

    name = "host"

    def __init__(self, evaluator: Any) -> None:
        self.evaluator = evaluator

    def close(self) -> None:
        return None

    def serve(self, parts: list[Part], rows: int, forward_rows: int, live: int, timings: dict[str, float], /) -> int:
        clock = time.perf_counter
        ev = self.evaluator
        mark = clock()
        batch = ev.get_input_buffer(forward_rows)
        for request, src, dst in parts:
            batch[dst] = request.worker.slot.input[src]
        if forward_rows > rows:
            batch[rows:].fill(0)
        timings["copy_in"] = clock() - mark
        pol, wdl, chunks = ev.evaluate_collect_host(rows, forward_rows, live_rows=live, timings=timings)
        mark = clock()
        for request, src, dst in parts:
            request.worker.slot.policy[src] = pol[dst]
            request.worker.slot.wdl[src] = wdl[dst]
        timings["copy_out"] = clock() - mark
        return chunks


class _CudaDirectTransport:
    """CUDA, ``direct``: DMA from the registered slots into the graph input and from the graph output back."""

    name = "direct"

    def __init__(self, evaluator: Any, registered: Callable[[], None]) -> None:
        self.evaluator = evaluator
        self._unregister = registered

    def serve(self, parts: list[Part], rows: int, forward_rows: int, live: int, timings: dict[str, float], /) -> int:
        pieces = []
        for request, src, dst in parts:
            inp, pol, wdl = cast("tuple[torch.Tensor, torch.Tensor, torch.Tensor]", request.worker.tensors)
            pieces.append((inp[src], pol[src], wdl[src], dst.start, dst.stop))
        return int(self.evaluator.evaluate_collect_parts(pieces, rows, forward_rows, live_rows=live,
                                                         timings=timings))

    def close(self) -> None:
        self._unregister()


def _register_slots(workers: list[_Worker], layout: _SlotLayout) -> tuple[Callable[[], None] | None, str | None]:
    """Page-lock every slot for DMA (``cudaHostRegister``). Returns (unregister, None), or (None, why not)."""
    cudart = cast(Any, torch.cuda.cudart())
    success = cudart.cudaError.success
    done: list[int] = []

    def unregister() -> None:
        for ptr in done:
            cudart.cudaHostUnregister(ptr)
        done.clear()

    for w in workers:
        ptr = int(w.slot.input.__array_interface__["data"][0]) - layout.input_offset
        err = cudart.cudaHostRegister(ptr, layout.total_bytes, 0)
        if err != success:
            unregister()
            return None, f"cudaHostRegister of worker {w.proc}'s slot ({layout.total_bytes:,} bytes) failed: {err!r}"
        done.append(ptr)
    for w in workers:
        w.tensors = (torch.from_numpy(w.slot.input), torch.from_numpy(w.slot.policy), torch.from_numpy(w.slot.wdl))
    if not all(t.is_pinned() for w in workers for t in cast("tuple[torch.Tensor, ...]", w.tensors)):
        for w in workers:
            w.tensors = None
        unregister()
        return None, "registered slot memory does not read as pinned (is_pinned False)"
    return unregister, None


def _choose_transport(evaluator: Any, workers: list[_Worker], layout: _SlotLayout, *, cuda: bool,
                      channels: int, coalesce_rows: int) -> tuple[_Transport, str | None]:
    """The transport to serve with, and why it is not ``direct`` on CUDA (None when it is, and on the CPU). An
    explicit ``direct`` that cannot run raises; ``auto`` falls back to ``host`` and says so."""
    want = owner_transport(cuda=cuda)
    if not cuda:
        return _CpuHostTransport(evaluator, coalesce_rows, channels), None
    if want == "host":
        return _CudaHostTransport(evaluator), f"{TRANSPORT_ENV}=host"
    why = evaluator.collect_direct_refusal()
    if why is None:
        unregister, why = _register_slots(workers, layout)
        if unregister is not None:
            return _CudaDirectTransport(evaluator, unregister), None
    if want == "direct":
        raise RuntimeError(f"{TRANSPORT_ENV}=direct cannot run here: {why}")
    print(f"[simple_rl] WARNING collect evaluator owner: the direct transport cannot run ({why}); serving with the "
          f"slower host transport (set {TRANSPORT_ENV}=direct to refuse instead)", file=sys.stderr, flush=True)
    return _CudaHostTransport(evaluator), why


def serve_requests(layout: _SlotLayout, endpoints: list[tuple[int, str, Connection]],
                   load: Callable[[], tuple[Any, OwnerHello]], *, cuda: bool, chunk: int | None,
                   coalesce_rows: int = 0, coalesce_wait_ms: float = 1.0, trace: Path | None = None,
                   identity: Callable[[], str] | None = None) -> tuple[Any, dict[str, Any]]:
    """Serve every worker until all have disconnected. Returns (the evaluator, the owner record).

    ``load`` builds the evaluator on the first worker's prepare message (the workers' pre-load PAUSE holds the
    model load too). ``identity`` re-reads the served network's identity: the owner checks it every
    ``IDENTITY_CHECK_EVERY`` batches and at the end against ``OwnerHello.network`` and raises on a change."""
    evaluator: Any = None
    hello: OwnerHello | None = None
    transports: list[_Transport] = []  # chosen with the model, on the first prepare message
    pending: deque[_Request] = deque()
    stats = OwnerStats(workers=len(endpoints), coalesce_rows=int(coalesce_rows),
                       coalesce_wait_ms=float(coalesce_wait_ms))
    queued_rows = 0
    batch_id = 0
    clock = time.perf_counter
    with ExitStack() as stack:
        log = stack.enter_context(trace.open("w") if trace is not None else nullcontext())
        by_pipe: dict[Connection, _Worker] = {}
        workers: list[_Worker] = []
        for proc, name, pipe in endpoints:
            stack.enter_context(pipe)
            worker = _Worker(proc, pipe, _InferenceSlot(stack.enter_context(closing(SharedMemory(name))), layout))
            by_pipe[pipe] = worker
            workers.append(worker)
        # Registered memory is unregistered (and the torch views dropped) before the segments close.
        stack.callback(lambda: [t.close() for t in transports])

        def drop(pipe: Connection) -> None:
            pipe.close()
            del by_pipe[pipe]

        def send(pipe: Connection, reply: Any) -> None:
            if pipe in by_pipe:
                try:
                    pipe.send(reply)
                except (BrokenPipeError, ConnectionResetError):
                    # The driver owns failure policy; the other workers still get their answers.
                    drop(pipe)

        def receive(timeout: float | None) -> float:
            nonlocal evaluator, hello, queued_rows
            mark = clock()
            ready = cast("list[Connection]", wait(list(by_pipe), timeout=timeout))
            waited = clock() - mark
            arrived = []
            for pipe in ready:
                try:
                    message = pipe.recv()
                except (EOFError, ConnectionResetError):
                    drop(pipe)
                    continue
                if message is None:
                    if evaluator is None:
                        evaluator, hello = load()
                        transport, stats.transport_reason = _choose_transport(
                            evaluator, workers, layout, cuda=cuda, channels=layout.channels,
                            coalesce_rows=int(coalesce_rows))
                        transports.append(transport)
                        stats.transport = transport.name
                        if log is not None:
                            log.write(json.dumps({"owner_pid": os.getpid(), "transport": transport.name,
                                                  "transport_reason": stats.transport_reason}) + "\n")
                            log.flush()
                    send(pipe, hello)
                    continue
                if evaluator is None:
                    raise RuntimeError("shared collect worker requested evaluation before model load")
                request_id, submitted = message
                item = _Request.read(by_pipe[pipe], int(request_id), float(submitted))
                arrived.append(item)
                queued_rows += item.rows
            # Several readable pipes: serve them in submission order.
            pending.extend(sorted(arrived, key=lambda item: item.submitted))
            return waited

        def check_identity() -> None:
            if identity is None or hello is None:
                return
            stats.identity_checks += 1
            now = identity()
            if now != hello.network:
                raise SharedEvaluatorNetworkChanged(
                    f"the collect owner's network changed while it served ({hello.network} -> {now}): the workers' "
                    "leaf caches answered from the old one")

        idle_wait = 0.0
        while by_pipe or pending:
            if not pending:
                idle_wait += receive(None)
                if not pending:
                    continue
            gather_wait = 0.0
            if coalesce_rows and by_pipe:
                gather_wait += receive(0)
                deadline = pending[0].submitted + coalesce_wait_ms / 1000
                while queued_rows < coalesce_rows and len(pending) < len(by_pipe):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    gather_wait += receive(remaining)
            phase = stats.phases["steady" if len(by_pipe) == stats.workers else "drain"]
            parts = take_batch(pending, coalesce_rows or pending[0].rows)
            rows = parts[-1][2].stop
            forward_rows = coalesced_forward_rows(rows, chunk=chunk if cuda else None, limit=int(coalesce_rows))
            live = sum(request.live_in(src) for request, src, _ in parts)
            counted = any(request.live is not None for request, _, _ in parts)
            started = time.monotonic()
            timings: dict[str, float] = {}
            chunks = transports[0].serve(parts, rows, forward_rows, live, timings)
            queued_rows -= rows
            mark = clock()
            replies = 0
            for request, src, _ in parts:
                if request.started is None:
                    request.started = started
                    stats.queue.add(started - request.submitted)
                    request.worker.max_queue_seconds = max(request.worker.max_queue_seconds,
                                                           started - request.submitted)
                if src.stop == request.rows:
                    request.worker.slot.state = _STATE_RESPONSE
                    send(request.worker.pipe, request.request_id)
                    replies += 1
                    request.worker.requests += 1
                    request.worker.rows += request.rows
                    stats.service.add(time.monotonic() - request.submitted)
                    stats.request_rows.add(request.rows)
                    stats.split_requests += int(src.start > 0)  # its earlier rows went in an earlier batch
            finished = time.monotonic()
            timings["notify"] = clock() - mark
            stats.spans.update({"wait_for_request": idle_wait, "gather_wait": gather_wait, **timings})
            stats.batches += 1
            stats.requests += replies
            stats.rows += rows
            stats.live_rows += live
            stats.live_counted |= counted
            stats.forward_rows += forward_rows
            stats.chunks += chunks
            stats.syncs += int(cuda)
            stats.multi_worker_batches += int(len({id(r.worker) for r, _, _ in parts}) > 1)
            stats.batch_rows_hist[_hist_bucket(rows)] += 1
            phase.add(started, finished, rows, forward_rows, replies)
            if log is not None:
                log.write(json.dumps({
                    "batch": batch_id, "started": started, "finished": finished, "rows": rows,
                    "forward_rows": forward_rows, "live_rows": live if counted else None, "chunks": chunks,
                    "parts": [[r.worker.proc, r.request_id, src.start, src.stop, r.rows] for r, src, _ in parts],
                    "submitted": [r.submitted for r, _, _ in parts],
                    "wait_for_request_seconds": idle_wait, "gather_wait_seconds": gather_wait,
                    **{f"{k}_seconds": v for k, v in timings.items()}}) + "\n")
            idle_wait = 0.0
            batch_id += 1
            if batch_id % IDENTITY_CHECK_EVERY == 0:
                check_identity()
        check_identity()
        record = stats.record(workers)
    return evaluator, record


def owner_network_identity(evaluator: Any, checkpoint_sha256: str) -> Callable[[], str]:
    """``() -> str``: the served network's identity as the leaf cache reads it (``network_identity``; weights
    version counters, storage, a content sample, the evaluator's settings), digested, with the checkpoint's sha256."""
    import hashlib

    from chess_anti_engine.mcts.leaf_cache import network_identity

    def read() -> str:
        _, ident = network_identity(evaluator)
        digest = hashlib.blake2b(repr(ident).encode(), digest_size=12).hexdigest()
        return f"{checkpoint_sha256}:{digest}"

    return read
