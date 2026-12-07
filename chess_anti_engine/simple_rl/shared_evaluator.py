"""One dense evaluator for a collect attempt, with one private slot per worker."""
from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack, closing, nullcontext
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from chess_anti_engine.inference import (
    _MODE_DENSE_F32,
    _REQUEST_ID_MASK,
    _STATE_IDLE,
    _STATE_REQUEST,
    _STATE_RESPONSE,
    _flush_batch_trace_atexit,
    _InferenceSlot,
    _SlotLayout,
    _trace_chunks,
    compiled_forward_rows,
)


class SharedEvaluatorOwnerDied(RuntimeError):
    """The collect owner closed its connection before the worker was done."""


class SharedEvaluatorClient:
    """Expose the local evaluator's dense CPU API, with blocking completion."""

    def __init__(self, slot: _InferenceSlot, pipe: Connection, capacity: int) -> None:
        self.slot = slot
        self.pipe = pipe
        self.capacity = capacity
        self.request_id = 0
        self.model_device: str | None = None
        self.cuda_graphs = False

    def _exchange(self, message: Any) -> Any:
        try:
            self.pipe.send(message)
            return self.pipe.recv()
        except (EOFError, OSError) as exc:
            raise SharedEvaluatorOwnerDied("collect evaluator owner disconnected") from exc

    def prepare(self) -> None:
        self.model_device, self.cuda_graphs = self._exchange(None)

    def check_owner(self) -> None:
        # A live owner only writes in response to a request. Here no request
        # is outstanding, so readability signals a closed connection.
        if self.pipe.poll():
            raise SharedEvaluatorOwnerDied("collect evaluator owner disconnected between requests")

    @property
    def accepts_live_rows(self) -> bool:
        return True

    def _submit(self, rows: int, live_rows: int | None, *,
                copy_out: bool = True) -> tuple[np.ndarray, np.ndarray]:
        slot = self.slot
        if slot.state != _STATE_IDLE or not 0 < rows <= self.capacity:
            raise RuntimeError(f"invalid shared collect request for {rows} rows (capacity {self.capacity})")
        self.request_id = (self.request_id % _REQUEST_ID_MASK) + 1
        slot.request_mode = _MODE_DENSE_F32
        slot.batch_size = rows
        slot.live_rows = rows if live_rows is None else live_rows
        slot.request_id = self.request_id
        slot.state = _STATE_REQUEST
        reply = self._exchange((self.request_id, time.monotonic()))
        if reply != self.request_id or slot.request_id != self.request_id or int(slot.state) != _STATE_RESPONSE:
            raise RuntimeError(f"shared collect response does not match request {self.request_id}")
        # Search can hold two receipts in its two-group pipeline, even though
        # transport completes each request before accepting the next one.
        pol, wdl = slot.policy[:rows], slot.wdl[:rows]
        if copy_out:
            pol, wdl = pol.copy(), wdl.copy()
        slot.state = _STATE_IDLE
        return pol, wdl

    def _copy_input(self, x: np.ndarray, relations: np.ndarray | None) -> None:
        if relations is not None:
            raise ValueError("shared collect expects dense encodes without relation tensors")
        self.slot.input[:len(x)] = x

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None, *,
                         live_rows: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        self._copy_input(x, relations)
        return self._submit(len(x), live_rows)

    def evaluate_encoded_async(self, x: np.ndarray, relations: np.ndarray | None = None, *,
                               live_rows: int | None = None) -> tuple[torch.Tensor, torch.Tensor, None]:
        self._copy_input(x, relations)
        pol, wdl = self._submit(len(x), live_rows)
        return torch.from_numpy(pol), torch.from_numpy(wdl), None


class SharedCudaEvaluatorClient(SharedEvaluatorClient):
    """Match the direct evaluator's one-slot API so search keeps its batch shapes."""

    supports_inplace_api = True
    n_slots = 1

    def __init__(self, slot: _InferenceSlot, pipe: Connection, capacity: int, chunk_rows: int) -> None:
        super().__init__(slot, pipe, capacity)
        self._max_batch = capacity
        self.forward_chunk_rows = chunk_rows

    def get_input_buffer(self, bsz: int, slot: int = 0) -> np.ndarray:
        if slot != 0 or not 0 <= bsz <= self.capacity:
            raise ValueError(f"invalid shared collect buffer: slot {slot}, {bsz} rows")
        return self.slot.input[:bsz]

    def _submit_inplace(self, bsz: int, slot: int, relations: np.ndarray | None,
                        live_rows: int | None, *, copy_out: bool = True) -> tuple[np.ndarray, np.ndarray]:
        if slot != 0 or relations is not None:
            raise ValueError("shared collect expects one dense input slot without relation tensors")
        return self._submit(bsz, live_rows, copy_out=copy_out)

    def evaluate_inplace(self, bsz: int, *, slot: int = 0, relations: np.ndarray | None = None,
                         live_rows: int | None = None, copy_out: bool = True) -> tuple[np.ndarray, np.ndarray]:
        return self._submit_inplace(bsz, slot, relations, live_rows, copy_out=copy_out)

    def evaluate_inplace_async(self, bsz: int, *, slot: int = 0, relations: np.ndarray | None = None,
                               live_rows: int | None = None) -> tuple[torch.Tensor, torch.Tensor, None]:
        pol, wdl = self._submit_inplace(bsz, slot, relations, live_rows)
        return torch.from_numpy(pol), torch.from_numpy(wdl), None


@dataclass
class _Request:
    proc: int
    pipe: Connection
    slot: _InferenceSlot
    request_id: int
    submitted: float
    rows: int
    live: int
    offset: int = 0
    started: float | None = None

    @classmethod
    def read(cls, proc: int, pipe: Connection, slot: _InferenceSlot,
             request_id: int, submitted: float) -> _Request:
        rows, live = slot.batch_size, slot.live_rows
        if (slot.request_id != request_id or slot.state != _STATE_REQUEST or slot.request_mode != _MODE_DENSE_F32
                or not 0 < live <= rows <= len(slot.input)):
            raise RuntimeError(f"invalid dense request {request_id} for {rows} shared collect rows ({live} live)")
        return cls(proc, pipe, slot, request_id, submitted, rows, live)


def _take_batch(pending: deque[_Request], limit: int) -> list[tuple[_Request, slice, slice]]:
    """Map a FIFO prefix of slot rows into one contiguous batch."""
    parts = []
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


def _serve_batch(evaluator: Any, parts: list[tuple[_Request, slice, slice]], *, cuda: bool,
                 chunk: int | None, limit: int, staging: np.ndarray | None,
                 timings: dict[str, float] | None) -> tuple[int, int]:
    rows = parts[-1][2].stop
    forward_rows = rows
    if cuda and limit and chunk is not None:
        full = (rows - 1) // chunk * chunk
        forward_rows = full + compiled_forward_rows(rows - full, min(chunk, limit - full))
    clock = time.perf_counter
    mark = clock() if timings is not None else 0.0
    if not cuda and len(parts) == 1:
        request, src, _ = parts[0]
        batch = request.slot.input[src]
    else:
        batch = evaluator.get_input_buffer(forward_rows) if cuda else cast(np.ndarray, staging)[:rows]
        for request, src, dst in parts:
            batch[dst] = request.slot.input[src]
        if forward_rows > rows:
            batch[rows:].fill(0)
    if timings is not None:
        now = clock()
        timings["copy_in_seconds"] = now - mark
        mark = now

    if cuda:
        live = sum(max(0, min(src.stop, request.live) - src.start) for request, src, _ in parts)
        pol, wdl = evaluator.evaluate_collect_inplace(forward_rows, live_rows=live, timings=timings)
    else:
        pol, wdl = evaluator.evaluate_encoded(batch)
    if timings is not None:
        now = clock()
        if not cuda:
            timings.update(forward_seconds=now - mark, readback_enqueue_seconds=0.0, sync_seconds=0.0)
        mark = now

    for request, src, dst in parts:
        request.slot.policy[src] = pol[dst]
        request.slot.wdl[src] = wdl[dst]
    if timings is not None:
        timings["copy_out_seconds"] = clock() - mark
    return rows, forward_rows


def serve_requests(layout: _SlotLayout, endpoints: list[tuple[int, str, Connection]],
                   load: Callable[[], tuple[Any, str]], *, cuda: bool, chunk: int | None,
                   trace: Path | None, coalesce_rows: int = 0, coalesce_wait_ms: float = 0) -> Any:
    evaluator = None
    model_device = None
    pending: deque[_Request] = deque()
    staging = (np.empty((coalesce_rows, layout.channels, 8, 8), dtype=np.float32)
               if coalesce_rows and not cuda else None)
    queued_rows = 0
    batch_id = 0
    clock = time.perf_counter
    with ExitStack() as stack:
        log = stack.enter_context(trace.open("w") if trace is not None else nullcontext())
        slots: dict[Connection, tuple[int, _InferenceSlot]] = {}
        for proc, name, pipe in endpoints:
            stack.enter_context(pipe)
            slots[pipe] = proc, _InferenceSlot(stack.enter_context(closing(SharedMemory(name))), layout)

        def drop(pipe: Connection) -> None:
            pipe.close()
            del slots[pipe]

        def send(pipe: Connection, reply: Any) -> None:
            if pipe in slots:
                try:
                    pipe.send(reply)
                except (BrokenPipeError, ConnectionResetError):
                    # The driver owns failure policy. Other responses still go to their own workers.
                    drop(pipe)

        def receive(timeout: float | None) -> float:
            nonlocal evaluator, model_device, queued_rows
            mark = clock() if log is not None else 0.0
            ready = cast("list[Connection]", wait(list(slots), timeout=timeout))
            waited = clock() - mark if log is not None else 0.0
            arrived = []
            for pipe in ready:
                try:
                    request = pipe.recv()
                except (EOFError, ConnectionResetError):
                    drop(pipe)
                    continue
                if request is None:
                    if evaluator is None:
                        evaluator, model_device = load()
                    send(pipe, (model_device, bool(getattr(evaluator, "cuda_graphs", False))))
                else:
                    if evaluator is None:
                        raise RuntimeError("shared collect worker requested evaluation before model load")
                    proc, slot = slots[pipe]
                    request_id, submitted = request
                    item = _Request.read(proc, pipe, slot, request_id, submitted)
                    arrived.append(item)
                    queued_rows += item.rows
            pending.extend(sorted(arrived, key=lambda item: item.submitted))
            return waited

        idle_wait = 0.0
        while slots or pending:
            if not pending:
                idle_wait += receive(None)
                if not pending:
                    continue
            gather_wait = 0.0
            if coalesce_rows and slots:
                gather_wait += receive(0)
                deadline = pending[0].submitted + coalesce_wait_ms / 1000
                while queued_rows < coalesce_rows and len(pending) < len(slots):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    gather_wait += receive(remaining)

            parts = _take_batch(pending, coalesce_rows or pending[0].rows)
            started = time.monotonic() if log is not None else 0.0
            timings: dict[str, float] | None = {} if log is not None else None
            rows, forwarded = _serve_batch(evaluator, parts, cuda=cuda, chunk=chunk, limit=coalesce_rows,
                                           staging=staging, timings=timings)
            queued_rows -= rows
            replies = []
            mark = clock() if log is not None else 0.0
            for item, src, _ in parts:
                if log is not None and item.started is None:
                    item.started = started
                if src.stop == item.rows:
                    item.slot.state = _STATE_RESPONSE
                    if log is not None:
                        # A worker can finish its search step before the next pipe is notified.
                        replies.append((item, time.monotonic()))
                    send(item.pipe, item.request_id)
            if log is not None:
                finished = time.monotonic()
                log.write(json.dumps({"kind": "batch", "batch": batch_id, "started": started, "finished": finished,
                                      "call_rows": rows, "forward_rows": forwarded, "chunks": _trace_chunks(rows, chunk),
                                      "wait_for_request_seconds": idle_wait, "gather_wait_seconds": gather_wait,
                                      "notify_seconds": clock() - mark, **cast(dict[str, float], timings)}) + "\n")
                for item, ready in replies:
                    log.write(json.dumps({"kind": "request", "batch": batch_id, "proc": item.proc,
                                          "request_id": item.request_id, "submitted": item.submitted,
                                          "started": item.started, "finished": ready,
                                          "call_rows": item.rows, "live_rows": item.live}) + "\n")
            idle_wait = 0.0
            batch_id += 1
    _flush_batch_trace_atexit()
    return evaluator
