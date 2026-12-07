"""One dense evaluator for a collect attempt, with one private slot per worker."""
from __future__ import annotations

import json
import time
from contextlib import ExitStack, closing, nullcontext
from multiprocessing.connection import Connection, wait
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from collections.abc import Callable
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

    def _submit(self, rows: int, asynchronous: bool, live_rows: int | None, *,
                inplace: bool = False, copy_out: bool = True) -> tuple[np.ndarray, np.ndarray]:
        slot = self.slot
        if slot.state != _STATE_IDLE or not 0 < rows <= self.capacity:
            raise RuntimeError(f"invalid shared collect request for {rows} rows (capacity {self.capacity})")
        self.request_id = (self.request_id % _REQUEST_ID_MASK) + 1
        slot.request_mode = _MODE_DENSE_F32
        slot.batch_size = rows
        slot.live_rows = rows if live_rows is None else live_rows
        slot.request_id = self.request_id
        slot.state = _STATE_REQUEST
        reply = self._exchange((self.request_id, asynchronous, inplace, time.monotonic()))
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
        return self._submit(len(x), False, live_rows)

    def evaluate_encoded_async(self, x: np.ndarray, relations: np.ndarray | None = None, *,
                               live_rows: int | None = None) -> tuple[torch.Tensor, torch.Tensor, None]:
        self._copy_input(x, relations)
        pol, wdl = self._submit(len(x), True, live_rows)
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

    def _submit_inplace(self, bsz: int, asynchronous: bool, slot: int, relations: np.ndarray | None,
                        live_rows: int | None, *, copy_out: bool = True) -> tuple[np.ndarray, np.ndarray]:
        if slot != 0 or relations is not None:
            raise ValueError("shared collect expects one dense input slot without relation tensors")
        return self._submit(bsz, asynchronous, live_rows, inplace=True, copy_out=copy_out)

    def evaluate_inplace(self, bsz: int, *, slot: int = 0, relations: np.ndarray | None = None,
                         live_rows: int | None = None, copy_out: bool = True) -> tuple[np.ndarray, np.ndarray]:
        return self._submit_inplace(bsz, False, slot, relations, live_rows, copy_out=copy_out)

    def evaluate_inplace_async(self, bsz: int, *, slot: int = 0, relations: np.ndarray | None = None,
                               live_rows: int | None = None) -> tuple[torch.Tensor, torch.Tensor, None]:
        pol, wdl = self._submit_inplace(bsz, True, slot, relations, live_rows)
        return torch.from_numpy(pol), torch.from_numpy(wdl), None


def _serve_request(evaluator: Any, slot: _InferenceSlot, request_id: int, asynchronous: bool, inplace: bool,
                   *, cuda: bool) -> tuple[int, int]:
    rows, live = slot.batch_size, slot.live_rows
    if (slot.request_id != request_id or slot.state != _STATE_REQUEST or slot.request_mode != _MODE_DENSE_F32
            or not 0 < live <= rows <= len(slot.input)):
        raise RuntimeError(f"invalid dense request {request_id} for {rows} shared collect rows ({live} live)")
    batch: int | np.ndarray = slot.input[:rows]
    if inplace:
        if not cuda:
            raise RuntimeError("shared CPU evaluator has no in-place input slot")
        evaluator.get_input_buffer(rows)[:] = batch
        batch = rows
    kwargs: dict[str, Any] = {"live_rows": live} if cuda else {}
    if asynchronous:
        evaluate = evaluator.evaluate_inplace_async if inplace else evaluator.evaluate_encoded_async
        pol_t, wdl_t, event = evaluate(batch, **kwargs)
        if event is not None:
            event.synchronize()
        pol, wdl = pol_t.numpy(), wdl_t.numpy()
    else:
        evaluate = evaluator.evaluate_inplace if inplace else evaluator.evaluate_encoded
        if cuda:
            kwargs["copy_out"] = False
        pol, wdl = evaluate(batch, **kwargs)
    slot.policy[:rows] = pol
    slot.wdl[:rows] = wdl
    slot.request_id = request_id
    slot.state = _STATE_RESPONSE
    return rows, live


def serve_requests(layout: _SlotLayout, endpoints: list[tuple[int, str, Connection]],
                   load: Callable[[], tuple[Any, str]], *, cuda: bool, chunk: int | None,
                   trace: Path | None) -> Any:
    evaluator = None
    model_device = None
    with ExitStack() as stack:
        log = stack.enter_context(trace.open("w") if trace is not None else nullcontext())
        slots: dict[Connection, tuple[int, _InferenceSlot]] = {}
        for proc, name, pipe in endpoints:
            stack.enter_context(pipe)
            slots[pipe] = proc, _InferenceSlot(stack.enter_context(closing(SharedMemory(name))), layout)
        while slots:
            for pipe in cast("list[Connection]", wait(list(slots))):
                try:
                    request = pipe.recv()
                except (EOFError, ConnectionResetError):
                    pipe.close()
                    del slots[pipe]
                    continue
                if request is None:
                    if evaluator is None:
                        evaluator, model_device = load()
                    reply = (model_device, bool(getattr(evaluator, "cuda_graphs", False)))
                else:
                    if evaluator is None:
                        raise RuntimeError("shared collect worker requested evaluation before model load")
                    request_id, asynchronous, inplace, submitted = request
                    proc, slot = slots[pipe]
                    started = time.monotonic()
                    rows, live = _serve_request(evaluator, slot, request_id, asynchronous, inplace, cuda=cuda)
                    finished = time.monotonic()
                    if log is not None:
                        log.write(json.dumps({"proc": proc, "submitted": submitted, "started": started,
                                              "finished": finished, "call_rows": rows, "live_rows": live,
                                              "chunks": _trace_chunks(rows, chunk)}) + "\n")
                    reply = request_id
                try:
                    pipe.send(reply)
                except (BrokenPipeError, ConnectionResetError):
                    # A dead worker has no reader. The driver owns failure policy.
                    pipe.close()
                    del slots[pipe]
    _flush_batch_trace_atexit()
    return evaluator
