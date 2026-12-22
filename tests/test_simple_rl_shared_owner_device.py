"""The shared collect owner's CUDA paths: the real owner loop, both transports, the real CUDA client.

On the CPU a stub device stands in for CUDA: the evaluator is a real ``DirectGPUEvaluator`` (its chunking and its two
collect entry points), whose captured graphs are replaced by a row-wise function with the graphs' buffer rules (one
static input, one static output that the next replay overwrites) and whose ``cudaHostRegister`` is a recorder. Every
reply is checked against the rows its worker sent. The last test runs the same loop on a real device, over really
registered segments, against ``evaluate_inplace``.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, Pipe
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from chess_anti_engine.inference import DirectGPUEvaluator, _InferenceSlot, _SlotLayout, forward_chunk_spans
from chess_anti_engine.moves import POLICY_SIZE
from chess_anti_engine.simple_rl import shared_evaluator as owner_mod
from tests.test_forward_chunking import _assert_policy_within_bf16, _bf16_ulp, _model, _rows, needs_cuda

CAPACITY, WORKERS, REQUESTS = 32, 3, 24


def _outputs(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the stub network answers: the policy from a row's first input value, the WDL from its last."""
    return (x[:, 0, 0, 0, None] + np.arange(POLICY_SIZE, dtype=np.float32),
            x[:, -1, -1, -1, None] - np.arange(3, dtype=np.float32))


# ---------------------------------------------------------------------------------------------------------------
# The stub device
# ---------------------------------------------------------------------------------------------------------------


class _StubGraphs:
    """``_EagerForwardGraphs`` without a device: the same static buffers, a row-wise network."""

    def __init__(self, evaluator: DirectGPUEvaluator, max_rows: int) -> None:
        self.max_rows = max_rows
        self.sizes: list[int] = []
        shape = tuple(evaluator._pinned_inputs[0].shape[1:])
        self._in = torch.full((max_rows, *shape), float("nan"))
        self._pol, self._wdl = torch.zeros((max_rows, POLICY_SIZE)), torch.zeros((max_rows, 3))

    def _replay(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        self.sizes.append(n)
        pol, wdl = _outputs(self._in[:n].numpy())
        self._pol[:n] = torch.from_numpy(pol)
        self._wdl[:n] = torch.from_numpy(wdl)
        return self._pol[:n], self._wdl[:n]

    def run(self, host: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._in[:len(host)].copy_(host)
        return self._replay(len(host))

    def run_filled(self, n: int, _dtype: torch.dtype, row_shape: tuple[int, ...],
                   fill: Callable[[torch.Tensor], None]) -> tuple[torch.Tensor, torch.Tensor]:
        assert 0 < n <= self.max_rows
        assert row_shape == tuple(self._in.shape[1:])
        fill(self._in[:n])
        assert torch.isfinite(self._in[:n]).all(), "a forward row was never written"
        return self._replay(n)


def _mapped(ptr: int) -> bool:
    for line in Path("/proc/self/maps").read_text().splitlines():
        lo, hi = (int(v, 16) for v in line.split(maxsplit=1)[0].split("-"))
        if lo <= ptr < hi:
            return True
    return False


class _StubEvent:
    """A completion event: the copies recorded on it are in host memory only once it was synchronized."""

    def __init__(self) -> None:
        self.recorded = self.synchronized = 0

    def record(self, _stream: Any) -> None:
        self.recorded += 1

    def synchronize(self) -> None:
        self.synchronized += 1


@dataclass
class _StubCudart:
    """``torch.cuda.cudart()``: records what is page-locked. ``refuse_after``: the call that fails, if any."""

    refuse_after: int | None = None
    live: dict[int, int] = field(default_factory=dict)
    registered: int = 0
    event: _StubEvent = field(default_factory=_StubEvent)
    cudaError: Any = field(default_factory=lambda: SimpleNamespace(success=0))

    def cudaHostRegister(self, ptr: int, size: int, flags: int) -> int:
        assert flags == 0
        if self.registered == self.refuse_after:
            return 1
        self.registered += 1
        self.live[ptr] = size
        return 0

    def cudaHostUnregister(self, ptr: int) -> int:
        assert _mapped(ptr), "the segment was closed before its memory was unregistered"
        del self.live[ptr]
        return 0

    def pins(self, t: torch.Tensor) -> bool:
        lo = t.data_ptr()
        return any(p <= lo and lo + t.numel() * t.element_size() <= p + size for p, size in self.live.items())


@pytest.fixture
def cudart(monkeypatch: pytest.MonkeyPatch) -> _StubCudart:
    stub = _StubCudart()
    quiet = SimpleNamespace(wait_stream=lambda _s: None)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: stub)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: quiet)
    monkeypatch.setattr(torch.cuda, "Event", lambda *_a, **_k: stub.event)

    def is_pinned(t: torch.Tensor) -> bool:  # a function, so that it binds the tensor
        return stub.pins(t)

    monkeypatch.setattr(torch.Tensor, "is_pinned", is_pinned)
    return stub


def _stub_evaluator(chunk: int) -> DirectGPUEvaluator:
    ev = DirectGPUEvaluator(torch.nn.Identity(), device="cpu", max_batch=CAPACITY, legal_bf16=False, use_amp=False,
                            forward_chunk_rows=chunk)
    ev._use_cuda = True
    graphs: Any = _StubGraphs(ev, chunk)
    ev._eager_graphs = graphs
    return ev


# ---------------------------------------------------------------------------------------------------------------
# K workers, each a real SharedCudaEvaluatorClient, against the real owner loop
# ---------------------------------------------------------------------------------------------------------------


def _ask(client: owner_mod.SharedCudaEvaluatorClient, x: np.ndarray, how: int,
         live: int | None) -> tuple[np.ndarray, np.ndarray]:
    """One request through one of the client's entry points, as the search calls them."""
    n = len(x)
    kw: dict[str, Any] = {} if live is None else {"live_rows": live}
    if how % 4 == 0:
        client.get_input_buffer(n)[:] = x
        pol, wdl = client.evaluate_inplace(n, copy_out=False, **kw)
        return pol.copy(), wdl.copy()
    if how % 4 == 1:
        return client.evaluate_encoded(x, **kw)
    if how % 4 == 2:
        client.get_input_buffer(n)[:] = x
        pol_t, wdl_t, event = client.evaluate_inplace_async(n, **kw)
    else:
        pol_t, wdl_t, event = client.evaluate_encoded_async(x, **kw)
    assert event is None
    return pol_t.numpy(), wdl_t.numpy()


Reply = tuple[np.ndarray, np.ndarray, np.ndarray]


def _serve(layout: _SlotLayout, evaluator: Any, *, chunk: int, limit: int, trace: Path | None = None,
           make_rows: Callable[[int, int, int], np.ndarray], sizes: Callable[[int], Iterator[int]],
           live_counts: bool = False, **owner: Any) -> tuple[list[Reply], dict[str, Any]]:
    """Run the owner loop here (as the owner process does) with one thread per worker; every reply it gave."""
    hello = owner_mod.OwnerHello(model_device="stub", cuda_graphs=True, heads_only=False, network="test:net")

    def work(proc: int, shm: SharedMemory, pipe: Connection) -> list[Reply]:
        with closing(pipe):  # whatever happens here, the owner sees this worker leave
            client = owner_mod.SharedCudaEvaluatorClient(_InferenceSlot(shm, layout), pipe, layout.max_batch, chunk,
                                                         timeout_s=60.0)
            assert client.prepare() == hello
            replies = []
            for i, n in enumerate(sizes(proc)):
                x = make_rows(proc, i, n)
                pol, wdl = _ask(client, x, proc + i, max(1, n - 1) if live_counts else None)
                assert len(pol) == len(wdl) == n
                replies.append((x, pol, wdl))
            return replies

    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=WORKERS))
        endpoints, peers = [], []
        for proc in range(WORKERS):
            shm = stack.enter_context(closing(SharedMemory(create=True, size=layout.total_bytes)))
            stack.callback(shm.unlink)
            _InferenceSlot(shm, layout).write_protocol_header()
            server, peer = Pipe()
            endpoints.append((proc, shm.name, server))
            peers.append((proc, shm, peer))
        workers = [pool.submit(work, *p) for p in peers]
        try:
            _, record = owner_mod.serve_requests(layout, endpoints, lambda: (evaluator, hello), cuda=True, chunk=chunk,
                                                 coalesce_rows=limit, coalesce_wait_ms=50.0, trace=trace, **owner)
        finally:
            for _, _, server in endpoints:
                server.close()  # an owner that failed: its workers read EOF instead of waiting out their timeout
        return [reply for w in workers for reply in w.result(timeout=60)], record


def _stub_loop(evaluator: DirectGPUEvaluator, *, chunk: int, limit: int, **kw: Any) -> tuple[list[Reply], dict[str, Any]]:
    channels = evaluator.get_input_buffer(1).shape[1]

    def make_rows(proc: int, i: int, n: int) -> np.ndarray:
        ids = (proc * 100_000 + i * 100 + np.arange(n)).astype(np.float32)
        return np.broadcast_to(ids[:, None, None, None], (n, channels, 8, 8)).copy()

    def sizes(proc: int) -> Iterator[int]:
        rng = np.random.default_rng(proc)
        return iter(rng.integers(1, CAPACITY + 1, size=REQUESTS).tolist())

    return _serve(_SlotLayout.compute(CAPACITY, channels), evaluator, chunk=chunk, limit=limit, make_rows=make_rows,
                  sizes=sizes, **kw)


@pytest.mark.parametrize("transport", ["direct", "host"])
@pytest.mark.parametrize(("limit", "chunk"), [(0, 7), (0, 16), (5, 16), (16, 7), (16, 16), (32, 7), (32, 16)])
def test_every_worker_gets_its_own_rows_through_either_transport(
    cudart: _StubCudart, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, transport: str, limit: int, chunk: int,
) -> None:
    monkeypatch.setenv(owner_mod.TRANSPORT_ENV, transport)
    evaluator = _stub_evaluator(chunk)
    trace = tmp_path / "owner.jsonl"
    replies, record = _stub_loop(evaluator, chunk=chunk, limit=limit, trace=trace)
    assert len(replies) == WORKERS * REQUESTS
    for x, pol, wdl in replies:
        want_pol, want_wdl = _outputs(x)
        np.testing.assert_array_equal(pol, want_pol)
        np.testing.assert_array_equal(wdl, want_wdl)
    rows = sum(len(x) for x, _, _ in replies)
    assert (record["transport"], record["requests"], record["rows"]) == (transport, len(replies), rows)
    # Every way a batch can be cut up happened: several workers in one, a request over two, chunks, padding.
    graphs: Any = evaluator._eager_graphs
    assert max(graphs.sizes) <= chunk
    assert sum(graphs.sizes) == record["forward_rows"]
    assert len(graphs.sizes) == record["chunks"]
    if limit > chunk or not limit:
        assert record["chunks"] > record["batches"]
    if limit:
        assert record["multi_worker_batches"] > 0
        assert record["split_requests"] > 0
        assert record["forward_rows"] >= rows
    else:
        assert (record["multi_worker_batches"], record["split_requests"], record["forward_rows"]) == (0, 0, rows)
    # On a device the outputs' copies are only queued: every batch waited for its own before it was answered.
    assert (cudart.event.recorded, cudart.event.synchronized) == (record["batches"], record["batches"])
    # Page-locked once per slot for ``direct``, never for ``host``, and nothing is left registered.
    assert cudart.registered == (WORKERS if transport == "direct" else 0)
    assert cudart.live == {}
    header, *batches = [json.loads(line) for line in trace.read_text().splitlines()]
    assert header["transport"] == transport
    assert len(batches) == record["batches"]


def test_live_rows_are_recorded_only_when_the_search_counted_them(cudart: _StubCudart) -> None:
    """The search hands over a live count only for a forward-size trace. Without one ``rows`` includes its padding and
    nothing here can tell, so the record says null, never ``rows`` again under another name."""
    assert not cudart.live
    _, record = _stub_loop(_stub_evaluator(16), chunk=16, limit=16)
    assert record["live_rows"] is None
    replies, record = _stub_loop(_stub_evaluator(16), chunk=16, limit=16, live_counts=True)
    assert record["live_rows"] == sum(max(1, len(x) - 1) for x, _, _ in replies) < record["rows"]


# ---------------------------------------------------------------------------------------------------------------
# Which transport runs
# ---------------------------------------------------------------------------------------------------------------


def _refuses_direct(kind: str, cudart: _StubCudart) -> DirectGPUEvaluator:
    evaluator = _stub_evaluator(16)
    if kind == "registration":
        cudart.refuse_after = 1  # the second slot
    else:
        evaluator._eager_graphs = None
    return evaluator


@pytest.mark.parametrize(("kind", "why"), [("registration", "cudaHostRegister of worker 1"), ("graphs", "CUDA graphs are off")])
def test_an_explicit_direct_that_cannot_run_is_an_error(
    cudart: _StubCudart, monkeypatch: pytest.MonkeyPatch, kind: str, why: str,
) -> None:
    monkeypatch.setenv(owner_mod.TRANSPORT_ENV, "direct")
    with pytest.raises(RuntimeError, match=f"{owner_mod.TRANSPORT_ENV}=direct cannot run here: {why}"):
        _stub_loop(_refuses_direct(kind, cudart), chunk=16, limit=0)
    assert cudart.live == {}  # the slot that did register is not left locked


@pytest.mark.parametrize("asked", [None, "auto"])
def test_auto_falls_back_to_host_and_says_so(
    cudart: _StubCudart, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], asked: str | None,
) -> None:
    if asked is None:
        monkeypatch.delenv(owner_mod.TRANSPORT_ENV, raising=False)
    else:
        monkeypatch.setenv(owner_mod.TRANSPORT_ENV, asked)
    replies, record = _stub_loop(_refuses_direct("registration", cudart), chunk=16, limit=0)
    assert record["transport"] == "host"
    assert "cudaHostRegister of worker 1" in record["transport_reason"]
    warning = capsys.readouterr().err
    assert "WARNING collect evaluator owner: the direct transport cannot run" in warning
    assert "cudaHostRegister of worker 1" in warning
    assert cudart.live == {}
    for x, pol, _ in replies:
        np.testing.assert_array_equal(pol, _outputs(x)[0])


def test_the_transport_knob_refuses_what_it_cannot_do(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(owner_mod.TRANSPORT_ENV, raising=False)
    assert owner_mod.owner_transport(cuda=False) == owner_mod.owner_transport(cuda=True) == "auto"
    for cuda in (False, True):
        monkeypatch.setenv(owner_mod.TRANSPORT_ENV, "dirct")
        with pytest.raises(ValueError, match="must be one of auto, direct, host, got 'dirct'"):
            owner_mod.owner_transport(cuda=cuda)
    monkeypatch.setenv(owner_mod.TRANSPORT_ENV, "direct")
    assert owner_mod.owner_transport(cuda=True) == "direct"
    with pytest.raises(ValueError, match="needs a CUDA collect"):
        owner_mod.owner_transport(cuda=False)


# ---------------------------------------------------------------------------------------------------------------
# A real device
# ---------------------------------------------------------------------------------------------------------------


@needs_cuda
@pytest.mark.parametrize("transport", ["direct", "host"])
@pytest.mark.parametrize("limit", [0, 600])
def test_cuda_owner_loop_equals_evaluate_inplace(monkeypatch: pytest.MonkeyPatch, transport: str, limit: int) -> None:
    """The owner loop on the device, ``direct`` over segments it page-locked itself: each reply against
    ``evaluate_inplace`` of the same rows on a separate evaluator. Uncoalesced it is the same bits (the same chunks
    and graphs). Coalesced, a row shares its forward with others and the forward has another size, so under bf16 it
    may move: at most two bf16 steps at the output's largest magnitude, the tolerance of the chunked forwards' own
    test."""
    chunk, capacity = 256, 600
    monkeypatch.setenv(owner_mod.TRANSPORT_ENV, transport)
    model = _model("cuda")
    kw: dict[str, Any] = {"device": "cuda", "max_batch": capacity, "legal_bf16": False, "input_bf16": False,
                          "n_slots": 1, "pad_to_compiled_buckets": False, "cuda_graphs": True,
                          "cuda_graph_max_rows": chunk, "forward_chunk_rows": chunk}
    evaluator = DirectGPUEvaluator(model, **kw)
    planes = evaluator.get_input_buffer(1).shape[1]

    def make_rows(proc: int, i: int, n: int) -> np.ndarray:
        return _rows(np.random.default_rng([proc, i]), n, planes)

    def sizes(proc: int) -> Iterator[int]:
        return iter([1, 37 + proc, chunk, chunk + 1 + proc, capacity, 5, 2 * chunk + 9])

    identity = owner_mod.owner_network_identity(evaluator, "sha")
    before = identity()
    replies, record = _serve(_SlotLayout.compute(capacity, planes), evaluator, chunk=chunk, limit=limit,
                             make_rows=make_rows, sizes=sizes)
    assert identity() == before  # serving does not move the token the workers' leaf caches are bound to
    assert record["transport"] == transport
    assert record["requests"] == len(replies) == 7 * WORKERS
    stats = evaluator.cuda_graph_stats
    assert stats is not None
    assert stats["replays"] == record["chunks"]
    assert (stats["eager_over_max_rows"], stats["eager_over_max_graphs"]) == (0, 0)
    if limit:
        assert record["multi_worker_batches"] > 0
    reference = DirectGPUEvaluator(model, **kw)
    for x, pol, wdl in replies:
        reference.get_input_buffer(len(x))[:] = x
        want_pol, want_wdl = reference.evaluate_inplace(len(x))
        if limit:
            _assert_policy_within_bf16(pol, want_pol)
            assert float(np.abs(wdl - want_wdl).max()) <= 2 * _bf16_ulp(float(np.abs(want_wdl).max()))
        else:
            assert pol.tobytes() == want_pol.tobytes()
            assert wdl.tobytes() == want_wdl.tobytes()
    assert len(forward_chunk_spans(capacity, chunk)) == 3  # the largest request really spans chunks
