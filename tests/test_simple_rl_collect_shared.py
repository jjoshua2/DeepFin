"""``--collect-evaluator shared`` on the CPU: the owner's transport, identity with the per-process collect, cleanup.

The identity tests compare a deterministic CPU evaluator's games and rows across per-process, shared and coalesced
collects (with a kill and a resume each); the transport tests feed the real owner loop through real pipes and
shared memory and check every worker gets exactly its own rows' outputs.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import asdict, replace
from multiprocessing import active_children, shared_memory
from multiprocessing.connection import Connection, Pipe
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from chess_anti_engine.inference import (
    DirectGPUEvaluator,
    LocalModelEvaluator,
    _InferenceSlot,
    _SlotLayout,
    accepts_live_rows,
    forward_parts,
)
from chess_anti_engine.inference_dispatcher import supports_inplace_api
from chess_anti_engine.model import build_model
from chess_anti_engine.moves import POLICY_SIZE
from chess_anti_engine.replay import shard as shard_mod
from chess_anti_engine.simple_rl import collect
from chess_anti_engine.simple_rl import shared_evaluator as owner_mod
from chess_anti_engine.simple_rl.common import sha256_tree
from scripts import simple_rl_loop
from scripts.simple_rl_collect_gates import content_digest
from tests.simple_rl_helpers import TINY_ARCH, quiet_stockfish, tiny_model_config
from tests.test_simple_rl_collect_procs import _alive, _collect, _openings, _settings


def _await(predicate: Any, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for the test collect"
        time.sleep(0.025)


@pytest.fixture
def created(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The segments THIS process's collects create, as they create them: other runs on the host have their own."""
    paths: list[Path] = []

    class Recorded(shared_memory.SharedMemory):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if kwargs.get("create"):
                paths.append(Path("/dev/shm") / self.name)

    monkeypatch.setattr(shared_memory, "SharedMemory", Recorded)
    return paths


def _left(paths: Iterable[Path]) -> list[Path]:
    return [p for p in paths if p.exists()]


def _mapped_segments(pid: int) -> set[Path]:
    """The shared-memory segments one process maps."""
    maps = Path(f"/proc/{pid}/maps").read_text().splitlines()
    return {Path(line.split(maxsplit=5)[5]) for line in maps if "/dev/shm/" in line}


def _echo(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A row-wise evaluator: each output row is a function of its own input row only."""
    ids = x[:, 0, 0, 0, None]
    return ids + np.arange(POLICY_SIZE, dtype=np.float32), ids - np.arange(3, dtype=np.float32)


# ---------------------------------------------------------------------------------------------------------------
# Capabilities: the search must take the same code paths with the client as with the evaluator it replaces
# ---------------------------------------------------------------------------------------------------------------


def _search_paths(ev: Any) -> dict[str, Any]:
    """Every decision gumbel_c / network_turn / the leaf buffer make from an evaluator's capabilities."""
    return {
        "async": hasattr(ev, "evaluate_encoded_async"),
        "legal_bf16": hasattr(ev, "evaluate_legal_bf16") and bool(getattr(ev, "supports_legal_bf16", True)),
        "input_bf16": bool(getattr(ev, "supports_input_bf16_bits", False)),
        "inplace": supports_inplace_api(ev),
        "n_slots": getattr(ev, "n_slots", 1),
        "compact_root": bool(getattr(ev, "supports_compact_root_policy", False)),
        "leaf_row_cap": getattr(ev, "search_leaf_row_cap", None),
        "unpadded_leaves": getattr(ev, "wants_unpadded_leaf_rows", False) is True,
        "pads_internally": bool(getattr(ev, "pads_batches_internally", False)),
        "root_inplace": callable(getattr(ev, "get_input_buffer", None)) and callable(getattr(ev, "evaluate_inplace", None)),
        "live_rows": accepts_live_rows(ev),
        "max_batch": getattr(ev, "_max_batch", None),
        "pipeline_async": hasattr(ev, "evaluate_inplace_async"),
    }


def test_clients_take_the_search_paths_of_the_evaluators_they_replace() -> None:
    model = build_model(tiny_model_config()).eval()
    layout = _SlotLayout.compute(8, channels=1)
    settings = collect.CollectSettings(games=64, concurrency=64, topk=16, device="cuda")
    cap, chunk = collect.realised_eval_max_batch(settings), collect.realised_eval_chunk_rows(settings)
    with closing(SharedMemory(create=True, size=layout.total_bytes)) as shm:
        try:
            slot = _InferenceSlot(shm, layout)
            pipe: Any = SimpleNamespace()
            cpu_client = owner_mod.SharedEvaluatorClient(slot, pipe, 8)
            cuda_client = owner_mod.SharedCudaEvaluatorClient(slot, pipe, cap, chunk)
            # The per-process CPU collect's evaluator (play_batch builds it) and the per-process CUDA one
            # (collect._evaluator's arguments; built on the CPU here, which leaves its capabilities unchanged).
            cpu = LocalModelEvaluator(model, device="cpu")
            direct = DirectGPUEvaluator(model, device="cpu", max_batch=cap, use_amp=True, amp_dtype="bfloat16",
                                        n_slots=1, input_bf16=False, legal_bf16=False, pad_to_compiled_buckets=False,
                                        cuda_graphs=False, forward_chunk_rows=chunk)
            assert _search_paths(cpu_client) == _search_paths(cpu)
            assert _search_paths(cuda_client) == _search_paths(direct)
            assert cuda_client.forward_chunk_rows == direct.forward_chunk_rows == chunk
            del slot
        finally:
            shm.unlink()


# ---------------------------------------------------------------------------------------------------------------
# Batching helpers
# ---------------------------------------------------------------------------------------------------------------


def _request(proc: int, rows: int) -> Any:
    worker: Any = SimpleNamespace(proc=proc)
    return owner_mod._Request(worker, 1, 0.0, rows, rows, 0.0)


def test_take_batch_is_fifo_and_splits_requests_at_the_limit() -> None:
    a, b, c = _request(0, 3), _request(1, 5), _request(2, 2)
    pending = deque([a, b, c])
    first = owner_mod.take_batch(pending, 4)
    assert [(r.worker.proc, s.start, s.stop, d.start, d.stop) for r, s, d in first] == [(0, 0, 3, 0, 3), (1, 0, 1, 3, 4)]
    second = owner_mod.take_batch(pending, 4)
    assert [(r.worker.proc, s.start, s.stop, d.start, d.stop) for r, s, d in second] == [(1, 1, 5, 0, 4)]
    third = owner_mod.take_batch(pending, 4)
    assert [(r.worker.proc, s.start, s.stop, d.start, d.stop) for r, s, d in third] == [(2, 0, 2, 0, 2)]
    assert not pending
    # Without coalescing the limit is the request's own rows: one request, alone and whole.
    pending = deque([_request(0, 7), _request(1, 2)])
    alone = owner_mod.take_batch(pending, pending[0].rows)
    assert [(r.worker.proc, s.start, s.stop) for r, s, _ in alone] == [(0, 0, 7)]


def test_coalesced_forward_rows_reuse_a_bounded_set_of_shapes() -> None:
    chunk, limit = 512, 1536
    shapes = set()
    for rows in range(1, limit + 1):
        forward = owner_mod.coalesced_forward_rows(rows, chunk=chunk, limit=limit)
        assert rows <= forward <= limit
        full = (rows - 1) // chunk * chunk
        assert forward - full <= chunk
        shapes.add(forward - full)
    assert len(shapes) < 64  # tails round up to the compiled buckets, never one graph per row count
    assert owner_mod.coalesced_forward_rows(37, chunk=chunk, limit=0) == 37  # no coalescing: the request's rows
    assert owner_mod.coalesced_forward_rows(37, chunk=None, limit=1536) == 37  # CPU: no graphs to bound


def test_forward_parts_returns_every_part_its_own_rows_across_chunks() -> None:
    """Five parts of uneven size over three chunks with zero padding: each destination gets its rows' outputs."""
    rng = np.random.default_rng(3)
    sizes = [3, 1, 6, 2, 4]
    rows, forward_rows, chunk = sum(sizes), 20, 7
    srcs = [torch.from_numpy(rng.normal(size=(n, 1, 8, 8)).astype(np.float32)) for n in sizes]
    pols = [torch.zeros((n, POLICY_SIZE)) for n in sizes]
    wdls = [torch.zeros((n, 3)) for n in sizes]
    parts, lo = [], 0
    for src, pol, wdl in zip(srcs, pols, wdls, strict=True):
        parts.append((src, pol, wdl, lo, lo + len(src)))
        lo += len(src)
    seen: list[torch.Tensor] = []

    def run_chunk(n: int, fill: Any) -> tuple[torch.Tensor, torch.Tensor]:
        xt = torch.full((n, 1, 8, 8), float("nan"))
        fill(xt)
        seen.append(xt.clone())
        pol, wdl = _echo(xt.numpy())
        return torch.from_numpy(pol), torch.from_numpy(wdl)

    spans = tuple((a, min(a + chunk, forward_rows)) for a in range(0, forward_rows, chunk))
    forward_parts(parts, rows, spans, run_chunk)
    assert [len(x) for x in seen] == [7, 7, 6]
    batch = torch.cat(seen)
    torch.testing.assert_close(batch[:rows], torch.cat(srcs), rtol=0, atol=0)
    assert torch.count_nonzero(batch[rows:]) == 0  # the padding is zeroed, never stale
    for src, pol, wdl in zip(srcs, pols, wdls, strict=True):
        want_pol, want_wdl = _echo(src.numpy())
        np.testing.assert_array_equal(pol.numpy(), want_pol)
        np.testing.assert_array_equal(wdl.numpy(), want_wdl)


# ---------------------------------------------------------------------------------------------------------------
# The owner loop through real pipes and segments (threaded owner, echo evaluator)
# ---------------------------------------------------------------------------------------------------------------


class _Harness:
    """K fake workers (a pipe and a segment each) and a real ``serve_requests`` in a thread."""

    def __init__(self, stack: ExitStack, workers: int, *, rows: int = 8) -> None:
        self.layout = _SlotLayout.compute(rows, channels=1)
        self.endpoints: list[tuple[int, str, Connection]] = []
        self.peers: list[tuple[Connection, _InferenceSlot]] = []
        for proc in range(workers):
            shm = stack.enter_context(closing(SharedMemory(create=True, size=self.layout.total_bytes)))
            stack.callback(shm.unlink)
            server, peer = Pipe()
            stack.enter_context(server)
            stack.enter_context(peer)
            slot = _InferenceSlot(shm, self.layout)
            slot.write_protocol_header()
            self.endpoints.append((proc, shm.name, server))
            self.peers.append((peer, slot))

    def submit(self, proc: int, request_id: int, count: int) -> np.ndarray:
        peer, slot = self.peers[proc]
        x = np.broadcast_to((proc * 1000 + request_id * 10 + np.arange(count))[:, None, None, None],
                            (count, 1, 8, 8)).astype(np.float32)
        slot.input[:count] = x
        slot.batch_size = slot.live_rows = count
        slot.request_mode = owner_mod._MODE_DENSE_F32
        slot.request_id = request_id
        slot.state = owner_mod._STATE_REQUEST
        peer.send((request_id, time.monotonic()))
        return x

    def verify(self, proc: int, request_id: int, x: np.ndarray) -> None:
        peer, slot = self.peers[proc]
        assert peer.poll(5)
        assert peer.recv() == slot.request_id == request_id
        assert slot.state == owner_mod._STATE_RESPONSE
        pol, wdl = _echo(x)
        np.testing.assert_array_equal(slot.policy[:len(x)], pol)
        np.testing.assert_array_equal(slot.wdl[:len(x)], wdl)
        slot.state = owner_mod._STATE_IDLE


def _batches(trace: Path) -> list[dict[str, Any]]:
    """The owner trace's batches, after its first line (the owner's pid and transport)."""
    header, *batches = [json.loads(line) for line in trace.read_text().splitlines()]
    assert set(header) == {"owner_pid", "transport", "transport_reason"}
    return batches


def _hello() -> owner_mod.OwnerHello:
    return owner_mod.OwnerHello(model_device="cpu", cuda_graphs=False, heads_only=False, network="test:net")


@pytest.mark.parametrize("limit", [0, 4])
def test_owner_serves_fifo_and_scatters_each_worker_its_own_rows(tmp_path: Path, limit: int) -> None:
    trace = tmp_path / "owner.jsonl"
    first_forward, release = Event(), Event()

    def evaluate(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not first_forward.is_set():
            first_forward.set()
            assert release.wait(5)
        return _echo(x)

    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        h = _Harness(stack, 3)
        for peer, _ in h.peers:
            peer.send(None)
        owner = pool.submit(owner_mod.serve_requests, h.layout, h.endpoints,
                            lambda: (SimpleNamespace(evaluate_encoded=evaluate), _hello()),
                            cuda=False, chunk=None, trace=trace, coalesce_rows=limit, coalesce_wait_ms=50.0)
        try:
            for peer, _ in h.peers:
                assert peer.poll(5)
                assert peer.recv() == _hello()
            # The first forward holds the owner while two other workers queue requests: they are served, in
            # submission order, ahead of the first worker's next request. With coalescing, worker 1's last row
            # shares a batch with worker 2.
            a = h.submit(0, 1, 1)
            assert first_forward.wait(5)
            b = h.submit(1, 1, 5)
            c = h.submit(2, 1, 2)
            release.set()
            h.verify(0, 1, a)
            a = h.submit(0, 2, 2)
            h.verify(1, 1, b)
            h.verify(2, 1, c)
            h.verify(0, 2, a)
            for request_id in range(3, 9):
                h.verify(0, request_id, h.submit(0, request_id, 3))
        finally:
            release.set()
            for peer, _ in h.peers:
                peer.close()
        _, record = owner.result(timeout=5)
    batches = _batches(trace)
    served = [(proc, rid) for b in batches for proc, rid, _, stop, rows in b["parts"] if stop == rows]
    assert served[:4] == [(0, 1), (1, 1), (2, 1), (0, 2)]
    assert record["requests"] == 10
    assert record["rows"] == 1 + 5 + 2 + 2 + 6 * 3
    assert record["per_worker"] == {"0": {"requests": 8, "rows": 21, "max_queue_seconds": pytest.approx(
        record["per_worker"]["0"]["max_queue_seconds"])}, "1": {"requests": 1, "rows": 5, "max_queue_seconds": pytest.approx(
        record["per_worker"]["1"]["max_queue_seconds"])}, "2": {"requests": 1, "rows": 2, "max_queue_seconds": pytest.approx(
        record["per_worker"]["2"]["max_queue_seconds"])}}
    if limit:
        assert all(b["rows"] <= limit for b in batches)
        assert record["multi_worker_batches"] >= 1
        assert record["split_requests"] >= 1
        # Worker 1's last row went in the batch that carried worker 2's request.
        last_of_1, = [b for b in batches if [1, 1, 4, 5, 5] in b["parts"]]
        assert [2, 1, 0, 2, 2] in last_of_1["parts"]
    else:
        assert all(len(b["parts"]) == 1 for b in batches)
        assert record["multi_worker_batches"] == 0
        assert record["split_requests"] == 0


@pytest.mark.parametrize("wait_ms", [0.0, 400.0])
def test_coalescing_waits_for_company_up_to_the_wait_and_no_longer(tmp_path: Path, wait_ms: float) -> None:
    """``collect_coalesce_wait_ms`` is read: a second worker's request 100 ms behind the first joins its batch
    when the wait allows it and goes in its own batch when it does not; and a lone request is answered once the
    wait is over, whatever the other (connected, idle) worker does."""
    trace = tmp_path / "owner.jsonl"
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        h = _Harness(stack, 2)
        for peer, _ in h.peers:
            peer.send(None)
        owner = pool.submit(owner_mod.serve_requests, h.layout, h.endpoints,
                            lambda: (SimpleNamespace(evaluate_encoded=_echo), _hello()),
                            cuda=False, chunk=None, trace=trace, coalesce_rows=8, coalesce_wait_ms=wait_ms)
        try:
            for peer, _ in h.peers:
                assert peer.poll(5)
                assert peer.recv() == _hello()
            a = h.submit(0, 1, 2)
            time.sleep(0.1)
            b = h.submit(1, 1, 3)
            h.verify(0, 1, a)
            h.verify(1, 1, b)
            mark = time.monotonic()
            h.verify(0, 2, h.submit(0, 2, 2))  # alone: worker 1 stays idle
            lone = time.monotonic() - mark
        finally:
            for peer, _ in h.peers:
                peer.close()
        owner.result(timeout=5)
    batches = _batches(trace)
    procs = [[p[0] for p in b["parts"]] for b in batches]
    if wait_ms:
        assert procs == [[0, 1], [0]]
        assert lone >= 0.9 * wait_ms / 1000
        assert lone < wait_ms / 1000 + 2.0
    else:
        assert procs == [[0], [1], [0]]


def test_owner_refuses_a_network_that_changes_while_it_serves(monkeypatch: pytest.MonkeyPatch) -> None:
    """The workers' leaf caches bind to the network in the hello; a change must fail the owner, not serve on."""
    monkeypatch.setattr(owner_mod, "IDENTITY_CHECK_EVERY", 2)
    reads = iter(["test:net", "test:other"])
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        h = _Harness(stack, 1)
        h.peers[0][0].send(None)
        owner = pool.submit(owner_mod.serve_requests, h.layout, h.endpoints,
                            lambda: (SimpleNamespace(evaluate_encoded=_echo), _hello()),
                            cuda=False, chunk=None, identity=lambda: next(reads))
        peer = h.peers[0][0]
        assert peer.poll(5)
        assert peer.recv() == _hello()
        for request_id in (1, 2, 3, 4):
            h.verify(0, request_id, h.submit(0, request_id, 2))
        with pytest.raises(RuntimeError, match="network changed while it served"):
            owner.result(timeout=5)  # at the second check (batch 4), with the worker still connected


# ---------------------------------------------------------------------------------------------------------------
# Real spawned collects: identity, kill and resume
# ---------------------------------------------------------------------------------------------------------------


def observed_stockfish(settings: Any) -> Any:
    """Each collect worker's engine factory (so it runs in the worker): record every journal write and the pid,
    and inject the fault ``TEST_SHARED_FAULT`` names."""
    real_write = collect._Journal.write
    real_meta = shard_mod._meta_with_policy
    proc = os.environ["SIMPLE_RL_COLLECT_PROC"]
    audit_dir = Path(os.environ["TEST_SHARED_AUDIT"])
    (audit_dir / f"pid-{proc}").write_text(str(os.getpid()))
    fault = os.environ.get("TEST_SHARED_FAULT")
    if proc == "0" and fault == "gpu-fd":
        check = collect._assert_no_gpu_fds
        collect._assert_no_gpu_fds = lambda _: check(audit_dir / "fd")

    def stable_meta(meta: Any, *, arrs: Any) -> dict[str, Any]:
        # Wall-clock metadata enters the raw shard tree hash.
        return real_meta(replace(meta, generated_at_unix=123), arrs=arrs)

    def write(self: Any, entries: list[dict[str, Any]]) -> None:
        real_write(self, entries)
        if not entries:
            return
        with (audit_dir / f"journal-{proc}").open("a") as f:
            f.write(json.dumps(entries, separators=(",", ":")) + "\n")
        if proc == "0" and fault == "kill" and (self.path.parent / "shards/shard_00000.commit.json").is_file():
            _await((self.path.parent.parent / "01/done.json").is_file)
            os.kill(os.getpid(), signal.SIGKILL)  # this worker's own pid
        if fault == "owner-inflight":
            _await((audit_dir / ("pid-1" if proc == "0" else "forwarding")).is_file)
        if fault == "markers":
            run_dir = self.path.parents[4]
            (audit_dir / f"ready-{proc}").touch()
            _await(lambda: (audit_dir / "ready-0").exists() and (audit_dir / "ready-1").exists())
            if proc == "0" and not (audit_dir / "paused").exists():
                (run_dir / "PAUSE").touch()
                (audit_dir / "paused").touch()
            if proc == "1":
                _await((audit_dir / "paused").exists)

    shard_mod._meta_with_policy = stable_meta
    collect._Journal.write = write
    return quiet_stockfish(settings)


def _configure(monkeypatch: pytest.MonkeyPatch, audit: Path, fault: str | None = None) -> None:
    audit.mkdir(exist_ok=True)
    monkeypatch.setenv("TEST_SHARED_AUDIT", str(audit))
    if fault is not None:
        monkeypatch.setenv("TEST_SHARED_FAULT", fault)
    monkeypatch.setattr(collect, "_open_stockfish", observed_stockfish)


def _collect_settings(mode: str, **kw: Any) -> collect.CollectSettings:
    return replace(_settings(2, games=6), **{
        "collect_evaluator": "per-process" if mode == "per-process" else "shared",
        "collect_coalesce_rows": -1 if mode == "coalesced" else 0, "max_plies": 14, "rows_per_shard": 1,
        "full_prob": 0.6, "fast_sims": 3, "fast_value_rows": True, **kw})


def coalescing_owner_with_a_forced_two_worker_batch(*args: Any) -> None:
    """The owner (in its own process): hold the first evaluation until both workers' first requests are
    readable, so at least one batch provably merges two workers' rows whatever the spawn timing."""
    wait = owner_mod.wait
    preparing: set[Connection] | None = None
    first = True

    def synchronized_wait(pipes: list[Connection], timeout: float | None = None) -> Any:
        nonlocal preparing, first
        if preparing is None:
            preparing = set(pipes)
        if preparing:
            ready = wait(list(preparing), timeout=60)
            assert ready, "timed out waiting for the workers' prepare messages"
            preparing.difference_update(ready)
            return ready
        if first:
            first = False
            assert len(pipes) == 2
            for pipe in pipes:
                assert pipe.poll(60), "timed out waiting for a first evaluation request"
            return pipes
        return wait(pipes, timeout=timeout)

    with patch.object(owner_mod, "wait", synchronized_wait):
        collect._shared_owner_main(*args)


def observed_shared_worker(spec: collect.ProcSpec, *args: Any) -> None:
    from chess_anti_engine.simple_rl import common

    audit = Path(os.environ["TEST_SHARED_AUDIT"])
    (audit / f"worker-pid-{spec.proc}").write_text(str(os.getpid()))
    leave = common.exit_after_durable_outputs

    def noted(code: int = 0) -> Any:
        (audit / f"left-without-teardown-{spec.proc}").touch()
        return leave(code)

    setattr(common, "exit_after_durable_outputs", noted)
    collect._shared_search_main(spec, *args)


def _hashes(path: Path) -> dict[str, Any]:
    manifest = json.loads((path / "manifest.json").read_text())
    digest = content_digest(path)
    digest.pop("collect_dir")
    return {"decoded": digest, "outputs": {k: v["sha256"] for k, v in manifest["outputs"].items()},
            "seeds": manifest["seeds"], "counts": manifest["counts"], "game_resumes": manifest["game_resumes"]}


def test_cpu_identity_through_a_real_worker_kill_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            created: list[Path]) -> None:
    """per-process, shared and coalesced: the same games and rows, clean and through a kill and resume; the
    resumed attempt starts only the unfinished worker; nothing (children, segments) outlives a collect."""
    merge = collect._merge_procs
    proc_content: dict[str, list[str]] = {}
    proc_done: dict[str, bytes] = {}

    def capture(gen: Path, procs: Any) -> int:
        dirs = [gen / "procs" / f"{p:02d}" for p in range(procs)] if isinstance(procs, int) else list(procs)
        proc_content[gen.parents[1].name] = [sha256_tree(Path(d) / "shards") for d in dirs]
        proc_done[gen.parents[1].name] = (gen / "procs/01/done.json").read_bytes()
        return merge(gen, procs)

    monkeypatch.setattr(collect, "_merge_procs", capture)
    monkeypatch.setattr(collect, "_shared_search_main", observed_shared_worker)
    child_pids = {p.pid for p in active_children()}
    evidence = {}
    for mode in ("per-process", "shared", "coalesced"):
        clean = tmp_path / f"{mode}-clean"
        _configure(monkeypatch, clean)
        with monkeypatch.context() as clean_patch:
            if mode == "coalesced":
                clean_patch.setattr(collect, "_shared_owner_main", coalescing_owner_with_a_forced_two_worker_batch)
            stats, gen = _collect(tmp_path, clean.name, 2, _collect_settings(mode),
                                  owner_trace=tmp_path / f"{mode}-owner.jsonl" if mode != "per-process" else None)
        assert (stats["games"], stats["collect_procs"], stats["evaluator_mode"]) == (6, 2, "eager_cpu")
        assert all(p["heap"]["set"] for p in stats["procs"])  # simple_rl/player_heap.py, first thing in every worker
        if mode == "per-process":
            assert "shared_owner" not in stats
            assert all("search_device" not in p for p in stats["procs"])
        else:
            owner = stats["shared_owner"]
            assert owner["model_device"] == "cpu"
            assert owner["transport"] == "host"
            assert all(p["search_device"] == "cpu" and p["evaluator"] == "shared" for p in stats["procs"])
            # Every request a worker made was answered by the owner: the two counts agree.
            assert owner["requests"] == sum(p["evaluator_requests"]["requests"] for p in stats["procs"]) > 0
            assert owner["live_rows"] is None  # no forward-size trace: the search counted none
            assert len(list(clean.glob("left-without-teardown-*"))) == 2
            header, *batches = [json.loads(line) for line in (tmp_path / f"{mode}-owner.jsonl").read_text().splitlines()]
            assert (header["owner_pid"], header["transport"]) == (owner["pid"], "host")
            merged = [b for b in batches if len({p[0] for p in b["parts"]}) > 1]
            if mode == "coalesced":
                assert owner["coalesce_rows"] == collect.required_leaf_rows(_collect_settings(mode)) > 0
                assert merged
                assert owner["multi_worker_batches"] == len(merged)
            else:
                assert not merged
                assert owner["coalesce_rows"] == 0
        assert {p.pid for p in active_children()} == child_pids
        resumed = tmp_path / f"{mode}-resumed"
        _configure(monkeypatch, resumed, "kill")
        interrupted = resumed / "gen_0001/collect"
        with pytest.raises(RuntimeError, match=r"collect process.*\(0, -9\)"):
            _collect(tmp_path, resumed.name, 2, _collect_settings(mode))
        assert not (interrupted / "manifest.json").exists()
        assert _left(created) == []
        assert {p.pid for p in active_children()} == child_pids
        assert all(not _alive(int(p.read_text())) for p in resumed.glob("*pid-*"))
        killed_journal = (interrupted / "procs/00/journal.jsonl").read_bytes()
        assert killed_journal
        kept = (interrupted / "procs/01/done.json").read_bytes()
        kept_shards = sha256_tree(interrupted / "procs/01/shards")
        if mode != "per-process":
            # The mode and the coalescing settings are in the plan: an attempt cannot switch them mid-generation.
            other = (_collect_settings("per-process") if mode == "shared"
                     else _collect_settings(mode, collect_coalesce_wait_ms=2.0))
            with pytest.raises(RuntimeError, match="plan differs"):
                _collect(tmp_path, resumed.name, 2, other)
        monkeypatch.delenv("TEST_SHARED_FAULT")
        for finished in resumed.glob("*pid-1"):
            finished.unlink()
        stats, resumed_gen = _collect(tmp_path, resumed.name, 2, _collect_settings(mode))
        assert not list(resumed.glob("*pid-1")), "the resume started an already finished worker"
        assert proc_done[resumed.name] == kept
        assert proc_content[resumed.name][1] == kept_shards
        assert stats["procs_resumed"] == [1]
        rec, = stats["procs"][0]["resumes"]
        assert rec["kept_games"] > 0
        assert rec["journaled_plies"] > 0
        assert stats["procs"][1] == json.loads(kept)
        assert _left(created) == []
        assert {p.pid for p in active_children()} == child_pids
        assert all(not _alive(int(p.read_text())) for p in resumed.glob("*pid-*"))
        evidence[mode] = [_hashes(gen), _hashes(resumed_gen), killed_journal, proc_content[clean.name],
                          proc_content[resumed.name],
                          [(d / f"journal-{p}").read_bytes() for d in (clean, resumed) for p in range(2)]]
    # Two shared modes: a clean attempt and a killed one with two workers each, and a resume with one.
    assert len(created) == 2 * (2 + 2 + 1)
    assert evidence["shared"] == evidence["per-process"]
    assert evidence["coalesced"] == evidence["shared"]


def test_cpu_identity_with_the_leaf_cache_and_carried_games(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The cross-ply leaf cache lives in each worker and binds to the owner's network: it is looked up and never
    emptied (a token that moved with a client counter would clear it every search), and the shared collect's
    games and rows are the per-process ones, games carried past the generation included. (A two-board collect
    answers its repeats from the tree's own table, so hits are zero here in every mode, as in
    test_gumbel_leaf_cache; the token's stability is what this shape can show.)"""
    results = {}
    for mode in ("per-process", "shared", "coalesced"):
        _configure(monkeypatch, tmp_path / f"{mode}-audit")  # shard metadata without wall-clock time
        settings = _collect_settings(mode, gumbel_leaf_cache_entries=4096, carry_games=True, tree_reuse=False,
                                     max_plies=40)
        stats, gen = _collect(tmp_path, mode, 2, settings)
        counters = [p["leaf_cache"] for p in stats["procs"]]
        assert all(c["lookups"] > 0 and c["clears"] == 0 and c["lookups"] == c["hits"] + c["inserts"]
                   for c in counters), counters
        assert stats["leaf_cache_never_hit"] == []
        if mode != "per-process":
            sha = json.loads((gen / "manifest.json").read_text())["inputs"]["checkpoint"]["sha256"]
            assert stats["shared_owner"]["network"].startswith(f"{sha}:")
            assert not stats["shared_owner"]["network"].endswith(":unchecked")
            assert stats["shared_owner"]["identity_checks"] >= 1
        carried = sorted(p.name for p in (gen / collect.CARRIED).iterdir()) if (gen / collect.CARRIED).is_dir() else []
        results[mode] = (_hashes(gen), counters, carried)
    assert results["per-process"][2], "no game was carried: the carry path went untested"
    assert results["shared"] == results["per-process"]
    assert results["coalesced"] == results["per-process"]


def test_the_workers_leaf_cache_binds_to_the_owners_network_not_the_clients_counters() -> None:
    from chess_anti_engine.mcts.leaf_cache import network_identity

    layout = _SlotLayout.compute(4, channels=1)
    with closing(SharedMemory(create=True, size=layout.total_bytes)) as shm:
        try:
            pipe: Any = SimpleNamespace()
            client = owner_mod.SharedCudaEvaluatorClient(_InferenceSlot(shm, layout), pipe, 4, 4)
            client.hello = _hello()
            owner, before = network_identity(client)
            assert owner is client
            assert before[0] == "declared"
            client.request_id += 1
            client.requests += 3
            client.rows += 100
            client.wait_seconds += 1.5
            assert network_identity(client)[1] == before  # counters: the cache stays
            client.hello = replace(_hello(), network="test:another-net")
            assert network_identity(client)[1] != before  # another network: the cache empties
        finally:
            shm.unlink()


# ---------------------------------------------------------------------------------------------------------------
# Failure: owner death, worker death, SIGTERM, PAUSE / STOP
# ---------------------------------------------------------------------------------------------------------------


def _run_driver(tmp: Path) -> None:
    torch.set_num_threads(1)
    collect._open_stockfish = observed_stockfish
    fault = os.environ.get("TEST_SHARED_FAULT")
    if fault in ("owner-inflight", "worker-inflight"):
        collect._shared_owner_main = stalled_owner
    elif fault == "owner-exiting":
        collect._shared_owner_main = owner_slow_to_exit
        _report_the_wait_for_the_owner()
    elif fault == "driver-cleanup":
        _sigterm_in_the_last_cleanup()
    _collect(tmp, "run", 2, fault_settings(fault))


def fault_settings(fault: str | None) -> collect.CollectSettings:
    return _collect_settings("coalesced", collect_coalesce_wait_ms=500.0 if fault == "worker-inflight" else 1.0)


def stalled_owner(*args: Any) -> None:
    """The owner, stalled in a forward: after worker 0's first commit (owner-inflight), or on the first batch that
    merges both workers' rows until the test releases it (worker-inflight)."""
    serve = owner_mod._CpuHostTransport.serve
    gen = Path(args[0].gen_dir)
    fault = os.environ["TEST_SHARED_FAULT"]
    audit = Path(os.environ["TEST_SHARED_AUDIT"])

    def stall(self: Any, parts: Any, *rest: Any) -> int:
        if fault == "owner-inflight" and (gen / "procs/00/shards/shard_00000.commit.json").is_file():
            (audit / "forwarding").touch()
            time.sleep(15)
        if fault == "worker-inflight" and {r.worker.proc for r, _, _ in parts} == {0, 1}:
            (audit / "forwarding").touch()
            _await((audit / "release").exists, seconds=5)
        return serve(self, parts, *rest)

    setattr(owner_mod._CpuHostTransport, "serve", stall)  # patched in the owner process only
    collect._shared_owner_main(*args)


def _end(driver: subprocess.Popen[Any]) -> None:
    """Stop a test's driver for certain: SIGKILL, so that one that ignores SIGTERM fails its test instead of hanging
    it (``Popen`` waits without a limit when its block ends). Its children die with it (their parent-death signal)."""
    if driver.poll() is None:
        driver.kill()
    driver.wait(timeout=10)


def _children(pid: int) -> list[int]:
    path = Path(f"/proc/{pid}/task/{pid}/children")
    return [int(p) for p in path.read_text().split()] if path.exists() else []


@pytest.mark.parametrize("action", ["owner-kill", "owner-inflight", "worker-inflight", "driver-term", "markers"])
def test_shared_cleanup_and_markers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, created: list[Path],
                                    action: str) -> None:
    """Every failure ends the attempt with no child or segment left, committed shards whole, and a resume that
    seals the generation. Signals go only to processes this test's driver started (pids read from them)."""
    _openings(tmp_path)
    audit = tmp_path / "audit"
    fault = action if action.endswith("-inflight") else "markers"
    _configure(monkeypatch, audit, fault)
    run = tmp_path / "run"
    gen = run / "gen_0001/collect"
    children: set[int] = set()
    segments: set[Path] = set()
    with (tmp_path / "driver.log").open("w+") as log, subprocess.Popen(
        [sys.executable, "-m", "tests.test_simple_rl_collect_shared", str(tmp_path)], stdout=log, stderr=log,
    ) as driver:
        try:
            def ready() -> bool:
                if action.endswith("-inflight"):
                    return (audit / "forwarding").is_file()
                return all((gen / f"procs/{p:02d}/PAUSED").is_file() for p in range(2))

            _await(lambda: driver.poll() is not None or ready())
            assert driver.poll() is None, (tmp_path / "driver.log").read_text()
            workers = {int(p.read_text()) for p in audit.glob("pid-*")}
            children = set(_children(driver.pid))
            # The workers, the owner and Python's shared-memory resource tracker.
            assert len(workers) == 2
            assert workers <= children
            assert len(children - workers) == 2
            segments = _mapped_segments(driver.pid)
            assert len(segments) == 2
            if action.startswith("owner-"):
                owner, = [p for p in children - workers if b"spawn_main" in Path(f"/proc/{p}/cmdline").read_bytes()]
                os.kill(owner, signal.SIGKILL)
            elif action == "worker-inflight":
                os.kill(int((audit / "pid-0").read_text()), signal.SIGKILL)
                (audit / "release").touch()
            elif action == "driver-term":
                driver.terminate()
            else:
                assert not (gen / "manifest.json").exists()
                journals = [gen / f"procs/{p:02d}/journal.jsonl" for p in range(2)]
                sizes = [p.stat().st_size for p in journals]
                time.sleep(0.3)
                assert sizes == [p.stat().st_size for p in journals]  # paused: no move is played
                (run / "STOP").touch()
                (run / "PAUSE").unlink()
            assert driver.wait(timeout=30) != 0
        finally:
            _end(driver)
        contents = (tmp_path / "driver.log").read_text()
    _await(lambda: not any(_alive(p) for p in children))
    assert _left(segments) == []
    assert not (gen / "manifest.json").exists()
    for p in (gen / "procs").iterdir():
        shards = p / "shards"
        assert not list(shards.glob("._tmp_*"))
        assert len(list(shards.glob("*.zarr"))) == len(list(shards.glob("*.commit.json")))
    if action.startswith("owner-"):
        assert "SharedEvaluatorOwnerDied: collect evaluator owner exited with code -9" in contents
        assert "the unsealed collect resumes the rest" in contents
        if action == "owner-inflight":
            assert (gen / "procs/00/shards/shard_00000.commit.json").is_file()
            assert "collect evaluator owner disconnected\n" in contents
        else:
            # Both workers were paused: each saw the closed pipe at its pause check.
            assert contents.count("SharedEvaluatorOwnerDied: collect worker") == 2
            assert contents.count("disconnected between requests") == 2
    elif action == "driver-term":
        assert driver.returncode == 128 + signal.SIGTERM
    elif action == "worker-inflight":
        assert "collect process(es) failed (proc, exit code): [(0, -9)]" in contents
    else:
        assert "CollectDrained" in contents
        for p in (gen / "procs").iterdir():
            drained = json.loads((p / collect.DRAINED).read_text())
            assert drained["dealt"] == drained["games"] == 2
    (run / "PAUSE").unlink(missing_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    monkeypatch.delenv("TEST_SHARED_FAULT")
    stats, _ = _collect(tmp_path, "run", 2, fault_settings(fault))
    assert stats["games"] == 6
    assert (gen / "manifest.json").exists()
    assert len(created) > 0
    assert _left(created) == []


# ---------------------------------------------------------------------------------------------------------------
# A changed network, a hung owner, a late SIGTERM
# ---------------------------------------------------------------------------------------------------------------


def owner_whose_network_changes(*args: Any) -> None:
    """The owner (in its own process) reads another identity at its final check, after every worker has finished."""
    reads = iter(["net:announced", "net:another"])
    setattr(owner_mod, "owner_network_identity", lambda *_a: lambda: next(reads))
    if os.environ.get("TEST_SHARED_FAULT") == "owner-cannot-record":
        write = collect.write_json_atomic

        def full_disk(path: Path, value: Any) -> None:
            if Path(path).name == collect.NETWORK_CHANGED:
                raise OSError("no space left on device")
            write(path, value)

        collect.write_json_atomic = full_disk
    collect._shared_owner_main(*args)


@pytest.mark.parametrize("fault", ["driver-sees-it", "driver-dies-first", "owner-cannot-record"])
def test_no_row_survives_a_network_that_changed_while_it_was_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    """Every worker has written done.json when the owner finds the change. The attempt fails, its whole process output
    is set aside, and the next attempt plays every process again; also when the driver died before it could move the
    output (the owner's record does it) and when the owner could not write its record (its exit code does it)."""
    audit = tmp_path / "audit"
    _configure(monkeypatch, audit, fault)
    settings = _collect_settings("shared", gumbel_leaf_cache_entries=4096)
    gen = tmp_path / "run/gen_0001/collect"
    with monkeypatch.context() as first:
        first.setattr(collect, "_shared_owner_main", owner_whose_network_changes)
        if fault == "driver-dies-first":
            first.setattr(collect, "_set_changed_network_aside", lambda *_a, **_k: None)
        with pytest.raises(RuntimeError, match="network changed while it served"):
            _collect(tmp_path, "run", 2, settings)
    assert not (gen / "manifest.json").exists()
    asides = list(gen.parent.glob("collect.refused_*"))
    kept = gen / "procs" if fault == "driver-dies-first" else asides[0]
    assert len(asides) == (0 if fault == "driver-dies-first" else 1)
    assert all((kept / f"{p:02d}/done.json").is_file() for p in range(2))  # finished, and refused all the same
    assert (kept / collect.NETWORK_CHANGED).is_file() == (fault != "owner-cannot-record")
    assert fault == "driver-dies-first" or not (gen / "procs").exists()
    for pid in audit.glob("pid-*"):
        pid.unlink()
    monkeypatch.delenv("TEST_SHARED_FAULT")
    stats, _ = _collect(tmp_path, "run", 2, settings)
    assert {p.name for p in audit.glob("pid-*")} == {"pid-0", "pid-1"}, "the next attempt kept a finished process"
    assert stats["procs_resumed"] == []
    assert stats["games"] == 6
    assert stats["shared_owner"]["requests"] == sum(p["evaluator_requests"]["requests"] for p in stats["procs"]) > 0
    aside, = gen.parent.glob("collect.refused_*")
    moved, = json.loads((gen / "manifest.json").read_text())["moved_aside"]
    assert moved["moved_to"] == aside.name
    assert "network changed while it served" in moved["reason"]


def hung_owner(*args: Any) -> None:
    """The owner stops in one forward, after worker 0's first commit, for much longer than its workers wait."""
    serve = owner_mod._CpuHostTransport.serve
    first_commit = Path(args[0].gen_dir) / "procs/00/shards/shard_00000.commit.json"
    hung: list[bool] = []

    def hang(self: Any, parts: Any, *rest: Any) -> int:
        if not hung and first_commit.is_file():
            hung.append(True)
            time.sleep(50)
        return serve(self, parts, *rest)

    setattr(owner_mod._CpuHostTransport, "serve", hang)
    collect._shared_owner_main(*args)


def test_a_worker_gives_up_on_a_hung_owner_and_the_message_says_hung(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, created: list[Path],
) -> None:
    """``CAE_COLLECT_OWNER_TIMEOUT_S`` reaches the workers; the owner's end is not reported as its own exit code,
    which would be the driver's signal."""
    _configure(monkeypatch, tmp_path / "audit")
    monkeypatch.setenv(owner_mod.TIMEOUT_ENV, "12")
    with monkeypatch.context() as first:
        first.setattr(collect, "_shared_owner_main", hung_owner)
        with pytest.raises(owner_mod.SharedEvaluatorOwnerHung, match="was still running after a worker gave up on it"):
            _collect(tmp_path, "run", 2, _collect_settings("shared"))
    assert (tmp_path / "run/gen_0001/collect/procs/00/shards/shard_00000.commit.json").is_file()  # it hung in play
    assert len(created) == 2
    assert _left(created) == []
    monkeypatch.delenv(owner_mod.TIMEOUT_ENV)
    stats, _ = _collect(tmp_path, "run", 2, _collect_settings("shared"))
    assert stats["games"] == 6


def owner_slow_to_exit(*args: Any) -> None:
    from chess_anti_engine.simple_rl import common

    leave = common.exit_after_durable_outputs

    def slow(code: int = 0) -> Any:
        time.sleep(30)  # longer than the test gives the driver
        return leave(code)

    setattr(common, "exit_after_durable_outputs", slow)
    collect._shared_owner_main(*args)


def _report_the_wait_for_the_owner() -> None:
    """In the driver: say when it has begun to wait for the owner's exit (every earlier wait looks at the flag too)."""
    from multiprocessing.process import BaseProcess

    join = BaseProcess.join

    def reported(self: BaseProcess, timeout: float | None = None) -> None:
        if self.name == "simple_rl_collect_owner":
            (Path(os.environ["TEST_SHARED_AUDIT"]) / "owner-exiting").touch()
        join(self, timeout)

    BaseProcess.join = reported


def _sigterm_in_the_last_cleanup() -> None:
    """In the driver: SIGTERM itself as it starts cleaning up after an attempt whose every process ended well."""
    stop = collect._stop_children

    def term_and_stop(children: list[Any], *args: Any) -> None:
        if all(c.exitcode == 0 for c in children):
            signal.raise_signal(signal.SIGTERM)
        stop(children, *args)

    collect._stop_children = term_and_stop


@pytest.mark.parametrize("fault", ["owner-exiting", "driver-cleanup"])
def test_a_sigterm_after_the_last_worker_is_honoured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    """While the owner is still ending, and after the last look at the flag: the driver exits, nothing is sealed, and
    the next attempt seals the finished processes."""
    _openings(tmp_path)
    audit = tmp_path / "audit"
    _configure(monkeypatch, audit, fault)
    gen = tmp_path / "run/gen_0001/collect"
    with (tmp_path / "driver.log").open("w+") as log, subprocess.Popen(
        [sys.executable, "-m", "tests.test_simple_rl_collect_shared", str(tmp_path)], stdout=log, stderr=log,
    ) as driver:
        try:
            if fault == "owner-exiting":
                _await(lambda: driver.poll() is not None or (audit / fault).exists())
                assert driver.poll() is None, (tmp_path / "driver.log").read_text()
                driver.terminate()
            code = driver.wait(timeout=20 if fault == "owner-exiting" else 120)
        finally:
            _end(driver)
    assert code == 128 + signal.SIGTERM, (tmp_path / "driver.log").read_text()
    assert all((gen / f"procs/{p:02d}/done.json").is_file() for p in range(2))
    assert not (gen / "manifest.json").exists()
    monkeypatch.delenv("TEST_SHARED_FAULT")
    stats, _ = _collect(tmp_path, "run", 2, fault_settings(fault))
    assert stats["procs_resumed"] == [0, 1]
    assert stats["shared_owner"] is None  # only the merge ran: no owner in the attempt that sealed


# ---------------------------------------------------------------------------------------------------------------
# What the driver checks and leaves alone; the CUDA client in a real collect; the protocol's second checks
# ---------------------------------------------------------------------------------------------------------------


def test_the_workers_stamp_the_phases_a_per_process_collect_stamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
) -> None:
    """The phase table refuses a log without them. A worker's net is ready once the owner has loaded it."""
    from chess_anti_engine.simple_rl.phase_stamps import parse_stamps

    _configure(monkeypatch, tmp_path / "audit")
    _collect(tmp_path, "run", 2, _collect_settings("shared"))
    stamps = [(s.phase, s.proc, s.procs) for s in parse_stamps(capfd.readouterr().err)]
    assert [phase for phase, proc, _ in stamps if proc is None] == ["collect_started", "collect_played", "collect_sealed"]
    assert sorted(s for s in stamps if s[1] is not None) == [
        (phase, proc, 2) for phase in ("collect_first_move", "collect_net_ready") for proc in range(2)]


@pytest.mark.parametrize("visible", [None, "GPU-not-one-of-ours"])
def test_the_driver_checks_the_owners_vram_and_keeps_its_own_visible_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, visible: str | None,
) -> None:
    """``CUDA_VISIBLE_DEVICES`` is emptied for the workers only (they refuse to run otherwise): the driver, whose next
    collect may be a per-process one, gets its own value back."""
    _configure(monkeypatch, tmp_path / "audit")
    monkeypatch.setattr(collect, "check_shared_vram", lambda s: {"checked": s.collect_evaluator})
    monkeypatch.setattr(collect, "check_vram", lambda _s: pytest.fail("the per-process VRAM check ran"))
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    stats, _ = _collect(tmp_path, "run", 2, _collect_settings("shared"))
    assert stats["gpu_memory_check"] == {"checked": "shared"}
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == visible


def test_the_shared_vram_check_charges_one_process_on_the_collects_device(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def one(settings: collect.CollectSettings, **kw: Any) -> dict[str, Any]:
        seen.update(kw, settings=settings)
        return {"need_gib": 1.0}

    monkeypatch.setattr(collect, "_check_vram_one", one)
    settings = collect.CollectSettings(games=6, collect_procs=6, device="cuda", collect_devices=("cuda:1",),
                                       collect_evaluator="shared")
    record = collect.check_shared_vram(settings)
    assert (seen["settings"].collect_procs, seen["settings"].device, seen["in_driver"]) == (1, "cuda:1", False)
    assert record == {"need_gib": 1.0, "collect_evaluator": "shared", "search_processes": 6}


@pytest.mark.parametrize(("env", "value", "message"), [
    (owner_mod.TRANSPORT_ENV, "dma", "must be one of auto, direct, host"),
    (owner_mod.TRANSPORT_ENV, "direct", "needs a CUDA collect"),
    (owner_mod.TIMEOUT_ENV, "soon", "could not convert"),
    (owner_mod.TIMEOUT_ENV, "0", "positive number of seconds"),
])
def test_the_owners_environment_is_checked_before_any_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env: str, value: str, message: str,
) -> None:
    monkeypatch.setenv(env, value)
    with pytest.raises(ValueError, match=message):
        _collect(tmp_path, "run", 2, _collect_settings("shared"))
    assert not (tmp_path / "run/gen_0001/collect/plan.json").exists()


def test_a_trace_without_an_owner_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="owner_trace needs collect_evaluator 'shared'"):
        _collect(tmp_path, "run", 2, _collect_settings("per-process"), owner_trace=tmp_path / "trace.jsonl")


def _inplace_evaluator(model: Any, settings: collect.CollectSettings) -> DirectGPUEvaluator:
    """``collect._evaluator``'s CUDA evaluator class on the CPU, without graphs or autocast."""
    return DirectGPUEvaluator(model, device="cpu", max_batch=collect.realised_eval_max_batch(settings), use_amp=False,
                              n_slots=1, input_bf16=False, legal_bf16=False, pad_to_compiled_buckets=False,
                              cuda_graphs=False, forward_chunk_rows=collect.realised_eval_chunk_rows(settings))


def inplace_proc(spec: collect.ProcSpec) -> None:
    collect._evaluator = _inplace_evaluator
    collect._proc_main(spec)


def cuda_client_worker(spec: collect.ProcSpec, *args: Any) -> None:
    """A shared worker that searches with the CUDA client, as on a CUDA collect."""
    chunk = collect.realised_eval_chunk_rows(spec.settings)
    made = Path(os.environ["TEST_SHARED_AUDIT"]) / f"cuda-client-{spec.proc}"

    def client(slot: Any, pipe: Any, capacity: int, *, timeout_s: float) -> Any:
        made.touch()
        return owner_mod.SharedCudaEvaluatorClient(slot, pipe, capacity, chunk, timeout_s=timeout_s)

    setattr(owner_mod, "SharedEvaluatorClient", client)
    collect._shared_search_main(spec, *args)


def test_a_collect_with_the_cuda_client_plays_the_inplace_evaluators_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The search takes other paths with an in-place evaluator (it writes leaves straight into the slot, pads them,
    pipelines): the CUDA client's collects, shared and coalesced, store the per-process in-place evaluator's rows."""
    monkeypatch.setattr(collect, "_proc_main", inplace_proc)
    monkeypatch.setattr(collect, "_shared_search_main", cuda_client_worker)
    monkeypatch.setattr(collect, "shared_evaluator_capacity", collect.realised_eval_max_batch)
    results = {}
    for mode in ("per-process", "shared", "coalesced"):
        audit = tmp_path / f"{mode}-audit"
        _configure(monkeypatch, audit)
        _, gen = _collect(tmp_path, mode, 2, _collect_settings(mode))
        results[mode] = _hashes(gen)
        assert len(list(audit.glob("cuda-client-*"))) == (0 if mode == "per-process" else 2)
    assert results["shared"] == results["per-process"]
    assert results["coalesced"] == results["per-process"]


def test_a_request_or_reply_that_is_not_the_one_outstanding_is_refused() -> None:
    """The pipe already keeps requests and replies in order; the tag, the state and the row counts in the slot are the
    second check, on both sides."""
    layout = _SlotLayout.compute(4, channels=1)
    with closing(SharedMemory(create=True, size=layout.total_bytes)) as shm:
        try:
            slot = _InferenceSlot(shm, layout)
            slot.write_protocol_header()
            replies: list[int] = []

            def answering(reply: int = 0, tag: int = 0, state: int = owner_mod._STATE_RESPONSE) -> Any:
                """A pipe whose owner answers with the request's id + ``reply``, leaving tag + ``tag`` in the slot."""
                def send(message: tuple[int, float]) -> None:
                    slot.request_id = message[0] + tag
                    slot.state = state
                    replies.append(message[0] + reply)

                return SimpleNamespace(send=send, poll=lambda _t: True, recv=replies.pop)

            x = np.zeros((2, 1, 8, 8), dtype=np.float32)
            slot.state = owner_mod._STATE_IDLE
            assert len(owner_mod.SharedEvaluatorClient(slot, answering(), 4).evaluate_encoded(x)[0]) == 2
            for pipe in (answering(reply=1), answering(tag=1), answering(state=owner_mod._STATE_REQUEST)):
                slot.state = owner_mod._STATE_IDLE
                with pytest.raises(RuntimeError, match="does not match request 1"):
                    owner_mod.SharedEvaluatorClient(slot, pipe, 4).evaluate_encoded(x)

            worker = owner_mod._Worker(0, answering(), slot)
            good = {"request_id": 5, "batch_size": 2, "live_rows": 0, "request_mode": owner_mod._MODE_DENSE_F32,
                    "state": owner_mod._STATE_REQUEST}
            for bad in ({}, {"request_id": 4}, {"batch_size": 0}, {"batch_size": 5}, {"live_rows": 3},
                        {"request_mode": owner_mod._MODE_DENSE_F32 + 1}, {"state": owner_mod._STATE_IDLE}):
                for name, value in {**good, **bad}.items():
                    setattr(slot, name, value)
                if bad:
                    with pytest.raises(RuntimeError, match="invalid dense request 5"):
                        owner_mod._Request.read(worker, 5, 0.0)
                else:
                    request = owner_mod._Request.read(worker, 5, 0.0)
                    assert (request.rows, request.live) == (2, None)
        finally:
            shm.unlink()


@pytest.mark.parametrize("device", ["/dev/dxg", "/dev/nvidiactl"])
def test_a_worker_holding_a_gpu_device_never_publishes_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str,
) -> None:
    audit = tmp_path / "audit"
    _configure(monkeypatch, audit, "gpu-fd")
    fd_dir = audit / "fd"
    fd_dir.mkdir()
    (fd_dir / "1").symlink_to("/dev/null")
    (fd_dir / "7").symlink_to(device)
    with pytest.raises(RuntimeError, match=r"collect process.*\(0, 1\)"):
        _collect(tmp_path, "run", 2, _collect_settings("shared"))
    gen = tmp_path / "run/gen_0001/collect"
    assert not (gen / "procs/00/done.json").exists()
    assert not (gen / "manifest.json").exists()


# ---------------------------------------------------------------------------------------------------------------
# Settings and records: default off leaves everything as it was
# ---------------------------------------------------------------------------------------------------------------


def test_default_settings_record_and_plan_nothing_new() -> None:
    settings = collect.CollectSettings(games=4)
    recorded = settings.recorded_settings()
    assert not set(collect.SHARED_EVALUATOR_SETTINGS) & set(recorded)
    assert asdict(settings) == {**recorded, **{k: v for k, v in collect.COLLECT_OFF_SETTINGS.items()
                                               if k not in recorded},
                                "search_heads_only": settings.search_heads_only}
    shared = replace(settings, collect_evaluator="shared", collect_coalesce_rows=-1, collect_coalesce_wait_ms=2.0)
    assert {k: shared.recorded_settings()[k] for k in collect.SHARED_EVALUATOR_SETTINGS} == {
        "collect_evaluator": "shared", "collect_coalesce_rows": -1, "collect_coalesce_wait_ms": 2.0}


def test_reference_arms_treat_the_evaluator_as_execution_only_but_not_coalescing() -> None:
    """An arm referencing a sealed collect (--collect-from): the evaluator mode may differ (the rows are the same);
    coalescing may not (rows sharing a bf16 forward can change their outputs); a legacy manifest reads as off."""
    from chess_anti_engine.simple_rl.reference import settings_diff

    def sealed(settings: collect.CollectSettings) -> dict[str, Any]:
        return {"config": {"settings": json.loads(json.dumps(settings.recorded_settings()))}}

    arm = collect.CollectSettings(games=6)
    legacy = sealed(arm)
    assert not set(collect.SHARED_EVALUATOR_SETTINGS) & set(legacy["config"]["settings"])
    assert settings_diff(legacy, arm) == {}
    assert settings_diff(legacy, replace(arm, collect_evaluator="shared")) == {}
    assert settings_diff(sealed(replace(arm, collect_evaluator="shared")), arm) == {}
    coalesced = replace(arm, collect_evaluator="shared", collect_coalesce_rows=-1)
    assert settings_diff(sealed(coalesced), arm) == {"collect_coalesce_rows": {"source": -1, "arm": 0}}
    assert settings_diff(legacy, coalesced) == {"collect_coalesce_rows": {"source": 0, "arm": -1}}
    assert settings_diff(sealed(coalesced), replace(coalesced, collect_coalesce_wait_ms=2.0)) == {
        "collect_coalesce_wait_ms": {"source": 1.0, "arm": 2.0}}


@pytest.mark.parametrize(("change", "message"), [
    ({"collect_evaluator": "owner"}, "collect_evaluator must be one of"),
    ({"collect_coalesce_rows": -1}, "needs --collect-evaluator shared"),
    ({"collect_coalesce_wait_ms": 2.0}, "needs --collect-coalesce-rows"),
    ({"collect_evaluator": "shared", "collect_coalesce_rows": -1, "collect_coalesce_wait_ms": float("nan")},
     "finite number"),
    ({"collect_evaluator": "shared", "collect_coalesce_rows": 10**6}, "capacity at these settings"),
    ({"collect_evaluator": "shared", "collect_coalesce_rows": True}, "must be an integer"),
    ({"collect_evaluator": "shared", "collect_coalesce_rows": -1, "collect_procs": 1}, "needs --collect-procs 2 or more"),
])
def test_invalid_shared_settings_are_refused_before_any_work(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        collect.validate_settings(replace(_settings(2, games=4), **change))


@pytest.mark.parametrize(("change", "message"), [
    ({"sf_opponent_one_in": 4}, "Stockfish-opponent blocks"),
    ({"device": "cuda", "collect_devices": ("cuda:0", "cuda:1")}, "at most one --collect-devices"),
])
def test_shared_refuses_what_one_owner_cannot_serve(change: dict[str, Any], message: str) -> None:
    # Checked directly: validate_settings refuses both earlier on this CPU-only box (Syzygy, no second device).
    with pytest.raises(ValueError, match=message):
        collect._validate_shared_evaluator(replace(_settings(2, games=4), collect_evaluator="shared", **change))


def test_coalesce_rows_auto_is_a_chunk_multiple_within_the_capacity() -> None:
    cuda = collect.CollectSettings(games=1536, concurrency=128, topk=16, device="cuda", collect_procs=6,
                                   collect_evaluator="shared", collect_coalesce_rows=-1)
    cap, chunk = collect.shared_evaluator_capacity(cuda), collect.realised_eval_chunk_rows(cuda)
    auto = collect.realised_collect_coalesce_rows(cuda)
    assert auto % chunk == 0
    assert chunk <= auto <= cap
    cpu = replace(cuda, device="cpu")
    assert collect.realised_collect_coalesce_rows(cpu) == collect.required_leaf_rows(cpu)
    assert collect.realised_collect_coalesce_rows(replace(cuda, collect_coalesce_rows=0)) == 0


def test_run_config_pins_the_evaluator_and_coalescing(tmp_path: Path) -> None:
    _openings(tmp_path)
    config = tmp_path / "model.json"
    config.write_text(json.dumps(TINY_ARCH))
    argv = ["run", "--run-dir", str(tmp_path / "run"), "--openings-dir", str(tmp_path), "--random-init",
            "--model-config", str(config), "--generations", "0", "--collect-procs", "2"]
    assert simple_rl_loop.main(argv) == 0
    pinned = tmp_path / "run/run_config.json"
    value = json.loads(pinned.read_text())
    # A run pinned before the flags existed reads as per-process without coalescing.
    for key in ("collect_evaluator", "collect_coalesce_rows", "collect_coalesce_wait_ms"):
        value["settings"].pop(key)
    pinned.write_text(json.dumps(value))
    assert simple_rl_loop.main(argv) == 0
    with pytest.raises(SystemExit, match="collect_evaluator"):
        simple_rl_loop.main([*argv, "--collect-evaluator", "shared"])
    assert simple_rl_loop.main([*argv, "--collect-evaluator", "shared", "--allow-config-change"]) == 0
    assert json.loads(pinned.read_text())["settings"]["collect_evaluator"] == "shared"
    with pytest.raises(SystemExit, match="collect_coalesce_rows"):
        simple_rl_loop.main([*argv, "--collect-evaluator", "shared", "--collect-coalesce-rows", "auto"])
    assert simple_rl_loop.main([*argv, "--collect-evaluator", "shared", "--collect-coalesce-rows", "auto",
                                "--collect-coalesce-wait-ms", "2", "--allow-config-change"]) == 0
    settings = json.loads(pinned.read_text())["settings"]
    assert (settings["collect_coalesce_rows"], settings["collect_coalesce_wait_ms"]) == (-1, 2.0)
    with pytest.raises(SystemExit, match="collect_coalesce_wait_ms"):
        simple_rl_loop.main([*argv, "--collect-evaluator", "shared", "--collect-coalesce-rows", "auto",
                             "--collect-coalesce-wait-ms", "0"])


def test_the_loop_hands_the_flags_to_the_collect(tmp_path: Path) -> None:
    """The consumer's own reading: CollectSettings built by the loop from the parsed flags."""
    _openings(tmp_path)
    parsed = simple_rl_loop.parser().parse_args([
        "collect", "--generation", "1", "--run-dir", str(tmp_path / "run"), "--openings-dir", str(tmp_path),
        "--random-init", "--device", "cpu", "--collect-evaluator", "shared", "--collect-coalesce-rows", "auto",
        "--collect-coalesce-wait-ms", "3"])
    settings = simple_rl_loop.collect_settings(parsed)
    assert (settings.collect_evaluator, settings.collect_coalesce_rows, settings.collect_coalesce_wait_ms) == (
        "shared", -1, 3.0)
    default = simple_rl_loop.collect_settings(simple_rl_loop.parser().parse_args([
        "collect", "--generation", "1", "--run-dir", str(tmp_path / "run"), "--openings-dir", str(tmp_path),
        "--random-init", "--device", "cpu"]))
    assert {k: getattr(default, k) for k in collect.SHARED_EVALUATOR_SETTINGS} == {
        k: collect.COLLECT_OFF_SETTINGS[k] for k in collect.SHARED_EVALUATOR_SETTINGS}


if __name__ == "__main__":
    _run_driver(Path(sys.argv[1]))
