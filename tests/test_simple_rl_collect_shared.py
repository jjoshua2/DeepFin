"""CPU verification of the real spawned collect and its dense evaluator owner."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import replace
from multiprocessing import active_children
from multiprocessing.connection import Connection, Pipe
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest

from chess_anti_engine.moves import POLICY_SIZE
from chess_anti_engine.replay import shard as shard_mod
from chess_anti_engine.simple_rl import collect
from chess_anti_engine.simple_rl.common import sha256_tree
from scripts import simple_rl_loop
from scripts.simple_rl_collect_gates import content_digest
from tests.simple_rl_helpers import TINY_ARCH, quiet_stockfish
from tests.test_simple_rl_collect_procs import _alive, _collect, _openings, _settings


def _await(predicate: Any, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for test collect"
        time.sleep(0.025)


def _segments() -> set[str]:
    return {p.name for p in Path("/dev/shm").iterdir() if p.name.startswith("psm_")}


def observed_stockfish(settings: Any) -> Any:
    """Capture every journal write. With KILL set, kill worker 0 after a commit."""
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
            os.kill(os.getpid(), signal.SIGKILL)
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


def _collect_settings(mode: str) -> collect.CollectSettings:
    return replace(_settings(2, games=6), collect_evaluator="shared" if mode == "coalesced" else mode,
                   collect_coalesce_rows=-1 if mode == "coalesced" else 0, max_plies=14, rows_per_shard=1,
                   full_prob=0.6, fast_sims=3, fast_value_rows=True)


def _echo(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids = x[:, 0, 0, 0, None]
    return ids + np.arange(POLICY_SIZE, dtype=np.float32), ids - np.arange(3, dtype=np.float32)


@pytest.mark.parametrize("limit", [0, 5])
def test_cuda_client_preserves_dense_entry_points_and_request_payloads(monkeypatch: pytest.MonkeyPatch,
                                                                       limit: int) -> None:
    from chess_anti_engine.inference import _InferenceSlot, _SlotLayout
    from chess_anti_engine.simple_rl import shared_evaluator as transport

    layout = _SlotLayout.compute(5, channels=1)
    inputs = np.arange(320, dtype=np.float32).reshape(5, 1, 8, 8)
    staging = np.empty_like(inputs)
    seen = []
    with closing(SharedMemory(create=True, size=layout.total_bytes)) as shm:
        try:
            slot = _InferenceSlot(shm, layout)

            def evaluate(rows: int, *, live_rows: int, timings: Any) -> Any:
                assert timings is None
                x = staging[:rows]
                seen.append((x.copy(), live_rows))
                return _echo(x)

            evaluator = SimpleNamespace(get_input_buffer=lambda n: staging[:n], evaluate_collect_inplace=evaluate)
            pipe = Mock()
            client = transport.SharedCudaEvaluatorClient(slot, pipe, 5, 4)

            def exchange(message: tuple[int, float]) -> int:
                request_id, submitted = message
                item = transport._Request.read(0, pipe, slot, request_id, submitted)
                parts = transport._take_batch(deque([item]), item.rows)
                transport._serve_batch(evaluator, parts, cuda=True, chunk=4, limit=limit, staging=None, timings=None)
                slot.state = transport._STATE_RESPONSE
                return request_id

            monkeypatch.setattr(client, "_exchange", exchange)
            pol, wdl = client.evaluate_encoded(inputs[:4], live_rows=3)
            pol_t, wdl_t, done = client.evaluate_encoded_async(inputs[1:], live_rows=2)
            assert done is None
            client.get_input_buffer(5)[:] = inputs
            view, _ = client.evaluate_inplace(5, live_rows=4, copy_out=False)
            assert np.shares_memory(view, slot.policy)
            client.get_input_buffer(3)[:] = inputs[:3]
            inplace_pol, inplace_wdl, done = client.evaluate_inplace_async(3, live_rows=2)
            assert done is None
            for output, expected in ((pol, _echo(inputs[:4])[0]), (wdl, _echo(inputs[:4])[1]),
                                     (pol_t.numpy(), _echo(inputs[1:])[0]), (wdl_t.numpy(), _echo(inputs[1:])[1]),
                                     (inplace_pol.numpy(), _echo(inputs[:3])[0]),
                                     (inplace_wdl.numpy(), _echo(inputs[:3])[1])):
                np.testing.assert_array_equal(output, expected)
        finally:
            shm.unlink()

    assert [live for _, live in seen] == [3, 2, 4, 2]
    for (payload, _), expected in zip(seen, [inputs[:4], inputs[1:], inputs, inputs[:3]], strict=True):
        np.testing.assert_array_equal(payload[:len(expected)], expected)
        np.testing.assert_array_equal(payload[len(expected):], 0)
    assert len(seen[-1][0]) == (4 if limit else 3)


@pytest.mark.parametrize("limit", [0, 4])
def test_fifo_scatter_matches_rowwise_evaluator(tmp_path: Path, limit: int) -> None:
    from chess_anti_engine.inference import _InferenceSlot, _SlotLayout
    from chess_anti_engine.simple_rl import shared_evaluator as transport

    layout = _SlotLayout.compute(8, channels=1)
    trace = tmp_path / "requests.jsonl"
    first_forward, release = Event(), Event()

    def evaluate(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not first_forward.is_set():
            first_forward.set()
            assert release.wait(5)
        return _echo(x)

    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        endpoints, peers = [], []
        for proc in range(3):
            shm = stack.enter_context(closing(SharedMemory(create=True, size=layout.total_bytes)))
            stack.callback(shm.unlink)
            server, peer = Pipe()
            stack.enter_context(server)
            stack.enter_context(peer)
            slot = _InferenceSlot(shm, layout)
            endpoints.append((proc, shm.name, server))
            peers.append((peer, slot))
            peer.send(None)

        def submit(proc: int, request_id: int, count: int) -> np.ndarray:
            peer, slot = peers[proc]
            x = np.broadcast_to((proc * 1000 + request_id * 10 + np.arange(count))[:, None, None, None],
                                (count, 1, 8, 8)).astype(np.float32)
            slot.input[:count] = x
            slot.batch_size = slot.live_rows = count
            slot.request_id = request_id
            slot.request_mode = transport._MODE_DENSE_F32
            slot.state = transport._STATE_REQUEST
            peer.send((request_id, time.monotonic()))
            return x

        def verify(proc: int, request_id: int, x: np.ndarray) -> None:
            peer, slot = peers[proc]
            assert peer.poll(5)
            assert peer.recv() == slot.request_id == request_id
            assert slot.state == transport._STATE_RESPONSE
            pol, wdl = _echo(x)
            np.testing.assert_array_equal(slot.policy[:len(x)], pol)
            np.testing.assert_array_equal(slot.wdl[:len(x)], wdl)

        owner = pool.submit(transport.serve_requests, layout, endpoints,
                            lambda: (SimpleNamespace(evaluate_encoded=evaluate), "cpu"),
                            cuda=False, chunk=None, trace=trace, coalesce_rows=limit)
        try:
            for peer, _ in peers:
                assert peer.poll(5)
                assert peer.recv() == ("cpu", False)
            # The first forward holds the owner while a second worker queues a
            # larger request. It must get service ahead of the busy worker's
            # immediate resubmission. Its final row shares a batch with worker 2.
            a = submit(0, 1, 1)
            assert first_forward.wait(5)
            b = submit(1, 1, 5)
            c = submit(2, 1, 2)
            release.set()
            verify(0, 1, a)
            a = submit(0, 2, 2)
            verify(1, 1, b)
            verify(2, 1, c)
            verify(0, 2, a)
            for request_id in range(3, 9):
                verify(0, request_id, submit(0, request_id, 3))
        finally:
            release.set()
            for peer, _ in peers:
                peer.close()
        owner.result(timeout=5)
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    receipts = [r for r in records if r["kind"] == "request"]
    batch_finished = {r["batch"]: r["finished"] for r in records if r["kind"] == "batch"}
    assert all(r["submitted"] <= r["started"] <= r["finished"] <= batch_finished[r["batch"]] for r in receipts)
    assert [(r["proc"], r["request_id"]) for r in receipts[:4]] == [(0, 1), (1, 1), (2, 1), (0, 2)]
    if limit:
        assert all(r["call_rows"] <= limit for r in records if r["kind"] == "batch")
        assert receipts[1]["batch"] == receipts[2]["batch"]


def traced_coalescing_owner(spec: collect.ProcSpec, layout: Any, endpoints: list[tuple[int, str, Connection]],
                            result: Connection, allow_busy_gpu: str | None) -> None:
    from chess_anti_engine.simple_rl import shared_evaluator as transport

    run = transport.serve_requests
    wait = transport.wait
    preparing = {pipe for _, _, pipe in endpoints}
    first_forward = True

    def synchronized_wait(pipes: list[Connection], timeout: float | None = None) -> Any:
        nonlocal first_forward
        if preparing:
            ready = wait(list(preparing), timeout=60)
            assert ready, "timed out waiting for worker prepare messages"
            preparing.difference_update(ready)
            return ready
        if first_forward:
            first_forward = False
            # Both prepare replies have been sent. Gate dispatch until both
            # first evaluation requests are readable, regardless of spawn order.
            assert len(pipes) == 2
            for pipe in pipes:
                assert pipe.poll(60), "timed out waiting for first evaluation request"
            return pipes
        return wait(pipes, timeout=timeout)

    def traced(*args: Any, **kwargs: Any) -> Any:
        kwargs["trace"] = Path(spec.gen_dir) / "test_owner_requests.jsonl"
        with patch.object(transport, "wait", synchronized_wait):
            return run(*args, **kwargs)

    with patch.object(transport, "serve_requests", traced):
        collect._shared_owner_main(spec, layout, endpoints, result, allow_busy_gpu)


def observed_shared_worker(spec: collect.ProcSpec, *args: Any) -> None:
    audit = Path(os.environ["TEST_SHARED_AUDIT"])
    (audit / f"pid-{spec.proc}").write_text(str(os.getpid()))
    collect._shared_search_main(spec, *args)


def test_cpu_identity_through_a_real_worker_kill_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    merge = collect._merge_procs
    proc_content: dict[str, list[str]] = {}
    proc_done: dict[str, bytes] = {}

    def capture(gen: Path, count: int) -> int:
        proc_content[gen.parents[1].name] = [
            sha256_tree(gen / "procs" / f"{p:02d}" / "shards") for p in range(count)
        ]
        proc_done[gen.parents[1].name] = (gen / "procs/01/done.json").read_bytes()
        return merge(gen, count)

    monkeypatch.setattr(collect, "_merge_procs", capture)
    monkeypatch.setattr(collect, "_shared_search_main", observed_shared_worker)
    before = _segments()
    child_pids = {p.pid for p in active_children()}
    evidence = {}
    for mode in ("per-process", "shared", "coalesced"):
        clean = tmp_path / f"{mode}-clean"
        _configure(monkeypatch, clean)
        with monkeypatch.context() as clean_patch:
            if mode == "coalesced":
                clean_patch.setattr(collect, "_shared_owner_main", traced_coalescing_owner)
            stats, gen = _collect(tmp_path, clean.name, 2, _collect_settings(mode))
        if mode == "coalesced":
            by_batch: dict[int, set[int]] = {}
            for line in (gen / "test_owner_requests.jsonl").read_text().splitlines():
                event = json.loads(line)
                if event["kind"] == "request":
                    by_batch.setdefault(event["batch"], set()).add(event["proc"])
            assert any(workers == {0, 1} for workers in by_batch.values()), by_batch
        assert (stats["games"], stats["collect_procs"], stats["evaluator_mode"]) == (6, 2, "eager_cpu")
        if mode != "per-process":
            assert stats["shared_owner"]["model_device"] == "cpu"
            assert all(p["search_device"] == "cpu" for p in stats["procs"])
        assert {p.pid for p in active_children()} == child_pids
        resumed = tmp_path / f"{mode}-resumed"
        _configure(monkeypatch, resumed, "kill")
        interrupted = resumed / "gen_0001/collect"
        with pytest.raises(RuntimeError, match=r"collect process.*\(0, -9\)"):
            _collect(tmp_path, resumed.name, 2, _collect_settings(mode))
        assert not (interrupted / "manifest.json").exists()
        assert _segments() == before
        assert {p.pid for p in active_children()} == child_pids
        assert all(not _alive(int(p.read_text())) for p in resumed.glob("pid-*"))
        killed_journal = (interrupted / "procs/00/journal.jsonl").read_bytes()
        assert killed_journal
        kept = (interrupted / "procs/01/done.json").read_bytes()
        kept_shards = sha256_tree(interrupted / "procs/01/shards")
        if mode == "coalesced":
            with pytest.raises(RuntimeError, match="plan differs"):
                _collect(tmp_path, resumed.name, 2, replace(_collect_settings(mode), collect_coalesce_wait_ms=2.0))
        monkeypatch.delenv("TEST_SHARED_FAULT")
        finished_worker_pid = resumed / "pid-1"
        finished_worker_pid.unlink()
        stats, resumed_gen = _collect(tmp_path, resumed.name, 2, _collect_settings(mode))
        assert not finished_worker_pid.exists(), "resume started an already finished worker"
        assert proc_done[resumed.name] == kept
        assert proc_content[resumed.name][1] == kept_shards
        assert stats["procs_resumed"] == [1]
        rec, = stats["procs"][0]["resumes"]
        assert rec["kept_games"] > 0
        assert rec["journaled_plies"] > 0
        assert stats["procs"][1] == json.loads(kept)
        assert _segments() == before
        assert {p.pid for p in active_children()} == child_pids
        assert all(not _alive(int(p.read_text())) for p in resumed.glob("pid-*"))

        def hashes(path: Path) -> dict[str, Any]:
            manifest = json.loads((path / "manifest.json").read_text())
            digest = content_digest(path)
            digest.pop("collect_dir")
            return {"decoded": digest, "outputs": {k: v["sha256"] for k, v in manifest["outputs"].items()},
                    "seeds": manifest["seeds"], "counts": manifest["counts"],
                    "game_resumes": manifest["game_resumes"]}

        evidence[mode] = [hashes(gen), hashes(resumed_gen), killed_journal, proc_content[clean.name],
                          proc_content[resumed.name],
                          [(d / f"journal-{p}").read_bytes() for d in (clean, resumed) for p in range(2)]]
    assert evidence["shared"] == evidence["per-process"]
    assert evidence["coalesced"] == evidence["shared"]


def _run_driver(tmp: Path) -> None:
    import torch

    torch.set_num_threads(1)
    collect._open_stockfish = observed_stockfish
    fault = os.environ.get("TEST_SHARED_FAULT")
    if fault in ("owner-inflight", "worker-inflight"):
        collect._shared_owner_main = stalled_owner
    _collect(tmp, "run", 2, fault_settings(fault))


def fault_settings(fault: str | None) -> collect.CollectSettings:
    return replace(_collect_settings("coalesced"), collect_coalesce_wait_ms=500 if fault == "worker-inflight" else 1.0)


def stalled_owner(*args: Any) -> None:
    from chess_anti_engine.simple_rl import shared_evaluator

    serve = shared_evaluator._serve_batch
    gen = Path(args[0].gen_dir)
    fault = os.environ["TEST_SHARED_FAULT"]
    audit = Path(os.environ["TEST_SHARED_AUDIT"])

    def stall(evaluator: Any, parts: Any, **kwargs: Any) -> tuple[int, int]:
        if fault == "owner-inflight" and (gen / "procs/00/shards/shard_00000.commit.json").is_file():
            (audit / "forwarding").touch()
            time.sleep(15)
        if fault == "worker-inflight" and {item.proc for item, _, _ in parts} == {0, 1}:
            (audit / "forwarding").touch()
            _await((audit / "release").exists, seconds=5)
        return serve(evaluator, parts, **kwargs)

    shared_evaluator._serve_batch = stall
    collect._shared_owner_main(*args)


def _children(pid: int) -> list[int]:
    path = Path(f"/proc/{pid}/task/{pid}/children")
    return [int(p) for p in path.read_text().split()] if path.exists() else []


@pytest.mark.parametrize("action", ["owner-kill", "owner-inflight", "worker-inflight", "driver-term", "markers"])
def test_shared_cleanup_and_markers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    _openings(tmp_path)
    audit = tmp_path / "audit"
    fault = action if action.endswith("-inflight") else "markers"
    _configure(monkeypatch, audit, fault)
    run = tmp_path / "run"
    gen = run / "gen_0001/collect"
    before = _segments()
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
            # Workers plus owner and Python's shared-memory resource tracker.
            assert workers <= children
            assert len(children - workers) == 2
            assert len(_segments() - before) == 2
            assert len(workers) == 2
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
                assert sizes == [p.stat().st_size for p in journals]
                (run / "STOP").touch()
                (run / "PAUSE").unlink()
            assert driver.wait(timeout=10) != 0
        finally:
            if driver.poll() is None:
                driver.terminate()
                driver.wait(timeout=10)
        contents = (tmp_path / "driver.log").read_text()
    _await(lambda: not any(_alive(p) for p in children))
    assert _segments() == before
    assert not (gen / "manifest.json").exists()
    for p in (gen / "procs").iterdir():
        shards = p / "shards"
        assert not list(shards.glob("._tmp_*"))
        assert len(list(shards.glob("*.zarr"))) == len(list(shards.glob("*.commit.json")))
    if action.startswith("owner-"):
        assert contents.count("SharedEvaluatorOwnerDied: collect worker") >= 1
        assert "unsealed collect can resume" in contents
        if action == "owner-inflight":
            assert (gen / "procs/00/shards/shard_00000.commit.json").is_file()
            assert "disconnected\n" in contents
        else:
            assert contents.count("SharedEvaluatorOwnerDied: collect worker") == 2
    elif action == "driver-term":
        assert driver.returncode == 143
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
    assert _segments() == before


def test_run_config_defaults_migrate_and_shared_is_pinned(tmp_path: Path) -> None:
    _openings(tmp_path)
    config = tmp_path / "model.json"
    config.write_text(json.dumps(TINY_ARCH))
    argv = ["run", "--run-dir", str(tmp_path / "run"), "--openings-dir", str(tmp_path), "--random-init",
            "--model-config", str(config), "--generations", "0"]
    assert simple_rl_loop.main(argv) == 0
    pinned = tmp_path / "run/run_config.json"
    value = json.loads(pinned.read_text())
    assert value["settings"].pop("collect_evaluator") == "per-process"
    pinned.write_text(json.dumps(value))
    assert simple_rl_loop.main(argv) == 0
    assert "collect_evaluator" not in json.loads(pinned.read_text())["settings"]
    with pytest.raises(SystemExit, match="collect_evaluator"):
        simple_rl_loop.main([*argv, "--collect-evaluator", "shared"])
    assert simple_rl_loop.main([*argv, "--collect-evaluator", "shared", "--allow-config-change"]) == 0
    assert json.loads(pinned.read_text())["settings"]["collect_evaluator"] == "shared"
    assert simple_rl_loop.main(argv) == 0
    with pytest.raises(SystemExit, match="collect_evaluator"):
        simple_rl_loop.main([*argv, "--collect-evaluator", "per-process"])
    value = json.loads(pinned.read_text())
    for key in ("collect_coalesce_rows", "collect_coalesce_wait_ms"):
        value["settings"].pop(key)
    pinned.write_text(json.dumps(value))
    assert simple_rl_loop.main(argv) == 0
    with pytest.raises(SystemExit, match="collect_coalesce_rows"):
        simple_rl_loop.main([*argv, "--collect-coalesce-rows", "auto"])
    assert simple_rl_loop.main([*argv, "--collect-coalesce-rows", "auto", "--collect-coalesce-wait-ms", "2",
                                "--allow-config-change"]) == 0
    assert json.loads(pinned.read_text())["settings"]["collect_coalesce_rows"] == -1
    assert simple_rl_loop.main(argv) == 0
    with pytest.raises(SystemExit, match="collect_coalesce_wait_ms"):
        simple_rl_loop.main([*argv, "--collect-coalesce-wait-ms", "0"])


@pytest.mark.parametrize("mode", ["per-process", "shared"])
def test_standalone_collect_leaves_an_unpinned_run_unpinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    _openings(tmp_path)
    model = tmp_path / "model.json"
    model.write_text(json.dumps(TINY_ARCH))
    run = tmp_path / "run"
    monkeypatch.setattr(collect, "_open_stockfish", quiet_stockfish)
    assert simple_rl_loop.main([
        "collect", "--generation", "1", "--run-dir", str(run), "--openings-dir", str(tmp_path),
        "--random-init", "--model-config", str(model), "--device", "cpu", "--games", "1", "--concurrency", "1",
        "--sims", "8", "--max-plies", "14", "--book-mix", "1.0", "--collect-evaluator", mode,
    ]) == 0
    assert (run / "gen_0001/collect/manifest.json").is_file()
    assert not (run / "run_config.json").exists()


@pytest.mark.parametrize("device", ["/dev/dxg", "/dev/nvidiactl"])
def test_shared_worker_gpu_fd_refuses_to_publish_completion(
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


if __name__ == "__main__":
    _run_driver(Path(sys.argv[1]))
