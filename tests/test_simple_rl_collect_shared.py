"""CPU verification of the real spawned collect and its dense evaluator owner."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import closing
from dataclasses import replace
from functools import partial
from multiprocessing import active_children
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from chess_anti_engine.replay import shard as shard_mod
from chess_anti_engine.simple_rl import collect
from chess_anti_engine.simple_rl.common import sha256_tree
from scripts import simple_rl_loop
from scripts.simple_rl_collect_gates import content_digest
from tests.simple_rl_helpers import TINY_ARCH, quiet_stockfish
from tests.test_simple_rl_collect_procs import _alive, _collect, _openings, _settings


def _await(predicate: Any, seconds: float = 12.0) -> None:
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
    return replace(_settings(2, games=6), collect_evaluator=mode, max_plies=14, rows_per_shard=1,
                   full_prob=0.6, fast_sims=3, fast_value_rows=True)


def test_cuda_client_preserves_dense_entry_points_and_request_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from chess_anti_engine.inference import _InferenceSlot, _SlotLayout
    from chess_anti_engine.simple_rl import shared_evaluator as transport

    layout = _SlotLayout.compute(5, channels=1)
    inputs = np.arange(320, dtype=np.float32).reshape(5, 1, 8, 8)
    staging = np.empty_like(inputs)
    event = Mock()
    seen = []
    with closing(SharedMemory(create=True, size=layout.total_bytes)) as shm:
        try:
            slot = _InferenceSlot(shm, layout)

            def evaluate(name: str, batch: int | np.ndarray, *, live_rows: int, copy_out: bool | None = None) -> Any:
                x = staging[:batch] if isinstance(batch, int) else batch
                seen.append((name, x.copy(), live_rows, copy_out))
                pol, wdl = np.zeros_like(slot.policy[:len(x)]), np.zeros_like(slot.wdl[:len(x)])
                if name.endswith("_async"):
                    return torch.from_numpy(pol), torch.from_numpy(wdl), event
                return pol, wdl

            evaluator = SimpleNamespace(get_input_buffer=lambda n: staging[:n], **{
                name: partial(evaluate, name) for name in (
                    "evaluate_encoded", "evaluate_encoded_async", "evaluate_inplace", "evaluate_inplace_async")
            })
            client = transport.SharedCudaEvaluatorClient(slot, Mock(), 5, 2)

            def exchange(message: tuple[int, bool, bool, float]) -> int:
                request_id, asynchronous, inplace, _ = message
                transport._serve_request(evaluator, slot, request_id, asynchronous, inplace, cuda=True)
                return request_id

            monkeypatch.setattr(client, "_exchange", exchange)
            client.evaluate_encoded(inputs[:4], live_rows=3)
            client.evaluate_encoded_async(inputs[1:], live_rows=2)
            client.get_input_buffer(5)[:] = inputs
            client.evaluate_inplace(5, live_rows=4)
            client.get_input_buffer(3)[:] = inputs[:3]
            client.evaluate_inplace_async(3, live_rows=2)
        finally:
            shm.unlink()

    assert [(name, live, copy) for name, _, live, copy in seen] == [
        ("evaluate_encoded", 3, False), ("evaluate_encoded_async", 2, None),
        ("evaluate_inplace", 4, False), ("evaluate_inplace_async", 2, None),
    ]
    for (_, payload, _, _), expected in zip(seen, [inputs[:4], inputs[1:], inputs, inputs[:3]], strict=True):
        np.testing.assert_array_equal(payload, expected)
    assert event.synchronize.call_count == 2


def test_cpu_identity_through_a_real_worker_kill_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    merge = collect._merge_procs
    proc_content: dict[str, list[str]] = {}

    def capture(gen: Path, count: int) -> int:
        proc_content[gen.parents[1].name] = [
            sha256_tree(gen / "procs" / f"{p:02d}" / "shards") for p in range(count)
        ]
        return merge(gen, count)

    monkeypatch.setattr(collect, "_merge_procs", capture)
    before = _segments()
    child_pids = {p.pid for p in active_children()}
    evidence = {}
    for mode in ("per-process", "shared"):
        clean = tmp_path / f"{mode}-clean"
        _configure(monkeypatch, clean)
        stats, gen = _collect(tmp_path, clean.name, 2, _collect_settings(mode))
        assert (stats["games"], stats["collect_procs"], stats["evaluator_mode"]) == (6, 2, "eager_cpu")
        if mode == "shared":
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
        monkeypatch.delenv("TEST_SHARED_FAULT")
        stats, resumed_gen = _collect(tmp_path, resumed.name, 2, _collect_settings(mode))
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


def _run_driver(tmp: Path) -> None:
    import torch

    torch.set_num_threads(1)
    collect._open_stockfish = observed_stockfish
    if os.environ.get("TEST_SHARED_FAULT") == "owner-inflight":
        collect._shared_owner_main = stalled_owner
    _collect(tmp, "run", 2, _collect_settings("shared"))


def stalled_owner(*args: Any) -> None:
    from chess_anti_engine.simple_rl import shared_evaluator

    serve = shared_evaluator._serve_request
    gen = Path(args[0].gen_dir)

    def stall(*request: Any, **kwargs: Any) -> tuple[int, int]:
        if (gen / "procs/00/shards/shard_00000.commit.json").is_file():
            (Path(os.environ["TEST_SHARED_AUDIT"]) / "forwarding").touch()
            time.sleep(15)
        return serve(*request, **kwargs)

    shared_evaluator._serve_request = stall
    collect._shared_owner_main(*args)


def _children(pid: int) -> list[int]:
    path = Path(f"/proc/{pid}/task/{pid}/children")
    return [int(p) for p in path.read_text().split()] if path.exists() else []


@pytest.mark.parametrize("action", ["owner-kill", "owner-inflight", "driver-term", "markers"])
def test_shared_cleanup_and_markers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    _openings(tmp_path)
    audit = tmp_path / "audit"
    _configure(monkeypatch, audit, "owner-inflight" if action == "owner-inflight" else "markers")
    run = tmp_path / "run"
    gen = run / "gen_0001/collect"
    before = _segments()
    with (tmp_path / "driver.log").open("w+") as log, subprocess.Popen(
        [sys.executable, "-m", "tests.test_simple_rl_collect_shared", str(tmp_path)], stdout=log, stderr=log,
    ) as driver:
        try:
            def ready() -> bool:
                if action == "owner-inflight":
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
    else:
        assert "CollectDrained" in contents
        for p in (gen / "procs").iterdir():
            drained = json.loads((p / collect.DRAINED).read_text())
            assert drained["dealt"] == drained["games"] == 2
    (run / "PAUSE").unlink(missing_ok=True)
    (run / "STOP").unlink(missing_ok=True)
    monkeypatch.delenv("TEST_SHARED_FAULT")
    stats, _ = _collect(tmp_path, "run", 2, _collect_settings("shared"))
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


if __name__ == "__main__":
    _run_driver(Path(sys.argv[1]))
