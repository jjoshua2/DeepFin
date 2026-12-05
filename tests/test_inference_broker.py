from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch

from chess_anti_engine.broker_hang import HANG_ABORT_EXIT_CODE, BrokerHangWatchdog
from chess_anti_engine.inference import (
    _MAX_CONSECUTIVE_BATCH_FAILURES,
    _MODE_DENSE_BF16,
    _MODE_LEGAL_BF16,
    _STATE_IDLE,
    _STATE_REQUEST,
    _STATE_RESPONSE,
    _STATE_SHUTDOWN,
    LocalModelEvaluator,
    SlotBroker,
    SlotInferenceClient,
    _idle_backoff,
    _InferenceSlot,
    _SlotLayout,
)
from chess_anti_engine.model import ModelConfig, build_model
from chess_anti_engine.utils import sha256_file as _sha256_file

# #1794: close the engine objects each test builds (tests/_thread_owners.py).
pytestmark = pytest.mark.usefixtures("close_thread_owners")


def _install_loaded_model(broker: SlotBroker, model: torch.nn.Module) -> None:
    """Represent an already-loaded publication without waiting for a missing manifest."""
    broker._model = model
    broker._model_sha = "test"
    # Exercise _ensure_model's ordinary unchanged-publication path. These
    # transport tests provide the model directly; load/reload tests use files.
    (broker.publish_dir / "manifest.json").write_text(
        json.dumps({"model": {"sha256": "test"}}), encoding="utf-8",
    )


def test_slot_inference_client_sends_dense_bf16_bits() -> None:
    slot_name = f"cae-bf16-{uuid.uuid4().hex}"
    layout = _SlotLayout.compute(8)
    shm = SharedMemory(name=slot_name, create=True, size=layout.total_bytes)
    # Stand-in brokers must stamp the segment header the real broker stamps, or
    # the client refuses to attach (audit I2).
    _InferenceSlot(shm, layout, owns=False).write_protocol_header()
    done = threading.Event()
    x = np.arange(2 * 146 * 8 * 8, dtype=np.uint16).reshape(2, 146, 8, 8)

    def _serve_once() -> None:
        try:
            slot = _InferenceSlot(shm, layout, owns=False)
            slot.state = 0
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if int(slot.state) == _STATE_REQUEST:
                    assert slot.request_mode == _MODE_DENSE_BF16
                    assert slot.batch_size == 2
                    assert np.array_equal(slot.input_bf16_bits[:2], x)
                    slot.policy[:2].fill(3.0)
                    slot.wdl[:2].fill(4.0)
                    slot.state = _STATE_RESPONSE
                    done.set()
                    return
                time.sleep(0.001)
        finally:
            shm.close()

    t = threading.Thread(target=_serve_once, daemon=True)
    t.start()
    client = SlotInferenceClient(slot_name=slot_name, max_batch=8, request_timeout_s=1.0)
    try:
        pol, wdl = client.evaluate_encoded(x)
    finally:
        client.close()
        t.join(timeout=1.0)
        shm.unlink()

    assert done.is_set()
    assert np.allclose(pol, 3.0)
    assert np.allclose(wdl, 4.0)


def test_slot_inference_client_sends_compact_legal_bf16_request() -> None:
    slot_name = f"cae-legal-bf16-{uuid.uuid4().hex}"
    layout = _SlotLayout.compute(8)
    shm = SharedMemory(name=slot_name, create=True, size=layout.total_bytes)
    # Stand-in brokers must stamp the segment header the real broker stamps, or
    # the client refuses to attach (audit I2).
    _InferenceSlot(shm, layout, owns=False).write_protocol_header()
    done = threading.Event()
    x = np.arange(2 * 146 * 8 * 8, dtype=np.uint16).reshape(2, 146, 8, 8)
    legal_counts = np.array([2, 1], dtype=np.int32)
    legal_flat = np.array([0, 5, 4671], dtype=np.int32)
    compact_bits = np.array([11, 22, 33], dtype=np.uint16)

    def _serve_once() -> None:
        try:
            slot = _InferenceSlot(shm, layout, owns=False)
            slot.state = 0
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if int(slot.state) == _STATE_REQUEST:
                    assert slot.request_mode == _MODE_LEGAL_BF16
                    assert slot.batch_size == 2
                    assert np.array_equal(slot.input_bf16_bits[:2], x)
                    assert int(slot.policy_i32[0]) == int(legal_flat.shape[0])
                    assert np.array_equal(slot.policy_i32[1:3], legal_counts)
                    assert np.array_equal(slot.policy_i32[3:6], legal_flat)
                    slot.policy_u16[:3] = compact_bits
                    slot.wdl[:2].fill(7.0)
                    slot.state = _STATE_RESPONSE
                    done.set()
                    return
                time.sleep(0.001)
        finally:
            shm.close()

    t = threading.Thread(target=_serve_once, daemon=True)
    t.start()
    client = SlotInferenceClient(slot_name=slot_name, max_batch=8, request_timeout_s=1.0)
    try:
        pol, wdl = client.evaluate_legal_bf16(x, legal_flat, legal_counts)
    finally:
        client.close()
        t.join(timeout=1.0)
        shm.unlink()

    assert done.is_set()
    assert np.array_equal(pol, compact_bits)
    assert np.allclose(wdl, 7.0)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
])
def test_slot_broker_returns_compact_legal_bf16_logits(
    tmp_path: Path, device: str,
) -> None:
    class _TinyPolicy(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            bsz = x.shape[0]
            row = (
                torch.arange(bsz, dtype=torch.float32, device=x.device).unsqueeze(1)
                * 10000.0
            )
            return {
                "policy": row + torch.arange(
                    4672, dtype=torch.float32, device=x.device,
                ).unsqueeze(0),
                "wdl": torch.arange(
                    bsz * 3, dtype=torch.float32, device=x.device,
                ).reshape(bsz, 3),
            }

    publish_dir = tmp_path / "publish"
    publish_dir.mkdir(parents=True, exist_ok=True)
    broker = SlotBroker(
        publish_dir=publish_dir,
        num_slots=1,
        max_batch_per_slot=8,
        device=device,
        compile_inference=False,
        batch_wait_ms=0.0,
        slot_prefix=f"cae-legal-broker-{uuid.uuid4().hex}",
    )
    try:
        _install_loaded_model(broker, _TinyPolicy().to(device).eval())
        slot = broker._slots[0]
        x = np.zeros((2, 146, 8, 8), dtype=np.uint16)
        legal_counts = np.array([2, 2], dtype=np.int32)
        legal_flat = np.array([0, 5, 7, 4671], dtype=np.int32)
        slot.input_bf16_bits[:2] = x
        slot.policy_i32[0] = int(legal_flat.shape[0])
        slot.policy_i32[1:3] = legal_counts
        slot.policy_i32[3:7] = legal_flat
        slot.batch_size = 2
        slot.request_mode = _MODE_LEGAL_BF16
        slot.state = _STATE_REQUEST

        broker._process_batch([slot])

        expected = torch.tensor([0.0, 5.0, 10007.0, 14671.0]).to(torch.bfloat16).view(torch.uint16).numpy()
        assert slot.state == _STATE_RESPONSE
        assert slot.request_mode == 0
        assert np.array_equal(slot.policy_u16[:4], expected)
        assert np.allclose(slot.wdl[:2], [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    finally:
        broker.shutdown()


def test_slot_broker_uses_model_legal_policy_forward(tmp_path: Path) -> None:
    class _TinyLegalPolicy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.called_legal = False

        def forward(self, _x: torch.Tensor):
            raise AssertionError("dense policy forward should not be used")

        def forward_legal_policy(
            self,
            x: torch.Tensor,
            legal_flat: torch.Tensor,
            legal_counts: torch.Tensor,
        ):
            del legal_counts
            self.called_legal = True
            bsz = x.shape[0]
            return {
                "policy_own": legal_flat.to(torch.float32) + 100.0,
                "wdl": torch.arange(bsz * 3, dtype=torch.float32).reshape(bsz, 3),
            }

    publish_dir = tmp_path / "publish"
    publish_dir.mkdir(parents=True, exist_ok=True)
    broker = SlotBroker(
        publish_dir=publish_dir,
        num_slots=1,
        max_batch_per_slot=8,
        device="cpu",
        compile_inference=False,
        batch_wait_ms=0.0,
        slot_prefix=f"cae-legal-forward-{uuid.uuid4().hex}",
    )
    try:
        model = _TinyLegalPolicy().eval()
        _install_loaded_model(broker, model)
        slot = broker._slots[0]
        legal_counts = np.array([2, 2], dtype=np.int32)
        legal_flat = np.array([0, 5, 7, 4671], dtype=np.int32)
        slot.input_bf16_bits[:2] = np.zeros((2, 146, 8, 8), dtype=np.uint16)
        slot.policy_i32[0] = int(legal_flat.shape[0])
        slot.policy_i32[1:3] = legal_counts
        slot.policy_i32[3:7] = legal_flat
        slot.batch_size = 2
        slot.request_mode = _MODE_LEGAL_BF16
        slot.state = _STATE_REQUEST

        broker._process_batch([slot])

        expected = torch.tensor([100.0, 105.0, 107.0, 4771.0]).to(torch.bfloat16).view(torch.uint16).numpy()
        assert model.called_legal
        assert slot.state == _STATE_RESPONSE
        assert np.array_equal(slot.policy_u16[:4], expected)
        assert np.allclose(slot.wdl[:2], [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    finally:
        broker.shutdown()


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
])
def test_slot_broker_uses_padded_legal_rows_forward(
    tmp_path: Path, device: str,
) -> None:
    class _TinyLegalRowsPolicy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen_legal_shape: tuple[int, int] | None = None

        def forward(self, _x: torch.Tensor):
            raise AssertionError("dense policy forward should not be used")

        def forward_legal_policy_rows(
            self,
            x: torch.Tensor,
            legal_flat: torch.Tensor,
            legal_rows: torch.Tensor,
        ):
            self.seen_legal_shape = (int(legal_flat.shape[0]), int(legal_rows.shape[0]))
            bsz = x.shape[0]
            return {
                "policy_own": legal_flat.to(torch.float32) + legal_rows.to(torch.float32) * 10000.0,
                "wdl": torch.arange(
                    bsz * 3, dtype=torch.float32, device=x.device,
                ).reshape(bsz, 3),
            }

    publish_dir = tmp_path / "publish"
    publish_dir.mkdir(parents=True, exist_ok=True)
    broker = SlotBroker(
        publish_dir=publish_dir,
        num_slots=1,
        max_batch_per_slot=256,
        device=device,
        compile_inference=True,
        batch_wait_ms=0.0,
        slot_prefix=f"cae-legal-rows-{uuid.uuid4().hex}",
    )
    try:
        model = _TinyLegalRowsPolicy().to(device).eval()
        _install_loaded_model(broker, model)
        slot = broker._slots[0]
        legal_counts = np.array([2, 2], dtype=np.int32)
        legal_flat = np.array([0, 5, 7, 4671], dtype=np.int32)
        slot.input_bf16_bits[:2] = np.zeros((2, 146, 8, 8), dtype=np.uint16)
        slot.policy_i32[0] = int(legal_flat.shape[0])
        slot.policy_i32[1:3] = legal_counts
        slot.policy_i32[3:7] = legal_flat
        slot.batch_size = 2
        slot.request_mode = _MODE_LEGAL_BF16
        slot.state = _STATE_REQUEST

        broker._process_batch([slot])

        expected = torch.tensor([0.0, 5.0, 10007.0, 14671.0]).to(torch.bfloat16).view(torch.uint16).numpy()
        assert model.seen_legal_shape == (32768, 32768)
        assert slot.state == _STATE_RESPONSE
        assert np.array_equal(slot.policy_u16[:4], expected)
        assert np.allclose(slot.wdl[:2], [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
    finally:
        broker.shutdown()


def test_slot_inference_broker_roundtrip(tmp_path: Path) -> None:
    """Test that the slot-based broker produces the same results as local eval."""
    publish_dir = tmp_path / "publish"
    publish_dir.mkdir(parents=True, exist_ok=True)
    model_path = publish_dir / "latest_model.pt"

    model_cfg = ModelConfig(
        kind="tiny",
        input_extra_features="v1",
        embed_dim=64,
        num_layers=1,
        num_heads=4,
        ffn_mult=2,
        use_smolgen=False,
        use_nla=False,
    )
    model = build_model(model_cfg).eval()
    torch.save({"model": model.state_dict()}, model_path)
    manifest = {
        "model": {
            "sha256": _sha256_file(model_path),
            "filename": "latest_model.pt",
        },
        "model_config": {
            "kind": model_cfg.kind,
            "embed_dim": model_cfg.embed_dim,
            "num_layers": model_cfg.num_layers,
            "num_heads": model_cfg.num_heads,
            "ffn_mult": model_cfg.ffn_mult,
            "use_smolgen": model_cfg.use_smolgen,
            "use_nla": model_cfg.use_nla,
            "use_qk_rmsnorm": model_cfg.use_qk_rmsnorm,
            "gradient_checkpointing": False,
        },
    }
    (publish_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    slot_prefix = "cae-test-slot"
    max_batch = 64

    proc = subprocess.Popen(  # long-lived broker subprocess, explicit terminate in finally
        [
            sys.executable,
            "-m",
            "chess_anti_engine.inference",
            "--publish-dir",
            str(publish_dir),
            "--slot-prefix",
            slot_prefix,
            "--num-slots",
            "1",
            "--max-batch-per-slot",
            str(max_batch),
            "--device",
            "cpu",
            "--batch-wait-ms",
            "1.0",
        ]
    )
    try:
        # Wait for broker to start and create shared memory slots
        from multiprocessing.shared_memory import SharedMemory
        slot_name = f"{slot_prefix}-0"
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"broker exited early with code {proc.returncode}")
            try:
                probe = SharedMemory(name=slot_name, create=False)
                probe.close()
                break
            except FileNotFoundError:
                time.sleep(0.1)
        else:
            raise RuntimeError("broker did not create shared memory in time")

        x = np.random.default_rng(0).normal(size=(3, 146, 8, 8)).astype(np.float32)
        local_pol, local_wdl = LocalModelEvaluator(model, device="cpu").evaluate_encoded(x)

        client = SlotInferenceClient(slot_name=slot_name, max_batch=max_batch)
        try:
            remote_pol, remote_wdl = client.evaluate_encoded(x)
        finally:
            client.close()

        assert np.allclose(remote_pol, local_pol, atol=1e-6)
        assert np.allclose(remote_wdl, local_wdl, atol=1e-6)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except Exception:
            proc.kill()


def test_slot_inference_client_times_out_if_broker_never_responds() -> None:
    slot_name = f"cae-timeout-{uuid.uuid4().hex}"
    _timeout_layout = _SlotLayout.compute(64)
    shm = SharedMemory(name=slot_name, create=True, size=_timeout_layout.total_bytes)
    try:
        slot = _InferenceSlot(shm, _timeout_layout, owns=False)
        slot.write_protocol_header()
        slot.state = _STATE_REQUEST
        client = SlotInferenceClient(slot_name=slot_name, max_batch=64, request_timeout_s=0.01)
        try:
            x = np.zeros((1, 146, 8, 8), dtype=np.float32)
            with pytest.raises(TimeoutError):
                client.evaluate_encoded(x)
        finally:
            client.close()
    finally:
        shm.close()
        shm.unlink()


def test_slot_inference_client_serializes_threaded_requests() -> None:
    client = SlotInferenceClient(
        slot_name=f"cae-lock-{uuid.uuid4().hex}",
        max_batch=8,
        request_timeout_s=0.1,
    )
    active = 0
    max_active = 0
    calls = 0
    guard = threading.Lock()

    def _fake_eval(
        x: np.ndarray, live_rows: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del live_rows  # interface conformance for SlotInferenceClient._evaluate_encoded_locked
        nonlocal active, max_active, calls
        with guard:
            active += 1
            calls += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with guard:
            active -= 1
        return (
            np.zeros((x.shape[0], 4672), dtype=np.float32),
            np.zeros((x.shape[0], 3), dtype=np.float32),
        )

    client._evaluate_encoded_locked = _fake_eval

    x = np.zeros((1, 146, 8, 8), dtype=np.float32)
    threads = [threading.Thread(target=client.evaluate_encoded, args=(x,)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=1.0)

    assert calls == len(threads)
    assert max_active == 1


def test_multi_slot_acquire_times_out_when_all_slots_held() -> None:
    """Unbounded acquire would hang a worker forever if slots leak / stall."""
    from chess_anti_engine.inference import MultiSlotInferenceClient

    client = MultiSlotInferenceClient(
        slot_names=[f"cae-acq-{uuid.uuid4().hex}-{i}" for i in range(2)],
        max_batch=8,
        request_timeout_s=0.05,
    )
    # Drain both free slots so the next acquire blocks on the empty queue.
    held = [client._available_clients.get(timeout=0.1) for _ in range(2)]
    assert len(held) == 2
    t0 = time.perf_counter()
    with pytest.raises(TimeoutError, match="slot acquire timed out"):
        client._acquire_client()
    elapsed = time.perf_counter() - t0
    # 2x request_timeout_s budget (~0.1s); leave headroom for CI load.
    assert 0.05 <= elapsed < 0.5
    # A timed-out acquire must not leak a slot: inflight stays 0 and the pool
    # is intact, so a transient all-held stall does not become permanent
    # capacity loss.
    assert client._inflight == 0
    # Return one slot and confirm acquisition recovers cleanly.
    client._available_clients.put(held.pop())
    idx, slot_client, wait_s = client._acquire_client()
    assert slot_client is not None
    assert client._inflight == 1
    client._release_client(
        idx, slot_client, positions=0, legal=False, wait_s=wait_s, roundtrip_s=0.0,
    )
    assert client._inflight == 0
    # Restore so close() is clean.
    for item in held:
        client._available_clients.put(item)
    client.close()


def test_multi_slot_inference_client_fans_out_requests() -> None:
    from chess_anti_engine.inference import MultiSlotInferenceClient

    client = MultiSlotInferenceClient(
        slot_names=[f"cae-multi-{uuid.uuid4().hex}-{i}" for i in range(3)],
        max_batch=8,
        request_timeout_s=0.1,
    )
    calls: list[int] = []

    for idx, slot_client in enumerate(client._clients):
        def _fake_eval(
            x: np.ndarray,
            relations: np.ndarray | None = None,
            *,
            live_rows: int | None = None,
            _idx: int = idx,
        ) -> tuple[np.ndarray, np.ndarray]:
            del relations, live_rows  # interface conformance for SlotInferenceClient.evaluate_encoded
            calls.append(_idx)
            return (
                np.zeros((x.shape[0], 4672), dtype=np.float32),
                np.zeros((x.shape[0], 3), dtype=np.float32),
            )

        slot_client.evaluate_encoded = _fake_eval

    x = np.zeros((1, 146, 8, 8), dtype=np.float32)
    for _ in range(5):
        client.evaluate_encoded(x)

    assert calls == [0, 1, 2, 0, 1]
    assert client.stats["lifetime_requests"] == 5
    assert client.stats["lifetime_positions"] == 5
    assert client.stats["slot_requests"] == [2, 2, 1]


def test_multi_slot_inference_client_uses_first_free_slot() -> None:
    from chess_anti_engine.inference import MultiSlotInferenceClient

    client = MultiSlotInferenceClient(
        slot_names=[f"cae-free-{uuid.uuid4().hex}-{i}" for i in range(2)],
        max_batch=8,
        request_timeout_s=1.0,
    )
    calls: list[int] = []
    calls_lock = threading.Lock()
    slow_started = threading.Event()
    release_slow = threading.Event()

    def _record(idx: int) -> None:
        with calls_lock:
            calls.append(idx)

    def _slow_eval(
        x: np.ndarray,
        relations: np.ndarray | None = None,
        *,
        live_rows: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del relations, live_rows  # interface conformance for SlotInferenceClient.evaluate_encoded
        _record(0)
        slow_started.set()
        assert release_slow.wait(timeout=1.0)
        return (
            np.zeros((x.shape[0], 4672), dtype=np.float32),
            np.zeros((x.shape[0], 3), dtype=np.float32),
        )

    def _fast_eval(
        x: np.ndarray,
        relations: np.ndarray | None = None,
        *,
        live_rows: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del relations, live_rows  # interface conformance for SlotInferenceClient.evaluate_encoded
        _record(1)
        return (
            np.zeros((x.shape[0], 4672), dtype=np.float32),
            np.zeros((x.shape[0], 3), dtype=np.float32),
        )

    client._clients[0].evaluate_encoded = _slow_eval
    client._clients[1].evaluate_encoded = _fast_eval

    x = np.zeros((1, 146, 8, 8), dtype=np.float32)
    slow_thread = threading.Thread(target=client.evaluate_encoded, args=(x,))
    slow_thread.start()
    assert slow_started.wait(timeout=1.0)

    client.evaluate_encoded(x)
    client.evaluate_encoded(x)
    release_slow.set()
    slow_thread.join(timeout=1.0)

    assert calls == [0, 1, 1]
    assert client.stats["lifetime_requests"] == 3
    assert client.stats["lifetime_positions"] == 3
    assert client.stats["slot_requests"] == [1, 2]
    assert client.stats["max_inflight"] == 2


def test_slot_inference_client_waits_for_slot_creation() -> None:
    slot_name = f"cae-late-{uuid.uuid4().hex}"
    layout = None
    done = threading.Event()

    def _serve_once() -> None:
        nonlocal layout
        time.sleep(0.05)
        shm = SharedMemory(name=slot_name, create=True, size=_SlotLayout.compute(8).total_bytes)
        try:
            layout = _SlotLayout.compute(8)
            slot = _InferenceSlot(shm, layout, owns=False)
            slot.write_protocol_header()
            slot.state = 0
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if int(slot.state) == 1:
                    bsz = slot.batch_size
                    slot.policy[:bsz].fill(3.0)
                    slot.wdl[:bsz].fill(4.0)
                    slot.state = 2
                    done.set()
                    return
                time.sleep(0.001)
        finally:
            shm.close()
            shm.unlink()

    t = threading.Thread(target=_serve_once, daemon=True)
    t.start()
    client = SlotInferenceClient(slot_name=slot_name, max_batch=8, request_timeout_s=1.0)
    try:
        pol, wdl = client.evaluate_encoded(np.zeros((2, 146, 8, 8), dtype=np.float32))
    finally:
        client.close()
    t.join(timeout=1.0)
    assert done.is_set()
    assert np.allclose(pol, 3.0)
    assert np.allclose(wdl, 4.0)


def test_slot_inference_client_reconnects_after_slot_recreation() -> None:
    slot_name = f"cae-reconnect-{uuid.uuid4().hex}"
    layout = _SlotLayout.compute(8)
    old_shm = SharedMemory(name=slot_name, create=True, size=layout.total_bytes)
    old_slot = _InferenceSlot(old_shm, layout, owns=False)
    old_slot.write_protocol_header()
    old_slot.state = 0
    old_slot.batch_size = 0

    restarted = threading.Event()
    served = threading.Event()

    def _restart_and_serve() -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if int(old_slot.state) == 1:
                old_slot.state = _STATE_SHUTDOWN
                old_shm.close()
                old_shm.unlink()
                new_shm = SharedMemory(name=slot_name, create=True, size=layout.total_bytes)
                try:
                    new_slot = _InferenceSlot(new_shm, layout, owns=False)
                    new_slot.write_protocol_header()
                    new_slot.state = 0
                    new_slot.batch_size = 0
                    restarted.set()
                    deadline_new = time.monotonic() + 2.0
                    while time.monotonic() < deadline_new:
                        if int(new_slot.state) == 1:
                            bsz = new_slot.batch_size
                            new_slot.policy[:bsz].fill(5.0)
                            new_slot.wdl[:bsz].fill(6.0)
                            new_slot.state = 2
                            served.set()
                            return
                        time.sleep(0.001)
                finally:
                    new_shm.close()
                    new_shm.unlink()
                return
            time.sleep(0.001)

    t = threading.Thread(target=_restart_and_serve, daemon=True)
    t.start()
    client = SlotInferenceClient(slot_name=slot_name, max_batch=8, request_timeout_s=1.0)
    try:
        pol, wdl = client.evaluate_encoded(np.zeros((2, 146, 8, 8), dtype=np.float32))
    finally:
        client.close()
    t.join(timeout=1.0)
    assert restarted.is_set()
    assert served.is_set()
    assert np.allclose(pol, 5.0)
    assert np.allclose(wdl, 6.0)


def test_slot_inference_client_attach_does_not_unlink_broker_slot(tmp_path: Path) -> None:
    broker = SlotBroker(
        publish_dir=tmp_path / "publish",
        num_slots=1,
        max_batch_per_slot=8,
        device="cpu",
        compile_inference=False,
        batch_wait_ms=0.0,
        slot_prefix=f"cae-attach-{uuid.uuid4().hex}",
    )
    try:
        slot_name = broker.slot_names[0]
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import time\n"
                    "from chess_anti_engine.inference import SlotInferenceClient\n"
                    f"client = SlotInferenceClient(slot_name={slot_name!r}, max_batch=8, request_timeout_s=1.0)\n"
                    "try:\n"
                    "    client._connect(deadline=time.monotonic() + 1.0)\n"
                    "finally:\n"
                    "    client.close()\n"
                ),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert child.returncode == 0, child.stderr

        probe = SharedMemory(name=slot_name, create=False)
        probe.close()
    finally:
        broker.shutdown()


# REMOVED 2026-07-25: test_slot_broker_zeroes_outputs_when_model_unavailable.
#
# It asserted that a model-less broker answers with an all-zero policy+WDL and
# marks the slot _STATE_RESPONSE. That pinned a bug rather than a decision: it
# carried no docstring or rationale and simply restated the implementation,
# while _release_slots_for_retry's docstring — 30 lines from the code it was
# pinning — spells out that a fabricated all-zero policy is precisely what must
# never happen, because clients feed selfplay and the zeros get recorded as
# training data instead of raising. The reasoned side won.
#
# The scenario is now covered, with that rationale written down, by
# tests/test_broker_no_zero_fill.py.


def test_local_model_evaluator_respects_amp_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, bool, str]] = []

    class _TinyModel(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            b = x.shape[0]
            return {
                "policy": torch.zeros((b, 4672), dtype=torch.float32, device=x.device),
                "wdl": torch.zeros((b, 3), dtype=torch.float32, device=x.device),
            }

    class _AutocastRecorder:
        def __init__(self, *, device: str, enabled: bool = True, dtype: str = "auto"):
            calls.append((str(device), bool(enabled), str(dtype)))

        def __enter__(self):
            return None

        def __exit__(self, _exc_type, _exc, _tb):
            return False

    monkeypatch.setattr("chess_anti_engine.inference.inference_autocast", _AutocastRecorder)

    x = np.zeros((1, 146, 8, 8), dtype=np.float32)
    evaluator = LocalModelEvaluator(_TinyModel().eval(), device="cpu", use_amp=False, amp_dtype="off")
    evaluator.evaluate_encoded(x)

    assert calls == [("cpu", False, "off")]


def test_slot_broker_honors_shutdown_while_idle(tmp_path: Path) -> None:
    publish_dir = tmp_path / "publish"
    publish_dir.mkdir(parents=True, exist_ok=True)
    broker = SlotBroker(
        publish_dir=publish_dir,
        num_slots=1,
        max_batch_per_slot=8,
        device="cpu",
        compile_inference=False,
        batch_wait_ms=0.0,
        slot_prefix=f"cae-shutdown-{uuid.uuid4().hex}",
    )
    try:
        t = threading.Thread(target=broker.serve_forever, daemon=True)
        t.start()
        deadline = time.monotonic() + 1.0
        while broker._slots[0].state != 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        broker._slots[0].state = 255
        t.join(timeout=1.0)
        assert not t.is_alive()
    finally:
        broker.shutdown()


def test_slot_broker_reloads_model_immediately_after_manifest_change(tmp_path: Path) -> None:
    publish_dir = tmp_path / "publish"
    publish_dir.mkdir(parents=True, exist_ok=True)
    model_path = publish_dir / "latest_model.pt"

    model_cfg = ModelConfig(
        kind="tiny",
        input_extra_features="v1",
        embed_dim=64,
        num_layers=1,
        num_heads=4,
        ffn_mult=2,
        use_smolgen=False,
        use_nla=False,
    )

    def _write_model_with_manifest(seed: int) -> str:
        torch.manual_seed(seed)
        model = build_model(model_cfg).eval()
        torch.save({"model": model.state_dict()}, model_path)
        model_sha = _sha256_file(model_path)
        manifest = {
            "model": {
                "sha256": model_sha,
                "filename": "latest_model.pt",
            },
            "model_config": {
                "kind": model_cfg.kind,
                "embed_dim": model_cfg.embed_dim,
                "num_layers": model_cfg.num_layers,
                "num_heads": model_cfg.num_heads,
                "ffn_mult": model_cfg.ffn_mult,
                "use_smolgen": model_cfg.use_smolgen,
                "use_nla": model_cfg.use_nla,
                "use_qk_rmsnorm": model_cfg.use_qk_rmsnorm,
                "gradient_checkpointing": False,
            },
        }
        manifest_path = publish_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        st = manifest_path.stat()
        os.utime(manifest_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1))
        return model_sha

    broker = SlotBroker(
        publish_dir=publish_dir,
        num_slots=1,
        max_batch_per_slot=8,
        device="cpu",
        compile_inference=False,
        batch_wait_ms=0.0,
        slot_prefix=f"cae-reload-{uuid.uuid4().hex}",
    )
    try:
        first_sha = _write_model_with_manifest(seed=0)
        broker._ensure_model()
        assert broker._model_sha == first_sha

        second_sha = _write_model_with_manifest(seed=1)
        broker._ensure_model()
        assert broker._model_sha == second_sha
    finally:
        broker.shutdown()


class _GatherFakeSlot:
    """State-only stand-in for _InferenceSlot in gather-window tests."""

    def __init__(self, state: int) -> None:
        self.state = state


def _bare_gather_broker(*, batch_wait_ms: float, adaptive_idle_ms: float, slots: list) -> SlotBroker:
    broker = object.__new__(SlotBroker)
    broker.batch_wait_ms = float(batch_wait_ms)
    broker.adaptive_idle_ms = float(adaptive_idle_ms)
    broker._slots = slots
    return broker


def test_gather_fixed_window_waits_full_deadline() -> None:
    # One ready slot, one idle: fixed mode holds the batch open for the whole
    # window even though nothing new arrives.
    slots = [_GatherFakeSlot(_STATE_REQUEST), _GatherFakeSlot(0)]
    broker = _bare_gather_broker(batch_wait_ms=30.0, adaptive_idle_ms=0.0, slots=slots)
    ready = [slots[0]]
    t0 = time.monotonic()
    broker._gather_more_within_window(ready)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert elapsed_ms >= 25.0
    assert ready == [slots[0]]


def test_gather_adaptive_dispatches_on_idle() -> None:
    # Adaptive mode: no arrivals, so the gather returns after ~idle_ms instead
    # of holding for the full hard cap.
    slots = [_GatherFakeSlot(_STATE_REQUEST), _GatherFakeSlot(0)]
    broker = _bare_gather_broker(batch_wait_ms=200.0, adaptive_idle_ms=5.0, slots=slots)
    ready = [slots[0]]
    t0 = time.monotonic()
    broker._gather_more_within_window(ready)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert elapsed_ms < 100.0
    assert ready == [slots[0]]


def test_gather_adaptive_arrival_restarts_idle_window() -> None:
    # A slot arriving mid-gather is collected and restarts the idle countdown.
    slots = [_GatherFakeSlot(_STATE_REQUEST), _GatherFakeSlot(0), _GatherFakeSlot(0)]
    broker = _bare_gather_broker(batch_wait_ms=500.0, adaptive_idle_ms=25.0, slots=slots)
    ready = [slots[0]]

    def _arrive_later() -> None:
        time.sleep(0.010)
        slots[1].state = _STATE_REQUEST

    thread = threading.Thread(target=_arrive_later)
    thread.start()
    t0 = time.monotonic()
    broker._gather_more_within_window(ready)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    thread.join()
    assert slots[1] in ready
    # First idle window (25ms) alone would end before the arrival-restarted
    # one (10ms arrival + 25ms fresh idle).
    assert elapsed_ms >= 30.0
    assert elapsed_ms < 400.0


def test_gather_collects_response_slot_recycled_to_request() -> None:
    slots = [_GatherFakeSlot(_STATE_REQUEST), _GatherFakeSlot(_STATE_RESPONSE)]
    broker = _bare_gather_broker(batch_wait_ms=100.0, adaptive_idle_ms=10.0, slots=slots)
    ready = [slots[0]]

    def _consume_and_resubmit() -> None:
        time.sleep(0.003)
        slots[1].state = _STATE_REQUEST

    thread = threading.Thread(target=_consume_and_resubmit)
    thread.start()
    broker._gather_more_within_window(ready)
    thread.join()

    assert slots[1] in ready


def test_gather_adaptive_returns_early_when_all_slots_ready() -> None:
    # Full house: gather returns immediately without waiting out any window.
    slots = [_GatherFakeSlot(_STATE_REQUEST), _GatherFakeSlot(_STATE_REQUEST)]
    broker = _bare_gather_broker(batch_wait_ms=500.0, adaptive_idle_ms=50.0, slots=slots)
    ready = list(slots)
    t0 = time.monotonic()
    broker._gather_more_within_window(ready)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert elapsed_ms < 50.0


def _compact_legal_broker(tmp_path: Path, label: str) -> SlotBroker:
    """A 1-slot CPU broker with a trivial policy model, ready for a batch."""

    class _TinyPolicy(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            bsz = x.shape[0]
            row = (
                torch.arange(bsz, dtype=torch.float32, device=x.device).unsqueeze(1)
                * 10000.0
            )
            return {
                "policy": row + torch.arange(
                    4672, dtype=torch.float32, device=x.device,
                ).unsqueeze(0),
                "wdl": torch.arange(
                    bsz * 3, dtype=torch.float32, device=x.device,
                ).reshape(bsz, 3),
            }

    publish_dir = tmp_path / "publish"
    publish_dir.mkdir(parents=True, exist_ok=True)
    broker = SlotBroker(
        publish_dir=publish_dir,
        num_slots=1,
        max_batch_per_slot=8,
        device="cpu",
        compile_inference=False,
        batch_wait_ms=0.0,
        slot_prefix=f"cae-{label}-{uuid.uuid4().hex}",
    )
    _install_loaded_model(broker, _TinyPolicy().eval())
    return broker


def _submit_compact_legal(slot: _InferenceSlot, counts: list[int], flat: list[int]) -> None:
    bsz = len(counts)
    slot.input_bf16_bits[:bsz] = np.zeros((bsz, 146, 8, 8), dtype=np.uint16)
    slot.policy_i32[0] = len(flat)
    slot.policy_i32[1:1 + bsz] = np.array(counts, dtype=np.int32)
    slot.policy_i32[1 + bsz:1 + bsz + len(flat)] = np.array(flat, dtype=np.int32)
    slot.batch_size = bsz
    slot.request_mode = _MODE_LEGAL_BF16
    slot.state = _STATE_REQUEST


def test_missing_manifest_deadline_preserves_the_loaded_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from chess_anti_engine import inference

    broker = _compact_legal_broker(tmp_path, "missing-manifest")
    model, identity = broker._model, broker._model_sha
    (broker.publish_dir / "manifest.json").unlink()
    # Advance the real loader's deadline without sleeping. A bounded iterator
    # also fails if polling stops respecting the deadline.
    ticks = iter(range(1000))
    try:
        with monkeypatch.context() as patch:
            patch.setattr(inference, "time", SimpleNamespace(
                monotonic=lambda: float(next(ticks)), sleep=lambda _seconds: None,
            ))
            broker._ensure_model()
        assert broker._model is model
        assert broker._model_sha == identity
    finally:
        broker.shutdown()


def test_process_batch_snapshots_metadata_against_a_client_resubmit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client re-submit mid-batch must not corrupt the batch in flight.

    After a request timeout the worker resets its client and re-submits into the
    same named slot while the broker is still mid-batch on the previous request.
    The broker used to hold numpy VIEWS onto that client-writable shared memory,
    so the validation checked one request while the row-index build below read
    another: counts.sum() stopped matching flat.size, the row index came out
    longer than the column index, and the resulting uncaught ValueError killed
    the broker process and took the whole fleet's inference with it
    (2026-07-24, ~50 minutes of zero selfplay).

    Here np.repeat is the hook for that window -- it is the first read of
    ``counts`` after validation -- so rewriting the slot from inside it
    reproduces the race deterministically.
    """
    broker = _compact_legal_broker(tmp_path, "resubmit")
    try:
        slot = broker._slots[0]
        _submit_compact_legal(slot, counts=[2, 2], flat=[0, 5, 7, 4671])

        real_repeat = np.repeat
        fired: list[bool] = []

        def _repeat_after_a_client_resubmit(a, repeats, *args, **kwargs):
            if not fired:
                fired.append(True)
                # The client gave up waiting and submitted a different, larger
                # position into the same shared-memory slot.
                _submit_compact_legal(
                    slot, counts=[3, 3], flat=[1, 2, 3, 4, 5, 6],
                )
            return real_repeat(a, repeats, *args, **kwargs)

        monkeypatch.setattr(np, "repeat", _repeat_after_a_client_resubmit)

        broker._process_batch([slot])

        assert fired, "the re-submit hook never ran; the test is not exercising the race"
        # The in-flight batch is answered from its own snapshot: 4 legal moves,
        # scored against the original flat indices.
        expected = (
            torch.tensor([0.0, 5.0, 10007.0, 14671.0])
            .to(torch.bfloat16).view(torch.uint16).numpy()
        )
        assert slot.state == _STATE_RESPONSE
        assert np.array_equal(slot.policy_u16[:4], expected)
    finally:
        broker.shutdown()


def test_process_batch_releases_slots_instead_of_dying_on_a_failing_batch(
    tmp_path: Path,
) -> None:
    """A bad batch costs a retry, not the broker process (and not fake data)."""
    broker = _compact_legal_broker(tmp_path, "failbatch")
    try:
        slot = broker._slots[0]
        _submit_compact_legal(slot, counts=[2, 2], flat=[0, 5, 7, 4671])

        def _boom(
            ready: list[_InferenceSlot], *, mode: int, request_ids: list[int],
        ) -> int:
            del ready, mode, request_ids
            raise ValueError("could not broadcast input array")

        broker._process_batch_mode = _boom

        broker._process_batch([slot])

        # IDLE is what the client's own recovery path treats as "slot went
        # away, re-submit". A zero-filled RESPONSE would instead be recorded as
        # training data.
        assert slot.state == _STATE_IDLE
        assert broker._consecutive_batch_failures == 1
    finally:
        broker.shutdown()


def test_process_batch_gives_up_after_persistent_failures(tmp_path: Path) -> None:
    """Persistent failure is a dead context, not a race -- exit, don't livelock."""
    broker = _compact_legal_broker(tmp_path, "persistfail")
    try:
        slot = broker._slots[0]
        _submit_compact_legal(slot, counts=[2, 2], flat=[0, 5, 7, 4671])

        def _boom(
            ready: list[_InferenceSlot], *, mode: int, request_ids: list[int],
        ) -> int:
            del ready, mode, request_ids
            raise ValueError("dead cuda context")

        broker._process_batch_mode = _boom
        broker._consecutive_batch_failures = _MAX_CONSECUTIVE_BATCH_FAILURES - 1

        with pytest.raises(ValueError, match="dead cuda context"):
            broker._process_batch([slot])
    finally:
        broker.shutdown()


def test_process_batch_resets_the_failure_counter_after_a_good_batch(
    tmp_path: Path,
) -> None:
    """Otherwise scattered races would eventually add up to a spurious exit."""
    broker = _compact_legal_broker(tmp_path, "resetcount")
    try:
        slot = broker._slots[0]
        _submit_compact_legal(slot, counts=[2, 2], flat=[0, 5, 7, 4671])
        broker._consecutive_batch_failures = _MAX_CONSECUTIVE_BATCH_FAILURES - 1

        broker._process_batch([slot])

        assert slot.state == _STATE_RESPONSE
        assert broker._consecutive_batch_failures == 0
    finally:
        broker.shutdown()


# ---------------------------------------------------------------------------
# Hang-watchdog coverage over model load (audit I3) and the idle poll ladder
# (audit I6). Both are broker-loop properties, so they live here rather than in
# the torch-free tests/test_broker_hang.py.
# ---------------------------------------------------------------------------


def test_a_hang_inside_ensure_model_now_trips_the_watchdog(tmp_path: Path) -> None:
    """_ensure_model used to run entirely outside the instrumented window.

    torch.load, .to(device), the AOT load_constants loop and torch.compile all
    happen in there, and they are the CUDA calls most likely to block forever on
    a cold boot into a wedged WSL2-dxg bridge -- the exact scenario
    broker_hang.py's docstring names. The watchdog started only after all of it
    and was inert until the first SUCCESSFUL forward, so it could never fire.
    """
    broker = _compact_legal_broker(tmp_path, "hangload")
    exits: list[int] = []
    try:
        wd = BrokerHangWatchdog(
            threshold_s=0.05,
            boot_threshold_s=0.05,
            poll_interval_s=0.01,
            exit_fn=exits.append,
        )
        broker._hang_watchdog = wd
        wd.start()

        wedged = threading.Event()

        def _wedged_ensure_model() -> None:
            wedged.set()
            time.sleep(2.0)  # a wedged CUDA call: no exception, no return

        broker._ensure_model = _wedged_ensure_model  # type: ignore[method-assign]
        slot = broker._slots[0]
        _submit_compact_legal(slot, counts=[2, 2], flat=[0, 5, 7, 4671])

        t = threading.Thread(
            target=lambda: broker._process_batch([slot]), daemon=True,
        )
        t.start()
        assert wedged.wait(timeout=2.0)

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not exits:
            time.sleep(0.02)
        assert exits == [HANG_ABORT_EXIT_CODE], (
            "a hang inside _ensure_model must reach the watchdog"
        )
        assert not wd.armed, "a model load completing does not prove the context is alive"
        wd.stop()
        t.join(timeout=3.0)
    finally:
        broker.shutdown()


def test_idle_backoff_ladder_keeps_the_loaded_path_hot() -> None:
    """Rung 0 must be the pre-fix behaviour verbatim (audit I6).

    The gather-window batching regime is load-bearing, so the fix may only
    change what happens once the whole fleet has gone quiet.
    """
    assert _idle_backoff(0.0) == (200, 0.00002)
    assert _idle_backoff(0.004) == (200, 0.00002)
    # Deeper rungs sleep longer and poll less, and are monotone in both.
    prev_polls, prev_sleep = _idle_backoff(0.0)
    for idle_s in (0.006, 0.06, 0.6, 60.0):
        polls, sleep_s = _idle_backoff(idle_s)
        assert sleep_s >= prev_sleep
        assert polls <= prev_polls
        prev_polls, prev_sleep = polls, sleep_s
    assert _idle_backoff(1e9)[1] <= 0.01, "idle sleep must stay bounded"


def test_wait_for_ready_slots_returns_immediately_and_resets_the_ladder(
    tmp_path: Path,
) -> None:
    """A request arriving after a drought must not pay the deep-rung sleep."""
    broker = _compact_legal_broker(tmp_path, "idlereset")
    try:
        # Simulate a long drought, then an arrival.
        broker._idle_since = time.monotonic() - 60.0
        assert _idle_backoff(60.0)[1] > 0.00002  # we really are deep in the ladder
        slot = broker._slots[0]
        slot.state = _STATE_REQUEST

        t0 = time.perf_counter()
        assert broker._wait_for_ready_slots() is True
        assert time.perf_counter() - t0 < 0.05
        assert broker._idle_since is None, "an arrival must reset the ladder to rung 0"

        slot.state = _STATE_IDLE
        assert broker._wait_for_ready_slots() is False
        assert broker._idle_since is not None
    finally:
        broker.shutdown()


def test_broker_keeps_the_watchdog_token_across_a_forward(tmp_path: Path) -> None:
    """The PRODUCTION call sites must pass the token, not just the API support it.

    `tests/test_broker_hang.py::test_oldest_inflight_is_actually_the_oldest`
    passes tokens explicitly, so it pins the watchdog API and says nothing about
    the broker. With the token dropped, `mark_forward_done` falls back to
    popping the OLDEST forward -- a completing newer batch deletes a wedged
    older one's start time and the critical log names the wrong batch. Serial
    today; this is the trap audit I3-H2 describes, pinned at the caller.
    """
    broker = _compact_legal_broker(tmp_path, "hangtoken")
    try:
        starts: list[int] = []
        dones: list[int | None] = []
        real = broker._hang_watchdog

        class _RecordingWatchdog:
            def mark_forward_start(self, batch_size: int) -> int:
                token = real.mark_forward_start(batch_size)
                starts.append(token)
                return token

            def mark_forward_done(self, *, success: bool = True, token: int | None = None) -> None:
                dones.append(token)
                real.mark_forward_done(success=success, token=token)

            def stage(self, label: str):
                return real.stage(label)

            def __getattr__(self, name: str):
                return getattr(real, name)

        # Duck-typed on purpose (see the __getattr__ passthrough): the point is
        # to observe the token, not to be a BrokerHangWatchdog.
        broker._hang_watchdog = cast(
            "BrokerHangWatchdog", cast("object", _RecordingWatchdog()),
        )
        slot = broker._slots[0]
        _submit_compact_legal(slot, counts=[2, 2], flat=[0, 5, 7, 4671])
        broker._process_batch([slot])

        assert starts, "no forward was marked"
        assert dones == starts, (
            f"mark_forward_done did not receive mark_forward_start's token "
            f"(started {starts}, completed {dones})"
        )
    finally:
        broker.shutdown()
