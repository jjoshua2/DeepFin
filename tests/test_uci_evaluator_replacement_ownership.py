"""Public evaluator replacement retains and retires the exact primary owners.

The helper whose build can fail during a replacement is the UseVL PUCT chunker
(the walker pool, and the coalescing factory kind whose submitter thread this
file also tracked, are deleted, #1786).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import threading
from typing import Any

import pytest
import torch

from chess_anti_engine.async_safety import cleanup_notes, note_cleanup
from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.inference_dispatcher import CUDAOwnerDispatcher
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import CmdSetOption
from chess_anti_engine.uci.search import SearchWorker
from tests import _thread_origin

_thread_origin.install()


class ConstantModel(torch.nn.Module):
    def forward(self, x):
        return {"policy": torch.zeros((x.shape[0], 4672), dtype=torch.float32),
                "wdl": torch.zeros((x.shape[0], 3), dtype=torch.float32)}


@dataclass
class Owner:
    evaluator: Any
    thread: threading.Thread
    close_calls: int = 0
    close_error: BaseException | None = None


def make_owner(monkeypatch):
    evaluator: Any = CUDAOwnerDispatcher(
        DirectGPUEvaluator(ConstantModel(), device="cpu", max_batch=64, n_slots=2))
    owner = Owner(evaluator, evaluator._owner)
    actual_close = evaluator.close

    def close():
        owner.close_calls += 1
        actual_close()
        if owner.close_error is not None:
            raise owner.close_error

    monkeypatch.setattr(evaluator, "close", close)
    return owner


def clean(engine, *owners):
    with contextlib.suppress(BaseException):
        engine.close()
    for owner in owners:
        if owner.thread.is_alive():
            with contextlib.suppress(BaseException):
                owner.evaluator.close()


def fault_allocation(monkeypatch, error, cause):
    """The replacement's chunker build fails (``set_evaluator`` builds it first)."""
    def build(_self):
        raise error from cause

    monkeypatch.setattr(SearchWorker, "_build_pucv", build)


def chunker_worker(evaluator) -> SearchWorker:
    worker = SearchWorker(evaluator, device="cpu")
    worker.set_use_pucv(True, gather=8)
    assert worker._pucv is not None
    return worker


@pytest.mark.parametrize("cleanup", [None, "exception", "interrupt"])
def test_public_replacement_failure_keeps_old_primary_and_retires_new(monkeypatch, cleanup):
    """BUILD, THEN SWAP: a replacement whose helpers fail to build is not adopted.

    The old evaluator and its chunker stay installed and LIVE, the options
    keep describing them, and the replacement (whose ownership passed with the
    call) is closed exactly once. Before, the old pool was closed first and the
    worker kept pointing at it, so every later search failed.
    """
    old = make_owner(monkeypatch)
    new = make_owner(monkeypatch)
    worker = chunker_worker(old.evaluator)
    previous_chunker = worker._pucv
    engine = Engine(worker, rebuild_evaluator=lambda *_a, **_kw: new.evaluator,
                    options=EngineOptions(use_vl=True))
    max_batch_before = engine._options.max_batch
    error = MemoryError("bounded chunker input allocation failure")
    cause = ValueError("original allocation cause")
    note_cleanup(error, "existing cleanup note")
    if cleanup is not None:
        new.close_error = RuntimeError("new cleanup failure") if cleanup == "exception" else KeyboardInterrupt("new cleanup interrupt")
    try:
        with monkeypatch.context() as patcher:
            fault_allocation(patcher, error, cause)
            # `_dispatch`, not `dispatch`: the public entry contains handler
            # failures so the engine survives them (test_uci_never_die.py);
            # this test is about ownership and the exception itself.
            with pytest.raises(MemoryError) as caught:
                engine._dispatch(CmdSetOption(name="MaxBatch", value="64"))
        assert caught.value is error
        assert caught.value.__cause__ is cause
        # Ownership facts, runnable on every Python version:
        assert worker._evaluator is old.evaluator
        assert old.close_calls == 0
        assert old.thread.is_alive()
        assert worker._pucv is previous_chunker
        assert engine._options.max_batch == max_batch_before
        assert new.close_calls == 1
        assert not new.thread.is_alive()
        assert "existing cleanup note" in cleanup_notes(caught.value)
        if cleanup is not None:
            assert any("replacement evaluator close failed" in note for note in cleanup_notes(caught.value))
        engine.close()
        assert old.close_calls == 1
        assert new.close_calls == 1
        assert not old.thread.is_alive()
    finally:
        clean(engine, old, new)


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_public_healthy_replacement_preserves_successful_transfer(monkeypatch, cleanup_fails):
    old = make_owner(monkeypatch)
    new = make_owner(monkeypatch)
    worker = chunker_worker(old.evaluator)
    previous_chunker = worker._pucv
    engine = Engine(worker, rebuild_evaluator=lambda *_a, **_kw: new.evaluator,
                    options=EngineOptions(use_vl=True))
    if cleanup_fails:
        old.close_error = RuntimeError("existing suppressed old cleanup failure")
    try:
        engine.dispatch(CmdSetOption(name="MaxBatch", value="64"))
        assert worker._evaluator is new.evaluator
        assert old.close_calls == 1
        assert not old.thread.is_alive()
        assert new.close_calls == 0
        assert new.thread.is_alive()
        assert worker._pucv is not None
        assert worker._pucv is not previous_chunker
        assert worker._pucv._ev is new.evaluator
        engine.close()
        engine.close()
        assert old.close_calls == 1
        assert new.close_calls == 1
        assert not new.thread.is_alive()
    finally:
        clean(engine, old, new)


@pytest.mark.parametrize("fault", [False, True])
def test_public_same_owner_replacement_does_not_close_borrowed_current_owner(monkeypatch, fault):
    owner = make_owner(monkeypatch)
    worker = chunker_worker(owner.evaluator)
    engine = Engine(worker, rebuild_evaluator=lambda *_a, **_kw: owner.evaluator,
                    options=EngineOptions(use_vl=True))
    error = MemoryError("same-owner chunker allocation failure")
    try:
        with monkeypatch.context() as patcher:
            if fault:
                fault_allocation(patcher, error, ValueError("same-owner cause"))
                # `_dispatch`: the public `dispatch` contains handler failures.
                with pytest.raises(MemoryError) as caught:
                    engine._dispatch(CmdSetOption(name="MaxBatch", value="64"))
                assert caught.value is error
            else:
                engine.dispatch(CmdSetOption(name="MaxBatch", value="64"))
        assert worker._evaluator is owner.evaluator
        assert owner.close_calls == 0
        assert owner.thread.is_alive()
        engine.close()
        engine.close()
        assert owner.close_calls == 1
        assert not owner.thread.is_alive()
    finally:
        clean(engine, owner)