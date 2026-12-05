"""Primary UCI startup ownership uses real dispatchers, workers and idle pools.

The primary is a real `CUDAOwnerDispatcher` (its owner thread is the one the
primary must retire); it was the call coalescer until that was deleted with the
walker pool (#1786).
"""
from __future__ import annotations

from types import SimpleNamespace
import threading

import numpy as np
import pytest

from chess_anti_engine.inference_dispatcher import CUDAOwnerDispatcher
from chess_anti_engine.uci import __main__ as main
from chess_anti_engine.uci import wedge
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.search import SearchWorker


class CpuEvaluator:
    n_slots = 2

    def __init__(self):
        self.close_calls = 0

    def evaluate_encoded(self, xs, relations=None):
        del relations
        return np.zeros((len(xs), 1858), np.float32), np.zeros((len(xs), 3), np.float32)

    def evaluate_inplace_async(self, batch, *, slot=0, relations=None):
        del slot, relations
        return np.zeros((batch, 1858), np.float32), np.zeros((batch, 3), np.float32), None

    def get_input_buffer(self, batch, *, slot=0):
        del slot
        return np.zeros((batch, 112, 8, 8), np.float32)

    def close(self):
        self.close_calls += 1


class CountingDispatcher(CUDAOwnerDispatcher):
    def __init__(self, *, fail_close=False, inner=None):
        super().__init__(inner if inner is not None else CpuEvaluator())
        self.close_calls = 0
        self.fail_close = fail_close

    def close(self):
        self.close_calls += 1
        super().close()
        if self.fail_close:
            raise RuntimeError("primary cleanup failure")


def record_workers(monkeypatch):
    workers = []

    def build(*args, **kwargs):
        worker = SearchWorker(*args, **kwargs)
        workers.append(worker)
        return worker

    monkeypatch.setattr(main, "SearchWorker", build)
    return workers


def configure_main(monkeypatch, primary, factory_builder):
    monkeypatch.setattr(main, "_load_models", lambda *_a, **_kw: [SimpleNamespace(), SimpleNamespace()])
    monkeypatch.setattr(main, "_make_evaluator_factory", lambda *_a, **_kw: lambda *_b, **_k: primary)
    monkeypatch.setattr(main, "_make_multi_gpu_pucv_factory_builder", lambda *_a, **_kw: factory_builder)
    monkeypatch.setattr(main.sys, "argv", ["deepfin", "--checkpoint", "inert-placeholder", "--devices", "cpu,cpu", "--no-compile", "--max-batch", "64", "--vl-gather", "32"])
    monkeypatch.setattr(main.sys, "stdin", iter(["isready\n", "quit\n"]))


def _record_startup_failures(monkeypatch) -> list[BaseException]:
    """Startup failure is reported and turned into exit code 1, not raised."""
    reported: list[BaseException] = []
    real = main._report_startup_failure

    def record(exc):
        reported.append(exc)
        real(exc)

    monkeypatch.setattr(main, "_report_startup_failure", record)
    return reported


def clean_probe(workers, primary):
    for worker in workers:
        # Baseline failures retain idle threads; retire them after observations.
        if worker._pucv_pool is not None:
            worker._pucv_pool.close()
    if not primary._closed:
        try:
            primary.close()
        except RuntimeError:
            pass


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_main_every_secondary_factory_failing_releases_primary_once(monkeypatch, cleanup_fails):
    """With every device failing there is nothing to degrade onto: startup is
    reported, exits 1 before readyok, and releases everything it owned."""
    primary = CountingDispatcher(fail_close=cleanup_fails)
    workers = record_workers(monkeypatch)
    helpers = [CpuEvaluator(), CpuEvaluator()]
    factory_threads = []
    error = RuntimeError("secondary factory failure")

    def factory(index):
        del index
        factory_threads.append(threading.current_thread())
        raise error

    configure_main(monkeypatch, primary, lambda *_a, **_kw: [lambda: factory(0), lambda: factory(1)])
    try:
        reported = _record_startup_failures(monkeypatch)
        assert main.main() == 1  # reported and exited non-zero, before readyok
        assert len(reported) == 1
        assert "secondary factory failure" in str(reported[0])
        assert primary.close_calls == 1
        assert primary._closed
        assert not primary._owner.is_alive()
        assert len(factory_threads) == 2
        assert not any(t.is_alive() for t in factory_threads)
        assert len(workers) == 1
        assert [h.close_calls for h in helpers] == [0, 0]
    finally:
        clean_probe(workers, primary)


@pytest.mark.parametrize("failed_index", [0, 1])
def test_main_one_secondary_factory_failing_starts_degraded(monkeypatch, capsys, failed_index):
    """One of N devices failing at startup no longer refuses to start: the
    engine answers readyok on the others and says DEGRADED (a selfcheck failure
    marker) before it. That drop is a device fault (``uci.wedge``): the failed
    device's thread does not end but parks, and the survivor's evaluator is
    kept for its (parked) worker, never closed. (The real ``quit`` then leaves
    with ``os._exit``; conftest makes that return so ``main()`` can be read.)"""
    primary = CountingDispatcher(inner=_FullPolicyEvaluator())
    workers = record_workers(monkeypatch)
    helpers = [_FullPolicyEvaluator(), _FullPolicyEvaluator()]
    factory_threads = []

    def factory(index):
        factory_threads.append(threading.current_thread())
        if index == failed_index:
            raise RuntimeError("secondary factory failure")
        return helpers[index]

    configure_main(monkeypatch, primary, lambda *_a, **_kw: [lambda: factory(0), lambda: factory(1)])
    try:
        reported = _record_startup_failures(monkeypatch)
        assert main.main() == 0
        assert reported == []
        out = capsys.readouterr().out
        degraded = [ln for ln in out.splitlines() if "multi-GPU DEGRADED" in ln]
        assert len(degraded) == 1, out
        assert "failed at startup" in degraded[0]
        assert "1 of 2" in degraded[0]
        assert out.index(degraded[0]) < out.index("readyok")
        failed = factory_threads[failed_index]
        assert not failed.is_alive() or failed in wedge.parked_threads()
        assert wedge.device_fault() is not None
        assert helpers[failed_index].close_calls == 0
        assert helpers[1 - failed_index].close_calls == 0
        assert primary.close_calls == 1
    finally:
        clean_probe(workers, primary)


class _FullPolicyEvaluator(CpuEvaluator):
    """An evaluator whose answers a real (tiny) search can consume."""

    def evaluate_encoded(self, xs, relations=None):
        del relations
        return np.zeros((len(xs), 4672), np.float32), np.zeros((len(xs), 3), np.float32)

    def evaluate_inplace_async(self, batch, *, slot=0, relations=None):
        del slot, relations
        return np.zeros((batch, 4672), np.float32), np.zeros((batch, 3), np.float32), None

    def get_input_buffer(self, batch, *, slot=0):
        del slot
        return np.zeros((batch, 146, 8, 8), np.float32)  # the default v1 planes


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_main_factory_builder_failure_retires_partial_worker_and_preserves_error(monkeypatch, cleanup_fails):
    primary = CountingDispatcher(fail_close=cleanup_fails)
    workers = record_workers(monkeypatch)
    error = RuntimeError("factory builder failure")
    real_close = SearchWorker.close

    def factory_builder(*_a, **_kw):
        raise error

    if cleanup_fails:
        def failed_cleanup(worker, **kwargs):
            real_close(worker, **kwargs)
            raise RuntimeError("worker cleanup failure")
        monkeypatch.setattr(SearchWorker, "close", failed_cleanup)
    configure_main(monkeypatch, primary, factory_builder)
    try:
        reported = _record_startup_failures(monkeypatch)
        assert main.main() == 1
        assert reported == [error]
        assert primary.close_calls == 1
        assert primary._closed
        assert not primary._owner.is_alive()
        assert len(workers) == 1
    finally:
        monkeypatch.setattr(SearchWorker, "close", real_close)
        clean_probe(workers, primary)


def test_main_success_transfers_primary_and_closes_owned_helpers_once(monkeypatch):
    primary = CountingDispatcher()
    helpers = [CpuEvaluator(), CpuEvaluator()]
    workers = record_workers(monkeypatch)
    factory_threads = []

    def factory(index):
        factory_threads.append(threading.current_thread())
        return helpers[index]

    configure_main(monkeypatch, primary, lambda *_a, **_kw: [lambda: factory(0), lambda: factory(1)])
    monkeypatch.setattr(Engine, "warmup_search", lambda _self: None)
    try:
        assert main.main() == 0
        assert wedge.device_fault() is None  # the no-fault path: closes, no parking
        assert primary.close_calls == 1
        assert primary._closed
        assert not primary._owner.is_alive()
        assert [ev.close_calls for ev in helpers] == [1, 1]
        assert not any(t.is_alive() for t in factory_threads)
    finally:
        clean_probe(workers, primary)


def test_engine_close_closes_the_owned_primary_once():
    """(Was: retires the owned idle walker pool -- deleted, #1786.)"""
    primary = CountingDispatcher()
    worker = SearchWorker(primary, device="cpu")
    engine = Engine(worker)
    try:
        engine.close()
        engine.close()
        assert wedge.device_fault() is None
        assert primary.close_calls == 1
        assert not primary._owner.is_alive()
    finally:
        if not primary._closed:
            primary.close()


def test_build_failure_retires_helpers_but_retains_callers_primary(monkeypatch):
    """A failed `_build_engine` closes the worker it built for its helpers only
    (`close_evaluator=False`): the caller still owns the primary. (The helper it
    retired was a walker pool until that was deleted, #1786; the close call is
    the observation now.)"""
    primary = CountingDispatcher()
    workers = record_workers(monkeypatch)
    error = RuntimeError("factory builder failure")
    closes: list[tuple[SearchWorker, dict]] = []
    real_close = SearchWorker.close

    def recording_close(worker, **kwargs):
        closes.append((worker, kwargs))
        real_close(worker, **kwargs)

    monkeypatch.setattr(SearchWorker, "close", recording_close)

    def factory_builder(*_a, **_kw):
        raise error

    try:
        with pytest.raises(RuntimeError) as caught:
            main._build_engine(evaluator=primary, primary_device="cpu", chunk_sims=16,
                               topk=4, vloss_weight=1, pucv_vloss_mode=0, max_batch=64, vl_gather=32,
                               eval_cache_entries=0, use_multi_gpu_pucv=True,
                               rebuild_multi_gpu_pucv_factories=factory_builder)
        assert caught.value is error
        assert primary.close_calls == 0
        assert not primary._closed
        assert primary._owner.is_alive()
        assert len(workers) == 1
        assert closes == [(workers[0], {"close_evaluator": False})], closes
    finally:
        clean_probe(workers, primary)
