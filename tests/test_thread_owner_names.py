"""The thread guard's name list matches the threads the engine REALLY starts.

`tests/_thread_owners.OWNED_THREAD` is a list of thread names. Probing it with
threads given literal names tests the pattern, not the engine: a production
rename (say ``walker-{i}`` -> ``walkerpool-{i}``) would leave the guard blind to
that owner while every probe still passes. So each owner is built here, on
CPU, and every thread it starts must be one the guard sees (#1796).
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests._thread_owners import OWNED_THREAD, owned_threads

pytestmark = pytest.mark.usefixtures("close_thread_owners")

# Process-lifetime by design (see OWNED_THREAD); may start on first use here.
_NOT_OURS = {"cudagraph-import-anchor"}


def _started_by(build: Callable[[], Any]) -> tuple[Any, list[threading.Thread]]:
    before = set(threading.enumerate())
    obj = build()
    new = [t for t in threading.enumerate()
           if t not in before and t.is_alive() and t.name not in _NOT_OURS]
    return obj, new


def _assert_all_owned(threads: list[threading.Thread], *, at_least: int = 1) -> None:
    assert len(threads) >= at_least, [t.name for t in threads]
    seen = owned_threads()
    unowned = sorted(t.name for t in threads if t not in seen)
    assert not unowned, f"the guard does not see these engine threads: {unowned}"


@pytest.fixture
def closing() -> Iterator[list[Callable[[], object]]]:
    closers: list[Callable[[], object]] = []
    yield closers
    for close in reversed(closers):
        close()


def test_walker_pool(closing) -> None:
    from chess_anti_engine.uci.walker_pool import WalkerPool, WalkerPoolConfig

    pool, threads = _started_by(lambda: WalkerPool(
        WalkerPoolConfig(n_walkers=3, c_puct=1.5, fpu_at_root=0.0, fpu_reduction=0.33), MagicMock()))
    closing.append(pool.close)
    _assert_all_owned(threads, at_least=3)


def test_root_parallel_gumbel_pool(closing) -> None:
    from chess_anti_engine.mcts.gumbel import GumbelConfig
    from chess_anti_engine.uci.root_parallel_gumbel import RootParallelGumbelConfig, RootParallelGumbelPool
    from tests.test_uci_multi_gpu_degrade import _evaluator

    pool, threads = _started_by(lambda: RootParallelGumbelPool(
        RootParallelGumbelConfig(n_groups=2, gather=8), GumbelConfig(input_extra_features="v1"),
        evaluator_factories=[_evaluator, _evaluator]))
    closing.append(pool.close)
    _assert_all_owned(threads, at_least=2)


def test_multi_gpu_pucv_pool(closing) -> None:
    from chess_anti_engine.uci.multi_gpu_pucv_pool import MultiGpuPucvConfig, MultiGpuPucvPool
    from tests.test_uci_multi_gpu_degrade import _evaluator

    pool, threads = _started_by(lambda: MultiGpuPucvPool(
        MultiGpuPucvConfig(n_gpus=2, gather=8), evaluator_factories=[_evaluator, _evaluator]))
    closing.append(pool.close)
    _assert_all_owned(threads, at_least=2)


def test_device_call_runner(closing) -> None:
    from chess_anti_engine.uci.device_guard import DeviceCallRunner

    runner, threads = _started_by(lambda: DeviceCallRunner("probe0", bootstrap=False))
    closing.append(lambda: runner.close(1.0))
    _assert_all_owned(threads)


def test_coalescing_dispatcher(closing) -> None:
    from chess_anti_engine.inference_dispatcher import BatchCoalescingDispatcher

    disp, threads = _started_by(lambda: BatchCoalescingDispatcher(MagicMock()))
    closing.append(disp.close)
    _assert_all_owned(threads)


def test_cuda_owner_dispatcher_on_cpu(closing) -> None:
    from chess_anti_engine.inference_dispatcher import CUDAOwnerDispatcher

    disp, threads = _started_by(lambda: CUDAOwnerDispatcher(MagicMock()))
    closing.append(disp.close)
    _assert_all_owned(threads)


def test_threaded_dispatcher(closing) -> None:
    from chess_anti_engine.inference_threaded import ThreadedDispatcher
    from chess_anti_engine.model import ModelConfig, build_model

    model = build_model(ModelConfig(input_extra_features="v1", embed_dim=16, num_layers=1,
                                    num_heads=2, ffn_mult=2.0)).eval()
    disp, threads = _started_by(lambda: ThreadedDispatcher(model, device="cpu", max_batch=8))
    closing.append(disp.shutdown)
    _assert_all_owned(threads)


@pytest.mark.parametrize("component", ["broker", "worker"])
def test_hang_watchdogs(closing, component: str) -> None:
    from chess_anti_engine.broker_hang import BrokerHangWatchdog

    dog = BrokerHangWatchdog(threshold_s=600.0, boot_threshold_s=600.0, component=component)
    _, threads = _started_by(dog.start)
    closing.append(dog.stop)
    _assert_all_owned(threads)


def test_gil_delay_probe(closing) -> None:
    from chess_anti_engine.utils.gil_probe import GilContentionProbe

    probe, threads = _started_by(lambda: GilContentionProbe(interval_s=0.05))
    closing.append(probe.close)
    _assert_all_owned(threads)


def test_main_offload_thread() -> None:
    from chess_anti_engine.uci.engine import _on_short_lived_thread

    ran_on = _on_short_lived_thread(threading.current_thread)
    assert ran_on is not threading.current_thread()
    assert OWNED_THREAD.search(ran_on.name), ran_on.name


def test_engine_search_thread_and_deadline_watchdog(monkeypatch, closing) -> None:
    """A real Engine's per-go search thread and its deadline watchdog, seen
    while the search is held inside the worker."""
    import chess_anti_engine.uci.engine as engine_module
    from chess_anti_engine.uci.protocol import parse_command
    from tests.test_uci_deadline_watchdog import _engine, _Gate, _Out, _worker

    monkeypatch.setattr(engine_module, "sys", _stdout_swap(_Out()))
    gate = _Gate()
    worker = _worker()
    worker.run.side_effect = gate
    engine = _engine(worker)
    closing.append(engine.close)
    closing.append(gate.release.set)  # released before the engine closes
    before = set(threading.enumerate())
    engine.dispatch(parse_command("position startpos"))
    engine.dispatch(parse_command("go movetime 5000"))
    assert gate.entered.wait(5)
    new = [t for t in threading.enumerate() if t not in before and t.name not in _NOT_OURS]
    names = sorted(t.name for t in new)
    assert any(n.endswith("(_run_search)") for n in names), names
    assert "uci-deadline-watchdog" in names, names
    _assert_all_owned(new, at_least=2)


def _stdout_swap(capture: Any) -> Any:
    import sys
    from types import SimpleNamespace

    return SimpleNamespace(stdout=capture, stderr=sys.stderr)
