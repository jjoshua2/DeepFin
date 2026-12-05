from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest
import torch

from chess_anti_engine.inference_cache import EncodedEvalCache
from chess_anti_engine.inference_dispatcher import (
    BatchCoalescingDispatcher,
    CUDAOwnerDispatcher,
    ThreadSafeGPUDispatcher,
)
from chess_anti_engine.uci import __main__ as uci_main

# #1794: close the engine objects each test builds (tests/_thread_owners.py).
pytestmark = pytest.mark.usefixtures("close_thread_owners")


class _TinyModule(torch.nn.Module):
    input_history_encoding = "legacy"

    def forward(self, x):
        return x


class _FakeDirectEvaluator:
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: str,
        max_batch: int,
        n_slots: int,
        input_bf16: bool = False,
        legal_bf16: bool = True,
        pad_to_compiled_buckets: bool = False,
    ) -> None:
        del model, device, n_slots
        self.pad_to_compiled_buckets = bool(pad_to_compiled_buckets)
        self._max_batch = int(max_batch)
        self.input_bf16 = bool(input_bf16)
        self.supports_legal_bf16 = bool(legal_bf16)

    def evaluate_encoded(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = int(x.shape[0])
        return (
            np.zeros((rows, 4672), dtype=np.float32),
            np.zeros((rows, 3), dtype=np.float32),
        )

    def evaluate_legal_bf16(
        self, x: np.ndarray, legal_flat: np.ndarray, legal_counts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        del legal_counts
        return (
            np.zeros((legal_flat.size,), dtype=np.uint16),
            np.zeros((x.shape[0], 3), dtype=np.float32),
        )


def _skip_warmup(*args: object, **kwargs: object) -> None:
    del args, kwargs


def _compile_identity(
    model: torch.nn.Module,
    *,
    mode: str | None = None,
) -> torch.nn.Module:
    del mode
    return model


def test_warmup_covers_compact_legal_graph() -> None:
    class _WarmRecorder:
        supports_legal_bf16 = True

        def __init__(self) -> None:
            self.dense: list[int] = []
            self.legal: list[int] = []

        def evaluate_encoded(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            self.dense.append(int(x.shape[0]))
            return (
                np.zeros((x.shape[0], 4672), dtype=np.float32),
                np.zeros((x.shape[0], 3), dtype=np.float32),
            )

        def evaluate_legal_bf16(
            self, x: np.ndarray, legal_flat: np.ndarray, legal_counts: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            assert int(legal_counts.sum()) == int(legal_flat.size)
            self.legal.append(int(x.shape[0]))
            return (
                np.zeros((legal_flat.size,), dtype=np.uint16),
                np.zeros((x.shape[0], 3), dtype=np.float32),
            )

    evaluator = _WarmRecorder()
    uci_main._warmup_evaluator(evaluator, n_walkers=1)
    assert evaluator.dense == [1, 128]
    assert evaluator.legal == [1, 128]


def test_compiled_single_walker_uses_cuda_owner_dispatcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _FakeDirectEvaluator)
    monkeypatch.setattr(uci_main, "_warmup_evaluator", _skip_warmup)
    monkeypatch.setattr(torch, "compile", _compile_identity)

    factory = uci_main._make_evaluator_factory(
        [_TinyModule()],
        ["cuda"],
        coalesce=True,
        n_walkers=1,
        walker_gather=1,
        compile_mode="max-autotune",
    )
    evaluator = factory(max_batch=64, eval_cache_entries=0)
    assert isinstance(evaluator, CUDAOwnerDispatcher)
    evaluator.close()


def test_compact_bf16_env_reaches_direct_evaluator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAE_UCI_COMPACT_BF16", "1")
    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _FakeDirectEvaluator)
    monkeypatch.setattr(uci_main, "_warmup_evaluator", _skip_warmup)
    monkeypatch.setattr(torch, "compile", _compile_identity)

    factory = uci_main._make_evaluator_factory(
        [_TinyModule()], ["cuda"], coalesce=True, n_walkers=1,
        walker_gather=1, compile_mode="max-autotune",
    )
    evaluator = factory(max_batch=64, eval_cache_entries=0)
    assert isinstance(evaluator, CUDAOwnerDispatcher)
    thread_safe = evaluator._inner
    assert isinstance(thread_safe, ThreadSafeGPUDispatcher)
    assert getattr(thread_safe._eval, "input_bf16", False) is True
    assert getattr(thread_safe._eval, "supports_legal_bf16", False) is True
    assert evaluator.supports_legal_bf16 is True
    evaluator.close()


def test_compact_bf16_env_off_disables_legal_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default (env unset / 0) must keep compact legal-policy opt-in off."""
    monkeypatch.delenv("CAE_UCI_COMPACT_BF16", raising=False)
    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _FakeDirectEvaluator)
    monkeypatch.setattr(uci_main, "_warmup_evaluator", _skip_warmup)
    monkeypatch.setattr(torch, "compile", _compile_identity)

    factory = uci_main._make_evaluator_factory(
        [_TinyModule()], ["cuda"], coalesce=True, n_walkers=1,
        walker_gather=1, compile_mode="max-autotune",
    )
    evaluator = factory(max_batch=64, eval_cache_entries=0)
    assert isinstance(evaluator, CUDAOwnerDispatcher)
    thread_safe = evaluator._inner
    assert isinstance(thread_safe, ThreadSafeGPUDispatcher)
    assert getattr(thread_safe._eval, "input_bf16", True) is False
    assert getattr(thread_safe._eval, "supports_legal_bf16", True) is False
    # Outer wrappers must forward the opt-out, not re-enable via hasattr.
    assert evaluator.supports_legal_bf16 is False
    assert thread_safe.supports_legal_bf16 is False
    evaluator.close()


def test_compiled_single_walker_ignores_no_coalesce_for_thread_affinity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _FakeDirectEvaluator)
    monkeypatch.setattr(uci_main, "_warmup_evaluator", _skip_warmup)
    monkeypatch.setattr(torch, "compile", _compile_identity)

    factory = uci_main._make_evaluator_factory(
        [_TinyModule()],
        ["cuda"],
        coalesce=False,
        n_walkers=1,
        walker_gather=1,
        compile_mode="max-autotune",
    )
    evaluator = factory(max_batch=64, eval_cache_entries=0)
    assert isinstance(evaluator, CUDAOwnerDispatcher)
    evaluator.close()


def test_eager_single_walker_keeps_direct_dispatcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _FakeDirectEvaluator)
    monkeypatch.setattr(uci_main, "_warmup_evaluator", _skip_warmup)

    factory = uci_main._make_evaluator_factory(
        [_TinyModule()],
        ["cuda"],
        coalesce=True,
        n_walkers=1,
        walker_gather=1,
        compile_mode=None,
    )
    evaluator = factory(max_batch=64, eval_cache_entries=0)
    assert isinstance(evaluator, ThreadSafeGPUDispatcher)


class _RecordingDirectEvaluator(_FakeDirectEvaluator):
    """Fake DirectGPUEvaluator that registers itself and records batch sizes,
    so tests can assert which devices the warmup traffic actually reached."""

    instances: ClassVar[list[_RecordingDirectEvaluator]] = []

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: str,
        max_batch: int,
        n_slots: int,
        input_bf16: bool = False,
        legal_bf16: bool = True,
        pad_to_compiled_buckets: bool = False,
    ) -> None:
        super().__init__(
            model, device=device, max_batch=max_batch, n_slots=n_slots,
            input_bf16=input_bf16, legal_bf16=legal_bf16,
            pad_to_compiled_buckets=pad_to_compiled_buckets,
        )
        self.device = device
        self.batch_sizes: list[int] = []
        _RecordingDirectEvaluator.instances.append(self)

    def evaluate_encoded(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.batch_sizes.append(int(x.shape[0]))
        return super().evaluate_encoded(x)


def test_warmup_covers_every_device_in_routing_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With >1 devices the warmup must reach ALL of them (each batch shape is
    issued n_devices times; MultiGPUDispatcher's round-robin tiebreaker cycles
    sequential calls). A device the warmup misses would pay its cold
    compile/capture stall on a mid-game root eval, on the clock."""
    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _RecordingDirectEvaluator)
    monkeypatch.setattr(_RecordingDirectEvaluator, "instances", [])

    factory = uci_main._make_evaluator_factory(
        [_TinyModule(), _TinyModule(), _TinyModule()],
        ["cpu", "cpu", "cpu"],
        coalesce=True,
        n_walkers=2,
        walker_gather=1,
        compile_mode=None,
    )
    evaluator = factory(max_batch=64, eval_cache_entries=0)
    assert isinstance(evaluator, BatchCoalescingDispatcher)
    try:
        instances = _RecordingDirectEvaluator.instances
        assert len(instances) == 3
        # walkers=2, gather=1 warms shapes {1, 2}; every device sees BOTH.
        for inst in instances:
            assert sorted(inst.batch_sizes) == [1, 2], (
                f"device missed warmup shapes: {inst.batch_sizes}"
            )
    finally:
        evaluator.close()


def test_primary_only_builds_single_device_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the multi-GPU PUCV pool owns search, the primary stack only needs
    device 0 (root eval). primary_only=True must not build MultiGPUDispatcher."""
    from chess_anti_engine.inference_dispatcher import MultiGPUDispatcher

    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _RecordingDirectEvaluator)
    monkeypatch.setattr(_RecordingDirectEvaluator, "instances", [])
    monkeypatch.setattr(uci_main, "_warmup_evaluator", _skip_warmup)

    factory = uci_main._make_evaluator_factory(
        [_TinyModule(), _TinyModule()],
        ["cpu:0", "cpu:1"],
        coalesce=False,
        n_walkers=1,
        walker_gather=1,
        compile_mode=None,
    )
    evaluator = factory(max_batch=64, eval_cache_entries=0, primary_only=True)
    try:
        assert not isinstance(evaluator, MultiGPUDispatcher)
        instances = _RecordingDirectEvaluator.instances
        assert len(instances) == 1
        assert instances[0].device == "cpu:0"
    finally:
        close = getattr(evaluator, "close", None)
        if callable(close):
            close()


def test_primary_multi_device_default_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without primary_only, multi-device still builds MultiGPUDispatcher."""
    from chess_anti_engine.inference_dispatcher import MultiGPUDispatcher

    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _FakeDirectEvaluator)
    monkeypatch.setattr(uci_main, "_warmup_evaluator", _skip_warmup)

    factory = uci_main._make_evaluator_factory(
        [_TinyModule(), _TinyModule()],
        ["cpu:0", "cpu:1"],
        coalesce=False,
        n_walkers=1,
        walker_gather=1,
        compile_mode=None,
    )
    evaluator = factory(max_batch=64, eval_cache_entries=0)
    try:
        assert isinstance(evaluator, MultiGPUDispatcher)
    finally:
        close = getattr(evaluator, "close", None)
        if callable(close):
            close()


def test_warmup_runs_below_eval_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EncodedEvalCache dedupes identical rows and short-circuits full-hit
    batches, so warming THROUGH it never reaches the GPU past the first row —
    the batch=128 gumbel shape stayed cold. Warmup must target the pre-cache
    chain."""
    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _RecordingDirectEvaluator)
    monkeypatch.setattr(_RecordingDirectEvaluator, "instances", [])

    factory = uci_main._make_evaluator_factory(
        [_TinyModule()],
        ["cpu"],
        coalesce=True,
        n_walkers=1,
        walker_gather=1,
        compile_mode=None,
    )
    evaluator = factory(max_batch=256, eval_cache_entries=64)
    assert isinstance(evaluator, EncodedEvalCache)
    (inst,) = _RecordingDirectEvaluator.instances
    # Gumbel-path warmup shapes, both reaching the real evaluator.
    assert inst.batch_sizes == [1, 128]


def test_pucv_factory_pins_cuda_device_before_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each pool factory must bind its worker thread's CUDA device FIRST:
    threads inherit current-device cuda:0, and cudagraph capture on devices
    1..N-1 must not rely on stream contexts alone."""
    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _FakeDirectEvaluator)
    monkeypatch.setattr(uci_main, "_warmup_pucv_evaluator", _skip_warmup)
    pinned: list[int] = []
    monkeypatch.setattr(torch.cuda, "set_device", pinned.append)

    build = uci_main._make_multi_gpu_pucv_factory_builder(
        [_TinyModule(), _TinyModule()],
        ["cuda:0", "cuda:1"],
        compile_mode=None,
    )
    factories = build(64, 8)
    assert len(factories) == 2
    for make in factories:
        make()
    assert pinned == [0, 1]


def test_pucv_factory_skips_set_device_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cpu-device factories (the CPU-evaluator test path) must not touch
    torch.cuda at all — set_device would raise on a CUDA-less box."""
    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _FakeDirectEvaluator)
    monkeypatch.setattr(uci_main, "_warmup_pucv_evaluator", _skip_warmup)

    def _boom(_dev: object) -> None:
        raise AssertionError("set_device must not be called for cpu devices")

    monkeypatch.setattr(torch.cuda, "set_device", _boom)

    build = uci_main._make_multi_gpu_pucv_factory_builder(
        [_TinyModule(), _TinyModule()],
        ["cpu", "cpu"],
        compile_mode=None,
    )
    for make in build(64, 8):
        make()


def test_resolve_multi_gpu_compile_mode_single_device_passthrough() -> None:
    assert uci_main.resolve_multi_gpu_compile_mode("reduce-overhead", 1) == "reduce-overhead"
    assert uci_main.resolve_multi_gpu_compile_mode("max-autotune", 1) == "max-autotune"
    assert uci_main.resolve_multi_gpu_compile_mode(None, 8) is None


def test_resolve_multi_gpu_compile_mode_keeps_cudagraphs(capsys) -> None:
    """Multi-GPU keeps cudagraph modes; factories bootstrap TLS + serialize capture."""
    assert uci_main.resolve_multi_gpu_compile_mode("reduce-overhead", 2) == "reduce-overhead"
    out = capsys.readouterr().out
    assert "cudagraph TLS bootstrap" in out
    assert uci_main.resolve_multi_gpu_compile_mode("max-autotune", 8) == "max-autotune"
    assert uci_main.resolve_multi_gpu_compile_mode("default", 2) == "default"
    assert (
        uci_main.resolve_multi_gpu_compile_mode("max-autotune-no-cudagraphs", 2)
        == "max-autotune-no-cudagraphs"
    )


def test_resolve_multi_gpu_compile_mode_env_override(
    monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    monkeypatch.setenv("CAE_UCI_MULTI_GPU_COMPILE_MODE", "default")
    assert uci_main.resolve_multi_gpu_compile_mode("reduce-overhead", 2) == "default"
    assert "override" in capsys.readouterr().out
    monkeypatch.setenv("CAE_UCI_MULTI_GPU_COMPILE_MODE", "")
    assert uci_main.resolve_multi_gpu_compile_mode("reduce-overhead", 2) is None


def test_pucv_warmup_batch_sizes_cover_endpoints() -> None:
    assert uci_main._pucv_warmup_batch_sizes(256) == [1, 256]
    assert uci_main._pucv_warmup_batch_sizes(1) == [1]


def test_bootstrap_cudagraph_tls_idempotent() -> None:
    """Worker threads need per-thread containers; calling twice is a no-op."""
    from chess_anti_engine.inference_dispatcher import bootstrap_cudagraph_tls
    bootstrap_cudagraph_tls()
    bootstrap_cudagraph_tls()
    import torch._inductor.cudagraph_trees as ct
    assert hasattr(ct.local, "tree_manager_containers")
    assert hasattr(ct.local, "tree_manager_locks")


def test_pucv_factory_serializes_compile_and_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent factory install must hold the process lock around
    compile+warmup so two devices never torch.compile in parallel."""
    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _FakeDirectEvaluator)
    held: list[str] = []

    def _warm(evaluator: object, **kwargs: object) -> None:
        del evaluator, kwargs
        # Lock must already be held by make_one.
        assert uci_main._MULTI_GPU_COMPILE_LOCK.locked()
        held.append("warm")

    monkeypatch.setattr(uci_main, "_warmup_pucv_evaluator", _warm)
    build = uci_main._make_multi_gpu_pucv_factory_builder(
        [_TinyModule(), _TinyModule()],
        ["cpu", "cpu"],
        compile_mode=None,
    )
    for make in build(64, 32):
        make()
    assert held == ["warm", "warm"]


def test_resolve_use_multi_gpu_pucv_auto_enables(capsys) -> None:
    """Unset flag + >1 devices auto-enables the pool (with a stderr notice):
    the routing chain's single submitter serializes GPU work, so multi-device
    without the pool is a silent single-GPU configuration."""
    assert uci_main._resolve_use_multi_gpu_pucv(None, 8) is True
    err = capsys.readouterr().err
    assert "auto-enabling" in err

    # Explicit opt-out is honored but warned about LOUDLY.
    assert uci_main._resolve_use_multi_gpu_pucv(False, 8) is False
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "debugging" in err

    # Explicit opt-in: no chatter needed.
    assert uci_main._resolve_use_multi_gpu_pucv(True, 8) is True
    assert capsys.readouterr().err == ""


def test_resolve_use_multi_gpu_pucv_single_device_silent(capsys) -> None:
    """Single device: the pool is off and nothing is printed when the flag is
    unset or off. (An explicit ``--multi-gpu-pucv`` on one device is refused
    by ``_resolve_multi_gpu_startup`` before this resolver runs.)"""
    for flag in (None, False):
        assert uci_main._resolve_use_multi_gpu_pucv(flag, 1) is False
        assert uci_main._resolve_multi_gpu_startup("pucv", flag, 1) == (False, False, False)
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(("search_parallel", "pucv_flag", "named"), [
    ("pucv", True, "--multi-gpu-pucv"),
    ("gumbel", None, "--search-parallel gumbel"),
    ("gumbel", False, "--search-parallel gumbel"),
    ("gumbel", True, "--multi-gpu-pucv and --search-parallel gumbel"),
])
def test_explicit_multi_gpu_mode_on_one_device_refuses_to_start(
    search_parallel: str, pucv_flag: bool | None, named: str,
) -> None:
    """Soak F10: ``--devices cpu --multi-gpu-pucv`` used to run classic Gumbel
    with no word at startup. A mode that cannot be honoured refuses to start."""
    with pytest.raises(SystemExit) as exc:
        uci_main._resolve_multi_gpu_startup(search_parallel, pucv_flag, 1)
    msg = str(exc.value.code)
    assert msg.startswith(f"{named} with 1 device")
    assert "Refusing to start" in msg


def test_root_parallel_startup_retains_pucv_fallback_without_activating_it(
    capsys,
) -> None:
    root, fallback, active_pucv = uci_main._resolve_multi_gpu_startup(
        "gumbel", None, 2,
    )
    assert (root, fallback, active_pucv) == (True, True, False)
    # Do not claim PUCV was auto-enabled while RPG is the live path.
    assert capsys.readouterr().err == ""


def test_pucv_startup_remains_active_multi_gpu_default(capsys) -> None:
    root, fallback, active_pucv = uci_main._resolve_multi_gpu_startup(
        "pucv", None, 2,
    )
    assert (root, fallback, active_pucv) == (False, True, True)
    assert "auto-enabling" in capsys.readouterr().err


def test_threads_retier_rebuild_switches_dispatcher_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rebuild with a new n_walkers crosses the dispatcher tier, and the
    factory remembers the last count for later rebuilds (MaxBatch etc.)."""
    monkeypatch.setattr(uci_main, "DirectGPUEvaluator", _FakeDirectEvaluator)
    monkeypatch.setattr(uci_main, "_warmup_evaluator", _skip_warmup)
    monkeypatch.setattr(torch, "compile", _compile_identity)

    factory = uci_main._make_evaluator_factory(
        [_TinyModule()], ["cuda"], coalesce=True, n_walkers=1,
        walker_gather=1, compile_mode="max-autotune",
    )
    evaluator = factory(max_batch=64, eval_cache_entries=0)
    assert isinstance(evaluator, CUDAOwnerDispatcher)
    evaluator.close()

    evaluator = factory(max_batch=64, eval_cache_entries=0, n_walkers=4)
    assert isinstance(evaluator, BatchCoalescingDispatcher)
    evaluator.close()

    # n_walkers omitted: the factory keeps the last-set count (4).
    evaluator = factory(max_batch=64, eval_cache_entries=0)
    assert isinstance(evaluator, BatchCoalescingDispatcher)
    evaluator.close()

    evaluator = factory(max_batch=64, eval_cache_entries=0, n_walkers=1)
    assert isinstance(evaluator, CUDAOwnerDispatcher)
    evaluator.close()
