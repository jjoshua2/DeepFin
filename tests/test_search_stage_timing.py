"""CPU tests for scripts/search_stage_timing.py: the real UCI engine with a tiny model, plus unit pieces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import search_stage_timing as sst
from tests.test_uci_smoke import _make_tiny_checkpoint


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_tiny_checkpoint(tmp_path_factory.mktemp("tiny"))


@pytest.fixture(autouse=True)
def _no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # The engine child inherits this environment: it must never see a GPU, whoever runs the suite.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PYTORCH_NVML_BASED_CUDA_CHECK", "1")


def _run(tiny: Path, out: Path, *extra: str) -> dict[str, Any]:
    argv = ["run", "--checkpoint", str(tiny), "--device", "cpu", "--out", str(out), "--nodes", "300",
            "--reps", "2", "--engine-arg=--no-compile", "--search-timeout", "120", "--ready-timeout", "120",
            # 300-node searches last milliseconds, so the UCI time around them is a large share of
            # the wall; production's 20,000-node searches are held to the 10 % default.
            "--max-residual-share", "0.9",
            *extra]
    assert sst.main(argv) == 0
    return json.loads((out / "summary.json").read_text())


def test_run_banks_every_evaluator_call_of_the_real_engine_and_excludes_profiled_searches(
        tiny: Path, tmp_path: Path) -> None:
    res = _run(tiny, tmp_path / "run", "--warmup", "0", "--stub-forward", "--kernel-profile-calls", "0:1",
               "--engine-arg=--max-batch=300")
    raw = [json.loads(ln) for ln in (tmp_path / "run" / "calls.jsonl").read_text().splitlines()]
    assert raw, "no raw per-call records banked"
    assert {"t0", "t_end", "call_ns", "rows", "method"} <= set(raw[0])
    assert len(res["searches"]) == 2 * len(sst.DEFAULT_FENS)
    # The search's in-place entry went through the wrapper: the instrumentation took effect.
    assert "evaluate_inplace_async" in res["timed"]["methods"]
    first = res["searches"][0]
    assert first["profiled"], "calls 0..1 fall in the first search"
    assert res["timed"]["searches"] == len(res["searches"]) - 1, "a profiled search must not be timed"
    kern = json.loads((tmp_path / "run" / "calls.jsonl.kernels.json").read_text())
    assert kern["calls"] == [0, 1]
    assert kern["events"]
    assert res["kernel_split_us"] == kern["split_us"]
    per_call = res["timed"]["stage_us_per_call"]
    assert per_call["call"]["n"] == res["timed"]["calls"]
    assert per_call["between"]["n"] == res["timed"]["calls"] - res["timed"]["searches"]
    assert res["env"]["torch"]
    assert res["stub_forward"] is True
    assert res["max_batch"] == 300, "the cap is read from the engine, whatever the flag's spelling"
    # --no-compile: the evaluator forwards exact counts, so the shape histogram is not bucketed.
    assert res["pads_to_buckets"] is False
    assert res["timed"]["bucket_rows_histogram"] == res["timed"]["rows_histogram"]
    assert "--profile-cuda" not in res["cmd"], "a cpu run never profiles CUDA"
    assert res["engine_cuda_initialized"] is False, "a cpu engine run must not initialise CUDA"
    # Every forward after warm-up went through the wrapper, by the evaluator's own count.
    checks = res["checks"]
    assert checks["unwrapped_searches"] == 0
    assert checks["ledgers"] == 1
    assert checks["wrapper_calls_after_ready"] == checks["evaluator_forwards_after_ready"] > 0
    assert res["valid"] is True
    # Every timed second is a stage or the residual.
    timed = res["timed"]
    assert sum(timed["stage_s"].values()) + timed["residual_s"] == pytest.approx(timed["wall_s"])


def test_no_trace_installs_no_wrapper_and_refuses_a_used_directory(tiny: Path, tmp_path: Path) -> None:
    res = _run(tiny, tmp_path / "plain", "--no-trace", "--reps", "1")
    assert res["traced"] is False
    assert res["timed"]["calls"] == 0
    assert res["timed"]["nps_wall"] > 0
    assert not (tmp_path / "plain" / "calls.jsonl").exists()
    with pytest.raises(SystemExit, match="not empty"):
        _run(tiny, tmp_path / "plain", "--no-trace")


def _rec(i: int, t0: int, t_end: int, *, thread: int = 1, wait: int = 0) -> dict[str, Any]:
    return {"i": i, "thread": thread, "method": "evaluate_inplace_async", "rows": 8, "live_rows": None,
            "profiled": False, "t0": t0, "call_ns": 10, "t_end": t_end, "wait_ns": wait}


def test_between_is_measured_within_one_search_only() -> None:
    searches = [{"go_ns": 0, "bestmove_ns": 1000}, {"go_ns": 5000, "bestmove_ns": 6000}]
    recs = [_rec(0, 100, 200, wait=50), _rec(1, 500, 600), _rec(2, 5100, 5200)]
    stages = sst.derive_stages(recs, searches)
    assert [s["search"] for s in stages] == [0, 0, 1]
    assert stages[0]["between"] is None
    assert stages[1]["between"] == pytest.approx(0.3)  # 500 - 200 ns
    assert stages[2]["between"] is None, "the idle gap between two searches is not search work"
    assert stages[0]["wait"] == pytest.approx(0.05)


class _Event:
    def __init__(self) -> None:
        self.synced = 0
        self.tag = "event"

    def synchronize(self) -> None:
        self.synced += 1


class _Inner:
    n_slots = 2

    def __init__(self) -> None:
        self.event = _Event()

    def evaluate_inplace_async(self, *_a: Any, **_k: Any) -> Any:
        return "pol", "wdl", self.event

    def evaluate_encoded(self, *_a: Any) -> Any:
        return "pol", "wdl"

    def close(self) -> str:
        return "closed"


def test_wrapper_times_evaluate_calls_and_their_wait_and_forwards_the_rest(tmp_path: Path) -> None:
    trace = sst.Trace(tmp_path / "calls.jsonl", None, None)
    inner = _Inner()
    ev = sst.TimedEvaluator(inner, trace)
    assert ev.n_slots == 2
    assert ev.close() == "closed"
    assert not trace.records, "a non-evaluate method is not a call"
    pol, wdl, event = ev.evaluate_inplace_async(8, slot=0, live_rows=5)
    assert (pol, wdl) == ("pol", "wdl")
    assert event.tag == "event"
    assert "t_end" not in trace.records[0], "an async call ends at its wait, not at its return"
    event.synchronize()
    assert inner.event.synced == 1
    assert trace.records[0]["rows"] == 8
    assert trace.records[0]["live_rows"] == 5
    assert "wait_ns" in trace.records[0]
    assert "t_end" in trace.records[0]
    ev.evaluate_encoded(np.zeros((3, 1)))
    assert trace.records[1]["rows"] == 3
    assert "t_end" in trace.records[1]
    trace.flush()
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 2


def test_kernel_split_and_compare() -> None:
    cuda = "DeviceType.CUDA"
    rows = [{"key": "Memcpy HtoD (Pinned -> Device)", "self_device_us": 3.0, "device_type": cuda},
            {"key": "Memcpy DtoH (Device -> Pinned)", "self_device_us": 2.0, "device_type": cuda},
            {"key": "triton_poi_fused_add_0", "self_device_us": 10.0, "device_type": cuda},
            # The eager op that launched a kernel carries that kernel's time again: not counted.
            {"key": "aten::mm", "self_device_us": 10.0, "device_type": "DeviceType.CPU"}]
    assert sst.kernel_split(rows) == {"htod": 3.0, "dtoh": 2.0, "dtod": 0.0, "compute": 10.0}

    def summary(call: float, nps: float) -> dict[str, Any]:
        # 10 calls: ``call`` us per call -> call * 10 us in total.
        stage_s = {st: (call if st == "call" else 1.0) * 10 / 1e6 for st in sst.STAGES}
        return {"timed": {"stage_s": stage_s, "residual_s": 0.0, "calls": 10, "wall_s": 1.0, "nps_wall": nps}}

    res = sst.compare([summary(100, 10.0), summary(101, 10.2)], [summary(120, 9.0), summary(119, 9.1)])
    assert res["call"]["resolved"]
    assert res["call"]["gap"] == pytest.approx(19.0)
    assert not res["between"]["resolved"]
    close = sst.compare([summary(100, 10.0), summary(110, 10.2)], [summary(105, 9.0), summary(104, 9.1)])
    assert not close["call"]["resolved"], "a gap inside the within-stack spread is not resolved"
    with pytest.raises(SystemExit, match="two runs per stack"):
        sst.compare([summary(1, 1)], [summary(1, 1), summary(1, 1)])


def test_env_snapshot_reports_flags_and_compile_modes_without_cuda() -> None:
    snap = sst.env_snapshot()
    assert snap["torch"]
    assert "matmul.allow_tf32" in snap["flags"]
    assert "max-autotune" in snap["compile_modes"]


def test_a_traced_run_whose_wrapper_saw_no_call_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_calls(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {"ready_s": 1.0, "transcript": [], "returncode": 0,
                "searches": [{"rep": 0, "fen": "x", "go_ns": 0, "bestmove_ns": 10, "wall_s": 1e-8,
                              "bestmove": "e2e4", "nodes": 1, "nps": 1}]}

    monkeypatch.setattr(sst, "drive", no_calls)
    with pytest.raises(SystemExit, match="did not take effect"):
        sst.main(["run", "--checkpoint", "c", "--device", "cpu", "--out", str(tmp_path / "r")])


def test_compare_kernels_normalises_per_call_and_ranks_the_largest_difference_first() -> None:
    def kern(gemm: float, attn: float) -> dict[str, Any]:
        return {"calls": [0, 9], "events": [
            {"key": "gemm", "count": 20, "self_device_us": gemm, "device_type": "DeviceType.CUDA"},
            {"key": "fmha", "count": 10, "self_device_us": attn, "device_type": "DeviceType.CUDA"},
            {"key": "aten::mm", "count": 20, "self_device_us": gemm, "device_type": "DeviceType.CPU"},
            {"key": "Memcpy HtoD (Pinned -> Device)", "count": 10, "self_device_us": 5.0,
             "device_type": "DeviceType.CUDA"}]}

    res = sst.compare_kernels([kern(100, 50), kern(100, 50)], [kern(100, 80), kern(100, 80)])
    first = res["largest_differences_us_per_call"][0]
    assert first["kernel"] == "fmha"
    assert first["delta_us"] == pytest.approx(3.0)  # (80 - 50) / 10 calls
    assert res["kernel_launches_per_call"]["old"] == [3.0, 3.0], "memcpy is not a kernel launch"


@pytest.mark.parametrize("override", [["--engine-arg=--device", "--engine-arg=cuda"],
                                      ["--engine-arg=--devices=cuda:0,cuda:1"]])
def test_a_forwarded_device_flag_is_refused_before_the_gate(tmp_path: Path, override: list[str]) -> None:
    # The gate passes "cpu" unprobed; a later engine --device/--devices would put the engine on the GPU.
    with pytest.raises(SystemExit, match="GPU gate checks"):
        sst.main(["run", "--checkpoint", "c", "--device", "cpu", "--out", str(tmp_path / "r"), *override])
    assert not (tmp_path / "r").exists()


def test_a_pipelined_call_credits_its_overlap_and_the_rest_of_the_wall_is_the_residual() -> None:
    # A two-slot search: call returns at 110, the C walk for the other group runs, the wait starts at
    # 250 and ends at 300. 140 ns are overlap, not credited to any other stage.
    pipelined = {"i": 0, "thread": 1, "method": "evaluate_inplace_async", "rows": 8, "live_rows": None,
                 "profiled": False, "t0": 100, "call_ns": 10, "wait_ns": 50, "t_end": 300}
    synchronous = {**pipelined, "i": 1, "t0": 400, "call_ns": 30, "wait_ns": 0, "t_end": 430}
    searches = [{"rep": 0, "fen": "f", "go_ns": 0, "bestmove_ns": 1000, "wall_s": 1000 / 1e9,
                 "nodes": 1, "nps": 1, "bestmove": "e2e4"}]
    stages = sst.derive_stages([pipelined, synchronous], searches)
    assert stages[0]["overlap"] == pytest.approx(0.14)
    assert stages[1]["overlap"] == 0.0, "a synchronous entry has no overlap"
    res = sst.summarize([pipelined, synchronous], searches, None)
    timed = res["timed"]
    # Stages: call 10 + 30, overlap 140, wait 50, between 400 - 300 = 100 -> 330 ns of 1000.
    assert timed["stage_s"]["overlap"] == pytest.approx(140e-9)
    assert timed["residual_s"] == pytest.approx(670e-9)
    assert res["searches"][0]["residual_s"] == pytest.approx(670e-9)
    cmp = sst.compare([res, res], [res, res])
    assert cmp["overlap"]["old"] == [pytest.approx(0.07), pytest.approx(0.07)]  # 140 ns over 2 calls, in us
    assert "residual_per_call" in cmp


def test_a_profile_window_longer_than_its_search_ends_cleanly_at_the_search_boundary(
        tiny: Path, tmp_path: Path) -> None:
    # Each `go` runs on a new thread and the profiler can only stop where it started: a window
    # spanning two searches closes at the end of the first, and the run still succeeds.
    res = _run(tiny, tmp_path / "run", "--warmup", "0", "--stub-forward", "--kernel-profile-calls", "0:500")
    kern = json.loads((tmp_path / "run" / "calls.jsonl.kernels.json").read_text())
    assert kern["ended"] == "search_boundary"
    assert kern["requested"] == [0, 500]
    first = res["searches"][0]
    assert first["profiled"]
    assert kern["calls"] == [0, first["calls"] - 1], "the realized window is the first search's calls"
    assert not any(s["profiled"] for s in res["searches"][1:]), "the second search ran unprofiled"
    assert res["timed"]["searches"] == len(res["searches"]) - 1


def test_cuda_activity_is_profiled_only_for_a_cuda_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    import torch.profiler

    seen: list[list[Any]] = []

    class _Prof:
        def __init__(self, activities: list[Any]) -> None:
            seen.append(list(activities))

        def start(self) -> None:
            pass

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.profiler, "profile", _Prof)
    sst.Trace(tmp_path / "a", (0, 1), None)._start_profile()
    sst.Trace(tmp_path / "b", (0, 1), None, profile_cuda=True)._start_profile()
    cuda = torch.profiler.ProfilerActivity.CUDA
    assert cuda not in seen[0], "a cpu engine must not start CUDA profiling (its stop synchronises the device)"
    assert cuda in seen[1]


def test_the_wrapper_keeps_the_class_level_live_rows_capability(tmp_path: Path) -> None:
    from chess_anti_engine.inference import accepts_live_rows

    class _Declares:
        @property
        def accepts_live_rows(self) -> bool:
            return True

        @property
        def pads_to_compiled_buckets(self) -> bool:
            return True

    class _Wrap:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

    trace = sst.Trace(tmp_path / "c", None, None)
    assert accepts_live_rows(sst.TimedEvaluator(_Declares(), trace)), "the search would drop live_rows="
    assert not accepts_live_rows(sst.TimedEvaluator(_Inner(), trace))
    assert sst.pads_to_buckets(_Wrap(_Wrap(_Declares()))) is True
    assert sst.pads_to_buckets(_Inner()) is None


def test_the_shape_histogram_is_bucketed_only_for_a_padding_evaluator() -> None:
    assert sst.bucket_cap(1024, True) == 1024
    assert sst.bucket_cap(1024, False) is None, "an eager evaluator forwards the exact count"
    assert sst.bucket_cap(1024, None) is None
    rec = {"i": 0, "thread": 1, "method": "evaluate_inplace_async", "rows": 3, "live_rows": None,
           "profiled": False, "t0": 10, "call_ns": 5, "wait_ns": 0, "t_end": 15}
    searches = [{"rep": 0, "fen": "f", "go_ns": 0, "bestmove_ns": 100, "wall_s": 1e-7, "nodes": 1,
                 "nps": 1, "bestmove": "e2e4"}]
    assert sst.summarize([rec], searches, None)["timed"]["bucket_rows_histogram"] == {"3": 1}
    assert sst.summarize([rec], searches, 1024)["timed"]["bucket_rows_histogram"] != {"3": 1}


# Every evaluator attribute the search, its dispatchers and the engine read to choose a path
# (grep of getattr/hasattr on the evaluator in mcts/gumbel_c.py, uci/search.py, uci/engine.py,
# inference*.py, plus the class-level reads in inference.accepts_live_rows and async_safety).
_CAPABILITIES = (
    "n_slots", "_max_batch", "max_batch", "search_leaf_row_cap", "supports_compact_root_policy",
    "wants_unpadded_leaf_rows", "supports_inplace_api", "supports_legal_bf16", "supports_input_bf16_bits",
    "pads_to_compiled_buckets", "cuda_graphs", "_forward_chunk_rows", "forward_chunk_rows",
    "evaluate_encoded", "evaluate_encoded_async", "evaluate_inplace_async", "evaluate_legal_bf16",
    "evaluate_inplace_legal_bf16_async", "get_input_buffer", "get_input_buffer_bf16_bits", "close",
)


def _uci_chain(model: Any, entries: list[str] | None = None) -> Any:
    """The UCI single-device chain (`_make_evaluator_factory`), on CPU. ``entries`` records which
    entry of the innermost evaluator each call reached (the path the search took)."""
    from chess_anti_engine.inference import DirectGPUEvaluator
    from chess_anti_engine.inference_dispatcher import CUDAOwnerDispatcher, ThreadSafeGPUDispatcher

    # UCI default: CAE_UCI_COMPACT_BF16 unset -> input_bf16 = legal_bf16 = False.
    inner = DirectGPUEvaluator(model, device="cpu", max_batch=256, n_slots=2, input_bf16=False, legal_bf16=False)
    if entries is not None:
        for name in [n for n in dir(inner) if n.startswith("evaluate")]:
            real = getattr(inner, name)

            def spy(*a: Any, _n: str = name, _r: Any = real, **k: Any) -> Any:
                entries.append(_n)
                return _r(*a, **k)
            setattr(inner, name, spy)
    return CUDAOwnerDispatcher(ThreadSafeGPUDispatcher(inner))


def _tiny_model() -> Any:
    from chess_anti_engine.model import ModelConfig, build_model

    model = build_model(ModelConfig(kind="tiny", input_extra_features="v2_threats"))
    return model.eval()


def test_every_capability_the_engine_reads_is_the_same_through_the_wrapper(tmp_path: Path) -> None:
    from chess_anti_engine import async_safety
    from chess_anti_engine.inference import accepts_live_rows
    from chess_anti_engine.inference_dispatcher import supports_inplace_api

    chain = _uci_chain(_tiny_model())
    try:
        wrapped = sst.TimedEvaluator(chain, sst.Trace(tmp_path / "c", None, None))
        missing = object()
        for name in _CAPABILITIES:
            bare, through = getattr(chain, name, missing), getattr(wrapped, name, missing)
            if callable(bare):
                assert callable(through), name
            else:
                assert through == bare, name
            assert hasattr(wrapped, name) == hasattr(chain, name), name
        assert accepts_live_rows(wrapped) == accepts_live_rows(chain)
        assert supports_inplace_api(wrapped) == supports_inplace_api(chain)
        assert async_safety._backend(wrapped) is async_safety._backend(chain)
    finally:
        chain.close()


def test_the_search_takes_the_same_path_with_and_without_the_wrapper(tmp_path: Path) -> None:
    import threading

    import chess
    import torch

    from chess_anti_engine.mcts.gumbel import GumbelConfig
    from chess_anti_engine.uci.search import SearchWorker
    from chess_anti_engine.uci.time_manager import Deadline

    torch.manual_seed(0)
    model = _tiny_model()
    batches: list[int] = []
    real = model.forward

    def forward(x: Any, *a: Any, **k: Any) -> Any:
        batches.append(int(x.shape[0]))
        return real(x, *a, **k)

    model.forward = forward

    def search(wrap: bool) -> tuple[int, str, list[int], list[str], int]:
        batches.clear()
        entries: list[str] = []
        chain = _uci_chain(model, entries)
        trace = sst.Trace(tmp_path / f"c{wrap}", None, None)
        ev: Any = sst.TimedEvaluator(chain, trace) if wrap else chain
        try:
            cfg = GumbelConfig(simulations=64, topk=16, add_noise=False, input_extra_features="v2_threats")
            worker = SearchWorker(ev, device="cpu", gumbel_cfg=cfg, chunk_sims=64)
            res = worker.run(chess.Board(), stop_event=threading.Event(), deadline=Deadline(60_000),
                             max_nodes=400)
            return res.nodes, res.bestmove_uci, list(batches), entries, len(trace.records)
        finally:
            chain.close()

    bare = search(False)
    timed = search(True)
    assert bare[0] > 0
    assert bare[2], "the bare run forwarded batches"
    assert "evaluate_inplace_async" in bare[3], "the bare run took the in-place path"
    assert timed[:4] == bare[:4], "nodes, best move, every forward's batch size and entry must match"
    assert timed[4] > 0, "the wrapped run went through the wrapper"


def test_concurrent_evaluator_callers_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "r"

    def two_threads(*_a: Any, **_k: Any) -> dict[str, Any]:
        recs = [{"i": i, "thread": i % 2 + 1, "method": "evaluate_encoded", "rows": 8, "live_rows": None,
                 "profiled": False, "t0": 10 + i, "call_ns": 50, "t_end": 60 + i} for i in range(4)]
        (out / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        return {"ready_s": 1.0, "transcript": [], "returncode": 0,
                "searches": [{"rep": 0, "fen": "x", "go_ns": 0, "bestmove_ns": 100, "wall_s": 1e-7,
                              "bestmove": "e2e4", "nodes": 1, "nps": 1}]}

    monkeypatch.setattr(sst, "drive", two_threads)
    with pytest.raises(SystemExit, match=r"INVALID(.|\n)*2 threads"):
        sst.main(["run", "--checkpoint", "c", "--device", "cpu", "--out", str(out)])
    assert json.loads((out / "summary.json").read_text())["searches"][0]["calling_threads"] == 2


@pytest.mark.parametrize("args", [["--engine-arg=--walkers=2"], ["--engine-arg=--walkers", "--engine-arg=4"],
                                  ["--engine-arg=--eval-cache-entries=4096"]])
def test_engine_configurations_outside_the_measured_default_are_refused(tmp_path: Path, args: list[str]) -> None:
    with pytest.raises(SystemExit, match="UCI default"):
        sst.main(["run", "--checkpoint", "c", "--device", "cpu", "--out", str(tmp_path / "r"), *args])
    assert not (tmp_path / "r").exists()


def _valid_result(**search: Any) -> dict[str, Any]:
    entry = {"calling_threads": 1, "wall_s": 1.0, "between_s": 0.3, "call_s": 0.1, "overlap_s": 0.0,
             "wait_s": 0.55, **search}
    return {"searches": [entry], "timed": {"residual_share_of_wall": 1.0 - sum(
        entry[f"{st}_s"] for st in sst.STAGES)}}


def test_validate_marks_overlapping_or_unexplained_time_and_lost_calls_invalid() -> None:
    ok_checks = {"unwrapped_searches": 0, "health_rechecks": 0, "ledgers": 1, "wrapper_calls_after_ready": 5,
                 "evaluator_forwards_after_ready": 5}
    assert sst.validate(_valid_result(), ok_checks, 0.10) == []
    # A fake overlapping stage: the stages claim more time than the search had.
    over = sst.validate(_valid_result(wait_s=0.9), ok_checks, 0.10)
    assert any("more than its wall" in r for r in over)
    assert any("unexplained residual" in r for r in sst.validate(_valid_result(wait_s=0.3), ok_checks, 0.10))
    assert any("other than the wrapper" in r
               for r in sst.validate(_valid_result(), {**ok_checks, "unwrapped_searches": 1}, 0.10))
    assert any("forwards after warm-up" in r
               for r in sst.validate(_valid_result(), {**ok_checks, "evaluator_forwards_after_ready": 7}, 0.10))
    assert any("no evaluator forward counter" in r
               for r in sst.validate(_valid_result(), {**ok_checks, "ledgers": 0}, 0.10))


def test_compare_refuses_an_invalid_run(tmp_path: Path) -> None:
    for i in range(4):
        (tmp_path / f"r{i}").mkdir()
        (tmp_path / f"r{i}" / "summary.json").write_text(json.dumps({"valid": i != 2, "timed": {}}))
    with pytest.raises(SystemExit, match="invalid runs"):
        sst.main(["compare", *(str(tmp_path / f"r{i}") for i in range(4))])


def test_compare_refuses_a_summary_that_was_never_validated(tmp_path: Path) -> None:
    for i in range(4):
        (tmp_path / f"r{i}").mkdir()
        summary = {"timed": {}} if i == 1 else {"valid": True, "timed": {}}
        (tmp_path / f"r{i}" / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(SystemExit, match=r"invalid runs(.|\n)*r1"):
        sst.main(["compare", *(str(tmp_path / f"r{i}") for i in range(4))])


def test_a_search_that_ends_on_a_replaced_evaluator_is_counted(tmp_path: Path) -> None:
    class _Worker:
        def __init__(self, ev: Any) -> None:
            self._evaluator = ev

    trace = sst.Trace(tmp_path / "c", None, None)
    trace.wrapper = sst.TimedEvaluator(_Inner(), trace)
    trace.search_returned(_Worker(trace.wrapper))
    assert trace.unwrapped_searches == 0
    trace.search_returned(_Worker(_Inner()))  # a rebuild / health re-check installed a bare evaluator
    assert trace.unwrapped_searches == 1


def test_a_missing_unreadable_or_incomplete_check_file_makes_the_run_invalid(tmp_path: Path) -> None:
    for checks, why in ((None, "missing or unreadable"), ({"ledgers": 1}, "incomplete")):
        reasons = sst.validate(_valid_result(), checks, 0.10)
        assert any(why in r for r in reasons), (checks, reasons)
    bad = tmp_path / "check.json"
    bad.write_text("{not json")
    assert sst.read_checks(bad) is None
    assert sst.read_checks(tmp_path / "absent.json") is None
    bad.write_text("[1, 2]")
    assert sst.read_checks(bad) is None


def test_a_traced_run_without_the_engine_check_file_is_refused_and_compare_rejects_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "r"

    def no_check_file(*_a: Any, **_k: Any) -> dict[str, Any]:
        rec = {"i": 0, "thread": 1, "method": "evaluate_inplace_async", "rows": 8, "live_rows": None,
               "profiled": False, "t0": 10, "call_ns": 50, "t_end": 60}
        (out / "calls.jsonl").write_text(json.dumps(rec) + "\n")
        return {"ready_s": 1.0, "transcript": [], "returncode": 0,
                "searches": [{"rep": 0, "fen": "x", "go_ns": 0, "bestmove_ns": 100, "wall_s": 1e-7,
                              "bestmove": "e2e4", "nodes": 1, "nps": 1}]}

    monkeypatch.setattr(sst, "drive", no_check_file)
    with pytest.raises(SystemExit, match=r"check\.json is missing"):
        sst.main(["run", "--checkpoint", "c", "--device", "cpu", "--out", str(out), "--max-residual-share", "1"])
    assert json.loads((out / "summary.json").read_text())["valid"] is False


def test_a_health_recheck_is_reported_as_itself_not_as_a_count_mismatch(tmp_path: Path) -> None:
    trace = sst.Trace(tmp_path / "c", None, None)
    trace.wrapper = sst.TimedEvaluator(_Inner(), trace)
    trace.mark_ready()
    anchor = trace.ready_at
    trace.mark_ready()  # the engine's game-boundary health re-check warms the search again
    assert trace.ready_at == anchor, "the anchor does not move"
    assert trace.rechecks == 1
    checks = {"unwrapped_searches": 0, "health_rechecks": 1, "ledgers": 1, "wrapper_calls_after_ready": 5,
              "evaluator_forwards_after_ready": 2}
    reasons = sst.validate(_valid_result(), checks, 0.10)
    assert any("health re-check" in r for r in reasons)
    assert not any("forwards after warm-up" in r for r in reasons), "the reset counter is not a lost call"


_GOOD_CHECKS = {"unwrapped_searches": 0, "health_rechecks": 0, "ledgers": 1, "wrapper_calls_after_ready": 5,
                "evaluator_forwards_after_ready": 5}


@pytest.mark.parametrize("field", ["unwrapped_searches", "health_rechecks", "ledgers", "wrapper_calls_after_ready",
                                   "evaluator_forwards_after_ready"])
@pytest.mark.parametrize("value", [None, "0", "5", True, False, 5.0, -1, 0])
def test_check_values_must_be_plain_integers_in_range(field: str, value: Any) -> None:
    plain_int = type(value) is int
    if plain_int and value == 0 and field in ("unwrapped_searches", "health_rechecks"):
        pytest.skip("0 is in range for a counter")
    checks = {**_GOOD_CHECKS, field: value}
    if field.endswith("_after_ready"):  # equal values must not hide a bad type
        checks = {**checks, "wrapper_calls_after_ready": value, "evaluator_forwards_after_ready": value}
    reasons = sst.validate(_valid_result(), checks, 0.10)
    zero_ledgers = plain_int and (field, value) == ("ledgers", 0)
    expected = "no evaluator forward counter" if zero_ledgers else "invalid values"
    assert any(expected in r for r in reasons), (field, value, reasons)


def test_both_counts_null_is_invalid() -> None:
    checks = {**_GOOD_CHECKS, "wrapper_calls_after_ready": None, "evaluator_forwards_after_ready": None}
    assert sst.validate(_valid_result(), checks, 0.10)
    assert sst.validate(_valid_result(), _GOOD_CHECKS, 0.10) == []


def test_every_refused_run_writes_valid_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The kernel-profile error path used to write summary.json before validation, without ``valid``."""
    out = tmp_path / "r"

    def kernel_error(*_a: Any, **_k: Any) -> dict[str, Any]:
        rec = {"i": 0, "thread": 1, "method": "evaluate_inplace_async", "rows": 8, "live_rows": None,
               "profiled": False, "t0": 10, "call_ns": 50, "t_end": 60}
        (out / "calls.jsonl").write_text(json.dumps(rec) + "\n")
        (out / "calls.jsonl.kernels.json").write_text(json.dumps({"error": "profiler failed"}))
        (out / "calls.jsonl.check.json").write_text(json.dumps(_GOOD_CHECKS))
        return {"ready_s": 1.0, "transcript": [], "returncode": 0,
                "searches": [{"rep": 0, "fen": "x", "go_ns": 0, "bestmove_ns": 100, "wall_s": 1e-7,
                              "bestmove": "e2e4", "nodes": 1, "nps": 1}]}

    monkeypatch.setattr(sst, "drive", kernel_error)
    with pytest.raises(SystemExit, match="profiler failed"):
        sst.main(["run", "--checkpoint", "c", "--device", "cpu", "--out", str(out), "--max-residual-share", "1",
                  "--kernel-profile-calls", "0:1"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["valid"] is False
    assert any("profiler failed" in r for r in summary["invalid_reasons"])
