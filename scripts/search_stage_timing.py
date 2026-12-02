"""Per-stage timing of the UCI engine's search, banked per evaluator call, for comparing two stacks.

The 2026-11-24 warm pair measured the compiled UCI engine 6.45 % slower in steady search on
CPython 3.13 / torch 2.14.1+cu130 than on CPython 3.10 / torch 2.10.0+cu128 (13,419 vs 12,553
nodes/s). That number does not say which stage got slower. This tool splits it.

``run`` starts the real engine (``chess_anti_engine.uci``, every flag passed through
``--engine-arg``) with the interpreter that runs this script, drives fixed-node searches over
UCI, and wraps the one evaluator object the engine's search calls. It changes nothing else. Each
evaluator call is banked raw (``calls.jsonl``) with monotonic timestamps. Three stages per call,
on the search thread's timeline:

- ``between``: from the end of the previous call's wait to this call, within one search. This is
  the CPU side of the search: C backup of the last results, the C tree walk that writes encoded
  leaves into the pinned input buffer (batch assembly), and the search loop's Python glue. The
  search keeps one buffer view across calls, so assembly cannot be timed apart from the walk
  without hooks in C. ``--stub-forward`` runs of this stage on each interpreter separate Python
  from C.
- ``call``: the ``evaluate*`` call. This is the Python glue of the dispatcher chain, the
  owner-thread hop, and the H2D/graph launch. A synchronous entry (and the CPU path) also
  includes the forward.
- ``overlap``: from the call's return to the start of its wait. A pipelined search (two slots,
  ``n_boards >= 64`` with no persistent tree) walks the C tree for one group here while the GPU
  runs the other. The UCI single-game search does not pipeline, so this stays near zero there.
- ``wait``: the returned event's ``synchronize()``. This is the GPU tail the search waits for.

Each search's ``residual`` is its wall time minus the sum of its stages: the time before its first
call and after its last, plus UCI overhead. A stage verdict needs the residual near zero.

``--kernel-profile-calls A:B`` runs ``torch.profiler`` from call A to call B, counted from the
first call after the engine's own search warm-up (before ``readyok``), inside the same engine. A
window longer than its search closes at that search's end (the profiler is thread-local and each
``go`` has its own thread). CUDA activity is profiled only for a CUDA engine. It banks per-kernel device time and the memcpy split (``kernels.json``: HtoD, DtoH and
compute) at the realized production shapes. Searches that contain a profiled call are excluded
from the timing summary.

``--stub-forward`` replaces the model's forward with a cached batch-1 output, expanded to each
batch, so a CPU run measures only the CPU side: C search plus Python glue, per interpreter.
``hop`` times the owner-thread round trip (``CUDAOwnerDispatcher``) around a no-op evaluator on
CPU. ``env`` prints the torch, CUDA library, backend-flag and compiler settings that differ
between stacks; ``run`` also banks it from inside the engine after the evaluator is built.
``compare`` reads runs in old/new/new/old order. It reports, per stage, the gap between stacks
against the spread within each stack.

GPU use: ``run`` with a CUDA device goes through the GPU launch gate. ``--device cpu`` does not
probe the card.
"""

from __future__ import annotations

import argparse
import atexit
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from chess_anti_engine.utils.gpu_gate import add_allow_busy_gpu_argument, require_gpu_idle  # noqa: E402

# Three positions: opening, middlegame, endgame (the warm pair's own three were not banked).
DEFAULT_FENS = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 1",
    "8/5pk1/6p1/3R4/5P2/6P1/r5K1/8 w - - 0 1",
)
STAGES = ("between", "call", "overlap", "wait")


# ---------------------------------------------------------------------------------------------
# Stack settings (CPU-safe)


def _version(*names: str) -> str | None:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _try(fn: Any) -> Any:
    try:
        value = fn()
    except Exception as exc:  # a flag absent on one stack is itself the finding
        return f"unavailable: {type(exc).__name__}: {exc}"[:200]
    return value if isinstance(value, (bool, int, float, str, type(None))) else str(value)


_INDUCTOR_KEYS = (
    "max_autotune", "max_autotune_pointwise", "max_autotune_gemm", "max_autotune_gemm_backends",
    "max_autotune_gemm_search_space", "coordinate_descent_tuning", "epilogue_fusion",
    "aggressive_fusion", "layout_optimization", "shape_padding", "comprehensive_padding",
    "freezing", "fx_graph_cache", "autotune_local_cache", "benchmark_epilogue_fusion",
    "combo_kernels", "split_reductions", "use_mixed_mm", "cpp_wrapper", "size_asserts",
    "triton.cudagraphs", "triton.cudagraph_trees", "triton.cudagraph_skip_dynamic_graphs",
    "triton.cudagraph_dynamic_shape_warn_limit", "triton.autotune_pointwise",
    "triton.persistent_reductions", "triton.enable_persistent_tma_matmul", "triton.cooperative_reductions",
)
_DYNAMO_KEYS = (
    "cache_size_limit", "recompile_limit", "accumulated_cache_size_limit",
    "accumulated_recompile_limit", "automatic_dynamic_shapes", "assume_static_by_default",
    "inline_inbuilt_nn_modules", "specialize_int", "specialize_float",
)
_ENV_PREFIXES = ("PYTORCH_", "TORCH", "TRITON_", "CUDA_", "CUBLAS", "CUDNN", "NVIDIA_", "CAE_")


def _config_value(module: Any, dotted: str) -> Any:
    obj = module
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def env_snapshot() -> dict[str, Any]:
    """Versions, backend flags and compiler config as this process sees them. Never initialises CUDA."""
    import torch

    b = torch.backends
    snap: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": _try(b.cudnn.version),
        "triton": _version("triton", "pytorch-triton"),
        "cublas_wheel": _version("nvidia-cublas", "nvidia-cublas-cu13", "nvidia-cublas-cu12"),
        "cudnn_wheel": _version("nvidia-cudnn-cu13", "nvidia-cudnn-cu12", "nvidia-cudnn"),
        "cuda_runtime_wheel": _version("nvidia-cuda-runtime", "nvidia-cuda-runtime-cu13",
                                       "nvidia-cuda-runtime-cu12"),
        "nccl_wheel": _version("nvidia-nccl-cu13", "nvidia-nccl-cu12"),
        "numpy": _version("numpy"),
    }
    flags: dict[str, Any] = {
        "float32_matmul_precision": _try(torch.get_float32_matmul_precision),
        "matmul.allow_tf32": _try(lambda: b.cuda.matmul.allow_tf32),
        "matmul.allow_bf16_reduced_precision_reduction":
            _try(lambda: b.cuda.matmul.allow_bf16_reduced_precision_reduction),
        "matmul.allow_fp16_reduced_precision_reduction":
            _try(lambda: b.cuda.matmul.allow_fp16_reduced_precision_reduction),
        "matmul.fp32_precision": _try(lambda: b.cuda.matmul.fp32_precision),
        "backends.fp32_precision": _try(lambda: getattr(b, "fp32_precision")),
        "cudnn.enabled": _try(lambda: b.cudnn.enabled),
        "cudnn.allow_tf32": _try(lambda: b.cudnn.allow_tf32),
        "cudnn.benchmark": _try(lambda: b.cudnn.benchmark),
        "cudnn.deterministic": _try(lambda: b.cudnn.deterministic),
        "cudnn.fp32_precision": _try(lambda: b.cudnn.fp32_precision),
        "sdp.flash": _try(b.cuda.flash_sdp_enabled),
        "sdp.mem_efficient": _try(b.cuda.mem_efficient_sdp_enabled),
        "sdp.math": _try(b.cuda.math_sdp_enabled),
        "sdp.cudnn": _try(b.cuda.cudnn_sdp_enabled),
        "sdp.priority_order": _try(lambda: [str(x) for x in torch._C._get_sdp_priority_order()]),
        "preferred_blas_library": _try(b.cuda.preferred_blas_library),
        "preferred_linalg_library": _try(b.cuda.preferred_linalg_library),
        "deterministic_algorithms": _try(torch.are_deterministic_algorithms_enabled),
        "num_threads": torch.get_num_threads(),
    }
    snap["flags"] = flags
    try:
        import torch._dynamo.config as dyn
        import torch._inductor as inductor
        import torch._inductor.config as ind

        snap["inductor"] = {k: _try(lambda k=k: _config_value(ind, k)) for k in _INDUCTOR_KEYS}
        snap["dynamo"] = {k: _try(lambda k=k: _config_value(dyn, k)) for k in _DYNAMO_KEYS}
        snap["compile_modes"] = {
            m: _try(lambda m=m: json.dumps(inductor.list_mode_options(m), sort_keys=True, default=str))
            for m in ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
        }
    except Exception as exc:
        snap["inductor"] = f"unavailable: {exc!r}"[:200]
    snap["env"] = {k: v for k, v in sorted(os.environ.items()) if k.startswith(_ENV_PREFIXES)}
    return snap


# ---------------------------------------------------------------------------------------------
# In-engine instrumentation


class Trace:
    """Raw per-call records, kept in memory and written at engine exit."""

    def __init__(self, out: Path, profile_calls: tuple[int, int] | None, max_batch: int | None,
                 *, profile_cuda: bool = False) -> None:
        self.out = out
        self.profile_cuda = profile_cuda  # only for a CUDA engine: stopping it synchronises the device
        self.records: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.profile_calls = profile_calls
        self.max_batch = max_batch
        self.ready_at: int | None = None  # calls made before the engine finished its warm-up
        self._prof: Any = None
        self._prof_thread: int | None = None
        self._prof_calls = 0
        self._flushed = False
        self.wrapper: Any = None          # the TimedEvaluator handed to the engine
        self.unwrapped_searches = 0       # searches that ended with another evaluator installed
        self.rechecks = 0                 # warm-ups after the first (the engine's health re-check)
        self._ledgers: list[Any] = []     # the innermost evaluators' own forward counters

    def mark_ready(self) -> None:
        """After the engine's first search warm-up: start counting, here and in the evaluator itself."""
        if self.ready_at is not None:
            # A later warm-up is the health re-check: it re-runs every shape and restarts the
            # evaluator's forward counter. It does not move the anchor; it is reported as itself.
            self.rechecks += 1
            return
        self.ready_at = len(self.records)
        self._ledgers = shape_ledgers(self.wrapper)
        for ledger in self._ledgers:
            ledger.start_counting()

    def search_returned(self, worker: Any) -> None:
        if self.wrapper is not None and getattr(worker, "_evaluator", None) is not self.wrapper:
            self.unwrapped_searches += 1
        self.search_ended()

    def begin(self, method: str, rows: int | None, live_rows: int | None) -> dict[str, Any]:
        with self.lock:
            i = len(self.records)
            rec: dict[str, Any] = {"i": i, "thread": threading.get_ident(), "method": method,
                                   "rows": rows, "live_rows": live_rows}
            self.records.append(rec)
        if self.ready_at is None:
            rec["pre_ready"] = True
        elif self.profile_calls is not None and i == self.ready_at + self.profile_calls[0]:
            self._start_profile()
        elif self._prof is not None and threading.get_ident() != self._prof_thread:
            # The search-end hook normally closes the window on its own thread first (each `go` runs
            # on a new thread, and the profiler's state is thread-local). Reaching here means it did
            # not: abandon the profile and say why, instead of a stop that fails.
            self._abandon_profile("the profiler could not be stopped on the thread that started it")
        rec["profiled"] = self._prof is not None
        if self._prof is not None:
            self._prof_calls += 1
        rec["t0"] = time.monotonic_ns()
        return rec

    def end(self, rec: dict[str, Any], t_end: int) -> None:
        rec["t_end"] = t_end
        if (self.profile_calls is not None and self.ready_at is not None and self._prof is not None
                and rec["i"] == self.ready_at + self.profile_calls[1]):
            self._stop_profile("window")

    def search_ended(self) -> None:
        """Called on the search's own thread as it returns: a window still open ends here, cleanly."""
        if self._prof is not None and threading.get_ident() == self._prof_thread:
            self._stop_profile("search_boundary")

    def _start_profile(self) -> None:
        import torch
        from torch.profiler import ProfilerActivity, profile

        acts = [ProfilerActivity.CPU]
        if self.profile_cuda and torch.cuda.is_available():
            acts.append(ProfilerActivity.CUDA)
        self._prof = profile(activities=acts)
        self._prof_thread = threading.get_ident()
        self._prof_calls = 0
        self._prof.start()

    def _abandon_profile(self, reason: str) -> None:
        self._prof = None
        Path(str(self.out) + ".kernels.json").write_text(json.dumps({"error": reason}))

    def _stop_profile(self, ended: str) -> None:
        prof, self._prof = self._prof, None
        prof.stop()
        rows = []
        for e in prof.key_averages():
            dev = getattr(e, "device_time_total", None)
            if dev is None:
                dev = getattr(e, "cuda_time_total", 0.0)
            self_dev = getattr(e, "self_device_time_total", None)
            if self_dev is None:
                self_dev = getattr(e, "self_cuda_time_total", 0.0)
            rows.append({"key": e.key, "count": int(e.count), "device_type": str(e.device_type),
                         "device_us": float(dev), "self_device_us": float(self_dev),
                         "cpu_us": float(e.cpu_time_total)})
        lo = (self.profile_calls or (0, 0))[0]
        # The calls actually profiled: the requested window, or up to the end of its search.
        Path(str(self.out) + ".kernels.json").write_text(json.dumps(
            {"calls": [lo, lo + self._prof_calls - 1], "requested": list(self.profile_calls or ()),
             "ended": ended, "events": rows, "split_us": kernel_split(rows)}, indent=1))

    def flush(self) -> None:
        if self._flushed:
            return
        self._flushed = True
        import torch

        # Evidence for a cpu run: the engine never initialised CUDA (this query does not either).
        Path(str(self.out) + ".cuda.json").write_text(json.dumps(
            {"cuda_initialized": bool(torch.cuda.is_initialized())}))
        # Did every forward after warm-up go through the wrapper? The evaluator's own count says.
        forwards = sum(sum(ledger.stop_counting().values()) for ledger in self._ledgers) if self._ledgers else None
        after = len(self.records) - self.ready_at if self.ready_at is not None else None
        Path(str(self.out) + ".check.json").write_text(json.dumps(
            {"unwrapped_searches": self.unwrapped_searches, "health_rechecks": self.rechecks,
             "wrapper_calls_after_ready": after,
             "evaluator_forwards_after_ready": forwards, "ledgers": len(self._ledgers)}))
        with self.lock, self.out.open("w") as fh:
            for rec in self.records:
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


def _device_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Device-side events only (kernels, memcpy, memset). A CPU op's self device time repeats the
    time of the kernels it launched, so summing it too would count eager kernels twice."""
    return [r for r in rows if not str(r.get("device_type", "")).endswith("CPU")
            and float(r["self_device_us"]) > 0]


def kernel_split(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Device time split into HtoD / DtoH copies and everything else (compute)."""
    split = {"htod": 0.0, "dtoh": 0.0, "dtod": 0.0, "compute": 0.0}
    for r in _device_rows(rows):
        key = r["key"]
        us = float(r["self_device_us"])
        if "HtoD" in key:
            split["htod"] += us
        elif "DtoH" in key:
            split["dtoh"] += us
        elif "DtoD" in key:
            split["dtod"] += us
        else:
            split["compute"] += us
    return split


class _TimedEvent:
    def __init__(self, event: Any, trace: Trace, rec: dict[str, Any]) -> None:
        self._event, self._trace, self._rec = event, trace, rec

    def synchronize(self) -> Any:
        t0 = time.monotonic_ns()
        out = self._event.synchronize()
        t1 = time.monotonic_ns()
        self._rec["wait_ns"] = self._rec.get("wait_ns", 0) + (t1 - t0)
        self._trace.end(self._rec, t1)
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._event, name)


def _rows_of(args: tuple[Any, ...]) -> int | None:
    if not args:
        return None
    first = args[0]
    if isinstance(first, int):
        return first
    shape = getattr(first, "shape", None)
    return int(shape[0]) if shape else None


class TimedEvaluator:
    """Forwards every attribute to the engine's evaluator; times its ``evaluate*`` calls."""

    def __init__(self, inner: Any, trace: Trace) -> None:
        self._inner = inner
        self._trace = trace

    @property
    def async_backend(self) -> Any:
        """Class-level too: ``async_safety`` walks ``async_backend`` properties to the evaluator that
        owns the buffers (poisoning / ``ensure_usable``); the wrapper must not end that walk."""
        return self._inner

    @property
    def accepts_live_rows(self) -> bool:
        """Forwarded explicitly: ``inference.accepts_live_rows`` reads the property from the CLASS,
        so ``__getattr__`` alone would hide it and the search would drop ``live_rows=``."""
        from chess_anti_engine.inference import accepts_live_rows

        return accepts_live_rows(self._inner)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr
        if name.startswith("evaluate"):
            def timed(*a: Any, **k: Any) -> Any:
                live = k.get("live_rows")
                rec = self._trace.begin(name, _rows_of(a), int(live) if live is not None else None)
                out = attr(*a, **k)
                t1 = time.monotonic_ns()
                rec["call_ns"] = t1 - rec["t0"]
                if not (isinstance(out, tuple) and out and hasattr(out[-1], "synchronize")):
                    self._trace.end(rec, t1)
                    return out
                parts: tuple[Any, ...] = out
                return (*parts[:-1], _TimedEvent(parts[-1], self._trace, rec))
            return timed
        return attr


def _chain(evaluator: Any) -> list[Any]:
    """The evaluator and every object under it along ``_inner`` / ``_eval`` (the UCI chain)."""
    out, ev = [], evaluator
    for _ in range(8):
        out.append(ev)
        nxt = next((ev.__dict__[k] for k in ("_inner", "_eval") if k in getattr(ev, "__dict__", {})), None)
        if nxt is None:
            break
        ev = nxt
    return out


def shape_ledgers(evaluator: Any) -> list[Any]:
    """The innermost evaluators' ``shape_ledger``: they note every forward they run."""
    # Instance attribute only: wrappers forward ``shape_ledger`` through ``__getattr__``, and the one
    # ledger would otherwise be counted once per wrapper.
    found = [getattr(ev, "__dict__", {}).get("shape_ledger") for ev in _chain(evaluator)]
    return [led for led in found if hasattr(led, "start_counting")]


def pads_to_buckets(evaluator: Any) -> bool | None:
    """Whether the evaluator chain pads forwards to the compiled bucket ladder (None: unknown)."""
    ev = evaluator
    for _ in range(8):
        if isinstance(getattr(type(ev), "pads_to_compiled_buckets", None), property):
            return bool(ev.pads_to_compiled_buckets)
        nxt = next((ev.__dict__[k] for k in ("_inner", "_eval") if k in getattr(ev, "__dict__", {})), None)
        if nxt is None:
            return None
        ev = nxt
    return None


def bucket_cap(max_batch: int | None, pads: bool | None) -> int | None:
    """The cap to bucket the shape histogram with: only when the evaluator really pads (eager
    evaluators forward exact counts, so their rows are reported as they are)."""
    return max_batch if pads else None


def _stub_forward(model: Any) -> None:
    """Replace ``model.forward`` with its batch-1 output expanded to each batch (CPU-side timing)."""
    from torch.utils._pytree import tree_map

    real = model.forward
    cache: dict[str, Any] = {}

    def forward(x: Any, *a: Any, **k: Any) -> Any:
        if "out" not in cache:
            cache["out"] = tree_map(lambda t: t.detach() if hasattr(t, "detach") else t,
                                    real(x[:1], *a, **k))
        n = int(x.shape[0])
        return tree_map(lambda t: t.expand(n, *t.shape[1:]) if getattr(t, "ndim", 0) >= 1 else t,
                        cache["out"])

    model.forward = forward


def engine_main(argv: list[str]) -> int:
    """Child: the real UCI engine with the evaluator it hands to its search wrapped."""
    p = argparse.ArgumentParser(prog="search_stage_timing engine")
    p.add_argument("--calls-out", required=True)
    p.add_argument("--no-trace", action="store_true")
    p.add_argument("--stub-forward", action="store_true")
    p.add_argument("--kernel-profile-calls", default=None)
    p.add_argument("--profile-cuda", action="store_true")
    p.add_argument("uci_args", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    uci_args = a.uci_args[1:] if a.uci_args[:1] == ["--"] else a.uci_args
    out = Path(a.calls_out)

    import chess_anti_engine.uci.__main__ as uci

    installed: list[Trace] = []
    if a.stub_forward:
        real_load = uci._load_models

        def load(*la: Any, **lk: Any) -> Any:
            models = real_load(*la, **lk)
            for m in models:
                _stub_forward(m)
            return models
        uci._load_models = load
    if not a.no_trace:
        real_build = uci._build_engine
        profile = None
        if a.kernel_profile_calls:
            lo, hi = (int(v) for v in a.kernel_profile_calls.split(":"))
            profile = (lo, hi)

        import chess_anti_engine.uci.search as search_mod

        real_run = search_mod.SearchWorker.run

        def run(self: Any, *ra: Any, **rk: Any) -> Any:
            try:
                return real_run(self, *ra, **rk)
            finally:
                # On the search's own thread: identity check, and an open profile window closes here.
                for tr in installed:
                    tr.search_returned(self)
        search_mod.SearchWorker.run = run

        def build(*ba: Any, **bk: Any) -> Any:
            trace = Trace(out, profile, bk.get("max_batch"), profile_cuda=a.profile_cuda)
            # The cap the engine really built with (any spelling of --max-batch, or its default).
            Path(str(out) + ".meta.json").write_text(json.dumps(
                {"max_batch": bk.get("max_batch"), "pads_to_buckets": pads_to_buckets(bk["evaluator"])}))
            installed.append(trace)
            bk["evaluator"] = trace.wrapper = TimedEvaluator(bk["evaluator"], trace)
            Path(str(out) + ".env.json").write_text(json.dumps(env_snapshot(), indent=1, sort_keys=True))
            engine = real_build(*ba, **bk)
            warm = engine.warmup_search

            def warmup_search(*wa: Any, **wk: Any) -> Any:
                try:
                    return warm(*wa, **wk)
                finally:
                    trace.mark_ready()
            engine.warmup_search = warmup_search
            return engine
        uci._build_engine = build
    else:
        Path(str(out) + ".env.json").write_text(json.dumps(env_snapshot(), indent=1, sort_keys=True))

    def flush() -> None:
        for t in installed:
            t.flush()

    atexit.register(flush)
    real_exit = uci._hard_exit

    def hard_exit(rc: int) -> None:
        flush()
        real_exit(rc)
    uci._hard_exit = hard_exit
    sys.argv = ["chess_anti_engine.uci", *uci_args]
    try:
        return int(uci.main() or 0)
    finally:
        flush()


# ---------------------------------------------------------------------------------------------
# Driver and summary


def _parse_info(lines: list[str]) -> dict[str, int]:
    found: dict[str, int] = {}
    for line in lines:
        if not line.startswith("info "):
            continue
        parts = line.split()
        for key in ("nodes", "nps", "time"):
            if key in parts:
                idx = parts.index(key)
                if idx + 1 < len(parts) and parts[idx + 1].lstrip("-").isdigit():
                    found[key] = int(parts[idx + 1])
    return found


def drive(cmd: list[str], env: dict[str, str], fens: list[str], *, nodes: int, reps: int,
          warmup: int, ready_timeout_s: float, search_timeout_s: float) -> dict[str, Any]:
    from chess_anti_engine.uci.subprocess_client import LineReader, send_line

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env)
    reader = LineReader(proc)
    transcript: list[str] = []
    searches: list[dict[str, Any]] = []
    try:
        t_launch = time.monotonic_ns()
        send_line(proc, "uci")
        transcript += reader.read_until("uciok", timeout_s=ready_timeout_s)
        send_line(proc, "isready")
        transcript += reader.read_until("readyok", timeout_s=ready_timeout_s)
        ready_s = (time.monotonic_ns() - t_launch) / 1e9
        plan = [(-1 - w, fens[w % len(fens)]) for w in range(warmup)]
        plan += [(r, fen) for r in range(reps) for fen in fens]
        for rep, fen in plan:
            send_line(proc, "ucinewgame")
            send_line(proc, f"position fen {fen}")
            t_go = time.monotonic_ns()
            send_line(proc, f"go nodes {nodes}")
            lines = reader.read_until("bestmove", timeout_s=search_timeout_s)
            t_best = time.monotonic_ns()
            transcript += lines
            info = _parse_info(lines)
            best = next(ln for ln in lines if ln.startswith("bestmove ")).split()[1]
            searches.append({"rep": rep, "fen": fen, "go_ns": t_go, "bestmove_ns": t_best,
                             "wall_s": (t_best - t_go) / 1e9, "bestmove": best, **info})
        send_line(proc, "quit")
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    bad = [ln for ln in transcript if any(m in ln for m in ("search error:", "bestmove_fallback_used=",
                                                             "engine load failed:"))]
    if bad:
        raise SystemExit("engine reported an error:\n" + "\n".join(bad[:10]))
    return {"ready_s": ready_s, "searches": searches, "transcript": transcript, "returncode": proc.returncode}


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    s = sorted(values)
    return {"n": len(s), "sum": float(sum(s)), "mean": float(statistics.fmean(s)),
            "median": float(statistics.median(s)), "p95": float(s[min(len(s) - 1, int(0.95 * len(s)))])}


def derive_stages(records: list[dict[str, Any]], searches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per call, in microseconds: ``between`` (gap since the previous call on the same thread in the
    same search; None for a search's first call), ``call`` and ``wait``. Tagged with its search."""
    out: list[dict[str, Any]] = []
    done = sorted((r for r in records if "t_end" in r), key=lambda r: r["t0"])
    for k, s in enumerate(searches):
        last_end: dict[int, int] = {}
        for r in done:
            if not s["go_ns"] <= r["t0"] <= s["bestmove_ns"]:
                continue
            prev = last_end.get(r["thread"])
            out.append({
                "search": k, "i": r["i"], "thread": r["thread"], "t0": r["t0"], "rows": r.get("rows"),
                "live_rows": r.get("live_rows"), "method": r["method"], "profiled": bool(r.get("profiled")),
                "between": None if prev is None else max(0, r["t0"] - prev) / 1e3,
                "call": r["call_ns"] / 1e3,
                "wait": r.get("wait_ns", 0) / 1e3,
                # Return of the call to the start of its wait; zero for a synchronous entry.
                "overlap": max(0, (r["t_end"] - r.get("wait_ns", 0)) - (r["t0"] + r["call_ns"])) / 1e3,
            })
            last_end[r["thread"]] = r["t_end"]
    return out


def summarize(records: list[dict[str, Any]], searches: list[dict[str, Any]],
              max_batch: int | None = None) -> dict[str, Any]:
    """``max_batch``: the bucket cap when the evaluator pads to the compiled ladder; None when it
    forwards exact counts (eager), and then the bucket histogram is the exact rows."""
    from chess_anti_engine.inference import compiled_forward_rows

    calls = derive_stages(records, searches)
    per_search = []
    timed: list[dict[str, Any]] = []
    for k, s in enumerate(searches):
        inside = [c for c in calls if c["search"] == k]
        profiled = any(c["profiled"] for c in inside)
        entry = {k: s.get(k) for k in ("rep", "fen", "nodes", "nps", "wall_s", "bestmove")}
        entry.update({"calls": len(inside), "profiled": profiled,
                      "calling_threads": len({c["thread"] for c in inside}),
                      "rows": sum(c["rows"] or 0 for c in inside),
                      "live_rows": sum(c["live_rows"] or 0 for c in inside)})
        for st in STAGES:
            entry[f"{st}_s"] = sum((c[st] or 0.0) for c in inside) / 1e6
        entry["residual_s"] = float(s.get("wall_s") or 0.0) - sum(float(entry[f"{st}_s"] or 0.0) for st in STAGES)
        per_search.append(entry)
        if s["rep"] >= 0 and not profiled:
            timed.extend(inside)
    timed_searches = [e for e in per_search if e["rep"] >= 0 and not e["profiled"]]
    hist: dict[str, int] = {}
    raw_hist: dict[str, int] = {}  # rows exactly as the search passed them
    for c in timed:
        if c["rows"] is not None:
            raw_hist[str(c["rows"])] = raw_hist.get(str(c["rows"]), 0) + 1
            key = str(compiled_forward_rows(c["rows"], max_batch) if max_batch else c["rows"])
            hist[key] = hist.get(key, 0) + 1
    nodes = sum(e["nodes"] or 0 for e in timed_searches)
    wall = sum(e["wall_s"] or 0.0 for e in timed_searches)
    stage_s = {st: sum((c[st] or 0.0) for c in timed) / 1e6 for st in STAGES}
    residual = sum(e["residual_s"] for e in timed_searches)
    return {
        "searches": per_search,
        "timed": {
            "searches": len(timed_searches), "nodes": nodes, "wall_s": wall,
            "nps_wall": nodes / wall if wall else None,
            "nps_engine_mean": statistics.fmean([e["nps"] for e in timed_searches if e.get("nps")])
            if any(e.get("nps") for e in timed_searches) else None,
            "calls": len(timed),
            "methods": sorted({c["method"] for c in timed}),
            "stage_us_per_call": {st: _stats([c[st] for c in timed if c[st] is not None]) for st in STAGES},
            "stage_s": stage_s,
            "stage_share_of_wall": {st: stage_s[st] / wall if wall else None for st in STAGES},
            "residual_s": residual,
            "residual_share_of_wall": residual / wall if wall else None,
            "rows_per_call": _stats([float(c["rows"]) for c in timed if c["rows"] is not None]),
            "live_rows_per_call": _stats([float(c["live_rows"]) for c in timed if c["live_rows"] is not None]),
            "bucket_rows_histogram": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
            "rows_histogram": dict(sorted(raw_hist.items(), key=lambda kv: int(kv[0]))),
        },
    }


def _engine_flag_values(engine_args: list[str], flag: str) -> list[str]:
    """Every value given for ``flag`` in either spelling (``--flag V`` or ``--flag=V``)."""
    values = []
    for j, arg in enumerate(engine_args):
        if arg == flag and j + 1 < len(engine_args):
            values.append(engine_args[j + 1])
        elif arg.startswith(flag + "="):
            values.append(arg.split("=", 1)[1])
    return values


def _refuse_engine_args(engine_args: list[str]) -> None:
    """Engine flags that would bypass the gate or leave the measured configuration."""
    for arg in engine_args:
        flag = arg.split("=", 1)[0]
        if flag in ("--device", "--devices"):
            raise SystemExit(f"{arg!r} in --engine-arg: pass the device as --device, which the GPU gate checks")
    # Production UCI defaults, and the only configuration the stage model is valid for: one walker
    # (concurrent walkers overlap their calls on one wall clock) and no eval cache (the cache answers
    # calls without a forward, and the wrapper sits above it).
    for flag, allowed in (("--walkers", "1"), ("--eval-cache-entries", "0")):
        bad = [v for v in _engine_flag_values(engine_args, flag) if v.strip() != allowed]
        if bad:
            raise SystemExit(f"{flag} {bad[0]} in --engine-arg: this measures the UCI default "
                             f"{flag} {allowed} only")


# Above this share of the timed wall, time is going where no stage sees it: the run is invalid.
DEFAULT_MAX_RESIDUAL_SHARE = 0.10
# Stage sums may exceed a search's wall only by clock granularity.
_OVERLAP_TOLERANCE = (0.005, 1e-4)  # (relative, absolute seconds)


_CHECK_KEYS = ("unwrapped_searches", "health_rechecks", "wrapper_calls_after_ready",
               "evaluator_forwards_after_ready", "ledgers")


def read_checks(path: Path) -> dict[str, Any] | None:
    """The engine child's check file, or None when it is missing or unreadable (never an exception)."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _is_count(v: Any, minimum: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= minimum


def _bad_check_values(checks: dict[str, Any]) -> dict[str, Any]:
    """Check fields whose value is not a plain integer in range (null, str, bool, float, negative...)."""
    # ledgers == 0 is a plain integer with its own reason ("no evaluator forward counter").
    minimum = {"unwrapped_searches": 0, "health_rechecks": 0, "ledgers": 0,
               "wrapper_calls_after_ready": 1, "evaluator_forwards_after_ready": 1}
    return {k: checks[k] for k, lo in minimum.items() if not _is_count(checks[k], lo)}


def validate(result: dict[str, Any], checks: dict[str, Any] | None, max_residual_share: float) -> list[str]:
    """Why this run's stage attribution cannot be trusted (empty: valid)."""
    reasons = []
    for k, e in enumerate(result["searches"]):
        if e.get("calling_threads", 0) > 1:
            reasons.append(f"search {k} called the evaluator from {e['calling_threads']} threads (walkers > 1): "
                           "overlapping calls cannot share one wall clock")
        wall = float(e.get("wall_s") or 0.0)
        staged = sum(float(e.get(f"{st}_s") or 0.0) for st in STAGES)
        rel, absolute = _OVERLAP_TOLERANCE
        if staged > wall * (1 + rel) + absolute:
            reasons.append(f"search {k}: stages sum to {staged:.6f} s, more than its wall {wall:.6f} s "
                           "(overlapping attribution)")
    share = result["timed"].get("residual_share_of_wall")
    if share is not None and share > max_residual_share:
        reasons.append(f"unexplained residual is {share:.1%} of the timed wall (limit {max_residual_share:.0%})")
    # Fail closed: without the engine's own checks nothing proves every call was timed.
    missing = None if checks is None else [k for k in _CHECK_KEYS if k not in checks]
    if checks is None:
        reasons.append("calls.jsonl.check.json is missing or unreadable: the engine's wrapper-identity and "
                       "forward-count checks cannot be confirmed")
    elif missing:
        reasons.append(f"calls.jsonl.check.json is incomplete (missing {missing}): the engine's checks "
                       "cannot be confirmed")
    elif bad := _bad_check_values(checks):
        reasons.append(f"calls.jsonl.check.json has invalid values {bad}: the engine's checks cannot be "
                       "confirmed")
    else:
        if checks.get("health_rechecks"):
            reasons.append(f"the engine ran {checks['health_rechecks']} health re-check(s) during the run (after "
                           "fallback moves): it re-warms every shape and restarts the evaluator's forward "
                           "counter, so the forward-count check cannot be read")
        if checks.get("unwrapped_searches"):
            reasons.append(f"{checks['unwrapped_searches']} search(es) ran on an evaluator other than the "
                           "wrapper (a rebuild or health re-check replaced it): their calls were not timed")
        if not checks.get("ledgers"):
            reasons.append("no evaluator forward counter was found under the wrapper")
        elif (not checks.get("health_rechecks")
              and checks.get("wrapper_calls_after_ready") != checks.get("evaluator_forwards_after_ready")):
            reasons.append(f"the wrapper timed {checks.get('wrapper_calls_after_ready')} calls but the evaluator "
                           f"ran {checks.get('evaluator_forwards_after_ready')} forwards after warm-up")
    return reasons


def run_main(a: argparse.Namespace) -> int:
    _refuse_engine_args(a.engine_arg)
    require_gpu_idle("search_stage_timing", allow_reason=a.allow_busy_gpu, device=a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: every run gets its own directory")
    calls = out / "calls.jsonl"
    engine_args = ["--checkpoint", a.checkpoint, "--device", a.device, *a.engine_arg]
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "engine", "--calls-out", str(calls)]
    if a.no_trace:
        cmd.append("--no-trace")
    if a.stub_forward:
        cmd.append("--stub-forward")
    if a.kernel_profile_calls:
        cmd += ["--kernel-profile-calls", a.kernel_profile_calls]
        if a.device != "cpu":
            cmd.append("--profile-cuda")
    cmd += ["--", *engine_args]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH", "")]))
    fens: list[str] = [str(f) for f in a.fen] if a.fen else list(DEFAULT_FENS)
    driven = drive(cmd, env, fens, nodes=a.nodes, reps=a.reps, warmup=a.warmup,
                   ready_timeout_s=a.ready_timeout, search_timeout_s=a.search_timeout)
    (out / "transcript.txt").write_text("\n".join(driven["transcript"]) + "\n")
    raw = calls.read_text() if calls.exists() else ""
    records = [] if a.no_trace else [json.loads(ln) for ln in raw.splitlines() if ln]
    if not a.no_trace and not records:
        raise SystemExit("the engine's search made no evaluator call through the wrapper: "
                         "the instrumentation did not take effect")
    meta = out / "calls.jsonl.meta.json"
    meta_d = json.loads(meta.read_text()) if meta.exists() else {}
    max_batch = meta_d.get("max_batch")
    pads = meta_d.get("pads_to_buckets")
    result: dict[str, Any] = {
        "label": a.label, "cmd": cmd, "ready_s": driven["ready_s"], "nodes": a.nodes, "reps": a.reps,
        "warmup": a.warmup, "traced": not a.no_trace, "stub_forward": a.stub_forward,
        "engine_returncode": driven["returncode"],
        "env": json.loads((out / "calls.jsonl.env.json").read_text())
        if (out / "calls.jsonl.env.json").exists() else None,
        "max_batch": max_batch, "pads_to_buckets": pads,
        "engine_cuda_initialized": json.loads((out / "calls.jsonl.cuda.json").read_text())["cuda_initialized"]
        if (out / "calls.jsonl.cuda.json").exists() else None,
        **summarize(records, driven["searches"], bucket_cap(max_batch, pads)),
    }
    kern = out / "calls.jsonl.kernels.json"
    kern_data = json.loads(kern.read_text()) if kern.exists() else None
    # Every reason is collected before the one summary.json write, so it always carries ``valid``.
    reasons: list[str] = []
    if kern_data is not None and "error" in kern_data:
        reasons.append(f"--kernel-profile-calls: {kern_data['error']}")
    elif kern_data is not None:
        result["kernel_split_us"] = kern_data["split_us"]
    if a.kernel_profile_calls and not kern.exists():
        reasons.append("--kernel-profile-calls was given but no profile was written: the window "
                       "was never reached after the engine's warm-up")
    checks = read_checks(out / "calls.jsonl.check.json")
    if not a.no_trace:
        reasons += validate(result, checks, a.max_residual_share)
    result.update({"checks": checks, "valid": not reasons, "invalid_reasons": reasons})
    (out / "summary.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    if reasons:
        raise SystemExit("run is INVALID (summary.json and calls.jsonl kept):\n  - " + "\n  - ".join(reasons))
    t: dict[str, Any] = result["timed"]
    print(json.dumps({"label": a.label, "ready_s": round(result["ready_s"], 2), "nps_wall": t["nps_wall"],
                      "calls": t["calls"], "methods": t["methods"],
                      "us_per_call_mean": {k: v.get("mean") for k, v in t["stage_us_per_call"].items()},
                      "residual_share_of_wall": t["residual_share_of_wall"],
                      # Verified equal on CPU only so far: the first GPU run must show these two equal.
                      "forward_count_check": {
                          "wrapper_calls_after_ready": (checks or {}).get("wrapper_calls_after_ready"),
                          "evaluator_forwards_after_ready": (checks or {}).get("evaluator_forwards_after_ready"),
                          "note": "equality verified on CPU only; confirm it on the first CUDA run"},
                      "kernel_split_us": result.get("kernel_split_us")}, indent=1))
    return 0


# ---------------------------------------------------------------------------------------------
# Owner-thread hop and comparison


class _NoopEvaluator:
    n_slots = 2
    max_batch = 1024

    def evaluate_inplace_async(self, bsz: int, *, slot: int = 0, **_kw: Any) -> tuple[Any, Any, None]:
        return bsz, slot, None


def hop_main(a: argparse.Namespace) -> int:
    from chess_anti_engine.inference_dispatcher import CUDAOwnerDispatcher

    disp = CUDAOwnerDispatcher(_NoopEvaluator())
    try:
        for _ in range(a.warmup):
            disp.evaluate_inplace_async(256, slot=0)
        samples = []
        for _ in range(a.calls):
            t0 = time.perf_counter_ns()
            disp.evaluate_inplace_async(256, slot=0)
            samples.append((time.perf_counter_ns() - t0) / 1e3)
    finally:
        disp.close()
    res = {"python": sys.version.split()[0], "calls": a.calls, "hop_us": _stats(samples)}
    if a.out:
        Path(a.out).write_text(json.dumps({**res, "raw_us": samples}) + "\n")
    print(json.dumps(res, indent=1))
    return 0


def _per_call_means(summary: dict[str, Any]) -> dict[str, float]:
    """Each stage's total and the residual, per call, so the parts add up to ``wall_per_call``."""
    t = summary["timed"]
    calls = t["calls"] or 0

    def per_call(seconds: float) -> float:
        return seconds * 1e6 / calls if calls else 0.0

    means = {st: per_call(float(t["stage_s"][st])) for st in STAGES}
    means["residual_per_call"] = per_call(float(t["residual_s"]))
    means["wall_per_call"] = per_call(float(t["wall_s"]))
    means["nps_wall"] = float(t["nps_wall"] or 0.0)
    return means


def compare(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack gap per stage against the spread of each stack's own runs (old/new/new/old)."""
    if len(old) < 2 or len(new) < 2:
        raise SystemExit("compare needs two runs per stack (old/new/new/old)")
    o = [_per_call_means(s) for s in old]
    n = [_per_call_means(s) for s in new]
    out: dict[str, Any] = {}
    for key in (*STAGES, "residual_per_call", "wall_per_call", "nps_wall"):
        ov, nv = [x[key] for x in o], [x[key] for x in n]
        gap = statistics.fmean(nv) - statistics.fmean(ov)
        spread = max(max(ov) - min(ov), max(nv) - min(nv))
        out[key] = {"old": ov, "new": nv, "gap": gap, "within_stack_spread": spread,
                    "resolved": abs(gap) > spread}
    ks = [s.get("kernel_split_us") for s in (*old, *new)]
    if all(ks):
        out["kernel_split_us"] = {"old": ks[: len(old)], "new": ks[len(old):]}
    return out


def _kernel_us_per_call(kern: dict[str, Any]) -> tuple[dict[str, float], float]:
    lo, hi = kern["calls"]
    n = hi - lo + 1
    dev = _device_rows(kern["events"])
    per = {e["key"]: float(e["self_device_us"]) / n for e in dev}
    launches = sum(int(e["count"]) for e in dev if "Memcpy" not in e["key"] and "Memset" not in e["key"])
    return per, launches / n


def compare_kernels(old: list[dict[str, Any]], new: list[dict[str, Any]], top: int = 25) -> dict[str, Any]:
    """Per-call device time per kernel name, stack means, the largest differences first."""
    o = [_kernel_us_per_call(k) for k in old]
    n = [_kernel_us_per_call(k) for k in new]
    keys = set().union(*(per for per, _ in (*o, *n)))

    def mean(rows: list[tuple[dict[str, float], float]], key: str) -> float:
        return statistics.fmean(per.get(key, 0.0) for per, _ in rows)

    diffs: list[dict[str, Any]] = [{"kernel": k, "old_us": mean(o, k), "new_us": mean(n, k),
                                    "delta_us": mean(n, k) - mean(o, k)} for k in keys]
    diffs.sort(key=lambda d: -abs(float(d["delta_us"])))
    return {"kernel_launches_per_call": {"old": [x for _, x in o], "new": [x for _, x in n]},
            "largest_differences_us_per_call": diffs[:top]}


def compare_main(a: argparse.Namespace) -> int:
    dirs = [Path(p) for p in a.runs]
    runs = [json.loads((d / "summary.json").read_text()) for d in dirs]
    # Only an explicit pass counts: a summary without ``valid`` was never validated.
    invalid = [str(d) for d, r in zip(dirs, runs) if r.get("valid") is not True]
    if invalid:
        raise SystemExit(f"invalid runs cannot be compared: {invalid} (see invalid_reasons in each summary)")
    res = compare([runs[0], runs[3]], [runs[1], runs[2]])
    kerns = [d / "calls.jsonl.kernels.json" for d in dirs]
    if all(k.exists() for k in kerns):
        loaded = [json.loads(k.read_text()) for k in kerns]
        res["kernels"] = compare_kernels([loaded[0], loaded[3]], [loaded[1], loaded[2]])
    print(json.dumps(res, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["engine"]:
        return engine_main(argv[1:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="drive the real engine and bank per-call stage timings")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--device", required=True, help="the engine's --device (cpu passes the gate unprobed)")
    r.add_argument("--out", required=True, help="a new, empty directory for this run")
    r.add_argument("--label", default="")
    r.add_argument("--nodes", type=int, default=20000)
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--warmup", type=int, default=1, help="untimed searches after readyok")
    r.add_argument("--fen", action="append", default=None, help="repeatable; default: three positions")
    r.add_argument("--engine-arg", action="append", default=[],
                   help="passed to the engine verbatim (repeat; use --engine-arg=--flag for dashes)")
    r.add_argument("--no-trace", action="store_true", help="no wrapper: nps only, to price the wrapper")
    r.add_argument("--stub-forward", action="store_true", help="instant forward: CPU side only")
    r.add_argument("--kernel-profile-calls", default=None, metavar="A:B")
    r.add_argument("--max-residual-share", type=float, default=DEFAULT_MAX_RESIDUAL_SHARE,
                   help="unexplained wall share above which the run is invalid (default %(default)s)")
    r.add_argument("--ready-timeout", type=float, default=900.0)
    r.add_argument("--search-timeout", type=float, default=600.0)
    add_allow_busy_gpu_argument(r)
    h = sub.add_parser("hop", help="owner-thread round trip around a no-op evaluator (CPU)")
    h.add_argument("--calls", type=int, default=20000)
    h.add_argument("--warmup", type=int, default=2000)
    h.add_argument("--out", default=None)
    sub.add_parser("env", help="print versions, backend flags and compiler config (CPU)")
    c = sub.add_parser("compare", help="four run directories, old/new/new/old")
    c.add_argument("runs", nargs=4)
    a = p.parse_args(argv)
    if a.cmd == "run":
        if a.nodes < 1 or a.reps < 1 or a.warmup < 0:
            raise SystemExit("--nodes and --reps must be >= 1, --warmup >= 0")
        return run_main(a)
    if a.cmd == "hop":
        return hop_main(a)
    if a.cmd == "env":
        print(json.dumps(env_snapshot(), indent=1, sort_keys=True))
        return 0
    return compare_main(a)


if __name__ == "__main__":
    raise SystemExit(main())
