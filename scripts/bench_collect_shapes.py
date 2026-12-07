#!/usr/bin/env python3
"""Compare finite collect shapes in separate, GPU-gated processes.

A warm-up can precede the measurement window for worker spawn, model load,
and graph capture. Only completed steps inside the window count. Workers stop
at a step boundary, so budget startup, warm-up, measurement and cleanup time.
Each cell writes unsealed scratch output.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chess_anti_engine.simple_rl.collect import CollectSettings


SCRIPT = Path(__file__).resolve()
SHAPES = {"1x128": (1, 128), "1x384": (1, 384), "1x768": (1, 768),
          "2x384": (2, 384), "3x256": (3, 256), "6x128": (6, 128),
          "6x128s": (6, 128), "8x128s": (8, 128), "12x128s": (12, 128), "6x256s": (6, 256),
          "6x128c": (6, 128), "8x128c": (8, 128), "12x128c": (12, 128), "16x128c": (16, 128),
          "12x64c": (12, 64)}
COALESCED_CELLS = frozenset(cell for cell in SHAPES if cell.endswith("c"))
SHARED_CELLS = COALESCED_CELLS | {cell for cell in SHAPES if cell.endswith("s")}
CELLS = (*SHAPES, "ceiling")


def cell_command(args: argparse.Namespace, cell: str) -> list[str]:
    output = args.output_dir if args.cell else args.output_dir / cell
    cmd = [sys.executable, "-B", str(SCRIPT), "--cell", cell,
           "--checkpoint", str(args.checkpoint.resolve()), "--openings-dir", str(args.openings_dir.resolve()),
           "--run-config", str(args.run_config.resolve()), "--output-dir", str(output.absolute()),
           "--seconds", str(args.seconds), "--device", args.device, "--threads", str(args.threads),
           "--warmup-seconds", str(args.warmup_seconds),
           "--generation", str(args.generation)]
    if args.games is not None:
        cmd += ["--games", str(args.games)]
    if args.auto_eval_max_batch:
        cmd += ["--auto-eval-max-batch"]
    return cmd


def settings_from_run(args: argparse.Namespace, cell_dir: Path, pinned: dict[str, Any]) -> CollectSettings:
    from chess_anti_engine.utils.claimable_outcome import recorded_collect_draw_rule
    from scripts import simple_rl_loop as loop

    # Start from the real CLI defaults, including the migration for older runs
    # that played claimable draws when a tablebase path was supplied.
    a = loop.parser().parse_args(["collect", "--run-dir", str(cell_dir), "--openings-dir", str(args.openings_dir),
                                  "--generation", str(args.generation)])
    if pinned.get("collect_from"):
        raise ValueError("run_config.json describes a reference collect, which does no search")
    for key, value in {**loop.ADDED_SINCE_PINNING, **pinned}.items():
        if hasattr(a, key):
            setattr(a, key, value)
    a.draw_rule = recorded_collect_draw_rule(pinned)
    a.collect_procs, a.concurrency = SHAPES.get(args.cell, SHAPES["1x128"])
    a.collect_evaluator = "shared" if args.cell in SHARED_CELLS else "per-process"
    a.collect_coalesce_rows = -1 if args.cell in COALESCED_CELLS else 0
    a.collect_coalesce_wait_ms = loop.ADDED_SINCE_PINNING["collect_coalesce_wait_ms"]
    a.device, a.collect_devices = args.device, None
    if args.games is not None:
        a.games = args.games
    if args.auto_eval_max_batch:
        a.eval_max_batch = None
    if args.cell != "ceiling" and int(a.games) < a.collect_procs * a.concurrency:
        raise ValueError("increase --games to give every worker at least its concurrency in openings")
    return loop.collect_settings(a)


def collect_rates(result: dict[str, Any], trace: Path) -> dict[str, Any]:
    procs = sorted(result["procs"], key=lambda r: (r["finished"], r["proc"]))
    owner = result.get("shared_owner")
    start, deadline = result["started"], result["deadline"]
    seconds = deadline - start
    windows = {}
    for worker in procs:
        since = worker.get("since")
        lo, hi = start if since is None else since, worker["through"]
        if hi is not None and hi > lo:
            windows[worker["proc" if owner else "pid"]] = (lo, hi, worker)
    live = dict.fromkeys(windows, 0)
    rows = calls = forwards = forwarded = batches = captures = 0
    busy = wait_seconds = 0.0
    span_totals: dict[str, float] = {}
    if owner:
        trace = Path(owner["requests"])
    with trace.open() as f:
        for line in f:
            call = json.loads(line)
            is_batch = call.get("kind") == "batch"
            is_request = call.get("kind") == "request"
            if owner:
                t = call["finished"]
                if not is_request:
                    busy += max(0.0, min(t, deadline) - max(call["started"], start))
                if is_batch:
                    if start <= t < deadline:
                        forwards += call["chunks"]
                        forwarded += call["forward_rows"]
                    if start <= call["started"] and t < deadline:
                        batches += 1
                        captures += call.get("graph_captures", 0)
                        span_totals["service_seconds"] = span_totals.get("service_seconds", 0.0) + t - call["started"]
                        for span, duration in call.items():
                            if span.endswith("_seconds"):
                                span_totals[span] = span_totals.get(span, 0.0) + duration
                    continue
                worker_id = call["proc"]
            else:
                t = call["t"]
                worker_id = call["pid"]
            if not is_request and start <= t < deadline:
                forwards += call["chunks"]
                forwarded += call["call_rows"]
            window = windows.get(worker_id)
            if window is not None and window[0] <= t < window[1]:
                rows += call["call_rows"]
                live[worker_id] += call["live_rows"]
                calls += 1
                if owner:
                    wait_seconds += call["started"] - call["submitted"]
    timing = ({"owner_busy_fraction": busy / seconds,
               "mean_request_wait_seconds": wait_seconds / calls if calls else None,
               "owner_batches_timed": batches, "owner_graph_captures_timed": captures,
               "owner_mean_spans_seconds": {key.removesuffix("_seconds"): total / batches
                                            for key, total in span_totals.items()}}
              if owner else {})
    # Each worker counts only completed steps in its own window. Physical
    # forwards use the common cell window, since a batch can serve several workers.
    search_rates = {f"{metric}_per_s": (sum(worker[metric] / (hi - lo) for lo, hi, worker in windows.values())
                                        if windows else None) for metric in ("plies", "simulations")}
    return {**result, **timing, **search_rates, "window_seconds": seconds, "workers_measured": len(windows),
            "live_evaluated_rows_per_s": (sum(live[w] / (hi - lo) for w, (lo, hi, _) in windows.items())
                                          if windows else None),
            "padded_forward_rows_per_s": forwarded / seconds, "gpu_forwards_per_s": forwards / seconds,
            "mean_eval_batch_size": forwarded / forwards if forwards else None,
            "mean_evaluator_request_size": rows / calls if calls else None,
            "finish_order": [p["proc"] for p in procs]}


def gpu_ceiling(checkpoint: Path, settings: CollectSettings, seconds: float, warmup_seconds: float) -> dict[str, Any]:
    import torch

    from chess_anti_engine.encoding import input_plane_count
    from chess_anti_engine.inference import _forward_no_grad, _policy_output_full
    from chess_anti_engine.simple_rl.collect import COLLECT_CUDA_GRAPH_MAX_ROWS, realised_eval_chunk_rows
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    rows = realised_eval_chunk_rows(settings)
    device = settings.device
    warm_until = time.monotonic() + warmup_seconds
    model = load_model_from_checkpoint(checkpoint, device=device).eval()
    x = torch.zeros((rows, input_plane_count(getattr(model, "input_extra_features", None)), 8, 8), device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    def forward() -> tuple[torch.Tensor, torch.Tensor]:
        out = _forward_no_grad(model, x, device=device, use_amp=True, amp_dtype="bfloat16")
        return _policy_output_full(out).detach().float(), out["wdl"].detach().float()

    graph = None
    with torch.cuda.device(device), torch.cuda.stream(stream):
        for _ in range(3):
            forward()
        stream.synchronize()
        if rows <= COLLECT_CUDA_GRAPH_MAX_ROWS:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = forward()
            graph.replay()
            stream.synchronize()
            assert captured[0].shape[0] == rows
        while time.monotonic() < warm_until:
            if graph is not None:
                graph.replay()
            else:
                forward()
            stream.synchronize()
        started = time.monotonic()
        forwards = 0
        while time.monotonic() - started < seconds:
            for _ in range(32):
                if graph is not None:
                    graph.replay()
                else:
                    forward()
            stream.synchronize()
            forwards += 32
        elapsed = time.monotonic() - started
    row_rate = rows * forwards / elapsed
    return {"window_seconds": elapsed, "mode": "cuda_graphs" if graph is not None else "eager",
            "live_evaluated_rows_per_s": row_rate, "padded_forward_rows_per_s": row_rate,
            "simulations_per_s": None, "gpu_forwards_per_s": forwards / elapsed, "mean_eval_batch_size": rows}


def run_cell(args: argparse.Namespace) -> None:
    # The outer launcher owns no CUDA context. Shared cells gate in their
    # evaluator owner, which is the only process that opens a collect context.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SCRIPT.parents[1]))
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise ValueError("CUDA_VISIBLE_DEVICES is empty")
    from chess_anti_engine.simple_rl.common import write_json_atomic
    from chess_anti_engine.utils.gpu_gate import ENV_ALLOW, ENV_PASSED, require_gpu_idle

    cell_dir = args.output_dir.absolute()
    fresh_output(cell_dir)
    trace = cell_dir / "evals.jsonl"
    gen_dir = cell_dir / f"gen_{args.generation:04d}" / "collect"
    launched = time.monotonic()
    result: dict[str, Any] = {"status": "failed", "cell": args.cell, "warmup_seconds": args.warmup_seconds,
                              "requested_window_seconds": args.seconds, "live_evaluated_rows_per_s": None,
                              "simulations_per_s": None, "padded_forward_rows_per_s": None}

    def on_term(_signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signal.SIGTERM)

    previous = signal.signal(signal.SIGTERM, on_term)
    try:
        os.environ.pop(ENV_PASSED, None)
        os.environ.pop(ENV_ALLOW, None)
        if args.cell not in SHARED_CELLS:
            require_gpu_idle("bench_collect_shapes", device=args.device)
        pinned = json.loads(args.run_config.read_text())["settings"]
        settings = settings_from_run(args, cell_dir, pinned)
        os.environ.pop("CAE_BUCKET_HIST", None)
        os.environ.pop("CAE_ARRIVAL_TRACE", None)
        os.environ.update(TMPDIR=str(cell_dir), XDG_CACHE_HOME=str(cell_dir),
                          CUDA_CACHE_PATH=str(cell_dir / "cuda-cache"), CAE_BATCH_TRACE=str(trace))
        import torch

        from chess_anti_engine.simple_rl.collect import collect_generation

        if args.threads:
            torch.set_num_threads(args.threads)
        if args.cell == "ceiling":
            result.update(gpu_ceiling(args.checkpoint, settings, args.seconds, args.warmup_seconds))
        else:
            result.update(collect_generation(gen_dir=gen_dir, generation=args.generation,
                                             checkpoint=args.checkpoint, train_jsonl=args.openings_dir / "train.jsonl",
                                             settings=settings, benchmark_seconds=args.seconds,
                                             benchmark_warmup_seconds=args.warmup_seconds))
            result.update(collect_rates(result, trace))
        result["status"] = "complete"
    except SystemExit as exc:
        if exc.code == 128 + signal.SIGTERM:
            result["status"] = "terminated"
        raise
    finally:
        try:
            result["cell_wall_seconds"] = time.monotonic() - launched
            result["trace_files"] = [str(p) for p in (trace, gen_dir / "owner_requests.jsonl") if p.is_file()]
            if result["status"] != "complete":
                result["worker_record_files"] = [str(p) for p in sorted(gen_dir.glob("procs/*/benchmark.json"))]
            write_json_atomic(cell_dir / "summary.json", result)
        finally:
            signal.signal(signal.SIGTERM, previous)
    printable = {k: v for k, v in result.items() if k not in ("procs", "vram")}
    if "procs" in result:
        printable["workers"] = [
            {k: p[k] for k in ("proc", "active_seconds", "first_step", "deadline_reached", "plies", "simulations")}
            for p in result["procs"]
        ]
    print(json.dumps(printable), flush=True)


def fresh_output(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise SystemExit(f"--output-dir already exists: {path}. Choose a new directory for this attempt.") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "openings-dir", "run-config", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=120.0, help="measurement seconds per cell")
    parser.add_argument("--warmup-seconds", type=float, default=0.0,
                        help="seconds before measurement for startup and graph capture")
    parser.add_argument("--device", default="cuda:0", help="one visible CUDA device")
    parser.add_argument("--threads", type=int, default=0, help="torch intra-op threads, as in simple_rl_loop")
    parser.add_argument("--generation", type=int, default=1, help="generation number used for seeding")
    parser.add_argument("--games", type=int, help="opening supply, defaulting to the pinned --games")
    parser.add_argument("--auto-eval-max-batch", action="store_true",
                        help="derive a leaf buffer for each shape instead of copying a pinned explicit cap")
    parser.add_argument("--cell", choices=CELLS, help="run just this cell")
    parser.add_argument("--dry-run", action="store_true", help="print commands without reading model or probing GPU")
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    if not math.isfinite(args.warmup_seconds) or args.warmup_seconds < 0:
        parser.error("--warmup-seconds must be finite and non-negative")
    index = args.device[5:]
    if not (args.device == "cuda" or (args.device.startswith("cuda:") and index.isascii() and index.isdecimal())):
        parser.error(f"--device {args.device!r} is invalid. Allowed values are cuda and cuda:N "
                     "(N is a non-negative visible CUDA device index).")
    if args.generation < 1 or args.threads < 0 or (args.games is not None and args.games < 1):
        parser.error("--generation and --games must be positive and --threads non-negative")
    if args.dry_run:
        for cell in (args.cell,) if args.cell else CELLS:
            print(shlex.join(cell_command(args, cell)))
        return 0
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error(f"--output-dir already exists: {args.output_dir}. Choose a new directory for this attempt.")
    if args.cell:
        run_cell(args)
        return 0
    fresh_output(args.output_dir)
    status = 0
    for cell in CELLS:
        cmd = cell_command(args, cell)
        print(shlex.join(cmd), flush=True)
        code = subprocess.run(cmd, check=False).returncode
        if code == 8:
            return code  # gate refused
        if code:
            print(f"{cell}: failed (exit {code})", file=sys.stderr, flush=True)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
