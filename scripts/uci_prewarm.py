#!/usr/bin/env python3
"""Tournament prewarm: populate torch.compile disk cache + search-path graphs.

Budget for the actual host, checkpoint and engine flags. In #1721 an RTX
5090 took 103–131 s per cold shape under max-autotune. The estimated total
was 25–35 minutes. Warm launches took 63–66 s on one device and 135 s for
a two-device pool. Use --repeat 2 to measure the local warm launch.

This script drives the real UCI path (same factories, same multi-GPU pool)
so the cache matches what cutechess will load.

Examples:
  # single GPU (default max-autotune)
  PYTHONPATH=. python3 scripts/uci_prewarm.py --checkpoint best_model.pt

  # multi-GPU PUCV (auto-downgrades cudagraph compile modes)
  PYTHONPATH=. python3 scripts/uci_prewarm.py --checkpoint best_model.pt \\
      --devices cuda:0,cuda:1 --multi-gpu-pucv

Engine flags left out here are left out of the engine command too, so the
engine runs on its own defaults (they cannot drift apart). Pass exactly the
engine flags you will register.

  # re-check warm-process isready latency after the cold pass
  PYTHONPATH=. python3 scripts/uci_prewarm.py --checkpoint best_model.pt \\
      --devices cuda:0,cuda:1 --multi-gpu-pucv --repeat 2
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time


def _engine_cmd(
    *,
    checkpoint: str,
    device: str | None,
    devices: str | None,
    multi_gpu_pucv: bool,
    search_parallel: str | None,
    compile_mode: str | None,
    no_compile: bool,
    vl_gather: int | None,
    max_batch: int | None,
    chunk_sims: int | None,
    walkers: int | None,
    compile_cache_dir: str | None = None,
) -> list[str]:
    """The engine command line: an engine flag is passed only when given."""
    cmd = [
        sys.executable, "-u", "-m", "chess_anti_engine.uci",
        "--checkpoint", checkpoint,
        "--log-level", "INFO",
    ]
    for flag, value in (
        ("--chunk-sims", chunk_sims),
        ("--max-batch", max_batch),
        ("--walkers", walkers),
        ("--vl-gather", vl_gather),
        ("--search-parallel", search_parallel),
    ):
        if value is not None:
            cmd.extend([flag, str(value)])
    if devices:
        cmd.extend(["--devices", devices])
    elif device is not None:
        cmd.extend(["--device", device])
    if compile_cache_dir is not None:
        cmd.extend(["--compile-cache-dir", compile_cache_dir])
    if multi_gpu_pucv:
        cmd.append("--multi-gpu-pucv")
    if no_compile:
        cmd.append("--no-compile")
    elif compile_mode is not None:
        cmd.extend(["--compile-mode", compile_mode])
    return cmd


def _run_once(
    *,
    cmd: list[str],
    nodes: int,
    ready_timeout_s: float,
    search_timeout_s: float,
) -> tuple[float, float, float, str]:
    from chess_anti_engine.uci.selfcheck import FIRST_SEEN_SHAPE_MARKER, UCI_FAILURE_MARKERS
    from chess_anti_engine.uci.subprocess_client import LineReader, send_line

    launched = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    reader = LineReader(proc)
    stderr_tail: list[str] = []

    def drain_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_tail.append(line.rstrip())
            if len(stderr_tail) > 200:
                del stderr_tail[:100]

    import threading
    threading.Thread(target=drain_stderr, daemon=True).start()

    def expect(token: str, timeout_s: float) -> str:
        try:
            return reader.read_until(
                token, timeout_s=timeout_s,
                error_markers=(*UCI_FAILURE_MARKERS, FIRST_SEEN_SHAPE_MARKER, "engine load failed"),
            )[-1].strip()
        except (RuntimeError, TimeoutError) as exc:
            tail = "\n".join(stderr_tail[-30:])
            raise type(exc)(f"{exc}\nLast engine stderr lines\n{tail}") from exc

    try:
        send_line(proc, "uci")
        expect("uciok", ready_timeout_s)
        t0 = time.perf_counter()
        send_line(proc, "isready")
        expect("readyok", ready_timeout_s)
        ready = time.perf_counter()

        send_line(proc, "position startpos")
        t1 = time.perf_counter()
        send_line(proc, f"go nodes {nodes}")
        best = expect("bestmove", search_timeout_s)
        search_s = time.perf_counter() - t1
        if len(best.split()) < 2 or best.split()[1] in {"0000", "(none)"}:
            raise RuntimeError(f"no move from startpos in {best!r}")
        send_line(proc, "quit")
        code = proc.wait(timeout=30)
        if code:
            raise RuntimeError(f"prewarm engine exited with code {code}")
        return ready - launched, ready - t0, search_s, best
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


def _timeout(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected positive finite seconds")
    return seconds


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    # Engine flags default to None = not passed: the engine's own default runs
    # (`--device auto` picks "cuda" when a GPU is visible). The engine inherits
    # this process's environment, DEEPFIN_COMPILE_CACHE included.
    p.add_argument("--device", default=None)
    p.add_argument("--devices", default=None,
                   help="comma-separated multi-GPU list, e.g. cuda:0,cuda:1")
    p.add_argument("--multi-gpu-pucv", action="store_true",
                   help="force multi-GPU PUCV pool (auto-on for >1 devices)")
    # Engine flags default to None = not passed: the engine's own default runs.
    p.add_argument("--search-parallel", choices=["pucv", "gumbel"], default=None)
    p.add_argument("--compile-mode", default=None,
                   help="requested compile mode (default: the engine's); multi-GPU may "
                        "rewrite cudagraph modes")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--compile-cache-dir", default=None,
                   help="the engine's --compile-cache-dir; pass the one you register")
    p.add_argument("--vl-gather", type=int, default=None)
    p.add_argument("--max-batch", type=int, default=None)
    p.add_argument("--chunk-sims", type=int, default=None)
    p.add_argument("--walkers", type=int, default=None)
    p.add_argument("--nodes", type=int, default=2048,
                   help="fixed-node search after isready to exercise the pool")
    p.add_argument("--repeat", type=int, default=1,
                   help="repeat full process launches (2+ measures warm-cache isready)")
    p.add_argument("--ready-timeout-s", type=_timeout, default=3600.0,
                   help="seconds per handshake, including cold compilation (default 3600)")
    p.add_argument("--search-timeout-s", type=_timeout, default=120.0)
    return p


def main() -> int:
    parser = build_parser()
    from chess_anti_engine.utils.gpu_gate import add_allow_busy_gpu_argument, require_gpu_idle
    add_allow_busy_gpu_argument(parser)
    args = parser.parse_args()
    # GPU launch gate (docs/operations.md): refuse beside a running GPU job unless --allow-busy-gpu.
    require_gpu_idle("uci_prewarm", allow_reason=args.allow_busy_gpu, device=None if args.devices else args.device)

    multi = bool(args.multi_gpu_pucv or (args.devices and "," in args.devices))
    print(
        f"# prewarm checkpoint={args.checkpoint} "
        f"devices={args.devices or args.device or 'engine default'} "
        f"multi_gpu={multi} compile_mode={args.compile_mode or 'engine default'!r} "
        f"repeat={args.repeat}",
        flush=True,
    )
    for i in range(max(1, int(args.repeat))):
        print(f"\n## launch {i + 1}/{args.repeat}", flush=True)
        launch_s, ready_s, search_s, best = _run_once(
            cmd=_engine_cmd(
                checkpoint=args.checkpoint,
                device=args.device,
                devices=args.devices,
                multi_gpu_pucv=bool(args.multi_gpu_pucv),
                search_parallel=args.search_parallel,
                compile_mode=args.compile_mode,
                no_compile=bool(args.no_compile),
                vl_gather=args.vl_gather,
                max_batch=args.max_batch,
                chunk_sims=args.chunk_sims,
                walkers=args.walkers,
                compile_cache_dir=args.compile_cache_dir,
            ),
            nodes=int(args.nodes),
            ready_timeout_s=float(args.ready_timeout_s),
            search_timeout_s=float(args.search_timeout_s),
        )
        print(
            f"  launch_to_ready={launch_s:.1f}s  isready={ready_s:.1f}s  go_nodes={args.nodes} wall={search_s:.2f}s  {best}",
            flush=True,
        )
    print("\n# done — disk cache lives under DEEPFIN_COMPILE_CACHE "
          "(default ~/.cache/deepfin/worker_cache)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
