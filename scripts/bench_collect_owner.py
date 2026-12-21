#!/usr/bin/env python3
"""Benchmark the shared collect evaluator (``collect --collect-evaluator shared``; simple_rl/shared_evaluator.py).

``transport`` (CPU only: no model, no device). K spawned synthetic workers, each a real ``SharedEvaluatorClient``
on its own slot and pipe, send fixed-size dense requests through the real owner loop (``serve_requests``) to a
stub evaluator that sleeps ``--forward-ms`` plus ``--row-us`` per row. Between requests a worker "searches"
``--search-ms`` (a busy loop, CPU time as the C search spends it). This measures the owner's own cost without a
network: requests/s, rows/s, forwards per K requests (1.0 = a forward per worker request; 1/K = every worker's
request in one forward), owner CPU per request, host gather/scatter per row, request latency p50/p95. Each worker
checks that every reply carries its own rows' outputs.

``collect`` (the GPU qualification). Full real collects (``collect_generation``) per mode, each in its own
spawned process, counterbalanced over ``--repeats``: per-process, shared (no coalescing), coalesced. Reports wall,
rows/s, games/s, the owner's record (transport, batches, steady vs drain, queue/service latency, host spans, GPU
syncs, CPU) and, on CUDA, the peak used VRAM by nvidia-smi above the cell's starting reading.

    PYTHONPATH=. python scripts/bench_collect_owner.py transport --workers 6 --rows 128 --requests 400
    PYTHONPATH=. python scripts/bench_collect_owner.py collect --checkpoint NET.pt --openings train.jsonl \\
        --settings-json SETTINGS.json --device cuda --repeats 2 --out DIR

``--settings-json`` is a JSON object of ``CollectSettings`` fields, or a sealed collect manifest (its recorded
settings are used); the command-line values override it. The bench never changes a setting other than the mode.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import statistics
import subprocess
import threading
import time
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np

MODES = ("per-process", "shared", "coalesced")


# ---------------------------------------------------------------------------------------------------------------
# transport
# ---------------------------------------------------------------------------------------------------------------


class _StubEvaluator:
    """A dense CPU evaluator that costs a fixed time: ``forward_ms`` + ``row_us`` per row (a sleep, not CPU).
    Output row i carries input row i's first value in column 0, so a worker can check it got its own rows."""

    def __init__(self, capacity: int, forward_ms: float, row_us: float) -> None:
        from chess_anti_engine.moves import POLICY_SIZE

        self.forward_s, self.row_s = forward_ms / 1e3, row_us / 1e6
        self.pol = np.zeros((capacity, POLICY_SIZE), dtype=np.float32)
        self.wdl = np.zeros((capacity, 3), dtype=np.float32)
        self.forwards = 0

    def evaluate_encoded(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(x)
        time.sleep(self.forward_s + n * self.row_s)
        self.pol[:n, 0] = x[:, 0, 0, 0]
        self.wdl[:n, 0] = x[:, 0, 0, 0]
        self.forwards += 1
        return self.pol[:n], self.wdl[:n]


def _spin(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def _synthetic_worker(proc: int, layout: Any, name: str, pipe: Any, requests: int, rows: int, search_ms: float,
                      out: str) -> None:
    from chess_anti_engine.inference import _attach_slot, _InferenceSlot
    from chess_anti_engine.simple_rl.shared_evaluator import SharedEvaluatorClient

    shm = _attach_slot(name=name)
    slot = _InferenceSlot(shm, layout)
    client = SharedEvaluatorClient(slot, pipe, layout.max_batch)
    client.prepare()
    rng = np.random.default_rng(proc)
    inputs = [rng.normal(size=(rows, layout.channels, 8, 8)).astype(np.float32) for _ in range(4)]
    for i, x in enumerate(inputs):
        x[:, 0, 0, 0] = proc * 1e6 + i * 1e3 + np.arange(rows)
    latency = []
    t0 = time.perf_counter()
    for i in range(requests):
        _spin(search_ms / 1e3)
        x = inputs[i % len(inputs)]
        mark = time.perf_counter()
        pol, wdl = client.evaluate_encoded(x)
        latency.append(time.perf_counter() - mark)
        if not (np.array_equal(pol[:, 0], x[:, 0, 0, 0]) and np.array_equal(wdl[:, 0], x[:, 0, 0, 0])):
            raise RuntimeError(f"worker {proc}: request {i} answered with rows that are not its own")
    wall = time.perf_counter() - t0
    a = np.asarray(latency)
    Path(out).write_text(json.dumps({"proc": proc, "wall_seconds": wall, "requests": requests,
                                     "latency_p50": float(np.quantile(a, 0.5)),
                                     "latency_p95": float(np.quantile(a, 0.95)), "latency_max": float(a.max())}))
    pipe.close()


def run_transport(args: argparse.Namespace, coalesce_rows: int, out_dir: Path) -> dict[str, Any]:
    from contextlib import ExitStack, closing
    from multiprocessing.shared_memory import SharedMemory

    from chess_anti_engine.inference import _InferenceSlot, _SlotLayout
    from chess_anti_engine.simple_rl.shared_evaluator import OwnerHello, serve_requests

    capacity = max(int(args.rows), coalesce_rows)
    layout = _SlotLayout.compute(capacity, int(args.channels))
    ctx = mp.get_context("spawn")
    stub = _StubEvaluator(capacity, float(args.forward_ms), float(args.row_us))
    hello = OwnerHello(model_device="cpu", cuda_graphs=False, heads_only=False, network="bench:stub")
    with ExitStack() as stack:
        endpoints, workers = [], []
        for proc in range(int(args.workers)):
            shm = stack.enter_context(closing(SharedMemory(create=True, size=layout.total_bytes)))
            stack.callback(shm.unlink)
            _InferenceSlot(shm, layout).write_protocol_header()
            server, client = ctx.Pipe()
            endpoints.append((proc, shm.name, server))
            worker = ctx.Process(target=_synthetic_worker, args=(
                proc, layout, shm.name, client, int(args.requests), int(args.rows), float(args.search_ms),
                str(out_dir / f"worker-{coalesce_rows}-{proc}.json")))
            workers.append((worker, client))
        for worker, client in workers:
            worker.start()
            client.close()
        t0 = time.perf_counter()
        _, record = serve_requests(layout, endpoints, lambda: (stub, hello), cuda=False, chunk=None,
                                   coalesce_rows=coalesce_rows, coalesce_wait_ms=float(args.coalesce_wait_ms))
        wall = time.perf_counter() - t0
        for worker, _ in workers:
            worker.join(30)
        bad = [(w.name, w.exitcode) for w, _ in workers if w.exitcode != 0]
        if bad:
            raise RuntimeError(f"synthetic workers failed: {bad}")
    reports = [json.loads((out_dir / f"worker-{coalesce_rows}-{p}.json").read_text()) for p in range(int(args.workers))]
    requests, rows, batches = record["requests"], record["rows"], record["batches"]
    cpu = record["cpu_user_seconds"] + record["cpu_system_seconds"]
    spans = record["span_seconds"]
    return {
        "coalesce_rows": coalesce_rows, "workers": int(args.workers), "rows_per_request": int(args.rows),
        "wall_seconds": wall, "requests_per_s": requests / wall, "rows_per_s": rows / wall,
        "forwards": stub.forwards, "forwards_per_k_requests": int(args.workers) * batches / requests,
        "mean_batch_rows": record["mean_batch_rows"], "multi_worker_batches": record["multi_worker_batches"],
        "owner_cpu_us_per_request": 1e6 * cpu / requests,
        "owner_busy_fraction": record["busy_fraction"],
        "copy_in_us_per_row": 1e6 * spans.get("copy_in", 0.0) / rows,
        "copy_out_us_per_row": 1e6 * spans.get("copy_out", 0.0) / rows,
        "notify_us_per_request": 1e6 * spans.get("notify", 0.0) / requests,
        "latency_p50_ms": 1e3 * statistics.median(r["latency_p50"] for r in reports),
        "latency_p95_ms": 1e3 * max(r["latency_p95"] for r in reports),
        "queue_p95_ms": None if record["queue_seconds"]["p95"] is None else 1e3 * record["queue_seconds"]["p95"],
        "owner": record,
    }


def cmd_transport(args: argparse.Namespace) -> int:
    from chess_anti_engine.utils.gpu_gate import require_gpu_idle

    require_gpu_idle("bench_collect_owner", allow_reason=args.allow_busy_gpu, device="cpu")  # no device is used
    out_dir = Path(args.out) if args.out else Path(os.environ.get("TMPDIR", "/tmp")) / f"bench_collect_owner_{os.getpid()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for value in args.coalesce.split(","):
        rows = 0 if value == "off" else int(args.workers) * int(args.rows) if value == "auto" else int(value)
        result = run_transport(args, rows, out_dir)
        results.append(result)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in result.items() if k != "owner"}),
              flush=True)
    given = {k: v for k, v in vars(args).items() if k != "func"}
    (out_dir / "transport.json").write_text(json.dumps({"args": given, "results": results}, indent=1))
    print(f"[bench_collect_owner] wrote {out_dir / 'transport.json'}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------------------------------------------


def load_settings(args: argparse.Namespace) -> Any:
    """CollectSettings from ``--settings-json`` (fields, or a collect manifest's recorded settings) and the
    command-line overrides. Tuple fields come back from JSON as lists."""
    from chess_anti_engine.simple_rl.collect import COLLECT_SETTINGS_ADDED_SINCE, CollectSettings

    raw: dict[str, Any] = {}
    if args.settings_json:
        loaded = json.loads(Path(args.settings_json).read_text())
        raw = ({**COLLECT_SETTINGS_ADDED_SINCE, **loaded["config"]["settings"]} if "config" in loaded else loaded)
    names = {f.name: f for f in fields(CollectSettings)}
    unknown = sorted(set(raw) - set(names))
    if unknown:
        raise SystemExit(f"--settings-json: not CollectSettings fields: {unknown}")
    defaults = CollectSettings(games=1)
    for key, value in list(raw.items()):
        if isinstance(value, list) and isinstance(getattr(defaults, key), tuple):
            raw[key] = tuple(tuple(v) if isinstance(v, list) else v for v in value)
    for key in ("device", "games", "concurrency", "sims", "collect_procs", "seed"):
        value = getattr(args, key)
        if value is not None:
            raw[key] = value
    raw.setdefault("games", 64)
    return CollectSettings(**raw)


def mode_settings(base: Any, mode: str, args: argparse.Namespace) -> Any:
    rows = -1 if args.coalesce_rows == "auto" else int(args.coalesce_rows)
    if mode == "per-process":
        return replace(base, collect_evaluator="per-process", collect_coalesce_rows=0, collect_coalesce_wait_ms=1.0)
    if mode == "shared":
        return replace(base, collect_evaluator="shared", collect_coalesce_rows=0, collect_coalesce_wait_ms=1.0)
    return replace(base, collect_evaluator="shared", collect_coalesce_rows=rows,
                   collect_coalesce_wait_ms=float(args.coalesce_wait_ms))


def _collect_cell(settings: Any, checkpoint: str, openings: str, cell: str, trace: bool) -> None:
    from chess_anti_engine.simple_rl.collect import collect_generation

    cell_dir = Path(cell)
    gen = cell_dir / "run" / "gen_0001" / "collect"
    t0 = time.perf_counter()
    stats = collect_generation(gen_dir=gen, generation=1, checkpoint=Path(checkpoint), train_jsonl=Path(openings),
                               settings=settings,
                               owner_trace=cell_dir / "owner_trace.jsonl" if trace and settings.collect_evaluator == "shared"
                               else None)
    wall = time.perf_counter() - t0
    from scripts.simple_rl_collect_gates import content_digest

    digest = content_digest(gen)
    digest.pop("collect_dir", None)
    (cell_dir / "cell.json").write_text(json.dumps({"wall_seconds": wall, "stats": stats, "content_digest": digest}))


def _games(cell_dir: Path) -> dict[Any, dict[str, Any]]:
    path = cell_dir / "run" / "gen_0001" / "collect" / "games.jsonl"
    return {g["game_id"]: g for g in map(json.loads, path.read_text().splitlines()) if g}


def move_drift(reference: Path, other: Path) -> dict[str, Any]:
    """Games of ``other`` against the same games (by game_id) of ``reference``: the share played move for move,
    the first ply where they part (as a fraction of the shorter game), and the share with the same result."""
    a, b = _games(reference), _games(other)
    common = sorted(set(a) & set(b), key=str)
    same, results, splits = 0, 0, []
    for gid in common:
        x, y = a[gid]["uci"], b[gid]["uci"]
        same += x == y
        results += a[gid]["result"] == b[gid]["result"]
        if x != y:
            split = next((i for i, (m, n) in enumerate(zip(x, y, strict=False)) if m != n), min(len(x), len(y)))
            splits.append(split / max(1, min(len(x), len(y))))
    n = len(common)
    return {"games_compared": n, "unpaired": len(set(a) ^ set(b)), "identical_games": same / n if n else None,
            "same_result": results / n if n else None,
            "first_split_fraction_mean": statistics.fmean(splits) if splits else None}


def vram_cards(settings: Any) -> tuple[list[str], str | None]:
    """The nvidia-smi selectors (index or ``GPU-`` UUID) of every card the collect plays on, or (``[]``, why not).

    The devices are the ones the collect's processes are assigned (``collect.proc_device``: ``collect_devices``
    round-robin, else ``device``), each mapped from torch's numbering to nvidia-smi's by the collect's own rule
    (``_nvidia_smi_target``; ``CUDA_VISIBLE_DEVICES`` entries mapped through). As in the collect's VRAM check, an
    index is trusted only on a single card or with ``CUDA_DEVICE_ORDER=PCI_BUS_ID``; a UUID always."""
    import torch

    from chess_anti_engine.simple_rl.collect import _nvidia_smi_target, procs_per_device

    cards = []
    for device in procs_per_device(settings):
        parsed = torch.device(device)
        if parsed.type != "cuda":
            return [], f"{device} is not a CUDA device"
        target = _nvidia_smi_target(parsed.index or 0)
        if target is None:
            return [], f"{device} cannot be named for nvidia-smi (CUDA_VISIBLE_DEVICES entry)"
        cards.append(target)
    return cards, None


class _VramSampler:
    """Used VRAM (MiB) of the collect's cards by nvidia-smi every ``period`` s: the summed reading before the cell
    and the summed peak. A card that cannot be identified unambiguously is never read (``why`` says why)."""

    def __init__(self, cards: list[str], period: float = 0.25) -> None:
        self.cards, self.period = cards, period
        self.samples: list[int] = []
        self.baseline: int | None = None
        self.why: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def read(self) -> int | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10, check=True)
            rows = [[c.strip() for c in ln.split(",")] for ln in out.stdout.strip().splitlines() if ln.strip()]
        except (OSError, subprocess.SubprocessError):
            return None
        pci_order = os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
        total = 0
        for card in self.cards:
            if card.startswith("GPU-"):
                match = [r for r in rows if r[1] == card]
            elif len(rows) == 1 or pci_order:
                match = [r for r in rows if r[0] == card]
            else:
                self.why = "several cards and torch's order is not PCI bus order (set CUDA_DEVICE_ORDER=PCI_BUS_ID)"
                return None
            if len(match) != 1:
                self.why = f"nvidia-smi lists no single card {card}"
                return None
            total += int(float(match[0][2]))
        return total

    def _run(self) -> None:
        while not self._stop.wait(self.period):
            value = self.read()
            if value is not None:
                self.samples.append(value)

    def __enter__(self) -> _VramSampler:
        self.baseline = self.read()
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join(15)


def _summary(cell: dict[str, Any]) -> dict[str, Any]:
    stats = cell["stats"]
    wall = cell["wall_seconds"]
    out = {"wall_seconds": wall, "rows": stats.get("rows"), "games": stats.get("games"),
           "content_digest": cell.get("content_digest"),
           "rows_per_s": (stats.get("rows") or 0) / wall, "games_per_s": (stats.get("games") or 0) / wall,
           "evaluator_mode": stats.get("evaluator_mode"), "cuda_graph_stats": stats.get("cuda_graph_stats")}
    owner = stats.get("shared_owner")
    if owner:
        spans = owner["span_seconds"]
        out["owner"] = {k: owner.get(k) for k in (
            "transport", "transport_reason", "coalesce_rows", "batches", "requests", "rows", "forward_rows", "chunks",
            "gpu_syncs", "mean_batch_rows", "requests_per_batch", "multi_worker_batches", "split_requests",
            "busy_fraction", "cpu_user_seconds", "cpu_system_seconds", "phases", "queue_seconds", "service_seconds",
            "identity_checks")}
        out["owner"]["us_per_row"] = {k: 1e6 * v / max(1, owner["rows"]) for k, v in spans.items()}
        out["owner"]["span_seconds"] = spans
    return out


def cmd_collect(args: argparse.Namespace) -> int:
    from chess_anti_engine.utils.gpu_gate import require_gpu_idle

    base = load_settings(args)
    require_gpu_idle("bench_collect_owner", allow_reason=args.allow_busy_gpu, device=str(base.device))
    from chess_anti_engine.simple_rl.collect import validate_settings

    modes = [m for m in args.modes.split(",") if m]
    if set(modes) - set(MODES):
        raise SystemExit(f"--modes: one or more of {MODES}")
    for mode in modes:
        validate_settings(mode_settings(base, mode, args))
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"--out {out} is not empty: each benchmark writes its own directory")
    out.mkdir(parents=True, exist_ok=True)
    cuda = str(base.device).startswith("cuda")
    ctx = mp.get_context("spawn")
    cells = []
    for rep in range(int(args.repeats)):
        for mode in modes if rep % 2 == 0 else list(reversed(modes)):  # counterbalanced order
            cell_dir = out / f"r{rep}-{mode}"
            cell_dir.mkdir()
            settings = mode_settings(base, mode, args)
            proc = ctx.Process(target=_collect_cell, name=f"bench_cell_{rep}_{mode}",
                               args=(settings, str(args.checkpoint), str(args.openings), str(cell_dir), args.trace))
            cards, why_not = vram_cards(settings) if cuda else ([], "not a CUDA collect")
            sampler = _VramSampler(cards) if cards else None
            if sampler is not None:
                sampler.__enter__()
            try:
                proc.start()
                proc.join()
            finally:
                if sampler is not None:
                    sampler.__exit__()
            if proc.exitcode != 0:
                raise SystemExit(f"cell {cell_dir.name} failed with exit code {proc.exitcode}")
            summary = {"rep": rep, "mode": mode, **_summary(json.loads((cell_dir / "cell.json").read_text()))}
            summary["vram_cards"] = cards
            if sampler is not None:
                why_not = sampler.why
                summary["vram_baseline_mib"] = sampler.baseline
                summary["vram_peak_mib"] = max(sampler.samples) if sampler.samples else None
                summary["vram_peak_above_baseline_mib"] = (None if sampler.baseline is None or not sampler.samples
                                                           else max(sampler.samples) - sampler.baseline)
            if why_not is not None:
                summary["vram_unread"] = why_not  # never a reading of another card
            cells.append(summary)
            print(json.dumps({k: v for k, v in summary.items() if k not in ("owner", "cuda_graph_stats")}), flush=True)
    for summary in cells:
        # Identity (no coalescing) or drift (coalescing) against the same repeat's per-process collect.
        reference = out / f"r{summary['rep']}-per-process"
        if summary["mode"] != "per-process" and (reference / "cell.json").is_file():
            summary["same_content_as_per_process"] = summary["content_digest"] == json.loads(
                (reference / "cell.json").read_text())["content_digest"]
            summary["move_drift_vs_per_process"] = move_drift(reference, out / f"r{summary['rep']}-{summary['mode']}")
            print(json.dumps({k: summary[k] for k in ("rep", "mode", "same_content_as_per_process",
                                                      "move_drift_vs_per_process")}), flush=True)
    by_mode = {mode: {"rows_per_s_median": statistics.median(c["rows_per_s"] for c in cells if c["mode"] == mode),
                      "rows_per_s": [c["rows_per_s"] for c in cells if c["mode"] == mode],
                      "vram_peak_above_baseline_mib": [c.get("vram_peak_above_baseline_mib") for c in cells
                                                       if c["mode"] == mode]}
               for mode in modes}
    result = {"settings": base.recorded_settings(), "modes": modes, "repeats": int(args.repeats),
              "coalesce_rows": args.coalesce_rows, "coalesce_wait_ms": float(args.coalesce_wait_ms),
              "by_mode": by_mode, "cells": cells}
    (out / "bench.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps(by_mode), flush=True)
    print(f"[bench_collect_owner] wrote {out / 'bench.json'}", flush=True)
    return 0


def parser() -> argparse.ArgumentParser:
    from chess_anti_engine.utils.gpu_gate import add_allow_busy_gpu_argument

    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("transport", help="the owner loop with synthetic workers and a stub evaluator (CPU only)")
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--rows", type=int, default=128, help="rows per request")
    t.add_argument("--channels", type=int, default=175, help="input planes per row (production: 175)")
    t.add_argument("--requests", type=int, default=400, help="requests per worker")
    t.add_argument("--search-ms", type=float, default=0.0, help="each worker's CPU time between requests")
    t.add_argument("--forward-ms", type=float, default=2.0, help="the stub forward's fixed cost")
    t.add_argument("--row-us", type=float, default=5.0, help="the stub forward's cost per row")
    t.add_argument("--coalesce", default="off,auto", help="comma list: off, auto (workers x rows) or N rows")
    t.add_argument("--coalesce-wait-ms", type=float, default=1.0)
    t.add_argument("--out", default=None)
    add_allow_busy_gpu_argument(t)
    t.set_defaults(func=cmd_transport)
    c = sub.add_parser("collect", help="full real collects per mode (the GPU qualification)")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--openings", required=True, help="the opening book (train.jsonl)")
    c.add_argument("--settings-json", default=None)
    c.add_argument("--device", default=None)
    c.add_argument("--games", type=int, default=None)
    c.add_argument("--concurrency", type=int, default=None)
    c.add_argument("--sims", type=int, default=None)
    c.add_argument("--collect-procs", type=int, default=None)
    c.add_argument("--seed", type=int, default=None)
    c.add_argument("--modes", default=",".join(MODES))
    c.add_argument("--coalesce-rows", default="auto", help="the coalesced mode's rows: auto or N")
    c.add_argument("--coalesce-wait-ms", type=float, default=1.0)
    c.add_argument("--repeats", type=int, default=1)
    c.add_argument("--trace", action="store_true", help="the owner writes one JSON line per batch (owner_trace.jsonl)")
    c.add_argument("--out", required=True)
    add_allow_busy_gpu_argument(c)
    c.set_defaults(func=cmd_collect)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if getattr(args, "coalesce_wait_ms", 1.0) < 0 or not math.isfinite(getattr(args, "coalesce_wait_ms", 1.0)):
        raise SystemExit("--coalesce-wait-ms must be a finite number >= 0")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
