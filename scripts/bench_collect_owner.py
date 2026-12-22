#!/usr/bin/env python3
"""Benchmark the shared collect evaluator (``collect --collect-evaluator shared``; simple_rl/shared_evaluator.py).

``transport`` (CPU only: no model, no device). K spawned synthetic workers, each a real ``SharedEvaluatorClient``
on its own slot and pipe, send fixed-size dense requests through the real owner loop (``serve_requests``) to a
stub evaluator that sleeps ``--forward-ms`` plus ``--row-us`` per row. Between requests a worker "searches"
``--search-ms`` (a busy loop, CPU time as the C search spends it). This measures the owner's own cost without a
network: requests/s, rows/s, forwards per K requests (1.0 = a forward per worker request; 1/K = every worker's
request in one forward), owner CPU per request, host gather/scatter per row, request latency p50/p95. Each worker
checks that every reply carries its own rows' outputs.

The GPU qualification (docs/experiments/2026-12-21-collect-shared-gpu-owner-qualification.md) is the other five, in the
order gpu-tests, collect, kill-resume, drift, verdict:

``gpu-tests``. The owner's CUDA tests in one pytest process, behind the GPU gate. Exits 1 unless every one passed: a
skipped test is a failure.

``collect``. Full real collects (``collect_generation``) per mode, each in its own spawned process, ``--repeats`` times:
per-process, shared (no coalescing), coalesced and the reverse, so that a steady drift of the machine cancels in every
comparison. After each cell the card is read until the cell's memory is back, for up to ``CARD_SETTLE_S``: if more is still
in use than before the first cell, something else was on the card or was left there, and the run stops, UNREAD.
Reports wall, rows/s, games/s, the owner's record (transport, batches, steady vs drain, queue/service latency, host
spans, GPU syncs, CPU) and, on CUDA, the peak used VRAM by nvidia-smi above the cell's starting reading. The per-process
repeats are compared with each other (the null control: is a collect repeatable at all, and how far do two equal ones
differ in wall time). Exits 1, naming each
failure, when ``shared`` did not make the per-process rows of its repeat (or the null control itself differs), and on
CUDA when an owner's transport was not ``direct``, a collect ran forwards without a graph for want of graph slots
(``eager_over_max_graphs``), a cell's VRAM could not be read or went over ``--vram-ceiling-mib``. A wrong transport, no
VRAM reading or too much VRAM stops the run at once; in a coalesced cell it only drops the other coalesced ones. Exits 4
when nothing but coalescing failed. With ``--control-manifests`` (sealed collects of a quiet machine) a per-process cell
whose play time per row is not theirs stops the run too: a slowed control would make shared look faster than it is.

``drift``. The same positions searched again. One per-process collect journals its games; the replays force those
games' moves, full/fast choices and noise (the collect's own kill-resume mechanism) and search every ply under their
own settings, so their rows sit at the same (game, ply). ``x-same`` (the same settings) checks the replay itself,
``x-chunks`` (the same requests, forwarded at most 32 rows at a time) is the batch-composition noise the lever is
judged against, ``x-coalesced`` is the lever, and ``x-control`` (another gumbel target batch, a known change of the
search) shows whether the gate can see one. Metrics and tolerance are the speed-lever qualification's; its noise
replay, half the boards, is not used because a gumbel target batch above 1 counts leaves over all boards, so another
board count is another search. Exits 1 when a replay does not hold exactly the reference's positions, when the noise
replay did not split the forwards, or when the lever's drift is above the tolerance.

``kill-resume``. A shared collect whose owner is killed (SIGKILL) once a process has committed games: the attempt must
fail, leave no process, segment or VRAM behind, and seal when it is run again.

``verdict``. Applies the pre-registered rule (``RULE``) to the three output directories. What nobody gave a bound for (the
control's pace, the memory) was not judged, and leaves the verdict UNREAD.

    PYTHONPATH=. python scripts/bench_collect_owner.py transport --workers 6 --rows 128 --requests 400
    PYTHONPATH=. python scripts/bench_collect_owner.py gpu-tests --out DIR/tests
    PYTHONPATH=. python scripts/bench_collect_owner.py collect --checkpoint NET.pt --openings train.jsonl \\
        --settings-json MANIFEST.json --control-manifests M1.json ... --repeats 2 --warmup-games 768 --out DIR/collect
    PYTHONPATH=. python scripts/bench_collect_owner.py kill-resume --checkpoint NET.pt --openings train.jsonl \\
        --settings-json MANIFEST.json --out DIR/kill
    PYTHONPATH=. python scripts/bench_collect_owner.py drift --checkpoint NET.pt --openings train.jsonl \\
        --settings-json MANIFEST.json --out DIR/drift
    PYTHONPATH=. python scripts/bench_collect_owner.py verdict --collect DIR/collect --drift DIR/drift --kill DIR/kill

``--settings-json`` is a JSON object of ``CollectSettings`` fields, or a sealed collect manifest (its recorded
settings are used); the command-line values override it. ``collect`` never changes a setting other than the mode.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import signal
import statistics
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np

MODES = ("per-process", "shared", "coalesced")
# The pre-registered numbers (the experiment record repeats them). The drift bound is the speed-lever qualification's.
RULE = {
    "generation_cut_min": 0.05,  # a mode must cut a GENERATION's time by >= 5 % against its base ...
    # ... of which the collect is this share (run VO's line F, generations 417-432: 282.5 of 380.7 s): 6.7 % of the
    # collect's wall time (geometric mean of the repeats).
    "collect_share": 0.742,
    "drift_factor": 1.25,        # x-coalesced's drift <= 1.25 x the batch-composition noise (x-chunks) ...
    "tv_abs": 0.001,             # ... + 0.001 in the mean total variation of the policy target ...
    "disagree_abs": 0.005,       # ... + 0.5 points in chosen-move disagreement
    # A per-process cell's play time per row, against the median of a quiet machine's collects (control_range). The top
    # has to stay well below 1 / (1 - 0.067) = 1.072, where a slowed control alone would bring shared to its bar.
    "control_low": 0.90,
    "control_high": 1.05,
    "control_collects_min": 8,
}
# The settings in which a reference collect of the control's pace may differ from the run: the registered reference, line F
# of run VO, resigned at -0.90 and stored Stockfish labels; the main line since does neither.
CONTROL_MAY_DIFFER = {"resign_threshold", "sf_labels"}
# ``collect``'s exit code when nothing but coalescing failed: the steps that read shared go on.
ONLY_COALESCING_FAILED = 4
GPU_TESTS = ("tests/test_simple_rl_shared_owner_device.py", "tests/test_forward_chunking.py")
GPU_TEST_PREFIX = "test_cuda_"  # the tests of these files that need a device
# A cell may start with this much more VRAM in use than the first cell did; more is a leak or another job.
BASELINE_SLACK_MIB = 512
# How long after a cell its own memory may take to come back; what is in use then is somebody else's, or left behind.
CARD_SETTLE_S = 60.0
# The drift probe's noise replay forwards at most this many rows at once: well below a request of the main line's
# collect (a gumbel target batch of 64 or more leaves), so nearly every row gets other batch-mates.
NOISE_CHUNK_ROWS = 32
JOURNAL_TEE_ENV, REPLAY_ENV = "BENCH_COLLECT_OWNER_TEE", "BENCH_COLLECT_OWNER_REPLAY"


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


SETTINGS_OVERRIDES = ("device", "games", "concurrency", "sims", "collect_procs", "seed")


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
    for key in SETTINGS_OVERRIDES:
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


def _install_probe(proc: int) -> None:
    """In a collect process of the drift probe: tee the journal, or force the reference's journaled games."""
    from chess_anti_engine import selfplay
    from chess_anti_engine.simple_rl import collect

    if tee_dir := os.environ.get(JOURNAL_TEE_ENV):
        tee = (Path(tee_dir) / f"journal_{proc}.jsonl").open("a", buffering=1)  # a line at a time: the exit is hard
        write = collect._Journal.write

        def teed(self: Any, entries: list[dict[str, Any]]) -> None:
            write(self, entries)
            if entries:
                tee.write(json.dumps(entries, separators=(",", ":")) + "\n")

        collect._Journal.write = teed
    if replay_dir := os.environ.get(REPLAY_ENV):
        forced: dict[int, list[dict[str, Any]]] = {}
        for line in (Path(replay_dir) / f"journal_{proc}.jsonl").read_text().splitlines():
            for entry in json.loads(line):
                forced.setdefault(int(entry["i"]), []).append(entry)
        play_batch = selfplay.play_batch

        def replayed(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("forced_prefixes"):
                raise RuntimeError("the drift probe replays whole games: a resumed collect process cannot be probed")
            return play_batch(*args, **{**kwargs, "forced_prefixes": forced})

        selfplay.play_batch = replayed  # _play_proc imports it from the package when it plays


def _probe_proc_main(spec: Any) -> None:
    from chess_anti_engine.simple_rl import collect

    _install_probe(int(spec.proc))
    collect._proc_main(spec)  # this process's own module: the original entry point


def _probe_search_main(spec: Any, *args: Any) -> None:
    from chess_anti_engine.simple_rl import collect

    _install_probe(int(spec.proc))
    collect._shared_search_main(spec, *args)


def _collect_cell(settings: Any, checkpoint: str, openings: str, cell: str, trace: bool, parent_pid: int,
                  probe: dict[str, str]) -> None:
    from chess_anti_engine.simple_rl import collect
    from chess_anti_engine.stockfish.uci import _child_reap_guard

    # Die with the benchmark however it ends; the collect's own processes carry the same guard against this one.
    _child_reap_guard(parent_pid)
    if probe:
        os.environ.update(probe)
        collect._proc_main = _probe_proc_main
        collect._shared_search_main = _probe_search_main
    cell_dir = Path(cell)
    gen = cell_dir / "run" / "gen_0001" / "collect"
    t0 = time.perf_counter()
    stats = collect.collect_generation(
        gen_dir=gen, generation=1, checkpoint=Path(checkpoint), train_jsonl=Path(openings), settings=settings,
        owner_trace=cell_dir / "owner_trace.jsonl" if trace and settings.collect_evaluator == "shared" else None)
    wall = time.perf_counter() - t0
    from scripts.simple_rl_collect_gates import content_digest

    digest = content_digest(gen)
    digest.pop("collect_dir", None)
    (cell_dir / "cell.json").write_text(json.dumps({"wall_seconds": wall, "stats": stats, "content_digest": digest}))


def _games(cell_dir: Path) -> dict[Any, dict[str, Any]]:
    path = cell_dir / "run" / "gen_0001" / "collect" / "games.jsonl"
    return {g["game_id"]: g for g in map(json.loads, path.read_text().splitlines()) if g}


def games_with_other_moves(reference: Path, other: Path) -> int:
    """How many games either collect holds that the other lacks or played differently."""
    a, b = _games(reference), _games(other)
    return sum(gid not in a or gid not in b or a[gid]["uci"] != b[gid]["uci"] for gid in set(a) | set(b))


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

    def first(self, tries: int = 5) -> int | None:
        """The reading that later ones are held against. A failed nvidia-smi call is made again; a card that cannot be
        identified (``why``) stays unread."""
        value = self.read()
        while value is None and self.why is None and (tries := tries - 1) > 0:
            time.sleep(1.0)
            value = self.read()
        return value

    def _run(self) -> None:
        while not self._stop.wait(self.period):
            value = self.read()
            if value is not None:
                self.samples.append(value)

    def __enter__(self) -> _VramSampler:
        self.baseline = self.first()
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join(15)


def _summary(cell: dict[str, Any]) -> dict[str, Any]:
    stats = cell["stats"]
    wall = cell["wall_seconds"]
    out = {"wall_seconds": wall, "collect_active_seconds": stats.get("active_seconds"), "rows": stats.get("rows"),
           "games": stats.get("games"), "content_digest": cell.get("content_digest"),
           "rows_per_s": (stats.get("rows") or 0) / wall, "games_per_s": (stats.get("games") or 0) / wall,
           "evaluator_mode": stats.get("evaluator_mode"), "cuda_graph_stats": stats.get("cuda_graph_stats"),
           "eager_over_max_graphs": (stats.get("cuda_graph_stats") or {}).get("eager_over_max_graphs")}
    owner = stats.get("shared_owner")
    if owner:
        spans = owner["span_seconds"]
        out["transport"], out["transport_reason"] = owner.get("transport"), owner.get("transport_reason")
        out["owner"] = {k: owner.get(k) for k in (
            "transport", "transport_reason", "coalesce_rows", "batches", "requests", "rows", "forward_rows", "chunks",
            "gpu_syncs", "mean_batch_rows", "requests_per_batch", "multi_worker_batches", "split_requests",
            "busy_fraction", "cpu_user_seconds", "cpu_system_seconds", "phases", "queue_seconds", "service_seconds",
            "identity_checks")}
        out["owner"]["us_per_row"] = {k: 1e6 * v / max(1, owner["rows"]) for k, v in spans.items()}
        out["owner"]["span_seconds"] = spans
    return out


def _run_cell(cell_dir: Path, settings: Any, args: argparse.Namespace, *, trace: bool = False,
              probe: dict[str, str] | None = None) -> dict[str, Any]:
    """One collect in its own spawned process, and its summary with the cards' VRAM. The process is stopped if this
    one leaves early, and dies with it if it is killed (``_collect_cell``'s parent-death signal)."""
    from chess_anti_engine.simple_rl.collect import _stop_children

    cell_dir.mkdir()
    cuda = str(settings.device).startswith("cuda")
    cards, why_not = vram_cards(settings) if cuda else ([], "not a CUDA collect")
    sampler = _VramSampler(cards) if cards else None
    load1 = os.getloadavg()[0]
    proc = mp.get_context("spawn").Process(
        target=_collect_cell, name=f"bench_cell_{cell_dir.name}",
        args=(settings, str(args.checkpoint), str(args.openings), str(cell_dir), trace, os.getpid(), probe or {}))
    with sampler or nullcontext():
        try:
            proc.start()
            proc.join()
        finally:
            _stop_children([proc])
    if proc.exitcode != 0:
        raise SystemExit(f"cell {cell_dir.name} failed with exit code {proc.exitcode}")
    summary = {"cell": cell_dir.name, "load1_before": load1, "cuda": cuda,
               **_summary(json.loads((cell_dir / "cell.json").read_text())), "vram_cards": cards}
    if sampler is not None:
        why_not = sampler.why
        summary["vram_baseline_mib"] = sampler.baseline
        summary["vram_peak_mib"] = max(sampler.samples) if sampler.samples else None
        summary["vram_peak_above_baseline_mib"] = (None if sampler.baseline is None or not sampler.samples
                                                   else max(sampler.samples) - sampler.baseline)
    if why_not is not None:
        summary["vram_unread"] = why_not  # never a reading of another card
    print(json.dumps({k: v for k, v in summary.items() if k not in ("owner", "cuda_graph_stats")}), flush=True)
    return summary


def owner_failures(cell: dict[str, Any], ceiling_mib: float | None) -> list[dict[str, Any]]:
    """What makes one cell's collect not the configuration under test. ``stop``: the cells after it would share the
    fault, so the run ends there."""
    out = []

    def fail(kind: str, why: str, *, stop: bool = False) -> None:
        out.append({"cell": cell["cell"], "mode": cell.get("mode"), "kind": kind, "why": why, "stop": stop})

    if cell["cuda"]:
        if "owner" in cell and cell["transport"] != "direct":
            fail("transport", f"the owner's transport was {cell['transport']}, not direct: {cell['transport_reason']}",
                 stop=True)
        if cell["eager_over_max_graphs"] is None:
            fail("graphs", "no CUDA graph counters: the forwards cannot be shown to have run as graphs")
        elif cell["eager_over_max_graphs"] > 0:
            fail("graphs", f"{cell['eager_over_max_graphs']} forwards ran without a graph: more batch shapes than "
                           "graph slots (eager_over_max_graphs)")
    if cell["cuda"] and cell.get("vram_baseline_mib") is None:
        fail("vram-unread", "no VRAM reading before it began, so neither what was left on the card nor its own peak can be "
                            f"judged ({cell.get('vram_unread', 'no sample')})", stop=True)
    elif ceiling_mib is not None and "owner" in cell:
        peak = cell.get("vram_peak_above_baseline_mib")
        if peak is None:
            fail("vram-unread", f"no VRAM reading to hold against the ceiling ({cell.get('vram_unread', 'no sample')})", stop=True)
        elif peak > ceiling_mib:
            fail("vram", f"peak VRAM {peak:.0f} MiB above the cell's start, over the {ceiling_mib:.0f} MiB ceiling",
                 stop=True)
    return out


def null_control(out: Path, cells: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The per-process repeats against each other: equal settings, seed and code. Whether they made the same rows (else
    no mode's identity can be read), and how far their wall times are apart (the least a speed reading can resolve)."""
    same = [c for c in cells if c["mode"] == "per-process"]
    if len(same) < 2:
        return None
    walls = [c["wall_seconds"] for c in same]
    pairs = [{"cells": [a["cell"], b["cell"]], "same_content": a["content_digest"] == b["content_digest"],
              "move_drift": move_drift(out / a["cell"], out / b["cell"]),
              "wall_ratio": b["wall_seconds"] / a["wall_seconds"]} for a, b in itertools.combinations(same, 2)]
    return {"pairs": pairs, "same_content": all(p["same_content"] for p in pairs), "wall_seconds": walls,
            "wall_spread": max(walls) / min(walls) - 1}


def wall_cut(cells: list[dict[str, Any]], mode: str, base: str) -> dict[str, Any] | None:
    """``mode``'s wall time against ``base``'s in the same repeat: 1 - the geometric mean of the ratios."""
    walls = {(c["rep"], c["mode"]): c["wall_seconds"] for c in cells}
    ratios = {rep: walls[rep, mode] / walls[rep, base] for rep, m in sorted(walls) if m == mode and (rep, base) in walls}
    if not ratios:
        return None
    return {"ratio_per_rep": {str(r): v for r, v in ratios.items()}, "cut": 1 - statistics.geometric_mean(ratios.values())}


def _output_dir(args: argparse.Namespace) -> Path:
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"--out {out} is not empty: each benchmark writes its own directory")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _report(out: Path, name: str, result: dict[str, Any]) -> int:
    """Write the result, print its failures; the exit code: 1 with any failure."""
    (out / name).write_text(json.dumps(result, indent=1, default=str))
    for failure in result["failures"]:
        print(f"[bench_collect_owner] FAILED {failure['cell']}: {failure['why']}", flush=True)
    print(f"[bench_collect_owner] wrote {out / name}: {'FAILED' if result['failures'] else 'ok'}", flush=True)
    return 1 if result["failures"] else 0


def _gpu_tests_main(report: str, parent_pid: int) -> None:
    import pytest

    from chess_anti_engine.stockfish.uci import _child_reap_guard

    _child_reap_guard(parent_pid)  # as a cell: it ends with the benchmark, however that ends
    os.chdir(Path(__file__).resolve().parents[1])
    os.environ["CAE_TEST_GPU"] = "1"  # else tests/conftest.py hides the card and every test skips
    raise SystemExit(int(pytest.main(["-rs", "-k", GPU_TEST_PREFIX, f"--junitxml={report}", *GPU_TESTS])))


def _run_gpu_tests(report: Path) -> int | None:
    from chess_anti_engine.simple_rl.collect import _stop_children

    proc = mp.get_context("spawn").Process(target=_gpu_tests_main, name="bench_gpu_tests", args=(str(report), os.getpid()))
    try:
        proc.start()
        proc.join()
    finally:
        _stop_children([proc])
    return proc.exitcode


def cmd_gpu_tests(args: argparse.Namespace) -> int:
    """The owner's CUDA tests in one pytest process, once the gate has admitted the card. pytest exits 0 when it skips
    everything it was given, so the outcomes are read from its report: every selected test must have passed."""
    from chess_anti_engine.utils.gpu_gate import require_gpu_idle

    require_gpu_idle("bench_collect_owner", allow_reason=args.allow_busy_gpu, device="cuda")
    out = _output_dir(args)
    report = out.resolve() / "gpu_tests.xml"
    code = _run_gpu_tests(report)
    tests: dict[str, str] = {}
    if report.is_file():
        for case in ET.parse(report).getroot().iter("testcase"):
            bad = [child.tag for child in case if child.tag in ("failure", "error", "skipped")]
            tests[f"{case.get('classname')}::{case.get('name')}"] = bad[0] if bad else "passed"
    failures = [{"cell": name, "kind": "gpu-tests", "why": outcome} for name, outcome in tests.items() if outcome != "passed"]
    failures += [{"cell": path, "kind": "gpu-tests", "why": "no test of it was reported"} for path in GPU_TESTS
                 if not any(name.startswith(path.removesuffix(".py").replace("/", ".") + "::") for name in tests)]
    if code != 0:
        failures.append({"cell": "pytest", "kind": "gpu-tests", "why": f"it exited with code {code}"})
    return _report(out, "gpu_tests.json", {"pytest_exit_code": code, "tests": tests, "failures": failures})


def control_range(manifests: list[str], base: Any) -> dict[str, Any] | None:
    """The seconds of play per stored row a per-process cell must need to count as a control: around the median of the
    sealed collects of a quiet machine in ``--control-manifests``. Their settings, as they recorded them (the command
    line's overrides are the run's, not theirs), must be the run's but for ``CONTROL_MAY_DIFFER``. The range reaches less
    far up than down: a slowed control makes every other mode look faster, a fast one only hides a gain."""
    if not manifests:
        return None
    collects: dict[str, dict[str, Any]] = {}
    differ: dict[str, list[Any]] = {}
    for path in manifests:
        raw = Path(path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in collects:
            raise SystemExit(f"--control-manifests: {path} and {collects[digest]['path']} are the same collect")
        own = load_settings(argparse.Namespace(settings_json=path, **dict.fromkeys(SETTINGS_OVERRIDES)))
        other = {f.name: [getattr(own, f.name), getattr(base, f.name)] for f in fields(base)
                 if getattr(own, f.name) != getattr(base, f.name)}
        if refused := sorted(set(other) - CONTROL_MAY_DIFFER):
            raise SystemExit(f"--control-manifests: {path} was collected with other settings: {', '.join(refused)}")
        differ |= other
        stats = json.loads(raw)["stats"]
        if stats.get("timing_independent") is not True:
            raise SystemExit(f"--control-manifests: {path} was resumed, paused or only merged: its clock is not that of its rows")
        collects[digest] = {"path": path, "seconds_per_row": float(stats["active_seconds"]) / int(stats["rows"])}
    if len(collects) < RULE["control_collects_min"]:
        raise SystemExit(f"--control-manifests: {len(collects)} collects, at least {RULE['control_collects_min']} are needed")
    pace = statistics.median(c["seconds_per_row"] for c in collects.values())
    low, high = RULE["control_low"] * pace, RULE["control_high"] * pace
    if slowed := [c["path"] for c in collects.values() if not low <= c["seconds_per_row"] <= high]:
        raise SystemExit(f"--control-manifests: outside {1e3 * low:.3f} to {1e3 * high:.3f} ms a row, so not of a quiet "
                         f"machine: {', '.join(slowed)}")
    return {"seconds_per_row": pace, "low": low, "high": high, "settings_that_differ": differ, "collects": collects}


def pace_against(control: dict[str, Any], cell: dict[str, Any]) -> float:
    """A cell's seconds of play per stored row, as a multiple of the reference's."""
    return cell["collect_active_seconds"] / cell["rows"] / control["seconds_per_row"]


def foreign_memory(cell: dict[str, Any], first: int | None) -> str | None:
    """Why memory that is not the cell's own was on the card before or after it, or None. ``first`` is the reading before
    the first cell. Such a cell's time and its peak say nothing: whatever holds that memory may have run beside it."""
    if first is None:
        return None  # not on a card, or never read: owner_failures says so
    start = cell.get("vram_baseline_mib")
    if start is not None and start > first + BASELINE_SLACK_MIB:
        return (f"it started with {start} MiB of VRAM in use, the first cell with {first}: an earlier cell left memory "
                "behind, or another job is on the card")
    sampler = _VramSampler(cell["vram_cards"])
    back, cell["vram_after_mib"] = vram_back(sampler, first, seconds=CARD_SETTLE_S)
    if back is None:
        return f"the card could not be read after it ({sampler.why or 'nvidia-smi failed'}): another job may be on it"
    return None if back else (
        f"{cell['vram_after_mib']} MiB of VRAM were still in use {CARD_SETTLE_S:.0f} s after it, {first} before the first "
        "cell: another job came on the card while it played, or it left memory behind")


def cmd_collect(args: argparse.Namespace) -> int:
    from chess_anti_engine.utils.gpu_gate import require_gpu_idle

    base = load_settings(args)
    require_gpu_idle("bench_collect_owner", allow_reason=args.allow_busy_gpu, device=str(base.device))
    from chess_anti_engine.simple_rl.collect import validate_settings

    modes = [m for m in args.modes.split(",") if m]
    if not modes or set(modes) - set(MODES):
        raise SystemExit(f"--modes: one or more of {MODES}")
    for mode in modes:
        validate_settings(mode_settings(base, mode, args))
    control = control_range(args.control_manifests, mode_settings(base, "per-process", args))
    out = _output_dir(args)
    cells: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    first: int | None = None  # the VRAM in use before the first cell that has a reading, the warm-up included
    if args.warmup_games:
        warm = _run_cell(out / "warmup", replace(mode_settings(base, "per-process", args), games=int(args.warmup_games)), args)
        first = warm.get("vram_baseline_mib")
        if foreign := foreign_memory(warm, first):
            failures.append({"cell": "warmup", "mode": "per-process", "kind": "baseline", "stop": True, "why": foreign})
    # Counterbalanced: a steady drift cancels between any two modes, and one slow spell that covers both controls (the
    # first and the last cell) covers every other cell too.
    order = [(rep, mode) for rep in range(int(args.repeats))
             for mode in (modes if rep % 2 == 0 else list(reversed(modes)))]
    coalescing_stopped = False
    for rep, mode in order if not failures else []:
        if mode == "coalesced" and coalescing_stopped:
            continue
        cell: dict[str, Any] = {"rep": rep, "mode": mode, **_run_cell(
            out / f"r{rep}-{mode}", mode_settings(base, mode, args), args, trace=args.trace)}
        cells.append(cell)
        first = cell.get("vram_baseline_mib") if first is None else first
        foreign = foreign_memory(cell, first)
        own = owner_failures(cell, None if foreign else args.vram_ceiling_mib)  # the peak is the whole card's
        failures += own
        if mode == "coalesced" and any(f["stop"] for f in own):
            coalescing_stopped = True  # its own fault: shared's cells do not share it, and shared keeps its reading
            own = []
        if foreign:
            own.append({"cell": cell["cell"], "mode": mode, "kind": "baseline", "stop": True, "why": foreign})
            failures.append(own[-1])
        if mode == "per-process" and control is not None and not (
                RULE["control_low"] <= (pace := pace_against(control, cell)) <= RULE["control_high"]):
            own.append({"cell": cell["cell"], "mode": mode, "kind": "control", "stop": True,
                        "why": f"the control took {pace:.3f} of a quiet machine's play time per row, outside "
                               f"{RULE['control_low']:.2f} to {RULE['control_high']:.2f}: no time can be held against it"})
            failures.append(own[-1])
        if any(f["stop"] for f in own):
            break
    null = null_control(out, cells)
    if null is not None:
        print(json.dumps({"null_control": null}), flush=True)
        if not null["same_content"]:
            failures.append({"cell": "per-process", "mode": "per-process", "kind": "null", "stop": False,
                             "why": "two per-process collects of the same settings and seed differ (the null control): "
                                    "no mode's identity can be read"})
    for cell in cells:
        # Identity (no coalescing) or drift (coalescing) against the same repeat's per-process collect.
        if cell["mode"] == "per-process":
            continue
        reference = next((c for c in cells if (c["rep"], c["mode"]) == (cell["rep"], "per-process")), None)
        cell["same_content_as_per_process"] = None
        if reference is not None:
            cell["same_content_as_per_process"] = cell["content_digest"] == reference["content_digest"]
            cell["move_drift_vs_per_process"] = move_drift(out / reference["cell"], out / cell["cell"])
            print(json.dumps({k: cell[k] for k in ("rep", "mode", "same_content_as_per_process",
                                                   "move_drift_vs_per_process")}), flush=True)
        if cell["mode"] == "shared" and cell["same_content_as_per_process"] is not True:
            failures.append({"cell": cell["cell"], "mode": "shared", "kind": "identity", "stop": False,
                             "why": "no per-process collect of its repeat to compare with" if reference is None else
                                    "its rows and games are not the per-process collect's"})
    speed = {"shared": wall_cut(cells, "shared", "per-process"), "coalesced": wall_cut(cells, "coalesced", "per-process"),
             "coalesced_vs_shared": wall_cut(cells, "coalesced", "shared")}
    print(json.dumps({"speed": speed}), flush=True)
    by_mode = {mode: {"wall_seconds": [c["wall_seconds"] for c in cells if c["mode"] == mode],
                      "rows_per_s": [c["rows_per_s"] for c in cells if c["mode"] == mode],
                      "vram_peak_above_baseline_mib": [c.get("vram_peak_above_baseline_mib") for c in cells
                                                       if c["mode"] == mode]}
               for mode in modes}
    print(json.dumps(by_mode), flush=True)
    code = _report(out, "bench.json", {
        "settings": base.recorded_settings(), "modes": modes, "repeats": int(args.repeats),
        "coalesce_rows": args.coalesce_rows, "coalesce_wait_ms": float(args.coalesce_wait_ms),
        "vram_ceiling_mib": args.vram_ceiling_mib, "control_range": control,
        "complete": {mode: sum(c["mode"] == mode for c in cells) == int(args.repeats) for mode in modes},
        "by_mode": by_mode, "speed": speed, "null_control": null, "failures": failures, "cells": cells})
    if code and all(f["mode"] == "coalesced" and f["kind"] != "baseline" for f in failures):
        print(f"[bench_collect_owner] only coalescing failed (exit {ONLY_COALESCING_FAILED}): kill-resume can still run, "
              "and shared still gets its verdict", flush=True)
        return ONLY_COALESCING_FAILED
    return code


# ---------------------------------------------------------------------------------------------------------------
# drift
# ---------------------------------------------------------------------------------------------------------------


def load_positions(cell_dir: Path) -> dict[str, np.ndarray]:
    """Every row with a policy target, sorted by (game, ply): its position key, target, chosen move, root value."""
    from chess_anti_engine.replay.shard import load_shard_arrays

    parts: dict[str, list[np.ndarray]] = {"game": [], "ply": [], "policy": [], "move": [], "q": []}
    for shard in sorted((cell_dir / "run" / "gen_0001" / "collect" / "shards").glob("shard_*.zarr")):
        a, _ = load_shard_arrays(shard, lazy=False, validate=True)
        rows = np.asarray(a["has_policy"], dtype=bool)
        parts["game"].append(np.asarray(a["game_id"], dtype=np.int64)[rows])
        parts["ply"].append(np.asarray(a["ply_index"], dtype=np.int64)[rows])
        parts["policy"].append(np.asarray(a["policy_target"], dtype=np.float32)[rows])
        # The sequential-halving survivor: the move the search chose (-1 without one).
        parts["move"].append(np.where(np.asarray(a["has_root_survivor"], dtype=bool),
                                      np.asarray(a["root_survivor_index"], dtype=np.int64), -1)[rows])
        parts["q"].append(np.asarray(a["root_node_q"], dtype=np.float64)[rows])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.lexsort((out["ply"], out["game"]))
    out = {k: v[order] for k, v in out.items()}
    key = np.rec.fromarrays([out["game"], out["ply"]])
    if len(key) and bool((key[1:] == key[:-1]).any()):
        raise ValueError(f"{cell_dir.name}: two rows at one (game, ply)")
    return out


def policy_drift(ref: dict[str, np.ndarray], got: dict[str, np.ndarray]) -> dict[str, Any]:
    """The speed-lever qualification's drift of ``got`` against ``ref`` over the positions both hold: mean total
    variation of the policy target, share of rows whose chosen move differs, mean |root value difference|."""
    where = {pos: i for i, pos in enumerate(zip(got["game"].tolist(), got["ply"].tolist(), strict=True))}
    pairs = [(i, j) for i, pos in enumerate(zip(ref["game"].tolist(), ref["ply"].tolist(), strict=True))
             if (j := where.get(pos)) is not None]
    out: dict[str, Any] = {"compared": len(pairs), "only_ref": len(ref["ply"]) - len(pairs),
                           "only_got": len(got["ply"]) - len(pairs)}
    if not pairs:
        return out
    i, j = np.asarray(pairs).T
    tv = np.empty(len(i))
    for lo in range(0, len(i), 2048):
        p, q = (x[k[lo:lo + 2048]].astype(np.float64) for x, k in ((ref["policy"], i), (got["policy"], j)))
        p, q = (x / np.maximum(x.sum(axis=1, keepdims=True), 1e-12) for x in (p, q))
        tv[lo:lo + 2048] = 0.5 * np.abs(p - q).sum(axis=1)
    return {**out, "tv_mean": float(tv.mean()), "disagree": float((ref["move"][i] != got["move"][j]).mean()),
            "exact_rows": int((tv == 0).sum()), "root_q_abs_mean": float(np.abs(ref["q"][i] - got["q"][j]).mean())}


def drift_limits(noise: dict[str, Any]) -> dict[str, float]:
    return {"tv_mean": RULE["drift_factor"] * noise["tv_mean"] + RULE["tv_abs"],
            "disagree": RULE["drift_factor"] * noise["disagree"] + RULE["disagree_abs"]}


def _forward_chunks(cell: dict[str, Any]) -> int:
    """The forwards a cell's split calls ran as (0 without graph counters)."""
    return int((cell["cuda_graph_stats"] or {}).get("forward_chunks", 0))


def _within(drift: dict[str, Any], limits: dict[str, float]) -> bool:
    return all(drift[k] <= limit for k, limit in limits.items())


def cmd_drift(args: argparse.Namespace) -> int:
    from chess_anti_engine.utils.gpu_gate import require_gpu_idle

    loaded = load_settings(args)
    require_gpu_idle("bench_collect_owner", allow_reason=args.allow_busy_gpu, device=str(loaded.device))
    from chess_anti_engine.simple_rl.collect import validate_settings

    procs, boards = int(loaded.collect_procs), int(loaded.concurrency)
    if procs < 2 or loaded.carry_games:
        raise SystemExit("the drift probe needs --collect-procs 2 or more (it instruments the spawned processes) and no "
                         "carried games (they keep no journal to replay)")
    # One game per board unless --games says otherwise: 768 at 6 processes of 128.
    base = mode_settings(replace(loaded, games=int(args.games or procs * boards)), "per-process", args)
    batch = 64 if int(loaded.gumbel_target_batch) == 1 else 1
    plan = {"x-same": base, "x-chunks": replace(base, eval_chunk_rows=NOISE_CHUNK_ROWS),
            "x-coalesced": mode_settings(base, "coalesced", args), "x-control": replace(base, gumbel_target_batch=batch)}
    for settings in plan.values():
        validate_settings(settings)
    out = _output_dir(args)
    journals = out / "journals"
    journals.mkdir()
    cells = [{"mode": "reference", **_run_cell(out / "r0", base, args, probe={JOURNAL_TEE_ENV: str(journals)})}]
    reference = load_positions(out / "r0")
    drift, failures = {}, []
    for name, settings in plan.items():
        cell = {"mode": name, **_run_cell(out / name, settings, args, probe={REPLAY_ENV: str(journals)})}
        cells.append(cell)
        failures += owner_failures(cell, args.vram_ceiling_mib)
        d = drift[name] = policy_drift(reference, load_positions(out / name))
        # A (game, ply) names one position only while the game's moves are the reference's.
        d["other_moves"] = games_with_other_moves(out / "r0", out / name)
        print(json.dumps({"cell": name, "drift": d}), flush=True)
        if d["only_ref"] or d["only_got"] or not d["compared"] or d["other_moves"]:
            failures.append({"cell": name, "mode": name, "kind": "replay", "stop": True,
                             "why": f"it does not hold exactly the reference's positions ({d['only_ref']} missing, "
                                    f"{d['only_got']} extra of {len(reference['ply'])}, {d['other_moves']} games with "
                                    "other moves): the drift cannot be read"})
        if name == "x-chunks" and cell["cuda"]:
            chunks, before = _forward_chunks(cell), _forward_chunks(cells[0])
            if chunks <= before:
                failures.append({"cell": name, "mode": name, "kind": "replay", "stop": True,
                                 "why": f"its forwards were not split ({chunks} chunks, {before} in the reference): it "
                                        "shows no batch-composition noise"})
        if any(f["stop"] for f in failures):
            break
    complete = len(cells) == 1 + len(plan)
    limits = drift_limits(drift["x-chunks"]) if complete and "tv_mean" in drift["x-chunks"] else None
    if limits is not None and "tv_mean" in drift["x-coalesced"] and not _within(drift["x-coalesced"], limits):
        failures.append({"cell": "x-coalesced", "mode": "coalesced", "kind": "drift", "stop": False,
                         "why": f"its drift {drift['x-coalesced']} is above the tolerance {limits}"})
    sees_a_change = None if limits is None or "tv_mean" not in drift["x-control"] else not _within(drift["x-control"], limits)
    return _report(out, "drift.json", {
        "settings": base.recorded_settings(), "control_target_batch": batch, "complete": complete, "drift": drift,
        "vram_ceiling_mib": args.vram_ceiling_mib,
        "limits": limits, "gate_sees_the_control": sees_a_change, "failures": failures, "cells": cells})


# ---------------------------------------------------------------------------------------------------------------
# kill-resume
# ---------------------------------------------------------------------------------------------------------------


def _children(pid: int) -> list[int]:
    try:
        return [int(p) for t in Path(f"/proc/{pid}/task").iterdir() for p in (t / "children").read_text().split()]
    except OSError:
        return []


def descendants(pid: int) -> list[int]:
    out = _children(pid)
    for child in out:
        out += [p for p in _children(child) if p not in out]
    return out


def _runs(pid: int) -> bool:
    """Whether ``pid`` is a process that has not ended (a zombie has)."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except OSError:
        return False


def _segments(pid: int) -> set[str]:
    """The shared-memory segments ``pid`` maps."""
    try:
        maps = Path(f"/proc/{pid}/maps").read_text().splitlines()
    except OSError:
        return set()
    return {line.split(None, 5)[5] for line in maps if "/dev/shm/" in line}


def _until(predicate: Any, seconds: float, period: float = 0.1) -> bool:
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(period)
    return True


def vram_back(sampler: _VramSampler, before: int, seconds: float = 120.0, period: float = 1.0) -> tuple[bool | None, int | None]:
    """Whether the cards' used memory returns to ``before`` in time, and the last reading. Neither yes nor no (None) when
    that last call failed: what was in use at the end is then not known."""
    last: list[int | None] = [None]

    def returned() -> bool:
        last[0] = sampler.read()
        return last[0] is not None and last[0] <= before + BASELINE_SLACK_MIB

    back = _until(returned, seconds, period=period)
    return None if last[0] is None else back, last[0]


def kill_owner_during_a_collect(cell_dir: Path, settings: Any, args: argparse.Namespace) -> dict[str, Any]:
    """Start a shared collect, SIGKILL its owner once a process has committed games while another still plays, and
    record what is left. The owner is named by its own trace and checked to be the collect's child."""
    from chess_anti_engine.simple_rl.collect import _stop_children

    cell_dir.mkdir()
    gen = cell_dir / "run" / "gen_0001" / "collect"
    trace = cell_dir / "owner_trace.jsonl"
    cuda = str(settings.device).startswith("cuda")
    cards, why_not = vram_cards(settings) if cuda else ([], None)
    sampler = _VramSampler(cards)
    before = sampler.first() if cards else None
    if cuda and before is None:
        raise SystemExit("no VRAM reading before the start, so nothing could show that the killed owner's memory came back "
                         f"({why_not or sampler.why or 'nvidia-smi failed'}): nothing was started")
    proc = mp.get_context("spawn").Process(
        target=_collect_cell, name="bench_cell_kill",
        args=(settings, str(args.checkpoint), str(args.openings), str(cell_dir), True, os.getpid(), {}))
    committed = [gen / "procs" / f"{p:02d}" / "shards" / "shard_00000.commit.json" for p in range(settings.collect_procs)]
    try:
        proc.start()
        began = _until(lambda: proc.exitcode is not None or any(c.is_file() for c in committed), float(args.timeout_s))
        if not began or proc.exitcode is not None:
            raise SystemExit(f"the collect to kill did not commit a game (exit code {proc.exitcode})")
        cell_pid = int(proc.pid or 0)
        header = json.loads(trace.read_text().splitlines()[0])
        owner = int(header["owner_pid"])
        family, segments = descendants(cell_pid), _segments(cell_pid)
        if owner not in _children(cell_pid):
            raise SystemExit(f"the owner {owner} named by {trace} is not a child of the collect {cell_pid}")
        used = sampler.read() if cards else None
        os.kill(owner, signal.SIGKILL)
        killed = time.monotonic()
        proc.join(120)
        record: dict[str, Any] = {
            "transport": header["transport"], "transport_reason": header["transport_reason"],
            "games_committed_before": sum(json.loads(c.read_text())["games_lines"] for c in committed if c.is_file()),
            "collect_exit_code": proc.exitcode, "collect_ended_after_seconds": time.monotonic() - killed,
            "sealed_by_the_killed_attempt": (gen / "manifest.json").exists(), "processes": len(family),
            "segments": len(segments)}
    finally:
        _stop_children([proc])
    _until(lambda: not any(_runs(p) for p in family), 30)
    record["processes_left"] = [p for p in family if _runs(p)]
    record["segments_left"] = sorted(s for s in segments if Path(s).exists())
    if before is not None:
        back, after = vram_back(sampler, before)
        record.update(vram_before_mib=before, vram_at_the_kill_mib=used, vram_after_mib=after, vram_returned=back)
    return record


def cmd_kill_resume(args: argparse.Namespace) -> int:
    from chess_anti_engine.utils.gpu_gate import require_gpu_idle

    loaded = load_settings(args)
    require_gpu_idle("bench_collect_owner", allow_reason=args.allow_busy_gpu, device=str(loaded.device))
    from chess_anti_engine.simple_rl.collect import _stop_children, validate_settings

    games = int(args.games or int(loaded.collect_procs) * int(loaded.concurrency))
    settings = mode_settings(replace(loaded, games=games, rows_per_shard=int(args.rows_per_shard)), args.mode, args)
    validate_settings(settings)
    out = _output_dir(args)
    cell_dir = out / args.mode
    kill = kill_owner_during_a_collect(cell_dir, settings, args)
    print(json.dumps({"kill": kill}), flush=True)
    failures = []

    def expect(ok: bool, why: str, kind: str = "kill-resume") -> None:
        if not ok:
            failures.append({"cell": cell_dir.name, "mode": args.mode, "kind": kind, "stop": False, "why": why})

    expect(kill["collect_exit_code"] not in (0, None), f"the killed collect ended with code {kill['collect_exit_code']}")
    expect(not kill["sealed_by_the_killed_attempt"], "the killed attempt sealed its generation")
    expect(not kill["processes_left"], f"processes outlived the collect: {kill['processes_left']}")
    expect(not kill["segments_left"], f"segments outlived the collect: {kill['segments_left']}")
    returned = kill.get("vram_returned", True)  # no key: not on a card
    expect(returned is not False, f"VRAM did not come back: {kill.get('vram_after_mib')} MiB in use, "
                                  f"{kill.get('vram_before_mib')} before")
    expect(returned is not None, "no VRAM reading after the kill: whether the memory came back is not known", "vram-unread")
    # The same collect again, in the same directory: it must keep the committed games and seal.
    resumed: dict[str, Any] = {}
    if not failures:
        proc = mp.get_context("spawn").Process(
            target=_collect_cell, name="bench_cell_resume",
            args=(settings, str(args.checkpoint), str(args.openings), str(cell_dir), False, os.getpid(), {}))
        try:
            proc.start()
            proc.join()
        finally:
            _stop_children([proc])
        expect(proc.exitcode == 0, f"the resumed collect ended with code {proc.exitcode}")
        if proc.exitcode == 0:
            stats = json.loads((cell_dir / "cell.json").read_text())["stats"]
            kept = sum(int(r["kept_games"]) for p in stats["procs"] for r in p.get("resumes") or [])
            resumed = {"games": stats["games"], "rows": stats["rows"], "games_kept_from_the_killed_attempt": kept,
                       "procs_resumed": stats["procs_resumed"]}
            print(json.dumps({"resumed": resumed}), flush=True)
            expect(stats["games"] == games, f"the resumed collect sealed {stats['games']} of {games} games")
            expect(kept > 0 or bool(stats["procs_resumed"]), "the resumed collect kept no game of the killed attempt")
    return _report(out, "kill_resume.json", {"settings": settings.recorded_settings(), "kill": kill, "resumed": resumed,
                                             "failures": failures})


# ---------------------------------------------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------------------------------------------


def share_after(share: float, cut: float) -> float:
    """The collect's share of a generation once the collect is ``cut`` shorter and everything else takes as long."""
    return share * (1 - cut) / (1 - share * cut)


def _speed_verdict(cut: dict[str, Any] | None, spread: float, share: float, least: float) -> str:
    """ADOPT / NOT ADOPTED / UNREAD for one cut of the collect's wall time. ``least`` is the cut of a GENERATION's time
    that is asked for, ``share`` the collect's part of a generation of the base. The noise is ``spread``: how far two
    equal collects of this run were apart."""
    if cut is None or len(cut["ratio_per_rep"]) < 2:
        return "UNREAD: fewer than two repeats"
    repeats = ", ".join(f"{1 - r:.1%}" for r in cut["ratio_per_rep"].values())
    size = (f"cut {share * cut['cut']:.1%} of a generation, {cut['cut']:.1%} of the collect (repeats {repeats}; spread of "
            f"equal collects {spread:.1%})")
    if share * cut["cut"] >= least:
        if cut["cut"] <= spread or any(r >= 1 for r in cut["ratio_per_rep"].values()):
            return f"UNREAD: {size} is not clear of the noise"
        return f"ADOPT: {size}"
    if share * spread >= RULE["generation_cut_min"]:
        return f"UNREAD: {size}: two equal collects differ by more than the cut being looked for"
    return f"NOT ADOPTED: {size}, below {least:.2%} of a generation ({least / share:.1%} of the collect)"


def verdicts(collect: dict[str, Any], drift: dict[str, Any] | None, kill: dict[str, Any] | None) -> dict[str, str]:
    """The pre-registered rule. Correctness first (it does not depend on timing), then speed."""
    out = {}
    null = collect["null_control"]
    failed: dict[tuple[str, str], str] = {}
    for f in collect["failures"]:
        failed.setdefault((f["mode"], f["kind"]), f["why"])

    def broken(mode: str) -> str | None:
        """What leaves ``mode`` unread or refused before its speed counts."""
        for (_, kind), why in failed.items():
            if kind == "baseline":
                return f"UNREAD: {why}"
        for kind in ("transport", "graphs", "vram-unread"):
            if (mode, kind) in failed:
                return f"UNREAD: not shown to be the configuration under test: {failed[mode, kind]}"
        if (mode, "vram") in failed:
            return f"REJECT: {failed[mode, 'vram']}"
        return None

    def shared_correct() -> str | None:
        if null is not None and not null["same_content"]:
            return "UNREAD: the null control differs, so identity cannot be read"
        # Without its graphs a control ran other kernels, whose rows shared's need not equal; without its memory reading
        # another job may have been on the card.
        for kind in ("graphs", "vram-unread"):
            if ("per-process", kind) in failed:
                return f"UNREAD: the control is not shown to be the configuration under test: {failed['per-process', kind]}"
        if why := broken("shared"):
            return why
        if ("shared", "identity") in failed:
            return f"REJECT: {failed['shared', 'identity']}"
        if why := next((f["why"] for f in (kill or {}).get("failures", []) if f["kind"] != "vram-unread"), None):
            return f"REJECT: owner kill and resume failed: {why}"
        if ("per-process", "control") in failed:
            return f"UNREAD: {failed['per-process', 'control']}"
        if null is None or not all(collect["complete"].get(mode) for mode in ("per-process", "shared")):
            return "UNREAD: the collect cells are incomplete (two repeats of per-process and shared are needed)"
        if collect["control_range"] is None:
            return "UNREAD: no reference was given for the control's pace (--control-manifests)"
        if collect["vram_ceiling_mib"] is None:
            return "UNREAD: memory not judged (no --vram-ceiling-mib)"
        if kill is None:
            return "UNREAD: no kill-resume result"
        if kill["failures"]:
            return f"UNREAD: kill-resume: {kill['failures'][0]['why']}"
        return None

    wrong = shared_correct()
    speed, share = collect["speed"], RULE["collect_share"]
    out["shared"] = wrong or _speed_verdict(speed["shared"], null["wall_spread"], share, RULE["generation_cut_min"])
    if "coalesced" not in collect["modes"]:
        return out
    # Coalescing's own fault first: it is one whatever became of shared.
    if why := broken("coalesced"):
        out["coalesced"] = why
    elif wrong:
        out["coalesced"] = f"UNREAD: it needs a correct shared owner ({wrong})"
    elif not collect["complete"]["coalesced"]:
        out["coalesced"] = "UNREAD: its collect cells are incomplete (two repeats are needed)"
    elif drift is not None and (over := next((f["why"] for f in drift["failures"] if f["kind"] == "vram"), None)):
        out["coalesced"] = f"REJECT: in the drift probe: {over}"
    elif drift is None or not drift["complete"] or drift["limits"] is None or any(
            f["kind"] != "drift" for f in drift["failures"]):
        why = "no result" if drift is None else next((f["why"] for f in drift["failures"] if f["kind"] != "drift"),
                                                     "incomplete")
        out["coalesced"] = f"UNREAD: the drift probe cannot be read ({why})"
    elif drift["failures"]:
        out["coalesced"] = f"REJECT: {drift['failures'][0]['why']}"
    elif drift["vram_ceiling_mib"] is None:
        out["coalesced"] = "UNREAD: memory not judged in the drift probe (no --vram-ceiling-mib)"
    else:
        # The base is the generation with shared: its collect is shorter, and so a smaller part of it. The two shared
        # cells are equal collects too: the noise is the larger of their spread and the controls'.
        walls = collect["by_mode"]["shared"]["wall_seconds"]
        spread = max(null["wall_spread"], max(walls) / min(walls) - 1)
        on_top = _speed_verdict(speed["coalesced_vs_shared"], spread, share_after(share, speed["shared"]["cut"]),
                                RULE["generation_cut_min"])
        if on_top.startswith("ADOPT") and not out["shared"].startswith("ADOPT"):
            # shared alone was not worth taking: the two together must then clear both steps' bars at once.
            both = _speed_verdict(speed["coalesced"], spread, share,
                                  1 - (1 - RULE["generation_cut_min"]) ** 2)
            on_top = f"{both} [against per-process, as shared alone was not adopted; on top of shared: {on_top}]"
        if not drift["gate_sees_the_control"]:
            on_top += " (the drift gate did not see x-control, a known change of the search: its sensitivity is not shown)"
        out["coalesced"] = on_top
    return out


def cmd_verdict(args: argparse.Namespace) -> int:
    def read(path: str | None, name: str) -> dict[str, Any] | None:
        return None if path is None or not (Path(path) / name).is_file() else json.loads((Path(path) / name).read_text())

    collect = read(args.collect, "bench.json")
    if collect is None:
        raise SystemExit(f"--collect: no bench.json in {args.collect}")
    drift = read(args.drift, "drift.json")
    result = verdicts(collect, drift, read(args.kill, "kill_resume.json"))
    # Beside the verdict: the state of the machine under each cell ...
    if control := collect["control_range"]:
        print(f"REFERENCE {1e3 * control['seconds_per_row']:.3f} ms of play a row, median of {len(control['collects'])} "
              f"collects; a control is accepted at {RULE['control_low']:.2f} to {RULE['control_high']:.2f} of it; settings "
              f"that differ [theirs, the run's]: {json.dumps(control['settings_that_differ'])}", flush=True)
    for c in collect["cells"]:
        pace = f", {pace_against(control, c):.3f} of the reference a row" if control else ""
        print(f"CELL {c['cell']}: {c['wall_seconds']:.1f} s, {c['collect_active_seconds']:.1f} of them play{pace}; load "
              f"{c['load1_before']:.1f} and "
              f"{c.get('vram_baseline_mib')} MiB of VRAM before it, peak {c.get('vram_peak_above_baseline_mib')} MiB above",
              flush=True)
    ceiling = collect["vram_ceiling_mib"]
    print(f"MEMORY ceiling: {'none, memory not judged' if ceiling is None else f'{ceiling:.0f} MiB'}", flush=True)
    # ... how large the noise is that the lever's drift was held against, and what a known change of the search does.
    for name, d in (drift or {}).get("drift", {}).items():
        print(f"DRIFT {name}: " + (f"policy target {d['tv_mean']:.5f}, chosen move {d['disagree']:.2%}"
                                   if "tv_mean" in d else "no common position"), flush=True)
    if drift and drift["limits"]:
        print(f"DRIFT tolerance: policy target {drift['limits']['tv_mean']:.5f}, chosen move "
              f"{drift['limits']['disagree']:.2%}", flush=True)
    for lever, verdict in result.items():
        print(f"VERDICT {lever}: {verdict}", flush=True)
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
    def real_collects(name: str, func: Any, help_text: str) -> argparse.ArgumentParser:
        c = sub.add_parser(name, help=help_text)
        c.add_argument("--checkpoint", required=True)
        c.add_argument("--openings", required=True, help="the opening book (train.jsonl)")
        c.add_argument("--settings-json", default=None)
        c.add_argument("--device", default=None)
        c.add_argument("--games", type=int, default=None)
        c.add_argument("--concurrency", type=int, default=None)
        c.add_argument("--sims", type=int, default=None)
        c.add_argument("--collect-procs", type=int, default=None)
        c.add_argument("--seed", type=int, default=None)
        c.add_argument("--coalesce-rows", default="auto", help="the coalesced mode's rows: auto or N")
        c.add_argument("--coalesce-wait-ms", type=float, default=1.0)
        c.add_argument("--vram-ceiling-mib", type=float, default=None,
                       help="stop when an owner's collect peaks above this much VRAM over its cell's starting reading; "
                            "without it memory is not judged and the verdict is UNREAD")
        c.add_argument("--out", required=True)
        add_allow_busy_gpu_argument(c)
        c.set_defaults(func=func)
        return c

    c = real_collects("collect", cmd_collect, "full real collects per mode: identity, null control, speed, VRAM")
    c.add_argument("--modes", default=",".join(MODES))
    c.add_argument("--repeats", type=int, default=1)
    c.add_argument("--warmup-games", type=int, default=0, help="play one per-process collect of N games first, unread")
    c.add_argument("--trace", action="store_true", help="the owner writes one JSON line per batch (owner_trace.jsonl)")
    c.add_argument("--control-manifests", nargs="+", default=[], metavar="MANIFEST",
                   help="sealed collects of a quiet machine with the same settings: the play time per row a per-process "
                        "cell must keep to (control_range); without them the verdict is UNREAD")
    g = sub.add_parser("gpu-tests", help="the owner's CUDA tests behind the GPU gate; a skipped test is a failure")
    g.add_argument("--out", required=True)
    add_allow_busy_gpu_argument(g)
    g.set_defaults(func=cmd_gpu_tests)
    real_collects("drift", cmd_drift, "one collect's positions searched again: coalescing against batch noise")
    k = real_collects("kill-resume", cmd_kill_resume, "kill the owner during a collect, then resume it")
    k.add_argument("--mode", choices=MODES[1:], default="shared")
    k.add_argument("--rows-per-shard", type=int, default=500, help="small, so that games are committed early")
    k.add_argument("--timeout-s", type=float, default=900.0, help="for the first committed games")
    v = sub.add_parser("verdict", help="the pre-registered rule on the three outputs (no device)")
    v.add_argument("--collect", required=True)
    v.add_argument("--drift", default=None)
    v.add_argument("--kill", default=None)
    v.set_defaults(func=cmd_verdict)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if getattr(args, "coalesce_wait_ms", 1.0) < 0 or not math.isfinite(getattr(args, "coalesce_wait_ms", 1.0)):
        raise SystemExit("--coalesce-wait-ms must be a finite number >= 0")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
