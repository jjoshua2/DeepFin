"""CPU tests of the request schedule. No devices, game play, inference or admission."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from scripts import bench_optional_width as bench, width_panel as panel


class _Host:
    """Tiny host buffers holding just row IDs, with observable delayed completion."""

    def __init__(self, path: str, mode: str):
        self.n_slots = 1 if path == "collect" else 2
        self.cuda_graph_shapes = (128, 384, 512) if path == "collect" else (12, 64, 100, 168, 512)
        self._max_batch, self.forward_chunk_rows = 4096, 512
        self._input_bf16 = self._legal_bf16 = self.pads_to_compiled_buckets = False
        self._use_cuda = self._use_amp = self.cuda_graphs = True
        self.stats = {
            "replays": 0,
            "chunked_forwards": 0,
            "forward_chunks": 0,
            "graphs": len(self.cuda_graph_shapes),
            "captures": len(self.cuda_graph_shapes),
            "max_rows": 512,
            "recaptures": 0,
            "eager_relations": 0,
            "eager_over_max_graphs": 0,
            "eager_over_max_rows": 0,
        }
        self.model = SimpleNamespace(_inference_only=True, blocks=[SimpleNamespace(ffn=self)] * 6)
        self._pinned_pols = [torch.zeros(1024, 1) for _ in range(self.n_slots)]
        self._pinned_wdls = [torch.zeros(1024, 1) for _ in range(self.n_slots)]
        self.buf = np.empty((self.n_slots, 1024, 1), np.float32)
        self.mode = mode
        self.trace: list[tuple[str, int, int]] = []
        self.pending: set[int] = set()
        self.totals = np.zeros(3, np.int64)

    @property
    def cuda_graph_stats(self):
        return self.stats.copy()

    def check(self):
        assert not self.pending

    def counts(self):
        return self.totals.tolist()

    def get_input_buffer(self, n, *, slot):
        assert slot not in self.pending
        return self.buf[slot, :n]

    def _finish(self, slot, n):
        self._pinned_pols[slot][:n].copy_(torch.from_numpy(self.buf[slot, :n]))
        self._pinned_wdls[slot][:n].copy_(-torch.from_numpy(self.buf[slot, :n]))
        self.stats["replays"] += 1 + (n > 512)
        if n > 512:
            self.stats["forward_chunks"] += 2
            self.stats["chunked_forwards"] += 1
        if self.mode == "route":
            # Here every fourth row qualifies. All request and chunk lengths are multiples of four.
            self.totals += (n // 4, n // 2 if n >= 64 else n, n)

    def evaluate_inplace(self, n, *, copy_out, slot):
        assert copy_out
        self.trace.append(("sync", slot, n))
        self._finish(slot, n)
        return self._pinned_pols[slot][:n].numpy().copy(), self._pinned_wdls[slot][:n].numpy().copy()

    def evaluate_inplace_async(self, n, *, slot):
        self.trace.append(("issue", slot, n))
        self.pending.add(slot)

        def wait():
            self.trace.append(("wait", slot, n))
            self.pending.remove(slot)
            self._finish(slot, n)

        return (
            self._pinned_pols[slot][:n],
            self._pinned_wdls[slot][:n],
            SimpleNamespace(synchronize=wait),
        )


def _args(tmp_path: Path):
    return SimpleNamespace(
        out=tmp_path,
        pause=tmp_path / "PAUSE",
        stop_all=tmp_path / "STOP_ALL",
        until=1e10,
    )


def _context(tmp_path: Path):
    plan = panel.plan()
    evs = {p: {m: _Host(p, m) for m in panel.MODES} for p in panel.PATHS}
    blocks = [(np.arange(b * 1536, (b + 1) * 1536, dtype=np.float32)[:, None], None) for b in range(12)]
    proof: dict[str, Any] = {}
    for path, waves in plan["paths"].items():
        assert sum(n for _, _, _, n, _ in bench.jobs(waves)) == 1536
        bill = 768 if path == "collect" else 774
        assert sum(c for _, _, _, _, c in bench.jobs(waves)) == bill
        for b, (x, _) in enumerate(blocks):
            tail = {}
            for mode, ev in evs[path].items():
                results = bench.serve(ev, waves, x, True)
                assert np.array_equal(np.concatenate([p for p, _ in results]), x)
                assert np.array_equal(np.concatenate([w for _, w in results]), -x)
                if path == "odds":
                    assert ev.trace[2:6] == [
                        ("issue", 0, 680),
                        ("issue", 1, 680),
                        ("wait", 0, 680),
                        ("wait", 1, 680),
                    ]
                else:
                    assert ev.trace[0] == ("sync", 0, 128)
                ev.trace.clear()
                tail[mode] = bench.tail_hashes(ev, waves)
            proof[f"{path}_{b}"] = {"tail": tail, "expected": [384, bill, 1536]}
    return SimpleNamespace(evs=evs, blocks=blocks, args=_args(tmp_path), paths=plan["paths"]), {
        "blocks": proof
    }


def test_every_timed_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No real time, permit or GPU service. Only exercise the scheduling layer.
    ctx, proof = _context(tmp_path)
    monkeypatch.setattr(
        bench,
        "time",
        SimpleNamespace(time=lambda: 1, perf_counter_ns=iter(range(384)).__next__),
    )
    bench.measure(ctx, proof)
    data = json.loads((tmp_path / "intervals.json").read_text())
    assert panel.calc(data)["score"] == 1
    slots = json.loads((tmp_path / "slots.json").read_text())
    assert len(slots) == 192
    assert sum(s["after"]["replays"] - s["before"]["replays"] for s in slots) == 3168
    tally = Counter()
    for group in ctx.evs.values():
        for ev in group.values():
            assert not ev.pending
            tally.update(n for op, _, n in ev.trace if op != "wait")
    assert tally.total() == 2304
    assert sum(k * v for k, v in tally.items()) == 884736


@pytest.mark.parametrize(
    "bad",
    [
        "replays",
        "forward_chunks",
        "chunked_forwards",
        "recaptures",
        "selected",
        "extra",
        "live",
        "tail",
        "pause",
        "stop",
    ],
)
def test_bad_service_cannot_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    ctx, proof = _context(tmp_path)
    monkeypatch.setattr(
        bench,
        "time",
        SimpleNamespace(time=lambda: 1, perf_counter_ns=iter(range(384)).__next__),
    )
    worker = ctx.evs["collect"]["short"]
    truth = proof["blocks"]["collect_0"]
    if bad in ("selected", "extra", "live"):
        truth["expected"][("selected", "extra", "live").index(bad)] += 1
    elif bad == "tail":
        truth["tail"]["short"]["0"] = "wrong"
    elif bad in ("pause", "stop"):
        (ctx.args.pause if bad == "pause" else ctx.args.stop_all).touch()
    else:
        run = worker._finish

        def wrong(slot, n):
            run(slot, n)
            worker.stats[bad] += 1

        monkeypatch.setattr(worker, "_finish", wrong)
    with pytest.raises((RuntimeError, ValueError)):
        bench.measure(ctx, proof)
    assert not (tmp_path / "intervals.json").exists()


@pytest.mark.parametrize(
    "outcome",
    [
        "stop",
        "unapproved",
        "broken",
        "inherited",
        "allow",
        "test",
        "OK inherited",
        "OK allowed",
        "OK cpu-only",
        "OK no-gpu",
        "refused",
        "OK",
    ],
)
def test_only_fresh_admission_starts_service(tmp_path, monkeypatch, outcome):
    # Exercise main() in process. No subprocess, actual admission or device access.
    from chess_anti_engine.utils import gpu_gate

    args = _args(tmp_path)
    args.out = tmp_path / "result"
    args.permit = tmp_path / "permit"
    args.study = tmp_path / "evidence"
    args.revision = "d" * 40
    calls = []

    def permit(*_args):
        calls.append("permit")
        if outcome == "unapproved":
            raise ValueError("invalid permit")

    def study(path):
        assert path == args.study
        calls.append("study")
        if outcome == "broken":
            raise ValueError("bad inputs")

    def admit(name, *, device):
        assert name == "bench_optional_width"
        assert device == "cuda"
        assert not args.out.exists()
        calls.append("gate")
        if outcome == "refused":
            raise SystemExit(8)
        return SimpleNamespace(status=outcome, notes=[])

    def service(a, journal):
        assert a is args
        assert journal["gate"] == "OK"
        assert args.out.is_dir()
        calls.append("service")

    for label, name in (
        ("allow", gpu_gate.ENV_ALLOW),
        ("test", gpu_gate.ENV_TEST),
        ("inherited", gpu_gate.ENV_PASSED),
    ):
        if outcome == label:
            monkeypatch.setenv(name, "invalid")
        else:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        bench,
        "time",
        SimpleNamespace(time=lambda: 1, time_ns=lambda: 2, perf_counter_ns=lambda: 3),
    )
    monkeypatch.setattr(bench, "sys", SimpleNamespace(modules={}))
    monkeypatch.setattr(bench, "ROOT", Path.cwd())
    monkeypatch.setattr(bench.argparse.ArgumentParser, "parse_args", lambda self: args)
    monkeypatch.setattr(gpu_gate, "require_gpu_idle", admit)
    monkeypatch.setattr(panel, "require_permit", permit)
    monkeypatch.setattr(panel, "check_study", study)
    monkeypatch.setattr(bench, "run", service)
    if outcome == "stop":
        args.stop_all.touch()
    if outcome == "OK":
        bench.main()
        assert calls == ["permit", "study", "gate", "service"]
        assert (args.out / "SHA256SUMS").is_file()
    else:
        with pytest.raises((ValueError, RuntimeError, SystemExit)):
            bench.main()
        assert not args.out.exists()
        if outcome in ("stop", "allow", "test", "inherited"):
            assert calls == []
        elif outcome == "unapproved":
            assert calls == ["permit"]
        elif outcome == "broken":
            assert calls == ["permit", "study"]
        else:
            assert calls == ["permit", "study", "gate"]
