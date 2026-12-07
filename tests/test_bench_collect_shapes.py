from __future__ import annotations

import argparse
import json
import shlex
import signal
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import chess
import pytest

from chess_anti_engine.simple_rl import collect
from scripts import bench_collect_shapes as bench
from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint


def test_dry_run_lists_all_cells_without_touching_outputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "scratch output"
    assert bench.main(["--checkpoint", str(tmp_path / "missing.pt"), "--openings-dir", str(tmp_path),
                       "--output-dir", str(output), "--run-config", str(tmp_path / "missing.json"),
                       "--games", "1920", "--seconds", "17", "--warmup-seconds", "25",
                       "--auto-eval-max-batch", "--dry-run"]) == 0
    commands = [shlex.split(line) for line in capsys.readouterr().out.splitlines()]
    assert [cmd[cmd.index("--cell") + 1] for cmd in commands] == [
        "1x128", "1x384", "1x768", "2x384", "3x256", "6x128", "6x128s", "8x128s", "12x128s",
        "6x256s", "6x128c", "8x128c", "12x128c", "16x128c", "12x64c", "ceiling"]
    for cmd in commands:
        assert cmd[cmd.index("--output-dir") + 1] == str(output / cmd[cmd.index("--cell") + 1])
        assert cmd[cmd.index("--seconds") + 1] == "17.0"
        assert cmd[cmd.index("--warmup-seconds") + 1] == "25.0"
        assert cmd[cmd.index("--games") + 1] == "1920"
        assert "--auto-eval-max-batch" in cmd
    assert not output.exists()


@pytest.mark.parametrize("extra", [[], ["--cell", "6x128c"]])
def test_existing_output_is_refused_before_running(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                    extra: list[str]) -> None:
    args = ["--checkpoint", "missing.pt", "--openings-dir", str(tmp_path), "--output-dir", str(tmp_path),
            "--run-config", "missing.json", *extra]
    with pytest.raises(SystemExit, match="2"):
        bench.main(args)
    assert "--output-dir already exists" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    with pytest.raises(SystemExit, match="2"):
        bench.main([*args, "--device", "cuda:²"])
    assert "Allowed values are cuda and cuda:N" in capsys.readouterr().err


def test_shape_override_preserves_pinned_search(tmp_path: Path) -> None:
    args = argparse.Namespace(openings_dir=tmp_path, generation=4, cell="3x256", device="cuda:0",
                              games=None, auto_eval_max_batch=False)
    pinned = {"games": 3840, "collect_procs": 6, "concurrency": 128, "sims": 100, "full_prob": 0.25,
              "fast_sims": 16, "no_tree_reuse": True, "root_full_width": True, "topk": 32,
              "seed": 73, "syzygy": "/some/tablebases", "eval_max_batch": 32768, "eval_chunk_rows": 256}
    settings = bench.settings_from_run(args, tmp_path, pinned)
    assert (settings.collect_procs, settings.concurrency, settings.games) == (3, 256, 3840)
    assert (settings.sims, settings.full_prob, settings.fast_sims, settings.topk) == (100, 0.25, 16, 32)
    assert settings.draw_rule == "claimable"
    assert settings.seed == 73
    assert settings.root_full_width
    assert not settings.tree_reuse
    assert settings.eval_chunk_rows == 256
    assert settings.eval_max_batch == 32768
    args.auto_eval_max_batch = True
    assert bench.settings_from_run(args, tmp_path, pinned).eval_max_batch is None
    args.cell = "12x128s"
    settings = bench.settings_from_run(args, tmp_path, pinned)
    assert (settings.collect_procs, settings.concurrency, settings.collect_evaluator) == (12, 128, "shared")
    assert settings.collect_coalesce_rows == 0
    args.cell = "16x128c"
    settings = bench.settings_from_run(args, tmp_path, pinned)
    assert (settings.collect_procs, settings.concurrency, settings.collect_evaluator) == (16, 128, "shared")
    assert collect.realised_collect_coalesce_rows(settings) > 0
    assert collect.realised_collect_coalesce_rows(settings) % collect.realised_eval_chunk_rows(settings) == 0


def test_rates_use_only_batches_from_completed_steps(tmp_path: Path) -> None:
    trace = tmp_path / "evals.jsonl"
    trace.write_text("".join(json.dumps({"t": ts, "pid": pid, "call_rows": rows,
                                         "live_rows": live, "chunks": chunks}) + "\n"
                             for ts, pid, rows, live, chunks in [
                                 (0.5, 100, 128, 100, 1), (1.5, 100, 128, 100, 1),
                                 (2.5, 101, 272, 260, 2), (3.5, 100, 32, 32, 1),
                                 (5.5, 102, 30, 30, 1), (9.5, 101, 32, 32, 1)]))
    processes = [{"proc": 0, "pid": 100, "through": 3.0, "finished": 15.0, "plies": 20, "simulations": 130},
                 {"proc": 1, "pid": 101, "through": 8.0, "finished": 13.0, "plies": 30, "simulations": 170},
                 {"proc": 2, "pid": 102, "through": None, "finished": 14.0, "plies": 0, "simulations": 0}]
    rates = bench.collect_rates({"started": 1.0, "deadline": 11.0, "procs": processes}, trace)
    assert rates["workers_measured"] == 2
    assert rates["padded_forward_rows_per_s"] == 49.4
    assert rates["live_evaluated_rows_per_s"] == pytest.approx(100 / 2 + 260 / 7)
    assert rates["gpu_forwards_per_s"] == 0.6
    assert rates["mean_eval_batch_size"] == pytest.approx(494 / 6)
    assert rates["mean_evaluator_request_size"] == 200
    assert rates["finish_order"] == [1, 2, 0]
    assert rates["plies_per_s"] == pytest.approx(20 / 2 + 30 / 7)
    assert rates["simulations_per_s"] == pytest.approx(130 / 2 + 170 / 7)


def test_shared_rates_attribute_requests_to_worker_and_clip_owner_busy_time(tmp_path: Path) -> None:
    trace = tmp_path / "owner.jsonl"
    trace.write_text("".join(
        json.dumps({"proc": p, "submitted": queued, "started": start, "finished": end,
                    "call_rows": 8, "live_rows": 6, "chunks": 2}) + "\n"
        for p, queued, start, end in [(0, 0.5, 1.0, 2.0), (1, 1.0, 2.0, 3.0), (0, 3.0, 4.0, 6.0)]))
    procs = [{"proc": p, "pid": 10 + p, "through": cutoff, "finished": 6, "plies": 1, "simulations": 5}
             for p, cutoff in [(0, 2.5), (1, 3.5)]]
    rates = bench.collect_rates({"started": 1.0, "deadline": 5.0, "procs": procs,
                                 "shared_owner": {"requests": str(trace)}}, tmp_path / "unused")
    assert rates["padded_forward_rows_per_s"] == 4
    assert rates["live_evaluated_rows_per_s"] == pytest.approx(6 / 1.5 + 6 / 2.5)
    assert rates["gpu_forwards_per_s"] == 1
    assert rates["owner_busy_fraction"] == 0.75
    assert rates["mean_request_wait_seconds"] == 0.75


def test_coalesced_rates_count_batch_spans_once(tmp_path: Path) -> None:
    trace = tmp_path / "owner.jsonl"
    records = [{"kind": "batch", "started": 1.0, "finished": 2.5, "chunks": 1, "forward_rows": 16,
                "graph_captures": 1},
               {"kind": "batch", "started": 3.0, "finished": 4.0, "chunks": 2, "forward_rows": 32,
                "sync_seconds": 0.75, "copy_out_seconds": 0.125, "graph_captures": 2},
               *({"kind": "request", "proc": p, "submitted": 2.75, "started": 3.0, "finished": 4.0,
                  "call_rows": 10, "live_rows": 8} for p in range(2))]
    trace.write_text("".join(json.dumps(r) + "\n" for r in records))
    processes = [{"proc": p, "since": since, "through": 4.5, "finished": 5.0, "plies": 1, "simulations": 5}
                 for p, since in enumerate((3.25, 4.25))]
    rates = bench.collect_rates({"started": 2.0, "deadline": 6.0, "procs": processes,
                                 "shared_owner": {"requests": str(trace)}}, tmp_path / "unused")
    assert rates["owner_busy_fraction"] == 1.5 / 4
    assert rates["gpu_forwards_per_s"] == 3 / 4
    assert rates["mean_eval_batch_size"] == 16
    assert rates["live_evaluated_rows_per_s"] == 8 / 1.25
    assert rates["padded_forward_rows_per_s"] == 48 / 4
    assert rates["owner_batches_timed"] == 1
    assert rates["owner_graph_captures_timed"] == 2
    assert rates["owner_mean_spans_seconds"] == {"sync": 0.75, "copy_out": 0.125, "service": 1.0}


def test_warmup_excludes_steps_crossing_start(monkeypatch: pytest.MonkeyPatch) -> None:
    tick = iter([10, 11, 12, 20])
    monkeypatch.setattr(collect.time, "monotonic", lambda: next(tick))
    bench_window = collect._BenchmarkWindow(20, Mock(), 10.5)
    bench_window.simulations = lambda: bench_window.plies * 10
    for step in (1, 2, 3, 4):
        bench_window.plies = step
        bench_window.snapshot()
    assert bench_window.sample == {"plies": 1, "simulations": 10, "since": 11, "through": 12}
    assert bench_window.deadline_reached


def test_deadline_keeps_complete_step_counts_without_sealing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class EndAfterTwoSteps(collect._BenchmarkWindow):
        steps = 0

        def on_step(self) -> None:
            self.steps += 1
            if self.steps == 3:
                self.deadline = time.monotonic()
            super().on_step()

    monkeypatch.setattr(collect, "_BenchmarkWindow", EndAfterTwoSteps)
    monkeypatch.setattr(collect, "_open_stockfish", quiet_stockfish)
    checkpoint = save_tiny_checkpoint(tmp_path / "model.pt")
    openings = tmp_path / "train.jsonl"
    openings.write_text(json.dumps({"id": "o0", "book": 1, "line": chess.STARTING_FEN + " | e2e4"}) + "\n")
    output = tmp_path / "bench" / "gen_0001" / "collect"
    settings = collect.CollectSettings(games=1, concurrency=1, book_mix=(1.0,), sims=8, max_plies=20)
    result = collect.collect_generation(gen_dir=output, generation=1, checkpoint=checkpoint,
                                        train_jsonl=openings, settings=settings, benchmark_seconds=100)
    (record,) = result["procs"]
    assert record["plies"] == 1
    assert 0 < record["simulations"] <= 8
    assert record["deadline_reached"]
    assert record["through"] >= result["started"]
    assert record["games"] == 0
    assert not (output / "manifest.json").exists()
    assert not (output / "procs/00/done.json").exists()
    assert (output / "procs/00/benchmark.json").exists()
    assert len((output / "procs/00/journal.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("stop", ["deadline", "sigterm"])
def test_cell_writes_summary_when_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str) -> None:
    # Use a mock cell environment and backend. The process still has CUDA hidden.
    monkeypatch.setattr(bench, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(bench, "settings_from_run", Mock())
    monkeypatch.setattr(bench.sys, "path", list(bench.sys.path))
    monkeypatch.setattr(bench.sys, "dont_write_bytecode", True)
    config = tmp_path / "run_config.json"
    config.write_text('{"settings": {}}')
    out = tmp_path / "cell"
    trace = out / "evals.jsonl"

    def finish(**kwargs: Path) -> dict[str, object]:
        record = kwargs["gen_dir"] / "procs/00/benchmark.json"
        record.parent.mkdir(parents=True)
        worker = {"proc": 0, "pid": 123, "finished": 4, "since": 1, "through": 2, "plies": 1,
                  "simulations": 5, "active_seconds": 3, "first_step": 1, "deadline_reached": stop == "deadline"}
        record.write_text(json.dumps(worker))
        trace.write_text('{"pid":123,"t":1.5,"call_rows":8,"live_rows":5,"chunks":1}\n')
        if stop == "sigterm":
            signal.raise_signal(signal.SIGTERM)
        return {"started": 1, "deadline": 3, "procs": [worker]}

    monkeypatch.setattr(collect, "collect_generation", finish)
    args = ["--cell", "6x128c", "--checkpoint", "unused.pt", "--openings-dir", str(tmp_path),
            "--output-dir", str(out), "--run-config", str(config), "--seconds", "2"]
    previous = signal.getsignal(signal.SIGTERM)
    if stop == "sigterm":
        with pytest.raises(SystemExit, match="143"):
            bench.main(args)
    else:
        assert bench.main(args) == 0
    assert signal.getsignal(signal.SIGTERM) == previous
    summary = json.loads((out / "summary.json").read_text())
    assert summary["trace_files"] == [str(trace)]
    if stop == "sigterm":
        assert summary["status"] == "terminated"
        assert summary["live_evaluated_rows_per_s"] is None
        assert summary["worker_record_files"] == [str(out / "gen_0001/collect/procs/00/benchmark.json")]
    else:
        assert summary["status"] == "complete"
        assert summary["live_evaluated_rows_per_s"] == 5
        assert summary["padded_forward_rows_per_s"] == 4
