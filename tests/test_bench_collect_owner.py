"""``scripts/bench_collect_owner.py`` on the CPU: the transport harness and the four qualification commands."""
from __future__ import annotations

import json
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.simple_rl import collect
from scripts import bench_collect_owner as bench
from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint
from tests.test_simple_rl_collect_procs import _openings


def test_transport_counts_forwards_and_every_worker_checks_its_rows(tmp_path: Path) -> None:
    """The wait is an upper bound (a batch goes once every worker has a request queued), so it is set far above any
    scheduling delay: at 5 ms, workers that shared two cores never met in a batch."""
    assert bench.main(["transport", "--workers", "3", "--rows", "8", "--channels", "4", "--requests", "40",
                       "--forward-ms", "0.5", "--row-us", "0", "--coalesce", "off,auto",
                       "--coalesce-wait-ms", "2000", "--out", str(tmp_path)]) == 0
    off, auto = json.loads((tmp_path / "transport.json").read_text())["results"]
    assert off["coalesce_rows"] == 0
    assert auto["coalesce_rows"] == 24
    assert off["forwards"] == 3 * 40
    assert off["forwards_per_k_requests"] == pytest.approx(3.0)
    assert off["multi_worker_batches"] == 0
    # Coalescing: fewer forwards than requests, each batch within the bound.
    assert auto["forwards"] < 3 * 40
    assert auto["multi_worker_batches"] > 0
    assert auto["owner"]["batch_rows_hist"]
    assert max(int(k) for k in auto["owner"]["batch_rows_hist"]) <= 32
    for result in (off, auto):
        assert result["owner"]["requests"] == 3 * 40
        assert result["owner"]["rows"] == 3 * 40 * 8
        assert result["latency_p95_ms"] >= result["latency_p50_ms"] > 0


def test_transport_fails_when_a_worker_gets_another_workers_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The harness's own check is live: an owner that scatters a batch's outputs to the wrong slot fails it."""
    from chess_anti_engine.simple_rl import shared_evaluator as owner_mod

    serve = owner_mod._CpuHostTransport.serve

    def crossed(self: Any, parts: list[Any], *rest: Any) -> int:
        chunks = serve(self, parts, *rest)
        if len(parts) > 1:  # hand the first part's rows the second part's outputs
            (a, src_a, _), (b, src_b, _) = parts[0], parts[1]
            n = min(src_a.stop - src_a.start, src_b.stop - src_b.start)
            a.worker.slot.policy[src_a.start:src_a.start + n] = b.worker.slot.policy[src_b.start:src_b.start + n]
        return chunks

    monkeypatch.setattr(owner_mod._CpuHostTransport, "serve", crossed)
    with pytest.raises(RuntimeError, match="synthetic workers failed"):
        bench.main(["transport", "--workers", "3", "--rows", "8", "--channels", "4", "--requests", "40",
                    "--forward-ms", "0.5", "--row-us", "0", "--coalesce", "auto", "--coalesce-wait-ms", "2000",
                    "--out", str(tmp_path)])


def quiet_cell(*args: Any) -> None:
    """The bench's collect cell (in its own spawned process) with the tests' silent engine."""
    collect._open_stockfish = quiet_stockfish
    bench._collect_cell(*args)


def test_collect_runs_every_mode_counterbalanced_and_rows_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt = save_tiny_checkpoint(tmp_path / "net.pt")
    openings = _openings(tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"games": 4, "concurrency": 2, "sims": 8, "max_plies": 14, "rows_per_shard": 25,
                                    "book_mix": [1.0], "collect_procs": 2, "seed": 77}))
    monkeypatch.setattr(bench, "_collect_cell", quiet_cell)
    out = tmp_path / "bench"
    assert bench.main(["collect", "--checkpoint", str(ckpt), "--openings", str(openings), "--settings-json",
                       str(settings), "--device", "cpu", "--repeats", "2", "--trace", "--out", str(out)]) == 0
    result = json.loads((out / "bench.json").read_text())
    order = [(c["rep"], c["mode"]) for c in result["cells"]]
    assert order == [(0, "per-process"), (0, "shared"), (0, "coalesced"),
                     (1, "coalesced"), (1, "shared"), (1, "per-process")]
    assert len({(c["rows"], c["games"]) for c in result["cells"]}) == 1  # the same collect in every mode
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{"cell"')]
    assert [p.get("transport") for p in printed] == [None, "host", "host", "host", "host", None]  # said, not only filed
    for cell in result["cells"]:
        if cell["mode"] == "per-process":
            assert "owner" not in cell
        else:
            owner = cell["owner"]
            assert owner["transport"] == "host"
            assert owner["requests"] > 0
            assert (owner["coalesce_rows"] > 0) == (cell["mode"] == "coalesced")
            assert (out / f"r{cell['rep']}-{cell['mode']}" / "owner_trace.jsonl").is_file()
    assert set(result["by_mode"]) == {"per-process", "shared", "coalesced"}
    assert result["failures"] == []
    assert result["complete"] is True
    null, = result["null_control"]["pairs"]
    assert (null["cells"], null["same_content"]) == (["r0-per-process", "r1-per-process"], True)
    assert null["move_drift"]["identical_games"] == 1.0
    # On the CPU every mode plays the per-process games: identity, and drift reads as none.
    for cell in result["cells"]:
        if cell["mode"] != "per-process":
            assert cell["same_content_as_per_process"] is True
            drift = cell["move_drift_vs_per_process"]
            assert drift["games_compared"] == 4
            assert drift["identical_games"] == 1.0
            assert drift["unpaired"] == 0
    with pytest.raises(SystemExit, match="not empty"):
        bench.main(["collect", "--checkpoint", str(ckpt), "--openings", str(openings), "--settings-json",
                    str(settings), "--device", "cpu", "--out", str(out)])


def test_move_drift_pairs_games_by_id_and_finds_the_first_split(tmp_path: Path) -> None:
    def cell(name: str, games: list[dict[str, Any]]) -> Path:
        path = tmp_path / name / "run" / "gen_0001" / "collect"
        path.mkdir(parents=True)
        (path / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
        return tmp_path / name

    ref = cell("ref", [{"game_id": 1, "uci": ["e2e4", "e7e5", "g1f3", "b8c6"], "result": "1-0"},
                       {"game_id": 2, "uci": ["d2d4", "d7d5"], "result": "1/2-1/2"}])
    other = cell("other", [{"game_id": 1, "uci": ["e2e4", "e7e5", "f1c4", "g8f6"], "result": "0-1"},
                           {"game_id": 2, "uci": ["d2d4", "d7d5"], "result": "1/2-1/2"},
                           {"game_id": 3, "uci": ["c2c4"], "result": "1-0"}])
    assert bench.move_drift(ref, other) == {"games_compared": 2, "unpaired": 1, "identical_games": 0.5,
                                            "same_result": 0.5, "first_split_fraction_mean": 0.5}


@pytest.mark.parametrize(("settings", "visible", "order", "smi", "want"), [
    # The collect's process devices, not --device: every process on cuda:1.
    ({"device": "cuda:0", "collect_devices": ("cuda:1",)}, None, "PCI_BUS_ID", "0, GPU-a, 100\n1, GPU-b, 900\n", 900),
    # torch's cuda:0 is the card CUDA_VISIBLE_DEVICES names (nvidia-smi index 1).
    ({"device": "cuda:0"}, "1", "PCI_BUS_ID", "0, GPU-a, 100\n1, GPU-b, 900\n", 900),
    ({"device": "cuda:0"}, "GPU-b", None, "0, GPU-a, 100\n1, GPU-b, 900\n", 900),
    # Two cards and torch's own order: no index can be trusted, so nothing is read.
    ({"device": "cuda:0"}, None, None, "0, GPU-a, 100\n1, GPU-b, 900\n", None),
    ({"device": "cuda:0"}, None, None, "0, GPU-a, 100\n", 100),
])
def test_vram_is_read_on_the_card_the_collect_uses(monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any],
                                                   visible: str | None, order: str | None, smi: str,
                                                   want: int | None) -> None:
    from types import SimpleNamespace

    for name, value in (("CUDA_VISIBLE_DEVICES", visible), ("CUDA_DEVICE_ORDER", order)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: SimpleNamespace(stdout=smi))
    cs = collect.CollectSettings(games=4, collect_procs=1, **settings)
    cards, why = bench.vram_cards(cs)
    assert why is None
    sampler = bench._VramSampler(cards)
    assert sampler.read() == want
    assert (sampler.why is None) == (want is not None)


# ---------------------------------------------------------------------------------------------------------------
# What fails the qualification
# ---------------------------------------------------------------------------------------------------------------


def _cell(rep: int, mode: str, wall: float = 100.0, **kw: Any) -> dict[str, Any]:
    out = {"cell": f"r{rep}-{mode}", "cuda": True, "wall_seconds": wall, "rows_per_s": 1.0, "content_digest": "same",
           "eager_over_max_graphs": 0, "vram_baseline_mib": 1000, "vram_peak_above_baseline_mib": 3000}
    if mode != "per-process":
        out |= {"owner": {}, "transport": "direct", "transport_reason": None}
    return out | kw


def _run_collect_cells(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changes: dict[str, dict[str, Any]],
                       *flags: str) -> tuple[int, dict[str, Any]]:
    """``bench collect`` with its cells' summaries given instead of played."""
    played = []

    def run_cell(cell_dir: Path, settings: Any, _args: Any, **_kw: Any) -> dict[str, Any]:
        played.append(cell_dir.name)
        if cell_dir.name == "warmup":
            return {}
        rep, mode = cell_dir.name[1:].split("-", 1)
        assert (settings.collect_evaluator == "per-process") == (mode == "per-process")
        return _cell(int(rep), mode, **changes.get(cell_dir.name, {}))

    monkeypatch.setattr(bench, "_run_cell", run_cell)
    monkeypatch.setattr(bench, "move_drift", lambda *_a: {})
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"games": 4, "concurrency": 2, "book_mix": [1.0], "collect_procs": 2}))
    out = tmp_path / "out"
    code = bench.main(["collect", "--checkpoint", "net.pt", "--openings", "book", "--settings-json", str(settings),
                       "--device", "cpu", "--repeats", "2", "--out", str(out), *flags])
    result = json.loads((out / "bench.json").read_text())
    return code, {**result, "played": played}


def test_a_clean_run_passes_and_measures_the_null_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, result = _run_collect_cells(tmp_path, monkeypatch, {
        "r0-per-process": {"wall_seconds": 100.0}, "r1-per-process": {"wall_seconds": 102.0},
        "r0-shared": {"wall_seconds": 90.0}, "r1-shared": {"wall_seconds": 91.8},
        "r0-coalesced": {"wall_seconds": 81.0, "content_digest": "moved"},  # coalescing may move rows: no failure
        "r1-coalesced": {"wall_seconds": 82.62}}, "--warmup-games", "2")
    assert (code, result["failures"], result["complete"]) == (0, [], True)
    assert result["played"][0] == "warmup"
    assert len(result["cells"]) == 6  # the warm-up is in no reading
    assert result["null_control"]["same_content"] is True
    assert result["null_control"]["wall_spread"] == pytest.approx(0.02)
    assert result["speed"]["shared"] == {"ratio_per_rep": {"0": pytest.approx(0.9), "1": pytest.approx(0.9)},
                                         "cut": pytest.approx(0.1)}
    assert result["speed"]["coalesced_vs_shared"]["cut"] == pytest.approx(0.1)
    assert result["speed"]["coalesced"]["cut"] == pytest.approx(0.19)


@pytest.mark.parametrize(("changes", "flags", "why", "stops"), [
    ({"r0-shared": {"content_digest": "other"}}, [], "not the per-process collect's", False),
    ({"r1-per-process": {"content_digest": "other"}}, [], "two per-process collects of the same settings and seed differ",
     False),
    ({"r0-shared": {"transport": "host", "transport_reason": "no lock"}}, [], "transport was host, not direct: no lock", True),
    ({"r0-coalesced": {"transport": "host"}}, [], "transport was host, not direct", True),
    ({"r1-shared": {"eager_over_max_graphs": 7}}, [], "7 forwards ran without a graph", False),
    ({"r0-per-process": {"eager_over_max_graphs": 1}}, [], "1 forwards ran without a graph", False),
    ({"r0-shared": {"eager_over_max_graphs": None}}, [], "no CUDA graph counters", False),
    ({"r0-shared": {"vram_peak_above_baseline_mib": 5000}}, ["--vram-ceiling-mib", "4000"], "over the 4000 MiB ceiling",
     True),
    ({"r0-shared": {"vram_peak_above_baseline_mib": None}}, ["--vram-ceiling-mib", "4000"], "no VRAM reading", True),
    ({"r0-coalesced": {"vram_baseline_mib": 1600}}, [], "started with 1600 MiB of VRAM in use", True),
])
def test_the_collect_benchmark_exits_non_zero_when_it_measured_something_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    changes: dict[str, dict[str, Any]], flags: list[str], why: str, stops: bool,
) -> None:
    code, result = _run_collect_cells(tmp_path, monkeypatch, changes, *flags)
    assert code == 1
    assert any(why in f["why"] for f in result["failures"]), result["failures"]
    assert why in capsys.readouterr().out
    assert result["complete"] is not stops
    assert (len(result["played"]) < 6) is stops  # no GPU time for cells that would share the fault


def test_on_the_cpu_the_host_transport_and_no_graphs_are_no_failure() -> None:
    cell = _cell(0, "shared", cuda=False, transport="host", eager_over_max_graphs=None)
    assert bench.owner_failures(cell, None) == []


# ---------------------------------------------------------------------------------------------------------------
# Killing the benchmark
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_killing_the_benchmark_ends_its_collect_and_every_descendant(tmp_path: Path, sig: signal.Signals) -> None:
    """The collect cell, its owner and its workers: signals go only to the benchmark this test started."""
    save_tiny_checkpoint(tmp_path / "net.pt")
    _openings(tmp_path)
    (tmp_path / "settings.json").write_text(json.dumps({
        "games": 200, "concurrency": 2, "sims": 16, "max_plies": 60, "rows_per_shard": 10, "book_mix": [1.0],
        "collect_procs": 2}))
    commits = tmp_path / "out/r0-shared/run/gen_0001/collect/procs"
    with (tmp_path / "bench.log").open("w") as log, subprocess.Popen(
        [sys.executable, "-m", "tests.test_bench_collect_owner", str(tmp_path)], stdout=log, stderr=log,
    ) as proc:
        family: list[int] = []
        try:
            playing = bench._until(lambda: proc.poll() is not None or any(commits.glob("*/shards/*.commit.json")), 90)
            assert playing, (tmp_path / "bench.log").read_text()
            assert proc.poll() is None, (tmp_path / "bench.log").read_text()
            family = bench.descendants(proc.pid)
            # The cell, its owner and two workers, and the resource trackers of both spawning processes.
            assert len(family) >= 4
            proc.send_signal(sig)
            assert proc.wait(timeout=20) != 0
            assert bench._until(lambda: not any(bench._runs(p) for p in family), 15), (
                [p for p in family if bench._runs(p)], family)
        finally:
            if proc.poll() is None:
                proc.kill()


# ---------------------------------------------------------------------------------------------------------------
# drift, kill-resume, verdict
# ---------------------------------------------------------------------------------------------------------------


def _small_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **settings: Any) -> list[str]:
    monkeypatch.setattr(bench, "_collect_cell", quiet_cell)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"concurrency": 4, "sims": 8, "max_plies": 14, "rows_per_shard": 25, "book_mix": [1.0],
                                "collect_procs": 2, "seed": 77, "gumbel_target_batch": 64, **settings}))
    return ["--checkpoint", str(save_tiny_checkpoint(tmp_path / "net.pt")), "--openings", str(_openings(tmp_path)),
            "--settings-json", str(path), "--device", "cpu"]


def test_drift_searches_the_references_positions_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On the CPU a row's output does not depend on its batch: every replay but the control equals the reference.
    (Half the boards per process does not, at this target batch: another board count is another search.)"""
    out = tmp_path / "drift"
    assert bench.main(["drift", *_small_run(tmp_path, monkeypatch), "--out", str(out)]) == 0
    result = json.loads((out / "drift.json").read_text())
    assert [(c["cell"], c["games"]) for c in result["cells"]] == [
        ("r0", 8), ("x-same", 8), ("x-chunks", 8), ("x-coalesced", 8), ("x-control", 8)]
    assert result["cells"][3]["owner"]["coalesce_rows"] > 0
    for name, drift in result["drift"].items():
        assert (drift["only_ref"], drift["only_got"], drift["other_moves"]) == (0, 0, 0), name
        assert drift["compared"] > 20
        if name != "x-control":
            assert (drift["tv_mean"], drift["disagree"], drift["exact_rows"]) == (0.0, 0.0, drift["compared"])
    assert result["control_target_batch"] == 1
    assert result["drift"]["x-control"]["tv_mean"] > 0  # another search at the same positions
    assert result["limits"] == {"tv_mean": bench.RULE["tv_abs"], "disagree": bench.RULE["disagree_abs"]}


@pytest.mark.parametrize(("name", "drift", "cell", "why", "cells"), [
    ("x-same", {"only_ref": 3}, {}, "does not hold exactly the reference's positions (3 missing, 0 extra", 2),
    ("x-same", {"other_moves": 2}, {}, "2 games with other moves", 2),
    ("x-chunks", {}, {"cuda_graph_stats": {"forward_chunks": 10}}, "its forwards were not split (10 chunks, 10", 3),
    ("x-coalesced", {}, {"transport": "host"}, "transport was host, not direct", 4),
    ("x-coalesced", {"tv_mean": 0.02}, {}, "above the tolerance", 5),
    ("x-coalesced", {"disagree": 0.02}, {}, "above the tolerance", 5),
])
def test_the_drift_probe_exits_non_zero_when_it_cannot_be_read_or_is_too_large(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, drift: dict[str, Any], cell: dict[str, Any], why: str,
    cells: int,
) -> None:
    """The noise replay's drift is 0.01 / 0.01 here, so the limits are 0.0135 / 0.0175."""
    chunk_rows = {}

    def run_cell(cell_dir: Path, settings: Any, _args: Any, **_kw: Any) -> dict[str, Any]:
        chunk_rows[cell_dir.name] = settings.eval_chunk_rows
        out = _cell(0, "per-process" if settings.collect_evaluator == "per-process" else "coalesced")
        out |= {"cell": cell_dir.name, "cuda_graph_stats": {"forward_chunks": 40 if cell_dir.name == "x-chunks" else 10}}
        return out | (cell if cell_dir.name == name else {})

    def policy_drift(_ref: Any, got: str) -> dict[str, Any]:
        noise = {"compared": 9, "only_ref": 0, "only_got": 0, "tv_mean": 0.01, "disagree": 0.01}
        return noise | ({k: v for k, v in drift.items() if k != "other_moves"} if got == name else {})

    monkeypatch.setattr(bench, "_run_cell", run_cell)
    monkeypatch.setattr(bench, "load_positions", lambda d: {"ply": [0] * 9} if d.name == "r0" else d.name)
    monkeypatch.setattr(bench, "policy_drift", policy_drift)
    monkeypatch.setattr(bench, "games_with_other_moves",
                        lambda _ref, got: drift.get("other_moves", 0) if got.name == name else 0)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"concurrency": 2, "book_mix": [1.0], "collect_procs": 2}))
    out = tmp_path / "out"
    assert bench.main(["drift", "--checkpoint", "net.pt", "--openings", "book", "--settings-json", str(settings),
                       "--device", "cpu", "--out", str(out)]) == 1
    result = json.loads((out / "drift.json").read_text())
    failure, = result["failures"]
    assert why in failure["why"]
    assert (failure["cell"], len(result["cells"])) == (name, cells)
    if cells > 2:
        assert chunk_rows["x-chunks"] == bench.NOISE_CHUNK_ROWS < (chunk_rows["r0"] or 512)


def test_a_replaying_process_is_handed_its_own_journaled_games(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tiny net replays the same games from the seed alone, so the end-to-end test cannot see a missing force."""
    from chess_anti_engine import selfplay

    entries = [{"i": 4, "p": 0}, {"i": 5, "p": 0}, {"i": 4, "p": 1}]
    (tmp_path / "journal_1.jsonl").write_text(json.dumps(entries[:2]) + "\n" + json.dumps(entries[2:]) + "\n")
    (tmp_path / "journal_0.jsonl").write_text(json.dumps([{"i": 9, "p": 0}]) + "\n")
    monkeypatch.setattr(selfplay, "play_batch", lambda *_a, **kwargs: kwargs)
    monkeypatch.setenv(bench.REPLAY_ENV, str(tmp_path))
    bench._install_probe(1)
    replayed: Any = selfplay.play_batch
    assert replayed(None, games=2) == {
        "games": 2, "forced_prefixes": {4: [entries[0], entries[2]], 5: [entries[1]]}}
    with pytest.raises(RuntimeError, match="a resumed collect process cannot be probed"):
        replayed(None, forced_prefixes={4: entries})


def test_games_with_other_moves(tmp_path: Path) -> None:
    for cell, games in (("a", {1: ["e2e4"], 2: ["d2d4"], 3: ["c2c4"]}), ("b", {1: ["e2e4"], 2: ["d2d3"], 4: []})):
        (path := tmp_path / cell / "run/gen_0001/collect").mkdir(parents=True)
        (path / "games.jsonl").write_text("".join(json.dumps({"game_id": g, "uci": u}) + "\n" for g, u in games.items()))
    assert bench.games_with_other_moves(tmp_path / "a", tmp_path / "a") == 0
    assert bench.games_with_other_moves(tmp_path / "a", tmp_path / "b") == 3


def test_policy_drift_and_its_limits() -> None:
    def rows(moves: list[int], *policy: list[float], ply: tuple[int, ...] = (1, 2)) -> dict[str, np.ndarray]:
        return {"game": np.asarray([7] * len(ply)), "ply": np.asarray(ply), "move": np.asarray(moves),
                "policy": np.asarray(policy, dtype=np.float32), "q": np.zeros(len(ply))}

    ref = rows([0, 1], [1.0, 0.0], [0.25, 0.75])
    got = bench.policy_drift(ref, rows([0, 0], [2.0, 0.0], [0.75, 0.25]))  # normalised first
    assert got == {"compared": 2, "only_ref": 0, "only_got": 0, "tv_mean": 0.25, "disagree": 0.5, "exact_rows": 1,
                   "root_q_abs_mean": 0.0}
    moved = bench.policy_drift(ref, rows([0, 1], [1.0, 0.0], [0.25, 0.75], ply=(1, 3)))
    assert (moved["compared"], moved["only_ref"], moved["only_got"]) == (1, 1, 1)
    limits = bench.drift_limits({"tv_mean": 0.01, "disagree": 0.04})
    assert limits == {"tv_mean": pytest.approx(0.0135), "disagree": pytest.approx(0.055)}
    assert bench._within({"tv_mean": 0.0135, "disagree": 0.055}, limits)
    assert not bench._within({"tv_mean": 0.0136, "disagree": 0.0}, limits)
    assert not bench._within({"tv_mean": 0.0, "disagree": 0.056}, limits)


def test_kill_resume_kills_the_owner_and_seals_on_the_second_try(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "kill"
    assert bench.main(["kill-resume", *_small_run(tmp_path, monkeypatch, sims=16, max_plies=40), "--games", "24",
                       "--rows-per-shard", "2", "--out", str(out)]) == 0
    result = json.loads((out / "kill_resume.json").read_text())
    kill = result["kill"]
    assert kill["collect_exit_code"] == 1  # SharedEvaluatorOwnerDied, not a signal to the collect itself
    assert kill["games_committed_before"] > 0
    assert (kill["segments"], kill["segments_left"], kill["processes_left"]) == (2, [], [])
    assert kill["processes"] >= 3
    assert result["resumed"]["games"] == 24
    assert result["resumed"]["games_kept_from_the_killed_attempt"] > 0


def _bench_result(shared: float = 0.9, coalesced: float = 0.8, spread: float = 0.01, **kw: Any) -> dict[str, Any]:
    """A clean two-repeat bench.json with these wall ratios against per-process."""
    def cut(ratio: float) -> dict[str, Any]:
        return {"ratio_per_rep": {"0": ratio, "1": ratio}, "cut": 1 - ratio}

    return {"modes": list(bench.MODES), "complete": True, "failures": [],
            "null_control": {"same_content": True, "wall_spread": spread},
            "speed": {"shared": cut(shared), "coalesced": cut(coalesced), "coalesced_vs_shared": cut(coalesced / shared)},
            **kw}


def _fail(mode: str, kind: str) -> dict[str, Any]:
    return {"failures": [{"cell": "c", "mode": mode, "kind": kind, "why": f"{mode} {kind}", "stop": False}]}


DRIFT_OK = {"complete": True, "limits": {"tv_mean": 1.0}, "failures": [], "gate_sees_the_control": True}
KILL_OK: dict[str, Any] = {"failures": []}


@pytest.mark.parametrize(("collected", "drift", "kill", "shared", "coalesced"), [
    # The two steps of the rule.
    (_bench_result(), DRIFT_OK, KILL_OK, "ADOPT", "ADOPT"),
    (_bench_result(0.94, 0.91), DRIFT_OK, KILL_OK, "ADOPT", "NOT ADOPTED"),
    (_bench_result(0.96, 0.95), DRIFT_OK, KILL_OK, "NOT ADOPTED", "NOT ADOPTED"),
    # shared alone too little: together they must clear both steps' bars (1 - 0.95^2 = 9.75 %).
    (_bench_result(0.99, 0.80), DRIFT_OK, KILL_OK, "NOT ADOPTED", "ADOPT"),
    (_bench_result(1.02, 0.92), DRIFT_OK, KILL_OK, "NOT ADOPTED", "NOT ADOPTED"),
    # Against the null control's spread.
    (_bench_result(0.94, 0.80, spread=0.07), DRIFT_OK, KILL_OK, "UNREAD", "ADOPT"),
    (_bench_result(0.97, 0.96, spread=0.06), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    # Correctness first.
    (_bench_result(**_fail("shared", "identity")), DRIFT_OK, KILL_OK, "REJECT", "UNREAD"),
    (_bench_result(null_control={"same_content": False, "wall_spread": 0.0}, **_fail("shared", "identity")), DRIFT_OK,
     KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(**_fail("shared", "transport")), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(**_fail("shared", "graphs")), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(**_fail("per-process", "graphs")), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(**_fail("coalesced", "baseline")), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(**_fail("shared", "vram")), DRIFT_OK, KILL_OK, "REJECT", "UNREAD"),
    (_bench_result(**_fail("coalesced", "vram")), DRIFT_OK, KILL_OK, "ADOPT", "REJECT"),
    (_bench_result(**_fail("coalesced", "graphs")), DRIFT_OK, KILL_OK, "ADOPT", "UNREAD"),
    (_bench_result(**_fail("shared", "vram-unread")), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(complete=False), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(null_control=None), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(), DRIFT_OK, None, "UNREAD", "UNREAD"),
    (_bench_result(), DRIFT_OK, _fail("shared", "kill-resume"), "REJECT", "UNREAD"),
    # The drift probe decides coalescing only.
    (_bench_result(), None, KILL_OK, "ADOPT", "UNREAD"),
    (_bench_result(), {**DRIFT_OK, **_fail("x-chunks", "replay")}, KILL_OK, "ADOPT", "UNREAD"),
    (_bench_result(), {**DRIFT_OK, **_fail("coalesced", "drift")}, KILL_OK, "ADOPT", "REJECT"),
    (_bench_result(), {**DRIFT_OK, "complete": False, **_fail("x-coalesced", "vram")}, KILL_OK, "ADOPT", "REJECT"),
])
def test_the_verdict_is_the_registered_rule(collected: dict[str, Any], drift: dict[str, Any] | None,
                                            kill: dict[str, Any] | None, shared: str, coalesced: str) -> None:
    got = bench.verdicts(collected, drift, kill)
    assert {k: v.split(":")[0].split(" [")[0] for k, v in got.items()} == {"shared": shared, "coalesced": coalesced}, got


def test_a_verdict_names_repeats_that_disagree_and_a_gate_that_saw_nothing(tmp_path: Path,
                                                                           capsys: pytest.CaptureFixture[str]) -> None:
    result = _bench_result()
    result["speed"]["shared"] = {"ratio_per_rep": {"0": 0.8, "1": 1.01}, "cut": 0.1}
    assert bench.verdicts(result, DRIFT_OK, KILL_OK)["shared"].startswith("UNREAD")
    for name, value in (("bench.json", _bench_result()), ("drift.json", {**DRIFT_OK, "gate_sees_the_control": False}),
                        ("kill_resume.json", KILL_OK)):
        (tmp_path / name).write_text(json.dumps(value))
    assert bench.main(["verdict", "--collect", str(tmp_path), "--drift", str(tmp_path), "--kill", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert "VERDICT shared: ADOPT: cut 10.0%" in printed
    assert "VERDICT coalesced: ADOPT" in printed
    assert "its sensitivity is not shown" in printed


if __name__ == "__main__":  # the benchmark test_killing_the_benchmark... kills
    root = Path(sys.argv[1])
    bench._collect_cell = quiet_cell
    raise SystemExit(bench.main(["collect", "--checkpoint", str(root / "net.pt"), "--openings", str(root / "train.jsonl"),
                                 "--settings-json", str(root / "settings.json"), "--device", "cpu", "--modes", "shared",
                                 "--out", str(root / "out")]))
