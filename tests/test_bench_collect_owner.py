"""``scripts/bench_collect_owner.py`` on the CPU: the transport harness and the five qualification commands."""
from __future__ import annotations

import argparse
import json
import math
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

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
    # With what the qualification's collect sets apart from the defaults (its record's table).
    settings.write_text(json.dumps({"games": 4, "concurrency": 2, "sims": 8, "max_plies": 14, "rows_per_shard": 25,
                                    "book_mix": [1.0], "collect_procs": 2, "seed": 77, "q_spread_floor": 2.0,
                                    "gumbel_target_batch": 64, "sf_labels": False, "sf_nodes": 1, "resign_threshold": -0.93}))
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
    assert result["complete"] == dict.fromkeys(bench.MODES, True)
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
           "collect_active_seconds": 280.0, "rows": 1000, "load1_before": 0.5, "eager_over_max_graphs": 0,
           "vram_baseline_mib": 1000, "vram_peak_above_baseline_mib": 3000, "vram_cards": ["0"]}
    if mode != "per-process":
        out |= {"owner": {}, "transport": "direct", "transport_reason": None}
    return out | kw


def _run_collect_cells(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changes: dict[str, dict[str, Any]],
                       *flags: str) -> tuple[int, dict[str, Any]]:
    """``bench collect`` with its cells' summaries given instead of played. ``after``: what the card reads after one."""
    played: list[str] = []

    def run_cell(cell_dir: Path, settings: Any, _args: Any, **_kw: Any) -> dict[str, Any]:
        played.append(cell_dir.name)
        if cell_dir.name == "warmup":
            return {"vram_cards": ["0"], **changes.get("warmup", {})}
        rep, mode = cell_dir.name[1:].split("-", 1)
        assert (settings.collect_evaluator == "per-process") == (mode == "per-process")
        return _cell(int(rep), mode, **changes.get(cell_dir.name, {}))

    monkeypatch.setattr(bench, "_run_cell", run_cell)
    monkeypatch.setattr(bench, "CARD_SETTLE_S", 0.0)
    monkeypatch.setattr(bench.time, "sleep", lambda _s: None)
    monkeypatch.setattr(bench._VramSampler, "read", lambda _self: changes.get(played[-1], {}).get("after", 1000))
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
    assert (code, result["failures"], result["complete"]) == (0, [], dict.fromkeys(bench.MODES, True))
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
    ({"r1-shared": {"eager_over_max_graphs": 7}}, [], "7 forwards ran without a graph", False),
    ({"r0-per-process": {"eager_over_max_graphs": 1}}, [], "1 forwards ran without a graph", False),
    ({"r0-shared": {"eager_over_max_graphs": None}}, [], "no CUDA graph counters", False),
    ({"r0-shared": {"vram_peak_above_baseline_mib": 5000}}, ["--vram-ceiling-mib", "4000"], "over the 4000 MiB ceiling",
     True),
    ({"r0-shared": {"vram_peak_above_baseline_mib": None}}, ["--vram-ceiling-mib", "4000"], "no VRAM reading", True),
    ({"r0-coalesced": {"vram_baseline_mib": 1600}}, [], "started with 1600 MiB of VRAM in use", True),
    # The check holds in a cell that also has a fault of coalescing's own.
    ({"r0-coalesced": {"vram_baseline_mib": 1600, "transport": "host"}}, [], "started with 1600 MiB of VRAM in use", True),
    # A first reading that failed: the cells after it could be held against nothing.
    ({"r0-per-process": {"vram_baseline_mib": None}, "r0-coalesced": {"vram_baseline_mib": 9000}}, [],
     "no VRAM reading before it began", True),
    ({"r1-shared": {"vram_baseline_mib": None}}, [], "no VRAM reading before it began", True),
    # The first cell with a reading is the one to compare with, whichever it is.
    ({"r0-coalesced": {"vram_baseline_mib": None}, "r1-shared": {"vram_baseline_mib": 9000}}, ["--modes", "coalesced,shared"],
     "started with 9000 MiB of VRAM in use, the first cell with 1000", True),
    ({"r0-per-process": {"after": 1600}}, [], "1600 MiB of VRAM were still in use", True),
    # Held against the first cell, not against its own start: two small steps are one large one.
    ({"r1-shared": {"vram_baseline_mib": 1400, "after": 1700}}, [], "1700 MiB of VRAM were still in use", True),
    ({"warmup": {"vram_baseline_mib": 1000}, "r0-per-process": {"vram_baseline_mib": 1400}, "r0-shared": {"after": 1700}},
     ["--warmup-games", "2"], "1700 MiB of VRAM were still in use", True),
    ({"r0-shared": {"after": None}}, [], "the card could not be read after it (nvidia-smi failed)", True),
])
def test_the_collect_benchmark_exits_non_zero_when_it_measured_something_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    changes: dict[str, dict[str, Any]], flags: list[str], why: str, stops: bool,
) -> None:
    code, result = _run_collect_cells(tmp_path, monkeypatch, changes, *flags)
    assert code == 1
    assert any(why in f["why"] for f in result["failures"]), result["failures"]
    assert why in capsys.readouterr().out
    assert all(result["complete"].values()) is not stops
    assert (len(result["played"]) < 6) is stops  # no GPU time for cells that would share the fault


def test_on_the_cpu_the_host_transport_and_no_graphs_are_no_failure() -> None:
    cell = _cell(0, "shared", cuda=False, transport="host", eager_over_max_graphs=None)
    assert bench.owner_failures(cell, None) == []


SHARED_WINS = {f"r{rep}-{mode}": {"wall_seconds": wall} for rep in range(2)
               for mode, wall in (("shared", 90.0), ("coalesced", 80.0))}


def _control_flags(tmp_path: Path, *seconds: float, device: str = "cpu", **changed: Any) -> list[str]:
    """Sealed collects that played 1,000 rows in ``seconds``, as the control's reference and (the first) as the settings
    under test, with a memory ceiling. ``changed``: settings of the last one."""
    paths = []
    for i, s in enumerate(seconds):
        settings = {"games": 4, "concurrency": 2, "book_mix": [1.0], "collect_procs": 2, "device": device}
        if i == len(seconds) - 1:
            settings |= changed
        paths.append(tmp_path / f"manifest_{i}.json")
        paths[-1].write_text(json.dumps({"generation": i, "config": {"settings": settings},
                                         "stats": {"active_seconds": s, "rows": 1000, "timing_independent": True}}))
    return ["--settings-json", str(paths[0]), "--vram-ceiling-mib", "6144", "--control-manifests", *map(str, paths)]


@pytest.mark.parametrize(("cell", "fault", "played", "verdict"), [
    ("r0-coalesced", {"vram_peak_above_baseline_mib": 9000}, 5, "REJECT: peak VRAM 9000 MiB"),
    ("r1-coalesced", {"vram_peak_above_baseline_mib": 9000}, 6, "REJECT: peak VRAM 9000 MiB"),
    ("r0-coalesced", {"transport": "host"}, 5, "UNREAD: not shown to be the configuration under test: the owner's transport"),
    ("r0-coalesced", {"eager_over_max_graphs": 3}, 6, "UNREAD: not shown to be the configuration under test: 3 forwards"),
    ("r0-coalesced", {"vram_baseline_mib": None}, 5, "UNREAD: not shown to be the configuration under test: no VRAM reading"),
])
def test_a_fault_of_coalescing_leaves_shared_its_own_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cell: str, fault: dict[str, Any], played: int, verdict: str,
) -> None:
    """What ``collect`` writes, read by ``verdicts``: only the coalesced cells after a fault that they would share are
    left out, the exit code says that the steps that read shared can go on, and coalescing answers for itself."""
    changes = {**SHARED_WINS, cell: {**SHARED_WINS[cell], **fault}}
    code, result = _run_collect_cells(tmp_path, monkeypatch, changes, *_control_flags(tmp_path, *[280.0] * 8))
    assert code == bench.ONLY_COALESCING_FAILED
    assert len(result["played"]) == played
    assert result["complete"] == {"per-process": True, "shared": True, "coalesced": played == 6}
    got = bench.verdicts(result, None, KILL_OK)
    assert got["shared"].startswith("ADOPT"), got
    assert got["coalesced"].startswith(verdict), got


def test_coalescing_must_clear_the_spread_of_the_shared_cells_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Controls 1 % apart, but the shared cells, coalescing's base, 11 %: a cut of 7 % between those is no reading."""
    walls = {"r0-per-process": 110.0, "r1-per-process": 111.0, "r0-shared": 100.0, "r1-shared": 90.0, "r0-coalesced": 88.0,
             "r1-coalesced": 88.0}
    code, result = _run_collect_cells(tmp_path, monkeypatch, {cell: {"wall_seconds": wall} for cell, wall in walls.items()},
                                      *_control_flags(tmp_path, *QUIET))
    assert code == 0
    got = bench.verdicts(result, DRIFT_OK, KILL_OK)
    assert got["shared"].startswith("ADOPT"), got
    assert got["coalesced"].startswith("UNREAD: cut 5.2% of a generation, 7.2% of the collect"), got
    assert "spread of equal collects 11.1%" in got["coalesced"]


def test_a_fault_of_shared_beside_one_of_coalescing_is_no_go_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code, _ = _run_collect_cells(tmp_path, monkeypatch, {"r0-coalesced": {"transport": "host"},
                                                         "r1-shared": {"content_digest": "other"}})
    assert code == 1


QUIET = (276, 277, 278, 279, 281, 282, 283, 284)  # seconds for 1,000 rows: 280 in the median, 252 to 294 accepted


@pytest.mark.parametrize(("cell", "seconds", "played"), [
    ("r0-per-process", 295.0, 1), ("r1-per-process", 295.0, 6), ("r0-per-process", 251.0, 1)])
def test_a_control_without_a_quiet_machines_pace_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cell: str, seconds: float, played: int,
) -> None:
    changes = {**SHARED_WINS, cell: {"collect_active_seconds": seconds}}
    code, result = _run_collect_cells(tmp_path, monkeypatch, changes, *_control_flags(tmp_path, *QUIET))
    assert (code, len(result["played"])) == (1, played)
    got = bench.verdicts(result, DRIFT_OK, KILL_OK)
    assert got["shared"].startswith(f"UNREAD: the control took {seconds / 280:.3f} of a quiet machine's play time per row, "
                                    "outside 0.90 to 1.05"), got


def test_the_controls_pace_is_per_row_and_the_range_is_below_the_bar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """More rows may take more time. And two controls slowed to the top of the range do not bring a shared that changes
    nothing to its bar."""
    changes = {**SHARED_WINS, "r0-per-process": {"collect_active_seconds": 300.0, "rows": 1060},
               "r1-per-process": {"collect_active_seconds": 293.0}}
    code, result = _run_collect_cells(tmp_path, monkeypatch, changes, *_control_flags(tmp_path, *QUIET))
    assert (code, result["control_range"]["seconds_per_row"]) == (0, pytest.approx(0.28))
    assert bench.verdicts(result, DRIFT_OK, KILL_OK)["shared"].startswith("ADOPT")
    assert 1 - 1 / bench.RULE["control_high"] < bench.RULE["generation_cut_min"] / bench.RULE["collect_share"] - 0.015


@pytest.mark.parametrize(("without", "why"), [
    ("--control-manifests", "UNREAD: no reference was given for the control's pace"),
    ("--vram-ceiling-mib", "UNREAD: memory not judged (no --vram-ceiling-mib)"),
    (None, "ADOPT"),
])
def test_what_nobody_gave_a_bound_for_is_not_judged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, without: str | None,
                                                    why: str) -> None:
    flags = _control_flags(tmp_path, *QUIET)
    if without == "--control-manifests":
        flags = flags[:flags.index(without)]
    elif without:
        del flags[(at := flags.index(without)):at + 2]
    code, result = _run_collect_cells(tmp_path, monkeypatch, SHARED_WINS, *flags)
    assert code == 0  # nothing failed: it was not asked
    got = bench.verdicts(result, DRIFT_OK, KILL_OK)
    assert got["shared"].startswith(why), got
    assert got["coalesced"].startswith("ADOPT" if without is None else "UNREAD"), got


@pytest.mark.parametrize(("seconds", "changed", "flags", "why"), [
    ([280.0] * 7, {}, [], "7 collects, at least 8 are needed"),
    ([280.0] * 8, {"topk": 7}, [], "other settings: topk"),
    ([280.0] * 7 + [300.0], {}, [], "so not of a quiet machine"),
    # The command line changes the run, not what the reference was played with.
    ([280.0] * 8, {}, ["--sims", "7"], "other settings: sims"),
    ([280.0] * 8, {}, ["{}/./manifest_3.json"], "are the same collect"),
])
def test_the_controls_reference_must_be_a_quiet_machines_collects_of_these_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: list[float], changed: dict[str, Any], flags: list[str], why: str,
) -> None:
    given = [*_control_flags(tmp_path, *seconds, **changed), *(f.format(tmp_path) for f in flags)]
    with pytest.raises(SystemExit, match=why):
        _run_collect_cells(tmp_path, monkeypatch, {}, *given)


def test_the_reference_is_held_against_the_control_whatever_mode_the_settings_were_recorded_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The settings of a sealed coalesced collect: the control plays them per-process, as the reference did."""
    flags = _control_flags(tmp_path, *QUIET)
    manifest = json.loads((tmp_path / "manifest_0.json").read_text())
    manifest["config"]["settings"] |= {"collect_evaluator": "shared", "collect_coalesce_rows": -1}
    (tmp_path / "coalesced.json").write_text(json.dumps(manifest))
    code, result = _run_collect_cells(tmp_path, monkeypatch, SHARED_WINS, *flags, "--settings-json",
                                      str(tmp_path / "coalesced.json"))
    assert (code, result["control_range"]["settings_that_differ"]) == (0, {})


@pytest.mark.parametrize("stats", [{"timing_independent": False}, {"timing_independent": False, "active_seconds": None}, None])
def test_a_reference_collect_must_have_a_clock_of_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          stats: dict[str, Any] | None) -> None:
    """A resumed collect has the seconds of its last attempt and the rows of all, a merged one no seconds at all, and an
    old manifest does not say."""
    flags = _control_flags(tmp_path, *QUIET)
    manifest = json.loads((path := tmp_path / "manifest_3.json").read_text())
    if stats is None:
        del manifest["stats"]["timing_independent"]
    path.write_text(json.dumps(manifest | {"stats": manifest["stats"] | (stats or {})}))
    with pytest.raises(SystemExit, match="its clock is not that of its rows"):
        _run_collect_cells(tmp_path, monkeypatch, {}, *flags)


def test_the_reference_may_differ_in_resignation_and_labels_and_that_is_recorded(tmp_path: Path,
                                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    flags = _control_flags(tmp_path, *QUIET, resign_threshold=-0.9, sf_labels=False)
    code, result = _run_collect_cells(tmp_path, monkeypatch, SHARED_WINS, *flags)
    assert code == 0
    assert result["control_range"]["settings_that_differ"] == {
        "resign_threshold": [-0.9, collect.CollectSettings(games=4).resign_threshold], "sf_labels": [False, True]}
    assert bench.verdicts(result, DRIFT_OK, KILL_OK)["shared"].startswith("ADOPT")


# ---------------------------------------------------------------------------------------------------------------
# A memory reading that failed judges nothing
# ---------------------------------------------------------------------------------------------------------------


def _sampler(monkeypatch: pytest.MonkeyPatch, *readings: int | None, why: str | None = None) -> tuple[Any, list[int]]:
    """A sampler whose nvidia-smi calls answer ``readings``, the last one for good, and how often it was asked."""
    asked: list[int] = []
    sampler = bench._VramSampler(["0"], period=60.0)

    def read() -> int | None:
        asked.append(1)
        sampler.why = why
        return readings[min(len(asked), len(readings)) - 1]

    monkeypatch.setattr(sampler, "read", read)
    monkeypatch.setattr(bench.time, "sleep", lambda _s: None)
    return sampler, asked


def test_a_first_reading_that_failed_is_asked_for_again(monkeypatch: pytest.MonkeyPatch) -> None:
    sampler, asked = _sampler(monkeypatch, None, None, 1000)
    with sampler:
        assert (sampler.baseline, len(asked)) == (1000, 3)
    sampler, asked = _sampler(monkeypatch, None)
    assert (sampler.first(), len(asked)) == (None, 5)
    sampler, asked = _sampler(monkeypatch, None, why="several cards")  # no failed call: it cannot be read at all
    assert (sampler.first(), len(asked)) == (None, 1)


@pytest.mark.parametrize(("beside", "mib", "want"), [
    (None, 0, ("ADOPT", "ADOPT")),
    # A job that comes while this cell plays and leaves ten minutes after it. Its time was the job's too, and where a
    # memory ceiling was passed, it was the job that passed it.
    ("r0-shared", 2048, ("UNREAD", "UNREAD")),
    ("r0-coalesced", 8192, ("UNREAD", "UNREAD")),
    ("r1-coalesced", 2048, ("UNREAD", "UNREAD")),
    ("r0-shared", 8192, ("UNREAD", "UNREAD")),
    ("r1-per-process", 2048, ("UNREAD", "UNREAD")),  # the last cell: no other one follows that could see it
    ("warmup", 2048, ("UNREAD", "UNREAD")),
])
def test_a_job_beside_a_cell_ends_the_run_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, beside: str | None, mib: int, want: tuple[str, str],
) -> None:
    """``collect`` with its real cells and sampler; the processes, the card and the clock are scripted. ``shared`` cuts
    15 %, coalescing another 13 %, and a job makes its cell 25 % slower. The warm-up's memory, like every cell's, is still
    in use when the next one begins: what is held against it is the card as it was before the warm-up."""
    walls = {"warmup": 20.0, "per-process": 100.0, "shared": 85.0, "coalesced": 74.0}
    now, busy, job = [0.0], [(0.0, 0.0)], [(math.inf, math.inf)]
    reads = threading.Semaphore(0)

    def read(_self: Any) -> int:
        reads.release()
        (start, end), (came, left) = busy[0], job[0]
        return 1000 + (3000 if start <= now[0] < end else 0) + (mib if came <= now[0] < left else 0)

    class Proc:
        exitcode, pid = 0, None

        def __init__(self, *, args: tuple[Any, ...], **_kw: Any) -> None:
            self.cell_dir = Path(args[3])
            self.mode = self.cell_dir.name.split("-", 1)[-1]
            self.wall = walls[self.mode] * (1.25 if self.cell_dir.name == beside else 1.0)

        def start(self) -> None:
            busy[0] = (now[0], now[0] + self.wall + 5.0)  # the driver takes its time to give the memory back
            if self.cell_dir.name == beside:
                job[0] = (now[0] + self.wall / 4, now[0] + self.wall + 600.0)
            owner = {"transport": "direct", "span_seconds": {}, "rows": 1000}
            stats = {"active_seconds": 2.8 * self.wall, "rows": 1000, "games": 4,
                     "cuda_graph_stats": {"eager_over_max_graphs": 0},
                     "shared_owner": owner if self.mode in ("shared", "coalesced") else None}
            (self.cell_dir / "cell.json").write_text(json.dumps({"wall_seconds": self.wall, "content_digest": {}, "stats": stats}))

        def join(self) -> None:
            now[0] += self.wall / 2
            while reads.acquire(blocking=False):
                pass
            for _ in range(3):  # until the sampler has asked, and filed an answer, in the middle of the cell
                assert reads.acquire(timeout=60)
            now[0] += self.wall / 2

    def sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(bench, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    monkeypatch.setattr(bench, "vram_cards", lambda _s: (["0"], None))
    monkeypatch.setattr(bench._VramSampler, "read", read)
    monkeypatch.setattr(bench._VramSampler.__init__, "__defaults__", (0.001,))
    monkeypatch.setattr(bench.mp, "get_context", lambda *_a: SimpleNamespace(Process=Proc))
    monkeypatch.setattr(collect, "_stop_children", lambda _children: None)
    monkeypatch.setattr(collect, "validate_settings", lambda _s: None)  # it would look for the card
    monkeypatch.setattr(bench, "move_drift", lambda *_a: {})
    out = tmp_path / "out"
    flags = _control_flags(tmp_path, *QUIET, device="cuda:0")
    code = bench.main(["collect", "--checkpoint", "net.pt", "--openings", "book", "--repeats", "2", "--warmup-games",
                       "2", "--out", str(out), *flags])
    result = json.loads((out / "bench.json").read_text())
    got = bench.verdicts(result, DRIFT_OK, KILL_OK)
    assert (got["shared"].split(":")[0], got["coalesced"].split(":")[0]) == want, got
    if beside is None:
        assert (code, result["failures"], len(result["cells"])) == (0, [], 6)
        assert {c["vram_after_mib"] for c in result["cells"]} == {1000}
        return
    assert (code, [c["cell"] for c in result["cells"]][-1:]) == (1, [] if beside == "warmup" else [beside])  # it ended there
    assert {f["cell"] for f in result["failures"]} == {beside}
    assert "vram" not in {f["kind"] for f in result["failures"]}  # no ceiling is judged with a job on the card
    assert f"{1000 + mib} MiB of VRAM were still in use 60 s after it, 1000 before the first cell" in got["shared"]


@pytest.mark.parametrize(("readings", "want"), [
    ((9000, None, 1500), (True, 1500)),
    ((9000,), (False, 9000)),
    ((None,), (None, None)),
    ((9000, None), (None, None)),  # still in use at first, and then unknown
])
def test_the_killed_owners_memory_came_back_or_did_not_or_nobody_knows(
    monkeypatch: pytest.MonkeyPatch, readings: tuple[int | None, ...], want: tuple[bool | None, int | None],
) -> None:
    sampler, _ = _sampler(monkeypatch, *readings)
    assert bench.vram_back(sampler, 1000, seconds=0.05, period=0.0) == want


@pytest.mark.parametrize("cards", [(["0"], None), ([], "cuda:0 cannot be named for nvidia-smi")])
def test_no_owner_is_killed_without_a_reading_to_hold_the_memory_against(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cards: tuple[list[str], str | None],
) -> None:
    monkeypatch.setattr(bench, "vram_cards", lambda _s: cards)
    monkeypatch.setattr(bench._VramSampler, "read", lambda _self: None)
    monkeypatch.setattr(bench.time, "sleep", lambda _s: None)
    monkeypatch.setattr(bench.mp, "get_context", lambda *_a: pytest.fail("a collect was started"))
    with pytest.raises(SystemExit, match=rf"no VRAM reading before the start.*\({cards[1] or 'nvidia-smi failed'}\)"):
        bench.kill_owner_during_a_collect(tmp_path / "cell", SimpleNamespace(device="cuda:0", collect_procs=2),
                                          argparse.Namespace())


@pytest.mark.parametrize(("returned", "verdict"), [(False, "REJECT: owner kill"), (None, "UNREAD: kill-resume: no VRAM reading")])
def test_memory_that_was_not_read_after_the_kill_is_no_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returned: bool | None, verdict: str,
) -> None:
    kill = {"collect_exit_code": 1, "sealed_by_the_killed_attempt": False, "processes_left": [], "segments_left": [],
            "vram_before_mib": 1000, "vram_after_mib": None if returned is None else 9000, "vram_returned": returned}
    monkeypatch.setattr(bench, "kill_owner_during_a_collect", lambda *_a: kill)
    out = tmp_path / "kill"
    assert bench.main(["kill-resume", *_small_run(tmp_path, monkeypatch), "--games", "4", "--out", str(out)]) == 1
    got = bench.verdicts(_bench_result(), DRIFT_OK, json.loads((out / "kill_resume.json").read_text()))
    assert got["shared"].startswith(verdict), got


def test_a_cells_wall_time_is_the_whole_collect_call_and_the_probe_reaches_both_kinds_of_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The time that decides is ``collect_generation``'s, start and seal included, not the play time it reports. In the
    drift probe, a per-process and a shared collect's processes both get the probe before they play."""
    from chess_anti_engine.stockfish import uci
    from scripts import simple_rl_collect_gates as gates

    calls: list[tuple[str, int]] = []

    def collect_generation(**_kw: Any) -> dict[str, Any]:
        # As the driver would hand them to its processes.
        entries: tuple[Any, Any] = collect._proc_main, collect._shared_search_main
        collect._proc_main = lambda spec: calls.append(("per-process", spec.proc))
        collect._shared_search_main = lambda spec, *_a: calls.append(("shared", spec.proc))
        entries[0](SimpleNamespace(proc=0))
        entries[1](SimpleNamespace(proc=1), "layout")
        time.sleep(0.3)
        return {"active_seconds": 0.01, "wall_seconds": 0.01}

    monkeypatch.setattr(uci, "_child_reap_guard", lambda _pid: None)  # not on the test's own process
    monkeypatch.setattr(collect, "_proc_main", collect._proc_main)  # put back after the cell replaced them
    monkeypatch.setattr(collect, "_shared_search_main", collect._shared_search_main)
    monkeypatch.setattr(collect, "collect_generation", collect_generation)
    monkeypatch.setattr(gates, "content_digest", lambda _d: {"content_sha256": "x"})
    monkeypatch.setattr(bench, "_install_probe", lambda proc: calls.append(("probe", proc)))
    monkeypatch.setenv(bench.REPLAY_ENV, "")  # the cell sets it: put back after the test
    bench._collect_cell(SimpleNamespace(collect_evaluator="shared"), "net.pt", "book", str(tmp_path), False, 1,
                        {bench.REPLAY_ENV: str(tmp_path)})
    assert calls == [("probe", 0), ("per-process", 0), ("probe", 1), ("shared", 1)]
    assert json.loads((tmp_path / "cell.json").read_text())["wall_seconds"] >= 0.3


# ---------------------------------------------------------------------------------------------------------------
# The GPU tests' own command
# ---------------------------------------------------------------------------------------------------------------


def _gpu_tests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: Any = None) -> tuple[int, dict[str, Any]]:
    from chess_anti_engine.utils import gpu_gate

    order: list[str] = []
    monkeypatch.setattr(gpu_gate, "require_gpu_idle", lambda *_a, **kw: order.append(kw["device"]))
    play = run or bench._run_gpu_tests

    def recorded(report: Path) -> int | None:
        order.append("pytest")
        return play(report)

    monkeypatch.setattr(bench, "_run_gpu_tests", recorded)
    code = bench.main(["gpu-tests", "--out", str(tmp_path / "out")])
    assert order == ["cuda", "pytest"]  # the gate first
    return code, json.loads((tmp_path / "out/gpu_tests.json").read_text())


@pytest.mark.parametrize(("change", "exit_code", "why"), [
    ("", 0, None),
    ("<skipped/>", 0, "skipped"),
    ("<failure/>", 1, "failure"),
    ("one file only", 0, "no test of it was reported"),
    ("no report", 3, "no test of it was reported"),
    ("", 2, "it exited with code 2"),
])
def test_every_gpu_test_must_have_passed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str, exit_code: int,
                                         why: str | None) -> None:
    def run(report: Path) -> int:
        cases = [f'<testcase classname="{path[:-3].replace("/", ".")}" name="test_cuda_{i}">'
                 f'{change if change.startswith("<") and i == 1 else ""}</testcase>'
                 for path in bench.GPU_TESTS[:1 if change == "one file only" else 2] for i in range(2)]
        if change != "no report":
            report.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>")
        return exit_code

    code, result = _gpu_tests(tmp_path, monkeypatch, run)
    assert code == (0 if why is None else 1)
    assert why is None or any(why in f["why"] for f in result["failures"]), result["failures"]


def test_the_gpu_command_selects_exactly_the_tests_that_need_a_device() -> None:
    from tests import test_forward_chunking, test_simple_rl_shared_owner_device

    for module, path in ((test_simple_rl_shared_owner_device, bench.GPU_TESTS[0]), (test_forward_chunking, bench.GPU_TESTS[1])):
        assert path == module.__name__.replace(".", "/") + ".py"
        need = {name for name, f in vars(module).items() if name.startswith("test_")
                and test_forward_chunking.needs_cuda.mark in getattr(f, "pytestmark", [])}
        assert need == {name for name in vars(module) if name.startswith(bench.GPU_TEST_PREFIX)} != set()


@pytest.mark.skipif(torch.version.cuda is not None, reason="with a CUDA build this would run the GPU tests")
def test_without_a_device_the_gpu_command_fails_although_pytest_exits_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str],
) -> None:
    code, result = _gpu_tests(tmp_path, monkeypatch)
    assert "GPU: allowed (CAE_TEST_GPU=1" in capfd.readouterr().out  # its own session would have seen a card
    assert (code, result["pytest_exit_code"]) == (1, 0)
    assert len(result["tests"]) > 8
    assert set(result["tests"].values()) == {"skipped"}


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
    ("x-coalesced", {}, {"vram_peak_above_baseline_mib": 7000}, "over the 6144 MiB ceiling", 4),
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
                       "--device", "cpu", "--vram-ceiling-mib", "6144", "--out", str(out)]) == 1
    result = json.loads((out / "drift.json").read_text())
    assert result["vram_ceiling_mib"] == 6144  # the verdict asks whether memory was judged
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

    return {"modes": list(bench.MODES), "complete": dict.fromkeys(bench.MODES, True), "failures": [],
            "control_range": {"seconds_per_row": 0.28, "settings_that_differ": {"sf_labels": [True, False]}, "collects": {"a": {}}},
            "vram_ceiling_mib": 6144.0, "cells": [_cell(0, "per-process", 301.0, load1_before=1.5)],
            "null_control": {"same_content": True, "wall_spread": spread}, "by_mode": {"shared": {"wall_seconds": [90.0, 90.0]}},
            "speed": {"shared": cut(shared), "coalesced": cut(coalesced), "coalesced_vs_shared": cut(coalesced / shared)},
            **kw}


def _fail(mode: str, kind: str) -> dict[str, Any]:
    return {"failures": [{"cell": "c", "mode": mode, "kind": kind, "why": f"{mode} {kind}", "stop": False}]}


DRIFT_OK = {"complete": True, "vram_ceiling_mib": 6144.0, "limits": {"tv_mean": 1.0, "disagree": 0.5}, "failures": [], "gate_sees_the_control": True,
            "drift": {"x-chunks": {"tv_mean": 0.0123, "disagree": 0.045}, "x-coalesced": {"compared": 0}}}
KILL_OK: dict[str, Any] = {"failures": []}


@pytest.mark.parametrize(("collected", "drift", "kill", "shared", "coalesced"), [
    # The two steps of the rule: 5 % of a generation, 74.2 % of which is the collect.
    (_bench_result(), DRIFT_OK, KILL_OK, "ADOPT", "ADOPT"),
    (_bench_result(0.93, 0.87), DRIFT_OK, KILL_OK, "ADOPT", "NOT ADOPTED"),  # 6.5 % of the collect on top
    (_bench_result(0.94, 0.93), DRIFT_OK, KILL_OK, "NOT ADOPTED", "NOT ADOPTED"),  # 6 % of the collect: 4.5 %
    # Coalescing is held against the generation that shared has already shortened: 7 % of that collect is 4.9 % of it.
    (_bench_result(0.80, 0.744), DRIFT_OK, KILL_OK, "ADOPT", "NOT ADOPTED"),
    # shared alone too little: together they must clear both steps' bars (1 - 0.95^2 = 9.75 % of a generation).
    (_bench_result(0.99, 0.80), DRIFT_OK, KILL_OK, "NOT ADOPTED", "ADOPT"),
    (_bench_result(0.99, 0.88), DRIFT_OK, KILL_OK, "NOT ADOPTED", "NOT ADOPTED"),  # 12 % of the collect: 8.9 %
    (_bench_result(1.02, 0.92), DRIFT_OK, KILL_OK, "NOT ADOPTED", "NOT ADOPTED"),
    # Against the null control's spread.
    (_bench_result(0.93, 0.80, spread=0.08), DRIFT_OK, KILL_OK, "UNREAD", "ADOPT"),
    # ... and coalescing against the shared pair's too: 21.6 % on top of shared is clear of 21 %, 20 % in all is not.
    (_bench_result(1.02, 0.80, by_mode={"shared": {"wall_seconds": [100.0, 121.0]}}), DRIFT_OK, KILL_OK, "NOT ADOPTED", "UNREAD"),
    (_bench_result(0.97, 0.96, spread=0.07), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(0.97, 0.96, spread=0.06), DRIFT_OK, KILL_OK, "NOT ADOPTED", "NOT ADOPTED"),
    # Correctness first.
    (_bench_result(**_fail("shared", "identity")), DRIFT_OK, KILL_OK, "REJECT", "UNREAD"),
    (_bench_result(null_control={"same_content": False, "wall_spread": 0.0}, **_fail("shared", "identity")), DRIFT_OK,
     KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(**_fail("shared", "transport")), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(**_fail("shared", "graphs")), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(**_fail("per-process", "graphs")), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    # A control that is not the configuration under test cannot refute shared's identity.
    (_bench_result(failures=[*_fail("per-process", "graphs")["failures"], *_fail("shared", "identity")["failures"]]), DRIFT_OK,
     KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(**_fail("coalesced", "baseline")), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(**_fail("shared", "vram")), DRIFT_OK, KILL_OK, "REJECT", "UNREAD"),
    (_bench_result(**_fail("coalesced", "vram")), DRIFT_OK, KILL_OK, "ADOPT", "REJECT"),
    (_bench_result(**_fail("coalesced", "graphs")), DRIFT_OK, KILL_OK, "ADOPT", "UNREAD"),
    # Coalescing over the ceiling is its own answer, also beside a shared that is wrong.
    (_bench_result(failures=[*_fail("shared", "identity")["failures"], *_fail("coalesced", "vram")["failures"]]), DRIFT_OK,
     KILL_OK, "REJECT", "REJECT"),
    (_bench_result(**_fail("shared", "vram-unread")), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(**_fail("coalesced", "vram-unread")), DRIFT_OK, KILL_OK, "ADOPT", "UNREAD"),
    (_bench_result(failures=[*_fail("per-process", "vram-unread")["failures"], *_fail("shared", "identity")["failures"]]),
     DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    # Memory that nobody gave a ceiling for.
    (_bench_result(vram_ceiling_mib=None), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(), {**DRIFT_OK, "vram_ceiling_mib": None}, KILL_OK, "ADOPT", "UNREAD"),
    (_bench_result(complete={"per-process": True, "shared": False, "coalesced": True}), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(complete={"per-process": True, "shared": True, "coalesced": False}), DRIFT_OK, KILL_OK, "ADOPT", "UNREAD"),
    # The control's time, after correctness: a slow machine cannot hide a wrong or an unrecoverable owner.
    (_bench_result(**_fail("per-process", "control")), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(control_range=None), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(**_fail("per-process", "control")), DRIFT_OK, _fail("shared", "kill-resume"), "REJECT", "UNREAD"),
    (_bench_result(null_control=None), DRIFT_OK, KILL_OK, "UNREAD", "UNREAD"),
    (_bench_result(), DRIFT_OK, None, "UNREAD", "UNREAD"),
    (_bench_result(), DRIFT_OK, _fail("shared", "kill-resume"), "REJECT", "UNREAD"),
    (_bench_result(), DRIFT_OK, _fail("shared", "vram-unread"), "UNREAD", "UNREAD"),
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
    assert "VERDICT shared: ADOPT: cut 7.4% of a generation, 10.0% of the collect" in printed
    assert ("REFERENCE 280.000 ms of play a row, median of 1 collects; a control is accepted at 0.90 to 1.05 of it; settings "
            "that differ [theirs, the run's]: {\"sf_labels\": [true, false]}") in printed
    assert ("CELL r0-per-process: 301.0 s, 280.0 of them play, 1.000 of the reference a row; load 1.5 and 1000 MiB of VRAM "
            "before it, peak 3000 MiB above") in printed
    assert "MEMORY ceiling: 6144 MiB" in printed
    assert "DRIFT x-chunks: policy target 0.01230, chosen move 4.50%" in printed
    assert "DRIFT x-coalesced: no common position" in printed
    assert "DRIFT tolerance: policy target 1.00000, chosen move 50.00%" in printed
    assert "VERDICT coalesced: ADOPT" in printed
    assert "its sensitivity is not shown" in printed


if __name__ == "__main__":  # the benchmark test_killing_the_benchmark... kills
    root = Path(sys.argv[1])
    bench._collect_cell = quiet_cell
    raise SystemExit(bench.main(["collect", "--checkpoint", str(root / "net.pt"), "--openings", str(root / "train.jsonl"),
                                 "--settings-json", str(root / "settings.json"), "--device", "cpu", "--modes", "shared",
                                 "--out", str(root / "out")]))
