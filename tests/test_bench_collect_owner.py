"""``scripts/bench_collect_owner.py`` on the CPU: the transport harness and the collect qualification run."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.simple_rl import collect
from scripts import bench_collect_owner as bench
from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint
from tests.test_simple_rl_collect_procs import _openings


def test_transport_counts_forwards_and_every_worker_checks_its_rows(tmp_path: Path) -> None:
    assert bench.main(["transport", "--workers", "3", "--rows", "8", "--channels", "4", "--requests", "40",
                       "--forward-ms", "0.5", "--row-us", "0", "--coalesce", "off,auto",
                       "--coalesce-wait-ms", "5", "--out", str(tmp_path)]) == 0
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
                    "--forward-ms", "0.5", "--row-us", "0", "--coalesce", "auto", "--coalesce-wait-ms", "5",
                    "--out", str(tmp_path)])


def quiet_cell(*args: Any) -> None:
    """The bench's collect cell (in its own spawned process) with the tests' silent engine."""
    collect._open_stockfish = quiet_stockfish
    bench._collect_cell(*args)


def test_collect_runs_every_mode_counterbalanced_and_rows_agree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    import subprocess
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
