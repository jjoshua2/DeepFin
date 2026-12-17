"""Read-only scheduler and verifier fixtures. No model loads, GPU probes or self-play."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from chess_anti_engine.simple_rl.collect import CollectSettings, draw_openings
from chess_anti_engine.simple_rl.common import input_ref, seed_for
from scripts import head_timing_collect as ht
from scripts import simple_rl_loop as loop

REV = "b" * 40
GIT = {"sha": REV, "dirty": False}
RUNTIME = {"torch": "test"}


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def source(bank: Path) -> dict:
    q = bank / ht.SOURCE
    actor = q / "train/model_avg.pt"
    actor.parent.mkdir(parents=True)
    actor.write_bytes(b"average")
    ref = input_ref(actor)
    write(
        q / "train/manifest.json",
        {
            "outputs": {"model_avg": ref},
            "config": {"arch": {}},
            "summary": {"weight_average": {"mode": "ema", "sha256": ref["sha256"]}},
        },
    )
    openings = bank / "train.jsonl"
    openings.write_text(
        "".join(json.dumps({"book": (i % 2) + 1, "line": f"row-{i}", "id": str(i)}) + "\n" for i in range(200))
    )
    recipe = CollectSettings(
        games=3840,
        collect_procs=6,
        concurrency=128,
        seed=2026120601,
        sims=100,
        full_prob=0.25,
        tree_reuse=False,
        c_scale=1.0,
        temp_start=0.0,
        temp_floor=0.0,
        repetition_draw="in_tree_twofold",
        root_noise_after=1.0,
        resign_threshold=-0.9,
        syzygy="first:second",
        sf_path="dummy",
        device="cuda",
        eval_chunk_rows=512,
    )
    config = {"settings": recipe.recorded_settings(), "arch": {}, "dataclasses": {"opening": {}}}
    write(
        q / "collect/manifest.json",
        {"inputs": {"train_openings": input_ref(openings)}, "config": config, "runtime": RUNTIME},
    )
    return {
        "ACTOR_SHA": ref["sha256"],
        "COLLECT_SHA": ht._sha(q / "collect/manifest.json"),
        "TRAIN_SHA": ht._sha(q / "train/manifest.json"),
    }


def fixture(bank: Path, dest: Path, index: int, trimmed: bool) -> None:
    args = loop.parser().parse_args(ht.argv(bank, dest, index, trimmed))
    seed = args.seed
    gen0 = dest / "gen_0000"
    d = dest / "gen_0001/collect"
    gen0.mkdir(parents=True)
    checkpoint = gen0 / "model.pt"
    actor = Path(args.init_checkpoint)
    checkpoint.write_bytes(actor.read_bytes())
    common = {"runtime": RUNTIME, "git": GIT, "schema": "SIMPLE_RL_STAGE_V1"}
    write(
        gen0 / "manifest.json",
        dict(
            **common,
            stage="init",
            config={"kind": "checkpoint"},
            inputs={"init_checkpoint": input_ref(actor)},
            outputs={"model": input_ref(checkpoint)},
            seeds={"init": seed, "init_torch_seed_realised": seed},
        ),
    )
    settings = loop.collect_settings(args)
    openings = bank / "train.jsonl"
    starts, before, after, _ = draw_openings(d, 1, openings, settings)
    shards = d / "shards"
    store = shards / "shard_00000.zarr"
    store.mkdir(parents=True)
    (store / "timestamp").write_text(str(index) + str(trimmed))
    np.savez(shards / "shard_00000.meta.npz", game_id=np.arange(3840))
    start_file = d / "starts.txt"
    start_file.write_text("".join(r["line"] + "\n" for r in starts))
    graph = {
        "cuda_graphs": True,
        "evaluator_mode": "cuda_graphs",
        "eval_chunk_rows_realised": 512,
        "eval_max_batch_realised": 4096,
        "leaf_rows_required": 4096,
        "buffer_full_flushes": 0,
        "cuda_graph_stats": {"replays": 50},
    }
    if trimmed:
        graph["search_heads_only_realised"] = True
    workers = []
    seeds = [seed_for(seed, "collect", 1, "proc", i, "of", 6) for i in range(6)]
    games_file = d / "games.jsonl"
    with games_file.open("wb") as output:
        for i in range(6):
            rows = [
                {"dole_index": j, "opening_id": o["id"], "book": o["book"], "rows": 1, "start_ply": 2, "total_plies": 6}
                for j, o in enumerate(starts[i::6])
            ]
            payload = b"".join((json.dumps(r) + "\n").encode() for r in rows)
            output.write(payload)
            workers.append(
                dict(
                    **graph,
                    proc=i,
                    seed=seeds[i],
                    games=640,
                    games_this_attempt=640,
                    play_batch_games=640,
                    rows=640,
                    rows_this_attempt=640,
                    device="cuda",
                    model_device="cuda:0",
                    games_sha256=hashlib.sha256(payload).hexdigest(),
                    resumes=[],
                    paused_seconds=0.0,
                )
            )
    st = dict(
        **graph,
        procs=workers,
        games=3840,
        rows=3840,
        policy_rows=3840,
        rows_by_search_budget={"100": 3840},
        paused_seconds=0.0,
        active_seconds=10.0,
        wall_seconds=10.0,
        games_per_hour=1382400.0,
        rows_per_second=384.0,
        collect_procs=6,
        timing_independent=True,
        procs_resumed=[],
        procs_game_resumed={},
    )
    write(d / "stats.json", st)
    write(
        d / "manifest.json",
        dict(
            **common,
            stage="collect",
            generation=1,
            game_resumes={},
            collect_procs=6,
            config={
                "arch": {},
                "dataclasses": {"opening": {"opening_fen_list_path": str(start_file)}},
                "settings": settings.recorded_settings(),
            },
            stats=st,
            opening_cursor_before=before,
            opening_cursor=after,
            seeds={"base": seed, "collect": None, "openings": seed_for(seed, "openings", 1), "collect_procs": seeds},
            inputs={"checkpoint": input_ref(checkpoint), "train_openings": input_ref(openings)},
            outputs={"games": input_ref(games_file), "shards": input_ref(shards), "starts": input_ref(start_file)},
            counts={"games": 3840, "rows": 3840, "shards": 1, "play_batch_games": 3840},
        ),
    )


def test_pair_and_identity() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        bank = root / "bank"
        sample = {"x": np.zeros((3840, 1), dtype=np.float32)}
        out = {}
        with (
            patch.multiple(ht, **source(bank)),
            patch("chess_anti_engine.replay.shard.load_shard_arrays", return_value=(sample, None)),
        ):
            for index, trimmed in ((0, False), (0, True), (1, True), (1, False)):
                dest = root / f"case-{index}-{trimmed}"
                cmd = ht.argv(bank, dest, index, trimmed)
                assert cmd[0] == "collect"
                assert ("--search-heads-only" in cmd) == trimmed
                assert not dest.exists()
                fixture(bank, dest, index, trimmed)
                quick = ht.quick_check(bank, dest, index, trimmed, REV)
                report = ht.check(bank, dest, index, trimmed, REV)
                assert {k: report[k] for k in quick} == quick
                assert (quick["games"], quick["seed"]) == (3840, 2026120601 + index)
                out[index, trimmed] = report
            for index in (0, 1):
                a, b = out[index, False], out[index, True]
                assert a["shards_sha256"] != b["shards_sha256"]
                assert a["identity"] == b["identity"]
            assert out[0, False]["starts_sha256"] != out[1, False]["starts_sha256"]
            sample["x"][3] = 1
            changed = ht.check(bank, root / "case-0-True", 0, True, REV)
            assert changed["identity"] != out[0, True]["identity"]


def test_reject_mismatches() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        bank, dest = root / "bank", root / "job"
        with patch.multiple(ht, **source(bank)):
            fixture(bank, dest, 0, True)
            for pair in (-1, 10):
                with pytest.raises(ValueError, match="pair and mode"):
                    ht.argv(bank, dest, pair, True)
            with pytest.raises(ValueError, match="private physical"):
                ht.argv(bank, bank / "job", 0, True)
            for idx, trim, rev in ((0, False, REV), (1, True, REV), (0, True, "a" * 40)):
                with pytest.raises(ValueError, match="wrong"):
                    ht.quick_check(bank, dest, idx, trim, rev)
            d = dest / "gen_0001/collect"
            original = (d / "manifest.json").read_bytes()
            for key, wrong in (
                ("search_heads_only_realised", False),
                ("seed", 2),
                ("games_sha256", "wrong"),
                ("buffer_full_flushes", 1),
            ):
                m = json.loads(original)
                m["stats"]["procs"][5][key] = wrong
                write(d / "stats.json", m["stats"])
                write(d / "manifest.json", m)
                with pytest.raises(ValueError, match=key):
                    ht.quick_check(bank, dest, 0, True, REV)
            write(d / "stats.json", json.loads(original)["stats"])
            (d / "manifest.json").write_bytes(original)
            (d / "shards/shard_00000.zarr/timestamp").write_bytes(b"tampered")
            with pytest.raises(ValueError, match="outputs"):
                ht.quick_check(bank, dest, 0, True, REV)
