"""Plan and verify one Q247 collection timing job. No launch or GPU access.

The supervisor must enforce a fresh destination and GPU admission. Standalone
collect does not gate itself. Never resume a timing job. The generation-zero
actor is a private byte copy of Q247's playing average. Both modes start their
own generation-one cycle from the same seed within a pair.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

SOURCE = "run_VLRQ/loop/gen_0247"
COLLECT_SHA = "4fde8d2f13889b9d336b47fd87e6a955e3fdf5391929d8bc2721263bc458b89e"
TRAIN_SHA = "b481b30f3ae4a3ca9c2c33d9a183a9da22f699b664da3e20d21a771dff3cd394"
ACTOR_SHA = "591c7a755dad64011c6d8cefb66dd172dde899a9fe78d67a6400cec932c9f4a5"
SEEDS = (2026120601, 2026120602, *range(2026121601, 2026121609))
Json = dict[str, Any]


def _need(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(f"head timing collect: {why}")


def _expect(obj: Json, **want: Any) -> None:
    for name, value in want.items():
        _need(name in obj and obj[name] == value and type(obj[name]) is type(value), f"wrong {name}")


def _plain(p: Path) -> Path:
    _need(p.is_file() and p.resolve() == p, f"missing or linked {p.name}")
    return p


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with _plain(p).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read(p: Path) -> Json:
    return json.loads(_plain(p).read_bytes())


def _source(bank: Path, dest: Path, index: int, trimmed: bool) -> tuple[Path, Path, Json]:
    _need(type(index) is int and index in range(len(SEEDS)) and type(trimmed) is bool, "pair and mode")
    _need(
        bank.is_dir()
        and bank.resolve() == bank
        and dest.resolve() == dest
        and not dest.is_relative_to(bank)
        and not bank.is_relative_to(dest),
        "private physical paths",
    )
    q = bank / SOURCE
    actor = q / "train/model_avg.pt"
    train, collect = (q / k / "manifest.json" for k in ("train", "collect"))
    _need(_sha(train) == TRAIN_SHA and _sha(collect) == COLLECT_SHA and _sha(actor) == ACTOR_SHA, "Q247 inputs")
    t, c = _read(train), _read(collect)
    _expect(t["outputs"]["model_avg"], path=str(actor), sha256=ACTOR_SHA)
    _expect(t["summary"]["weight_average"], mode="ema", sha256=ACTOR_SHA)
    _expect(t["config"], arch=c["config"]["arch"])
    opening = c["inputs"]["train_openings"]
    path = Path(opening["path"])
    _need(path.name == "train.jsonl" and _sha(path) == opening["sha256"], "TRAIN split")
    return actor, path, c


def argv(bank: Path, dest: Path, index: int, trimmed: bool) -> list[str]:
    """Arguments following simple_rl_loop.py, also reproducible after the run."""
    actor, openings, c = _source(bank, dest, index, trimmed)
    recipe = c["config"]["settings"]
    return [
        "collect",
        "--run-dir",
        str(dest),
        "--generation",
        "1",
        "--no-eval",
        "--init-checkpoint",
        str(actor),
        "--openings-dir",
        str(openings.parent),
        "--seed",
        str(SEEDS[index]),
        "--device",
        "cuda",
        "--games",
        "3840",
        "--collect-procs",
        "6",
        "--concurrency",
        "128",
        "--eval-chunk-rows",
        "512",
        "--opening-sampling",
        "cycle",
        "--book-mix",
        "0.95,0.05",
        "--rows-per-shard",
        "20000",
        "--sims",
        "100",
        "--fast-sims",
        "16",
        "--full-prob",
        "0.25",
        "--topk",
        "16",
        "--c-scale",
        "1.0",
        "--c-visit",
        "50",
        "--no-tree-reuse",
        "--repetition-draw",
        "in_tree_twofold",
        "--policy-temp",
        "1.0",
        "--draw-rule",
        "threefold",
        "--temp-start",
        "0",
        "--temp-floor",
        "0",
        "--temp-decay-plies",
        "10",
        "--root-noise",
        "1",
        "--root-noise-after",
        "1",
        "--root-noise-decay-start-move",
        "12",
        "--root-noise-decay-moves",
        "3",
        "--q-spread-floor",
        "1e-8",
        "--vloss-weight",
        "1",
        "--max-plies",
        "450",
        "--resign-threshold",
        "-0.9",
        "--resign-consecutive",
        "1",
        "--resign-min-ply",
        "0",
        "--resign-playthrough",
        "0.1",
        "--resign-false-max",
        "0.05",
        "--syzygy",
        recipe["syzygy"],
        "--sf-path",
        recipe["sf_path"],
        "--sf-nodes",
        "1",
        "--pause-marker",
        str(bank / "STOP_ALL"),
        "--pause-marker",
        str(actor.parents[2] / "PAUSE"),
        "--pause-marker",
        str(actor.parents[2] / "STOP"),
        *(["--search-heads-only"] if trimmed else []),
    ]


def _graph(item: Json, trimmed: bool) -> None:
    _expect(
        item,
        cuda_graphs=True,
        evaluator_mode="cuda_graphs",
        buffer_full_flushes=0,
        eval_chunk_rows_realised=512,
        eval_max_batch_realised=4096,
        leaf_rows_required=4096,
    )
    if trimmed:
        _expect(item, search_heads_only_realised=True)
    else:
        _need("search_heads_only_realised" not in item, "unexpected control head flag")
    _need(item["cuda_graph_stats"]["replays"] > 0, "no CUDA graph replays")


def _games(raw: bytes, stats: Json, openings: list[Json], seeds: list[int], trimmed: bool) -> tuple[int, int]:
    lines = raw.splitlines(keepends=True)
    _need(len(lines) == len(openings) == 3840 and len(stats["procs"]) == len(seeds) == 6, "roster")
    plies = rows = 0
    for worker, proc in enumerate(stats["procs"]):
        _graph(proc, trimmed)
        batch = lines[640 * worker : 640 * (worker + 1)]
        _expect(
            proc,
            proc=worker,
            games=640,
            play_batch_games=640,
            games_this_attempt=640,
            seed=seeds[worker],
            device="cuda",
            model_device="cuda:0",
            resumes=[],
            games_sha256=hashlib.sha256(b"".join(batch)).hexdigest(),
        )
        _need(proc["paused_seconds"] == 0, "paused worker")
        pending = dict(enumerate(openings[worker::6]))
        count = 0
        for line in batch:
            g = json.loads(line)
            j = g["dole_index"]
            _need(type(j) is int and j in pending, "worker allocation")
            op = pending.pop(j)
            _expect(g, opening_id=op["id"], book=op["book"])
            length = g["total_plies"] - g["start_ply"]
            _need(type(g["rows"]) is int and 0 <= g["rows"] <= length, "game length")
            count += g["rows"]
            plies += length
        _expect(proc, rows=count, rows_this_attempt=count)
        rows += count
    _need(0 < rows <= plies, "no stored rows")
    return rows, plies


def _roster(d: Path) -> int:
    _need(d.is_dir() and d.resolve() == d, "linked or missing shards")
    _need(all(p.is_dir() if p.suffix == ".zarr" else p.is_file() for p in d.iterdir()), "shard kind")
    names = {file.name for file in d.iterdir()}
    n = len(names) // 2
    _need(
        n > 0 and names == {f"shard_{i:05d}.{ext}" for i in range(n) for ext in ("meta.npz", "zarr")},
        "shard membership",
    )
    for p in d.rglob("*"):
        _need(not p.is_symlink() and (p.is_file() or p.is_dir()), "linked or special shard file")
    return n


def _reference(path: Path, digest: str) -> Json:
    return {"path": str(path), "sha256": digest}


def quick_check(bank: Path, dest: Path, index: int, trimmed: bool, revision: str) -> Json:
    """Bind all on-disk hashes and the realized settings before another job. No shard decode."""
    from chess_anti_engine.simple_rl.collect import CollectSettings, draw_openings
    from chess_anti_engine.simple_rl.common import seed_for, sha256_tree

    actor, openings, source = _source(bank, dest, index, trimmed)
    _need(re.fullmatch("[0-9a-f]{40}", revision) is not None, "revision")
    gen0, d = dest / "gen_0000", dest / "gen_0001/collect"
    _need(
        {p.name for p in dest.glob("gen_*")} == {"gen_0000", "gen_0001"}
        and {p.name for p in d.parent.iterdir()} == {"collect"},
        "unexpected extra stages",
    )
    seed = SEEDS[index]
    producer = {"sha": revision, "dirty": False}
    init = _read(gen0 / "manifest.json")
    actor0 = gen0 / "model.pt"
    _need(_sha(actor0) == ACTOR_SHA, "actor copy")
    _expect(
        init,
        schema="SIMPLE_RL_STAGE_V1",
        git=producer,
        stage="init",
        config={"kind": "checkpoint"},
        seeds={"init": seed, "init_torch_seed_realised": seed},
        inputs={"init_checkpoint": _reference(actor, ACTOR_SHA)},
        outputs={"model": _reference(actor0, ACTOR_SHA)},
    )
    m = _read(d / "manifest.json")
    st = _read(d / "stats.json")
    _need(not any(k in m for k in ("moved_aside", "collect_reference", "off_policy_replay")), "reused output")
    original = source["config"]
    settings = dict(original["settings"], seed=seed)
    if trimmed:
        settings["search_heads_only"] = True
    configs = original["dataclasses"]
    configs["opening"]["opening_fen_list_path"] = str(d / "starts.txt")
    worker_seeds = [seed_for(seed, "collect", 1, "proc", k, "of", 6) for k in range(6)]
    draw_seed = seed_for(seed, "openings", 1)
    starts, before, after, _ = draw_openings(d, 1, openings, CollectSettings(**settings))
    _need(
        before is None and _plain(d / "starts.txt").read_bytes() == "".join(r["line"] + "\n" for r in starts).encode(),
        "opening schedule",
    )
    _expect(
        m,
        schema="SIMPLE_RL_STAGE_V1",
        stage="collect",
        generation=1,
        git=producer,
        config={"dataclasses": configs, "arch": original["arch"], "settings": settings},
        opening_cursor_before=None,
        opening_cursor=after,
        game_resumes={},
        collect_procs=6,
        stats=st,
        inputs={"checkpoint": _reference(actor0, ACTOR_SHA), "train_openings": source["inputs"]["train_openings"]},
        seeds={"base": seed, "collect": None, "collect_procs": worker_seeds, "openings": draw_seed},
    )
    _need(m["runtime"]["torch"] == init["runtime"]["torch"] == source["runtime"]["torch"], "torch stack")
    count = _roster(d / "shards")
    games_sha = _sha(d / "games.jsonl")
    starts_sha = _sha(d / "starts.txt")
    shards_sha = sha256_tree(d / "shards")
    _expect(
        m,
        outputs={
            "games": _reference(d / "games.jsonl", games_sha),
            "starts": _reference(d / "starts.txt", starts_sha),
            "shards": _reference(d / "shards", shards_sha),
        },
    )
    _graph(st, trimmed)
    rows, plies = _games((d / "games.jsonl").read_bytes(), st, starts, worker_seeds, trimmed)
    _expect(m, counts={"games": 3840, "rows": rows, "shards": count, "play_batch_games": 3840})
    _expect(
        st,
        games=3840,
        rows=rows,
        policy_rows=rows,
        rows_by_search_budget={"100": rows},
        collect_procs=6,
        timing_independent=True,
        procs_resumed=[],
        procs_game_resumed={},
    )
    wall = st["wall_seconds"]
    _need(
        type(wall) in (float, int)
        and math.isfinite(wall)
        and wall > 0
        and wall == st["active_seconds"]
        and st["paused_seconds"] == 0
        and math.isclose(st["games_per_hour"], 3840 * 3600 / wall)
        and math.isclose(st["rows_per_second"], rows / wall),
        "collect clock",
    )
    return {
        "index": index,
        "trimmed": trimmed,
        "seed": seed,
        "games": 3840,
        "rows": rows,
        "plies": plies,
        "shards": count,
        "sims": rows * 100 + (plies - rows) * 16,
        "wall_s": wall,
        "active_s": st["active_seconds"],
        "games_per_hour": st["games_per_hour"],
        "rows_per_second": st["rows_per_second"],
        "worker_seeds": worker_seeds,
        "openings_seed": draw_seed,
        "checkpoint_sha256": ACTOR_SHA,
        "games_sha256": games_sha,
        "starts_sha256": starts_sha,
        "shards_sha256": shards_sha,
        "init_sha256": _sha(gen0 / "manifest.json"),
        "manifest_sha256": _sha(d / "manifest.json"),
        "stats_sha256": _sha(d / "stats.json"),
        "openings_sha256": source["inputs"]["train_openings"]["sha256"],
        "git_head": revision,
        "torch": m["runtime"]["torch"],
    }


def check(bank: Path, dest: Path, index: int, trimmed: bool, revision: str) -> Json:
    """Repeat the quick checks and compare decoded content, independent of compression and timestamps."""
    from scripts.simple_rl_collect_gates import content_digest

    item = quick_check(bank, dest, index, trimmed, revision)
    decoded = content_digest(dest / "gen_0001/collect")
    _expect(decoded, rows=item["rows"], shards=item["shards"], games_sha256=item["games_sha256"])
    item["content_sha256"] = decoded["content_sha256"]
    fields = ("seed", "checkpoint_sha256", "openings_sha256", "starts_sha256", "games_sha256", "content_sha256")
    item["identity"] = hashlib.sha256(json.dumps([item[k] for k in fields]).encode()).hexdigest()
    return item
