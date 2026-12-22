"""Training arms on one collection: a collect stage that REFERENCES another run's.

An arm is an ordinary run dir whose generation-g collect, instead of playing
games, seals a manifest pointing at a SOURCE run's sealed generation-g collect.
Every reader of rows / games goes through ``common.resolve_collect_dir``, so the
arm trains on exactly the source's rows: the holdout split (a hash of the game
id), the probe set (the first trained generation's held-out rows) and the batch
plan (seeded by ``--seed`` and the generation) are then identical across arms
-- which must use the source's ``--seed`` -- while each arm pins its own train
settings.

The reference is created only when the source collect is sealed, is not itself
a reference, still matches every sha256 its own manifest recorded, was played
by the arm's own generation g-1 model (the source's gen-0 model must also be
the arm's), used the arm's TRAIN openings, and was collected with the arm's
collect settings (execution-only fields excepted). The reference manifest
records the sha256 of the source manifest, every shard file, games.jsonl,
starts.txt and the source gen-0 model as ``source_*`` inputs, which
``lineage.verify_stage`` re-hashes like in-run inputs: a source that is redone,
unsealed or edited later refuses every stage built on the reference. The
source's config and stats are copied, so the capped-collect taint rules apply
through the reference unchanged. Nothing here writes to, moves or unseals the
source: ``--redo`` / ``--redo-downstream`` act on the arm's own reference dir.
"""
from __future__ import annotations

import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from chess_anti_engine.utils.claimable_outcome import recorded_collect_draw_rule
from chess_anti_engine.simple_rl.start_lines import START_LINES
from chess_anti_engine.simple_rl.common import (
    COLLECT_REFERENCE, COLLECT_SETTINGS_ADDED_SINCE, UNION, input_ref, read_manifest, read_source_manifest,
    refuse_legacy_stockfish_mix, sha256_file, verified_shard_refs, write_manifest,
)

# Collect settings that say how/where the source ran, not which rows it made
# (the source's own record of them is copied with its config). Every other
# setting must equal the source's: a differing value would be pinned in the
# arm's run_config yet have no effect on the rows it trains on. ``seed`` is
# deliberately NOT exempt: the same --seed also draws the train phase's batch
# plan, so arms with another seed would silently see other sample orders.
EXECUTION_ONLY_SETTINGS = frozenset({"device", "collect_devices", "eval_max_batch", "eval_chunk_rows",
                                     "dup_sketch_budget", "exact_repeat_vs_previous",
                                     # Sets only the stats.json false-resign WARNING; no game changes.
                                     "resign_false_max",
                                     # Without coalescing the shared owner forwards each request alone, with the
                                     # per-process evaluator's rows and chunks (identical on CPU; on CUDA the same
                                     # graphs run the same rows, not yet measured). collect_coalesce_rows is NOT
                                     # here: rows sharing a bf16 forward can change their outputs.
                                     "collect_evaluator"})


def source_collect_dir(source_run_dir: Path, generation: int) -> Path:
    return Path(source_run_dir).resolve() / f"gen_{int(generation):04d}" / "collect"


# Collect settings added after sources were sealed, with the value every older
# source implicitly had: the shared table (common.py), also read by union.py.
SETTINGS_ADDED_SINCE = COLLECT_SETTINGS_ADDED_SINCE


def settings_diff(source_manifest: dict[str, Any], settings: Any) -> dict[str, Any]:
    refuse_legacy_stockfish_mix(source_manifest)
    have = {**SETTINGS_ADDED_SINCE, **dict(source_manifest.get("config", {}).get("settings", {}))}
    # draw_rule (#1604): a source sealed before it played claimable on the strict
    # route and the genuine threefold on the native one.
    have["draw_rule"] = recorded_collect_draw_rule(have)
    want = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(settings).items()}
    # A union source (union.py) pools collects that differ in the keys its manifest records: an arm may
    # take any one source's value for exactly those keys (its run_config then pins that value), never another.
    union_differ = (source_manifest.get("union") or {}).get("settings_differ") or {}
    return {k: {"source": have.get(k), "arm": v} for k, v in sorted(want.items())
            if k not in EXECUTION_ONLY_SETTINGS and have.get(k) != v
            and not (k in union_differ and v in union_differ[k])}


def precheck_source(source_run_dir: Path, generation: int, settings: Any) -> dict[str, Any]:
    """Cheap refusals (no shard hashing), also run by the driver before pinning."""
    src = source_collect_dir(source_run_dir, generation)
    manifest = read_manifest(src)
    return _check_manifest(src, manifest, settings)


def _check_manifest(src: Path, manifest: dict[str, Any] | None, settings: Any) -> dict[str, Any]:
    if manifest is None:
        raise ValueError(f"--collect-from: {src} is not sealed (no manifest.json); an arm references only a "
                         "sealed collect")
    if COLLECT_REFERENCE in manifest:
        raise ValueError(f"--collect-from: {src} is itself a reference collect; point the arm at the run "
                         f"that holds the rows ({manifest[COLLECT_REFERENCE]['source_run_dir']})")
    _require(manifest.get("stage") == "collect", f"{src}: expected a collect stage")
    for key, name in (("shards", "shards"), ("games", "games.jsonl"), ("starts", "starts.txt")):
        ref = manifest.get("outputs", {}).get(key) or {}
        _require(bool(ref.get("sha256")) and Path(ref.get("path", "")).name == name,
                 f"{src}: missing or misdirected {key} output")
    diff = settings_diff(manifest, settings)
    if diff:
        raise ValueError(f"--collect-from: this arm's collect settings differ from the source collect's {diff}; "
                         "they would be pinned without affecting the rows. Pass the source's collect flags")
    return manifest


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"--collect-from: {msg}")


def reference_collect(*, collect_dir: Path, generation: int, source_run_dir: Path, actor_checkpoint: Path,
                      gen0_model: Path, train_jsonl: Path, settings: Any, check_only: bool = False) -> dict[str, Any]:
    """Seal ``collect_dir`` as a verified reference to the source run's
    generation-``generation`` collect. A redo checks the source before
    unsealing any existing stages with ``check_only=True``."""
    src_run = Path(source_run_dir).resolve()
    src = source_collect_dir(src_run, generation)
    collect_dir = Path(collect_dir)
    _require(src.resolve() != collect_dir.resolve(), "the source is this run")
    manifest, digest = read_source_manifest(src)
    _check_manifest(src, manifest, settings)
    source_manifest = {"path": str(src / "manifest.json"), "sha256": digest}
    shards = verified_shard_refs(src, manifest)
    outputs = manifest["outputs"]
    checked = {}
    for name, ref in sorted(outputs.items()):
        if name == "shards":
            continue
        p = src / Path(ref["path"]).name
        actual = input_ref(p)
        # carried_games (--carry-games) is a directory of per-process files, digested as a tree like the shards.
        _require((p.is_dir() if name == "carried_games" else p.is_file()) and actual["sha256"] == ref["sha256"],
                 f"the source collect's {name} ({p}) no longer matches the sha256 its manifest sealed")
        checked[name] = actual
    src_gen0 = src_run / "gen_0000" / "model.pt"
    gen0_manifest = read_manifest(src_run / "gen_0000")
    gen0_ref = input_ref(src_gen0)
    src_gen0_sha = gen0_ref["sha256"]
    _require(gen0_manifest is not None and src_gen0.is_file()
             and src_gen0_sha == gen0_manifest["outputs"]["model"]["sha256"],
             f"the source's generation-0 model {src_gen0} is not sealed or no longer matches its manifest")
    _require(sha256_file(gen0_model) == src_gen0_sha,
             f"this arm's generation-0 model is not the source's ({src_gen0_sha[:12]}); start the arm from the "
             "same --init-checkpoint")
    _require(actor_checkpoint.is_file() and train_jsonl.is_file(), "missing actor checkpoint or TRAIN openings")
    actor = input_ref(actor_checkpoint)
    _require(manifest["inputs"]["checkpoint"]["sha256"] == actor["sha256"],
             f"the source collect was played by {manifest['inputs']['checkpoint']['sha256'][:12]}, not this arm's "
             f"generation {generation - 1} model ({actor['sha256'][:12]}): its rows would be off-policy for this arm")
    openings = input_ref(train_jsonl)
    _require(manifest["inputs"]["train_openings"]["sha256"] == openings["sha256"],
             f"the source collect used other TRAIN openings than {train_jsonl}")
    if check_only:
        return dict(manifest.get("stats", {}))
    if collect_dir.exists():
        shutil.rmtree(collect_dir)  # an unsealed attempt; never the source (checked above)
    collect_dir.mkdir(parents=True)
    inputs = {"checkpoint": actor, "train_openings": openings, "source_collect_manifest": source_manifest,
              "source_gen0_model": gen0_ref, "source_games": checked["games"], "source_starts": checked["starts"],
              **shards}
    ref = {"source_run_dir": str(src_run), "source_collect_dir": str(src),
           "source_manifest_sha256": inputs["source_collect_manifest"]["sha256"],
           "source_gen0_model_sha256": src_gen0_sha, "source_shard_files": len(shards)}
    write_manifest(collect_dir, stage="collect", config=manifest["config"], inputs=inputs,
                   outputs=manifest.get("outputs", {}), counts=manifest.get("counts", {}),
                   seeds=manifest.get("seeds", {}),
                   extra={"generation": int(generation), "stats": manifest.get("stats", {}),
                          "opening_cursor": manifest.get("opening_cursor"),
                          "opening_cursor_before": manifest.get("opening_cursor_before"),
                          # a collect the arm plays itself later goes on in the same list where the source stopped
                          **({START_LINES: manifest[START_LINES]} if START_LINES in manifest else {}),
                          COLLECT_REFERENCE: ref,
                          # a union's record travels with every reference to it (single-rule readers refuse it)
                          **({UNION: manifest[UNION]} if UNION in manifest else {})})
    return dict(manifest.get("stats", {}))
