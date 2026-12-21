"""Off-policy replay bring-up: train a NEW net from random weights on an ordered list of another run's sealed
collects, on the loop's own schedule (``scripts/simple_rl_loop.py replay``).

The loop's only doors to rows it did not play itself (``--collect-from``, ``union``, ``retarget``) refuse a collect
played by any actor but the arm's own previous generation (``reference.precheck_source``). Replay is the one door
that accepts such rows, and it is a separate subcommand with its own output layout:

    <out>/run/                  a loop-format run dir, internal to the replay
        OFF_POLICY_REPLAY.json  marker: every normal-loop stage refuses this run dir (``refuse_replay_run_dir``)
        gen_0000/               the random init (the loop's own ``init_run``)
        gen_000k/collect/       a sealed REFERENCE to source k (``write_replay_reference``): ``resolve_collect_dir``
                                serves the source's rows, ``lineage.verify_stage`` re-hashes the source's files before
                                every phase that reads them, and every loop reader of a reference (``--collect-from``,
                                ``union``, ``retarget``) refuses it as a source
        gen_000k/train/         the loop's own ``train_generation`` phase k, unchanged
    <out>/model.pt, model_avg.pt  copies of the last phase's raw (weights + optimizer) and averaged weights
    <out>/replay_manifest.json  the record, written LAST: its presence is what makes the output complete

Phase k is generation k of the internal run: the loop's ``phase_generations`` window over sources k-P+1..k, every
trainable row presented once per phase, each phase restoring the previous phase's RAW ``model.pt`` and optimizer, as
``do_train`` does. Nothing here re-implements the train step.

This module holds the checks and records; the driver is ``cmd_replay`` in ``scripts/simple_rl_loop.py``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from chess_anti_engine.simple_rl.common import (
    COLLECT_REFERENCE, UNION, input_ref, is_holdout_game, read_manifest, read_source_manifest, sha256_tree,
    verified_shard_refs, write_json_atomic, write_manifest,
)
from chess_anti_engine.simple_rl.replay_sample import TRAIN_SAMPLE_ROWS, TrainedRows, trained_group

REPLAY_MARKER = "OFF_POLICY_REPLAY.json"
REPLAY_MANIFEST = "replay_manifest.json"
REPLAY_RUN = "run"
PROGRESS = "replay_progress.jsonl"
# The manifest key a replay reference collect carries beside the loop's own reference record.
OFF_POLICY_REPLAY = "off_policy_replay"
MAX_PRESENTATIONS = 2
# The arch fields that decide how a stored row was encoded (input planes, history, policy index space): the new net
# must read rows the way the actor that wrote them did.
ROW_ENCODING_KEYS = ("policy_encoding", "input_history_encoding", "input_extra_features", "history_rep_fix")
ROW_ENCODING_DEFAULTS: dict[str, Any] = {"policy_encoding": "lc0_1858", "history_rep_fix": False}


class ReplayRefused(ValueError):
    """A replay input or setting that is refused before anything is trained."""


def refuse_replay_run_dir(run_dir: Path) -> None:
    """Every normal-loop stage calls this first: a replay's internal run dir is not a loop run."""
    if (Path(run_dir) / REPLAY_MARKER).exists():
        raise SystemExit(f"{run_dir} is an off-policy replay's internal run dir ({REPLAY_MARKER}); the loop does not "
                         "continue it. Start a new run from its output with --init-checkpoint <replay out>/model.pt")


def read_sources_file(path: Path) -> list[Path]:
    """The ordered source list: one sealed collect dir per line (blank lines and ``#`` comments skipped)."""
    out = []
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.append(Path(line).expanduser().resolve())
    if not out:
        raise ReplayRefused(f"{path} lists no source collect")
    return out


def source_label(store: Path) -> str:
    """``<run>/gen_NNNN/collect`` -> ``<run name>/gen_NNNN/collect`` (the loop's dirs are all named ``collect``)."""
    store = Path(store)
    return "/".join(p.name for p in (store.parent.parent, store.parent, store))


def source_holdout_frac(store: Path) -> tuple[float, str]:
    """The holdout fraction the source run split this collect's games with: its own train phase's recorded setting,
    else the source run's pinned run_config.json. Refused when neither exists."""
    import json

    store = Path(store)
    train = read_manifest(store.parent / "train")
    if train is not None and "holdout_frac" in train.get("config", {}).get("settings", {}):
        return float(train["config"]["settings"]["holdout_frac"]), "source train manifest"
    run_config = store.parent.parent / "run_config.json"
    if run_config.is_file():
        settings = json.loads(run_config.read_text()).get("settings", {})
        if "holdout_frac" in settings:
            return float(settings["holdout_frac"]), "source run_config.json"
    raise ReplayRefused(f"{store}: neither the source's train manifest nor its run_config.json records the holdout "
                        "fraction its games were split with; its held-out games cannot be honoured")


def check_source(store: Path, *, arch: dict[str, Any], holdout_frac: float) -> tuple[dict[str, Any], np.ndarray]:
    """(identity record, the source's distinct game ids) of one sealed source collect, or ReplayRefused.

    Sealed (manifest.json, stage collect), holding its own rows (not a reference or union), every output still the
    sha256 its manifest recorded, the row count its manifest recorded, rows encoded as ``arch`` reads them, and split
    with this replay's holdout fraction."""
    from chess_anti_engine.simple_rl.collect import capped_collect_record, generation_shards, shard_row_meta

    store = Path(store)
    try:
        manifest, manifest_sha = read_source_manifest(store)
    except ValueError as exc:
        raise ReplayRefused(f"{store}: {exc}") from exc
    if manifest.get("stage") != "collect":
        raise ReplayRefused(f"{store}: its manifest is a {manifest.get('stage')!r} stage, not a collect")
    if COLLECT_REFERENCE in manifest:
        raise ReplayRefused(f"{store} is a reference collect; list the collect that holds the rows "
                            f"({manifest[COLLECT_REFERENCE].get('source_collect_dir')})")
    if UNION in manifest:
        raise ReplayRefused(f"{store} is a union of other collects; list its sources instead (a union and one of its "
                            "sources together would present the same rows again)")
    outputs = manifest.get("outputs", {})
    if "shards" not in outputs:
        raise ReplayRefused(f"{store}: its manifest records no shards output")
    if Path(outputs["shards"].get("path", "")).name != "shards":
        raise ReplayRefused(f"{store}: shards output does not name the shards directory")
    try:
        verified_shard_refs(store, manifest)
    except ValueError as exc:
        raise ReplayRefused(str(exc)) from exc
    for name, ref in sorted(outputs.items()):
        if name == "shards":
            continue
        p = store / Path(ref["path"]).name
        if name in ("games", "starts") and p.name != {"games": "games.jsonl", "starts": "starts.txt"}[name]:
            raise ReplayRefused(f"{store}: misdirected {name} output")
        if not p.exists() or sha256_tree(p) != ref["sha256"]:
            raise ReplayRefused(f"{store}: output {name} ({p}) no longer matches the sha256 its manifest sealed")
    counts = manifest.get("counts", {})
    shards = generation_shards(store)
    game_ids = np.concatenate([shard_row_meta(s)["game_id"] for s in shards]).astype(np.int64)
    if "rows" not in counts or int(counts["rows"]) != int(game_ids.size):
        raise ReplayRefused(f"{store}: its shards hold {game_ids.size} rows, its manifest recorded "
                            f"{counts.get('rows')}; refusing a short or unrecorded collect")
    if "shards" in counts and int(counts["shards"]) != len(shards):
        raise ReplayRefused(f"{store}: {len(shards)} shards on disk, its manifest recorded {counts['shards']}")
    src_arch = dict(manifest.get("config", {}).get("arch") or {})
    if not src_arch:
        raise ReplayRefused(f"{store}: its manifest records no actor arch, so its row encoding is unknown")
    differ = {k: {"source": src_arch.get(k, ROW_ENCODING_DEFAULTS.get(k)), "new": arch.get(k, ROW_ENCODING_DEFAULTS.get(k))}
              for k in ROW_ENCODING_KEYS
              if src_arch.get(k, ROW_ENCODING_DEFAULTS.get(k)) != arch.get(k, ROW_ENCODING_DEFAULTS.get(k))}
    if differ:
        raise ReplayRefused(f"{store}: its rows were encoded for another input/policy layout than the new net's "
                            f"{differ}")
    frac, origin = source_holdout_frac(store)
    if frac != float(holdout_frac):
        raise ReplayRefused(f"{store}: the source run split its games with holdout_frac {frac} ({origin}); this "
                            f"replay's --holdout-frac is {holdout_frac}, which would train on games the source held "
                            "out (or hold out others). Pass the source's value")
    actor = (manifest.get("inputs", {}).get("checkpoint") or {}).get("sha256")
    if not actor:
        raise ReplayRefused(f"{store}: its manifest records no actor checkpoint sha256")
    held = np.fromiter((is_holdout_game(int(g), frac) for g in game_ids), dtype=bool, count=game_ids.size)
    record = {
        "label": source_label(store), "path": str(store),
        "manifest_sha256": manifest_sha,
        "shards_sha256": str(outputs["shards"]["sha256"]),
        "rows": int(game_ids.size), "games": int(np.unique(game_ids).size),
        "trainable_rows": int((~held).sum()), "holdout_rows": int(held.sum()),
        "holdout_games": int(np.unique(game_ids[held]).size),
        "actor_checkpoint_sha256": str(actor),
        "source_generation": manifest.get("generation"),
        "source_git": manifest.get("git"),
        "holdout_frac": frac, "holdout_frac_from": origin,
        "capped_collect": capped_collect_record(manifest),
    }
    return record, np.unique(game_ids)


def planned_presentations(windows: list[list[int]], n_sources: int) -> list[int]:
    """How many phases present each source's trainable rows (1-based source indices in ``windows``)."""
    counts = [0] * n_sources
    for window in windows:
        for k in window:
            counts[k - 1] += 1
    return counts


def refuse_overpresentation(records: list[dict[str, Any]], game_ids: list[np.ndarray], counts: list[int]) -> None:
    """Refuse a list in which any row would be presented more than MAX_PRESENTATIONS times in the replay's life,
    counting a game once per source that holds it (game ids are 63-bit hashes, unique to a game); then refuse any
    game held by two sources even within the cap (a copied, unioned or retargeted collect listed beside its
    original)."""
    ids = np.concatenate(game_ids) if game_ids else np.zeros(0, np.int64)
    owner = np.concatenate([np.full(g.size, i, dtype=np.int64) for i, g in enumerate(game_ids)]) if game_ids \
        else np.zeros(0, np.int64)
    weight = np.asarray(counts, dtype=np.int64)[owner] if owner.size else np.zeros(0, np.int64)
    uniq, inverse = np.unique(ids, return_inverse=True)
    total = np.bincount(inverse, weights=weight, minlength=uniq.size).astype(np.int64)
    sources = np.bincount(inverse, minlength=uniq.size)
    worst = int(total.max(initial=0))
    if worst > MAX_PRESENTATIONS:
        at = int(np.argmax(total))
        holders = sorted({records[int(i)]["label"] for i in owner[inverse == at]})
        raise ReplayRefused(f"rows would be presented {worst} times (> {MAX_PRESENTATIONS}): game {int(uniq[at])} is "
                            f"in {holders}, presented {[counts[int(i)] for i in owner[inverse == at]]} times each")
    if int(sources.max(initial=0)) > 1:
        at = int(np.argmax(sources))
        holders = sorted({records[int(i)]["label"] for i in owner[inverse == at]})
        raise ReplayRefused(f"{int((sources > 1).sum())} games are held by more than one source (e.g. game "
                            f"{int(uniq[at])} in {holders}); each row must come from one source")


def write_replay_reference(*, run_dir: Path, index: int, store: Path, record: dict[str, Any]) -> None:
    """Seal ``<run>/gen_<index>/collect`` as a reference to ``store`` (the loop's reference format, so every row
    reader resolves to the source and ``verify_stage`` re-hashes its ``source_*`` inputs before each phase). Unlike
    ``reference.reference_collect`` it records no actor input: the rows are off-policy by construction, and the
    source's actor sha256 is in the ``off_policy_replay`` record instead."""
    store = Path(store)
    try:
        manifest, digest = read_source_manifest(store)
        if digest != record["manifest_sha256"]:
            raise ValueError("manifest.json changed after planning")
        if source_holdout_frac(store)[0] != record["holdout_frac"]:
            raise ValueError("source holdout fraction changed after planning")
        shards = verified_shard_refs(store, manifest)
    except ValueError as exc:
        raise ReplayRefused(f"{store}: {exc}") from exc
    inputs: dict[str, Any] = {"source_collect_manifest": {"path": str(store / "manifest.json"), "sha256": digest},
                              **shards}
    for name, filename in (("games", "games.jsonl"), ("starts", "starts.txt")):
        path = store / filename
        ref = manifest["outputs"].get(name)
        if ref is None and not path.exists():
            continue
        actual = input_ref(path)
        if not path.is_file() or (ref is not None and actual["sha256"] != ref["sha256"]):
            raise ReplayRefused(f"{path} changed after planning")
        inputs[f"source_{name}"] = actual
    collect_dir = Path(run_dir) / f"gen_{int(index):04d}" / "collect"
    collect_dir.mkdir(parents=True)
    ref = {"source_run_dir": str(store.parent.parent), "source_collect_dir": str(store),
           "source_manifest_sha256": record["manifest_sha256"], "source_gen0_model_sha256": None,
           "source_shard_files": len(shards)}
    write_manifest(collect_dir, stage="collect", config=manifest.get("config", {}), inputs=inputs,
                   outputs=manifest.get("outputs", {}), counts=manifest.get("counts", {}),
                   seeds=manifest.get("seeds", {}),
                   extra={"generation": int(index), "stats": manifest.get("stats", {}), COLLECT_REFERENCE: ref,
                          OFF_POLICY_REPLAY: {"source_index": int(index), **record}})


def write_marker(run_dir: Path, record: dict[str, Any]) -> None:
    write_json_atomic(Path(run_dir) / REPLAY_MARKER, record)


def trained_row_metrics(*, run_dir: Path, generation: int, gens: list[int], holdout_frac: float,
                        models: dict[str, Any], device: str, seed: int,
                        max_rows: int = TRAIN_SAMPLE_ROWS, samples: TrainedRows | None = None) -> dict[str, Any]:
    """The held-out metric (``learn.heldout_metrics``: policy CE / entropy, value NLL) on a fixed sample of each
    window generation's TRAINED rows, per model: the eval-mode reading to set beside the held-out rows' (the gap is
    the memorisation reading). The sample is seeded by (seed, generation, window generation)."""
    from chess_anti_engine.simple_rl.collect import gather_rows, generation_shards, shard_row_meta
    from chess_anti_engine.simple_rl.learn import TRAIN_KEYS, heldout_metrics
    from chess_anti_engine.simple_rl.lineage import verify_stage

    out: dict[str, Any] = {}
    for g in gens:
        if samples is not None:
            # Recheck the sealed reference and every source file after training. The unmodified rows
            # already passed content validation of the fields they hold in the same gather that supplied the trainer.
            verify_stage(run_dir, g, "collect")
        shards = generation_shards(Path(run_dir) / f"gen_{g:04d}" / "collect")
        ids = [shard_row_meta(s)["game_id"] for s in shards]
        held = [np.fromiter((is_holdout_game(int(x), holdout_frac) for x in game), dtype=bool) for game in ids]
        group, pick = trained_group(shards, held, generation=generation, source=g, seed=seed, max_rows=max_rows)
        if samples is None:
            rows = gather_rows([group], keys=TRAIN_KEYS, pack=[False])[0]
        else:
            captured, rows = samples[g]
            if not np.array_equal(captured, pick):
                raise ValueError(f"replay sample changed for generation {g}")
        game_ids = np.concatenate(ids).astype(np.int64)[pick]
        out[str(g)] = {"presentations_so_far": int(generation) - int(g) + 1, "rows": int(pick.size),
                       # the sampled rows' games, so a reader can check none is held out
                       "game_ids": sorted({int(x) for x in game_ids}),
                       **{name: heldout_metrics(model, rows, device) for name, model in models.items()}}
    return out


class OptimizerStepLr:
    """Records, at every optimizer step in this process, each param group's lr as the step reads it (a global torch
    step pre-hook, so it is the optimizer's own value at the moment of the update, not a setting). ``window()``
    returns the first and last update's lrs per optimizer class since the previous call, and the step count."""

    def __init__(self) -> None:
        from torch.optim.optimizer import register_optimizer_step_pre_hook

        self.steps: list[tuple[str, list[float]]] = []
        self.peak: dict[str, list[float]] = {}
        self._handle = register_optimizer_step_pre_hook(self._hook)

    def _hook(self, opt: Any, _args: Any, _kwargs: Any) -> None:
        lrs = [float(g["lr"]) for g in opt.param_groups]
        name = type(opt).__name__
        self.steps.append((name, lrs))
        prev = self.peak.get(name)
        self.peak[name] = lrs if prev is None or len(prev) != len(lrs) else [max(a, b) for a, b in zip(prev, lrs)]

    def window(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, lrs in self.steps:
            rec = out.setdefault(name, {"steps": 0, "lr_first_update": lrs})
            rec["steps"] += 1
            rec["lr_last_update"] = lrs
        self.steps = []
        return out

    def close(self) -> None:
        self._handle.remove()
