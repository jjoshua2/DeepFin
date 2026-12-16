"""Strict evidence checks for the registered VS3 value-weighting screen.

The replay manifests are trusted local producer records, not signatures. Verify before
deserializing a contender. Run on frozen outputs and retain the returned SHA256s.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from chess_anti_engine.simple_rl import replay as rp
from chess_anti_engine.simple_rl.collect import generation_shards, shard_row_meta
from chess_anti_engine.simple_rl.common import is_holdout_game, seed_for, sha256_file

INIT_SHA = "9872245ec476ff8c87c1b2dd2e0432ce002e3de75027271aa668340d65da77b1"
COLLECT_SHAS = (
    "36239fdce55bc752144d39c8b5c6c0273489b5fcafa534bb96209dfae351a3a7",
    "cec6ed1f052a4727640d3e2c1a80d9db72015b9e32e03f53eab97b6361fb091e",
    "f8e59436322125694aca5819dcc6a82fd81294214ea7197c8095d97d96f96381",
    "880588bfc8315a0744c15f932f6c2e93c608c22e6d70c0b300b6e089bb7e9e89",
    "00ae85cd0752f0120b93ea3b47879e4802aa34415c83d0a8331b80a6cac60ea8",
    "b741f679adb4ddb1ca77f8bbe1b4111d80b6599ea17bac8ee5127363d3b1a8ef",
    "243d93c7801f331ca0d649e853bcd8dbee8379d84598c2e10a32b509ca1b1157",
    "7027114d989ffc98105870ef236865878eeb65bb86c1e53e869e7faa604f5298",
    "20bb2f6e7546909a996898e91da18a1b0601828ec984b40e61d08ec73f0f7ab1",
    "a47bd82a8eeb86c0a02d824abe2c1d586ed5a020909784a8c2cb8398ed2d2abe",
)
_ARMS = ("position", "sqrt", "game")
Json = dict[str, Any]


def _need(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(f"registered replay: {why}")


def _check(actual: Json, **fields: Any) -> None:
    for key, expected in fields.items():
        _need(actual[key] == expected and type(actual[key]) is type(expected), f"mismatch in {key}")


def _read(path: Path) -> tuple[Json, str]:
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _sources(srcs: list[Json], arch: Json) -> tuple[list[Json], str, Path]:
    _need(len(srcs) == len(COLLECT_SHAS), "source count")
    root = Path(srcs[0]["store"]).parents[3]
    initial = root / "run_VA/loop/gen_0050/train/model.pt"
    _need(sha256_file(initial) == INIT_SHA, "changed VA50")
    records: list[Json] = []
    games = []
    split = hashlib.sha256()
    for j, (src, pin) in enumerate(zip(srcs, COLLECT_SHAS, strict=True)):
        store = root / f"run_VS3/loop/gen_{51 + j:04d}/collect"
        _need(src["index"] == j and src["store"] == store and store.resolve() == store, "source order or path")
        record, game_ids = rp.check_source(store, arch=arch, holdout_frac=0.05)  # rehash every sealed output
        games.append(game_ids)
        _check(record, manifest_sha256=pin, source_generation=51 + j, label=src["label"],
               holdout_frac=src["holdout_frac"], holdout_frac_from=src["holdout_frac_from"])
        shards = generation_shards(store)
        ids = np.concatenate([shard_row_meta(shard)["game_id"] for shard in shards])
        held = np.fromiter((is_holdout_game(int(g), 0.05) for g in ids), dtype=bool, count=len(ids))
        _need(src["shards"] == shards and np.array_equal(src["table"].game_id, ids)
              and src["held"].dtype == np.bool_ and np.array_equal(src["held"], held), "row or holdout identity")
        _check(src["table"].record, games_jsonl="rows match")
        split.update(bytes.fromhex(pin))
        split.update(held.tobytes())
        times = 1 if j == len(srcs) - 1 else 2
        records.append(dict(index=j + 1, **record, planned_presentations=times, holdout_presented=0,
                            presentations_histogram={str(times): record["trainable_rows"]}))
    rp.refuse_overpresentation(records, games, [r["planned_presentations"] for r in records])
    return records, split.hexdigest(), initial


def _presentations(train: Json, window: Json, pairs: np.ndarray, expected: list[np.ndarray]) -> Json:
    """Check load_window + plan_batches order. The trainer seals mirror metadata, no per-row mirror draws."""
    config, summary = train["config"], train["summary"]
    settings = config["settings"]
    seed = seed_for(settings["seed"], "train", window["window"])
    _check(train["seeds"], base=settings["seed"], train=seed, global_seed_realised=seed & 0xFFFFFFFF)
    order = np.random.default_rng(seed).permutation(len(pairs))
    _need(np.array_equal(pairs, np.concatenate(expected)[order]), "training rows or order")
    rule, prob, accum = settings["mirror_rule"], settings["mirror_prob"], settings["accum_steps"]
    for actual in (config["realised"], window["realised"]):
        _check(actual, mirror_rule=rule, mirror_prob=prob, accum_steps=accum)
    _check(summary["mirror"], rule=rule, prob=prob, counted_over="presented", rows=len(pairs), sl_rows=0,
           served_batches_by_rule={rule: summary["updates"] * accum})
    _check(summary["rows_per_optimizer_step"], steps=summary["updates"], rows=len(pairs))
    _check(window["realised"], rows_per_optimizer_step=summary["rows_per_optimizer_step"])
    metadata = {"seeds": train["seeds"], "mirror": summary["mirror"], "steps": summary["rows_per_optimizer_step"]}
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {"ordered_rows_sha256": hashlib.sha256(pairs.astype("<i8", copy=False).tobytes()).hexdigest(),
            "augmentation_metadata_sha256": hashlib.sha256(encoded).hexdigest()}


def _window(run: Path, arm: str, index: int, window: Json, srcs: list[Json], records: list[Json],
            settings: Json, previous: str, git: Json) -> tuple[str, str, Json]:
    directory = run / f"gen_{index:04d}"
    path = directory / "train"
    train, _ = _read(path / "manifest.json")
    _check(train, stage="train", generation=index, git=git)
    _check(train["config"], settings=settings)
    _check(train["inputs"]["init_checkpoint"], sha256=previous)
    summary, outputs = train["summary"], train["outputs"]
    if index > 1:
        _check(train["inputs"]["prev_trainer_checkpoint"], sha256=previous)
        _check(summary, optimizer_continued=True)
    else:
        _need(summary["optimizer_from_init_checkpoint"]["state_entries"] > 0, "fresh optimizer")
    gens = list(range(max(1, index - 1), index + 1))
    rows = sum(records[g - 1]["trainable_rows"] for g in gens)
    _check(summary, window_generations=gens, sampling="scheduled_exact_once", window_rows=rows, drawn_rows=rows,
           holdout_rows=records[index - 1]["holdout_rows"])
    _need(summary["updates"] > 0 and summary["end_step"] - summary["start_step"] == summary["updates"], "steps")
    raw, avg = outputs["model"]["sha256"], outputs["model_avg"]["sha256"]
    _check(window, window=index, source_indices=gens, sources=[records[g - 1]["label"] for g in gens],
           updates=summary["updates"], planned_updates=summary["updates"], rows_presented=rows, model_sha256=raw,
           start_step=summary["start_step"], end_step=summary["end_step"], holdout_rows=summary["holdout_rows"])
    cap = settings["value_rows_per_game"]
    _check(window["realised"], seed_base=settings["seed"], value_game_weighting=arm, value_rows_per_game=cap)
    if cap:
        _check(summary["value_rows"], value_rows_per_game=cap)
    else:
        _check(summary, value_rows=None)
    _check(window["realised"]["weight_average"], sha256=avg)
    _check(summary["weight_average"], sha256=avg)
    presented = path / "presented.npz"
    _check(outputs["presented"], sha256=sha256_file(presented))
    with np.load(presented, allow_pickle=False) as ledger:
        group, row = ledger["gen"], ledger["row"]
        _need(ledger["sl_rows"].size == 0 and ledger["sl_start"].item() == ledger["sl_end"].item() == 0,
              "unexpected supervised rows")
    _need(group.shape == row.shape == (rows,) and group.dtype.kind == row.dtype.kind == "i", "row ledger")
    load_order: list[np.ndarray] = []
    verification: Json = {}
    for g in gens:
        src = srcs[g - 1]
        expected = np.flatnonzero(~src["held"])
        load_order.append(np.column_stack((np.full_like(expected, g), expected)))
        verification[str(g)] = dict(src["table"].record, train_rows=len(expected),
                                    train_games=records[g - 1]["games"] - records[g - 1]["holdout_games"])
        ref, digest = _read(run / f"gen_{g:04d}/collect/manifest.json")
        _check(train["inputs"][f"gen_{g:04d}"], sha256=digest)
        _check(ref[rp.OFF_POLICY_REPLAY], source_index=g, path=str(src["store"]), manifest_sha256=COLLECT_SHAS[g - 1])
    if arm == "position":
        _need("value_game_weighting" not in summary, "unexpected game weighting")
    else:
        weight = summary["value_game_weighting"]
        _check(weight, scheme=arm, verification=verification)
        mean = weight["realised_mean_weight"]
        _need(type(mean) is float and math.isclose(mean, 1.0, rel_tol=1e-4), "mean weight")
    return raw, avg, _presentations(train, window, np.column_stack((group, row)), load_order)


def verify_replays(srcs: list[Json], models: dict[str, str], *, control: str, role: str) -> Json:
    """Bind all registered contenders to complete replays and the exact evaluation split. Fail before inference."""
    labels = _ARMS + (("cap8",) if "cap8" in models else ())
    _need(control == "position" and set(models) == set(labels), "arm names or control")
    _need(role in ("average", "raw"), "role")
    key = "model_avg" if role == "average" else "model"
    try:
        records, split, initial = _sources(srcs, _read(Path(models[control]).parent / rp.REPLAY_MANIFEST)[0]["arch"])
        arms: Json = {}
        common: Json = {}
        for label in labels:
            arm, cap = ("position", 8) if label == "cap8" else (label, 0)
            model = Path(models[label]).absolute()
            _need(model.name == key + ".pt" and model.resolve() == model, "unexpected model role or link")
            out = model.parent
            run = out / rp.REPLAY_RUN
            replay, digest = _read(out / rp.REPLAY_MANIFEST)
            _check(replay, schema="SIMPLE_RL_REPLAY_V1", off_policy_replay=True, run_dir=str(run),
                   init_model_sha256=INIT_SHA, sources=records, realised_differs=[])
            _check(replay["weights"], plays="model_avg.pt")
            flags = replay["flags"]
            _check(flags["init_checkpoint"]["realised"], path=str(initial), sha256=INIT_SHA)
            _check(flags["allow_busy_gpu"], given=None, realised="OK")
            _check(flags["sources_file"], realised=[r["path"] for r in records])
            _check(flags["value_game_weighting"], requested=arm, realised=arm)
            _check(flags["value_rows_per_game"], requested=cap, realised=cap)
            settings = replay["settings_requested"]
            _check(settings, seed=2026121501, presentations=2, holdout_frac=0.05, device="cuda",
                   optimizer_state="continue", init_optimizer_state="checkpoint", warmup_steps=0,
                   value_rows_per_game=cap)
            plain = dict(settings, value_rows_per_game=0)
            if arm == "position":
                _need("value_game_weighting" not in plain, "control setting")
            else:
                _need(plain.pop("value_game_weighting") == arm, "swapped arm")
            _check(replay["git"], dirty=False)
            _need(bool(replay["git"]["sha"]), "missing revision")
            windows = replay["windows"]
            _need(len(windows) == len(srcs), "missing phase")
            presentations = []
            raw, avg = INIT_SHA, ""
            for i, window in enumerate(windows, 1):
                if i > 1:
                    _check(window, start_step=windows[i - 2]["end_step"])
                raw, avg, evidence = _window(run, arm, i, window, srcs, records, settings, raw, replay["git"])
                presentations.append(evidence)
            schedule = [w["updates"] for w in windows]
            _check(replay["totals"], windows=len(srcs), updates=sum(schedule),
                   rows_presented=sum(w["rows_presented"] for w in windows))
            identity = {"settings": plain, "updates": schedule, "realised_differs": replay["realised_differs"],
                        "arch": replay["arch"], "git": replay["git"], "presentations": presentations}
            if not common:
                common = identity
            _need(identity == common, "arms differ beyond weighting")
            for name, expected in (("model", raw), ("model_avg", avg)):
                _check(replay["outputs"][name], path=str(out / (name + ".pt")), sha256=expected)
            h = sha256_file(model)
            _check(replay["outputs"][key], sha256=h)
            arms[label] = {"replay_sha256": digest, "model_sha256": h}
        _need(len({v["model_sha256"] for v in arms.values()}) == len(arms), "repeated contender")
        return {**common, "role": role, "arms": arms, "init_sha256": INIT_SHA,
                "sources": records, "split_sha256": split}
    except (OSError, KeyError, TypeError, AttributeError, IndexError, EOFError) as exc:
        raise ValueError(f"registered replay: incomplete or malformed record ({exc})") from exc
