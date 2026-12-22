#!/usr/bin/env python3
"""Offline screen for per-game value weighting (``--value-game-weighting``; docs/experiments/
2026-12-15-rl-scratch-value-game-length-weighting.md).

``train-flags`` (CPU, reads only): the train flags a run pinned in its run_config.json, one argument per line, so
every replay arm trains with exactly the recipe that produced the replayed collects. The flags an arm sets itself
(``--value-game-weighting``, ``--init-optimizer-state``, ``--warmup-steps``) are left out, along with the unpinned
row-packing option. Changes to train flags require ``--accept-changes`` and verified VS3 train manifests.
The written flags are parsed back and must reproduce every pinned value.

``weights`` (CPU, reads only): verify the game ids and row counts of every source collect in a replay sources file
against their shards and games.jsonl, and report how ``position`` / ``sqrt`` / ``game`` move the value term's weight
by game length, row outcome, game result and opponent, over the sources' TRAIN rows (the held-out games excluded, as
the replay trains them). Each phase also records its own window's report in its train metrics.json.

``eval``: value loss and calibration of each model on the SAME held-out whole games of the sources (never presented
by any replay arm), against the game outcome, row-weighted and game-weighted, by short / long game (split at the
median value rows per game), length bin, row outcome, game result and opponent; and each arm minus the control on
the same rows, with a game-cluster bootstrap, plus an exploratory comparison. Only ``--registered`` verifies the
replay lineage and reports a registered verdict. Needs torch for one inference pass.

    python scripts/value_game_weighting_screen.py train-flags --run-config RUN/run_config.json --out flags.txt
    python scripts/value_game_weighting_screen.py weights --sources-file SOURCES --out weights.json
    python scripts/value_game_weighting_screen.py eval --sources-file SOURCES --control position \\
        --model position=OUT_POS/model.pt --model sqrt=OUT_SQRT/model.pt --model game=OUT_GAME/model.pt \\
        --device cuda --out eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.simple_rl import game_weighting as gw

VALUE_KEYS = ("wdl_target", "is_network_turn", "is_selfplay", "has_is_selfplay")


def _source_tables(sources: list[Path]) -> list[dict[str, Any]]:
    """Per source: its verified game table and its games' holdout mask (the source run's own split)."""
    from chess_anti_engine.simple_rl import replay as rp
    from chess_anti_engine.simple_rl.collect import generation_shards
    from chess_anti_engine.simple_rl.common import is_holdout_game

    out = []
    for i, store in enumerate(sources):
        table = gw.collect_games(store)
        frac, frac_from = rp.source_holdout_frac(store)
        ids = np.unique(table.game_id)
        held_ids = {int(g) for g in ids if is_holdout_game(int(g), float(frac))}
        held = np.fromiter((int(g) in held_ids for g in table.game_id), dtype=bool, count=table.game_id.size)
        out.append({"index": i, "store": store, "label": rp.source_label(store), "table": table,
                    "shards": generation_shards(store), "holdout_frac": float(frac), "holdout_frac_from": frac_from,
                    "held": held})
    return out


def _load(src: dict[str, Any], *, held: bool, keys: tuple[str, ...]) -> dict[str, Any]:
    from chess_anti_engine.simple_rl.collect import gather_rows

    mask = src["held"] if held else ~src["held"]
    sizes = np.bincount(src["table"].shard, minlength=len(src["shards"]))
    group, start = [], 0
    for shard, n in zip(src["shards"], sizes, strict=True):
        group.append((shard, mask[start:start + int(n)]))
        start += int(n)
    if start != mask.size:
        raise gw.GameTableRefused(f"{src['label']}: shard row counts do not add up to the game table")
    (gathered,) = gather_rows([group], keys=keys)
    rows: dict[str, Any] = dict(gathered)
    count = int(mask.sum())
    for name, x in rows.items():
        if not name.startswith("_") and (x.ndim == 0 or len(x) != count or not np.isfinite(x).all()):
            raise ValueError(f"{src['label']}: invalid row count or nonfinite {name}")
    rows["_game_id"] = src["table"].key[mask]
    return rows


def _combine(srcs: list[dict[str, Any]], parts: list[dict[str, Any]]) -> dict[str, Any]:
    source = np.concatenate([np.full(p["_game_id"].size, s["index"], np.int64) for s, p in zip(srcs, parts,
                                                                                                 strict=True)])
    gid = np.concatenate([p["_game_id"] for p in parts])
    game, game_src, game_ids = gw.dense_game_index(source, gid)
    lines = [gw.game_line(srcs[int(s)]["table"].games_jsonl, int(g))
             for s, g in zip(game_src, game_ids, strict=True)]
    gw.refuse_cross_source_games(game_src, game_ids, labels=[s["label"] for s in srcs], lines=lines)
    value = gw.binary_mask(np.concatenate([p["is_network_turn"] for p in parts]), len(gid))
    target = gw.wdl_targets(np.concatenate([p["wdl_target"] for p in parts]), len(gid))
    has_sp = np.concatenate([np.asarray(p.get("has_is_selfplay", np.zeros(p["_game_id"].size)), dtype=bool)
                             for p in parts])
    selfplay = (np.concatenate([np.asarray(p["is_selfplay"], dtype=bool) for p in parts]) if has_sp.all() else None)
    n_games = int(game_ids.size)
    n = gw.value_rows_per_game(game, value, n_games)
    opponent, result = gw.game_result_classes(game, n_games, is_value_row=value, wdl_target=target,
                                              is_selfplay=selfplay, games_jsonl_rows=lines)
    return {"game": game, "value": value, "target": target, "n": n, "opponent": opponent, "result": result,
            "game_source": game_src, "game_ids": gw.stored_game_ids(game_ids, lines)}


def cmd_weights(a: argparse.Namespace) -> int:
    from chess_anti_engine.simple_rl import replay as rp

    if a.value_rows_per_game < 0 or (a.registered and a.value_rows_per_game not in (0, 8)):
        raise SystemExit("the cap must be nonnegative, and 0 or 8 for the registered screen")
    stores = rp.read_sources_file(Path(a.sources_file))
    if a.registered:
        _registered_recipe(stores, Path(a.sources_file), preflight=True, cap8=a.value_rows_per_game == 8)
        print("no cap pinned")
    srcs = _source_tables(stores)
    if a.registered and any(s["table"].record["games_jsonl"] != "rows match" for s in srcs):
        raise SystemExit("registered sources need complete games.jsonl row counts")
    parts = [_load(s, held=False, keys=VALUE_KEYS) for s in srcs]
    c = _combine(srcs, parts)
    extra = {} if a.value_rows_per_game <= 0 else {
        f"cap{a.value_rows_per_game}": cap_weights(srcs, c["value"], a.value_rows_per_game)}
    report = gw.weight_report(c["game"], is_value_row=c["value"], wdl_target=c["target"], n_per_game=c["n"],
                              opponent=c["opponent"], result=c["result"], extra=extra)
    n = c["n"][c["n"] > 0]
    out = {"schema": "VALUE_GAME_WEIGHTING_WEIGHTS_V1", "sources_file": str(a.sources_file),
           "sources": [{"label": s["label"], "path": str(s["store"]), "holdout_frac": s["holdout_frac"],
                        "holdout_frac_from": s["holdout_frac_from"], "verification": s["table"].record,
                        "train_rows": int((~s["held"]).sum()), "holdout_rows": int(s["held"].sum())} for s in srcs],
           "train_games": int(n.size), "value_rows_per_game": {
               "min": int(n.min()), "median": float(np.median(n)), "mean": float(n.mean()), "max": int(n.max())},
           "normalisers": {s: gw.scheme_weights(c["game"], c["value"], c["n"], s)[1] for s in gw.VALUE_GAME_WEIGHTINGS},
           "value_rows_per_game_cap": None if not extra else {
               "r": a.value_rows_per_game, "chosen_value_rows": int((next(iter(extra.values())) > 0).sum()),
               "value_rows": int(c["value"].sum())},
           "report": report,
           "note": "over every source's train rows at once; each replay window normalises over its own rows and "
                   "records its own report (train metrics.json summary.value_game_weighting)"}
    Path(a.out).write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n")
    _print_weights(out)
    return 0


def cap_weights(srcs: list[dict[str, Any]], value: np.ndarray, r: int) -> np.ndarray:
    """``--value-rows-per-game r``'s weights over the sources' train rows, in ``_combine``'s row order: the rows
    learn.value_row_choice picks (r per game, chosen over each collect's rows, as the trainer chooses over each
    generation's), on value rows only, scaled to mean 1 over the value rows (the trainer's 1 / f, here over the whole
    replay rather than one phase)."""
    from chess_anti_engine.simple_rl.learn import value_row_choice

    chosen = np.concatenate([value_row_choice(s["table"].game_id, s["table"].ply, r)[~s["held"]] for s in srcs])
    w = (chosen & np.asarray(value, dtype=bool)).astype(np.float64)
    if not w.any():
        raise SystemExit(f"--value-rows-per-game {r}: no value row was chosen")
    return w * (float(np.asarray(value, dtype=bool).sum()) / float(w.sum()))


def _print_weights(out: dict[str, Any]) -> None:
    rep = out["report"]
    print(f"{out['train_games']} train games, {rep['value_rows']} value rows; value rows per game "
          f"{out['value_rows_per_game']}")
    for dim in ("length", "row_outcome", "opponent", "game_result"):
        print(f"\nweight share by {dim}:")
        print(f"  {'group':<22}{'games':>7}{'rows':>9}" + "".join(f"{s:>10}" for s in rep["schemes"]))
        for key, g in rep["by"][dim].items():
            print(f"  {key:<22}{g['games']:>7}{g['value_rows']:>9}"
                  + "".join(f"{g['weight_share'][s]:>10.3f}" for s in rep["schemes"]))
    print("\nmean outcome target (win - loss, side to move):")
    for key, v in rep["mean_outcome_target"].items():
        print(f"  {key:<22}" + "".join(f"{s}={'-' if x is None else f'{x:+.3f}'}  " for s, x in v.items()))
    print("Kish effective rows:", {s: round(x) for s, x in rep["kish_effective_rows"]["all"].items()})


def _length_split(n: np.ndarray, game: np.ndarray, value: np.ndarray) -> dict[str, np.ndarray]:
    med = float(np.median(n[n > 0]))
    labels = gw.length_bin_labels()
    bins = gw.length_bin(np.maximum(n[game], 1))
    out = {f"short (value rows <= {med:g})": value & (n[game] <= med),
           f"long (value rows > {med:g})": value & (n[game] > med)}
    out.update({f"length {labels[i]}": value & (bins == i) for i in range(len(labels))})
    return out


def _registered_evaluator(a: argparse.Namespace, producer: dict[str, Any]) -> dict[str, Any]:
    from chess_anti_engine.simple_rl.common import git_identity

    git = git_identity()
    if not git["sha"] or git["dirty"] or git != producer:
        raise SystemExit("registered screen requires the same clean revision as all replays")
    if a.batch != 1024 or a.device != "cuda" or a.allow_busy_gpu:
        raise SystemExit("registered screen requires --device cuda, --batch 1024 and the normal GPU gate")
    return {"git": git, "device": a.device, "batch": a.batch, "seed": a.seed, "bootstrap": a.bootstrap}


def _save_logits(path: Path, srcs: list[dict[str, Any]], combined: dict[str, Any],
                 logits: dict[str, Any]) -> str:
    """Retain every held-out row, including masked plies, in replay source and shard order."""
    from chess_anti_engine.simple_rl.common import sha256_file

    game = combined["game"]
    ply = np.concatenate([s["table"].ply[s["held"]] for s in srcs])
    with path.open("xb") as f:
        np.savez(f, source=combined["game_source"][game], game_id=combined["game_ids"][game],
                 ply=ply, value=combined["value"], target=combined["target"], **logits)
    return sha256_file(path)


def cmd_eval(a: argparse.Namespace) -> int:
    from chess_anti_engine.simple_rl import replay as rp
    from chess_anti_engine.simple_rl.learn import _forward
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint
    from chess_anti_engine.utils.gpu_gate import require_gpu_idle

    models: dict[str, str] = {}
    for spec in a.model:
        name, _, path = spec.partition("=")
        if not name or not path or name in models:
            raise SystemExit("each --model needs a unique NAME=CHECKPOINT")
        models[name] = path
    if len(models) < 2 or a.batch <= 0 or a.bootstrap <= 0 or a.seed < 0:
        raise SystemExit("need two or more models, positive --batch and --bootstrap and a nonnegative --seed")
    required = set(gw.VALUE_GAME_WEIGHTINGS)
    if a.registered and (a.control != "position" or set(models) not in (required, required | {"cap8"})
                         or a.bootstrap != 2000 or a.seed != 0):
        raise SystemExit("registered screen needs position vs sqrt and game (optional cap8), 2000 replicates and seed 0")
    out_path = Path(a.out)
    if a.registered and (out_path.suffix != ".json" or out_path.exists() or out_path.with_suffix(".npz").exists()):
        raise SystemExit("registered evaluation needs fresh .json and .npz outputs")
    if a.registered and a.allow_busy_gpu:
        raise SystemExit("registered screen requires the normal GPU gate")
    if a.control not in models:
        raise SystemExit(f"--control {a.control!r} is not one of the --model names {sorted(models)}")
    # GPU launch gate (docs/operations.md): never beside a running GPU job; "cpu" passes.
    gate = require_gpu_idle("value_game_weighting_screen", allow_reason=a.allow_busy_gpu, device=a.device)
    stores = rp.read_sources_file(Path(a.sources_file))
    srcs = _source_tables(stores)
    evidence = None
    if a.registered:
        from chess_anti_engine.simple_rl.weighting_custody import verify_replays

        _, expected = _registered_recipe(stores, Path(a.sources_file))
        try:
            evidence = verify_replays(srcs, models, control=a.control, role=a.registered)
        except ValueError as exc:
            raise SystemExit(f"registered screen refused: {exc}") from exc
        if evidence["settings"] != expected:
            raise SystemExit("replay settings differ from the sealed VS3 recipe and registered overrides")
        if gate.status != "OK":
            raise SystemExit("registered evaluation requires a fresh GPU admission")
        evidence["evaluator"] = dict(_registered_evaluator(a, evidence["git"]), gate=gate.status)
    loaded = {name: load_model_from_checkpoint(Path(p), device=a.device) for name, p in models.items()}
    parts, logits = [], {name: [] for name in models}
    for s in srcs:
        rows = _load(s, held=True, keys=("x", *VALUE_KEYS))
        for name, model in loaded.items():
            logits[name].append(_forward(model, rows["x"], a.device, batch=int(a.batch))[1] if rows["x"].shape[0]
                                else np.zeros((0, 3), np.float32))
        del rows["x"]
        parts.append(rows)
    c = _combine(srcs, parts)
    scores = {name: np.concatenate(v) for name, v in logits.items()}
    metrics = {name: gw.row_value_metrics(v, c["target"]) for name, v in scores.items()}
    game, value = c["game"], c["value"]
    if not value.any():
        raise SystemExit("no held-out value rows")
    groups: dict[str, np.ndarray] = {"all": value}
    groups.update(_length_split(c["n"], game, value))
    for i, o in enumerate(gw.ROW_OUTCOMES):
        groups[f"row outcome {o}"] = value & (c["target"] == i)
    for key in sorted({str(x) for x in c["opponent"]}):
        groups[f"opponent {key}"] = value & (c["opponent"][game] == key)
    for key in sorted({f"{o}/{r}" for o, r in zip(c["opponent"], c["result"], strict=True)}):
        groups[f"result {key}"] = value & (np.asarray(c["opponent"] + "/" + c["result"], dtype=object)[game] == key)
    table = {g: {name: {how: gw.calibration_summary(game, m, metrics[name], how) for how in ("row", "game")}
                 for name in models} for g, m in groups.items()}
    paired = {name: {g: gw.paired_bootstrap(game, m, metrics[name], metrics[a.control], replicates=int(a.bootstrap),
                                            seed=int(a.seed)) for g, m in groups.items()}
              for name in models if name != a.control}
    verdicts = {name: gw.screen_verdict(p["all"]) for name, p in paired.items()}
    out: dict[str, Any] = {"schema": "VALUE_GAME_WEIGHTING_EVAL_V1", "sources_file": str(a.sources_file),
           "models": {name: str(Path(p).resolve()) for name, p in models.items()}, "control": a.control,
           "sources": [{"label": s["label"], "holdout_frac": s["holdout_frac"], "holdout_rows": int(s["held"].sum()),
                        "verification": s["table"].record} for s in srcs],
           "heldout_games": int((c["n"] > 0).sum()), "heldout_value_rows": int(value.sum()),
           "target": "game outcome (wdl_target), network-turn rows; not the blended training target",
           "metrics": table, "paired_vs_control": paired,
           "screen_rule": {"promising": "game-weighted dNLL upper 95% < 0 and row-weighted dNLL upper 95% < "
                                        f"{gw.SCREEN_ROW_NLL_TOLERANCE}",
                           "harmful": f"row-weighted dNLL lower 95% > {gw.SCREEN_ROW_NLL_TOLERANCE}",
                           "otherwise": "NEUTRAL"}}
    if evidence is not None:
        out.update(custody=evidence, registered_role=a.registered, screen_verdict=verdicts,
                   logits_sha256=_save_logits(out_path.with_suffix(".npz"), srcs, c, scores))
    else:
        out["exploratory_verdict"] = verdicts
    with out_path.open("x" if evidence is not None else "w") as stream:
        stream.write(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n")
    for name, p in paired.items():
        print(f"{a.registered or 'exploratory'} {name} - {a.control}: {verdicts[name]}")
        for g in groups:
            q = p[g]
            if "nll" not in q:
                continue
            r, gg = q["nll"]["row_weighted"], q["nll"]["game_weighted"]
            print(f"  {g:<34} dNLL row {r['diff']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]  "
                  f"game {gg['diff']:+.4f} [{gg['ci95'][0]:+.4f}, {gg['ci95'][1]:+.4f}]")
    return 0


ARM_SET_TRAIN_FLAGS = ("value_game_weighting", "init_optimizer_state", "warmup_steps")


def _loop_module() -> Any:
    import importlib.util

    path = Path(__file__).resolve().parent / "simple_rl_loop.py"
    spec = importlib.util.spec_from_file_location("simple_rl_loop", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def train_flags(run_config: dict[str, Any], *, verified_changes: bool = False) -> list[str]:
    """The pinned train flags of a run_config.json as an argument list (see ``train-flags``)."""
    loop = _loop_module()
    p = argparse.ArgumentParser(add_help=False)
    loop._train_args(p)
    # Execution-only train flags (e.g. --pack-window-rows) are never pinned: run_config.json does not record them,
    # so they are left to the replay's own defaults and listed in the output, not guessed.
    actions = [a for a in p._actions if a.option_strings and a.dest not in ARM_SET_TRAIN_FLAGS
               and a.dest not in loop.RUN_CONFIG_EXEMPT]
    dests = {a.dest for a in actions}
    touched = sorted({k for c in run_config.get("changes", []) for k in c.get("diff", {}) if k in dests})
    if touched and not verified_changes:
        raise SystemExit(f"train-flags: the run's recorded changes touch train flag(s) {touched}; read its "
                         "run_config.json 'changes' and pass --accept-changes with --registered-sources")
    pinned = {**loop.ADDED_SINCE_PINNING, **run_config["settings"]}
    argv: list[str] = []
    for act in actions:
        flag = next(o for o in act.option_strings if o.startswith("--"))
        if act.dest not in pinned:
            raise SystemExit(f"train-flags: {act.dest} is in neither the run_config nor ADDED_SINCE_PINNING")
        v = pinned[act.dest]
        if isinstance(act, argparse._StoreTrueAction):
            if v:
                argv.append(flag)
        elif v is None:
            if act.default is not None:
                raise SystemExit(f"train-flags: {act.dest} is None but {flag} defaults to {act.default!r}")
        elif isinstance(v, (list, dict)):
            raise SystemExit(f"train-flags: {act.dest} = {v!r} cannot be written as {flag}")
        else:
            argv += [flag, str(v)]
    back = vars(p.parse_args(argv))
    wrong = {d: (pinned[d], back[d]) for d in dests if back[d] != pinned[d]}
    if wrong:
        raise SystemExit(f"train-flags: the written flags do not reproduce the pinned values: {wrong}")
    return argv


def _check_train_seals(stores: list[Path], expected: dict[str, Any], init_sha: str) -> None:
    """Compare the complete source recipe, before any replay-specific overrides."""
    if len(stores) != 10:
        raise SystemExit("need VS3 generations 51 through 60")
    for g, store in enumerate(stores, 51):
        record = json.loads((store.parent / "train" / "manifest.json").read_text())
        if (record["stage"] != "train" or record["generation"] != g
                or record["config"]["settings"] != expected):
            raise SystemExit(f"VS3 generation {g}: train settings disagree with the pinned recipe")
        if g == 51 and any(record["inputs"][k]["sha256"] != init_sha
                           for k in ("init_checkpoint", "prev_trainer_checkpoint")):
            raise SystemExit("generation 51 did not restore VA50 weights and trainer state")


def _registered_recipe(stores: list[Path], sources_file: Path, *, preflight: bool = False,
                       cap8: bool = False) -> tuple[list[str], dict[str, Any]]:
    from chess_anti_engine.simple_rl.common import sha256_file
    from chess_anti_engine.simple_rl.learn import recorded_settings
    from chess_anti_engine.simple_rl.weighting_custody import COLLECT_SHAS, INIT_SHA

    run = stores[0].parent.parent
    if (run.parts[-2:] != ("run_VS3", "loop") or
            stores != [run / f"gen_{g:04d}" / "collect" for g in range(51, 61)]):
        raise SystemExit("expected the ordered VS3 sources 51 through 60")
    for store, sha in zip(stores, COLLECT_SHAS, strict=True):
        if sha256_file(store / "manifest.json") != sha:
            raise SystemExit(f"changed collect manifest: {store}")
    cfg_path = run / "run_config.json"
    if sha256_file(cfg_path) != "05cb5c2d910b29a95f26476b3ca71fd8a76c1c586c26756412b5d78dc4255c48":
        raise SystemExit("changed VS3 run configuration")
    cfg = json.loads(cfg_path.read_text())
    pinned = cfg["settings"]
    init = run.parent.parent / "run_VA/loop/gen_0050/train/model.pt"
    if (json.loads(init.with_name("manifest.json").read_text())["outputs"]["model"]["sha256"] != INIT_SHA
            or sha256_file(init) != INIT_SHA):
        raise SystemExit("VA50 raw checkpoint disagrees with the registered digest")
    flags = train_flags(cfg, verified_changes=True)
    loop = _loop_module()
    base = ["replay", "--sources-file", str(sources_file), "--out-dir", ".", "--init-checkpoint", str(init),
            "--device", pinned["device"], *flags]
    # Reconstruct the source TrainSettings, including aliases and parsed snapshot lists.
    original = loop.parser().parse_args([*base, "--seed", str(pinned["seed"]), "--warmup-steps",
                                         str(pinned["warmup_steps"]), "--init-optimizer-state", pinned["init_optimizer_state"]])
    expected = json.loads(json.dumps(recorded_settings(loop.train_settings(original, run)), allow_nan=False))
    _check_train_seals(stores, expected, INIT_SHA)
    if expected["value_rows_per_game"] != 0:
        raise SystemExit("registered control must have no cap")
    position: dict[str, Any] = {}
    arms = [*gw.VALUE_GAME_WEIGHTINGS, "cap8"] if cap8 else gw.VALUE_GAME_WEIGHTINGS
    for arm in arms:
        overrides = ["--value-rows-per-game", "8"] if arm == "cap8" else ["--value-game-weighting", arm]
        args = loop.parser().parse_args([*base, "--seed", "2026121501", "--warmup-steps", "0",
                                         "--init-optimizer-state", "checkpoint", *overrides])
        settings = loop.train_settings(args, run)
        if arm == "position":
            position = json.loads(json.dumps(recorded_settings(settings), allow_nan=False))
            if preflight:
                # These constraints and the source/row schedule are common to all arms.
                loop._refuse_replay_settings(settings, str(init))
                loop.replay_plan(args, settings)
    return flags, position


def cmd_train_flags(a: argparse.Namespace) -> int:
    from chess_anti_engine.simple_rl.replay import read_sources_file

    if a.accept_changes:
        if not a.registered_sources:
            raise SystemExit("--accept-changes requires --registered-sources to verify the train manifests")
        sources_file = Path(a.registered_sources)
        stores = read_sources_file(sources_file)
        if Path(a.run_config).resolve() != stores[0].parent.parent / "run_config.json":
            raise SystemExit("run configuration and source run differ")
        argv, _ = _registered_recipe(stores, sources_file)
    else:
        if a.registered_sources:
            raise SystemExit("review the train history and explicitly pass --accept-changes")
        argv = train_flags(json.loads(Path(a.run_config).read_text()))
    Path(a.out).write_text("".join(x + "\n" for x in argv))
    print(" ".join(argv))
    print(f"left out: the arm's own {list(ARM_SET_TRAIN_FLAGS)}; unpinned (execution-only) train flags at their "
          f"defaults: {sorted(d for d in _loop_module().RUN_CONFIG_EXEMPT if d in _train_dests())}", file=sys.stderr)
    return 0


def _train_dests() -> set[str]:
    p = argparse.ArgumentParser(add_help=False)
    _loop_module()._train_args(p)
    return {a.dest for a in p._actions if a.option_strings}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train-flags", help="a run's pinned train flags, one argument per line (CPU)")
    t.add_argument("--run-config", required=True, help="the run's run_config.json")
    t.add_argument("--accept-changes", action="store_true",
                   help="accept VS3's changed train flags only after verifying all ten source train manifests")
    t.add_argument("--registered-sources", help="ordered VS3 replay sources required for --accept-changes")
    t.add_argument("--out", required=True, help="one argument per line (bash: mapfile -t FLAGS < OUT)")
    w = sub.add_parser("weights", help="verify game ids / counts and report the three schemes' weights (CPU)")
    w.add_argument("--sources-file", required=True, help="the replay's ordered sources file")
    w.add_argument("--value-rows-per-game", type=int, default=0, metavar="R",
                   help="also report the existing cap --value-rows-per-game R (the optional comparison arm); "
                        "0 (default) = leave it out")
    w.add_argument("--registered", action="store_true", help="check VS3, VA50 and replay feasibility on CPU")
    w.add_argument("--out", required=True)
    e = sub.add_parser("eval", help="held-out whole-game value loss and calibration, arms vs the control")
    e.add_argument("--sources-file", required=True, help="the replay's ordered sources file (held-out games)")
    e.add_argument("--model", action="append", required=True, metavar="NAME=CHECKPOINT")
    e.add_argument("--control", required=True, help="the NAME of the unchanged (position) arm")
    e.add_argument("--device", default="cpu")
    e.add_argument("--registered", choices=("average", "raw"), help="require the registered replay evidence")
    e.add_argument("--batch", type=int, default=1024)
    e.add_argument("--bootstrap", type=int, default=2000, help="game-cluster bootstrap replicates")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", required=True)
    from chess_anti_engine.utils.gpu_gate import add_allow_busy_gpu_argument
    add_allow_busy_gpu_argument(e)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    return {"train-flags": cmd_train_flags, "weights": cmd_weights, "eval": cmd_eval}[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
