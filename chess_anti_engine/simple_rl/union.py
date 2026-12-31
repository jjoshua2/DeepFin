"""Offline union: one sealed collect whose rows are those of two or more sealed collects.

Why. The exact-once trainer trains one generation's collect per phase, and an arm
references exactly one source collect (``reference.py``). A pooled generation --
one network trained once over the rows of several collects -- needs those rows
in ONE sealed collect. This module writes it, the way ``retarget`` writes a
rebuilt one: a full run dir (``gen_0000`` copied, so an arm's generation-0 check
passes) whose ``gen_<g>/collect`` holds a copy of every source shard, renumbered
in source order, with its row-meta sidecar byte-identical, plus ``games.jsonl``
and ``starts.txt`` concatenated in source order. Nothing is rebuilt: every
array, row and game id is the source's.

Game ids are NOT remapped. A simple-RL game id is the content hash of the game
(``selfplay.finalize._stable_game_id``: opening, start FEN, moves, result,
length), so two collects share an id exactly when they played the identical
game, and every reader keyed by it -- the held-out split (``is_holdout_game``),
the probe (the first trained generation's held-out rows), ``value_row_choice``
-- then treats the identical game identically. Each source's held-out split is
therefore exactly the games it held out in its own generation, and an identical
game can never be trained on from one source while held out from another. The
union records how many ids occur in more than one source; their copies are KEPT
(each copy's stored targets are its own source's search, under its own rule),
which is a counted exception to "each game's rows once" -- dropping them would
mean rewriting sealed shard bytes, which nothing here does.

What it refuses. Any generation but 1 (the copied generation-0 model is the
actor only for generation-1 rows). A source that is not sealed, is a reference or a union, no
longer matches its sealed sha256s, or whose evaluator cap could absorb leaves;
sources whose generation-0 models, actors (the collect's ``checkpoint``) or
TRAIN openings differ (each source must have been played by the same start
model, so an arm's generation-``g - 1`` check holds for every row); settings
that differ outside ``UNION_MAY_DIFFER`` (and execution-only fields), after the
explicit legacy normalisation ``SETTINGS_ADDED_SINCE``; realised dataclass fields
that differ outside ``DATACLASS_MAY_DIFFER`` (after ``DATACLASS_ADDED_SINCE``); and any
mix of draw-rule sets the caller did not name EXACTLY in ``accept_rules``
("<repetition_draw>+<draw_rule>" per set). There is no blanket allow.

What it records (``manifest["union"]``): every source's run / collect /
manifest sha256 / shard digest / shard range / rule set / rows and games, the
accepted rule sets, every differing collect setting and dataclass field with
each source's value, each source's games.jsonl line range, and the shared game
ids. ``config`` is the FIRST source's (the primary); ``reference.settings_diff``
exempts exactly the recorded differing keys, and only for an arm value that one
of the sources used. ``stats`` are pooled (counts summed, draw / decisive rates
recomputed, other keys only where every source agrees); each source's own stats
are in ``union_source_stats``. The record travels into every reference collect
of the union, and every reader that applies ONE draw rule to a collect's rows
(``common.refuse_mixed_rule_collect``) refuses a mixed-rule union.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from chess_anti_engine.simple_rl.start_lines import START_LINES
from chess_anti_engine.simple_rl.common import (
    COLLECT_REFERENCE,
    COLLECT_SETTINGS_ADDED_SINCE,
    refuse_legacy_stockfish_mix,
    UNION,
    input_ref,
    read_manifest,
    sha256_file,
    sha256_tree,
    write_manifest,
)
from chess_anti_engine.utils.claimable_outcome import recorded_collect_draw_rule

RETARGET = "retarget"
# Collect settings two pooled collects may differ in (recorded either way). Everything else must be equal:
# a pool of collects made with other sims / topk / targets would be another experiment, not more rows.
# q_spread_floor is NOT here: it scales the stored completed-Q policy target. gumbel_leaf_cache_entries IS: the leaf
# cache is execution-only (the same searches with or without it; mcts/leaf_cache.py). So is drop_unread (GameConfig.drop_unread).
UNION_MAY_DIFFER = frozenset({"seed", "games", "repetition_draw", "draw_rule", "gumbel_leaf_cache_entries", "drop_unread"})
# A collect sealed before a setting existed played at this value (the explicit normalisation; tested): the
# shared table (common.py), also read by --collect-from (reference.py).
SETTINGS_ADDED_SINCE = COLLECT_SETTINGS_ADDED_SINCE
# The same for the realised dataclasses (``config.dataclasses``): (class, field) -> the value an older collect ran.
# Every SETTINGS_ADDED_SINCE key realised as a dataclass field (``k`` or ``gumbel_k``) needs its entry here, at
# the same value (tests/test_simple_rl_union.py).
DATACLASS_ADDED_SINCE = {("search", "gumbel_repetition_draw"): "any_twofold",
                         ("search", "gumbel_q_spread_floor"): 1e-8,
                         ("search", "gumbel_root_full_width"): False,
                         ("search", "gumbel_target_batch"): 0,
                         # the rule below the root: left out of a manifest at these values (collect.recorded_dataclasses)
                         ("search", "gumbel_interior_raw_value"): False, ("search", "gumbel_full_tree"): True,
                         ("search", "gumbel_c_puct"): 2.5, ("search", "gumbel_fpu_reduction"): 1.2,
                         # Left out of a manifest when False (collect.recorded_dataclasses), like
                         # short_value_horizons.
                         ("search", "gumbel_per_board_rounds"): False,
                         # left out of a manifest while off (collect.recorded_dataclasses)
                         ("search", "gumbel_leaf_cache_entries"): 0,
                         ("game", "syzygy_rescore_mode"): "last_wdl",   # rule_aware is opt-in (#1596)
                         # selfplay/resign.py: off before the fields existed
                         ("game", "doled_stockfish_one_in"): None,
                         ("game", "doled_stockfish_value_rows"): False,
                         ("game", "resign_threshold"): None, ("game", "resign_consecutive"): 1,
                         ("game", "resign_min_ply"): 0, ("game", "resign_playthrough"): 0.1,
                         # utils/short_value.py: no target stored before the field existed, and a collect with the
                         # setting off leaves the field out of its manifest (collect.recorded_dataclasses). The
                         # value is the field's own "off" (the empty string).
                         ("game", "short_value_horizons"): "",
                         # every collect before the field labelled each network-turn record; a collect with the
                         # labels on leaves the field out of its manifest (collect.recorded_dataclasses)
                         ("game", "sf_labels"): True,
                         # left out of a manifest while off (collect.recorded_dataclasses)
                         ("game", "drop_unread"): False}
# Dataclass fields that may differ: the two rule mirrors, the opening list's own path (each source's starts.txt) and the
# two that are execution-only.
DATACLASS_MAY_DIFFER = frozenset({("search", "gumbel_repetition_draw"), ("game", "draw_rule"),
                                  ("opening", "opening_fen_list_path"), ("search", "gumbel_leaf_cache_entries"),
                                  ("game", "drop_unread")})
# stats.json: count keys that add across sources; rates recomputed from them; any other key is kept only when every
# source has the same value (the per-source stats are in ``union_source_stats``).
STATS_SUMMED = ("games", "rows", "draws", "white_wins", "black_wins", "mate_count", "cap_reached_games",
                "unresolved_games", "buffer_full_flushes", "policy_rows", "root_stats_rows", "rows_without_root_stats",
                "tb_policy_override_rows", "duplicate_game_ids", "gumbel_search_calls", "gumbel_leaf_batches")
# The evaluator-cap pair collect.capped_collect_record reads off a collect's stats: every source is refused at union
# time unless ITS cap covers ITS leaf request (_check_source), and the leaf request (concurrency x topk) must be equal
# across sources (neither is allowed to differ), so the union keeps the binding pair: the SMALLEST realised cap and
# the LARGEST leaf request. Dropping a differing cap instead would make capped_collect_record fall back to the legacy
# fixed 512 and refuse verified-safe rows.
STATS_MIN = ("eval_max_batch_realised",)
STATS_MAX = ("leaf_rows_required",)


def _gen(run_dir: Path, g: int) -> Path:
    return Path(run_dir) / f"gen_{int(g):04d}"


def source_settings(manifest: dict[str, Any]) -> dict[str, Any]:
    have = {**SETTINGS_ADDED_SINCE, **dict(manifest.get("config", {}).get("settings", {}))}
    have.pop("sf_opponent_half", None)  # Old mixed sources are refused by _check_source.
    have["draw_rule"] = recorded_collect_draw_rule(have)
    return have


def source_dataclasses(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    dcs = {c: dict(v) for c, v in (manifest.get("config", {}).get("dataclasses") or {}).items()}
    if "game" in dcs:
        dcs["game"].pop("doled_stockfish_half", None)
    for (c, f), legacy in DATACLASS_ADDED_SINCE.items():
        if c in dcs and dcs[c].get(f) is None:
            dcs[c][f] = legacy
    return dcs


def pooled_stats(stats: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts summed, draw / decisive rates recomputed from them (collect's definitions), and only the keys every
    source agrees on."""
    out: dict[str, Any] = {}
    for k in sorted(set().union(*[set(s) for s in stats])):
        vals = [s.get(k) for s in stats]
        ints = [v for v in vals if isinstance(v, int) and not isinstance(v, bool)]
        if k in STATS_SUMMED or k in STATS_MIN or k in STATS_MAX:
            if len(ints) == len(vals):
                out[k] = sum(ints) if k in STATS_SUMMED else min(ints) if k in STATS_MIN else max(ints)
        elif all(json.dumps(v, sort_keys=True, default=str) == json.dumps(vals[0], sort_keys=True, default=str)
                 for v in vals):
            out[k] = copy.deepcopy(vals[0])
    games = out.get("games")
    if isinstance(games, int) and games > 0:
        if isinstance(out.get("draws"), int):
            out["draw_rate"] = out["draws"] / games
        else:
            out.pop("draw_rate", None)
        # collect's definition: (white_wins + black_wins) / games -- an unresolved game is neither decisive nor a draw
        if isinstance(out.get("white_wins"), int) and isinstance(out.get("black_wins"), int):
            out["decisive_rate"] = (out["white_wins"] + out["black_wins"]) / games
        else:
            out.pop("decisive_rate", None)
    out["pooled_from_sources"] = len(stats)
    return out


def rule_set(manifest: dict[str, Any]) -> str:
    s = source_settings(manifest)
    return f"{s['repetition_draw']}+{s['draw_rule']}"


def parse_accept_rules(raw: str | list[str]) -> list[str]:
    from chess_anti_engine.utils.claimable_outcome import validate_draw_rule

    items = [r.strip() for r in (raw.split(",") if isinstance(raw, str) else raw) if r.strip()]
    if not items:
        raise ValueError("union: --accept-collect-rules names no rule set")
    for r in items:
        rep, sep, draw = r.partition("+")
        if not sep or rep not in ("any_twofold", "in_tree_twofold"):
            raise ValueError(f"union: rule set {r!r} is not <any_twofold|in_tree_twofold>+<draw rule>")
        validate_draw_rule(draw)
    if len(set(items)) != len(items):
        raise ValueError(f"union: --accept-collect-rules repeats a rule set: {items}")
    return items


def _check_source(run_dir: Path, generation: int) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    from chess_anti_engine.simple_rl.collect import capped_collect_record

    src = _gen(run_dir, generation) / "collect"
    manifest = read_manifest(src)
    if manifest is None:
        raise ValueError(f"union: {src} is not sealed (no manifest.json)")
    if COLLECT_REFERENCE in manifest:
        raise ValueError(f"union: {src} is a reference collect; pool the run that holds the rows "
                         f"({manifest[COLLECT_REFERENCE]['source_run_dir']})")
    if UNION in manifest:
        raise ValueError(f"union: {src} is itself a union; pool its sources directly")
    if START_LINES in manifest:
        raise ValueError(f"union: {src} took games from a list of start lines; its per-source record and its lines are "
                         "not pooled")
    refuse_legacy_stockfish_mix(manifest)
    for name, ref in sorted(manifest.get("outputs", {}).items()):
        p = src / Path(ref["path"]).name
        if not p.exists() or sha256_tree(p) != ref["sha256"]:
            raise ValueError(f"union: {src}'s {name} ({p}) no longer matches its sealed sha256")
    capped = capped_collect_record(manifest)
    if capped is not None:
        raise ValueError(f"union: {src} was collected at an evaluator cap that could absorb leaves ({capped}); "
                         "its targets are corrupt and are not pooled")
    gen0 = _gen(run_dir, 0)
    gen0_manifest = read_manifest(gen0)
    if gen0_manifest is None or sha256_file(gen0 / "model.pt") != gen0_manifest["outputs"]["model"]["sha256"]:
        raise ValueError(f"union: {run_dir}'s generation-0 model is not sealed or no longer matches")
    return src, manifest, gen0_manifest


def _differ(values: list[dict[str, Any]]) -> dict[str, list[Any]]:
    keys = sorted(set().union(*[set(v) for v in values]))
    return {k: [v.get(k) for v in values] for k in keys
            if len({json.dumps(v.get(k), sort_keys=True, default=str) for v in values}) > 1}


def union_collects(*, source_run_dirs: list[Path], generation: int, out_run_dir: Path,
                   accept_rules: str | list[str]) -> dict[str, Any]:
    """Write ``out_run_dir`` (must not exist) as the union of the sources' generation-``generation``
    collects. Returns the ``union`` record."""
    from chess_anti_engine.simple_rl.collect import GAMES, generation_shards
    from chess_anti_engine.simple_rl.reference import EXECUTION_ONLY_SETTINGS

    accepted = parse_accept_rules(accept_rules)
    if int(generation) != 1:
        # Only generation-1 sources, played by their generation-0 model, are pooled: for g > 1 the actor is each
        # source's generation g-1 model, which the union's copied generation 0 cannot stand in for.
        raise ValueError(f"union: generation {generation} refused; only generation-1 collects (played by the "
                         "sources' common generation-0 model) are pooled")
    runs = [Path(r).resolve() for r in source_run_dirs]
    out_run_dir = Path(out_run_dir)
    if len(runs) < 2:
        raise ValueError("union: needs at least two source runs")
    if len(set(runs)) != len(runs):
        raise ValueError(f"union: a source is named twice: {[str(r) for r in runs]}")
    if out_run_dir.exists():
        raise ValueError(f"union: {out_run_dir} exists; the union is a new artifact, never an overwrite")
    if out_run_dir.resolve() in runs:
        raise ValueError("union: the output is a source")
    checked = [_check_source(r, generation) for r in runs]
    manifests = [m for _, m, _ in checked]
    gen0_shas = [g0["outputs"]["model"]["sha256"] for _, _, g0 in checked]
    if len(set(gen0_shas)) != 1:
        raise ValueError(f"union: the sources' generation-0 models differ ({[s[:12] for s in gen0_shas]}); "
                         "pooled rows must all descend from the same start model")
    actors = [m["inputs"]["checkpoint"]["sha256"] for m in manifests]
    if len(set(actors)) != 1:
        raise ValueError(f"union: the sources were played by different models ({[a[:12] for a in actors]}); "
                         "an arm's played-by-generation-g-1 check must hold for every pooled row")
    if int(generation) == 1 and actors[0] != gen0_shas[0]:
        raise ValueError(f"union: generation-1 sources were not played by their generation-0 model "
                         f"({actors[0][:12]} vs {gen0_shas[0][:12]})")
    openings = [m["inputs"]["train_openings"]["sha256"] for m in manifests]
    if len(set(openings)) != 1:
        raise ValueError(f"union: the sources used different TRAIN openings ({[o[:12] for o in openings]})")
    rules = [rule_set(m) for m in manifests]
    if set(rules) != set(accepted):
        raise ValueError(f"union: the sources' draw-rule sets are {sorted(set(rules))} (per source {rules}); "
                         f"--accept-collect-rules names {accepted}. It must name exactly the sets pooled")
    settings = [source_settings(m) for m in manifests]
    settings_differ = _differ(settings)
    bad = sorted(k for k in settings_differ if k not in UNION_MAY_DIFFER and k not in EXECUTION_ONLY_SETTINGS)
    if bad:
        raise ValueError(f"union: the sources' collect settings differ in {bad} "
                         f"({ {k: settings_differ[k] for k in bad} }); only {sorted(UNION_MAY_DIFFER)} "
                         "(and execution-only fields) may differ between pooled collects")
    dcs = [source_dataclasses(m) for m in manifests]
    dataclass_differ = {c: d for c in sorted(set().union(*[set(x) for x in dcs]))
                        if (d := _differ([x.get(c, {}) for x in dcs]))}
    bad_dc = sorted(f"{c}.{f}" for c, d in dataclass_differ.items() for f in d if (c, f) not in DATACLASS_MAY_DIFFER)
    if bad_dc:
        raise ValueError(f"union: the sources' realised dataclasses differ in {bad_dc}; only "
                         f"{sorted(f'{c}.{f}' for c, f in DATACLASS_MAY_DIFFER)} may differ between pooled collects")

    tmp = out_run_dir.with_name(f".{out_run_dir.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        out_gen0 = _gen(tmp, 0)
        out_gen0.mkdir(parents=True)
        shutil.copy2(_gen(runs[0], 0) / "model.pt", out_gen0 / "model.pt")
        out_collect = _gen(tmp, generation) / "collect"
        (out_collect / "shards").mkdir(parents=True)
        width = max(5, len(str(sum(len(generation_shards(src)) for src, _, _ in checked) - 1)))
        k = 0
        lines_out = 0
        per_source: list[dict[str, Any]] = []
        ids: list[set[int]] = []
        with (out_collect / GAMES).open("w") as games_out, (out_collect / "starts.txt").open("w") as starts_out:
            for i, (src, manifest, _g0) in enumerate(checked):
                first = k
                first_line = lines_out
                gids: set[int] = set()
                for shard in generation_shards(src):
                    meta = shard.with_name(shard.name.replace(".zarr", ".meta.npz"))
                    name = f"shard_{k:0{width}d}"
                    shutil.copytree(shard, out_collect / "shards" / f"{name}.zarr")
                    shutil.copy2(meta, out_collect / "shards" / f"{name}.meta.npz")
                    with np.load(meta) as z:
                        gids.update(int(g) for g in np.unique(z["game_id"]))
                    k += 1
                games_text = (src / GAMES).read_text()
                games_out.write(games_text if games_text.endswith("\n") or not games_text else games_text + "\n")
                lines_out += len(games_text.splitlines())
                starts = (src / "starts.txt").read_text() if (src / "starts.txt").exists() else ""
                starts_out.write(starts if starts.endswith("\n") or not starts else starts + "\n")
                ids.append(gids)
                per_source.append({
                    "run_dir": str(runs[i]), "collect_dir": str(src),
                    "manifest_sha256": sha256_file(src / "manifest.json"),
                    "shards_sha256": manifest["outputs"]["shards"]["sha256"],
                    "shards": [first, k - 1], "games_lines": [first_line, lines_out - 1], "rule_set": rules[i],
                    "rows": int(manifest.get("counts", {}).get("rows", 0)),
                    "games": int(manifest.get("counts", {}).get("games", 0)),
                    "game_ids_with_rows": len(gids),
                    # verified uncapped at union time (_check_source); the pooled stats keep the binding pair
                    "eval_max_batch_realised": (manifest.get("stats") or {}).get("eval_max_batch_realised"),
                    "leaf_rows_required": (manifest.get("stats") or {}).get("leaf_rows_required"),
                    "retarget_of": (manifest.get(RETARGET) or {}).get("source_collect_dir")})
        shared = set()
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                shared |= ids[a] & ids[b]
        final_collect = _gen(out_run_dir, generation) / "collect"
        record = {"sources": per_source, "accepted_rule_sets": accepted,
                  "settings_differ": settings_differ, "dataclass_differ": dataclass_differ,
                  "primary": 0, "game_ids_shared_across_sources": len(shared),
                  "game_ids": "content hashes, NOT remapped: an id shared across sources is the identical game, "
                              "held out or trained identically in every source"}

        def ref(path_in_tmp: Path, final: Path) -> dict[str, Any]:
            return {"path": str(final), "sha256": sha256_tree(path_in_tmp)}

        g0m = checked[0][2]
        write_manifest(out_gen0, stage=str(g0m.get("stage", "gen0")), config=g0m.get("config", {}),
                       inputs={**g0m.get("inputs", {}),
                               "source_gen0_manifest": input_ref(_gen(runs[0], 0) / "manifest.json")},
                       outputs={"model": ref(out_gen0 / "model.pt", _gen(out_run_dir, 0) / "model.pt")},
                       counts=g0m.get("counts", {}), seeds=g0m.get("seeds", {}),
                       extra={UNION: {"copied_from": str(_gen(runs[0], 0))}})
        inputs = dict(manifests[0]["inputs"])
        inputs["checkpoint"] = ref(out_gen0 / "model.pt", _gen(out_run_dir, 0) / "model.pt")
        for i, (src, _m, _g) in enumerate(checked):
            inputs[f"source_collect_manifest_{i}"] = input_ref(src / "manifest.json")
        inputs.pop("source_collect_manifest", None)
        outputs = {"games": ref(out_collect / GAMES, final_collect / GAMES),
                   "shards": ref(out_collect / "shards", final_collect / "shards"),
                   "starts": ref(out_collect / "starts.txt", final_collect / "starts.txt")}
        counts = {"games": sum(int(m.get("counts", {}).get("games", 0)) for m in manifests),
                  "rows": sum(int(m.get("counts", {}).get("rows", 0)) for m in manifests), "shards": k}
        stats = pooled_stats([dict(m.get("stats", {})) for m in manifests])
        (out_collect / "stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True, default=str))
        write_manifest(out_collect, stage="collect", config=copy.deepcopy(manifests[0]["config"]), inputs=inputs,
                       outputs=outputs, counts=counts, seeds=manifests[0].get("seeds", {}),
                       extra={"generation": int(generation), "stats": stats,
                              "union_source_stats": [m.get("stats", {}) for m in manifests], UNION: record})
        tmp.rename(out_run_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return record


def union_summary(record: dict[str, Any]) -> str:
    return json.dumps({UNION: record}, sort_keys=True)
