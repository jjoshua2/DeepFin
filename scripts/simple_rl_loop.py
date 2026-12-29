#!/usr/bin/env python3
"""Plain self-play RL loop: split-openings, init, collect, train, evaluate, run (and the off-policy
``replay`` bring-up, chess_anti_engine/simple_rl/replay.py).

See docs/simple_rl_loop.md. Every stage is resumable at its boundary: a stage
directory with a manifest.json is complete and is skipped by ``run``; one
without is incomplete and is redone whole.

    PYTHONPATH=. python scripts/simple_rl_loop.py split-openings --out <dir> \
        --book <8move.pgn.zip>:16 --book <2move.pgn.zip>:4
    PYTHONPATH=. python scripts/simple_rl_loop.py run --run-dir <dir> \
        --openings-dir <dir> --init-checkpoint <sl_base.pt> --generations 10 \
        --sf-path <stockfish> --syzygy <tb paths> --device cuda
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import sys
from contextlib import ExitStack
from dataclasses import fields
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.replay.augment import MIRROR_RULES
from chess_anti_engine.simple_rl.collect import (
    CollectDrained,
    PLAN,
    UNSEALED_MANIFEST,
    CollectSettings,
    CollectUnreplayable,
    collect_generation,
    default_collect_shape,
    draw_openings,
    validate_settings,
)
from chess_anti_engine.simple_rl.common import (
    blocking_markers,
    COLLECT_SETTINGS_ADDED_SINCE,
    NEW_RUN_Q_SPREAD_FLOOR,
    input_ref,
    read_manifest,
    refuse_mixed_rule_collect,
    sha256_tree,
    stage_done,
    write_json_atomic,
    write_manifest,
)
from chess_anti_engine.simple_rl.compiled_forward import FORMS as FORWARD_FORMS
from chess_anti_engine.simple_rl.evaluate import (
    TRIPWIRE_FIELDS,
    SEARCH_DRAW_RULES,
    EvalSettings,
    check_tripwires,
    evaluate_generation,
    format_table,
    seat_repetition_rules,
    tripwire_table,
    validate_arena_options,
    validate_tripwires,
)
from chess_anti_engine.simple_rl.learn import (
    GRAD_CLIP_MODES, MATRIX_OPTIMIZER_SCOPES, MODEL_FILE, OPTIMIZER_HPARAM_SOURCES, TrainSettings,
    check_holdout_split, check_snapshot_plan, lineage_capped_collects, planned_phase_updates, planned_snapshot_updates,
    preflight_init_optimizer, refuse_capped_collects, resolve_optimizer_hparams, train_generation,
    preflight_train_redo, scheduled_sl_rows, trainer_kwargs,
)
from chess_anti_engine.simple_rl.lineage import LineageCache, later_sealed, unseal_after, verify_before, verify_stage
from chess_anti_engine.simple_rl.openings import split_openings, verify_split
from chess_anti_engine.simple_rl.read_ahead import ReadAhead
from chess_anti_engine.simple_rl.reference import precheck_source, reference_collect, source_collect_dir
from chess_anti_engine.simple_rl.replay import refuse_replay_run_dir
from chess_anti_engine.simple_rl.replay_sample import TrainedRows
from chess_anti_engine.simple_rl.weight_average import MODES as WEIGHT_AVERAGE_MODES
from chess_anti_engine.simple_rl.weight_average import playing_output, raw_output
from chess_anti_engine.utils.short_value import parse_short_value_horizons
from chess_anti_engine.utils.claimable_outcome import (
    DEFAULT_DRAW_RULE,
    DRAW_RULES,
    recorded_collect_draw_rule,
    recorded_eval_draw_rule,
)

EXIT_TRIPWIRE = 3
EXIT_BLOCKED = 4
RUN_CONFIG = "run_config.json"


def gen_dir(run_dir: Path, g: int) -> Path:
    return Path(run_dir) / f"gen_{g:04d}"


def model_path(run_dir: Path, g: int) -> Path:
    return gen_dir(run_dir, 0) / MODEL_FILE if g == 0 else gen_dir(run_dir, g) / "train" / MODEL_FILE


def _sealed(run_dir: Path, g: int, resolve: Any) -> Path:
    """The file ``resolve(run_dir, g)`` names, only if its stage manifest is present and its recorded sha256 is the
    file on disk (a kill between the weights and the manifest of a redo, or a stray overwrite, is refused rather
    than used)."""
    try:
        path, key = resolve(run_dir, g)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    manifest = read_manifest(path.parent)
    if manifest is None:
        raise SystemExit(f"generation {g} model is not sealed (no manifest beside {path}); redo that stage")
    want = manifest["outputs"][key]["sha256"]
    if not path.is_file() or sha256_tree(path) != want:
        raise SystemExit(f"{path} does not match the sha256 its manifest recorded ({want}); redo that stage")
    return path


def sealed_model(run_dir: Path, g: int) -> Path:
    """Generation g's RAW model (``model.pt``: weights + the optimizer state that belongs to them), sealed: what
    the next generation's training restores, whatever --weight-average is."""
    return _sealed(run_dir, g, raw_output)


def playing_model(run_dir: Path, g: int) -> Path:
    """Generation g's PLAYING weights, sealed: ``model_avg.pt`` when its train stage averaged, else ``model.pt``.
    Every consumer that plays a generation (the next collect, the arena, the printed path) reads it here."""
    return _sealed(run_dir, g, playing_output)


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------

def random_init_arch(*, model_config: str | None, arch_from: str | None) -> tuple[dict[str, Any], Any]:
    """(arch, ModelConfig) of a --random-init: ModelConfig defaults (or --arch-from's embedded arch) with the
    --model-config JSON overrides, strictly parsed (an unknown key is refused)."""
    import torch

    from chess_anti_engine.model import ModelConfig, arch_version, checkpoint_arch, model_config_type
    from chess_anti_engine.uci.model_loader import model_config_from_arch

    if arch_from:
        base = dict(torch.load(arch_from, map_location="cpu", weights_only=True)["arch"])
        if "_schema_version" in base:
            model_config_from_arch(base)  # reject newer schemas before changing the version
    else:
        base = checkpoint_arch(ModelConfig())
    overrides = json.loads(Path(model_config).read_text()) if model_config else {}
    config_type = model_config_type({**base, **overrides})
    unknown = set(overrides) - {f.name for f in fields(config_type)}
    if unknown:
        raise SystemExit(f"--model-config has unknown ModelConfig keys {sorted(unknown)}")
    arch = {**base, **overrides, "_schema_version": arch_version(config_type)}
    return arch, model_config_from_arch(arch)


def init_run(run_dir: Path, *, init_checkpoint: str | None, random_init: bool,
             model_config: str | None, arch_from: str | None, seed: int) -> Path:
    """Create gen_0000/model.pt (the generation-0 actor), once."""
    import torch

    from chess_anti_engine.simple_rl.learn import build_trainer
    from chess_anti_engine.uci.model_loader import model_config_from_arch

    out = gen_dir(run_dir, 0)
    if stage_done(out):
        return out / MODEL_FILE
    if bool(init_checkpoint) == bool(random_init):
        raise SystemExit("exactly one of --init-checkpoint / --random-init is required to create generation 0")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    target = out / MODEL_FILE
    if init_checkpoint:
        src = Path(init_checkpoint)
        payload = torch.load(str(src), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or "model" not in payload or "arch" not in payload:
            raise SystemExit(f"{src} is not a self-describing Trainer checkpoint (needs 'model' and 'arch')")
        model_config_from_arch(dict(payload["arch"]))  # strict schema check
        shutil.copyfile(src, target)
        inputs = {"init_checkpoint": input_ref(src)}
        config: dict[str, Any] = {"kind": "checkpoint"}
    else:
        arch, cfg = random_init_arch(model_config=model_config, arch_from=arch_from)
        torch_seed = int(seed) & 0xFFFFFFFF
        torch.manual_seed(torch_seed)
        # The Trainer only serialises the fresh weights in the standard
        # self-describing format (model + arch) every loader here reads.
        trainer = build_trainer(cfg, TrainSettings(device="cpu"), log_dir=None)
        trainer.save(target)
        inputs = {**({"arch_from": input_ref(Path(arch_from))} if arch_from else {}),
                  **({"model_config": input_ref(Path(model_config))} if model_config else {})}
        config = {"kind": "random_init", "arch": arch, "torch_seed": torch_seed}
    write_manifest(out, stage="init", config=config, inputs=inputs, outputs={"model": input_ref(target)},
                   counts={}, seeds={"init": int(seed), "init_torch_seed_realised": int(seed) & 0xFFFFFFFF})
    return target


# ---------------------------------------------------------------------------
# settings from flags
# ---------------------------------------------------------------------------

def interior_puct_settings(spec: str | None) -> dict[str, Any]:
    """``--interior-puct C_PUCT,FPU`` as CollectSettings fields: none when it is not given (the Gumbel descent)."""
    if spec is None:
        return {}
    try:
        c_puct, fpu = (float(x) for x in spec.split(","))
    except ValueError as exc:
        raise SystemExit(f"--interior-puct needs C_PUCT,FPU, got {spec!r}") from exc
    return {"full_tree": False, "c_puct": c_puct, "fpu_reduction": fpu}


def collect_settings(a: argparse.Namespace) -> CollectSettings:
    try:
        book_mix = tuple(float(x) for x in a.book_mix.split(","))
    except ValueError as exc:
        raise SystemExit("--book-mix needs comma-separated numeric weights") from exc
    return CollectSettings(
        games=a.games, concurrency=resolve_collect_shape(a)[1], sims=a.sims, full_prob=a.full_prob, fast_sims=a.fast_sims,
        fast_value_rows=a.fast_value_rows, tree_reuse=not a.no_tree_reuse, topk=a.topk, c_scale=a.c_scale,
        c_visit=a.c_visit, target_q_rescale=not a.no_target_q_rescale, policy_temp=a.policy_temp,
        target_untempered_prior=a.target_untempered_prior, root_full_width=a.root_full_width,
        repetition_draw=a.repetition_draw,
        **{k: value for k, (value, _) in resolve_recorded_search(a).items()},
        vloss_weight=a.vloss_weight,
        interior_raw_value=a.interior_raw_value, **interior_puct_settings(a.interior_puct),
        gumbel_per_board_rounds=a.gumbel_per_board_rounds,
        gumbel_leaf_cache_entries=a.gumbel_leaf_cache_entries,
        temp_start=a.temp_start, temp_floor=a.temp_floor, temp_decay_plies=a.temp_decay_plies,
        root_noise_scale=a.root_noise, root_noise_after=a.root_noise_after,
        root_noise_decay_start_move=a.root_noise_decay_start_move,
        root_noise_decay_moves=a.root_noise_decay_moves, max_plies=a.max_plies, draw_rule=a.draw_rule,
        resign_threshold=a.resign_threshold, resign_consecutive=a.resign_consecutive,
        resign_min_ply=a.resign_min_ply, resign_playthrough=a.resign_playthrough,
        resign_false_max=a.resign_false_max,
        syzygy=a.syzygy, sf_path=a.sf_path or "", sf_nodes=a.sf_nodes, sf_labels=a.sf_labels,
        sf_opponent_regret=a.sf_opponent_regret,
        sf_opponent_one_in=a.sf_opponent_one_in, sf_opponent_no_train_rows=a.sf_opponent_no_train_rows,
        sf_opponent_multipv=a.sf_opponent_multipv, sf_opponent_workers=a.sf_opponent_workers,
        sf_opponent_sha256=a.sf_opponent_sha256,
        sf_opponent_nodes=a.sf_opponent_nodes, sf_opponent_value_rows=a.sf_opponent_value_rows,
        sf_opponent_pid=a.sf_opponent_pid, sf_opponent_pid_target=a.sf_opponent_pid_target,
        sf_opponent_pid_max_step=a.sf_opponent_pid_max_step, sf_opponent_pid_ema_alpha=a.sf_opponent_pid_ema_alpha,
        sf_opponent_pid_emergency_ease_step=a.sf_opponent_pid_emergency_ease_step,
        sf_opponent_pid_nodes=a.sf_opponent_pid_nodes, sf_opponent_block_games=a.sf_opponent_block_games,
        book_mix=book_mix, rows_per_shard=a.rows_per_shard,
        opening_sampling=a.opening_sampling, dup_sketch_budget=a.dup_sketch_budget,
        exact_repeat_vs_previous=a.exact_repeat_vs_previous,
        device=a.device, eval_max_batch=a.eval_max_batch, eval_chunk_rows=a.eval_chunk_rows,
        search_heads_only=a.search_heads_only, short_value_horizons=a.short_value_horizons,
        carry_games=a.carry_games, collect_procs=resolve_collect_procs(a), seed=a.seed, collect_devices=collect_devices(a),
        collect_evaluator=a.collect_evaluator, collect_coalesce_rows=a.collect_coalesce_rows,
        collect_coalesce_wait_ms=a.collect_coalesce_wait_ms,
        start_lines=a.start_lines, start_share=a.start_share, forward_form=a.forward_form,
        forward_helpers=a.forward_helpers,
    )


def _coalesce_rows(value: str) -> int:
    """``--collect-coalesce-rows``: an integer, or ``auto`` (-1)."""
    if value == "auto":
        return -1
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer or auto, got {value!r}") from exc


def collect_devices(a: argparse.Namespace) -> tuple[str, ...]:
    """``--collect-devices`` as a tuple (empty: every collect process on ``--device``)."""
    raw = getattr(a, "collect_devices", None)
    return tuple(d.strip() for d in raw.split(",")) if raw else ()


def train_settings(a: argparse.Namespace, run_dir: Path) -> TrainSettings:
    ref = a.kl_reference or (str(model_path(run_dir, 0)) if (a.kl_policy > 0 or a.kl_wdl > 0) else None)
    mix_ref = a.prior_mix_reference or (
        str(model_path(run_dir, 0)) if a.policy_prior_mix < 1.0 and a.prior_mix_source == "reference" else None)
    settings = TrainSettings(
        presentations=a.presentations, sample_with_replacement=a.sample_with_replacement,
        window=a.window, batch_size=a.batch_size, updates=a.updates, passes=a.passes, lr=a.lr,
        lr_floor=a.lr_floor, warmup_steps=a.warmup_steps, warmup_start=a.warmup_start,
        optimizer=a.optimizer, optimizer_state=a.optimizer_state,
        reapply_optimizer_hparams=a.reapply_optimizer_hparams, init_optimizer_state=a.init_optimizer_state,
        adopt_checkpoint_optimizer_hparams=a.adopt_checkpoint_optimizer_hparams,
        matrix_optimizer_scope=a.matrix_optimizer_scope, mirror_prob=a.mirror_prob, mirror_rule=a.mirror_rule,
        w_policy=a.w_policy, w_wdl=a.w_wdl, value_outcome_weight=a.value_outcome_weight,
        value_search_weight=a.value_search_weight, value_search_source=a.value_search_source,
        value_draw_source=a.value_draw_source, policy_prior_mix=a.policy_prior_mix,
        prior_mix_source=a.prior_mix_source, prior_mix_reference=mix_ref,
        policy_target_temp=a.train_target_temp,
        kl_policy=a.kl_policy, kl_wdl=a.kl_wdl, kl_reference=ref, sl_mix_dir=a.sl_mix_dir,
        sl_mix_frac=a.sl_mix_frac, sl_mix_max_rows=a.sl_mix_max_rows, holdout_frac=a.holdout_frac,
        probe_rows=a.probe_rows, device=a.device, use_amp=str(a.device).startswith("cuda"), seed=a.seed,
        allow_capped_collect_rows=a.allow_capped_collect_rows, pack_window=a.pack_window_rows,
        snapshot_updates=parse_snapshot_updates(a.snapshot_updates),
        optimizer_hparams_source=a.optimizer_hparams_source, matrix_lr_multiplier=a.matrix_lr_multiplier,
        matrix_weight_decay=a.matrix_weight_decay, aux_weight_decay=a.aux_weight_decay,
        aurora_pp_iterations=a.aurora_pp_iterations, aurora_pp_beta=a.aurora_pp_beta,
        aurora_polar_steps=a.aurora_polar_steps, aurora_polar_method=a.aurora_polar_method,
        aurora_polar_dtype=a.aurora_polar_dtype, grad_clip=a.grad_clip, zclip_max_norm=a.zclip_max_norm,
        lr_schedule=a.lr_schedule,
        accum_steps=a.accum_steps, snapshot_rows=parse_snapshot_updates(a.snapshot_rows, flag="--snapshot-rows"),
        value_rows_per_game=a.value_rows_per_game, value_head_lr_mult=a.value_head_lr_mult,
        value_game_weighting=a.value_game_weighting,
        weight_average=a.weight_average, weight_average_tail_start=a.weight_average_tail_start,
        weight_average_decay=a.weight_average_decay,
        w_sibling=a.w_sibling, sibling_rows=a.sibling_rows, sibling_chunk_pairs=a.sibling_chunk_pairs,
        sibling_loss=a.sibling_loss, sibling_unit=a.sibling_unit, sibling_order_margin=a.sibling_order_margin,
        sibling_order_min_dq=a.sibling_order_min_dq, sibling_dir=a.sibling_dir,
        w_soft=a.w_soft, w_future=a.w_future, w_moves_left=a.w_moves_left, soft_policy_temp=a.soft_policy_temp,
        policy_surprise_mix=a.policy_surprise_mix, policy_surprise_cap=a.policy_surprise_cap,
        trunk_grad_probe=a.trunk_grad_probe, cuda_graphs=a.cuda_graphs,
        w_short_value=a.w_short_value, short_value_horizon=a.short_value_horizon,
    )
    settings.validate()
    if settings.optimizer_hparams_source != "trainer":
        try:
            settings = resolve_optimizer_hparams(settings, optimizer_hparams_checkpoint(a, run_dir))
        except ValueError as exc:
            raise SystemExit(f"--optimizer-hparams-source init-checkpoint: {exc}") from exc
    trainer_kwargs(settings)  # the Trainer's own range checks (e.g. --train-target-temp)
    return settings


def optimizer_hparams_checkpoint(a: argparse.Namespace, run_dir: Path) -> Path | None:
    """The run's init checkpoint: the sealed generation-0 copy once it exists
    (the same file every generation), else --init-checkpoint; None for a random init."""
    gen0 = gen_dir(run_dir, 0)
    if stage_done(gen0):
        kind = json.loads((gen0 / "manifest.json").read_text()).get("config", {}).get("kind")
        return None if kind == "random_init" else gen0 / MODEL_FILE
    return None if getattr(a, "random_init", False) or not getattr(a, "init_checkpoint", None) \
        else Path(a.init_checkpoint)


def parse_snapshot_updates(spec: str | None, *, flag: str = "--snapshot-updates") -> tuple[int, ...]:
    if not spec:
        return ()
    try:
        return tuple(int(x) for x in str(spec).split(",") if x.strip())
    except ValueError as exc:
        raise SystemExit(f"{flag} wants comma-separated counts, got {spec!r}") from exc


def eval_opening_plies(a: argparse.Namespace) -> int:
    """The arena must replay every EVAL line to its end: read the split's
    longest line and refuse a smaller explicit value."""
    summary_path = Path(a.openings_dir) / "summary.json"
    longest = int(json.loads(summary_path.read_text())["eval_max_plies"]) if summary_path.is_file() else None
    if a.eval_opening_plies is None:
        if longest is None:
            raise SystemExit(f"{summary_path} missing; pass --eval-opening-plies")
        return longest
    if longest is not None and int(a.eval_opening_plies) < longest:
        raise SystemExit(f"--eval-opening-plies {a.eval_opening_plies} < the split's longest EVAL line ({longest}): "
                         "arena games would start mid-line")
    return int(a.eval_opening_plies)


def eval_draw_rule(a: argparse.Namespace) -> str:
    """The arena's game-end draw rule: --eval-draw-rule, else the run's --draw-rule (#1604)."""
    return a.eval_draw_rule or a.draw_rule


def _recorded_eval_option(a: argparse.Namespace, key: str) -> Any:
    """Keep the evaluation yardstick stable even when later collects change.
    Old evaluations used the production default unless a seat had its own override."""
    flag = f"eval_{key}"
    named = getattr(a, flag)
    if named is not None:
        return named
    run, legacy = Path(a.run_dir), ADDED_SINCE_PINNING[flag]
    played = _pinned_value(run / RUN_CONFIG, flag, legacy)
    if played is not None or (run / RUN_CONFIG).is_file():
        return played  # An explicit null pin also takes precedence over standalone stages.
    sealed = max(run.glob("gen_*/eval/manifest.json"), default=None)
    if sealed is not None:
        settings = json.loads(sealed.read_text()).get("config", {}).get("settings", {})
        base = settings.get(key, legacy)
        if key == "repetition_draw" and a.command in ("evaluate", "run"):
            # Old matches could name one or both rules in --arena-arg. Read
            # what was played, including overrides predating the common flag.
            prior = seat_repetition_rules(tuple(settings.get("extra_args", ())), base)
            if prior[0] == prior[1]:
                return prior[0]
            if seat_repetition_rules(tuple(a.arena_arg or ()), base) != prior:
                raise SystemExit(f"{sealed} played different repetition rules for candidate and reference {prior}. "
                                 "Repeat the seat settings via --arena-arg or name --eval-repetition-draw")
        return base
    return None


def eval_q_spread_floor(a: argparse.Namespace) -> float:
    played = _recorded_eval_option(a, "q_spread_floor")
    return resolve_recorded_search(a)["q_spread_floor"][0] if played is None else float(played)


def eval_repetition_draw(a: argparse.Namespace) -> str | None:
    """A new arena follows its collector. A standalone evaluate can be invoked
    without any collect flags, so read that generation's sealed record."""
    played = _recorded_eval_option(a, "repetition_draw")
    if played is not None:
        return str(played)
    if (Path(a.run_dir) / RUN_CONFIG).is_file():
        # A pre-flag run gets the legacy rule above. Only a mixed, training-only
        # run pins null. Keep that choice on standalone train/collect resumes.
        if a.command == "evaluate" or (a.command == "run" and not a.no_eval):
            raise SystemExit("This run pooled draw rules. Name --eval-repetition-draw with --allow-config-change")
        return None
    if a.command in ("evaluate", "run"):
        # No earlier evaluation exists. A first run can adopt standalone
        # stages, skipping the sealed collect of generation one.
        generation = a.generation if a.command == "evaluate" else 1
        path = gen_dir(Path(a.run_dir), generation) / "collect"
        manifest = read_manifest(path)
        if manifest is None and a.command == "run" and a.collect_from:
            # A reference is only written after the run config is pinned.
            # Its source already carries the rules, including mixed unions.
            path = source_collect_dir(Path(a.collect_from), generation)
            manifest = read_manifest(path)
        if manifest is not None:
            try:
                refuse_mixed_rule_collect(manifest, where=str(path))
            except ValueError as exc:
                if a.command == "run" and a.no_eval:
                    # Training-only arms may pool rules. Leave the arena rule
                    # unset so a later first evaluation must still choose.
                    return None
                raise SystemExit(f"{exc}. Name the arena rule with --eval-repetition-draw") from exc
            settings = manifest.get("config", {}).get("settings", {})
            return str(settings.get("repetition_draw", COLLECT_SETTINGS_ADDED_SINCE["repetition_draw"]))
    return a.repetition_draw


def eval_settings(a: argparse.Namespace) -> EvalSettings:
    rule = eval_repetition_draw(a)
    if rule is None:
        raise SystemExit("Mixed collect. Name the arena rule with --eval-repetition-draw")
    return EvalSettings(games=a.eval_games, sims=a.eval_sims, seed=a.eval_seed,
                        device=a.eval_device or a.device,
                        syzygy=None if a.eval_no_syzygy else a.syzygy, max_plies=a.eval_max_plies,
                        opening_plies=eval_opening_plies(a), max_concurrent_games=a.eval_concurrency,
                        root_noise=a.eval_root_noise, draw_rule=eval_draw_rule(a),
                        q_spread_floor=eval_q_spread_floor(a), repetition_draw=rule,
                        extra_args=tuple(a.arena_arg or ()))


def thresholds(a: argparse.Namespace) -> dict[str, float | None]:
    return {name: getattr(a, name) for name in TRIPWIRE_FIELDS}


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------

# The flags `run` has and the collect stage does not (with their value). argparse accepts any unambiguous
# prefix of a long flag (``--allow-busy why``), so a token is matched by prefix as argparse matched it.
_RUN_ONLY_FLAGS = ("--generations", "--allow-busy-gpu")


def _run_only_flag(token: str) -> bool:
    name = token.split("=", 1)[0]
    return len(name) > 2 and name.startswith("--") and any(f.startswith(name) for f in _RUN_ONLY_FLAGS)


def collect_redo_command(argv: list[str] | None, g: int, cwd: str | None = None) -> str | None:
    """The collect-stage command that redoes generation ``g``'s collect with this invocation's own flags, run
    by this interpreter and this script from this invocation's working directory ``cwd`` (``cd`` first, so
    relative path flags name the same files from wherever it is pasted): a ``collect`` command
    with ``--redo`` added, or a ``run`` command turned into generation ``g``'s collect stage (``--generations``
    and the run-only ``--allow-busy-gpu`` dropped, abbreviated or not). None when the argv is unknown."""
    if not argv or not ({"run", "collect"} & set(argv)):
        return None
    tokens = list(argv)
    at = next(i for i, t in enumerate(tokens) if t in ("run", "collect"))
    if tokens[at] == "run":
        tokens[at] = "collect"
        out: list[str] = []
        skip = False
        for t in tokens:
            if skip:
                skip = False
                continue
            if _run_only_flag(t):
                skip = "=" not in t  # and its value, unless given as --flag=value
                continue
            out.append(t)
        tokens = [*out, "--generation", str(int(g))]
    if "--redo" not in tokens:
        tokens.append("--redo")
    command = shlex.join([sys.executable, str(Path(__file__).resolve()), *tokens])
    return f"cd {shlex.quote(cwd)} && {command}" if cwd else command


def _reference_collect(a: argparse.Namespace, run_dir: Path, g: int, *, check_only: bool) -> dict[str, Any]:
    return reference_collect(collect_dir=gen_dir(run_dir, g) / "collect", generation=g,
                             source_run_dir=Path(a.collect_from), actor_checkpoint=playing_model(run_dir, g - 1),
                             gen0_model=sealed_model(run_dir, 0), train_jsonl=Path(a.openings_dir) / "train.jsonl",
                             settings=collect_settings(a), check_only=check_only)


def do_collect(a: argparse.Namespace, run_dir: Path, g: int) -> None:
    if a.collect_from:
        try:
            stats = _reference_collect(a, run_dir, g, check_only=False)
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print(json.dumps({"stage": "collect", "generation": g, "reference_to": str(Path(a.collect_from).resolve()),
                          **{k: stats.get(k) for k in ("games", "rows", "decisive_rate", "draw_rate")}},
                         default=str), flush=True)
        return
    ckpt = playing_model(run_dir, g - 1)
    try:
        stats = collect_generation(gen_dir=gen_dir(run_dir, g) / "collect", generation=g, checkpoint=ckpt,
                                   train_jsonl=Path(a.openings_dir) / "train.jsonl", settings=collect_settings(a),
                                   pause_markers=tuple(Path(m) for m in (a.pause_marker or ())),
                                   redo=bool(getattr(a, "redo", False)),
                                   redo_command=collect_redo_command(getattr(a, "argv", None), g,
                                                                     getattr(a, "cwd", None)))
    except CollectUnreplayable as exc:
        raise SystemExit(str(exc)) from exc
    except CollectDrained as exc:
        print(f"[simple_rl] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(EXIT_BLOCKED) from exc
    print(json.dumps({"stage": "collect", "generation": g, **{k: stats[k] for k in (
        "games", "rows", "decisive_rate", "draw_rate", "repeat_rate_within", "repeat_rate_vs_previous",
        "target_entropy", "games_per_hour", "cuda_graphs", "evaluator_mode", "collect_procs",
        "paused_seconds", "timing_independent")},
                      **({"resign": stats["resign"]} if "resign" in stats else {})},
                     default=str), flush=True)


def do_train(a: argparse.Namespace, run_dir: Path, g: int, ahead: ReadAhead | None = None) -> TrainedRows | None:
    prev_trainer = sealed_model(run_dir, g - 1) if g > 1 else None
    init = sealed_model(run_dir, g - 1)
    settings = train_settings(a, run_dir)
    # Keep the low-memory packed path on the original post-training diagnostic read.
    samples: TrainedRows | None = {} if a.command == "replay" and not settings.pack_window else None
    summary = train_generation(run_dir=run_dir, generation=g, init_checkpoint=init,
                               prev_trainer_checkpoint=prev_trainer, settings=settings, replay_samples=samples,
                               ahead=ahead)
    average = summary.get("weight_average")
    print(json.dumps({"stage": "train", "generation": g, "updates": summary["updates"],
                      "heldout_after": summary["heldout_after"], "probe": summary["probe_vs_previous"],
                      "anchor": summary["anchor"], "sl_frac_realised": summary["sl_frac_realised"],
                      # Only with the lever on: the realised auxiliary weights and losses, the surprise weights'
                      # distribution per collected generation, the per-term trunk gradient shares.
                      **({} if "aux_targets" not in summary else {"aux_targets": {
                          k: summary["aux_targets"][k] for k in (
                              "realised_weights", "losses", "soft_target", "short_value", "head_param_l2_start")}}),
                      **({} if "policy_surprise" not in summary else {"policy_surprise": {
                          "mix": summary["policy_surprise"]["mix"],
                          **({"cap": summary["policy_surprise"]["cap"]} if "cap" in summary["policy_surprise"] else {}),
                          "one_hot": {g: r["one_hot"] for g, r in summary["policy_surprise"]["generations"].items()},
                          "weight": {g: r["weight"] for g, r in summary["policy_surprise"]["generations"].items()},
                          "mean_kl": {g: r["mean_kl"] for g, r in summary["policy_surprise"]["generations"].items()},
                          "presented": summary["policy_surprise"]["presented"]}}),
                      **({} if "trunk_grad_probe" not in summary else {
                          "trunk_grad_probe": summary["trunk_grad_probe"]}),
                      **({} if "cuda_graphs" not in summary else {"cuda_graphs": summary["cuda_graphs"]}),
                      # The weights this generation plays (the next collect, the arena): the path launchers read.
                      **({} if average is None else {
                          "playing_weights": str(playing_model(run_dir, g)),
                          "weight_average": {k: average.get(k) for k in (
                              "mode", "points", "first_update", "last_update", "sha256", "heldout_average",
                              "l2_raw_to_average")}})},
                     default=str), flush=True)
    return samples


def do_evaluate(a: argparse.Namespace, run_dir: Path, g: int) -> None:
    ref = Path(a.reference_checkpoint) if a.reference_checkpoint else sealed_model(run_dir, 0)
    results = evaluate_generation(run_dir=run_dir, generation=g, candidate=playing_model(run_dir, g),
                                  previous=playing_model(run_dir, g - 1), reference=ref,
                                  openings_pgn=Path(a.openings_dir) / "eval.pgn", settings=eval_settings(a),
                                  pause_markers=tuple(Path(m) for m in (a.pause_marker or ())))
    print(json.dumps({"stage": "evaluate", "generation": g, **results}, default=str), flush=True)


def tripwire_exit(a: argparse.Namespace, run_dir: Path, generation: int) -> int:
    rows = tripwire_table(run_dir, through=generation)
    print(format_table(rows), flush=True)
    if not a.tripwire:
        return 0
    if not rows or rows[-1]["generation"] != generation:
        print(f"tripwire: no finished collect for generation {generation}", file=sys.stderr)
        return 2
    try:
        breaches = check_tripwires(rows, thresholds(a))
    except ValueError as exc:
        print(f"tripwire: {exc}", file=sys.stderr)
        return 2
    for line in breaches:
        print(f"TRIPWIRE {line}", file=sys.stderr)
    return EXIT_TRIPWIRE if breaches else 0


# Every parsed setting is pinned except these, which only say where/how the
# process runs or when to stop. A deny-list, so a newly added flag is pinned by
# default instead of being changeable mid-run without a record.
RUN_CONFIG_EXEMPT = frozenset({
    # `device` is NOT exempt: it switches bf16 autocast in collect and train.
    # `eval_device` only places the arena (whose AMP choice is its own record).
    # `collect_devices` only places the collect processes (their seeds, openings and
    # per-game streams come from --collect-procs, which IS pinned); --device keeps
    # deciding autocast and every collect device must be of its type.
    "command", "run_dir", "generations", "generation", "redo", "redo_downstream", "allow_config_change", "threads",
    "pause_marker", "eval_device", "collect_devices", "tripwire", *TRIPWIRE_FIELDS,
    # `pack_window_rows` only changes how the window is held in host RAM: every served batch is byte-identical
    # (tests/test_simple_rl_packed_rows_e2e.py), so it may be switched on mid-run -- the out-of-memory recovery.
    # Each phase records what it realised (summary `window_packed`, `window_train_bytes`).
    "pack_window_rows",
    # `trunk_grad_probe` only measures (eval-mode gradients of the phase's first batch, no random draw, no update):
    # the training is bit-identical with it on (tests/test_simple_rl_aux_surprise.py), so it may be switched per
    # invocation. Each phase that ran it records it (summary `trunk_grad_probe`).
    "trunk_grad_probe",
    # The invocation's own argv and working directory (set by main, not flags): they only name the redo
    # command in a collect refusal.
    "argv",
    "cwd",
})


# Flags added after runs were already pinned, with the value every earlier run
# implicitly had. A run_config.json without the key reads as that default, so
# resuming an older run at the default is not a "change" -- any other value is.
ADDED_SINCE_PINNING = {"init_optimizer_state": "fresh",
                       **{k: v for k, v in COLLECT_SETTINGS_ADDED_SINCE.items() if k.startswith("sf_opponent_")},
                       "matrix_optimizer_scope": "default", "adopt_checkpoint_optimizer_hparams": False,
                       "allow_capped_collect_rows": False, "snapshot_updates": None, "collect_from": None,
                       "optimizer_hparams_source": "trainer", "matrix_lr_multiplier": None,
                       "matrix_weight_decay": None, "aux_weight_decay": None, "aurora_pp_iterations": None,
                       "aurora_pp_beta": None, "aurora_polar_steps": None, "aurora_polar_method": None,
                       "aurora_polar_dtype": None, "grad_clip": None, "zclip_max_norm": None,
                       "lr_schedule": "flat",
                       # Every collect before --collect-procs ran as one process.
                       "collect_procs": 1, "accum_steps": 1, "snapshot_rows": None,
                       # Every run before --eval-chunk-rows ran without the flag (execution-only: a forward-size bound).
                       "eval_chunk_rows": None, "search_heads_only": False,
                       # Every run before --value-rows-per-game trained the value on every row.
                       "value_rows_per_game": 0,
                       # Every run before --value-game-weighting weighted every value row 1.
                       "value_game_weighting": "position",
                       # Every run before --root-full-width searched the plain topk root.
                       "root_full_width": False,
                       # Every run before --repetition-draw searched with the legacy twofold rule.
                       "repetition_draw": "any_twofold",
                       # The old scratch arena inherited this rule even for in-tree collects.
                       "eval_repetition_draw": "any_twofold",
                       # Every run before --q-spread-floor rescaled with the legacy 1e-8 epsilon.
                       "q_spread_floor": 1e-8,
                       # Every run before --eval-q-spread-floor played its arenas at the production yaml's 1e-8,
                       # whatever scale it collected at.
                       "eval_q_spread_floor": 1e-8,
                       # Every run before --w-sibling trained no sibling term.
                       "w_sibling": 0.0, "sibling_rows": 128, "sibling_dir": None,
                       # Every run before --sibling-chunk-pairs forwarded the step's pairs in one graph; the chunked
                       # term is gradient-equivalent, and the key is read only with --w-sibling.
                       "sibling_chunk_pairs": 64,
                       # Every run before --sibling-loss trained the diff form.
                       "sibling_loss": "diff", "sibling_order_margin": None, "sibling_order_min_dq": None,
                       "sibling_unit": "pairs",
                       # Every run before --mirror-rule mirrored every row, castling rights or not: a run pinned
                       # earlier resumes only under --mirror-rule all (the new default is refused on resume).
                       "mirror_rule": "all",
                       # Every run before --value-head-lr-mult stepped the value head like every other parameter.
                       "value_head_lr_mult": 1.0,
                       # Every run before --weight-average played and trained the raw weights.
                       "weight_average": "off", "weight_average_tail_start": 0.0, "weight_average_decay": 0.99,
                       # Every run before --w-soft / --w-future / --w-moves-left trained no auxiliary target, and
                       # every run before --policy-surprise-mix weighted every policy row 1.
                       "w_soft": 0.0, "w_future": 0.0, "w_moves_left": 0.0, "soft_policy_temp": 2.0,
                       "policy_surprise_mix": 0.0,
                       # Every run before --policy-surprise-cap left the surprise weights uncapped.
                       "policy_surprise_cap": 0.0,
                       # Every run before --resign-threshold played every game to its end.
                       "resign_threshold": None, "resign_consecutive": 1, "resign_min_ply": 0,
                       "resign_playthrough": 0.1, "resign_false_max": 0.05,
                       # Every run before --short-value-horizons stored no short-term value target, and every run
                       # before --w-short-value trained none.
                       "short_value_horizons": "", "w_short_value": 0.0, "short_value_horizon": 8,
                       # Every run before --cuda-graphs launched its training kernel by kernel.
                       "cuda_graphs": False,
                       # Every run before --gumbel-target-batch searched with the C default batch.
                       "gumbel_target_batch": 0,
                       # Every run before --interior-raw-value / --interior-puct descended by the Gumbel rule from
                       # the running mean. full_tree, c_puct and fpu_reduction are the collect settings
                       # --interior-puct sets (no flag of their own), listed for the shared collect table.
                       "interior_raw_value": False, "interior_puct": None,
                       "full_tree": True, "c_puct": 2.5, "fpu_reduction": 1.2,
                       # Every run before --gumbel-per-board-rounds shared each halving round across its boards.
                       "gumbel_per_board_rounds": False,
                       # Every run before --gumbel-leaf-cache-entries evaluated every leaf on the network.
                       "gumbel_leaf_cache_entries": 0,
                       # Every run before --carry-games played each generation's games to their end.
                       "carry_games": False,
                       # Every run before --no-sf-labels made a P1 Stockfish label query on every network turn.
                       "sf_labels": True,
                       # Every run before --collect-evaluator ran an evaluator in each collect process.
                       "collect_evaluator": "per-process", "collect_coalesce_rows": 0,
                       "collect_coalesce_wait_ms": 1.0,
                       # Every run before --start-lines started each game from the opening book.
                       "start_lines": "", "start_share": 0.0,
                       # Every run before --forward-form ran the loaded net as it is.
                       "forward_form": "module",
                       # Every run before --no-forward-helpers had torch's compile helpers beside a compiled net.
                       "forward_helpers": True}
# draw_rule and eval_draw_rule (#1604) are added since pinning too, but their legacy
# values differ: a native-route collect already played the genuine threefold while
# every arena played claimable. check_run_config fills them from
# recorded_collect_draw_rule / recorded_eval_draw_rule.


def _pinned_value(path: Path, key: str, legacy: Any) -> Any:
    """``key`` from a run_config.json, ``legacy`` when the run predates it, None when unpinned."""
    if not path.is_file():
        return None
    return json.loads(path.read_text())["settings"].get(key, legacy)


def _collect_manifest_value(source_run_dir: Path, key: str, legacy: Any) -> Any:
    """``key`` from the earliest sealed collect manifest of a source run without a
    run_config.json (e.g. a ``retarget`` output), None when it has none."""
    for manifest in sorted(source_run_dir.glob("gen_*/collect/manifest.json")):
        return json.loads(manifest.read_text()).get("config", {}).get("settings", {}).get(key, legacy)
    return None


def resolve_collect_shape(a: argparse.Namespace) -> tuple[int, int]:
    """(``--collect-procs``, ``--concurrency``) as the integers that are pinned and used.

    Explicit values are kept. A flag not given takes, in order: the value the run
    already pinned (1 process for a run pinned before --collect-procs existed); for
    an arm, the source run's value (its rows were made with it; from its collect
    manifest when the source has no run_config, as a retarget output); else the
    sims-dependent default table ``collect.CUDA_COLLECT_SHAPES`` (CPU: 1 x 64)."""
    pinned, source = Path(a.run_dir) / RUN_CONFIG, Path(a.collect_from) / RUN_CONFIG if a.collect_from else None
    default = default_collect_shape(a.device, a.sims)
    # The table is per device: with --collect-devices a defaulted K is that shape on every device.
    default = (default[0] * max(1, len(collect_devices(a))), default[1])
    # A defaulted K never exceeds --games (a tiny run would otherwise be refused).
    default = (min(default[0], max(1, int(a.games))), default[1])
    out = []
    for key, given, legacy, fallback in (("collect_procs", a.collect_procs, 1, default[0]),
                                         ("concurrency", a.concurrency, 64, default[1])):
        if given is not None:
            if int(given) < 1:
                raise SystemExit(f"--{key.replace('_', '-')} must be >= 1, got {given}")
            out.append(int(given))
            continue
        value = _pinned_value(pinned, key, legacy)
        if value is None and source is not None:
            value = _pinned_value(source, key, legacy)
        if value is None and a.collect_from:
            value = _collect_manifest_value(Path(a.collect_from), key, legacy)
        out.append(int(fallback if value is None else value))
    return out[0], out[1]


def resolve_collect_procs(a: argparse.Namespace) -> int:
    return resolve_collect_shape(a)[0]


# The two collect settings run VO changed together, with the value of a run that has no record. The scale has a new
# default; the batch has not (VO cannot tell which of the two helped).
RECORDED_SEARCH: dict[str, Any] = {"q_spread_floor": NEW_RUN_Q_SPREAD_FLOOR, "gumbel_target_batch": 0}


def _search_flags(values: dict[str, Any]) -> str:
    return " ".join(f"--{k.replace('_', '-')} {v}" for k, v in values.items())


def _collect_records(run: Path) -> list[tuple[str, dict[str, Any]]]:
    """(file, RECORDED_SEARCH as it says) for every record a run has of the search it collects with: run_config.json,
    its newest sealed collect, and a later collect that was interrupted. A key a record lacks is the legacy value.

    An interrupted collect left its plan, or the manifest a killed ``--redo`` had unsealed, in place or in the attempt
    it moved aside. One that does not parse is skipped when anything else is on record (the collect itself refuses
    it); as the only trace of a run it is refused here, because the run is then not new and its search is unknown."""
    def search(settings: dict[str, Any]) -> dict[str, Any]:
        return {k: type(new)(settings.get(k, COLLECT_SETTINGS_ADDED_SINCE[k])) for k, new in RECORDED_SEARCH.items()}

    out: list[tuple[str, dict[str, Any]]] = []
    if (run / RUN_CONFIG).is_file():
        out.append((RUN_CONFIG, search(json.loads((run / RUN_CONFIG).read_text())["settings"])))
    sealed = max(run.glob("gen_*/collect/manifest.json"), default=None)
    if sealed is not None:
        out.append((str(sealed.relative_to(run)),
                    search(json.loads(sealed.read_text()).get("config", {}).get("settings", {}))))
    unread = None
    for gen in sorted(run.glob("gen_*"), reverse=True):
        if sealed is not None and gen.name <= sealed.parent.parent.name:
            break
        for path in (gen / "collect" / PLAN, gen / "collect" / UNSEALED_MANIFEST,
                     *sorted(gen.glob(f"collect.*/{UNSEALED_MANIFEST}"), reverse=True),
                     *sorted(gen.glob(f"collect.*/{PLAN}"), reverse=True)):
            if not path.is_file():
                continue
            try:
                left = json.loads(path.read_text())
                settings = (left if path.name == PLAN else left["config"])["settings"]
                out.append((str(path.relative_to(run)), search(settings)))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                unread = path
                continue
            return out
    if unread is not None and not out:
        raise SystemExit(f"{unread}: the only record of this run's collects does not read, so the search it played is "
                         f"unknown. Name it: {_search_flags(dict.fromkeys(RECORDED_SEARCH, '<value>'))}")
    return out


def resolve_recorded_search(a: argparse.Namespace) -> dict[str, tuple[Any, str]]:
    """{setting: (value, where it comes from)} for ``--q-spread-floor`` and ``--gumbel-target-batch``. A named value is
    kept. A flag not given takes what the run has on record, then, for an arm, what its source has; only a run with no
    record at all is new and gets RECORDED_SEARCH's value.

    Records that disagree about a flag not given are refused, never ranked. A supervised line inherits its parent's
    run_config.json and never updates it, so there the collects are right; after an allowed change the file is right
    until the next collect is sealed."""
    out = {k: (type(new)(getattr(a, k)), "named") for k, new in RECORDED_SEARCH.items() if getattr(a, k) is not None}
    runs = [(Path(a.run_dir), "this run's record")]
    if a.collect_from:
        runs.append((Path(a.collect_from), "the --collect-from run's record"))
    for run, origin in runs:
        open_ = [k for k in RECORDED_SEARCH if k not in out]
        records = _collect_records(run) if open_ else []
        if any(values[k] != records[0][1][k] for _, values in records for k in open_):
            said = "; ".join(f"{name}: " + ", ".join(f"{k} {values[k]}" for k in open_) for name, values in records)
            played = next((values for name, values in records if name.endswith("collect/manifest.json")), None)
            raise SystemExit(
                f"{run}: the records of this run disagree about the search it collects with, and this launch does not "
                f"name it. {said}. Pass {' and '.join('--' + k.replace('_', '-') for k in open_)}."
                + ("" if played is None else " What the newest sealed collect was played with: "
                   + _search_flags({k: played[k] for k in open_}))
                + (" (a value that differs from this run's run_config.json also needs --allow-config-change)"
                   if run == Path(a.run_dir) and (run / RUN_CONFIG).is_file() else ""))
        for k in open_ if records else []:
            out[k] = (records[0][1][k], origin)
    return {k: out.get(k, (new, "the default of a new run")) for k, new in RECORDED_SEARCH.items()}


def collect_search_line(a: argparse.Namespace) -> str:
    """The search this launch collects with (an arm: its source collected with), and where each value comes from: a
    value nobody chose is said, not hidden."""
    (floor, floor_from), (batch, batch_from) = resolve_recorded_search(a).values()
    scale = "a fixed scale" if floor >= 2.0 else "Q stretched by its own spread, down to this floor"
    note = ("the C search's 1,024 leaves over all boards; run VO's line F used 64 with the fixed scale"
            if batch == 0 else "leaves over all boards")
    return (f"[simple_rl] collect search: q_spread_floor {floor:g} ({floor_from}; {scale}), "
            f"gumbel_target_batch {batch} ({batch_from}; {note})")


def _check_opening_draw(run_dir: Path, generation: int, train_jsonl: Path, settings: CollectSettings) -> None:
    from chess_anti_engine.selfplay.opening import _fen_reject_reason, seed_board_from_line
    from chess_anti_engine.simple_rl.openings import BookLine

    drawn, _, _, _ = draw_openings(gen_dir(run_dir, generation) / "collect", generation, train_jsonl, settings)
    if stage_done(train_jsonl.parent):  # split-openings already checked and formatted its lines
        return
    # Manual books must round-trip through the collector's game provenance.
    for line, book in {row["line"]: int(row["book"]) for row in drawn}.items():
        if reason := _fen_reject_reason(line):
            raise ValueError(f"{train_jsonl}: {reason} in {line!r}")
        board = seed_board_from_line(line)
        canonical = BookLine(book, board.root().fen(), tuple(m.uci() for m in board.move_stack)).line
        if line != canonical:
            raise ValueError(f"{train_jsonl}: use canonical opening {canonical!r} instead of {line!r}")


def validate_before_pinning(a: argparse.Namespace, run_dir: Path, stages: set[str]) -> None:
    """Raise every settings-only refusal BEFORE any side effect.

    Both ``run`` and a standalone stage call this ahead of ``check_run_config``
    (which pins run_config.json) and, for a stage, ahead of any unsealing or
    manifest removal, so a refused setting is neither pinned (dropping it again
    would need --allow-config-change) nor leaves lineage half-rewound.

    Every flag group is pinned whichever command runs, so every group's
    settings-only checks run always (a standalone ``collect`` pins the train
    flags too). ``stages`` names what will execute and adds the checks that read
    run state: "collect" generation 0's init flags and an arm's
    ``--collect-from`` source, "train" the init-optimizer source, the capped
    lineage and the snapshot plan against the phase's planned updates.
    """
    # These options are pinned even when the split is not available yet.
    try:
        validate_arena_options(a.eval_games, tuple(a.arena_arg or ()), sims=a.eval_sims, seed=a.eval_seed,
                               max_plies=a.eval_max_plies, max_concurrent_games=a.eval_concurrency,
                               opening_plies=a.eval_opening_plies, q_spread_floor=eval_q_spread_floor(a),
                               # A mixed training-only arm pins None. Validate the other flags as usual.
                               repetition_draw=eval_repetition_draw(a) or a.repetition_draw)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    settings = train_settings(a, run_dir)
    cs = collect_settings(a)
    try:
        validate_settings(cs)
    except ValueError as exc:
        raise SystemExit(f"collect settings refused: {exc}") from exc
    if a.command == "run" and cs.sf_opponent_one_in == 1 and cs.sf_opponent_no_train_rows:
        raise SystemExit("all-Stockfish meter-only mode has zero training rows; use the collect subcommand")
    if cs.sf_opponent_value_rows and int(settings.accum_steps) > 1 and float(settings.w_policy) > 0:
        raise SystemExit("--sf-opponent-value-rows requires --accum-steps 1 when training policy")
    if int(settings.accum_steps) > 1 and float(settings.w_policy) > 0 \
            and float(cs.full_prob) < 1.0 and bool(cs.fast_value_rows):
        # train_generation would refuse these value-only rows anyway (each micro-batch normalises
        # policy by its own has_policy count); refuse before the collect is pinned and spent.
        raise SystemExit(f"--accum-steps {settings.accum_steps} refused with --full-prob {cs.full_prob} "
                         "--fast-value-rows: fast plies store value-only rows, which accumulation refuses; "
                         "use --accum-steps 1 or drop --fast-value-rows")
    if float(settings.w_short_value) > 0 and not a.collect_from \
            and int(settings.short_value_horizon) not in parse_short_value_horizons(cs.short_value_horizons):
        # train_generation would refuse the rows anyway (their slot for the horizon is empty); refuse before the
        # collect is pinned and spent. An arm that references another run's collect (--collect-from) is checked
        # against that collect's own settings, which must equal this invocation's.
        raise SystemExit(f"--w-short-value {settings.w_short_value} trains horizon {settings.short_value_horizon}, "
                         f"but --short-value-horizons is {cs.short_value_horizons!r}: the rows this run collects "
                         f"would not carry it. Add {settings.short_value_horizon} to --short-value-horizons")
    # Verify only the split files this invocation will read. Training on a
    # referenced collect and inspecting a completed run need no source books.
    pending = run_stages_left(a, run_dir) if a.command == "run" else stages
    files: list[str] = []
    if "collect" in pending:
        files.append("train.jsonl")
    if "eval" in pending:
        files.extend(("eval.pgn", "summary.json"))
    if files:
        try:
            verify_split(Path(a.openings_dir), files=tuple(files))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"opening split refused: {exc}") from exc
    # Without the split's summary.json and an explicit --eval-opening-plies the
    # opening plies are unknowable, which only an executing `eval` must refuse.
    knowable = a.eval_opening_plies is not None or (Path(a.openings_dir) / "summary.json").is_file()
    if "eval" in stages or (not a.no_eval and knowable and eval_repetition_draw(a) is not None):
        eval_settings(a)
    if getattr(a, "generation", None) is not None:
        gens = [int(a.generation)]
    else:
        gens = list(range(1, int(getattr(a, "generations", 0) or 0) + 1))
    if "train" in stages:
        if settings.init_optimizer_state == "checkpoint" and not stage_done(gen_dir(run_dir, 1) / "train"):
            preflight_init_optimizer_source(a, run_dir, settings)
        to_train = gens if getattr(a, "generation", None) is not None else [
            g for g in gens if not stage_done(gen_dir(run_dir, g) / "train")]
        # The whole lineage, not just the windows: a model descends from every
        # earlier generation's rows (lineage_capped_collects).
        try:
            refuse_capped_collects(lineage_capped_collects(run_dir, max(to_train, default=0)), settings)
            for g in to_train:
                # A standalone redo unseals the old phase and may move all
                # later stages before train_generation gets to load_window.
                if a.command == "train" and a.redo:
                    preflight_train_redo(run_dir, g, settings)
                check_holdout_split(run_dir, g, settings)  # its notice is train_generation's to print
                # Knowable only once the phase's collects are sealed; otherwise
                # train_generation refuses before its first update.
                planned = planned_phase_updates(run_dir, g, settings)
                snaps = planned_snapshot_updates(run_dir, g, settings)
                if planned is not None and snaps is not None:
                    check_snapshot_plan(snaps, planned)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    if "collect" in stages:
        if not stage_done(gen_dir(run_dir, 0)) and bool(a.init_checkpoint) == bool(a.random_init):
            raise SystemExit("exactly one of --init-checkpoint / --random-init is required to create generation 0")
        if "collect" in pending and not a.collect_from:
            # Only the first pending draw has a known predecessor. Check before
            # pinning settings or rewinding stages, including for a manual book.
            redo = a.command == "collect" and a.redo
            first = next((g for g in gens if redo or not stage_done(gen_dir(run_dir, g) / "collect")), None)
            if first is not None:
                train_jsonl = Path(a.openings_dir) / "train.jsonl"
                try:
                    _check_opening_draw(run_dir, first, train_jsonl, cs)
                except (OSError, ValueError) as exc:
                    raise SystemExit(f"opening draw refused: {exc}") from exc
        if a.collect_from:
            to_collect = gens if getattr(a, "generation", None) is not None else [
                g for g in gens if not stage_done(gen_dir(run_dir, g) / "collect")]
            try:
                for g in to_collect:
                    target = gen_dir(run_dir, g) / "collect"
                    if (gen_dir(Path(a.collect_from), g) / "collect").resolve() == target.resolve():
                        raise ValueError("--collect-from: the source is this run")
                    if a.command == "collect" and a.redo and (stage_done(target) or later_sealed(run_dir, g, "collect")):
                        _reference_collect(a, run_dir, g, check_only=True)
                    else:
                        precheck_source(Path(a.collect_from), g, cs)
            except (OSError, ValueError) as exc:
                raise SystemExit(str(exc)) from exc


def preflight_init_optimizer_source(a: argparse.Namespace, run_dir: Path, settings: TrainSettings) -> None:
    """--init-optimizer-state checkpoint refusals that need only the init
    checkpoint's header: generation 1 trains from gen_0000/model.pt, a copy of
    --init-checkpoint (or the random init, which has no moments to start from)."""
    gen0 = gen_dir(run_dir, 0)
    if stage_done(gen0):
        kind = json.loads((gen0 / "manifest.json").read_text()).get("config", {}).get("kind")
        source = None if kind == "random_init" else gen0 / MODEL_FILE
    else:
        source = None if a.random_init else (Path(a.init_checkpoint) if a.init_checkpoint else None)
    if source is None:
        raise SystemExit("--init-optimizer-state checkpoint needs an --init-checkpoint with optimizer state; a "
                         "random init has none (use --init-optimizer-state fresh)")
    try:
        preflight_init_optimizer(source, settings)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def run_stages_left(a: argparse.Namespace, run_dir: Path) -> set[str]:
    """The stage kinds a ``run`` would still execute (a sealed stage is skipped)."""
    kinds = ["collect", "train"] + ([] if a.no_eval else ["eval"])
    return {k for g in range(1, int(a.generations) + 1) for k in kinds
            if not stage_done(gen_dir(run_dir, g) / k)}


def check_run_config(a: argparse.Namespace, run_dir: Path) -> None:
    """Pin the loop's settings at the first ``run``; refuse a silent change on resume."""
    current = {k: v for k, v in sorted(vars(a).items()) if k not in RUN_CONFIG_EXEMPT}
    # The rule the arena plays, not the flag's raw value (None = follow --draw-rule).
    current["eval_draw_rule"] = eval_draw_rule(a)
    current["eval_repetition_draw"] = eval_repetition_draw(a)
    # The search played, not the flags' raw values (None = the run's record, else a new run's default). main() has
    # resolved them already; this is for a caller that pins straight from parsed flags.
    current.update({k: value for k, (value, _) in resolve_recorded_search(a).items()})
    current["eval_q_spread_floor"] = eval_q_spread_floor(a)
    # Omit the default on disk, but always compare it to a previous explicit opt-in.
    recorded = dict(current)
    for key, off in (("search_heads_only", False), ("forward_form", "module"), ("forward_helpers", True)):
        if recorded.get(key, off) == off:
            recorded.pop(key, None)
    path = run_dir / RUN_CONFIG
    if not path.exists():
        write_json_atomic(path, {"settings": recorded, "changes": []})
        return
    stored = json.loads(path.read_text())
    # Only CURRENT flags are compared, so a key a later version removed (e.g.
    # collect_cuda_graphs, retired 2026-11-21: CUDA graphs are the only collect
    # path on CUDA) still loads from an older run_config.json, whatever its value.
    pinned = {**ADDED_SINCE_PINNING, **stored["settings"]}
    pinned["draw_rule"] = recorded_collect_draw_rule(pinned)
    pinned["eval_draw_rule"] = recorded_eval_draw_rule(stored["settings"])
    diff = {k: {"was": pinned.get(k), "now": v} for k, v in current.items() if pinned.get(k) != v}
    if not diff:
        return
    if not a.allow_config_change:
        if "draw_rule" in diff or "eval_draw_rule" in diff:
            # #1604: the new default must not silently switch a pinned run's game
            # rule, in its collect or in its evaluations (a run pinned before the
            # flag evaluated under claimable even where its collect was threefold).
            collect_rule, eval_rule = pinned["draw_rule"], pinned["eval_draw_rule"]
            fix = [] if a.draw_rule == collect_rule else [f"--draw-rule {collect_rule}"]
            if (a.eval_draw_rule or collect_rule) != eval_rule:  # what the arena would play after the fix
                fix.append(f"--eval-draw-rule {eval_rule}")
            raise SystemExit(f"run settings differ from {path}: {json.dumps(diff, default=str)}; this run was pinned "
                             f"under draw_rule {collect_rule}, eval_draw_rule {eval_rule}: pass {' '.join(fix)} to "
                             "continue it as it was pinned. (--allow-config-change switches the rule deliberately "
                             "from the next stage on, so the run's generations would then be played or evaluated "
                             "under different rules)")
        raise SystemExit(f"run settings differ from {path}: {json.dumps(diff, default=str)}; "
                         "pass --allow-config-change to adopt them from the next stage on")
    stored["changes"].append({"diff": diff, "argv": sys.argv})
    stored["settings"] = recorded
    write_json_atomic(path, stored)


def cmd_run(a: argparse.Namespace) -> int:
    run_dir = Path(a.run_dir)
    refuse_replay_run_dir(run_dir)
    markers = [Path(m) for m in (a.pause_marker or ())]
    blocked = blocking_markers(run_dir, markers)
    if blocked:
        print("not starting: " + "; ".join(blocked), file=sys.stderr)
        return EXIT_BLOCKED
    # GPU launch gate (docs/operations.md). `run` trains in-process and then starts the gated
    # arena_standard.py: the pass exports CAE_GPU_GATE_PASSED=<this pid>:simple_rl_loop, which
    # _child_env() carries to the arena so it does not refuse the GPU memory this driver holds.
    from chess_anti_engine.utils.gpu_gate import require_gpu_idle
    require_gpu_idle("simple_rl_loop", allow_reason=a.allow_busy_gpu, device=a.device)
    # Validate BEFORE creating anything: a refused setting leaves no run dir behind.
    validate_before_pinning(a, run_dir, {"collect", "train"} | run_stages_left(a, run_dir))
    run_dir.mkdir(parents=True, exist_ok=True)
    check_run_config(a, run_dir)
    init_run(run_dir, init_checkpoint=a.init_checkpoint, random_init=a.random_init,
             model_config=a.model_config, arch_from=a.arch_from, seed=a.seed)
    stages = [("collect", do_collect), ("train", do_train)]
    if not a.no_eval:
        stages.append(("eval", do_evaluate))
    # Share the parsed digest map across the sealed prefix. Each lookup
    # still stats the file, and verify_stage checks every manifest.
    cache: LineageCache | None = LineageCache(run_dir)
    verify_stage(run_dir, 0, "init", cache=cache)
    for g in range(1, int(a.generations) + 1):
        with ExitStack() as reading:
            train_args: dict[str, Any] = {}
            for name, fn in stages:
                if stage_done(gen_dir(run_dir, g) / name):
                    verify_stage(run_dir, g, name, cache=cache)
                    continue
                if cache is not None:
                    # write_manifest seeds new entries. Never flush a stale
                    # snapshot over them, even if more sealed stages follow.
                    cache.save()
                    cache = None
                blocked = blocking_markers(run_dir, markers)
                if blocked:
                    print(f"stopping before gen {g} {name}: " + "; ".join(blocked), file=sys.stderr)
                    return EXIT_BLOCKED
                if name == "collect" and int(a.collect_procs) > 1 and not a.collect_from:
                    # This process only waits for the collect processes: read the learn step's older inputs meanwhile.
                    # (One collect process plays in this one, which a second thread would slow.)
                    ahead = reading.enter_context(ReadAhead(run_dir, g, train_settings(a, run_dir)))
                    ahead.start()
                    train_args["ahead"] = ahead
                fn(a, run_dir, g, **(train_args if name == "train" else {}))
        # On resume, recheck the latest trained generation before advancing.
        # Older rows are history, and a later collect may still lack its train
        # metrics precisely because this invocation needs to finish that stage.
        if g < a.generations and stage_done(gen_dir(run_dir, g + 1) / "train"):
            continue
        if cache is not None:
            cache.save()
            cache = None
        code = tripwire_exit(a, run_dir, g)
        if code:
            return code
    return 0


def cmd_stage(a: argparse.Namespace) -> int:
    run_dir = Path(a.run_dir)
    refuse_replay_run_dir(run_dir)
    blocked = blocking_markers(run_dir, [Path(m) for m in (a.pause_marker or ())])
    if blocked:
        print("not starting: " + "; ".join(blocked), file=sys.stderr)
        return EXIT_BLOCKED
    stage = "eval" if a.command == "evaluate" else a.command
    # Before pinning, unsealing or unlinking anything: a refused setting must
    # leave run_config.json and the lineage exactly as they were.
    validate_before_pinning(a, run_dir, {stage})
    if (run_dir / RUN_CONFIG).exists():
        check_run_config(a, run_dir)  # the same pinned settings a `run` would be held to
    stage_dir = gen_dir(run_dir, a.generation) / stage
    if stage_done(stage_dir) and not a.redo:
        verify_before(run_dir, a.generation, stage, inclusive=True)
        print(f"{stage_dir} is already complete (manifest present); --redo to replace it", file=sys.stderr)
        if a.command == "evaluate" and a.tripwire:
            return tripwire_exit(a, run_dir, a.generation)
        return 0
    if a.redo_downstream and not a.redo:
        raise SystemExit("--redo-downstream needs --redo")
    downstream = later_sealed(run_dir, a.generation, stage)
    if downstream and not a.redo_downstream:
        raise SystemExit(f"gen {a.generation} {stage}: later stages are sealed "
                         f"({', '.join(f'gen {g} {s}' for g, s in downstream)}) and were built on this one; "
                         "pass --redo-downstream to unseal them (moved to <run>/superseded/), or redo a later stage")
    verify_before(run_dir, a.generation, stage, inclusive=False)
    if downstream:
        print(json.dumps({"redo_downstream": unseal_after(run_dir, a.generation, stage, include_self=True)}),
              flush=True)
    elif stage_dir.exists() and a.redo and stage_done(stage_dir):
        unseal_after(run_dir, a.generation, stage, include_self=True)  # rewind this stage's own side files
    if stage_dir.exists() and a.redo:
        if a.command == "collect" and not a.collect_from and (stage_dir / "manifest.json").exists():
            # The collect moves the sealed attempt aside whole (never deleted); its manifest goes with it.
            # (An arm's reference dir holds no games: it is rebuilt from the source.)
            os.replace(stage_dir / "manifest.json", stage_dir / UNSEALED_MANIFEST)
        (stage_dir / "manifest.json").unlink(missing_ok=True)  # unsealed until the redo's manifest lands
    if a.command == "collect":
        init_run(run_dir, init_checkpoint=a.init_checkpoint, random_init=a.random_init,
                 model_config=a.model_config, arch_from=a.arch_from, seed=a.seed)
    {"collect": do_collect, "train": do_train, "evaluate": do_evaluate}[a.command](a, run_dir, a.generation)
    return tripwire_exit(a, run_dir, a.generation) if a.command == "evaluate" else 0


def cmd_split(a: argparse.Namespace) -> int:
    books = []
    for spec in a.book:
        path, _, plies = spec.rpartition(":")
        if not path or not plies.isdigit():
            raise SystemExit(f"--book wants PATH:MAX_PLIES, got {spec!r}")
        books.append((Path(path), int(plies)))
    out = Path(a.out)
    existing = read_manifest(out)
    if existing is not None and not a.force:
        want = {"eval_lines": a.eval_lines, "salt": a.salt,
                "books": [{"path": str(p), "max_plies": m, "book": i + 1} for i, (p, m) in enumerate(books)]}
        have = {k: existing.get("config", {}).get(k) for k in want}
        if have != want:
            raise SystemExit(f"{out} was split with different settings {have}; asked for {want}. "
                             "Use another --out, or --force to replace it")
        try:
            verify_split(out, books=books)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"{exc}. Use another --out, or --force to replace the split") from exc
        print(f"{out} already split with these settings (manifest present); --force to redo", file=sys.stderr)
        return 0
    try:
        summary = split_openings(books=books, out_dir=out, eval_lines=a.eval_lines, salt=a.salt)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(summary), flush=True)
    return 0


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------

def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-dir", required=True)
    p.add_argument("--openings-dir", required=True, help="output of split-openings")
    p.add_argument("--seed", type=int, default=20261119)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=0, help="torch intra-op threads (0 = torch default)")
    p.add_argument("--pause-marker", action="append",
                   help="refuse to start a stage while this file exists (repeatable)")
    g = p.add_argument_group("generation 0")
    g.add_argument("--init-checkpoint", default=None, help="start from this Trainer checkpoint (e.g. the SL base)")
    g.add_argument("--random-init", action="store_true", help="start from random weights")
    g.add_argument("--model-config", default=None, help="JSON of ModelConfig overrides for --random-init")
    g.add_argument("--arch-from", default=None, help="checkpoint whose embedded arch --random-init starts from")

    c = p.add_argument_group("collect")
    c.add_argument("--games", type=int, default=2000)
    c.add_argument("--concurrency", type=int, default=None,
                   help="concurrent game slots PER collect process (default: the run's pinned value, else by "
                        "--sims from collect.CUDA_COLLECT_SHAPES on CUDA -- 64 at <= 16 sims, 128 above -- "
                        "and 64 on CPU)")
    c.add_argument("--sims", type=int, default=64,
                   help="simulations per TARGET (full) ply; the arena's budget is --eval-sims, independent")
    c.add_argument("--full-prob", type=float, default=1.0,
                   help="playout cap randomisation: share of plies searched at --sims and stored as policy "
                        "rows; the rest search --fast-sims and store no policy target (1.0 = off)")
    c.add_argument("--fast-sims", type=int, default=16)
    c.add_argument("--fast-value-rows", action="store_true",
                   help="keep fast plies as value-only rows (default: fast plies store no row)")
    c.add_argument("--no-tree-reuse", action="store_true",
                   help="search every ply from a fresh root (default: carry the chosen subtree, as production)")
    c.add_argument("--topk", type=int, default=16)
    c.add_argument("--c-scale", type=float, default=0.1)
    c.add_argument("--c-visit", type=float, default=50.0)
    c.add_argument("--no-target-q-rescale", action="store_true",
                   help="stored target uses sigma in absolute Q units (GumbelConfig.target_q_rescale=False)")
    c.add_argument("--policy-temp", type=float, default=1.0, help="search prior temperature (gumbel_policy_temp)")
    c.add_argument("--target-untempered-prior", action="store_true")
    c.add_argument("--root-full-width", action="store_true",
                   help="evaluate every unvisited legal root child once before sequential halving and choose the "
                        "--topk candidates with sigma(q) (GumbelConfig.root_full_width); the round-0 simulations "
                        "are spent on top of --sims and counted in search_budget")
    c.add_argument("--repetition-draw", choices=SEARCH_DRAW_RULES, default="any_twofold",
                   help="search-time twofold rule (GumbelConfig.repetition_draw, #1581): any_twofold (default, "
                        "legacy: a repeat of any earlier game position is a draw) or in_tree_twofold (lc0: only "
                        "a repeat of a position at or after the search root; pre-root history needs a threefold)")
    c.add_argument("--q-spread-floor", type=float, default=None,
                   help="floor on the completed-Q spread the min-max rescale divides by (GumbelConfig."
                        "q_spread_floor, #1582), in (0, 2]. Default: what the run (for an arm, its source) has on "
                        "record, 1e-8 where the record predates the flag, refused where its records disagree; a new "
                        "run gets 2.0, a fixed scale (run VO's line F). 1e-8 = the legacy epsilon: Q is stretched by "
                        "its own spread")
    c.add_argument("--vloss-weight", type=int, default=1)
    c.add_argument("--gumbel-target-batch", type=int, default=None, metavar="N",
                   help="leaves one search call gathers over all its games before they are evaluated (SearchConfig."
                        "gumbel_target_batch): 0 = the C search's 1024, which spans several visits of a halving round; "
                        "smaller = fresher tree, more and smaller network calls; 1 = every visit. Default: what the "
                        "run (for an arm, its source) has on record; 0 for a new run")
    c.add_argument("--interior-raw-value", action="store_true",
                   help="the Gumbel descent completes unvisited children from the network value of the node, as "
                        "mctx does, instead of the running mean (GumbelConfig.interior_raw_value). stats.json counts "
                        "the selection steps it takes (interior_stats.raw_value_selections). Refused with "
                        "--interior-puct")
    c.add_argument("--interior-puct", default=None, metavar="C_PUCT,FPU",
                   help="descend below the root by PUCT at these constants (GumbelConfig.full_tree off, c_puct, "
                        "fpu_reduction); the root stays Gumbel. stats.json counts its steps "
                        "(interior_stats.puct_selections). Default: the Gumbel descent")
    c.add_argument("--gumbel-leaf-cache-entries", type=int, default=0, metavar="N",
                   help="cross-ply leaf cache per collect process (SearchConfig.gumbel_leaf_cache_entries, "
                        "mcts/leaf_cache.py): 0 (default) = off. N > 0 answers a leaf whose encoded input this "
                        "process's network already evaluated instead of sending it to the network; the share "
                        "depends on the search shape (docs/simple_rl_loop.md). The search is unchanged for a forward "
                        "that gives a row the same output in any batch; on a GPU a cached answer carries the "
                        "numerics of the batch it was computed in. Banked per process as stats leaf_cache")
    c.add_argument("--gumbel-per-board-rounds", action="store_true",
                   help="each game starts its next halving round as soon as its own visits are back, instead of "
                        "waiting for the game with the most visits per candidate (SearchConfig.gumbel_per_board_rounds). "
                        "Needs --gumbel-target-batch 1. Fewer network calls; under --repetition-draw in_tree_twofold "
                        "every game's search is unchanged (with a per-row evaluator), under any_twofold two games in "
                        "the same position and history can share transpositions and then differ")
    c.add_argument("--temp-start", type=float, default=0.5, help="move temperature on the first ply after the book")
    c.add_argument("--temp-floor", type=float, default=0.1)
    c.add_argument("--temp-decay-plies", type=int, default=10)
    c.add_argument("--root-noise", type=float, default=1.0, help="root Gumbel noise scale (production 1.0)")
    c.add_argument("--root-noise-after", type=float, default=0.5)
    c.add_argument("--root-noise-decay-start-move", type=int, default=12)
    c.add_argument("--root-noise-decay-moves", type=int, default=3)
    c.add_argument("--max-plies", type=int, default=450)
    c.add_argument("--draw-rule", choices=DRAW_RULES, default=DEFAULT_DRAW_RULE,
                   help="game-end draw rule for the collect and (unless --eval-draw-rule) the arena (#1604): "
                        "threefold (default) draws only a position that has occurred three times, or clock 100; "
                        "claimable is the legacy rule (drawn as soon as the side to move could claim; strict route, "
                        "--syzygy, only). Pinned in run_config.json: a run pinned before the flag reads as claimable "
                        "with --syzygy and threefold without (what its collect played)")
    c.add_argument("--resign-threshold", type=float, default=None, metavar="V",
                   help="calibrated hard resign (default off; chess_anti_engine/selfplay/resign.py): a game ends, a "
                        "loss for the side to move, once that side's FULL-search root value (survivor completed Q, "
                        "side-to-move POV, W-L in [-1, 1]) is <= V on --resign-consecutive consecutive full plies of "
                        "its own, at least --resign-min-ply plies after the start and outside tablebase reach. "
                        "Fast-search plies neither count nor reset. In [-1, 0). Pinned in run_config.json")
    c.add_argument("--resign-consecutive", type=int, default=1, metavar="N",
                   help="counted (full-search) plies of the resigning side in a row at or below --resign-threshold")
    c.add_argument("--resign-min-ply", type=int, default=0, metavar="P",
                   help="no resign before this many plies after the game's starting position")
    c.add_argument("--resign-playthrough", type=float, default=0.1, metavar="F",
                   help="share of the games that meet the resign condition that play on to their real end and "
                        "measure the false-resign rate (rolled per game from the process seed and dole index); "
                        "1.0 = measure only, never resign")
    c.add_argument("--resign-false-max", type=float, default=0.05, metavar="R",
                   help="stats.json WARNING when the false-resign rate's Wilson 95%% upper bound exceeds R "
                        "(changes no game)")
    c.add_argument("--syzygy", default=None, help="Syzygy path(s); enables the strict rule50 TB route")
    c.add_argument("--sf-path", default=None, help="Stockfish binary (required by play_batch; labels unused)")
    c.add_argument("--sf-nodes", type=int, default=1)
    c.add_argument("--no-sf-labels", dest="sf_labels", action="store_false",
                   help="make no P1 Stockfish label query (CollectSettings.sf_labels): the rows' SF label fields are "
                        "absent, nothing this loop trains or checks reads them, the games are the same games. "
                        "Needs --sf-nodes 1: a run pinned at another value must also pass --sf-nodes 1 when it "
                        "switches the labels off")
    share = c.add_mutually_exclusive_group()
    share.add_argument("--sf-opponent-half", action="store_const", const=2, dest="sf_opponent_one_in",
                       help="collect half of games against CPU Stockfish (equivalent to --sf-opponent-one-in 2)")
    share.add_argument("--sf-opponent-one-in", type=int, metavar="N",
                       help="play two Stockfish games per 2N doled games in each process (default off)")
    c.add_argument("--sf-opponent-regret", type=float,
                   help="play UCI bestmove at zero, otherwise sample uniformly within this win-score gap")
    c.add_argument("--sf-opponent-multipv", type=int, default=4)
    c.add_argument("--sf-opponent-workers", type=int, default=1, help="CPU engines per collect process")
    c.add_argument("--sf-opponent-sha256", help="required pinned SHA-256 of the Stockfish binary")
    c.add_argument("--sf-opponent-nodes", type=int, default=5000,
                   help="nodes per Stockfish opponent move, independent of --sf-nodes for P1 labels")
    c.add_argument("--sf-opponent-value-rows", action="store_true",
                   help="retain outcome-only rows from Stockfish's seat (default off)")
    c.add_argument("--sf-opponent-no-train-rows", action="store_true",
                   help="play and report Stockfish games without writing their training rows (default off)")
    c.add_argument("--sf-opponent-pid", action="store_true",
                   help="drive the shared difficulty controller from completed Stockfish blocks")
    c.add_argument("--sf-opponent-pid-target", type=float, default=0.50, help="DeepFin score target")
    c.add_argument("--sf-opponent-pid-max-step", type=float,
                   default=COLLECT_SETTINGS_ADDED_SINCE["sf_opponent_pid_max_step"],
                   help="absolute regret step cap per observation (default 0.01)")
    c.add_argument("--sf-opponent-pid-ema-alpha", type=float,
                   default=COLLECT_SETTINGS_ADDED_SINCE["sf_opponent_pid_ema_alpha"],
                   help="weight of the latest score observation in the EMA (default 0.03)")
    c.add_argument("--sf-opponent-pid-emergency-ease-step", type=float,
                   default=COLLECT_SETTINGS_ADDED_SINCE["sf_opponent_pid_emergency_ease_step"],
                   help="emergency regret increase before applying the step cap (default 0.01)")
    c.add_argument("--sf-opponent-pid-nodes", action="store_true",
                   help="enable the controller's node stage when regret reaches its floor")
    c.add_argument("--sf-opponent-block-games", type=int, default=COLLECT_SETTINGS_ADDED_SINCE["sf_opponent_block_games"],
                   help="Stockfish games per scheduling block in either Stockfish arm (even)")
    c.add_argument("--book-mix", default="0.95,0.05", help="per-book game share, book order of split-openings")
    c.add_argument("--opening-sampling", choices=("cycle", "independent"), default="cycle",
                   help="cycle (default): walk each book's seeded permutation across generations, reusing no line "
                        "before the book is used up; independent: a fresh draw every generation")
    c.add_argument("--start-lines", default="", metavar="FILE",
                   help="with --start-share: a list of starts (JSON lines, {\"id\", \"line\"}, a line in the opening book's "
                        "grammar) that begin a share of the games in place of their book line. '{generation}' in the path "
                        "is the generation, four digits. Off by default (simple_rl/start_lines.py). Pinned")
    c.add_argument("--start-share", type=float, default=0.0, metavar="SHARE",
                   help="with --start-lines: the share of the generation's games that begin from the list (above 0, at "
                        "most 0.5, rounded down). A list with fewer rows left gives fewer games; the rest stay with the "
                        "book. The seed and the generation choose the games. Pinned")
    c.add_argument("--dup-sketch-budget", type=int, default=4_000_000,
                   help="hashes kept by the constant-memory cross-generation duplicate estimator (~8 bytes each)")
    c.add_argument("--exact-repeat-vs-previous", action="store_true",
                   help="compute repeat_rate_vs_previous exactly over every earlier row (memory grows with the run)")
    c.add_argument("--rows-per-shard", type=int, default=20000)
    c.add_argument("--eval-max-batch", type=int, default=None,
                   help="CUDA evaluator batch cap (default: the search's leaf-buffer size at this "
                        "--concurrency / --topk; a smaller value is refused -- it would drop leaf evaluations)")
    c.add_argument("--search-heads-only", action="store_true",
                   help="collect with just the policy_own and wdl outputs. Pinned, off by default. "
                        "Leaves training and the separate eval stage unchanged.")
    c.add_argument("--short-value-horizons", default="", metavar="H[,H...]",
                   help="store short-term value targets on every written row: per horizon H (mean plies; registered: "
                        "4, 8, 16, 32; increasing, comma-separated) the exponentially weighted average, decay "
                        "1 - 1/H, of the game's search root values (W, D, L) from the row's ply on, in the row's "
                        "point of view, with the final outcome past the last ply. Full and fast plies both enter "
                        "the average; rows are still written for full plies only. The games played are unchanged. "
                        "Default '' = off (rows as before). Trained by --w-short-value")
    c.add_argument("--carry-games", action="store_true",
                   help="do not drain: keep every board occupied until --games games have finished, save the unfinished "
                        "ones with the generation, and play them on in the next one with its net. No game is dropped. "
                        "Needs --no-tree-reuse. Pinned, off by default: a run with unfinished games cannot switch it off. "
                        "The first generation after an empty start finishes the shorter games (once)")
    c.add_argument("--collect-evaluator", choices=("per-process", "shared"), default="per-process",
                   help="who runs the network: per-process (default) = each collect process loads the model and "
                        "runs its own evaluator; shared = the collect processes search on the CPU only and ONE owner "
                        "process holds the model on --device and serves them all through shared memory (one CUDA "
                        "context). Without --collect-coalesce-rows it forwards each request alone, the per-process "
                        "forwards (simple_rl/shared_evaluator.py). Pinned")
    c.add_argument("--collect-coalesce-rows", type=_coalesce_rows, default=0, metavar="N|auto",
                   help="--collect-evaluator shared only: merge the queued requests of several collect processes "
                        "into one forward batch of at most N rows; auto = the largest multiple of the forward chunk "
                        "within the evaluator's capacity. 0 (default) = off. Can change bf16 outputs (rows share "
                        "other forwards): pinned, not execution-only")
    c.add_argument("--collect-coalesce-wait-ms", type=float, default=1.0, metavar="MS",
                   help="with --collect-coalesce-rows: how long the oldest queued request waits for other "
                        "processes' requests before its batch goes (default 1 ms). Pinned")
    c.add_argument("--forward-form", choices=FORWARD_FORMS, default="module",
                   help="how each collect process runs its network: module (default) = the loaded net under bf16 autocast; "
                        "lean16_compiled = the same net rewritten in fp16 and compiled by torch, one program per batch "
                        "size, kept in <run>/forward-cache (simple_rl/compiled_forward.py). Other rounding, so other "
                        "games: pinned. A fault in compiling ends the collect. Needs --search-heads-only")
    c.add_argument("--no-forward-helpers", dest="forward_helpers", action="store_false",
                   help="with a compiled --forward-form: keep torch's compile helpers (33 processes on a machine with 32 processors) away from each "
                        "collect process, which finds its programs in forward-cache. The process that fills it has them. The same programs run. Pinned")
    c.add_argument("--eval-chunk-rows", type=int, default=None, metavar="N",
                   help="TEMPORARY, for the N comparison: most rows one network forward of the CUDA evaluator "
                        "runs (1..2048); a larger leaf batch is forwarded in row-ordered chunks (same search, results "
                        "equal up to bf16 batching effects). Default: the evaluator's CUDA-graph row cap (512), so "
                        "every forward replays a graph; chunks above 512 rows run EAGER, counted in "
                        "cuda_graph_stats eager_over_max_rows, which is 0 only at <= 512. Bounds peak GPU memory; "
                        "recorded as eval_chunk_rows_realised")
    c.add_argument("--collect-procs", type=int, default=None, metavar="K",
                   help="collect processes sharing the device, each playing a disjoint slice of the openings "
                        "with its own seed (pinned: it sets the RNG streams). Default: the run's pinned value, "
                        "else by --sims from collect.CUDA_COLLECT_SHAPES on CUDA (8 at <= 16 sims, 3 above) and "
                        "1 on CPU (with --collect-devices: that many per device). Refused, never stepped down, "
                        "when it would not fit in usable GPU memory")
    c.add_argument("--collect-devices", default=None, metavar="DEV[,DEV...]",
                   help="(collect only; accepted and unused by train / evaluate, like the other collect flags) "
                        "comma-separated devices of --device's type (e.g. cuda:0,cuda:1) for the collect "
                        "processes: process k plays on device k mod N, with the seed, openings and per-game "
                        "streams of --collect-procs unchanged, so it is placement only (not pinned, not part of an "
                        "interrupted collect's plan: a resume on another list keeps the finished games; recorded per "
                        "process as stats.procs[].device and .model_device). Every device must get a process (--collect-procs >= N) "
                        "and is memory-checked for its own processes. Default: every process on --device")
    c.add_argument("--collect-from", default=None, metavar="SOURCE_RUN_DIR",
                   help="training arm: seal each collect as a verified reference to SOURCE_RUN_DIR's sealed "
                        "collect of the same generation instead of playing games (same gen-0 model, actor, "
                        "TRAIN openings and collect flags required; see docs/simple_rl_loop.md)")

    _train_args(p)
    _eval_args(p)


def _train_args(p: argparse.ArgumentParser) -> None:
    """The train step's flags: the loop's stages and ``replay`` share this one definition."""
    t = p.add_argument_group("train")
    t.add_argument("--presentations", type=int, default=1,
                   help="times each trainable row is presented in its lifetime, shuffled, without replacement: "
                        "1 = in its own generation's phase; 2 (the cap) = that phase and the next")
    t.add_argument("--sample-with-replacement", action="store_true",
                   help="NON-DEFAULT: uniform sampling with replacement over --window generations "
                        "for --updates / --passes (no per-row presentation guarantee)")
    t.add_argument("--window", type=int, default=None, help="with --sample-with-replacement: last K generations (4)")
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--updates", type=int, default=0, help="with --sample-with-replacement: optimizer updates")
    t.add_argument("--passes", type=float, default=None,
                   help="with --sample-with-replacement: updates = passes * window rows / batch (1.0)")
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--lr-floor", type=float, default=None, help="cosine floor (default = --lr, i.e. flat)")
    t.add_argument("--warmup-steps", type=int, default=0)
    t.add_argument("--warmup-start", type=float, default=0.0)
    t.add_argument("--optimizer", default="nadamw")
    t.add_argument("--optimizer-state", choices=("fresh", "continue"), default="fresh")
    t.add_argument("--init-optimizer-state", choices=("fresh", "checkpoint"), default="fresh",
                   help="generation 1: 'checkpoint' starts from the init checkpoint's optimizer moments and "
                        "step counters (refused if it has none, or its parameter layout / hyperparameters differ; "
                        "its scheduler is not restored -- this run's --lr schedule drives the rate)")
    t.add_argument("--matrix-optimizer-scope", default="default", choices=MATRIX_OPTIMIZER_SCOPES,
                   help="Aurora/Muon (and SOAP) only, refused with any other optimizer: which matrices the "
                        "matrix group owns (the SL base used mlp_out)")
    t.add_argument("--optimizer-hparams-source", default="trainer", choices=OPTIMIZER_HPARAM_SOURCES,
                   help="where every unset optimizer knob below comes from: 'trainer' (default, unchanged) = the "
                        "Trainer's constructor defaults; 'init-checkpoint' = the run's init checkpoint's saved "
                        "Aurora param groups and zclip on/off (refused unless it holds the Trainer's Aurora "
                        "layout); the resolved values and their source are recorded in the train manifest")
    t.add_argument("--matrix-lr-multiplier", type=float, default=None,
                   help="Aurora/Muon: matrix group lr = --lr x this (Trainer default 20)")
    t.add_argument("--matrix-weight-decay", type=float, default=None, help="Aurora/Muon matrix group (default 1e-4)")
    t.add_argument("--aux-weight-decay", type=float, default=None,
                   help="Aurora/Muon AdamW decay group (default 1e-4)")
    t.add_argument("--aurora-pp-iterations", type=int, default=None, help="Aurora (Trainer default 2; SL base 3)")
    t.add_argument("--aurora-pp-beta", type=float, default=None, help="Aurora (Trainer default 0.5; SL base 0.25)")
    t.add_argument("--aurora-polar-steps", type=int, default=None, help="Aurora (Trainer default 12; SL base 8)")
    t.add_argument("--aurora-polar-method", default=None,
                   help="Aurora (Trainer default simple; SL base polar_express)")
    t.add_argument("--aurora-polar-dtype", default=None, help="Aurora (Trainer default auto; SL base fp16)")
    t.add_argument("--grad-clip", default=None, choices=GRAD_CLIP_MODES,
                   help="gradient clipping (default none, unchanged; the SL base ran zclip): zclip = the "
                        "Trainer's adaptive z-score clip with a 25-step warmup")
    t.add_argument("--zclip-max-norm", type=float, default=None, help="zclip's hard cap (default: none)")
    t.add_argument("--lr-schedule", default="flat", choices=("flat", "cosine-phase"),
                   help="flat (default, unchanged): --lr for the whole phase; cosine-phase: one cosine from --lr "
                        "(after warmup) to --lr-floor over the phase's planned optimizer updates (exact-once, "
                        "fresh optimizer state; the SL base's run decayed)")
    t.add_argument("--reapply-optimizer-hparams", action="store_true",
                   help="on a restore (--optimizer-state continue, --init-optimizer-state checkpoint): apply the "
                        "requested lr / lr floor and this run's configured param-group hyperparameters onto "
                        "the restored optimizer (default: refuse when any differs from the checkpoint's)")
    t.add_argument("--adopt-checkpoint-optimizer-hparams", action="store_true",
                   help="on a restore: KEEP the checkpoint's param-group hyperparameters (weight decay, betas, "
                        "Aurora polar knobs, ...) where they differ from this run's configured ones; recorded. "
                        "Exclusive with --reapply-optimizer-hparams; never adopts lr / lr floor")
    t.add_argument("--allow-capped-collect-rows", action="store_true",
                   help="train on rows from collects whose evaluator cap could absorb search leaves (default: "
                        "refused; when allowed the phase records trained_on_capped_rows)")
    t.add_argument("--pack-window-rows", action="store_true",
                   help="hold the train window's x / legal_mask bit-packed in host RAM (about 6.8 KB/row instead "
                        "of 28 KB): the input encoding's declared binary planes are verified 0/1 on every row "
                        "(a row that is not is refused), and each served batch is rebuilt bit-identically")
    t.add_argument("--snapshot-updates", default=None, metavar="N[,N...]",
                   help="exact-once schedule: after these optimizer update counts of each phase write "
                        "train/snapshots/step_<N>/ (weights-only model.pt + metrics.json); strictly increasing, "
                        "each <= the phase's planned updates; training is unchanged (bit-identical on CPU)")
    t.add_argument("--snapshot-rows", default=None, metavar="N[,N...]",
                   help="exact-once schedule, instead of --snapshot-updates: snapshot after the first optimizer "
                        "step at which N rows have been presented (matched samples across effective batches; "
                        "the resolved update counts are recorded)")
    t.add_argument("--accum-steps", type=int, default=1,
                   help="gradient accumulation: one optimizer step per N micro-batches of --batch-size rows "
                        "(effective batch = batch-size x N; every row's loss coefficient is 1/effective batch, "
                        "so the step's gradient is the native big batch's). Warmup, the LR schedule and "
                        "--snapshot-updates count optimizer steps. Refused with a KL anchor, an SL share, or phase rows "
                        "missing a trained head's target (e.g. value-only playout-cap rows). "
                        "Default 1 (no accumulation)")
    t.add_argument("--value-head-lr-mult", type=float, default=1.0, metavar="M",
                   help="value-head step multiplier in (0, 1]: after every optimizer step each WDL value-head "
                        "parameter is set to old + M * (new - old), so its update (adaptive step and decoupled weight "
                        "decay) is M times what the optimizer computed, for any --optimizer; the optimizer state is "
                        "untouched, so --optimizer-state continue from a phase trained without it is exact. 1 = off "
                        "(nothing installed). Pinned in run_config.json; the train summary's value_head_lr records "
                        "the realised step ratio. Unlike --w-wdl, which an Adam-family optimizer normalises away for "
                        "parameters only the value loss reaches")
    t.add_argument("--weight-average", choices=WEIGHT_AVERAGE_MODES, default="off",
                   help="the AVERAGED weights play, the raw weights train: after every optimizer step the phase "
                        "updates an average of the weights (float64, any --optimizer) and writes it as "
                        "train/model_avg.pt beside the raw model.pt. The next generation's collect and the loop's "
                        "arena play model_avg.pt; the next phase trains from model.pt and its optimizer state. tail = "
                        "uniform mean of the phase's updates (all of them at the default --weight-average-tail-start 0); ema = "
                        "per-update exponential average (--weight-average-decay), carried across generations. "
                        "Pinned in run_config.json; off (default) changes no file")
    t.add_argument("--weight-average-tail-start", type=float, default=0.0, metavar="FRACTION",
                   help="with --weight-average tail: the first update averaged is ceil(FRACTION x the phase's "
                        "planned updates) (at least 1); the final update is always included. In [0, 1); default 0 = "
                        "every update of the phase, uniformly")
    t.add_argument("--weight-average-decay", type=float, default=0.99, metavar="D",
                   help="with --weight-average ema: m <- D * m + (1 - D) * w after every update, m starting at 0 "
                        "and published bias-corrected, m / (1 - D^n). In (0, 1); default 0.99. A change across an "
                        "EMA carry restarts the EMA (needs --allow-config-change)")
    t.add_argument("--value-rows-per-game", type=int, default=0, metavar="R",
                   help="train the WDL term on R rows per game only (the R with the smallest "
                        "sha256(game_id, ply): deterministic, independent of row order and resume); the policy "
                        "term stays on every stored row. Normalised per chosen row over the phase (each chosen "
                        "row's weight is 1 / its share of network-turn rows), so --w-wdl keeps its meaning. "
                        "Pinned in run_config.json. Refused with --accum-steps > 1, --sl-mix-frac > 0 or "
                        "--w-wdl 0. Default 0 = every row (unchanged)")
    t.add_argument("--value-game-weighting", choices=("position", "sqrt", "game"), default="position",
                   help="per-game weight of the WDL term (chess_anti_engine/simple_rl/game_weighting.py): each value "
                        "row of a game with n usable value rows (network-turn rows of its whole collect) is weighted "
                        "n ** -a, a = 0 (position), 1/2 (sqrt) or 1 (game: every game the same total weight), "
                        "normalised to mean 1 over the phase's value rows so --w-wdl keeps its meaning. Rows, the "
                        "policy term, sampling and the optimizer are untouched. Verifies game ids and row counts "
                        "against the shards and games.jsonl first; the train summary's value_game_weighting records "
                        "the weights by game length, outcome and opponent. Pinned in run_config.json. Refused with "
                        "--value-rows-per-game, --sl-mix-frac > 0 or --w-wdl 0. Default position = unchanged")
    t.add_argument("--w-sibling", type=float, default=0.0,
                   help="sibling-ordering value term: w * mean over child pairs of (min visits / 64) * "
                        "Huber_0.2(v(A) - v(B) - (q_A - q_B)), children through the same net in the same step "
                        "(chess_anti_engine/simple_rl/sibling.py). Needs --sibling-dir; refused with "
                        "--accum-steps > 1 or --sample-with-replacement; chains with --kl-policy/--kl-wdl; "
                        "independent of --value-rows-per-game (which masks root rows only). Default 0 = off "
                        "(the default path is unchanged)")
    t.add_argument("--sibling-rows", type=int, default=128,
                   help="with --w-sibling: how many of each batch's rows (the first that carry pairs, in the "
                        "batch's shuffled order) present their pairs. Default 128")
    t.add_argument("--sibling-chunk-pairs", type=int, default=64,
                   help="with --w-sibling: at most this many pairs per forward; each chunk backpropagates inside "
                        "the penalty hook, so peak memory is the root batch + one chunk. Gradient-equivalent at "
                        "any value (float summation order); there is no unchunked path. Default 64")
    t.add_argument("--sibling-loss", choices=("diff", "order"), default="diff",
                   help="with --w-sibling: the term's form. diff (default, the registered form): Huber_0.2 of "
                        "dv - dq, the size of the difference as well as its sign. order: (min visits / 64) * "
                        "relu(min(--sibling-order-margin, |dq|) - sign(dq) * dv) on pairs with |dq| >= "
                        "--sibling-order-min-dq: zero once the net orders the pair as the search does, by the margin "
                        "capped at the search's own gap")
    t.add_argument("--sibling-unit", choices=("pairs", "roots"), default="pairs",
                   help="with --sibling-loss order: pairs (default; the K sampled pairs per row) or roots (a root-list "
                        "sidecar made with simple_rl_sibling_pairs.py --unit roots: every pair among each root's "
                        "children with >= min visits; --sibling-rows is then roots per batch)")
    t.add_argument("--sibling-order-margin", type=float, default=None,
                   help="with --sibling-loss order (required there): the ranking margin's ceiling, >= 0; "
                        "each pair's margin is min(this, |dq|)")
    t.add_argument("--sibling-order-min-dq", type=float, default=None,
                   help="with --sibling-loss order (required there): pairs with |dq| below it contribute nothing; > 0")
    t.add_argument("--sibling-dir", default=None,
                   help="with --w-sibling: directory holding gen_<g>/ sidecars written by "
                        "scripts/simple_rl_sibling_pairs.py for every generation the phase trains on")
    t.add_argument("--mirror-prob", type=float, default=0.5)
    t.add_argument("--mirror-rule", choices=MIRROR_RULES, default="no_castling_rights",
                   help="which rows the left-right mirror may flip: no_castling_rights (default) keeps every row "
                        "with a castling right for either side unmirrored (its flip is an impossible position); "
                        "all = the legacy rule, every run before this flag (use it to reproduce or resume them)")
    t.add_argument("--w-policy", type=float, default=1.0)
    t.add_argument("--w-wdl", type=float, default=1.0, help="0 = policy only")
    t.add_argument("--w-soft", type=float, default=0.0,
                   help="weight of the soft-policy term: CE of the policy_soft head to the main policy target at "
                        "--soft-policy-temp, on the main policy term's rows. The target is derived in the learn step "
                        "from the stored main target, so collection is unchanged. Default 0 = off (nothing derived, "
                        "the term is not in the loss). Refused with --sl-mix-frac > 0")
    t.add_argument("--soft-policy-temp", type=float, default=2.0, metavar="T",
                   help="with --w-soft: the soft target is the stored policy target ** (1 / T), renormalised. "
                        "Default 2.0 (what collection's stored soft field is); > 0; refused off the default "
                        "without --w-soft")
    t.add_argument("--w-future", type=float, default=0.0,
                   help="weight of the future-policy term: CE of the policy_future head to the stored improved "
                        "policy of the mover's own move two plies on (rows that have one). Default 0 = off (the "
                        "target is not loaded). Refused on rows that do not store it, with --accum-steps > 1 or "
                        "--sl-mix-frac > 0")
    t.add_argument("--w-moves-left", type=float, default=0.0,
                   help="weight of the moves-left term (smooth L1 on the stored target). Default 0 = off. Refused "
                        "on rows that do not store it or with --sl-mix-frac > 0")
    t.add_argument("--policy-surprise-mix", type=float, default=0.0, metavar="M",
                   help="policy-surprise weighting, M in [0, 1]: each policy row's MAIN policy term is weighted "
                        "(1 - M) + M * KL / mean KL, KL = KL(stored policy target || stored root prior), the mean "
                        "over the trainable policy rows of the row's own collected generation (weights have mean 1 "
                        "per generation; the same in both presentations, in any batch order, on a resume). The "
                        "value and auxiliary terms are untouched. The train summary's policy_surprise records the "
                        "weight distribution. Default 0 = off (no weight attached). Refused on rows without root "
                        "statistics, with --w-policy 0 or --sl-mix-frac > 0, and (as the auxiliary weights) with "
                        "a policy prior mix below 1 or a policy target temperature other than 1")
    t.add_argument("--policy-surprise-cap", type=float, default=0.0, metavar="C",
                   help="with --policy-surprise-mix: surprise weights above C are set to C and NOT renormalised (a "
                        "capped generation's mean weight is below 1; policy_surprise records the cap, the capped "
                        "rows and the largest uncapped weight). Default 0 = off (uncapped); otherwise >= 1; refused "
                        "without --policy-surprise-mix")
    t.add_argument("--w-short-value", type=float, default=0.0,
                   help="weight of the short-term value term: soft CE of the sf_eval value head (3 logits; unused by "
                        "this loop otherwise, never read by search) to the stored short-term value target of "
                        "--short-value-horizon, on rows that carry it. The main value term (--w-wdl) is untouched; "
                        "the per-row value weight (--value-game-weighting) applies to this term too; "
                        "--value-head-lr-mult does not cover the head. Default 0 = off (the target is not loaded). "
                        "Refused on rows that do not store the horizon, with --accum-steps > 1 when a row lacks "
                        "the target, or with --sl-mix-frac > 0")
    t.add_argument("--short-value-horizon", type=int, default=8, metavar="H",
                   help="with --w-short-value: the stored horizon trained (mean plies; one of 4, 8, 16, 32 and of "
                        "the collect's --short-value-horizons). Default 8; refused off the default without "
                        "--w-short-value")
    t.add_argument("--trunk-grad-probe", action="store_true",
                   help="observation only: before and after each phase record every weighted loss term's gradient "
                        "norm on the parameters all active terms share (the trunk), on the phase's first batch "
                        "(train summary trunk_grad_probe). Not pinned: the training is bit-identical with it on")
    t.add_argument("--cuda-graphs", action="store_true",
                   help="launch each training pass and each update of the weight average as one recorded CUDA graph instead "
                        "of kernel by kernel (chess_anti_engine/train/pass_graph.py; train summary cuda_graphs counts the "
                        "updates replayed). Pinned like the settings that change the training")
    t.add_argument("--value-outcome-weight", type=float, default=1.0)
    t.add_argument("--value-search-weight", type=float, default=0.0)
    t.add_argument("--value-search-source", choices=("survivor_q", "stored_search_wdl"), default="survivor_q",
                   help="search value: the halving survivor's completed Q (default) or the legacy search_wdl")
    t.add_argument("--value-draw-source", choices=("net", "zero"), default="net",
                   help="draw channel of the survivor-Q WDL: the raw net's root draw, or 0")
    t.add_argument("--policy-prior-mix", type=float, default=1.0,
                   help="policy target = lam * stored target + (1 - lam) * prior (1.0 = off)")
    t.add_argument("--prior-mix-source", choices=("reference", "actor"), default="reference",
                   help="prior for the mix: a frozen reference net, or the searching net's stored prior")
    t.add_argument("--prior-mix-reference", default=None, help="reference net for the prior mix (default: gen 0)")
    t.add_argument("--train-target-temp", type=float, default=1.0, help="policy target temperature at train time")
    t.add_argument("--kl-policy", type=float, default=0.0)
    t.add_argument("--kl-wdl", type=float, default=0.0)
    t.add_argument("--kl-reference", default=None, help="frozen anchor net (default: generation 0)")
    t.add_argument("--sl-mix-dir", default=None)
    t.add_argument("--sl-mix-frac", type=float, default=0.0)
    t.add_argument("--sl-mix-max-rows", type=int, default=1_000_000)
    t.add_argument("--holdout-frac", type=float, default=0.05, help="share of games held out of training")
    t.add_argument("--probe-rows", type=int, default=2048)


def _eval_args(p: argparse.ArgumentParser) -> None:
    e = p.add_argument_group("evaluate")
    e.add_argument("--no-eval", action="store_true", help="run: skip the arena stage")
    e.add_argument("--eval-games", type=int, default=400)
    e.add_argument("--eval-sims", type=int, default=64,
                   help="arena simulations per move; independent of the collection budget")
    e.add_argument("--eval-seed", type=int, default=20261119)
    e.add_argument("--eval-device", default=None)
    e.add_argument("--eval-max-plies", type=int, default=300)
    e.add_argument("--eval-no-syzygy", action="store_true",
                   help="arena without --syzygy. With it (the default when --syzygy is set) the arena is "
                        "strict: one game still unresolved at --eval-max-plies invalidates the match, which "
                        "a weak/random net at low sims can hit")
    e.add_argument("--eval-opening-plies", type=int, default=None,
                   help="book plies the arena replays (default: the split's longest EVAL line; smaller is refused)")
    e.add_argument("--eval-concurrency", type=int, default=64)
    e.add_argument("--eval-root-noise", action="store_true",
                   help="arena with root Gumbel noise (default off, as the RL-takeover yardstick)")
    e.add_argument("--eval-draw-rule", choices=DRAW_RULES, default=None,
                   help="the arena's game-end draw rule (#1604); default: the run's --draw-rule. Pinned in "
                        "run_config.json. A run pinned before #1604 evaluated under claimable on either route, so "
                        "its resume needs --eval-draw-rule claimable (or --draw-rule claimable on the strict route)")
    e.add_argument("--eval-repetition-draw", choices=SEARCH_DRAW_RULES,
                   help="arena search rule for both seats unless individually overridden. A new run follows "
                        "--repetition-draw. Resumes keep the pinned arena rule (any_twofold before this flag)")
    e.add_argument("--eval-q-spread-floor", type=float, default=None,
                   help="the arena's Q scale (q_spread_floor, in (0, 2]), both seats. Default: the run's collect scale. "
                        "Pinned in run_config.json; a run pinned before the flag keeps the 1e-8 its arenas played at")
    e.add_argument("--reference-checkpoint", default=None, help="new-vs-reference opponent (default: generation 0)")
    e.add_argument("--arena-arg", action="append",
                   help="extra arena tuning argument (repeatable); cannot override loop-controlled settings")
    e.add_argument("--tripwire", action="store_true", help="exit 3 when an armed threshold is crossed")
    for name, (column, kind) in TRIPWIRE_FIELDS.items():
        e.add_argument("--" + name.replace("_", "-"), type=float, default=None,
                       help=f"tripwire: {kind} allowed {column}")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("split-openings", help="deterministic TRAIN / EVAL opening split")
    s.add_argument("--book", action="append", required=True, help="PATH:MAX_PLIES (repeatable, in book order)")
    s.add_argument("--out", required=True)
    s.add_argument("--eval-lines", type=int, default=4000)
    s.add_argument("--salt", default="simple-rl-v1")
    s.add_argument("--force", action="store_true")
    for name in ("collect", "train", "evaluate"):
        sp = sub.add_parser(name)
        _common(sp)
        sp.add_argument("--generation", type=int, required=True)
        sp.add_argument("--allow-config-change", action="store_true")
        sp.add_argument("--redo", action="store_true", help="replace this stage even if it is complete")
        sp.add_argument("--redo-downstream", action="store_true",
                        help="with --redo: also unseal every later sealed stage (moved to <run>/superseded/) and "
                             "rewind the run-level files derived from them")
    rt = sub.add_parser("retarget", help="write a NEW run dir whose generation-G collect is the source's with "
                                         "the policy target rebuilt from its stored root statistics (offline; "
                                         "an arm then trains on it with --collect-from)")
    rt.add_argument("--source-run-dir", required=True)
    rt.add_argument("--generation", type=int, required=True)
    rt.add_argument("--out-run-dir", required=True, help="must not exist")
    rt.add_argument("--no-target-q-rescale", dest="target_q_rescale", action="store_false",
                    help="rebuild without the min-max Q rescale (the only retarget so far; required)")
    un = sub.add_parser("union", help="write a NEW run dir whose generation-G collect holds the rows of two or "
                                      "more sealed collects (copied, game ids unchanged; an arm then trains on "
                                      "it with --collect-from)")
    un.add_argument("--source-run-dir", action="append", required=True,
                    help="a run dir whose generation-G collect is pooled (repeat; the first is the primary)")
    un.add_argument("--generation", type=int, required=True)
    un.add_argument("--out-run-dir", required=True, help="must not exist")
    un.add_argument("--accept-collect-rules", required=True, metavar="REP+DRAW[,REP+DRAW...]",
                    help="EXACTLY the draw-rule sets the sources were collected under, e.g. "
                         "any_twofold+claimable,in_tree_twofold+threefold (recorded; anything else is refused)")
    rp = sub.add_parser("replay", help="OFF-POLICY bring-up: train a net from random weights (--model-config) or from "
                                       "a checkpoint (--init-checkpoint) on an ordered list of another run's sealed "
                                       "collects, on the loop's own train schedule, in one process "
                                       "(chess_anti_engine/simple_rl/replay.py). The only door to off-policy rows; "
                                       "the loop continues from its output with --init-checkpoint")
    rp.add_argument("--out-dir", required=True,
                    help="output dir: must not exist (or be empty). Never resumed or appended to: a partial output "
                         "is refused, start again in a new dir")
    rp.add_argument("--sources-file", required=True,
                    help="the ORDERED sources: one sealed collect dir (<run>/gen_NNNN/collect) per line; window k "
                         "trains on sources k-P+1..k (P = --presentations)")
    rp.add_argument("--model-config", default=None,
                    help="JSON of ModelConfig overrides for the new net's random init (strict, as the loop's). "
                         "Exactly one of --model-config / --init-checkpoint")
    rp.add_argument("--init-checkpoint", default=None,
                    help="start window 1 from this self-describing Trainer checkpoint (its arch is the net's) instead "
                         "of random weights; with --init-optimizer-state checkpoint window 1 also starts from its "
                         "optimizer state (as the loop's generation 1). The way to train several arms from ONE "
                         "starting checkpoint on ONE saved replay. Exactly one of --model-config / --init-checkpoint")
    rp.add_argument("--seed", type=int, required=True,
                    help="init weights, and each window's batch plan / mirror draws (as the loop's per-generation seeds)")
    rp.add_argument("--device", default="cpu")
    rp.add_argument("--threads", type=int, default=0, help="torch intra-op threads (0 = torch default)")
    from chess_anti_engine.utils.gpu_gate import add_allow_busy_gpu_argument
    _train_args(rp)
    add_allow_busy_gpu_argument(rp)
    r = sub.add_parser("run", help="generations 1..G of collect -> train -> evaluate")
    _common(r)
    r.add_argument("--generations", type=int, required=True)
    r.add_argument("--allow-config-change", action="store_true")
    add_allow_busy_gpu_argument(r)
    return p


def cmd_retarget(a: argparse.Namespace) -> int:
    from chess_anti_engine.simple_rl.retarget import retarget_collect, retarget_summary

    if a.target_q_rescale:
        raise SystemExit("retarget: pass --no-target-q-rescale (the only rebuild this step offers)")
    try:
        record = retarget_collect(source_run_dir=Path(a.source_run_dir), generation=int(a.generation),
                                  out_run_dir=Path(a.out_run_dir), target_q_rescale=False)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(retarget_summary(record))
    return 0


def cmd_union(a: argparse.Namespace) -> int:
    from chess_anti_engine.simple_rl.union import union_collects, union_summary

    try:
        record = union_collects(source_run_dirs=[Path(p) for p in a.source_run_dir], generation=int(a.generation),
                                out_run_dir=Path(a.out_run_dir), accept_rules=a.accept_collect_rules)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(union_summary(record))
    return 0


# ---------------------------------------------------------------------------
# replay: the ONE door to off-policy rows (chess_anti_engine/simple_rl/replay.py)
# ---------------------------------------------------------------------------

# Replay's own flags, each with how its realised value is read; every other replay flag is a train flag: its
# "requested" value is the TrainSettings field of the same name (or the alias below) the windows run with, and its
# "realised" value, where the trainer exposes one, is read off the windows' own records (_flag_readings).
REPLAY_OWN_FLAGS = ("out_dir", "sources_file", "model_config", "init_checkpoint", "threads", "allow_busy_gpu")
REPLAY_FLAG_ALIASES = {"train_target_temp": "policy_target_temp", "pack_window_rows": "pack_window"}
# argparse bookkeeping set by main(), not flags.
_NOT_FLAGS = ("command", "argv", "cwd")


def _comparable(key: str, value: Any) -> Any:
    if key in ("snapshot_updates", "snapshot_rows") and isinstance(value, str):
        value = parse_snapshot_updates(value, flag=f"--{key.replace('_', '-')}")
    return list(value) if isinstance(value, tuple) else value


def replay_flag_record(a: argparse.Namespace, settings: TrainSettings,
                       own: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every flag replay parsed: a train flag as {"given", "requested"}, where "requested" is read off the
    TrainSettings the windows run with (so a flag the settings do not carry has none, and is refused; a given
    non-None value the settings carry differently is refused too), and a replay flag as {"given", "realised"} off
    ``own``. Raises SystemExit: the command never runs with a flag accepted and silently ignored. The trainer-level
    realised values are added after the run (``_flag_readings``)."""
    names = {f.name for f in fields(TrainSettings)}
    out: dict[str, dict[str, Any]] = {}
    for key, given in sorted(vars(a).items()):
        if key in _NOT_FLAGS:
            continue
        if key in REPLAY_OWN_FLAGS:
            if key not in own:
                raise SystemExit(f"replay: flag --{key.replace('_', '-')} has no realised value recorded")
            out[key] = {"given": given, "realised": own[key]}
            continue
        name = REPLAY_FLAG_ALIASES.get(key, key)
        if name not in names:
            raise SystemExit(f"replay: flag --{key.replace('_', '-')} reaches no train setting (it would be accepted "
                             "and silently ignored); refusing")
        requested = getattr(settings, name)
        if given is not None and _comparable(key, given) != _comparable(key, requested):
            raise SystemExit(f"replay: --{key.replace('_', '-')} {given!r} reached the train settings as "
                             f"{requested!r}; refusing")
        out[key] = {"given": given, "requested": _comparable(key, requested)}
    return out


def _one(values: list[Any]) -> Any:
    """A per-window reading: the value when every window agrees, else the list of per-window values."""
    return values[0] if values and all(v == values[0] for v in values) else values


# Flags whose trainer-level reading must equal the requested value (where a value was requested); a difference is
# recorded in the manifest's realised_differs (the run is already spent, so it is reported, not refused).
_COMPARED_READINGS = ("batch_size", "accum_steps", "mirror_rule", "mirror_prob", "grad_clip", "w_wdl",
                      "train_target_temp", "warmup_steps", "presentations", "weight_average",
                      "weight_average_tail_start", "weight_average_decay", "seed", "value_head_lr_mult",
                      "value_game_weighting", "value_rows_per_game")


def _flag_readings(windows: list[dict[str, Any]], sources: list[dict[str, Any]],
                   peak_lr: dict[str, list[float]]) -> dict[str, Any]:
    """Each train flag's value as the trainer realised it, read off the windows' records (themselves read off the
    live trainer, optimizer, sampler and ledger), never off the settings."""
    r = [w["realised"] for w in windows]

    def value_multiplier(reading: dict[str, Any]) -> float | None:
        # An unscaled head has no hook to measure a step ratio. A hook with
        # zero movement is different: its ratio remains unknown.
        if not reading["value_head_lr"]["applied"]:
            return 1.0
        ratio = reading["value_head_step_ratio"]
        return None if ratio is None else round(ratio, 6)

    return {
        "lr": peak_lr,  # per optimizer class: each group's highest lr at any update
        "batch_size": max(x["rows_per_optimizer_step"]["max"] for x in r) // max(x["accum_steps"] for x in r),
        "accum_steps": _one([x["accum_steps"] for x in r]),
        "mirror_rule": _one([x["mirror_rule"] for x in r]),
        "mirror_prob": _one([x["mirror_prob"] for x in r]),
        "grad_clip": _one([x["grad_clip"]["mode"] for x in r]),
        "zclip_max_norm": _one([x["grad_clip"]["zclip_max_norm"] for x in r]),
        "w_wdl": _one([x["w_wdl"] for x in r]),
        "train_target_temp": _one([x["policy_target_temp"] for x in r]),
        "warmup_steps": _one([x["warmup_steps"] for x in r]),
        "optimizer": _one([x["optimizer_class"] for x in r]),
        "device": _one([x["device"] for x in r]),
        "value_head_lr_mult": _one([value_multiplier(x) for x in r]),
        "optimizer_state": "continue" if all(x["optimizer_continued"] for x in r[1:]) else "fresh",
        "presentations": max((int(c) for s in sources for c in s["presentations_histogram"]), default=0),
        "weight_average": _one([(x["weight_average"] or {}).get("mode", "off") for x in r]),
        "weight_average_tail_start": _one([(x["weight_average"] or {}).get("tail_start") for x in r]),
        "weight_average_decay": _one([(x["weight_average"] or {}).get("decay") for x in r]),
        "snapshot_updates": _one([x["snapshot_updates"] for x in r]),
        "seed": _one([x["seed_base"] for x in r]),
        "value_game_weighting": _one([x["value_game_weighting"] for x in r]),
        "value_rows_per_game": _one([x["value_rows_per_game"] for x in r]),
    }


def _realised_differs(flags: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    mode = flags["weight_average"]["requested"]
    for key in _COMPARED_READINGS:
        rec = flags[key]
        want, got = rec["requested"], rec.get("realised")
        if want is None:
            continue
        # The CLI carries both defaults even when neither averaging mode runs.
        if ((key == "weight_average_tail_start" and mode != "tail")
                or (key == "weight_average_decay" and mode != "ema")):
            continue
        if isinstance(want, float) and key != "weight_average_decay":
            # _one returns the individual readings when windows differ, even by rounding alone.
            values = got if isinstance(got, list) else [got]
            same = bool(values) and all(isinstance(v, (int, float)) and math.isclose(v, want, rel_tol=1e-3)
                                        for v in values)
        else:
            same = got == want
        if not same:
            out.append({"flag": key, "requested": want, "realised": got})
    return out


def _refuse_replay_settings(settings: TrainSettings, init_checkpoint: str | None = None) -> None:
    """The train settings replay cannot honour, refused before anything is written."""
    if settings.sample_with_replacement:
        raise SystemExit("replay: --sample-with-replacement has no per-row presentation bound; replay presents every "
                         "row on the exact-once schedule (--presentations)")
    if float(settings.w_sibling) > 0:
        raise SystemExit("replay: --w-sibling needs sidecars keyed by the source run's generations; not supported")
    if settings.optimizer_state != "continue":
        raise SystemExit("replay: pass --optimizer-state continue: the optimizer state carries from window to window "
                         "(as the loop's continue); 'fresh' would restart it every window")
    if settings.init_optimizer_state != "fresh" and not init_checkpoint:
        raise SystemExit("replay: the replayed net starts from random weights, which have no optimizer state; use "
                         "--init-optimizer-state fresh (or start from --init-checkpoint)")
    if settings.init_optimizer_state == "checkpoint" and init_checkpoint:
        try:
            preflight_init_optimizer(Path(init_checkpoint), settings)
        except ValueError as exc:
            raise SystemExit(f"replay: {exc}") from exc


def replay_init_arch(a: argparse.Namespace) -> dict[str, Any]:
    """The replayed net's arch: --model-config's random init, or --init-checkpoint's own (exactly one)."""
    import torch

    from chess_anti_engine.uci.model_loader import model_config_from_arch

    if bool(a.model_config) == bool(getattr(a, "init_checkpoint", None)):
        raise SystemExit("replay: exactly one of --model-config (random init) / --init-checkpoint is required")
    if a.model_config:
        return random_init_arch(model_config=a.model_config, arch_from=None)[0]
    payload = torch.load(str(a.init_checkpoint), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "model" not in payload or "arch" not in payload:
        raise SystemExit(f"replay: {a.init_checkpoint} is not a self-describing Trainer checkpoint (needs 'model' and "
                         "'arch')")
    arch = dict(payload["arch"])
    model_config_from_arch(arch)  # strict schema check
    return arch


def _peak_rss_bytes() -> int:
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024  # KiB on Linux


def replay_plan(a: argparse.Namespace, settings: TrainSettings) -> dict[str, Any]:
    """Every source check and the whole schedule, refused (SystemExit) before anything is written; reads only.
    Returns the arch, the stores and their records, each source's planned presentations and the per-window plan."""
    from chess_anti_engine.simple_rl import replay as rp
    from chess_anti_engine.simple_rl.learn import phase_generations, snapshot_updates_for_phase_rows, updates_for_rows

    arch = replay_init_arch(a)
    try:
        stores = rp.read_sources_file(Path(a.sources_file))
        checked = [rp.check_source(s, arch=arch, holdout_frac=float(settings.holdout_frac)) for s in stores]
        records = [r for r, _ in checked]
        windows = [phase_generations(k, settings) for k in range(1, len(records) + 1)]
        planned = rp.planned_presentations(windows, len(records))
        rp.refuse_overpresentation(records, [g for _, g in checked], planned)
        refuse_capped_collects({k + 1: r["capped_collect"] for k, r in enumerate(records) if r["capped_collect"]},
                               settings)
        plan = []
        for k, window in enumerate(windows, start=1):
            rows = sum(records[g - 1]["trainable_rows"] for g in window)
            if not rows:  # its training phase would refuse, with the windows before it already trained
                raise rp.ReplayRefused(
                    f"window {k} has nothing to train on: holdout_frac {float(settings.holdout_frac)} holds out every "
                    f"game of its source(s) {', '.join(records[g - 1]['label'] for g in window)}. Leave such a source "
                    "out of --sources-file, or place it so that every window also has a source with trainable rows")
            updates = updates_for_rows(rows, settings)
            snaps = snapshot_updates_for_phase_rows(rows, settings)
            check_snapshot_plan(snaps, updates)
            plan.append({"window": k, "sources": window, "train_rows": rows, "updates": updates,
                         "snapshot_updates": list(snaps)})
    except ValueError as exc:
        raise SystemExit(f"replay: {exc}") from exc
    return {"arch": arch, "stores": stores, "records": records, "planned": planned, "plan": plan}


def cmd_replay(a: argparse.Namespace) -> int:
    import time

    import torch

    from chess_anti_engine.simple_rl import replay as rp
    from chess_anti_engine.simple_rl.common import git_identity, runtime_identity
    from chess_anti_engine.simple_rl.learn import LEDGER, recorded_settings
    from chess_anti_engine.simple_rl.weight_average import AVERAGE_MODEL_FILE
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint
    from chess_anti_engine.utils.gpu_gate import require_gpu_idle

    t_start = time.perf_counter()
    out = Path(a.out_dir).expanduser().resolve()
    run_dir = out / rp.REPLAY_RUN
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"replay: {out} exists and is not an empty directory; replay never resumes or appends "
                         "(a partial output is not continued). Use a new --out-dir")
    try:
        settings = train_settings(a, run_dir)
    except ValueError as exc:
        raise SystemExit(f"replay: {exc}") from exc
    init_ckpt = getattr(a, "init_checkpoint", None)
    _refuse_replay_settings(settings, init_ckpt)
    gate = require_gpu_idle("simple_rl_loop", allow_reason=a.allow_busy_gpu, device=a.device)
    planning = replay_plan(a, settings)
    arch, stores, records = planning["arch"], planning["stores"], planning["records"]
    planned, plan, n = planning["planned"], planning["plan"], len(planning["records"])
    own = {"out_dir": str(out), "sources_file": [r["path"] for r in records],
           "model_config": None if init_ckpt else arch,
           "init_checkpoint": input_ref(Path(init_ckpt)) if init_ckpt else None,
           "threads": int(torch.get_num_threads()), "allow_busy_gpu": gate.status}
    flags = replay_flag_record(a, settings, own)

    run_dir.mkdir(parents=True)
    rp.write_marker(run_dir, {"off_policy_replay": True, "out_dir": str(out), "sources": records, "flags": flags})
    init_run(run_dir, init_checkpoint=init_ckpt, random_init=not init_ckpt, model_config=a.model_config,
             arch_from=None, seed=a.seed)
    init = read_manifest(gen_dir(run_dir, 0))
    assert init is not None
    if init_ckpt:
        sealed_arch = dict(torch.load(str(gen_dir(run_dir, 0) / MODEL_FILE), map_location="cpu",
                                      weights_only=True)["arch"])
        if init["outputs"]["model"]["sha256"] != flags["init_checkpoint"]["realised"]["sha256"]:
            raise RuntimeError("replay: the sealed init is not a copy of --init-checkpoint")
    else:
        sealed_arch = init["config"]["arch"]
        flags["model_config"]["realised"] = sealed_arch  # read back from the sealed init
    if json.loads(json.dumps(sealed_arch)) != json.loads(json.dumps(arch)):  # as JSON: tuples come back as lists
        raise RuntimeError("replay: the sealed init's arch is not the arch the plan checked the sources against")
    for k, (store, record) in enumerate(zip(stores, records, strict=True), start=1):
        try:
            rp.write_replay_reference(run_dir=run_dir, index=k, store=store, record=record)
        except (rp.ReplayRefused, OSError) as exc:
            raise SystemExit(f"replay: {exc}") from exc
    for p in plan:
        realised = planned_phase_updates(run_dir, p["window"], settings)
        if realised != p["updates"]:
            raise RuntimeError(f"replay window {p['window']}: planned {p['updates']} updates, the loop's own plan "
                               f"over the sealed references says {realised}")
    source_rows = sum(p["train_rows"] for p in plan)
    sl_rows = sum(scheduled_sl_rows(p["train_rows"], batch_size=settings.batch_size, sl_frac=settings.sl_mix_frac)
                  for p in plan)
    print(json.dumps({"stage": "replay_plan", "sources": n, "updates": sum(p["updates"] for p in plan),
                      "train_rows_presented": source_rows + sl_rows, "source_rows_presented": source_rows,
                      "sl_rows_presented": sl_rows}), flush=True)

    window_records = []
    lr_steps = rp.OptimizerStepLr()  # each update's lr, read off the optimizer as it steps
    try:
        for p in plan:
            k = p["window"]
            t0 = time.perf_counter()
            samples = do_train(a, run_dir, k)
            manifest = read_manifest(gen_dir(run_dir, k) / "train")
            assert manifest is not None
            summary = manifest["summary"]
            realised_cfg = manifest["config"]["realised"]
            opt = realised_cfg["optimizer"]
            train_wall = time.perf_counter() - t0
            raw, play = sealed_model(run_dir, k), playing_model(run_dir, k)
            models = {"raw": load_model_from_checkpoint(raw, device=settings.device)}
            if play != raw:
                models["average"] = load_model_from_checkpoint(play, device=settings.device)
            trained = rp.trained_row_metrics(run_dir=run_dir, generation=k, gens=list(summary["window_generations"]),
                                             holdout_frac=float(settings.holdout_frac), models=models,
                                             device=settings.device, seed=int(settings.seed), samples=samples)
            del models, samples
            average = summary.get("weight_average")
            rec = {
                "window": k, "sources": [records[g - 1]["label"] for g in summary["window_generations"]],
                "source_indices": summary["window_generations"], "updates": summary["updates"],
                "planned_updates": p["updates"], "start_step": summary["start_step"], "end_step": summary["end_step"],
                "rows_presented": summary["drawn_rows"], "source_rows_presented": summary["window_rows"],
                "sl_rows_presented": summary["sl_rows_drawn"], "holdout_rows": summary["holdout_rows"],
                "train_losses_running": summary["losses"],
                "heldout_newest_raw": summary["heldout_after"], "heldout_newest_before": summary["heldout_before"],
                "heldout_newest_average": None if average is None else average.get("heldout_average"),
                "trained_rows": trained,
                # Read off the live trainer / optimizer / sampler (the window's sealed train manifest) and, for the
                # per-update lrs, off the optimizer as it stepped -- never off the settings.
                "realised": {
                    "lr_per_update": lr_steps.window(),  # per optimizer class: first and last update's group lrs
                    "lr_after_window": opt["param_group_lr"],
                    "optimizer_class": opt["optimizer_class"],
                    "weight_decay": [g.get("weight_decay") for g in opt["param_group_table"]],
                    "param_group_table": opt["param_group_table"],
                    "grad_clip": opt["grad_clip"], "warmup_steps": opt["lr_schedule"]["warmup_steps"],
                    "value_head_step_ratio": summary["value_head_lr"].get("realised_step_ratio"),
                    "value_head_lr": summary["value_head_lr"],
                    "rows_per_optimizer_step": summary["rows_per_optimizer_step"],
                    "accum_steps": realised_cfg["accum_steps"],
                    "mirror_rule": realised_cfg["mirror_rule"], "mirror_prob": realised_cfg["mirror_prob"],
                    "w_wdl": summary["realised_w_wdl"], "policy_target_temp": summary["realised_policy_target_temp"],
                    "amp": realised_cfg["amp"], "device": realised_cfg["device"],
                    "optimizer_continued": summary["optimizer_continued"],
                    "snapshot_updates": summary["snapshot_updates"], "seed_base": manifest["seeds"]["base"],
                    # The per-row value weights the window's phase attached (absent record = off).
                    "value_game_weighting": (summary.get("value_game_weighting") or {}).get("scheme", "position"),
                    "value_rows_per_game": int((summary.get("value_rows") or {}).get("value_rows_per_game", 0)),
                    "weight_average": None if average is None else {
                        k2: average.get(k2) for k2 in ("mode", "tail_start", "decay", "points", "first_update",
                                                       "last_update", "sha256", "l2_raw_to_average")},
                },
                "model_sha256": manifest["outputs"]["model"]["sha256"],
                "wall_seconds": (wall := time.perf_counter() - t0), "train_stage_wall_seconds": train_wall,
                "trainer_wall_seconds": summary["wall_seconds"], "peak_rss_bytes": _peak_rss_bytes(),
            }
            window_records.append(rec)
            append_progress = out / rp.PROGRESS
            with append_progress.open("a") as fh:
                fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
            print(json.dumps({"stage": "replay_window", "window": k, "of": n, "updates": rec["updates"],
                              "heldout_raw": rec["heldout_newest_raw"], "wall_seconds": round(wall, 1)},
                             default=str), flush=True)
    finally:
        lr_steps.close()
    ledger = json.loads((run_dir / LEDGER).read_text())
    sources_out = []
    for k, record in enumerate(records, start=1):
        h = ledger["generations"][str(k)]
        realised = {int(c): int(f) for c, f in h["histogram"].items()}
        if max(realised, default=0) > rp.MAX_PRESENTATIONS or h["holdout_presented"]:
            raise RuntimeError(f"replay source {k}: presentation histogram {h}")
        sources_out.append({"index": k, **record, "planned_presentations": planned[k - 1],
                            "presentations_histogram": h["histogram"], "holdout_presented": h["holdout_presented"]})
    for key, reading in _flag_readings(window_records, sources_out, lr_steps.peak).items():
        flags[key]["realised"] = reading
    differs = _realised_differs(flags)
    if differs:
        print(json.dumps({"stage": "replay", "warning": "realised differs from requested", "flags": differs},
                         default=str), file=sys.stderr, flush=True)
    final_raw, final_play = sealed_model(run_dir, n), playing_model(run_dir, n)
    shutil.copyfile(final_raw, out / MODEL_FILE)
    outputs = {"model": input_ref(out / MODEL_FILE)}
    if final_play != final_raw:
        shutil.copyfile(final_play, out / AVERAGE_MODEL_FILE)
        outputs["model_avg"] = input_ref(out / AVERAGE_MODEL_FILE)
    for name, ref in outputs.items():
        src = final_raw if name == "model" else final_play
        if ref["sha256"] != input_ref(src)["sha256"]:
            raise RuntimeError(f"replay: the copy of {src} does not match it")
    write_json_atomic(out / rp.REPLAY_MANIFEST, {
        "schema": "SIMPLE_RL_REPLAY_V1", "off_policy_replay": True, "written_unix": time.time(),
        "flags": flags, "realised_differs": differs, "settings_requested": recorded_settings(settings),
        "arch": arch,
        "sources": sources_out, "windows": window_records,
        "totals": {"windows": n, "updates": sum(w["updates"] for w in window_records),
                   "rows_presented": sum(w["rows_presented"] for w in window_records),
                   "source_rows_presented": sum(w["source_rows_presented"] for w in window_records),
                   "sl_rows_presented": sum(w["sl_rows_presented"] for w in window_records),
                   "wall_seconds": time.perf_counter() - t_start, "peak_rss_bytes": _peak_rss_bytes()},
        "weights": {
            "trains_from": "each window restores the previous window's RAW model.pt and its optimizer state (the "
                           "loop's do_train); window 1 starts from " + (
                               "the random init with a fresh optimizer" if not init_ckpt else
                               f"--init-checkpoint with {'its' if settings.init_optimizer_state == 'checkpoint' else 'a fresh'}"
                               " optimizer state"),
            "average": settings.weight_average,
            "plays": AVERAGE_MODEL_FILE if "model_avg" in outputs else MODEL_FILE,
            "rng": "reseeded per window from (--seed, 'train', window), as the loop reseeds per generation"},
        "outputs": outputs, "run_dir": str(run_dir), "init_model_sha256": init["outputs"]["model"]["sha256"],
        "git": git_identity(), "runtime": runtime_identity(),
    })
    print(json.dumps({"stage": "replay", "complete": True, "out": str(out), **outputs}, default=str), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    a.argv = list(sys.argv[1:] if argv is None else argv)  # names the exact redo command in a collect refusal
    try:  # ... and the directory its relative paths are relative to (nothing chdirs before this)
        a.cwd = os.getcwd()
    except FileNotFoundError:  # launched from a deleted directory: the command is printed without the cd
        a.cwd = None
    if hasattr(a, "collect_procs"):
        a.collect_procs, a.concurrency = resolve_collect_shape(a)
        if a.command in ("run", "collect"):
            print(collect_search_line(a), file=sys.stderr, flush=True)
        # The arena's scale follows the collect's, so all are resolved from the flags as given.
        a.eval_repetition_draw = eval_repetition_draw(a)
        a.eval_q_spread_floor, search = eval_q_spread_floor(a), resolve_recorded_search(a)
        a.q_spread_floor, a.gumbel_target_batch = (value for value, _ in search.values())
    if getattr(a, "threads", 0):
        import torch

        torch.set_num_threads(int(a.threads))
    if a.command == "split-openings":
        return cmd_split(a)
    if a.command == "retarget":
        return cmd_retarget(a)
    if a.command == "union":
        return cmd_union(a)
    if a.command == "replay":
        return cmd_replay(a)
    if a.command in ("run", "evaluate") and a.tripwire:
        try:
            validate_tripwires(thresholds(a))
        except ValueError as exc:
            print(f"tripwire: {exc}", file=sys.stderr)
            return 2
    if a.command == "run":
        return cmd_run(a)
    return cmd_stage(a)


if __name__ == "__main__":
    raise SystemExit(main())
