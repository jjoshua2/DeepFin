from __future__ import annotations

import math
from collections.abc import Callable
from io import BytesIO, TextIOWrapper
from pathlib import Path
from typing import Any

from chess_anti_engine.config_keys import (
    RETIRED_CONFIG_KEYS,
    TRAINER_WEIGHT_KEYS,
    drop_retired_config_keys,
)
from chess_anti_engine.tune.fresh_rl_donor import validate_config as validate_fresh_rl_config
from chess_anti_engine.utils.sequential_selfplay import validate_sequential_selfplay_config
from chess_anti_engine.utils.self_register_cap import CAP_KEY as SELF_REGISTER_CAP_KEY
from chess_anti_engine.utils.self_register_cap import validate_self_register_cap
from chess_anti_engine.utils.syzygy_config import refuse_unread_rescore_path, validate_selfplay_syzygy


def strict_config_bool(value: Any, *, key: str, source: str) -> bool:
    """Read a security-sensitive config flag as a boolean, or raise.

    ⚑ NOT `bool(value)`. YAML's quoting rules make `false` and `"false"` look
    identical in a config file and opposite to Python: `bool("false")` is True.
    For an ordinary tunable that is a nuisance; for these two keys it is an
    outage or a credential leak, and in BOTH directions the typo fails toward
    the dangerous answer --

      * `require_worker_lease: "false"` enables lease enforcement. Today's
        driver-launched workers use a fixed trial id and so never negotiate a
        lease, which means every upload 403s and ingest goes to ZERO at the
        next server restart.
      * `allow_cleartext_http: "false"` disables the refusal and sends reusable
        HTTP Basic credentials over the network in the clear -- the exact thing
        the flag exists to prevent.

    A silently-misread flag is this repo's signature defect (a value accepted
    and then ignored), so these keys refuse anything that is not a real
    boolean rather than guessing. `1`/`0` are rejected too: accepting them
    would re-open the question of which other truthy spellings are meant, and
    the answer must be "write true or false".
    """
    if isinstance(value, bool):
        return value
    raise ValueError(
        f"{source}: {key!r} must be a boolean (true/false), got "
        f"{type(value).__name__} {value!r}. Quoted values like \"false\" are "
        "strings, and a string is truthy -- this key is refused rather than "
        "guessed because misreading it is an outage or a credential leak.",
    )


def load_yaml_file(path: str | Path, *, raw_bytes: bytes | None = None) -> dict[str, Any]:
    """Load a YAML file into a dict.

    We keep this tiny so the rest of the codebase doesn't need to import YAML.
    When supplied, ``raw_bytes`` is an already captured file snapshot; ``path``
    names its source and is not checked or reopened. Decode it with the same
    default encoding and universal-newline handling as ``Path.read_text()``.
    """

    p = Path(path)
    if raw_bytes is None and not p.exists():
        raise FileNotFoundError(str(p))

    try:
        import yaml
    except Exception as e:  # pragma: no cover
        raise RuntimeError("PyYAML is required to load config files. Install pyyaml.") from e

    if raw_bytes is None:
        text = p.read_text()
    else:
        with TextIOWrapper(BytesIO(raw_bytes)) as stream:
            text = stream.read()
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping/dict, got {type(data).__name__}")
    return data


# ---------------------------------------------------------------------------
# Declarative section → argparse key mappings.
#
# Each section maps (nested_key → flat_key).  When nested_key == flat_key the
# entry can be listed in the simpler _PASSTHROUGH tuple instead.
# ---------------------------------------------------------------------------

# Keys that pass through 1:1 from a nested section (or flat root) to argparse.
_CORE_KEYS = (
    "mode", "seed", "device", "iterations", "work_dir",
    "replay_window_start", "replay_window_max", "replay_window_growth",
    "replay_window_growth_frac",
    "rl_startup_intent", "rl_startup_contract",
    "bootstrap_handoff_mode", "bootstrap_checkpoint_sha256", "bootstrap_model_contract",
    "bootstrap_dir", "bootstrap_checkpoint", "bootstrap_zero_policy_heads",
    "bootstrap_reinit_volatility_heads", "worker_wheel_path",
    "bootstrap_max_positions", "bootstrap_train_steps", "shared_shards_dir",
    "pause_file", "pause_poll_seconds",
    "best_regret_checkpoints_dir",
    "salvage_seed_pool_dir", "salvage_source_run_id", "salvage_top_n",
    "salvage_out_dir", "salvage_metric", "salvage_copy_replay",
    "salvage_reinit_volatility_heads", "salvage_restore_pid_state",
    "salvage_restore_donor_config", "salvage_restore_full_trainer_state",
    "salvage_startup_no_share_iters", "salvage_startup_max_train_steps",
    "salvage_startup_post_share_ramp_iters", "salvage_startup_post_share_max_train_steps",
    "warm_start_lr_max_ratio",
    "puzzle_epd", "puzzle_interval", "puzzle_simulations",
)

# stockfish section: 1:1 passthrough (YAML key == flat config key).
# The section is just visual grouping — keys use the same names as code.
_STOCKFISH_KEYS = (
    "stockfish_path", "sf_nodes", "sf_move_nodes", "sf_fast_ply_node_scale",
    "sf_label_nodes_cap", "sf_label_nodes_floor",
    "sf_label_escalate_q_gap", "sf_label_escalate_nodes",
    "sf_label_escalate_max_per_game",
    "sf_workers", "sf_multipv", "sf_hash_mb", "sf_nice",
    "sf_pid_enabled",
    "sf_pid_target_winrate", "sf_pid_ema_alpha",
    "sf_pid_min_games_between_adjust", "sf_pid_min_games_for_adjust",
    "sf_pid_min_nodes", "sf_pid_max_nodes",
    "sf_pid_wdl_regret_start", "sf_pid_wdl_regret_min", "sf_pid_wdl_regret_max",
    "sf_pid_wdl_regret_stage_end",
    "sf_pid_regret_window",
    "sf_pid_regret_max_step",
    "sf_pid_regret_max_step_frac",
    "sf_pid_regret_ease_step_frac",
    "sf_pid_regret_safety_floor",
    "sf_pid_regret_emergency_ease_step",
    "sf_pid_regret_emergency_ease_mult",
    "sf_pid_regret_recency_half_life",
    "sf_pid_regret_deadband_sigma",
    "sf_pid_regret_degen_step_frac",
    "sf_pid_regret_tighten_gain",
    "sf_pid_regret_tighten_streak_after",
    "sf_pid_regret_tighten_streak_gain",
    "sf_pid_regret_crash_ease_z",
    "sf_pid_regret_crash_ease_min_frac",
    "sf_pid_nodes_window",
    "sf_pid_nodes_max_step",
    "sf_pid_nodes_max_step_frac",
    "sf_pid_nodes_ease_step_frac",
    "sf_pid_nodes_safety_floor",
    "sf_pid_nodes_emergency_ease_step",
    "sf_pid_nodes_emergency_ease_mult",
    "sf_pid_nodes_recency_half_life",
    "sf_pid_nodes_deadband_sigma",
    "sf_pid_nodes_degen_step_frac",
    "sf_pid_nodes_tighten_gain",
    "sf_pid_nodes_tighten_streak_after",
    "sf_pid_nodes_tighten_streak_gain",
    "sf_pid_nodes_crash_ease_z",
    "sf_pid_nodes_crash_ease_min_frac",
)
# Backwards compat: old short YAML names still work inside stockfish: section.
_STOCKFISH_LEGACY: dict[str, str] = {
    "path": "stockfish_path",
    "nodes": "sf_nodes",
    "workers": "sf_workers",
    "multipv": "sf_multipv",
    "hash_mb": "sf_hash_mb",
    "pid_enabled": "sf_pid_enabled",
    **{f"pid_{k}": f"sf_pid_{k}" for k in (
        "target_winrate", "ema_alpha",
        "min_games_between_adjust",
        "min_nodes", "max_nodes",
        "wdl_regret_start", "wdl_regret_min", "wdl_regret_max",
        "wdl_regret_stage_end",
    )},
}

# selfplay section: all 1:1 passthrough.
_SELFPLAY_KEYS = (
    "games_per_iter", "games_per_iter_start", "games_per_iter_ramp_iters",
    "selfplay_batch", "selfplay_fraction", "slot_oversubscribe",
    "temperature", "temperature_drop_plies", "temperature_after",
    "temperature_decay_start_move", "temperature_decay_moves", "temperature_endgame",
    "selfplay_temperature", "selfplay_temperature_decay_start_move",
    "selfplay_temperature_decay_moves", "selfplay_temperature_endgame",
    "max_plies",
    "mcts", "mcts_simulations", "mcts_start_simulations", "mcts_ramp_steps", "mcts_ramp_exponent",
    "playout_cap_fraction", "full_ply_pair_fraction", "fast_simulations",
    "gumbel_topk", "gumbel_policy_temp",
    "gumbel_target_batch", "gumbel_vloss_weight",
    "gumbel_target_max_visit_cap", "gumbel_target_untempered_prior", "gumbel_root_full_width",
    "gumbel_c_scale", "gumbel_scale", "gumbel_scale_after",
    "gumbel_scale_decay_start_move", "gumbel_scale_decay_moves",
    "curriculum_gumbel_scale", "curriculum_gumbel_scale_after",
    "curriculum_gumbel_scale_decay_start_move", "curriculum_gumbel_scale_decay_moves",
    "opening_book_path", "opening_book_max_plies", "opening_book_max_games", "opening_book_prob",
    "opening_book_path_2", "opening_book_max_plies_2", "opening_book_max_games_2", "opening_book_mix_prob_2",
    "random_start_plies",
    "opening_fen_list_path", "opening_fen_prob", "opening_fen_net_side_to_move",
    "opening_fen_selfplay_only", "opening_fen_dole_per_iter",
    "opening_fen_dole_max_fraction",
    "opening_fen_sf_refute_frac", "opening_fen_sf_refute_plies",
    "sf_refute_full_node_moves", "sf_refute_record_opp_rows",
    "sf_refute_opp_policy_net_blend",
    "sf_policy_temp", "sf_policy_label_smooth", "soft_policy_temp",
    "sf_policy_score_mode", "sf_policy_cp_temp",
    "sf_wdl_use_cp_logistic", "sf_wdl_cp_slope", "sf_wdl_cp_draw_width",
    "search_wdl_draw_mode",
    "syzygy_outcome_mode", "syzygy_path", "stockfish_syzygy_path", "syzygy_rescore_policy", "syzygy_adjudicate",
    "syzygy_adjudicate_fraction", "syzygy_in_search",
    "syzygy_rescore_mode", "syzygy_rescore_path",
    "timeout_adjudication_threshold",
    "diff_focus_enabled", "diff_focus_q_weight", "diff_focus_pol_scale",
    "diff_focus_slope", "diff_focus_min",
    "diff_focus_norm_enabled", "diff_focus_norm_window", "diff_focus_norm_warmup",
    "diff_focus_norm_quantile", "diff_focus_norm_slope", "diff_focus_norm_clip",
    "diff_focus_norm_shared",
    "categorical_bins", "hlgauss_sigma", "categorical_blend_frac",
    "categorical_search_blend_frac",
    "record_lc0_root_input",
    "history_rep_fix",
    "volatility_q_scale", "volatility_fpu", "volatility_anchor",
    "record_relations",
    "record_prior_top1",
    "record_dense_sf_policy",
    "record_sf_p0_policy",
    "record_sf_p0_regret",
    "record_fast_ply_value",
    "blindspot_harvest_out_path",
    "selfplay_resume_inflight_games",
)

# Public alias. This tuple is the canonical enumeration of "yaml keys that
# describe selfplay", so it is also the right basis for auditing whether each
# one actually REACHES a distributed worker — see
# ``scripts/audit_realized_config.py --reco-diff`` (rl_loop_audit A4/A7).
SELFPLAY_CONFIG_KEYS: tuple[str, ...] = _SELFPLAY_KEYS

# The stockfish-section keys that ride the RECO (published by
# build_recommended_worker, consumed by the worker's _resolve_reco). Config-
# coverage instruments (diff_reco_coverage) must include these in their union
# basis EXPLICITLY: SELFPLAY_CONFIG_KEYS has no stockfish key, so a stockfish
# key used to enter the basis only via its own presence in the reco — circular,
# meaning dropping a publisher line silently removed the key from the basis
# instead of becoming a finding (the E13 failure mode, re-found on
# sf_label_nodes_floor in PR #354's review, H2). Unpublished stockfish keys
# (stockfish_path, sf_workers, sf_multipv, ...) are worker LAUNCH config, not
# reco keys, and deliberately stay out.
RECO_STOCKFISH_KEYS: tuple[str, ...] = (
    "sf_nodes", "sf_move_nodes", "sf_fast_ply_node_scale",
    "sf_label_nodes_cap", "sf_label_nodes_floor",
    "sf_label_escalate_q_gap", "sf_label_escalate_nodes",
    "sf_label_escalate_max_per_game",
    "sf_multipv", "sf_hash_mb",
)

# model section: mostly 1:1 except kind→model and use_smolgen→no_smolgen (inverted).
_MODEL_PASSTHROUGH = (
    "embed_dim", "num_layers", "num_heads", "embed_dim_by_layer", "ffn_mult", "ffn_mult_by_layer",
    "use_nla", "gradient_checkpointing",
    "input_pos_encoding", "qkv_projection", "use_deepnorm", "policy_encoding", "input_history_encoding",
    "input_extra_features",
    "use_dynamic_relations", "dynamic_relation_count", "policy_dynamic_relations",
    "use_qk_rmsnorm",
    "input_global_embedding", "input_global_embedding_channels", "input_square_embedding",
    "smolgen_mode", "smolgen_pooling", "smolgen_hidden_channels", "smolgen_hidden_sz",
    "smolgen_gen_sz", "smolgen_bias_scale", "smolgen_bias_norm",
    "arc_attention_bias", "smolgen_relation_basis", "smolgen_relation_norm",
    "smolgen_relation_coeff_norm", "smolgen_relation_scale",
    "phase_output_adapter", "phase_output_adapter_dim", "phase_smolgen", "phase_piece_thresholds",
    "categorical_head_coupled",
    "policy_embedding_mode",
    "enable_policy_sf_head",
    "aux_policy_head_dim",
    # One mapping that names every option (utils.architecture.TrunkParts); absent or null = an ordinary trunk.
    "trunk_parts",
)

# train section: all 1:1 passthrough.
_TRAIN_KEYS = (
    "optimizer", "matrix_optimizer_scope", "matrix_lr_multiplier", "matrix_weight_decay", "aux_weight_decay",
    "weight_decay_mode", "soda_scope", "soda_start_step",
    "aurora_uw_floor",
    "aurora_pp_iterations", "aurora_pp_beta", "aurora_polar_steps",
    "aurora_polar_method", "aurora_polar_dtype", "aurora_polar_safety",
    "lr", "batch_size", "train_steps", "train_window_fraction",
    "train_views_per_ingested_position",
    "no_amp", "feature_dropout_p", "rebuild_sf_targets", "sf_policy_sparse_ce",
    "rebuild_categorical_target",
    "replay_upgrade_v1_planes",
    "resid_channel_dropout", "resid_channel_balance_weight",
    "fdp_king_safety", "fdp_pins", "fdp_pawns", "fdp_mobility", "fdp_outposts",
    "w_volatility",
    "accum_steps", "warmup_steps", "warmup_lr_start", "lr_eta_min", "lr_T0", "lr_T_mult",
    "warm_start_lr_max_ratio",
    "lr_schedule", "lr_release_cycle_steps", "lr_release_start_frac", "lr_release_min_scale",
    "lr_release_shape",
    "grad_clip", "grad_clip_mode", "zclip_z_thresh", "zclip_alpha", "zclip_clip_factor", "zclip_max_norm",
    "use_compile", "compile_mode", "log_level", "swa_start", "swa_freq",
    *TRAINER_WEIGHT_KEYS,
    "sf_wdl_frac_floor", "sf_wdl_floor_at_regret",
    "use_adjusted_wdl_target", "adjusted_wdl_regret_source",
    "adjusted_wdl_regret_scale", "adjusted_wdl_regret_cap",
    # Terminal-proximal outcome share of the WDL target (train/losses.py).
    # `wdl_terminal_outcome_plies: 0` is OFF and the code default. The ply cap
    # these distances are measured against is the SELFPLAY `max_plies` key --
    # deliberately not duplicated here, since `moves_left` is normalized by
    # whatever the writers used and a second copy could disagree with it.
    "wdl_terminal_outcome_plies", "wdl_terminal_outcome_full_plies",
    "wdl_terminal_outcome_sf_frac",
    # Temperature on the MAIN policy target. Deliberately NOT in
    # `TRAINER_WEIGHT_KEYS`, which is the every-iteration live-push list and the
    # salvage-donor overlay list: this is not a loss WEIGHT, it re-interprets rows
    # already in the window, exactly like `wdl_terminal_outcome_plies` above.
    # Startup-only, so a mid-run edit warns instead of silently re-shaping the
    # target under a half-finished readout window.
    "policy_target_temp",
    # Shape of the SF-approved-move probability floor (train/losses.py). The
    # WEIGHT `w_sf_policy_floor` rides in `TRAINER_WEIGHT_KEYS` above; these
    # three are folded into one resolved object at Trainer construction, so they
    # are startup-only by construction and classified as such. `_tau` defaults to
    # 0.15 (a ranking-calibrated value, comfortably above the `1 / gumbel_topk`
    # root-search inclusion guarantee); setting it BELOW that guarantee is
    # accepted but WARNS, naming both numbers.
    "sf_policy_floor_delta_cp",
    "sf_policy_floor_tau",
    "sf_policy_floor_tau_top1",
    "sf_policy_floor_tau_played",
    # Fabricated-tail gate on `sf_own_regret` (train/losses.py). Same reasoning as
    # `policy_target_temp` directly above: these are NOT loss weights, they select
    # WHICH ROWS the term applies to, so a mid-run edit re-interprets rows already
    # in the window. Startup-only keeps them out of the every-iteration live-push
    # set AND out of the salvage-donor overlay. `listed_mass_min: 0.0` +
    # `unlisted_scale: 1.0` is OFF and is the code default, and it is a bit-exact
    # identity rather than merely a small one.
    "sf_own_regret_listed_mass_min", "sf_own_regret_unlisted_scale",
    # Teacher temperature of the SF-shape conditional-KL term (train/losses.py),
    # in CENTIPAWNS. The WEIGHT `w_sf_shape` rides in `TRAINER_WEIGHT_KEYS`
    # above; this one is folded into a resolved object at Trainer construction,
    # so it is startup-only by construction and classified as such. It is a
    # DIVISOR: 0.0 is not "off" and is rejected by name.
    "sf_shape_temp_cp",
)

# tune section: all 1:1 passthrough.
_TUNE_KEYS = (
    "num_samples", "max_concurrent_trials", "cpus_per_trial", "gpus_per_trial",
    "distributed_workers_per_trial", "distributed_worker_sf_workers",
    "distributed_worker_poll_seconds", "distributed_worker_device",
    "distributed_worker_use_compile", "distributed_worker_compile_mode",
    "distributed_worker_inference_fp8",
    "distributed_worker_aot_dir", "distributed_worker_threaded",
    "distributed_worker_selfplay_threads", "distributed_worker_auto_tune",
    # Deprecated no-op retained until every live worker runs the unconditional
    # ThreadedDispatcher path; removing it early makes old code choose its slow
    # fallback during a live YAML reload.
    "distributed_worker_threaded_dispatcher",
    "distributed_worker_dispatcher_batch_wait_ms",
    "distributed_worker_dispatcher_max_batch",
    "distributed_worker_dispatcher_target_batch",
    "distributed_worker_target_batch_seconds",
    "distributed_worker_min_games_per_batch", "distributed_worker_max_games_per_batch",
    "distributed_worker_upload_target_positions", "distributed_worker_upload_flush_seconds",
    "distributed_worker_shared_cache_dir",
    "distributed_worker_username", "distributed_worker_password",
    "distributed_worker_password_env",
    "distributed_min_workers_per_trial", "distributed_max_worker_delta_per_rebalance",
    "distributed_server_port", "distributed_server_host", "distributed_server_public_url",
    "distributed_server_root_override", "tune_replay_root_override",
    "distributed_upload_compact_shard_size", "distributed_upload_compact_max_age_seconds",
    "distributed_upload_compact_buffer_bytes", "distributed_upload_compact_buffer_uploads",
    # Volunteer-facing trust-on-first-use registration. DEFAULT OFF, and
    # RESTART-GATED: the server captures it at create_app time, so a live
    # reload cannot open or close registration on a running server.
    "worker_self_register",
    # Global account cap for the above (#410). REQUIRED when the flag is on and
    # must be < every retention entry ceiling; see `_check_self_register_cap`.
    "worker_self_register_max_accounts",
    "require_worker_lease",
    "distributed_inference_broker_enabled", "distributed_inference_shared_broker",
    "distributed_inference_batch_wait_ms",
    "distributed_inference_adaptive_idle_ms",
    "distributed_inference_use_compile", "distributed_inference_compile_mode",
    "distributed_inference_aot_dir",
    "distributed_inference_max_batch_per_slot",
    "distributed_inference_slots_per_worker",
    "distributed_pause_selfplay_during_training", "distributed_wait_timeout_seconds",
    "distributed_stop_selfplay_before_training",
    "distributed_prefetch_shards",
    "distributed_async_test_eval", "distributed_async_test_eval_timeout_s",
    "distributed_min_games_fraction",
    "distributed_prev_model_max_fraction",
    "distributed_stale_pause_target_games",
    "tune_metric", "tune_mode", "tune_num_to_keep", "tune_keep_last_experiments",
    "tune_scheduler",
    "eval_games", "eval_sf_nodes", "eval_mcts_simulations",
    "holdout_fraction", "holdout_capacity", "test_steps",
    "freeze_holdout_at", "reset_holdout_on_drift", "drift_threshold", "drift_sample_size",
    "era_probe_path", "era_probe_inwindow_path", "era_probe_rows",
    "era_probe_interval", "era_probe_batch_size",
    "search_feature_dropout_p", "search_w_volatility",
    "search_diff_focus", "search_loss_weights", "search_categorical_bins",
    "search_smolgen", "search_nla",
    "search_optimizer", "search_optimizer_choices",
    "asha_optimizer_only", "asha_optimizer_repeats",
    "pbt_synch",
    "gpbt_pairwise_lr", "gpbt_pairwise_momentum",
    "gpbt_inertia_weight", "gpbt_winner_weight",
    "gpbt_quantile_fraction", "gpbt_resample_probability",
    "pb2_perturbation_interval", "min_replay_size",
    "gate_games",
    "gate_mode", "gate_window_iters", "gate_min_iters",
    "gate_min_games_per_side", "gate_demote_delta_elo", "gate_demote_step_elo",
    "gate_alpha", "gate_max_hold_iters",
    "shuffle_buffer_size", "shuffle_refresh_interval", "shuffle_refresh_shards",
    "replay_shard_recency_exponent",
    "shuffle_draw_cap_frac", "shuffle_wl_max_ratio",
    "replay_sf_gap_priority_weight",
    "replay_fast_low_surprise_priority",
    # ⚑ tune:, NOT train:. Filed here by consumer location (the replay-sampling
    # family above; the blend applies at buffer sample time). An operator will
    # mentally file it beside policy_target_temp/w_sf_own in train:, and a live
    # edit under train: makes _check_unknown reject the WHOLE reload (all
    # concurrent edits included) mid-run, and is fatal at launch. Deactivate by
    # setting 0.0, never by deleting the line.
    "sf_p0_blend_alpha",
    "shard_size",
    "exploit_replay_refresh_enabled", "exploit_replay_keep_fraction",
    "exploit_replay_donor_shards", "exploit_replay_skip_newest",
    "exploit_replay_share_top_enabled", "exploit_replay_top_k_trials",
    "exploit_replay_top_within_best_frac", "exploit_replay_top_min_metric",
    "exploit_replay_max_unseen_iters_per_source", "exploit_replay_top_shards_per_source",
    "exploit_replay_local_keep_recent_fraction", "exploit_replay_local_keep_older_fraction",
    "exploit_replay_share_fraction",
    "pause_file", "pause_poll_seconds",
    "best_regret_checkpoints_dir",
    "salvage_seed_pool_dir", "salvage_reinit_volatility_heads",
    "salvage_restore_pid_state", "salvage_restore_donor_config",
    "salvage_restore_full_trainer_state",
    "salvage_startup_no_share_iters", "salvage_startup_max_train_steps",
    "salvage_startup_post_share_ramp_iters", "salvage_startup_post_share_max_train_steps",
    "warm_start_lr_max_ratio",
)


def _build_flat_allowlist() -> frozenset[str]:
    """Derive the set of keys accepted at the YAML root level."""
    keys: set[str] = set(_CORE_KEYS)
    keys.update(_STOCKFISH_KEYS)
  # selfplay, train, tune: flat name == nested name
    keys.update(_SELFPLAY_KEYS)
  # model has special handling but these flat names are accepted
    keys.update(_MODEL_PASSTHROUGH)
    keys.add("model")  # kind → model
    keys.add("no_smolgen")  # use_smolgen → no_smolgen (inverted)
    keys.update(_TRAIN_KEYS)
    keys.update(_TUNE_KEYS)
    return frozenset(keys)


_FLAT_ALLOWLIST = _build_flat_allowlist()


def _check_unknown(section: str, section_cfg: dict, allowed: set[str]) -> None:
    """Raise ValueError listing YAML keys that are not in the allowlist.

    Fail-loud beats silently dropping keys; stale configs from before a
    simplification would otherwise run with surprising defaults.
    """
    if "train_views_per_position" in section_cfg:
        # Deliberately a HARD error, not a silent alias. The old key's budget
        # was computed from matching_positions (current-model games only) while
        # 4.5-6.5x more positions were actually ingested, so its value meant
        # ~1/5.6 of what its name claimed (measured 0.46 true views while the
        # config read 2.5). Aliasing it to the fixed denominator would multiply
        # real reuse by ~5.6x on the first restart after this change -- exactly
        # the silent behavior change this rename exists to prevent.
        raise ValueError(
            "train_views_per_position was RENAMED to "
            "train_views_per_ingested_position and its meaning CHANGED: the "
            "budget now divides by positions actually ingested into the replay "
            "buffer (positions_replay_added) instead of matching_positions, "
            "which is 4.5-6.5x smaller. Your old value was ~5.6x larger than "
            "the true reuse it produced -- DIVIDE IT BY ~5.6 when renaming "
            "(e.g. 14.0 -> 2.5), or you will get ~5.6x more training steps "
            "than intended. Verify with the new train_views_actual metric."
        )
    unknown = sorted(k for k in section_cfg if k not in allowed)
    if unknown:
        raise ValueError(
            f"Unknown keys in yaml '{section}:' section: {unknown}. "
            "These are typically leftovers from a prior config schema; "
            "delete them or update to the current names."
        )


_RUN_BOOLEAN_KEYS = frozenset({
    "resume", "salvage_dry_run", "salvage_copy_replay",
    "salvage_restore_pid_state", "salvage_restore_donor_config",
    "salvage_restore_full_trainer_state", "salvage_reinit_volatility_heads",
    "distributed_worker_use_compile", "distributed_worker_auto_tune",
    "distributed_worker_threaded", "distributed_worker_inference_fp8",
    "distributed_inference_broker_enabled", "distributed_inference_shared_broker", "pbt_synch",
    "distributed_stop_selfplay_before_training",
    "search_smolgen", "search_nla", "search_optimizer",
    "asha_optimizer_only", "search_feature_dropout_p",
    "search_w_volatility", "search_volatility_source",
    "reset_holdout_on_drift", "bootstrap_zero_policy_heads",
    "exploit_replay_refresh_enabled", "exploit_replay_share_top_enabled",
    "no_smolgen", "smolgen_relation_basis", "phase_output_adapter",
    "phase_smolgen", "use_nla", "gradient_checkpointing",
    "sf_pid_enabled", "progressive_mcts", "no_amp",
    "use_compile", "syzygy_policy",
    "diff_focus_enabled", "diff_focus_norm_enabled", "diff_focus_norm_shared",
    "opening_fen_net_side_to_move", "opening_fen_selfplay_only",
    "record_lc0_root_input", "history_rep_fix", "record_relations",
    "record_prior_top1", "record_dense_sf_policy", "record_sf_p0_policy",
    "record_sf_p0_regret", "record_fast_ply_value",
    "use_qk_rmsnorm", "use_deepnorm", "use_dynamic_relations",
    "policy_dynamic_relations", "categorical_head_coupled", "enable_policy_sf_head",
    # Read with a bare ``bool(config.get(...))`` somewhere in the package or the
    # scripts (trial, trainer, distributed runtime), where a quoted ``"false"``
    # is truthy and would silently turn a data- or topology-affecting feature
    # ON. ``tests/test_yaml_boolean_keys.py`` scans every module for such reads
    # of a flattened trial-config key so a new one cannot skip this list.
    "bootstrap_reinit_volatility_heads", "distributed_async_test_eval",
    "distributed_inference_use_compile", "distributed_pause_selfplay_during_training",
    "distributed_prefetch_shards", "gumbel_root_full_width",
    "gumbel_target_untempered_prior", "rebuild_sf_targets", "replay_upgrade_v1_planes",
    "require_worker_lease", "selfplay_resume_inflight_games",
    "sf_refute_full_node_moves", "sf_refute_record_opp_rows", "sf_wdl_use_cp_logistic",
    "syzygy_adjudicate", "syzygy_in_search", "syzygy_rescore_policy",
    "use_adjusted_wdl_target", "worker_self_register",
    # train/trainer.py (TrainerConfig assembly from the trial config).
    "rebuild_categorical_target", "sf_policy_sparse_ce",
})


_SECTION_NAMES = frozenset({"stockfish", "selfplay", "train", "model", "tune"})


def _check_boolean_run_values(cfg: dict[str, Any]) -> None:
    """Reject truthy strings and numbers for argparse boolean settings."""
    for key in sorted(_RUN_BOOLEAN_KEYS):
        value = cfg.get(key)
        if value is not None and not isinstance(value, bool):
            raise ValueError(
                f"YAML {key!r} must be a boolean: use true/false, not 0/1 "
                f"(got {type(value).__name__} {value!r})"
            )


def _check_section_mappings(cfg: dict[str, Any]) -> None:
    """Refuse malformed nested sections instead of silently dropping them."""
    for name in sorted(_SECTION_NAMES):
        if name not in cfg or isinstance(cfg[name], dict):
            continue
        value = cfg[name]
        raise ValueError(
            f"YAML '{name}:' section must be a mapping/dict, "
            f"got {type(value).__name__}"
        )


def _flatten_root_keys(cfg: dict[str, Any], out: dict[str, Any]) -> None:
    """Copy root-level keys (those not nested under sections) into ``out``.

    Raises if any root-level key is neither a known section nor in the flat
    allowlist — typically a leftover from a prior config schema.
    """
    root_unknown: list[str] = []
    for k, v in cfg.items():
        if k in _SECTION_NAMES:
            continue
        if k in _FLAT_ALLOWLIST:
            out[k] = v
        else:
            root_unknown.append(k)
    if root_unknown:
        raise ValueError(
            f"Unknown yaml root-level keys: {sorted(root_unknown)}. "
            "Nest them under stockfish/selfplay/train/model/tune, rename to "
            "a current flat key, or delete if retired."
        )


def _copy_section_keys(out: dict[str, Any], section: dict[str, Any], keys: tuple[str, ...]) -> None:
    """Copy each key in ``keys`` from ``section`` into ``out`` if present."""
    for k in keys:
        if k in section:
            out[k] = section[k]


def _apply_stockfish_section(out: dict[str, Any], section: dict[str, Any]) -> None:
    _check_unknown("stockfish", section, set(_STOCKFISH_KEYS) | set(_STOCKFISH_LEGACY.keys()))
    _copy_section_keys(out, section, _STOCKFISH_KEYS)
  # Legacy alias map (e.g. "path" -> "stockfish_path"); new-style wins if both
  # are present.
    for old_k, new_k in _STOCKFISH_LEGACY.items():
        if old_k in section and new_k not in section:
            out[new_k] = section[old_k]


def _apply_train_section(out: dict[str, Any], section: dict[str, Any]) -> None:
    _check_unknown("train", section, set(_TRAIN_KEYS) | {"device"})
    _copy_section_keys(out, section, _TRAIN_KEYS)
  # train.device sets the global device only if not set at the root level.
    if "device" in section and "device" not in out:
        out["device"] = section["device"]


def _apply_model_section(out: dict[str, Any], section: dict[str, Any]) -> None:
    _check_unknown("model", section, set(_MODEL_PASSTHROUGH) | {"kind", "use_smolgen"})
    if "kind" in section:
        out["model"] = section["kind"]
    _copy_section_keys(out, section, _MODEL_PASSTHROUGH)
    if "use_smolgen" in section:
        use_smolgen = section["use_smolgen"]
        if not isinstance(use_smolgen, bool):
            raise ValueError(
                "YAML model.use_smolgen must be a boolean (true/false), "
                f"got {type(use_smolgen).__name__}"
            )
        out["no_smolgen"] = not use_smolgen


def _apply_tune_section(out: dict[str, Any], section: dict[str, Any]) -> None:
  # pb2_bounds_* are dynamic — any number of them allowed.
    unknown = sorted(k for k in section if k not in _TUNE_KEYS and not k.startswith("pb2_bounds_"))
    if unknown:
        raise ValueError(
            f"Unknown keys in yaml 'tune:' section: {unknown}. "
            "These are typically leftovers from a prior config schema; "
            "delete them or update to the current names."
        )
    _copy_section_keys(out, section, _TUNE_KEYS)
    out.update({k: v for k, v in section.items() if k.startswith("pb2_bounds_")})


def _without_retired_keys(cfg: dict[str, Any], *, source: str) -> dict[str, Any]:
    """A copy of *cfg* with every retired key dropped, at the root and in sections.

    Runs BEFORE the unknown-key checks, so a yaml that still carries a retired
    line loads with a warning instead of being refused (``config_keys.
    RETIRED_CONFIG_KEYS``). The caller's mapping is not mutated.
    """
    out = dict(cfg)
    drop_retired_config_keys(out, source=source)
    for name in _SECTION_NAMES:
        section = out.get(name)
        if isinstance(section, dict) and any(k in RETIRED_CONFIG_KEYS for k in section):
            section = dict(section)
            drop_retired_config_keys(section, source=f"{source} ({name}: section)")
            out[name] = section
    return out


def flatten_run_config_defaults(
    cfg: dict[str, Any], *, source: str | None = None,
) -> dict[str, Any]:
    """Map a nested YAML config into run.py argparse defaults.

    Supports both:
    - flat keys matching argparse destinations (e.g. sf_nodes, sf_policy_temp)
    - nested sections: stockfish/selfplay/train/model/tune

    Raises ValueError if a recognized section is not a mapping or contains unknown keys.
    A retired key (``config_keys.RETIRED_CONFIG_KEYS``) is not an unknown key:
    it is dropped with a warning naming *source* (the yaml path, when known).
    """
    out: dict[str, Any] = {}
    _check_section_mappings(cfg)
    cfg = _without_retired_keys(cfg, source=source or "the yaml config")
    _flatten_root_keys(cfg, out)

  # Nested sections override matching flat keys.
    stockfish = cfg.get("stockfish")
    if isinstance(stockfish, dict):
        _apply_stockfish_section(out, stockfish)

    selfplay = cfg.get("selfplay")
    if isinstance(selfplay, dict):
        _check_unknown("selfplay", selfplay, set(_SELFPLAY_KEYS))
        _copy_section_keys(out, selfplay, _SELFPLAY_KEYS)

    train = cfg.get("train")
    if isinstance(train, dict):
        _apply_train_section(out, train)

    model = cfg.get("model")
    if isinstance(model, dict):
        _apply_model_section(out, model)

    tune = cfg.get("tune")
    if isinstance(tune, dict):
        _apply_tune_section(out, tune)

    # For clipping caps, explicit null is an operation (disable the cap),
    # not an absent override. Preserve it through both launch and live reload.
    flat: dict[str, Any] = {
        k: v for k, v in out.items()
        if v is not None or k in {"zclip_max_norm", "grad_clip"}
    }
    # Validate the effective LR before a live reload can mutate config or its
    # key baseline. Keep the original value: numeric strings and zero retain
    # their existing consumer behavior (`lr: 0` builds the optimizer at LR 0
    # at launch; a mid-run reload ignores it because `Trainer.set_peak_lr`
    # skips non-positive peaks). A boolean is refused even though float(True)
    # works: consumers cast with float(), so `lr: true` would silently train at
    # LR 1.0. A negative LR is never legitimate: under `aurora` it builds and
    # trains backwards. The sign check is on the converted float, so "-1" is
    # refused and -0.0 compares equal to 0 and is accepted.
    if "lr" in flat:
        if isinstance(flat["lr"], bool):
            raise ValueError(
                f"YAML 'lr' must be a finite number, not a boolean ({flat['lr']!r})"
            )
        try:
            lr = float(flat["lr"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("YAML 'lr' must be a finite number") from exc
        if not math.isfinite(lr):
            raise ValueError("YAML 'lr' must be a finite number")
        if lr < 0.0:
            raise ValueError(f"YAML 'lr' must not be negative, got {flat['lr']!r}")
    _check_sparse_sf_policy_flags(flat)
    _check_volatility_search_unsupported(flat)
    _check_target_only_knobs_require_zero_temperature(flat)
    _check_boolean_run_values(flat)
    _check_pb2_bounds(flat)
    _check_exploit_replay_share_fraction(flat)
    _check_pid_node_bounds(flat)
    _check_pid_regret_limits(flat)
    _check_self_register_cap(flat)
    validate_fresh_rl_config(flat)
    validate_sequential_selfplay_config(flat)
    validate_selfplay_syzygy(flat)
    # The yaml text only: a trial's own config may carry a stale path after a
    # deleted line, which consumers treat as inert (effective_rescore_path).
    refuse_unread_rescore_path(flat)
    return flat


# Every selfplay knob that can make a ply's move temperature positive, PAIRED
# WITH THE VALUE THE RUN REALIZES WHEN THE KEY IS ABSENT. Listed rather than
# pattern-matched on "temperature" so that adding a new schedule key forces a
# decision here instead of quietly widening the hole.
#
# ⚑⚑ The realized default is the whole guard. ``flatten_run_config_defaults``
# copies only the keys the yaml actually CONTAINS, so a plain ``flat.get(k, 0.0)``
# reads a MISSING ``temperature:`` line as 0.0 -- while ``TrialConfig.from_dict``
# realizes it as 1.0 and ``build_recommended_worker`` publishes 1.0 to the
# worker. Read that way the guard fails open on exactly the config
# ``configs/pbt2_small.yaml`` warns about in its own comment ("without them
# `temperature` defaults to 1.0, `temperature_endgame` to 0.6") -- a presence
# check wearing a value check's costume, which is this repo's signature defect.
# Every default below is the one ``TrialConfig.from_dict`` applies, and
# ``tests/test_target_sigma_decoupling.py`` pins the pairing against the loader
# and against ``temperature_for_ply`` BY EXECUTION rather than by eye.
#
# ``None`` means "absent is not an independent source of heat": the two
# ``selfplay_*`` keys are ``None`` when absent and then fall back to their
# non-selfplay counterparts (``selfplay/network_turn.py:~755``), which are
# already listed here with their own realized defaults.
_MOVE_TEMPERATURE_KEYS: tuple[tuple[str, float | None], ...] = (
    ("temperature", 1.0),
    ("temperature_after", 0.0),
    ("temperature_endgame", 0.6),
    ("selfplay_temperature", None),
    ("selfplay_temperature_endgame", None),
)


def _realized_move_temperature(flat: dict[str, Any], key: str, absent: float | None) -> float:
    """What ``key`` is worth to the RUN, including when the yaml omits it."""
    raw = flat.get(key)
    if raw is None:  # `flat` has already dropped explicit nulls
        return 0.0 if absent is None else float(absent)
    return float(raw)


# Selfplay knobs that change the STORED improved policy and deliberately leave
# the PLAYED move alone. Each is a separate adjustment to one term of the same
# softmax(log_prior + sigma*Qbar); both share the identical temperature
# exposure, so they share one guard rather than growing a second copy of it.
#
# The value is paired with the coercion `TrialConfig.from_dict` applies to it,
# not with a generic truthiness test: the cap is `max(0, int(v))`, so a yaml
# `0.5` REALIZES as 0 = off, and a guard using `float(v) > 0` would refuse a
# pairing the run would not actually have been in. A guard has to share the
# criterion's instrument.
_TARGET_ONLY_KNOBS: tuple[tuple[str, Callable[[Any], bool]], ...] = (
    # shrinks sigma on the Q term
    ("gumbel_target_max_visit_cap", lambda v: max(0, int(v)) > 0),
    # undoes policy_temp on the prior term
    ("gumbel_target_untempered_prior", bool),
)


def _check_target_only_knobs_require_zero_temperature(flat: dict[str, Any]) -> None:
    """The target-only knobs are only ISOLATED at move temperature 0.

    They change the improved policy that gets STORED and leave the played move
    where it was -- but only because the played move is the sequential-halving
    survivor, drawn inside the search from the UNMODIFIED arm. At a POSITIVE
    move temperature,
    ``selfplay/network_turn.py:_resample_actions_with_temperature`` re-draws the
    move from the RETURNED policy, which is the modified one, so either knob
    would silently start changing play as well as the target.

    That would be worse than a bug: every strength readout taken while one was
    on would be measuring a search change attributed to a target change.
    Production runs all of these at 0.0 today, so this refuses a combination
    nobody is running rather than breaking one somebody is.

    A hard error, not a clamp, for the same reason as the volatility check: a
    clamp re-creates the accepted-and-silently-ignored shape. If the pairing is
    ever genuinely wanted, the fix is to return the play policy and the target
    policy separately from the search -- not to relax this.
    """
    on = sorted(
        key for key, realizes_on in _TARGET_ONLY_KNOBS
        if flat.get(key) is not None and realizes_on(flat[key])
    )
    if not on:
        return
    hot = sorted(
        key for key, absent in _MOVE_TEMPERATURE_KEYS
        if _realized_move_temperature(flat, key, absent) > 0.0
    )
    if not hot:
        return
    raise ValueError(
        f"{on} is set together with a positive move temperature ({hot}). These "
        f"are TARGET-only knobs only while the played move is the halving "
        f"survivor; at temperature > 0 the move is re-drawn from the stored "
        f"(modified) policy in "
        f"selfplay/network_turn.py:_resample_actions_with_temperature, so they "
        f"would change PLAY too and no strength readout taken with them on "
        f"would be interpretable. Set the temperatures to 0.0 EXPLICITLY -- an "
        f"ABSENT key is not 0.0, it realizes as the loader's default (1.0 for "
        f"`temperature`, 0.6 for `temperature_endgame`) -- or leave {on} off."
    )


def _check_volatility_search_unsupported(flat: dict[str, Any]) -> None:
    """Reject volatility-aware search: no search in the package implements it.

    ``volatility_q_scale``/``volatility_fpu`` are the two keys
    ``mcts.gumbel.volatility_search_enabled`` reads (``volatility_anchor`` alone
    is inert). Only the pure-Python Gumbel search implemented them, and it was
    removed with the rest of the Python search route on 2026-12-16 (restore
    commit 1eb529ca, docs/archive/python_reference_route.md). Before that a
    non-zero value moved selfplay off the C search onto a Python search that no
    distributed-worker evaluator could serve, killing the whole fleet.

    This is deliberately a HARD error rather than a clamp to 0.0: clamping would
    re-create the accepted-and-silently-ignored defect this check exists to end.
    The keys stay in the selfplay allowlist so that an existing yaml carrying
    their default still loads and a non-zero value gets this message instead
    of a generic "unknown key".
    """
    offenders = sorted(
        k for k in ("volatility_q_scale", "volatility_fpu")
        if float(flat.get(k, 0.0) or 0.0) != 0.0
    )
    if not offenders:
        return
    raise ValueError(
        f"selfplay volatility-aware search is NOT runnable: {offenders} is "
        f"non-zero. Only the pure-Python Gumbel search implemented these knobs, "
        f"and it was removed with the Python search route (restore commit "
        f"1eb529ca, docs/archive/python_reference_route.md); the compiled "
        f"search has no code for them. Set both to 0.0."
    )


def _check_sparse_sf_policy_flags(flat: dict[str, Any]) -> None:
    """Reject the silent-supervision-loss flag combination.

    With ``selfplay.record_dense_sf_policy: false`` new shards carry only
    sparse MultiPV labels; unless ``train.sf_policy_sparse_ce`` is also on,
    compute_loss has neither a dense target nor the sparse path for those
    rows and the policy_sf head silently stops training on them.
    """
    if flat.get("record_dense_sf_policy", True):
        return
    if not flat.get("sf_policy_sparse_ce", False):
        raise ValueError(
            "selfplay.record_dense_sf_policy: false requires "
            "train.sf_policy_sparse_ce: true — without it, samples written "
            "with only sparse MultiPV labels get NO policy_sf supervision."
        )


def _check_exploit_replay_share_fraction(flat: dict[str, Any]) -> None:
    """Refuse an ``exploit_replay_share_fraction`` outside ``[0, 1]`` at the loader.

    The consumer (``replay_exchange._ingest_one_shard``) used to subsample only
    for ``0 < f < 1`` and ingest the WHOLE donor shard otherwise, so a sign typo
    (``-0.5``), ``nan`` or ``1.5`` meant "share everything", while
    ``TrialConfig.from_dict`` passed the number through raw. The key is
    live-reloadable, so the check lives HERE rather than in ``from_dict``: a bad
    live edit rejects the whole reload and the trial keeps its previous config
    (a ``from_dict`` raise would kill the trial mid-iteration), and a bad launch
    value is fatal before anything starts.

    Numeric strings are realized with ``float()`` -- the coercion
    ``TrialConfig.from_dict`` applies, and the one ``_check_pb2_bounds`` uses --
    so the value validated is the value the trial runs. ``bool`` is refused even
    though ``float(True)`` is 1.0: ``true`` here is a typo, not a fraction.
    """
    import math

    key = "exploit_replay_share_fraction"
    if key not in flat:
        return
    value = flat[key]
    try:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise TypeError
        realized = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"YAML {key} must be a real number in [0, 1], got {value!r} "
            f"({type(value).__name__})."
        ) from None
    if not math.isfinite(realized) or not 0.0 <= realized <= 1.0:
        raise ValueError(
            f"YAML {key} must be a finite number in [0, 1], got {value!r}. "
            f"Out-of-range values used to ingest the WHOLE donor shard."
        )


def _check_self_register_cap(flat: dict[str, Any]) -> None:
    """Refuse ``worker_self_register`` without a valid global account cap (#410).

    Both keys are driver-launch-fixed (baked into the server command line), so
    the loader is the one place a bad pair can be refused before a server ever
    starts: fatal at launch, and a live reload carrying one is rejected whole
    rather than sitting in the yaml until the next ``run.py`` restart opens
    registration uncapped. ``create_app`` re-checks the same rule against the
    ceilings it was actually built with.
    """
    enabled = strict_config_bool(
        flat.get("worker_self_register", False),
        key="worker_self_register", source="YAML",
    )
    validate_self_register_cap(
        enabled=enabled,
        cap=flat.get(SELF_REGISTER_CAP_KEY),
        source="YAML",
    )


# The PID's node floor/ceiling, with the default `pid_from_config` realizes
# when the key is absent (the inversion check must see the realized pair, not
# only the keys the yaml happens to contain).
_PID_NODE_BOUND_DEFAULTS: tuple[tuple[str, int], ...] = (
    ("sf_pid_min_nodes", 100),
    ("sf_pid_max_nodes", 50000),
)


def _check_pid_node_bounds(flat: dict[str, Any]) -> None:
    """Refuse node bounds the PID would truncate, zero, or invert.

    Both keys are live (``DifficultyPID.refresh_live_params``), and the PID used
    to read them with a bare ``int()``: ``1.5`` silently became 1 and ``0`` was
    accepted. Rejecting here makes a bad live edit a whole-reload rejection
    (the old config stays in effect) and a bad launch config fatal, instead of
    a value applied raw inside the iteration loop.
    """
    from chess_anti_engine.stockfish.pid import positive_node_count

    realized: dict[str, int] = {}
    for key, default in _PID_NODE_BOUND_DEFAULTS:
        if key not in flat:
            realized[key] = default
            continue
        n = positive_node_count(flat[key])
        if n is None:
            raise ValueError(
                f"YAML '{key}' must be a positive integer node count, got {flat[key]!r}"
            )
        realized[key] = n
    lo, hi = realized["sf_pid_min_nodes"], realized["sf_pid_max_nodes"]
    if lo > hi:
        raise ValueError(
            f"YAML sf_pid_min_nodes ({lo}) must not exceed sf_pid_max_nodes ({hi})"
        )


def _check_pid_regret_limits(flat: dict[str, Any]) -> None:
    """Refuse a regret floor above its ceiling, or a limit that is no finite number.

    A swapped pair used to load, and the controller then held the regret at the
    floor, above its own ceiling: games too easy for the net. An absent key counts
    with the default that ``pid_from_config`` gives it.
    """
    from chess_anti_engine.stockfish.pid import regret_limits

    lo = flat.get("sf_pid_wdl_regret_min", 0.01)
    hi = flat.get("sf_pid_wdl_regret_max", 1.0)
    if regret_limits(lo, hi) is None:
        raise ValueError(
            f"YAML sf_pid_wdl_regret_min ({lo!r}) and sf_pid_wdl_regret_max ({hi!r}) "
            "must be finite numbers, and the first must not exceed the second"
        )


def _check_pb2_bounds(flat: dict[str, Any]) -> None:
    """Reject a malformed ``pb2_bounds_*`` before Ray or the harness sees it.

    These bounds are not advisory: ``tune/harness.py:_build_mutation_param_space``
    REPLACES the searched key with ``tune.uniform(*bounds)`` at launch, and the
    mid-run reloader skips searched keys, so ``pb2_bounds_lr`` -- not
    ``train.lr`` -- is what sets the production learning rate. Before this
    check a malformed entry failed in one of two silent ways:

    * wrong shape (a scalar, a bare string, three elements) -- dropped without a
      word by ``harness._collect_mutation_bounds``, so the key quietly stopped
      being searched and the yaml value took over;
    * non-finite or inverted (``[nan, 1]``, ``[1, 0]``) -- accepted here and
      failed later, inside Ray, far from the line that caused it.

    Deliberately NO magnitude cap: the safe ceiling depends on the optimizer
    and ``matrix_lr_multiplier`` (the danger figure is a per-param-group LR),
    and other ``pb2_bounds_*`` keys have unrelated scales. ``lo == hi`` is the
    supported way to pin a searched key and stays valid.
    """
    import math

    for key in sorted(k for k in flat if k.startswith("pb2_bounds_")):
        value = flat[key]
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(
                f"YAML tune.{key} must be a two-element [lo, hi] list, got "
                f"{value!r}. A malformed entry is otherwise DROPPED by "
                f"tune/harness.py:_collect_mutation_bounds, silently "
                f"un-searching the key."
            )
        for bound in value:
            # Numeric STRINGS stay accepted: YAML reads `3e-5` (no decimal
            # point) as a string, and `_collect_mutation_bounds` already
            # realizes it with float() -- the same coercion used here, so the
            # value validated is the value the harness searches. Consistent
            # with the loader's `lr` policy (PR #1209). bool is refused even
            # though float(True) works: `[true, 1]` is a typo, not a bound.
            try:
                if isinstance(bound, bool) or not isinstance(bound, (int, float, str)):
                    raise TypeError
                realized = float(bound)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(
                    f"YAML tune.{key} bounds must be real numbers (or numeric "
                    f"strings), got {bound!r} ({type(bound).__name__}) in "
                    f"{value!r}."
                ) from None
            if not math.isfinite(realized):
                raise ValueError(
                    f"YAML tune.{key} bounds must be finite, got {value!r}."
                )
        lo, hi = float(value[0]), float(value[1])
        # A learning rate is never negative; production draws its LR from
        # these bounds, not from `train.lr`. Other searched keys may be signed.
        if key == "pb2_bounds_lr" and lo < 0.0:
            raise ValueError(
                f"YAML tune.{key} bounds must not be negative, got {value!r}."
            )
        if lo > hi:
            raise ValueError(
                f"YAML tune.{key} must satisfy lo <= hi, got {value!r}."
            )
