"""One training phase of the simple RL loop.

Default: a shuffled exact-once presentation schedule. Each phase is one pass
WITHOUT replacement over the rows scheduled for it (the new generation's, plus
the previous generation's under ``presentations=2``), served by
``ScheduledSampler`` in precomputed batches with a short final batch, so every
trainable row is presented exactly ``presentations`` times in its lifetime; a
per-row ledger derived from completed phases enforces it. The explicit
alternative ``sample_with_replacement`` draws uniformly WITH replacement from
the last ``window`` generations for ``updates`` (or ``passes`` x rows / batch)
updates. The repo's ``Trainer`` does the step: its
optimizer, LR warmup, AMP, mirror augmentation and ``compute_loss`` are used
unchanged, configured with the policy loss on the stored target plus (when
``w_wdl`` > 0) the WDL loss on ``outcome_weight * game outcome +
search_weight * stored search value`` (normalised to a mix, which is what the
loss's ``search_wdl_frac`` is). Every SF target is 0, and so is every
auxiliary head weight unless a lever below turns it on.

Auxiliary targets, each off by default (weight 0: nothing is loaded or derived
and the term is not in the loss): the soft-policy, future-policy and moves-left
terms of ``compute_loss`` (``w_soft`` / ``w_future`` / ``w_moves_left``), and
the short-term value target (``w_short_value``: the ``sf_eval`` head, unused in
this loop otherwise, trained on one stored horizon of exponentially averaged
future search values; ``select_short_value_target``). The
soft target is derived here from the stored main target at
``soft_policy_temp`` (``derive_soft_targets``); the other two are the fields
every collect stores. Policy-surprise weighting (``policy_surprise_mix``,
0 = off) weights each row's MAIN policy term by
``(1 - m) + m * KL_i / mean KL`` (``policy_surprise_weights``).

Optional, each off by default: a KL anchor to a frozen reference net on the
policy and/or WDL heads (attached through the Trainer's single penalty hook,
the one ``configure_frozen_policy_anchor`` uses), and a fixed fraction of
every batch drawn from an external supervised corpus whose rows keep their
own labels, and the sibling-ordering value term (``w_sibling``; materialised
child pairs, ``simple_rl/sibling.py``) on the same penalty hook.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import shutil
import sys
import time
from collections.abc import Callable, Container, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from chess_anti_engine.replay.augment import (
    MIRROR_RULE_ALL, MIRROR_RULE_ARRAY_KEY, batch_mirror_rule, castling_rights_rows, validate_mirror_rule,
)
from chess_anti_engine.simple_rl.collect import (
    LoadedShard,
    _make_durable,
    concat_arrays,
    gather_rows,
    generation_shards,
    shard_row_meta,
)
from chess_anti_engine.simple_rl import weight_average as wavg
from chess_anti_engine.simple_rl.card_rest import CardRest
from chess_anti_engine.simple_rl.held_memory import HeldMemory
from chess_anti_engine.simple_rl.packed_rows import per_row, take, window_bytes
from chess_anti_engine.simple_rl.phase_stamps import stamp
from chess_anti_engine.simple_rl.replay_sample import TrainedRows, trained_group
from chess_anti_engine.utils.short_value import (
    SHORT_VALUE_FIELD, SHORT_VALUE_FLAG, SHORT_VALUE_HORIZONS, SHORT_VALUE_SUM_TOLERANCE, horizon_decay,
    horizon_slot_and_value, target_entropy,
)
from chess_anti_engine.simple_rl.common import (
    input_ref, is_holdout_game, read_manifest, resolve_collect_dir, seed_for, sha256_file, write_json_atomic,
    write_manifest,
)

# Everything the configured loss reads, plus the flags that gate it. Other
# shard fields (SF labels, root statistics, ...) never reach the batch.
TRAIN_KEYS: tuple[str, ...] = (
    "x", "policy_target", "wdl_target", "priority", "has_policy",
    "legal_mask", "has_legal_mask", "search_wdl", "has_search_wdl",
    "is_network_turn", "has_is_network_turn", "is_selfplay", "has_is_selfplay",
)
REQUIRED_KEYS: tuple[str, ...] = ("x", "policy_target", "wdl_target", "legal_mask", "has_legal_mask")
# Root statistics read ONLY to build targets at load time (prepare_targets);
# dropped before a row reaches the sampler.
TARGET_SOURCE_KEYS: tuple[str, ...] = (
    "root_survivor_q", "has_root_survivor_q", "root_net_wdl", "has_root_net_wdl",
    "root_log_prior", "has_root_log_prior", "root_child_visits",
)
# Stored auxiliary targets by the TrainSettings weight that trains them: loaded only when that weight is non-zero
# (aux_train_keys), so the default phase reads and serves exactly the fields it always did. The soft target has no
# entry: it is derived from the stored main target (derive_soft_targets), never read from the shard.
AUX_TARGET_KEYS: dict[str, tuple[str, ...]] = {
    "w_soft": (),
    "w_future": ("future_policy_target", "has_future", "future_legal_mask", "has_future_legal_mask"),
    "w_moves_left": ("moves_left", "has_moves_left"),
    # The stored (rows, registered horizons, 3) field; select_short_value_target replaces it by the ONE trained
    # horizon's (rows, 3) target under SHORT_VALUE_BATCH_KEY before a row reaches the sampler.
    "w_short_value": (SHORT_VALUE_FIELD, SHORT_VALUE_FLAG),
}
# The model attribute each auxiliary weight trains (compute_loss falls back to the MAIN policy logits when the
# soft / future output is absent, which would silently train another head: refuse_missing_aux_heads).
# w_short_value REUSES ChessNet.value_sf_eval: a 3-logit value head on the trunk output with its own body, built
# for the Stockfish WDL label and trained by production's w_sf_eval. The scratch loop has no Stockfish label and
# always passed w_sf_eval 0, so there the head has never had a gradient; no parameter is added.
AUX_HEAD_MODULES: dict[str, str] = {"w_soft": "policy_soft", "w_future": "policy_future",
                                    "w_moves_left": "moves_left", "w_short_value": "value_sf_eval"}
# Their TrainMetrics columns, reported in the phase summary only when the weight is non-zero.
AUX_LOSS_KEYS: dict[str, str] = {"w_soft": "soft_policy_loss", "w_future": "future_policy_loss",
                                 "w_moves_left": "moves_left_loss", "w_short_value": "sf_eval_loss"}
# The compute_loss weight kwarg each auxiliary setting is passed as (trainer_kwargs).
AUX_LOSS_KWARGS: dict[str, str] = {"w_soft": "w_soft", "w_future": "w_future", "w_moves_left": "w_moves_left",
                                   "w_short_value": "w_sf_eval"}
SHORT_VALUE_BATCH_KEY = "short_value_t"   # replay.dataset.collate_arrays / compute_loss
DEFAULT_SHORT_VALUE_HORIZON = 8           # mean plies; one of utils.short_value.SHORT_VALUE_HORIZONS
DEFAULT_SOFT_POLICY_TEMP = 2.0  # selfplay GameConfig.soft_policy_temp: the temperature of the stored soft target
# Settings added with the auxiliary-target and policy-surprise levers, at the values that mean "off". A field at
# its off value is left out of every record (manifest settings, resume key), each on its own, so the default
# path's files are unchanged and a manifest sealed before the fields existed still round-trips
# (recorded_settings; scripts/vm_checks.py settings_round_trip). A reader takes an absent key as its off value.
LEVER_OFF_SETTINGS: dict[str, Any] = {"w_soft": 0.0, "w_future": 0.0, "w_moves_left": 0.0,
                                      "soft_policy_temp": DEFAULT_SOFT_POLICY_TEMP,
                                      "policy_surprise_mix": 0.0, "policy_surprise_cap": 0.0,
                                      "trunk_grad_probe": False, "cuda_graphs": False,
                                      "w_short_value": 0.0, "short_value_horizon": DEFAULT_SHORT_VALUE_HORIZON,
                                      "matrix_momentum": None, "aux_optimizer": "adamw",
                                      "aurora_wide_polar": False}
# The root statistics policy_surprise_weights reads (dropped with the other TARGET_SOURCE_KEYS).
SURPRISE_SOURCE_KEYS: tuple[str, ...] = ("has_root_log_prior", "root_log_prior", "root_child_visits")
SURPRISE_ROW_WEIGHT = "policy_row_weight"
SURPRISE_DIRECTION = "KL(stored policy_target || stored root prior), over the searched root support"
SURPRISE_KL_FLOOR = 1e-7  # nats
LEVER_CHUNK_ROWS = 8192
VALUE_SOURCES = ("survivor_q", "stored_search_wdl")
DRAW_SOURCES = ("net", "zero")
PRIOR_MIX_SOURCES = ("reference", "actor")
INIT_OPTIMIZER_STATES = ("fresh", "checkpoint")
OPTIMIZER_STATES = ("fresh", "continue")
# What the Trainer can build. It refuses any other name itself, but only when it is built: after a whole collect.
OPTIMIZERS = ("nadamw", "adamw", "muon", "aurora", "soap")
WEIGHT_DECAY_MODES = ("weight_decay", "soda")
# Canonical Trainer matrix_optimizer_scope names (train/trainer.py
# _matrix_optimizer_filter; the aliases it also accepts are not offered here).
MATRIX_OPTIMIZER_SCOPES = ("default", "block_all", "mlp_only", "mlp_out", "mlp_out_v", "mlp_attn_all",
                           "block_all_smolgen")
# Optimizers whose construction reads matrix_optimizer_scope (the Aurora/Muon
# matrix group, SOAP's split); weight_decay_mode "soda" reads it too.
SCOPED_OPTIMIZERS = ("aurora", "muon", "soap")
MODEL_FILE = "model.pt"
# Where unset optimizer knobs come from: "trainer" = the Trainer's constructor
# defaults (the driver's historical behaviour); "init-checkpoint" = the
# run's init checkpoint's saved param groups (and zclip on/off), resolved once
# by resolve_optimizer_hparams and recorded.
OPTIMIZER_HPARAM_SOURCES = ("trainer", "init-checkpoint")
GRAD_CLIP_MODES = ("none", "zclip")
# "flat": the peak lr for the whole phase (historical: a cosine whose period is
# 1e9 updates). "cosine-phase": one cosine from the peak lr (after warmup) down
# to lr_floor over the phase's planned optimizer updates, restarted each phase.
LR_SCHEDULES = ("flat", "cosine-phase")
# The Aurora knobs the driver passes to the Trainer when set. Each is read by
# the Aurora optimizer only (matrix_lr_multiplier / the weight decays by the
# Aurora and Muon splits); validate() refuses one that would be ignored. The
# Trainer reads aux_weight_decay under every optimizer; this loop refuses it
# outside Aurora and Muon, so the decay stays at the Trainer's 1e-4 there.
AURORA_KNOBS = ("aurora_pp_iterations", "aurora_pp_beta", "aurora_polar_steps", "aurora_polar_method",
                "aurora_polar_dtype")
SPLIT_KNOBS = ("matrix_lr_multiplier", "matrix_weight_decay", "aux_weight_decay")
# Read by the same two optimizers, off by default and passed to the Trainer only when on.
SPLIT_SETTINGS = ("matrix_momentum", "aux_optimizer", "aurora_wide_polar")
AUX_OPTIMIZERS = ("adamw", "nadamw")  # train/aux_nadamw.py AUX_OPTIMIZERS, without its torch import
_CHECKPOINT_CLIP_FIELD = "grad_clip_mode"


def _sl_rows_per_batch(batch_size: int, sl_frac: float) -> int:
    """The full-batch mix shared by preflight and both samplers."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not 0.0 <= sl_frac < 1.0:
        raise ValueError(f"sl_mix_frac must be in [0, 1), got {sl_frac}")
    n_sl = round(sl_frac * batch_size)
    if sl_frac > 0 and not 0 < n_sl < batch_size:
        raise ValueError(f"sl_mix_frac {sl_frac} rounds to {n_sl} SL rows in a batch of {batch_size}; "
                         "a mixed batch needs both self-play and SL rows")
    return n_sl


def _loss_weight(name: str, value: float) -> float:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value}")
    return value


@dataclass(frozen=True)
class TrainSettings:
    # Presentation schedule (default): every trainable row is presented
    # exactly `presentations` times in its lifetime, by shuffled passes
    # WITHOUT replacement. 1 = once, in the phase after its generation is
    # collected; 2 (the cap) = once there and once in the next generation's
    # phase. The phase's rows are a consequence of that schedule.
    presentations: int = 1
    # Explicit non-default alternative: uniform WITH replacement over the last
    # `window` generations for `updates` (or passes x rows / batch) updates.
    sample_with_replacement: bool = False
    window: int | None = None
    batch_size: int = 256
    updates: int = 0
    passes: float | None = None
    lr: float = 3e-5
    lr_floor: float | None = None
    warmup_steps: int = 0
    warmup_start: float = 0.0
    optimizer: str = "nadamw"
    optimizer_state: str = "fresh"
    # Under optimizer_state=continue the checkpoint's optimizer hyperparameters
    # (peak lr, lr floor, per-group weight decay, ...) are restored with its
    # state; a requested value that differs is REFUSED unless this is set,
    # which re-applies the requested values onto the restored optimizer.
    reapply_optimizer_hparams: bool = False
    # The other resolution of a param-group hyperparameter difference on a
    # restore: keep the CHECKPOINT's group values (e.g. the SL base's Aurora
    # polar knobs) instead of this run's configured ones. Applies to every
    # restore this run makes (the init checkpoint at generation 1, the previous
    # phase under optimizer_state=continue) and never to a fresh optimizer.
    # Mutually exclusive with reapply_optimizer_hparams; peak lr / lr floor
    # differences are never adopted (they stay refuse-or-reapply).
    adopt_checkpoint_optimizer_hparams: bool = False
    # Generation 1 only (the phase that starts from the run's init model, where
    # optimizer_state=continue has no previous phase to continue): "checkpoint"
    # restores the init checkpoint's optimizer moments and per-parameter step
    # counters instead of a fresh optimizer. The checkpoint's scheduler is NOT
    # restored (it belongs to the run that wrote it); this phase's schedule at
    # --lr drives the rate. Same refusal / reapply rules as continue.
    init_optimizer_state: str = "fresh"
    # Which 2-D matrices the Aurora/Muon group owns (Trainer's matrix_optimizer_scope).
    # Only consulted by those optimizers; the SL base was trained with "mlp_out".
    matrix_optimizer_scope: str = "default"
    weight_decay_mode: str = "weight_decay"
    mirror_prob: float = 0.5
    # Which rows the mirror may flip (replay/augment.py MIRROR_RULES). The default
    # keeps every row with a castling right for either side unmirrored (its flip is
    # an impossible position: king on d1/d8 with castling rights; owner-approved
    # 2026-12-01). "all" is the legacy rule every run before it trained, kept so
    # banked runs reproduce exactly. The coins are drawn as under "all"; an
    # ineligible row whose coin says mirror is presented once, unmirrored -- each
    # stored row is still presented exactly `presentations` times, and the mirrored
    # share falls from mirror_prob to mirror_prob * (1 - castling-rights share).
    mirror_rule: str = "no_castling_rights"
    w_policy: float = 1.0
    w_wdl: float = 1.0
    value_outcome_weight: float = 1.0
    value_search_weight: float = 0.0
    # What "stored search value" means when value_search_weight > 0:
    # survivor_q (default) = the halving survivor's completed Q turned into a
    # WDL (see search_value_wdl); stored_search_wdl = the shard's legacy
    # search_wdl field. Never the root-node visit average (biased low).
    value_search_source: str = "survivor_q"
    value_draw_source: str = "net"
    # Policy target = lam * stored target + (1 - lam) * prior, then
    # policy_target_temp (inside the loss). 1.0 = off.
    policy_prior_mix: float = 1.0
    prior_mix_source: str = "reference"
    prior_mix_reference: str | None = None
    policy_target_temp: float = 1.0
    kl_policy: float = 0.0
    kl_wdl: float = 0.0
    kl_reference: str | None = None
    sl_mix_dir: str | None = None
    sl_mix_frac: float = 0.0
    sl_mix_max_rows: int = 1_000_000
    holdout_frac: float = 0.05
    probe_rows: int = 2048
    device: str = "cpu"
    use_amp: bool = False
    seed: int = 0
    # Train on rows from collects whose evaluator cap could absorb leaves
    # (capped_collect_record). Refused by default; recorded when allowed.
    allow_capped_collect_rows: bool = False
    # Hold the window's train rows' x / legal_mask bit-packed in host RAM
    # (packed_rows: the binary planes declared by the input encoding, verified
    # on every row; each served batch is rebuilt bit-identically on the host).
    # Execution only: the served batches are the unpacked loader's, byte for byte.
    pack_window: bool = False
    # Exact-once mode only: after each listed optimizer update count (strictly
    # increasing, each <= the phase's planned updates) the phase writes
    # train/snapshots/step_<k>/ (weights-only model.pt + metrics.json) without
    # changing the training it is part of. See write_snapshot.
    snapshot_updates: tuple[int, ...] = ()
    # Optimizer knobs (None = not set: from optimizer_hparams_source). The
    # realised values are read back off the optimizer into the manifest
    # (realised_optimizer: param_group_table, grad_clip).
    optimizer_hparams_source: str = "trainer"
    matrix_lr_multiplier: float | None = None
    matrix_weight_decay: float | None = None
    aux_weight_decay: float | None = None
    aurora_pp_iterations: int | None = None
    aurora_pp_beta: float | None = None
    aurora_polar_steps: int | None = None
    aurora_polar_method: str | None = None
    aurora_polar_dtype: str | None = None
    # Three more of the Muon / Aurora split, recorded only when set (LEVER_OFF_SETTINGS): the matrix group's momentum
    # (None = the Trainer's 0.95), the rule of every other tensor ("nadamw" = the step --optimizer nadamw gives them),
    # and the plain polar factor for wide matrices, as the published Aurora has it.
    matrix_momentum: float | None = None
    aux_optimizer: str = "adamw"
    aurora_wide_polar: bool = False
    # Gradient clipping: None = "none" (the driver's historical setting) unless
    # resolved from the init checkpoint; "zclip" = the Trainer's adaptive
    # z-score clip (25-step EMA warmup), with an optional hard cap.
    grad_clip: str | None = None
    zclip_max_norm: float | None = None
    lr_schedule: str = "flat"
    # What resolve_optimizer_hparams filled in, and from where (recorded).
    optimizer_hparams_resolved: dict[str, Any] | None = None
    # Gradient accumulation: one optimizer step per `accum_steps` micro-batches
    # of `batch_size` rows, so the effective batch is batch_size * accum_steps.
    # The Trainer scales each micro-batch's loss by rows / batch_size /
    # accum_steps, so every row's coefficient is 1 / (batch_size * accum_steps):
    # the step's gradient is the native big batch's (see plan_batches).
    # Warmup / the LR schedule / snapshot_updates count OPTIMIZER steps.
    accum_steps: int = 1
    # Exact-once only, the alternative to snapshot_updates for comparing
    # different effective batches at matched samples: snapshot after the first
    # optimizer step at which this many rows have been presented (resolved
    # against the batch plan by snapshot_updates_for_rows; recorded).
    snapshot_rows: tuple[int, ...] = ()
    # Value rows per game (0 = every row, the historical behaviour). With r > 0
    # the WDL term reads only r rows of each game -- the r with the smallest
    # sha256("value_row:<game_id>:<ply_index>") -- and every stored row keeps
    # its policy term. The choice depends only on (game_id, ply), so it is the
    # same in any row order, on a resume and in every arm. See value_row_weights
    # for the loss normalisation.
    value_rows_per_game: int = 0
    # Per-game weighting of the WDL term (simple_rl/game_weighting.py). "position" (the default, the historical
    # behaviour: no weight is attached) weights every value row 1; "sqrt" weights a game's rows by n ** -1/2 and
    # "game" by 1/n, n = the game's usable value rows (network-turn rows of its whole collect), normalised to mean 1
    # over the phase's value rows. Rows, the policy term, sampling and the optimizer are untouched.
    value_game_weighting: str = "position"
    # Sibling-ordering value term (simple_rl/sibling.py; 0 = off, the default
    # path is unchanged). w * mean over pairs of (min(v_A, v_B)/64) *
    # Huber_0.2(dv - dq) on child pairs materialised by
    # scripts/simple_rl_sibling_pairs.py into sibling_dir/gen_<g>/. The first
    # `sibling_rows` rows of each batch that carry pairs present all their pairs.
    w_sibling: float = 0.0
    sibling_rows: int = 128
    # The term's pairs are forwarded at most `sibling_chunk_pairs` at a time, each chunk with its own backward
    # inside the penalty hook (sibling.py): peak memory = the root batch + one chunk. Gradient-equivalent at any
    # value (float summation order only); there is no unchunked path. Default 64: on the 5090, peak reserved
    # = 16.95 + 0.0574 GiB per pair in one graph (operator diagnostic 2026-11-22, rows 0/16/32/64), so a 64-pair
    # chunk adds ~3.7 GiB; 128 rows (~255 pairs) in one graph needed ~31.6 of 31.8 GiB.
    sibling_chunk_pairs: int = 64
    # The term's loss form (sibling.py): "diff" regresses dv onto dq (Huber_0.2; the registered form); "order" is
    # the margin ranking loss relu(min(sibling_order_margin, |dq|) - sign(dq) * dv) on pairs with
    # |dq| >= sibling_order_min_dq, weighted by min_visits / 64 (the cap at |dq| is part of the form). Margin and threshold are read only with "order", and must then be given.
    sibling_loss: str = "diff"
    # The term's unit: "pairs" (the K sampled pairs per row of the version-2 sidecar) or "roots" (the root-list
    # sidecar: every pair among each root's >= min-visits children, per-root mean, n_eff-weighted over roots; order
    # form only). With "roots", sibling_rows is the number of ROOTS per batch.
    sibling_unit: str = "pairs"
    sibling_order_margin: float | None = None
    sibling_order_min_dq: float | None = None
    sibling_dir: str | None = None
    # Value-head step multiplier (0 < m <= 1; 1 = off, the default path untouched). After every optimizer step each
    # parameter of the WDL value head is set to old + m * (new - old), so its whole update -- the adaptive step AND the
    # decoupled weight decay -- is m times what the optimizer computed, at every step (warmup and any schedule
    # included). The optimizer's moments and group layout are not touched. Scaling the value LOSS (w_wdl) cannot do
    # this under an Adam-family optimizer: the step of a parameter only the value loss reaches is normalised by that
    # parameter's own gradient scale. See ValueHeadStepScale.
    value_head_lr_mult: float = 1.0
    # Weight averaging (simple_rl/weight_average.py; "off" = the default path untouched: no file, record or resume-key
    # change). "tail": uniform mean of the weights after every optimizer update from ceil(tail_start x planned
    # updates) (at least 1; the default 0 = every update of the phase) to the end, final included, reset every phase. "ema": per-update exponential average with this decay,
    # carried across phases (weight_average_state.pt), started at zero and bias-corrected (no start-weight share). The
    # average is written as model_avg.pt and PLAYS (next collect, the loop's arena); model.pt stays the raw weights
    # the next phase trains from. Each knob is refused when its mode would ignore it.
    weight_average: str = "off"
    weight_average_tail_start: float = 0.0
    weight_average_decay: float = 0.99
    # Auxiliary targets (each 0 = off: nothing is loaded or derived and the term is not in the loss; the default
    # path is unchanged). The production loss's own terms and masks (train/losses.py compute_loss):
    # w_soft = CE of the policy_soft head to the main target at temperature soft_policy_temp (p ** (1/T),
    # renormalised; derived at load from the stored main target, which is what collection's stored soft field is
    # at T = 2 -- derive_soft_targets), over network-turn rows with has_policy_soft, set here to has_policy: the
    # main policy term's rows; w_future = CE of the policy_future head to the stored improved policy two plies on,
    # over rows with has_future (policy rows only, none within two plies of a game's end; check_aux_targets);
    # w_moves_left = smooth L1 of the moves_left head on the stored target, over network-turn rows.
    w_soft: float = 0.0
    w_future: float = 0.0
    w_moves_left: float = 0.0
    # Read only with w_soft > 0 (refused otherwise unless at the default).
    soft_policy_temp: float = DEFAULT_SOFT_POLICY_TEMP
    # Policy-surprise weighting (0 = off: no weight is attached). With m in (0, 1] each policy row's MAIN policy term
    # is multiplied by (1 - m) + m * KL_i / mean KL, KL_i = KL(stored target || stored root prior), the mean over the
    # row's own collected generation's trainable policy rows, so the weights have mean 1 within each generation and
    # a row has the same weight in every phase that presents it. The value term and the auxiliary terms are
    # untouched. See policy_surprise_weights.
    policy_surprise_mix: float = 0.0
    # Optional ceiling on the surprise weights (0 = off, else >= 1): weights above it are set to it and NOT
    # renormalised, so a capped generation's mean weight is below 1 (recorded). Read only with the mix > 0.
    policy_surprise_cap: float = 0.0
    # Observation only (off by default): before and after the phase, the gradient norm of each weighted loss term
    # on the parameters every active term reaches (the shared trunk), on the phase's first planned batch. Runs in
    # eval mode through torch.autograd.grad, so it draws no random number and writes no .grad: the training is
    # bit-identical with it on (tests/test_simple_rl_aux_surprise.py). See trunk_gradient_shares.
    trunk_grad_probe: bool = False
    # Launch each training pass, and each update of the weight average, as one recorded CUDA graph
    # (train/pass_graph.py) instead of kernel by kernel. The same kernels in the same order; the summary's
    # ``cuda_graphs`` says how many updates were replayed, of the pass and of the average.
    cuda_graphs: bool = False
    # Short-term value target (0 = off: nothing is loaded and the term is not in the loss; the default path is
    # unchanged). With w > 0: soft CE of the value_sf_eval head's 3 logits to the stored ``short_value_target`` of
    # ONE horizon (short_value_horizon, mean plies: the exponentially weighted average of the game's search root
    # values from the row's ply on, filled with the final outcome; utils/short_value.py), over network-turn rows
    # that carry it, times w. The collect must have stored that horizon (--short-value-horizons); rows of the
    # window without the target contribute nothing and are counted. What stays as it is: the main value term, its
    # target and weight (w_wdl). Two choices, both recorded in the summary:
    # - the per-row value weight (value_game_weighting / value_rows_per_game) multiplies this term's rows too: the
    #   target is game-correlated the way the outcome is (every row of a game shares its tail);
    # - value_head_lr_mult does NOT cover the head: the multiplier scales value_wdl's own tensors only
    #   (value_head_parameters), so value_sf_eval steps at the optimizer's full learning rate. The search never
    #   reads this head; it exists for the gradient it sends into the trunk.
    w_short_value: float = 0.0
    # Read only with w_short_value > 0 (refused otherwise unless at the default).
    short_value_horizon: int = DEFAULT_SHORT_VALUE_HORIZON

    def effective_batch(self) -> int:
        return int(self.batch_size) * int(self.accum_steps)

    def search_wdl_frac(self) -> float:
        outcome = _loss_weight("value_outcome_weight", float(self.value_outcome_weight))
        search = _loss_weight("value_search_weight", float(self.value_search_weight))
        total = outcome + search
        if not math.isfinite(total) or total <= 0:
            raise ValueError("value_outcome_weight + value_search_weight must be finite and > 0")
        return search / total

    def validate_loss_weights(self) -> None:
        # A negative head weight reverses the gradient. A negative KL weight
        # can either disable the anchor or reverse one term of a joint anchor.
        for name in ("w_policy", "w_wdl", "kl_policy", "kl_wdl", *AUX_TARGET_KEYS):
            _loss_weight(name, float(getattr(self, name)))
        self.search_wdl_frac()

    def validate_policy_target_temp(self) -> None:
        """The Trainer's own range check of the temperature, which it makes only when it is built: after a collect."""
        if float(self.policy_target_temp) != 1.0:  # 1.0 is off, and needs no import
            import torch

            from chess_anti_engine.train.losses import retemper_main_policy_target

            retemper_main_policy_target(torch.ones(1, 2), temp=self.policy_target_temp)

    def validate(self) -> None:
        self.validate_loss_weights()
        if not 0.0 <= self.holdout_frac < 1.0:
            raise ValueError(f"holdout_frac must be in [0, 1), got {self.holdout_frac}")
        if not 0.0 <= self.mirror_prob <= 1.0:
            raise ValueError(f"mirror_prob must be in [0, 1], got {self.mirror_prob}")
        _sl_rows_per_batch(self.batch_size, self.sl_mix_frac)
        if self.sl_mix_frac > 0 and not self.sl_mix_dir:
            raise ValueError("--sl-mix-frac > 0 needs --sl-mix-dir")
        if self.sl_mix_frac > 0 and self.sl_mix_max_rows < 1:
            raise ValueError("sl_mix_max_rows must be positive with an SL mix")
        if self.presentations not in (1, 2):
            raise ValueError(f"presentations must be 1 or 2 (the cap is 2), got {self.presentations}")
        if not self.sample_with_replacement and (
                self.window is not None or int(self.updates) > 0 or self.passes is not None):
            raise ValueError("window / updates / passes apply only with sample_with_replacement; the default "
                             "schedule presents each row exactly `presentations` times")
        if self.value_search_source not in VALUE_SOURCES:
            raise ValueError(f"value_search_source must be one of {VALUE_SOURCES}")
        validate_mirror_rule(self.mirror_rule)
        if self.value_draw_source not in DRAW_SOURCES:
            raise ValueError(f"value_draw_source must be one of {DRAW_SOURCES}")
        if self.prior_mix_source not in PRIOR_MIX_SOURCES:
            raise ValueError(f"prior_mix_source must be one of {PRIOR_MIX_SOURCES}")
        if not 0.0 <= float(self.policy_prior_mix) <= 1.0:
            raise ValueError("policy_prior_mix must be in [0, 1]")
        self._validate_unread_sources()
        self._validate_rates()
        self.validate_policy_target_temp()
        if self.optimizer_state not in OPTIMIZER_STATES:
            raise ValueError(f"optimizer_state must be one of {OPTIMIZER_STATES}, got {self.optimizer_state!r}")
        if str(self.optimizer).lower() not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {self.optimizer!r}")
        if str(self.weight_decay_mode).lower() not in WEIGHT_DECAY_MODES:
            raise ValueError(f"weight_decay_mode must be one of {WEIGHT_DECAY_MODES}, got {self.weight_decay_mode!r}")
        if self.init_optimizer_state not in INIT_OPTIMIZER_STATES:
            raise ValueError(f"init_optimizer_state must be one of {INIT_OPTIMIZER_STATES}")
        if self.reapply_optimizer_hparams and self.adopt_checkpoint_optimizer_hparams:
            raise ValueError("reapply_optimizer_hparams (use the configured group hyperparameters) and "
                             "adopt_checkpoint_optimizer_hparams (keep the checkpoint's) are mutually exclusive")
        if self.matrix_optimizer_scope not in MATRIX_OPTIMIZER_SCOPES:
            raise ValueError(f"matrix_optimizer_scope must be one of {MATRIX_OPTIMIZER_SCOPES}, "
                             f"got {self.matrix_optimizer_scope!r}")
        if (self.matrix_optimizer_scope != "default" and str(self.optimizer).lower() not in SCOPED_OPTIMIZERS
                and self.weight_decay_mode != "soda"):
            raise ValueError(f"matrix_optimizer_scope {self.matrix_optimizer_scope!r} is read only by the "
                             f"{SCOPED_OPTIMIZERS} optimizers (or weight_decay_mode soda); with optimizer "
                             f"{self.optimizer!r} it would be ignored")
        opt = str(self.optimizer).lower()
        if self.optimizer_hparams_source not in OPTIMIZER_HPARAM_SOURCES:
            raise ValueError(f"optimizer_hparams_source must be one of {OPTIMIZER_HPARAM_SOURCES}")
        if self.optimizer_hparams_source != "trainer" and opt != "aurora":
            raise ValueError("optimizer_hparams_source init-checkpoint reproduces an Aurora split; with optimizer "
                             f"{self.optimizer!r} it would be ignored")
        unread = [k for k in AURORA_KNOBS if getattr(self, k) is not None and opt != "aurora"]
        no_split = opt not in ("aurora", "muon")
        unread += [k for k in SPLIT_KNOBS if k != "aux_weight_decay" and getattr(self, k) is not None and no_split]
        if unread:
            raise ValueError(f"{unread} are read only by the Aurora split (matrix knobs also by Muon); with "
                             f"optimizer {self.optimizer!r} they would be ignored")
        self._validate_split_settings(opt)
        if self.aux_weight_decay is not None and no_split:
            raise ValueError("aux_weight_decay can be set only with optimizer aurora or muon; with optimizer "
                             f"{self.optimizer!r} this loop keeps the decay fixed at 1e-4")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}, got {self.lr_schedule!r}")
        if self.lr_schedule == "flat" and self.lr_floor is not None and float(self.lr_floor) != float(self.lr):
            # lr_floor == lr says what flat does, and many recorded runs pass both.
            raise ValueError(f"lr_floor {self.lr_floor} with lr_schedule flat would be ignored: the rate stays at lr "
                             f"{self.lr}; use lr_schedule cosine-phase, or leave lr_floor out")
        if self.lr_schedule == "cosine-phase":
            if self.sample_with_replacement:
                raise ValueError("lr_schedule cosine-phase needs the exact-once schedule's planned updates")
            if self.optimizer_state == "continue":
                raise ValueError("lr_schedule cosine-phase restarts each phase's cosine from the Trainer's step, "
                                 "which optimizer_state continue carries across phases; use fresh state")
            if self.lr_floor is None or not float(self.lr_floor) < float(self.lr):
                raise ValueError("lr_schedule cosine-phase decays to lr_floor; give an lr_floor below lr (without "
                                 "one the schedule would be flat while recorded as a decay)")
        if self.grad_clip is not None and self.grad_clip not in GRAD_CLIP_MODES:
            raise ValueError(f"grad_clip must be one of {GRAD_CLIP_MODES}, got {self.grad_clip!r}")
        if self.zclip_max_norm is not None and self.realised_grad_clip() != "zclip":
            raise ValueError("zclip_max_norm is read only with grad_clip zclip; it would be ignored")
        if self.zclip_max_norm is not None and not float(self.zclip_max_norm) > 0:
            raise ValueError(f"zclip_max_norm must be > 0, got {self.zclip_max_norm}")
        if int(self.accum_steps) < 1:
            raise ValueError(f"accum_steps must be >= 1, got {self.accum_steps}")
        if int(self.accum_steps) > 1 and (self.kl_policy > 0 or self.kl_wdl > 0):
            # ReferenceAnchor.penalty is a mean over ONE micro-batch's eligible
            # rows; the Trainer adds it per micro-batch, so with unequal
            # eligible counts the accumulated penalty is not the big batch's.
            raise ValueError("accum_steps > 1 with a KL anchor (kl_policy / kl_wdl) is refused: the anchor's "
                             "penalty is a per-micro-batch mean, so under accumulation it is not the effective "
                             "batch's penalty; use a native batch (accum_steps 1) with the anchor")
        if int(self.accum_steps) > 1 and self.sl_mix_frac > 0:
            raise ValueError("accum_steps > 1 with sl_mix_frac > 0 is refused: the SL share is rounded per "
                             "micro-batch, so the accumulated step is not the effective batch's mix")
        if int(self.value_rows_per_game) < 0:
            raise ValueError(f"value_rows_per_game must be >= 0 (0 = every row), got {self.value_rows_per_game}")
        if int(self.value_rows_per_game) > 0 and self.sl_mix_frac > 0:
            raise ValueError("value_rows_per_game > 0 with sl_mix_frac > 0 is refused: SL rows have no game ids "
                             "to choose value rows by")
        if int(self.value_rows_per_game) > 0 and float(self.w_wdl) <= 0:
            raise ValueError("value_rows_per_game > 0 with w_wdl 0 would be ignored: there is no value term to mask")
        if int(self.value_rows_per_game) > 0 and int(self.accum_steps) > 1:
            # Refused here, before any collect runs, as well as by
            # refuse_masked_heads_under_accumulation at train time: every
            # micro-batch would hold a different number of value rows, so the
            # accumulated value gradient would not be the effective batch's.
            raise ValueError("value_rows_per_game > 0 with accum_steps > 1 is refused: micro-batches hold unequal "
                             "value-row counts, so the accumulated value gradient is not the effective batch's; "
                             "use accum_steps 1")
        self._validate_value_game_weighting()
        self._validate_sibling()
        self._validate_levers()
        m = self.value_head_lr_mult
        if isinstance(m, bool) or not math.isfinite(float(m)) or not 0.0 < float(m) <= 1.0:
            raise ValueError(f"value_head_lr_mult must be a finite number in (0, 1] (1 = off), got {m!r}")
        if float(m) < 1.0 and not any(float(w) > 0 for w in (self.w_wdl, self.w_sibling, self.kl_wdl)):
            raise ValueError(f"value_head_lr_mult {m} with w_wdl, w_sibling and kl_wdl all 0 would be ignored: "
                             "nothing trains the value head")
        wavg.validate_settings(self.weight_average, self.weight_average_tail_start, self.weight_average_decay)
        if not any(float(w) > 0 for w in (self.w_policy, self.w_wdl, self.w_sibling, self.kl_policy, self.kl_wdl)):
            # Nothing would carry a gradient: the first backward fails after the
            # whole phase has been set up. Refused here instead.
            raise ValueError("every training term is 0 (w_policy, w_wdl, w_sibling, kl_policy, kl_wdl): "
                             "there is nothing to train")
        if self.snapshot_updates and self.snapshot_rows:
            raise ValueError("snapshot_updates and snapshot_rows are alternatives; give one")
        rows = [int(k) for k in self.snapshot_rows]
        if rows:
            if self.sample_with_replacement:
                raise ValueError("snapshot_rows applies to the exact-once schedule only, not sample_with_replacement")
            if rows[0] < 1 or any(b <= a for a, b in itertools.pairwise(rows)):
                raise ValueError(f"snapshot_rows must be strictly increasing positive row counts, got {rows}")
        snaps = [int(k) for k in self.snapshot_updates]
        if snaps:
            if self.sample_with_replacement:
                raise ValueError("snapshot_updates applies to the exact-once schedule only, not "
                                 "sample_with_replacement")
            if snaps[0] < 1 or any(b <= a for a, b in itertools.pairwise(snaps)):
                raise ValueError(f"snapshot_updates must be strictly increasing positive update counts, got {snaps}")

    def _validate_split_settings(self, opt: str) -> None:
        """matrix_momentum, aux_optimizer and aurora_wide_polar: in range, and only where the optimizer reads them."""
        m = self.matrix_momentum
        if m is not None and (isinstance(m, bool) or not 0.0 <= float(m) < 1.0):
            raise ValueError(f"matrix_momentum must be in [0, 1), got {m!r}")
        if self.aux_optimizer not in AUX_OPTIMIZERS:
            raise ValueError(f"aux_optimizer must be one of {AUX_OPTIMIZERS}, got {self.aux_optimizer!r}")
        if not isinstance(self.aurora_wide_polar, bool):
            raise ValueError(f"aurora_wide_polar must be true or false, got {self.aurora_wide_polar!r}")
        for name, readers in (("matrix_momentum", ("aurora", "muon")), ("aux_optimizer", ("aurora", "muon")),
                              ("aurora_wide_polar", ("aurora",))):
            if getattr(self, name) != LEVER_OFF_SETTINGS[name] and opt not in readers:
                raise ValueError(f"{name} {getattr(self, name)!r} is read only by {readers}; with optimizer "
                                 f"{self.optimizer!r} it would be ignored")

    def _validate_rates(self) -> None:
        """A rate that is no number, or below 0, would reach the Trainer only after a whole collect."""
        for name, above_zero in (("lr", True), ("lr_floor", False), ("warmup_start", False),
                                 ("matrix_lr_multiplier", True), ("matrix_weight_decay", False),
                                 ("aux_weight_decay", False)):
            rate = getattr(self, name)
            if rate is None:
                continue
            if not math.isfinite(float(rate)) or float(rate) < 0 or (above_zero and float(rate) == 0):
                raise ValueError(f"{name} must be a finite number {'> 0' if above_zero else '>= 0'}, got {rate!r}")
        if int(self.warmup_steps) < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if float(self.warmup_start) != 0 and int(self.warmup_steps) == 0:
            raise ValueError(f"warmup_start {self.warmup_start} is read only with warmup_steps > 0; with warmup_steps 0 "
                             "it would be ignored")

    def _validate_unread_sources(self) -> None:
        """Refuse a source that nothing reads because its weight is off. ``sl_mix_dir`` is not one of them: a run may
        pause its mix with ``sl_mix_frac`` 0 and go on with it later (``_check_sl_cursor``)."""
        search, mixes = float(self.value_search_weight) > 0, float(self.policy_prior_mix) < 1.0
        survivor = search and self.value_search_source == "survivor_q"
        for name, given, read, needs in (
                ("value_search_source", self.value_search_source != "survivor_q", search, "value_search_weight > 0"),
                ("value_draw_source", self.value_draw_source != "net", survivor,
                 "value_search_weight > 0 and value_search_source survivor_q"),
                ("prior_mix_source", self.prior_mix_source != "reference", mixes, "policy_prior_mix < 1"),
                ("prior_mix_reference", bool(self.prior_mix_reference), mixes and self.prior_mix_source == "reference",
                 "policy_prior_mix < 1 and prior_mix_source reference"),
                ("kl_reference", bool(self.kl_reference), float(self.kl_policy) > 0 or float(self.kl_wdl) > 0,
                 "kl_policy > 0 or kl_wdl > 0")):
            if given and not read:
                raise ValueError(f"{name} {getattr(self, name)!r} is read only with {needs}; it would be ignored")

    def _validate_value_game_weighting(self) -> None:
        _value_game_weighting_refusals(self)

    def aux_weights(self) -> dict[str, float]:
        """The auxiliary-target weights that are on (non-zero), by setting name."""
        return {k: float(getattr(self, k)) for k in AUX_TARGET_KEYS if float(getattr(self, k)) != 0.0}

    def _validate_levers(self) -> None:
        aux = self.aux_weights()
        # (not w_short_value: its target is a value, untouched by either policy-target rewrite)
        on = sorted(k for k in aux if k != "w_short_value") + (
            ["policy_surprise_mix"] if not isinstance(self.policy_surprise_mix, bool)
            and float(self.policy_surprise_mix) > 0 else [])
        if on and (float(self.policy_prior_mix) < 1.0 or float(self.policy_target_temp) != 1.0):
            # The soft target and the surprise KL are taken from the STORED target; the main term would train on
            # the rewritten one (prior mix at load, temperature inside the loss), so the two would disagree.
            raise ValueError(f"{on} with policy_prior_mix {self.policy_prior_mix} / policy_target_temp "
                             f"{self.policy_target_temp} is refused: the soft target and the surprise weights are "
                             "derived from the stored policy target, which these two settings rewrite for the main "
                             "term only; use policy_prior_mix 1 and policy_target_temp 1")
        if aux and float(self.sl_mix_frac) > 0:
            raise ValueError(f"{sorted(aux)} > 0 with sl_mix_frac > 0 is refused: SL rows are loaded without the "
                             "auxiliary targets, so their share of every batch would train nothing on these terms")
        if float(self.w_future) > 0 and int(self.accum_steps) > 1:
            # Rows within two plies of a game's end have no future target, so micro-batches hold unequal counts
            # (the reason refuse_masked_heads_under_accumulation exists); refused before any collect is spent.
            raise ValueError("w_future > 0 with accum_steps > 1 is refused: rows near a game's end carry no future "
                             "target, so the accumulated future-policy gradient is not the effective batch's; use "
                             "accum_steps 1")
        t = self.soft_policy_temp
        if isinstance(t, bool) or not math.isfinite(float(t)) or not float(t) > 0:
            raise ValueError(f"soft_policy_temp must be a finite number > 0, got {t!r}")
        if float(t) != DEFAULT_SOFT_POLICY_TEMP and float(self.w_soft) == 0:
            raise ValueError(f"soft_policy_temp {t} is read only with w_soft > 0; with w_soft 0 it would be ignored")
        m = self.policy_surprise_mix
        if isinstance(m, bool) or not math.isfinite(float(m)) or not 0.0 <= float(m) <= 1.0:
            raise ValueError(f"policy_surprise_mix must be a finite number in [0, 1] (0 = off), got {m!r}")
        if float(m) > 0:
            if float(self.w_policy) <= 0:
                raise ValueError(f"policy_surprise_mix {m} with w_policy 0 would be ignored: there is no main policy "
                                 "term to weight")
            if float(self.sl_mix_frac) > 0:
                raise ValueError(f"policy_surprise_mix {m} with sl_mix_frac > 0 is refused: SL rows have no stored "
                                 "root prior to weight by")
        c = self.policy_surprise_cap
        if isinstance(c, bool) or not math.isfinite(float(c)) or not (float(c) == 0.0 or float(c) >= 1.0):
            raise ValueError(f"policy_surprise_cap must be 0 (off) or a finite number >= 1, got {c!r}")
        if float(c) != 0.0 and not float(m) > 0:
            raise ValueError(f"policy_surprise_cap {c} is read only with policy_surprise_mix > 0; with the mix 0 it "
                             "would be ignored")
        if self.trunk_grad_probe and self.sample_with_replacement:
            raise ValueError("trunk_grad_probe reads the exact-once schedule's first planned batch; it is refused "
                             "with sample_with_replacement")
        if self.cuda_graphs:
            # The Trainer refuses these as well, but only after a collect has been spent.
            against = [what for what, on in (
                (f"device {self.device}", not str(self.device).startswith("cuda")),
                (f"accum_steps {self.accum_steps}", int(self.accum_steps) != 1),
                ("a KL anchor", float(self.kl_policy) > 0 or float(self.kl_wdl) > 0),
                ("w_sibling > 0", float(self.w_sibling) > 0),
                (f"optimizer {self.optimizer}", self.optimizer in ("aurora", "muon"))) if on]
            if against:
                raise ValueError(f"cuda_graphs records the plain training pass on a CUDA device; it is refused with {', '.join(against)}")
        h = self.short_value_horizon
        try:
            horizon_slot_and_value(h)
        except ValueError as exc:
            raise ValueError(f"short_value_horizon: {exc}") from exc
        if int(h) != DEFAULT_SHORT_VALUE_HORIZON and float(self.w_short_value) == 0:
            raise ValueError(f"short_value_horizon {h} is read only with w_short_value > 0; with w_short_value 0 it "
                             "would be ignored")

    def _validate_sibling(self) -> None:
        w = float(self.w_sibling)
        if not math.isfinite(w) or w < 0:
            raise ValueError(f"w_sibling must be a finite value >= 0, got {self.w_sibling}")
        if w == 0:
            if (self.sibling_dir is not None or int(self.sibling_rows) != 128 or int(self.sibling_chunk_pairs) != 64
                    or self.sibling_loss != "diff" or self.sibling_unit != "pairs" or self.sibling_order_margin is not None
                    or self.sibling_order_min_dq is not None):
                raise ValueError("sibling_dir / sibling_rows / sibling_chunk_pairs / sibling_loss / sibling_order_* "
                                 "are read only with w_sibling > 0; with w_sibling 0 they would be ignored")
            return
        if not self.sibling_dir:
            raise ValueError("w_sibling > 0 needs sibling_dir (the materialised pair sidecars, "
                             "scripts/simple_rl_sibling_pairs.py)")
        if not 1 <= int(self.sibling_rows) <= int(self.batch_size):
            raise ValueError(f"sibling_rows must be in [1, batch_size {self.batch_size}], got {self.sibling_rows}")
        if int(self.sibling_chunk_pairs) < 1:
            raise ValueError(f"sibling_chunk_pairs must be >= 1, got {self.sibling_chunk_pairs}")
        if self.sibling_unit not in ("pairs", "roots"):
            raise ValueError(f"sibling_unit must be 'pairs' or 'roots', got {self.sibling_unit!r}")
        if self.sibling_unit == "roots" and self.sibling_loss != "order":
            raise ValueError("sibling_unit 'roots' trains the order form only (sibling_loss 'order')")
        if self.sibling_loss not in ("diff", "order"):
            raise ValueError(f"sibling_loss must be 'diff' or 'order', got {self.sibling_loss!r}")
        if self.sibling_loss == "order":
            m, t = self.sibling_order_margin, self.sibling_order_min_dq
            if m is None or not math.isfinite(float(m)) or float(m) < 0:
                raise ValueError(f"sibling_loss 'order' needs a finite sibling_order_margin >= 0, got {m}")
            if t is None or not math.isfinite(float(t)) or float(t) <= 0:
                raise ValueError(f"sibling_loss 'order' needs a finite sibling_order_min_dq > 0, got {t}")
        elif self.sibling_order_margin is not None or self.sibling_order_min_dq is not None:
            raise ValueError("sibling_order_margin / sibling_order_min_dq are read only with sibling_loss 'order'; "
                             "with 'diff' they would be ignored")
        if int(self.accum_steps) != 1:
            # Same reason as the KL anchor: the term is a per-micro-batch mean
            # added through the Trainer's penalty hook.
            raise ValueError("w_sibling > 0 with accum_steps > 1 is refused: the sibling term is a per-micro-batch "
                             "mean on the penalty hook, so under accumulation it is not the effective batch's")
        if self.sample_with_replacement:
            raise ValueError("w_sibling > 0 needs the exact-once schedule: the term reads the rows the scheduled "
                             "sampler served for each batch, which sample_with_replacement does not record")

    def realised_grad_clip(self) -> str:
        return "none" if self.grad_clip is None else str(self.grad_clip)

    def own_rows_per_batch(self) -> int:
        """Self-play rows in a full exact-once batch (the rest is the SL share)."""
        return self.batch_size - _sl_rows_per_batch(self.batch_size, self.sl_mix_frac)

    def uses_survivor_value(self) -> bool:
        return (float(self.w_wdl) > 0 and self.search_wdl_frac() > 0
                and self.value_search_source == "survivor_q")


def search_value_wdl(q: np.ndarray, draw: np.ndarray) -> np.ndarray:
    """A WDL target from a scalar search value ``q`` (side to move, [-1, 1]).

    ``draw`` is the draw probability to keep (the raw net's root draw, or 0).
    It is clipped to ``1 - |q|`` so W and L stay non-negative, then
    ``W = (1 - d + q) / 2`` and ``L = (1 - d - q) / 2``: W - L == q exactly
    and W + D + L == 1.
    """
    q = np.clip(np.asarray(q, dtype=np.float64), -1.0, 1.0)
    d = np.minimum(np.clip(np.asarray(draw, dtype=np.float64), 0.0, 1.0), 1.0 - np.abs(q))
    return np.stack([(1.0 - d + q) / 2.0, d, (1.0 - d - q) / 2.0], axis=-1)


def proven_draw_rows(
    search_wdl: Any, has_search_wdl: Any, n: int,
    survivor_q: Any = None, has_survivor_q: Any = None,
) -> np.ndarray:
    """Rows whose collect PROVED the search value a draw (#1777).

    Since #1777 the recorder stores such a row's search WDL as exactly
    (0, 1, 0) (a repetition, a tablebase draw, a stalemate child, a
    solved-draw root). That triple is the proof's only carrier in the row,
    and float16 holds 0 and 1 exactly. Nothing else is inferred: a pool
    collected before the fix stored those rows as the net's draw guess with
    W == L, and W == L is NOT a proof -- float16 rounds near-zero search values
    to equal channels, and an averaged zero is not a solved draw -- so such
    rows keep their encoding (the PR body and docs say how a reader can
    estimate them).

    The triple is a proof only where the row's survivor statistics agree: a
    real proven draw either carries a survivor Q of exactly 0 (the solved
    child's Q is overridden to 0) or none at all (the exact-shortcut paths
    withdraw them). A ``net_raw`` row whose net put float32 draw mass exactly
    1.0 on the root also stores (0, 1, 0) -- its confidence clamp zeroes q --
    whatever the search found; a nonzero survivor Q exposes it.
    """
    if search_wdl is None:
        return np.zeros(n, dtype=bool)
    w = np.asarray(search_wdl)
    has = np.asarray(has_search_wdl if has_search_wdl is not None else np.zeros(n), dtype=bool)
    triple = has & (w[:, 0] == 0) & (w[:, 1] == 1) & (w[:, 2] == 0)
    if survivor_q is None:
        return triple
    hsq = np.asarray(has_survivor_q if has_survivor_q is not None else np.zeros(n), dtype=bool)
    sq = np.asarray(survivor_q, dtype=np.float64)
    return triple & (~hsq | (sq == 0.0))


PRIOR_MIX_CHUNK_ROWS = 8192


def prepare_targets(rows: dict[str, np.ndarray], settings: TrainSettings,
                    reference_prior: Any = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Rewrite ``search_wdl`` / ``policy_target`` per the value and prior-mix
    settings, then drop everything the loss does not read.

    Rows lacking what a transform needs keep their stored field; the counts
    are returned so the fallback share is on the record, not silent.
    ``reference_prior(x, legal_mask) -> probs`` supplies the reference prior.
    """
    out = dict(rows)
    n = int(out["x"].shape[0])
    info: dict[str, Any] = {"rows": n}
    if settings.uses_survivor_value() and n:
        has = np.asarray(out.get("has_root_survivor_q", np.zeros(n)), dtype=bool)
        q = np.asarray(out.get("root_survivor_q", np.zeros(n)), dtype=np.float64)
        has &= np.isfinite(q)
        if settings.value_draw_source == "net":
            has &= np.asarray(out.get("has_root_net_wdl", np.zeros(n)), dtype=bool)
            draw = np.asarray(out.get("root_net_wdl", np.zeros((n, 3))), dtype=np.float64)[:, 1]
        else:
            draw = np.zeros(n)
        wdl = np.asarray(out["search_wdl"], dtype=np.float32).copy() if "search_wdl" in out else np.zeros((n, 3), np.float32)
        # A proven draw keeps the collect's (0, 1, 0): rebuilt from q = 0 and
        # the net's draw guess it would become a W/L split again (#1777).
        proven = proven_draw_rows(out.get("search_wdl"), out.get("has_search_wdl"), n,
                                  out.get("root_survivor_q"), out.get("has_root_survivor_q"))
        wdl[has & ~proven] = search_value_wdl(q[has & ~proven], draw[has & ~proven]).astype(np.float32)
        flag = np.asarray(out.get("has_search_wdl", np.zeros(n)), dtype=np.uint8).copy()
        flag[has] = 1
        out["search_wdl"], out["has_search_wdl"] = wdl, flag
        info["value_from_survivor_q"] = int((has & ~proven).sum())
        info["value_proven_draw_kept"] = int(proven.sum())
        info["value_fallback_stored_search_wdl"] = int((~has & (flag > 0)).sum())
        info["value_without_search_target"] = int((flag == 0).sum())
    lam = float(settings.policy_prior_mix)
    if lam < 1.0 and n:
        policy = np.asarray(out.get("has_policy", np.ones(n)), dtype=bool)
        if settings.prior_mix_source == "actor":
            ok = policy & np.asarray(out.get("has_root_log_prior", np.zeros(n)), dtype=bool)
        else:
            if reference_prior is None:
                raise ValueError("prior_mix_source=reference needs a reference checkpoint")
            ok = policy
        target = np.asarray(out["policy_target"], dtype=np.float32).copy()
        # Row-local float64 work in bounded row chunks (identical per row), so the
        # temporaries never span the whole window (~15 KB/row each at 1858 moves).
        rows_ok = np.flatnonzero(ok)
        for start in range(0, rows_ok.size, PRIOR_MIX_CHUNK_ROWS):
            idx = rows_ok[start:start + PRIOR_MIX_CHUNK_ROWS]
            if settings.prior_mix_source == "actor":
                support = np.asarray(out["root_child_visits"][idx]) >= 0
                logp = np.where(support, np.asarray(out["root_log_prior"][idx], dtype=np.float64), -np.inf)
                logp -= logp.max(axis=1, keepdims=True)
                prior = np.where(support, np.exp(logp), 0.0)
            else:
                assert reference_prior is not None
                legal = np.asarray(out["legal_mask"][idx]) > 0
                prior = np.asarray(reference_prior(np.asarray(out["x"][idx]), legal), dtype=np.float64)
            prior /= np.maximum(prior.sum(axis=1, keepdims=True), 1e-30)
            t = target[idx].astype(np.float64)
            t /= np.maximum(t.sum(axis=1, keepdims=True), 1e-30)
            target[idx] = (lam * t + (1.0 - lam) * prior).astype(np.float32)
        out["policy_target"] = target
        info["prior_mixed_rows"] = int(ok.sum())
        info["prior_mix_skipped_policy_rows"] = int((policy & ~ok).sum())
    for k in TARGET_SOURCE_KEYS:
        out.pop(k, None)
    return out, info


def _select(arrays: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    return {k: (v if str(k).startswith("_") else np.asarray(v)[mask]) for k, v in arrays.items()}


def phase_generations(generation: int, settings: TrainSettings) -> list[int]:
    """The generations whose rows this phase presents."""
    if settings.sample_with_replacement:
        k = int(settings.window) if settings.window is not None else 4
        return list(range(max(1, generation - k + 1), generation + 1))
    return list(range(max(1, generation - int(settings.presentations) + 1), generation + 1))


def capped_collects(run_dir: Path, generations: list[int]) -> dict[int, dict[str, Any]]:
    """The sealed collects among ``generations`` whose evaluator cap could absorb leaves."""
    from chess_anti_engine.simple_rl.collect import capped_collect_record

    out: dict[int, dict[str, Any]] = {}
    for g in generations:
        path = Path(run_dir) / f"gen_{g:04d}" / "collect" / "manifest.json"
        if path.is_file():
            rec = capped_collect_record(json.loads(path.read_text()))
            if rec is not None:
                out[g] = rec
    return out


def lineage_capped_collects(run_dir: Path, generation: int) -> dict[int, dict[str, Any]]:
    """Capped collects anywhere in the lineage a phase-``generation`` model descends from.

    Every collected generation 1..generation is trained on by some phase of the
    run (at least its own), so the model trained at ``generation`` inherits all
    of them, whatever this phase's window is. Read from the collect manifests,
    so it does not depend on earlier phases having recorded a taint field.
    """
    return capped_collects(run_dir, list(range(1, int(generation) + 1)))


def refuse_capped_collects(capped: dict[int, dict[str, Any]], settings: TrainSettings) -> None:
    if capped and not settings.allow_capped_collect_rows:
        raise ValueError(
            f"generation(s) {sorted(capped)} were collected at an evaluator cap below the leaves one search rep "
            f"requests ({json.dumps({str(k): v for k, v in capped.items()})}): those searches backed starved leaves "
            "with the root's Q instead of evaluating them, so their targets are corrupt. Re-collect them, or pass "
            "--allow-capped-collect-rows to train on them anyway (recorded as trained_on_capped_rows)")


def verify_window_shards(run_dir: Path, generation: int, settings: TrainSettings, *,
                         verified: Container[int] = ()) -> None:
    """Verify the actual row stores and game-id sidecars that this phase will read. ``verified``: generations whose
    rows are already in memory and were checked against the digest the manifest names (``read_ahead``)."""
    from chess_anti_engine.simple_rl.common import COLLECT_REFERENCE, sha256_tree
    from chess_anti_engine.simple_rl.lineage import verify_stage

    for g in phase_generations(generation, settings):
        if g in verified:
            continue
        collect = Path(run_dir) / f"gen_{g:04d}" / "collect"
        manifest = read_manifest(collect)
        if manifest is None:
            raise ValueError(f"generation {g} collect is not sealed; refusing to train on its rows")
        if manifest.get(COLLECT_REFERENCE):
            verify_stage(run_dir, g, "collect")  # individual source files and membership
            continue
        # Pre-seal row stores may have only a completion marker. Never let
        # a missing digest in an actual stage manifest bypass verification.
        if "outputs" not in manifest and "stage" not in manifest:
            continue
        shards = collect / "shards"
        expected = manifest.get("outputs", {}).get("shards", {}).get("sha256")
        if not expected or not shards.is_dir() or sha256_tree(shards) != expected:
            raise ValueError(f"{shards} does not match the sealed collect; restore the shards or redo the collect")


class OlderInputs(Protocol):
    """What a learn step takes from ``read_ahead.ReadAhead`` (which imports this module)."""

    def check(self, run_dir: Path, generation: int, settings: TrainSettings) -> None: ...
    def take_rows(self) -> dict[int, dict[Path, LoadedShard]]: ...
    def presentation_counts(self) -> tuple[dict[int, np.ndarray], int]: ...
    def histograms(self, presented: set[int]) -> dict[int, dict[str, Any]]: ...
    def report(self) -> str: ...


def window_keys(settings: TrainSettings) -> tuple[str, ...]:
    """The row fields the loss and THIS target configuration read."""
    return (*TRAIN_KEYS, *aux_train_keys(settings), *target_source_keys(settings))


def load_window(run_dir: Path, generation: int, settings: TrainSettings, *,
                replay_samples: TrainedRows | None = None, ahead: OlderInputs | None = None) -> tuple[
        dict[str, np.ndarray], dict[str, np.ndarray], list[int], np.ndarray]:
    """(train rows, held-out rows of the newest generation, gens, row ids).

    Row ids are ``(generation, row index within that generation's collect
    rows in load order)``, the key of the presentation ledger.
    """
    read = {} if ahead is None else ahead.take_rows()
    verify_window_shards(run_dir, generation, settings, verified=read)
    gens = phase_generations(generation, settings)
    loaded: dict[Path, LoadedShard] = {}
    train_group: list[tuple[Path, np.ndarray | None]] = []
    holdout_group: list[tuple[Path, np.ndarray | None]] = []
    ids: list[np.ndarray] = []
    sample_groups = []
    sample_indices: list[np.ndarray] = []
    for g in gens:
        in_memory = read.pop(g, {})
        loaded.update(in_memory)  # the only reference kept: gather_rows drops each shard once it is copied
        shards = list(in_memory) or generation_shards(Path(run_dir) / f"gen_{g:04d}" / "collect")
        held = [holdout_mask(loaded[s].meta if s in loaded else shard_row_meta(s), settings.holdout_frac)
                for s in shards]
        train_group += [(s, ~h) for s, h in zip(shards, held, strict=True)]
        rows = np.flatnonzero(~np.concatenate(held))
        ids.append(np.stack([np.full(rows.size, g, dtype=np.int64), rows.astype(np.int64)], axis=1))
        if g == generation:
            holdout_group = [(s, h) for s, h in zip(shards, held, strict=True)]
        if replay_samples is not None:
            group, pick = trained_group(shards, held, generation=generation, source=g, seed=settings.seed)
            sample_groups.append(group)
            sample_indices.append(pick)
    in_memory = {}
    # Only the keys the loss and THIS target configuration read are loaded, into
    # preallocated arrays (collect.gather_rows): the train rows and the held-out
    # rows are filled from each shard in one pass, never via a full extra copy.
    # Replay alone also takes independent copies of the sampled source rows, before any target
    # transformation. Separate groups preserve per-source dtypes and missing-field defaults.
    groups = [train_group, holdout_group, *sample_groups]
    gathered: dict[str, Any] = {}
    train, holdout, *samples = gather_rows(groups, keys=window_keys(settings), loaded=loaded,
                                           pack=[bool(settings.pack_window)] + [False] * (len(groups) - 1),
                                           timing=gathered)
    # The log only (what gather_rows realised): nothing recorded depends on the thread count.
    print(f"[simple_rl] generation {generation}: window rows: {gathered['shards']} shards "
          f"({gathered['read_ahead']} read ahead) copied on {gathered['threads']} thread(s) in "
          f"{gathered['seconds']:.1f} s", flush=True)
    if replay_samples is not None:
        for g, pick, arrays in zip(gens, sample_indices, samples, strict=True):
            replay_samples[g] = (pick, {k: v for k, v in arrays.items() if k not in TARGET_SOURCE_KEYS})
    return train, holdout, gens, np.concatenate(ids, axis=0)


def target_source_keys(settings: TrainSettings) -> tuple[str, ...]:
    """The subset of TARGET_SOURCE_KEYS ``prepare_targets`` reads under ``settings``
    (all of them are dropped before a row reaches the sampler)."""
    keys: list[str] = []
    if settings.uses_survivor_value():
        keys += ["root_survivor_q", "has_root_survivor_q"]
        if settings.value_draw_source == "net":
            keys += ["root_net_wdl", "has_root_net_wdl"]
    if (float(settings.policy_prior_mix) < 1.0 and settings.prior_mix_source == "actor") \
            or float(settings.policy_surprise_mix) > 0:
        keys += list(SURPRISE_SOURCE_KEYS)
    assert set(keys) <= set(TARGET_SOURCE_KEYS)
    return tuple(keys)


def aux_train_keys(settings: TrainSettings) -> tuple[str, ...]:
    """The stored auxiliary-target row fields the configured loss reads: those of each non-zero auxiliary weight,
    none at the default (so the default phase loads, serves and moves to the device exactly what it always did)."""
    return tuple(k for name in settings.aux_weights() for k in AUX_TARGET_KEYS[name])


def _row_masks(rows: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(network-turn rows, main-policy-term rows = network turn and has_policy), as compute_loss masks them."""
    n = int(rows["x"].shape[0])
    net = np.asarray(rows.get("is_network_turn", np.ones(n)), dtype=bool)
    return net, net & np.asarray(rows.get("has_policy", np.ones(n)), dtype=bool)


def soft_policy_target(target: np.ndarray, temperature: float) -> np.ndarray:
    """Rows of ``target`` at temperature T: normalised, raised to 1/T and renormalised (float64).

    The arithmetic of ``selfplay.temperature.apply_policy_temperature``, which finalize applies to the same
    distribution it stores as ``policy_target`` to make the stored ``policy_soft_target``, branch for branch: a row
    whose powers underflow (a small positive T) is re-powered relative to its largest entry, so its maximum keeps
    unit mass before the renormalisation instead of the whole row vanishing. Zeros (illegal moves) stay zero and an
    all-zero row stays all-zero (``derive_soft_targets`` refuses one on a policy row)."""
    p = np.maximum(np.asarray(target, dtype=np.float64), 0.0)
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-300)
    if float(temperature) != 1.0:
        inv = 1.0 / float(temperature)
        powered = np.power(p, inv)
        under = powered.sum(axis=1) < np.finfo(np.float64).tiny
        if under.any():
            largest = p[under].max(axis=1, keepdims=True)
            powered[under] = np.power(p[under] / np.where(largest > 0, largest, 1.0), inv)
        p = powered / np.maximum(powered.sum(axis=1, keepdims=True), 1e-300)
    return p


def derive_soft_targets(rows: dict[str, np.ndarray], temperature: float) -> dict[str, Any]:
    """Attach ``policy_soft_target`` / ``has_policy_soft`` to ``rows``, derived from the STORED main target.

    Collection stores a soft target at its own fixed temperature (2.0); the learn step derives its own instead, so
    the temperature is a train setting, collection is identical with and without the lever, and rows sealed at any
    revision work. The source is the stored float16 ``policy_target`` (collection tempers the float32 one before
    storing both), so at T = 2 the derived row equals the stored soft field up to float16 rounding
    (tests/test_simple_rl_aux_surprise.py). ``has_policy_soft`` is ``has_policy``: with the loss's network-turn
    mask the soft term's rows are exactly the main policy term's. Must run before ``prepare_targets`` rewrites
    ``policy_target`` (the prior mix). Refused: a has_policy row whose derived target has no mass (an all-zero or
    non-finite stored target) -- it would count as a soft row and train nothing."""
    n = int(rows["x"].shape[0])
    has = np.asarray(rows.get("has_policy", np.ones(n)), dtype=bool)
    width = int(rows["policy_target"].shape[1])
    soft = np.zeros((n, width), dtype=np.float16)
    idx = np.flatnonzero(has)
    for start in range(0, idx.size, LEVER_CHUNK_ROWS):
        i = idx[start:start + LEVER_CHUNK_ROWS]
        soft[i] = soft_policy_target(np.asarray(rows["policy_target"][i]), temperature).astype(np.float16)
        mass = soft[i].astype(np.float64).sum(axis=1)
        if not (np.isfinite(mass) & (mass > 0)).all():
            raise ValueError(f"w_soft: the soft target derived at temperature {temperature} sums to 0 (or is not "
                             f"finite) on {int((~(np.isfinite(mass) & (mass > 0))).sum())} rows that carry a main "
                             "policy target; the term would train nothing on them")
    rows["policy_soft_target"], rows["has_policy_soft"] = soft, has.astype(np.uint8)
    net, policy = _row_masks(rows)
    return {"temperature": float(temperature), "source": "stored policy_target ** (1 / T), renormalised",
            "rows": int((net & has).sum()), "main_policy_rows": int(policy.sum())}


def check_aux_targets(rows: dict[str, np.ndarray], row_ids: np.ndarray, settings: TrainSettings) -> dict[str, Any] | None:
    """Refuse a non-zero auxiliary weight whose target the phase's rows do not carry; the coverage record otherwise.

    Per collected generation of the window (a generation of older shards beside a newer one must not train nothing
    unnoticed). Soft: derived for every has_policy row, so its rows are the main policy term's by construction
    (counted). Future: the stored fields must exist, at least one row of the generation must carry the target, and
    every such row must be a main-policy row (collection writes it only there). Moves-left: the stored field must
    exist on every network-turn row. None with every auxiliary weight 0."""
    aux = settings.aux_weights()
    if not aux:
        return None
    for name in aux:
        missing = [k for k in AUX_TARGET_KEYS[name] if k not in rows]
        if missing:
            raise ValueError(f"{name} {aux[name]} > 0, but the phase's rows carry no {missing}: these shards were "
                             "written without the target, so the term would train nothing. Use rows that store it, "
                             f"or {name} 0")
    net, policy = _row_masks(rows)
    out: dict[str, Any] = {}
    for g in np.unique(row_ids[:, 0]):
        sel = row_ids[:, 0] == g
        rec: dict[str, Any] = {"network_turn_rows": int((net & sel).sum()), "policy_rows": int((policy & sel).sum())}
        if "w_soft" in aux:
            rec["soft_rows"] = int((net & sel & np.asarray(rows["has_policy_soft"], dtype=bool)).sum())
            if rec["soft_rows"] != rec["policy_rows"]:
                raise RuntimeError(f"generation {int(g)}: {rec['soft_rows']} soft-target rows, {rec['policy_rows']} "
                                   "main-policy rows; the derived soft target must cover exactly the policy rows")
        if "w_future" in aux:
            fut = net & sel & np.asarray(rows["has_future"], dtype=bool)
            rec["future_rows"] = int(fut.sum())
            rec["future_rows_with_legal_mask"] = int((fut & np.asarray(rows["has_future_legal_mask"], dtype=bool)).sum())
            if not rec["future_rows"]:
                raise ValueError(f"w_future {aux['w_future']} > 0, but no row of generation {int(g)} carries a "
                                 "future-policy target: the term would train nothing on it")
            if (fut & ~policy).any():
                raise ValueError(f"generation {int(g)}: {int((fut & ~policy).sum())} rows carry a future-policy "
                                 "target without a main policy target; refusing to train the term on them")
        if "w_moves_left" in aux:
            ml = net & sel & np.asarray(rows["has_moves_left"], dtype=bool)
            rec["moves_left_rows"] = int(ml.sum())
            if rec["moves_left_rows"] != rec["network_turn_rows"]:
                raise ValueError(f"w_moves_left {aux['w_moves_left']} > 0, but "
                                 f"{rec['network_turn_rows'] - rec['moves_left_rows']} network-turn rows of generation "
                                 f"{int(g)} carry no moves-left target")
        if "w_short_value" in aux:
            # Counted, not required of every generation: the first phase of a line forked from a parent whose
            # collects stored no target presents the parent's last generation beside its own (presentations 2).
            # select_short_value_target refuses a phase whose NEWEST generation carries none.
            rec["short_value_rows"] = int((net & sel & np.asarray(rows[SHORT_VALUE_FLAG], dtype=bool)).sum())
        out[str(int(g))] = rec
    return out


def select_short_value_target(rows: dict[str, np.ndarray], row_ids: np.ndarray, horizon: int) -> dict[str, Any]:
    """Replace the stored ``short_value_target`` (rows, registered horizons, 3) by the ONE trained horizon's
    (rows, 3) target under ``SHORT_VALUE_BATCH_KEY``, and return the phase's record of it.

    The stored field holds a slot per registered horizon; a slot the collect did not build is all zero. So the
    rows themselves say whether they carry the asked horizon, whatever the collect's manifest says. Refused: a
    flagged network-turn row whose slot for ``horizon`` is not a distribution (non-finite, negative, or a sum off 1
    by more than float16 storage explains -- which is what a row collected without that horizon shows: sum 0), a
    non-finite value anywhere in the field (``0 * nan`` would reach the loss through an unflagged row), and a phase
    whose newest generation has no row with the target. Rows without the flag keep an all-zero target and flag 0:
    compute_loss masks them out of the term (counted per generation as ``rows_without_target``).

    Recorded per collected generation: the rows with and without the target, the mean target entropy (nats) and
    the mean target, of the network-turn rows that carry it."""
    slot, h = horizon_slot_and_value(horizon)
    stored = np.asarray(rows[SHORT_VALUE_FIELD])
    n = int(rows["x"].shape[0])
    if stored.shape != (n, len(SHORT_VALUE_HORIZONS), 3):
        raise ValueError(f"w_short_value: the stored {SHORT_VALUE_FIELD} has shape {stored.shape}, expected "
                         f"{(n, len(SHORT_VALUE_HORIZONS), 3)} (one slot per registered horizon "
                         f"{list(SHORT_VALUE_HORIZONS)})")
    if not np.isfinite(stored).all():
        raise ValueError(f"w_short_value: the stored {SHORT_VALUE_FIELD} has "
                         f"{int((~np.isfinite(stored)).any(axis=(1, 2)).sum())} rows with a non-finite value")
    net, _policy = _row_masks(rows)
    flag = np.asarray(rows[SHORT_VALUE_FLAG], dtype=bool)
    target = np.ascontiguousarray(stored[:, slot, :], dtype=np.float32)
    used = net & flag
    mass = target.astype(np.float64).sum(axis=1)
    bad = used & ((target < 0).any(axis=1) | (np.abs(mass - 1.0) > SHORT_VALUE_SUM_TOLERANCE))
    if bad.any():
        empty = int((used & (mass == 0)).sum())
        raise ValueError(f"w_short_value: {int(bad.sum())} rows flagged {SHORT_VALUE_FLAG} do not carry a "
                         f"normalised target for horizon {h} ({empty} of them carry none at all: their collect did "
                         f"not store this horizon). Collect with --short-value-horizons including {h}, or train a "
                         "horizon the rows carry")
    target[~flag] = 0.0
    generations: dict[str, Any] = {}
    newest = int(row_ids[:, 0].max()) if row_ids.size else None
    for g in np.unique(row_ids[:, 0]):
        sel = row_ids[:, 0] == g
        with_target = used & sel
        k = int(with_target.sum())
        if k == 0 and int(g) == newest:
            raise ValueError(f"w_short_value: no row of generation {int(g)}, the phase's newest, carries a "
                             "short-term value target: the term would train nothing on the rows just collected")
        t = target[with_target].astype(np.float64)
        generations[str(int(g))] = {
            "rows_with_target": k, "rows_without_target": int((net & sel).sum()) - k,
            "mean_target_entropy": float(target_entropy(t).mean()) if k else None,
            "mean_target": [float(v) for v in (t / t.sum(axis=1, keepdims=True)).mean(axis=0)] if k else None}
    del rows[SHORT_VALUE_FIELD]
    rows[SHORT_VALUE_BATCH_KEY] = target
    rows[SHORT_VALUE_FLAG] = flag.astype(np.uint8)
    return {"horizon": h, "decay": horizon_decay(h), "slot": slot, "registered_horizons": list(SHORT_VALUE_HORIZONS),
            "head": AUX_HEAD_MODULES["w_short_value"],
            "target": "exponentially weighted average of the game's search root values (W, D, L) from the row's "
                      "ply on, row point of view, the final outcome past the last ply",
            "generations": generations}


def select_heldout_short_value_target(holdout: dict[str, np.ndarray], horizon: int) -> None:
    """The held-out rows' counterpart of ``select_short_value_target``: the stored per-horizon field is replaced by
    the ONE horizon's (rows, 3) target under ``SHORT_VALUE_BATCH_KEY``, which is what makes ``heldout_metrics``
    read the term on them. The held-out rows are never trained on, so nothing is required of their coverage (no
    held-out rows, or none with the target, is a count of 0); a flagged row whose slot is not a distribution is
    refused as on the training rows."""
    slot, h = horizon_slot_and_value(horizon)
    n = int(holdout["x"].shape[0])
    if n == 0 or SHORT_VALUE_FIELD not in holdout:
        holdout.pop(SHORT_VALUE_FIELD, None)
        holdout[SHORT_VALUE_BATCH_KEY] = np.zeros((n, 3), dtype=np.float32)
        holdout[SHORT_VALUE_FLAG] = np.zeros(n, dtype=np.uint8)
        return
    stored = np.asarray(holdout[SHORT_VALUE_FIELD])
    if stored.shape != (n, len(SHORT_VALUE_HORIZONS), 3) or not np.isfinite(stored).all():
        raise ValueError(f"w_short_value: the held-out rows' stored {SHORT_VALUE_FIELD} has shape {stored.shape} "
                         f"(expected {(n, len(SHORT_VALUE_HORIZONS), 3)}) or a non-finite value")
    net, _policy = _row_masks(holdout)
    flag = np.asarray(holdout[SHORT_VALUE_FLAG], dtype=bool)
    target = np.ascontiguousarray(stored[:, slot, :], dtype=np.float32)
    mass = target.astype(np.float64).sum(axis=1)
    bad = net & flag & ((target < 0).any(axis=1) | (np.abs(mass - 1.0) > SHORT_VALUE_SUM_TOLERANCE))
    if bad.any():
        raise ValueError(f"w_short_value: {int(bad.sum())} held-out rows flagged {SHORT_VALUE_FLAG} do not carry a "
                         f"normalised target for horizon {h}")
    target[~flag] = 0.0
    del holdout[SHORT_VALUE_FIELD]
    holdout[SHORT_VALUE_BATCH_KEY] = target
    holdout[SHORT_VALUE_FLAG] = flag.astype(np.uint8)


def short_value_heldout(model: Any, rows: dict[str, np.ndarray], device: str, batch: int = 256) -> dict[str, Any]:
    """The short-term value head on held-out rows: over the network-turn rows that carry the target
    (``short_value_rows``), the mean soft-label cross-entropy of the ``sf_eval`` logits to the selected horizon's
    target (``short_value_ce``, nats, the target renormalised to sum 1) and the mean entropy of that target
    (``short_value_target_entropy``): the floor of the CE, so CE minus entropy is the mean KL(target || head).
    ``None`` for both with no such row. Eval mode, no gradient; its own forward (the policy / value reading's
    forward is untouched)."""
    import torch

    net, _policy = _row_masks(rows)
    used = net & np.asarray(rows[SHORT_VALUE_FLAG], dtype=bool)
    k = int(used.sum())
    if k == 0:
        return {"short_value_rows": 0, "short_value_ce": None, "short_value_target_entropy": None}
    idx = np.flatnonzero(used)
    logits = []
    model.eval()
    with torch.no_grad():
        for i in range(0, k, batch):
            out = model(torch.from_numpy(np.ascontiguousarray(take(rows["x"], idx[i:i + batch]))).float().to(device))
            if "sf_eval" not in out:
                raise ValueError("w_short_value: the model's forward has no sf_eval output to read on held-out rows")
            logits.append(out["sf_eval"].float().cpu().numpy())
    z = np.concatenate(logits).astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    target = np.asarray(rows[SHORT_VALUE_BATCH_KEY], dtype=np.float64)[idx]
    target = target / target.sum(axis=1, keepdims=True)
    return {"short_value_rows": k, "short_value_ce": float(-(target * logp).sum(axis=1).mean()),
            "short_value_target_entropy": float(target_entropy(target).mean())}


def short_value_loss_on_rows(trainer: Any, rows: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, Any]:
    """The short-term value term on rows ``idx`` as the model stands, exactly as ``compute_loss`` reduces it
    (before the weight ``w``: the mean soft CE over the flagged rows, times the per-row value weight where one is
    attached): one unmirrored eval-mode forward under ``no_grad`` through the trainer's own batch pipeline and
    ``compute_loss`` with its own loss kwargs. Observation only: no gradient, no optimizer, no random draw; the
    model's mode is restored. ``rows`` counts the flagged network-turn rows the mean is over."""
    import torch

    from chess_anti_engine.train.losses import compute_loss

    arrs = {k: (v if str(k).startswith("_") else take(v, idx)) for k, v in rows.items()}
    batch = trainer._host_batch_to_tensors(
        trainer._prepare_host_arrays(arrs, rng=np.random.default_rng(0), mirror_prob=0.0))
    if SHORT_VALUE_BATCH_KEY not in batch:
        raise RuntimeError("w_short_value: the short-term value target did not reach the batch")
    model = trainer.model
    was_training = bool(model.training)
    model.eval()
    try:
        with torch.no_grad(), trainer._amp_context():
            losses = compute_loss(model(batch["x"]), batch, **trainer._loss_kwargs)
    finally:
        model.train(was_training)
    flagged = batch[SHORT_VALUE_FLAG].double()
    if "is_network_turn" in batch:
        flagged = flagged * batch["is_network_turn"].double()
    return {"loss": float(losses["sf_eval_ce"].detach().float()), "rows": int(flagged.sum())}


def policy_target_prior_kl(rows: dict[str, np.ndarray], idx: np.ndarray) -> np.ndarray:
    """KL(stored policy target || stored root prior) of rows ``idx``, in nats (float64).

    The prior is the search's own root prior, ``root_log_prior`` renormalised over the searched support
    (``root_child_visits >= 0``: the root's legal moves), i.e. the distribution the stored improved-policy target
    was built from; the target is the stored ``policy_target``, renormalised (float16 storage). This is NOT the
    stored ``priority_policy_kl``, which is the reverse direction, KL(raw net prior || target)
    (mcts/_mcts_tree.c batch_process_ply). Refused: a row with an empty support, target mass on a move outside
    it, or a non-finite result."""
    out = np.zeros(int(idx.size), dtype=np.float64)
    for start in range(0, int(idx.size), LEVER_CHUNK_ROWS):
        i = idx[start:start + LEVER_CHUNK_ROWS]
        support = np.asarray(rows["root_child_visits"][i]) >= 0
        if not support.any(axis=1).all():
            raise ValueError("policy_surprise_mix: a row flagged has_root_log_prior has no searched root support")
        logp = np.where(support, np.asarray(rows["root_log_prior"][i], dtype=np.float64), -np.inf)
        logp -= logp.max(axis=1, keepdims=True)
        logp -= np.log(np.exp(logp).sum(axis=1, keepdims=True))
        t = np.maximum(np.asarray(rows["policy_target"][i], dtype=np.float64), 0.0)
        if ((t > 0) & ~support).any():
            raise ValueError("policy_surprise_mix: a stored policy target has mass on a move outside the stored "
                             "root support, so KL(target || prior) is undefined for it")
        t /= np.maximum(t.sum(axis=1, keepdims=True), 1e-300)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(t > 0, t * (np.log(np.where(t > 0, t, 1.0)) - np.where(t > 0, logp, 0.0)), 0.0)
        out[start:start + int(i.size)] = terms.sum(axis=1)
    # Below the floor a KL is rounding (float32 prior, float16 target), not surprise: exactly 0, so a generation
    # whose targets equal their priors reads as mean KL 0 (every weight 1) instead of a ratio of rounding errors.
    out[out < SURPRISE_KL_FLOOR] = 0.0
    if not np.isfinite(out).all():
        raise ValueError("policy_surprise_mix: KL(target || prior) is not finite on "
                         f"{int((~np.isfinite(out)).sum())} rows (a target move with zero stored prior)")
    return out


def _distribution(values: np.ndarray) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()),
            "p50": float(np.percentile(v, 50)), "p99": float(np.percentile(v, 99))}


def policy_surprise_weights(rows: dict[str, np.ndarray], row_ids: np.ndarray, mix: float,
                            cap: float = 0.0) -> tuple[np.ndarray, dict[str, Any]]:
    """(per-row weight of the MAIN policy term, the record) for the phase's train rows (row ids as load_window).

    ``w_i = (1 - mix) + mix * KL_i / mean KL`` with ``KL_i`` from ``policy_target_prior_kl`` and the mean taken
    over the trainable (not held-out) main-policy rows of row i's own COLLECTED generation that carry the stored
    prior. So the weights of each generation have mean 1, and a row's weight is a pure function of its
    generation's stored rows, the run's holdout split and ``mix``: the same in both of its presentations, in
    whichever window it is read, in any batch order and on a resume (it is computed at load, before the batch
    plan, never from a batch). compute_loss multiplies the row's main policy CE by it and still divides by the
    batch's policy-row count, so over a generation the term is the weighted mean and w_policy keeps its meaning.

    Weight exactly 1 (neutral, and outside the mean): rows without a main policy target, and policy rows whose
    collect stored no root statistics (a solved root, a record resumed from a killed collect) -- counted as
    ``policy_rows_without_prior``. A generation whose mean KL is 0 gets weight 1 on every row (``all_one``); a row
    with KL 0 gets ``1 - mix``. Refused: rows without the stored fields at all, and a generation none of whose
    policy rows carries the prior (shards written before root statistics were recorded).

    One-hot targets: a row whose stored target is a single move (collection's strict tablebase route replaces the
    search target by a one-hot on the tablebase move and keeps the search's root statistics) has
    ``KL = -log prior(that move)``, so its weight is ``(1 - mix) + mix * -log prior(move) / mean KL``: the prior's
    surprise at the tablebase move, not a search-target KL, and up to about 27.6 nats over the mean (the stored
    prior's 1e-12 floor). They are weighted like any other row and counted (``one_hot``).

    ``cap`` (0 = off): weights above it are set to it and NOT renormalised, so ``weight_mean_policy_rows`` of a
    capped generation is below 1; ``weight_uncapped_max`` and ``capped_rows`` say what the cap removed."""
    missing = [k for k in (*SURPRISE_SOURCE_KEYS, "policy_target") if k not in rows]
    if missing:
        raise ValueError(f"policy_surprise_mix {mix} > 0, but the phase's rows carry no {missing}: these shards "
                         "were written without root statistics, so there is no stored prior to weight by")
    n = int(rows["x"].shape[0])
    _net, policy = _row_masks(rows)
    usable = policy & np.asarray(rows["has_root_log_prior"], dtype=bool)
    idx = np.flatnonzero(usable)
    kl = np.zeros(n, dtype=np.float64)
    kl[idx] = policy_target_prior_kl(rows, idx)
    one_hot = np.zeros(n, dtype=bool)
    for start in range(0, int(idx.size), LEVER_CHUNK_ROWS):
        i = idx[start:start + LEVER_CHUNK_ROWS]
        one_hot[i] = (np.asarray(rows["policy_target"][i]) > 0).sum(axis=1) == 1
    weight = np.ones(n, dtype=np.float32)
    record: dict[str, Any] = {"mix": float(mix), "direction": SURPRISE_DIRECTION,
                              "mean_over": "trainable main-policy rows of the row's collected generation",
                              **({"cap": float(cap)} if float(cap) != 0.0 else {}),
                              "generations": {}}
    for g in np.unique(row_ids[:, 0]):
        in_g = row_ids[:, 0] == g
        sel = usable & in_g
        k = int(sel.sum())
        if k == 0:
            raise ValueError(f"policy_surprise_mix {mix} > 0, but no policy row of generation {int(g)} carries the "
                             "stored root prior (has_root_log_prior): there is nothing to weight by")
        mean = float(kl[sel].mean())
        if mean > 0:
            weight[sel] = ((1.0 - float(mix)) + float(mix) * kl[sel] / mean).astype(np.float32)
        capped: dict[str, Any] = {}
        if float(cap) != 0.0:
            capped = {"weight_uncapped_max": float(weight[sel].max()),
                      "capped_rows": int((weight[sel] > float(cap)).sum())}
            weight[sel] = np.minimum(weight[sel], np.float32(cap))
        hot = sel & one_hot
        record["generations"][str(int(g))] = {
            "policy_rows": int((policy & in_g).sum()), "weighted_rows": k,
            "policy_rows_without_prior": int((policy & in_g & ~usable).sum()),
            "mean_kl": mean, "kl": _distribution(kl[sel]), "zero_kl_rows": int((kl[sel] == 0).sum()),
            "all_one": not mean > 0, "weight": _distribution(weight[sel]),
            "weight_max": float(weight[sel].max()),
            # single-move stored targets (tablebase-corrected rows): weight = (1 - mix) + mix * -log prior / mean KL
            "one_hot": {"rows": int(hot.sum()),
                        "weight_mean": float(weight[hot].astype(np.float64).mean()) if hot.any() else None,
                        "weight_max": float(weight[hot].max()) if hot.any() else None},
            **capped,
            # over every main-policy row of the generation, the neutral ones included: what the term's mean sees
            "weight_mean_policy_rows": float(weight[policy & in_g].astype(np.float64).mean())}
    return weight, record


def refuse_missing_aux_heads(model: Any, settings: TrainSettings) -> None:
    """A non-zero auxiliary weight needs its own head: without a ``policy_soft`` / ``policy_future`` output
    compute_loss applies that term to the MAIN policy logits, and without ``moves_left`` it trains nothing."""
    base = getattr(model, "_orig_mod", model)
    for name, w in settings.aux_weights().items():
        if getattr(base, AUX_HEAD_MODULES[name], None) is None:
            raise ValueError(f"{name} {w} > 0, but the model ({type(base).__name__}) has no {AUX_HEAD_MODULES[name]} "
                             "head: the term would train another head or nothing")


def aux_head_norms(model: Any, settings: TrainSettings) -> dict[str, dict[str, Any]]:
    """L2 norm (and size) of each trained auxiliary head's own parameters, read off the live model."""
    base = getattr(model, "_orig_mod", model)
    out: dict[str, dict[str, Any]] = {}
    for name in settings.aux_weights():
        params = list(getattr(base, AUX_HEAD_MODULES[name]).parameters())
        out[AUX_HEAD_MODULES[name]] = {
            "l2": math.sqrt(sum(float(p.detach().double().square().sum()) for p in params)),
            "tensors": len(params), "numel": int(sum(p.numel() for p in params))}
    return out


# The weighted terms the gradient probe reads: name -> (compute_loss key, loss-weight kwarg).
PROBE_TERMS: dict[str, tuple[str, str]] = {
    "policy": ("policy_ce", "w_policy"), "soft_policy": ("soft_policy_ce", "w_soft"),
    "future_policy": ("future_policy_ce", "w_future"), "wdl": ("wdl_ce", "w_wdl"),
    "moves_left": ("moves_left", "w_moves_left"),
    # the sf_eval term, which the simple loop trains only on the short-term value target (w_short_value)
    "short_value": ("sf_eval_ce", "w_sf_eval")}


def trunk_gradient_shares(trainer: Any, rows: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, Any]:
    """Each weighted loss term's gradient norm on the parameters EVERY active term reaches, on rows ``idx``.

    One forward through the trainer's own batch pipeline (unmirrored) and ``compute_loss`` with the trainer's own
    loss kwargs, then one ``torch.autograd.grad`` of ``weight * term`` per active term (weight non-zero and the
    term attached to the graph). "Reached by every active term" is read off the graph (a parameter a term's
    gradient is defined for), which for the policy / value / auxiliary terms is the shared trunk and input
    embedding, never a head. ``share`` is a term's norm over the sum of the terms' norms. Observation only: eval
    mode (no dropout draw), no optimizer, no ``.grad`` written; the model's mode is restored.

    ``policy_row_weight`` (``min`` / ``max`` over the batch's rows) is read off the TENSOR batch handed to
    compute_loss, so it is present exactly when the surprise weights reached the loss's input (absent otherwise)."""
    import torch

    from chess_anti_engine.train.losses import compute_loss

    arrs = {k: (v if str(k).startswith("_") else take(v, idx)) for k, v in rows.items()}
    batch = trainer._host_batch_to_tensors(
        trainer._prepare_host_arrays(arrs, rng=np.random.default_rng(0), mirror_prob=0.0))
    model = trainer.model
    was_training = bool(model.training)
    model.eval()
    try:
        with trainer._amp_context():
            losses = compute_loss(model(batch["x"]), batch, **trainer._loss_kwargs)
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        params = [p for _, p in named]
        grads: dict[str, Any] = {}
        for name, (key, wkey) in PROBE_TERMS.items():
            w = float(trainer._loss_kwargs[wkey])
            if w == 0.0 or not losses[key].requires_grad:
                continue
            grads[name] = torch.autograd.grad(w * losses[key].float(), params, retain_graph=True, allow_unused=True)
    finally:
        model.train(was_training)
    shared = [i for i in range(len(params)) if grads and all(g[i] is not None for g in grads.values())]
    norms = {name: math.sqrt(sum(float(g[i].detach().double().square().sum()) for i in shared))
             for name, g in grads.items()}
    total = sum(norms.values())
    summed = math.sqrt(sum(float(torch.stack([g[i].detach().double() for g in grads.values()]).sum(dim=0).square().sum())
                           for i in shared)) if grads else 0.0
    row_weight: dict[str, Any] = {}
    if SURPRISE_ROW_WEIGHT in batch:
        w_t = batch[SURPRISE_ROW_WEIGHT].detach().double().reshape(-1)
        row_weight = {SURPRISE_ROW_WEIGHT: {"min": float(w_t.min()), "max": float(w_t.max())}}
    return {"rows": int(idx.size), "shared_tensors": len(shared), **row_weight,
            "shared_numel": int(sum(params[i].numel() for i in shared)),
            "terms": {name: {"weight": float(trainer._loss_kwargs[PROBE_TERMS[name][1]]), "grad_norm": v,
                             "share": v / total if total > 0 else None} for name, v in norms.items()},
            "sum_grad_norm": summed}


def check_holdout_split(run_dir: Path, generation: int, settings: TrainSettings) -> str | None:
    """Refuse a phase that has no row to train on, because the hold-out took every game of its collects. Read from the
    game ids alone, so it costs nothing to run first. Returns a notice for a phase that trains, but not as asked: the
    newest collect lies wholly in the hold-out and only older rows are trained, or ``holdout_frac`` > 0 held out no game
    and there is no held-out reading. None otherwise, and while a collect of the phase is unsealed or the newest one lists
    no row (refused where they are read)."""
    gens = phase_generations(generation, settings)
    if not all((Path(run_dir) / f"gen_{g:04d}" / "collect" / "manifest.json").is_file() for g in gens):
        return None
    ids = _generation_meta(run_dir, generation)["game_id"]
    if not ids.size:
        return None
    frac = float(settings.holdout_frac)
    held = holdout_mask({"game_id": ids}, frac)
    games = f"{np.unique(ids).size} game(s) with {ids.size} rows"
    if held.all():
        older = [g for g in gens[:-1] if not holdout_mask(_generation_meta(run_dir, g), frac).all()]
        if older:
            return (f"generation {generation}: none of its own rows is trained. Its collect has {games}, and "
                    f"holdout_frac {frac} holds out every one of them, so the phase trains only on the older rows that "
                    f"are due, of generation(s) {', '.join(str(g) for g in older)}. More games (--games) avoid this")
        # The exact-once schedule cannot take a new split once a generation is trained: the presentation ledger refuses
        # the rows that were held out under the old one, with one presentation only after the last update.
        fixed = int(generation) > 1 and not settings.sample_with_replacement
        others = ("" if len(gens) == 1 else
                  f", and generation(s) {', '.join(str(g) for g in gens[:-1])} in this phase add no row")
        raise ValueError(
            f"generation {generation}: nothing to train on. Its collect has {games}, and holdout_frac {frac} holds "
            f"out every one of them{others}. A game's side follows from its id alone, so training again gives the same "
            "split. Redo the collect with more games (--games)" + ("" if fixed else ", or lower --holdout-frac")
            + "; a pinned run needs --allow-config-change for that")
    if frac > 0 and not held.any():
        return (f"generation {generation}: no game was held out. Its collect has {games}, and holdout_frac {frac} "
                "picked none, so the phase trains on all of them and has no held-out reading: heldout_before and "
                "heldout_after say 0 rows, a policy-entropy tripwire will find no value, and a run without a "
                "probe.npz fixes its probe on training rows. More games avoid this; --holdout-frac 0 is the way to "
                "ask for it")
    return None


def planned_phase_updates(run_dir: Path, generation: int, settings: TrainSettings) -> int | None:
    """The exact-once phase's update count, from the sealed collects' row
    metadata alone (no shard is loaded); None while any of them is unsealed."""
    if settings.sample_with_replacement:
        return None
    n = 0
    for g in phase_generations(generation, settings):
        if not (Path(run_dir) / f"gen_{g:04d}" / "collect" / "manifest.json").is_file():
            return None
        n += int((~holdout_mask(_generation_meta(run_dir, g), settings.holdout_frac)).sum())
    return updates_for_rows(n, settings)


def updates_for_rows(n: int, settings: TrainSettings) -> int:
    """The exact-once phase's optimizer updates over ``n`` trainable rows."""
    if int(settings.accum_steps) > 1:
        return len(step_row_counts(n, batch_size=int(settings.batch_size), accum_steps=int(settings.accum_steps)))
    return math.ceil(n / settings.own_rows_per_batch())


def phase_train_rows(run_dir: Path, generation: int, settings: TrainSettings) -> int | None:
    """The exact-once phase's trainable rows from sealed metadata (None while unsealed)."""
    if settings.sample_with_replacement:
        return None
    n = 0
    for g in phase_generations(generation, settings):
        if not (Path(run_dir) / f"gen_{g:04d}" / "collect" / "manifest.json").is_file():
            return None
        n += int((~holdout_mask(_generation_meta(run_dir, g), settings.holdout_frac)).sum())
    return n


def planned_snapshot_updates(run_dir: Path, generation: int, settings: TrainSettings) -> tuple[int, ...] | None:
    """snapshot_updates, or snapshot_rows resolved against the plan; None while unsealed."""
    if not settings.snapshot_rows:
        return tuple(int(k) for k in settings.snapshot_updates)
    n = phase_train_rows(run_dir, generation, settings)
    if n is None:
        return None
    return snapshot_updates_for_phase_rows(n, settings)


def snapshot_updates_for_phase_rows(n: int, settings: TrainSettings) -> tuple[int, ...]:
    """snapshot_updates, or snapshot_rows resolved against an exact-once phase of ``n`` trainable rows."""
    if not settings.snapshot_rows:
        return tuple(int(k) for k in settings.snapshot_updates)
    return snapshot_updates_for_rows(settings.snapshot_rows, step_row_counts(
        n, batch_size=int(settings.own_rows_per_batch()), accum_steps=int(settings.accum_steps)))


def check_snapshot_plan(snapshots: tuple[int, ...] | list[int], updates: int) -> None:
    if snapshots and int(snapshots[-1]) > int(updates):
        raise ValueError(f"snapshot_updates {list(snapshots)} reach past the phase's {updates} planned updates")


def holdout_mask(meta: dict[str, np.ndarray], frac: float) -> np.ndarray:
    # A game usually occupies many adjacent rows. Hash each contiguous run just once
    # and expand in row order. Reappearing IDs and shard boundaries need no special case.
    ids = meta["game_id"]
    # Subclasses such as MaskedArray may hide invalid IDs in comparisons.
    if type(ids) is np.ndarray and ids.ndim == 1 and ids.dtype.kind in "iu" and ids.size:
        cuts = np.flatnonzero(ids[1:] != ids[:-1]) + 1
        edges = np.concatenate(([0], cuts, [ids.size]))
        held = np.asarray([is_holdout_game(int(gid), frac) for gid in ids[edges[:-1]]], dtype=bool)
        return np.repeat(held, np.diff(edges))
    return np.asarray([is_holdout_game(int(gid), frac) for gid in ids], dtype=bool)


PRESENTED = "presented.npz"
LEDGER = "presentation_ledger.json"


def _generation_meta(run_dir: Path, g: int) -> dict[str, np.ndarray]:
    metas = []
    for m in sorted((resolve_collect_dir(Path(run_dir) / f"gen_{g:04d}" / "collect") / "shards").glob("shard_*.meta.npz")):
        with np.load(m) as z:
            metas.append(z["game_id"])
    return {"game_id": np.concatenate(metas) if metas else np.zeros(0, np.int64)}


def verified_presentation_records(run_dir: Path, *, before_generation: int) -> list[Path]:
    """The prior sealed phases' row records, also checked before a destructive redo."""
    records: list[Path] = []
    for g in range(1, int(before_generation)):
        train_dir = Path(run_dir) / f"gen_{g:04d}" / "train"
        manifest = read_manifest(train_dir)
        if manifest is None:
            continue
        record = train_dir / PRESENTED
        expected = manifest.get("outputs", {}).get("presented", {}).get("sha256")
        if not record.is_file() or sha256_file(record) != expected:
            raise ValueError(f"{record} does not match the sealed training phase; cannot trust the row counts or SL cursor")
        records.append(record)
    return records


def presentation_counts(run_dir: Path, *, before_generation: int) -> tuple[dict[int, np.ndarray], int]:
    """Per-row presentation counts from every COMPLETED train phase (one with a
    manifest) of a generation below ``before_generation``, plus the SL cursor.

    Derived from the phases' own records rather than kept as a running
    counter, so a phase killed before its manifest contributes nothing and a
    redo cannot double-present.
    """
    counts: dict[int, np.ndarray] = {}
    sl_cursor = 0
    for record in verified_presentation_records(run_dir, before_generation=before_generation):
        with np.load(record) as z:
            gen, row = z["gen"], z["row"]
            sl_cursor = max(sl_cursor, int(z["sl_end"]))
        for pg in np.unique(gen):
            pg = int(pg)
            if pg not in counts:
                counts[pg] = np.zeros(len(_generation_meta(run_dir, pg)["game_id"]), dtype=np.int64)
            np.add.at(counts[pg], row[gen == pg], 1)
    return counts, sl_cursor


def presentation_histogram(run_dir: Path, g: int, counts: dict[int, np.ndarray], *,
                           holdout_frac: float) -> dict[str, Any]:
    """How often generation ``g``'s rows were presented."""
    held = holdout_mask(_generation_meta(run_dir, g), holdout_frac)
    c = counts[g] if g in counts else np.zeros(len(held), dtype=np.int64)
    values, freq = np.unique(c[~held], return_counts=True)
    return {"trainable_rows": int((~held).sum()), "holdout_rows": int(held.sum()),
            "holdout_presented": int(c[held].sum()),
            "histogram": {str(int(v)): int(f) for v, f in zip(values, freq, strict=True)}}


def presentation_histograms(run_dir: Path, counts: dict[int, np.ndarray], *, holdout_frac: float,
                            through_generation: int, presentations: int,
                            known: Mapping[int, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Every generation's histogram; ``known`` holds ones already computed from the same counts."""
    known = {} if known is None else known
    return {str(g): {**(known[g] if g in known else
                        presentation_histogram(run_dir, g, counts, holdout_frac=holdout_frac)),
                     "lifetime_complete": g <= int(through_generation) - int(presentations) + 1}
            for g in range(1, int(through_generation) + 1)}


def with_mirror_rule(batch: dict[str, Any], rule: str) -> dict[str, Any]:
    """Tag a served batch with the mirror rule the Trainer's batch path applies
    (``replay/augment.py`` ``MIRROR_RULE_ARRAY_KEY``). The legacy rule is the
    untagged batch, so ``all`` serves exactly the batches it always did."""
    if rule != MIRROR_RULE_ALL:
        batch[MIRROR_RULE_ARRAY_KEY] = rule
    return batch


class ScheduledSampler:
    """Serves a precomputed list of batches -- each row of a phase exactly
    once, in a shuffled order, WITHOUT replacement.

    The final batch is short (the remainder) rather than dropped or padded, so
    no row is skipped and none repeats. ``served`` records the row positions
    actually handed to the Trainer: the presentation record is the consumer's,
    not the plan's. Exposes ``rng`` for the Trainer's mirror draw (per batch,
    i.e. per presentation).

    ``stored_row_quota`` is the Trainer's contract for a consumed-once row
    stream (the same marker ``StoredRowOnceReplay`` sets): batches are served
    serially with no retry, a non-finite gradient RAISES instead of skipping
    the step after its rows were consumed, and the loss is scaled by
    ``rows / batch_size`` so a short final batch keeps the full batches'
    per-row coefficient of ``1 / batch_size``.
    """

    stored_row_quota = True

    def __init__(self, rows: dict[str, np.ndarray], batches: list[tuple[np.ndarray, np.ndarray]], *,
                 rng: np.random.Generator, sl_rows: dict[str, np.ndarray] | None = None,
                 mirror_rule: str) -> None:
        self.rows = rows
        # REQUIRED (no default): a sampler built without the run's rule would serve batches the
        # Trainer mirrors under the legacy rule while the caller believes its flags apply.
        self.mirror_rule = validate_mirror_rule(mirror_rule)
        # The rule each served batch actually carried, read back off the batch (batch_mirror_rule):
        # train_generation refuses to seal a phase in which any differs from the configured rule.
        self.served_rules: list[str] = []
        self.batches = batches
        self.rng = rng
        self.sl_rows = sl_rows
        self.n = int(rows["x"].shape[0])
        self.cursor = 0
        self.served: list[np.ndarray] = []
        self.served_sl: list[np.ndarray] = []
        self.drawn_rows = 0
        self.realised_sl_rows = 0
        self.aborted = False

    def __len__(self) -> int:
        return self.n

    def abort_consumption(self) -> None:
        """Trainer fault: the phase is not retried; the stage fails and redoes whole."""
        self.aborted = True

    def sample_batch_arrays(self, batch_size: int) -> dict[str, np.ndarray]:
        del batch_size  # the plan fixes every batch, including the short last one
        if self.cursor >= len(self.batches):
            raise RuntimeError("ScheduledSampler exhausted: the Trainer asked for more batches than planned")
        own, sl_idx = self.batches[self.cursor]
        self.cursor += 1
        batch = {k: (v if str(k).startswith("_") else take(v, own)) for k, v in self.rows.items()}
        if sl_idx.size:
            assert self.sl_rows is not None
            sl = {k: (v if str(k).startswith("_") else np.asarray(v)[sl_idx]) for k, v in self.sl_rows.items()}
            batch = concat_arrays([batch, sl])
        self.served.append(np.asarray(own))
        self.served_sl.append(np.asarray(sl_idx))
        self.drawn_rows += int(own.size + sl_idx.size)
        self.realised_sl_rows += int(sl_idx.size)
        batch = with_mirror_rule(batch, self.mirror_rule)
        self.served_rules.append(batch_mirror_rule(batch))
        return batch


def step_row_counts(n_own: int, *, batch_size: int, accum_steps: int = 1) -> list[int]:
    """Rows per OPTIMIZER step of the exact-once plan (no SL share).

    Steps of ``batch_size * accum_steps`` rows and a short last one. Under
    accumulation each step is split into ``accum_steps`` non-empty
    micro-batches, so a last step of fewer than ``accum_steps`` rows cannot
    stand alone: it joins the previous step (the only departure from the
    native big batch's plan; every row's coefficient stays 1 / effective
    batch). With accum_steps 1 this is exactly the historical plan.
    """
    n, eff, k = int(n_own), int(batch_size) * int(accum_steps), int(accum_steps)
    if n < k:
        raise ValueError(f"{n} rows cannot fill {k} non-empty micro-batches")
    counts = [eff] * (n // eff) + ([n % eff] if n % eff else [])
    if k > 1 and len(counts) > 1 and counts[-1] < k:
        tail = counts.pop()
        counts[-1] += tail
    return counts


def _value_game_weighting_refusals(settings: TrainSettings) -> None:
    from chess_anti_engine.simple_rl import game_weighting

    scheme = settings.value_game_weighting
    game_weighting.exponent(scheme)  # unknown scheme -> ValueError
    if scheme == game_weighting.DEFAULT_VALUE_GAME_WEIGHTING:
        return
    if int(settings.value_rows_per_game) > 0:
        raise ValueError(f"value_game_weighting {scheme!r} with value_rows_per_game > 0 is refused: both set the "
                         "per-row value weight; run one at a time")
    if float(settings.sl_mix_frac) > 0:
        raise ValueError(f"value_game_weighting {scheme!r} with sl_mix_frac > 0 is refused: SL rows have no game ids "
                         "to weight by")
    if float(settings.w_wdl) <= 0:
        raise ValueError(f"value_game_weighting {scheme!r} with w_wdl 0 would be ignored: there is no value term to "
                         "weight")
    # accum_steps > 1 needs no refusal of its own: compute_loss divides the weighted term by the batch's network-turn
    # row count, not by its weight sum, and refuse_masked_heads_under_accumulation already requires every row of an
    # accumulated phase to be a network-turn row, so a micro-batch's term is the effective batch's share.


def refuse_masked_heads_under_accumulation(rows: dict[str, np.ndarray], settings: TrainSettings) -> None:
    """Under accumulation every trained head's rows must all carry its target.

    ``compute_loss`` reduces each head to a masked mean over ONE micro-batch
    (policy over ``is_network_turn * has_policy``, the value over
    ``is_network_turn``), and the Trainer then scales every micro-batch by
    rows / (batch * accum_steps). When the valid-row count differs between
    micro-batches the accumulated step is not the native big batch's masked
    mean (review of #1447: 2.4e-1 relative gradient difference with 30% value
    -only rows). With every row valid both reductions agree, so that is the
    only case accepted. The heads simple-RL trains are policy and WDL; every
    other weight is pinned to 0 in ``trainer_kwargs``.
    """
    if int(settings.accum_steps) <= 1:
        return
    n = int(rows["x"].shape[0])
    net = np.asarray(rows.get("is_network_turn", np.ones(n)), dtype=bool)
    masks = {}
    if float(settings.w_policy) > 0:
        masks["policy (is_network_turn * has_policy)"] = net & np.asarray(rows.get("has_policy", np.ones(n)),
                                                                          dtype=bool)
    if float(settings.w_wdl) > 0:
        masks["wdl (is_network_turn)"] = net
        if int(settings.value_rows_per_game) > 0:
            masks[f"wdl (value_rows_per_game {settings.value_rows_per_game})"] = (
                net & (np.asarray(rows["value_row_weight"]) > 0))
    if float(settings.w_soft) > 0:
        masks["soft policy (is_network_turn * has_policy_soft)"] = net & np.asarray(rows["has_policy_soft"], dtype=bool)
    if float(settings.w_moves_left) > 0:
        masks["moves left (is_network_turn * has_moves_left)"] = net & np.asarray(rows["has_moves_left"], dtype=bool)
    if float(settings.w_short_value) > 0:
        masks["short value (is_network_turn * has_short_value)"] = net & np.asarray(rows[SHORT_VALUE_FLAG], dtype=bool)
    bad = {name: int((~m).sum()) for name, m in masks.items() if not m.all()}
    if bad:
        raise ValueError(f"accum_steps {settings.accum_steps} refused: phase rows without a trained head's target "
                         f"{bad} of {n}. Each micro-batch normalises a head by its own valid-row count, so the "
                         "accumulated gradient would not be the effective batch's; train these rows with "
                         "accum_steps 1 (a native batch)")


def value_row_choice(game_id: np.ndarray, ply_index: np.ndarray, r: int) -> np.ndarray:
    """Boolean mask: the ``r`` rows of each game with the smallest
    sha256("value_row:<game_id>:<ply_index>") (every row of a game with <= r).

    A pure function of each row's (game id, ply), so the same rows are chosen
    in any load order, on a resume and in every arm over the same collect."""
    gid = np.asarray(game_id, dtype=np.int64)
    ply = np.asarray(ply_index, dtype=np.int64)
    keys = np.fromiter(
        (int.from_bytes(hashlib.sha256(f"value_row:{int(g)}:{int(p)}".encode()).digest()[:8], "big")
         for g, p in zip(gid, ply, strict=True)), dtype=np.uint64, count=gid.size)
    order = np.lexsort((keys, gid))  # by game, then by hash within the game
    sorted_gid = gid[order]
    first = np.ones(gid.size, dtype=bool)
    first[1:] = sorted_gid[1:] != sorted_gid[:-1]
    starts = np.flatnonzero(first)
    rank = np.arange(gid.size) - np.repeat(starts, np.diff(np.append(starts, gid.size)))
    chosen = np.zeros(gid.size, dtype=bool)
    chosen[order] = rank < int(r)
    return chosen


def value_row_weights(run_dir: Path, row_ids: np.ndarray, is_network_turn: np.ndarray, r: int) -> tuple[
        np.ndarray, dict[str, Any]]:
    """Per-row WDL weight m / f for the phase's train rows (row ids as load_window).

    m marks the chosen value rows (value_row_choice over each generation's rows);
    f is the chosen share of the phase's network-turn rows. compute_loss reduces
    the WDL term as masked_mean(ce * weight, is_network_turn), so a chosen row's
    coefficient is 1 / (f * net rows in its batch): over the phase that is the
    mean over the CHOSEN rows (per value row), with w_wdl meaning what it means
    at r = 0. It is deliberately NOT the per-batch masked mean over the chosen
    rows (1 / chosen rows in the batch): at r = 2 of ~95 rows a batch holds a
    handful of them, and that denominator would swing each row's coefficient
    with the batch's draw (and give a batch of one chosen row the whole term)."""
    weight = np.zeros(int(row_ids.shape[0]), dtype=np.float32)
    chosen_all = np.zeros(int(row_ids.shape[0]), dtype=bool)
    games = 0
    for g in np.unique(row_ids[:, 0]):
        metas = [shard_row_meta(s) for s in generation_shards(Path(run_dir) / f"gen_{int(g):04d}" / "collect")]
        gid = np.concatenate([m["game_id"] for m in metas])
        ply = np.concatenate([m["ply_index"] for m in metas])
        chosen_g = value_row_choice(gid, ply, r)
        sel = row_ids[:, 0] == g
        chosen_all[sel] = chosen_g[row_ids[sel, 1]]
        games += int(np.unique(gid[row_ids[sel, 1]]).size)
    net = np.asarray(is_network_turn, dtype=bool)
    k, n = int((chosen_all & net).sum()), int(net.sum())
    if k == 0:
        raise ValueError(f"value_rows_per_game {r}: no network-turn row was chosen")
    f = k / n
    weight[chosen_all & net] = np.float32(1.0 / f)
    return weight, {"value_rows_per_game": int(r), "value_rows": k, "network_turn_rows": n,
                    "games": games, "value_row_share": f}


def snapshot_updates_for_rows(rows: tuple[int, ...] | list[int], step_rows: list[int]) -> tuple[int, ...]:
    """The optimizer-step count after which each requested row count has been
    presented (the first step whose cumulative rows reach it)."""
    cum = np.cumsum(np.asarray(step_rows, dtype=np.int64))
    out = []
    for r in rows:
        if int(r) > int(cum[-1]):
            raise ValueError(f"snapshot_rows {list(rows)} reach past the phase's {int(cum[-1])} rows")
        out.append(int(np.searchsorted(cum, int(r), side="left")) + 1)
    if any(b <= a for a, b in itertools.pairwise(out)):
        raise ValueError(f"snapshot_rows {list(rows)} resolve to repeated optimizer steps {out}; space them at "
                         "least one effective batch apart")
    return tuple(out)


def scheduled_sl_rows(n_own: int, *, batch_size: int, sl_frac: float) -> int:
    """SL rows in a window, with the final partial batch rounded independently."""
    n_sl = _sl_rows_per_batch(batch_size, sl_frac)
    own_per = batch_size - n_sl
    full, tail = divmod(n_own, own_per)
    return full * n_sl + round(tail * n_sl / own_per)


def plan_batches(n_own: int, *, batch_size: int, sl_frac: float, sl_available: int,
                 rng: np.random.Generator, sl_start: int = 0,
                 accum_steps: int = 1) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    """Shuffled exact-once batches over ``n_own`` rows (+ an SL share).

    Each full batch holds ``round(sl_frac * batch_size)`` SL rows; the short
    final batch holds the same SL proportion of its own rows, rounded. SL rows
    are taken consecutively from ``sl_start`` in the run's fixed corpus order,
    so none is used twice in a run. Returns (batches, sl_end).

    ``accum_steps`` > 1 (no SL share): the batches returned are MICRO-batches,
    ``accum_steps`` per optimizer step, in step order. Each step's rows (see
    ``step_row_counts``) are a contiguous slice of the same shuffled order the
    native ``batch_size * accum_steps`` plan would use, split into
    ``accum_steps`` near-equal parts, so the step presents the same rows.
    """
    n_sl = _sl_rows_per_batch(batch_size, sl_frac)
    order = rng.permutation(int(n_own))
    if int(accum_steps) > 1:
        if sl_frac > 0:
            raise ValueError("accum_steps > 1 with an SL share is refused (see TrainSettings.validate)")
        micro: list[tuple[np.ndarray, np.ndarray]] = []
        start = 0
        empty = np.zeros(0, dtype=np.int64)
        for c in step_row_counts(int(n_own), batch_size=int(batch_size), accum_steps=int(accum_steps)):
            micro.extend((part, empty) for part in np.array_split(order[start:start + c], int(accum_steps)))
            start += c
        return micro, int(sl_start)
    own_per = int(batch_size) - n_sl
    batches: list[tuple[np.ndarray, np.ndarray]] = []
    sl_pos = int(sl_start)
    for i in range(0, order.size, own_per):
        own = order[i:i + own_per]
        k = n_sl if own.size == own_per else scheduled_sl_rows(int(own.size), batch_size=batch_size, sl_frac=sl_frac)
        if k and sl_pos + k > int(sl_available):
            raise ValueError(f"SL corpus exhausted: need rows {sl_pos}..{sl_pos + k}, have {sl_available} "
                             "(each SL row is used at most once; size --sl-mix-max-rows before the run)")
        batches.append((own, np.arange(sl_pos, sl_pos + k, dtype=np.int64)))
        sl_pos += k
    return batches, sl_pos


def load_sl_corpus(path: Path, *, max_rows: int, seed: int, need_search: bool,
                   consumed: list[Path] | None = None,
                   shard_refs: dict[str, dict[str, Any]] | None = None) -> dict[str, np.ndarray]:
    from chess_anti_engine.replay.shard import load_shard_arrays

    shards = sorted(p for p in Path(path).rglob("*.zarr") if p.is_dir())
    if not shards:
        raise ValueError(f"--sl-mix-dir {path}: no .zarr shards found")
    order = np.random.default_rng(seed).permutation(len(shards))
    parts, rows = [], 0
    for k, i in enumerate(order):
        if shard_refs is not None:
            shard_refs[f"sl_shard_{k:04d}"] = input_ref(shards[int(i)])
        arrays, _ = load_shard_arrays(shards[int(i)], lazy=False, validate=True)
        missing = [k for k in REQUIRED_KEYS if k not in arrays]
        if need_search and "search_wdl" not in arrays:
            missing.append("search_wdl")
        if missing:
            raise ValueError(f"SL corpus shard {shards[int(i)]} lacks {missing}, which the configured loss needs")
        # A mixed shard can have the array but no target for some rows.
        # Only the prefix up to the cap enters the corpus shuffle.
        selected = slice(0, max_rows - rows)
        if not np.all(np.asarray(arrays["has_legal_mask"])[selected] == 1):
            raise ValueError(f"SL corpus shard {shards[int(i)]} has rows without a legal mask")
        if need_search and ("has_search_wdl" not in arrays
                            or not np.all(np.asarray(arrays["has_search_wdl"])[selected] == 1)):
            raise ValueError(f"SL corpus shard {shards[int(i)]} has rows without search_wdl")
        parts.append({k: v for k, v in arrays.items() if k in TRAIN_KEYS or str(k).startswith("_")})
        if consumed is not None:
            consumed.append(shards[int(i)])  # provenance: the shards actually read
        rows += int(arrays["x"].shape[0])
        if rows >= max_rows:
            break
    out = concat_arrays(parts)
    if int(out["x"].shape[0]) > max_rows:
        out = {k: (v if str(k).startswith("_") else v[:max_rows]) for k, v in out.items()}
    return out


def _check_sl_cursor(run_dir: Path, generation: int, settings: TrainSettings, cursor: int,
                     inputs: dict[str, dict[str, Any]]) -> None:
    """A position in a permutation only identifies a row while the order is fixed."""
    if settings.sample_with_replacement:
        return

    def shard_digests(refs: dict[str, Any]) -> dict[str, str]:
        # The numbered keys are the concatenation order, independent of path.
        return {key: ref["sha256"] for key, ref in refs.items() if key.startswith("sl_shard_")}

    current = shard_digests(inputs)
    end = 0
    for g in range(1, generation):
        phase = read_manifest(run_dir / f"gen_{g:04d}" / "train")
        if phase is None:
            continue
        start, stop = phase["summary"]["sl_cursor"]
        if start == stop:  # SL disabled or drawn with replacement
            continue
        previous = phase["config"]["settings"]
        if (start != end or previous["seed"] != settings.seed
                or previous["sl_mix_max_rows"] != settings.sl_mix_max_rows
                or shard_digests(phase["inputs"]) != current):
            raise ValueError(f"SL cursor {cursor} cannot continue generation {g}'s order. Restore the same "
                             "supervised shards, --seed and --sl-mix-max-rows or start a new run")
        end = stop
    if end != cursor:
        raise ValueError(f"SL cursor {cursor} differs from the sealed phases' cursor {end}")


def _load_sl_mix(run_dir: Path, generation: int, settings: TrainSettings, cursor: int,
                 inputs: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
    assert settings.sl_mix_dir  # validate()
    rows = load_sl_corpus(Path(settings.sl_mix_dir), max_rows=settings.sl_mix_max_rows,
                          seed=seed_for(settings.seed, "sl"),
                          need_search=settings.w_wdl > 0 and settings.search_wdl_frac() > 0,
                          shard_refs=inputs)
    _check_sl_cursor(run_dir, generation, settings, cursor, inputs)
    return rows


def preflight_train_redo(run_dir: Path, generation: int, settings: TrainSettings) -> None:
    """Check the replacement inputs before the driver rewinds any sealed phase."""
    verify_window_shards(run_dir, generation, settings)
    records = verified_presentation_records(run_dir, before_generation=generation)
    if not settings.sl_mix_frac:
        return
    cursor = 0
    for record in records:
        with np.load(record) as z:
            cursor = max(cursor, int(z["sl_end"]))
    available = len(_load_sl_mix(run_dir, generation, settings, cursor, {})["x"])
    n = phase_train_rows(run_dir, generation, settings)
    if n is not None:  # exact-once, with sealed collects
        plan_batches(n, batch_size=settings.batch_size, sl_frac=settings.sl_mix_frac,
                     sl_available=available, rng=np.random.default_rng(seed_for(settings.seed, "train", generation)),
                     sl_start=cursor, accum_steps=settings.accum_steps)


class WindowSampler:
    """Uniform-with-replacement batches over the window (+ an SL fraction).

    Exposes ``rng`` because the Trainer draws its mirror augmentation from the
    sampler's generator. With an SL corpus, exactly ``round(frac * batch)``
    rows of every batch come from it; ``realised_sl_rows`` counts them.
    """

    def __init__(self, rows: dict[str, np.ndarray], *, rng: np.random.Generator,
                 sl_rows: dict[str, np.ndarray] | None = None, sl_frac: float = 0.0,
                 mirror_rule: str) -> None:
        self.rows = rows
        # REQUIRED (no default): a sampler built without the run's rule would serve batches the
        # Trainer mirrors under the legacy rule while the caller believes its flags apply.
        self.mirror_rule = validate_mirror_rule(mirror_rule)
        # The rule each served batch actually carried, read back off the batch (batch_mirror_rule):
        # train_generation refuses to seal a phase in which any differs from the configured rule.
        self.served_rules: list[str] = []
        self.rng = rng
        self.sl_rows = sl_rows
        self.sl_frac = float(sl_frac)
        if self.sl_frac > 0 and sl_rows is None:
            raise ValueError("sl_frac > 0 needs an SL corpus")
        if not 0.0 <= self.sl_frac < 1.0:
            raise ValueError("sl_frac must be in [0, 1)")
        self.n = int(rows["x"].shape[0])
        if self.n <= 0:
            raise ValueError("training window is empty")
        self.drawn_rows = 0
        self.realised_sl_rows = 0
        if sl_rows is not None:
            for k in ("_input_history_encoding", "_policy_encoding", "_history_rep_fix"):
                a, b = rows.get(k), sl_rows.get(k)
                if a is not None and b is not None and str(np.asarray(a)) != str(np.asarray(b)):
                    raise ValueError(f"SL corpus {k}={np.asarray(b)} differs from self-play {np.asarray(a)}")
                if (a is None) != (b is None):
                    raise ValueError(f"SL corpus and self-play disagree on whether {k} is recorded")

    def __len__(self) -> int:
        return self.n

    def sample_batch_arrays(self, batch_size: int) -> dict[str, np.ndarray]:
        n_sl = _sl_rows_per_batch(batch_size, self.sl_frac)
        own = self.rng.integers(0, self.n, size=batch_size - n_sl)
        batch = {k: (v if str(k).startswith("_") else take(v, own)) for k, v in self.rows.items()}
        if n_sl:
            assert self.sl_rows is not None
            idx = self.rng.integers(0, int(self.sl_rows["x"].shape[0]), size=n_sl)
            sl = {k: (v if str(k).startswith("_") else np.asarray(v)[idx]) for k, v in self.sl_rows.items()}
            batch = concat_arrays([batch, sl])
        self.drawn_rows += batch_size
        self.realised_sl_rows += n_sl
        batch = with_mirror_rule(batch, self.mirror_rule)
        self.served_rules.append(batch_mirror_rule(batch))
        return batch


class ReferenceAnchor:
    """KL(reference || student) on the policy (legal moves) and/or WDL heads.

    Same interface as ``FrozenPolicyAnchor.penalty`` so the Trainer's penalty
    hook drives it; ``diagnostics()`` is read off THIS object after training,
    which is the proof the coefficients reached the loss.
    """

    def __init__(self, reference: Any, *, policy_coef: float, wdl_coef: float) -> None:
        self.model = reference.eval()
        self.model.requires_grad_(False)
        self.policy_coef = float(policy_coef)
        self.wdl_coef = float(wdl_coef)
        self.rows = 0
        self.forwards = 0
        self.policy_kl_sum = 0.0
        self.wdl_kl_sum = 0.0

    def penalty(self, outputs: dict[str, Any], batch: dict[str, Any]) -> Any:
        import torch

        from chess_anti_engine.train.frozen_policy_anchor import eligible_legal, forward_kl, primary_logits

        student = primary_logits(outputs)
        eligible, legal = eligible_legal(student, batch)
        if not bool(eligible.any()):
            return None
        with torch.no_grad():
            ref = self.model(batch["x"][eligible])
        self.forwards += 1
        total = student.new_zeros((), dtype=torch.float32)
        count = int(eligible.sum())
        self.rows += count
        if self.policy_coef:
            terms = forward_kl(student[eligible], primary_logits(ref), legal)
            self.policy_kl_sum += float(terms.detach().sum())
            total = total + self.policy_coef * terms.mean()
        if self.wdl_coef:
            log_p = torch.log_softmax(outputs["wdl"][eligible].float(), dim=-1)
            log_q = torch.log_softmax(ref["wdl"].detach().float(), dim=-1)
            terms = (log_q.exp() * (log_q - log_p)).sum(dim=-1)
            self.wdl_kl_sum += float(terms.detach().sum())
            total = total + self.wdl_coef * terms.mean()
        return total

    def diagnostics(self) -> dict[str, Any]:
        return {"rows": self.rows, "reference_forwards": self.forwards,
                "policy_coef": self.policy_coef, "wdl_coef": self.wdl_coef,
                "mean_policy_kl": self.policy_kl_sum / self.rows if self.rows else None,
                "mean_wdl_kl": self.wdl_kl_sum / self.rows if self.rows else None}


def attach_anchor(trainer: Any, anchor: Any) -> None:
    """Install ``anchor`` (any object with ``penalty(outputs, batch)``: the KL
    anchor, the sibling term, or a ``sibling.PenaltyChain`` of both) on the
    Trainer's penalty hook, refusing a silent no-op."""
    if not hasattr(trainer, "_frozen_policy_anchor"):
        raise RuntimeError("Trainer has no _frozen_policy_anchor hook; the penalty would be ignored")
    if getattr(trainer, "_prefetch_batches", False) or trainer.accum_steps != 1 or hasattr(trainer.model, "_orig_mod"):
        raise ValueError("a penalty-hook term (KL anchor / sibling) needs eager, unprefetched, single-microbatch "
                         "training")
    if trainer._frozen_policy_anchor is not None:
        raise RuntimeError("the Trainer's penalty hook is already taken; chain the terms (sibling.PenaltyChain)")
    trainer._frozen_policy_anchor = anchor


def value_head_parameters(model: Any) -> list[tuple[str, Any]]:
    """The parameters of the WDL value head the simple loop trains, by unique storage, with their names.

    The WDL head's own modules: ``ChessNet.value_wdl`` (its token projection and MLP) or ``TinyNet.wdl``. Among the
    outputs the simple loop trains with a non-zero weight (``wdl`` -- also read by the sibling term and the KL-WDL
    anchor -- and ``policy_own``), these are exactly the parameters only ``wdl`` reaches; the trunk, which both reach,
    is not included. The auxiliary value heads' own modules (``value_sf_eval``, the categorical head's projection) are
    not included either. On a net with ``categorical_head_coupled`` the categorical output reads ``value_wdl``'s hidden
    layer, so it reaches ``token_proj`` and ``net.0`` and its output moves with the scaled stem; the simple loop trains
    it with weight 0, so no other gradient moves those tensors (``attach_value_head_lr`` refuses a coupled categorical
    head trained with a non-zero weight). Refused for any other model class, and when a head tensor is also bound under
    a name outside the head (a tie to a shared module would scale that module's step too)."""
    from chess_anti_engine.model.tiny import TinyNet
    from chess_anti_engine.model.transformer import ChessNet

    base = getattr(model, "_orig_mod", model)
    if isinstance(base, ChessNet):
        head, prefix = base.value_wdl, "value_wdl."
    elif isinstance(base, TinyNet):
        head, prefix = base.wdl, "wdl."
    else:
        raise ValueError(f"value_head_lr_mult: no known WDL value head on a {type(base).__name__}")
    ids = {id(p) for p in head.parameters()}
    shared = sorted(n for n, p in base.named_parameters(remove_duplicate=False)
                    if id(p) in ids and not n.startswith(prefix))
    if shared:
        raise ValueError(f"value_head_lr_mult: value-head tensors are also bound outside the head ({shared}); "
                         "scaling them would scale a shared module's step")
    out = [(n, p) for n, p in base.named_parameters() if id(p) in ids]
    if not out:
        raise ValueError("value_head_lr_mult: the value head has no parameters")
    return out


class ValueHeadStepScale:
    """Scales every optimizer step of the value-head parameters by ``mult``, for any optimizer.

    A step pre-hook keeps a copy of the head's parameters; the post-hook sets each to ``old + mult * (new - old)``.
    The head's update -- adaptive step plus decoupled weight decay, whatever the optimizer computed from the clipped
    gradient -- is therefore exactly ``mult`` times the update the optimizer applied, at every step. For optimizers
    whose update is linear in the learning rate with state that does not depend on it (AdamW / NAdamW, the Muon /
    Aurora orthogonalised and AdamW branches, SOAP), that equals training the head at ``mult x lr`` with the same
    weight-decay coefficient. Nothing in the optimizer changes: moments, step counters and the param-group layout are
    exactly what they would be, so a checkpoint is interchangeable with one trained without the scale (and
    ``--optimizer-state continue`` restores into it unchanged).

    It measures what it did (device-side, read once per summary): the squared norms of the step the optimizer
    computed and of the step applied, summed over every head parameter and step, so
    ``sqrt(applied / computed)`` is the realised ratio (``mult`` up to float rounding)."""

    def __init__(self, optimizer: Any, params: list[tuple[str, Any]], mult: float) -> None:
        import torch

        self.mult = float(mult)
        self.names = [n for n, _ in params]
        self.params = [p for _, p in params]
        self.steps = 0
        dev = self.params[0].device
        self._computed_sq = torch.zeros((), dtype=torch.float64, device=dev)
        self._applied_sq = torch.zeros((), dtype=torch.float64, device=dev)
        self._old: list[Any] | None = None
        self._handles = [optimizer.register_step_pre_hook(self._pre),
                         optimizer.register_step_post_hook(self._post)]

    def _pre(self, _opt: Any, _args: Any, _kwargs: Any) -> None:
        if self._old is not None:
            raise RuntimeError("value_head_lr_mult: optimizer step began twice without finishing")
        self._old = [p.detach().clone() for p in self.params]

    def _post(self, _opt: Any, _args: Any, _kwargs: Any) -> None:
        import torch

        old, self._old = self._old, None
        if old is None:
            raise RuntimeError("value_head_lr_mult: optimizer step finished without the pre-step copy")
        with torch.no_grad():
            for p, o in zip(self.params, old, strict=True):
                computed = p.detach() - o
                self._computed_sq += computed.double().square().sum()
                p.copy_(torch.add(o, computed, alpha=self.mult))
                self._applied_sq += (p.detach() - o).double().square().sum()
        self.steps += 1

    def remove(self) -> None:
        for h in self._handles:
            h.remove()

    def state(self) -> dict[str, Any]:
        return {"mult": self.mult, "steps": int(self.steps), "computed_sq": float(self._computed_sq.item()),
                "applied_sq": float(self._applied_sq.item())}

    def restore(self, state: dict[str, Any]) -> None:
        if float(state["mult"]) != self.mult:
            raise RuntimeError(f"value_head_lr_mult: the snapshot ran at {state['mult']}, this phase at {self.mult}")
        self.steps = int(state["steps"])
        self._computed_sq.fill_(float(state["computed_sq"]))
        self._applied_sq.fill_(float(state["applied_sq"]))


def value_head_lr_record(trainer: Any, settings: TrainSettings, scale: ValueHeadStepScale | None) -> dict[str, Any]:
    """What the multiplier realised, read off the live objects: the head's parameters (the classification) and, when
    applied, the tensors the hooks actually scale (read off the hook object); the param groups that hold them, with the
    head's effective lr (group lr x the multiplier) at the schedule's peak (``peak_effective_lr``, the scheduler's base
    lr) and at the moment of recording (``final_effective_lr``: the end of the phase in the summary, after any
    warmup / cosine); the steps the hooks scaled and the realised ratio of the applied to the computed step norm."""
    head = value_head_parameters(trainer.model)
    ids = {id(p): n for n, p in head}
    groups = sorted({i for i, g in enumerate(trainer.opt.param_groups) for p in g["params"] if id(p) in ids})
    mult = float(settings.value_head_lr_mult)
    eff = mult if scale is not None else 1.0
    base_lrs = list(getattr(trainer._scheduler, "base_lrs", []))
    out: dict[str, Any] = {
        "mult": mult, "applied": scale is not None,
        "head_params": len(ids), "head_numel": int(sum(p.numel() for _, p in head)),
        "param_groups": groups,
        "peak_effective_lr": [float(base_lrs[i]) * eff for i in groups] if len(base_lrs) == len(
            trainer.opt.param_groups) else None,
        "final_effective_lr": [float(trainer.opt.param_groups[i]["lr"]) * eff for i in groups],
    }
    if scale is not None:
        st = scale.state()
        out.update(scaled_tensors=list(scale.names), scaled_numel=int(sum(p.numel() for p in scale.params)),
                   steps_scaled=st["steps"], computed_step_norm=math.sqrt(st["computed_sq"]),
                   applied_step_norm=math.sqrt(st["applied_sq"]),
                   realised_step_ratio=(math.sqrt(st["applied_sq"] / st["computed_sq"])
                                        if st["computed_sq"] > 0 else None))
    return out


def attach_value_head_lr(trainer: Any, settings: TrainSettings) -> ValueHeadStepScale | None:
    """Install the value-head step scale on the trainer's optimizer; None (nothing installed, the trainer exactly as
    built) at a multiplier of 1.

    Refused when a coupled categorical head (which reads ``value_wdl``'s hidden layer) is trained with a non-zero
    weight: its gradient would then also move part of the scaled set, and the multiplier would scale an auxiliary
    head's step too. The simple loop's ``trainer_kwargs`` gives it weight 0."""
    if float(settings.value_head_lr_mult) == 1.0:
        return None
    base = getattr(trainer.model, "_orig_mod", trainer.model)
    if getattr(base, "value_categorical_coupled", None) is not None \
            and float(trainer._loss_kwargs.get("w_categorical", 0.0)) > 0:
        raise ValueError("value_head_lr_mult < 1 with a coupled categorical head trained at w_categorical "
                         f"{trainer._loss_kwargs['w_categorical']}: that head reads value_wdl's hidden layer, so the "
                         "multiplier would also scale its step")
    return ValueHeadStepScale(trainer.opt, value_head_parameters(trainer.model), float(settings.value_head_lr_mult))


def recorded_settings(settings: TrainSettings) -> dict[str, Any]:
    """``asdict(settings)`` as the train manifest records it: the weight-average fields only with averaging on
    (validate() refuses a non-default knob when it is off) and each LEVER_OFF_SETTINGS field only off its "off"
    value, so the default path's manifest is unchanged."""
    d = asdict(settings)
    if settings.value_game_weighting == "position":
        del d["value_game_weighting"]
    for k, off in LEVER_OFF_SETTINGS.items():
        # Each on its own: a manifest sealed before these fields existed has none of them and still round-trips.
        if d[k] == off:
            del d[k]
    if settings.weight_average == "off":
        for k in wavg.OFF_SETTINGS:
            del d[k]
    return d


def ema_decay_change_adopted(run_dir: Path, settings: TrainSettings) -> bool:
    """True when the run adopted its current ``weight_average_decay`` through ``--allow-config-change``: run_config.json
    pins this decay and records a change of it. ``check_run_config`` refuses a decay that differs from the pinned one
    without that flag, so this is how a phase knows a decay change across an EMA carry was deliberate."""
    path = Path(run_dir) / "run_config.json"
    if not path.is_file():
        return False
    cfg = json.loads(path.read_text())
    if cfg.get("settings", {}).get("weight_average_decay") != settings.weight_average_decay:
        return False
    return any("weight_average_decay" in c.get("diff", {}) for c in cfg.get("changes", []))


def build_weight_average(trainer: Any, settings: TrainSettings, *, run_dir: Path, generation: int,
                         updates: int) -> tuple[wavg.WeightAverage | None, Path | None, dict[str, Any] | None]:
    """The phase's weight average, attached to the trainer's optimizer, with the carried EMA state it continues (path)
    and the carried state's record (path, sha256, updates in it, decay; ``restarted`` when a decay change made the
    phase start a new EMA instead). ``(None, None, None)`` with averaging off (nothing attached).

    ``ema`` continues the previous generation's sealed ``weight_average_state.pt`` (its sha256 checked against the
    seal) when that phase ran ``ema``: the uncorrected accumulator and its update count, so the published average is
    the exponential average over every update since the EMA began. Otherwise it starts at zero (bias-corrected). A
    carried state made under another decay is refused, unless the run adopted the decay change through
    ``--allow-config-change`` (``ema_decay_change_adopted``): then the EMA restarts, recorded."""
    if settings.weight_average == "off":
        return None, None, None
    start: dict[str, Any] | None = None
    start_total = 0
    carried: Path | None = None
    carry_record: dict[str, Any] | None = None
    if settings.weight_average == "ema" and int(generation) > 1:
        prev = Path(run_dir) / f"gen_{int(generation) - 1:04d}" / "train"
        manifest = read_manifest(prev)
        if manifest is not None and wavg.recorded_mode(manifest) == "ema":
            path = prev / wavg.AVERAGE_STATE_FILE
            want = manifest["outputs"][wavg.AVERAGE_STATE_OUTPUT]["sha256"]
            if not path.is_file() or sha256_file(path) != want:
                raise RuntimeError(f"{path} does not match the sha256 generation {int(generation) - 1}'s manifest "
                                   f"sealed ({str(want)[:12]}); refusing to start the EMA from it")
            state = wavg.load_carry_state(path)
            carry_record = {"path": str(path), "sha256": str(want), "total_updates": int(state["total_updates"]),
                            "decay": float(state["decay"])}
            if float(state["decay"]) == float(settings.weight_average_decay):
                start, start_total, carried = state["tensors"], int(state["total_updates"]), path
            elif ema_decay_change_adopted(run_dir, settings):
                carry_record["restarted"] = {"reason": "decay_changed", "decay": float(settings.weight_average_decay)}
            else:
                raise ValueError(f"generation {int(generation) - 1}'s EMA state was made with decay {state['decay']}, "
                                 f"this phase runs {settings.weight_average_decay}: continuing it would mix two "
                                 "decays. Change the decay through --allow-config-change (the EMA then restarts, "
                                 "recorded), or keep the pinned decay")
    avg = wavg.WeightAverage(trainer.model, mode=settings.weight_average, updates=updates,
                             tail_start=settings.weight_average_tail_start, decay=settings.weight_average_decay,
                             start=start, start_total=start_total)
    return avg.attach(trainer.opt), carried, carry_record


def seal_weight_average(avg: wavg.WeightAverage, *, trainer: Any, out_dir: Path, arch: dict[str, Any],
                        holdout: dict[str, np.ndarray], heldout_raw: dict[str, Any], device: str, generation: int,
                        carried: Path | None, carry_record: dict[str, Any] | None) -> dict[str, Any]:
    """Write ``model_avg.pt`` (and, for ema, ``weight_average_state.pt``) and return the phase's record: the
    averaging parameters and points, the average's sha256, held-out readings of BOTH weights (the average's through
    the same checkpoint loader the arena uses, so a file it cannot load fails here), and the raw-to-average L2."""
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    avg.remove()
    path = Path(out_dir) / wavg.AVERAGE_MODEL_FILE
    wavg.write_average(avg, trainer.model, path, arch)
    record = {**avg.record(), "file": wavg.AVERAGE_MODEL_FILE, "sha256": sha256_file(path)}
    if avg.mode == "ema":
        wavg.write_carry_state(avg, Path(out_dir) / wavg.AVERAGE_STATE_FILE, generation=generation)
        record["carried_from"] = carry_record if carried is not None else None
        record["restarted_from"] = carry_record if carried is None and carry_record is not None else None
    averaged = load_model_from_checkpoint(path, device=device)
    record.update(heldout_raw=heldout_raw, heldout_average=heldout_metrics(averaged, holdout, device),
                  **avg.l2_to(trainer.model))
    return record


def weight_average_outputs(out_dir: Path, avg: wavg.WeightAverage | None) -> dict[str, Any]:
    """The train manifest's outputs for the average (none with averaging off)."""
    if avg is None:
        return {}
    out = {wavg.AVERAGE_OUTPUT: input_ref(Path(out_dir) / wavg.AVERAGE_MODEL_FILE)}
    if avg.mode == "ema":
        out[wavg.AVERAGE_STATE_OUTPUT] = input_ref(Path(out_dir) / wavg.AVERAGE_STATE_FILE)
    return out


def schedule_period(settings: TrainSettings, phase_updates: int | None) -> int:
    """CosineAnnealingWarmRestarts T_0 for the requested schedule."""
    if settings.lr_schedule == "flat":
        return 10**9
    if phase_updates is None:
        raise ValueError("lr_schedule cosine-phase needs the phase's planned updates")
    return max(1, int(phase_updates) - int(settings.warmup_steps))


def trainer_kwargs(settings: TrainSettings, *, phase_updates: int | None = None) -> dict[str, Any]:
    settings.validate_loss_weights()  # also covers direct build_trainer callers
    settings.validate_policy_target_temp()
    floor = settings.lr if settings.lr_floor is None else settings.lr_floor
    return {
        "optimizer": settings.optimizer, "weight_decay_mode": settings.weight_decay_mode,
        "matrix_optimizer_scope": settings.matrix_optimizer_scope,
        "grad_clip_mode": settings.realised_grad_clip(), "zclip_max_norm": settings.zclip_max_norm,
        **{k: getattr(settings, k) for k in (*AURORA_KNOBS, *SPLIT_KNOBS) if getattr(settings, k) is not None},
        **{k: getattr(settings, k) for k in SPLIT_SETTINGS if getattr(settings, k) != LEVER_OFF_SETTINGS[k]},
        "feature_dropout_p": 0.0, "fdp_king_safety": 0.0, "fdp_pins": 0.0, "fdp_pawns": 0.0,
        "fdp_mobility": 0.0, "fdp_outposts": 0.0, "resid_channel_dropout": 0.0,
        "resid_channel_balance_weight": 0.0, "rebuild_sf_targets": False, "sf_policy_sparse_ce": False,
        "rebuild_categorical_target": False, "swa_start": -1, "accum_steps": int(settings.accum_steps),
        "w_policy": settings.w_policy, "w_wdl": settings.w_wdl,
        "w_soft": float(settings.w_soft), "w_future": float(settings.w_future),
        "w_sf_own": 0.0, "w_sf_own_regret": 0.0,
        "w_sf_policy_floor": 0.0, "w_sf_shape": 0.0, "w_sf_move": 0.0,
        # The sf_eval term's weight is the short-term value target's: the scratch loop has no Stockfish value
        # label, and with w_short_value > 0 the batch carries short_value_t, which compute_loss trains that head on.
        "w_sf_eval": float(settings.w_short_value),
        "w_categorical": 0.0, "w_volatility": 0.0, "w_sf_volatility": 0.0,
        "w_moves_left": float(settings.w_moves_left),
        "policy_target_temp": settings.policy_target_temp, "soft_policy_min_tv": 0.0,
        "sf_wdl_frac": 0.0, "search_wdl_frac": settings.search_wdl_frac(),
        "sf_wdl_conf_power": 0.0, "sf_wdl_draw_scale": 1.0, "sf_wdl_temperature": 1.0,
        "sf_search_dampen_sf_low": 0.0, "sf_search_dampen_sf_high": 0.0,
        "use_adjusted_wdl_target": False, "wdl_terminal_outcome_plies": 0,
        "wdl_terminal_outcome_sf_frac": 0.0, "moves_left_max_plies": 450.0,
        "use_compile": False, "prefetch_batches": False, "prefetch_split_timing": False,
        "device": settings.device, "use_amp": settings.use_amp,
        "lr": settings.lr, "lr_eta_min": floor, "warmup_steps": settings.warmup_steps,
        "warmup_lr_start": settings.warmup_start, "lr_schedule": "cosine",
        "lr_T0": (schedule_period(settings, phase_updates)
                  if settings.lr_schedule == "flat" or phase_updates is not None else 10**9),
        "lr_T_mult": 1, "mirror_prob": settings.mirror_prob,
    }


def _plain(v: Any) -> Any:
    """A JSON-ready, comparable copy of one param-group value."""
    import torch

    if torch.is_tensor(v):
        return v.detach().cpu().tolist()
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return repr(v)


def group_hparams(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """EVERY param-group key a restore replaces, except the ones the checkpoint
    legitimately owns (params, lr, initial_lr, SODA's step: the Trainer's
    ``_CHECKPOINT_OWNED_GROUP_KEYS``). ``Optimizer.load_state_dict`` swaps
    each group dict wholesale, so anything narrower lets a key change unseen
    (the Aurora polar knobs did, 2026-11-20 review of #1426)."""
    from chess_anti_engine.train.trainer import _CHECKPOINT_OWNED_GROUP_KEYS

    return [{k: _plain(v) for k, v in sorted(g.items()) if k not in _CHECKPOINT_OWNED_GROUP_KEYS} for g in groups]


def optimizer_hparams(trainer: Any) -> dict[str, Any]:
    """The optimizer hyperparameters a restore can carry, read off the live
    trainer (scheduler + param groups), JSON-ready."""
    sched = trainer._scheduler
    return {
        "peak_lr": float(trainer._peak_lr),
        "base_lrs": [float(v) for v in getattr(sched, "base_lrs", [])],
        "lr_floor": float(getattr(sched, "eta_min", float("nan"))),
        "groups": group_hparams(trainer.opt.param_groups),
    }


def group_key_diff(configured: list[dict[str, Any]], checkpoint: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per (group, key) whose value differs or exists on one side only."""
    out: list[dict[str, Any]] = []
    for i, (want, have) in enumerate(zip(configured, checkpoint, strict=True)):
        for k in sorted(set(want) | set(have)):
            a, b = want.get(k, "<absent>"), have.get(k, "<absent>")
            if not _close(a, b):
                out.append({"group": i, "key": k, "configured": a, "checkpoint": b})
    return out


# The per-group table that says which optimizer setup actually ran. Read off
# the live param groups (never the flags); compared against a checkpoint's
# saved groups by param_group_table_of.
TABLE_KEYS = ("lr", "betas", "eps", "weight_decay", "aurora_momentum", "aurora_nesterov", "aurora_pp_iterations",
              "aurora_pp_beta", "aurora_polar_steps", "aurora_polar_method", "aurora_polar_dtype",
              "aurora_polar_safety", "aurora_uw_floor", "aurora_wide_polar", "aux_optimizer")


def _group_class(g: dict[str, Any], optimizer_class: str) -> str:
    if "use_aurora" in g:
        return "aurora" if g["use_aurora"] else str(g.get("aux_optimizer", "adamw"))
    if "use_muon" in g:
        return "muon" if g["use_muon"] else str(g.get("aux_optimizer", "adamw"))
    return optimizer_class


def param_group_table_of(groups: list[dict[str, Any]], optimizer_class: str = "unknown") -> list[dict[str, Any]]:
    """One row per param group: count, class and every TABLE_KEYS value present."""
    return [{"params": len(g["params"]), "class": _group_class(g, optimizer_class),
             **{k: _plain(g[k]) for k in TABLE_KEYS if k in g}} for g in groups]


def param_group_table(trainer: Any) -> list[dict[str, Any]]:
    return param_group_table_of(trainer.opt.param_groups, type(trainer.opt).__name__)


def tables_match(a: list[dict[str, Any]], b: list[dict[str, Any]], *, rel_lr: float = 1e-6) -> list[str]:
    """Differences between two param-group tables (lr compared at rel_lr)."""
    if len(a) != len(b):
        return [f"{len(a)} groups vs {len(b)}"]
    out = []
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        for k in sorted(set(x) | set(y)):
            u, v = x.get(k, "<absent>"), y.get(k, "<absent>")
            same = (math.isclose(float(u), float(v), rel_tol=rel_lr, abs_tol=0.0)
                    if k == "lr" and isinstance(u, float) and isinstance(v, float) else _close(u, v))
            if not same:
                out.append(f"group {i} {k}: {u!r} vs {v!r}")
    return out


def realised_optimizer(trainer: Any) -> dict[str, Any]:
    out = optimizer_hparams(trainer)
    out["param_group_lr"] = [float(g["lr"]) for g in trainer.opt.param_groups]
    out["optimizer_class"] = type(trainer.opt).__name__
    out["param_group_table"] = param_group_table(trainer)
    sched = trainer._scheduler
    out["lr_schedule"] = {"class": type(sched).__name__, "T_0": getattr(sched, "T_0", None),
                          "eta_min": getattr(sched, "eta_min", None),
                          "group_eta_min": [float(v) for v in getattr(sched, "group_eta_min", [])] or None,
                          "warmup_steps": int(getattr(trainer, "_warmup_steps", 0))}
    # Read at phase end: initialized + a filled buffer are the direct evidence the clip ran
    # (zclip is a no-op until `initialized`, after its 25 warm-up norms).
    out["grad_clip"] = {"mode": str(trainer.grad_clip_mode),
                        "zclip_max_norm": getattr(trainer.zclip, "max_grad_norm", None),
                        "zclip_warmup_steps": int(getattr(trainer.zclip, "warmup_steps", 0)),
                        "zclip_initialized": bool(getattr(trainer.zclip, "initialized", False)),
                        "zclip_buffer_len": len(getattr(trainer.zclip, "buffer", None) or [])}
    return out


def resolve_optimizer_hparams(settings: TrainSettings, checkpoint: Path | None) -> TrainSettings:
    """Fill every unset Aurora knob (and grad_clip) from ``checkpoint``'s saved
    optimizer when ``optimizer_hparams_source`` is "init-checkpoint".

    The checkpoint must hold the Trainer's Aurora layout (four groups: matrix,
    matrix no-decay, aux decay, aux no-decay); its matrix-LR multiplier is the
    matrix group's lr over the aux decay group's. Keys this source does not
    carry over (AdamW betas / eps, Aurora momentum / Nesterov / safety / uw
    floor, aux_optimizer, aurora_wide_polar) must already equal what the Trainer
    builds by default, else this refuses. Explicitly set knobs win and are recorded as such.
    """
    import dataclasses

    import torch

    if settings.optimizer_hparams_source == "trainer":
        return settings
    if checkpoint is None:
        raise ValueError("optimizer_hparams_source init-checkpoint needs an init checkpoint (a random init has no "
                         "optimizer to reproduce)")
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False, mmap=True)
    groups = (payload.get("opt") or {}).get("param_groups") if isinstance(payload.get("opt"), dict) else None
    flags = [g.get("use_aurora") for g in groups or []]
    if not groups or flags[:4] != [True, False, False, False]:
        raise ValueError(f"{checkpoint}: optimizer param groups are not the Trainer's Aurora layout "
                         f"(use_aurora {flags}); nothing to reproduce from")
    fixed = {"betas": [0.9, 0.95], "eps": 1e-8, "aurora_momentum": 0.95, "aurora_nesterov": True,
             "aurora_polar_safety": 1.01, "aurora_uw_floor": 0.0}
    bad = {k: _plain(groups[0].get(k)) for k, v in fixed.items() if not _close(_plain(groups[0].get(k)), v)}
    if bad:
        raise ValueError(f"{checkpoint}: optimizer keys this source does not carry over differ from the Trainer's {fixed}: "
                         f"{bad}; the setup is not reproducible")
    on = sorted({k for g in groups for k in ("aux_optimizer", "aurora_wide_polar") if g.get(k)})
    if on:
        raise ValueError(f"{checkpoint}: its optimizer was built with {on}, which this source does not carry over; use "
                         "optimizer_hparams_source trainer and set every knob")
    mat, aux = groups[0], groups[2]
    found: dict[str, Any] = {k: _plain(mat[k]) for k in AURORA_KNOBS}
    # A keyword update, not subscript writes: tests/test_construction_only_config_keys.py reads
    # `x["<yaml key>"]` as a config read, and these are the checkpoint's group values, not the yaml's.
    found.update(matrix_lr_multiplier=float(mat["lr"]) / float(aux["lr"]),
                 matrix_weight_decay=float(mat["weight_decay"]), aux_weight_decay=float(aux["weight_decay"]))
    scope = checkpoint_matrix_scope(payload, checkpoint)
    if settings.matrix_optimizer_scope != "default" and settings.matrix_optimizer_scope != scope \
            and not _same_split(payload, settings.matrix_optimizer_scope, scope):
        raise ValueError(f"--matrix-optimizer-scope {settings.matrix_optimizer_scope} differs from {checkpoint}'s "
                         f"split ({scope}); the init-checkpoint source reproduces the checkpoint's")
    zc = payload.get("zclip")
    # The CHECKPOINT's clip-mode field (Trainer.save writes it), read through a constant so the
    # construction-only key scan does not take it for a yaml read of `grad_clip_mode`.
    found["grad_clip"] = str(payload.get(_CHECKPOINT_CLIP_FIELD) or ("zclip" if isinstance(zc, dict) else "none"))
    filled = {k: v for k, v in found.items() if getattr(settings, k) is None}
    explicit = sorted(k for k in found if getattr(settings, k) is not None)
    if settings.matrix_optimizer_scope != "default":
        scope = settings.matrix_optimizer_scope  # equal to, or the same split as, the derived one
    found["matrix_optimizer_scope"] = scope
    if settings.matrix_optimizer_scope != scope:  # "default" given, the checkpoint's derived scope differs
        filled["matrix_optimizer_scope"] = scope
    elif scope != "default":
        explicit.append("matrix_optimizer_scope")
    record = {"source": str(checkpoint), "checkpoint_values": found, "filled": sorted(filled),
              "explicit": sorted(explicit)}
    out = dataclasses.replace(settings, **filled, optimizer_hparams_resolved=record)
    out.validate()
    return out


def _wrap_agnostic(name: str) -> str:
    return name.replace("_orig_mod.", "").removeprefix("module.")


def checkpoint_matrix_scope(payload: dict[str, Any], checkpoint: Path) -> str:
    """The canonical ``matrix_optimizer_scope`` whose Aurora filter selects
    exactly the checkpoint's matrix groups (groups 0 and 1), from its
    ``opt_param_names`` manifest and its weights' shapes. Refused when the
    manifest is absent or no canonical scope (or more than one) matches."""
    from chess_anti_engine.train.trainer import _matrix_optimizer_filter

    names = payload.get("opt_param_names")
    groups = payload["opt"]["param_groups"]
    sizes = [len(g["params"]) for g in groups]
    if not names or len(names) != sum(sizes):
        raise ValueError(f"{checkpoint}: no usable opt_param_names manifest, so the matrix scope its optimizer "
                         "used cannot be derived; pass --matrix-optimizer-scope and --init-optimizer-state "
                         "checkpoint, whose layout check compares names")
    shapes = {_wrap_agnostic(k): tuple(v.shape) for k, v in payload["model"].items() if hasattr(v, "shape")}
    matrix = set(names[: sizes[0] + sizes[1]])

    class _P:  # the filter reads only .ndim
        def __init__(self, ndim: int) -> None:
            self.ndim = ndim

    hits = []
    for scope in MATRIX_OPTIMIZER_SCOPES:
        keep = _matrix_optimizer_filter(scope, include_embed_default=False)
        chosen = {n for n in names if keep(n, _P(len(shapes.get(n, ()))))}  # pyright: ignore[reportArgumentType]
        if chosen == matrix:
            hits.append(scope)
    if not hits:
        raise ValueError(f"{checkpoint}: no canonical matrix scope ({list(MATRIX_OPTIMIZER_SCOPES)}) selects its "
                         f"{len(matrix)} matrix-group parameters; the split is not reproducible from a scope name")
    # Several scopes can select the same set on a model without (say) a separate v_proj; they then
    # build the same split, so the first (canonical order) stands for all of them.
    return hits[0]


def _same_split(payload: dict[str, Any], a: str, b: str) -> bool:
    """Whether scopes ``a`` and ``b`` select the same matrices on the checkpoint's model."""
    from chess_anti_engine.train.trainer import _matrix_optimizer_filter

    shapes = {_wrap_agnostic(k): len(tuple(v.shape)) for k, v in payload["model"].items() if hasattr(v, "shape")}

    class _P:
        def __init__(self, ndim: int) -> None:
            self.ndim = ndim

    pick = [{n for n in shapes if _matrix_optimizer_filter(sc, include_embed_default=False)(
        n, _P(shapes[n]))} for sc in (a, b)]  # pyright: ignore[reportArgumentType]
    return pick[0] == pick[1]


def check_built_split(trainer: Any, checkpoint: Path) -> dict[str, Any]:
    """Refuse unless the BUILT optimizer's groups hold exactly the checkpoint's
    parameters, group by group, in order (``--optimizer-hparams-source
    init-checkpoint`` claims the checkpoint's split; this is the proof)."""
    import torch

    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False, mmap=True)
    names = payload.get("opt_param_names")
    sizes = [len(g["params"]) for g in payload["opt"]["param_groups"]]
    mine = [len(g["params"]) for g in trainer.opt.param_groups]
    built = trainer._optimizer_param_names()
    if names is None or built is None or list(names) != list(built) or sizes != mine:
        raise ValueError(f"optimizer_hparams_source init-checkpoint: the built optimizer groups (sizes {mine}) "
                         f"are not {checkpoint}'s split (sizes {sizes}); match --matrix-optimizer-scope to it")
    return {"group_sizes": mine, "names_equal": True}


def _close(a: Any, b: Any) -> bool:
    import math as _m

    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float):
        return (_m.isnan(a) and _m.isnan(b)) or _m.isclose(a, b, rel_tol=1e-9, abs_tol=0.0)
    return type(a) is type(b) and a == b if isinstance(a, bool) or isinstance(b, bool) else a == b


def _hparam_diff(want: dict[str, Any], have: dict[str, Any]) -> dict[str, Any]:
    return {k: {"checkpoint": have.get(k), "requested": want[k]} for k in want if not _close(want[k], have.get(k))}


def _resolve_group_diff(trainer: Any, configured: list[dict[str, Any]], settings: TrainSettings,
                        what: str) -> dict[str, Any]:
    """Refuse, reapply (configured) or adopt (checkpoint) after a restore; verify the outcome."""
    diff = group_key_diff(configured, group_hparams(trainer.opt.param_groups))
    resolution = None
    if diff:
        if settings.reapply_optimizer_hparams:
            trainer._reapply_configured_param_group_hparams()
            resolution = "configured"
            left = group_key_diff(configured, group_hparams(trainer.opt.param_groups))
            if left:
                raise RuntimeError(f"re-applying the configured group hyperparameters left differences: {left}")
        elif settings.adopt_checkpoint_optimizer_hparams:
            resolution = "checkpoint"
        else:
            lines = "; ".join(f"group {d['group']} {d['key']}: configured {d['configured']!r} vs checkpoint "
                              f"{d['checkpoint']!r}" for d in diff)
            raise ValueError(f"{what}: the checkpoint's optimizer param-group hyperparameters differ from this "
                             f"run's configured ones ({lines}); restoring would silently replace them. Pass "
                             "--reapply-optimizer-hparams to use the configured values or "
                             "--adopt-checkpoint-optimizer-hparams to keep the checkpoint's")
    return {"group_differed": diff, "group_resolution": resolution,
            "group_hparams_realised": group_hparams(trainer.opt.param_groups)}


def continue_optimizer(trainer: Any, checkpoint: Path, settings: TrainSettings) -> dict[str, Any]:
    """``trainer.load(exact_resume=True)`` restores the checkpoint's optimizer
    hyperparameters along with its moments, so the requested ``--lr`` /
    ``--lr-floor`` / weight decay would be silently ignored. Refuse any
    difference, or with ``reapply_optimizer_hparams`` re-apply the requested
    values (schedule phase kept). Returns what was compared and done."""
    requested = optimizer_hparams(trainer)
    trainer.load(checkpoint, exact_resume=True)
    restored = optimizer_hparams(trainer)
    want = {k: requested[k] for k in ("peak_lr", "lr_floor")}
    diff = _hparam_diff(want, restored)
    if diff and not settings.reapply_optimizer_hparams:
        raise ValueError(f"--optimizer-state continue: the checkpoint's optimizer hyperparameters differ from the "
                         f"requested ones {json.dumps(diff, default=str)}; restoring would silently ignore them. "
                         "Pass --reapply-optimizer-hparams to apply the requested values, or request the "
                         "checkpoint's")
    if diff:
        trainer.set_peak_lr(float(settings.lr))  # base_lrs, active lr and _peak_lr, phase preserved
        if hasattr(trainer._scheduler, "eta_min"):
            trainer._scheduler.eta_min = float(requested["lr_floor"])
        left = _hparam_diff(want, optimizer_hparams(trainer))
        if left:
            raise RuntimeError(f"re-applying optimizer hyperparameters left differences: {left}")
    groups = _resolve_group_diff(trainer, requested["groups"], settings, "--optimizer-state continue")
    return {"differed": diff, "reapplied": bool(diff), **groups}


UNRECOGNISED_OPTIMIZER = "unrecognised"


def _optimizer_family(param_groups: list[dict[str, Any]]) -> str | None:
    """The optimizer a saved state was written by, from its param-group keys.

    One of the Trainer's optimizers (aurora, muon, nadamw, adamw, soap);
    ``UNRECOGNISED_OPTIMIZER`` for groups none of them writes; None only when
    the state has no groups to read (``_ChainedOptimizer`` omits them -- its
    layout is then compared by parameter names instead). Aurora/Muon are
    detected by a group that USES the matrix optimizer: their branch groups
    carry ``use_aurora: False`` / ``use_muon: False`` in either optimizer.
    """
    if not param_groups:
        return None
    keys = set().union(*(set(g) for g in param_groups))
    if any(g.get("use_aurora") for g in param_groups):
        return "aurora"
    if any(g.get("use_muon") for g in param_groups):
        return "muon"
    if "momentum_decay" in keys:
        return "nadamw"
    if "precondition_frequency" in keys or "shampoo_beta" in keys:
        return "soap"
    if "amsgrad" in keys:
        return "adamw"
    return UNRECOGNISED_OPTIMIZER


def check_init_optimizer_source(payload: dict[str, Any], checkpoint: Path, settings: TrainSettings) -> None:
    """The settings-only refusals of --init-optimizer-state checkpoint (no
    optimizer state; a different optimizer type than requested). Also run by
    the loop driver before pinning."""
    missing = [k for k in ("opt", "scheduler") if k not in payload]
    if missing or not isinstance(payload.get("opt"), dict) or not payload["opt"].get("state"):
        raise ValueError(f"--init-optimizer-state checkpoint: {checkpoint} has no optimizer state "
                         f"(missing {missing or ['opt.state (empty)']}); use --init-optimizer-state fresh")
    family = _optimizer_family(payload["opt"].get("param_groups") or [])
    want = str(settings.optimizer).lower()
    if family == UNRECOGNISED_OPTIMIZER:
        raise ValueError(f"--init-optimizer-state checkpoint: {checkpoint}'s optimizer state has param groups no "
                         "Trainer optimizer writes, so it cannot be matched to --optimizer "
                         f"{settings.optimizer}; use --init-optimizer-state fresh")
    if family is not None and family != ("nadamw" if want in ("nadam", "nadamw") else want):
        raise ValueError(f"--init-optimizer-state checkpoint: {checkpoint}'s optimizer state was written by "
                         f"{family}, not the requested --optimizer {settings.optimizer}")


def preflight_init_optimizer(checkpoint: Path, settings: TrainSettings) -> None:
    """Header read for the pre-pin check: mmap'd, nothing materialised."""
    import torch

    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False, mmap=True)
    check_init_optimizer_source(payload, checkpoint, settings)


def init_optimizer_from_checkpoint(trainer: Any, checkpoint: Path, settings: TrainSettings) -> dict[str, Any]:
    """Load the init checkpoint's weights AND optimizer moments into a freshly
    built trainer (``--init-optimizer-state checkpoint``, generation 1).

    Refused loudly when the checkpoint carries no optimizer/scheduler state,
    when its parameter layout differs from this trainer's (optimizer type or
    ``--matrix-optimizer-scope``), or -- unless ``reapply_optimizer_hparams`` --
    when its per-group hyperparameters differ from the requested ones. The
    checkpoint's per-group lr and scheduler are its own run's schedule state and
    are not adopted: the requested schedule's lr is put back on every group.
    """
    import torch

    payload = torch.load(str(checkpoint), map_location=trainer.device, weights_only=False)
    check_init_optimizer_source(payload, checkpoint, settings)
    names = trainer._optimizer_param_names()
    ck_names = payload.get("opt_param_names")
    sizes = [len(g["params"]) for g in payload["opt"]["param_groups"]]
    mine = [len(g["params"]) for g in trainer.opt.param_groups]
    if ck_names is None or names is None or list(ck_names) != list(names) or sizes != mine:
        raise ValueError(f"--init-optimizer-state checkpoint: {checkpoint}'s optimizer parameter layout (group sizes "
                         f"{sizes}, names {'absent' if ck_names is None else 'compared'}) is not this trainer's "
                         f"(group sizes {mine}); match --optimizer and --matrix-optimizer-scope to the run that "
                         "wrote it")
    load_weights(trainer, checkpoint)
    configured = group_hparams(trainer._configured_param_group_hparams)
    want_lr = [float(g["lr"]) for g in trainer.opt.param_groups]  # the schedule's current (warmup) lr
    base_lrs = [float(v) for v in getattr(trainer._scheduler, "base_lrs", want_lr)]  # its peak per group
    try:
        trainer.opt.load_state_dict(payload["opt"])
    except (ValueError, KeyError) as exc:
        raise ValueError(f"--init-optimizer-state checkpoint: cannot load {checkpoint}'s optimizer state into "
                         f"{settings.optimizer}: {exc}") from exc
    checkpoint_lr = [float(g["lr"]) for g in trainer.opt.param_groups]
    # The clip's EMA is part of "continue the SL run's optimizer" only when the
    # clip is on; load_zclip_state refuses (False) a missing or poisoned state.
    zclip_restored = bool(trainer.grad_clip_mode == "zclip" and trainer.load_zclip_state(payload.get("zclip")))
    groups = _resolve_group_diff(trainer, configured, settings, "--init-optimizer-state checkpoint")
    for g, lr, base in zip(trainer.opt.param_groups, want_lr, base_lrs, strict=True):
        g["lr"] = lr
        if "initial_lr" in g:
            g["initial_lr"] = base  # scheduler bookkeeping: the peak, not the warmup-start lr
    steps = [int(v["step"].item()) if torch.is_tensor(v["step"]) else int(v["step"])
             for v in trainer.opt.state.values() if isinstance(v, dict) and "step" in v]
    sched = payload["scheduler"]
    return {"source": str(checkpoint), "state_entries": len(trainer.opt.state),
            "state_step_min": min(steps) if steps else None, "state_step_max": max(steps) if steps else None,
            "checkpoint_param_group_lr": checkpoint_lr, "param_group_lr_set": want_lr,
            **groups, "reapplied": groups["group_resolution"] == "configured",
            "not_adopted": ["scheduler", "per-group lr", "trainer step",
                            *(["zclip state"] if not zclip_restored else [])],
            "zclip_state_restored": zclip_restored,
            "scheduler_not_restored": {"checkpoint_peak_lr": payload.get("peak_lr"),
                                       "checkpoint_last_epoch": sched.get("last_epoch") if isinstance(sched, dict) else None}}


def build_trainer(model_config: Any, settings: TrainSettings, *, log_dir: Path | None,
                  phase_updates: int | None = None) -> Any:
    if settings.lr_schedule != "flat" and phase_updates is None:
        # trainer_kwargs alone (the driver's range check) tolerates it; a real Trainer must not run flat
        # while the settings record a decay.
        raise ValueError(f"lr_schedule {settings.lr_schedule} needs phase_updates to build a Trainer")
    from chess_anti_engine.model import build_model
    from chess_anti_engine.train import Trainer

    trainer = Trainer(build_model(model_config), model_config=model_config, log_dir=log_dir,
                      **trainer_kwargs(settings, phase_updates=phase_updates))
    if settings.lr_schedule == "cosine-phase":
        install_group_floor_cosine(trainer, settings)
    return trainer


def install_group_floor_cosine(trainer: Any, settings: TrainSettings) -> None:
    """Replace the Trainer's cosine (one scalar ``eta_min`` for every group,
    which would decay the Aurora group to the AdamW floor) with the same cosine
    whose floor is per group: ``lr_floor * group_base / lr``, so every group's
    lr keeps its ratio to the others throughout (the SL base ended at
    [6e-5, 3e-6], ratio 20, as it started)."""
    import math

    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

    if settings.lr_floor is None:  # validate(): cosine-phase needs an lr_floor below lr
        raise ValueError("lr_schedule cosine-phase needs an lr_floor")
    lr_floor = float(settings.lr_floor)
    ratio = lr_floor / float(settings.lr)
    old = trainer._scheduler

    class GroupFloorCosine(CosineAnnealingWarmRestarts):
        def __init__(self, opt: Any, *, T_0: int, floor_ratio: float) -> None:
            self.floor_ratio = float(floor_ratio)
            super().__init__(opt, T_0=T_0, eta_min=lr_floor)

        @property
        def group_eta_min(self) -> list[float]:
            return [float(b) * self.floor_ratio for b in self.base_lrs]

        def get_lr(self) -> list[float]:  # pyright: ignore[reportIncompatibleMethodOverride]
            f = (1.0 + math.cos(math.pi * self.T_cur / self.T_i)) / 2.0
            return [m + (float(b) - m) * f for b, m in zip(self.base_lrs, self.group_eta_min, strict=True)]

    trainer._scheduler = GroupFloorCosine(trainer.opt, T_0=int(old.T_0), floor_ratio=ratio)
    trainer._set_initial_lrs()  # the new scheduler's first step put the peak back; warmup starts below it


def load_arch_config(checkpoint: Path) -> tuple[dict[str, Any], Any]:
    import torch

    from chess_anti_engine.uci.model_loader import model_config_from_arch

    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    arch = dict(payload["arch"])
    return arch, model_config_from_arch(arch)


def load_weights(trainer: Any, checkpoint: Path) -> None:
    import torch

    from chess_anti_engine.model import check_loop_arch
    from chess_anti_engine.train.trainer import align_compile_prefix

    payload = torch.load(str(checkpoint), map_location=trainer.device, weights_only=True)
    check_loop_arch(payload.get("arch"), trainer.model)
    trainer.model.load_state_dict(align_compile_prefix(payload["model"], reference=trainer.model.state_dict()),
                                  strict=True)


def _forward(model: Any, x: np.ndarray, device: str, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    import torch

    from chess_anti_engine.train.frozen_policy_anchor import primary_logits

    pols, wdls = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out = model(torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).float().to(device))
            pols.append(primary_logits(out).float().cpu().numpy())
            wdls.append(out["wdl"].float().cpu().numpy())
    if not pols:
        return np.zeros((0, 0), np.float32), np.zeros((0, 3), np.float32)
    return np.concatenate(pols), np.concatenate(wdls)


def _log_softmax_masked(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    z = np.where(mask, logits.astype(np.float64), -np.inf)
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def heldout_metrics(model: Any, rows: dict[str, np.ndarray], device: str) -> dict[str, Any]:
    """Policy CE to the stored target and policy entropy over rows that HAVE a
    policy target (``has_policy``: fast playout-cap rows are value-only);
    value NLL to the outcome over every row.

    Only when the rows carry the selected short-term value target (``w_short_value`` on:
    ``select_heldout_short_value_target``): also ``short_value_heldout``'s three keys. Otherwise the result is
    exactly the keys above."""
    out = _heldout_policy_value(model, rows, device)
    if SHORT_VALUE_BATCH_KEY in rows:
        out.update(short_value_heldout(model, rows, device))
    return out


def _heldout_policy_value(model: Any, rows: dict[str, np.ndarray], device: str) -> dict[str, Any]:
    n = int(rows["x"].shape[0])
    if n == 0:
        return {"rows": 0}
    pol, wdl = _forward(model, rows["x"], device)
    has = np.asarray(rows.get("has_policy", np.ones(n)), dtype=bool)
    mask = np.asarray(rows["legal_mask"])[has] > 0
    logp = _log_softmax_masked(pol[has], mask)
    p = np.where(mask, np.exp(logp), 0.0)
    target = np.asarray(rows["policy_target"], dtype=np.float64)[has]
    target /= target.sum(axis=1, keepdims=True)
    safe = np.where(mask, logp, 0.0)
    ce = -(target * safe).sum(axis=1)
    ent = -(p * safe).sum(axis=1)
    lw = wdl - wdl.max(axis=1, keepdims=True)
    lw = lw - np.log(np.exp(lw).sum(axis=1, keepdims=True))
    y = np.asarray(rows["wdl_target"]).astype(np.int64)
    nll = -lw[np.arange(n), y]
    nan = float("nan")
    return {"rows": n, "policy_rows": int(has.sum()),
            "policy_ce": float(ce.mean()) if ce.size else nan,
            "policy_entropy": float(ent.mean()) if ent.size else nan,
            "value_nll": float(nll.mean())}


def probe_drift(new: Any, old: Any, probe: dict[str, np.ndarray], device: str) -> dict[str, float | None]:
    """Value drift on all probe rows and policy drift on rows with known legal moves."""
    if int(probe["x"].shape[0]) == 0:
        return {"probe_rows": 0}
    pol_n, wdl_n = _forward(new, probe["x"], device)
    pol_o, wdl_o = _forward(old, probe["x"], device)
    mask = np.asarray(probe["legal_mask"]) > 0

    def q(w: np.ndarray) -> np.ndarray:
        e = np.exp(w - w.max(axis=1, keepdims=True))
        e /= e.sum(axis=1, keepdims=True)
        return e[:, 0] - e[:, 2]

    # Older fixed probes can contain Stockfish outcome rows with an empty
    # mask. They contribute to value drift, but have no policy distribution.
    valid = mask.any(axis=1)
    result: dict[str, float | None] = {
        "probe_rows": len(mask), "mean_abs_dq": float(np.abs(q(wdl_n) - q(wdl_o)).mean()),
        "policy_rows": int(valid.sum()), "policy_kl_prev_to_new": None, "top1_agree_prev": None,
    }
    if not valid.any():
        return result
    if not valid.all():
        pol_o, pol_n, mask = pol_o[valid], pol_n[valid], mask[valid]
    lo, ln = _log_softmax_masked(pol_o, mask), _log_softmax_masked(pol_n, mask)
    kl = np.where(mask, np.exp(lo) * (np.where(mask, lo, 0.0) - np.where(mask, ln, 0.0)), 0.0).sum(axis=1)
    top1 = np.where(mask, pol_n, -np.inf).argmax(axis=1) == np.where(mask, pol_o, -np.inf).argmax(axis=1)
    result["policy_kl_prev_to_new"] = float(kl.mean())
    result["top1_agree_prev"] = float(top1.mean())
    return result


SNAPSHOTS = "snapshots"
SNAPSHOT_RECORD = "snapshot.json"
RESUME_TRAINER = "resume_trainer.pt"
RESUME_STATE = "resume_state.pt"
_RESUME_FILES = (RESUME_TRAINER, RESUME_STATE)


def snapshot_dir(out_dir: Path, update: int) -> Path:
    return Path(out_dir) / SNAPSHOTS / f"step_{int(update)}"


def _rng_states(device: str) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {"numpy_global": np.random.get_state(), "torch_cpu": torch.get_rng_state()}
    if str(device).startswith("cuda"):
        out["torch_cuda"] = torch.cuda.get_rng_state_all()
    return out


def _set_rng_states(states: dict[str, Any]) -> None:
    import torch

    np.random.set_state(states["numpy_global"])
    torch.set_rng_state(states["torch_cpu"])
    if "torch_cuda" in states:
        torch.cuda.set_rng_state_all(states["torch_cuda"])


def _snapshot_checksum(record: dict[str, Any]) -> str:
    """Bind the attempt key and update to the file hashes before either can drive selection."""
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_snapshot(*, out_dir: Path, update: int, trainer: Any, arch: dict[str, Any], sampler: ScheduledSampler,
                   anchor: ReferenceAnchor | None, chunks: list[dict[str, Any]], measure: Callable[[], dict[str, Any]],
                   resume_key: str, sibling: Any = None, value_head: Any = None,
                   averager: Any = None, graphs: Any = None, resume_files: bool = True) -> dict[str, Any]:
    """Write ``train/snapshots/step_<update>/`` mid-phase. Nothing here touches
    the training that continues afterwards (the RNG streams are saved first and
    the measurements run under ``fork_rng``).

    Kept: ``model.pt`` (weights + arch only, loadable by every checkpoint loader
    including the arena's) and ``metrics.json`` (``measure()``: held-out CE /
    entropy / value NLL, probe drift vs the phase's init model, realised lr).
    Transient, for resuming a killed phase from here: ``resume_trainer.pt``
    (``Trainer.save``: weights, optimizer, scheduler, step) and
    ``resume_state.pt`` (sampler cursor / served rows / the mirror rule each
    served batch carried / RNG streams, anchor counters, the trainer metrics of
    the chunks so far). Only the newest
    snapshot keeps them, and sealing the stage removes them. ``snapshot.json``
    is written LAST: a step dir without it is incomplete and is redone.

    ``resume_files=False`` (a job whose supervisor never resumes a partial phase: it moves it aside) writes neither
    transient file, and ``snapshot.json`` then has no ``resume_format`` / ``resume_sha256``. The kept files and the
    training that continues are the same; such a snapshot is never resumable (``resumable_snapshot`` skips a step
    without its resume files), so a rerun of the phase starts from its first update.
    """
    import torch

    from chess_anti_engine.train.trainer import strip_compile_prefix

    d = snapshot_dir(out_dir, update)
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    rng = _rng_states(str(trainer.device)) if resume_files else None
    weights = d / MODEL_FILE
    tmp = d / f".{MODEL_FILE}.tmp"
    torch.save({"model": strip_compile_prefix(trainer.model.state_dict()), "arch": arch}, str(tmp))
    tmp.replace(weights)
    devices = [torch.cuda.current_device()] if str(trainer.device).startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
        metrics = {"update": int(update), "trainer_step": int(trainer.step), **measure()}
    write_json_atomic(d / "metrics.json", metrics)
    if not resume_files:
        kept: dict[str, Any] = {"update": int(update), "resume_key": resume_key,
                                "files": {name: input_ref(d / name) for name in (MODEL_FILE, "metrics.json")}}
        kept["record_sha256"] = _snapshot_checksum(kept)
        write_json_atomic(d / SNAPSHOT_RECORD, kept)
        print(f"[simple_rl] snapshot step_{int(update)}: no resume files (resume_files=False: the supervisor never "
              "resumes a partial phase)", flush=True)
        return {**kept, "metrics": metrics}
    trainer.save(d / RESUME_TRAINER)
    torch.save({"resume_key": resume_key, "update": int(update), "cursor": int(sampler.cursor),
                "served": list(sampler.served), "served_sl": list(sampler.served_sl),
                # The seal's mirror evidence (config.realised.mirror_rule, summary.mirror.served_batches_by_rule)
                # is read off served_rules: a resume restores it, so it covers the batches served before the kill.
                "served_rules": list(sampler.served_rules),
                "drawn_rows": int(sampler.drawn_rows), "realised_sl_rows": int(sampler.realised_sl_rows),
                "sampler_rng": sampler.rng.bit_generator.state, "rng": rng, "chunks": chunks,
                "anchor": None if anchor is None else {k: getattr(anchor, k) for k in _ANCHOR_COUNTERS},
                "sibling": None if sibling is None else sibling.state(),
                # Only with the value-head step scale on, so the default path's resume state is unchanged.
                **({} if value_head is None else {"value_head_lr": value_head.state()}),
                # Likewise only with weight averaging on: the running sum / EMA as of this update (float64, CPU).
                **({} if averager is None else {"weight_average": averager.state()}),
                # And only with recorded passes: the counts that the summary reports for the whole phase.
                **({} if graphs is None else {"cuda_graphs": graph_counts(graphs, averager)})},
               str(d / RESUME_STATE))
    # Complete the record only after both saves. These two hashes describe temporary files,
    # separate from the model and metrics that the final train manifest will seal.
    record = {"update": int(update), "resume_key": resume_key,
              "resume_format": "sha256-v1", "resume_sha256": {name: sha256_file(d / name) for name in _RESUME_FILES},
              "files": {name: input_ref(d / name) for name in (MODEL_FILE, "metrics.json")}}
    record["record_sha256"] = _snapshot_checksum(record)
    write_json_atomic(d / SNAPSHOT_RECORD, record)
    for other in Path(out_dir, SNAPSHOTS).glob("step_*"):
        if other != d:
            for name in _RESUME_FILES:
                (other / name).unlink(missing_ok=True)
    return {**record, "metrics": metrics}


def graph_counts(graphs: Any, averager: Any) -> dict[str, Any]:
    """The updates of the phase that were recorded, replayed and run plainly, of the pass and of the average."""
    return {**graphs.counts, **({} if averager is None else {"average": dict(averager.replays)})}


def check_sealed_snapshot_record(d: Path, *, resume_files: bool) -> dict[str, Any]:
    """``snapshot.json`` of a sealed phase's snapshot ``d``, checked against how the phase was run: its checksum, step
    and resume key, and its resume-file digests present (``resume_files``: every phase written since 2026-12-15) or
    absent (a phase run with ``train_generation(resume_files=False)``). Either way no resume file is left: the seal
    removes them. Raises ValueError."""
    d = Path(d)
    record = json.loads((d / SNAPSHOT_RECORD).read_text())
    if (not isinstance(record, dict) or record.get("record_sha256") != _snapshot_checksum(record)
            or d.name != f"step_{record.get('update')}" or not record.get("resume_key")):
        raise ValueError(f"{d}: snapshot record checksum, step or resume key")
    if resume_files:
        hashes = record.get("resume_sha256")
        if record.get("resume_format") != "sha256-v1" or not isinstance(hashes, dict) or set(hashes) != set(_RESUME_FILES):
            raise ValueError(f"{d}: snapshot record without its resume-file digests")
    elif {"resume_format", "resume_sha256"} & set(record):
        raise ValueError(f"{d}: snapshot record names resume files the phase was not to write")
    left = [name for name in _RESUME_FILES if (d / name).exists() or (d / name).is_symlink()]
    if left:
        raise ValueError(f"{d}: resume files {left} after the seal")
    return record


_ANCHOR_COUNTERS = ("rows", "forwards", "policy_kl_sum", "wdl_kl_sum")


def resumable_snapshot(out_dir: Path, resume_key: str | list[str]) -> int | None:
    """The newest COMPLETE snapshot of an unsealed attempt with this exact
    resume key (same settings, inputs and batch plan; or any of a list of keys)
    whose resume files are still present; None when the phase must start from
    its first update."""
    keys = {resume_key} if isinstance(resume_key, str) else set(resume_key)
    best = None
    complete = [d for d in Path(out_dir, SNAPSHOTS).glob("step_*") if (d / SNAPSHOT_RECORD).is_file()]
    for i, d in enumerate(sorted(complete, key=lambda p: int(p.name.split("_")[1]), reverse=True)):
        present = [(d / name).is_file() for name in _RESUME_FILES]
        # A seal prunes both files. After a newer snapshot commits, a kill between the
        # two unlinks can also leave a single file on an older step.
        if not any(present) or (i and not all(present)):
            continue
        data = json.loads((d / SNAPSHOT_RECORD).read_text())
        # Before selecting by key: the caller removes even a different attempt's
        # snapshots. A damaged record must not look like a stale plan.
        _verify_resume_files(d, data)
        if all(present) and data.get("resume_key") in keys and best is None:
            best = int(data["update"])
    return best


def _verify_resume_files(d: Path, record: dict[str, Any]) -> None:
    """Detect changes after save. Old snapshots have no checksums and retain their semantic checks."""
    if not {"resume_format", "resume_sha256", "record_sha256"}.intersection(record):
        return
    hashes = record.get("resume_sha256")
    if (record.get("resume_format") != "sha256-v1" or not isinstance(hashes, dict)
            or set(hashes) != set(_RESUME_FILES) or d.name != f"step_{record.get('update')}"
            or not record.get("resume_key") or record.get("record_sha256") != _snapshot_checksum(record)):
        raise _unreadable(d, SNAPSHOT_RECORD, ValueError("invalid or incomplete resume SHA-256 record"))
    for name in _RESUME_FILES:
        try:
            actual = sha256_file(d / name)
        except OSError as e:
            raise _unreadable(d, name, e) from e
        if hashes[name] != actual:
            raise _unreadable(d, name, ValueError("SHA-256 mismatch against snapshot.json"))


_STATE_KEYS = ("cursor", "served", "served_sl", "drawn_rows", "realised_sl_rows", "sampler_rng", "rng", "chunks")


def _unreadable(d: Path, name: str, err: BaseException) -> RuntimeError:
    """The refusal for a snapshot file that cannot be read back: named, never a bare traceback, nothing deleted.

    The wording says "could not be restored" and carries the exception, because the cause is not always damage: the
    ``resume_trainer.pt`` wrapper also catches a genuine code incompatibility in ``Trainer.load`` (e.g. an optimizer
    group mismatch after a code change)."""
    return RuntimeError(
        f"snapshot {d.name}: {name} could not be restored ({type(err).__name__}: {err}); it may be unreadable, not a "
        f"snapshot state, or incompatible with this code. This code will not delete it. Move {d} aside (or the whole "
        f"{d.parent}) to start the phase over")


def load_resume_state(d: Path) -> dict[str, Any]:
    """``resume_state.pt`` of snapshot ``d``, checked to be a snapshot state (a dict with the sampler / rng fields)."""
    import torch

    # Sibling compatibility probing reads this before candidate selection. Also
    # recheck on actual resume, including callers that skip selection entirely.
    _verify_resume_files(d, json.loads((d / SNAPSHOT_RECORD).read_text()))
    try:
        state = torch.load(str(d / RESUME_STATE), map_location="cpu", weights_only=False)
        if not isinstance(state, dict):   # a str / list / tuple / set may CONTAIN the names; `in` alone would pass it
            raise TypeError(f"not a snapshot state: a {type(state).__name__}, not a dict")
        missing = [k for k in _STATE_KEYS if k not in state]
        if missing:
            raise KeyError(f"missing {missing}")
    except Exception as e:   # any unreadable file: refuse with a message, never delete
        raise _unreadable(d, RESUME_STATE, e) from e
    return state


def restored_served_rules(state: dict[str, Any], *, update: int, rule: str) -> list[str]:
    """The mirror rule each batch served before ``step_<update>`` carried, checked against the configured ``rule``.

    Refused, never invented: a snapshot from code that did not record it (no ``served_rules``) would otherwise seal
    the phase with an empty (a resume from the last update) or under-counted mirror record. Like a snapshot missing
    any other state, it is refused and kept, not deleted."""
    if "served_rules" not in state:
        raise RuntimeError(
            f"snapshot step_{update} was written by code that did not record the mirror rule its served batches "
            "carried (no served_rules in its resume state); resuming it would seal the phase without that evidence, "
            "and this code will neither invent it nor delete the snapshot. Move the phase's snapshots aside to start "
            "the phase over")
    raw = state["served_rules"]
    if not isinstance(raw, (list, tuple)) or len(raw) != int(state["cursor"]):
        raise RuntimeError(f"snapshot step_{update} records the mirror rule of "
                           f"{len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__} served batches, "
                           f"its sampler served {int(state['cursor'])}; refusing to resume")
    rules = [str(r) for r in raw]
    if sorted(set(rules)) != [rule]:
        raise RuntimeError(f"mirror rule: snapshot step_{update}'s served batches carried {sorted(set(rules))}, "
                           f"the phase is configured {rule!r}; refusing to resume")
    return rules


def resume_from_snapshot(out_dir: Path, update: int, *, trainer: Any, sampler: ScheduledSampler,
                         anchor: ReferenceAnchor | None, sibling: Any = None,
                         value_head: Any = None, averager: Any = None, graphs: Any = None) -> list[dict[str, Any]]:
    """Restore the phase's whole state as it was when ``step_<update>`` was
    written; returns the trainer metrics of the chunks already trained."""
    d = snapshot_dir(out_dir, update)
    state = load_resume_state(d)
    served_rules = restored_served_rules(state, update=update, rule=sampler.mirror_rule)
    try:
        trainer.load(d / RESUME_TRAINER, exact_resume=True)
    except Exception as e:   # any unreadable file: refuse with a message, never delete
        raise _unreadable(d, RESUME_TRAINER, e) from e
    sampler.cursor = int(state["cursor"])
    sampler.served = list(state["served"])
    sampler.served_sl = list(state["served_sl"])
    sampler.served_rules = served_rules
    sampler.drawn_rows = int(state["drawn_rows"])
    sampler.realised_sl_rows = int(state["realised_sl_rows"])
    sampler.rng.bit_generator.state = state["sampler_rng"]
    if anchor is not None and state["anchor"] is not None:
        for k in _ANCHOR_COUNTERS:
            setattr(anchor, k, state["anchor"][k])
    if sibling is not None:
        if state.get("sibling") is None:
            raise RuntimeError(f"snapshot step_{update} has no sibling-term state but the phase trains it")
        sibling.restore(state["sibling"])
    if value_head is not None:
        if not isinstance(state.get("value_head_lr"), dict):
            raise RuntimeError(f"snapshot step_{update} has no value-head step-scale state but the phase scales it")
        value_head.restore(state["value_head_lr"])
    if averager is not None:
        if not isinstance(state.get("weight_average"), dict):
            raise RuntimeError(f"snapshot step_{update} has no weight-average state but the phase averages")
        averager.restore(state["weight_average"], expected_steps=update)
    if graphs is not None:
        if not isinstance(state.get("cuda_graphs"), dict):
            raise RuntimeError(f"snapshot step_{update} has no counts of the recorded passes but the phase records them")
        counts = dict(state["cuda_graphs"])
        if averager is not None:
            averager.replays.update(counts.pop("average"))
        graphs.counts.update(counts)
    _set_rng_states(state["rng"])
    return list(state["chunks"])


LOSS_KEYS: tuple[str, ...] = ("loss", "policy_loss", "wdl_loss", "blended_wdl_loss")


def reported_loss_keys(settings: TrainSettings) -> tuple[str, ...]:
    """The loss columns a phase reports: the historical four, plus each auxiliary term trained (weight non-zero)."""
    return (*LOSS_KEYS, *(AUX_LOSS_KEYS[name] for name in settings.aux_weights()))


def merged_losses(chunks: list[dict[str, Any]], keys: tuple[str, ...] = LOSS_KEYS) -> dict[str, float]:
    """The phase's mean losses over its chunks, weighted by the rows each saw
    (the exact-once metrics are per-row means)."""
    rows = [float(c.get("train_samples_seen", 0) or 0) for c in chunks]
    total = sum(rows)
    out = {}
    for k in keys:
        if all(k in c for c in chunks) and total > 0:
            out[k] = float(sum(float(c[k]) * r for c, r in zip(chunks, rows, strict=True)) / total)
    return out


def build_sibling_term(settings: TrainSettings, *, trainer: Any, sampler: Any, run_dir: Path, gens: list[int],
                       row_ids: np.ndarray, generation: int) -> tuple[Any, Any]:
    """The sibling term exactly as a phase trains it, and its sidecar: the one constructor for
    ``train_generation`` and for any probe that must measure the term a cell runs (memory smoke, cost
    probe, step-0 gradient scale), so a probe cannot build a different term from the cell's settings."""
    import torch

    from chess_anti_engine.simple_rl.sibling import SiblingListTerm, SiblingTerm, load_sidecars
    from chess_anti_engine.simple_rl.sibling_store import is_plan_store, load_plan_store

    if float(settings.w_sibling) <= 0:
        raise ValueError("build_sibling_term needs w_sibling > 0")
    if not isinstance(sampler, ScheduledSampler):
        raise ValueError("w_sibling > 0 needs the exact-once ScheduledSampler")
    assert settings.sibling_dir is not None  # validate()
    sidecar: Any
    if is_plan_store(Path(settings.sibling_dir), generation):
        # A plan-ordered store (sibling_store.py) is checked against THIS sampler's realised plan, not a recomputed one.
        sidecar = load_plan_store(Path(settings.sibling_dir), run_dir=run_dir, gens=gens, generation=generation,
                                  row_ids=row_ids, batches=sampler.batches, holdout_frac=float(settings.holdout_frac),
                                  rows=int(settings.sibling_rows), unit=settings.sibling_unit)
    else:
        sidecar = load_sidecars(run_dir, gens, row_ids, Path(settings.sibling_dir),
                                holdout_frac=float(settings.holdout_frac), newest=generation,
                                unit=settings.sibling_unit)
    scaler_cls = getattr(torch.amp, "GradScaler", None)
    if scaler_cls is not None and any(isinstance(v, scaler_cls) and v.is_enabled() for v in vars(trainer).values()):
        raise ValueError("w_sibling > 0 with an active GradScaler is refused: the term's per-chunk backward runs "
                         "inside the penalty hook, unscaled")
    if float(getattr(trainer, "resid_channel_dropout", 0.0)) > 0 or float(
            getattr(trainer, "resid_channel_balance_weight", 0.0)) > 0:
        raise ValueError("w_sibling > 0 with residual channel dropout or channel balance is refused: each chunk's "
                         "forward would draw its own dropout mask / overwrite the root forward's balance loss")
    term_cls = SiblingListTerm if settings.sibling_unit == "roots" else SiblingTerm
    term = term_cls(trainer.model, sampler, sidecar, w=float(settings.w_sibling),
                    rows=int(settings.sibling_rows), chunk_pairs=int(settings.sibling_chunk_pairs),
                    batch_size=int(settings.batch_size), device=settings.device, loss=settings.sibling_loss,
                    order_margin=settings.sibling_order_margin, order_min_dq=settings.sibling_order_min_dq)
    return term, sidecar


def _reference_inputs(name: str, path: Path) -> dict[str, dict[str, Any]]:
    # Follow the same ancestor search as the model loader. A legacy Ray
    # checkpoint can change predictions through params.json alone.
    from chess_anti_engine.uci.model_loader import _find_params_json, _resolve_trainer_pt

    refs = {name: input_ref(path)}
    params = _find_params_json(_resolve_trainer_pt(path))
    if params is not None:
        refs[f"{name}_params"] = input_ref(params)
    return refs


class FirstUpdateStamp:
    """Stamps ``first_update`` once, when the optimizer's first step has finished.

    A step post-hook that reads no tensor and changes none, so the steps are those of an unhooked optimizer; after
    the first it only returns. It stays registered until :meth:`remove` (the optimizer iterates its hooks while it
    calls them, so a hook cannot remove itself). On CUDA a step only queues its kernels: one ``synchronize`` of the
    trainer's own device (which need not be the current one), outside any graph capture, makes the stamp mean
    finished. ``before`` is called between the two: whoever waits for the stamp has not heard it yet."""

    def __init__(self, optimizer: Any, generation: int, device: str, before: Callable[[], None] | None = None) -> None:
        self.generation, self.device, self.fired, self.before = int(generation), str(device), False, before
        self._handle = optimizer.register_step_post_hook(self._post)

    def _post(self, _opt: Any, _args: Any, _kwargs: Any) -> None:
        if self.fired:
            return
        self.fired = True
        if self.device.startswith("cuda"):
            import torch

            with torch.cuda.device(self.device):  # the capture check has no device argument: it asks the current one
                if not torch.cuda.is_current_stream_capturing():
                    torch.cuda.synchronize(self.device)
        if self.before is not None:
            self.before()
        stamp("first_update", generation=self.generation)

    def remove(self) -> None:
        self._handle.remove()


def write_probe(path: Path, **arrays: Any) -> None:
    """Whole or not at all: every later phase of the run reads this file, and none writes it again."""
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with tmp.open("wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def train_generation(*, run_dir: Path, generation: int, init_checkpoint: Path,
                     prev_trainer_checkpoint: Path | None, settings: TrainSettings,
                     replay_samples: TrainedRows | None = None, ahead: OlderInputs | None = None,
                     resume_files: bool = True, previous_first: bool = False, before_trainer: Callable[[], None] | None = None,
                     holds: HeldMemory | None = None, rest: CardRest | None = None) -> dict[str, Any]:
    """``ahead``: the older rows and the ledger, read during the collect (``read_ahead``). Same phase either way.

    ``previous_first``: the net before, which the snapshots and the end compare with, is loaded before the first update
    and not when it is first needed, for a caller that lets others compute on the card from that update on. It changes
    no update, weight or metric either.

    ``before_trainer`` is called when the rows are ready and nothing has been made on the card or written yet, for a caller
    that still waits for somebody to leave the card (``collect.Leaving``). What it raises ends the phase.

    ``holds``: the memory that the rest of the phase will ask for is taken when the first update is made, before its stamp
    (``held_memory``), for a caller that lets others compute on the card from that stamp on. It changes no update, weight or
    metric. The summary says under ``trainer_holds`` what was taken.

    ``rest``: the card was to rest before this phase (``card_rest``), and the caller's ``before_trainer`` has waited for that. It changes
    nothing here. The summary says under ``card_rest`` how long that was. Refused when nobody has waited.

    ``resume_files=False``: the snapshots keep no resume files (``write_snapshot``), for a caller whose supervisor
    never resumes a partial phase. Not a setting: it changes no update, weight, metric or manifest, only
    ``snapshot.json``'s two resume fields, and a killed phase then restarts from its first update. Such a supervisor
    trusts its own receipt, which it writes after a sync, and not this phase's manifest; so the phase does not sync
    before its seal. With the default it does: driven by hand, the manifest is all there is."""
    import torch

    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    run_dir = Path(run_dir)
    settings.validate()
    if holds is not None and settings.cuda_graphs:
        raise ValueError("holds: a recorded training pass (cuda_graphs) gives torch's stores back to the driver, so nothing would be held")
    if rest is not None and float(settings.policy_prior_mix) < 1.0 and settings.prior_mix_source == "reference":
        raise ValueError("rest: a prior mix from a reference runs that net on the card while the rows are made ready, so the card would not rest")
    if ahead is not None:
        ahead.check(run_dir, generation, settings)
    # First of all: the snapshot plan below would refuse the same empty phase for a less useful reason.
    notice = check_holdout_split(run_dir, generation, settings)
    if notice is not None:
        print(f"[simple_rl] {notice}", file=sys.stderr, flush=True)
    planned = planned_phase_updates(run_dir, generation, settings)
    if settings.snapshot_updates or settings.snapshot_rows:
        # Before ANY write (stage dir, run-level probe.npz): a refused plan leaves the run as it was.
        if planned is None:
            raise ValueError(f"generation {generation}: a phase collect is not sealed; refusing to train")
        planned_snaps = planned_snapshot_updates(run_dir, generation, settings)
        assert planned_snaps is not None
        check_snapshot_plan(planned_snaps, planned)
    out_dir = run_dir / f"gen_{generation:04d}" / "train"
    seed = seed_for(settings.seed, "train", generation)
    global_seed = seed & 0xFFFFFFFF  # numpy's legacy seed is 32-bit; record what was realised
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    arch, model_config = load_arch_config(init_checkpoint)
    capped = capped_collects(run_dir, phase_generations(generation, settings))
    lineage_capped = lineage_capped_collects(run_dir, generation)
    prev_train = Path(run_dir) / f"gen_{generation - 1:04d}" / "train" / "metrics.json"
    inherited_taint = bool(lineage_capped) or bool(prev_train.is_file() and json.loads(
        prev_train.read_text())["summary"].get("trained_on_capped_rows", False))
    refuse_capped_collects(lineage_capped, settings)  # direct OR inherited: the same refusal
    train_rows, holdout, gens, row_ids = load_window(run_dir, generation, settings,
                                                     replay_samples=replay_samples, ahead=ahead)
    # Capture optional inputs before reading them. A path alone cannot identify
    # a replacement checkpoint or the contents and order of the SL shards.
    external_inputs: dict[str, dict[str, Any]] = {}
    reference_prior: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    if float(settings.policy_prior_mix) < 1.0 and settings.prior_mix_source == "reference":
        if not settings.prior_mix_reference:
            raise ValueError("policy_prior_mix < 1 with prior_mix_source=reference needs prior_mix_reference")
        external_inputs.update(_reference_inputs("prior_mix_reference", Path(settings.prior_mix_reference)))
        ref_model = load_model_from_checkpoint(Path(settings.prior_mix_reference), device=settings.device)

        def _reference_prior(x: np.ndarray, legal: np.ndarray) -> np.ndarray:
            pol, _ = _forward(ref_model, x, settings.device)
            return np.where(legal, np.exp(_log_softmax_masked(pol, legal)), 0.0)

        reference_prior = _reference_prior

    # Both read the STORED policy target (and the surprise weights the stored root prior), so they run before
    # prepare_targets rewrites / drops them. Off: nothing is attached, so the default batches are unchanged.
    surprise_info: dict[str, Any] | None = None
    if float(settings.policy_surprise_mix) > 0:
        train_rows[SURPRISE_ROW_WEIGHT], surprise_info = policy_surprise_weights(
            train_rows, row_ids, float(settings.policy_surprise_mix), float(settings.policy_surprise_cap))
    soft_info = derive_soft_targets(train_rows, float(settings.soft_policy_temp)) if float(settings.w_soft) > 0 \
        else None
    aux_coverage = check_aux_targets(train_rows, row_ids, settings)
    # After the coverage check (which requires the stored field): the stored per-horizon field leaves the rows and
    # the one trained horizon's target takes its place. Off: the field was never loaded.
    short_value_info = select_short_value_target(train_rows, row_ids, int(settings.short_value_horizon)) \
        if float(settings.w_short_value) > 0 else None
    if short_value_info is not None:
        # The same horizon on the held-out rows, so every held-out reading of the phase (before, after, at each
        # snapshot, and of the averaged weights) also reads the new term on rows it never trained on.
        select_heldout_short_value_target(holdout, int(settings.short_value_horizon))
    train_rows, target_info = prepare_targets(train_rows, settings, reference_prior)
    value_rows_info: dict[str, Any] | None = None
    if int(settings.value_rows_per_game) > 0:
        n_rows = int(train_rows["x"].shape[0])
        train_rows["value_row_weight"], value_rows_info = value_row_weights(
            run_dir, row_ids, np.asarray(train_rows.get("is_network_turn", np.ones(n_rows))),
            int(settings.value_rows_per_game))
    value_game_info: dict[str, Any] | None = None
    if settings.value_game_weighting != "position":
        # Off ("position"): no weight is attached, so the default path's batches and loss are unchanged.
        from chess_anti_engine.simple_rl.game_weighting import train_game_weights
        train_rows["value_row_weight"], value_game_info = train_game_weights(
            run_dir, row_ids, train_rows, settings.value_game_weighting)
    refuse_masked_heads_under_accumulation(train_rows, settings)
    holdout = {k: v for k, v in holdout.items() if k not in TARGET_SOURCE_KEYS}

    if settings.lr_schedule != "flat" and planned is None:
        raise ValueError(f"generation {generation}: lr_schedule {settings.lr_schedule} needs the phase's planned "
                         "updates, and a phase collect is not sealed")
    if before_trainer is not None:
        before_trainer()
    if rest is not None:
        rest.ends()
    if holds is not None:
        holds.lets_go()
    stamp("trainer_build_started", generation=generation)
    trainer = build_trainer(model_config, settings, log_dir=None,
                            phase_updates=planned if settings.lr_schedule != "flat" else None)
    stamp("trainer_built", generation=generation)
    built_split = (check_built_split(trainer, init_checkpoint)
                   if settings.optimizer_hparams_source == "init-checkpoint" else None)
    continued = settings.optimizer_state == "continue" and prev_trainer_checkpoint is not None
    optimizer_check: dict[str, Any] | None = None
    init_optimizer: dict[str, Any] | None = None
    if continued:
        assert prev_trainer_checkpoint is not None
        optimizer_check = continue_optimizer(trainer, prev_trainer_checkpoint, settings)
    elif settings.init_optimizer_state == "checkpoint" and int(generation) == 1:
        init_optimizer = init_optimizer_from_checkpoint(trainer, init_checkpoint, settings)
    else:
        load_weights(trainer, init_checkpoint)
    # After every restore above (a restore loads state into the same optimizer object, so the hooks survive the
    # snapshot resume's trainer.load below too).
    value_head = attach_value_head_lr(trainer, settings)
    refuse_missing_aux_heads(trainer.model, settings)
    # The auxiliary heads as this phase found them (after the restore, before any update).
    aux_norms_start = aux_head_norms(trainer.model, settings)

    counts_before, sl_cursor = (presentation_counts(run_dir, before_generation=generation) if ahead is None
                                else ahead.presentation_counts())
    sl_rows = None
    if settings.sl_mix_frac > 0:
        sl_rows = _load_sl_mix(run_dir, generation, settings, sl_cursor, external_inputs)
        perm = np.random.default_rng(seed_for(settings.seed, "sl-order")).permutation(int(sl_rows["x"].shape[0]))
        sl_rows = {k: (v if str(k).startswith("_") else np.asarray(v)[perm]) for k, v in sl_rows.items()}
    sampler: ScheduledSampler | WindowSampler
    if settings.sample_with_replacement:
        sampler = WindowSampler(train_rows, rng=np.random.default_rng(seed), sl_rows=sl_rows,
                                sl_frac=settings.sl_mix_frac, mirror_rule=settings.mirror_rule)
        passes = 1.0 if settings.passes is None else float(settings.passes)
        updates = int(settings.updates) if settings.updates > 0 else max(
            1, math.ceil(passes * sampler.n / settings.effective_batch()))
        sl_end = sl_cursor
    else:
        # The double-presentation guard: every row this phase presents must
        # have been presented exactly as often as the schedule says so far.
        for g in gens:
            expected = generation - g  # 0 for the new generation, 1 for the previous (P=2)
            sel = row_ids[:, 0] == g
            seen = counts_before.get(g, np.zeros(int(row_ids[sel, 1].max(initial=-1)) + 1, np.int64))
            got = seen[row_ids[sel, 1]] if seen.size else np.zeros(int(sel.sum()), np.int64)
            if not np.all(got == expected):
                raise RuntimeError(f"presentation ledger: generation {g} rows have counts "
                                   f"{sorted(set(got.tolist()))} before phase {generation}, expected {expected}")
        batches, sl_end = plan_batches(
            int(row_ids.shape[0]), batch_size=int(settings.batch_size), sl_frac=settings.sl_mix_frac,
            sl_available=0 if sl_rows is None else int(sl_rows["x"].shape[0]),
            rng=np.random.default_rng(seed), sl_start=sl_cursor, accum_steps=int(settings.accum_steps))
        sampler = ScheduledSampler(train_rows, batches, rng=np.random.default_rng(seed ^ 0x5A5A), sl_rows=sl_rows,
                                   mirror_rule=settings.mirror_rule)
        if len(batches) % int(settings.accum_steps):
            raise RuntimeError(f"{len(batches)} micro-batches do not fill whole steps of {settings.accum_steps}")
        updates = len(batches) // int(settings.accum_steps)
        if planned is not None and planned != updates:
            raise RuntimeError(f"planned_phase_updates said {planned} updates, the batch plan has {updates}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").unlink(missing_ok=True)  # a redo is unsealed until its own manifest lands
    for name in (wavg.AVERAGE_MODEL_FILE, wavg.AVERAGE_STATE_FILE):
        (out_dir / name).unlink(missing_ok=True)  # an earlier attempt's average is never left beside this one's
    probe_path = run_dir / "probe.npz"
    if not probe_path.exists():
        # Fixed for the whole run: the first trained generation's held-out rows
        # (its training rows only if nothing was held out).
        source = holdout if int(holdout["x"].shape[0]) > 0 else train_rows
        n = min(int(settings.probe_rows), int(source["x"].shape[0]))
        write_probe(probe_path, x=source["x"][:n], legal_mask=source["legal_mask"][:n],
                    source=np.asarray("holdout" if source is holdout else "train"))
    with np.load(probe_path) as z:
        probe = {k: z[k] for k in ("x", "legal_mask")}

    before = heldout_metrics(trainer.model, holdout, settings.device)
    grad_probe: dict[str, Any] | None = None
    if settings.trunk_grad_probe:
        assert isinstance(sampler, ScheduledSampler)  # validate(): exact-once only
        probe_rows_idx = np.sort(np.asarray(sampler.batches[0][0]))
        grad_probe = {"batch": "the phase's first planned batch, unmirrored",
                      "before": trunk_gradient_shares(trainer, train_rows, probe_rows_idx)}
    short_value_rows_idx: np.ndarray | None = None
    if short_value_info is not None:
        # The term on one fixed batch before the first update and (below) after the last: the phase's first planned
        # batch, or the window's first rows under sampling with replacement (which plans none).
        short_value_rows_idx = (np.sort(np.asarray(sampler.batches[0][0])) if isinstance(sampler, ScheduledSampler)
                                else np.arange(min(int(train_rows["x"].shape[0]), int(settings.batch_size))))
        short_value_info["loss_on_first_batch"] = {
            "batch": ("the phase's first planned batch" if isinstance(sampler, ScheduledSampler)
                      else "the window's first rows") + ", unmirrored, eval mode",
            "before": short_value_loss_on_rows(trainer, train_rows, short_value_rows_idx)}

    anchor = None
    if settings.kl_policy > 0 or settings.kl_wdl > 0:
        if not settings.kl_reference:
            raise ValueError("a KL anchor needs a reference checkpoint")
        external_inputs.update(_reference_inputs("kl_reference", Path(settings.kl_reference)))
        reference = load_model_from_checkpoint(Path(settings.kl_reference), device=settings.device)
        anchor = ReferenceAnchor(reference, policy_coef=settings.kl_policy, wdl_coef=settings.kl_wdl)
    sibling: Any = None
    sibling_pairs: Any = None
    sibling_probe_before: dict[str, Any] | None = None
    if float(settings.w_sibling) > 0:
        sibling, sibling_pairs = build_sibling_term(settings, trainer=trainer, sampler=sampler, run_dir=run_dir,
                                                    gens=gens, row_ids=row_ids, generation=generation)
        sibling_probe_before = sibling.probe_abs_resid()
    if anchor is not None and sibling is not None:
        from chess_anti_engine.simple_rl.sibling import PenaltyChain

        attach_anchor(trainer, PenaltyChain([anchor, sibling]))
    elif anchor is not None or sibling is not None:
        attach_anchor(trainer, anchor if anchor is not None else sibling)

    if int(trainer.accum_steps) != int(settings.accum_steps):
        raise RuntimeError(f"Trainer realised accum_steps {trainer.accum_steps}, requested {settings.accum_steps}")
    start_step = int(trainer.step)
    if settings.snapshot_rows:
        assert isinstance(sampler, ScheduledSampler)  # validate(): exact-once only
        step_rows = [int(sum(int(o.size) for o, _ in sampler.batches[i:i + int(settings.accum_steps)]))
                     for i in range(0, len(sampler.batches), int(settings.accum_steps))]
        snapshots = list(snapshot_updates_for_rows(settings.snapshot_rows, step_rows))
    else:
        snapshots = [int(k) for k in settings.snapshot_updates]
    check_snapshot_plan(snapshots, updates)
    # Bound to the tensors as restored above, and attached AFTER the value-head step scale so its post-hook reads the
    # weights that hook finally left (tests/test_simple_rl_weight_average.py checks the order).
    averager, carried_average, carry_record = build_weight_average(trainer, settings, run_dir=run_dir,
                                                                      generation=generation, updates=updates)
    graphs: Any = None
    if settings.cuda_graphs:
        from chess_anti_engine.train.pass_graph import record_on_card

        graphs = trainer.record_training_pass()
        if averager is not None:
            averager.replay_updates(record_on_card)
    prev_model: Any = None

    def previous_model() -> Any:
        nonlocal prev_model
        if prev_model is None:
            prev_model = load_model_from_checkpoint(init_checkpoint, device=settings.device)
        return prev_model

    if previous_first:  # as in write_snapshot: a new model draws random weights before it gets its own
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if str(trainer.device).startswith("cuda") else []):
            previous_model()

    chunks: list[dict[str, Any]] = []
    snapshot_records: list[dict[str, Any]] = []
    resumed_from: int | None = None
    done = 0
    if holds is not None:
        holds.begins(str(trainer.device), train_rows, int(settings.batch_size))
    first_update = FirstUpdateStamp(trainer.opt, generation, str(trainer.device), None if holds is None else holds.takes)
    stamp("updates_started", generation=generation)
    t0 = time.perf_counter()
    if not snapshots:
        chunks.append(asdict(trainer.train_steps(sampler, batch_size=int(settings.batch_size), steps=updates)))
        done = updates
    else:
        assert isinstance(sampler, ScheduledSampler)  # validate(): exact-once only
        key_kw: dict[str, Any] = {"settings": settings, "generation": generation, "init_checkpoint": init_checkpoint,
                                  "prev_trainer_checkpoint": prev_trainer_checkpoint if continued else None,
                                  "run_dir": run_dir, "gens": gens, "probe_path": probe_path,
                                  "batches": sampler.batches, "carried_average": carried_average,
                                  "external_inputs": external_inputs}
        resume_key = snapshot_resume_key(**key_kw)
        states = snapshot_sibling_states(out_dir) if float(settings.w_sibling) > 0 else {}
        legacy = {u: st for u, st in states.items() if "chunk_segments" not in st}
        compatible, incompatible = legacy_resume_keys(
            chunks=sorted({int(st["chunk_pairs"]) for st in legacy.values() if "chunk_pairs" in st}), **key_kw)
        resumed_from = resumable_snapshot(out_dir, [resume_key, *compatible])
        if resumed_from is None and incompatible:
            old = resumable_snapshot(out_dir, incompatible)
            if old is not None:   # refuse rather than delete a phase's snapshots under a changed definition
                raise RuntimeError(
                    f"{out_dir}: snapshot step_{old} was written by this phase under the sibling ORDER form version 1 "
                    f"(this code trains version {_order_form_version()}); it cannot resume, and this "
                    f"code will not delete it. Move {Path(out_dir, SNAPSHOTS)} aside to start the phase over under "
                    f"version {_order_form_version()}, or finish it with the code that wrote it")
        other_form = {u: st.get("order_form_version") for u, st in states.items() if "chunk_segments" in st
                      and st.get("loss") == "order" and st.get("order_form_version") != _order_form_version()}
        if resumed_from is None and other_form:
            # This code's own state under an earlier ORDER form version (its key carries the version, so it matches
            # nothing now): refused, never deleted.
            old = min(other_form)
            raise RuntimeError(
                f"{out_dir}: snapshot step_{old} was written by this phase under the sibling ORDER form version "
                f"{other_form[old]} (this code trains version {_order_form_version()}); it cannot resume, and this "
                f"code will not delete it. Move {Path(out_dir, SNAPSHOTS)} aside to start the phase over, or finish "
                "it with the code that wrote it")
        if resumed_from is None and legacy:
            # A #1501-era sibling snapshot that matches no key this code can rebuild: never deleted.
            raise RuntimeError(
                f"{out_dir}: snapshot step_{min(legacy)} carries a #1501-era sibling state that this phase cannot "
                f"resume (its key matches none rebuilt for these settings at chunk sizes "
                f"{sorted({int(st['chunk_pairs']) for st in legacy.values() if 'chunk_pairs' in st})}), and this code "
                f"will not delete it. Move {Path(out_dir, SNAPSHOTS)} aside to start the phase over, or finish it "
                "with the code that wrote it")
        for d in Path(out_dir, SNAPSHOTS).glob("step_*"):
            # Stale (another attempt's plan) or past the resume point (never completed): redone.
            if resumed_from is None or int(d.name.split("_")[1]) > resumed_from:
                shutil.rmtree(d)
        if resumed_from is not None:
            chunks = resume_from_snapshot(out_dir, resumed_from, trainer=trainer, sampler=sampler, anchor=anchor,
                                          sibling=sibling, value_head=value_head, averager=averager, graphs=graphs)
            if int(trainer.step) != start_step + resumed_from:
                raise RuntimeError(f"snapshot step_{resumed_from} restored trainer step {int(trainer.step)}, "
                                   f"expected {start_step + resumed_from}")
            done = resumed_from
            snapshot_records = [json.loads((snapshot_dir(out_dir, k) / SNAPSHOT_RECORD).read_text())
                                for k in snapshots if k <= resumed_from]
            if holds is not None and done == updates:
                holds.takes()  # no update is left at which it would be taken, and the readings are still to come

        def measure() -> dict[str, Any]:
            return {"heldout": heldout_metrics(trainer.model, holdout, settings.device),
                    "probe_vs_previous": probe_drift(trainer.model, previous_model(), probe, settings.device),
                    "realised_lr_param_groups": [float(g["lr"]) for g in trainer.opt.param_groups],
                    "rows_presented": int(sum(int(a.size) for a in sampler.served)),
                    "losses_so_far": merged_losses(chunks, reported_loss_keys(settings)),
                    "value_head_lr": value_head_lr_record(trainer, settings, value_head),
                    **({} if averager is None else {"weight_average": averager.record()})}

        for k in [*snapshots, updates]:
            if k <= done:
                continue
            chunks.append(asdict(trainer.train_steps(sampler, batch_size=int(settings.batch_size), steps=k - done)))
            done = k
            if k in snapshots:
                rec = write_snapshot(out_dir=out_dir, update=k, trainer=trainer, arch=arch, sampler=sampler,
                                     anchor=anchor, chunks=chunks, measure=measure, resume_key=resume_key,
                                     sibling=sibling, value_head=value_head, averager=averager, graphs=graphs,
                                     resume_files=resume_files)
                snapshot_records.append({key: rec[key] for key in ("update", "resume_key", "files")})
    wall = time.perf_counter() - t0
    stamp("last_update", generation=generation)
    first_update.remove()
    if int(trainer.step) != start_step + updates:
        raise RuntimeError(f"Trainer applied {int(trainer.step) - start_step} of {updates} updates")
    if value_head is not None and isinstance(sampler, ScheduledSampler) and value_head.steps != updates:
        # Exact-once never skips a step (a non-finite gradient fails the phase), so every update must have passed
        # through the hooks; fewer would mean the multiplier was silently not applied.
        raise RuntimeError(f"value_head_lr_mult: the step scale ran on {value_head.steps} of {updates} updates")
    if value_head is not None and list(value_head.names) != [n for n, _ in value_head_parameters(trainer.model)]:
        raise RuntimeError(f"value_head_lr_mult: the hooks scaled {value_head.names}, the value head is "
                           f"{[n for n, _ in value_head_parameters(trainer.model)]}")
    if averager is not None:
        averager.check_bound(trainer.model)
        if isinstance(sampler, ScheduledSampler) and averager.steps != updates:
            # Every exact-once update steps the optimizer once; fewer post-hook calls would mean the average missed
            # updates (or read none).
            raise RuntimeError(f"weight average: the post-step hook ran on {averager.steps} of {updates} updates")
    # What was SERVED, not what the sampler was told: every batch of the phase must have carried the configured
    # rule (an untagged batch would be mirrored under the legacy rule). A resumed phase's record includes the
    # batches served before the kill (restored from the snapshot), so a resume from the last update is checked too.
    served_rules = sorted(set(sampler.served_rules))
    if served_rules != [settings.mirror_rule]:
        raise RuntimeError(f"mirror rule: the served batches carried {served_rules}, the phase is configured "
                           f"{settings.mirror_rule!r}; refusing to seal")
    if isinstance(sampler, ScheduledSampler):
        if sampler.cursor != len(sampler.batches):
            raise RuntimeError(f"Trainer consumed {sampler.cursor} of {len(sampler.batches)} planned batches")
        served = np.concatenate(sampler.served) if sampler.served else np.zeros(0, np.int64)
        sl_served = np.concatenate(sampler.served_sl) if sampler.served_sl else np.zeros(0, np.int64)
    else:
        served = np.zeros(0, np.int64)  # with replacement: rows are not tracked per presentation
        sl_served = np.zeros(0, np.int64)
    presented_ids = row_ids[served] if served.size else np.zeros((0, 2), np.int64)
    model_path = out_dir / MODEL_FILE
    trainer.save(model_path)
    np.savez(out_dir / PRESENTED, gen=presented_ids[:, 0].astype(np.int32), row=presented_ids[:, 1].astype(np.int32),
             sl_start=np.asarray(sl_cursor), sl_end=np.asarray(sl_end), sl_rows=sl_served.astype(np.int64))
    after = heldout_metrics(trainer.model, holdout, settings.device)
    average_record = None if averager is None else seal_weight_average(
        averager, trainer=trainer, out_dir=out_dir, arch=arch, holdout=holdout, heldout_raw=after,
        device=settings.device, generation=generation, carried=carried_average, carry_record=carry_record)
    sibling_summary: dict[str, Any] | None = None
    if sibling is not None:
        from chess_anti_engine.simple_rl.sibling_store import PlanStorePairs

        gen_cfg = next(iter(sibling_pairs.record["generations"].values()))["config"]
        sibling_summary = {
            **sibling.summary(), "k": gen_cfg["k"], "min_visits": gen_cfg["min_visits"],
            "probe_before": sibling_probe_before, "probe_after": sibling.probe_abs_resid(),
            # Window rows carrying any pair. Raw sidecar: counted here from the loaded index. Plan store: COPIED from the
            # store manifest's totals (the builder's count; the store holds only the presented rows' pairs).
            "train_rows_with_pairs": int(sibling_pairs.train_rows_with_pairs if isinstance(sibling_pairs, PlanStorePairs)
                                         else (sibling_pairs.row_count > 0).sum()),
            "sidecars": sibling_pairs.record,
            # How it composes: the KL anchor (kl_policy / kl_wdl) and this term share
            # the penalty hook through PenaltyChain and add; the anchor reads the
            # root batch only. value_rows_per_game masks the ROOT WDL term only, so
            # sibling pairs come from any row of the batch whatever r is.
            "composition": {"kl_anchor_chained": anchor is not None,
                            "value_rows_per_game": int(settings.value_rows_per_game)},
        }
    drift = probe_drift(trainer.model, previous_model(), probe, settings.device)
    realised_lr = [float(g["lr"]) for g in trainer.opt.param_groups]
    realised_opt = realised_optimizer(trainer)  # read off the live optimizer after the phase's steps
    realised_opt["built_split_matches_init_checkpoint"] = built_split
    value_head_record = value_head_lr_record(trainer, settings, value_head)
    # One train_steps call without snapshots (its metrics verbatim); one per
    # snapshot interval with them (rows-weighted mean losses, chunks kept).
    m = chunks[0] if len(chunks) == 1 else {**merged_losses(chunks, reported_loss_keys(settings)), "chunks": chunks}
    aux_record: dict[str, Any] | None = None
    if settings.aux_weights():
        aux_record = {
            # read off the dict compute_loss is called with, not off the settings
            "realised_weights": {name: float(trainer._loss_kwargs[AUX_LOSS_KWARGS[name]]) for name in AUX_TARGET_KEYS},
            "losses": {AUX_LOSS_KEYS[name]: m.get(AUX_LOSS_KEYS[name]) for name in settings.aux_weights()},
            "masks": {"w_soft": "is_network_turn * has_policy_soft (= the main policy term's rows)",
                      "w_future": "is_network_turn * has_future, legal-masked by future_legal_mask where present",
                      "w_moves_left": "is_network_turn * has_moves_left",
                      "w_short_value": "is_network_turn * has_short_value"},
            "rows": aux_coverage, "soft_target": soft_info, "short_value": short_value_info,
            "head_param_l2_start": aux_norms_start,
            "head_param_l2_end": aux_head_norms(trainer.model, settings)}
    if short_value_info is not None:
        assert short_value_rows_idx is not None
        if SHORT_VALUE_BATCH_KEY not in train_rows:
            raise RuntimeError("w_short_value: the target was dropped before the sampler")
        short_value_info["loss_on_first_batch"]["after"] = short_value_loss_on_rows(
            trainer, train_rows, short_value_rows_idx)
        # The two choices of the lever, read off the live objects rather than restated.
        head_ids = {id(p) for p in getattr(getattr(trainer.model, "_orig_mod", trainer.model),
                                           AUX_HEAD_MODULES["w_short_value"]).parameters()}
        short_value_info["value_row_weight_applied"] = "value_row_weight" in train_rows
        short_value_info["value_head_lr_mult_scales_head"] = bool(
            value_head is not None and head_ids & {id(p) for p in value_head.params})
    if surprise_info is not None:
        if SURPRISE_ROW_WEIGHT not in train_rows:
            raise RuntimeError("policy_surprise_mix: the weights were dropped before the sampler")
        # What the phase PRESENTED (the sampler's own record of served rows), by collected generation.
        w_all = np.asarray(train_rows[SURPRISE_ROW_WEIGHT], dtype=np.float64)
        _net, policy_rows = _row_masks(train_rows)
        surprise_info["presented"] = None if not served.size else {
            str(int(g)): {"rows": int((presented_ids[:, 0] == g).sum()),
                          "policy_rows": int(policy_rows[served][presented_ids[:, 0] == g].sum()),
                          "weight_mean_policy_rows": float(
                              w_all[served][(presented_ids[:, 0] == g) & policy_rows[served]].mean())}
            for g in np.unique(presented_ids[:, 0])}
    if grad_probe is not None:
        assert isinstance(sampler, ScheduledSampler)
        grad_probe["after"] = trunk_gradient_shares(trainer, train_rows, np.sort(np.asarray(sampler.batches[0][0])))
    counts_after = {g: c.copy() for g, c in counts_before.items()}
    for g in np.unique(presented_ids[:, 0]) if presented_ids.size else []:
        g = int(g)
        if g not in counts_after:
            counts_after[g] = np.zeros(len(_generation_meta(run_dir, g)["game_id"]), dtype=np.int64)
        np.add.at(counts_after[g], presented_ids[presented_ids[:, 0] == g, 1], 1)
    histograms = presentation_histograms(
        run_dir, counts_after, holdout_frac=settings.holdout_frac, through_generation=generation,
        presentations=int(settings.presentations),
        known=None if ahead is None else ahead.histograms({int(g) for g in np.unique(presented_ids[:, 0])}))
    if ahead is not None:
        print(ahead.report(), flush=True)  # the log only: metrics.json is the same with or without the reading
    if not settings.sample_with_replacement:
        for g, h in histograms.items():
            want = {str(int(settings.presentations)): h["trainable_rows"]} if h["trainable_rows"] else {}
            if h["lifetime_complete"] and h["histogram"] != want:
                raise RuntimeError(f"presentation ledger: generation {g} ended its lifetime with {h['histogram']}, "
                                   f"expected {want}")
    summary = {
        "updates": updates, "start_step": start_step, "end_step": int(trainer.step),
        "sampling": "with_replacement" if settings.sample_with_replacement else "scheduled_exact_once",
        "presentations": int(settings.presentations),
        "presentation_histograms": histograms,
        "mirror": mirror_summary(trainer, sampler, train_rows, served, sl_rows, sl_served,
                                 tracked=isinstance(sampler, ScheduledSampler)),
        "sl_cursor": [sl_cursor, sl_end],
        "window_generations": gens, "window_rows": sampler.n, "holdout_rows": int(holdout["x"].shape[0]),
        # Read off the realised arrays, not the setting: packed iff the loader built packed containers.
        "window_packed": type(train_rows["x"]).__name__ == "PackedPlanes",
        "window_train_bytes": window_bytes(train_rows),
        "drawn_rows": sampler.drawn_rows, "sl_rows_drawn": sampler.realised_sl_rows,
        "sl_frac_realised": sampler.realised_sl_rows / max(1, sampler.drawn_rows),
        "capped_collect_rows": {str(k): v for k, v in capped.items()},
        "capped_lineage_collects": {str(k): v for k, v in lineage_capped.items()},
        # this phase's rows, or any earlier phase of the lineage it starts from
        "trained_on_capped_rows": bool(capped) or inherited_taint,
        "optimizer_continued": continued, "optimizer_from_init_checkpoint": init_optimizer,
        "realised_lr_param_groups": realised_lr,
        "value_head_lr": value_head_record,
        "realised_optimizer": realised_opt, "optimizer_continue_check": optimizer_check,
        "realised_search_wdl_frac": float(trainer._loss_kwargs["search_wdl_frac"]),
        # The loss's own count: the share of its rows whose value target held the search's value, 0 when the batches carried
        # no such column (the fraction above says only what the loss was asked for). Only with a search share, so the default
        # path's record is unchanged.
        **({} if settings.search_wdl_frac() <= 0 else {
            "realised_search_wdl_effective_frac": merged_losses(chunks, ("search_wdl_effective_frac",)).get("search_wdl_effective_frac")}),
        "realised_w_wdl": float(trainer._loss_kwargs["w_wdl"]),
        "realised_policy_target_temp": float(trainer._loss_kwargs["policy_target_temp"]),
        "targets": target_info,
        "value_rows": value_rows_info,
        "losses": {k: m[k] for k in reported_loss_keys(settings) if k in m},
        "heldout_before": before, "heldout_after": after, "probe_vs_previous": drift,
        "anchor": None if anchor is None else anchor.diagnostics(), "sibling": sibling_summary,
        "wall_seconds": wall,
        "updates_per_second": (updates - (resumed_from or 0)) / max(wall, 1e-9),
        "snapshot_updates": snapshots, "resumed_from_snapshot": resumed_from,
        "snapshot_rows": [int(r) for r in settings.snapshot_rows],
        "accum_steps": int(trainer.accum_steps), "effective_batch": settings.effective_batch(),
        "rows_per_optimizer_step": _rows_per_step(sampler, int(settings.accum_steps)),
        "snapshots": [{"update": r["update"], "model_sha256": r["files"][MODEL_FILE]["sha256"],
                       "metrics_sha256": r["files"]["metrics.json"]["sha256"]} for r in snapshot_records],
        # Only with averaging on, so the default path's record is unchanged.
        **({} if average_record is None else {"weight_average": average_record}),
        # Only with game weighting on, so the default path's record is unchanged.
        **({} if value_game_info is None else {"value_game_weighting": value_game_info}),
        # Only with the lever on, so the default path's record is unchanged.
        **({} if aux_record is None else {"aux_targets": aux_record}),
        **({} if surprise_info is None else {"policy_surprise": surprise_info}),
        **({} if grad_probe is None else {"trunk_grad_probe": grad_probe}),
        **({} if graphs is None else {"cuda_graphs": graph_counts(graphs, averager)}),
        **({} if holds is None else {"trainer_holds": holds.says()}),
        **({} if rest is None else {"card_rest": rest.says()}),
    }
    write_json_atomic(out_dir / "metrics.json", {"summary": summary, "trainer_metrics": m})
    stamp("post_train_readings", generation=generation)
    inputs = {"init_checkpoint": input_ref(init_checkpoint),
              **{f"gen_{g:04d}": input_ref(run_dir / f"gen_{g:04d}" / "collect" / "manifest.json") for g in gens}}
    if continued and prev_trainer_checkpoint is not None:
        inputs["prev_trainer_checkpoint"] = input_ref(prev_trainer_checkpoint)
    if snapshots:
        # Re-resolve params as well as rehashing. A nearer params.json can
        # supersede the original without changing any of the original files.
        for name, ref in external_inputs.items():
            path = Path(ref["path"])
            if name.endswith("_params"):
                continue  # checked with its checkpoint
            if name.startswith("sl_shard_"):
                changed = input_ref(path) != ref
            else:
                now = _reference_inputs(name, path)
                changed = now[name] != ref or now.get(f"{name}_params") != external_inputs.get(f"{name}_params")
            if changed:
                raise RuntimeError(f"{name} changed during training: {path}; refusing to seal the phase")
    inputs.update(external_inputs)
    inputs["probe"] = input_ref(probe_path)
    if carried_average is not None:
        inputs[wavg.CARRIED_INPUT] = input_ref(carried_average)
    if sibling is not None:
        from chess_anti_engine.simple_rl.sibling import SIDECAR_MANIFEST

        for g in gens:
            inputs[f"sibling_gen_{g:04d}"] = input_ref(Path(str(settings.sibling_dir)) / f"gen_{g:04d}" / SIDECAR_MANIFEST)
    # Each snapshot's files, re-hashed now: the seal vouches for what is on disk.
    snapshot_outputs = {f"snapshot_{r['update']}_{name.split('.')[0]}": input_ref(snapshot_dir(out_dir, r["update"]) / name)
                        for r in snapshot_records for name in (MODEL_FILE, "metrics.json")}
    for r in snapshot_records:
        for name in (MODEL_FILE, "metrics.json"):
            if snapshot_outputs[f"snapshot_{r['update']}_{name.split('.')[0]}"]["sha256"] != r["files"][name]["sha256"]:
                raise RuntimeError(f"snapshot step_{r['update']}/{name} changed after it was written")
    # Run-level view of the ledger: derived from the phases' presented.npz and
    # rewritten by every phase, so it is written BEFORE the manifest seals this one.
    write_json_atomic(run_dir / LEDGER, {"through_generation": generation, "sampling": summary["sampling"],
                                         "presentations": int(settings.presentations),
                                         "trained_on_capped_rows": summary["trained_on_capped_rows"],
                                         "capped_collect_rows": summary["capped_collect_rows"],
                                         "capped_lineage_collects": summary["capped_lineage_collects"],
                                         "generations": histograms, "sl_rows_used": sl_end})
    if resume_files:
        # The seal vouches for the nets: without this a crash of the machine can keep it and lose them.
        _make_durable(out_dir, [out_dir])
    write_manifest(out_dir, stage="train",
                   config={"settings": recorded_settings(settings), "arch": arch,
                           # realised, read off the objects that consumed them
                           "realised": {**({} if average_record is None else {"weight_average": average_record}),
                                        "optimizer": realised_opt, "value_head_lr": value_head_record,
                                        "amp": bool(trainer.use_amp),
                                        "device": str(trainer.device),
                                        "mirror_prob": float(trainer.mirror_prob),
                                        # the rule the sampler tagged every served batch with
                                        "mirror_rule": served_rules[0] if len(served_rules) == 1 else served_rules,
                                        "accum_steps": int(trainer.accum_steps),
                                        "effective_batch": int(settings.batch_size) * int(trainer.accum_steps)}},
                   inputs=inputs, outputs={"model": input_ref(model_path), "presented": input_ref(out_dir / PRESENTED),
                                           **snapshot_outputs, **weight_average_outputs(out_dir, averager)},
                   counts={"updates": updates, "window_rows": sampler.n},
                   seeds={"train": seed, "global_seed_realised": global_seed, "base": settings.seed},
                   # ``ledger_read``: which way the counts of the earlier phases were read (presentation_ledger). Not in the summary,
                   # which is the same either way. The kept tools of ended tests bring a ledger of their own, which says nothing of it.
                   extra={"generation": generation, "summary": summary,
                          **({"ledger_read": said()} if (said := getattr(ahead, "ledger_record", None)) else {})})
    for r in snapshot_records:  # sealed: the resume files have no further use
        for name in _RESUME_FILES:
            (snapshot_dir(out_dir, r["update"]) / name).unlink(missing_ok=True)
    # The event file's last scalars sit in the writer's queue: write them now, so a process that leaves without
    # interpreter teardown (exit_after_durable_outputs) keeps them. Never fails the sealed phase.
    try:
        trainer.writer.close()
    except Exception as exc:
        print(f"[simple_rl] generation {generation}: the trainer's event file was not closed "
              f"({type(exc).__name__}: {exc})", file=sys.stderr, flush=True)
    return summary


def mirror_summary(trainer: Any, sampler: Any, rows: dict[str, np.ndarray], served: np.ndarray,
                   sl_rows: dict[str, np.ndarray] | None, sl_served: np.ndarray, *, tracked: bool) -> dict[str, Any]:
    """The mirror rule the sampler tagged the batches with, the Trainer's mirror_prob, and how many presented rows it
    kept unmirrored: castling-rights rows among the rows this phase presented
    (exact-once), or among the window (with replacement, where presentations are
    not tracked). ``expected_mirrored_share`` is prob x eligible share."""
    enc = getattr(trainer, "_input_history_encoding", None)

    def rights(arrs: dict[str, np.ndarray] | None, idx: np.ndarray | None) -> tuple[int, int]:
        if arrs is None:
            return 0, 0
        if not arrs["x"].shape[0]:
            return 0, 0
        # Reduce to the per-row bool over the WHOLE store first (it copies only the four castling planes),
        # then index that vector: indexing x by the presented rows would copy the full input tensor. A packed
        # window is rebuilt in bounded row chunks (the same bytes, never the whole window at once).
        has = per_row(arrs["x"], lambda x: castling_rights_rows(x, input_history_encoding=enc))
        if idx is not None:
            has = has[idx]
        return int(has.shape[0]), int(has.sum())

    n_own, c_own = rights(rows, served if tracked else None)
    n_sl, c_sl = rights(sl_rows, sl_served) if tracked and sl_served.size else (0, 0)
    n, c = n_own + n_sl, c_own + c_sl
    prob, rule = float(trainer.mirror_prob), str(sampler.mirror_rule)
    eligible = n if rule == MIRROR_RULE_ALL else n - c
    served_by_rule: dict[str, int] = {}
    for r in sampler.served_rules:
        served_by_rule[r] = served_by_rule.get(r, 0) + 1
    return {"rule": rule, "prob": prob, "served_batches_by_rule": served_by_rule,
            "counted_over": "presented" if tracked else "window",
            "rows": n, "castling_rights_rows": c, "sl_rows": n_sl, "sl_castling_rights_rows": c_sl,
            "eligible_rows": eligible, "expected_mirrored_share": prob * eligible / max(n, 1)}


def _rows_per_step(sampler: Any, accum_steps: int) -> dict[str, Any] | None:
    """Exact-once: rows each optimizer step presented (min / max / steps), from the plan served."""
    if not isinstance(sampler, ScheduledSampler) or not sampler.served:
        return None
    sizes = [int(own.size + sl.size) for own, sl in zip(sampler.served, sampler.served_sl, strict=True)]
    per = [sum(sizes[i:i + accum_steps]) for i in range(0, len(sizes), accum_steps)]
    return {"steps": len(per), "min": min(per), "max": max(per), "rows": sum(per)}


# Settings added after snapshots existed, dropped from the resume key at the value older code trained so an unsealed
# phase begun on older code still resumes under that value; any other value is keyed. That value is the field's
# default, except mirror_rule: older code mirrored every row ("all"), the new default is "no_castling_rights", so a
# phase begun on older code resumes only under an explicit "all" and is refused under the new default.
KEY_NEUTRAL_DEFAULTS: dict[str, Any] = {"sibling_loss": "diff", "sibling_order_margin": None,
                                        "sibling_order_min_dq": None, "sibling_unit": "pairs", "mirror_rule": "all",
                                        "value_head_lr_mult": 1.0, "value_game_weighting": "position",
                                        **wavg.OFF_SETTINGS,
                                        **{k: v for k, v in LEVER_OFF_SETTINGS.items() if k != "trunk_grad_probe"}}
# Settings that never enter the key: they change memory, not the update (gradient-equivalent up to float summation
# order), so a phase may resume under another value -- the natural out-of-memory recovery. The term records each
# value per segment in its own state and summary.
# trunk_grad_probe is observation only (no random draw, no .grad, no optimizer): the update is bit-identical.
KEY_EXCLUDED: tuple[str, ...] = ("sibling_chunk_pairs", "pack_window", "trunk_grad_probe")


def _order_form_version() -> int:
    from chess_anti_engine.simple_rl.sibling import ORDER_FORM_VERSION

    return ORDER_FORM_VERSION


def legacy_snapshot_states(out_dir: Path) -> dict[int, dict[str, Any]]:
    """The sibling state of every snapshot with resume files that the #1501-era code
    wrote (its state has no ``chunk_segments``), by update. That code keyed a
    non-default chunk size and recorded it here (``chunk_pairs``), so its key can be
    rebuilt at the chunk the phase actually ran, whatever chunk resumes it."""
    return {u: st for u, st in snapshot_sibling_states(out_dir).items() if "chunk_segments" not in st}


def snapshot_sibling_states(out_dir: Path) -> dict[int, dict[str, Any]]:
    """The sibling state of every snapshot with resume files, by update."""
    out: dict[int, dict[str, Any]] = {}
    for d in Path(out_dir, SNAPSHOTS).glob("step_*"):
        if not ((d / SNAPSHOT_RECORD).is_file() and (d / RESUME_TRAINER).is_file() and (d / RESUME_STATE).is_file()):
            continue
        st = load_resume_state(d).get("sibling")
        if isinstance(st, dict):
            out[int(d.name.split("_")[1])] = st
    return out


def legacy_resume_keys(*, chunks: list[int] | tuple[int, ...] = (), **kw: Any) -> tuple[list[str], list[str]]:
    """Keys the #1501-era code wrote for this same phase, rebuilt at this phase's
    chunk size and at every chunk size in ``chunks`` (those recorded by the
    #1501-era snapshots on disk, ``legacy_snapshot_states``): that code keyed a
    non-default ``--sibling-chunk-pairs``. COMPATIBLE (resumed): a ``diff`` phase,
    at any chunk (chunking is gradient-equivalent). INCOMPATIBLE (refused, never
    deleted): an ``order`` phase written under form version 1 (no version field in
    its key), at any chunk."""
    s: TrainSettings = kw.pop("settings")
    if float(s.w_sibling) <= 0:
        return [], []
    compatible: list[str] = []
    incompatible: list[str] = []
    for c in sorted({int(s.sibling_chunk_pairs), *(int(x) for x in chunks)}):
        sc = replace(s, sibling_chunk_pairs=c)
        if s.sibling_loss == "order":
            incompatible.append(snapshot_resume_key(settings=sc, **kw, order_form=False, key_chunk=c != 64))
        elif c != 64:   # at 64 the #1501-era diff key is this code's own key
            compatible.append(snapshot_resume_key(settings=sc, **kw, key_chunk=True))
    return compatible, incompatible


def snapshot_resume_key(*, settings: TrainSettings, generation: int, init_checkpoint: Path,
                        prev_trainer_checkpoint: Path | None, run_dir: Path, gens: list[int], probe_path: Path,
                        batches: list[tuple[np.ndarray, np.ndarray]], order_form: bool = True,
                        key_chunk: bool = False, carried_average: Path | None = None,
                        external_inputs: dict[str, dict[str, Any]] | None = None) -> str:
    """Identity of one phase attempt: a snapshot resumes only an attempt with
    the same settings, inputs (by sha256) and batch plan. ``order_form=False`` /
    ``key_chunk=True`` rebuild the #1501-era keys (``legacy_resume_keys``)."""
    h = hashlib.sha256()
    for own, sl in batches:
        h.update(np.ascontiguousarray(own, dtype=np.int64).tobytes())
        h.update(b"|")
        h.update(np.ascontiguousarray(sl, dtype=np.int64).tobytes())
        h.update(b"\n")
    keyed = asdict(settings)
    for k, default in KEY_NEUTRAL_DEFAULTS.items():
        if k in keyed and keyed[k] == default:
            del keyed[k]
    for k in KEY_EXCLUDED:
        if not (key_chunk and k == "sibling_chunk_pairs"):
            keyed.pop(k, None)
    ident = {"settings": keyed, "generation": int(generation),
             "init": sha256_file(init_checkpoint),
             "prev": None if prev_trainer_checkpoint is None else sha256_file(prev_trainer_checkpoint),
             "collects": {g: sha256_file(Path(run_dir) / f"gen_{g:04d}" / "collect" / "manifest.json") for g in gens},
             "probe": sha256_file(probe_path), "plan": h.hexdigest()}
    if external_inputs:
        ident["external_inputs"] = external_inputs
    if float(settings.w_sibling) > 0:
        # The sidecar CONTENT, not just its path: a re-materialised sidecar at the
        # same --sibling-dir is another phase. Added only with the term on, so the
        # default key is unchanged.
        from chess_anti_engine.simple_rl.sibling import SIDECAR_MANIFEST

        if settings.sibling_loss == "order" and order_form:
            # The order form's definition changed (version 2: gap-weighted); a phase begun on another version
            # never resumes as this one.
            from chess_anti_engine.simple_rl.sibling import ORDER_FORM_VERSION

            ident["sibling_order_form"] = ORDER_FORM_VERSION
        ident["sibling_sidecars"] = {g: sha256_file(Path(str(settings.sibling_dir)) / f"gen_{g:04d}" / SIDECAR_MANIFEST)
                                     for g in gens}
    if carried_average is not None:
        # The EMA's starting state (the previous phase's average): another start is another phase. Added only when
        # one is carried, so every other key is unchanged.
        ident["weight_average_carried"] = sha256_file(carried_average)
    return hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()
