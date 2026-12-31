"""Restore / bootstrap / replay-buffer initialization for the Ray Tune trainable.

Four phases that run once at trial startup (before the main loop):
  * _restore_checkpoint_or_salvage — Ray ckpt or salvage seed pool or fresh
  * _maybe_load_bootstrap          — pre-trained weights for fresh starts
  * _init_replay_buffers           — replay + holdout buffers, seeded
                                     from warmstart / shared / exploit
  * _init_era_probes               — the two FROZEN era-forgetting row sets
"""
from __future__ import annotations

import dataclasses
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Any
from pathlib import Path

import numpy as np
import torch

from chess_anti_engine.tune.startup_intent import enforce_startup
from chess_anti_engine.encoding import input_plane_count
from chess_anti_engine.eval.era_probe import (
    PROBE_ERA,
    PROBE_INWINDOW,
    ProbeSet,
    load_probe_set,
)
from chess_anti_engine.model import (
    check_loop_arch,
    load_state_dict_tolerant,
    reinit_volatility_head_parameters_,
    zero_policy_head_parameters_,
)
from chess_anti_engine.moves import policy_size_for_encoding
from chess_anti_engine.replay import ArrayReplayBuffer, DiskReplayBuffer
from chess_anti_engine.replay.disk_buffer import resume_open_capacity
from chess_anti_engine.replay.shard import (
    copy_or_link_shard,
    iter_shard_paths,
    load_shard_arrays,
)
from chess_anti_engine.tune._utils import (
    DURABLE_GATE_STATE,
    SIDECAR_HOLDOUT_ROWS,
    SIDECAR_PID_STATE,
    SIDECAR_RNG_STATE,
    SIDECAR_TRIAL_META,
    load_optional_json,
    stable_seed_u32 as _stable_seed_u32,
)
from chess_anti_engine.tune.holdout_state import (
    load_holdout_rows,
    read_holdout_arrays,
    restored_holdout_scalars,
)
from chess_anti_engine.tune.recovery import (
    _load_salvage_manifest,
    _load_salvage_manifest_entry,
    _merge_pid_state_from_result_row,
    _select_salvage_seed_slot,
)
from chess_anti_engine.tune.replay_exchange import (
    _latest_trial_result_row,
    _refresh_replay_shards_on_exploit,
    _trial_replay_shard_dir,
)
from chess_anti_engine.tune.trainable_config_ops import (
    _TRAINER_WEIGHT_KEYS,
    _apply_lr_gamma_weights,
    reject_sf_budget_topology,
)
from chess_anti_engine.tune.trainable_metrics import _count_jsonl_rows
from chess_anti_engine.tune.replay_identity import (
    SIDECAR_REPLAY_IDENTITY,
    directory_fingerprint,
    verify_replay_identity,
)
from chess_anti_engine.tune.trial_config import RestoreResult, TrialConfig

log = logging.getLogger(__name__)


def _load_model_only(maybe: Path, trainer, *, device: str, label: str) -> None:
    """Deserialize trainer.pt and load only the model state_dict.

    ``mmap=True`` keeps unread tensors (the optimizer state, ~2x model
    size for Adam-family) on disk so we don't materialize ~120MB of
    moments on the GPU just to ``del`` them.
    """
    ckpt = torch.load(str(maybe), map_location=device, mmap=True)
    check_loop_arch(ckpt.get("arch"), trainer.model)
    load_state_dict_tolerant(trainer.model, ckpt["model"], label=label)
    trainer.reset_optimizer_reference_weights()
    del ckpt


WARM_START_LR_RATIO_DEFAULT = 2.0


def peek_checkpoint_peak_lr(maybe: Path) -> float | None:
    """Read just the donor's ``peak_lr`` from a trainer.pt.

    ``mmap=True`` keeps the model/optimizer tensors on disk (same trick as
    :func:`peek_checkpoint_arch`) so this costs a scalar read, not a 685MB
    materialization. Returns None for absent or unusable optional ``peak_lr``.
    """
    try:
        ckpt = torch.load(str(maybe), map_location="cpu", mmap=True)
    except Exception:
        return None
    try:
        raw = ckpt.get("peak_lr") if isinstance(ckpt, dict) else None
        try:
            value = float(raw) if raw is not None else 0.0
        except (TypeError, ValueError, OverflowError):
            return None
        return value if math.isfinite(value) and value > 0.0 else None
    finally:
        del ckpt


def guard_warm_start_lr(maybe: Path, config: dict, *, source: str) -> None:
    """Refuse a warm start that runs a donor net far above its converged LR.

    A warm start inherits WEIGHTS but not the learning-rate regime those
    weights were converged under. 2026-07-11 the 512x16 swap adopted a net
    converged at ``peak_lr`` 3e-5 into a trial configured ``lr: 0.0003``;
    ``set_peak_lr`` rescales every base LR by ``new/old`` = 10x, so the matrix
    group (``matrix_lr_multiplier: 20``) started at 6e-3 -- double the 0.003
    this project had already recorded as model-destroying. Cost: -494 Elo in
    74 iterations, then 272 iterations spent recovering as the schedule
    decayed back toward the donor's regime. Every checkpoint stored ``peak_lr``
    the whole time and nothing read it.

    ``warm_start_lr_max_ratio: 0`` disables the check.
    """
    limit = float(config.get("warm_start_lr_max_ratio", WARM_START_LR_RATIO_DEFAULT))
    if limit <= 0.0 or "lr" not in config:
        return
    donor = peek_checkpoint_peak_lr(maybe)
    if donor is None:
        return
    new_lr = float(config["lr"])
    if new_lr <= donor * limit:
        return
    raise ValueError(
        f"warm start from {source} would run a net converged at peak_lr "
        f"{donor:.3g} at lr {new_lr:.3g} ({new_lr / donor:.1f}x, limit "
        f"{limit:.1f}x). set_peak_lr rescales EVERY base LR by that factor, so "
        f"with matrix_lr_multiplier the top group goes far higher still. "
        f"Either set lr to <= {donor * limit:.3g} for this restart, or set "
        f"warm_start_lr_max_ratio: 0 to override deliberately."
    )


def peek_checkpoint_arch(ckpt) -> dict | None:
    """Read just the ``arch`` topology dict from a Ray checkpoint's trainer.pt.

    Returns the saved ModelConfig dict (as written by ``Trainer.save``) so the
    model can be rebuilt at the checkpoint's tensor shapes BEFORE the tolerant
    loader runs — otherwise a topology drift (e.g. variable-width FFN) silently
    drops the mismatched blocks and the optimizer moments crash at ``step()``.

    ``mmap=True`` keeps the (large) model/optimizer tensors on disk; only the
    small ``arch`` dict is materialized. Returns None when there is no
    checkpoint, no trainer.pt, or no embedded ``arch`` (older checkpoints) —
    callers then fall back to the config-driven build.
    """
    if ckpt is None:
        return None
    try:
        ckpt_dir = Path(ckpt.to_directory())
    except Exception as exc:
        log.warning("[trial] could not materialize checkpoint dir to peek arch: %s", exc)
        return None
    maybe = ckpt_dir / "trainer.pt"
    if not maybe.exists():
        return None
    try:
        payload = torch.load(str(maybe), map_location="cpu", mmap=True, weights_only=False)
    except Exception as exc:
        log.warning("[trial] could not read checkpoint arch from %s: %s", maybe, exc)
        return None
    arch = payload.get("arch") if isinstance(payload, dict) else None
    return arch if isinstance(arch, dict) else None


# ── Resume completeness ────────────────────────────────────────────────────
# A Ray checkpoint handed to a trial means "continue this run". The owner's rule
# for recovery is that model, optimizer, RNG, sampler and schedule come back
# TOGETHER; a partial restore is never acceptable. Before this check a folder
# without `trainer.pt` restored PID, RNG and trial meta and then trained the
# freshly initialised net, silently (the 2026-12-01 deploy-readiness audit found
# every live checkpoint in exactly that state after an archive pass).
#
# How a first launch is told apart from a broken resume: Ray passes a checkpoint
# ONLY when it restores a trial. A first launch, a fresh bootstrap and a
# salvage-pool import all arrive with ``ckpt is None`` and never reach these
# checks. Salvage keeps its own, deliberately partial, ``salvage_restore_*``
# contract (``_restore_from_salvage_pool``).
#
# Required in every Ray checkpoint (the trial checkpoint writer,
# ``trainable_report._save_trial_checkpoint`` plus the PID persist in
# ``trainable_phases``, writes each of these on every save):
#   trainer.pt        model, optimizer, scheduler, step, peak LR, ZClip EMA
#   trial_meta.json   owner trial (cross-trial detection), global_iter
#                     (iteration/schedule counter), current_window (sampler window)
#   pid_state.json    difficulty controller -- only when sf_pid_enabled
#   rng_state.json    replay sampling RNG -- only for a SAME-trial resume; a
#                     PB2 exploit clone forks a fresh stream by design
# Optional, with the reason:
#   holdout.npz       required when trial_meta.json says holdout_rows_saved > 0;
#                     verify count, saved shape and SHA-256 (when recorded)
#                     on same-trial resume. A zero-row holdout writes no file.
#   replay_identity.json  required when trial_meta.json records replay_fingerprint;
#                     the replay directory is checked against it before the
#                     buffer opens (``_check_replay_identity``; rules in
#                     tune/replay_identity.py). Absent on older checkpoints: WARNING.
#   trainer.pt torch_rng  torch's generator states; installed on a same-trial
#                     resume, refused if recorded but not installable. Absent on
#                     older checkpoints: WARNING.
#   swa_model         present only when SWA is enabled (then required)
#   arch, opt_param_names, grad_clip_mode, fresh_rl_donor_provenance
#                     older writers omitted them; each has a defined fallback
#   Acknowledged migrations: a run config whose config-owned model keys
#                     (``_RESUME_CONFIG_OWNED_ENCODING_KEYS``) differ from the
#                     checkpoint's REFUSES, naming each changed key and the
#                     tensors it re-initialises or drops (``derive_resume_migration``),
#                     unless RESUME_ACCEPT_MIGRATION_ENV names EXACTLY those keys.
#                     Accepted, it is logged and recorded. Any other loss refuses.
#   A POISONED ZClip EMA (non-finite / negative variance) refuses unless
#                     RESUME_RESET_NONFINITE_ZCLIP_ENV=1 (the only override).
#   holdout/EMA/yaml_keys/salvage fields in trial_meta.json  (same)
# After `Trainer.load`, a same-trial resume must also show every model tensor
# loaded and the optimizer and scheduler state accepted (``CheckpointLoadReport``);
# the loader's warm-start fallbacks are a partial restore on a resume. The
# model-only restore of a cross-trial clone whose optimizer family differs is
# the one documented partial path and is left as it was.
RESUME_REQUIRED_TRAINER_KEYS: tuple[str, ...] = (
    "model", "opt", "scheduler", "step", "peak_lr", "zclip",
)
RESUME_REQUIRED_META_KEYS: tuple[str, ...] = (
    "owner_trial_id", "global_iter", "current_window",
)


class IncompleteResumeCheckpointError(RuntimeError):
    """A trial resume whose checkpoint cannot restore every component."""


# The ONE override of the resume completeness check, and it is narrow: a saved
# ZClip EMA that is poisoned (non-finite, or a negative variance) must not be
# loaded, and resetting it silently would be a partial restore. With this
# environment variable set to exactly "1" the resume proceeds with ONLY the
# clip statistics reset; it is logged at WARNING and recorded in the next
# checkpoint's trial_meta.json (``resume_reset_nonfinite_zclip``).
RESUME_RESET_NONFINITE_ZCLIP_ENV = "CAE_RESUME_RESET_NONFINITE_ZCLIP"

# A resume under a run config whose config-owned model keys differ from the
# checkpoint's is a MIGRATION (tensors re-initialised or dropped, or the same
# tensors fed a different encoding). It refuses unless this variable names the
# changed keys, comma-separated, and the set matches the derived set EXACTLY: a
# subset, a superset, or a value set when nothing changed (stale) all refuse.
RESUME_ACCEPT_MIGRATION_ENV = "CAE_RESUME_ACCEPT_MIGRATION"

# Accepts a refused replay check for the directory EXACTLY as it is now: the
# value must equal ``replay_identity.directory_fingerprint`` (printed in the
# refusal). Set when nothing is refused, or with no record, it refuses (stale).
RESUME_ACCEPT_REPLAY_ENV = "CAE_RESUME_ACCEPT_REPLAY"
# Accepts a recorded torch generator state that cannot be installed on a CUDA
# resume (only the value "1"); stale use refuses.
RESUME_ACCEPT_RNG_RESET_ENV = "CAE_RESUME_ACCEPT_RNG_RESET"


def _plain_name(name: str) -> str:
    """A state-dict / parameter name without torch.compile's wrapper segment."""
    return name.removeprefix("_orig_mod.").replace("._orig_mod.", ".")


@dataclass(frozen=True)
class ResumeMigration:
    """How the running model departs from the checkpoint's own ``arch``.

    ``changed`` maps each config-owned key whose run-config value differs from
    the checkpoint's to ``(checkpoint value, run value)``; ``tensors_by_key``
    names the state-dict keys that change alone would add, drop or reshape
    (``None``: the key cannot be built on its own, only together with the other
    changed keys); ``tensors`` is every state-dict key that differs between the
    checkpoint-arch model and the running one.
    """

    changed: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    tensors_by_key: dict[str, tuple[str, ...] | None] = field(default_factory=dict)
    tensors: frozenset[str] = frozenset()

    def describe(self) -> str:
        parts = []
        for key in sorted(self.changed):
            old, new = self.changed[key]
            own = self.tensors_by_key.get(key)
            if own is None:
                what = "tensors: only buildable together with the other changed keys"
            elif own:
                what = f"tensors re-initialised or dropped: {list(own)}"
            else:
                what = "no tensor changes shape -- the SAME weights see a different encoding"
            parts.append(f"{key}: {old!r} -> {new!r} ({what})")
        attributed = {t for own in self.tensors_by_key.values() if own for t in own}
        joint = sorted(self.tensors - attributed)
        if joint:
            parts.append(f"changed only by the combination: {joint}")
        return "; ".join(parts)


def _shape_map(model) -> dict[str, tuple[int, ...]]:
    return {_plain_name(k): tuple(v.shape) for k, v in model.state_dict().items()}


def _shape_diff(a: dict, b: dict) -> frozenset[str]:
    return frozenset(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def derive_resume_migration(arch: dict | None, live_cfg: Any, model) -> ResumeMigration:
    """The migration a resume of a checkpoint with ``arch`` into ``model`` is.

    On resume the model is built with topology from the checkpoint ``arch`` and
    the ``_RESUME_CONFIG_OWNED_ENCODING_KEYS`` from the run config
    (``model.resume_model_config_from_arch``), so the only way the running model
    departs from the checkpoint is through those keys. ``live_cfg`` is the
    running model's ``ModelConfig`` (``Trainer._model_config``); ``model`` is the
    running model (``None``: built from ``live_cfg``). The models are
    built on the ``meta`` device (no memory). No arch (older checkpoints) or no
    live config means nothing is derivable, and any tensor loss then refuses.
    """
    if not isinstance(arch, dict) or live_cfg is None:
        return ResumeMigration()
    from chess_anti_engine.model import (
        _RESUME_CONFIG_OWNED_ENCODING_KEYS,
        build_model,
        model_config_from_manifest_dict,
    )

    saved_cfg = model_config_from_manifest_dict(arch)
    changed = {
        k: (getattr(saved_cfg, k), getattr(live_cfg, k))
        for k in _RESUME_CONFIG_OWNED_ENCODING_KEYS
        if getattr(saved_cfg, k) != getattr(live_cfg, k)
    }
    if not changed:
        return ResumeMigration()
    with torch.device("meta"):
        saved = _shape_map(build_model(saved_cfg))
    by_key: dict[str, tuple[str, ...] | None] = {}
    for key, (_old, new) in changed.items():
        try:
            with torch.device("meta"):
                alone = _shape_map(build_model(dataclasses.replace(saved_cfg, **{key: new})))
        except (ValueError, TypeError, KeyError, RuntimeError):
            by_key[key] = None
            continue
        by_key[key] = tuple(sorted(_shape_diff(saved, alone)))
    if model is None:
        with torch.device("meta"):
            model = build_model(live_cfg)
    return ResumeMigration(
        changed=changed, tensors_by_key=by_key, tensors=_shape_diff(saved, _shape_map(model)),
    )


def _acknowledged_migration_keys() -> frozenset[str] | None:
    raw = os.environ.get(RESUME_ACCEPT_MIGRATION_ENV)
    if raw is None or not raw.strip():
        return None
    return frozenset(k.strip() for k in raw.split(",") if k.strip())


def _json_safe(value: Any) -> Any:
    return value if isinstance(value, (str, int, float, bool, type(None))) else repr(value)


def _refuse_incomplete_resume(ckpt_dir: Path, problems: list[str]) -> None:
    if not problems:
        return
    raise IncompleteResumeCheckpointError(
        f"REFUSING to resume from {ckpt_dir}: the checkpoint is incomplete -- "
        + "; ".join(problems)
        + ". A resume restores model, optimizer, RNG, sampler, schedule and PID "
        "together or not at all; continuing would train a partially fresh run "
        "under the old run's identity. Restore the missing file(s) into this "
        "folder (e.g. from an archive copy), or start a NEW trial deliberately "
        "(fresh launch, or a salvage-pool import) instead of resuming."
    )


def _required_sidecar(ckpt_dir: Path, name: str, what: str, problems: list[str]) -> dict | None:
    path = ckpt_dir / name
    if not path.exists():
        problems.append(f"{name} ({what}) is missing")
        return None
    obj = load_optional_json(path)
    if obj is None:
        problems.append(f"{name} ({what}) exists but is unreadable")
    return obj


def _check_resume_load_report(
    ckpt_dir: Path, trainer, *, migration: ResumeMigration | None = None,
    torch_rng_why: str | None = None,
) -> None:
    """Refuse a same-trial resume that `Trainer.load` restored only in part.

    ``migration`` is ``derive_resume_migration``. A non-empty one refuses unless
    ``RESUME_ACCEPT_MIGRATION_ENV`` names exactly its changed keys; accepted,
    its tensors may come up fresh, and the keys and tensors are logged at
    WARNING and recorded (``trainer.resume_accepted_migration`` -> trial_meta
    and the result row). Any other missing, shape-skipped or unexpected tensor
    -- or dropped optimizer moment -- refuses regardless.
    """
    migration = migration if migration is not None else ResumeMigration()
    migrated = migration.tensors
    report = getattr(trainer, "last_load_report", None)
    if report is None:
        _refuse_incomplete_resume(ckpt_dir, [
            "trainer.pt was loaded but the trainer reported nothing about what "
            "it restored, so completeness cannot be shown",
        ])
        return
    problems: list[str] = []
    ack = _acknowledged_migration_keys()
    if migration.changed:
        wanted = ",".join(sorted(migration.changed))
        if ack != frozenset(migration.changed):
            given = (
                f"{RESUME_ACCEPT_MIGRATION_ENV}={','.join(sorted(ack))} does not match"
                if ack is not None else "it is not acknowledged"
            )
            problems.append(
                "the run config changes config-owned model keys from the "
                f"checkpoint's -- {migration.describe()} -- and {given}. To "
                "continue the run as it was, resume under a copy of ITS OWN yaml; "
                f"to migrate deliberately, set {RESUME_ACCEPT_MIGRATION_ENV}={wanted} "
                "(exactly these keys)"
            )
    elif ack is not None:
        problems.append(
            f"{RESUME_ACCEPT_MIGRATION_ENV}={','.join(sorted(ack))} is set but the "
            "run config changes no config-owned model key from the checkpoint's "
            "(a stale acknowledgement); unset it"
        )
    absent = [k for k in RESUME_REQUIRED_TRAINER_KEYS if k not in report.payload_keys]
    if absent:
        problems.append(f"trainer.pt lacks {absent}")
    fresh = tuple(_plain_name(k) for k in (
        *report.model_missing, *report.model_shape_skipped, *report.model_unexpected,
    ))
    slots_reset = tuple(_plain_name(k) for k in report.optimizer_slots_reset)
    undeclared = sorted({k for k in fresh if k not in migrated})
    if undeclared:
        problems.append(
            "trainer.pt did not load every model tensor, and these are not part "
            f"of a declared migration: {undeclared[:8]}"
            + (f" (+{len(undeclared) - 8} more)" if len(undeclared) > 8 else "")
        )
    if not report.optimizer_restored:
        problems.append("the optimizer state in trainer.pt was rejected (it would cold-start)")
    elif report.optimizer_state_empty:
        problems.append(
            "the optimizer state in trainer.pt holds no per-parameter moments for "
            f"{list(report.optimizer_empty_parts) or ['the optimizer']} although the "
            "checkpoint trained (step > 0); those moments would cold-start"
        )
    undeclared_moments = sorted(k for k in slots_reset if k not in migrated)
    if undeclared_moments:
        problems.append(
            f"the optimizer moments of {undeclared_moments[:5]} did not fit and were dropped"
        )
    if not report.scheduler_restored:
        problems.append(
            "the LR scheduler state in trainer.pt was not restored"
            + (f" ({report.scheduler_problem})" if report.scheduler_problem else "")
        )
    rng_ack = os.environ.get(RESUME_ACCEPT_RNG_RESET_ENV)
    rng_failed = report.torch_rng_recorded and not report.torch_rng_restored
    if rng_failed and rng_ack == "1":
        msg = (
            f"[trial] WARNING: {RESUME_ACCEPT_RNG_RESET_ENV}=1 -- torch's generator "
            f"states in {ckpt_dir}/trainer.pt could not be restored ({torch_rng_why}); "
            "torch's RNG continues from this process's seed. Recorded in "
            "trial_meta.json and the result row."
        )
        print(msg, flush=True)
        log.warning(msg)
        trainer.resume_accepted_rng_reset = True
    elif rng_failed:
        problems.append(
            "torch's generator states in trainer.pt could not be restored"
            + (f" ({torch_rng_why})" if torch_rng_why else "")
            + f"; to resume with torch's RNG reset, set {RESUME_ACCEPT_RNG_RESET_ENV}=1"
        )
    elif rng_ack is not None:
        problems.append(
            f"{RESUME_ACCEPT_RNG_RESET_ENV}={rng_ack} is set but nothing needs it "
            "(a stale acknowledgement); unset it"
        )
    if report.torch_rng_cuda_skipped:
        msg = (
            f"[trial] WARNING: resume from {ckpt_dir}: CPU resume -- torch's CPU "
            "generator was restored; the recorded CUDA generator states were skipped "
            "(no CUDA here; they drive nothing on CPU)"
        )
        print(msg, flush=True)
        log.warning(msg)
    if report.torch_rng_cuda_unrecorded:
        msg = (
            f"[trial] WARNING: resume from {ckpt_dir}: CUDA resume of a checkpoint "
            "that recorded no CUDA generator state (written without CUDA "
            "initialised) -- torch's CPU generator was restored; the CUDA "
            "generators continue from this process's seed"
        )
        print(msg, flush=True)
        log.warning(msg)
    if not report.torch_rng_recorded:
        msg = (
            f"[trial] WARNING: resume from {ckpt_dir}: trainer.pt records no torch "
            "generator state (written before #1627); torch's RNG continues from "
            "this process's seed"
        )
        print(msg, flush=True)
        log.warning(msg)
    if report.swa_expected and not report.swa_restored and not migrated:
        # Under a declared migration the SWA average holds the OLD shapes and
        # cannot load as a whole; it restarts, and the log below says so.
        problems.append("SWA is enabled but trainer.pt's swa_model was not restored")
    if not report.zclip_restored:
        if not report.zclip_payload_poisoned:
            problems.append("the ZClip adaptive EMA in trainer.pt could not be restored")
        elif os.environ.get(RESUME_RESET_NONFINITE_ZCLIP_ENV) == "1":
            msg = (
                f"[trial] WARNING: {RESUME_RESET_NONFINITE_ZCLIP_ENV}=1 -- the "
                f"checkpoint's ZClip EMA in {ckpt_dir} is poisoned (non-finite or "
                "negative variance); ONLY the clip statistics restart warmup, "
                "every other component was restored. Recorded in trial_meta.json."
            )
            print(msg, flush=True)
            log.warning(msg)
            trainer.resume_reset_nonfinite_zclip = True
        else:
            problems.append(
                "the ZClip adaptive EMA in trainer.pt is poisoned (non-finite or "
                "negative variance) and must not be loaded; to resume with ONLY "
                f"the clip statistics reset, set {RESUME_RESET_NONFINITE_ZCLIP_ENV}=1"
            )
    _refuse_incomplete_resume(ckpt_dir, problems)
    if migration.changed:
        swa_note = (
            "; the SWA average restarts" if report.swa_expected and not report.swa_restored else ""
        )
        msg = (
            f"[trial] WARNING: resume from {ckpt_dir}: ACKNOWLEDGED config-owned "
            f"migration ({RESUME_ACCEPT_MIGRATION_ENV}) -- {migration.describe()}"
            f"{swa_note}. Recorded in trial_meta.json and the result row."
        )
        print(msg, flush=True)
        log.warning(msg)
        trainer.resume_accepted_migration = {
            "keys": {
                k: [_json_safe(old), _json_safe(new)]
                for k, (old, new) in sorted(migration.changed.items())
            },
            "tensors": sorted(migration.tensors),
        }


def _restore_from_ray_checkpoint(
    *, ckpt, trainer, config: dict, device: str, trial_id: str, rr: RestoreResult,
) -> tuple[dict | None, dict | None]:
    """Load model/optimizer from a Ray checkpoint dir.

    Returns (restored_trial_meta, restored_rng_state). Caller derives
    ``owner_optimizer`` from trial_meta. Falls back to model-only restore
    if optimizer differs across trials (PB2 exploit clone donor used a
    different optimizer family).
    """
    enforce_startup(config, ckpt)
    ckpt_dir = Path(ckpt.to_directory())
    maybe = ckpt_dir / "trainer.pt"
    rr.holdout_state_dir = ckpt_dir
    # Every required FILE is checked before anything is loaded, so this refusal
    # leaves the trainer and RNG untouched (see "Resume completeness" above).
    problems: list[str] = []
    if not maybe.is_file():
        problems.append(
            "trainer.pt (model, optimizer, scheduler, step, ZClip) is missing"
        )
    restored_trial_meta = _required_sidecar(
        ckpt_dir, SIDECAR_TRIAL_META, "owner trial, global_iter, sampler window", problems,
    )
    same_trial = True
    if restored_trial_meta is not None:
        absent = [k for k in RESUME_REQUIRED_META_KEYS if k not in restored_trial_meta]
        if absent:
            problems.append(f"{SIDECAR_TRIAL_META} lacks {absent}")
        owner = str(restored_trial_meta.get("owner_trial_id", "") or "")
        same_trial = not owner or owner == trial_id
        saved_rows = restored_trial_meta.get("holdout_rows_saved")
        if type(saved_rows) is int and saved_rows > 0 and not (ckpt_dir / SIDECAR_HOLDOUT_ROWS).is_file():
            problems.append(
                f"holdout.npz (the {saved_rows} frozen holdout rows trial_meta.json "
                "says were saved) is missing"
            )
    if (
        same_trial and restored_trial_meta is not None
        and "replay_fingerprint" in restored_trial_meta
    ):
        record = _required_sidecar(
            ckpt_dir, SIDECAR_REPLAY_IDENTITY, "replay window identity", problems,
        )
        if record is not None:
            if record.get("fingerprint") != restored_trial_meta["replay_fingerprint"]:
                problems.append(
                    f"{SIDECAR_REPLAY_IDENTITY} does not match the replay fingerprint "
                    f"{SIDECAR_TRIAL_META} recorded"
                )
            rr.replay_identity = record
    if bool(config.get("sf_pid_enabled", True)):
        rr.restored_pid_state = _required_sidecar(
            ckpt_dir, SIDECAR_PID_STATE, "PID difficulty state", problems,
        )
    else:
        rr.restored_pid_state = load_optional_json(ckpt_dir / SIDECAR_PID_STATE)
    if same_trial:
        restored_rng_state = _required_sidecar(
            ckpt_dir, SIDECAR_RNG_STATE, "replay sampling RNG", problems,
        )
    else:
        restored_rng_state = load_optional_json(ckpt_dir / SIDECAR_RNG_STATE)
    _refuse_incomplete_resume(ckpt_dir, problems)

    arch = peek_checkpoint_arch(ckpt) if same_trial else None
    if same_trial and restored_trial_meta is not None:
        meta = restored_trial_meta
        saved_rows = meta.get("holdout_rows_saved", 0)
        if type(saved_rows) is not int or saved_rows < 0 or (not saved_rows and "holdout_sha256" in meta):
            _refuse_incomplete_resume(ckpt_dir, ["holdout.npz has invalid holdout_rows_saved metadata"])
        elif saved_rows:
            tc = TrialConfig.from_dict(config)
            try:
                arrays = read_holdout_arrays(ckpt_dir / SIDECAR_HOLDOUT_ROWS, meta)
                # A deliberate encoding migration can change the live plane
                # count. Validate the saved set against the original network.
                encoding = (arch or {}).get("input_extra_features", tc.input_extra_features)
                if arrays["x"].shape[1] != input_plane_count(encoding):
                    raise ValueError("input plane count does not match the checkpoint")
                if arrays["policy_target"].shape[1] != policy_size_for_encoding(tc.policy_encoding):
                    raise ValueError("policy width does not match the run")
                rr.verified_holdout = arrays
            except Exception as exc:
                _refuse_incomplete_resume(ckpt_dir, [f"holdout.npz could not be restored ({exc})"])
        elif "holdout_rows_saved" in meta:
            rr.verified_holdout = {}  # zero marker excludes any stale file

    owner_optimizer = (
        str(restored_trial_meta.get("optimizer", "") or "")
        if isinstance(restored_trial_meta, dict) else ""
    )
    current_optimizer = str(config.get("optimizer", "nadamw")).lower()
    model_only_restore = False
    if isinstance(restored_trial_meta, dict):
        owner_trial_id = str(restored_trial_meta.get("owner_trial_id", ""))
        if owner_trial_id and owner_trial_id != trial_id:
            if owner_optimizer:
                model_only_restore = owner_optimizer.lower() != current_optimizer
            elif bool(config.get("search_optimizer", False)):
                model_only_restore = True
    guard_warm_start_lr(maybe, config, source="checkpoint")
    if model_only_restore:
        _load_model_only(maybe, trainer, device=device, label="checkpoint_model_only")
        trainer._init_swa()
        rr.startup_source = "checkpoint_model_only"
    else:
        trainer.load(maybe)
        rr.startup_source = "checkpoint"
        if same_trial:
            restore_torch_rng = getattr(trainer, "restore_checkpoint_torch_rng", None)
            _check_resume_load_report(
                ckpt_dir, trainer,
                torch_rng_why=(
                    str(restore_torch_rng() or "") or None
                    if callable(restore_torch_rng) else "not recorded"
                ),
                migration=derive_resume_migration(
                    arch,
                    getattr(trainer, "_model_config", None),
                    getattr(trainer, "model", None),
                ),
            )
    if "lr" in config:
        # Warmup consumes the restored group LR before the scheduler updates it.
        trainer.set_peak_lr(float(config["lr"]), rescale_current=True)
    return restored_trial_meta, restored_rng_state


def _restore_from_salvage_pool(
    *, config: dict, trainer, device: str, trial_id: str, trial_dir: Path,
    rr: RestoreResult,
) -> dict | None:
    """Load weights + optional optimizer/PID from a salvage seed slot."""
    seed_pool_dir = Path(str(config.get("salvage_seed_pool_dir"))).expanduser()
    if not seed_pool_dir.is_dir():
        raise RuntimeError(f"salvage_seed_pool_dir not found: {seed_pool_dir}")

    # Slot path and donor metadata must come from the same publication, even
    # if another export replaces the pool manifest while restore is running.
    manifest = _load_salvage_manifest(seed_pool_dir)
    picked_dir, picked_slot, num_slots = _select_salvage_seed_slot(
        seed_pool_dir=seed_pool_dir, trial_dir=trial_dir, trial_id=trial_id,
        manifest=manifest,
    )
    if picked_dir is None:
        raise RuntimeError(
            f"salvage requested but no seed slot could be selected for "
            f"trial_id={trial_id} from {seed_pool_dir}"
        )
    maybe = Path(picked_dir) / "trainer.pt"
    if not maybe.exists():
        raise RuntimeError(f"salvage seed missing trainer.pt: {maybe}")

    restored_rng_state = load_optional_json(Path(picked_dir) / SIDECAR_RNG_STATE)
    restored_trial_meta = load_optional_json(Path(picked_dir) / SIDECAR_TRIAL_META)
  # Pools exported before this carry no gate_state.json, which reads as None
  # and leaves the gate exactly where it was: an empty window.
    rr.restored_gate_state = load_optional_json(Path(picked_dir) / DURABLE_GATE_STATE)
    rr.holdout_state_dir = Path(picked_dir)
    if isinstance(restored_trial_meta, dict):
        _apply_restored_holdout_scalars(rr, restored_trial_meta)
  # ⚑ The donor's EMA rides ONLY when the operator also asked for the donor's
  # PID state (review N4). `opp_strength_ema` is opponent_strength smoothed,
  # and opponent_strength is difficulty x winrate -- so importing it while
  # `salvage_restore_pid_state` is false would anchor the scheduler's own
  # objective, for ~10 iterations at alpha 0.3, to a difficulty this process
  # deliberately is NOT running. Production sets the flag true
  # (configs/pbt2_small.yaml), so this changes nothing today; it stops a future
  # default flip from reintroducing the mismatch silently.
        if bool(config.get("salvage_restore_pid_state", False)):
            _apply_restored_opp_strength_ema(rr, restored_trial_meta)
  # The yaml key baseline is deliberately NOT adopted from a pool: a salvage
  # slot was written by a different experiment, so today's yaml differing from
  # its key set says nothing about an operator's recent edit. Only an ordinary
  # resume, which continues the SAME trial, carries it (review B2).
        rr.global_iter = int(restored_trial_meta.get("global_iter", rr.global_iter))
        rr.restored_window = int(restored_trial_meta.get("current_window", rr.restored_window))
        rr.restored_owner_trial_dir = str(
            restored_trial_meta.get("owner_trial_dir", rr.restored_owner_trial_dir)
        )

    rr.startup_source = "salvage"
    rr.seed_warmstart_used = True
    rr.seed_warmstart_slot = int(picked_slot)
    rr.seed_warmstart_slots_total = int(num_slots)
    rr.seed_warmstart_dir = Path(picked_dir)
    rr.seed_warmstart_replay_dir = rr.seed_warmstart_dir / "replay_shards"
    rr.salvage_origin_used = True
    rr.salvage_origin_slot = int(rr.seed_warmstart_slot)
    rr.salvage_origin_slots_total = int(rr.seed_warmstart_slots_total)
    rr.salvage_origin_dir = str(rr.seed_warmstart_dir.resolve())

    seed_entry = _load_salvage_manifest_entry(
        seed_pool_dir=seed_pool_dir, slot=rr.seed_warmstart_slot,
        manifest=manifest,
    )
    manifest_row: dict | None = (
        seed_entry.get("result_row") if isinstance(seed_entry, dict) else None
    )
    if not isinstance(manifest_row, dict):
        manifest_row = None
    donor_cfg = manifest_row.get("config") if manifest_row else None
    if (
        bool(config.get("salvage_restore_donor_config", False))
        and isinstance(donor_cfg, dict)
    ):
        _apply_donor_config_overlay(config, donor_cfg, trainer)

    guard_warm_start_lr(maybe, config, source="salvage pool")
    if bool(config.get("salvage_restore_full_trainer_state", False)):
        trainer.load(maybe)
    else:
        _load_model_only(maybe, trainer, device=device, label="salvage")
    if config.get("salvage_reinit_volatility_heads", False):
        reinit = reinit_volatility_head_parameters_(trainer.model)
        if reinit:
            print(f"[trial] Reinitialized salvage volatility heads: {', '.join(reinit)}")
            trainer.reset_optimizer_reference_weights()
    print(
        f"[trial] salvage warmstart loaded slot={rr.seed_warmstart_slot} "
        f"of {rr.seed_warmstart_slots_total} from {rr.seed_warmstart_dir}"
    )
    if bool(config.get("salvage_restore_pid_state", False)):
        rr.restored_pid_state = load_optional_json(rr.seed_warmstart_dir / SIDECAR_PID_STATE)
        rr.restored_pid_state, pid_manifest_overrides = _merge_pid_state_from_result_row(
            pid_state=rr.restored_pid_state, result_row=manifest_row,
        )
        if pid_manifest_overrides:
            print("[trial] salvage PID overrides from manifest row: " + ", ".join(pid_manifest_overrides))
    return restored_rng_state


def _apply_donor_config_overlay(config: dict, donor_cfg: dict, trainer) -> None:
    """Copy lr/loss-weights from donor manifest row into config + trainer.

    Dual-write pattern: ``config[k] = donor_cfg[k]`` so live YAML reload
    preserves the donor's values across iter boundaries; ``setattr`` (via
    ``_apply_lr_gamma_weights``) makes them take effect before the first
    iteration. ``rescale_current_lr=False`` because the trainer was just
    built — no scheduler progress to rescale against.
    """
    for k in ("lr", *_TRAINER_WEIGHT_KEYS):
        if k in donor_cfg:
            config[k] = donor_cfg[k]
    _apply_lr_gamma_weights(trainer, config, rescale_current_lr=False)


def _apply_restored_holdout_scalars(rr: RestoreResult, restored_trial_meta: dict) -> None:
    """Pull the holdout's scalars out of a checkpoint's trial_meta.json.

    They live here rather than in their own sidecar because ``ShardMeta`` --
    the npz's metadata carrier -- is a closed dataclass that rejects unknown
    keys, and because trial_meta.json is already read on BOTH restore paths
    and already copied into salvage pools. Whether they are honoured depends
    on the rows actually loading; see ``restored_holdout_scalars``.

    ``holdout_ruler`` defaults to "" for every checkpoint written before it
    existed, which the loop reads as "no evidence" and adopts without bumping
    the generation -- the migration, spelled out in
    ``trainable._maybe_bump_generation_on_ruler_change``. It is deliberately
    NOT reconciled by ``restored_holdout_scalars``: losing the rows changes
    the SET, and the measurement that would be applied to them is the same
    either way.
    """
    rr.holdout_frozen = bool(restored_trial_meta.get("holdout_frozen", False))
    rr.holdout_generation = int(restored_trial_meta.get("holdout_generation", 0))
    rr.holdout_ruler = str(restored_trial_meta.get("holdout_ruler", "") or "")


def _apply_restored_yaml_keys(rr: RestoreResult, restored_trial_meta: dict) -> None:
    """Carry the previous process's yaml key set across the restart (review B2).

    Names only, and only the ones that are strings: this feeds a comparison, so
    a malformed entry must shrink the baseline rather than crash a restore.
    """
    banked = restored_trial_meta.get("yaml_keys")
    if not isinstance(banked, list):
        return
    rr.restored_yaml_keys = frozenset(k for k in banked if isinstance(k, str))


def _apply_restored_opp_strength_ema(rr: RestoreResult, restored_trial_meta: dict) -> None:
    """Carry the opponent-strength EMA across the restart (audit T1).

    Read on BOTH restore paths, from the same file the holdout scalars ride in.
    Absent (every checkpoint written before this existed) or non-finite leaves
    ``rr.opp_strength_ema`` at None, which the loop reads as "no restored EMA"
    and falls back to ``best.json`` and then to the re-seed. A stored 0.0 is
    honoured as a value rather than treated as absence, because the loop's
    ``== 0.0`` re-seed is exactly the behaviour this restores around: the EMA of
    a trial whose opponent strength really is 0 must not be re-seeded either.
    """
    if "opp_strength_ema" not in restored_trial_meta:
        return
    try:
        value = float(restored_trial_meta["opp_strength_ema"])
    except (TypeError, ValueError):
        return
    if math.isfinite(value):
        rr.opp_strength_ema = value


def _apply_restored_trial_meta(rr: RestoreResult, restored_trial_meta: dict | None) -> tuple[str, str]:
    """Pull owner/salvage/global-iter fields from checkpoint metadata into ``rr``.
    Returns (owner_trial_id, owner_optimizer)."""
    if not isinstance(restored_trial_meta, dict):
        return "", ""
    _apply_restored_holdout_scalars(rr, restored_trial_meta)
    _apply_restored_opp_strength_ema(rr, restored_trial_meta)
    _apply_restored_yaml_keys(rr, restored_trial_meta)
    rr.restored_owner_trial_dir = str(restored_trial_meta.get("owner_trial_dir", ""))
    rr.salvage_origin_used = bool(restored_trial_meta.get("salvage_origin_used", rr.salvage_origin_used))
    rr.salvage_origin_slot = int(restored_trial_meta.get("salvage_origin_slot", rr.salvage_origin_slot))
    rr.salvage_origin_slots_total = int(
        restored_trial_meta.get("salvage_origin_slots_total", rr.salvage_origin_slots_total)
    )
    rr.salvage_origin_dir = str(restored_trial_meta.get("salvage_origin_dir", rr.salvage_origin_dir or ""))
    rr.global_iter = int(restored_trial_meta.get("global_iter", 0))
    rr.restored_window = int(restored_trial_meta.get("current_window", 0))
    return (
        str(restored_trial_meta.get("owner_trial_id", "")),
        str(restored_trial_meta.get("optimizer", "") or ""),
    )


def _fork_rng_for_exploit_clone(
    *,
    config: dict, trainer, base_seed: int, trial_id: str, trial_dir: Path,
    rr: RestoreResult, owner_trial_id: str, owner_optimizer: str,
) -> np.random.Generator:
    """PB2 exploit clone: fork RNG/torch seeds so recipients don't replay donor
    openings, plus inherit donor's opp_strength_ema. Returns the new RNG."""
    restore_rows = _count_jsonl_rows(trial_dir / "result.json")
    fork_seed = _stable_seed_u32(
        base_seed, trial_id, "exploit", restore_rows, int(getattr(trainer, "step", 0)),
    )
    rr.active_seed = int(fork_seed)
    rng = np.random.default_rng(rr.active_seed)
    torch.manual_seed(rr.active_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rr.active_seed)
    print(
        f"[trial] PB2 exploit restore detected: owner={owner_trial_id} "
        f"recipient={trial_id} fork_seed={rr.active_seed} "
        f"owner_optimizer={owner_optimizer or 'unknown'} "
        f"recipient_optimizer={str(config.get('optimizer', 'nadamw')).lower()} "
        f"restore_mode={rr.startup_source}"
    )
    if rr.restored_owner_trial_dir:
        donor_row = _latest_trial_result_row(Path(rr.restored_owner_trial_dir))
        if donor_row is not None:
            rr.opp_strength_ema = float(donor_row.get(
                "opponent_strength_ema", donor_row.get("opponent_strength", 0.0),
            ))
            print(f"[trial] exploit: inherited donor opp_strength_ema={rr.opp_strength_ema:.1f}")
    return rng


def _restore_checkpoint_or_salvage(
    *,
    config: dict,
    trainer,
    device: str,
    trial_id: str,
    trial_dir: Path,
    base_seed: int,
    active_seed: int,
    rng: np.random.Generator,
    ckpt,
) -> tuple[RestoreResult, np.random.Generator]:
    """Restore from Ray checkpoint, salvage seed pool, or start fresh.

    Mutates *trainer* (model/optimizer load), *config* (donor config overlay),
    and may reseed *rng* on exploit clone.  Returns ``(restore_result, rng)``.
    """
    dispatch = enforce_startup(config, ckpt)
    rr = RestoreResult(active_seed=active_seed)
    if dispatch == "fresh_bootstrap":
        return rr, rng
    restored_rng_state: dict | None = None
    restored_trial_meta: dict | None = None

    if ckpt is not None:
        restored_trial_meta, restored_rng_state = _restore_from_ray_checkpoint(
            ckpt=ckpt, trainer=trainer, config=config, device=device,
            trial_id=trial_id, rr=rr,
        )
    elif isinstance(config.get("salvage_seed_pool_dir"), str) and str(config.get("salvage_seed_pool_dir", "")).strip():
        restored_rng_state = _restore_from_salvage_pool(
            config=config, trainer=trainer, device=device,
            trial_id=trial_id, trial_dir=trial_dir, rr=rr,
        )

    owner_trial_id, owner_optimizer = _apply_restored_trial_meta(rr, restored_trial_meta)
    rr.cross_trial_restore = bool(
        ckpt is not None and owner_trial_id and owner_trial_id != trial_id
    )
    if rr.cross_trial_restore:
        if rr.startup_source == "checkpoint":
            rr.startup_source = "exploit_restore"
        elif rr.startup_source == "checkpoint_model_only":
            rr.startup_source = "exploit_restore_model_only"

    if restored_rng_state is not None and not rr.cross_trial_restore:
        try:
            rng.bit_generator.state = restored_rng_state
  # Set only after the checkpointed generator is actually installed. A
  # missing sidecar, a rejected state, and a cross-trial fork leave it
  # false, so the buffer still consumes one prefetch seed from a fresh
  # stream.
            rr.sampling_rng_restored = True
        except (ValueError, TypeError, KeyError) as exc:
            if ckpt is not None:
                # A same-trial resume whose sampling RNG cannot be installed is
                # a partial restore (see "Resume completeness" above).
                _refuse_incomplete_resume(Path(ckpt.to_directory()), [
                    f"{SIDECAR_RNG_STATE} (replay sampling RNG) was rejected: {exc}",
                ])
            log.warning(
                "[trial] failed to restore RNG state from checkpoint (%s); continuing with current rng",
                exc,
            )

    if ckpt is not None and rr.cross_trial_restore:
        rng = _fork_rng_for_exploit_clone(
            config=config, trainer=trainer, base_seed=base_seed,
            trial_id=trial_id, trial_dir=trial_dir, rr=rr,
            owner_trial_id=owner_trial_id, owner_optimizer=owner_optimizer,
        )

    return rr, rng


def _maybe_load_bootstrap(
    *,
    tc: TrialConfig,
    trainer,
    device: str,
    ckpt,
    restore: RestoreResult,
) -> None:
    """Load pre-trained bootstrap model weights on fresh start (no checkpoint/warmstart).

    No ``bootstrap_checkpoint`` means random weights on purpose. One that is named
    but missing is refused: the run would train a random net in its place.

    IMPORTANT: Only loads MODEL WEIGHTS — skips optimizer/scheduler/step.
    The bootstrap was trained for ~13k steps with its own LR schedule; carrying that
    state causes: (1) step=13323 skips warmup entirely, (2) scheduler resumes
    mid-cosine-cycle with near-zero LR then spikes on restart, (3) optimizer momentum
    buffers from bootstrap data cause wrong gradient directions on selfplay data,
    (4) PB2's lr perturbation has no effect because scheduler's base_lr is locked.
    """
    startup_config = dict(tc._rl_startup_settings)
    if tc.rl_startup_intent is not None or tc.rl_startup_contract is not None:
        startup_config.update(
            rl_startup_intent=tc.rl_startup_intent, rl_startup_contract=tc.rl_startup_contract,
        )
    startup_config.update(
        bootstrap_handoff_mode=tc.bootstrap_handoff_mode,
        bootstrap_checkpoint=tc.bootstrap_checkpoint,
        bootstrap_checkpoint_sha256=tc.bootstrap_checkpoint_sha256,
        bootstrap_model_contract=tc.bootstrap_model_contract,
    )
    dispatch = enforce_startup(startup_config, ckpt)
    if dispatch == "fresh_bootstrap":
        from chess_anti_engine.tune.fresh_rl_donor import load_fresh_donor
        load_fresh_donor(
            config={
                **startup_config,
                "bootstrap_handoff_mode": tc.bootstrap_handoff_mode,
                "bootstrap_checkpoint": tc.bootstrap_checkpoint,
                "bootstrap_checkpoint_sha256": tc.bootstrap_checkpoint_sha256,
                "bootstrap_model_contract": tc.bootstrap_model_contract,
                "bootstrap_zero_policy_heads": tc.bootstrap_zero_policy_heads,
                "bootstrap_reinit_volatility_heads": tc.bootstrap_reinit_volatility_heads,
            },
            trainer=trainer, checkpoint=ckpt, restore=restore,
            torch_module=torch,
        )
        return
    if not (tc.bootstrap_checkpoint and ckpt is None and (not restore.seed_warmstart_used)):
        return
    bp = Path(tc.bootstrap_checkpoint)
    if not bp.is_file():
        raise RuntimeError(
            f"bootstrap_checkpoint names a file that is not there: {bp} (looked at "
            f"{bp.absolute()}; a relative path is read from the trial's own folder). "
            "Refusing to train from random weights in its place. Put the file back or "
            "name another one by its absolute path; for random weights on purpose, set "
            "bootstrap_checkpoint: null and start with --fresh."
        )
    print(f"[trial] Loading pre-trained bootstrap model weights: {bp}")
    ckpt_data = torch.load(str(bp), map_location=device)
    model_sd = ckpt_data.get("model") or ckpt_data.get("model_state_dict") or ckpt_data
    check_loop_arch(ckpt_data.get("arch"), trainer.model)
    load_state_dict_tolerant(trainer.model, model_sd, label="bootstrap")
    if tc.bootstrap_zero_policy_heads:
        zeroed = zero_policy_head_parameters_(trainer.model)
        if zeroed:
            print(f"[trial] Zeroed bootstrap policy heads: {', '.join(zeroed)}")
    if tc.bootstrap_reinit_volatility_heads:
        reinit = reinit_volatility_head_parameters_(trainer.model)
        if reinit:
            print(f"[trial] Reinitialized bootstrap volatility heads: {', '.join(reinit)}")
    trainer.reset_optimizer_reference_weights()
  # Re-sync SWA with the newly loaded weights (AveragedModel deep-copies at init).
    trainer._init_swa()
    del ckpt_data


def _seed_replay_from_warmstart(
    *, restore: RestoreResult, replay_shard_dir: Path,
) -> None:
    """Salvage-seed warmstart: only when no shards exist locally and not cross-trial restore."""
    if not (
        restore.seed_warmstart_used
        and not restore.cross_trial_restore
        and restore.seed_warmstart_replay_dir is not None
        and restore.seed_warmstart_replay_dir.is_dir()
        and not iter_shard_paths(replay_shard_dir)
    ):
        return
    replay_shard_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for sp in iter_shard_paths(restore.seed_warmstart_replay_dir):
        copy_or_link_shard(sp, replay_shard_dir / sp.name)
        copied += 1
    if copied:
        print(
            f"[trial] Seeded {copied} replay shards from salvage slot "
            f"{restore.seed_warmstart_slot} ({restore.seed_warmstart_replay_dir})"
        )


def _seed_replay_from_shared_shards(
    *, tc: TrialConfig, restore: RestoreResult, replay_shard_dir: Path,
) -> int:
    """Iter-0 shared-bootstrap seed: only on fresh start (no shards + not cross-trial)."""
    if (
        not tc.shared_shards_dir
        or iter_shard_paths(replay_shard_dir)
        or restore.cross_trial_restore
    ):
        return 0
    src = Path(tc.shared_shards_dir)
    if not src.is_dir():
        return 0
    replay_shard_dir.mkdir(parents=True, exist_ok=True)
    expected_policy_size = policy_size_for_encoding(tc.policy_encoding)
    copied = 0
    skipped_policy = 0
    for sp in iter_shard_paths(src):
        try:
            arrs, meta = load_shard_arrays(sp, lazy=True)
            shard_policy_size = int(meta.get("policy_size") or np.asarray(arrs["policy_target"]).shape[1])
        except Exception as exc:
            log.warning("Skipping unreadable shared seed shard %s: %s", sp, exc)
            continue
        if shard_policy_size != expected_policy_size:
            skipped_policy += 1
            continue
        copy_or_link_shard(sp, replay_shard_dir / sp.name)
        copied += 1
    if copied:
        print(f"[trial] Seeded {copied} shared iter-0 shards from {src}")
    if skipped_policy:
        print(
            f"[trial] Skipped {skipped_policy} shared iter-0 shards from {src} "
            f"with policy size != {expected_policy_size}"
        )
    return int(copied)


def _refresh_replay_after_exploit(
    *, tc: TrialConfig, config: dict, restore: RestoreResult,
    replay_shard_dir: Path, trial_dir: Path, current_window: int,
) -> int:
    """Run exploit-replay refresh + bump current_window to fit the kept shards.

    The window pre-bump prevents DiskReplayBuffer's _enforce_window from
    aggressively evicting on the first add_many post-restore.
    """
    if not (restore.cross_trial_restore and tc.exploit_replay_refresh_enabled):
        return current_window
    donor_trial_dir = (
        Path(restore.restored_owner_trial_dir).expanduser()
        if restore.restored_owner_trial_dir else None
    )
    refresh_summary = _refresh_replay_shards_on_exploit(
        config=config,
        replay_shard_dir=replay_shard_dir,
        recipient_trial_dir=trial_dir,
        donor_trial_dir=donor_trial_dir,
        keep_recent_fraction=tc.exploit_replay_local_keep_recent_fraction,
        keep_older_fraction=tc.exploit_replay_local_keep_older_fraction,
        donor_shards=tc.exploit_replay_donor_shards,
        donor_skip_newest=tc.exploit_replay_skip_newest,
        shard_size=tc.shard_size,
        holdout_fraction=tc.holdout_fraction,
    )
    print(
        "[trial] replay refresh after exploit: "
        f"local_before={refresh_summary['local_before']} "
        f"deleted={refresh_summary['local_deleted']} "
        f"local_recent_deleted={refresh_summary['local_recent_deleted']} "
        f"local_older_deleted={refresh_summary['local_older_deleted']} "
        f"after_keep={refresh_summary['local_after_keep']} "
        f"donor_available={refresh_summary['donor_available']} "
        f"donor_selected={refresh_summary['donor_selected']} "
        f"donor_copied={refresh_summary['donor_copied']} "
        f"final={refresh_summary['local_final']}"
    )
    kept = iter_shard_paths(replay_shard_dir)
    if kept:
        new_window = max(int(current_window), len(kept) * tc.shard_size)
        print(
            f"[trial] exploit restore: pre-set window={new_window} "
            f"for {len(kept)} kept shards"
        )
        return new_window
    return current_window


def _check_replay_identity(*, restore: RestoreResult, replay_shard_dir: Path) -> None:
    """Refuse a same-trial resume whose replay directory is not the window the
    checkpoint recorded (beyond newer shards and oldest-first trimming), unless
    ``RESUME_ACCEPT_REPLAY_ENV`` names the directory's current fingerprint."""
    ack = os.environ.get(RESUME_ACCEPT_REPLAY_ENV)
    if restore.startup_source != "checkpoint" or restore.cross_trial_restore:
        return
    if restore.replay_identity is None:
        if ack:
            raise IncompleteResumeCheckpointError(
                f"REFUSING to resume: {RESUME_ACCEPT_REPLAY_ENV}={ack} is set but the "
                "checkpoint records no replay window identity (a stale "
                "acknowledgement); unset it"
            )
        restore.replay_check = "unrecorded"
        msg = (
            f"[trial] WARNING: resume: the checkpoint records no replay window "
            f"identity (written before #1627); {replay_shard_dir} is used unchecked"
        )
        print(msg, flush=True)
        log.warning(msg)
        return
    check, problems = verify_replay_identity(replay_shard_dir, restore.replay_identity)
    if problems:
        current = directory_fingerprint(replay_shard_dir)
        if ack != current:
            given = (
                f" ({RESUME_ACCEPT_REPLAY_ENV}={ack} does not match)" if ack else ""
            )
            raise IncompleteResumeCheckpointError(
                f"REFUSING to resume: the replay directory {replay_shard_dir} is not the "
                "window the checkpoint recorded -- " + "; ".join(problems) + f"{given}. "
                "Restore the replay directory the run was using, or start a NEW trial "
                "deliberately. To resume against the directory exactly as it is now, "
                f"set {RESUME_ACCEPT_REPLAY_ENV}={current}"
            )
        restore.replay_check = "accepted"
        restore.replay_accepted = {"fingerprint": current, "problems": problems}
        msg = (
            f"[trial] WARNING: resume: {RESUME_ACCEPT_REPLAY_ENV} accepts the replay "
            f"directory {replay_shard_dir} (fingerprint {current}) despite: "
            + "; ".join(problems) + ". Recorded in trial_meta.json and the result row."
        )
        print(msg, flush=True)
        log.warning(msg)
    else:
        if ack:
            raise IncompleteResumeCheckpointError(
                f"REFUSING to resume: {RESUME_ACCEPT_REPLAY_ENV}={ack} is set but the "
                f"replay directory {replay_shard_dir} matches the checkpoint's record "
                "(a stale acknowledgement); unset it"
            )
        restore.replay_check = "verified_no_overlap" if check.no_overlap else "verified"
        if check.no_overlap and check.recorded_shards == 0:
            msg = (
                f"[trial] WARNING: resume: the checkpoint recorded an empty replay "
                f"window, so nothing ties the {check.newer} shard(s) now in "
                f"{replay_shard_dir} to it; they pass on index order alone. Result "
                "row: resume_replay_check=verified_no_overlap."
            )
            print(msg, flush=True)
            log.warning(msg)
        elif check.no_overlap:
            msg = (
                f"[trial] WARNING: resume: no shard of the checkpoint's recorded replay "
                f"window survives intact in {replay_shard_dir}; its {check.newer} newer "
                "shard(s) pass on index order alone. A full window rollover since the "
                "checkpoint (resuming a checkpoint older than one window) looks like "
                "this, and so does a different directory whose shard indices are all "
                "higher. Nothing in it is deleted. Result row: "
                "resume_replay_check=verified_no_overlap."
            )
            print(msg, flush=True)
            log.warning(msg)
    trimmed = check.trimmed
    if check.half_deleted is not None:
        restore.replay_short_shards = (check.half_deleted,)
        # The resume check never deletes or changes anything on disk. The shard
        # a killed trim left half-deleted is left for the buffer, whose open
        # tracks it at the rows it really reads (0) and whose window rule trims
        # it; its rows are never loaded.
        msg = (
            f"[trial] WARNING: resume: {check.half_deleted} reads 0 of its "
            f"{check.half_deleted_recorded_rows} recorded rows (a window trim that did "
            "not finish); the resume check never deletes, so it is left as it is and "
            "the buffer opens it at 0 rows"
        )
        print(msg, flush=True)
        log.warning(msg)
    if check.newer_half_deleted is not None:
        msg = (
            f"[trial] WARNING: resume: {check.newer_half_deleted}, the oldest replay "
            "shard written after the checkpoint, reads 0 rows with files missing (a "
            "window trim killed after a full rollover); it is left as it is for the "
            "buffer's window rule"
        )
        print(msg, flush=True)
        log.warning(msg)
    if check.dangling_at_zero:
        msg = (
            f"[trial] WARNING: resume: {len(check.dangling_at_zero)} recorded replay "
            "link(s) still point to targets that do not exist; the checkpoint recorded "
            "them at 0 rows (as after a loss accepted at an earlier resume), so the "
            "window lost nothing since; they are left for the buffer's window rule: "
            f"{list(check.dangling_at_zero[:5])}"
        )
        print(msg, flush=True)
        log.warning(msg)
    if check.newer_reservations:
        msg = (
            f"[trial] WARNING: resume: {len(check.newer_reservations)} replay shard(s) written "
            "after the checkpoint hold 0 rows and read without an error: zero-row index "
            "reservations, as scripts/quarantine_desync_shards.py --apply installs. "
            f"They hold nothing and are left as they are: {list(check.newer_reservations[:5])}"
        )
        print(msg, flush=True)
        log.warning(msg)
    restore.replay_shards_trimmed = trimmed
    restore.replay_shards_newer = check.newer
    print(
        f"[trial] resume: replay window {restore.replay_check} against the checkpoint "
        f"record (trimmed_oldest={trimmed} newer={check.newer} "
        f"rows_now={check.rows_now})",
        flush=True,
    )


def _init_replay_buffers(
    *,
    tc: TrialConfig,
    config: dict,
    restore: RestoreResult,
    trial_dir: Path,
    work_dir: Path,
    rng,
    ckpt,
) -> tuple:
    """Set up replay + holdout buffers, seeding shards from warmstart/shared/exploit.

    Returns ``(buf, holdout_buf, current_window, replay_shard_dir,
    selfplay_shards_dir)``.
    """
  # Before any shard seeding or worker launch: the workers this trial launches
  # (after this call, in train_trial) would refuse every session on this
  # combination.
    reject_sf_budget_topology(config)

    current_window = tc.replay_window_start
    replay_shard_dir = _trial_replay_shard_dir(config=config, trial_dir=trial_dir)
    # BEFORE anything seeds or opens the directory: opening enforces the window,
    # which deletes shards (see tune.replay_identity for the rules).
    _check_replay_identity(restore=restore, replay_shard_dir=replay_shard_dir)
    selfplay_shards_dir = work_dir / "selfplay_shards"
    selfplay_shards_dir.mkdir(parents=True, exist_ok=True)

    _seed_replay_from_warmstart(restore=restore, replay_shard_dir=replay_shard_dir)
    shared_shards_loaded = _seed_replay_from_shared_shards(
        tc=tc, restore=restore, replay_shard_dir=replay_shard_dir,
    )
    current_window = _refresh_replay_after_exploit(
        tc=tc, config=config, restore=restore,
        replay_shard_dir=replay_shard_dir, trial_dir=trial_dir,
        current_window=current_window,
    )
  # Apply saved window BEFORE constructing the buffer so enforce_window
  # inside __init__ doesn't trim data we intend to keep on resume, while still
  # honoring a live-reduced replay_window_max after restart.
    if restore.restored_window > 0:
        current_window = min(max(current_window, restore.restored_window), tc.replay_window_max)
  # No saved window on a resume or salvage: __init__ would delete down to
  # replay_window_start, and the capacity bump below cannot restore shards
  # it already unlinked. Open at the configured max instead. A positive
  # restored_window still constructs at current_window, so an intentional
  # shrink keeps trimming.
    open_capacity = resume_open_capacity(
        current_window=current_window,
        replay_window_max=tc.replay_window_max,
        restored_window=restore.restored_window,
        durable_resume=ckpt is not None or restore.seed_warmstart_used,
    )

    buf = DiskReplayBuffer(
        open_capacity,
        shard_dir=replay_shard_dir,
        rng=rng,
  # The production writer: this is the buffer live training ingests shards
  # into and enforces the sliding window with, so it must be writable. It is
  # also the one buffer that is SUPPOSED to evict -- the window trim above is
  # deliberate, not the G12 hazard.
        read_only=False,
        input_planes=input_plane_count(tc.input_extra_features),
        upgrade_v1_planes=tc.replay_upgrade_v1_planes,
        shuffle_cap=tc.shuffle_buffer_size,
        shard_size=tc.shard_size,
        refresh_interval=tc.shuffle_refresh_interval,
        refresh_shards=tc.shuffle_refresh_shards,
        shard_recency_exponent=tc.replay_shard_recency_exponent,
        draw_cap_frac=tc.shuffle_draw_cap_frac,
        wl_max_ratio=tc.shuffle_wl_max_ratio,
        sf_gap_priority_weight=tc.replay_sf_gap_priority_weight,
        fast_low_surprise_priority=tc.replay_fast_low_surprise_priority,
        diff_focus_pol_scale=tc.diff_focus_pol_scale,
        diff_focus_q_weight=tc.diff_focus_q_weight,
        preserve_sampling_rng=restore.sampling_rng_restored,
    )

  # Preserve intentionally seeded replay (resume, salvage warmstart, shared-shard
  # bootstrap), but keep plain fresh starts at replay_window_start so easy early
  # games evict promptly instead of inheriting stale local shards.
    seeded_replay_start = bool(ckpt is not None or restore.seed_warmstart_used or shared_shards_loaded > 0)
    if seeded_replay_start:
        current_window = min(
            max(int(current_window), len(buf), int(restore.restored_window)),
            int(tc.replay_window_max),
        )
    buf.capacity = int(current_window)
  # shuffle_cap / refresh_interval are consumed ONLY by the DiskReplayBuffer
  # constructor, so a resume that silently restored the launch value would leave
  # no trace on any per-iteration row -- these were the two keys in the 2026-08-01
  # params.json audit with no effect-level observable at all. Read them back off
  # the constructed object, never off `tc`: a config echo proves the yaml parsed,
  # not that the buffer consumed it. `shuffle_cap_eff` is the separate question,
  # since _effective_shuffle_cap() clamps to capacity and would silently shrink a
  # configured cap that exceeds the window.
    print(
        f"[trial] buffer init: startup_source={restore.startup_source} "
        f"seeded={seeded_replay_start} cross_trial={restore.cross_trial_restore} "
        f"len(buf)={len(buf)} capacity={buf.capacity} "
        f"tracked_shards={len(buf._shard_paths)} total_pos={buf._total_positions} "
        f"shuffle_cap={buf._shuffle_cap} shuffle_cap_eff={buf._effective_shuffle_cap()} "
        f"refresh_interval={buf._refresh_interval} refresh_shards={buf._refresh_shards} "
  # Read off the CONSTRUCTED buffer for the same reason as the two above, and
  # placed on THIS line rather than only on the buffer's own `[disk_buf] shard
  # draw` line because audit_realized_config.py names this print as the
  # effect-level observable for construction-only keys -- so a new key of that
  # class has to appear where the audit already points.
        f"shard_recency_exponent={buf._shard_recency_exponent} "
        f"upgrade_v1_planes={tc.replay_upgrade_v1_planes}"
    )
    holdout_buf = ArrayReplayBuffer(tc.holdout_capacity, rng=rng)
    _restore_holdout_buffer(tc=tc, restore=restore, holdout_buf=holdout_buf)

    return buf, holdout_buf, current_window, replay_shard_dir, selfplay_shards_dir


def _init_era_probes(*, tc: TrialConfig) -> dict[str, ProbeSet]:
    """Load the two frozen era-forgetting row sets. Empty dict == probes off.

    Called ONCE per trial process, which is what makes the three keys behind it
    construction-only (see ``trainable_config_ops``). The loader prints one
    line per set with the set's DIGEST and row count, read off the loaded
    arrays rather than off config — the effect-level observable an operator
    checks on the first row after a restart, exactly as ``[trial] buffer init:``
    is for the replay knobs.

    Deliberately NOT lazily constructed inside the iteration loop the way the
    prefetcher and async eval are. Those flip a behaviour on; this decides WHAT
    a published column is measured over, and a column that silently changes
    ruler mid-run is the failure the classification exists to prevent. A probe
    added by a live yaml edit would produce a column whose early rows are nan
    and whose later rows are a different measurement, with nothing in the file
    to mark the seam.

    Never raises: ``load_probe_set`` returns None with a printed reason for
    every failure, and a missing probe costs the run nothing but the column.
    """
    probes: dict[str, ProbeSet] = {}
    planes = input_plane_count(tc.input_extra_features)
    width = policy_size_for_encoding(tc.policy_encoding)
    for label, raw_path in (
        (PROBE_ERA, tc.era_probe_path),
        (PROBE_INWINDOW, tc.era_probe_inwindow_path),
    ):
        loaded = load_probe_set(
            raw_path, label=label, max_rows=tc.era_probe_rows,
            expected_planes=planes, expected_policy_size=width,
            expects_relations=bool(tc.use_dynamic_relations or tc.policy_dynamic_relations),
        )
        if loaded is not None:
            probes[label] = loaded
    if probes and len(probes) < 2:
        # The PAIR is the instrument; one leg alone reads as "the net moved"
        # and cannot separate forgetting from ordinary progress. Still worth
        # running -- a lone era curve is the hinge signal the 07-31 run lacked
        # -- but the operator must not read the level as the signature.
        print(
            f"[probe] only {sorted(probes)} configured: probe_gap_* will read "
            f"nan. The DIVERGENCE of the era/in-window pair is the treadmill "
            f"fingerprint; a single set's level moves with anything that moves "
            f"the net.",
            flush=True,
        )
    return probes


def _restore_holdout_buffer(
    *, tc: TrialConfig, restore: RestoreResult, holdout_buf: ArrayReplayBuffer,
) -> None:
    """Refill the holdout from the checkpoint and settle its frozen/generation.

    Writes the reconciled scalars back onto ``restore`` so the trial loop can
    pick them up; they are the checkpoint's state, and this is the point at
    which we learn whether the rows behind them actually came back.

    A shrunk ``holdout_capacity`` is handled by ``add_many_arrays`` itself,
    which enforces capacity as it appends — the oldest rows drop, exactly as
    they would have during ingest.

    On a PB2 exploit clone the DONOR's holdout comes along, which is right: a
    holdout is data, not lineage, and the recipient's best-model record is
    deleted separately by ``_reset_best_on_cross_trial_restore``, so there is
    no stale number left to be compared against it.
    """
    rows = load_holdout_rows(
        state_dir=restore.holdout_state_dir,
        holdout_buf=holdout_buf,
        expected_planes=input_plane_count(tc.input_extra_features),
        expected_policy_size=policy_size_for_encoding(tc.policy_encoding),
        verified_holdout=restore.verified_holdout,
    )
    restore.verified_holdout = None
    restore.holdout_frozen, restore.holdout_generation = restored_holdout_scalars(
        rows_restored=rows,
        stored_frozen=restore.holdout_frozen,
        stored_generation=restore.holdout_generation,
        had_stored_state=restore.holdout_state_dir is not None,
    )
    if restore.holdout_frozen and tc.freeze_holdout_at <= 0:
  # Freezing is one-way inside a process, so with the flag now durable the
  # config has to stay the authority or there would be no way back: an
  # operator who sets freeze_holdout_at to 0 and restarts means "stop
  # freezing", and before the holdout was persisted the restart itself was
  # what delivered that.
        print(
            "[trial] restored holdout was frozen but freeze_holdout_at is off; "
            "unfreezing so ingest resumes filling it",
            flush=True,
        )
        restore.holdout_frozen = False
    print(
        f"[trial] holdout init: restored_rows={rows} len={len(holdout_buf)} "
        f"capacity={holdout_buf.capacity} frozen={restore.holdout_frozen} "
        f"generation={restore.holdout_generation} "
        f"ruler={restore.holdout_ruler or 'unrecorded'} "
        f"source={restore.holdout_state_dir if restore.holdout_state_dir is not None else 'fresh'}",
        flush=True,
    )
