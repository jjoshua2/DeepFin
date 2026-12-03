"""Strict same-trial CPU resume of one checkpoint folder.

Clears a restart on new code before it touches a live run (docs/operations.md,
"Clearing a restart with a strict CPU resume"). It does what ``train_trial``
does up to and including the restore: ``TrialConfig`` from a copy of the run's
yaml, the model rebuilt at the checkpoint's topology, a CPU ``Trainer`` without
compile, and ``_restore_checkpoint_or_salvage`` as the checkpoint's owner
trial. Every resume refusal therefore fires here as it would in the run. It
then prints the step, how many model tensors equal the saved ones and the
``CheckpointLoadReport`` fields.

It changes neither the checkpoint folder nor the replay directory. Build the
folder from copied sidecars plus symlinked ``trainer.pt`` and ``holdout.npz``.
``--replay-dir`` runs the read-only replay check (``verify_replay_identity``;
the resume step never deletes either); it prints a ``WARNING:`` line for a
half-deleted oldest shard the resume will accept and leave in place, and when
the result needs checking. It honours ``CAE_RESUME_ACCEPT_REPLAY`` as the
resume does (a matching fingerprint accepts, a stale or wrong one refuses) and
prints the directory's fingerprint whenever it refuses on replay problems (a
stale value is refused without one: unset it). ``--resave-dir`` is the one
write: the restored trainer, saved with this checkout's ``Trainer.save`` into
a folder that does not exist yet or is empty and is not inside the checkpoint
folder (anything else is refused).

Old code / new checkpoint: resave with this checkout, then run this script
under ``PYTHONPATH=<old checkout>`` against a folder holding the resaved
``trainer.pt``. Every name it imports exists on main since 85b2513
(2026-10-13); the replay check is imported only when the checkpoint records
a replay identity, and report fields an older checkout lacks print as
``n/a``. That older-checkout path has not been run; only this checkout has.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONPATH=<checkout> nice -n 19 \\
        python scripts/strict_resume.py <ckpt_dir> <yaml_copy> \\
        [--replay-dir <trial replay dir>] [--resave-dir <new dir>]

Exit status:
  0  the restore succeeded and any replay check passes as the resume's would
     (no problems, or problems ``CAE_RESUME_ACCEPT_REPLAY`` accepts)
  3  the resume refused: the restore raised (the exception is printed)
  4  the replay check refuses as the resume would: problems that
     ``CAE_RESUME_ACCEPT_REPLAY`` does not accept, or a stale value of it
  Any other nonzero status is a failure of the script itself, not a verdict:
  2 is argparse rejecting the arguments (a ``--resave-dir`` that could
  overwrite a checkpoint included), 1 an uncaught error such as an invalid
  yaml copy (read the traceback).
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chess_anti_engine.model import build_model, resume_model_config_from_arch
from chess_anti_engine.train import Trainer, trainer_kwargs_from_config
from chess_anti_engine.tune.trainable import _build_trial_model_config
from chess_anti_engine.tune.trainable_init import (
    _restore_checkpoint_or_salvage,
    peek_checkpoint_arch,
)
from chess_anti_engine.tune.trial_config import TrialConfig
from chess_anti_engine.utils.config_yaml import flatten_run_config_defaults, load_yaml_file

EXIT_REFUSED = 3
EXIT_REPLAY_PROBLEMS = 4
# trainable_init.RESUME_ACCEPT_REPLAY_ENV, spelled out so an older checkout
# without the constant can still run this file (a test pins the two equal).
ACCEPT_REPLAY_ENV = "CAE_RESUME_ACCEPT_REPLAY"
# Passed when trial_meta.json cannot name the owner: the restore then refuses
# on the missing or incomplete sidecar itself.
_NO_OWNER = "strict-resume-owner-unknown"


class _FolderCheckpoint:
    """The one method of ``ray.tune.Checkpoint`` the restore path calls."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def to_directory(self) -> str:
        return str(self._path)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Strict same-trial CPU resume of one checkpoint folder; changes neither "
            "it nor the replay directory (only --resave-dir writes, to a new folder)."
        ),
    )
    parser.add_argument("ckpt_dir", type=Path, help="checkpoint folder (copied sidecars)")
    parser.add_argument("yaml_copy", type=Path, help="a COPY of the run's yaml")
    parser.add_argument("--replay-dir", type=Path, default=None,
                        help="the trial's replay directory, checked read-only")
    parser.add_argument("--resave-dir", type=Path, default=None,
                        help="a new folder for the restored trainer (Trainer.save)")
    args = parser.parse_args(argv)
    if args.resave_dir is not None:
        why = _resave_refusal(args.ckpt_dir, args.resave_dir)
        if why:
            parser.error(why)
    return args


def _resave_refusal(ckpt_dir: Path, resave_dir: Path) -> str:
    """Why ``--resave-dir`` could overwrite anything or change the checkpoint
    folder, or "" when it cannot: only a folder that does not exist yet, or an
    empty one, outside the checkpoint folder, is accepted."""
    if resave_dir.resolve() == ckpt_dir.resolve():
        return f"--resave-dir {resave_dir} is the checkpoint folder"
    if resave_dir.resolve().is_relative_to(ckpt_dir.resolve()):
        return f"--resave-dir {resave_dir} is inside the checkpoint folder"
    if resave_dir.is_symlink() and not resave_dir.exists():
        return f"--resave-dir {resave_dir} is a link to nothing; use a new folder"
    if not resave_dir.exists():
        return ""
    if not resave_dir.is_dir():
        return f"--resave-dir {resave_dir} is not a folder; use a new folder"
    try:
        if next(resave_dir.iterdir(), None) is not None:
            return f"--resave-dir {resave_dir} is not empty; use a new or empty folder"
    except OSError as exc:
        return f"--resave-dir {resave_dir} cannot be listed ({exc}); use a new folder"
    return ""


def _owner_trial_id(ckpt_dir: Path) -> str:
    try:
        meta = json.loads((ckpt_dir / "trial_meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _NO_OWNER
    owner = meta.get("owner_trial_id") if isinstance(meta, dict) else None
    return str(owner) if owner else _NO_OWNER


def _field(obj: Any, name: str) -> Any:
    """A report field, or "n/a" on a checkout that predates it."""
    return getattr(obj, name, "n/a")


def _replay_check(replay_dir: Path, record: dict | None) -> int:
    """The read-only replay check, with the resume's acknowledgement rule
    (``_check_replay_identity``): problems refuse unless
    ``CAE_RESUME_ACCEPT_REPLAY`` names the directory's current fingerprint,
    and a value set when nothing needs it refuses as stale."""
    ack = os.environ.get(ACCEPT_REPLAY_ENV)
    if record is None:
        print("replay: the checkpoint records no replay window identity (unrecorded)")
        if ack:
            print(f"replay refused: {ACCEPT_REPLAY_ENV} is set but nothing records a "
                  "window (a stale acknowledgement); unset it")
            return EXIT_REPLAY_PROBLEMS
        return 0
    from chess_anti_engine.tune.replay_identity import verify_replay_identity

    check, problems = verify_replay_identity(replay_dir, record)
    print(
        f"replay: trimmed_oldest={check.trimmed} newer={check.newer} "
        f"rows_now={check.rows_now} half_deleted={check.half_deleted} "
        f"no_overlap={check.no_overlap} "
        f"newer_half_deleted={_field(check, 'newer_half_deleted')} "
        f"dangling_at_zero={len(getattr(check, 'dangling_at_zero', ()))} "
        f"newer_reservations={len(getattr(check, 'newer_reservations', ()))} "
        f"problems={len(problems)}"
    )
    for problem in problems:
        print(f"replay problem: {problem}")
    if problems:
        current = _directory_fingerprint(replay_dir)
        if ack is None or ack != current:
            given = f" ({ACCEPT_REPLAY_ENV}={ack} does not match)" if ack else ""
            print(f"replay refused{given}. To resume against the directory exactly as "
                  f"it is now: {ACCEPT_REPLAY_ENV}={current}")
            return EXIT_REPLAY_PROBLEMS
        print(f"WARNING: {ACCEPT_REPLAY_ENV} accepts the directory as it is now "
              "(the resume reports accepted and removes nothing).")
    elif ack:
        print(f"replay refused: {ACCEPT_REPLAY_ENV}={ack} is set but the directory "
              "matches the record (a stale acknowledgement); unset it")
        return EXIT_REPLAY_PROBLEMS
    elif check.no_overlap:
        print(
            "WARNING: no recorded replay shard survives intact; the newer shards pass "
            "on index order alone (a full rollover or a different directory: check "
            "which before restarting). The resume reports verified_no_overlap and "
            "removes nothing."
        )
    # The resume records a half-deleted oldest shard on every accepting path
    # (resume_replay_short_shards), so say so whichever path this is.
    if check.half_deleted is not None:
        print(
            f"WARNING: {check.half_deleted} reads 0 of its "
            f"{check.half_deleted_recorded_rows} recorded rows, files missing: an "
            "unfinished trim. The resume accepts it and leaves it in place (it never "
            "deletes); the buffer opens it at 0 rows."
        )
    if getattr(check, "newer_half_deleted", None) is not None:
        print(
            f"WARNING: {_field(check, 'newer_half_deleted')}, the oldest shard written "
            "after the checkpoint, reads 0 rows with files missing (a trim killed after "
            "a full rollover); the resume leaves it for the buffer's window rule."
        )
    dangling_at_zero = getattr(check, "dangling_at_zero", ())
    if dangling_at_zero:
        print(
            f"WARNING: {len(dangling_at_zero)} recorded link(s) point to targets that do "
            "not exist, recorded at 0 rows (as after a loss accepted at an earlier "
            "resume); the resume leaves them for the buffer's window rule: "
            f"{list(dangling_at_zero[:5])}"
        )
    newer_reservations = getattr(check, "newer_reservations", ())
    if newer_reservations:
        print(
            f"WARNING: {len(newer_reservations)} shard(s) written after the checkpoint "
            "hold 0 rows and read without an error: zero-row index reservations, as "
            "scripts/quarantine_desync_shards.py --apply installs; the resume leaves "
            f"them as they are: {list(newer_reservations[:5])}"
        )
    return 0


def _directory_fingerprint(replay_dir: Path) -> str:
    try:
        from chess_anti_engine.tune.replay_identity import directory_fingerprint
    except ImportError:  # a checkout from before 344eb54
        return "n/a (this checkout has no directory_fingerprint)"
    return directory_fingerprint(replay_dir)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    ckpt_dir: Path = args.ckpt_dir
    config = flatten_run_config_defaults(load_yaml_file(args.yaml_copy))
    tc = TrialConfig.from_dict(config)
    ckpt = _FolderCheckpoint(ckpt_dir)
    model_cfg = _build_trial_model_config(tc)
    arch = peek_checkpoint_arch(ckpt)
    if arch is not None:
        model_cfg = resume_model_config_from_arch(arch, model_cfg)
    model = build_model(model_cfg)
    owner = _owner_trial_id(ckpt_dir)
    with tempfile.TemporaryDirectory(prefix="strict_resume_") as tmp:
        scratch = Path(tmp)
        trainer = Trainer(model, model_config=model_cfg, **trainer_kwargs_from_config(
            config | {"device": "cpu", "use_compile": False}, log_dir=scratch / "tb",
        ))
        try:
            restore, _ = _restore_checkpoint_or_salvage(
                config=config, trainer=trainer, device="cpu", trial_id=owner,
                trial_dir=scratch / "trial", base_seed=0, active_seed=1,
                rng=np.random.default_rng(1), ckpt=ckpt,
            )
        except Exception as exc:  # every resume refusal, whatever its class
            print(f"REFUSED ({type(exc).__name__}): {exc}")
            return EXIT_REFUSED
        report = getattr(trainer, "last_load_report", None)
        payload = torch.load(str(ckpt_dir / "trainer.pt"), map_location="cpu", weights_only=False)
        state = trainer.model.state_dict()
        equal = sum(
            1 for name, saved in payload["model"].items()
            if name in state and torch.equal(state[name].cpu(), saved)
        )
        print(f"startup_source={restore.startup_source} step={trainer.step} "
              f"tensors={len(state)} equal={equal}")
        if report is not None:
            print(
                f"missing={len(report.model_missing)} skipped={len(report.model_shape_skipped)} "
                f"unexpected={len(report.model_unexpected)} opt={report.optimizer_restored} "
                f"sched={report.scheduler_restored} zclip={report.zclip_restored} "
                f"torch_rng_recorded={_field(report, 'torch_rng_recorded')} "
                f"torch_rng_restored={_field(report, 'torch_rng_restored')} "
                f"sched_problem={_field(report, 'scheduler_problem')!r}"
            )
        record = getattr(restore, "replay_identity", None)
        print(
            f"sched_class={type(trainer._scheduler).__name__} "
            f"sched_keys_saved={sorted(payload.get('scheduler') or {})} "
            f"replay_identity={'recorded' if record is not None else 'unrecorded'} "
            f"pid_nodes={(restore.restored_pid_state or {}).get('nodes')}"
        )
        status = 0
        if args.replay_dir is not None:
            status = _replay_check(args.replay_dir, record)
        if args.resave_dir is not None:
            resave_dir = Path(args.resave_dir)
            resave_dir.mkdir(parents=True, exist_ok=True)
            out = resave_dir / "trainer.pt"
            trainer.save(out)
            keys = sorted(torch.load(str(out), map_location="cpu", weights_only=False))
            print(f"resaved {out} keys={keys}")
        return status


if __name__ == "__main__":
    raise SystemExit(main())
