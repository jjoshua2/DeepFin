"""Strict same-trial CPU resume of one checkpoint folder, read-only.

Clears a restart on new code before it touches a live run (docs/operations.md,
"Clearing a restart with a strict CPU resume"). It does what ``train_trial``
does up to and including the restore: ``TrialConfig`` from a copy of the run's
yaml, the model rebuilt at the checkpoint's topology, a CPU ``Trainer`` without
compile, and ``_restore_checkpoint_or_salvage`` as the checkpoint's owner
trial. Every resume refusal therefore fires here as it would in the run. It
then prints the step, how many model tensors equal the saved ones and the
``CheckpointLoadReport`` fields.

Build the checkpoint folder from copied sidecars plus symlinked ``trainer.pt``
and ``holdout.npz``; nothing here writes to it. ``--replay-dir`` also runs the
read-only replay check (``verify_replay_identity``), never the resume step
``_check_replay_identity``, which can delete a shard. ``--resave-dir`` writes
the restored trainer back out with this checkout's ``Trainer.save``, for an
old-code / new-checkpoint check.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONPATH=<checkout> nice -n 19 \\
        python scripts/strict_resume.py <ckpt_dir> <yaml_copy> \\
        [--replay-dir <trial replay dir>] [--resave-dir <dir>]

Exit status: 0 when the restore and any replay check pass, 1 when the replay
check finds problems, 2 when the resume refuses.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from chess_anti_engine.model import build_model, resume_model_config_from_arch
from chess_anti_engine.train import Trainer, trainer_kwargs_from_config
from chess_anti_engine.tune.replay_identity import verify_replay_identity
from chess_anti_engine.tune.trainable import _build_trial_model_config
from chess_anti_engine.tune.trainable_init import (
    IncompleteResumeCheckpointError,
    _restore_checkpoint_or_salvage,
    peek_checkpoint_arch,
)
from chess_anti_engine.tune.trial_config import TrialConfig
from chess_anti_engine.utils.config_yaml import flatten_run_config_defaults, load_yaml_file


class _FolderCheckpoint:
    """The one method of ``ray.tune.Checkpoint`` the restore path calls."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def to_directory(self) -> str:
        return str(self._path)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strict same-trial CPU resume of one checkpoint folder, read-only.",
    )
    parser.add_argument("ckpt_dir", type=Path, help="checkpoint folder (copied sidecars)")
    parser.add_argument("yaml_copy", type=Path, help="a COPY of the run's yaml")
    parser.add_argument("--replay-dir", type=Path, default=None,
                        help="the trial's replay directory, checked read-only")
    parser.add_argument("--resave-dir", type=Path, default=None,
                        help="write the restored trainer here with this checkout's Trainer.save")
    return parser.parse_args(argv)


def _replay_check(replay_dir: Path, record: dict | None) -> int:
    if record is None:
        print("replay: the checkpoint records no replay window identity (unrecorded)")
        return 0
    check, problems = verify_replay_identity(replay_dir, record)
    print(
        f"replay: trimmed_oldest={check.trimmed} newer={check.newer} "
        f"rows_now={check.rows_now} half_deleted={check.half_deleted} "
        f"no_overlap={check.no_overlap} problems={len(problems)}"
    )
    for problem in problems:
        print(f"replay problem: {problem}")
    return 1 if problems else 0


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
    owner = json.loads((ckpt_dir / "trial_meta.json").read_text(encoding="utf-8"))["owner_trial_id"]
    with tempfile.TemporaryDirectory(prefix="strict_resume_") as tmp:
        scratch = Path(tmp)
        trainer = Trainer(model, model_config=model_cfg, **trainer_kwargs_from_config(
            config | {"device": "cpu", "use_compile": False}, log_dir=scratch / "tb",
        ))
        try:
            restore, _ = _restore_checkpoint_or_salvage(
                config=config, trainer=trainer, device="cpu", trial_id=str(owner),
                trial_dir=scratch / "trial", base_seed=0, active_seed=1,
                rng=np.random.default_rng(1), ckpt=ckpt,
            )
        except IncompleteResumeCheckpointError as exc:
            print(f"REFUSED: {exc}")
            return 2
        report = trainer.last_load_report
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
                f"torch_rng_recorded={report.torch_rng_recorded} "
                f"torch_rng_restored={report.torch_rng_restored} "
                f"sched_problem={report.scheduler_problem!r}"
            )
        recorded = "recorded" if restore.replay_identity is not None else "unrecorded"
        print(
            f"sched_class={type(trainer._scheduler).__name__} "
            f"sched_keys_saved={sorted(payload.get('scheduler') or {})} "
            f"replay_identity={recorded} "
            f"pid_nodes={(restore.restored_pid_state or {}).get('nodes')}"
        )
        status = 0
        if args.replay_dir is not None:
            status = _replay_check(args.replay_dir, restore.replay_identity)
        if args.resave_dir is not None:
            out = Path(args.resave_dir) / "trainer.pt"
            trainer.save(out)
            keys = sorted(torch.load(str(out), map_location="cpu", weights_only=False))
            print(f"resaved {out} keys={keys}")
        return status


if __name__ == "__main__":
    raise SystemExit(main())
