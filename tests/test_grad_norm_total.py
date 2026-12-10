"""`grad_norm_total` / `grad_norm_matrix`: the whole-model and matrix-group grad norms.

Under a split optimizer (Muon or Aurora for the matrix group + AdamW for the
rest) the clip acts on the AdamW group alone, so `grad_norm_mean` and
`grad_norm_adamw` EXCLUDE the matrix tensors, while under NAdamW they are the
whole model. A NAdamW run's `grad_norm_mean` against a split run's therefore
compares two different quantities. `grad_norm_total` is the pre-clip norm over
every trainable gradient for every optimizer; `grad_norm_matrix` is the matrix
group under a name that is not wrong under Muon (`grad_norm_aurora` stays as a
deprecated alias with the same value).

Pinned here, on a real tiny model through the real loss and `train_steps`:
each step's `grad_norm_total` equals a whole-model norm computed independently
from `p.grad` BEFORE the clip (with the clip made to bind, so a post-clip
reading cannot pass); the per-step identity total² = adamw² + matrix² under
both split optimizers; total == mean for one group; the existing columns keep
their old aggregation; and the new columns reach both writers -- the production
progress row (`_train_metrics_dict`) and the simple RL loop's `metrics.json`
read back from disk.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer, train_generation
from chess_anti_engine.train import trainer as trainer_mod
from chess_anti_engine.tune import trainable_report
from tests.simple_rl_helpers import save_tiny_checkpoint, tiny_model_config

_SPLIT = ("muon", "aurora")
_OPTIMIZERS = ("nadamw", *_SPLIT)


def _scheduled(steps: int, batch: int = 8) -> Any:
    from tests.test_simple_rl_learn import _scheduled as scheduled

    return scheduled(batch * steps, [np.arange(batch * i, batch * (i + 1)) for i in range(steps)])


def _whole_model_norm(model: torch.nn.Module) -> float:
    """Independent oracle: float64 L2 norm over every trainable `p.grad`."""
    sq = 0.0
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            sq += float(p.grad.detach().to(torch.float64).pow(2).sum())
    return math.sqrt(sq)


def _instrumented_phase(optimizer: str, steps: int = 4) -> tuple[Any, list[dict[str, float]], list[float], list[float]]:
    """Run `steps` real optimizer steps, recording per step: the trainer's own
    stats, the independent pre-clip whole-model norm, and the post-clip one."""
    torch.manual_seed(0)
    # A cap far below any realistic norm, so the clip binds on every step and a
    # post-clip reading differs from the pre-clip one.
    settings = TrainSettings(device="cpu", mirror_prob=0.0, lr=1e-3, optimizer=optimizer,
                             grad_clip="zclip", zclip_max_norm=1e-3)
    trainer = build_trainer(tiny_model_config(), settings, log_dir=None)
    pre_clip: list[float] = []
    post_clip: list[float] = []
    stats: list[dict[str, float]] = []

    real_matrix_norm = trainer._matrix_grad_norm
    real_zclip_step = trainer._zclip_step
    real_step = trainer._run_optimizer_step

    def matrix_norm_spy() -> float:
        # `_run_optimizer_step` reads this immediately before `_zclip_step`.
        pre_clip.append(_whole_model_norm(trainer.model))
        return real_matrix_norm()

    def zclip_spy(*, collect_stats: bool) -> Any:
        out = real_zclip_step(collect_stats=collect_stats)
        post_clip.append(_whole_model_norm(trainer.model))
        return out

    def step_spy(**kwargs: Any) -> Any:
        out = real_step(**kwargs)
        stats.append(dict(kwargs["step_opt_stats"]))
        return out

    trainer._matrix_grad_norm = matrix_norm_spy  # type: ignore[method-assign]
    trainer._zclip_step = zclip_spy  # type: ignore[method-assign]
    trainer._run_optimizer_step = step_spy  # type: ignore[method-assign]
    metrics = trainer.train_steps(_scheduled(steps), batch_size=8, steps=steps)
    assert len(stats) == len(pre_clip) == len(post_clip) == steps
    return metrics, stats, pre_clip, post_clip


@pytest.mark.parametrize("optimizer", _OPTIMIZERS)
def test_total_is_the_whole_model_pre_clip_norm_and_reaches_the_progress_row(optimizer: str) -> None:
    metrics, stats, pre_clip, post_clip = _instrumented_phase(optimizer)
    split = optimizer in _SPLIT

    # The clip really bound, so pre- and post-clip readings are distinguishable.
    assert metrics.grad_clip_rate == 1.0
    for before, after in zip(pre_clip, post_clip, strict=True):
        assert after < 0.99 * before

    for s, oracle in zip(stats, pre_clip, strict=True):
        # rel 5e-5: zclip reduces in float32 (measured up to 2.2e-5 off float64
        # here); a post-clip reading misses by >99%.
        assert s["grad_norm_total"] == pytest.approx(oracle, rel=5e-5)
        if split:
            # The matrix group's share of norm² is far above the identity's
            # tolerance, so an AdamW-only total cannot satisfy it.
            assert s["grad_norm_aurora"] ** 2 > 1e-5 * s["grad_norm_total"] ** 2
            assert s["grad_norm_total"] ** 2 == pytest.approx(
                s["grad_norm"] ** 2 + s["grad_norm_aurora"] ** 2, rel=1e-7)
        else:
            assert s["grad_norm_aurora"] == 0.0
            assert s["grad_norm_total"] == s["grad_norm"]

    totals = [s["grad_norm_total"] for s in stats]
    adamw = [s["grad_norm"] for s in stats]
    matrix = [s["grad_norm_aurora"] for s in stats]
    assert metrics.grad_norm_total == pytest.approx(sum(totals) / len(totals), rel=1e-12)
    assert metrics.grad_norm_matrix == pytest.approx(sum(matrix) / len(matrix), rel=1e-12)
    assert metrics.grad_norm_matrix == metrics.grad_norm_aurora
    if split:
        assert metrics.grad_norm_matrix > 0.0
        assert metrics.grad_norm_total > metrics.grad_norm_mean
    else:
        assert metrics.grad_norm_total == metrics.grad_norm_mean
        assert metrics.grad_norm_matrix == 0.0

    # The existing columns are unchanged: the old aggregation, kept here as the oracle.
    ordered = sorted(adamw)
    assert metrics.grad_norm_mean == pytest.approx(sum(ordered) / len(ordered), rel=1e-12)
    assert metrics.grad_norm_adamw == metrics.grad_norm_mean
    assert metrics.grad_norm_max == ordered[-1]
    assert metrics.grad_norm_median == pytest.approx(0.5 * (ordered[1] + ordered[2]), rel=1e-12)
    assert metrics.grad_norm_samples == len(stats)

    # Production writer: the per-iteration progress row Ray Tune logs.
    row = trainable_report._train_metrics_dict(metrics)
    for key in ("grad_norm_total", "grad_norm_matrix", "grad_norm_aurora", "grad_norm_adamw", "grad_norm_mean"):
        assert row[key] == pytest.approx(getattr(metrics, key), rel=1e-12), key
    assert row["grad_norm_total"] > 0.0


@pytest.mark.parametrize("optimizer", _OPTIMIZERS)
def test_simple_loop_metrics_json_carries_the_new_columns(tmp_path: Path, optimizer: str) -> None:
    from tests.test_simple_rl_learn import _write_generation

    run = tmp_path / "run"
    (run / "gen_0000").mkdir(parents=True)
    save_tiny_checkpoint(run / "gen_0000" / "model.pt")
    _write_generation(run, 1, 40)
    train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt",
                     prev_trainer_checkpoint=None,
                     settings=TrainSettings(device="cpu", batch_size=8, holdout_frac=0.25, seed=1, lr=1e-3,
                                            optimizer=optimizer))
    m = json.loads((run / "gen_0001" / "train" / "metrics.json").read_text())["trainer_metrics"]

    assert m["grad_norm_samples"] > 0
    assert m["grad_norm_total"] > 0.0
    assert m["grad_norm_matrix"] == m["grad_norm_aurora"]
    if optimizer in _SPLIT:
        assert m["grad_norm_matrix"] > 0.0
        assert m["grad_norm_total"] > m["grad_norm_mean"]
    else:
        assert m["grad_norm_matrix"] == 0.0
        assert m["grad_norm_total"] == m["grad_norm_mean"]


def test_aggregation_is_a_mean_of_per_step_root_sum_squares() -> None:
    kwargs = trainer_mod._grad_clip_metric_kwargs(
        [3.0, 0.0, float("nan")], {"nonfinite_grad": 1}, [4.0, 1.0, 1.0], [5.0, 1.0, float("nan")],
    )
    assert kwargs["grad_norm_total"] == pytest.approx(3.0)  # mean(5, 1); the discarded step is filtered
    assert kwargs["grad_norm_matrix"] == kwargs["grad_norm_aurora"] == pytest.approx(2.0)
    # ...which is NOT the root-sum-square of the per-group means (hypot(1.5, 2.0) = 2.5).
    assert kwargs["grad_norm_total"] != pytest.approx(
        math.hypot(kwargs["grad_norm_adamw"], kwargs["grad_norm_matrix"]), rel=1e-3)
    assert trainable_report._train_metrics_dict(None)["grad_norm_total"] == 0.0
    assert trainable_report._train_metrics_dict(None)["grad_norm_matrix"] == 0.0


def test_without_a_clip_scope_the_matrix_norm_is_not_added_twice() -> None:
    # No clip scope means zclip measured the whole model already (including any
    # matrix parameters), so the total must not fold the matrix norm in again.
    trainer = build_trainer(tiny_model_config(), TrainSettings(device="cpu", optimizer="nadamw"), log_dir=None)
    assert trainer._grad_clip_scope is None
    assert trainer._whole_model_grad_norm(3.0, 4.0) == 3.0
    split = build_trainer(tiny_model_config(), TrainSettings(device="cpu", optimizer="muon"), log_dir=None)
    assert split._grad_clip_scope is not None
    assert split._whole_model_grad_norm(3.0, 4.0) == pytest.approx(5.0)
