"""Refuse invalid objectives and sample shares before the first collect."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.simple_rl.learn import TrainSettings, WindowSampler, plan_batches, trainer_kwargs
from scripts import simple_rl_loop


@pytest.mark.parametrize("key", [
    "w_policy", "w_wdl", "kl_policy", "kl_wdl", "value_outcome_weight", "value_search_weight",
])
@pytest.mark.parametrize("bad", [-0.25, float("nan"), float("inf")])
def test_invalid_loss_weights_cannot_reach_the_trainer(key: str, bad: float) -> None:
    weights: dict[str, Any] = {"value_search_weight": 1.0, key: bad}
    settings = TrainSettings(**weights)
    with pytest.raises(ValueError, match=key):
        settings.validate()
    with pytest.raises(ValueError, match=key):
        trainer_kwargs(settings)


def test_value_blend_needs_a_finite_positive_total() -> None:
    for weight in (0.0, 1e308):
        with pytest.raises(ValueError, match="value_outcome_weight"):
            TrainSettings(value_outcome_weight=weight, value_search_weight=weight).validate()
    # Zeroing a single term and scaling both weights are still supported.
    settings = TrainSettings(w_wdl=0.0, value_outcome_weight=2.0, value_search_weight=6.0)
    settings.validate()
    assert trainer_kwargs(settings)["search_wdl_frac"] == 0.75


@pytest.mark.parametrize(("flag", "value"), [
    ("w-wdl", "-0.25"), ("kl-policy", "nan"), ("value-search-weight", "inf"),
    ("batch-size", "0"), ("mirror-prob", "1.2"), ("holdout-frac", "nan"), ("holdout-frac", "1"),
    ("sl-mix-frac", "-0.1"), ("sl-mix-frac", "0.01"), ("sl-mix-frac", "0.99"),
])
def test_bad_train_flags_leave_no_pinned_run(tmp_path: Path, flag: str, value: str) -> None:
    run = tmp_path / "run"
    with pytest.raises(ValueError, match=flag.replace("-", "_")):
        simple_rl_loop.main(["run", "--run-dir", str(run), "--openings-dir", str(tmp_path),
                             "--random-init", "--device", "cpu", "--generations", "1", "--no-eval",
                             "--batch-size", "8", "--sl-mix-dir", str(tmp_path), f"--{flag}", value])
    assert not run.exists()


@pytest.mark.parametrize("frac", [0.01, 0.99])
def test_neither_sampler_can_round_a_requested_mix_to_a_single_source(frac: float) -> None:
    rng = np.random.default_rng(0)
    rows = {"x": np.zeros((8, 1))}
    sampler = WindowSampler(rows, rng=rng, sl_rows=rows, sl_frac=frac, mirror_rule="all")
    with pytest.raises(ValueError, match="sl_mix_frac"):
        sampler.sample_batch_arrays(8)
    with pytest.raises(ValueError, match="sl_mix_frac"):
        plan_batches(8, batch_size=8, sl_frac=frac, sl_available=100, rng=rng)


def test_requested_mix_needs_a_corpus_and_a_positive_row_budget() -> None:
    with pytest.raises(ValueError, match="--sl-mix-dir"):
        TrainSettings(sl_mix_frac=0.25).validate()
    with pytest.raises(ValueError, match="sl_mix_max_rows"):
        TrainSettings(sl_mix_frac=0.25, sl_mix_dir="sl", sl_mix_max_rows=0).validate()
