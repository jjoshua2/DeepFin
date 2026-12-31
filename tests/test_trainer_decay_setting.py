"""``aux_weight_decay`` is the decay that nadamw, adamw and soap use, and its default leaves every recipe as it was.

Before, these optimizers had a fixed 1e-4: the setting was range-checked and then dropped.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
import torch

from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer, trainer_kwargs
from chess_anti_engine.train import Trainer, trainer_kwargs_from_config
from tests.simple_rl_helpers import tiny_model_config

NO_MATRIX_GROUP = ("nadamw", "adamw", "soap")


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = torch.nn.Linear(2, 2)
        self.blocks = torch.nn.ModuleList([self.block])
        with torch.no_grad():
            self.block.weight.copy_(torch.tensor([[0.2, -0.3], [0.4, 0.1]]))
            self.block.bias.copy_(torch.tensor([0.1, -0.2]))


def _trainer(path: Path, **settings: Any) -> Trainer:
    trainer = Trainer(
        _TinyModel(), device="cpu", lr=1e-3, lr_eta_min=1e-3, warmup_steps=0, use_amp=False, log_dir=path,
        prefetch_batches=False, tb_log_interval=10**9, **settings,
    )
    trainer.writer.close()
    return trainer


def _decays(trainer: Trainer) -> list[float]:
    return [group["weight_decay"] for group in trainer.opt.param_groups]


def _train(trainer: Trainer) -> tuple[torch.Tensor, torch.Tensor]:
    # SOAP only builds its preconditioner in the first step, so take a few.
    for _ in range(3):
        for parameter in trainer.model.parameters():
            parameter.grad = torch.full_like(parameter, 0.125)
        trainer.opt.step()
    model = trainer.model
    assert isinstance(model, _TinyModel)
    return model.block.weight.detach().clone(), model.block.bias.detach().clone()


@pytest.mark.parametrize("optimizer", NO_MATRIX_GROUP)
def test_the_setting_reaches_the_weights(tmp_path: Path, optimizer: str) -> None:
    without = _trainer(tmp_path / "without", optimizer=optimizer, aux_weight_decay=0.0)
    with_decay = _trainer(tmp_path / "with", optimizer=optimizer, aux_weight_decay=0.5)
    assert _decays(without) == [0.0, 0.0]
    assert _decays(with_decay) == [0.5, 0.0]

    weight_without, bias_without = _train(without)
    weight_with, bias_with = _train(with_decay)
    assert not torch.equal(weight_with, weight_without)
    assert torch.equal(bias_with, bias_without)


@pytest.mark.parametrize("optimizer", NO_MATRIX_GROUP)
def test_the_setting_in_a_config_reaches_the_optimizer(tmp_path: Path, optimizer: str) -> None:
    kwargs = trainer_kwargs_from_config({
        "device": "cpu", "use_amp": False, "optimizer": optimizer, "aux_weight_decay": 3e-5,
    }, log_dir=tmp_path)
    trainer = Trainer(_TinyModel(), **kwargs)
    trainer.writer.close()
    assert _decays(trainer) == [3e-5, 0.0]


@pytest.mark.parametrize("optimizer", NO_MATRIX_GROUP)
def test_a_config_that_names_only_the_optimizer_keeps_its_decay(tmp_path: Path, optimizer: str) -> None:
    """The config route has a default of its own, beside the constructor's."""
    trainer = Trainer(_TinyModel(), **trainer_kwargs_from_config({"optimizer": optimizer}, log_dir=tmp_path))
    trainer.writer.close()
    assert _decays(trainer) == [1e-4, 0.0]


@pytest.mark.parametrize("optimizer", NO_MATRIX_GROUP)
def test_a_run_that_does_not_set_it_keeps_its_decay(
    tmp_path: Path, optimizer: str, caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        assert _decays(_trainer(tmp_path, optimizer=optimizer)) == [1e-4, 0.0]
    assert "matrix_weight_decay" not in caplog.text


def test_the_scratch_line_keeps_its_decay(tmp_path: Path) -> None:
    """The long line's optimizer settings: nadamw, flat rate, no decay setting given."""
    settings = TrainSettings(
        optimizer="nadamw", lr=2.5e-4, warmup_steps=500, lr_schedule="flat", grad_clip="zclip", device="cpu",
    )
    assert "aux_weight_decay" not in trainer_kwargs(settings)
    trainer = build_trainer(tiny_model_config(), settings, log_dir=tmp_path)
    trainer.writer.close()
    assert type(trainer.opt) is torch.optim.NAdam
    assert _decays(trainer) == [1e-4, 0.0]


@pytest.mark.parametrize("optimizer", NO_MATRIX_GROUP)
def test_the_scratch_learner_refuses_the_setting_and_says_why(optimizer: str) -> None:
    with pytest.raises(ValueError, match="this loop keeps the decay fixed at 1e-4") as refused:
        TrainSettings(optimizer=optimizer, aux_weight_decay=1e-4, device="cpu").validate()
    assert "ignored" not in str(refused.value)


@pytest.mark.parametrize("optimizer", ["aurora", "muon"])
def test_the_scratch_learner_takes_the_setting_for_a_split(optimizer: str) -> None:
    TrainSettings(optimizer=optimizer, aux_weight_decay=3e-5, device="cpu").validate()


@pytest.mark.parametrize("optimizer", NO_MATRIX_GROUP)
def test_a_matrix_decay_that_nobody_reads_is_named(
    tmp_path: Path, optimizer: str, caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        trainer = _trainer(tmp_path, optimizer=optimizer, matrix_weight_decay=0.01)
    assert _decays(trainer) == [1e-4, 0.0]
    assert "matrix_weight_decay=0.01 has no effect" in caplog.text


def test_soap_with_a_matrix_group_reads_both_decays(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        trainer = _trainer(tmp_path, optimizer="soap", matrix_optimizer_scope="block_all",
                           matrix_weight_decay=0.01, aux_weight_decay=0.02)
    assert _decays(trainer) == [0.01, 0.0, 0.02, 0.0]
    assert "matrix_weight_decay" not in caplog.text
