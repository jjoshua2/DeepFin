"""The four settings of the Muon / Aurora split that a fair comparison with NAdamW needs: the scope with the smolgen
matrices, the matrix group's momentum, the NAdamW rule for every other tensor, and the plain polar factor for wide
matrices. Every test goes the way a run goes: command line -> TrainSettings -> Trainer -> optimizer steps, and reads
what took effect off the live optimizer. Unused, each leaves the optimizer, its groups and the manifest as they were.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.learn import (
    LEVER_OFF_SETTINGS,
    SPLIT_SETTINGS,
    TrainSettings,
    build_trainer,
    recorded_settings,
    resolve_optimizer_hparams,
    trainer_kwargs,
)
from chess_anti_engine.train import aux_nadamw
from chess_anti_engine.train.aurora import _aurora_update, _polar_factor
from scripts import simple_rl_loop
from tests.simple_rl_helpers import TINY_ARCH
from tests.test_simple_rl_learn import _scheduled, _write_generation

ALL_MUON = ("--optimizer", "muon", "--matrix-optimizer-scope", "block_all_smolgen", "--matrix-momentum", "0.98",
            "--aux-optimizer", "nadamw")
ALL_AURORA = ("--optimizer", "aurora", *ALL_MUON[2:], "--aurora-wide-polar")
# What the groups of each optimizer held before the settings existed (read off origin/main, 2027-01-01).
MUON_KEYS = {"params", "weight_decay", "use_muon", "lr", "initial_lr", "betas", "eps", "muon_momentum",
             "muon_nesterov", "muon_ns_steps"}
AURORA_KEYS = {"params", "weight_decay", "use_aurora", "lr", "initial_lr", "aurora_uw_floor", "betas", "eps",
               "aurora_momentum", "aurora_nesterov", "aurora_pp_iterations", "aurora_pp_beta", "aurora_polar_steps",
               "aurora_polar_method", "aurora_polar_dtype", "aurora_polar_safety"}


def _net(**arch: Any) -> Any:
    """The tiny test net with per-layer smolgen, two blocks and a feed-forward that is not square."""
    from dataclasses import asdict

    from chess_anti_engine.model import ARCH_SCHEMA_VERSION, ModelConfig
    from chess_anti_engine.uci.model_loader import model_config_from_arch

    return model_config_from_arch({"_schema_version": ARCH_SCHEMA_VERSION, **asdict(ModelConfig()), **TINY_ARCH,
                                   "num_layers": 2, "ffn_mult": 1.5, "smolgen_mode": "per_layer", **arch})


def _settings(tmp_path: Path, *flags: str) -> TrainSettings:
    """TrainSettings as the loop makes them from a command line."""
    argv = ["run", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path / "o"), "--generations", "1",
            "--device", "cpu", "--mirror-prob", "0", "--lr", "1e-3", *flags]
    return simple_rl_loop.train_settings(simple_rl_loop.parser().parse_args(argv), tmp_path)


def _trainer(settings: TrainSettings, **arch: Any) -> Any:
    torch.manual_seed(5)
    return build_trainer(_net(**arch), settings, log_dir=None)


def _named(trainer: Any) -> dict[str, torch.nn.Parameter]:
    return dict(trainer.model.named_parameters())


def _train(trainer: Any, steps: int = 3) -> list[dict[str, torch.Tensor]]:
    """``steps`` updates on fixed rows; the gradients that each optimizer step read."""
    grads: list[dict[str, torch.Tensor]] = []
    hook = trainer.opt.register_step_pre_hook(lambda _o, _a, _k: grads.append(
        {n: p.grad.detach().clone() for n, p in _named(trainer).items() if p.grad is not None}))
    trainer.train_steps(_scheduled(4 * steps, [np.arange(4 * i, 4 * i + 4) for i in range(steps)]),
                        batch_size=4, steps=steps)
    hook.remove()
    return grads


def _matrix_names(trainer: Any) -> set[str]:
    ids = {id(p) for g in trainer.opt.param_groups if g.get("use_muon") or g.get("use_aurora") for p in g["params"]}
    return {n for n, p in _named(trainer).items() if id(p) in ids}


def _weights(trainer: Any) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in _named(trainer).items()}


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> set[str]:
    """The names whose tensors are equal bit for bit."""
    assert a.keys() == b.keys()
    return {n for n in a if torch.equal(a[n], b[n])}


# ── the scope ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("optimizer", ["muon", "aurora"])
def test_the_smolgen_scope_moves_the_generators_matrices_to_the_matrix_group(tmp_path: Path, optimizer: str) -> None:
    def split(scope: str) -> tuple[Any, set[str]]:
        trainer = _trainer(_settings(tmp_path, "--optimizer", optimizer, "--matrix-optimizer-scope", scope))
        _train(trainer, 1)
        return trainer, _matrix_names(trainer)

    blocks_only, narrow = split("block_all")
    trainer, wide = split("block_all_smolgen")
    smolgen = {n for n, p in _named(trainer).items() if n.startswith("layer_smolgens.") and p.ndim >= 2}
    assert {"layer_smolgens.0.dense1.weight", "layer_smolgens.1.dense2.weight",
            "layer_smolgens.0.gen_weight.weight"} <= smolgen
    assert narrow == {n for n, p in _named(trainer).items() if n.startswith("blocks.") and p.ndim >= 2}
    assert wide == narrow | smolgen
    # The rule that stepped them, from the state it left: one momentum buffer, or AdamW's two moments.
    for name in smolgen:
        assert set(trainer.opt.state[_named(trainer)[name]]) == {"momentum_buffer"}
        assert "exp_avg" in blocks_only.opt.state[_named(blocks_only)[name]]
    # The clip measures and scales everything but the matrix group, and the group follows the scope.
    assert {id(p) for p in trainer._matrix_clip_params} == {id(_named(trainer)[n]) for n in wide}


def test_the_smolgen_scope_is_refused_for_a_net_without_smolgen(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "--optimizer", "muon", "--matrix-optimizer-scope", "block_all_smolgen")
    with pytest.raises(ValueError, match="no smolgen matrices"):
        _trainer(settings, use_smolgen=False)


# ── the momentum ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("optimizer", ["muon", "aurora"])
@pytest.mark.parametrize(("flags", "momentum"), [((), 0.95), (("--matrix-momentum", "0.98"), 0.98)])
def test_the_matrix_momentum_is_the_one_the_buffers_were_made_with(tmp_path: Path, optimizer: str,
                                                                   flags: tuple[str, ...], momentum: float) -> None:
    trainer = _trainer(_settings(tmp_path, "--optimizer", optimizer, *flags))
    grads = _train(trainer, 3)
    assert learn.realised_optimizer(trainer)["groups"][0][f"{optimizer}_momentum"] == momentum
    share = 1.0 if optimizer == "muon" else 1.0 - momentum  # Muon sums the gradients, Aurora averages them
    for name in sorted(_matrix_names(trainer)):
        want = torch.zeros_like(grads[0][name])
        for g in grads:
            want = want * momentum + g[name] * share
        have = trainer.opt.state[_named(trainer)[name]]["momentum_buffer"]
        torch.testing.assert_close(have, want, rtol=1e-5, atol=1e-9)


# ── the other tensors ─────────────────────────────────────────────────────

@pytest.mark.parametrize("optimizer", ["muon", "aurora"])
def test_the_other_tensors_take_the_step_of_the_nadamw_trainer_bit_for_bit(tmp_path: Path, optimizer: str) -> None:
    trainer = _trainer(_settings(tmp_path, "--optimizer", optimizer, "--matrix-optimizer-scope", "block_all_smolgen",
                                 "--aux-optimizer", "nadamw"))
    control = _trainer(_settings(tmp_path))  # --optimizer nadamw, the same first weights
    plain = _trainer(_settings(tmp_path, "--optimizer", optimizer, "--matrix-optimizer-scope", "block_all_smolgen"))
    assert len(_same(_weights(trainer), _weights(control))) == len(_named(trainer))
    grads = _train(trainer, 4)
    for other in (control, plain):  # the same gradients through the other two optimizers
        for step in grads:
            for name, p in _named(other).items():
                p.grad = step[name].clone() if name in step else None
            other.opt.step()
    others = set(grads[0]) - _matrix_names(trainer)
    assert len(others) > 20
    assert others <= _same(_weights(trainer), _weights(control))
    assert not (others & _same(_weights(trainer), _weights(plain)))  # non-vacuous: AdamW steps every one otherwise
    for name in others:
        have = trainer.opt.state[_named(trainer)[name]]
        want = control.opt.state[_named(control)[name]]
        assert have.keys() == want.keys()
        assert all(torch.equal(have[k], want[k]) for k in want), name
    # The realised groups: the control's own settings, in the class that the table names.
    nadam = control.opt.param_groups[0]
    for group, row in zip(trainer.opt.param_groups[2:], learn.param_group_table(trainer)[2:], strict=True):
        assert row["class"] == "nadamw"
        assert {k: group[k] for k in ("betas", "eps", "momentum_decay")} == {
            k: nadam[k] for k in ("betas", "eps", "momentum_decay")}
        assert group["lr"] == nadam["lr"]


# ── wide matrices ─────────────────────────────────────────────────────────

def test_a_wide_matrix_takes_the_plain_polar_factor_and_the_others_are_untouched(tmp_path: Path) -> None:
    flags = ("--optimizer", "aurora", "--matrix-optimizer-scope", "block_all_smolgen")
    before = _weights(_trainer(_settings(tmp_path, *flags)))
    off, on = _trainer(_settings(tmp_path, *flags)), _trainer(_settings(tmp_path, *flags, "--aurora-wide-polar"))
    _train(off, 1)
    grads = _train(on, 1)[0]
    assert learn.param_group_table(on)[0]["aurora_wide_polar"] is True
    wide = {n for n in _matrix_names(on) if before[n].shape[0] < before[n].shape[1]}
    assert {"blocks.0.ffn.2.weight", "layer_smolgens.0.dense1.weight"} <= wide
    same = _same(_weights(off), _weights(on))
    assert not wide & same
    assert set(before) - wide <= same  # the square and the tall matrices, and every other tensor
    group = on.opt.param_groups[0]
    for name in wide:
        g, m = grads[name], group["aurora_momentum"]
        buf = g * (1.0 - m)
        polar = _polar_factor(torch.lerp(g, buf, m), method=group["aurora_polar_method"],
                              steps=group["aurora_polar_steps"], eps=group["eps"],
                              safety=group["aurora_polar_safety"], work_dtype=None)
        want = before[name] * (1.0 - group["lr"] * group["weight_decay"]) - group["lr"] * polar
        torch.testing.assert_close(_weights(on)[name], want, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(("shape", "changes"), [((6, 9), True), ((9, 6), False), ((7, 7), False)])
def test_the_wide_rule_reads_the_shape(shape: tuple[int, int], changes: bool) -> None:
    update = torch.randn(shape, generator=torch.Generator().manual_seed(1))
    assert torch.equal(_aurora_update(update), _aurora_update(update, wide_polar=True)) is not changes


def test_the_recorded_cuda_graph_of_an_update_is_keyed_by_the_wide_rule(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """On the card polar_express replays a recorded graph per matrix: the rule must be in the recording and its key."""
    from chess_anti_engine.train import aurora

    made: list[bool] = []

    class Recorded:
        def __init__(self, _sample: Any, **kw: Any) -> None:
            made.append(kw["wide_polar"])

        def __call__(self, update: Any) -> Any:
            return update

    class OnCard:  # only what the choice of the path reads
        device = torch.device("cuda", 0)

    monkeypatch.setattr(aurora, "_CapturedAuroraUpdate", Recorded)
    opt = _trainer(_settings(tmp_path, *ALL_AURORA)).opt
    param = opt.param_groups[0]["params"][0]
    kw = {"pp_iterations": 2, "pp_beta": 0.5, "polar_steps": 8, "polar_method": "polar_express", "polar_dtype": "fp16",
          "polar_safety": 1.01, "eps": 1e-8}
    for wide in (False, True, False, True):
        opt._aurora_update_for_param(param, OnCard(), **kw, wide_polar=wide)
    assert made == [False, True]


# ── unused: nothing changes ───────────────────────────────────────────────

@pytest.mark.parametrize(("optimizer", "keys"), [("muon", MUON_KEYS), ("aurora", AURORA_KEYS)])
def test_unused_the_settings_leave_no_trace(tmp_path: Path, optimizer: str, keys: set[str]) -> None:
    settings = _settings(tmp_path, "--optimizer", optimizer)
    assert {k: getattr(settings, k) for k in SPLIT_SETTINGS} == {k: LEVER_OFF_SETTINGS[k] for k in SPLIT_SETTINGS}
    assert not set(SPLIT_SETTINGS) & (set(trainer_kwargs(settings)) | set(recorded_settings(settings)))
    trainer = _trainer(settings)
    _train(trainer, 2)
    assert all(set(g) == keys for g in trainer.opt.param_groups)
    assert [r["class"] for r in learn.param_group_table(trainer)] == [
        optimizer, "muon" if optimizer == "muon" else "adamw", "adamw", "adamw"]
    # Named at their defaults they are the same run, bit for bit.
    named = _trainer(_settings(tmp_path, "--optimizer", optimizer, "--matrix-momentum", "0.95",
                               "--aux-optimizer", "adamw"))
    _train(named, 2)
    assert len(_same(_weights(trainer), _weights(named))) == len(_named(trainer))


def test_the_default_nadamw_trainer_has_none_of_them(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    assert not set(SPLIT_SETTINGS) & (set(trainer_kwargs(settings)) | set(recorded_settings(settings)))
    trainer = _trainer(settings)
    assert type(trainer.opt) is torch.optim.NAdam
    assert all((g["betas"], g["eps"], g["momentum_decay"]) == ((0.9, 0.98), 1e-7, 4e-3)
               for g in trainer.opt.param_groups)
    table = learn.param_group_table(trainer)
    assert all(set(r) == {"params", "class", "lr", "betas", "eps", "weight_decay"} for r in table)


def test_the_loop_reads_an_older_run_without_the_flags_as_off(tmp_path: Path) -> None:
    assert {k: simple_rl_loop.ADDED_SINCE_PINNING[k] for k in SPLIT_SETTINGS} == {
        k: LEVER_OFF_SETTINGS[k] for k in SPLIT_SETTINGS}
    assert learn.AUX_OPTIMIZERS == aux_nadamw.AUX_OPTIMIZERS
    settings = _settings(tmp_path, *ALL_AURORA)
    record = recorded_settings(settings)
    assert {k: record[k] for k in SPLIT_SETTINGS} == {
        "matrix_momentum": 0.98, "aux_optimizer": "nadamw", "aurora_wide_polar": True}


# ── refusals ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("kwargs", "match"), [
    ({"matrix_momentum": 0.98}, "matrix_momentum 0.98 is read only by"),
    ({"aux_optimizer": "nadamw"}, "aux_optimizer 'nadamw' is read only by"),
    ({"aurora_wide_polar": True}, "aurora_wide_polar True is read only by"),
    ({"optimizer": "muon", "aurora_wide_polar": True}, "aurora_wide_polar True is read only by"),
    ({"matrix_optimizer_scope": "block_all_smolgen"}, "would be ignored"),
    *(({"optimizer": "muon", "matrix_momentum": bad}, r"matrix_momentum must be in \[0, 1\)")
      for bad in (1.0, -0.1, float("nan"), True)),
    ({"optimizer": "muon", "aux_optimizer": "adam"}, "aux_optimizer must be one of"),
])
def test_a_setting_out_of_range_or_that_nothing_reads_is_refused(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        TrainSettings(device="cpu", **kwargs).validate()


@pytest.mark.parametrize(("optimizer", "kwargs"), [
    ("nadamw", {"matrix_momentum": 0.98}), ("nadamw", {"aux_optimizer": "nadamw"}),
    ("muon", {"aurora_wide_polar": True}), ("muon", {"matrix_momentum": 1.0}), ("muon", {"aux_optimizer": "sgd"}),
])
def test_the_trainer_refuses_them_itself(optimizer: str, kwargs: dict[str, Any]) -> None:
    from chess_anti_engine.train import Trainer

    with pytest.raises(ValueError, match="|".join(SPLIT_SETTINGS)):
        Trainer(torch.nn.Linear(3, 4), device="cpu", lr=1e-3, optimizer=optimizer, log_dir=None, **kwargs)


# ── checkpoints ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("flags", [ALL_MUON, ALL_AURORA])
def test_a_phase_continues_from_a_checkpoint_as_if_it_had_not_stopped(tmp_path: Path, flags: tuple[str, ...]) -> None:
    settings = _settings(tmp_path, *flags, "--optimizer-state", "continue")
    straight = _trainer(settings)
    grads = _train(straight, 3)
    saved = tmp_path / "model.pt"
    straight.save(saved)
    resumed = _trainer(settings)
    record = learn.continue_optimizer(resumed, saved, settings)
    assert record["group_differed"] == []
    for trainer in (straight, resumed):
        for name, p in _named(trainer).items():
            p.grad = grads[0][name].clone() if name in grads[0] else None
        trainer.opt.step()
    assert len(_same(_weights(straight), _weights(resumed))) == len(_named(straight))


@pytest.mark.parametrize("flags", [ALL_MUON, ALL_AURORA])
def test_switching_them_off_on_a_restore_is_refused_or_done_whole(tmp_path: Path, flags: tuple[str, ...]) -> None:
    on = _trainer(_settings(tmp_path, *flags))
    grads = _train(on, 2)[0]
    saved = tmp_path / "model.pt"
    on.save(saved)
    base = (*flags[:4], "--optimizer-state", "continue")  # the same optimizer and scope, nothing else
    settings = _settings(tmp_path, *base)
    with pytest.raises(ValueError, match="param-group hyperparameters differ"):
        learn.continue_optimizer(_trainer(settings), saved, settings)
    settings = _settings(tmp_path, *base, "--reapply-optimizer-hparams")
    trainer = _trainer(settings)
    want = learn.group_hparams(trainer.opt.param_groups)
    learn.continue_optimizer(trainer, saved, settings)
    assert learn.group_hparams(trainer.opt.param_groups) == want
    for name, p in _named(trainer).items():
        p.grad = grads[name].clone() if name in grads else None
    trainer.opt.step()  # AdamW goes on from the restored moments
    assert int(trainer.opt.state[_named(trainer)["embed.weight"]]["step"]) == 3


@pytest.mark.parametrize("optimizer", ["muon", "aurora"])
def test_nadamw_does_not_go_on_from_the_moments_of_adamw(tmp_path: Path, optimizer: str) -> None:
    before = _trainer(_settings(tmp_path, "--optimizer", optimizer))
    _train(before, 1)
    saved = tmp_path / "model.pt"
    before.save(saved)
    settings = _settings(tmp_path, "--optimizer", optimizer, "--aux-optimizer", "nadamw", "--optimizer-state",
                         "continue", "--reapply-optimizer-hparams")
    trainer = _trainer(settings)
    learn.continue_optimizer(trainer, saved, settings)
    with pytest.raises(RuntimeError, match="written by the AdamW"):
        _train(trainer, 1)


def test_the_init_checkpoint_source_refuses_a_split_it_does_not_carry_over(tmp_path: Path) -> None:
    for i, flag in enumerate((("--aux-optimizer", "nadamw"), ("--aurora-wide-polar",))):
        trainer = _trainer(_settings(tmp_path, "--optimizer", "aurora", *flag))
        _train(trainer, 1)
        saved = tmp_path / f"{i}.pt"
        trainer.save(saved)
        with pytest.raises(ValueError, match="does not carry over"):
            resolve_optimizer_hparams(TrainSettings(device="cpu", optimizer="aurora",
                                                    optimizer_hparams_source="init-checkpoint"), saved)


# ── a whole training phase ────────────────────────────────────────────────

@pytest.mark.parametrize("flags", [ALL_MUON, ALL_AURORA])
def test_a_phase_trains_with_all_of_them_and_its_manifest_says_so(tmp_path: Path, flags: tuple[str, ...]) -> None:
    run = tmp_path / "run"
    (run / "gen_0000").mkdir(parents=True)
    start = run / "gen_0000" / "model.pt"
    _trainer(TrainSettings(device="cpu")).save(start)
    _write_generation(run, 1, 24)
    settings = _settings(tmp_path, *flags, "--batch-size", "8", "--holdout-frac", "0", "--matrix-lr-multiplier", "5",
                         "--value-head-lr-mult", "0.5")
    learn.train_generation(run_dir=run, generation=1, init_checkpoint=start, prev_trainer_checkpoint=None,
                           settings=settings)
    config = json.loads((run / "gen_0001" / "train" / "manifest.json").read_text())["config"]
    assert {k: config["settings"][k] for k in SPLIT_SETTINGS if k in config["settings"]} == {
        "matrix_momentum": 0.98, "aux_optimizer": "nadamw",
        **({"aurora_wide_polar": True} if "aurora" in flags else {})}
    table = config["realised"]["optimizer"]["param_group_table"]
    kind = flags[1]
    assert table[0]["class"] == kind
    assert config["realised"]["optimizer"]["groups"][0][f"{kind}_momentum"] == 0.98
    assert table[0]["lr"] == pytest.approx(5e-3)
    assert table[0].get("aurora_wide_polar", False) is (kind == "aurora")
    assert [(r["class"], r["betas"], r["eps"], r["lr"]) for r in table[2:]] == [("nadamw", [0.9, 0.98], 1e-7, 1e-3)] * 2
    saved = torch.load(run / "gen_0001" / "train" / "model.pt", map_location="cpu", weights_only=False)
    matrix = saved["opt_param_names"][: len(saved["opt"]["param_groups"][0]["params"])]
    assert table[0]["params"] == len(matrix)
    assert "layer_smolgens.0.dense1.weight" in matrix
