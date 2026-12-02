"""A trial resume restores model, optimizer, RNG, sampler, schedule and PID
together, or refuses.

Before this guard, a Ray checkpoint folder without ``trainer.pt`` restored the
PID, RNG and trial metadata and then trained the freshly initialised net with
no error (``_restore_from_ray_checkpoint`` returned early). Each test below
removes or damages ONE component of an otherwise complete checkpoint written by
the real writer's file set and the real ``Trainer.save``.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from chess_anti_engine.train.trainer import CheckpointLoadReport, Trainer
from chess_anti_engine.tune.trainable import _init_pid
from chess_anti_engine.tune.trainable_report import _save_trial_checkpoint
from chess_anti_engine.tune.trainable_init import (
    RESUME_RESET_NONFINITE_ZCLIP_ENV,
    RESUME_REQUIRED_TRAINER_KEYS,
    IncompleteResumeCheckpointError,
    _check_resume_load_report,
    declared_migration_tensors,
    _restore_checkpoint_or_salvage,
)
from chess_anti_engine.tune.trial_config import TrialConfig

_TRIAL = "trial-a"
_SAVED_STEP = 3


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ffn = torch.nn.Linear(4, 4)
        self.out_proj = torch.nn.Linear(4, 4)


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(8, 4)
        self.blocks = torch.nn.ModuleList([_Block()])
        self.head = torch.nn.Linear(4, 3)


def _trainer(log_dir: Path, *, seed: int = 0) -> Trainer:
    torch.manual_seed(seed)
    return Trainer(
        _Model(), device="cpu", lr=3e-5, optimizer="aurora",
        matrix_optimizer_scope="mlp_out", matrix_lr_multiplier=20.0,
        matrix_weight_decay=1e-3, aux_weight_decay=1e-4,
        warmup_steps=10, warmup_lr_start=1e-5, lr_eta_min=1e-5,
        use_amp=False, use_compile=False, aurora_cuda_graphs=False,
        aurora_polar_steps=1, aurora_polar_dtype="fp32", swa_start=-1,
        log_dir=log_dir, tb_log_interval=10**9, prefetch_batches=False,
    )


def _train_a_little(trainer: Trainer) -> None:
    for _ in range(_SAVED_STEP):
        trainer.opt.zero_grad(set_to_none=True)
        for param in trainer.model.parameters():
            param.grad = torch.ones_like(param)
        trainer.opt.step()
        trainer._update_lr()
        trainer.step += 1


class _Ckpt:
    def __init__(self, path: Path) -> None:
        self.path = path

    def to_directory(self) -> str:
        return str(self.path)


_SAVED_RNG = np.random.default_rng(41).bit_generator.state
def _pid_state() -> dict:
    """A real controller's ``state_dict``, as the checkpoint writer saves it."""
    pid = _init_pid(TrialConfig(sf_pid_enabled=True), {}, None, None)
    assert pid is not None
    return json.loads(json.dumps(pid.state_dict()))


_PID_STATE = _pid_state()


def _complete_checkpoint(tmp_path: Path) -> tuple[Path, Trainer]:
    source = _trainer(tmp_path / "source-tb")
    _train_a_little(source)
    ckpt_dir = tmp_path / "checkpoint_000007"
    ckpt_dir.mkdir()
    source.save(ckpt_dir / "trainer.pt")
    (ckpt_dir / "trial_meta.json").write_text(json.dumps({
        "owner_trial_id": _TRIAL, "optimizer": "aurora",
        "global_iter": 7, "current_window": 4,
    }), encoding="utf-8")
    (ckpt_dir / "rng_state.json").write_text(json.dumps(_SAVED_RNG), encoding="utf-8")
    (ckpt_dir / "pid_state.json").write_text(json.dumps(_PID_STATE), encoding="utf-8")
    return ckpt_dir, source


def _resume(tmp_path: Path, ckpt_dir: Path | None, *, config: dict | None = None,
            trial_id: str = _TRIAL):
    target = _trainer(tmp_path / "target-tb", seed=1)
    rng = np.random.default_rng(999)
    restore, rng = _restore_checkpoint_or_salvage(
        config={"optimizer": "aurora", **(config or {})},
        trainer=target, device="cpu", trial_id=trial_id,
        trial_dir=tmp_path / trial_id, base_seed=123, active_seed=999,
        rng=rng, ckpt=None if ckpt_dir is None else _Ckpt(ckpt_dir),
    )
    return restore, rng, target


def _assert_refused(tmp_path: Path, ckpt_dir: Path, needle: str, **kw) -> None:
    with pytest.raises(IncompleteResumeCheckpointError) as info:
        _resume(tmp_path, ckpt_dir, **kw)
    message = str(info.value)
    assert str(ckpt_dir) in message
    assert needle in message


def test_a_complete_checkpoint_restores_every_component_exactly(tmp_path: Path) -> None:
    ckpt_dir, source = _complete_checkpoint(tmp_path)
    restore, rng, target = _resume(tmp_path, ckpt_dir)

    assert restore.startup_source == "checkpoint"
    assert not restore.cross_trial_restore
    assert restore.global_iter == 7
    assert restore.restored_window == 4
    assert restore.restored_pid_state == _PID_STATE
    assert restore.sampling_rng_restored
    assert rng.bit_generator.state == _SAVED_RNG
    assert target.step == source.step == _SAVED_STEP
    assert target._peak_lr == source._peak_lr
    assert target._scheduler.state_dict() == source._scheduler.state_dict()
    for (name, a), (_, b) in zip(source.model.state_dict().items(),
                                 target.model.state_dict().items(), strict=True):
        assert torch.equal(a, b), name
    src_opt, dst_opt = source.opt.state_dict(), target.opt.state_dict()
    assert src_opt["param_groups"] == dst_opt["param_groups"]
    for slot, state in src_opt["state"].items():
        for key, value in state.items():
            other = dst_opt["state"][slot][key]
            assert torch.equal(value, other) if torch.is_tensor(value) else value == other
    report = target.last_load_report
    assert report is not None
    assert report.optimizer_restored
    assert report.scheduler_restored
    assert set(RESUME_REQUIRED_TRAINER_KEYS) <= report.payload_keys


@pytest.mark.parametrize("name", ["trainer.pt", "trial_meta.json", "rng_state.json", "pid_state.json"])
def test_each_missing_file_refuses_before_anything_loads(tmp_path: Path, name: str) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    (ckpt_dir / name).unlink()
    _assert_refused(tmp_path, ckpt_dir, f"{name} (")
    with pytest.raises(IncompleteResumeCheckpointError, match="is missing"):
        _resume(tmp_path, ckpt_dir)


@pytest.mark.parametrize("name", ["trial_meta.json", "rng_state.json", "pid_state.json"])
def test_an_unreadable_sidecar_refuses(tmp_path: Path, name: str) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    (ckpt_dir / name).write_text("{not json", encoding="utf-8")
    _assert_refused(tmp_path, ckpt_dir, f"{name} (")


# Spelled out, not imported: a parametrize over the module constant goes vacuous
# (zero cases) the moment the constant is emptied.
@pytest.mark.parametrize("key", ["owner_trial_id", "global_iter", "current_window"])
def test_trial_meta_without_a_required_key_refuses(tmp_path: Path, key: str) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    meta = json.loads((ckpt_dir / "trial_meta.json").read_text(encoding="utf-8"))
    del meta[key]
    (ckpt_dir / "trial_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _assert_refused(tmp_path, ckpt_dir, key)


@pytest.mark.parametrize("key", ["opt", "scheduler", "step", "peak_lr", "zclip"])
def test_trainer_pt_without_a_required_component_refuses(tmp_path: Path, key: str) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    del payload[key]
    torch.save(payload, ckpt_dir / "trainer.pt")
    _assert_refused(tmp_path, ckpt_dir, f"'{key}'")


def test_trainer_pt_without_its_model_aborts_the_resume(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    del payload["model"]
    torch.save(payload, ckpt_dir / "trainer.pt")
    with pytest.raises(KeyError, match="model"):
        _resume(tmp_path, ckpt_dir)


def test_a_model_tensor_left_at_init_refuses(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    del payload["model"]["head.bias"]
    torch.save(payload, ckpt_dir / "trainer.pt")
    _assert_refused(tmp_path, ckpt_dir, "head.bias")


def test_a_rejected_optimizer_state_refuses(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    payload["opt"]["param_groups"] = payload["opt"]["param_groups"][:1]
    torch.save(payload, ckpt_dir / "trainer.pt")
    _assert_refused(tmp_path, ckpt_dir, "optimizer state")


def test_a_rejected_rng_state_refuses(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    (ckpt_dir / "rng_state.json").write_text(
        json.dumps({"bit_generator": "not-a-generator"}), encoding="utf-8",
    )
    _assert_refused(tmp_path, ckpt_dir, "rng_state.json")


def test_pid_state_is_optional_when_the_pid_is_disabled(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    (ckpt_dir / "pid_state.json").unlink()
    restore, _, _ = _resume(tmp_path, ckpt_dir, config={"sf_pid_enabled": False})
    assert restore.startup_source == "checkpoint"


def test_an_exploit_clone_needs_no_rng_sidecar(tmp_path: Path) -> None:
    """A cross-trial clone forks a fresh sampling stream by design."""
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    (ckpt_dir / "rng_state.json").unlink()
    restore, _, _ = _resume(tmp_path, ckpt_dir, trial_id="trial-b")
    assert restore.cross_trial_restore
    assert restore.startup_source == "exploit_restore"


def test_a_first_launch_has_no_checkpoint_and_is_not_checked(tmp_path: Path) -> None:
    restore, _, target = _resume(tmp_path, None)
    assert restore.startup_source == "fresh"
    assert target.last_load_report is None


def _pid_tc() -> TrialConfig:
    return TrialConfig(sf_pid_enabled=True)


def test_a_resume_refuses_a_pid_state_that_restores_only_in_part() -> None:
    bad = {**_PID_STATE, "metric_min_nodes": "not-a-number"}  # optional key, counted fallback
    with pytest.raises(IncompleteResumeCheckpointError, match="pid_restore_fallbacks"):
        _init_pid(_pid_tc(), {}, bad, None, require_complete=True)
    pid = _init_pid(_pid_tc(), {}, bad, None)  # salvage/legacy: tolerated, counted
    assert pid is not None
    assert pid.restore_fallbacks > 0


def test_a_resume_refuses_a_pid_state_that_never_arrived() -> None:
    with pytest.raises(IncompleteResumeCheckpointError, match="PID state"):
        _init_pid(_pid_tc(), {}, None, None, require_complete=True)
    assert _init_pid(_pid_tc(), {}, None, None) is not None


_COMPLETE_REPORT = CheckpointLoadReport(
    payload_keys=frozenset({"model", "opt", "scheduler", "step", "peak_lr", "zclip"}),
    model_missing=(), model_shape_skipped=(), model_unexpected=(),
    optimizer_restored=True, scheduler_restored=True,
    swa_expected=False, swa_restored=False,
)


def _report(**overrides: object) -> CheckpointLoadReport:
    return dataclasses.replace(_COMPLETE_REPORT, **overrides)


class _Reported:
    def __init__(self, report: CheckpointLoadReport | None) -> None:
        self.last_load_report = report


@pytest.mark.parametrize(("overrides", "needle"), [
    ({"scheduler_restored": False}, "scheduler"),
    ({"swa_expected": True, "swa_restored": False}, "swa_model"),
    ({"model_unexpected": ("old_head.weight",)}, "old_head.weight"),
    ({"model_shape_skipped": ("head.weight",)}, "head.weight"),
])
def test_the_load_report_check_refuses_each_partial_restore(
    tmp_path: Path, overrides: dict, needle: str,
) -> None:
    _check_resume_load_report(tmp_path, _Reported(_report()))  # complete: passes
    with pytest.raises(IncompleteResumeCheckpointError, match=needle):
        _check_resume_load_report(tmp_path, _Reported(_report(**overrides)))


def test_a_trainer_that_reports_nothing_cannot_pass_as_complete(tmp_path: Path) -> None:
    with pytest.raises(IncompleteResumeCheckpointError, match="reported nothing"):
        _check_resume_load_report(tmp_path, _Reported(None))


def test_the_trial_wires_resume_strictness_into_the_pid() -> None:
    """`train_trial` is too large to drive here; pin the one call-site argument."""
    import inspect

    from chess_anti_engine.tune import trainable

    src = inspect.getsource(trainable.train_trial)
    assert 'require_complete=restore.startup_source == "checkpoint"' in src


# Spelled out, not imported (see the meta-key test).
@pytest.mark.parametrize("key", [
    "nodes", "wdl_regret", "ema_winrate", "games_since_adjust", "regret_history", "nodes_history",
])
def test_a_resume_refuses_a_pid_state_missing_a_core_field(key: str) -> None:
    """`load_state_dict` back-fills absent keys from the fresh controller without
    counting a fallback, so the counter alone cannot see a truncated file."""
    state = {k: v for k, v in _PID_STATE.items() if k != key}
    with pytest.raises(IncompleteResumeCheckpointError, match=key):
        _init_pid(_pid_tc(), {}, state, None, require_complete=True)
    assert _init_pid(_pid_tc(), {}, state, None) is not None  # salvage: tolerated


def test_the_legacy_inverse_history_name_still_resumes() -> None:
    state = dict(_PID_STATE)
    state["inverse_history"] = state.pop("regret_history")
    assert _init_pid(_pid_tc(), {}, state, None, require_complete=True) is not None


def test_a_lost_zclip_ema_refuses(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    payload["zclip"] = None
    torch.save(payload, ckpt_dir / "trainer.pt")
    _assert_refused(tmp_path, ckpt_dir, "ZClip")


def _poison_zclip(ckpt_dir: Path) -> None:
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    payload["zclip"] = {"initialized": True, "mean": float("nan"), "var": 1.0, "buffer": []}
    torch.save(payload, ckpt_dir / "trainer.pt")


def test_a_poisoned_zclip_ema_refuses_by_default_and_names_the_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RESUME_RESET_NONFINITE_ZCLIP_ENV, raising=False)
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    _poison_zclip(ckpt_dir)
    _assert_refused(tmp_path, ckpt_dir, f"{RESUME_RESET_NONFINITE_ZCLIP_ENV}=1")
    monkeypatch.setenv(RESUME_RESET_NONFINITE_ZCLIP_ENV, "true")  # only exactly "1"
    _assert_refused(tmp_path, ckpt_dir, "poisoned")


def test_the_opt_in_resets_only_the_clip_statistics_and_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(RESUME_RESET_NONFINITE_ZCLIP_ENV, "1")
    ckpt_dir, source = _complete_checkpoint(tmp_path)
    _poison_zclip(ckpt_dir)
    restore, rng, target = _resume(tmp_path, ckpt_dir)
    assert restore.startup_source == "checkpoint"
    assert target.resume_reset_nonfinite_zclip
    assert target.step == source.step
    assert rng.bit_generator.state == _SAVED_RNG
    report = target.last_load_report
    assert report is not None
    assert not report.zclip_restored
    assert report.zclip_payload_poisoned
    assert target.zclip.initialized is False

    monkeypatch.setattr(
        "chess_anti_engine.tune.trainable_report.save_holdout_rows", lambda **_kw: 0,
    )
    out = tmp_path / "next_checkpoint"
    out.mkdir()
    _save_trial_checkpoint(
        trainer=target, buf=SimpleNamespace(flush=lambda: None), ckpt_dir=out,
        rng=rng, trial_id=_TRIAL, trial_dir=tmp_path, config={"optimizer": "aurora"},
        base_seed=7, restore=restore, iteration_idx=8, current_window=4,
        holdout_buf=None, holdout_frozen=False, holdout_generation=0,
        holdout_ruler="", opp_strength_ema=0.0, yaml_keys=[],
        Checkpoint=SimpleNamespace(from_directory=lambda d: d),
    )
    meta = json.loads((out / "trial_meta.json").read_text(encoding="utf-8"))
    assert meta["resume_reset_nonfinite_zclip"] is True


def test_holdout_rows_promised_by_trial_meta_must_be_present(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    meta = json.loads((ckpt_dir / "trial_meta.json").read_text(encoding="utf-8"))
    meta["holdout_rows_saved"] = 2000
    (ckpt_dir / "trial_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _assert_refused(tmp_path, ckpt_dir, "holdout.npz")
    meta["holdout_rows_saved"] = 0  # a zero-row holdout writes no file
    (ckpt_dir / "trial_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert _resume(tmp_path, ckpt_dir)[0].startup_source == "checkpoint"


def test_an_exploit_clone_is_deliberately_exempt_from_the_load_report_check(
    tmp_path: Path,
) -> None:
    """A PB2 clone takes a DONOR's weights into another trial; the warm-start
    tolerance of `Trainer.load` is its contract, not a recovery's."""
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    del payload["model"]["head.bias"]
    torch.save(payload, ckpt_dir / "trainer.pt")
    restore, _, target = _resume(tmp_path, ckpt_dir, trial_id="trial-b")
    assert restore.startup_source == "exploit_restore"
    report = target.last_load_report
    assert report is not None
    assert "head.bias" in report.model_missing


@pytest.mark.parametrize(("key", "value"), [
    ("nodes", 0), ("nodes", -5), ("nodes", 1.5), ("nodes", True),
    ("ema_winrate", 1.5), ("ema_winrate", float("nan")),
    ("wdl_regret", "x"), ("games_since_adjust", -1), ("regret_history", {}),
])
def test_a_resume_refuses_pid_values_that_cannot_describe_a_difficulty(
    key: str, value: object,
) -> None:
    state = {**_PID_STATE, key: value}
    with pytest.raises(IncompleteResumeCheckpointError, match=key):
        _init_pid(_pid_tc(), {}, state, None, require_complete=True)


def test_an_empty_pid_state_refuses_a_resume() -> None:
    with pytest.raises(IncompleteResumeCheckpointError, match="lacks"):
        _init_pid(_pid_tc(), {}, {}, None, require_complete=True)


def test_dropped_optimizer_moments_refuse(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    slot, state = next(
        (k, v) for k, v in payload["opt"]["state"].items()
        if any(torch.is_tensor(t) and t.dim() >= 1 and t.numel() > 1 for t in v.values())
    )
    for key, value in list(state.items()):
        if torch.is_tensor(value) and value.dim() >= 1 and value.numel() > 1:
            state[key] = torch.zeros(1, 1)
    payload["opt"]["state"][slot] = state
    torch.save(payload, ckpt_dir / "trainer.pt")
    _assert_refused(tmp_path, ckpt_dir, "optimizer moments")


# --- declared config-owned migrations (model/__init__.py
#     `_RESUME_CONFIG_OWNED_ENCODING_KEYS`) -------------------------------------

def _net_cfg(aux: int | None):
    from chess_anti_engine.model import ModelConfig

    return dataclasses.replace(
        ModelConfig(kind="transformer", embed_dim=32, num_layers=2, num_heads=4, use_smolgen=False),
        aux_policy_head_dim=aux,
    )


def _net_trainer(cfg, log_dir: Path) -> Trainer:
    from chess_anti_engine.model import build_model

    torch.manual_seed(0)
    return Trainer(
        build_model(cfg), device="cpu", lr=1e-3, optimizer="aurora",
        matrix_optimizer_scope="mlp_out", use_amp=False, warmup_steps=0,
        log_dir=log_dir, tb_log_interval=1000, prefetch_batches=False, model_config=cfg,
    )


def _stepped(trainer: Trainer) -> Trainer:
    trainer.opt.zero_grad(set_to_none=True)
    out = trainer.model(torch.zeros(2, 175, 8, 8))
    torch.stack([v.float().sum() for v in out.values()]).sum().backward()
    trainer.opt.step()
    return trainer


def _migration_checkpoint(tmp_path: Path, *, donor_aux: int | None) -> Path:
    ckpt_dir = tmp_path / "checkpoint_000003"
    ckpt_dir.mkdir()
    _stepped(_net_trainer(_net_cfg(donor_aux), tmp_path / "donor-tb")).save(ckpt_dir / "trainer.pt")
    (ckpt_dir / "trial_meta.json").write_text(json.dumps({
        "owner_trial_id": _TRIAL, "optimizer": "aurora", "global_iter": 3, "current_window": 0,
    }), encoding="utf-8")
    (ckpt_dir / "rng_state.json").write_text(json.dumps(_SAVED_RNG), encoding="utf-8")
    (ckpt_dir / "pid_state.json").write_text(json.dumps(_PID_STATE), encoding="utf-8")
    return ckpt_dir


def _resume_net(tmp_path: Path, ckpt_dir: Path, *, aux: int | None):
    from chess_anti_engine.model import resume_model_config_from_arch
    from chess_anti_engine.tune.trainable_init import peek_checkpoint_arch

    arch = peek_checkpoint_arch(_Ckpt(ckpt_dir))
    assert arch is not None
    cfg = resume_model_config_from_arch(arch, _net_cfg(aux))  # what train_trial does
    target = _net_trainer(cfg, tmp_path / "target-tb")
    restore, _ = _restore_checkpoint_or_salvage(
        config={"optimizer": "aurora"}, trainer=target, device="cpu", trial_id=_TRIAL,
        trial_dir=tmp_path / _TRIAL, base_seed=1, active_seed=2,
        rng=np.random.default_rng(3), ckpt=_Ckpt(ckpt_dir),
    )
    return restore, target


def test_a_declared_width_migration_resumes_and_names_the_fresh_tensors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt_dir = _migration_checkpoint(tmp_path, donor_aux=None)
    restore, target = _resume_net(tmp_path, ckpt_dir, aux=16)
    assert restore.startup_source == "checkpoint"
    report = target.last_load_report
    assert report is not None
    assert set(report.model_shape_skipped) == {
        "policy_soft.q.weight", "policy_soft.q.bias", "policy_soft.k.weight", "policy_soft.k.bias",
        "policy_sf.q.weight", "policy_sf.q.bias", "policy_sf.k.weight", "policy_sf.k.bias",
    }
    line = next(
        ln for ln in capsys.readouterr().out.splitlines()
        if "declared config-owned migration" in ln
    )
    for name in report.model_shape_skipped:
        assert name in line


def test_the_declared_set_is_exactly_the_tensors_the_migration_changes() -> None:
    from chess_anti_engine.model import build_model

    arch = dataclasses.asdict(_net_cfg(None))
    declared = declared_migration_tensors(arch, build_model(_net_cfg(16)))
    assert declared == {
        f"{head}.{proj}.{kind}"
        for head in ("policy_soft", "policy_sf") for proj in ("q", "k") for kind in ("weight", "bias")
    }
    assert declared_migration_tensors(arch, build_model(_net_cfg(None))) == frozenset()
    assert declared_migration_tensors(None, build_model(_net_cfg(16))) == frozenset()


def test_a_loss_outside_the_declared_migration_still_refuses(tmp_path: Path) -> None:
    ckpt_dir = _migration_checkpoint(tmp_path, donor_aux=None)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    victim = next(k for k in payload["model"] if k.startswith("value"))
    del payload["model"][victim]
    torch.save(payload, ckpt_dir / "trainer.pt")
    with pytest.raises(IncompleteResumeCheckpointError, match="declared migration") as info:
        _resume_net(tmp_path, ckpt_dir, aux=16)
    assert victim in str(info.value)
    assert "policy_soft.q.weight" not in str(info.value)
