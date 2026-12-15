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
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from chess_anti_engine.replay import ArrayReplayBuffer
from chess_anti_engine.train.trainer import CheckpointLoadReport, Trainer
from chess_anti_engine.tune.holdout_state import save_holdout_rows
from chess_anti_engine.tune.trainable import _init_pid
from chess_anti_engine.tune.trainable_report import _save_trial_checkpoint
from chess_anti_engine.tune.trainable_init import (
    RESUME_RESET_NONFINITE_ZCLIP_ENV,
    RESUME_REQUIRED_TRAINER_KEYS,
    IncompleteResumeCheckpointError,
    RESUME_ACCEPT_MIGRATION_ENV,
    _check_resume_load_report,
    derive_resume_migration,
    _restore_checkpoint_or_salvage,
    _restore_holdout_buffer,
)
from chess_anti_engine.tune.trial_config import RestoreResult, TrialConfig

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


def _holdout(*, n: int = 3, marker: int = 4, planes: int = 175, width: int = 1858) -> ArrayReplayBuffer:
    buf = ArrayReplayBuffer(8, rng=np.random.default_rng(0))
    x = np.zeros((n, planes, 8, 8), dtype=np.float16)
    x[:, 0, 0, 0] = marker
    policy = np.zeros((n, width), dtype=np.float16)
    policy[:, 0] = 1
    buf.add_many_arrays({
        "x": x, "policy_target": policy, "wdl_target": np.zeros(n, dtype=np.int8),
        "has_policy": np.ones(n, dtype=np.uint8), "priority": np.ones(n, dtype=np.float32),
    })
    return buf


def _checkpoint_with_holdout(tmp_path: Path) -> Path:
    ckpt_dir, trainer = _complete_checkpoint(tmp_path)
    _save_trial_checkpoint(
        trainer=trainer, buf=SimpleNamespace(flush=lambda: None), ckpt_dir=ckpt_dir,
        rng=np.random.default_rng(41), trial_id=_TRIAL, trial_dir=tmp_path,
        config={"optimizer": "aurora"}, base_seed=7, restore=RestoreResult(active_seed=7),
        iteration_idx=7, current_window=4, holdout_buf=_holdout(), holdout_frozen=True,
        holdout_generation=2, holdout_ruler="", opp_strength_ema=0.0, yaml_keys=[],
        Checkpoint=SimpleNamespace(from_directory=lambda d: d),
    )
    return ckpt_dir


@pytest.mark.parametrize("legacy", [False, True])
def test_strict_resume_installs_the_checked_holdout_even_if_file_changes(tmp_path: Path, legacy: bool) -> None:
    ckpt_dir = _checkpoint_with_holdout(tmp_path)
    meta_path = ckpt_dir / "trial_meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta["holdout_sha256"] == hashlib.sha256((ckpt_dir / "holdout.npz").read_bytes()).hexdigest()
    if legacy:
        del meta["holdout_sha256"]
        meta_path.write_text(json.dumps(meta))

    restore, rng, _ = _resume(tmp_path, ckpt_dir)
    save_holdout_rows(ckpt_dir=ckpt_dir, holdout_buf=_holdout(marker=7))
    buf = ArrayReplayBuffer(8, rng=rng)
    _restore_holdout_buffer(tc=TrialConfig(freeze_holdout_at=3), restore=restore, holdout_buf=buf)
    assert len(buf) == 3
    assert (restore.holdout_frozen, restore.holdout_generation) == (True, 2)
    np.testing.assert_array_equal(buf.export_arrays()["x"][:, 0, 0, 0], [4, 4, 4])


@pytest.mark.parametrize("damage", ["replaced", "truncated", "count", "planes", "policy", "bad_marker", "bad_digest"])
def test_strict_resume_refuses_bad_holdout_before_loading_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    ckpt_dir = _checkpoint_with_holdout(tmp_path)
    meta_path = ckpt_dir / "trial_meta.json"
    meta = json.loads(meta_path.read_text())
    if damage in {"truncated", "count", "planes", "policy"}:
        # Legacy checkpoints lack a digest but still promise a particular row set.
        meta.pop("holdout_sha256", None)
    if damage == "replaced":
        save_holdout_rows(ckpt_dir=ckpt_dir, holdout_buf=_holdout(marker=9))
    elif damage == "truncated":
        (ckpt_dir / "holdout.npz").write_bytes(b"broken")
    elif damage == "count":
        meta["holdout_rows_saved"] = 4
    elif damage == "planes":
        save_holdout_rows(ckpt_dir=ckpt_dir, holdout_buf=_holdout(planes=146))
    elif damage == "policy":
        save_holdout_rows(ckpt_dir=ckpt_dir, holdout_buf=_holdout(width=4672))
    elif damage == "bad_marker":
        meta["holdout_rows_saved"] = True
    else:
        meta["holdout_sha256"] = None
    meta_path.write_text(json.dumps(meta))
    monkeypatch.setattr(Trainer, "load", lambda *_: pytest.fail("weights changed before holdout refusal"))
    _assert_refused(tmp_path, ckpt_dir, "holdout.npz")


@pytest.mark.parametrize("field", ["has_policy", "priority"])
def test_count_only_holdout_checks_auxiliary_row_dimensions(tmp_path: Path, field: str) -> None:
    ckpt_dir = _checkpoint_with_holdout(tmp_path)
    meta_path = ckpt_dir / "trial_meta.json"
    meta = json.loads(meta_path.read_text())
    del meta["holdout_sha256"]
    meta_path.write_text(json.dumps(meta))
    path = ckpt_dir / "holdout.npz"
    with np.load(path, allow_pickle=False) as archive:
        arrs = dict(archive)
    arrs[field] = arrs[field][:-1]
    np.savez(path, **arrs)
    _assert_refused(tmp_path, ckpt_dir, field)


def test_strict_holdout_validates_before_applying_a_reduced_capacity(tmp_path: Path) -> None:
    ckpt_dir = _checkpoint_with_holdout(tmp_path)
    restore, rng, _ = _resume(tmp_path, ckpt_dir, config={"holdout_capacity": 2})
    buf = ArrayReplayBuffer(2, rng=rng)
    _restore_holdout_buffer(tc=TrialConfig(holdout_capacity=2), restore=restore, holdout_buf=buf)
    assert len(buf) == 2
    assert restore.verified_holdout is None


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


@pytest.mark.parametrize(("field", "value"), [
    ("held_wins", -1), ("held_losses", 1.5), ("held_draws", True),
    ("held_losses", float("inf")), ("regret_stage_complete", "false"),
])
def test_strict_pid_resume_rejects_invalid_pooled_state(field: str, value: object) -> None:
    state = {**_PID_STATE, "games_since_adjust": 4, field: value}
    with pytest.raises(IncompleteResumeCheckpointError, match=field):
        _init_pid(_pid_tc(), {}, state, None, require_complete=True)


def test_strict_pid_resume_checks_the_whole_held_sample() -> None:
    state = {**_PID_STATE, "games_since_adjust": 4, "held_wins": 2, "held_draws": 2}
    pid = _init_pid(_pid_tc(), {}, state, None, require_complete=True)
    assert pid is not None
    assert pid.observe(wins=0, draws=0, losses=6).raw_winrate == pytest.approx(0.3)
    with pytest.raises(IncompleteResumeCheckpointError, match="held"):
        _init_pid(_pid_tc(), {}, {**state, "held_losses": 1}, None, require_complete=True)
    del state["held_draws"]
    with pytest.raises(IncompleteResumeCheckpointError, match="held_draws"):
        _init_pid(_pid_tc(), {}, state, None, require_complete=True)


def test_legacy_pid_without_held_results_can_resume_and_resave() -> None:
    state = {k: v for k, v in _PID_STATE.items() if not k.startswith("held_")}
    state["games_since_adjust"] = 4
    pid = _init_pid(_pid_tc(), {}, state, None, require_complete=True)
    assert pid is not None
    pid.observe(wins=2, draws=0, losses=0)
    resumed = _init_pid(_pid_tc(), {}, pid.state_dict(), None, require_complete=True)
    assert resumed is not None
    assert resumed.observe(wins=0, draws=0, losses=4).raw_winrate == pytest.approx(2 / 6)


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

def _net_cfg(aux: int | None, *, embedding: str = "off"):
    from chess_anti_engine.model import ModelConfig

    return dataclasses.replace(
        ModelConfig(kind="transformer", embed_dim=32, num_layers=2, num_heads=4, use_smolgen=False),
        aux_policy_head_dim=aux, policy_embedding_mode=embedding,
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


def _migration_checkpoint(
    tmp_path: Path, *, donor_aux: int | None, embedding: str = "off",
) -> Path:
    ckpt_dir = tmp_path / "checkpoint_000003"
    ckpt_dir.mkdir()
    donor = _net_trainer(_net_cfg(donor_aux, embedding=embedding), tmp_path / "donor-tb")
    _stepped(donor).save(ckpt_dir / "trainer.pt")
    (ckpt_dir / "trial_meta.json").write_text(json.dumps({
        "owner_trial_id": _TRIAL, "optimizer": "aurora", "global_iter": 3, "current_window": 0,
    }), encoding="utf-8")
    (ckpt_dir / "rng_state.json").write_text(json.dumps(_SAVED_RNG), encoding="utf-8")
    (ckpt_dir / "pid_state.json").write_text(json.dumps(_PID_STATE), encoding="utf-8")
    return ckpt_dir


def _resume_net(tmp_path: Path, ckpt_dir: Path, *, aux: int | None, embedding: str = "off"):
    from chess_anti_engine.model import resume_model_config_from_arch
    from chess_anti_engine.tune.trainable_init import peek_checkpoint_arch

    arch = peek_checkpoint_arch(_Ckpt(ckpt_dir))
    assert arch is not None
    # What train_trial does: topology from the checkpoint, config-owned keys from the run.
    cfg = resume_model_config_from_arch(arch, _net_cfg(aux, embedding=embedding))
    target = _net_trainer(cfg, tmp_path / "target-tb")
    restore, _ = _restore_checkpoint_or_salvage(
        config={"optimizer": "aurora"}, trainer=target, device="cpu", trial_id=_TRIAL,
        trial_dir=tmp_path / _TRIAL, base_seed=1, active_seed=2,
        rng=np.random.default_rng(3), ckpt=_Ckpt(ckpt_dir),
    )
    return restore, target


_AUX_TENSORS = {
    f"{head}.{proj}.{kind}"
    for head in ("policy_soft", "policy_sf") for proj in ("q", "k") for kind in ("weight", "bias")
}


def test_an_unacknowledged_migration_refuses_naming_keys_and_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RESUME_ACCEPT_MIGRATION_ENV, raising=False)
    ckpt_dir = _migration_checkpoint(tmp_path, donor_aux=None)
    with pytest.raises(IncompleteResumeCheckpointError, match="aux_policy_head_dim") as info:
        _resume_net(tmp_path, ckpt_dir, aux=16)
    msg = str(info.value)
    assert f"{RESUME_ACCEPT_MIGRATION_ENV}=aux_policy_head_dim" in msg
    assert "copy of ITS OWN yaml" in msg
    for name in _AUX_TENSORS:
        assert name in msg


def test_the_documented_width_migration_passes_only_with_the_exact_acknowledgement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt_dir = _migration_checkpoint(tmp_path, donor_aux=None)
    monkeypatch.setenv(RESUME_ACCEPT_MIGRATION_ENV, " aux_policy_head_dim ")
    restore, target = _resume_net(tmp_path, ckpt_dir, aux=16)
    assert restore.startup_source == "checkpoint"
    report = target.last_load_report
    assert report is not None
    assert set(report.model_shape_skipped) == _AUX_TENSORS
    line = next(
        ln for ln in capsys.readouterr().out.splitlines()
        if "ACKNOWLEDGED config-owned migration" in ln
    )
    assert "aux_policy_head_dim: None -> 16" in line
    for name in _AUX_TENSORS:
        assert name in line
    assert target.resume_accepted_migration == {
        "keys": {"aux_policy_head_dim": [None, 16]}, "tensors": sorted(_AUX_TENSORS),
    }
    # ... and the record reaches the next checkpoint's trial_meta.json.
    out = tmp_path / "next_checkpoint"
    out.mkdir()
    _save_trial_checkpoint(
        trainer=target, buf=SimpleNamespace(flush=lambda: None), ckpt_dir=out,
        rng=np.random.default_rng(0), trial_id=_TRIAL, trial_dir=tmp_path,
        config={"optimizer": "aurora"}, base_seed=7, restore=restore, iteration_idx=8,
        current_window=4, holdout_buf=None, holdout_frozen=False, holdout_generation=0,
        holdout_ruler="", opp_strength_ema=0.0, yaml_keys=[],
        Checkpoint=SimpleNamespace(from_directory=lambda d: d),
    )
    meta = json.loads((out / "trial_meta.json").read_text(encoding="utf-8"))
    assert meta["resume_accepted_migration"] == target.resume_accepted_migration


def test_the_result_row_carries_the_accepted_migration_in_stable_columns() -> None:
    from chess_anti_engine.tune.trainable_report import _accepted_migration_columns

    assert _accepted_migration_columns(None) == {
        "resume_accepted_migration_keys": "", "resume_accepted_migration_tensors": "",
    }
    cols = _accepted_migration_columns(
        {"keys": {"a": [1, 2], "b": [0, 1]}, "tensors": ["x.weight", "x.bias"]},
    )
    assert cols == {
        "resume_accepted_migration_keys": "a|b",
        "resume_accepted_migration_tensors": "x.weight|x.bias",
    }


def test_the_report_dict_splices_the_migration_columns() -> None:
    import inspect

    from chess_anti_engine.tune import trainable_report

    src = inspect.getsource(trainable_report._build_report_dict)
    assert '_accepted_migration_columns(getattr(trainer, "resume_accepted_migration", None))' in src


@pytest.mark.parametrize("ack", [
    "aux_policy_head_dim",  # subset
    "aux_policy_head_dim,policy_embedding_mode,history_rep_fix",  # superset
    "policy_embedding_mode,aux_policy_head_dimm",  # misspelt
])
def test_a_subset_or_superset_acknowledgement_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ack: str,
) -> None:
    ckpt_dir = _migration_checkpoint(tmp_path, donor_aux=None, embedding="linear")
    monkeypatch.setenv(RESUME_ACCEPT_MIGRATION_ENV, ack)
    with pytest.raises(IncompleteResumeCheckpointError, match="does not match") as info:
        _resume_net(tmp_path, ckpt_dir, aux=16, embedding="off")
    msg = str(info.value)
    assert "policy_embedding.weight" in msg
    assert f"{RESUME_ACCEPT_MIGRATION_ENV}=aux_policy_head_dim,policy_embedding_mode" in msg
    # The exact pair passes, in either order.
    monkeypatch.setenv(RESUME_ACCEPT_MIGRATION_ENV, "policy_embedding_mode,aux_policy_head_dim")
    shutil.rmtree(tmp_path / "target-tb", ignore_errors=True)
    assert _resume_net(tmp_path, ckpt_dir, aux=16, embedding="off")[0].startup_source == "checkpoint"


def test_a_stale_acknowledgement_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_dir = _migration_checkpoint(tmp_path, donor_aux=16)
    monkeypatch.setenv(RESUME_ACCEPT_MIGRATION_ENV, "aux_policy_head_dim")
    with pytest.raises(IncompleteResumeCheckpointError, match="stale acknowledgement"):
        _resume_net(tmp_path, ckpt_dir, aux=16)
    monkeypatch.delenv(RESUME_ACCEPT_MIGRATION_ENV)
    shutil.rmtree(tmp_path / "target-tb", ignore_errors=True)
    assert _resume_net(tmp_path, ckpt_dir, aux=16)[0].startup_source == "checkpoint"


def test_main_yaml_over_a_live_checkpoint_refuses_naming_all_18_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reviewer's case at production scale (models built on ``meta``).

    The run config is this branch's ``configs/pbt2_small.yaml``; the checkpoint
    arch is the same model with the three config-owned values the live run's
    yaml sets (categorical_head_coupled true, policy_embedding_mode linear,
    aux_policy_head_dim 128), as live checkpoint 727's arch carries them.
    """
    import yaml

    from chess_anti_engine.model import build_model, resume_model_config_from_arch
    from chess_anti_engine.tune.trainable import _build_trial_model_config
    from chess_anti_engine.utils.config_yaml import flatten_run_config_defaults

    monkeypatch.delenv(RESUME_ACCEPT_MIGRATION_ENV, raising=False)
    repo = Path(__file__).resolve().parents[1]
    raw = yaml.safe_load((repo / "configs" / "pbt2_small.yaml").read_text(encoding="utf-8"))
    main_cfg = _build_trial_model_config(TrialConfig.from_dict(flatten_run_config_defaults(raw)))
    live_arch = dataclasses.asdict(dataclasses.replace(
        main_cfg, categorical_head_coupled=True, policy_embedding_mode="linear",
        aux_policy_head_dim=128,
    ))
    run_cfg = resume_model_config_from_arch(live_arch, main_cfg)
    with torch.device("meta"):
        model = build_model(run_cfg)
    migration = derive_resume_migration(live_arch, run_cfg, model)
    assert set(migration.changed) == {
        "categorical_head_coupled", "policy_embedding_mode", "aux_policy_head_dim",
    }
    assert len(migration.tensors) == 18
    assert {"policy_embedding.weight", "policy_embedding.bias"} <= migration.tensors
    lost = tuple(sorted(migration.tensors))
    with pytest.raises(IncompleteResumeCheckpointError) as info:
        _check_resume_load_report(
            tmp_path, _Reported(_report(model_missing=lost)), migration=migration,
        )
    msg = str(info.value)
    for name in lost:
        assert name in msg
    for key in migration.changed:
        assert key in msg
    # The same arch under a copy of its OWN config is no migration.
    own = resume_model_config_from_arch(live_arch, dataclasses.replace(
        main_cfg, categorical_head_coupled=True, policy_embedding_mode="linear",
        aux_policy_head_dim=128,
    ))
    with torch.device("meta"):
        assert derive_resume_migration(live_arch, own, build_model(own)).changed == {}


def test_the_derived_set_is_exactly_the_tensors_the_migration_changes() -> None:
    from chess_anti_engine.model import build_model

    arch = dataclasses.asdict(_net_cfg(None))
    migration = derive_resume_migration(arch, _net_cfg(16), build_model(_net_cfg(16)))
    assert migration.changed == {"aux_policy_head_dim": (None, 16)}
    assert migration.tensors == _AUX_TENSORS
    assert migration.tensors_by_key == {"aux_policy_head_dim": tuple(sorted(_AUX_TENSORS))}
    assert derive_resume_migration(arch, _net_cfg(None), build_model(_net_cfg(None))).changed == {}
    assert derive_resume_migration(None, _net_cfg(16), build_model(_net_cfg(16))).tensors == frozenset()
    # No live config (a trainer built without one): nothing is derivable, so
    # any tensor loss refuses as undeclared.
    assert derive_resume_migration(arch, None, build_model(_net_cfg(16))).tensors == frozenset()


def test_a_loss_outside_an_acknowledged_migration_still_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_dir = _migration_checkpoint(tmp_path, donor_aux=None)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    victim = next(k for k in payload["model"] if k.startswith("value"))
    del payload["model"][victim]
    torch.save(payload, ckpt_dir / "trainer.pt")
    monkeypatch.setenv(RESUME_ACCEPT_MIGRATION_ENV, "aux_policy_head_dim")
    with pytest.raises(IncompleteResumeCheckpointError, match="declared migration") as info:
        _resume_net(tmp_path, ckpt_dir, aux=16)
    assert victim in str(info.value)
    assert "policy_soft.q.weight" not in str(info.value)


def test_an_emptied_optimizer_state_in_a_trained_checkpoint_refuses(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    assert payload["opt"]["state"]
    assert int(payload["step"]) > 0
    payload["opt"]["state"] = {}
    torch.save(payload, ckpt_dir / "trainer.pt")
    _assert_refused(tmp_path, ckpt_dir, "no per-parameter moments")


def test_an_untrained_checkpoint_may_have_no_optimizer_state(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    payload["opt"]["state"] = {}
    payload["step"] = 0
    torch.save(payload, ckpt_dir / "trainer.pt")
    assert _resume(tmp_path, ckpt_dir)[0].startup_source == "checkpoint"


@pytest.mark.parametrize("bad_row", [["broken"], [1.0, "x", 0.1], [float("nan"), 0.5, 0.1], [1.0, 0.5]])
def test_a_malformed_pid_history_row_refuses_a_strict_resume(bad_row: list) -> None:
    state = _pid_state()
    state["regret_history"] = [*state["regret_history"], bad_row]
    with pytest.raises(IncompleteResumeCheckpointError, match="pid_restore_fallbacks"):
        _init_pid(_pid_tc(), {}, state, None, require_complete=True)
    state["regret_history"] = state["regret_history"][:-1]
    _init_pid(_pid_tc(), {}, state, None, require_complete=True)


# --- optimizer layouts: "has state" asked of each layout the factory builds ---
# (train/trainer.py: nadamw, adamw, muon, aurora, soap plain, soap with a matrix
# scope -> _ChainedOptimizer, and SODAWeightDecayWrapper around any of them)

_LAYOUTS = {
    "nadamw": {"optimizer": "nadamw"},
    "adamw": {"optimizer": "adamw"},
    "muon": {"optimizer": "muon"},
    "aurora": {"optimizer": "aurora"},
    "soap": {"optimizer": "soap", "matrix_optimizer_scope": "default"},
    "soap_scoped_chained": {"optimizer": "soap"},
    "aurora_soda": {"optimizer": "aurora", "weight_decay_mode": "soda"},
    "soap_scoped_chained_soda": {"optimizer": "soap", "weight_decay_mode": "soda"},
}


def _layout_trainer(log_dir: Path, layout: str, *, seed: int = 0) -> Trainer:
    torch.manual_seed(seed)
    spec = {
        "optimizer": "aurora", "matrix_optimizer_scope": "mlp_out",
        "weight_decay_mode": "weight_decay", **_LAYOUTS[layout],
    }
    return Trainer(
        _Model(), device="cpu", lr=3e-5, optimizer=spec["optimizer"],
        matrix_optimizer_scope=spec["matrix_optimizer_scope"],
        weight_decay_mode=spec["weight_decay_mode"], matrix_lr_multiplier=20.0,
        matrix_weight_decay=1e-3, aux_weight_decay=1e-4,
        warmup_steps=10, warmup_lr_start=1e-5, lr_eta_min=1e-5,
        use_amp=False, use_compile=False, aurora_cuda_graphs=False,
        aurora_polar_steps=1, aurora_polar_dtype="fp32", swa_start=-1,
        log_dir=log_dir, tb_log_interval=10**9, prefetch_batches=False,
    )


def _layout_checkpoint(tmp_path: Path, layout: str) -> Path:
    source = _layout_trainer(tmp_path / "source-tb", layout)
    _train_a_little(source)
    ckpt_dir = tmp_path / "checkpoint_000007"
    ckpt_dir.mkdir()
    source.save(ckpt_dir / "trainer.pt")
    (ckpt_dir / "trial_meta.json").write_text(json.dumps({
        "owner_trial_id": _TRIAL, "optimizer": _LAYOUTS[layout]["optimizer"],
        "global_iter": 7, "current_window": 4,
    }), encoding="utf-8")
    (ckpt_dir / "rng_state.json").write_text(json.dumps(_SAVED_RNG), encoding="utf-8")
    (ckpt_dir / "pid_state.json").write_text(json.dumps(_PID_STATE), encoding="utf-8")
    return ckpt_dir


def _resume_layout(tmp_path: Path, ckpt_dir: Path, layout: str):
    target = _layout_trainer(tmp_path / "target-tb", layout, seed=1)
    restore, _ = _restore_checkpoint_or_salvage(
        config={"optimizer": _LAYOUTS[layout]["optimizer"]},
        trainer=target, device="cpu", trial_id=_TRIAL,
        trial_dir=tmp_path / _TRIAL, base_seed=123, active_seed=999,
        rng=np.random.default_rng(999), ckpt=_Ckpt(ckpt_dir),
    )
    return restore, target


def _opt_parts(opt_payload: dict) -> list[dict]:
    """The state-holding dicts of an optimizer payload, per layout."""
    if "optimizers" in opt_payload:
        return list(opt_payload["optimizers"])
    return [opt_payload]


def test_the_layout_table_covers_every_optimizer_shape(tmp_path: Path) -> None:
    from chess_anti_engine.train.soda import SODAWeightDecayWrapper
    from chess_anti_engine.train.trainer import _ChainedOptimizer

    kinds = {
        layout: (
            type(t.opt).__name__,
            type(getattr(t.opt, "base", t.opt)).__name__,
        )
        for layout in _LAYOUTS
        for t in [_layout_trainer(tmp_path / layout, layout)]
    }
    assert kinds["soap_scoped_chained"][0] == _ChainedOptimizer.__name__
    assert kinds["soap_scoped_chained_soda"] == (
        SODAWeightDecayWrapper.__name__, _ChainedOptimizer.__name__,
    )
    assert kinds["aurora_soda"][0] == SODAWeightDecayWrapper.__name__
    assert kinds["soap"][0] == "SOAP"


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
def test_a_trained_checkpoint_of_each_optimizer_layout_resumes(tmp_path: Path, layout: str) -> None:
    ckpt_dir = _layout_checkpoint(tmp_path, layout)
    restore, target = _resume_layout(tmp_path, ckpt_dir, layout)
    assert restore.startup_source == "checkpoint"
    report = target.last_load_report
    assert report is not None
    assert report.optimizer_restored
    assert not report.optimizer_state_empty


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
def test_an_emptied_optimizer_of_each_layout_refuses(tmp_path: Path, layout: str) -> None:
    ckpt_dir = _layout_checkpoint(tmp_path, layout)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    parts = _opt_parts(payload["opt"])
    assert all(part["state"] for part in parts)  # trained: every part has moments
    for part in parts:
        part["state"] = {}
    torch.save(payload, ckpt_dir / "trainer.pt")
    with pytest.raises(IncompleteResumeCheckpointError, match="no per-parameter moments"):
        _resume_layout(tmp_path, ckpt_dir, layout)


@pytest.mark.parametrize("layout", ["soap_scoped_chained", "soap_scoped_chained_soda"])
@pytest.mark.parametrize("child", [0, 1])
def test_one_emptied_child_of_a_chained_optimizer_refuses(
    tmp_path: Path, layout: str, child: int,
) -> None:
    ckpt_dir = _layout_checkpoint(tmp_path, layout)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    payload["opt"]["optimizers"][child]["state"] = {}
    torch.save(payload, ckpt_dir / "trainer.pt")
    with pytest.raises(IncompleteResumeCheckpointError, match=rf"optimizers\[{child}\]"):
        _resume_layout(tmp_path, ckpt_dir, layout)
