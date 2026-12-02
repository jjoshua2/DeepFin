"""#1627: a strict resume also checks the replay window and restores torch's RNG.

Replay: each trial checkpoint banks the window's identity (every shard's name
and row count, oldest first, plus a SHA-256 over that list) in
``replay_identity.json``; a same-trial resume checks the replay directory
against it before the buffer opens. Newer shards and ordinary window trimming
pass; anything else refuses (rules in ``tune/replay_identity.py``).

torch RNG: ``Trainer.save`` writes torch's CPU (and, when initialised, CUDA)
generator states; only the same-trial resume path installs them.

Checkpoints written before either field existed resume as before, with a
WARNING and an "unrecorded" result-row value.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from chess_anti_engine.replay.disk_buffer import DiskReplayBuffer
from chess_anti_engine.replay.shard import (
    delete_shard_path,
    iter_shard_paths,
    local_shard_path,
    save_local_shard_arrays,
)
from chess_anti_engine.tune.replay_identity import (
    SIDECAR_REPLAY_IDENTITY,
    replay_identity,
    verify_replay_identity,
)
from chess_anti_engine.tune.trainable_init import (
    IncompleteResumeCheckpointError,
    _check_replay_identity,
)
from chess_anti_engine.tune.trainable_report import _resume_state_columns, _save_trial_checkpoint
from chess_anti_engine.tune.trial_config import RestoreResult
from tests.test_resume_completeness import (
    _TRIAL,
    _assert_refused,
    _complete_checkpoint,
    _resume,
    _trainer,
)

_POLICY = 1858


def _arrays(n: int) -> dict[str, np.ndarray]:
    policy = np.zeros((n, _POLICY), dtype=np.float32)
    policy[:, 0] = 1.0
    return {
        "x": np.zeros((n, 146, 8, 8), dtype=np.float32),
        "policy_target": policy,
        "wdl_target": np.zeros((n,), dtype=np.int8),
        "priority": np.ones((n,), dtype=np.float32),
        "has_policy": np.ones((n,), dtype=np.uint8),
    }


def _buffer(shard_dir: Path, capacity: int = 1000) -> DiskReplayBuffer:
    return DiskReplayBuffer(
        capacity, shard_dir=shard_dir, rng=np.random.default_rng(0), read_only=False,
        shuffle_cap=50, shard_size=10, refresh_interval=10**9,
    )


def _write(buf: DiskReplayBuffer, rows: int) -> None:
    buf.add_many_arrays(_arrays(rows))
    buf.flush()


def _recorded_window(tmp_path: Path, *, shards: int = 5, capacity: int = 1000):
    """A real buffer that wrote ``shards`` shards of 10 rows, and its record."""
    shard_dir = tmp_path / "replay_shards"
    buf = _buffer(shard_dir, capacity)
    for _ in range(shards):
        _write(buf, 10)
    record = replay_identity(buf)
    assert record is not None
    return shard_dir, buf, record


def _ok(shard_dir: Path, record: dict):
    check, problems = verify_replay_identity(shard_dir, record)
    assert problems == []
    return check


def _refused(shard_dir: Path, record: dict, needle: str) -> None:
    _, problems = verify_replay_identity(shard_dir, record)
    assert any(needle in p for p in problems), problems


# --- the record and the rules ------------------------------------------------

def test_the_record_is_the_buffers_window_and_an_unchanged_dir_verifies(tmp_path: Path) -> None:
    shard_dir, buf, record = _recorded_window(tmp_path)
    assert [n for n, _ in record["shards"]] == [p.name for p in iter_shard_paths(shard_dir)]
    assert record["rows"] == len(buf) == 50
    check = _ok(shard_dir, record)
    assert (check.trimmed, check.newer, check.rows_now) == (0, 0, 50)


def test_newer_shards_written_after_the_checkpoint_are_normal(tmp_path: Path) -> None:
    shard_dir, buf, record = _recorded_window(tmp_path)
    _write(buf, 10)
    _write(buf, 10)  # the trial kept ingesting, then died before the next save
    check = _ok(shard_dir, record)
    assert (check.trimmed, check.newer) == (0, 2)


def test_ordinary_window_trimming_after_the_checkpoint_is_normal(tmp_path: Path) -> None:
    # Window full at save time; the real buffer's _enforce_window then deletes
    # the oldest shards as newer ones arrive.
    shard_dir, buf, record = _recorded_window(tmp_path, capacity=50)
    for _ in range(3):
        _write(buf, 10)
    assert len(iter_shard_paths(shard_dir)) == 5  # three trimmed, three newer
    check = _ok(shard_dir, record)
    assert (check.trimmed, check.newer, check.rows_now) == (3, 3, 50)


def test_a_missing_recorded_shard_between_survivors_refuses(tmp_path: Path) -> None:
    shard_dir, _, record = _recorded_window(tmp_path)
    delete_shard_path(iter_shard_paths(shard_dir)[2])
    _refused(shard_dir, record, "not window trimming")


def test_a_recorded_shard_with_changed_rows_refuses(tmp_path: Path) -> None:
    shard_dir, _, record = _recorded_window(tmp_path)
    victim = iter_shard_paths(shard_dir)[1]
    delete_shard_path(victim)
    save_local_shard_arrays(victim, arrs=_arrays(7))
    _refused(shard_dir, record, "changed row count")


def test_an_unrecorded_shard_below_the_newest_index_refuses(tmp_path: Path) -> None:
    shard_dir = tmp_path / "replay_shards"
    for index in (0, 2, 4):  # a window with gaps, as index-collision skips leave
        save_local_shard_arrays(local_shard_path(shard_dir, index), arrs=_arrays(10))
    record = replay_identity(_buffer(shard_dir))
    assert record is not None
    assert [n for n, _ in record["shards"]] == [
        local_shard_path(shard_dir, i).name for i in (0, 2, 4)
    ]
    save_local_shard_arrays(local_shard_path(shard_dir, 1), arrs=_arrays(10))
    _refused(shard_dir, record, "replaced or foreign")


def test_trimmed_shards_without_newer_data_refuse(tmp_path: Path) -> None:
    shard_dir, _, record = _recorded_window(tmp_path)
    for path in iter_shard_paths(shard_dir)[:2]:
        delete_shard_path(path)
    _refused(shard_dir, record, "no newer shard exists")


def test_more_rows_lost_than_trimming_explains_refuses(tmp_path: Path) -> None:
    shard_dir, buf, record = _recorded_window(tmp_path)
    for path in iter_shard_paths(shard_dir)[:3]:
        delete_shard_path(path)
    _write(buf, 2)  # 50 recorded -> 22 now; one 10-row trim could explain 40
    _refused(shard_dir, record, "window trimming can explain at most 10 fewer")


def test_an_emptied_replay_directory_refuses(tmp_path: Path) -> None:
    shard_dir, _, record = _recorded_window(tmp_path)
    for path in iter_shard_paths(shard_dir):
        delete_shard_path(path)
    _refused(shard_dir, record, "no newer shard exists")


def test_a_damaged_record_refuses(tmp_path: Path) -> None:
    shard_dir, _, record = _recorded_window(tmp_path)
    record = {**record, "shards": record["shards"][1:]}
    _refused(shard_dir, record, "does not match its own fingerprint")


def test_an_empty_window_at_save_time_accepts_any_later_shards(tmp_path: Path) -> None:
    shard_dir = tmp_path / "replay_shards"
    buf = _buffer(shard_dir)
    record = replay_identity(buf)
    assert record is not None
    assert record["rows"] == 0
    _write(buf, 10)
    assert _ok(shard_dir, record).newer == 1


# --- the checkpoint writer and the resume path --------------------------------

def _save(tmp_path: Path, trainer, buf, ckpt_dir: Path) -> dict:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _save_trial_checkpoint(
        trainer=trainer, buf=buf, ckpt_dir=ckpt_dir, rng=np.random.default_rng(0),
        trial_id=_TRIAL, trial_dir=tmp_path, config={"optimizer": "aurora"}, base_seed=7,
        restore=RestoreResult(startup_source="checkpoint"), iteration_idx=8, current_window=4,
        holdout_buf=None, holdout_frozen=False, holdout_generation=0, holdout_ruler="",
        opp_strength_ema=0.0, yaml_keys=[],
        Checkpoint=SimpleNamespace(from_directory=lambda d: d),
    )
    return json.loads((ckpt_dir / "trial_meta.json").read_text(encoding="utf-8"))


def test_the_checkpoint_writer_banks_the_record_in_a_sidecar_and_trial_meta(tmp_path: Path) -> None:
    shard_dir, buf, _ = _recorded_window(tmp_path)
    meta = _save(tmp_path, _trainer(tmp_path / "tb"), buf, tmp_path / "ck")
    record = json.loads((tmp_path / "ck" / SIDECAR_REPLAY_IDENTITY).read_text(encoding="utf-8"))
    assert record == replay_identity(buf)
    assert meta["replay_shards"] == 5
    assert meta["replay_rows"] == 50
    assert meta["replay_fingerprint"] == record["fingerprint"]
    _ok(shard_dir, record)


def _with_replay_record(ckpt_dir: Path, buf) -> None:
    record = replay_identity(buf)
    assert record is not None
    (ckpt_dir / SIDECAR_REPLAY_IDENTITY).write_text(json.dumps(record), encoding="utf-8")
    meta = json.loads((ckpt_dir / "trial_meta.json").read_text(encoding="utf-8"))
    meta["replay_fingerprint"] = record["fingerprint"]
    (ckpt_dir / "trial_meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_a_recorded_identity_reaches_the_restore_and_its_check(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    shard_dir, buf, _ = _recorded_window(tmp_path)
    _with_replay_record(ckpt_dir, buf)
    restore, _, _ = _resume(tmp_path, ckpt_dir)
    assert restore.replay_identity == replay_identity(buf)
    _write(buf, 10)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert (restore.replay_check, restore.replay_shards_newer) == ("verified", 1)
    delete_shard_path(iter_shard_paths(shard_dir)[2])
    with pytest.raises(IncompleteResumeCheckpointError, match="not window trimming"):
        _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)


def test_a_recorded_identity_whose_sidecar_is_gone_refuses(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    _, buf, _ = _recorded_window(tmp_path)
    _with_replay_record(ckpt_dir, buf)
    (ckpt_dir / SIDECAR_REPLAY_IDENTITY).unlink()
    _assert_refused(tmp_path, ckpt_dir, f"{SIDECAR_REPLAY_IDENTITY} (replay window identity) is missing")


def test_a_sidecar_that_disagrees_with_trial_meta_refuses(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    _, buf, _ = _recorded_window(tmp_path)
    _with_replay_record(ckpt_dir, buf)
    meta = json.loads((ckpt_dir / "trial_meta.json").read_text(encoding="utf-8"))
    meta["replay_fingerprint"] = "0" * 64
    (ckpt_dir / "trial_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _assert_refused(tmp_path, ckpt_dir, "does not match the replay fingerprint")


def test_an_older_checkpoint_without_a_record_resumes_with_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    restore, _, _ = _resume(tmp_path, ckpt_dir)
    assert restore.replay_identity is None
    _check_replay_identity(restore=restore, replay_shard_dir=tmp_path / "anything")
    assert restore.replay_check == "unrecorded"
    assert "records no replay window identity" in capsys.readouterr().out


def test_cross_trial_and_fresh_starts_are_not_checked(tmp_path: Path) -> None:
    for restore in (
        RestoreResult(startup_source="fresh"),
        RestoreResult(startup_source="checkpoint", cross_trial_restore=True),
    ):
        _check_replay_identity(restore=restore, replay_shard_dir=tmp_path / "x")
        assert restore.replay_check == "not_checked"


# --- torch RNG ----------------------------------------------------------------

def test_a_same_trial_resume_restores_torchs_generator(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    torch.set_rng_state(payload["torch_rng"]["torch_cpu"])
    expected = torch.rand(8)  # what the saved run would have drawn next
    torch.manual_seed(12345)  # this process's own seed
    _, _, target = _resume(tmp_path, ckpt_dir)
    assert torch.equal(torch.rand(8), expected)
    report = target.last_load_report
    assert report is not None
    assert report.torch_rng_recorded
    assert report.torch_rng_restored
    assert _resume_state_columns(RestoreResult(startup_source="checkpoint"), target)[
        "resume_torch_rng"] == "restored"


def test_trainer_load_alone_never_installs_the_saved_generator(tmp_path: Path) -> None:
    """A warm start (or a cross-trial clone) keeps its own seed."""
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    target = _trainer(tmp_path / "t2", seed=5)
    torch.manual_seed(777)
    expected = torch.rand(8)
    torch.manual_seed(777)
    target.load(ckpt_dir / "trainer.pt")
    assert torch.equal(torch.rand(8), expected)
    report = target.last_load_report
    assert report is not None
    assert report.torch_rng_recorded
    assert not report.torch_rng_restored


def test_a_recorded_generator_that_cannot_be_installed_refuses(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    payload["torch_rng"] = {"torch_cpu": torch.zeros(3, dtype=torch.uint8)}  # wrong size
    torch.save(payload, ckpt_dir / "trainer.pt")
    _assert_refused(tmp_path, ckpt_dir, "torch's generator states in trainer.pt could not be restored")


def test_recorded_cuda_states_without_cuda_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    payload["torch_rng"]["torch_cuda"] = [torch.zeros(16, dtype=torch.uint8)]
    torch.save(payload, ckpt_dir / "trainer.pt")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _assert_refused(tmp_path, ckpt_dir, "CUDA is not available")


def test_an_older_checkpoint_without_torch_rng_resumes_with_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    del payload["torch_rng"]
    torch.save(payload, ckpt_dir / "trainer.pt")
    restore, _, target = _resume(tmp_path, ckpt_dir)
    assert restore.startup_source == "checkpoint"
    assert "records no torch generator state" in capsys.readouterr().out
    assert _resume_state_columns(restore, target)["resume_torch_rng"] == "unrecorded"


def test_the_result_row_columns_are_stable() -> None:
    cols = _resume_state_columns(RestoreResult(), SimpleNamespace(last_load_report=None))
    assert cols == {
        "resume_replay_check": "not_checked", "resume_replay_shards_trimmed": 0,
        "resume_replay_shards_newer": 0, "resume_torch_rng": "not_checked",
    }
    verified = RestoreResult(
        startup_source="checkpoint", replay_check="verified",
        replay_shards_trimmed=3, replay_shards_newer=4,
    )
    cols = _resume_state_columns(verified, SimpleNamespace(last_load_report=None))
    assert (cols["resume_replay_check"], cols["resume_replay_shards_trimmed"],
            cols["resume_replay_shards_newer"]) == ("verified", 3, 4)


def test_the_report_dict_splices_the_resume_columns() -> None:
    import inspect

    from chess_anti_engine.tune import trainable_report

    assert "**_resume_state_columns(restore, trainer)" in inspect.getsource(
        trainable_report._build_report_dict,
    )


def test_the_replay_check_runs_before_the_buffer_opens() -> None:
    import inspect

    from chess_anti_engine.tune import trainable_init

    src = inspect.getsource(trainable_init._init_replay_buffers)
    assert src.index("_check_replay_identity(") < src.index("DiskReplayBuffer(")


# --- scheduler contents (Codex P2 on #1618, 4763571183) -----------------------
# Both schedulers the trainer builds accept a partial mapping silently:
# _SqrtReleaseLRScheduler falls back to constructor defaults and torch's
# CosineAnnealingWarmRestarts treats {} as a no-op update.

_SCHEDULERS = {"sqrt_release": "_SqrtReleaseLRScheduler", "cosine": "CosineAnnealingWarmRestarts"}


def _sched_trainer(log_dir: Path, schedule: str, *, seed: int = 0):
    from chess_anti_engine.train.trainer import Trainer
    from tests.test_resume_completeness import _Model

    torch.manual_seed(seed)
    return Trainer(
        _Model(), device="cpu", lr=3e-5, optimizer="aurora", matrix_optimizer_scope="mlp_out",
        use_amp=False, use_compile=False, aurora_cuda_graphs=False, aurora_polar_steps=1,
        aurora_polar_dtype="fp32", swa_start=-1, warmup_steps=0, lr_schedule=schedule,
        lr_T0=4, log_dir=log_dir, tb_log_interval=10**9, prefetch_batches=False,
    )


def _sched_checkpoint(tmp_path: Path, schedule: str) -> Path:
    from tests.test_resume_completeness import _PID_STATE, _SAVED_RNG, _train_a_little

    source = _sched_trainer(tmp_path / "source-tb", schedule)
    _train_a_little(source)
    for _ in range(6):  # move the schedule off its constructor state
        source._scheduler.step()
    ckpt_dir = tmp_path / "checkpoint_000007"
    ckpt_dir.mkdir()
    source.save(ckpt_dir / "trainer.pt")
    (ckpt_dir / "trial_meta.json").write_text(json.dumps({
        "owner_trial_id": _TRIAL, "optimizer": "aurora", "global_iter": 7, "current_window": 4,
    }), encoding="utf-8")
    (ckpt_dir / "rng_state.json").write_text(json.dumps(_SAVED_RNG), encoding="utf-8")
    (ckpt_dir / "pid_state.json").write_text(json.dumps(_PID_STATE), encoding="utf-8")
    return ckpt_dir


def _resume_sched(tmp_path: Path, ckpt_dir: Path, schedule: str):
    from chess_anti_engine.tune.trainable_init import _restore_checkpoint_or_salvage
    from tests.test_resume_completeness import _Ckpt

    target = _sched_trainer(tmp_path / "target-tb", schedule, seed=1)
    restore, _ = _restore_checkpoint_or_salvage(
        config={"optimizer": "aurora"}, trainer=target, device="cpu", trial_id=_TRIAL,
        trial_dir=tmp_path / _TRIAL, base_seed=1, active_seed=2,
        rng=np.random.default_rng(3), ckpt=_Ckpt(ckpt_dir),
    )
    return restore, target


def _edit_payload(ckpt_dir: Path, edit) -> dict:
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    edit(payload)
    torch.save(payload, ckpt_dir / "trainer.pt")
    return payload


@pytest.mark.parametrize("schedule", sorted(_SCHEDULERS))
def test_each_scheduler_restores_its_saved_state(tmp_path: Path, schedule: str) -> None:
    ckpt_dir = _sched_checkpoint(tmp_path, schedule)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    assert payload["scheduler_class"] == _SCHEDULERS[schedule]
    restore, target = _resume_sched(tmp_path, ckpt_dir, schedule)
    assert restore.startup_source == "checkpoint"
    assert target.last_load_report is not None
    assert target.last_load_report.scheduler_restored


@pytest.mark.parametrize("schedule", sorted(_SCHEDULERS))
def test_an_empty_scheduler_entry_refuses(tmp_path: Path, schedule: str) -> None:
    ckpt_dir = _sched_checkpoint(tmp_path, schedule)
    saved = _edit_payload(ckpt_dir, lambda p: p.update(scheduler_saved=p["scheduler"], scheduler={}))
    with pytest.raises(IncompleteResumeCheckpointError, match="the scheduler entry lacks") as info:
        _resume_sched(tmp_path, ckpt_dir, schedule)
    for key in saved["scheduler_saved"]:
        assert key in str(info.value)


@pytest.mark.parametrize(("schedule", "dropped"), [
    ("sqrt_release", "last_epoch"), ("cosine", "T_cur"), ("cosine", "T_i"),
])
def test_a_partial_scheduler_entry_refuses_naming_the_field(
    tmp_path: Path, schedule: str, dropped: str,
) -> None:
    ckpt_dir = _sched_checkpoint(tmp_path, schedule)
    _edit_payload(ckpt_dir, lambda p: p["scheduler"].pop(dropped))
    with pytest.raises(IncompleteResumeCheckpointError, match=rf"lacks \['{dropped}'\]"):
        _resume_sched(tmp_path, ckpt_dir, schedule)


def test_a_wrong_class_scheduler_entry_refuses(tmp_path: Path) -> None:
    # A cosine entry carries a superset of the sqrt-release fields; only the
    # recorded class tells them apart.
    ckpt_dir = _sched_checkpoint(tmp_path, "cosine")
    with pytest.raises(IncompleteResumeCheckpointError, match="scheduler is a CosineAnnealingWarmRestarts"):
        _resume_sched(tmp_path, ckpt_dir, "sqrt_release")


@pytest.mark.parametrize("schedule", sorted(_SCHEDULERS))
def test_an_older_checkpoint_with_a_complete_entry_is_unaffected(tmp_path: Path, schedule: str) -> None:
    ckpt_dir = _sched_checkpoint(tmp_path, schedule)
    _edit_payload(ckpt_dir, lambda p: p.pop("scheduler_class"))
    restore, target = _resume_sched(tmp_path, ckpt_dir, schedule)
    assert restore.startup_source == "checkpoint"
    assert target.last_load_report is not None
    assert target.last_load_report.scheduler_restored


def test_a_complete_entry_that_loads_to_different_state_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chess_anti_engine.train.trainer import _SqrtReleaseLRScheduler

    ckpt_dir = _sched_checkpoint(tmp_path, "sqrt_release")
    original = _SqrtReleaseLRScheduler.load_state_dict

    def lossy(self, state):  # a loader that drops the saved position
        original(self, {**state, "last_epoch": 0})

    monkeypatch.setattr(_SqrtReleaseLRScheduler, "load_state_dict", lossy)
    with pytest.raises(IncompleteResumeCheckpointError, match=r"differs from the saved one in \['last_epoch'\]"):
        _resume_sched(tmp_path, ckpt_dir, "sqrt_release")
