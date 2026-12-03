"""Fresh-start cleanup must keep the trial dirs the retained experiments use.

`_cleanup_old_tune_experiments` keeps the newest N `experiment_state-*.json`
files and deletes trial directories belonging to the rest. It used to pair the
two by filename timestamp: `glob(f"train_trial_*{ts}")`.

That pairing is wrong. A trial directory is named with the timestamp of the
experiment that CREATED it, but every resume writes a new state file under a
NEW timestamp. After a few restarts the kept state files share no timestamp
with any trial directory on disk, so the glob protected nothing -- `keep_last`
realized as zero however the YAML was set.

Live on 2026-07-25: 66 state files for 2 experiments, and the newest kept
file's `relative_logdir` named the very directory the glob would have deleted
-- the live trial, holding every checkpoint and all TensorBoard history since
07-11. It never fired only because the cleanup is guarded by `if not resume`.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from chess_anti_engine.tune.harness import (
    _cleanup_old_tune_experiments,
    _trial_dirs_referenced_by,
)


@pytest.mark.parametrize(
    ("keep_last", "resume", "corrupt_retained"),
    [
        (None, False, False), (0, False, False), (-1, False, False),
        (1, False, False), (2, False, False), (3, False, False),
        (1, True, False), (2, True, False), (2, False, True),
    ],
)
def test_fresh_start_reserves_room_for_the_new_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep_last: int | None,
    resume: bool, corrupt_retained: bool,
) -> None:
    """Exercise the real caller without starting Ray, servers or training."""
    import ray
    from ray import tune

    from chess_anti_engine.tune import harness

    tune_dir = tmp_path / "tune"
    tune_dir.mkdir()
    old_dir, previous_dir = _live_layout(tune_dir)
    if corrupt_retained:
        (tune_dir / "experiment_state-2026-07-25_12-12-34.json").write_text("{bad json")
    unrelated = tune_dir / "not-a-trial"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("unrelated")
    policy_log = tune_dir / "pbt_policy_4c17c_00000.txt"
    policy_log.write_text("old policy")
    monkeypatch.setattr(harness, "_patch_ray_artifact_sync_excludes", lambda: None)
    monkeypatch.setattr(harness, "_launch_distributed_server", lambda **_kw: None)
    monkeypatch.setattr(harness, "_maybe_launch_shared_broker", lambda **_kw: None)
    monkeypatch.setattr(harness, "_build_scheduler_and_param_space", lambda **_kw: ({}, None, None))
    monkeypatch.setattr(harness, "_make_checkpoint_eviction_idempotent", lambda: None)
    monkeypatch.setattr(harness, "_make_csv_logger_schema_safe", lambda: None)
    monkeypatch.setattr(harness, "_resolve_resume_param_space", lambda **_kw: {})
    monkeypatch.setattr(harness, "_hotpatch_scheduler_bounds", lambda **_kw: None)
    monkeypatch.setattr(ray, "init", lambda **_kw: None)
    monkeypatch.setattr(tune, "with_resources", lambda fn, _resources: fn)

    current_trial = "train_trial_new_00000_0_lr=0.1_2026-08-01_00-00-00"
    answer = SimpleNamespace(num_errors=0, errors=[])

    class FakeTuner:
        def __init__(self, *_args, **_kwargs):
            _write_state(tune_dir, "2026-08-01_00-00-00", trial_dirs=[current_trial])
            _make_trial_dir(tune_dir, current_trial)

        def fit(self):
            return answer

        @staticmethod
        def restore(*_args, **_kwargs):
            return SimpleNamespace(fit=lambda: answer)

    monkeypatch.setattr(tune, "Tuner", FakeTuner)

    if keep_last == 1 and not resume:
        # A fresh run cannot discard its only recovery artifacts at startup.
        before = {p.relative_to(tune_dir): p.read_bytes() for p in tune_dir.rglob("*") if p.is_file()}

        def unexpected_startup(**_kwargs):
            raise AssertionError("retention-one rejection must precede startup and pruning")

        monkeypatch.setattr(harness, "_launch_distributed_server", unexpected_startup)
        monkeypatch.setattr(harness, "_maybe_launch_shared_broker", unexpected_startup)
        monkeypatch.setattr(harness, "_cleanup_old_tune_experiments", unexpected_startup)
        monkeypatch.setattr(ray, "init", unexpected_startup)
        with pytest.raises(ValueError, match="tune_keep_last_experiments >= 2"):
            harness.run_tune(
                base_config={"tune_keep_last_experiments": keep_last},
                work_dir=tmp_path, num_samples=1, resume=resume,
                fresh_over_existing=not resume,  # the explicit opt-in (#1690)
            )
        after = {p.relative_to(tune_dir): p.read_bytes() for p in tune_dir.rglob("*") if p.is_file()}
        assert after == before
        assert old_dir.is_dir()
        assert previous_dir.is_dir()
        assert unrelated.is_dir()
        assert not (tune_dir / current_trial).exists()
        return

    result = harness.run_tune(
        base_config={} if keep_last is None else {"tune_keep_last_experiments": keep_last},
        work_dir=tmp_path, num_samples=1, resume=resume,
        fresh_over_existing=not resume,  # the explicit opt-in (#1690)
    )

    assert result is answer
    realized = 2 if keep_last is None else keep_last
    expected = 6 if resume else (realized if realized > 0 else 7)
    if corrupt_retained and not resume:
        # The unreadable newest state cannot show a checkpoint: it is kept
        # without using a slot, so the next (checkpoint-bearing) one stays too.
        expected += 1
    assert len(list(tune_dir.glob("experiment_state-*.json"))) == expected
    assert len(list(tune_dir.glob("basic-variant-state-*.json"))) == expected
    assert old_dir.exists() == (resume or realized <= 0 or corrupt_retained)
    assert previous_dir.exists() == (resume or realized != 1)
    assert policy_log.exists() == (resume or realized != 1)
    assert (tune_dir / current_trial / "checkpoint_000250" / "trainer.pt").exists() == (not resume)
    assert (unrelated / "keep.txt").read_text() == "unrelated"


def _write_state(tune_dir: Path, ts: str, *, trial_dirs: list[str]) -> Path:
    """An experiment-state file shaped like Ray's, with the fields we read."""
    payload = {
        "trial_data": [
            [
                json.dumps(
                    {
                        "stub": False,
                        "trainable_name": "train_trial",
                        "trial_id": name.split("_")[2],
                        "relative_logdir": name,
                        "storage": {"_type": "CLOUDPICKLE_FALLBACK", "value": "8005"},
                    }
                ),
                json.dumps({"start_time": 0.0}),
            ]
            for name in trial_dirs
        ],
        "runner_data": {},
        "stats": {},
    }
    path = tune_dir / f"experiment_state-{ts}.json"
    path.write_text(json.dumps(payload))
    (tune_dir / f"basic-variant-state-{ts}.json").write_text("{}")
    return path


def _make_trial_dir(tune_dir: Path, name: str) -> Path:
    d = tune_dir / name
    (d / "checkpoint_000250").mkdir(parents=True)
    (d / "checkpoint_000250" / "trainer.pt").write_bytes(b"irreplaceable")
    return d


LIVE_TRIAL = "train_trial_4c17c_00000_0_lr=0.0003_2026-07-11_13-16-47"
OLD_TRIAL = "train_trial_9827e_00000_0_lr=0.0003_2026-07-11_12-50-16"


def _live_layout(tune_dir: Path) -> tuple[Path, Path]:
    """The 2026-07-25 shape: two experiments, many resumes each."""
    _write_state(tune_dir, "2026-07-11_12-50-16", trial_dirs=[OLD_TRIAL])
    _write_state(tune_dir, "2026-07-11_13-16-47", trial_dirs=[LIVE_TRIAL])
    for ts in ("2026-07-12_03-38-20", "2026-07-19_13-38-40", "2026-07-24_22-52-27"):
        _write_state(tune_dir, ts, trial_dirs=[LIVE_TRIAL])
    _write_state(tune_dir, "2026-07-25_12-12-34", trial_dirs=[LIVE_TRIAL])
    return _make_trial_dir(tune_dir, OLD_TRIAL), _make_trial_dir(tune_dir, LIVE_TRIAL)


def test_the_kept_experiments_trial_dir_survives_a_timestamp_it_does_not_share(
    tmp_path: Path,
) -> None:
    """The regression. Kept states are dated 07-24/07-25; the dir they point at
    is dated 07-11, and it must not be deleted for that."""
    old_dir, live_dir = _live_layout(tmp_path)

    _cleanup_old_tune_experiments(tune_dir=tmp_path, keep_last=2)

    assert (live_dir / "checkpoint_000250" / "trainer.pt").exists(), (
        "deleted the trial dir that the newest retained state file names"
    )
    assert not old_dir.exists(), "the genuinely unreferenced experiment should go"


def test_old_state_files_are_pruned_and_the_kept_ones_are_not(tmp_path: Path) -> None:
    _live_layout(tmp_path)

    _cleanup_old_tune_experiments(tune_dir=tmp_path, keep_last=2)

    remaining = sorted(p.name for p in tmp_path.glob("experiment_state-*.json"))
    assert remaining == [
        "experiment_state-2026-07-24_22-52-27.json",
        "experiment_state-2026-07-25_12-12-34.json",
    ]
    assert sorted(p.name for p in tmp_path.glob("basic-variant-state-*.json")) == [
        "basic-variant-state-2026-07-24_22-52-27.json",
        "basic-variant-state-2026-07-25_12-12-34.json",
    ]


def test_an_orphan_trial_dir_with_no_referencing_state_is_deleted(
    tmp_path: Path,
) -> None:
    """Cleanup still has to reclaim disk, not just protect things: an
    unreferenced trial dir without a checkpoint goes."""
    _live_layout(tmp_path)
    orphan = tmp_path / "train_trial_dead0_00000_0_lr=0.1_2026-06-01_00-00-00"
    orphan.mkdir()
    (orphan / "error.txt").write_text("boom")

    _cleanup_old_tune_experiments(tune_dir=tmp_path, keep_last=2)

    assert not orphan.exists()


def test_an_orphan_trial_dir_holding_a_checkpoint_is_kept_with_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """No readable state file names it, so nothing accounts for deleting it."""
    _live_layout(tmp_path)
    orphan = _make_trial_dir(tmp_path, "train_trial_dead0_00000_0_lr=0.1_2026-06-01_00-00-00")

    _cleanup_old_tune_experiments(tune_dir=tmp_path, keep_last=2)

    assert (orphan / "checkpoint_000250" / "trainer.pt").exists()
    out = capsys.readouterr().out
    assert f"WARNING: keeping unreferenced trial dir {orphan}" in out
    assert "rm -rf" in out


def test_an_unreadable_kept_state_file_protects_every_trial_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fail safe. Not knowing what a retained experiment uses must mean "keep
    everything", never "keep nothing" -- the downside is disk, the other way is
    months of training."""
    old_dir, live_dir = _live_layout(tmp_path)
    (tmp_path / "experiment_state-2026-07-25_12-12-34.json").write_text("{tru ncated")

    _cleanup_old_tune_experiments(tune_dir=tmp_path, keep_last=2)

    assert live_dir.exists()
    assert old_dir.exists()
    assert "Keeping every trial dir" in capsys.readouterr().out


def test_a_corrupt_kept_state_file_still_lets_the_old_state_files_go(
    tmp_path: Path,
) -> None:
    """The fail-safe covers trial dirs only; state files are small and stale.

    An unreadable state file cannot show a checkpoint, so it is retained
    without using a slot: the two newest readable, checkpoint-bearing files
    are kept beside it and the three older ones still go.
    """
    _live_layout(tmp_path)
    (tmp_path / "experiment_state-2026-07-25_12-12-34.json").write_text("{tru ncated")

    _cleanup_old_tune_experiments(tune_dir=tmp_path, keep_last=2)

    assert sorted(p.name for p in tmp_path.glob("experiment_state-*.json")) == [
        "experiment_state-2026-07-19_13-38-40.json",
        "experiment_state-2026-07-24_22-52-27.json",
        "experiment_state-2026-07-25_12-12-34.json",
    ]


def test_nothing_happens_when_there_is_nothing_to_prune(tmp_path: Path) -> None:
    _write_state(tmp_path, "2026-07-25_12-12-34", trial_dirs=[LIVE_TRIAL])
    live_dir = _make_trial_dir(tmp_path, LIVE_TRIAL)

    _cleanup_old_tune_experiments(tune_dir=tmp_path, keep_last=2)

    assert live_dir.exists()
    assert len(list(tmp_path.glob("experiment_state-*.json"))) == 1


def test_keep_last_zero_disables_cleanup_entirely(tmp_path: Path) -> None:
    """0 means "no pruning", not "keep nothing"."""
    old_dir, live_dir = _live_layout(tmp_path)

    _cleanup_old_tune_experiments(tune_dir=tmp_path, keep_last=0)

    assert old_dir.exists()
    assert live_dir.exists()
    assert len(list(tmp_path.glob("experiment_state-*.json"))) == 6


def test_a_missing_tune_dir_is_not_an_error(tmp_path: Path) -> None:
    _cleanup_old_tune_experiments(tune_dir=tmp_path / "nope", keep_last=2)
    assert not (tmp_path / "nope").exists()


def test_a_state_file_naming_several_trials_protects_all_of_them(
    tmp_path: Path,
) -> None:
    """PB2 runs many trials per experiment; one reference must not shadow the rest."""
    names = [f"train_trial_p{i}_00000_0_lr=0.1_2026-07-01_00-00-00" for i in range(3)]
    _write_state(tmp_path, "2026-07-01_00-00-00", trial_dirs=names)
    _write_state(tmp_path, "2026-07-02_00-00-00", trial_dirs=names)
    _write_state(tmp_path, "2026-07-03_00-00-00", trial_dirs=names)
    dirs = [_make_trial_dir(tmp_path, n) for n in names]

    _cleanup_old_tune_experiments(tune_dir=tmp_path, keep_last=2)

    assert all(d.exists() for d in dirs)


def test_a_live_trials_pb2_policy_log_is_not_deleted(tmp_path: Path) -> None:
    """`split("_", 2)[1]` on `train_trial_4c17c_00000_...` is the literal
    "trial", so the old live-set could never match and every policy log was
    deleted on each fresh start -- the exact inverse of the intent."""
    _live_layout(tmp_path)
    live_log = tmp_path / "pbt_policy_4c17c_00000.txt"
    live_log.write_text("exploit history worth keeping")
    dead_log = tmp_path / "pbt_policy_9827e_00000.txt"
    dead_log.write_text("belongs to the deleted trial")

    _cleanup_old_tune_experiments(tune_dir=tmp_path, keep_last=2)

    assert live_log.exists(), "deleted the surviving trial's own policy log"
    assert not dead_log.exists()


def test_a_policy_log_is_matched_on_the_whole_trial_id(tmp_path: Path) -> None:
    """`4c17c_00000` and `4c17c_00001` share a prefix but are different trials."""
    _live_layout(tmp_path)
    sibling = tmp_path / "pbt_policy_4c17c_00001.txt"
    sibling.write_text("a different trial that happens to share a prefix")

    _cleanup_old_tune_experiments(tune_dir=tmp_path, keep_last=2)

    assert not sibling.exists(), "prefix-matching would have spared this"


def test_relative_logdir_is_what_ray_actually_serialises() -> None:
    """Pins the field the fix reads.

    The fakes above would keep passing against a Ray that named the field
    something else, at which point the parse returns None, the fail-safe fires,
    and cleanup would quietly stop reclaiming disk forever.
    """
    import inspect

    from ray.tune.experiment.trial import Trial

    assert "relative_logdir" in inspect.getsource(Trial)
    src = inspect.getsource(Trial.get_json_state)
    assert "self.__getstate__()" in src, (
        "trial state is no longer a plain __getstate__ dump; re-check the field"
    )


def test_unparseable_state_returns_none_rather_than_an_empty_set(
    tmp_path: Path,
) -> None:
    """The distinction the fail-safe rests on: None ("unknown") is not set()
    ("references nothing")."""
    bad = tmp_path / "experiment_state-2026-07-25_12-12-34.json"
    bad.write_text("not json at all")
    assert _trial_dirs_referenced_by(bad) is None

    empty = tmp_path / "experiment_state-2026-07-25_12-12-35.json"
    empty.write_text(json.dumps({"trial_data": []}))
    assert _trial_dirs_referenced_by(empty) == set()
