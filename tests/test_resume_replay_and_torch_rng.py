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
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
    assert not check.no_overlap  # two recorded shards survive intact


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


def test_oldest_shards_trimmed_without_newer_data_are_normal(tmp_path: Path) -> None:
    """A lowered window trims oldest-first with no new data arriving."""
    shard_dir, _, record = _recorded_window(tmp_path)
    for path in iter_shard_paths(shard_dir)[:3]:
        delete_shard_path(path)
    check = _ok(shard_dir, record)
    assert (check.trimmed, check.newer, check.rows_now) == (3, 0, 20)


def test_an_emptied_replay_directory_refuses(tmp_path: Path) -> None:
    shard_dir, _, record = _recorded_window(tmp_path)
    for path in iter_shard_paths(shard_dir):
        delete_shard_path(path)
    _refused(shard_dir, record, "none of the 5 recorded replay shards remains")


# --- the reviewer's scenarios (#1653 review): window reduction, crashed trim ---

def test_s3_window_lowered_mid_run_then_death_before_the_next_checkpoint(tmp_path: Path) -> None:
    shard_dir, buf, record = _recorded_window(tmp_path, shards=10, capacity=100)
    buf.capacity = 50  # replay_window_max lowered in the live yaml
    buf.enforce_window()  # trainable_phases calls this after a capacity change
    assert len(iter_shard_paths(shard_dir)) == 5
    check = _ok(shard_dir, record)
    assert (check.trimmed, check.newer, check.rows_now) == (5, 0, 50)


def test_s8_restart_opens_at_the_lower_window_and_dies_before_its_first_checkpoint(
    tmp_path: Path,
) -> None:
    shard_dir, buf, record = _recorded_window(tmp_path, shards=10, capacity=100)
    buf.close()
    resumed = _buffer(shard_dir, capacity=60)  # resume #1: the open trims to 60
    resumed.close()  # ...and dies
    check = _ok(shard_dir, record)  # resume #2
    assert (check.trimmed, check.newer) == (4, 0)


def test_s8b_same_but_resume_one_ingested_before_dying(tmp_path: Path) -> None:
    shard_dir, buf, record = _recorded_window(tmp_path, shards=10, capacity=100)
    buf.close()
    resumed = _buffer(shard_dir, capacity=60)
    _write(resumed, 10)
    _write(resumed, 10)
    resumed.close()
    check = _ok(shard_dir, record)
    assert (check.trimmed, check.newer, check.rows_now) == (6, 2, 60)


def _half_delete(shard: Path) -> None:
    """What a kill during shutil.rmtree leaves: some of the shard's files gone,
    so its seal (here its ``.zgroup``) no longer reads and it counts 0 rows."""
    files = sorted(p for p in shard.rglob("*") if p.is_file())
    for victim in files[: max(1, len(files) // 2)]:
        victim.unlink()


def test_s4_a_crash_mid_trim_leaves_a_short_oldest_survivor_that_is_accepted(tmp_path: Path) -> None:
    from chess_anti_engine.replay.shard import shard_positions

    shard_dir, buf, record = _recorded_window(tmp_path, capacity=50)
    _write(buf, 10)  # the trim that follows deletes shard 0 ...
    oldest_alive = iter_shard_paths(shard_dir)[0]
    _half_delete(oldest_alive)  # ... and the kill lands inside the next rmtree
    assert shard_positions(oldest_alive) == 0
    check = _ok(shard_dir, record)
    assert check.half_deleted == oldest_alive.name
    assert check.rows_now == 40  # the short shard does not count


def test_a_short_shard_that_is_not_the_oldest_survivor_still_refuses(tmp_path: Path) -> None:
    shard_dir, _, record = _recorded_window(tmp_path)
    _half_delete(iter_shard_paths(shard_dir)[2])
    _refused(shard_dir, record, "changed row count")


def _tree(shard_dir: Path) -> dict[str, str]:
    """Every entry under ``shard_dir`` with its kind and content digest (links
    by target), so "nothing changed" covers bytes, not only names."""
    import hashlib
    import os

    out: dict[str, str] = {}
    for root, dirs, files in os.walk(shard_dir):
        for name in dirs + files:
            path = Path(root) / name
            key = str(path.relative_to(shard_dir))
            if path.is_symlink():
                out[key] = "link:" + os.readlink(path)
            elif path.is_dir():
                out[key] = "dir"
            else:
                out[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def test_an_accepted_half_deleted_oldest_shard_is_left_and_the_buffer_opens_it_at_zero_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    victim = iter_shard_paths(shard_dir)[0]
    _half_delete(victim)
    before = _tree(shard_dir)
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == "verified"
    assert restore.replay_shards_trimmed == 0  # nothing is gone: the shard is still there
    assert _tree(shard_dir) == before  # the check deleted and changed nothing
    assert "never deletes" in capsys.readouterr().out
    reopened = _buffer(shard_dir)
    inventory = dict(reopened.shard_inventory())
    assert inventory.get(victim.name, 0) == 0  # tracked at 0 rows, never loaded
    assert {n: r for n, r in inventory.items() if n != victim.name} == dict(record["shards"][1:])
    assert len(reopened) == 40
    assert len(reopened.sample_batch_arrays(8, wdl_balance=False)["x"]) == 8


def test_the_resume_check_path_calls_no_deletion() -> None:
    """The check and what it calls delete nothing, by construction.

    Covered by this AST scan: the whole of ``replay_identity.py``, the body of
    ``_check_replay_identity``, and the shard readers they call
    (``shard_positions`` and ``shard_positions_strict``, which holds its read,
    ``iter_shard_paths``, ``shard_index``, ``sealed_row_count``). A deleting
    call hidden deeper (a library the readers use) would pass this scan; the
    behavioural pins for that are the
    tree-equality tests (``_tree`` before == after) on every accepting and
    refusing path.
    """
    import ast
    import inspect
    import textwrap

    import chess_anti_engine.replay.directory_seal as seal
    import chess_anti_engine.replay.shard as shard
    import chess_anti_engine.tune.replay_identity as ri
    import chess_anti_engine.tune.trainable_init as ti

    deleting = {
        "unlink", "rmtree", "remove", "rmdir", "removedirs", "delete_shard_path",
        "rename", "replace", "truncate", "chmod",
    }
    sources = [inspect.getsource(ri)] + [
        textwrap.dedent(inspect.getsource(fn)) for fn in (
            ti._check_replay_identity, shard.shard_positions, shard.shard_positions_strict,
            shard.iter_shard_paths, shard.shard_index, seal.sealed_row_count,
        )
    ]
    for src in sources:
        called = {
            node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            for node in ast.walk(ast.parse(src)) if isinstance(node, ast.Call)
        }
        assert not called & deleting, called & deleting
    assert "delete_shard_path" not in vars(ti)


def _half_deleted_on_path(tmp_path: Path, path: str, monkeypatch: pytest.MonkeyPatch):
    """A directory whose oldest recorded shard is half-deleted, set up so the
    check accepts it on ``path``: plain verified, acknowledged, or no overlap."""
    from chess_anti_engine.tune.replay_identity import directory_fingerprint
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, buf, record = _recorded_window(tmp_path)
    if path == "verified_no_overlap":
        _write(buf, 10)
        _write(buf, 10)
    buf.close()
    paths = iter_shard_paths(shard_dir)
    if path == "verified_no_overlap":
        for p in paths[:4]:
            delete_shard_path(p)
        victim = paths[4]
    else:
        victim = paths[0]
    _half_delete(victim)
    if path == "accepted":
        delete_shard_path(paths[2])  # a hole, refused, then acknowledged
        monkeypatch.setenv(RESUME_ACCEPT_REPLAY_ENV, directory_fingerprint(shard_dir))
    return shard_dir, record, victim


@pytest.mark.parametrize("path", ["verified", "accepted", "verified_no_overlap"])
def test_a_half_deleted_shard_left_in_place_is_recorded_on_every_accepting_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str,
) -> None:
    # #1671 review: an accepted half-deleted shard was only a log line; the
    # stored result said plain `verified` with trimmed=0.
    shard_dir, record, victim = _half_deleted_on_path(tmp_path, path, monkeypatch)
    before = _tree(shard_dir)
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == path
    assert _tree(shard_dir) == before
    assert restore.replay_short_shards == (victim.name,)
    cols = _resume_state_columns(restore, SimpleNamespace(last_load_report=None))
    assert cols["resume_replay_short_shards"] == victim.name
    meta = _save(tmp_path, _trainer(tmp_path / "tb"), SimpleNamespace(flush=lambda: None),
                 tmp_path / "ck", restore=restore)
    assert meta["resume_replay_short_shards"] == [victim.name]


def test_an_intact_directory_records_no_short_shard(tmp_path: Path) -> None:
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_short_shards == ()
    meta = _save(tmp_path, _trainer(tmp_path / "tb"), SimpleNamespace(flush=lambda: None),
                 tmp_path / "ck", restore=restore)
    assert "resume_replay_short_shards" not in meta


def _refused_untouched(shard_dir: Path, record: dict, needle: str) -> None:
    before = _tree(shard_dir)
    with pytest.raises(IncompleteResumeCheckpointError, match=needle):
        _check_replay_identity(
            restore=RestoreResult(startup_source="checkpoint", replay_identity=record),
            replay_shard_dir=shard_dir,
        )
    assert _tree(shard_dir) == before


@pytest.mark.skipif(hasattr(__import__("os"), "geteuid") and __import__("os").geteuid() == 0,
                    reason="root reads through chmod 000")
def test_an_intact_but_unreadable_oldest_shard_refuses_and_is_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # #1664 review P3: main rmtree'd an intact oldest shard whose `x/` was
    # chmod 000 and reported `verified`.
    from chess_anti_engine.replay.shard import shard_positions
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    oldest = iter_shard_paths(shard_dir)[0]
    before = _tree(shard_dir)
    (oldest / "x").chmod(0)
    try:
        assert shard_positions(oldest) == 0
        with pytest.raises(IncompleteResumeCheckpointError, match="no file provably missing"):
            _check_replay_identity(
                restore=RestoreResult(startup_source="checkpoint", replay_identity=record),
                replay_shard_dir=shard_dir,
            )
    finally:
        (oldest / "x").chmod(0o755)
    assert _tree(shard_dir) == before


def test_an_oldest_shard_whose_stats_fail_refuses_and_is_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The injected-error twin of the chmod test (it also runs as root)."""
    import os

    import chess_anti_engine.tune.replay_identity as replay_identity_mod
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    oldest = iter_shard_paths(shard_dir)[0]
    real_read, real_lstat = replay_identity_mod.shard_positions, os.lstat

    def lstat(path, *args, **kwargs):
        if str(path).startswith(str(oldest / "x")):
            raise PermissionError(13, "Permission denied", str(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(
        replay_identity_mod, "shard_positions",
        lambda path: 0 if Path(path).name == oldest.name else real_read(path),
    )
    monkeypatch.setattr(replay_identity_mod.os, "lstat", lstat)
    _refused_untouched(shard_dir, record, "no file provably missing")


def test_a_dangling_oldest_link_refuses_and_the_link_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # #1664 review P8: main unlinked a dangling oldest link.
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    oldest = iter_shard_paths(shard_dir)[0]
    delete_shard_path(oldest)
    oldest.symlink_to(tmp_path / "pool" / oldest.name)  # a pool that is not there
    _refused_untouched(shard_dir, record, "targets do not exist")
    assert oldest.is_symlink()


def _lone_short_survivor(tmp_path: Path):
    """Every recorded shard but the newest gone, and that one damaged (short)."""
    from chess_anti_engine.replay.shard import shard_positions

    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    paths = iter_shard_paths(shard_dir)
    for path in paths[:-1]:
        delete_shard_path(path)
    _half_delete(paths[-1])
    assert shard_positions(paths[-1]) == 0
    return shard_dir, record, paths[-1]


def test_a4_a_short_lone_survivor_with_nothing_newer_refuses_and_deletes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # #1653 review round 2, A4: accepting a short sole survivor (then deleting
    # it) emptied the directory and reported the resume `verified`.
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, record, last = _lone_short_survivor(tmp_path)
    _refused(shard_dir, record, "would resume on an empty window")
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    with pytest.raises(IncompleteResumeCheckpointError, match="would resume on an empty window"):
        _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert last.exists()
    assert restore.replay_check == "not_checked"


def test_a_short_lone_survivor_beside_only_an_empty_newer_shard_refuses(tmp_path: Path) -> None:
    # A newer shard with no rows (a crash right after its directory was made)
    # does not make accepting the short survivor safe.
    from chess_anti_engine.replay.shard import shard_index, shard_positions

    shard_dir, record, last = _lone_short_survivor(tmp_path)
    empty_newer = local_shard_path(shard_dir, shard_index(last) + 1)
    empty_newer.mkdir()
    assert shard_positions(empty_newer) == 0
    _refused(shard_dir, record, "would resume on an empty window")


# --- #1653 review round 3: rows not shards, no overlap, finish-off evidence ----

def test_every_recorded_shard_gone_beside_only_an_empty_newer_shard_refuses(tmp_path: Path) -> None:
    # MINOR 1: the emptied-directory refusal counted newer shards, not their
    # rows, so a stray 0-row newer shard passed with nothing left to train on.
    from chess_anti_engine.replay.shard import shard_index, shard_positions

    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    paths = iter_shard_paths(shard_dir)
    for path in paths:
        delete_shard_path(path)
    empty_newer = local_shard_path(shard_dir, shard_index(paths[-1]) + 1)
    empty_newer.mkdir()
    assert shard_positions(empty_newer) == 0
    _refused(shard_dir, record, "no newer shard holds rows (1 newer shard(s) read 0 rows)")


def test_a_full_rollover_since_the_checkpoint_passes_as_no_overlap_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # MINOR 2: with no recorded shard left, only index order ties the newer
    # shards to the record, so that pass is reported apart from `verified`.
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, buf, record = _recorded_window(tmp_path, capacity=50)
    for _ in range(5):
        _write(buf, 10)  # the real window trims every recorded shard
    buf.close()
    recorded = {n for n, _ in record["shards"]}
    assert not recorded & {p.name for p in iter_shard_paths(shard_dir)}
    check = _ok(shard_dir, record)
    assert (check.trimmed, check.newer, check.rows_now, check.no_overlap) == (5, 5, 50, True)
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == "verified_no_overlap"
    assert "pass on index order alone" in capsys.readouterr().out
    assert _resume_state_columns(restore, SimpleNamespace(last_load_report=None))[
        "resume_replay_check"] == "verified_no_overlap"


def test_a_directory_whose_shards_all_sit_above_the_record_is_not_reported_verified(
    tmp_path: Path,
) -> None:
    # The reviewer's probe: another trial's directory with higher indices.
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    for path in iter_shard_paths(shard_dir):
        delete_shard_path(path)
    for index in range(100, 105):
        save_local_shard_arrays(local_shard_path(shard_dir, index), arrs=_arrays(10))
    assert _ok(shard_dir, record).no_overlap


def test_an_oldest_survivor_reading_fewer_but_some_rows_refuses_and_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # MINOR 3: a killed rmtree leaves the shard reading 0 rows (its seal no
    # longer reads), never a smaller nonzero count. A smaller valid shard at
    # the oldest position is a replacement: refused as anywhere else, and the
    # resume deletes nothing.
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    oldest = iter_shard_paths(shard_dir)[0]
    delete_shard_path(oldest)
    save_local_shard_arrays(oldest, arrs=_arrays(7))
    check, problems = verify_replay_identity(shard_dir, record)
    assert check.half_deleted is None
    assert any("changed row count" in p for p in problems), problems
    with pytest.raises(IncompleteResumeCheckpointError, match="changed row count"):
        _check_replay_identity(
            restore=RestoreResult(startup_source="checkpoint", replay_identity=record),
            replay_shard_dir=shard_dir,
        )
    assert oldest.exists()


def _links_into_a_pool(tmp_path: Path, link_at: tuple[int, ...]):
    """Five recorded shards of 10 rows; those at ``link_at`` are links into one
    pool directory (salvage seeding links the old end of a new window into a
    salvage pool; a PBT exploit links into the donor's live window). Returns
    the replay directory, the record, the pool and ``{link: target}``."""
    from chess_anti_engine.replay.shard import copy_or_link_shard

    pool = tmp_path / "pool"
    shard_dir = tmp_path / "replay_shards"
    links: dict[Path, Path] = {}
    for index in range(5):
        dst = local_shard_path(shard_dir, index)
        if index in link_at:
            target = local_shard_path(pool, index)
            save_local_shard_arrays(target, arrs=_arrays(10))
            link = copy_or_link_shard(target, dst)
            assert link.is_symlink()
            links[link] = target
        else:
            save_local_shard_arrays(dst, arrs=_arrays(10))
    buf = _buffer(shard_dir)
    record = replay_identity(buf)
    buf.close()
    assert record is not None
    assert all([link.name, 10] in record["shards"] for link in links)
    return shard_dir, record, pool, links


def _linked_window(tmp_path: Path, link_at: int):
    """One link, at ``link_at``: the replay directory, the record, the link's
    target and the link."""
    shard_dir, record, _, links = _links_into_a_pool(tmp_path, (link_at,))
    assert len(links) == 1
    link, target = next(iter(links.items()))
    return shard_dir, record, target, link


def test_a_linked_oldest_survivor_reading_no_rows_is_not_an_unfinished_trim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A link reading 0 rows was not left by this trial's trim, which unlinks
    # a link atomically (`delete_shard_path`). Its target belongs to its owner
    # -- a salvage pool, or a PBT exploit donor's live window, whose own trim
    # deletes it -- which may be deleting it, or it is damaged: calling it an
    # unfinished trim is not this trial's call. It refuses, and the link stays.
    from chess_anti_engine.replay.shard import shard_positions
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, record, pool_shard, link = _linked_window(tmp_path, 0)
    _half_delete(pool_shard)
    assert shard_positions(link) == 0
    check, problems = verify_replay_identity(shard_dir, record)
    assert check.half_deleted is None
    assert any("changed row count" in p for p in problems), problems
    with pytest.raises(IncompleteResumeCheckpointError, match="changed row count"):
        _check_replay_identity(
            restore=RestoreResult(startup_source="checkpoint", replay_identity=record),
            replay_shard_dir=shard_dir,
        )
    assert link.is_symlink()


# --- #1664 review: no removal without overlap, file evidence, dangling links ---
# (round 2: a dangling recorded link refuses, naming its target; never unlinked)

def test_a_half_deleted_shard_is_kept_when_no_recorded_shard_survives_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # MINOR 1: with no recorded shard intact, nothing but index order ties the
    # directory to the record (verified_no_overlap), so the resume must not
    # delete anything on the record's word.
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, buf, record = _recorded_window(tmp_path)
    _write(buf, 10)
    _write(buf, 10)
    buf.close()
    paths = iter_shard_paths(shard_dir)
    for path in paths[:4]:
        delete_shard_path(path)
    victim = paths[4]  # the newest recorded shard, left half-deleted
    _half_delete(victim)
    check = _ok(shard_dir, record)
    assert (check.half_deleted, check.no_overlap, check.newer) == (victim.name, True, 2)
    before = _listing(shard_dir)
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == "verified_no_overlap"
    assert victim.exists()
    assert _listing(shard_dir) == before
    assert restore.replay_shards_trimmed == 4  # the half-deleted shard is still there
    out = capsys.readouterr().out
    assert "reads 0 of its 10 recorded rows" in out
    assert "the resume check never deletes, so it is left as it is" in out


def test_an_oldest_survivor_reading_no_rows_with_all_its_files_present_refuses_and_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # MINOR 2: `shard_positions` reads 0 on any error (EIO, EACCES, EMFILE). A
    # real directory reading 0 is accepted as a trim only when a stat shows some of
    # its files gone; with every file present it refuses and is kept.
    import chess_anti_engine.tune.replay_identity as replay_identity_mod
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    oldest = iter_shard_paths(shard_dir)[0]
    real_read = replay_identity_mod.shard_positions
    monkeypatch.setattr(
        replay_identity_mod, "shard_positions",
        lambda path: 0 if Path(path).name == oldest.name else real_read(path),
    )
    check, problems = verify_replay_identity(shard_dir, record)
    assert check.half_deleted is None
    assert any("no file provably missing" in p for p in problems), problems
    before = _listing(shard_dir)
    with pytest.raises(IncompleteResumeCheckpointError, match="no file provably missing"):
        _check_replay_identity(
            restore=RestoreResult(startup_source="checkpoint", replay_identity=record),
            replay_shard_dir=shard_dir,
        )
    assert _listing(shard_dir) == before


def _a_chunk_of(shard: Path, array: str) -> Path:
    return next(p for p in sorted((shard / array).rglob("*")) if p.is_file() and not p.name.startswith("."))


@pytest.mark.parametrize("lost", [".zgroup", "SEAL", "x/.zarray", "wdl_target chunk"])
def test_a_trim_killed_after_removing_any_one_required_file_is_accepted_as_one(
    tmp_path: Path, lost: str,
) -> None:
    # MINOR 2: the stat evidence covers each way one lost file zeroes the read:
    # the group, the seal file (its attributes still bind it), a required
    # array's metadata, and a sealed chunk.
    from chess_anti_engine.replay.directory_seal import SEAL_FILENAME
    from chess_anti_engine.replay.shard import shard_positions
    from chess_anti_engine.tune.replay_identity import _files_gone

    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    oldest = iter_shard_paths(shard_dir)[0]
    victim = {
        "SEAL": oldest / SEAL_FILENAME,
        "wdl_target chunk": _a_chunk_of(oldest, "wdl_target"),
    }.get(lost, oldest / lost)
    victim.unlink()
    assert shard_positions(oldest) == 0
    assert _files_gone(oldest)
    assert _ok(shard_dir, record).half_deleted == oldest.name


def test_a_partly_removed_priority_array_is_not_evidence_of_a_trim(tmp_path: Path) -> None:
    # `priority` may be stripped legitimately, so its files prove nothing: a
    # shard reading 0 only because `priority/` is partly gone refuses (kept).
    from chess_anti_engine.replay.shard import shard_positions
    from chess_anti_engine.tune.replay_identity import _files_gone

    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    oldest = iter_shard_paths(shard_dir)[0]
    (oldest / "priority" / ".zarray").unlink()
    assert shard_positions(oldest) == 0
    assert not _files_gone(oldest)
    _refused(shard_dir, record, "no file provably missing")


def test_a_zero_read_whose_stats_fail_is_not_reported_as_having_all_its_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # #1664 review round 2, NIT 1: a stat that fails with anything but ENOENT
    # proves nothing either way, so the shard is kept and the refusal says only
    # what was established -- no file is provably missing -- not that none is.
    import os

    from chess_anti_engine.replay.shard import shard_positions
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    oldest = iter_shard_paths(shard_dir)[0]
    (oldest / ".zgroup").unlink()  # really gone, but no stat inside can tell
    assert shard_positions(oldest) == 0
    before = _listing(shard_dir)
    inside = f"{oldest}{os.sep}"
    real_lstat = os.lstat

    def lstat(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> os.stat_result:
        if os.fspath(path).startswith(inside):
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real_lstat(path, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "lstat", lstat)
        check, problems = verify_replay_identity(shard_dir, record)
        with pytest.raises(IncompleteResumeCheckpointError, match="no file provably missing"):
            _check_replay_identity(
                restore=RestoreResult(startup_source="checkpoint", replay_identity=record),
                replay_shard_dir=shard_dir,
            )
    assert check.half_deleted is None
    assert any("no file provably missing" in p for p in problems), problems
    assert not any("none of its files missing" in p for p in problems), problems
    assert _listing(shard_dir) == before


def test_a_trim_killed_after_removing_only_priority_reads_the_full_count(tmp_path: Path) -> None:
    # NIT 2: the second full-count crash ordering. `priority` is
    # window-optional, so the shard's rows stay readable and it passes intact.
    import shutil

    from chess_anti_engine.replay.shard import shard_positions

    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    oldest = iter_shard_paths(shard_dir)[0]
    shutil.rmtree(oldest / "priority")
    assert shard_positions(oldest) == 10
    check = _ok(shard_dir, record)
    assert (check.half_deleted, check.trimmed, check.rows_now) == (None, 0, 50)


def _names_the_link(link: Path, target: Path) -> str:
    """How a refusal names a link: its raw text and the path it resolves to
    (#1664 review round 3, NIT 2: not a lexical join of the two)."""
    return f"{link.name} -> {os.readlink(link)} (resolves to {os.path.realpath(target)})"


def _refuses_naming_the_targets(shard_dir: Path, record: dict, links: dict[Path, Path]):
    """Both the check and the resume refuse, the refusal naming every link and
    its target, and nothing is removed: no link, no target."""
    check, problems = verify_replay_identity(shard_dir, record)
    named = [p for p in problems if "links whose targets do not exist" in p]
    assert len(named) == 1, problems
    for link, target in links.items():
        assert _names_the_link(link, target) in named[0], named
    for folder in {os.path.dirname(os.path.realpath(t)) for t in links.values()}:
        assert f"targets in {folder}" in named[0], named
    assert check.half_deleted is None
    before = _listing(shard_dir)
    with pytest.raises(IncompleteResumeCheckpointError, match="targets do not exist"):
        _check_replay_identity(
            restore=RestoreResult(startup_source="checkpoint", replay_identity=record),
            replay_shard_dir=shard_dir,
        )
    assert _listing(shard_dir) == before
    assert all(link.is_symlink() for link in links)
    return check, problems


def test_a_dangling_link_at_the_oldest_position_refuses_naming_its_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # #1664 review round 2, MAJOR: ENOENT through a link does not say whether
    # its owner deleted the target (an exploit donor's own trim) or the pool is
    # unmounted, moved or repointed. Dropping the link as trimmed would train
    # on a different window under `verified`, so it refuses, naming the target.
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, record, pool, links = _links_into_a_pool(tmp_path, (0,))
    sibling = local_shard_path(pool, 9)
    save_local_shard_arrays(sibling, arrs=_arrays(10))  # the owner's next shard
    for target in links.values():
        delete_shard_path(target)  # the owner's own trim
    check, _ = _refuses_naming_the_targets(shard_dir, record, links)
    assert check.trimmed == 0
    assert sibling.exists()


def test_several_links_into_a_pool_directory_that_is_absent_refuse_and_stay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Salvage seeding fills the old end of a window with links into one pool;
    # an unmounted or moved pool leaves all of them dangling at once.
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, record, pool, links = _links_into_a_pool(tmp_path, (0, 1, 2))
    pool.rename(tmp_path / "pool_moved")
    _, problems = _refuses_naming_the_targets(shard_dir, record, links)
    assert any(p.startswith("3 recorded replay shard(s) are links") for p in problems), problems


def test_links_beside_one_real_shard_refuse_and_nothing_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, record, pool, links = _links_into_a_pool(tmp_path, (0, 1, 2, 3))
    shutil.rmtree(pool)
    check, _ = _refuses_naming_the_targets(shard_dir, record, links)
    assert not check.no_overlap  # the real shard is intact


def test_an_all_links_window_with_an_unreachable_pool_is_not_verified_no_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every recorded shard a dangling link, newer shards after them: counted
    # as trimmed, this passed on index order alone.
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, record, pool, links = _links_into_a_pool(tmp_path, (0, 1, 2, 3, 4))
    for index in (5, 6):  # written after the checkpoint
        save_local_shard_arrays(local_shard_path(shard_dir, index), arrs=_arrays(10))
    shutil.rmtree(pool)
    check, _ = _refuses_naming_the_targets(shard_dir, record, links)
    assert (check.no_overlap, check.newer) == (True, 2)


def test_a_dangling_link_between_survivors_refuses_naming_its_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, record, _, links = _links_into_a_pool(tmp_path, (2,))
    for target in links.values():
        delete_shard_path(target)
    _, problems = _refuses_naming_the_targets(shard_dir, record, links)
    assert not any("not window trimming" in p for p in problems), problems


def test_a_real_shard_reading_no_rows_behind_a_dangling_link_refuses_and_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The link still counts, so the directory behind it is not the oldest
    # survivor: a changed shard, not an unfinished trim.
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, record, _, links = _links_into_a_pool(tmp_path, (0,))
    for target in links.values():
        delete_shard_path(target)
    behind = local_shard_path(shard_dir, 1)
    _half_delete(behind)
    _, problems = _refuses_naming_the_targets(shard_dir, record, links)
    assert any(f"{behind.name} (10 -> 0 rows)" in p for p in problems), problems
    assert behind.exists()


def test_an_accepted_acknowledgement_leaves_dangling_links_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from chess_anti_engine.tune.replay_identity import directory_fingerprint
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    shard_dir, record, pool, links = _links_into_a_pool(tmp_path, (0, 1))
    shutil.rmtree(pool)
    before = _listing(shard_dir)
    monkeypatch.setenv(RESUME_ACCEPT_REPLAY_ENV, directory_fingerprint(shard_dir))
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == "accepted"
    assert all(link.is_symlink() for link in links)
    assert _listing(shard_dir) == before
    assert restore.replay_shards_trimmed == 0
    assert "links whose targets do not exist" in capsys.readouterr().out


# --- #1664 review round 3: newer shards, the acknowledgement loop, stats -------

def _no_acknowledgement(monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)


def _unreadable(shard: Path) -> None:
    """Every file present, but the group cannot be opened: its read fails."""
    from chess_anti_engine.replay.shard import shard_positions, shard_positions_strict

    (shard / ".zgroup").write_text("NOT JSON", encoding="utf-8")
    assert shard_positions(shard) == 0
    try:
        shard_positions_strict(shard)
    except Exception:  # whatever zarr raises: the read did not complete
        return
    raise AssertionError(f"{shard.name} still reads without an error")


def _quarantine(shard_dir: Path, quar: Path, names: set[str]) -> None:
    """Quarantine ``names`` with ``scripts/quarantine_desync_shards.py``'s own
    ``do_apply`` (the gate's verdict given): it moves them out and, when the
    top shard goes, installs a zero-row reservation at the top index."""
    from chess_anti_engine.replay.shard import shard_positions
    from scripts import quarantine_desync_shards as qds

    paths = qds.iter_shard_paths(shard_dir)
    verdicts = [
        qds.ShardVerdict(
            name=p.name, index=qds.shard_index(p), rows=shard_positions(p), labelled=0,
            multipv_miss=0.0, multipv_status="ok", attachment=1.0, attachment_status="ok",
            reject=p.name in names, reason="banned in a test" if p.name in names else "",
        )
        for p in paths
    ]
    assert qds.do_apply(shard_dir, quar, verdicts, paths) == 0


def _refused_by_both(shard_dir: Path, record: dict, needle: str) -> list[str]:
    """The check and the resume refuse on ``needle``, and nothing is removed."""
    _, problems = verify_replay_identity(shard_dir, record)
    assert any(needle in p for p in problems), problems
    before = _listing(shard_dir)
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    with pytest.raises(IncompleteResumeCheckpointError, match=re.escape(needle)):
        _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert _listing(shard_dir) == before
    assert restore.replay_check == "not_checked"
    return problems


@pytest.mark.parametrize("how", ["read fails", "files removed"])
def test_a_newer_shard_that_reads_no_rows_refuses_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str,
) -> None:
    # MINOR 1: the buffer renames a shard into place whole, with its rows, so
    # a shard written after the checkpoint that reads 0 because its read fails
    # (or files are gone) is unreadable or damaged. It was summed as 0 rows and
    # the resume still said `verified`.
    _no_acknowledgement(monkeypatch)
    shard_dir, buf, record = _recorded_window(tmp_path)
    _write(buf, 10)
    _write(buf, 10)
    _write(buf, 10)
    buf.close()
    bad = iter_shard_paths(shard_dir)[6]  # the second of three newer shards
    if how == "read fails":
        _unreadable(bad)
    else:
        _half_delete(bad)
    _refused_by_both(shard_dir, record, f"written after the checkpoint read 0 rows ({bad.name})")


def test_a_quarantine_reservation_newer_than_the_checkpoint_passes_and_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # Review of the round-3 follow-up, MINOR 1: quarantining only shards
    # written after the checkpoint leaves the tool's zero-row reservation at
    # the top index. It declares 0 rows and reads without an error, so it is
    # not damage: the restart passes, as on main, and names it.
    from chess_anti_engine.replay.shard import shard_positions, shard_positions_strict

    _no_acknowledgement(monkeypatch)
    shard_dir, buf, record = _recorded_window(tmp_path)
    _write(buf, 10)
    _write(buf, 10)
    buf.close()
    newer = iter_shard_paths(shard_dir)[5:]
    _quarantine(shard_dir, tmp_path / "quarantine", {p.name for p in newer})
    reservation = newer[-1]
    assert not newer[0].exists()
    assert shard_positions(reservation) == shard_positions_strict(reservation) == 0
    check = _ok(shard_dir, record)
    assert check.newer_reservations == (reservation.name,)
    assert (check.newer, check.no_overlap, check.half_deleted, check.rows_now) == (1, False, None, 50)
    before = _listing(shard_dir)
    capsys.readouterr()
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == "verified"
    out = capsys.readouterr().out
    assert "zero-row index reservations" in out
    assert reservation.name in out
    assert _listing(shard_dir) == before


@pytest.mark.parametrize("damaged", ["the reservation", "another newer shard"])
def test_a_newer_shard_whose_read_fails_still_refuses_beside_a_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damaged: str,
) -> None:
    # Only a clean read of 0 rows is a reservation: a reservation whose read
    # fails, or another newer shard reading 0 by failure, still refuses.
    _no_acknowledgement(monkeypatch)
    shard_dir, buf, record = _recorded_window(tmp_path)
    _write(buf, 10)
    _write(buf, 10)
    _write(buf, 10)
    buf.close()
    newer = iter_shard_paths(shard_dir)[5:]
    _quarantine(shard_dir, tmp_path / "quarantine", {newer[-1].name})
    reservation, other = newer[-1], newer[1]
    bad = reservation if damaged == "the reservation" else other
    _unreadable(bad)
    problems = _refused_by_both(
        shard_dir, record, f"written after the checkpoint read 0 rows ({bad.name})",
    )
    if bad is other:
        assert verify_replay_identity(shard_dir, record)[0].newer_reservations == (reservation.name,)
        assert not any(reservation.name in p for p in problems), problems


@pytest.mark.parametrize("damage", ["a sealed chunk removed", "a seal attribute altered"])
def test_a_newer_shard_whose_group_opens_but_whose_seal_fails_is_no_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    # Review of 198181e, MINOR 1: the reservation rule rests on the strict
    # read raising for damage, and `_unreadable` and `_half_delete` both break
    # the group itself. Here the group still opens and the seal check fails,
    # once with a file gone and once with every file present: the strict read
    # raises, so the shard is not taken for a reservation and both refuse.
    import zarr

    from chess_anti_engine.replay.directory_seal import SEAL_ATTR
    from chess_anti_engine.replay.shard import shard_positions, shard_positions_strict

    _no_acknowledgement(monkeypatch)
    shard_dir, buf, record = _recorded_window(tmp_path)
    _write(buf, 10)
    _write(buf, 10)
    _write(buf, 10)
    buf.close()
    newer = iter_shard_paths(shard_dir)[5:]
    _quarantine(shard_dir, tmp_path / "quarantine", {newer[-1].name})
    reservation, bad = newer[-1], newer[1]
    if damage == "a sealed chunk removed":
        _a_chunk_of(bad, "wdl_target").unlink()
    else:
        attrs_file = bad / "wdl_target" / ".zattrs"
        attrs = json.loads(attrs_file.read_text(encoding="utf-8"))
        attrs[SEAL_ATTR] = "0" * 64
        attrs_file.write_text(json.dumps(attrs), encoding="utf-8")
    zarr.open_group(str(bad), mode="r")  # the group itself still opens
    assert shard_positions(bad) == 0
    with pytest.raises(ValueError, match="directory producer seal"):
        shard_positions_strict(bad)
    problems = _refused_by_both(
        shard_dir, record, f"written after the checkpoint read 0 rows ({bad.name})",
    )
    assert verify_replay_identity(shard_dir, record)[0].newer_reservations == (reservation.name,)
    assert not any(reservation.name in p for p in problems), problems


def test_a_half_deleted_oldest_newer_shard_refuses_while_a_recorded_shard_survives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The window trims oldest-first, so while recorded shards survive no trim
    # has reached a newer shard: files gone there are damage, not a trim.
    _no_acknowledgement(monkeypatch)
    shard_dir, buf, record = _recorded_window(tmp_path)
    _write(buf, 10)
    _write(buf, 10)
    buf.close()
    first_newer = iter_shard_paths(shard_dir)[5]
    _half_delete(first_newer)
    _refused_by_both(shard_dir, record, f"written after the checkpoint read 0 rows ({first_newer.name})")
    assert first_newer.exists()


def _rolled_over(tmp_path: Path):
    """Five recorded shards, then five newer ones that rolled every recorded
    shard out of a 50-row window."""
    shard_dir, buf, record = _recorded_window(tmp_path, capacity=50)
    for _ in range(5):
        _write(buf, 10)
    buf.close()
    assert not {n for n, _ in record["shards"]} & {p.name for p in iter_shard_paths(shard_dir)}
    return shard_dir, record


def test_a_trim_killed_in_the_oldest_newer_shard_after_a_full_rollover_passes_as_no_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # The one newer shard that may read 0: after a full rollover the window's
    # trim reaches newer shards, and a kill inside the oldest one leaves it
    # half-deleted. Nothing ties the directory to the record (no overlap), so
    # nothing is removed; the buffer's own window rule trims it first.
    _no_acknowledgement(monkeypatch)
    shard_dir, record = _rolled_over(tmp_path)
    oldest = iter_shard_paths(shard_dir)[0]
    _half_delete(oldest)
    check = _ok(shard_dir, record)
    assert (check.newer_half_deleted, check.no_overlap, check.rows_now) == (oldest.name, True, 40)
    before = _listing(shard_dir)
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == "verified_no_overlap"
    assert _listing(shard_dir) == before
    assert (
        f"{oldest.name}, the oldest replay shard written after the checkpoint, reads 0 rows"
    ) in capsys.readouterr().out


def test_after_a_full_rollover_a_later_newer_shard_reading_no_rows_still_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_acknowledgement(monkeypatch)
    shard_dir, record = _rolled_over(tmp_path)
    second = iter_shard_paths(shard_dir)[1]
    _half_delete(second)
    _refused_by_both(shard_dir, record, f"written after the checkpoint read 0 rows ({second.name})")


def test_after_a_full_rollover_an_oldest_newer_shard_with_every_file_present_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reading 0 with no file provably missing is not a trim, here as at the
    # oldest recorded position (and a failed read is not a reservation).
    _no_acknowledgement(monkeypatch)
    shard_dir, record = _rolled_over(tmp_path)
    oldest = iter_shard_paths(shard_dir)[0]
    _unreadable(oldest)
    _refused_by_both(shard_dir, record, f"written after the checkpoint read 0 rows ({oldest.name})")


def test_after_a_full_rollover_an_oldest_newer_link_reading_no_rows_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This trial's trim unlinks a link atomically; files gone behind a link
    # are its owner's doing, not a trim of this window.
    from chess_anti_engine.replay.shard import copy_or_link_shard

    _no_acknowledgement(monkeypatch)
    shard_dir, record = _rolled_over(tmp_path)
    oldest = iter_shard_paths(shard_dir)[0]
    elsewhere = tmp_path / "pool" / oldest.name
    elsewhere.parent.mkdir()
    shutil.move(str(oldest), str(elsewhere))
    copy_or_link_shard(elsewhere, oldest)
    _half_delete(elsewhere)
    _refused_by_both(shard_dir, record, "written after the checkpoint read 0 rows")
    assert oldest.is_symlink()


def test_a_lone_newer_shard_reading_no_rows_after_an_empty_record_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The rollover exception needs other newer shards holding rows, as the
    # recorded half-deleted shard does: alone, it is the whole directory.
    _no_acknowledgement(monkeypatch)
    shard_dir = tmp_path / "replay_shards"
    buf = _buffer(shard_dir)
    record = replay_identity(buf)
    assert record is not None
    _write(buf, 10)
    buf.close()
    only = iter_shard_paths(shard_dir)[0]
    _half_delete(only)
    _refused_by_both(shard_dir, record, f"written after the checkpoint read 0 rows ({only.name})")


def _accepted_then_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """MINOR 2's sequence up to the next checkpoint: the pool behind two
    recorded links is gone, the resume refuses, the operator accepts the
    directory by fingerprint, the buffer tracks the links at 0 rows and
    ingests, and the next checkpoint records that window. Returns the replay
    directory, that record, the links and the accepted value."""
    from chess_anti_engine.tune.replay_identity import directory_fingerprint
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    _no_acknowledgement(monkeypatch)
    shard_dir, record, pool, links = _links_into_a_pool(tmp_path, (0, 1))
    shutil.rmtree(pool)
    with pytest.raises(IncompleteResumeCheckpointError, match="targets do not exist"):
        _check_replay_identity(
            restore=RestoreResult(startup_source="checkpoint", replay_identity=record),
            replay_shard_dir=shard_dir,
        )
    accepted = directory_fingerprint(shard_dir)
    monkeypatch.setenv(RESUME_ACCEPT_REPLAY_ENV, accepted)
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == "accepted"
    buf = _buffer(shard_dir)
    _write(buf, 10)
    later = replay_identity(buf)
    buf.close()
    assert later is not None
    assert later["shards"][:2] == [[link.name, 0] for link in sorted(links)]
    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV)  # unset, as the docs say
    return shard_dir, later, links, accepted


def test_links_recorded_at_zero_rows_after_an_accepted_loss_do_not_refuse_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # MINOR 2: the record says these links held nothing, so the loss was
    # accepted (and recorded) at the resume that wrote it. Refusing them again
    # made every later restart refuse until the buffer trimmed them.
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    shard_dir, later, links, accepted = _accepted_then_recorded(tmp_path, monkeypatch)
    capsys.readouterr()
    check = _ok(shard_dir, later)
    assert check.dangling_at_zero == tuple(sorted(link.name for link in links))
    assert not check.no_overlap
    before = _listing(shard_dir)
    restore = RestoreResult(startup_source="checkpoint", replay_identity=later)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == "verified"
    assert "2 recorded replay link(s) still point to targets that do not exist" in (
        capsys.readouterr().out
    )
    assert _listing(shard_dir) == before
    assert all(link.is_symlink() for link in links)
    monkeypatch.setenv(RESUME_ACCEPT_REPLAY_ENV, accepted)  # left set: stale
    with pytest.raises(IncompleteResumeCheckpointError, match="stale acknowledgement"):
        _check_replay_identity(
            restore=RestoreResult(startup_source="checkpoint", replay_identity=later),
            replay_shard_dir=shard_dir,
        )


def test_a_link_recorded_at_zero_rows_whose_pool_comes_back_refuses_as_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    shard_dir, later, links, _ = _accepted_then_recorded(tmp_path, monkeypatch)
    for link in links:
        target = Path(os.path.realpath(link))
        save_local_shard_arrays(target, arrs=_arrays(10))
    _refused_by_both(shard_dir, later, "changed row count")


def _a_link_recorded_at_zero_after(tmp_path: Path, real: tuple[int, ...], linked: tuple[int, ...]):
    """Real shards at ``real`` and links at ``linked`` whose pool is gone when
    the buffer opens, so the record holds the links at 0 rows."""
    from chess_anti_engine.replay.shard import copy_or_link_shard

    shard_dir = tmp_path / "replay_shards"
    pool = tmp_path / "pool"
    for index in real:
        save_local_shard_arrays(local_shard_path(shard_dir, index), arrs=_arrays(10))
    for index in linked:
        target = save_local_shard_arrays(local_shard_path(pool, index), arrs=_arrays(10))
        copy_or_link_shard(target, local_shard_path(shard_dir, index))
    shutil.rmtree(pool)
    buf = _buffer(shard_dir)
    record = replay_identity(buf)
    buf.close()
    assert record is not None
    assert all([local_shard_path(shard_dir, i).name, 0] in record["shards"] for i in linked)
    return shard_dir, record


def test_a_dangling_link_recorded_at_zero_rows_does_not_tie_the_directory_to_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A shard recorded at 0 rows that still reads 0 proves nothing (any
    # unreadable entry reads 0), so it is not an intact survivor and does not
    # tie the directory to the record: the label is `verified_no_overlap`, not
    # `verified`. (Since #1671 nothing is deleted either way.)
    _no_acknowledgement(monkeypatch)
    shard_dir, record = _a_link_recorded_at_zero_after(tmp_path, real=(0,), linked=(1,))
    save_local_shard_arrays(local_shard_path(shard_dir, 2), arrs=_arrays(10))  # newer
    oldest = local_shard_path(shard_dir, 0)
    _half_delete(oldest)
    check = _ok(shard_dir, record)
    assert (check.half_deleted, check.no_overlap) == (oldest.name, True)
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == "verified_no_overlap"
    assert oldest.exists()


def test_only_entries_recorded_at_zero_rows_left_and_nothing_newer_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every shard that held rows is gone: rows, not entries, decide whether a
    # directory was emptied.
    _no_acknowledgement(monkeypatch)
    shard_dir, record = _a_link_recorded_at_zero_after(tmp_path, real=(0,), linked=(1, 2))
    delete_shard_path(local_shard_path(shard_dir, 0))
    _refused_by_both(shard_dir, record, "that remain hold no rows")


def test_a_dangling_link_is_named_by_where_the_kernel_resolves_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Round-3 NIT 2's case: the replay directory is reached through a symlink,
    # so a relative link resolves from the directory's real location, and a
    # lexical join through the alias names a pool that exists while the link
    # dangles. The refusal must name the place that is really missing.
    _no_acknowledgement(monkeypatch)
    store = tmp_path / "store"
    store.mkdir()
    real_dir, record, pool, links = _links_into_a_pool(store, (0,))
    work = tmp_path / "work"
    work.mkdir()
    alias = work / "replay_shards"
    alias.symlink_to(real_dir, target_is_directory=True)
    pool.rename(work / "pool")  # beside the alias, not beside the real directory
    [(real_link, target)] = links.items()
    link = alias / real_link.name
    lexical = Path(os.path.normpath(os.path.join(alias, os.readlink(link))))
    assert lexical.exists()  # what a lexical join would call the target
    assert not target.exists()  # where the kernel looks
    _, problems = _refuses_naming_the_targets(alias, record, {link: target})
    assert not any(f"resolves to {lexical}" in p for p in problems), problems


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root searches a mode-000 directory"
)
def test_a_link_into_a_pool_that_cannot_be_searched_refuses_as_changed_and_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Round 3's test gap: EACCES through a link is not ENOENT, so the link is
    # not called dangling (or forgiven at 0 rows); it reads 0 of its recorded
    # rows and refuses as a changed count, and nothing is removed.
    _no_acknowledgement(monkeypatch)
    shard_dir, record, pool, links = _links_into_a_pool(tmp_path, (0, 1))
    pool.chmod(0)
    try:
        problems = _refused_by_both(shard_dir, record, "changed row count")
        assert not any("targets do not exist" in p for p in problems), problems
        assert verify_replay_identity(shard_dir, record)[0].dangling_at_zero == ()
        assert all(link.is_symlink() for link in links)
    finally:
        pool.chmod(0o755)
    assert all(target.exists() for target in links.values())


def test_an_entry_that_cannot_be_examined_refuses_rather_than_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # NIT 1: a replay directory that can be listed but not searched. Every
    # stat under it fails with EACCES; `Path.is_symlink` raised, so the trial
    # died with a traceback instead of a refusal.
    _no_acknowledgement(monkeypatch)
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    inside = f"{shard_dir}{os.sep}"
    real_lstat, real_stat = os.lstat, os.stat

    def lstat(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> os.stat_result:
        if os.fspath(path).startswith(inside):
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real_lstat(path, dir_fd=dir_fd)

    def stat(
        path: int | str | os.PathLike[str], *, dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> os.stat_result:
        if not isinstance(path, int) and os.fspath(path).startswith(inside):
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    before = _listing(shard_dir)
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    with monkeypatch.context() as patch:
        patch.setattr(os, "lstat", lstat)
        patch.setattr(os, "stat", stat)
        _, problems = verify_replay_identity(shard_dir, record)
        with pytest.raises(IncompleteResumeCheckpointError, match="cannot be examined"):
            _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert any("5 replay shard(s) cannot be examined (PermissionError" in p for p in problems), problems
    assert _listing(shard_dir) == before


def test_a_replay_directory_that_cannot_be_listed_is_named_in_the_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The shard listing reads an unlistable directory as empty, so the refusal
    # said only "an emptied or different replay directory".
    _no_acknowledgement(monkeypatch)
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    real_scandir = os.scandir
    target = os.path.normpath(shard_dir)

    def scandir(path: str | os.PathLike[str] = ".") -> Any:
        if os.path.normpath(os.fspath(path)) == target:
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real_scandir(path)

    before = _listing(shard_dir)
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", scandir)
        _, problems = verify_replay_identity(shard_dir, record)
        with pytest.raises(IncompleteResumeCheckpointError, match="cannot be listed"):
            _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert any(
        p.startswith("the replay directory cannot be listed (PermissionError") for p in problems
    ), problems
    assert _listing(shard_dir) == before
    shutil.rmtree(shard_dir)  # absent is not unlistable: the emptied-directory rule decides
    _, problems = verify_replay_identity(shard_dir, record)
    assert not any("cannot be listed" in p for p in problems), problems
    assert any("none of the 5 recorded replay shards remains" in p for p in problems), problems


# --- CAE_RESUME_ACCEPT_REPLAY --------------------------------------------------

def _holed(tmp_path: Path):
    shard_dir, buf, record = _recorded_window(tmp_path)
    buf.close()
    delete_shard_path(iter_shard_paths(shard_dir)[2])
    return shard_dir, RestoreResult(startup_source="checkpoint", replay_identity=record)


def test_a_replay_refusal_prints_the_exact_acknowledgement_and_it_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from chess_anti_engine.tune.replay_identity import directory_fingerprint
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    shard_dir, restore = _holed(tmp_path)
    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    with pytest.raises(IncompleteResumeCheckpointError) as info:
        _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    current = directory_fingerprint(shard_dir)
    assert f"set {RESUME_ACCEPT_REPLAY_ENV}={current}" in str(info.value)
    monkeypatch.setenv(RESUME_ACCEPT_REPLAY_ENV, current)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == "accepted"
    assert restore.replay_accepted is not None
    assert restore.replay_accepted["fingerprint"] == current
    assert any("not window trimming" in p for p in restore.replay_accepted["problems"])
    assert f"{RESUME_ACCEPT_REPLAY_ENV} accepts" in capsys.readouterr().out
    assert _resume_state_columns(restore, SimpleNamespace(last_load_report=None))[
        "resume_replay_accepted_fingerprint"] == current
    meta = _save(tmp_path, _trainer(tmp_path / "tb"), SimpleNamespace(flush=lambda: None),
                 tmp_path / "ck", restore=restore)
    assert meta["resume_accepted_replay"] == restore.replay_accepted


@pytest.mark.parametrize("bad", ["*", "0" * 64, "PREFIX"])
def test_a_wrong_or_partial_replay_acknowledgement_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str,
) -> None:
    from chess_anti_engine.tune.replay_identity import directory_fingerprint
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    shard_dir, restore = _holed(tmp_path)
    value = directory_fingerprint(shard_dir)[:16] if bad == "PREFIX" else bad
    monkeypatch.setenv(RESUME_ACCEPT_REPLAY_ENV, value)
    with pytest.raises(IncompleteResumeCheckpointError, match="does not match"):
        _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)


def test_a_stale_replay_acknowledgement_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.tune.replay_identity import directory_fingerprint
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    shard_dir, _, record = _recorded_window(tmp_path)
    monkeypatch.setenv(RESUME_ACCEPT_REPLAY_ENV, directory_fingerprint(shard_dir))
    with pytest.raises(IncompleteResumeCheckpointError, match="stale acknowledgement"):
        _check_replay_identity(
            restore=RestoreResult(startup_source="checkpoint", replay_identity=record),
            replay_shard_dir=shard_dir,
        )
    with pytest.raises(IncompleteResumeCheckpointError, match="stale acknowledgement"):
        _check_replay_identity(
            restore=RestoreResult(startup_source="checkpoint"), replay_shard_dir=shard_dir,
        )


def _holed_with_short_oldest(tmp_path: Path):
    """A hole (refused) plus a half-deleted oldest survivor."""
    shard_dir, restore = _holed(tmp_path)
    victim = iter_shard_paths(shard_dir)[0]
    _half_delete(victim)
    return shard_dir, restore, victim


def _listing(shard_dir: Path) -> list[Path]:
    return sorted(p.relative_to(shard_dir) for p in shard_dir.rglob("*"))


def test_a_refused_resume_deletes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir, restore, victim = _holed_with_short_oldest(tmp_path)
    assert verify_replay_identity(shard_dir, restore.replay_identity)[0].half_deleted == victim.name
    before = _listing(shard_dir)
    with pytest.raises(IncompleteResumeCheckpointError, match="not window trimming"):
        _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert victim.exists()
    assert _listing(shard_dir) == before


def test_an_accepted_acknowledgement_deletes_nothing_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # #1653 review round 2, A6: the acknowledgement accepts the directory
    # exactly as it is now, so the half-deleted shard is left to the buffer.
    from chess_anti_engine.tune.replay_identity import directory_fingerprint
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    shard_dir, restore, victim = _holed_with_short_oldest(tmp_path)
    current = directory_fingerprint(shard_dir)
    before = _listing(shard_dir)
    monkeypatch.setenv(RESUME_ACCEPT_REPLAY_ENV, current)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == "accepted"
    assert victim.exists()
    assert _listing(shard_dir) == before
    assert directory_fingerprint(shard_dir) == current
    assert restore.replay_shards_trimmed == 0  # the short shard is still there
    out = capsys.readouterr().out
    assert "reads 0 of its 10 recorded rows" in out
    assert "the resume check never deletes, so it is left as it is" in out


def test_a_damaged_record_refuses(tmp_path: Path) -> None:
    shard_dir, _, record = _recorded_window(tmp_path)
    record = {**record, "shards": record["shards"][1:]}
    _refused(shard_dir, record, "does not match its own fingerprint")


def test_an_empty_window_at_save_time_accepts_any_later_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # Nothing in an empty record ties later shards to it: verified_no_overlap,
    # with a WARNING worded for the empty record, not a rollover.
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_REPLAY_ENV

    monkeypatch.delenv(RESUME_ACCEPT_REPLAY_ENV, raising=False)
    shard_dir = tmp_path / "replay_shards"
    buf = _buffer(shard_dir)
    record = replay_identity(buf)
    assert record is not None
    assert record["rows"] == 0
    _write(buf, 10)
    buf.close()
    check = _ok(shard_dir, record)
    assert (check.newer, check.no_overlap, check.recorded_shards) == (1, True, 0)
    restore = RestoreResult(startup_source="checkpoint", replay_identity=record)
    _check_replay_identity(restore=restore, replay_shard_dir=shard_dir)
    assert restore.replay_check == "verified_no_overlap"
    out = capsys.readouterr().out
    assert "recorded an empty replay window" in out
    assert "rollover" not in out


# --- the checkpoint writer and the resume path --------------------------------

def _save(tmp_path: Path, trainer, buf, ckpt_dir: Path, *, restore: RestoreResult | None = None) -> dict:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _save_trial_checkpoint(
        trainer=trainer, buf=buf, ckpt_dir=ckpt_dir, rng=np.random.default_rng(0),
        trial_id=_TRIAL, trial_dir=tmp_path, config={"optimizer": "aurora"}, base_seed=7,
        restore=restore or RestoreResult(startup_source="checkpoint"), iteration_idx=8,
        current_window=4,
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


def _with_cuda_states(ckpt_dir: Path) -> None:
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    payload["torch_rng"]["torch_cuda"] = [torch.zeros(16, dtype=torch.uint8)]
    torch.save(payload, ckpt_dir / "trainer.pt")


def test_a_cpu_resume_of_a_gpu_checkpoint_restores_cpu_rng_and_skips_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    _with_cuda_states(ckpt_dir)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    torch.set_rng_state(payload["torch_rng"]["torch_cpu"])
    expected = torch.rand(4)
    restore, _, target = _resume(tmp_path, ckpt_dir)  # the trainer's device is cpu
    assert torch.equal(torch.rand(4), expected)
    report = target.last_load_report
    assert report is not None
    assert report.torch_rng_restored
    assert report.torch_rng_cuda_skipped
    assert "recorded CUDA generator states were skipped" in capsys.readouterr().out
    assert _resume_state_columns(restore, target)["resume_torch_rng"] == "cpu_only_cuda_skipped"


def test_a_cuda_resume_of_a_checkpoint_without_cuda_states_is_not_reported_restored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # Round-3 NIT 2: only the CPU generator can be installed; the CUDA
    # generators keep this process's seed, so the row must not say "restored".
    from chess_anti_engine.tune.trainable_init import _check_resume_load_report

    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    payload = torch.load(ckpt_dir / "trainer.pt", map_location="cpu", weights_only=False)
    payload["torch_rng"].pop("torch_cuda", None)  # written without CUDA initialised
    torch.save(payload, ckpt_dir / "trainer.pt")
    target = _trainer(tmp_path / "cuda-tb")
    target.load(ckpt_dir / "trainer.pt")
    target.device = "cuda"  # what the resume path sees on a GPU host
    assert target.restore_checkpoint_torch_rng() is None
    report = target.last_load_report
    assert report is not None
    assert report.torch_rng_restored
    assert report.torch_rng_cuda_unrecorded
    assert not report.torch_rng_cuda_skipped
    assert _resume_state_columns(RestoreResult(startup_source="checkpoint"), target)[
        "resume_torch_rng"] == "cpu_only_cuda_unrecorded"
    _check_resume_load_report(ckpt_dir, target, torch_rng_why=None)
    assert "the CUDA generators continue from this process's seed" in capsys.readouterr().out


def test_a_cpu_resume_is_never_reported_cuda_unrecorded(tmp_path: Path) -> None:
    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    _, _, target = _resume(tmp_path, ckpt_dir)  # the trainer's device is cpu
    report = target.last_load_report
    assert report is not None
    assert report.torch_rng_restored
    assert not report.torch_rng_cuda_unrecorded


def _cuda_device_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A resume whose device IS cuda but whose recorded CUDA states cannot be
    installed (device count differs): load, restore, then the strict check."""
    from chess_anti_engine.tune.trainable_init import _check_resume_load_report

    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    _with_cuda_states(ckpt_dir)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    target = _trainer(tmp_path / "cuda-tb")
    target.load(ckpt_dir / "trainer.pt")
    target.device = "cuda"  # what the resume path sees on a GPU host
    why = target.restore_checkpoint_torch_rng()
    assert why is not None
    assert "2 device(s)" in why
    return ckpt_dir, target, (lambda: _check_resume_load_report(ckpt_dir, target, torch_rng_why=why))


def test_a_cuda_resume_that_cannot_install_the_cuda_rng_refuses_naming_the_acknowledgement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_RNG_RESET_ENV

    monkeypatch.delenv(RESUME_ACCEPT_RNG_RESET_ENV, raising=False)
    _, _, check = _cuda_device_resume(tmp_path, monkeypatch)
    with pytest.raises(IncompleteResumeCheckpointError, match=f"set {RESUME_ACCEPT_RNG_RESET_ENV}=1"):
        check()


def test_the_rng_reset_acknowledgement_accepts_and_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_RNG_RESET_ENV

    monkeypatch.setenv(RESUME_ACCEPT_RNG_RESET_ENV, "1")
    _, target, check = _cuda_device_resume(tmp_path, monkeypatch)
    check()
    assert target.resume_accepted_rng_reset
    assert _resume_state_columns(RestoreResult(startup_source="checkpoint"), target)[
        "resume_torch_rng"] == "accepted_reset"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    meta = _save(tmp_path, target, SimpleNamespace(flush=lambda: None), tmp_path / "ck2")
    assert meta["resume_accepted_rng_reset"] is True


@pytest.mark.parametrize("value", ["1", "yes"])
def test_a_stale_rng_reset_acknowledgement_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str,
) -> None:
    from chess_anti_engine.tune.trainable_init import RESUME_ACCEPT_RNG_RESET_ENV

    ckpt_dir, _ = _complete_checkpoint(tmp_path)
    monkeypatch.setenv(RESUME_ACCEPT_RNG_RESET_ENV, value)
    _assert_refused(tmp_path, ckpt_dir, "stale acknowledgement")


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
        "resume_replay_shards_newer": 0, "resume_replay_accepted_fingerprint": "",
        "resume_replay_short_shards": "", "resume_torch_rng": "not_checked",
    }
    verified = RestoreResult(
        startup_source="checkpoint", replay_check="verified",
        replay_shards_trimmed=3, replay_shards_newer=4,
    )
    cols = _resume_state_columns(verified, SimpleNamespace(last_load_report=None))
    assert (cols["resume_replay_check"], cols["resume_replay_shards_trimmed"],
            cols["resume_replay_shards_newer"]) == ("verified", 3, 4)
    no_overlap = RestoreResult(startup_source="checkpoint", replay_check="verified_no_overlap")
    assert _resume_state_columns(no_overlap, SimpleNamespace(last_load_report=None))[
        "resume_replay_check"] == "verified_no_overlap"


def test_the_short_shards_column_is_comma_free_by_construction() -> None:
    # Result columns stay comma-free (monitor_pbt.sh splits on ","), even with
    # several names or a hostile name; trial_meta keeps the raw list.
    names = ("shard_000001.zarr", "shard_000002.zarr", "shard_9,|%x.zarr")
    restore = RestoreResult(startup_source="checkpoint", replay_check="verified",
                            replay_short_shards=names)
    col = _resume_state_columns(restore, SimpleNamespace(last_load_report=None))[
        "resume_replay_short_shards"]
    assert "," not in col
    assert col.split("|") == ["shard_000001.zarr", "shard_000002.zarr", "shard_9%2C%7C%25x.zarr"]
    from urllib.parse import unquote
    assert tuple(unquote(part) for part in col.split("|")) == names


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
    from chess_anti_engine.train.trainer import SCHEDULER_POSITION_FIELDS

    assert saved["scheduler_saved"]
    for key in SCHEDULER_POSITION_FIELDS[_SCHEDULERS[schedule]]:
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


@pytest.mark.parametrize("edit", ["extra", "missing_private"])
def test_cosine_private_key_drift_is_a_warning_not_a_refusal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], edit: str,
) -> None:
    """A torch upgrade adds or drops private scheduler bookkeeping keys."""
    ckpt_dir = _sched_checkpoint(tmp_path, "cosine")

    def drift(p: dict) -> None:
        if edit == "extra":
            p["scheduler"]["_a_future_torch_field"] = 7
        else:
            p["scheduler"].pop("_step_count")

    _edit_payload(ckpt_dir, drift)
    restore, target = _resume_sched(tmp_path, ckpt_dir, "cosine")
    assert restore.startup_source == "checkpoint"
    assert target.last_load_report is not None
    assert target.last_load_report.scheduler_restored
    out = capsys.readouterr().out
    assert "outside the position fields differ" in out
    assert ("_a_future_torch_field" if edit == "extra" else "_step_count") in out
