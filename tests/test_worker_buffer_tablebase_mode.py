"""Tablebase rules must not cross worker shard statistics at a mode boundary."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from chess_anti_engine.replay import ReplaySample
from chess_anti_engine.replay.shard import load_shard_arrays
from chess_anti_engine.worker_buffer import (
    _buffer_add_completed_game,
    _BufferedUpload,
    _flush_upload_buffer_to_pending,
)

RULE_PAIRS = (
    ("theoretical_wdl", "rule50_v1"),
    ("rule50_v1", "theoretical_wdl"),
)


def _record(buf: _BufferedUpload, rule: str, *, row: bool, win: bool) -> None:
    samples = []
    if row:
        policy = np.zeros(4672, dtype=np.float32)
        policy[0] = 1.0
        samples.append(ReplaySample(
            x=np.zeros((146, 8, 8), dtype=np.float32),
            policy_target=policy,
            wdl_target=1,
        ))
    _buffer_add_completed_game(
        buf=buf,
        game_batch=SimpleNamespace(
            games=1, positions=len(samples), samples=samples,
            w=int(win), d=int(not win), syzygy_outcome_mode=rule,
            input_history_encoding="lc0_root", history_rep_fix=True,
        ),
        now_s=1000.0,
        model_sha="ab" * 32,
        model_step=42,
        trial_id="fixture-trial",
    )


def _disk_meta(buf: _BufferedUpload, tmp_path: Path) -> tuple[str, int, int, int, int]:
    shard, _ = _flush_upload_buffer_to_pending(
        pending_dir=tmp_path, username="test", buf=buf,
        now_s=1001.0, trial_id="fixture-trial",
    )
    assert shard is not None
    _, meta = load_shard_arrays(shard)
    assert meta["run_id"] == "fixture-trial"
    return (meta["syzygy_outcome_mode"], meta["positions"], meta["games"],
            meta["wins"], meta["draws"])


@pytest.mark.parametrize(("old", "new"), RULE_PAIRS)
def test_old_counters_do_not_travel_with_new_rule_rows(tmp_path, old, new) -> None:
    buf = _BufferedUpload()
    _record(buf, old, row=False, win=True)
    _record(buf, new, row=True, win=False)
    assert _disk_meta(buf, tmp_path) == (new, 1, 1, 0, 1)


@pytest.mark.parametrize(("old", "new"), RULE_PAIRS)
def test_old_rows_flush_before_new_rule_zero_row_game(tmp_path, old, new) -> None:
    buf = _BufferedUpload()
    _record(buf, old, row=True, win=True)
    with pytest.raises(ValueError, match="buffered upload model metadata mismatch"):
        _record(buf, new, row=False, win=False)
    assert _disk_meta(buf, tmp_path) == (old, 1, 1, 1, 0)

    # The worker retries the callback on the new buffer after detaching the old one.
    _record(buf, new, row=False, win=False)
    _record(buf, new, row=True, win=True)
    assert _disk_meta(buf, tmp_path) == (new, 1, 2, 1, 1)


@pytest.mark.parametrize("rule", ["theoretical_wdl", "rule50_v1"])
def test_same_rule_zero_row_counts_are_preserved(tmp_path, rule) -> None:
    buf = _BufferedUpload()
    _record(buf, rule, row=False, win=True)
    _record(buf, rule, row=True, win=False)
    _record(buf, rule, row=False, win=True)
    assert _disk_meta(buf, tmp_path) == (rule, 1, 3, 2, 1)
