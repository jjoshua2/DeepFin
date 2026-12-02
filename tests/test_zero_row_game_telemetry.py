"""Finished games that keep no row are COUNTED in the upload (#1597, owner-approved).

`finalize_game` delivers a game's counters -- its W/D/L, which the difficulty
controller (PID) reads via shard meta -> ingest `matching_w/d/l` -- only through
the CompletedGameBatch it emits. It used to emit one only when the game kept a
row, so with playout-capped fast plies dropped (production
`record_fast_ply_value: false`) the shortest games, which are the decisive ones,
silently left the PID sample. Now every finished game emits its batch (with
`samples=[]` when it kept no row), and the worker buffer folds a rows-free
batch's counters into the next flushed shard.
"""
from __future__ import annotations

from typing import ClassVar

import numpy as np

from chess_anti_engine.selfplay import play_batch
from chess_anti_engine.selfplay.config import (
    DiffFocusConfig,
    GameConfig,
    SearchConfig,
    TemperatureConfig,
)
from chess_anti_engine.selfplay.manager import CompletedGameBatch
from chess_anti_engine.selfplay.opening import OpeningConfig
from chess_anti_engine.worker_buffer import (
    _buffer_add_completed_game,
    _BufferedUpload,
    _flush_upload_buffer_to_pending,
)
from tests.selfplay_helpers import FakeStockfish, UniformPolicyValueModel


def _run(*, seed: int = 3, games: int = 24):
    completed: list[CompletedGameBatch] = []
    _samples, stats = play_batch(
        UniformPolicyValueModel().eval(), device="cpu", rng=np.random.default_rng(seed),
        stockfish=FakeStockfish([0.0, 1.0, 0.0]), games=games,
        on_game_complete=completed.append,
        temp=TemperatureConfig(temperature=1.0),
        # 25% full plies, fast plies dropped; 8-ply games give the net 4 plies,
        # so P(no full ply) = 0.75**4 ~ 0.32 per game.
        search=SearchConfig(simulations=2, playout_cap_fraction=0.25, fast_simulations=1),
        opening=OpeningConfig(random_start_plies=0),
        diff_focus=DiffFocusConfig(enabled=False),
        game=GameConfig(max_plies=8, selfplay_fraction=0.0),
    )
    return stats, completed


def test_every_finished_game_reaches_the_uploaded_wdl() -> None:
    stats, completed = _run()
    zero_row = [b for b in completed if not b.samples]
    # The fixture really produces zero-row games (else this test is vacuous).
    assert zero_row
    assert all(b.positions == 0 for b in zero_row)
    # One batch per finished game; the uploaded sample IS the local one.
    assert len(completed) == stats.games == 24
    assert (sum(b.w for b in completed), sum(b.d for b in completed),
            sum(b.l for b in completed)) == (stats.w, stats.d, stats.l) == (0, 24, 0)
    assert sum(b.games for b in completed) == stats.games
    # Every zero_row_* key the worker counts is uploaded, with the same value,
    # and the PID-outcome split matches the rows-free batches' own W/D/L.
    expected = {
        "zero_row_games": len(zero_row),
        "zero_row_curriculum_games": sum(b.curriculum_games for b in zero_row),
        "zero_row_pid_w": sum(b.w for b in zero_row),
        "zero_row_pid_d": sum(b.d for b in zero_row),
        "zero_row_pid_l": sum(b.l for b in zero_row),
    }
    assert expected["zero_row_pid_d"] == expected["zero_row_curriculum_games"] == len(zero_row) > 0
    for key, value in expected.items():
        uploaded = sum(int(b.outcome_stats.get(key, 0)) for b in completed)
        assert uploaded == int(stats.outcome_stats.get(key, 0)) == value, key
    # Per-source keys count every game exactly once on both sides.
    assert sum(int(b.outcome_stats.get("opening_start_games", 0)) for b in completed) == 24
    assert stats.outcome_stats["opening_start_games"] == 24


class _GB:
    """Minimal CompletedGameBatch stand-in for the worker buffer."""

    games = 1
    d = 0
    outcome_stats: ClassVar[dict[str, int]] = {}
    input_history_encoding = None
    history_rep_fix = False

    def __init__(self, *, rows: int, w: int = 0, l: int = 0) -> None:
        self.samples = [object()] * rows
        self.positions = rows
        self.w = w
        self.l = l


def test_worker_buffer_folds_a_rows_free_game_into_the_next_shard(tmp_path) -> None:
    buf = _BufferedUpload()
    # A zero-row loss first: counted, no rows, no identity claimed.
    _buffer_add_completed_game(buf=buf, game_batch=_GB(rows=0, l=1), now_s=0.0,
                               model_sha="aa", model_step=1,
                               opponent_wdl_regret_limit=0.08, sf_nodes=500_000)
    assert (buf.games, buf.l, buf.positions, buf.samples) == (1, 1, 0, [])
    assert buf.model_sha is None
    # Nothing to flush yet -- and the counters survive the attempt.
    assert _flush_upload_buffer_to_pending(
        pending_dir=tmp_path, username="u", buf=buf, now_s=0.0,
    ) == (None, 0.0)
    assert list(tmp_path.iterdir()) == []
    assert (buf.games, buf.l) == (1, 1)
    # A row-bearing win, even under another model/difficulty, does not raise:
    # the rows-free game contradicts nothing in the shard.
    _buffer_add_completed_game(buf=buf, game_batch=_GB(rows=2, w=1), now_s=1.0,
                               model_sha="bb", model_step=2,
                               opponent_wdl_regret_limit=0.09, sf_nodes=600_000)
    assert (buf.games, buf.w, buf.l, buf.positions) == (2, 1, 1, 2)
    assert (buf.model_sha, buf.opponent_wdl_regret_limit) == ("bb", 0.09)
    # And a rows-free game joining a buffer with rows never trips the identity check.
    _buffer_add_completed_game(buf=buf, game_batch=_GB(rows=0, w=1), now_s=2.0,
                               model_sha="cc", model_step=3,
                               opponent_wdl_regret_limit=0.10, sf_nodes=700_000)
    assert (buf.games, buf.w, buf.positions) == (3, 2, 2)


def test_flushed_shard_meta_counts_the_rows_free_games(tmp_path) -> None:
    from chess_anti_engine.replay.shard import load_shard_arrays, shard_meta_violations

    stats, completed = _run()
    buf = _BufferedUpload()
    for b in completed:
        _buffer_add_completed_game(buf=buf, game_batch=b, now_s=0.0, model_sha="ab" * 32, model_step=7)
    path, _ = _flush_upload_buffer_to_pending(pending_dir=tmp_path, username="u", buf=buf, now_s=1.0)
    assert path is not None
    arrs, meta = load_shard_arrays(path)
    # What ingest turns into matching_w/d/l/games -- the PID input -- equals the
    # worker's local BatchStats, zero-row games included.
    assert (meta["wins"], meta["draws"], meta["losses"]) == (stats.w, stats.d, stats.l)
    assert meta["games"] == stats.games == 24
    assert int(arrs["x"].shape[0]) == meta["positions"] == stats.positions
    assert shard_meta_violations(meta, positions=int(arrs["x"].shape[0])) == []
    for key in ("zero_row_games", "zero_row_curriculum_games", "zero_row_pid_d"):
        assert int(meta["outcome_stats"].get(key, 0)) == int(stats.outcome_stats[key]) > 0, key


# ---- trial scoping (multi-trial tune/PBT; production has one trial) ----------

def _session(tmp_path, trial: str):
    """A bare WorkerSession wired for the completed-game callback and uploads."""
    import logging
    import threading
    from types import SimpleNamespace

    from chess_anti_engine.worker import WorkerSession

    session = object.__new__(WorkerSession)
    session.log = logging.getLogger("test.zero_row")
    session.model_sha, session.model_step = "ab" * 32, 1
    session.pending_dir = tmp_path
    session.leased_trial_id, session.fixed_trial_id = trial, ""
    session._resume_trial_id_active = trial  # the session snapshot
    session.trial_api_prefix = f"/v1/trials/{trial}"
    session.lease_id = "L1"
    session.args = SimpleNamespace(username="w", password="p", poll_seconds=0.0,
                                   upload_max_buffered_positions=0,
                                   upload_target_positions=10**9, upload_flush_seconds=0.0)
    session.last_successful_send_s = 0.0
    session.upload_buf = _BufferedUpload()
    session._upload_buf_lock = threading.Lock()
    session._pending_upload_lock = threading.Lock()
    session._completion_telemetry_lock = threading.Lock()
    session._completion_games = session._completion_positions = 0
    session._completion_callback_s = session._completion_upload_s = 0.0
    session._completion_by_thread = {}
    return session, WorkerSession


def _row_games(n: int = 2):
    _stats, completed = _run()
    return [b for b in completed if b.samples][:n]


def test_iii_a_counters_only_remainder_never_joins_another_trials_shard() -> None:
    buf = _BufferedUpload()
    _buffer_add_completed_game(buf=buf, game_batch=_GB(rows=0, l=1), now_s=0.0,
                               model_sha="aa", model_step=1, trial_id="trial_A")
    _buffer_add_completed_game(buf=buf, game_batch=_GB(rows=0, w=1), now_s=1.0,
                               model_sha="aa", model_step=1, trial_id="trial_A")
    assert (buf.games, buf.w, buf.l, buf.trial_id) == (2, 1, 1, "trial_A")
    _buffer_add_completed_game(buf=buf, game_batch=_GB(rows=2, w=1), now_s=2.0,
                               model_sha="bb", model_step=2, trial_id="trial_B")
    assert (buf.games, buf.w, buf.l, buf.positions, buf.trial_id) == (1, 1, 0, 2, "trial_B")


def test_iii_worker_two_trials_trial_b_first_shard_carries_none_of_trial_a(tmp_path, caplog) -> None:
    """A zero-row loss ends trial A's session (no rows, so no flush can carry
    it), and another finishes in the reassignment window (live lease already B,
    still A's game). B's first shard holds only B's game; A's two are dropped,
    COUNTED and logged."""
    import logging

    from chess_anti_engine.replay.shard import load_shard_arrays
    from chess_anti_engine.worker_buffer import dropped_cross_trial_games

    (b_game,) = _row_games(1)
    session, ws = _session(tmp_path, "trial_A")
    ws._on_completed_game(session, _GB(rows=0, l=1))
    session.leased_trial_id = "trial_B"
    ws._on_completed_game(session, _GB(rows=0, l=1))
    assert (session.upload_buf.games, session.upload_buf.trial_id) == (2, "trial_A")
    before = dropped_cross_trial_games()
    session._resume_trial_id_active = "trial_B"  # new session
    with caplog.at_level(logging.WARNING, logger="chess_anti_engine.worker_buffer"):
        ws._on_completed_game(session, b_game)
    after = dropped_cross_trial_games()
    assert (after["games"] - before["games"], after["l"] - before["l"]) == (2, 2)
    assert any("dropping 2 game(s)" in r.getMessage() for r in caplog.records)
    path, _ = _flush_upload_buffer_to_pending(pending_dir=tmp_path, username="w",
                                              buf=session.upload_buf, now_s=1.0, trial_id="trial_B")
    assert path is not None
    meta = load_shard_arrays(path)[1]
    assert meta["run_id"] == "trial_B"
    assert (meta["games"], meta["wins"], meta["draws"], meta["losses"]) == (
        b_game.games, b_game.w, b_game.d, b_game.l)


def test_iv_a_row_buffer_never_absorbs_another_trials_game() -> None:
    """The trial is part of the buffer identity: a surviving row buffer raises
    'metadata mismatch' (the callback then flushes it) instead of absorbing."""
    import pytest

    rows = _row_games(2)
    buf = _BufferedUpload()
    _buffer_add_completed_game(buf=buf, game_batch=rows[0], now_s=0.0,
                               model_sha="ab" * 32, model_step=1, trial_id="trial_A")
    for incoming in (rows[1], _GB(rows=0, l=1)):
        with pytest.raises(ValueError, match="model metadata mismatch"):
            _buffer_add_completed_game(buf=buf, game_batch=incoming, now_s=1.0,
                                       model_sha="ab" * 32, model_step=1, trial_id="trial_B")
    assert (buf.games, buf.l) == (1, rows[0].l)
    # The root (unleased) never conflicts: production moves between its one
    # trial and the root around every model swap.
    _buffer_add_completed_game(buf=buf, game_batch=rows[1], now_s=1.0,
                               model_sha="ab" * 32, model_step=1, trial_id=None)
    assert buf.games == 2


def test_iv_worker_callback_flushes_the_old_trials_buffer_on_mismatch(tmp_path) -> None:
    rows = _row_games(2)
    session, ws = _session(tmp_path, "trial_A")
    queued: list[tuple[str | None, int]] = []
    session._try_upload_pending_shards = lambda **_kw: queued.extend(
        (b.trial_id, b.games) for b, *_ in session._pending_buffer_flushes) or None
    ws._on_completed_game(session, rows[0])
    session._resume_trial_id_active = "trial_B"
    ws._on_completed_game(session, rows[1])
    assert queued == [("trial_A", 1)]
    assert (session.upload_buf.trial_id, session.upload_buf.games) == ("trial_B", 1)


def test_i_flush_then_switch_uploads_the_old_trials_buffer_under_its_own_lease(tmp_path) -> None:
    from types import SimpleNamespace

    from chess_anti_engine.replay.shard import load_shard_arrays

    rows = _row_games(1)
    session, ws = _session(tmp_path, "trial_A")
    session.server, session.worker_info, session._auth = "http://srv", {}, ("w", "p")
    ws._on_completed_game(session, rows[0])
    assert session.upload_buf.positions > 0
    seen: list[tuple[str, str, list[str]]] = []

    def fake_upload(**_kw):
        with session._pending_upload_lock:
            session._materialize_queued_buffers_locked()
        run_ids = [str(load_shard_arrays(p)[1].get("run_id")) for p in sorted(tmp_path.glob("*.zarr*"))
                   if not p.name.endswith(".elapsed_s")]
        seen.append((session.leased_trial_id, session.trial_api_prefix, run_ids))

    session._upload_pending_shards = fake_upload
    session._requests = SimpleNamespace(post=lambda *a, **k: SimpleNamespace(
        status_code=200,
        json=lambda: {"trial_id": "trial_B", "api_prefix": "/v1/trials/trial_B", "lease_id": "L2"}))
    assert ws._negotiate_lease(session)
    # Flushed and uploaded BEFORE the switch, still under A's lease and route.
    assert seen == [("trial_A", "/v1/trials/trial_A", ["trial_A"])]
    assert session.upload_buf.positions == 0
    assert session.leased_trial_id == "trial_B"


def test_i_a_buffer_flushed_under_another_trials_lease_is_dropped_and_counted(
        tmp_path, caplog) -> None:
    """Games that finish after the switch were played for the old trial: never
    written for the new trial, never parked in pending/ -- dropped, counted."""
    import logging

    from chess_anti_engine.worker_buffer import dropped_cross_trial_games

    (game,) = _row_games(1)
    buf = _BufferedUpload()
    _buffer_add_completed_game(buf=buf, game_batch=game, now_s=0.0,
                               model_sha="ab" * 32, model_step=1, trial_id="trial_A")
    before = dropped_cross_trial_games()
    with caplog.at_level(logging.WARNING, logger="chess_anti_engine.worker_buffer"):
        assert _flush_upload_buffer_to_pending(pending_dir=tmp_path, username="w", buf=buf,
                                               now_s=1.0, trial_id="trial_B") == (None, 0.0)
    after = dropped_cross_trial_games()
    assert (after["games"] - before["games"], after["rows"] - before["rows"]) == (1, game.positions)
    assert any("played for trial trial_A" in r.getMessage() for r in caplog.records)
    assert list(tmp_path.iterdir()) == []
    assert (buf.games, buf.positions) == (0, 0)


def test_ii_a_stranded_pending_shard_is_logged_once_then_deleted_after_the_bound(
        tmp_path, caplog) -> None:
    import logging
    import os

    from chess_anti_engine import worker as worker_mod

    (game,) = _row_games(1)
    buf = _BufferedUpload()
    _buffer_add_completed_game(buf=buf, game_batch=game, now_s=0.0,
                               model_sha="ab" * 32, model_step=1, trial_id="trial_A")
    path, _ = _flush_upload_buffer_to_pending(pending_dir=tmp_path, username="w", buf=buf,
                                              now_s=1.0, trial_id="trial_A")
    assert path is not None
    session, ws = _session(tmp_path, "trial_B")

    def no_post(*_a, **_k):
        raise AssertionError("a stranded shard must never be uploaded under another lease")

    from types import SimpleNamespace
    session._requests = SimpleNamespace(post=no_post)
    with caplog.at_level(logging.WARNING, logger="test.zero_row"):
        ws._upload_pending_shards_locked(session)
        ws._upload_pending_shards_locked(session)
    holds = [r for r in caplog.records if "belongs to trial trial_A" in r.getMessage()]
    assert len(holds) == 1
    assert path.exists()
    old = os.path.getmtime(path) - worker_mod.STRANDED_PENDING_MAX_AGE_S - 1
    os.utime(path, (old, old))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="test.zero_row"):
        ws._upload_pending_shards_locked(session)
    assert not path.exists()
    assert any(f"{game.positions} row(s) / 1 game(s) lost" in r.getMessage() for r in caplog.records)


def test_v_single_trial_uploads_exactly_what_an_unscoped_buffer_uploads(tmp_path) -> None:
    """One trial, every game incl. zero-row ones: the trial scoping changes
    nothing in the shard (arrays and meta) versus a buffer with no trial key."""
    from chess_anti_engine.replay.shard import load_shard_arrays

    _stats, completed = _run()
    assert any(not b.samples for b in completed)
    session, ws = _session(tmp_path / "scoped", "trial_00000")
    (tmp_path / "scoped").mkdir()
    for b in completed:
        ws._on_completed_game(session, b)
    ref = _BufferedUpload()
    for b in completed:
        _buffer_add_completed_game(buf=ref, game_batch=b, now_s=0.0,
                                   model_sha="ab" * 32, model_step=1)
    (tmp_path / "ref").mkdir()
    p1, _ = _flush_upload_buffer_to_pending(pending_dir=tmp_path / "scoped", username="w",
                                            buf=session.upload_buf, now_s=5.0, trial_id="trial_00000")
    p2, _ = _flush_upload_buffer_to_pending(pending_dir=tmp_path / "ref", username="w",
                                            buf=ref, now_s=5.0, trial_id="trial_00000")
    assert p1 is not None
    assert p2 is not None
    a1, m1 = load_shard_arrays(p1)
    a2, m2 = load_shard_arrays(p2)
    assert m1 == m2
    assert a1.keys() == a2.keys()
    for key in a1:
        np.testing.assert_array_equal(np.asarray(a1[key]), np.asarray(a2[key]))
