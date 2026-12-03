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


# ---- trial change (multi-trial tune/PBT; production has one trial) -----------

def _lease_server(tmp_path, available: list[str]):
    """A `requests` stand-in whose /v1/lease_trial runs the REAL server
    `assign_trial_lease` over a mutable list of published trials."""
    from types import SimpleNamespace

    from chess_anti_engine.server.lease import assign_trial_lease

    def post(url, *, json, **_kw):
        assert url.endswith("/v1/lease_trial")
        lease = assign_trial_lease(
            leases_root=tmp_path / "leases", username="w", worker_info=json.get("worker_info"),
            available_trials=list(available), manifest_loader=lambda _t: None,
            requested_lease_id=json.get("lease_id"), requested_trial_id=json.get("trial_id"),
        )
        return SimpleNamespace(status_code=200, json=lambda: lease)

    return SimpleNamespace(post=post)


def _session(tmp_path, available: list[str]):
    import logging
    import threading
    from types import SimpleNamespace

    from chess_anti_engine.worker import WorkerSession

    s = object.__new__(WorkerSession)
    s.log = logging.getLogger("test.zero_row")
    s.model_sha, s.model_step = "ab" * 32, 1
    s.pending_dir = tmp_path
    s.leased_trial_id, s.fixed_trial_id, s.lease_id = "", "", ""
    s.trial_api_prefix = "/v1"
    worker_info: dict[str, object] = {"worker_id": "w1"}
    s.server, s.worker_info, s._auth = "http://srv", worker_info, ("w", "p")
    s._requests = _lease_server(tmp_path, available)
    s.args = SimpleNamespace(username="w", password="p", poll_seconds=0.0,
                             upload_max_buffered_positions=0,
                             upload_target_positions=10**9, upload_flush_seconds=0.0)
    s.last_successful_send_s = 0.0
    s.upload_buf = _BufferedUpload()
    s._upload_buf_lock = threading.Lock()
    s._pending_upload_lock = threading.Lock()
    s._completion_telemetry_lock = threading.Lock()
    s._completion_games = s._completion_positions = 0
    s._completion_callback_s = s._completion_upload_s = 0.0
    s._completion_by_thread = {}
    assert WorkerSession._negotiate_lease(s)
    return s, WorkerSession


def _reassign(session, ws, available: list[str], new_trial: str) -> None:
    """Unpublish the current trial; the server REUSES the lease id for the new one."""
    old_lease = session.lease_id
    available[:] = [new_trial]
    assert ws._negotiate_lease(session)
    assert (session.leased_trial_id, session.lease_id) == (new_trial, old_lease)


def _shard(tmp_path, buf, trial: str):
    from chess_anti_engine.replay.shard import load_shard_arrays

    path, _ = _flush_upload_buffer_to_pending(pending_dir=tmp_path, username="w", buf=buf,
                                              now_s=5.0, trial_id=trial)
    assert path is not None
    return load_shard_arrays(path)


def _assert_same_shard(got, want) -> None:
    (a1, m1), (a2, m2) = got, want
    assert m1 == m2
    assert a1.keys() == a2.keys()
    for key in a1:
        np.testing.assert_array_equal(np.asarray(a1[key]), np.asarray(a2[key]))


def test_trial_change_drops_a_counters_only_remainder_on_the_real_lease_path(
        tmp_path, caplog) -> None:
    """Trial A's last game kept no row; A is unpublished and the server moves the
    lease to B. A's counters must not merge into B's first shard (non-stale in
    B's PID sample): dropped, counted, logged."""
    import logging

    from chess_anti_engine.worker_buffer import dropped_cross_trial_zero_row_games

    _stats, completed = _run()
    b_game = next(b for b in completed if b.samples)
    available = ["trial_a"]
    session, ws = _session(tmp_path / "w", available)
    (tmp_path / "w").mkdir(exist_ok=True)
    assert session.leased_trial_id == "trial_a"
    ws._on_completed_game(session, _GB(rows=0, l=1))
    _reassign(session, ws, available, "trial_b")
    before = dropped_cross_trial_zero_row_games()
    with caplog.at_level(logging.WARNING, logger="chess_anti_engine.worker_buffer"):
        ws._on_completed_game(session, b_game)
    after = dropped_cross_trial_zero_row_games()
    assert (after["games"] - before["games"], after["l"] - before["l"]) == (1, 1)
    assert any("dropping 1 zero-row game" in r.getMessage() for r in caplog.records)
    _arrs, meta = _shard(tmp_path / "w", session.upload_buf, session.leased_trial_id)
    assert meta["run_id"] == "trial_b"
    assert (meta["games"], meta["wins"], meta["draws"], meta["losses"]) == (
        b_game.games, b_game.w, b_game.d, b_game.l)


def test_trial_change_with_rows_in_the_buffer_uploads_exactly_what_main_uploads(tmp_path) -> None:
    """A row-bearing buffer at a trial change follows main: its rows -- and the
    zero-row counters riding with them -- upload to the new trial, judged by the
    existing model-sha staleness rule. Byte-identical to a buffer with no trial
    tracking fed the same games."""
    _stats, completed = _run()
    rows = [b for b in completed if b.samples]
    zero = next(b for b in completed if not b.samples)
    available = ["trial_a"]
    (tmp_path / "w").mkdir()
    session, ws = _session(tmp_path / "w", available)
    ws._on_completed_game(session, rows[0])
    ws._on_completed_game(session, zero)
    _reassign(session, ws, available, "trial_b")
    ws._on_completed_game(session, rows[1])
    ref = _BufferedUpload()
    for b in (rows[0], zero, rows[1]):
        _buffer_add_completed_game(buf=ref, game_batch=b, now_s=0.0,
                                   model_sha="ab" * 32, model_step=1)
    (tmp_path / "ref").mkdir()
    _assert_same_shard(_shard(tmp_path / "w", session.upload_buf, "trial_b"),
                       _shard(tmp_path / "ref", ref, "trial_b"))


def test_single_trial_uploads_exactly_what_an_untracked_buffer_uploads(tmp_path) -> None:
    """One trial, every game incl. zero-row ones, and the root lease a
    single-trial worker passes through around a model swap: nothing changes."""
    _stats, completed = _run()
    # Zero-row games first, so the root lease meets a counters-only buffer.
    completed = [b for b in completed if not b.samples] + [b for b in completed if b.samples]
    assert len(completed) == 24
    assert not completed[0].samples
    assert not completed[1].samples
    available = ["trial_00000"]
    (tmp_path / "w").mkdir()
    session, ws = _session(tmp_path / "w", available)
    for i, b in enumerate(completed):
        session.leased_trial_id = "" if i == 1 else "trial_00000"  # _sync_model clears it
        ws._on_completed_game(session, b)
    session.leased_trial_id = "trial_00000"
    ref = _BufferedUpload()
    for b in completed:
        _buffer_add_completed_game(buf=ref, game_batch=b, now_s=0.0,
                                   model_sha="ab" * 32, model_step=1)
    (tmp_path / "ref").mkdir()
    _assert_same_shard(_shard(tmp_path / "w", session.upload_buf, "trial_00000"),
                       _shard(tmp_path / "ref", ref, "trial_00000"))
