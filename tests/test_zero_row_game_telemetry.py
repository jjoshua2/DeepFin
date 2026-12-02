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
