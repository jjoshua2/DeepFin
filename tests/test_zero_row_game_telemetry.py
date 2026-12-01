"""A finished game that keeps no row must not vanish from the upload silently.

`finalize_game` delivers a game's counters (its W/D/L for the PID, its
outcome_stats) only through the CompletedGameBatch it emits, and it emits one
only when the game kept at least one row. With playout-capped fast plies dropped
(production `record_fast_ply_value: false`), a short game can keep none, and the
ingest-side `matching_w/d/l` -- the PID's sample -- never hears of it. This pins
that such games are COUNTED (`zero_row_*` outcome keys) and that their
outcome_stats ride the next emitted batch, while the uploaded W/D/L itself is
deliberately unchanged (moving it would move the PID: an owner decision).
"""
from __future__ import annotations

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


def _uploaded(completed: list[CompletedGameBatch], key: str) -> int:
    return sum(int(b.outcome_stats.get(key, 0)) for b in completed)


def test_zero_row_games_are_counted_and_reconcile_the_pid_gap() -> None:
    stats, completed = _run()
    local = stats.outcome_stats
    up_w = sum(b.w for b in completed)
    up_d = sum(b.d for b in completed)
    up_l = sum(b.l for b in completed)
    # The fixture really produces zero-row games (else this test is vacuous).
    assert len(completed) < stats.games
    assert local.get("zero_row_games", 0) == stats.games - len(completed)
    # The PID gap is exactly the zero-row PID games, outcome by outcome.
    assert stats.w - up_w == local.get("zero_row_pid_w", 0)
    assert stats.d - up_d == local.get("zero_row_pid_d", 0)
    assert stats.l - up_l == local.get("zero_row_pid_l", 0)
    # Behaviour pinned, not changed: the uploaded W/D/L still excludes them.
    assert up_w + up_d + up_l == len(completed)


def test_zero_row_counts_reach_the_upload_without_double_counting() -> None:
    stats, completed = _run()
    local = stats.outcome_stats
    zero_local = int(local["zero_row_games"])
    zero_up = _uploaded(completed, "zero_row_games")
    # Carried by the NEXT emitted batch, so only zero-row games finished after
    # the last emitted one can still be missing.
    assert 1 <= zero_up <= zero_local
    # Each game is counted once locally (no re-merge into state.stats) ...
    assert local["opening_start_games"] == stats.games
    # ... and once at most in the upload: emitted games plus carried zero-row games.
    assert _uploaded(completed, "opening_start_games") == len(completed) + zero_up
