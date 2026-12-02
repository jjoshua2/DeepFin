"""A finished game that keeps no row must not vanish from the upload silently.

`finalize_game` delivers a game's counters (its W/D/L for the PID, its
outcome_stats) only through the CompletedGameBatch it emits, and it emits one
only when the game kept at least one row. With playout-capped fast plies dropped
(production `record_fast_ply_value: false`), a short game can keep none, and the
ingest-side `matching_w/d/l` -- the PID's sample -- never hears of it (#1597).

Pinned here: such games are COUNTED (`zero_row_*` keys), the process-level
counters they drained (`pending_outcome_stats`, `action_decode_fallbacks`) ride
the next emitted batch, and EVERY other uploaded key -- the per-source keys and
the W/D/L -- is identical to the pre-change upload (moving those would change
what `matching_*` and existing result.json readings mean).
"""
from __future__ import annotations

import numpy as np
import pytest

from chess_anti_engine.selfplay import finalize as finalize_mod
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

_NEW_KEYS = ("zero_row_",)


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


def _existing_keys(batch: CompletedGameBatch) -> dict[str, int]:
    return {k: v for k, v in batch.outcome_stats.items() if not k.startswith(_NEW_KEYS)}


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


def test_existing_uploaded_keys_are_identical_to_the_pre_change_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stats, completed = _run()
    zero_up = _uploaded(completed, "zero_row_games")
    assert 1 <= zero_up <= int(stats.outcome_stats["zero_row_games"])
    # The pre-change upload: same games (telemetry draws no RNG), no zero-row note.
    monkeypatch.setattr(finalize_mod, "_note_zero_row_game", lambda *a, **k: None)
    _, baseline = _run()
    assert len(baseline) == len(completed)
    assert [_existing_keys(b) for b in completed] == [_existing_keys(b) for b in baseline]
    assert [(b.w, b.d, b.l, b.games, b.positions) for b in completed] == [
        (b.w, b.d, b.l, b.games, b.positions) for b in baseline
    ]
    # Per-source keys still count exactly the emitted games, once.
    assert _uploaded(completed, "opening_start_games") == len(completed)
    assert stats.outcome_stats["opening_start_games"] == stats.games


def test_drained_process_counters_survive_a_zero_row_game(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One decode fallback "happens" before every finalize, so every finalized
    # game drains exactly one. Without the carry, the ones drained by zero-row
    # games are lost.
    monkeypatch.setattr(finalize_mod, "drain_decode_fallback_count", lambda: 1)
    stats, completed = _run()
    zero_local = int(stats.outcome_stats["zero_row_games"])
    zero_up = _uploaded(completed, "zero_row_games")
    trailing = zero_local - zero_up  # zero-row games after the last emitted batch
    assert stats.outcome_stats["action_decode_fallbacks"] == stats.games
    assert _uploaded(completed, "action_decode_fallbacks") == stats.games - trailing
