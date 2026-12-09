"""Bounded CPU coverage for the finite collector's optional Stockfish seat."""
from __future__ import annotations

import hashlib
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import chess
import numpy as np
import pytest

from chess_anti_engine.selfplay import play_batch
from chess_anti_engine.simple_rl.collect import CollectSettings, build_configs, validate_settings
from chess_anti_engine.stockfish.pool import StockfishPool
from chess_anti_engine.stockfish.uci import StockfishPV, StockfishResult
from tests.simple_rl_helpers import tiny_model

_ARCH = {"input_history_encoding": "lc0_root_legacy_meta", "input_extra_features": "v2_threats"}
_LINES = [f"{chess.STARTING_FEN} | {move}" for move in ("e2e4", "d2d4", "g1f3", "c2c4")]


class _CpuPool(StockfishPool):
    def __init__(self) -> None:  # pyright: ignore[reportMissingSuperCall]
        self.nodes = 8
        self.calls: list[tuple[str, int, bool]] = []
        self.syzygy_path = None

    def submit(self, fen: str, **kwargs: Any) -> Future:
        if kwargs.get("fresh"):
            self.calls.append((fen, kwargs["nodes"], kwargs["fresh"]))
        moves = sorted(m.uci() for m in chess.Board(fen).legal_moves)
        pvs = [StockfishPV(m, np.array([0.3, 0.4, 0.3]), cp=0) for m in moves[:2]]
        ready: Future = Future()
        ready.set_result(StockfishResult(bestmove_uci=moves[0], wdl=np.array([0.3, 0.4, 0.3]), pvs=pvs))
        return ready


def test_flags_binary_guard_and_legacy_default(tmp_path: Path) -> None:
    from scripts.simple_rl_loop import collect_settings, parser

    exe = tmp_path / "fake-stockfish"
    exe.write_bytes(b"fake")
    exe.chmod(0o700)
    sha = hashlib.sha256(b"fake").hexdigest()
    base = ["collect", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path), "--generation", "1"]
    old = collect_settings(parser().parse_args(base))
    assert not build_configs(old, _ARCH, tmp_path / "starts")["game"].doled_stockfish_half
    args = [*base, "--games", "12", "--collect-procs", "3", "--syzygy", "fake-tables",
            "--sf-path", str(exe), "--sf-nodes", "8", "--sf-opponent-half",
            "--sf-opponent-regret", "0.03", "--sf-opponent-sha256", sha]
    cfg = collect_settings(parser().parse_args(args))
    validate_settings(cfg)
    assert build_configs(cfg, _ARCH, tmp_path / "starts")["opponent"].wdl_regret_limit == 0.03
    with pytest.raises(ValueError, match="multiple of four"):
        validate_settings(replace(cfg, games=10))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_settings(replace(cfg, sf_opponent_sha256="0" * 64))


def test_real_play_batch_routes_stockfish_plies_without_network_policy(tmp_path: Path) -> None:
    pool = _CpuPool()
    starts = tmp_path / "starts.txt"
    starts.write_text("\n".join(_LINES) + "\n")
    # No real engines, table files or GPU. Here the finite-board cap scores
    # draws so sample retention is observable; the public flag requires Syzygy.
    settings = CollectSettings(games=4, sf_opponent_half=True, sf_opponent_regret=0.03,
                               sf_nodes=8, sims=8, max_plies=6)
    cfg = build_configs(settings, _ARCH, starts)

    def play(indices: list[int]):
        audited: list[Any] = []
        active = list(indices)
        rows, _ = play_batch(
            tiny_model(), device="cpu", rng=np.random.default_rng(5), stockfish=pool,
            games=min(2, len(active)), target_games=len(active),
            fen_dole_queue=[_LINES[i] for i in active], game_rng_base=55,
            doled_game_indices=active, on_game_provenance=audited.append, **cfg,
        )
        by_index = {indices[g.start.start_ordinal]: g for g in audited}
        return by_index, {g.game_id: [r for r in rows if r.game_id == g.game_id] for g in audited}

    games, rows = play([0, 1, 2, 3])
    assert [(games[i].start.is_selfplay, games[i].start.net_color) for i in range(4)] == [
        (True, chess.WHITE), (True, chess.BLACK), (False, chess.WHITE), (False, chess.BLACK),
    ]
    assert pool.calls
    assert all(nodes == 8 and fresh for _, nodes, fresh in pool.calls)
    assert len(pool.calls) == sum(sum(not r.has_policy for r in rows[games[i].game_id]) for i in (2, 3))
    for i in (2, 3):
        net_color = games[i].start.net_color
        samples = rows[games[i].game_id]
        assert any(r.has_policy for r in samples)
        assert any(not r.has_policy for r in samples)
        for row in samples:
            assert row.ply_index is not None
            assert bool(row.has_policy) == ((row.ply_index % 2 == 0) == net_color)
            if not row.has_policy:
                assert not np.any(row.policy_target)
                assert int(row.wdl_target) == 1
                assert row.search_wdl is None
                assert row.sf_wdl is None
    replay, _ = play([2, 3])
    for i in (2, 3):
        assert replay[i].start.net_color == games[i].start.net_color
        assert not replay[i].start.is_selfplay


@pytest.mark.parametrize(("color", "expected"), [(chess.WHITE, 0), (chess.BLACK, 2)])
def test_mixed_row_retains_outcome_from_its_own_side(color: bool, expected: int) -> None:
    from types import SimpleNamespace

    from chess_anti_engine.moves import POLICY_SIZE
    from chess_anti_engine.selfplay.config import GameConfig
    from chess_anti_engine.selfplay.finalize import _build_sf_refute_opp_sample
    from chess_anti_engine.selfplay.state import SelfplayState, _NetRecord

    neutral = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    rec = _NetRecord(np.zeros((146, 8, 8), dtype=np.float32), np.zeros(POLICY_SIZE, dtype=np.float32),
                     neutral, neutral, color, 10, False, 1.0, 1.0, 1.0)
    sample = _build_sf_refute_opp_sample(cast(SelfplayState, SimpleNamespace(game=GameConfig())), rec,
                                         result="1-0", game_id=1, is_selfplay_slot=False)
    assert sample.wdl_target == expected
    assert not sample.has_policy
    assert sample.is_network_turn
    assert sample.categorical_target is None
    assert sample.search_wdl is None
