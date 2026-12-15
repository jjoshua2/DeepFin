"""Bounded CPU coverage for the finite collector's optional Stockfish seat."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import Future
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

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
        self.labels: list[tuple[str, int]] = []
        self.syzygy_path = None

    def submit(self, fen: str, **kwargs: Any) -> Future:
        if kwargs.get("fresh"):
            self.calls.append((fen, kwargs["nodes"], kwargs["fresh"]))
        else:
            self.labels.append((fen, kwargs["nodes"]))
        moves = sorted(m.uci() for m in chess.Board(fen).legal_moves)
        pvs = [StockfishPV(m, np.array([0.3, 0.4, 0.3]), cp=0) for m in moves[:2]]
        ready: Future = Future()
        ready.set_result(StockfishResult(bestmove_uci=moves[0], wdl=np.array([0.3, 0.4, 0.3]), pvs=pvs, nodes=9))
        return ready

    def close(self) -> None:
        pass


def test_flags_binary_guard_and_legacy_default(tmp_path: Path) -> None:
    from scripts.simple_rl_loop import collect_settings, parser

    exe = tmp_path / "fake-stockfish"
    exe.write_bytes(b"fake")
    exe.chmod(0o700)
    sha = hashlib.sha256(b"fake").hexdigest()
    base = ["collect", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path), "--generation", "1"]
    old = collect_settings(parser().parse_args(base))
    assert build_configs(old, _ARCH, tmp_path / "starts")["game"].doled_stockfish_one_in is None
    args = [*base, "--games", "12", "--collect-procs", "3", "--syzygy", "fake-tables",
            "--sf-path", str(exe), "--sf-opponent-nodes", "8", "--sf-opponent-half",
            "--sf-opponent-regret", "0.03", "--sf-opponent-sha256", sha]
    cfg = collect_settings(parser().parse_args(args))
    validate_settings(cfg)
    assert build_configs(cfg, _ARCH, tmp_path / "starts")["opponent"].wdl_regret_limit == 0.03
    assert build_configs(cfg, _ARCH, tmp_path / "starts")["game"].sf_move_nodes == 8
    assert cfg.sf_nodes == 1
    assert not cfg.sf_opponent_pid
    assert not cfg.sf_opponent_value_rows
    assert not cfg.sf_opponent_pid_nodes
    adaptive = collect_settings(parser().parse_args(
        [*args, "--sf-opponent-pid", "--sf-opponent-pid-nodes", "--sf-opponent-pid-target", ".6",
         "--sf-opponent-block-games", "4", "--sf-opponent-value-rows"],
    ))
    assert (adaptive.sf_opponent_pid, adaptive.sf_opponent_pid_nodes, adaptive.sf_opponent_value_rows) == (
        True, True, True,
    )
    assert (adaptive.sf_opponent_pid_target, adaptive.sf_opponent_block_games) == (0.6, 4)
    with pytest.raises(ValueError, match="multiple of 4 games per collect process"):
        validate_settings(replace(cfg, games=10))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_settings(replace(cfg, sf_opponent_sha256="0" * 64))
    from chess_anti_engine.simple_rl.reference import settings_diff

    with pytest.raises(ValueError, match="old half-share Stockfish collect"):
        settings_diff({"config": {"settings": {"sf_opponent_half": True}}}, cfg)


def test_real_play_batch_routes_stockfish_plies_without_network_policy(tmp_path: Path) -> None:
    labels, opponent = _CpuPool(), _CpuPool()
    labels.nodes = 1
    starts = tmp_path / "starts.txt"
    starts.write_text("\n".join(_LINES) + "\n")
    # No real engines, table files or GPU. Here the finite-board cap scores
    # draws so sample retention is observable; the public flag requires Syzygy.
    settings = CollectSettings(games=4, sf_opponent_one_in=2, sf_opponent_regret=0.03,
                               sf_opponent_nodes=8, sims=8, max_plies=6)

    def play(indices: list[int], *, value_rows: bool = False, mixed: bool = True):
        cfg = build_configs(replace(settings, sf_opponent_one_in=2 if mixed else None, sf_opponent_value_rows=value_rows), _ARCH, starts)
        audited: list[Any] = []
        active = list(indices)
        rows, _ = play_batch(
            tiny_model(), device="cpu", rng=np.random.default_rng(5), stockfish=labels,
            curriculum_stockfish=opponent,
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
    assert labels.labels
    assert not labels.calls
    assert not opponent.labels
    assert opponent.calls
    assert all(nodes == 8 and fresh for _, nodes, fresh in opponent.calls)
    def p1_fens(gs: list[Any]) -> set[str]:
        from chess_anti_engine.moves import index_to_move

        fens = set()
        for g in gs:
            board = chess.Board(g.start.start_fen)
            for move in g.played_move_indices:
                board.push(index_to_move(move, board))
                fens.add(board.fen())
        return fens

    # Only queries from the pure games, excluding non-strict terminal adjudication.
    pure_fens = p1_fens([games[0], games[1]])
    expected_labels = sorted((fen, nodes) for fen, nodes in labels.labels if fen in pure_fens and nodes == 1)
    assert expected_labels
    assert any(fen not in pure_fens and nodes == 1 for fen, nodes in labels.labels)
    labels.labels.clear()
    play([0, 1], mixed=False)
    assert sorted((fen, nodes) for fen, nodes in labels.labels if nodes == 1) == expected_labels
    assert all(r.has_policy and not r.played_by_stockfish for samples in rows.values() for r in samples)

    opponent.calls.clear()
    with_rows, rows = play([0, 1, 2, 3], value_rows=True)
    assert all(games[i].played_move_indices == with_rows[i].played_move_indices for i in games)
    assert len(opponent.calls) == sum(sum(not r.has_policy for r in rows[games[i].game_id]) for i in (2, 3))
    for i in (2, 3):
        net_color = games[i].start.net_color
        samples = rows[games[i].game_id]
        assert any(r.has_policy for r in samples)
        assert any(not r.has_policy for r in samples)
        for row in samples:
            assert row.ply_index is not None
            assert bool(row.has_policy) == ((row.ply_index % 2 == 0) == net_color)
            assert row.played_by_stockfish == (not row.has_policy)
            if not row.has_policy:
                assert float(row.policy_target.sum()) == 1.0
                assert int(row.wdl_target) == 1
                assert row.search_wdl is None
                assert row.sf_wdl is None
    replay, _ = play([2, 3])
    for i in (2, 3):
        assert replay[i].start.net_color == games[i].start.net_color
        assert not replay[i].start.is_selfplay


@pytest.mark.parametrize(("color", "expected"), [(chess.WHITE, 0), (chess.BLACK, 2)])
def test_mixed_row_retains_outcome_from_its_own_side(color: bool, expected: int) -> None:
    from chess_anti_engine.moves import POLICY_SIZE
    from chess_anti_engine.selfplay.config import GameConfig
    from chess_anti_engine.selfplay.finalize import _build_sf_refute_opp_sample
    from chess_anti_engine.selfplay.state import SelfplayState, _NetRecord

    neutral = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    rec = _NetRecord(np.zeros((146, 8, 8), dtype=np.float32), np.zeros(POLICY_SIZE, dtype=np.float32),
                     neutral, neutral, color, 10, False, 1.0, 1.0, 1.0)
    state = object.__new__(SelfplayState)
    state.game = GameConfig()
    sample = _build_sf_refute_opp_sample(state, rec, result="1-0", game_id=1, is_selfplay_slot=False)
    assert sample.wdl_target == expected
    assert not sample.has_policy
    assert sample.is_network_turn
    assert sample.played_by_stockfish
    assert sample.categorical_target is None
    assert sample.search_wdl is None


def test_delayed_stockfish_reply_does_not_spend_the_step_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chess_anti_engine.selfplay import manager, stockfish_turn

    class DelayedPool(_CpuPool):
        def submit(self, fen: str, **kwargs: Any) -> Future:
            return deferred if not deferred.done() else super().submit(fen, **kwargs)

    delayed = DelayedPool()
    deferred: Future = Future()
    ready = _CpuPool().submit(chess.STARTING_FEN, fresh=True, nodes=8).result()
    polls = 0

    def wait(futures: Any, *, timeout: float, **kwargs: Any) -> Any:
        nonlocal polls
        assert timeout == 0.25
        polls += 1
        if polls == 40:  # ten simulated seconds of 250 ms scheduler waits
            deferred.set_result(ready)
        return original_wait(futures, timeout=0, **kwargs)

    original_wait = manager.wait
    monkeypatch.setattr(manager, "wait", wait)
    monkeypatch.setattr(stockfish_turn, "wait", wait)
    starts = tmp_path / "starts.txt"
    starts.write_text(chess.STARTING_FEN + "\n")
    settings = CollectSettings(games=1, sf_opponent_one_in=2, sf_opponent_nodes=8,
                               sf_opponent_regret=0.03, sims=8, max_plies=8)
    cfg = build_configs(settings, _ARCH, starts)
    _, stats = play_batch(
        tiny_model(), device="cpu", rng=np.random.default_rng(5), stockfish=_CpuPool(),
        curriculum_stockfish=delayed, games=1, target_games=1, fen_dole_queue=[chess.STARTING_FEN],
        game_rng_base=55, doled_game_indices=[3], **cfg,
    )
    assert polls >= 40
    assert stats.games == 1


def test_stockfish_reply_order_preserves_the_next_network_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chess_anti_engine.selfplay import manager, stockfish_turn

    waiting: dict[Future, Any] = {}
    batches: list[tuple[int, ...]] = []
    audited: list[Any] = []
    original_wait = manager.wait
    original_turn = manager.run_network_turn

    class DeferredPool(_CpuPool):
        def submit(self, fen: str, **kwargs: Any) -> Future:
            future: Future = Future()
            waiting[future] = super().submit(fen, **kwargs).result()
            return future

    def wait(futures: Any, **_kwargs: Any) -> Any:
        for future in futures:
            if future in waiting:
                future.set_result(waiting.pop(future))
                break  # only one reply arrives per poll
        return original_wait(futures, timeout=0)

    def record_batch(state: Any, indices: list[int], **kwargs: Any) -> None:
        batches.append(tuple(state.slot_dole_index[i] for i in indices))
        original_turn(state, indices, **kwargs)

    monkeypatch.setattr(manager, "wait", wait)
    monkeypatch.setattr(stockfish_turn, "wait", wait)
    monkeypatch.setattr(manager, "run_network_turn", record_batch)
    starts = tmp_path / "starts.txt"
    starts.write_text("\n".join(_LINES) + "\n")
    cfg = build_configs(CollectSettings(games=4, sf_opponent_one_in=2, sf_opponent_nodes=8,
                                        sf_opponent_regret=.03, sims=8, max_plies=8), _ARCH, starts)

    def play(pool: _CpuPool) -> tuple[list[tuple[int, ...]], list[Any]]:
        batches.clear()
        audited.clear()
        play_batch(
            tiny_model(), device="cpu", rng=np.random.default_rng(5), stockfish=_CpuPool(),
            curriculum_stockfish=pool, games=4, target_games=4, fen_dole_queue=list(_LINES),
            game_rng_base=55, doled_game_indices=[0, 1, 2, 3], on_game_provenance=audited.append, **cfg,
        )
        return list(batches), list(audited)

    assert play(_CpuPool()) == play(DeferredPool())


def _collect_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> tuple[Any, ...]:
    from chess_anti_engine.simple_rl import collect
    from tests.simple_rl_helpers import save_tiny_checkpoint
    from tests.test_simple_rl_resign import _LINES as openings

    exe = tmp_path / "fake-stockfish"
    exe.write_bytes(b"fake")
    exe.chmod(0o700)
    checkpoint = save_tiny_checkpoint(tmp_path / "actor.pt")
    train = tmp_path / "train.jsonl"
    train.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": line}) + "\n"
                             for i, line in enumerate(openings)))
    opts: dict[str, Any] = {
        "games": 8, "concurrency": 2, "max_plies": 12, "sims": 8, "book_mix": (1.0,),
        "rows_per_shard": 4, "sf_opponent_one_in": 2, "sf_opponent_nodes": 8, "sf_opponent_regret": 0.03,
        "sf_opponent_block_games": 2, "sf_path": str(exe), "syzygy": "test-tables",
        "sf_opponent_sha256": hashlib.sha256(b"fake").hexdigest(),
    }
    settings = CollectSettings(**{**opts, **overrides})
    monkeypatch.setattr(collect, "_open_stockfish", lambda _settings, **_kw: _CpuPool())
    monkeypatch.setattr(collect, "build_configs",
                        lambda s, arch, starts: build_configs(replace(s, syzygy=None), arch, starts))
    return settings, checkpoint, train


def _receipts(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (path / "games.jsonl").read_text().splitlines()]


def _assert_uci_bestmoves(games: list[dict[str, Any]], train: Path, legal_index: int) -> None:
    opening_lines = {row["id"]: row["line"] for row in map(json.loads, train.read_text().splitlines())}
    for game in games:
        fen, moves = opening_lines[game["opening_id"]].split(" | ")
        board = chess.Board(fen)
        for move in moves.split():
            board.push_uci(move)
        stockfish_turn = chess.BLACK if game["deepfin_color"] == "white" else chess.WHITE
        assert game["stockfish_moves"]
        assert all(m["rank"] == 1 and m["regret"] == 0.0 and m["eligible_moves"] == 1
                   for m in game["stockfish_moves"])
        for move in game["uci"]:
            if board.turn == stockfish_turn:
                assert move == sorted(m.uci() for m in board.legal_moves)[legal_index]
            board.push_uci(move)


def test_one_in_validation_and_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl.reference import settings_diff
    from scripts.simple_rl_loop import collect_settings, parser

    base = ["collect", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path), "--generation", "1"]
    default = collect_settings(parser().parse_args(base))
    assert default.sf_opponent_one_in is None
    assert not default.sf_opponent_no_train_rows
    with pytest.raises(SystemExit):
        parser().parse_args([*base, "--sf-opponent-one-in", "1.5"])
    with pytest.raises(SystemExit):
        parser().parse_args([*base, "--sf-opponent-one-in", "2", "--sf-opponent-half"])
    settings, _, _ = _collect_fixture(
        tmp_path, monkeypatch, games=3840, collect_procs=6, sf_opponent_one_in=10,
    )
    validate_settings(settings)
    parsed = collect_settings(parser().parse_args([*base, "--sf-opponent-one-in", "10", "--sf-opponent-no-train-rows"]))
    assert parsed.sf_opponent_one_in == 10
    assert parsed.sf_opponent_no_train_rows
    for overrides, error in [
        ({"sf_opponent_one_in": 0}, "integer >= 1"),
        ({"sf_opponent_one_in": -1}, "integer >= 1"),
        ({"games": 3860}, "positive multiple of 20 games per collect process"),
        ({"sf_opponent_block_games": 3}, "positive and even"),
        ({"sf_opponent_no_train_rows": True, "sf_opponent_value_rows": True}, "mutually exclusive"),
    ]:
        with pytest.raises(ValueError, match=error):
            validate_settings(replace(settings, **overrides))
    with pytest.raises(ValueError, match="require --sf-opponent-one-in"):
        validate_settings(replace(default, sf_opponent_no_train_rows=True))

    prior = json.loads(json.dumps(asdict(default)))
    del prior["sf_opponent_one_in"], prior["sf_opponent_no_train_rows"]
    manifest = {"config": {"settings": prior}}
    assert settings_diff(manifest, default) == {}
    assert set(settings_diff(manifest, replace(default, sf_opponent_no_train_rows=True))) == {"sf_opponent_no_train_rows"}


def test_pid_tuning_flags_reach_controller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl.collect import build_stockfish_controller
    from chess_anti_engine.simple_rl.reference import settings_diff
    from scripts.simple_rl_loop import check_run_config, collect_settings, parser

    fixed, _, _ = _collect_fixture(tmp_path, monkeypatch)
    base = ["collect", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path), "--generation", "1",
            "--sf-opponent-pid", "--sf-opponent-regret", "0.2"]
    tuned_args = [*base, "--sf-opponent-pid-max-step", "0.08", "--sf-opponent-pid-ema-alpha", "0.5",
                  "--sf-opponent-pid-emergency-ease-step", "0.02"]
    parse = parser().parse_args
    legacy = parse(base)
    args = parse(tuned_args)
    pid = build_stockfish_controller(collect_settings(args))
    assert pid is not None
    won = pid.observe(wins=384, draws=0, losses=0)
    assert won.wdl_regret_after == pytest.approx(0.16)  # First ordinary step is half the cap.
    assert won.ema_winrate == 0.75
    lost = pid.observe(wins=0, draws=0, losses=384)
    assert lost.regret_diag is not None
    assert lost.regret_diag.reason == "airbag"
    # The fitted recovery exceeds the configured .02 minimum.
    assert lost.regret_diag.predicted_value is not None
    assert lost.wdl_regret_after == pytest.approx(lost.regret_diag.predicted_value)
    assert 0.18 < lost.wdl_regret_after < 0.24

    # A larger emergency floor must still reach the real controller.
    stronger = build_stockfish_controller(collect_settings(parse([*tuned_args[:-1], "0.05"])))
    assert stronger is not None
    stronger.observe(wins=384, draws=0, losses=0)
    assert stronger.observe(wins=0, draws=0, losses=384).wdl_regret_after == pytest.approx(0.21)

    default_keys = {"sf_opponent_pid_max_step", "sf_opponent_pid_ema_alpha", "sf_opponent_pid_emergency_ease_step"}
    check_run_config(legacy, tmp_path)
    path = tmp_path / "run_config.json"
    original = path.read_bytes()
    # Defaults are written like every other setting: one record shape whatever the values.
    recorded = json.loads(original)["settings"]
    assert {key: recorded[key] for key in default_keys} == {
        "sf_opponent_pid_max_step": 0.01, "sf_opponent_pid_ema_alpha": 0.03,
        "sf_opponent_pid_emergency_ease_step": 0.01}
    explicit_defaults = [*base, "--sf-opponent-pid-max-step", "0.01", "--sf-opponent-pid-ema-alpha", "0.03",
                         "--sf-opponent-pid-emergency-ease-step", "0.01"]
    check_run_config(parse(explicit_defaults), tmp_path)
    assert path.read_bytes() == original
    with pytest.raises(SystemExit, match="run settings differ"):
        check_run_config(args, tmp_path)
    old_settings = collect_settings(legacy)
    old = {k: v for k, v in asdict(old_settings).items() if k not in default_keys}
    manifest = {"config": {"settings": json.loads(json.dumps(old))}}
    assert settings_diff(manifest, old_settings) == {}
    assert set(settings_diff(manifest, collect_settings(args))) == default_keys

    for key, maximum in [("max_step", 0.2), ("ema_alpha", 1.0), ("emergency_ease_step", 0.2)]:
        flag = "--sf-opponent-pid-" + key.replace("_", "-")
        field = "sf_opponent_pid_" + key
        for invalid in [0.0, -0.1, maximum + 0.001, float("inf"), float("nan")]:
            with pytest.raises(ValueError, match=flag):
                validate_settings(replace(fixed, sf_opponent_pid=True, **{field: invalid}))
        validate_settings(replace(fixed, sf_opponent_pid=True, **{field: maximum}))
        with pytest.raises(ValueError, match="require --sf-opponent-pid"):
            validate_settings(replace(fixed, **{field: maximum}))


def test_default_pid_trajectory_matches_previous_constructor() -> None:
    from chess_anti_engine.simple_rl.collect import build_stockfish_controller
    from chess_anti_engine.stockfish.pid import DifficultyPID

    previous = DifficultyPID(
        initial_nodes=5000, initial_wdl_regret=0.2, target_winrate=0.5,
        wdl_regret_min=0.0, min_nodes=1000, max_nodes=50000, regret_safety_floor=0.5,
        min_games_between_adjust=60, min_games_for_adjust=60,
        regret_max_step=0.01, ema_alpha=0.03, regret_emergency_ease_step=0.01,
    )
    current = build_stockfish_controller(CollectSettings(games=3840, sf_opponent_pid=True, sf_opponent_regret=0.2))
    assert current is not None
    for wins, draws, losses in [(100, 20, 0), (90, 25, 5), (40, 60, 20),
                                (60, 0, 60), (0, 0, 20), (0, 5, 115), (95, 5, 20)]:
        assert current.observe(wins=wins, draws=draws, losses=losses) == previous.observe(
            wins=wins, draws=draws, losses=losses,
        )
        assert current.state_dict() == previous.state_dict()


def test_one_in_ten_single_block_updates_once_and_restores_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chess_anti_engine.simple_rl import collect
    from chess_anti_engine.simple_rl.common import read_manifest
    from chess_anti_engine.stockfish.pid import DifficultyPID, PIDUpdate

    # Divide the 3840-game roster by 32, preserving six processes and 2N groups.
    settings, checkpoint, train = _collect_fixture(
        tmp_path, monkeypatch, games=120, collect_procs=6, sf_opponent_one_in=10, sf_opponent_block_games=12,
        sf_opponent_pid=True, sf_opponent_pid_target=0.9, sf_opponent_pid_max_step=0.04,
        sf_opponent_pid_ema_alpha=0.5, sf_opponent_pid_emergency_ease_step=0.02,
        max_plies=6, concurrency=10, rows_per_shard=160, sf_opponent_no_train_rows=True,
    )
    rounds = []
    calls = []
    observe = DifficultyPID.observe

    def run_procs(specs: list[collect.ProcSpec]) -> list[dict[str, Any]]:
        rounds.append({s.proc: (s.block, s.game_indices) for s in specs})
        return [collect._play_proc(s) for s in specs]

    def record(self: DifficultyPID, *, wins: int, draws: int, losses: int, force: bool = False) -> PIDUpdate:
        calls.append((wins, draws, losses))
        return observe(self, wins=wins, draws=draws, losses=losses, force=force)

    monkeypatch.setattr(collect, "_run_procs", run_procs)
    monkeypatch.setattr(DifficultyPID, "observe", record)
    parent_state = parent_ref = None
    for generation in (1, 2):
        gen = tmp_path / f"gen_{generation:04d}" / "collect"
        collect.collect_generation(gen_dir=gen, generation=generation, checkpoint=checkpoint,
                                   train_jsonl=train, settings=settings)
        assert len(rounds) == len(calls) == generation
        assert rounds[-1] == {p: (0, tuple(range(p * 20, (p + 1) * 20))) for p in range(6)}
        assert calls[-1] == (0, 12, 0)
        summary = json.loads((gen / "stockfish_opponent.json").read_bytes())
        assert summary["games_assigned"] == summary["games_finished"] == 12
        block, = summary["blocks"]
        assert (block["first_game_index"], block["end_game_index_exclusive"], block["adjusted"]) == (0, 120, True)
        controller = summary["controller"]
        assert controller["regret_max_step"] == 0.04
        assert controller["ema_alpha"] == 0.5
        assert controller["regret_emergency_ease_step"] == 0.02
        assert block["regret"] == pytest.approx(0.03 + 0.02 * (generation - 1))
        assert controller["state"]["wdl_regret"] == pytest.approx(0.03 + 0.02 * generation)
        manifest = read_manifest(gen)
        assert manifest is not None
        for name in ("max_step", "ema_alpha", "emergency_ease_step"):
            key = "sf_opponent_pid_" + name
            assert manifest["config"]["settings"][key] == getattr(settings, key)
        if parent_state is not None:
            assert controller["start_state"] == parent_state
            assert manifest["inputs"]["stockfish_controller_parent"] == parent_ref
        parent_state = controller["state"]
        parent_ref = manifest["outputs"]["stockfish_opponent"]


def test_half_cli_alias_seals_identical_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numcodecs.blosc as blosc

    from chess_anti_engine.replay import shard
    from chess_anti_engine.simple_rl.common import read_manifest, sha256_tree
    from scripts import simple_rl_loop as loop

    settings, actor, train = _collect_fixture(tmp_path, monkeypatch)
    save = shard.save_local_shard_arrays

    def save_deterministic(path: Path, *, arrs: Any, meta: Any) -> Path:
        previous = blosc.set_nthreads(1)
        try:
            return save(path, arrs=arrs, meta=replace(meta, generated_at_unix=1))
        finally:
            blosc.set_nthreads(previous)

    monkeypatch.setattr(shard, "save_local_shard_arrays", save_deterministic)
    args = [
        "--openings-dir", str(train.parent), "--init-checkpoint", str(actor), "--device", "cpu",
        "--games", "4", "--concurrency", "2", "--sims", "8", "--max-plies", "8", "--book-mix", "1",
        "--syzygy", "test-tables", "--sf-path", settings.sf_path, "--sf-opponent-sha256", settings.sf_opponent_sha256,
        "--sf-opponent-regret", "0", "--sf-opponent-block-games", "2",
    ]

    paths = []
    manifests = []
    for spelling in (["--sf-opponent-half"], ["--sf-opponent-one-in", "2"]):
        run_dir = tmp_path / spelling[0].removeprefix("--")
        assert loop.main(["collect", "--generation", "1", "--run-dir", str(run_dir), *args, *spelling]) == 0
        path = run_dir / "gen_0001" / "collect"
        paths.append(path)
        manifest = read_manifest(path)
        assert manifest is not None
        manifests.append(manifest)
    half, one_in_two = paths
    for artifact in ("starts.txt", "games.jsonl", "stockfish_opponent.json", "shards"):
        assert sha256_tree(half / artifact) == sha256_tree(one_in_two / artifact), artifact
    assert manifests[0]["config"]["settings"] == manifests[1]["config"]["settings"]
    assert manifests[0]["config"]["settings"]["sf_opponent_one_in"] == 2
    assert manifests[0]["config"]["dataclasses"]["game"] == manifests[1]["config"]["dataclasses"]["game"]
    summary = json.loads((half / "stockfish_opponent.json").read_text())
    assert summary["schema_version"] == summary["blocks"][0]["meter"]["schema_version"] == 3
    assert summary["games_scored"] == 2
    assert summary["handicaps"] == [{"nodes": 5000, "regret": 0.0, "multipv": 4}]
    games = [g for g in _receipts(half) if g["stockfish_opponent"]]
    assert len(games) == 2
    _assert_uci_bestmoves(games, train, 0)


def test_one_in_ten_block_roster_pid_and_meter_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl import collect

    settings, actor, train = _collect_fixture(
        tmp_path, monkeypatch, games=80, collect_procs=2,
        sf_opponent_one_in=10, sf_opponent_block_games=6, sf_opponent_pid=True, sf_opponent_pid_target=0.9,
        max_plies=6, concurrency=10, rows_per_shard=160, sf_opponent_multipv=40,
    )
    assignments: list[dict[int, tuple[int, ...]]] = []

    def run_procs(specs: list[collect.ProcSpec]) -> list[dict[str, Any]]:
        assignments.append({s.proc: s.game_indices for s in specs})
        return [collect._play_proc(s) for s in specs]

    monkeypatch.setattr(collect, "_run_procs", run_procs)
    paths = []
    for meter_only in (False, True):
        path = tmp_path / str(meter_only) / "gen_0001" / "collect"
        paths.append(path)
        collect.collect_generation(gen_dir=path, generation=1, checkpoint=actor, train_jsonl=train,
                                   settings=replace(settings, sf_opponent_no_train_rows=meter_only))
    full, meter_only_path = paths
    assert assignments == [
        {0: (*range(20), *range(40, 60)), 1: tuple(range(20, 40))}, {1: tuple(range(60, 80))},
    ] * 2
    assert (full / "stockfish_opponent.json").read_bytes() == (meter_only_path / "stockfish_opponent.json").read_bytes()
    summary = json.loads((full / "stockfish_opponent.json").read_text())
    assert (summary["games_assigned"], summary["games_finished"], summary["games_unresolved"]) == (8, 8, 0)
    assert [b["end_game_index_exclusive"] for b in summary["blocks"]] == [60, 80]
    assert [b["meter"]["games_assigned"] for b in summary["blocks"]] == [6, 2]
    assert [b["meter"]["games_finished"] for b in summary["blocks"]] == [6, 2]
    assert [b["meter"]["games_unresolved"] for b in summary["blocks"]] == [0, 0]
    assert [b["meter"]["score_se"] for b in summary["blocks"]] == [0.0, 0.0]
    assert [b["regret"] for b in summary["blocks"]] == [0.03, 0.04]
    assert [b["adjusted"] for b in summary["blocks"]] == [True, False]
    assert summary["controller"]["state"]["games_since_adjust"] == 0
    assert summary["handicaps"] == [{"nodes": 8, "regret": r, "multipv": 40} for r in (0.03, 0.04)]
    assert summary["score"] == 0.5
    assert summary["score_se"] == 0.0
    for b in summary["blocks"]:
        assert b["multipv"] == 40
        assert b["meter"]["played_rank"]["count"] == b["meter"]["moves"] > 0
        assert b["meter"]["played_regret"]["count"] == b["meter"]["moves"]
    receipts = _receipts(full)
    assert sorted(int(g["game_index"]) for g in receipts) == list(range(80))
    sf_games = [g for g in receipts if g["stockfish_opponent"]]
    assert {g["game_index"]: g["deepfin_color"] for g in sf_games} == {
        i: color for base in range(0, 80, 20) for i, color in [(base + 18, "white"), (base + 19, "black")]
    }
    assert all(g["rows"] > 0 for g in sf_games)
    sf_mask = np.asarray([g["game_id"] for g in sf_games])
    arr_full, meta_full = collect.load_generation_rows(full)
    arr_meter, meta_meter = collect.load_generation_rows(meter_only_path)
    pure_rows = ~np.isin(meta_full["game_id"], sf_mask)
    assert not pure_rows.all()
    assert not meta_full["played_by_stockfish"].any()
    assert not np.isin(meta_meter["game_id"], sf_mask).any()
    assert set(arr_meter) <= set(arr_full)
    for key, rows in arr_meter.items():
        expected_rows = arr_full[key] if key.startswith("_") else arr_full[key][pure_rows]
        np.testing.assert_array_equal(rows, expected_rows, err_msg=key)
    for key, rows in meta_meter.items():
        np.testing.assert_array_equal(rows, meta_full[key][pure_rows], err_msg=key)
    expected = [{**g, **({"rows": 0, "tb_policy_rows": 0} if g["stockfish_opponent"] else {})} for g in receipts]
    assert _receipts(meter_only_path) == expected


_OBSERVED_ROOT = {"cp": (12, None), "tablebase": (-19754, None), "mate": (None, -3)}


def _observed_kind(board: chess.Board) -> str:
    return ("cp", "tablebase", "mate")[board.legal_moves.count() % 3]


class _ObservedPool(_CpuPool):
    """The UCI bestmove is PV 2 on a stale lower score (PV 1 0.50, PV 2 0.49);
    per-row depths, mixed on positions with an even legal count; a root score
    kind keyed by the position (``_observed_kind``)."""

    def submit(self, fen: str, **kwargs: Any) -> Future:
        reply = super().submit(fen, **kwargs)
        result = reply.result()
        board = chess.Board(fen)
        mixed = board.legal_moves.count() % 2 == 0
        if len(result.pvs) > 1:
            result.pvs[0].depth = 3
            result.pvs[1].depth = 2 if mixed else 3
            result.pvs[1].wdl = np.array([0.29, 0.4, 0.31])
            result.bestmove_uci = result.pvs[1].move_uci
        result.cp, result.mate = _OBSERVED_ROOT[_observed_kind(board)]
        return reply


def _stockfish_replies(game: dict[str, Any], train: Path) -> list[tuple[chess.Board, str]]:
    """(position, move played) for each Stockfish reply of a receipt, in order."""
    opening_lines = {row["id"]: row["line"] for row in map(json.loads, train.read_text().splitlines())}
    fen, moves = opening_lines[game["opening_id"]].split(" | ")
    board = chess.Board(fen)
    for move in moves.split():
        board.push_uci(move)
    stockfish_turn = chess.BLACK if game["deepfin_color"] == "white" else chess.WHITE
    replies = []
    for move in game["uci"]:
        if board.turn == stockfish_turn:
            replies.append((board.copy(), move))
        board.push_uci(move)
    return replies


def test_stockfish_value_rows_store_the_pre_move_legal_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chess_anti_engine.moves import move_to_index_for_encoding
    from chess_anti_engine.simple_rl import collect

    settings, actor, train = _collect_fixture(tmp_path, monkeypatch, games=4, max_plies=6,
                                              sf_opponent_value_rows=True)
    gen = tmp_path / "gen_0001" / "collect"
    collect.collect_generation(gen_dir=gen, generation=1, checkpoint=actor, train_jsonl=train, settings=settings)
    rows, meta = collect.load_generation_rows(gen, keys=("has_policy", "legal_mask", "has_legal_mask"))
    expected = {
        (game["game_id"], board.ply()): {move_to_index_for_encoding(m, board) for m in board.legal_moves}
        for game in _receipts(gen) if game["stockfish_opponent"]
        for board, _ in _stockfish_replies(game, train)
    }
    indices = np.flatnonzero(meta["played_by_stockfish"])
    assert len(indices) == len(expected) > 0
    for i in indices:
        assert not rows["has_policy"][i]
        assert rows["has_legal_mask"][i]
        key = (int(meta["game_id"][i]), int(meta["ply_index"][i]))
        assert set(np.flatnonzero(rows["legal_mask"][i])) == expected.pop(key)


@pytest.mark.parametrize("regret", [0.0, 0.03])
def test_reply_records_bestmove_legal_moves_depths_and_score_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, regret: float,
) -> None:
    from chess_anti_engine.simple_rl import collect

    settings, checkpoint, train = _collect_fixture(tmp_path, monkeypatch, sf_opponent_regret=regret)
    monkeypatch.setattr(collect, "_open_stockfish", lambda _settings, **_kw: _ObservedPool())
    gen = tmp_path / "gen_0001" / "collect"
    collect.collect_generation(gen_dir=gen, generation=1, checkpoint=checkpoint, train_jsonl=train, settings=settings)
    summary = json.loads((gen / "stockfish_opponent.json").read_text())
    games = [g for g in _receipts(gen) if g["stockfish_opponent"]]
    moves = []
    for game in games:
        replies = _stockfish_replies(game, train)
        assert len(replies) == len(game["stockfish_moves"]) > 0
        for (board, played), m in zip(replies, game["stockfish_moves"], strict=True):
            bestmove = sorted(mv.uci() for mv in board.legal_moves)[1]
            mixed = board.legal_moves.count() % 2 == 0
            assert m["played_is_bestmove"] == (played == bestmove)
            assert m["bestmove_forced"] == (regret == 0.0)
            assert m["legal_moves"] == board.legal_moves.count()
            assert (m["pv_depth_min"], m["pv_depth_max"], m["mixed_depth"]) == ((2, 3, True) if mixed else (3, 3, False))
            assert m["root_score_kind"] == _observed_kind(board)
            assert (m["root_cp"], m["root_mate"]) == _OBSERVED_ROOT[_observed_kind(board)]
            assert m["last_info_nodes"] == 9
            assert "searched_nodes" not in m
            moves.append(m)
    n = len(moves)
    assert {m["mixed_depth"] for m in moves} == {True, False}
    assert summary["played_is_bestmove_rate"] == pytest.approx(sum(m["played_is_bestmove"] for m in moves) / n)
    assert summary["mixed_depth_rate"] == pytest.approx(sum(m["mixed_depth"] for m in moves) / n)
    assert summary["root_score_kind"] == dict(Counter(m["root_score_kind"] for m in moves))
    assert summary["mate_or_tablebase_rate"] == pytest.approx(
        sum(m["root_score_kind"] != "cp" for m in moves) / n)
    assert summary["single_legal_move_rate"] == 0.0
    assert summary["last_info_nodes"]["count"] == summary["last_info_nodes_multi_legal"]["count"] == n
    # cp 12 is the only non-losing root the pool reports.
    non_losing = [m for m in moves if m["root_score_kind"] == "cp"]
    assert 0 < len(non_losing) < n
    assert summary["losing_root_rate"] == pytest.approx(1 - len(non_losing) / n)
    assert summary["last_info_nodes_multi_legal_non_losing"]["count"] == len(non_losing)
    if regret == 0.0:
        # The stale-score bestmove is rank 2 and still the move played.
        assert summary["played_rank"]["histogram"] == {"2": n}
        assert summary["played_is_bestmove_rate"] == summary["bestmove_forced_played_is_bestmove_rate"] == 1.0
        assert summary["bestmove_forced_moves"] == n
        assert all(b["meter"]["bestmove_forced_played_is_bestmove_rate"] == 1.0 for b in summary["blocks"])
    else:
        assert {m["played_is_bestmove"] for m in moves} == {True, False}
        assert summary["bestmove_forced_moves"] == 0
        assert summary["bestmove_forced_played_is_bestmove_rate"] is None


def _meter_move(**fields: Any) -> dict[str, Any]:
    return {"usable_pvs": 2, "eligible_moves": 1, "bestmove_fallback": False, "rank": 1, "regret": 0.0,
            "requested_nodes": 50, "last_info_nodes": 50, "played_is_bestmove": True, "bestmove_forced": False,
            "legal_moves": 20, "pv_depth_min": 4, "pv_depth_max": 4, "mixed_depth": False,
            "root_score_kind": "cp", "root_cp": 12, "root_mate": None, **fields}


def test_losing_root_share_and_non_losing_node_statistics() -> None:
    from chess_anti_engine.simple_rl.stockfish_opponent import LOSING_ROOT_CP, stockfish_summary

    moves = [
        _meter_move(root_cp=-500, last_info_nodes=3000),  # losing, at the threshold
        _meter_move(root_cp=-499, last_info_nodes=5001),
        _meter_move(root_cp=None, root_mate=-2, root_score_kind="mate", last_info_nodes=1200),  # losing
        _meter_move(root_cp=None, root_mate=3, root_score_kind="mate", last_info_nodes=5003),
        _meter_move(root_cp=-19754, root_score_kind="tablebase", last_info_nodes=900),  # losing
        _meter_move(root_cp=19998, root_score_kind="tablebase", last_info_nodes=5004),
        _meter_move(root_cp=100, legal_moves=1, last_info_nodes=400),
        _meter_move(root_cp=None, root_score_kind=None, last_info_nodes=5002),
    ]
    game = {"result": "1-0", "deepfin_color": "white", "stockfish_opponent": True, "stockfish_moves": moves}
    summary = stockfish_summary([game], assigned=1)
    assert LOSING_ROOT_CP == -500
    assert summary["losing_root_rate"] == 3 / 8
    assert summary["last_info_nodes_multi_legal_non_losing"] == {
        "mean": 5002.5, "count": 4, "histogram": {"5001": 1, "5003": 1, "5004": 1, "5002": 1}}


def test_meter_shares_and_multi_legal_node_statistics() -> None:
    from chess_anti_engine.simple_rl.stockfish_opponent import SUMMARY_SCHEMA_VERSION, stockfish_summary

    moves = [
        _meter_move(last_info_nodes=10, legal_moves=1, root_score_kind="mate"),
        _meter_move(last_info_nodes=40, played_is_bestmove=False, mixed_depth=True),
        _meter_move(last_info_nodes=60, bestmove_forced=True, root_score_kind="tablebase"),
        _meter_move(last_info_nodes=None, bestmove_forced=True, root_score_kind=None),
    ]
    game = {"result": "1-0", "deepfin_color": "white", "stockfish_opponent": True, "stockfish_moves": moves}
    summary = stockfish_summary([game], assigned=1)
    assert summary["schema_version"] == SUMMARY_SCHEMA_VERSION == 3
    assert "searched_nodes" not in summary
    assert summary["last_info_nodes"] == {"mean": 110 / 3, "count": 3, "histogram": {"10": 1, "40": 1, "60": 1}}
    assert summary["last_info_nodes_multi_legal"] == {"mean": 50.0, "count": 2, "histogram": {"40": 1, "60": 1}}
    assert summary["single_legal_move_rate"] == 0.25
    assert summary["played_is_bestmove_rate"] == 0.75
    assert summary["bestmove_forced_moves"] == 2
    assert summary["bestmove_forced_played_is_bestmove_rate"] == 1.0
    assert summary["mixed_depth_rate"] == 0.25
    assert summary["root_score_kind"] == {"mate": 1, "cp": 1, "tablebase": 1, "None": 1}
    assert summary["mate_or_tablebase_rate"] == 0.5
    moves[2]["played_is_bestmove"] = False
    assert stockfish_summary([game], assigned=1)["bestmove_forced_played_is_bestmove_rate"] == 0.5


def test_pv_depths_cover_only_the_rows_used_as_candidates() -> None:
    from chess_anti_engine.moves.encode import uci_to_policy_index
    from chess_anti_engine.selfplay.stockfish_turn import _collect_sf_pv_candidates, _used_pv_depths

    wdl = np.array([0.3, 0.4, 0.3])
    res = StockfishResult(bestmove_uci="e2e4", wdl=wdl, pvs=[
        StockfishPV("e2e4", wdl, cp=20, depth=7),
        StockfishPV("d2d4", wdl, cp=10, depth=6),
        StockfishPV("e2e5", wdl, cp=0, depth=2),  # illegal: not a candidate
        StockfishPV("g1f3", None, depth=3),  # no score: not a candidate
    ])
    legal = {uci_to_policy_index(m.uci(), chess.WHITE) for m in chess.Board().legal_moves}
    cand_idxs, _ = _collect_sf_pv_candidates(res, _turn=chess.WHITE, legal_set=legal)
    assert len(cand_idxs) == 2
    assert _used_pv_depths(res, cand_idxs, chess.WHITE) == [7, 6]


def test_root_score_kind_reads_the_stockfish_tablebase_band() -> None:
    from chess_anti_engine.selfplay.stockfish_turn import _root_score_kind

    def kind(cp: int | None = None, mate: int | None = None) -> str | None:
        return _root_score_kind(StockfishResult(bestmove_uci="e2e4", wdl=None, pvs=[], cp=cp, mate=mate))

    assert [kind(cp) for cp in (0, 19753, -19753, 19754, -19754, 20000, -20000)] == [
        "cp", "cp", "cp", "tablebase", "tablebase", "tablebase", "tablebase"]
    assert kind(mate=3) == kind(mate=-1) == "mate"
    assert kind() is None


def test_node_controller_continues_exactly_across_generations(tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl.collect import build_stockfish_controller
    from chess_anti_engine.simple_rl.common import input_ref, write_manifest
    from chess_anti_engine.simple_rl.stockfish_opponent import SUMMARY, restore_controller

    settings = CollectSettings(games=128, sf_opponent_pid=True, sf_opponent_regret=0.0,
                               sf_opponent_pid_nodes=True, sf_opponent_block_games=64)
    continuous = build_stockfish_controller(settings)
    resumed = build_stockfish_controller(settings)
    assert continuous is not None
    assert resumed is not None
    for wins in (39, 35):
        continuous.observe(wins=wins, draws=0, losses=64 - wins)
    assert continuous.nodes_lever.value == 5512.5
    assert continuous.nodes == 5513

    previous = tmp_path / "gen_0001" / "collect"
    previous.mkdir(parents=True)
    controller = {"node_lever": True, "state": continuous.state_dict()}
    (previous / SUMMARY).write_text(json.dumps({"controller": controller}))
    write_manifest(previous, stage="collect", config={"settings": asdict(settings)}, inputs={},
                   outputs={"stockfish_opponent": input_ref(previous / SUMMARY)}, counts={}, seeds={},
                   extra={"generation": 1})
    restore_controller(resumed, tmp_path / "gen_0002" / "collect", 2, enable_nodes=True)

    # The integer budgets initially agree even after a lossy restore. The
    # different fit inputs can change the selected step several blocks later.
    for wins in (30, 39, 30, 33, 32):
        continuous.observe(wins=wins, draws=0, losses=64 - wins)
        resumed.observe(wins=wins, draws=0, losses=64 - wins)
        assert resumed.nodes == continuous.nodes
    assert resumed.state_dict() == continuous.state_dict()


def test_controller_restores_from_a_sealed_schema_2_summary(tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl.collect import build_stockfish_controller
    from chess_anti_engine.simple_rl.common import input_ref, write_manifest
    from chess_anti_engine.simple_rl.stockfish_opponent import SUMMARY, restore_controller

    settings = CollectSettings(games=4, sf_opponent_pid=True, sf_opponent_regret=0.03)
    sealed = build_stockfish_controller(settings)
    assert sealed is not None
    sealed.observe(wins=0, draws=0, losses=40)
    previous = tmp_path / "gen_0001" / "collect"
    previous.mkdir(parents=True)
    # A schema-2 summary: ``searched_nodes``, none of the schema-3 fields.
    nodes = {"mean": 5001.0, "count": 1, "histogram": {"5001": 1}}
    meter = {"schema_version": 2, "moves": 1, "searched_nodes": nodes, "requested_nodes": nodes}
    (previous / SUMMARY).write_text(json.dumps({**meter, "blocks": [{"block": 0, "meter": meter}], "controller": {
        "target_score": sealed.target, "node_lever": False, "start_state": None, "state": sealed.state_dict(),
        "regret_max_step": sealed.regret_lever.max_step, "ema_alpha": sealed.alpha,
        "regret_emergency_ease_step": sealed.regret_lever.emergency_ease_step}}))
    write_manifest(previous, stage="collect", config={"settings": {"sf_opponent_pid": True}}, inputs={},
                   outputs={"stockfish_opponent": input_ref(previous / SUMMARY)}, counts={}, seeds={},
                   extra={"generation": 1})
    pid = build_stockfish_controller(settings)
    assert pid is not None
    assert pid.state_dict() != sealed.state_dict()
    parent = restore_controller(pid, tmp_path / "gen_0002" / "collect", 2, enable_nodes=False)
    assert parent == input_ref(previous / SUMMARY)
    assert pid.state_dict() == sealed.state_dict()


def test_meter_score_uses_resolved_game_scores_and_sample_se() -> None:
    from chess_anti_engine.simple_rl.stockfish_opponent import stockfish_summary

    games = [
        {"result": result, "deepfin_color": color, "stockfish_opponent": sf, "stockfish_moves": []}
        for result, color, sf in [("1-0", "white", True), ("1/2-1/2", "black", True), ("1-0", "black", True),
                                  ("*", "white", True), ("1-0", None, False)]
    ]
    summary = stockfish_summary(games, assigned=4)
    assert (summary["games_assigned"], summary["games_finished"], summary["games_unresolved"]) == (4, 4, 1)
    assert summary["games_scored"] == 3
    assert summary["deepfin_wdl_by_color"] == {
        "white": {"wins": 1, "draws": 0, "losses": 0, "unresolved": 1},
        "black": {"wins": 0, "draws": 1, "losses": 1, "unresolved": 0},
    }
    assert summary["score"] == 0.5
    assert summary["score_se"] == pytest.approx(np.std([1.0, 0.5, 0.0], ddof=1) / np.sqrt(3))
    assert stockfish_summary(games[:1], assigned=1)["score_se"] is None
    empty = stockfish_summary(games[3:], assigned=1)
    assert empty["score"] is empty["score_se"] is None


def test_calibration_cli_seals_zero_rows_and_uses_uci_bestmove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chess_anti_engine.simple_rl import collect
    from chess_anti_engine.simple_rl.common import read_manifest, sha256_file, sha256_tree
    from scripts.simple_rl_loop import main

    class BestmovePool(_CpuPool):
        def submit(self, fen: str, **kwargs: Any) -> Future:
            reply = super().submit(fen, **kwargs)
            result = reply.result()
            # Equal-WDL alternatives, with the UCI bestmove distinct from PV[0].
            result.bestmove_uci = result.pvs[1].move_uci
            return reply

    settings, actor, train = _collect_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(collect, "_open_stockfish", lambda _settings, **_kw: BestmovePool())
    run_dir = tmp_path / "run"
    args = [
        "--run-dir", str(run_dir), "--openings-dir", str(train.parent), "--init-checkpoint", str(actor),
        "--device", "cpu", "--games", "4", "--concurrency", "2", "--sims", "8", "--max-plies", "8",
        "--book-mix", "1", "--syzygy", "test-tables", "--sf-path", settings.sf_path,
        "--sf-opponent-sha256", settings.sf_opponent_sha256, "--sf-opponent-one-in", "1",
        "--sf-opponent-no-train-rows", "--sf-opponent-regret", "0.0", "--sf-opponent-block-games", "4",
    ]
    with pytest.raises(SystemExit, match="use the collect subcommand"):
        main(["run", "--generations", "1", *args])
    assert not run_dir.exists()
    argv = ["collect", "--generation", "1", *args]
    assert main(argv) == 0
    assert main(argv) == 0  # A sealed calibration is reusable through the stage entry point.
    path = run_dir / "gen_0001" / "collect"
    manifest = read_manifest(path)
    assert manifest is not None
    assert manifest["inputs"]["checkpoint"]["sha256"] == sha256_file(actor)
    assert manifest["counts"]["games"] == 4
    assert manifest["counts"]["rows"] == manifest["counts"]["shards"] == 0
    assert manifest["outputs"]["stockfish_opponent"]["sha256"] == sha256_file(path / "stockfish_opponent.json")
    assert manifest["outputs"]["shards"]["sha256"] == sha256_tree(path / "shards")
    assert list((path / "shards").iterdir()) == []
    games = _receipts(path)
    assert sorted(g["deepfin_color"] for g in games) == ["black", "black", "white", "white"]
    assert all(game["stockfish_opponent"] and game["rows"] == 0 for game in games)
    _assert_uci_bestmoves(games, train, 1)


def test_switches_off_collect_keeps_selfplay_and_opening_colors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chess_anti_engine import selfplay
    from chess_anti_engine.replay.shard import load_shard_arrays
    from chess_anti_engine.selfplay.provenance import GameProvenance
    from chess_anti_engine.simple_rl import collect
    from tests.simple_rl_helpers import save_tiny_checkpoint

    lines = [_LINES[0], _LINES[1], f"{_LINES[2]} d7d5", f"{_LINES[3]} e7e5"]
    expected_colors = {}
    for line in lines:
        fen, moves = line.split(" | ")
        board = chess.Board(fen)
        for move in moves.split():
            board.push_uci(move)
        expected_colors[board.fen()] = board.turn
    train = tmp_path / "train.jsonl"
    train.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": line}) + "\n"
                             for i, line in enumerate(lines)))

    completed: list[GameProvenance] = []

    def record_play(*args: Any, on_game_provenance: Any, **kwargs: Any) -> Any:
        # Switches-off receipts omit the seat, so inspect the real completion callback.
        def record_game(audit: GameProvenance) -> None:
            completed.append(audit)
            on_game_provenance(audit)

        return play_batch(*args, on_game_provenance=record_game, **kwargs)

    monkeypatch.setattr(selfplay, "play_batch", record_play)
    monkeypatch.setattr(collect, "_open_stockfish", lambda _settings: _CpuPool())
    checkpoint = save_tiny_checkpoint(tmp_path / "actor.pt")
    gen = tmp_path / "gen_0001" / "collect"
    settings = CollectSettings(games=len(lines), concurrency=2, max_plies=8, sims=8, book_mix=(1.0,))
    collect.collect_generation(gen_dir=gen, generation=1, checkpoint=checkpoint, train_jsonl=train, settings=settings)

    assert len(completed) == len(lines)
    assert all(g.start.is_selfplay for g in completed)
    assert {g.start.start_fen: g.start.net_color for g in completed} == expected_colors
    shards = sorted((gen / "shards").glob("shard_*.zarr"))
    assert shards
    for shard in shards:
        arrays, _ = load_shard_arrays(shard)
        assert "played_by_stockfish" not in arrays
        with np.load(shard.with_suffix(".meta.npz")) as sidecar:
            assert "played_by_stockfish" not in sidecar.files


def test_continuous_curriculum_uses_worker_pool_without_fresh_search(tmp_path: Path) -> None:
    from chess_anti_engine.selfplay.opening import OpeningConfig
    from chess_anti_engine.selfplay.state import CompletedGameBatch, SelfplayState

    class WorkerPool(_CpuPool):
        def submit(self, fen: str, **kwargs: Any) -> Future:
            assert "fresh" not in kwargs
            return super().submit(fen, **kwargs)

    stockfish = WorkerPool()
    completed: list[CompletedGameBatch] = []

    def check_state(state: SelfplayState) -> None:
        assert state.stockfish is stockfish
        assert state.curriculum_stockfish is None

    cfg = build_configs(CollectSettings(games=2, sims=8, max_plies=6), _ARCH, tmp_path / "unused")
    cfg["game"] = replace(cfg["game"], selfplay_fraction=0.0)
    cfg["opening"] = OpeningConfig()
    play_batch(
        tiny_model(), device="cpu", rng=np.random.default_rng(5), stockfish=stockfish, games=2,
        stop_fn=lambda: bool(completed), on_game_complete=completed.append, on_state_ready=check_state, **cfg,
    )
    assert completed
    assert all(g.curriculum_games == 1 for g in completed)
    # The Black network seat gets a Stockfish move at the initial position.
    assert (chess.STARTING_FEN, stockfish.nodes) in stockfish.labels


def test_handicap_summary_counts_fallback_single_and_realized_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chess_anti_engine.simple_rl import collect

    class VariedPool(_CpuPool):
        def submit(self, fen: str, **kwargs: Any) -> Future:
            future = super().submit(fen, **kwargs)
            result = future.result()
            phase = len(self.calls) % 3
            if phase == 0:
                result.pvs.clear()
            elif phase == 1:
                result.pvs[1].wdl = np.array([0.1, 0.4, 0.5])
            else:
                result.pvs[1].wdl = np.array([0.28, 0.4, 0.32])
            return future

    settings, checkpoint, train = _collect_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(collect, "_open_stockfish", lambda _settings, **_kw: VariedPool())
    gen = tmp_path / "gen_0001" / "collect"
    collect.collect_generation(gen_dir=gen, generation=1, checkpoint=checkpoint, train_jsonl=train, settings=settings)
    summary = json.loads((gen / "stockfish_opponent.json").read_text())
    assert summary["schema_version"] == 3
    assert summary["games_assigned"] == summary["games_finished"] == 4
    games = [g for g in _receipts(gen) if g["stockfish_opponent"]]
    assert all(g["pid_eligible"] and g["opening_source"] == "fenlist" for g in games)
    moves = [m for game in games for m in game["stockfish_moves"]]
    assert all(m["requested_nodes"] == 8 and m["last_info_nodes"] == 9 for m in moves)
    assert all(m["rank"] is None and m["regret"] is None and m["usable_pvs"] == 0
               for m in moves if m["bestmove_fallback"])
    assert any(m["rank"] == 2 and m["regret"] == pytest.approx(0.02) for m in moves)
    assert 0 < summary["single_eligible_move_rate"] < 1
    assert 0 < summary["bestmove_fallback_rate"] < 1
    assert summary["bestmove_fallback_rate"] == pytest.approx(sum(m["usable_pvs"] == 0 for m in moves) / len(moves))
    assert summary["played_rank"]["count"] == sum(m["usable_pvs"] > 0 for m in moves)


@pytest.mark.parametrize("one_in", [2, 3])
def test_controller_resume_replays_incomplete_block_and_inherits_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one_in: int,
) -> None:
    from chess_anti_engine.simple_rl import collect
    from scripts.simple_rl_collect_gates import content_digest

    settings, checkpoint, train = _collect_fixture(
        tmp_path, monkeypatch, games=8 * one_in, collect_procs=2, sf_opponent_block_games=4,
        sf_opponent_one_in=one_in,
        sf_opponent_pid=True, sf_opponent_pid_target=0.9, sf_opponent_value_rows=True,
    )

    def run(name: str, generation: int = 1) -> Path:
        path = tmp_path / name / f"gen_{generation:04d}" / "collect"
        collect.collect_generation(gen_dir=path, generation=generation, checkpoint=checkpoint,
                                   train_jsonl=train, settings=settings)
        return path

    monkeypatch.setattr(collect, "_run_procs", lambda specs: [collect._play_proc(s) for s in specs])
    full = run("full")

    def kill(specs: Any) -> list[dict[str, Any]]:
        if specs[0].block == 1:
            collect._play_proc(specs[0])
            specs[1].proc_dir.mkdir(parents=True)
            (specs[1].proc_dir / "games.jsonl").write_text("torn receipt")
            raise InterruptedError
        return [collect._play_proc(s) for s in reversed(specs)]

    monkeypatch.setattr(collect, "_run_procs", kill)
    with pytest.raises(InterruptedError):
        run("interrupted")
    monkeypatch.setattr(collect, "_run_procs", lambda specs: [collect._play_proc(s) for s in reversed(specs)])
    resumed = run("interrupted")
    assert (resumed / "games.jsonl").read_bytes() == (full / "games.jsonl").read_bytes()
    assert content_digest(resumed)["content_sha256"] == content_digest(full)["content_sha256"]
    summary = json.loads((resumed / "stockfish_opponent.json").read_text())
    assert summary == json.loads((full / "stockfish_opponent.json").read_text())
    assert [b["regret"] for b in summary["blocks"]] == [0.03, 0.04]
    assert [b["nodes"] for b in summary["blocks"]] == [8, 8]
    assert [b["score"] for b in summary["blocks"]] == [.5, .5]
    assert summary["controller"]["target_score"] == 0.9
    # The seal names the dynamics in force even at their defaults (consumers verify them from here).
    assert {key: summary["controller"][key] for key in ("regret_max_step", "ema_alpha", "regret_emergency_ease_step")} == {
        "regret_max_step": 0.01, "ema_alpha": 0.03, "regret_emergency_ease_step": 0.01}
    later = json.loads((run("interrupted", generation=2) / "stockfish_opponent.json").read_text())
    assert later["controller"]["start_state"] == summary["controller"]["state"]
    assert later["blocks"][0]["regret"] == summary["controller"]["state"]["wdl_regret"]

    from chess_anti_engine.simple_rl.stockfish_opponent import restore_controller

    enable_nodes = collect.build_stockfish_controller(replace(settings, sf_opponent_pid_nodes=True))
    assert enable_nodes is not None
    restore_controller(enable_nodes, resumed.parent.parent / "gen_0002" / "collect", 2, enable_nodes=True)
    assert enable_nodes.wdl_regret == later["controller"]["start_state"]["wdl_regret"]
    assert not enable_nodes.state_dict()["regret_stage_complete"]


def test_controller_restore_refuses_previous_union(tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl.collect import build_stockfish_controller
    from chess_anti_engine.simple_rl.common import UNION, input_ref, write_manifest
    from chess_anti_engine.simple_rl.stockfish_opponent import restore_controller

    previous = tmp_path / "gen_0001" / "collect"
    (previous / "shards").mkdir(parents=True)
    (previous / "games.jsonl").touch()
    (previous / "starts.txt").touch()
    write_manifest(
        previous, stage="collect", config={"settings": {"sf_opponent_pid": True}}, inputs={},
        outputs={"games": input_ref(previous / "games.jsonl"), "shards": input_ref(previous / "shards"),
                 "starts": input_ref(previous / "starts.txt")},
        counts={}, seeds={}, extra={"generation": 1, UNION: {"sources": [{}, {}], "primary": 0}},
    )
    pid = build_stockfish_controller(CollectSettings(games=4, sf_opponent_pid=True, sf_opponent_regret=0.03))
    assert pid is not None
    with pytest.raises(ValueError, match=r"is a union and has no single controller state\. Continue from a single collect"):
        restore_controller(pid, tmp_path / "gen_0002" / "collect", 2, enable_nodes=False)


def test_controller_reaches_exactly_zero_regret_without_float_residue() -> None:
    """From 0.05 the steps go .01 -> .005 -> 0: the last one must be 0.0, not 5e-18. Zero regret is tested
    by equality where the engine's best move is played, and by <= where the node stage begins."""
    from chess_anti_engine.simple_rl.collect import build_stockfish_controller

    for start in (0.05, 0.07, 0.04):
        pid = build_stockfish_controller(CollectSettings(games=3840, sf_opponent_pid=True, sf_opponent_regret=start,
                                                         sf_opponent_block_games=384))
        assert pid is not None
        seen = []
        for _ in range(40):
            pid.observe(wins=384, draws=0, losses=0)
            seen.append(pid.wdl_regret)
        assert seen[-1] == 0.0
        assert all(value == 0.0 or value > 1e-6 for value in seen), seen


def test_node_stage_is_opt_in_and_harvested_seeds_do_not_feed_pid() -> None:
    from chess_anti_engine.simple_rl.collect import build_stockfish_controller
    from chess_anti_engine.simple_rl.stockfish_opponent import score_block

    settings = CollectSettings(games=4, sf_opponent_nodes=5000, sf_opponent_pid=True,
                               sf_opponent_regret=0.0, sf_opponent_block_games=2)
    games = [{"result": "1-0", "deepfin_color": "white", "pid_eligible": True}] * 2 + [
        {"result": "0-1", "deepfin_color": "white", "pid_eligible": False}] * 2
    frozen = build_stockfish_controller(settings)
    enabled = build_stockfish_controller(replace(settings, sf_opponent_pid_nodes=True))
    assert frozen is not None
    assert enabled is not None
    score = score_block(games, 2, enabled, one_in=2)
    score_block(games, 2, frozen, one_in=2)
    assert score["score"] == 1.0
    assert score["eligible"] == 2
    assert frozen.nodes == 5000 < enabled.nodes


@pytest.mark.parametrize("playthrough", [0.0, 1.0])
def test_mixed_resign_uses_only_deepfin_full_plies_and_records_playthrough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, playthrough: float,
) -> None:
    from chess_anti_engine.selfplay import network_turn
    from chess_anti_engine.simple_rl import collect

    settings, checkpoint, train = _collect_fixture(
        tmp_path, monkeypatch, games=4, resign_threshold=-0.8, resign_consecutive=2,
        resign_min_ply=4, resign_playthrough=playthrough,
    )
    observe = network_turn._observe_resign

    def low_value(state: Any, tracker: Any, idxs: list[int], _values: Any, _full: Any,
                  pre_move: list[tuple[bool, int]], forced: Any) -> None:
        # Make each game's first searched DeepFin ply full and the next one fast.
        # Thereafter only full plies, so a two-ply streak must survive the fast ply.
        flags = [ply - state.starting_ply_arr[i] not in (2, 3)
                 for i, (_, ply) in zip(idxs, pre_move, strict=True)]
        observe(state, tracker, idxs, [-0.95] * len(idxs), flags, pre_move, forced)

    monkeypatch.setattr(network_turn, "_observe_resign", low_value)
    gen = tmp_path / "gen_0001" / "collect"
    stats = collect.collect_generation(gen_dir=gen, generation=1, checkpoint=checkpoint, train_jsonl=train,
                                       settings=settings)
    games = [g for g in _receipts(gen) if g["stockfish_opponent"]]
    for g in games:
        trigger = g["resign"]
        assert trigger["side"] == g["deepfin_color"]
        assert trigger["plies_played"] == (4 if trigger["side"] == "white" else 5)
        assert trigger["played_out"] == bool(playthrough)
        assert all(m["ply"] != trigger["ply"] for m in g["stockfish_moves"])
        if playthrough:
            assert g["resolution"] != "resign"
            assert trigger["wrong"] is True
        else:
            assert g["resolution"] == "resign"
            assert trigger["wrong"] is None
            assert g["result"] == ("0-1" if g["deepfin_color"] == "white" else "1-0")
    assert stats["resign"]["false_resign_rate"] == (1.0 if playthrough else None)


def test_block_replays_wrong_head_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chess_anti_engine.simple_rl import collect

    settings, checkpoint, train = _collect_fixture(tmp_path, monkeypatch, search_heads_only=True)
    gen = tmp_path / "run" / "gen_0001" / "collect"

    def run() -> dict[str, Any]:
        return collect.collect_generation(gen_dir=gen, generation=1, checkpoint=checkpoint,
                                          train_jsonl=train, settings=settings)

    blocks = []

    def play(specs: list[collect.ProcSpec]) -> list[dict[str, Any]]:
        blocks.append(specs[0].block)
        return [collect._play_proc(s) for s in specs]

    def interrupt(specs: list[collect.ProcSpec]) -> list[dict[str, Any]]:
        if specs[0].block != 1:
            return play(specs)
        play(specs)
        path = specs[0].proc_dir / collect.PROC_DONE
        record = json.loads(path.read_text())
        del record["search_heads_only_realised"]
        path.write_text(json.dumps(record))
        raise InterruptedError

    monkeypatch.setattr(collect, "_run_procs", interrupt)
    with pytest.raises(InterruptedError):
        run()
    assert blocks == [0, 1]
    blocks.clear()
    monkeypatch.setattr(collect, "_run_procs", play)
    assert run()["search_heads_only_realised"] is True
    assert blocks == [1]  # eight games, two Stockfish games per four-game block. Block zero was kept.
