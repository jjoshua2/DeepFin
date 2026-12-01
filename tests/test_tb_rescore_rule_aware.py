"""Opt-in rule-aware tablebase rescoring (#1596).

The default rescore (`rescore_game_samples`) takes the LAST eligible board's
plain WDL, so a game that ENDED by threefold or the fifty-move rule in a won
tablebase ending is relabelled a win. `rescore_game_rule_aware` keeps a
rule-ended result, and otherwise lets the EARLIEST position whose tablebase
value is reachable under its own fifty-move clock decide. Smoke tables only
(the committed 3-man fixture); the table set is a parameter.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import chess
import pytest

from chess_anti_engine.selfplay.config import GameConfig
from chess_anti_engine.selfplay.finalize import _rescore_with_syzygy
from chess_anti_engine.tune.distributed_runtime import build_recommended_worker
from chess_anti_engine.tune.trainable_config_ops import _play_batch_kwargs
from chess_anti_engine.model import ModelConfig
from chess_anti_engine.tune.trial_config import TrialConfig
from chess_anti_engine.utils.syzygy_config import (
    SYZYGY_RESCORE_MODES,
    validate_selfplay_syzygy,
)
from chess_anti_engine.tablebase import (
    RESCORE_MODES,
    rescore_game_rule_aware,
    rescore_game_samples,
)

# The committed 3-man fixture set (KQvK etc.), so CI runs these; the table set
# is a parameter of the function, and 3-4-man / 6-man sets behave the same way.
TB = str(Path(__file__).parent / "fixtures" / "syzygy_3man")


def _play(fen: str, ucis: list[str]) -> tuple[chess.Board, list[chess.Move], list[chess.Board]]:
    start = chess.Board(fen)
    b = start.copy()
    moves, boards = [], []
    for u in ucis:
        mv = chess.Move.from_uci(u)
        b.push(mv)
        moves.append(mv)
        boards.append(b.copy())
    return start, moves, boards


# KQ v K, white to move, trivially won; the queen shuffles d1-e1.
_KQK = "7k/8/8/8/8/8/8/K2Q4 w - - 0 1"
_SHUFFLE = ["d1e1", "h8g8", "e1d1", "g8h8"] * 2


def test_threefold_draw_in_won_ending_keeps_its_draw() -> None:
    start, moves, boards = _play(_KQK, _SHUFFLE)
    assert boards[-1].is_repetition(3)
    assert rescore_game_samples(boards, TB) == "1-0"  # the default: #1596
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB)
    assert (got.result, got.reason, got.rescored) == ("1/2-1/2", "rule_ended", False)


def test_fifty_move_draw_in_won_ending_keeps_its_draw() -> None:
    start, moves, boards = _play("7k/8/8/8/8/8/1Q6/K7 w - - 99 80", ["b2c2"])
    assert boards[-1].is_fifty_moves()
    assert rescore_game_samples(boards, TB) == "1-0"  # the default: #1596
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB)
    assert (got.result, got.reason) == ("1/2-1/2", "rule_ended")


def test_mate_keeps_its_result() -> None:
    start, moves, _ = _play("7k/8/6K1/8/8/8/8/Q7 w - - 0 1", ["a1a8"])
    got = rescore_game_rule_aware(start, moves, "1-0", TB)
    assert (got.result, got.reason) == ("1-0", "rule_ended")


def test_earliest_reachable_position_decides_not_the_last() -> None:
    # Max-ply style ending (no on-board rule end): the game passes through the
    # won KQvK position first. The EARLIEST eligible position (the start) decides,
    # and the decision names it.
    start, moves, _ = _play(_KQK, _SHUFFLE[:3])
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB)
    assert got.reason == "tb_position"
    assert (got.result, got.rescored) == ("1-0", True)
    assert (got.ply, got.fen) == (start.ply(), start.fen())
    assert (got.wdl, got.halfmove_clock) == (2, 0)
    assert got.dtz is not None
    assert got.dtz > 0


def test_win_out_of_clock_budget_does_not_decide() -> None:
    # Same won ending at halfmove 98: |dtz| + 98 > 100 for every position before
    # the counter runs out, so no position decides and the recorded draw stands.
    start, moves, _ = _play("7k/8/8/8/8/8/8/K2Q4 w - - 90 70", ["d1e1", "h8g8", "e1d1"])
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB)
    assert got.reason == "no_deciding_position"
    assert got.result == "1/2-1/2"
    assert got.skipped_out_of_budget == got.probed_positions > 0


def test_stopped_by_tablebase_out_of_budget_final_decides_draw() -> None:
    start, moves, _ = _play("7k/8/8/8/8/8/8/K2Q4 w - - 96 70", ["d1e1"])
    kept = rescore_game_rule_aware(start, moves, "1-0", TB)
    assert (kept.result, kept.reason) == ("1-0", "no_deciding_position")
    got = rescore_game_rule_aware(start, moves, "1-0", TB, stopped_by_tablebase=True)
    assert (got.result, got.reason, got.ply) == ("1/2-1/2", "tb_position", start.ply() + 1)


def test_a_table_set_that_cannot_open_keeps_the_recorded_result(tmp_path: Path) -> None:
    start, moves, _ = _play(_KQK, _SHUFFLE[:3])
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", str(tmp_path / "nope"))
    assert (got.result, got.reason) == ("1/2-1/2", "no_tablebase")


# ── finalize integration + config plumbing ───────────────────────────────────


def _finalize_state(game: GameConfig, start: chess.Board) -> SimpleNamespace:
    return SimpleNamespace(strict_tb=None, game=game, starting_boards=[start], has_c_ply=True)


def _rescore(game: GameConfig, fen: str, ucis: list[str], recorded: str, **kw):
    start, moves, _ = _play(fen, ucis)
    b = start.copy(stack=False)
    for mv in moves:
        b.push(mv)
    decisions: list = []
    results: list[str] = []
    out, _ = _rescore_with_syzygy(
        cast(Any, _finalize_state(game, start)), 0, b, [], recorded,
        on_result=results.append, on_decision=decisions.append, **kw,
    )
    return out, decisions, results


def test_finalize_default_mode_still_relabels_the_threefold() -> None:
    out, decisions, _ = _rescore(GameConfig(syzygy_path=TB), _KQK, _SHUFFLE, "1/2-1/2")
    assert (out, decisions) == ("1-0", [])  # historical behaviour, unchanged


def test_finalize_rule_aware_keeps_the_threefold_and_reports_why() -> None:
    game = GameConfig(syzygy_path=TB, syzygy_rescore_mode="rule_aware")
    out, decisions, results = _rescore(game, _KQK, _SHUFFLE, "1/2-1/2")
    assert (out, results) == ("1/2-1/2", [])
    assert [d.reason for d in decisions] == ["rule_ended"]


def test_finalize_rule_aware_probes_the_rescore_table_set(tmp_path: Path) -> None:
    # Play tables absent (a 'smaller' worker), rescore tables present: the
    # rescore path is the one probed, and the deciding position is reported.
    game = GameConfig(
        syzygy_path=str(tmp_path / "play_tables"), syzygy_rescore_mode="rule_aware",
        syzygy_rescore_path=TB,
    )
    out, decisions, results = _rescore(game, _KQK, _SHUFFLE[:3], "1/2-1/2")
    assert (out, results) == ("1-0", ["1-0"])
    assert (decisions[0].reason, decisions[0].fen) == ("tb_position", chess.Board(_KQK).fen())


def test_finalize_rule_aware_tb_adjudicated_out_of_budget_becomes_draw() -> None:
    game = GameConfig(syzygy_path=TB, syzygy_rescore_mode="rule_aware")
    fen = "7k/8/8/8/8/8/8/K2Q4 w - - 96 70"
    out, _, _ = _rescore(game, fen, ["d1e1"], "1-0", stopped_by_tablebase=True)
    assert out == "1/2-1/2"


def test_mode_lists_agree_and_bad_values_are_refused() -> None:
    assert tuple(SYZYGY_RESCORE_MODES) == tuple(RESCORE_MODES)
    with pytest.raises(ValueError, match="syzygy_rescore_mode must be one of"):
        GameConfig(syzygy_rescore_mode="rule-aware")
    with pytest.raises(ValueError, match="syzygy_rescore_mode must be one of"):
        validate_selfplay_syzygy({"syzygy_rescore_mode": "latest"})
    with pytest.raises(ValueError, match="does not rescore results"):  # strict would accept and ignore it
        validate_selfplay_syzygy({
            "syzygy_outcome_mode": "rule50_match_v1", "syzygy_path": TB,
            "syzygy_adjudicate": True, "syzygy_in_search": True,
            "syzygy_rescore_mode": "rule_aware",
        })


def test_yaml_keys_reach_the_trainer_game_config_and_the_worker_reco() -> None:
    cfg = {"syzygy_rescore_mode": "rule_aware", "syzygy_rescore_path": "/tables/7"}
    tc = TrialConfig.from_dict(cfg)
    assert (tc.syzygy_rescore_mode, tc.syzygy_rescore_path) == ("rule_aware", "/tables/7")
    game = _play_batch_kwargs(tc)["game"]
    assert (game.syzygy_rescore_mode, game.syzygy_rescore_path) == ("rule_aware", "/tables/7")
    reco = build_recommended_worker(config=cfg, model_cfg=ModelConfig(), sf_nodes=5000, mcts_simulations=32)
    assert (reco["syzygy_rescore_mode"], reco["syzygy_rescore_path"]) == ("rule_aware", "/tables/7")
    default = build_recommended_worker(config={}, model_cfg=ModelConfig(), sf_nodes=5000, mcts_simulations=32)
    assert (default["syzygy_rescore_mode"], default["syzygy_rescore_path"]) == ("last_wdl", None)
    assert TrialConfig.from_dict({}).syzygy_rescore_mode == "last_wdl"


# ── offline twin over banked game logs ───────────────────────────────────────


def test_offline_script_matches_finalize_and_relabels_rows(tmp_path: Path) -> None:
    import json

    from scripts.tb_rescore_games import main, row_wdl_target

    games = tmp_path / "games.jsonl"
    games.write_text("\n".join(json.dumps(g) for g in (
        {"game_id": 1, "start_fen": _KQK, "uci": _SHUFFLE, "result": "1/2-1/2"},
        # root + opening replay: the start carries its stack.
        {"game_id": 2, "root_fen": _KQK, "opening_moves": _SHUFFLE[:1],
         "uci": _SHUFFLE[1:3], "result": "1/2-1/2"},
    )) + "\n")
    out = tmp_path / "decisions.jsonl"
    assert main(["--games", str(games), "--tables", TB, "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["game_id"], r["reason"], r["result"]) for r in rows] == [
        (1, "rule_ended", "1/2-1/2"), (2, "tb_position", "1-0"),
    ]
    assert rows[1]["ply"] == chess.Board(_KQK).ply() + 1  # first eligible position after the opening
    # Row POV: white to move at even absolute plies.
    assert [row_wdl_target("1-0", p) for p in (0, 1)] == [0, 2]
    assert [row_wdl_target("0-1", p) for p in (0, 1)] == [2, 0]
    assert row_wdl_target("1/2-1/2", 7) == 1
