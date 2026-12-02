"""Opt-in rule-aware tablebase rescoring (#1596).

The default rescore (`rescore_game_samples`) takes the LAST position the game's
`syzygy_outcome_mode` decides; under the legacy `theoretical_wdl` a game that
ENDED by threefold or the fifty-move rule in a won tablebase ending is
relabelled a win. `rescore_game_rule_aware` keeps a result the board ended by
rule, and otherwise lets the EARLIEST position the shared 50-move rule
(`rule50_match_status_given`) decides set it, on a table set that is a
parameter. Smoke tables only (the committed 3-man fixture).

The finalize / config tests import the torch-backed modules inside each test,
so the tablebase and offline-script tests also run without torch.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import chess
import pytest

from chess_anti_engine.tablebase import (
    OUTCOME_THEORETICAL,
    RESCORE_DRAW_RULES,
    RESCORE_MODES,
    earliest_rule50_decision,
    get_tablebase,
    rescore_game_rule_aware,
    rescore_game_samples,
)
from chess_anti_engine.utils.syzygy_config import (
    SYZYGY_RESCORE_MODES,
    validate_selfplay_syzygy,
)

# The committed 3-man fixture set (KQvK, KPvK etc.), so CI runs these; the table
# set is a parameter of the function, and 3-4-man / 6-man sets behave the same way.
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
# KP v K at clock 0, black to move: a TB draw (Kxc5 next). Black then blunders
# with d6e7 and white pushes the pawn (clock 0 again): a TB win.
_KPK_DRAW = "8/1K6/3k4/2P5/8/8/8/8 b - - 0 1"
_KPK_BLUNDER = ["d6e7", "c5c6", "e7d6", "c6c7"]
# KP v K at clock 4, the kings shuffle h1-g1 / h8-g8 so that after 7 plies black
# COULD claim a threefold (g8h8), plays g8f7 instead, and white promotes.
_KPK_CLAIM = "7k/P7/8/8/8/8/8/7K w - - 4 40"
_CLAIM_THEN_PROMOTE = ["h1g1", "h8g8", "g1h1", "g8h8", "h1g1", "h8g8", "g1h1", "g8f7", "a7a8q"]


def test_threefold_draw_in_won_ending_keeps_its_draw() -> None:
    start, moves, boards = _play(_KQK, _SHUFFLE)
    assert boards[-1].is_repetition(3)
    assert rescore_game_samples(boards, TB, OUTCOME_THEORETICAL) == "1-0"  # legacy last_wdl: #1596
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB)
    assert (got.result, got.reason, got.rescored) == ("1/2-1/2", "rule_ended", False)


def test_fifty_move_draw_in_won_ending_keeps_its_draw() -> None:
    start, moves, boards = _play("7k/8/8/8/8/8/1Q6/K7 w - - 99 80", ["b2c2"])
    assert boards[-1].is_fifty_moves()
    assert rescore_game_samples(boards, TB, OUTCOME_THEORETICAL) == "1-0"  # legacy last_wdl: #1596
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB)
    assert (got.result, got.reason) == ("1/2-1/2", "rule_ended")


def test_mate_keeps_its_result() -> None:
    start, moves, _ = _play("7k/8/6K1/8/8/8/8/Q7 w - - 0 1", ["a1a8"])
    got = rescore_game_rule_aware(start, moves, "1-0", TB)
    assert (got.result, got.reason, got.rescored) == ("1-0", "rule_ended", False)


def test_earliest_decided_position_sets_the_result_not_the_last() -> None:
    # A max-ply style ending (no on-board rule end). The start is a TB draw at
    # clock 0; after black's blunder each pawn push is a clock-0 TB win. The
    # last-decided rescore says 1-0; this mode takes the earliest, the start.
    start, moves, boards = _play(_KPK_DRAW, _KPK_BLUNDER)
    assert rescore_game_samples([start, *boards], TB) == "1-0"
    got = rescore_game_rule_aware(start, moves, "1-0", TB)
    assert (got.reason, got.result, got.rescored) == ("tb_position", "1/2-1/2", True)
    assert (got.ply, got.fen, got.halfmove_clock) == (start.ply(), start.fen(), 0)
    assert (got.wdl, got.dtz) == (0, 0)


def test_the_decision_names_the_deciding_position() -> None:
    start, moves, _ = _play(_KQK, _SHUFFLE[:3])
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB)
    assert (got.reason, got.result, got.rescored) == ("tb_position", "1-0", True)
    assert (got.ply, got.fen, got.wdl, got.halfmove_clock) == (start.ply(), start.fen(), 2, 0)
    assert got.dtz is not None
    assert got.dtz > 0


def test_a_positive_clock_win_is_unresolved_and_never_decides() -> None:
    # The shared rule: a win/loss decides only at a reset clock. No zeroing move
    # follows, so nothing decides and the recorded result stands.
    start, moves, _ = _play("7k/8/8/8/8/8/8/K2Q4 w - - 5 30", _SHUFFLE[:3])
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB)
    assert (got.reason, got.result) == ("no_deciding_position", "1/2-1/2")
    assert got.unresolved_positions == got.probed_positions == 4


def test_a_claimable_repetition_the_game_played_through_does_not_decide() -> None:
    # Under the native "threefold" game rule a merely CLAIMABLE repetition is
    # not a game end, so it must not decide; the promotion at clock 0 does.
    # Read as a "claimable" game, the claim position is the natural draw. The
    # merged earliest_rule50_decision always reads claims, so it says draw.
    start, moves, boards = _play(_KPK_CLAIM, _CLAIM_THEN_PROMOTE)
    assert boards[6].can_claim_threefold_repetition()
    assert not any(b.is_repetition(3) for b in boards)
    tb = get_tablebase(TB)
    assert tb is not None
    assert earliest_rule50_decision([start, *boards], tb) == (7, "1/2-1/2")
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", TB, draw_rule="threefold")
    assert (got.result, got.reason, got.ply, got.halfmove_clock) == ("1-0", "tb_position", start.ply() + 9, 0)
    assert got.unresolved_positions == 9
    assert rescore_game_rule_aware(start, moves, "1/2-1/2", TB) == got  # default: the native rule
    claim =rescore_game_rule_aware(start, moves, "1/2-1/2", TB, draw_rule="claimable")
    assert (claim.result, claim.ply) == ("1/2-1/2", start.ply() + 7)


def test_a_claim_ending_is_rule_ended_only_under_the_claimable_rule() -> None:
    # The game stops at the claim position (strict collect, claimable rule).
    start, moves, _ = _play(_KPK_CLAIM, _CLAIM_THEN_PROMOTE[:7])
    assert rescore_game_rule_aware(start, moves, "1/2-1/2", TB, draw_rule="claimable").reason == "rule_ended"
    threefold = rescore_game_rule_aware(start, moves, "1/2-1/2", TB, draw_rule="threefold")
    assert (threefold.reason, threefold.result) == ("no_deciding_position", "1/2-1/2")
    with pytest.raises(ValueError, match="draw_rule must be one of"):
        rescore_game_rule_aware(start, moves, "1/2-1/2", TB, draw_rule="fivefold")


def test_a_table_set_that_cannot_open_keeps_the_recorded_result(tmp_path: Path) -> None:
    start, moves, _ = _play(_KQK, _SHUFFLE[:3])
    got = rescore_game_rule_aware(start, moves, "1/2-1/2", str(tmp_path / "nope"))
    assert (got.result, got.reason) == ("1/2-1/2", "no_tablebase")


def test_an_uncovered_material_is_skipped(tmp_path: Path) -> None:
    # Only KQvK present: the KPvK positions are not covered, so they are
    # skipped, and nothing decides.
    (tmp_path / "KQvK.rtbw").write_bytes((Path(TB) / "KQvK.rtbw").read_bytes())
    (tmp_path / "KQvK.rtbz").write_bytes((Path(TB) / "KQvK.rtbz").read_bytes())
    start, moves, _ = _play(_KPK_DRAW, _KPK_BLUNDER)
    got = rescore_game_rule_aware(start, moves, "1-0", str(tmp_path))
    assert (got.reason, got.result, got.probed_positions) == ("no_deciding_position", "1-0", 0)


# ── config validation (torch-free) ───────────────────────────────────────────


def test_mode_lists_agree_and_bad_settings_are_refused() -> None:
    assert tuple(SYZYGY_RESCORE_MODES) == tuple(RESCORE_MODES)
    assert set(RESCORE_DRAW_RULES) == {"threefold", "claimable"}  # #1604's names
    with pytest.raises(ValueError, match="syzygy_rescore_mode must be one of"):
        validate_selfplay_syzygy({"syzygy_rescore_mode": "latest"})
    with pytest.raises(ValueError, match="read only by syzygy_rescore_mode=rule_aware"):
        validate_selfplay_syzygy({"syzygy_path": TB, "syzygy_rescore_path": TB})
    with pytest.raises(ValueError, match="needs syzygy_rescore_path or syzygy_path"):
        validate_selfplay_syzygy({"syzygy_rescore_mode": "rule_aware"})
    with pytest.raises(ValueError, match="non-empty string"):
        validate_selfplay_syzygy({"syzygy_rescore_mode": "rule_aware", "syzygy_rescore_path": ""})
    with pytest.raises(ValueError, match="does not rescore results"):  # strict would accept and ignore it
        validate_selfplay_syzygy({
            "syzygy_outcome_mode": "rule50_match_v1", "syzygy_path": TB,
            "syzygy_adjudicate": True, "syzygy_in_search": True,
            "syzygy_rescore_mode": "rule_aware",
        })
    for outcome_mode in ("rule50_v1", "theoretical_wdl"):
        validate_selfplay_syzygy({"syzygy_outcome_mode": outcome_mode, "syzygy_rescore_mode": "rule_aware",
                                  "syzygy_rescore_path": TB})
    validate_selfplay_syzygy({"syzygy_rescore_mode": "rule_aware", "syzygy_path": TB})
    validate_selfplay_syzygy({})


# ── finalize integration + config plumbing (torch) ───────────────────────────


def _finalize_state(game: Any, start: chess.Board) -> SimpleNamespace:
    return SimpleNamespace(strict_tb=None, game=game, starting_boards=[start], has_c_ply=True)


def _rescore(game: Any, fen: str, ucis: list[str], recorded: str):
    from chess_anti_engine.selfplay.finalize import _rescore_with_syzygy

    start, moves, _ = _play(fen, ucis)
    b = start.copy(stack=False)
    for mv in moves:
        b.push(mv)
    decisions: list = []
    results: list[str] = []
    out, _ = _rescore_with_syzygy(
        cast(Any, _finalize_state(game, start)), 0, b, [], recorded,
        on_result=results.append, on_decision=decisions.append,
    )
    return out, decisions, results


@pytest.mark.parametrize(("outcome_mode", "expected"), [("theoretical_wdl", "1-0"), ("rule50_v1", "1/2-1/2")])
def test_finalize_default_mode_is_the_outcome_modes_own_rescore(outcome_mode: str, expected: str) -> None:
    # last_wdl (the default) is main's path untouched: rescore_game_samples
    # under syzygy_outcome_mode. The legacy rule still relabels the threefold
    # (#1596); rule50_v1 already keeps it. No rule-aware decision is reported.
    from chess_anti_engine.selfplay.config import GameConfig

    game = GameConfig(syzygy_path=TB, syzygy_outcome_mode=outcome_mode)
    assert game.syzygy_rescore_mode == "last_wdl"
    out, decisions, _ = _rescore(game, _KQK, _SHUFFLE, "1/2-1/2")
    assert (out, decisions) == (expected, [])


def test_finalize_rule_aware_keeps_the_threefold_and_reports_why() -> None:
    from chess_anti_engine.selfplay.config import GameConfig

    game = GameConfig(syzygy_path=TB, syzygy_outcome_mode="theoretical_wdl", syzygy_rescore_mode="rule_aware")
    out, decisions, results = _rescore(game, _KQK, _SHUFFLE, "1/2-1/2")
    assert (out, results) == ("1/2-1/2", [])
    assert [d.reason for d in decisions] == ["rule_ended"]


def test_finalize_rule_aware_takes_the_earliest_decision() -> None:
    from chess_anti_engine.selfplay.config import GameConfig

    game = GameConfig(syzygy_path=TB, syzygy_rescore_mode="rule_aware")
    out, decisions, results = _rescore(game, _KPK_DRAW, _KPK_BLUNDER, "1-0")
    assert (out, results) == ("1/2-1/2", ["1/2-1/2"])
    assert decisions[0].ply == chess.Board(_KPK_DRAW).ply()
    last, _, _ = _rescore(GameConfig(syzygy_path=TB), _KPK_DRAW, _KPK_BLUNDER, "1-0")
    assert last == "1-0"  # the default rule50_v1 rescore takes the last


def test_finalize_rule_aware_reads_the_game_under_the_native_threefold_rule() -> None:
    from chess_anti_engine.selfplay.config import GameConfig

    game = GameConfig(syzygy_path=TB, syzygy_rescore_mode="rule_aware")
    out, decisions, _ = _rescore(game, _KPK_CLAIM, _CLAIM_THEN_PROMOTE, "1/2-1/2")
    assert (out, decisions[0].halfmove_clock) == ("1-0", 0)


def test_finalize_rule_aware_probes_the_rescore_table_set(tmp_path: Path) -> None:
    # Play tables absent (a 'smaller' worker), rescore tables present: the
    # rescore path is the one probed, and the deciding position is reported.
    from chess_anti_engine.selfplay.config import GameConfig

    game = GameConfig(
        syzygy_path=str(tmp_path / "play_tables"), syzygy_rescore_mode="rule_aware",
        syzygy_rescore_path=TB,
    )
    out, decisions, results = _rescore(game, _KQK, _SHUFFLE[:3], "1/2-1/2")
    assert (out, results) == ("1-0", ["1-0"])
    assert (decisions[0].reason, decisions[0].fen) == ("tb_position", chess.Board(_KQK).fen())
    # ...and with no play tables at all.
    game = GameConfig(syzygy_rescore_mode="rule_aware", syzygy_rescore_path=TB)
    out, decisions, _ = _rescore(game, _KQK, _SHUFFLE[:3], "1/2-1/2")
    assert (out, decisions[0].reason) == ("1-0", "tb_position")


def test_the_shard_stamp_names_the_rule_aware_labels() -> None:
    # The stamp is buffer and compaction identity: rule_aware labels must not
    # share a name with the outcome mode's own rescore. Default unchanged.
    from chess_anti_engine.selfplay.config import GameConfig
    from chess_anti_engine.selfplay.finalize import _outcome_rule

    def stamp(**kw: Any) -> str:
        return _outcome_rule(cast(Any, SimpleNamespace(game=GameConfig(**kw))))

    assert stamp(syzygy_path=TB) == "rule50_v1"
    assert stamp(syzygy_path=TB, syzygy_outcome_mode="theoretical_wdl") == "theoretical_wdl"
    assert stamp() == "none"
    assert stamp(syzygy_path=TB, syzygy_rescore_mode="rule_aware") == "rule50_v1+rule_aware"
    assert stamp(syzygy_path=TB, syzygy_outcome_mode="theoretical_wdl",
                 syzygy_rescore_mode="rule_aware") == "theoretical_wdl+rule_aware"
    assert stamp(syzygy_rescore_mode="rule_aware", syzygy_rescore_path=TB) == "none+rule_aware"


def test_game_config_refuses_settings_it_would_ignore() -> None:
    from chess_anti_engine.selfplay.config import GameConfig

    with pytest.raises(ValueError, match="syzygy_rescore_mode must be one of"):
        GameConfig(syzygy_rescore_mode="rule-aware")
    with pytest.raises(ValueError, match="read only by syzygy_rescore_mode=rule_aware"):
        GameConfig(syzygy_path=TB, syzygy_rescore_path=TB)
    with pytest.raises(ValueError, match="needs syzygy_rescore_path or syzygy_path"):
        GameConfig(syzygy_rescore_mode="rule_aware")
    with pytest.raises(ValueError, match="does not rescore results"):
        GameConfig(syzygy_outcome_mode="rule50_match_v1", syzygy_path=TB, syzygy_rescore_mode="rule_aware")


def test_yaml_keys_reach_the_trainer_game_config_and_the_worker() -> None:
    # yaml -> loader -> TrialConfig -> _play_batch_kwargs GameConfig, and
    # yaml -> published reco -> the worker's own GameConfig. Each hop fails
    # this test if it drops a key (the rule_aware value is not the default).
    import logging
    import threading

    from chess_anti_engine.model import ModelConfig
    from chess_anti_engine.selfplay.config import GameConfig
    from chess_anti_engine.tune.distributed_runtime import build_recommended_worker
    from chess_anti_engine.tune.trainable_config_ops import _play_batch_kwargs
    from chess_anti_engine.tune.trial_config import TrialConfig
    from chess_anti_engine.utils.config_yaml import flatten_run_config_defaults
    from chess_anti_engine.worker import WorkerSession

    flat = flatten_run_config_defaults(
        {"selfplay": {"syzygy_rescore_mode": "rule_aware", "syzygy_rescore_path": "/tables/7"}},
    )
    assert (flat["syzygy_rescore_mode"], flat["syzygy_rescore_path"]) == ("rule_aware", "/tables/7")
    with pytest.raises(ValueError, match="read only by syzygy_rescore_mode=rule_aware"):
        flatten_run_config_defaults({"selfplay": {"syzygy_rescore_path": "/tables/7"}})  # class (a)

    cfg = {"syzygy_rescore_mode": "rule_aware", "syzygy_rescore_path": "/tables/7"}
    tc = TrialConfig.from_dict(cfg)
    assert (tc.syzygy_rescore_mode, tc.syzygy_rescore_path) == ("rule_aware", "/tables/7")
    game = _play_batch_kwargs(tc)["game"]
    assert (game.syzygy_rescore_mode, game.syzygy_rescore_path) == ("rule_aware", "/tables/7")

    reco = dict(build_recommended_worker(config=cfg, model_cfg=ModelConfig(), sf_nodes=5000, mcts_simulations=32))
    assert (reco["syzygy_rescore_mode"], reco["syzygy_rescore_path"]) == ("rule_aware", "/tables/7")
    session = object.__new__(WorkerSession)
    session.log = logging.getLogger("test.tb_rescore_rule_aware")
    session.args = cast(Any, SimpleNamespace())
    session.opening_book_path = None
    session.opening_book_path_2 = None
    session.opening_fen_list_path = None
    session._dole_lock = threading.Lock()
    cfgs, _sf = WorkerSession._build_selfplay_configs(session, reco)
    worker_game = cast(GameConfig, cfgs["game"])
    assert (worker_game.syzygy_rescore_mode, worker_game.syzygy_rescore_path) == ("rule_aware", "/tables/7")

    default = dict(build_recommended_worker(config={}, model_cfg=ModelConfig(), sf_nodes=5000, mcts_simulations=32))
    assert (default["syzygy_rescore_mode"], default["syzygy_rescore_path"]) == ("last_wdl", None)
    cfgs, _sf = WorkerSession._build_selfplay_configs(session, default)
    assert cast(GameConfig, cfgs["game"]).syzygy_rescore_mode == "last_wdl"
    assert TrialConfig.from_dict({}).syzygy_rescore_mode == "last_wdl"


# ── offline twin over banked game logs (torch-free) ──────────────────────────


def test_offline_script_matches_the_function_and_relabels_rows(tmp_path: Path) -> None:
    from scripts.tb_rescore_games import main, row_wdl_target

    games = tmp_path / "games.jsonl"
    games.write_text("\n".join(json.dumps(g) for g in (
        {"game_id": 1, "start_fen": _KQK, "uci": _SHUFFLE, "result": "1/2-1/2"},
        # root + opening replay: the start carries its stack.
        {"game_id": 2, "root_fen": _KPK_DRAW, "opening_moves": _KPK_BLUNDER[:1],
         "uci": _KPK_BLUNDER[1:], "result": "1-0"},
    )) + "\n")
    out = tmp_path / "decisions.jsonl"
    assert main(["--games", str(games), "--tables", TB, "--draw-rule", "threefold", "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["game_id"], r["reason"], r["result"], r["rescored"]) for r in rows] == [
        (1, "rule_ended", "1/2-1/2", False), (2, "tb_position", "1-0", False),
    ]
    # The opening ply is not probed: the first decided position is after c5c6.
    assert (rows[1]["ply"], rows[1]["halfmove_clock"]) == (chess.Board(_KPK_DRAW).ply() + 2, 0)
    # Row POV: white to move at even absolute plies.
    assert [row_wdl_target("1-0", p) for p in (0, 1)] == [0, 2]
    assert [row_wdl_target("0-1", p) for p in (0, 1)] == [2, 0]
    assert row_wdl_target("1/2-1/2", 7) == 1


def test_offline_script_reads_simple_rl_rows_through_the_openings_file(tmp_path: Path) -> None:
    # simple_rl games.jsonl rows carry opening_id + uci + final_fen, no FEN.
    from scripts.tb_rescore_games import main

    openings = tmp_path / "train.jsonl"
    openings.write_text(json.dumps({"id": "o1", "book": 1, "line": f"{_KPK_CLAIM} | {' '.join(_CLAIM_THEN_PROMOTE[:3])}"}) + "\n")
    games = tmp_path / "games.jsonl"
    games.write_text(json.dumps({
        "game_id": 7, "opening_id": "o1", "uci": _CLAIM_THEN_PROMOTE[3:7], "result": "1/2-1/2",
        "final_fen": _play(_KPK_CLAIM, _CLAIM_THEN_PROMOTE[:7])[2][-1].fen(),
    }) + "\n")
    out = tmp_path / "decisions.jsonl"
    base = ["--games", str(games), "--tables", TB, "--openings", str(openings), "--out", str(out)]
    # The claim ending spans the opening: only the replayed stack sees it.
    assert main([*base, "--draw-rule", "claimable"]) == 0
    assert json.loads(out.read_text())["reason"] == "rule_ended"
    assert main([*base, "--draw-rule", "threefold"]) == 0
    assert json.loads(out.read_text())["reason"] == "no_deciding_position"


def test_offline_script_refuses_rows_it_cannot_read_faithfully(tmp_path: Path) -> None:
    from scripts.tb_rescore_games import main, rescore_game_record

    row: dict[str, Any] = {"start_fen": _KQK, "uci": _SHUFFLE[:3], "result": "1/2-1/2"}
    rescore_game_record(row, TB, draw_rule="threefold")
    with pytest.raises(ValueError, match="played under draw_rule='claimable'"):
        rescore_game_record({**row, "draw_rule": "claimable"}, TB, draw_rule="threefold")
    with pytest.raises(ValueError, match="not final_fen"):
        rescore_game_record({**row, "final_fen": _KQK}, TB, draw_rule="threefold")
    with pytest.raises(ValueError, match="unknown result"):
        rescore_game_record({**row, "result": "1-0 "}, TB, draw_rule="threefold")
    with pytest.raises(ValueError, match="not in --openings"):
        rescore_game_record({"opening_id": "x", "uci": [], "result": "*"}, TB, draw_rule="threefold", openings={})
    with pytest.raises(ValueError, match="illegal move"):
        rescore_game_record({**row, "uci": ["a1a3"]}, TB, draw_rule="threefold")
    with pytest.raises(SystemExit):  # --draw-rule is required
        main(["--games", "g", "--tables", TB, "--out", str(tmp_path / "o")])
