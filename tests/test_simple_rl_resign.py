"""Calibrated hard resign in the simple_rl collect (chess_anti_engine/selfplay/resign.py).

Unit level: the streak rule (exactly at the N-th consecutive counted ply, per
side, never before the minimum ply, never in tablebase reach, fast plies neither
count nor reset), the per-game playthrough roll, false-resign accounting and the
stats warning. Collect level (tiny CPU net, quiet engine, the real
``collect_generation`` with spawned processes): games end by resign with the
right result and row labels, the option reaches every process's play_batch
state, a resign that is never acted on (playthrough 1.0) leaves every row
byte-identical to resign off, the trigger is always a full-search ply, and a
killed-and-resumed collect plays out exactly the games an uninterrupted one does.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from chess_anti_engine.selfplay import network_turn
from chess_anti_engine.selfplay.config import GameConfig
from chess_anti_engine.selfplay.resign import (
    ResignConfig,
    ResignTracker,
    ResignTrigger,
    resign_generation_stats,
    resign_playthrough_roll,
    wilson_interval,
)
from chess_anti_engine.simple_rl import collect as collect_mod
from chess_anti_engine.simple_rl.collect import CollectSettings, validate_settings
from scripts.simple_rl_collect_gates import content_digest
from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint

_LINES = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | e2e4 e7e5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | d2d4 d7d5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | c2c4 e7e5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | g1f3 d7d5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | e2e4 c7c5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | b1c3 g8f6",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | e2e4 e7e6",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | d2d4 g8f6",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | e2e4 c7c6",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | g2g3 e7e5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | b2b3 d7d5",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | f2f4 d7d5",
]
# A tiny random net's root values sit near 0, so a threshold just below 0 makes
# most games meet the condition within a few plies.
_HAIR = -1e-4


# ---------------------------------------------------------------------------
# the streak rule
# ---------------------------------------------------------------------------

def _tracker(**kw: Any) -> ResignTracker:
    cfg = ResignConfig(threshold=kw.pop("threshold", -0.9), consecutive=kw.pop("consecutive", 3),
                       min_ply=kw.pop("min_ply", 0), playthrough=kw.pop("playthrough", 0.0))
    t = ResignTracker(config=cfg, batch_size=1, game_rng_base=5)
    t.start_game(0, 0)
    return t


def _ply(t: ResignTracker, value: float, *, white: bool = True, ply: int = 30, played: int = 20,
         full: bool = True, reach: bool = False) -> bool:
    return t.observe(0, white=white, ply=ply, plies_played=played, value=value, full=full,
                     blocked=lambda: reach)


def test_resign_triggers_exactly_at_the_nth_consecutive_ply_of_the_same_side() -> None:
    t = _tracker(consecutive=3)
    assert not _ply(t, -0.95)
    assert not _ply(t, -0.95)
    assert not _ply(t, -0.95, white=False)  # the other side's plies are its own streak
    assert not _ply(t, -0.5)  # above the threshold: white's streak resets
    assert not _ply(t, -0.95)
    assert not _ply(t, -0.9)  # at the threshold counts (<=)
    assert t.trigger[0] is None
    assert _ply(t, -0.99, ply=41, played=31)
    trig = t.trigger[0]
    assert trig is not None
    assert trig == ResignTrigger(ply=41, plies_played=31, value=-0.99, white=True, played_out=False)
    assert trig.result == "0-1"
    assert t.resigned[0]
    assert not _ply(t, -0.99)  # only the first trigger is recorded


def test_never_before_the_minimum_ply_and_never_in_tablebase_reach() -> None:
    t = _tracker(consecutive=1, min_ply=10)
    assert not _ply(t, -0.99, played=9)
    assert _ply(t, -0.99, played=10)
    t = _tracker(consecutive=1)
    assert not _ply(t, -0.99, reach=True)
    assert t.trigger[0] is None
    assert _ply(t, -0.99, reach=False, white=False)
    trig = t.trigger[0]
    assert trig is not None
    assert trig.result == "1-0"


def test_a_played_out_game_records_the_trigger_and_plays_on() -> None:
    t = _tracker(consecutive=1, playthrough=1.0)
    assert not _ply(t, -0.99)
    trig = t.trigger[0]
    assert trig is not None
    assert trig.played_out
    assert not t.resigned[0]


class _Board:
    def __init__(self, *, white: bool = True, ply: int = 30, pieces: int = 32, castling: int = 0) -> None:
        self.turn, self.ply, self.castling = white, ply, castling
        self.occ_white, self.occ_black = (1 << pieces) - 1, 0


def _turn_state(threshold: float = -0.9, consecutive: int = 2, **game_kw: Any) -> SimpleNamespace:
    game = GameConfig(resign_threshold=threshold, resign_consecutive=consecutive, **game_kw)
    config = network_turn.resign_config_from_game(game)
    assert config is not None
    tracker = ResignTracker(config=config, batch_size=1, game_rng_base=3)
    tracker.start_game(0, 0)
    return SimpleNamespace(game=game, resign=tracker, done_arr=np.zeros(1, dtype=np.int8),
                           starting_ply_arr=np.zeros(1, dtype=np.int32), cboards=[_Board()],
                           tb_probe=None, strict_tb=None, tb_adj_roll_arr=np.zeros(1, dtype=np.int8))


def _turn(state: SimpleNamespace, value: float, *, full: bool, ply: int, white: bool = True,
          forced: dict[str, Any] | None = None) -> None:
    network_turn._observe_resign(cast(Any, state), state.resign, [0], [value], [full], [(white, ply)],
                                 None if forced is None else [forced])


def test_fast_search_plies_neither_count_nor_reset_on_the_production_turn_path() -> None:
    state = _turn_state(consecutive=2)
    _turn(state, -0.99, full=True, ply=20)
    _turn(state, -0.99, full=False, ply=22)  # a fast ply does not complete the streak ...
    assert not state.done_arr[0]
    assert state.resign.trigger[0] is None
    _turn(state, 0.5, full=False, ply=24)  # ... and a fast ply above the threshold does not reset it
    assert not state.done_arr[0]
    _turn(state, -0.99, full=True, ply=26)
    assert state.done_arr[0] == 1
    assert state.resign.trigger[0].ply == 26
    assert state.resign.resigned[0]


@pytest.mark.parametrize("white", [True, False])
def test_the_turn_path_scores_the_side_to_move_of_the_searched_position(white: bool) -> None:
    """The streak and the loss belong to the side to move BEFORE the move (the side whose root value it is)."""
    state = _turn_state(consecutive=1)
    _turn(state, -0.99, full=True, ply=21 - int(white), white=white)
    trig = state.resign.trigger[0]
    assert trig is not None
    assert trig.white is white
    assert trig.result == ("0-1" if white else "1-0")


def test_the_turn_path_skips_a_game_the_move_ended_and_refuses_a_mid_call_change() -> None:
    state = _turn_state(consecutive=1)
    state.done_arr[0] = 1  # the played move ended the game naturally
    _turn(state, -0.99, full=True, ply=20)
    assert state.resign.trigger[0] is None
    state.done_arr[0] = 0
    state.game = dataclasses.replace(state.game, resign_threshold=-0.5)
    with pytest.raises(ValueError, match="changed inside a play_batch call"):
        _turn(state, -0.99, full=True, ply=22)


def test_tablebase_reach_follows_the_route_that_ends_the_game() -> None:
    state = _turn_state()
    state.tb_probe = SimpleNamespace(max_pieces=6)
    state.cboards = [_Board(pieces=6)]
    assert not network_turn._in_tablebase_reach(cast(Any, state), 0)  # native route, adjudication off for this game
    state.game = dataclasses.replace(state.game, syzygy_adjudicate=True)
    state.tb_adj_roll_arr[0] = 1
    assert network_turn._in_tablebase_reach(cast(Any, state), 0)
    state.cboards = [_Board(pieces=7)]
    assert not network_turn._in_tablebase_reach(cast(Any, state), 0)
    state.cboards = [_Board(pieces=5, castling=1)]
    assert not network_turn._in_tablebase_reach(cast(Any, state), 0)
    state.tb_adj_roll_arr[0] = 0
    state.strict_tb = object()  # the strict route adjudicates every eligible game
    state.cboards = [_Board(pieces=5)]
    assert network_turn._in_tablebase_reach(cast(Any, state), 0)


def _strict_rule_draw_state(monkeypatch: pytest.MonkeyPatch) -> tuple[SimpleNamespace, Any]:
    """A strict-route game (claimable rule) whose last move took the halfmove clock from 98 to 99
    with another non-zeroing move available: drawn under the rule, native board not over, 8 men
    (no tablebase reach, no probe)."""
    import chess

    from chess_anti_engine.encoding._lc0_ext import CBoard
    from chess_anti_engine.moves import move_to_index
    from chess_anti_engine.selfplay import finalize
    from chess_anti_engine.selfplay.strict_tb import StrictSelfplayTablebase

    start = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w - - 98 80")
    board = start.copy(stack=True)
    move = chess.Move.from_uci("a1a2")
    action = move_to_index(move, board)
    board.push(move)
    assert board.halfmove_clock == 99
    assert board.can_claim_fifty_moves()
    assert board.outcome() is None
    native = CBoard.from_board(start)
    native.push_index(action)
    assert not native.is_game_over()
    state = _turn_state(consecutive=1, draw_rule="claimable", syzygy_outcome_mode="rule50_match_v1")
    strict: Any = object.__new__(StrictSelfplayTablebase)  # no tables: an 8-man position is never probed
    strict.tablebase, strict.asset_inventory_sha256 = None, "0" * 64
    # A real slot: the resign check replays it exactly as the manager's strict scan does.
    state.strict_tb, state.starting_boards, state.move_idx_history = strict, [start], [[action]]
    state.cboards, state.full_history_cache = [native], {}
    monkeypatch.setattr(finalize, "full_history_board", lambda _state, _slot: board.copy(stack=True))
    return state, finalize


def test_a_position_the_rules_decide_is_never_a_resign(monkeypatch: pytest.MonkeyPatch) -> None:
    state, finalize = _strict_rule_draw_state(monkeypatch)
    _turn(state, -0.99, full=True, ply=159, white=False)
    assert state.resign.trigger[0] is None  # no trigger: the strict scan ends it as the rule draw
    assert not state.done_arr[0]
    # the finalizer re-checks the full history: a resign in a decided position is refused, never scored
    state.resign.trigger[0] = ResignTrigger(ply=159, plies_played=159, value=-0.99, white=False, played_out=False)
    state.resign.resigned[0] = True
    with pytest.raises(ValueError, match="never a resign"):
        finalize._resolve_terminal_result(cast(Any, state), 0)


def test_a_replayed_ply_takes_its_journaled_resign_value_not_the_recomputed_one() -> None:
    state = _turn_state(consecutive=2)
    _turn(state, 0.5, full=True, ply=20, forced={"i": 4, "p": 20, "v": -0.99})   # journaled: counts
    _turn(state, 0.5, full=True, ply=22, forced={"i": 4, "p": 22, "v": -0.99, "last": True})
    trig = state.resign.trigger[0]
    assert trig is not None
    assert (trig.ply, trig.value) == (22, -0.99)
    assert state.done_arr[0] == 1
    state = _turn_state(consecutive=1)
    _turn(state, -0.99, full=True, ply=20, forced={"i": 4, "p": 20, "v": 0.5})   # journaled: does not
    assert state.resign.trigger[0] is None
    with pytest.raises(ValueError, match="has no resign value"):
        _turn(state, -0.99, full=True, ply=22, forced={"i": 4, "p": 22})
    with pytest.raises(ValueError, match="before its journal ends"):
        _turn(state, 0.5, full=True, ply=24, forced={"i": 4, "p": 24, "v": -0.99})


def test_a_replayed_game_that_ends_before_its_journal_is_refused() -> None:
    from chess_anti_engine.selfplay import finalize

    state = SimpleNamespace(forced_prefixes={7: {30: {"p": 30}, 32: {"p": 32}}}, slot_dole_index=[3, 7],
                            cboards=[_Board(ply=12), _Board(ply=28)])
    finalize._refuse_an_unreplayed_journal(cast(Any, state), 0)  # not a replayed game
    with pytest.raises(ValueError, match="2 journaled plies not replayed"):
        finalize._refuse_an_unreplayed_journal(cast(Any, state), 1)
    state.forced_prefixes = {}
    finalize._refuse_an_unreplayed_journal(cast(Any, state), 1)  # its journal was consumed


# ---------------------------------------------------------------------------
# playthrough roll, accounting, stats
# ---------------------------------------------------------------------------

def test_the_playthrough_roll_is_deterministic_per_game_and_near_its_share() -> None:
    rolls = [resign_playthrough_roll(2026, i, 0.1) for i in range(2000)]
    assert rolls == [resign_playthrough_roll(2026, i, 0.1) for i in range(2000)]
    assert rolls[::-1] == [resign_playthrough_roll(2026, i, 0.1) for i in reversed(range(2000))]
    share = sum(rolls) / 2000
    assert abs(share - 0.1) < 4 * (0.1 * 0.9 / 2000) ** 0.5, share
    assert rolls != [resign_playthrough_roll(2027, i, 0.1) for i in range(2000)]
    assert not any(resign_playthrough_roll(2026, i, 0.0) for i in range(100))
    assert all(resign_playthrough_roll(2026, i, 1.0) for i in range(100))
    # the slot and the order games start in do not matter: only (base, dole index)
    t = ResignTracker(config=ResignConfig(threshold=-0.9, playthrough=0.5), batch_size=3, game_rng_base=2026)
    order = [7, 3, 11, 0, 5, 9]
    for k, index in enumerate(order):
        t.start_game(k % 3, index)
        assert t.playthrough[k % 3] == resign_playthrough_roll(2026, index, 0.5)



def test_each_new_game_rolls_its_playthrough_from_its_dole_index_not_its_arrival_order() -> None:
    """The production bind (``SelfplayState._bind_game_rng``, run for every new game at
    create and recycle) hands the tracker the game's doled index: here the indices
    arrive out of order, as the replayed games of a resumed process do."""
    from chess_anti_engine.selfplay.opening import OpeningConfig
    from chess_anti_engine.selfplay.state import SelfplayState

    base, indices = 2026, [5, 3, 8, 1]
    rolls = [resign_playthrough_roll(base, i, 0.5) for i in indices]
    assert rolls != [resign_playthrough_roll(base, k, 0.5) for k in range(len(indices))], "pick another base"
    tracker = ResignTracker(config=ResignConfig(threshold=-0.9, playthrough=0.5), batch_size=2, game_rng_base=base)
    state = SimpleNamespace(game_rng_base=base, doled_game_indices=indices, game_rngs=[None, None], games_doled=0,
                            slot_dole_index=[-1, -1], opening_source_arr=["book1", "book1"],
                            boards=[None, None], opening=OpeningConfig(), net_color_arr=np.zeros(2, dtype=np.int8),
                            resign=tracker)
    seen = []
    for k in range(len(indices)):
        slot = k % 2
        SelfplayState._bind_game_rng(cast(Any, state), slot, doled=True)
        seen.append(tracker.playthrough[slot])
    assert seen == rolls

def _game(result: str, *, side: str | None, played_out: bool = True, ply: int = 40, total: int = 80,
          start: int = 10) -> dict[str, Any]:
    resign = None
    if side is not None:
        trig = ResignTrigger(ply=ply, plies_played=ply - start, value=-0.97, white=side == "white",
                             played_out=played_out)
        resign = collect_mod._resign_record(trig, result)
    return {"result": result, "resolution": "natural" if played_out or side is None else "resign",
            "total_plies": total if played_out or side is None else ply + 1, "start_ply": start, "resign": resign}


def test_false_resign_accounting_on_constructed_games() -> None:
    games = [
        _game("0-1", side="white"),  # white met the condition and lost: right
        _game("1/2-1/2", side="white"),  # drawn after the trigger: wrong
        _game("1-0", side="white"),  # won after the trigger: wrong
        _game("*", side="black"),  # unresolved (survived the cap): wrong
        _game("1-0", side="black"),  # black lost: right
        _game("0-1", side="black", played_out=False),  # resigned: real end unknown
        _game("1-0", side=None),  # never met the condition
    ]
    assert [g["resign"] and g["resign"]["wrong"] for g in games] == [False, True, True, True, False, None, None]
    st = resign_generation_stats(games, threshold=-0.95, consecutive=2, min_ply=0, playthrough=0.1, false_max=0.05)
    assert (st["games"], st["resigned"], st["triggered"], st["played_out"], st["played_out_wrong"]) == (7, 1, 6, 5, 3)
    assert st["false_resign_rate"] == pytest.approx(3 / 5)
    assert st["false_resign_wilson95"] == pytest.approx(list(wilson_interval(3, 5)))
    # the played-out triggered games went 80 - 41 = 39 plies further on average
    assert st["plies_saved_estimate"] == pytest.approx(39.0)
    assert st["plies_played"] == 6 * 70 + 31
    assert st["counts_plies"] == "full_search_only"



# canonical(asdict(GameProvenance)) of one fixed game, produced by the code before resign (main at 61cae3039).
_PRE_RESIGN_PROVENANCE = (
    '{"cap_reached":false,"final_fen":"8/8/8/8/8/5k2/8/4K2R w K - 0 1","game_id":7,"native_result":"1-0",'
    '"natural_result":"1-0","played_move_indices":[5],"records":[{"has_policy":true,"is_sf_refute_opp":false,'
    '"move_offset":0,"ply_index":0,"pov_color":true}],"resolution":"natural","resolved_result":"1-0",'
    '"result":"1-0","retained_samples":1,"start":{"is_selfplay":true,"net_color":true,"opening_moves":[],'
    '"opening_source":"test","root_fen":"8/8/8/8/8/5k2/8/4K2R w K - 0 1","slot":1,'
    '"start_fen":"8/8/8/8/8/5k2/8/4K2R w K - 0 1","start_ordinal":0,"start_ply":0},'
    '"syzygy_outcome_mode":null,"tablebase_policy_abstained_plies":[],"tablebase_policy_applied_plies":[],'
    '"tablebase_rescore_fen":null,"tablebase_rescore_ply":null,"tablebase_rescore_reason":null,'
    '"tablebase_rescore_result":null,"tablebase_rescore_tables":null,"tablebase_witness":{'
    '"asset_identity_scope":"resolved-file-path,size,mtime_ns;not-content-hash",'
    '"asset_inventory_sha256":"0000000000000000000000000000000000000000000000000000000000000000","dtz":null,'
    '"final_fen":"8/8/8/8/8/5k2/8/4K2R w K - 0 1","halfmove_clock":1,"max_pieces":6,"mode":"rule50_match_v1",'
    '"move_offset":1,"moves":["e1g1"],"origin":"NATURAL","result":"1-0",'
    '"root_fen":"8/8/8/8/8/5k2/8/4K2R w K - 0 1","status":null,"turn":false,"wdl":null},"total_plies":1}'
)


def test_a_pre_resign_provenance_restores_and_digests_as_before() -> None:
    """GameProvenance's asdict is identity-bearing: core-finite admit restores a banked audit and requires
    canonical equality (scripts/core_finite_admit.restore_audit), and the identity bench digests every key
    but ``start`` (scripts/bench_selfplay_identity.py). A field added for resign -- even one defaulting to
    None -- would refuse every pre-resign audit and move every digest, so the trigger lives on the tracker."""
    import hashlib

    from scripts.core_finite_admit import restore_audit
    from scripts.core_finite_collect import canonical

    audit = restore_audit(json.loads(_PRE_RESIGN_PROVENANCE))  # refuses an added or defaulted field
    value = dataclasses.asdict(audit)
    assert canonical(value).decode() == _PRE_RESIGN_PROVENANCE
    assert hashlib.sha256(canonical(value)).hexdigest() == (
        "f6695a2723ce26a4ea32cdcb95d35c8c5301d0178611bb358c2354b162d16f40")
    # bench_selfplay_identity.on_game's per-game record, the same bytes as before resign
    bench = json.dumps({k: value[k] for k in sorted(value) if k != "start"}, sort_keys=True, default=str)
    assert hashlib.sha256(bench.encode()).hexdigest() == (
        "00a167ddcb61aa6005da1e49a4336a570fd2c34159e6c60754e2c28e5e30c520")

def test_the_wilson_interval() -> None:
    lo, hi = wilson_interval(0, 100)
    assert lo == 0.0
    assert hi == pytest.approx(0.03699, abs=1e-4)
    lo, hi = wilson_interval(5, 100)
    assert lo == pytest.approx(0.02154, abs=1e-4)
    assert hi == pytest.approx(0.11175, abs=1e-4)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_the_stats_warning_fires_only_above_the_configured_maximum() -> None:
    right = [_game("0-1", side="white") for _ in range(200)]
    resigned = [_game("0-1", side="white", played_out=False) for _ in range(50)]
    quiet = resign_generation_stats(right + resigned, threshold=-0.95, consecutive=1, min_ply=0, playthrough=0.1,
                                    false_max=0.05)
    assert quiet["false_resign_wilson95"][1] < 0.05
    assert quiet["warning"] is None
    wrongs = [_game("1/2-1/2", side="white") for _ in range(10)]
    loud = resign_generation_stats(right + wrongs + resigned, threshold=-0.95, consecutive=1, min_ply=0,
                                   playthrough=0.1, false_max=0.05)
    assert loud["false_resign_wilson95"][1] > 0.05
    assert loud["warning"] is not None
    assert "upper bound" in loud["warning"]
    unmeasured = resign_generation_stats(resigned, threshold=-0.95, consecutive=1, min_ply=0, playthrough=0.1,
                                         false_max=0.05)
    assert unmeasured["warning"] is not None
    assert "unmeasured" in unmeasured["warning"]


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kw", [{"resign_consecutive": 2}, {"resign_min_ply": 4}, {"resign_playthrough": 0.2},
                                {"resign_false_max": 0.1}])
def test_a_resign_option_without_resign_on_is_refused(kw: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="resign is off"):
        validate_settings(CollectSettings(games=4, **kw))


@pytest.mark.parametrize("kw", [{"resign_threshold": 0.0}, {"resign_threshold": -1.5},
                                {"resign_threshold": float("nan")}, {"resign_threshold": -0.9, "resign_consecutive": 0},
                                {"resign_threshold": -0.9, "resign_min_ply": -1},
                                {"resign_threshold": -0.9, "resign_playthrough": 1.5},
                                {"resign_threshold": -0.9, "resign_false_max": 0.0}])
def test_out_of_range_resign_options_are_refused(kw: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="resign_"):
        validate_settings(CollectSettings(games=4, **kw))
    if "resign_false_max" not in kw:
        with pytest.raises(ValueError, match="resign_"):
            GameConfig(**kw)


def test_resign_without_per_game_streams_is_refused() -> None:
    from chess_anti_engine.selfplay import play_batch
    from tests.simple_rl_helpers import QuietStockfish, tiny_model

    with pytest.raises(ValueError, match="per-game RNG streams"):
        play_batch(tiny_model(), device="cpu", rng=np.random.default_rng(0), stockfish=QuietStockfish([0, 1, 0]),
                   games=1, game=GameConfig(resign_threshold=-0.9))


def test_cli_flags_reach_the_collect_settings_and_are_pinned_with_the_off_defaults(tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl.common import COLLECT_SETTINGS_ADDED_SINCE
    from scripts import simple_rl_loop

    # (the added-since tables' agreement with each other is tests/test_simple_rl_union.py's)
    keys = ("resign_threshold", "resign_consecutive", "resign_min_ply", "resign_playthrough", "resign_false_max")
    defaults = {f.name: f.default for f in dataclasses.fields(CollectSettings) if f.name in keys}
    assert defaults == {k: simple_rl_loop.ADDED_SINCE_PINNING[k] for k in keys}
    assert defaults == {k: COLLECT_SETTINGS_ADDED_SINCE[k] for k in keys}
    pooled = {k: v for k, v in defaults.items() if k != "resign_false_max"}
    game_defaults = {f.name: f.default for f in dataclasses.fields(GameConfig) if f.name in pooled}
    assert game_defaults == pooled
    common = ["collect", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path), "--generation", "1"]
    off = simple_rl_loop.collect_settings(simple_rl_loop.parser().parse_args(common))
    assert {k: getattr(off, k) for k in keys} == defaults
    on = simple_rl_loop.collect_settings(simple_rl_loop.parser().parse_args(
        [*common, "--resign-threshold", "-0.95", "--resign-consecutive", "2", "--resign-min-ply", "12",
         "--resign-playthrough", "0.2", "--resign-false-max", "0.03"]))
    assert (on.resign_threshold, on.resign_consecutive, on.resign_min_ply, on.resign_playthrough,
            on.resign_false_max) == (-0.95, 2, 12, 0.2, 0.03)
    game = collect_mod.build_configs(on, {"input_history_encoding": "lc0_root_legacy_meta",
                                          "input_extra_features": "v2_threats"}, tmp_path / "s.txt")["game"]
    assert (game.resign_threshold, game.resign_consecutive, game.resign_min_ply, game.resign_playthrough) == (
        -0.95, 2, 12, 0.2)


# ---------------------------------------------------------------------------
# the real collect path
# ---------------------------------------------------------------------------

def _openings(tmp_path: Path) -> Path:
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps({"id": f"o{i}", "book": 1, "line": ln}) + "\n" for i, ln in enumerate(_LINES)))
    return path


def _settings(**kw: Any) -> CollectSettings:
    base: dict[str, Any] = {"games": 6, "concurrency": 2, "sims": 8, "max_plies": 30, "rows_per_shard": 25,
                            "book_mix": (1.0,), "seed": 77, "collect_procs": 2}
    return CollectSettings(**{**base, **kw})


def _collect(tmp_path: Path, run: str, settings: CollectSettings) -> tuple[dict[str, Any], Path]:
    ckpt = tmp_path / "gen0.pt"
    if not ckpt.exists():
        save_tiny_checkpoint(ckpt)
    gen = tmp_path / run / "gen_0001" / "collect"
    stats = collect_mod.collect_generation(gen_dir=gen, generation=1, checkpoint=ckpt,
                                           train_jsonl=_openings(tmp_path), settings=settings)
    return stats, gen


def _games(gen: Path) -> list[dict[str, Any]]:
    return [json.loads(r) for r in (gen / "games.jsonl").read_text().splitlines() if r.strip()]


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Three collects of the same games: resign off, resign on, and a resign never acted on."""
    tmp = tmp_path_factory.mktemp("resign")
    mp = pytest.MonkeyPatch()
    mp.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    try:
        out: dict[str, Any] = {"tmp": tmp}
        for name, kw in (("off", {}), ("on", {"resign_threshold": _HAIR, "resign_playthrough": 0.25}),
                         ("shadow", {"resign_threshold": _HAIR, "resign_playthrough": 1.0})):
            out[name] = _collect(tmp, name, _settings(**kw))
        return out
    finally:
        mp.undo()


def test_games_end_by_resign_scored_a_loss_with_every_row_labelled_so(runs: dict[str, Any]) -> None:
    stats, gen = runs["on"]
    games = _games(gen)
    resigned = [g for g in games if g["resolution"] == "resign"]
    assert resigned, "no game resigned"
    rows, meta = collect_mod.load_generation_rows(gen, keys=("wdl_target", "ply_index", "root_survivor_q",
                                                             "has_root_survivor_q"))
    for g in resigned:
        r = g["resign"]
        assert r["played_out"] is False
        assert r["wrong"] is None
        assert r["value"] <= _HAIR
        white = r["side"] == "white"
        assert g["result"] == ("0-1" if white else "1-0")
        assert g["total_plies"] == r["ply"] + 1  # the trigger ply's move is played, then the game ends
        sel = np.asarray(meta["game_id"]) == g["game_id"]
        plies = np.asarray(meta["ply_index"])[sel]
        assert plies.max() == r["ply"]  # the trigger ply's row is kept
        labels = np.asarray(rows["wdl_target"])[sel]
        stm_white = plies % 2 == 0  # every opening starts from the initial position (white to move at ply 0)
        # the recorded side is the side to move of the trigger row itself, not a side read back from the record
        assert bool(stm_white[plies.argmax()]) == white
        assert (labels[stm_white == white] == 2).all()
        assert (labels[stm_white != white] == 0).all()
        # the trigger value is the row's survivor completed Q (side-to-move POV)
        at = np.flatnonzero(sel)[plies.argmax()]
        if rows["has_root_survivor_q"][at]:
            assert float(rows["root_survivor_q"][at]) == pytest.approx(r["value"], abs=1e-6)
    st = stats["resign"]
    assert st["resigned"] == len(resigned)
    assert st["games"] == len(games)
    assert st["triggered"] == sum(1 for g in games if g["resign"] is not None)
    assert st["played_out"] == sum(1 for g in games if g["resign"] and g["resign"]["played_out"])


def test_the_option_reaches_every_collect_process(runs: dict[str, Any]) -> None:
    stats, gen = runs["on"]
    assert len(stats["procs"]) == 2
    want = {"threshold": _HAIR, "consecutive": 1, "min_ply": 0, "playthrough": 0.25}
    for rec in stats["procs"]:
        # read from each process's play_batch state (the consumer), not from the settings
        assert rec["resign"]["tracker_config"] == want, rec["proc"]
    games = _games(gen)
    assert sum(r["resign"]["resigned"] for r in stats["procs"]) == sum(g["resolution"] == "resign" for g in games)
    manifest = json.loads((gen / "manifest.json").read_text())
    assert manifest["config"]["dataclasses"]["game"]["resign_threshold"] == _HAIR


def test_resign_off_writes_nothing_new_and_a_shadow_resign_leaves_every_row_identical(runs: dict[str, Any]) -> None:
    off_stats, off = runs["off"]
    shadow_stats, shadow = runs["shadow"]
    assert "resign" not in off_stats
    assert all("resign" not in r for r in off_stats["procs"])
    assert all("resign" not in g for g in _games(off))
    # Playthrough 1.0 meets the condition but never acts on it: the tracker draws
    # nothing from the games' streams and changes no game, so the rows are the
    # same bytes and games.jsonl differs only by the added "resign" entry.
    a, b = content_digest(off), content_digest(shadow)
    assert a["content_sha256"] == b["content_sha256"]
    assert a["rows"] == b["rows"]
    shadow_games = _games(shadow)
    assert any(g["resign"] is not None for g in shadow_games)
    assert all(g["resolution"] != "resign" for g in shadow_games)
    assert [{k: v for k, v in g.items() if k != "resign"} for g in shadow_games] == _games(off)
    assert shadow_stats["resign"]["resigned"] == 0
    assert shadow_stats["resign"]["played_out"] == shadow_stats["resign"]["triggered"] > 0


def test_the_trigger_is_always_a_full_search_ply_under_the_playout_cap(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    stats, gen = _collect(tmp_path, "cap", _settings(games=12, full_prob=0.4, fast_sims=4, collect_procs=1,
                                                     max_plies=40, resign_threshold=_HAIR, resign_playthrough=1.0))
    _, meta = collect_mod.load_generation_rows(gen, keys=("ply_index",))
    # without --fast-value-rows only full-search plies store a row
    full_plies = set(zip(np.asarray(meta["game_id"]).tolist(), np.asarray(meta["ply_index"]).tolist(), strict=True))
    games = _games(gen)
    triggers = [(g["game_id"], g["resign"]["ply"]) for g in games if g["resign"] is not None]
    assert len(triggers) >= 3
    assert all(t in full_plies for t in triggers), triggers
    assert stats["resign"]["counts_plies"] == "full_search_only"


def test_the_stats_warning_is_printed_by_the_collect(runs: dict[str, Any], capsys: pytest.CaptureFixture[str],
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    stats, _ = _collect(runs["tmp"], "warn", _settings(collect_procs=1, resign_threshold=_HAIR,
                                                       resign_playthrough=1.0, resign_false_max=0.001))
    assert stats["resign"]["warning"] is not None
    assert "WARNING generation 1: resign false-resign rate" in capsys.readouterr().err


class _Killed(BaseException):
    """A simulated SIGKILL."""


def test_a_resumed_collect_plays_out_the_same_games(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    # (seed 78, 4 slots: the third committed game is killed with a played-out game in flight past its trigger)
    settings = _settings(games=12, concurrency=4, seed=78, collect_procs=1, rows_per_shard=5,
                         resign_threshold=_HAIR, resign_playthrough=0.5)
    _, plain = _collect(tmp_path, "plain", settings)
    real = collect_mod.append_jsonl
    seen = [0]

    def die_on_third(path: Any, value: Any) -> None:
        seen[0] += 1
        if seen[0] == 3:
            raise _Killed
        real(path, value)

    with monkeypatch.context() as mp:
        mp.setattr(collect_mod, "append_jsonl", die_on_third)
        with pytest.raises(_Killed):
            _collect(tmp_path, "r", settings)
    journal = collect_mod._read_journal(tmp_path / "r" / "gen_0001" / "collect" / collect_mod.PROCS_DIR / "00"
                                        / collect_mod.JOURNAL)
    assert journal
    assert all("v" in e for e in journal)  # resign on: every journaled ply carries its resign value
    last_journaled: dict[int, int] = {}
    for e in journal:
        last_journaled[int(e["i"])] = max(int(e["p"]), last_journaled.get(int(e["i"]), -1))
    stats, gen = _collect(tmp_path, "r", settings)
    assert stats["procs_game_resumed"], "the kill kept no game: nothing was resumed"
    # A game in flight at the kill whose trigger fell inside its journal: the resume REPLAYED that decision.
    replayed = [g for g in _games(gen) if g["dole_index"] in last_journaled and g["resign"] is not None
                and g["resign"]["ply"] <= last_journaled[g["dole_index"]]]
    assert replayed, ("no replayed game triggered inside its journal: the resume did not exercise it", last_journaled)

    def key(g: dict[str, Any]) -> tuple[Any, ...]:
        return g["dole_index"], g["game_id"], g["resolution"], json.dumps(g["resign"], sort_keys=True)

    assert sorted(map(key, _games(gen))) == sorted(map(key, _games(plain)))
    seed = collect_mod.proc_seed(settings, 1, 0)
    for g in _games(gen):
        if g["resign"] is not None:
            assert g["resign"]["played_out"] == resign_playthrough_roll(seed, g["dole_index"], 0.5)


def test_a_tampered_journal_value_changes_the_replayed_decision(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """The collect-level guard that the replay READS the journaled resign value ``v`` (from #1851's review).

    The kill of the resume test above; before resuming, one in-flight game's journaled ``v`` is rewritten to -1.0
    at its first full-search ply, where the original value was above the threshold (so no trigger had happened).
    A replay that reads ``v`` takes that decision: it refuses (a resign before the journal ends) or records a
    different trigger than the straight run. A replay that recomputes the value reproduces the straight run."""
    monkeypatch.setattr(collect_mod, "_open_stockfish", quiet_stockfish)
    settings = _settings(games=12, concurrency=4, seed=78, collect_procs=1, rows_per_shard=5,
                         resign_threshold=_HAIR, resign_playthrough=0.5)
    _, plain = _collect(tmp_path, "plain", settings)
    real = collect_mod.append_jsonl
    seen = [0]

    def die_on_third(path: Any, value: Any) -> None:
        seen[0] += 1
        if seen[0] == 3:
            raise _Killed
        real(path, value)

    with monkeypatch.context() as mp:
        mp.setattr(collect_mod, "append_jsonl", die_on_third)
        with pytest.raises(_Killed):
            _collect(tmp_path, "r", settings)
    jpath = tmp_path / "r" / "gen_0001" / "collect" / collect_mod.PROCS_DIR / "00" / collect_mod.JOURNAL
    batches = [json.loads(x) for x in jpath.read_text().splitlines() if x.strip()]
    lines = [e for b in batches for e in b]
    by_game: dict[int, list[int]] = {}
    for n, e in enumerate(lines):
        by_game.setdefault(int(e["i"]), []).append(n)
    target = None
    for g, idxs in by_game.items():
        first_full = next((n for n in idxs[:-1] if lines[n]["f"] and lines[n]["v"] is not None), None)
        if first_full is not None and lines[first_full]["v"] > _HAIR:
            target = (g, first_full)
            break
    assert target is not None, "no in-flight game with a tamperable journaled ply"
    g, n = target
    lines[n]["v"] = -1.0  # the entries are the batches' own dicts: edited in place
    jpath.write_text("".join(json.dumps(b) + "\n" for b in batches))
    plain_rec = {x["dole_index"]: x["resign"] for x in _games(plain)}
    if not resign_playthrough_roll(collect_mod.proc_seed(settings, 1, 0), g, 0.5):
        # the game resigns on the tampered ply, before its last journaled one: refused
        with pytest.raises(ValueError, match="before its journal ends"):
            _collect(tmp_path, "r", settings)
        return
    _collect(tmp_path, "r", settings)  # played on: the replay records the tampered trigger
    resumed = {x["dole_index"]: x["resign"] for x in _games(tmp_path / "r" / "gen_0001" / "collect")}
    assert resumed[g] != plain_rec[g], ("the replay ignored the journaled value", g, resumed[g], plain_rec[g])
    assert resumed[g]["ply"] == int(lines[n]["p"]), resumed[g]
