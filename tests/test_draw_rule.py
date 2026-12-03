"""The game-end draw rule (#1604): ``claimable`` (legacy) vs ``threefold``.

``threefold`` draws a game only once the position HAS occurred three times, or at
halfmove clock 100 (a mate on that move is still mate); ``claimable`` ends it as
soon as the side to move COULD claim. The threefold count is the C board's.
"""
from __future__ import annotations

from dataclasses import asdict

import chess
import pytest

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.selfplay.config import GameConfig
from chess_anti_engine.selfplay.match import _tally_match_results
from chess_anti_engine.utils.claimable_outcome import (
    DEFAULT_DRAW_RULE,
    DRAW_RULE_CLAIMABLE,
    DRAW_RULE_THREEFOLD,
    is_genuine_threefold,
    outcome_claim_draw,
    outcome_for_rule,
    outcome_threefold,
    recorded_draw_rule,
    result_for_rule,
    validate_draw_rule,
)

START = chess.STARTING_FEN
KNIGHTS = ("g1f3", "g8f6", "f3g1", "f6g8")

# pool_C (rl-deep-fast stage2 phase B) game 1044370781738357156: the strict collect
# scored it a draw at `Q7/2QK1pk1/6p1/8/8/5q2/8/8 b - - 14 101` because black COULD
# play f3h3 into a third occurrence -- although black is winning (Stockfish +510 at
# 1M nodes) and its best move f3a8 does not repeat. Banked in
# ~/chess-artifacts/draw-audit-20261201/out/games_C.jsonl.gz.
ISSUE_1604_MOVES = [
    "e2e4", "c7c5", "c2c3", "d7d5", "e4d5", "d8d5", "g1f3", "g8f6", "b1a3", "b8c6", "d2d4", "c5d4",
    "a3b5", "d5d7", "c1f4", "f6d5", "f4g3", "e7e6", "b5d4", "f8d6", "f1b5", "e8g8", "e1g1", "d6g3",
    "h2g3", "d7c7", "f1e1", "c8d7", "b5c6", "d7c6", "f3e5", "f8d8", "d4c6", "b7c6", "d1f3", "c6c5",
    "a1d1", "h7h6", "c3c4", "d5b4", "d1d7", "d8d7", "e5d7", "a8d8", "d7e5", "b4c2", "e1d1", "d8d1",
    "f3d1", "c7e5", "d1c2", "e5e1", "g1h2", "a7a5", "b2b3", "g7g6", "c2b2", "e6e5", "f2f3", "h6h5",
    "b2a3", "h5h4", "a3c5", "e1g3", "h2h1", "h4h3", "c5c8", "g8g7", "c8h3", "g3e1", "h1h2", "e1d2",
    "h3g3", "d2h6", "h2g1", "h6c1", "g1f2", "c1b2", "f2f1", "a5a4", "b3a4", "b2c1", "g3e1", "c1c4",
    "f1g1", "c4a4", "e1e5", "g7g8", "e5b8", "g8g7", "b8b2", "g7g8", "a2a3", "a4a7", "g1h2", "a7c7",
    "g2g3", "c7c6", "b2b3", "c6c1", "a3a4", "c1d2", "h2h3", "d2h6", "h3g2", "h6d2", "g2f1", "g8g7",
    "g3g4", "g7g8", "b3b5", "d2e3", "f1g2", "e3d2", "g2g3", "d2e1", "g3f4", "e1d2", "f4e4", "d2e1",
    "e4d5", "e1d1", "d5c5", "d1f3", "a4a5", "f3e3", "c5d6", "e3e6", "d6c7", "e6e7", "c7c8", "e7e6",
    "c8b8", "e6d6", "b8a8", "g8h7", "a5a6", "d6c7", "b5b7", "c7d8", "a8a7", "d8d4", "b7b6", "d4d7",
    "a7b8", "d7e8", "b8c7", "e8e7", "c7c6", "e7e6", "c6b7", "e6d7", "b6c7", "d7b5", "b7a7", "h7g7",
    "c7d6", "g7h7", "g4g5", "b5g5", "a7b6", "g5e3", "b6b7", "e3e4", "b7c7", "e4e3", "d6b6", "e3e7",
    "c7c6", "e7e6", "c6b7", "e6e7", "b6c7", "e7b4", "b7c8", "b4g4", "c8d8", "g4h4", "d8e8", "h4d4",
    "a6a7", "d4h8", "e8d7", "h8d4", "d7e7", "h7g7", "a7a8q", "d4h4", "e7d7", "h4h3", "d7d6", "h3g3",
    "d6d7", "g3h3", "d7e7", "h3h4", "e7d6", "h4g3", "d6c6", "g3f3", "c6d7",
]


def play(moves, fen: str = START) -> chess.Board:
    b = chess.Board(fen)
    for u in moves:
        b.push_uci(u)
    return b


def test_issue_1604_reproduction_continues_under_threefold() -> None:
    b = play(ISSUE_1604_MOVES)
    assert b.fen() == "Q7/2QK1pk1/6p1/8/8/5q2/8/8 b - - 14 101"
    claim = outcome_claim_draw(b)
    assert claim is not None
    assert claim.termination == chess.Termination.THREEFOLD_REPETITION
    assert outcome_for_rule(b, DRAW_RULE_CLAIMABLE) == claim       # legacy: drawn here
    assert outcome_for_rule(b, DRAW_RULE_THREEFOLD) is None        # new: black plays on
    assert result_for_rule(b, DRAW_RULE_THREEFOLD) == "*"
    assert not b.is_repetition(3)
    # The game goes on with black's best (non-repeating) move ...
    best = b.copy()
    best.push_uci("f3a8")
    assert outcome_threefold(best) is None
    # ... and the claim move itself makes the genuine threefold, which ends it.
    rep = b.copy()
    rep.push_uci("f3h3")
    assert rep.is_repetition(3)
    out = outcome_threefold(rep)
    assert out is not None
    assert out.termination == chess.Termination.THREEFOLD_REPETITION
    assert out.winner is None


@pytest.mark.parametrize("prefix", [(), ("e2e4",)], ids=["white_to_move", "black_to_move"])
def test_genuine_threefold_ends_exactly_at_the_third_occurrence(prefix) -> None:
    # The knights shuffle returns the position after `prefix` every four plies.
    # With prefix e2e4 the repeated position has BLACK to move (and black's
    # knights shuffle first), so both colours are covered.
    cycle = KNIGHTS if not prefix else ("g8f6", "g1f3", "f6g8", "f3g1")
    moves = list(prefix) + list(cycle) * 2
    b = play(prefix)
    first_claim = None
    for ply, u in enumerate(moves[len(prefix):], start=1):
        b.push_uci(u)
        if first_claim is None and outcome_claim_draw(b) is not None:
            first_claim = ply
        if ply < 8:
            assert outcome_threefold(b) is None, ply
    out = outcome_threefold(b)
    assert out is not None
    assert out.termination == chess.Termination.THREEFOLD_REPETITION
    assert b.is_repetition(3)
    assert CBoard.from_board(b).is_threefold_repetition()
    assert first_claim == 7   # the claimable rule ended the same game one ply earlier


def test_clock_99_plays_on_clock_100_draws_and_a_mate_on_the_100th_ply_is_mate() -> None:
    b = chess.Board("7k/8/6K1/8/8/8/8/R7 w - - 99 120")
    # Claimable: a non-zeroing move would reach clock 100, so it is "drawn" here,
    # although white mates in one.
    assert outcome_claim_draw(b) is not None
    assert outcome_threefold(b) is None
    mate = b.copy()
    mate.push_uci("a1a8")
    assert mate.halfmove_clock == 100
    out = outcome_threefold(mate)
    assert out is not None
    assert out.termination == chess.Termination.CHECKMATE
    assert out.winner == chess.WHITE
    quiet = b.copy()
    quiet.push_uci("a1b1")
    assert quiet.halfmove_clock == 100
    out = outcome_threefold(quiet)
    assert out is not None
    assert out.termination == chess.Termination.FIFTY_MOVES
    assert out.winner is None
    assert result_for_rule(quiet, DRAW_RULE_THREEFOLD) == "1/2-1/2"


def _shuffle(board: chess.Board, n: int) -> chess.Board:
    """n king moves a5<->a4 / h7<->h8 (always reversible, never a capture)."""
    w, bl = ("a5a4", "a4a5"), ("h7h8", "h8h7")
    for i in range(n):
        side = w if board.turn == chess.WHITE else bl
        board.push_uci(side[(i // 2) % 2])
    return board


def test_ep_legality_keys_the_repetition_identically_in_c_and_python_chess() -> None:
    # After c7c5 the ep square c6 is set. With the black rook on h5 the capture
    # b5xc6 would expose the white king on a5 along the fifth rank, so ep is NOT
    # legal: the position equals its later recurrences (python-chess keys the ep
    # square only when legal, and so does the C repetition key).
    pinned = play(["c7c5"], "8/2p4k/8/KP5r/8/8/8/8 b - - 0 1")
    assert pinned.ep_square == chess.C6
    assert not pinned.has_legal_en_passant()
    b = _shuffle(pinned.copy(), 8)
    assert b.is_repetition(3)
    assert is_genuine_threefold(b)
    assert outcome_threefold(b) is not None
    # Without the rook the capture is legal: the post-push position (ep legal) is
    # a DIFFERENT position from its recurrences without ep, so eight plies give
    # only two occurrences of the ep-free position and twelve give three.
    legal = play(["c7c5"], "8/2p4k/8/KP6/8/8/8/8 b - - 0 1")
    assert legal.has_legal_en_passant()
    b8 = _shuffle(legal.copy(), 8)
    assert not b8.is_repetition(3)
    assert not is_genuine_threefold(b8)
    assert outcome_threefold(b8) is None
    b12 = _shuffle(legal.copy(), 12)
    assert b12.is_repetition(3)
    assert is_genuine_threefold(b12)


def test_c_threefold_agrees_with_python_chess_along_shuffling_games() -> None:
    # Every prefix of a few shuffling games: the C count (the decider) and
    # python-chess is_repetition(3) agree ply by ply.
    games = [list(KNIGHTS) * 3, ["e2e4", "e7e5"] + ["g1f3", "b8c6", "f3g1", "c6b8"] * 3,
             # the first king moves forfeit castling rights: earlier positions never recur
             ["d2d4", "d7d5"] + ["e1d2", "e8d7", "d2e1", "d7e8"] * 3]
    for moves in games:
        b = chess.Board()
        for u in moves:
            b.push_uci(u)
            assert is_genuine_threefold(b) == b.is_repetition(3), (moves, b.fen())


def test_rule_names_defaults_and_legacy_reading() -> None:
    assert DEFAULT_DRAW_RULE == DRAW_RULE_THREEFOLD
    assert recorded_draw_rule({}) == DRAW_RULE_CLAIMABLE          # a record before the field
    assert recorded_draw_rule(None) == DRAW_RULE_CLAIMABLE
    assert recorded_draw_rule({"draw_rule": "threefold"}) == DRAW_RULE_THREEFOLD
    with pytest.raises(ValueError, match="draw_rule must be one of"):
        recorded_draw_rule({"draw_rule": "twofold"})
    with pytest.raises(ValueError, match="draw_rule must be one of"):
        validate_draw_rule("claim")
    with pytest.raises(ValueError, match="draw_rule must be one of"):
        outcome_for_rule(chess.Board(), "claim")


def test_game_config_refuses_claimable_on_the_native_route() -> None:
    assert GameConfig().draw_rule == DRAW_RULE_THREEFOLD
    with pytest.raises(ValueError, match="rule50_match_v1"):
        GameConfig(draw_rule=DRAW_RULE_CLAIMABLE)
    with pytest.raises(ValueError, match="draw_rule must be one of"):
        GameConfig(draw_rule="twofold")


def test_match_tally_scores_a_claimable_position_by_the_rule() -> None:
    b = play(ISSUE_1604_MOVES)
    # Unfinished under threefold ("*", the max_plies cap) and drawn under claimable:
    # both tally as draws for a_white; a decided board would not.
    assert _tally_match_results([b], [True], DRAW_RULE_THREEFOLD) == (0, 1, 0)
    assert _tally_match_results([b], [True], DRAW_RULE_CLAIMABLE) == (0, 1, 0)
    mate = chess.Board("7k/8/6K1/8/8/8/8/R7 w - - 99 120")
    mate.push_uci("a1a8")
    assert _tally_match_results([mate], [True], DRAW_RULE_THREEFOLD) == (1, 0, 0)
    assert _tally_match_results([mate], [False], DRAW_RULE_THREEFOLD) == (0, 0, 1)


# ---------------------------------------------------------------------------
# simple_rl: the rule is in the collect plan, the run pin and the source check
# ---------------------------------------------------------------------------

def test_a_collect_resume_under_another_rule_is_refused() -> None:
    from chess_anti_engine.simple_rl.collect import CollectSettings, refuse_draw_rule_change

    strict_old = {"settings": {"syzygy": "/tb"}}                 # a strict plan written before the field
    native_old = {"settings": {"syzygy": None}}                  # a native plan written before the field
    refuse_draw_rule_change(strict_old, CollectSettings(games=2, syzygy="/tb", draw_rule="claimable"))
    with pytest.raises(ValueError, match="draw-rule claimable"):
        refuse_draw_rule_change(strict_old, CollectSettings(games=2, syzygy="/tb"))       # the new default
    refuse_draw_rule_change(native_old, CollectSettings(games=2))       # the native route was always threefold
    with pytest.raises(ValueError, match="draw-rule threefold"):
        refuse_draw_rule_change({"settings": {"syzygy": "/tb", "draw_rule": "threefold"}},
                                CollectSettings(games=2, syzygy="/tb", draw_rule="claimable"))


def test_collect_settings_refuse_claimable_without_the_strict_route() -> None:
    from chess_anti_engine.simple_rl.collect import CollectSettings, build_configs, validate_settings

    assert CollectSettings(games=2).draw_rule == DRAW_RULE_THREEFOLD
    with pytest.raises(ValueError, match="needs --syzygy"):
        validate_settings(CollectSettings(games=2, draw_rule="claimable"))
    with pytest.raises(ValueError, match="draw_rule must be one of"):
        validate_settings(CollectSettings(games=2, draw_rule="twofold"))
    from pathlib import Path

    from chess_anti_engine.model import ModelConfig
    arch = asdict(ModelConfig())
    for rule in DRAW_RULES_ALL:
        game = build_configs(CollectSettings(games=2, syzygy="/tb", draw_rule=rule), arch, Path("unused"))["game"]
        assert game.draw_rule == rule                           # reaches the GameConfig the manager reads


DRAW_RULES_ALL = ("claimable", "threefold")


def _pinned_run(tmp_path, *flags: str):
    from scripts import simple_rl_loop as loop

    run = tmp_path / "run"
    run.mkdir()
    argv = ["run", "--run-dir", str(run), "--openings-dir", str(tmp_path), "--generations", "1", "--random-init",
            *flags]
    return loop, run, argv


@pytest.mark.parametrize(("syzygy", "collect", "refused", "remedy"), [
    # Native route: the collect already played the genuine threefold, but every arena
    # ended games on a claim, so only the arena's rule must be pinned back (review 4763926992).
    (None, "threefold", ["--draw-rule", "threefold"], "--eval-draw-rule claimable"),
    (None, "threefold", ["--draw-rule", "claimable"], "--draw-rule threefold --eval-draw-rule claimable"),
    # Strict route: both were claimable; --draw-rule claimable restores both.
    ("/tb", "claimable", ["--draw-rule", "threefold"], "--draw-rule claimable"),
])
def test_a_run_pinned_before_the_flag_resumes_only_under_its_own_rules(tmp_path, syzygy, collect, refused,
                                                                     remedy) -> None:
    import json

    loop, run, argv = _pinned_run(tmp_path, *(["--syzygy", syzygy] if syzygy else []))
    loop.check_run_config(loop.parser().parse_args(argv), run)
    stored = json.loads((run / "run_config.json").read_text())
    stored["settings"].pop("draw_rule")                          # as written before the flags
    stored["settings"].pop("eval_draw_rule")
    (run / "run_config.json").write_text(json.dumps(stored))
    with pytest.raises(SystemExit, match=rf"run settings differ.*draw_rule {collect}, eval_draw_rule claimable: "
                                         rf"pass {remedy} to continue"):
        loop.check_run_config(loop.parser().parse_args([*argv, *refused]), run)
    resume = remedy.split()
    loop.check_run_config(loop.parser().parse_args([*argv, *resume]), run)   # accepted: the run as it was pinned
    a = loop.parser().parse_args([*argv, *resume])
    assert (a.draw_rule, loop.eval_draw_rule(a)) == (collect, "claimable")
    assert json.loads((run / "run_config.json").read_text())["changes"] == []
    assert loop.parser().parse_args(argv).draw_rule == "threefold"


def test_the_arenas_rule_is_pinned_as_played_not_as_the_flag_was_spelt(tmp_path) -> None:
    import json

    loop, run, argv = _pinned_run(tmp_path, "--syzygy", "/tb", "--draw-rule", "claimable")
    loop.check_run_config(loop.parser().parse_args(argv), run)
    assert json.loads((run / "run_config.json").read_text())["settings"]["eval_draw_rule"] == "claimable"
    loop.check_run_config(loop.parser().parse_args([*argv, "--eval-draw-rule", "claimable"]), run)  # same rule
    with pytest.raises(SystemExit, match=r"eval_draw_rule claimable: pass --eval-draw-rule claimable to continue"):
        loop.check_run_config(loop.parser().parse_args([*argv, "--eval-draw-rule", "threefold"]), run)
    loop.check_run_config(loop.parser().parse_args([*argv, "--eval-draw-rule", "threefold",
                                                    "--allow-config-change"]), run)
    stored = json.loads((run / "run_config.json").read_text())
    assert stored["settings"]["eval_draw_rule"] == "threefold"
    assert stored["changes"][0]["diff"] == {"eval_draw_rule": {"was": "claimable", "now": "threefold"}}


def test_an_arm_must_play_its_source_collects_rule() -> None:
    from chess_anti_engine.simple_rl.collect import CollectSettings
    from chess_anti_engine.simple_rl.reference import settings_diff

    src = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(CollectSettings(games=2, syzygy="/tb")).items()}
    src.pop("draw_rule")                                          # sealed before the field: claimable
    manifest = {"config": {"settings": src}}
    assert "draw_rule" not in settings_diff(manifest, CollectSettings(games=2, syzygy="/tb", draw_rule="claimable"))
    assert settings_diff(manifest, CollectSettings(games=2, syzygy="/tb"))["draw_rule"] == {
        "source": "claimable", "arm": "threefold"}


def test_claimable_is_python_chess_claim_draw_ply_by_ply() -> None:
    # The legacy rule is the old call, unchanged: every ply of the #1604 game and
    # of a shuffling game gives the identical Outcome / result string.
    for moves in (ISSUE_1604_MOVES, list(KNIGHTS) * 3):
        b = chess.Board()
        for u in moves:
            b.push_uci(u)
            assert outcome_for_rule(b, DRAW_RULE_CLAIMABLE) == b.outcome(claim_draw=True)
            assert result_for_rule(b, DRAW_RULE_CLAIMABLE) == b.result(claim_draw=True)


@pytest.mark.parametrize(("flags", "rule"), [
    (["--draw-rule", "claimable"], "claimable"),
    (["--draw-rule", "threefold"], "threefold"),
    ([], "threefold"),
    (["--eval-draw-rule", "claimable"], "claimable"),             # a native pre-#1604 run's arena
    (["--draw-rule", "claimable", "--eval-draw-rule", "threefold"], "threefold"),
])
def test_the_simple_rl_arena_is_launched_under_the_runs_rule(tmp_path, flags, rule) -> None:
    # A claimable run must not be evaluated under the threefold default (review M5);
    # --eval-draw-rule, when given, decides the arena's rule alone (review 4763926992).
    from scripts import simple_rl_loop as loop

    from chess_anti_engine.simple_rl.evaluate import arena_command
    a = loop.parser().parse_args(["run", "--run-dir", str(tmp_path / "r"), "--openings-dir", str(tmp_path),
                                  "--generations", "1", "--random-init", "--eval-opening-plies", "16", *flags])
    settings = loop.eval_settings(a)
    assert settings.draw_rule == rule
    cmd = arena_command(candidate=tmp_path / "a.pt", reference=tmp_path / "b.pt", openings_pgn=tmp_path / "o.pgn",
                        out=tmp_path / "out.jsonl", label="x", settings=settings)
    assert cmd[cmd.index("--draw-rule") + 1] == rule


# ---------------------------------------------------------------------------
# The strict verifier re-resolves under the RECORDED rule (review M9)
# ---------------------------------------------------------------------------

def _verify_shuffle(monkeypatch, cfg_rule: str | None, played_rule: str):
    """Seven knight-shuffle plies from the start: claimable, not a threefold.
    The game was played (and its witness resolved) under ``played_rule``; the
    producer config records ``cfg_rule`` (None = written before the field)."""
    from types import SimpleNamespace
    from typing import Any, cast

    from chess_anti_engine import verified_outcome
    from chess_anti_engine.encoding import rep_fix
    from chess_anti_engine.moves.encode import move_to_index
    from chess_anti_engine.selfplay.finalize import _stable_game_id
    from chess_anti_engine.selfplay.strict_tb import StrictSelfplayTablebase
    from chess_anti_engine.utils import syzygy_config

    monkeypatch.setattr(syzygy_config, "validate_selfplay_syzygy", lambda _cfg: None)
    monkeypatch.setattr(rep_fix, "current", lambda: True)
    owner = object.__new__(StrictSelfplayTablebase)
    owner.tablebase = cast(Any, SimpleNamespace(wdl={}, dtz={}, probe_wdl=None, probe_dtz=None))
    owner._closed = False
    owner.asset_inventory_sha256 = "a" * 64
    path = "/nonexistent/syzygy"
    verifier = object.__new__(verified_outcome.VerifiedOutcomeVerifier)
    verifier.closed, verifier.path, verifier.collection_uuid, verifier.concurrent_slots = False, path, "u", 1
    verifier.owner = owner
    for k in ("source_revision", "actor_sha256", "served_state_sha256", "run_uuid", "generation"):
        setattr(verifier, k, "x")
    board = chess.Board()
    played = []
    for u in KNIGHTS + KNIGHTS[:3]:
        move = chess.Move.from_uci(u)
        played.append(move_to_index(move, board))
        board.push(move)
    witness = owner.resolve(board.copy(stack=True), move_offset=len(played), draw_rule=played_rule)
    result = witness.result
    natural = result_for_rule(board, played_rule)
    cfg = {"syzygy_outcome_mode": "rule50_match_v1", "syzygy_rescore_policy": True, "syzygy_path": path,
           "stockfish_syzygy_path": path, "history_rep_fix": True, "max_plies": len(played)}
    if cfg_rule is not None:
        cfg["draw_rule"] = cfg_rule
    start = {"start_ordinal": 0, "slot": 0, "is_selfplay": True, "root_fen": START, "opening_moves": [],
             "start_fen": START, "start_ply": 0, "opening_source": "book"}
    audit = {"start": start, "played_move_indices": played, "final_fen": board.fen(), "total_plies": len(played),
             "native_result": str(CBoard.from_board(board).result()), "cap_reached": True,
             "game_id": _stable_game_id(start_fen=START, opening_source="book",
                                        move_trace=",".join(str(x) for x in played), result=result,
                                        total_plies_played=len(played)),
             "tablebase_witness": verified_outcome.plain(witness), "tablebase_rescore_result": None, "result": result,
             "resolved_result": result, "natural_result": natural,
             "resolution": "natural" if witness.origin == "NATURAL" else "unresolved",
             "retained_samples": 0, "tablebase_policy_applied_plies": [], "tablebase_policy_abstained_plies": [],
             "records": []}
    planned = {"start_ordinal": 0, "physical_game_id": "u:0", "root_fen": START, "opening_moves": []}
    return witness, verifier.verify(audit, planned, cfg)


@pytest.mark.parametrize(("cfg_rule", "played_rule", "origin"), [
    ("threefold", "threefold", "UNRESOLVED"),   # a claimable position plays on under threefold
    ("claimable", "claimable", "NATURAL"),
    (None, "claimable", "NATURAL"),             # a config before the field: claimable
])
def test_the_verifier_re_resolves_under_the_recorded_rule(monkeypatch, cfg_rule, played_rule, origin) -> None:
    witness, proof = _verify_shuffle(monkeypatch, cfg_rule, played_rule)
    assert witness.origin == origin
    assert proof.payload["scientific_class"] == origin


@pytest.mark.parametrize(("cfg_rule", "played_rule"), [("threefold", "claimable"), ("claimable", "threefold")])
def test_the_verifier_refuses_a_game_played_under_another_rule(monkeypatch, cfg_rule, played_rule) -> None:
    with pytest.raises(ValueError, match="differ from witness"):
        _verify_shuffle(monkeypatch, cfg_rule, played_rule)


def test_bench_arena_identity_pins_claimable_across_revisions() -> None:
    # The cross-revision digest bench must not inherit the new default (#1604).
    from scripts import bench_arena_identity as bench

    def new_tree(*, draw_rule: str = "threefold") -> None:
        del draw_rule

    def pre_1604(a: int = 0) -> None:
        del a

    assert bench._draw_rule_kwargs(new_tree, "claimable") == {"draw_rule": "claimable"}
    assert bench._draw_rule_kwargs(new_tree, "threefold") == {"draw_rule": "threefold"}
    assert bench._draw_rule_kwargs(pre_1604, "claimable") == {}
    with pytest.raises(SystemExit, match="predates #1604"):
        bench._draw_rule_kwargs(pre_1604, "threefold")
    import inspect
    src = inspect.getsource(bench.main)
    assert 'default="claimable"' in src
    assert "**rule_kw" in src


def test_the_bt4_joint_experiment_arena_passes_no_draw_rule_to_its_frozen_runtime() -> None:
    # #1604: no test drives this owner-run launcher's arena stage, so read its
    # command literal. The arena runs in TRAIN, the manifest-pinned frozen
    # runtime, which predates --draw-rule (its argparse would refuse the flag)
    # and plays only claimable, as the registered screen's banked cells were.
    import ast
    from pathlib import Path

    tree = ast.parse((Path(__file__).resolve().parents[1] / "scripts" / "bt4_joint_experiment.py").read_text())
    commands = [[e.value for e in node.elts if isinstance(e, ast.Constant)]
                for node in ast.walk(tree) if isinstance(node, ast.List)
                and any(isinstance(e, ast.Constant) and e.value == "scripts/arena_standard.py" for e in node.elts)]
    assert len(commands) == 1
    cmd = commands[0]
    assert "--draw-rule" not in cmd
