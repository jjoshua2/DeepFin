"""Per-game value weighting, numpy core (chess_anti_engine/simple_rl/game_weighting.py): the three schemes' weights
and their normalisation, the game-table checks, the weight report and the held-out screen's metrics. No torch."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.simple_rl import game_weighting as gw


def _games(lengths: list[int]) -> np.ndarray:
    return np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)


def test_the_three_schemes_weight_rows_by_n_to_the_minus_alpha_with_mean_one() -> None:
    game = _games([2, 8, 32])
    value = np.ones(game.size, dtype=bool)
    n = gw.value_rows_per_game(game, value, 3)
    assert n.tolist() == [2, 8, 32]
    pos, c = gw.scheme_weights(game, value, n, "position")
    assert np.all(pos == 1.0)
    assert c == 1.0
    for scheme, alpha in (("sqrt", 0.5), ("game", 1.0)):
        w, _ = gw.scheme_weights(game, value, n, scheme)
        assert w.mean() == pytest.approx(1.0)
        per_row = [w[game == g][0] for g in range(3)]
        assert per_row[0] / per_row[1] == pytest.approx((8 / 2) ** alpha)
        assert per_row[1] / per_row[2] == pytest.approx((32 / 8) ** alpha)
    w, _ = gw.scheme_weights(game, value, n, "game")
    totals = np.bincount(game, weights=w)
    assert np.allclose(totals, totals[0])  # every game the same total weight
    with pytest.raises(ValueError, match="value_game_weighting must be one of"):
        gw.exponent("linear")


def test_n_counts_only_value_rows_and_other_rows_get_zero_weight() -> None:
    game = _games([4, 4])
    value = np.array([1, 0, 1, 0, 1, 1, 1, 1], dtype=bool)  # game 0: 2 value rows, game 1: 4
    n = gw.value_rows_per_game(game, value, 2)
    assert n.tolist() == [2, 4]
    w, _ = gw.scheme_weights(game, value, n, "game")
    assert not w[~value].any()
    assert w[value].mean() == pytest.approx(1.0)  # normalised over the VALUE rows
    assert w[value & (game == 0)].sum() == pytest.approx(w[value & (game == 1)].sum())


def test_a_clean_game_table_verifies_and_records_its_counts() -> None:
    gid = np.array([10, 10, 10, 11, 11, 12])
    ply = np.array([0, 1, 2, 0, 1, 0])
    shard = np.array([0, 0, 0, 0, 0, 1])
    lines = {10: {"rows": 3}, 11: {"rows": 2}, 12: {"rows": 1}, 13: {"rows": 0}}
    rec = gw.verify_collect_games(gid, ply, shard, lines, label="c")
    assert rec == {"rows": 6, "games": 3, "shards": 2, "games_jsonl": "rows match", "games_jsonl_lines": 4,
                   "games_without_rows": 1}
    assert gw.verify_collect_games(gid, ply, shard, None, label="c")["games_jsonl"] == "absent"
    no_rows = gw.verify_collect_games(gid, ply, shard, {10: {}, 11: {}, 12: {}}, label="c")
    assert "presence only" in no_rows["games_jsonl"]


@pytest.mark.parametrize(("damage", "match"), [
    ("split", "more than one shard"),
    ("dup_ply", r"\(game, ply\) pair"),
    ("jsonl_rows", "disagree"),
    ("jsonl_missing", "missing from games.jsonl"),
])
def test_a_game_table_that_does_not_verify_is_refused(damage: str, match: str) -> None:
    gid = np.array([10, 10, 10, 11, 11])
    ply = np.array([0, 1, 2, 0, 1])
    shard = np.zeros(5, dtype=np.int64)
    lines = {10: {"rows": 3}, 11: {"rows": 2}}
    if damage == "split":
        shard[2] = 1
    elif damage == "dup_ply":
        ply[2] = 1
    elif damage == "jsonl_rows":
        lines[11] = {"rows": 4}
    elif damage == "jsonl_missing":
        del lines[11]
    with pytest.raises(gw.GameTableRefused, match=match):
        gw.verify_collect_games(gid, ply, shard, lines, label="c")


def _shared(*collects: dict[int, int | None]) -> list[dict[str, Any]]:
    """Collects a, b, ... given as {game id: dole index}."""
    src = np.array([i for i, games in enumerate(collects) for _ in games])
    ids = np.array([g for games in collects for g in games])
    return gw.refuse_cross_source_games(src, ids, labels=["a", "b", "c"], lines=[
        {"rows": 2, "result": "1-0", "dole_index": i} for games in collects for i in games.values()])


def test_a_game_id_in_two_collects_is_a_copy_unless_it_was_dealt_at_another_place() -> None:
    game, _, ids = gw.dense_game_index(np.array([0, 0, 1, 1]), np.array([5, 5, 5, 7]))
    assert game.tolist() == [0, 0, 1, 2]
    assert ids.tolist() == [5, 5, 7]
    assert _shared({5: 0, 6: 1}, {7: 0, 8: 1}) == []
    assert _shared({5: 0, 6: 251}, {6: 625, 8: 0}, {9: 3, 6: 0}) == [
        {"game_id": 6, "collects": ["a", "b", "c"], "dole_index": [251, 625, 0]}]
    copies: list[dict[int, int | None]] = [{7: 0, 6: 251}, {7: 0, 6: None}]
    for copy in copies:  # one copied game is enough, and so is a place that was not recorded
        with pytest.raises(gw.GameTableRefused, match=r"more than once in the window.*another place"):
            _shared({5: 0, 6: 251}, copy)
    with pytest.raises(gw.GameTableRefused, match="another place"):
        _shared({6: 1}, {6: 2}, {6: 1})
    with pytest.raises(gw.GameTableRefused, match="another place"):
        gw.refuse_cross_source_games(np.array([0, 1]), np.array([5, 5]), labels=["a", "b"], lines=[None, None])
    limit = gw.MAX_PLAYED_AGAIN
    first: dict[int, int | None] = {g: g for g in range(20)}
    assert len(_shared(first, {g: g + 1 for g in range(limit)})) == limit
    with pytest.raises(gw.GameTableRefused, match=f"more than {limit} games come twice"):
        _shared(first, {g: g + 1 for g in range(limit + 1)})


def test_two_games_of_one_id_in_a_collect_are_told_apart_by_the_order_of_the_lines(tmp_path: Path) -> None:
    def keys(games: list[tuple[int, int | None, int]], ids: list[int]) -> tuple[list[int], list[int]]:
        path = tmp_path / "games.jsonl"
        path.write_text("".join(json.dumps({"game_id": g, "dole_index": i, "rows": n}) + "\n" for g, i, n in games))
        lines = gw.read_games_jsonl(path)
        assert lines is not None
        return list(lines), gw.game_keys(np.array(ids), lines, label="c").tolist()

    assert keys([(5, 0, 2), (6, 1, 1)], [6, 5, 5]) == ([5, 6], [6, 5, 5])  # no repeated id: the order is not asked for
    assert keys([(5, 0, 2), (6, 1, 1), (5, 2, 3), (5, 3, 1)], [5, 5, 6, 5, 5, 5, 5]) == (
        [5, 6, -2, -3], [5, 5, 6, -2, -2, -2, -3])
    assert keys([(5, 0, 0), (5, 1, 2)], [5, 5]) == ([5, -1], [-1, -1])  # as in run VP's generation 40: one has no row
    for ids in ([5, 6, 5, 5], [5, 5, 6], [5, 5, 5, 6]):
        with pytest.raises(gw.GameTableRefused, match="do not follow"):
            keys([(5, 0, 2), (6, 1, 1), (5, 2, 1)], ids)
    for second in (0, None):
        with pytest.raises(gw.GameTableRefused, match="doubled record"):
            keys([(5, 0, 2), (5, second, 2)], [5] * 4)
    with pytest.raises(gw.GameTableRefused, match="doubled record"):
        keys([(5, None, 2), (5, 0, 2)], [5] * 4)
    again = [{"game_id": 5, "dole_index": 1}, {"game_id": 5, "dole_index": 2}, {"game_id": 5, "dole_index": 2}]
    with pytest.raises(gw.GameTableRefused, match="another place"):  # a copy of the second game is found by its id
        gw.refuse_cross_source_games(np.array([0, 0, 1]), np.array([5, -1, 5]), labels=["a", "b"], lines=again)
    assert gw.refuse_cross_source_games(np.array([0, 0]), np.array([5, -1]), labels=["a", "b"], lines=again[:2]) == [
        {"game_id": 5, "collects": ["a", "a"], "dole_index": [1, 2]}]


def _sf_replay() -> dict[str, np.ndarray]:
    """Stockfish-opponent games, DeepFin's rows only (value rows): 6 short wins of 10 rows and 4 long losses of 40.
    Per game the mean outcome is +0.2; per row it is (60 - 160) / 220."""
    lengths = [10] * 6 + [40] * 4
    game = _games(lengths)
    target = np.where(game < 6, 0, 2)  # win / loss for the side to move (DeepFin)
    value = np.ones(game.size, dtype=bool)
    selfplay = np.zeros(game.size, dtype=bool)
    return {"game": game, "target": target, "value": value, "selfplay": selfplay}


def test_the_report_shows_each_schemes_weight_by_length_outcome_and_opponent() -> None:
    r = _sf_replay()
    n = gw.value_rows_per_game(r["game"], r["value"], 10)
    opponent, result = gw.game_result_classes(r["game"], 10, is_value_row=r["value"], wdl_target=r["target"],
                                              is_selfplay=r["selfplay"])
    assert set(opponent) == {"stockfish"}
    assert result.tolist() == ["win"] * 6 + ["loss"] * 4
    rep = gw.weight_report(r["game"], is_value_row=r["value"], wdl_target=r["target"], n_per_game=n,
                           opponent=opponent, result=result)
    for dim, groups in rep["by"].items():
        for s in gw.VALUE_GAME_WEIGHTINGS:
            assert sum(g["weight_share"][s] for g in groups.values()) == pytest.approx(1.0), (dim, s)
    win = rep["by"]["row_outcome"]["win"]["weight_share"]
    assert win["position"] == pytest.approx(60 / 220)
    assert win["game"] == pytest.approx(0.6)  # 6 of 10 games
    assert win["position"] < win["sqrt"] < win["game"]
    target = rep["mean_outcome_target"]["all"]
    assert target["position"] == pytest.approx((60 - 160) / 220)
    assert target["game"] == pytest.approx(0.2)
    assert rep["mean_outcome_target"]["opponent=stockfish"] == target
    kish = rep["kish_effective_rows"]["all"]
    assert kish["position"] == pytest.approx(220)
    assert kish["game"] < kish["position"]
    assert rep["by"]["game_result"]["stockfish/win"]["games"] == 6


def test_result_classes_read_selfplay_and_games_jsonl() -> None:
    game = _games([2, 2, 2])
    target = np.array([0, 2, 1, 1, 2, 0])  # game 0 decisive, game 1 drawn, game 2 decisive
    value = np.ones(6, dtype=bool)
    opponent, result = gw.game_result_classes(game, 3, is_value_row=value, wdl_target=target,
                                              is_selfplay=np.ones(6, dtype=bool))
    assert opponent.tolist() == ["selfplay"] * 3
    assert result.tolist() == ["decisive", "draw", "decisive"]
    lines = [{"stockfish_opponent": True}, None, {"stockfish_opponent": False}]
    opponent, result = gw.game_result_classes(game, 3, is_value_row=value, wdl_target=target, is_selfplay=None,
                                              games_jsonl_rows=lines)
    assert opponent.tolist() == ["stockfish", "unknown", "selfplay"]
    assert result.tolist()[0] == "mixed"  # a Stockfish game whose DeepFin rows disagree on the outcome


def test_row_metrics_against_the_outcome() -> None:
    sure = np.array([[20.0, 0.0, 0.0], [0.0, 0.0, 20.0]])
    m = gw.row_value_metrics(sure, np.array([0, 2]))
    assert np.allclose(m["nll"], 0.0, atol=1e-6)
    assert np.allclose(m["bias"], 0.0, atol=1e-6)
    flat = gw.row_value_metrics(np.zeros((3, 3)), np.array([0, 1, 2]))
    assert np.allclose(flat["nll"], math.log(3))
    assert np.allclose(flat["brier"], 2 / 3)
    assert flat["bias"].tolist() == pytest.approx([-1.0, 0.0, 1.0])


def test_game_weighting_counts_each_game_once_in_the_summary() -> None:
    game = _games([1, 3])
    m = {"nll": np.array([1.0, 0.0, 0.0, 0.0]), "brier": np.zeros(4), "bias": np.zeros(4),
         "expected_score": np.zeros(4), "outcome_score": np.zeros(4)}
    mask = np.ones(4, dtype=bool)
    assert gw.calibration_summary(game, mask, m, "row")["nll"] == pytest.approx(0.25)
    assert gw.calibration_summary(game, mask, m, "game")["nll"] == pytest.approx(0.5)
    assert gw.calibration_summary(game, np.zeros(4, dtype=bool), m, "row") == {"rows": 0, "games": 0}


def test_the_expected_score_ece_is_zero_when_calibrated_and_positive_when_not() -> None:
    game = np.arange(4)
    m = {"nll": np.zeros(4), "brier": np.zeros(4), "bias": np.zeros(4),
         "expected_score": np.array([0.5, 0.5, -0.5, -0.5]), "outcome_score": np.array([1.0, 0.0, 0.0, -1.0])}
    assert gw.calibration_summary(game, np.ones(4, dtype=bool), m, "row")["ece_expected_score"] == pytest.approx(0.0)
    m["outcome_score"] = np.array([0.0, 0.0, 0.0, 0.0])
    assert gw.calibration_summary(game, np.ones(4, dtype=bool), m, "row")["ece_expected_score"] == pytest.approx(0.5)


def _metrics(nll: np.ndarray) -> dict[str, np.ndarray]:
    z = np.zeros_like(nll)
    return {"nll": nll, "brier": z, "bias": z, "expected_score": z, "outcome_score": z}


def test_the_paired_bootstrap_resamples_whole_games_and_is_seeded() -> None:
    rng = np.random.default_rng(0)
    game = _games([int(x) for x in rng.integers(5, 60, 80)])
    mask = np.ones(game.size, dtype=bool)
    control = _metrics(rng.uniform(0.5, 1.5, game.size))
    same = gw.paired_bootstrap(game, mask, control, control, replicates=200, seed=1)
    assert same["nll"]["row_weighted"] == {"diff": 0.0, "ci95": [0.0, 0.0]}
    better = _metrics(control["nll"] - 0.05)
    p = gw.paired_bootstrap(game, mask, better, control, replicates=200, seed=1)
    assert p["games"] == 80
    assert p["replicates"] == 200
    assert p["nll"]["row_weighted"]["diff"] == pytest.approx(-0.05)
    assert p["nll"]["game_weighted"]["ci95"][1] < 0
    assert gw.paired_bootstrap(game, mask, better, control, replicates=200, seed=1) == p
    # long games better, short games worse: row-weighted and game-weighted readings disagree in sign
    n = np.bincount(game)[game]
    tilt = _metrics(control["nll"] + np.where(n > 30, -0.1, 0.1))
    q = gw.paired_bootstrap(game, mask, tilt, control, replicates=200, seed=1)
    long_rows = float((n > 30).mean())
    assert q["nll"]["row_weighted"]["diff"] == pytest.approx(0.1 * (1 - long_rows) - 0.1 * long_rows)
    games_long = float((np.bincount(game) > 30).mean())
    assert q["nll"]["game_weighted"]["diff"] == pytest.approx(0.1 * (1 - games_long) - 0.1 * games_long)


def test_the_screen_verdict_follows_the_registered_rule() -> None:
    def paired(game_ci: list[float], row_ci: list[float]) -> dict:
        return {"nll": {"game_weighted": {"diff": 0.0, "ci95": game_ci}, "row_weighted": {"diff": 0.0, "ci95": row_ci}}}

    assert gw.screen_verdict(paired([-0.02, -0.001], [-0.01, 0.001])) == "PROMISING"
    assert gw.screen_verdict(paired([-0.02, -0.001], [-0.01, 0.003])) == "NEUTRAL"  # row cost not ruled out
    assert gw.screen_verdict(paired([-0.02, 0.001], [-0.01, 0.001])) == "NEUTRAL"
    assert gw.screen_verdict(paired([-0.02, -0.001], [0.0025, 0.01])) == "HARMFUL"


def test_length_bins_cover_every_count() -> None:
    labels = gw.length_bin_labels()
    assert labels[0] == "1-40"
    assert labels[-1] == "241+"
    assert [labels[i] for i in gw.length_bin(np.array([1, 40, 41, 240, 241, 999]))] == [
        "1-40", "1-40", "41-80", "161-240", "241+", "241+"]


def test_the_report_puts_another_per_row_weight_beside_the_schemes() -> None:
    """A cap of 8 value rows per game (as --value-rows-per-game 8 would weight it): the short wins keep 8 of 10
    rows, the long losses 8 of 40, so per game the cap equals the game scheme here, with fewer rows behind it."""
    r = _sf_replay()
    n = gw.value_rows_per_game(r["game"], r["value"], 10)
    opponent, result = gw.game_result_classes(r["game"], 10, is_value_row=r["value"], wdl_target=r["target"],
                                              is_selfplay=r["selfplay"])
    rank = np.concatenate([np.arange(k) for k in [10] * 6 + [40] * 4])
    cap = (rank < 8).astype(np.float64)
    cap *= r["value"].sum() / cap.sum()
    rep = gw.weight_report(r["game"], is_value_row=r["value"], wdl_target=r["target"], n_per_game=n,
                           opponent=opponent, result=result, extra={"cap8": cap})
    assert rep["schemes"] == [*gw.VALUE_GAME_WEIGHTINGS, "cap8"]
    win = rep["by"]["row_outcome"]["win"]["weight_share"]
    assert win["cap8"] == pytest.approx(win["game"])
    assert rep["mean_outcome_target"]["all"]["cap8"] == pytest.approx(0.2)
    kish = rep["kish_effective_rows"]["all"]
    assert kish["cap8"] == pytest.approx(80)  # 80 chosen rows of equal weight
    assert kish["cap8"] < kish["game"]  # the game scheme spreads the same per-game weight over all 220 rows
    with pytest.raises(ValueError, match="shadows"):
        gw.weight_report(r["game"], is_value_row=r["value"], wdl_target=r["target"], n_per_game=n,
                         opponent=opponent, result=result, extra={"game": cap})
    for invalid in (cap * np.nan, -cap, cap[:1], np.zeros_like(cap)):
        with pytest.raises(ValueError, match="invalid extra weight"):
            gw.weight_report(r["game"], is_value_row=r["value"], wdl_target=r["target"], n_per_game=n,
                             opponent=opponent, result=result, extra={"cap8": invalid})


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_data_cannot_receive_a_screen_verdict(bad: float) -> None:
    game, mask = np.arange(2), np.ones(2, bool)
    with pytest.raises(ValueError, match="finite"):
        gw.row_value_metrics(np.array([[bad, 0, 1]]), np.array([0]))
    with pytest.raises(ValueError, match="finite"):
        gw.row_value_metrics(np.zeros((2, 3)), np.array([bad, 1]))
    broken, ok = _metrics(np.array([bad, 1.0])), _metrics(np.ones(2))
    with pytest.raises(ValueError, match="finite"):
        gw.calibration_summary(game, mask, broken, "row")
    with pytest.raises(ValueError, match="finite"):
        gw.paired_bootstrap(game, mask, ok, broken, replicates=10, seed=2)
    with pytest.raises(ValueError, match="finite"):
        gw.paired_bootstrap(game, np.array([1.0, bad]), ok, ok, replicates=10, seed=2)
    for side in ("game_weighted", "row_weighted"):
        for field in ("diff", "lo", "hi"):
            record = gw.paired_bootstrap(game, mask, ok, ok, replicates=10, seed=2)
            entry = record["nll"][side]
            if field == "diff":
                entry["diff"] = bad
            else:
                entry["ci95"][int(field == "hi")] = bad
            with pytest.raises(ValueError, match="finite"):
                gw.screen_verdict(record)


def test_screen_refuses_invalid_shapes_classes_intervals_and_overflow() -> None:
    for logits, target in [(np.zeros((2, 2)), [0, 1]), (np.zeros((2, 3)), [0]), (np.zeros((1, 3)), [-1]),
                           (np.zeros((1, 3)), [0.2]), (np.array([[1e308, 0, -1e308]]), [0])]:
        with pytest.raises(ValueError, match="finite"):
            gw.row_value_metrics(logits, np.array(target))
    ok = _metrics(np.ones(2))
    with pytest.raises(ValueError, match="positive"):
        gw.paired_bootstrap(np.arange(2), np.ones(2, bool), ok, ok, replicates=0, seed=2)
    result = gw.paired_bootstrap(np.arange(2), np.ones(2, bool), ok, ok, replicates=5, seed=2)
    result["nll"]["game_weighted"]["ci95"] = [0.1, -0.1]
    with pytest.raises(ValueError, match="ordered"):
        gw.screen_verdict(result)
