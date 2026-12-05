"""#1777: a root whose search value is a PROVEN draw stores search WDL (0, 1, 0).

Before the fix a repetition-solved root (and any root whose value is a solved
draw: a genuine threefold child, a tablebase draw, a solved-draw root) stored
the net's raw draw mass with the rest split around q = 0, e.g.
(0.50, 0.0004, 0.50) -- "a coin flip between winning and losing", not a draw.

Three layers, each observed, none read from source:
* the compiled search reports the proven draw (``value_exact_draw_out``);
* both per-ply recorders (C ``batch_process_ply`` and the Python twin) store
  (0, 1, 0) on a flagged row and leave every other row unchanged;
* ``network_turn`` hands the search's flags to the recorder, end to end;
* the simple-RL learner's survivor-Q source keeps a proven draw's stored
  (0, 1, 0) instead of rebuilding a split from q = 0 -- and infers nothing
  for pools collected before the fix (equal float16 W and L are no proof).
What the search PLAYS is unchanged: same policy, action and value.
"""
from __future__ import annotations

from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts.gumbel import (
    REPETITION_DRAW_ANY_TWOFOLD,
    REPETITION_DRAW_IN_TREE_TWOFOLD,
)
from chess_anti_engine.selfplay.config import (
    SEARCH_WDL_DRAW_MODES,
    SEARCH_WDL_DRAW_NET_RAW,
    DiffFocusConfig,
    GameConfig,
)
from chess_anti_engine.selfplay.network_turn import (
    _append_records_via_c,
    _append_records_via_python,
)
from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
from chess_anti_engine.simple_rl.learn import TrainSettings, prepare_targets, proven_draw_rows
from tests.test_repetition_draw_rule import (
    RULES,
    MaterialEval,
    ZeroEval,
    _c_search,
    _cfg,
    _DrawEverywhereProbe,
    _idx,
    _repro_board,
)
from tests.test_search_wdl_draw_mode import (
    _BATCH,
    PROD_SLOPE,
    PROD_WIDTH,
    _ply_inputs,
    _session_state,
    requires_c,
)

_EXACT = [True, False, True, False, False, True]  # rows of the shared _BATCH = 6 ply


# --- the search reports it -------------------------------------------------


def _flags(board: chess.Board, cfg: Any, **kw: Any) -> tuple[list[bool], Any]:
    out: list[bool] = []
    res = _c_search(board, cfg, value_exact_draw_out=out, **kw)
    return out, res


@requires_c
@pytest.mark.parametrize("rule", RULES)
def test_a_repetition_drawn_root_is_reported_and_nothing_it_plays_changes(rule: str) -> None:
    """#1581's repro: under any_twofold the losing side's 3...Nf6 repeats a
    pre-root position, a solved draw with value exactly 0 -> reported. Under
    in_tree_twofold it is searched like any move (value < -0.5) -> not. The
    flag is an observation: the search's policy, action and value are the same
    with and without it."""
    board = _repro_board()
    flags, res = _flags(board, _cfg(rule))
    plain = _c_search(board, _cfg(rule))
    assert res[0][0].tobytes() == plain[0][0].tobytes()
    assert res[1] == plain[1]
    assert res[2] == plain[2]
    if rule == REPETITION_DRAW_ANY_TWOFOLD:
        assert res[1][0] == _idx(board, "g8f6")
        assert res[2][0] == 0.0
        assert flags == [True]
    else:
        assert res[2][0] < -0.5
        assert flags == [False]


@requires_c
@pytest.mark.parametrize("rule", RULES)
def test_a_genuine_threefold_child_is_reported(rule: str) -> None:
    board = _repro_board(("g8f6", "h1g1", "f6h5", "g1h1", "h5f6", "h1g1", "f6h5", "g1h1"))
    flags, res = _flags(board, _cfg(rule))
    assert res[1][0] == _idx(board, "h5f6")
    assert flags == [True]


@requires_c
def test_a_tablebase_draw_root_is_reported() -> None:
    """Every leaf proven a draw by a tablebase stand-in: the root is solved as
    a draw, whatever move is returned."""
    board = chess.Board(_repro_board().fen())
    flags, _res = _flags(board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=128),
                         evaluator=ZeroEval(), tb_probe=_DrawEverywhereProbe())
    assert flags == [True]


class _DecisiveEverywhereProbe:
    """A tablebase stand-in that proves every eligible leaf won (1) or lost
    (-1) for its side to move, so the root and every child is solved decisive."""

    max_pieces = 32

    def __init__(self, status: int) -> None:
        self.status = status

    def apply(self, boards: Any, wdl: Any, indices: Any = None, solved_out: Any = None) -> None:
        del boards, wdl, indices
        if solved_out is not None:
            solved_out[:] = self.status


@requires_c
@pytest.mark.parametrize("status", [1, -1])
def test_a_solved_decisive_root_is_never_reported(status: int) -> None:
    """Review B N1: only a solved DRAW is a proof of a draw; a root or child
    solved as a win or a loss must not be flagged."""
    board = chess.Board(_repro_board().fen())
    flags, _res = _flags(board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=128),
                         evaluator=ZeroEval(), tb_probe=_DecisiveEverywhereProbe(status))
    assert flags == [False]


@requires_c
def test_a_mate_in_one_root_is_not_reported() -> None:
    """The returned child is solved (checkmate) with a decisive value."""
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    flags, res = _flags(board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=64), evaluator=ZeroEval())
    assert res[1][0] == _idx(board, "a1a8")
    assert flags == [False]


@requires_c
def test_the_flag_describes_the_value_not_a_temperature_sampled_move() -> None:
    """Codex P2 (gumbel_c): with runner temperature > 0 the returned action is
    sampled, but the returned value is the survivor's. The flag follows the
    value: the repro's survivor g8f6 is a solved repetition draw (value 0),
    so the row is flagged whichever move was sampled."""
    import dataclasses

    board = _repro_board()
    cfg = dataclasses.replace(_cfg(REPETITION_DRAW_ANY_TWOFOLD), temperature=50.0)
    sampled_away = 0
    for seed in range(24):
        out: list[bool] = []
        res = run_gumbel_root_many_c(None, [board], device="cpu", rng=np.random.default_rng(seed), cfg=cfg,
                                     evaluator=MaterialEval(), vloss_weight=1, value_exact_draw_out=out)
        assert res[2][0] == 0.0  # the survivor's value
        assert out == [True], seed
        sampled_away += int(res[1][0] != _idx(board, "g8f6"))
    assert sampled_away > 0  # the trap is exercised: some draws sampled another move


@requires_c
def test_an_ordinary_decisive_root_is_not_reported() -> None:
    board = chess.Board(_repro_board().fen())
    flags, res = _flags(board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD), evaluator=MaterialEval())
    assert res[2][0] != 0.0
    assert flags == [False]


# --- both recorders store (0, 1, 0) on a flagged row ------------------------


def _game(mode: str) -> GameConfig:
    return GameConfig(search_wdl_draw_mode=mode, sf_wdl_use_cp_logistic=True,
                      sf_wdl_cp_slope=PROD_SLOPE, sf_wdl_cp_draw_width=PROD_WIDTH)


def _inputs(state: Any) -> dict[str, Any]:
    inp = _ply_inputs(state)
    for j, e in enumerate(_EXACT):
        if e:
            inp["values_list"][j] = 0.0  # a proven draw's value is exactly 0
    return inp


def _via_c(game: GameConfig, exact: list[bool] | None) -> np.ndarray:
    state = _session_state(game)
    inp = _inputs(state)
    _append_records_via_c(
        state, list(range(_BATCH)), cb_encode_list=list(state.cboards[:_BATCH]),
        pol_logits=inp["pol_logits"], wdl_logits_raw=inp["wdl_logits"],
        actions=inp["actions"], values_list=inp["values_list"], probs_list=inp["probs_list"],
        gumbel_diags=[None] * _BATCH, is_full_py=[True] * _BATCH,
        sample_weights=[1.0] * _BATCH, diff_focus=DiffFocusConfig(), exact_draws=exact,
    )
    return np.stack([np.asarray(state.samples_per_game[i][0].search_wdl_est) for i in range(_BATCH)])


def _via_python(game: GameConfig, exact: list[bool] | None) -> np.ndarray:
    from chess_anti_engine.encoding import input_plane_count

    state = _session_state(game)
    inp = _inputs(state)
    logits = inp["wdl_logits"].astype(np.float64)
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    wdl_est = (e / e.sum(axis=1, keepdims=True)).astype(np.float32)
    planes = input_plane_count(state.game.input_extra_features)
    _append_records_via_python(
        state, list(range(_BATCH)), xs_batch=np.zeros((_BATCH, planes, 8, 8), dtype=np.float32),
        pol_logits=inp["pol_logits"], wdl_est=wdl_est, probs_list=inp["probs_list"],
        actions=inp["actions"], values_list=inp["values_list"], gumbel_diags=[None] * _BATCH,
        masks_list=[None] * _BATCH, is_full=np.ones(_BATCH, dtype=bool),
        sample_weights=[1.0] * _BATCH, diff_focus=DiffFocusConfig(), exact_draws=exact,
    )
    return np.stack([np.asarray(state.samples_per_game[i][0].search_wdl_est) for i in range(_BATCH)])


@requires_c
@pytest.mark.parametrize("mode", SEARCH_WDL_DRAW_MODES)
def test_the_c_recorder_stores_a_draw_on_flagged_rows_only(mode: str) -> None:
    before = _via_c(_game(mode), None)
    after = _via_c(_game(mode), _EXACT)
    for j, e in enumerate(_EXACT):
        if e:
            np.testing.assert_array_equal(after[j], [0.0, 1.0, 0.0])
            assert before[j][1] < 1.0  # the old encoding: not a draw
            assert before[j][0] == pytest.approx(before[j][2], abs=1e-7)  # ... a W/L split at q = 0
        else:
            np.testing.assert_array_equal(after[j], before[j])


@requires_c
@pytest.mark.usefixtures("python_reference_paths")
@pytest.mark.parametrize("mode", SEARCH_WDL_DRAW_MODES)
def test_the_python_recorder_matches_the_c_recorder_on_flagged_rows(mode: str) -> None:
    py = _via_python(_game(mode), _EXACT)
    for j, e in enumerate(_EXACT):
        if e:
            np.testing.assert_array_equal(py[j], [0.0, 1.0, 0.0])
    np.testing.assert_allclose(py, _via_c(_game(mode), _EXACT), atol=1e-6)


@requires_c
def test_the_c_call_refuses_short_flags() -> None:
    with pytest.raises(ValueError, match="exact_draw too short"):
        _via_c(_game(SEARCH_WDL_DRAW_NET_RAW), [True])


# --- network_turn hands the search's flags to the recorder -------------------


@requires_c
def test_network_turn_passes_the_searchs_flags_to_the_recorder(monkeypatch: pytest.MonkeyPatch) -> None:
    """The compiled search's ``value_exact_draw_out`` reaches the recorder's
    ``exact_draws``, row for row, through a real ``play_batch``-built state."""
    from chess_anti_engine.selfplay import network_turn

    real_search = network_turn._run_gumbel_root_many_c
    assert real_search is not None
    seen: dict[str, Any] = {}

    def search(*args: Any, value_exact_draw_out: list[bool] | None = None, **kw: Any) -> Any:
        res = real_search(*args, value_exact_draw_out=value_exact_draw_out, **kw)
        assert value_exact_draw_out is not None
        value_exact_draw_out[:] = [i % 2 == 0 for i in range(len(value_exact_draw_out))]
        seen["flags"] = list(value_exact_draw_out)
        return res

    real_append = network_turn._append_records_via_c

    def append(*args: Any, exact_draws: list[bool] | None = None, **kw: Any) -> Any:
        seen["exact_draws"] = exact_draws
        return real_append(*args, exact_draws=exact_draws, **kw)

    monkeypatch.setattr(network_turn, "_run_gumbel_root_many_c", search)
    monkeypatch.setattr(network_turn, "_append_records_via_c", append)
    from chess_anti_engine.selfplay import play_batch
    from chess_anti_engine.selfplay.config import SearchConfig, TemperatureConfig
    from chess_anti_engine.selfplay.opening import OpeningConfig
    from tests.selfplay_helpers import FakeStockfish, UniformPolicyValueModel

    play_batch(
        UniformPolicyValueModel().eval(), device="cpu", rng=np.random.default_rng(3),
        stockfish=FakeStockfish([0.0, 1.0, 0.0]), games=2, target_games=2,
        temp=TemperatureConfig(temperature=0.0),
        search=SearchConfig(simulations=4, playout_cap_fraction=1.0, fast_simulations=4),
        opening=OpeningConfig(random_start_plies=0), diff_focus=DiffFocusConfig(enabled=False),
        game=GameConfig(max_plies=2, selfplay_fraction=1.0),
    )
    assert "flags" in seen
    assert seen["exact_draws"] == seen["flags"]
    assert any(seen["flags"])


# --- the learner: the stored (0, 1, 0) is the proof; nothing is inferred ------


def _f16(rows: list[list[float]]) -> np.ndarray:
    """Search WDL as a shard stores it: float16 (replay/shard.py), read back."""
    return np.asarray(rows, np.float32).astype(np.float16).astype(np.float32)


def _rows() -> dict[str, np.ndarray]:
    """Row 0: a proven draw as recorded since #1777. Row 1: the SAME position
    as a pool before the fix stored it (q = 0, the net's 0.0004 draw). Row 2:
    a float16 collision -- search value q = -2.1e-5, not a draw, whose W and L
    round to the same float16 (B's G1 example). Row 3: decisive. Row 4: no
    search target. Row 5: Codex P2 -- a net whose float32 draw is exactly 1.0
    makes the net_raw recorder store (0, 1, 0) whatever the search found;
    survivor q = 0.25 exposes it. Row 6: a near-certain but unproven draw.
    Row 7: the triple with no search target. Row 8: a proven draw from an
    exact shortcut, which withdraws its survivor statistics."""
    q = -2.1e-5
    d = 0.71875
    wdl = _f16([[0.0, 1.0, 0.0], [0.4998, 0.0004, 0.4998],
                [(1 - d + q) / 2, d, (1 - d - q) / 2], [0.6, 0.1, 0.3], [0.45, 0.1, 0.45],
                [0.0, 1.0, 0.0], [0.0005, 0.999, 0.0005], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    assert wdl[2, 0] == wdl[2, 2]  # the collision is real in float16
    assert wdl[6, 1] < 1.0
    return {"x": np.zeros((9, 1), np.float32), "search_wdl": wdl,
            "has_search_wdl": np.array([1, 1, 1, 1, 0, 1, 1, 0, 1], np.uint8),
            "root_survivor_q": np.array([0.0, 0.0, q, 0.3, 0.0, 0.25, 0.0, 0.0, 0.0], np.float32),
            "has_root_survivor_q": np.array([1, 1, 1, 1, 0, 1, 1, 0, 0], np.uint8),
            "root_net_wdl": np.array([[0.4998, 0.0004, 0.4998], [0.4998, 0.0004, 0.4998],
                                      [0.14, d, 0.14], [0.5, 0.2, 0.3], [0.4, 0.2, 0.4],
                                      [0.0, 1.0, 0.0], [0.0005, 0.999, 0.0005], [0.4, 0.2, 0.4],
                                      [0.4, 0.2, 0.4]], np.float32),
            "has_root_net_wdl": np.ones(9, np.uint8)}


_PROVEN = [True, False, False, False, False, False, False, False, True]


def _settings(**kw: Any) -> TrainSettings:
    return TrainSettings(**kw)


def test_only_the_stored_triple_counts_as_a_proof() -> None:
    rows = _rows()
    got = proven_draw_rows(rows["search_wdl"], rows["has_search_wdl"], 9,
                           rows["root_survivor_q"], rows["has_root_survivor_q"])
    np.testing.assert_array_equal(got, _PROVEN)


def test_the_stored_source_rewrites_nothing() -> None:
    """Codex P2 / review B F1: equal float16 W and L are not a proof, so the
    stored-search-WDL source hands the loss every row as collected -- the
    collision (row 2) and the pre-fix row (row 1) included."""
    rows = _rows()
    for w_search in (0.0, 1.0):
        out, _info = prepare_targets(rows, _settings(value_outcome_weight=1.0, value_search_weight=w_search,
                                                     value_search_source="stored_search_wdl"))
        np.testing.assert_array_equal(out["search_wdl"], rows["search_wdl"])


@pytest.mark.parametrize("draw_source", ["net", "zero"])
def test_the_survivor_source_keeps_a_proven_draw_and_rebuilds_the_rest(draw_source: str) -> None:
    rows = _rows()
    out, info = prepare_targets(rows, _settings(value_outcome_weight=1.0, value_search_weight=1.0,
                                                value_search_source="survivor_q", value_draw_source=draw_source))
    w = out["search_wdl"]
    np.testing.assert_array_equal(w[0], [0.0, 1.0, 0.0])  # the proof survives the rebuild
    np.testing.assert_array_equal(w[8], [0.0, 1.0, 0.0])  # a shortcut's proof is never rebuilt
    assert info["value_proven_draw_kept"] == 2
    # Everything else is rebuilt from q exactly as before: the pre-fix row, the
    # collision, the net-certain draw with q = 0.25 and the near-certain draw
    # are NOT kept as draws.
    expect5 = [0.25, 0.75, 0.0] if draw_source == "net" else [0.625, 0.0, 0.375]
    np.testing.assert_allclose(w[5], expect5, atol=1e-6)
    for j in (1, 2, 3, 6):
        assert w[j][1] < 1.0
        assert w[j][0] - w[j][2] == pytest.approx(float(rows["root_survivor_q"][j]), abs=1e-6)
