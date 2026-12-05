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
* the simple-RL learner repairs rows from pools collected before the fix when
  (and only when) the search value is trained.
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
from chess_anti_engine.simple_rl.learn import TrainSettings, prepare_targets, repair_proven_draw_search_wdl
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


# --- the learner repairs pools collected before the fix ---------------------


def _rows(n: int = 4) -> dict[str, np.ndarray]:
    wdl = np.array([[0.4998, 0.0004, 0.4998], [0.6, 0.1, 0.3], [0.0, 1.0, 0.0], [0.45, 0.1, 0.45]], np.float32)[:n]
    return {"x": np.zeros((n, 1), np.float32), "search_wdl": wdl,
            "has_search_wdl": np.array([1, 1, 1, 0], np.uint8)[:n]}


def test_the_repair_turns_an_exact_zero_split_into_a_draw() -> None:
    rows = _rows()
    wdl = rows["search_wdl"].copy()
    assert repair_proven_draw_search_wdl(wdl, rows["has_search_wdl"]) == 1
    np.testing.assert_array_equal(wdl[0], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(wdl[1:], rows["search_wdl"][1:])  # decisive, already a draw, no target


def _settings(**kw: Any) -> TrainSettings:
    return TrainSettings(**kw)


def test_an_outcome_only_recipe_leaves_the_rows_untouched() -> None:
    """G1 / G1c train outcome-only: search_wdl is never read, so the rows the
    learner hands the loss are byte-identical (no repair runs)."""
    rows = _rows()
    out, info = prepare_targets(rows, _settings(value_outcome_weight=1.0, value_search_weight=0.0))
    np.testing.assert_array_equal(out["search_wdl"], rows["search_wdl"])
    assert "value_search_exact_draw_repaired" not in info


@pytest.mark.parametrize("source", ["stored_search_wdl", "survivor_q"])
def test_a_trained_search_value_reads_a_draw(source: str) -> None:
    rows = _rows()
    if source == "survivor_q":
        # The survivor-Q source rebuilds the WDL from q and the net's draw: a
        # proven draw's q = 0 with the net's 0.0004 draw is the same coin flip.
        rows.update(root_survivor_q=np.array([0.0, 0.3, 0.0, 0.0]), has_root_survivor_q=np.ones(4, np.uint8),
                    root_net_wdl=np.array([[0.4998, 0.0004, 0.4998]] * 4, np.float32),
                    has_root_net_wdl=np.ones(4, np.uint8))
    out, info = prepare_targets(rows, _settings(value_outcome_weight=1.0, value_search_weight=1.0,
                                                value_search_source=source))
    np.testing.assert_array_equal(out["search_wdl"][0], [0.0, 1.0, 0.0])
    assert info["value_search_exact_draw_repaired"] >= 1
    assert out["search_wdl"][1][1] < 1.0  # a decisive row is not touched
