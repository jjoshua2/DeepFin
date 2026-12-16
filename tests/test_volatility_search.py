"""Volatility-aware Gumbel search: removed, its knobs refused loudly.

Only the pure-Python Gumbel search implemented ``volatility_q_scale`` /
``volatility_fpu``. That search was removed with the Python route (restore
commit 1eb529ca, docs/archive/python_reference_route.md). The knobs stay in
every schema so existing configs still load, but a non-zero value must be
refused at every entry point -- never silently searched without the bias.
"""
from __future__ import annotations

import random

import chess
import numpy as np
import pytest
import torch

from chess_anti_engine.mcts.gumbel import (
    PY_ONLY_GUMBEL_KNOBS,
    GumbelConfig,
    volatility_search_enabled,
)
from chess_anti_engine.model import ModelConfig, build_model


def _random_positions(n: int, seed: int = 11) -> list[chess.Board]:
    rng = random.Random(seed)
    out: list[chess.Board] = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randrange(0, 40)):
            moves = list(b.legal_moves)
            if not moves or b.is_game_over():
                break
            b.push(rng.choice(moves))
        if not b.is_game_over():
            out.append(b)
    return out


def _tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return build_model(ModelConfig(
        embed_dim=32, num_layers=1, num_heads=2, use_smolgen=False,
    )).eval()


def test_flags_off_is_default():
    cfg = GumbelConfig()
    assert not volatility_search_enabled(cfg)
    assert {"volatility_q_scale", "volatility_fpu"} <= set(PY_ONLY_GUMBEL_KNOBS)
    assert volatility_search_enabled(GumbelConfig(volatility_q_scale=0.5))
    assert volatility_search_enabled(GumbelConfig(volatility_fpu=0.5))


def _search_probs(model, boards, *, seed: int, **cfg_kwargs):
    from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c

    cfg = GumbelConfig(
        simulations=32, topk=8, add_noise=False, temperature=0.0,
        **cfg_kwargs,
    )
    rng = np.random.default_rng(seed)
    probs, actions, values, _m, _tree, _ids = run_gumbel_root_many_c(
        model, list(boards), device="cpu", rng=rng, cfg=cfg,
    )
    return probs, actions, values


def test_c_path_runs_and_is_deterministic_with_the_config_fields_present():
    """The C search keeps running (and deterministically) with the
    volatility GumbelConfig fields present at their zero defaults."""
    model = _tiny_model()
    boards = _random_positions(10)
    p1, a1, v1 = _search_probs(model, boards, seed=3)
    p2, a2, v2 = _search_probs(model, boards, seed=3)
    assert a1 == a2
    for pp, pq in zip(p1, p2, strict=True):
        np.testing.assert_array_equal(pp, pq)
    np.testing.assert_array_equal(np.asarray(v1), np.asarray(v2))


@pytest.mark.parametrize("knob", ["volatility_q_scale", "volatility_fpu"])
def test_c_entry_rejects_volatility_flags(knob: str):
    """A caller reaching run_gumbel_root_many_c with volatility flags on
    fails loud; the search has no code for them."""
    from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c

    model = _tiny_model()
    cfg = GumbelConfig(
        simulations=4, add_noise=False,
        volatility_q_scale=0.5 if knob == "volatility_q_scale" else 0.0,
        volatility_fpu=0.5 if knob == "volatility_fpu" else 0.0,
    )
    with pytest.raises(ValueError, match="Python-path only") as exc:
        run_gumbel_root_many_c(
            model, [chess.Board()], device="cpu",
            rng=np.random.default_rng(0), cfg=cfg,
        )
    assert "1eb529ca" in str(exc.value)


def test_match_picker_refuses_volatility():
    """The arena picker used to reroute volatility to the Python search; it
    now hands the flags to the C runner, which refuses them before any
    search runs."""
    from chess_anti_engine.encoding import rep_fix
    import chess_anti_engine.selfplay.match as match_mod

    model = _tiny_model()
    boards = [chess.Board()]
  # `pick_moves_for_boards` calls the PROCESS-GLOBAL `rep_fix.apply` on the
  # way in; snapshot and restore so later tests encode as before.
    rep_fix_before = rep_fix.current()
    try:
        with pytest.raises(ValueError, match="Python-path only"):
            match_mod.pick_moves_for_boards(
                model, boards, device="cpu", rng=np.random.default_rng(0),
                mcts_type="gumbel", mcts_simulations=4, temperature=0.0,
                gumbel_add_noise=False, volatility_q_scale=0.5,
            )
    finally:
        if rep_fix.current() != rep_fix_before:
            rep_fix.apply(bool(rep_fix_before), boards_discarded=True)
            if rep_fix_before is None:
                rep_fix._current = None
