"""Every arena move is the moving seat's own search, never the other net's.

An evaluator, cache or encoder state shared across the two seats would leak one
net's evaluations into the other's moves while every result row still looked
normal. This plays both matched-sims loops with two different tiny nets at
temperature 0 without noise (a deterministic search per position), then replays
every game and re-searches each position ALONE with the seat that moved.
"""
from __future__ import annotations

from typing import Any

import chess
import numpy as np
import pytest
import torch

from chess_anti_engine.moves.encode import index_to_move_strict
from chess_anti_engine.selfplay.match import pick_moves_for_boards
from scripts.arena_standard import (
    play_paired_games_matched_sims,
    play_paired_games_matched_sims_rolling,
    resolve_search_shape,
)
from tests.test_arena_standard import _tiny_model

SIMS = 4


def _alone(model: torch.nn.Module, board: chess.Board, side) -> chess.Move:
    action = pick_moves_for_boards(
        model, [board], device="cpu", rng=np.random.default_rng(0),
        mcts_type="gumbel", mcts_simulations=SIMS, temperature=0.0,
        gumbel_add_noise=False, gumbel_overrides=dict(side.gumbel),
        gumbel_vloss_weight=side.vloss_weight, gumbel_target_batch=side.target_batch,
    )[0]
    return index_to_move_strict(int(action), board)


@pytest.mark.parametrize("rolling", [False, True], ids=["chunked", "rolling"])
def test_each_seat_plays_its_own_nets_search(rolling: bool) -> None:
    torch.manual_seed(0)
    candidate = _tiny_model()
    torch.manual_seed(1)
    reference = _tiny_model()
    side = resolve_search_shape("play")
    openings = []
    for uci in ("e2e4", "d2d4"):
        board = chess.Board()
        board.push_uci(uci)
        openings.append(board)

    games: list[dict] = []
    kwargs: dict[str, Any] = {
        "device": "cpu", "rng": np.random.default_rng(0),
        "sims_candidate": SIMS, "sims_reference": SIMS, "max_plies": 8,
        "temperature": 0.0, "gumbel_add_noise": False,
        "search_candidate": side, "search_reference": side,
        "pgn_sink": lambda **game: games.append(game),
    }
    if rolling:
        play_paired_games_matched_sims_rolling(candidate, reference, openings, pool_size=4, **kwargs)
    else:
        play_paired_games_matched_sims(candidate, reference, openings, **kwargs)

    assert len(games) == 4
    checked = disagreements = 0
    for game in games:
        # The opening's own move stack: the nets read history planes.
        board = openings[game["pair_id"]].copy()
        for move in game["moves"]:
            candidate_moves = (board.turn == chess.WHITE) == game["a_is_white"]
            mover, other = (candidate, reference) if candidate_moves else (reference, candidate)
            assert move == _alone(mover, board, side), (game["pair_id"], game["half"], board.fen())
            disagreements += int(_alone(other, board, side) != move)
            checked += 1
            board.push(move)
    # The check has power only where the two nets would choose differently.
    assert checked >= 24
    assert disagreements >= checked // 2
