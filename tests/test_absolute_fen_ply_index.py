"""Absolute FEN ply on the C per-ply path: records, curriculum SF plies and
the two finalize replay walkers (blind-spot harvest, syzygy policy rescore)
key on the absolute game ply, not the local move-stack length."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.moves import move_to_index
from chess_anti_engine.selfplay.blindspot_harvest import pre_move_boards
from chess_anti_engine.selfplay.config import (
    DiffFocusConfig,
    GameConfig,
    OpponentConfig,
    SearchConfig,
    TemperatureConfig,
)
from chess_anti_engine.selfplay import finalize as finalize_mod
from chess_anti_engine.selfplay.opening import OpeningConfig
from chess_anti_engine.selfplay.resume import RESUME_FORMAT_VERSION, should_resume_game
from chess_anti_engine.selfplay.state import SelfplayState
from chess_anti_engine.selfplay.stockfish_turn import _push_curriculum_opponent_move


_FEN_PLY_136 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 69"


def _state_from_fen(fen: str, *, game: GameConfig | None = None) -> SelfplayState:
    evaluator = Mock(spec=["evaluate_encoded"])
    stockfish = Mock(spec=["search", "nodes"])
    stockfish.nodes = 0
    state = SelfplayState.create(
        model=None,
        device="cpu",
        rng=np.random.default_rng(0),
        stockfish=stockfish,
        evaluator=evaluator,
        batch_size=1,
        continuous=False,
        target=1,
        opponent=OpponentConfig(),
        temp=TemperatureConfig(),
        search=SearchConfig(),
        opening=OpeningConfig(),
        diff_focus=DiffFocusConfig(),
        game=GameConfig() if game is None else game,
    )
    board = chess.Board(fen)
    state.boards[0] = board
    # Match SelfplayState.create/recycle_slot exactly: production uses
    # CBoard.from_board(), not the history-free from_raw fast constructor.
    state.cboards[0] = CBoard.from_board(board)
    assert state.starting_boards is not None
    state.starting_boards[0] = board.copy()
    state.starting_ply_arr[0] = board.ply()
    return state


def test_curriculum_sf_move_keeps_cboard_replay_authoritative_on_c_path() -> None:
    state = _state_from_fen(chess.STARTING_FEN)
    before = state.boards[0].fen()
    sf_move = chess.Move.from_uci("e2e4")
    sf_idx = int(move_to_index(sf_move, state.boards[0]))

    _push_curriculum_opponent_move(
        state, 0,
        legal_indices=state.cboards[0].legal_move_indices(),
        cand_idxs=[sf_idx], cand_scores=[0.0], regret_limit=float("inf"),
    )

    expected = chess.Board(before)
    expected.push(sf_move)
    assert state.boards[0].fen() == before
    assert state.cboards[0].fen() == expected.fen()
    assert state.move_idx_history[0] == [sf_idx]

def test_blindspot_reconstruction_matches_absolute_fen_ply() -> None:
    starting = chess.Board(_FEN_PLY_136)
    final = starting.copy()
    played_move = chess.Move.from_uci("e2e4")
    final.push(played_move)

    boards, played = pre_move_boards(
        starting,
        list(final.move_stack),
        [starting.ply()],
        opening_len=0,
    )

    assert boards[0] is not None
    assert boards[0].fen() == starting.fen()
    assert played[0] == played_move


def test_syzygy_policy_rescore_matches_absolute_fen_ply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = GameConfig(syzygy_path="/fake", syzygy_rescore_policy=True)
    state = _state_from_fen(_FEN_PLY_136, game=game)
    # The starting FEN has an empty local move stack even though its absolute
    # game ply is 136.
    starting = state.starting_boards[0] if state.starting_boards is not None else None
    assert starting is not None
    final = starting.copy()
    played_move = chess.Move.from_uci("e2e4")
    final.push(played_move)

    monkeypatch.setattr(finalize_mod, "rescore_game_samples", lambda *_args: None)
    monkeypatch.setattr(finalize_mod, "is_tb_eligible", lambda _board: True)
    monkeypatch.setattr(finalize_mod, "probe_best_move", lambda _board, _path: played_move)

    # The helper only reads ``ply_index`` from records in this branch. Make the
    # deliberate minimal test double explicit at the typed private API boundary.
    records = cast(Any, [SimpleNamespace(ply_index=starting.ply())])
    result, overrides = finalize_mod._rescore_with_syzygy(
        state,
        0,
        final,
        records,
        "1/2-1/2",
    )

    assert result == "1/2-1/2"
    assert 0 in overrides
    assert float(overrides[0].sum()) == pytest.approx(1.0)


def test_both_walkers_align_for_a_fen_root_with_pushed_opening_moves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The production seed-line shape.

    ``opening.seed_board_from_line`` builds a board from a FEN and then PUSHES
    the seed's continuation, so ``starting_board`` has BOTH a non-zero absolute
    ply and a non-empty local move stack, while the final board finalize sees
    (``SelfplayState.replay_board``: ``copy(stack=False)`` + replayed moves)
    holds only the moves played since the opening. Absolute 138, stack length
    2, final stack 1: both replay walkers must key on the absolute ply.
    """
    starting = chess.Board(_FEN_PLY_136)
    starting.push(chess.Move.from_uci("e2e4"))
    starting.push(chess.Move.from_uci("e7e5"))
    assert len(starting.move_stack) == 2
    assert starting.ply() == 138
    assert int(CBoard.from_board(starting).ply) == 138

    final = starting.copy(stack=False)
    net_move = chess.Move.from_uci("g1f3")
    final.push(net_move)
    assert len(final.move_stack) == 1

    # 1. the blind-spot walker
    boards, played = pre_move_boards(
        starting,
        list(final.move_stack),
        [starting.ply()],
        opening_len=0,
    )
    assert boards[0] is not None
    assert boards[0].fen() == starting.fen()
    assert played[0] == net_move

    # 2. the syzygy-rescore walker, over the same game
    game = GameConfig(syzygy_path="/fake", syzygy_rescore_policy=True)
    state = _state_from_fen(_FEN_PLY_136, game=game)
    state.boards[0] = starting.copy()
    state.cboards[0] = CBoard.from_board(starting)
    assert state.starting_boards is not None
    state.starting_boards[0] = starting.copy()
    state.starting_ply_arr[0] = starting.ply()

    monkeypatch.setattr(finalize_mod, "rescore_game_samples", lambda *_args: None)
    monkeypatch.setattr(finalize_mod, "is_tb_eligible", lambda _board: True)
    monkeypatch.setattr(finalize_mod, "probe_best_move", lambda _board, _path: net_move)

    records = cast(Any, [SimpleNamespace(ply_index=starting.ply())])
    result, overrides = finalize_mod._rescore_with_syzygy(
        state, 0, final, records, "1/2-1/2",
    )
    assert result == "1/2-1/2"
    assert 0 in overrides
    assert float(overrides[0].sum()) == pytest.approx(1.0)


def test_both_walkers_break_a_duplicate_ply_tie_the_same_way(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``pre_move_boards`` documents itself as mirroring the syzygy-rescore
    walk, and they keyed the same ply→record map with OPPOSITE tie-breaks:
    ``setdefault`` (first wins) here, a last-wins dict comprehension there.
    Duplicates should not arise, so this only bites on already-corrupt input —
    but two different answers to one question is a silent divergence, not a
    design. Both are first-wins; this fails if either drifts."""
    starting = chess.Board(_FEN_PLY_136)
    final = starting.copy()
    net_move = chess.Move.from_uci("e2e4")
    final.push(net_move)
    duplicate_plies = [starting.ply(), starting.ply()]

    boards, _played = pre_move_boards(
        starting, list(final.move_stack), duplicate_plies, opening_len=0,
    )
    assert boards[0] is not None
    assert boards[1] is None

    game = GameConfig(syzygy_path="/fake", syzygy_rescore_policy=True)
    state = _state_from_fen(_FEN_PLY_136, game=game)
    monkeypatch.setattr(finalize_mod, "rescore_game_samples", lambda *_args: None)
    monkeypatch.setattr(finalize_mod, "is_tb_eligible", lambda _board: True)
    monkeypatch.setattr(finalize_mod, "probe_best_move", lambda _board, _path: net_move)

    records = cast(Any, [SimpleNamespace(ply_index=p) for p in duplicate_plies])
    _result, overrides = finalize_mod._rescore_with_syzygy(
        state, 0, final, records, "1/2-1/2",
    )
    assert set(overrides) == {0}


def test_pre_absolute_ply_resume_format_is_rejected() -> None:
    # v2 records from the (removed) Python recorder used move-stack-relative
    # ply indices. They
    # must never be resumed into a process that records new absolute v3 plies.
    assert RESUME_FORMAT_VERSION >= 3
    assert should_resume_game(
        {"format_version": 2, "compat_fingerprint": "same"},
        compat_fingerprint="same",
    ) == "version_mismatch"
