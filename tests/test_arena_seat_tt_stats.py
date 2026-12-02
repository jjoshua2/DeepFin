"""The arena banks each seat's transposition-table counters without changing a move.

Three checks on the production play loops and ``run_arena``:

* attribution: with a scripted search that moves a fake counter by a
  seat-specific amount, each seat's banked sum is exactly its own;
* read-only: the real C search plays the same games, move for move, with the
  per-seat banking on and off (temperature 0.1 draws from the RNG, so a stray
  draw would show);
* the result row (and the JSONL line) carries ``tt_stats_per_seat``, whose
  searched moves are the plies each seat played.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest
import torch

import chess_anti_engine.selfplay.match as match_mod
import scripts.arena_standard as arena
from chess_anti_engine.utils.game_log import read_game_log
from chess_anti_engine.utils.seat_tt_stats import SeatTTStats
from tests.test_arena_on_max_plies import _save
from tests.test_arena_standard import _first_legal_actions, _tiny_model

KEYS: tuple[str, ...] = ("context_reject", "probe_hits", "reject", "reuse")
CAND, REF = object(), object()


def _openings() -> list[chess.Board]:
    out = []
    for uci in ("e2e4", "d2d4"):
        board = chess.Board()
        board.push_uci(uci)
        out.append(board)
    return out


def _play(rolling: bool, model_c: Any, model_r: Any, *, tt_tally: SeatTTStats | None,
          seed: int = 0, max_plies: int = 8) -> list[dict[str, Any]]:
    games: list[dict[str, Any]] = []
    side = arena.resolve_search_shape("training")
    kwargs: dict[str, Any] = {
        "device": "cpu", "rng": np.random.default_rng(seed),
        "sims_candidate": 4, "sims_reference": 4, "max_plies": max_plies,
        "temperature": 0.1, "gumbel_add_noise": False,
        "search_candidate": side, "search_reference": side,
        "pgn_sink": lambda **game: games.append(game), "tt_tally": tt_tally,
    }
    if rolling:
        arena.play_paired_games_matched_sims_rolling(model_c, model_r, _openings(), pool_size=4, **kwargs)
    else:
        arena.play_paired_games_matched_sims(model_c, model_r, _openings(), **kwargs)
    return sorted(games, key=lambda g: (g["pair_id"], g["half"]))


def _seat_plies(games: list[dict[str, Any]]) -> dict[str, int]:
    """Plies each seat played: the candidate moves when the side to move is its colour."""
    plies = {"candidate": 0, "reference": 0}
    for g in games:
        white_to_move = chess.Board(g["start_fen"]).turn == chess.WHITE
        for i in range(int(g["plies"])):
            mover_white = white_to_move == (i % 2 == 0)
            plies["candidate" if mover_white == bool(g["a_is_white"]) else "reference"] += 1
    return plies


@pytest.mark.parametrize("rolling", [False, True], ids=["chunked", "rolling"])
def test_each_seats_counter_delta_is_banked_to_that_seat(
    monkeypatch: pytest.MonkeyPatch, rolling: bool,
) -> None:
    state: dict[str, int] = dict.fromkeys(KEYS, 0)
    boards_seen = {"candidate": 0, "reference": 0}

    def fake_pick(model: object, sub_boards: list[chess.Board], **_kw: object) -> list[int]:
        seat = "candidate" if model is CAND else "reference"
        boards_seen[seat] += len(sub_boards)
        # Distinct per seat, so a delta credited to the wrong seat shows.
        state["probe_hits"] += len(sub_boards) * (1 if seat == "candidate" else 1000)
        state["reuse"] += len(sub_boards) * (2 if seat == "candidate" else 2000)
        return _first_legal_actions(sub_boards)

    monkeypatch.setattr(match_mod, "pick_moves_for_boards", fake_pick)
    tally = SeatTTStats(lambda: dict(state))
    games = _play(rolling, CAND, REF, tt_tally=tally)
    rec = tally.as_record()
    assert len(games) == 4
    for seat, scale in (("candidate", 1), ("reference", 1000)):
        n = boards_seen[seat]
        assert n > 0
        assert rec[seat]["searched_moves"] == n
        assert rec[seat]["counters"] == {"context_reject": 0, "probe_hits": n * scale,
                                         "reject": 0, "reuse": 2 * n * scale}
    assert {s: rec[s]["searched_moves"] for s in ("candidate", "reference")} == _seat_plies(games)


@pytest.mark.parametrize("rolling", [False, True], ids=["chunked", "rolling"])
def test_banking_changes_no_move_of_the_real_search(rolling: bool) -> None:
    torch.manual_seed(0)
    candidate = _tiny_model()
    torch.manual_seed(1)
    reference = _tiny_model()
    plain = _play(rolling, candidate, reference, tt_tally=None)
    tally = SeatTTStats.from_native()
    banked = _play(rolling, candidate, reference, tt_tally=tally)
    assert [(g["pair_id"], g["half"], g["moves"], g["result"]) for g in banked] == \
        [(g["pair_id"], g["half"], g["moves"], g["result"]) for g in plain]
    rec = tally.as_record()
    for seat in ("candidate", "reference"):
        assert rec[seat]["search_calls"] > 0
        assert sorted(rec[seat]["counters"]) == list(KEYS), "the C extension's tt_stats() was not read"
        assert rec[seat]["counters"]["reject"] == 0
    assert {s: rec[s]["searched_moves"] for s in ("candidate", "reference")} == _seat_plies(banked)


def test_run_arena_writes_tt_stats_per_seat_to_the_result_row(tmp_path: Path) -> None:
    fen = tmp_path / "openings.fen"
    fen.write_text("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1\n")
    side = arena.resolve_search_shape("training")
    out = tmp_path / "results.jsonl"
    log = tmp_path / "rd.games.jsonl"
    rec = arena.run_arena(
        candidate=str(_save(tmp_path / "a.pt", 0)), reference=str(_save(tmp_path / "b.pt", 1)),
        games=2, openings_path=None, openings_fen=fen, opening_plies=16, mode="matched_sims",
        sims_candidate=2, sims_reference=2, ms_per_move=0, max_plies=6,
        temperature=0.1, gumbel_add_noise=False, device="cpu", seed=3,
        out_path=out, game_log_path=log, max_concurrent_games=4, compile_models=False,
        search_candidate=side, search_reference=side,
    )
    field = rec["tt_stats_per_seat"]
    assert field["scope"] == "this process"
    assert json.loads(out.read_text().splitlines()[-1])["tt_stats_per_seat"] == field
    games = read_game_log(log).games
    assert len(games) == 2
    assert {s: field[s]["searched_moves"] for s in ("candidate", "reference")} == _seat_plies(games)
    for seat in ("candidate", "reference"):
        assert sorted(field[seat]["counters"]) == list(KEYS)
    # Existing readers keep every field they had.
    for key in ("buffer_full_flushes", "eval_max_batch_realised", "elo_ci95", "pentanomial"):
        assert key in rec


def test_matched_time_banks_no_tt_stats(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fen = tmp_path / "openings.fen"
    fen.write_text("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1\n")
    monkeypatch.setattr(arena, "play_paired_games_matched_time",
                        lambda _c, _r, openings, **_kw: [1.0] * len(openings))
    rec = arena.run_arena(
        candidate="cand.pt", reference="ref.pt", games=2,
        openings_path=None, openings_fen=fen, opening_plies=16,
        mode="matched_time", sims_candidate=32, sims_reference=32,
        ms_per_move=100, max_plies=300, temperature=0.1,
        gumbel_add_noise=False, device="cpu", seed=0, out_path=None,
        game_log_path=tmp_path / "mt.games.jsonl",
    )
    # The engines search in UCI subprocesses; this process's counters say nothing about them.
    assert rec["tt_stats_per_seat"] is None
