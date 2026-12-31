"""A result row states only settings that its games used.

``matched_time`` plays through two UCI engines, one game at a time. They choose
their own search, so the arena's temperature, root noise, batch cap and game
pool reach no game. The row said otherwise: temperature 0.1, noise on, a cap of
4096 and a pool. Now these five are null there, as the searches already were.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import chess
import pytest

import scripts.arena_standard as arena
from chess_anti_engine.utils.game_log import read_game_log

ONLY_MATCHED_SIMS: dict[str, Any] = {
    "temperature": 0.25, "gumbel_add_noise": True, "eval_max_batch": 512,
    "max_concurrent_games": 3, "arena_pool_size": 3,
}


def _play(_candidate: object, _reference: object, openings: list[chess.Board], *,
          pgn_sink: Any, pair_ids: list[int], **_kw: object) -> list[float]:
    """Two finished games an opening, each won by White, through the real sink."""
    for pair_id, board in zip(pair_ids, openings, strict=True):
        for half in (0, 1):
            pgn_sink(pair_id=pair_id, half=half, a_is_white=half == 0, start_fen=board.fen(),
                     moves=(), result="1-0", termination="checkmate", plies=0, duration_s=0.1)
    return [1.0] * len(openings)


def _run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The appended result row and the game log's settings of one stubbed run."""
    monkeypatch.setattr("chess_anti_engine.uci.model_loader.load_model_from_checkpoint", lambda *_a, **_kw: object())
    for loop in ("play_paired_games_matched_time", "play_paired_games_matched_sims_rolling"):
        monkeypatch.setattr(arena, loop, _play)
    fens = tmp_path / "openings.fen"
    fens.write_text("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1\n"
                    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1\n")
    side = arena.resolve_search_shape("training") if mode == "matched_sims" else None
    out, log = tmp_path / "rows.jsonl", tmp_path / "run.games.jsonl"
    arena.run_arena(
        candidate="cand.pt", reference="ref.pt", games=4, openings_path=None, openings_fen=fens, opening_plies=16,
        mode=mode, sims_candidate=8, sims_reference=8, ms_per_move=100, max_plies=40, temperature=0.25,
        gumbel_add_noise=True, device="cpu", seed=7, out_path=out, game_log_path=log, max_concurrent_games=3,
        eval_max_batch=512, compile_models=False, search_candidate=side, search_reference=side,
    )
    return json.loads(out.read_text()), read_game_log(log).settings


def test_a_timed_row_is_null_where_no_engine_saw_the_setting(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    row, settings = _run(monkeypatch, tmp_path, "matched_time")
    assert {key: row[key] for key in ONLY_MATCHED_SIMS} == dict.fromkeys(ONLY_MATCHED_SIMS)
    assert (row["ms_per_move"], row["max_plies"], row["seed"], row["games"]) == (100, 40, 7, 4)
    # The game log's fingerprint keeps both, or a log from before this change could not be resumed.
    assert (settings["temperature"], settings["gumbel_add_noise"]) == (0.25, True)


def test_a_matched_sims_row_still_states_them(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    row, settings = _run(monkeypatch, tmp_path, "matched_sims")
    assert {key: row[key] for key in ONLY_MATCHED_SIMS} == ONLY_MATCHED_SIMS
    assert (settings["temperature"], settings["gumbel_add_noise"]) == (0.25, True)


@pytest.mark.parametrize("option", ["--durable-seal", "--durable-seal-sha256", "--pair-receipts-dir"])
def test_an_option_of_the_removed_sealed_mode_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], option: str,
) -> None:
    """No tool makes the seal since 2026-12-16. An old command line must stop, not play an ordinary match."""
    monkeypatch.setattr(sys, "argv", ["arena_standard.py", "--candidate", "a", "--reference", "b", "--device", "cpu", option, "x"])
    with pytest.raises(SystemExit) as refused:
        arena.main()
    assert refused.value.code == 2
    assert f"unrecognized arguments: {option} x" in capsys.readouterr().err
