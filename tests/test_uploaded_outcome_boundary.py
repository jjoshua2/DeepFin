"""Boundary test: the outcome a finished game UPLOADS equals the game's real result.

End to end through the production selfplay path (`play_batch` -> `finalize_game`
-> `CompletedGameBatch`, which the worker buffer folds into shard meta, which ingest
turns into `matching_w/d/l`, the difficulty controller's sample). It uses a tiny
uniform net, fake Stockfish, CPU, and a fixed seed.

Each known defect has its own ``xfail(strict=True)`` marker, so the fix flips its
own marker and nothing else:

* #1597: a finished game that keeps no replay row emits no batch, so its W/D/L
  never reaches the upload.
* #1596: finalize's Syzygy rescore relabels a game that ENDED by the fifty-move
  rule (a draw) with the tablebase value of its last board (a win).

Each xfail has a passing positive control beside it. The control shows that the
fixture reaches the situation the xfail is about, so the xfail cannot be failing
for some unrelated reason.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from chess_anti_engine.selfplay import play_batch
from chess_anti_engine.selfplay.config import (
    DiffFocusConfig,
    GameConfig,
    SearchConfig,
    TemperatureConfig,
)
from chess_anti_engine.selfplay.manager import CompletedGameBatch
from chess_anti_engine.selfplay.opening import OpeningConfig
from chess_anti_engine.worker_buffer import _buffer_add_completed_game, _BufferedUpload
from tests.selfplay_helpers import FakeStockfish, UniformPolicyValueModel

TB_3MAN = str(Path(__file__).parent / "fixtures" / "syzygy_3man")
# KQ v K, white to move, halfmove clock 98 (99 would already be claimable, and
# the seed loader refuses claimable positions). From c1 the queen can neither
# mate, stalemate, nor reach a square next to the black king. So after one white
# move and one king move the clock reads 100, and the game ends by the
# fifty-move rule: a DRAW on the board, in a position the tablebase scores as a
# white WIN.
FIFTY_MOVE_KQK = "7k/8/8/8/8/8/8/K1Q5 w - - 98 80"
START_PLY = 158  # (80 - 1) * 2, white to move


def _run(*, games: int, search: SearchConfig, game: GameConfig,
         opening: OpeningConfig | None = None, seed: int = 3):
    completed: list[CompletedGameBatch] = []
    audits: list = []
    _samples, stats = play_batch(
        UniformPolicyValueModel().eval(), device="cpu", rng=np.random.default_rng(seed),
        stockfish=FakeStockfish([0.0, 1.0, 0.0]), games=games,
        on_game_complete=completed.append, on_game_provenance=audits.append,
        temp=TemperatureConfig(temperature=1.0), search=search,
        opening=opening or OpeningConfig(random_start_plies=0),
        diff_focus=DiffFocusConfig(enabled=False), game=game,
    )
    return stats, completed, audits


def _upload_buffer(completed: list[CompletedGameBatch]) -> _BufferedUpload:
    """Feed the batches through the worker's real upload buffer.

    Its counters are what `_flush_upload_buffer_to_pending` writes verbatim into
    the shard meta that ingest reads. Summing the callbacks alone would let a
    fix that emits the batch, but has the buffer drop it, pass.
    """
    buf = _BufferedUpload()
    for batch in completed:
        _buffer_add_completed_game(buf=buf, game_batch=batch, now_s=0.0,
                                   model_sha="ab" * 32, model_step=1)
    return buf


def _uploaded_wdl(completed: list[CompletedGameBatch]) -> tuple[int, int, int, int]:
    buf = _upload_buffer(completed)
    return (buf.games, buf.w, buf.d, buf.l)


# ---- #1597: zero-row games ---------------------------------------------------

def _curriculum(*, playout_cap_fraction: float):
    # 8-ply games give the net 4 plies. With 25% full plies and fast plies
    # dropped, P(no kept row) = 0.75**4, about 0.32 per game.
    return _run(
        games=24,
        search=SearchConfig(simulations=2, playout_cap_fraction=playout_cap_fraction,
                            fast_simulations=1),
        game=GameConfig(max_plies=8, selfplay_fraction=0.0),
    )


def test_control_every_game_uploaded_when_every_ply_keeps_a_row() -> None:
    stats, completed, audits = _curriculum(playout_cap_fraction=1.0)
    assert len(audits) == stats.games == 24
    assert all(a.retained_samples > 0 for a in audits)
    assert _uploaded_wdl(completed) == (stats.games, stats.w, stats.d, stats.l)


@pytest.mark.xfail(strict=True, reason="#1597: a finished game that keeps no row uploads no W/D/L")
def test_zero_row_games_reach_the_uploaded_wdl() -> None:
    stats, completed, audits = _curriculum(playout_cap_fraction=0.25)
    # The fixture really produces zero-row games, which provenance sees.
    assert len(audits) == stats.games == 24
    assert any(a.retained_samples == 0 for a in audits)
    # What the PID reads (summed batch w/d/l) is what was played (BatchStats).
    assert _uploaded_wdl(completed) == (stats.games, stats.w, stats.d, stats.l)


# ---- #1596: a rule-ended draw with a TB-decisive last board -------------------

def _fifty_move_game(tmp_path: Path, *, syzygy_path: str | None):
    fens = tmp_path / "fens.txt"
    fens.write_text(FIFTY_MOVE_KQK + "\n")
    return _run(
        games=2,
        # Every net ply is a full search, so the net's ply 0 keeps its row.
        search=SearchConfig(simulations=2, playout_cap_fraction=1.0),
        # Selfplay: the net plays both moves. No in-play adjudication,
        # so this is the play-through slice that the rescore runs on.
        game=GameConfig(max_plies=8, selfplay_fraction=1.0, syzygy_path=syzygy_path,
                        syzygy_adjudicate=False),
        opening=OpeningConfig(random_start_plies=0, opening_fen_list_path=str(fens),
                              opening_fen_prob=1.0),
    )


def _assert_uploaded_as_fifty_move_draws(completed: list[CompletedGameBatch]) -> None:
    assert len(completed) == 2
    assert _upload_buffer(completed).total_draw_games == 2, "uploaded results are not the board's draws"
    for batch in completed:
        # The game really is the fixture's two plies (both kept), not some
        # other game that happened to draw.
        assert [r.ply_index for r in batch.samples] == [START_PLY, START_PLY + 1]
        assert batch.total_draw_games == 1, "uploaded result is not the board's draw"
        assert [int(r.wdl_target) for r in batch.samples] == [1, 1], "outcome labels are not draws"


def test_control_fifty_move_ending_uploads_a_draw_without_tablebases(tmp_path: Path) -> None:
    _stats, completed, _audits = _fifty_move_game(tmp_path, syzygy_path=None)
    _assert_uploaded_as_fifty_move_draws(completed)


@pytest.mark.xfail(strict=True, reason="#1596: Syzygy rescore relabels a fifty-move draw as a TB win")
def test_fifty_move_draw_keeps_its_draw_under_syzygy_rescore(tmp_path: Path) -> None:
    _stats, completed, _audits = _fifty_move_game(tmp_path, syzygy_path=TB_3MAN)
    _assert_uploaded_as_fifty_move_draws(completed)
