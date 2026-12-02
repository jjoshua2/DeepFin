"""Boundary test: the outcome a finished game UPLOADS equals the game's real result.

End to end through the production selfplay path: `play_batch` -> `finalize_game`
-> `CompletedGameBatch` -> the worker's real upload buffer
(`_buffer_add_completed_game`). That buffer's counters are written verbatim into
the shard meta that ingest turns into `matching_w/d/l`, the difficulty
controller's sample. It uses a tiny uniform net, fake Stockfish, CPU, and a
fixed seed.

The "real result" comes from game provenance (each game's `result` and the net's
colour), independently of what the upload path reports.

Each known defect has its own ``xfail(strict=True, raises=AssertionError)``
marker, so the fix flips its own marker and nothing else:

* #1597: a finished game that keeps no replay row emits no batch, so its W/D/L
  never reaches the upload.
* #1596: finalize's Syzygy rescore relabels a game that ENDED by the fifty-move
  rule (a draw) with the tablebase value of its last board (a win).

The xfail bodies hold ONLY the mismatch the issue is about. Every precondition
the fixture must meet sits in a separate passing test that runs the same
deterministic fixture:
- the fixture contains zero-row games, both decisive and drawn;
- the fifty-move draw really ends on a TB-decisive board.

So a fixture that drifts cannot leave a vacuous XFAIL behind a green suite.
"""
from __future__ import annotations

from pathlib import Path

import chess
import chess.syzygy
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

# Fake-Stockfish WDL (side to move) that the max_plies adjudication reads:
# DRAWN makes every game a draw; DECISIVE makes the side to move at ply 8
# (white) win, so the net wins as white and loses as black.
DRAWN = (0.0, 1.0, 0.0)
DECISIVE = (1.0, 0.0, 0.0)


def _run(*, games: int, search: SearchConfig, game: GameConfig,
         opening: OpeningConfig | None = None, sf_wdl: tuple[float, ...] = DRAWN,
         seed: int = 3):
    completed: list[CompletedGameBatch] = []
    audits: list = []
    _samples, stats = play_batch(
        UniformPolicyValueModel().eval(), device="cpu", rng=np.random.default_rng(seed),
        stockfish=FakeStockfish(list(sf_wdl)), games=games,
        on_game_complete=completed.append, on_game_provenance=audits.append,
        temp=TemperatureConfig(temperature=1.0), search=search,
        opening=opening or OpeningConfig(random_start_plies=0),
        diff_focus=DiffFocusConfig(enabled=False), game=game,
    )
    return stats, completed, audits


def _upload_buffer(completed: list[CompletedGameBatch]) -> _BufferedUpload:
    """Feed the batches through the worker's real upload buffer.

    Summing the callbacks alone would let a fix pass that emits the batch but
    has the buffer drop it.
    """
    buf = _BufferedUpload()
    for batch in completed:
        _buffer_add_completed_game(buf=buf, game_batch=batch, now_s=0.0,
                                   model_sha="ab" * 32, model_step=1)
    return buf


def _uploaded(completed: list[CompletedGameBatch]) -> tuple[int, int, int, int]:
    buf = _upload_buffer(completed)
    return (buf.games, buf.w, buf.d, buf.l)


def _net_outcome(audit) -> str:
    """'w'/'d'/'l' from the net's point of view, from provenance alone."""
    if audit.result == "1/2-1/2":
        return "d"
    white_won = audit.result == "1-0"
    return "w" if white_won == bool(audit.start.net_color) else "l"


def _played(audits, *, zero_row_only: bool = False) -> tuple[int, int, int, int]:
    """(games, w, d, l) as played, net POV, curriculum games only (the PID sample)."""
    picked = [a for a in audits if not a.start.is_selfplay
              and (a.retained_samples == 0 or not zero_row_only)]
    outcomes = [_net_outcome(a) for a in picked]
    return (len(picked), outcomes.count("w"), outcomes.count("d"), outcomes.count("l"))


# ---- #1597: zero-row games ---------------------------------------------------

def _curriculum(*, playout_cap_fraction: float, sf_wdl: tuple[float, ...]):
    # 8-ply games give the net 4 plies. With 25% full plies and fast plies
    # dropped, P(no kept row) = 0.75**4, about 0.32 per game.
    return _run(
        games=24, sf_wdl=sf_wdl,
        search=SearchConfig(simulations=2, playout_cap_fraction=playout_cap_fraction,
                            fast_simulations=1),
        game=GameConfig(max_plies=8, selfplay_fraction=0.0),
    )


@pytest.mark.parametrize("sf_wdl", [DRAWN, DECISIVE], ids=["drawn", "decisive"])
def test_control_every_game_uploaded_when_every_ply_keeps_a_row(sf_wdl) -> None:
    stats, completed, audits = _curriculum(playout_cap_fraction=1.0, sf_wdl=sf_wdl)
    assert len(audits) == 24
    assert all(a.retained_samples > 0 for a in audits)
    assert _uploaded(completed) == _played(audits) == (stats.games, stats.w, stats.d, stats.l)


def test_precondition_fixture_has_decisive_and_drawn_zero_row_games() -> None:
    """Not an xfail: the fixtures the #1597 test relies on really contain
    zero-row wins, draws and losses, and provenance agrees with BatchStats."""
    zero_row: dict[str, int] = {"w": 0, "d": 0, "l": 0}
    for sf_wdl in (DRAWN, DECISIVE):
        stats, _completed, audits = _curriculum(playout_cap_fraction=0.25, sf_wdl=sf_wdl)
        assert len(audits) == 24
        assert _played(audits) == (stats.games, stats.w, stats.d, stats.l)
        _n, w, d, l = _played(audits, zero_row_only=True)
        zero_row["w"] += w
        zero_row["d"] += d
        zero_row["l"] += l
    assert min(zero_row.values()) > 0, zero_row


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="#1597: a finished game that keeps no row uploads no W/D/L")
@pytest.mark.parametrize("sf_wdl", [DRAWN, DECISIVE], ids=["drawn", "decisive"])
def test_zero_row_games_reach_the_uploaded_wdl(sf_wdl) -> None:
    _stats, completed, audits = _curriculum(playout_cap_fraction=0.25, sf_wdl=sf_wdl)
    # What the PID reads equals what was played, every one of W, D and L.
    assert _uploaded(completed) == _played(audits)


# ---- #1596: a rule-ended draw with a TB-decisive last board -------------------

def _fifty_move_game(tmp_path: Path, *, syzygy_path: str | None,
                     syzygy_outcome_mode: str = "rule50_v1"):
    fens = tmp_path / "fens.txt"
    fens.write_text(FIFTY_MOVE_KQK + "\n")
    return _run(
        games=2,
        # Every net ply is a full search, so both plies keep their rows.
        search=SearchConfig(simulations=2, playout_cap_fraction=1.0),
        # Selfplay: the net plays both moves. No in-play adjudication, so this
        # is the play-through slice that the rescore runs on.
        game=GameConfig(max_plies=8, selfplay_fraction=1.0, syzygy_path=syzygy_path,
                        syzygy_adjudicate=False, syzygy_outcome_mode=syzygy_outcome_mode),
        opening=OpeningConfig(random_start_plies=0, opening_fen_list_path=str(fens),
                              opening_fen_prob=1.0),
    )


def _uploaded_draws_and_labels(completed: list[CompletedGameBatch]) -> tuple[int, list[int]]:
    return (_upload_buffer(completed).total_draw_games,
            [int(r.wdl_target) for b in completed for r in b.samples])


@pytest.mark.parametrize("syzygy_path", [None, TB_3MAN], ids=["no_tb", "tb"])
def test_precondition_fifty_move_draw_on_a_tb_decisive_board(tmp_path: Path, syzygy_path) -> None:
    """Not an xfail: in the exact run the #1596 test uses, both games are the
    fixture's two plies, end by the fifty-move rule, and end on a board the
    tablebase scores as decisive."""
    _stats, completed, audits = _fifty_move_game(tmp_path, syzygy_path=syzygy_path)
    assert len(completed) == len(audits) == 2
    with chess.syzygy.open_tablebase(TB_3MAN) as tb:
        for batch, audit in zip(completed, audits, strict=True):
            assert [r.ply_index for r in batch.samples] == [START_PLY, START_PLY + 1]
            final = chess.Board(audit.final_fen)
            assert final.halfmove_clock == 100
            assert final.is_fifty_moves()
            assert not final.is_checkmate()
            assert not final.is_stalemate()
            assert abs(tb.probe_wdl(final)) == 2


def test_control_fifty_move_ending_uploads_a_draw_without_tablebases(tmp_path: Path) -> None:
    _stats, completed, _audits = _fifty_move_game(tmp_path, syzygy_path=None)
    assert _uploaded_draws_and_labels(completed) == (2, [1, 1, 1, 1])


@pytest.mark.parametrize("syzygy_outcome_mode", [
    # rule50_v1 (default since #1631): the rescore checks the natural claim
    # first (rule50_match_status), so the fifty-move board is a draw, and the
    # earlier positive-clock positions are unresolved: the draw stands. Two
    # independent defences, so a mutant removing only one survives HERE; each
    # alone is pinned in test_tb_outcome_rule50 (clock) and
    # test_rule50_match_tablebase (claim), and removing both fails this test.
    "rule50_v1",
    # The legacy rule a deploy may pin (and the live run's): still clock-blind,
    # still relabels the draw as the TB win. #1596 stays open for this mode.
    pytest.param("theoretical_wdl", marks=pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="#1596: theoretical_wdl rescore relabels a fifty-move draw as a TB win")),
])
def test_fifty_move_draw_keeps_its_draw_under_syzygy_rescore(
    tmp_path: Path, syzygy_outcome_mode: str,
) -> None:
    _stats, completed, _audits = _fifty_move_game(
        tmp_path, syzygy_path=TB_3MAN, syzygy_outcome_mode=syzygy_outcome_mode)
    assert _uploaded_draws_and_labels(completed) == (2, [1, 1, 1, 1])
