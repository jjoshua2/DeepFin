"""The scripts that judge a match must not pass, or tighten, what they did not see.

- the time gate: a loss on time that is scored as a draw, a match without a game,
  two sides with one name, and an interval from repeated openings;
- the ratchet slope: how often its interval excludes a true slope of zero;
- the pooled fit: bootstrap replications that gave no rating;
- the sims ladder, the handicap harness and ``status.py --all``: settings that
  were accepted and then ignored.

The statistical ones are simulations with a fixed seed.
"""
from __future__ import annotations

import io
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import chess.engine
import numpy as np
import pytest

from scripts import match_vs_uci as uci_driver
from scripts import ordo_pooled_fit as fit
from scripts import ratchet_slope
from scripts import validate_time_mgmt as gate
from tests.test_status_run_binding import Fixture as StatusFixture

# --- the time gate -----------------------------------------------------------


def _late_game(monkeypatch: pytest.MonkeyPatch, *, white: str, black: str, fen: str) -> str:
    """The PGN of a game whose side to move answers half a second late, by the real driver."""
    board = chess.Board(fen)
    move = next(iter(board.legal_moves))
    times = iter([10.0, 10.5])
    with monkeypatch.context() as patch:
        patch.setattr(uci_driver, "_play_move", lambda *_a, **_k: uci_driver.MoveResult(move, {}))
        patch.setattr(uci_driver.time, "monotonic", lambda: next(times))
        engines: Any = (object(), object())
        record = uci_driver.play_one_game(
            *engines, limit_w=chess.engine.Limit(time=1), limit_b=chess.engine.Limit(time=1),
            enforce_nodes_w=False, enforce_nodes_b=False, clock_base_w_ms=100, clock_base_b_ms=100,
            max_plies=10, start_board=board,
        )
    assert (record.termination, record.result) == ("time", "1/2-1/2")
    out = io.StringIO()
    uci_driver._write_pgn_game(
        out, record=record, event="t", white_name=white, black_name=black, round_name="1", draw_rule="threefold",
    )
    return out.getvalue()


@pytest.mark.parametrize("fen", ["7k/8/8/8/8/8/8/KQ6 w - - 0 1", "kq6/8/8/8/8/8/8/7K b - - 0 1"])
@pytest.mark.parametrize("cand_is_late", [True, False])
def test_a_loss_on_time_scored_as_a_draw_fails_the_time_gate(
    monkeypatch: pytest.MonkeyPatch, fen: str, cand_is_late: bool,
) -> None:
    """The bare king cannot mate, so the driver scores the late side a draw."""
    white_is_late = chess.Board(fen).turn == chess.WHITE
    white, black = ("cand", "base") if white_is_late == cand_is_late else ("base", "cand")
    pgn = _late_game(monkeypatch, white=white, black=black, fen=fen)
    r = gate.aggregate_pgn(pgn, label_baseline="base", label_candidate="cand")
    assert (r.games, r.draws) == (1, 1)
    assert (r.candidate_flags, r.baseline_flags) == ((1, 0) if cand_is_late else (0, 1))
    assert not gate.validation_passed([r])
    # Against a fixed opponent only our own flags count.
    r.opponent_mode = True
    assert gate.validation_passed([r]) is not cand_is_late


def test_the_time_gate_does_not_pass_without_a_game() -> None:
    r = gate.aggregate_pgn("", label_baseline="base", label_candidate="cand")
    assert r.games == 0
    assert not gate.validation_passed([r])
    summary = gate.format_summary([r], baseline_label="base")
    assert "FAIL" in summary
    assert "NO GAME" in summary
    assert gate._result_record(r, baseline_label="base", draw_rule="threefold")["flag_safe"] is False


def test_two_sides_with_one_name_are_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValueError, match="both sides are named"):
        gate.aggregate_pgn("", label_baseline="x", label_candidate="x")
    # And before any game: --dry-run starts nothing, and still refuses.
    argv = ["validate_time_mgmt.py", "--checkpoint", "c.pt", "--dry-run", "--baseline", "abort_factor=0.7"]
    monkeypatch.setattr("sys.argv", [*argv, "--candidate", "abort_factor=0.70"])
    with pytest.raises(SystemExit) as refused:
        gate.main()
    assert refused.value.code == 2
    assert "both named 'abort_factor=0.7'" in capsys.readouterr().err
    monkeypatch.setattr("sys.argv", [*argv, "--candidate", "abort_factor=0.6"])
    assert gate.main() == 0


def _pair_pgn(opening: str, results: tuple[str, str]) -> str:
    """Both games of a pair: one book ply (tagged as the driver tags it) and one reply."""
    return "".join(
        f'[White "{w}"]\n[Black "{b}"]\n[Result "{res}"]\n[OpeningPlyCount "1"]\n\n1. {opening} {reply} {res}\n\n'
        for w, b, res, reply in (("base", "cand", results[0], "e6"), ("cand", "base", results[1], "a6"))
    )


def test_the_time_gate_names_the_opening_of_each_game() -> None:
    """The name is the start position, not the game's end and not the board's first position."""
    pgn = _pair_pgn("e4", ("1-0", "1-0")) + _pair_pgn("d4", ("0-1", "1-0")) + _pair_pgn("e4", ("1-0", "1-0"))
    r = gate.aggregate_pgn(pgn, label_baseline="base", label_candidate="cand")
    assert [r._openings[i] == r._openings[0] for i in range(6)] == [True, True, False, False, True, True]
    assert r.elo_ci95 is not None
    # One opening only is one sample, however many games were played from it.
    alone = gate.aggregate_pgn(_pair_pgn("e4", ("1-0", "0-1")) * 5, label_baseline="base", label_candidate="cand")
    assert alone.games == 10
    assert alone.elo_ci95 is None


def test_the_time_gate_interval_covers_with_repeated_openings() -> None:
    """25 openings, each played four times with the same moves: 25 samples, not 200 games.

    The true Elo is 0. Counting the games as independent covered it in about
    two of three matches.
    """
    rng = np.random.default_rng(20261230)
    openings = [name for name in map(str, range(25)) for _ in range(2)] * 4
    covered = 0
    for _ in range(1000):
        points = rng.integers(0, 2, 50).astype(float).tolist() * 4
        r = gate.ConfigResult(label="cand", knobs={}, games=200, candidate_points=sum(points),
                              _points=points, _openings=openings)
        ci = r.elo_ci95
        assert ci is not None
        lo, hi = ci
        assert lo is not None
        assert hi is not None
        covered += lo <= 0.0 <= hi
    assert 0.91 <= covered / 1000 <= 0.97


# --- the ratchet slope -------------------------------------------------------


def _excludes_zero(rows: int, *, true_error: float, slope_in_errors: float = 0.0, draws: int = 4000) -> float:
    """How often the slope's interval excludes 0, for rows that state an error of 17 Elo.

    ``true_error`` is the real error over the stated one; ``slope_in_errors``
    the true slope over its stated standard error.
    """
    rng = np.random.default_rng(20261230)
    x = np.arange(rows) * 12_000.0
    se = np.full(rows, 17.0)
    slope = slope_in_errors * 17.0 / float(np.sqrt(((x - x.mean()) ** 2).sum()))
    out = 0
    for _ in range(draws):
        y = slope * x + rng.normal(0.0, 17.0 * true_error, rows)
        _, _, lo, hi = ratchet_slope.weighted_slope(x, y, se)
        out += lo > 0 or hi < 0
    return out / draws


@pytest.mark.parametrize("true_error", [1.0, 2.0])
@pytest.mark.parametrize("rows", [4, 5, 8])
def test_the_slope_interval_excludes_a_true_zero_in_at_most_five_percent(rows: int, true_error: float) -> None:
    """It was 18.7% at 4 rows, the registered minimum. 0.06 is 5% plus three errors of 4,000 draws."""
    assert _excludes_zero(rows, true_error=true_error) <= 0.06


def test_the_slope_interval_still_finds_a_clear_slope() -> None:
    assert _excludes_zero(8, true_error=1.0, slope_in_errors=6.0, draws=500) >= 0.95


def test_rows_on_a_line_by_luck_do_not_give_an_interval_without_width() -> None:
    """Elo 0, 5, 10, 15, each +-33, printed [+0.417, +0.417] per 1,000 steps and SUCCESS."""
    x = np.array([0.0, 12_000.0, 24_000.0, 36_000.0])
    slope, _, lo, hi = ratchet_slope.weighted_slope(x, np.array([0.0, 5.0, 10.0, 15.0]), np.full(4, 33 / 1.96))
    assert [round(1000 * v, 2) for v in (slope, lo, hi)] == [0.42, -0.81, 1.65]


# --- the pooled fit ----------------------------------------------------------


def _pooled_fit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, lost_above: float, out_above: float = 9.0,
    argv: tuple[str, ...] = (),
) -> list[float]:
    """Run the pooled fit on 60 pairs with a stand-in for Ordo; returns every replication's rating.

    The stand-in rates by score. It gives no fit when A scores above
    ``lost_above``, and leaves B out above ``out_above``: what is lost depends
    on the data.
    """
    rng = random.Random(20261230)
    games = []
    for pair in range(60):
        for half, (white, black) in enumerate((("A", "B"), ("B", "A"))):
            games.append(fit.Game(white, black, rng.choice(("1-0", "1/2-1/2", "0-1")), str(pair), None, None, 2 * pair + half))
    pgn = tmp_path / "all.pgn"
    fit.write_pgn(pgn, games)
    drawn: list[float] = []

    def fake_ordo(_ordo: Path, played: Path, _out: Path, *, anchor: str | None, sims: int = 0) -> Any:
        del anchor
        rows = fit.read_games([played])
        score = sum(fit.RESULT_SCORE[g.result] if g.white == "A" else 1 - fit.RESULT_SCORE[g.result] for g in rows)
        rating = 700.0 * (score / len(rows) - 0.5)
        ratings = {"A": (rating / 2, 1.0), "B": (-rating / 2, 1.0)}
        if sims:  # the point fit
            return ratings
        drawn.append(rating)
        if score / len(rows) > lost_above:
            return None
        return {"A": ratings["A"]} if score / len(rows) > out_above else ratings

    monkeypatch.setattr(fit, "run_ordo", fake_ordo)
    binary = tmp_path / "not-executed"
    binary.write_text("")
    monkeypatch.setattr("sys.argv", ["ordo_pooled_fit.py", str(pgn), "--ordo", str(binary), "--bootstrap", "200", *argv])
    fit.main()
    return drawn


def test_the_pooled_fit_counts_its_replications(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    drawn = _pooled_fit(monkeypatch, tmp_path, lost_above=9.0, argv=("--also-game-bootstrap",))
    assert len(drawn) == 400
    out = capsys.readouterr().out
    for unit in ("pair", "game"):
        assert f"{unit} bootstrap: used 200 of 200 replications (0 gave no fit, 0 left a player out)" in out
    # One lost replication in 200 is told, and does not stop the fit.
    limit = max(drawn[:200]) / 700.0 + 0.5 - 1e-9
    _pooled_fit(monkeypatch, tmp_path, lost_above=limit)
    assert "used 199 of 200 replications (1 gave no fit, 0 left a player out)" in capsys.readouterr().out


@pytest.mark.parametrize("how", ["no fit", "a player out"])
def test_the_pooled_fit_refuses_an_interval_from_what_was_left(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], how: str,
) -> None:
    """The replications in which A does best are lost: the rest give a too narrow, too low interval."""
    drawn = _pooled_fit(monkeypatch, tmp_path, lost_above=9.0)
    level = sorted(drawn)[150]
    kept = [r for r in drawn if r <= level]
    assert fit.pct(kept, 0.975) < fit.pct(drawn, 0.975) - 20
    capsys.readouterr()

    limit = level / 700.0 + 0.5 + 1e-9
    limits: dict[str, Any] = {"lost_above": limit} if how == "no fit" else {"lost_above": 9.0, "out_above": limit}
    with pytest.raises(SystemExit, match=f"only {len(kept)} of 200 replications"):
        _pooled_fit(monkeypatch, tmp_path, **limits)
    out = capsys.readouterr().out
    assert f"used {len(kept)} of 200 replications" in out
    assert "95% CI" not in out


def test_a_contrast_without_replications_is_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _pooled_fit(monkeypatch, tmp_path, lost_above=9.0, argv=("--bootstrap", "0"))
    contrasts = capsys.readouterr().out.split("=== pairwise", 1)[1]
    assert "no interval: no replications" in contrasts


# --- settings that were accepted and ignored ---------------------------------


@pytest.mark.parametrize(("extra", "compiled"), [
    (["--device", "cuda"], False),                          # CUDA graphs can run: the fast path
    (["--device", "cuda", "--eval-max-batch", "0"], True),  # they cannot, and the work is enough
    (["--device", "cpu"], True),
    (["--device", "cpu", "--games-per-rung", "2"], False),  # not worth a compile
])
def test_the_ladder_takes_the_fast_path_like_the_standard_match(
    monkeypatch: pytest.MonkeyPatch, extra: list[str], compiled: bool,
) -> None:
    from scripts import elo_vs_sims as ladder

    seen: list[dict[str, Any]] = []
    caches: list[Path] = []

    def record(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return {"elo": 0.0, "elo_ci95": [0.0, 0.0], "pairs": 0}

    monkeypatch.setattr(ladder, "run_arena", record)
    monkeypatch.setattr(ladder, "_configure_shared_compile_cache", caches.append)
    monkeypatch.setattr("sys.argv", [
        "elo_vs_sims.py", "--checkpoint", "a.pt", "--sims", "32,64,128", "--search-shape", "play",
        "--on-max-plies", "draw", *extra,
    ])
    ladder.main()
    assert [kw["compile_models"] for kw in seen] == [compiled, compiled]
    assert len(caches) == int(compiled)
    # Forwarded: run_arena refuses `draw` for a match without tablebases.
    assert [kw["on_max_plies"] for kw in seen] == ["draw", "draw"]


@pytest.mark.parametrize("compiled", [False, True])
def test_the_handicap_harness_asks_for_the_cuda_graphs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, compiled: bool,
) -> None:
    """With graphs unless --compile: they replay the eager forward."""
    import torch

    from chess_anti_engine.uci import model_loader
    from chess_anti_engine.utils import gpu_gate
    from scripts import arena_standard
    from scripts import match_vs_handicapped_sf as harness

    asked: list[dict[str, Any]] = []

    class Built(Exception):
        pass

    def build(_model: Any, **kwargs: Any) -> Any:
        asked.append(kwargs)
        raise Built

    monkeypatch.setattr(gpu_gate, "require_gpu_idle", lambda *_a, **_k: None)
    monkeypatch.setattr(model_loader, "load_model_from_checkpoint", lambda *_a, **_k: SimpleNamespace())
    monkeypatch.setattr(arena_standard, "build_arena_evaluator", build)
    monkeypatch.setattr(arena_standard, "load_paired_openings", lambda *_a, **_k: [chess.Board()])
    monkeypatch.setattr(arena_standard, "_configure_shared_compile_cache", lambda _dir: None)
    monkeypatch.setattr(torch, "compile", lambda model: model)
    placeholder = tmp_path / "file"
    placeholder.write_text("x")
    monkeypatch.setattr("sys.argv", [
        "match_vs_handicapped_sf.py", "--checkpoint", str(placeholder), "--regret", "0.05", "--games", "2",
        "--stockfish", str(placeholder), "--openings", str(placeholder), "--no-syzygy-adjudication",
        "--device", "cuda", "--out", str(tmp_path / "out.json"), *(["--compile"] if compiled else []),
    ])
    with pytest.raises(Built):
        harness.main()
    assert [kw["cuda_graphs"] for kw in asked] == [not compiled]


def test_status_all_shows_the_trials_of_older_experiments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    f = StatusFixture(tmp_path, monkeypatch)
    run = tmp_path / "requested"
    artifacts = f.ray / "session_x/artifacts"
    f.trial(artifacts / "newer", run=run, marker="REQUESTED", iteration=3, trial_id="newer_00000", stamp=200)
    f.trial(artifacts / "older", run=run, marker="REQUESTED", iteration=9, trial_id="older_00000", stamp=100)
    f.trial(artifacts / "other", run=tmp_path / "other", marker="UNRELATED", iteration=9, trial_id="other_00000")
    f.trial(run / "tune", run=run, marker="REQUESTED", iteration=1, trial_id="kept_00000", stamp=50)

    def shown(*extra: str) -> set[str]:
        monkeypatch.setattr("sys.argv", ["status.py", "--run", str(run), *extra])
        f.module.main()
        out = capsys.readouterr().out
        return {name for name in ("newer", "older", "other", "kept") if f"{name}_00000" in out}

    assert shown() == {"newer"}
    assert shown("--all") == {"newer", "older", "kept"}
