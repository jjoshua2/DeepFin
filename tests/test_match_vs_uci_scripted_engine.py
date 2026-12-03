"""``scripts/match_vs_uci.py`` driven against a scripted UCI subprocess.

The fake engine (``tests/_fake_uci_engine.py``) plays deterministic moves and
injects faults by ``go`` count, so each test pins one scoring rule of the
external yardstick on real UCI traffic rather than on a monkeypatched helper.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import pytest

from tests.script_loading import load_script_module

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "_fake_uci_engine.py"

# Six one-ply openings, Black to move. The first three give the greedy-vs-greedy
# pairing below three different pair scores.
OPENINGS = (
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1",
)


def _module():
    return load_script_module("match_vs_uci.py", "match_vs_uci_scripted_engine_test")


def _spec(*args: str) -> str:
    # `--device cpu` is a token the harness's GPU gate reads; the fake ignores it.
    return " ".join([sys.executable, str(FAKE), *args, "--device", "cpu"])


def _engine(module, *args: str) -> chess.engine.SimpleEngine:
    return module._open_engine(_spec(*args), timeout_s=20.0)


def _play(module, white_args, black_args, *, enforce: bool = False, nodes: int = 10, max_plies: int = 20):
    white, black = _engine(module, *white_args), _engine(module, *black_args)
    try:
        return module.play_one_game(
            white, black,
            limit_w=chess.engine.Limit(nodes=nodes), limit_b=chess.engine.Limit(nodes=nodes),
            enforce_nodes_w=enforce, enforce_nodes_b=enforce,
            max_plies=max_plies, game=1,
        )
    finally:
        for eng in (white, black):
            module._quit_engine(eng)


@pytest.mark.parametrize("enforce", [False, True], ids=["native_go_nodes", "enforced_nodes"])
def test_an_illegal_bestmove_loses_the_game_for_the_engine_that_sent_it(enforce: bool) -> None:
    """White's second move (go #2 of its process) is an illegal bestmove.

    python-chess refuses it with an EngineError; the harness used to let that
    abort the match, so the forfeit was never scored and a --resume replayed it.
    """
    module = _module()
    record = _play(module, ["--illegal-at", "2"], [], enforce=enforce, nodes=200)

    assert record.result == "0-1"
    assert record.termination == "illegal_or_null"
    assert record.plies == 2
    last = record.move_records[-1]
    assert (last.color, last.ply) == ("W", 3)
    assert last.move in ("a1a8", "h1h8")  # the token the engine sent, not "0000"


def test_an_illegal_bestmove_by_black_is_scored_from_whites_side() -> None:
    module = _module()
    record = _play(module, [], ["--illegal-at", "1"])

    assert (record.result, record.termination, record.plies) == ("1-0", "illegal_or_null", 1)


def test_an_illegal_warmup_move_still_fails_startup() -> None:
    module = _module()
    eng = _engine(module, "--illegal-at", "1")
    try:
        with pytest.raises(chess.engine.EngineError, match="illegal bestmove"):
            module._warmup_engine(eng, nodes=50, label="fake", timeout_s=20.0)
    finally:
        module._quit_engine(eng)


def test_enforced_nodes_record_what_the_engine_searched_after_stop() -> None:
    """The engine reports 100-node steps, then searches 5,000 more after stop.

    The old recorder kept the first report that crossed the budget (1,000), so a
    node-handicap match logged the declared budget while the engine searched six
    times more.
    """
    module = _module()
    eng = _engine(module, "--stop-lag-nodes", "5000")
    try:
        result = module._play_node_limited(eng, chess.Board(), nodes=1000)
    finally:
        module._quit_engine(eng)

    assert result.move is not None
    assert result.info["nodes"] >= 6000


def test_repeated_openings_are_one_cluster_and_unrepeated_ones_read_as_before() -> None:
    module = _module()
    # Two openings, each played as three identical pairs (scores 0.75 and 0.5).
    points = [1.0, 0.5, 0.5, 0.5] * 3
    clusters = ["a", "b"] * 3
    clustered = module._score_ci(points, clusters=clusters)
    naive = module._score_ci(points)
    assert clustered is not None
    assert naive is not None
    # Two effective samples, not six.
    assert (clustered[1] - clustered[0]) > 2.0 * (naive[1] - naive[0])
    # Every opening once: the cluster-robust interval IS the per-pair interval.
    distinct = [1.0, 0.5, 0.0, 0.5, 1.0, 1.0, 0.5, 0.5]
    assert module._score_ci(distinct, clusters=["a", "b", "c", "d"]) == pytest.approx(
        module._score_ci(distinct),
    )
    # One opening, however many pairs: no between-opening replication at all.
    assert module._score_ci([1.0, 0.5, 0.5, 0.5], clusters=["a", "a"]) is None


def _parse_summary(stdout: str) -> dict[str, object]:
    def grab(pattern: str) -> str:
        found = re.search(pattern, stdout, re.MULTILINE)
        assert found, f"{pattern!r} not in output:\n{stdout}"
        return found.group(1)

    lo, hi = grab(r"Score 95% CI: \[([0-9.]+), [0-9.]+\]"), grab(r"Score 95% CI: \[[0-9.]+, ([0-9.]+)\]")
    return {
        "wins": int(grab(r"^\s+A wins\s+: (\d+)")),
        "draws": int(grab(r"^\s+draws\s+: (\d+)")),
        "losses": int(grab(r"^\s+A losses : (\d+)")),
        "score": float(grab(r"^\s+A score\s+: ([0-9.]+)")),
        "elo": int(grab(r"Elo \(A - B\) ≈ ([+-]?\d+)")),
        "ci": (float(lo), float(hi)),
    }


def _clustered_ci(pair_scores: list[float], keys: list[str]) -> tuple[float, float]:
    """An independent cluster-robust interval, written from the formula."""
    n = len(pair_scores)
    mean = sum(pair_scores) / n
    by_key: dict[str, list[float]] = {}
    for key, score in zip(keys, pair_scores):
        by_key.setdefault(key, []).append(score)
    g = len(by_key)
    var = g / (g - 1) * sum((sum(v) - len(v) * mean) ** 2 for v in by_key.values()) / n**2
    half = 1.96 * math.sqrt(var)
    return max(0.0, mean - half), min(1.0, mean + half)


def test_a_scripted_match_summary_recomputes_from_its_game_log_and_pgn(tmp_path: Path) -> None:
    """Play 12 games (three openings, each twice) and re-derive the summary.

    W/D/L, score and Elo are recomputed from the JSONL game log and, separately,
    from the PGN; the interval is recomputed per opening cluster. The engines
    have no RNG, so each opening's second pair repeats its first move for move:
    the summary must say so and must not count six independent pairs.
    """
    openings = tmp_path / "openings.epd"
    openings.write_text("\n".join(OPENINGS) + "\n")
    pgn_path = tmp_path / "match.pgn"
    env = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
    proc = subprocess.run(
        [
            sys.executable, str(ROOT / "scripts" / "match_vs_uci.py"),
            "--engine-a", _spec("--mode", "greedy", "--seed", "0"),
            "--engine-b", _spec("--mode", "greedy", "--seed", "1"),
            "--games", "12", "--nodes", "10", "--max-plies", "120",
            "--openings", str(openings), "--pgn-out", str(pgn_path),
        ],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = _parse_summary(proc.stdout)

    rows = [json.loads(line) for line in pgn_path.with_name("match.games.jsonl").read_text().splitlines()]
    games = sorted((r for r in rows if "game_index" in r), key=lambda r: r["game_index"])
    assert [g["game_index"] for g in games] == list(range(12))

    # From the game log, scored from A's side by the result and the colour.
    def a_points(result: str, a_is_white: bool) -> float:
        if result == "1/2-1/2":
            return 0.5
        return 1.0 if (result == "1-0") == a_is_white else 0.0

    points = [a_points(g["result"], g["a_is_white"]) for g in games]
    assert [g["score_a"] for g in games] == points
    wins, draws = points.count(1.0), points.count(0.5)
    losses = points.count(0.0)
    score = sum(points) / len(points)
    assert (summary["wins"], summary["draws"], summary["losses"]) == (wins, draws, losses)
    assert summary["score"] == pytest.approx(score, abs=5e-4)
    assert summary["elo"] == round(-400 * math.log10(1 / score - 1))

    # From the PGN, by the engine names in the White/Black tags.
    pgn_points = []
    pgn_rules = []
    with pgn_path.open() as fh:
        while (game := chess.pgn.read_game(fh)) is not None:
            result = game.headers["Result"]
            pgn_points.append(a_points(result, game.headers["White"] == "A"))
            pgn_rules.append(game.headers.get("DrawRule"))
    assert pgn_points == points
    # The rule the match played (the default, #1604) is in every game-log row and
    # every PGN game, so a pooled reader cannot take these games for claimable ones.
    assert {g["draw_rule"] for g in games} == {"threefold"}
    assert pgn_rules == ["threefold"] * 12

    # The interval, clustered by the opening each pair started from.
    pair_scores = [(points[i] + points[i + 1]) / 2 for i in range(0, 12, 2)]
    keys = [chess.Board(g["opening_fen"]).epd() for g in games[::2]]
    assert len(set(keys)) == 3
    assert pair_scores[:3] == pair_scores[3:]  # the replayed pairs are identical
    lo, hi = _clustered_ci(pair_scores, keys)
    assert summary["ci"] == pytest.approx((lo, hi), abs=5e-4)
    assert "6 opening pairs from only 3 distinct start position(s)" in proc.stdout
