"""The VLW head-to-head reader on synthetic arena cells (no arena is run)."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from scripts import vlw_h2h as h

W_SHA, M_SHA, OPEN = "w" * 64, "m" * 64, "o" * 64


def _cell(d: Path, g: int, sims: int, pair_points: list[tuple[float, float]], **row_over) -> None:
    """Write one arena cell: per pair, the candidate's points as white then as black."""
    d.mkdir(parents=True)
    cand, ref = h.names(g)
    games: list[dict[str, Any]] = [{"kind": "header"}]
    pgn: list[str] = []
    for pid, pts in enumerate(pair_points):
        for a_is_white, c in zip((True, False), pts, strict=True):
            white_pts = c if a_is_white else 1 - c
            result = {1.0: "1-0", 0.0: "0-1", 0.5: "1/2-1/2"}[white_pts]
            games.append({"kind": "game", "pair_id": pid, "a_is_white": a_is_white, "result": result,
                          "score_candidate": c, "opening_uci": ["e2e4", str(pid)]})
            white, black = (cand, ref) if a_is_white else (ref, cand)
            pgn += [f'[White "{white}"]', f'[Black "{black}"]', f'[Result "{result}"]', ""]
    x = [(a + b) / 2 for a, b in pair_points]
    m = sum(x) / len(x)
    pen = Counter(x)
    gumbel = dict(h.GUMBEL, c_scale_root=-1.0)
    row = {"candidate_sha256": W_SHA, "reference_sha256": M_SHA, "openings_sha256": OPEN, "truncated": False,
           "resumed_pairs": 0, "game_log_agrees": True, "games": 2 * len(x), "pairs": len(x),
           "sims_candidate": sims, "sims_reference": sims, "seed": h.seed(sims, g), "draw_rule": "threefold",
           "temperature": 0.1, "gumbel_add_noise": False, "search_candidate": {"gumbel": gumbel},
           "search_reference": {"gumbel": gumbel}, "max_plies": 600, "max_plies_unresolved": 0,
           "pentanomial": {"WW": pen[1.0], "WD_DW": pen[0.75], "DD_WL": pen[0.5], "LD_DL": pen[0.25], "LL": pen[0.0]},
           "score": round(m, 5), "elo": round(h.elo(m), 2)}
    row.update(row_over)
    (d / "match.jsonl").write_text(json.dumps(row) + "\n")
    (d / "match.rc").write_text("0\n")
    (d / "games.jsonl").write_text("".join(json.dumps(e) + "\n" for e in games))
    (d / "match.pgn").write_text("\n".join(pgn) + "\n")


def _points(n: int, wins: int) -> list[tuple[float, float]]:
    """n pairs: ``wins`` pairs 1.5, the rest split between 1.0 and 0.5 so the variance is nonzero."""
    out = [(1.0, 0.5)] * wins
    rest = n - wins
    out += [(1.0, 0.0)] * (rest // 2) + [(0.5, 0.0)] * (rest - rest // 2)
    return out


def test_valid_cell_recounts_and_agrees(tmp_path):
    _cell(tmp_path / "c", 252, 256, _points(250, 150))
    c = h.read_cell(tmp_path / "c", 252, 256, (W_SHA, M_SHA), OPEN)
    assert c["valid"], c["problems"]
    assert c["pairs"] == 250
    assert c["elo"] > 0


@pytest.mark.parametrize(("change", "problem"), [
    ({"seed": 1}, "seed"),
    ({"candidate_sha256": M_SHA, "reference_sha256": W_SHA}, "seats"),
    ({"pairs": 249}, "size"),
    ({"max_plies_unresolved": 6}, "ply cap"),
    ({"resumed_pairs": 3}, "run"),
    ({"pentanomial": {"WW": 0, "WD_DW": 0, "DD_WL": 250, "LD_DL": 0, "LL": 0}}, "pentanomial"),
])
def test_each_registered_condition_invalidates(tmp_path, change, problem):
    _cell(tmp_path / "c", 252, 256, _points(250, 150), **change)
    c = h.read_cell(tmp_path / "c", 252, 256, (W_SHA, M_SHA), OPEN)
    assert not c["valid"]
    assert problem in c["problems"]


def test_pgn_names_are_compared_exactly(tmp_path):
    _cell(tmp_path / "c", 252, 256, _points(250, 150))
    pgn = tmp_path / "c/match.pgn"
    pgn.write_text(pgn.read_text().replace('"W252"', '"VLW-20261217_W252"'))
    c = h.read_cell(tmp_path / "c", 252, 256, (W_SHA, M_SHA), OPEN)
    assert "pgn names" in c["problems"]


def test_pool_is_the_equal_mean_with_delta_method_se():
    cells = [{"valid": True, "elo": e, "elo_se": s} for e, s in ((10, 20), (-2, 18), (6, 22), (2, 20))]
    p = h.pool(cells)
    assert p["elo"] == pytest.approx(4.0)
    assert p["se"] == pytest.approx(math.sqrt(20**2 + 18**2 + 22**2 + 20**2) / 4)
    assert h.pool([*cells[:3], {"valid": False}])["readable"] is False


def test_delta_method_matches_the_arena_interval_width(tmp_path):
    _cell(tmp_path / "c", 252, 256, _points(250, 150))
    c = h.read_cell(tmp_path / "c", 252, 256, (W_SHA, M_SHA), OPEN)
    m, se = c["score"], c["score_se"]
    exact = (h.elo(m + h.Z * se) - h.elo(m - h.Z * se)) / 2
    assert c["elo_se"] * h.Z == pytest.approx(exact, rel=0.02)


def test_winner_rule():
    assert h.winner({"readable": True, "elo": 3.0, "ci95": [-10.0, 16.0]}) == {
        "winner": "W", "elo": 3.0, "ci95": [-10.0, 16.0], "status": "chosen, not resolved"}
    assert h.winner({"readable": True, "elo": 0.0, "ci95": [-13.0, 13.0]})["winner"] == "M"  # 0 or below: M
    assert h.winner({"readable": True, "elo": -20.0, "ci95": [-33.0, -7.0]})["status"] == "resolved"
    assert h.winner({"readable": False})["winner"] == "M"


def test_a_cell_without_a_result_row_reads_its_single_rerun(tmp_path):
    (tmp_path / "g252_256").mkdir()  # died before its result row
    assert h.cell_dir(tmp_path, 252, 256) == tmp_path / "rerun/g252_256"
    _cell(tmp_path / "g253_256", 253, 256, _points(250, 150), seed=1)  # produced a row: never replaced
    assert h.cell_dir(tmp_path, 253, 256) == tmp_path / "g253_256"


def test_seeds_are_distinct_per_generation_and_depth():
    seeds = [h.seed(s, g) for s in (256, 100) for g in h.GENERATIONS]
    assert len(set(seeds)) == 8
