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
    assert h.winner({"readable": False}) == {"winner": None, "status": "UNREAD"}


def test_a_cell_without_a_result_row_reads_its_single_rerun(tmp_path):
    (tmp_path / "g252_256").mkdir()  # died before its result row
    assert h.cell_dir(tmp_path, 252, 256) == tmp_path / "rerun/g252_256"
    _cell(tmp_path / "g253_256", 253, 256, _points(250, 150), seed=1)  # produced a row: never replaced
    assert h.cell_dir(tmp_path, 253, 256) == tmp_path / "g253_256"


def test_seeds_are_distinct_per_generation_and_depth():
    seeds = [h.seed(s, g) for s in (256, 100) for g in h.GENERATIONS]
    assert len(set(seeds)) == 8


def _run(tmp_path: Path, stopped: dict | None = None, marker: bool = False) -> Path:
    """A sealed run with both lines' train manifests for 252..255."""
    run = tmp_path / "VLW-20261217"
    for line, sha in (("W", W_SHA), ("M", M_SHA)):
        for g in h.GENERATIONS:
            t = run / line / f"loop/gen_{g:04d}/train"
            t.mkdir(parents=True)
            (t / "manifest.json").write_text(json.dumps({"outputs": {"model_avg": {"sha256": sha}}}))
    (run / "end.json").write_text(json.dumps({"stopped": stopped or {}}))
    if marker:
        (run / "lines_stopped").mkdir()
        (run / "lines_stopped/W.json").write_text(json.dumps({"generation": 255}))
    return run


def _all_cells(out: Path, wins: int) -> None:
    for g in h.GENERATIONS:
        _cell(out / f"g{g}_256", g, 256, _points(250, wins))
        _cell(out / f"g{g}_100", g, 100, _points(100, wins * 100 // 250))


def test_read_all_names_w_when_ahead(tmp_path):
    out = tmp_path / "out"
    _all_cells(out, 200)
    report = h.read_all(out, _run(tmp_path), OPEN)
    assert report["decision"]["winner"] == "W"
    assert report["decision"]["status"] == "resolved"


def test_read_all_never_names_a_winner_from_refused_cells(tmp_path):
    """Reviewer's probe 1: every cell and its rerun refused by the gate (rc 8, no row) -> no winner, exit 1."""
    out = tmp_path / "out"
    for sims in (256, 100):
        for g in h.GENERATIONS:
            for d in (out / f"g{g}_{sims}", out / f"rerun/g{g}_{sims}"):
                d.mkdir(parents=True)
                (d / "match.rc").write_text("8\n")
                (d / "match.refused.1.log").write_text("gpu_gate: refused\n")
    report = h.read_all(out, _run(tmp_path), OPEN)
    assert report["decision"] == {"winner": None, "status": "UNREAD"}
    assert report["cells"]["g252_256"]["gate_refusals"] == 1


@pytest.mark.parametrize("how", ["end.json", "marker"])
def test_read_all_gives_m_when_w_stopped_even_if_w_is_ahead(tmp_path, how):
    """Reviewer's probe 2: W stopped at 255 while ahead in every cell -> M, as the supervisor's eligible list says."""
    out = tmp_path / "out"
    _all_cells(out, 200)
    run = _run(tmp_path, stopped={"W": 255} if how == "end.json" else None, marker=how == "marker")
    assert h.read_all(out, run, OPEN)["decision"] == {"winner": "M", "status": "W stopped"}


def test_read_all_requires_the_sealed_run(tmp_path):
    run = _run(tmp_path)
    (run / "end.json").unlink()
    with pytest.raises(FileNotFoundError):
        h.read_all(tmp_path / "out", run, OPEN)


@pytest.mark.parametrize("damage", ["empty row", "row missing a field", "star result", "no game log", "no pgn"])
def test_malformed_cell_is_invalid_not_a_crash(tmp_path, damage):
    d = tmp_path / "c"
    _cell(d, 252, 256, _points(250, 150))
    if damage == "empty row":
        (d / "match.jsonl").write_text("  \n")
    elif damage == "row missing a field":
        row = json.loads((d / "match.jsonl").read_text())
        del row["seed"]
        (d / "match.jsonl").write_text(json.dumps(row) + "\n")
    elif damage == "no game log":
        (d / "games.jsonl").unlink()
    elif damage == "no pgn":
        (d / "match.pgn").unlink()
    else:
        games = (d / "games.jsonl").read_text().replace('"result": "1-0"', '"result": "*"', 1)
        (d / "games.jsonl").write_text(games)
    c = h.read_cell(d, 252, 256, (W_SHA, M_SHA), OPEN)
    assert c["valid"] is False
    assert c["problems"][0].startswith("malformed")
