"""Evaluate-stage guards: complete arenas only, an idempotent ledger, finite
tripwires, opening plies that cover every EVAL line, and the split / stage
re-run refusals of the CLI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.simple_rl import evaluate as ev
from scripts import simple_rl_loop


def _kw(run: Path) -> dict[str, Any]:
    for g in (0, 1):
        (run / f"gen_{g:04d}").mkdir(parents=True, exist_ok=True)
    for p in ("a.pt", "b.pt", "c.pt", "o.pgn"):
        (run / p).write_text(p)
    return {"run_dir": run, "generation": 1, "candidate": run / "a.pt", "previous": run / "b.pt",
            "reference": run / "c.pt", "openings_pgn": run / "o.pgn", "settings": ev.EvalSettings(games=2)}


def test_a_kill_between_the_two_matches_leaves_no_duplicate_ledger_rows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review item 4 (= lead D1), the reviewer's ledger_dup probe as a test."""
    calls = {"n": 0}

    def fake(cmd: list[str], *, out: Path, log: Path) -> dict[str, Any]:
        del cmd, log
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("killed during vs_reference")
        out.write_text(json.dumps({"score": 0.5}) + "\n")
        return {"score": 0.5, "games": 2, "games_requested": 2, "truncated": False}

    monkeypatch.setattr(ev, "run_arena", fake)
    kw = _kw(tmp_path)
    (tmp_path / ev.LEDGER).write_text(json.dumps({"generation": 0, "match": "older"}) + "\n")
    with pytest.raises(KeyboardInterrupt):
        ev.evaluate_generation(**kw)
    ev.evaluate_generation(**kw)
    ev.evaluate_generation(**kw)  # a full redo of a finished generation replaces, never appends
    rows = [json.loads(r) for r in (tmp_path / ev.LEDGER).read_text().splitlines()]
    assert [(r["generation"], r["match"]) for r in rows] == [(0, "older"), (1, "vs_previous"), (1, "vs_reference")]


@pytest.mark.parametrize("record", [
    {"games": 6, "games_requested": 8, "truncated": True},
    {"games": 8, "games_requested": 8, "truncated": True},
    {"games": 6, "games_requested": 8, "truncated": False},
    {"games": 8, "truncated": False},
])
def test_an_incomplete_arena_record_is_refused(tmp_path: Path, record: dict[str, Any]) -> None:
    with pytest.raises(RuntimeError, match="incomplete"):
        ev.check_complete(record, tmp_path / "arena.jsonl")
    ev.check_complete({"games": 8, "games_requested": 8, "truncated": False}, tmp_path / "arena.jsonl")


@pytest.mark.parametrize("limit", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_tripwire_limit_is_refused(limit: float) -> None:
    rows = [{"generation": 1, "draw_rate": 0.99}]
    with pytest.raises(ValueError, match="finite"):
        ev.check_tripwires(rows, {"max_draw_rate": limit})
    assert ev.check_tripwires(rows, {"max_draw_rate": 0.5})


def test_eval_opening_plies_follow_the_split_and_refuse_less(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text(json.dumps({"eval_max_plies": 16}))

    def ns(plies: int | None) -> argparse.Namespace:
        return argparse.Namespace(openings_dir=str(tmp_path), eval_opening_plies=plies)

    assert simple_rl_loop.eval_opening_plies(ns(None)) == 16
    assert simple_rl_loop.eval_opening_plies(ns(20)) == 20
    with pytest.raises(SystemExit, match="mid-line"):
        simple_rl_loop.eval_opening_plies(ns(8))


def test_a_split_rerun_with_other_settings_is_refused(tmp_path: Path) -> None:
    from chess_anti_engine.simple_rl import common

    out = tmp_path / "split"
    out.mkdir()
    book = tmp_path / "b.pgn"
    common.write_json_atomic(out / common.MANIFEST, {"config": {
        "eval_lines": 4000, "salt": "simple-rl-v1", "books": [{"path": str(book), "max_plies": 16, "book": 1}]}})
    assert simple_rl_loop.main(["split-openings", "--out", str(out), "--book", f"{book}:16"]) == 0
    with pytest.raises(SystemExit, match="different settings"):
        simple_rl_loop.main(["split-openings", "--out", str(out), "--book", f"{book}:16", "--salt", "other"])
    with pytest.raises(SystemExit, match="different settings"):
        simple_rl_loop.main(["split-openings", "--out", str(out), "--book", f"{book}:8"])


def test_every_arena_gets_the_run_pause_file_and_the_driver_markers(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cmds: list[list[str]] = []

    def fake(cmd: list[str], *, out: Path, log: Path) -> dict[str, Any]:
        del log
        cmds.append(cmd)
        out.write_text(json.dumps({"score": 0.5}) + "\n")
        return {"score": 0.5, "games": 2, "games_requested": 2, "truncated": False}

    monkeypatch.setattr(ev, "run_arena", fake)
    window = tmp_path / "gpu_window.marker"
    ev.evaluate_generation(**_kw(tmp_path), pause_markers=(window,))
    assert len(cmds) == 2  # vs_previous and vs_reference
    for cmd in cmds:
        markers = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--pause-marker"]
        assert markers == [str(tmp_path / "PAUSE"), str(window)]


def test_resume_checks_policy_entropy_after_the_interrupted_generation_trains(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    # Use the real driver, stage boundaries and tripwire table, with small
    # manifests in place of a chess engine and trainer.
    def seal(g: int, stage: str, data: dict[str, Any]) -> None:
        d = tmp_path / f"gen_{g:04d}" / stage
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(json.dumps(data))

    seal(0, "", {})
    for g in (1, 2):
        seal(g, "collect", {"stats": {}})
    seal(1, "train", {"summary": {"heldout_after": {"policy_entropy": 1.5}}})
    trained: list[int] = []

    def train(_a: argparse.Namespace, _run: Path, g: int) -> None:
        trained.append(g)
        seal(g, "train", {"summary": {"heldout_after": {"policy_entropy": 0.25}}})

    monkeypatch.setattr(simple_rl_loop, "verify_stage", lambda *_a, **_kw: None)
    monkeypatch.setattr(simple_rl_loop, "do_train", train)
    argv = ["run", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path),
            "--generations", "2", "--no-eval", "--tripwire", "--min-policy-entropy", "1"]
    assert simple_rl_loop.main(argv) == simple_rl_loop.EXIT_TRIPWIRE
    assert trained == [2]
    assert "gen 2: policy_entropy=0.2500" in capsys.readouterr().err
    # Rechecking a finished run must still catch the breach before extending it.
    assert simple_rl_loop.main([*argv, "--generations", "3"]) == simple_rl_loop.EXIT_TRIPWIRE
    assert trained == [2]
    assert not (tmp_path / "gen_0003").exists()
    # A shorter request ends at generation 1, regardless of later manifests.
    assert simple_rl_loop.main([*argv, "--generations", "1"]) == 0


@pytest.mark.parametrize(("column", "limit", "value"), [
    ("policy_entropy", "min_policy_entropy", float("inf")),
    ("draw_rate", "max_draw_rate", float("-inf")),
])
def test_nonfinite_readings_do_not_pass_a_tripwire(column: str, limit: str, value: float) -> None:
    breaches = ev.check_tripwires([{"generation": 1, column: value}], {limit: 0.5})
    assert len(breaches) == 1
    assert "unavailable" in breaches[0]


def test_rechecking_sealed_evaluation_uses_requested_generation(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(simple_rl_loop, "verify_before", lambda *_a, **_kw: None)
    for g, rate in [(1, 0.95), (2, 0.1)]:
        for stage, data in [("collect", {"stats": {"draw_rate": rate}}), ("eval", {})]:
            d = tmp_path / f"gen_{g:04d}" / stage
            d.mkdir(parents=True)
            (d / "manifest.json").write_text(json.dumps(data))
    argv = ["evaluate", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path),
            "--eval-opening-plies", "16", "--tripwire", "--max-draw-rate", "0.9"]
    assert simple_rl_loop.main([*argv, "--generation", "1"]) == simple_rl_loop.EXIT_TRIPWIRE
    assert simple_rl_loop.main([*argv, "--generation", "2"]) == 0
    # Missing data cannot pass using an earlier generation's healthy row.
    (tmp_path / "gen_0003" / "eval").mkdir(parents=True)
    (tmp_path / "gen_0003" / "eval" / "manifest.json").write_text("{}")
    assert simple_rl_loop.main([*argv, "--generation", "3"]) == 2
