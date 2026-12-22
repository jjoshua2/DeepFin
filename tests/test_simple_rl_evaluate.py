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
    {"games": 8.5, "games_requested": 8, "truncated": False},
    {"games": 8, "games_requested": 8.5, "truncated": False},
])
def test_an_incomplete_arena_record_is_refused(tmp_path: Path, record: dict[str, Any]) -> None:
    with pytest.raises(RuntimeError, match="incomplete"):
        ev.check_complete(record, tmp_path / "arena.jsonl", expected_games=8)
    ev.check_complete({"games": 8, "games_requested": 8, "truncated": False}, tmp_path / "arena.jsonl", expected_games=8)


@pytest.mark.parametrize("flags", [
    ["--eval-games", "3"],
    ["--eval-max-plies", "0"],
    ["--eval-sims", "-1"],
    ["--eval-seed", "-1"],
    ["--eval-concurrency", "0"],
    ["--eval-opening-plies", "0"],
    ["--arena-arg=--candidate-value-from=other.pt"],
    ["--arena-arg=--reference-value-f", "--arena-arg=other.pt"],
    ["--arena-arg=--candidate-value-rec=1,0.1"],
    ["--arena-arg=--reference-value-recal=1,0.1"],
    ["--arena-arg=--sprt-lookahead-pairs=2"],
    ["--arena-arg=--max-seconds=10"],
    ["--arena-arg=--games=2"],
    ["--arena-arg=--reference", "--arena-arg=other.pt"],
    ["--arena-arg=--opening-pl=1"],  # argparse accepts unambiguous prefixes
    ["--arena-arg=--sims-reference=1"],
    ["--arena-arg=--cand-gumbel=topk=8, simulations =1"],
    ["--arena-arg=--ref-gum", "--arena-arg=add_noise=true"],
    ["--arena-arg=--sprt"],
    ["--arena-arg=--draw-rule=claimable"],
    ["--arena-arg=--out=other.jsonl"],
])
def test_invalid_arena_settings_are_refused_before_pinning(
        tmp_path: Path, flags: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(simple_rl_loop, "check_run_config", lambda *_: pytest.fail("reached pinning"))
    run = tmp_path / "run"
    with pytest.raises(SystemExit, match=r"--arena-arg|--eval-"):
        simple_rl_loop.main(["run", "--run-dir", str(run), "--openings-dir", str(tmp_path),
                             "--generations", "1", "--device", "cpu", "--random-init",
                             "--eval-opening-plies", "16", *flags])
    assert not run.exists()


@pytest.mark.parametrize("flags", [[], ["--max-draw-rate", "nan"]])
def test_invalid_tripwire_cannot_start_a_run_or_unseal_a_redo(
        tmp_path: Path, flags: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    run = tmp_path / "run"
    common = ["--run-dir", str(run), "--openings-dir", str(tmp_path), "--device", "cpu",
              "--eval-opening-plies", "16", "--tripwire", *flags]
    monkeypatch.setattr(simple_rl_loop, "init_run", lambda *_a, **_kw: pytest.fail("reached init"))
    assert simple_rl_loop.main(["run", "--generations", "1", "--random-init", "--no-eval", *common]) == 2
    assert not run.exists()
    sealed = run / "gen_0001" / "eval" / "manifest.json"
    sealed.parent.mkdir(parents=True)
    sealed.write_text("{}")
    monkeypatch.setattr(simple_rl_loop, "do_evaluate", lambda *_: pytest.fail("reached evaluate"))
    assert simple_rl_loop.main(["evaluate", "--generation", "1", "--redo", *common]) == 2
    assert sealed.read_text() == "{}"


def test_arena_search_tuning_is_still_forwarded(tmp_path: Path) -> None:
    extra = ("--cand-gumbel", "topk=8", "--ref-gumbel=topk=8", "--temperature=0.2")
    cmd = ev.arena_command(candidate=tmp_path / "a.pt", reference=tmp_path / "b.pt",
                           openings_pgn=tmp_path / "o.pgn", out=tmp_path / "out.jsonl", label="test",
                           settings=ev.EvalSettings(extra_args=extra))
    # Each seat's spec also carries the loop's Q scale (tests/test_scratch_q_scale_default.py).
    assert cmd[-len(extra):] == ["--cand-gumbel", "q_spread_floor=2.0,topk=8",
                                 "--ref-gumbel=q_spread_floor=2.0,topk=8", "--temperature=0.2"]


def test_wrong_size_second_match_cannot_replace_ledger_or_seal_eval(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(cmd: list[str], *, out: Path, log: Path) -> dict[str, Any]:
        del cmd, log
        games = 200 if "vs_previous" in out.name else 2
        record = {"games": games, "games_requested": games, "truncated": False}
        out.write_text(json.dumps(record) + "\n")
        return record

    monkeypatch.setattr(ev, "run_arena", fake)
    kw = _kw(tmp_path)
    kw["settings"] = ev.EvalSettings(games=200)
    ledger = tmp_path / ev.LEDGER
    old = json.dumps({"generation": 0, "match": "older"}) + "\n"
    ledger.write_text(old)
    with pytest.raises(RuntimeError, match="200"):
        ev.evaluate_generation(**kw)
    assert ledger.read_text() == old
    assert ev.read_manifest(tmp_path / "gen_0001" / "eval") is None


def test_arena_sees_relative_paths_from_the_loop_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setattr(ev, "REPO_ROOT", tmp_path)
    # A real child must see both the caller's pause marker and output directory.
    Path("PAUSE").touch()
    out = Path("arena.jsonl")
    script = ("from pathlib import Path; assert Path('PAUSE').is_file(); "
              """Path('arena.jsonl').write_text('{"games":2,"games_requested":2,"truncated":false}')""")
    assert ev.run_arena([sys.executable, "-c", script], out=out, log=Path("arena.log"))["games"] == 2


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
    out = tmp_path / "split"
    book = tmp_path / "b.pgn"
    book.write_text('[Event "a"]\n\n1. e4 e5 *\n\n[Event "b"]\n\n1. d4 d5 *\n')
    argv = ["split-openings", "--out", str(out), "--eval-lines", "1", "--book"]
    assert simple_rl_loop.main([*argv, f"{book}:16"]) == 0
    assert simple_rl_loop.main([*argv, f"{book}:16"]) == 0
    with pytest.raises(SystemExit, match="different settings"):
        simple_rl_loop.main([*argv, f"{book}:16", "--salt", "other"])
    with pytest.raises(SystemExit, match="different settings"):
        simple_rl_loop.main([*argv, f"{book}:8"])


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
    # Extension preflights the next draw before rechecking the tripwire.
    from tests.test_simple_rl_resume import _LINES

    (tmp_path / "train.jsonl").write_text(json.dumps({"id": "o0", "book": 1, "line": _LINES[0]}))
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
