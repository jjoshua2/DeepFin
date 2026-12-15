"""A split may be reused only while its recorded files still match."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from chess_anti_engine.simple_rl import openings
from scripts import simple_rl_loop as loop


@pytest.fixture
def split(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    book = tmp_path / "book.pgn"
    book.write_text('[Event "a"]\n\n1. e4 e5 *\n\n[Event "b"]\n\n1. d4 d5 *\n')
    out = tmp_path / "split"
    argv = ["split-openings", "--out", str(out), "--book", f"{book}:8", "--eval-lines", "1"]
    assert loop.main(argv) == 0
    return book, out, argv


@pytest.mark.parametrize("name", ["book.pgn", "train.jsonl", "eval.jsonl", "eval.pgn", "summary.json"])
def test_split_reuse_detects_replacements_and_missing_files(
        split: tuple[Path, Path, list[str]], name: str) -> None:
    book, out, argv = split
    path = book if name == book.name else out / name
    old = path.read_bytes()
    path.write_bytes(old.replace(b"e4", b"c4") if path == book else b"{}")
    with pytest.raises(SystemExit, match=name):
        loop.main(argv)
    path.unlink()
    with pytest.raises(SystemExit, match=name):
        loop.main(argv)
    path.write_bytes(old)
    assert loop.main(argv) == 0


def test_preexisting_summary_is_checked_against_manifest_counts(split: tuple[Path, Path, list[str]]) -> None:
    _, out, argv = split
    manifest = out / "manifest.json"
    data = json.loads(manifest.read_text())
    data["outputs"].pop("summary.json", None)
    manifest.write_text(json.dumps(data))
    assert loop.main(argv) == 0
    summary = out / "summary.json"
    summary.write_text(json.dumps({**json.loads(summary.read_text()), "eval_max_plies": 1}))
    with pytest.raises(SystemExit, match=r"summary\.json"):
        loop.main(argv)
    assert loop.main([*argv, "--force"]) == 0
    assert json.loads(summary.read_text())["eval_max_plies"] == 2


def test_failed_force_keeps_previous_split_intact(
        split: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    book, out, argv = split
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    book.write_text(book.read_text().replace("e4 e5", "c4 c5").replace("d4 d5", "Nf3 Nf6"))

    def fail(_path: Path, _lines: list[openings.BookLine]) -> None:
        raise OSError("interrupted PGN write")

    monkeypatch.setattr(openings, "write_pgn", fail)
    with pytest.raises(OSError, match="interrupted PGN"):
        loop.main([*argv, "--force"])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.parametrize("name", ["train.jsonl", "eval.pgn", "summary.json"])
def test_run_refuses_changed_split_before_pinning(
        split: tuple[Path, Path, list[str]], tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    book, out, _ = split
    book.unlink()  # The source books are not required to consume a split.
    run = tmp_path / "run"
    argv = ["run", "--run-dir", str(run), "--openings-dir", str(out), "--generations", "1", "--random-init"]
    monkeypatch.setattr(loop, "init_run", lambda *_a, **_kw: pytest.fail("reached initialization"))
    (out / name).write_text('{"eval_max_plies": 1}')
    with pytest.raises(SystemExit, match=name):
        loop.main(argv)
    assert not run.exists()


def test_interrupted_publication_refuses_reuse_until_rebuilt(
        split: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    _, out, argv = split

    def stop(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(openings, "write_manifest", stop)
        with pytest.raises(KeyboardInterrupt):
            loop.main([*argv, "--force"])
    with pytest.raises(SystemExit, match="interrupted opening split"):
        loop.main(argv)
    with pytest.raises(ValueError, match="interrupted opening split"):
        openings.verify_split(out)
    assert loop.main([*argv, "--force"]) == 0
    openings.verify_split(out)


def test_only_consumed_files_are_needed_for_a_collect(split: tuple[Path, Path, list[str]], tmp_path: Path) -> None:
    book, out, _ = split
    book.unlink()
    (out / "eval.pgn").unlink()
    run = tmp_path / "run"
    args = loop.parser().parse_args(["run", "--run-dir", str(run), "--openings-dir", str(out),
                                     "--generations", "1", "--random-init", "--no-eval"])
    loop.validate_before_pinning(args, run, {"collect", "train"})


def test_source_change_during_split_does_not_replace_existing_files(
        split: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    _, out, argv = split
    before = (out / "manifest.json").read_bytes()
    read = openings.read_book

    def changing(path: Path, **_kwargs: object) -> list[openings.BookLine]:
        lines = read(path, book=1, max_plies=8)
        path.write_text(path.read_text().replace("e4", "c4"))
        return lines

    monkeypatch.setattr(openings, "read_book", changing)
    with pytest.raises(SystemExit, match="changed during split"):
        loop.main([*argv, "--force"])
    assert (out / "manifest.json").read_bytes() == before
    openings.verify_split(out)


def test_referenced_collect_also_needs_the_recorded_training_openings(
        split: tuple[Path, Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, out, _ = split
    run = tmp_path / "arm"
    (out / "train.jsonl").unlink()
    monkeypatch.setattr(loop, "precheck_source", lambda *_args: None)
    args = loop.parser().parse_args(["collect", "--run-dir", str(run), "--openings-dir", str(out),
                                     "--generation", "1", "--random-init", "--collect-from", str(tmp_path / "src")])
    with pytest.raises(SystemExit, match=r"train\.jsonl"):
        loop.validate_before_pinning(args, run, {"collect"})


def test_overlap_filter_cannot_publish_an_empty_training_book(
        split: tuple[Path, Path, list[str]]) -> None:
    book, out, argv = split
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    # One line is a prefix of the other, so either choice of EVAL excludes the other line.
    book.write_text('[Event "a"]\n\n1. e4 e5 *\n\n[Event "b"]\n\n1. e4 e5 2. Nf3 *\n')
    with pytest.raises(SystemExit, match="no TRAIN"):
        loop.main([*argv, "--force"])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
