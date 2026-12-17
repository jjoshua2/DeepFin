"""A converted opening book must give the same openings as its PGN source.

`scripts/convert_opening_book.py` writes a PGN book as plain text that selfplay
reads without python-chess's PGN parser. These tests convert a small book that
has every kind of game the PGN loader treats specially, then compare the text
loader with the PGN loader (prefixes, weights and their order) for every
``max_plies`` up to the cap and several ``max_games``, and compare the boards
selfplay samples from each with the same seed.
"""
from __future__ import annotations

import gzip
import zipfile
from pathlib import Path

import numpy as np
import pytest

from chess_anti_engine.selfplay import opening
from chess_anti_engine.selfplay.opening import (
    OpeningConfig,
    _load_pgn_opening_sequences,
    _load_text_opening_sequences,
    sample_starting_board,
    warm_opening_book_cache,
)
from scripts import convert_opening_book


_GAMES = [
    "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 *",
    "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 *",  # same first plies as the first
    "1. d4 d5 2. c4 e6 3. Nc3 Nf6 *",
    "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 *",  # a repeat of the first
    '[FEN "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"]\n\n1... e5 2. Nf3 Nc6 *',
    '[FEN "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]\n\n1. e4 e5 *',  # the start, by FEN
    "1. e4 e5 2. Ke3 Nc6 *",  # an illegal move: the PGN loader skips the game
    '[Variant "Chess960"]\n[FEN "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9"]\n\n9. g3 *',
    "1. e4 e5 2. -- Nc6 3. Nf3 Nf6 *",  # a null move at ply 3
    "1. d4 Nf6 2. c4 e6 3. Nc3 Bb4 4. Qc2 O-O 5. a3 Bxc3+ 6. -- d5 *",  # a null move at ply 11
    "1. c4 *",
    "*",  # no moves
    "1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d4 exd4 6. cxd4 Bb4+ 7. -- d5 *",  # a null move past the cap
    "1. e4 {a comment with \u00e9 and \u212a} c5 (1... e5 2. Nf3) 2. Nf3 d6 *",
]
_CAP = 12


def _pgn(games: list[str]) -> str:
    return "\n\n".join(
        (g if g.startswith("[") else '[Event "?"]\n\n' + g) for g in games
    ) + "\n"


@pytest.fixture
def book(tmp_path: Path) -> Path:
    path = tmp_path / "book.pgn.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("a.pgn", _pgn(_GAMES[:7]))
        z.writestr("notes.txt", "not a pgn member")
        z.writestr("b.pgn", _pgn(_GAMES[7:]))
    return path


@pytest.fixture(autouse=True)
def _clear_caches():
    _load_pgn_opening_sequences.cache_clear()
    _load_text_opening_sequences.cache_clear()
    yield
    _load_pgn_opening_sequences.cache_clear()
    _load_text_opening_sequences.cache_clear()


def _convert(book: Path, out: Path, *extra: str) -> int:
    return convert_opening_book.main([str(book), str(out), "--max-plies-cap", str(_CAP), *extra])


@pytest.mark.parametrize("name", ["book.openings.txt", "book.openings.txt.gz"])
def test_converted_book_matches_pgn_loader(book: Path, tmp_path: Path, name: str) -> None:
    out = tmp_path / name
    assert _convert(book, out, "--verify", "4:0", "--verify", f"{_CAP}:3") == 0
    header = opening.text_book_header(out)
    assert header["games"] == str(len(_GAMES))
    assert header["max_plies_cap"] == str(_CAP)
    for max_plies in range(-1, _CAP + 1):
        for max_games in (0, 1, 3, 7, 9, 12, len(_GAMES), 200_000):
            want = _load_pgn_opening_sequences(str(book), max_plies=max_plies, max_games=max_games)
            got = _load_text_opening_sequences(str(out), max_plies=max_plies, max_games=max_games)
            assert got == want, (max_plies, max_games)
    # The book exercises what it is meant to: games the PGN loader skips, a
    # null move inside the cap (twice) and one past it, and a FEN root.
    opener = gzip.open if name.endswith(".gz") else open
    with opener(out, "rt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert lines.count("skip") == 2
    assert sum(line.endswith("\tnull") for line in lines) == 2
    assert any(not line.startswith(("#", "start", "skip")) for line in lines)


def test_converted_book_samples_the_same_boards(book: Path, tmp_path: Path) -> None:
    out = tmp_path / "book.openings.txt"
    assert _convert(book, out) == 0
    for max_plies, mix in ((4, 0.0), (_CAP, 0.5)):
        boards = {}
        for path in (book, out):
            cfg = OpeningConfig(
                opening_book_path=str(path), opening_book_max_plies=max_plies, opening_book_max_games=200_000,
                opening_book_path_2=str(path), opening_book_max_plies_2=2, opening_book_max_games_2=5,
                opening_book_mix_prob_2=mix, random_start_plies=0,
            )
            rng = np.random.default_rng(20261217)
            boards[path] = [
                (start.source, start.board.fen(), [m.uci() for m in start.board.move_stack])
                for start in (sample_starting_board(rng=rng, cfg=cfg) for _ in range(300))
            ]
        assert boards[out] == boards[book]
        assert len({fen for _, fen, _ in boards[out]}) > 3


def test_warm_cache_loads_converted_books(book: Path, tmp_path: Path) -> None:
    out = tmp_path / "book.openings.txt"
    assert _convert(book, out) == 0
    # The converter's own check bypasses the caches.
    assert _load_text_opening_sequences.cache_info().currsize == 0
    assert _load_pgn_opening_sequences.cache_info().currsize == 0
    warm_opening_book_cache(OpeningConfig(opening_book_path=str(out), opening_book_max_plies=4))
    assert _load_text_opening_sequences.cache_info().currsize == 1
    assert _load_pgn_opening_sequences.cache_info().currsize == 0


def test_converted_book_refuses_more_plies_than_its_cap(book: Path, tmp_path: Path) -> None:
    out = tmp_path / "book.openings.txt"
    assert _convert(book, out) == 0
    with pytest.raises(ValueError, match="holds 12 plies per game"):
        _load_text_opening_sequences(str(out), max_plies=_CAP + 1, max_games=0)


def test_converted_book_refuses_a_missing_game(book: Path, tmp_path: Path) -> None:
    out = tmp_path / "book.openings.txt"
    assert _convert(book, out) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    out.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header says"):
        _load_text_opening_sequences(str(out), max_plies=4, max_games=0)
    # Reading only the games that are there still works.
    assert _load_text_opening_sequences(str(out), max_plies=4, max_games=3)[0]


def test_converter_refuses_an_unverified_difference(book: Path, tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "book.openings.txt"
    real = convert_opening_book.game_line
    monkeypatch.setattr(convert_opening_book, "game_line",
                        lambda game, cap: real(game, cap).replace("e2e4", "d2d4"))
    assert _convert(book, out, "--verify", "4:0") == 1
    assert not out.exists()
    assert not list(tmp_path.glob(".tmp-*"))


def test_converter_always_checks_the_full_cap_and_writes_the_same_gzip(book: Path, tmp_path: Path, monkeypatch) -> None:
    first, second = tmp_path / "a.openings.txt.gz", tmp_path / "b.openings.txt.gz"
    assert _convert(book, first) == 0
    assert _convert(book, second) == 0
    assert first.read_bytes() == second.read_bytes()
    # With no --verify, a wrong conversion is still refused.
    real = convert_opening_book.game_line
    monkeypatch.setattr(convert_opening_book, "game_line",
                        lambda game, cap: real(game, cap).replace("e2e4", "d2d4"))
    assert _convert(book, tmp_path / "c.openings.txt.gz") == 1
    assert not (tmp_path / "c.openings.txt.gz").exists()


def test_converter_refuses_to_overwrite_and_bad_names(book: Path, tmp_path: Path) -> None:
    out = tmp_path / "book.openings.txt"
    assert _convert(book, out) == 0
    with pytest.raises(SystemExit):
        _convert(book, out)
    with pytest.raises(SystemExit):
        _convert(book, tmp_path / "book.txt")
    with pytest.raises(SystemExit):
        _convert(book, tmp_path / "other.openings.txt", "--verify", f"{_CAP + 1}:0")


def test_converter_checks_again_when_run_twice_in_one_process(
    tmp_path: Path, monkeypatch
) -> None:
    # The same output name twice in one process gives the same temporary name;
    # a cached loader would compare the second book with the first's results.
    source = tmp_path / "book.pgn"
    out = tmp_path / "book.openings.txt"
    source.write_text(_pgn(_GAMES[:3]), encoding="utf-8")
    assert _convert(source, out) == 0
    _load_pgn_opening_sequences(str(source), max_plies=_CAP, max_games=0)  # a warm, now stale, entry
    source.write_text(_pgn(_GAMES[2:6]), encoding="utf-8")
    assert _convert(source, out, "--force") == 0
    assert _load_text_opening_sequences.__wrapped__(
        str(out), max_plies=_CAP, max_games=0
    ) == _load_pgn_opening_sequences.__wrapped__(str(source), max_plies=_CAP, max_games=0)
    real = convert_opening_book.game_line
    monkeypatch.setattr(
        convert_opening_book,
        "game_line",
        lambda game, cap: real(game, cap).replace("d2d4", "e2e4"),
    )
    assert _convert(source, out, "--force") == 1


def test_converter_removes_its_temporary_file_when_writing_fails(
    book: Path, tmp_path: Path, monkeypatch
) -> None:
    out = tmp_path / "book.openings.txt.gz"

    def broken_write(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(gzip.GzipFile, "write", broken_write)
    with pytest.raises(OSError, match="disk full"):
        _convert(book, out)
    assert list(tmp_path.glob(".tmp-*")) == []
    assert not out.exists()


def test_converter_removes_its_temporary_file_when_replacing_fails(
    book: Path, tmp_path: Path
) -> None:
    out = tmp_path / "book.openings.txt"
    out.mkdir()  # os.replace cannot put a file over a directory
    with pytest.raises(IsADirectoryError):
        _convert(book, out, "--force")
    assert list(tmp_path.glob(".tmp-*")) == []
