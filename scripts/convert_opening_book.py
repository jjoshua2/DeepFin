"""Convert a PGN opening book to the plain-text book selfplay reads without PGN parsing.

    python scripts/convert_opening_book.py BOOK.pgn.zip OUT.openings.txt.gz \
        --max-plies-cap 16 --verify 4:200000 --verify 16:200000

The output keeps every game of the book in the order the PGN loader reads them
(format: `chess_anti_engine/selfplay/opening.py`, "Converted opening books"),
with each mainline cut at ``--max-plies-cap``. It then loads the output with
the text loader and the source with the PGN loader at the cap over every game,
and for every ``--verify`` ``max_plies:max_games`` pair, and refuses (deleting nothing but its own
temporary file) unless both give the same prefixes, weights and order.

Point a config's ``opening_book_path`` at the output only after checking that
its ``max_plies`` settings are at most the cap. This uses python-chess offline;
the converted book is read without it.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import sys
from itertools import islice
from pathlib import Path

import chess
import chess.pgn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.selfplay.opening import (
    TEXT_BOOK_MAGIC,
    TEXT_BOOK_START,
    TEXT_BOOK_SUFFIXES,
    _iter_pgn_bytes_from_path,
    _load_pgn_opening_sequences,
    _load_text_opening_sequences,
    pgn_prefix,
)


def game_line(game: chess.pgn.Game, cap: int) -> str:
    """One game as a converted-book line. Whether the loader skips the game and
    its root come from `pgn_prefix` itself; only the null-move cut is read here."""
    prefix = pgn_prefix(game, 0)
    if prefix is None:
        return "skip"
    root = prefix[0]
    moves: list[str] = []
    null = False
    for move in islice(game.mainline_moves(), cap):
        if not move:
            null = True
            break
        moves.append(move.uci())
    if "\t" in root or "\n" in root:
        raise ValueError(f"unexpected whitespace in root FEN {root!r}")
    line = f"{TEXT_BOOK_START if root == chess.STARTING_FEN else root}\t{' '.join(moves)}"
    return line + "\tnull" if null else line


def iter_game_lines(source: Path, cap: int):
    """Every game of the book as the PGN loader reads them, as lines."""
    for blob in _iter_pgn_bytes_from_path(source):
        pgn_io = io.StringIO(blob.decode("utf-8", errors="replace"))
        while True:
            game = chess.pgn.read_game(pgn_io)
            if game is None:
                break
            yield game_line(game, cap)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert(source: Path, out: Path, *, cap: int) -> tuple[int, Path]:
    """Write the book for ``out`` to a temporary file beside it (gzip when
    ``out`` ends in .gz); return the game count and that file."""
    lines = list(iter_game_lines(source, cap))
    header = [
        TEXT_BOOK_MAGIC,
        f"# source: {source.name}",
        f"# source_sha256: {_sha256(source)}",
        f"# python_chess: {chess.__version__}",
        f"# max_plies_cap: {cap}",
        f"# games: {len(lines)}",
    ]
    text = "\n".join(header + lines) + "\n"
    tmp = out.with_name(f".tmp-{os.getpid()}-{out.name}")  # keeps the suffix the loader reads
    try:
        if out.name.lower().endswith(".gz"):
            # No time or file name in the gzip header: the same book converts to
            # the same bytes, so its SHA-256 identifies it.
            with tmp.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as f:
                f.write(text.encode("utf-8"))
        else:
            tmp.write_text(text, encoding="utf-8", newline="\n")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return len(lines), tmp


def verify(source: Path, converted: Path, pairs: list[tuple[int, int]]) -> list[str]:
    """Pairs where the text loader and the PGN loader disagree."""
    # The uncached loaders: the cached ones key on the path, so a second
    # conversion in one process would compare against stale results.
    load_pgn = _load_pgn_opening_sequences.__wrapped__
    load_text = _load_text_opening_sequences.__wrapped__
    bad = []
    for max_plies, max_games in pairs:
        want = load_pgn(str(source), max_plies=max_plies, max_games=max_games)
        got = load_text(str(converted), max_plies=max_plies, max_games=max_games)
        if got != want:
            bad.append(f"{max_plies}:{max_games}")
    return bad


def _pair(text: str) -> tuple[int, int]:
    plies, _, games = text.partition(":")
    return int(plies), int(games)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="PGN book (.pgn, .pgn.zip or .zip)")
    ap.add_argument("out", type=Path, help="output, ending in .openings.txt or .openings.txt.gz")
    ap.add_argument("--max-plies-cap", type=int, required=True, help="plies kept per game")
    ap.add_argument("--verify", type=_pair, action="append", default=[], metavar="MAX_PLIES:MAX_GAMES",
                    help="check this loader setting against the PGN loader (repeatable)")
    ap.add_argument("--force", action="store_true", help="replace an existing output")
    args = ap.parse_args(argv)

    if not args.out.name.lower().endswith(TEXT_BOOK_SUFFIXES):
        ap.error(f"output must end in one of {TEXT_BOOK_SUFFIXES}")
    if args.out.exists() and not args.force:
        ap.error(f"{args.out} exists (pass --force to replace it)")
    if args.max_plies_cap < 0:
        ap.error("--max-plies-cap must be >= 0")
    for max_plies, _ in args.verify:
        if max_plies > args.max_plies_cap:
            ap.error(f"--verify max_plies {max_plies} is above the cap {args.max_plies_cap}")

    # Every game at the full cap is always checked (it also checks the game
    # count); --verify adds the settings the configs will use.
    pairs = [(args.max_plies_cap, 0), *args.verify]
    games, tmp = convert(args.source, args.out, cap=args.max_plies_cap)
    try:
        bad = verify(args.source, tmp, pairs)
        if not bad:
            os.replace(tmp, args.out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if bad:
        tmp.unlink(missing_ok=True)
        print(f"refused: the converted book differs from the PGN loader at {', '.join(bad)}", file=sys.stderr)
        return 1
    print(f"wrote {args.out}: {games} games, cap {args.max_plies_cap} plies, "
          f"verified max_plies:max_games {', '.join(f'{p}:{g}' for p, g in pairs)} against the PGN loader")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
