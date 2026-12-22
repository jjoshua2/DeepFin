"""Build run VP's opening book: 2,400 openings that no training game and no earlier match of the scratch line started from.

Source: the raw 8-move file of the UHO 2024 collection (human games cut after 16 plies, each with an engine evaluation in
its ``Annotator`` tag). The training book took only its lines evaluated at +60 to +109 centipawns. This book takes lines
at ``CP`` (+0 to +59) whose positions do not meet the training split's. TRAIN holds every opening of the training games;
EVAL holds every opening the scratch line's earlier panels and search matches were played from (ladder3, SB, SB2, GP, GPF, PF):

  - the line's last position lies on no path of a TRAIN or EVAL line, and no TRAIN or EVAL line ends on its path. That is
    the rule of the split itself (chess_anti_engine/simple_rl/openings.py), with the same position key and the same four
    mirror images;
  - no two chosen lines end in the same position or a mirror image of it.

The lines are ranked by sha256(salt, line), so the choice depends on the text of the lines and not on their order in the
file, and the first ``LINES`` that pass are written in that order. The same inputs give the same bytes. CPU only.

    PYTHONPATH=. python scripts/vp_openings.py --raw RawData.zip --split OPENINGS_DIR --out vp_2400.jsonl

A later run's book is drawn by the same rules with a ``--salt`` of its own, and ``--avoid`` names every book that the split does not
hold, VP's first of all: no line may meet one of theirs either. The output names each such file with its hash.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import chess

from chess_anti_engine.simple_rl.openings import (
    STANDARD_FEN,
    BookLine,
    _overlap_key,
    _overlap_keys,
    line_id,
    path_boards,
    usable,
)

RAW_SHA = "862e0bad8c30b29f37a5cc12c2064c36294917937e085a08a008ab62fb8e64e7"
MEMBER = "RawData_8mvs_-199_+199.pgn"
SPLIT_SHA = {"train.jsonl": "1a98416db7263005da0412403267e722b8b0e814c2569728ee77e35421bcef1f",
             "eval.jsonl": "1d3d13ed11d669d0b2c7263fbd0bdc35059cbc2bb02d2babb0023159e8b5e325"}
SALT = "scratch-vp-openings-v1"
LINES = 2400
PLIES = 16
CP = (0, 59)  # the evaluation in the file's own tag, both ends included
BOOK = 3  # 1 and 2 are the training split's two books
POOL = 4 * LINES  # ranked lines compared with the split in one pass; too few left is refused
EVAL_TAG = re.compile(r'\[Annotator "depth=\d+ eval=([+-]\d+)"\]')
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def games(raw: Path) -> Iterator[tuple[int, str]]:
    """(evaluation, movetext) of every game of the raw file."""
    with zipfile.ZipFile(raw) as z, z.open(MEMBER) as f:
        cp, text = None, []
        for line in io.TextIOWrapper(f, encoding="utf-8", errors="strict"):
            if line.startswith("["):
                if text:
                    if cp is not None:
                        yield cp, " ".join(text)
                    cp, text = None, []
                if m := EVAL_TAG.match(line):
                    cp = int(m[1])
            elif line.strip():
                text.append(line.strip())
        if text and cp is not None:
            yield cp, " ".join(text)


def book_line(movetext: str) -> BookLine | None:
    """The game as an opening line, or None when it is not exactly ``PLIES`` legal plies."""
    sans = [w for w in re.sub(r"\d+\.(\.\.)?", " ", movetext).split() if w not in RESULTS]
    if len(sans) != PLIES:
        return None
    board = chess.Board()
    try:
        moves = [board.push_san(san).uci() for san in sans]
    except ValueError:
        return None
    return BookLine(book=BOOK, root_fen=STANDARD_FEN, moves=tuple(moves))


def meets(pool: list[BookLine], split: list[BookLine]) -> set[int]:
    """Indices of the pool's lines that meet a line of the split, in either direction and in any mirror image."""
    ends: dict[str, set[int]] = {}
    path: dict[str, set[int]] = {}
    for i, line in enumerate(pool):
        for board in path_boards(line):
            for key in _overlap_keys(board):
                path.setdefault(key, set()).add(i)
        for key in _overlap_keys(line.final_board()):
            ends.setdefault(key, set()).add(i)
    out: set[int] = set()
    for line in split:
        keys = [_overlap_key(board.epd()) for board in path_boards(line)]
        out |= path.get(keys[-1], set())
        for key in keys:
            out |= ends.get(key, set())
    return out


def read_book(path: Path) -> list[BookLine]:
    """The openings of a book: JSON rows with a ``line``, or the bare lines, ``<start position> | <moves>``."""
    out = []
    for text in path.read_text().splitlines():
        fen, bar, moves = (json.loads(text)["line"] if text.startswith("{") else text).partition("|")
        if not bar or not moves.split():
            raise ValueError(f"{path} holds something that is no opening: {text[:80]!r}")
        out.append(BookLine(book=BOOK, root_fen=fen.strip(), moves=tuple(moves.split())))
    if not out:
        raise ValueError(f"{path} holds no opening")
    return out


def build(raw: Path, split_dir: Path, salt: str = SALT, avoid: list[Path] | None = None) -> tuple[list[BookLine], dict]:
    count: Counter[str] = Counter()
    lines: dict[str, BookLine] = {}
    for cp, movetext in games(raw):
        count["read"] += 1
        if not CP[0] <= cp <= CP[1]:
            continue
        count["in_range"] += 1
        line = book_line(movetext)
        if line is None:
            count["not_16_legal_plies"] += 1
            continue
        lines.setdefault(line.line, line)
    count["distinct"] = len(lines)
    ranked = sorted(lines.values(), key=lambda x: hashlib.sha256(f"{salt}\n{x.line}".encode()).hexdigest())[:POOL]
    split = [BookLine(book=r["book"], root_fen=r["line"].split("|")[0].strip(), moves=tuple(r["line"].split("|")[1].split()))
             for name in SPLIT_SHA for r in map(json.loads, (split_dir / name).read_text().splitlines())]
    other = [x for path in avoid or [] for x in read_book(path)]
    met, met_other, seen, chosen = meets(ranked, split), meets(ranked, other), set(), []
    for i, line in enumerate(ranked):
        if len(chosen) == LINES:
            break
        count["ranked_lines_looked_at"] += 1
        keys = _overlap_keys(line.final_board())
        if i in met:
            count["meets_the_split"] += 1
        elif i in met_other:
            count["meets_an_avoided_book"] += 1
        elif not usable(line):
            count["unusable"] += 1
        elif keys & seen:
            count["ends_like_an_earlier_line"] += 1
        else:
            seen |= keys
            chosen.append(line)
    if len(chosen) != LINES:
        raise ValueError(f"only {len(chosen)} of {LINES} lines among the first {POOL}")
    return chosen, dict(count)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--salt", default=SALT, help="ranks the lines; another one gives another book")
    p.add_argument("--avoid", type=Path, action="append", default=[], help="a book that no line may meet; repeat for more")
    a = p.parse_args()
    if sha(a.raw) != RAW_SHA or any(sha(a.split / k) != v for k, v in SPLIT_SHA.items()):
        raise ValueError("an input is not the registered file")
    if (a.salt == SALT) != (not a.avoid):
        raise ValueError("another salt than VP's needs --avoid with the books that are not in the split, VP's among them, and VP's takes none")
    chosen, count = build(a.raw, a.split, a.salt, a.avoid)
    with a.out.open("x") as f:
        for line in chosen:
            f.write(json.dumps({"id": line_id(line.line), "book": line.book, "line": line.line}) + "\n")
    more = {"salt": a.salt, "avoided": [[path.name, sha(path)] for path in a.avoid]} if a.avoid else {}
    print(json.dumps({**count, **more, "lines": len(chosen), "sha256": sha(a.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
