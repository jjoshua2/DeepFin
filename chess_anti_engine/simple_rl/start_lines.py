"""A second source of game starts: a list of lines beside the opening book (``--start-lines`` / ``--start-share``).

A share of a generation's games begins at the end of a line from a list instead of a book line. The list can hold any
positions (the move after a mistake of an earlier generation, random stored positions as a control); nothing here
knows how it was made, and no label reads it. A line is a list of moves from the standard start, as in the book, so the
history planes of the first position are real.

File: JSON lines, ``{"id": "...", "line": "<start FEN> | <uci> <uci> ..."}``, the book's own line grammar. Other keys are
left alone; the rows a generation used are copied unchanged into its collect (``STARTS_USED``). A file without rows is
allowed: every game then comes from the book. A row that cannot start a game is refused, not skipped: a list that lost
rows in silence would play another share than its writer meant.

Which games. The whole book draw is made as without a list. One permutation of the deal's game indices, seeded by (run
seed, generation), then names the games that change: the i-th index gets the i-th row taken. So every other game keeps
the opening it has without the list, a smaller share or a shorter list changes a subset of the same games, and neither
the order in which games finish nor the number of processes moves them. The book's cursor moves as without the list
(the replaced book lines count as used).

Which rows. File order, from a cursor of the list's own, kept in the collect manifest's ``start_lines`` record: a file
goes on where the newest earlier generation that used it (same sha256) stopped, whatever was played in between; a file
no earlier generation used starts at its first row. No row of a file is used twice; when it runs out, the rest of the
games stay with the book. A fork knows only the collects that were copied with it; an unsealed or missing collect above
a sealed one is refused, because its place in the file is unknown.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from chess_anti_engine.simple_rl.common import MANIFEST, read_manifest, resolve_collect_dir, seed_for
from chess_anti_engine.simple_rl.openings import STANDARD_FEN, BookLine, load_lines

START_BOOK = 0                       # ``book`` of a game from the list (a TRAIN book's number is refused below 1)
SOURCES = ("list", "book")           # games.jsonl ``start_source``
MAX_START_SHARE = 0.5
START_LINES = "start_lines"          # the record in the collect manifest and in the plan
STARTS_USED = "start_lines.jsonl"    # beside starts.txt: the rows this generation took, unchanged and in list order
GENERATION_FIELD = "{generation}"    # in --start-lines: replaced by the generation, four digits as in gen_0007
RUN_FIELD = "{run_dir}"              # in --start-lines: replaced by the run folder, which holds gen_0007 and the others


def start_lines_path(template: str, generation: int, run_dir: Path) -> Path:
    return Path(template.replace(GENERATION_FIELD, f"{int(generation):04d}").replace(RUN_FIELD, str(run_dir)))


def wanted_starts(share: float, games: int) -> int:
    """How many of ``games`` games begin from the list: the share, rounded down (0.3 x 10 is 3)."""
    return math.floor(round(float(share) * int(games), 6))


def validate_start_settings(settings: Any) -> None:
    share = settings.start_share
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0.0 <= share <= MAX_START_SHARE:
        raise ValueError(f"--start-share must be in [0, {MAX_START_SHARE}], got {share!r}")
    if not isinstance(settings.start_lines, str):
        raise ValueError(f"--start-lines must be a path, got {settings.start_lines!r}")
    if bool(settings.start_lines) != (share > 0):
        raise ValueError(f"--start-lines and --start-share need each other, got {settings.start_lines!r} and {share}: "
                         "one alone would change nothing")
    if not share:
        return
    if wanted_starts(share, settings.games) < 1:
        raise ValueError(f"--start-share {share} of {settings.games} games is less than one game")
    if settings.sf_opponent_one_in is not None:
        raise ValueError("--start-lines excludes Stockfish opponent games: their controller scores every game as a "
                         "book game")
    if settings.carry_games:
        raise ValueError("--start-lines with --carry-games is refused: no one has tested the two together")


def _line_fault(line: str) -> str | None:
    """Why no game can begin at the end of ``line``; None when one can."""
    from chess_anti_engine.selfplay.opening import _fen_reject_reason, seed_board_from_line

    root, _, moves = line.partition(" | ")
    if root != STANDARD_FEN or not moves:
        return f"it is not '{STANDARD_FEN} | <uci> <uci> ...'"
    if (reason := _fen_reject_reason(line)) is not None:
        return reason
    if BookLine(START_BOOK, root, tuple(m.uci() for m in seed_board_from_line(line).move_stack)).line != line:
        return "not in canonical form (single spaces, castling as e1g1)"  # the collector compares the text
    return None


@lru_cache(maxsize=4)
def _checked_rows(where: str, text: str) -> tuple[tuple[str, str, str], ...]:
    """(id, line, the row as written) of every row, checked once per process."""
    rows: list[tuple[str, str, str]] = []
    seen: dict[str, int] = {}
    for n, raw in enumerate(text.split("\n"), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except ValueError as exc:
            raise ValueError(f"{where}: row {n} is not JSON ({exc})") from exc
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("id", "line")):
            raise ValueError(f"{where}: row {n} needs a JSON object with a text 'id' and a text 'line'")
        if (fault := _line_fault(row["line"])) is not None:
            raise ValueError(f"{where}: row {n} (id {row['id']!r}): {fault}: {row['line']!r}")
        for value in (row["id"], row["line"]):
            if (first := seen.setdefault(value, n)) != n:
                raise ValueError(f"{where}: rows {first} and {n} hold the same {value!r}")
        rows.append((row["id"], row["line"], raw))
    return tuple(rows)


def read_start_lines(path: Path) -> tuple[tuple[tuple[str, str, str], ...], str]:
    """(the checked rows in file order, the file's sha256)."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise ValueError(f"--start-lines {path} does not read ({exc.strerror or exc})") from exc
    return _checked_rows(str(path), raw.decode()), hashlib.sha256(raw).hexdigest()


def _previous_position(gen_dir: Path, generation: int, sha256: str) -> int:
    """Where the newest earlier generation that used this same file stopped in it; 0 when none did.

    A generation without a sealed collect may have used the file. It is refused, unless no older one is sealed either:
    then it lies before a fork's boundary, and the fork starts the file again."""
    unknown: Path | None = None
    for g in range(int(generation) - 1, 0, -1):
        collect = Path(gen_dir).parent.parent / f"gen_{g:04d}" / "collect"
        try:
            manifest = read_manifest(collect)
        except ValueError as exc:
            raise ValueError(f"{collect / MANIFEST} is damaged ({exc}): the place in the start lines is unknown") from exc
        if manifest is None:
            unknown = unknown or collect
        if unknown is not None and (manifest is not None or g == int(generation) - 1):
            state, remedy = (("is not sealed", "Finish that collect") if unknown.is_dir() else
                             ("is missing", "Put its generation's folder back"))
            raise ValueError(f"{unknown} {state}, so its place in the start lines is unknown and rows could be used "
                             f"twice. {remedy}, or collect without --start-lines")
        record = (manifest or {}).get(START_LINES)
        if record is not None and record["sha256"] == sha256:
            return int(record["cursor_after"])
    return 0


def draw_start_lines(gen_dir: Path, generation: int, settings: Any, train_jsonl: Path) -> tuple[
        dict[int, dict[str, Any]], dict[str, Any] | None, list[str]]:
    """({index in the generation's games: opening row}, the ``start_lines`` record, the rows used as written);
    ({}, None, []) when off. Reads only: a function of the settings, the files and the earlier sealed collects."""
    if not settings.start_share:
        return {}, None, []
    path = start_lines_path(settings.start_lines, generation, Path(gen_dir).parent.parent)
    rows, sha256 = read_start_lines(path)
    if shared := {name for name, *_ in rows} & {row["id"] for row in load_lines(train_jsonl)}:
        raise ValueError(f"{path}: id {min(shared)!r} is also the id of a book line")
    games = int(settings.games)  # the whole deal: no game is carried in (validate_start_settings)
    wanted = wanted_starts(settings.start_share, games)
    first = _previous_position(gen_dir, generation, sha256)
    used = rows[first:first + wanted]
    order = np.random.default_rng(seed_for(settings.seed, "start-lines", int(generation))).permutation(games)
    record = {"path": str(path), "sha256": sha256, "rows_in_file": len(rows), "wanted": wanted, "taken": len(used),
              "cursor_before": first, "cursor_after": first + len(used)}
    return ({int(i): {"id": name, "book": START_BOOK, "line": line}
             for i, (name, line, _) in zip(order[:len(used)], used, strict=True)}, record, [raw for *_, raw in used])


def used_lines(collect_dir: Path) -> dict[str, str]:
    """{opening id: line} of the list rows a collect used ({} without a list): the ids no TRAIN book holds."""
    path = Path(collect_dir) / STARTS_USED
    raw = path.read_text().split("\n") if path.is_file() else []
    return {row["id"]: row["line"] for row in map(json.loads, filter(None, raw))}


def list_games(collect_dir: Path) -> np.ndarray:
    """The ids (int64) of the games that a sealed collect began from its list; none without one. (A book game with the
    same id has the same moves: it goes with them.)"""
    source = resolve_collect_dir(Path(collect_dir))
    if START_LINES not in (read_manifest(source) or {}):
        return np.zeros(0, np.int64)
    games = [json.loads(x) for x in (source / "games.jsonl").read_text().splitlines()]
    return np.asarray([g["game_id"] for g in games if source_of(g) == SOURCES[0]], dtype=np.int64)


def source_of(game: dict[str, Any]) -> str:
    return SOURCES[0] if int(game["book"]) == START_BOOK else SOURCES[1]


def realised(games: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What the finished games (games.jsonl) say of each source: counted off the games, never off the plan. A resign
    that was played out and proved wrong counts as ``resigned_wrong``."""
    out: dict[str, Any] = {}
    for source in SOURCES:
        own = [g for g in games if source_of(g) == source]
        met = [g["resign"] for g in own if g.get("resign") is not None]
        out[source] = {
            "games": len(own), "rows": sum(int(g["rows"]) for g in own),
            "plies": sum(int(g["total_plies"]) - int(g["start_ply"]) for g in own),
            "results": dict(sorted(Counter(g["result"] for g in own).items())),
            "games_without_a_move": sum(not g["moves"] for g in own),
            "resigned": sum(g["resolution"] == "resign" for g in own),
            "resign_played_out": sum(bool(r["played_out"]) for r in met),
            "resigned_wrong": sum(bool(r["wrong"]) for r in met)}
    listed, booked = (out[source] for source in SOURCES)
    return {"sources": out, **{f"share_of_{k}": listed[k] / max(1, listed[k] + booked[k]) for k in ("games", "rows")}}
