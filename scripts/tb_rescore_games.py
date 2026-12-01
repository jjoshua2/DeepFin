"""Offline rule-aware tablebase rescore of banked games (#1596).

Reads a games JSONL (one finished game per line) and writes, per game, the
decision of ``tablebase.rescore_game_rule_aware`` against a table set you
choose -- typically LARGER than the generating worker had (6- or 7-man over a
5-man worker). The same function runs at finalize under
``syzygy_rescore_mode: rule_aware``; this is the offline twin, so a banked pool
can be re-labelled without regenerating it.

Each input line needs ``result`` and the moves played, plus a start position:

  * ``start_fen`` (the position the moves start from), or
  * ``root_fen`` + ``opening_moves`` (UCI), whose replay gives the start
    position WITH its move stack, so repetitions spanning the opening count;

and ``uci`` (list of UCI moves from the start position; simple_rl's
``games.jsonl`` carries it). ``game_id`` is copied through if present, and so
is ``stopped_by_tablebase`` (true for a game ended by in-play TB adjudication).

Output: one JSON line per game with ``game_id``, ``recorded_result``,
``result``, ``rescored``, ``reason``, and for ``reason == "tb_position"`` the
deciding ``ply``/``fen``/``wdl``/``dtz``/``halfmove_clock``. To relabel replay
rows from it, ``row_wdl_target(result, ply_index)`` below gives the row's new
``wdl_target`` (0=W/1=D/2=L, side to move at that absolute ply).

⚑ OWNER DECISION: applying these results changes training labels.

Usage:
  PYTHONPATH=. python scripts/tb_rescore_games.py --games games.jsonl \
      --tables /path/syzygy_3-4-5:/path/syzygy_6 --out decisions.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import chess

from chess_anti_engine.tablebase import RuleAwareRescore, get_tablebase, rescore_game_rule_aware


def row_wdl_target(result: str, ply_index: int) -> int:
    """A replay row's ``wdl_target`` (0=W/1=D/2=L, side-to-move POV) under ``result``.

    ``ply_index`` is the absolute game ply (``chess.Board.ply()``), so white is to
    move exactly at even plies -- the same POV finalize stamps on the row.
    """
    if result == "1/2-1/2":
        return 1
    if result not in ("1-0", "0-1"):
        raise ValueError(f"unknown result {result!r}")
    white_to_move = int(ply_index) % 2 == 0
    return 0 if (result == "1-0") == white_to_move else 2


def _start_board(game: dict[str, Any]) -> chess.Board:
    if game.get("root_fen"):
        board = chess.Board(str(game["root_fen"]))
        for uci in game.get("opening_moves") or ():
            board.push_uci(str(uci))
        if game.get("start_fen") and board.fen() != chess.Board(str(game["start_fen"])).fen():
            raise ValueError("root_fen + opening_moves does not reach start_fen")
        return board
    if game.get("start_fen"):
        return chess.Board(str(game["start_fen"]))
    raise ValueError("game needs start_fen or root_fen (+ opening_moves)")


def rescore_game_record(game: dict[str, Any], tables: str) -> RuleAwareRescore:
    start = _start_board(game)
    probe = start.copy()
    moves = []
    for uci in game.get("uci") or ():
        mv = chess.Move.from_uci(str(uci))
        if mv not in probe.legal_moves:
            raise ValueError(f"illegal move {uci} in {probe.fen()}")
        probe.push(mv)
        moves.append(mv)
    return rescore_game_rule_aware(
        start, moves, str(game["result"]), tables,
        stopped_by_tablebase=bool(game.get("stopped_by_tablebase", False)),
    )


def decision_row(game: dict[str, Any], decision: RuleAwareRescore) -> dict[str, Any]:
    row: dict[str, Any] = {
        "game_id": game.get("game_id"),
        "recorded_result": decision.recorded_result,
        "result": decision.result,
        "rescored": decision.rescored,
        "reason": decision.reason,
        "probed_positions": decision.probed_positions,
        "skipped_out_of_budget": decision.skipped_out_of_budget,
    }
    if decision.reason == "tb_position":
        row.update(ply=decision.ply, fen=decision.fen, wdl=decision.wdl,
                   dtz=decision.dtz, halfmove_clock=decision.halfmove_clock)
    return row


def rescore_games(games: Iterable[dict[str, Any]], tables: str) -> Iterator[dict[str, Any]]:
    for game in games:
        yield decision_row(game, rescore_game_record(game, tables))


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open() as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--tables", required=True, help="Syzygy dirs, os.pathsep-separated")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if get_tablebase(args.tables) is None:
        print(f"no tablebase could be opened from {args.tables!r}", file=sys.stderr)
        return 2
    counts: Counter[str] = Counter()
    with args.out.open("w") as out:
        for row in rescore_games(_read_jsonl(args.games), args.tables):
            counts[row["reason"]] += 1
            counts["rescored"] += int(bool(row["rescored"]))
            out.write(json.dumps(row) + "\n")
    print(json.dumps(dict(counts), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
