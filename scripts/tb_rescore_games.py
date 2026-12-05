"""Offline rule-aware tablebase rescore of banked games (#1596).

Reads a games JSONL (one finished game per line) and writes, per game, the
decision of ``tablebase.rescore_game_rule_aware`` against a table set you
choose -- typically LARGER than the generating worker had (6- or 7-man over a
5-man worker). The same function runs at finalize under
``syzygy_rescore_mode: rule_aware``; this is the offline twin, so a banked pool
can be re-labelled without regenerating it. It adds no tablebase rule: a game
the board ended by rule keeps its result, otherwise the EARLIEST position the
shared 50-move rule (``tablebase.rule50_match_status_given``) decides sets it.

Each input line needs ``result`` (``1-0``, ``0-1``, ``1/2-1/2`` or ``*``) and
``uci`` (the UCI moves played from the start position), plus a start position,
first match wins:

  * ``root_fen`` + ``opening_moves`` (UCI), whose replay gives the start
    position WITH its move stack, so repetitions spanning the opening count;
  * ``start_fen`` (no move stack before it);
  * ``opening_id`` resolved through ``--openings`` (simple_rl's
    ``train.jsonl``: ``{"id", "line"}``, ``line`` = ``<root_fen> | <uci ...>``).
    simple_rl's ``games.jsonl`` rows carry ``opening_id`` and ``uci`` but no
    FEN, so they need this join.

A ``final_fen`` on the row is checked against the replay. ``game_id`` is copied
through. ``--tables`` is refused (exit 2) unless every directory in it holds
tables python-chess loads, every table has both its WDL and its DTZ file, and
every other table that a capture (one man fewer) or a promotion (the same
number of men) reaches is there too (the directories taken together): an empty
or missing directory, a WDL-only table, 7-man directories listed without the
3-6-man ones, or part of a 7-man set would otherwise read as "no position
decided" for many of its games.

``--draw-rule`` is the game-end draw rule the games were PLAYED under, which
decides whether a game's final position ended it (and so keeps its result):
``threefold`` (a position that has occurred three times, or clock 100: the
native selfplay rule and #1604's default) or ``claimable`` (drawn as soon as a
claim exists: the strict collect's rule before #1604). It is required, because
reading claim-ended games as ``threefold`` would let an earlier tablebase
position overwrite their natural draw. A row's own ``draw_rule`` must agree.
simple_rl's games.jsonl rows carry no ``draw_rule``, so pass the collect's
``manifest.json`` as ``--collect-manifest``: ``--draw-rule`` must then equal the
rule that collect played (``claimable_outcome.recorded_collect_draw_rule``,
which reads a collect sealed before #1604 as ``claimable`` on the strict route
and ``threefold`` on the native one), or the script exits 2.

Output: one JSON line per game with ``game_id``, ``recorded_result``,
``result``, ``rescored``, ``reason``, ``probed_positions``,
``unresolved_positions``, and for ``reason == "tb_position"`` the deciding
``ply``/``fen``/``wdl``/``dtz``/``halfmove_clock``. To relabel replay rows from
it, ``row_wdl_target(result, ply_index)`` below gives the row's new
``wdl_target`` (0=W/1=D/2=L, side to move at that absolute ply).

⚑ OWNER DECISION: applying these results changes training labels.

Usage:
  PYTHONPATH=. python scripts/tb_rescore_games.py --games games.jsonl \
      --openings openings/train.jsonl --draw-rule claimable \
      --collect-manifest gen_0003/collect/manifest.json \
      --tables /path/syzygy_3-4-5:/path/syzygy_6 --out decisions.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import chess

from chess_anti_engine.tablebase import RuleAwareRescore, rescore_game_rule_aware
from chess_anti_engine.simple_rl.common import refuse_mixed_rule_collect
from chess_anti_engine.utils.claimable_outcome import DRAW_RULES, recorded_collect_draw_rule
from chess_anti_engine.utils.syzygy import require_complete_table_set

_RESULTS = ("1-0", "0-1", "1/2-1/2", "*")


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


def _replay(root_fen: str, opening_moves: Iterable[object]) -> chess.Board:
    board = chess.Board(root_fen)
    for uci in opening_moves:
        board.push_uci(str(uci))  # raises on an illegal move
    return board


def _start_board(game: Mapping[str, Any], openings: Mapping[str, str]) -> chess.Board:
    if game.get("root_fen"):
        board = _replay(str(game["root_fen"]), game.get("opening_moves") or ())
    elif game.get("start_fen"):
        return chess.Board(str(game["start_fen"]))
    elif game.get("opening_id") is not None:
        line = openings.get(str(game["opening_id"]))
        if line is None:
            raise ValueError(f"opening_id {game['opening_id']!r} is not in --openings")
        root, _, moves = line.partition("|")
        board = _replay(root.strip(), moves.split())
    else:
        raise ValueError("game needs root_fen (+ opening_moves), start_fen, or opening_id with --openings")
    if game.get("start_fen") and board.fen() != chess.Board(str(game["start_fen"])).fen():
        raise ValueError("the opening replay does not reach start_fen")
    return board


def rescore_game_record(
    game: Mapping[str, Any], tables: str, *, draw_rule: str, openings: Mapping[str, str] | None = None,
) -> RuleAwareRescore:
    row_rule = game.get("draw_rule")
    if row_rule is not None and row_rule != draw_rule:
        raise ValueError(f"game was played under draw_rule={row_rule!r}, not --draw-rule {draw_rule!r}")
    result = str(game["result"])
    if result not in _RESULTS:
        raise ValueError(f"unknown result {result!r}")
    start = _start_board(game, openings or {})
    probe = start.copy(stack=False)
    moves = []
    for uci in game.get("uci") or ():
        mv = chess.Move.from_uci(str(uci))
        if mv not in probe.legal_moves:
            raise ValueError(f"illegal move {uci} in {probe.fen()}")
        probe.push(mv)
        moves.append(mv)
    if game.get("final_fen") and probe.fen() != chess.Board(str(game["final_fen"])).fen():
        raise ValueError(f"the moves reach {probe.fen()!r}, not final_fen {game['final_fen']!r}")
    return rescore_game_rule_aware(start, moves, result, tables, draw_rule=draw_rule)


def decision_row(game: Mapping[str, Any], decision: RuleAwareRescore) -> dict[str, Any]:
    row: dict[str, Any] = {
        "game_id": game.get("game_id"),
        "recorded_result": decision.recorded_result,
        "result": decision.result,
        "rescored": decision.rescored,
        "reason": decision.reason,
        "probed_positions": decision.probed_positions,
        "unresolved_positions": decision.unresolved_positions,
    }
    if decision.reason == "tb_position":
        row.update(ply=decision.ply, fen=decision.fen, wdl=decision.wdl,
                   dtz=decision.dtz, halfmove_clock=decision.halfmove_clock)
    return row


def rescore_games(
    games: Iterable[Mapping[str, Any]], tables: str, *, draw_rule: str,
    openings: Mapping[str, str] | None = None,
) -> Iterator[dict[str, Any]]:
    for game in games:
        yield decision_row(game, rescore_game_record(game, tables, draw_rule=draw_rule, openings=openings))


def check_collect_draw_rule(manifest_path: Path, draw_rule: str) -> None:
    """Raise ValueError unless ``draw_rule`` is the rule the collect behind
    ``manifest_path`` (a simple_rl collect ``manifest.json``) was played under."""
    manifest = json.loads(Path(manifest_path).read_text())
    refuse_mixed_rule_collect(manifest, where=str(manifest_path))
    settings = (manifest.get("config") or {}).get("settings")
    if not isinstance(settings, dict):
        raise ValueError(f"{manifest_path} has no config.settings: not a simple_rl collect manifest")
    played = recorded_collect_draw_rule(settings)
    if played != draw_rule:
        raise ValueError(f"{manifest_path}: the collect was played under draw_rule={played!r}, "
                         f"not --draw-rule {draw_rule!r}")


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open() as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def load_openings(path: Path) -> dict[str, str]:
    """``id`` -> ``line`` from a simple_rl openings JSONL (``train.jsonl``)."""
    out: dict[str, str] = {}
    for row in _read_jsonl(path):
        key = str(row["id"])
        if key in out and out[key] != row["line"]:
            raise ValueError(f"opening id {key!r} names two different lines in {path}")
        out[key] = str(row["line"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--tables", required=True, help="Syzygy dirs, os.pathsep-separated")
    ap.add_argument("--draw-rule", required=True, choices=DRAW_RULES,
                    help="the game-end draw rule the games were played under")
    ap.add_argument("--collect-manifest", type=Path, default=None,
                    help="the simple_rl collect manifest.json the games came from; --draw-rule must match it")
    ap.add_argument("--openings", type=Path, default=None,
                    help="simple_rl openings JSONL to resolve rows' opening_id")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        # Every component must hold tablebase files and every table both
        # halves: an empty directory opens fine, and a WDL-only table is
        # skipped by the 50-move rule, each reporting no_deciding_position.
        require_complete_table_set(args.tables, what="--tables")
        if args.collect_manifest is not None:
            check_collect_draw_rule(args.collect_manifest, args.draw_rule)
    except (ValueError, OSError) as exc:  # OSError: an unreadable --collect-manifest
        print(str(exc), file=sys.stderr)
        return 2
    openings = load_openings(args.openings) if args.openings is not None else None
    counts: Counter[str] = Counter()
    with args.out.open("w") as out:
        for row in rescore_games(_read_jsonl(args.games), args.tables, draw_rule=args.draw_rule, openings=openings):
            counts[row["reason"]] += 1
            counts["rescored"] += int(bool(row["rescored"]))
            out.write(json.dumps(row) + "\n")
    print(json.dumps(dict(counts), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
