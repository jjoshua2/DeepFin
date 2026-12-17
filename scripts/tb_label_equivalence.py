#!/usr/bin/env python3
"""Selfplay tablebase labels: native Fathom handle vs python-chess's reader.

``tablebase.py``'s label and adjudication functions read their tables through
``tb.label_tables`` (the vendored Fathom C prober plus a port of python-chess's
search for positions the loaded tables do not cover). This harness runs every
one of those functions twice on the same frozen, seeded sample, once on that
handle and once on python-chess's own reader (the reference this switch must
not change), and banks every observation, every mismatch and the timings.

Positions (legal boards only, ``board.is_valid()``; seeded, so a rerun with
the same tables and seed rebuilds the same sample):

* for every material class the tables cover, the categories of
  ``scripts/tb_prober_equivalence.py``: ``random`` (clock 0, 1, 50, 99, 100 or
  1..98), ``rule50_edge`` (a decisive board with its clock on the 50-move
  edge of its DTZ), ``ep`` / ``ep_decisive`` (a real double push; the ep right
  changes the WDL), ``castling`` (rights present: no label may answer) and
  ``edge_king`` (mates and stalemates nearby);
* ``above``: classes one to three men larger than the tables hold (up to 7
  men). The C prober answers none of them, so every label there is the port of
  python-chess's capture search (a capture into a won table position, etc.).

Games: from a sample of the start positions, a capture-biased random game of
up to ``--plies`` plies, so endings cross from above-capacity material into the
tables and through the 50-move clock; each game is rescored with every rescore
mode and draw rule.

Per position: raw ``probe_wdl`` / ``probe_dtz`` on the handle, ``probe_wdl``,
``rule50_adjudicate_result``, ``tb_adjudicate_result``, ``outcome_result`` in
every outcome mode, ``probe_best_move`` and ``rule50_match_status``. Per game:
``rescore_game_samples`` (each outcome mode) and ``rescore_game_rule_aware``
(each draw rule).

Usage::

    python scripts/tb_label_equivalence.py --tables /path/3-4-5:/path/6 --out OUT
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import random
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chess
import chess.syzygy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chess_anti_engine import tablebase
from chess_anti_engine.tb import _tb_ext, label_tables
from chess_anti_engine.utils.syzygy import SEPARATOR
from scripts import tb_prober_equivalence as eq

OUTCOME_MODES = (tablebase.OUTCOME_RULE50, tablebase.OUTCOME_THEORETICAL)  # outcome_result's modes


def _draw_rules() -> tuple[str, ...]:
    from chess_anti_engine.utils.claimable_outcome import DRAW_RULES

    return tuple(DRAW_RULES)


_EXTRA = "QRBNP"


def above_classes(classes: list[str], rng: random.Random, n: int) -> list[str]:
    """``n`` classes 1..3 men larger than the largest loaded class, at most 7."""
    top = max(len(c) - 1 for c in classes)
    out: list[str] = []
    if top >= 7:  # no class above the loaded tables is in reach
        if n > 0:
            print("tables reach 7 men: no above-table classes to sample", file=sys.stderr)
        return out
    while len(out) < n:
        base = rng.choice(classes)
        add = rng.randint(1, max(1, min(3, 7 - top)))
        strong, weak = base.split("v")
        for _ in range(add + (top - (len(base) - 1))):
            if rng.random() < 0.5:
                strong += rng.choice(_EXTRA)
            else:
                weak += rng.choice(_EXTRA)
        cls = f"{strong}v{weak}"
        if top < len(cls) - 1 <= 7:
            out.append(cls)
    return out


def build_positions(syzygy_path: str, seed: int, per_class: int, n_above: int,
                    per_above: int, py_tb) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    classes = eq.material_classes(syzygy_path)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(cat: str, cls: str, board: chess.Board | None) -> None:
        if board is None or not board.is_valid():
            return
        fen = board.fen()
        if fen in seen:
            return
        seen.add(fen)
        rows.append({"cat": cat, "cls": cls, "men": len(cls) - 1, "fen": fen})

    gens: list[tuple[str, Callable[[random.Random, str], chess.Board | None], int]] = [
        ("random", eq.gen_random, per_class),
        ("edge_king", eq.gen_edge_king, per_class // 4),
        ("ep", eq.gen_ep, per_class // 4),
        ("castling", eq.gen_castling, per_class // 8),
        ("rule50_edge", lambda r, c: eq.gen_rule50_edge(r, c, py_tb), per_class // 4),
        ("ep_decisive", lambda r, c: eq.gen_ep_decisive(r, c, py_tb), per_class // 8),
    ]
    for cls in classes:
        for cat, gen, want in gens:
            got = 0
            for _ in range(want * (400 if cat.startswith("ep") else 40)):
                if got >= want:
                    break
                before = len(rows)
                add(cat, cls, gen(rng, cls))
                got += len(rows) - before
    for cls in above_classes(classes, rng, n_above):
        for cat, gen in (("above", eq.gen_random), ("above_edge_king", eq.gen_edge_king),
                         ("above_ep", eq.gen_ep)):
            want = per_above if cat == "above" else max(1, per_above // 4)
            got = 0
            for _ in range(want * 40):
                if got >= want:
                    break
                before = len(rows)
                add(cat, cls, gen(rng, cls))
                got += len(rows) - before
    return rows


def play_game(start: chess.Board, rng: random.Random, plies: int) -> list[chess.Move]:
    """A capture-biased random game of 1..``plies`` plies. Half the games are
    cut before any rule ends them (selfplay rescores games that stopped at a
    ply cap or an adjudication, where the tables, not the rules, decide)."""
    board = start.copy(stack=False)
    moves: list[chess.Move] = []
    for _ in range(rng.randint(1, plies)):
        if board.is_game_over(claim_draw=False):
            break
        legal = list(board.legal_moves)
        caps = [m for m in legal if board.is_capture(m) or m.promotion]
        mv = rng.choice(caps) if caps and rng.random() < 0.4 else rng.choice(legal)
        board.push(mv)
        moves.append(mv)
    if rng.random() < 0.5:
        while moves and board.is_game_over(claim_draw=True):
            board.pop()
            moves.pop()
    return moves


def _call(fn: Callable[[], Any]) -> Any:
    try:
        out = fn()
    except (KeyError, chess.syzygy.MissingTableError):
        return "miss"
    except tablebase.MatchTablebaseError as exc:
        return f"MatchTablebaseError:{type(exc).__name__}"
    if isinstance(out, chess.Move):
        return out.uci()
    if isinstance(out, tablebase.RuleAwareRescore):
        return {k: getattr(out, k) for k in out.__dataclass_fields__}
    return out


def position_labels(fen: str, syzygy_path: str, handle) -> dict[str, Any]:
    board = chess.Board(fen)
    out: dict[str, Any] = {
        "raw_wdl": _call(lambda: handle.probe_wdl(board)),
        "raw_dtz": _call(lambda: handle.probe_dtz(board)),
        "probe_wdl": _call(lambda: tablebase.probe_wdl(board, syzygy_path)),
        "rule50_adjudicate_result": _call(lambda: tablebase.rule50_adjudicate_result(board, syzygy_path)),
        "tb_adjudicate_result": _call(lambda: tablebase.tb_adjudicate_result(board, syzygy_path)),
        "probe_best_move": _call(lambda: tablebase.probe_best_move(board, syzygy_path)),
        "rule50_match_status": _call(lambda: tablebase.rule50_match_status(board, handle)),
    }
    for mode in OUTCOME_MODES:
        out[f"outcome_result:{mode}"] = _call(lambda m=mode: tablebase.outcome_result(board, syzygy_path, m))
    return out


def game_labels(fen: str, uci_moves: list[str], syzygy_path: str) -> dict[str, Any]:
    start = chess.Board(fen)
    moves = [chess.Move.from_uci(u) for u in uci_moves]
    boards: list[chess.Board] = []
    replay = start.copy()
    for mv in moves:
        replay.push(mv)
        boards.append(replay.copy())
    out: dict[str, Any] = {}
    for mode in OUTCOME_MODES:
        out[f"rescore_game_samples:{mode}"] = _call(
            lambda m=mode: tablebase.rescore_game_samples(boards, syzygy_path, m))
    for rule in _draw_rules():
        out[f"rescore_game_rule_aware:{rule}"] = _call(
            lambda r=rule: tablebase.rescore_game_rule_aware(start, moves, "*", syzygy_path, draw_rule=r))
    return out


def run_backend(backend: str, syzygy_path: str, positions, games) -> tuple[list, list, dict[str, float]]:
    saved = tablebase.get_label_tablebase
    if backend == "python-chess":
        # every label function looks the handle up at call time
        setattr(tablebase, "get_label_tablebase", tablebase.get_tablebase)
    try:
        handle = tablebase.get_label_tablebase(syzygy_path)
        if backend == "fathom":
            assert isinstance(handle, label_tables.LabelTablebase)
            assert handle.backend == "fathom", "label handle is not on Fathom"
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        pos_out = [position_labels(p["fen"], syzygy_path, handle) for p in positions]
        timings["positions_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        game_out = [game_labels(g["fen"], g["moves"], syzygy_path) for g in games]
        timings["games_s"] = time.perf_counter() - t0
        timings.update(time_label_calls(syzygy_path, positions))
        return pos_out, game_out, timings
    finally:
        setattr(tablebase, "get_label_tablebase", saved)


def time_label_calls(syzygy_path: str, positions) -> dict[str, float]:
    """Mean seconds per call of the two label calls selfplay makes on the hot
    path: per-step adjudication (``outcome_result`` rule50_v1) and the DTZ
    policy label (``probe_best_move``), over the in-table positions."""
    boards = [chess.Board(p["fen"]) for p in positions if p["cat"] in ("random", "rule50_edge")]
    out: dict[str, float] = {}
    for name, fn in (
        ("outcome_result_rule50", lambda b: tablebase.outcome_result(b, syzygy_path, tablebase.OUTCOME_RULE50)),
        ("probe_best_move", lambda b: tablebase.probe_best_move(b, syzygy_path)),
    ):
        reps = 3
        t0 = time.perf_counter()
        for _ in range(reps):
            for b in boards:
                fn(b)
        out[f"{name}_s_per_call"] = (time.perf_counter() - t0) / max(1, reps * len(boards))
    out["timed_boards"] = float(len(boards))
    return out


def _md5(path: Path) -> str:
    """Hash in chunks: a 6-man table file can be gigabytes."""
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tables_manifest(syzygy_path: str) -> list[dict[str, Any]]:
    out = []
    for part in syzygy_path.split(SEPARATOR):
        for name in sorted(os.listdir(part)):
            if name.endswith((".rtbw", ".rtbz")):
                path = Path(part, name)
                out.append({"dir": part, "name": name, "bytes": path.stat().st_size,
                            "md5": _md5(path)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", "--syzygy-path", dest="syzygy_path", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--per-class", type=int, default=160)
    ap.add_argument("--above-classes", type=int, default=60)
    ap.add_argument("--per-above", type=int, default=40)
    ap.add_argument("--games", type=int, default=1500)
    ap.add_argument("--plies", type=int, default=120)
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    args.out.mkdir(parents=True, exist_ok=True)
    py_tb = eq.open_python_tablebase(args.syzygy_path)
    positions = build_positions(args.syzygy_path, args.seed, args.per_class, args.above_classes,
                                args.per_above, py_tb)
    rng = random.Random(args.seed + 1)
    starts = [p for p in positions if p["cat"] in ("random", "above", "above_edge_king", "rule50_edge")]
    games = []
    for p in rng.sample(starts, min(args.games, len(starts))):
        mv = play_game(chess.Board(p["fen"]), rng, args.plies)
        games.append({"fen": p["fen"], "cls": p["cls"], "moves": [m.uci() for m in mv]})

    results: dict[str, Any] = {}
    for backend in ("python-chess", "fathom"):
        results[backend] = run_backend(backend, args.syzygy_path, positions, games)
    py_pos, py_games, py_t = results["python-chess"]
    c_pos, c_games, c_t = results["fathom"]

    mismatches: list[dict[str, Any]] = []
    tally: Counter[str] = Counter()
    answered: Counter[str] = Counter()
    with gzip.open(args.out / "positions.jsonl.gz", "wt") as f:
        for p, a, b in zip(positions, py_pos, c_pos):
            f.write(json.dumps({**p, "python_chess": a, "fathom": b}) + "\n")
            for key in a:
                tally[f"{key}"] += 1
                tally[f"cat:{p['cat']}"] += key == "raw_wdl"
                if a[key] not in (None, "miss"):
                    answered[key] += 1
                    answered[f"{key}@{p['cat']}"] += 1
                if a[key] != b[key]:
                    mismatches.append({"kind": "position", **p, "fn": key, "python_chess": a[key], "fathom": b[key]})
    with gzip.open(args.out / "games.jsonl.gz", "wt") as f:
        for g, a, b in zip(games, py_games, c_games):
            f.write(json.dumps({**g, "python_chess": a, "fathom": b}) + "\n")
            for key in a:
                tally[key] += 1
                reason = a[key].get("reason") if isinstance(a[key], dict) else a[key]
                answered[f"{key}={reason}"] += 1
                if a[key] != b[key]:
                    mismatches.append({"kind": "game", **g, "fn": key, "python_chess": a[key], "fathom": b[key]})

    summary = {
        "seed": args.seed, "tables": args.syzygy_path,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "positions": len(positions), "games": len(games),
        "game_plies": sum(len(g["moves"]) for g in games),
        "positions_by_category": dict(Counter(p["cat"] for p in positions)),
        "positions_by_men": dict(Counter(p["men"] for p in positions)),
        "comparisons": dict(tally), "answered_by_python_chess": dict(answered),
        "mismatches": len(mismatches),
        "timings": {"python-chess": py_t, "fathom": c_t},
        "fathom_tables": list(_tb_ext.table_counts()),
        "python": platform.python_version(), "python_chess": chess.__version__,
        "platform": platform.platform(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (args.out / "mismatches.json").write_text(json.dumps(mismatches, indent=1) + "\n")
    (args.out / "tables.json").write_text(json.dumps(_tables_manifest(args.syzygy_path), indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("positions", "games", "game_plies", "mismatches", "timings")},
                     indent=1))
    for m in mismatches[:20]:
        print("MISMATCH", json.dumps(m))
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
