"""Plan and verify one Q247 match. No launcher, model loading or writes.

Both arms use the same label in distinct directories. The supervisor owns
admission, elapsed process time, exit checks and sealing of these receipts.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shlex
import statistics
from datetime import datetime
from pathlib import Path

import chess
import chess.pgn

from scripts import tied_matches as tm

GEN = "run_VLRQ/loop/gen_0247"
MODEL = "591c7a755dad64011c6d8cefb66dd172dde899a9fe78d67a6400cec932c9f4a5"
TRAIN = "b481b30f3ae4a3ca9c2c33d9a183a9da22f699b664da3e20d21a771dff3cd394"
COLLECT = "4fde8d2f13889b9d336b47fd87e6a955e3fdf5391929d8bc2721263bc458b89e"
EVENT = "scratch-vsh"
FLAG = "search_heads_only_realised"


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _inputs(bank, dest, index, trimmed, sims):
    tm._need(
        type(index) is int and 0 <= index < 4 and type(trimmed) is bool,
        "panel index or mode",
    )
    tm._need(type(sims) is int and sims in (100, 256), "simulation depth")
    tm._need(
        bank.resolve() == bank and dest.resolve() == dest and not dest.is_relative_to(bank),
        "job paths",
    )
    model = bank / GEN / "train/model_avg.pt"
    train, collect = (
        model.with_name("manifest.json"),
        bank / GEN / "collect/manifest.json",
    )
    tm._need(
        tm._sha(model) == MODEL and tm._sha(train) == TRAIN and tm._sha(collect) == COLLECT,
        "Q247 identity",
    )
    tm._need(
        tm._sha(bank / tm.BOOK) == tm.BOOK_SHA
        and tm._sha(bank / tm.REF) == tm.REF_SHA
        and tm._sha(bank / tm.SF) == tm.SF_SHA,
        "match source",
    )
    tb = tm._json(collect)["config"]["settings"]["syzygy"]
    chunk = (0, 1, 8, 9)[index]
    row: dict = {
        "chunk": chunk,
        "sims": sims,
        "rung": "n768",
        "label": f"n768_Q247_s{sims}_c{chunk}",
    }
    return row, tb, (model, MODEL, train, tm._json(train)["runtime"]["torch"])


def argv(bank: Path, dest: Path, index: int, trimmed: bool, sims: int) -> list[str]:
    """Arguments after the registered, normally gated match script."""
    row, tb, source = _inputs(bank, dest, index, trimmed, sims)
    nodes, opts = tm._opponent(row["rung"], tb)
    return [
        "--checkpoint",
        str(source[0]),
        "--checkpoint-sha256",
        MODEL,
        "--openings",
        str(bank / tm.BOOK),
        "--openings-sha256",
        tm.BOOK_SHA,
        "--pair-offset",
        str(100 * row["chunk"]),
        "--pairs",
        "100",
        "--sims",
        str(sims),
        "--lc0-nodes",
        str(nodes),
        "--seed",
        str(tm.SEED),
        "--draw-rule",
        "threefold",
        "--max-plies",
        "600",
        "--device",
        "cuda",
        "--lc0-cmd",
        shlex.quote(str(bank / tm.SF)),
        "--lc0-procs",
        "8",
        *(s for k, v in opts for s in ("--engine-option", f"{k}={v}")),
        "--opponent-name",
        "SF_n768",
        "--pgn-event",
        EVENT,
        "--gumbel",
        tm.GUMBEL,
        "--syzygy",
        tb,
        "--eval-max-batch",
        "4096",
        "--torch-threads",
        "2",
        *(["--search-heads-only"] if trimmed else []),
        "--out-dir",
        str(dest),
        "--label",
        row["label"],
    ]


def _replay(g):
    """Legal history and normal results. Check material only for adjudicated endings."""
    board = chess.Board(g["opening_root_fen"])
    pgn = chess.pgn.Game()
    pgn.setup(board)
    node: chess.pgn.GameNode = pgn
    for uci in g["opening_uci"] + g["moves"]:
        tm._need(
            board.halfmove_clock < 100 and not board.is_repetition(3) and not board.is_insufficient_material(),
            "play after draw",
        )
        move = board.push_uci(uci)
        tm._need(move and move.uci() == uci, "null or noncanonical move")
        node = node.add_variation(move)
    result = board.result()
    if result == "*" and (board.is_repetition(3) or board.halfmove_clock >= 100):
        result = "1/2-1/2"
    if result != "*":
        tm._need(g["termination"] == "rules" and g["result"] == result, "terminal result")
    else:
        tm._need(
            g["termination"] == "max_plies" or (g["termination"] == "syzygy" and chess.popcount(board.occupied) <= 6),
            "ending",
        )
    us, them = f"{g['label']}_s{g['sims']}", "SF_n768"
    pgn.headers.update(
        Event=f"{EVENT} {g['label']}",
        White=us if g["we_are_white"] else them,
        Black=them if g["we_are_white"] else us,
        Result=g["result"],
        PairId=str(g["pair_id"]),
        PairHalf=str(g["half"]),
        OpeningId=g["opening_id"],
        Termination=g["termination"],
        OpeningPlies=str(len(g["opening_uci"])),
        DrawRule="threefold",
    )
    return str(pgn) + "\n\n"


def check(bank: Path, dest: Path, index: int, trimmed: bool, revision: str, sims: int) -> dict:
    """Verify the four producer files, including every move, report and PGN."""
    tm._need(re.fullmatch("[0-9a-f]{40}", revision), "revision")
    row, tb, source = _inputs(bank, dest, index, trimmed, sims)
    label = row["label"]
    names = (
        f"settings_{label}.json",
        f"games_{label}.jsonl",
        f"summary_{label}.json",
        f"{label}.pgn",
    )
    tm._need({p.name for p in dest.iterdir()} == set(names), "job inventory")
    data = {name: tm._read(dest / name) for name in names}
    settings, games, summary, pgn = data.values()
    st = json.loads(settings, object_pairs_hook=tm._pairs)
    sm = json.loads(summary, object_pairs_hook=tm._pairs)
    start = datetime.strptime(st.pop("started"), "%Y-%m-%dT%H:%M:%S%z")
    tm._need(Path(st["python"]).is_absolute(), "interpreter")
    ours = st["ours"]
    if trimmed:
        tm._need(ours.pop(FLAG, None) is True, "missing realised treatment")
    offset = row["chunk"] * 100
    book = [json.loads(line) for line in tm._read(bank / tm.BOOK).splitlines()[offset : offset + 100]]
    nodes = tm._settings(bank, row, {"syzygy": tb, "revision": revision}, source, st, book)
    expected = dict(
        ours["search"]["gumbel"],
        c_puct=2.5,
        cpuct_factor=0.0,
        cpuct_base=38739.0,
        fpu_reduction=1.2,
    )
    tm._need(_digest(ours["gumbel"]) == _digest(expected), "Gumbel parameters")
    tm._games(games, row, book, nodes, MODEL, sm)
    wall, search, opponent = (sm[k] for k in ("wall_s", "ours_search_s", "lc0_wall_s"))
    tm._need(
        search <= opponent <= wall and all(round(v, 1) == v for v in (search, opponent, wall)),
        "clocks",
    )
    records = [json.loads(line) for line in games.splitlines()]
    last = 0
    for g in records:
        t = g.pop("t")
        tm._need(
            type(t) is float and math.isfinite(t) and last <= t <= wall and round(t, 1) == t,
            "game clock",
        )
        last = t
    records.sort(key=lambda g: (g["pair_id"], g["half"]))
    tm._need("".join(map(_replay, records)).encode() == pgn, "PGN mismatch")
    plies = sum(g["plies"] for g in records)
    reports = [v for g in records for v in g["lc0_reported_nodes"]]
    # Only start time, per-game completion times and the realised treatment flag vary.
    return {
        "index": index,
        "trimmed": trimmed,
        "sims": sims,
        "chunk": row["chunk"],
        "revision": revision,
        "started": start.isoformat(),
        "checkpoint": MODEL,
        "identity": _digest([st, records]),
        "games": len(records),
        "plies": plies,
        "reports": len(reports),
        "median_nodes": statistics.median(reports),
        "wall_s": wall,
        "ours_search_s": search,
        "lc0_wall_s": opponent,
        "games_per_s": len(records) / wall,
        "our_moves_per_search_s": (plies - len(reports)) / search,
        "sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in data.items()},
    }


def compare(m: dict, t: dict) -> None:
    """Refuse timing inference from a different opening, search, trajectory or node report."""
    tm._need(
        m["trimmed"] is False
        and t["trimmed"] is True
        and all(
            m[key] == t[key]
            for key in (
                "index",
                "sims",
                "chunk",
                "revision",
                "checkpoint",
                "identity",
                "games",
                "plies",
                "reports",
                "median_nodes",
            )
        ),
        "unmatched games",
    )
