"""Our net with 64 searches against Lc0's small nets of 2018/19 and against the published small net, everyone in the same plain search.

One block of about 25 minutes on the card; nothing trains. Record, rule and what each word means:
docs/experiments/2026-12-24-early-lc0-nets.md. A cell is 200 openings with both colours; the cells of a wave are played at the
same time, each in a process of its own.

    python scripts/early_nets.py next   --inputs I --out O     # the next wave with an open cell, or nothing
    python scripts/early_nets.py play   --inputs I --out O --wave 1
    python scripts/early_nets.py decide --inputs I --out O     # writes O/decision.json, once
    python scripts/early_nets.py check  --inputs I --out O     # recounts it

``I/start.json`` names the revision, the PyTorch build, the tablebases, the book and Stockfish; ``I/nets`` holds the nets and
``I/reference`` what other programs say about them on 164 positions. Digests are the registered ones below. ``--small N K`` plays N
openings with K searches (a rehearsal); its files say so and cannot be read as the cell's.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chess
import numpy as np

from scripts import tied_matches as tm

NETS = {  # name -> (file, digest)
    "A-615": ("A-615.pt", "32802daae0c8ff722f05219af750d3bc72f13a890b3731940cf0314772e5953a"),
    "35162": ("35162.pb.gz", "1baf1af6279e3aa793e6edbcf1bc299ecc7caf99f0ea40bfa46d6b005ba6afa2"),
    "35631": ("35631.pb.gz", "beafd5d7b3f3cfe3efa476c0412428cc331f86771e86e3611d7f742e871be265"),
    "published-896": ("published-896.onnx", "5c26b42bc7adf33ef20b6d5e6507d8bf01e023b7b2fbbfd53caa0fcc57e6ab91"),
}
OURS, SMALL, LARGE, PUBLISHED = NETS
GAMES = {OURS: 2_361_600, SMALL: 2_352_568, LARGE: 10_007_270}  # self-play games behind each net
BOOK_SHA = "e42885a4d1b36fab0511c9c1c4d75a8032ded6d91201d0e4e6a92acdd3515d9c"  # VP's book; its panel played openings 0 to 1599
OPENINGS = (1600, 200)  # first, number
SEARCHES, C, FPU = 64, 1.2533, 0.2
# The temperature at which each net's prior gives Stockfish's move the most weight, on 3,544 stored positions (third wave only)
OWN_TEMPERATURE = {OURS: 1.65, SMALL: 1.15, LARGE: 1.1, PUBLISHED: 0.9}
RUNG = "n1024"
MAX_PLIES = 600  # after the opening; then a draw
AGREE = 0.003  # largest difference to the reference, of a prior and of a value, on the playing device
PUBLISHED_ZONES = (180.0, 345.0)  # fixed on 2026-12-24 by the study that measured its lead without search

CAP_MIB = 1536  # what PyTorch may take on the card in each process; above it the cell fails
NEED_MIB = 10_240  # four processes with their CUDA contexts (about 700 MiB each)
ENGINES = 4  # Stockfish processes in each cell of the second wave


# ── The cells ──────────────────────────────────────────────────────────────


def _side(name: str, temperature: float = 1.0) -> dict[str, Any]:
    return {"stockfish": name} if name == RUNG else {"net": name, "temperature": temperature}


def cells() -> list[dict[str, Any]]:
    """Wave 1 decides: our net against the three others. Wave 2: all four against one Stockfish. Wave 3: wave 1 again, each net's prior at its
    own best temperature."""
    others = (SMALL, LARGE, PUBLISHED)
    return [
        *({"label": f"{OURS}_{x}", "wave": 1, "a": _side(OURS), "b": _side(x)} for x in others),
        *({"label": f"{x}_{RUNG}", "wave": 2, "a": _side(x), "b": _side(RUNG)} for x in NETS),
        *({"label": f"{OURS}_{x}_own-temperature", "wave": 3, "a": _side(OURS, OWN_TEMPERATURE[OURS]), "b": _side(x, OWN_TEMPERATURE[x])}
          for x in others),
    ]


def start_record(inputs: Path) -> dict[str, str]:
    start = tm._json(inputs / "start.json")
    tm._need(set(start) == {"revision", "torch", "syzygy", "book", "stockfish"}, "start record")
    tm._need(len(start["revision"]) == 40 and len(set(start["syzygy"].split(":"))) == 2, "revision or tablebases")
    return start


def openings(start: dict[str, str], small: Sequence[int] | None) -> list[tuple[int, str, str]]:
    """(number, id, line) of the openings to play."""
    path = Path(start["book"])
    tm._need(tm._sha(path) == BOOK_SHA, "another book")
    first, count = OPENINGS
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()[first : first + (small[0] if small else count)]]
    return [(first + i, r["id"], r["line"]) for i, r in enumerate(rows)]


def opening_board(line: str) -> chess.Board:
    fen, moves = (x.strip() for x in line.split("|"))
    board = chess.Board(fen)
    for move in moves.split():
        board.push_uci(move)
    return board


def settings_of(cell: dict[str, Any], start: dict[str, str], small: Sequence[int] | None) -> dict[str, Any]:
    """All that decides the moves of a cell. Written by the player, demanded by the reader."""
    return {"cell": cell, "start": start, "small": list(small) if small else None, "searches": small[1] if small else SEARCHES, "c": C,
            "fpu": FPU, "first_opening": OPENINGS[0], "openings": small[0] if small else OPENINGS[1], "draw_rule": "threefold",
            "max_plies": MAX_PLIES, "nets": {s["net"]: NETS[s["net"]][1] for s in (cell["a"], cell["b"]) if "net" in s},
            "stockfish": [tm.SF_SHA, *tm._opponent(RUNG, start["syzygy"])] if "stockfish" in cell["b"] else None}


# ── Playing one cell ───────────────────────────────────────────────────────


def load_net(inputs: Path, name: str, device: str) -> Any:
    from chess_anti_engine.eval import foreign_nets as fn

    path = inputs / "nets" / NETS[name][0]
    tm._need(tm._sha(path) == NETS[name][1], f"{name}: another file")
    kind = {OURS: fn.OwnNet, PUBLISHED: fn.SmallAttentionNet}.get(name, fn.EarlyLc0Net)
    return kind(path, device)


def compare(net: Any, reference: dict[str, Any]) -> dict[str, Any]:
    """The net on this device beside another program's reading of the same file: priors of all legal moves, and values."""
    from chess_anti_engine.eval.foreign_nets import Position
    from chess_anti_engine.moves import index_to_move

    rows = reference["positions"]
    boards = [opening_board(f"{r['fen']} | {' '.join(r['moves'])}") for r in rows]
    positions = [Position.from_board(b) for b in boards]
    legals = [p.board.legal_move_indices() for p in positions]
    scores, values = net(positions, legals)
    prior = np.exp(scores - scores.max(1, keepdims=True))
    prior /= prior.sum(1, keepdims=True)
    worst, same = [], []
    for i, (r, board, legal) in enumerate(zip(rows, boards, legals, strict=True)):
        mine = {index_to_move(int(x), board).uci(): float(prior[i, j]) for j, x in enumerate(legal)}
        tm._need(set(mine) == set(r["prior"]), f"position {i}: other legal moves")
        worst.append(max(abs(p - r["prior"][m]) for m, p in mine.items()))
        same.append(r["prior"][max(mine, key=mine.__getitem__)] >= max(r["prior"].values()) - 2e-4)
    off = np.abs(values - np.array([r["value"] for r in rows]))
    return {"positions": len(rows), "prior": max(worst), "value": float(off.max()), "same_first_move": float(np.mean(same)),
            "said_by": reference["said_by"]}


def checked_net(inputs: Path, name: str, device: str) -> tuple[Any, dict[str, Any]]:
    net = load_net(inputs, name, device)
    reference = tm._json(inputs / "reference" / f"{name}.json")
    tm._need(reference["net"] == NETS[name][1], f"{name}: the reference is of another file")
    seen = compare(net, reference)
    tm._need(seen["prior"] <= AGREE and seen["value"] <= AGREE, f"{name}: does not read as its reference on {device}: {seen}")
    return net, seen


class Umpire:
    """The panels' end of a game, for both sides alike: rules (threefold, fifty moves), then the tablebases at six men or fewer. Inside
    the search the same tables give the value of a position that a capture or pawn move has just made."""

    def __init__(self, syzygy: str) -> None:
        from chess_anti_engine.tablebase import SyzygyProbe, open_strict_match_tablebase

        self.tables = open_strict_match_tablebase(syzygy, max_pieces=6)
        self.probe = SyzygyProbe(syzygy, max_pieces=6, rule50_aware=True, tablebase=self.tables, draw_rule="threefold", c_prober=True)

    def result(self, board: chess.Board) -> tuple[str, str] | None:
        """(result as in a PGN, why), or None while the game goes on."""
        from chess_anti_engine.tablebase import rule50_match_result
        from chess_anti_engine.utils.claimable_outcome import is_game_over_for_rule, result_for_rule

        if is_game_over_for_rule(board, "threefold"):
            return result_for_rule(board, "threefold"), "rules"
        found = rule50_match_result(board, self.tables, max_pieces=6, draw_rule="threefold")
        return None if found is None else (found, "tablebase")

    def exact(self, positions: Sequence[Any]) -> np.ndarray:
        rows = np.full((len(positions), 3), np.nan, np.float32)
        self.probe.apply([p.board for p in positions], rows)
        return np.where(np.isnan(rows[:, 0]), np.nan, np.array([1.0, 0.0, -1.0])[np.argmax(np.nan_to_num(rows), axis=1)])


def play_games(sides: Sequence[Any], book: Sequence[tuple[int, str, str]], umpire: Umpire) -> list[dict[str, Any]]:
    """Every opening with both colours. ``sides[0]`` and ``sides[1]`` take games to moves: side(boards, positions) -> (moves as
    search numbers, the side's own value of each position or None)."""
    from chess_anti_engine.eval.foreign_nets import Position
    from chess_anti_engine.moves import index_to_move

    games = []
    for number, name, line in book:
        for a_is_white in (True, False):
            board = opening_board(line)
            games.append({"opening": number, "id": name, "a_is_white": a_is_white, "moves": [], "values": [], "board": board,
                          "position": Position.from_board(board)})
    live = games
    while live:
        for g in live:
            g["end"] = umpire.result(g["board"]) or (("1/2-1/2", "length") if len(g["moves"]) >= MAX_PLIES else None)
        live = [g for g in live if g["end"] is None]
        for which, side in enumerate(sides):
            mine = [g for g in live if (g["board"].turn == g["a_is_white"]) == (which == 0)]
            if not mine:
                continue
            for g, move, value in zip(mine, *side([g["board"] for g in mine], [g["position"] for g in mine]), strict=True):
                g["next"] = (move, value)
        for g in live:
            move, value = g.pop("next")
            if move not in g["position"].board.legal_move_indices():  # index_to_move would put another move in its place
                raise RuntimeError(f"move number {move} is not legal in {g['board'].fen()}")
            uci = index_to_move(move, g["board"])
            g["moves"].append(uci.uci())
            g["values"].append(None if value is None else round(float(value), 4))
            g["board"].push(uci)
            g["position"] = g["position"].push(move)
    return [{**{k: g[k] for k in ("opening", "id", "a_is_white", "moves", "values")}, "result": g["end"][0], "why": g["end"][1]} for g in games]


def score_of(game: dict[str, Any]) -> float:
    """Points of side a."""
    white = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[game["result"]]
    return white if game["a_is_white"] else 1.0 - white


def play_cell(cell: dict[str, Any], inputs: Path, folder: Path, device: str, small: Sequence[int] | None) -> None:
    """One cell in this process, from the nets' check to the files. Nothing is written before the last game has ended."""
    import torch

    import chess_anti_engine
    from chess_anti_engine.encoding import rep_fix
    from chess_anti_engine.eval.serial_puct import Forest, Rules
    from chess_anti_engine.moves import move_to_index

    tm._need(Path(chess_anti_engine.__file__).resolve().parents[1] == Path(__file__).resolve().parents[1], "the package of another checkout")
    rep_fix.apply(True)  # before the first board
    torch.set_num_threads(1)
    if device != "cpu":
        torch.backends.cudnn.allow_tf32 = False  # full 32-bit convolutions: the numbers of the reference, not three digits of them
        torch.cuda.set_per_process_memory_fraction(CAP_MIB * 2**20 / torch.cuda.get_device_properties(0).total_memory)
    start = start_record(inputs)
    settings, book = settings_of(cell, start, small), openings(start, small)
    umpire, t0 = Umpire(start["syzygy"]), time.time()
    seen: dict[str, Any] = {}
    counts = {"evaluations": 0}

    def net_side(spec: dict[str, Any]) -> Any:
        net, seen[spec["net"]] = checked_net(inputs, spec["net"], device)
        rules = Rules(settings["searches"], C, FPU, spec["temperature"])

        def move(_boards: list[chess.Board], positions: list[Any]) -> tuple[list[int], np.ndarray]:
            forest = Forest(positions, net, rules, umpire.exact)
            counts["evaluations"] += forest.evaluations
            return forest.moves()

        return move

    def engine_side() -> Any:
        from concurrent.futures import ThreadPoolExecutor

        from scripts.bt4_node_odds_match import Lc0 as Engine  # any UCI engine: a cold search each move, as in the panels

        tm._need(tm._sha(Path(start["stockfish"])) == tm.SF_SHA, "another Stockfish")
        nodes, options = tm._opponent(RUNG, start["syzygy"])
        engines = [Engine([start["stockfish"]], [(k, v) for k, v in options], nodes) for _ in range(ENGINES)]
        pool = ThreadPoolExecutor(ENGINES)

        def one(engine: Any, boards: list[chess.Board]) -> list[int]:
            return [move_to_index(chess.Move.from_uci(engine.search(
                f"position fen {b.root().fen()} moves {' '.join(m.uci() for m in b.move_stack)}", nodes)[0]), b) for b in boards]

        def move(boards: list[chess.Board], _positions: list[Any]) -> tuple[list[int], list[None]]:
            parts = list(pool.map(one, engines, [boards[i::ENGINES] for i in range(ENGINES)]))
            return [parts[i % ENGINES][i // ENGINES] for i in range(len(boards))], [None] * len(boards)

        return move

    sides = [net_side(s) if "net" in s else engine_side() for s in (cell["a"], cell["b"])]
    ready = time.time()
    games = play_games(sides, book, umpire)
    folder.mkdir(parents=True)
    with (folder / "games.jsonl").open("x", encoding="utf-8") as f:
        f.writelines(json.dumps(g) + "\n" for g in games)
    report = {"settings": settings, "agreement": seen, "device": device, "torch": torch.__version__, **counts, "ready_s": round(ready - t0, 1),
              "play_s": round(time.time() - ready, 1), "score": float(np.mean([score_of(g) for g in games])),
              "peak_mib": round(torch.cuda.max_memory_reserved() / 2**20) if device != "cpu" else None}
    with (folder / "report.json").open("x", encoding="utf-8") as f:  # last: without it the cell is played again
        json.dump(report, f, indent=1)


def _ends_at_a_signal(clear: Callable[[], None]) -> None:
    """SIGTERM, SIGINT and SIGHUP: ``clear()``, then the end. Not by sys.exit: Python drops an exception that a handler raises inside a
    weakref callback, and the games would go on."""
    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)

    def end(signum: int, _frame: object) -> None:
        for s in signals:
            signal.signal(s, signal.SIG_IGN)
        try:
            clear()
        finally:
            os._exit(128 + signum)

    for s in signals:
        signal.signal(s, end)


def _end_with(parent: int, clear: Callable[[], None]) -> None:
    while os.getppid() == parent:
        time.sleep(1)
    try:
        clear()
    finally:
        os._exit(1)


def _child(cell: dict[str, Any], inputs: Path, out: Path, device: str, small: Sequence[int] | None, parent: int) -> None:
    """The process of one cell, with a log of its own. It ends with the process that started it, and its engines end with it."""
    log = os.open(out / "logs" / f"{cell['label']}.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    os.dup2(log, 1)
    os.dup2(log, 2)
    from scripts import bt4_node_odds_match as runner

    _ends_at_a_signal(runner._reap_children)
    threading.Thread(target=_end_with, args=(parent, runner._reap_children), daemon=True).start()
    try:
        play_cell(cell, inputs, out / "cells" / cell["label"], device, small)
    finally:
        runner._reap_children()


# ── Sealing and reading ────────────────────────────────────────────────────


def recount(game: dict[str, Any], line: str, umpire: Umpire) -> None:
    board = opening_board(line)
    for move in game["moves"]:
        tm._need(umpire.result(board) is None, f"opening {game['opening']}: goes on after its end")
        board.push_uci(move)
    end = umpire.result(board) or ("1/2-1/2", "length")
    tm._need((game["result"], game["why"]) == end and (end[1] != "length" or len(game["moves"]) == MAX_PLIES),
             f"opening {game['opening']}: another end")


def audit(cell: dict[str, Any], inputs: Path, out: Path, small: Sequence[int] | None, umpire: Umpire | None = None) -> dict[int, float]:
    """Side a's score of each opening of a sealed cell. With an umpire: plays every game through again, then seals the cell."""
    start, folder = start_record(inputs), out / "cells" / cell["label"]
    data = {n: tm._read(folder / n) for n in ("games.jsonl", "report.json")}
    hashes = {n: hashlib.sha256(x).hexdigest() for n, x in data.items()}
    marker = folder / "DONE"
    if umpire is None:
        tm._need(tm._json(marker) == hashes, f"{cell['label']}: evidence changed")
    report = json.loads(data["report.json"])
    tm._need(report["settings"] == json.loads(json.dumps(settings_of(cell, start, small))), f"{cell['label']}: other settings")
    tm._need(set(report["agreement"]) == {s["net"] for s in (cell["a"], cell["b"]) if "net" in s}, f"{cell['label']}: a net without its check")
    tm._need(small is not None or (report["device"] == "cuda" and report["torch"] == start["torch"]), f"{cell['label']}: device or PyTorch")
    games = {}
    for g in map(json.loads, data["games.jsonl"].splitlines()):
        tm._need((g["opening"], g["a_is_white"]) not in games, "a game twice")
        games[g["opening"], g["a_is_white"]] = g
    scores: dict[int, float] = {}
    for number, name, line in openings(start, small):
        for colour in (True, False):
            g = games.pop((number, colour))
            tm._need(g["id"] == name, f"{cell['label']} {number}: another opening")
            if umpire is not None:
                recount(g, line, umpire)
            scores[number] = scores.get(number, 0.0) + score_of(g) / 2
    tm._need(not games, "a game outside the plan")
    if umpire is not None:
        tm._seal(marker, hashes)
    return scores


def lead(scores: dict[int, float]) -> dict[str, Any]:
    """Elo of side a over side b. Openings are the independent unit."""
    x = np.array(list(scores.values()))
    p, n = float(x.mean()), len(x)
    if not 0 < p < 1 or n < 2:
        return {"score": p, "openings": n, "point": None}
    se = 400 / math.log(10) / (p * (1 - p)) * float(x.std(ddof=1)) / math.sqrt(n)
    point = 400 * math.log10(p / (1 - p))
    return {"score": p, "openings": n, "point": point, "se": se, "interval": [point - 1.96 * se, point + 1.96 * se]}


def games_word(small: dict[str, Any], large: dict[str, Any]) -> dict[str, Any]:
    """What our leads over the run's net at about our number of games and over its net at four times as many say about a game."""
    a, b = small["point"], large["point"]
    if a is None or b is None or a <= b:  # the older net as the stronger one: something is wrong, whatever the signs say
        return {"word": "UNREAD", "clear": False}
    if a <= 0:
        return {"word": "LESS FROM A GAME", "clear": small["interval"][1] < 0}
    if b > 0:
        return {"word": "FOUR TIMES AS MUCH FROM A GAME", "clear": large["interval"][0] > 0}

    def factor(x: float, y: float) -> float:
        """The run's games at our strength over ours: a straight line in the logarithm of games between its two nets."""
        share = 0.0 if x <= 0 else 1.0 if y >= 0 else x / (x - y)
        return GAMES[SMALL] / GAMES[OURS] * (GAMES[LARGE] / GAMES[SMALL]) ** share

    return {"word": "MORE FROM A GAME", "clear": small["interval"][0] > 0 and large["interval"][1] < 0, "factor": factor(a, b),
            "factor_at_the_intervals_ends": [factor(x, y) for x, y in zip(small["interval"], large["interval"], strict=True)]}


def published_word(ours: dict[str, Any]) -> str:
    if ours["point"] is None:
        return "UNREAD"
    theirs = -ours["point"]
    return "LEVEL AT EQUAL WORK" if theirs < PUBLISHED_ZONES[0] else "CARD USE" if theirs <= PUBLISHED_ZONES[1] else "MORE FROM A ROW"


def read(scores: dict[str, dict[int, float]]) -> dict[str, Any]:
    leads = {k: lead(x) for k, x in scores.items()}
    if any(f"{OURS}_{x}" not in leads for x in (SMALL, LARGE, PUBLISHED)):
        return {"word": "UNREAD", "clear": False, "why": "a cell of the first wave is missing", "leads": leads}

    def words(suffix: str) -> dict[str, Any]:
        s, b, p = (leads[f"{OURS}_{x}{suffix}"] for x in (SMALL, LARGE, PUBLISHED))
        return {**games_word(s, b), "published": published_word(p)}

    out: dict[str, Any] = {**words(""), "leads": leads}
    if all(f"{x}_{RUNG}" in leads for x in NETS):
        through = {}
        us = leads[f"{OURS}_{RUNG}"]
        for x in (SMALL, LARGE, PUBLISHED):
            them, direct = leads[f"{x}_{RUNG}"], leads[f"{OURS}_{x}"]
            if None in (us["point"], them["point"], direct["point"]):
                through[x] = None
                continue
            order = sorted(scores[f"{OURS}_{RUNG}"])
            u, v = (np.array([scores[f"{k}_{RUNG}"][i] for i in order]) for k in (OURS, x))
            slope = [400 / math.log(10) / (z.mean() * (1 - z.mean())) for z in (u, v)]
            se = float(np.std(slope[0] * u - slope[1] * v, ddof=1)) / math.sqrt(len(u))  # the same openings on both sides
            gap = us["point"] - them["point"]
            through[x] = {"lead_through_stockfish": gap, "interval": [gap - 1.96 * se, gap + 1.96 * se], "direct": direct["point"],
                          "agrees": abs(gap - direct["point"]) <= 1.96 * math.hypot(se, direct["se"])}
        out["through_stockfish"] = through
    if all(f"{OURS}_{x}_own-temperature" in leads for x in (SMALL, LARGE, PUBLISHED)):
        other = words("_own-temperature")
        out["at_own_temperature"] = {**other, "same_words": (other["word"], other["published"]) == (out["word"], out["published"])}
    return out


# ── The commands ───────────────────────────────────────────────────────────


def sealed(out: Path, cell: dict[str, Any]) -> bool:
    return (out / "cells" / cell["label"] / "DONE").exists()


def needs_revision(root: Path, revision: str) -> None:
    """The code that is about to play is the revision that its cells will name."""
    git = ("git", "--no-optional-locks", "-C", str(root))
    head, changes = (subprocess.run([*git, *x], capture_output=True, text=True, check=True).stdout.strip()
                     for x in (("rev-parse", "HEAD"), ("status", "--porcelain")))
    tm._need(head == revision, f"this code is {head}, the start record names {revision}")
    tm._need(not changes, f"this checkout has changes: {changes[:200]}")


def play_wave(inputs: Path, out: Path, wave: int, device: str, small: Sequence[int] | None) -> int:
    """Plays the open cells of a wave at once and seals those that end well. The number of cells that did not."""
    needs_revision(Path(__file__).resolve().parents[1], start_record(inputs)["revision"])
    todo = [c for c in cells() if c["wave"] == wave and not sealed(out, c)]
    for name in ("cells", "logs", "aside"):
        (out / name).mkdir(parents=True, exist_ok=True)
    for c in todo:
        left = out / "cells" / c["label"]
        if left.exists():  # a broken cell is played whole again
            left.rename(out / "aside" / f"{c['label']}.{len(list((out / 'aside').iterdir()))}")
    spawn = multiprocessing.get_context("spawn")
    running = [spawn.Process(target=_child, args=(c, inputs, out, device, small, os.getpid()), name=c["label"]) for c in todo]

    def stop() -> None:
        alive = [p for p in running if p.is_alive()]
        for p in alive:
            p.terminate()
        for p in alive:
            p.join(10)
            if p.is_alive():
                p.kill()

    _ends_at_a_signal(stop)
    for p in running:
        p.start()
    for p in running:
        p.join()
    failed, umpire = 0, Umpire(start_record(inputs)["syzygy"])
    for c, p in zip(todo, running, strict=True):
        if p.exitcode:
            failed += 1
            print(f"{c['label']}: failed, exit {p.exitcode}, see its log", flush=True)
            continue
        scores = audit(c, inputs, out, small, umpire)
        report = tm._json(out / "cells" / c["label"] / "report.json")
        print(f"{c['label']}: sealed, score {np.mean(list(scores.values())):.4f}, {report['ready_s']:.0f} + {report['play_s']:.0f} s, "
              f"{report['evaluations']} evaluations, {report['peak_mib']} MiB", flush=True)
    return failed


def compute(inputs: Path, out: Path, small: Sequence[int] | None) -> dict[str, Any]:
    plan = cells()
    done = {p.parent.name for p in (out / "cells").glob("*/DONE")}
    tm._need(done <= {c["label"] for c in plan}, "a sealed cell outside the plan")
    scores = {c["label"]: audit(c, inputs, out, small) for c in plan if c["label"] in done}
    return {**read(scores), "missing": [c["label"] for c in plan if c["label"] not in done], "small": list(small) if small else None,
            "played_at": start_record(inputs)["revision"]}


def main(args: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("next", "play", "decide", "check"))
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--wave", type=int, choices=(1, 2, 3))
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--small", type=int, nargs=2, metavar=("N", "K"), help="a rehearsal: N openings, K searches")
    a = ap.parse_args(args)
    if a.action == "next":
        print(next((c["wave"] for c in cells() if not sealed(a.out, c)), ""))
        return 0
    if a.action == "play":
        if a.wave is None:
            ap.error("play needs --wave")
        if a.device == "cpu" and not a.small:
            ap.error("the registered cells are played on the card; --device cpu is for --small")
        from chess_anti_engine.utils.gpu_gate import require_gpu_idle

        # Fixed searches: another job on the card changes the time and not the moves. The cap holds each process below its part of the need.
        require_gpu_idle("early_nets", device=a.device, shared_need_mib=NEED_MIB)
        return 1 if play_wave(a.inputs, a.out, a.wave, a.device, a.small) else 0
    data, target = json.loads(json.dumps(compute(a.inputs, a.out, a.small))), a.out / "decision.json"
    if a.action == "check":
        tm._need(tm._json(target) == data, "the decision file is not what the cells give")
        print(f"the decision file recounts: {data['word']}")
        return 0
    with target.open("x", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(json.dumps(data, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
