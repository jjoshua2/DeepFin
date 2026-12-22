"""The list of hard starts of a training line: positions right after Stockfish's better move at a mistake of the line's own play.

A line with the lever ``start_share`` (scripts/run_table.py) begins that share of a generation's games from such a list, through the
collect's own ``--start-lines`` (chess_anti_engine/simple_rl/start_lines.py). The list of generation g is made in two steps:

  find    Stockfish alone names the mistakes in the book games of generation g - 2. It runs on processes of its own beside the
          line's collect of g - 1, so that the line pays for it on its own clock and no other line is slowed (``Lists.beside``).
  vet     The net that will play generation g rates the position after the better move. A mistake is kept when the net still puts
          that move at least VET below Stockfish. The first ones that pass, in the seeded order of the games, are the list
          (``Lists.make``, before the collect of g).

What a mistake is, and every number below, is run HS's (docs/experiments/2026-12-22-hard-starts-replay.md), whose result this lever
stands on. They are constants: a table changes only the share, how many games are searched and on how many processes. One thing
is not HS's: its lists took half of their games from g - 1 and half from g - 2, and a line's lists take all of them from g - 2.

Too few that pass: further games of the same generation are searched before the collect, TOP_UP at a time, until all of them were
read. A list that is still short is refused (``ValueError``), which ends the line. A line never plays a smaller share in silence.
So a line that learns to rate such moves rightly searches more and more games, and may end for want of mistakes: read the shares
that passed in its records before calling such an end a fault.
A generation without a search beside the one before it (a line's first, or a search that failed) is searched before the collect.
These searches lie between the job's GPU check and its collect. A foreign program that takes the card's memory in those minutes makes
the collect fail, and that counts as a failed job, not as a refusal at the check.

Everything lies in the generation's folder ``starts/`` and is sealed by its receipt: every score that Stockfish gave
(``next.jsonl`` for the next generation, ``searched.jsonl`` for games searched before the collect), every value of the net
(``vet.jsonl``), the list and its record. ``Lists.audit`` makes the choice again from them.

The same list whatever the number of processes and however often a job was started again: one search thread, fixed nodes, a hash
that is cleared before every game. No torch in this module's import or in the finder's processes, which hold no GPU device and
end with the process that started them, also when that one is killed.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.tied_prepare import STARTS_FOLDER as FOLDER

# Run HS's numbers. Values are expected scores from 0 to 1 of the side to move.
SCAN_NODES, SCAN_LOSS = 2_000, 0.08     # every position after the opening; a move that seems to lose this much is looked at again
CHECK_NODES, LOSS = 20_000, 0.10        # there, a move that loses this much is a mistake
GAP = 8                                 # two mistakes of one game lie at least so many plies apart
MEN = 7                                 # no position with fewer men: the tablebases know those
VET = 0.10                              # the net rates the better move at least this much below Stockfish
CP = 0.00368208                         # expected score = 1 / (1 + exp(-CP * centipawns))
HASH_MB, ORDER_SEED = 16, 20261222

TOP_UP = 240                            # games of one more search when the list is short
FAILED_MAX = 0.01                       # share of the games that Stockfish may fail on, twice each, before the search counts as failed
SEARCH_LIMIT_S = 1800.0                 # a search that takes longer hangs
NICE = 15
VET_THREADS, VET_CHUNK = 6, 256
SAMPLE_GAMES, SAMPLE_VALUES, VALUES_AGREE = 3, 64, 1e-3  # what a full audit searches and rates again; two builds of torch differ this little

LIST, RECORD, VETTED = "list.jsonl", "list.json", "vet.jsonl"
NEXT, NEXT_RECORD, SEARCHED = "next.jsonl", "next.json", "searched.jsonl"
TEMPLATE = "{run_dir}/gen_{generation}/" + f"{FOLDER}/{LIST}"  # the collect's --start-lines

Look = Callable[[Any, int, int], tuple[int, str]]  # (board, ply, nodes) -> (centipawns of the side to move, Stockfish's move)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_of(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def text_of(rows: Sequence[dict[str, Any]]) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def score(cp: int) -> float:
    return 1 / (1 + math.exp(-CP * cp))


# ── Mistakes ───────────────────────────────────────────────────────────────


def _unplayable(board: Any) -> bool:
    """The collect refuses a game that begins here (selfplay/opening.py ``_fen_reject_reason``, whose import would load torch)."""
    return not board.is_valid() or board.is_game_over(claim_draw=True) or board.legal_moves.count() < 2


def mistakes(task: dict[str, Any], look: Look) -> dict[str, Any]:
    """The mistakes of one game by HS's rule, with every score that was read. ``task``: one of ``Lists.tasks``."""
    import chess

    root, _, played = task["line"].partition(" | ")
    moves, board, boards = played.split(), chess.Board(root), []
    for u in moves:
        boards.append(board.copy())
        board.push_uci(u)
    plies = [x for x in range(int(task["start_ply"]), len(moves)) if chess.popcount(boards[x].occupied) >= MEN]
    scan = {x: look(boards[x], x, SCAN_NODES) for x in plies}
    checked: dict[int, tuple[int, str]] = {}
    picks: list[dict[str, Any]] = []

    def check(x: int) -> tuple[float, str]:
        if x not in checked:
            checked[x] = look(boards[x], x, CHECK_NODES)
        return score(checked[x][0]), checked[x][1]

    def pick(x: int) -> dict[str, Any] | None:
        value, best = check(x)
        loss = value - (1 - check(x + 1)[0])
        if best == moves[x] or loss < LOSS:
            return None
        after = boards[x].copy()
        after.push_uci(best)
        men = chess.popcount(after.occupied)
        if men < MEN or _unplayable(after):
            return None
        return {"id": f"m{task['gen']}-{task['gi']}-{x}", "kind": "mistake", "line": f"{root} | {' '.join([*moves[:x], best])}",
                "gen": task["gen"], "gi": task["gi"], "game_id": task["game_id"], "ply": x, "plies": len(moves), "played": moves[x],
                "better": best, "sf": round(value, 4), "loss": round(loss, 4), "men": men}

    for x in plies:
        if x + 1 in scan and score(scan[x][0]) - (1 - score(scan[x + 1][0])) >= SCAN_LOSS \
                and all(abs(x - p["ply"]) >= GAP for p in picks) and (p := pick(x)):
            picks.append(p)
    return {"gen": task["gen"], "gi": task["gi"], "plies": len(plies), "picks": picks, "scan": [list(scan[x]) for x in plies],
            "check": {str(x): list(v) for x, v in checked.items()}, "first": plies[0] if plies else None}


def banked(row: dict[str, Any]) -> Look:
    """The scores of a searched game, in place of the engine."""
    def look(_board: Any, ply: int, nodes: int) -> tuple[int, str]:
        try:
            cp, move = row["scan"][ply - row["first"]] if nodes == SCAN_NODES else row["check"][str(ply)]
        except LookupError as exc:
            raise ValueError(f"game {row['gi']} of generation {row['gen']}: no score of ply {ply} at {nodes} nodes") from exc
        return cp, move

    return look


class Engine:
    """Stockfish on one thread, as HS asked it. It keeps its hash within a game and clears it before the next one, so what it says of
    a game does not depend on the games before."""

    def __init__(self, path: str, syzygy: str) -> None:
        import chess.engine

        from chess_anti_engine.stockfish.uci import _child_reap_guard

        # SimpleEngine starts it from its own thread, which lives until ``close``: the guard follows that thread.
        self.engine = chess.engine.SimpleEngine.popen_uci(path, preexec_fn=functools.partial(_child_reap_guard, os.getpid()))
        self.engine.configure({"Threads": 1, "Hash": HASH_MB, "SyzygyPath": syzygy})
        self.limit, self.failure = chess.engine.Limit, chess.engine.EngineError

    def close(self) -> None:
        self.engine.close()

    def search(self, task: dict[str, Any]) -> dict[str, Any]:
        game = object()

        def look(board: Any, ply: int, nodes: int) -> tuple[int, str]:
            r = self.engine.analyse(board, self.limit(nodes=nodes), game=game)
            value, line = r.get("score"), r.get("pv")
            if value is None or not line:
                raise self.failure(f"ply {ply}: no score or no move at {nodes} nodes")
            return max(-2000, min(2000, value.relative.score(mate_score=100000))), line[0].uci()

        return mistakes(task, look)


def find(tasks: Sequence[dict[str, Any]], engine: str, syzygy: str) -> Iterator[dict[str, Any]]:
    """Every game's mistakes, in order. An engine that dies is started again, and a game on which it dies twice is left out and says so."""
    import chess.engine

    sf = Engine(engine, syzygy)
    try:
        for task in tasks:
            row: dict[str, Any] = {}
            for _ in range(2):
                try:
                    row = sf.search(task)
                    break
                except chess.engine.EngineError as exc:
                    row = {"gen": task["gen"], "gi": task["gi"], "plies": 0, "picks": [], "failed": f"{type(exc).__name__}: {exc}"}
                    sf.close()
                    sf = Engine(engine, syzygy)
            yield row
    finally:
        sf.close()


# ── The finder's processes ─────────────────────────────────────────────────


def _begin(guard: Callable[[int], None], parent: int) -> None:
    """In a finder process before it runs: behind everything else for the CPU, and it dies with the process that started it.
    ``guard``: imported before the fork, since an import here could wait for a lock of a thread that is not there."""
    os.nice(NICE)
    guard(parent)


class Search:
    """The finder on ``procs`` processes over some games. Leaving the block ends every process that still runs.

    Each one is started from the main thread, because the guard that ends it follows the thread that started it, and with no open file
    of this process but its own two and the log: a process that holds the GPU device passes it to none of them. ``of`` stands on the
    command line, so that a resume that looks for processes of its run finds one."""

    def __init__(self, tasks: Sequence[dict[str, Any]], engine: str, syzygy: str, procs: int, of: Path) -> None:
        self.tasks, self.procs = list(tasks), min(procs, max(1, len(tasks)))
        self.argv = [sys.executable, "-IBu", str(Path(__file__).resolve()), "find", "--engine", engine, "--syzygy", syzygy, "--of", str(of)]
        self.running: list[tuple[subprocess.Popen[bytes], IO[str], IO[str]]] = []
        self.began = 0.0

    def __enter__(self) -> Search:
        from chess_anti_engine.stockfish.uci import _child_reap_guard

        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("the finder's processes must be started from the main thread")
        self.began = time.monotonic()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        try:
            for w in range(self.procs):
                work, out = (tempfile.TemporaryFile("w+") for _ in range(2))  # noqa: SIM115 - closed in __exit__
                work.write(text_of(self.tasks[w::self.procs]))
                work.seek(0)
                child = subprocess.Popen(self.argv, stdin=work, stdout=out, env=env,
                                         preexec_fn=functools.partial(_begin, _child_reap_guard, os.getpid()))  # noqa: PLW1509
                self.running.append((child, work, out))
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        for child, work, out in self.running:
            if child.poll() is None:
                child.kill()
            child.wait()
            work.close()
            out.close()
        self.running = []

    def rows(self) -> list[dict[str, Any]]:
        """Every game's row in the order of the tasks. Raises RuntimeError when a process failed or hung, or too many games did."""
        found: list[list[dict[str, Any]]] = []
        for w, (child, _, out) in enumerate(self.running):
            try:
                code = child.wait(max(0.0, self.began + SEARCH_LIMIT_S - time.monotonic()))
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"finder process {w} did not end within {SEARCH_LIMIT_S:.0f} s") from exc
            if code != 0:
                raise RuntimeError(f"finder process {w} ended with {code}")
            out.seek(0)
            found.append([json.loads(x) for x in out.read().splitlines()])
        rows = [found[i % self.procs][i // self.procs] for i in range(len(self.tasks)) if i // self.procs < len(found[i % self.procs])]
        if [(r["gen"], r["gi"]) for r in rows] != [(t["gen"], t["gi"]) for t in self.tasks]:
            raise RuntimeError(f"the finder read {len(rows)} of {len(self.tasks)} games")
        failed = [r["failed"] for r in rows if "failed" in r]
        if len(failed) > FAILED_MAX * len(rows):
            raise RuntimeError(f"Stockfish failed twice on {len(failed)} of {len(rows)} games: {failed[0]}")
        return rows


# ── The net's word ─────────────────────────────────────────────────────────


def raw_values(net: Path) -> Callable[[list[str]], list[float]]:
    """The raw value (expected score) that the net at ``net`` gives the side that made each line's last move, on the CPU, with the
    line's real history, encoded as self-play encodes it. Loads torch."""
    import torch

    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    arch = torch.load(net, map_location="cpu", weights_only=True, mmap=True)["arch"]
    model = load_model_from_checkpoint(net, device="cpu")  # it also sets the encoders' repetition planes to the net's own

    def rate(lines: list[str]) -> list[float]:
        import chess

        from chess_anti_engine.encoding._lc0_ext import CBoard
        from chess_anti_engine.encoding.cboard_encode import encode_cboard
        from chess_anti_engine.simple_rl.learn import _forward

        boards = []
        for line in lines:
            root, _, moves = line.partition(" | ")
            board = chess.Board(root)
            for u in moves.split():
                board.push_uci(u)
            boards.append(np.asarray(encode_cboard(CBoard.from_board(board), input_history_encoding=arch["input_history_encoding"],
                                                   input_extra_features=arch["input_extra_features"]), dtype=np.float32))
        w = _forward(model, np.stack(boards), "cpu")[1].astype(np.float64)
        p = np.exp(w - w.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return ((1 - (p[:, 0] - p[:, 2])) / 2).tolist()

    return rate


@contextlib.contextmanager
def _threads(n: int) -> Generator[None, None, None]:
    """``n`` CPU threads for torch, and the number from before afterwards."""
    import torch

    before = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def choose(picks: Sequence[dict[str, Any]], wanted: int, used: set[str], raw: dict[str, float],
           rate: Callable[[list[str]], list[float]]) -> tuple[list[dict[str, Any]], int]:
    """(the first ``wanted`` mistakes, in order, that the net still rates too low; how many it was asked for). ``used``: the lines of
    the line's earlier lists, which no list repeats. ``raw`` holds the net's values by id, and takes the ones that are read here."""
    seen, fresh = set(used), []
    for p in picks:
        if p["line"] not in seen:
            seen.add(p["line"])
            fresh.append(p)
    out: list[dict[str, Any]] = []
    for at in range(0, len(fresh), VET_CHUNK):
        chunk = fresh[at:at + VET_CHUNK]
        ask = [p for p in chunk if p["id"] not in raw]
        if ask:
            raw.update({p["id"]: round(float(v), 5) for p, v in zip(ask, rate([p["line"] for p in ask]), strict=True)})
        for k, p in enumerate(chunk, 1):
            if p["sf"] - raw[p["id"]] >= VET:
                out.append({**p, "raw": raw[p["id"]]})
                if len(out) == wanted:
                    return out, at + k
    return out, len(fresh)


# ── The lists of a line ────────────────────────────────────────────────────


@dataclass(frozen=True)
class Lists:
    """The lists of one line, in its loop folder. ``book``: the opening book's file. ``games``: how many games one search reads first."""

    loop: Path
    book: Path
    engine: str
    engine_sha256: str
    syzygy: str
    wanted: int
    games: int
    procs: int

    def folder(self, g: int) -> Path:
        return self.loop / f"gen_{g:04d}" / FOLDER

    def tasks(self, source: int) -> list[dict[str, Any]]:
        """The book games of generation ``source`` in the seeded order in which they are searched, each as one line of moves.
        Games that began from a list are left out: HS's lists came from ordinary games."""
        from chess_anti_engine.simple_rl.openings import load_lines
        from chess_anti_engine.simple_rl.start_lines import source_of

        lines = {r["id"]: r["line"] for r in load_lines(self.book)}
        games = rows_of(self.loop / f"gen_{source:04d}" / "collect" / "games.jsonl")
        order = np.random.default_rng([source, ORDER_SEED]).permutation(len(games)).tolist()
        return [{"gen": source, "gi": i, "game_id": games[i]["game_id"], "start_ply": games[i]["start_ply"],
                 "line": " ".join([lines[games[i]["opening_id"]], *games[i]["uci"]])} for i in order if source_of(games[i]) == "book"]

    def _found(self, tasks: Sequence[dict[str, Any]], of: Path) -> list[dict[str, Any]]:
        with Search(tasks, self.engine, self.syzygy, self.procs, of) as search:
            return search.rows()

    def _found_before(self, tasks: Sequence[dict[str, Any]], g: int) -> list[dict[str, Any]]:
        """A search before the collect of ``g``, made once more when it fails. After a second failure ValueError, which ends this line
        alone, as too few starts do: a job that crashes twice for the same cause would end the whole run, the control included."""
        try:
            return self._found(tasks, self.folder(g))
        except RuntimeError as exc:
            print(f"hard starts: the search before generation {g} failed and is made once more: {exc}", flush=True)
        try:
            return self._found(tasks, self.folder(g))
        except RuntimeError as exc:
            raise ValueError(f"the search for hard starts before generation {g} failed twice: {exc}") from exc

    def _own_engine(self) -> None:
        if sha(Path(self.engine)) != self.engine_sha256:
            raise ValueError("the finder's Stockfish is not the registered binary")

    @contextlib.contextmanager
    def beside(self, g: int) -> Generator[None, None, None]:
        """While generation ``g`` is collected and trained: search the games of ``g - 1`` for the list of ``g + 1``. Waits for the
        search at the end. One that failed leaves nothing, and the next job searches before its collect."""
        self._own_engine()
        with Search(self.tasks(g - 1)[:self.games], self.engine, self.syzygy, self.procs, self.folder(g)) as search:
            yield
            t0 = time.monotonic()
            try:
                rows = search.rows()
            except RuntimeError as exc:
                print(f"hard starts: the search beside generation {g} failed, the next job searches before its collect: {exc}", flush=True)
                return
            now = time.monotonic()
            self._write(g, NEXT, text_of(rows))
            self._write(g, NEXT_RECORD, json.dumps({"for": g + 1, "source": g - 1, "sha256": sha(self.folder(g) / NEXT), "games": len(rows),
                                                    "processes": search.procs, "seconds": round(now - search.began, 1), "waited_s": round(now - t0, 1)},
                                                   sort_keys=True) + "\n")

    def _write(self, g: int, name: str, text: str) -> None:
        """A whole file or none: a job that was cut short is moved aside with its folder."""
        path = self.folder(g) / name
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_name(name + ".tmp")
        tmp.write_text(text)
        tmp.replace(path)

    def _beforehand(self, g: int) -> list[dict[str, Any]]:
        """What was searched beside generation ``g - 1`` for the list of ``g``."""
        path = self.folder(g - 1) / NEXT_RECORD
        if not path.exists():
            return []
        said, rows = json.loads(path.read_text()), path.with_name(NEXT)
        if (said["for"], said["source"], said["sha256"]) != (g, g - 2, sha(rows)):
            raise ValueError(f"{path}: not the search for the list of generation {g}")
        return rows_of(rows)

    def used(self, g: int) -> set[str]:
        """The lines from which this line's generations before ``g`` began games."""
        from chess_anti_engine.simple_rl.start_lines import used_lines

        return {line for h in range(1, g) for line in used_lines(self.loop / f"gen_{h:04d}" / "collect").values()}

    def make(self, g: int, rate: Callable[[Path], Callable[[list[str]], list[float]]] = raw_values) -> dict[str, Any]:
        """Write the list that generation ``g`` plays, and its record. Raises ValueError when too few mistakes pass, or when a search
        that the list needs failed twice."""
        began, net = time.monotonic(), self.loop / f"gen_{g - 1:04d}" / "train" / "model_avg.pt"
        self._own_engine()
        tasks, used, raw = self.tasks(g - 2), self.used(g), {}
        rows, before = self._beforehand(g), []
        with _threads(VET_THREADS):
            asked = rate(net)
            while True:
                chosen, read = choose([p for r in (*rows, *before) for p in r["picks"]], self.wanted, used, raw, asked)
                done = len(rows) + len(before)
                if len(chosen) == self.wanted or done == len(tasks):
                    break
                before += self._found_before(tasks[done:done + self._step(done)], g)
        passed = len(chosen)
        record = {"generation": g, "source": g - 2, "wanted": self.wanted, "taken": passed, "games_beside": len(rows), "games_before": len(before),
                  "games_there": len(tasks), "failed_games": sum("failed" in r for r in (*rows, *before)),
                  "mistakes": sum(len(r["picks"]) for r in (*rows, *before)), "read_by_the_net": read, "net_sha256": sha(net),
                  "engine_sha256": self.engine_sha256, "by_phase": [sum(phase(p["men"]) == k for p in chosen) for k in range(3)],
                  "mean_loss": round(float(np.mean([p["loss"] for p in chosen])), 4) if chosen else None,
                  "seconds": round(time.monotonic() - began, 1)}
        if before:
            self._write(g, SEARCHED, text_of(before))
        self._write(g, VETTED, text_of([{"id": k, "raw": v} for k, v in raw.items()]))
        if passed < self.wanted:
            raise ValueError(f"too few hard starts: {passed} of {self.wanted} in all {len(tasks)} book games of generation {g - 2}")
        self._write(g, LIST, text_of(chosen))
        self._write(g, RECORD, json.dumps({**record, "sha256": sha(self.folder(g) / LIST)}, sort_keys=True) + "\n")
        return record

    def _step(self, done: int) -> int:
        """How many games the next search reads after ``done``."""
        return TOP_UP if done else self.games

    def audit(self, g: int, *, full: bool = False) -> dict[str, Any]:
        """The list's record, after the choice was made again from the sealed searches and the net's sealed values: the games in their
        order and no more than needed, each start a mistake of its game by HS's rule, and the list byte for byte.

        ``full`` (offline): every mistake is found again from the sealed scores, SAMPLE_GAMES games are searched again by the engine,
        and SAMPLE_VALUES values are read again from the net."""
        folder = self.folder(g)
        record = json.loads((folder / RECORD).read_text())
        rows, before = self._beforehand(g), rows_of(folder / SEARCHED) if (folder / SEARCHED).exists() else []
        searched, tasks = [*rows, *before], self.tasks(g - 2)
        by_game = {(t["gen"], t["gi"]): t for t in tasks}
        raw = {r["id"]: r["raw"] for r in rows_of(folder / VETTED)}

        def need(ok: bool, what: str) -> None:
            if not ok:
                raise ValueError(f"hard starts of generation {g}: {what}")

        def unread(_lines: list[str]) -> list[float]:
            raise ValueError(f"hard starts of generation {g}: a value of the net is missing")

        need([(r["gen"], r["gi"]) for r in searched] == [(t["gen"], t["gi"]) for t in tasks[:len(searched)]], "the games searched")
        done = len(rows)
        while done < len(searched):  # each search before the collect: one that the list needed, of the games that came next
            short, _ = choose([p for r in searched[:done] for p in r["picks"]], self.wanted, self.used(g), raw, unread)
            need(len(short) < self.wanted, "more games were searched than the list needed")
            done += min(self._step(done), len(tasks) - done)
        need(done == len(searched), "the number of games searched")
        chosen, read = choose([p for r in searched for p in r["picks"]], self.wanted, self.used(g), raw, unread)
        need(len(chosen) == self.wanted and text_of(chosen) == (folder / LIST).read_text(), "the list is not the choice")
        found = {(r["gen"], r["gi"]): r for r in searched}
        for p in chosen:
            task, row = by_game[(p["gen"], p["gi"])], found[(p["gen"], p["gi"])]
            root, _, moves = task["line"].partition(" | ")
            here, after = (score(banked(row)(None, x, CHECK_NODES)[0]) for x in (p["ply"], p["ply"] + 1))
            need(p["line"] == f"{root} | {' '.join([*moves.split()[:p['ply']], p['better']])}" and p["ply"] >= task["start_ply"]
                 and p["better"] != p["played"] == moves.split()[p["ply"]] and here - (1 - after) >= LOSS and p["sf"] - p["raw"] >= VET,
                 f"start {p['id']} is no mistake of its game")
        said = {"generation": g, "source": g - 2, "wanted": self.wanted, "taken": len(chosen), "games_beside": len(rows), "games_before": len(before),
                "games_there": len(tasks), "read_by_the_net": read, "engine_sha256": self.engine_sha256, "sha256": sha(folder / LIST),
                "net_sha256": sha(self.loop / f"gen_{g - 1:04d}" / "train" / "model_avg.pt")}
        need({k: record[k] for k in said} == said, f"its record says otherwise: {record}")
        if full:
            self._again(g, searched, by_game, raw, need)
        return record

    def _again(self, g: int, searched: list[dict[str, Any]], by_game: dict[tuple[int, int], dict[str, Any]], raw: dict[str, float],
               need: Callable[[bool, str], None]) -> None:
        for r in searched:
            need("failed" in r or mistakes(by_game[(r["gen"], r["gi"])], banked(r)) == r, f"the mistakes of game {r['gi']}")
        self._own_engine()
        rng = np.random.default_rng([g, ORDER_SEED, 1])
        some = [searched[i] for i in rng.choice(len(searched), min(SAMPLE_GAMES, len(searched)), replace=False).tolist()]
        for r, now in zip(some, find([by_game[(r["gen"], r["gi"])] for r in some], self.engine, self.syzygy), strict=True):
            need("failed" in r or now == r, f"Stockfish reads game {r['gi']} otherwise now")
        lines = {p["id"]: p["line"] for r in searched for p in r["picks"]}
        names = sorted(raw)
        names = [names[i] for i in rng.choice(len(names), min(SAMPLE_VALUES, len(names)), replace=False).tolist()]
        values = raw_values(self.loop / f"gen_{g - 1:04d}" / "train" / "model_avg.pt")([lines[k] for k in names])
        need(all(abs(raw[k] - v) <= VALUES_AGREE for k, v in zip(names, values, strict=True)), "the net's values")


def phase(men: int) -> int:
    """HS's three phases of the game by the men on the board."""
    return 0 if men >= 23 else 1 if men >= 13 else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="one finder process: games on standard input, their mistakes on standard output")
    parser.add_argument("step", choices=("find",))
    parser.add_argument("--engine", required=True)
    parser.add_argument("--syzygy", required=True)
    parser.add_argument("--of", required=True, help="the folder that the search is for; only named")
    a = parser.parse_args()
    for row in find([json.loads(x) for x in sys.stdin.read().splitlines()], a.engine, a.syzygy):
        print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
