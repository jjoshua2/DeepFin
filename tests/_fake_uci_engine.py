#!/usr/bin/env python3
"""A scripted UCI "engine" for driving ``scripts/match_vs_uci.py`` on CPU.

It plays the lexicographically first (or last) legal move, so every game is a
pure function of the opening and the two engines' modes. Faults are injected
by the ``go`` count (1-based, counted across the whole process, warmups
included):

    --mode first|last|hash|greedy  move choice (see ``choose``)
    --seed S                   salt for the hash choice
    --illegal-at N             answer the Nth go with an illegal bestmove
    --null-at N                answer the Nth go with ``bestmove 0000``
    --crash-at N               exit(3) on the Nth go without answering
    --hang-at N                never answer the Nth go (until ``stop``/quit)
    --sleep-at N:SECONDS       sleep before answering the Nth go
    --slow-root TEXT:SECONDS   sleep before every answer in games whose root FEN contains TEXT
                               (repeatable); independent of which process plays the game
    --fault-root TEXT:KIND     crash or hang on the third go of a game whose root FEN contains
                               TEXT; with --fault-once-file only while that file is absent
    --score-cp CP              report this side-to-move score on every move
    --info-string TEXT         send ``info string TEXT <go number>`` before bestmove
    --device cpu               accepted and ignored (keeps the GPU gate quiet)

The environment's FAKE_UCI_GATES orders games played at the same time, without
changing the command a game log records. It is a JSON object of two maps by a
piece of the root FEN, both applied at the first go of a game: ``mark``, a file
to create; ``hold``, ``[file, seconds]``: wait until that file is there and that
old. A hold gives up after two minutes and the engine exits.

``go infinite`` (python-chess analysis, i.e. ``--enforce-nodes``) reports
``info nodes`` in steps of ``--nodes-step`` every 2 ms until ``stop``, then
keeps searching ``--stop-lag-nodes`` more nodes before ``bestmove`` -- the
"one chunk after stop" a chunked neural search takes -- and reports them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import chess


def pass_gates(gates: dict[str, dict[str, Any]], root_fen: str) -> None:
    """Mark that a game with this root has begun, then wait for what holds it."""
    for text, path in gates.get("mark", {}).items():
        if text in root_fen and not os.path.exists(path):
            Path(path).touch()
    for text, (path, seconds) in gates.get("hold", {}).items():
        if text in root_fen:
            end = time.monotonic() + 120
            while not os.path.exists(path) or time.time() < os.stat(path).st_mtime + seconds:
                if time.monotonic() >= end:
                    sys.exit(4)
                time.sleep(0.01)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("first", "last", "hash", "greedy"), default="first")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="fake")
    p.add_argument("--illegal-at", type=int, default=0)
    p.add_argument("--null-at", type=int, default=0)
    p.add_argument("--crash-at", type=int, default=0)
    p.add_argument("--hang-at", type=int, default=0)
    p.add_argument("--sleep-at", default="")
    p.add_argument("--slow-root", action="append", default=[])
    p.add_argument("--fault-root", default="")
    p.add_argument("--fault-once-file", default="")
    p.add_argument("--slow-ready", type=float, default=0.0,
                   help="sleep this long before the process's FIRST readyok (a model load)")
    p.add_argument("--slow-uciok", type=float, default=0.0,
                   help="sleep this long before answering uci (a slow handshake)")
    p.add_argument("--newgame-ready-delay", type=float, default=0.0,
                   help="sleep this long before the readyok that answers the isready "
                        "after a ucinewgame (a slow per-game reset)")
    p.add_argument("--hang-once-file", default="",
                   help="with --hang-at: hang only if this file is absent, creating it "
                        "(the hang happens once across restarts)")
    p.add_argument("--score-cp", type=int, default=None)
    p.add_argument("--info-string", default="",
                   help="send this, with the go's number, as an info string before bestmove")
    p.add_argument("--nodes-step", type=int, default=100)
    p.add_argument("--stop-lag-nodes", type=int, default=0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    sleep_at, sleep_s = (0, 0.0)
    if args.sleep_at:
        n, s = args.sleep_at.split(":")
        sleep_at, sleep_s = int(n), float(s)
    slow_roots = [(text, float(s)) for text, s in (x.rsplit(":", 1) for x in args.slow_root)]
    gates = json.loads(os.environ.get("FAKE_UCI_GATES", "{}"))
    fault_text, _, fault_kind = args.fault_root.rpartition(":")
    root_fen = chess.STARTING_FEN
    game_go_count = 0

    out_lock = threading.Lock()

    def send(line: str) -> None:
        with out_lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    board = chess.Board()
    go_count = 0
    ready_once = False
    after_newgame = False
    stop_event = threading.Event()
    worker: threading.Thread | None = None

    def choose() -> str:
        moves = sorted(m.uci() for m in board.legal_moves)
        if not moves:
            return "0000"
        if args.mode == "first":
            return moves[0]
        if args.mode == "last":
            return moves[-1]
        # "hash": a fixed pseudo-random choice per (position, seed), so games
        # vary with the opening but replay identically; "greedy" first takes a
        # mate in one, then the most valuable capture, else the hash choice.
        if args.mode == "greedy":
            for uci in moves:
                trial = board.copy(stack=False)
                trial.push_uci(uci)
                if trial.is_checkmate():
                    return uci
            captures = [
                (board.piece_type_at(chess.Move.from_uci(u).to_square) or 0, u)
                for u in moves if board.is_capture(chess.Move.from_uci(u))
            ]
            if captures:
                return max(captures)[1]
        digest = hashlib.sha256(f"{args.seed}|{board.epd()}".encode()).digest()
        return moves[int.from_bytes(digest[:4], "big") % len(moves)]

    def finish(move: str, nodes: int) -> None:
        score = "" if args.score_cp is None else f" score cp {args.score_cp}"
        send(f"info depth 1 nodes {nodes}{score} pv {move}" if move != "0000" else f"info nodes {nodes}")
        if args.info_string:
            send(f"info string {args.info_string} {go_count}")
        send(f"bestmove {move}")

    def run_infinite(pv_move: str, move: str) -> None:
        # The PV is always a legal move; only the final bestmove carries a fault.
        nodes = 0
        while not stop_event.is_set():
            nodes += args.nodes_step
            send(f"info nodes {nodes} pv {pv_move}")
            time.sleep(0.002)
        finish(move, nodes + args.stop_lag_nodes)

    for raw in sys.stdin:
        line = raw.strip()
        if line == "uci":
            if args.slow_uciok:
                time.sleep(args.slow_uciok)
            send(f"id name {args.name}")
            send("option name Hash type spin default 16 min 1 max 1024")
            send("option name SyzygyPath type string default <empty>")
            send("uciok")
        elif line == "isready":
            if args.slow_ready and not ready_once:
                time.sleep(args.slow_ready)
            if after_newgame and args.newgame_ready_delay:
                time.sleep(args.newgame_ready_delay)
            ready_once = True
            after_newgame = False
            send("readyok")
        elif line == "ucinewgame":
            board = chess.Board()
            game_go_count = 0
            after_newgame = True
        elif line.startswith("position"):
            tokens = line.split()
            if tokens[1] == "startpos":
                board = chess.Board()
                rest = tokens[2:]
            else:
                fen_end = tokens.index("moves") if "moves" in tokens else len(tokens)
                board = chess.Board(" ".join(tokens[2:fen_end]))
                rest = tokens[fen_end:]
            root_fen = board.fen()
            if rest and rest[0] == "moves":
                for tok in rest[1:]:
                    board.push_uci(tok)
        elif line.startswith("go"):
            go_count += 1
            game_go_count += 1
            if game_go_count == 1:
                pass_gates(gates, root_fen)
            for text, seconds in slow_roots:
                if text in root_fen:
                    time.sleep(seconds)
            if fault_kind and fault_text in root_fen and game_go_count == 3:
                once = Path(args.fault_once_file) if args.fault_once_file else None
                if once is None or not once.exists():
                    if once is not None:
                        once.write_text("faulted\n")
                    if fault_kind == "crash":
                        sys.exit(3)
                    continue
            if go_count == args.crash_at:
                sys.exit(3)
            if go_count == args.hang_at:
                if not args.hang_once_file:
                    continue
                marker = Path(args.hang_once_file)
                if not marker.exists():
                    marker.write_text("hung\n")
                    continue
            if go_count == sleep_at:
                time.sleep(sleep_s)
            if go_count == args.illegal_at:
                move = "a1a8" if not board.is_legal(chess.Move.from_uci("a1a8")) else "h1h8"
            elif go_count == args.null_at:
                move = "0000"
            else:
                move = choose()
            if args.info_string:
                send("info string an earlier note")
            if "infinite" in line.split() or line.split() == ["go"]:
                stop_event.clear()
                worker = threading.Thread(target=run_infinite, args=(choose(), move), daemon=True)
                worker.start()
            else:
                finish(move, args.nodes_step)
        elif line == "stop":
            stop_event.set()
            if worker is not None:
                worker.join()
                worker = None
        elif line == "quit":
            break


if __name__ == "__main__":
    main()
