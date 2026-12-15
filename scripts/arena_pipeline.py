"""Independent per-game UCI/arena pipeline. No shared ply barrier.

Only the coordinator touches boards, tablebases, RNGs, evaluator or output.
Each long-lived worker owns one engine; only immutable UCI strings cross the
lane boundary. At most one task per live game, including completed replies.
"""
from __future__ import annotations

import queue
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import chess
import numpy as np


class Engine(Protocol):
    def search(self, position: str, nodes: int) -> tuple[str, str | None]: ...


@dataclass(frozen=True)
class Reply:
    slot: int
    best: str
    info: str | None


@dataclass
class Slot:
    board: chess.Board
    white: bool
    stream: np.random.Generator
    position: str
    plies: int = 0

    def append_move(self) -> None:
        # The history is append-only, including the book. Do not rebuild
        # board.root().fen() and serialize the full move stack on every turn.
        self.position += (" moves " if len(self.board.move_stack) == 1 else " ") + self.board.peek().uci()
        self.plies += 1


def pipeline(
    *,
    boards: list[chess.Board],
    we_white: list[bool],
    pairs: list[int],
    seed: int,
    engines: Sequence[Engine],
    nodes: int,
    max_plies: int,
    batch_cap: int,
    coalesce_ms: float,
    adjudicate: Callable[[chess.Board], tuple[str, str] | None],
    finish: Callable[[int, str, str], None],
    search_and_apply: Callable[[list[int], list[np.random.Generator]], None],
    report_nodes: Callable[[int, str | None], None],
    abort_engines: Callable[[], None],
) -> dict[str, Any]:
    """Run a write-once chunk; an engine/search error aborts the whole chunk."""
    if not engines or batch_cap <= 0 or nodes <= 0 or max_plies < 0 or not 0 <= coalesce_ms <= 100:
        raise ValueError("invalid pipeline budget")
    slots: list[Slot] = []
    for i, (board, white, pair) in enumerate(zip(boards, we_white, pairs, strict=True)):
        pos = f"position fen {board.root().fen()}"
        if board.move_stack:
            pos += " moves " + " ".join(move.uci() for move in board.move_stack)
        slots.append(Slot(board, white, np.random.default_rng([seed, pair, i % 2]), pos))

    jobs: queue.SimpleQueue[tuple[int, str] | None] = queue.SimpleQueue()
    replies: queue.SimpleQueue[Reply | BaseException] = queue.SimpleQueue()
    stop = threading.Event()
    lock = threading.Lock()
    active = 0
    busy_since = cpu_wall = worker_seconds = 0.0

    def worker(engine: Engine) -> None:
        nonlocal active, busy_since, cpu_wall, worker_seconds
        try:
            while (job := jobs.get()) is not None and not stop.is_set():
                i, position = job
                with lock:
                    start = time.monotonic()
                    if not active:
                        busy_since = start
                    active += 1
                best, info = engine.search(position, nodes)
                with lock:
                    end = time.monotonic()
                    worker_seconds += end - start
                    active -= 1
                    if not active:
                        cpu_wall += end - busy_since
                replies.put(Reply(i, best, info))
        except BaseException as exc:
            stop.set()
            replies.put(exc)

    ready: deque[int] = deque()
    pending: set[int] = set()
    remaining = len(slots)
    batches: Counter[int] = Counter()
    search_seconds = wait_seconds = 0.0

    def route(i: int) -> None:
        nonlocal remaining
        slot = slots[i]
        terminal = adjudicate(slot.board)
        if terminal is not None or slot.plies == max_plies:
            result, why = terminal if terminal is not None else ("*", "max_plies")
            finish(i, result, why)
            remaining -= 1
            if remaining % 20 == 0:
                print(f"pipeline: {len(slots) - remaining}/{len(slots)} finished", flush=True)
        elif (slot.board.turn == chess.WHITE) == slot.white:
            ready.append(i)
        else:
            pending.add(i)
            jobs.put((i, slot.position))

    def accept(reply: Reply | BaseException) -> None:
        if isinstance(reply, BaseException):
            raise reply
        i = reply.slot
        pending.remove(i)
        board = slots[i].board
        move = chess.Move.from_uci(reply.best)
        if move not in board.legal_moves:
            raise RuntimeError(f"illegal opponent move {reply.best} at {board.fen()}")
        board.push(move)
        slots[i].append_move()
        report_nodes(i, reply.info)
        route(i)

    workers: list[threading.Thread] = []
    try:
        for engine in engines:
            thread = threading.Thread(target=worker, args=(engine,))
            thread.start()
            workers.append(thread)
        for i in range(len(slots)):
            route(i)
        while remaining:
            # An empty ready lane blocks on a reply. Once one root is ready,
            # collect arrivals only up to a bounded deadline, never a full ply.
            if not ready:
                before = time.monotonic()
                first = replies.get()
                wait_seconds += time.monotonic() - before
                accept(first)
                if not ready:
                    continue
            deadline = time.monotonic() + coalesce_ms / 1000
            while pending and len(ready) < batch_cap:
                before = time.monotonic()
                try:
                    answer = replies.get(timeout=max(0.0, deadline - before))
                except queue.Empty:
                    wait_seconds += time.monotonic() - before
                    break
                wait_seconds += time.monotonic() - before
                accept(answer)
            group = [ready.popleft() for _ in range(min(batch_cap, len(ready)))]
            batches[len(group)] += 1
            start = time.monotonic()
            search_and_apply(group, [slots[i].stream for i in group])
            search_seconds += time.monotonic() - start
            for i in group:
                slots[i].append_move()
                route(i)
    except BaseException:
        stop.set()
        abort_engines()  # unblock engines in flight before joining their workers
        raise
    finally:
        stop.set()
        for _ in workers:
            jobs.put(None)
        for thread in workers:
            thread.join()

    return {
        "search_apply_s": search_seconds,
        "opponent_any_busy_s": cpu_wall,
        "opponent_worker_s": worker_seconds,
        "coordinator_wait_s": wait_seconds,
        "root_batch_histogram": dict(sorted(batches.items())),
        "plies": sum(slot.plies for slot in slots),
    }
