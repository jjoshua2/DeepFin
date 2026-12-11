"""The deadline watchdog answers a stalled go with the search's own move from
its last completed chunk.

The move the search would play is published after every chunk
(`SearchWorker.run`'s ``on_best_move``), not only by the 1 Hz info line. Before
(#1911 review, finding 4), one stall of the search thread in the final chunk,
at the production 20 ms finish slack, cost:

- at movetime 800, the whole search: no info line exists before 1 s, so the
  answer came from the previous tree or the root policy;
- at movetime 2500, everything after the 2 s info line (about 18 %).

That answer was also labelled "unsearched" and counted as a fallback.

Each test runs a real search (tiny net, CPU) and stalls the search thread at
the start of a chunk late in the move. In the chunk before, it makes the move
the search would play one that no earlier source holds: the least-visited
searched root child, set as the Gumbel survivor (the move final selection
plays, `SearchWorker._emitted_action`). Only the per-chunk publish can then
answer with it.
"""
from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import parse_command
from tests.test_uci_compliance_p2 import _Out, _tiny_worker


@pytest.fixture
def out(monkeypatch: pytest.MonkeyPatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


class _StallLateChunk:
    """Wraps `SearchWorker._run_one_chunk`. The first chunk to complete at or
    after ``set_at_s`` into the go makes the least-visited searched root child
    the move the search would play -- one no stale source holds (``stale``:
    the heads of the info lines printed so far, the root policy's choice, and
    the visit leader, which the previous-tree tier records between chunks).
    The next chunk records the move the search would play (``expected``),
    then blocks for ``stall_s`` before it runs, so the watchdog answers."""

    def __init__(self, worker: Any, out: _Out, *, set_at_s: float, stall_s: float) -> None:
        self._worker = worker
        self._out = out
        self._orig = worker._run_one_chunk
        self._set_at_s = set_at_s
        self._stall_s = stall_s
        self._t0: float | None = None
        self._armed = False
        self.stale: set[str] = set()
        self.expected: str | None = None
        self.stalled = threading.Event()

    def __call__(self, chunk: int, root: Any, stop_event: Any, tb_probe: Any,
                 allowed_root_indices: set[int] | None, *args: Any, **kwargs: Any) -> Any:
        allowed = allowed_root_indices
        w = self._worker
        if self._t0 is None:
            self._t0 = time.monotonic()
        if self._armed and not self.stalled.is_set():
            played = w._played_root_action(root, allowed)
            self.expected = root.uci(played) if played >= 0 else None
            self.stalled.set()
            time.sleep(self._stall_s)
        result = self._orig(chunk, root, stop_event, tb_probe, allowed, *args, **kwargs)
        if not self._armed and time.monotonic() - self._t0 >= self._set_at_s:
            actions, visits = w._tree.get_children_visits(w._root_id)
            self.stale = _info_pv_heads(self._out)
            self.stale.add(root.uci(int(actions[int(np.argmax(visits))])))
            policy = w.root_policy_bestmove(root)  # the cached prior: no eval
            if policy is not None:
                self.stale.add(policy)
            played = w._played_root_action(root, allowed)
            for i in np.argsort(visits, kind="stable").tolist():
                a = int(actions[i])
                if visits[i] <= 0 or a == played or root.uci(a) in self.stale:
                    continue
                w._last_gumbel_action_idx = a
                self._armed = True
                break
        return result


def _info_pv_heads(out: _Out) -> set[str]:
    heads: set[str] = set()
    for ln in out.text().splitlines():
        if ln.startswith("info ") and " pv " in ln:
            heads.add(ln.split(" pv ", 1)[1].split()[0])
    return heads


@pytest.mark.parametrize(("movetime", "set_at_s"), [(800, 0.35), (2500, 2.1)])
def test_a_final_chunk_stall_answers_with_the_search_current_best_move(
    out: _Out, movetime: int, set_at_s: float,
) -> None:
    worker = _tiny_worker()
    engine = Engine(worker)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        stall = _StallLateChunk(worker, out, set_at_s=set_at_s, stall_s=1.5)
        worker._run_one_chunk = stall  # type: ignore[method-assign]
        engine.dispatch(parse_command(f"go movetime {movetime}"))
        moves = out.wait_bestmoves(1, timeout=30)
        text = out.text()
        assert stall.stalled.is_set(), text  # the stall landed in the search
        assert len(moves) == 1, text
        assert "deadline watchdog answers from the search's last chunk" in text, text
        assert f"source=last_pv move={moves[0]}" in text, text
        assert "bestmove_fallback_used=0" in text, text
        assert moves[0] == stall.expected, text
        assert moves[0] not in stall.stale, (stall.stale, text)
    finally:
        thread = engine._search_thread
        if thread is not None:
            thread.join(10)
        engine.close()
        worker.close()


def test_the_published_move_is_the_in_search_line_head() -> None:
    """`_in_search_head_uci` (what ``on_best_move`` publishes) is the move an
    in-search info line leads with: the played move, or ``_info_lead_move``
    when one is set (a `go mate` hunt's proven witness), as in `_emit_pv_info`
    -- otherwise a chunk's publish would replace the witness the hunt's info
    line published, and a stalled hunt would answer another move."""
    import chess

    from chess_anti_engine.uci.search import _as_position
    from chess_anti_engine.uci.time_manager import Deadline

    worker = _tiny_worker()
    try:
        board = chess.Board()
        board.push_uci("e2e4")
        worker.run(board, stop_event=threading.Event(), deadline=Deadline(None), max_nodes=256)
        root = _as_position(board)
        worker._info_lead_move = None
        played = worker._played_root_action(root, None)
        assert played >= 0
        assert worker._in_search_head_uci(root, None) == root.uci(played)
        other = next(m for m in root.legal_moves() if m != root.uci(played))
        worker._info_lead_move = other
        assert worker._in_search_head_uci(root, None) == other
    finally:
        worker.close()
