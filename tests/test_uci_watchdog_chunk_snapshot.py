"""The deadline watchdog answers a stalled go with the search's own move from
its last completed chunk, and a move that keeps reaching the watchdog makes
the engine unhealthy.

The move the search would play is published after every chunk
(`SearchWorker.run`'s ``on_best_move``), not only by the 1 Hz info line. Before
(#1911 review, finding 4), one stall of the search thread in the final chunk,
at the production 20 ms finish slack, cost:

- at movetime 800, the whole search: no info line exists before 1 s, so the
  answer came from the previous tree or the root policy;
- at movetime 2500, everything after the last info line.

That answer was also labelled "unsearched" and counted as a fallback.

Each test runs a real search (tiny net, CPU) and blocks the search thread
right after a chunk's publish: inside `_maybe_emit_pv_info`, which runs after
every chunk, before that chunk can print an info line. So the stall needs no
further chunk to start and no wall-clock arming point (both broke under CPU
contention: #1912 review, finding 3); from the watchdog's view that chunk is
the search's last.
"""
from __future__ import annotations

import sys
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.uci.engine import Engine, _UNHEALTHY_FALLBACK_STREAK
from chess_anti_engine.uci.protocol import parse_command
from tests.test_uci_compliance_p2 import _Out, _tiny_worker


@pytest.fixture
def out(monkeypatch: pytest.MonkeyPatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


def _info_pv_heads(lines: list[str]) -> set[str]:
    return {ln.split(" pv ", 1)[1].split()[0] for ln in lines if ln.startswith("info ") and " pv " in ln}


class _HoldAfterChunk:
    """Per `worker.run` call (one go), blocks the search thread right after the
    publish of the first chunk that completes once ``after_info`` info lines
    have been printed in this go (0: the first chunk). ``plan`` (one bool per
    go, default always) says which gos are held. With ``fresh_move``, that
    chunk first makes the least-visited searched root child -- set as the
    Gumbel survivor, the move final selection plays -- the move the search
    would play, provided no stale source holds it (``stale``: the info heads so
    far, the root policy's move, the visit leader). The hold lasts until
    ``release`` is set, or ``hold_s``."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, worker: Any, out: _Out, *,
                 after_info: int = 0, fresh_move: bool = False, hold_s: float = 30.0,
                 plan: list[bool] | None = None) -> None:
        self._w, self._out = worker, out
        self._after_info, self._fresh, self._hold_s = after_info, fresh_move, hold_s
        self._plan = plan
        self._gos = 0
        self._go_line0 = 0
        self._this_go_held = False
        self._armed = False
        self.stale: set[str] = set()
        self.expected: str | None = None
        self.held = threading.Event()
        self.release = threading.Event()
        self._orig_run = worker.run
        self._orig_chunk = worker._run_one_chunk
        self._orig_emit = worker._maybe_emit_pv_info
        monkeypatch.setattr(worker, "run", self._run)
        monkeypatch.setattr(worker, "_run_one_chunk", self._chunk)
        monkeypatch.setattr(worker, "_maybe_emit_pv_info", self._emit)

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        go = self._gos
        self._gos += 1
        self._this_go_held = self._plan is None or (go < len(self._plan) and self._plan[go])
        self._armed = False
        self._go_line0 = len(self._out.lines)
        return self._orig_run(*args, **kwargs)

    def _infos_this_go(self) -> list[str]:
        return [ln for ln in list(self._out.lines)[self._go_line0:]
                if ln.startswith("info ") and " pv " in ln]

    def _chunk(self, chunk: int, root: Any, stop_event: Any, tb_probe: Any,
               allowed_root_indices: set[int] | None, *args: Any, **kwargs: Any) -> Any:
        result = self._orig_chunk(chunk, root, stop_event, tb_probe, allowed_root_indices,
                                  *args, **kwargs)
        if (self._this_go_held and not self._armed
                and len(self._infos_this_go()) >= self._after_info):
            w = self._w
            if self._fresh:
                actions, visits = w._tree.get_children_visits(w._root_id)
                self.stale = _info_pv_heads(self._infos_this_go())
                self.stale.add(root.uci(int(actions[int(np.argmax(visits))])))
                policy = w.root_policy_bestmove(root)  # the cached prior: no eval
                if policy is not None:
                    self.stale.add(policy)
                played = w._played_root_action(root, allowed_root_indices)
                for i in np.argsort(visits, kind="stable").tolist():
                    a = int(actions[i])
                    if visits[i] > 0 and a != played and root.uci(a) not in self.stale:
                        w._last_gumbel_action_idx = a
                        break
            played = w._played_root_action(root, allowed_root_indices)
            self.expected = root.uci(played) if played >= 0 else None
            self._armed = True
        return result

    def _emit(self, **kwargs: Any) -> Any:
        if self._armed and kwargs.get("info_cb") is not None:
            self._armed = False
            self._this_go_held = False
            self.held.set()
            self.release.wait(self._hold_s)  # the publish has run; nothing printed yet
        return self._orig_emit(**kwargs)


def _join_search(engine: Engine, timeout: float = 30.0) -> None:
    thread = engine._search_thread
    if thread is not None:
        thread.join(timeout)


@pytest.mark.parametrize(("movetime", "after_info"), [(800, 0), (2500, 1)])
def test_a_final_chunk_stall_answers_with_the_search_current_best_move(
    out: _Out, monkeypatch: pytest.MonkeyPatch, movetime: int, after_info: int,
) -> None:
    """800: held after the first chunk, before any info line exists. 2500:
    held after the first chunk that follows an info line, whose head is then
    stale. Either way the bestmove is the move the search would play after its
    last chunk, a searched answer."""
    worker = _tiny_worker()
    worker.set_chunk_sims(32)  # more chunks per move on a starved runner
    engine = Engine(worker)
    hold = _HoldAfterChunk(monkeypatch, worker, out, after_info=after_info, fresh_move=True)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command(f"go movetime {movetime}"))
        moves = out.wait_bestmoves(1, timeout=60)
        text = out.text()
        assert hold.held.is_set(), text  # the hold landed in the search
        assert len(moves) == 1, text
        assert "deadline watchdog answers from the search's last chunk" in text, text
        assert f"source=last_pv move={moves[0]}" in text, text
        assert "bestmove_fallback_used=0 watchdog_answers=1" in text, text
        assert moves[0] == hold.expected, text
        assert moves[0] not in hold.stale, (hold.stale, text)
    finally:
        hold.release.set()
        _join_search(engine)
        engine.close()
        worker.close()


def _late_gos(out: _Out, monkeypatch: pytest.MonkeyPatch, plan: list[bool]) -> list[str]:
    """One `go movetime 1500` per entry of ``plan``; a held go's search is
    2.5 s late after its first chunk (the watchdog answers it, then the search
    finishes before the next go). Returns each go's transcript. The finish
    slack is 400 ms, so a go that is not held ends well before the watchdog's
    last moment even on a loaded runner (as `roomy_finish` in
    test_uci_multi_gpu_degrade.py); a held go is answered by the watchdog
    either way."""
    monkeypatch.setattr(engine_module, "_MOVETIME_FINISH_SLACK_MS", 400.0)
    worker = _tiny_worker()
    engine = Engine(worker)
    _HoldAfterChunk(monkeypatch, worker, out, hold_s=2.5, plan=plan)
    segments: list[str] = []
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        for i in range(len(plan)):
            start = len(out.lines)
            engine.dispatch(parse_command("go movetime 1500"))
            assert len(out.wait_bestmoves(i + 1, timeout=60)) == i + 1, out.text()
            _join_search(engine)
            segments.append("\n".join(list(out.lines)[start:]))
        return segments
    finally:
        _join_search(engine)
        engine.close()
        worker.close()


def test_moves_that_keep_reaching_the_watchdog_make_the_engine_unhealthy(
    out: _Out, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every move late (#1912 review probe shape): each is answered from the
    search's last chunk -- not a fallback -- and the third in a row marks the
    engine unhealthy, as three fallbacks would."""
    assert _UNHEALTHY_FALLBACK_STREAK == 3
    segs = _late_gos(out, monkeypatch, [True, True, True, True])
    for i, seg in enumerate(segs, start=1):
        assert "deadline watchdog answers from the search's last chunk" in seg, seg
        assert f"bestmove_fallback_used=0 watchdog_answers={i}" in seg, seg
    assert not any("engine unhealthy" in seg for seg in segs[:2]), segs
    assert ("engine unhealthy: 3 consecutive moves were answered by the deadline watchdog"
            in segs[2]), segs[2]
    assert "engine unhealthy" not in segs[3], segs[3]  # announced once


def test_a_searched_move_resets_the_watchdog_streak(
    out: _Out, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """late, on time, late, late: the move the search answered itself breaks the
    streak, so two in a row after it are not unhealthy."""
    segs = _late_gos(out, monkeypatch, [True, False, True, True])
    assert "deadline watchdog" not in segs[1], segs[1]
    assert "watchdog_answers=3" in segs[3], segs[3]
    assert not any("engine unhealthy" in seg for seg in segs), segs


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
