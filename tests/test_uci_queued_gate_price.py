"""The queued-go gate is priced, not fixed (#1779, part ii).

A `go` that waited (behind earlier commands, for the previous search's thread)
is answered at once when less than a minimal search is left of its deadline.
That minimum was a fixed 20 ms, so at `movetime 50` with MoveOverheadMs 30 --
a 20 ms deadline -- any whole millisecond of wait answered it unsearched: 127
of 200 continuing-game gos on the main control. A minimal search costs what
this process has measured (`SearchWorker.fastest_min_chunk_ms`: one 16-sim
chunk at the fastest timed, a few ms on the GPU) plus 8 ms to finish, never
more than the fixed 20 ms: a price can only lower the threshold, so a stale
one cannot latch the gate. `debug on` names the gate that answered and where
the go's wait went (Thread.join vs the OS-thread exit poll).
"""
from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import chess_anti_engine.uci.engine as engine_module
import chess_anti_engine.utils.thread_join as thread_join
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import parse_command, set_uci_debug, stamp_received
from chess_anti_engine.uci.search import SearchResult, SearchWorker
from chess_anti_engine.utils.thread_join import JoinStats
from tests.test_uci_info_line_protocol import _SpreadEvaluator
from tests.test_uci_time_followups import _FakeClock, _mt_limits, _TimedOut
from tests.test_uci_time_forfeits import _mock_worker

# Production-shaped prices of one 16-sim chunk (ms).
GPU_PRICE = 4.0        # RTX 5090: ~0.23 ms/sim (303 sims in 69 ms, window 12) plus fixed cost
CLOCK_PRICE = 6.5      # the clock rule's own price, which the debug line names too (#1765)
LOADED_CPU_PRICE = 350.0  # loaded CPU: timed 16-sim chunks took 320-410 ms (#1763)


@pytest.fixture
def timed_out(monkeypatch: pytest.MonkeyPatch) -> _TimedOut:
    capture = _TimedOut()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


def _worker(chunk: int = 2048) -> SearchWorker:
    return SearchWorker(
        _SpreadEvaluator(), device="cpu", chunk_sims=chunk, gumbel_cfg=GumbelConfig(simulations=chunk, topk=16, temperature=0.0, add_noise=False),
    )


# -- the price ----------------------------------------------------------------------


def test_the_price_is_the_fastest_minimal_chunk_and_only_ever_falls() -> None:
    """The fastest 16- to 32-sim chunk timed on the current topology, scaled to
    16 sims. Larger chunks do not count (the chunk-model fit priced a 16-sim
    chunk at 28 s from loaded 2048-sim chunks); a slower sample never raises
    it; a new topology starts over."""
    w = _worker()
    try:
        assert w.fastest_min_chunk_ms() is None
        w._note_chunk_time(2048, 90_000.0)
        assert w.fastest_min_chunk_ms() is None  # not a minimal chunk
        w._note_chunk_time(16, 380.0)
        w._note_chunk_time(32, 600.0)  # 300 ms per 16 sims
        w._note_chunk_time(16, 1800.0)  # slower: kept at 300
        w._note_chunk_time(33, 10.0)  # over 2 x 16 sims: not minimal
        assert w.fastest_min_chunk_ms() == pytest.approx(300.0)
        w._chunk_rate_topology = lambda: (-1,)  # type: ignore[method-assign]
        assert w.fastest_min_chunk_ms() is None
        w._note_chunk_time(16, GPU_PRICE)
        assert w.fastest_min_chunk_ms() == pytest.approx(GPU_PRICE)
        # A slower topology (a pool degraded to one GPU) gets its own, higher,
        # price: the faster topology's price does not carry over.
        w._chunk_rate_topology = lambda: (-2,)  # type: ignore[method-assign]
        w._note_chunk_time(16, 100.0)
        assert w.fastest_min_chunk_ms() == pytest.approx(100.0)
    finally:
        w.close()


def test_startup_calibration_sets_the_price() -> None:
    """Calibration times a 32-sim chunk, so the price exists from the first go."""
    w = _worker(chunk=128)
    try:
        w.calibrate_chunk_model()
        price = w.fastest_min_chunk_ms()
        assert price is not None
        assert price > 0.0
    finally:
        w.close()


# -- the gate -------------------------------------------------------------------------


#: How far the real deadline watchdog is moved out of the gate tests' reach.
_FAR_MS = 2000


def _dispatch_waited_go(timed_out: _TimedOut, monkeypatch: pytest.MonkeyPatch, *, price: Any,
                        movetime: int, overhead: int, waited_ms: float, sync_ms: float,
                        debug: bool = False, far_watchdog: bool = True,
                        anchor_back_s: float = 0.0) -> tuple[Engine, Any]:
    """Dispatch a `go movetime <movetime>` that waited ``waited_ms`` and whose
    tree sync took ``sync_ms``, on the fake clock.

    ``far_watchdog`` (review C on #1791): the fake clock is anchored to the
    real monotonic clock, and the deadline watchdog and the search thread read
    real time from that anchor -- a 24 ms deadline let the watchdog answer
    `first_legal` before the mock `run` under load. So the go asks for
    `movetime + 2000` and the fake sync takes the extra deadline too: the gate
    sees exactly the remaining time it would have, and the real watchdog is
    2 s away. ``anchor_back_s`` anchors the fake clock that far in the past
    (review C's reproduction: 60 ms)."""
    worker = _mock_worker()
    worker.fastest_min_chunk_ms.return_value = price
    worker.measured_min_chunk_ms.return_value = CLOCK_PRICE
    worker.run.return_value = SearchResult("e2e4", None, 16, ("e2e4",), 0)
    if far_watchdog:
        sync_ms += _mt_limits(movetime + _FAR_MS, overhead).deadline_ms - _mt_limits(movetime, overhead).deadline_ms
        movetime += _FAR_MS
    clock = _FakeClock()
    clock.now -= anchor_back_s
    engine = Engine(worker, options=EngineOptions(move_overhead_ms=overhead), clock=clock)
    real_sync = engine._sync_tree_root

    def slow_sync(moves: Any) -> Any:
        clock.advance(sync_ms / 1000.0)
        return real_sync(moves)

    monkeypatch.setattr(engine, "_sync_tree_root", slow_sync)
    set_uci_debug(debug)
    engine.dispatch(parse_command("position startpos"))
    n0 = len(timed_out.stamps)
    go = stamp_received(parse_command(f"go movetime {movetime}"), clock())
    clock.advance(waited_ms / 1000.0)
    engine.dispatch(go)
    assert timed_out.wait_bestmove_after(n0) is not None
    return engine, worker


@pytest.mark.parametrize(("price", "at_once"), [
    (None, True),              # no price: the fixed 20 ms, as before
    (GPU_PRICE, False),        # 12 ms threshold: 13 ms left is searched
    (6.0, True),               # 14 ms threshold: 13 ms left is not
    (LOADED_CPU_PRICE, True),  # a stale-high price is the fixed 20 ms, no more
    (0.5, False),              # a stale-low price: 8.5 ms threshold
    ("bogus", True),           # not a number: the fixed 20 ms
])
def test_the_gate_threshold_is_the_price_plus_the_finish_capped_at_20_ms(
    timed_out: _TimedOut, monkeypatch: pytest.MonkeyPatch, price: Any, at_once: bool,
) -> None:
    """`go movetime 52`, no overhead: a 24 ms deadline. The go waited 1.5 ms
    (whole ms: 1) and its tree sync took 10 ms, so 13 ms are left."""
    assert _mt_limits(52, 0).deadline_ms == 24
    engine, worker = _dispatch_waited_go(timed_out, monkeypatch, price=price, movetime=52,
                                         overhead=0, waited_ms=1.5, sync_ms=10.0)
    try:
        assert ("behind earlier commands" in timed_out.text()) is at_once
        assert (worker.run.call_count == 0) is at_once
    finally:
        engine.close()


def test_a_stale_high_price_never_answers_a_go_the_fixed_gate_searched(
    timed_out: _TimedOut, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cap: 23 ms left of a 24 ms deadline searches under the fixed 20 ms,
    and still does with a 350 ms price (uncapped, 358 ms would answer it)."""
    engine, worker = _dispatch_waited_go(timed_out, monkeypatch, price=LOADED_CPU_PRICE,
                                         movetime=52, overhead=0, waited_ms=1.5, sync_ms=0.0)
    try:
        assert "behind earlier commands" not in timed_out.text()
        assert worker.run.call_count == 1
    finally:
        engine.close()


@pytest.mark.parametrize(("price", "at_once"), [(None, True), (GPU_PRICE, False), (0.5, False)])
def test_the_gate_decision_does_not_race_the_real_watchdog(
    timed_out: _TimedOut, monkeypatch: pytest.MonkeyPatch, price: Any, at_once: bool,
) -> None:
    """Review C's reproduction on #1791: the fake clock anchored 60 ms in the
    past, as a loaded machine leaves it by the time the go is dispatched. The
    13 ms the gate sees are unchanged, so is its decision, and a searched go
    still reaches `run` -- the real watchdog is 2 s away, not 24 ms."""
    engine, worker = _dispatch_waited_go(timed_out, monkeypatch, price=price, movetime=52,
                                         overhead=0, waited_ms=1.5, sync_ms=10.0,
                                         anchor_back_s=0.060)
    try:
        assert "deadline watchdog" not in timed_out.text()
        assert ("behind earlier commands" in timed_out.text()) is at_once
        assert (worker.run.call_count == 0) is at_once
    finally:
        engine.close()


@pytest.mark.parametrize(("price", "at_once"), [(None, True), (GPU_PRICE, False)])
def test_the_1779_shape_movetime_50_at_overhead_30_is_searched_on_a_gpu_price(
    timed_out: _TimedOut, monkeypatch: pytest.MonkeyPatch, price: Any, at_once: bool,
) -> None:
    """#1779: `go movetime 50` at MoveOverheadMs 30 is a 20 ms deadline; a 1 ms
    wait (a thread join) left 19 ms, under the fixed 20 ms, and the go was
    answered unsearched. With the GPU's price the threshold is 12 ms."""
    assert _mt_limits(50, 30).deadline_ms == 20
    engine, worker = _dispatch_waited_go(timed_out, monkeypatch, price=price, movetime=50,
                                         overhead=30, waited_ms=1.2, sync_ms=0.0)
    try:
        assert ("behind earlier commands" in timed_out.text()) is at_once
        assert (worker.run.call_count == 0) is at_once
        if at_once:
            assert "under the 20 ms a minimal search needs" in timed_out.text()
    finally:
        engine.close()


# -- debug on: the gate that answered, and where the wait went --------------------


@pytest.mark.parametrize(("price", "movetime", "gate"), [
    (6.0, 52, "queued"),
    (GPU_PRICE, 52, "none"),
    (GPU_PRICE, 5, "time_rule"),
])
def test_debug_on_names_the_gate_and_the_waits_halves(
    timed_out: _TimedOut, monkeypatch: pytest.MonkeyPatch, price: float, movetime: int, gate: str,
) -> None:
    # The time rule reads the deadline itself, so its case keeps the short one:
    # it answers inside `dispatch`, before any thread a watchdog could race.
    engine, _ = _dispatch_waited_go(timed_out, monkeypatch, price=price, movetime=movetime,
                                    overhead=0, waited_ms=1.5, sync_ms=10.0, debug=True,
                                    far_watchdog=gate != "time_rule")
    try:
        lines = [ln for ln in timed_out.text().splitlines() if ln.startswith("info string debug: go gate=")]
        assert len(lines) == 1, timed_out.text()
        line = lines[0]
        assert f"gate={gate} " in line
        assert f"threshold_ms={min(20.0, price + 8.0):.1f}" in line
        assert f"price_ms={price:.1f}" in line
        assert line.endswith(f" clock_chunk_ms={CLOCK_PRICE:.1f}")
        for field in ("entry_ms=", "join_ms=", "os_exit_ms=", "polls=", "waited_ms=1 ", "queued_ms="):
            assert field in line, line
    finally:
        set_uci_debug(False)
        engine.close()


def test_the_debug_line_precedes_an_instant_answers_bestmove(
    timed_out: _TimedOut, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A search that answers at once -- the root tablebase shortcut, a few ms
    on the GPU -- printed its bestmove before the go's debug line, which then
    read as the NEXT go's (the GPU cell's spot-check, 1 go in 800). Here the
    search answers instantly and the engine's post-start bookkeeping waits for
    that bestmove: the debug line must still come first."""
    worker = _mock_worker()
    worker.fastest_min_chunk_ms.return_value = GPU_PRICE
    worker.run.return_value = SearchResult("e2e4", None, 1, ("e2e4",), 0)
    real_note_started = engine_module.note_started

    def note_started_after_the_answer(thread: threading.Thread) -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and "bestmove" not in timed_out.text():
            time.sleep(0.001)
        real_note_started(thread)

    monkeypatch.setattr(engine_module, "note_started", note_started_after_the_answer)
    engine = Engine(worker, options=EngineOptions())
    set_uci_debug(True)
    try:
        engine.dispatch(parse_command("position startpos"))
        n0 = len(timed_out.stamps)
        engine.dispatch(parse_command("go movetime 1000"))
        assert timed_out.wait_bestmove_after(n0) is not None
        lines = [ln for _, ln in timed_out.stamps[n0:]]
        gate = next(k for k, ln in enumerate(lines) if "go gate=none" in ln)
        best = next(k for k, ln in enumerate(lines) if ln.startswith("bestmove "))
        assert gate < best, lines
    finally:
        set_uci_debug(False)
        engine.close()


def test_debug_off_prints_no_gate_line(timed_out: _TimedOut, monkeypatch: pytest.MonkeyPatch) -> None:
    engine, _ = _dispatch_waited_go(timed_out, monkeypatch, price=GPU_PRICE, movetime=52,
                                    overhead=0, waited_ms=1.5, sync_ms=10.0)
    try:
        assert "go gate=" not in timed_out.text()
    finally:
        engine.close()


def test_the_go_waits_join_time_reaches_the_debug_line(timed_out: _TimedOut) -> None:
    """A previous search still running when the next go arrives: the go's
    wait joins it, and the debug line carries that join's time."""
    worker = _mock_worker()
    worker.fastest_min_chunk_ms.return_value = GPU_PRICE
    first = threading.Event()

    def run(_board: Any, *, stop_event: threading.Event, **_kw: Any) -> SearchResult:
        if not first.is_set():
            first.set()
            stop_event.wait(30)
            time.sleep(0.03)  # stops 30 ms late
        return SearchResult("e2e4", None, 16, ("e2e4",), 0)

    worker.run.side_effect = run
    engine = Engine(worker, options=EngineOptions())
    set_uci_debug(True)
    try:
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go infinite"))
        assert first.wait(5)
        n0 = len(timed_out.stamps)
        engine.dispatch(parse_command("go movetime 1000"))
        assert timed_out.wait_bestmove_after(n0) is not None
        lines = [ln for ln in timed_out.text().splitlines() if "go gate=" in ln]
        join_ms = float(lines[-1].split("join_ms=")[1].split()[0])
        assert join_ms >= 20.0, lines[-1]
    finally:
        set_uci_debug(False)
        engine.close()


def test_join_stats_count_the_os_exit_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    """The OS-thread exit poll's time and sleeps are added to the stats: here
    the task stays listed for three polls, then is gone."""
    t = threading.Thread(target=lambda: None)
    t.start()
    t.join()
    seen = [0]

    def fake_start_time(_tid: int) -> int | None:
        seen[0] += 1
        return 7 if seen[0] <= 3 else None

    monkeypatch.setattr(thread_join, "task_start_time", fake_start_time)
    stats = JoinStats()
    assert thread_join.await_os_thread_exit(t, cap_s=1.0, start_time=7, stats=stats)
    assert stats.polls == 3
    assert stats.poll_s >= 3 * thread_join._POLL_S
    assert stats.join_s == 0.0


def test_join_stats_time_the_join_half() -> None:
    t = threading.Thread(target=time.sleep, args=(0.03,))
    t.start()
    stats = JoinStats()
    thread_join.join_thread(t, 5.0, stats=stats)
    assert not t.is_alive()
    assert stats.join_s >= 0.02


def test_the_gate_line_and_the_tb_shortcut_line_both_precede_the_answer(timed_out: _TimedOut) -> None:
    """With #1792 merged, a searched go that takes the root tablebase shortcut
    prints two debug lines: the go's `go gate=none` line (before the search
    thread starts) and the search's `tb_shortcut` line (before its info line).
    Both come before the bestmove, in that order, once each, and nothing but
    `info string` follows the bestmove."""
    from pathlib import Path

    from chess_anti_engine.uci.protocol import CmdSetOption

    fixture = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "syzygy_3man"
    engine = Engine(_worker(64), options=EngineOptions())
    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value=str(fixture)))
        set_uci_debug(True)
        engine.dispatch(parse_command("position fen 8/8/8/4k3/8/8/8/KR6 w - - 0 1"))
        n0 = len(timed_out.stamps)
        engine.dispatch(parse_command("go movetime 1000"))
        assert timed_out.wait_bestmove_after(n0) is not None
        engine._wait_for_search()
        lines = [ln for _, ln in timed_out.stamps[n0:]]
    finally:
        set_uci_debug(False)
        engine.close()
    gate = [k for k, ln in enumerate(lines) if ln.startswith("info string debug: go gate=none ")]
    tb = [k for k, ln in enumerate(lines) if ln.startswith("info string debug: tb_shortcut outcome=answered ")]
    best = [k for k, ln in enumerate(lines) if ln.startswith("bestmove ")]
    assert len(gate) == 1, lines
    assert len(tb) == 1, lines
    assert len(best) == 1, lines
    assert gate[0] < tb[0] < best[0], lines
    assert all(ln.startswith("info string") for ln in lines[best[0] + 1:]), lines
