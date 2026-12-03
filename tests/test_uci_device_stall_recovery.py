"""#1706: a host freeze is not a device stall, and a stall that recovers is not a session fault.

Two injected faults, on CPU "devices" (the tiny net of ``test_uci_multi_gpu_degrade``):

- a HOST freeze: the process stops (here: a thread holds the GIL inside a C call,
  ``ctypes.PyDLL(None).usleep``, the shape of a full GC or a descheduled VM). The
  watcher is frozen too and wakes late, so the frozen time is not counted against
  a short (stop / idle-survivor) stall limit: the device is kept;
- a DEVICE stall: one call is slow (or never returns) while the engine runs
  (GIL-free ``time.sleep`` / ``Event.wait``). It is detected exactly as before;
  once its call comes back the device is re-admitted AND no longer counts as
  wedged this session (a later rebuild builds on it; root-parallel Gumbel comes
  back at a later ``go``).
"""
from __future__ import annotations

import ctypes
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.uci import __main__ as uci_main
from chess_anti_engine.uci import stall_clock, wedge
from chess_anti_engine.uci.device_guard import DeviceCallRunner, DeviceStalled
from chess_anti_engine.uci.multi_gpu_pucv_pool import MultiGpuPucvConfig, MultiGpuPucvPool
from tests.test_uci_degrade_gaps import _go, _lines, _rpg_engine
from tests.test_uci_multi_gpu_degrade import (
    _UNSEARCHED,
    _assert_no_vloss,
    _evaluator,
    _Faulty,
    _legal_after,
    _OnceSlow,
    _run,
    _seed_tree,
    _wait_for,
)
from tests.test_uci_multi_gpu_degrade import out as out  # the stdout-capture fixture

_LIBC = ctypes.PyDLL(None)  # PyDLL: the call keeps the GIL, so the whole interpreter freezes


def _freeze_host(seconds: float) -> None:
    """Hold the GIL for ``seconds`` inside one C call: no Python thread runs."""
    _LIBC.usleep(int(seconds * 1e6))


def _far() -> float:
    """A monotonic base far past any real watcher interval (the frozen record is process-wide)."""
    return time.monotonic() + 1e6


# --------------------------------------------------------------------------
# the clock
# --------------------------------------------------------------------------

def test_one_freeze_seen_by_two_watchers_counts_once_and_the_forgiveness_is_capped() -> None:
    base = _far()
    stall_clock.note_late_wake(base, 0.05, base + 1.555)        # woke 1.5 s late
    stall_clock.note_late_wake(base + 0.1, 0.05, base + 1.5)    # another watcher, same freeze
    assert stall_clock.frozen_between(base, base + 2.0) == pytest.approx(1.5)
    assert stall_clock.verdict_elapsed(base, base + 2.0) == pytest.approx(0.5)
    stall_clock.note_late_wake(base + 3.0, 0.05, base + 3.053)  # 3 ms late: scheduling, not a freeze
    assert stall_clock.frozen_between(base + 2.5, base + 4.0) == 0.0
    stall_clock.note_late_wake(base + 10.0, 0.05, base + 15.055)  # a 5 s freeze
    assert stall_clock.verdict_elapsed(base + 10.0, base + 15.1) == pytest.approx(5.1 - 2.0)


# --------------------------------------------------------------------------
# the device-call runner (guarded primary, routing chain)
# --------------------------------------------------------------------------

def _runner() -> DeviceCallRunner:
    runner = DeviceCallRunner("primary-1706", bootstrap=False)
    runner.timing = True
    return runner


def test_a_host_freeze_inside_a_short_limit_call_is_not_a_stall() -> None:
    runner = _runner()
    try:
        started = time.monotonic()
        assert runner.call(lambda: (_freeze_host(1.5), "ok")[1], limit_s=1.0, short=True) == "ok"
        assert time.monotonic() - started >= 1.5
        assert not runner.abandoned
        assert wedge.wedged_earlier("primary-1706") is None
        assert wedge.device_fault() is None
    finally:
        runner.close(2.0)


def test_a_slow_device_is_still_dropped_at_the_short_limit_and_recovers_for_the_session() -> None:
    runner = _runner()
    try:
        started = time.monotonic()
        with pytest.raises(DeviceStalled):
            runner.call(lambda: time.sleep(1.5), limit_s=1.0, short=True)
        took = time.monotonic() - started
        assert 1.0 <= took < 1.0 + stall_clock._MAX_FORGIVEN_S  # the bound, on any host
        assert wedge.wedged_earlier("primary-1706") is not None
        assert _wait_for(lambda: runner.restorable)
        runner.restore()
        assert wedge.wedged_earlier("primary-1706") is None  # a rebuild builds on it again
        assert wedge.fault_recovered()
        assert runner.call(lambda: "again", limit_s=1.0, short=True) == "again"
    finally:
        runner.close(2.0)


def test_a_wedged_device_on_a_frozen_host_is_still_dropped_within_the_cap() -> None:
    """The bound: frozen time is forgiven up to ``_MAX_FORGIVEN_S``, so a call
    that froze the host for 4 s and then never returns is dropped as soon as the
    host runs again, not after 4 s plus the limit."""
    runner = _runner()
    never = threading.Event()
    try:
        started = time.monotonic()
        with pytest.raises(DeviceStalled):
            runner.call(lambda: (_freeze_host(4.0), never.wait(30)), limit_s=1.0, short=True)
        assert time.monotonic() - started < 4.0 + 0.6
    finally:
        never.set()
        runner.close(2.0)


# --------------------------------------------------------------------------
# the multi-GPU PUCV pool
# --------------------------------------------------------------------------

class _FreezesHostThenAnswers:
    """A healthy device whose ``k``-th submission freezes the HOST for ``freeze`` s
    (after setting ``stop``, so the stop threshold applies), then answers after a
    short GIL-free tail."""

    def __init__(self, inner: Any, *, k: int, freeze: float, stop: threading.Event) -> None:
        self._inner = inner
        self.k = k
        self.freeze = freeze
        self.stop = stop
        self.calls = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def evaluate_inplace_async(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        if self.calls == self.k:
            self.stop.set()
            _freeze_host(self.freeze)
            time.sleep(0.05)
        return self._inner.evaluate_inplace_async(*args, **kwargs)


def test_a_host_freeze_during_stop_keeps_the_device() -> None:
    """Under stop the threshold is <= 1 s (0.25 s for a fast device): a 1.5 s
    host freeze inside one call used to drop the device."""
    stop = threading.Event()
    frozen = _FreezesHostThenAnswers(_evaluator(), k=3, freeze=1.5, stop=stop)
    pool = MultiGpuPucvPool(
        MultiGpuPucvConfig(n_gpus=2, gather=8, device_labels=("g0", "g1")),
        evaluators=[_evaluator(), frozen],
    )
    try:
        tree, rid, cb = _seed_tree()
        pool.run(tree=tree, root_id=rid, root_cboard=cb, target_sims=100_000, stop_event=stop)
        assert frozen.calls >= 3
        _assert_no_vloss(tree)
        assert pool.failed_devices() == ()
        assert pool.drain_notes() == []
        assert _run(pool, 200)[0] == 200  # both devices search the next run
    finally:
        pool.close()


def test_every_device_inside_a_host_freeze_is_kept() -> None:
    """All devices at once: the job is stopped and both workers have been inside
    a call for 1.5 s, all of it host-frozen. Nothing is abandoned (before: both,
    and the run raised ``every device has failed``)."""
    pool = MultiGpuPucvPool(
        MultiGpuPucvConfig(n_gpus=2, gather=8, device_labels=("g0", "g1")),
        evaluators=[_evaluator(), _evaluator()],
    )
    try:
        now = time.monotonic()
        stall_clock.note_late_wake(now - 1.5, 0.0, now - 0.01)
        job = SimpleNamespace(stop_event=threading.Event(), tree=None, budget=None)
        job.stop_event.set()
        with pool._cv:
            pool._running = {0, 1}
            pool._busy_since[0] = now - 1.5
            pool._busy_since[1] = now - 1.5
            pool._abandon_stuck_locked(job)  # pyright: ignore[reportArgumentType] - only stop_event is read
            assert pool._abandoned == [False, False]
            assert pool._live == [True, True]
            pool._running = set()
            pool._busy_since = [None, None]
    finally:
        pool.close()


def test_a_recovered_pool_device_is_built_on_again_by_a_rebuild() -> None:
    """A healthy 1.6 s call with the survivor idle is dropped and re-admitted (the
    accepted cost of the idle rule); the re-admission now clears its session wedge
    mark, so a rebuild (an option change) keeps it (before: left out until restart)."""
    slow = _OnceSlow(_evaluator(), k=1, delay=1.6)
    pool = MultiGpuPucvPool(
        MultiGpuPucvConfig(n_gpus=2, gather=8, device_labels=("g0", "g1")),
        evaluators=[_evaluator(), slow],
    )
    try:
        _run(pool, 100)
        assert pool.failed_devices() == ("g1",)
        assert wedge.wedged_earlier("g1") is not None
        assert _wait_for(lambda: pool._restorable[1])
        assert pool.restore_recovered_devices() == ("g1",)
        assert wedge.wedged_earlier("g1") is None
        assert wedge.fault_recovered()
    finally:
        pool.close()
    rebuilt = MultiGpuPucvPool(
        MultiGpuPucvConfig(n_gpus=2, gather=8, device_labels=("g0", "g1")),
        evaluators=[_evaluator(), _evaluator()],
    )
    try:
        assert rebuilt.failed_devices() == ()
        assert rebuilt.n_devices == 2
    finally:
        rebuilt.close()


# --------------------------------------------------------------------------
# root-parallel Gumbel
# --------------------------------------------------------------------------

def test_rpg_short_window_forgives_a_host_freeze() -> None:
    _engine, worker = _rpg_engine([_evaluator(), _evaluator()])
    pool: Any = worker._rpg_pool
    try:
        now = time.monotonic()
        stall_clock.note_late_wake(now - 1.5, 0.0, now - 0.01)
        stop = threading.Event()
        stop.set()
        pool._job_stop = stop
        with pool._watch_lock:
            pool._busy_since[1] = now - 1.5
        assert pool._find_stuck_group() is None
        with pool._watch_lock:
            pool._busy_since[1] = None
    finally:
        _engine.close()
        worker.close()


def test_rpg_retired_for_a_stall_comes_back_once_the_step_returns(out) -> None:
    bad = _Faulty(_evaluator(), mode="hang", after=3)
    engine, worker = _rpg_engine([_evaluator(), bad])
    try:
        move, _ = _go(engine, out, "e2e4", "go nodes 2000", 1, timeout=20)
        assert bad.entered.is_set()
        assert _legal_after("e2e4", move)
        assert worker.realized_search_path() != "rpg"
        assert wedge.wedged_earlier("#1") is not None
        # Still stuck: the next go stays on the classic path.
        move2, _ = _go(engine, out, "e2e4 e7e5", "go nodes 200", 2)
        assert _legal_after("e2e4 e7e5", move2)
        assert worker.realized_search_path() != "rpg"
        # An option applied while suspended must reach the pool when it returns.
        mode = 1 - worker._pucv_vloss_mode
        worker.set_pucv_vloss_mode(mode)
        bad.release.set()  # the step comes back without error
        suspended = worker._rpg_suspended
        assert suspended is not None
        pool: Any = suspended[0]
        assert _wait_for(lambda: pool._busy_since[1] is None and not pool._in_item[1])
        move3, _ = _go(engine, out, "e2e4 e7e5 g1f3", "go nodes 400", 3)
        assert _legal_after("e2e4 e7e5 g1f3", move3)
        assert worker.realized_search_path() == "rpg"
        assert worker.realized_rpg_vloss_mode() == (mode, mode)
        assert len(_lines(out, "multi-GPU RESTORED: root-parallel Gumbel device #1")) == 1
        assert "root-parallel Gumbel" not in worker.failed_pool_devices()
        assert wedge.wedged_earlier("#1") is None
        assert not any(m in out.text() for m in _UNSEARCHED), out.text()
    finally:
        bad.release.set()
        engine.close()
        worker.close()


def test_rpg_retired_for_a_raise_stays_retired(out) -> None:
    bad = _Faulty(_evaluator(), mode="hang_raise", after=3)
    engine, worker = _rpg_engine([_evaluator(), bad])
    try:
        _go(engine, out, "e2e4", "go nodes 2000", 1, timeout=20)
        assert worker.realized_search_path() != "rpg"
        bad.release.set()  # the stuck step now RAISES
        time.sleep(0.3)
        _go(engine, out, "e2e4 e7e5", "go nodes 200", 2)
        assert worker.realized_search_path() != "rpg"
        assert "root-parallel Gumbel" in worker.failed_pool_devices()
        assert not wedge.fault_recovered()
    finally:
        bad.release.set()
        engine.close()
        worker.close()


def test_rpg_flapping_device_is_readmitted_three_times_then_retired_for_good(out) -> None:
    from chess_anti_engine.uci.search import _RPG_STALL_READMIT_LIMIT

    assert _RPG_STALL_READMIT_LIMIT == 3
    bad = _Faulty(_evaluator(), mode="hang", after=3)
    engine, worker = _rpg_engine([_evaluator(), bad])
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1"]
    played: list[str] = []

    def go(spec: str, timeout: float = 20) -> None:
        played.append(moves[len(played)])
        move, _ = _go(engine, out, " ".join(played), spec, len(played), timeout=timeout)
        assert _legal_after(" ".join(played), move)

    try:
        for stall in range(1, 5):
            go("go nodes 2000")  # the group stalls during this search
            assert bad.entered.is_set()
            assert worker.realized_search_path() != "rpg", stall
            if stall <= 3:
                suspended = worker._rpg_suspended
                assert suspended is not None, stall
                pool: Any = suspended[0]
                bad.release.set()  # the step comes back without error
                assert _wait_for(lambda p=pool: p._busy_since[1] is None and not p._in_item[1])
                with bad._lock:
                    bad.after = 10**9  # healthy for the re-admitted search
                go("go nodes 400")
                assert worker.realized_search_path() == "rpg", stall
                assert len(_lines(out, "multi-GPU RESTORED: root-parallel Gumbel device #1")) == stall
                # Re-arm: the device stalls again a few batches into the next search.
                with bad._lock:
                    bad.after = bad.calls + 3
                    bad.entered = threading.Event()
                    bad.release = threading.Event()
        # The 4th stall: retired for good, and the note says why.
        assert worker._rpg_suspended is None
        assert worker._rpg_readmits == 3
        capped = _lines(out, "came back after 3 stalls this session, the most re-admitted")
        assert len(capped) == 1, out.text()
        assert "until the pool is rebuilt" in capped[0]
        bad.release.set()
        time.sleep(0.3)
        go("go nodes 200")
        assert worker.realized_search_path() != "rpg"
        assert len(_lines(out, "multi-GPU RESTORED: root-parallel Gumbel device #1")) == 3
        assert "root-parallel Gumbel" in worker.failed_pool_devices()
        assert not any(m in out.text() for m in _UNSEARCHED), out.text()
    finally:
        bad.release.set()
        engine.close()
        worker.close()


# --------------------------------------------------------------------------
# quit
# --------------------------------------------------------------------------

def test_quit_after_a_recovered_stall_says_so(capsys) -> None:
    wedge.mark_wedged(None, "device g1 call", device="g1")
    assert not wedge.fault_recovered()
    wedge.device_recovered("g1")
    assert wedge.fault_recovered()
    uci_main._announce_fault_exit(wedge.device_fault() or "", 0)
    assert "a device stalled this session and answered again" in capsys.readouterr().out
    wedge.note_device_fault("device g0 raised")
    assert not wedge.fault_recovered()
    uci_main._announce_fault_exit(wedge.device_fault() or "", 0)
    assert "a device failed this session" in capsys.readouterr().out
