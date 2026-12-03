"""Host time the engine itself was frozen, so a host stall is not a device stall.

The stuck-device watches (``multi_gpu_pucv_pool``, ``root_parallel_gumbel``,
``device_guard``) time a device call on the HOST: from its submission to its
completion on the worker thread. A process-wide freeze -- a full GC or another
thread holding the GIL, the WSL2 VM or a CPU-quota cgroup descheduled, swap --
stops the worker AND the watcher together, and the frozen time then reads as
device time. Under the short thresholds (1 s: the job is stopped, or a survivor
sits idle) one such freeze dropped a healthy device (#1706).

The watcher can see the freeze: its own timed poll wakes late. Every watch's
timed wait reports through :func:`timed_wait`; the lateness beyond
``_WAKE_SLACK_S`` is kept as a FROZEN interval (overlapping intervals from two
watchers are merged, so one freeze counts once). A short-window stall verdict
then subtracts the frozen time inside the call (:func:`verdict_elapsed`), at
most ``_MAX_FORGIVEN_S``.

A late wake is read as frozen whatever delayed it -- including GIL contention
from the engine's own Python threads, which delays the watcher without freezing
the device. The cap is then the only bound: a call is abandoned at the latest
after its limit + ``_MAX_FORGIVEN_S`` + one watcher wake-up (itself late under
contention). Measured on a CPU host, limit 1 s, a GIL-free call that never
returns: 1.003 s in a quiet interpreter, 1.55-1.64 s beside 4 GIL-busy threads,
3.09-3.34 s beside 16 (before this module: 1.00, 1.00-1.04, 1.09-1.82 s). A call
that holds the GIL X s and then wedges: about min(X + 1, max(X, 3)) s.

What it does not change: a call that is slow while the watcher runs on time
(a device that really stopped answering, one transiently slow, or a device
RUNNER thread starved of CPU while the watcher is not -- the common shape under
heavy host load) is timed exactly as before, and the mid-search threshold
(>= 5 s) is not discounted. A watcher that cannot run at all (a call holding the
GIL forever) could never detect anything, before or after.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable

# A timed wait that wakes this much after its timeout is ordinary scheduling
# latency (one GIL switch interval), not a freeze: not counted.
_WAKE_SLACK_S = 0.005
# At most this much frozen time is forgiven to one call: a device wedged while
# the watchers are delayed (a frozen host, or GIL contention) is still abandoned
# after limit + this + one watcher wake-up of wall time. An absolute cap, not a
# multiple of the limit: the stop threshold can be 0.25 s, and a 1.5 s freeze
# must not drop a device there either.
_MAX_FORGIVEN_S = 2.0
# Frozen intervals kept (merged, newest last). A call older than the oldest
# kept interval is only forgiven the freezes still kept: never more.
_KEPT_INTERVALS = 256

_lock = threading.Lock()
_frozen: deque[tuple[float, float]] = deque(maxlen=_KEPT_INTERVALS)


def note_late_wake(started: float, timeout: float, now: float) -> None:
    """A watcher's wait of ``timeout`` begun at ``started`` returned at
    ``now``: the time past its timeout and the slack was frozen."""
    begin = started + timeout + _WAKE_SLACK_S
    if now <= begin:
        return
    end = now
    with _lock:
        # Merge every kept interval it overlaps (two watchers report one freeze).
        keep = []
        for b, e in _frozen:
            if b <= end and begin <= e:
                begin, end = min(begin, b), max(end, e)
            else:
                keep.append((b, e))
        keep.append((begin, end))
        _frozen.clear()
        _frozen.extend(sorted(keep)[-_KEPT_INTERVALS:])


def timed_wait(wait: Callable[[float], bool], timeout: float) -> bool:
    """``wait(timeout)`` (an ``Event.wait`` / ``Condition.wait``) that reports
    a wake-up later than its timeout; returns what ``wait`` returned. Checked
    whatever it returned: a notify that lands just after a freeze still woke
    the watcher late."""
    started = time.monotonic()
    woke = wait(timeout)
    note_late_wake(started, timeout, time.monotonic())
    return woke


def frozen_between(since: float, now: float) -> float:
    """Host-frozen seconds seen by any watcher inside ``[since, now]``."""
    total = 0.0
    with _lock:
        for begin, end in _frozen:  # at most _KEPT_INTERVALS; two watchers may append out of order
            total += max(0.0, min(end, now) - max(begin, since))
    return total


def verdict_elapsed(since: float, now: float) -> float:
    """Seconds a device call begun at ``since`` counts against a SHORT limit
    at ``now``: wall time less the host-frozen time inside it, at most
    ``_MAX_FORGIVEN_S`` forgiven."""
    return (now - since) - min(frozen_between(since, now), _MAX_FORGIVEN_S)
