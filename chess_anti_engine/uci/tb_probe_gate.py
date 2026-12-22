"""At most one root tablebase probe in flight per engine (#1775, #1789, #1781).

A root probe (the C ``probe_root``: a DTZ probe per legal move) can take tens
of milliseconds on cold 6-man tables and cannot be interrupted once inside C.
Two callers run it on a helper thread and give up waiting at a bound:

* the busy / watchdog answer's table tier (``Engine._bounded_tb_probe``, #1775);
* the search's own root shortcut (``SearchWorker._try_tb_shortcut``, #1789).

A helper they gave up on is abandoned: it holds no evaluator and no engine
lock, and ends when its probe returns. Both reserve through ONE gate per engine
(the engine hands its gate to its worker): while the last reserved probe has
not returned, the next caller skips the table instead of starting another
helper -- so helpers cannot pile up across gos, and the search's shortcut never
waits on the C root-probe mutex behind an abandoned fallback probe (#1781).
"Returned" is the probe's own event, set in its ``finally``, not the thread's
``is_alive()``: a helper that answered is still alive for a moment while its
thread exits.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

#: Thread name of the search shortcut's helper (`run_bounded`).
SHORTCUT_THREAD_NAME = "uci-tb-shortcut"
#: How often a bounded wait looks at the stop event.
_STOP_POLL_S = 0.002


class TbProbeGate:
    """The check-and-reserve of one engine's root table probes."""

    def __init__(self) -> None:
        # Set once the last reserved probe returned; None before the first.
        self.done: threading.Event | None = None
        self._lock = threading.Lock()

    def pending(self) -> bool:
        """The last reserved probe has not returned (it may hold the C
        root-probe mutex)."""
        last = self.done
        return last is not None and not last.is_set()

    def reserve(self) -> threading.Event | None:
        """None while a probe is pending; else a fresh unset event, already
        installed as `done`, which the caller sets once its probe has returned
        (or failed to start). Atomic: two racing callers cannot both pass."""
        done = threading.Event()
        with self._lock:
            if self.pending():
                return None
            self.done = done
        return done

    def withdraw(self, done: threading.Event, previous: threading.Event | None) -> None:
        """End a reservation that ran no probe (a `SyzygyPath` change held the
        gate so no probe could start under the table write lock, #1781): set
        ``done`` and, if it is still the last reservation, put back
        ``previous`` (None or an already-returned probe), so the gate reads as
        it did before -- "no probe reserved" stays observable."""
        done.set()
        with self._lock:
            if self.done is done and (previous is None or previous.is_set()):
                self.done = previous

    def run_bounded(
        self, probe: Callable[[], Any], limit_s: float | None, *,
        stop: threading.Event | None = None, name: str = SHORTCUT_THREAD_NAME,
    ) -> tuple[str, Any]:
        """Run ``probe()`` on a reserved daemon helper and wait for it.

        Returns ``(status, value)``:

        * ``("done", result)`` -- it returned in time (an exception it raised
          is re-raised here instead);
        * ``("skipped_pending", None)`` -- an earlier probe is still running;
          nothing was started;
        * ``("timeout", None)`` -- ``limit_s`` has passed (None: no limit), also
          when ``stop`` is set by now: the go's own deadline timer sets it too,
          always after the limit, and a waiter that looks late finds both;
        * ``("stopped", None)`` -- ``stop`` was set within the limit;
        * ``("no_thread", None)`` -- no thread could be started.

        A helper given up on is abandoned and keeps the reservation until its
        probe returns.
        """
        done = self.reserve()
        if done is None:
            return "skipped_pending", None
        box: dict[str, Any] = {}

        def run() -> None:
            try:
                box["value"] = probe()
            except BaseException as exc:  # handed to the caller, never lost
                box["exc"] = exc
            finally:
                done.set()

        try:
            threading.Thread(target=run, daemon=True, name=name).start()
        except Exception:  # no thread to be had: no table answer, not a raise
            done.set()
            return "no_thread", None
        except BaseException:  # KeyboardInterrupt and the like: released, re-raised
            done.set()
            raise
        end = None if limit_s is None else time.monotonic() + max(0.0, limit_s)
        while True:
            wait_s = _STOP_POLL_S if end is None else min(_STOP_POLL_S, max(0.0, end - time.monotonic()))
            if done.wait(wait_s):
                break
            stopped = stop is not None and stop.is_set()  # read before the clock: set after the limit, it is no `stopped`
            if end is not None and time.monotonic() >= end:
                return "timeout", None
            if stopped:
                return "stopped", None
        if "exc" in box:
            raise box["exc"]
        return "done", box.get("value")
