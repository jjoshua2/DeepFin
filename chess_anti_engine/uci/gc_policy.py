"""The engine process's cyclic garbage collector: kept off a move's clock, and
bounded when it cannot be.

CPython's collector runs whenever its allocation counters say so -- inside a
timed `go` as readily as anywhere. A full (generation-2) collection walks
every tracked object; in a real engine process that heap is the start-up heap
(model, tables, imports: 180k-390k objects on CPU), and its collections took
82-264 ms (#1892 review). So, once start-up is done (`settle_after_startup`,
called by `__main__`'s build thread after the search-path warmup, before
`ready_at`, so before any go's clock can start):

- one full collection, then `gc.freeze()`: the start-up heap moves to the
  permanent generation, which no later collection walks. A full collection
  after the freeze took 0.1-0.4 ms on all four search paths, against
  78-676 ms before it (#1897 review);
- automatic collection stays ON, with the generation-0 threshold raised from
  CPython's 2,000 to `THRESHOLDS` [0] = 20,000 net new container objects. A
  collection still bounds any source of cycles -- an analysis GUI that never
  sends an `isready` with the worker free, or a path these CPU measurements
  do not cover -- and when one runs during a go it walks at most about
  20,000 young objects: 1-1.5 ms measured for 20,000 garbage objects on this
  CPU (a generation-0 collection of 100,000 took 6.5 ms). (#1897 review: the
  earlier `gc.disable()` bounded nothing);
- `collect_off_clock` at `isready` with the worker free -- the one command a
  GUI must wait out (`readyok`) before it may start a clock -- also resets
  the counters, so steady play with an `isready` per game rarely reaches the
  threshold at all. It is opportunistic, not guaranteed: an `isready` that
  arrives while a search thread is still winding down skips it -- after a
  bestmove, and also at a game boundary when a time-pressure fallback thread
  outlived `ucinewgame` (#1897 review saw 2-5 of 7 boundary `isready` calls
  skip, and a bare `isready` after a bestmove collect only 4-51 of 60 times).
  The threshold is the bound; the `isready` collection is the cheap path.
  Not at `ucinewgame`: a GUI may send `position` + `go` straight after it,
  and that go would wait behind the collection and be charged for it.

Only a process started AS the engine (`__main__.main` with ``exit_process``:
``deepfin``, ``python -m chess_anti_engine.uci``) installs this, and says so at
start-up (`status_line`, required by ``deepfin --selfcheck``). It leaves
through `__main__.leave_process`, never finalizing, so the frozen heap is
never torn down. A program that runs the entry in its own interpreter and gets
control back (`scripts/closed_actor_uci.py`, tests), and an `Engine` built
in-process, keep their collector as it was; `collect_off_clock` is then a
no-op. (Frozen there, that interpreter's own finalization would never reach
the start-up heap: a finalizer made before the freeze would not run.)
"""
from __future__ import annotations

import gc
import threading
import time

# (generation 0, 1, 2) thresholds once settled: generation 0 raised tenfold;
# generations 1 and 2 keep CPython's multipliers.
THRESHOLDS: tuple[int, int, int] = (20_000, 10, 10)
# The start-up line's prefix; `selfcheck.check_uci` requires it.
STATUS_PREFIX = "info string gc policy:"

_lock = threading.Lock()
_settled = False
_startup_ms = 0.0


def settle_after_startup() -> None:
    """Collect, freeze the start-up heap, and raise the automatic thresholds.
    Once per process; later calls do nothing."""
    global _settled, _startup_ms
    with _lock:
        if _settled:
            return
        t0 = time.perf_counter()
        gc.collect()
        gc.freeze()
        _startup_ms = 1000.0 * (time.perf_counter() - t0)
        gc.set_threshold(*THRESHOLDS)
        gc.enable()
        _settled = True


def status_line() -> str:
    """The start-up line that shows the policy is installed, from the
    collector's own state (not from what was asked of it)."""
    t0, t1, t2 = gc.get_threshold()
    return (f"{STATUS_PREFIX} start-up heap frozen ({gc.get_freeze_count()} objects, "
            f"collected in {_startup_ms:.0f} ms); automatic collection "
            f"{'on' if gc.isenabled() else 'OFF'}, thresholds {t0}/{t1}/{t2}; "
            "isready collects with the worker free")


def collect_off_clock() -> tuple[int, float] | None:
    """A full collection of everything allocated since start-up (the frozen
    heap is not walked): ``(objects collected, milliseconds)``, or None when
    the policy is not installed."""
    if not _settled:
        return None
    t0 = time.perf_counter()
    found = gc.collect()
    return found, 1000.0 * (time.perf_counter() - t0)
