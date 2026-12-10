"""The engine process's cyclic garbage collector: never on a move's clock.

CPython's collector runs whenever its allocation counters say so -- inside a
timed `go` as readily as anywhere. A full (generation-2) collection walks
every tracked object; in a real engine process that heap is the start-up heap
(model, tables, imports: 180k-390k objects on CPU), and its collections took
82-264 ms (#1892 review). So, once start-up is done (`settle_after_startup`,
called by `__main__`'s build thread after the search-path warmup, before
`ready_at`, so before any go's clock can start):

- one full collection, then `gc.freeze()`: the start-up heap moves to the
  permanent generation, which no later collection walks;
- `gc.disable()`: no automatic collection of any generation from then on;
- `collect_off_clock` at `isready` with the worker free -- the one command a
  GUI must wait out (`readyok`) before it may start a clock. Not at
  `ucinewgame`: a GUI may send `position` + `go` straight after it, and that
  go would wait behind the collection and be charged for it.

Only the engine process installs this; an in-process `Engine` (the tests)
leaves the collector alone, and `collect_off_clock` is then a no-op.
"""
from __future__ import annotations

import gc
import threading
import time

_lock = threading.Lock()
_settled = False


def settle_after_startup() -> None:
    """Collect, freeze the start-up heap, and stop automatic collection.
    Once per process; later calls do nothing."""
    global _settled
    with _lock:
        if _settled:
            return
        gc.collect()
        gc.freeze()
        gc.disable()
        _settled = True


def is_settled() -> bool:
    return _settled


def collect_off_clock() -> tuple[int, float] | None:
    """A full collection of everything allocated since start-up (the frozen
    heap is not walked): ``(objects collected, milliseconds)``, or None when
    the policy is not installed (automatic collection is still on)."""
    if not _settled:
        return None
    t0 = time.perf_counter()
    found = gc.collect()
    return found, 1000.0 * (time.perf_counter() - t0)
