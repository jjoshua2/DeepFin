"""Engine-owned threads must not outlive the test file that started them (#1794).

A test that builds a search worker, an engine or an evaluator wrapper and
never closes it leaves daemon threads (walkers, the deadline watchdog, a
coalescing submitter, a device-call runner, ...) alive for the rest of the
session. A later file's process-wide thread check then fails on them, and
whether it does depends on file order: #1793 was one such case, the #1794
census found ~20 more.

Two halves, landed together:

* `close_thread_owners` (`closing_owners` here) -- a fixture a file opts into (``pytestmark =
  pytest.mark.usefixtures("close_thread_owners")``): every engine object of
  the classes in `_OWNER_CLOSERS` built during a test is closed after it, in
  reverse order of construction, each close bounded and its errors swallowed
  (a test that closed it already loses nothing: every close is idempotent).
* `leaked_owned_threads` -- the guard `conftest.py` runs after every test
  FILE: an engine-owned thread (`OWNED_THREAD`) started during the file and
  still alive ten seconds after its last test is an error naming the thread
  and the test that started it. Only names the engine gives its own threads
  are checked, so library and test-made threads never trip it.
"""
from __future__ import annotations

import contextlib
import importlib
import re
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from tests import _thread_origin

#: Thread names the engine gives its own threads (and the engine's per-go
#: search thread, which is unnamed: Python names it ``Thread-N (_run_search)``).
#: Deliberately excluded: ``cudagraph-import-anchor`` (process-lifetime by
#: design), ``deepfin-exit-write`` / ``uci-late-stderr`` (bounded writers that
#: are abandoned by design when a stream blocks), ``deepfin-stdin`` /
#: ``deepfin-quit-guard`` (the UCI process's own lifetime threads),
#: ``uci-fresh-eval`` / ``uci-tb-fallback`` (bounded helpers the engine
#: abandons by design when they overrun their budget).
#: `tests/test_thread_owner_names.py` builds each owner and checks that the
#: threads it really starts match this pattern, so a rename cannot slip past.
OWNED_THREAD = re.compile(
    r"^(?:walker-\d+|rpg-group-\d+|pucv-gpu-\d+|device-call-.+|coalesce-submitter"
    r"|.+-hang-watchdog|uci-deadline-watchdog|uci-main-offload|cuda-owner-dispatcher"
    r"|ThreadedDispatcher|gil-delay-probe|uci-phase-deadline)$"
    r"|\(_run_search\)$"
)

#: How long after a file's last test its engine threads may take to exit. The
#: wait polls and returns as soon as they are gone, so a clean file pays
#: nothing; the bound only absorbs a slow exit on a loaded runner.
_EXIT_GRACE_S = 10.0


def owned_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.is_alive() and OWNED_THREAD.search(t.name)}


def leaked_owned_threads(before: set[threading.Thread], grace_s: float = _EXIT_GRACE_S) -> list[threading.Thread]:
    """Engine-owned threads alive now that were not alive in ``before``,
    after waiting up to ``grace_s`` for them to exit."""
    end = time.monotonic() + grace_s
    while True:
        leaked = sorted(owned_threads() - before, key=lambda t: t.name)
        if not leaked or time.monotonic() >= end:
            return leaked
        leaked[0].join(min(0.05, max(0.0, end - time.monotonic())))


def describe(threads: list[threading.Thread]) -> str:
    return _thread_origin.describe(threads)


# A hang watchdog's `stop()` only sets a flag its loop reads after each
# 10 s `time.sleep` (HANG_ABORT_POLL_S). One built without its own `sleep_fn`
# gets an Event's `wait` instead -- the same sleep, unless woken -- so the
# close below ends it at once.
_WAKE_ATTR = "_cae_test_owner_wake"


def _wakeable_kwargs(cls_name: str, owner: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    if cls_name == "BrokerHangWatchdog" and kwargs.get("sleep_fn") is None:
        wake = threading.Event()
        object.__setattr__(owner, _WAKE_ATTR, wake)
        return {**kwargs, "sleep_fn": wake.wait}
    return kwargs


def _stop_hang_watchdog(owner: Any) -> None:
    owner.stop()
    wake = getattr(owner, _WAKE_ATTR, None)
    if wake is not None:
        wake.set()
    thread = getattr(owner, "_thread", None)
    if thread is not None:
        thread.join(1.0)


def _close_trainer_writer(owner: Any) -> None:
    writer = getattr(owner, "writer", None)
    if writer is not None:
        writer.close()


# (module, class, how to close it). The close is called with a bound; every
# one of these is safe to call twice.
_OWNER_CLOSERS: tuple[tuple[str, str, Callable[[Any], object]], ...] = (
    ("chess_anti_engine.uci.engine", "Engine", lambda o: o.close()),
    ("chess_anti_engine.uci.search", "SearchWorker", lambda o: o.close()),
    ("chess_anti_engine.uci.walker_pool", "WalkerPool", lambda o: o.close()),
    ("chess_anti_engine.uci.root_parallel_gumbel", "RootParallelGumbelPool", lambda o: o.close()),
    ("chess_anti_engine.uci.multi_gpu_pucv_pool", "MultiGpuPucvPool", lambda o: o.close()),
    ("chess_anti_engine.uci.device_guard", "DeviceCallRunner", lambda o: o.close(1.0)),
    ("chess_anti_engine.uci.device_guard", "DegradingMultiGPUDispatcher", lambda o: o.close()),
    ("chess_anti_engine.inference_dispatcher", "BatchCoalescingDispatcher", lambda o: o.close()),
    ("chess_anti_engine.broker_hang", "BrokerHangWatchdog", _stop_hang_watchdog),
    ("chess_anti_engine.utils.gil_probe", "GilContentionProbe", lambda o: o.close()),
    # Not engine-owned and not guarded (its tensorboard writer thread is
    # unnamed), but a Trainer never closes its SummaryWriter: close it here.
    ("chess_anti_engine.train.trainer", "Trainer", _close_trainer_writer),
)

def closing_owners() -> Iterator[list[Any]]:
    """The body of conftest's `close_thread_owners` fixture: record every owner built during the test (by wrapping its class's
    ``__init__``) and close them all afterwards, newest first. Uses its own
    `MonkeyPatch`, so the test's own patches are untouched."""
    made: list[tuple[Any, Callable[[Any], object]]] = []
    patcher = pytest.MonkeyPatch()
    for module_name, class_name, closer in _OWNER_CLOSERS:
        module = importlib.import_module(module_name)
        cls = getattr(module, class_name, None)
        if cls is None:
            continue

        def recording_init(self: Any, *args: Any, _real: Any = cls.__init__, _name: str = class_name,
                           _closer: Callable[[Any], object] = closer, **kwargs: Any) -> None:
            _real(self, *args, **_wakeable_kwargs(_name, self, kwargs))
            if not any(o is self for o, _c in made):
                made.append((self, _closer))

        patcher.setattr(cls, "__init__", recording_init)
    try:
        yield [o for o, _c in made]
    finally:
        patcher.undo()  # constructors back first: a close must not record anything
        for owner, closer in reversed(made):
            with contextlib.suppress(Exception):
                closer(owner)
