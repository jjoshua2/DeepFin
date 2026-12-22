"""#1781: `setoption SyzygyPath` cannot wait unbounded behind an in-flight root probe.

Re-initialising (or freeing) the C table set takes its write lock, and a root
tablebase probe holds the read lock until it returns. A probe the engine gave
up on (the busy / watchdog answer's bounded table tier, the search's shortcut)
keeps running on its helper, so a `SyzygyPath` change sent right after waited
for it, on the command thread, with no bound: a probe that never returns left
every later command -- `isready` included -- unanswered.

The change now waits at most `_SYZYGY_PATH_PROBE_WAIT_S` for the engine's probe
gate, saying so. If the probe returns in time the tables are reloaded and no
new probe can start meanwhile (the gate is held). If not, the change is REFUSED
with an `info string error` line (also repeated before the next `readyok`); the
previous tables stay in use and the GUI can send the option again.

``tb_root.load`` is replaced by a fake that behaves like the C write lock: it
cannot finish while the in-flight probe has not returned.
"""
from __future__ import annotations

import shutil
import sys
import threading
import time
from types import SimpleNamespace

import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.uci import tb_root
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import parse_command
from tests.test_uci_deadline_watchdog import _Out, _worker

_BOUND_S = 0.2


@pytest.fixture
def out(monkeypatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


class _WriteLock:
    """`tb_root.load` as the C write lock sees it: each call
    blocks until ``probe_returned`` is set, then the load is refused (a fake
    path) -- what matters here is when, and whether, the call happens."""

    def __init__(self, probe_returned: threading.Event) -> None:
        self.probe_returned = probe_returned
        self.calls: list[tuple[str, float, bool]] = []

    def load(self, path: str, *, owner: object | None = None) -> object:
        del owner
        self.calls.append(("load", time.monotonic(), self.probe_returned.is_set()))
        assert self.probe_returned.wait(10), "a write-lock call outlived the test"
        raise tb_root.RootTablebaseError(f"fake tables at {path}")


@pytest.fixture(autouse=True)
def _unload_tables():
    """The screen tests load the real C table set: free it after each test."""
    yield
    tb_root.unload()


@pytest.fixture
def held_c(monkeypatch):
    """`test_uci_tb_shortcut_deadline`'s `held`: the real C module, with root
    probes that can be held (as a cold read sits in C)."""
    from tests.test_uci_tb_shortcut_deadline import _HeldC

    fake = _HeldC()
    monkeypatch.setattr(tb_root, "_tb_ext", fake)
    yield fake
    fake.release.set()


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(engine_module, "_SYZYGY_PATH_PROBE_WAIT_S", _BOUND_S, raising=False)
    eng = Engine(_worker(), options=EngineOptions())
    try:
        yield eng
    finally:
        eng.close()


def _dispatch_in_thread(engine: Engine, line: str) -> threading.Thread:
    t = threading.Thread(target=engine.dispatch, args=(parse_command(line),), daemon=True)
    t.start()
    return t


def test_a_probe_that_never_returns_refuses_the_change_within_the_bound(engine, out, monkeypatch) -> None:
    probe = engine._tb_gate.reserve()  # an abandoned helper's probe, still in C
    assert probe is not None
    lock = _WriteLock(probe)
    monkeypatch.setattr(tb_root, "load", lock.load)
    try:
        t0 = time.monotonic()
        t = _dispatch_in_thread(engine, "setoption name SyzygyPath value /tb/new")
        t.join(3.0)
        assert not t.is_alive(), "setoption SyzygyPath is stuck behind the in-flight probe"
        assert time.monotonic() - t0 < _BOUND_S + 1.0
        assert lock.calls == [], "the tables were re-initialised under a live probe"
        text = out.text()
        assert "SyzygyPath: waiting up to 200 ms for an in-flight tablebase look-up" in text
        assert "info string error: SyzygyPath '/tb/new' NOT applied: a root tablebase probe has not returned" in text
        assert engine._options.syzygy_path == ""  # the previous value, unchanged
        # Repeated once before the next readyok, for GUIs that log only that exchange.
        engine.dispatch(parse_command("isready"))
        engine.dispatch(parse_command("isready"))
        lines = out.text().splitlines()
        refusals = [i for i, ln in enumerate(lines) if "NOT applied" in ln]
        readyoks = [i for i, ln in enumerate(lines) if ln == "readyok"]
        assert len(refusals) == 2, lines
        assert refusals[1] < readyoks[0] < readyoks[1]
    finally:
        probe.set()
    # The probe returned: the same option sent again is applied at once.
    engine.dispatch(parse_command("setoption name SyzygyPath value /tb/new"))
    assert [c[0] for c in lock.calls] == ["load"]
    assert engine._options.syzygy_path == "/tb/new"
    # ... and the next readyok no longer repeats the superseded refusal (#1838
    # review: it said NOT applied while the new path was in use).
    mark = len(out.text().splitlines())
    engine.dispatch(parse_command("isready"))
    after = out.text().splitlines()[mark:]
    assert after[-1] == "readyok"
    assert not [ln for ln in after if "NOT applied" in ln], after


def test_a_later_applied_change_drops_the_pending_refusal(engine, out, monkeypatch) -> None:
    """#1838 review: refused, the probe returns, the same option is sent again
    and applied -- with no `isready` in between. The next `readyok` must not
    be preceded by the superseded `NOT applied` line."""
    probe = engine._tb_gate.reserve()
    assert probe is not None
    lock = _WriteLock(probe)
    monkeypatch.setattr(tb_root, "load", lock.load)
    try:
        engine.dispatch(parse_command("setoption name SyzygyPath value /tb/new"))
        assert "NOT applied" in out.text()
    finally:
        probe.set()
    engine.dispatch(parse_command("setoption name SyzygyPath value /tb/new"))
    assert engine._options.syzygy_path == "/tb/new"
    mark = len(out.text().splitlines())
    engine.dispatch(parse_command("isready"))
    after = out.text().splitlines()[mark:]
    assert after[-1] == "readyok"
    assert not [ln for ln in after if "NOT applied" in ln], after


def _watch_wait(monkeypatch, done: threading.Event) -> threading.Event:
    """Keep the lookup in flight until dispatch actually waits for it."""
    waiting = threading.Event()
    original = done.wait

    def wait(timeout=None):
        if timeout is not None and timeout > 0:
            waiting.set()
        return original(timeout)

    monkeypatch.setattr(done, "wait", wait)
    return waiting


def test_a_probe_that_returns_within_the_bound_is_waited_for_then_the_tables_reload(
    engine, out, monkeypatch,
) -> None:
    probe = engine._tb_gate.reserve()
    assert probe is not None
    lock = _WriteLock(probe)
    monkeypatch.setattr(tb_root, "load", lock.load)
    waiting = _watch_wait(monkeypatch, probe)
    t = _dispatch_in_thread(engine, "setoption name SyzygyPath value /tb/new")
    try:
        assert waiting.wait(3.0), "setoption never waited for the probe"
    finally:
        probe.set()
        t.join(3.0)
    assert not t.is_alive()
    assert len(lock.calls) == 1
    assert lock.calls[0][2], "the load started before the in-flight probe returned"
    assert engine._options.syzygy_path == "/tb/new"
    text = out.text()
    assert "SyzygyPath: waiting up to 200 ms" in text
    assert "NOT applied" not in text
    # While the reload ran it held the gate; afterwards it reads as before:
    # the probe that returned, not a reservation of its own.
    assert not engine._tb_gate.pending()
    assert engine._tb_gate.done is probe


def test_no_probe_in_flight_means_no_wait_and_no_note(engine, out, monkeypatch) -> None:
    done = threading.Event()
    done.set()
    lock = _WriteLock(done)
    monkeypatch.setattr(tb_root, "load", lock.load)
    engine.dispatch(parse_command("setoption name SyzygyPath value /tb/new"))
    assert len(lock.calls) == 1
    assert "waiting up to" not in out.text()
    assert engine._tb_gate.done is None  # no probe reserved, as before the change


def test_the_same_path_again_keeps_the_tables_and_never_waits(engine, out, monkeypatch) -> None:
    """The same path again keeps the loaded set (no write lock): it must not
    wait on, or be refused behind, an in-flight probe. A wait would last the
    whole budget, set here far above what the process itself can stall: one full
    garbage collection in a long test session takes longer than ``_BOUND_S``."""
    monkeypatch.setattr(engine_module, "_SYZYGY_PATH_PROBE_WAIT_S", 30.0)
    monkeypatch.setattr(tb_root, "changes_tables", lambda _path: False)
    probe = engine._tb_gate.reserve()
    assert probe is not None
    calls: list[str] = []

    def load(path: str, **_kwargs: object) -> object:
        calls.append(path)
        raise tb_root.RootTablebaseError("fake")

    monkeypatch.setattr(tb_root, "load", load)
    try:
        t0 = time.monotonic()
        engine.dispatch(parse_command("setoption name SyzygyPath value /tb/same"))
        assert time.monotonic() - t0 < 15.0
        assert calls == ["/tb/same"]
        assert "waiting up to" not in out.text()
    finally:
        probe.set()


def test_clearing_the_path_also_waits_for_the_probe(engine, out) -> None:
    """`SyzygyPath <empty>` frees the C set, which takes the same write lock."""
    engine._options.syzygy_path = "/tb/old"
    engine._tb_generation = -1  # this engine holds a loaded set (never a real generation)
    probe = engine._tb_gate.reserve()
    assert probe is not None
    try:
        t = _dispatch_in_thread(engine, "setoption name SyzygyPath value <empty>")
        t.join(3.0)
        assert not t.is_alive()
        assert "info string error: SyzygyPath '' NOT applied" in out.text()
        assert engine._options.syzygy_path == "/tb/old"
    finally:
        probe.set()


def test_a_quit_queued_behind_the_wait_ends_it_at_once(engine, out, monkeypatch) -> None:
    """A `quit` read while the change waits (`Engine.quit_waiting`, set by the
    main loop from its stdin feed) ends the wait instead of stacking behind
    the whole budget before the exit."""
    monkeypatch.setattr(engine_module, "_SYZYGY_PATH_PROBE_WAIT_S", 5.0)
    probe = engine._tb_gate.reserve()
    assert probe is not None
    quit_read = threading.Event()
    engine.quit_waiting = quit_read.is_set
    try:
        t = _dispatch_in_thread(engine, "setoption name SyzygyPath value /tb/new")
        time.sleep(0.1)
        t0 = time.monotonic()
        quit_read.set()
        t.join(3.0)
        assert not t.is_alive()
        assert time.monotonic() - t0 < 1.0  # not the 5 s budget
        assert "NOT applied: a quit arrived while it waited" in out.text()
        assert engine._options.syzygy_path == ""
    finally:
        probe.set()


def test_the_stdin_feed_reports_a_quit_before_it_is_consumed() -> None:
    from chess_anti_engine.uci.__main__ import _StdinFeed

    feed = _StdinFeed(iter(["isready\n", "quit\n"]))
    deadline = time.monotonic() + 5
    while not feed.quit_waiting() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert feed.quit_waiting()
    lines = iter(feed)  # ends at `quit` only in the main loop (it breaks there): take two
    assert [next(lines)[0].strip(), next(lines)[0].strip()] == ["isready", "quit"]
    feed.arm_quit_guard()


def test_the_main_loop_hands_the_engine_its_quit_probe(monkeypatch) -> None:
    """The consumer receives it: `main` binds `Engine.quit_waiting` to its
    stdin feed before dispatching a command."""
    from chess_anti_engine.uci import __main__ as uci_main

    seen: list[object] = []
    eng = Engine(_worker(), options=EngineOptions())
    real_dispatch = eng.dispatch

    def dispatch(cmd):
        seen.append(eng.quit_waiting)
        return real_dispatch(cmd)

    monkeypatch.setattr(eng, "dispatch", dispatch)
    monkeypatch.setattr(eng, "warmup_search", lambda: None)
    monkeypatch.setattr(uci_main, "_println", lambda line, *_a, **_k: True)
    monkeypatch.setattr(uci_main, "_configure_logging", lambda _level: None)
    monkeypatch.setattr(sys, "argv", ["deepfin", "--checkpoint", "dummy"])
    monkeypatch.setattr(sys, "stdin", iter(["isready\n", "quit\n"]))
    monkeypatch.setattr(uci_main, "_pick_device", lambda _device: "cpu")
    monkeypatch.setattr(uci_main, "_resolve_multi_gpu_startup", lambda *_args: (False, False, False))
    monkeypatch.setattr(uci_main, "_startup_engine_options", lambda *_args, **_kwargs: SimpleNamespace(
        eval_cache_entries=0, max_batch=1, vl_gather=1,
        use_multi_gpu_pucv=False, search_parallel="pucv",
        search_walkers=1, leaf_gather=1,
    ))
    monkeypatch.setattr(uci_main, "_load_models", lambda *_args: [SimpleNamespace()])
    monkeypatch.setattr(uci_main, "_make_evaluator_factory", lambda *_args, **_kwargs: lambda *_a, **_k: object())
    monkeypatch.setattr(uci_main, "_engine_search_kwargs", lambda _args: {})
    monkeypatch.setattr(uci_main, "_build_engine", lambda **_kwargs: eng)
    monkeypatch.setattr(uci_main, "_hard_exit", lambda _rc: None)
    try:
        assert uci_main.main() == 0
    finally:
        eng.close()
    assert seen, "main dispatched nothing"
    probe = seen[0]
    assert callable(probe)
    assert isinstance(getattr(probe, "__self__", None), uci_main._StdinFeed)


# -- the give-up screen's look-ups: a second reader under the C read lock -----


def _screen_mid_lookup(held_c, monkeypatch):
    """An engine on the real fixture tables whose give-up screen (#1795) sits
    inside a child look-up -- as a cold read sits in C holding the table
    set's read lock -- after the root probe it was started beside returned
    and the probe gate reads free (the reviewer's construction)."""
    from tests.test_uci_tb_shortcut_deadline import _HANG, _blocking_status, _child_fen, _give_up
    from tests.test_uci_tb_shortcut_deadline import _engine as tb_engine

    eng, worker = tb_engine()
    reached, release = _blocking_status(monkeypatch, _child_fen(_HANG, "c1c3"))
    held_c.hold.set()
    screen = _give_up(worker, _HANG, wait=False)
    assert reached.wait(5)
    held_c.release.set()
    deadline = time.monotonic() + 5
    while eng._tb_gate.pending() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not eng._tb_gate.pending()
    assert not screen.done.is_set()
    return eng, screen, release


def _recording_load(monkeypatch, screen) -> list[bool]:
    """`tb_root.load` wrapped: records, per call, whether the screen had
    ended -- the C write lock would wait for a look-up still in C."""
    seen: list[bool] = []
    real = tb_root.load

    def load(path, **kwargs):
        seen.append(screen.done.is_set())
        return real(path, **kwargs)

    monkeypatch.setattr(tb_root, "load", load)
    return seen


def test_a_screen_stuck_mid_lookup_refuses_the_change_within_the_bound(
    held_c, out, monkeypatch, tmp_path,
) -> None:
    from tests.test_uci_tb_shortcut_deadline import FIXTURE

    monkeypatch.setattr(engine_module, "_SYZYGY_PATH_PROBE_WAIT_S", _BOUND_S)
    eng, screen, release = _screen_mid_lookup(held_c, monkeypatch)
    other = tmp_path / "tables"
    shutil.copytree(FIXTURE, other)
    loads = _recording_load(monkeypatch, screen)
    try:
        t0 = time.monotonic()
        t = _dispatch_in_thread(eng, f"setoption name SyzygyPath value {other}")
        t.join(3.0)
        assert not t.is_alive(), "setoption SyzygyPath is stuck behind the screen's look-up"
        assert time.monotonic() - t0 < _BOUND_S + 1.0
        assert loads == [], "the tables were re-initialised under a live screen look-up"
        text = out.text()
        assert "SyzygyPath: waiting up to 200 ms for an in-flight tablebase look-up" in text
        assert "NOT applied: a tablebase screen look-up has not returned" in text
        assert eng._options.syzygy_path == str(FIXTURE)  # kept
        assert not eng._tb_gate.pending()  # the reservation was withdrawn
    finally:
        release.set()
    assert screen.done.wait(5)
    # The look-up ended: the same option sent again is applied.
    eng.dispatch(parse_command(f"setoption name SyzygyPath value {other}"))
    assert loads == [True]
    assert eng._options.syzygy_path == str(other)
    eng.close()


def test_a_screen_that_ends_within_the_bound_is_waited_for_then_the_tables_reload(
    held_c, out, monkeypatch, tmp_path,
) -> None:
    from tests.test_uci_tb_shortcut_deadline import FIXTURE

    monkeypatch.setattr(engine_module, "_SYZYGY_PATH_PROBE_WAIT_S", 2.0)
    eng, screen, release = _screen_mid_lookup(held_c, monkeypatch)
    other = tmp_path / "tables"
    shutil.copytree(FIXTURE, other)
    loads = _recording_load(monkeypatch, screen)
    waiting = _watch_wait(monkeypatch, screen.done)
    try:
        t = _dispatch_in_thread(eng, f"setoption name SyzygyPath value {other}")
        assert waiting.wait(3.0), "setoption never waited for the screen"
        release.set()
        t.join(5.0)
        assert not t.is_alive()
        assert loads == [True], "the load started while the screen was mid look-up"
        assert "NOT applied" not in out.text()
        assert eng._options.syzygy_path == str(other)
    finally:
        release.set()
        eng.close()
