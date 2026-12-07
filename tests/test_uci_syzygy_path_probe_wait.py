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
        assert "SyzygyPath: waiting up to 200 ms for an in-flight root tablebase probe" in text
        assert "info string error: SyzygyPath '/tb/new' NOT applied" in text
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


def test_a_probe_that_returns_within_the_bound_is_waited_for_then_the_tables_reload(
    engine, out, monkeypatch,
) -> None:
    probe = engine._tb_gate.reserve()
    assert probe is not None
    lock = _WriteLock(probe)
    monkeypatch.setattr(tb_root, "load", lock.load)
    threading.Timer(0.05, probe.set).start()
    t = _dispatch_in_thread(engine, "setoption name SyzygyPath value /tb/new")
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
    wait on, or be refused behind, an in-flight probe."""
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
        assert time.monotonic() - t0 < _BOUND_S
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
