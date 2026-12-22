"""#1789, measure first: under UCI ``debug on`` the search's root tablebase
shortcut prints one ``debug: tb_shortcut`` line per call that reached the C
root entry -- outcome, men, wall ms, the C entry's root-lock wait and probe
time, Fathom's WDL / DTZ table look-ups (recursive ones included) and the
probing thread's major page faults -- before the answer's own info line and
bestmove. Nothing changes in what the shortcut answers.

Table-free (a scripted C stand-in, as ``tests/test_uci_tb_root_c.py``), plus
the real C timing entry and the committed 3-man fixture, so all of it runs in CI.
"""
from __future__ import annotations

import contextlib
import os
import re
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.tb import _tb_ext
from chess_anti_engine.uci import tb_leaf, tb_root
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import CmdSetOption, parse_command, set_uci_debug
from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.tb_probe_gate import SHORTCUT_THREAD_NAME
from tests.test_uci_compliance_p2 import _go, _Out, _tiny_worker
from tests.test_uci_tb_root_c import _C_BEST, _KRK_FEN, _c_rows, _FakeCExt

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "syzygy_3man"
_LINE = "info string debug: tb_shortcut "
_LOCK_NS, _PROBE_NS, _WDL, _DTZ, _FAULTS = 2_000_000, 7_250_000, 17, 239, 5


# How long a held probe (`_TimedFakeCExt.hold`) waits for its release before
# returning anyway, so a test that fails before releasing it ends.
_HOLD_CAP_S = 10.0


class _TimedFakeCExt(_FakeCExt):
    """The scripted C module, with the timing entry and an optional refusal.

    ``hold``: when set to an Event, a root probe blocks until the test sets it
    (at most `_HOLD_CAP_S`) -- a probe that outlasts the go whatever the
    runner's speed, where a fixed sleep outlasts it only if the go started on
    time. ``started`` / ``started_at``: the probes that began and
    when the last one did (`time.monotonic()`); ``threads``: the thread each
    ran on (the shortcut's helper, which also writes its late line)."""

    def __init__(self) -> None:
        super().__init__(_c_rows)
        self.refuse = False
        self.raise_error = False
        self.hold: threading.Event | None = None
        self.started = 0
        self.started_at = 0.0
        self.threads: list[threading.Thread] = []  # the thread of each probe
        self.returned = 0

    def last_root_probe_stats(self) -> tuple[int, int, int, int, int]:
        return _LOCK_NS, _PROBE_NS, _WDL, _DTZ, _FAULTS

    def probe_root_fen(self, fen: str, has_repeated: bool = False, use_rule50: bool = True):
        if self.refuse:
            self.root_calls.append(fen)
            raise ValueError("not a legal chess position")
        if self.raise_error:
            self.root_calls.append(fen)
            raise RuntimeError("prober broke")
        self.started += 1
        self.started_at = time.monotonic()
        self.threads.append(threading.current_thread())
        if self.hold is not None:
            self.hold.wait(_HOLD_CAP_S)
        rows = super().probe_root_fen(fen, has_repeated, use_rule50)
        self.returned += 1
        return rows


@pytest.fixture
def capture(monkeypatch) -> _Out:
    out = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=out, stderr=sys.stderr))
    return out


@pytest.fixture
def timed_c(monkeypatch) -> _TimedFakeCExt:
    fake = _TimedFakeCExt()
    monkeypatch.setattr(tb_root, "_tb_ext", fake)
    monkeypatch.setattr(tb_leaf, "_tb_ext", fake)
    return fake


@pytest.fixture(autouse=True)
def _debug_off_after() -> Iterator[None]:
    yield
    set_uci_debug(False)
    tb_root.unload()


def _engine() -> tuple[Engine, SearchWorker]:
    worker = _tiny_worker()
    return Engine(worker), worker


# A slow probe at a clock long against load: `go movetime 1000` at
# MoveOverheadMs 30 leaves a 970 ms deadline. The probe is held until the go
# has answered (`_TimedFakeCExt.hold`), so it outlasts the shortcut's limit
# (at most the deadline) by construction, and the search may start up to
# ~900 ms late and still find time left for the shortcut. At `movetime 150`
# (120 ms) with a fixed 0.5 s probe, CI's serial phase twice started the
# search ~270 ms after the go (#1844, shard 7): the shortcut found nothing
# left (`outcome=no_time root_probes=0`), never probed, and the watchdog
# answered `first_legal`.
_SLOW_PROBE_MOVETIME_MS = 1000


def _stall_search_start(worker: SearchWorker, seconds: float) -> None:
    """Load, made deterministic: the search thread loses ``seconds`` as it
    enters `SearchWorker.run` -- after the queued-go gate and the watchdog's
    arming, before the root shortcut -- while the go's deadline (the real
    monotonic clock) keeps running: where CI lost its ~270 ms."""
    if not seconds:
        return
    real_run = worker.run

    def run(*args: Any, **kwargs: Any) -> Any:
        time.sleep(seconds)
        return real_run(*args, **kwargs)

    setattr(worker, "run", run)


def _assert_the_shortcut_gave_way(out_lines: list[str]) -> None:
    """The path under test was entered: before the go's bestmove, the root
    shortcut's own line says it started its probe and gave way at its limit
    (``outcome=timeout``, its probe not yet back). A go whose clock was spent before
    the shortcut began reports ``outcome=no_time root_probes=0`` -- late, on
    stderr -- and is answered by the watchdog's `first_legal`, while a later
    root probe by the search itself can still reach the fake prober."""
    best = next((i for i, ln in enumerate(out_lines) if ln.startswith("bestmove ")), len(out_lines))
    mine = [_fields(ln) for ln in out_lines[:best] if ln.startswith(_LINE)]
    assert [f["outcome"] for f in mine] == ["timeout"], (
        "the root shortcut did not probe and give way before the bestmove", out_lines)


def _release_after_the_go(engine: Engine, capture: _Out, timed_c: _TimedFakeCExt) -> float:
    """Wait for the go's bestmove and for its search thread to end, then
    release the held probe and wait for it to return; the release time
    (`time.monotonic()`). Released any earlier, a search still finishing
    could adopt the probe's answer (`outcome=adopted`): the probe must
    outlast the whole go, as a slow one on a short clock does."""
    assert timed_c.hold is not None
    try:
        assert capture.wait_bestmoves(1)
        thread = engine._search_thread
        if thread is not None:
            thread.join(5.0)
            assert not thread.is_alive(), "the search thread did not end without its probe"
    finally:
        released_at = time.monotonic()
        timed_c.hold.set()
    deadline = time.monotonic() + 5.0
    while timed_c.returned < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    return released_at


def _fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"(\w+)=(\S+)", line[len(_LINE):]))


def _run(capture: _Out, position: str, go: str = "go nodes 64", *, debug: bool = True) -> list[str]:
    engine, _ = _engine()
    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value="stub-tables"))
        set_uci_debug(debug)
        engine.dispatch(parse_command(f"position fen {position}"))
        _go(engine, go)
        return capture.text().splitlines()
    finally:
        engine.close()


@pytest.mark.usefixtures("timed_c")
def test_an_answered_shortcut_prints_its_line_before_its_info_and_bestmove(capture) -> None:
    lines = _run(capture, _KRK_FEN)
    debug = [i for i, ln in enumerate(lines) if ln.startswith(_LINE)]
    assert len(debug) == 1, lines
    info = [i for i, ln in enumerate(lines) if ln.startswith("info depth") and " tbhits 1" in ln]
    best = [i for i, ln in enumerate(lines) if ln.startswith("bestmove ")]
    assert debug[0] < info[-1] < best[-1], lines
    assert lines[best[-1]].split()[1] == _C_BEST
    f = _fields(lines[debug[0]])
    assert f == {
        "outcome": "answered", "men": "3", "ms": f["ms"], "limit_ms": "none", "root_probes": "1",
        "lock_wait_ms": "2.000", "c_probe_ms": "7.250", "wdl_lookups": "17",
        "dtz_lookups": "239", "major_faults": "5", "root_dtz_calls": "0", "ponder": "0",
    }, lines[debug[0]]
    assert float(f["ms"]) >= 0.0


def test_debug_off_prints_no_line(capture, timed_c) -> None:
    lines = _run(capture, _KRK_FEN, debug=False)
    assert not [ln for ln in lines if ln.startswith(_LINE)]
    assert timed_c.root_calls == [_KRK_FEN]


def test_a_root_the_c_entry_never_sees_prints_no_line(capture, timed_c) -> None:
    lines = _run(capture, chess.STARTING_FEN, "go nodes 16")
    assert timed_c.root_calls == []
    assert not [ln for ln in lines if ln.startswith(_LINE)]


def test_a_refused_root_is_named_and_searched(capture, timed_c) -> None:
    timed_c.refuse = True
    lines = _run(capture, _KRK_FEN, "go nodes 16")
    debug = [ln for ln in lines if ln.startswith(_LINE)]
    assert len(debug) == 1, lines
    f = _fields(debug[0])
    # The refused call's own C numbers (Codex P2 on #1792): read on refusal too.
    assert (f["outcome"], f["root_probes"], f["lock_wait_ms"], f["c_probe_ms"]) == (
        "refused", "1", "2.000", "7.250"), debug[0]
    assert [ln for ln in lines if ln.startswith("bestmove ")]


@pytest.mark.usefixtures("timed_c")
def test_the_ponder_probe_is_counted(capture) -> None:
    engine, _ = _engine()
    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value="stub-tables"))
        engine.dispatch(CmdSetOption(name="Ponder", value="true"))
        set_uci_debug(True)
        engine.dispatch(parse_command(f"position fen {_KRK_FEN}"))
        _go(engine, "go nodes 64")
        debug = [ln for ln in capture.text().splitlines() if ln.startswith(_LINE)]
    finally:
        engine.close()
    assert len(debug) == 1, debug
    f = _fields(debug[0])
    assert (f["root_probes"], f["ponder"]) == ("2", "1"), debug[0]
    assert (f["lock_wait_ms"], f["c_probe_ms"], f["dtz_lookups"], f["major_faults"]) == (
        "4.000", "14.500", "478", "10"), debug[0]


def test_the_fallback_tiers_probe_prints_no_line(capture, timed_c) -> None:
    """Only the search's own shortcut reports: the busy / watchdog table tier
    (`tablebase_root_bestmove`) can run on a helper whose answer was already
    given up on, and a line from it would read as the next go's."""
    engine, worker = _engine()
    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value="stub-tables"))
        set_uci_debug(True)
        assert worker.tablebase_root_bestmove(chess.Board(_KRK_FEN)) == _C_BEST
    finally:
        engine.close()
    assert timed_c.root_calls == [_KRK_FEN]
    assert not [ln for ln in capture.text().splitlines() if ln.startswith(_LINE)]


def test_the_real_entry_reports_this_threads_last_root_probe() -> None:
    """The C entry on the committed 3-man fixture: all zeros on a thread that
    never probed; after a real root probe, a positive probe time and the
    look-ups Fathom made, recursion included: KRvK with white to move makes
    239 of each against 31 top-level calls (a root `probe_dtz` and two
    passes over 15 children) -- each child's `probe_dtz` recurses over its
    replies -- and 25 with black to move."""
    import threading

    box: dict[str, tuple[int, ...]] = {}
    fresh = threading.Thread(target=lambda: box.__setitem__("t", _tb_ext.last_root_probe_stats()))
    fresh.start()
    fresh.join()
    assert box["t"] == (0, 0, 0, 0, 0)
    tb_root.load(str(FIXTURE))
    assert _tb_ext.probe_root_fen("8/8/8/4k3/8/8/8/KR6 w - - 0 1")
    lock_wait_ns, probe_ns, wdl, dtz, faults = _tb_ext.last_root_probe_stats()
    assert lock_wait_ns >= 0
    assert probe_ns > 0
    assert faults >= 0
    assert (wdl, dtz) == (239, 239)
    assert _tb_ext.probe_root_fen("8/8/8/4k3/8/8/8/KR6 b - - 0 1")
    assert _tb_ext.last_root_probe_stats()[2:4] == (25, 25)
    # A probe on another thread leaves this thread's numbers alone.
    other = threading.Thread(target=lambda: _tb_ext.probe_root_fen("8/8/8/4k3/8/8/8/KR6 w - - 0 1"))
    other.start()
    other.join()
    assert _tb_ext.last_root_probe_stats()[2:4] == (25, 25)


def test_the_line_on_real_tables_carries_the_entrys_look_ups(capture) -> None:
    """End to end on the committed fixture: the shortcut answers KRvK, and the
    line carries the real entry's time and look-ups."""
    engine, _ = _engine()
    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value=str(FIXTURE)))
        set_uci_debug(True)
        engine.dispatch(parse_command("position fen 8/8/8/4k3/8/8/8/KR6 w - - 0 1"))
        _go(engine, "go nodes 64")
        debug = [ln for ln in capture.text().splitlines() if ln.startswith(_LINE)]
    finally:
        engine.close()
    assert len(debug) == 1, capture.text()
    f = _fields(debug[0])
    assert (f["outcome"], f["men"], f["root_probes"]) == ("answered", "3", "1")
    assert (f["wdl_lookups"], f["dtz_lookups"]) == ("239", "239")
    assert float(f["c_probe_ms"]) > 0.0


def test_a_probe_that_raises_on_the_first_call_is_reported_as_an_error(capture, timed_c) -> None:
    """Review E, LOW on #1792: the probe is counted before the call, so a raise
    other than a refusal on the FIRST probe still prints `outcome=error`."""
    timed_c.raise_error = True
    lines = _run(capture, _KRK_FEN, "go nodes 16")
    debug = [ln for ln in lines if ln.startswith(_LINE)]
    assert len(debug) == 1, lines
    f = _fields(debug[0])
    assert (f["outcome"], f["root_probes"]) == ("error", "1"), debug[0]


def test_a_silenced_search_writes_its_line_to_stderr_marked_late(capsys) -> None:
    """Review E, MEDIUM on #1792: a line `_println` refuses (the search
    thread was silenced by the watchdog or a park) goes to stderr with
    `late=1 mono_ms=...`, not nowhere. Since PR B the clocked shortcut gives
    way before the deadline (its own line is then on time, and the given-up
    helper's numbers arrive as `late_return`); a silenced shortcut remains on
    a path with no limit (`leaf_tb_inactive_mode`)."""
    from chess_anti_engine.uci.search import _report_shortcut_line

    set_uci_debug(True)
    printed: list[str] = []
    _report_shortcut_line(lambda ln: printed.append(ln) or True, _LINE + " outcome=answered")
    assert printed == [_LINE + " outcome=answered"]
    assert capsys.readouterr().err == ""
    _report_shortcut_line(lambda _ln: False, _LINE + " outcome=answered")
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1, err
    f = _fields(err[0])
    assert (f["outcome"], f["late"]) == ("answered", "1"), err[0]
    assert float(f["mono_ms"]) > 0.0


@pytest.mark.parametrize("stall_s", [0.0, 0.3])
def test_a_slow_probe_at_a_short_clock_answers_its_line_on_time(capture, timed_c, capsys, stall_s) -> None:
    """E's #1792 repro under PR B: a slow probe at a short clock. The
    shortcut gives way at its limit: its `outcome=timeout` line comes before
    the go's bestmove on stdout, nothing follows the bestmove on stdout, and
    the helper's own numbers arrive on stderr as `late_return`, its ``ms``
    the probe's own time (from its start to its release).

    Run unloaded and with the search start stalled 300 ms, more than CI's
    ~270 ms (`_stall_search_start`); the clock arithmetic is at
    `_SLOW_PROBE_MOVETIME_MS`."""
    timed_c.hold = threading.Event()
    engine, worker = _engine()
    _stall_search_start(worker, stall_s)
    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value="stub-tables"))
        engine.dispatch(CmdSetOption(name="MoveOverheadMs", value="30"))
        set_uci_debug(True)
        engine.dispatch(parse_command(f"position fen {_KRK_FEN}"))
        engine.dispatch(parse_command(f"go movetime {_SLOW_PROBE_MOVETIME_MS}"))
        released_at = _release_after_the_go(engine, capture, timed_c)
        time.sleep(0.05)
        thread = engine._search_thread
        if thread is not None:
            thread.join(5)
    finally:
        engine.close()
    out_lines = capture.text().splitlines()
    _assert_the_shortcut_gave_way(out_lines)
    assert timed_c.started == 1, out_lines
    best = [i for i, ln in enumerate(out_lines) if ln.startswith("bestmove ")]
    mine = [i for i, ln in enumerate(out_lines) if ln.startswith(_LINE)]
    assert len(mine) == 1, out_lines
    assert mine[0] < best[0], out_lines
    assert _fields(out_lines[mine[0]])["outcome"] == "timeout", out_lines
    assert not [ln for ln in out_lines[best[0] + 1:] if not ln.startswith("info string")], out_lines
    err = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith(_LINE)]
    assert len(err) == 1, err
    f = _fields(err[0])
    assert (f["outcome"], f["late"], f["root_probes"]) == ("late_return", "1", "1"), err[0]
    assert float(f["ms"]) >= (released_at - timed_c.started_at) * 1000.0 - 1.0, (err[0], released_at)


def test_a_waiter_that_looks_after_the_deadline_still_names_its_limit(capture, timed_c, capsys, monkeypatch) -> None:
    """CI, twice in December: the search thread was not scheduled between its
    limit and the go's deadline, 12 ms or more later, where the phase's own timer
    (`uci-phase-deadline`) sets `stop`. It then found both, and its line said
    `stopped` although nobody had sent a `stop`. Here the first look waits for
    that timer. On a slow runner the watchdog may have answered before the line
    is written; it is then on stderr, with the same word."""
    timed_c.hold = threading.Event()
    engine, worker = _engine()
    gate = worker._tb_gate
    reserve = gate.reserve
    timer_first: list[bool] = []

    def reserve_with_a_late_look() -> threading.Event | None:
        done = reserve()
        if done is not None and not timer_first:
            look = done.wait

            def late_look(timeout: float | None = None) -> bool:
                timer_first.append(engine._stop_event.wait(10.0))
                return look(timeout)

            setattr(done, "wait", late_look)
        return done

    monkeypatch.setattr(gate, "reserve", reserve_with_a_late_look)
    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value="stub-tables"))
        engine.dispatch(CmdSetOption(name="MoveOverheadMs", value="30"))
        set_uci_debug(True)
        engine.dispatch(parse_command(f"position fen {_KRK_FEN}"))
        engine.dispatch(parse_command(f"go movetime {_SLOW_PROBE_MOVETIME_MS}"))
        _release_after_the_go(engine, capture, timed_c)
        for thread in timed_c.threads:
            thread.join(5)  # its `late_return` line is written
    finally:
        engine.close()
    assert timer_first[:1] == [True]
    lines = [ln for ln in [*capture.text().splitlines(), *capsys.readouterr().err.splitlines()] if ln.startswith(_LINE)]
    mine = [f for f in map(_fields, lines) if f["outcome"] != "late_return"]
    assert [f["outcome"] for f in mine] == ["timeout"], lines
    assert float(mine[0]["ms"]) > float(mine[0]["limit_ms"]), lines


def test_a_wait_that_begins_late_and_ends_at_the_deadline_is_a_timeout(capture, timed_c, capsys, monkeypatch) -> None:
    """The other way to find `stop` set by the go's own timer. The limit is
    what is left of the go's deadline less the reserve (12 ms here), but the
    gate counts it from the helper thread's start. If the steps before that
    lose more than the reserve, the timer comes first, within the limit. Here
    they lose 50 ms. The deadline ended the wait: `timeout`, on stderr if the
    watchdog has answered by then."""
    timed_c.hold = threading.Event()
    engine, worker = _engine()
    reserve = worker._tb_gate.reserve

    def slow_reserve() -> threading.Event | None:
        time.sleep(0.05)
        return reserve()

    monkeypatch.setattr(worker._tb_gate, "reserve", slow_reserve)
    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value="stub-tables"))
        engine.dispatch(CmdSetOption(name="MoveOverheadMs", value="30"))
        set_uci_debug(True)
        engine.dispatch(parse_command(f"position fen {_KRK_FEN}"))
        engine.dispatch(parse_command(f"go movetime {_SLOW_PROBE_MOVETIME_MS}"))
        _release_after_the_go(engine, capture, timed_c)
        for thread in timed_c.threads:
            thread.join(5)  # its `late_return` line is written
    finally:
        engine.close()
    lines = [ln for ln in [*capture.text().splitlines(), *capsys.readouterr().err.splitlines()] if ln.startswith(_LINE)]
    assert [f["outcome"] for f in map(_fields, lines) if f["outcome"] != "late_return"] == ["timeout"], lines


def test_a_refusal_never_reports_the_previous_probes_numbers() -> None:
    """Codex P2 on #1792, the C half: every root entry zeroes this thread's
    numbers first, so a position the C prober refuses after a real probe
    reports its own (no look-ups), not the KRvK probe's 239."""
    tb_root.load(str(FIXTURE))
    assert _tb_ext.probe_root_fen("8/8/8/4k3/8/8/8/KR6 w - - 0 1")
    assert _tb_ext.last_root_probe_stats()[2:4] == (239, 239)
    # Refused inside the C core (the side not to move is in check): its own
    # lock wait and probe time, no look-ups.
    with pytest.raises(ValueError, match="not a legal chess position"):
        _tb_ext.probe_root_fen("k7/Q7/8/8/8/8/8/K7 w - - 0 1")
    assert _tb_ext.last_root_probe_stats()[2:4] == (0, 0)
    # Refused before the core (the FEN parse): all zeros, not the KRvK probe's.
    assert _tb_ext.probe_root_fen("8/8/8/4k3/8/8/8/KR6 w - - 0 1")
    with pytest.raises(ValueError, match="malformed FEN"):
        _tb_ext.probe_root_fen("not a fen")
    assert _tb_ext.last_root_probe_stats() == (0, 0, 0, 0, 0)
    # The CBoard entry (unused by the search, which probes by FEN) resets too.
    assert _tb_ext.probe_root_fen("8/8/8/4k3/8/8/8/KR6 w - - 0 1")
    with pytest.raises(TypeError, match="expected a CBoard"):
        _tb_ext.probe_root(object())  # pyright: ignore[reportArgumentType]
    assert _tb_ext.last_root_probe_stats() == (0, 0, 0, 0, 0)


def _full_pipe() -> tuple[int, int]:
    """A pipe nobody reads, filled until a write would block."""
    r, w = os.pipe()
    os.set_blocking(w, False)
    with contextlib.suppress(BlockingIOError):
        while True:
            os.write(w, b"x" * 65536)
    os.set_blocking(w, True)
    return r, w


def test_a_late_line_never_raises_without_stderr(monkeypatch) -> None:
    """Review E on #1792: fd 2 closed at launch gives `sys.stderr = None`;
    the late write must not raise into the search (a counted fallback)."""
    from chess_anti_engine.uci.search import _report_shortcut_line

    monkeypatch.setattr(sys, "stderr", None)
    _report_shortcut_line(lambda _ln: False, _LINE + " outcome=answered")


def test_a_late_line_never_blocks_on_a_full_stderr_pipe(monkeypatch) -> None:
    """Review E on #1792: an undrained, full stderr pipe must not wedge the
    silenced thread that still owns the worker -- the write is skipped."""
    from chess_anti_engine.uci.search import _report_shortcut_line

    r, w = _full_pipe()
    stream = os.fdopen(w, "w")
    try:
        monkeypatch.setattr(sys, "stderr", stream)
        t0 = time.monotonic()
        _report_shortcut_line(lambda _ln: False, _LINE + " outcome=answered")
        assert time.monotonic() - t0 < 0.5
    finally:
        monkeypatch.undo()
        os.close(r)  # the reader goes first: a pending flush then fails, never blocks
        with contextlib.suppress(OSError):
            stream.close()


def test_a_late_line_never_blocks_on_a_write_that_hangs(monkeypatch) -> None:
    """`select` promises about one pipe page, not what the stream buffered:
    a write that blocks anyway is abandoned after the bound."""
    from chess_anti_engine.uci.search import _report_shortcut_line

    release = threading.Event()

    class _Hangs:
        def write(self, _text: str) -> int:
            release.wait(10)
            return 0

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stderr", _Hangs())
    t0 = time.monotonic()
    try:
        _report_shortcut_line(lambda _ln: False, _LINE + " outcome=answered")
        assert time.monotonic() - t0 < 0.5
    finally:
        release.set()
        for t in threading.enumerate():
            if t.name == "uci-late-stderr":
                t.join(2)  # the next test's late line is not skipped behind it


@pytest.mark.parametrize("stderr_kind", ["none", "full_pipe"])
def test_a_silenced_search_is_free_whatever_stderr_is(capture, timed_c, monkeypatch, stderr_kind) -> None:
    """End to end (E's repro, with stderr gone or full): the probe outlasts
    the go -- since PR B its shortcut's limit and the bestmove that follows,
    searched or the watchdog's -- then returns and writes its late line; the
    search thread is free within a bound and the next go is answered by a
    search, not a fallback. The probe is held until the bestmove and the
    search start is stalled 300 ms, as in
    `test_a_slow_probe_at_a_short_clock_answers_its_line_on_time` (the clock
    arithmetic is at `_SLOW_PROBE_MOVETIME_MS`).

    The probe's helper thread writes that late line itself, after its probe
    has counted as returned, so it is joined too: within a bound it must have
    finished the write (bounded, `_report_late_shortcut_line`) and ended. A
    helper that wrote unbounded into the full pipe would block there, holding
    the probe reservation (the next go's shortcut is then skipped, which the
    next go's answer alone does not show)."""
    timed_c.hold = threading.Event()
    # The C Gumbel search's once-per-process halving line (#1821, review E's
    # F2 on #1795) is unlatched, so this search reaches that print on every
    # run whatever ran earlier in the process.
    from chess_anti_engine.mcts import gumbel_c

    monkeypatch.setattr(gumbel_c, "_halving_rev_reported", False)
    r = w = None
    stream = None
    if stderr_kind == "none":
        monkeypatch.setattr(sys, "stderr", None)
    else:
        r, w = _full_pipe()
        stream = os.fdopen(w, "w")
        monkeypatch.setattr(sys, "stderr", stream)
    engine, worker = _engine()
    _stall_search_start(worker, 0.3)
    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value="stub-tables"))
        engine.dispatch(CmdSetOption(name="MoveOverheadMs", value="30"))
        set_uci_debug(True)
        engine.dispatch(parse_command(f"position fen {_KRK_FEN}"))
        engine.dispatch(parse_command(f"go movetime {_SLOW_PROBE_MOVETIME_MS}"))
        _release_after_the_go(engine, capture, timed_c)
        _assert_the_shortcut_gave_way(capture.text().splitlines())
        assert (timed_c.started, timed_c.returned) == (1, 1), capture.text()
        t0 = time.monotonic()
        thread = engine._search_thread
        if thread is not None:
            thread.join(2.0)
            assert not thread.is_alive(), "the silenced search thread is stuck"
        assert time.monotonic() - t0 < 2.0
        (helper,) = timed_c.threads
        assert helper.name == SHORTCUT_THREAD_NAME, helper.name
        helper.join(max(0.0, t0 + 2.0 - time.monotonic()))
        assert not helper.is_alive(), f"the probe helper is stuck writing its late line ({stderr_kind})"
        # The hold is released: the next go's probe returns at once.
        engine.dispatch(parse_command("go nodes 16"))
        assert capture.wait_bestmoves(2)
    finally:
        engine.close()
        monkeypatch.undo()
        if r is not None:
            os.close(r)
        if stream is not None:
            with contextlib.suppress(OSError):
                stream.close()
    text = capture.text()
    assert "search failed" not in text
    second = text.split("bestmove ", 2)[2] if text.count("bestmove ") >= 2 else ""
    assert second, text
    after_first = text[text.index("bestmove ") :]
    assert "bestmove_fallback_used" not in after_first.split("\n", 1)[1], text


def test_one_late_writer_in_flight(monkeypatch) -> None:
    """Review E's LOW on #1792: `select` always reports a regular file
    writable, so on a stalled filesystem each late line left one stuck writer
    thread (20 lines: 20 threads, about 1 s). A line is now skipped while the
    previous writer is alive: 20 lines leave one thread and cost one bound."""
    from chess_anti_engine.uci.search import _report_shortcut_line

    release = threading.Event()
    writes: list[str] = []

    class _Stalled:
        def write(self, text: str) -> int:
            writes.append(text)
            release.wait(10)
            return len(text)

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stderr", _Stalled())
    t0 = time.monotonic()
    try:
        for _ in range(20):
            _report_shortcut_line(lambda _ln: False, _LINE + " outcome=answered")
        took = time.monotonic() - t0
        alive = [t for t in threading.enumerate() if t.name == "uci-late-stderr" and t.is_alive()]
        assert len(alive) == 1, alive
        assert len(writes) == 1, len(writes)
        assert took < 0.5, took
    finally:
        release.set()
        for t in threading.enumerate():
            if t.name == "uci-late-stderr":
                t.join(2)
