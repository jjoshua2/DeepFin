"""A clean `quit` ends the process in order (#1739).

On the GPU a clean `quit` once ended in SIGSEGV (exit -11, a NULL write inside
the interpreter, no traceback, after every answer had been sent) while the
interpreter was finalizing -- torch, Inductor's compiled graphs and CUDA-graph
trees, the C extensions' objects freed in no controlled order, beside native
threads we do not own. The exact culprit is not established (native threads and
C-extension destructors are the suspects); `os._exit` sidesteps the whole
finalization crash class. So a process started AS the engine runs its `atexit`
handlers at one point and leaves without finalizing (`leave_process`); the
stdin quit guard is joined before `main` returns, as hygiene. A program that
runs the entry in-process gets control back.

That did not cure it: on #1743's head a clean `quit` still crashed, inside
`Engine.close` -> the evaluator's close -> the join of the CUDA owner thread
down to its OS thread's exit, while that thread ran its C++ ``thread_local``
destructors. So the engine process now leaves BEFORE any device-owner thread
is closed or joined (`_end_session`): the search is stopped
(`Engine.quiesce_for_exit`), and `Engine.close` never runs.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import chess_anti_engine.uci.__main__ as main_module
from chess_anti_engine.uci import cli
from chess_anti_engine.uci.subprocess_client import LineReader, send_line
from tests._child_env import gpu_free_env
from tests.test_uci_smoke import _make_tiny_checkpoint

# A `sitecustomize` that records what happened at exit in $EXIT_MARKER:
# `atexit` when the atexit handlers ran, `finalized` when the interpreter's
# finalization tore down this module's globals (after the atexit handlers) --
# which `os._exit` skips -- and `engine.close` when `Engine.close` ran (it
# closes the evaluators and joins their device-owner threads). Loaded at
# startup by any interpreter given its directory on PYTHONPATH, so the engine
# itself runs as `python -m`.
_OBSERVER = """\
import atexit, os
_fd = os.open(os.environ["EXIT_MARKER"], os.O_WRONLY | os.O_CREAT | os.O_APPEND)
class _Sentinel:
    def __init__(self, write, fd):
        self.write, self.fd = write, fd
    def __del__(self):
        self.write(self.fd, b"finalized\\n")
_sentinel = _Sentinel(os.write, _fd)
atexit.register(lambda: os.write(_fd, b"atexit\\n"))
import _engine_close_probe
_engine_close_probe.install(_fd)
"""

# `engine.close` when `Engine.close` runs: the engine module is wrapped as it is
# first imported. Its own module, so the wrapper (alive on `Engine` until late
# in finalization) does not keep the observer's globals -- and its sentinel --
# alive.
_ENGINE_CLOSE_PROBE = """\
import importlib.abc, importlib.machinery, os, sys
class _WrapEngine(importlib.abc.MetaPathFinder):
    def __init__(self, fd):
        self.fd = fd
    def find_spec(self, name, path, target=None):
        if name != "chess_anti_engine.uci.engine":
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        run, fd = spec.loader.exec_module, self.fd
        def exec_module(module):
            run(module)
            close = module.Engine.close
            def recorded(self, *a, **k):
                os.write(fd, b"engine.close\\n")
                return close(self, *a, **k)
            module.Engine.close = recorded
        spec.loader.exec_module = exec_module
        return spec
def install(fd):
    sys.meta_path.insert(0, _WrapEngine(fd))
"""


def _observer_env(tmp_path: Path) -> dict[str, str]:
    """The environment that loads the observer; it writes `tmp_path/marker.txt`."""
    observer = tmp_path / "observer"
    observer.mkdir(exist_ok=True)
    (observer / "sitecustomize.py").write_text(_OBSERVER)
    (observer / "_engine_close_probe.py").write_text(_ENGINE_CLOSE_PROBE)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(observer), env.get("PYTHONPATH") or "."])
    env["EXIT_MARKER"] = str(tmp_path / "marker.txt")
    return env


def _play_and_quit(proc: subprocess.Popen[str]) -> int:
    reader = LineReader(proc)
    try:
        send_line(proc, "uci")
        reader.read_until("uciok")
        send_line(proc, "isready")
        reader.read_until("readyok", timeout_s=60.0)
        send_line(proc, "position startpos")
        send_line(proc, "go nodes 8")
        reader.read_until("bestmove")
        send_line(proc, "quit")
        return proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


def test_disarming_the_quit_guard_joins_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard is caught mid-look (its stdout check blocked); disarming it
    must not return while it still runs (hygiene: main only set the event and
    returned, leaving our thread alive into the interpreter's teardown)."""
    entered, release = threading.Event(), threading.Event()
    looks: list[int] = []

    def blocked_look() -> int:
        looks.append(1)
        if len(looks) == 2:  # the first look inside the loop
            entered.set()
            release.wait(10.0)
        return 0

    monkeypatch.setattr(main_module, "stdout_progress", blocked_look)
    feed = main_module._StdinFeed(iter(()))
    feed.arm_quit_guard()
    assert entered.wait(10.0)
    timer = threading.Timer(0.2, release.set)
    timer.start()
    try:
        feed.disarm_quit_guard()
        guard = feed._guard
        assert guard is not None
        assert not guard.is_alive()
    finally:
        release.set()
        timer.cancel()


def test_the_exit_observer_sees_a_finalizing_interpreter(tmp_path: Path) -> None:
    """The observer is not vacuous: an ordinary exit reports both events."""
    marker = tmp_path / "marker.txt"
    rc = subprocess.run([sys.executable, "-c", "raise SystemExit(0)"], timeout=60,
                        check=False, env=gpu_free_env(_observer_env(tmp_path))).returncode
    assert rc == 0
    assert marker.read_text().split() == ["atexit", "finalized"]


def test_a_clean_quit_runs_atexit_and_leaves_without_finalizing(tmp_path: Path) -> None:
    """The engine started as a process (`python -m chess_anti_engine.uci`, as
    the GPU windows and `deepfin` run it): search, `quit`, status 0; the atexit
    handlers ran, the interpreter was not finalized, and `Engine.close` (which
    joins the device-owner threads) never ran (#1739)."""
    checkpoint = _make_tiny_checkpoint(tmp_path)
    marker = tmp_path / "marker.txt"
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "chess_anti_engine.uci", "--checkpoint", str(checkpoint),
         "--device", "cpu", "--no-compile"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=gpu_free_env(_observer_env(tmp_path)),
    )
    assert _play_and_quit(proc) == 0
    assert marker.read_text().split() == ["atexit"]


def test_an_in_process_runner_of_the_entry_gets_control_back(tmp_path: Path) -> None:
    """`scripts/closed_actor_uci.py` runs the public entry with `runpy` and
    writes its witness after it returns; the engine must not end that
    process. Its exit is the runner's, finalized as usual."""
    checkpoint = _make_tiny_checkpoint(tmp_path)
    marker = tmp_path / "marker.txt"
    runner = tmp_path / "runner.py"
    runner.write_text(
        "import os, runpy, sys\n"
        "sys.argv = ['deepfin', *sys.argv[1:]]\n"
        "try:\n"
        "    runpy.run_module('chess_anti_engine.uci', run_name='__main__', alter_sys=True)\n"
        "except SystemExit as exc:\n"
        "    with open(os.environ['EXIT_MARKER'], 'a') as fh:\n"
        "        fh.write(f'returned {exc.code}\\n')\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-u", str(runner), "--checkpoint", str(checkpoint),
         "--device", "cpu", "--no-compile"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=gpu_free_env(_observer_env(tmp_path)),
    )
    assert _play_and_quit(proc) == 0
    assert marker.read_text().split() == ["engine.close", "returned", "0", "atexit", "finalized"]


@pytest.mark.parametrize(("argv", "leaves"), [(None, True), (["--no-compile"], False)])
def test_an_explicit_argv_keeps_the_interpreter_even_in_an_engine_process(
    monkeypatch: pytest.MonkeyPatch, argv: list[str] | None, leaves: bool,
) -> None:
    """`cli.main(argv)` is a programmatic call that wants the status back,
    even inside a process started as the engine; only the argv-less process
    entry leaves. (Pins the `argv is None` clause: dropping it would end
    such a caller's process.)"""
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", "chess_anti_engine.uci"])
    monkeypatch.setattr(sys, "argv", ["deepfin"])
    monkeypatch.setattr(main_module, "main", lambda *, exit_process: 7)
    left: list[int] = []
    monkeypatch.setattr(main_module, "leave_process", left.append)
    assert cli.main(argv) == 7
    assert left == ([7] if leaves else [])


@pytest.mark.parametrize(("orig_argv", "engine"), [
    (["python", "-m", "chess_anti_engine.uci", "--checkpoint", "c"], True),
    (["python", "-u", "-X", "faulthandler", "-m", "chess_anti_engine.uci"], True),
    (["python", "-m", "chess_anti_engine.uci.cli"], True),
    (["/venv/bin/python", "/venv/bin/deepfin", "--checkpoint", "c"], True),
    (["python", "scripts/closed_actor_uci.py", "-m", "chess_anti_engine.uci"], False),
    (["python", "-m", "scripts.closed_actor_uci", "--", "--checkpoint", "c"], False),
    (["python", "-c", "import runpy"], False),
    (["python", "-X", "deepfin", "runner.py"], False),
    (["python"], False),
])
def test_only_a_process_started_as_the_engine_counts_as_one(
    monkeypatch: pytest.MonkeyPatch, orig_argv: list[str], engine: bool,
) -> None:
    monkeypatch.setattr(sys, "orig_argv", orig_argv)
    assert cli.launched_as_engine_process() is engine


class _Feed:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def disarm_quit_guard(self) -> None:
        self.events.append("guard joined")


class _OwnedEngine:
    """An engine whose evaluator runs on a real `CUDAOwnerDispatcher` owner
    thread (the class the GPU engine wraps a compiled evaluator in): `close`
    closes it, which joins that thread; `quiesce_for_exit` only stops the
    search."""

    def __init__(self, events: list[str]) -> None:
        from chess_anti_engine.inference_dispatcher import CUDAOwnerDispatcher

        self.events = events
        self.dispatcher = CUDAOwnerDispatcher(object())
        self.exit_code = 0

    def quiesce_for_exit(self) -> None:
        self.events.append("search stopped")

    def close(self) -> None:
        self.events.append("engine.close")
        self.dispatcher.close()

    def has_live_threads(self) -> bool:
        return False


class _Left(BaseException):
    pass


@pytest.mark.parametrize("exit_process", [True, False])
def test_the_engine_process_leaves_while_the_owner_thread_is_alive(
    monkeypatch: pytest.MonkeyPatch, exit_process: bool,
) -> None:
    """#1739: the order of a clean session end. Started as the engine: the
    search is stopped, the quit guard joined, the atexit handlers run, and the
    hard exit is reached with the CUDA owner thread still alive -- it is never
    closed or joined (the GPU crash was inside that join). In-process: the
    engine is closed, which joins the owner thread, and the status returns."""
    from chess_anti_engine.uci import wedge

    events: list[str] = []
    eng = _OwnedEngine(events)
    owner = eng.dispatcher._owner
    joins: list[str] = []
    real_join = wedge.join_unless_wedged

    def recorded_join(thread: threading.Thread, timeout_s: float) -> None:
        joins.append(thread.name)
        real_join(thread, timeout_s)

    def hard_exit(rc: int) -> None:
        events.append(f"hard exit {rc}, owner alive={owner.is_alive()}")
        raise _Left

    monkeypatch.setattr(wedge, "join_unless_wedged", recorded_join)
    monkeypatch.setattr(main_module.atexit, "_run_exitfuncs", lambda: events.append("atexit"))
    monkeypatch.setattr(main_module, "_hard_exit", hard_exit)
    builder = threading.Thread(target=lambda: None)
    builder.start()
    builder.join()
    feed: Any = _Feed(events)  # the one method `_end_session` calls
    try:
        if exit_process:
            with pytest.raises(_Left):
                main_module._end_session(eng, builder, feed, 0, exit_process=True)
            assert events == ["search stopped", "guard joined", "atexit",
                              "hard exit 0, owner alive=True"]
            assert joins == []
            assert owner.is_alive()
        else:
            assert main_module._end_session(eng, builder, feed, 0, exit_process=False) == 0
            assert events == ["engine.close", "guard joined"]
            assert joins == ["cuda-owner-dispatcher"]
            assert not owner.is_alive()
    finally:
        eng.dispatcher.close()


def _end_unwinding(
    monkeypatch: pytest.MonkeyPatch, exc: BaseException, note: Any,
) -> list[str]:
    """`_end_session` of an engine process with ``exc`` propagating, the
    stderr note replaced by ``note``; the events, ending in the hard exit."""
    events: list[str] = []
    eng = _OwnedEngine(events)
    owner = eng.dispatcher._owner

    def hard_exit(code: int) -> None:
        events.append(f"hard exit {code}, owner alive={owner.is_alive()}")
        raise _Left

    monkeypatch.setattr(main_module.atexit, "_run_exitfuncs", lambda: events.append("atexit"))
    monkeypatch.setattr(main_module, "_hard_exit", hard_exit)
    monkeypatch.setattr(main_module, "_stderr_note", note)
    builder = threading.Thread(target=lambda: None)
    builder.start()
    builder.join()
    feed: Any = _Feed(events)
    try:
        raise exc
    except BaseException as unwinding:
        try:
            with pytest.raises(_Left):
                main_module._end_session(eng, builder, feed, 0, exit_process=True,
                                         unwinding=unwinding)
        finally:
            eng.dispatcher.close()
    return events


@pytest.mark.parametrize(("exc", "rc", "name"), [
    (OSError(5, "Input/output error"), 1, "OSError"),
    (KeyboardInterrupt(), 130, "KeyboardInterrupt"),
])
def test_an_exception_unwinding_through_main_is_reported_and_fails(
    monkeypatch: pytest.MonkeyPatch, exc: BaseException, rc: int, name: str,
) -> None:
    """#1757 review B: an exception propagating through `main` (a stdin read
    error, SIGINT) reaches `_end_session` on its way out. The exit never
    returns, so its traceback goes to stderr there and the status fails --
    1, or 130 for SIGINT -- still with the owner thread alive."""
    notes: list[str] = []
    events = _end_unwinding(monkeypatch, exc, notes.append)
    assert events[-1] == f"hard exit {rc}, owner alive=True"
    assert len(notes) == 1
    assert name in notes[0]
    assert "Traceback" in notes[0]


@pytest.mark.parametrize(("code", "rc", "notes_expected"), [
    (3, 3, []),
    (0, 0, []),
    (-1, 255, []),  # the OS keeps the low byte, as the interpreter's exit does
    (None, 0, []),
    ("engine gave up", 1, ["engine gave up"]),
])
def test_a_system_exit_through_main_keeps_its_code(
    monkeypatch: pytest.MonkeyPatch, code: object, rc: int, notes_expected: list[str],
) -> None:
    """#1757 review B delta: a propagating ``SystemExit`` leaves as the
    interpreter would -- None is 0, an int is itself, anything else is
    printed and 1 -- with no traceback."""
    notes: list[str] = []
    events = _end_unwinding(monkeypatch, SystemExit(code), notes.append)
    assert events[-1] == f"hard exit {rc}, owner alive=True"
    assert notes == notes_expected


def test_a_failing_traceback_note_still_reaches_the_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1757 review B delta: with both pipes closed by the GUI, printing the
    traceback raises. The status is already failed and the exit still goes
    through `leave_process` with the owner alive -- never into finalization."""
    def broken_note(_line: str) -> None:
        raise BrokenPipeError(32, "Broken pipe")

    events = _end_unwinding(monkeypatch, OSError(5, "Input/output error"), broken_note)
    assert events[-2:] == ["atexit", "hard exit 1, owner alive=True"]


class _ClosedStream:
    """A stream whose reader is gone: every write and flush raises."""

    def __init__(self) -> None:
        self.attempts = 0

    def write(self, _text: str) -> int:
        self.attempts += 1
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self) -> None:
        raise BrokenPipeError(32, "Broken pipe")


class _StuckStream:
    """A stream whose reader stopped draining: a flush blocks (here until
    released, 30 s at most)."""

    def __init__(self) -> None:
        self.release = threading.Event()

    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        self.release.wait(30.0)


def test_exit_handlers_that_hang_cannot_hold_the_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """#1757 review B: Inductor's compile-worker shutdown can wait up to 300 s.
    A handler still running at `_EXIT_HANDLERS_LIMIT_S` does not hold the
    process: the limit's timer leaves at once, straight through `_exit_now` --
    even with stderr's reader gone, where its note's print raised and killed
    the timer thread before the exit (review B delta, Codex P2)."""
    released = threading.Event()
    calls: list[tuple[str, int]] = []

    def hanging() -> None:
        released.wait(3.0)

    def exit_now(code: int) -> None:
        calls.append((threading.current_thread().name, code))
        released.set()  # the timer's exit: let the stand-in handler return

    def hard_exit(code: int) -> None:
        calls.append((threading.current_thread().name, code))
        raise _Left

    monkeypatch.setattr(main_module, "_EXIT_HANDLERS_LIMIT_S", 0.2)
    monkeypatch.setattr(main_module.atexit, "_run_exitfuncs", hanging)
    monkeypatch.setattr(main_module, "_hard_exit", hard_exit)
    monkeypatch.setattr(main_module, "_exit_now", exit_now, raising=False)
    monkeypatch.setattr(sys, "stderr", _ClosedStream())
    t0 = time.monotonic()
    with pytest.raises(_Left):
        main_module.leave_process(3)
    assert calls, "nothing exited"
    assert calls[0][0] != threading.main_thread().name
    assert calls[0][1] == 3
    assert 0.15 <= time.monotonic() - t0 < 2.5


def test_quick_exit_handlers_are_not_slowed_and_disarm_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A normal exit leaves as soon as its handlers return, and the limit's
    timer never fires afterwards."""
    calls: list[tuple[str, int]] = []

    def hard_exit(code: int) -> None:
        calls.append((threading.current_thread().name, code))
        raise _Left

    monkeypatch.setattr(main_module, "_EXIT_HANDLERS_LIMIT_S", 0.2)
    monkeypatch.setattr(main_module.atexit, "_run_exitfuncs", lambda: None)
    monkeypatch.setattr(main_module, "_hard_exit", hard_exit)
    monkeypatch.setattr(main_module, "_exit_now", hard_exit, raising=False)
    t0 = time.monotonic()
    with pytest.raises(_Left):
        main_module.leave_process(0)
    assert time.monotonic() - t0 < 0.1
    time.sleep(0.4)  # past the limit
    assert calls == [(threading.main_thread().name, 0)]


def test_a_stderr_note_never_raises_and_stays_short(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every exit announcement goes through `_stderr_note` right before an
    exit: a closed stderr, or none at all, must not raise; a long note keeps
    its tail and stays within one pipe page."""
    closed = _ClosedStream()
    monkeypatch.setattr(sys, "stderr", closed)
    main_module._stderr_note("deepfin: going")
    assert closed.attempts == 1
    monkeypatch.setattr(sys, "stderr", None)
    main_module._stderr_note("deepfin: going")
    lines: list[str] = []

    class _Sink:
        def write(self, text: str) -> int:
            lines.append(text)
            return len(text)

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stderr", _Sink())
    main_module._stderr_note("x" * 50_000 + "THE END")
    written = "".join(lines)
    assert written.rstrip("\n").endswith("THE END")
    assert len(written.encode()) < 4096


def test_hard_exit_does_not_wait_on_a_stuck_flush(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_hard_exit` flushes both streams first (`_flush_streams_bounded`; the
    test conftest stubs `_hard_exit` itself). A flush blocked on an undrained
    pipe -- its writer holds the buffer lock -- must not hold the exit."""
    stuck = _StuckStream()
    monkeypatch.setattr(main_module, "_EXIT_FLUSH_LIMIT_S", 0.2, raising=False)
    monkeypatch.setattr(sys, "stdout", stuck)
    t0 = time.monotonic()
    try:
        main_module._flush_streams_bounded()
    finally:
        stuck.release.set()
    assert time.monotonic() - t0 < 2.0


def test_exit_announcements_never_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lines written right before a hard exit (wedged / failed device,
    startup failure) meet closed pipes when the GUI is gone: neither the UCI
    line nor the stderr note may raise, or the exit after them is skipped."""
    def broken(_line: str, *_a: Any, **_k: Any) -> bool:
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(main_module, "_println_bounded", broken)
    monkeypatch.setattr(main_module, "_println", broken)
    monkeypatch.setattr(sys, "stderr", _ClosedStream())
    main_module._announce_wedged_exit(1)
    main_module._announce_fault_exit("a device call failed", 1)
    main_module._report_startup_failure(RuntimeError("no device"))


def _engine_proc(tmp_path: Path, env: dict[str, str]) -> subprocess.Popen[str]:
    checkpoint = _make_tiny_checkpoint(tmp_path)
    return subprocess.Popen(
        [sys.executable, "-u", "-m", "chess_anti_engine.uci", "--checkpoint", str(checkpoint),
         "--device", "cpu", "--no-compile"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, env=gpu_free_env(env),
    )


def _ready(proc: subprocess.Popen[str]) -> None:
    reader = LineReader(proc)
    send_line(proc, "uci")
    reader.read_until("uciok")
    send_line(proc, "isready")
    reader.read_until("readyok", timeout_s=60.0)


# A stdin that fails like a broken terminal on the line "inject-read-error".
_READ_ERROR_STDIN = """\
import sys
class _FailingStdin:
    def __init__(self, inner):
        self.inner = inner
    def __iter__(self):
        for line in self.inner:
            if line.strip() == "inject-read-error":
                raise OSError(5, "Input/output error")
            yield line
    def __getattr__(self, name):
        return getattr(self.inner, name)
sys.stdin = _FailingStdin(sys.stdin)
"""


def test_a_stdin_read_error_in_the_engine_process_fails_with_its_traceback(
    tmp_path: Path,
) -> None:
    """#1757 review B, a real engine process: a read error on stdin unwinds
    through `main`. Status 1 with the traceback on stderr, never a clean 0;
    still no interpreter finalization and no `Engine.close`."""
    env = _observer_env(tmp_path)
    (tmp_path / "observer" / "sitecustomize.py").write_text(_OBSERVER + _READ_ERROR_STDIN)
    proc = _engine_proc(tmp_path, env)
    try:
        _ready(proc)
        send_line(proc, "inject-read-error")
        rc = proc.wait(timeout=30)
        err = proc.stderr.read() if proc.stderr is not None else ""
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    assert rc == 1, err
    assert "OSError" in err, err
    assert "Input/output error" in err, err
    assert (tmp_path / "marker.txt").read_text().split() == ["atexit"]


def test_sigint_in_the_engine_process_fails_with_status_130(tmp_path: Path) -> None:
    """#1757 review B, a real engine process: SIGINT while idle after
    `readyok` raises KeyboardInterrupt through `main`: status 130 and the
    traceback, never a clean 0."""
    proc = _engine_proc(tmp_path, _observer_env(tmp_path))
    try:
        _ready(proc)
        proc.send_signal(signal.SIGINT)
        rc = proc.wait(timeout=30)
        err = proc.stderr.read() if proc.stderr is not None else ""
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    assert rc == 130, err
    assert "KeyboardInterrupt" in err, err
    assert (tmp_path / "marker.txt").read_text().split() == ["atexit"]


def test_a_read_error_with_both_pipes_closed_still_leaves_by_the_hard_exit(
    tmp_path: Path,
) -> None:
    """#1757 review B delta, a real engine process: the GUI closes stdout and
    stderr after `readyok`, then stdin fails. Printing the traceback raises
    into a closed pipe; the exit must still go through `leave_process` (the
    marker is exactly ``atexit``, never ``finalized``) with a failed status."""
    env = _observer_env(tmp_path)
    (tmp_path / "observer" / "sitecustomize.py").write_text(_OBSERVER + _READ_ERROR_STDIN)
    proc = _engine_proc(tmp_path, env)
    # Read to readyok on this thread: a LineReader thread blocked in readline
    # holds the stream's lock, and closing stdout under it would deadlock.
    guard = threading.Timer(120.0, proc.kill)
    guard.start()
    try:
        assert proc.stdout is not None
        assert proc.stderr is not None
        send_line(proc, "uci")
        send_line(proc, "isready")
        for line in proc.stdout:
            if line.strip() == "readyok":
                break
        proc.stdout.close()
        proc.stderr.close()
        send_line(proc, "inject-read-error")
        rc = proc.wait(timeout=30)
    finally:
        guard.cancel()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    assert rc == 1
    assert (tmp_path / "marker.txt").read_text().split() == ["atexit"]


_HANGING_EXIT_HANDLER = """
import atexit, time
atexit.register(lambda: time.sleep(60))
"""


def test_a_hanging_exit_handler_with_both_pipes_closed_ends_at_the_limit(
    tmp_path: Path,
) -> None:
    """#1757 review B delta (Codex P2), a real engine process: the GUI closed
    stdout and stderr after `readyok`, then sends `quit`; an exit handler
    hangs. The limit's timer must still end the process at
    `_EXIT_HANDLERS_LIMIT_S` (5 s), status 0 -- before, its note raised into
    the closed stderr, the timer thread died and the exit waited for the
    handler."""
    env = _observer_env(tmp_path)
    (tmp_path / "observer" / "sitecustomize.py").write_text(_OBSERVER + _HANGING_EXIT_HANDLER)
    proc = _engine_proc(tmp_path, env)
    guard = threading.Timer(120.0, proc.kill)
    guard.start()
    try:
        assert proc.stdout is not None
        assert proc.stderr is not None
        send_line(proc, "uci")
        send_line(proc, "isready")
        for line in proc.stdout:
            if line.strip() == "readyok":
                break
        proc.stdout.close()
        proc.stderr.close()
        t0 = time.monotonic()
        send_line(proc, "quit")
        rc = proc.wait(timeout=20)
        took = time.monotonic() - t0
    finally:
        guard.cancel()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    assert rc == 0
    assert took < 15.0


class _BlockedWriteStream(_StuckStream):
    """A stream whose write blocks (the pipe is full and nobody reads it)."""

    def write(self, text: str) -> int:
        self.release.wait(30.0)
        return len(text)


def test_a_stderr_note_never_waits_on_a_blocked_write(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_stderr_note` is the one choke point for every exit-path stderr write:
    a write that blocks (an undrained pipe, whatever `select` said) is
    abandoned after the note's bound, so no caller waits on it."""
    stream = _BlockedWriteStream()
    monkeypatch.setattr(main_module.sys, "stderr", stream)
    t0 = time.monotonic()
    try:
        main_module._stderr_note("deepfin: going", timeout_s=0.2)
    finally:
        stream.release.set()
    assert time.monotonic() - t0 < 2.0


# Codex P2 4802520290's recipe: an exit handler leaves 4096 bytes in an
# 8 KiB stderr pipe nobody reads, then 7000 unflushed characters in
# `sys.stderr`'s buffer, then hangs. The limit's note passes `select` (half
# the pipe is free), and its newline flushes the 7000 characters too.
_BUFFERED_STDERR_LEAVER = """\
import atexit, os, sys, time
import chess_anti_engine.uci.__main__ as m
m._EXIT_HANDLERS_LIMIT_S = 0.1
def handler():
    os.write(2, b"x" * 4096)
    sys.stderr.write("y" * 7000)
    time.sleep(20)
atexit.register(handler)
os.write(1, b"leaving\\n")
m.leave_process(0)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs a Linux pipe whose size can be set")
def test_the_limit_does_not_wait_on_a_note_buffered_stderr_cannot_take() -> None:
    """Codex P2 4802520290 / review B: the exit-handler limit must exit even
    when its note blocks on stderr (an open pipe nobody reads, with text the
    handler left in the stream's buffer). It exits at about the limit (0.1 s)
    plus the note's bound; before, it was still alive after 30 s."""
    import fcntl  # POSIX only, behind the skip

    read_end, write_end = os.pipe()
    fcntl.fcntl(write_end, fcntl.F_SETPIPE_SZ, 8192)
    proc = subprocess.Popen(
        [sys.executable, "-c", _BUFFERED_STDERR_LEAVER], stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=write_end, env=gpu_free_env(os.environ.copy()),
    )
    os.close(write_end)
    guard = threading.Timer(120.0, proc.kill)
    guard.start()
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline() == b"leaving\n"
        t0 = time.monotonic()
        try:
            rc = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            rc = None
        took = time.monotonic() - t0
    finally:
        guard.cancel()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        os.close(read_end)  # never read: the pipe stays undrained to the end
    assert rc == 0, f"still running {took:.1f} s after the 0.1 s limit"
    assert took < 3.0


# Undrained pipes (review B's routes): after `readyok` a thread inside the
# engine writes to the named streams until the pipe is full and its write
# blocks, holding the stream's buffer lock -- like a blocked logging writer.
_FILL_STREAMS = """
import os, sys, threading, time
def _fill_after_go():
    go = os.environ["FILL_GO"]
    while not os.path.exists(go):
        time.sleep(0.01)
    def fill(stream):
        try:
            while True:
                stream.write("z" * 1024)
        except Exception:
            pass
    for name in os.environ["FILL_STREAMS"].split(","):
        threading.Thread(target=fill, args=(getattr(sys, name),), daemon=True).start()
threading.Thread(target=_fill_after_go, daemon=True).start()
"""


@pytest.mark.parametrize("streams", ["stderr", "stdout,stderr"])
def test_a_hanging_exit_handler_with_undrained_pipes_ends_at_the_limit(
    tmp_path: Path, streams: str,
) -> None:
    """Review B's undrained-pipe routes, a real engine process: the pipes stay
    open but full (nothing reads them), a writer is blocked on them, an exit
    handler hangs, then `quit`. The process still ends at the 5 s limit,
    status 0 (B measured 5.3 s)."""
    env = _observer_env(tmp_path)
    (tmp_path / "observer" / "sitecustomize.py").write_text(
        _OBSERVER + _HANGING_EXIT_HANDLER + _FILL_STREAMS)
    env["FILL_GO"] = str(tmp_path / "fill.go")
    env["FILL_STREAMS"] = streams
    proc = _engine_proc(tmp_path, env)
    guard = threading.Timer(120.0, proc.kill)
    guard.start()
    try:
        assert proc.stdout is not None
        send_line(proc, "uci")
        send_line(proc, "isready")
        for line in proc.stdout:
            if line.strip() == "readyok":
                break
        (tmp_path / "fill.go").write_text("")
        time.sleep(1.0)  # the pipes fill and the fillers block
        t0 = time.monotonic()
        send_line(proc, "quit")
        try:
            rc = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            rc = None
        took = time.monotonic() - t0
    finally:
        guard.cancel()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    assert rc == 0, f"still running {took:.1f} s after quit"
    assert took < 12.0


def test_an_exit_line_does_not_wait_on_a_blocked_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A UCI line on the exit path whose write blocks on an undrained pipe
    (the GUI stopped reading; not every such path has the quit guard armed)
    is abandoned after `_EXIT_FLUSH_LIMIT_S`: the exit after it still runs."""
    release = threading.Event()

    def blocked(_line: str, *_a: Any, **_k: Any) -> bool:
        release.wait(30.0)
        return True

    monkeypatch.setattr(main_module, "_EXIT_FLUSH_LIMIT_S", 0.2, raising=False)
    monkeypatch.setattr(main_module, "_println_bounded", blocked)
    t0 = time.monotonic()
    try:
        main_module._exit_println("info string quit: going")
    finally:
        release.set()
    assert time.monotonic() - t0 < 2.0
