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
import subprocess
import sys
import threading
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
