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
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import chess_anti_engine.uci.__main__ as main_module
from chess_anti_engine.uci import cli
from chess_anti_engine.uci.subprocess_client import LineReader, send_line
from tests._child_env import gpu_free_env
from tests.test_uci_smoke import _make_tiny_checkpoint

# A `sitecustomize` that records what happened at exit in $EXIT_MARKER:
# `atexit` when the atexit handlers ran, `finalized` when the interpreter's
# finalization tore down this module's globals (after the atexit handlers) --
# which `os._exit` skips. Loaded at startup by any interpreter given its
# directory on PYTHONPATH, so the engine itself runs as `python -m`.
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
"""


def _observer_env(tmp_path: Path) -> dict[str, str]:
    """The environment that loads the observer; it writes `tmp_path/marker.txt`."""
    observer = tmp_path / "observer"
    observer.mkdir(exist_ok=True)
    (observer / "sitecustomize.py").write_text(_OBSERVER)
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
    handlers ran, the interpreter was not finalized."""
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
    assert marker.read_text().split() == ["returned", "0", "atexit", "finalized"]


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
    monkeypatch.setattr(main_module, "main", lambda: 7)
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
