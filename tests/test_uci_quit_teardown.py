"""A clean `quit` ends the process in order (#1739).

On the GPU a clean `quit` once ended in SIGSEGV (a NULL write inside the
interpreter, after every answer had been sent): the process was finalizing the
interpreter -- torch, Inductor's compiled graphs and CUDA-graph trees, the C
extensions' objects freed in no controlled order -- with the stdin quit guard
still running Python every 50 ms and threads we do not own alive. Now the guard
is joined before `main` returns, and a process launch runs its `atexit`
handlers at one point and leaves without finalizing (`leave_process`).
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import chess_anti_engine.uci.__main__ as main_module
from chess_anti_engine.uci.subprocess_client import LineReader, send_line
from tests._child_env import gpu_free_env
from tests.test_uci_smoke import _make_tiny_checkpoint

# Writes what happened at exit to the marker file: `atexit` when the atexit
# handlers ran, `finalized` when the interpreter's finalization tore down the
# launcher's module globals (after the atexit handlers), which `os._exit` skips.
_OBSERVER = """\
import atexit, os, sys
fd = os.open(sys.argv.pop(1), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
class _Sentinel:
    def __init__(self, write, fd):
        self.write, self.fd = write, fd
    def __del__(self):
        self.write(self.fd, b"finalized\\n")
_sentinel = _Sentinel(os.write, fd)
atexit.register(lambda: os.write(fd, b"atexit\\n"))
"""


def test_disarming_the_quit_guard_joins_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard is caught mid-look (its stdout check blocked); disarming it
    must not return while it still runs. Main only set the event and returned,
    leaving the guard to run Python into the interpreter's teardown."""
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
    script = tmp_path / "plain.py"
    script.write_text(_OBSERVER + "raise SystemExit(0)\n")
    rc = subprocess.run([sys.executable, str(script), str(marker)], timeout=60, check=False,
                        env=gpu_free_env(os.environ.copy())).returncode
    assert rc == 0
    assert marker.read_text().split() == ["atexit", "finalized"]


def test_a_clean_quit_runs_atexit_and_leaves_without_finalizing(tmp_path: Path) -> None:
    """A real engine process (`cli.main`, as `deepfin` and `python -m` run it):
    search, `quit`, status 0; the atexit handlers ran, the interpreter was
    not finalized."""
    checkpoint = _make_tiny_checkpoint(tmp_path)
    marker = tmp_path / "marker.txt"
    launcher = tmp_path / "launch.py"
    launcher.write_text(_OBSERVER + "from chess_anti_engine.uci.cli import main\n"
                        "raise SystemExit(main())\n")
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", ".")
    proc = subprocess.Popen(
        [sys.executable, "-u", str(launcher), str(marker), "--checkpoint", str(checkpoint),
         "--device", "cpu", "--no-compile"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=gpu_free_env(env),
    )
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
        assert proc.wait(timeout=30) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    assert marker.read_text().split() == ["atexit"]
