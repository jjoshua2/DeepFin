"""#1774: a mid-session stderr line cannot block the thread that answers commands.

The stall guard watches stdout only. A GUI that never reads the engine's stderr
lets that pipe fill; a plain logging ``StreamHandler`` (or a warning's default
``showwarning``) then blocks the writing thread inside ``write(2, ...)`` with
no bound. On the command thread that is every later command unanswered, the
next ``isready`` included. The engine's logging now writes each record through
`bounded_stderr.stderr_line` (`BoundedStderrHandler`), and warnings are routed
through logging, so a full stderr drops the line instead.

The real-process tests own the engine's stderr pipe: they shrink it to one page
and fill it from their own non-blocking write end (a separate open file
description, so the engine's end stays blocking), then make one ``setoption``
handler log mid-session on the command thread. Linux only; CPU only.
"""
from __future__ import annotations

import ast
import contextlib
import fcntl
import logging
import os
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine import bounded_stderr
from tests._child_env import gpu_free_env
from tests.test_uci_smoke import _make_tiny_checkpoint

_F_SETPIPE_SZ = 1031
_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"

# The engine with one `setoption` handler replaced by a fault that writes to
# stderr mid-session, on the command thread: a raise (the dispatcher logs it
# with its traceback, `Engine.dispatch`) or a warning.
_LAUNCHER = """
import os
import warnings

from chess_anti_engine.uci import engine as uci_engine

mode = os.environ["DEEPFIN_TEST_STDERR_FAULT"]


def fault(self, value):
    if mode == "raise":
        raise RuntimeError("injected handler fault " + "x" * 2000)
    warnings.warn("injected mid-session warning " + "x" * 2000, RuntimeWarning, stacklevel=1)


uci_engine.Engine._SETOPTION_HANDLERS["ponder"] = fault
from chess_anti_engine.uci.cli import main
raise SystemExit(main())
"""


class _Engine:
    """The UCI engine with a stderr pipe this rig never reads and can fill."""

    def __init__(self, tmp_path: Path, mode: str) -> None:
        launcher = tmp_path / "launch_engine.py"
        launcher.write_text(_LAUNCHER)
        checkpoint = _make_tiny_checkpoint(tmp_path)
        r, w = os.pipe()
        fcntl.fcntl(r, _F_SETPIPE_SZ, 4096)
        # Own open file description: O_NONBLOCK here does not reach the engine.
        self._filler = os.open(f"/proc/self/fd/{w}", os.O_WRONLY | os.O_NONBLOCK)
        self._err_r = r
        env = {**os.environ, "PYTHONPATH": ".", "CUDA_VISIBLE_DEVICES": "",
               "DEEPFIN_TEST_STDERR_FAULT": mode}
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(launcher),
             "--checkpoint", str(checkpoint), "--device", "cpu", "--no-compile"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=w, bufsize=0,
            env=gpu_free_env(env),
        )
        os.close(w)
        self.lines: list[str] = []
        self._cond = threading.Condition()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self.proc.stdout is not None
        for raw in iter(self.proc.stdout.readline, b""):
            with self._cond:
                self.lines.append(raw.decode(errors="replace").rstrip("\n"))
                self._cond.notify_all()

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()

    def wait_for(self, want: str, timeout_s: float) -> list[str] | None:
        """The stdout lines read so far once one starts with ``want``; None if
        none does within ``timeout_s``."""
        start = len(self.lines)
        with self._cond:
            ok = self._cond.wait_for(
                lambda: any(s.startswith(want) for s in self.lines[start:]), timeout_s)
            return list(self.lines) if ok else None

    def fill_stderr(self) -> None:
        """Fill the stderr pipe to the brim; any blocking write to it now blocks."""
        for chunk in (4096, 512, 1):  # a non-blocking write refuses more than the room left
            with contextlib.suppress(BlockingIOError):
                while True:
                    os.write(self._filler, b"#" * chunk)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(10)
        for fd in (self._err_r, self._filler):
            with contextlib.suppress(OSError):
                os.close(fd)
        for stream in (self.proc.stdin, self.proc.stdout):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs F_SETPIPE_SZ and /proc")
@pytest.mark.parametrize("mode", ["raise", "warn"])
def test_a_mid_session_stderr_line_to_a_full_pipe_does_not_block_the_command_thread(
    tmp_path: Path, mode: str,
) -> None:
    eng = _Engine(tmp_path, mode)
    try:
        eng.send("uci")
        assert eng.wait_for("uciok", 120.0) is not None
        eng.send("isready")
        assert eng.wait_for("readyok", 120.0) is not None
        eng.fill_stderr()
        eng.send("setoption name Ponder value true")  # the fault writes to stderr
        eng.send("isready")
        lines = eng.wait_for("readyok", 10.0)
        assert lines is not None, (
            f"{mode}: no readyok after a mid-session stderr line to a full pipe -- "
            f"the command thread is blocked writing it; last lines {eng.lines[-5:]}")
        if mode == "raise":
            # The dispatcher's stdout line follows its log record: it got past it.
            assert any(s.startswith("info string error handling CmdSetOption") for s in lines)
        eng.send("quit")
        assert eng.proc.wait(30) == 0
    finally:
        eng.close()


# -- the handler itself, in process -------------------------------------------


def _full_pipe() -> tuple[int, int]:
    """A pipe nobody reads, filled until a write would block."""
    r, w = os.pipe()
    os.set_blocking(w, False)
    for chunk in (65536, 4096, 1):
        with contextlib.suppress(BlockingIOError):
            while True:
                os.write(w, b"x" * chunk)
    os.set_blocking(w, True)
    return r, w


def _drain(r: int) -> bytes:
    os.set_blocking(r, False)
    out = b""
    with contextlib.suppress(BlockingIOError, OSError):
        while chunk := os.read(r, 1 << 20):
            out += chunk
    return out


@pytest.fixture
def full_stderr(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """A stream on a full pipe, drained afterwards so a writer stuck in it is
    released instead of outliving the test."""
    r, w = _full_pipe()
    stream = os.fdopen(w, "w")
    try:
        yield stream
    finally:
        monkeypatch.undo()
        for _ in range(50):
            _drain(r)
            time.sleep(0.01)
        with contextlib.suppress(OSError):
            stream.close()
        os.close(r)


def _logger(handler: logging.Handler) -> logging.Logger:
    log = logging.getLogger(f"test_uci_stderr_full_midsession.{id(handler)}")
    log.propagate = False
    log.handlers = [handler]
    log.setLevel(logging.DEBUG)
    return log


def test_a_record_to_a_full_pipe_returns_within_the_bound(full_stderr, monkeypatch) -> None:
    handler = bounded_stderr.BoundedStderrHandler()
    handler.setFormatter(logging.Formatter(_FORMAT))
    log = _logger(handler)
    monkeypatch.setattr(sys, "stderr", full_stderr)
    t = threading.Thread(target=lambda: log.error("dispatch failed", exc_info=(
        RuntimeError, RuntimeError("boom"), None)), daemon=True)
    t0 = time.monotonic()
    t.start()
    t.join(2.0)
    assert not t.is_alive(), "the logging call is stuck writing to a full stderr pipe"
    assert time.monotonic() - t0 < 0.5


def test_a_healthy_pipe_gets_exactly_what_the_stream_handler_wrote(monkeypatch) -> None:
    record = logging.LogRecord("x.y", logging.WARNING, __file__, 1, "hello %s", ("there",), None)
    formatter = logging.Formatter(_FORMAT)
    expected = formatter.format(record) + "\n"
    r, w = os.pipe()
    stream = os.fdopen(w, "w")
    try:
        monkeypatch.setattr(sys, "stderr", stream)
        handler = bounded_stderr.BoundedStderrHandler()
        handler.setFormatter(formatter)
        handler.handle(record)
        monkeypatch.undo()
        deadline = time.monotonic() + 2.0
        got = b""
        while time.monotonic() < deadline and len(got) < len(expected):
            got += _drain(r)
            time.sleep(0.01)
        assert got.decode() == expected
    finally:
        with contextlib.suppress(OSError):
            stream.close()
        os.close(r)


def test_a_record_that_cannot_be_formatted_neither_raises_nor_writes_raw(monkeypatch) -> None:
    """`Handler.handleError` prints a traceback straight to sys.stderr (no bound);
    the bounded handler must not fall back to it."""
    sink: list[str] = []
    monkeypatch.setattr(bounded_stderr, "stderr_line", lambda line, **_k: bool(sink.append(line)))
    handler = bounded_stderr.BoundedStderrHandler()

    def raw_write(*_a, **_k):
        raise AssertionError("handleError reached sys.stderr")

    monkeypatch.setattr(handler, "handleError", raw_write)
    record = logging.LogRecord("x", logging.ERROR, __file__, 1, "%d", ("not a number",), None)
    handler.handle(record)  # must not raise
    assert len(sink) == 1, sink
    assert "could not be formatted" in sink[0], sink


def test_the_engines_logging_setup_is_bounded_and_captures_warnings(monkeypatch) -> None:
    """`_configure_logging` installs the bounded handler (not a StreamHandler on
    stderr) and routes `warnings` through logging."""
    from chess_anti_engine.uci import __main__ as uci_main

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    saved_showwarning = warnings.showwarning
    try:
        uci_main._configure_logging("warning")
        assert [type(h) for h in root.handlers] == [bounded_stderr.BoundedStderrHandler]
        assert warnings.showwarning is not saved_showwarning  # captured by logging
    finally:
        logging.captureWarnings(False)
        warnings.showwarning = saved_showwarning
        for h in root.handlers:
            root.removeHandler(h)


def test_the_engine_module_writes_no_raw_stderr() -> None:
    """Structural: `engine.py` runs on the command and search threads mid-session;
    its stderr lines go through logging (bounded) or `stderr_line`, never a raw
    `print(file=sys.stderr)` / `sys.stderr` / `warnings.warn`."""
    path = Path(__file__).resolve().parents[1] / "chess_anti_engine" / "uci" / "engine.py"
    tree = ast.parse(path.read_text())
    found = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and node.attr in ("stderr", "__stderr__")
                and isinstance(node.value, ast.Name) and node.value.id == "sys"):
            found.append((node.lineno, f"sys.{node.attr}"))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "warnings"
                and node.func.attr == "warn"):
            found.append((node.lineno, "warnings.warn"))
    assert not found, f"raw stderr use in engine.py: {found}"
