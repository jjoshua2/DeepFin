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
        log_file = tmp_path / "engine.log"
        eng.send(f"setoption name LogFile value {log_file}")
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
        # LogFile has the record stderr dropped, and says once that stderr dropped it.
        logged = log_file.read_text()
        assert "injected" in logged
        assert logged.count("stderr is not taking log lines") == 1, logged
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


@pytest.fixture
def engine_logging(monkeypatch, tmp_path):
    """`_configure_logging` on a clean root logger with a LogFile-like file
    handler beside it; everything it changes is restored afterwards, torch's
    own handlers included (`_init_logs`, as at torch import)."""
    import torch._logging._internal as torch_logs

    from chess_anti_engine.uci import __main__ as uci_main

    root = logging.getLogger()
    log_file = tmp_path / "engine.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter(_FORMAT))
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)
    monkeypatch.setattr(warnings, "showwarning", warnings.showwarning)
    torch_logs._init_logs()  # torch's stderr handlers, as right after `import torch`
    uci_main._configure_logging("warning")
    root.addHandler(file_handler)
    try:
        yield log_file
    finally:
        # `monkeypatch.undo` puts back root's own handler list (and the hooks);
        # the handlers added here lived only on the replacement list.
        logging.captureWarnings(False)
        file_handler.close()
        monkeypatch.undo()
        torch_logs._init_logs()


def test_the_engines_logging_setup_is_bounded_and_captures_warnings(engine_logging) -> None:
    """`_configure_logging` installs the bounded handler (not a StreamHandler on
    stderr), routes `warnings` through logging, and installs the two
    uncaught-exception hooks."""
    del engine_logging
    root = logging.getLogger()
    ours = [type(h) for h in root.handlers if not type(h).__module__.startswith("_pytest")]
    assert ours == [bounded_stderr.BoundedStderrHandler, logging.FileHandler]
    assert warnings.showwarning.__module__ == "logging"  # captured by logging
    assert threading.excepthook is bounded_stderr.log_thread_exception
    assert sys.unraisablehook is bounded_stderr.log_unraisable


def _returns_within(fn, limit_s: float) -> tuple[bool, float]:
    t0 = time.monotonic()
    t = threading.Thread(target=fn, daemon=True)
    t.start()
    t.join(limit_s)
    return not t.is_alive(), time.monotonic() - t0


@pytest.mark.parametrize("name", ["torch", "torch._dynamo", "torch._inductor",
                                  "torch._inductor.cudagraph_trees"])
def test_a_torch_logger_record_to_a_full_pipe_returns_and_reaches_the_log_file(
    engine_logging, full_stderr, monkeypatch, name,
) -> None:
    """torch installs its own raw stderr handler (propagate off) on its loggers
    at import; `_configure_logging` removes it, so a torch record goes through
    the root handlers: bounded on stderr, and into a LogFile (#1774 review)."""
    log = logging.getLogger(name)
    monkeypatch.setattr(sys, "stderr", full_stderr)
    returned, took = _returns_within(lambda: log.warning("torch says %s", name), 3.0)
    assert returned, f"{name}: a torch warning is stuck writing to a full stderr pipe"
    assert took < 0.5, took
    assert not [h for h in log.handlers if bounded_stderr._writes_stderr(h)], log.handlers
    assert log.propagate
    assert f"torch says {name}" in engine_logging.read_text()


def test_a_dying_thread_on_a_full_pipe_ends_and_is_logged(engine_logging, full_stderr, monkeypatch) -> None:
    monkeypatch.setattr(sys, "stderr", full_stderr)

    def die() -> None:
        raise RuntimeError("thread died")

    t = threading.Thread(target=die, name="doomed-thread", daemon=True)
    t.start()
    t.join(3.0)
    assert not t.is_alive(), "threading.excepthook is stuck writing to a full stderr pipe"
    text = engine_logging.read_text()
    assert "Exception in thread doomed-thread" in text
    assert "RuntimeError: thread died" in text


def test_an_unraisable_exception_on_a_full_pipe_returns_and_is_logged(
    engine_logging, full_stderr, monkeypatch,
) -> None:
    monkeypatch.setattr(sys, "stderr", full_stderr)

    class Raises:
        def __del__(self) -> None:
            raise RuntimeError("finalizer raised")

    def drop() -> None:
        Raises()  # dropped at once: __del__ raises into sys.unraisablehook

    returned, took = _returns_within(drop, 3.0)
    assert returned, "sys.unraisablehook is stuck writing to a full stderr pipe"
    assert took < 0.5, took
    assert "RuntimeError: finalizer raised" in engine_logging.read_text()


def test_the_first_drop_is_noted_once_in_the_log_file(engine_logging, full_stderr, monkeypatch) -> None:
    monkeypatch.setattr(sys, "stderr", full_stderr)
    log = logging.getLogger("chess_anti_engine.uci.engine")
    for i in range(3):
        assert _returns_within(lambda i=i: log.error("record %d", i), 3.0)[0]
    text = engine_logging.read_text()
    assert all(f"record {i}" in text for i in range(3)), text
    assert text.count("stderr is not taking log lines") == 1, text


# -- structural: no raw stderr on the modules a go reaches ---------------------

_PKG = Path(__file__).resolve().parents[1] / "chess_anti_engine"
# Not on a go's path, or the bounded choke points themselves: `__main__.py`
# has its own scan with an allow-list (`test_uci_quit_blocked_stdout.py`);
# `selfcheck.py` / `cli.py` are the self-check CLI and the import refusal;
# `stderr_note.py` / `bounded_stderr.py` are the bounded writers; `perft.py`
# is a CLI.
_SCAN_EXCLUDED = {"uci/__main__.py", "uci/selfcheck.py", "uci/cli.py", "uci/stderr_note.py",
                  "encoding/perft.py"}


def _go_path_modules() -> list[Path]:
    paths = [*sorted((_PKG / "uci").glob("*.py")), *sorted((_PKG / "moves").glob("*.py")),
             *sorted((_PKG / "mcts").glob("*.py")), *sorted((_PKG / "encoding").glob("*.py")),
             *sorted(_PKG.glob("inference*.py")), _PKG / "tablebase.py"]
    return [p for p in paths if p.relative_to(_PKG).as_posix() not in _SCAN_EXCLUDED]


_RAW_IMPORTS = {("sys", "stderr"), ("sys", "__stderr__"), ("warnings", "warn"),
                ("traceback", "print_exc"), ("traceback", "print_exception"),
                ("traceback", "print_stack"), ("traceback", "print_tb")}


def _raw_stderr_uses(source: str) -> list[tuple[int, str]]:
    """Every construct in ``source`` that writes to, or hands out, stderr
    without the bounded writer: `sys.stderr` / `sys.__stderr__`, `stderr`
    imported from sys, a `print(file=...)` not to stdout, `traceback.print_*`,
    `os.write(2, ...)`, and `warnings.warn` however imported."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Attribute) and node.attr in ("stderr", "__stderr__")
                and isinstance(node.value, ast.Name) and node.value.id == "sys"):
            found.append((node.lineno, f"sys.{node.attr}"))
        if isinstance(node, ast.ImportFrom) and node.module in ("sys", "warnings", "traceback"):
            found.extend((node.lineno, f"from {node.module} import {alias.name}")
                         for alias in node.names if (node.module, alias.name) in _RAW_IMPORTS)
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "print":
            found.extend((node.lineno, f"print(file={ast.unparse(kw.value)})")
                         for kw in node.keywords
                         if kw.arg == "file" and ast.unparse(kw.value) != "sys.stdout")
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            owner, attr = func.value.id, func.attr
            if owner == "traceback" and attr.startswith("print"):
                found.append((node.lineno, f"traceback.{attr}"))
            if owner == "os" and attr == "write" and node.args and ast.unparse(node.args[0]) == "2":
                found.append((node.lineno, "os.write(2, ...)"))
            if owner == "warnings" and attr == "warn":
                found.append((node.lineno, "warnings.warn"))
    return found


def test_no_module_on_a_go_path_writes_raw_stderr() -> None:
    """Structural: the UCI engine's command and search threads run these
    modules mid-session; their stderr lines go through logging (bounded) or
    `stderr_line`, never raw (#1774: `engine.py`'s health-check line, and the
    search thread's one-shot decode-fallback line in `moves/encode.py`)."""
    modules = _go_path_modules()
    assert any(p.name == "encode.py" for p in modules)
    assert any(p.name == "engine.py" for p in modules)
    stray = [(p.relative_to(_PKG).as_posix(), line, what)
             for p in modules for line, what in _raw_stderr_uses(p.read_text())]
    assert not stray, f"raw stderr use on a go's path: {stray}"


@pytest.mark.parametrize("planted", [
    'print("x", file=sys.stderr)',
    "sys.stderr.write('x')",
    "out = sys.__stderr__",
    "from sys import stderr",
    "traceback.print_exc()",
    "from traceback import print_exc",
    'os.write(2, b"x")',
    'warnings.warn("x")',
    "from warnings import warn",
])
def test_the_go_path_scan_sees_each_way_to_reach_stderr(planted: str) -> None:
    assert _raw_stderr_uses(planted), planted
    assert not _raw_stderr_uses('print("x")\nprint("y", file=sys.stdout)\nos.write(1, b"x")')


def test_nothing_in_the_package_reinstalls_torchs_stderr_handlers() -> None:
    """`route_stderr_loggers_to_root` runs once, at startup; a later
    `torch._logging.set_logs` (or `_init_logs`) would put torch's raw stderr
    handlers back. Nothing in the package may call them."""
    def called(node: ast.AST) -> str | None:
        if not isinstance(node, ast.Call):
            return None
        func = node.func
        return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None

    calls = [(path.relative_to(_PKG).as_posix(), getattr(node, "lineno", 0))
             for path in sorted(_PKG.rglob("*.py"))
             for node in ast.walk(ast.parse(path.read_text()))
             if called(node) in ("set_logs", "_init_logs")]
    assert not calls, calls
