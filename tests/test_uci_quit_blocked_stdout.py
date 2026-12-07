"""`quit` must exit within a fixed bound even when the GUI stopped reading stdout.

A GUI (or tournament manager) that stops draining our stdout leaves the search
thread blocked inside ``write`` while it holds the print lock. Before the
bounded quit path, `quit`'s own "search did not stop ... parked" line then
waited on that lock forever: the process never exited and kept its evaluator,
device context and threads (a leaked GPU holder after the manager's quit).

The rig owns the engine's stdout pipe: it shrinks it to one page and fills it
from its own non-blocking write end (a separate open file description, so the
engine's end stays blocking), then waits until ``/proc`` shows an engine
thread inside ``write(1, ...)``. Linux only; CPU only.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.test_uci_smoke import _make_tiny_checkpoint
from tests._child_env import gpu_free_env

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="needs /proc and F_SETPIPE_SZ",
)

_F_SETPIPE_SZ = 1031
# `quit` with a blocked stdout exits about 2 s after a writer blocks (the guard's
# 1.7 s stall window, one 0.05 s look, the 0.25 s-bounded stderr note): measured
# 1.87-2.09 s under two busy loops, about 2.4 s under heavier load. The block
# itself comes at most about 1 s after `quit` (stop latency), so the exit is
# within about 3 s of `quit` by construction. The tests allow `_SLACK_S` over
# the 2.0 s target for a loaded CI box (2.7 s, still far from "never exits":
# before the fix the process never exited).
QUIT_BOUND_S = 2.0
_SLACK_S = 0.7
# `_handle_stop` waits at most this (engine `_GO_WAIT_NO_CLOCK_S`) for the search,
# then parks it; a parked thread is silenced inside the print lock. So a writer
# that is going to block does so within about this long of `quit`.
_STOP_LATENCY_S = 1.0
# How long a pre-fix run is watched before it counts as "never exits".
_NEVER_S = 10.0


def _descendants(pid: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as fh:
                stat = fh.read()
        except OSError:
            continue
        ppid = int(stat.rsplit(")", 1)[1].split()[1])
        children.setdefault(ppid, []).append(int(entry))
    out: set[int] = set()
    todo = [pid]
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in out:
                out.add(child)
                todo.append(child)
    return out


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class _Engine:
    """The UCI engine on a stdout pipe this rig can stop draining."""

    def __init__(self, checkpoint: Path, stderr_path: Path, *,
                 launcher: Path | None = None, env_extra: dict[str, str] | None = None) -> None:
        r, w = os.pipe()
        fcntl.fcntl(r, _F_SETPIPE_SZ, 4096)
        # Own open file description: O_NONBLOCK here does not reach the engine.
        self._filler = os.open(f"/proc/self/fd/{w}", os.O_WRONLY | os.O_NONBLOCK)
        env = {**os.environ, "PYTHONPATH": ".", "CUDA_VISIBLE_DEVICES": "", **(env_extra or {})}
        self._stderr = stderr_path.open("w")
        entry = [str(launcher)] if launcher is not None else ["-m", "chess_anti_engine.uci"]
        self.proc = subprocess.Popen(
            [sys.executable, "-u", *entry,
             "--checkpoint", str(checkpoint), "--device", "cpu", "--no-compile"],
            stdin=subprocess.PIPE, stdout=w, stderr=self._stderr, bufsize=0, env=gpu_free_env(env),
        )
        os.close(w)
        self._r = r
        self._buf = b""
        self.lines: list[str] = []
        self._filled = 0

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()

    def read_until(self, want: str, timeout_s: float = 120.0) -> list[str]:
        """Drain stdout until a line starts with ``want``; the lines read."""
        deadline = time.monotonic() + timeout_s
        start = len(self.lines)
        while time.monotonic() < deadline:
            if any(s.startswith(want) for s in self.lines[start:]):
                return self.lines[start:]
            self._drain_once(0.05)
        raise AssertionError(f"no {want!r} within {timeout_s}s: {self.lines[start:][-5:]}")

    def _drain_once(self, wait_s: float) -> None:
        r, _, _ = select.select([self._r], [], [], wait_s)
        if not r:
            return
        chunk = os.read(self._r, 65536)
        if self._filled:
            # The rig's own filler bytes come first: drop them.
            skip = min(self._filled, len(chunk))
            chunk, self._filled = chunk[skip:], self._filled - skip
        self._buf += chunk
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            self.lines.append(line.decode(errors="replace"))

    def block_stdout(self) -> None:
        """Fill the pipe to the brim; any engine write now blocks."""
        assert not self._buf, "drain whole lines before blocking"
        while True:
            try:
                n = os.write(self._filler, b"#" * 512)
            except BlockingIOError:
                break
            self._filled += n

    def drop_stdout_reader(self) -> None:
        """Close every read end of the engine's stdout: its writes now fail
        with EPIPE (the GUI died)."""
        for fd in (self._r, self._filler):
            os.close(fd)
        self._r = os.open(os.devnull, os.O_RDONLY)
        self._filler = os.open(os.devnull, os.O_WRONLY)

    def blocked_in_write(self) -> bool:
        """An engine thread sits in write(1, ...) now (x86-64/arm64 nr 1/64)."""
        nr = {"x86_64": "1", "aarch64": "64"}.get(os.uname().machine, "1")
        try:
            tids = os.listdir(f"/proc/{self.proc.pid}/task")
        except OSError:
            return False
        for tid in tids:
            try:
                with open(f"/proc/{self.proc.pid}/task/{tid}/syscall") as fh:
                    fields = fh.read().split()
            except OSError:
                continue
            if fields[:2] == [nr, "0x1"]:
                return True
        return False

    def wait_blocked_in_write(self, timeout_s: float = 60.0) -> None:
        """Until an engine thread sits in write(1, ...)."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.blocked_in_write():
                return
            time.sleep(0.05)
        raise AssertionError("no engine thread blocked in write(stdout)")

    def wait_exit(self, timeout_s: float) -> float | None:
        """Seconds until the engine exited, without draining stdout; None if not."""
        t0 = time.monotonic()
        try:
            self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return None
        return time.monotonic() - t0

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(10)
        for fd in (self._r, self._filler):
            try:
                os.close(fd)
            except OSError:
                pass
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        self._stderr.close()


@pytest.fixture
def engine(tmp_path: Path):
    eng = _Engine(_make_tiny_checkpoint(tmp_path), tmp_path / "engine.stderr")
    eng.send("uci")
    eng.read_until("uciok")
    eng.send("isready")
    eng.read_until("readyok")
    yield eng
    eng.close()


def _stderr_text(tmp_path: Path) -> str:
    return (tmp_path / "engine.stderr").read_text(errors="replace")


def _assert_quits_within_bound(engine: _Engine, tmp_path: Path) -> None:
    helpers = _descendants(engine.proc.pid)
    engine.send("quit")
    took = engine.wait_exit(_NEVER_S)
    assert took is not None, (
        f"quit with stdout blocked did not exit within {_NEVER_S}s\n{_stderr_text(tmp_path)[-2000:]}"
    )
    assert took <= QUIT_BOUND_S + _SLACK_S, f"quit took {took:.2f}s > {QUIT_BOUND_S}s"
    # Exit status 1: the search could not be quiesced (as for any quit whose
    # search ignored stop), not a clean 0.
    assert engine.proc.returncode == 1, _stderr_text(tmp_path)[-2000:]
    assert "stdout is not being read" in _stderr_text(tmp_path)
    # Nothing the engine started outlives it (a helper still holding a device).
    deadline = time.monotonic() + 2.0
    while any(_alive(p) for p in helpers) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not [p for p in helpers if _alive(p)], f"helpers survived quit: {helpers}"


# Test-only faults, injected before `main()` runs (never product code):
# DEEPFIN_TEST_TEARDOWN_S: Engine.close sleeps that long, then the real close
#   runs and DEEPFIN_TEST_CLOSED_MARK is written (proof the cleanup completed).
# DEEPFIN_TEST_BUILD_SLEEP_S: the startup model load sleeps that long.
# DEEPFIN_TEST_STDIN_FAIL_ON: reading that stdin line raises OSError(5), like
#   a broken terminal.
# DEEPFIN_TEST_EOF_STALL_S: the guard's window after stdin EOF
#   (`_EOF_STDOUT_STALL_S`, 60 s) shortened, so a test need not wait 60 s.
_LAUNCHER = """
import os, sys, time
sys.path.insert(0, os.getcwd())
td = os.environ.get("DEEPFIN_TEST_TEARDOWN_S")
if td:
    import chess_anti_engine.uci.engine as e
    real_close = e.Engine.close
    def close(self, *a, **k):
        time.sleep(float(td))
        out = real_close(self, *a, **k)
        with open(os.environ["DEEPFIN_TEST_CLOSED_MARK"], "w") as fh:
            fh.write("closed")
        return out
    e.Engine.close = close
fail_on = os.environ.get("DEEPFIN_TEST_STDIN_FAIL_ON")
if fail_on:
    class _FailingStdin:
        def __init__(self, inner):
            self._inner = inner
        def __iter__(self):
            return self
        def __next__(self):
            line = self._inner.readline()
            if not line:
                raise StopIteration
            if line.strip() == fail_on:
                raise OSError(5, "Input/output error")
            return line
        def __getattr__(self, name):
            return getattr(self._inner, name)
    sys.stdin = _FailingStdin(sys.stdin)
eof_stall = os.environ.get("DEEPFIN_TEST_EOF_STALL_S")
if eof_stall:
    import chess_anti_engine.uci.__main__ as m
    m._EOF_STDOUT_STALL_S = float(eof_stall)
bs = os.environ.get("DEEPFIN_TEST_BUILD_SLEEP_S")
if bs:
    import chess_anti_engine.uci.__main__ as m
    real_load = m._load_models
    def load(*a, **k):
        time.sleep(float(bs))
        return real_load(*a, **k)
    m._load_models = load
from chess_anti_engine.uci.cli import main
raise SystemExit(main())
"""


@pytest.fixture
def launcher(tmp_path: Path) -> Path:
    path = tmp_path / "launch_engine.py"
    path.write_text(_LAUNCHER)
    return path


def _ready(eng: _Engine) -> _Engine:
    eng.send("uci")
    eng.read_until("uciok")
    eng.send("isready")
    eng.read_until("readyok")
    return eng


def test_quit_exits_within_bound_while_the_search_is_blocked_writing(
    engine: _Engine, tmp_path: Path,
) -> None:
    engine.send("position startpos")
    engine.send("go infinite")
    engine.read_until("info")
    engine.block_stdout()
    engine.wait_blocked_in_write()
    _assert_quits_within_bound(engine, tmp_path)


def test_quit_during_a_search_sent_the_moment_stdout_fills(
    engine: _Engine, tmp_path: Path,
) -> None:
    # No wait for a writer to block: the quit races the search's next line,
    # which may block only after `quit` arrived (later still under load). The
    # bound runs from whichever came later: `quit`, or the writer blocking.
    engine.send("position startpos")
    engine.send("go infinite")
    engine.read_until("info")
    engine.block_stdout()
    helpers = _descendants(engine.proc.pid)
    engine.send("quit")
    t_quit = t_ref = time.monotonic()
    seen_block = False
    deadline = t_ref + _NEVER_S
    while engine.proc.poll() is None and time.monotonic() < deadline:
        if not seen_block and engine.blocked_in_write():
            seen_block, t_ref = True, max(t_ref, time.monotonic())
        time.sleep(0.01)
    assert engine.proc.poll() is not None, (
        f"no exit within {_NEVER_S}s\n{_stderr_text(tmp_path)[-2000:]}")
    took = time.monotonic() - t_ref
    assert took <= QUIT_BOUND_S + _SLACK_S, (
        f"exit took {took:.2f}s after {'the writer blocked' if seen_block else 'quit'}")
    # And from `quit` itself: the block comes within the stop latency, so a
    # regression that delays it (stop no longer prompt) fails here instead of
    # being absorbed by the moving reference above.
    from_quit = time.monotonic() - t_quit
    assert from_quit <= QUIT_BOUND_S + _STOP_LATENCY_S + _SLACK_S, (
        f"exit took {from_quit:.2f}s after quit")
    # 0 if the search stopped before its next write, 1 if that write blocked.
    assert engine.proc.returncode in (0, 1)
    assert not [p for p in helpers if _alive(p)]


def test_quit_after_stop_parked_a_search_blocked_writing(
    engine: _Engine, tmp_path: Path,
) -> None:
    # `stop` parks the blocked search after 1 s and answers from the fallback;
    # that bestmove itself waits for stdout. The quit behind it still exits.
    engine.send("position startpos")
    engine.send("go infinite")
    engine.read_until("info")
    engine.block_stdout()
    engine.wait_blocked_in_write()
    engine.send("stop")
    time.sleep(1.5)
    assert engine.proc.poll() is None
    _assert_quits_within_bound(engine, tmp_path)


def test_stdin_eof_with_stdout_blocked_exits_within_bound(
    engine: _Engine, tmp_path: Path,
) -> None:
    # The GUI closed our stdin but still holds (and does not drain) our stdout.
    # EOF ends the session like `quit`; the exit path's bounded print finds
    # stdout stuck and leaves.
    engine.send("position startpos")
    engine.send("go infinite")
    engine.read_until("info")
    engine.block_stdout()
    engine.wait_blocked_in_write()
    assert engine.proc.stdin is not None
    engine.proc.stdin.close()
    took = engine.wait_exit(_NEVER_S)
    assert took is not None, f"no exit within {_NEVER_S}s\n{_stderr_text(tmp_path)[-2000:]}"
    assert took <= QUIT_BOUND_S + _SLACK_S, f"exit took {took:.2f}s > {QUIT_BOUND_S}s"
    assert engine.proc.returncode == 1


# The shortened EOF window the real-process EOF case runs with (60 s in production).
_TEST_EOF_STALL_S = 4.0


@pytest.mark.parametrize("end", ["eof", "read_error"])
def test_input_ending_while_the_main_thread_is_blocked_writing_exits_within_bound(
    tmp_path: Path, launcher: Path, end: str,
) -> None:
    """#1764 (review B on #1757): the main thread's OWN write blocks (a `uci`
    answered into a full, undrained stdout), then input ends without `quit`:
    EOF, or a stdin read error. The main thread never gets back to its
    `finally`, so only the stdout-stall guard can end the session; it was
    armed only by `quit`, and the process never exited (over 30 s on main
    793b63b88). Now every end of input arms it. A read error: exit 1 within
    the `quit` bound. EOF (#1770 review B): exit 1 at the long EOF window --
    not before it, since a reader that merely pauses must keep its output --
    shortened here to `_TEST_EOF_STALL_S`."""
    eng = _Engine(_make_tiny_checkpoint(tmp_path), tmp_path / "engine.stderr", launcher=launcher,
                  env_extra={"DEEPFIN_TEST_STDIN_FAIL_ON": "inject-read-error",
                             "DEEPFIN_TEST_EOF_STALL_S": str(_TEST_EOF_STALL_S)})
    try:
        _ready(eng)
        eng.block_stdout()
        eng.send("uci")  # its answer blocks the main thread in write(stdout)
        eng.wait_blocked_in_write()
        if end == "eof":
            assert eng.proc.stdin is not None
            eng.proc.stdin.close()
        else:
            eng.send("inject-read-error")
        bound = _TEST_EOF_STALL_S + (QUIT_BOUND_S - 1.7) if end == "eof" else QUIT_BOUND_S
        took = eng.wait_exit(bound + _NEVER_S)
        assert took is not None, (
            f"no exit within {bound + _NEVER_S}s of the end of input\n{_stderr_text(tmp_path)[-2000:]}")
        assert took <= bound + _SLACK_S, f"exit took {took:.2f}s > {bound}s"
        if end == "eof":
            assert took >= _TEST_EOF_STALL_S - 0.2, f"EOF exited at {took:.2f}s, before its window"
        assert eng.proc.returncode == 1, _stderr_text(tmp_path)[-2000:]
        assert "stdout is not being read" in _stderr_text(tmp_path)
    finally:
        eng.close()


def _drain_to_exit(eng: _Engine, timeout_s: float) -> None:
    """Read stdout until the engine exited and the pipe is empty."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        r, _, _ = select.select([eng._r], [], [], 0.05)
        if r:
            chunk = os.read(eng._r, 65536)
            if not chunk:
                break  # every write end closed: the engine is gone
            eng._buf += chunk
            while b"\n" in eng._buf:
                line, eng._buf = eng._buf.split(b"\n", 1)
                eng.lines.append(line.decode(errors="replace"))
        elif eng.proc.poll() is not None:
            break
    eng.proc.wait(timeout=max(0.1, deadline - time.monotonic()))


def test_a_reader_that_pauses_after_eof_gets_every_line(tmp_path: Path) -> None:
    """#1770 review B: `engine < cmds | less`. 40 `uci`, `isready`, then EOF,
    with a reader that starts 3 s late. The main thread blocks writing the
    answers, the reader is merely paused, and must get everything with a
    clean exit 0 -- as on main. At 22ec8790e EOF armed the 1.7 s guard and
    killed the session: rc 1, 28 of 40 `uciok`, no `readyok`."""
    eng = _Engine(_make_tiny_checkpoint(tmp_path), tmp_path / "engine.stderr")
    try:
        assert eng.proc.stdin is not None
        eng.proc.stdin.write(("uci\n" * 40 + "isready\n").encode())
        eng.proc.stdin.close()
        eng.wait_blocked_in_write()  # the pause really holds a writer
        time.sleep(3.0)
        _drain_to_exit(eng, 120.0)
        assert eng.proc.returncode == 0, _stderr_text(tmp_path)[-2000:]
        assert sum(1 for ln in eng.lines if ln == "uciok") == 40, eng.lines[-5:]
        assert eng.lines.count("readyok") == 1, eng.lines[-5:]
        assert "stdout is not being read" not in _stderr_text(tmp_path)
    finally:
        eng.close()


def test_stdin_eof_after_the_gui_closed_our_stdout_exits_on_epipe(
    engine: _Engine, tmp_path: Path,
) -> None:
    # The GUI died: no reader on our stdout, then EOF. Writes fail with EPIPE
    # instead of blocking; the engine exits promptly (it does not spin), with
    # the status it had before this change (0: the search stopped and joined).
    engine.send("position startpos")
    engine.send("go infinite")
    engine.read_until("info")
    engine.drop_stdout_reader()
    time.sleep(1.0)
    assert engine.proc.stdin is not None
    engine.proc.stdin.close()
    took = engine.wait_exit(_NEVER_S)
    assert took is not None, f"no exit within {_NEVER_S}s\n{_stderr_text(tmp_path)[-2000:]}"
    assert took <= QUIT_BOUND_S + _SLACK_S, f"exit took {took:.2f}s > {QUIT_BOUND_S}s"
    assert engine.proc.returncode == 0


def test_a_normal_quit_is_unchanged(tmp_path: Path) -> None:
    # stdout drained throughout: a search to its bestmove, then quit. Exit 0
    # and nothing printed after the bestmove (no quit-path line, no guard).
    eng = _Engine(_make_tiny_checkpoint(tmp_path), tmp_path / "engine.stderr")
    try:
        eng.send("uci")
        eng.read_until("uciok")
        eng.send("isready")
        eng.read_until("readyok")
        eng.send("position startpos")
        eng.send("go nodes 8")
        eng.read_until("bestmove")
        eng.send("quit")
        t0 = time.monotonic()
        while eng.proc.poll() is None and time.monotonic() - t0 < 30:
            eng._drain_once(0.05)
        eng._drain_once(0.0)
        assert eng.proc.returncode == 0
        assert eng.lines[-1].startswith("bestmove")
        assert "stdout is not being read" not in _stderr_text(tmp_path)
    finally:
        eng.close()


@pytest.fixture
def pipe_stdout(monkeypatch: pytest.MonkeyPatch):
    """A real one-page pipe for sys.stdout; the stuck latch cleared after.
    The test installs it (`_install`): pytest's capture resumes between
    fixture setup and the call and would put its own stdout back."""
    from chess_anti_engine.uci import engine as engine_module

    r, w = os.pipe()
    fcntl.fcntl(r, _F_SETPIPE_SZ, 4096)
    out = open(w, "w", buffering=1, closefd=True)  # noqa: SIM115
    engine_module._STDOUT_STUCK.clear()
    try:
        yield r, w, lambda: monkeypatch.setattr(sys, "stdout", out)
    finally:
        engine_module._STDOUT_STUCK.clear()
        os.close(r)  # first: a writer blocked on the full pipe now gets EPIPE
        with contextlib.suppress(OSError):
            out.close()


def test_bounded_print_writes_what_println_writes(pipe_stdout) -> None:
    from chess_anti_engine.uci.engine import _println, _println_bounded, stdout_stuck

    r, _w, install = pipe_stdout
    install()
    assert _println("info string a") is True
    assert _println_bounded("info string a") is True
    assert os.read(r, 4096) == b"info string a\ninfo string a\n"
    assert not stdout_stuck()


def test_bounded_print_skips_the_line_when_the_print_lock_is_held(pipe_stdout) -> None:
    from chess_anti_engine.uci.engine import _PRINT_LOCK, _println_bounded, stdout_stuck

    r, _w, install = pipe_stdout
    install()
    held, release = threading.Event(), threading.Event()

    def writer_stuck_in_write() -> None:
        with _PRINT_LOCK:
            held.set()
            release.wait(10)

    th = threading.Thread(target=writer_stuck_in_write, daemon=True)
    th.start()
    assert held.wait(5)
    try:
        result: list[bool] = []
        t0 = time.monotonic()
        caller = threading.Thread(target=lambda: result.append(_println_bounded("info string x")),
                                  daemon=True)
        caller.start()
        caller.join(3.0)
        took = time.monotonic() - t0
        assert result == [False], "bounded print waited on the held print lock"
        assert took < 1.0
        assert stdout_stuck()
        # Each later quit-path line waits its own bounded try again.
        assert _println_bounded("info string y") is False
        r_ready, _, _ = select.select([r], [], [], 0)
        assert not r_ready  # nothing was written while the lock was held
    finally:
        release.set()
        th.join(5)
    # The lock is free again: the next bounded print gets it and clears the flag.
    assert _println_bounded("info string z") is True
    assert not stdout_stuck()
    assert os.read(r, 4096) == b"info string z\n"



# -- the guard's trigger: a writer actually blocked, never a late reader ---------


def test_quit_with_a_slow_teardown_and_stdout_drained_exits_cleanly(
    tmp_path: Path, launcher: Path,
) -> None:
    # Nothing is blocked: a 2 s teardown (longer than the guard's window) must
    # run to completion and exit 0. Kills "the guard fires without a blocked writer".
    mark = tmp_path / "closed"
    eng = _Engine(_make_tiny_checkpoint(tmp_path), tmp_path / "engine.stderr", launcher=launcher,
                  env_extra={"DEEPFIN_TEST_TEARDOWN_S": "2.0", "DEEPFIN_TEST_CLOSED_MARK": str(mark)})
    try:
        _ready(eng)
        eng.send("position startpos")
        eng.send("go nodes 8")
        eng.read_until("bestmove")
        eng.send("quit")
        t0 = time.monotonic()
        while eng.proc.poll() is None and time.monotonic() - t0 < 30:
            eng._drain_once(0.05)
        assert eng.proc.returncode == 0, _stderr_text(tmp_path)[-2000:]
        assert mark.exists(), "the real close did not complete"
    finally:
        eng.close()


def test_a_one_page_pipe_with_an_unread_bestmove_and_a_slow_teardown_exits_cleanly(
    tmp_path: Path, launcher: Path,
) -> None:
    # The final bestmove sits unread in a one-page pipe (Linux then reports the
    # pipe unwritable) while a 2 s teardown runs: no writer is blocked, so the
    # exit is the clean one.
    mark = tmp_path / "closed"
    eng = _Engine(_make_tiny_checkpoint(tmp_path), tmp_path / "engine.stderr", launcher=launcher,
                  env_extra={"DEEPFIN_TEST_TEARDOWN_S": "2.0", "DEEPFIN_TEST_CLOSED_MARK": str(mark)})
    try:
        _ready(eng)
        eng.send("position startpos")
        eng.send("go nodes 8")
        time.sleep(1.0)  # the search ends; its lines and bestmove stay unread
        eng.send("quit")
        assert eng.wait_exit(30) is not None
        assert eng.proc.returncode == 0, _stderr_text(tmp_path)[-2000:]
        assert mark.exists()
        eng.read_until("bestmove", 5.0)
    finally:
        eng.close()


def test_a_gui_that_stalls_1_5s_after_quit_then_reads_gets_the_clean_exit(
    engine: _Engine, tmp_path: Path,
) -> None:
    # A writer IS blocked, but the GUI resumes reading 1.5 s after `quit` --
    # inside the guard's 1.7 s window -- so the quit completes normally.
    engine.send("position startpos")
    engine.send("go infinite")
    engine.read_until("info")
    engine.block_stdout()
    engine.wait_blocked_in_write()
    engine.send("quit")
    time.sleep(1.5)
    t0 = time.monotonic()
    while engine.proc.poll() is None and time.monotonic() - t0 < 30:
        engine._drain_once(0.05)
    assert engine.proc.returncode == 0, _stderr_text(tmp_path)[-2000:]
    assert "stdout is not being read" not in _stderr_text(tmp_path)


def test_the_guard_does_not_fire_on_a_writer_that_keeps_completing_lines(
    pipe_stdout, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A slow but progressing writer, at its worst: it never lets go of the print
    # lock (so every look finds it held), yet completes a line every 0.3 s. Only
    # progress tells it apart from a writer blocked in `write`.
    from chess_anti_engine.uci import __main__ as uci_main
    from chess_anti_engine.uci.engine import _PRINT_LOCK, _println

    r, _w, install = pipe_stdout
    install()
    exits: list[int] = []
    monkeypatch.setattr(uci_main, "_hard_exit", exits.append)
    stop = threading.Event()

    def progressing_writer() -> None:
        with _PRINT_LOCK:
            while not stop.is_set():
                time.sleep(0.3)
                _println("info string progress")
                os.read(r, 4096)

    th = threading.Thread(target=progressing_writer, daemon=True)
    th.start()
    feed = uci_main._StdinFeed(iter(()))
    try:
        feed.arm_quit_guard()
        time.sleep(uci_main._STDOUT_STALL_S + 1.0)
        assert exits == []
    finally:
        feed.disarm_quit_guard()
        stop.set()
        th.join(5)


def test_the_guard_fires_when_the_lock_is_held_and_nothing_completes(
    pipe_stdout, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The case the lock-based trigger exists for, including the main thread
    # itself blocked inside a print while holding the lock.
    from chess_anti_engine.uci import __main__ as uci_main
    from chess_anti_engine.uci.engine import _PRINT_LOCK

    _r, _w, install = pipe_stdout
    install()
    exits: list[int] = []
    monkeypatch.setattr(uci_main, "_hard_exit", exits.append)
    release = threading.Event()

    def stuck_writer() -> None:
        with _PRINT_LOCK:
            release.wait(10)

    th = threading.Thread(target=stuck_writer, daemon=True)
    th.start()
    feed = uci_main._StdinFeed(iter(()))
    try:
        t0 = time.monotonic()
        feed.arm_quit_guard()
        while not exits and time.monotonic() - t0 < 5:
            time.sleep(0.02)
        took = time.monotonic() - t0
        assert exits[:1] == [1]
        assert uci_main._STDOUT_STALL_S <= took <= QUIT_BOUND_S + _SLACK_S
    finally:
        feed.disarm_quit_guard()
        release.set()
        th.join(5)


# -- stdin feed: stamps and arming -----------------------------------------------


def test_a_line_queued_behind_a_slow_command_keeps_its_arrival_stamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The GUI's clock starts when it sends `go`: a line that waited in the queue
    # while the loop handled an earlier command is stamped when it arrived.
    from chess_anti_engine.uci import __main__ as uci_main

    now = [1.0]
    monkeypatch.setattr(uci_main, "_receipt_clock", lambda: now[0])
    feed = uci_main._StdinFeed(iter(["isready\n", "go movetime 1000\n"]))
    deadline = time.monotonic() + 5
    while feed._lines.qsize() < 3 and time.monotonic() < deadline:  # two lines + EOF
        time.sleep(0.01)
    lines = iter(feed)
    assert next(lines) == ("isready\n", 1.0)
    now[0] = 9.0  # the loop spent 8 s on `isready` while `go` waited queued
    assert next(lines) == ("go movetime 1000\n", 1.0)


@pytest.mark.parametrize(("line", "arms"), [
    ("quit\n", True),
    ("setoption name X value quit\n", False),
    ("position startpos moves e2e4 quit\n", False),
])
def test_only_the_quit_command_arms_the_guard(line: str, arms: bool) -> None:
    """Of the lines, only the `quit` command arms the guard -- not a line that
    merely contains the word. stdin stays open after the line (an end of input
    arms it too, #1764: see the next test)."""
    from chess_anti_engine.uci import __main__ as uci_main

    release = threading.Event()

    def stream():
        yield line
        release.wait(10.0)  # stdin still open: no EOF yet

    feed = uci_main._StdinFeed(stream())
    try:
        assert next(iter(feed))[0] == line  # after `quit` the main loop stops reading
        if arms:
            feed._reader.join(5)
            assert not feed._reader.is_alive()
        else:
            time.sleep(0.2)  # the reader is waiting for the next line
        assert (feed._guard is not None) is arms
    finally:
        release.set()
        feed.disarm_quit_guard()


def _failing_stdin():
    yield "isready\n"
    raise OSError(5, "Input/output error")


@pytest.mark.parametrize("end", ["eof", "read_error"])
def test_every_end_of_input_arms_the_guard(end: str) -> None:
    """#1764: EOF and a stdin read error end the session like `quit`, so they
    arm the stdout-stall guard too -- the main thread may itself be blocked
    writing and never reach its `finally`. EOF with the long window (#1770: a
    paused reader keeps its output), a read error with `quit`'s."""
    from chess_anti_engine.uci import __main__ as uci_main

    feed = uci_main._StdinFeed(iter(["isready\n"]) if end == "eof" else _failing_stdin())
    try:
        feed._reader.join(5)
        assert not feed._reader.is_alive()
        assert feed._guard is not None
        want = uci_main._EOF_STDOUT_STALL_S if end == "eof" else uci_main._STDOUT_STALL_S
        assert feed._stall_s == want
    finally:
        feed.disarm_quit_guard()


def test_the_main_loops_end_shortens_the_eof_window() -> None:
    """After EOF the main loop's `finally` arms the guard again: the window
    drops to `_STDOUT_STALL_S`, the teardown bound main always had (a later
    arm never lengthens it)."""
    from chess_anti_engine.uci import __main__ as uci_main

    feed = uci_main._StdinFeed(iter(["isready\n"]))
    try:
        feed._reader.join(5)
        assert feed._stall_s == uci_main._EOF_STDOUT_STALL_S
        feed.arm_quit_guard()
        assert feed._stall_s == uci_main._STDOUT_STALL_S
        feed.arm_quit_guard(uci_main._EOF_STDOUT_STALL_S)
        assert feed._stall_s == uci_main._STDOUT_STALL_S
    finally:
        feed.disarm_quit_guard()


def test_the_documented_eof_window_is_the_constant() -> None:
    """docs/TCEC_SETUP.md states both windows; they are the constants."""
    from chess_anti_engine.uci import __main__ as uci_main

    doc = (Path(__file__).resolve().parents[1] / "docs" / "TCEC_SETUP.md").read_text()
    assert f"the window is {uci_main._EOF_STDOUT_STALL_S:g} s (`_EOF_STDOUT_STALL_S`)" in doc
    assert f"no line completes for {uci_main._STDOUT_STALL_S:g} s (`_STDOUT_STALL_S`)" in " ".join(doc.split())


def test_the_pre_readiness_burst_still_searches_its_movetime(
    tmp_path: Path, launcher: Path,
) -> None:
    # `uci / isready / position / go movetime 1000` sent at once while the model
    # loads for 3 s: a `go` that arrived before the engine was ready is timed
    # from readiness (`_clock_origin`), so it searches about its movetime
    # instead of being charged for the model load.
    eng = _Engine(_make_tiny_checkpoint(tmp_path), tmp_path / "engine.stderr", launcher=launcher,
                  env_extra={"DEEPFIN_TEST_BUILD_SLEEP_S": "3.0"})
    try:
        for line in ("uci", "isready", "position startpos", "go movetime 1000"):
            eng.send(line)
        eng.read_until("readyok", 120)
        t_ready = time.monotonic()
        lines = eng.read_until("bestmove", 30)
        searched = time.monotonic() - t_ready
        nodes = [int(s.split()[s.split().index("nodes") + 1]) for s in lines
                 if s.startswith("info") and " nodes " in s]
        assert searched >= 0.7, f"bestmove {searched:.2f}s after readyok for movetime 1000"
        if max(nodes, default=0) == 0:
            # An overloaded box can starve the search (seen on main too, about 1
            # run in 6): then the watchdog answers, and its note states how far
            # into the move it was -- the clock origin itself. Timed from
            # readiness that is about the movetime; charged for the 3 s model
            # load (the origin at arrival) it would be over 3000 ms.
            import re

            notes = [re.search(r"(\d+) ms into a clocked move", s) for s in lines]
            into = [int(m.group(1)) for m in notes if m]
            assert into, ("no nodes and no watchdog note", lines[-5:])
            assert 700 <= into[0] <= 2500, ("no nodes and a wrong clock origin", lines[-5:])
    finally:
        eng.close()


def test_stderr_note_is_skipped_when_stderr_cannot_be_polled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Windows: `select` on a pipe raises. An unknown-writability stderr gets no
    # (possibly unbounded) write; a non-file stand-in still gets the line.
    import io

    from chess_anti_engine.uci import __main__ as uci_main

    def no_select(*_a, **_k):
        raise OSError("select on a pipe is not supported")

    import select  # the module `stderr_note` polls with (shared with the search's late lines)

    monkeypatch.setattr(select, "select", no_select)
    with (tmp_path / "stderr").open("w") as real:
        monkeypatch.setattr(sys, "stderr", real)
        uci_main._stderr_note("deepfin: note")
    assert (tmp_path / "stderr").read_text() == ""
    fake = io.StringIO()
    monkeypatch.setattr(sys, "stderr", fake)
    uci_main._stderr_note("deepfin: note")
    assert fake.getvalue() == "deepfin: note\n"



def test_work_queued_ahead_of_go_is_charged_to_its_movetime(tmp_path: Path) -> None:
    # 300 long `position` lines, then `go movetime 1000`, in one write. The
    # GUI's clock starts when it sends `go`; timed from when the main loop got
    # to it, the bestmove came about 1.6 s after the GUI sent it.
    import random

    import chess

    moves: list[str] = []
    for seed in range(1000):  # the first random 120-ply game still in play
        rng, board, moves = random.Random(seed), chess.Board(), []
        while len(moves) < 120 and not board.is_game_over(claim_draw=True):
            mv = rng.choice(list(board.legal_moves))
            board.push(mv)
            moves.append(mv.uci())
        if len(moves) == 120 and not board.is_game_over(claim_draw=True):
            break
    assert len(moves) == 120
    position = "position startpos moves " + " ".join(moves)
    eng = _ready(_Engine(_make_tiny_checkpoint(tmp_path), tmp_path / "engine.stderr"))
    try:
        assert eng.proc.stdin is not None
        eng.proc.stdin.write(((position + "\n") * 300 + "go movetime 1000\n").encode())
        eng.proc.stdin.flush()
        t_sent = time.monotonic()
        eng.read_until("bestmove", 60)
        took = time.monotonic() - t_sent
        assert took <= 1.25, f"bestmove {took:.2f}s after the GUI sent go movetime 1000"
    finally:
        eng.close()


# Where `__main__.py` may reach stderr (#1757 review B's follow-up, widened
# on #1770): the one bounded choke point for every exit-path write, the
# bounded final flush, the logging handler's setup, and startup argument
# handling that runs before any session or exit path exists.
_STDERR_ALLOWED = {
    "_stderr_note": "the choke point: never raises, time-bounded",
    "_flush_streams_bounded": "the hard exit's flush, time-bounded",
    "_configure_logging": "installs the bounded logging handler (no write; #1774)",
    "_resolve_use_multi_gpu_pucv": "startup argument handling",
    "_clamp_startup_spin": "startup argument handling",
    "_startup_walkers": "startup argument handling (--walkers above 1 runs as 1, #1786)",
    "_startup_retired_flags": "startup argument handling (--walker-gather / --no-coalesce: no effect, #1786)",
}
# Logging writes to stderr too (`_configure_logging`), through the bounded
# handler (#1774), but a LogFile mirror is a plain file handler, so the calls
# outside `_bounded_call(...)` are still named, by (function, message): neither
# is on an exit path. A logging call inside `_bounded_call(...)` is allowed anywhere.
_LOGGING_ALLOWED = {
    ("main", "dispatch failed"): "a command raised mid-session; the loop goes on",
    ("_close_chain", "closing a failed build raised"): "debug level, during a build",
}
_LOG_METHODS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "log"}


def _stderr_reaches(path: Path) -> list[tuple[int, str, str]]:
    """``(line, top-level function, what)`` for every construct in ``path``
    that writes, or hands out, stderr: `sys.stderr` / `sys.__stderr__`, a
    `print(file=...)` not to stdout, `traceback.print_*`, `os.write(2, ...)`,
    `warnings.warn` (its default handler writes to stderr, #1774), and a
    logging call (not inside `_bounded_call`)."""
    import ast

    found: list[tuple[int, str, str]] = []

    def is_logger(node: ast.expr) -> bool:
        if isinstance(node, ast.Name):
            return node.id in ("logging", "log", "_log", "logger", "_logger", "LOG", "_LOG")
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "getLogger")

    def walk(node: ast.AST, outer: str, bounded: bool) -> None:
        for child in ast.iter_child_nodes(node):
            name = outer
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and not outer:
                name = child.name
            inner_bounded = bounded or (
                isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                and child.func.id == "_bounded_call")
            if (isinstance(child, ast.Attribute) and child.attr in ("stderr", "__stderr__")
                    and isinstance(child.value, ast.Name) and child.value.id == "sys"):
                found.append((child.lineno, name, f"sys.{child.attr}"))
            if isinstance(child, ast.Name) and child.id in ("stderr", "__stderr__"):
                found.append((child.lineno, name, child.id))  # `from sys import stderr`
            if (isinstance(child, ast.ImportFrom) and child.module in ("warnings", "traceback")
                    and any(a.name == "warn" or a.name.startswith("print") for a in child.names)):
                found.append((child.lineno, name, f"from {child.module} import ..."))
            if isinstance(child, ast.Call):
                func = child.func
                if isinstance(func, ast.Name) and func.id == "print":
                    found.extend(
                        (child.lineno, name, f"print(file={ast.unparse(kw.value)})")
                        for kw in child.keywords
                        if kw.arg == "file" and ast.unparse(kw.value) != "sys.stdout")
                if isinstance(func, ast.Attribute):
                    owner = func.value
                    if (isinstance(owner, ast.Name) and owner.id == "traceback"
                            and func.attr.startswith("print")):
                        found.append((child.lineno, name, f"traceback.{func.attr}"))
                    if (isinstance(owner, ast.Name) and owner.id == "os" and func.attr == "write"
                            and child.args and ast.unparse(child.args[0]) == "2"):
                        found.append((child.lineno, name, "os.write(2, ...)"))
                    if isinstance(owner, ast.Name) and owner.id == "warnings" and func.attr == "warn":
                        found.append((child.lineno, name, "warnings.warn"))
                    if func.attr in _LOG_METHODS and is_logger(owner) and not bounded:
                        msg = child.args[0] if child.args else None
                        text = msg.value if isinstance(msg, ast.Constant) else ast.unparse(msg) if msg else ""
                        found.append((child.lineno, name, f"logging:{text}"))
            walk(child, name, inner_bounded)

    walk(ast.parse(path.read_text()), "", False)
    return found


def test_no_raw_stderr_write_outside_the_bounded_helpers() -> None:
    """Structural: every construct in `__main__.py` that reaches stderr sits in
    an allowed function (or is an allowed, named logging call). A raw
    `print(..., file=sys.stderr)` on the exit path -- the kind an undrained or
    closed stderr blocks or raises in, which held the exit four times in
    #1757's review (the `_drain_builder` site's bounded note had no test of
    its own) -- fails here, wherever it is added; so do `sys.__stderr__`, a
    logging call, `traceback.print_*` and `os.write(2, ...)` (#1770 review B:
    the first two evaded the `sys.stderr`-only scan)."""
    path = Path(__file__).resolve().parents[1] / "chess_anti_engine" / "uci" / "__main__.py"
    found = _stderr_reaches(path)
    assert any(what == "sys.stderr" for _l, _f, what in found), (
        "the scan found no sys.stderr at all: it no longer sees the file")
    stray = []
    for line, fn, what in found:
        if what.startswith("logging:"):
            if (fn, what.removeprefix("logging:")) not in _LOGGING_ALLOWED:
                stray.append((line, fn or "<module>", what))
        elif fn not in _STDERR_ALLOWED:
            stray.append((line, fn or "<module>", what))
    assert not stray, f"raw stderr use outside the bounded helpers: {stray}"


@pytest.mark.parametrize("planted", [
    'print("x", file=sys.stderr)',
    'print("x", file=sys.__stderr__)',
    'logging.getLogger(__name__).warning("x")',
    'logging.warning("x")',
    "traceback.print_exc()",
    'os.write(2, b"x")',
    'warnings.warn("x")',
    "from warnings import warn",
    "from traceback import print_exc",
])
def test_the_scan_sees_each_way_to_reach_stderr(tmp_path: Path, planted: str) -> None:
    """The scan itself, on a copy of `__main__.py` with one write planted at
    `_drain_builder` (review B's site): each form is reported there."""
    path = Path(__file__).resolve().parents[1] / "chess_anti_engine" / "uci" / "__main__.py"
    src = path.read_text()
    anchor = "    join_thread(builder, _BUILDER_JOIN_TIMEOUT_S)\n"
    assert src.count(anchor) == 1
    copy = tmp_path / "main_copy.py"
    copy.write_text(src.replace(anchor, f"    {planted}\n" + anchor))
    assert [f for f in _stderr_reaches(copy) if f[1] == "_drain_builder"], planted
