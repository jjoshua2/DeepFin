"""stderr lines from threads that must never block on them (#1821).

One writer for every diagnostic line written from a thread that must not
stall: the C Gumbel search's three lines (`mcts/gumbel_c.py`: the halving
revision, the guard-health report, the first buffer-full flush) and the UCI
engine's late lines (`uci/search._stderr_line_bounded`: a silenced search
thread's `tb_shortcut` / `chunks` line). A plain ``print`` to a pipe nobody
drains blocks forever: review E on #1795 found a UCI search silenced by the
watchdog stuck in `_report_halving_rev`'s print, every later go waiting behind
it. Selfplay workers and arenas run the same search.

`stderr_line(line)` writes exactly what ``print(line, file=sys.stderr,
flush=True)`` would (one ``write(line + "\\n")`` and a flush), by the kind of
stream:

- no stderr (``None``: fd 2 closed at launch) -> dropped;
- a regular file or ``/dev/null`` (RL collection and arenas run
  ``>> log 2>&1``) -> written inline, on the caller's thread, no helper;
- a pipe, a pty or a socket -> ``poll`` for room (a full pipe is dropped at
  once; ``poll``, not ``select``, so a descriptor >= 1024 works), then the
  write on a daemon thread, waited at most ``limit_s``;
- a stream with no descriptor (a wrapper, a test's capture) -> the write on
  a daemon thread, waited at most ``limit_s`` (what it does underneath is
  unknown; UCI's late line always treated it so).

One writer at a time for the whole process, keyed on the previous write's
COMPLETION (a lock its writer releases when the write returns), never on the
writer thread's liveness: a caller waits up to ``limit_s`` for the write in
flight, then drops its line. So a healthy stderr never drops a line, lines
never interleave, each thread's lines keep their order, and a stalled pipe
costs every later caller at most ``limit_s`` and leaves one stuck thread.

A dropped line is never retried. `dropped_lines()` counts them; the process
reports a nonzero count once at exit, through this same writer.
Never raises.
"""
from __future__ import annotations

import atexit
import os
import select
import stat
import sys
import threading
from typing import Any

#: How long a caller waits, for the write in flight before its own and for
#: its own write once handed to a writer thread.
WRITE_LIMIT_S = 0.05

# Held from the moment a line is taken until its write returns; released by
# whichever thread finishes the write (an inline caller, or the writer thread).
_gate = threading.Lock()
_counts_lock = threading.Lock()
_dropped = 0
_writer_threads = 0  # writer threads started (tests: inline paths start none)

try:
    _DEV_NULL_RDEV: int | None = os.stat(os.devnull).st_rdev
except OSError:
    _DEV_NULL_RDEV = None


def dropped_lines() -> int:
    """Lines `stderr_line` did not confirm written in this process: no
    stderr, no room, the write in flight stuck past the limit, or its own
    write still pending past the limit (such a line may land later)."""
    return _dropped


def writer_threads_started() -> int:
    return _writer_threads


def _drop() -> bool:
    global _dropped
    with _counts_lock:
        _dropped += 1
    return False


def _inline_ok(fd: int) -> bool:
    """A regular file or /dev/null: written on the caller's thread."""
    try:
        st = os.fstat(fd)
    except OSError:
        return False
    if stat.S_ISREG(st.st_mode):
        return True
    return stat.S_ISCHR(st.st_mode) and _DEV_NULL_RDEV is not None and st.st_rdev == _DEV_NULL_RDEV


def _has_room(fd: int) -> bool:
    poll = getattr(select, "poll", None)
    if poll is None:
        return False  # writability unknown (Windows pipes): no possibly unbounded write
    try:
        p = poll()
        p.register(fd, select.POLLOUT)
        events = p.poll(0)
    except (OSError, ValueError):
        return False
    return any(ev & select.POLLOUT and not ev & (select.POLLERR | select.POLLNVAL) for _fd, ev in events)


def _write(stream: Any, line: str) -> None:
    stream.write(line + "\n")
    stream.flush()


def stderr_line(line: str, *, limit_s: float = WRITE_LIMIT_S, name: str = "deepfin-stderr-line") -> bool:
    """Write ``line`` and a newline to stderr unless that could block the
    caller beyond ``limit_s``. True when written, False when dropped (or still
    pending on a stalled stream: it may land later). ``name`` names the writer
    thread, when one is needed."""
    global _writer_threads
    try:
        stream = sys.stderr
        if stream is None:
            return _drop()
        try:
            fd: int | None = stream.fileno()
        except (AttributeError, OSError, ValueError):
            fd = None
        if not _gate.acquire(timeout=limit_s):
            return _drop()  # the write in flight is stuck
        handed_over = False
        try:
            if fd is not None and _inline_ok(fd):
                try:
                    _write(stream, line)
                except Exception:
                    return _drop()
                return True
            if fd is not None and not _has_room(fd):
                return _drop()
            done = threading.Event()

            def write() -> None:
                try:
                    _write(stream, line)
                except BaseException:
                    pass
                finally:
                    done.set()
                    _gate.release()

            thread = threading.Thread(target=write, daemon=True, name=name)
            thread.start()
            handed_over = True
            with _counts_lock:
                _writer_threads += 1
        finally:
            if not handed_over:
                _gate.release()
        if done.wait(limit_s):
            return True
        return _drop()  # still pending: counted, though it may land later
    except Exception:
        return _drop()


def _report_drops_at_exit() -> None:
    n = _dropped
    if n:
        stderr_line(f"deepfin: {n} stderr diagnostic line(s) were dropped: stderr was not taking them",
                    limit_s=0.25)  # the exit path's bound (`__main__._stderr_note`)


atexit.register(_report_drops_at_exit)
