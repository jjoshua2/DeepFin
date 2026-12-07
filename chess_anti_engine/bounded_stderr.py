"""stderr lines from threads that must never block on them (#1821).

One writer for every diagnostic line written from a thread that must not
stall: the C Gumbel search's three lines (`mcts/gumbel_c.py`: the halving
revision, the guard-health report, the first buffer-full flush) and the UCI
engine's late lines (`uci/search._stderr_line_bounded`: a silenced search
thread's `tb_shortcut` / `chunks` line), and the UCI engine's logging
(`BoundedStderrHandler`, #1774). A plain ``print`` to a pipe nobody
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
flight, then drops its line, and from then on, until that write returns,
later lines are dropped at once. So a healthy stderr never drops a line,
lines never interleave, each thread's lines keep their order, and a stalled
stream costs the process one bound and leaves one stuck thread.

A dropped line is never retried. `dropped_lines()` counts them; the process
reports a nonzero count once at exit, through this same writer.
Never raises.
"""
from __future__ import annotations

import atexit
import logging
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
# Set once a caller has already given up on the write in flight (its own
# write, or the one it waited behind); cleared when that write returns. While
# set, a new line is dropped at once: a stalled stream costs the process one
# bound, not one per line (review E on #1792: 20 lines, one bound). Changed
# only under `_state_lock`, together with `_in_flight`.
_stalled = threading.Event()
_in_flight: threading.Event | None = None  # the write holding `_gate`: set when it returns
_state_lock = threading.Lock()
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


def _begin(done: threading.Event) -> None:
    global _in_flight
    with _state_lock:
        _in_flight = done


def _finish(done: threading.Event) -> None:
    """The write behind ``done`` returned: no longer stalled."""
    global _in_flight
    with _state_lock:
        done.set()
        if _in_flight is done:
            _in_flight = None
        _stalled.clear()


def _give_up(done: threading.Event | None) -> bool:
    """A caller stopped waiting for ``done`` (None: whichever write is in
    flight): mark the stream stalled unless that write has returned."""
    with _state_lock:
        target = done if done is not None else _in_flight
        if target is not None and not target.is_set():
            _stalled.set()
    return _drop()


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
        if _stalled.is_set():
            return _drop()  # a caller already gave up on the write in flight
        if not _gate.acquire(timeout=limit_s):
            return _give_up(None)  # the write in flight is stuck
        handed_over = False
        done = threading.Event()
        failed: list[bool] = []  # the writer thread's raise, if any
        try:
            if fd is not None and _inline_ok(fd):
                _begin(done)
                try:
                    _write(stream, line)
                except Exception:
                    return _drop()
                finally:
                    _finish(done)
                return True
            if fd is not None and not _has_room(fd):
                return _drop()
            _begin(done)

            def write() -> None:
                try:
                    _write(stream, line)
                except BaseException:
                    failed.append(True)  # counted by the caller (Codex P2 on #1822)
                finally:
                    _finish(done)
                    _gate.release()

            thread = threading.Thread(target=write, daemon=True, name=name)
            thread.start()
            handed_over = True
            with _counts_lock:
                _writer_threads += 1
        finally:
            if not handed_over:
                _finish(done)  # no writer owns it (also a failed thread start)
                _gate.release()
        if done.wait(limit_s):
            return True if not failed else _drop()
        return _give_up(done)  # still pending: counted, though it may land later
    except Exception:
        return _drop()


#: Logger of the records this module writes about itself and of the uncaught
#: exceptions its hooks report (`log_thread_exception`, `log_unraisable`).
LOG_NAME = "chess_anti_engine.bounded_stderr"


def _other_log_handlers() -> list[logging.Handler]:
    """The root logger's handlers that do not write to stderr (a LogFile)."""
    return [h for h in logging.getLogger().handlers
            if not isinstance(h, BoundedStderrHandler) and not _writes_stderr(h)]


def _note_to_other_handlers(message: str) -> None:
    """``message`` as one WARNING record to `_other_log_handlers` only: a note
    about stderr itself, which stderr cannot be trusted to carry. Never raises."""
    record = logging.LogRecord(LOG_NAME, logging.WARNING, __file__, 0, message, None, None)
    for handler in _other_log_handlers():
        try:
            handler.handle(record)
        except Exception:
            pass


class BoundedStderrHandler(logging.Handler):
    """A logging handler that writes each formatted record through
    `stderr_line`, so a log call never blocks its thread on stderr (#1774).

    A ``StreamHandler`` on stderr blocks the logging thread inside ``write``
    once a GUI that never reads stderr lets the pipe fill: on the UCI command
    thread that is every later command unanswered, ``isready`` included. Here
    the record is written exactly as that handler wrote it (the formatted text
    and a newline) when stderr takes it, and dropped -- counted in
    `dropped_lines` -- when it cannot within the bound.

    The first record it drops is announced once to the root logger's other
    handlers (a LogFile): a drop is otherwise invisible, since the exit-time
    count goes to the same stderr that is not taking lines.

    A record that cannot be formatted is reported in one short line through
    the same writer, never by ``Handler.handleError``, which prints a
    traceback straight to ``sys.stderr``."""

    def __init__(self, level: int = logging.NOTSET, *, limit_s: float = WRITE_LIMIT_S) -> None:
        super().__init__(level)
        self._limit_s = float(limit_s)
        self._drop_noted = False

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = self.format(record)
        except Exception:
            text = (f"deepfin: a log record could not be formatted "
                    f"({record.levelname} {record.name}, {record.pathname}:{record.lineno})")
        if stderr_line(text, limit_s=self._limit_s, name="deepfin-log-stderr") or self._drop_noted:
            return
        self._drop_noted = True
        _note_to_other_handlers(
            "stderr is not taking log lines (full or stalled): this record and later "
            "ones may be missing from stderr; this log keeps every record")


def _writes_stderr(handler: logging.Handler) -> bool:
    """A handler other than ours that writes to the process's stderr: a
    ``StreamHandler`` on it, or torch's ``_StderrHandler`` (a plain Handler
    whose ``stream`` property follows ``sys.stderr``). A file handler is not."""
    if isinstance(handler, (BoundedStderrHandler, logging.FileHandler)):
        return False
    try:
        stream = getattr(handler, "stream", None)
    except Exception:
        return False
    return stream is not None and stream in (sys.stderr, sys.__stderr__)


def route_stderr_loggers_to_root() -> list[str]:
    """Remove every stderr-writing handler from the non-root loggers and let
    those loggers propagate, so their records reach the root logger's handlers
    (the bounded one, and a LogFile) instead of writing raw to stderr.

    Importing torch installs its own stderr handler, with ``propagate=False``,
    on ``torch``, ``torch._dynamo``, ``torch._inductor`` and its other
    registered loggers (`torch._logging._internal._init_logs`): a torch
    warning mid-session (a recompile limit, a cudagraph note) then blocked its
    thread on a full stderr (#1774 review). Levels are kept. A later
    ``torch._logging.set_logs`` re-runs that setup and would re-install them:
    nothing on the UCI path calls it (`tests/test_uci_stderr_full_midsession.py`
    pins that), and ``TORCH_LOGS`` is read at import, before this runs.
    Returns the names of the loggers changed."""
    changed: list[str] = []
    for name, logger in list(logging.Logger.manager.loggerDict.items()):
        if not isinstance(logger, logging.Logger):
            continue  # a PlaceHolder: no handlers
        raw = [h for h in logger.handlers if _writes_stderr(h)]
        if not raw:
            continue
        for handler in raw:
            logger.removeHandler(handler)
        logger.propagate = True
        changed.append(name)
    return changed


def log_thread_exception(args: Any) -> None:
    """``threading.excepthook`` through logging: the default writes the
    traceback raw to stderr, so a thread dying on a full stderr never ended
    and a later join waited behind it (#1774 review). ``SystemExit`` is
    silent, as with the default hook."""
    if args.exc_type is SystemExit or (isinstance(args.exc_type, type) and issubclass(args.exc_type, SystemExit)):
        return
    name = getattr(args.thread, "name", None) or "<unknown>"
    logging.getLogger(LOG_NAME).error(
        "Exception in thread %s", name,
        exc_info=(args.exc_type, args.exc_value, args.exc_traceback))


def log_unraisable(args: Any) -> None:
    """``sys.unraisablehook`` through logging (a ``__del__`` that raised, an
    exception in a finalizer): the default writes raw to stderr."""
    try:
        what = repr(args.object)
    except Exception:
        what = "<object repr() failed>"
    message = getattr(args, "err_msg", None) or "Exception ignored in"
    exc_info = ((args.exc_type, args.exc_value, args.exc_traceback)
                if args.exc_type is not None else None)
    logging.getLogger(LOG_NAME).error("%s: %s", message, what, exc_info=exc_info)


def _report_drops_at_exit() -> None:
    n = _dropped
    if n:
        message = f"deepfin: {n} stderr diagnostic line(s) were dropped: stderr was not taking them"
        stderr_line(message, limit_s=0.25)  # the exit path's bound (`__main__._stderr_note`)
        _note_to_other_handlers(message)  # stderr may be the stream that was not taking them


atexit.register(_report_drops_at_exit)
