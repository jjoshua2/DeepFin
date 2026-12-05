"""stderr lines from a thread that must never block on them (#1821).

The C Gumbel search (`mcts/gumbel_c.py`) prints three diagnostics on stderr
from the searching thread itself: the once-per-process halving revision, the
guard-health report and the first buffer-full flush. A plain ``print`` to a
pipe nobody drains blocks forever. In the UCI engine that is a GUI that
stopped reading stderr; a search silenced by the deadline watchdog then never
ends, and every later go waits behind it (review E on #1795: the silenced
``_run_search`` thread stuck in ``_report_halving_rev``'s print). Selfplay
workers and arenas run the same search.

`stderr_line` prints exactly what ``print(line, file=sys.stderr, flush=True)``
would, when stderr takes it:

- no stderr (``None``: fd 2 closed at launch) -> dropped;
- a stream with no file descriptor (a test's in-memory capture) cannot block
  -> written inline;
- otherwise a zero-timeout ``select`` skips a full pipe at once, and the write
  runs on a daemon thread waited at most ``limit_s`` (``select`` promises
  about one pipe page, not what the stream already buffered, and always
  reports a regular file writable, so a stalled filesystem is bounded only by
  the thread);
- one writer in flight per process: while the last one is still stuck, a new
  line is dropped instead of leaving one more stuck thread.

A dropped line is never retried: a stalled stderr must not be written to again
from the search path. Never raises.
"""
from __future__ import annotations

import select
import sys
import threading

#: How long the calling thread waits for a write it handed to the writer.
WRITE_LIMIT_S = 0.05

_writer: threading.Thread | None = None
_writer_lock = threading.Lock()


def stderr_line(line: str, *, limit_s: float = WRITE_LIMIT_S) -> bool:
    """Print ``line`` on stderr unless that could block the caller. True when
    it was written within the bound, False when it was dropped or is still
    pending on a stalled stream (it may still land later)."""
    global _writer
    try:
        stream = sys.stderr
        if stream is None:
            return False
        try:
            fd = stream.fileno()
        except (AttributeError, OSError, ValueError):
            fd = None
        if fd is None:
            print(line, file=stream, flush=True)  # in memory: cannot block
            return True
        try:
            _r, writable, _x = select.select([], [fd], [], 0.0)
        except (OSError, ValueError):
            return False  # writability unknown (Windows pipes): no unbounded write
        if not writable:
            return False
        done = threading.Event()

        def write() -> None:
            try:
                print(line, file=stream, flush=True)
            except BaseException:
                pass
            finally:
                done.set()

        with _writer_lock:
            if _writer is not None and _writer.is_alive():
                return False  # the last line is still stuck: do not add a thread
            thread = threading.Thread(target=write, daemon=True, name="deepfin-stderr-line")
            _writer = thread
            thread.start()
        return done.wait(limit_s)
    except Exception:
        return False
