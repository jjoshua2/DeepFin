"""Diagnostic lines on stderr that can neither raise nor block the caller.

The one implementation behind two callers:

* ``__main__._stderr_note``, the exit path's choke point (#1757): an exit
  announcement, a hard exit's report, an unwinding exception's note;
* the UCI search's late ``tb_shortcut`` line (#1789, review E on #1792): a
  silenced search thread that still owns the worker, or a root-probe helper
  that still holds the engine's probe reservation.

Never raises: a closed stderr made a print raise, which skipped the exit that
followed (#1757 review B); with ``sys.stderr = None`` (fd 2 closed at launch)
the search's write raised into its fallback. Never waits longer than its bound
for the write: the print runs inside `bounded_call`. `select` is only a fast
skip -- it promises room for about one pipe page, not for what the stream has
already buffered (a handler's 7000 unflushed characters went out with a note's
newline and blocked, Codex P2 on #1757) -- and it always reports a regular
file writable, so a stalled filesystem is bounded only by the writer thread.
"""
from __future__ import annotations

import contextlib
import select
import sys
import threading
from collections.abc import Callable

#: The longest note: 1000 characters are at most 4000 bytes in UTF-8, under
#: one 4 KiB pipe page. A longer one keeps its tail.
NOTE_MAX_CHARS = 1000


def bounded_call(fn: Callable[[], object], limit_s: float = 0.5, *,
                 name: str = "deepfin-exit-write") -> threading.Thread | None:
    """Run ``fn`` on a daemon thread and wait at most ``limit_s`` for it, never
    raising: for a write (a log record, a stream flush) that an undrained pipe
    could block indefinitely. Returns the thread (still alive if ``fn`` is
    stuck), or None if none could be started."""
    def run() -> None:
        with contextlib.suppress(BaseException):
            fn()

    with contextlib.suppress(BaseException):
        t = threading.Thread(target=run, daemon=True, name=name)
        t.start()
        t.join(limit_s)
        return t
    return None


def stderr_note(line: str, timeout_s: float = 0.25, *, write_limit_s: float | None = None,
                name: str = "deepfin-exit-write") -> threading.Thread | None:
    """One line on stderr, skipped if stderr does not take it within
    ``timeout_s`` (its reader may be gone with the GUI's stdout reader), and
    skipped when its writability cannot be known: on Windows `select` on a pipe
    raises, and an unbounded write there could block. The write is waited at
    most ``write_limit_s`` (default ``timeout_s``). Never longer than
    `NOTE_MAX_CHARS` (the tail is kept). Returns the writer thread, or None
    when the line was skipped."""
    stream = sys.stderr
    if stream is None:
        return None
    if len(line) > NOTE_MAX_CHARS:
        line = "[...] " + line[-(NOTE_MAX_CHARS - 6):]
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):
        fd = None  # not a real file (a test's stand-in): writes cannot block
    if fd is not None:
        try:
            _r, w, _x = select.select([], [fd], [], timeout_s)
        except (OSError, ValueError):
            return None
        if not w:
            return None
    return bounded_call(lambda: print(line, file=stream),
                        timeout_s if write_limit_s is None else write_limit_s, name=name)
