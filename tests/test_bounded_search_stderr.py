"""#1821: the C Gumbel search's stderr diagnostics cannot hang the search.

Review E on #1795 built the hang: a UCI search silenced by the watchdog sat
forever in `_report_halving_rev`'s `print` to a stderr pipe nobody drained,
and every later go waited behind it. Each test here resets the once-per-process
latch it needs, so the path is hit on every run, whatever ran before.
"""
from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine import bounded_stderr
from chess_anti_engine.mcts import gumbel_c as gumbel_c_mod


def _full_pipe() -> tuple[int, int]:
    """A pipe nobody reads, filled until a write would block."""
    r, w = os.pipe()
    os.set_blocking(w, False)
    for chunk in (65536, 4096, 1):  # a non-blocking write refuses a chunk larger than the room left
        with contextlib.suppress(BlockingIOError):
            while True:
                os.write(w, b"x" * chunk)
    os.set_blocking(w, True)
    return r, w


def _drain(r: int) -> None:
    os.set_blocking(r, False)
    with contextlib.suppress(BlockingIOError, OSError):
        while os.read(r, 1 << 20):
            pass


@pytest.fixture
def full_stderr(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """A stream on a full pipe, drained afterwards, so a writer stuck in it
    (the unfixed code) is released instead of outliving the test. The test
    installs it as sys.stderr itself: pytest's capture replaces sys.stderr
    between a fixture's setup and the test's call."""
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


def _guard_fired(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    monkeypatch.setattr(gumbel_c_mod._mcts_tree_ext, "tt_stats",
                        lambda: {"reject": 1, "context_reject": 0}, raising=False)
    monkeypatch.setattr(gumbel_c_mod, "_tt_health_next_check", 0.0)
    monkeypatch.setattr(gumbel_c_mod, "_tt_health_reported", (0, 0, 0, 0))
    return gumbel_c_mod._report_guard_health


def _halving(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    monkeypatch.setattr(gumbel_c_mod, "_halving_rev_reported", False)
    return gumbel_c_mod._report_halving_rev


def _buffer_full(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    monkeypatch.setattr(gumbel_c_mod, "_BUFFER_FULL_WARNED", False)
    tree = SimpleNamespace(gumbel_buffer_full_flushes=lambda: 2)

    def call() -> None:
        gumbel_c_mod._bank_buffer_full([tree], buffer_rows=8, n_boards=1)  # pyright: ignore[reportArgumentType]

    return call


_REPORTERS = {"halving_rev": _halving, "guard_health": _guard_fired, "buffer_full": _buffer_full}
_LATCHED = {
    "halving_rev": lambda: gumbel_c_mod._halving_rev_reported,
    "guard_health": lambda: gumbel_c_mod._tt_health_reported != (0, 0, 0, 0),
    "buffer_full": lambda: gumbel_c_mod._BUFFER_FULL_WARNED,
}
_PREFIX = {
    "halving_rev": "[mcts] gss_halving_rev=",
    "guard_health": "[mcts] search guards FIRED since process start: ",
    "buffer_full": "[mcts] gumbel leaf buffer FULL: 2 flush(es) in one search of 1 board(s) at 8 buffer rows",
}


def _returns_within(fn: Callable[[], None], limit_s: float) -> tuple[bool, float]:
    t0 = time.monotonic()
    thread = threading.Thread(target=fn, daemon=True)
    thread.start()
    thread.join(limit_s)
    return not thread.is_alive(), time.monotonic() - t0


@pytest.mark.parametrize("which", sorted(_REPORTERS))
def test_a_full_stderr_pipe_never_blocks_the_searching_thread(full_stderr, monkeypatch, which) -> None:
    call = _REPORTERS[which](monkeypatch)
    monkeypatch.setattr(sys, "stderr", full_stderr)
    returned, took = _returns_within(call, 2.0)
    assert returned, f"{which}: the search thread is stuck writing to a full stderr pipe"
    assert took < 0.5, took
    assert _LATCHED[which](), "the latch latches even when the line is dropped"


@pytest.mark.parametrize("which", sorted(_REPORTERS))
def test_a_dropped_line_is_never_retried(full_stderr, monkeypatch, which) -> None:
    """A stalled stderr is not written to again from the search path: the
    latch taken before the dropped write keeps later calls silent."""
    call = _REPORTERS[which](monkeypatch)
    monkeypatch.setattr(sys, "stderr", full_stderr)
    assert _returns_within(call, 2.0)[0]  # dropped: the pipe is full
    sink: list[str] = []
    monkeypatch.setattr(gumbel_c_mod, "stderr_line", lambda line, **_k: bool(sink.append(line)))
    if which == "guard_health":
        monkeypatch.setattr(gumbel_c_mod, "_tt_health_next_check", 0.0)  # the interval, not the latch
    call()
    assert sink == [], sink


@pytest.mark.parametrize("which", sorted(_REPORTERS))
def test_a_healthy_pipe_gets_exactly_the_printed_line(monkeypatch, which) -> None:
    """The bytes are what `print(line, file=sys.stderr, flush=True)` wrote
    before: one line, the same text (RL collection and arena logs keep it)."""
    r, w = os.pipe()
    stream = os.fdopen(w, "w")
    monkeypatch.setattr(sys, "stderr", stream)
    try:
        _REPORTERS[which](monkeypatch)()
    finally:
        monkeypatch.undo()
        stream.close()
    with os.fdopen(r, "rb") as reader:
        data = reader.read().decode()
    assert data.count("\n") == 1, data
    assert data.endswith("\n")
    assert data.startswith(_PREFIX[which]), data


def test_no_stderr_drops_the_line_without_raising(monkeypatch) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    _halving(monkeypatch)()
    assert gumbel_c_mod._halving_rev_reported


def test_an_in_memory_stream_is_written_inline(capsys) -> None:
    assert bounded_stderr.stderr_line("hello") is True
    assert capsys.readouterr().err == "hello\n"


class _StuckStream:
    """A real, select-writable descriptor whose write never returns until
    released: a stalled filesystem (select always reports a file writable)."""

    def __init__(self, fd: int) -> None:
        self._fd = fd
        self.release = threading.Event()
        self.writes = 0

    def fileno(self) -> int:
        return self._fd

    def write(self, _text: str) -> int:
        self.writes += 1
        self.release.wait(10)
        return 0

    def flush(self) -> None:
        pass


def test_one_writer_in_flight_on_a_stalled_stream(monkeypatch, tmp_path) -> None:
    fd = os.open(tmp_path / "stalled", os.O_WRONLY | os.O_CREAT)
    stuck = _StuckStream(fd)
    monkeypatch.setattr(sys, "stderr", stuck)
    try:
        t0 = time.monotonic()
        first = bounded_stderr.stderr_line("one", limit_s=0.05)
        second = bounded_stderr.stderr_line("two", limit_s=0.05)
        took = time.monotonic() - t0
        assert (first, second) == (False, False)
        assert took < 0.5, took
        assert stuck.writes == 1  # the second line started no writer
        alive = [t for t in threading.enumerate() if t.name == "deepfin-stderr-line" and t.is_alive()]
        assert len(alive) == 1
    finally:
        stuck.release.set()
        monkeypatch.undo()
        os.close(fd)
    for t in threading.enumerate():
        if t.name == "deepfin-stderr-line":
            t.join(2)
