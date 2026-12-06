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


def test_a_stream_without_a_descriptor_is_written_through_the_writer(capsys) -> None:
    threads0 = bounded_stderr.writer_threads_started()
    assert bounded_stderr.stderr_line("hello", limit_s=2.0) is True
    assert capsys.readouterr().err == "hello\n"
    assert bounded_stderr.writer_threads_started() == threads0 + 1


class _StuckStream:
    """A pipe's write end (poll reports room) whose write never returns until
    released: a writer stuck mid-write."""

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


def _join_writers() -> None:
    for t in threading.enumerate():
        if t.name in ("deepfin-stderr-line", "uci-late-stderr"):
            t.join(2)


def test_a_stuck_write_costs_one_bound_then_lines_drop_at_once(monkeypatch) -> None:
    """The first line waits its bound on a write that hangs; the next 19 drop
    at once (review E on #1792: one bound, not one per line); one writer
    thread; every drop counted. Once the write returns, lines flow again."""
    r, w = os.pipe()
    stuck = _StuckStream(w)
    monkeypatch.setattr(sys, "stderr", stuck)
    dropped0 = bounded_stderr.dropped_lines()
    threads0 = bounded_stderr.writer_threads_started()
    try:
        t0 = time.monotonic()
        first = bounded_stderr.stderr_line("one", limit_s=0.05)
        t1 = time.monotonic()
        rest, each = [], []
        for i in range(19):
            c0 = time.perf_counter()
            rest.append(bounded_stderr.stderr_line(f"line {i}", limit_s=0.05))
            each.append(time.perf_counter() - c0)
        assert first is False
        assert not any(rest)
        assert t1 - t0 >= 0.04, t1 - t0
        # Dropped at once, no second bound (review C: was 50 ms per call). The
        # 90th percentile, not the max: a nice-19 test can be preempted.
        assert sorted(each)[int(0.9 * len(each))] < 0.001, each
        assert max(each) < 0.02, each
        assert stuck.writes == 1
        assert bounded_stderr.writer_threads_started() - threads0 == 1
        assert bounded_stderr.dropped_lines() - dropped0 == 20
    finally:
        stuck.release.set()
        _join_writers()
    pipe = _Drained()
    monkeypatch.setattr(sys, "stderr", pipe.stream)
    try:
        ok = bounded_stderr.stderr_line("after")
    finally:
        monkeypatch.undo()
        _join_writers()
        got = pipe.close()
        os.close(r)
        os.close(w)
    assert ok
    assert got == ["after"]


def test_a_full_pipe_is_dropped_without_a_writer_thread(monkeypatch) -> None:
    """The `poll` prefilter (review C's surviving M1): no room -> dropped at
    once, no thread left blocked in the pipe."""
    r, w = _full_pipe()
    stream = os.fdopen(w, "w")
    monkeypatch.setattr(sys, "stderr", stream)
    threads0 = bounded_stderr.writer_threads_started()
    dropped0 = bounded_stderr.dropped_lines()
    try:
        t0 = time.monotonic()
        assert bounded_stderr.stderr_line("x", limit_s=1.0) is False
        took = time.monotonic() - t0
    finally:
        monkeypatch.undo()
        for _ in range(20):
            _drain(r)
            time.sleep(0.01)
        _join_writers()
        with contextlib.suppress(OSError):
            stream.close()
        os.close(r)
    assert took < 0.2, took
    assert bounded_stderr.writer_threads_started() == threads0
    assert bounded_stderr.dropped_lines() - dropped0 == 1


_N = 2000


def test_back_to_back_lines_to_a_regular_file_all_land_inline(monkeypatch, tmp_path) -> None:
    path = tmp_path / "log"
    stream = open(path, "w")  # noqa: SIM115
    monkeypatch.setattr(sys, "stderr", stream)
    threads0 = bounded_stderr.writer_threads_started()
    try:
        results = [bounded_stderr.stderr_line(f"line {i}") for i in range(_N)]
    finally:
        monkeypatch.undo()
        stream.close()
    assert all(results)
    assert path.read_text().splitlines() == [f"line {i}" for i in range(_N)]
    assert bounded_stderr.writer_threads_started() == threads0  # no helper thread


def test_dev_null_is_written_inline(monkeypatch) -> None:
    stream = open(os.devnull, "w")  # noqa: SIM115
    monkeypatch.setattr(sys, "stderr", stream)
    threads0 = bounded_stderr.writer_threads_started()
    try:
        results = [bounded_stderr.stderr_line("x") for _ in range(200)]
    finally:
        monkeypatch.undo()
        stream.close()
    assert all(results)
    assert bounded_stderr.writer_threads_started() == threads0


class _Drained:
    """A pipe whose read end a thread drains, collecting what arrives."""

    def __init__(self, write_fd: int | None = None) -> None:
        r, w = os.pipe()
        if write_fd is not None:
            os.dup2(w, write_fd)
            os.close(w)
            w = write_fd
        self.r, self.w = r, w
        self.stream = os.fdopen(w, "w")
        self.chunks: list[bytes] = []
        self.thread = threading.Thread(target=self._drain, daemon=True)
        self.thread.start()

    def _drain(self) -> None:
        while True:
            data = os.read(self.r, 1 << 16)
            if not data:
                return
            self.chunks.append(data)

    def close(self) -> list[str]:
        self.stream.close()
        self.thread.join(5)
        os.close(self.r)
        return b"".join(self.chunks).decode().splitlines()


def test_back_to_back_lines_to_a_drained_pipe_all_land_in_order(monkeypatch) -> None:
    pipe = _Drained()
    monkeypatch.setattr(sys, "stderr", pipe.stream)
    dropped0 = bounded_stderr.dropped_lines()
    try:
        results = [bounded_stderr.stderr_line(f"line {i}") for i in range(_N)]
    finally:
        monkeypatch.undo()
        _join_writers()
        got = pipe.close()
    assert all(results), results.count(False)
    assert got == [f"line {i}" for i in range(_N)]
    assert bounded_stderr.dropped_lines() == dropped0


@pytest.mark.parametrize("target", ["pipe", "file"])
def test_two_racing_threads_lose_nothing_and_keep_their_order(monkeypatch, tmp_path, target) -> None:
    n = 300
    path = tmp_path / "log"
    pipe = _Drained() if target == "pipe" else None
    stream = pipe.stream if pipe is not None else open(path, "w")  # noqa: SIM115
    monkeypatch.setattr(sys, "stderr", stream)
    results: dict[str, list[bool]] = {"a": [], "b": []}
    go = threading.Event()

    def run(tag: str) -> None:
        go.wait(5)
        for i in range(n):
            results[tag].append(bounded_stderr.stderr_line(f"{tag} {i}"))

    threads = [threading.Thread(target=run, args=(tag,)) for tag in ("a", "b")]
    for t in threads:
        t.start()
    go.set()
    for t in threads:
        t.join(30)
    monkeypatch.undo()
    _join_writers()
    if pipe is not None:
        got = pipe.close()
    else:
        stream.close()
        got = path.read_text().splitlines()
    assert all(results["a"]) and all(results["b"])  # noqa: PT018
    assert len(got) == 2 * n
    for tag in ("a", "b"):
        assert [ln for ln in got if ln.startswith(tag + " ")] == [f"{tag} {i}" for i in range(n)]


def test_a_descriptor_above_1023_is_written(monkeypatch) -> None:
    """`poll`, not `select`: select refuses fd >= FD_SETSIZE (1024)."""
    resource = pytest.importorskip("resource")
    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft <= 1100:
        pytest.skip(f"RLIMIT_NOFILE {soft}")
    pipe = _Drained(write_fd=1100)
    monkeypatch.setattr(sys, "stderr", pipe.stream)
    try:
        ok = bounded_stderr.stderr_line("high fd")
    finally:
        monkeypatch.undo()
        _join_writers()
        got = pipe.close()
    assert ok
    assert got == ["high fd"]


def test_the_uci_late_line_goes_through_the_one_writer(monkeypatch) -> None:
    """UCI's `_stderr_line_bounded` keeps its truncation and its thread name,
    and writes through the shared writer (one guard on fd 2)."""
    from chess_anti_engine.uci import search as search_mod

    seen: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(search_mod, "stderr_line", lambda line, **kw: bool(seen.append((line, kw))))
    search_mod._stderr_line_bounded("x" * (search_mod._LATE_LINE_MAX_CHARS + 50))
    assert seen == [("x" * search_mod._LATE_LINE_MAX_CHARS,
                     {"limit_s": search_mod._LATE_WRITE_LIMIT_S, "name": "uci-late-stderr"})]


def test_drops_are_counted_and_reported_once_at_exit(monkeypatch, capsys) -> None:
    monkeypatch.setattr(bounded_stderr, "_dropped", 0)
    monkeypatch.setattr(sys, "stderr", None)
    assert bounded_stderr.stderr_line("lost") is False
    assert bounded_stderr.dropped_lines() == 1
    monkeypatch.undo()
    monkeypatch.setattr(bounded_stderr, "_dropped", 1)
    bounded_stderr._report_drops_at_exit()
    assert capsys.readouterr().err == (
        "deepfin: 1 stderr diagnostic line(s) were dropped: stderr was not taking them\n"
    )


def test_a_write_that_raises_on_the_writer_thread_is_counted_as_dropped(monkeypatch) -> None:
    """Codex P2 on #1822: a failed background write is a drop, not a success."""

    class _Raises:
        def write(self, _text: str) -> int:
            raise OSError("reader went away")

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stderr", _Raises())
    dropped0 = bounded_stderr.dropped_lines()
    try:
        ok = bounded_stderr.stderr_line("x", limit_s=2.0)
    finally:
        monkeypatch.undo()
        _join_writers()
    assert ok is False
    assert bounded_stderr.dropped_lines() - dropped0 == 1
    assert bounded_stderr.stderr_line("next", limit_s=2.0) is True  # not left stalled


def test_a_pty_is_not_written_inline(monkeypatch) -> None:
    """Review C's N5: among character devices only /dev/null is inline; a
    tty can block (a stopped terminal), so it goes through the writer."""
    pty = pytest.importorskip("pty")
    master, slave = pty.openpty()
    stream = os.fdopen(slave, "w")
    monkeypatch.setattr(sys, "stderr", stream)
    threads0 = bounded_stderr.writer_threads_started()
    try:
        ok = bounded_stderr.stderr_line("on a tty", limit_s=2.0)
    finally:
        monkeypatch.undo()
        _join_writers()
        stream.close()
    try:
        out = os.read(master, 4096)
    finally:
        os.close(master)
    assert ok
    assert bounded_stderr.writer_threads_started() == threads0 + 1
    assert b"on a tty" in out


def test_giving_up_on_a_write_that_already_returned_marks_nothing_stalled(monkeypatch) -> None:
    """Review C's surviving S3 on #1822: a caller whose wait timed out just as
    the write returned must not mark the stream stalled -- a mark with nothing
    in flight is never cleared, and every later line would drop silently for
    the rest of the process."""
    assert not bounded_stderr._stalled.is_set()
    returned = threading.Event()
    returned.set()  # the write it waited on has already returned
    dropped0 = bounded_stderr.dropped_lines()
    try:
        assert bounded_stderr._give_up(returned) is False
        assert not bounded_stderr._stalled.is_set()
        assert bounded_stderr._in_flight is None
        assert bounded_stderr._give_up(None) is False  # nothing in flight at all
        assert not bounded_stderr._stalled.is_set()
        assert bounded_stderr.dropped_lines() - dropped0 == 2  # each caller's own line is a drop
        pipe = _Drained()
        monkeypatch.setattr(sys, "stderr", pipe.stream)
        try:
            ok = bounded_stderr.stderr_line("next")
        finally:
            monkeypatch.undo()
            _join_writers()
            got = pipe.close()
    finally:
        bounded_stderr._stalled.clear()  # never leak a mark into later tests
    assert ok
    assert got == ["next"]
