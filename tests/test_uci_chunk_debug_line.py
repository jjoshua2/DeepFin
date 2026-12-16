"""`debug on` names the chunk in flight at the deadline and at `stop` (#1787).

A progressing search overran its internal deadline by up to 146.8 ms and one
`stop` took 220.8 ms to answer (GPU, 2 s + 20 ms): the answer waits for the
chunk in flight, which cannot be interrupted. Under UCI `debug on` the search
records every chunk it runs, and the engine prints one line per answered
search, before its bestmove: the chunk in flight when the internal deadline
passed and when `stop` arrived, the last and the longest chunk, and every
chunk (``req/done/start_ms/ms/pred_ms``, ms from the go's clock origin).
With debug off nothing is recorded and nothing is printed.
"""
from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import parse_command, set_uci_debug
from chess_anti_engine.uci.search import (
    SearchResult,
    SearchWorker,
    _CHUNK_LOG_HEAD,
    _CHUNK_LOG_TAIL,
    _ChunkLog,
    _ChunkRecord,
    chunk_debug_line,
)
from chess_anti_engine.uci.time_manager import Deadline
from tests.test_uci_info_line_protocol import _SpreadEvaluator
from tests.test_uci_time_followups import _TimedOut
from tests.test_uci_time_forfeits import _mock_worker
from tests.position_as_board import board_of

PREFIX = "info string debug: chunks "
# Worst gap that 0.1 ms rounding of start and length can open between back-to-back chunks.
_PRINT_ROUNDING_MS = 0.15 + 1e-6


@pytest.fixture
def timed_out(monkeypatch: pytest.MonkeyPatch) -> _TimedOut:
    capture = _TimedOut()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


@pytest.fixture(autouse=True)
def _debug_off_after() -> Any:
    yield
    set_uci_debug(False)


def _fields(line: str) -> dict[str, str]:
    assert line.startswith(PREFIX), line
    return dict(tok.split("=", 1) for tok in line[len(PREFIX):].split())


def _chunk(field: str) -> tuple[int, int, float, float, str]:
    req, done, start, ms, pred = field.split("/")
    return int(req), int(done), float(start), float(ms), pred


# -- the line itself ----------------------------------------------------------------


def _records(origin: float, deadline: Deadline) -> _ChunkLog:
    # Three chunks from the go's origin: [5, 25), [26, 60), [61, 140) ms.
    def at(ms: float) -> float:
        return origin + ms / 1000.0
    log = _ChunkLog(deadline.expires_at)
    log.searched = True
    for rec in (
        _ChunkRecord(at(5), at(25), 64, 64, 20.0),
        _ChunkRecord(at(26), at(60), 128, 128, None),
        _ChunkRecord(at(61), at(140), 256, 200, 70.0),
    ):
        log.append(rec)
    return log


def test_the_chunk_in_flight_at_the_deadline_and_at_stop() -> None:
    origin = 1000.0
    deadline = Deadline(40, now=origin)
    f = _fields(chunk_debug_line(
        _records(origin, deadline), deadline, stop_at=origin + 0.010, now=origin + 0.142,
        reason="time", path="gumbel",
    ))
    assert f["n"] == "3"
    assert f["elided"] == "0"
    assert f["path"] == "gumbel"
    assert f["deadline_ms"] == "40.0"
    assert f["stop_ms"] == "10.0"
    assert f["end_ms"] == "142.0"
    assert f["reason"] == "time"
    assert f["at_deadline"] == "128/128/26.0/34.0/none"
    assert f["at_stop"] == "64/64/5.0/20.0/20.0"
    assert f["last"] == "256/200/61.0/79.0/70.0"
    assert f["longest"] == "256/200/61.0/79.0/70.0"
    assert f["all"] == "64/64/5.0/20.0/20.0;128/128/26.0/34.0/none;256/200/61.0/79.0/70.0"


@pytest.mark.parametrize(("at_ms", "expected"), [
    (2.0, "before"), (25.5, "gap"), (60.0, "gap"), (140.0, "after"), (200.0, "after"),
    (5.0, "64/64/5.0/20.0/20.0"), (139.9, "256/200/61.0/79.0/70.0"),
])
def test_a_moment_outside_every_chunk_is_named(at_ms: float, expected: str) -> None:
    origin = 50.0
    deadline = Deadline(None, now=origin)
    f = _fields(chunk_debug_line(
        _records(origin, deadline), deadline, stop_at=origin + at_ms / 1000.0,
        now=origin + 0.300, reason=None,
    ))
    assert f["at_stop"] == expected
    assert f["deadline_ms"] == "none"
    assert f["at_deadline"] == "none"
    assert f["reason"] == "none"


def test_a_deadline_that_has_not_passed_names_no_chunk() -> None:
    origin = 7.0
    deadline = Deadline(500, now=origin)
    f = _fields(chunk_debug_line(
        _records(origin, deadline), deadline, stop_at=None, now=origin + 0.142,
        reason="external",
    ))
    assert f["deadline_ms"] == "500.0"
    assert f["at_deadline"] == "none"
    assert f["at_stop"] == "none"
    assert f["stop_ms"] == "none"


def test_no_chunk_at_all() -> None:
    f = _fields(chunk_debug_line(_ChunkLog(None), Deadline(10, now=0.0), stop_at=0.005, now=0.02,
                                 reason=None))
    assert f["n"] == "0"
    assert f["at_deadline"] == f["at_stop"] == f["last"] == f["longest"] == f["all"] == "none"


def test_the_log_and_the_line_stay_bounded_on_a_long_search() -> None:
    """Review C, F1 on #1801: 20,000 chunks made a 435 KB line, composed on
    the answer path. The log keeps the first and last chunks, the longest and
    the one in flight at the deadline; `n` stays exact."""
    origin = 0.0
    n = 10_000
    # 1 ms chunks back to back; the deadline passes inside chunk 5,000 (elided),
    # chunk 7,000 is the longest (elided too).
    deadline = Deadline(5000, now=origin)
    log = _ChunkLog(deadline.expires_at)
    log.searched = True
    t = origin
    for k in range(n):
        start = origin + k * 0.001 + 0.0001 + (0.049 if k > 7000 else 0.0)
        t = start + (0.050 if k == 7000 else 0.001)
        log.append(_ChunkRecord(start, t, 16, 16, 1.0))
    line = chunk_debug_line(log, deadline, stop_at=origin + 3.0005, now=t, reason="external")
    f = _fields(line)
    assert len(line) < 2500
    assert f["n"] == str(n)
    assert f["elided"] == str(n - _CHUNK_LOG_HEAD - _CHUNK_LOG_TAIL)
    kept = f["all"].split(";")
    assert len(kept) == _CHUNK_LOG_HEAD + _CHUNK_LOG_TAIL + 1
    assert kept[_CHUNK_LOG_HEAD] == "..."
    assert _chunk(f["at_deadline"])[2] == pytest.approx(4999.1)  # kept although elided
    assert _chunk(f["longest"])[3] == pytest.approx(50.0)
    assert f["at_stop"] == "elided"
    assert f["last"] == kept[-1]


# -- the search records its chunks ---------------------------------------------------


class _SlowAfterRoot(_SpreadEvaluator):
    """Fast for the root evaluation, then ``delay_s`` per batch."""

    def __init__(self, delay_s: float) -> None:
        self.delay_s = delay_s
        self.calls = 0

    def evaluate_encoded(
        self, x: np.ndarray, relations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self.calls += 1
        if self.calls > 1:
            time.sleep(self.delay_s)
        return super().evaluate_encoded(x, relations)


def _worker(evaluator: Any = None, chunk: int = 64) -> SearchWorker:
    return SearchWorker(
        _SpreadEvaluator() if evaluator is None else evaluator, device="cpu", chunk_sims=chunk,
        gumbel_cfg=GumbelConfig(simulations=chunk, topk=16, temperature=0.0, add_noise=False),
    )


def test_every_chunk_is_recorded_with_its_real_sims() -> None:
    worker = _worker(chunk=64)
    try:
        set_uci_debug(True)
        result = worker.run(chess.Board(), stop_event=threading.Event(),
                            deadline=Deadline(None), max_nodes=200, optimum_ms=None)
        f = _fields(worker.take_chunk_debug_line() or "")
        assert worker.take_chunk_debug_line() is None  # taken once
    finally:
        worker.close()
    chunks = [_chunk(c) for c in f["all"].split(";")]
    assert int(f["n"]) == len(chunks) >= 3
    assert sum(done for _, done, _, _, _ in chunks) == result.nodes == 200
    assert all(0 < req <= 64 for req, _, _, _, _ in chunks)
    # Each chunk starts after the one before it ended. The line rounds start
    # and length to 0.1 ms separately, so a printed end can sit up to 0.1 ms
    # past the real end and the next printed start up to 0.05 ms before the
    # real start: 0.15 ms of slack, with float noise on top. A 0.05 ms slack
    # failed on back-to-back chunks (1.06 + 2.06 ends at 3.12, printed
    # 1.1 + 2.1 = 3.2, next start printed 3.1).
    ends = [start + ms for _, _, start, ms, _ in chunks]
    assert all(chunks[k + 1][2] >= ends[k] - _PRINT_ROUNDING_MS
               for k in range(len(chunks) - 1))
    assert f["last"] == f["all"].split(";")[-1]
    assert f["reason"] == "max_nodes"


def test_the_chunk_that_spans_the_deadline_is_named() -> None:
    """Every chunk's batches take 40 ms against a 20 ms deadline: the first
    chunk is the one in flight when the deadline passes, and the line says how
    far past the deadline it ended."""
    worker = _worker(_SlowAfterRoot(0.040), chunk=32)
    try:
        set_uci_debug(True)
        worker.run(chess.Board(), stop_event=threading.Event(),
                   deadline=Deadline(20), max_nodes=None, optimum_ms=None)
        f = _fields(worker.take_chunk_debug_line() or "")
    finally:
        worker.close()
    _, _, start, ms, _ = _chunk(f["at_deadline"])
    assert start <= float(f["deadline_ms"]) == 20.0 < start + ms
    assert ms >= 40.0
    assert f["at_deadline"] == f["all"].split(";")[0]
    assert float(f["end_ms"]) >= start + ms


def test_debug_off_records_nothing() -> None:
    worker = _worker(chunk=64)
    try:
        set_uci_debug(False)
        worker.run(chess.Board(), stop_event=threading.Event(),
                   deadline=Deadline(None), max_nodes=128, optimum_ms=None)
        assert worker._chunk_log is None
        assert worker.take_chunk_debug_line() is None
        set_uci_debug(True)
        worker.run(chess.Board(), stop_event=threading.Event(),
                   deadline=Deadline(None), max_nodes=128, optimum_ms=None)
        assert worker._chunk_log
    finally:
        worker.close()


# -- the engine prints it, before the answer, with its stop --------------------------


def _blocking_worker(lines: list[str], stop_ats: list[float | None]) -> Any:
    worker = _mock_worker()

    def run(board: chess.Board, *, stop_event: threading.Event, **_kw: Any) -> SearchResult:
        stop_event.wait(10)
        move = next(iter(board_of(board).legal_moves)).uci()
        return SearchResult(move, None, 8, (move,), 0)

    def take(*, stop_at: float | None) -> str:
        stop_ats.append(stop_at)
        line = f"{PREFIX}n={len(stop_ats)}"
        lines.append(line)
        return line

    worker.run.side_effect = run
    worker.take_chunk_debug_line.side_effect = take
    return worker


def test_the_line_precedes_the_bestmove_and_carries_the_stop(timed_out: _TimedOut) -> None:
    lines: list[str] = []
    stop_ats: list[float | None] = []
    engine = Engine(_blocking_worker(lines, stop_ats), options=EngineOptions())
    set_uci_debug(True)
    try:
        engine.dispatch(parse_command("position startpos"))
        n0 = len(timed_out.stamps)
        engine.dispatch(parse_command("go infinite"))
        time.sleep(0.05)
        before = time.monotonic()
        engine.dispatch(parse_command("stop"))
        after = time.monotonic()
        assert timed_out.wait_bestmove_after(n0) is not None
        out = [ln for _, ln in timed_out.stamps[n0:]]
    finally:
        engine.close()
    assert len(stop_ats) == 1
    stop_at = stop_ats[0]
    assert stop_at is not None
    assert before <= stop_at <= after
    chunk = [k for k, ln in enumerate(out) if ln.startswith(PREFIX)]
    best = [k for k, ln in enumerate(out) if ln.startswith("bestmove ")]
    assert len(chunk) == 1, out
    assert len(best) == 1, out
    assert chunk[0] == best[0] - 1, out


def test_an_earlier_searchs_stop_is_not_this_searchs(timed_out: _TimedOut) -> None:
    lines: list[str] = []
    stop_ats: list[float | None] = []
    worker = _blocking_worker(lines, stop_ats)
    engine = Engine(worker, options=EngineOptions())
    set_uci_debug(True)
    try:
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go infinite"))
        engine.dispatch(parse_command("stop"))
        engine._wait_for_search()
        worker.run.side_effect = lambda board, **_kw: SearchResult("e2e4", None, 8, ("e2e4",), 0)
        n0 = len(timed_out.stamps)
        engine.dispatch(parse_command("go movetime 500"))
        assert timed_out.wait_bestmove_after(n0) is not None
        engine._wait_for_search()
    finally:
        engine.close()
    assert len(stop_ats) == 2
    assert stop_ats[0] is not None
    assert stop_ats[1] is None


def test_debug_off_never_asks_for_the_line(timed_out: _TimedOut) -> None:
    lines: list[str] = []
    stop_ats: list[float | None] = []
    worker = _blocking_worker(lines, stop_ats)
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command("position startpos"))
        n0 = len(timed_out.stamps)
        engine.dispatch(parse_command("go infinite"))
        engine.dispatch(parse_command("stop"))
        assert timed_out.wait_bestmove_after(n0) is not None
        engine._wait_for_search()
    finally:
        engine.close()
    assert worker.take_chunk_debug_line.call_count == 0
    assert engine._stop_seen == {}
    assert PREFIX not in timed_out.text()


def test_a_real_search_prints_one_line_before_its_answer(timed_out: _TimedOut) -> None:
    engine = Engine(_worker(chunk=64), options=EngineOptions())
    set_uci_debug(True)
    try:
        engine.dispatch(parse_command("position startpos"))
        n0 = len(timed_out.stamps)
        engine.dispatch(parse_command("go nodes 200"))
        assert timed_out.wait_bestmove_after(n0) is not None
        engine._wait_for_search()
        out = [ln for _, ln in timed_out.stamps[n0:]]
    finally:
        engine.close()
    chunk = [k for k, ln in enumerate(out) if ln.startswith(PREFIX)]
    best = [k for k, ln in enumerate(out) if ln.startswith("bestmove ")]
    assert len(chunk) == 1, out
    assert len(best) == 1, out
    assert chunk[0] < best[0], out
    f = _fields(out[chunk[0]])
    assert int(f["n"]) >= 1
    assert sum(_chunk(c)[1] for c in f["all"].split(";")) == 200


def test_a_silenced_searchs_line_goes_to_stderr_marked_late(
    capsys: pytest.CaptureFixture[str], timed_out: _TimedOut,
) -> None:
    """Review C, F2 on #1801: the watchdog answers a go whose search is still
    in a slow chunk (the tail #1787 measures). The search thread's chunk line
    is not dropped: it goes to stderr marked `late=1 gen=… mono_ms=…`, and
    stdout gets no chunk line at all (nothing after the bestmove)."""
    engine = Engine(_worker(_SlowAfterRoot(0.3), chunk=16), options=EngineOptions())
    set_uci_debug(True)
    try:
        engine.dispatch(parse_command("position startpos"))
        n0 = len(timed_out.stamps)
        # 150 ms: a 120 ms deadline after the 30 ms default overhead, far from
        # the 20 ms at-once gate (at 50 ms it was exactly 20: a few ms of
        # queueing answered at once). The 0.3 s batch outlives the watchdog.
        engine.dispatch(parse_command("go movetime 150"))
        assert timed_out.wait_bestmove_after(n0) is not None
        thread = engine._search_thread
        if thread is not None:
            thread.join(10)
        out = [ln for _, ln in timed_out.stamps[n0:]]
    finally:
        engine.close()
    assert "deadline watchdog" in "\n".join(out), out
    assert not [ln for ln in out if ln.startswith(PREFIX)], out
    err = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith(PREFIX)]
    assert len(err) == 1, err
    f = _fields(err[0])
    assert f["late"] == "1"
    assert int(f["gen"]) >= 1
    assert float(f["mono_ms"]) > 0.0
    assert int(f["n"]) >= 1
    assert float(f["end_ms"]) > float(f["deadline_ms"])


def test_the_path_names_the_classic_chunks_a_restricted_search_ran() -> None:
    """Codex P2 on #1801: with a pucv chunker installed, a `searchmoves` go
    runs classic Gumbel chunks; the line says so instead of the installed path."""
    from tests.test_native_search_boundaries import _puct_config, _puct_worker

    worker = _puct_worker(_SpreadEvaluator(), _puct_config())
    try:
        set_uci_debug(True)
        worker.run(chess.Board(), stop_event=threading.Event(), deadline=Deadline(None),
                   max_nodes=24, optimum_ms=None)
        assert _fields(worker.take_chunk_debug_line() or "")["path"] == "pucv"
        worker.reset_tree()
        worker.run(chess.Board(), stop_event=threading.Event(), deadline=Deadline(None),
                   max_nodes=24, optimum_ms=None, root_moves=("e2e4", "d2d4"))
        assert _fields(worker.take_chunk_debug_line() or "")["path"] == "gumbel"
    finally:
        worker.close()
    log = _ChunkLog(None)
    log.append(_ChunkRecord(0.0, 0.001, 16, 16, None))
    log.append(_ChunkRecord(0.002, 0.003, 16, 16, None), restricted=True)
    f = _fields(chunk_debug_line(log, Deadline(None, now=0.0), stop_at=None, now=0.004,
                                 reason=None, path="pucv"))
    assert f["path"] == "pucv+gumbel"


def test_a_shortcut_search_never_reports_the_previous_searchs_reason() -> None:
    """Codex P3 on #1801: a terminal root returns before the search's own
    stop-reason reset; its line must not carry the previous search's reason."""
    worker = _worker(chunk=64)
    try:
        set_uci_debug(True)
        worker.run(chess.Board(), stop_event=threading.Event(), deadline=Deadline(None),
                   max_nodes=64, optimum_ms=None)
        assert _fields(worker.take_chunk_debug_line() or "")["reason"] == "max_nodes"
        mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        assert mated.is_checkmate()
        worker.run(mated, stop_event=threading.Event(), deadline=Deadline(None),
                   max_nodes=64, optimum_ms=None)
        f = _fields(worker.take_chunk_debug_line() or "")
    finally:
        worker.close()
    assert f["n"] == "0"
    assert f["reason"] == "none"


class _RaisesAfterRoot(_SlowAfterRoot):
    """The root evaluation succeeds; the first chunk's batch sleeps, then raises."""

    def evaluate_encoded(
        self, x: np.ndarray, relations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.calls >= 1:
            time.sleep(self.delay_s)
            raise RuntimeError("evaluator failed mid-chunk")
        return super().evaluate_encoded(x, relations)


def test_a_chunk_that_raises_is_recorded() -> None:
    """Codex P2 on #1801 (6d91905f8): a chunk that exits by an exception (the
    engine answers from its fallback) stays in the line, marked done=raised,
    and is the one named at the deadline it spanned."""
    worker = _worker(_RaisesAfterRoot(0.040), chunk=32)
    try:
        set_uci_debug(True)
        with pytest.raises(RuntimeError, match="mid-chunk"):
            worker.run(chess.Board(), stop_event=threading.Event(),
                       deadline=Deadline(20), max_nodes=None, optimum_ms=None)
        f = _fields(worker.take_chunk_debug_line() or "")
    finally:
        worker.close()
    assert f["n"] == "1"
    req, done, start, ms, _pred = f["last"].split("/")
    assert done == "raised"
    assert int(req) > 0
    assert float(ms) >= 40.0
    assert float(start) <= 20.0 < float(start) + float(ms)
    assert f["at_deadline"] == f["last"] == f["all"] == f["longest"]


def test_a_parked_searchs_stop_survives_the_next_gos_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Codex on #1801 (c9250e884): a search parked past its join keeps running
    while a newer go gets its own `stop`; each search's line still gets the
    arrival time of its own stop, once."""
    lines: list[str] = []
    stop_ats: list[float | None] = []
    engine = Engine(_blocking_worker(lines, stop_ats), options=EngineOptions())
    monkeypatch.setattr(engine, "_wait_for_search", lambda **_kw: None)
    clock = iter([10.0, 20.0, 30.0])
    monkeypatch.setattr(engine_module.time, "monotonic", lambda: next(clock))
    set_uci_debug(True)
    try:
        engine._search_gen = 5
        engine._handle_stop()  # 10.0: the search that will be parked
        engine._search_gen = 6
        engine._handle_stop()  # 20.0: the newer go's stop
        engine._handle_stop()  # 30.0: a second stop for gen 6 keeps the first
        engine._take_chunk_debug_line(6)
        engine._take_chunk_debug_line(5)  # the orphan finishes last
        engine._take_chunk_debug_line(5)  # taken once
        engine._search_gen = 6 + engine_module._STOP_SEEN_KEEP_GENS
        engine._stop_seen[1] = 1.0
        monkeypatch.setattr(engine_module.time, "monotonic", lambda: 40.0)
        engine._handle_stop()
    finally:
        monkeypatch.setattr(engine_module.time, "monotonic", time.monotonic)
        engine.close()
    assert stop_ats == [20.0, 10.0, None]
    assert engine._stop_seen == {6 + engine_module._STOP_SEEN_KEEP_GENS: 40.0}  # bounded


def _long_chunk_line(n_chunks: int) -> str:
    """The real `chunk_debug_line` of a search of ``n_chunks`` 16-sim chunks."""
    origin = time.monotonic()
    deadline = Deadline(50, now=origin)
    log = _ChunkLog(deadline.expires_at)
    log.searched = True
    for k in range(n_chunks):
        start = origin + (1.0 + 3.0 * k) / 1000.0
        log.append(_ChunkRecord(start, start + 0.0025, 16, 16, 2.5))
    return chunk_debug_line(log, deadline, stop_at=None, now=origin + 3.0 * n_chunks / 1000.0,
                            reason="time", path="gumbel")


def test_a_long_silenced_line_keeps_its_late_marker_at_the_front(
    capsys: pytest.CaptureFixture[str], timed_out: _TimedOut,
) -> None:
    """Review C on #1801 (surviving mutant): a full chunk line of a long search
    is 1.1-1.4 KB and the stderr helper cuts at 1,000 characters, so the
    `late=1 gen=… mono_ms=…` marker must be at the front: at the end it would be
    cut off and the late line lost to the readout. The worker's search outlives
    the watchdog's answer and hands the engine a real 64-chunk line."""
    line = _long_chunk_line(64)
    assert len(line) > 1100  # longer than the helper's cut
    worker = _mock_worker()

    def run(board: chess.Board, **_kw: Any) -> SearchResult:
        time.sleep(0.6)  # well past `go movetime 150`'s budget: the watchdog answers
        move = next(iter(board_of(board).legal_moves)).uci()
        return SearchResult(move, None, 8, (move,), 0)

    worker.run.side_effect = run
    worker.take_chunk_debug_line.side_effect = lambda **_kw: line
    engine = Engine(worker, options=EngineOptions())
    set_uci_debug(True)
    try:
        engine.dispatch(parse_command("position startpos"))
        n0 = len(timed_out.stamps)
        # 150 ms, not 50: 50 ms minus the 30 ms overhead is exactly the 20 ms
        # at-once gate, and 4 ms of queueing under load answered at once.
        engine.dispatch(parse_command("go movetime 150"))
        assert timed_out.wait_bestmove_after(n0) is not None
        thread = engine._search_thread
        if thread is not None:
            thread.join(10)
        out = [ln for _, ln in timed_out.stamps[n0:]]
    finally:
        engine.close()
    assert "deadline watchdog" in "\n".join(out), out
    err = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith(PREFIX)]
    assert len(err) == 1, err
    assert err[0].startswith(f"{PREFIX}late=1 gen="), err[0][:120]
    f = _fields(err[0].rsplit(" ", 1)[0])  # the cut leaves the last token incomplete
    assert float(f["mono_ms"]) > 0.0
    assert f["n"] == "64"
    assert len(err[0]) == 1000  # the helper cut it: only a front marker survives
