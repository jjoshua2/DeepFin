"""#1789 PR B: the search's root tablebase shortcut is bounded by the go's
deadline, and reserves through the engine's one-probe gate (#1781).

On cold 6-man tables a root probe took 33-42+ ms against a 20 ms deadline: the
watchdog answered `first_legal`, and the next go found the worker still inside
the C probe and answered busy. Now the probe runs on a helper waited at most
`_tb_shortcut_limit_ms`; given up on, the root is searched (its leaves still see
the tables), and a later go does not wait behind it.

All on the committed 3-man fixture, with the C root probe held by a test seam,
so everything runs in CI.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import chess.syzygy
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.tb import _tb_ext as real_tb_ext
from chess_anti_engine.uci import tb_root
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import CmdSetOption, parse_command, set_uci_debug
from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.tb_probe_gate import SHORTCUT_THREAD_NAME, TbProbeGate
from chess_anti_engine.uci.time_manager import Deadline
from tests._child_env import gpu_free_env
from tests.test_uci_compliance_p2 import _go, _Out, _tiny_worker
from tests.test_uci_smoke import _make_tiny_checkpoint

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "syzygy_3man"
_KRK = "8/8/8/4k3/8/8/8/KR6 w - - 0 1"      # white wins
_KQK = "8/8/3k4/8/8/8/8/KQ6 w - - 0 1"      # white wins
_LINE = "info string debug: tb_shortcut "


class _HeldC:
    """The real C module, except that `probe_root_fen` can be held: while
    `hold` is set each root probe waits for `release` (as a cold read sits in
    C), and every call is recorded."""

    def __init__(self) -> None:
        self.hold = threading.Event()
        self.release = threading.Event()
        self.entered: list[str] = []
        self.returned: list[str] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(real_tb_ext, name)

    def probe_root_fen(self, fen: str, *args: Any, **kwargs: Any) -> Any:
        self.entered.append(fen)
        if self.hold.is_set():
            self.release.wait(10)
        rows = real_tb_ext.probe_root_fen(fen, *args, **kwargs)
        self.returned.append(fen)
        return rows


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> Iterator[_HeldC]:
    fake = _HeldC()
    monkeypatch.setattr(tb_root, "_tb_ext", fake)
    yield fake
    fake.release.set()


@pytest.fixture
def capture(monkeypatch: pytest.MonkeyPatch) -> _Out:
    out = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=out, stderr=sys.stderr))
    return out


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    yield
    set_uci_debug(False)
    tb_root.unload()


def _engine(**options: Any) -> tuple[Engine, SearchWorker]:
    worker = _tiny_worker()
    engine = Engine(worker, options=EngineOptions(**options))
    engine.dispatch(CmdSetOption(name="SyzygyPath", value=str(FIXTURE)))
    set_uci_debug(True)
    return engine, worker


def _fields(line: str) -> dict[str, str]:
    return dict(re.findall(r"(\w+)=(\S+)", line[len(_LINE):]))


def _goes(capture: _Out, n0: int) -> tuple[list[str], dict[str, str] | None, str]:
    """(lines since n0, the tb_shortcut line's fields or None, the bestmove)."""
    lines = capture.text().splitlines()[n0:]
    debug = [ln for ln in lines if ln.startswith(_LINE)]
    best = [ln for ln in lines if ln.startswith("bestmove ")]
    return lines, (_fields(debug[0]) if debug else None), best[-1].split()[1]


def _child_wdl(fen: str, uci: str) -> int:
    board = chess.Board(fen)
    board.push_uci(uci)
    with chess.syzygy.open_tablebase(str(FIXTURE)) as tb:
        return tb.probe_wdl(board)


def test_a_slow_probe_gives_way_and_the_searched_root_keeps_its_win(capture, held, monkeypatch) -> None:
    """Review E, B-1: the probe is held past its limit, the root is searched,
    and the searched answer keeps the table's WDL class (the leaves see the
    tables and the proven-won stop answers a proven child). The held probe
    keeps the engine's reservation (the fallback's table tier would skip)."""
    # The reserve is the measured minimal chunk + 8 ms (#1791's price): the
    # 5090's 12 ms would leave this loaded CPU's first chunk short. The point
    # here is the give-way; the reserve's arithmetic has its own test.
    engine, worker = _engine(move_overhead_ms=0)
    monkeypatch.setattr(worker, "fastest_min_chunk_ms", lambda: 142.0)  # a 150 ms reserve
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        n0 = len(capture.text().splitlines())
        _go(engine, "go movetime 300")
        lines, f, best = _goes(capture, n0)
        assert f is not None, lines
        assert f["outcome"] == "timeout", lines
        assert 100.0 <= float(f["limit_ms"]) <= 300.0, f
        assert not [ln for ln in lines if "search stalled" in ln or "bestmove_fallback_used" in ln], lines
        assert _child_wdl(_KRK, best) == -2, (best, lines)  # the opponent is lost after it
        assert held.entered == [_KRK]
        assert held.returned == []
        assert engine._tb_probe_pending()
    finally:
        held.release.set()
        engine.close()


def test_a_probe_given_up_on_reports_its_numbers_late_on_stderr(capture, held, capsys) -> None:
    """The timed-out tail is what #1789 measures: the go's own line reads
    `outcome=timeout` with zeros, and once the abandoned helper's probe
    returns it writes `outcome=late_return` with the real C look-ups (KRvK:
    239/239 on the fixture) to stderr, `late=1`, never to stdout."""
    engine, _ = _engine(move_overhead_ms=0)
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        n0 = len(capture.text().splitlines())
        _go(engine, "go movetime 200")
        lines, f, _best = _goes(capture, n0)
        assert f is not None, lines
        assert f["outcome"] == "timeout", lines
        assert (f["root_probes"], f["dtz_lookups"]) == ("0", "0"), f
        held.release.set()
        deadline = time.monotonic() + 5.0
        while engine._tb_probe_pending() and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)  # the line is written just after the probe's event
    finally:
        held.release.set()
        engine.close()
    assert not [ln for ln in capture.text().splitlines() if "late_return" in ln]
    err = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith(_LINE)]
    assert len(err) == 1, err
    g = _fields(err[0])
    assert (g["outcome"], g["late"], g["root_probes"]) == ("late_return", "1", "1"), err[0]
    assert (g["wdl_lookups"], g["dtz_lookups"]) == ("239", "239"), err[0]


@pytest.mark.parametrize("stderr_kind", ["none", "full_pipe"])
def test_a_late_line_never_holds_the_reservation(capture, held, monkeypatch, stderr_kind) -> None:
    """Review E on #1792, applied to PR B: the helper's `late_return` write
    goes through the bounded pattern, so with stderr gone or a full pipe
    nobody reads, the helper neither raises nor blocks -- its probe's
    reservation is released within a bound and the next go's shortcut answers."""
    r = stream = None
    if stderr_kind == "none":
        monkeypatch.setattr(sys, "stderr", None)
    else:
        r, w = os.pipe()
        os.set_blocking(w, False)
        try:
            while True:
                os.write(w, b"x" * 65536)
        except BlockingIOError:
            pass
        os.set_blocking(w, True)
        stream = os.fdopen(w, "w")
        monkeypatch.setattr(sys, "stderr", stream)
    engine, _ = _engine(move_overhead_ms=0)
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        n0 = len(capture.text().splitlines())
        _go(engine, "go movetime 200")
        _lines, f, _best = _goes(capture, n0)
        assert f is not None
        assert f["outcome"] == "timeout"
        held.hold.clear()
        held.release.set()
        t0 = time.monotonic()
        while engine._tb_probe_pending() and time.monotonic() - t0 < 2.0:
            time.sleep(0.01)
        assert not engine._tb_probe_pending(), "the helper is stuck in its late write"
        n1 = len(capture.text().splitlines())
        _go(engine, "go movetime 300")
        _lines, g, _best = _goes(capture, n1)
        assert g is not None, _lines
        assert g["outcome"] == "answered", _lines
    finally:
        held.release.set()
        engine.close()
        monkeypatch.undo()
        if r is not None:
            os.close(r)
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def test_the_next_go_behind_a_pending_probe_searches_at_once(capture, held) -> None:
    """#1781: while an earlier probe (here the fallback tier's, reserved on the
    engine's gate) has not returned, the shortcut is skipped -- no C call, no
    wait on the C mutex -- and the root is searched, not answered busy."""
    engine, _ = _engine(move_overhead_ms=0)
    try:
        engine._tb_probe_done = threading.Event()  # an abandoned probe, still in C
        engine.dispatch(parse_command(f"position fen {_KQK}"))
        n0 = len(capture.text().splitlines())
        started = time.monotonic()
        _go(engine, "go movetime 300")
        took = time.monotonic() - started
        lines, f, best = _goes(capture, n0)
        assert f is not None, lines
        assert f["outcome"] == "skipped_pending", lines
        assert held.entered == []
        assert not [ln for ln in lines if "not started" in ln or "search stalled" in ln], lines
        assert _child_wdl(_KQK, best) == -2, (best, lines)
        assert took < 2.0
    finally:
        engine.close()


@pytest.mark.parametrize("include_ponder", [False, True])
@pytest.mark.parametrize("fen", [_KRK, _KQK, "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1", "8/8/8/4k3/8/8/8/KR6 b - - 0 1"])
def test_a_probe_that_returns_in_time_is_the_inline_answer(fen: str, include_ponder: bool) -> None:
    """Equivalence: the bounded shortcut, finishing in time, returns exactly
    the inline shortcut's `SearchResult` -- move, ponder, score, mate, tbhits
    -- with and without `searchmoves`."""
    engine, worker = _engine()
    try:
        board = chess.Board(fen)
        legal = list(board.legal_moves)
        from chess_anti_engine.moves import move_to_index

        subsets: list[set[int] | None] = [None, {int(move_to_index(m, board)) for m in legal[::2]}]
        for allowed in subsets:
            inline = worker._try_tb_shortcut(board, Deadline(None), None, include_ponder=include_ponder,
                                             allowed_root_indices=allowed)
            bounded = worker._try_tb_shortcut(board, Deadline(10_000), None, include_ponder=include_ponder,
                                              allowed_root_indices=allowed, stop_event=threading.Event())
            assert inline is not None
            assert bounded == inline
    finally:
        engine.close()


def test_stop_during_an_unlimited_probe_answers_promptly(capture, held) -> None:
    """No deadline (`go infinite`): the probe is waited for, but `stop` gives
    it up at once and the search answers -- not after the C call returns."""
    engine, _ = _engine()
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        n0 = len(capture.text().splitlines())
        engine.dispatch(parse_command("go infinite"))
        deadline = time.monotonic() + 5.0
        while not held.entered and time.monotonic() < deadline:
            time.sleep(0.002)
        assert held.entered == [_KRK]
        stopped_at = time.monotonic()
        engine.dispatch(parse_command("stop"))
        thread = engine._search_thread
        if thread is not None:
            thread.join(5)
        assert capture.wait_bestmoves(1)
        assert time.monotonic() - stopped_at < 1.0
        lines, f, _ = _goes(capture, n0)
        assert f is not None, lines
        assert (f["outcome"], f["limit_ms"]) == ("stopped", "none"), lines
        assert held.returned == []
    finally:
        held.release.set()
        engine.close()


def test_a_path_whose_leaves_miss_the_tables_waits_for_the_probe(
    held, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review E, B-1's guard: on a search path whose leaves would not see the
    tables (`leaf_tb_inactive_mode`; none of the five wired paths today), a
    give-up would search blind -- so the probe gets no limit: held past what a
    100 ms deadline's limit would be (88 ms), it is still waited for and
    answers. (Called directly: a clocked go would meanwhile reach its
    watchdog, which is the go's business, not the shortcut's.)"""
    engine, worker = _engine()
    monkeypatch.setattr(worker, "leaf_tb_inactive_mode", lambda: "future_path")
    try:
        held.hold.set()
        threading.Timer(0.3, held.release.set).start()
        board = chess.Board(_KRK)
        started = time.monotonic()
        short = worker._try_tb_shortcut(board, Deadline(100), None, include_ponder=False,
                                        stop_event=threading.Event())
        assert time.monotonic() - started >= 0.25
        assert short is not None
        assert short.tbhits == 1
        assert held.returned == [_KRK]
    finally:
        held.release.set()
        engine.close()


@pytest.mark.parametrize("path", ["gumbel", "walker", "pucv", "pucv_pool", "rpg"])
def test_every_wired_search_path_has_leaf_probes(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The bound is safe because every wired path's leaves see the tables; a
    new path that does not makes `_tb_shortcut_limit_ms` wait (above) until
    its leaf transport exists. This pins today's five."""
    worker = _tiny_worker()
    try:
        worker._tb_probe = object()  # type: ignore[assignment]  # a probe is installed
        monkeypatch.setattr(worker, "realized_search_path", lambda: path)
        assert worker.leaf_tb_inactive_mode() is None
        assert worker._tb_shortcut_limit_ms(Deadline(100)) is not None
        monkeypatch.setattr(worker, "realized_search_path", lambda: "a_new_path")
        assert worker.leaf_tb_inactive_mode() == "a_new_path"
        assert worker._tb_shortcut_limit_ms(Deadline(100)) is None
    finally:
        worker._tb_probe = None
        worker.close()


@pytest.mark.parametrize(("price", "remaining", "want"), [
    (None, 20, 10.0), (None, 100, 88.0), (None, 8, 4.0), (None, 0, 0.0),  # unpriced: 12 ms
    (4.0, 100, 88.0),     # the 5090's price: the same 12 ms
    (42.0, 100, 50.0),    # a slower host: 50 ms reserve
    (350.0, 100, 50.0),   # a loaded CPU: the floor, half of what is left
    (0.0, 100, 88.0),     # not a positive price: the fixed reserve
    ("bogus", 100, 88.0),
])
def test_the_limit_leaves_the_search_its_reserve(
    price: object, remaining: int, want: float, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """remaining - (measured minimal chunk + 8 ms; 12 ms unpriced), but at
    least half of what is left; 0 when nothing is."""
    worker = _tiny_worker()
    monkeypatch.setattr(worker, "fastest_min_chunk_ms", lambda: price)
    try:
        now = time.monotonic()
        limit = worker._tb_shortcut_limit_ms(Deadline(remaining, now=now))
        assert limit is not None
        assert abs(limit - want) <= 1.0, limit
    finally:
        worker.close()


def test_a_shortcut_helper_that_cannot_start_releases_the_reservation(
    capture, held, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No thread to be had: the root is searched, nothing stays reserved, and
    once threads start again the shortcut answers."""
    real_start = threading.Thread.start

    def failing_start(self: threading.Thread) -> None:
        if self.name == SHORTCUT_THREAD_NAME:
            raise RuntimeError("can't start new thread")
        real_start(self)

    engine, _ = _engine(move_overhead_ms=0)
    try:
        monkeypatch.setattr(threading.Thread, "start", failing_start)
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        n0 = len(capture.text().splitlines())
        _go(engine, "go movetime 300")
        _, f, _ = _goes(capture, n0)
        assert f is not None
        assert f["outcome"] == "no_thread"
        assert not engine._tb_probe_pending()
        monkeypatch.setattr(threading.Thread, "start", real_start)  # not undo(): capture stays
        n1 = len(capture.text().splitlines())
        _go(engine, "go movetime 300")
        _, f, _ = _goes(capture, n1)
        assert f is not None
        assert f["outcome"] == "answered"
        assert held.entered == [_KRK]
    finally:
        engine.close()


def test_the_gate_hands_back_what_the_probe_raised() -> None:
    gate = TbProbeGate()

    def broken() -> None:
        raise tb_root.RootTablebaseError("re-initialised")

    with pytest.raises(tb_root.RootTablebaseError):
        gate.run_bounded(broken, 1.0)
    assert not gate.pending()
    assert gate.run_bounded(lambda: 7, 1.0) == ("done", 7)


# A `sitecustomize` holding every C root probe for 60 s, and marking entry.
_HOLD = """\
import os
from chess_anti_engine.tb import _tb_ext
_real = _tb_ext.probe_root_fen
def _held(fen, *a, **k):
    with open(os.environ["TB_HOLD_MARKER"], "a") as fh:
        fh.write("entered\\n")
    import time
    time.sleep(60)
    with open(os.environ["TB_HOLD_MARKER"], "a") as fh:
        fh.write("returned\\n")
    return _real(fen, *a, **k)
_tb_ext.probe_root_fen = _held
"""


def test_quit_while_a_helper_sits_in_a_slow_probe_exits_within_the_bound(tmp_path: Path) -> None:
    """Review E, B-4: an abandoned shortcut helper is a daemon in C without
    the GIL; `quit` never frees the tables (that would wait for the probe on
    the table lock), so the engine process still leaves within #1757's bound."""
    from chess_anti_engine.uci.subprocess_client import LineReader, send_line

    checkpoint = _make_tiny_checkpoint(tmp_path)
    hold = tmp_path / "hold"
    hold.mkdir()
    (hold / "sitecustomize.py").write_text(_HOLD)
    marker = tmp_path / "marker.txt"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(hold), env.get("PYTHONPATH") or "."])
    env["TB_HOLD_MARKER"] = str(marker)
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "chess_anti_engine.uci", "--checkpoint", str(checkpoint),
         "--device", "cpu", "--no-compile"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=gpu_free_env(env),
    )
    reader = LineReader(proc)
    try:
        send_line(proc, "uci")
        reader.read_until("uciok")
        send_line(proc, f"setoption name SyzygyPath value {FIXTURE}")
        send_line(proc, "setoption name MoveOverheadMs value 0")
        send_line(proc, "isready")
        reader.read_until("readyok", timeout_s=60.0)
        send_line(proc, f"position fen {_KRK}")
        send_line(proc, "go movetime 300")
        reader.read_until("bestmove", timeout_s=30.0)
        assert marker.read_text().split() == ["entered"]
        quit_at = time.monotonic()
        send_line(proc, "quit")
        rc = proc.wait(timeout=30)
        took = time.monotonic() - quit_at
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    assert rc == 0
    assert took < 8.75, took
    assert marker.read_text().split() == ["entered"]


def test_the_helper_probes_its_own_board_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A probe pushes and pops moves on its board (the claim checks) and may
    still be doing so after the search gave up on it; the search's board is
    never that board, and the copy keeps the move stack (threefold rules)."""
    import chess_anti_engine.uci.search as search_module

    seen: list[chess.Board] = []
    real = search_module._try_tb_root_bestmove

    def recording(board: chess.Board, *a: Any, **k: Any) -> Any:
        seen.append(board)
        return real(board, *a, **k)

    monkeypatch.setattr(search_module, "_try_tb_root_bestmove", recording)
    engine, worker = _engine()
    try:
        board = chess.Board("8/8/8/4k3/8/8/8/KR6 w - - 0 1")
        board.push_uci("b1b2")
        board.push_uci("e5e6")
        assert worker._try_tb_shortcut(board, Deadline(10_000), None, include_ponder=False,
                                       stop_event=threading.Event()) is not None
        assert len(seen) == 1
        assert seen[0] is not board
        assert seen[0].move_stack == board.move_stack
    finally:
        engine.close()
