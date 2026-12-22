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
from chess_anti_engine.position import Position, from_fen
from chess_anti_engine.tb import _tb_ext as real_tb_ext
from chess_anti_engine.uci import tb_root
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import CmdSetOption, parse_command, set_uci_debug
from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.search import _as_position, _TbInflight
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
            self.release.wait(60)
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


def _fixed_limit(monkeypatch: pytest.MonkeyPatch, worker: SearchWorker, ms: float, *,
                 clocked_only: bool = False) -> None:
    """The shortcut waits ``ms`` for its probe, whatever the go's clock.

    A held probe then gives way as a real `timeout` of the gate's bounded
    wait (`TbProbeGate.run_bounded`), paired with a `go nodes` search that
    no watchdog answers. A limit derived from a 200-300 ms deadline could
    be spent before the search thread even reached the shortcut on a
    starved runner (`no_time`: no probe, nothing given up), and the
    watchdog then answered before the search. `_tb_shortcut_limit_ms`'s
    arithmetic is pinned on its own (`test_the_limit_leaves_the_search_its_reserve`);
    a deadline-derived give-up end to end by
    `test_an_adopted_answer_ends_the_search_at_the_next_chunk`.
    ``clocked_only``: no limit for a go without a deadline (a ponder phase),
    as the real one."""
    def limit(deadline: Deadline) -> float | None:
        if clocked_only and deadline.remaining_ms() is None:
            return None
        return ms

    monkeypatch.setattr(worker, "_tb_shortcut_limit_ms", limit)


def _late_lines_kept(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The late stderr writer waits for its line (30 s) instead of dropping
    it after 50 ms: on a starved runner its writer thread may not run within
    50 ms, and the line was then dropped -- the bound is the writer's
    business (`test_a_late_line_never_holds_the_reservation`), not the
    content's."""
    import chess_anti_engine.uci.search as search_module

    # An earlier test's released helper may still be writing its own late
    # line: let it finish, and drop it, before this one's is read.
    assert _wait_for(lambda: not [t for t in threading.enumerate()
                                  if t.name in (SHORTCUT_THREAD_NAME, "uci-late-stderr")], 30.0)
    capsys.readouterr()
    monkeypatch.setattr(search_module, "_LATE_WRITE_LIMIT_S", 30.0)


def test_a_slow_probe_gives_way_and_the_searched_root_keeps_its_win(capture, held, monkeypatch) -> None:
    """Review E, B-1: the probe is held past its limit, the root is searched,
    and the searched answer keeps the table's WDL class (the leaves see the
    tables and the proven-won stop answers a proven child). The held probe
    keeps the engine's reservation (the fallback's table tier would skip)."""
    # The point here is the give-way; the limit's arithmetic has its own test
    # (`_fixed_limit`: a clocked go's limit could be spent before the
    # shortcut on a starved runner).
    engine, worker = _engine(move_overhead_ms=0)
    _fixed_limit(monkeypatch, worker, 20.0)
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        n0 = len(capture.text().splitlines())
        _go_untimed(engine, capture, "go nodes 64")
        lines, f, best = _goes(capture, n0)
        assert f is not None, lines
        assert (f["outcome"], f["limit_ms"]) == ("timeout", "20.0"), lines
        assert not [ln for ln in lines if "search stalled" in ln or "bestmove_fallback_used" in ln], lines
        assert _child_wdl(_KRK, best) == -2, (best, lines)  # the opponent is lost after it
        assert held.entered == [_KRK]
        assert held.returned == []
        assert engine._tb_probe_pending()
    finally:
        held.release.set()
        engine.close()


def test_a_probe_given_up_on_reports_its_numbers_late_on_stderr(capture, held, capsys, monkeypatch) -> None:
    """The timed-out tail is what #1789 measures: the go's own line reads
    `outcome=timeout` with zeros, and once the abandoned helper's probe
    returns it writes `outcome=late_return` with the real C look-ups (KRvK:
    239/239 on the fixture) to stderr, `late=1`, never to stdout."""
    _late_lines_kept(monkeypatch, capsys)
    engine, worker = _engine(move_overhead_ms=0)
    _fixed_limit(monkeypatch, worker, 20.0)
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        n0 = len(capture.text().splitlines())
        _go_untimed(engine, capture, "go nodes 64")
        lines, f, _best = _goes(capture, n0)
        assert f is not None, lines
        assert f["outcome"] == "timeout", lines
        assert (f["root_probes"], f["dtz_lookups"]) == ("0", "0"), f
        held.release.set()
        # The helper writes its line (waited for, `_late_lines_kept`) before
        # it frees the reservation.
        assert _wait_for(lambda: not engine._tb_probe_pending(), timeout=30.0)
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
    engine, worker = _engine(move_overhead_ms=0)
    _fixed_limit(monkeypatch, worker, 20.0)
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        n0 = len(capture.text().splitlines())
        _go_untimed(engine, capture, "go nodes 64")
        _lines, f, _best = _goes(capture, n0)
        assert f is not None
        assert f["outcome"] == "timeout"
        held.hold.clear()
        held.release.set()
        # Stuck, the helper would hold the reservation for good (a blocking
        # write on the full pipe never returns); the cap only bounds a hang.
        assert _wait_for(lambda: not engine._tb_probe_pending(), timeout=30.0), \
            "the helper is stuck in its late write"
        n1 = len(capture.text().splitlines())
        _go_untimed(engine, capture, "go nodes 64")
        _lines, g, _best = _goes(capture, n1)
        assert g is not None, _lines
        # The same root again: the returned probe's answer is reused (P2-2's record).
        assert g["outcome"] == "reused", _lines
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
        # A go with no deadline: had it waited behind the probe (which never
        # returns), it would never answer -- no clock decides it.
        _go_untimed(engine, capture, "go nodes 64")
        lines, f, best = _goes(capture, n0)
        assert f is not None, lines
        assert f["outcome"] == "skipped_pending", lines
        assert held.entered == []
        assert not [ln for ln in lines if "not started" in ln or "search stalled" in ln], lines
        assert _child_wdl(_KQK, best) == -2, (best, lines)
        assert not engine._tb_probe_done.is_set()  # answered while the probe was still out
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
            inline = worker._try_tb_shortcut(_as_position(board), Deadline(None), None, include_ponder=include_ponder,
                                             allowed_root_indices=allowed)
            bounded = worker._try_tb_shortcut(_as_position(board), Deadline(10_000), None, include_ponder=include_ponder,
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
        engine.dispatch(parse_command("stop"))
        assert capture.wait_bestmoves(1, timeout=30.0)
        # Answered while the probe is still held in C (it would return only at
        # the release, after 60 s): `stop`, not the C call, ended the wait.
        assert held.returned == []
        thread = engine._search_thread
        if thread is not None:
            thread.join(30)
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
        short = worker._try_tb_shortcut(_as_position(board), Deadline(100), None, include_ponder=False,
                                        stop_event=threading.Event())
        assert time.monotonic() - started >= 0.25
        assert short is not None
        assert short.tbhits == 1
        assert held.returned == [_KRK]
    finally:
        held.release.set()
        engine.close()


@pytest.mark.parametrize("path", ["gumbel", "pucv", "pucv_pool", "rpg"])
def test_every_wired_search_path_has_leaf_probes(path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The bound is safe because every wired path's leaves see the tables; a
    new path that does not makes `_tb_shortcut_limit_ms` wait (above) until
    its leaf transport exists. This pins today's four (the walker pool is
    deleted, #1786: `walker` is no longer a path `realized_search_path` names)."""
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
        _go_untimed(engine, capture, "go nodes 64")  # no watchdog, whose fallback tier would probe too
        _, f, _ = _goes(capture, n0)
        assert f is not None
        assert f["outcome"] == "no_thread"
        assert not engine._tb_probe_pending()
        monkeypatch.setattr(threading.Thread, "start", real_start)  # not undo(): capture stays
        n1 = len(capture.text().splitlines())
        _go_untimed(engine, capture, "go nodes 64")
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


class _SetWhileLooking(threading.Event):
    """A `stop` as a waiter finds it that has lost the processor: looking at
    it takes 50 ms, and it is set at the end."""

    def is_set(self) -> bool:
        time.sleep(0.05)
        return True


def test_a_give_up_past_the_limit_is_a_timeout_whatever_stop_says() -> None:
    """The go's own deadline timer sets the same `stop`, always after the
    limit: a waiter that looks late finds both, and what ended its wait was
    the limit. Only a `stop` within the limit is `stopped`."""
    release = threading.Event()
    try:
        assert TbProbeGate().run_bounded(lambda: release.wait(60), 0.02, stop=_SetWhileLooking()) == ("timeout", None)
        assert TbProbeGate().run_bounded(lambda: release.wait(60), 3600.0, stop=_stopped()) == ("stopped", None)
        assert TbProbeGate().run_bounded(lambda: release.wait(60), None, stop=_stopped()) == ("stopped", None)
    finally:
        release.set()


# A `sitecustomize` holding every C root probe for 120 s, and marking entry.
_HOLD = """\
import os
from chess_anti_engine.tb import _tb_ext
_real = _tb_ext.probe_root_fen
def _held(fen, *a, **k):
    with open(os.environ["TB_HOLD_MARKER"], "a") as fh:
        fh.write("entered\\n")
    import time
    time.sleep(120)
    with open(os.environ["TB_HOLD_MARKER"], "a") as fh:
        fh.write("returned\\n")
    return _real(fen, *a, **k)
_tb_ext.probe_root_fen = _held
"""


def test_quit_while_a_helper_sits_in_a_slow_probe_exits_within_the_bound(tmp_path: Path) -> None:
    """Review E, B-4: an abandoned shortcut helper is a daemon in C without
    the GIL; `quit` never frees the tables (that would wait for the probe on
    the table lock), so the engine process still leaves within #1757's bound.

    Ordering, not seconds: the process has exited, cleanly, while the probe
    is still held (it returns only after 120 s, and would write `returned`).
    A wall bound on the exit failed on a starved runner, where the engine's
    start-up alone outran the 60 s `uciok` wait."""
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
        reader.read_until("uciok", timeout_s=300.0)
        send_line(proc, f"setoption name SyzygyPath value {FIXTURE}")
        send_line(proc, "setoption name MoveOverheadMs value 0")
        send_line(proc, "isready")
        reader.read_until("readyok", timeout_s=300.0)
        send_line(proc, f"position fen {_KRK}")
        # Given up by `stop` once the helper is in the held probe: a clocked
        # go on a starved runner could reach the shortcut with no time left
        # and start no helper at all (`no_time`).
        send_line(proc, "go infinite")
        assert _wait_for(lambda: marker.exists() and marker.read_text().split() == ["entered"], 300.0)
        send_line(proc, "stop")
        reader.read_until("bestmove", timeout_s=30.0)
        assert marker.read_text().split() == ["entered"]
        send_line(proc, "quit")
        rc = proc.wait(timeout=100)  # before the held probe could return (120 s)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    assert rc == 0
    assert marker.read_text().split() == ["entered"]  # it never waited for the probe


def test_the_helper_probes_its_own_board_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A probe reads its positions (a `Position` fills its move tables
    lazily) and may still be doing so after the search gave up on it; the
    search's root is never one of them, and the tables' copy keeps the
    history since the last zeroing move (threefold rules), the root's copy
    the whole game (#1831 slice 8)."""
    import chess_anti_engine.uci.search as search_module

    seen: list[tuple[Position, Position]] = []
    real = search_module._try_tb_root_bestmove

    def recording(tables: Position, root: Position, *a: Any, **k: Any) -> Any:
        seen.append((tables, root))
        return real(tables, root, *a, **k)

    monkeypatch.setattr(search_module, "_try_tb_root_bestmove", recording)
    engine, worker = _engine()
    try:
        board = chess.Board("8/8/8/4k3/8/8/8/KR6 w - - 0 1")
        for uci in ("b1b2", "e5e6", "b2b6", "e6e5", "b6b5", "e5e4"):
            board.push_uci(uci)
        root = _as_position(board)
        assert worker._try_tb_shortcut(root, Deadline(10_000), None, include_ponder=False,
                                       stop_event=threading.Event()) is not None
        assert len(seen) == 1
        tables, probed_root = seen[0]
        assert tables is not root
        assert probed_root is not root
        assert tables.move_history() == root.move_history() == [m.uci() for m in board.move_stack]
        assert probed_root.move_history() == root.move_history()
    finally:
        engine.close()


# -- review E on #1795: adoption before the bestmove (P2-1), ponderhit (P2-2) ----------

_KRK_90 = "8/8/8/4k3/8/8/8/KR6 w - - 90 120"   # KRvK at halfmove 90: the 50-move edge


def _wait_for(pred: Any, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.002)
    return False


def _inline_answer(fen: str, held: _HeldC, *, include_ponder: bool = False) -> str:
    """The exact tablebase move, from the inline (unbounded) shortcut; the
    probe it makes is not counted in ``held``."""
    engine, worker = _engine()
    try:
        short = worker._try_tb_shortcut(_as_position(chess.Board(fen)), Deadline(None), None, include_ponder=include_ponder)
        assert short is not None
        return short.bestmove_uci
    finally:
        engine.close()
        held.entered.clear()
        held.returned.clear()


def _search_until_the_probe_returns(monkeypatch: pytest.MonkeyPatch, worker: SearchWorker) -> None:
    """The search's own stop rules say "go on" until the given-up probe has
    returned: a proven-won root could otherwise end the search first, and
    whether the probe beat it would be a race. Once it has, the next check
    between chunks (or the last one) adopts its answer."""
    real_stop = worker._should_stop_search

    def stop_once_returned(**kwargs: Any) -> Any:
        record = worker._tb_inflight
        if record is None or not record.returned.is_set():
            return None
        return real_stop(**kwargs)

    monkeypatch.setattr(worker, "_should_stop_search", stop_once_returned)


@pytest.mark.parametrize("halfmove", [80, 90, 98])
def test_a_probe_returning_before_the_bestmove_is_adopted(
    capture, held, monkeypatch: pytest.MonkeyPatch, halfmove: int,
) -> None:
    """Review E's P2-1 on #1795: at the 50-move edge the searched root keeps
    the table's class but not the rule-50 class. A probe that returns between
    its wait limit and the search's bestmove is ADOPTED between chunks: the
    exact tablebase move is played, after an `outcome=adopted` line."""
    fen = _KRK_90.replace(" 90 ", f" {halfmove} ")
    want = _inline_answer(fen, held)
    engine, worker = _engine(move_overhead_ms=0)
    _fixed_limit(monkeypatch, worker, 20.0)
    _search_until_the_probe_returns(monkeypatch, worker)
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {fen}"))
        n0 = len(capture.text().splitlines())
        # No deadline and no node count it can reach: only the adoption ends
        # this go, so the probe returns between the give-up and the bestmove
        # by construction, not by a 600 ms race.
        engine.dispatch(parse_command("go nodes 100000000"))
        assert _wait_for(lambda: "outcome=timeout" in capture.text(), timeout=30.0)
        assert capture.bestmoves() == []
        held.release.set()
        assert capture.wait_bestmoves(1, timeout=30.0)
        thread = engine._search_thread
        if thread is not None:
            thread.join(30)
        lines = capture.text().splitlines()[n0:]
    finally:
        held.release.set()
        engine.close()
    adopted = [k for k, ln in enumerate(lines) if ln.startswith(_LINE + "outcome=adopted ")]
    best = [k for k, ln in enumerate(lines) if ln.startswith("bestmove ")]
    assert len(adopted) == 1, lines
    assert len(best) == 1, lines
    assert adopted[0] < best[0], lines
    assert lines[best[0]].split()[1] == want, (want, lines)


def _give_up_by_stop(engine: Engine, worker: SearchWorker, capture: _Out, held: _HeldC,
                     fen: str) -> _TbInflight:
    """A go at ``fen`` gives its held probe up and answers; the probe is
    still held, its record kept. Returns the record.

    The give-up is `stop` during an unlimited go's probe, not a clocked go's
    timeout: a `go movetime 200` on a starved CI runner reached the shortcut
    with its deadline already spent (`outcome=no_time`, the watchdog at
    204 ms of 200), so no probe started and no record was left. `stop` keeps
    the record by the same branch as a timeout (`_try_tb_shortcut`), and
    each step here waits on an event, so no clock decides whether the
    record exists. The timeout itself is pinned by the clocked tests above."""
    held.hold.set()
    engine.dispatch(parse_command(f"position fen {fen}"))
    before = len(capture.bestmoves())
    entered = len(held.entered)
    engine.dispatch(parse_command("go infinite"))
    assert _wait_for(lambda: len(held.entered) == entered + 1, timeout=30.0), held.entered  # in the held probe
    # The thread itself, taken before `stop`: a starved search that misses
    # stop's short join is parked (`_search_thread` cleared) and runs on; it
    # must have ENDED before the probe is released, or it adopts the answer
    # after the bestmove and keeps the worker busy for the next command.
    thread = engine._search_thread
    assert thread is not None
    engine.dispatch(parse_command("stop"))
    assert capture.wait_bestmoves(before + 1, timeout=30.0), capture.text()
    thread.join(60)
    assert not thread.is_alive()
    assert len(capture.bestmoves()) == before + 1, capture.text()
    record = worker._tb_inflight
    assert record is not None
    assert record.gave_up
    assert not record.returned.is_set()
    return record


def test_a_probe_returning_after_the_bestmove_is_not_adopted(capture, held, capsys, monkeypatch) -> None:
    """B-3, narrowed: an answer that lands after the bestmove is never used
    for that go -- it only writes its `late_return` line."""
    _late_lines_kept(monkeypatch, capsys)
    engine, worker = _engine(move_overhead_ms=0)
    try:
        n0 = len(capture.text().splitlines())
        record = _give_up_by_stop(engine, worker, capture, held, _KRK)
        held.release.set()
        # The helper writes `late_return` before it frees the reservation.
        assert _wait_for(lambda: not engine._tb_probe_pending(), timeout=30.0)
        lines = capture.text().splitlines()[n0:]
    finally:
        held.release.set()
        engine.close()
    assert not [ln for ln in lines if "outcome=adopted" in ln], lines
    assert len([ln for ln in lines if ln.startswith("bestmove ")]) == 1, lines
    assert record.returned.is_set()
    assert record.result is not None
    assert not record.taken
    # The go's own `stopped` line may also land here, `late=1`, if the
    # engine answered `stop` before the search thread printed it.
    err = [_fields(ln)["outcome"] for ln in capsys.readouterr().err.splitlines() if ln.startswith(_LINE)]
    assert [o for o in err if o != "stopped"] == ["late_return"], err


def test_stop_racing_an_adoption_gives_one_bestmove(capture, held, monkeypatch: pytest.MonkeyPatch) -> None:
    """`stop` arriving as the given-up probe returns: the adopted answer and
    the stopped search's go out through the same answer-once claim -- exactly
    one bestmove, every time."""
    engine, worker = _engine(move_overhead_ms=0)
    monkeypatch.setattr(worker, "fastest_min_chunk_ms", lambda: 1000.0)
    try:
        for rep in range(5):
            held.release.clear()
            held.hold.set()
            engine.dispatch(parse_command(f"position fen {_KRK}"))
            before = len(capture.bestmoves())
            engine.dispatch(parse_command("go movetime 600"))
            # The shortcut has run: given up (a fresh probe), or -- when the
            # previous rep's stop won before its answer was adopted -- reused.
            assert _wait_for(lambda n=rep: sum(capture.text().count(f"outcome={o} ")
                                               for o in ("timeout", "reused")) > n)
            held.release.set()
            engine.dispatch(parse_command("stop"))
            assert capture.wait_bestmoves(before + 1)
            thread = engine._search_thread
            if thread is not None:
                thread.join(5)
            time.sleep(0.05)
            assert len(capture.bestmoves()) == before + 1, capture.text()
            held.hold.clear()
            assert _wait_for(lambda: not engine._tb_probe_pending())
    finally:
        held.release.set()
        engine.close()


def test_ponderhit_keeps_the_same_roots_probe(capture, held, monkeypatch) -> None:
    """Review E's P2-2 on #1795: `ponderhit` gave up the ponder phase's probe
    (`stopped`) and the real phase then skipped behind it. Now the probe's
    answer is played whichever phase is running when it lands: the real
    phase waits for the SAME root's in-flight probe within its own limit
    (`outcome=reused`), or -- review E's run on a loaded CPU -- the ponder
    phase's search, still running just after `ponderhit`, adopts it
    (`outcome=adopted`). Either way: never `skipped_pending`, one bestmove,
    the exact tablebase move."""
    want = _inline_answer(_KRK, held, include_ponder=True)
    import chess_anti_engine.uci.search as search_module

    reuse_wait = threading.Event()
    real_wait = search_module._TbInflight.wait

    def noting_wait(self: Any, limit_s: float | None, stop: threading.Event) -> bool:
        reuse_wait.set()
        return real_wait(self, limit_s, stop)

    monkeypatch.setattr(search_module._TbInflight, "wait", noting_wait)
    engine, _ = _engine(move_overhead_ms=0)
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        n0 = len(capture.text().splitlines())
        # A long clock: the real phase's limit (half of what is left) and its
        # watchdog are minutes away. The probe is released once the real phase
        # waits for it (a seam on `_TbInflight.wait`, not a 30 ms timer that a
        # starved runner could fire before `ponderhit` was handled).
        engine.dispatch(parse_command("go ponder wtime 600000 btime 600000"))
        assert _wait_for(lambda: len(held.entered) == 1, timeout=30.0)
        engine.dispatch(parse_command("ponderhit"))
        assert reuse_wait.wait(30), capture.text()
        held.release.set()
        assert capture.wait_bestmoves(1, timeout=60.0)
        thread = engine._search_thread
        if thread is not None:
            thread.join(30)
        lines = capture.text().splitlines()[n0:]
    finally:
        held.release.set()
        engine.close()
    outcomes = [_fields(ln)["outcome"] for ln in lines if ln.startswith(_LINE)]
    assert "skipped_pending" not in outcomes, lines
    assert "reused" in outcomes or "adopted" in outcomes, lines
    if "reused" in outcomes:
        assert held.entered == [_KRK], held.entered  # one probe, not a second one
    assert len([ln for ln in lines if ln.startswith("bestmove ")]) == 1, lines
    assert next(ln for ln in lines if ln.startswith("bestmove ")).split()[1] == want, lines


def test_a_root_the_tables_cannot_answer_starts_no_helper(capture, held) -> None:
    """Review E's P3-1 (M1): a root the C entry would not be asked about (here
    four men on 3-man tables) starts no helper and takes no reservation."""
    engine, _ = _engine()
    try:
        engine.dispatch(parse_command("position fen 8/8/8/4k3/8/8/4P3/KR6 w - - 0 1"))
        # No watchdog: its fallback's table tier may reserve a probe of its own.
        _go_untimed(engine, capture, "go nodes 64")
        assert len(capture.bestmoves()) == 1
        assert held.entered == []
        assert engine._tb_gate.done is None
        assert not [ln for ln in capture.text().splitlines() if ln.startswith(_LINE)]
        assert not [t for t in threading.enumerate() if t.name == SHORTCUT_THREAD_NAME]
    finally:
        engine.close()


def test_no_time_left_starts_no_helper(held) -> None:
    """Review E's P3-1 (M2): with nothing left of the deadline the shortcut
    starts no helper (none to abandon, no reservation for the fallback tier to
    skip behind) and leaves the root to the search."""
    engine, worker = _engine()
    try:
        deadline = Deadline(5, now=time.monotonic() - 1.0)  # long expired
        short = worker._try_tb_shortcut(_as_position(chess.Board(_KRK)), deadline, None, include_ponder=False,
                                        stop_event=threading.Event())
        assert short is None
        assert held.entered == []
        assert engine._tb_gate.done is None
    finally:
        engine.close()


def test_an_adopted_answer_ends_the_search_at_the_next_chunk(
    capture, held, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adoption is checked BETWEEN chunks, not only at the end: a probe that
    returns early in a long go ends the search at once (the bestmove follows
    the release within a second, not at the 4 s deadline)."""
    engine, worker = _engine(move_overhead_ms=0)
    monkeypatch.setattr(worker, "fastest_min_chunk_ms", lambda: 100_000.0)  # limit = the floor, ~2 s
    # The search's own stop rules (a proven-won root ends a clocked go) could
    # end it first and leave the answer to the final check: the first stop
    # decision after the release waits for the helper and says "go on", so
    # only the between-chunk check can adopt -- and the final result is then
    # never built.
    real_stop = worker._should_stop_search
    waited = threading.Event()
    builds: list[int] = []
    real_build = worker._build_final_search_result

    def stop_after_the_helper(**kwargs: Any) -> Any:
        if held.release.is_set() and not waited.is_set():
            assert _wait_for(lambda: len(held.returned) == 1)
            time.sleep(0.02)
            waited.set()
            return None
        return real_stop(**kwargs)

    def counting_build(*args: Any, **kwargs: Any) -> Any:
        builds.append(1)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(worker, "_should_stop_search", stop_after_the_helper)
    monkeypatch.setattr(worker, "_build_final_search_result", counting_build)
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        engine.dispatch(parse_command("go movetime 4000"))
        assert _wait_for(lambda: "outcome=timeout" in capture.text(), timeout=30.0)
        held.release.set()
        assert capture.wait_bestmoves(1, timeout=30.0)
        text = capture.text()
        # Ordering, not milliseconds: the deadline-derived limit (~2 s of 4)
        # gave way, the answer was adopted between chunks -- the final result
        # was never built -- and the search, not the 4 s watchdog, answered.
        assert "outcome=adopted" in text
        assert builds == [], "adopted by the final check, not between chunks"
        assert "search stalled" not in text, text
        assert "bestmove_fallback_used" not in text, text
    finally:
        held.release.set()
        engine.close()


def test_an_answer_landing_after_the_last_chunk_is_adopted_before_the_result(
    capture, held, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last check runs just before the search's result goes out: a probe
    that returns while the final result is being built is still adopted."""
    engine, worker = _engine(move_overhead_ms=0)
    _fixed_limit(monkeypatch, worker, 20.0)  # with `go nodes`: no watchdog to answer first
    real_build = worker._build_final_search_result

    def build_then_release(*args: Any, **kwargs: Any) -> Any:
        result = real_build(*args, **kwargs)
        record = worker._tb_inflight
        assert record is not None
        held.release.set()
        assert record.returned.wait(30)  # its record is filled before this is set
        return result

    monkeypatch.setattr(worker, "_build_final_search_result", build_then_release)
    want = None
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        _go_untimed(engine, capture, "go nodes 64")
        want_line = [ln for ln in capture.text().splitlines() if ln.startswith(_LINE + "outcome=adopted ")]
        assert len(want_line) == 1, capture.text()
        want = want_line[0].split("move=")[1]
        assert capture.wait_bestmoves(1, timeout=30.0), capture.text()
        assert capture.bestmoves()[-1] == want
    finally:
        held.release.set()
        engine.close()


def test_another_roots_probe_is_never_adopted(capture, held, monkeypatch: pytest.MonkeyPatch) -> None:
    """The record answers only its own root: a KRvK probe given up by one go,
    whose answer is in its record when the NEXT go (KQvK) searches, is not
    adopted there."""
    engine, worker = _engine(move_overhead_ms=0)
    monkeypatch.setattr(worker, "fastest_min_chunk_ms", lambda: 1000.0)
    try:
        record = _give_up_by_stop(engine, worker, capture, held, _KRK)  # held past the bestmove
        engine.dispatch(parse_command(f"position fen {_KQK}"))
        # Without its own shortcut call the next go cannot replace the record:
        # only adoption's key check keeps the KRvK answer out.
        monkeypatch.setattr(worker, "_tb_root", None)
        held.release.set()  # the KRvK answer is in its record before the next go starts
        assert record.returned.wait(30)
        assert record.result is not None
        assert _wait_for(lambda: not engine._tb_probe_pending(), timeout=30.0)
        n0 = len(capture.text().splitlines())
        engine.dispatch(parse_command("go movetime 600"))
        assert capture.wait_bestmoves(2)
        thread = engine._search_thread
        if thread is not None:
            thread.join(5)
        lines = capture.text().splitlines()[n0:]
    finally:
        held.release.set()
        engine.close()
    assert not [ln for ln in lines if "outcome=adopted" in ln], lines
    assert worker._tb_inflight is record
    assert not record.taken
    best = next(ln for ln in lines if ln.startswith("bestmove ")).split()[1]
    assert chess.Move.from_uci(best) in chess.Board(_KQK).legal_moves


_KRK_95 = "8/8/8/4k3/8/8/8/KR6 w - - 95 1"  # review E's P2-A repro root


def _leave_an_answer_behind(engine: Engine, worker: SearchWorker, capture: _Out, held: _HeldC,
                            fen: str) -> None:
    """A go at ``fen`` gives its probe up; the probe returns AFTER the
    bestmove, leaving an unused answer in the worker's record."""
    record = _give_up_by_stop(engine, worker, capture, held, fen)
    held.release.set()
    assert record.returned.wait(30)
    # The helper frees the engine's probe reservation just after it fills
    # the record; a go before that would skip behind it (`skipped_pending`).
    assert _wait_for(lambda: not engine._tb_probe_pending(), timeout=30.0)
    assert worker._tb_inflight is record  # the answer is there, unused
    assert record.result is not None
    assert not record.taken
    held.hold.clear()


def _go_untimed(engine: Engine, capture: _Out, line: str) -> None:
    """A go with no deadline (`go nodes`): the root shortcut waits for its
    probe however slow the runner (`_tb_shortcut_limit_ms` is None), so a
    starved runner cannot turn `answered` into `no_time` / `timeout`."""
    before = len(capture.bestmoves())
    _go(engine, line)
    assert capture.wait_bestmoves(before + 1, timeout=30.0), capture.text()


def _score_and_outcomes(capture: _Out, n0: int) -> tuple[list[str], list[str], str | None]:
    lines = capture.text().splitlines()[n0:]
    outcomes = [_fields(ln)["outcome"] for ln in lines if ln.startswith(_LINE)]
    best = next(ln for ln in lines if ln.startswith("bestmove ")).split()[1]
    scored = [ln for ln in lines if ln.startswith("info ") and " score " in ln
              and ln.split(" pv ")[-1].split()[0] == best]
    return lines, outcomes, " ".join(scored[-1].split(" score ")[1].split()[:2]) if scored else None


@pytest.mark.parametrize("change", ["rule50_off", "same_path_again", "ucinewgame"])
def test_a_table_or_game_change_drops_the_kept_answer(capture, held, monkeypatch, change) -> None:
    """Review E's P2-A (Codex 4809565337): an answer kept from before a
    `Syzygy50MoveRule` change, a `SyzygyPath` reload or `ucinewgame` was
    reused at the same root -- under the rule switched off, `score cp 0`
    where a fresh probe says `cp 41890`. Now every one of them drops it: the
    same root is probed afresh."""
    engine, worker = _engine(move_overhead_ms=0)
    monkeypatch.setattr(worker, "fastest_min_chunk_ms", lambda: 1000.0)
    try:
        _leave_an_answer_behind(engine, worker, capture, held, _KRK_95)
        if change == "rule50_off":
            engine.dispatch(parse_command("setoption name Syzygy50MoveRule value false"))
        elif change == "same_path_again":
            engine.dispatch(CmdSetOption(name="SyzygyPath", value=str(FIXTURE)))
        else:
            engine.dispatch(parse_command("ucinewgame"))
        assert worker._tb_inflight is None
        engine.dispatch(parse_command(f"position fen {_KRK_95}"))
        n0 = len(capture.text().splitlines())
        _go_untimed(engine, capture, "go nodes 64")
        lines, outcomes, score = _score_and_outcomes(capture, n0)
    finally:
        held.release.set()
        engine.close()
    assert "reused" not in outcomes, lines
    assert "adopted" not in outcomes, lines
    assert outcomes[0] == "answered", lines
    assert len(held.entered) == 2, held.entered  # probed afresh
    if change == "rule50_off":
        assert score == "cp 41890", lines  # a win once the rule is off, not the old rule's draw


def test_a_cleared_syzygy_path_neither_reuses_nor_adopts(capture, held, monkeypatch) -> None:
    """Review E's P2-A, the cleared path (Codex's second point): with
    `SyzygyPath` empty the shortcut returns before its key filter, so only
    dropping the record keeps the search loop from adopting the old answer."""
    engine, worker = _engine(move_overhead_ms=0)
    monkeypatch.setattr(worker, "fastest_min_chunk_ms", lambda: 1000.0)
    try:
        _leave_an_answer_behind(engine, worker, capture, held, _KRK_95)
        kept = worker._tb_inflight
        assert kept is not None
        engine.dispatch(CmdSetOption(name="SyzygyPath", value=""))
        assert worker._tb_inflight is None
        engine.dispatch(parse_command(f"position fen {_KRK_95}"))
        n0 = len(capture.text().splitlines())
        _go_untimed(engine, capture, "go nodes 64")
        lines = capture.text().splitlines()[n0:]
    finally:
        held.release.set()
        engine.close()
    assert not [ln for ln in lines if ln.startswith(_LINE)], lines
    assert len(held.entered) == 1, held.entered
    # With the path cleared there is no notice to print an `outcome=adopted`
    # line through, so adoption is read off the kept record itself.
    assert not kept.taken, lines


def test_a_record_from_an_older_epoch_is_never_used(capture, held, monkeypatch) -> None:
    """The epoch in the key is the second line: a record left by a search
    that was still running when the tables or the game changed (so the drop
    could not catch it) carries the old epoch and is neither reused nor
    adopted."""
    engine, worker = _engine(move_overhead_ms=0)
    monkeypatch.setattr(worker, "fastest_min_chunk_ms", lambda: 1000.0)
    try:
        _leave_an_answer_behind(engine, worker, capture, held, _KRK_95)
        worker._tb_epoch += 1  # the bump without the drop: the record stays
        assert worker._tb_inflight is not None
        engine.dispatch(parse_command(f"position fen {_KRK_95}"))
        n0 = len(capture.text().splitlines())
        _go_untimed(engine, capture, "go nodes 64")
        lines, outcomes, _score = _score_and_outcomes(capture, n0)
    finally:
        held.release.set()
        engine.close()
    assert outcomes[0] == "answered", lines
    assert "reused" not in outcomes, lines
    assert "adopted" not in outcomes, lines


def test_another_roots_returned_answer_is_not_reused(capture, held, monkeypatch) -> None:
    """Review E's P3 (N3): an unused answer at root A has returned; a go at
    root B must probe B, never print `reused`."""
    engine, worker = _engine(move_overhead_ms=0)
    monkeypatch.setattr(worker, "fastest_min_chunk_ms", lambda: 1000.0)
    try:
        _leave_an_answer_behind(engine, worker, capture, held, _KRK)
        engine.dispatch(parse_command(f"position fen {_KQK}"))
        n0 = len(capture.text().splitlines())
        _go_untimed(engine, capture, "go nodes 64")
        lines, outcomes, _score = _score_and_outcomes(capture, n0)
    finally:
        held.release.set()
        engine.close()
    assert outcomes[0] == "answered", lines
    assert held.entered == [_KRK, _KQK], held.entered
    best = next(ln for ln in lines if ln.startswith("bestmove ")).split()[1]
    assert chess.Move.from_uci(best) in chess.Board(_KQK).legal_moves


def test_the_reuse_wait_is_bounded_by_this_gos_limit(capture, held, monkeypatch) -> None:
    """Review E's P2-B (N2): after `ponderhit` the real phase waits for the
    ponder phase's in-flight probe only within ITS OWN limit -- with the probe
    held throughout, that wait gives way (`outcome=timeout`) and the search
    goes on. The real phase's limit is fixed (`_fixed_limit`; the ponder
    phase keeps none) and its clock is minutes long: unbounded, the wait
    would end only at the probe's release, so the order of the two events
    is the whole proof."""
    engine, worker = _engine(move_overhead_ms=0)
    _fixed_limit(monkeypatch, worker, 20.0, clocked_only=True)
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        n0 = len(capture.text().splitlines())
        engine.dispatch(parse_command("go ponder wtime 600000 btime 600000"))
        assert _wait_for(lambda: len(held.entered) == 1, timeout=30.0)
        engine.dispatch(parse_command("ponderhit"))
        assert _wait_for(lambda: "outcome=timeout" in capture.text(), timeout=30.0), capture.text()
        assert held.returned == []  # the wait gave way while the probe was still held
        engine.dispatch(parse_command("stop"))  # the search may already have answered (a proven win)
        assert capture.wait_bestmoves(1, timeout=30.0)
        lines = capture.text().splitlines()[n0:]
    finally:
        held.release.set()
        engine.close()
    outcomes = [_fields(ln)["outcome"] for ln in lines if ln.startswith(_LINE)]
    assert "timeout" in outcomes, lines
    assert held.entered == [_KRK], held.entered


def test_the_reuse_wait_past_its_limit_is_a_timeout_whatever_stop_says(capture, held, monkeypatch) -> None:
    """As at the gate: the real phase's wait for the ponder phase's probe ends
    at its limit, and the phase's deadline timer sets `stop` before the thread
    goes on. The line says `timeout`."""
    real_wait = _TbInflight.wait

    def late_wait(self: Any, limit_s: float | None, stop: threading.Event) -> bool:
        answered = real_wait(self, limit_s, stop)
        assert not stop.is_set()  # the limit ended it
        stop.set()
        return answered

    monkeypatch.setattr(_TbInflight, "wait", late_wait)
    engine, worker = _engine(move_overhead_ms=0)
    _fixed_limit(monkeypatch, worker, 20.0, clocked_only=True)
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        n0 = len(capture.text().splitlines())
        engine.dispatch(parse_command("go ponder wtime 600000 btime 600000"))
        assert _wait_for(lambda: len(held.entered) == 1, timeout=30.0)
        engine.dispatch(parse_command("ponderhit"))
        assert capture.wait_bestmoves(1, timeout=30.0)
        lines = capture.text().splitlines()[n0:]
        assert held.returned == []
    finally:
        held.release.set()
        engine.close()
    outcomes = [_fields(ln)["outcome"] for ln in lines if ln.startswith(_LINE)]
    assert outcomes[-1] == "timeout", lines


def test_stop_ends_the_reuse_wait(capture, held, monkeypatch) -> None:
    """Review E's P2-B: `stop` during the real phase's wait for the ponder
    phase's probe ends it at once (`outcome=stopped`).

    Ordering, not milliseconds: the wait is entered (a seam on
    `_TbInflight.wait`, not a 0.3 s sleep), `stop` is sent, and the search
    thread itself answers and ends while the probe is still held -- held, it
    would return only at its release (60 s); the wait's own limit is an hour.
    `stop` joins the search for up
    to 30 s here instead of 1 s: a starved search thread that missed the
    1 s join was parked and answered from a fallback, which says nothing
    about whether the wait ended."""
    import chess_anti_engine.uci.search as search_module

    entered_wait = threading.Event()
    real_wait = search_module._TbInflight.wait

    def noting_wait(self: Any, limit_s: float | None, stop: threading.Event) -> bool:
        entered_wait.set()
        return real_wait(self, limit_s, stop)

    monkeypatch.setattr(search_module._TbInflight, "wait", noting_wait)
    monkeypatch.setattr(engine_module, "_GO_WAIT_NO_CLOCK_S", 30.0)
    engine, worker = _engine(move_overhead_ms=0)
    # An hour-long reuse wait: only `stop` (or the probe's release, 60 s) can
    # end it within the joins below -- not the real phase's own limit.
    _fixed_limit(monkeypatch, worker, 3_600_000.0, clocked_only=True)
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_KRK}"))
        n0 = len(capture.text().splitlines())
        engine.dispatch(parse_command("go ponder wtime 600000 btime 600000"))
        assert _wait_for(lambda: len(held.entered) == 1, timeout=30.0)
        engine.dispatch(parse_command("ponderhit"))
        assert entered_wait.wait(30)  # the real phase is inside the reuse wait (limit: minutes)
        assert not capture.bestmoves()
        thread = engine._search_thread
        assert thread is not None
        engine.dispatch(parse_command("stop"))
        assert capture.wait_bestmoves(1, timeout=30.0)
        thread.join(30)
        search_done = not thread.is_alive()
        still_held = held.returned == []
        lines = capture.text().splitlines()[n0:]
    finally:
        held.release.set()
        engine.close()
    assert search_done, lines
    assert still_held, held.returned
    assert not [ln for ln in lines if "watchdog" in ln or "bestmove_fallback_used" in ln], lines
    outcomes = [_fields(ln)["outcome"] for ln in lines if ln.startswith(_LINE)]
    assert outcomes[-1] == "stopped", lines


@pytest.mark.parametrize("consumer", ["leaf_probe", "root_shortcut"])
def test_each_table_consumer_change_drops_the_kept_answer_on_its_own(capture, held, monkeypatch,
                                                                      consumer) -> None:
    """The engine replaces both consumers together, but each drop stands on
    its own: `set_tb_probe` alone is what a stale C table set triggers
    (`_drop_stale_tb_probe`), `set_tb_root` alone what a dropped shortcut
    does."""
    engine, worker = _engine(move_overhead_ms=0)
    monkeypatch.setattr(worker, "fastest_min_chunk_ms", lambda: 1000.0)
    try:
        _leave_an_answer_behind(engine, worker, capture, held, _KRK_95)
        epoch = worker._tb_epoch
        if consumer == "leaf_probe":
            worker.set_tb_probe(worker._tb_probe)
        else:
            worker.set_tb_root(worker._tb_root, notice=worker._tb_root_notice)
        assert worker._tb_inflight is None
        assert worker._tb_epoch == epoch + 1
    finally:
        held.release.set()
        engine.close()


# -- the give-up screen (#1795's acceptance cell, R1) --------------------------------
#
# The cell's C1 root `4kB2/8/2K1P3/8/2Bb4/8/8/8 w - - 2 78` lost its win three
# times out of three: the cold probe ran 44-52 ms from its start, the watchdog
# answered at 42 ms of `go movetime 50` from the root policy, and its top move
# (e6e7) draws. Here the probe is held, as the cold read sat in C, and the root
# policy's top moves hang the rook.

_HANG = "8/8/8/8/3k4/8/8/K1R5 w - - 0 1"    # white wins; Rc3 / Rc4 / Rc5 hang the rook
_HANGS = {"c1c3", "c1c4", "c1c5"}


def _rook_hanging_policy(board: chess.Board) -> Any:
    """A `_root_policy_move` stand-in whose prior ranks the rook-hanging
    moves first (the tiny net's prior is arbitrary); like it, it reads the
    root's `Position` and answers an action id (#1831 slice 7)."""
    prefer = ["c1c3", "c1c4", "c1c5"] + [m.uci() for m in board.legal_moves]

    def policy(b: Position, allowed: set[int] | None) -> int | None:
        legal = b.legal_moves()
        for uci in prefer:
            if uci in legal and (allowed is None or b.parse_uci(uci) in allowed):
                return b.parse_uci(uci)
        return None

    return policy


def _stopped() -> threading.Event:
    """A stop that is already set: with `Deadline(None)` the shortcut starts
    its (held) probe and gives it up as `stopped` at the gate's first poll
    (`TbProbeGate.run_bounded`), the same give-up as a timeout, with no
    clock in it. A `Deadline(20)` give-up could reach the shortcut with
    nothing left on a starved runner (`no_time`): no probe started, and
    nothing was pending behind which to skip."""
    stop = threading.Event()
    stop.set()
    return stop


def _give_up(worker: SearchWorker, fen: str, *, wait: bool = True) -> Any:
    short = worker._try_tb_shortcut(_as_position(chess.Board(fen)), Deadline(None), None, include_ponder=False,
                                    stop_event=_stopped())
    assert short is None  # the held probe was given up on
    screen = worker._tb_screen
    assert screen is not None
    if wait:
        assert screen.done.wait(5)
    return screen


def test_the_give_up_screen_keeps_the_root_policy_off_a_drawing_move(held, monkeypatch) -> None:
    """The watchdog's root-policy answer, while the root probe is still held,
    never plays a move the screen shows dropping the win, and plays one it
    shows keeping it -- without waiting for the probe (R3)."""
    engine, worker = _engine()
    try:
        held.hold.set()
        screen = _give_up(worker, _HANG)
        assert held.returned == []  # the root probe is still in C
        assert screen.root_status == 1
        assert screen.refuted >= _HANGS
        monkeypatch.setattr(worker, "_root_policy_move", _rook_hanging_policy(chess.Board(_HANG)))
        started = time.monotonic()
        move = worker.root_policy_bestmove(chess.Board(_HANG))
        assert time.monotonic() - started < 0.5
    finally:
        held.release.set()
        engine.close()
    assert move is not None
    assert move not in _HANGS
    assert _child_wdl(_HANG, move) == -2, move


def _expected_classes(fen: str) -> tuple[set[str], set[str]]:
    """(keeping, refuted) children by python-chess's own probe on the fixture,
    on the leaf's rule-50 boundary."""
    from chess_anti_engine.tablebase import rule50_leaf_status

    board = chess.Board(fen)
    with chess.syzygy.open_tablebase(str(FIXTURE)) as tb:
        def status(b: chess.Board) -> int | None:
            if b.is_checkmate():
                return -1
            if b.is_stalemate() or b.is_insufficient_material():
                return 2
            return rule50_leaf_status(tb.probe_wdl(b), b.halfmove_clock, lambda: tb.probe_dtz(b))

        root = status(board)
        keeping, refuted = set(), set()
        if root not in (1, 2):
            return keeping, refuted  # a lost or unknown root is not screened
        for move in board.legal_moves:
            child = board.copy()
            child.push(move)
            st = status(child)
            if st is None:
                continue
            keep = st == -1 if root == 1 else st != 1
            (keeping if keep else refuted).add(move.uci())
    return keeping, refuted


@pytest.mark.parametrize("fen", [_HANG, _KRK, _KQK, "4k3/8/4K3/4P3/8/8/8/8 b - - 0 1",
                                 "8/8/8/3k4/8/8/3P4/3K4 b - - 0 1",
                                 "8/8/8/4k3/8/8/3K4/3R4 w - - 90 60",  # a rule-50 draw: DTZ decides
                                 "8/8/8/8/8/8/P2k4/K7 w - - 97 80"])  # a win only by a pawn push
def test_the_screen_classifies_every_child_as_python_chess_does(held, fen: str) -> None:
    engine, worker = _engine()
    try:
        held.hold.set()
        screen = _give_up(worker, fen)
    finally:
        held.release.set()
        engine.close()
    keeping, refuted = _expected_classes(fen)
    assert set(screen.keeping) == keeping
    assert screen.refuted == refuted


def test_a_tree_answer_the_screen_refutes_gives_way(capture, held, monkeypatch) -> None:
    """The unsearched tiers skip a tree move the screen shows dropping the
    class; the root policy, restricted, answers instead."""
    engine, worker = _engine()
    board = chess.Board(_HANG)
    try:
        held.hold.set()
        _give_up(worker, _HANG)
        monkeypatch.setattr(worker, "tree_root_bestmove", lambda *_a, **_k: "c1c3")
        monkeypatch.setattr(worker, "_root_policy_move", _rook_hanging_policy(board))
        move, source = engine._unsearched_move(_as_position(board), (), tb_timeout_s=0.0, live_tree=True, fresh_eval=None)
        lines = capture.text().splitlines()
    finally:
        held.release.set()
        engine.close()
    assert source == "root_policy", (move, source)
    assert move not in _HANGS
    assert _child_wdl(_HANG, move) == -2
    notes = [ln for ln in lines if ln.startswith("info string debug: tb_screen ")]
    assert notes, lines
    assert "root=1" in notes[-1]
    assert f"move={move}" in notes[-1]


def test_the_screen_is_dropped_with_the_tables_and_for_another_root(held) -> None:
    engine, worker = _engine()
    try:
        held.hold.set()
        first = _give_up(worker, _HANG)
        worker.drop_tb_answers()
        assert worker._tb_screen is None
        assert first._cancel.is_set()
        assert not worker.tb_screen_refutes(chess.Board(_HANG), "c1c3")
        first = _give_up(worker, _HANG)
        second = _give_up(worker, _KQK)
        assert second is not first
        assert first._cancel.is_set()  # another root: its helper is told to end
        assert worker._tb_screen is second
        assert not worker.tb_screen_refutes(chess.Board(_HANG), "c1c3")
    finally:
        held.release.set()
        engine.close()


def _watchdog_waits_for(monkeypatch: pytest.MonkeyPatch, engine: Engine, ready: threading.Event) -> None:
    """The deadline watchdog answers only once ``ready`` is set (the hung
    search has seen the screen finish). On a starved runner the 300 ms
    watchdog could otherwise answer before the screen had refuted anything,
    and the test would read the tiers without the screen."""
    real_fire = engine._watchdog_fire

    def fire_when_ready(entry: Any, reason: str = "stalled") -> None:
        assert ready.wait(30)
        real_fire(entry, reason)

    monkeypatch.setattr(engine, "_watchdog_fire", fire_when_ready)


def test_the_screen_answers_through_the_real_go_with_history(capture, held, monkeypatch) -> None:
    """End to end: `position ... moves`, a go whose probe is held and whose
    search hangs after the root eval; the deadline watchdog's root-policy
    answer is the screen's keeping move. The search's root and the watchdog's
    board must be the same root with history (`tb_screen.screen_key`)."""
    engine, worker = _engine(move_overhead_ms=0)
    board = chess.Board("8/8/8/8/4k3/8/8/K1R5 b - - 0 1")
    hang = threading.Event()
    ready = threading.Event()
    real_ensure = worker._ensure_root_eval_cached
    _watchdog_waits_for(monkeypatch, engine, ready)

    def ensure_then_hang(b: Position, tb_probe: Any) -> None:
        real_ensure(b, tb_probe)
        screen = worker._tb_screen
        assert screen is not None
        assert screen.done.wait(30)  # deterministic: the screen has finished
        ready.set()
        hang.wait(60)

    monkeypatch.setattr(worker, "_ensure_root_eval_cached", ensure_then_hang)
    board.push_uci("e4d4")
    monkeypatch.setattr(worker, "_root_policy_move", _rook_hanging_policy(board))
    try:
        held.hold.set()
        engine.dispatch(parse_command("position fen 8/8/8/8/4k3/8/8/K1R5 b - - 0 1 moves e4d4"))
        n0 = len(capture.text().splitlines())
        engine.dispatch(parse_command("go movetime 300"))
        assert _wait_for(lambda: len(capture.bestmoves()) == 1, 30)
        lines = capture.text().splitlines()[n0:]
    finally:
        hang.set()
        held.release.set()
        engine.close()
    best = [ln for ln in lines if ln.startswith("bestmove ")][-1].split()[1]
    assert [ln for ln in lines if "source=root_policy" in ln], lines
    assert best not in _HANGS, lines
    assert _child_wdl(board.fen(), best) == -2, (best, lines)
    assert [ln for ln in lines if ln.startswith("info string debug: tb_screen root=1 ")], lines


def test_a_screen_look_up_never_queues_behind_a_root_probe_in_c(monkeypatch: pytest.MonkeyPatch) -> None:
    """The screen completes while the native probe holds the root mutex.

    The C timer measures a contiguous interval inside the mutex, including
    the injected pause. For a call bracketed by [before, after] with measured
    duration d, the lock must be held throughout [after - d, before + d].
    The Python reservation alone extends past the native unlock.
    """
    engine, worker = _engine()
    entered = threading.Event()
    real_probe = real_tb_ext.probe_root_fen
    start_screen = worker._start_tb_screen
    times: dict[str, int] = {}

    def timed_probe(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        times["before"] = time.monotonic_ns()
        result = real_probe(*args, **kwargs)
        times["after"] = time.monotonic_ns()
        times["held"] = real_tb_ext.last_root_probe_stats()[1]  # thread-local
        return result

    def during_pause(*args: Any, **kwargs: Any) -> None:
        assert entered.wait(30)
        # Aim inside the 10 s pause, allowing for scheduling around C entry
        # and return. The measured bounds below check that we got there.
        time.sleep(2)
        times["screen_start"] = time.monotonic_ns()
        start_screen(*args, **kwargs)

    monkeypatch.setattr(real_tb_ext, "probe_root_fen", timed_probe)
    monkeypatch.setattr(worker, "_start_tb_screen", during_pause)
    try:
        real_tb_ext._pause_next_root_probe(10_000_000)
        screen = _give_up(worker, _HANG, wait=False)
        assert screen.done.wait(30)
        screen_end = time.monotonic_ns()
        assert screen.root_status == 1
        assert screen.refuted >= _HANGS
        assert _wait_for(lambda: not engine._tb_probe_pending(), 30)
        duration = times["held"]
        assert duration >= 10_000_000_000, times
        assert times["after"] - duration < times["screen_start"], times
        assert screen_end < times["before"] + duration, (times, screen_end)
    finally:
        real_tb_ext._pause_next_root_probe(0)
        engine.close()


def _blocking_status(monkeypatch: pytest.MonkeyPatch, child_fen: str) -> tuple[threading.Event, threading.Event]:
    """Make every screen's look-up of ``child_fen`` stop AFTER its class is
    known and BEFORE it is published, until released."""
    from chess_anti_engine.uci import tb_screen

    reached, release = threading.Event(), threading.Event()
    real_status = tb_screen.TbScreen._status

    def status(self: Any, board: Position) -> int | None:
        result = real_status(self, board)
        if board.fen() == child_fen:
            reached.set()
            release.wait(10)
        return result

    monkeypatch.setattr(tb_screen.TbScreen, "_status", status)
    return reached, release


def _child_fen(fen: str, uci: str) -> str:
    board = chess.Board(fen)
    board.push_uci(uci)
    return board.fen()


def test_a_cancel_between_a_look_up_and_its_publication_publishes_nothing(held, monkeypatch) -> None:
    """Coordinator (2): another root's shortcut cancels the screen while a
    child's class is known but not yet published; the screen then adds
    nothing, and the new root's readers never see the old root's classes."""
    engine, worker = _engine()
    reached, release = _blocking_status(monkeypatch, _child_fen(_HANG, "c1c3"))
    try:
        held.hold.set()
        first = _give_up(worker, _HANG, wait=False)
        assert reached.wait(5)
        before = (list(first.keeping), set(first.refuted))
        second = _give_up(worker, _KQK, wait=False)  # another root's shortcut
        assert first._cancel.is_set()
        release.set()
        assert first.done.wait(5)
        assert second.done.wait(5)
        assert (list(first.keeping), set(first.refuted)) == before
        assert "c1c3" not in first.refuted
        assert worker._tb_screen is second
        assert not worker.tb_screen_refutes(chess.Board(_HANG), "c1c3")
        assert worker.tb_screen_note(chess.Board(_HANG)) is None
    finally:
        release.set()
        held.release.set()
        engine.close()


@pytest.mark.parametrize("clear", ["ucinewgame", "rule50_off", "same_path_again"])
@pytest.mark.usefixtures("capture")
def test_clearing_mid_look_up_neither_waits_nor_deadlocks(held, monkeypatch, clear) -> None:
    """Coordinator (1): `ucinewgame`, `Syzygy50MoveRule` and a `SyzygyPath`
    reload while the screen sits inside a look-up return at once; the screen
    then ends and publishes nothing for the old tables or rule."""
    engine, worker = _engine()
    reached, release = _blocking_status(monkeypatch, _child_fen(_HANG, "c1c3"))
    command = {
        "ucinewgame": "ucinewgame",
        "rule50_off": "setoption name Syzygy50MoveRule value false",
        "same_path_again": f"setoption name SyzygyPath value {FIXTURE}",
    }[clear]
    try:
        held.hold.set()
        screen = _give_up(worker, _HANG, wait=False)
        assert reached.wait(5)
        before = (list(screen.keeping), set(screen.refuted))
        box: dict[str, float] = {}

        def dispatch() -> None:
            t0 = time.monotonic()
            engine.dispatch(parse_command(command))
            box["s"] = time.monotonic() - t0

        thread = threading.Thread(target=dispatch, daemon=True)
        thread.start()
        thread.join(5)
        assert not thread.is_alive(), "the clear waited on the screen"
        assert box["s"] < 2.0, box
        assert worker._tb_screen is None
        release.set()
        assert screen.done.wait(5)
        assert (list(screen.keeping), set(screen.refuted)) == before
    finally:
        release.set()
        held.release.set()
        engine.close()


@pytest.mark.usefixtures("capture")
def test_a_reload_while_the_root_probe_and_the_screen_are_in_c_ends_both() -> None:
    """Coordinator (1), with the real C locks: a root probe paused in C holds
    the table lock, the screen reads beside it, and a `SyzygyPath` reload
    (the exclusive lock) waits for the probe -- never for the screen -- after
    which everything has ended and the old screen is gone."""
    engine, worker = _engine()
    try:
        real_tb_ext._pause_next_root_probe(500_000)
        screen = _give_up(worker, _HANG, wait=False)
        box: dict[str, float] = {}

        def reload() -> None:
            t0 = time.monotonic()
            engine.dispatch(parse_command(f"setoption name SyzygyPath value {FIXTURE}"))
            box["s"] = time.monotonic() - t0

        thread = threading.Thread(target=reload, daemon=True)
        thread.start()
        thread.join(5)
        assert not thread.is_alive()
        assert screen.done.wait(5)
        assert _wait_for(lambda: not engine._tb_probe_pending(), 5)
        assert worker._tb_screen is None
        assert box["s"] < 3.0, box
    finally:
        real_tb_ext._pause_next_root_probe(0)
        engine.close()


def test_a_win_kept_only_by_a_zeroing_move_burns_no_clock(held) -> None:
    """Coordinator (3), clock 97: Ka1-b2 keeps the WDL win (black still lost,
    DTZ -12) but at clock 98 it is a 50-move draw (12 + 98 >= 101): refuted.
    a2-a4 zeroes the clock: kept. a2-a3 and Ka1-b1 draw by WDL: refuted."""
    fen = "8/8/8/8/8/8/P2k4/K7 w - - 97 80"
    engine, worker = _engine()
    try:
        held.hold.set()
        screen = _give_up(worker, fen)
    finally:
        held.release.set()
        engine.close()
    assert screen.root_status == 1
    assert screen.keeping == ["a2a4"]
    assert screen.refuted == {"a1b2", "a1b1", "a2a3"}


def test_without_the_50_move_rule_the_clock_burning_move_keeps_the_win(held) -> None:
    fen = "8/8/8/8/8/8/P2k4/K7 w - - 97 80"
    engine, worker = _engine()
    try:
        engine.dispatch(parse_command("setoption name Syzygy50MoveRule value false"))
        held.hold.set()
        screen = _give_up(worker, fen)
    finally:
        held.release.set()
        engine.close()
    assert screen.root_status == 1
    assert set(screen.keeping) == {"a2a4", "a1b2"}
    assert screen.refuted == {"a1b1", "a2a3"}


@pytest.mark.parametrize("rule50", [True, False])
def test_a_cursed_win_and_a_blessed_loss_follow_the_50_move_rule(held, monkeypatch, rule50) -> None:
    """Coordinator (3): Fathom's +1 / -1 (a win or loss past the 50-move
    rule) are draws under `Syzygy50MoveRule`, decisive without it. The 3-man
    fixture has none, so the C answer is replaced for one root and one child
    (the production tables are never read by tests)."""
    blessed_child = _child_fen(_HANG, "a1b2")
    real_probe = real_tb_ext.probe_wdl_fen

    def probe_wdl_fen(fen: str, *args: Any) -> Any:
        if fen == _KRK:
            return 1  # a cursed win
        if fen == blessed_child:
            return -1  # a blessed loss for black
        return real_probe(fen, *args)

    monkeypatch.setattr(held, "probe_wdl_fen", probe_wdl_fen, raising=False)
    engine, worker = _engine()
    try:
        if not rule50:
            engine.dispatch(parse_command("setoption name Syzygy50MoveRule value false"))
        held.hold.set()
        cursed = _give_up(worker, _KRK)
        hang = _give_up(worker, _HANG)
    finally:
        held.release.set()
        engine.close()
    if rule50:
        assert cursed.root_status == 2  # a draw: nothing a drawn root can drop to a draw
        assert cursed.keeping  # every move that does not let white lose
        assert "a1b2" in hang.refuted  # a draw for a won root
    else:
        assert cursed.root_status == 1
        assert "a1b2" in hang.keeping


@pytest.mark.usefixtures("capture")
def test_a_screen_that_has_shown_nothing_changes_no_answer_and_adds_no_wait(held, monkeypatch) -> None:
    """Coordinator (4): while the screen sits in its first look-up the
    unsearched answers are exactly today's -- the same move and source -- and
    take no longer: nothing waits on the screen."""
    engine, worker = _engine()
    board = chess.Board(_HANG)
    from chess_anti_engine.uci import tb_screen

    reached, release = threading.Event(), threading.Event()
    real_status = tb_screen.TbScreen._status

    def status(self: Any, b: Position) -> int | None:
        reached.set()
        release.wait(10)
        return real_status(self, b)

    try:
        monkeypatch.setattr(worker, "_root_policy_move", _rook_hanging_policy(board))
        worker._ensure_root_eval_cached(_as_position(board), None)
        base_policy = worker.root_policy_bestmove(board)
        base = engine._unsearched_move(_as_position(board), (), tb_timeout_s=0.0, live_tree=True, fresh_eval=None)
        monkeypatch.setattr(tb_screen.TbScreen, "_status", status)
        held.hold.set()
        screen = _give_up(worker, _HANG, wait=False)
        assert reached.wait(5)
        assert worker._tb_screen is screen
        t0 = time.monotonic()
        policy = worker.root_policy_bestmove(board)
        got = engine._unsearched_move(_as_position(board), (), tb_timeout_s=0.0, live_tree=True, fresh_eval=None)
        took = time.monotonic() - t0
        assert not screen.done.is_set()
    finally:
        release.set()
        held.release.set()
        engine.close()
    assert base_policy in _HANGS  # today's answer: the policy's top move
    assert (policy, got) == (base_policy, base)
    assert took < 0.25, took


def test_restrict_keeps_the_unknown_moves_while_only_refutations_are_known() -> None:
    """A screen part-way through, with refutations and no keeping move yet:
    the unknown moves stay allowed (today's answer among them); all refuted:
    nothing is withheld; another root: nothing applies."""
    from chess_anti_engine.uci.tb_screen import TbScreen

    board = _as_position(chess.Board(_HANG))
    legal = board.legal_moves()
    screen = TbScreen(board, SimpleNamespace())  # pyright: ignore[reportArgumentType]  # never started
    screen.refuted = set(_HANGS)
    assert screen.restrict(board, legal) == ([m for m in legal if m not in _HANGS], "unrefuted")
    screen.refuted = set(legal)
    assert screen.restrict(board, legal) == (legal, "none")
    screen.keeping = ["c1c8"]
    assert screen.restrict(board, legal) == (["c1c8"], "keeping")
    line_a, line_b = chess.Board(_HANG), chess.Board(_HANG)
    for uci in ("a1b1", "d4d3", "b1a1", "d3d4"):
        line_a.push_uci(uci)
    for uci in ("a1a2", "d4d3", "a2a1", "d3d4"):
        line_b.push_uci(uci)
    assert line_a.fen() == line_b.fen()  # the same FEN, another history
    keyed = TbScreen(_as_position(line_a), SimpleNamespace())  # pyright: ignore[reportArgumentType]
    keyed.refuted = set(_HANGS)
    assert keyed.restrict(_as_position(line_a), legal)[1] == "unrefuted"
    assert keyed.restrict(_as_position(line_b), legal) == (legal, "none")
    assert not keyed.refutes(_as_position(line_b), "c1c3")


def test_the_one_call_refuted_set_is_keyed_on_the_root_and_its_history(held) -> None:
    """`tb_screen_refuted` hands back the screened root's refutations only:
    the same FEN reached by another history (or none) and another root get
    an empty set, never the last screen's bare UCI strings (review T1)."""
    screened = chess.Board(_HANG)
    for uci in ("a1b1", "d4d3", "b1a1", "d3d4"):
        screened.push_uci(uci)
    no_history = chess.Board(screened.fen())
    other_line = chess.Board(_HANG)
    for uci in ("a1a2", "d4d3", "a2a1", "d3d4"):
        other_line.push_uci(uci)
    assert screened.fen() == no_history.fen() == other_line.fen()  # one FEN, three histories
    engine, worker = _engine()
    try:
        held.hold.set()
        short = worker._try_tb_shortcut(_as_position(screened), Deadline(None), None, include_ponder=False,
                                        stop_event=_stopped())
        assert short is None  # the held probe was given up on
        screen = worker._tb_screen
        assert screen is not None
        assert screen.done.wait(5)
        assert screen.refuted >= _HANGS
        assert worker.tb_screen_refuted(no_history) == frozenset()
        assert worker.tb_screen_refuted(other_line) == frozenset()
        assert worker.tb_screen_refuted(chess.Board(_KRK)) == frozenset()
        assert worker.tb_screen_refuted(screened) == frozenset(screen.refuted)
    finally:
        held.release.set()
        engine.close()


def test_behind_another_roots_pending_probe_the_screen_still_runs(held) -> None:
    """The shortcut skips the probe (another root's is still in C: the gate
    is held), yet this root's screen runs -- its look-ups take no root mutex."""
    engine, worker = _engine()
    try:
        held.hold.set()
        _give_up(worker, _KQK)
        assert engine._tb_probe_pending()
        short = worker._try_tb_shortcut(_as_position(chess.Board(_HANG)), Deadline(None), None, include_ponder=False,
                                        stop_event=_stopped())
        assert short is None
        screen = worker._tb_screen
        assert screen is not None
        assert screen.matches(_as_position(chess.Board(_HANG)))
        assert screen.done.wait(5)
        assert held.entered == [_KQK]  # no second root probe
    finally:
        held.release.set()
        engine.close()
    assert screen.root_status == 1
    assert screen.refuted >= _HANGS


def test_a_table_win_that_hands_back_a_threefold_is_not_kept(held) -> None:
    """Rb1-b2 is a table win (black lost after it) but repeats the position
    for the third time: never offered as a keeping move."""
    board = chess.Board(_KRK)
    for uci in ("b1b2", "e5e4", "b2b1", "e4e5") * 2:
        board.push_uci(uci)
    engine, worker = _engine()
    try:
        held.hold.set()
        short = worker._try_tb_shortcut(_as_position(board), Deadline(None), None, include_ponder=False,
                                        stop_event=_stopped())
        assert short is None
        screen = worker._tb_screen
        assert screen is not None
        assert screen.done.wait(5)
    finally:
        held.release.set()
        engine.close()
    assert screen.root_status == 1
    assert _child_wdl(board.fen(), "b1b2") == -2  # the table alone would keep it
    assert "b1b2" not in screen.keeping
    assert "b1b2" not in screen.refuted
    assert screen.keeping


def test_without_a_cached_prior_the_screens_keeping_move_answers(capture, held) -> None:
    """No root eval cached for this root (the root-policy tier has nothing):
    the screen's keeping move answers before a fresh eval or a square-order
    move."""
    engine, worker = _engine()
    board = chess.Board(_HANG)
    try:
        held.hold.set()
        screen = _give_up(worker, _HANG)
        assert worker.root_policy_bestmove(board) is None  # no prior cached
        move, source = engine._unsearched_move(_as_position(board), (), tb_timeout_s=0.0, live_tree=True, fresh_eval=None)
        lines = capture.text().splitlines()
    finally:
        held.release.set()
        engine.close()
    assert (move, source) == (screen.keeping[0], "tb_screen")
    assert _child_wdl(_HANG, move) == -2
    assert [ln for ln in lines if "tb_screen root=1" in ln and "source=tb_screen" in ln], lines


# -- review E, F1: the fresh-eval and square-order tiers obey the screen too ------


def _refutations_only(worker: SearchWorker) -> Any:
    """A screen of `_HANG` that has refuted the rook-hanging moves and has
    shown no keeping move yet (the cold case, part-way at the watchdog)."""
    screen = _give_up(worker, _HANG)
    screen.keeping = []
    assert screen.refuted >= _HANGS
    return screen


def _screen_notes(capture: _Out) -> list[str]:
    return [ln for ln in capture.text().splitlines() if ln.startswith("info string debug: tb_screen ")]


def test_a_fresh_eval_answer_the_screen_refutes_gives_way(capture, held) -> None:
    engine, worker = _engine()
    board = chess.Board(_HANG)
    try:
        held.hold.set()
        _refutations_only(worker)
        assert worker.root_policy_bestmove(board) is None  # no cached prior
        refuted = engine._unsearched_move(_as_position(board), (), tb_timeout_s=0.0, live_tree=True,
                                          fresh_eval=lambda: "c1c3")
        kept = engine._unsearched_move(_as_position(board), (), tb_timeout_s=0.0, live_tree=True,
                                       fresh_eval=lambda: "a1b2")
    finally:
        held.release.set()
        engine.close()
    assert refuted[0] not in _HANGS, refuted
    assert refuted[1] == "first_legal"
    assert kept == ("a1b2", "fresh_root_eval")
    notes = _screen_notes(capture)
    assert any("keeping=0" in n and "source=first_legal" in n and f"move={refuted[0]}" in n for n in notes), notes
    assert any("source=fresh_root_eval move=a1b2" in n for n in notes), notes


def test_the_workers_fresh_eval_is_narrowed_by_the_screen(held, monkeypatch) -> None:
    engine, worker = _engine()
    board = chess.Board(_HANG)
    try:
        held.hold.set()
        _refutations_only(worker)
        monkeypatch.setattr(worker, "_root_policy_move", _rook_hanging_policy(board))
        move = worker.fresh_root_policy_bestmove(board)
    finally:
        held.release.set()
        engine.close()
    assert move is not None
    assert move not in _HANGS


def test_the_square_order_move_skips_a_refuted_move(capture, held) -> None:
    """`searchmoves c1c3 c1c8`: today's square-order answer is c1c3, which the
    screen refuted; c1c8 is played."""
    engine, worker = _engine()
    board = chess.Board(_HANG)
    try:
        held.hold.set()
        _refutations_only(worker)
        got = engine._unsearched_move(_as_position(board), ("c1c3", "c1c8"), tb_timeout_s=0.0, live_tree=True,
                                      fresh_eval=None)
    finally:
        held.release.set()
        engine.close()
    assert engine_module._legal_fallback_move(from_fen(board.fen()), ("c1c3", "c1c8")) == "c1c3"  # today's answer
    assert got == ("c1c8", "first_legal")
    assert any("source=first_legal move=c1c8" in n for n in _screen_notes(capture))


def test_when_every_allowed_move_is_refuted_the_answer_is_todays_and_noted(capture, held) -> None:
    """The corner: every move the go allows is refuted. The screen's knowledge
    cannot keep the class with any of them, so it withholds nothing and the
    tiers answer as without it -- and the note shows `keeping=0` with the
    refutations, so a cell sees it. (For a whole won or drawn root this
    cannot happen: its best child is on the same DTZ + clock sum. A screen
    part-way with refutations only still has unknown moves, which are
    played: the test above.)"""
    engine, worker = _engine()
    board = chess.Board(_HANG)
    try:
        held.hold.set()
        _refutations_only(worker)
        got = engine._unsearched_move(_as_position(board), ("c1c3", "c1c4"), tb_timeout_s=0.0, live_tree=True,
                                      fresh_eval=lambda: "c1c4")
        square = engine._unsearched_move(_as_position(board), ("c1c3", "c1c4"), tb_timeout_s=0.0, live_tree=True,
                                         fresh_eval=None)
    finally:
        held.release.set()
        engine.close()
    assert got == ("c1c4", "fresh_root_eval")
    assert square == ("c1c3", "first_legal")
    notes = _screen_notes(capture)
    assert any("keeping=0" in n and "source=first_legal move=c1c3" in n for n in notes), notes


def test_a_lost_root_is_not_screened_and_the_answer_is_todays(capture, held) -> None:
    lost = "8/8/8/4k3/8/8/8/KR6 b - - 0 1"
    engine, worker = _engine()
    board = chess.Board(lost)
    try:
        held.hold.set()
        screen = _give_up(worker, lost)
        got = engine._unsearched_move(_as_position(board), (), tb_timeout_s=0.0, live_tree=True, fresh_eval=None)
    finally:
        held.release.set()
        engine.close()
    assert screen.root_status == -1
    assert (screen.keeping, screen.refuted) == ([], set())
    assert got == (engine_module._legal_fallback_move(from_fen(board.fen()), ()), "first_legal")
    assert any("root=-1" in n for n in _screen_notes(capture))


def test_an_exact_board_tier_answer_on_a_screened_root_is_noted(capture, held) -> None:
    """Once the given-up probe has returned, the table tier answers the
    screened root exactly; the answer still carries its `tb_screen` note, so
    every unsearched answer on a screened root is visible to a cell."""
    engine, worker = _engine()
    board = chess.Board(_HANG)
    try:
        held.hold.set()
        _give_up(worker, _HANG)
        held.release.set()
        assert _wait_for(lambda: not engine._tb_probe_pending())
        move, source = engine._unsearched_move(_as_position(board), (), tb_timeout_s=None, live_tree=True, fresh_eval=None)
    finally:
        held.release.set()
        engine.close()
    assert source == "tablebase"
    assert _child_wdl(_HANG, move) == -2
    assert any(f"source=tablebase move={move}" in n for n in _screen_notes(capture))


@pytest.mark.parametrize("pv_move", ["c1c3", "c1c8"])
def test_the_watchdogs_pv_answer_obeys_the_screen(capture, held, monkeypatch, pv_move) -> None:
    """The watchdog's `last_pv` answer (a published PV move of the stuck
    search): one the screen refuted gives way to the tiers, which apply the
    screen; one it did not is played, with its note."""
    engine, worker = _engine(move_overhead_ms=0)
    board = chess.Board(_HANG)
    hang = threading.Event()
    ready = threading.Event()
    real_ensure = worker._ensure_root_eval_cached
    _watchdog_waits_for(monkeypatch, engine, ready)

    def ensure_then_hang(b: Position, tb_probe: Any) -> None:
        real_ensure(b, tb_probe)
        screen = worker._tb_screen
        assert screen is not None
        assert screen.done.wait(30)
        engine._pv_snapshot = (b.fen(), pv_move)  # as a published PV line would
        ready.set()
        hang.wait(60)

    monkeypatch.setattr(worker, "_ensure_root_eval_cached", ensure_then_hang)
    monkeypatch.setattr(worker, "_root_policy_move", _rook_hanging_policy(board))
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_HANG}"))
        n0 = len(capture.text().splitlines())
        engine.dispatch(parse_command("go movetime 300"))
        assert _wait_for(lambda: len(capture.bestmoves()) == 1, 30)
        lines = capture.text().splitlines()[n0:]
    finally:
        hang.set()
        held.release.set()
        engine.close()
    best = capture.bestmoves()[-1]
    notes = [ln for ln in lines if ln.startswith("info string debug: tb_screen ")]
    if pv_move in _HANGS:
        assert best not in _HANGS, lines
        assert [ln for ln in lines if "source=root_policy" in ln], lines
    else:
        assert best == pv_move, lines
        assert [ln for ln in notes if f"source=last_pv move={pv_move}" in ln], lines
    assert _child_wdl(_HANG, best) == -2
    assert notes, lines


def test_go_depth_zero_on_a_screened_root_plays_no_refuted_prior(capture, held, monkeypatch) -> None:
    """Review E's F3: `go depth 0` answers with the root prior and no tree
    (`_build_final_search_result`'s tree-less branch). It is narrowed by the
    screen like every unsearched answer, and noted."""
    engine, worker = _engine(move_overhead_ms=0)
    board = chess.Board(_HANG)
    real_ensure = worker._ensure_root_eval_cached

    def ensure_after_the_screen(b: Position, tb_probe: Any) -> None:
        real_ensure(b, tb_probe)
        screen = worker._tb_screen
        assert screen is not None
        assert screen.done.wait(5)

    # Bound only the held probe. A move clock lets the watchdog answer
    # before the depth-zero branch gets to use the completed screen.
    monkeypatch.setattr(worker, "_tb_shortcut_limit_ms", lambda _deadline: 1.0)
    monkeypatch.setattr(worker, "_ensure_root_eval_cached", ensure_after_the_screen)
    monkeypatch.setattr(worker, "_root_policy_move", _rook_hanging_policy(board))
    try:
        held.hold.set()
        engine.dispatch(parse_command(f"position fen {_HANG}"))
        n0 = len(capture.text().splitlines())
        _go(engine, "go depth 0")
        lines = capture.text().splitlines()[n0:]
    finally:
        held.release.set()
        engine.close()
    best = capture.bestmoves()[-1]
    assert any("tb_shortcut outcome=timeout" in ln for ln in lines), lines
    assert [ln for ln in lines if "search skipped reason=go_depth_0" in ln], lines
    assert best not in _HANGS, lines
    assert _child_wdl(_HANG, best) == -2
    assert [ln for ln in lines if ln.startswith("info string debug: tb_screen ")
            and f"source=go_depth_0 move={best}" in ln], lines


def test_a_declined_roots_prior_on_a_screened_root_is_noted(capture, held) -> None:
    """The C path's declined root answers from the same tree-less branch as
    `go depth 0` (narrowed there); its `prior_only_root` line gets the note."""
    from chess_anti_engine.uci.search import SearchResult

    engine, worker = _engine()
    try:
        held.hold.set()
        _give_up(worker, _HANG)
        engine._live_go = engine_module._LiveGo(from_fen(_HANG), ())
        engine._report_declined_root(SearchResult(
            bestmove_uci="c1c8", ponder_uci=None, nodes=0, pv=("c1c8",), score_cp=0,
            root_declined="claimable_draw",
        ))
    finally:
        held.release.set()
        engine.close()
    assert any("source=prior_only move=c1c8" in n for n in _screen_notes(capture)), capture.text()


def test_an_unsearched_answer_asks_the_screen_once_not_once_per_legal_move() -> None:
    """#1825: the fallback tiers asked the worker's screen about every legal
    move on every unsearched answer, screened root or not (20 calls from the
    start position); on a mock worker in a big CI process that loop cost
    ~180 ms of a go's movetime. One `tb_screen_refuted` call per answer now;
    the per-move `tb_screen_refutes` is left to the tree tiers' single move."""
    from tests.test_uci_time_forfeits import _mock_worker

    worker = _mock_worker()
    worker.tb_screen_refuted.return_value = frozenset()
    engine = Engine(worker, options=EngineOptions())
    board = chess.Board()
    try:
        got = engine._unsearched_move(_as_position(board), (), tb_timeout_s=0.0, live_tree=True, fresh_eval=None)
    finally:
        engine.close()
    assert got == (engine_module._legal_fallback_move(from_fen(board.fen()), ()), "first_legal")
    assert worker.tb_screen_refuted.call_count == 1
    assert worker.tb_screen_refutes.call_count == 0


def test_the_one_screen_query_still_steers_the_square_order_move() -> None:
    """The refuted set from that one call keeps the square-order move off a
    refuted move while an unrefuted one remains."""
    from tests.test_uci_time_forfeits import _mock_worker

    board = chess.Board()
    first = engine_module._legal_fallback_move(from_fen(board.fen()), ())
    worker = _mock_worker()
    worker.tb_screen_refuted.return_value = frozenset({first})
    engine = Engine(worker, options=EngineOptions())
    try:
        move, source = engine._unsearched_move(_as_position(board), (), tb_timeout_s=0.0, live_tree=True, fresh_eval=None)
    finally:
        engine.close()
    assert source == "first_legal"
    assert move != first
    assert chess.Move.from_uci(move) in board.legal_moves
