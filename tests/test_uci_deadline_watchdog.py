"""The deadline watchdog: a clocked `go` whose search stalls (a hung evaluator
batch, an overrunning compaction) is still answered once, before the flag,
without touching the worker, and the late result never prints a second
bestmove.

Ordering tests drive `Engine._watchdog_fire` directly with the armed entry and
gate the worker with events, so both orders of every race are forced instead
of left to timing. End-to-end tests let the real watchdog thread fire on a
worker that blocks until released.
"""
from __future__ import annotations

import re
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import chess
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.position import Position, startpos
from tests.position_as_board import board_of
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchResult


class _Out:
    """Thread-safe stand-in for stdout, with a wait for the n-th bestmove.

    The REAL `_println` writes here, so its silencing of parked / watchdogged
    threads (and the claim owner's bypass) is part of what every test sees."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._cond = threading.Condition()

    def write(self, s: str) -> int:
        with self._cond:
            self.lines.extend(ln for ln in s.splitlines() if ln)
            self._cond.notify_all()
        return len(s)

    def flush(self) -> None:
        pass

    def bestmoves(self) -> list[str]:
        with self._cond:
            return [ln.split()[1] for ln in self.lines if ln.startswith("bestmove ")]

    def wait_bestmoves(self, n: int, timeout: float = 5.0) -> list[str]:
        with self._cond:
            self._cond.wait_for(
                lambda: sum(ln.startswith("bestmove ") for ln in self.lines) >= n, timeout,
            )
        return self.bestmoves()

    def text(self) -> str:
        with self._cond:
            return "\n".join(self.lines)


@pytest.fixture
def out(monkeypatch) -> _Out:
    capture = _Out()
    # Swap the engine module's view of stdout (pytest re-installs its own
    # sys.stdout at the start of each test's call phase, after fixtures run).
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


def _worker() -> MagicMock:
    worker = MagicMock()
    worker._chunk_sims = 16
    worker._pucv_pool = worker._rpg_pool = None
    worker.advance_root.return_value = True
    worker.root_policy_bestmove.return_value = None
    worker.realized_search_path.return_value = "gumbel"
    return worker


def _ok(root: Position, move: str | None = None) -> SearchResult:
    # python-chess's first legal move, as before `run` took the `Position`.
    move = move or next(iter(board_of(root).legal_moves)).uci()
    return SearchResult(move, None, 8, (move,), 0)


def _publish(info_cb, move: str, *, multipv: int | None = None) -> None:
    info_cb(nodes=64, elapsed_ms=5, score_cp=10, pv=(move,), tbhits=0,
            score_mate=None, multipv=multipv, wdl=None)


class _Gate:
    """A worker.run that blocks until released (a hung evaluator batch)."""

    def __init__(self, before=None, result_move: str | None = None) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.before = before
        self.result_move = result_move
        self.calls = 0

    def __call__(self, board, **kw):
        self.calls += 1
        if self.before is not None:
            self.before(board, kw)
        self.entered.set()
        assert self.release.wait(10)
        return _ok(board, self.result_move)


def _engine(worker, *, clock=None, stall: float | None = None, **opts) -> Engine:
    """Every engine in this file is built here, and every one is loaded:
    its go handler loses the CPU for ``stall`` (default `_DESCHEDULE_S`)
    before it decides how to answer (`_deschedule_before_search`). A test
    that needs a short-clock go searched must survive that -- with
    `_HeldClock` when the short deadline is its point, or a clock well above
    the queued-go gate -- instead of waiting for a loaded CI box to find it
    (#1820)."""
    if clock is None:
        engine = Engine(worker, options=EngineOptions(**opts))
    else:
        engine = Engine(worker, options=EngineOptions(**opts), clock=clock)
    _deschedule_before_search(engine, _DESCHEDULE_S if stall is None else stall)
    return engine


class _HeldClock:
    """`Engine(clock=...)` that holds the go's receipt clock at its creation
    (anchored to the real monotonic clock, which the search thread and the
    watchdog read): time the handler loses before it answers is not charged
    to the go, so the queued-go gate cannot answer it unsearched (#1820)."""

    def __init__(self) -> None:
        self.now = time.monotonic()

    def hold(self) -> None:
        """Re-anchor to now: call just before the `go` whose receipt it holds,
        so that go's deadline counts from the moment it was sent."""
        self.now = time.monotonic()

    def __call__(self) -> float:
        return self.now


# How long `_deschedule_before_search` holds the go handler: a loaded CI box or
# a nice-19 run beside a GPU job (#1820's 1 failure in 5) loses the CPU for
# longer than the 1 ms (20 ms deadline) or 17 ms (36 ms deadline) that tips
# the queued-go gate.
_DESCHEDULE_S = 0.03


def _deschedule_before_search(engine: Engine, seconds: float = _DESCHEDULE_S) -> None:
    """Load, made deterministic (#1820): the `go` handler loses the CPU for
    ``seconds`` in its wait for the previous search, before it decides how
    to answer. The engine charges that time to the go (its receipt clock), so
    a short-clock go is answered at once by the queued-go gate
    (`Engine._handle_go`) and the worker is never asked to search. A test
    that needs the search must survive this."""
    real_wait = engine._wait_for_search

    def wait(*args, **kwargs):
        time.sleep(seconds)
        return real_wait(*args, **kwargs)

    engine._wait_for_search = wait


def test_every_engine_here_is_loaded_and_the_go_is_charged_for_it(out) -> None:
    """Pins the file-wide stall (#1820): an `_engine` go loses at least
    `_DESCHEDULE_S` before it decides, and the engine charges it to the go --
    so a 30 ms deadline is answered by the queued-go gate. If the helper ever
    stopped applying (the handler calls its wait some other way), this fails
    rather than every short-clock test silently passing unloaded."""
    worker = _worker()
    engine = _engine(worker)
    try:
        engine.dispatch(parse_command("go movetime 60"))
        assert out.wait_bestmoves(1)
        waited = re.search(r"go waited (\d+) ms behind earlier commands", out.text())
        assert waited is not None, out.text()
        assert int(waited.group(1)) >= int(_DESCHEDULE_S * 1000)
        worker.run.assert_not_called()
    finally:
        _join_all(engine)
        engine.close()


def _join_all(engine: Engine) -> None:
    for thread in [engine._search_thread, *engine._orphan_threads]:
        if thread is not None:
            thread.join(5)
            assert not thread.is_alive()


def _legal(board: chess.Board, moves: list[str]) -> None:
    for uci in moves:
        assert chess.Move.from_uci(uci) in board.legal_moves, uci


# -- end to end: the real watchdog thread fires on a hung worker -------------


def test_hang_at_the_first_batch_is_answered_once_before_the_flag(out) -> None:
    gate = _Gate()
    worker = _worker()
    worker.run.side_effect = gate
    # The 70 ms deadline leaves the queued-go gate under 20 ms after a stall
    # of 50 ms or more: hold the receipt clock (#1820). The deadline and the
    # watchdog still count from the go, on the real clock.
    clock = _HeldClock()
    engine = _engine(worker, clock=clock)  # MoveOverheadMs 30
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        started = time.monotonic()
        clock.hold()
        engine.dispatch(parse_command("go movetime 100"))
        assert gate.entered.wait(5)
        moves = out.wait_bestmoves(1)
        elapsed_ms = (time.monotonic() - started) * 1000
        assert len(moves) == 1
        board = chess.Board()
        board.push_uci("e2e4")
        _legal(board, moves)
        # Search deadline 70 ms (100 - 30); fires 20 ms after it. Timing is a
        # lower bound only: the upper bound is pinned exactly by the
        # fire-time test below, not by a wall-clock assertion.
        assert elapsed_ms >= 70
        text = out.text()
        assert "deadline watchdog answers unsearched source=first_legal" in text
        assert engine._watchdog_fires == 1
        assert engine._consecutive_search_failures == 1  # counted in the streak
        # The late result is discarded by the claim: no second bestmove.
        gate.release.set()
        _join_all(engine)
        assert len(out.bestmoves()) == 1
        assert engine._consecutive_search_failures == 1  # not reset by the late result
    finally:
        gate.release.set()
        engine.close()


def test_the_watchdog_answer_is_one_write(out, monkeypatch) -> None:
    """Warning, guard PV line and bestmove leave in ONE write: between writes
    the watchdog must re-take the GIL, which beside a busy search thread can
    wait a whole switch interval each time, past the hard limit."""
    writes: list[str] = []
    real_write = out.write

    def counting_write(s: str) -> int:
        writes.append(s)
        return real_write(s)

    monkeypatch.setattr(out, "write", counting_write)
    gate = _Gate()
    worker = _worker()
    worker.run.side_effect = gate
    clock = _HeldClock()  # 70 ms deadline: see the test above (#1820)
    engine = _engine(worker, clock=clock)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        clock.hold()
        engine.dispatch(parse_command("go movetime 100"))
        assert gate.entered.wait(5)
        assert len(out.wait_bestmoves(1)) == 1
        answer = [w for w in writes if "\nbestmove " in "\n" + w]
        assert len(answer) == 1
        lines = answer[0].splitlines()
        assert lines[-1].startswith("bestmove ")
        assert "deadline watchdog answers unsearched" in lines[0]
    finally:
        gate.release.set()
        _join_all(engine)
        engine.close()


def test_hang_mid_search_answers_with_the_published_pv_move(out) -> None:
    gate = _Gate(before=lambda board, kw: _publish(kw["info_cb"], "g1f3"))
    worker = _worker()
    worker.run.side_effect = gate
    worker.root_policy_bestmove.return_value = "d2d4"  # the snapshot outranks it
    # The 2 s clock keeps the watchdog's last moment (about 1.96 s) inside the
    # 5 s wait below, but its 20 ms deadline is answered unsearched by the
    # queued-go gate after any wait of 1 ms or more: hold the receipt clock.
    engine = _engine(worker, clock=_HeldClock())
    try:
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go wtime 2000 btime 2000"))
        moves = out.wait_bestmoves(1)
        assert moves == ["g1f3"]
        assert "source=last_pv move=g1f3" in out.text()
        gate.release.set()
        _join_all(engine)
        assert out.bestmoves() == ["g1f3"]
    finally:
        gate.release.set()
        engine.close()


def test_without_a_pv_the_cached_root_policy_answers(out) -> None:
    gate = _Gate()
    worker = _worker()
    worker.run.side_effect = gate
    worker.root_policy_bestmove.return_value = "d2d4"
    # Movetime 200 (a 170 ms deadline): the stall between the go and the
    # search start must not let the watchdog answer before the worker is
    # entered (#1833 review: at movetime 60 it did, 2 runs in 4 at a 60 ms
    # stall). The held clock keeps the queued-go gate out whatever the stall.
    clock = _HeldClock()
    engine = _engine(worker, clock=clock)
    try:
        clock.hold()
        engine.dispatch(parse_command("go movetime 200"))
        assert out.wait_bestmoves(1) == ["d2d4"]
        # The hung search's watchdog answered, not the queued-go gate.
        assert gate.entered.is_set()
        assert engine._watchdog_fires == 1
        assert "deadline watchdog answers unsearched source=root_policy move=d2d4" in out.text()
        # Never a fresh eval on a hung evaluator.
        worker.fresh_root_policy_bestmove.assert_not_called()
    finally:
        gate.release.set()
        engine.close()


def test_without_a_cached_policy_the_watchdog_never_runs_a_fresh_eval(out) -> None:
    """The watchdog answers a hung search while the evaluator may still be
    held by it: with no cached root policy it falls to the first legal move,
    never a fresh eval (`allow_fresh_eval=False`), which would queue behind
    the hang. The test above cannot see this -- the cached policy answers
    first (#1833 review side note)."""
    gate = _Gate()
    worker = _worker()
    worker.run.side_effect = gate
    worker.root_policy_bestmove.return_value = None  # nothing cached
    worker.fresh_root_policy_bestmove.return_value = "e2e4"
    clock = _HeldClock()  # movetime 200 and the held clock: see the test above
    engine = _engine(worker, clock=clock)
    try:
        clock.hold()
        engine.dispatch(parse_command("go movetime 200"))
        moves = out.wait_bestmoves(1)
        assert gate.entered.is_set()
        assert engine._watchdog_fires == 1
        worker.fresh_root_policy_bestmove.assert_not_called()
        assert "deadline watchdog answers unsearched source=first_legal" in out.text()
        _legal(chess.Board(), moves)
    finally:
        gate.release.set()
        engine.close()


def test_hang_during_ponder_then_ponderhit_arms_the_real_clock(out) -> None:
    # The ponder phase searches the board BEFORE e7e5 and publishes a PV there.
    # A uci string that is also legal on the real board ("g1f3") shows the
    # snapshot is keyed by position, not merely re-validated for legality.
    gate = _Gate(before=lambda board, kw: _publish(kw["info_cb"], "g1f3"))
    worker = _worker()
    worker.run.side_effect = gate
    engine = _engine(worker, ponder=True)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5"))
        engine.dispatch(parse_command("go ponder movetime 80"))
        assert gate.entered.wait(5)
        assert engine._watchdog.armed is None  # ponder: no clock yet
        engine.dispatch(parse_command("ponderhit"))
        armed = engine._watchdog.armed
        assert armed is not None
        assert armed.started_at == engine._ponderhit_at
        moves = out.wait_bestmoves(1)
        real = chess.Board()
        real.push_uci("e2e4")
        real.push_uci("e7e5")
        _legal(real, moves)
        text = out.text()
        assert "source=last_pv" not in text
        assert "source=first_legal" in text
        gate.release.set()
        _join_all(engine)
        assert len(out.bestmoves()) == 1
    finally:
        gate.release.set()
        engine.close()


class _Wedged:
    """Proxy for an evaluator whose batch calls block until released."""

    def __init__(self, inner, release: threading.Event, entered: threading.Event) -> None:
        self._inner, self._release, self._entered = inner, release, entered

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if not callable(attr) or not name.startswith("evaluate"):
            return attr

        def wedged(*args, **kwargs):
            self._entered.set()
            assert self._release.wait(20)
            return attr(*args, **kwargs)

        return wedged


def test_multi_gpu_cpu_cpu_one_hung_evaluator_still_answers(out) -> None:
    """A real two-device pool on cpu,cpu; device 1's evaluator wedges on its
    first batch. Either the pool's stop-aware stall check abandons device 1
    and the search answers from its own tree (announcing the drop), or -- if
    the deadline watchdog gets there first -- the watchdog answers from the
    root prior the primary already cached. Both are legal, searched-or-prior
    answers; never first_legal, never two bestmoves."""
    from chess_anti_engine.inference import DirectGPUEvaluator
    from chess_anti_engine.inference_dispatcher import ThreadSafeGPUDispatcher
    from chess_anti_engine.mcts.gumbel import GumbelConfig
    from chess_anti_engine.model import ModelConfig, build_model
    from chess_anti_engine.uci.search import SearchWorker

    def evaluator():
        cfg = ModelConfig(input_extra_features="v1", embed_dim=16, num_layers=1,
                          num_heads=2, ffn_mult=2.0)
        model = build_model(cfg)
        model.eval()
        return ThreadSafeGPUDispatcher(DirectGPUEvaluator(
            model, device="cpu", max_batch=64, use_amp=False, n_slots=2,
        ))

    release, entered = threading.Event(), threading.Event()
    worker = SearchWorker(
        evaluator(), device="cpu",
        gumbel_cfg=GumbelConfig(input_extra_features="v1", simulations=64, add_noise=False),
        chunk_sims=64, )
    worker.install_multi_gpu_pucv(
        [evaluator(), _Wedged(evaluator(), release, entered)], gather=8, as_factories=False,
    )
    engine = _engine(worker)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        # 1500 ms, not 300: a 300 ms stall sent the go to the queued-go gate
        # before device 1 was ever asked (#1897 review).
        engine.dispatch(parse_command("go movetime 1500"))
        moves = out.wait_bestmoves(1, timeout=20)
        assert entered.is_set()  # device 1 really was wedged when it fired
        assert len(moves) == 1
        board = chess.Board()
        board.push_uci("e2e4")
        _legal(board, moves)
        text = out.text()
        watchdog = "deadline watchdog answers unsearched" in text
        degraded = "multi-GPU DEGRADED: device #1 stopped answering" in text
        assert watchdog or degraded, text
        assert "source=first_legal" not in text  # the cached prior or a PV answered
        release.set()
        _join_all(engine)
        assert len(out.bestmoves()) == 1
    finally:
        release.set()
        engine.close()
        worker.close()


# -- arming -----------------------------------------------------------------


@pytest.mark.parametrize("go", [
    "go infinite", "go ponder wtime 1000 btime 1000", "go nodes 50", "go depth 3",
])
@pytest.mark.usefixtures("out")
def test_unclocked_searches_are_not_armed(go) -> None:
    gate = _Gate()
    worker = _worker()
    worker.run.side_effect = gate
    engine = _engine(worker, ponder=True)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command(go))
        assert gate.entered.wait(5)
        assert engine._watchdog.armed is None
        assert engine._watchdog.thread is None  # never even started
    finally:
        gate.release.set()
        engine.dispatch(parse_command("stop"))
        _join_all(engine)
        engine.close()


# The last moment is never before the search's own deadline; a `movetime`
# deadline is capped `_MOVETIME_FINISH_SLACK_MS` before it, so with any overhead
# (0 included: it used to put the deadline, and the last moment, at the budget
# itself) the last moment is the budget less the margin.
_M = engine_module._WATCHDOG_LAST_MOMENT_MS
_MT_CAP = 5000 - _M - engine_module._MOVETIME_FINISH_SLACK_MS


@pytest.mark.parametrize(("overhead", "margin"), [(0, _M), (30, _M), (100, _M), (1000, _M)])
@pytest.mark.usefixtures("out")
def test_thresholds_are_the_search_deadline_and_the_budget_minus_the_margin(overhead, margin) -> None:
    gate = _Gate()
    worker = _worker()
    worker.run.side_effect = gate
    engine = _engine(worker, move_overhead_ms=overhead)
    try:
        engine.dispatch(parse_command("go movetime 5000"))
        armed = engine._watchdog.armed
        assert armed is not None
        assert armed.started_at == engine._go_received_at
        assert (armed.deadline_at - armed.started_at) * 1000 == pytest.approx(
            min(5000 - overhead, _MT_CAP))
        assert armed.last_moment_at is not None
        assert (armed.last_moment_at - armed.started_at) * 1000 == pytest.approx(5000 - margin)
        assert armed.check_at == armed.deadline_at
    finally:
        gate.release.set()
        _join_all(engine)
        engine.close()


# A clock game's answer must be on the wire MoveOverheadMs before the clock
# runs out (the GUI charges its pipe latency to us): the soak's last-moment
# answers timed to the raw clock landed 0.2 ms, and once 31 ms, past it.
@pytest.mark.parametrize("overhead", [0, 30, 500])
@pytest.mark.usefixtures("out")
def test_a_clock_game_budget_is_the_side_to_moves_remaining_clock(overhead) -> None:
    gate = _Gate()
    worker = _worker()
    worker.run.side_effect = gate
    # Overhead 500 leaves this go a 20 ms deadline, which the queued-go gate
    # answers unsearched after any stall (#1820): hold the receipt clock. The
    # test pins the last moment's arithmetic, not how long the handler took.
    clock = _HeldClock()
    engine = _engine(worker, clock=clock, move_overhead_ms=overhead)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))  # black to move
        clock.hold()
        engine.dispatch(parse_command("go wtime 7000 btime 9000"))
        armed = engine._watchdog.armed
        assert armed is not None
        assert armed.last_moment_at is not None
        assert (armed.last_moment_at - armed.started_at) * 1000 == pytest.approx(9000 - overhead - engine_module._WATCHDOG_LAST_MOMENT_MS)
        assert armed.deadline_at < armed.last_moment_at
    finally:
        gate.release.set()
        _join_all(engine)
        engine.close()


# The clock games use 60 s, not 2 s: at 2 s the deadline is 20 ms (36 ms with
# `optimum_fraction` 0), and a go handler that loses the CPU for 1 ms (17 ms)
# before it answers is answered unsearched by the queued-go gate, so the
# worker is never asked (#1820). At 60 s the deadline is about 1.9 s.
@pytest.mark.parametrize(("go", "margin", "opts"), [
    ("go movetime 200", True, {}),
    ("go wtime 60000 btime 60000", False, {}),
    ("go nodes 64", False, {}),
    ("go infinite", False, {}),
    ("go movetime 200 nodes 64", True, {}),
    # Time management OFF (the A/B baseline arm): a clock game has no
    # optimum_ms, and must still not get the margin -- that arm reproduces
    # the pre-time-management engine exactly.
    ("go wtime 60000 btime 60000", False, {"optimum_fraction": 0.0}),
    ("go wtime 60000 btime 60000 nodes 64", False, {}),
])
def test_only_movetime_asks_the_worker_for_the_fixed_time_stop_margin(out, go, margin, opts) -> None:
    worker = _worker()
    seen: list[dict] = []

    def run(board, **kw):
        seen.append(kw)
        if kw["deadline"].deadline_ms is None:
            kw["stop_event"].wait(5)
        return _ok(board)

    worker.run.side_effect = run
    # The held clock, as every `go movetime 200` test here that needs the search: the
    # file-wide stall plus a slow runner's own stall charged ~150 ms to the
    # 170 ms deadline, and the queued-go gate answered at once -- on time, the
    # worker never asked -- 3 CI attempts in 3 on one shard order (#1890). This
    # test pins what the worker is asked; the gate is pinned by
    # test_every_engine_here_is_loaded_and_the_go_is_charged_for_it.
    clock = _HeldClock()
    engine = _engine(worker, clock=clock, **opts)
    try:
        clock.hold()
        engine.dispatch(parse_command(go))
        if go == "go infinite":
            engine.dispatch(parse_command("stop"))
        _join_all(engine)
        # Exactly one search, else the engine's own lines say what answered.
        assert len(seen) == 1, out.text()
        assert seen[0]["fixed_time_margin"] is margin
        assert callable(seen[0]["on_chunk"])  # the watchdog heartbeat
    finally:
        engine.close()


def test_a_movetime_go_charged_for_its_queue_wait_still_asks_for_the_margin(out) -> None:
    """The held clock above zeroes every elapsed-time read in the engine, so
    it cannot see a margin decision that reads the engine clock (#1892
    review: "the margin only when the go waited under 1 ms" survived it).
    Here the clock is real: the file-wide stall charges the go its queue wait,
    and a 1500 ms movetime keeps any realistic stall (CI's 150-340 ms) far
    from the queued-go gate."""
    worker = _worker()
    seen: list[dict] = []

    def run(board, **kw):
        seen.append(kw)
        return _ok(board)

    worker.run.side_effect = run
    engine = _engine(worker)
    try:
        engine.dispatch(parse_command("go movetime 1500"))
        _join_all(engine)
        # (The wait is charged silently on a go this long: the "go waited"
        # line is printed only when the gate answers at once.)
        assert len(seen) == 1, out.text()
        assert seen[0]["fixed_time_margin"] is True
    finally:
        engine.close()


@pytest.mark.usefixtures("out")
def test_a_ponder_phase_never_asks_for_the_margin_and_ponderhit_does() -> None:
    worker = _worker()
    seen: list[dict] = []
    released = threading.Event()

    def run(board, **kw):
        seen.append(kw)
        if len(seen) == 1:
            kw["stop_event"].wait(5)
            released.set()
        return _ok(board)

    worker.run.side_effect = run
    engine = _engine(worker, ponder=True)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5"))
        engine.dispatch(parse_command("go ponder movetime 200"))
        engine.dispatch(parse_command("ponderhit"))
        assert released.wait(5)
        _join_all(engine)
        assert seen[0]["fixed_time_margin"] is False  # ponder phase
        assert seen[1]["fixed_time_margin"] is True  # real phase, movetime
    finally:
        engine.close()


@pytest.mark.usefixtures("out")
def test_a_heartbeat_is_published_per_chunk_for_the_current_go() -> None:
    worker = _worker()

    def run(board, **kw):
        for n in (8, 16, 24):
            kw["on_chunk"](n)
        return _ok(board)

    worker.run.side_effect = run
    # A long movetime (#1897 review): the watchdog reads the real clock, so a
    # stall as long as CI's (150-340 ms) let it answer a 200 ms go before the
    # search ran, held clock or not. 1500 ms keeps any realistic stall far
    # from both the queued-go gate and the watchdog.
    engine = _engine(worker)
    try:
        engine.dispatch(parse_command("go movetime 1500"))
        _join_all(engine)
        beat = engine._heartbeat
        assert beat is not None
        assert beat[0] == engine._search_gen
        assert beat[2] is not None  # a chunk time after the second chunk
        assert engine._prev_chunk_ms == beat[2]
        assert engine._prev_first_chunk_ms is not None
    finally:
        engine.close()


def _silenced_phase(engine, *, first_chunk_s: float, then_chunks: int, gap_s: float) -> None:
    """Drive one movetime phase whose search the watchdog answers (silences)
    mid-run: a first chunk after ``first_chunk_s``, then the thread is
    silenced, then ``then_chunks`` more chunks ``gap_s`` apart."""
    worker = engine._worker

    def run(board, **kw):
        time.sleep(first_chunk_s)
        kw["on_chunk"](8)
        engine_module._SILENCED_THREADS.add(threading.current_thread())
        for i in range(then_chunks):
            time.sleep(gap_s)
            kw["on_chunk"](16 + 8 * i)
        return _ok(board)

    worker.run.side_effect = run
    engine.dispatch(parse_command("go movetime 60000"))
    _join_all(engine)


@pytest.mark.usefixtures("out")
def test_a_search_the_watchdog_answered_never_teaches_the_chunk_scale() -> None:
    engine = _engine(_worker())
    try:
        engine._prev_chunk_ms = 20.0
        engine._prev_first_chunk_ms = 60.0
        # One chunk, silenced, then a 150 ms "chunk" (a hang between chunks).
        _silenced_phase(engine, first_chunk_s=0.0, then_chunks=2, gap_s=0.15)
        assert engine._prev_chunk_ms == 20.0
        assert engine._prev_first_chunk_ms == 60.0
    finally:
        engine.close()


@pytest.mark.usefixtures("out")
def test_a_slow_first_chunk_then_a_hang_does_not_teach_the_first_chunk_scale() -> None:
    engine = _engine(_worker())
    try:
        engine._prev_first_chunk_ms = 60.0
        _silenced_phase(engine, first_chunk_s=0.2, then_chunks=0, gap_s=0.0)
        assert engine._prev_first_chunk_ms == 60.0
    finally:
        engine.close()


@pytest.mark.usefixtures("out")
def test_a_healthy_phase_commits_both_samples() -> None:
    worker = _worker()

    def run(board, **kw):
        time.sleep(0.05)
        kw["on_chunk"](8)
        time.sleep(0.03)
        kw["on_chunk"](16)
        return _ok(board)

    worker.run.side_effect = run
    engine = _engine(worker)
    try:
        engine.dispatch(parse_command("go movetime 60000"))
        _join_all(engine)
        assert engine._prev_first_chunk_ms is not None
        assert engine._prev_first_chunk_ms >= 45.0
        assert engine._prev_chunk_ms is not None
        assert engine._prev_chunk_ms >= 25.0
    finally:
        engine.close()


def test_the_heartbeat_carries_the_threads_own_generation(out) -> None:
    """`_run_one_phase` stamps the heartbeat with the generation it is given
    (the go's), not whatever `_search_gen` is when the phase starts."""
    worker = _worker()
    seen: list = []

    def run(board, **kw):
        kw["on_chunk"](8)
        seen.append(engine._heartbeat)
        return _ok(board)

    worker.run.side_effect = run
    engine = _engine(worker)
    try:
        engine._search_gen = 41
        limits = engine_module.SearchLimits(deadline_ms=1000, fixed_time=True)
        engine._run_one_phase(limits, is_ponder=False, root=startpos(), gen=7)
        assert seen[0][0] == 7
    finally:
        engine.close()
    del out


def test_the_budget_in_the_info_string_is_exact(out) -> None:
    gate = _Gate()
    worker = _worker()
    worker.run.side_effect = gate
    # 1500 ms (#1897 review): the watchdog's line needs the search to start,
    # and the watchdog reads the real clock -- a CI-sized stall (150-340 ms)
    # answered a 200 ms go before the search ran, held clock or not. A
    # 500 ms first-chunk estimate sets the no-progress limit to its 2000 ms
    # ceiling, past the last moment (1492 ms), so the last-moment rule -- the
    # line that names the budget -- fires first; with no estimate (1000 ms) the
    # no-progress rule would fire at the 1470 ms search deadline instead.
    engine = _engine(worker)
    engine._prev_first_chunk_ms = 500.0
    try:
        engine.dispatch(parse_command("go movetime 1500"))
        assert len(out.wait_bestmoves(1, timeout=10)) == 1
        assert gate.entered.is_set(), out.text()
        assert "before the 1500 ms budget" in out.text()
    finally:
        gate.release.set()
        engine.close()


# -- the progress rule, decided deterministically by `_watchdog_poll` --------


def _polled(engine, *, since_start: float, deadline_in: float, last_moment_in: float | None,
            beat_ago: float | None, beat_chunk_ms: float | None, gen_offset: int = 0):
    """Poll a synthetic entry for the engine's current go; times in seconds
    relative to now. Returns ``(fired, next_check_in_s)``."""
    now = time.monotonic()
    gen = engine._search_gen
    thread = threading.Thread(target=lambda: None)
    entry = engine_module._WatchdogEntry(
        gen=gen, check_at=now, deadline_at=now + deadline_in,
        last_moment_at=None if last_moment_in is None else now + last_moment_in,
        budget_ms=None,
        root=startpos(), searchmoves=(), thread=thread,
        stops=(threading.Event(),), started_at=now - since_start,
    )
    engine._heartbeat = (None if beat_ago is None
                         else (gen + gen_offset, now - beat_ago, beat_chunk_ms))
    before = engine._watchdog_fires
    nxt = engine._watchdog_poll(entry)
    fired = engine._watchdog_fires > before
    return fired, (None if nxt is None else nxt - time.monotonic())


@pytest.fixture
def poll_engine(out):
    del out  # stdout capture only
    gate = _Gate()
    worker = _worker()
    worker.run.side_effect = gate
    engine = _engine(worker)
    engine.dispatch(parse_command("go movetime 600000"))  # a live, unanswered go
    assert gate.entered.wait(5)
    yield engine
    gate.release.set()
    engine.close()


def test_progress_rule_leaves_a_progressing_search_alone(poll_engine) -> None:
    # Past the deadline, last chunk 30 ms ago, chunks of 100 ms: S = 400 ms.
    fired, nxt = _polled(poll_engine, since_start=1.0, deadline_in=-0.1, last_moment_in=10.0,
                         beat_ago=0.03, beat_chunk_ms=100.0)
    assert not fired
    assert nxt == pytest.approx(0.37, abs=0.02)  # looks again when S would run out


def test_progress_rule_fires_on_no_progress_past_the_deadline(poll_engine) -> None:
    fired, _ = _polled(poll_engine, since_start=1.0, deadline_in=-0.1, last_moment_in=10.0,
                       beat_ago=0.45, beat_chunk_ms=100.0)
    assert fired


def test_progress_rule_has_a_300_ms_floor(poll_engine) -> None:
    # Tiny chunks (10 ms) still allow 300 ms without one (OS / GIL stalls).
    fired, nxt = _polled(poll_engine, since_start=1.0, deadline_in=-0.1, last_moment_in=10.0,
                         beat_ago=0.2, beat_chunk_ms=10.0)
    assert not fired
    assert nxt == pytest.approx(0.1, abs=0.02)


def test_progress_rule_waits_for_the_deadline(poll_engine) -> None:
    fired, nxt = _polled(poll_engine, since_start=1.0, deadline_in=0.3, last_moment_in=10.0,
                         beat_ago=5.0, beat_chunk_ms=100.0)
    assert not fired
    assert nxt == pytest.approx(0.3, abs=0.02)


def test_progress_rule_scales_with_the_chunk_time(poll_engine) -> None:
    # 500 ms without a chunk is a stall for 100 ms chunks, not for 200 ms ones.
    fired, _ = _polled(poll_engine, since_start=2.0, deadline_in=-0.1, last_moment_in=10.0,
                       beat_ago=0.5, beat_chunk_ms=200.0)
    assert not fired


def test_progress_rule_ignores_another_gos_heartbeat(poll_engine) -> None:
    # A fresh heartbeat from a parked search's generation is not progress.
    fired, _ = _polled(poll_engine, since_start=2.0, deadline_in=-0.1, last_moment_in=10.0,
                       beat_ago=0.0, beat_chunk_ms=100.0, gen_offset=-1)
    assert fired


def test_before_its_second_chunk_the_previous_searchs_chunk_time_is_used(poll_engine) -> None:
    poll_engine._prev_chunk_ms = 100.0  # S = 400 ms
    fired, _ = _polled(poll_engine, since_start=1.0, deadline_in=-0.1, last_moment_in=10.0,
                       beat_ago=0.45, beat_chunk_ms=None)
    assert fired


def test_with_no_chunk_time_at_all_the_stall_limit_is_1_s(poll_engine) -> None:
    poll_engine._prev_chunk_ms = None
    fired, nxt = _polled(poll_engine, since_start=2.0, deadline_in=-0.1, last_moment_in=10.0,
                         beat_ago=0.6, beat_chunk_ms=None)
    assert not fired
    assert nxt == pytest.approx(0.4, abs=0.02)


def test_before_any_chunk_the_previous_first_chunk_time_is_used(poll_engine) -> None:
    # No heartbeat yet in this search; recent searches took 100 ms to their
    # first chunk: S = 400 ms from the clock start.
    poll_engine._prev_first_chunk_ms = 100.0
    poll_engine._prev_chunk_ms = 5.0  # steady chunks are not the scale here
    fired, nxt = _polled(poll_engine, since_start=0.3, deadline_in=-0.1, last_moment_in=10.0,
                         beat_ago=None, beat_chunk_ms=None)
    assert not fired
    assert nxt == pytest.approx(0.1, abs=0.02)
    fired, _ = _polled(poll_engine, since_start=0.45, deadline_in=-0.1, last_moment_in=10.0,
                       beat_ago=None, beat_chunk_ms=None)
    assert fired


def test_one_quick_search_does_not_shrink_the_scale() -> None:
    assert engine_module._decayed_max(None, 80.0) == 80.0
    assert engine_module._decayed_max(80.0, 20.0) == pytest.approx(72.0)
    assert engine_module._decayed_max(80.0, 120.0) == 120.0


def test_a_pre_ponderhit_heartbeat_of_the_same_go_is_not_progress(poll_engine) -> None:
    # The ponder phase's last chunk (same generation) came 0.45 s ago, before
    # ponderhit 0.35 s ago: the real phase has completed no chunk yet, so the
    # first-chunk scale (400 ms) applies from ponderhit -- not a stall yet.
    poll_engine._prev_first_chunk_ms = 100.0
    fired, _ = _polled(poll_engine, since_start=0.35, deadline_in=-0.1, last_moment_in=10.0,
                       beat_ago=0.45, beat_chunk_ms=100.0)
    assert not fired


def test_the_last_moment_fires_even_on_a_progressing_search(poll_engine) -> None:
    fired, _ = _polled(poll_engine, since_start=1.0, deadline_in=-0.1, last_moment_in=-0.001,
                       beat_ago=0.0, beat_chunk_ms=40.0)
    assert fired


def test_the_next_look_is_never_after_the_last_moment(poll_engine) -> None:
    fired, nxt = _polled(poll_engine, since_start=1.0, deadline_in=-0.1, last_moment_in=0.05,
                         beat_ago=0.0, beat_chunk_ms=400.0)  # S = 1.6 s
    assert not fired
    assert nxt == pytest.approx(0.05, abs=0.02)


def test_a_healthy_short_movetime_search_never_fires(out) -> None:
    """Searches that each spend their whole clock and then finish an in-flight
    batch (20 ms) after the hard stop, as a healthy search on a GPU does: no
    watchdog fire of either rule.

    Timing is chosen so the outcome does not depend on host load: MoveOverheadMs
    150 puts the search deadline at 650 ms and the last moment at 777 ms, so a
    healthy search (done at ~670 ms) has ~107 ms of slack before the last-moment
    rule, and the file-wide stall (CI's 150-340 ms, charged to the go) stays far
    from the queued-go gate (#1897 review: at movetime 280 a 160 ms stall sent
    the go to the gate, unsearched). (With the default overhead 30 the slack is only overhead - the margin - the
    overrun, whatever the movetime, and a loaded host fired the last-moment
    rule by design.) A rule that fired at the search deadline itself -- no
    stall grace, or a last moment at the deadline -- still fires inside the
    20 ms overrun and fails this test. The last-moment margin itself is pinned exactly
    by `test_thresholds_are_the_search_deadline_and_the_budget_minus_the_margin`."""
    worker = _worker()

    def spend_the_clock(board, **kw):
        kw["stop_event"].wait(5)  # the phase timer sets it at the deadline
        time.sleep(0.020)  # the batch already in flight completes
        return _ok(board)

    worker.run.side_effect = spend_the_clock
    engine = _engine(worker, move_overhead_ms=150)
    try:
        for _ in range(10):
            engine.dispatch(parse_command("go movetime 800"))
            thread = engine._search_thread
            assert thread is not None
            thread.join(5)
        assert len(out.bestmoves()) == 10
        assert "no search progress" not in out.text()  # the early rule
        assert engine._watchdog_fires == 0  # either rule (107 ms of slack)
        assert "deadline watchdog" not in out.text()
    finally:
        engine.close()


# -- ordering: exactly one bestmove under both orders of each race -----------


def _armed_go(*, gate: _Gate, go: str = "go movetime 60000"):
    worker = _worker()
    worker.run.side_effect = gate
    engine = _engine(worker)
    engine.dispatch(parse_command(go))
    assert gate.entered.wait(5)
    entry = engine._watchdog.armed
    assert entry is not None
    return engine, entry


def test_watchdog_first_then_the_search_finishes(out) -> None:
    gate = _Gate(result_move="e2e4")
    engine, entry = _armed_go(gate=gate)
    try:
        engine._watchdog_fire(entry)
        assert len(out.bestmoves()) == 1
        gate.release.set()
        _join_all(engine)
        assert len(out.bestmoves()) == 1  # the generation's claim is taken
    finally:
        gate.release.set()
        engine.close()


def test_search_finishes_first_then_the_watchdog(out) -> None:
    gate = _Gate(result_move="e2e4")
    engine, entry = _armed_go(gate=gate)
    try:
        gate.release.set()
        _join_all(engine)
        assert out.bestmoves() == ["e2e4"]
        assert engine._watchdog.armed is None  # disarmed by the emit
        engine._watchdog_fire(entry)  # as if it had already popped the entry
        assert out.bestmoves() == ["e2e4"]
        assert engine._watchdog_fires == 0
    finally:
        engine.close()


def test_stop_first_then_the_watchdog(out, monkeypatch) -> None:
    monkeypatch.setattr(engine_module, "_GO_WAIT_NO_CLOCK_S", 0.02)
    gate = _Gate()
    engine, entry = _armed_go(gate=gate)
    try:
        engine.dispatch(parse_command("stop"))  # parked and answered
        assert len(out.bestmoves()) == 1
        engine._watchdog_fire(entry)
        gate.release.set()
        _join_all(engine)
        assert len(out.bestmoves()) == 1
        assert engine._watchdog_fires == 0
    finally:
        gate.release.set()
        engine.close()


def test_watchdog_first_then_stop(out, monkeypatch) -> None:
    monkeypatch.setattr(engine_module, "_GO_WAIT_NO_CLOCK_S", 0.02)
    gate = _Gate()
    engine, entry = _armed_go(gate=gate)
    try:
        engine._watchdog_fire(entry)
        assert len(out.bestmoves()) == 1
        engine.dispatch(parse_command("stop"))  # parks the stuck search, no answer
        assert len(out.bestmoves()) == 1
        gate.release.set()
        _join_all(engine)
        assert len(out.bestmoves()) == 1
    finally:
        gate.release.set()
        engine.close()


def test_a_newer_go_after_the_watchdog_answered_is_served_normally(out, monkeypatch) -> None:
    """The stuck search becomes an orphan; the next go is answered once."""
    monkeypatch.setattr(engine_module, "_JOIN_TIMEOUT_S", 0.02)
    gate = _Gate()
    engine, entry = _armed_go(gate=gate, go="go movetime 60000")
    try:
        engine._watchdog_fire(entry)
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go movetime 40"))
        moves = out.wait_bestmoves(2)
        assert len(moves) == 2
        board = chess.Board()
        board.push_uci("e2e4")
        _legal(board, moves[1:])
        gate.release.set()
        _join_all(engine)
        assert len(out.bestmoves()) == 2
    finally:
        gate.release.set()
        engine.close()


def test_a_stale_entry_never_answers_a_newer_go(out, monkeypatch) -> None:
    """go 2 arrives while go 1 is still unanswered (its search hung, its
    watchdog not yet due): go 2 gets the busy-worker answer, and go 1's entry
    firing afterwards must not print a second bestmove into that window."""
    monkeypatch.setattr(engine_module, "_JOIN_TIMEOUT_S", 0.02)
    gate = _Gate()
    engine, stale = _armed_go(gate=gate, go="go movetime 60000")
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go movetime 60000"))
        before = out.wait_bestmoves(1)  # go 2's busy-worker answer
        assert len(before) == 1
        engine._watchdog_fire(stale)
        assert out.bestmoves() == before
        assert engine._watchdog_fires == 0
    finally:
        gate.release.set()
        engine.dispatch(parse_command("stop"))
        _join_all(engine)
        engine.close()


def test_stop_arriving_while_the_watchdog_answers(out, monkeypatch) -> None:
    """The watchdog has claimed and is computing its answer when `stop` parks
    the search: park sees the claim and adds nothing; the watchdog's answer
    (from its own board copy, never `_live_go`) still prints. One bestmove."""
    monkeypatch.setattr(engine_module, "_GO_WAIT_NO_CLOCK_S", 0.02)
    gate = _Gate()
    worker = _worker()
    worker.run.side_effect = gate
    clock = _HeldClock()  # a 30 ms deadline: no stall may be charged (#1820)
    engine = _engine(worker, clock=clock)
    in_fallback, finish = threading.Event(), threading.Event()
    real = engine._bestmove_fallback

    def held(*args, **kwargs):
        if threading.current_thread() is engine._watchdog.thread:
            in_fallback.set()
            assert finish.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(engine, "_bestmove_fallback", held)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        clock.hold()
        engine.dispatch(parse_command("go movetime 60"))
        assert in_fallback.wait(5)  # claimed, answer not yet printed
        engine.dispatch(parse_command("stop"))  # parks the search; must not answer
        assert out.bestmoves() == []
        finish.set()
        moves = out.wait_bestmoves(1)
        assert len(moves) == 1
        board = chess.Board()
        board.push_uci("e2e4")
        _legal(board, moves)
        gate.release.set()
        _join_all(engine)
        assert len(out.bestmoves()) == 1
        assert engine._consecutive_search_failures == 1  # the watchdog's answer, once
    finally:
        finish.set()
        gate.release.set()
        engine.close()


def test_after_the_watchdog_answers_the_stuck_search_stays_silent(out) -> None:
    """The owner print is the watchdog's last act; the stuck search's later
    lines (an info line, its own bestmove) never reach stdout."""
    late = threading.Event()

    worker = _worker()

    def run(board, **kw):
        late.wait(10)
        _publish(kw["info_cb"], "a2a3")
        return _ok(board, "a2a4")

    entered = threading.Event()

    def entering_run(board, **kw):
        entered.set()
        return run(board, **kw)

    worker.run.side_effect = entering_run
    # 1500 ms, not 200: a CI-sized stall let the real-clock watchdog answer a
    # 200 ms go before the search was entered (#1897 review).
    engine = _engine(worker)
    try:
        engine.dispatch(parse_command("go movetime 1500"))
        assert len(out.wait_bestmoves(1, timeout=10)) == 1
        # The stuck search is real and the watchdog answered it: there IS late
        # output to suppress (under the queued-go gate there was none).
        assert entered.is_set()
        assert engine._watchdog_fires == 1
        before = out.text()
        late.set()
        _join_all(engine)
        assert out.text() == before
    finally:
        late.set()
        engine.close()


def test_a_reply_only_go_is_never_armed(out, monkeypatch) -> None:
    """A go whose handler raised is answered by the reply-only thread (counted
    once at the go, answered by park if it stalls); the watchdog stays out."""
    worker = _worker()
    engine = _engine(worker)

    def boom() -> None:
        raise RuntimeError("handler fault")

    monkeypatch.setattr(engine, "_note_leaf_tb_inactive", boom)
    try:
        engine.dispatch(parse_command("go movetime 60"))
        assert len(out.wait_bestmoves(1)) == 1
        assert engine._watchdog.armed is None
        assert engine._watchdog.thread is None
        assert engine._consecutive_search_failures == 1
    finally:
        engine.close()


# -- interactions -----------------------------------------------------------


FORCED = "7k/8/8/8/8/8/6q1/7K w - - 0 1"  # Kxg2 is the only legal move


def test_forced_root_healthy_banks_early_and_never_fires(out) -> None:
    """#1265: a forced root banks after its first chunk; the emit disarms."""
    worker = _worker()
    worker.run.side_effect = lambda b, **kw: _ok(b, "h1g2")
    engine = _engine(worker)
    try:
        engine.dispatch(parse_command(f"position fen {FORCED}"))
        engine.dispatch(parse_command("go wtime 60000 btime 60000"))
        assert engine._search_thread is not None
        engine._search_thread.join(5)
        assert out.bestmoves() == ["h1g2"]
        assert engine._watchdog.armed is None
        assert engine._watchdog_fires == 0
    finally:
        engine.close()


def test_forced_root_with_a_hung_evaluator_answers_the_only_move(out) -> None:
    gate = _Gate()
    worker = _worker()
    worker.run.side_effect = gate
    clock = _HeldClock()  # a 30 ms deadline: no stall may be charged (#1820)
    engine = _engine(worker, clock=clock)
    try:
        engine.dispatch(parse_command(f"position fen {FORCED}"))
        clock.hold()
        engine.dispatch(parse_command("go movetime 60"))
        assert out.wait_bestmoves(1) == ["h1g2"]
        assert engine._watchdog_fires == 1
    finally:
        gate.release.set()
        engine.close()


def test_compaction_overrunning_the_clock_is_answered(out) -> None:
    """#1264: the deferred compaction runs inside the worker under this move's
    clock and cannot be interrupted. Within budget the search answers itself;
    an overrun past the deadline is a stall and the watchdog answers."""
    worker = _worker()
    compaction_done = threading.Event()

    def compacting(board, **kw):
        if worker.run.call_count == 1:
            kw["stop_event"].wait(5)  # compaction within budget, then search
            return _ok(board, "e2e4")
        compaction_done.wait(10)  # compaction overruns the whole clock
        return _ok(board, "d2d4")

    worker.run.side_effect = compacting
    # Overhead 150: the in-budget search returns at its 650 ms deadline, 127 ms
    # before the last moment (777 ms), so "no fire" does not depend on host
    # load (with overhead 30 the slack would be 27 ms). 800 ms, not 280: a
    # 160 ms stall sent a 280 ms go to the queued-go gate (#1897 review).
    engine = _engine(worker, move_overhead_ms=150)
    try:
        engine.dispatch(parse_command("go movetime 800"))
        assert engine._search_thread is not None
        engine._search_thread.join(5)
        assert out.bestmoves() == ["e2e4"]
        assert engine._watchdog_fires == 0
        engine.dispatch(parse_command("go movetime 800"))
        moves = out.wait_bestmoves(2)
        assert len(moves) == 2
        assert moves[1] != "d2d4"
        assert engine._watchdog_fires == 1
        compaction_done.set()
        _join_all(engine)
        assert len(out.bestmoves()) == 2
    finally:
        compaction_done.set()
        engine.close()


def test_watchdog_answer_cost_is_far_below_margin(out) -> None:
    """The answer the margin budgets for: a snapshot read and two lines.

    A sub-millisecond wall-clock bound, so it is the best of three attempts: a
    host-load spike is unlikely to hit all three, while an answer that is
    really slow (e.g. one that ran an evaluation) fails every attempt."""
    costs: list[float] = []
    for attempt in range(3):
        gate = _Gate(before=lambda board, kw: _publish(kw["info_cb"], "g1f3"))
        engine, entry = _armed_go(gate=gate)
        try:
            t0 = time.perf_counter()
            engine._watchdog_fire(entry)
            costs.append((time.perf_counter() - t0) * 1000)
            assert out.bestmoves()[attempt] == "g1f3"
        finally:
            gate.release.set()
            engine.close()
        if costs[-1] < engine_module._WATCHDOG_LAST_MOMENT_MS / 2:
            break
    assert min(costs) < engine_module._WATCHDOG_LAST_MOMENT_MS / 2, costs


@pytest.mark.usefixtures("out")
def test_the_watchdog_thread_is_one_and_stops_on_close() -> None:
    worker = _worker()
    worker.run.side_effect = lambda b, **kw: _ok(b)
    engine = _engine(worker)
    for _ in range(5):
        engine.dispatch(parse_command("go movetime 1000"))
        assert engine._search_thread is not None
        engine._search_thread.join(5)
    thread = engine._watchdog.thread
    assert thread is not None
    assert thread.is_alive()
    named = [t for t in threading.enumerate() if t.name == "uci-deadline-watchdog"]
    assert named.count(thread) == 1
    engine.close()
    assert not thread.is_alive()
    # Closed: a later arm is refused rather than restarting the thread.
    engine.dispatch(parse_command("go movetime 1000"))
    if engine._search_thread is not None:
        engine._search_thread.join(5)
    assert engine._watchdog.thread is thread
    assert not thread.is_alive()


def test_watchdog_wake_latency_under_gil_contention_fits_the_last_moment_margin() -> None:
    """The last-moment margin must cover how late the watchdog thread wakes
    while another Python thread holds the GIL (measured here, in-process).

    Judged as the EXCESS over the host's own timer lateness, measured in the
    same trial: a bare thread's timed wait with no GIL hog (`_bare_wake_p99_ms`).
    On a loaded host both p99s grow by the scheduling delay, which no margin in
    this process controls; the watchdog's own part (its wait, the GIL handoff,
    its poll) is what must fit. A trial whose baseline alone fills the margin
    is unread, not failed. Best of three read trials: a load spike is unlikely
    to spoil all three, while a wake-up really coarser than the margin fails
    every one. Answer cost is < 0.5 ms
    (`test_watchdog_answer_cost_is_far_below_margin`)."""
    margin = engine_module._WATCHDOG_LAST_MOMENT_MS
    trials: list[tuple[float, float]] = []
    for _ in range(3):
        baseline = _bare_wake_p99_ms()
        if baseline + 0.5 >= margin:
            trials.append((baseline, float("nan")))  # unread: the host alone fills the margin
            continue
        trials.append((baseline, _wake_latency_p99_ms()))
        if trials[-1][1] - baseline + 0.5 < margin:
            break
    read = [(b, w) for b, w in trials if w == w]
    if not read:
        pytest.skip(f"unread: host timer lateness alone fills the {margin} ms margin "
                    f"(baseline p99s {[round(b, 2) for b, _ in trials]})")
    assert min(w - b for b, w in read) + 0.5 < margin, trials


def _bare_wake_p99_ms(n: int = 100) -> float:
    """p99 lateness (ms) of a bare thread's 5 ms timed `Condition.wait` --
    the watchdog's wait primitive, with no watchdog code and no GIL hog."""
    lateness: list[float] = []
    cond = threading.Condition()

    def sleeper() -> None:
        with cond:
            for _ in range(n):
                target = time.monotonic() + 0.005
                while (remaining := target - time.monotonic()) > 0:
                    cond.wait(remaining)
                lateness.append((time.monotonic() - target) * 1000.0)

    thread = threading.Thread(target=sleeper, daemon=True)
    thread.start()
    thread.join(10)
    assert len(lateness) == n
    lateness.sort()
    return lateness[int(len(lateness) * 0.99) - 1]


def _wake_latency_p99_ms() -> float:
    lateness: list[float] = []
    done = threading.Event()
    n = 100

    def poll(entry):
        lateness.append((time.monotonic() - entry.check_at) * 1000.0)
        if len(lateness) >= n:
            done.set()
        return None

    stop = threading.Event()

    def hog() -> None:
        # Holds the GIL in pure Python half the time, 1 ms at a stretch. (The
        # wake-up waits for the holder's current stretch: measured p99 0.4 ms
        # here, 2.2 ms with 2 ms stretches, 8 ms with a thread that never
        # sleeps -- see the TCEC_SETUP caveat.)
        x = 0
        while not stop.is_set():
            end = time.perf_counter() + 0.001
            while time.perf_counter() < end:
                x += 1
            time.sleep(0.001)

    watchdog = engine_module._DeadlineWatchdog(poll)
    hog_thread = threading.Thread(target=hog, daemon=True)
    hog_thread.start()
    try:
        for i in range(n):
            now = time.monotonic()
            watchdog.arm(engine_module._WatchdogEntry(
                gen=1, check_at=now + 0.005, deadline_at=now, last_moment_at=None, budget_ms=None,
                root=startpos(), searchmoves=(), thread=threading.current_thread(),
                stops=(), started_at=now,
            ))
            deadline = time.monotonic() + 2.0
            while len(lateness) < i + 1 and time.monotonic() < deadline:
                time.sleep(0.001)
        assert done.wait(5)
    finally:
        stop.set()
        hog_thread.join(5)
        watchdog.close()
    lateness.sort()
    return lateness[int(len(lateness) * 0.99) - 1]


_QUIT_WITH_A_WEDGED_DEVICE_DRIVER = r'''
import sys
import threading
from types import SimpleNamespace

import torch

from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.inference_dispatcher import ThreadSafeGPUDispatcher
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.model import ModelConfig, build_model
from chess_anti_engine.uci import __main__ as uci_main
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.search import SearchWorker

torch.set_num_threads(1)


def evaluator():
    cfg = ModelConfig(input_extra_features="v1", embed_dim=16, num_layers=1,
                      num_heads=2, ffn_mult=2.0)
    model = build_model(cfg)
    model.eval()
    return ThreadSafeGPUDispatcher(DirectGPUEvaluator(
        model, device="cpu", max_batch=64, use_amp=False, n_slots=2,
    ))


class NeverReturns:
    """Device whose batch call never returns: it spins in torch (GIL released
    inside each op), the shape that used to abort interpreter finalization."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if not callable(attr) or not name.startswith("evaluate"):
            return attr

        def wedged(*_a, **_k):
            a = torch.ones(64, 64)
            while True:
                a = torch.mm(a, a).clamp_(-1.0, 1.0)

        return wedged


worker = SearchWorker(
    evaluator(), device="cpu",
    gumbel_cfg=GumbelConfig(input_extra_features="v1", simulations=64, add_noise=False),
    chunk_sims=64, )
worker.install_multi_gpu_pucv(
    [evaluator(), NeverReturns(evaluator())], gather=8, as_factories=False,
)
engine = Engine(worker, options=EngineOptions())
engine.warmup_search = lambda: None
sys.argv = ["deepfin", "--checkpoint", "dummy"]
uci_main._pick_device = lambda _device: "cpu"
uci_main._resolve_multi_gpu_startup = lambda *_a: (False, False, False)
uci_main._startup_engine_options = lambda *_a, **_k: SimpleNamespace(
    eval_cache_entries=0, max_batch=1, vl_gather=1, use_multi_gpu_pucv=False,
    search_parallel="pucv", search_walkers=1, leaf_gather=1,
)
uci_main._load_models = lambda *_a: [SimpleNamespace()]
uci_main._make_evaluator_factory = lambda *_a, **_k: lambda *_x, **_y: object()
uci_main._engine_search_kwargs = lambda _args: {}
uci_main._build_engine = lambda **_k: engine
sys.exit(uci_main.main())
'''


def test_quit_with_a_never_returning_device_exits_zero(tmp_path) -> None:
    """Subprocess engine on a cpu,cpu pool whose device 1 never returns from
    its batch call: go is answered, quit exits 0 with the reason printed --
    never the finalization abort (rc 134, "terminate called without an active
    exception") a still-running abandoned worker used to cause."""
    import os
    import subprocess
    import sys

    driver = tmp_path / "driver.py"
    driver.write_text(_QUIT_WITH_A_WEDGED_DEVICE_DRIVER)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = repo + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, str(driver)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, env=env, cwd=str(tmp_path),
    )
    try:
        assert proc.stdin is not None
        assert proc.stdout is not None
        proc.stdin.write("position startpos moves e2e4\ngo movetime 2000\n")
        proc.stdin.flush()
        lines = []
        for line in proc.stdout:
            lines.append(line.rstrip("\n"))
            if line.startswith("bestmove"):
                break
        assert any(ln.startswith("bestmove") for ln in lines), lines
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        rest, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    text = "\n".join(lines) + "\n" + rest
    assert "terminate called" not in err, err
    assert proc.returncode == 0, (proc.returncode, text, err)
    assert "multi-GPU DEGRADED: device #1 stopped answering" in text, text
    assert ("info string quit: a multi-GPU worker is still stuck inside a dropped "
            "device's call; exiting with status 0") in text, text
