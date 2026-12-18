"""Follow-ups to the time-forfeit fixes (#1402): the gaps its final review left.

- The chunk-time model clamps a negative fitted fixed cost to zero.
- An at-once answer's eval is finished by the watchdog's last moment.
- ``go movetime N`` with N too small for a search is answered at once, and a
  searched movetime's deadline is never past the watchdog's last moment.
- A `go` / `ponderhit` starts the move's clock when the stdin reader read it.

No test here reads the host's wall-clock speed: times are injected or the
assertions hold for any elapsed time.
"""
from __future__ import annotations

import inspect
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import chess
import pytest

import chess_anti_engine.uci.__main__ as main_module
import chess_anti_engine.uci.engine as engine_module
import chess_anti_engine.uci.tb_probe_gate as tb_gate_module
from chess_anti_engine.uci.engine import (
    _AT_ONCE_MOVETIME_EVAL_S,
    _CLOCK_EXHAUSTED_EVAL_FLOOR_S,
    _CLOCK_EXHAUSTED_MIN_EVAL_S,
    _GO_WAIT_MAX_SHARE,
    _GO_WAIT_STOP_FLOOR_S,
    _MOVETIME_FINISH_SLACK_MS,
    _WATCHDOG_LAST_MOMENT_MS,
    Engine,
    EngineOptions,
    _at_once_answer_by_ms,
    _fit_movetime_limits,
)
from chess_anti_engine.uci.protocol import (
    CmdGo,
    CmdIsReady,
    CmdPonderHit,
    CmdSetOption,
    GoArgs,
    parse_command,
    stamp_received,
)
from chess_anti_engine.uci.search import SearchResult
from chess_anti_engine.uci.time_manager import _MIN_DEADLINE_MS, Deadline, limits_from_go
from tests.test_uci_time_forfeits import _bare_worker, _feed, _mock_worker, _Out


@pytest.fixture
def out(monkeypatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


# -- the chunk-time model ---------------------------------------------------------


def test_a_negative_fitted_fixed_cost_is_clamped_to_zero() -> None:
    """Chunks timed at exactly ``sims - 40`` ms fit a fixed cost of -40 ms: noise.
    The model then prices every sim at the mean rate (no fixed cost), so a
    small chunk is never predicted faster than its share of the mean."""
    w = _bare_worker(2048)
    _feed(w, [(128, 88.0), (256, 216.0), (512, 472.0), (64, 24.0), (384, 344.0)])
    fitted, fixed, per_sim, mean_s, mean_t = w._chunk_model()
    assert fitted
    assert fixed == 0.0
    assert per_sim == pytest.approx(mean_t / mean_s)
    assert per_sim < 1.0  # the raw fit's slope was exactly 1 ms per sim
    # A 16-sim chunk: 16 x the mean rate (the raw fit said 16 - 40 < 0 ms).
    assert w._predict_chunk_ms(16) == pytest.approx(16 * mean_t / mean_s)
    assert w._sims_for_ms(100.0) == int(100.0 / per_sim)
    # The first chunk of a 300 ms search: half of 300 - 6 (reserve) = 147 ms,
    # ~171 sims at the mean rate (the raw fit: 147 + 40 = 187 sims).
    d = Deadline(deadline_ms=300, now=time.monotonic())
    got = w._time_capped_chunk(8192, d, 0)
    assert abs(got - 147.0 / per_sim) <= 2.0


# -- the at-once answer's eval budget ---------------------------------------------


@pytest.mark.parametrize("clock", range(30, 46))
@pytest.mark.parametrize("elapsed_ms", [0.0, 1.0, 4.0])
def test_an_at_once_answer_is_due_by_the_watchdogs_last_moment(clock, elapsed_ms) -> None:
    overhead = 30
    clock_left = clock - overhead  # what `_move_budget_ms` hands it
    answer_by = _at_once_answer_by_ms(clock_left, elapsed_ms)
    assert answer_by <= clock - overhead - _WATCHDOG_LAST_MOMENT_MS
    # The share rule still binds on a larger clock: at most the floor / 5 %.
    assert _at_once_answer_by_ms(900.0, elapsed_ms) == pytest.approx(elapsed_ms + 45.0)


def test_the_at_once_answer_uses_that_bound_for_its_eval(out, monkeypatch) -> None:
    """`go wtime 45` with MoveOverheadMs 30: 15 ms left, so the answer (and any
    eval behind it) is due 7 ms after `go` whatever the host's speed: the 10 ms
    eval floor would put it at 10 ms or later."""
    worker = _mock_worker()
    engine = Engine(worker, options=EngineOptions())
    due: list[float] = []
    real = engine._clock_exhausted_move

    def spy(root, searchmoves, answer_by_ms, go_received_at, **kw):
        due.append(answer_by_ms)
        assert kw == {"min_eval_s": 0.0}  # a binding clock gets no movetime floor
        return real(root, searchmoves, answer_by_ms, go_received_at, **kw)

    monkeypatch.setattr(engine, "_clock_exhausted_move", spy)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go wtime 45 btime 45"))
        assert len(out.wait_bestmoves(1)) == 1
        assert "clock too short to search" in out.text()
        assert due == [pytest.approx(45 - 30 - _WATCHDOG_LAST_MOMENT_MS)]
        assert worker.run.call_count == 0
    finally:
        engine.close()


# -- go movetime N, N too small to search -------------------------------------------


def _mt_limits(n: int, overhead: int = 30) -> Any:
    args = GoArgs(movetime_ms=n)
    return _fit_movetime_limits(
        args, limits_from_go(args, side_to_move_is_white=True, move_overhead_ms=overhead),
    )


_SLACK = _WATCHDOG_LAST_MOMENT_MS + _MOVETIME_FINISH_SLACK_MS  # 8 + 20 ms


@pytest.mark.parametrize("n", [1, 5, 10, 20, 27, 28, 40, 47])
def test_a_movetime_too_short_to_search_is_answered_at_once(n) -> None:
    limits = _mt_limits(n)
    assert limits.clock_exhausted
    assert limits.deadline_ms == max(0, n - int(_SLACK))
    assert n - _SLACK < _MIN_DEADLINE_MS


@pytest.mark.parametrize("overhead", [0, 5, 30, 100])
@pytest.mark.parametrize("n", [48, 49, 50, 100, 300, 1000])
def test_a_searched_movetime_ends_well_before_the_watchdogs_last_moment(n, overhead) -> None:
    """The watchdog's last moment is ``max(deadline, N - 8)``, and a search
    answers up to a small chunk after its deadline: a deadline at or past
    ``N - 8`` (the 20 ms floor at N < 28, or MoveOverheadMs under 8) made the
    answer land after ``N``, or raced the watchdog for it."""
    limits = _mt_limits(n, overhead)
    assert not limits.clock_exhausted
    assert _MIN_DEADLINE_MS <= limits.deadline_ms <= n - _SLACK
    assert limits.deadline_ms == min(max(_MIN_DEADLINE_MS, n - overhead), int(n - _SLACK))
    # The default MoveOverheadMs (30) already keeps that slack from 50 ms up.
    if overhead == 30 and n >= 50:
        assert limits.deadline_ms == max(_MIN_DEADLINE_MS, n - 30)


@pytest.mark.parametrize(("go", "overhead", "fitted"), [
    ("go movetime 40", 30, True), ("go movetime 100", 0, True), ("go movetime 100", 30, False),
])
def test_the_go_wait_is_sized_from_the_fitted_movetime_deadline(go, overhead, fitted) -> None:
    """The bounded wait for a still-running search is a share of the deadline
    the `go` will really get: 12 ms for `movetime 40` (answered at once), not
    the unfitted 20 ms floor; 72 ms, not 100, for `movetime 100` with no
    overhead. At the default overhead from 48 ms up the fit changes nothing."""
    engine = Engine(_mock_worker(), options=EngineOptions(move_overhead_ms=overhead))
    try:
        cmd = parse_command(go)
        assert isinstance(cmd, CmdGo)
        deadline_ms = _mt_limits(cmd.args.movetime_ms or 0, overhead).deadline_ms
        deadline_s = deadline_ms / 1000.0
        floor_s = min(engine_module._GO_WAIT_MIN_S, engine_module._GO_WAIT_MAX_SHARE * deadline_s)
        expect = min(engine_module._JOIN_TIMEOUT_S,
                     max(floor_s, engine_module._GO_WAIT_FRACTION * deadline_s))
        assert engine._go_wait_budget_s(cmd) == pytest.approx(expect)
        unfitted = limits_from_go(cmd.args, side_to_move_is_white=True, move_overhead_ms=overhead)
        assert (unfitted.deadline_ms != deadline_ms) is fitted
    finally:
        engine.close()


def test_other_bounds_are_not_movetime_fitted() -> None:
    for args in (GoArgs(wtime_ms=40, btime_ms=40), GoArgs(nodes=64), GoArgs(infinite=True),
                 GoArgs(movetime_ms=5, ponder=True)):
        limits = limits_from_go(args, side_to_move_is_white=True, move_overhead_ms=30)
        assert _fit_movetime_limits(args, limits) is limits


# Each at-once tier offers a different legal reply to 1. e4; a tier set to None
# has nothing to offer, so the next one answers.
_TIER_MOVES = {"mate_in_one": "a7a6", "tablebase": "b8c6", "tree": "e7e5", "prev_tree": "c7c5",
               "root_policy": "d7d5", "fresh_root_eval": "g8f6"}


@pytest.mark.parametrize(("offered", "expect"), [
    (("mate_in_one", "tablebase", "tree", "prev_tree", "root_policy", "fresh_root_eval"),
     "mate_in_one"),
    (("mate_in_one", "tablebase"), "mate_in_one"),
    (("tablebase", "tree", "prev_tree", "root_policy", "fresh_root_eval"), "tablebase"),
    (("tablebase", "fresh_root_eval"), "tablebase"),
    (("tree", "prev_tree", "root_policy", "fresh_root_eval"), "tree"),
    (("prev_tree", "root_policy", "fresh_root_eval"), "prev_tree"),
    (("root_policy", "fresh_root_eval"), "root_policy"),
    (("tree", "root_policy"), "tree"),
])
def test_an_at_once_answer_takes_the_first_tier_that_has_a_move(
    out, monkeypatch, offered: tuple[str, ...], expect: str,
) -> None:
    """The at-once tiers are cheapest-and-best first: a mate in one, then the
    root tablebase's exact move -- a search's own first two answers, in its
    order (#1749) -- the reused tree's most-visited move, the previous
    tree's choice, the cached root prior, a fresh eval. With several tiers
    answering at once (different moves), the earliest wins -- a searched tree
    is never overridden by its own prior, nor the table by a tree."""
    worker = _mock_worker()
    readers = {"mate_in_one": worker.mate_in_one_bestmove,
               "tablebase": worker.tablebase_root_bestmove,
               "tree": worker.tree_root_bestmove, "prev_tree": worker.reply_book_bestmove,
               "root_policy": worker.root_policy_bestmove}
    for tier, reader in readers.items():
        reader.return_value = _TIER_MOVES[tier] if tier in offered else None
    engine = Engine(worker, options=EngineOptions())
    fresh = _TIER_MOVES["fresh_root_eval"] if "fresh_root_eval" in offered else None
    monkeypatch.setattr(engine, "_bounded_fresh_eval", lambda *_a: fresh)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go movetime 5"))
        assert out.wait_bestmoves(1) == [_TIER_MOVES[expect]], out.text()
        assert f"source={expect} " in out.text()
        assert worker.run.call_count == 0
    finally:
        engine.close()


_KRK = "7k/8/8/8/8/8/8/KR6 w - - 0 1"
# KRvK with history: c2d2 (DTZ-best) lets Black's f5e5 repeat the start a third time.
_KRK_REPEAT = "8/8/8/4k3/8/8/3K4/3R4 w - - 0 1 moves d2e2 e5f6 e2d2 f6e5 d2c2 e5f5"


@pytest.mark.parametrize(("position", "go", "best", "source"), [
    # b1g1 is the fastest win (DTZ 19); among the searchmoves it is b1b7 (21).
    (_KRK, "go wtime 10 btime 10", "b1g1", "tablebase"),
    (_KRK, "go wtime 10 btime 10 searchmoves b1b2 b1b7 a1a2", "b1b7", "tablebase"),
    # KQvKP with a mate in one: the table's DTZ move is h5h6; a search mates
    # first, and so must the gate (review E, F-1).
    ("8/8/7p/7Q/8/6K1/8/6k1 w - - 0 1", "go wtime 10 btime 10", "h5d1", "mate_in_one"),
    # The mate tier honours searchmoves: the first mate overall (b4a5) is not
    # allowed, b4a3 is; without the restriction the tier offers b4a5, the
    # gate rejects it and the table plays b4b5, a slower win (review E).
    ("8/8/8/1p6/1Q6/8/8/k1K5 w - - 0 1", "go wtime 10 btime 10 searchmoves b4a3 b4b5", "b4a3",
     "mate_in_one"),
    # c2d2 and c2b2 tie on DTZ and c2d2 comes first, but it lets Black repeat
    # the start a third time: the table answers c2b2 (review E, F-2, under
    # #1748's rule; before #1748 the guard declined and first_legal answered).
    (_KRK_REPEAT, "go wtime 10 btime 10 searchmoves c2b2 c2d2", "c2b2", "tablebase"),
])
def test_a_clock_exhausted_go_on_a_tablebase_root_plays_the_table_move(
    out, position: str, go: str, best: str, source: str,
) -> None:
    """#1749: the at-once gate (no time to search) runs before the worker, so
    the root tablebase shortcut never ran: a tablebase root it caught was
    answered from a tree, the prior, a fresh eval or the first legal move
    (review D: `e2b5` on a won 6-man root at 10 s + 0.1 s). The gate now asks
    what a search asks first, in its order: a mate in one, then the table,
    with `searchmoves` and the table's threefold rule (#1748) honoured."""
    from tests.test_uci_compliance_p2 import _smoke_syzygy, _tiny_worker

    path = _smoke_syzygy()
    if path is None:
        pytest.skip("3-4 man smoke Syzygy set (data/syzygy_3-4man) not present")
    worker = _tiny_worker()
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value=str(path)))
        engine.dispatch(parse_command(f"position fen {position}"))
        engine.dispatch(parse_command(go))
        assert out.wait_bestmoves(1) == [best], out.text()
        assert "clock too short to search" in out.text()
        assert f"source={source} move={best}" in out.text()
    finally:
        engine.close()
        worker.close()


@pytest.mark.parametrize("n", [5, 47])
def test_the_engine_answers_a_tiny_movetime_without_searching(out, n) -> None:
    worker = _mock_worker()
    worker.tree_root_bestmove.return_value = "e7e5"
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command(f"go movetime {n}"))
        assert out.wait_bestmoves(1) == ["e7e5"], out.text()
        assert f"movetime too short to search: movetime {n} ms" in out.text()
        assert "source=tree" in out.text()
        assert worker.run.call_count == 0
        assert engine._watchdog.armed is None
        assert engine.bestmove_fallback_used == 0
        assert worker.fresh_root_policy_bestmove.call_count == 0
    finally:
        engine.close()


def test_a_movetime_just_long_enough_is_searched_to_its_fitted_deadline(out) -> None:
    worker = _mock_worker()
    seen: list[int | None] = []

    def run(_board, **kw):
        d = kw["deadline"]
        seen.append(round((d._deadline_s - d._start) * 1000.0))
        return SearchResult("e7e5", None, 16, ("e7e5",), 0)

    worker.run.side_effect = run
    # The engine's clock, held: the 32 ms deadline leaves 12 ms before the
    # queued-go gate answers at once, and a host pause inside the handler
    # took 256-289 ms of it on CI (the go "waited" there, unsearched). An
    # hour ahead of the real clock, which the watchdog and the search's own
    # deadline read: neither comes due while the host is slow.
    clock = _FakeClock()
    clock.advance(3600.0)
    engine = Engine(worker, options=EngineOptions(move_overhead_ms=0), clock=clock)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        engine.dispatch(parse_command("go movetime 60"))
        assert out.wait_bestmoves(1) == ["e7e5"], out.text()
        # MoveOverheadMs 0 asked for a 60 ms search, past the 52 ms last moment.
        assert seen == [60 - int(_SLACK)]
    finally:
        engine.close()


# -- the clock starts when the line is read -------------------------------------------


def test_go_and_ponderhit_are_stamped_and_nothing_else() -> None:
    go = parse_command("go movetime 100")
    assert isinstance(go, CmdGo)
    assert go.received_at is None
    stamped = stamp_received(go, 12.5)
    assert isinstance(stamped, CmdGo)
    assert stamped.received_at == 12.5
    assert stamped == go  # the stamp is not part of the command's identity
    hit = stamp_received(parse_command("ponderhit"), 3.0)
    assert isinstance(hit, CmdPonderHit)
    assert hit.received_at == 3.0
    ready = parse_command("isready")
    assert stamp_received(ready, 3.0) is ready
    assert isinstance(ready, CmdIsReady)


def test_the_stdin_reader_stamps_each_line_when_read(monkeypatch) -> None:
    ticks = iter([10.0, 20.0, 30.0])
    monkeypatch.setattr(main_module, "_receipt_clock", lambda: next(ticks))
    got = list(main_module._received_lines(iter(["isready\n", "go nodes 1\n", "ponderhit\n"])))
    assert got == [("isready\n", 10.0), ("go nodes 1\n", 20.0), ("ponderhit\n", 30.0)]


def test_the_main_loop_dispatches_stamped_commands(monkeypatch) -> None:
    """Through the real `main` loop: the `go` and `ponderhit` the engine
    receives carry their clock origin -- when the reader read them, or when
    the engine became ready if that was later (`_clock_origin`). The reader and
    the builder both read the clock, from their own threads, so the exact ticks
    are not fixed; the origin is one of them, after readiness, in order."""
    got: list[Any] = []

    class _Engine:
        quit_requested = False
        exit_code = 0

        def warmup_search(self) -> None:
            pass

        def dispatch(self, cmd: Any) -> None:
            got.append(cmd)

        def close(self) -> None:
            pass

    ticks = iter(float(i) for i in range(100, 200))
    tick_lock = threading.Lock()
    drawn: list[float] = []

    def clock() -> float:
        with tick_lock:
            drawn.append(next(ticks))
            return drawn[-1]

    monkeypatch.setattr(main_module, "_receipt_clock", clock)
    monkeypatch.setattr(main_module, "_load_models", lambda *_a, **_kw: [SimpleNamespace()])
    monkeypatch.setattr(main_module, "_make_evaluator_factory",
                        lambda *_a, **_kw: lambda *_a, **_kw: None)
    monkeypatch.setattr(main_module, "_build_engine", lambda **_kw: _Engine())
    monkeypatch.setattr(main_module.sys, "argv",
                        ["deepfin", "--checkpoint", "fake.pt", "--device", "cpu"])
    monkeypatch.setattr(main_module.sys, "stdin",
                        iter(["isready\n", "go ponder movetime 50\n", "ponderhit\n", "quit\n"]))
    assert main_module.main() == 0
    gos = [c for c in got if isinstance(c, CmdGo)]
    hits = [c for c in got if isinstance(c, CmdPonderHit)]
    assert len(gos) == 1
    assert len(hits) == 1
    go_at, hit_at = gos[0].received_at, hits[0].received_at
    assert go_at is not None
    assert hit_at is not None
    assert go_at in drawn
    assert hit_at in drawn
    assert go_at < hit_at


def test_a_ponderhit_clock_starts_when_it_was_read(out) -> None:
    """A ponderhit read 30 s before its handler ran. The real phase's clock
    started then: with the search held inside its ponder chunk, the deadline
    watchdog answers at once, 30 s into the move. Counted from the handler,
    a 60 s clock's deadline would be seconds away and nothing would answer."""
    gate_entered, gate_release = threading.Event(), threading.Event()

    def ponder_run(*_args: Any, **_kw: Any) -> SearchResult:
        gate_entered.set()
        assert gate_release.wait(30)
        return SearchResult("e7e5", None, 16, ("e7e5",), 0)

    worker = _mock_worker()
    worker.run.side_effect = ponder_run
    engine = Engine(worker, options=EngineOptions(ponder=True))
    armed: list[float] = []
    real_arm = engine._arm_watchdog

    def spy_arm(gen, **kw):
        armed.append(kw["started_at"])
        return real_arm(gen, **kw)

    engine._arm_watchdog = spy_arm  # type: ignore[method-assign]
    try:
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5"))
        engine.dispatch(parse_command("go ponder wtime 60000 btime 60000 winc 1000 binc 1000"))
        assert gate_entered.wait(5)
        read_at = time.monotonic() - 30.0
        engine.dispatch(stamp_received(parse_command("ponderhit"), read_at))
        assert engine._ponderhit_at == read_at
        assert armed == [read_at]
        # The search is still held: only the watchdog can answer.
        assert len(out.wait_bestmoves(1, timeout=5)) == 1, out.text()
        line = next(ln for ln in out.text().splitlines() if "deadline watchdog" in ln)
        assert int(line.split(" ms into a clocked move")[0].rsplit(" ", 1)[1]) >= 30000
    finally:
        gate_release.set()
        engine.close()


def test_a_go_clock_starts_when_it_was_read(out) -> None:
    worker = _mock_worker()
    seen: list[float] = []

    def run(_board, **kw):
        seen.append(kw["deadline"]._start)
        return SearchResult("e7e5", None, 16, ("e7e5",), 0)

    worker.run.side_effect = run
    engine = Engine(worker, options=EngineOptions())
    armed: list[float] = []
    real_arm = engine._arm_watchdog

    def spy_arm(gen, **kw):
        armed.append(kw["started_at"])
        return real_arm(gen, **kw)

    engine._arm_watchdog = spy_arm  # type: ignore[method-assign]
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        read_at = time.monotonic() - 0.05
        engine.dispatch(stamp_received(parse_command("go movetime 60000"), read_at))
        assert out.wait_bestmoves(1) == ["e7e5"], out.text()
        assert engine._go_received_at == read_at
        assert armed == [read_at]
        assert seen == [read_at]  # the search's own deadline counts from it too
        # A stamp from the future (a clock mix-up) never moves the origin past now.
        later = time.monotonic() + 60.0
        engine.dispatch(stamp_received(parse_command("go movetime 60000"), later))
        assert out.wait_bestmoves(2)[1] == "e7e5"
        assert engine._go_received_at is not None
        assert engine._go_received_at < later
    finally:
        engine.close()



# -- the clock origin: arrival, or readiness for a line that came before it -------


def test_the_clock_origin_is_arrival_or_readiness_whichever_is_later() -> None:
    assert main_module._clock_origin(5.0, None) == 5.0
    assert main_module._clock_origin(5.0, 9.0) == 9.0  # arrived during the model load
    assert main_module._clock_origin(12.0, 9.0) == 12.0


def test_a_go_whose_wait_left_no_time_to_search_is_answered_at_once(out) -> None:
    """A `go movetime 1000` that arrived 0.99 s before its handler ran (queued
    behind earlier commands): less than the minimum search is left of its
    deadline, so it is answered at once, without starting a search the
    watchdog would answer unsearched."""
    worker = _mock_worker()
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command("position startpos"))
        go = stamp_received(parse_command("go movetime 1000"), time.monotonic() - 0.99)
        engine.dispatch(go)
        assert len(out.wait_bestmoves(1)) == 1
        assert "behind earlier commands" in out.text()
        assert "deadline watchdog answers unsearched" not in out.text()
        assert worker.run.call_count == 0
    finally:
        engine.close()


def test_a_go_that_waited_less_than_its_budget_still_searches(out) -> None:
    worker = _mock_worker()
    worker.run.return_value = SearchResult("e2e4", None, 16, ("e2e4",), 0)
    # The engine's clock, held: 300 ms waited, exactly, however long the
    # host takes between the stamp and the handler (and an hour ahead of the
    # real clock the watchdog reads, so that never comes due either).
    clock = _FakeClock()
    clock.advance(3600.0)
    engine = Engine(worker, options=EngineOptions(), clock=clock)
    try:
        engine.dispatch(parse_command("position startpos"))
        go = stamp_received(parse_command("go movetime 1000"), clock() - 0.3)
        engine.dispatch(go)
        assert len(out.wait_bestmoves(1)) == 1
        assert "behind earlier commands" not in out.text()
        assert worker.run.call_count >= 1
    finally:
        engine.close()



class _TimedOut:
    """Captured stdout that also records when each line was written."""

    def __init__(self) -> None:
        self.stamps: list[tuple[float, str]] = []
        self._cond = threading.Condition()

    def write(self, s: str) -> int:
        now = time.monotonic()
        with self._cond:
            self.stamps.extend((now, ln) for ln in s.splitlines() if ln)
            self._cond.notify_all()
        return len(s)

    def flush(self) -> None:
        pass

    def wait_bestmove_after(self, n0: int, timeout: float = 10.0) -> tuple[float, str] | None:
        with self._cond:
            self._cond.wait_for(
                lambda: any(ln.startswith("bestmove ") for _, ln in self.stamps[n0:]), timeout,
            )
            hits = [(t, ln) for t, ln in self.stamps[n0:] if ln.startswith("bestmove ")]
            return hits[0] if hits else None

    def text(self) -> str:
        with self._cond:
            return "\n".join(ln for _, ln in self.stamps)


@pytest.fixture
def timed_out(monkeypatch) -> _TimedOut:
    capture = _TimedOut()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


@pytest.mark.parametrize("age_ms", [900, 930, 945])
def test_an_aged_go_behind_a_late_stopping_search_answers_within_its_movetime(
    timed_out, monkeypatch, age_ms,
) -> None:
    """A live `go infinite` whose search honours stop late, then a `go movetime
    1000` stamped 900-945 ms before its handler ran. The wait for the old
    search is sized from what is LEFT of the 970 ms deadline, so it ends at
    least the 20 ms minimum search before that deadline (950 ms), or is not
    taken at all when nothing would be left; the old search is parked
    (silenced) and this `go` answered from the busy-worker fallback: never
    the watchdog, never the old search's move, no new search started. Before,
    the wait was sized from the full deadline (100 ms) and these answered at
    0.997-1.046 s.

    Read from the engine's own decisions, on its clock: the wait it asks for
    and the bounded waits of the fallback behind it (the table probe; no
    eval), each charged in full. The old search is held until the answer is
    out, so every wait runs to its end whatever the host's speed (#1825 and
    later: the wall-clock form answered at 1.0-1.14 s on a loaded CI host)."""
    worker = _mock_worker()
    entered, release = threading.Event(), threading.Event()
    calls = [0]

    def run(_board, *, stop_event, **_kw):
        calls[0] += 1
        if calls[0] == 1:
            entered.set()
            stop_event.wait(30)
            release.wait(30)  # honours stop late: after the aged go's answer
            return SearchResult("e2e4", None, 16, ("e2e4",), 0)
        return SearchResult("e7e5", None, 16, ("e7e5",), 0)

    worker.run.side_effect = run
    clock = _FakeClock()
    engine = Engine(worker, options=EngineOptions(), clock=clock)
    try:
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go infinite"))
        assert entered.wait(5)
        engine.dispatch(parse_command("position startpos moves e2e4"))
        n0 = len(timed_out.stamps)
        age_s = age_ms / 1000.0
        origin = clock() - age_s
        waits = _charge_the_go_wait(engine, monkeypatch, clock)
        joins = _spy_joins(monkeypatch)
        event_waits = _spy_event_waits(monkeypatch)
        real_unsearched = engine._unsearched_move
        fallbacks: list[tuple[float | None, bool, float]] = []

        def unsearched(root, searchmoves, *, tb_timeout_s, live_tree, fresh_eval):
            fallbacks.append((tb_timeout_s, fresh_eval is not None, clock() - origin))
            return real_unsearched(root, searchmoves, tb_timeout_s=tb_timeout_s,
                                   live_tree=live_tree, fresh_eval=fresh_eval)

        monkeypatch.setattr(engine, "_unsearched_move", unsearched)
        engine.dispatch(stamp_received(parse_command("go movetime 1000"), origin))
        hit = timed_out.wait_bestmove_after(n0)
        assert hit is not None
        # The wait: none, or one that ends a minimum search before the deadline.
        deadline_s = (_mt_limits(1000).deadline_ms or 0) / 1000.0
        assert deadline_s == 0.970
        assert len(waits) == 1
        assert waits[0] >= 0.0
        if waits[0] > 0.0:
            assert age_s + waits[0] <= deadline_s - _MIN_DEADLINE_MS / 1000.0 + 1e-9
        # ... and the join itself is given no more than that budget.
        assert len(joins) == 1
        assert joins[0] <= waits[0] + 1e-6
        # The answer behind it: no eval (the worker is busy), a bounded table
        # probe, and all of it inside the movetime.
        assert len(fallbacks) == 1
        tb_timeout_s, has_eval, started_s = fallbacks[0]
        assert not has_eval
        assert tb_timeout_s is not None
        assert started_s == pytest.approx(age_s + waits[0], abs=1e-9)
        assert started_s + tb_timeout_s < 1.0
        # The probe's real wait is given exactly that bound (none at zero).
        assert _waits_in(event_waits, "_bounded_tb_probe") == (
            [pytest.approx(tb_timeout_s, abs=1e-9)] if tb_timeout_s > 0.0 else [])
        assert _waits_in(event_waits, "_bounded_fresh_eval") == []
        move = hit[1].split()[1]
        board = chess.Board()
        board.push_uci("e2e4")
        assert chess.Move.from_uci(move) in board.legal_moves
        parked = list(engine._orphan_threads)
        assert len(parked) == 1
        release.set()  # the parked search returns
        parked[0].join(10.0)
        assert not parked[0].is_alive()
        text = timed_out.text()
        assert "deadline watchdog answers unsearched" not in text
        assert sum(ln.startswith("bestmove ") for _, ln in timed_out.stamps[n0:]) == 1
        assert calls[0] == 1  # no search started for the aged go
    finally:
        release.set()
        engine.close()


@pytest.mark.parametrize(("age_s", "expect_s"), [
    (0.3, 0.1), (0.9, 0.0175), (0.93, 0.01), (0.935, 0.01), (0.945, 0.0), (0.96, 0.0),
])
def test_the_go_wait_is_sized_from_what_is_left_after_the_gos_age(age_s, expect_s) -> None:
    """`go movetime 1000` (970 ms deadline at the default overhead): the wait
    for a live search is a share of the deadline less the go's age, floored at
    10 ms (the share is 8.75 ms at 35 ms left), and zero once even that floor would leave under the 20 ms minimum
    search (park at once)."""
    engine = Engine(_mock_worker(), options=EngineOptions())
    try:
        cmd = parse_command("go movetime 1000")
        assert isinstance(cmd, CmdGo)
        assert engine._go_wait_budget_s(cmd, age_s=age_s) == pytest.approx(expect_s, abs=1e-9)
    finally:
        engine.close()


def test_the_queued_check_counts_time_spent_after_the_wait(timed_out, monkeypatch) -> None:
    """The at-once check is taken after the join AND the tree sync: a `go`
    with room for a search at handler entry (930 ms of a 970 ms deadline)
    whose tree sync then takes 50 ms is answered at once, not searched."""
    worker = _mock_worker()
    worker.run.return_value = SearchResult("e2e4", None, 16, ("e2e4",), 0)
    engine = Engine(worker, options=EngineOptions())
    real_sync = engine._sync_tree_root

    def slow_sync(moves):
        time.sleep(0.05)
        return real_sync(moves)

    monkeypatch.setattr(engine, "_sync_tree_root", slow_sync)
    try:
        engine.dispatch(parse_command("position startpos"))
        n0 = len(timed_out.stamps)
        engine.dispatch(stamp_received(parse_command("go movetime 1000"), time.monotonic() - 0.93))
        assert timed_out.wait_bestmove_after(n0) is not None
        assert "behind earlier commands" in timed_out.text()
        assert worker.run.call_count == 0
    finally:
        engine.close()


@pytest.mark.parametrize(("go", "age_s"), [
    ("go nodes 100", 10.0), ("go depth 3", 10.0), ("go infinite", 10.0), ("go ponder", 10.0),
    ("go mate 2", 10.0), ("go mate 2", 59.99), ("go mate 2", 61.0),
])
def test_a_go_with_no_clock_searches_however_long_it_queued(timed_out, go, age_s) -> None:
    """The queued-go floor is a clock rule: a `go` with no GUI clock (a work
    bound, `infinite`, `ponder`, `mate`) stamped long ago still searches -- a
    bare `go mate N` too, past its 60 s implicit safety cap, which is not a GUI
    clock (`SearchLimits.implicit_cap`)."""
    worker = _mock_worker()
    worker.run.return_value = SearchResult("e7e5", None, 16, ("e7e5",), 0)
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        n0 = len(timed_out.stamps)
        engine.dispatch(stamp_received(parse_command(go), time.monotonic() - age_s))
        end = time.monotonic() + 5.0
        while worker.run.call_count == 0 and time.monotonic() < end:
            time.sleep(0.005)
        if go in ("go infinite", "go ponder"):
            engine.dispatch(parse_command("stop"))
        assert timed_out.wait_bestmove_after(n0) is not None
        assert worker.run.call_count >= 1
        assert "behind earlier commands" not in timed_out.text()
    finally:
        engine.close()


class _FakeClock:
    """`Engine(clock=...)` for the at-once rule (#1645): reads a fixed time
    that moves only on `advance`, anchored to the real monotonic clock (the
    go's origin also reaches the search thread, which reads the real one)."""

    def __init__(self) -> None:
        self.now = time.monotonic()

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _charge_the_go_wait(engine: Engine, monkeypatch, clock: _FakeClock) -> list[float]:
    """Record the budget of each bounded `_wait_for_search` (a go's) and, when
    the wait ran out (the search was parked), charge all of it to the engine's
    clock -- as the join really took it, without reading the host's."""
    real_wait = engine._wait_for_search
    waits: list[float] = []

    def wait(**kw):
        timeout_s = kw.get("timeout_s")
        if timeout_s is None:
            return real_wait(**kw)
        waits.append(float(timeout_s))
        try:
            return real_wait(**kw)
        except engine_module.SearchNotQuiescent:
            clock.advance(float(timeout_s))
            raise

    monkeypatch.setattr(engine, "_wait_for_search", wait)
    return waits


def _spy_joins(monkeypatch) -> list[float]:
    """What each join of `_wait_for_search` is really given: the time from the
    call to the end it was handed (`_join_until`, the blocking primitive). A
    budget the engine decided on but did not pass down -- a floor, an end
    moved later -- shows here. Read at the call, so a slow host can only make
    a reading smaller, never larger."""
    real_join = engine_module._join_until
    given: list[float] = []

    def join_until(thread, end, probe, stats=None):
        given.append(end - time.monotonic())
        return real_join(thread, end, probe, stats)

    monkeypatch.setattr(engine_module, "_join_until", join_until)
    return given


def _spy_event_waits(monkeypatch) -> list[tuple[str, float | None]]:
    """``(calling function, timeout)`` of every `Event.wait` on an event the
    engine module creates from here on: the timeout the fresh eval's and the
    bounded table probe's real waits are given (`_bounded_fresh_eval`,
    `_bounded_tb_probe`), not the budget computed for them. Only the engine
    module's view of `threading` is replaced (and the probe gate's, which
    makes the table probe's event); every other name in it is the real one."""
    seen: list[tuple[str, float | None]] = []

    class RecordingEvent(threading.Event):
        def wait(self, timeout: float | None = None) -> bool:
            seen.append((sys._getframe(1).f_code.co_name, timeout))
            return super().wait(timeout)

    names = {k: v for k, v in vars(threading).items() if not k.startswith("__")}
    recording = SimpleNamespace(**{**names, "Event": RecordingEvent})
    monkeypatch.setattr(engine_module, "threading", recording)
    monkeypatch.setattr(tb_gate_module, "threading", recording)
    return seen


def _waits_in(seen: list[tuple[str, float | None]], function: str) -> list[float | None]:
    return [timeout for name, timeout in list(seen) if name == function]


def _net_on_the_engines_budget(engine: Engine, monkeypatch, takes_s: float = 0.0) -> list[float]:
    """The one fresh root eval as the engine budgets it, with no helper thread
    to schedule: a net whose eval takes ``takes_s`` answers (the worker's
    `fresh_root_policy_bestmove`) when the budget the engine gave it covers
    that, and is given up on (None, as after a time-out) when it does not.
    Returns the budgets asked for. `_bounded_fresh_eval` itself -- the helper
    thread and the time-out its real wait is given -- is exercised by the
    tests that keep it (`_spy_event_waits`): the movetime floor and the
    side-clock cap each have one."""
    budgets: list[float] = []

    def bounded(root, searchmoves, budget_s):
        budgets.append(float(budget_s))
        if budget_s < takes_s:
            return None
        return engine._worker.fresh_root_policy_bestmove(root.copy(), searchmoves=searchmoves)

    monkeypatch.setattr(engine, "_bounded_fresh_eval", bounded)
    return budgets


@pytest.mark.parametrize(("waited_ms", "at_once"), [(0.0, False), (1.5, True)])
def test_a_go_that_never_waited_is_not_tipped_by_its_own_setup(
    timed_out, monkeypatch, waited_ms: float, at_once: bool,
) -> None:
    """The at-once rule is for a `go` that WAITED. `go movetime 52` with no
    overhead fits a 24 ms deadline; a fresh `go` whose tree sync takes 10 ms
    (its own setup, not a queue) still searches. Waiting 1.5 ms before the
    handler (whole ms: 1) then the same 10 ms sync leaves 13 ms, under the
    20 ms minimum search: answered at once. On the engine's own clock, so the
    host's load cannot add a millisecond of wait (#1645: it did, 2 in 400 runs
    under 16 busy loops)."""
    worker = _mock_worker()
    worker.run.return_value = SearchResult("e2e4", None, 16, ("e2e4",), 0)
    clock = _FakeClock()
    engine = Engine(worker, options=EngineOptions(move_overhead_ms=0), clock=clock)
    real_sync = engine._sync_tree_root

    def slow_sync(moves):
        clock.advance(0.010)
        return real_sync(moves)

    monkeypatch.setattr(engine, "_sync_tree_root", slow_sync)
    try:
        assert _mt_limits(52, 0).deadline_ms == 24
        engine.dispatch(parse_command("position startpos"))
        n0 = len(timed_out.stamps)
        go = stamp_received(parse_command("go movetime 52"), clock())
        clock.advance(waited_ms / 1000.0)
        engine.dispatch(go)
        assert timed_out.wait_bestmove_after(n0) is not None
        assert ("behind earlier commands" in timed_out.text()) is at_once
        assert (worker.run.call_count == 0) is at_once
    finally:
        engine.close()


def test_the_go_path_reads_only_the_engines_clock() -> None:
    """#1645: every clock read the at-once rule and its budgets compare with
    the go's receipt goes through `Engine._clock` -- a raw `time.monotonic()`
    added there would mix two clocks under a fake one. Production's clock is
    `time.monotonic` itself."""
    for fn in (Engine._handle_go, Engine._answer_clock_exhausted,
               Engine._clock_exhausted_move, Engine._failed_go_fresh_eval_budget_s):
        source = inspect.getsource(fn)
        assert "time.monotonic(" not in source, fn.__name__
        assert "self._clock()" in source, fn.__name__
    # The wait budget takes the go's age as an argument; it reads no clock.
    assert "time.monotonic(" not in inspect.getsource(Engine._go_wait_budget_s)
    # The receipt passes the engine's reading: without it `_receipt_time`
    # falls back to `time.monotonic()` (#1715 review, G1).
    assert "_receipt_time(cmd.received_at, self._clock())" in inspect.getsource(Engine._handle_go)
    assert inspect.signature(Engine).parameters["clock"].default is time.monotonic


def test_an_unstamped_gos_receipt_is_the_engines_clock(timed_out) -> None:
    """#1715 review (G1): a `go` with no receipt stamp starts its clock at the
    engine's reading, not at `time.monotonic()`. The fake here is deliberately
    NOT anchored (1000 s behind the real clock), so the two cannot agree; the
    go has no clock limit, so nothing else reads the origin."""
    worker = _mock_worker()
    worker.run.return_value = SearchResult("e2e4", None, 16, ("e2e4",), 0)
    clock = _FakeClock()
    clock.advance(-1000.0)
    engine = Engine(worker, options=EngineOptions(), clock=clock)
    try:
        engine.dispatch(parse_command("position startpos"))
        n0 = len(timed_out.stamps)
        engine.dispatch(parse_command("go nodes 100"))
        assert timed_out.wait_bestmove_after(n0) is not None
        assert engine._go_received_at == clock.now
    finally:
        engine.close()


_GO_1726 = "go wtime 1864 btime 1843 winc 20 binc 20"  # #1726's go, MoveOverheadMs 30


def _engine_behind_an_answered_search(
    timed_out, monkeypatch, *, exits_on_stop: bool,
) -> tuple[Engine, Any, _FakeClock, threading.Event, list[float]]:
    """#1726: an engine whose first go (white, startpos) has printed its
    bestmove while its search thread is still alive -- held open after the
    print, as a loaded host can hold it. ``exits_on_stop``: the thread ends
    1 ms after the next go starts waiting for it (an exit, not a stop: well
    under any wait the go can afford, never a zero-time join); otherwise it
    stays until the returned event is set.

    The last value lists the budget of every bounded wait the engine asked
    for. With ``exits_on_stop`` a wait the engine DID ask for (budget above
    zero) is then given all the host time the exit needs: the budget is the
    engine's decision and is read from that list, while whether a 1 ms exit
    fits a 9 ms join is the host's scheduling (it does not, on a loaded one).
    A zero budget stays zero -- the go parks the thread at once."""
    worker = _mock_worker()
    worker.run.return_value = SearchResult("e2e4", None, 16, ("e2e4",), 0)
    clock = _FakeClock()
    engine = Engine(worker, options=EngineOptions(move_overhead_ms=30), clock=clock)
    real_emit = engine._emit_bestmove
    real_wait = engine._wait_for_search
    held_until = threading.Event()
    waiting = threading.Event()
    waits: list[float] = []

    def emit_then_linger(result, **kw):
        real_emit(result, **kw)
        if exits_on_stop:
            waiting.wait(10.0)
            time.sleep(0.001)
        else:
            held_until.wait(10.0)

    def wait_for_search(**kw):
        timeout_s = kw.get("timeout_s")
        if timeout_s is not None:
            waits.append(float(timeout_s))
            if exits_on_stop and timeout_s > 0.0:
                kw["timeout_s"] = 10.0
        waiting.set()
        return real_wait(**kw)

    monkeypatch.setattr(engine, "_emit_bestmove", emit_then_linger)
    monkeypatch.setattr(engine, "_wait_for_search", wait_for_search)
    engine.dispatch(parse_command("position startpos"))
    engine.dispatch(stamp_received(parse_command(_GO_1726), clock()))
    assert timed_out.wait_bestmove_after(0) is not None
    thread = engine._search_thread
    assert thread is not None
    assert thread.is_alive()  # answered, not yet exited
    del waits[:]  # the first go's own wait is not the one under test
    return engine, worker, clock, held_until, waits


def _aged_go_1726(engine: Engine, clock: _FakeClock, age_s: float = 0.008) -> None:
    engine.dispatch(parse_command("position startpos moves e2e4 e7e5"))
    go = stamp_received(parse_command(_GO_1726), clock())
    clock.advance(age_s)  # dispatched late under load, as in #1726 (5.3 ms there)
    engine.dispatch(go)


def test_an_aged_go_waits_for_a_search_that_already_answered(timed_out, monkeypatch) -> None:
    """#1726: the next go arrived as the previous search printed its bestmove,
    and was dispatched 8 ms late: too late for a minimum search after a
    stop-floor join, so main parked the exiting thread at once and played the
    busy-worker fallback's first legal move, unsearched, with 1.86 s on the
    clock. A search that already answered has nothing to stop: the go waits
    for it to exit, then answers at once with the worker free -- here the
    net's move from a fresh root eval."""
    engine, worker, clock, held, waits = _engine_behind_an_answered_search(
        timed_out, monkeypatch, exits_on_stop=True)
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    assert next(iter(board.legal_moves)).uci() != "d2d4"
    worker.fresh_root_policy_bestmove.side_effect = lambda b, **_kw: "d2d4"
    budgets = _net_on_the_engines_budget(engine, monkeypatch)
    try:
        n0 = len(timed_out.stamps)
        _aged_go_1726(engine, clock)
        best = timed_out.wait_bestmove_after(n0)
        assert best is not None
        # The go waited for the answered search -- what is left of its 23 ms
        # deadline after its 8 ms age, less the stop floor -- not zero.
        deadline_s = _deadline_1726_s()
        floor_s = min(_GO_WAIT_STOP_FLOOR_S, _GO_WAIT_MAX_SHARE * deadline_s)
        assert waits == [pytest.approx(deadline_s - 0.008 - floor_s, abs=1e-9)]
        assert waits[0] > 0.0
        assert len(budgets) == 1
        text = "\n".join(ln for _, ln in timed_out.stamps[n0:])
        assert "command rejected" not in text
        assert "first_legal" not in text
        assert best[1] == "bestmove d2d4", text
    finally:
        held.set()
        engine.close()


def test_the_wait_for_an_answered_search_never_outlasts_the_gos_deadline(
    timed_out, monkeypatch,
) -> None:
    """The same go behind an answered search that does NOT exit: the wait is
    bounded by what is left of the go's own deadline (23 ms here, 8 ms of it
    gone), then the thread is parked and the busy-worker fallback answers --
    well inside the clock, never a 1 s no-clock wait or a 30 s join."""
    engine, _worker, clock, held, waits = _engine_behind_an_answered_search(
        timed_out, monkeypatch, exits_on_stop=False)
    joins = _spy_joins(monkeypatch)
    try:
        n0 = len(timed_out.stamps)
        _aged_go_1726(engine, clock)
        best = timed_out.wait_bestmove_after(n0)
        assert best is not None
        # The bound is the engine's own: the one wait it asked for, read here
        # instead of timing the answer on the host's clock.
        deadline_s = _deadline_1726_s()
        assert deadline_s == 0.023
        assert len(waits) == 1
        assert 0.0 < waits[0] <= deadline_s - 0.008 + 1e-9
        # ... and what the join is really given: that budget, no floor on it.
        assert joins
        assert max(joins) <= waits[0] + 1e-6
        assert "command rejected" in timed_out.text()
    finally:
        held.set()
        engine.close()


def _go_1726_cmd() -> CmdGo:
    cmd = parse_command(_GO_1726)
    assert isinstance(cmd, CmdGo)
    return cmd


def _deadline_1726_s() -> float:
    cmd = _go_1726_cmd()
    limits = limits_from_go(cmd.args, side_to_move_is_white=True, move_overhead_ms=30)
    deadline_ms = _fit_movetime_limits(cmd.args, limits).deadline_ms
    assert deadline_ms is not None
    return deadline_ms / 1000.0


def test_the_wait_for_an_answered_search_keeps_the_stop_floor_for_the_reply(
    timed_out, monkeypatch,
) -> None:
    """#1730 review W1: the wait behind an answered search ends one stop floor
    before the go's deadline -- the floor is the reply's -- not at it."""
    engine, _worker, _clock, held, _waits = _engine_behind_an_answered_search(
        timed_out, monkeypatch, exits_on_stop=False)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5"))
        age_s = 0.008
        deadline_s = _deadline_1726_s()
        floor_s = min(_GO_WAIT_STOP_FLOOR_S, _GO_WAIT_MAX_SHARE * deadline_s)
        assert deadline_s - age_s - floor_s < _MIN_DEADLINE_MS / 1000.0  # the aged branch
        budget = engine._go_wait_budget_s(_go_1726_cmd(), age_s=age_s)
        assert budget > 0.0
        assert budget == pytest.approx(deadline_s - age_s - floor_s, abs=1e-9)
        assert age_s + budget + floor_s <= deadline_s + 1e-9
    finally:
        held.set()
        engine.close()


def test_an_aged_go_behind_a_search_that_has_not_answered_still_parks_at_once() -> None:
    """#1730 review W2: only an ANSWERED search is waited for past the stop
    floor. A live search that has not answered (here a `go infinite`) needs a
    stop, so the same aged go keeps the park-at-once rule."""
    entered = threading.Event()

    def run_until_stopped(_board, *, stop_event, **_kw):
        entered.set()
        stop_event.wait(10.0)
        return SearchResult("e2e4", None, 16, ("e2e4",), 0)

    worker = _mock_worker()
    worker.run.side_effect = run_until_stopped
    engine = Engine(worker, options=EngineOptions(move_overhead_ms=30), clock=_FakeClock())
    try:
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go infinite"))
        assert entered.wait(10.0)
        assert not engine._live_search_answered()
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5"))
        # The same aged go behind an ANSWERED search waits (the W1 test).
        assert engine._go_wait_budget_s(_go_1726_cmd(), age_s=0.008) == 0.0
    finally:
        engine.close()


_GO_1732 = "go wtime 236 btime 229 winc 0 binc 0"  # #1732: deadline 20 ms, 206 ms of clock


@pytest.mark.parametrize(("aged_ms", "budget_s"), [(0, 0.020), (5, 0.015)])
@pytest.mark.parametrize("white", [True, False])
def test_an_at_once_eval_may_use_the_whole_deadline_not_only_its_share(
    timed_out, monkeypatch, white: bool, aged_ms: int, budget_s: float,
) -> None:
    """#1732: a go with too little time to search but a 20 ms deadline gave
    its fresh root eval only the clock share (10 ms of 206 ms); under CPU load
    one eval outran it and the go played its first legal move with 236 ms on
    the clock. The eval now gets what is left of the go's own deadline:
    all 20 ms for a go read at once, 15 ms for one that waited 5 ms (the
    deadline counts from the go's receipt, so its age is spent)."""
    worker = _mock_worker()
    clock = _FakeClock()
    engine = Engine(worker, options=EngineOptions(move_overhead_ms=30), clock=clock)
    budgets: list[float] = []

    def fresh_eval(_board, _searchmoves, budget_s):
        budgets.append(float(budget_s))
        return "e2e4" if white else "e7e5"

    monkeypatch.setattr(engine, "_bounded_fresh_eval", fresh_eval)
    cmd = parse_command(_GO_1732)
    assert isinstance(cmd, CmdGo)
    limits = _fit_movetime_limits(cmd.args, limits_from_go(
        cmd.args, side_to_move_is_white=white, move_overhead_ms=30))
    assert limits.clock_exhausted
    assert limits.deadline_ms == 20
    try:
        engine.dispatch(parse_command("position startpos" + ("" if white else " moves d2d4")))
        n0 = len(timed_out.stamps)
        engine.dispatch(stamp_received(cmd, clock() - aged_ms / 1000.0))
        best = timed_out.wait_bestmove_after(n0)
        assert best is not None
        assert best[1] == ("bestmove e2e4" if white else "bestmove e7e5")
        assert "source=fresh_root_eval" in timed_out.text()
        assert budgets == [pytest.approx(budget_s, abs=1e-9)]
    finally:
        engine.close()


_MATE_IN_ONE = "7k/6pp/8/8/8/8/8/R5K1 w - - 0 1"  # first legal a1a2 (`Position` order); Ra8# on the board
_QUEEN_ATTACKED = "r5k1/8/8/8/8/8/8/Q6K w - - 0 1"  # first legal a1a2 (`Position` order) is not the net's a1a8
_NET_EVAL_S = 0.015  # a net slower than the clock share, inside the movetime floor


def _dispatch_at_once(
    engine: Engine, fen: str, go: str, age_s: float, clock: Any = time.monotonic,
) -> None:
    """``clock``: the engine's (`Engine(clock=...)`), so the go's age is exact."""
    engine.dispatch(parse_command(f"position fen {fen}"))
    engine.dispatch(stamp_received(parse_command(go), clock() - age_s))


@pytest.mark.parametrize(("fen", "net_move"), [
    (_MATE_IN_ONE, "a1a8"), (_QUEEN_ATTACKED, "a1a8"),
])
@pytest.mark.parametrize(("go", "age_s"), [
    ("go movetime 1000", 0.99), ("go movetime 30", 0.0),
])
def test_a_movetime_answered_at_once_plays_the_nets_move(
    timed_out, monkeypatch, fen, net_move, go, age_s,
) -> None:
    """A `go movetime` answered at once (queued until its movetime was gone,
    or too short to search) gets one fresh root eval even with no time left
    before its last moment: the net's move (mate, the queen saved), not the
    first legal move. The eval here takes 15 ms: more than the old share (2 ms
    and 10 ms left), inside the 30 ms movetime floor -- the budget the engine
    gives it, on its own clock."""
    worker = _mock_worker()
    worker.fresh_root_policy_bestmove.return_value = net_move
    clock = _FakeClock()
    engine = Engine(worker, options=EngineOptions(), clock=clock)
    budgets = _net_on_the_engines_budget(engine, monkeypatch, takes_s=_NET_EVAL_S)
    try:
        n0 = len(timed_out.stamps)
        _dispatch_at_once(engine, fen, go, age_s, clock)
        hit = timed_out.wait_bestmove_after(n0)
        assert hit is not None
        assert budgets == [pytest.approx(_AT_ONCE_MOVETIME_EVAL_S, abs=1e-9)]
        assert hit[1].split()[1] == net_move
        assert "source=fresh_root_eval" in timed_out.text()
        assert worker.run.call_count == 0
    finally:
        engine.close()


@pytest.mark.parametrize(("go", "share_s"), [
    ("go wtime 30", None),  # nothing left after MoveOverheadMs: no eval at all
    ("go movetime 30 wtime 60", _CLOCK_EXHAUSTED_EVAL_FLOOR_S),
])
def test_a_clock_answered_at_once_keeps_its_eval_share(timed_out, monkeypatch, go, share_s) -> None:
    """When a side clock binds (alone, or at or below the movetime once
    MoveOverheadMs is taken off) an overrun loses on time: the eval keeps its
    small share of the clock (10 ms, or none), and a 15 ms eval falls back to
    the first legal move."""
    worker = _mock_worker()
    worker.fresh_root_policy_bestmove.return_value = "a1a8"
    clock = _FakeClock()
    engine = Engine(worker, options=EngineOptions(), clock=clock)
    budgets = _net_on_the_engines_budget(engine, monkeypatch, takes_s=_NET_EVAL_S)
    try:
        n0 = len(timed_out.stamps)
        _dispatch_at_once(engine, _QUEEN_ATTACKED, go, 0.0, clock)
        hit = timed_out.wait_bestmove_after(n0)
        assert hit is not None
        assert budgets == ([] if share_s is None else [pytest.approx(share_s, abs=1e-9)])
        assert all(b < _NET_EVAL_S for b in budgets)
        assert hit[1].split()[1] == "a1a2"
        assert "source=first_legal" in timed_out.text()
    finally:
        engine.close()


def test_a_movetime_eval_slower_than_its_floor_falls_back_to_first_legal(
    timed_out, monkeypatch,
) -> None:
    """The real helper thread and its time-out: the eval does not return until
    the test lets it, after the answer, so only the 30 ms time-out can have
    answered -- however slow the host."""
    worker = _mock_worker()
    entered, release, answered = threading.Event(), threading.Event(), threading.Event()
    returned_before_the_answer: list[bool] = []

    def held_eval(_board, **_kw):
        entered.set()
        release.wait(30)
        returned_before_the_answer.append(not answered.is_set())
        return "a1a8"

    worker.fresh_root_policy_bestmove.side_effect = held_eval
    engine = Engine(worker, options=EngineOptions())
    event_waits = _spy_event_waits(monkeypatch)
    try:
        n0 = len(timed_out.stamps)
        _dispatch_at_once(engine, _QUEEN_ATTACKED, "go movetime 30", 0.0)
        hit = timed_out.wait_bestmove_after(n0)
        assert hit is not None
        answered.set()
        # The helper's real wait was given the 30 ms floor, and nothing more.
        assert _waits_in(event_waits, "_bounded_fresh_eval") == [
            pytest.approx(_AT_ONCE_MOVETIME_EVAL_S, abs=1e-9)]
        assert hit[1].split()[1] == "a1a2"
        assert "fresh root-eval fallback timed out after 30 ms" in timed_out.text()
        assert "source=first_legal" in timed_out.text()
        assert entered.wait(10)  # the eval was started, and given up on
        assert returned_before_the_answer == []
    finally:
        release.set()
        engine.close()


def test_a_movetime_at_once_eval_honours_searchmoves(timed_out) -> None:
    """The eval is asked for the `searchmoves` set, and a move outside it is
    never played."""
    worker = _mock_worker()
    seen: list[tuple[str, ...]] = []
    asked = threading.Event()

    def fresh(_board, *, searchmoves=()):
        seen.append(tuple(searchmoves))
        asked.set()
        return "a1a8"  # outside the set

    worker.fresh_root_policy_bestmove.side_effect = fresh
    engine = Engine(worker, options=EngineOptions())
    try:
        n0 = len(timed_out.stamps)
        _dispatch_at_once(engine, _QUEEN_ATTACKED, "go movetime 30 searchmoves a1b2 h1g1", 0.0)
        hit = timed_out.wait_bestmove_after(n0)
        assert hit is not None
        # In time or given up on, the eval's answer is outside the set and
        # the move is the set's first; wait for the helper thread, not on it.
        assert asked.wait(10)
        assert seen == [("a1b2", "h1g1")]
        assert hit[1].split()[1] == "a1b2"
    finally:
        engine.close()


def test_a_movetime_at_once_answer_with_one_legal_move_plays_it(timed_out) -> None:
    worker = _mock_worker()
    engine = Engine(worker, options=EngineOptions())
    try:
        n0 = len(timed_out.stamps)
        _dispatch_at_once(engine, "7k/8/8/8/8/8/6q1/7K w - - 0 1", "go movetime 30", 0.0)
        hit = timed_out.wait_bestmove_after(n0)
        assert hit is not None
        assert hit[1].split()[1] == "h1g2"
    finally:
        engine.close()


def test_a_bare_go_mates_wait_budget_ignores_its_age() -> None:
    """The join budget for a bare `go mate N` is sized from its implicit cap
    as if fresh: the go's age does not eat into a cap that is not a clock."""
    engine = Engine(_mock_worker(), options=EngineOptions())
    try:
        cmd = parse_command("go mate 2")
        assert isinstance(cmd, CmdGo)
        fresh = engine._go_wait_budget_s(cmd, age_s=0.0)
        assert fresh > 0.1
        assert engine._go_wait_budget_s(cmd, age_s=61.0) == fresh
    finally:
        engine.close()


@pytest.mark.parametrize("age_ms", [1040, 1060, 1080])
@pytest.mark.parametrize("clock", [
    "wtime 1100 btime 1100", "wtime 1100 btime 1100 winc 100 binc 100",
    "wtime 1100 btime 1100 movestogo 1",
])
def test_the_movetime_eval_floor_never_runs_past_the_side_clock(
    timed_out, monkeypatch, age_ms, clock,
) -> None:
    """`go movetime 1000` with 1100 ms on the clock (MoveOverheadMs 30: the
    movetime binds) stamped 1040-1080 ms ago, and a 60 ms fresh eval: the
    30 ms movetime floor is capped at what is left of the side CLOCK (less
    overhead and the watchdog's 8 ms margin, so by 1062 ms), and the bestmove
    leaves before the 1100 ms flag. Uncapped it left at 1111 ms. The increment
    is credited only after the move, and `movestogo 1` changes nothing here.

    The eval is the only thing this answer waits for, so the bound is the
    budget the engine gives it, on the engine's clock: 22 ms at 1040 ms, and
    no eval at all at 1060 and 1080 ms (2 ms and nothing left, under the 5 ms
    an eval is worth starting for). Timing the bestmove on the host's clock
    instead failed on a loaded CI host at 1382 ms, with the engine right."""
    worker = _mock_worker()
    worker.fresh_root_policy_bestmove.return_value = "e2e4"
    engine_clock = _FakeClock()
    engine = Engine(worker, options=EngineOptions(), clock=engine_clock)
    budgets = _net_on_the_engines_budget(engine, monkeypatch, takes_s=0.06)
    try:
        engine.dispatch(parse_command("position startpos"))
        n0 = len(timed_out.stamps)
        origin = engine_clock() - age_ms / 1000.0
        engine.dispatch(stamp_received(parse_command(f"go movetime 1000 {clock}"), origin))
        hit = timed_out.wait_bestmove_after(n0)
        assert hit is not None
        last_moment_ms = 1100 - 30 - _WATCHDOG_LAST_MOMENT_MS  # 1062
        left_ms = last_moment_ms - age_ms
        assert budgets == ([pytest.approx(left_ms / 1000.0, abs=1e-9)]
                           if left_ms >= _CLOCK_EXHAUSTED_MIN_EVAL_S * 1000.0 else [])
        assert all(age_ms + b * 1000.0 <= last_moment_ms + 1e-6 for b in budgets)
        assert "source=first_legal" in timed_out.text()  # the 60 ms eval never fits
        assert worker.run.call_count == 0
    finally:
        engine.close()


@pytest.mark.parametrize("clock", [
    "wtime 1100 btime 1100", "wtime 1100 btime 1100 winc 100 binc 100",
    "wtime 1100 btime 1100 movestogo 1",
])
def test_the_side_clock_cap_bounds_the_real_eval_wait(timed_out, monkeypatch, clock) -> None:
    """The same go at 1040 ms on the real `_bounded_fresh_eval`: the helper
    thread's wait is GIVEN the capped 22 ms (not the 30 ms floor, and nothing
    added to it), so 1040 + 22 = 1062 ms is the last the engine waits. The
    eval is held until after the answer: only that time-out can answer. This
    is the wait the CI failure was about; its timeout is read where it is
    passed, so the host's speed is not in the reading."""
    worker = _mock_worker()
    release = threading.Event()

    def held_eval(_board, **_kw):
        release.wait(30)
        return "e2e4"

    worker.fresh_root_policy_bestmove.side_effect = held_eval
    engine_clock = _FakeClock()
    engine = Engine(worker, options=EngineOptions(), clock=engine_clock)
    event_waits = _spy_event_waits(monkeypatch)
    try:
        engine.dispatch(parse_command("position startpos"))
        n0 = len(timed_out.stamps)
        origin = engine_clock() - 1.040
        engine.dispatch(stamp_received(parse_command(f"go movetime 1000 {clock}"), origin))
        hit = timed_out.wait_bestmove_after(n0)
        assert hit is not None
        left_s = (1100 - 30 - _WATCHDOG_LAST_MOMENT_MS - 1040) / 1000.0
        assert _waits_in(event_waits, "_bounded_fresh_eval") == [pytest.approx(left_s, abs=1e-9)]
        assert "fresh root-eval fallback timed out after 22 ms" in timed_out.text()
        assert "source=first_legal" in timed_out.text()
        assert worker.run.call_count == 0
    finally:
        release.set()
        engine.close()


def test_a_claimed_answer_of_a_superseded_go_is_never_printed(timed_out, monkeypatch) -> None:
    """A search that already CLAIMED its go's answer and sits between that
    claim and its print when a new `go` parks it: the new go answers once, for
    the new board, and the old search's bestmove (for the old board) is never
    written -- the GUI would read it as the reply to its next go."""
    worker = _mock_worker()
    entered, release = threading.Event(), threading.Event()
    calls = [0]

    def run(_board, *, stop_event, **_kw):
        calls[0] += 1
        if calls[0] == 1:
            stop_event.wait(30)
        return SearchResult("e2e4", None, 16, ("e2e4",), 0)

    worker.run.side_effect = run
    engine = Engine(worker, options=EngineOptions())
    real_publish = engine._publish_bestmove
    old_gen: list[int] = []

    def held_publish(gen, move, *args, **kwargs):
        if old_gen and gen == old_gen[0]:
            entered.set()
            release.wait(10)  # the old search: claimed, not yet printed
        return real_publish(gen, move, *args, **kwargs)

    monkeypatch.setattr(engine, "_publish_bestmove", held_publish)
    try:
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go infinite"))
        end = time.monotonic() + 5.0
        while calls[0] == 0 and time.monotonic() < end:
            time.sleep(0.002)
        old_gen.append(engine._search_gen)
        engine.dispatch(parse_command("position startpos moves e2e4"))
        n0 = len(timed_out.stamps)
        engine.dispatch(parse_command("go movetime 1000"))
        assert entered.wait(5), "the old search never reached its print"
        assert timed_out.wait_bestmove_after(n0) is not None
        release.set()
        time.sleep(0.2)
        moves = [ln.split()[1] for _, ln in timed_out.stamps[n0:] if ln.startswith("bestmove ")]
        board = chess.Board()
        board.push_uci("e2e4")
        assert len(moves) == 1, moves
        assert chess.Move.from_uci(moves[0]) in board.legal_moves, moves
    finally:
        release.set()
        engine.close()


def test_a_parked_search_prints_no_info_line_after_the_park(timed_out) -> None:
    """A search parked by an aged `go` (it honours stop late) is silenced: an
    info line it produces after the park never reaches stdout."""
    worker = _mock_worker()
    entered, sent, release = threading.Event(), threading.Event(), threading.Event()
    calls = [0]

    def run(_board, *, stop_event, info_cb=None, **_kw):
        calls[0] += 1
        if calls[0] == 1:
            entered.set()
            stop_event.wait(30)
            release.wait(30)  # honours stop late: held until it is parked
            assert info_cb is not None
            info_cb(nodes=16, elapsed_ms=5, score_cp=0, pv=("e2e4",), tbhits=0,
                    score_mate=None, multipv=None, wdl=None, string="late-info-from-parked-search")
            sent.set()
        return SearchResult("e2e4", None, 16, ("e2e4",), 0)

    worker.run.side_effect = run
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go infinite"))
        assert entered.wait(5)
        engine.dispatch(parse_command("position startpos moves e2e4"))
        search = engine._search_thread
        engine.dispatch(stamp_received(parse_command("go movetime 1000"), time.monotonic() - 0.945))
        assert search in engine._orphan_threads  # parked, by the time dispatch returns
        release.set()
        # The line is written (or dropped) inside `info_cb`, before `sent`.
        assert sent.wait(10), "the parked search never produced its line"
        assert "late-info-from-parked-search" not in timed_out.text()
    finally:
        release.set()
        engine.close()
