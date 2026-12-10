"""The give-up screen's prior order is not trusted blindly (#1878 review).

`TbScreen._run` used to read ANY exception from the prior order
(`SearchWorker._prior_order`) as "no prior yet": it went on in generation
order and said nothing -- which is how a test's mis-shaped logits hid the
reversed-order mutant on #1878. Now a data error (`ORDER_DATA_ERRORS`) is still
answered by generation order, the documented fallback, but counted
(`order_errors`, in `describe()`) and reported; any other exception is a
programming error that ends the screen, recorded (`failure`) and reported. The
engine logs each kind with its traceback once and counts every one. None of it
can make an answer late: no go waits on the screen.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.position import Position, from_fen
from chess_anti_engine.uci import tb_root
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import CmdSetOption
from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.tb_root import RootTablebase, legal_in_generation_order, tables_root
from chess_anti_engine.uci.tb_screen import ORDER_DATA_ERRORS, TbScreen
from tests.test_uci_compliance_p2 import _Out, _tiny_worker

FIXTURE = str(Path(__file__).resolve().parent / "fixtures" / "syzygy_3man")
_KRK = "8/8/8/4k3/8/8/3K4/3R4 w - - 0 1"  # a 3-man win: the screen classes every move


@pytest.fixture(autouse=True)
def _no_c_tables_left_behind() -> Iterator[None]:
    tb_root.unload()
    yield
    tb_root.unload()


def _raising(exc: BaseException):
    calls: list[int] = []

    def order(root: Position, moves: Sequence[str]) -> list[str] | None:
        del root
        calls.append(len(moves))
        raise exc

    return order, calls


def test_a_malformed_prior_is_counted_and_the_screen_goes_on_in_generation_order() -> None:
    """The production failure mode (a cached row of the wrong shape:
    ``ValueError: policies must be 2D``): the screen asks again before each
    move, every refusal is counted and reported, and the outcome is exactly
    the unordered screen's -- keeping moves in generation order, the first
    of which `restrict` hands the unsearched answer."""
    handle = RootTablebase(tb_root.load(FIXTURE), rule50=True)
    root = from_fen(_KRK)
    plain = TbScreen(root, handle)
    plain._run()
    order, calls = _raising(ValueError("policies must be 2D, got (4672,)"))
    reports: list[tuple[str, type[BaseException]]] = []
    screen = TbScreen(root, handle, order, lambda kind, exc: reports.append((kind, type(exc))))
    screen._run()
    assert screen.done.is_set()
    assert screen.failure is None
    assert screen.root_status == plain.root_status == 1
    assert screen.keeping == plain.keeping
    assert screen.refuted == plain.refuted
    assert screen.keeping, "a won KRvK root keeps its class with some move"
    assert screen.order_errors == len(calls) == len(legal_in_generation_order(root))
    assert screen.order_error == "ValueError"
    assert reports == [("order", ValueError)] * screen.order_errors
    note = screen.describe()
    assert f"order_errors={screen.order_errors}" in note
    assert "order_error=ValueError" in note
    assert "failed=" not in note
    legal = root.legal_moves()
    assert screen.restrict(root, legal) == ([m for m in screen.keeping if m in legal], "keeping")
    assert screen.keeping[0] == next(m for m in legal_in_generation_order(root) if m in screen.keeping)


@pytest.mark.parametrize("exc", [AttributeError("no attribute _cfg"), NameError("row"),
                                 AssertionError("shape"), KeyError("e2e4"),
                                 TypeError("_prior_order() missing 1 required positional argument")])
def test_a_programming_error_in_the_order_ends_the_screen_visibly(exc: BaseException) -> None:
    """Not a data error: never read as "no prior". The screen ends (its root
    class stays published, no move is added), records the failure, reports
    it, and still sets `done` (so `quiesce_tb_screens` never waits on it)."""
    assert not isinstance(exc, ORDER_DATA_ERRORS)
    handle = RootTablebase(tb_root.load(FIXTURE), rule50=True)
    order, calls = _raising(exc)
    reports: list[tuple[str, type[BaseException]]] = []
    screen = TbScreen(from_fen(_KRK), handle, order, lambda kind, e: reports.append((kind, type(e))))
    screen._run()
    assert screen.done.is_set()
    assert len(calls) == 1
    assert screen.root_status == 1
    assert screen.keeping == []
    assert screen.refuted == set()
    assert screen.order_errors == 0
    assert screen.failure == type(exc).__name__
    assert reports == [("failed", type(exc))]
    assert f"failed={type(exc).__name__}" in screen.describe()


def test_without_an_engine_the_screen_logs_its_failure_with_the_traceback(caplog) -> None:
    handle = RootTablebase(tb_root.load(FIXTURE), rule50=True)
    order, _ = _raising(TypeError("float() argument must be a string or a real number"))
    with caplog.at_level(logging.WARNING, logger="chess_anti_engine.uci.tb_screen"):
        TbScreen(from_fen(_KRK), handle, order)._run()
    records = [r for r in caplog.records if r.name == "chess_anti_engine.uci.tb_screen"]
    assert records
    assert all(r.exc_info is not None and isinstance(r.exc_info[1], TypeError) for r in records)


def test_the_engine_logs_each_kind_once_and_counts_every_one(caplog) -> None:
    worker = SearchWorker.__new__(SearchWorker)  # the method needs no search
    with caplog.at_level(logging.WARNING, logger="chess_anti_engine.uci.search"):
        for exc in (ValueError("a"), ValueError("b")):
            worker._tb_screen_problem("order", exc)
        worker._tb_screen_problem("failed", AttributeError("c"))
        worker._tb_screen_problem("failed", AttributeError("d"))
    assert worker.tb_screen_problems() == {"order": 2, "failed": 2}
    records = [r for r in caplog.records if "give-up screen" in r.getMessage()]
    assert len(records) == 2, [r.getMessage() for r in records]
    assert {type(r.exc_info[1]) for r in records if r.exc_info} == {ValueError, AttributeError}


def test_a_failing_order_on_the_engine_is_visible_and_never_delays_an_answer(
    monkeypatch: pytest.MonkeyPatch, caplog,
) -> None:
    """On a real engine (the fixture tables): the worker's prior order
    raises a programming error. The screen ends, the engine counts it and
    logs it once, `debug on`'s note shows it, and the unsearched answer
    comes at once from the next tier -- the engine thread is untouched."""
    out = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=out, stderr=sys.stderr))
    worker = _tiny_worker()
    engine = Engine(worker)
    calls: list[int] = []

    def broken(root: Position, moves: Sequence[str]) -> list[str] | None:
        del root
        calls.append(len(moves))
        raise AttributeError("'NoneType' object has no attribute 'reshape'")

    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value=FIXTURE))
        assert worker._tb_root is not None
        monkeypatch.setattr(worker, "_prior_order", broken)
        root = from_fen(_KRK)
        with caplog.at_level(logging.WARNING, logger="chess_anti_engine.uci.search"):
            screens: list[TbScreen] = []
            for _ in range(2):  # two give-ups of this root: one log line, two counts
                worker._tb_screen = None
                worker._start_tb_screen(tables_root(root), worker._tb_root)
                started_screen = worker._tb_screen
                assert started_screen is not None
                assert started_screen.done.wait(5)
                screens.append(started_screen)
        screen = screens[-1]
        assert calls
        assert screen.failure == "AttributeError"
        assert worker.tb_screen_problems() == {"failed": 2}
        records = [r for r in caplog.records if "give-up screen" in r.getMessage()]
        assert len(records) == 1
        assert records[0].exc_info is not None
        note = worker.tb_screen_note(root)
        assert note is not None
        assert "failed=AttributeError" in note
        started = time.monotonic()
        move, source = engine._unsearched_move(root, (), tb_timeout_s=0.0, live_tree=True, fresh_eval=None)
        assert time.monotonic() - started < 1.0
        assert move in root.legal_moves()
        assert source != "tb_screen"  # the ended screen kept no move
        assert threading.current_thread().is_alive()
    finally:
        engine.close()


def _worker_with_cached_prior(root: Position, logits: np.ndarray) -> SearchWorker:
    """A worker whose only state is the cached root prior `_prior_order` reads."""
    worker = SearchWorker.__new__(SearchWorker)
    worker._root_pol_logits = logits
    worker._root_pol_key = root.fen()
    worker._cfg = GumbelConfig()
    return worker


_ROW = (1, 4672)


@pytest.mark.parametrize(("label", "logits"), [
    ("all NaN", np.full(_ROW, np.nan, dtype=np.float32)),
    ("one NaN", np.where(np.arange(_ROW[1]) == 3, np.nan, 0.0).reshape(_ROW).astype(np.float32)),
    ("object array of None", np.full(_ROW, None, dtype=object)),
    ("two positions' rows", np.zeros((2, _ROW[1]), dtype=np.float32)),
    ("not numeric", np.full(_ROW, {"a": 1}, dtype=object)),
])
def test_a_prior_row_that_cannot_order_is_a_counted_data_error(label: str, logits: np.ndarray) -> None:
    """#1884 review note 1: these rows raised nothing and gave generation order
    uncounted (NaN keys, None read as NaN, a second row flattened in). Now each
    raises ValueError in `_prior_order` and lands under the screen's ``order``
    counter, and the screen's outcome is the unordered one."""
    handle = RootTablebase(tb_root.load(FIXTURE), rule50=True)
    root = from_fen(_KRK)
    worker = _worker_with_cached_prior(root, logits)
    with pytest.raises(ValueError, match="cached root prior"):
        worker._prior_order(root, root.legal_moves())
    plain = TbScreen(root, handle)
    plain._run()
    reports: list[tuple[str, type[BaseException]]] = []
    screen = TbScreen(root, handle, worker._prior_order,
                      lambda kind, exc: reports.append((kind, type(exc))))
    screen._run()
    assert screen.failure is None, label
    assert screen.order_errors == len(legal_in_generation_order(root)), label
    assert reports == [("order", ValueError)] * screen.order_errors, label
    assert screen.keeping == plain.keeping, label


def test_a_good_prior_row_still_orders_the_screen() -> None:
    """The control for the checks above: a finite (1, 4672) row (``-inf`` for
    the moves it rules out is still an order) is read, best first."""
    root = from_fen(_KRK)
    logits = np.full(_ROW, -np.inf, dtype=np.float32)
    legal = root.legal_moves()
    for rank, move in enumerate(legal):
        logits[0, root.parse_uci(move)] = float(rank)
    worker = _worker_with_cached_prior(root, logits)
    assert worker._prior_order(root, legal) == list(reversed(legal))


def test_the_debug_note_shows_the_engine_wide_counts_the_warning_names(caplog) -> None:
    """#1884 review note 3: the WARNING sends the operator to the `debug on`
    tb_screen line, and that line carries the engine-wide counts."""
    handle = RootTablebase(tb_root.load(FIXTURE), rule50=True)
    root = from_fen(_KRK)
    worker = SearchWorker.__new__(SearchWorker)
    with caplog.at_level(logging.WARNING, logger="chess_anti_engine.uci.search"):
        worker._tb_screen_problem("order", ValueError("a"))
        worker._tb_screen_problem("order", ValueError("b"))
        worker._tb_screen_problem("failed", AttributeError("c"))
    warning = next(r.getMessage() for r in caplog.records if "give-up screen" in r.getMessage())
    assert "debug on" in warning
    assert "engine_order_errors=" in warning
    screen = TbScreen(root, handle)
    screen._run()
    worker._tb_screen = screen
    note = worker.tb_screen_note(root)
    assert note is not None
    assert note.endswith("engine_order_errors=2 engine_screen_failures=1")
