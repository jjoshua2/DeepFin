"""The last ~100 ms of a move are searched too, without ending later.

After about ten equal chunks the chunk-time model cannot separate the fixed
cost from the cost per simulation. It then priced a 16-simulation chunk like a
whole one, and a move stopped with most of a whole chunk's time left. A small
chunk is now priced from the last known fixed cost, twice over.

Losing on time is far worse than unused time, so most tests here are about the
other side: how late a move ends when the device is noisy, has become slower or
stalls. All times are virtual.
"""
from __future__ import annotations

import collections
import statistics
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.position import from_fen
from chess_anti_engine.uci.search import _DEFAULT_CHUNK_OVERRUN, _MIN_TIME_CAPPED_CHUNK, SearchWorker
from chess_anti_engine.uci.time_manager import _CLOCK_SEARCH_SLACK_MS, Deadline
from tests.test_uci_narrow_last_chunk import FREE_QUEEN, slow_worker, spy_chunks

_START_UP = (2048, 128, 32, 64, 16)  # the warmup chunk, then `_CALIBRATION_CHUNK_SIMS`


def _bare_worker() -> Any:
    worker: Any = object.__new__(SearchWorker)
    worker._chunk_sims, worker._rpg_pool, worker._batch_margin_sigmas = 2048, None, 2.0
    worker._recent_min_chunks = collections.deque(maxlen=3)
    worker._reset_batch_timing()
    return worker


def _feed(worker: Any, sims: int, ms: float) -> None:
    worker._record_batch_ms(ms)
    worker._note_chunk_overrun(sims, ms)
    worker._note_chunk_time(sims, ms)


def _after_a_long_think(fixed: float = 8.0, rate: float = 17.0) -> Any:
    """A calibrated worker that then ran twenty whole chunks."""
    worker = _bare_worker()
    for sims in (*_START_UP, *[2048] * 20):
        _feed(worker, sims, fixed + sims / rate)
    assert not worker._chunk_model()[0]
    return worker


# -- the price of a small chunk ------------------------------------------------


def test_a_small_chunk_after_equal_ones_is_priced_from_the_last_fixed_cost() -> None:
    worker = _after_a_long_think()
    whole = 8.0 + 2048 / 17.0
    known = 8.0 + 32 / 17.0  # the dearer of the two minimal chunks timed at the start
    assert statistics.median_high(worker._recent_min_chunks) == pytest.approx(known)
    assert worker._cm_last_fixed < known
    # Twice the known fixed cost, then the mean chunk's rate up to its own time.
    assert worker._price_chunk_ms(16) == pytest.approx(2.0 * known + (whole - 2.0 * known) / 128, abs=0.1)
    assert worker._price_chunk_ms(16) > 2.0 * (8.0 + 16 / 17.0)  # still over twice what it costs
    assert worker._price_chunk_ms(2048) == pytest.approx(whole, rel=0.01)
    assert worker._price_chunk_ms(4096) == worker._predict_chunk_ms(4096)
    # The size for a time is the size whose price that time is.
    for ms in (30.0, 60.0, 100.0, whole, 300.0):
        sims = worker._sims_for_price(ms)
        assert worker._price_chunk_ms(sims) <= ms + 0.01
        assert worker._price_chunk_ms(sims + 2) > ms
    assert worker._sims_for_price(10.0) == 0


def test_the_dearer_of_the_two_known_costs_counts_and_the_mean_chunk_is_the_limit() -> None:
    worker = _after_a_long_think()
    mean = worker._chunk_model()[4]
    worker._cm_last_fixed = 0.0  # a noisy fit may end at zero
    worker._recent_min_chunks = collections.deque([9.0, 30.0], maxlen=3)
    assert worker._small_chunk_fixed_ms() == 60.0
    worker._cm_last_fixed = 40.0
    assert worker._small_chunk_fixed_ms() == 80.0
    worker._recent_min_chunks.clear()
    assert worker._small_chunk_fixed_ms() == 80.0
    worker._cm_last_fixed = 100.0
    assert worker._small_chunk_fixed_ms() == mean
    assert worker._price_chunk_ms(16) == pytest.approx(mean)
    assert worker._sims_for_price(mean - 1.0) == 0


def test_without_a_fit_on_this_topology_a_small_chunk_still_costs_a_whole_one() -> None:
    """A rebuilt evaluator, or a pool that lost a device: nothing is known of
    its fixed cost, so the last chunk is not bet on the old one's."""
    worker = _after_a_long_think()
    worker._evaluator = object()
    for _ in range(4):
        _feed(worker, 2048, 240.0)
    assert worker._cm_prior_fixed is not None
    assert worker._small_chunk_fixed_ms() is None
    assert worker._price_chunk_ms(16) == worker._predict_chunk_ms(16) == pytest.approx(240.0)
    assert worker._sims_for_price(200.0) == 0


def test_a_fitted_model_prices_as_before() -> None:
    worker = _bare_worker()
    for sims in _START_UP:
        _feed(worker, sims, 8.0 + sims / 17.0)
    assert worker._chunk_model()[0]
    for sims in (16, 63, 500, 2048, 4096):
        assert worker._price_chunk_ms(sims) == worker._predict_chunk_ms(sims)
    for ms in (5.0, 30.0, 100.0, 300.0):
        assert worker._sims_for_price(ms) == worker._sims_for_ms(ms)


def test_a_small_chunk_is_judged_by_the_price_it_was_sized_with() -> None:
    """Judged against a whole chunk's time, one small chunk that ran as expected
    reads as a wild one, and the next moves shrink their chunks for nothing."""
    worker = _after_a_long_think()
    before = worker._chunk_overrun_hi()
    _feed(worker, 512, 8.0 + 512 / 17.0)
    assert worker._chunk_overrun_hi() < before + 0.1


# -- whole moves on a made-up device -------------------------------------------


@dataclass(frozen=True)
class _Device:
    """A chunk costs (fixed + sims / rate) x noise; from the first move on the
    fixed cost and the time per simulation are multiplied by the factors."""

    fixed: float = 8.0
    rate: float = 17.0
    noise: float = 0.05
    fixed_factor: float = 1.0
    time_factor: float = 1.0
    stall_share: float = 0.0
    stall_ms: float = 50.0

    def cost(self, rng: np.random.Generator, sims: int, *, started: bool) -> float:
        fixed, per_sim = self.fixed, 1.0 / self.rate
        if started:
            fixed, per_sim = fixed * self.fixed_factor, per_sim * self.time_factor
        ms = (fixed + sims * per_sim) * float(np.exp(rng.normal(0.0, self.noise)))
        return ms + (self.stall_ms if started and rng.random() < self.stall_share else 0.0)


class _MoveClock:
    def __init__(self, budget_ms: float) -> None:
        self.budget, self.now = budget_ms, 0.0

    def elapsed_ms(self) -> int:
        return int(self.now)

    def remaining_ms(self) -> int:
        return max(0, int(self.budget - self.now))


def _play(device: _Device, budget_ms: int, moves: int = 300) -> np.ndarray:
    """How long after its deadline each move ended (negative: unused time)."""
    rng = np.random.default_rng(11)
    worker = _bare_worker()
    for sims in _START_UP:
        _feed(worker, sims, device.cost(rng, sims, started=False))
    ends = []
    for _ in range(moves):
        worker._reset_batch_timing()
        clock: Any = _MoveClock(budget_ms)
        total = 0
        while True:
            sims = worker._time_capped_chunk(2048, clock, total)
            ms = device.cost(rng, sims, started=True)
            clock.now += ms
            _feed(worker, sims, ms)
            total += sims
            margin = worker._timed_stop_margin_ms(None, budget_ms, clock, total, fixed_time=True)
            if clock.now >= budget_ms or clock.remaining_ms() < margin:
                break
        ends.append(clock.now - budget_ms)
    return np.array(ends)


@pytest.mark.parametrize("budget_ms", [500, 1000, 2000])
@pytest.mark.parametrize("device", [
    _Device(fixed=3.0), _Device(noise=0.15), _Device(fixed_factor=3.0, noise=0.1),
    _Device(time_factor=2.0, fixed_factor=2.0, noise=0.1), _Device(stall_share=0.01, noise=0.1),
], ids=["steady", "noisy", "dearer calls since", "half as fast since", "stalls"])
def test_little_time_is_left_over_and_moves_do_not_end_late(device: _Device, budget_ms: int) -> None:
    """Before, 80 to 210 ms were left over in most of these cells.

    A clocked deadline sits `_CLOCK_SEARCH_SLACK_MS` and MoveOverheadMs before
    the end of the clock, and at that point the watchdog answers with the move
    of the last complete chunk. So a move that ends inside the slack costs
    nothing. At most 1 in 50 may end later than that, and that only where the
    device stalls or its speed varies by 15 %."""
    end = _play(device, budget_ms)
    assert float(np.mean(np.maximum(-end, 0.0))) < 70.0
    late = float(np.mean(end > _CLOCK_SEARCH_SLACK_MS))
    if device.stall_share or device.noise > 0.1:
        assert late <= 0.02
    else:
        assert late <= 0.01
    assert float(end.max()) < 100.0


def test_the_stop_margin_covers_a_minimal_chunk_at_twice_its_known_cost() -> None:
    worker = _after_a_long_think()
    clock: Any = _MoveClock(2000)
    clock.now = 1900.0
    margin = worker._timed_stop_margin_ms(None, 2000, clock, 30_000, fixed_time=True)
    real = 8.0 + _MIN_TIME_CAPPED_CHUNK / 17.0
    assert margin >= _DEFAULT_CHUNK_OVERRUN * real + 25.0  # and the reserve to finish the move
    assert margin < 60.0  # a whole chunk: over 150


# -- the real search with a slow stand-in evaluator ------------------------------


@pytest.mark.parametrize(("noise", "slowdown"), [(0.05, 1.0), (0.2, 1.0), (0.1, 2.0)])
def test_a_real_search_fills_its_move_and_ends_in_time(
    monkeypatch: pytest.MonkeyPatch, noise: float, slowdown: float,
) -> None:
    worker, evaluator = slow_worker(monkeypatch, chunk_sims=512, row_ms=0.2, noise=noise)
    worker.calibrate_chunk_model()
    evaluator.slowdown = slowdown
    chunks = spy_chunks(monkeypatch, worker)
    budget_ms, unused, small_ends = 2000, [], 0
    for _ in range(4):
        worker.reset_tree()
        chunks.clear()
        started = evaluator.clock.now
        worker.run(
            from_fen(FREE_QUEEN), stop_event=threading.Event(), deadline=Deadline(budget_ms, now=started),
            max_nodes=None, fixed_time_margin=True,
        )
        took = (evaluator.clock.now - started) * 1000.0
        assert took <= budget_ms + _CLOCK_SEARCH_SLACK_MS
        unused.append(budget_ms - took)
        small_ends += chunks[-1][0] < 512
    whole_chunk_ms = 512 * 0.2 * slowdown
    assert float(np.mean(unused)) < 0.75 * whole_chunk_ms
    assert small_ends >= 1
