"""Tests for opt-in, pair-aligned arena overlap scheduling."""

from concurrent.futures import Future

import pytest

from scripts.bt4_node_odds_match import drive_cohorts


def test_ready_cohort_progresses_before_other_cohort_stockfish_returns():
    slow = Future()
    ready = Future()
    ready.set_result(7)
    seen = []

    def first():
        seen.append("first:submitted")
        yield (slow,)
        seen.append(("first:applied", slow.result()))

    def second():
        seen.append("second:submitted")
        yield (ready,)
        seen.append(("second:applied", ready.result()))
        slow.set_result(8)

    drive_cohorts([first(), second()])
    assert seen == [
        "first:submitted", "second:submitted", ("second:applied", 7), ("first:applied", 8)
    ]


def test_failed_opponent_future_is_not_silently_skipped():
    bad = Future()
    bad.set_exception(RuntimeError("invalid opponent result"))

    def cohort():
        yield (bad,)
        bad.result()

    with pytest.raises(RuntimeError, match="invalid opponent result"):
        drive_cohorts([cohort()])
