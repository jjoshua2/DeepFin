"""scripts/line_pace.py: the same line without any gain must fail, whatever the hours were like."""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from scripts import line_pace as lp


Rows = Sequence[tuple[float | None, float]]


def _log(path: Path, first: int, rows: Rows) -> Path:
    """A supervisor's log. ``rows``: (seconds of the generation, None when it could not know them; milliseconds an update)."""
    text = ["2026-12-24 06:00:00 driver 1 begins"]
    for g, (whole, ms) in enumerate(rows, first):
        ns = None if whole is None else int(whole * 1e9)
        text += [f"validated A-{g}", "health " + json.dumps({"generation": g, "ns": ns, "train_wall_s": ms * 270 / 1000, "updates": 270, "line": "A"})]
    path.write_text("\n".join(text) + "\n")
    return path


BUSY, CALM = (437.0, 185.0), (336.0, 131.0)
LL = [BUSY] * 90 + [CALM] * 30


def _word(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    code = lp.main(list(argv))
    return code, capsys.readouterr().out.splitlines()[-1].partition(":")[0]


def _read(tmp: Path, capsys: pytest.CaptureFixture[str], after: Rows, *more: str) -> tuple[int, str]:
    a, b = _log(tmp / "a.log", 496, LL), _log(tmp / "b.log", 616, after)
    return _word(capsys, "--before", str(a), "--after", str(b), "--last", "735", *more)


@pytest.mark.parametrize("after", [LL, [CALM] * 120, LL[::-1]])
def test_no_gain_at_all_does_not_pay(tmp_path: Path, capsys: pytest.CaptureFixture[str], after: Rows) -> None:
    """The first registered rule passed the second of these: 336 is below the median of all of LL, 437."""
    assert _read(tmp_path, capsys, after) == (lp.DOES_NOT_PAY, "DOES NOT PAY")


@pytest.mark.parametrize(("seconds", "word"), [(267.0, "PAYS"), (305.4, "PAYS"), (305.6, "DOES NOT PAY")])
def test_the_limit_is_a_tenth_faster_than_the_quiet_hours_before(tmp_path: Path, capsys: pytest.CaptureFixture[str], seconds: float, word: str) -> None:
    assert _read(tmp_path, capsys, [(seconds, 131.0)] * 120)[1] == word


def test_busy_hours_of_a_faster_line_do_not_count_against_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _read(tmp_path, capsys, [(400.0, 185.0)] * 95 + [(267.0, 131.0)] * 25) == (lp.PAYS, "PAYS")


@pytest.mark.parametrize("after", [
    [(267.0, 131.0)] * 119,                               # one generation short of 735
    [(320.0, 150.0)] * 120,                               # no quiet hour, and too slow over all of them
    [(320.0, 150.0)] * 99 + [(267.0, 131.0)] * 21,        # 19 of 21 have both neighbours
    [(320.0, 131.0), (320.0, 150.0)] * 60,                # quiet one at a time
    [BUSY] * 120])                                        # the line before, in busy hours only
def test_too_little_to_read_is_no_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str], after: Rows) -> None:
    assert _read(tmp_path, capsys, after) == (lp.NOT_READ, "NOT READ")


def test_twenty_quiet_generations_are_enough(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _read(tmp_path, capsys, [(320.0, 150.0)] * 98 + [(267.0, 131.0)] * 22) == (lp.PAYS, "PAYS")


@pytest.mark.parametrize(("after", "word"), [
    ([(305.4, 185.0)] * 120, "PAYS"),
    ([(305.4, 185.0)] * 100 + [(5000.0, 185.0)] * 20, "PAYS"),  # the median, whatever the slowest hours were like
    ([(305.6, 185.0)] * 120, "NOT READ"),
    ([(290.0, 185.0)] * 98 + [(320.0, 131.0)] * 22, "DOES NOT PAY")])  # enough quiet ones: they alone decide
def test_a_busy_line_pays_when_all_its_hours_together_are_fast_enough(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], after: Rows, word: str) -> None:
    """Other work only makes a generation slower, so what is fast enough in busy hours is fast enough. The other way round nothing follows."""
    assert _read(tmp_path, capsys, after)[1] == word


def test_a_few_busy_generations_are_no_reading(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = _log(tmp_path / "a.log", 496, LL), _log(tmp_path / "b.log", 717, [(267.0, 150.0)] * 19)
    assert _word(capsys, "--before", str(a), "--after", str(b), "--last", "735") == (lp.NOT_READ, "NOT READ")


def test_a_yardstick_of_too_few_quiet_generations_is_no_reading(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    b = _log(tmp_path / "b.log", 616, [(267.0, 131.0)] * 120)
    for calm, word in ((21, "NOT READ"), (22, "PAYS")):  # the first and the last have no quiet neighbour: 19 and 20 count
        a = _log(tmp_path / "a.log", 496, [BUSY] * 90 + [CALM] * calm)
        assert _word(capsys, "--before", str(a), "--after", str(b), "--last", "735")[1] == word


def test_a_generation_whose_time_nobody_knows_is_left_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The supervisor writes ``"ns": null`` when it seals a finished job whose start it has lost. The job's training was timed all the same."""
    fast = (267.0, 131.0)
    line = lp.generations(_log(tmp_path / "x.log", 616, [fast, fast, (None, 131.0), fast, fast]))
    assert lp.quiet(line, lp.QUIET_MS) == [617, 619]
    assert _read(tmp_path, capsys, [fast] * 60 + [(None, 131.0)] + [fast] * 58 + [(None, 131.0)]) == (lp.PAYS, "PAYS")  # 735 is there too
    assert _read(tmp_path, capsys, [(None, 131.0)] * 120) == (lp.NOT_READ, "NOT READ")


def test_generations_after_the_last_are_left_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _read(tmp_path, capsys, [CALM] * 120 + [(200.0, 131.0)] * 400) == (lp.DOES_NOT_PAY, "DOES NOT PAY")


def test_a_generation_that_a_resume_wrote_again_counts_once(tmp_path: Path) -> None:
    log = _log(tmp_path / "a.log", 616, [CALM] * 5)
    log.write_text(log.read_text() * 2)
    assert len(lp.generations(log).seconds) == 5
    assert lp.quiet(lp.generations(log), lp.QUIET_MS) == [617, 618, 619]
