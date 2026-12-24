"""scripts/line_pace.py: the same line without any gain must fail, whatever the hours were like."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import line_pace as lp


def _log(path: Path, first: int, rows: list[tuple[float, float]]) -> Path:
    """A supervisor's log. ``rows``: (seconds of the generation, milliseconds an update)."""
    text = ["2026-12-24 06:00:00 driver 1 begins"]
    for g, (whole, ms) in enumerate(rows, first):
        text += [f"validated A-{g} after {whole:.2f}s",
                 "health " + json.dumps({"generation": g, "ns": int(whole * 1e9), "train_wall_s": ms * 270 / 1000, "updates": 270, "line": "A"})]
    path.write_text("\n".join(text) + "\n")
    return path


BUSY, CALM = (437.0, 185.0), (336.0, 131.0)
LL = [BUSY] * 90 + [CALM] * 30


def _word(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    code = lp.main(list(argv))
    return code, capsys.readouterr().out.splitlines()[-1].partition(":")[0]


def _read(tmp: Path, capsys: pytest.CaptureFixture[str], after: list[tuple[float, float]], *more: str) -> tuple[int, str]:
    a, b = _log(tmp / "a.log", 496, LL), _log(tmp / "b.log", 616, after)
    return _word(capsys, "--before", str(a), "--after", str(b), "--last", "735", *more)


@pytest.mark.parametrize("after", [LL, [CALM] * 120, LL[::-1]])
def test_no_gain_at_all_does_not_pay(tmp_path: Path, capsys: pytest.CaptureFixture[str], after: list[tuple[float, float]]) -> None:
    """The first registered rule passed the second of these: 336 is below the median of all of LL, 437."""
    assert _read(tmp_path, capsys, after) == (lp.DOES_NOT_PAY, "DOES NOT PAY")


@pytest.mark.parametrize(("seconds", "word"), [(267.0, "PAYS"), (305.4, "PAYS"), (305.6, "DOES NOT PAY")])
def test_the_limit_is_a_tenth_faster_than_the_quiet_hours_before(tmp_path: Path, capsys: pytest.CaptureFixture[str], seconds: float, word: str) -> None:
    assert _read(tmp_path, capsys, [(seconds, 131.0)] * 120)[1] == word


def test_busy_hours_of_a_faster_line_do_not_count_against_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _read(tmp_path, capsys, [(400.0, 185.0)] * 95 + [(267.0, 131.0)] * 25) == (lp.PAYS, "PAYS")


@pytest.mark.parametrize("after", [
    [(267.0, 131.0)] * 119,                               # one generation short of 735
    [(267.0, 150.0)] * 120,                               # no quiet hour
    [(267.0, 150.0)] * 99 + [(267.0, 131.0)] * 21,        # 19 of 21 have both neighbours
    [(267.0, 131.0), (267.0, 150.0)] * 60])               # quiet one at a time
def test_too_little_to_read_is_no_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str], after: list[tuple[float, float]]) -> None:
    assert _read(tmp_path, capsys, after) == (lp.NOT_READ, "NOT READ")


def test_twenty_quiet_generations_are_enough(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _read(tmp_path, capsys, [(267.0, 150.0)] * 98 + [(267.0, 131.0)] * 22) == (lp.PAYS, "PAYS")


def test_generations_after_the_last_are_left_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _read(tmp_path, capsys, [CALM] * 120 + [(200.0, 131.0)] * 400) == (lp.DOES_NOT_PAY, "DOES NOT PAY")


def test_a_generation_that_a_resume_wrote_again_counts_once(tmp_path: Path) -> None:
    log = _log(tmp_path / "a.log", 616, [CALM] * 5)
    log.write_text(log.read_text() * 2)
    assert len(lp.generations(log)) == 5
    assert lp.quiet(lp.generations(log), lp.QUIET_MS) == [617, 618, 619]


def test_the_record_names_the_values_that_the_program_uses() -> None:
    record = (Path(__file__).resolve().parents[1] / "docs/experiments/2026-12-24-rl-long-line-compiled-forward.md").read_text()
    assert f"at most {lp.QUIET_MS:g} ms an update" in record
    assert f"fewer than {lp.LEAST} quiet generations" in record
    assert f"at least {lp.GAIN:.2f} times as fast" in record
