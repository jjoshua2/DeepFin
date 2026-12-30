"""docs/experiments/2026-12-30-late-second-showing.md: its tables are those of the evidence file, and its estimates follow from them by the rule it states."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = DOCS / "2026-12-30-late-second-showing.md"
EVIDENCE = DOCS / "source/2026-12-30-late-second-showing/reading.json"
PLAN = DOCS / "2026-12-24-rl-long-line-after-2175.md"
TODAY = 0.17  # what today's second showing teaches the policy, a new row = 1
MINUS = "\N{MINUS SIGN}"


def _data() -> dict[str, Any]:
    return json.loads(EVIDENCE.read_text())


def _rows(start: str) -> list[list[str]]:
    """The body of the one table whose head begins so, without the emphasis."""
    lines = RECORD.read_text().splitlines()
    (at,) = [i for i, x in enumerate(lines) if x.startswith(f"| {start}")]
    out: list[list[str]] = []
    for x in lines[at + 2:]:
        if not x.startswith("|"):
            break
        out.append([c.strip() for c in x.replace("**", "").strip("|").split("|")])
    return out


def _signed(x: float, digits: int) -> str:
    return f"{x:+.{digits}f}".replace("-", MINUS)


def _after_a_stage(factor: float, slope: float) -> float:
    """Elo after 650 generations from A-3255, when each counts for ``factor`` of today's."""
    return slope * math.log(1 + (factor - 1) * 650 / (3255 + 650))


def _by_the_rule(window: int) -> dict[str, Any]:
    (row,) = [x for x in _data()["estimates_by_the_rule"] if (x["window"], x["second_showing_at_age_1"]) == (window, TODAY)]
    return row


def test_the_evidence_file_is_the_one_that_the_record_names():
    assert hashlib.sha256(EVIDENCE.read_bytes()).hexdigest() in RECORD.read_text()


def test_the_table_of_fading_is_the_evidence():
    read = _data()["policy"]["by_age"]
    table = _rows("Generations since the row was new")
    assert len(table) == len(read) == 9
    for cells, x in zip(table, read, strict=True):
        low, high = x["interval"]
        assert cells[0] == "{}–{}".format(*x["ages"])
        assert cells[1] == f"{_signed(x['change'], 3)} [{_signed(low, 3)}, {_signed(high, 3)}]"
        assert cells[2] == ("1" if x["ages"] == [1, 2] else "{:.2f} [{:.2f}, {:.2f}]".format(x["left"], *x["left_interval"]))
        assert abs(x["left"] - x["change"] / read[0]["change"]) < 0.006


def test_the_first_estimate_follows_from_the_fading_by_the_rule():
    line = {float(k): v["left"] for k, v in _data()["straight_line_ages_1_to_17"].items()}
    a_generation = (line[16.0] - line[4.0]) / 12
    for cells, window in zip(_rows("Window, generations"), (4, 8, 16), strict=True):
        x = _by_the_rule(window)
        # The mean over the ages 1 to W of a straight line is its value in the middle.
        assert abs(line[4.0] + a_generation * ((window + 1) / 2 - 4) - x["mean_left"]) < 0.015
        assert abs(1 - (1 - TODAY) * x["mean_left"] - x["second_showing"]) < 0.01
        assert abs((1 + x["second_showing"]) / (1 + TODAY) - x["rows_factor"]) < 0.01
        assert (int(cells[0]), cells[1].split(" ")[0]) == (window, _signed(_after_a_stage(x["rows_factor"], 160), 1))
        assert abs(_after_a_stage(x["rows_factor"], 160) - x["elo_after_650"]) < 0.06
        assert cells[2] == _signed(_after_a_stage(x["rows_factor"], 75), 1)
        assert cells[3] == "{} to {}".format(*(_signed(z, 1) for z in x["noise_by_the_rule"]))
        assert max(x["elo_after_650"], *x["noise_by_the_rule"]) < 5  # the rule as written says stop


def test_the_second_estimate_corrected_by_the_toy_straddles_the_limit():
    data = _data()
    movement = data["policy_movement_a_generation"]["2290"]
    pool = [round(movement * slope) for slope in (23 / 0.0297, 1040)]  # Elo by unit of movement: by the lowest pair alone, and by the fit
    assert pool == [24, 32]
    for cells, window in zip(_rows("Window, generations"), (4, 8, 16), strict=True):
        gone = [1 - x["against_today"] for x in data["toy"]["runs"] if x["window"] == window and x["rate"] in (0.0005, 0.001)]
        assert len(gone) == 6  # two rates, three speeds of the target
        low, high = min(gone) * pool[0], max(gone) * pool[1]
        assert cells[4] == f"{_signed(low, 1)} to {_signed(high, 1)}"
        assert (low < 5 < high) == (window == 16)


def test_what_the_text_says_of_the_uncertain_worth_and_of_a_stage():
    text, left = RECORD.read_text(), 1 - (_by_the_rule(16)["rows_factor"] * (1 + TODAY) - 1)
    left /= 1 - TODAY
    ends = [_after_a_stage((2 - (1 - r) * left) / (1 + r), 160) for r in (-0.03, 0.40)]
    assert "Over the range of 0.17, −0.03 to 0.40, the +3.8 becomes {} to {}.".format(*(_signed(x, 1) for x in ends)) in text
    back = {gain: 0.5 * (1 + math.erf(-(5 + gain) / 10.7 / math.sqrt(2))) for gain in (3, 5)}
    assert f"goes BACK in {100 * back[3]:.0f}% of cases" in text
    kept = [gain - back[gain] * (5 + gain) for gain in (3, 5)]
    assert "Against a bridge about {} is left, or {} if the change is worth +5".format(*(_signed(x, 0) for x in kept)) in text


def test_the_plan_and_the_index_name_the_record_and_the_registered_row_stands():
    plan, index = PLAN.read_text(), (DOCS / "README.md").read_text()
    assert plan.count(f"({RECORD.name})") == 2
    assert "**Note of 2026-12-30: stage 2 is passed over,** and the row above stays as it was registered." in plan
    assert "| 2 | **A longer window with the same showings:** the second showing of a row at a random age of 1 to 16 generations instead of always 1 | costs no time." in plan
    assert index.count(f"({RECORD.name}) — **PASSED OVER (2026-12-30)") == 1
