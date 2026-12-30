"""docs/experiments/2026-12-30-late-second-showing.md: its tables are those of the evidence file, its estimates follow from them, and the numbers that carry
the decision are the calculated ones wherever they are told: in the record, in the plan's notes and in the index. The words around them are free."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = DOCS / "2026-12-30-late-second-showing.md"
EVIDENCE = DOCS / "source/2026-12-30-late-second-showing/reading.json"
PLAN = DOCS / "2026-12-24-rl-long-line-after-2175.md"
INDEX = DOCS / "README.md"
TODAY = 0.17  # what today's second showing teaches the policy, a new row = 1
LIMIT = 5  # Elo, the rule's
MINUS = "\N{MINUS SIGN}"


def _data() -> dict[str, Any]:
    return json.loads(EVIDENCE.read_text())


def _plain(path: Path) -> str:
    return path.read_text().replace("**", "")


def _line(path: Path, start: str) -> str:
    """The one line that begins so, without the emphasis."""
    (line,) = [x for x in _plain(path).splitlines() if x.startswith(start)]
    return line


def _rows(start: str) -> list[list[str]]:
    """The body of the one table whose head begins so, without the emphasis."""
    lines = _plain(RECORD).splitlines()
    (at,) = [i for i, x in enumerate(lines) if x.startswith(f"| {start}")]
    out: list[list[str]] = []
    for x in lines[at + 2:]:
        if not x.startswith("|"):
            break
        out.append([c.strip() for c in x.strip("|").split("|")])
    return out


def _signed(x: float, digits: int = 0) -> str:
    return f"{x:+.{digits}f}".replace("-", MINUS)


def _signed_in(text: str) -> list[str]:
    return re.findall(rf"[+{MINUS}]\d+(?:\.\d+)?", text)


def _gain(factor: float, generations: float, slope: float, start: int = 3255) -> float:
    """Elo after so many generations, when each counts for ``factor`` of today's."""
    return slope * math.log(1 + (factor - 1) * generations / (start + generations))


def _slopes() -> list[float]:
    """Elo an e-fold: by the law, at form B's most, and of a line that stands."""
    then = _data()["calculated_afterwards"]
    law, most, stands = then["elo_an_e_fold"].values()
    return [law, most, stands / math.log(1 + then["stage"] / then["from_generation"])]


def _days() -> float:
    then = _data()["calculated_afterwards"]
    return then["days"] * then["generations_a_day"]


def _by_the_rule(window: int) -> dict[str, Any]:
    (row,) = [x for x in _data()["estimates_by_the_rule"] if (x["window"], x["second_showing_at_age_1"]) == (window, TODAY)]
    return row


def _factor(mean_left: float, today: float = TODAY) -> float:
    return (2 - (1 - today) * mean_left) / (1 + today)


def _factor_32() -> float:
    """The shares left between the ages of the table, averaged over the ages 1 to 32."""
    read = [(x["mean_age"], x["left"]) for x in _data()["policy"]["by_age"]]

    def left(age: float) -> float:
        for (a, x), (b, y) in itertools.pairwise(read):
            if a <= age <= b:
                return x + (y - x) * (age - a) / (b - a)
        assert age < read[0][0]
        return read[0][1]

    return _factor(sum(left(q) for q in range(1, 33)) / 32)


def _noise(window: int) -> tuple[float, float, float, float]:
    """Estimate 2 corrected by the toy: the least and the largest share of the noise that goes away, and what they are worth."""
    data = _data()
    rates = {r for rs in data["calculated_afterwards"]["toy_rates_like_the_real_net"].values() for r in rs}
    gone = [1 - x["against_today"] for x in data["toy"]["runs"] if x["window"] == window and x["rate"] in rates]
    assert (sorted(rates), len(gone)) == ([0.0005, 0.001, 0.002], 9)  # and three speeds of the target
    movement = data["policy_movement_a_generation"]["2290"]
    # Elo by unit of movement, from the study of the optimiser: by the lowest pair alone, and by the fit.
    low, high = (round(movement * slope) for slope in (23 / 0.0297, 1040))
    assert (low, high) == (24, 32)
    return min(gone), max(gone), min(gone) * low, max(gone) * high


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
    (late,) = [x["left"] for x in read if x["ages"] == [14, 17]]
    said = f"{10 * round(10 * late)}%"
    assert (_plain(RECORD) + _line(INDEX, "- [2026-12-30 · Would a longer") + _line(PLAN, "> - [What a row teaches")).count(f"fter 14 to 17 generations about {said}") == 2
    assert f"about {said} of it is left after 14 to 17 generations" in _line(INDEX, "- [2026-12-30 · Would a longer")


def test_the_rule_is_told_with_the_numbers_that_it_was_written_with():
    written = " ".join(_data()["rule_written_before_the_reading"])
    told = _plain(RECORD).partition("## The rule, written before any net was read")[2].partition("\n## ")[0]
    numbers = re.findall(r"\d+(?:\.\d+)?", re.sub(r"Estimate \d", "", told))
    assert len(numbers) > 20
    assert not [x for x in numbers if x not in re.findall(r"\d+(?:\.\d+)?", written) and x != f"{1 + TODAY}"]
    assert f"Both below {_signed(LIMIT)} for every window up to 16: not worth it" in told
    assert f"One of them at {_signed(LIMIT)} or more" in told


def test_the_facts_of_the_reading_are_the_evidence():
    text, data = _plain(RECORD), _data()
    rows, (first, last) = data["rows"], (data["rows"]["nets"][0], data["rows"]["nets"][-1])
    assert "Rows of generations {} to {}".format(*rows["generations"]) in text
    assert f"{rows['trained']:,} trained rows and {rows['held_out']:,} held-out ones" in text
    assert text.count(f"generations, {first} to {last}") + text.count(f"generations {first} to {last}") == 2
    assert f"since net {rows['net_before']}" in text
    for said, x in (("shown yet read", data["policy"]["not_yet_shown"]), ("small from the start,", data["value"]["by_age"][0])):
        assert f"{said} {_signed(x['change'], 3)} [{_signed(x['interval'][0], 3)}, {_signed(x['interval'][1], 3)}]" in text
    moved = data["policy_movement_a_generation"]
    assert f"{moved['2290']:.3f} against {moved['600']:.3f} at 600" in text
    assert f"Ages above {data['policy']['by_age'][-1]['ages'][1]} generations" in text
    times = data["working_copies_last_changed"]
    assert f"last changed at {times['PLAN.txt'][:5]}" in text
    assert times["first net's losses (451)"][:5] in text


def test_the_estimates_by_the_rule_follow_from_the_fading_and_say_stop():
    line = {float(k): v["left"] for k, v in _data()["straight_line_ages_1_to_17"].items()}
    a_generation = (line[16.0] - line[4.0]) / 12
    for cells, window in zip(_rows("Window, generations"), (4, 8, 16), strict=True):
        x = _by_the_rule(window)
        # The mean over the ages 1 to W of a straight line is its value in the middle.
        assert abs(line[4.0] + a_generation * ((window + 1) / 2 - 4) - x["mean_left"]) < 0.015
        assert abs(_factor(x["mean_left"]) - x["rows_factor"]) < 0.01
        after = _gain(x["rows_factor"], 650, 160)
        assert abs(after - x["elo_after_650"]) < 0.06
        interval = " [{:.1f}, {:.1f}]".format(*x["interval_games_only"]) if window == 16 else ""
        assert cells[:3] == [str(window), _signed(after, 1) + interval, _signed(_gain(x["rows_factor"], 650, 75), 1)]
        assert cells[3] == "{} to {}".format(*(_signed(z, 1) for z in x["noise_by_the_rule"]))
        assert max(after, *x["noise_by_the_rule"]) < LIMIT
    assert "about {:.2f} of a new row where today's teaches {}, so a generation would count for {:.2f} of today's".format(
        _by_the_rule(16)["second_showing"], TODAY, _by_the_rule(16)["rows_factor"]) in _plain(RECORD)
    assert f"about {_by_the_rule(16)['second_showing']:.2f} of a new row where today's teaches {TODAY}." in _line(PLAN, "> - [What a row teaches")


def test_the_corrected_second_estimate_straddles_the_limit_for_window_16_alone():
    for cells, window in zip(_rows("Window, generations"), (4, 8, 16), strict=True):
        _, _, low, high = _noise(window)
        assert cells[4] == f"{_signed(low, 1)} to {_signed(high, 1)}"
        assert (low < LIMIT < high) == (window == 16)
    least, most, _, _ = _noise(16)
    by_the_rule = 100 * (1 - _by_the_rule(16)["mean_left"]) * 15 / 31
    assert f"{100 * least:.0f} to {100 * most:.0f}% of the standing noise for window 16 and not about {by_the_rule:.0f}%" in _plain(RECORD)
    assert "for noise, 24 to 32 Elo at today's movement" in _plain(RECORD)
    assert f"window 16 straddles the limit of {_signed(LIMIT)}" in _line(RECORD, "- The rule was written down")


def test_what_the_way_of_averaging_and_the_uncertain_worth_do_to_window_16():
    text, read = _plain(RECORD), _data()["policy"]["by_age"]
    steps = sum(x["left"] * sum(x["ages"][0] <= q <= x["ages"][1] for q in range(1, 17)) for x in read) / 16
    line = {float(k): v["left"] for k, v in _data()["straight_line_all_ages"].items()}
    through_all = line[4.0] + (line[16.0] - line[4.0]) / 12 * (8.5 - 4)
    assert "With the steps of the table the {} is {}, with a line through all ages {}.".format(
        *(_signed(_gain(f, 650, 160), 1) for f in (_by_the_rule(16)["rows_factor"], _factor(steps), _factor(through_all)))) in text
    left = (2 - _by_the_rule(16)["rows_factor"] * (1 + TODAY)) / (1 - TODAY)
    ends = [_signed(_gain(_factor(left, r), 650, 160), 1) for r in (-0.03, 0.40)]
    assert f"Over the range of {TODAY}, −0.03 to 0.40, the +3.8 becomes {ends[0]} to {ends[1]}." in text


def test_the_gain_over_time():
    factor, table = _by_the_rule(16)["rows_factor"], _rows("Growth of the line, Elo an e-fold")
    for cells, slope in zip(table, _slopes(), strict=True):
        assert cells[0].split(",")[0] == f"{slope:.0f}"
        assert cells[1:] == [_signed(_gain(factor, 650, slope), 1), _signed(_gain(factor, _days(), slope), 1), _signed(slope * math.log(factor))]
    assert _signed(_data()["estimates_by_the_rule"][2]["elo_in_the_end"]) == table[0][3]
    then, text = _data()["calculated_afterwards"], _plain(RECORD)
    assert f"from A-{then['from_generation']}, at {then['generations_a_day']} generations a day" in text
    assert f"| After a stage of {then['stage']} | After {then['days']} days |" in text
    assert f"Form B has at most {_slopes()[1]:.0f}" in text


def test_the_estimate_for_window_32_lies_above_the_limit():
    factor, (law, most, _) = _factor_32(), _slopes()
    assert _gain(factor, 650, law) > LIMIT
    said = _line(RECORD, "For window 32 estimate 1 is")
    assert _signed_in(said) == [_signed(_gain(factor, 650, law), 1), _signed(LIMIT), _signed(_gain(factor, 650, most), 1), *(_signed(_gain(factor, _days(), s)) for s in (law, most))]
    assert "above the rule's limit" in said
    assert "extrapolation" in said
    for told in (_line(INDEX, "- [2026-12-30 · Would a longer"), _line(PLAN, "> - By the rule written before")):
        assert re.search(r"window 32 the estimate of faster learning lies above it, as an extrapolation", told)


def test_the_decision_is_told_alike_with_its_horizon():
    """The gain of window 16: after a stage and after 14 days, each from form B's most to the law, and for a line that stands."""
    factor, (law, most, stands) = _by_the_rule(16)["rows_factor"], _slopes()
    noise = [_signed(x, 1) for x in _noise(16)[2:]]  # the other estimate, corrected
    gains = [*(_signed(_gain(factor, 650, s)) for s in (most, law)), *noise, *(_signed(_gain(factor, _days(), s)) for s in (most, law)), _signed(_gain(factor, _days(), stands), 1)]
    for told in (_line(RECORD, "PASSED OVER"), _line(PLAN, "Second note of 2026-12-30"), _line(INDEX, "- [2026-12-30 · Would a longer")):
        assert _signed_in(told) == gains
        assert re.search(r"passed over\b.*\bfor now\b", told, re.IGNORECASE)
        assert "14 days" in told
        assert "16 generations" in told
        assert not re.search(r"\bonce\b", told)  # faster learning goes on for as long as the change stays
    text = _plain(RECORD)
    assert "Nobody has run the nets again." in text
    by_the_rule = _line(PLAN, "> - By the rule written before")
    assert "nobody has run the nets again" in by_the_rule
    assert "{} to {}".format(*noise) in by_the_rule
    reopened = text.partition("## What would reopen it")[2].partition("\n## ")[0]
    assert "form A" in reopened
    assert "next change of the recipe" in reopened
    assert f"a loop {factor:.2f} times as fast" in reopened


def test_what_a_stage_and_a_replay_test_would_see():
    text, then = _plain(RECORD), _data()["calculated_afterwards"]
    seen, spread, test = 1.645 + 0.8416, then["reading_sd"], then["replay_test"]  # one-sided 5%, in four cases of five
    assert f"a standard deviation of {spread} Elo, and only about {_signed(seen * spread)} is seen in four cases of five" in text
    back = {gain: 0.5 * (1 + math.erf(-(5 + gain) / spread / math.sqrt(2))) for gain in (3, 5)}
    assert f"goes BACK in {100 * back[3]:.0f}% of cases" in text
    kept = [_signed(gain - back[gain] * (5 + gain)) for gain in (3, 5)]
    assert f"Against a bridge about {kept[0]} is left at that moment, or {kept[1]} if the change is worth +5" in text

    updates = test["generations"] * test["arms"] * test["seeds"] * test["updates_a_generation"]
    training = updates / test["updates_a_second"] / 3600
    games = [test["direct_pairs"] / 400 * m / 60 for m in test["minutes_for_400_pairs"]]
    direct = seen * test["interval_of_400_pairs"] / 1.96 * math.sqrt(400 / test["direct_pairs"])
    said = _line(RECORD, "- A replay test could show the one-time part, but not the faster learning.")
    assert f"{updates:,} updates, {training:.1f} card hours" in said
    assert f"{test['direct_pairs']:,} pairs, {games[0]:.1f} to {games[1]:.1f} hours" in said
    assert f"over {test['generations']} generations" in said
    assert f"within the {test['generations']} generations" in said
    assert "a replay test could show the one-time part but not the faster learning" in _line(RECORD, "PASSED OVER")
    faster = _gain(_by_the_rule(16)["rows_factor"], test["generations"], 160, test["from_generation"])
    outside = direct / test["direct_elo_for_one_against_stockfish"]
    low, high = _noise(16)[2:]
    assert _signed_in(said) == [_signed(direct), _signed(outside), _signed(low, 1), _signed(outside, 1), _signed(high, 1), _signed(faster, 1)]

    def seen_in(interval: float) -> list[str]:
        """In how many of 100 cases the match sees the ends of that range and what it is made for, as they are printed, by the interval of 400 pairs."""
        error = outside / seen * interval / test["interval_of_400_pairs"]
        return [f"{50 * (1 + math.erf((round(gain, 1) / error - 1.645) / math.sqrt(2))):.0f}" for gain in (low, outside, high)]

    assert "{0} in {3}% of cases, {1} in {4}% and {2} in {5}%".format(*(_signed(x, 1) for x in (low, outside, high)), *seen_in(test["interval_of_400_pairs"])) in said
    assert f"±{test['interval_of_400_pairs']} for 400 pairs, is the author's own figure" in said
    assert "The studies have ±22, and with that the three cases are {}, {} and {}%".format(*seen_in(22)) in said

    hours, law, most = [training + x for x in games], *_slopes()[:2]
    price = _line(RECORD, "- The price of a test is not the reason.")
    assert f"{hours[0]:.0f} to {hours[1]:.1f} hours are about 100 generations" in price
    assert [round(h / 24 * then["generations_a_day"], -1) for h in hours] == [90, 100]
    now, later = [[s * math.log(end / (end - 100)) for s in (most, law)] for end in (3255 + 100, 3255 + _days())]
    assert "{:.1f} to {:.1f} Elo at A-3255, of which {:.1f} to {:.1f} are left after 14 days".format(*now, *later) in price
    assert later[1] < _gain(_by_the_rule(16)["rows_factor"], _days(), law)
    assert later[0] < _gain(_by_the_rule(16)["rows_factor"], _days(), most)
    assert f"about {test['generations_with_rows']} generations with their rows, about {test['generations_with_rows'] * test['gib_a_generation']:.0f} GiB" in text


def test_the_windows_of_others():
    """KataGo's published rule at our rows a generation, and the published run's."""
    kata, run = _data()["windows_of_others"].values()
    rows, c = kata["our_rows_a_generation"], kata["c"]

    def window(generation: int) -> float:
        return c * (1 + kata["b"] * ((generation * rows / c) ** kata["a"] - 1) / kata["a"]) / rows

    said = _line(RECORD, "- What others hold.")
    assert f"about {window(2300):.0f} generations at A-2300 and {window(3255):.0f} at A-3255, with our {rows:,} rows a generation" in said
    assert "held {} to {}".format(*run["generations"]) in said
    index = _line(INDEX, "- [2026-12-30 · Would a longer")
    assert "A published chess run held {} to {} generations".format(*run["generations"]) in index
    assert f"KataGo's rule would give about {window(2300):.0f} at our row counts, but nobody holds that" in index
    assert "W = 16 or 32" in _line(RECORD, "- Where the idea comes from:")


def test_the_plan_and_the_index_name_the_record_and_the_registered_row_stands():
    plan = PLAN.read_text()
    assert plan.count(f"]({RECORD.name})") == 2
    assert "| 2 | **A longer window with the same showings:** the second showing of a row at a random age of 1 to 16 generations instead of always 1 | costs no time." in plan
    assert INDEX.read_text().count(f"]({RECORD.name})") == 1
