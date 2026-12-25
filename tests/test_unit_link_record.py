"""The record of the SL base's distance cell names the values and the digests that scripts/unit_link.py holds, and its verdict is
what the registered rule makes of the banked points."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from scripts import unit_link as u

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = DOCS / "2026-12-24-unit-link.md"
READINGS = json.loads((DOCS / "source/2026-12-24-unit-link/readings.json").read_text(encoding="utf-8"))
TEXT = RECORD.read_text(encoding="utf-8")
Side = dict[int, float]


def test_the_record_names_the_registered_values():
    for digest in (*u.NETS.values(), u.BOOK[1], u.VP_DIGEST):
        assert digest in TEXT
    table = dict(re.findall(r"^\| `(\w+)` \| `(.+?)` \|", TEXT, re.M))
    assert {k: json.loads(x) for k, x in table.items()} == json.loads(json.dumps({
        "CHUNKS": u.CHUNKS, "COMMON": u.COMMON, "UPPER": u.UPPER, "PANEL": u.PANEL, "USUAL": u.USUAL, "BAND": u.BAND, "STEPS": u.STEPS,
        "NET_TERM": u.NET_TERM, "LAW": u.LAW, "LAW_SE": round(u.LAW_SE, 2), "PACE": u.PACE, "DYING_LEFT": u.DYING_LEFT,
        "ZONES": [z[0] for z in u.ZONES[:2]]}))


# ---- the verdict, from the points of every opening

def _side(name: str) -> Side:
    return {100 * int(c) + i: int(x) / 4 for c, points in READINGS["points"][name].items() for i, x in enumerate(points)}


SL, UPPER, USUAL, NEW, OLD, VP = (_side(x) for x in ("SL n2048", "SL n4096", "usual n4096", "new n2048", "old n2048", "old n1024"))
STEP, STEP_SE = u.STEPS["n2048-n4096"]
CHAIN = {"VM": (59.9, 44.6, 75.2), "VK": (17.6, 2.1, 33.2), "VN": (10.2, -10.9, 31.2), "VO": (-0.4, -21.2, 20.3), "repaired search": (29.5, 8.7, 50.4),
         "VP": (38.0, 17.2, 58.8)}          # nets 492-495 minus 244-247, as their records give them


def _joint(*terms: tuple[Side, float]) -> tuple[float, float]:
    """The sum of signed Elo and its error from the games, an opening counted once however many sides played it."""
    point, by_opening = 0.0, {}
    for scores, sign in terms:
        x, parts = u.part(scores, sign)
        point += x
        for i, e in parts.items():
            by_opening[i] = by_opening.get(i, 0.0) + e
    return point, math.sqrt(sum(e * e for e in by_opening.values()))


def _sl_minus(net: Side, *, usual: bool = False, more: float = 0.0, more_se: float = 0.0) -> tuple[float, float]:
    """The SL base minus a mean of four nets, over the known step between the opponents, with the rule's errors."""
    terms = [(UPPER, 1.0), (net, -1.0)]
    if usual:
        terms += [(USUAL, 1.0), ({i: UPPER[i] for i in USUAL}, -1.0)]
    point, se = _joint(*terms)
    return point + STEP + more, math.sqrt(se**2 + STEP_SE**2 + u.NET_TERM + more_se**2)


def _signed(x: float) -> str:
    return f"{x:+.0f}".replace("-", "\N{MINUS SIGN}")


def _range(point: float, se: float, places: int = 0) -> str:
    return "[" + ", ".join(f"{x:.{places}f}".replace("-", "\N{MINUS SIGN}") for x in u.interval(point, se)) + "]"


def _table(heading: str) -> list[list[str]]:
    """The rows of the first table below ``heading``, without its head and without bold type."""
    lines = TEXT.split(f"\n{heading}\n", 1)[1].splitlines()
    first = next(i for i, x in enumerate(lines) if x.startswith("|"))
    last = next(i for i, x in enumerate(lines[first:], first) if not x.startswith("|"))
    return [[c.strip().strip("*") for c in x.strip("|").split("|")] for x in lines[first + 2:last]]


def _section(heading: str) -> str:
    return re.split(r"\n##+ ", TEXT.split(f"\n{heading}\n", 1)[1])[0]


def _same(a: Any, b: Any) -> None:
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _same(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same(x, y)
    else:
        assert a == (pytest.approx(b, rel=1e-9) if isinstance(b, float) else b)


def test_the_verdict_follows_from_the_points() -> None:
    sides = {("SL", u.COMMON): SL, ("SL", u.UPPER): UPPER, ("usual", u.UPPER): USUAL, ("new", u.COMMON): NEW, ("old", u.COMMON): OLD}
    assert [len(x) for x in (*sides.values(), VP)] == [400, 400, 200, 400, 400, 1600]
    got, bank = json.loads(json.dumps(u.read(sides, VP))), READINGS["decision"]
    _same(got, {k: v for k, v in bank.items() if k not in ("missing", "played_at")})
    assert (bank["word"], bank["inside_one_zone"], bank["read_at"], bank["missing"]) == ("MONTHS", True, u.UPPER, [])
    assert set(READINGS["sha256"]["games"]) == set(READINGS["seconds"]) == {r["label"] for r in (*u.main_rows(), *u.later_rows(True))}
    assert f"in {sum(READINGS['seconds'].values()) / 60:.0f} minutes of a gap" in TEXT


def test_the_head_gives_the_word_the_distance_and_the_date() -> None:
    d, when = READINGS["decision"]["distance"], READINGS["decision"]["when"]
    head, follows = TEXT.split("\n## Verdict\n")[0], _section("### What follows")
    assert f"**MONTHS (2026-12-25): the SL base is {d['point']:.0f} Elo {_range(d['point'], d['se'])} ahead of the line's nets 612–615" in head
    g = [round(x, -2) for x in (when["generation"], *when["generation_interval"])]
    assert f"generation {g[0]:,.0f} [{g[1]:,.0f}, {g[2]:,.0f}]" in head
    assert f"{when['days']:.0f} days [{', '.join(f'{x:.0f}' for x in when['days_interval'])}] after A-615, at {u.PACE} generations a day" in head
    assert f"{when['days']:.0f} days [{', '.join(f'{x:.0f}' for x in when['days_interval'])}] if growth" in follows
    one, se = _joint((SL, 1.0), (NEW, -1.0))
    assert f"at a single opponent the distance is {one:.0f} {_range(one, math.hypot(se, 5.0))}" in head
    late = u.when(one, math.hypot(se, 5.0))
    days = f"{late['days']:.0f} {{}}[{', '.join(f'{x:.0f}' for x in late['days_interval'])}]"
    assert "after " + days.format("days ") in head
    assert days.format("") + " when read at one opponent" in follows
    assert f"{round(when['days'], -1):.0f} to {round(late['days'], -1):.0f} days, range {when['days_interval'][0]:.0f} to {late['days_interval'][1]:.0f}" in head
    assert "the number is provisional" in head
    about = f"about {round(d['point'], -1):.0f} to {round(one, -1):.0f}"
    assert about in head
    assert about in follows


def test_the_distance_and_the_three_parts_of_its_error() -> None:
    d, said = READINGS["decision"]["distance"], _section("### The distance")
    full = f"{d['point']:.0f} {_range(d['point'], d['se'])}"
    assert f"**D = {u.elo(sum(UPPER.values()) / 400):.0f} + {-u.elo(sum(NEW.values()) / 400):.0f} + {STEP:.0f} = {full}**" in said
    assert f"Drawing the openings again gives {full}" in said
    assert f"**The SL base was too strong for the common opponent:** {sum(SL.values()) / 400:.3f} against 2,048 nodes, where {u.BAND[1]} was the limit" in said
    games, step, nets = (1.96 * x for x in (d["games_only_se"], STEP_SE, math.sqrt(u.NET_TERM)))
    assert f"are ±{games:.0f} from the games, ±{step:.0f} from the step and ±{nets:.0f} from the nets" in TEXT
    assert math.hypot(games, step, nets) == pytest.approx(1.96 * d["se"])


def test_the_table_of_scores() -> None:
    for row, s in zip(_table("## Verdict"), (SL, UPPER, USUAL, NEW, OLD, VP), strict=True):
        p, n = sum(s.values()) / len(s), len(s)
        se = math.sqrt(sum((x - p) ** 2 for x in s.values()) / (n - 1) / n)
        assert row[2:] == [f"{n:,}", f"{p:.3f} {_range(p, se, 3)}", _signed(u.elo(p))]


def test_the_dates_at_both_readings() -> None:
    one, se = _joint((SL, 1.0), (NEW, -1.0))
    for row, (point, sd) in zip(_table("### When the line is level"), (_sl_minus(NEW), (one, math.hypot(se, 5.0))), strict=True):
        w = u.when(point, sd)
        assert row[0].startswith(f"{point:.0f}, ")
        assert row[1] == f"{w['generation']:,.0f} [{', '.join(f'{x:,.0f}' for x in w['generation_interval'])}]"
        assert row[2] == f"{w['days']:.0f} [{', '.join(f'{x:.0f}' for x in w['days_interval'])}]"
        assert u.zone(u.interval(point, sd)[0]) == u.zone(point) == u.zone(u.interval(point, sd)[1]) == "MONTHS"
    said = _section("### When the line is level")
    assert f"to {READINGS['decision']['when']['generation'] / u.LAST:.0f} times the generations there are" in said
    assert f"is +{u.LAW * math.log(2):.0f} Elo at any later date" in said
    assert f"about {u.DYING_LEFT:.0f} Elo are left" in said
    assert f"**Read at one opponent, 2,048 nodes, the distance is 478 + 59 = {one:.0f} {_range(one, math.hypot(se, 5.0))}**" in TEXT


def test_the_steps_between_the_opponents() -> None:
    """The second one does not agree with Stockfish's own, and the decision file does not say so."""
    rows = _table("### The two steps between the opponents")
    for row, name, seen in zip(rows, u.STEPS, (u.difference(VP, OLD), u.difference(SL, UPPER)), strict=True):
        s = u.step(name, seen)
        allowed = 1.96 * math.hypot(s["se"], u.STEPS[name][1])
        assert row[1:5] == [f"{_signed(s['point'])} {_range(s['point'], s['se'])}", f"{s['stockfish_only']:.0f}", _signed(s["differs_by"]), f"±{allowed:.0f}"]
        if not s["agrees"]:
            assert f"The difference is {s['differs_by'] / math.hypot(s['se'], u.STEPS[name][1]):.1f} standard errors" in TEXT
        assert row[5] == ("agrees" if s["agrees"] else "does not agree")
    assert [r[5] for r in rows] == ["agrees", "does not agree"]
    far = sorted(1 / (1 + 10 ** ((x - u.elo(sum(NEW.values()) / 400)) / 400)) for x in (STEP, u.difference(SL, UPPER)["point"]))
    assert f"would score about {far[0]:.2f} to {far[1]:.2f} there [C]" in TEXT
    assert "step_n1024_n2048" in READINGS["decision"]["reported"]
    assert "step_n2048_n4096" not in READINGS["decision"]["reported"]


def test_the_usual_search_is_weaker() -> None:
    x = READINGS["decision"]["reported"]["usual_minus_panel_search"]
    assert not x["stronger"]
    said = _section("### The SL base's usual search")
    assert f"{_signed(x['point'])} {_range(x['point'], x['se'])}" in said
    point, se = _sl_minus(NEW, usual=True)
    assert f"{point:.0f} {_range(point, se)} ahead" in said


def test_what_800_direct_becomes() -> None:
    more, more_se = sum(x[0] for x in CHAIN.values()), math.sqrt(sum(((x[2] - x[1]) / 3.92) ** 2 for x in CHAIN.values()))
    grown = READINGS["decision"]["reported"]["new_minus_old"]["point"]
    then, now, pair = _sl_minus(OLD), _sl_minus(OLD, more=more, more_se=more_se), _sl_minus(OLD, usual=True, more=more, more_se=more_se)
    full = [f"{p:.0f} {_range(p, se)}" for p, se in (then, now, pair)]
    assert [r[1] for r in _table('### What "800 direct" becomes')] == [
        f"{_sl_minus(NEW)[0]:.0f}", _signed(grown), full[0], f"{_signed(more)} {_range(more, more_se)}", full[1],
        _signed(READINGS["decision"]["reported"]["usual_minus_panel_search"]["point"]), full[2]]
    said = _section('### What "800 direct" becomes')
    assert [float(x.replace("\N{MINUS SIGN}", "-")) for x in re.findall(r"(?<=[ ])[+\N{MINUS SIGN}]\d+\.\d", said)] == [x[0] for x in CHAIN.values()]
    assert f"{pair[0]:.0f} stands against a direct match that was saturated" in said
    usual = _sl_minus(OLD, usual=True)
    assert f"about {round(800 - then[0], -1):.0f} to {round(800 - usual[0], -1):.0f} less" in said
    assert f"that distance is {full[0]}, or {usual[0]:.0f} {_range(*usual)} with the SL base's usual search" in said
    # the direct match gave a lower bound only, so it bounds the ratio from above and leaves it open
    assert f"nominal point of 759 it would be {pair[0] / 759:.2f}, with the upper end of its nominal interval, 1,061, {pair[0] / 1061:.2f}." in said
    assert "stays open" in said
    higher = u.difference(SL, UPPER)["point"] - STEP
    assert f"at one opponent every distance in this table is {higher:.0f} higher" in said
    assert f"counts at most {pair[0] / 610:.1f} here ({(pair[0] + higher) / 610:.1f} with the {higher:.0f} more), and there is no lower limit" in said
    assert f"({round(800 - then[0] - higher, -1):.0f} to {round(800 - usual[0] - higher, -1):.0f} at one opponent)" in said
    assert f"are {math.exp((800 - then[0]) / u.LAW):.1f} times the generations ({round(800 - then[0] - higher, -1):.0f} are {math.exp((800 - then[0] - higher) / u.LAW):.1f} times)" in said
    law = u.LAW * math.log(u.CENTRE["new"] / u.CENTRE["old"])
    assert f"more than the law since net 495 ({math.exp((grown - law) / u.LAW):.1f} times)" in said
    assert f"({u.PACE} for 216, {u.PACE / 216:.1f} times)" in said


def test_the_new_nets_minus_the_older_ones() -> None:
    x, said = READINGS["decision"]["reported"]["new_minus_old"], _section("### Nets 612–615 minus 492–495")
    e, se = math.log(u.CENTRE["new"] / u.CENTRE["old"]), math.sqrt(x["se"] ** 2 + 2 * u.NET_TERM)
    law, law_se = u.LAW * e, u.LAW_SE * e
    assert f"**{_signed(x['point'])} {_range(x['point'], se)}** [M]" in said
    assert f"{_signed(law)} {_range(law, law_se)} and the dying rate {_signed(u.DYING_LEFT * (math.exp(120 / 276) - 1))} [C]" in said
    over, over_se = x["point"] - law, math.hypot(se, law_se)
    assert f"{over:.0f} more {_range(over, over_se)}, {over / over_se:.1f} standard errors" in said
    assert f"is still {_signed(u.elo(sum(NEW.values()) / 400) - u.elo(sum(VP.values()) / 1600) + u.STEPS['n1024-n2048'][0])} [C]" in said
    w = (u.LAW_SE**-2, (e / se) ** 2)
    law = (w[0] * u.LAW + w[1] * x["point"] / e) / sum(w)
    days = (u.CENTRE["new"] * math.exp(READINGS["decision"]["distance"]["point"] / law) - u.LAST) / u.PACE
    assert f"lift 158 to about {law:.0f} and bring the 50 days to {days:.0f} [C, roughly]" in said
    both = CHAIN["VP"][0] + x["point"]          # the nets 492-495 stand in both with opposite signs, so their own luck is taken out
    both_se = math.sqrt((20.8 / 1.96) ** 2 + se**2 - 2 * u.NET_TERM)
    assert f"they give {_signed(both)} {_range(both, both_se)} from generation 445.5 to 613.5, where the law gives {_signed(u.LAW * math.log(613.5 / 445.5))} [C]" in said


@pytest.mark.parametrize("name", ["2026-12-23-rl-scratch-long-line.md", "2026-12-24-rl-long-line-compiled-forward.md", "2026-12-17-rl-scratch-fill-and-sl-gap.md",
                                  "README.md"])
def test_the_records_that_join_the_two_units_quote_this_reading(name: str) -> None:
    text = (DOCS / name).read_text(encoding="utf-8")
    d, x = READINGS["decision"]["distance"], READINGS["decision"]["reported"]["new_minus_old"]
    assert re.search(rf"\b{d['point']:.0f} (?:Elo )?{re.escape(_range(d['point'], d['se']))}", text)
    assert "2026-12-24-unit-link.md#" in text
    one = u.difference(SL, NEW)         # the check of the step failed, so no record gives the first number alone
    assert "provisional" in text
    assert f"{one['point']:.0f} {_range(one['point'], math.hypot(one['se'], 5.0))}" in text
    if name != "2026-12-17-rl-scratch-fill-and-sl-gap.md":
        assert re.search(rf"\{_signed(x['point'])} (?:Elo )?\[{x['interval'][0]:.0f}, {x['interval'][1]:.0f}\]", text)


def test_the_second_count_agrees() -> None:
    """The second program shares no code with the reader; its intervals come from openings drawn again and may differ by a few Elo."""
    out = (DOCS / "source/2026-12-24-unit-link/recount.out.txt").read_text(encoding="utf-8")
    assert out.startswith("games replayed: 6800 ")
    got = [[float(x) for x in re.findall(r"[+-]\d+\.\d", line)] for line in out.splitlines() if "[" in line and "openings" not in line]
    reported = READINGS["decision"]["reported"]
    one = u.difference(SL, NEW)
    want = [(READINGS["decision"]["distance"]["point"], READINGS["decision"]["distance"]["interval"]),
            (one["point"], u.interval(one["point"], math.hypot(one["se"], 5.0))),
            (reported["new_minus_old"]["point"], reported["new_minus_old"]["interval"]),
            (reported["step_n1024_n2048"]["point"], reported["step_n1024_n2048"]["interval"])]
    for (point, low, high), (p, (lo, hi)) in zip(got, want, strict=False):
        assert point == pytest.approx(p, abs=0.06)
        assert (low, high) == pytest.approx((lo, hi), abs=5.0)
    assert len(got) == 6
