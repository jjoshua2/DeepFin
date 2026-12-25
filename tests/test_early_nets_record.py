"""The record of the block against early Lc0 nets names the values and the digests that scripts/early_nets.py holds, and its verdict is what the
registered rule makes of the banked points."""

from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from scripts import early_nets as e

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = DOCS / "2026-12-24-early-lc0-nets.md"
SOURCE = DOCS / "source/2026-12-24-early-lc0-nets"
READINGS = json.loads((SOURCE / "readings.json").read_text(encoding="utf-8"))
RATED = ((1987, 2_352_568), (2137, 5_000_000), (2184, 10_007_270))      # T35's published ratings and the games behind them


def test_the_record_names_the_registered_values():
    text = RECORD.read_text(encoding="utf-8")
    for digest in (*(d for _, d in e.NETS.values()), e.BOOK_SHA):
        assert digest in text
    table = dict(re.findall(r"^\| `(\w+)` \| `(.+?)` \|", text, re.M))
    names = ("OPENINGS", "SEARCHES", "C", "FPU", "OWN_TEMPERATURE", "RUNG", "MAX_PLIES", "AGREE", "GAMES", "PUBLISHED_ZONES", "CAP_MIB", "NEED_MIB")
    assert {k: json.loads(x) for k, x in table.items()} == json.loads(json.dumps({k: getattr(e, k) for k in names}))


def test_the_record_names_every_word():
    text = RECORD.read_text(encoding="utf-8")
    source = Path(e.__file__).read_text(encoding="utf-8")
    words = set(re.findall(r'"([A-Z][A-Z ]{5,})"', source))
    assert words == {"UNREAD", "LESS FROM A GAME", "MORE FROM A GAME", "FOUR TIMES AS MUCH FROM A GAME", "LEVEL AT EQUAL WORK", "CARD USE", "MORE FROM A ROW"}
    assert all(f"| **{w}** |" in text for w in words)


# ---- the verdict, from the points of every opening

def _scores() -> dict[str, dict[int, float]]:
    return {k: {READINGS["first_opening"] + i: int(x) / 4 for i, x in enumerate(points)} for k, points in READINGS["points"].items()}


GOT = json.loads(json.dumps(e.read(_scores())))


def _said() -> str:
    """The verdict, without the registration below it."""
    return RECORD.read_text(encoding="utf-8").split("\n## The registration\n")[0]


def _signed(x: float) -> str:
    return f"{x:+.0f}".replace("-", "\N{MINUS SIGN}")


def _with_range(point: float, ends: list[float]) -> str:
    return f"{_signed(point)} [{', '.join(f'{x:.0f}' for x in ends)}]".replace("-", "\N{MINUS SIGN}")


def _ahead(lead: dict[str, Any]) -> str:
    return f"{lead['point']:.0f} Elo [{lead['interval'][0]:.0f}, {lead['interval'][1]:.0f}]"


def _behind(lead: dict[str, Any]) -> str:
    return f"{-lead['point']:.0f} [{-lead['interval'][1]:.0f}, {-lead['interval'][0]:.0f}]"


def _factor(way: dict[str, Any]) -> tuple[str, str]:
    return f"{way['factor']:.1f}", "[{:.1f}, {:.1f}]".format(*way["factor_at_the_intervals_ends"])


def _table(heading: str, which: int = 0) -> list[list[str]]:
    """The rows of a table below ``heading``, the first unless ``which`` says another, without its head and without bold type."""
    lines = _said().split(f"\n{heading}\n", 1)[1].splitlines()
    tables = [list(rows) for is_row, rows in itertools.groupby(lines, key=lambda x: x.startswith("|")) if is_row]
    return [[c.strip().strip("*") for c in x.strip("|").split("|")] for x in tables[which][2:]]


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
    bank = READINGS["decision"]
    assert set(READINGS["points"]) == {c["label"] for c in e.cells()} == set(READINGS["sha256"]["games"])
    assert all(len(x) == e.OPENINGS[1] and set(x) <= set("01234") for x in READINGS["points"].values())
    _same(GOT, {k: v for k, v in bank.items() if k not in ("missing", "small", "played_at")})
    assert (bank["word"], bank["clear"], bank["published"], bank["missing"], bank["small"]) == ("MORE FROM A GAME", True, "CARD USE", [], None)
    own = bank["at_own_temperature"]
    assert (own["word"], own["clear"], own["published"], own["same_words"]) == ("MORE FROM A GAME", True, "LEVEL AT EQUAL WORK", False)


def test_the_table_and_the_head_hold_the_leads() -> None:
    rows = _table("## Verdict")
    for row, other in zip(rows, (e.SMALL, e.LARGE, e.PUBLISHED), strict=False):
        assert other.removeprefix("published-") in row[0]
        cells = [GOT["leads"][f"{e.OURS}_{other}{suffix}"] for suffix in ("", "_own-temperature")]
        assert row[1:] == [x for c in cells for x in (f"{c['score'] + 1e-9:.3f}", _with_range(c["point"], c["interval"]))]
    first, second, theirs, tempered = (GOT["leads"][f"{e.OURS}_{x}"] for x in (e.SMALL, e.LARGE, e.PUBLISHED, f"{e.PUBLISHED}_own-temperature"))
    factor, ends = _factor(GOT)
    ours, small, large = (f"{e.GAMES[x] / 1e6:.{d}f}M" for x, d in ((e.OURS, 2), (e.SMALL, 2), (e.LARGE, 1)))
    lines = _said().splitlines()
    assert lines[2] == (f"**{GOT['word']} (2026-12-25): with {e.SEARCHES} searches our net {e.OURS} ({ours} games) is {_ahead(first)} ahead of T35's net after {small} games and "
                        f"{_behind(second)} behind its net after {large}. By the registered straight line T35 needed {factor} times our games for our strength {ends}.**")
    own = GOT["at_own_temperature"]
    assert (f"- **The published small net leads ours by {_behind(theirs)}: {GOT['published']}.** With each net's prior at its own best temperature it leads by {_behind(tempered)}, "
            f"and that word is {own['published']}. So this answer depends on how sharp the priors are.") in lines
    low, high = e.PUBLISHED_ZONES
    assert low < -theirs["interval"][1] < -theirs["interval"][0] < high
    assert f"It began at {high:.0f}, and the interval ends at {-theirs['interval'][0]:.0f}." in _said()


def test_the_table_and_the_text_name_the_words() -> None:
    own = GOT["at_own_temperature"]
    assert (own["word"], GOT["clear"], own["clear"]) == (GOT["word"], True, True)
    assert _table("## Verdict")[3:] == [
        ["What a game teaches", "", f"{GOT['word']},** `clear`", "", "the same word, `clear`"],
        ["T35's games over ours, F", "", " ".join(_factor(GOT)), "", " ".join(_factor(own))],
        ["The published net", "", GOT["published"], "", own["published"]]]
    assert f"**For our plans both words say the same.** {GOT['published']}: speed comes first, and its recipe is not copied. {own['published']}: the question is closed." in _said()
    small, large = (GOT["leads"][f"{e.OURS}_{x}"]["point"] for x in (e.SMALL, e.LARGE))
    assert "- **Expected:** 0 to +80 Elo against the first, \N{MINUS SIGN}80 to +20 against the second.\n" in RECORD.read_text(encoding="utf-8")
    assert small > 2 * 80
    assert -80 < large < 20
    assert "**The first lead is far above the expected 0 to +80.** The second lies inside the expected \N{MINUS SIGN}80 to +20." in _said()


def test_no_claim_is_made() -> None:
    """The rule: no claim from this block if the third wave gives another word. The tool compares both words."""
    assert not GOT["at_own_temperature"]["same_words"]
    assert "No claim is then made from this block.\n" in RECORD.read_text(encoding="utf-8").split("\n## The registration\n")[1]
    said = [x for x in _said().splitlines() if "claim" in x.lower()]
    for line, (start, end) in zip(said, (
            ("- **No claim is made from this block.** The rule asks for that when the third wave gives another word", "and for the published net it does."),
            ("- **Strength in general.** 64 searches, one search rule, one net a side.", "A claim of strength needs 100 and 256."),
            ("- **No text of ours uses the factor as a claim.** The rule says \"No claim is then made from this block\"", "`same_words` compares both words and is false."),
            ("- **Where the result is mentioned,** the text calls it a reading of one block", "says that no claim is made from it.")), strict=True):
        assert (line[:len(start)], line[-len(end):]) == (start, end)


def _share(small: float, large: float) -> float:
    return small / (small - large)


def _bent(share: float) -> float:
    """T35's games at our strength over ours, along its published ratings."""
    r = RATED[0][0] + share * (RATED[-1][0] - RATED[0][0])
    (a, x), (b, y) = next(z for z in itertools.pairwise(RATED) if z[0][0] <= r <= z[1][0])
    return x * (y / x) ** ((r - a) / (b - a)) / e.GAMES[e.OURS]


def _straight(share: float) -> float:
    return e.GAMES[e.SMALL] / e.GAMES[e.OURS] * (e.GAMES[e.LARGE] / e.GAMES[e.SMALL]) ** share


def test_the_other_ways_to_the_factor() -> None:
    assert (RATED[0][1], RATED[-1][1], RATED[-1][0] - RATED[0][0]) == (e.GAMES[e.SMALL], e.GAMES[e.LARGE], 197)
    leads, through = GOT["leads"], GOT["through_stockfish"]
    direct, own, stock = (_share(*x) for x in (
        (leads[f"{e.OURS}_{e.SMALL}"]["point"], leads[f"{e.OURS}_{e.LARGE}"]["point"]),
        (leads[f"{e.OURS}_{e.SMALL}_own-temperature"]["point"], leads[f"{e.OURS}_{e.LARGE}_own-temperature"]["point"]),
        (through[e.SMALL]["lead_through_stockfish"], through[e.LARGE]["lead_through_stockfish"])))
    assert _straight(direct) == pytest.approx(GOT["factor"])
    assert [r[-1] for r in _table("### How far to trust the factor")] == [
        f"{_straight(direct):.1f}", f"{_bent(direct):.1f}", f"{_straight(own):.1f} / {_bent(own):.1f}", f"{_straight(stock):.1f} / {_bent(stock):.1f}"]
    assert (f"- **The factor is rather too high.** Counted with T35's published ratings, or through Stockfish, it is {_bent(stock):.1f} to {_bent(own):.1f}. "
            "Every way gives more than 1.\n") in _said()
    every = [way(x) for way in (_straight, _bent) for x in (direct, own, stock)]
    assert min(every) > 1
    assert f"**All these ways lie between {min(every):.1f} and {max(every):.1f}.**" in _said()
    assert f"**The interval {_factor(GOT)[1]} holds the games only,**" in _said()


def test_the_two_readings_of_a_lead() -> None:
    through, said = GOT["through_stockfish"], _said()
    assert [through[x]["agrees"] for x in (e.SMALL, e.LARGE, e.PUBLISHED)] == [False, True, True]
    small, large = through[e.SMALL], through[e.LARGE]
    assert f"the games against Stockfish {_with_range(small['lead_through_stockfish'], small['interval'])}" in said
    assert f"behind the second ({_with_range(large['lead_through_stockfish'], large['interval'])})" in said
    apart = [x["direct"] - x["lead_through_stockfish"] for x in through.values()]
    assert min(apart) > 0
    assert f"They differ by {apart[0]:.0f} [" in said
    assert f"both agree: {apart[1]:.0f} and {apart[2]:.0f} apart" in said
    ratios = [x["direct"] / x["lead_through_stockfish"] for x in through.values()]
    assert f"Here it is {ratios[0]:.2f} for this net, but {ratios[1]:.2f} and {ratios[2]:.2f} for the others" in said
    apart = [GOT["leads"][f"{e.OURS}_{x}"]["point"] for x in (e.SMALL, e.LARGE)]
    rung = [GOT["leads"][f"{x}_{e.RUNG}"]["point"] for x in (e.LARGE, e.SMALL)]
    assert f"{apart[0] - apart[1]:.0f} Elo apart in their games against us and {rung[0] - rung[1]:.0f} in those against Stockfish" in said


CONSTANT = "### The common exploration constant does not act alike on every net"


def test_what_the_common_constant_acts_like() -> None:
    """A net whose values differ by less, or whose differences are worth more, explores more under the same constant."""
    worth, spread = (READINGS["value_scales"][k] for k in ("worth_of_a_unit", "spread"))
    by_spread, by_worth = _table(CONSTANT)
    nets = (e.SMALL, e.LARGE)
    assert by_spread[1:] == [f"{e.C * spread['A-614'] / spread[x]:.2f}" for x in nets]
    assert by_worth[1:] == [f"{e.C * worth[x][0] / worth['A-614'][0]:.2f}" for x in nets]
    assert "{:.3f} and {:.3f}, ours {:.3f}".format(*(spread[x] for x in (*nets, "A-614"))) in by_spread[0]
    assert "{} and {}, ours {}".format(*("{:.2f} [{:.2f}, {:.2f}]".format(*worth[x]) for x in (*nets, "A-614"))) in by_worth[0]


def test_which_net_shows_which_sign() -> None:
    """By the spread of the values only the older net acts like one with a larger constant, by the worth of a unit both do."""
    (head,) = [x for x in _said().splitlines() if x.startswith("| What the constant acts like, where ours has ")]
    assert [x.strip() for x in head.strip("|").split("|")] == [f"What the constant acts like, where ours has {e.C:.2f}", f"Net {e.SMALL}", f"Net {e.LARGE}"]
    by_spread, by_worth = ([float(x) for x in row[1:]] for row in _table(CONSTANT))
    assert by_spread[0] > 1.1 * e.C > by_spread[1]
    assert min(by_worth) > 1.1 * e.C
    assert f"So both signs hold for net {e.SMALL}, and only the second for net {e.LARGE}." in _said()


def test_the_plans_stay_as_they_are() -> None:
    assert "- **The plans stay as they are.** The word asks for no change, and it starts and stops nothing.\n" in _said()
    assert f"| **{GOT['word']}** |" in RECORD.read_text(encoding="utf-8").split("\n## The registration\n")[1]


def test_where_the_common_constant_would_change_the_word() -> None:
    """The point decides the word and the interval's end decides ``clear``, in both directions."""
    def read_with(against: str, elo: float) -> dict[str, Any]:
        """The rule's answer without the constant's effect: ``elo`` for us against the older net, or against us with the newer one."""
        moved = []
        for net, by in ((e.SMALL, -elo), (e.LARGE, elo)):
            x, by = GOT["leads"][f"{e.OURS}_{net}"], by if net == against else 0.0
            moved.append({**x, "point": x["point"] + by, "interval": [y + by for y in x["interval"]]})
        return e.games_word(*moved)

    rows = _table(CONSTANT, 1)
    assert [r[0] for r in rows] == [f"helps us against net {e.SMALL}", f"costs us strength against net {e.LARGE}"]
    for (_, unclear, other, word), against in zip(rows, (e.SMALL, e.LARGE), strict=True):
        at, changes = (int(x.removesuffix(" Elo")) for x in (unclear, other))
        assert [(x["word"], x["clear"]) for x in (read_with(against, at - 0.5), read_with(against, at + 0.5))] == [(GOT["word"], True), (GOT["word"], False)]
        assert [read_with(against, changes + d)["word"] for d in (-0.5, 0.5)] == [GOT["word"], word]
    assert [r[3] for r in rows] == ["LESS FROM A GAME", "FOUR TIMES AS MUCH FROM A GAME"]
    assert "**Which side this helps, and by how much, is unknown.**" in _said()


def test_the_other_measures_of_work_are_the_registrations() -> None:
    ours, theirs = (354, 202)
    registration = RECORD.read_text(encoding="utf-8").split("\n## The registration\n")[1]
    assert f"{theirs}M multiply-adds against our {ours}M), all plies as training rows, and 800 searches a move by Lc0's documentation" in registration
    rows = {r[0]: r[1:] for r in _table("### A game is one of several measures of work")}
    assert rows["Cost of one evaluation, multiply-adds"] == [f"{ours}M", f"{theirs}M"]
    assert rows["Searches for the same cost in play"] == [str(e.SEARCHES), f"{e.SEARCHES * ours / theirs:.0f}"]
    assert rows["Searches a move in self-play"] == ["100 on a quarter of the moves, 16 on the others", "800, by Lc0's documentation"]
    assert rows["Plies that become training rows"] == ["that quarter", "all"]


def test_every_net_read_as_its_reference_on_the_card() -> None:
    seen = READINGS["on_the_card"]
    assert set(seen) == set(e.NETS)
    assert all(x["prior"] < 0.0008 < e.AGREE and x["value"] < 0.0001 and (x["positions"], x["same_first_move"]) == (164, 1.0) for x in seen.values())
    assert max(READINGS["most_mib"].values()) < e.CAP_MIB
    assert "no prior was off by more than 0.0008 and no value by more than 0.0001, with the same first move in 164 of 164 positions, in all ten cells." in _said()


def test_the_second_count_agrees() -> None:
    """The second program shares no code with the reader; its intervals come from openings drawn again."""
    out = (SOURCE / "recount.out.txt").read_text(encoding="utf-8")
    assert out.startswith("games played through again: 4000 ")
    said = {m[1]: [float(x) for x in m.groups()[1:]] for m in re.finditer(r"^(\S+) +score [\d.]+ +([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]$", out, re.M)}
    assert set(said) == set(GOT["leads"])
    for k, x in GOT["leads"].items():
        assert said[k][0] == pytest.approx(x["point"], abs=0.06)
        assert said[k][1:] == pytest.approx(x["interval"], abs=4.0)
        assert f"{k:36s} {READINGS['points'][k]}\n" in out
    first = next(x for x in out.splitlines() if x.startswith("    direct minus through Stockfish"))
    point, low, high = (float(x) for x in re.findall(r"[+-][\d.]+", first))
    assert f"They differ by {point:.0f} [{low:.0f}, {high:.0f}]" in _said()
    twin = next(x for x in out.split("each net's prior", 1)[1].splitlines() if e.PUBLISHED in x)
    point, low, high = (float(x) for x in re.findall(r"[+-][\d.]+\b", twin.split(e.PUBLISHED)[1]))
    assert f"**{point:.0f} Elo of its lead [{low:.0f}, {high:.0f}] go away**" in _said()
    assert math.isclose(point, GOT["leads"][f"{e.OURS}_{e.PUBLISHED}_own-temperature"]["point"] - GOT["leads"][f"{e.OURS}_{e.PUBLISHED}"]["point"], abs_tol=0.06)


def test_the_index_names_the_verdict() -> None:
    line = next(x for x in (DOCS / "README.md").read_text(encoding="utf-8").splitlines() if "2026-12-24-early-lc0-nets.md#verdict" in x)
    small, large, theirs = (GOT["leads"][f"{e.OURS}_{x}"] for x in (e.SMALL, e.LARGE, e.PUBLISHED))
    own, tempered = GOT["at_own_temperature"], GOT["leads"][f"{e.OURS}_{e.PUBLISHED}_own-temperature"]
    factor, ends = _factor(GOT)
    low, high = re.findall(r"through Stockfish, it is ([\d.]+) to ([\d.]+)\.", _said())[0]
    through = GOT["through_stockfish"][e.SMALL]
    assert line.split(" \N{EM DASH} ", 1)[1] == (
        f"**{GOT['word']} (2026-12-25; the entry above is the registration).** {e.OURS} is {_ahead(small)} ahead of T35's net with as many games and {_behind(large)} behind the one "
        f"with {e.GAMES[e.LARGE] / 1e6:.1f}M. By the registered straight line T35 needed {factor} times our games {ends}; with its published ratings, or through Stockfish, it is "
        f"{low} to {high}. The published net leads ours by {_behind(theirs)} ({GOT['published']}), or by {-tempered['point']:.0f} with each prior at its own temperature "
        f"({own['published']}), so no claim is made from the block. Games are one of several measures of work; {e.SEARCHES} searches, one net a side. Against Stockfish the lead over "
        f"T35's equal net reads only {through['lead_through_stockfish']:.0f} [{through['interval'][0]:.0f}, {through['interval'][1]:.0f}]")
