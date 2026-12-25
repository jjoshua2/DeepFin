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


def _table(heading: str) -> list[list[str]]:
    lines = _said().split(f"\n{heading}\n", 1)[1].splitlines()
    first = next(i for i, x in enumerate(lines) if x.startswith("|"))
    last = next(i for i, x in enumerate(lines[first:], first) if not x.startswith("|"))
    return [[c.strip().strip("*") for c in x.strip("|").split("|")] for x in lines[first + 2:last]]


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
    for row, way in zip(rows[4:5] * 2, (GOT, GOT["at_own_temperature"]), strict=True):
        low, high = way["factor_at_the_intervals_ends"]
        assert f"{way['factor']:.1f} [{low:.1f}, {high:.1f}]" in row
    head = _said().split("\n## Verdict\n")[0]
    first, second, theirs = (GOT["leads"][f"{e.OURS}_{x}"] for x in (e.SMALL, e.LARGE, e.PUBLISHED))
    assert f"is {first['point']:.0f} Elo [{first['interval'][0]:.0f}, {first['interval'][1]:.0f}] ahead of T35's net" in head
    assert f"{-second['point']:.0f} [{-second['interval'][1]:.0f}, {-second['interval'][0]:.0f}] behind its net after 10.0M" in head
    assert f"leads ours by {-theirs['point']:.0f} [{-theirs['interval'][1]:.0f}, {-theirs['interval'][0]:.0f}]: CARD USE" in head
    assert -theirs["interval"][0] < e.PUBLISHED_ZONES[1]
    assert f"T35 needed {GOT['factor']:.1f} times our games" in head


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
    assert f"it is {_bent(stock):.1f} to {_bent(own):.1f}" in _said()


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
    assert f"it would have to be worth {GOT['leads'][f'{e.OURS}_{e.SMALL}']['interval'][0]:.0f} Elo to us" in said


def test_every_net_read_as_its_reference_on_the_card() -> None:
    seen = READINGS["on_the_card"]
    assert set(seen) == set(e.NETS)
    assert all(x["prior"] < 0.0008 < e.AGREE and x["value"] < 0.0001 and (x["positions"], x["same_first_move"]) == (164, 1.0) for x in seen.values())
    assert max(READINGS["most_mib"].values()) < e.CAP_MIB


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
    small, large = (GOT["leads"][f"{e.OURS}_{x}"] for x in (e.SMALL, e.LARGE))
    assert "MORE FROM A GAME" in line
    assert "no claim is made" in line
    assert f"{small['point']:.0f} Elo [{small['interval'][0]:.0f}, {small['interval'][1]:.0f}] ahead" in line
    assert f"{-large['point']:.0f} [{-large['interval'][1]:.0f}, {-large['interval'][0]:.0f}] behind" in line
