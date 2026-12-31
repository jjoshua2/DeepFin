"""docs/experiments/2026-12-27-rl-long-line-whole-set.md: LQ is LO with the set that the test on the card timed, and with nothing else; its links end where LO's do; its reading at A-1455 is
LO's, and what the record says of it follows from the cells, as does what LS's record says of the closing reading at A-2175; and there is a way back. That its registered block is its table is tests/test_run_table_record.py's. A tiny line walks there and back in tests/test_run_older_net.py."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

import pytest

from scripts import run_block, run_chain, run_checks, run_table
from scripts.runs import lq

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = DOCS / "2026-12-27-rl-long-line-whole-set.md"
TEST = DOCS / "2026-12-26-beside-play-whole-set.md"
BEGINS, READ = 1335, ((975, 40.0), (1455, 30.0))  # where LQ goes on, and the two readings of the line with their limits


def _link(name: str, base: int) -> dict[str, Any]:
    return {"run": f"/o/{name}-20261231", "end_sha256": "e", "revision": "f" * 40, "claimed": 1, "base": base, "n": 120, "closed": None, "resignations": None}


def _chain(*lq_links: int) -> dict[str, Any]:
    """The line's chain with LO's four links, the reading at A-975, and so many links of LQ."""
    lo = [_link(f"LO-{i:02d}", 855 + 120 * (i - 1)) for i in range(1, 5)]
    mine = [_link(f"LQ-{i:02d}", BEGINS + 120 * (i - 1)) for i in lq_links]
    return {"fork": {"run": "/o/VP-20261222", "base": 495}, "links": [*lo, *mine], "readings": [{"reading": 1, "generation": 975, "goes_on": True}]}


def test_lq_is_lo_with_the_set_and_nothing_else():
    lo, new, timed = (run_table.load(x) for x in ("LO", "LQ", "BW"))
    given = {k for k in {*lo, *new} if lo.get(k) != new.get(k)}
    assert given == {"name", "record", "parent", "run_change", "chain", "seal_beside_ends", "block"}
    assert new["parent"] == {"kind": "LO-04", "line": "A", "chosen_by": "continues"}
    assert {**new["chain"], "links": 11} == lo["chain"]
    assert {**lo["run_change"], "forward_helpers": False} == new["run_change"] == timed["run_change"]
    assert new["seal_beside_ends"] is timed["seal_beside_ends"] is True
    assert new["block"] == {**timed["block"], "generations": 12}
    assert set(new["block"]) == {"generations", "lanes", "players_ahead", "older_net", "trainer_first"}
    assert [new["block"][k] for k in ("lanes", "players_ahead", "older_net", "trainer_first")] == [1, True, True, True]


def test_its_links_end_where_los_do():
    lo, new = (run_table.Table(run_table.load(x)) for x in ("LO", "LQ"))
    assert lo.chain is not None
    assert new.chain is not None
    assert (n := new.lines["A"].n) == lo.lines["A"].n == 120
    assert 855 + 4 * n == BEGINS
    assert BEGINS + lq.LINKS * n == 855 + lo.chain.links * n == 2175
    assert new.chain.links == lq.LINKS + 1  # with 7 the table is refused, because it has to have room for both readings
    with pytest.raises(ValueError, match=r"chain\.readings: the last one is held at the end of link 8, and there are 7"):
        run_table.Table({**run_table.load("LQ"), "chain": {**run_table.load("LQ")["chain"], "links": lq.LINKS}})
    text = RECORD.read_text()
    assert "| Links | 11 of 120 generations | 7 of 120, so both end at A-2175 |" in text
    assert "**The permit of the line says 7 links; the table says 8.**" in text


@pytest.mark.parametrize("name", ["LO-04", "LO-05"])
def test_the_line_may_go_on_in_it(name):
    """From A-1335, or from A-1455 by the amendment that the record provides for."""
    new = run_table.load("LQ")
    new = {**new, "parent": {**new["parent"], "kind": name}}
    run_chain.goes_on(run_checks.Checks(run_table.load("LO"), int(name[-2:])), run_table.Table(new))
    other = {**new, "chain": {**new["chain"], "days": 8}}
    with pytest.raises(ValueError, match=r"the readings of LO go on in LQ, and these differ: \['days'\]"):
        run_chain.goes_on(run_checks.Checks(run_table.load("LO"), 4), run_table.Table(other))


def test_the_reading_at_1455_is_los_and_due_after_the_first_link():
    lo, new = (run_table.Table(run_table.load(x)) for x in ("LO", "LQ"))
    assert new.chain is not None
    assert run_chain.due(_chain(), lo) is None  # none is held at the change
    chain = _chain(1)
    assert run_chain.generation(chain) == READ[1][0]
    assert run_chain.due(chain, new) == 1
    assert [x["least"] for x in new.chain.readings] == [least for _, least in READ]
    assert run_chain.tables(chain) == ["LO", "LQ"]
    after = {**_chain(*range(1, lq.LINKS + 1)), "readings": [{"reading": i + 1, "generation": g, "goes_on": True} for i, (g, _) in enumerate(READ)]}
    assert (run_chain.generation(after), run_chain.due(after, new)) == (2175, None)  # the closing reading is LP's


def test_which_net_plays():
    """The first two generations of a link by the last net of the link before, every other by the one before the last."""
    start = {"bases": {"A": BEGINS}, "block": run_table.load("LQ")["block"]}
    assert [run_checks.net_of(start, "A", g) for g in range(1336, 1341)] == [1335, 1335, 1336, 1337, 1338]
    assert run_block.older_net(start)
    assert run_block.trainer_first(start)


def test_the_way_back_is_a_table_that_the_code_takes():
    new = run_table.load("LQ")
    back = {**{k: v for k, v in new.items() if k not in ("block", "seal_beside_ends")}, "name": "LR", "parent": {**new["parent"], "kind": "LQ-03"},
            "run_change": {**new["run_change"], "forward_helpers": True}}
    t = run_table.Table(back)
    run_chain.goes_on(run_checks.Checks(new, 3), t)
    assert t.block is None
    assert not t.seal_beside_ends
    assert "LR" > "LQ" > "LO"
    assert "no `block`, no `seal_beside_ends`, and `run_change` names `forward_form` as now and `forward_helpers: true`. Its name comes later in the alphabet than `LQ`, so `LR`." in RECORD.read_text()


@pytest.mark.parametrize(("link", "generation"), [(1, 1455), (7, 2175)])
@pytest.mark.parametrize("bridge", [False, True])
def test_what_follows_can_begin_after_lq_under_a_later_name(link, generation, bridge):
    """LP's form A and its bridge, by the note of 2026-12-27 in that record. The bridge is ``LP`` without readings and begins only below the limit."""
    lp, new = run_table.load("LP"), run_table.load("LQ")
    last = [None, 30.0] if bridge else [30.0, None]
    table = {**lp, "name": "LR", "parent": {**lp["parent"], "kind": f"LQ-{link:02d}", "last_reading": last}, "chain": {**lp["chain"], **({"readings": []} if bridge else {})}}
    ended = _chain(*range(1, link + 1))
    if generation == 2175:
        ended["readings"].append({"reading": 2, "generation": 1455, "goes_on": True})
    d = {"run": ended["links"][-1]["run"], "generation": generation, "point": 29.9 if bridge else 30.0, **({"closing": True} if generation == 2175 else {"goes_on": not bridge})}
    chain = run_chain.begun_anew(ended, run_table.Table(new), d, {}, run_table.Table(table))
    assert (chain["fork"]["base"], chain["fork"]["tables"]) == (generation, ["LO", "LQ"])


def _numbers(record: Path, start: str) -> list[float]:
    """The numbers of the one table row that begins so, without its name."""
    line, = [x.replace("*", "") for x in record.read_text().splitlines() if x.replace("*", "").startswith(f"| {start}")]
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", line.partition(start)[2])]


def test_the_expected_times_follow_from_the_test():
    """A block has one first cycle and ten later ones; the test's cells have one of each."""
    first, later = (statistics.mean(x) for x in ((197, 193, 195, 208), (217, 215, 216, 222)))
    assert "| cells 1 to 4 | 197, 193, 195, 208 s | 217, 215, 216, 222 s |" in TEST.read_text()
    today = _numbers(RECORD, "A generation in LO's setting")[0]
    assert today == pytest.approx(statistics.mean((240.2, 248.6, 246.0, 249.1)), abs=0.5)
    assert _numbers(RECORD, "The first cycle of a block, seal to seal")[0] == pytest.approx(first, abs=0.6)
    assert _numbers(RECORD, "Every later cycle")[0] == pytest.approx(later, abs=0.6)
    block = today + first + 10 * later
    assert _numbers(RECORD, "A generation in a block of twelve [calculated] |")[0] == pytest.approx(block / 12, abs=0.6)
    assert _numbers(RECORD, "A block of twelve [calculated] |")[0] == pytest.approx(block / 60, abs=0.6)
    assert _numbers(RECORD, "A link of 120")[-2:] == [pytest.approx(10 * block / 3600, abs=0.06), pytest.approx(120 * today / 3600, abs=0.06)]
    slower = (today + first + 10 * 235) / 12
    assert 1 - slower / today == pytest.approx(0.05, abs=0.006)  # "above 235 s the set saves less than about 5%"


def test_the_verdict_of_the_test_is_the_one_that_leads_here():
    text, index = TEST.read_text(), (DOCS / "README.md").read_text()
    assert text.split("\n\n")[1].startswith("**THE WHOLE SET (2026-12-27): the ratio is 1.161 in blocks of twelve, between 1.143 and 1.180, over four quiet pairs.**")
    ratios = [float(x.split("|")[4]) for x in text.splitlines() if re.match(r"\| \d \| 2\d\d\.\d s \| 2\d\d\.\d s \| 1\.\d{3} \|", x)]
    assert ratios == [1.145, 1.179, 1.183, 1.138]
    for i, (new, now) in enumerate(((206.9, 240.2), (203.9, 244.4), (205.6, 247.3), (214.8, 247.6))):
        assert 12 / (1 + 11 * new / now) == pytest.approx(ratios[i], abs=0.002)
    assert "(2026-12-26-beside-play-whole-set.md) — **THE WHOLE SET (2026-12-27): 1.161 in blocks of twelve [1.143, 1.180]" in index
    ran = "from 2026-12-27 to 2026-12-28"
    assert f"(2026-12-27-rl-long-line-whole-set.md) — **RAN {ran}, A-1336 to A-1695; `LS` goes on from there.**" in index
    assert f"**[Ran {ran}](#the-start), A-1336 to A-1695.**" in RECORD.read_text()
    assert json.dumps(run_table.load("BW")["block"]["generations"]) == "3"  # the test's own table is as it was played


READINGS = {g: DOCS / name for g, name in ((975, "2026-12-24-rl-long-line-newer-pin/reading-a-975.json"), (1455, "2026-12-27-rl-long-line-whole-set/reading-a-1455.json"), (2175, "2026-12-28-rl-long-line-job-stays/reading-a-2175.json"))}
BLOCKS = ((0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13), (6, 7, 14, 15))  # the openings of a four's first net, its second and so on
RUNGS = {"256": "n2048", "100": "n768"}


def _block_scores(first: int, sims: str, rung: str | None = None) -> list[float]:
    """The four nets' scores at the reading's opponent (``rung``: another one), each from the wins and draws of its own 800 games."""
    cells = {k: v for p in READINGS.values() for k, v in json.loads(p.read_text())["cells"].items()}
    out = []
    for i, chunks in enumerate(BLOCKS):
        games = [cells[f"{rung or RUNGS[sims]}_A-{first + i}_s{sims}_c{c}"]["wins_draws_losses"] for c in chunks]
        assert [sum(x) for x in games] == [200] * 4
        out.append(sum(w + d / 2 for w, d, _ in games) / 800)
    return out


def _gains(new: int, old: int, sims: str, rung: str | None = None) -> list[float]:
    a, b = ([400 * math.log10(p / (1 - p)) for p in _block_scores(first, sims, rung)] for first in (new, old))
    return [x - y for x, y in zip(a, b, strict=True)]


def _ranged(point: float, bound: float) -> str:
    return f"+{point:.1f} [{point - bound:.1f}, {point + bound:.1f}]"


def _ratio(first: float, second: float, bounds: tuple[float, float, float]) -> str:
    """The second gain over the first with its range (Fieller), as the record prints it. ``bounds``: of the first gain, of the second, and of both together.
    From the third follows how far the errors of the two hang together: they share four nets."""
    a, b, both = (x**2 for x in bounds)
    shared = (both - a - b) / 2
    p, q, r = first**2 - a, first * second - shared, second**2 - b
    root = math.sqrt(q * q - p * r)
    return f"{second / first:.2f} times{{}} [{(q - root) / p:.2f}, {(q + root) / p:.2f}]"


def test_the_reading_at_1455_follows_from_its_cells():
    data = json.loads(READINGS[1455].read_text())
    decided, mine = data["decision"], data["calculated_by_the_author"]
    text = RECORD.read_text().partition("### The reading at A-1455")[2]
    assert hashlib.sha256(READINGS[1455].read_bytes()).hexdigest() in text
    decisive = _ranged(decided["at"]["256"]["point"], decided["at"]["256"]["bound"]).replace(" [", " Elo [")
    assert text.startswith(f"\n\n**{decisive} at 256 searches, where +30 was needed: the line goes on (2026-12-28).**")
    assert f"let the line go on:** {decisive} at 256 searches, across this change of the recipe." in RECORD.read_text().split("\n\n")[1]
    assert len(data["cells"]) == 32
    assert (decided["nets"], decided["least"], decided["goes_on"], decided["missing"]) == ({"new": [1452, 1453, 1454, 1455], "old": [972, 973, 974, 975]}, 30.0, True, [])
    for sims, nodes, limit, name in (("256", "2,048", "+30, passed", "**256, decides**"), ("100", "768", "none", "100")):
        at, gains = decided["at"][sims], _gains(1452, 972, sims)
        assert at["point"] == pytest.approx(statistics.mean(gains), abs=1e-9)
        assert [at["scores"][x] for x in ("new", "old")] == [pytest.approx(statistics.mean(_block_scores(g, sims)), abs=1e-12) for g in (1452, 972)]
        assert mine["gain_by_block_1452_minus_972_and_so_on"][sims] == [round(x, 1) for x in gains]
        gain = _ranged(at["point"], at["bound"])
        shown = f"**{gain}**" if sims == "256" else gain
        assert f"| {name} | {nodes} | {at['scores']['new']:.3f} | {at['scores']['old']:.3f} | {shown} | {limit} |" in text
        assert "{}, {}, {} and {}".format(*(f"+{x:.1f}" for x in gains)) in text


def test_the_gain_since_the_fork_and_its_slope_follow_from_the_cells():
    data = json.loads(READINGS[1455].read_text())
    text = RECORD.read_text().partition("### The reading at A-1455")[2]
    fork, at_100 = data["decision"]["against_the_fork"], data["calculated_by_the_author"]["against_the_fork_at_100"]
    before = json.loads(READINGS[975].read_text())["decision"]["at"]
    first = before["256"]["point"]
    assert fork["point"] == pytest.approx(statistics.mean(_gains(1452, 492, "256")), abs=1e-9)
    assert fork["point"] == pytest.approx(first + data["decision"]["point"], abs=1e-9)  # the two readings share the nets 972-975
    assert at_100["point"] == round(statistics.mean(_gains(1452, 492, "100")), 1)
    bound = 1.96 * math.sqrt(at_100["se"] ** 2 + 50)
    assert at_100["interval"] == pytest.approx([at_100["point"] - bound, at_100["point"] + bound], abs=0.1)
    assert f"**The line has gained {_ranged(fork['point'], fork['bound'])[1:].replace(' [', ' Elo [')} since the fork, A-495,**" in text
    assert "At 100 searches it is +{} [{}, {}].".format(at_100["point"], *at_100["interval"]) in text
    whole, since = (math.log(1453.5 / g) for g in (493.5, 973.5))
    assert f"**That is {fork['point'] / whole:.0f} Elo ± {fork['bound'] / whole:.0f} for each e-fold of generations** at 256 searches, and {at_100['point'] / whole:.0f} ± {bound / whole:.0f} at 100" in text
    at = data["decision"]["at"]["256"]
    assert f"The stretch since A-975 alone gives {at['point'] / since:.0f} ± {at['bound'] / since:.0f}." in text
    at_256, law = _ratio(first, at["point"], (before["256"]["bound"], at["bound"], fork["bound"])), since / (whole - since)
    ratio_100 = _ratio(before["100"]["point"], data["decision"]["at"]["100"]["point"], (before["100"]["bound"], data["decision"]["at"]["100"]["bound"], bound))
    assert (f"gave +{first:.1f}, the second 480 gave +{at['point']:.1f}** at 256 searches. That is {at_256.format(' as much')}. At 100 searches it is {ratio_100.format('')}. "
            f"By the logarithm it would be {law:.2f} times. That lies inside both ranges") in text
    for shown in (at_256, ratio_100):
        low, high = (float(x) for x in shown.partition("[")[2].rstrip("]").split(", "))
        assert low < law < high


def test_the_index_and_the_older_records_name_the_reading_at_1455():
    decided = json.loads(READINGS[1455].read_text())["decision"]
    at, fork = decided["at"]["256"], _ranged(decided["against_the_fork"]["point"], decided["against_the_fork"]["bound"])
    gain, link = _ranged(at["point"], at["bound"]).replace(" [", " Elo ["), "(2026-12-27-rl-long-line-whole-set.md#the-reading-at-a-1455)"
    assert f"**[The reading at A-1455]{link}: {gain} at 256 searches in 480 generations, limit +30, so the line goes on (2026-12-28).**" in (DOCS / "README.md").read_text()
    assert f"day four is read, and the line goes on.** {gain} at 256 simulations, where the limit was +30. Since the fork it is {fork}." in (DOCS / "2026-12-23-rl-scratch-long-line.md").read_text()
    assert f"Since the fork, A-495, the line has gained {fork[1:]}." in (DOCS / "README.md").read_text()
    for name in ("2026-12-23-rl-scratch-long-line.md", "2026-12-24-rl-long-line-newer-pin.md", "2026-12-24-rl-long-line-after-2175.md"):
        assert link in (DOCS / name).read_text()


LS_RECORD = DOCS / "2026-12-28-rl-long-line-job-stays.md"


def test_the_closing_reading_at_2175_follows_from_its_cells():
    data, text = json.loads(READINGS[2175].read_text()), LS_RECORD.read_text().partition("### The closing reading at A-2175")[2]
    decided, mine = data["decision"], data["calculated_by_the_author"]
    assert hashlib.sha256(READINGS[2175].read_bytes()).hexdigest() in text
    assert (decided["nets"], decided["closing"], decided["generation"], decided["since"], decided["missing"], decided["unread"]) == (
        {"new": [2172, 2173, 2174, 2175], "old": [1452, 1453, 1454, 1455]}, True, 2175, 1455, [], None)
    assert decided["point"] == decided["at"]["256"]["point"] >= 30
    assert text.startswith(f"\n\n**{_ranged(decided['point'], decided['at']['256']['bound']).replace(' [', ' Elo [')} at 256 searches, where +30 was needed: the line goes on unchanged (2026-12-30).**")
    assert len(data["cells"]) == 64
    assert sum(sum(x["wins_draws_losses"]) for x in data["cells"].values()) == 12_800
    assert "So 64 cells with 12,800 games were played" in text
    for sims, rung, nodes, limit, name in (("256", "n2048", "2,048", "+30, passed", "**256, decides**"), ("100", "n1024", "1,024", "none", "100")):
        at, gains = decided["at"][sims], _gains(2172, 1452, sims, rung)
        assert decided["opponents"][sims][-1] == rung
        assert at["point"] == pytest.approx(statistics.mean(gains), abs=1e-9)
        assert at["interval"] == pytest.approx([at["point"] - at["bound"], at["point"] + at["bound"]], abs=1e-9)
        assert [at["scores"][x] for x in ("new", "old")] == [pytest.approx(statistics.mean(_block_scores(g, sims, rung)), abs=1e-12) for g in (2172, 1452)]
        assert mine["gain_by_block_2172_minus_1452_and_so_on"][sims] == [round(x, 1) for x in gains]
        gain = _ranged(at["point"], at["bound"])
        shown = f"**{gain}**" if sims == "256" else gain
        assert f"| {name} | {nodes} | {at['scores']['new']:.3f} | {at['scores']['old']:.3f} | {shown} | {limit} |" in text
    by_block = ["{}, {}, {} and {}".format(*(f"+{x:.1f}" for x in mine["gain_by_block_2172_minus_1452_and_so_on"][sims])) for sims in ("256", "100")]
    assert f"at 256 searches give {by_block[0]}, at 100 {by_block[1]}." in text
    # against 768 nodes, the first opponent at 100 searches: played, above 0.75, and without a word in the decision
    first, other = statistics.mean(_block_scores(2172, "100")), mine["gain_at_100_against_768_nodes_which_does_not_count"]
    assert first == pytest.approx(decided["first_scores"]["100"]["new"], abs=1e-12)
    assert first > 0.75
    assert f"the newer four had scored {first:.3f} at 100 searches against 768 nodes" in text
    assert other["point"] == round(statistics.mean(_gains(2172, 1452, "100")), 1)
    assert "**Against 768 nodes the gain is +{} [{}, {}].**".format(other["point"], *other["interval"]) in text


def test_the_stretches_up_to_2175_and_their_differences_follow_from_the_evidence():
    data, text = json.loads(READINGS[2175].read_text()), LS_RECORD.read_text().partition("### Is the growth slower than before?")[2]
    mine, middle = data["calculated_by_the_author"], {g: g - 1.5 for g in (495, 975, 1455, 2175)}
    stretches = [(old, new, *(json.loads(READINGS[new].read_text())["decision"]["at"]["256"][x] for x in ("point", "bound"))) for old, new in ((495, 975), (975, 1455), (1455, 2175))]
    fork = mine["against_the_fork_at_256"]
    assert fork["point"] == round(statistics.mean(_gains(2172, 492, "256")), 1) == round(sum(x[2] for x in stretches), 1)
    bound = 1.96 * math.sqrt(fork["se"] ** 2 + 50)
    assert fork["interval"] == pytest.approx([fork["point"] - bound, fork["point"] + bound], abs=0.1)
    slopes = []
    for old, new, gain, wide in (*stretches, (495, 2175, fork["point"], bound)):
        folds = math.log(middle[new] / middle[old])
        name, last = "All three" if (old, new) == (495, 2175) else f"A-{old} to A-{new}", new == 2175 and old == 1455
        row = f"| {f'**{name}**' if last else name} | {f'**{new - old}**' if last else f'{new - old:,}'} | {folds:.2f} | "
        shown = "+{} [{}, {}]".format(gain, *fork["interval"]) if old == 495 and new == 2175 else _ranged(gain, wide)  # the author's own range is kept to one decimal
        assert row + f"{shown} | {gain / folds:.0f} ± {wide / folds:.0f} |" in text
        slopes.append(gain / folds)
    before = json.loads(READINGS[1455].read_text())["decision"]["against_the_fork"]
    folds = math.log(middle[1455] / middle[495])
    assert f"against the first two together ({before['point'] / folds:.0f} ± {before['bound'] / folds:.0f})." in text
    words = []
    for key, other in (("elo_an_e_fold_minus_that_of_the_stretch_before_at_256", slopes[1]), ("elo_an_e_fold_minus_that_from_495_to_1455_at_256", before["point"] / folds)):
        d = mine[key]
        assert d["point"] == pytest.approx(slopes[2] - other, abs=0.02)
        assert d["interval"][0] < 0 < d["interval"][1]  # so "not established"
        words.append("{:+.0f} [{:+.0f}, {:+.0f}]".format(d["point"], *d["interval"]).replace("-", "\u2212"))
        assert "[{:+.0f}, {:+.0f}]".format(*d["drawn"]).replace("-", "\u2212") in text
    assert f"The last one is {words[0]} Elo an e-fold against the one before, and {words[1]} against the first two together" in text
    assert "**The line has gained {} Elo [{}, {}] since the fork, A-495,**".format(fork["point"], *fork["interval"]) in text


def test_the_index_and_the_other_records_name_the_reading_at_2175():
    at = json.loads(READINGS[2175].read_text())["decision"]["at"]["256"]
    gain, link = _ranged(at["point"], at["bound"]).replace(" [", " Elo ["), "(2026-12-28-rl-long-line-job-stays.md#the-closing-reading-at-a-2175)"
    assert f"**[The closing reading at A-2175]{link}: {gain} at 256 searches in 720 generations, limit +30, so the line goes on unchanged (2026-12-30).**" in (DOCS / "README.md").read_text()
    assert f"**[The closing reading](#the-closing-reading-at-a-2175) gave {gain} at 256 searches, so the line goes on unchanged.**" in LS_RECORD.read_text()
    times = {"README.md": 3,
             "2026-12-23-rl-scratch-long-line.md": 1,
             "2026-12-24-rl-long-line-after-2175.md": 1,
             "2026-12-29-rl-long-line-goes-on.md": 2,
             "2026-12-29-rl-long-line-bridge.md": 1}
    for name, n in times.items():
        text = (DOCS / name).read_text()
        assert link in text
        assert (name, text.count(gain)) == (name, n)  # every mention, so that a slip in one of them is seen
