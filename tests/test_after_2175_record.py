"""docs/experiments/2026-12-24-rl-long-line-after-2175.md: its numbers are those of its study, and the tables that it describes are ones that
the code takes. That LP's registered block is its table is tests/test_run_table_record.py's."""

from __future__ import annotations

import importlib.util
import json
import re
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import pytest

from scripts import run_chain, run_table

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = DOCS / "2026-12-24-rl-long-line-after-2175.md"
CHANCES = (0.0, 0.05, 0.1, 0.2)
VO = {735: 34.4}  # GiB that the thinning of VO frees before the claim after A-735


@pytest.fixture(scope="module")
def study() -> Any:
    loader = SourceFileLoader("after_2175_study", str(DOCS / "source/2026-12-24-rl-long-line-after-2175/study.py.txt"))
    spec = importlib.util.spec_from_loader("after_2175_study", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _row(start: str) -> list[str]:
    """The cells of the one table row that begins so, without the emphasis."""
    (line,) = [x for x in RECORD.read_text().splitlines() if x.replace("*", "").startswith(f"| {start}")]
    return [c.strip(" *") for c in line.replace("**", "").strip("|").split("|")]


def _signed(x: float) -> str:
    return f"{x:+.0f}".replace("-", "\N{MINUS SIGN}")


def _percent(x: float) -> int:
    return round(100 * x)


# ── The readings ───────────────────────────────────────────────────────────


def test_the_study_fits_the_published_stretches_as_lls_record_does(study):
    """LL's record, with other code: 152 +- 34 and a best dying rate of 215 before VP, 158 +- 34 and 276 with it."""
    for rows, law, rate in ((study.STRETCHES[:8], 152, 215), (study.STRETCHES, 158, 276)):
        size, se, _ = study.fit(study.math.log, rows)
        assert (size, 1.96 * se) == (pytest.approx(law, abs=6), pytest.approx(34, abs=6))
        assert study.best_dying(rows)[0] == pytest.approx(rate, abs=12)
    size, se, _ = study.fit(study.math.log)
    rate, _, (low, high) = study.best_dying()
    assert _row("Law, Elo an e-fold")[3] == f"{size:.0f} ± {1.96 * se:.0f}"
    assert _row("Best dying rate")[3] == f"{rate:.0f} [{low:.0f}, {high:.0f}]"


def test_the_closing_readings_limit_asks_for_day_fours_growth(study):
    assert study.ends(1455, 2175) == pytest.approx(study.ends(975, 1455), abs=0.002)
    assert 30 / study.ends(975, 1455) == pytest.approx(75, abs=0.5)
    for start, slope in (("by the law, 160 an e-fold", 160), ("at half of it", 80), ("not at all | 0", 0)):
        cells, true = _row(start), slope * study.ends(1455, 2175)
        goes_on = study.above(30, true)
        assert cells[1] == (_signed(true) if true else "0")
        assert float(cells[2].rstrip("%")) == pytest.approx(100 * goes_on, abs=0.5 if slope == 80 else 0.06)
        assert float(cells[3].rstrip("%")) == pytest.approx(100 * (1 - goes_on), abs=0.5 if slope == 80 else 0.06)


def test_how_likely_the_forms_are(study):
    said = study.chances(100_000)
    for start, key, turned in (("Form B from A-975 |", "975 below 40", False), ("Form B from A-975 or", "ends at 975 or 1455", False),
                               ("Form A, if LM", "closing passes after both", True)):
        middle, one, other = (int(x) for x in re.findall(r"(\d+)(?= to|%)", _row(start)[1]))
        names = ("half and half", "dying", "powers") if turned else ("half and half", "powers", "dying")
        got = [said[x][key] for x in names]
        got = [got[0], got[2], got[1]] if turned else got
        assert [middle, one, other] == [pytest.approx(100 * x, abs=1.2) for x in got]
    both = said["half and half"]
    assert int(_row("Reading at 975: below 40")[3].partition("%")[0]) == pytest.approx(100 * both["975 below 40"], abs=1)
    assert int(_row("– 40 to 70")[3].partition("%")[0]) == pytest.approx(100 * both["975 from 40 to 70"], abs=1)
    assert int(_row("– 70 or more")[3].rstrip("%")) == pytest.approx(100 * (1 - both["975 below 40"] - both["975 from 40 to 70"]), abs=1)


def test_the_distance_of_form_as_first_reading(study):
    for g, days, limit, law, half, none in study.distance_table():
        cells = _row(f"A-{g} | {days}")
        assert cells[2] == _signed(limit)
        assert [float(c.rstrip("%")) for c in cells[3:]] == [pytest.approx(100 * x, abs=0.51 if x > 0.01 and x < 0.99 else 0.06) for x in (law, half, none)]


def test_form_as_readings_are_the_tables(study):
    t = run_table.Table(run_table.load("LP"))
    assert t.chain is not None
    g = 2175
    for reading, start in zip(t.chain.readings, ("after link 9", "after link 23"), strict=True):
        before, g = g, g + reading["generations"]
        cells = _row(start)
        assert (g - 2175) == int(re.findall(r"\d+", cells[0])[0]) * t.lines["A"].n
        assert f"A-{g}" in cells[0]
        assert cells[1] == f"{g - 3:,}–{g:,} with {before - 3:,}–{before:,}"
        assert cells[2] == f"{reading['generations']:,} generations, {study.ends(before, g):.2f} e-folds"
        assert cells[3] == _signed(study.LAW * study.ends(before, g))
        assert cells[4] == _signed(reading["least"])
    assert t.chain.links * t.lines["A"].n == g - 2175
    assert (t.last_reading, t.parent_kind) == ([30.0, None], "LM-13")


# ── The bridge and the stages ──────────────────────────────────────────────


def _bridge(at: int) -> dict:
    """LP's table with the values that the record's table of the bridge gives for its parent."""
    kinds = _row("`parent.kind` | `LM-13` |")[2].replace("`", "").split(" / ")
    points = json.loads("[" + _row("`parent.last_reading` | `[30.0, null]` | ")[2].replace("`", "").replace(" / ", ", ") + "]")
    links, days = (int(x) for x in _row("`chain.links`, `chain.days`")[2].split(", "))
    assert _row("`chain.readings` | two |")[2] == "none"
    lp = run_table.load("LP")
    return {**lp, "name": "LQ", "record": "docs/experiments/2026-12-31-bridge.md", "parent": {**lp["parent"], "kind": kinds[at], "last_reading": points[at]},
            "chain": {**lp["chain"], "links": links, "days": days, "readings": []}}


@pytest.mark.parametrize("name", ["LM", "LO"])
def test_the_bridge_is_a_table_that_the_code_takes_only_after_a_low_reading(name):
    """After LM, and after LO, if it takes the line over at A-855."""
    old = run_table.Table(run_table.load(name))
    begins = {"LM": 615, "LO": 855}[name]
    text = RECORD.read_text()
    held = [{"reading": i + 1, "generation": g, "goes_on": True} for i, g in enumerate((975, 1455))]
    for at, (g, least) in enumerate(((975, 40.0), (1455, 30.0), (2175, 30.0))):
        kind = f"{name}-{(g - begins) // 120:02d}"
        t = run_table.Table({**_bridge(at), "parent": {**_bridge(at)["parent"], "kind": kind}})
        assert _bridge(at)["parent"]["kind"] == kind if name == "LM" else f"`{kind}`" in text
        link = {"run": f"/o/{t.parent_kind}-20261230", "end_sha256": "e", "revision": "f" * 40, "claimed": 1, "base": g - 120, "n": 120, "closed": None, "resignations": None}
        ended = {"fork": {"run": "/o/VP-20261222", "base": 495}, "links": [link], "readings": held[:at]}
        assert run_chain.due(ended, old) == (at if at < 2 else None)
        low = {"run": link["run"], "generation": g, "point": least - 0.1, **({"goes_on": False} if at < 2 else {"closing": True})}
        chain = run_chain.begun_anew(ended, old, low, {}, t)
        assert (chain["fork"]["base"], run_chain.due(chain, t)) == (g, None)
        with pytest.raises(ValueError, match=f"LQ begins only below {least}"):
            run_chain.begun_anew(ended, old, {**low, "point": least}, {}, t)
    assert old.chain is not None
    assert [x["least"] for x in old.chain.readings] == [40.0, 30.0]


def test_nothing_begins_after_a_reading_without_a_point():
    """At A-2175 the line stands until there is one: LM's links are all made, and neither LP nor the bridge takes an UNREAD reading."""
    old = run_table.Table(run_table.load("LM"))
    assert old.chain is not None
    assert old.chain.links * old.lines["A"].n == 2175 - 615
    link = {"run": "/o/LM-13-20261230", "end_sha256": "e", "revision": "f" * 40, "claimed": 1, "base": 2055, "n": 120, "closed": None, "resignations": None}
    ended = {"fork": {"run": "/o/VP-20261222", "base": 495}, "links": [link], "readings": [{"reading": i + 1, "generation": g, "goes_on": True} for i, g in enumerate((975, 1455))]}
    for table in (run_table.load("LP"), _bridge(2)):
        with pytest.raises(ValueError, match="the last reading at generation 2175 says None"):
            run_chain.begun_anew(ended, old, {"run": link["run"], "generation": 2175, "point": None, "closing": True}, {}, run_table.Table(table))


def test_the_limit_of_a_closing_reading_that_begins_later(study):
    assert f"from 1,575 to 2,175 the limit is **{_signed(30 * study.ends(1575, 2175) / study.ends(975, 1455))}**" in RECORD.read_text()


def test_the_bridges_own_closing_reading(study):
    """Its limits are values that a table can hold, and its error rates are the study's."""
    text, said = RECORD.read_text(), {(s, k): (law, stands) for s, k, _, law, stands in study.bridge_table()}
    for start, last in (("below +19 | the queue", [None, study.AGAIN]), ("+19 or more | the line may", [study.AGAIN, None])):
        assert json.loads(_row(start)[2].strip("`")) == last
        assert run_table.Table({**_bridge(0), "parent": {**_bridge(0)["parent"], "last_reading": last}}).last_reading == last
    stands = [100 * x for _, x in said.values()]
    assert f"in {min(stands):.0f} to {max(stands):.0f}% of cases by one such reading" in text
    law = {k: f"{100 * x:.0f}" for k, (x, _) in said.items()}
    assert law[975, 2] == law[1455, 3]
    assert f"in {law[975, 2]}% after two links from A-975 and after three from A-1455, and in {law[2175, 4]}% after four from A-2175" in text
    assert f"After a single link it is {law[975, 1]}, {law[1455, 1]} and {law[2175, 1]}%" in text


def test_the_stages_and_how_often_their_words_are_right(study):
    text = RECORD.read_text()
    assert [study.stage(s) for s in (975, 1455, 2175)] == [240, 360, 480]
    grows = [study.LAW * study.ends(s, s + study.stage(s)) for s in (975, 1455, 2175)]
    assert f"The old growth then gives {min(grows):.0f} to {max(grows):.0f} Elo" in text
    assert "A fixed 240 would give {:.0f} from A-1455 and {:.0f} from A-2175".format(*(study.LAW * study.ends(s, s + 240) for s in (1455, 2175))) in text
    starts = {"grows by the old law": "the line grows by the old law again", "half of the old growth": "half of the old growth", "stands, the change is a step of +12": "it stands, and the change is a step",
              "stands, the change does nothing": "it stands, and the change does nothing", "stands, the change does harm: -10": "it stands, and the change does harm, −10",
              "stands, the change does harm: -20": "it stands, and the change does harm, −20"}
    said = {name: x for name, *x in study.stage_table()}
    for name, start in starts.items():
        assert [int(c.rstrip("%")) for c in _row(start)[1:]] == [pytest.approx(100 * x, abs=0.7) for x in said[name]]


def test_the_words_are_the_rules(study):
    assert [study.word(x) for x in (-0.1, 0.0, 18.9, 19.0)] == ["BACK", "KEPT", "KEPT", "LOOK AGAIN"]
    assert [study.word(x, 1.7) for x in (18.9, 19.0)] == ["BACK", "LOOK AGAIN"]
    assert [_row(x)[1] for x in ("BACK |", "KEPT |", "LOOK AGAIN |")] == ["below 0", "0 to below +19", "+19 or more"]


def test_what_the_queue_is_worth(study):
    for start in (975, 1455, 2175):
        alone = study.queue(start, 0.0, [])
        got = [study.queue(start, x, study.QUEUE) - alone for x in CHANCES]
        assert [int(c) for c in _row(f"from A-{start} | +")[1:]] == [pytest.approx(x, abs=1) for x in got]
        late = [study.queue(start, x, study.QUEUE, wait_h=24.0) - alone for x in CHANCES]
        assert all(0 < a - b <= 4.2 for a, b in zip(got, late, strict=True))
        kept = [study.queue(start, x, study.QUEUE, keep=19.0) - alone for x in CHANCES]
        assert all(8 <= a - b <= 10.2 for a, b in zip(got, kept, strict=True))


# ── What the owner said, and what other records found ──────────────────────


def _index() -> list[str]:
    return (DOCS / "README.md").read_text().splitlines()


def test_the_larger_net_waits_for_the_owners_word():
    """It shows each row once, which acts like the lower rate that he declined. CU's record says so, and the first stage may not begin without his yes."""
    change, _, missing = _row("1 | 384 × 8 net")[1:]
    assert change.startswith("384 × 8 net")
    assert "Missing: a chain that begins with a net from another run, and the owner's word (note of 2026-12-25)." in missing
    assert missing.endswith("he has declined a lower rate for the line. So the record that switches the net asks him for rate and showings together. Without his yes this stage is not ready")
    text = RECORD.read_text()
    assert "- **A stage that is not ready is passed over,**" in text
    assert "the larger net, cannot begin without the owner's word,** because it shows each row once." in text
    assert "**The larger net comes with one showing too, and its stage cannot begin without this word.**" in text
    assert "with one exception: the [first stage of the queue](#the-queue) shows each row once as well, so it waits for his word on question 2." in text
    larger = (DOCS / "2026-12-24-catch-up-larger-net.md").read_text()
    assert "also act like a lower rate,** which the owner has declined for the line. So the new record sets rate and showings together, and asks him." in larger


@pytest.mark.parametrize(("name", "said"), [
    (RECORD.name, "**The owner's direction: the line stays pure self-play.** A start from the supervised net is reopened only with a found cause or a new lead."),
    (RECORD.name, "**Answered on 2026-12-25: the line stays pure self-play.**"),
    (RECORD.name, "**A start from the supervised net is reopened only when somebody has found the cause of that, or has a promising new lead.** Nobody asks him again without one of the two."),
    ("2026-12-24-unit-link.md", "**The line goes on, and it stays pure self-play.** That is the owner's answer of 2026-12-25"),
    ("2026-12-24-unit-link.md", "**His answer on 2026-12-25: the line stays pure self-play.** The SL base is a yardstick and no route. A start from it is reopened only with a found cause"),
    ("2026-12-24-unit-link.md", "**The lower learning rate was not part of that answer.**"),
    ("README.md", "**The line stays pure self-play (the owner's direction): a start from the supervised net is reopened only with a found cause or a new lead.**")])
def test_the_line_stays_pure_self_play(name, said):
    assert (DOCS / name).read_text().count(said) == 1


def test_eight_players_are_no_faster_loop():
    got = json.loads((DOCS / "source/2026-12-24-player-count/readings.json").read_text())["decision"]
    low, mid, high = got["middle_and_range"]
    said = f"played: [{got['verdict']}](2026-12-24-player-count.md#verdict) (2026-12-25), {mid:.3f} times the sealed games an hour [{low:.3f}, {high:.3f}]. It drops out, and [LO's place for it]("
    assert _row("Eight players in place of six")[3].startswith(said)
    assert got["verdict"] == "NO GAIN SHOWN"


def test_every_new_table_gets_a_later_name():
    """The packer takes the last link by name for the newest. LN, the way back to today's forward, comes before LO."""
    text, newer = RECORD.read_text(), (DOCS / "2026-12-24-rl-long-line-newer-pin.md").read_text()
    assert sorted(("LQ", "LP", "LO", "LN", "LM", "LL")) == ["LL", "LM", "LN", "LO", "LP", "LQ"]
    assert "**So every new table needs a name that comes later in the alphabet than all before it**" in text
    assert "keeps this rule only after a link of LM.** After a link of LO that table [needs a later name](2026-12-24-rl-long-line-newer-pin.md#back)" in text
    assert "before LO's first claim: this table is not called `LN`.**" in newer
    assert "**It gets a name that comes later in the alphabet than all names used before it,**" in newer
    assert "From a link of LO that table [needs a later name](" in (DOCS / "2026-12-24-rl-long-line-compiled-forward.md").read_text()


def test_the_index_says_which_reading_leads_where():
    t = run_table.Table(run_table.load("LP"))
    assert t.chain is not None
    assert t.last_reading is not None
    (at,) = [i for i, x in enumerate(_index()) if x.startswith("- [2026-12-24 · LP · ")]
    entry, notes = _index()[at:at + 2]
    assert (f"**REGISTERED before any reading of the line, not launched.** LM's table ends at generation 2,175. If its closing reading is at least {t.last_reading[0]:+.0f} Elo, the line goes on unchanged to "
            f"{2175 + t.chain.links * t.lines['A'].n:,} (form A, with two readings). Below that, or when LM ends by its own rule, single changes follow on the line itself, one a stage, each read against its own "
            "start (form B).") in entry
    assert notes.endswith("The first stage of form B, the larger net, cannot begin without the owner's word, because it shows each row once, and that acts like a lower rate. Eight players drop out of the faster loops")


# ── The disk ───────────────────────────────────────────────────────────────


def test_the_room_at_the_claims(study):
    stay, plan = ({e: (free - need, need) for e, free, need in study.disk(*x)} for x in ((9999,), (855, VO)))
    for e in (735, 855, 975, 1095, 1455, 1575, 2175):
        cells = _row(f"A-{e}, LP's first claim" if e == 2175 else f"A-{e} | 1")
        assert int(cells[1]) == round(stay[e][1])
        assert cells[2:] == [_signed(stay[e][0]), _signed(plan[e][0])]
    text = RECORD.read_text()
    assert [round(study.FREE_NOW), study.NOW] == [int(x) for x in re.findall(r"from (\d+) free at A-(\d+)", text)[0]]
    a_link, left = 24 / study.A_DAY * 120, (735 - study.NOW) * 24 / study.A_DAY
    assert f"costs {left:.0f} up to A-735 and about {a_link:.0f} more for every link after it" in text
    assert f"less than {stay[735][0] / left:.1f} GiB an hour" in _row("before the claim after A-735")[1]
    assert (stay[735][0] > 0 > stay[855][0], f"at least {-stay[855][0]:.0f} GiB" in _row("before the claim after A-855")[1]) == (True, True)
    assert plan[855][0] / (left + a_link) == pytest.approx(1, abs=0.05)  # what others may write an hour until then, with VO's room
    assert next(e for e in sorted(plan) if plan[e][0] < 0) == 1575
    assert _row("from the claim after A-1575 on")[1] == f"8 GiB a link, {-plan[2175][0]:.0f} in all up to LP's first claim"
    assert f"{plan[2175][0] - plan[3255][0]:.0f} more up to A-3255, {plan[2175][0] - plan[4935][0]:.0f} up to A-4935" in text
    assert f"its claim needs {study.need(975) - study.disk(9999, VO)[2][1]:.0f} GiB more from elsewhere" in text  # the rows still there after the reading at 975
    assert [round(study.WHOLE, 3), round(study.SMALL + study.ROWS, 3), round(study.SMALL, 3)] == [float(_row(x)[1]) for x in ("whole |", "thinned, its rows kept", "thinned, rows gone")]
    assert f"{400 * study.ROWS:.0f} GiB up to 975" in text


def test_the_forecast_neither_makes_nor_loses_room(study):
    """Free space at a claim is today's, less what the line's files take then beyond what they take today: counted here file by file."""
    for until, last in ((0, 1095), (0, 2175), (9999, 1095), (9999, 2175)):
        got = {e: free for e, free, _ in study.disk(until, last=last)}[last]
        assert got == pytest.approx(study.FREE_NOW + _held_now(study) - _held(study, last, until > last), abs=0.05)


def _held_now(study: Any) -> float:
    """GiB of the generations from 496 on at the time of the measurement, with the copy of the lineage in each of the two links."""
    out = 0.0
    for g in range(496, study.NOW + 1):
        thin = study.SMALL + (study.NET_GIB if g >= 600 else 0) + (study.ROWS if g >= study.ROWS_FROM else 0)
        out += thin if g <= study.THINNED else study.WHOLE
    return out + study.COPY * (496 + 616)


def _held(study: Any, claim: int, rows: bool) -> float:
    """The same at the claim after generation ``claim``: the link that just ended is whole, and so are the last two generations of the one before it."""
    out = 0.0
    for g in range(496, claim + 1):
        end = 615 + 120 * max(0, -(-(g - 615) // 120))
        whole = end == claim or (end == claim - 120 and g > end - 2)
        out += study.WHOLE if whole else study.SMALL + study.NET_GIB * (g > end - 16) + study.ROWS * (rows and g >= study.ROWS_FROM)
    return out + study.COPY * ((claim - 239) + (claim - 119)) + study.ONCE * ((claim - 615) // 120 - 1)


def test_the_link_of_a_stage_that_was_given_up_stays_whole(study):
    """The room at the next stage's claims, and the same counted link by link."""
    for start in (975, 1455, 2175):
        first, second, thinned = study.after_back(start, VO)
        one_step = study.first_step_only(start, VO)
        assert _row(f"a stage from A-{start} | ")[1:] == [_signed(first), _signed(second), _signed(thinned), _signed(one_step)]
        end, now = start + study.stage(start), start + 120
        made = [(g, g + 120) for g in (*range(615, start, 120), *range(start, end, 120), start)]  # the last one is the next stage's first link
        held = sum(study.SMALL + study.NET_GIB * (g >= 600) for g in range(496, 616)) + study.ONCE * (len(made) - 1)
        for i, (a, b) in enumerate(made):
            whole = 120 if i >= len(made) - 2 else 2 if b == start else 0  # the link given up, the new one; the two that were put back, with their copy
            held += whole * study.WHOLE + (120 - whole) * study.SMALL + (0 if whole == 120 else 16 - whole) * study.NET_GIB
            held += study.COPY * (a + 1) * (whole > 0)
        assert second == pytest.approx(study.FREE_NOW + VO[735] + _held_now(study) - held - study.need(now), abs=0.1)
        gone = 120 * (study.WHOLE - study.SMALL) - 16 * study.NET_GIB + study.COPY * (end - 119)
        assert thinned - second == pytest.approx(gone, abs=0.01)
        assert one_step - second == pytest.approx(118 * (study.WHOLE - study.SMALL) - 14 * study.NET_GIB, abs=0.01)  # all generations but the last two, no copy
    copies = [study.COPY * (s + study.stage(s) - 119) for s in (975, 1455, 2175)]
    assert f"{120 * study.WHOLE:.0f} GiB, and {min(copies):.0f} to {max(copies):.0f} for its copy" in _row("in form B, after each BACK")[1]


def test_the_packer_takes_a_link_that_was_given_up_in_both_steps_at_once():
    """The last but one column of the room table holds only then."""
    text = RECORD.read_text()
    assert "| Its second claim | The same, with that link thinned in both steps | The same, after the first step only |" in text
    assert "It thins such a link once the next stage's first link has its copy, **and takes both steps at once**" in text
    assert "and it thins the link that was given up, in both steps at once.\n" in text


def test_what_goes_with_the_link_where_a_stage_began(study):
    """The packer's second thinning takes its last two generations and its copy of the lineage; the first one all large files but those two's."""
    text, starts = RECORD.read_text(), (975, 1455, 2175)
    two, own = 2 * (study.WHOLE - study.SMALL - study.NET_GIB), 120 * (study.WHOLE - study.SMALL) - 16 * study.NET_GIB
    back = [two + study.COPY * (s - 119) for s in starts]
    assert f"A stage from A-1455 or A-2175 has {back[1]:.0f} or {back[2]:.0f} GiB less from its own third claim on" in text
    assert "The first claim has {:.0f}, {:.0f} or {:.0f} GiB more".format(*(two + study.COPY * (s + study.stage(s) - 239) for s in starts)) in text
    assert f"stay whole too, about {own - two:.0f} GiB each" in text
    both = [2 * own + study.COPY * (s - 119 + s - 239) for s in starts]
    assert f"would put back that link and the one before it in full, {min(both):.0f} to {max(both):.0f} GiB" in text
    assert [study.after_back(s, VO)[0] > 0 for s in starts] == [True, False, False]
    assert all(study.after_back(s, VO)[0] + two + study.COPY * (s + study.stage(s) - 239) < 0 for s in starts[1:])
