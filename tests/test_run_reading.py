"""The readings of a line that goes on over several runs (scripts/run_reading.py), on made-up links and scores: which cells are played, on
which opponent, what is played again, and what the decision says. The cells' own audit is VK's and VP's (tests/test_vp.py). CPU only."""

from __future__ import annotations

import itertools
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts import run_chain, run_checks, run_control, run_reading, run_table, vk_panel, vp_panel
from scripts import tied_matches as tm
from scripts.run_reading import NEW, OLD, Reading, pilot_step, second
from scripts.tied_prepare import sha, write
from tests import run_tiny as rt

LADDER = ["n512", "n768", "n1024", "n1536", "n2048", "n3072", "n4096"]
BASE = 489


def _table(least: tuple[float, float] = (40.0, 30.0)) -> dict:
    out = rt.a_chain(n=120, readings=((480, least[0]), (480, least[1])))
    out["chain"].update(links=14, days=9)
    out["panel"].update(ladder=LADDER, start_rungs={"100": "n1024", "256": "n1536"})
    return out


class Line:
    """Links of 480 generations after a fork at 489. ``gain``: the nets' strength over the fork's by generation; the opponents gain 100
    Elo with every doubling of their nodes, and 512 nodes are as strong as the fork's net at 100 searches."""

    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch, gains: dict[int, float], table: dict | None = None) -> None:
        self.tmp, self.gains, self.table = tmp, {BASE: 0.0, **gains}, table or _table()
        self.played: list[str] = []
        monkeypatch.setattr(run_table, "load", lambda name: self.table)
        monkeypatch.setattr(run_checks.Checks, "registered", lambda _self, si: True)
        monkeypatch.setattr(vk_panel, "_audit", self.audit)
        fork = {"run": str(tmp / "VP-20261222"), "end_sha256": "e", "line": "A", "base": BASE, "revision": "a" * 40, "decision": {}}
        self.chain: dict[str, Any] = {"fork": fork, "links": [], "readings": []}

    def link(self, k: int, n: int = 480, **decided: Any) -> tuple[Path, str]:
        """Seal link ``k``; ``decided``: the reading at the end of the one before."""
        run = self.tmp / f"LL-{k:02d}-20261231"
        run.mkdir()
        if decided:
            self.chain["readings"].append(decided)
        base = self.chain["links"][-1]["base"] + self.chain["links"][-1]["n"] if self.chain["links"] else BASE
        write(run / "start.json", {"run": str(run), "revision": "b" * 40, "wall": k, "bases": {"A": base}, "n": {"A": n}, "syzygy": "/a:/b",
                                   "parent": {"chain": json.loads(json.dumps(self.chain))}})
        write(run / "end.json", {"start": sha(run / "start.json"), "generations": {"A": []}})
        end = sha(run / "end.json")
        self.chain["links"].append({"run": str(run), "end_sha256": end, "revision": "b" * 40, "claimed": k, "base": base, "n": n, "closed": None, "resignations": None})
        return run, end

    def audit(self, run: Path, bank: Path, out: Path, start: dict, row: dict, *, commit: bool, inputs: Any) -> tuple[dict, dict]:
        """A cell's pair scores: the expected one by the two strengths, with a spread that is the same in every hundred."""
        del bank, start, inputs
        marker = (out / ("pilot" if row["label"].startswith("pilot_") else "cells") / row["label"] / "DONE")
        tm._need(marker.exists() or commit, "no cell")
        tm._need(not marker.exists() or marker.read_text() == run.name, "evidence changed")
        gain = self.gains[max(g for g in self.gains if g <= row["generation"] + 3)] + (100 if row["sims"] == 256 else 0)
        rung = 100 * math.log2(int(row["rung"][1:]) / 512)
        p = 1 / (1 + 10 ** ((rung - gain) / 400))
        return {100 * row["chunk"] + i: p + (0.05 if i % 2 else -0.05) for i in range(100)}, {}

    def play(self, r: Reading, most: int = 99) -> list[int]:
        """Play what ``next`` names until it names nothing; how many cells each time."""
        counts = []
        while (labels := r.to_play()) and len(counts) < most:
            assert len(set(labels)) == len(labels)
            counts.append(len(labels))
            for label in labels:
                row = r.find(label)
                d = r.out / ("pilot" if label.startswith("pilot_") else "cells") / label
                d.mkdir(parents=True)
                (d / "DONE").write_text(r.run.name)
                assert r.sealed(row)
            self.played += labels
        return counts


def _read(line: Line, k: int, closing: bool = False, n: int = 480, **decided: Any) -> tuple[Reading, Path]:
    run, end = line.link(k, n, **decided)
    out = line.tmp / f"reading-{k}"
    out.mkdir()
    return Reading(run, line.tmp / "bank", out, end, closing), out


def _held(r: Reading, out: Path, unread: str | None = None) -> dict:
    """The decision, written, as the next link's chain holds it."""
    d = json.loads(json.dumps(r.decide(unread)))
    file = out / "decision.json"
    write(file, d)
    return {"reading": d["reading"], "generation": d["generation"], "goes_on": d["goes_on"], "opponents": d["opponents"], "decision": {"file": str(file), "sha256": sha(file)}}


# ── The opponent ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(("scores", "chosen", "played"), [
    ({"n1536": 0.45}, "n1536", 1), ({"n1536": 0.58}, "n1536", 1), ({"n1536": 0.44, "n1024": 0.50}, "n1024", 2), ({"n1536": 0.59, "n2048": 0.50}, "n2048", 2),
    ({"n1536": 0.70, "n2048": 0.65, "n3072": 0.60, "n4096": 0.59}, "n4096", 4),  # four steps, and the nearest to 0.515
    ({"n1536": 0.62, "n2048": 0.42}, "n2048", 2),  # no opponent between: 0.095 off against 0.105
    ({"n1536": 0.20, "n1024": 0.25, "n768": 0.30, "n512": 0.35}, "n512", 4)])
def test_the_pilot_looks_for_the_opponent_the_newest_net_meets_in_the_band(scores, chosen, played):
    tried: dict[str, float] = {}
    step = pilot_step(tried, LADDER, "n1536", [0.45, 0.58])
    while "next" in step:
        tried[step["next"]] = scores[step["next"]]
        step = pilot_step(tried, LADDER, "n1536", [0.45, 0.58])
    assert (step["chosen"], len(tried)) == (chosen, played)


def test_the_pilot_ends_at_the_ladders_end_and_refuses_other_cells():
    assert pilot_step({"n4096": 0.7}, LADDER, "n4096", [0.45, 0.58])["chosen"] == "n4096"
    four = {"n1024": 0.9, "n1536": 0.8, "n2048": 0.7, "n3072": 0.65}
    assert pilot_step(four, LADDER, "n1024", [0.45, 0.58])["chosen"] == "n3072"  # four steps are the most, and one opponent is left
    with pytest.raises(ValueError, match="off the registered walk"):
        pilot_step({"n1536": 0.5, "n2048": 0.4}, LADDER, "n1536", [0.45, 0.58])
    with pytest.raises(ValueError, match="off the registered walk"):
        pilot_step({"n768": 0.5}, LADDER, "n1536", [0.45, 0.58])


@pytest.mark.parametrize(("new", "old", "rung", "then"), [
    (0.75, 0.25, "n1536", None), (0.76, 0.6, "n1536", "n2048"), (0.5, 0.24, "n1536", "n1024"), (0.76, 0.24, "n1536", None), (0.76, 0.6, "n4096", None)])
def test_a_score_outside_the_readable_band_asks_for_the_next_opponent(new, old, rung, then):
    assert second({NEW: new, OLD: old}, rung, LADDER) == then


# ── The readings ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(("gain", "goes_on"), [(60.0, True), (41.0, True), (39.0, False), (-20.0, False)])
def test_the_first_reading_plays_both_fours_and_decides_by_the_point_at_256(tmp_path, monkeypatch, gain, goes_on):
    line = Line(tmp_path, monkeypatch, {BASE + 480: gain})
    r, out = _read(line, 1)
    counts = line.play(r)
    assert counts[-1] == 64
    assert set(counts[:-1]) <= {2, 4}  # the pilots: the newest net alone, two cells a depth
    assert all(x.split("_")[2] == f"A-{BASE + 480}" for x in line.played if x.startswith("pilot_"))
    d = _held(r, out) and tm._json(out / "decision.json")
    assert d["nets"] == {NEW: [966, 967, 968, 969], OLD: [486, 487, 488, 489]}
    assert (d["reading"], d["least"], d["goes_on"]) == (1, 40.0, goes_on)
    assert d["point"] == pytest.approx(gain, abs=1.5)
    assert all(0.45 <= d["at"][s]["scores"][NEW] <= 0.58 for s in ("100", "256"))
    assert run_reading.recount(line.tmp / "LL-01-20261231", tmp_path, out / "decision.json", sha(tmp_path / "LL-01-20261231/end.json")) == d
    assert d["against_the_fork"] is None


def test_each_net_plays_its_own_block_of_the_openings(tmp_path, monkeypatch):
    r, _ = _read(Line(tmp_path, monkeypatch, {}), 1)
    for side, last in ((NEW, 969), (OLD, 489)):
        rows = r.panel_rows("256", "n1536", side)
        assert {(x["generation"], x["chunk"]) for x in rows} == {(last - 3 + j, c) for j, block in enumerate(tm.BLOCKS) for c in block}
    assert {x["chunk"] for x in r.pilot_rows("100", "n1536")} == {16, 17}


def test_a_gain_at_the_limit_goes_on(tmp_path, monkeypatch):
    line = Line(tmp_path, monkeypatch, {BASE + 480: 45.0})
    r, _ = _read(line, 1)
    line.play(r)
    point = r.decide()["point"]
    for least, goes_on in ((point, True), (math.nextafter(point, 99), False)):
        r.asks.readings[0]["least"] = least
        assert r.decide()["goes_on"] is goes_on


def test_the_second_reading_goes_on_from_the_first(tmp_path, monkeypatch):
    """The first one's opponents, no pilot, and the older four's cells from there: half the games."""
    line = Line(tmp_path, monkeypatch, {BASE + 480: 60.0, BASE + 960: 95.0})
    r, out = _read(line, 1)
    line.play(r)
    first = _held(r, out)
    line.played.clear()
    r2, _ = _read(line, 2, **first)
    assert line.play(r2) == [32]
    assert {x.split("_")[1] for x in line.played} == {f"A-{g}" for g in range(1446, 1450)}
    d = r2.decide()
    assert (d["reading"], d["least"], d["goes_on"], d["opponents"]) == (2, 30.0, True, first["opponents"])
    assert d["point"] == pytest.approx(35.0, abs=1.5)
    assert d["against_the_fork"]["point"] == pytest.approx(95.0, abs=2.5)


def test_a_four_outside_the_band_is_read_on_the_next_opponent_with_the_other_four(tmp_path, monkeypatch):
    """At +180 since the first reading the newest four score above 0.75 there: both fours meet the next one, and that one decides."""
    line = Line(tmp_path, monkeypatch, {BASE + 480: 60.0, BASE + 960: 270.0})
    r, out = _read(line, 1)
    line.play(r)
    first = _held(r, out)
    line.played.clear()
    r2, _ = _read(line, 2, **first)
    counts = line.play(r2)
    d = r2.decide()
    before = {s: x[-1] for s, x in first["opponents"].items()}
    again = {s: x for s, x in d["opponents"].items() if len(x) == 2}
    assert again
    assert counts == [32, 32 * len(again)]
    assert all(x == [before[s], LADDER[LADDER.index(before[s]) + 1]] for s, x in again.items())
    assert all(d["first_scores"][s][NEW] > 0.75 for s in again)
    assert "256" in again
    assert d["against_the_fork"] is None  # the fork's four did not meet that opponent
    assert (d["goes_on"], d["at"]["256"]["readable"]) == (True, True)


@pytest.mark.parametrize("gain", [500.0, 340.0])  # a score of 0.97, and one of 0.80, which the shared estimator would still read
def test_a_reading_still_outside_the_band_is_unread(tmp_path, monkeypatch, gain):
    line = Line(tmp_path, monkeypatch, {BASE + 480: 60.0, BASE + 960: gain})
    r, out = _read(line, 1)
    line.play(r)
    r2, _ = _read(line, 2, **_held(r, out))
    line.play(r2)
    d = r2.decide()
    assert (d["goes_on"], d["point"], d["at"]["256"]["cause"]) == (None, None, "a score outside 0.25 to 0.75")
    assert all(len(x) == 2 for x in d["opponents"].values())  # one more opponent, and no third


def test_a_run_that_the_table_did_not_make_is_not_read(tmp_path, monkeypatch):
    line = Line(tmp_path, monkeypatch, {BASE + 480: 60.0})
    monkeypatch.setattr(run_checks.Checks, "registered", lambda _self, si: False)
    with pytest.raises(ValueError, match="start record"):
        _read(line, 1)


def test_missing_cells_leave_a_reading_unread_and_it_is_due_again(tmp_path, monkeypatch):
    line = Line(tmp_path, monkeypatch, {BASE + 480: 60.0, BASE + 600: 70.0})
    r, out = _read(line, 1)
    line.play(r, most=2)
    with pytest.raises(ValueError, match="cells are missing: play them, or say with --unread why"):
        r.decide()
    lost = _held(r, out, "the match program failed three times")
    d = tm._json(out / "decision.json")
    assert (lost["goes_on"], d["unread"], len(d["missing"]) > 0) == (None, "the match program failed three times", True)
    assert run_reading.recount(r.run, tmp_path, out / "decision.json", sha(r.run / "end.json")) == d
    r2, _ = _read(line, 2, n=120, **lost)
    assert (r2.index, r2.before, r2.earlier) == (0, BASE, None)  # the same reading, over the longer distance
    line.play(r2)
    with pytest.raises(ValueError, match="no cell is missing"):
        r2.decide("no time")
    assert r2.decide()["point"] == pytest.approx(70.0, abs=2.0)


@pytest.mark.parametrize("pilot", [True, False])
def test_cells_lost_at_100_searches_do_not_cost_the_reading(tmp_path, monkeypatch, pilot):
    """The reading decides at 256. The rest is played there, and nothing more at 100."""
    line = Line(tmp_path, monkeypatch, {BASE + 480: 60.0})
    r, out = _read(line, 1)
    while not pilot and all(x.startswith("pilot_") for x in r.to_play()):
        line.play(r, most=1)
    lost = next(x for x in r.to_play() if "_s100_" in x)
    while labels := r.to_play((lost,)):
        assert not [x for x in labels if "_s100_" in x]
        for x in labels:
            d = out / ("pilot" if x.startswith("pilot_") else "cells") / x
            d.mkdir(parents=True)
            (d / "DONE").write_text(r.run.name)
    d = r.decide("a cell failed three times")
    assert (d["goes_on"], d["point"], d["at"]["100"]["readable"]) == (True, pytest.approx(60.0, abs=1.5), False)


def test_a_cell_lost_at_256_searches_ends_the_reading(tmp_path, monkeypatch):
    r, _ = _read(Line(tmp_path, monkeypatch, {BASE + 480: 60.0}), 1)
    lost = next(x for x in r.to_play() if "_s256_" in x)
    assert r.to_play((lost,)) == []
    assert r.decide("a cell failed three times")["goes_on"] is None


def test_a_closing_reading_covers_any_distance_and_lets_nothing_start(tmp_path, monkeypatch):
    line = Line(tmp_path, monkeypatch, {BASE + 480: 60.0, BASE + 600: 66.0})
    r, out = _read(line, 1)
    line.play(r)
    first = _held(r, out)
    with pytest.raises(ValueError, match="no reading is due at generation 1089"):
        _read(line, 2, n=120, **first)
    run, end = (line.tmp / "LL-02-20261231"), sha(line.tmp / "LL-02-20261231/end.json")
    (out2 := line.tmp / "closing").mkdir()
    last = Reading(run, tmp_path / "bank", out2, end, closing=True)
    assert line.play(last) == [32]
    d = last.decide()
    assert d["closing"] is True
    assert not {"goes_on", "least", "reading"} & set(d)
    assert (d["nets"], d["point"]) == ({NEW: [1086, 1087, 1088, 1089], OLD: [966, 967, 968, 969]}, pytest.approx(6.0, abs=1.5))
    write(out2 / "decision.json", json.loads(json.dumps(d)))
    with pytest.raises(ValueError, match="a closing reading lets no link start"):
        run_control.recount_decision(run, tmp_path / "bank", out2 / "decision.json", end, "LL-02")
    assert run_control.recount_decision(run, tmp_path / "bank", out2 / "decision.json", end, "LL-02", True)["point"] == d["point"]
    (out2 / "decision.json").write_text(json.dumps({**d, "point": 31.0}))
    with pytest.raises(ValueError, match="decision does not recount"):
        run_control.recount_decision(run, tmp_path / "bank", out2 / "decision.json", end, "LL-02", True)


def test_a_registered_reading_can_be_the_last_one_of_its_chain(tmp_path, monkeypatch):
    """A bridge after a low reading: the claim asks for the last reading of the chain that ended, and here that is no closing one. It recounts as
    the registered reading that it is, with its limit and its word, and the bridge begins with it."""
    line = Line(tmp_path, monkeypatch, {BASE + 480: 20.0})
    r, out = _read(line, 1)
    line.play(r)
    entry, end = _held(r, out)["decision"], sha(r.run / "end.json")
    d = run_control.recount_decision(r.run, tmp_path / "bank", Path(entry["file"]), end, "LL-01", True)
    assert (d["reading"], d["least"], d["goes_on"], "closing" in d, d["point"]) == (1, 40.0, False, False, pytest.approx(20.0, abs=1.5))
    old, bridge = _table(), {"kind": "LL-01", "line": "A", "chosen_by": "anew", "last_reading": [None, 40.0]}
    chain = run_chain.begun_anew(line.chain, run_table.Table(old), d, entry, run_table.Table({**old, "name": "LQ", "parent": bridge}))
    assert (chain["fork"]["run"], chain["fork"]["base"], chain["fork"]["decision"], chain["links"]) == (str(r.run), BASE + 480, entry, [])


def test_a_reading_needs_nets_that_the_last_one_did_not_play(tmp_path, monkeypatch):
    line = Line(tmp_path, monkeypatch, {BASE + 480: 60.0})
    r, out = _read(line, 1)
    line.play(r)
    with pytest.raises(ValueError, match="the link has fewer than the four generations of a reading"):
        _read(line, 2, closing=True, n=3, **_held(r, out))


def test_a_changed_or_unplanned_cell_is_refused(tmp_path, monkeypatch):
    line = Line(tmp_path, monkeypatch, {BASE + 480: 60.0})
    r, out = _read(line, 1)
    line.play(r)
    d = _held(r, out)
    stray = out / "cells/n4096_A-969_s256_c0"
    stray.mkdir()
    (stray / "DONE").write_text(r.run.name)
    with pytest.raises(ValueError, match=re.escape("DONE outside the plan: ['n4096_A-969_s256_c0']")):
        r.decide()
    (stray / "DONE").unlink()
    file = Path(d["decision"]["file"])
    stored = tm._json(file)
    file.write_text(json.dumps({**stored, "goes_on": False}))
    with pytest.raises(ValueError, match="decision does not recount"):
        run_reading.recount(r.run, tmp_path, file, sha(r.run / "end.json"))
    with pytest.raises(ValueError, match="the last reading's decision file"):
        _read(line, 2, **d)


# ── The command and the nets ───────────────────────────────────────────────


def test_the_command_names_the_cells_and_writes_the_decision_beside_them(tmp_path, monkeypatch, capsys):
    line = Line(tmp_path, monkeypatch, {BASE + 480: 60.0})
    run, end = line.link(1)
    (out := tmp_path / "out").mkdir()

    def command(*args: str) -> str:
        monkeypatch.setattr(sys, "argv", ["reading", args[0], "--run", str(run), "--bank", str(tmp_path / "bank"), "--out", str(out), "--end-sha256", end, *args[1:]])
        assert run_reading.main() == 0
        return capsys.readouterr().out

    monkeypatch.setattr(vp_panel, "_inputs", lambda *a: (Path("/net.pt"), "n" * 64, Path("/m"), "t"))
    labels = command("next").split()
    assert labels == [f"pilot_{r}_A-969_s{s}_c{c}" for s, r in (("100", "n1024"), ("256", "n1536")) for c in (16, 17)]
    argv = command("argv", "--label", labels[2]).split("\n")
    at = dict(itertools.pairwise(argv))
    assert (at["--sims"], at["--lc0-nodes"], at["--pair-offset"], at["--label"], at["--openings"]) == ("256", "1536", "1600", labels[2], str(tmp_path / "bank/openings/next.jsonl"))
    assert "--share-gpu" in argv
    assert "q_spread_floor" in at["--gumbel"]
    while labels := command("next").split():
        for x in labels:
            d = out / ("pilot" if x.startswith("pilot_") else "cells") / x
            d.mkdir(parents=True)
            command("seal", "--label", x)
            (d / "DONE").write_text(run.name)
    with pytest.raises(ValueError, match="the decision lies beside its cells"):
        command("decide", "--decision-out", str(tmp_path / "decision.json"))
    command("decide", "--decision-out", str(out / "decision.json"))
    assert tm._json(out / "decision.json")["goes_on"] is True
    assert command("check", "--decision-out", str(out / "decision.json")) == "decision recounts\n"


def test_every_net_is_read_where_it_was_made(tmp_path, monkeypatch):
    """The fork's nets from VP's run, the older four from the link that made them, each against that run's end seal and pin."""
    line = Line(tmp_path, monkeypatch, {BASE + 480: 60.0})
    r, out = _read(line, 1)
    line.play(r)
    r2, _ = _read(line, 2, **_held(r, out))
    seen: list[tuple] = []
    monkeypatch.setattr(vp_panel, "_inputs", lambda run, bank, start, row, this: seen.append((start["parent"], run, row["generation"], this.PARENT_LINE, this.CONTROL)) or ("", "", "", ""))
    for reading, generation, home in ((r, 489, line.chain["fork"]), (r, 969, line.chain["links"][0]), (r2, 969, line.chain["links"][0]), (r2, 1449, line.chain["links"][1])):
        reading._inputs(reading.run, tmp_path, reading.start, {"line": "A", "generation": generation})
        parent, run, g, *names = seen.pop()
        assert ({k: parent[k] for k in ("run", "end_sha256", "revision")}, run, g, names) == ({k: home[k] for k in ("run", "end_sha256", "revision")}, reading.run, generation, ["A", "A"])
