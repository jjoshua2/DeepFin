"""docs/experiments/2026-12-24-player-count.md: its rule reads made-up runs as the record says, a full card ends the run, its timers reach real players,
and the run's own cells give its verdict."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import os
import shutil
import statistics
import subprocess
import sys
import textwrap
import threading
import time
from importlib.machinery import SourceFileLoader
from operator import itemgetter
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs/experiments/2026-12-24-player-count.md"
SOURCE = ROOT / "docs/experiments/source/2026-12-24-player-count"
KNOWN = [{"generation": 533 + i, "games": 3840, "net_sha256": f"net{i}", "digest": f"rows{i}", "games_sha256": f"games{i}"} for i in range(4)]


def _bank(folder: Path) -> Path:
    """The scripts under the names that they have in the bank."""
    for name in ("playcount", "timers", "copytime"):
        shutil.copyfile(SOURCE / f"{name}.py.txt", folder / f"{name}.py")
    return folder


def _load(folder: Path, name: str) -> Any:
    loader = SourceFileLoader(f"{name}_of_the_record", str(folder / f"{name}.py"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bank(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _bank(tmp_path_factory.mktemp("bank"))


@pytest.fixture(scope="module")
def clock(bank: Path) -> Any:
    """The driver and its rule. The free memory of the machine that runs the tests is no part of them: a CI runner has less than the rule asks for."""
    module = _load(bank, "playcount")
    assert module.free_mib() > 0
    module.free_mib = lambda: 40_000
    return module


def _cells(faster: tuple[float, ...]) -> dict[str, dict[str, Any]]:
    """A run in which eight players seal so many times the games an hour of six."""
    cells: dict[str, dict[str, Any]] = {}
    for i, x in enumerate(faster):
        for arm, k in (("S", 6), ("E", 8)):
            cells[f"{arm}{i}"] = {
                "generation": 533 + i, "games": 3840, "net": f"net{i}", "timing_independent": True, "paused_seconds": 0.0, "finished": True,
                "digest": f"rows{i}" if arm == "S" else f"eight{i}", "games_sha256": f"games{i}" if arm == "S" else f"eight{i}", "openings": f"openings{i}",
                "forward_form_realised": "lean16_compiled", "compiled_forward": [{"programs": 7, "from_disk": 7}] * k, "buffer_full_flushes": 0,
                "collect_procs": k, "process_seconds": [200.0] * k, "players": [{}] * k, "seconds": (220.0 + i) / (x if arm == "E" else 1.0),
                "over_the_card_limit_mib": 0, "least_free_mib": 50000, "card": {"card_peak_mib": 12000, "looks": 200},
                "made_by": {"code": "one", "script": "one", "timers": "one"}, "launch": 1}
    return cells


def test_the_deciding_number_is_the_records(clock: Any, bank: Path) -> None:
    text = RECORD.read_text()
    assert (clock.GO, clock.GO_LOW, clock.CARD_LIMIT_MIB, clock.HOST_LEAST_FREE_MIB) == (1.065, 1.00, 24 * 1024, 20 * 1024)
    assert clock.PLAYERS == {"S": 6, "E": 8, "A": 1}
    assert clock.days(1.0) == 1.0
    assert round(clock.days(clock.GO), 2) == 1.04
    assert "357 / (132 + 225 / r)" in text
    assert "the middle is at least 1.065 and the lower end at least 1.00" in text
    assert "the upper end is below 1.00" in text
    assert "Above 24 GiB" in text
    assert clock.NOT_DECIDED == 1.12
    assert "the upper end is above 1.12" in text
    assert "less than 20 GiB of the machine's memory" in text
    assert set(clock.FOLLOWS) == {"GO", "NO GAIN SHOWN", "NOT DECIDED", "SLOWER", "NOT USABLE", "UNREAD"}
    assert all(f"| **{word}** |" in text for word in clock.FOLLOWS)
    assert f"`{' '.join(f'{arm}{i}' for arm, i in clock.ORDER)}`" in text
    assert [arm for arm, _ in clock.ORDER] == list("SEESSEES")
    assert sorted(clock.ORDER) == sorted((arm, i) for arm in "SE" for i in range(4))
    assert "**Narrow rows are built only if that is at least 0.5 ms.**" in text
    assert _load(bank, "copytime").NEEDED_MS == 0.5


@pytest.mark.parametrize(("faster", "word"), [
    ((1.10, 1.12, 1.09, 1.14), "GO"), ((1.07, 1.068, 1.07, 1.066), "GO"), ((1.06, 1.065, 1.06, 1.065), "NO GAIN SHOWN"),
    ((1.40, 1.00, 1.30, 0.90), "NOT DECIDED"),          # a good middle, but a range that reaches below today's
    ((0.97, 1.03, 0.97, 1.02), "NO GAIN SHOWN"),        # a middle below today's, but a range that reaches above it
    ((1.12, 1.01, 1.13, 1.02), "NOT DECIDED"),          # what the model expects is not ruled out
    ((1.0, 1.0, 1.0, 1.0), "NO GAIN SHOWN"), ((0.95, 0.94, 0.95, 0.94), "SLOWER")])
def test_the_words(clock: Any, faster: tuple[float, ...], word: str) -> None:
    got = clock.decide(_cells(faster), KNOWN)
    assert got["verdict"] == word
    assert got["problems"] == got["six_gave_other_games_than_the_known"] == got["no_room"] == []
    assert got["eight_over_six"] == pytest.approx(faster, abs=1e-4)
    low, mid, high = got["middle_and_range"]
    assert low < mid < high


def test_the_range_is_students_with_three_degrees_of_freedom(clock: Any) -> None:
    """Worked by hand: logarithms 0.08, 0.10, 0.10, 0.12 have the mean 0.10 and the standard deviation 0.01633; half the range is 3.182 of that over 2."""
    got = clock.middle_and_range([math.exp(x) for x in (0.08, 0.10, 0.10, 0.12)])
    assert [math.log(x) for x in got] == pytest.approx([0.10 - 0.02598, 0.10, 0.10 + 0.02598], abs=1e-5)


def _change(name: str, **what: Any) -> Any:
    def apply(cells: dict[str, Any]) -> None:
        cells[name].update(what)
    return apply


@pytest.mark.parametrize(("spoil", "said"), [
    (lambda c: c.pop("E2"), "E2 did not finish"), (_change("S1", finished=False, why="another job"), "another job"),
    (_change("E3", forward_form_realised="module"), "E3 ran the forward module"), (_change("E0", timing_independent=False), "paused or resumed"),
    (_change("S1", paused_seconds=3.0), "paused or resumed"), (_change("E3", net="net0"), "did not play generation 536"),
    (_change("E1", games=3839), "did not play generation 534"), (_change("E2", buffer_full_flushes=1), "flushed a full buffer"),
    (_change("E2", compiled_forward=[{"programs": 7, "from_disk": 7}] * 7 + [{"programs": 7, "from_disk": 6}]), "compiled programs anew"),
    (_change("E1", card=None), "E1: the memory of the card and the machine was not watched"), (_change("E2", least_free_mib=None), "E2: the memory"),
    (_change("E1", card={"card_peak_mib": 12000, "looks": 30}), "E1: the memory"),       # it was read for a while only
    (_change("S3", made_by={"code": "older", "script": "one", "timers": "one"}), "S3 was not made by the same code"),       # left from an earlier run
    (_change("E1", launch=2), "E1 and S1 were not played in one go"), (_change("E1", players=[{}] * 7), "E1: not every player is on record"),
    (_change("E0", collect_procs=6, process_seconds=[200.0] * 6, players=[{}] * 6), "E0 did not have more players than S0"),
    (_change("E0", digest="rows0"), "E0 did not have more players than S0"),
    (_change("E2", openings="others"), "E2 and S2 did not start from the same openings")])
def test_what_makes_it_unread(clock: Any, spoil: Any, said: str) -> None:
    cells = _cells((1.2,) * 4)
    assert clock.decide(cells, KNOWN)["verdict"] == "GO"
    spoil(cells)
    got = clock.decide(cells, KNOWN)
    assert got["verdict"] == "UNREAD"
    assert said in "; ".join(got["problems"])


@pytest.mark.parametrize("what", [{"digest": "other"}, {"games_sha256": "other"}])
def test_six_players_must_give_the_known_games(clock: Any, what: dict[str, str]) -> None:
    cells = _cells((1.2,) * 4)
    _change("S2", **what)(cells)
    got = clock.decide(cells, KNOWN)
    assert (got["verdict"], got["six_gave_other_games_than_the_known"]) == ("UNREAD", ["S2"])


def test_no_room_goes_before_the_clock_and_is_about_eight_players(clock: Any) -> None:
    for what in ({"least_free_mib": 20 * 1024 - 1}, {"over_the_card_limit_mib": 24 * 1024 + 1, "finished": False}):
        cells = _cells((1.2,) * 4)
        _change("E0", **what)(cells)
        del cells["S3"]         # also when the run is not complete
        assert clock.decide(cells, KNOWN)["verdict"] == "NOT USABLE"
    cells = _cells((1.2,) * 4)
    _change("S0", over_the_card_limit_mib=24 * 1024 + 1, finished=False)(cells)       # six players do not need that: something else happened
    assert clock.decide(cells, KNOWN)["verdict"] == "UNREAD"


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "another job"])
def test_a_card_above_the_limit_stops_the_running_cell_and_the_run(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, beside: bool) -> None:
    """With a real child that would run for a minute, and a card whose reading passes 24 GiB while it runs."""
    known = tmp_path / "generations.json"
    known.write_text(json.dumps({"generations": KNOWN}))
    driver = clock.Driver(argparse.Namespace(out=str(tmp_path / "run"), code=str(ROOT), dry=str(known), minutes=45.0))
    used = iter([9000, 24 * 1024, 24 * 1024 + 1])
    driver.card = clock.Card(tmp_path / "run/card.csv", read=lambda: f"{next(used, 9000)}, 90, 300, 2000, 60")
    looker = threading.Thread(target=driver.card.run, daemon=True)
    monkeypatch.setattr(driver, "ask_gate", lambda: ["another job"] if beside and driver.card.over else [])
    began = time.monotonic()
    looker.start()

    def cell() -> bool:
        return driver.child("E0", ["-c", "import time; time.sleep(60)"], 0.0, 900.0, tmp_path / "run/play/none")
    if beside:
        with pytest.raises(SystemExit):
            cell()
    else:
        assert not cell()
    driver.card.stop.set()
    looker.join()
    assert time.monotonic() - began < 30
    got = clock.load(tmp_path / "run/E0.json")
    assert not got["finished"]
    assert got["card"]["card_peak_mib"] == 24 * 1024 + 1
    # what stood beside somebody else's job says nothing about eight players
    assert (got["over_the_card_limit_mib"], clock.decide({"E0": got}, KNOWN)["verdict"]) == ((0, "UNREAD") if beside else (24 * 1024 + 1, "NOT USABLE"))
    if not beside:      # and the same command does not play them again
        monkeypatch.setattr(clock, "Driver", lambda _: pytest.fail("the run went on"))
        clock.run(argparse.Namespace(out=str(tmp_path / "run"), code=str(ROOT), dry=str(known), minutes=45.0))


def test_a_card_that_cannot_be_read_stops_the_running_cell(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    known = tmp_path / "generations.json"
    known.write_text(json.dumps({"generations": KNOWN}))
    driver = clock.Driver(argparse.Namespace(out=str(tmp_path / "run"), code=str(ROOT), dry=str(known), minutes=45.0))
    monkeypatch.setattr(clock, "BLIND_S", 3.0)
    answers = iter(["9000, 90, 300, 2000, 60"])

    def read() -> str:
        try:
            return next(answers)
        except StopIteration:
            raise subprocess.TimeoutExpired("nvidia-smi", 20) from None
    driver.card = clock.Card(tmp_path / "run/card.csv", read=read)
    looker = threading.Thread(target=driver.card.run, daemon=True)
    looker.start()
    assert not driver.child("E0", ["-c", "import time; time.sleep(60)"], 0.0, 900.0, tmp_path / "run/play/none")
    driver.card.stop.set()
    looker.join()
    got = clock.load(tmp_path / "run/E0.json")
    assert "could not be read" in got["why"]
    assert not got["over_the_card_limit_mib"]
    assert clock.decide({"E0": got}, KNOWN)["verdict"] == "UNREAD"      # not a finding about eight players
    # while the card is read all the time, a cell may run for longer than that
    driver.card = clock.Card(tmp_path / "run/card.csv", read=lambda: "9000, 90, 300, 2000, 60")
    looker = threading.Thread(target=driver.card.run, daemon=True)
    looker.start()
    done = "import json, sys, time; time.sleep(5); open(sys.argv[1], 'w').write(json.dumps({'finished': True}))"
    assert driver.child("E1", ["-c", done, str(tmp_path / "run/E1.json")], 0.0, 900.0, tmp_path / "run/play/none")
    driver.card.stop.set()
    looker.join()
    assert clock.load(tmp_path / "run/E1.json")["card"]["looks"] >= 3


STAND_IN = """
import json, os, sys, time
from pathlib import Path
a = dict(zip(sys.argv[2::2], sys.argv[3::2])) if "--fill" not in sys.argv else {"--name": "fill", "--out": sys.argv[sys.argv.index("--out") + 1]}
name, plan = a["--name"], json.loads(Path(os.environ["STAND_IN_PLAN"]).read_text())
seen = Path(os.environ["STAND_IN_PLAN"]).with_name("played")
nth = seen.read_text().split().count(name) if seen.exists() else 0
with seen.open("a") as f:
    f.write(name + "\\n")
time.sleep(0.3)
what = plan["faults"].get(name, [])
if nth < len(what) and what[nth] == "stop":
    sys.exit(1)
if name != "fill":
    place = Path(a["--run"]) / f"gen_{533 + int(a['--index']):04d}/collect"
    place.mkdir(parents=True)
    (place / "games").write_text(f"{name} {nth}")
    (Path(os.environ["CLOCK_TIMERS"])).mkdir(parents=True)
Path(a["--out"]).write_text(json.dumps({**plan["cells"].get(name, {"finished": True}), **(what[nth] if nth < len(what) and what[nth] else {})}))
"""


class _Run:
    """The real driver and reading over stand-in cells, launch after launch. ``faults``: what each cell does the first, second, ... time it is played."""

    def __init__(self, clock: Any, tmp: Path, monkeypatch: pytest.MonkeyPatch, faults: dict[str, list[Any]]) -> None:
        self.clock, self.out, self.plan = clock, tmp / "run", tmp / "plan.json"
        (tmp / "known.json").write_text(json.dumps({"generations": KNOWN}))
        cells = _cells((1.12, 1.12, 1.12, 1.12))
        cells["A3"] = {**cells["S3"], "collect_procs": 1, "process_seconds": [90.0], "players": [{}]}
        for c in cells.values():
            for key in ("made_by", "launch", "card", "least_free_mib", "over_the_card_limit_mib"):      # the driver's to write
                del c[key]
            c.update(seconds=c["seconds"] / 100, players=[{"live_rows": 1, "us_a_row": {"play": 1.0, "own": 1.0}, "largest_resident_mib": 1, "card_peak": None, "timers_s": 0.0}
                                                         for _ in c["players"]], ready_s=[], rows=1, plies_a_game=1.0, plies_error=0.1)
        self.plan.write_text(json.dumps({"cells": cells, "faults": faults}))
        script = _bank(tmp) / "stand_in.py"
        script.write_text(STAND_IN)
        monkeypatch.setenv("STAND_IN_PLAN", str(self.plan))
        monkeypatch.setattr(clock, "HERE", script)
        self.free: dict[str, int] = {}          # least MiB of the machine's memory left while a cell played, else enough
        monkeypatch.setattr(clock, "least_free", lambda *_: self.free.get(self.played()[-1], 40_000))       # the driver asks when a cell has ended
        monkeypatch.setattr(clock.Card, "EVERY_S", 0.05)
        monkeypatch.setattr(clock.signal, "signal", lambda *_: None)
        self.args = argparse.Namespace(out=str(self.out), code=str(ROOT), dry=str(tmp / "known.json"), minutes=45.0)

    def launch(self) -> tuple[str, list[str], dict[str, Any]]:
        """-> the verdict, the cells that this launch played, the decision"""
        before = len(self.played())
        self.clock.run(self.args)
        got = json.loads((self.out / "decision.json").read_text())
        return got["verdict"], self.played()[before:], got

    def played(self) -> list[str]:
        file = self.plan.with_name("played")
        return file.read_text().split() if file.exists() else []

    def games(self, name: str) -> list[str]:
        return sorted(p.read_text() for p in (self.out / "aside").glob(f"{name}.*/kept_{name}/games"))


ANEW = {"compiled_forward": [{"programs": 7, "from_disk": 6}] * 8}
ALL = ["fill", "S0", "E0", "E1", "S1", "S2", "E2", "E3", "S3", "A3"]


def test_a_whole_run_and_the_same_command_again(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run(clock, tmp_path, monkeypatch, {})
    assert run.launch()[:2] == ("GO", ALL)
    verdict, played, got = run.launch()
    assert (verdict, played, got["set_aside"]) == ("GO", [], [])
    assert got["cells_made_by"] == clock.Driver(run.args).made_by
    # cells of other code are no cells of this run
    assert set(json.loads((run.out / "E2.json").read_text())["made_by"]) == {"code", "script", "timers"}
    for n, part in enumerate(("code", "script", "timers"), 1):
        late = json.loads((run.out / "E2.json").read_text())
        (run.out / "E2.json").write_text(json.dumps({**late, "made_by": {**late["made_by"], part: "older"}}))
        verdict, played, got = run.launch()
        assert (verdict, played) == ("GO", ["S2", "E2"])
        assert len(got["set_aside"]) == 2 * n
    before = clock.Driver(run.args).made_by
    for name in ("stand_in.py", "timers.py"):       # and each part follows its file
        with (tmp_path / name).open("a") as f:
            f.write("# changed\n")
        after = clock.Driver(run.args).made_by
        assert after != before
        before = after


def test_a_cell_with_a_problem_is_played_once_more_at_once_and_kept_under_a_new_name(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run(clock, tmp_path, monkeypatch, {"E1": [ANEW], "E3": [{"openings": "others"}, {"openings": "others"}]})
    verdict, played, got = run.launch()
    assert played == ["fill", "S0", "E0", "E1", "E1", "S1", "S2", "E2", "E3", "S3", "E3"]       # E3's fault shows only beside S3, which comes after it
    assert verdict == "UNREAD"
    assert run.games("E1") == ["E1 0"]                  # its games are still there
    assert any(x.startswith("E1: E1 compiled programs anew") and "played again for it" in x for x in got["set_aside"])
    assert not any("E1" in x for x in got["problems"])
    assert "E3 and S3 did not start from the same openings" in got["problems"]
    assert run.launch()[:2] == ("UNREAD", [])           # E3 kept its problem: it is played once more in all, and then somebody has to look


def test_a_launch_that_cannot_begin_has_no_word_of_an_older_one(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run(clock, tmp_path, monkeypatch, {"fill": [None, "stop"]})
    assert run.launch()[0] == "GO"
    with (tmp_path / "timers.py").open("a") as f:
        f.write("# changed\n")
    verdict, played, got = run.launch()
    assert (verdict, played) == ("UNREAD", ["fill"])
    assert sorted(x[:2] for x in got["set_aside"]) == ["A3", "E0", "E1", "E2", "E3", "S0", "S1", "S2", "S3"]
    assert run.launch()[:2] == ("GO", ALL)


@pytest.mark.parametrize(("faults", "free", "word", "cells"), [
    ({"E0": [ANEW]}, {"E0": 15_000}, "NOT USABLE", ["fill", "S0", "E0"]),                # no second try takes away that eight did not fit
    ({"E0": ["stop"]}, {"E0": 15_000}, "NOT USABLE", ["fill", "S0", "E0"]),              # also of a cell that did not finish
    ({"E0": [ANEW, ANEW]}, {}, "UNREAD", ["fill", "S0", "E0", "E0"]),                    # the problem came again
    ({"S0": [{"digest": "others"}]}, {"S0": 15_000}, "UNREAD", ["fill", "S0"]),          # six players gave other games; that they left little memory is no word on eight
], ids=["no-room", "no-room-unfinished", "problem-again", "other-games"])
def test_the_run_ends_where_no_further_cell_can_change_its_word(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, faults: dict[str, Any],
                                                                free: dict[str, int], word: str, cells: list[str]) -> None:
    run = _Run(clock, tmp_path, monkeypatch, faults)
    run.free = free
    assert run.launch()[:2] == (word, cells)
    assert run.launch()[:2] == (word, [])               # and the same command plays nothing more
    with (tmp_path / "timers.py").open("a") as f:
        f.write("# changed\n")
    assert run.launch()[:2] == ((word, []) if word == "NOT USABLE" else ("GO", ALL))        # what older code or scripts did is no word on these, but the room is the same


def test_a_repeat_waits_for_the_next_launch_if_there_is_no_time(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _Run(clock, tmp_path, monkeypatch, {"E0": [ANEW]})
    with monkeypatch.context() as m:
        m.setattr(clock.Driver, "left", lambda _: 100.0 if "E0" in run.played() else 9999.0)
        assert run.launch()[:2] == ("UNREAD", ["fill", "S0", "E0"])
    verdict, played, got = run.launch()
    assert (verdict, played) == ("GO", ALL[1:])         # both halves
    assert ["played again for it" in x for x in got["set_aside"]] == [True, False]


@pytest.mark.parametrize("how", ["stop", {"timing_independent": False}], ids=["stopped", "paused"])
def test_after_a_stop_inside_a_pair_both_halves_are_played_again(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: Any) -> None:
    run = _Run(clock, tmp_path, monkeypatch, {"S1": [how]})
    verdict, played, got = run.launch()
    assert (verdict, played) == ("UNREAD", ["fill", "S0", "E0", "E1", "S1"])
    verdict, played, got = run.launch()
    assert (verdict, played) == ("GO", ["E1", "S1", "S2", "E2", "E3", "S3", "A3"])
    launch = {n: json.loads((run.out / f"{n}.json").read_text())["launch"] for n in ("S0", "E0", "E1", "S1")}
    assert launch["S0"] == launch["E0"] < launch["E1"] == launch["S1"]
    assert run.games("E1") == ["E1 0"]                  # the lone half is kept and not counted
    assert ["other half" in x for x in got["set_aside"]] == [True, False]
    assert not any("played again for it" in x for x in got["set_aside"])


@pytest.mark.parametrize(("left", "cells"), [(400.0, ["fill", "S0", "E0"]), (600.0, ALL)], ids=["one-half", "both"])
def test_no_half_is_begun_without_time_for_the_other(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, left: float, cells: list[str]) -> None:
    run = _Run(clock, tmp_path, monkeypatch, {})
    monkeypatch.setattr(clock.Driver, "left", lambda _: left if "E0" in run.played() else 9999.0)
    assert run.launch()[1] == cells


def test_what_a_look_at_the_card_and_the_machine_says(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each column from its own source: the card's memory, the load, the machine's free memory; and only the looks of the cell itself count."""
    free = iter((30_000, 21_000, 25_000))
    monkeypatch.setattr(clock, "free_mib", lambda: next(free))
    card = clock.Card(tmp_path / "card.csv", iter(("9000, 90, 400, 2700, 60", "3500, 40, 300, 2700, 60", "9800, 50, 300, 2700, 60")).__next__)
    loads = []
    for at in (10.0, 20.0, 21.0):
        with monkeypatch.context() as m:
            m.setattr(clock.time, "monotonic", lambda at=at: at)
            card.look()
        loads.append(float((tmp_path / "card.csv").read_text().splitlines()[-1].split(",")[-2]))
    assert all(x == pytest.approx(os.getloadavg()[0], abs=5.0) for x in loads)
    got = clock.peak(tmp_path / "card.csv", 20.0)
    assert got == {"card_peak_mib": 9800, "card_before_mib": 3500, "looks": 2, "load": pytest.approx(sum(loads[1:]) / 2)}
    assert clock.least_free(tmp_path / "card.csv", 20.0) == 21_000
    assert clock.peak(tmp_path / "card.csv", 30.0) is None


def test_a_cell_that_the_driver_did_not_live_to_judge_did_not_finish(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The driver is ended while it looks who is on the card: the cell's own part of the result stands there, and says finished."""
    run = _Run(clock, tmp_path, monkeypatch, {})
    assert run.launch()[0] == "GO"
    for name in ("S0", "E1", "A3"):
        c = json.loads((run.out / f"{name}.json").read_text())
        assert c["finished"]
        (run.out / f"{name}.json").write_text(json.dumps({k: v for k, v in c.items() if k not in ("made_by", "launch", "neighbours", "over_the_card_limit_mib", "least_free_mib", "card", "process", "ready_s")}))
    clock.read(run.args)
    got = json.loads((run.out / "decision.json").read_text())
    assert got["verdict"] == "UNREAD"
    assert "E1 did not finish (the driver ended before it had judged this cell)" in got["problems"]
    assert got["cells_made_by"] == clock.Driver(run.args).made_by
    verdict, played, got = run.launch()
    assert (verdict, played) == ("GO", ["S0", "E0", "E1", "S1", "A3"])
    assert len(got["set_aside"]) == 5
    assert not any("played again for it" in x for x in got["set_aside"])


class _Collected(Exception):
    pass


@pytest.mark.parametrize(("arm", "players", "games"), [("S", 6, 3840), ("E", 8, 3840), ("A", 1, 640)])
def test_a_cell_asks_for_its_form_and_puts_the_timers_in(clock: Any, bank: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str, players: int, games: int) -> None:
    """``cell`` itself, with a collect that only looks at what it was given: the line's settings, and nothing changed but the players and the forward. Then the
    collect's own start of its processes, with a context that starts none: every player, also one alone, gets the timers' entry."""
    import multiprocessing
    from dataclasses import asdict, replace
    from types import SimpleNamespace

    from chess_anti_engine.simple_rl import collect
    from tests.test_simple_rl_collect_procs import _PLAYERS
    line = replace(_PLAYERS, forward_form="module", seed=2026120601)
    (tmp_path / "manifest.json").write_text(json.dumps(asdict(line)))
    (tmp_path / "before.json").write_text("{}")
    (tmp_path / "net.pt").write_text("a net")
    (tmp_path / "known.json").write_text(json.dumps({"generations": [{"generation": 533, "net": "net.pt", "manifest": "manifest.json", "previous_manifest": "before.json"}]}))
    seen: dict[str, Any] = {}

    def collected(**given: Any) -> None:
        seen.update(given)
        specs: list[Any] = [SimpleNamespace(settings=given["settings"], proc=p) for p in range(given["settings"].collect_procs)]
        collect._run_procs(specs)

    targets: list[Any] = []

    class Context:
        def Process(self, **given: Any) -> None:
            targets.append(given["target"])
            if len(targets) == players:
                raise _Collected
    monkeypatch.setattr(multiprocessing, "get_context", lambda _: Context())
    monkeypatch.setattr(clock, "tie_to_driver", lambda: None)
    monkeypatch.setattr(collect, "collect_generation", collected)
    monkeypatch.setattr(collect, "_proc_main", collect._proc_main)      # put back afterwards
    monkeypatch.setenv("CLOCK_CODE", str(ROOT))
    monkeypatch.syspath_prepend(str(bank))
    with pytest.raises(_Collected):
        clock.cell(argparse.Namespace(name=f"{arm}0", arm=arm, index=0, run=str(tmp_path / "play"), out=str(tmp_path / "out.json"), dry=str(tmp_path / "known.json"), fill=False))
    assert seen["settings"] == replace(line, forward_form="lean16_compiled", collect_procs=players, games=games)
    assert (seen["generation"], seen["checkpoint"], seen["gen_dir"]) == (533, tmp_path / "net.pt", tmp_path / "play/gen_0533/collect")
    assert [t.__name__ for t in targets] == ["player_main"] * players
    assert Path(sys.modules[targets[0].__module__].__file__ or "") == bank / "timers.py"


def test_who_else_used_the_processor(clock: Any) -> None:
    """Our own child does not count as somebody else; a process outside this one's family does, by its name."""
    code = "import time\nt=time.process_time()\nwhile time.process_time()-t<1.0: pass\nprint('worked',flush=True)\ntime.sleep(30)"
    others = clock.Neighbours()
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout is not None
        assert child.stdout.readline() == "worked\n"
        others.look()
        assert str(child.pid) not in {pid for pid, _ in others.last}
        assert str(os.getpid()) not in {pid for pid, _ in others.last}
        assert (str(os.getppid()) in {pid for pid, _ in others.last}) is (os.getppid() > 0)
    finally:
        child.kill()
        child.wait()
    others.began = time.monotonic() - 10.0
    others.last = {("7", "1"): ("engine", 20.0), ("8", "1"): ("engine", 10.0), ("9", "1"): ("small", 1.0), ("10", "1"): ("idle", 0.0)}
    assert others.shares() == {"all": pytest.approx(3.1, abs=0.02), "largest": {"engine": pytest.approx(3.0, abs=0.02), "small": pytest.approx(0.1, abs=0.01)}}


def test_the_timers_reach_every_player_and_change_no_game(tmp_path: Path) -> None:
    """A small real collect with two players, plain and with the timers, each in its own process: the same games, and a table whose parts add up."""
    _bank(tmp_path)
    code = """
        import json, os, sys
        from pathlib import Path
        sys.path.insert(0, sys.argv[1])
        def main():
            import timers
            from chess_anti_engine.simple_rl import collect
            from scripts.simple_rl_collect_gates import content_digest
            from tests.simple_rl_helpers import quiet_stockfish, save_tiny_checkpoint
            from tests.test_simple_rl_collect_procs import _openings, _settings
            to = Path(sys.argv[1]) / sys.argv[2]
            to.mkdir()
            save_tiny_checkpoint(to / "net.pt")
            collect._open_stockfish = quiet_stockfish
            if sys.argv[2] == "timed":
                os.environ["CLOCK_TIMERS"] = str(to / "timers")
                collect._proc_main = timers.player_main
            gen = to / "gen_0001/collect"
            collect.collect_generation(gen_dir=gen, generation=1, checkpoint=to / "net.pt", train_jsonl=_openings(to), settings=_settings(2))
            (to / "digest").write_text(content_digest(gen)["content_sha256"])
        if __name__ == "__main__":
            main()
    """
    script = tmp_path / "small.py"
    script.write_text(textwrap.dedent(code))
    for form in ("plain", "timed"):
        subprocess.run([sys.executable, str(script), str(tmp_path), form], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, check=True, timeout=300)
    assert (tmp_path / "plain/digest").read_text() == (tmp_path / "timed/digest").read_text()
    players = [json.loads(p.read_text()) for p in sorted((tmp_path / "timed/timers").glob("player_*.json"))]
    assert [p["proc"] for p in players] == [0, 1]
    for p in players:
        t = p["us_a_row"]
        assert p["counts"]["turns"] > 0
        assert p["live_rows"] > p["counts"]["board_plies"] > 0
        assert p["counts"]["searches"] == p["counts"]["search_call"] == p["counts"]["turns"]      # (the search logs its split in ms: nothing, in games so small)
        assert p["seconds"]["search_call"] > 0
        assert p["counts"]["records"] == p["counts"]["turns"]
        assert p["counts"]["root_batch"] == p["counts"]["turns"]
        assert p["seconds"]["records"] > 0
        assert p["seconds"]["root_batch"] > 0
        assert t["finishing games"] > 0
        assert sum(v for k, v in t.items() if k not in ("play", "own")) == pytest.approx(t["play"])
        assert t["own"] == pytest.approx(t["play"] - t["wait for the card"])
        assert p["timer_calls"] == sum(p["counts"].values()) - p["counts"]["board_plies"]        # the plies are rows, not calls
        assert 0 < p["timers_s"] < 0.05 * p["seconds"]["play"]


def test_a_wait_inside_a_call_is_counted_once(bank: Path) -> None:
    """The roots' evaluation waits for the card inside the call; its own time must be without that."""
    timers = _load(bank, "timers")

    class Player:
        def wait(self) -> None:
            time.sleep(0.2)

        def evaluate(self) -> str:
            self.wait()
            return "answer"
    timers.timed(Player, "wait", "wait")
    timers.timed(Player, "evaluate", "roots", "wait")
    assert Player().evaluate() == "answer"
    assert timers.T["wait"] >= 0.2
    assert timers.T["roots"] < 0.1
    assert timers.N == {"wait": 1, "roots": 1}


def test_the_evaluators_calls_are_timed_where_a_real_player_makes_them(bank: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The names that only a player on the card uses: the wait, the start of the programs, and both ways into the evaluator."""
    import torch

    import chess_anti_engine.selfplay as selfplay
    from chess_anti_engine import inference
    from chess_anti_engine.mcts import gumbel_c
    from chess_anti_engine.selfplay import manager, network_turn
    for owner, name in ((inference._EagerForwardGraphs, "run"), (network_turn, "_run_gumbel_root_many_c"),
                        (network_turn, "_append_records_via_c"), (network_turn, "_evaluate_root_batch"), (manager, "run_network_turn"), (manager, "play_batch"), (selfplay, "play_batch")):
        monkeypatch.setattr(owner, name, getattr(owner, name))       # put back afterwards
    log = logging.getLogger(gumbel_c.__name__)
    monkeypatch.setattr(log, "handlers", [])
    monkeypatch.setattr(log, "level", log.level)
    monkeypatch.setattr(log, "propagate", log.propagate)
    waits: list[str] = []

    class Event:        # torch built without CUDA has only a name here
        def synchronize(self) -> None:
            waits.append("wait")
            time.sleep(0.2)
    monkeypatch.setattr(torch.cuda, "Event", Event)

    def waits_for(what: str) -> Any:
        return lambda _self, _rows: (torch.cuda.Event().synchronize(), what)[1]
    monkeypatch.setattr(inference.DirectGPUEvaluator, "evaluate_inplace", waits_for("roots"))
    monkeypatch.setattr(inference.DirectGPUEvaluator, "evaluate_inplace_async", waits_for("leaves"))
    timers = _load(bank, "timers")
    timers.install()
    evaluator = inference.DirectGPUEvaluator.__new__(inference.DirectGPUEvaluator)
    assert (evaluator.evaluate_inplace(1), evaluator.evaluate_inplace_async(1)) == ("roots", "leaves")
    assert waits == ["wait", "wait"]
    assert timers.N == {"wait": 2, "evaluator_roots": 1, "evaluator_leaves": 1}
    assert timers.T["wait"] >= 0.4
    assert max(timers.T["evaluator_roots"], timers.T["evaluator_leaves"]) < 0.1


def test_the_wait_is_not_a_players_own_time(bank: Path) -> None:
    timers = _load(bank, "timers")
    t = {"play": 100.0, "wait": 40.0, "evaluator_leaves": 9.0, "evaluator_roots": 1.0, "launch_forward": 6.0, "search_prep": 20.0, "search_init": 2.0, "search_policy": 3.0,
         "search_glue": 1.0, "search_call": 80.0, "search_total": 78.0, "records": 4.0, "phase_finalize": 8.0, "phase_tb_adjudicate": 2.0}
    got = timers.table({k: v * 1e-6 for k, v in t.items()}, {"board_plies": 1})
    assert got == pytest.approx({"wait for the card": 40.0, "launch: rows out, programs started": 6.0, "launch: the rest of the evaluator": 4.0, "C: leaves prepared": 20.0,
                                 "search: Python": 8.0, "records": 4.0, "finishing games": 8.0, "tablebase adjudication": 2.0, "the rest": 8.0, "play": 100.0, "own": 60.0})


# ---- the run itself

READINGS = json.loads((SOURCE / "readings.json").read_text())
CELLS, COUNTED = READINGS["cells"], READINGS["counted"]
PAIRS = [(f"S{i}", f"E{i}") for i in range(4)]


def _said() -> str:
    """The verdict, without the registration below it."""
    return RECORD.read_text().split("\n## The registration\n")[0]


def _table(heading: str) -> list[list[str]]:
    """The rows of the first table below ``heading``, without its head and without bold type."""
    lines = _said().split(f"\n{heading}\n", 1)[1].splitlines()
    first = next(i for i, x in enumerate(lines) if x.startswith("|"))
    last = next(i for i, x in enumerate(lines[first:], first) if not x.startswith("|"))
    return [[c.strip().strip("*") for c in x.strip("|").split("|")] for x in lines[first + 2:last]]


def _mean(arm: str, of: Any) -> float:
    return statistics.mean(of(COUNTED[f"{arm}{i}"]) for i in range(4))


def _range(x: Any) -> str:
    return f"{x[1]:.3f} [{x[0]:.3f}, {x[2]:.3f}]"


def test_the_verdict_follows_from_the_cells(clock: Any) -> None:
    got, bank_says = clock.decide(CELLS, READINGS["known"]), READINGS["decision"]
    assert got == {k: v for k, v in bank_says.items() if k not in ("set_aside", "cells_made_by")}
    assert (got["verdict"], got["problems"], got["six_gave_other_games_than_the_known"], got["no_room"], bank_says["set_aside"]) == ("NO GAIN SHOWN", [], [], [], [])
    faster, a_day = (_range(got[k]) for k in ("middle_and_range", "generations_a_day"))
    assert f"**NO GAIN SHOWN (2026-12-25): eight players seal {faster.replace(' [', ' times as many games an hour as six [')}. That is {a_day.replace(' [', ' times as many generations a day [')}.**" in _said()
    *rows, mean = _table("## Verdict")
    for row, (s, e), x in zip(rows, PAIRS, got["eight_over_six"], strict=True):
        assert row == [str(CELLS[s]["generation"]), f"{CELLS[s]['seconds']:.1f}", f"{CELLS[e]['seconds']:.1f}", f"{got['games_an_hour'][s]:,} / {got['games_an_hour'][e]:,}", f"{x:.3f}"]
    assert mean[-1] == faster
    assert got["middle_and_range"][2] < clock.GO < clock.NOT_DECIDED
    assert "]. That is " in _said().splitlines()[2]
    assert _said().splitlines()[2].endswith("The long line and its successor [LO](2026-12-24-rl-long-line-newer-pin.md#the-place-for-eight-players) stay at six players.")
    assert {hashlib.sha256((SOURCE / f"{n}.py.txt").read_bytes()).hexdigest() for n in ("playcount", "timers")} == {bank_says["cells_made_by"][k] for k in ("script", "timers")}


def test_the_second_count_gives_the_same_word(clock: Any) -> None:
    """From the collects' own stamps, which leave out the call before the first and the return after the last."""
    stamped = {n: {**CELLS[n], "seconds": COUNTED[n]["stamped_seconds"], "games": COUNTED[n]["games"]} for n in CELLS}
    got = clock.decide(stamped, READINGS["known"])
    assert got["verdict"] == "NO GAIN SHOWN"
    assert f"{_range(got['middle_and_range'])}, the same word" in _said()
    out = (SOURCE / "recount.out.txt").read_text()
    assert f"the word by the stamps: {got['verdict']}\n" in out
    assert all(0 < CELLS[n]["seconds"] - COUNTED[n]["stamped_seconds"] < 2.5 for n in CELLS)
    for s, e in PAIRS:
        assert COUNTED[s]["different_openings"] == COUNTED[e]["different_openings"] == 3840
        assert COUNTED[s]["openings"] == COUNTED[e]["openings"]


def test_where_the_gain_goes(clock: Any) -> None:
    parts = (lambda c: c["first_move_s"], lambda c: c["last_player_done_s"] - c["first_move_s"], lambda c: c["seconds"] - c["last_player_done_s"], lambda c: c["seconds"])
    rows = _table("### Where the gain goes")
    assert [r[1:] for r in rows] == [[f"{_mean(arm, part):.1f}" for arm in "SE"] for part in parts]
    late, saved = _mean("E", parts[0]) - _mean("S", parts[0]), _mean("S", parts[1]) - _mean("E", parts[1])
    assert late > saved / 2
    ends = [_mean("E", of) - _mean("S", of) for of in (itemgetter("first_player_moves_s"), itemgetter("last_player_moves_s"))]
    assert (f"the first moves come {late:.0f} s later. That is the mean over the players: the first of eight moves {ends[0]:.1f} s later than the first of six, "
            f"the last one {ends[1]:.1f} s later.") in _said()
    assert f"is ready about {_mean('E', lambda c: c['last_net_ready_s']) - _mean('S', lambda c: c['last_net_ready_s']):.0f} s later" in _said()

    def over(of: Any) -> str:
        low, mid, high = clock.middle_and_range([of(COUNTED[e]) / of(COUNTED[s]) for s, e in PAIRS])
        return f"{mid:.2f} [{low:.2f}, {high:.2f}]"
    assert over(lambda c: c["live_rows"] / c["play_s"]).replace(" [", " times as many rows a second [") in _said()
    assert f"by a factor of {over(lambda c: c['us_a_row']['own'])}" in _said()
    assert f"It waits {over(lambda c: c['us_a_row']['wait for the card'])[:4]} times as long for the card a row" in _said()
    busy = [_mean(arm, lambda c: c["card_in_use_while_all_play_percent"]) for arm in "SE"]
    assert f"for {busy[0]:.0f}% of the time with six and {busy[1]:.0f}% with eight" in _said()
    moved = {arm: [round(COUNTED[f"{arm}{i}"]["card_in_use_once_all_have_moved_percent"]) for i in range(4)] for arm in "SE"}
    assert f"From the last player's first move on it is {statistics.mean(moved['S']):.0f}% with six and {min(moved['E'])} to {max(moved['E'])}% with eight." in _said()
    whole = [COUNTED[s]["card_in_use_percent"] for s, _ in PAIRS]
    assert f"over whole collects the six players here read {min(whole):.0f} to {max(whole):.0f}%" in _said()


def test_the_room_and_the_company() -> None:
    eight = [COUNTED[e] for _, e in PAIRS]
    most = max(c["card_most_mib"] for c in eight)
    a_player = max((c["card_most_mib"] - c["card_before_mib"]) / c["players"] for c in eight)
    assert f"peaked at {most:,} MiB, {a_player:,.0f} a player, so the charge of 1,064 covers them" in _said()
    assert min(c["host_least_free_mib"] for c in eight) > 60 * 1024
    others = {arm: [COUNTED[f"{arm}{i}"]["others_processors"] for i in range(4)] for arm in "SE"}
    both = others["S"] + others["E"]
    assert f"took {min(both):.1f} to {max(both):.1f} processors in each cell, {statistics.mean(both):.1f} on average" in _said()
    assert (f"It took about as much beside eight players ({statistics.mean(others['E']):.1f}) as beside six ({statistics.mean(others['S']):.1f}). "
            "That does not show that eight suffer no more from it than six") in _said()
    assert "Its effect on the ratio was not measured." in _said()  # the page setting: equal in all cells, but not on record there
    assert all(0.05 < COUNTED[n]["others_processors"] - COUNTED[n]["others_largest_program"] < 0.25 for pair in PAIRS for n in pair)
    (name,) = {COUNTED[n]["others_largest_program_name"] for pair in PAIRS for n in pair}
    assert f"stands under one program's name, `{name}`, which any script has. So the cells do not show whose job it was" in _said()
    assert f"save {READINGS['copy']['a_full_batch_saves_ms']:.2f} ms a full batch, and 0.5 was asked for" in _said()
    assert READINGS["copy"]["narrow_rows"] == "do not build"


def test_what_follows_from_the_word(clock: Any) -> None:
    said = _said()
    assert "- **Six players stay,** in LM and in LO. [LO's place for eight](2026-12-24-rl-long-line-newer-pin.md#the-place-for-eight-players) stays empty.\n" in said
    assert "- **Narrow rows are not built.**" in said
    assert "- **The registered expectation was too high:** a middle of about 1.08, and GO about even.\n" in said
    assert READINGS["decision"]["middle_and_range"][1] < 1.05 < 1.08     # below the model's range and the expectation
    assert "**Plans that counted on faster play from more players now count 1.0 for them.**" in said
    alone, later, crews, learning, pace = _table("### What this does to our forecasts")
    own = clock.middle_and_range([COUNTED[e]["us_a_row"]["own"] / COUNTED[s]["us_a_row"]["own"] for s, e in PAIRS])[1]
    assert alone[0].endswith("1.05 to 1.19 times the games an hour while a player's own time grows by up to a fifth")
    assert alone[1].startswith(f"Too high.** The own time grew by {own:.2f}, where the model says about 1.08 to 1.12. The clock says {READINGS['decision']['middle_and_range'][1]:.3f}.")
    assert later[0].startswith("Eight players among the later, faster loops")
    assert [later[1], learning[1], pace[1]] == ["Drops out", "Open, as above", "Unchanged"]
    assert crews[1].startswith("Open, and to be read with more doubt.**")


def test_the_records_that_wait_for_this_word_name_it() -> None:
    docs = ROOT / "docs"
    low, mid, high = READINGS["decision"]["middle_and_range"]
    newer = (docs / "experiments/2026-12-24-rl-long-line-newer-pin.md").read_text()
    assert f"is NO GAIN SHOWN: {mid:.3f} times the sealed games an hour [{low:.3f}, {high:.3f}]" in newer
    index = (docs / "experiments/README.md").read_text()
    line = next(x for x in index.splitlines() if "2026-12-24-player-count.md#verdict" in x)
    slow, a_day, fast = READINGS["decision"]["generations_a_day"]
    assert (f"**{READINGS['decision']['verdict']} (2026-12-25; the entry above is the registration).** Eight players seal {mid:.3f} times as many games an hour as six [{low:.3f}, {high:.3f}], "
            f"{a_day:.3f} times the generations a day [{slow:.3f}, {fast:.3f}]. The line and LO stay at six. In play eight are "
            f"{statistics.geometric_mean(COUNTED[e]['live_rows'] / COUNTED[e]['play_s'] * COUNTED[s]['play_s'] / COUNTED[s]['live_rows'] for s, e in PAIRS):.2f} times as fast, but they start "
            f"{_mean('E', lambda c: c['first_move_s']) - _mean('S', lambda c: c['first_move_s']):.0f} s later, and the card is in use {_mean('S', lambda c: c['card_in_use_while_all_play_percent']):.0f}% of the play "
            "with six already. Plans that counted on more players count 1.0 for them") in line
    assert "clock of eight](experiments/2026-12-24-player-count.md#verdict) showed no gain" in (docs / "simple_rl_loop.md").read_text()
