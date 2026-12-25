"""docs/experiments/2026-12-25-players-load-ahead.md: the rule of its clock test reads made-up cells as the record says, and the record's numbers are the code's."""
from __future__ import annotations

import copy
import importlib
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from chess_anti_engine.simple_rl import collect
from scripts import run_checks

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs/experiments/2026-12-25-players-load-ahead.md"
SOURCES = {"aheadclock": "2026-12-25-players-load-ahead", "shares": "2026-12-25-players-load-ahead", "playcount": "2026-12-24-player-count"}
PLAYERS = 6
KNOWN = [{"generation": 642 + i, "learn": 641 + i, "games": 3840, "net_sha256": f"net{i}", "digest": f"rows{i}", "games_sha256": f"games{i}", "updates": 274} for i in range(2)]


@pytest.fixture(scope="module")
def clock(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    """The driver with its harness, under the names that they have in the bank."""
    bank = tmp_path_factory.mktemp("bank") / "scripts"
    bank.mkdir()
    for name, record in SOURCES.items():
        shutil.copyfile(ROOT / f"docs/experiments/source/{record}/{name}.py.txt", bank / f"{name}.py")
    with pytest.MonkeyPatch.context() as m:
        m.delenv("AHEAD_CODE", raising=False)
        m.syspath_prepend(str(bank))
        yield importlib.import_module("aheadclock")
    for name in SOURCES:
        sys.modules.pop(name, None)


def _cell(clock: Any, name: str, seconds: float, slow: float = 0.0) -> dict[str, Any]:
    """A cell in which everything was in order, with so many seconds for a generation of the line, and ``slow`` more because its players started slowly."""
    half, ahead, sealed = clock.HALF[name[1]], name[0] == "A", seconds - clock.REST_S + slow
    started = 71.0 if ahead else 77.0
    first = started + (4.0 if ahead else clock.START_S) + slow
    return {"cell": name, "finished": True, "took_s": sealed + 20.0, "card": {"looks": 250, "card_peak_mib": 14000}, "least_free_mib": 40000,
            "made": {"generation": 642 + half, "net": f"net{half}", "games": 3840, "collect_procs": PLAYERS, "timing_independent": True, "paused_seconds": 0.0, "buffer_full_flushes": 0,
                     "forward_form_realised": "lean16_compiled", "compiled_forward": [{"programs": 7, "from_disk": 7}] * PLAYERS,
                     "ahead": [{"loading_seconds": 25.0, "waited_seconds": 40.0} if ahead else None] * PLAYERS},
            "learner": {"generation": 641 + half, "updates": 274, "rows_ahead": [640 + half], "ledger_ahead": True},
            "found": {"digest": f"rows{half}", "games_sha256": f"games{half}", "net": {"values": 900, "different": 0, "some": []}},
            "at": {"learned": 69.0, "started": started, "first": [first + k - (PLAYERS - 1) / 2 for k in range(PLAYERS)], "played": sealed - 2.0, "sealed": sealed, "RUN_GPU": {"memory_used_mib": 9800},
                   "RUN_AHEAD": {"players": PLAYERS, "loading_seconds": 25.0} if ahead else None}}


def _cells(clock: Any, today: float, *ahead: float) -> dict[str, dict[str, Any]]:
    """A generation in today's order takes so many seconds in every cell, and ahead these, pair by pair: two for the first round, four with the second."""
    return {n: _cell(clock, n, today if n[0] == "T" else ahead[int(n[1])]) for r in clock.ROUNDS[:len(ahead) // 2] for n in r}


@pytest.mark.parametrize(("today", "ahead", "word"), [
    (280, (250, 250), "LOAD AHEAD"), (280, (275, 275), "TODAY'S ORDER"), (260, (250, 250), "LOAD AHEAD"),
    (280, (250, 275), "UNREAD"),  # the halves disagree about the mark: four more cells are due
    (280, (250, 275, 250, 275), "LOAD AHEAD"), (280, (265, 278, 265, 278), "TODAY'S ORDER"),
    (280, (250, 278, 280, 280), "TODAY'S ORDER"), (280, (265, 278, 250, 250), "LOAD AHEAD")])  # by the first round alone these two would have the other word
def test_the_word_follows_from_the_seconds(clock: Any, today: float, ahead: tuple[float, ...], word: str) -> None:
    cells = _cells(clock, today, *ahead)
    got = clock.decide(cells, KNOWN)
    assert got["verdict"] == word
    assert clock.again(cells) is (word == "UNREAD" or len(ahead) == 4)
    if word != "UNREAD":
        assert got["mean"] == pytest.approx(sum(today / a for a in ahead) / len(ahead))


def test_a_slow_start_of_players_does_not_speak_for_loading_ahead(clock: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a gap the first starts are slow. That is on the clock in today's order alone, so there no more of a start counts than what it takes when nothing is cold."""
    plain = _cells(clock, 280, 272, 272)
    want = clock.decide(plain, KNOWN)
    assert (want["verdict"], want["seconds_of_slow_starts_that_do_not_count"]) == ("TODAY'S ORDER", {})

    def but(**slow: float) -> dict[str, Any]:
        return {**plain, **{n: _cell(clock, n, 280 if n[0] == "T" else 272, s) for n, s in slow.items()}}

    for slow in ({"T0": 15.0}, {"T0": 21.0, "T1": 14.0}):
        got = clock.decide(but(**slow), KNOWN)
        assert (got["verdict"], got["mean"], got["seconds_of_slow_starts_that_do_not_count"]) == ("TODAY'S ORDER", pytest.approx(want["mean"]), slow)
    assert clock.decide(but(T0=-5.0), KNOWN)["mean"] < want["mean"]  # one that is quicker counts as it was
    ahead = clock.decide(but(A0=30.0), KNOWN)  # and all of it counts where the players had time to load, also above those 19 s
    assert (ahead["times_todays_generations"]["0"], ahead["seconds_of_slow_starts_that_do_not_count"]) == (pytest.approx(280 / 302), {})
    monkeypatch.setattr(clock, "START_S", float("inf"))  # the rule as it was registered first
    assert clock.decide(but(T0=15.0, T1=15.0), KNOWN)["verdict"] == "LOAD AHEAD"


def test_the_first_cell_of_a_run_is_one_of_loading_ahead(clock: Any) -> None:
    """Whatever else is slow only at the beginning counts against it."""
    assert [r[0][0] for r in clock.ROUNDS] == ["A", "T"]
    assert sorted(n for r in clock.ROUNDS for n in r) == sorted(f"{k}{h}" for h in clock.HALF for k in "AT")
    cells = _cells(clock, 280, 262, 262)
    before = clock.decide(cells, KNOWN)["mean"]
    cells[next(iter(cells))]["at"]["sealed"] += 4.0
    assert clock.decide(cells, KNOWN)["mean"] == pytest.approx(before - (280 / 262 - 280 / 266) / 2)


def test_a_cell_without_the_beginning_of_its_collect_does_not_count(clock: Any) -> None:
    cells = _cells(clock, 280, 250, 250)
    del cells["T0"]["at"]["started"]
    got = clock.decide(cells, KNOWN)
    assert (got["verdict"], got["problems"]) == ("UNREAD", ["T0: not every moment is on record"])


def test_a_second_round_that_is_due_counts_with_its_faults(clock: Any) -> None:
    cells = _cells(clock, 280, 250, 275, 250, 275)
    cells["T3"]["made"]["paused_seconds"] = 1.0
    assert clock.decide(cells, KNOWN)["verdict"] == "UNREAD"
    del cells["T3"]
    assert "T3 was not played" in clock.decide(cells, KNOWN)["problems"]


@pytest.mark.parametrize(("name", "path", "to", "word"), [
    ("T1", ("finished",), False, "UNREAD"), ("A1", ("found",), {}, "UNREAD"), ("T0", ("made", "paused_seconds"), 1.0, "UNREAD"),
    ("A1", ("made", "compiled_forward"), [{"programs": 7, "from_disk": 6}], "UNREAD"), ("A0", ("learner", "rows_ahead"), [], "UNREAD"),
    ("A0", ("card", "looks"), 3, "UNREAD"), ("T1", ("made", "net"), "net0", "UNREAD"),
    ("A0", ("at", "RUN_AHEAD"), {"why": "25 GiB of the machine's memory are free, and 38 are wanted"}, "UNREAD"),
    ("A0", ("at", "RUN_AHEAD"), {"why": "20000 of the card's 32607 MiB are in use, and the players and the learn step may take 17106"}, "DOES NOT FIT"),
    ("A0", ("room",), True, "DOES NOT FIT"),
    ("A0", ("found", "digest"), "0", "NOT THE SAME DATA"), ("T0", ("found", "games_sha256"), "0", "NOT THE SAME DATA"),
    ("A1", ("found", "net", "different"), 1, "NOT THE SAME DATA"),
    ("T1", ("found", "net", "different"), 1, "LOAD AHEAD")])  # the card does not repeat a training alone, so the nets say nothing about the players
def test_what_is_not_in_order_has_the_word_that_the_record_names(clock: Any, name: str, path: tuple[str, ...], to: Any, word: str) -> None:
    cells = copy.deepcopy(_cells(clock, 280, 250, 250))
    at: Any = cells[name]
    for k in path[:-1]:
        at = at[k]
    at[path[-1]] = to
    cells[name].setdefault("why", "GPU memory.used")
    got = clock.decide(cells, KNOWN)
    assert got["verdict"] == word
    assert got["the_card_repeats_a_training"] is (path != ("found", "net", "different") or name[0] != "T")
    assert clock.decide({}, KNOWN)["verdict"] == "UNREAD"


def test_a_word_is_not_played_away(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    words = {"run-1": "UNREAD", "run-2": "NOT THE SAME DATA"}
    for x in words:
        (tmp_path / x).mkdir()
    monkeypatch.setattr(clock, "cells_of", lambda p: p.name)
    monkeypatch.setattr(clock, "decide", lambda name, _known: {"verdict": words[name]})
    assert clock.blocked(tmp_path / "run-2", KNOWN) == ""
    assert "EXPLAINED" in clock.blocked(tmp_path / "run-3", KNOWN)
    (tmp_path / "run-2/EXPLAINED").write_text("the cause")
    assert clock.blocked(tmp_path / "run-3", KNOWN) == ""
    for words["run-2"] in ("LOAD AHEAD", "TODAY'S ORDER", "DOES NOT FIT"):
        assert words["run-2"] in clock.blocked(tmp_path / "run-3", KNOWN)


def test_a_process_that_ends_during_a_look_costs_no_cell(clock: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """P8's list of the processes uses a glob, which raises then under Python 3.10, the driver's version."""
    lists, real = [], clock.pc.every_process

    def every_process() -> Any:
        lists.append(1)
        if len(lists) % 2:
            raise ProcessLookupError
        return real()

    monkeypatch.setattr(clock.pc, "every_process", every_process)
    beside = clock.Neighbours()
    beside.look()
    assert len(lists) == 4
    assert beside.shares()["all"] >= 0


def test_the_moments_are_read_from_the_logs(clock: Any, tmp_path: Path) -> None:
    def stamp(name: str, s: float) -> str:
        return f"[simple_rl] stamp {name} generation=642 mono_ns={int((1000 + s) * 1e9)} unix_ns=1 pid=2\n"

    (tmp_path / "learn.log").write_text(f"AHEADCLOCK released mono_ns={1000 * 10**9}\n" + stamp("updates_started", 21.5) + stamp("last_update", 62.0) + f"AHEADCLOCK learned mono_ns={1069 * 10**9}\n")
    (tmp_path / "collect.log").write_text('RUN_GPU {"memory_used_mib": 9800, "own_mib": 6384}\nRUN_AHEAD {"loading_seconds": 24.0, "players": 2}\n' + stamp("collect_started", 71.0)
                                          + stamp("collect_first_move", 75.0) + stamp("collect_first_move", 74.0) + stamp("collect_played", 249.0) + stamp("collect_sealed", 251.0))
    assert clock.moments(tmp_path) == {
        "first": [74.0, 75.0], "updating": 21.5, "updated": 62.0, "started": 71.0, "played": 249.0, "sealed": 251.0, "learned": 69.0,
        "RUN_AHEAD": {"loading_seconds": 24.0, "players": 2}, "RUN_GPU": {"memory_used_mib": 9800, "own_mib": 6384}}


def test_the_record_has_the_numbers_of_the_code(clock: Any) -> None:
    text, card, idle = RECORD.read_text(), 32607, 4608
    for players in (6, 8):
        held = round(players * collect._COMPILED_PLAYER_MIB)
        both = round(collect._COMPILED_PLAYER_MARGIN * (held + run_checks.LEARN_STEP_MIB))
        rows = [f"{x:,}" for x in (held, both, idle + both)]
        at = 2 if players == 6 else 3
        table = [x.split("|")[at].strip() for x in text.splitlines() if x.startswith("| ") and x.count("|") == 4]
        assert set(rows) <= set(table), (players, rows)
        assert idle + both <= collect.VRAM_USABLE_FRACTION * card
    assert f"| what may be used of the card's {card:,}: 83 % | {round(collect.VRAM_USABLE_FRACTION * card):,} |" in text
    assert f"the mean is at least **{clock.LEAST}**" in text
    assert f"{clock.REST_S:.0f} s in either order" in text
    assert f"the card passes {clock.pc.CARD_LIMIT_MIB // 1024} GiB" in text
    assert f"when it cannot be read for {clock.pc.BLIND_S:.0f} s" in text
    assert f"less than {clock.HOST_LEAST_FREE_MIB // 1024} GiB of the machine's memory are free" in text
    assert f"counts for {clock.START_S:.0f} s at most" in text
    assert [" ".join(x[0] for x in r) for r in clock.ROUNDS] == ["A T T A", "T A A T"]
    assert "The order is A T T A" in text
    assert "four more cells are played, T A A T" in text
    assert set(clock.FOLLOWS) == {x.split("|")[1].strip() for x in text.splitlines() if x.startswith("| ") and x.split("|")[1].strip() in clock.FOLLOWS}


def test_the_shares_in_the_record_are_those_of_the_rule(clock: Any) -> None:
    """The record's table is the file that the simulation wrote, by the rule as it is now; and a few runs of it here say the same."""
    simulation = importlib.import_module("shares")
    head, _, *lines = (ROOT / "docs/experiments/source/2026-12-25-players-load-ahead/shares.out.txt").read_text().splitlines()
    assert f"mark {clock.LEAST}, a start of today's players counts for {clock.START_S:.0f} s at most, order A T T A, then T A A T" in head
    found = {}
    for x in lines:
        share = x[70:].split()
        found[x[:8].strip(), x[8:54].strip(), round(float(x[54:68]) / 100, 3)] = [float(v) for v in share[:len(simulation.GAINS)]]
    rows = [[c.strip() for c in x.split("|")[1:-1]] for x in RECORD.read_text().splitlines() if x.startswith(("| as registered first |", "| now |"))]
    assert len(rows) == 2 * len(simulation.CASES) == len(found) / 2
    for rule, case, *shares in rows:
        both = [found["now" if rule == "now" else "before", case, s] for s in simulation.SPREADS]
        assert shares == [f"{a:.1f} to {b:.1f}" if a <= b else f"{b:.1f} to {a:.1f}" for a, b in zip(*both, strict=True)], (rule, case)
    few = simulation.shares(clock, 200, (1.0, 1.07))
    assert (clock.START_S, clock.ROUNDS[0][0]) == (19.0, "A0")  # it puts the rule back
    for (rule, case, spread), (got, _) in few.items():
        exact = found[rule, case, spread]
        assert [abs(a - b) < 9 for a, b in zip(got, (exact[0], exact[3]), strict=True)] == [True, True], (rule, case, spread, got)
