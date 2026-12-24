"""docs/experiments/2026-12-24-compiled-forward-clock.md: its rule reads made-up runs as the record says, and the run's own readings give its verdict."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import statistics
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any

import pytest
import torch

from chess_anti_engine.model.fast_forward import FastForward
from tests.test_collect_compiled_forward import _net, _planes

DOCS = Path(__file__).resolve().parents[1] / "docs/experiments"
RECORD = DOCS / "2026-12-24-compiled-forward-clock.md"
KNOWN = [{"generation": 533 + i, "games": 3840, "net_sha256": f"net{i}", "digest": f"line{i}"} for i in range(4)]


def _source(name: str, folder: str) -> Any:
    loader = SourceFileLoader(f"{name}_of_the_record", str(DOCS / "source" / folder / f"{name}.py.txt"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def clock() -> Any:
    return _source("clocktest", "2026-12-24-compiled-forward-clock")


def test_the_switch_runs_the_network_that_was_measured() -> None:
    """Bit for bit the ``lean16`` of the runs FF and FC, whose code stands beside their records."""
    x = _planes(12)
    with torch.no_grad():
        measured, switch = _source("fastnet", "2026-12-23-faster-self-play-forward").make_lean16(_net())(x), FastForward(_net())(x)
    assert set(measured) == set(switch) == {"policy_own", "wdl"}
    for k, v in measured.items():
        assert v.abs().max() > 0.1
        assert torch.equal(switch[k], v)


def _cells(shares: tuple[float, ...], more_rows: float = 1.0) -> dict[str, dict[str, Any]]:
    """A run in which F needs these shares of M's time a row. F's games are longer by ``more_rows``: they must not count against it."""
    cells: dict[str, dict[str, Any]] = {}
    for i, x in enumerate(shares):
        base = {"generation": 533 + i, "games": 3840, "net": f"net{i}", "timing_independent": True, "paused_seconds": 0.0, "finished": True}
        cells[f"M{i}"] = {**base, "seconds": 290.0 + i, "rows": 75000, "digest": f"line{i}", "compiled_forward": [None] * 6}
        cells[f"F{i}"] = {**base, "seconds": (290.0 + i) * x * more_rows, "rows": round(75000 * more_rows), "digest": f"fast{i}",
                          "forward_form_realised": "lean16_compiled", "compiled_forward": [{"programs": 7, "from_disk": 7}] * 6}
    cells["again"] = {**copy.deepcopy(cells["F0"]), "finished": True}
    return cells


def test_the_deciding_number_is_the_records(clock: Any) -> None:
    assert (clock.PLAY_S, clock.GENERATION_S, clock.GO, clock.GO_LOW, clock.SMALLER_LOW) == (284.0, 360.0, 1.10, 1.05, 1.03)
    assert clock.days(1.0) == 1.0
    assert round(clock.days(0.8848), 3) == 1.100
    text = RECORD.read_text()
    assert "360 / (76 + 284 · x)" in text
    assert "the middle is at least 1.10 and the lower end at least 1.05. With four pairs this also means that F is faster in each of them" in text
    assert "if the lower end is at least 1.03" in text
    assert "if the middle is at least 1.03" in text
    assert set(clock.FOLLOWS) == {"GO", "SMALLER GAIN", "UNCLEAR", "NO", "UNREAD"}
    assert all(f"| **{word}** |" in text for word in clock.FOLLOWS)
    cells = " ".join(f"{form}{i}" for form, i in clock.ORDER)
    assert f"`{cells}`" in text
    assert [form for form, _ in clock.ORDER] == list("MFFMMFFM")
    assert sorted(clock.ORDER) == sorted((f, i) for f in "MF" for i in range(4))


@pytest.mark.parametrize(("shares", "word"), [
    ((0.86, 0.87, 0.86, 0.87), "GO"), ((0.88, 0.885, 0.88, 0.885), "GO"),
    ((0.89, 0.895, 0.89, 0.895), "SMALLER GAIN"),       # the middle just under 1.10
    ((0.80, 0.80, 0.80, 1.01), "UNCLEAR"),              # a good middle, but one pair the other way and a wide range
    ((0.93, 0.95, 0.94, 0.95), "SMALLER GAIN"), ((0.97, 0.99, 0.98, 0.98), "NO"), ((1.02, 1.01, 1.02, 1.03), "NO")])
def test_the_words(clock: Any, shares: tuple[float, ...], word: str) -> None:
    for more_rows in (1.0, 1.04):
        got = clock.decide(_cells(shares, more_rows), KNOWN)
        assert got["verdict"] == word
        assert got["problems"] == got["not_into_the_line_before_it_is_explained"] == []
        assert got["same_games_as_the_line"] == "4 of 4"
        assert got["the_same_games_twice"] is True
        low, mid, high = got["generations_a_day"]
        assert low < mid < high


def test_go_means_that_every_pair_was_faster(clock: Any) -> None:
    """The range of four pairs always reaches past the slowest one, so the rule needs no word of its own for it."""
    for rest in (0.60, 0.70, 0.80, 0.90, 0.99):
        for spread in (0.0, 0.05, 0.1):
            x = (rest, rest + spread * (1.0 - rest), rest, 1.0)
            assert clock.middle_and_range(x)[2] > 1.0
            assert clock.decide(_cells(x), KNOWN)["verdict"] in ("UNCLEAR", "NO")


def test_a_wide_range_is_no_go(clock: Any) -> None:
    got = clock.decide(_cells((0.78, 0.94, 0.80, 0.93)), KNOWN)
    assert got["generations_a_day"][1] > 1.10
    assert got["verdict"] == "UNCLEAR"


def _change(name: str, **what: Any) -> Any:
    def apply(cells: dict[str, Any]) -> None:
        cells[name].update(what)
    return apply


@pytest.mark.parametrize(("spoil", "said"), [
    (lambda c: c.pop("M2"), "M2 did not finish"), (_change("F1", finished=False, why="another job"), "another job"),
    (_change("F3", forward_form_realised="module"), "F3 ran the forward module"), (_change("M0", forward_form_realised="lean16_compiled"), "M0 ran the forward"),
    (_change("F0", timing_independent=False), "paused or resumed"), (_change("M1", paused_seconds=3.0), "paused or resumed"),
    (_change("F2", compiled_forward=[{"programs": 7, "from_disk": 7}] * 5 + [{"programs": 7, "from_disk": 6}]), "compiled programs anew"),
    (_change("M3", net="net0"), "did not play the line's generation 536"), (_change("F1", games=12), "did not play the line's generation 534")])
def test_what_makes_it_unread(clock: Any, spoil: Any, said: str) -> None:
    cells = _cells((0.8,) * 4)
    assert clock.decide(cells, KNOWN)["verdict"] == "GO"
    spoil(cells)
    got = clock.decide(cells, KNOWN)
    assert got["verdict"] == "UNREAD"
    assert said in "; ".join(got["problems"])


@pytest.mark.parametrize(("spoil", "said"), [
    (_change("M2", digest="other"), "no longer gives the line's games"), (_change("again", digest="other"), "the same games twice"),
    (lambda c: c.pop("again"), "the same games twice")])
def test_a_wrong_answer_keeps_it_out_of_the_line(clock: Any, spoil: Any, said: str) -> None:
    cells = _cells((0.8,) * 4)
    spoil(cells)
    got = clock.decide(cells, KNOWN)
    assert got["verdict"] == "GO"
    assert [said in x for x in got["not_into_the_line_before_it_is_explained"]] == [True]


def test_the_start_is_read_from_the_stamps_of_the_last_collect(clock: Any) -> None:
    def stamp(name: str, at: int) -> str:
        return f"[simple_rl] stamp {name} generation=533 mono_ns={at} wall_ns=1 pid=2\n"
    log = stamp("collect_started", 1_000_000_000) + stamp("collect_net_ready", 2_000_000_000)
    log += stamp("collect_started", 10_000_000_000) + stamp("collect_net_ready", 31_000_000_000) + stamp("collect_net_ready", 30_500_000_000)
    assert clock.ready_after(log) == [20.5, 21.0]
    assert clock.ready_after("") == []


def test_numbers_to_look_at_are_no_part_of_the_verdict(clock: Any) -> None:
    cells = _cells((0.8,) * 4)
    for i in range(4):
        cells[f"F{i}"].update(gumbel_leaf_batches=210, gumbel_search_calls=10, draw_rate=0.14 if i else 0.30)
    got = clock.outside(cells, {"draw_rate": [0.13, 0.15], "batches_a_search": [20.4, 22.8]})
    assert got == ["F0: draw_rate 0.3, usual 0.13 to 0.15"]


@pytest.mark.parametrize("fault", ["stopped", "resumed", "another job"])
def test_a_cell_that_does_not_count_is_played_again_from_its_beginning(clock: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    """A collect goes on in a stopped folder and refuses a sealed one: either would leave the verdict UNREAD for good."""
    known = tmp_path / "generations.json"
    known.write_text(json.dumps({"generations": KNOWN}))
    driver = clock.Driver(argparse.Namespace(out=str(tmp_path / "run"), pin=str(DOCS.parents[1]), dry=str(known), minutes=75.0))
    place, found, bad = tmp_path / "run/M/gen_0534/collect", [], [True]

    class Cell:
        """Stands for the child: leaves a folder, writes its result, ends."""

        def __init__(self, cmd: list[str], **_: Any) -> None:
            found.append(place.exists())
            place.mkdir(parents=True, exist_ok=True)
            self.rc = 1 if bad[0] and fault == "stopped" else 0
            if self.rc == 0:
                Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps({"finished": True, "timing_independent": not (bad[0] and fault == "resumed")}))

        def wait(self, _: Any = None) -> int:
            return self.rc

        def poll(self) -> int:
            return self.rc
    monkeypatch.setattr(clock.subprocess, "Popen", Cell)
    monkeypatch.setattr(driver, "ask_gate", lambda: ["another job"] if bad[0] and fault == "another job" and found else [])
    if fault == "another job":
        with pytest.raises(SystemExit):
            driver.collect("M1", "M", 1, "M")
    else:
        assert not driver.collect("M1", "M", 1, "M")
    first = clock.load(tmp_path / "run/M1.json")
    assert not first["finished"]
    assert {"stopped": "exit 1", "resumed": "paused or resumed", "another job": "another job"}[fault] in first["why"]
    bad[0] = False
    assert driver.collect("M1", "M", 1, "M")
    assert found == [False, False]          # both began in an empty place
    assert driver.collect("M1", "M", 1, "M")
    assert len(found) == 2                  # and a good one is kept
    assert place.exists()


def test_the_driver_waits_for_a_test_that_exists(clock: Any) -> None:
    """pytest also ends well when it skips the switch's test on the card, so the driver looks for its name in the log."""
    said, file, name = clock.CARD_TEST.replace("::", " ").split()
    assert said == "PASSED"
    assert f"def {name}(" in (DOCS.parents[1] / file).read_text()
    assert all((DOCS.parents[1] / f).is_file() for f in clock.CUDA_TESTS)


# ---- the run itself

SOURCE = DOCS / "source/2026-12-24-compiled-forward-clock"
READINGS = json.loads((SOURCE / "readings.json").read_text())


def test_the_verdict_follows_from_the_readings(clock: Any) -> None:
    got = clock.decide(READINGS["cells"], READINGS["known"])
    assert {**got, "to_look_at": clock.outside(READINGS["cells"], READINGS["range_of_the_last_twelve"])} == READINGS["decision"]
    assert (got["verdict"], got["problems"], got["not_into_the_line_before_it_is_explained"]) == ("GO", [], [])
    low, mid, high = got["generations_a_day"]
    assert f"**Generations a day: {mid:.3f} [{low:.3f}, {high:.3f}].**" in RECORD.read_text()


def _table(heading: str) -> list[list[str]]:
    """The rows of the first table below ``heading``, without its head."""
    lines = RECORD.read_text().split(heading, 1)[1].splitlines()
    first = next(i for i, x in enumerate(lines) if x.startswith("|"))
    rows = []
    for x in lines[first:]:
        if not x.startswith("|"):
            break
        rows.append([c.strip().strip("*") for c in x.strip("|").split("|")])
    return [rows[0], *rows[2:]]


def test_the_tables_hold_the_readings(clock: Any) -> None:
    cells, shares = READINGS["cells"], clock.shares(READINGS["cells"])
    for i, row in enumerate(_table("## Verdict")[1:5]):
        m, f = cells[f"M{i}"], cells[f"F{i}"]
        assert row == [str(m["generation"]), f"{m['seconds']:.1f}", f"{f['seconds']:.1f}", f"{m['rows']:,} / {f['rows']:,}", f"{shares[i]:.3f}"]
    head, *rows = _table("### Why the gain grows")
    names = [x.strip("`") for x in head[1:]]
    assert names == [f"{f}{i}" for f, i in clock.ORDER] + ["again"]
    for row, key, places in zip(rows, ("last_process_ready_s", "after_that_s", "load_of_the_machine", "card_in_use_percent"), (1, 0, 1, 0), strict=True):
        assert row[1:] == [f"{cells[n][key]:.{places}f}" for n in names]


def test_the_expectation_for_the_line(clock: Any) -> None:
    x = clock.shares(READINGS["cells"])
    assert [round(clock.days(math.sqrt(a * b)), 2) for a, b in (x[:2], x[2:])] == [1.19, 1.33]
    saved = [READINGS["cells"][f"M{i}"]["seconds"] - READINGS["cells"][f"F{i}"]["seconds"] for i in range(4)]
    assert (round(sum(saved) / 4), round(min(saved)), round(max(saved))) == (81, 57, 105)


def test_the_numbers_outside_the_range_are_as_many_as_chance_gives() -> None:
    looks = 4 * len(READINGS["range_of_the_last_twelve"])
    assert (looks, round(looks * 2 / 13, 1), len(READINGS["decision"]["to_look_at"])) == (28, 4.3, 4)
    for key, pair in READINGS["pairs_F_minus_M"].items():
        got = [READINGS["cells"][f"F{i}"][key] - READINGS["cells"][f"M{i}"][key] for i in range(4)]
        assert pair["differences"] == pytest.approx(got, abs=1e-5)
        assert abs(pair["standard_errors"]) < 1.6
        assert pair["standard_errors"] == pytest.approx(statistics.mean(got) / (statistics.stdev(got) / 2), abs=0.01)


def test_the_run_can_be_identified() -> None:
    known = json.loads((SOURCE / "identities.json").read_text())
    assert known["code"]["sha256"] == hashlib.sha256((SOURCE / "clocktest.py.txt").read_bytes()).hexdigest() == known["seal"]["files"]["scripts/clocktest.py"]
    assert {f"run/{c}.json" for c in READINGS["cells"]} | {"run.log", "run/card.csv", "run/decision.json"} <= set(known["raw_files"])
    assert all(len(x["sha256"]) == 64 for x in known["raw_files"].values())
    for g, one in enumerate(READINGS["known"], 533):
        assert known["seal"]["files"][f"inputs/net_{g}.pt"] == one["net_sha256"]
