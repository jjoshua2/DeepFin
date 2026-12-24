"""docs/experiments/2026-12-24-player-count.md: its rule reads made-up runs as the record says, a full card ends the run, and its timers reach real players."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from importlib.machinery import SourceFileLoader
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
    return _load(bank, "playcount")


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
                "made_by": {"code": "one", "script": "one", "timers": "one"}}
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
    assert "less than 20 GiB of the machine's memory" in text
    assert set(clock.FOLLOWS) == {"GO", "NO GAIN SHOWN", "SLOWER", "NOT USABLE", "UNREAD"}
    assert all(f"| **{word}** |" in text for word in clock.FOLLOWS)
    assert f"`{' '.join(f'{arm}{i}' for arm, i in clock.ORDER)}`" in text
    assert [arm for arm, _ in clock.ORDER] == list("SEESSEES")
    assert sorted(clock.ORDER) == sorted((arm, i) for arm in "SE" for i in range(4))
    assert "**Narrow rows are built only if that is at least 0.5 ms.**" in text
    assert _load(bank, "copytime").NEEDED_MS == 0.5


@pytest.mark.parametrize(("faster", "word"), [
    ((1.10, 1.12, 1.09, 1.14), "GO"), ((1.07, 1.068, 1.07, 1.066), "GO"), ((1.06, 1.065, 1.06, 1.065), "NO GAIN SHOWN"),
    ((1.40, 1.00, 1.30, 0.90), "NO GAIN SHOWN"),        # a good middle, but a range that reaches below today's
    ((0.90, 1.05, 0.92, 1.04), "NO GAIN SHOWN"),        # a middle below today's, but a range that reaches above it
    ((1.0, 1.0, 1.0, 1.0), "NO GAIN SHOWN"), ((0.95, 0.94, 0.95, 0.94), "SLOWER")])
def test_the_words(clock: Any, faster: tuple[float, ...], word: str) -> None:
    got = clock.decide(_cells(faster), KNOWN)
    assert got["verdict"] == word
    assert got["problems"] == got["six_gave_other_games_than_the_known"] == got["no_room"] == []
    assert got["eight_over_six"] == pytest.approx(faster, abs=1e-4)
    low, mid, high = got["middle_and_range"]
    assert low < mid < high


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
    (_change("E1", players=[{}] * 7), "E1: not every player is on record"),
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
        assert t["finishing games"] > 0
        assert sum(v for k, v in t.items() if k not in ("play", "own")) == pytest.approx(t["play"])
        assert t["own"] == pytest.approx(t["play"] - t["wait for the card"])
        assert p["timers_s"] < 0.05 * p["seconds"]["play"]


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


def test_the_wait_is_not_a_players_own_time(bank: Path) -> None:
    timers = _load(bank, "timers")
    t = {"play": 100.0, "wait": 40.0, "evaluator_leaves": 9.0, "evaluator_roots": 1.0, "launch_forward": 6.0, "search_prep": 20.0, "search_init": 2.0, "search_policy": 3.0,
         "search_glue": 1.0, "search_call": 80.0, "search_total": 78.0, "records": 4.0, "phase_finalize": 8.0, "phase_tb_adjudicate": 2.0}
    got = timers.table({k: v * 1e-6 for k, v in t.items()}, {"board_plies": 1})
    assert got == pytest.approx({"wait for the card": 40.0, "launch: rows out, programs started": 6.0, "launch: the rest of the evaluator": 4.0, "C: leaves prepared": 20.0,
                                 "search: Python": 8.0, "records": 4.0, "finishing games": 8.0, "tablebase adjudication": 2.0, "the rest": 8.0, "play": 100.0, "own": 60.0})
