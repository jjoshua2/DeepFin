"""Run PD (docs/experiments/2026-12-30-puct-vs-engine-default.md): its launcher, its reader's refusals and its rule.

The harness is the real one with its slots and the reader is the registered one; only the engines are scripted, as in PF's replay test.
They give DeepFin's replies, print the PUCT counts line and move by the position alone. The GPU gate, which would probe a card, is
replaced by its one line.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.test_gpf_fair_play_scripts import _book
from tests.test_puct_vs_fb_slots_replay import ENGINE, HARNESS

NAME = "2026-12-30-puct-vs-engine-default"
EXPERIMENTS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
SOURCE = EXPERIMENTS / "source" / NAME
GPF = "source/2026-12-18-uci-gumbel-vs-puct-play/gpf_read.py.txt"
LOOK, PAIRS, SLOTS = 6, 10, 3      # pairs before the look, all pairs


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _once(text: str, *changes: tuple[str, str]) -> str:
    for old, new in changes:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


@pytest.fixture
def reader() -> ModuleType:
    loader = importlib.machinery.SourceFileLoader("pd_read", str(SOURCE / "pd_read.py.txt"))
    spec = importlib.util.spec_from_loader("pd_read", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def test_the_record_names_the_files_as_they_are() -> None:
    record = (EXPERIMENTS / f"{NAME}.md").read_text(encoding="utf-8")
    launcher = (SOURCE / "pd.sh.txt").read_text(encoding="utf-8")
    assert _sha(SOURCE / "pd.sh.txt") in record
    assert f"{_sha(SOURCE / 'pd_read.py.txt')}  $O/pd_read.py\n" in launcher
    hashes = re.findall(r"(?m)^([0-9a-f]{64})  \$O/", launcher)
    assert len(hashes) == 4
    assert all(x in record for x in hashes)
    assert f"]({NAME}.md)" in (EXPERIMENTS / "README.md").read_text(encoding="utf-8")


class Rig:
    """The launcher, the reader and a clean worktree in a directory of their own. Changed: the harness and the engine (stand-ins), the
    pairs of the two counted cells, the time of a move (the engine sleeps by its nodes), and the hashes. ``hold`` stands for the line's marker."""

    def __init__(self, root: Path) -> None:
        self.run, self.said = root / "run", ""
        tree, src, books = root / "w", root / "src", root / "books"
        for d in (tree / "scripts", tree / "stub", src, books, (tree / "docs/experiments" / GPF).parent):
            d.mkdir(parents=True)
        (tree / "scripts" / "stub.py").write_text(HARNESS)
        (tree / "stub" / "__init__.py").write_text("")
        slept = 'time.sleep(plan.get("slow", {}).get(root, plan.get("each", 0)))'
        (tree / "stub" / "engine.py").write_text(_once(ENGINE, (slept, 'time.sleep(0.04 if path == "pucv" else n / 1.25e5)')))
        shutil.copyfile(EXPERIMENTS / GPF, tree / "docs/experiments" / GPF)
        lines = _book()
        for name, part in (("time", lines[:PAIRS]), ("smoke", lines[20:21]), ("pace", lines[21:22])):
            (books / f"book_{name}.txt").write_text("\n".join(part) + "\n")
        (root / "net.pt").write_text("net")
        engine = ("chess_anti_engine.uci", "stub.engine")
        text = _once((SOURCE / "pd_read.py.txt").read_text(encoding="utf-8"), engine, ("LOOK, PAIRS = 30, 100 ", f"LOOK, PAIRS = {LOOK}, {PAIRS} "),
                     ("LOOK, 20, 3000,", "LOOK, 3, 600,"), ("PAIRS - LOOK, 30, 5400,", "PAIRS - LOOK, 3, 600,"))
        (src / "pd_read.py.txt").write_text(text, encoding="utf-8")
        text = _once((SOURCE / "pd.sh.txt").read_text(encoding="utf-8"), engine, ("scripts/match_vs_uci.py", "scripts/stub.py"))
        for name, path in (("pd_read.py", src / "pd_read.py.txt"), *((f"book_{b}.txt", books / f"book_{b}.txt") for b in ("time", "smoke", "pace"))):
            text, n = re.subn(rf"(?m)^[0-9a-f]{{64}}(?=  \$O/{re.escape(name)}$)", _sha(path), text)
            assert n == 1, name
        (src / "pd.sh.txt").write_text(text, encoding="utf-8")
        for args in (("init", "-q"), ("add", "-A"), ("-c", "user.name=x", "-c", "user.email=x@example.org", "commit", "-qm", "x")):
            subprocess.run(["git", "-C", str(tree), *args], check=True)
        pin = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        self.launcher, self.hold = src / "pd.sh.txt", root / "line-hold"
        self.hold.touch()
        self.env = {"PATH": os.environ["PATH"], "HOME": str(root), "W": str(tree), "PIN": pin, "PY": sys.executable, "BOOKS": str(books), "TB": "/tb/a:/tb/b",
                    "NET": str(root / "net.pt"), "NET_SHA": _sha(root / "net.pt"), "O": str(self.run), "SLOTS": str(SLOTS), "DEVICE": "cuda", "LINE_HOLD": str(self.hold),
                    "STUB_CALLS": str(root / "calls"), "STUB_PIDS": str(root / "pids")}

    def stage(self, name: str, *, let_go_in: str = "") -> int:
        """Run a stage. ``let_go_in``: take the line's marker away while that cell is being played."""
        with subprocess.Popen(["bash", str(self.launcher)], env={**self.env, "STAGE": name}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
            try:
                while let_go_in and p.poll() is None and self.hold.exists():
                    if (self.run / "cells" / let_go_in / "games.jsonl").exists():
                        self.hold.unlink()
                    time.sleep(0.01)
                self.said = p.communicate(timeout=900)[0]
            finally:
                p.terminate()      # nothing, if it has ended; else the launcher ends its match and its engines
        return p.returncode

    def calls(self) -> int:
        """How often the harness was started."""
        file = Path(self.env["STUB_CALLS"])
        return len(file.read_text().splitlines()) if file.exists() else 0

    def tool(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(self.run / "pd_read.py"), *args], capture_output=True, text=True, check=False)

    def read(self, name: str) -> dict[str, Any]:
        return json.loads((self.run / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> Rig:
    """Everything up to the look, played once. On the way the line's marker is missing once before a cell, and once it goes during a cell."""
    rig = Rig(tmp_path_factory.mktemp("rig"))
    assert rig.stage("1") == 2      # no setup yet
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("2") == 2      # nothing to look at yet
    rig.hold.unlink()
    assert (rig.stage("1"), rig.calls()) == (9, 0), rig.said
    assert "the line is no longer held, so smoke is not started" in rig.said
    rig.hold.touch()
    assert (rig.stage("1", let_go_in="smoke"), rig.calls()) == (9, 1), rig.said      # the cell is played to its end, the next one is not begun
    assert "the line is no longer held, so pace800 is not started" in rig.said
    assert rig.read("readings/smoke.json")["verdict"] == "READ"
    rig.hold.touch()
    assert (rig.stage("1"), rig.calls()) == (0, 6), rig.said      # the smoke is not played again
    return rig


def test_the_look_and_the_rest_at_the_time_that_was_measured(played: Rig) -> None:
    rig = played
    smoke, clock, first = rig.read("readings/smoke.json"), rig.read("clock.json"), rig.read("readings/time1.json")
    assert (smoke["verdict"], smoke["pairs"], smoke["slots"], smoke["nodes"]) == ("READ", SLOTS, SLOTS, {"A": 800, "B": 800})
    assert "elo" not in smoke
    assert rig.read("readings/pace25600.json")["compiled"] is True
    assert list(clock["default_s"]) == ["800", "3200", "12800", "25600"]
    assert 3200 <= clock["default_nodes"] < 12800      # 40 ms of PUCT are 5,000 nodes of the default, here
    assert clock["default_nodes"] % 50 == 0
    assert clock["puct_still_slower"] is False
    assert (first["verdict"], first["pairs"], first["nodes"], first["puct_forwards_a_move"]) == ("READ", LOOK, {"A": 800, "B": clock["default_nodes"]}, 40)
    assert sum(first["wdl"]) == 2 * LOOK
    seen = rig.read("decision.json")
    assert seen["verdict"] in ("THE LOOK LETS IT GO ON: PLAY THE REST", "NOT AHEAD AT EQUAL TIME, SEEN AT THE LOOK")      # the engines play at random
    assert seen["all_pairs"] is None

    def look(*elo: float) -> None:
        (rig.run / "readings/time1.json").write_text(json.dumps({**first, "elo": elo}))

    look(-60, -120, -0.1)
    assert (rig.stage("2"), rig.calls()) == (0, 6), rig.said      # it ends there: nothing more is played
    assert rig.read("decision.json")["verdict"] == "NOT AHEAD AT EQUAL TIME, SEEN AT THE LOOK"
    look(-60, -120, 0)
    assert (rig.stage("2"), rig.calls()) == (0, 7), rig.said
    rest, end = rig.read("readings/time2.json"), rig.read("decision.json")
    assert (rest["verdict"], rest["pairs"], rest["nodes"]) == ("READ", PAIRS - LOOK, first["nodes"])
    scores = [float(x) for x in f"{first['pair_scores']} {rest['pair_scores']}".split()]
    assert len(scores) == PAIRS
    assert end["all_pairs"]["score"] == round(sum(scores) / PAIRS, 5)
    assert end["verdict"] in ("AHEAD AT EQUAL TIME", "NOT AHEAD AT EQUAL TIME")
    fens = [{json.loads(x)["opening_fen"] for x in (rig.run / f"cells/{c}/games.jsonl").read_text().splitlines()[1:]} for c in ("time1", "time2")]
    assert (len(fens[0]), len(fens[1]), len(fens[0] | fens[1])) == (LOOK, PAIRS - LOOK, PAIRS)      # the rest plays the lines that are left
    assert (rig.stage("1"), rig.stage("2"), rig.calls()) == (0, 0, 7)      # everything is read: nothing is played again


def _copy(played: Rig, root: Path) -> Path:
    """The played run in a folder of its own. Its cells read clean there."""
    run = root / "run"
    shutil.copytree(played.run, run)
    for name in ("smoke", "time1"):
        header = run / "cells" / name / "games.jsonl"      # the engine command names the net by the run's folder
        header.write_text(header.read_text().replace(str(played.run), str(run)))
        clean = played.tool("cell", str(run), name)
        assert (clean.returncode, json.loads(clean.stdout)["invalid"]) == (0, [])
    return run


def test_a_smoke_whose_slots_differ_is_unread(tmp_path: Path, played: Rig) -> None:
    run = _copy(played, tmp_path)
    file = run / "cells/smoke/info.jsonl"
    text = file.read_text()
    at = text.rindex("forwards=40")
    file.write_text(text[:at] + "forwards=39" + text[at + 11:])
    got = json.loads(played.tool("cell", str(run), "smoke").stdout)
    assert (got["verdict"], got["invalid"]) == ("UNREAD", ["the slots did not play the same games"])


@pytest.mark.parametrize(("code", "left", "verdict"), [("3", LOOK - 1, "READ"), ("3", 2, "UNREAD"), ("0", LOOK - 1, "UNREAD")])
def test_a_cell_that_ended_at_its_wall_limit_is_read_from_its_floor_on(tmp_path: Path, played: Rig, code: str, left: int, verdict: str) -> None:
    run = _copy(played, tmp_path)
    d = run / "cells/time1"
    (d / "match.rc").write_text(f"{code}\n")
    (d / "games.jsonl").write_text("".join((d / "games.jsonl").read_text().splitlines(keepends=True)[:1 + 2 * left]))
    games = re.split(r"(?m)^(?=\[Event )", (d / "match.pgn").read_text())[1:]
    assert len(games) == 2 * LOOK
    (d / "match.pgn").write_text("".join(games[:2 * left]))
    got = json.loads(played.tool("cell", str(run), "time1").stdout)
    assert (got["verdict"], got["pairs"]) == (verdict, left)
    assert got["invalid"] == ([] if verdict == "READ" else [f"{2 * left} of {2 * LOOK} games"])


COUNT = '"string": "pucv search nodes=800 batches=40'
B_THREADS = "info string Threads set to 3 -- NO EFFECT on the search: the search path is path=gumbel "


@pytest.mark.parametrize(("name", "old", "new", "why"), [
    ("info.jsonl", COUNT, COUNT.replace("800", "799"), "PUCT count is missing, wrong or out of place"),
    ("info.jsonl", COUNT, '"string": "other', "PUCT count is missing, wrong or out of place"),
    ("info.jsonl", "stop_at_pending=true", "stop_at_pending=false", "PUCT count is missing, wrong or out of place"),
    ("match.log", "the search path is path=pucv ", "the search path is path=gumbel ", "name the search paths"),
    ("match.log", "info string VLStopAtPending set to true", "info string VLStopAtPending set to false", "took"),
    ("match.log", "gpu_gate: match_vs_uci: OK", "gpu_gate: match_vs_uci: OK shared", "GPU gate"),
    ("match.rc", "0", "124", "exit code 124"),
    ("games.jsonl", '"options_b":{', '"options_b":{"CScale":"1.0",', "seat B was given"),
    ("games.jsonl", '"nodes_a":800', '"nodes_a":1600', "nodes, draw rule"),
    ("games.jsonl", '"nodes_b":', '"nodes_b":1', "nodes, draw rule"),
    ("games.jsonl", '"openings_offset":0', '"openings_offset":6', "openings from line 6 on"),
    ("games.jsonl", " --no-compile", "", "engine commands"),
    ("games.jsonl", '"termination":"rules"', '"termination":"illegal_or_null"', "terminations"),
])
def test_the_reader_refuses(tmp_path: Path, played: Rig, name: str, old: str, new: str, why: str) -> None:
    run = _copy(played, tmp_path)
    file = run / "cells/time1" / name
    assert old in file.read_text(encoding="utf-8")
    file.write_text(file.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
    got = json.loads(played.tool("cell", str(run), "time1").stdout)
    assert got["verdict"] == "UNREAD"
    assert any(why in x for x in got["invalid"]), got["invalid"]
    assert "elo" not in got


EVEN, GOOD, BAD = [1.0, 0.0], [0.75, 0.5], [0.0, 0.25]      # opening pairs with a mean of 0.5 (and a wide spread), 0.625 and 0.125
ON, OUT = [-60, -120, 0.0], [-60, -120, -0.1]                # a look whose upper end is not below 0, and one that is


@pytest.mark.parametrize(("look", "first", "rest", "slower", "word"), [
    (None, GOOD, None, False, "UNREAD"),
    ("UNREAD", GOOD, None, False, "UNREAD"),
    (ON, GOOD, None, False, "THE LOOK LETS IT GO ON: PLAY THE REST"),
    (OUT, BAD, None, False, "NOT AHEAD AT EQUAL TIME, SEEN AT THE LOOK"),
    (OUT, BAD, None, True, "NOT AHEAD AT EQUAL TIME, SEEN AT THE LOOK"),
    (ON, GOOD, "UNREAD", False, "UNREAD"),
    (ON, GOOD, GOOD, False, "AHEAD AT EQUAL TIME"),
    (ON, GOOD, GOOD, True, "AHEAD, BUT WITH MORE TIME THAN THE DEFAULT"),
    (ON, GOOD, EVEN, False, "NOT AHEAD AT EQUAL TIME"),      # a mean of 0.54, but the lower end is below one half
    (ON, GOOD, EVEN, True, "NOT AHEAD AT EQUAL TIME"),
    (ON, GOOD, BAD, False, "NOT AHEAD AT EQUAL TIME"),       # the pairs before the look alone would be ahead
    (ON, BAD, GOOD, False, "NOT AHEAD AT EQUAL TIME"),       # and here the pairs after it
])
def test_the_rule(tmp_path: Path, reader: ModuleType, look: Any, first: list[float], rest: Any, slower: bool, word: str) -> None:
    (tmp_path / "readings").mkdir()
    (tmp_path / "clock.json").write_text(json.dumps({"default_nodes": 25600 if slower else 5000, "puct_still_slower": slower}))

    def bank(name: str, elo: Any, scores: list[float]) -> None:
        reading = {"verdict": "UNREAD"} if elo == "UNREAD" else {"verdict": "READ", "elo": elo, "pair_scores": " ".join(map(str, scores))}
        (tmp_path / f"readings/{name}.json").write_text(json.dumps(reading))

    if look is not None:
        bank("time1", look, first * 15)
    if rest == "UNREAD":
        bank("time2", "UNREAD", [])
    elif rest is not None:
        bank("time2", [0, 0, 0], rest * 35)
    assert reader.verdict(str(tmp_path))[0] == word


def test_an_option_that_nobody_asked_for_is_seen(tmp_path: Path, played: Rig) -> None:
    run = _copy(played, tmp_path)
    file = run / "cells/time1/match.log"
    text, n = re.subn(rf"(?m)^(<UciProtocol .*?)({re.escape(B_THREADS)})", r"\1info string CScale set to 1.0'\n\1\2", file.read_text(encoding="utf-8"), count=1)
    assert n == 1
    file.write_text(text, encoding="utf-8")
    got = json.loads(played.tool("cell", str(run), "time1").stdout)
    assert got["verdict"] == "UNREAD"
    assert len(got["invalid"]) == 1
    assert "(B) took ['CScale set to 1.0'" in got["invalid"][0]


@pytest.mark.parametrize("nodes", [800, 799])
def test_a_count_on_a_move_of_the_default_is_seen(tmp_path: Path, played: Rig, nodes: int) -> None:
    """A good count and a wrong one, on the default's answer to PUCT's first banked move."""
    run = _copy(played, tmp_path)
    file = run / "cells/time1/info.jsonl"
    lines = file.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    assert row["string"].startswith("pucv search nodes=800 ")
    lines.append(json.dumps({**row, "ply": row["ply"] + 1, "string": row["string"].replace("nodes=800 ", f"nodes={nodes} ")}))
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    got = json.loads(played.tool("cell", str(run), "time1").stdout)
    assert (got["verdict"], len(got["invalid"])) == ("UNREAD", 1)
    assert got["invalid"][0].startswith("1 moves whose PUCT count is missing, wrong or out of place, the first: ['game "
                                        f"{row['game']} ply {row['ply'] + 1} (seat B, ")


@pytest.mark.parametrize(("seat", "text", "faulty"), [
    ("default", "search incomplete reason=solved_root_without_move_witness root_status=1 child_checks=32 move=e2e4 outcome_preserved=UNVERIFIED "
                "source=root_policy bestmove_fallback_used=1 witness_unavailable_roots=1", True),
    ("default", "search not started; bestmove_fallback_used=1 source=root_policy move=e2e4", True),
    ("default", "WARNING search failed on 1 consecutive move(s); this move is UNSEARCHED (fallback)", True),
    ("default", "tree memory full: footprint 16380 MB of Hash 16384 MB (next chunk would exceed it); stopping search at 900 ms (no deadline); "
                "raise Hash to search longer", True),
    ("default", "every searched move is lost or below a draw; playing a move that draws", False),
    ("default", "move unsearched (0 visits): score is the network's evaluation of this position, not a search result", False),
    ("puct", "WARNING search failed on 1 consecutive move(s); this move is UNSEARCHED (fallback)", True),
])
def test_a_fault_that_only_a_moves_info_string_reports_is_seen(tmp_path: Path, played: Rig, seat: str, text: str, faulty: bool) -> None:
    """The engine's own words, as the last info string of one move. The move keeps the node count of an update that came before the fault, and
    the reader lets the default have a few such moves: so the string alone must make the cell UNREAD, and a harmless one must not."""
    run = _copy(played, tmp_path)
    strings, moves = run / "cells/time1/info.jsonl", run / "cells/time1/moves.csv"
    lines = [json.loads(x) for x in strings.read_text(encoding="utf-8").splitlines()]
    row = lines[0]
    assert row["engine"] == "puct"
    if seat == "puct":
        row["string"] = text      # the engine withholds the counts of a search that did not end
    else:
        row = {"game": row["game"], "ply": row["ply"] + 1, "engine": seat, "string": text}
        lines.append(row)
    strings.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    with moves.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    mine, = (r for r in rows if (int(r["game"]), int(r["ply"])) == (row["game"], row["ply"]))
    assert mine["engine"] == seat
    mine["nodes"] = "640"
    with moves.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    got = json.loads(played.tool("cell", str(run), "time1").stdout)
    if not faulty:
        assert (got["verdict"], got["invalid"]) == ("READ", [])
        return
    assert got["verdict"] == "UNREAD"
    assert "elo" not in got
    assert (f"1 moves on which an engine reported a fault or a search that did not end, the first: ['game {row['game']} ply {row['ply']} "
            f"({seat}): {text}']") in got["invalid"]
    assert len(got["invalid"]) == (1 if seat == "default" else 2)      # PUCT may have no move with fewer nodes and no reason


def test_the_score_takes_both_games_of_a_pair(tmp_path: Path, played: Rig) -> None:
    run = _copy(played, tmp_path)
    file = run / "cells/time1/games.jsonl"
    head, *games = map(json.loads, file.read_text(encoding="utf-8").splitlines())
    for g in games:      # PUCT wins every game as White and loses every game as Black
        g["score_a"] = float(g["a_is_white"])
    file.write_text("".join(json.dumps(x) + "\n" for x in (head, *games)), encoding="utf-8")
    got = json.loads(played.tool("cell", str(run), "time1").stdout)
    assert (got["verdict"], got["score"], got["pair_sd"], got["elo"][0], got["wdl"]) == ("READ", 0.5, 0.0, 0.0, [LOOK, 0, LOOK])


def test_the_order_of_the_cells(tmp_path: Path, reader: ModuleType) -> None:
    """Every cell waits for the one before it, an UNREAD one is played again, and the rest is open by the look alone."""
    (tmp_path / "readings").mkdir()

    def bank(**cells: Any) -> None:
        for name, reading in cells.items():
            (tmp_path / f"readings/{name}.json").write_text(json.dumps(reading))

    def following(stage: str) -> str:
        return reader.following(str(tmp_path), stage)

    read, unread = {"verdict": "READ", "elo": [10, -70, 95]}, {"verdict": "UNREAD"}
    for name in ("smoke", "pace800", "pace3200", "pace12800", "pace25600", "time1"):
        with pytest.raises(SystemExit, match="2"):
            following("2")
        assert following("1") == name
        bank(**{name: unread})
        assert following("1") == name
        with pytest.raises(SystemExit, match="2"):
            following("2")
        bank(**{name: read})
    assert (following("1"), following("2")) == ("done", "time2")
    bank(time2=unread)
    assert (following("1"), following("2")) == ("done", "time2")
    bank(time2=read)
    assert (following("1"), following("2")) == ("done", "done")
    bank(time2=unread, time1={"verdict": "READ", "elo": [-90, -170, -10]})
    assert (following("1"), following("2")) == ("done", "done")


def test_the_estimate_and_the_equal_time_node_count(tmp_path: Path, reader: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    # 30 pairs at 0.75 and 10 at 0.25: mean 0.625, spread 0.21926, so 0.625 +- 1.96 * 0.21926 / sqrt(40) = 0.55705 to 0.69295
    assert reader.estimate([0.75] * 30 + [0.25] * 10) == {"score": 0.625, "pair_sd": 0.2193, "elo": [88.7, 39.8, 141.4]}
    (tmp_path / "readings").mkdir()

    def clock(puct: float, *default: float) -> dict[str, Any]:
        for n, s in zip(reader.PACE, default, strict=True):
            (tmp_path / f"readings/pace{n}.json").write_text(json.dumps(
                {"verdict": "READ", "seconds_a_move": {"A": {"mean": puct, "moves": 40}, "B": {"mean": s, "moves": 40}}}))
        reader.clock(str(tmp_path))
        return json.loads(capsys.readouterr().out)

    for puct, nodes, slower in ((0.2, 6400, False),       # half-way in log time between 3,200 and 12,800
                                (0.04, 800, False),
                                (0.6, 18100, False),      # half-way between 12,800 and 25,600
                                (0.9, 25600, False),
                                (1.0, 25600, True)):
        got = clock(puct, 0.05, 0.1, 0.4, 0.9)
        assert (got["default_nodes"], got["puct_still_slower"], got["puct_s"], got["puct_nodes"]) == (nodes, slower, puct, 800)
