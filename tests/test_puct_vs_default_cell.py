"""Run PD (docs/experiments/2026-12-30-puct-vs-engine-default.md): its launcher, its reader's refusals and its rule.

The harness is the real one with its slots and the reader is the registered one; only the engines are scripted, as in PF's replay test.
They give DeepFin's replies, print the PUCT counts line and move by the position alone. The GPU gate, which would probe a card, is
replaced by its one line.
"""
from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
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
PAIRS, SLOTS = 6, 3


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
    assert len(hashes) == 5
    assert all(x in record for x in hashes)
    assert f"]({NAME}.md)" in (EXPERIMENTS / "README.md").read_text(encoding="utf-8")


class Rig:
    """The launcher, the reader and a clean worktree in a directory of their own. Changed: the harness and the engine (stand-ins), the
    pairs of the two counted cells, the node counts of the pace cells' stand-in clock (the engine sleeps by its nodes), and the hashes."""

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
        for name, part in (("nodes", lines[:PAIRS]), ("time", lines[PAIRS:2 * PAIRS]), ("smoke", lines[20:21]), ("pace", lines[21:22])):
            (books / f"book_{name}.txt").write_text("\n".join(part) + "\n")
        (root / "net.pt").write_text("net")
        engine = ("chess_anti_engine.uci", "stub.engine")
        text = _once((SOURCE / "pd_read.py.txt").read_text(encoding="utf-8"), engine, ("(NODES, NODES, 100, 60, 5400,", f"(NODES, NODES, {PAIRS}, 3, 600,"),
                     ('clock.get("default_nodes"), 100, 60, 5400,', f'clock.get("default_nodes"), {PAIRS}, 3, 600,'))
        (src / "pd_read.py.txt").write_text(text, encoding="utf-8")
        text = _once((SOURCE / "pd.sh.txt").read_text(encoding="utf-8"), engine, ("scripts/match_vs_uci.py", "scripts/stub.py"))
        for name, path in (("pd_read.py", src / "pd_read.py.txt"), *((f"book_{b}.txt", books / f"book_{b}.txt") for b in ("nodes", "time", "smoke", "pace"))):
            text, n = re.subn(rf"(?m)^[0-9a-f]{{64}}(?=  \$O/{re.escape(name)}$)", _sha(path), text)
            assert n == 1, name
        (src / "pd.sh.txt").write_text(text, encoding="utf-8")
        for args in (("init", "-q"), ("add", "-A"), ("-c", "user.name=x", "-c", "user.email=x@example.org", "commit", "-qm", "x")):
            subprocess.run(["git", "-C", str(tree), *args], check=True)
        pin = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        self.launcher = src / "pd.sh.txt"
        self.env = {"PATH": os.environ["PATH"], "HOME": str(root), "W": str(tree), "PIN": pin, "PY": sys.executable, "BOOKS": str(books), "TB": "/tb/a:/tb/b",
                    "NET": str(root / "net.pt"), "NET_SHA": _sha(root / "net.pt"), "O": str(self.run), "SLOTS": str(SLOTS), "DEVICE": "cuda",
                    "STUB_CALLS": str(root / "calls"), "STUB_PIDS": str(root / "pids")}

    def stage(self, name: str) -> int:
        done = subprocess.run(["bash", str(self.launcher)], env={**self.env, "STAGE": name}, capture_output=True, text=True, timeout=900, check=False)
        self.said = done.stdout + done.stderr
        return done.returncode

    def tool(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(self.run / "pd_read.py"), *args], capture_output=True, text=True, check=False)

    def read(self, name: str) -> dict[str, Any]:
        return json.loads((self.run / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> Rig:
    """Part 1, played once."""
    rig = Rig(tmp_path_factory.mktemp("rig"))
    assert rig.stage("1") == 2      # no setup yet
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("2") == 2      # no part 1 yet
    assert rig.stage("1") == 0, rig.said
    return rig


def test_part_1_then_part_2_at_the_time_that_was_measured(played: Rig) -> None:
    rig = played
    smoke, nodes = rig.read("readings/smoke.json"), rig.read("readings/nodes.json")
    assert (smoke["verdict"], smoke["pairs"], smoke["slots"]) == ("READ", SLOTS, SLOTS)
    assert "elo" not in smoke
    assert (nodes["verdict"], nodes["pairs"], nodes["nodes"], nodes["puct_forwards_a_move"]) == ("READ", PAIRS, {"A": 800, "B": 800}, 40)
    assert sum(nodes["wdl"]) == 2 * PAIRS
    first = rig.read("decision.json")
    if first["verdict"] != "CLEARLY AHEAD AT EQUAL NODES: PLAY PART 2":      # the scripted engines play at random
        assert first["verdict"] == "NOT CLEARLY AHEAD AT EQUAL NODES"
        assert rig.stage("2") == 2
        assert not list((rig.run / "cells").glob("pace*"))
        nodes.update(elo=[100.0, 20.0, 190.0])
        (rig.run / "readings/nodes.json").write_text(json.dumps(nodes))
    assert rig.stage("2") == 0, rig.said
    clock = rig.read("clock.json")
    assert list(clock["default_s"]) == ["800", "3200", "12800"]
    assert 3200 <= clock["default_nodes"] < 12800      # 40 ms of PUCT are 5,000 nodes of the default, here
    assert clock["default_nodes"] % 50 == 0
    assert rig.read("readings/pace3200.json")["compiled"] is True
    assert rig.read("readings/time.json")["nodes"] == {"A": 800, "B": clock["default_nodes"]}
    assert rig.read("decision.json")["verdict"] in ("AHEAD AT EQUAL TIME", "AHEAD AT EQUAL NODES, NOT AT EQUAL TIME")
    calls = len(Path(rig.env["STUB_CALLS"]).read_text().splitlines())
    assert calls == 6
    assert rig.stage("1") == rig.stage("2") == 0      # everything is read: nothing is played again
    assert len(Path(rig.env["STUB_CALLS"]).read_text().splitlines()) == calls


def _copy(played: Rig, root: Path) -> Path:
    """The played run in a folder of its own. Its cells read clean there."""
    run = root / "run"
    shutil.copytree(played.run, run)
    for name in ("smoke", "nodes"):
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


@pytest.mark.parametrize(("code", "left", "verdict"), [("3", PAIRS - 1, "READ"), ("3", 2, "UNREAD"), ("0", PAIRS - 1, "UNREAD")])
def test_a_cell_that_ended_at_its_wall_limit_is_read_from_its_floor_on(tmp_path: Path, played: Rig, code: str, left: int, verdict: str) -> None:
    run = _copy(played, tmp_path)
    d = run / "cells/nodes"
    (d / "match.rc").write_text(f"{code}\n")
    (d / "games.jsonl").write_text("".join((d / "games.jsonl").read_text().splitlines(keepends=True)[:1 + 2 * left]))
    games = re.split(r"(?m)^(?=\[Event )", (d / "match.pgn").read_text())[1:]
    assert len(games) == 2 * PAIRS
    (d / "match.pgn").write_text("".join(games[:2 * left]))
    got = json.loads(played.tool("cell", str(run), "nodes").stdout)
    assert (got["verdict"], got["pairs"]) == (verdict, left)
    assert got["invalid"] == ([] if verdict == "READ" else [f"{2 * left} of {2 * PAIRS} games"])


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
    ("games.jsonl", '"nodes_b":800', '"nodes_b":1600', "nodes, draw rule"),
    ("games.jsonl", " --no-compile", "", "engine commands"),
    ("games.jsonl", '"termination":"rules"', '"termination":"illegal_or_null"', "terminations"),
])
def test_the_reader_refuses(tmp_path: Path, played: Rig, name: str, old: str, new: str, why: str) -> None:
    run = _copy(played, tmp_path)
    file = run / "cells/nodes" / name
    assert old in file.read_text(encoding="utf-8")
    file.write_text(file.read_text(encoding="utf-8").replace(old, new, 1), encoding="utf-8")
    got = json.loads(played.tool("cell", str(run), "nodes").stdout)
    assert got["verdict"] == "UNREAD"
    assert any(why in x for x in got["invalid"]), got["invalid"]
    assert "elo" not in got


CAP = 12800      # here: the default's largest node count, and PUCT is slower still


@pytest.mark.parametrize(("nodes", "clock", "time", "word"), [
    (None, None, None, "UNREAD"),
    ("UNREAD", None, None, "UNREAD"),
    ([49.9, 5, 95], None, None, "NOT CLEARLY AHEAD AT EQUAL NODES"),
    ([60, 0, 120], None, None, "NOT CLEARLY AHEAD AT EQUAL NODES"),
    ([-80, -130, -30], None, [200, 150, 250], "NOT CLEARLY AHEAD AT EQUAL NODES"),
    ([50, 1, 99], None, None, "CLEARLY AHEAD AT EQUAL NODES: PLAY PART 2"),
    ([50, 1, 99], 800, None, "AHEAD AT EQUAL TIME"),
    ([50, 1, 99], 5000, None, "CLEARLY AHEAD AT EQUAL NODES: PLAY PART 2"),
    ([50, 1, 99], 5000, "UNREAD", "UNREAD"),
    ([50, 1, 99], 5000, [40, 0.1, 80], "AHEAD AT EQUAL TIME"),
    ([150, 90, 220], 5000, [30, -10, 70], "AHEAD AT EQUAL NODES, NOT AT EQUAL TIME"),
    ([150, 90, 220], CAP, [40, 0.1, 80], "AHEAD, BUT WITH MORE TIME THAN THE DEFAULT"),
    ([150, 90, 220], CAP, [30, -10, 70], "AHEAD AT EQUAL NODES, NOT AT EQUAL TIME"),
])
def test_the_rule(tmp_path: Path, reader: ModuleType, nodes: Any, clock: int | None, time: Any, word: str) -> None:
    (tmp_path / "readings").mkdir()
    (tmp_path / "run.json").write_text(json.dumps({"slots": 6, "device": "cuda", "net_sha256": "x"}))
    for name, x in (("nodes", nodes), ("time", time)):
        if x is not None:
            (tmp_path / f"readings/{name}.json").write_text(json.dumps({"verdict": "UNREAD"} if x == "UNREAD" else {"verdict": "READ", "elo": x}))
    if clock:
        (tmp_path / "clock.json").write_text(json.dumps({"default_nodes": clock, "puct_still_slower": clock == CAP}))
    assert reader.verdict(str(tmp_path))[0] == word


def test_an_option_that_nobody_asked_for_is_seen(tmp_path: Path, played: Rig) -> None:
    run = _copy(played, tmp_path)
    file = run / "cells/nodes/match.log"
    text, n = re.subn(rf"(?m)^(<UciProtocol .*?)({re.escape(B_THREADS)})", r"\1info string CScale set to 1.0'\n\1\2", file.read_text(encoding="utf-8"), count=1)
    assert n == 1
    file.write_text(text, encoding="utf-8")
    got = json.loads(played.tool("cell", str(run), "nodes").stdout)
    assert got["verdict"] == "UNREAD"
    assert len(got["invalid"]) == 1
    assert "(B) took ['CScale set to 1.0'" in got["invalid"][0]


@pytest.mark.parametrize("nodes", [800, 799])
def test_a_count_on_a_move_of_the_default_is_seen(tmp_path: Path, played: Rig, nodes: int) -> None:
    """A good count and a wrong one, on the default's answer to PUCT's first banked move."""
    run = _copy(played, tmp_path)
    file = run / "cells/nodes/info.jsonl"
    lines = file.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    assert row["string"].startswith("pucv search nodes=800 ")
    lines.append(json.dumps({**row, "ply": row["ply"] + 1, "string": row["string"].replace("nodes=800 ", f"nodes={nodes} ")}))
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    got = json.loads(played.tool("cell", str(run), "nodes").stdout)
    assert (got["verdict"], len(got["invalid"])) == ("UNREAD", 1)
    assert got["invalid"][0].startswith("1 moves whose PUCT count is missing, wrong or out of place, the first: ['game "
                                        f"{row['game']} ply {row['ply'] + 1} (seat B, ")


def test_the_score_takes_both_games_of_a_pair(tmp_path: Path, played: Rig) -> None:
    run = _copy(played, tmp_path)
    file = run / "cells/nodes/games.jsonl"
    head, *games = map(json.loads, file.read_text(encoding="utf-8").splitlines())
    for g in games:      # PUCT wins every game as White and loses every game as Black
        g["score_a"] = float(g["a_is_white"])
    file.write_text("".join(json.dumps(x) + "\n" for x in (head, *games)), encoding="utf-8")
    got = json.loads(played.tool("cell", str(run), "nodes").stdout)
    assert (got["verdict"], got["score"], got["pair_sd"], got["elo"][0], got["wdl"]) == ("READ", 0.5, 0.0, 0.0, [PAIRS, 0, PAIRS])


def test_part_2_is_open_by_part_1_alone(tmp_path: Path, reader: ModuleType) -> None:
    """An UNREAD cell of part 2 can be played again, and a finished part 2 says so."""
    (tmp_path / "readings").mkdir()
    (tmp_path / "run.json").write_text(json.dumps({"slots": 6}))
    (tmp_path / "clock.json").write_text(json.dumps({"default_nodes": 5000}))

    def bank(**cells: Any) -> None:
        for name, reading in cells.items():
            (tmp_path / f"readings/{name}.json").write_text(json.dumps(reading))

    read, unread = {"verdict": "READ", "elo": [90, 40, 150]}, {"verdict": "UNREAD"}
    bank(smoke=read, nodes=read, time=unread)
    assert (reader.following(str(tmp_path), "1"), reader.following(str(tmp_path), "2")) == ("done", "pace800")
    bank(pace800=read, pace3200=unread, pace12800=read)
    assert reader.following(str(tmp_path), "2") == "pace3200"
    bank(pace3200=read)
    assert reader.following(str(tmp_path), "2") == "time"
    bank(time=read)
    assert reader.following(str(tmp_path), "2") == "done"
    for shut in (unread, {"verdict": "READ", "elo": [90, -1, 190]}, {"verdict": "READ", "elo": [40, 10, 70]}):
        bank(nodes=shut)
        with pytest.raises(SystemExit, match="2"):
            reader.following(str(tmp_path), "2")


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

    assert clock(0.2, 0.05, 0.1, 0.4)["default_nodes"] == 6400      # half-way in log time between 3,200 and 12,800
    assert clock(0.04, 0.05, 0.1, 0.4)["default_nodes"] == 800
    assert clock(0.5, 0.05, 0.1, 0.4) | {"default_s": 0} == {"default_nodes": 12800, "puct_nodes": 800, "puct_s": 0.5, "default_s": 0, "puct_still_slower": True}
