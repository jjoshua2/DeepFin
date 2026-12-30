"""The registered scripts of run PF (our UCI PUCT against FB at equal nodes), and the search settings of both seats.

The launcher (``pf.sh.txt``) is run stage by stage with GPF's stub in place of the match harness and its engines
(``tests/test_gpf_fair_play_scripts.py``): it searches nothing, opens no device and has a neutral name, so a GPU gate that
reads command lines does not see a match. The tool (``pf_tool.py.txt``) writes the books, names the net and applies the
registered rule. Both seats' options are also driven through the real UCI command path on the CPU, with a counting
evaluator, so the target batch of 1 is observed at the evaluator it changes, not at the option that sets it.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import chess
import pytest

from tests.test_gpf_fair_play_scripts import STUB, _book, _gone, _sha

NAME = "2026-12-21-puct-vs-fb-equal-nodes"
EXPERIMENTS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
SOURCE = EXPERIMENTS / "source" / NAME
LAUNCHER = SOURCE / "pf.sh.txt"
TOOL = SOURCE / "pf_tool.py.txt"
GPF_NAME = "2026-12-18-uci-gumbel-vs-puct-play"
READER = EXPERIMENTS / "source" / GPF_NAME / "gpf_read.py.txt"
GPF_READER_SHA = "6e514633ebc7bc4c71c115929c246fea6a72ad70130fbf0d39170310ec6835b2"   # GPF's registered reader

STRONG = [1, 1, 0, 1]   # pair scores 1 and 0.5: PUCT far ahead, with spread
EVEN = [1, 0, 0, 1]     # every pair 0.5
# GPF's reader, slowed: it waits for the test before it reads, so that a stop can be sent while a played cell is read
SLOW_READER = r'''
import os, runpy, sys, time
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "reads.log"), "a") as f:
    f.write(sys.argv[1] + "\n")
open(os.path.join(here, "reading.started"), "w").close()
deadline = time.monotonic() + 60
while not os.path.exists(os.path.join(here, "reading.go")) and time.monotonic() < deadline:
    time.sleep(0.05)
sys.argv[0] = os.path.join(here, "gpf_read_real.py")
runpy.run_path(sys.argv[0], run_name="__main__")
'''
# GPF's reader, cut once: on P_100's first read it sends the launcher a stop and ends bank's subshell before anything is
# read, the state a stop leaves when it lands between the subshell's fork and its own ignore. Later reads run unchanged.
CUT_READER = r'''
import os, runpy, signal, sys
here = os.path.dirname(os.path.abspath(__file__))
once = os.path.join(here, "cut.done")
if "/cells/" in sys.argv[1] and not os.path.exists(once):
    open(once, "w").close()
    shell = os.getppid()
    with open(f"/proc/{shell}/stat") as f:
        launcher = int(f.read().rsplit(") ", 1)[1].split()[1])
    with open(f"/proc/{launcher}/cmdline", "rb") as f:
        assert b"pf.sh.txt" in f.read()
    assert shell > 1 and launcher > 1 and shell != launcher
    os.kill(launcher, signal.SIGTERM)
    os.kill(shell, signal.SIGKILL)
    sys.exit(0)
sys.argv[0] = os.path.join(here, "gpf_read_real.py")
runpy.run_path(sys.argv[0], run_name="__main__")
'''


def _seat(name: str) -> str:
    """A seat's option string as the launcher registers it."""
    found = re.findall(rf'(?m)^{name}="([^"]+)"', LAUNCHER.read_text(encoding="utf-8"))
    assert len(found) == 1, name
    return found[0]


def _cells() -> list[str]:
    """The launcher's CELLS entries: name, nodes, book, pairs, floor, wall limit in seconds."""
    found = re.findall(r"(?m)^CELLS=\((.*)\)$", LAUNCHER.read_text(encoding="utf-8"))
    assert len(found) == 1
    return re.findall(r'"([^"]+)"', found[0])


def _end_fen(line: str) -> str:
    """The position a book line's opening leads to, as the harness banks it (``opening_fen``)."""
    fen, _, moves = line.partition(" | ")
    board = chess.Board(fen)
    for move in moves.split():
        board.push_uci(move)
    return board.fen()


def _digest(line: str) -> str:
    return hashlib.sha256(line.encode()).hexdigest()


def _game(line: str) -> dict[str, Any]:
    fen, _, moves = line.partition(" | ")
    return {"kind": "game", "opening_root_fen": fen, "opening_uci": moves.split()}


class Rig:
    """The launcher and its tool in a directory of their own, the stub harness in a clean worktree. Replaced: the harness,
    the engine module, the number of gate refusals it takes and the pause between them, and the hashes of the openings,
    the two nets and the three books (the rig's own). The reader's and the tool's hashes stay as registered."""

    def __init__(self, root: Path) -> None:
        self.root, self.out, self.said = root, root / "run", ""
        self.plan_file, self.calls_file, self.pids_file = root / "plan.json", root / "calls", root / "pids"
        tree, books, self.nets, src = root / "w", root / "books", root / "nets", root / "src"
        (tree / "scripts").mkdir(parents=True)
        (tree / "scripts" / "stub.py").write_text(STUB)
        reader = tree / "docs" / "experiments" / "source" / GPF_NAME / READER.name
        reader.parent.mkdir(parents=True)
        reader.write_bytes(READER.read_bytes())
        books.mkdir()
        self.rows = _book()
        (books / "eval.jsonl").write_text("".join(json.dumps({"line": row}) + "\n" for row in self.rows))
        # Four finished runs that played most of the book, as the real ones did: left unplayed are the lines of rows 3 and
        # 7 mod 8 after the first 200 of each by digest (the held book is 400 of these 600) and 200 rows 0 mod 8. So the
        # pool is small and the held lines would sort into the books if they were not taken out.
        late = set()
        for r in (3, 7):
            late |= set(sorted((x for i, x in enumerate(self.rows) if i % 8 == r), key=_digest)[200:])
        self.used = [x for i, x in enumerate(self.rows) if x not in late and not (i % 8 == 0 and i < 1600)]
        self.runs = {}
        for k, name in enumerate(("GP1", "GPF", "SB_O", "SB2_O")):
            run = root / name / "cells" / "x"
            run.mkdir(parents=True)
            games = [{"kind": "header"}] + [_game(x) for x in self.used[k::4]]
            (run / "games.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
            self.runs[name] = str(root / name)
        self.nets.mkdir()
        for line in "FM":
            (self.nets / f"vo_{line}447_model_avg.pt").write_text(f"net {line}")
        self.decision = root / "decision.json"
        self.vo("F")
        registered = {"$OPEN/eval.jsonl": _sha(books / "eval.jsonl"),
                      **{f"$NETS/vo_{x}447_model_avg.pt": _sha(self.nets / f"vo_{x}447_model_avg.pt") for x in "FM"},
                      **{f"$O/book_{name}.txt": hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
                         for name, lines in self.expected_books().items()}}
        text = LAUNCHER.read_text(encoding="utf-8")
        for old, new in (("scripts/match_vs_uci.py", "scripts/stub.py"), ("chess_anti_engine.uci", "stub.engine"),
                         ("seq 1 30", "seq 1 2"), ("sleep 20", "sleep 0")):
            assert text.count(old) == 1
            text = text.replace(old, new)
        for path, digest in registered.items():
            text, n = re.subn(rf"(?m)^[0-9a-f]{{64}}(?=  {re.escape(path)}$)", digest, text)
            assert n == 1, path
        src.mkdir()
        self.launcher = src / LAUNCHER.name
        self.launcher.write_text(text, encoding="utf-8")
        (src / TOOL.name).write_bytes(TOOL.read_bytes())
        for args in (("init", "-q"), ("add", "-A"),
                     ("-c", "user.name=x", "-c", "user.email=x@example.org", "commit", "-qm", "x")):
            self._git(tree, *args)
        self.env = {
            "PATH": os.environ["PATH"], "HOME": str(root), "PYTHONDONTWRITEBYTECODE": "1", "W": str(tree),
            "PIN": self._git(tree, "rev-parse", "HEAD"), "PY": sys.executable, "OPEN": str(books), "TB": "/tb/a:/tb/b",
            "O": str(self.out), "NETS": str(self.nets), "VO_DECISION": str(self.decision), "SLOTS": "1", **self.runs,
            "STUB_PLAN": str(self.plan_file), "STUB_CALLS": str(self.calls_file), "STUB_PIDS": str(self.pids_file),
        }
        self.plan()

    def expected_books(self) -> dict[str, list[str]]:
        """The books by the record's rule, computed here and not by the tool."""
        held: list[str] = []
        for r in (3, 7):
            held += sorted((x for i, x in enumerate(self.rows) if i % 8 == r), key=_digest)[200:]
        held = sorted(held, key=_digest)[:400]
        pool = sorted((x for x in self.rows if x not in set(self.used) and x not in set(held)), key=_digest)
        assert len(pool) == 400
        return {"100": pool[:200], "256": pool[200:300], "smoke": pool[300:302]}

    def vo(self, line: str | None, search: str = "fixed") -> None:
        self.decision.write_text(json.dumps({"search": {"name": search}, "next_main_line": line, "basis": "point estimate"}))

    @staticmethod
    def _git(tree: Path, *args: str) -> str:
        return subprocess.run(["git", "-C", str(tree), *args], check=True, capture_output=True, text=True).stdout.strip()

    def plan(self, **cells: dict[str, Any]) -> None:
        """What the stub plays, by cell: ``P_100``, ``P_256``, ``S100``, ``S256``."""
        self.plan_file.write_text(json.dumps({("smoke/" if name.startswith("S") else "cells/") + name: c
                                              for name, c in cells.items()}))

    def launch(self, stage: str) -> subprocess.Popen[bytes]:
        """Start the launcher in a session of its own, so that its process group is the record's stop target."""
        self.calls_file.write_text("")
        return subprocess.Popen(["bash", str(self.launcher)], env={**self.env, "STAGE": stage}, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)

    def start(self, stage: str) -> subprocess.Popen[bytes]:
        """Launch, and wait until the harness that plays on and its child are up."""
        process = self.launch(stage)
        deadline = time.monotonic() + 120
        while not self.pids():
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)
        return process

    def pids(self) -> list[int]:
        """The last harness that played on, and its child."""
        text = self.pids_file.read_text() if self.pids_file.exists() else ""
        return [int(pid) for pid in text.split()] if text.endswith("\n") else []

    def openings(self, cell: str) -> list[str]:
        """The opening position of every game a cell played, in order."""
        rows = [json.loads(x) for x in (self.out / cell / "games.jsonl").read_text().splitlines()]
        return [r["opening_fen"] for r in rows if "opening_fen" in r]

    def stage(self, name: str) -> int:
        self.calls_file.write_text("")
        done = subprocess.run(["bash", str(self.launcher)], env={**self.env, "STAGE": name}, capture_output=True,
                              text=True, timeout=600, check=False)
        self.said = done.stdout + done.stderr
        return done.returncode

    def played(self) -> list[str]:
        return self.calls_file.read_text().splitlines()

    def read(self, name: str) -> dict[str, Any]:
        return json.loads((self.out / name).read_text())


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


def test_the_record_and_the_launcher_name_the_files_as_they_are() -> None:
    record = (EXPERIMENTS / f"{NAME}.md").read_text(encoding="utf-8")
    assert _sha(LAUNCHER) in record
    assert _sha(TOOL) in record
    assert _sha(READER) == GPF_READER_SHA
    text = LAUNCHER.read_text(encoding="utf-8")
    assert f"{_sha(TOOL)}  $O/pf_tool.py\n" in text
    assert f"{GPF_READER_SHA}  $O/gpf_read.py\n" in text
    assert f"]({NAME}.md)" in (EXPERIMENTS / "README.md").read_text(encoding="utf-8")


def test_the_seats_are_gpf_s_puct_and_sb_s_fb() -> None:
    """PUCT is GPF's fair seat; FB is SB stage 4's Gumbel seat (F) with the target batch of 1 and nothing else."""
    assert _seat("PUCT") == "UseVL=true,VLGather=32,VLStopAtPending=true,PUCVPendingMode=virtual-mean,VLossWeight=1,Threads=2"
    fb = _seat("FB").split(",")
    f = ["Topk=16", "CScale=1.0", "CScaleRoot=-1", "CVisitRoot=-1", "QVisitExpRoot=99", "VLossWeight=1",
         "RepetitionDraw=in_tree_twofold", "QSpreadFloor=2.0", "Threads=3"]
    assert [x for x in fb if x != "MinibatchSize=1"] == f
    assert fb[-1] == "Threads=3"
    assert "MinibatchSize=1" in fb


def test_a_run_plays_two_smokes_then_both_cells_and_decides(rig: Rig) -> None:
    rig.plan(P_100={"scores": STRONG, "seconds": 0.01}, P_256={"scores": STRONG, "seconds": 0.01})
    assert rig.stage("smoke") == 2   # no setup yet
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("run") == 2     # no smoke yet
    assert rig.played() == []
    assert rig.stage("smoke") == 0, rig.said
    assert rig.played() == ["smoke/S100 nodes=100 games=2 weight=1", "smoke/S256 nodes=256 games=2 weight=1"]
    pace = rig.read("smoke/pace.json")
    assert (pace["P_100"]["cell_nodes"], pace["P_256"]["cell_nodes"]) == (100, 256)
    assert (pace["P_100"]["wall_limit_hours"], pace["P_256"]["wall_limit_hours"]) == (8.0, 8.0)
    assert rig.stage("run") == 0, rig.said
    assert rig.played() == ["cells/P_100 nodes=100 games=400 weight=1", "cells/P_256 nodes=256 games=200 weight=1"]
    # each cell played its own book from its first line, each opening once with each colour
    book = {name: (rig.out / f"book_{name}.txt").read_text().splitlines() for name in ("100", "256", "smoke")}
    for cell, lines in (("smoke/S100", book["smoke"][:1]), ("smoke/S256", book["smoke"][1:2]),
                        ("cells/P_100", book["100"][:200]), ("cells/P_256", book["256"][:100])):
        assert rig.openings(cell) == [_end_fen(x) for x in lines for _ in (0, 1)], cell
    assert len(set(rig.openings("cells/P_100")) | set(rig.openings("cells/P_256"))) == 300
    head = json.loads((rig.out / "cells" / "P_256" / "games.jsonl").read_text().splitlines()[0])["settings"]
    assert head["options_b"]["MinibatchSize"] == "1"
    assert head["options_b"]["QSpreadFloor"] == "2.0"
    assert list(head["options_b"])[-2:] == ["SyzygyPath", "Threads"]
    decision = rig.read("decision.json")
    assert decision["word"] == "PUCT CLEARLY AHEAD", decision
    assert decision["p_256"] == "played"
    assert "== P_256: skipped" not in rig.said
    assert (decision["net"]["line"], decision["net"]["sha256"]) == ("F", _sha(rig.nets / "vo_F447_model_avg.pt"))
    assert set(decision["time_per_move"]) == {"P_100", "P_256"}
    # the openings: the smokes and the cells use the three books, which share no line
    books = {name: (rig.out / f"book_{name}.txt").read_text().splitlines() for name in ("100", "256", "smoke")}
    assert books == rig.expected_books()
    assert rig.stage("run") == 0   # started again: both cells are read, nothing is played
    assert rig.played() == []


def test_a_p_100_that_rules_out_clearly_ahead_skips_p_256_by_the_futility_rule(rig: Rig) -> None:
    """P_100 even: a valid reading whose lower bound is not above 0. P_256 is not played, the verdict is NOT CLEARLY AHEAD at
    once and says P_256 was skipped, and the run exits 0 (not UNREAD), also when started again."""
    rig.plan(P_100={"scores": EVEN, "seconds": 0.01}, P_256={"scores": STRONG, "seconds": 0.01})
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 0, rig.said
    assert rig.stage("run") == 0, rig.said
    assert rig.played() == ["cells/P_100 nodes=100 games=400 weight=1"]
    assert "== P_256: skipped by the futility rule" in rig.said
    assert not (rig.out / "cells" / "P_256").exists()
    assert not (rig.out / "readings" / "P_256.json").exists()
    r100 = rig.read("readings/P_100.json")
    assert r100["verdict"] != "UNREAD", r100
    assert not r100["invalid"]
    assert r100["elo_a_minus_b"][1] <= 0
    decision = rig.read("decision.json")
    assert decision["word"] == "NOT CLEARLY AHEAD", decision
    assert decision["p_256"] == "skipped by the futility rule"
    assert "P_256 was skipped by the futility rule" in decision["action"]
    assert rig.stage("run") == 0, rig.said   # started again: nothing is played, the same verdict
    assert rig.played() == []
    assert rig.read("decision.json") == decision


@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT", "SIGHUP"])
def test_a_stopped_launcher_leaves_no_process_and_a_cell_without_a_reading(rig: Rig, name: str) -> None:
    """GPF's stop test, on this launcher. The cut P_100 holds 150 complete pairs, enough for a reading had a wall limit
    ended it; cut by a stop it has none, and the launcher refuses to start the stage again until it is moved aside."""
    rig.plan(P_100={"scores": STRONG, "pairs": 150})
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 0, rig.said
    launcher = rig.start("run")
    try:
        pids = rig.pids()
        assert rig.stage("run") == 2
        assert "another launcher" in rig.said
        assert rig.played() == []
        launcher.send_signal(getattr(signal, name))
        assert launcher.wait(60) == 143
    finally:
        if launcher.poll() is None:
            assert launcher.pid > 1
            os.killpg(launcher.pid, signal.SIGKILL)
            launcher.wait()
    assert len(pids) == 2
    assert all(map(_gone, pids))
    cut = rig.out / "cells" / "P_100"
    assert not (cut / "read.json").exists()
    assert not (rig.out / "readings" / "P_100.json").exists()
    code, reading = _read_cell(cut, 100, 200, 100)
    assert (code, reading["verdict"]) == (1, "UNREAD")
    assert reading["invalid"][0] == "exit code 143"
    (cut / "match.rc").write_text("124\n")   # the control: the same files under a wall limit read
    assert _read_cell(cut, 100, 200, 100)[0] == 0
    rig.plan(P_100={"scores": STRONG})   # were it replayed, the cell would end at once rather than play on
    assert rig.stage("run") == 2
    assert "exists without a reading" in rig.said
    assert rig.played() == []


def test_a_stop_while_a_played_cell_is_read_is_held_until_its_reading_is_banked(rig: Rig) -> None:
    """The record's stop (TERM to the launcher's process group) arrives while P_100's reading is being written: the
    reading is banked first, then the launcher stops with 143, and a restart goes on with P_256."""
    rig.plan(P_100={"scores": STRONG, "seconds": 0.01}, P_256={"scores": STRONG, "seconds": 0.01})
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 0, rig.said
    reader = rig.out / "gpf_read.py"   # its hash was checked at setup; the slowed copy runs it unchanged
    (rig.out / "gpf_read_real.py").write_bytes(reader.read_bytes())
    reader.write_text(SLOW_READER)
    launcher = rig.launch("run")
    try:
        deadline = time.monotonic() + 120
        while not (rig.out / "reading.started").exists():
            assert launcher.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert launcher.pid > 1
        os.killpg(launcher.pid, signal.SIGTERM)
        time.sleep(0.5)
        assert launcher.poll() is None   # held: neither the launcher nor the reader has ended
        (rig.out / "reading.go").touch()
        assert launcher.wait(60) == 143
    finally:
        if launcher.poll() is None:
            os.killpg(launcher.pid, signal.SIGKILL)
            launcher.wait()
    assert rig.played() == ["cells/P_100 nodes=100 games=400 weight=1"]
    assert rig.read("readings/P_100.json")["verdict"] == "PUCT STRONGER"
    assert rig.read("readings/P_100.json") == rig.read("cells/P_100/read.json")
    assert sorted(x.name for x in (rig.out / "readings").iterdir()) == ["P_100.json"]
    assert (rig.out / "reads.log").read_text().split() == [str(rig.out / "cells" / "P_100")]   # read once, not cut and redone
    assert rig.stage("run") == 0, rig.said
    assert rig.played() == ["cells/P_256 nodes=256 games=200 weight=1"]
    assert rig.read("decision.json")["word"] == "PUCT CLEARLY AHEAD"


def _until(path: Path, launcher: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 120
    while not path.exists():
        assert launcher.poll() is None
        assert time.monotonic() < deadline
        time.sleep(0.05)


def _end(launcher: subprocess.Popen[bytes]) -> None:
    """Ends a launcher this test started, if a failed assertion left it running."""
    if launcher.poll() is None:
        assert launcher.pid > 1
        os.killpg(launcher.pid, signal.SIGKILL)
        launcher.wait()


def _end_harness(launcher: subprocess.Popen[bytes], pids: list[int]) -> None:
    """Ends a harness that a launcher this test started left running. Its group is signalled only while one of the pids the
    stub wrote is still in that launcher's session, so never by a stale number."""
    for pid in pids:
        with contextlib.suppress(ProcessLookupError):   # it has ended, by itself or with the group just killed
            group = os.getpgid(pid)
            if os.getsid(pid) == launcher.pid:
                assert group > 1
                os.killpg(group, signal.SIGKILL)


def test_a_stop_while_the_reading_is_moved_into_place_is_held_until_it_is_banked(rig: Rig) -> None:
    """The record's stop (TERM to the launcher's process group) arrives while P_100's reading is renamed into readings/:
    the rename is in the shielded subshell, so it completes, and only then does the launcher stop with 143."""
    rig.plan(P_100={"scores": STRONG, "seconds": 0.01}, P_256={"scores": STRONG, "seconds": 0.01})
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 0, rig.said
    real, slow = shutil.which("mv"), rig.root / "bin" / "mv"
    assert real
    slow.parent.mkdir()
    slow.write_text(f'''#!/bin/bash
case "$*" in
  *readings/P_100.json*) : > {rig.root}/mv.started
    for i in $(seq 1 1200); do [ -e {rig.root}/mv.go ] && break; sleep 0.05; done ;;
esac
exec {real} "$@"
''')
    slow.chmod(0o755)
    rig.env["PATH"] = f"{slow.parent}:{rig.env['PATH']}"
    launcher = rig.launch("run")
    try:
        _until(rig.root / "mv.started", launcher)
        assert launcher.pid > 1
        os.killpg(launcher.pid, signal.SIGTERM)
        time.sleep(0.5)
        assert launcher.poll() is None   # held: the rename and the launcher are both still there
        (rig.root / "mv.go").touch()
        assert launcher.wait(60) == 143
    finally:
        _end(launcher)
    assert rig.played() == ["cells/P_100 nodes=100 games=400 weight=1"]
    assert rig.read("readings/P_100.json")["verdict"] == "PUCT STRONGER"
    assert sorted(x.name for x in (rig.out / "readings").iterdir()) == ["P_100.json"]
    assert rig.stage("run") == 0, rig.said
    assert rig.played() == ["cells/P_256 nodes=256 games=200 weight=1"]


def test_a_reading_cut_before_it_began_is_read_again_and_the_held_stop_then_acts(rig: Rig) -> None:
    """A stop arrives and bank's subshell ends before it has read anything (as a stop between its fork and its own ignore
    would end it): the launcher reads the cell again, banks the reading, and only then stops with 143."""
    rig.plan(P_100={"scores": STRONG, "seconds": 0.01}, P_256={"scores": STRONG, "seconds": 0.01})
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 0, rig.said
    reader = rig.out / "gpf_read.py"   # its hash was checked at setup; the cut copy runs it unchanged after the first read
    (rig.out / "gpf_read_real.py").write_bytes(reader.read_bytes())
    reader.write_text(CUT_READER)
    launcher = rig.launch("run")
    try:
        assert launcher.wait(120) == 143
    finally:
        _end(launcher)
    assert (rig.out / "cut.done").exists()
    assert rig.played() == ["cells/P_100 nodes=100 games=400 weight=1"]
    assert rig.read("readings/P_100.json")["verdict"] == "PUCT STRONGER"
    assert rig.read("cells/P_100/read.json") == rig.read("readings/P_100.json")
    assert rig.stage("run") == 0, rig.said
    assert rig.played() == ["cells/P_256 nodes=256 games=200 weight=1"]


def test_a_stop_during_the_second_cell_cuts_it_after_the_first_was_banked(rig: Rig) -> None:
    """The hold ends with P_100's banked reading: the record's stop (TERM to the launcher's process group) during P_256, played
    by the same launcher, ends the harness at once and leaves P_256 without a reading. Were the hold still set, P_256 would be
    banked as UNREAD and the harness left running."""
    rig.plan(P_100={"scores": STRONG, "seconds": 0.01}, P_256={"scores": STRONG, "pairs": 50})
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 0, rig.said
    launcher = rig.start("run")   # returns once P_256's harness plays on
    pids = rig.pids()
    try:
        assert rig.played() == ["cells/P_100 nodes=100 games=400 weight=1", "cells/P_256 nodes=256 games=200 weight=1"]
        assert rig.read("readings/P_100.json")["verdict"] == "PUCT STRONGER"
        assert launcher.pid > 1
        os.killpg(launcher.pid, signal.SIGTERM)
        assert launcher.wait(60) == 143
        assert len(pids) == 2
        assert all(map(_gone, pids))
    finally:
        _end(launcher)
        _end_harness(launcher, pids)
    assert sorted(x.name for x in (rig.out / "readings").iterdir()) == ["P_100.json"]
    assert not (rig.out / "cells" / "P_256" / "read.json").exists()
    rig.plan(P_256={"scores": STRONG, "seconds": 0.01})   # were it replayed, the cell would end at once rather than play on
    assert rig.stage("run") == 2
    assert "P_256 exists without a reading" in rig.said
    assert rig.played() == []


def test_the_machine_check_runs_before_every_cell_and_a_refusal_ends_the_stage_with_8(rig: Rig) -> None:
    """PF_GUARD (the bank's check of HOLD, CPU-QUIET, VO and the speed qualification) is run with the cell's name before
    anything of it is played; a refusal plays nothing and exits 8, so the stage may be started again."""
    log, block, guard = rig.root / "guard.log", rig.root / "guard.block", rig.root / "guard"
    guard.write_text(f'#!/bin/bash\necho "$1" >> {log}\n[ ! -e {block} ] || [ "$(cat {block})" != "$1" ]\n')
    guard.chmod(0o755)
    rig.env["PF_GUARD"] = str(guard)
    rig.plan(P_100={"scores": STRONG, "seconds": 0.01}, P_256={"scores": STRONG, "seconds": 0.01})
    assert rig.stage("setup") == 0, rig.said
    assert not log.exists()
    block.write_text("S256")
    assert rig.stage("smoke") == 8
    assert rig.played() == ["smoke/S100 nodes=100 games=2 weight=1"]
    assert "refused before S256" in rig.said
    block.write_text("P_256")
    assert rig.stage("smoke") == 0, rig.said
    assert rig.played() == ["smoke/S256 nodes=256 games=2 weight=1"]
    assert rig.stage("run") == 8
    assert rig.played() == ["cells/P_100 nodes=100 games=400 weight=1"]
    assert "refused before P_256" in rig.said
    assert rig.stage("run") == 8
    assert rig.played() == []
    block.unlink()
    assert rig.stage("run") == 0, rig.said
    assert rig.played() == ["cells/P_256 nodes=256 games=200 weight=1"]
    assert log.read_text().split() == ["S100", "S256", "S256", "P_100", "P_256", "P_256", "P_256"]


def test_setup_takes_the_net_of_vo_s_next_main_line_and_refuses_without_one(rig: Rig) -> None:
    for line, search in ((None, "fixed"), ("F", "stock")):
        rig.vo(line, search)
        assert rig.stage("setup") == 2
        assert "no next main line" in rig.said
        assert not rig.out.exists()
    rig.vo("M")
    assert rig.stage("setup") == 0, rig.said
    assert (rig.out / "net.pt").read_text() == "net M"
    assert rig.read("net.json")["line"] == "M"
    assert rig.stage("setup") == 2   # the directory exists now
    assert "setup needs a new directory" in rig.said


def test_setup_refuses_a_book_that_a_game_was_played_from(rig: Rig) -> None:
    first = rig.expected_books()["256"][0]
    with open(Path(rig.runs["SB2_O"]) / "cells" / "x" / "games.jsonl", "a") as f:
        f.write(json.dumps(_game(first)) + "\n")
    assert rig.stage("setup") == 2
    assert "does not match its registered sha256" in rig.said


def test_an_unread_first_cell_stops_the_run_and_a_restart_does_not_go_on(rig: Rig) -> None:
    rig.plan(P_100={"scores": STRONG, "exit": 1})
    assert rig.stage("setup") == 0
    assert rig.stage("smoke") == 0
    assert rig.stage("run") == 1
    assert rig.played() == ["cells/P_100 nodes=100 games=400 weight=1"]
    assert rig.read("readings/P_100.json")["verdict"] == "UNREAD"
    assert rig.read("decision.json")["word"] == "UNREAD"
    assert rig.stage("run") == 1
    assert rig.played() == []


def test_a_gate_refusal_is_tried_again_and_then_ends_the_stage_with_8(rig: Rig) -> None:
    assert rig.stage("setup") == 0
    rig.plan(S100={"refuse": 1})
    assert rig.stage("smoke") == 0, rig.said
    assert rig.played() == ["smoke/S100 nodes=100 games=2 weight=1", "smoke/S256 nodes=256 games=2 weight=1"]
    assert len(list((rig.out / "refused").iterdir())) == 1
    rig.plan(P_100={"refuse": 9})
    assert rig.stage("run") == 8
    assert rig.played() == []


# --- the rule alone ------------------------------------------------------------------------------------


def _read_cell(cell: Path, nodes: int, pairs: int, floor: int) -> tuple[int, dict[str, Any]]:
    done = subprocess.run([sys.executable, str(READER), str(cell), str(nodes), str(pairs), str(floor), "pucv", _seat("PUCT"),
                           "gumbel", _seat("FB")], capture_output=True, text=True, check=False)
    return done.returncode, json.loads(done.stdout)


def _reading(path: Path, at: int, elo: tuple[float, float, float], **over: Any) -> Path:
    r = {"verdict": "PUCT STRONGER", "invalid": [], "a": "puct", "b": "gumbel", "nodes": at,
         "elo_a_minus_b": list(elo), "options_a": _seat("PUCT"), "options_b": _seat("FB"), "pairs": 100,
         "seconds_per_full_move": {"a": {"path": "pucv", "mean": 0.6, "median": 0.5},
                                   "b": {"path": "gumbel", "mean": 0.4, "median": 0.3}}, **over}
    path.write_text(json.dumps(r))
    return path


def _decide(tmp_path: Path, p100: Path, p256: Path) -> tuple[int, dict[str, Any]]:
    net = tmp_path / "net.json"
    net.write_text(json.dumps({"line": "F"}))
    done = subprocess.run([sys.executable, str(TOOL), "decide", str(p100), str(p256), str(net), _seat("PUCT"), _seat("FB"),
                           str(tmp_path / "repeat.json"), str(tmp_path / "repeat.note")],
                          capture_output=True, text=True, check=False)
    return done.returncode, json.loads(done.stdout)


@pytest.mark.parametrize(("e100", "e256", "word"), [
    ((60, 20, 100), (45, 5, 85), "PUCT CLEARLY AHEAD"),     # both lower bounds above 0, both points at least +40
    ((40, 1, 80), (40, 0.5, 80), "PUCT CLEARLY AHEAD"),     # at the edges
    ((39.9, 1, 80), (90, 50, 130), "NOT CLEARLY AHEAD"),    # a point below +40
    ((90, 50, 130), (60, -1, 120), "NOT CLEARLY AHEAD"),    # a lower bound below 0: 256 alone is not outside its bars
    ((90, 50, 130), (60, 0, 120), "NOT CLEARLY AHEAD"),     # a lower bound at 0
    ((-60, -100, -20), (-45, -85, -5), "NOT CLEARLY AHEAD"),
])
def test_the_rule_needs_both_lower_bounds_above_0_and_both_points_at_40(
        tmp_path: Path, e100: tuple[float, float, float], e256: tuple[float, float, float], word: str) -> None:
    code, out = _decide(tmp_path, _reading(tmp_path / "a.json", 100, e100), _reading(tmp_path / "b.json", 256, e256))
    assert (code, out["word"], out["p_256"]) == (0, word, "played")
    assert out["time_per_move"]["P_100"]["puct_over_fb_mean"] == 1.5
    assert ("below the design note's +80" in out["action"]) == (word == "PUCT CLEARLY AHEAD" and min(e100[0], e256[0]) < 80)


@pytest.mark.parametrize(("repeat", "comparison", "different", "says"), [
    (None, "NOT COMPARED", None, "were not compared with the stopped run's: P_100 was not played in several slots."),
    ({"verdict": "NOT COMPARED", "why": "the files are missing"}, "NOT COMPARED", None,
     "were not compared with the stopped run's: the files are missing."),
    ({"verdict": "SAME", "games": 50, "first_differences": {}}, "SAME", 0,
     "0 of the stopped run's 50 games were played differently in P_100."),
    ({"verdict": "DIFFERENT", "games": 50, "first_differences": {"5": {"ply": 12}, "6": {"ply": 8}}}, "DIFFERENT", 2,
     "2 of the stopped run's 50 games were played differently in P_100. First different ply: game 5: 12, game 6: 8. So the "),
    ({"verdict": "DIFFERENT", "games": 50, "first_differences": {"5": {"ply": 12}}, "games_absent": [49, 50],
      "why": "2 of the 50 games are not in both cells"}, "DIFFERENT", 1, "had been seen. 2 of the 50 games are not in both cells."),
])
@pytest.mark.parametrize(("e100", "e256"), [((60, 20, 100), (45, 5, 85)), ((30, 5, 55), None), ((60, 20, 100), None)])
def test_the_decision_says_how_many_games_differ_and_its_word_does_not_move(
    tmp_path: Path, e100: tuple[float, float, float], e256: tuple[float, float, float] | None, repeat: dict[str, Any] | None,
    comparison: str, different: int | None, says: str,
) -> None:
    p100 = _reading(tmp_path / "a.json", 100, e100)
    p256 = tmp_path / "b.json" if e256 is None else _reading(tmp_path / "b.json", 256, e256)
    code, without = _decide(tmp_path, p100, p256)
    if repeat is not None:
        (tmp_path / "repeat.json").write_text(json.dumps(repeat))
        (tmp_path / "repeat.note").write_text("abc1234\n")
    now, out = _decide(tmp_path, p100, p256)
    said = out.pop("stopped_run_s_games")
    assert (said["comparison"], said["games_different"]) == (comparison, different)
    assert says in said["says"]
    assert said.get("p_256_played_after_the_note_in") == (None if repeat is None else "abc1234")
    del without["stopped_run_s_games"]
    assert (now, out) == (code, without)


@pytest.mark.parametrize("over", [
    {"verdict": "UNREAD"}, {"invalid": ["exit code 1"]}, {"nodes": 256}, {"b": "fb"},
    {"options_b": "Topk=16,CScale=1.0,CScaleRoot=-1,CVisitRoot=-1,QVisitExpRoot=99,VLossWeight=1,"
                  "RepetitionDraw=in_tree_twofold,QSpreadFloor=2.0,Threads=3"},   # F's seat, not FB's
])
def test_a_cell_that_is_not_a_valid_reading_of_these_seats_is_unread(tmp_path: Path, over: dict[str, Any]) -> None:
    good = _reading(tmp_path / "b.json", 256, (90, 50, 130))
    code, out = _decide(tmp_path, _reading(tmp_path / "a.json", 100, (90, 50, 130), **over), good)
    assert (code, out["word"]) == (1, "UNREAD")
    code, out = _decide(tmp_path, tmp_path / "missing.json", good)
    assert (code, out["word"]) == (1, "UNREAD")
    code, out = _decide(tmp_path, _reading(tmp_path / "a.json", 100, (90, 50, 130), **over), tmp_path / "none.json")
    assert (code, out["word"]) == (1, "UNREAD")   # an invalid P_100 is UNREAD, never a futility skip


def _go256(p100: Path) -> int:
    return subprocess.run([sys.executable, str(TOOL), "go256", str(p100), _seat("PUCT"), _seat("FB")], capture_output=True,
                          text=True, check=False).returncode


@pytest.mark.parametrize(("e100", "code"), [
    ((60, 20, 100), 0), ((40, 0.5, 80), 0),          # P_100 still allows PUCT CLEARLY AHEAD: play P_256
    ((39.9, 1, 80), 3), ((90, 0, 130), 3), ((90, -1, 130), 3), ((0, -30, 30), 3),   # it does not: skip P_256
])
def test_go256_plays_p_256_only_while_p_100_allows_clearly_ahead(tmp_path: Path, e100: tuple[float, float, float],
                                                                 code: int) -> None:
    assert _go256(_reading(tmp_path / "a.json", 100, e100)) == code
    assert _go256(_reading(tmp_path / "a.json", 100, e100, options_b="Topk=16")) == 1   # not a valid reading
    assert _go256(_reading(tmp_path / "a.json", 100, e100, nodes=256)) == 1
    assert _go256(tmp_path / "missing.json") == 1


def test_a_p_256_skipped_by_the_futility_rule_is_not_unread(tmp_path: Path) -> None:
    none = tmp_path / "P_256.json"
    for e100 in ((30, 5, 55), (90, -1, 130)):
        code, out = _decide(tmp_path, _reading(tmp_path / "a.json", 100, e100), none)
        assert (code, out["word"], out["p_256"]) == (0, "NOT CLEARLY AHEAD", "skipped by the futility rule")
        assert "P_256 was skipped by the futility rule" in out["action"]
    # P_100 allows PUCT CLEARLY AHEAD: P_256 was due, so a missing or UNREAD P_256 leaves the run UNREAD
    code, out = _decide(tmp_path, _reading(tmp_path / "a.json", 100, (60, 20, 100)), none)
    assert (code, out["word"]) == (1, "UNREAD")
    code, out = _decide(tmp_path, _reading(tmp_path / "a.json", 100, (60, 20, 100)),
                        _reading(tmp_path / "b.json", 256, (90, 50, 130), verdict="UNREAD"))
    assert (code, out["word"]) == (1, "UNREAD")


def test_the_smoke_pace_is_reported_against_f_in_sb_and_the_wall_limits(tmp_path: Path) -> None:
    s100 = _reading(tmp_path / "s100.json", 100, (0, 0, 0), verdict="SMOKE OK", seconds_per_game=40.0)
    s256 = _reading(tmp_path / "s256.json", 256, (0, 0, 0), verdict="SMOKE OK", seconds_per_game=160.0,
                    seconds_per_full_move={"a": {"mean": 0.599, "median": 0.5}, "b": {"mean": 0.715, "median": 0.7}})
    done = subprocess.run([sys.executable, str(TOOL), "pace", str(s100), str(s256), *_cells()], capture_output=True,
                          text=True, check=True)
    out = json.loads(done.stdout)
    assert (out["P_100"]["hours_at_this_pace"], out["P_100"]["wall_limit_hours"]) == (4.44, 8.0)   # 400 games of 40 s
    assert out["P_100"]["past_its_wall_limit"] is False
    assert (out["P_256"]["hours_at_this_pace"], out["P_256"]["past_its_wall_limit"]) == (8.89, True)   # 200 games of 160 s
    assert (out["fb_256_over_f_256_in_sb"], out["puct_256_over_puct_256_in_sb"]) == (5.0, 1.0)


# --- each seat reaches the search that consumes it -----------------------------------------------------


def _evaluator_calls(options: str, nodes: int) -> tuple[int, dict[str, Any], str]:
    """Evaluator calls of one ``go nodes`` from a fresh engine set up with the seat's options, through the real UCI command
    path (setoption, position, go), on the CPU with a deterministic evaluator; and the realized search values."""
    import io

    from chess_anti_engine.encoding import input_plane_count
    from chess_anti_engine.mcts.gumbel import repetition_rule_code
    from chess_anti_engine.uci.__main__ import _build_parser, _startup_engine_options
    from chess_anti_engine.uci.protocol import parse_command
    from tests import test_uci_search_options as uci

    class Counting(uci._DetAsyncEval):
        calls = 0

        def evaluate_encoded(self, x: Any, relations: Any = None) -> Any:
            self.calls += 1
            return super().evaluate_encoded(x, relations)

    ev = Counting(input_plane_count("v2_threats"))
    command, = re.findall(r'eng="\$PY -m chess_anti_engine.uci ([^"]+)"', LAUNCHER.read_text(encoding="utf-8"))
    args = _build_parser().parse_args(command.split())
    startup = _startup_engine_options(args, search_parallel="pucv", restore_multi_gpu_pucv=False)
    engine = uci._make_engine(evaluator=ev, cfg_over={"repetition_draw": startup.repetition_draw})
    try:
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            for pair in options.split(","):
                key, value = pair.split("=", 1)
                uci._setoption(engine, f"setoption name {key} value {value}")
        before = ev.calls
        engine.dispatch(parse_command(f"position fen {uci.FEN}"))
        engine.dispatch(parse_command(f"go nodes {nodes}"))
        thread = engine._search_thread
        assert thread is not None
        thread.join(30)
        assert not thread.is_alive()
        assert engine._worker.last_stop_reason == "max_nodes"

        values = dict(engine._worker.realized_search_values())
        tree = engine._worker._tree
        assert tree is not None
        assert tree.get_repetition_rule() == repetition_rule_code(str(values["repetition_draw"]))
        return ev.calls - before, values, said.getvalue()
    finally:
        engine._worker.close()


def test_replay_pins_the_stopped_runs_puct_rule_on_the_live_tree() -> None:
    calls, values, said = _evaluator_calls(_seat("PUCT"), 100)
    assert calls > 0
    assert "path=pucv" in said
    assert values["repetition_draw"] == "any_twofold"
    assert "RepetitionDraw set to" not in said
    assert "NO EFFECT on the live search" not in said


@pytest.mark.parametrize(("nodes", "fb_least"), [(100, 25), (256, 55)])
def test_the_fb_seat_evaluates_one_halving_rep_at_a_time(nodes: int, fb_least: int) -> None:
    """With ``MinibatchSize=1`` the search hands the evaluator every rep of the halving on its own: 1 + 27 calls at 100
    nodes and 1 + 60 at 256 here (one board, 16 candidates). Without it (F's seat) a call holds a whole round: 6 and 7.
    The seat string is the launcher's, so a seat registered without the option fails here."""
    fb = _seat("FB")
    f = ",".join(x for x in fb.split(",") if not x.startswith("MinibatchSize="))
    fb_calls, fb_values, said = _evaluator_calls(fb, nodes)
    f_calls, f_values, _ = _evaluator_calls(f, nodes)
    assert f_calls <= 10 < fb_least <= fb_calls, (f_calls, fb_calls)
    assert fb_values["repetition_draw"] == "in_tree_twofold"
    assert (fb_values["minibatch_size"], f_values["minibatch_size"]) == (1, 0)
    for values in (fb_values, f_values):
        assert (values["q_spread_floor"], values["topk"], values["c_scale"], values["vloss_weight"]) == (2.0, 16, 1.0, 1)
    # the reply GPF's reader requires: a bare "set to" line, so the option reaches the live search on this path
    assert re.search(r"(?m)^info string MinibatchSize set to 1$", said), said
    assert re.search(r"(?m)^info string RepetitionDraw set to in_tree_twofold$", said), said
    assert "path=gumbel" in said
