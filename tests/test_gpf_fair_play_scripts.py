"""The registered scripts of the fair Gumbel-against-PUCT test, run stage by stage.

A chain script starts the launcher (``gpf.sh.txt``) unattended and goes by its
exit codes; the reader (``gpf_read.py.txt``) turns the pace and the checks into
the counted cells. A stub stands in for the match harness and its engines: it
searches nothing, opens no device and has a neutral name, so a GPU gate that
reads command lines does not see a match.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import chess
import pytest

NAME = "2026-12-18-uci-gumbel-vs-puct-play"
EXPERIMENTS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
LAUNCHER = EXPERIMENTS / "source" / NAME / "gpf.sh.txt"
READER = EXPERIMENTS / "source" / NAME / "gpf_read.py.txt"

STUB = r'''
import json, os, sys
out = os.path.dirname(sys.argv[sys.argv.index("--games-out") + 1])
cell = "/".join(out.split("/")[-2:])
with open(os.environ["STUB_PLAN"]) as f:
    plan = json.load(f).get(cell, {})
refused = os.environ["STUB_CALLS"] + ".refused"
with open(refused, "a+") as f:
    f.seek(0)
    if f.read().split().count(cell) < plan.get("refuse", 0):
        f.write(cell + "\n")
        print("gpu_gate: refused: the GPU is busy")
        sys.exit(8)

import csv, math, random, statistics, subprocess, time
import chess, chess.pgn


def value(name):
    return sys.argv[sys.argv.index(name) + 1]


options = {"a": {}, "b": {}}
for i, word in enumerate(sys.argv):
    if word in ("--option-a", "--option-b"):
        key, _, text = sys.argv[i + 1].partition("=")
        options[word[-1]][key] = text
nodes, games = int(value("--nodes")), int(value("--games"))
weight = options["a"]["VLossWeight"]
with open(os.environ["STUB_CALLS"], "a") as f:
    f.write(f"{cell} nodes={nodes} games={games} weight={weight}\n")
offset, limit = int(value("--openings-offset")), int(value("--openings-limit"))
with open(value("--openings")) as f:
    book = f.read().splitlines()[offset:offset + limit]
finished = plan.get("pairs", games // 2)
scores, seconds = plan.get("scores", [0, 1]), plan.get("seconds", 1.0)

print("gpu_gate: match_vs_uci: OK")
for seat, path in (("a", "pucv"), ("b", "gumbel")):
    for key, text in options[seat].items():
        if key == "UseVL":
            said = "UseVL on (gather=512; requires a 2-slot async evaluator)"
        elif key == "Threads":
            said = f"Threads set to {text} -- NO EFFECT on the search: the search path is path={path} here"
        elif key == "SyzygyPath":
            said = f"SyzygyPath loaded from {text}"
        elif key == "QVisitExpRoot":
            said = f"{key} set to {float(text)!r} -- reaches the live search; every value in [90, 99] is the same"
        elif key in ("CScale", "CScaleRoot", "CVisitRoot"):
            said = f"{key} set to {float(text)!r}"
        else:
            said = f"{key} set to {text}"
        print(f"stub: Unexpected engine output: 'info string {said}'")

settings = {
    "engine_a": value("--engine-a"), "engine_b": value("--engine-b"), "label_a": value("--label-a"),
    "label_b": value("--label-b"), "nodes_a": nodes, "nodes_b": nodes, "games": games,
    "max_plies": int(value("--max-plies")), "draw_rule": value("--draw-rule"), "enforce_nodes_a": False,
    "enforce_nodes_b": False, "syzygy_adjudication_rule": "rule50_match_v1",
    "syzygy_adjudicate_path": value("--syzygy-adjudicate-path"), "options_a": options["a"], "options_b": options["b"],
}
results = [{"kind": "header", "settings": settings}]
pgn, moves, counts = [], [], []
forwards = nodes if weight == "0" else 40
line = (f"pucv search nodes={nodes} batches={forwards} mean_batch=1.00 forwards={forwards} evals={nodes} repeat=0 cached=0 "
        f"terminal=0 collisions={forwards - 1} stop_at_pending=true pending=virtual-mean vloss={weight} gather=32")
# A cell that is stopped by the clock has also finished the first game of its next pair.
for index in range(2 * finished + (2 * finished < games)):
    fen, _, opening = book[index // 2].partition(" | ")
    board, a_is_white, rng = chess.Board(fen), index % 2 == 0, random.Random(index)
    game = chess.pgn.Game()
    game.setup(board)
    game.headers["Round"], game.headers["OpeningPlyCount"] = str(index + 1), str(len(opening.split()))
    node = game
    for word in opening.split():
        node = node.add_variation(board.parse_uci(word))
        board.push(node.move)
    start, searched = board.fen(), {"a": [], "b": []}
    for ply in range(1, 9):
        legal = sorted(board.legal_moves, key=str)
        if not legal:
            break
        seat = "a" if (board.turn == chess.WHITE) == a_is_white else "b"
        move = rng.choice(legal)
        moves.append({"game": index + 1, "ply": ply, "color": "W" if board.turn == chess.WHITE else "B",
                      "engine": settings[f"label_{seat}"], "move": move.uci(), "elapsed_s": 0.1, "nodes": nodes,
                      "score_cp_white": 12})
        if seat == "a":
            counts.append({"game": index + 1, "ply": ply, "engine": settings["label_a"], "string": line})
        searched[seat].append(nodes)
        node = node.add_variation(move)
        board.push(move)
    pgn.append(str(game))
    results.append({"game_index": index, "opening_index": index // 2, "a_is_white": a_is_white, "opening_fen": start,
                    "termination": "adjudicated", "plies": len(searched["a"]) + len(searched["b"]),
                    "nodes_a": searched["a"], "nodes_b": searched["b"], "score_a": float(scores[index % len(scores)]),
                    "duration_s": seconds})
for name, rows in (("--games-out", results), ("--info-log-out", counts)):
    with open(value(name), "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
with open(value("--pgn-out"), "w") as f:
    f.write("\n\n".join(pgn) + "\n")
with open(value("--move-log-out"), "w", newline="") as f:
    writer = csv.DictWriter(f, list(moves[0]))
    writer.writeheader()
    writer.writerows(moves)
if 2 * finished < games:     # play on until somebody stops it, with one child that takes a second to end, as an engine may
    sys.stdout.flush()
    child = subprocess.Popen([sys.executable, "-c", "import signal, sys, time\n"
                              "signal.signal(signal.SIGTERM, lambda *_: (time.sleep(1), sys.exit()))\n"
                              "print(flush=True)\ntime.sleep(600)"], stdout=subprocess.PIPE)
    child.stdout.readline()
    with open(os.environ["STUB_PIDS"], "w") as f:
        f.write(f"{os.getpid()} {child.pid}\n")
    time.sleep(600)
if finished > 1:
    points = [(results[2 * k + 1]["score_a"] + results[2 * k + 2]["score_a"]) / 2 for k in range(finished)]
    mean, half = statistics.fmean(points), 1.96 * math.sqrt(statistics.variance(points) / finished)
    print(f"  Score 95% CI: [{max(0.0, mean - half):.3f}, {min(1.0, mean + half):.3f}]")
sys.exit(plan.get("exit", 0))
'''

WEAK = [0, 0, 0, 0, 0, 0, 0, 1]   # scores 0.125
EVEN = [1, 0, 0, 1]
STRONG = [1, 1, 0, 1]
PUCT = "UseVL=true,VLGather=32,VLStopAtPending=true,PUCVPendingMode=virtual-mean,VLossWeight=1,Threads=2"
GUMBEL = ("Topk=16,CScale=1.0,CScaleRoot=-1,CVisitRoot=-1,QVisitExpRoot=99,VLossWeight=1,RepetitionDraw=in_tree_twofold,"
          "Threads=3")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _block(text: str) -> str:
    """The one shell block of the record that contains ``text``."""
    record = (EXPERIMENTS / f"{NAME}.md").read_text(encoding="utf-8")
    found = [block for block in re.findall(r"(?ms)^```bash\n(.*?)^```$", record) if text in block]
    assert len(found) == 1
    return found[0]


def _gone(pid: int) -> bool:
    assert pid > 1
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _all_gone_within(pids: list[int], seconds: float) -> bool:
    """Whether every one of ``pids`` has ended within ``seconds`` from now, polled."""
    deadline = time.monotonic() + seconds
    while not all(map(_gone, pids)):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def _book() -> list[str]:
    """4,000 three-ply lines that lead to different positions, as the launcher asks of its book."""
    lines: dict[str, str] = {}
    board = chess.Board()
    for first in list(board.legal_moves):
        board.push(first)
        for second in list(board.legal_moves):
            board.push(second)
            for third in list(board.legal_moves):
                board.push(third)
                lines.setdefault(board.fen(), f"{chess.STARTING_FEN} | {first.uci()} {second.uci()} {third.uci()}")
                board.pop()
            board.pop()
        board.pop()
    return list(lines.values())[:4000]


class Rig:
    """The launcher in a clean worktree of its own. Only the harness, the engine module, the number of gate refusals it
    takes and the pause between them, and the hashes of the net and the book are replaced; the reader's hash stays. In
    the record's chain only the pause and the launcher's hash are."""

    def __init__(self, root: Path) -> None:
        self.out, self.said = root / "o", ""
        self.plan_file, self.calls_file, self.pids_file = root / "plan.json", root / "calls", root / "pids"
        tree, books, self.net = root / "w", root / "books", root / "net"
        (tree / "scripts").mkdir(parents=True)
        (tree / "scripts" / "stub.py").write_text(STUB)
        reader = tree / "docs" / "experiments" / "source" / NAME / READER.name
        reader.parent.mkdir(parents=True)
        reader.write_bytes(READER.read_bytes())
        books.mkdir()
        rows = _book()
        (books / "eval.jsonl").write_text("".join(json.dumps({"line": row}) + "\n" for row in rows))
        self.net.write_text("net")
        registered = {"$O/scratch.pt": _sha(self.net), "$OPEN/eval.jsonl": _sha(books / "eval.jsonl")}
        for name, mod, rem in (("256", 8, 3), ("400", 8, 7), ("check", 80, 1), ("smoke", 800, 2)):
            pick = sorted((row for i, row in enumerate(rows) if i % mod == rem),
                          key=lambda row: hashlib.sha256(row.encode()).hexdigest())
            registered[f"$O/openings_{name}.txt"] = hashlib.sha256(("\n".join(pick) + "\n").encode()).hexdigest()
        text = LAUNCHER.read_text(encoding="utf-8")
        for old, new in (("scripts/match_vs_uci.py", "scripts/stub.py"), ("chess_anti_engine.uci", "stub.engine"),
                         ("seq 1 30", "seq 1 2"), ("sleep 20", "sleep 0")):
            assert text.count(old) == 1
            text = text.replace(old, new)
        for path, digest in registered.items():
            text, n = re.subn(rf"(?m)^[0-9a-f]{{64}}(?=  {re.escape(path)}$)", digest, text)
            assert n == 1, path
        self.launcher = reader.parent / LAUNCHER.name
        self.launcher.write_text(text, encoding="utf-8")
        chain = _block("stage() {")
        for old, new in (("sleep 600", "sleep 1"), (_sha(LAUNCHER), _sha(self.launcher))):
            assert chain.count(old) == 1
            chain = chain.replace(old, new)
        self.chain = root / "chain"
        self.chain.write_text(chain, encoding="utf-8")
        self._git(tree, "init", "-q")
        self._git(tree, "add", "-A")
        self._git(tree, "-c", "user.name=x", "-c", "user.email=x@example.org", "commit", "-qm", "x")
        self.env = {
            "PATH": os.environ["PATH"], "HOME": str(root), "PYTHONDONTWRITEBYTECODE": "1", "W": str(tree),
            "PIN": self._git(tree, "rev-parse", "HEAD"), "PY": sys.executable, "OPEN": str(books), "TB": "/tb/a:/tb/b",
            "NET_S": str(self.net), "O": str(self.out), "STUB_PLAN": str(self.plan_file), "STUB_CALLS": str(self.calls_file),
            "STUB_PIDS": str(self.pids_file),
        }
        self.plan()

    @staticmethod
    def _git(tree: Path, *args: str) -> str:
        return subprocess.run(["git", "-C", str(tree), *args], check=True, capture_output=True, text=True).stdout.strip()

    def plan(self, **cells: dict[str, Any]) -> None:
        """What the stub plays: ``check``, ``check2``, ``F256``, ``F400`` (counted cells) and ``smoke_<name>``."""
        place = {"check": "o/check", "check2": "o/check2", "F256": "cells/F256", "F400": "cells/F400"}
        plans: dict[str, dict[str, Any]] = {"smoke/F400": {"seconds": 1.5}}   # so 400 nodes take 1.5 times as long a ply
        plans |= {place.get(name, name.replace("smoke_", "smoke/")): cell for name, cell in cells.items()}
        self.plan_file.write_text(json.dumps(plans))

    def stage(self, name: str) -> int:
        self.calls_file.write_text("")
        done = subprocess.run(["bash", str(self.launcher)], env={**self.env, "STAGE": name}, capture_output=True,
                              text=True, timeout=300, check=False)
        self.said = done.stdout + done.stderr
        return done.returncode

    def run_chain(self) -> int:
        self.calls_file.write_text("")
        return subprocess.run(["bash", str(self.chain)], env=self.env, capture_output=True, timeout=300, check=False).returncode

    def start(self, script: Path, stage: str = "") -> subprocess.Popen[bytes]:
        """Start a script in a session of its own and wait until the harness and its child are up."""
        self.calls_file.write_text("")
        process = subprocess.Popen(["bash", str(script)], env={**self.env, "STAGE": stage}, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, start_new_session=True)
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

    def refused(self) -> list[str]:
        return Path(f"{self.calls_file}.refused").read_text().split()

    def played(self) -> list[str]:
        return self.calls_file.read_text().splitlines()

    def read(self, name: str) -> dict[str, Any]:
        return json.loads((self.out / name).read_text())


@pytest.fixture
def new_rig(tmp_path: Path) -> Iterator[Rig]:
    rig = Rig(tmp_path)
    yield rig
    for pid in rig.pids():   # only after a failed test
        if not _gone(pid):
            os.kill(pid, signal.SIGKILL)


@pytest.fixture
def rig(new_rig: Rig) -> Rig:
    assert new_rig.stage("setup") == 0, new_rig.said
    return new_rig


def test_the_record_and_the_launcher_name_the_files_as_they_are() -> None:
    record = (EXPERIMENTS / f"{NAME}.md").read_text(encoding="utf-8")
    assert record.count(_sha(LAUNCHER)) == 2   # the table and the command that checks it
    assert record.count(_sha(READER)) == 1
    assert f"{_sha(READER)}  $O/gpf_read.py\n" in LAUNCHER.read_text(encoding="utf-8")


def test_setup_refuses_another_net_and_a_second_run(new_rig: Rig) -> None:
    rig = new_rig
    rig.net.write_text("another net")
    assert rig.stage("setup") == 2
    assert "does not match its registered sha256" in rig.said
    assert rig.stage("setup") == 2   # the directory exists now
    assert "setup needs a new directory" in rig.said


def test_a_check_that_is_not_refuted_leads_to_both_cells(rig: Rig) -> None:
    """F256 is cut off by a real ``timeout`` at its wall limit, with exactly the pairs the floor asks for."""
    rig.plan(check={"scores": STRONG, "seconds": 0.01}, F256={"scores": WEAK, "pairs": 100}, F400={"scores": WEAK})
    assert rig.stage("check") == 2   # no smoke yet
    assert rig.stage("smoke") == 0, rig.said
    assert rig.played() == ["smoke/F256 nodes=256 games=2 weight=1", "smoke/F400 nodes=400 games=2 weight=1"]
    assert rig.stage("run") == 2
    assert rig.played() == []
    assert rig.stage("check") == 0, rig.said
    check = rig.read("check.json")
    assert (check["check"], check["next"], check["weight"], check["floor"]) == ("CONFIRMED", "STAGE=run", 1, 100)
    assert [(c["pairs"], c["wall_limit_s"]) for c in check["cells"].values()] == [(300, 15), (300, 23)]
    assert rig.stage("check2") == 2
    assert rig.stage("run") == 0, rig.said
    assert rig.played() == ["cells/F256 nodes=256 games=600 weight=1", "cells/F400 nodes=400 games=600 weight=1"]
    f256, f400 = rig.read("readings/F256.json"), rig.read("readings/F400.json")
    assert (f256["pairs"], f256["pairs_scheduled"], f256["stopped_at_wall_limit"]) == (100, 300, True)
    # `timeout` sends its TERM to the whole group, the harness's engine child too, but returns as soon as the harness it
    # watches is gone; the launcher then goes on without waiting for the group (only `stop` does that). The child takes
    # about a second to end and the rest of this run about as long, so a check right here raced it. Wait for it, bounded:
    # a child that the TERM did not reach sleeps for 600 s and still fails this.
    pids = rig.pids()
    assert len(pids) == 2
    assert _all_gone_within(pids, 30.0), [pid for pid in pids if not _gone(pid)]
    assert (f400["pairs"], f400["pairs_scheduled"], f400["stopped_at_wall_limit"]) == (300, 300, False)
    gate = rig.read("gate.json")
    assert gate["gate"] == "PUCT CLEARLY WEAKER"
    for name, reading in (("F256", f256), ("F400", f400)):
        low, high = gate["cells"][name]["interval_95"]
        assert [low, high] == reading["elo_a_minus_b"][1:]
        assert low < high < -25
    assert rig.stage("run") == 0   # started again: both cells are read, nothing is played
    assert rig.played() == []


def test_a_counted_cell_below_the_floor_is_unread_and_ends_the_run(rig: Rig) -> None:
    rig.plan(check={"scores": EVEN, "seconds": 0.01}, F256={"scores": WEAK, "pairs": 99})
    assert rig.stage("smoke") == 0
    assert rig.stage("check") == 0
    assert rig.read("check.json")["check"] == "BETWEEN"
    assert rig.stage("run") == 1
    assert rig.played() == ["cells/F256 nodes=256 games=600 weight=1"]
    assert rig.read("gate.json")["gate"] == "UNREAD"
    assert rig.read("gate.json")["cells"]["F256"]["interval_95"] is None


def test_after_same_the_counted_cells_wait_for_a_replay_that_agrees(rig: Rig) -> None:
    rig.plan(check={"scores": WEAK, "seconds": 130.0}, check2={"scores": WEAK}, F256={"scores": EVEN}, F400={"scores": EVEN})
    assert rig.stage("smoke") == 0
    assert rig.stage("check") == 3
    assert rig.read("check.json")["check"] == "REFUTED"
    assert rig.stage("run") == 2   # the second check comes first
    assert rig.played() == []
    assert rig.stage("check2") == 4
    assert rig.played() == ["smoke/W0 nodes=256 games=2 weight=0", "o/check2 nodes=256 games=100 weight=0"]
    assert rig.read("check2.json")["check2"] == "SAME"
    assert rig.stage("run") == 4
    for word in ("DISAGREES", "COMPARED"):
        (rig.out / "replay.json").write_text(json.dumps({"replay": word}, indent=1))
        assert rig.stage("run") == 4
        assert rig.played() == []
    with (rig.out / "check2" / "moves.csv").open(newline="") as fh:
        rows = [{"game": r["game"], "ply": r["ply"], "offline_move": r["move"]} for r in csv.DictReader(fh) if int(r["game"]) <= 10]
    _write(rig.out / "rows.csv", rows)
    code, replay = _read("replay", rig.out / "rows.csv", rig.out / "check2")
    assert (code, replay["replay"], replay["bank"]) == (0, "AGREES", "check2")
    (rig.out / "replay.json").write_text(json.dumps(replay, indent=1))
    assert rig.stage("run") == 0, rig.said
    assert rig.played() == ["cells/F256 nodes=256 games=240 weight=1", "cells/F400 nodes=400 games=240 weight=1"]
    assert rig.read("gate.json")["gate"] == "NOT CLEARLY WEAKER"


def test_after_different_the_counted_cells_use_weight_0(rig: Rig) -> None:
    rig.plan(check={"scores": WEAK}, check2={"scores": EVEN, "seconds": 100.0}, F256={"scores": EVEN}, F400={"scores": EVEN})
    assert rig.stage("smoke") == 0
    assert rig.stage("check") == 3
    assert rig.stage("check2") == 0, rig.said
    second = rig.read("check2.json")
    assert (second["check2"], second["weight"], second["floor"]) == ("DIFFERENT", 0, 30)
    assert rig.stage("run") == 0, rig.said
    # 2 x (100 + 156.25) s a pair of openings: 70 of them fit in ten hours
    assert rig.played() == ["cells/F256 nodes=256 games=140 weight=0", "cells/F400 nodes=400 games=140 weight=0"]
    assert "VLossWeight=0" in rig.read("gate.json")["puct_seat"]


def test_an_unread_check_stops_and_a_gate_refusal_may_be_tried_again(rig: Rig) -> None:
    rig.plan(smoke_F256={"refuse": 2}, check={"scores": EVEN, "exit": 1})
    assert rig.stage("smoke") == 8
    assert rig.played() == []
    assert rig.stage("smoke") == 0, rig.said
    assert rig.stage("check") == 1
    assert rig.read("check.json")["check"] == "UNREAD"
    assert rig.stage("run") == 2
    assert rig.stage("check2") == 2
    assert rig.played() == []


# --- stopping it, and the chain -----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT", "SIGHUP"])
def test_a_stopped_launcher_leaves_no_process_and_an_unread_cell(rig: Rig, name: str) -> None:
    """The cut check holds 45 complete pairs, enough for a reading if a wall limit had ended it."""
    rig.plan(check={"scores": EVEN, "pairs": 45})
    assert rig.stage("smoke") == 0
    launcher = rig.start(rig.launcher, "check")
    pids = rig.pids()
    assert rig.stage("check") == 2
    assert "another launcher" in rig.said
    assert rig.played() == []
    launcher.send_signal(getattr(signal, name))
    assert launcher.wait(60) == 143
    assert len(pids) == 2
    assert all(map(_gone, pids))
    code, reading = _read(rig.out / "check", 256, 50, 40, "pucv", PUCT, "gumbel", GUMBEL)
    assert (code, reading["verdict"]) == (1, "UNREAD")
    assert reading["invalid"][0] == "exit code 143"
    (rig.out / "check" / "match.rc").write_text("124\n")   # the control: the same files under a wall limit
    assert _read(rig.out / "check", 256, 50, 40, "pucv", PUCT, "gumbel", GUMBEL)[0] == 0
    assert rig.stage("check") == 2
    assert "exists without a valid reading" in rig.said


def test_the_records_stop_command_ends_the_chain_the_launcher_and_the_harness(new_rig: Rig) -> None:
    new_rig.plan(check={"scores": EVEN, "pairs": 45})
    chain = new_rig.start(new_rig.chain)
    pids = new_rig.pids()
    assert int(Path(f"{new_rig.out}.chain.pid").read_text()) == chain.pid
    subprocess.run(["bash", "-c", _block("flock")], env=new_rig.env, check=True, timeout=60)
    assert len(pids) == 2
    assert all(map(_gone, pids))
    assert chain.wait(10) == -signal.SIGTERM
    assert new_rig.played()[-1].startswith("o/check ")
    assert not (new_rig.out / "cells").exists()


def test_the_records_chain_plays_through_to_the_gate_and_waits_out_a_busy_gpu(new_rig: Rig) -> None:
    """A refusal inside a stage, and more of them between the two counted cells than one launcher takes."""
    new_rig.plan(smoke_F256={"refuse": 1}, check={"scores": EVEN, "seconds": 100.0}, F256={"scores": EVEN},
                 F400={"scores": EVEN, "refuse": 3})
    assert new_rig.run_chain() == 0
    assert new_rig.refused() == ["smoke/F256", *["cells/F400"] * 3]
    assert [line.split()[0] for line in new_rig.played()] == [
        "smoke/F256", "smoke/F400", "o/check", "cells/F256", "cells/F400"]
    assert new_rig.read("gate.json")["gate"] == "NOT CLEARLY WEAKER"


def test_the_records_chain_gives_up_on_a_gpu_that_stays_busy(new_rig: Rig) -> None:
    new_rig.plan(smoke_F256={"refuse": 1000})
    assert new_rig.run_chain() == 8
    assert new_rig.played() == []
    assert len(new_rig.refused()) == 2 * (1 + 18)   # two a launcher here; the first start and 18 more


def test_the_records_chain_stops_after_same(new_rig: Rig) -> None:
    new_rig.plan(check={"scores": WEAK}, check2={"scores": WEAK})
    assert new_rig.run_chain() == 4
    assert new_rig.played()[-1].startswith("o/check2 ")


# --- the reader alone -------------------------------------------------------------------------------


def _read(*args: object, reader: Path = READER) -> tuple[int, dict[str, Any]]:
    done = subprocess.run([sys.executable, str(reader), *map(str, args)], capture_output=True, text=True, check=False)
    return done.returncode, json.loads(done.stdout)


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _reading(path: Path, *, weight: int = 1, nodes: int = 256, seconds: float = 10.0, score: float = 0.4,
             elo: tuple[float, float, float] = (-70.0, -100.0, -40.0)) -> Path:
    """A valid reading with the fields that the checks, the pace and the gate use."""
    path.write_text(json.dumps({
        "verdict": "PUCT WEAKER", "invalid": [], "a": "puct", "b": "gumbel", "nodes": nodes, "elo_a_minus_b": elo,
        "pairs": 50, "pairs_scheduled": 50, "options_a": f"UseVL=true,VLossWeight={weight},Threads=2", "score_a": score,
        "pair_scores": " ".join([str(score)] * 50), "seconds_per_game": seconds, "seconds_per_ply": 0.5,
    }))
    return path


@pytest.mark.parametrize(("seconds", "pairs"), [
    (1.0, 300), (30.0, 300), (30.1, 200), (63.0, 200), (63.1, 120), (135.0, 120), (1000.0, 120),
])
def test_the_pace_alone_sets_the_pairs_and_never_refuses(tmp_path: Path, seconds: float, pairs: int) -> None:
    """Both cells at the same pace: 300 pairs up to 10 h together, 200 up to 14 h, else 120."""
    smoke = _reading(tmp_path / "smoke")
    code, check = _read("check", _reading(tmp_path / "check", seconds=seconds), smoke, smoke)
    assert code == 0
    assert [c["pairs"] for c in check["cells"].values()] == [pairs, pairs]
    projected = 4 * pairs * seconds
    limits = sum(c["wall_limit_s"] for c in check["cells"].values())
    assert limits == pytest.approx(min(2.5 * projected, 35 * 3600), abs=2)


@pytest.mark.parametrize(("seconds", "pairs"), [(10.0, 300), (100.0, 70), (234.0, 30), (360.0, 30)])
def test_at_weight_0_ten_hours_hold_at_least_thirty_pairs(tmp_path: Path, seconds: float, pairs: int) -> None:
    smoke = _reading(tmp_path / "smoke")
    first = _reading(tmp_path / "check", score=0.1)
    code, second = _read("check2", _reading(tmp_path / "check2", weight=0, seconds=seconds), first, smoke, smoke)
    assert (code, second["check2"], second["floor"]) == (0, "DIFFERENT", 30)
    assert [c["pairs"] for c in second["cells"].values()] == [pairs, pairs]
    assert sum(c["wall_limit_s"] for c in second["cells"].values()) <= 35 * 3600 + 2


@pytest.mark.parametrize(("high", "word"), [(-25.1, "PUCT CLEARLY WEAKER"), (-25.0, "NOT CLEARLY WEAKER")])
def test_the_gate_needs_both_upper_bounds_below_minus_25(tmp_path: Path, high: float, word: str) -> None:
    f256 = _reading(tmp_path / "f256")
    code, gate = _read("gate", f256, _reading(tmp_path / "f400", nodes=400, elo=(-60.0, -95.0, high)))
    assert (code, gate["gate"]) == (0, word)
    assert gate["cells"]["F400"]["interval_95"] == [-95.0, high]
    code, gate = _read("gate", f256, tmp_path / "absent")
    assert (code, gate["gate"]) == (1, "UNREAD")


def test_the_replay_asks_each_seat_for_95_percent_of_check2(tmp_path: Path) -> None:
    """100 moves a seat at 256 nodes in ten games. Other node counts and later games are not asked for."""
    played: list[dict[str, Any]] = [
        {"game": game, "ply": ply, "engine": "puct" if ply % 2 else "gumbel", "move": f"m{game}-{ply}", "nodes": 256 if ply <= 20 else 1}
        for game in range(1, 12) for ply in range(1, 22)]
    moves, reading = tmp_path / "moves.csv", tmp_path / "read.json"

    def bank(rows: list[dict[str, Any]], weight: int = 0) -> None:
        _write(moves, rows)
        _reading(reading, weight=weight)
        reading.write_text(json.dumps(json.loads(reading.read_text()) | {"moves_sha256": _sha(moves)}))

    def replay(puct: int = 0, gumbel: int = 0, missing: int = 0, reader: Path = READER) -> tuple[int, str, dict[str, Any]]:
        """With so many moves of each seat that differ."""
        wrong, rows = {"puct": puct, "gumbel": gumbel}, []
        for r in played:
            if r["game"] <= 10 and r["nodes"] == 256:
                wrong[r["engine"]] -= 1
                rows.append({"game": r["game"], "ply": r["ply"], "offline_move": r["move"] if wrong[r["engine"]] < 0 else "other"})
        _write(tmp_path / "rows.csv", rows[missing:])
        code, out = _read("replay", tmp_path / "rows.csv", tmp_path, reader=reader)
        return code, out["replay"], out

    bank(played)
    code, word, out = replay(puct=5, gumbel=5)
    assert (code, word) == (0, "AGREES")
    assert out["by_seat"] == {seat: {"moves": 100, "equal": 95, "share": 0.95} for seat in ("puct", "gumbel")}
    assert out["first_differences"][0] == [1, 1]
    assert replay(puct=6)[:2] == (1, "DISAGREES")   # 97% over both seats
    assert replay(gumbel=6)[:2] == (1, "DISAGREES")
    assert replay(missing=1)[:2] == (1, "UNREAD")
    bank(played, weight=1)
    assert replay()[:2] == (1, "UNREAD")   # not check2
    bank([r for r in played if r["game"] != 4])
    assert replay()[:2] == (1, "UNREAD")
    bank(played)
    _write(moves, played[:-1])   # not the file that was read, though the ten games are the same
    code, word, out = replay()
    assert (code, word, out["bank"]) == (1, "UNREAD", "unknown")
    # The stopped match's cell is known by its hash, and never clears the engine.
    text = READER.read_text(encoding="utf-8")
    stopped = re.search(r'(?m)^STOPPED = "([0-9a-f]{64})"', text)
    assert stopped is not None
    (tmp_path / "reader.py").write_text(text.replace(stopped[1], _sha(moves)), encoding="utf-8")
    assert replay(reader=tmp_path / "reader.py")[:2] == (1, "COMPARED")


def test_the_registered_closing_points_follow_from_the_gate_rule() -> None:
    """The record's table: the reading below which a cell's upper bound is under -25 Elo, pair spread 0.33."""
    record = (EXPERIMENTS / f"{NAME}.md").read_text(encoding="utf-8")
    edge = 1 / (1 + 10 ** (25 / 400))
    for pairs in (300, 200, 120, 30):
        half = 1.96 * 0.33 / math.sqrt(pairs)
        even = round(-400 * math.log10(1 / (0.5 + half) - 1))
        closes = round(-400 * math.log10(1 / (edge - half) - 1))
        row = next(line for line in record.splitlines() if re.match(rf"\| {pairs}\b.*±", line))
        assert f"±{even} " in row
        assert f"| −{-closes} |" in row
