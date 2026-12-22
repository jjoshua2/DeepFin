"""PF's launcher with several slots (the amendment for the replay), from its smoke to its decision.

Here the match harness is the real one and GPF's reader is the registered one; only the engines are scripted. They answer
PF's options with DeepFin's replies, print the PUCT counts line and move by the position alone, so what is tested is that the
launcher, a harness with several slots and a reader written for two engines agree. The harness runs inside a process with a
neutral name, and the GPU gate, which would probe the card, is replaced by its one line.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.test_puct_vs_fb_scripts import TOOL, Rig

ROOT = Path(__file__).resolve().parents[1]
SLOTS = 3
PAIRS, FLOOR = 12, 3

HARNESS = f'''
import importlib.util, json, os, sys
with open(os.environ["STUB_CALLS"], "a") as f:
    given = sys.argv[1:]
    f.write(json.dumps({{x: given[given.index(x) + 1] for x in ("--games", "--slots", "--wall-limit-s", "--openings-limit") if x in given}}) + "\\n")
sys.path.insert(0, {str(ROOT)!r})
from chess_anti_engine.utils import gpu_gate
gpu_gate.require_gpu_idle = lambda *a, **k: print("gpu_gate: match_vs_uci: OK", flush=True)
spec = importlib.util.spec_from_file_location("harness", os.path.join({str(ROOT)!r}, "scripts", "match_vs_uci.py"))
harness = importlib.util.module_from_spec(spec)
sys.modules["harness"] = harness
spec.loader.exec_module(harness)
harness._open_syzygy_tablebase = lambda path: None          # the rig has no tables: no adjudication
harness._validate_syzygy_adjudicator = lambda *a, **k: (0, 0, 0, 0)
harness.main()
'''

# A player with DeepFin's replies. STUB_ENGINE is a JSON object: slow, seconds a move by a piece of the root position;
# process, moves that also depend on which process plays; silent, the number of a start whose engine leaves out a reply.
ENGINE = r'''
import hashlib, json, os, sys, time
import chess
plan = json.loads(os.environ.get("STUB_ENGINE", "{}"))
OPTIONS = ("UseVL", "VLGather", "VLStopAtPending", "PUCVPendingMode", "VLossWeight", "Topk", "CScale", "CScaleRoot",
           "CVisitRoot", "QVisitExpRoot", "RepetitionDraw", "QSpreadFloor", "MinibatchSize", "SyzygyPath", "Threads")
with open(os.environ["STUB_PIDS"], "a") as f:
    f.write(f"{os.getpid()}\n")
with open(os.environ["STUB_PIDS"]) as f:
    silent = f.read().split().index(str(os.getpid())) + 1 == plan.get("silent", 0)
path, board, root, loaded = "gumbel", chess.Board(), "", False


def say(text):
    print(text, flush=True)


def choose(salt):
    moves = sorted(board.legal_moves, key=str)
    for m in moves:
        board.push(m)
        mate = board.is_checkmate()
        board.pop()
        if mate:
            return m
    takes = [(board.piece_type_at(m.to_square) or 0, str(m), m) for m in moves if board.is_capture(m)]
    if takes:
        return max(takes)[2]
    return moves[int.from_bytes(hashlib.sha256(f"{salt}|{board.epd()}".encode()).digest()[:4], "big") % len(moves)]


for raw in sys.stdin:
    word = raw.split()
    if word[:1] == ["uci"]:
        say("id name DeepFin")
        for name in OPTIONS:
            say(f"option name {name} type string default <empty>")
        say("uciok")
    elif word[:1] == ["isready"]:
        say("readyok")
    elif word[:1] == ["setoption"]:
        if not loaded:      # as DeepFin loads its net first: python-chess logs a reply only while it waits for readyok
            time.sleep(0.7)
            loaded = True
        key, text = word[2], word[4]
        if key == "UseVL":
            path = "pucv"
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
        if not (silent and key == "VLossWeight"):
            say(f"info string {said}")
    elif word[:1] == ["position"]:
        at = word.index("moves") if "moves" in word else len(word)
        board = chess.Board() if word[1] == "startpos" else chess.Board(" ".join(word[2:at]))
        root = " ".join(word[at + 1:at + 4])
        for m in word[at + 1:]:
            board.push_uci(m)
    elif word[:1] == ["go"]:
        n = int(word[word.index("nodes") + 1])
        time.sleep(plan.get("slow", {}).get(root, plan.get("each", 0)))
        move = choose(path + (str(os.getpid()) if plan.get("process") else ""))
        say(f"info depth 1 nodes {n} score cp 12 pv {move}")
        if path == "pucv":
            say(f"info string pucv search nodes={n} batches=40 mean_batch=1.00 forwards=40 evals={n} repeat=0 cached=0 "
                f"terminal=0 collisions=39 stop_at_pending=true pending=virtual-mean vloss=1 gather=32")
        say(f"bestmove {move}")
    elif word[:1] == ["quit"]:
        break
'''


class SlotsRig(Rig):
    """PF's rig with the real harness, small cells and several slots."""

    def __init__(self, root: Path, *, limit: int = 600, finish: int = 600) -> None:
        super().__init__(root)
        tree = Path(self.env["W"])
        (tree / "scripts" / "stub.py").write_text(HARNESS)
        (tree / "stub").mkdir()
        (tree / "stub" / "__init__.py").write_text("")
        (tree / "stub" / "engine.py").write_text(ENGINE)
        self._git(tree, "add", "-A")
        self._git(tree, "-c", "user.name=x", "-c", "user.email=x@example.org", "commit", "-qm", "y")
        text = self.launcher.read_text(encoding="utf-8")
        for old, new in ((r"(?m)^CELLS=\(.*\)$", f'CELLS=("P_100 100 100 {PAIRS} {FLOOR} {limit}" "P_256 256 256 {PAIRS} {FLOOR} {limit}")'),
                         (r"(?m)^FINISH_S=\d+", f"FINISH_S={finish}")):
            text, n = re.subn(old, new, text)
            assert n == 1, old
        self.launcher.write_text(text, encoding="utf-8")
        self.env |= {"PIN": self._git(tree, "rev-parse", "HEAD"), "SLOTS": str(SLOTS)}

    def engines(self, **plan: Any) -> None:
        self.env["STUB_ENGINE"] = json.dumps(plan)

    def calls(self) -> list[dict[str, str]]:
        return [json.loads(x) for x in self.played()]

    def first_moves(self, book: str, k: int) -> str:
        """The first three moves of a book's line ``k``: how the scripted engine names an opening."""
        line = (self.out / f"book_{book}.txt").read_text().splitlines()[k]
        return " ".join(line.partition(" | ")[2].split()[:3])


def test_a_replay_in_several_slots_smokes_plays_and_is_read(tmp_path: Path) -> None:
    rig = SlotsRig(tmp_path)
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 0, rig.said
    # Two smokes of one pair in one slot, then the first line in every slot at once.
    assert rig.calls() == [
        {"--games": "2", "--openings-limit": "1"}, {"--games": "2", "--openings-limit": "1"},
        {"--games": str(2 * SLOTS), "--slots": str(SLOTS), "--wall-limit-s": "1800", "--openings-limit": "1"},
    ]
    smoke = rig.read(f"smoke/N100_{SLOTS}/read.json")
    assert (smoke["verdict"], smoke["games"], smoke["games_equal_to_s100"]) == ("SMOKE OK", 2 * SLOTS, 2 * SLOTS)
    assert smoke["hours_at_this_pace"]["P_100"] >= 0
    assert set(smoke["seconds_per_move"]["all_slots"]) == {"puct", "gumbel"}

    # Each number of slots has its own smoke: this one does not cover two.
    rig.env["SLOTS"] = "2"
    assert rig.stage("run") == 2
    assert "has not passed with 2 slots" in rig.said
    assert rig.played() == []
    rig.env["SLOTS"] = str(SLOTS)

    code = rig.stage("run")
    assert code == 0, rig.said
    assert rig.calls()[0] == {"--games": str(2 * PAIRS), "--slots": str(SLOTS), "--wall-limit-s": "600",
                              "--openings-limit": str(PAIRS)}
    reading = rig.read("readings/P_100.json")
    assert reading["invalid"] == []
    assert reading["verdict"] not in ("UNREAD", None)
    assert (reading["slots"], reading["pairs"], reading["stopped_at_wall_limit"]) == (SLOTS, PAIRS, False)
    assert reading["cell"] == str(rig.out / "cells" / "P_100")
    assert reading["nodes_by_seat"]["a"]["path"] == "pucv"
    assert rig.read("decision.json")["cells"]["P_100"]["slots"] == SLOTS

    # Each slot's view holds the lines of its own two engines and the whole of everything else.
    cell = rig.out / "cells" / "P_100"
    log = (cell / "match.log").read_text().splitlines()
    replies = [x for x in log if "Unexpected engine output" in x]
    views = [(cell / "slots" / str(k) / "match.log").read_text().splitlines() for k in range(1, SLOTS + 1)]
    assert sum(sum("Unexpected engine output" in x for x in v) for v in views) == len(replies) > 0
    assert all([x for x in v if "(pid=" not in x] == [x for x in log if "(pid=" not in x] for v in views)


def test_one_engine_without_a_reply_makes_the_cell_unread(tmp_path: Path) -> None:
    """The fifth engine of the cell leaves out one option's reply. A count over all engines would have to be told how many
    there are; the reading per slot finds it and says which slot."""
    rig = SlotsRig(tmp_path)
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 0, rig.said
    Path(rig.env["STUB_PIDS"]).write_text("")
    rig.engines(silent=5)
    assert rig.stage("run") == 1
    reading = rig.read("readings/P_100.json")
    assert reading["verdict"] == "UNREAD"
    assert len({x.split(":")[0] for x in reading["invalid"]}) == 1, reading["invalid"]
    assert "VLossWeight" in reading["invalid"][0]
    assert rig.read("decision.json")["word"] == "UNREAD"


def test_moves_that_depend_on_the_process_fail_the_slots_smoke_and_nothing_is_played(tmp_path: Path) -> None:
    rig = SlotsRig(tmp_path)
    rig.engines(process=True)
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 1
    smoke = rig.read(f"smoke/N100_{SLOTS}/read.json")
    assert smoke["verdict"] == "SMOKE FAILED"
    assert smoke["games_equal_to_s100"] == 0
    assert smoke["first_differences"]["1"]["ply"] >= 1
    assert rig.stage("run") == 2
    assert f"has not passed with {SLOTS} slots" in rig.said
    assert rig.played() == []


def test_the_wall_limit_is_the_harness_s_and_the_reading_covers_the_started_pairs(tmp_path: Path) -> None:
    rig = SlotsRig(tmp_path, limit=4)
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 0, rig.said
    # The first pair outlasts the limit; the others take a part of it each.
    rig.engines(slow={rig.first_moves("100", 0): 0.06}, each=0.01)
    assert rig.stage("run") == 0, rig.said
    reading = rig.read("readings/P_100.json")
    assert reading["invalid"] == []
    assert reading["stopped_at_wall_limit"] is True
    assert FLOOR <= reading["pairs"] < PAIRS
    cell = rig.out / "cells" / "P_100"
    assert (cell / "match.rc").read_text() == "124\n"
    rows = [json.loads(x) for x in (cell / "games.jsonl").read_text().splitlines()][1:]
    assert [r["game_index"] for r in rows] == list(range(2 * reading["pairs"]))
    assert rows[0]["duration_s"] + rows[1]["duration_s"] > 4


def test_games_cut_off_by_the_backstop_are_never_read(tmp_path: Path) -> None:
    """`timeout` around the harness ends it while pairs are still being finished: the complete pairs in the log are enough
    for the floor, but which ones they are depends on their length, so the cell is UNREAD."""
    rig = SlotsRig(tmp_path, limit=18, finish=4)
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 0, rig.said
    # Every slot soon has a pair that no wait would see finished.
    rig.engines(slow={rig.first_moves("100", k): 60.0 for k in range(FLOOR + 1, PAIRS)})
    assert rig.stage("run") == 1
    reading = rig.read("readings/P_100.json")
    assert reading["verdict"] == "UNREAD"
    assert any("games were cut off" in x for x in reading["invalid"]), reading["invalid"]
    rows = (rig.out / "cells" / "P_100" / "games.jsonl").read_text().splitlines()[1:]
    assert len(rows) >= 2 * FLOOR


@pytest.mark.parametrize("slots", ["", "0", "x", "1.5"])
def test_the_launcher_wants_a_number_of_slots(tmp_path: Path, slots: str) -> None:
    rig = Rig(tmp_path)
    rig.env["SLOTS"] = slots
    assert rig.stage("setup") == 2
    assert "SLOTS" in rig.said
    assert not rig.out.exists()


def test_the_tool_refuses_a_log_that_does_not_name_two_engines_a_slot(tmp_path: Path) -> None:
    import subprocess

    (tmp_path / "match.log").write_text("[match] slot 1 A pid 11\n[match] slot 1 B pid 12\n[match] slot 2 A pid 13\n"
                                        "<UciProtocol (pid=99)>: Unexpected engine output: 'x'\n")
    done = subprocess.run([sys.executable, str(TOOL), "slots", str(TOOL), "2", str(tmp_path), "100", "4", "2", "p", "a=1", "g", "b=1"],
                          capture_output=True, text=True, check=False)
    out = json.loads(done.stdout)
    assert (done.returncode, out["verdict"]) == (1, "UNREAD")
    assert "not two in each of 2 slots" in out["invalid"][0]
    assert "no single known engine" in out["invalid"][1]
