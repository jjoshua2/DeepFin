"""PF's launcher with several slots (the amendment for the replay), from its smoke to its decision.

Here the match harness is the real one and GPF's reader is the registered one; only the engines are scripted. They answer
PF's options with DeepFin's replies, print the PUCT counts line and move by the position alone, so what is tested is that the
launcher, a harness with several slots and a reader written for two engines agree. The harness runs inside a process with a
neutral name, and the GPU gate, which would probe the card, is replaced by its one line.

The replay plays the games of the stopped first run again and compares them. That run is played here once, by the same
launcher with one slot.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.test_puct_vs_fb_scripts import TOOL, Rig, _cells, _sha

ROOT = Path(__file__).resolve().parents[1]
SLOTS = 3
PAIRS, FLOOR = 12, 3
AGAIN = 10   # the first games of P_100 that are compared with the stopped run's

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
# process, the number of the start from which on an engine's moves also depend on its process; other, a word by a piece of the
# root position that changes the moves of its games; silent, the number of a start whose engine leaves out a reply.
ENGINE = r'''
import hashlib, json, os, sys, time
import chess
plan = json.loads(os.environ.get("STUB_ENGINE", "{}"))
OPTIONS = ("UseVL", "VLGather", "VLStopAtPending", "PUCVPendingMode", "VLossWeight", "Topk", "CScale", "CScaleRoot",
           "CVisitRoot", "QVisitExpRoot", "RepetitionDraw", "QSpreadFloor", "MinibatchSize", "SyzygyPath", "Threads")
with open(os.environ["STUB_PIDS"], "a") as f:
    f.write(f"{os.getpid()}\n")
with open(os.environ["STUB_PIDS"]) as f:
    start = f.read().split().index(str(os.getpid())) + 1
silent = start == plan.get("silent", 0)
own = str(os.getpid()) if 0 < plan.get("process", 0) <= start else ""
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
        move = choose(path + own + plan.get("other", {}).get(root, ""))
        say(f"info depth 1 nodes {n} score cp 12 pv {move}")
        if path == "pucv":
            say(f"info string pucv search nodes={n} batches=40 mean_batch=1.00 forwards=40 evals={n} repeat=0 cached=0 "
                f"terminal=0 collisions=39 stop_at_pending=true pending=virtual-mean vloss=1 gather=32")
        say(f"bestmove {move}")
    elif word[:1] == ["quit"]:
        break
'''


class SlotsRig(Rig):
    """PF's rig with the real harness, small cells and several slots; ``stopped`` is the first run's directory."""

    def __init__(self, root: Path, stopped: Path | None, *, limit: int = 600, finish: int = 600) -> None:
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
        self.env |= {"PIN": self._git(tree, "rev-parse", "HEAD"), "SLOTS": "1"}
        if stopped is not None:
            for cell, games in (("smoke/S100", 2), ("smoke/S256", 2), ("cells/P_100", AGAIN)):
                now = f"{games} {_sha(stopped / cell / 'moves.csv')}"
                text, n = re.subn(rf'(?<=\[{cell}\]=")\d+ [0-9a-f]{{64}}(?=")', now, text)
                assert n == 1, cell
            self.env |= {"PF1_O": str(stopped), "SLOTS": str(SLOTS)}
        self.launcher.write_text(text, encoding="utf-8")

    def engines(self, **plan: Any) -> None:
        self.env["STUB_ENGINE"] = json.dumps(plan)

    def calls(self) -> list[dict[str, str]]:
        return [json.loads(x) for x in self.played()]

    def first_moves(self, book: str, k: int) -> str:
        """The first three moves of a book's line ``k``: how the scripted engine names an opening."""
        line = (self.out / f"book_{book}.txt").read_text().splitlines()[k]
        return " ".join(line.partition(" | ")[2].split()[:3])


@pytest.fixture(scope="module")
def stopped(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The first run: the launcher with one slot, so the command as first registered."""
    rig = SlotsRig(tmp_path_factory.mktemp("first"), None)
    for stage in ("setup", "smoke", "run"):
        assert rig.stage(stage) == 0, rig.said
    assert not (rig.out / "repeats").exists()
    return rig.out


def test_a_replay_in_several_slots_smokes_plays_and_is_read(tmp_path: Path, stopped: Path) -> None:
    rig = SlotsRig(tmp_path, stopped)
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 0, rig.said
    # Two smokes of one pair in one slot, then each one's line in every slot at once.
    in_every_slot = {"--games": str(2 * SLOTS), "--slots": str(SLOTS), "--wall-limit-s": "1800", "--openings-limit": "1"}
    assert rig.calls() == [*2 * [{"--games": "2", "--openings-limit": "1"}], in_every_slot, in_every_slot]
    for nodes, cell in (("100", "P_100"), ("256", "P_256")):
        smoke = rig.read(f"smoke/N{nodes}_{SLOTS}/read.json")
        assert (smoke["verdict"], smoke["games"], smoke["games_equal"]) == ("SMOKE OK", 2 * SLOTS, 2 * SLOTS)
        assert list(smoke["hours_at_this_pace"]) == [cell]
        assert set(smoke["seconds_per_move"]["all_slots"]) == {"puct", "gumbel"}
        with (rig.out / "smoke" / f"N{nodes}_{SLOTS}" / "moves.csv").open(newline="") as f:
            assert {r["nodes"] for r in csv.DictReader(f)} == {nodes}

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

    # The games of the stopped run were played again, with one slot in the smokes and beside other games in P_100.
    again = {name: rig.read(f"repeats/{name}.json") for name in ("S100", "S256", "P_100")}
    assert {name: (x["verdict"], x["games"], x["games_equal"]) for name, x in again.items()} == {
        "S100": ("SAME", 2, 2), "S256": ("SAME", 2, 2), "P_100": ("SAME", AGAIN, AGAIN)}
    assert again["P_100"]["stopped"] == str(stopped / "cells" / "P_100")

    # Each slot's view holds the lines of its own two engines and the whole of everything else.
    cell = rig.out / "cells" / "P_100"
    log = (cell / "match.log").read_text().splitlines()
    replies = [x for x in log if "Unexpected engine output" in x]
    views = [(cell / "slots" / str(k) / "match.log").read_text().splitlines() for k in range(1, SLOTS + 1)]
    assert sum(sum("Unexpected engine output" in x for x in v) for v in views) == len(replies) > 0
    assert all([x for x in v if "(pid=" not in x] == [x for x in log if "(pid=" not in x] for v in views)


def test_one_engine_without_a_reply_makes_the_cell_unread(tmp_path: Path, stopped: Path) -> None:
    """The fifth engine of the cell leaves out one option's reply. A count over all engines would have to be told how many
    there are; the reading per slot finds it and says which slot."""
    rig = SlotsRig(tmp_path, stopped)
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


@pytest.mark.parametrize(("start", "failed", "passed"), [(5, "N100", []), (5 + 2 * SLOTS, "N256", ["N100"])])
def test_moves_that_depend_on_the_process_fail_the_slots_smoke_and_nothing_is_played(
    tmp_path: Path, stopped: Path, start: int, failed: str, passed: list[str],
) -> None:
    """The four engines of the one-slot smokes play as in the stopped run; from the ``start``-th on each plays its own way."""
    rig = SlotsRig(tmp_path, stopped)
    rig.engines(process=start)
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 1
    smoke = rig.read(f"smoke/{failed}_{SLOTS}/read.json")
    assert smoke["verdict"] == "SMOKE FAILED"
    assert smoke["games_equal"] == 0
    assert smoke["first_differences"]["1"]["ply"] >= 1
    assert sorted(x.name for x in (rig.out / "smoke").glob("N*")) == [f"{x}_{SLOTS}" for x in sorted([*passed, failed])]
    assert rig.stage("run") == 2
    assert f"has not passed with {SLOTS} slots" in rig.said
    assert rig.played() == []


@pytest.mark.parametrize("line", [0, 1])
def test_a_smoke_that_does_not_repeat_the_stopped_run_stops_before_any_other_game(tmp_path: Path, stopped: Path, line: int) -> None:
    rig = SlotsRig(tmp_path, stopped)
    assert rig.stage("setup") == 0, rig.said
    rig.engines(other={rig.first_moves("smoke", line): "x"})
    assert rig.stage("smoke") == 1
    verdicts = [rig.read(f"repeats/{x}.json")["verdict"] for x in ("S100", "S256")]
    assert verdicts == ["DIFFERENT" if k == line else "SAME" for k in (0, 1)]
    assert [rig.read(f"smoke/{x}/read.json")["verdict"] for x in ("S100", "S256")] == 2 * ["SMOKE OK"]
    assert len(rig.calls()) == 2, "no smoke with several slots after a difference"
    assert rig.stage("run") == 2
    assert "find the cause before any counted game" in rig.said
    assert rig.played() == []


def test_a_difference_in_the_counted_cell_is_reported_and_its_reading_stands(tmp_path: Path, stopped: Path) -> None:
    rig = SlotsRig(tmp_path, stopped)
    assert rig.stage("setup") == 0, rig.said
    assert rig.stage("smoke") == 0, rig.said
    rig.engines(other={rig.first_moves("100", 2): "x"})
    assert rig.stage("run") == 0, rig.said
    again = rig.read("repeats/P_100.json")
    assert (again["verdict"], again["games_equal"], list(again["first_differences"])) == ("DIFFERENT", AGAIN - 2, ["5", "6"])
    assert "P_100: not the stopped run's games" in rig.said
    assert rig.read("readings/P_100.json")["invalid"] == []
    assert rig.read("decision.json")["word"] != "UNREAD"


@pytest.mark.parametrize("wrong", ["none", "changed"])
def test_several_slots_want_the_stopped_run(tmp_path: Path, stopped: Path, wrong: str) -> None:
    rig = SlotsRig(tmp_path / "rig", stopped)
    if wrong == "none":
        del rig.env["PF1_O"]
    else:
        copy = tmp_path / "copy"
        for cell in ("smoke/S100", "smoke/S256", "cells/P_100"):
            shutil.copytree(stopped / cell, copy / cell)
        with (copy / "smoke" / "S256" / "moves.csv").open("a") as f:
            f.write("\n")
        rig.env["PF1_O"] = str(copy)
    assert rig.stage("setup") == 2
    assert "PF1_O must be the run directory of PF's stopped first run" in rig.said
    assert not rig.out.exists()


def test_the_wall_limit_is_the_harness_s_and_the_reading_covers_the_started_pairs(tmp_path: Path, stopped: Path) -> None:
    rig = SlotsRig(tmp_path, stopped, limit=4)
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


def test_games_cut_off_by_the_backstop_are_never_read(tmp_path: Path, stopped: Path) -> None:
    """`timeout` around the harness ends it while pairs are still being finished: the complete pairs in the log are enough
    for the floor, but which ones they are depends on their length, so the cell is UNREAD."""
    rig = SlotsRig(tmp_path, stopped, limit=18, finish=4)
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


def _tool(*args: object) -> tuple[int, dict[str, Any], str]:
    done = subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True, check=False)
    return done.returncode, json.loads(done.stdout), done.stdout


def test_the_tool_refuses_a_log_that_does_not_name_two_engines_a_slot(tmp_path: Path) -> None:
    (tmp_path / "match.log").write_text("[match] slot 1 A pid 11\n[match] slot 1 B pid 12\n[match] slot 2 A pid 13\n"
                                        "<UciProtocol (pid=99)>: Unexpected engine output: 'x'\n")
    code, out, _ = _tool("slots", TOOL, 2, tmp_path, 100, 4, 2, "p", "a=1", "g", "b=1")
    assert (code, out["verdict"]) == (1, "UNREAD")
    assert "not two in each of 2 slots" in out["invalid"][0]
    assert "no single known engine" in out["invalid"][1]


Moves = list[tuple[str, str, int, str]]   # engine, move, node count, PUCT counts line


def _pair() -> list[Moves]:
    """The two games of one opening: four plies each, PUCT with White first and then with Black."""
    def ply(k: int, engine: str, move: str) -> tuple[str, str, int, str]:
        return engine, move, 100, f"pucv search nodes=100 batches={14 + k}" if engine == "puct" else ""

    line = ("e2e4", "e7e5", "g1f3", "b8c6")
    return [[ply(k, ("puct", "gumbel")[(k + game) % 2], m) for k, m in enumerate(line)] for game in (0, 1)]


def _played_cell(folder: Path, games: list[Moves], slot_of: list[int] | None = None) -> Path:
    """A cell's files, as far as the comparison of games reads them."""
    folder.mkdir()
    with (folder / "moves.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["game", "ply", "engine", "move", "elapsed_s", "nodes"])
        out.writerows([g, k, engine, move, 0.5, nodes] for g, game in enumerate(games, 1)
                      for k, (engine, move, nodes, _) in enumerate(game, 1))
    (folder / "info.jsonl").write_text("".join(
        json.dumps({"game": g, "ply": k, "engine": engine, "string": text}) + "\n" for g, game in enumerate(games, 1)
        for k, (engine, _, _, text) in enumerate(game, 1) if text))
    (folder / "games.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [{"kind": "header"}, *(
        {"kind": "game", "game_number": g, "result": "0-1", "score_a": 0.25, "duration_s": 36.0,
         "slot": (slot_of or [1] * len(games))[g - 1]} for g in range(1, len(games) + 1))]))
    (folder / "match.rc").write_text("0\n")
    (folder / "match.log").write_text("[match] played\n")
    return folder


def _changed(game: Moves, what: str) -> Moves:
    """The game with one thing changed at its third ply, or without its last ply."""
    engine, move, nodes, text = game[2]
    at = {"move": (engine, "f1c4", nodes, text), "nodes": (engine, move, nodes + 1, text),
          "batches": (engine, move, nodes, "pucv search nodes=100 batches=99"), "seat": ("other", move, nodes, text)}
    return game[:-1] if what == "last ply" else [*game[:2], at[what], game[3]]


CHANGES = ["move", "nodes", "batches", "seat", "last ply"]


@pytest.mark.parametrize("change", [None, *CHANGES, "slots", "rc", "aborted", "fewer"])
def test_the_slots_smoke_compares_every_move_node_count_and_batch_count(tmp_path: Path, change: str | None) -> None:
    one, games, slot_of = _pair(), [*_pair(), *_pair()], [2, 2, 1, 1]
    if change in CHANGES:
        games[2] = _changed(games[2], str(change))
    elif change == "slots":
        slot_of = [1, 2, 1, 2]   # one pair split over two slots
    elif change == "fewer":
        games = games[:2]
    cell = _played_cell(tmp_path / "all", games, slot_of)
    if change == "rc":
        (cell / "match.rc").write_text("124\n")
    elif change == "aborted":
        (cell / "match.log").write_text("[match] ABORTED UNSCORED in game 5\n")
    code, out, _ = _tool("same", cell, _played_cell(tmp_path / "one", one), 2, 100, *_cells())
    if change is None:
        assert (code, out["verdict"], out["invalid"], out["games_equal"]) == (0, "SMOKE OK", [], 4)
        # P_100's 400 games of 36 s, two at a time
        assert out["hours_at_this_pace"] == {"P_100": 2.0}
        assert out["seconds_per_game_over_one_slot"] == 1.0
        return
    assert (code, out["verdict"]) == (1, "SMOKE FAILED")
    assert out["invalid"]
    if change in CHANGES:
        assert (out["games_equal"], list(out["first_differences"])) == (3, ["3"])
        first = out["first_differences"]["3"]
        assert first["ply"] == (4 if change == "last ply" else 3)
        assert first["here"] != first["there"]


@pytest.mark.parametrize("change", [None, *CHANGES, "absent here", "absent there", "later"])
def test_the_stopped_run_s_games_are_compared_by_moves_and_counts_and_no_result_is_shown(
    tmp_path: Path, change: str | None,
) -> None:
    here, there = [*_pair(), *_pair()], _pair()
    if change in CHANGES:
        here[1] = _changed(here[1], str(change)) if change != "batches" else [
            (e, m, n, t.replace("batches=15", "batches=99")) for e, m, n, t in here[1]]
    elif change == "absent here":
        here = here[:1]
    elif change == "absent there":
        there = there[:1]
    elif change == "later":
        here[2] = _changed(here[2], "move")   # past the games that the stopped run played
    code, out, said = _tool("repeat", _played_cell(tmp_path / "here", here), _played_cell(tmp_path / "there", there), 2)
    same = change in (None, "later")
    assert (code, out["verdict"], out["games_equal"]) == ((0, "SAME", 2) if same else (1, "DIFFERENT", 1))
    assert out["games_absent"] == ([2] if str(change).startswith("absent") else [])
    assert list(out["first_differences"]) == (["2"] if change in CHANGES else [])
    assert not [x for x in ("0-1", "0.25", "result", "score") if x in said]
