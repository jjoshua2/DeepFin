"""The registered scripts of run PF (our UCI PUCT against FB at equal nodes), and the FB seat's take-effect.

The launcher (``pf.sh.txt``) is run stage by stage with GPF's stub in place of the match harness and its engines
(``tests/test_gpf_fair_play_scripts.py``): it searches nothing, opens no device and has a neutral name, so a GPU gate that
reads command lines does not see a match. The tool (``pf_tool.py.txt``) writes the books, names the net and applies the
registered rule. The FB seat's options are also driven through the real UCI command path on the CPU, with a counting
evaluator, so the target batch of 1 is observed at the evaluator it changes, not at the option that sets it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.test_gpf_fair_play_scripts import STUB, _book, _sha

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


def _seat(name: str) -> str:
    """A seat's option string as the launcher registers it."""
    found = re.findall(rf'(?m)^{name}="([^"]+)"', LAUNCHER.read_text(encoding="utf-8"))
    assert len(found) == 1, name
    return found[0]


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
            "O": str(self.out), "NETS": str(self.nets), "VO_DECISION": str(self.decision), **self.runs,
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
    assert rig.stage("run") == 0, rig.said
    assert rig.played() == ["cells/P_100 nodes=100 games=400 weight=1", "cells/P_256 nodes=256 games=200 weight=1"]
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
    done = subprocess.run([sys.executable, str(TOOL), "decide", str(p100), str(p256), str(net), _seat("PUCT"), _seat("FB")],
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


# --- the FB seat reaches the search that consumes it -----------------------------------------------------


def _evaluator_calls(options: str, nodes: int) -> tuple[int, dict[str, Any], str]:
    """Evaluator calls of one ``go nodes`` from a fresh engine set up with the seat's options, through the real UCI command
    path (setoption, position, go), on the CPU with a deterministic evaluator; and the realized search values."""
    import contextlib
    import io

    from chess_anti_engine.encoding import input_plane_count
    from chess_anti_engine.uci.protocol import parse_command
    from tests import test_uci_search_options as uci

    class Counting(uci._DetEval):
        calls = 0

        def evaluate_encoded(self, x: Any, relations: Any = None) -> Any:
            self.calls += 1
            return super().evaluate_encoded(x, relations)

    ev = Counting(input_plane_count("v2_threats"))
    engine = uci._make_engine(evaluator=ev)
    try:
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            for pair in options.split(","):
                key, value = pair.split("=", 1)
                uci._setoption(engine, f"setoption name {key} value {value}")
        before = ev.calls
        engine.dispatch(parse_command(f"position fen {uci.FEN}"))
        engine.dispatch(parse_command(f"go nodes {nodes}"))
        engine._wait_for_search()
        return ev.calls - before, dict(engine._worker.realized_search_values()), said.getvalue()
    finally:
        engine._worker.close()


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
    assert (fb_values["minibatch_size"], f_values["minibatch_size"]) == (1, 0)
    for values in (fb_values, f_values):
        assert (values["q_spread_floor"], values["topk"], values["c_scale"], values["vloss_weight"]) == (2.0, 16, 1.0, 1)
    # the reply GPF's reader requires: a bare "set to" line, so the option reaches the live search on this path
    assert re.search(r"(?m)^info string MinibatchSize set to 1$", said), said
    assert "path=gumbel" in said
