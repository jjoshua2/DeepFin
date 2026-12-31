"""This branch only: the kit of LY's three card proofs, its own programs on a tiny line, from the start to the word (docs/experiments/2026-12-31-rl-long-line-faster.md)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from chess_anti_engine.utils import gpu_gate
from scripts import run_ahead
from scripts.tied_prepare import read, sha
from tests import block_tiny as bt
from tests import run_tiny as rt
from tests import vp_tiny
from tests._child_env import gpu_free_env
from tests.test_job_stays import _stays
from tests.test_run_block_line import _made
from tests.test_run_block_line import vp as vp

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/experiments/source/2026-12-31-line-ly-proofs"
FILES = ("proofs.py", "rules.py", "cells.py", "control.py", "block.py")
MOST_S = 1500.0
OPENER = '''import runpy, sys

sys.path.insert(0, {root!r})
if __name__ == "__main__":
    if sys.argv[1] == "open":
        from tests import block_tiny

        block_tiny.stand_in()
        from scripts import tied_control

        tied_control.native_inventory = lambda root: {{}}  # the test's checkout has the extensions of one Python only
    sys.argv[0] = {real!r}
    runpy.run_path({real!r}, run_name="__main__")
'''
QUIET = '''def quiet():  # the tiny line has no Stockfish
    sys.path.insert(0, {root!r})
    from chess_anti_engine.simple_rl import collect
    from tests.simple_rl_helpers import quiet_stockfish

    collect._open_stockfish = quiet_stockfish


if __name__ == "__mp_main__":  # a player that the cell's collect starts
    quiet()
'''
SUPERVISOR = '''import sys
from pathlib import Path

sys.path.insert(0, {root!r})
from tests import block_tiny

if __name__ in ("__main__", "__mp_main__"):
    block_tiny.stand_in()
    sys.path.insert(0, {kit!r})
    import control

    control.takes(Path({me!r}))
if __name__ == "__main__":
    sys.exit(block_tiny.walks())
'''
CLOCK = '''

def play(c):  # a tiny game says nothing about the clock
    return 80.0 if c["cache"] else 100.0


LEAST_COUNT = 0.0
as_it_is = three


def three(f):  # only a compiled net stays in its player, and its cache with it (tests/test_players_stay.py). Here nothing can be held, and the rule must have seen that
    for r in f["rows"][1:]:
        assert as_it_is({**f, "rows": [r]})[1].endswith("held no answer of the net before: [0, 0]")
        for p in r["players"]:
            p["held"] = 1
    if f["why"]:  # it was stopped, perhaps before the identity job has said what it saw
        return as_it_is(f)
    absent = [k for k in PARTS if f["ground"][k] is None]  # the tiny line has no Stockfish and no tables, and a machine of GitHub no driver
    assert not absent or as_it_is(f) == (FAIL, f"the identity job could not look at {', '.join(absent)}, so no later link could name it")
    assert {"stockfish", "tables"} <= set(absent) <= {"driver", "stockfish", "tables"}, absent
    return as_it_is({**f, "ground": {**f["ground"], **dict.fromkeys(absent, "x")}})
'''


@pytest.fixture(scope="module")
def line(vp, tmp_path_factory) -> SimpleNamespace:
    """A sealed link of three generations by players that stay, at whose end a reading was due."""
    chained = rt.a_chain
    with patch.object(rt, "a_chain", lambda probe="", n=2, **more: chained(probe, n, ((n, 30.0), (n, 30.0)), **more)):
        w = _made(_stays(vp, tmp_path_factory.mktemp("line") / "w", 3), [0])
    old = read(w.file)["tables"]["TB"]
    a: dict = {**old["lines"]["A"], "generations": 5, "limits": {**old["lines"]["A"]["limits"], "calls": {"least": 0.1, "most": 10.0}}}
    was, new = a["limits"]["measured_at"]["line"], {**a["limits"]["measured_at"]["line"], "gumbel_leaf_cache_entries": 4096}
    table = {**old, "name": "TY", "parent": {"kind": "TB-01", "line": "A", "chosen_by": "continues"}, "base_settings": was, "block": {**old["block"], "generations": 5},
             "run_change": {"gumbel_leaf_cache_entries": 4096, "drop_unread": True}, "lines": {"A": {**a, "limits": {**a["limits"], "measured_at": {"fork": was, "line": new}}}}}
    return SimpleNamespace(w=w, tables={"TB": old, "TY": table}, base=w.base + 3)


class Kit:
    def __init__(self, at: Path, vp: SimpleNamespace, line: SimpleNamespace) -> None:
        self.at, self.line = at.resolve(), line
        self.kit, here, self.marker, self.out = self.at / "kit", self.at / "programs", self.at / "LINE-HOLD", self.at / "kit/run-1"
        for d in (self.kit, here, self.at / "home"):
            d.mkdir(parents=True)
        for name in FILES:
            shutil.copyfile(SOURCE / f"{name}.txt", self.kit / name)
        shutil.move(self.kit / "block.py", self.kit / "block_itself.py")
        (self.kit / "block.py").write_text(OPENER.format(root=str(ROOT), real=str(self.kit / "block_itself.py")))
        cells, gate, main = (self.kit / "cells.py").read_text(), '    gpu_gate.require_gpu_idle("ly_proofs")\n', 'if __name__ == "__main__":\n'
        assert (cells.count(gate), cells.count(main)) == (1, 1)
        (self.kit / "cells.py").write_text(cells.replace(gate, gate + "    quiet()\n").replace(main, QUIET.format(root=str(ROOT)) + "\n\n" + main))
        (self.kit / "rules.py").write_text((self.kit / "rules.py").read_text() + CLOCK)
        made = {**bt.programs(here, conductor=("card", "holds"), job=("stand_in", "plays")), "supervisor": str(here / "walks.py")}
        Path(made["supervisor"]).write_text(SUPERVISOR.format(root=str(ROOT), kit=str(self.kit), me=made["supervisor"]))
        reading = {"run": str(line.w.run), "generation": line.base, "reading": 1, "point": 51.0, "least": 30.0, "goes_on": True, "opponents": {"100": ["n1024"], "256": ["n1536"]}}
        (self.at / "decision.json").write_text(json.dumps(reading))
        bt.shows(here / "card.json")
        self.file, here_bank = here / "world.json", line.w.at / "bank"
        self.file.write_text(json.dumps({"top": os.getpid(), "tables": line.tables, "probe": vp.probe, "n": dict(vp_tiny.N), "said": reading, "vsc_end": sha(line.w.at / "VSC/end.json"), "programs": made,
                                         "kills": [], "meets": {str(line.base + g): f"{line.base + g + 1}-early game" for g in (1, 2)}, "meets_at": "last_update"}))
        self.env = gpu_free_env({**os.environ, bt.WORLD: str(self.file), "HOME": str(self.at / "home"), run_ahead.SETTING: "2"})
        for name in (gpu_gate.ENV_ALLOW, gpu_gate.ENV_PASSED, gpu_gate.ENV_TEST):
            self.env.pop(name, None)
        side = {k: self.env[k] for k in (bt.WORLD, "HOME", "CUDA_VISIBLE_DEVICES", run_ahead.SETTING)}
        self.env |= {"LINE_HOLD": str(self.marker), "G": str(line.base), "LINE_NAME": "A", "NAME": "TY", "LINKS_N": "3", "DAYS": "2", "CACHE": "4096", "CARD_MIB": "32607", "T": str(ROOT),
                     "T_SHA": vp_tiny.REVISION["sha"], "CPU_PY": sys.executable, "PY": sys.executable, "BANK": str(here_bank), "VSC": str(line.w.at / "VSC"), "FORK": str(line.w.run),
                     "DECISION": str(self.at / "decision.json"), "PROGRAMS": "none", "SUPERVISOR": made["supervisor"], "SIDE_ENV": json.dumps(side), "ENDS_GIB": "1", "MINUTES": "60"}
        self.marker.touch()

    def begins(self, do: str = "run", out: str = "run-1", **more: str) -> subprocess.Popen:
        env = {**self.env, **more}
        was = subprocess.run([sys.executable, "-IB", str(self.kit / "proofs.py"), "mark"], env=env, capture_output=True, text=True, check=True).stdout.strip()
        self.out = self.kit / out
        self.out.mkdir()
        self.words = self.kit / f"{out}.log"
        with self.words.open("ab") as to:
            return subprocess.Popen([sys.executable, "-IB", str(self.kit / "proofs.py"), do, "--out", str(self.out), "--was", was], env=env, stdin=subprocess.DEVNULL, stdout=to, stderr=subprocess.STDOUT,
                                    start_new_session=True)

    def ends(self, p: subprocess.Popen, seconds: float = MOST_S) -> tuple[int, str]:
        """Its exit code and its last line. Nothing of it lives then."""
        try:
            code = p.wait(seconds)
            assert not self.lives(), self.words.read_text()[-4000:]
            return code, self.words.read_text().splitlines()[-1]
        finally:
            if p.returncode is None or self.lives():
                for pid in sorted(gpu_gate.descendants({p.pid, *self.lives()}, gpu_gate.process_table(Path("/proc")))):
                    try:
                        os.kill(pid, 9)
                    except ProcessLookupError:
                        pass
                p.wait()

    def lives(self) -> list[int]:
        """The processes that name this try's folder, or work in it."""
        found = []
        for p in Path("/proc").glob("[0-9]*"):
            try:
                if int(p.name) != os.getpid() and (str(self.out).encode() in (p / "cmdline").read_bytes() or os.readlink(p / "cwd").startswith(str(self.out))):
                    found.append(int(p.name))
            except OSError:
                continue
        return found

    def until(self, there: Callable[[], Any], p: subprocess.Popen) -> None:
        deadline = time.monotonic() + MOST_S
        while not there():
            assert p.poll() is None, self.words.read_text()[-4000:]
            assert time.monotonic() < deadline
            time.sleep(0.05)


def _all(folder: Path) -> dict[str, tuple[int, int, str]]:
    return {str(q.relative_to(folder)): (q.stat().st_ino, q.stat().st_mtime_ns, sha(q)) for q in sorted(folder.rglob("*")) if q.is_file() and not q.is_symlink()}


@pytest.fixture
def kit(tmp_path, vp, line) -> Kit:
    return Kit(tmp_path / "t", vp, line)


def test_from_the_start_to_the_word(kit):
    before = _all(kit.line.w.run)
    code, last = kit.ends(kit.begins())
    text = kit.words.read_text()
    assert (code, last[20:]) == (0, "PASS: all three proofs"), text[-5000:]
    assert _all(kit.line.w.run) == before
    v = read(kit.kit / "verdict.json")
    assert (v["word"], v["pin"], v["generation"], sorted(v["proofs"])) == ("PASS", vp_tiny.REVISION["sha"], kit.line.base, ["1", "2", "3"])
    known, one, two = (read(kit.out / f"{x}.json") for x in ("known", "one", "two"))
    assert (one["games_sha256"], one["digest"], one["openings"], one["calls"]) == tuple(known[k] for k in ("games_sha256", "digest", "openings", "calls"))
    assert two["openings"] == one["openings"]
    assert two["leaves"] > two["hits"] > 0
    assert 0 < one["last_record"] - one["first_move"] < one["collect_seconds"] + 5
    side, linked, block = (read(kit.out / f"{x}.json") for x in ("side", "linked", "block"))
    run, loop = Path(side["run"]), kit.line.w.run / "A/loop"
    assert (run.parent, run.name[:5], side["base"]) == (kit.out / "links", "TY-01", kit.line.base)
    assert linked
    assert all(int(x.split("/gen_")[1][:4]) < side["base"] and Path(x).stat().st_ino == (run / "A/loop" / Path(x).relative_to(loop)).stat().st_ino for x in linked)
    newest = f"gen_{side['base']:04d}"
    copied = [q for q in (run / "A/loop" / newest).rglob("*") if q.is_file()]
    assert copied
    assert all(q.stat().st_nlink == 1 for q in copied)
    assert [(r["generation"], r["plays"], r["place"][1]) for r in block["rows"]] == [(side["base"] + i, i, i - 1) for i in (1, 2, 3)]
    assert all((p["left"], p["hits"] > 0) == (0, True) for r in block["rows"] for p in r["players"])
    assert not (kit.out / "two-b.json").exists()
    assert not (run / f"A/loop/gen_{side['base'] + 4:04d}/phase.json").exists()


def test_other_games_end_it_at_the_first_proof(kit):
    """The player of the kit's copy plays other openings. Nothing after the first proof is played, and the answer stays. Then the question why."""
    text, asked = (kit.kit / "cells.py").read_text(), "settings = replace(recorded, "
    assert asked in text
    (kit.kit / "cells.py").write_text(text.replace(asked, asked + "seed=recorded.seed + 1, "))
    code, last = kit.ends(kit.begins())
    assert code == 1
    assert last[20:].startswith("FAIL: proof 1: other than the line's own generation: "), kit.words.read_text()[-3000:]
    assert read(kit.kit / "verdict.json")["word"] == "FAIL"
    assert not any((kit.out / x).exists() for x in ("two", "links", "side.json"))
    code, last = kit.ends(kit.begins("why", "run-2"))
    assert code == 0
    assert last.endswith("WHY: without drop_unread the games and rows are other ones, too: it is the pin")


def test_somebody_wants_the_card(kit):
    """In the first cell, while it plays, and in the block, while one generation learns and the next one plays. Neither is an answer, and nothing lives on."""
    p = kit.begins()
    kit.until(lambda: "stamp collect_first_move" in (kit.out / "logs/one.log").read_text() if (kit.out / "logs/one.log").exists() else False, p)
    os.utime(kit.marker)
    began = time.monotonic()
    code, last = kit.ends(p, 120)
    assert time.monotonic() - began < 30
    assert (code, last[20:]) == (3, "NO ANSWER: LINE-HOLD was touched or taken away: somebody wants the card")
    p = kit.begins(out="run-2")
    kit.until(lambda: list(kit.out.glob(f"links/TY-01-*/A/loop/gen_{kit.line.base + 2:04d}")), p)
    kit.marker.unlink()
    code, last = kit.ends(p, 180)
    assert (code, last[20:]) == (3, "NO ANSWER: proof 3: LINE-HOLD was touched or taken away: somebody wants the card"), kit.words.read_text()[-3000:]
    assert not (kit.kit / "verdict.json").exists()


@pytest.mark.parametrize(("why", "more"), [("the time is over", {"MINUTES": "0.02"}), ("only ", {"ENDS_GIB": "1000000"}), ("layout ended with 1: ", {"G": "1"})])
def test_what_else_is_no_answer(kit, why, more):
    code, last = kit.ends(kit.begins(**more), 300)
    assert code == 3
    assert last[20:].startswith(f"NO ANSWER: {why}")
    assert not (kit.kit / "verdict.json").exists()
