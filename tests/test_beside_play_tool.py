"""The tool of the test on the card (docs/experiments/2026-12-26-beside-play-whole-set.md): it opens two links of a tiny line, drives them by the program's own command through
their identity checks and two pairs of cells, and reads them. Supervisors, conductors and jobs are real processes (tests/block_tiny.py); the card is a file.

The rule of the word and the refusals before a launch are tested one by one, on made-up numbers."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from chess_anti_engine.utils import gpu_gate
from scripts import rl_run_block, run_ahead, run_chain, run_checks, run_table
from scripts.tied_prepare import read, sha, write
from tests import block_tiny as bt
from tests import run_tiny as rt
from tests import vp_tiny
from tests._child_env import gpu_free_env
from tests.test_catch_up_record import _load
from tests.test_run_block_line import vp as vp

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/experiments/source/2026-12-26-beside-play-whole-set/besideplay.py.txt"
OPENER = '''import sys
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader

sys.path.insert(0, {root!r})
if sys.argv[1] in ("opens", "parent"):
    from tests import block_tiny

    block_tiny.stand_in()
    from scripts import tied_control

    tied_control.native_inventory = lambda root: {{}}  # the test's checkout has the extensions of one Python only
loader = SourceFileLoader("besideplay", {tool!r})
tool = module_from_spec(spec_from_loader("besideplay", loader))
loader.exec_module(tool)
tool.PAIR, tool.LEAST, tool.MOST = {{"new": 2, "today": 2}}, 2, 2
tool.check = lambda a: print("ready: run-1" if a.launch else "nothing is in the way") or 0  # tested by itself
sys.exit(tool.main())
'''
MOST_S = 900.0


@pytest.fixture(scope="module")
def bp() -> Any:
    return _load("besideplay", SOURCE)


class Test:
    """Two links that the tool has opened, each of five generations after the sealed tiny VP run. Two pairs of cells, of two generations each, need four."""

    __test__ = False

    def __init__(self, at: Path, vp: SimpleNamespace, dry: bool = False, kit: bool = False, new: str = "BW") -> None:
        """``dry``: only the claim's checks. ``kit``: opened by the bank's prepare.sh. ``new``: the table of the new setting."""
        self.at, self.out, self.since, self.table = at.resolve(), at.resolve() / "run-1", 0, ""
        self.kit = self.at
        chain = rt.a_chain(vp.probe, n=5)
        block = {"generations": 2, "lanes": 1, "players_ahead": True, **({"older_net": True, "trainer_first": True} if new == "BW" else {})}
        chain = rt.changed({**chain, "run_change": {"collect_procs": 2}}, ("lines", "A", "limits", "measured_at", "line", "collect_procs"), 2)  # one player with the loaded net is its job
        tables = {"TW": {**chain, "name": "TW"}, new: {**chain, "name": new, "block": block, "seal_beside_ends": True}}
        bank, vsc, here = self.at / "bank", self.at / "VSC", self.at / "programs"
        for d in (bank / "openings", vsc, here, self.at / "home", self.at / "compiled/triton/kernel"):
            d.mkdir(parents=True)
        (vsc / "end.json").write_text("{}")
        (bank / "openings/next.jsonl").write_text(rt.BOOK)
        (bank / "openings/theirs.jsonl").write_text(rt.THEIRS)
        write(self.at / "decision.json", {})
        write(self.at / "like.json", {"bank": str(bank), "gpu_python": sys.executable, "vsc": str(vsc)})
        write(self.at / "compiled/triton/kernel/__grp__a.json", {"child_paths": {"a.so": "/the/line's/own/a.so"}})
        self.file, self.card, self.hold = here / "world.json", here / "card.json", self.at / "LO-HOLD"
        self.hold.touch()
        bt.shows(self.card)
        self.reads = here / "nvml.json"  # what the driver reads, which asks the card by itself
        write(self.reads, {"memory.used": 9000, "utilization.gpu": 90})
        programs = bt.programs(here, supervisor=("stand_in", "walks"), conductor=("card", "holds"), job=("stand_in", "plays"))
        said = {"next_main_line": "A", "owner_decides": [], "unread_arms": [], "openings": ["openings/theirs.jsonl", sha(bank / "openings/theirs.jsonl")]}
        self.file.write_text(json.dumps({"top": os.getpid(), "tables": tables, "probe": vp.probe, "n": dict(vp_tiny.N), "said": said, "vsc_end": sha(vsc / "end.json"),
                                         "programs": programs, "kills": []}))
        self.tool = here / "besideplay.py"
        shutil.copyfile(SOURCE, self.tool)
        opener = here / "opener.py"
        opener.write_text(OPENER.format(root=str(ROOT), tool=str(self.tool)))
        self.env = {**os.environ, bt.WORLD: str(self.file), "HOME": str(self.at / "home"), "CUDA_VISIBLE_DEVICES": "", "PYTORCH_NVML_BASED_CUDA_CHECK": "1", run_ahead.SETTING: "2"}
        for name in (gpu_gate.ENV_ALLOW, gpu_gate.ENV_PASSED, gpu_gate.ENV_TEST):
            self.env.pop(name, None)
        bank_ = self.at / "kit" if kit else self.at  # the test's own folder
        env = {"PIN": ROOT, "PIN_SHA": vp_tiny.REVISION["sha"], "LIKE": self.at / "like.json", "DECISION": self.at / "decision.json", "CPU": sys.executable, "PYTHONS": "", "LINE_HOLD": self.hold,
               "SET": new, "LINKS": self.at / "links"}
        if kit:
            self.kit, self.out = bank_, bank_ / "run-1"
            (self.kit / "scripts").mkdir(parents=True)
            for name in ("parent.sh", "prepare.sh", "launch.sh"):
                shutil.copyfile(SOURCE.with_name(f"{name}.txt"), self.kit / name)
            opener.replace(self.kit / "scripts/besideplay.py")
            (self.kit / "inputs").mkdir()
        (bank_ / "pin.env").write_text("".join(f"{k}={x}\n" for k, x in env.items()))
        named = {"PARENT": str(vp.run), "END_SHA": sha(vp.run / "end.json"), "PROGRAMS": str(self.at / "compiled")}
        if kit:
            onward = _next_link(self.at / "LO-04", vp.run, self.at / "compiled")
            (self.at / "links").mkdir()
            for link in (vp.run, onward):
                (self.at / "links" / link.name).symlink_to(link)
            self.names = subprocess.run(["bash", str(self.kit / "parent.sh")], env=gpu_free_env(self.env), capture_output=True, text=True, timeout=MOST_S, check=False)
            assert self.names.returncode == 0, self.names.stdout[-3000:] + self.names.stderr[-3000:]
            wrote = read_env(self.kit / "parent.env")
            assert len(wrote.pop("PROGRAMS_TREE")) == 64
            assert wrote == {**named, "LINE": str(onward / "A/loop"), "PROGRAMS": str(self.kit / "inputs/programs")}
            assert (self.kit / "inputs/programs/triton/kernel/__grp__a.json").read_bytes() == (self.at / "compiled/triton/kernel/__grp__a.json").read_bytes()
            assert (self.kit / "PARENT-SUMS").read_text() == "".join(f"{sha(self.kit / x)}  {x}\n" for x in ("parent.env", "inputs/parent-files.txt"))
            command = ["bash", str(self.kit / "prepare.sh")]
        else:
            (bank_ / "parent.env").write_text("".join(f"{k}={x}\n" for k, x in named.items()))
            command = [sys.executable, "-B", str(opener), "opens", "--bank", str(bank_), "--out", str(self.out), *(["--dry"] if dry else [])]
        self.said = subprocess.run(command, env=gpu_free_env(self.env), capture_output=True, text=True, timeout=MOST_S, check=False)
        assert self.said.returncode == 0, self.said.stdout[-3000:] + self.said.stderr[-3000:]
        if not dry:
            plan = read(self.out / "plan.json")
            keep = {bt.WORLD, "HOME", "CUDA_VISIBLE_DEVICES", "PYTORCH_NVML_BASED_CUDA_CHECK", run_ahead.SETTING}
            for side in plan["sides"].values():
                side["env"] = {k: self.env[k] for k in keep}
            self.changes(sides=plan["sides"], card=str(self.reads))
            self.runs = {name: Path(side["run"]) for name, side in plan["sides"].items()}
            self.base = plan["sides"]["today"]["base"]

    def changes(self, **more: Any) -> None:
        plan = read(self.out / "plan.json")
        (self.out / "plan.json").unlink()
        write(self.out / "plan.json", {**plan, **more})

    def begins(self, minutes: float = 60) -> subprocess.Popen:
        self.since = time.time_ns()
        with (self.at / "driver.txt").open("ab") as to:
            return subprocess.Popen([sys.executable, "-B", str(self.tool), "run", "--out", str(self.out), "--since", str(self.since), "--minutes", str(minutes)],
                                    env=gpu_free_env(self.env), stdin=subprocess.DEVNULL, stdout=to, stderr=subprocess.STDOUT, start_new_session=True)

    def until(self, there: Callable[[], bool], driver: subprocess.Popen) -> None:
        deadline = time.monotonic() + MOST_S
        while not there():
            if driver.poll() is not None or time.monotonic() > deadline:
                self.kills(driver)
                raise AssertionError(self.words())
            time.sleep(0.02)

    def ends(self, driver: subprocess.Popen) -> int:
        """Its exit code. Nothing of either run lives then."""
        try:
            code = driver.wait(MOST_S)
            left = [p for r in self.runs.values() for p in bt.left(r)]
        finally:
            self.kills(driver)
        assert not left
        return code

    def kills(self, driver: subprocess.Popen) -> None:
        """Whatever a failed test has left. Nothing, if the driver did its work."""
        table = gpu_gate.process_table(Path("/proc"))
        for pid in sorted(gpu_gate.descendants({driver.pid, *(p for r in self.runs.values() for p in bt.left(r))}, table)):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        driver.wait()

    def words(self) -> str:
        return "\n".join(p.read_text()[-3000:] for p in (self.at / "driver.txt", self.out / "today.txt", self.out / "new.txt") if p.exists())

    def met(self, name: str) -> Path:
        return self.file.with_name(f"met-{name}")

    def reading(self, **more: Any) -> dict:
        done = subprocess.run([sys.executable, "-B", str(self.tool), "read", "--out", str(self.out)], env=gpu_free_env({**self.env, "PYTHONPATH": str(ROOT)}), capture_output=True, text=True,
                              check=False, **more)
        assert done.returncode == 0, done.stderr[-3000:]
        self.table = done.stdout
        return read(self.out / "decision.json")


def _next_link(at: Path, parent: Path, programs: Path, base: int = 1) -> Path:
    """What the tool reads of the link with which the line went on: where from, its first sealed generation, and its programs."""
    (at / f"A/loop/gen_{base + 1:04d}").mkdir(parents=True)
    write(at / "start.json", {"parent": {"run": str(parent), "end_sha256": sha(parent / "end.json")}, "bases": {"A": base}})
    write(at / f"A/loop/gen_{base + 1:04d}/phase.json", {})
    shutil.copytree(programs, at / "A/loop/forward-cache")
    write(at / "A/loop/forward-cache/filled.json", {"key": {}})
    return at


def read_env(path: Path) -> dict[str, str]:
    return dict(x.split("=", 1) for x in path.read_text().splitlines())


@pytest.fixture
def opened(tmp_path, vp) -> Iterator[Test]:
    t = Test(tmp_path / "t", vp) if (tmp_path / "t").mkdir() is None else None
    assert t is not None
    yield t
    assert not [p for r in t.runs.values() for p in bt.left(r)]


# ── The whole way ──────────────────────────────────────────────────────────


def test_two_pairs_and_a_card_that_answers_late(opened, bp):
    """The driver's own readings take six seconds from the beginning. From the first generation's play on the program's readings hang too: nobody can say whether there is room
    for players beside its learn step, so the second one's do not play early, the block is over, and nothing is stopped."""
    t = opened
    sealed = t.runs["new"] / "A/loop/forward-cache/triton/kernel/__grp__a.json"
    assert read(sealed) == {"child_paths": {"a.so": str(sealed.with_name("a.so"))}}
    write_over(t.reads, {"memory.used": 9000, "utilization.gpu": 90, "slow_s": 6})
    t.file.write_text(json.dumps({**read(t.file), "meets": {str(t.base + 1): "hangs"}, "meets_at": "collect_started"}))  # its play waits, so that nothing is sealed before that
    driver = t.begins()
    t.until(lambda: any("RUN_GPU" in p.read_text() for p in (t.runs["new"] / "jobs").glob(f"A-{t.base + 1}_*.log")), driver)
    bt.shows(t.card, hangs=1)
    t.met("hangs").touch()
    t.until(lambda: "the block is over after 1 of" in (t.out / "new.txt").read_text(), driver)
    time.sleep(2)
    bt.shows(t.card)
    assert t.ends(driver) == 0, t.words()
    assert read(t.out / "stopped.json") == {"why": None}
    d = t.reading()
    steps = [json.loads(x)["event"] for x in (t.out / "events.jsonl").read_text().splitlines() if '"step ' in x]
    assert [x.partition(": its")[0] for x in steps] == ["step 1, new", "step 2, today", "step 3, new", "step 4, today", "step 5, new", "step 6, today"]
    assert [x.split()[-3] for x in steps] == ["I", "I", f"A-{t.base + 2}", f"A-{t.base + 2}", f"A-{t.base + 4}", f"A-{t.base + 4}"]
    assert [c["generations"] for c in d["cells"]] == [[t.base + 1, t.base + 2]] * 2 + [[t.base + 3, t.base + 4]] * 2
    assert [(c["pair"], c["side"]) for c in d["cells"]] == [(0, "new"), (0, "today"), (1, "new"), (1, "today")]
    times = [x for c in d["cells"] for x in (c["begin"], c["end"])]
    assert all(b > a - 0.5 for a, b in pairwise(times)), times  # the driver hears of a check up to 0.05 s late, when the next job has begun already
    assert all(x > 0 for c in d["cells"] for x in (*c["each"], *c["cycles"]))
    assert [c["helped"] for c in d["cells"]] == [[False, False], [False, False], [False, True], [False, False]]
    assert d["data"]["wrong"] == []
    assert d["trouble"] == []
    (lost,) = d["lost"]
    assert (lost["generation"], lost["pair"]) == (t.base + 2, 0)
    assert bp.SLOW.search(lost["why"]), lost
    assert lost["seconds"] is None  # nothing was thrown away
    assert lost["others_gib"] > 0
    first, second = d["pairs"]
    today = [c["seconds"] for c in d["cells"] if c["side"] == "today"]
    assert first["today_s"] == today[0]
    assert second["today_s"] == pytest.approx(statistics.mean(today), abs=0.01)
    assert second["new_s"] == d["cells"][2]["cycles"][0] == d["cells"][2]["seconds"]
    assert today == [c["each"][1] for c in d["cells"] if c["side"] == "today"]
    assert d["verdict"] in ("THE WHOLE SET", "NOT WITH THE OLDER NET", "NOT DECIDED")
    hides = [p["hides"] * p["today_s"] for p in d["pairs"]]
    mine = [d["generations"]["today"][k]["hides_s"] for k in (1, 3)]  # of the generations that count
    assert hides == [pytest.approx(mine[0], abs=0.02), pytest.approx(statistics.mean(mine), abs=0.02)]
    assert d["level"] == pytest.approx(max(1.09, d["price"]["without_it"] / 0.98), abs=1e-4)
    assert d["price"]["pays_up_to"] == pytest.approx(1 - d["price"]["without_it"] / d["ratio"], abs=1e-3)
    assert "THE OLDER NET: without it this set would have given" in t.table
    assert "the same net plays the same games and gives the same rows in both settings: generation " + str(t.base + 1) in d["data"]["notes"]
    behind = [r.get("behind_the_trainer_s") for r in d["generations"]["new"]]
    assert behind[:3] == [None] * 3
    assert behind[3] > 0
    assert d["bounds"][0] <= d["ratio"] <= d["bounds"][1]
    assert d["card"]["slow"] == d["card"]["readings"] >= 2
    assert d["card"]["longest_s"] >= 6
    assert d["cells"][0]["silent"] > 0.3
    for c in d["cells"]:
        assert c["machine"]["own processors"] > 0.3, c["machine"]
        assert 0 <= c["machine"]["waits for a processor"] <= 1
    for name, rows in d["generations"].items():  # what the overlap hides is read off the program's own file, and today's wait off its log
        for row in rows:
            assert set(row["ends"]) == ({"seconds", "waited_seconds"} if name == "new" else {"seconds"}), row
            assert 0 <= row["ends"].get("waited_seconds", 0) <= row["ends"]["seconds"] + 0.1
            kept = t.out / "evidence" / t.runs[name].name / f"A/loop/gen_{row['generation']:04d}/collect/players_ended.json"
            assert kept.exists() is (name == "new")
    assert "their last record, and the job waited" in t.table
    assert "the last game, and the job waited for all of it" in t.table
    early = d["generations"]["new"][3]["since_the_seal"]
    assert "s after the first update of the trainer beside it" in t.table
    assert 0 < early["players ready"] <= early["first moves"] < early["played"], early
    row = d["generations"]["today"][1]
    assert row["trained_s"] > 0
    assert row["learn_s"] >= row["trainer_made_in_s"] >= 0
    assert set(d["loading"]["too_late"]) == {"1.10", "1.00"}
    assert "SLOW READING" in (t.at / "driver.txt").read_text()
    nets = {k: x["net_of"] for k, x in d["data"]["played"].items()}
    assert nets == {**{f"today {t.base + k}": t.base + k - 1 for k in range(1, 5)}, **{f"new {t.base + k}": t.base + max(k - 2, 0) for k in range(1, 5)}}
    for run in t.runs.values():
        assert not (run / "end.json").exists()
        assert not (run / "PAUSE").exists()
        assert (t.out / "evidence" / run.name / "start.json").exists()
        assert not (run.parent / f"{run.name[:2]}-HOLD").exists()
    assert f"{t.base + 1}-{t.base + 2}" in t.table

    # the same files, with one thing planted in each
    (log,) = (p for p in (t.runs["new"] / "jobs").glob(f"A-{t.base + 3}_*.log") if "stamp first_update" in p.read_text())
    wrote = log.read_text()
    log.write_text(re.sub(r"(stamp first_update generation=\d+ mono_ns=)(\d+)", lambda m: f"{m[1]}{int(m[2]) + 10**13}", wrote))  # as if nobody had waited for the trainer
    d = t.reading()
    assert (d["verdict"], len(d["trouble"])) == ("UNREAD", 1)
    assert "before the first update of the trainer beside them: trainer_first did not act" in d["trouble"][0]
    log.write_text(wrote)
    today = t.runs["today"] / "A/loop"
    t.changes(sealed=str(today))
    assert "in all 4 generations that both have" in t.reading()["data"]["notes"][1]
    theirs = t.at / "line"
    for k in range(1, 5):
        (theirs / f"gen_{t.base + k:04d}/collect").mkdir(parents=True)
        shutil.copyfile(today / f"gen_{t.base + k:04d}/collect/manifest.json", theirs / f"gen_{t.base + k:04d}/collect/manifest.json")
        write(theirs / f"gen_{t.base + k:04d}/phase.json", {})
    t.changes(sealed=str(theirs))

    def other(k: int) -> None:
        path = theirs / f"gen_{t.base + k:04d}/collect/manifest.json"
        said = read(path)
        said["outputs"]["games"]["sha256"] = "0" * 64
        write_over(path, said)

    other(2)
    d = t.reading()
    assert f"up to generation {t.base + 1}, and others from {t.base + 2} on" in d["data"]["notes"][1]
    assert d["data"]["wrong"] == []
    (theirs / f"gen_{t.base + 2:04d}/phase.json").unlink()  # the line has not sealed that one yet: what lies there is no answer
    assert "in all 3 generations that both have" in t.reading()["data"]["notes"][1]
    other(1)
    assert t.reading()["verdict"] == "NOT THE SAME DATA"
    (theirs / f"gen_{t.base + 1:04d}/phase.json").unlink()
    assert "nobody can say whether today's setting plays its games" in t.reading()["because"][0]
    t.changes(sealed="")
    games = t.runs["new"] / f"A/loop/gen_{t.base + 1:04d}/collect/games.jsonl"
    games.write_text(games.read_text() + "\n")
    d = t.reading()
    assert d["verdict"] == "NOT THE SAME DATA"
    assert "has other games or rows" in d["because"][0]
    games.write_text(games.read_text()[:-1])
    assert t.reading()["data"]["wrong"] == []
    rows = next(p for p in sorted((games.parent / "shards").rglob("*")) if p.is_dir() and p.name.startswith("shard_"))
    shutil.rmtree(rows)
    shutil.copytree(today / f"gen_{t.base + 2:04d}/collect" / rows.relative_to(games.parent), rows)  # the rows of another generation, beside the right games
    assert "has other games or rows" in " ".join(t.reading()["because"])


def test_the_set_without_the_older_net_by_the_same_tool(tmp_path, vp):
    """Table BV: nobody plays before his turn, every net is the newest one, and the players of each second generation have loaded ahead."""
    (tmp_path / "t").mkdir()
    t = Test(tmp_path / "t", vp, new="BV")
    assert t.runs["new"].name.startswith("BV-01-")
    driver = t.begins()
    assert t.ends(driver) == 0, t.words()
    d = t.reading()
    assert (d["lost"], d["trouble"], d["data"]["wrong"]) == ([], [], [])
    assert [c["helped"] for c in d["cells"]] == [[False, True], [False, False]] * 2
    assert {r["early_s"] for r in d["generations"]["new"]} == {None}
    assert {k: x["net_of"] for k, x in d["data"]["played"].items()} == {f"{side} {t.base + k}": t.base + k - 1 for side in ("new", "today") for k in range(1, 5)}
    assert (d["mark"], d["level"], d["price"]) == (1.04, 1.0, None)
    assert d["verdict"] in ("WITHOUT THE OLDER NET", "NOT WORTH A CHANGE", "NOT DECIDED")
    assert set(d["loading"]["too_late"]) == {"1.04", "1.00"}
    assert "the set without the older net" in t.table
    assert t.table.count("loaded ahead in ") == 2
    assert "THE OLDER NET: " not in t.table  # its price: there is none
    for row in d["generations"]["new"]:
        assert set(row["ends"]) == {"seconds", "waited_seconds"}
    every = ", ".join(str(t.base + k) for k in range(1, 5))
    assert d["data"]["notes"] == [f"the same net plays the same games and gives the same rows in both settings: generations {every}"]
    games = t.runs["new"] / f"A/loop/gen_{t.base + 3:04d}/collect/games.jsonl"
    games.write_text(games.read_text() + "\n")
    d = t.reading()
    assert (d["verdict"], d["because"]) == ("NOT THE SAME DATA", [f"generation {t.base + 3} is played by the same net in both settings, and has other games or rows"])


def write_over(path: Path, said: dict) -> None:
    new = path.with_name(path.name + ".new")
    new.write_text(json.dumps(said))
    new.replace(path)


def _takes_the_card(t: Test) -> None:
    os.utime(t.hold)


def _gives_it_back(t: Test) -> None:
    t.hold.unlink()


def _holds_the_bank(t: Test) -> None:
    (t.at / "HOLD").touch()


@pytest.mark.parametrize(("does", "why"), [(_takes_the_card, "play.sh"), (_gives_it_back, "the line has the card back"), (_holds_the_bank, "HOLD was laid")])
def test_the_card_is_free_at_once(opened, does, why):
    """While one generation learns and the next one plays."""
    t = opened
    driver = t.begins()
    t.until(lambda: t.met(f"{t.base + 2}-plays").exists(), driver)
    does(t)
    began = time.monotonic()
    assert t.ends(driver) == 1
    assert time.monotonic() - began < 60
    assert why in read(t.out / "stopped.json")["why"]
    d = t.reading()
    assert d["verdict"] == "UNREAD"
    assert why in d["because"][0]
    done = subprocess.run([sys.executable, "-B", str(t.tool), "ended", "--out", str(t.out), "--driver", str(driver.pid), "--since", str(t.since)],
                          env=gpu_free_env({**t.env, "PYTHONPATH": str(ROOT)}), capture_output=True, text=True, timeout=MOST_S, check=True).stdout
    assert "run-1 == UNREAD" in done
    assert done.splitlines()[-1].strip().startswith("rm ")
    assert ("gap.sh close" in done) is (does is _holds_the_bank)
    assert ("back.sh" in done) is (does is _takes_the_card)


def _said(cmdline: Path) -> bytes:
    try:
        return cmdline.read_bytes()
    except OSError:
        return b""


def test_another_job_the_time_and_a_driver_that_is_killed(opened, bp):
    """The driver is killed before its supervisor has given a job: that one names no run on its command line, and nobody else would ever end it."""
    t = opened
    with Path(bt.DEVICE).open("w") as device:
        other = subprocess.Popen(["sleep", "3600"], cwd=t.at, env={}, stdout=device)
    try:
        t.file.write_text(json.dumps({**read(t.file), "foreign": other.pid}))
        assert t.ends(t.begins()) == 1
        assert "another job is on the card" in read(t.out / "stopped.json")["why"]
    finally:
        other.kill()
        other.wait()
    t.file.write_text(json.dumps({**read(t.file), "foreign": None}))
    assert t.ends(t.begins()) == 1  # a launch is not begun twice in one folder
    assert "FileExistsError" in t.words()

    def anew() -> None:
        """As no real launch does: the same two links once more."""
        (t.out / "began").unlink()
        for run in t.runs.values():
            (run / "PAUSE").unlink(missing_ok=True)

    anew()
    assert t.ends(t.begins(minutes=0.05)) == 1
    assert "can no longer end inside its 0.05 minutes" in read(t.out / "stopped.json")["why"]
    anew()
    driver = t.begins()
    new = read(t.out / "plan.json")["sides"]["new"]

    def supervisor() -> bool:
        return any(new["permit"].encode() in _said(p) for p in Path("/proc").glob("[0-9]*/cmdline"))

    t.until(supervisor, driver)
    driver.kill()
    driver.wait()
    done = subprocess.run([sys.executable, "-B", str(t.tool), "ended", "--out", str(t.out), "--driver", str(driver.pid), "--since", str(t.since)],
                          env=gpu_free_env({**t.env, "PYTHONPATH": str(ROOT)}), capture_output=True, text=True, timeout=MOST_S, check=True).stdout
    assert "the driver left processes of BW-01-" in done
    assert "did not end after" not in done
    assert "NOT FREE" not in done
    assert "run-1 == UNREAD" in done
    assert not supervisor()
    assert not bp.works_in(new)
    assert (t.runs["new"] / "PAUSE").exists()
    assert not list(t.runs["new"].glob("jobs/A-*"))  # it did not simply play on


def test_the_banks_own_commands(tmp_path, vp):
    """prepare.sh, launch.sh, the owner's play.sh in the middle of it, and the last lines of the log."""
    (tmp_path / "t").mkdir()
    t = Test(tmp_path / "t", vp, kit=True)

    def gives(name: str, code: int, **more: str) -> str:
        done = subprocess.run(["bash", str(t.kit / name)], env=gpu_free_env({**t.env, **more}), capture_output=True, text=True, timeout=MOST_S, check=False)
        assert done.returncode == code, done.stdout + done.stderr
        return done.stdout

    log = t.kit / "run.log"
    try:
        assert "takes no names" in subprocess.run(["bash", str(t.kit / "parent.sh"), "a"], env=gpu_free_env(t.env), capture_output=True, text=True, timeout=MOST_S, check=False).stdout
        assert "run-1 is ready and unused" in gives("prepare.sh", 0)
        sealed = (t.kit / "pin.env").read_text()
        (t.kit / "pin.env").write_text(sealed.replace("SET=BW", "SET=BV"))
        assert f"another parent or another set than those named now. Delete it, then give this again:  rm -r {t.out}" in gives("prepare.sh", 1)
        (t.kit / "pin.env").write_text(sealed)
        named = (t.kit / "parent.env").read_text()
        (t.kit / "parent.env").write_text(re.sub("END_SHA=.*", f"END_SHA={'0' * 64}", named))
        assert f"rm -r {t.out}" in gives("prepare.sh", 1)
        (t.kit / "parent.env").write_text(named)
        listed = {x.split(" ", 1)[1] for x in (t.kit / "inputs/parent-files.txt").read_text().splitlines() if " A/" in x}  # this parent has other lines, too
        for r in t.runs.values():
            copied = {str(p.relative_to(r)) for p in (r / "A/loop").rglob("*") if p.is_file() and "forward-cache" not in p.parts}  # what a start compares with the parent
            assert listed - copied == {f"A/loop/gen_{t.base:04d}/phase.json"}  # the claim reads it
            assert copied <= listed
        assert f"run --out {t.out} --since " in gives("launch.sh", 0, DRY="1")
        for wrong in ({"MINUTES": "101"}, {"MINUTES": "x"}, {"DRY": "yes"}):
            assert "nothing done" in gives("launch.sh", 1, **wrong)
        assert not (t.out / "began").exists()
        assert not log.exists()
        assert "started, pid" in gives("launch.sh", 0)
        assert "is running" in gives("launch.sh", 1)
        assert "is running" in gives("prepare.sh", 1)
        deadline = time.monotonic() + MOST_S
        while not t.met(f"{t.base + 2}-plays").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        os.utime(t.hold)
        while "== UNREAD" not in log.read_text() and time.monotonic() < deadline:
            time.sleep(0.2)
        time.sleep(1)
        said = log.read_text()
        assert said.index("THE DRIVER HAS ENDED") < said.index("run-1 == UNREAD") < said.index(f"rm -r {t.out}/links") < said.rindex("back.sh") < said.rindex("CPU-QUIET")
        assert said.splitlines()[-1] == f"    rm {t.at}/CPU-QUIET"
        assert not [p for r in t.runs.values() for p in bt.left(r)]
    finally:
        with contextlib.suppress(FileNotFoundError, ProcessLookupError):
            driver = int((t.kit / "run.pid").read_text())
            if str(t.kit).encode() in Path(f"/proc/{driver}/cmdline").read_bytes():
                os.kill(driver, signal.SIGTERM)


def test_the_claims_checks_alone_write_nothing(tmp_path, vp):
    (tmp_path / "t").mkdir()
    t = Test(tmp_path / "t", vp, dry=True)
    assert t.said.stdout.count("the claim's checks accept the permit") == 2
    assert t.said.stdout.count("claim needs ") == 2
    assert not [p for p in (t.out / "links").iterdir() if p.is_dir()]
    assert not list(t.out.rglob("*.used"))
    assert not (t.out / "plan.json").exists()


# ── The word ───────────────────────────────────────────────────────────────


def _facts(*q: float, **more: Any) -> dict:
    """What the word is made of. ``q``: a cycle of the new setting divided by a generation of today's, for every pair."""
    q = q or (0.79, 0.77, 0.81)
    lost = [x["pair"] for x in more.get("lost", [])]
    cells = [{"pair": i, "side": side, "seconds": 250.0, "readings": 800, "card_full_mib": 15000, "helped": [False] * (1 + min(2, lost.count(i))) + [True] * (2 - min(2, lost.count(i)))}
             for i in range(len(q)) for side in ("new", "today")]
    pairs = [{"pair": i, "q": x, "hides": 1.7 / 253} for i, x in enumerate(q)]  # the ends of a quiet hour
    return {"set": "BW", "stopped": None, "least": 3, "cells": cells, "pairs": pairs, "data": {"wrong": []}, "lost": [], "trouble": [], **more}


SMI = "it could not be started ahead: TimeoutExpired: Command '['nvidia-smi']' timed out after 20 seconds"
FULL = "17000 of the card's 32607 MiB are in use, and the players and the learn step may take 15000"
PLAN = "it was played by another plan"
OVER, HOLDS = "the block is over after 1 of at most 4 generations:", "a process holds the GPU device: pid 7 via fd 3:"
# What the gate said to two jobs of the line, A-859 and A-652: a desktop at 10%, and nobody who could be named. The third is made up from the gate's own form.
SHARING = "gpu_gate: rl_run_phase: note: sharing is allowed by ~/chess-artifacts/operations/GPU_SHARING_ALLOWED of 2026-12-22\n"
A_859 = SHARING + ("gpu_gate: rl_run_phase: note: memory.used 3624 MiB, ceiling 4608 MiB (~/chess-artifacts/operations/GPU_IDLE_BASELINE idle_mib=4096 + 512); utilisation 10 % at sample 4/5; "
                   "process scan: 96 same-uid processes, no GPU job; free 28571 MiB, needs 15720 MiB; the card is in use now; by whom cannot be told\ngpu_gate: rl_run_phase: OK shared")
A_652 = SHARING + ("gpu_gate: rl_run_phase: note: memory.used 3833 MiB, ceiling 4608 MiB (~/chess-artifacts/operations/GPU_IDLE_BASELINE idle_mib=4096 + 512); utilisation 10 % at sample 5/5; "
                   "process scan: 124 same-uid processes, no GPU job; free 28357 MiB, needs 25828 MiB; the card is in use now; by whom cannot be told\ngpu_gate: rl_run_phase: OK shared")
NAMED = "pid 7 holds the GPU device via fd 3: python3 train.py"
WITH = A_859.replace("gpu_gate: rl_run_phase: note: memory", f"gpu_gate: rl_run_phase: note: shared with: {NAMED}\ngpu_gate: rl_run_phase: note: memory")
MEMORY = "39 GiB of the machine's memory are free, and 51 are wanted"
ENDED = "only 11 GiB of the machine's memory are free, and the supervisor starts no job with less than 20"
GOOD, BAD = "THE WHOLE SET", "NOT WITH THE OLDER NET"
LATE = "its turn came before the first update of the trainer beside it was heard of"


def _lost(why: str, *pairs: int, gib: float = 3.0) -> dict:
    return {"lost": [{"generation": 1097 + 3 * k, "pair": k, "why": why, "others_gib": gib} for k in pairs or (0,)]}


@pytest.mark.parametrize(("q", "facts", "word"), [
    ((), {}, GOOD), ((0.79, 0.77, 0.81, 0.78), {}, GOOD), ((0.79, 0.77), {}, "UNREAD"), ((0.95, 0.97, 0.96), {}, BAD), ((1.05, 1.02, 1.1), {}, BAD),
    ((0.6, 0.9, 1.1), {}, "NOT DECIDED"), ((0.895, 0.9, 0.905), {}, GOOD), ((0.88, 0.9, 0.92), {}, "NOT DECIDED"), ((0.9, 0.9, 0.9), {}, GOOD), ((0.902, 0.902, 0.902), {}, BAD),
    ((0.8, 0.88, 0.96), {}, "NOT DECIDED"),
    ((), _lost(SMI), GOOD), ((0.95, 0.97, 0.96), _lost(SMI, 0, 1, 2), BAD), ((), _lost(FULL), GOOD), ((), _lost(FULL, 0, 2), "DOES NOT FIT"), ((), _lost(MEMORY, 0, 2), "DOES NOT FIT"), ((0.79, 0.77), _lost(FULL, 0, 1), "UNREAD"),
    ((), _lost(MEMORY, 3, 4, gib=37.0), GOOD),  # those pairs are left out before (pairs_of), and here three others stand
    ((), _lost(LATE, 0, 1), GOOD), ((), _lost(LATE, 0, 1, 2), "NOT DECIDED"), ((0.79, 0.77, 0.81, 0.78), _lost(LATE, 0, 1, 2), GOOD), ((0.95, 0.97, 0.96), _lost(LATE), BAD), ((0.901, 0.901, 0.901), {}, BAD), ((0.888, 0.9, 0.912), {}, "NOT DECIDED"),
    ((0.6, 0.6, 0.6), {"set": "BV"}, "WITHOUT THE OLDER NET"), ((0.94, 0.95, 0.945), {"set": "BV"}, "WITHOUT THE OLDER NET"), ((0.88, 0.945, 1.01), {"set": "BV"}, "NOT DECIDED"),
    ((0.97, 0.98, 0.975), {"set": "BV"}, "NOT WORTH A CHANGE"), ((0.94, 0.95, 0.945), {"set": "BV", **_lost(SMI, 0, 1, 2)}, "NOT DECIDED"),
    ((), _lost(PLAN), "NOT THE SAME DATA"), ((), _lost("it was started ahead and ended with 1"), "UNREAD"),
    ((), {"stopped": "somebody took the card with the line's play.sh"}, GOOD), ((0.79, 0.77), {"stopped": "somebody took the card with the line's play.sh"}, "UNREAD"),
    ((), {"stopped": "HOLD was laid into the bank"}, "UNREAD"), ((), {"stopped": "the 100 minutes are over"}, GOOD), ((0.79, 0.77), {"stopped": "the 100 minutes are over"}, "UNREAD"),
    ((), {"stopped": "the plan can no longer end inside its 100 minutes: at the present pace 3 pairs need 90 more, and 80 are left"}, "UNREAD"),
    ((), {"trouble": ["new 1097: a job failed or was broken off"]}, "UNREAD"), ((), {"trouble": ["x"], **_lost(FULL, 0, 1)}, "UNREAD"),
    ((), _lost(f"{OVER} {rl_run_block.looks({'block': {'generations': 3}}, 1, 'OK shared')[0]}"), GOOD), ((), _lost(f"{OVER} {HOLDS} nvidia-smi --query-gpu=memory.used"), GOOD),
    ((), _lost(f"{OVER} {HOLDS} python3 train.py"), "UNREAD"), ((), {"stopped": "signal 15", "data": {"wrong": ["another net"]}}, "NOT THE SAME DATA")])
def test_the_rule_of_the_word(bp, q, facts, word):
    d = bp.word(_facts(*q, **facts))
    assert d["verdict"] == word, d
    assert bp.FOLLOWS[word]
    assert ("closes nothing" in " ".join(d["because"])) is (word == BAD and "lost" in facts)
    if word == GOOD:  # a pass says how much early play there was, and why some was lost
        assert "early play took place in" in d["because"][0]
        assert ("early play was lost" in " ".join(d["because"][1:])) is any(x["pair"] < 3 for x in facts.get("lost", []))


def test_the_level_rises_with_the_ends_that_the_overlap_hides(bp):
    """The review's own numbers, at 253 s a generation: what the set gives without the older net, and what the lower bound has to reach then."""
    kind = bp.SETS["BW"]
    for ends, alone, least in ((1.8, 1.069, 1.091), (3.9, 1.078, 1.10), (9.0, 1.10, 1.12), (20.0, 1.15, 1.17)):
        pairs = [{"pair": i, "q": 0.8, "hides": ends / 253 + x} for i, x in enumerate((-0.002, 0.0, 0.002))]
        assert (bp.without(pairs), bp.level(kind, pairs)) == (pytest.approx(alone, abs=1.5e-3), pytest.approx(least, abs=5e-3)), ends
    assert bp.level(kind, [{"pair": 0, "q": 0.8, "hides": 0.0}]) == 1.09  # never lower
    assert bp.level(bp.SETS["BV"], [{"pair": 0, "q": 0.8, "hides": 0.1}]) == 1.0

    facts = _facts(0.83, 0.83, 0.83)  # 1.185 for certain
    assert bp.word(facts)["verdict"] == GOOD
    for p in facts["pairs"]:
        p["hides"] = 0.09  # 23 s of 253: without the older net it would have given 1.164
    d = bp.word(facts)
    assert (d["verdict"], d["ratio"]) == (BAD, 1.1846)
    assert "all of it below 1.188" in d["because"][0]
    facts["pairs"][1]["hides"] = None
    d = bp.word(facts)
    assert (d["verdict"], d["level"], d["price"]) == ("UNREAD", None, None)
    assert "how long today's players took to end" in d["because"][0]


def test_the_reading_says_up_to_which_price_the_older_net_pays(bp):
    """At the mark, in a quiet hour: 2.8%, and 1.9% at a lower bound of 1.09. A set that gives less than it would without that net pays at no price."""
    pairs = _facts(*[bp.share(1.10)] * 3)["pairs"]
    p = bp.price(bp.SETS["BW"], pairs)
    assert p["without_it"] == pytest.approx(1.069, abs=1e-3)
    assert p["pays_up_to"] == p["surely_up_to"] == pytest.approx(0.028, abs=1e-3)
    assert bp.price(bp.SETS["BW"], _facts(*[bp.share(1.09)] * 3)["pairs"])["pays_up_to"] == pytest.approx(0.019, abs=1e-3)
    assert bp.price(bp.SETS["BW"], _facts(*[bp.share(1.05)] * 3)["pairs"])["pays_up_to"] < 0
    assert bp.price(bp.SETS["BV"], pairs) is None
    assert bp.price(bp.SETS["BW"], []) is None


def test_early_play_has_to_have_acted(bp):
    """Its players' first move comes after the first update of the generation before, by the stamps of both jobs."""
    def row(**clock: float) -> dict:
        return {"clock": {k.replace("_", " "): x for k, x in clock.items()}}

    before, good = row(first_update=100.0), row(first_move=103.5)
    assert bp.not_behind_the_trainer(good, before) is None
    assert good["behind_the_trainer_s"] == 3.5
    assert "moved 20.5 s before the first update" in str(bp.not_behind_the_trainer(row(first_move=79.5), before))
    for a, b in ((row(), before), (good, row()), (good, None)):
        assert "nobody can say" in str(bp.not_behind_the_trainer(a, b))


def test_a_card_that_was_full_once_is_named_and_twice_is_a_word(bp):
    """Two readings in a row during one job, in one pair: it is named and no more."""
    facts = _facts()
    facts["cells"][0]["card_full_mib"] = 24 * 1024 + 1
    d = bp.word(facts)
    assert d["verdict"] == GOOD
    assert "pair 1: the card held 24577 MiB in two readings in a row" in " ".join(d["because"])
    facts["cells"][3]["card_full_mib"] = 27889  # today's setting: no word about the new one
    assert bp.word(facts)["verdict"] == GOOD
    facts["cells"][4]["card_full_mib"] = 24 * 1024
    assert bp.word(facts)["verdict"] == GOOD
    assert bp.word({**facts, **_lost(FULL, 0)})["verdict"] == GOOD  # both in the same pair
    assert bp.word({**facts, **_lost(FULL, 1)})["verdict"] == "DOES NOT FIT"  # one pair lost its early play for want of room, and another was full
    facts["cells"][4]["card_full_mib"] = 24 * 1024 + 1
    assert bp.word(facts)["verdict"] == "DOES NOT FIT"


def test_a_pair_that_is_left_out_has_no_say(bp):
    """Pair 1 lost early play for the memory of other jobs. What the card held in it, and whatever else it lost, counts for nothing."""
    foreign, room = _lost(MEMORY, 0, gib=37.0)["lost"], _lost(FULL, 0, 2)["lost"]
    facts = _facts(0.79, 0.77, 0.81, 0.78, lost=foreign)
    facts["pairs"] = facts["pairs"][1:]
    new = [c for c in facts["cells"] if c["side"] == "new"]
    new[0]["card_full_mib"] = new[2]["card_full_mib"] = 24 * 1024 + 1
    d = bp.word(facts)
    assert d["verdict"] == GOOD
    assert "pair 3: the card held" in " ".join(d["because"])
    assert "pair 1" not in " ".join(d["because"])
    assert bp.word({**facts, "lost": []})["verdict"] == "DOES NOT FIT"  # the same readings, had the pair stood
    assert bp.word({**facts, "lost": foreign + room})["verdict"] == GOOD  # pair 3 by both, and pair 1 has no say
    assert bp.word({**facts, "lost": foreign + _lost(FULL, 3)["lost"]})["verdict"] == "DOES NOT FIT"
    new[1]["card_full_mib"] = 24 * 1024 + 1
    assert bp.word(facts)["verdict"] == "DOES NOT FIT"

    slow = _facts(0.95, 0.97, 0.96, 0.95, lost=foreign + _lost(SMI, 0)["lost"])
    slow["pairs"] = slow["pairs"][1:]
    assert "early play was lost" not in " ".join(bp.word(slow)["because"])
    assert "early play took place in 6 of 6 generations" in bp.word({**slow, "pairs": facts["pairs"]})["because"][0]  # of the pairs that count
    assert "early play was lost 1 times" in " ".join(bp.word({**slow, "lost": slow["lost"] + _lost(SMI, 2)["lost"]})["because"])

    few = _facts(0.79, 0.77, 0.81, lost=foreign)
    few["pairs"] = few["pairs"][1:]
    assert bp.word(few)["because"] == ["2 pairs are whole and count, and 3 are the least; left out for the memory of other jobs: [1]"]
    few = _facts(0.79, 0.77, 0.81, 0.78, lost=foreign)
    for c in few["cells"]:
        c["readings"] = 800 if c["pair"] == 0 else 9
    assert "HARDLY READ" in " ".join(bp.word(few)["because"])


def test_memory_in_a_pair_that_was_broken_off_counts(bp):
    """Three pairs are whole. The fourth has no quotient, and its players had no room either."""
    ended = {"stopped": "the 100 minutes are over"}
    assert bp.word(_facts(**ended, **_lost(FULL, 3)))["verdict"] == GOOD
    assert bp.word(_facts(**ended, **_lost(FULL, 1, 3)))["verdict"] == "DOES NOT FIT"


def test_a_load_that_rises_steadily_can_turn_the_word_near_the_mark(bp):
    """As the record says it: by 5% in each pair's time, with the counted generation of today's 12 minutes after the new cycles."""
    def reads(true: float, rise: float, pair_s: float = 1265.0, later_s: float = 720.0, **which: str) -> str:
        at = [(i * pair_s, i * pair_s + later_s) for i in range(3)]
        cells = _cells(*((250 * bp.share(true) * (1 + rise) ** (a / pair_s), 250 * (1 + rise) ** (b / pair_s)) for a, b in at))
        return bp.word({**_facts(), **which, "pairs": bp.pairs_of(cells, set())})["verdict"]  # its ends are those of a quiet hour

    assert (reads(1.095, 0.05), reads(1.095, 0.0)) == (GOOD, BAD)
    assert GOOD not in {reads(1.085, x / 100) for x in range(16)}
    assert (reads(1.117, -0.05), reads(1.12, -0.05), reads(1.101, 0.0)) == ("NOT DECIDED", GOOD, GOOD)
    smaller = "WITHOUT THE OLDER NET"
    less: dict[str, Any] = {"pair_s": 1325.0, "later_s": 780.0, "set": "BV"}  # its cells are longer, and the same rise is more of what it saves
    for rise, passes in ((0.05, 1.029), (0.10, 1.018), (0.15, 1.007), (-0.05, 1.054)):
        assert (reads(passes, rise, **less) == smaller, reads(passes - 0.003, rise, **less) == smaller) == (True, False), rise
    assert GOOD not in {reads(1.069, x / 100) for x in range(16)}  # the ratio of the set without the older net


@pytest.mark.parametrize(("today", "grew", "word"), [
    ((250, 250, 250), 0.0, True), ((250, 300, 280), 0.0583, True), ((250, 250, 281), 0.0602, False), ((250, 200, 200), -0.1056, True),  # a load that falls only makes a pass harder
    ((250, 255, 260, 297), 0.0591, True), ((250, 255, 260, 298), 0.0603, False)])
def test_a_smaller_set_does_not_pass_beside_a_load_that_rises(bp, today, grew, word):
    """By the first and the last of today's cells. For the whole set it is only printed."""
    facts = _facts(*[0.94, 0.95, 0.945, 0.945][:len(today)], set="BV")
    for c in facts["cells"]:
        if c["side"] == "today":
            c["seconds"] = float(today[c["pair"]])
    d = bp.word(facts)
    assert (d["trend"], d["verdict"]) == (grew, "WITHOUT THE OLDER NET" if word else "NOT DECIDED")
    assert ("can make a pass by itself" in d["because"][0]) is not word
    assert bp.word({**facts, "set": "BW", "pairs": _facts(*[0.8] * len(today))["pairs"]})["verdict"] == GOOD
    assert bp.trend([c for c in facts["cells"] if c["pair"] in (0, 2)]) == round((today[2] / today[0]) ** 0.5 - 1, 4)  # a cell that is missing between them
    assert bp.trend(facts["cells"][:2]) is None


def test_the_ratio_is_that_of_a_block_of_twelve(bp):
    assert bp.ratio(1.0) == 1.0
    assert bp.ratio(200 / 250) == pytest.approx(12 * 250 / (250 + 11 * 200))
    assert bp.share(bp.ratio(0.83)) == pytest.approx(0.83)
    middle, bounds = bp.together([{"q": x} for x in (0.7, 0.8, 0.9)])
    logs = [math.log(x) for x in (0.7, 0.8, 0.9)]
    half = 1.886 * statistics.stdev(logs) / math.sqrt(3)
    assert middle == pytest.approx(bp.ratio(math.exp(statistics.mean(logs))), abs=1e-4)
    assert bounds == pytest.approx([bp.ratio(math.exp(statistics.mean(logs) + x)) for x in (half, -half)], abs=1e-4)
    assert bp.together([]) == (None, None)
    assert bp.together([{"q": 1.0}]) == (1.0, None)


def _cells(*seconds: tuple[float, float], others: float = 4.0) -> list[dict]:
    return [{"pair": i, "side": side, "seconds": x, "hides_s": None if side == "new" else 1.7, "machine": {"other processors": others + 10 * i}} for i, two in enumerate(seconds) for side, x in zip(("new", "today"), two, strict=True)]


def test_a_pair_is_judged_by_its_neighbours(bp):
    """A load that makes everything a tenth slower from cell to cell falls out, but for the first pair, which has a neighbour on one side only."""
    cells = _cells((200.0, 275.0), (240.0, 325.0), (280.0, 375.0))
    pairs = bp.pairs_of(cells, set())
    assert [p["today_s"] for p in pairs] == [275.0, 300.0, 350.0]
    assert [p["q"] for p in pairs] == [round(200 / 275, 4), 0.8, 0.8]
    assert [p["others"] for p in pairs] == [4.0, 10.7, 20.7]
    assert [p["hides"] for p in pairs] == [round(1.7 / x, 4) for x in (275, 300, 350)]
    assert [p["loaded"] for p in pairs] == [False, True, True]
    assert [p["pair"] for p in bp.pairs_of(cells, {1})] == [0, 2]
    assert bp.pairs_of(cells, {1})[1]["today_s"] == 350.0  # the cell of today's in a pair that was left out is still a neighbour
    assert [p["pair"] for p in bp.pairs_of([c for c in cells if (c["pair"], c["side"]) != (1, "today")], set())] == [0, 2]


@pytest.mark.parametrize(("which", "learned", "line", "wrong", "notes"), [
    ("BV", {}, {}, [], ["the same net plays the same games and gives the same rows in both settings: generations 1, 2, 3, 4", "in all 4 generations"]),
    ("BV", {"new": 1}, {}, [2, 3, 4], ["both settings: generation 1", "in all 4 generations"]),  # today's setting still plays the line's games: so the new one has learned something else
    ("BV", {"new": 2}, {"line": 1}, [], ["both settings: generations 1, 2", "up to generation 1, and others from 2 on", "another net played generation 3, 4 in one setting than in the other"]),
    ("BV", {"new": 2}, {"line": 3}, [3], ["both settings: generations 1, 2", "up to generation 3, and others from 4 on", "another net played generation 4 in"]),  # one before the line's games part
    ("BW", {"new": 2}, {}, [], ["both settings: generation 1", "in all 4 generations"])])  # the older net: they differ from the second on in any case
def test_without_the_older_net_both_settings_play_with_the_same_net(bp, tmp_path, monkeypatch, which, learned, line, wrong, notes):
    """``learned``: in which side the learn step of which generation ends on another net, and all after it. ``line``: the same of the line, against today's setting."""
    from scripts import simple_rl_collect_gates

    older, sides, begins = bp.SETS[which]["older_net"], {}, {"new": 9, "today": 9, **learned}
    begins["line"] = line.get("line", 9)

    def due(name: str, g: int) -> int:
        return max(g - (2 if name == "new" and older else 1), 0)

    for name in ("new", "today", "line"):
        for g in range(5):
            folder = tmp_path / name / f"A/loop/gen_{g:04d}"
            (folder / "train").mkdir(parents=True)
            (folder / "collect").mkdir()
            (folder / "train/model_avg.pt").write_text(f"net {g}" + (f" of {name}" if g >= begins[name] else ""))
            if g:
                net = (folder.parent / f"gen_{due(name, g):04d}/train/model_avg.pt").read_text()
                (folder / "collect/games.jsonl").write_text(f"games {g} by {net}")
                write(folder / "collect/manifest.json", {"outputs": {"games": {"sha256": sha(folder / "collect/games.jsonl")}}})
                write(folder / "phase.json", {})
        write(tmp_path / name / "start.json", {"side": name})
        sides[name] = {"run": str(tmp_path / name), "line": "A", "base": 0}
    monkeypatch.setattr(run_checks, "net_of", lambda start, _, g: due(start["side"], g))
    monkeypatch.setattr(run_checks, "named_by_players", lambda at: [sha(at.parents[1] / f"gen_{due(at.parents[3].name, int(at.parent.name[4:])):04d}/train/model_avg.pt")])
    monkeypatch.setattr(simple_rl_collect_gates, "content_digest", lambda at: {"content_sha256": sha(at / "games.jsonl")})
    rows = {name: [{"generation": g} for g in range(1, 5)] for name in ("new", "today")}
    d = bp.data({"set": which, "pin": str(ROOT), "sealed": str(tmp_path / "line/A/loop"), "sides": {k: sides[k] for k in ("new", "today")}}, rows)
    assert d["wrong"] == [f"generation {g} is played by another net in one setting than in the other, though both were due to the same one" for g in wrong]
    assert len(d["notes"]) == len(notes)
    for said, part in zip(d["notes"], notes, strict=True):
        assert part in said


def test_memory_in_other_jobs_hands_is_no_word_about_the_setting(bp):
    assert bp.of_the_machine({"why": MEMORY, "others_gib": 37.0})
    assert not bp.of_the_machine({"why": MEMORY, "others_gib": 4.0})
    assert not bp.of_the_machine({"why": MEMORY, "others_gib": None})
    assert not bp.of_the_machine({"why": FULL, "others_gib": 37.0})


# ── The clock ──────────────────────────────────────────────────────────────


def _plan(bp: Any) -> dict:
    return {"set": "BW", "least": bp.LEAST, "most": bp.MOST, "pair": bp.PAIR, "quiet": {**bp.QUIET, "new": bp.SETS["BW"]["new_s"]}}


def test_the_plan_ends_when_it_can_no_longer_end_in_time(bp):
    plan, quiet = _plan(bp), 2 * 315 + 3 * (710 + 555)
    assert bp.still_needs(plan, [], 0) == quiet == 4425
    assert bp.still_needs(plan, [], 100) == pytest.approx(quiet - 100)
    assert bp.still_needs(plan, [], 630) == pytest.approx(2 * quiet - 630)  # twice as long as it should take already
    assert bp.still_needs(plan, [("I", 315.0), ("I", 630.0)], 0) == pytest.approx(1.5 * 3795)
    assert bp.still_needs(plan, [("I", 900.0), ("I", 315.0), ("new", 710.0)], 0) == pytest.approx(555 + 2 * 1265)  # the last two count
    assert bp.still_needs(plan, [("I", 1.0)] * 2 + [("new", 1.0), ("today", 1.0)] * 3, 0) is None
    # the first launch, by its own times: 320 s for the first check, 710 for the second
    at = next(s for s in range(1000) if 320 + s + bp.still_needs(plan, [("I", 320.0)], s) > 6000)
    assert 400 < at < 500


def test_the_driver_stops_and_adds_pairs_by_that_clock(bp, tmp_path, monkeypatch):
    drive, now, took = _drive(bp, tmp_path), [1000.0], {"new": 710.0, "today": 555.0, "I": 315.0}
    monkeypatch.setattr(bp.time, "monotonic", lambda: now[0])
    drive.sides["new"].given["line_hold"] = ""
    (tmp_path / "LO-HOLD").touch()
    os.utime(tmp_path / "LO-HOLD", (1, 1))

    def plays(side: Any, last: int) -> None:
        kind = "I" if last == side.given["base"] else side.name
        for _ in range(10):
            now[0] += took[kind] / 10
            drive.watched()

    monkeypatch.setattr(drive, "plays", plays)

    def begins(slower: float) -> int:
        drive.done, drive.until = [], now[0] + 6000
        for side in drive.sides.values():
            side.made = 0
        took.update({"new": 710.0 * slower, "today": 555.0 * slower, "I": 315.0 * slower})
        drive.steps()
        return len(drive.done)

    assert begins(1.0) == 2 + 2 * 4
    assert begins(1.05) == 2 + 2 * 4
    assert begins(1.07) == 2 + 2 * 3
    assert begins(1.35) == 2 + 2 * 3
    began = now[0]
    with pytest.raises(bp.Stopped, match="can no longer end inside its 100 minutes: at the present pace 3 pairs need"):
        begins(1.4)
    assert now[0] - began < 550  # before the end of the first step: it counts itself
    # a fourth pair that takes longer than the ones before is ended by the limit itself
    drive.done, drive.began, drive.until = [("I", 315.0)] * 2 + [("new", 710.0), ("today", 555.0)] * 3, now[0] - 3000, now[0]
    drive.watched()
    now[0] += 1
    with pytest.raises(bp.Stopped, match=r"^the 100 minutes are over$"):
        drive.watched()


def test_a_memory_that_was_hardly_read_is_named(bp):
    facts = _facts()
    for c in facts["cells"]:
        c["readings"] = 9
    assert "HARDLY READ" in " ".join(bp.word(facts)["because"])
    assert "HARDLY READ" not in " ".join(bp.word(_facts())["because"])


def test_a_retry_after_a_late_answer_gives_the_hold_away_again(bp, tmp_path):
    """``works`` sees only a job that was let in and has no record yet, and never the words that an early job is quoted with."""
    write(tmp_path / "permit.json", {})
    side = bp.Side("new", {"run": str(tmp_path / "BW"), "hold": str(tmp_path / "BW-HOLD"), "line": "A", "permit": "", "base": 975}, tmp_path)
    jobs = tmp_path / "BW/jobs"
    jobs.mkdir(parents=True)
    log = jobs / "A-979_a00_0.log"
    log.write_text("gpu_gate: rl_run_block: REFUSED: memory probe failed: TimeoutExpired\n| RUN_ADMITTED\n")
    assert not side.works(979)
    log.write_text("RUN_GPU {}\nRUN_ADMITTED\n")
    assert side.works(979)
    assert not side.works(978)
    assert side.label(975) == "I"  # the identity check comes before the first generation
    log.with_suffix(".json").write_text("{}")
    assert not side.works(979)


@pytest.mark.parametrize(("line", "stops"), [
    ("gpu_gate: rl_run_phase: REFUSED: memory probe failed: TimeoutExpired: Command 'nvidia-smi' timed out after 20 seconds", None),
    ("gpu_gate: rl_run_phase: REFUSED: a process holds the GPU device: pid 7 via fd 3: python train.py", "another job is on the card"),
    ("gpu_gate: rl_run_phase: REFUSED: GPU work is running: pid 7 (launcher): python", "another job is on the card"),
    (WITH, "another job is on the card: A-976_a00_0: .*shared with: pid 7"),
    (WITH.replace("python3 train.py", "/usr/lib/wsl/lib/nvidia-smi -q"), None),
    (A_859, None), (A_652, None),
    (f"gpu_gate: rl_run_phase: REFUSED: {HOLDS} nvidia-smi", None),
    (f"gpu_gate: rl_run_phase: REFUSED: {HOLDS} /usr/bin/python3 /opt/x/nvidia-smi", "another job is on the card"),
    ("gpu_gate: rl_run_phase: REFUSED: memory.used 9000 MiB > ceiling 4608 MiB", None)])
def test_what_the_gate_says_ends_a_launch_only_for_another_job(bp, tmp_path, line, stops):
    drive = _drive(bp, tmp_path)
    side, jobs = drive.sides["new"], tmp_path / "BW/jobs"
    jobs.mkdir(parents=True)
    log = jobs / "A-976_a00_0.log"
    log.write_text(line)
    if "\n" not in line:
        drive.refused(side)  # half a line
    log.write_text(line + "\n")
    if stops:
        with pytest.raises(bp.Stopped, match=stops):
            drive.refused(side)
        return
    drive.refused(side)
    drive.refused(side)
    (said,) = (tmp_path / "events.jsonl").read_text().splitlines()
    if "OK shared" in line:
        assert "IN USE BY NOBODY: new: A-976_a00_0 was let in" in said
        assert "utilisation 10 %" in said
    for k in (1, 2):
        (jobs / f"A-976_a00_{k}.log").write_text(line + "\n")
        drive.refused(side)
    (jobs / "A-976_a00_3.log").write_text(line + "\n")
    if "OK shared" not in line and "TimeoutExpired" not in line:
        with pytest.raises(bp.Stopped, match="refused A-976 4 times"):
            drive.refused(side)
    else:
        drive.refused(side)


def test_a_block_that_broke_off_ends_a_launch_only_for_another_job(bp, tmp_path):
    drive = _drive(bp, tmp_path)
    drive.hears(drive.sides["new"], f"{OVER} {HOLDS} nvidia-smi")
    drive.hears(drive.sides["new"], f"{OVER} {rl_run_block.looks({'block': {'generations': 4}}, 1, 'OK shared')[0]}")
    with pytest.raises(bp.Stopped, match="another job is on the card"):
        drive.hears(drive.sides["new"], f"{OVER} {HOLDS} python3 train.py")


def test_a_generation_was_beside_another_job_only_if_somebody_is_named(bp):
    """The records of the same two jobs."""
    for used, free, need in ((3624, 28571, 15720), (3833, 28357, 25828)):
        assert bp.beside({"card_idle": False, "foreign": [], "memory_free_mib": free, "memory_used_mib": used, "need_mib": need, "status": "OK shared", "utilisation_pct": 10}) == []
    assert bp.beside({"status": "OK", "foreign": []}) == []
    assert bp.beside({"status": "OK shared", "foreign": ["pid 8 holds the GPU device via fd 3: nvidia-smi", NAMED]}) == [NAMED]
    assert bp.beside({"status": "OK allowed"}) == ["the gate said OK allowed"]
    assert bp.beside({}) == ["the gate said None"]


def _drive(bp: Any, at: Path) -> Any:
    sides = {k: {"run": str(at / name), "hold": str(at / f"{name}-HOLD"), "line": "A", "permit": "", "base": 975} for k, name in zip(bp.SIDES, ("BW", "TW"), strict=True)}
    write(at / "plan.json", {"sides": sides, **_plan(bp), "line_hold": str(at / "LO-HOLD"), "bank_hold": str(at / "HOLD")})
    return bp.Drive(at, time.time_ns(), 100, lambda: (0, 0))


def test_the_order_of_the_cells(bp, tmp_path, monkeypatch):
    drive, seen = _drive(bp, tmp_path), []
    monkeypatch.setattr(drive, "plays", lambda side, last: seen.append((side.name, side.label(last))))
    drive.steps()
    assert seen == [("new", "I"), ("today", "I"), ("new", "A-978"), ("today", "A-977"), ("new", "A-981"), ("today", "A-979"), ("new", "A-984"), ("today", "A-981"), ("new", "A-987"),
                    ("today", "A-983")]


def test_a_card_that_never_answers_is_written_down_and_stops_nothing(bp, tmp_path):
    notes: list[str] = []

    def fails() -> tuple[int, int]:
        raise OSError("nvmlInit_v2 answered 9")

    card = bp.Card(tmp_path / "card.csv", fails, notes.append)
    for _ in range(10):
        card.look()
    assert len(notes) == 2
    assert "Nothing is stopped for that" in notes[0]
    cells: list[dict] = [{"begin": 0.0, "end": 9e9, "jobs": []}]
    assert bp.held(tmp_path / "card.csv", cells)["peak_mib"] is None
    assert cells[0]["card_peak_mib"] is None
    assert cells[0]["silent"] == 0


def test_half_a_line_of_a_killed_driver_is_left_out(bp, tmp_path):
    (tmp_path / "card.csv").write_text("10.00,9000,90,0.01,5.0,60000\n11.00,9100,90,6.00,5.0,50000\n12.00,99")
    cells: list[dict] = [{"begin": 1.0, "end": 13.0, "jobs": [(1.0, 13.0)]}]
    held = bp.held(tmp_path / "card.csv", cells)
    assert cells[0]["silent"] == 0.5
    assert held == {"readings": 2, "peak_mib": 9100, "least_free_mib": 50000, "slow": 1, "longest_s": 6.0}
    assert bp.written(tmp_path / "events.jsonl") == []


@pytest.mark.parametrize(("used", "full"), [
    ([9000, 27889, 9000, 9000, 9000, 9000], 9000),  # one reading
    ([9000, 9000, 27889, 27889, 9000, 9000], 9000),  # two in a row, and a job ended between them
    ([9000, 9000, 9000, 9000, 27889, 27000], 27000), ([25000, 25100, 9000, 9000, 9000, 9000], 25000), ([9000, 27889, 9000, 27889, 9000, 9000], 9000)])
def test_the_card_is_full_only_in_two_readings_in_a_row_during_one_job(bp, tmp_path, used, full):
    (tmp_path / "card.csv").write_text("".join(f"{at}.00,{x},90,0.01,5.0,60000\n" for at, x in zip((10, 15, 20, 30, 35, 40), used, strict=True)))
    cells: list[dict] = [{"begin": 1.0, "end": 50.0, "jobs": [(1.0, 24.0), (26.0, 50.0)]}]
    bp.held(tmp_path / "card.csv", cells)
    assert (cells[0]["card_peak_mib"], cells[0]["card_full_mib"]) == (max(used), full)


def _sealed_run(at: Path, name: str, first: float, each: float, size: int, refused: float = 0.0) -> tuple[dict, list[dict]]:
    """The records of three cells of ``size`` generations that take ``each`` seconds, a pause of 1000 between two cells, and what the supervisor said of them: a resume checks
    the earlier ones once more. The first generation of a cell takes 30 seconds more. ``refused``: for so long the gate let the first job not in."""
    run, said = at / name, []
    (run / "jobs").mkdir(parents=True)
    now = first
    for k in range(3 * size):
        g = 976 + k
        folder = run / f"A/loop/gen_{g:04d}"
        (folder / "collect").mkdir(parents=True)
        write(folder / "phase.json", {})
        if k and k % size == 0:
            said += [{"t": now + 500 + j, "side": name, "line": f"validated A-{976 + j} after 1s"} for j in range(k)]
            now += 1000
        if k == 0 and refused:
            write(run / f"jobs/A-{g}_a00_0.json", {"begin": round(now * 1e9), "end": round((now + 1) * 1e9), "code": 8})
            (run / f"jobs/A-{g}_a00_0.log").write_text("gpu_gate: REFUSED\n")
        wait, took = refused if k == 0 else 0.0, each + (0 if k % size else 30)
        write(run / f"jobs/A-{g}_a00_1.json", {"begin": round((now + wait) * 1e9), "end": round((now + took - 1) * 1e9), "code": 0, "gpu": {"status": "OK"}})
        stamps = (("collect_first_move", now + 10), ("collect_first_move", now + 14), ("collect_sealed", now + took - 60))  # two players
        write(folder / "collect/stats.json", {"rows": 1, "games": 1, "procs": [{"started_at": 0.0, "wall_seconds": now + took - 65}]})
        stamps += (("collect_played", now + took - 62), ("trainer_build_started", now + took - 50))  # the players took three seconds to end, and the trainer came twelve later
        (run / f"jobs/A-{g}_a00_1.log").write_text("RUN_ADMITTED\n" + "".join(f"[simple_rl] stamp {name} generation={g} mono_ns={round(at * 1e9)} wall_ns={round(at * 1e9)} x\n" for name, at in stamps))
        now += took
        said.append({"t": now, "side": name, "line": f"validated A-{g} after 1s"})
    return {"run": str(run), "line": "A", "base": 975}, said


def test_each_run_is_timed_by_its_own_words(bp, tmp_path):
    """Both runs call their jobs by the same names. A refusal of the gate before the first job counts, as it does before every other one."""
    today, a = _sealed_run(tmp_path, "today", 5000.0, 262.0, 2, refused=20.0)
    new, b = _sealed_run(tmp_path, "new", 1000.0, 207.0, 3)
    events = sorted(a + b, key=lambda e: e["t"])
    write(tmp_path / "plan.json", {"sides": {"today": today, "new": new}, **_plan(bp)})
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (tmp_path / "machine.csv").write_text("".join(f"{t}.0,5.0,{4.0 if t < 6000 else 9.0},python3,3.0,1.0,1.0,0.0,0.0,{9.0 if 1100 < t < 1300 else 2.0}\n" for t in range(900, 9000, 5)))
    write(tmp_path / "stopped.json", {"why": "the 100 minutes are over"})
    write(tmp_path / "new/A/loop/gen_0976/collect/players_ended.json", {"seconds": 21.0, "waited_seconds": 0.0})
    looks: list[float] = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(bp, "data", lambda *_: {"wrong": [], "played": {}, "notes": []})
        m.setattr(bp, "why_not_early", lambda *_: MEMORY)
        m.setattr(bp, "others_held", lambda *a, real=bp.others_held: looks.append(a[2]) or real(*a))
        d = bp.read(SimpleNamespace(out=tmp_path))
    assert [(c["side"], c["generations"]) for c in d["cells"]] == [
        ("new", [976, 977, 978]), ("today", [976, 977]), ("new", [979, 980, 981]), ("today", [978, 979]), ("new", [982, 983, 984]), ("today", [980, 981])]
    assert [c["seconds"] for c in d["cells"]] == [207.0, 262.0] * 3
    assert d["cells"][1]["each"] == [292.0, 262.0]  # the first generation after a start of the supervisor, which counts in neither setting
    assert d["generations"]["today"][0]["refused"] == 1
    assert d["generations"]["new"][1]["since_the_seal"] == {"first moves": 74.0, "turn": 60.0, "played": 205.0}  # when both had moved
    assert [(x["generation"], x["pair"], x["others_gib"]) for x in d["lost"]][:3] == [(977, 0, 9.0), (978, 0, 2.0), (980, 1, 2.0)]
    assert looks == [21.0, *[3.0] * 5]  # so long after the seal of the generation before its players had ended
    assert d["ratio"] == pytest.approx(bp.ratio(207 / 262), abs=2e-4)
    assert [p["pair"] for p in d["pairs"]] == [0, 1, 2]
    assert [c["hides_s"] for c in d["cells"]] == [3.0] * 6
    assert d["pairs"][0]["hides"] == round(3 / 262, 4)
    assert d["level"] == pytest.approx(bp.ratio(bp.share(1.062) - 3 / 262) / 0.98, abs=1e-3)
    assert "today's cells took 262, 262, 262 s, 0.0% faster from pair to pair." in " ".join(bp.table(d))
    assert "is NOT DECIDED" not in " ".join(bp.table(d))
    assert "262 s, 7.0% slower from pair to pair" in " ".join(bp.table({**d, "set": "BV", "trend": 0.07, "price": None}))
    assert "with more than 6% slower a pass is NOT DECIDED" in " ".join(bp.table({**d, "set": "BV", "price": None}))
    assert "So it pays as long as it costs less than 13.3% of the growth, and by the lower bound as long as it costs less than 13.3% of the growth." in " ".join(bp.table(d))
    assert "So it pays at no price, and by the lower bound at no price." in " ".join(bp.table({**d, "price": {"without_it": 1.25, "pays_up_to": -0.0097, "surely_up_to": -0.01}}))
    assert d["verdict"] == "DOES NOT FIT"  # the made-up reason of every generation, with little memory in other hands


def test_a_pair_without_memory_for_other_jobs_sake_is_left_out(bp, tmp_path):
    today, a = _sealed_run(tmp_path, "today", 5000.0, 262.0, 2)
    new, b = _sealed_run(tmp_path, "new", 1000.0, 207.0, 3)
    write(tmp_path / "plan.json", {"sides": {"today": today, "new": new}, **_plan(bp)})
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in sorted(a + b, key=lambda e: e["t"])))
    (tmp_path / "machine.csv").write_text("".join(f"{t}.0,5.0,4.0,python3,3.0,1.0,1.0,0.0,0.0,{30.0 if t < 1500 else 2.0}\n" for t in range(900, 9000, 5)))
    write(tmp_path / "stopped.json", {"why": None})
    with pytest.MonkeyPatch.context() as m:
        m.setattr(bp, "data", lambda *_: {"wrong": [], "played": {}, "notes": []})
        m.setattr(bp, "why_not_early", lambda row, _: MEMORY if row["generation"] < 979 else SMI)
        d = bp.read(SimpleNamespace(out=tmp_path))
    assert [p["pair"] for p in d["pairs"]] == [1, 2]
    assert d["verdict"] == "UNREAD"
    assert "2 pairs are whole and count, and 3 are the least; left out for the memory of other jobs: [1]" in d["because"]
    lost = [x for x in bp.table(d) if "early play lost" in x]
    assert [x.endswith("so pair 1 is left out") for x in lost] == [True] * 2 + [False] * 4
    shutil.rmtree(new["run"])  # as after the word
    with pytest.raises(FileNotFoundError, match="only they can be read again"):
        bp.read(SimpleNamespace(out=tmp_path))
    assert len(read(tmp_path / "decision.json")["pairs"]) == 2


def test_from_which_loading_time_on_the_gain_is_gone(bp):
    """Today a generation takes 262 s and a cycle of the new setting 207, with the first moves 25 s after the seal before."""
    def row(first_moves: float, early: float | None) -> dict:
        return {"early_s": early, "since_the_seal": {"first moves": first_moves}}

    rows: list[dict | None] = [row(114, None), row(24, 80.0), row(26, 80.0), None]
    kind = bp.SETS["BW"]
    d = bp.loading(kind, rows, [{"new_s": 207.0, "today_s": 262.0}])
    assert (d["first_moves"], d["slowest"]) == (25, 26)
    assert d["too_late"] == {"1.10": 54.0, "1.00": 80.0}
    assert bp.ratio((207 + 54.0 - 25) / 262) == pytest.approx(1.10, abs=0.001)
    assert bp.loading(kind, rows[:1], [{"new_s": 207.0, "today_s": 262.0}]) is None
    assert bp.loading(kind, rows, []) is None


@pytest.mark.parametrize(("held", "why", "gib"), [
    ((1000, 1030), MEMORY, 37.0),  # gone long before the turn, and there when room was looked for
    ((1062, 1064), MEMORY, 37.0), ((1070, 1300), MEMORY, 2.0),  # after the conductor's last look
    ((900, 990), MEMORY, 2.0), ((1070, 1080), ENDED, 37.0), ((1310, 1400), ENDED, 2.0), ((1070, 1080), None, 2.0)])
def test_others_memory_is_read_when_players_can_be_refused(bp, tmp_path, held, why, gib):
    """The generation before is sealed at 1000, its players have ended by then, and the turn comes at 1300. ``None``: words that name no time, after a seal and a turn that lie closer together."""
    (tmp_path / "machine.csv").write_text("".join(f"{t}.0,5.0,4.0,python3,3.0,1.0,1.0,0.0,0.0,{37.0 if held[0] <= t <= held[1] else 2.0}\n" for t in range(800, 1500, 2)))
    turn = 1300.0 if why else 1040.0
    assert bp.others_held(tmp_path / "machine.csv", 1000.0, 0.0, turn, why or MEMORY) == gib
    assert bp.others_held(tmp_path / "machine.csv", 900.0, 100.0, turn, why or MEMORY) == (37.0 if held[0] == 900 else gib)  # sealed 100 s before they had ended
    assert bp.of_the_machine({"why": why or MEMORY, "others_gib": gib}) is (gib > 10)


def test_the_words_that_name_a_refusal_are_the_programs_own(bp, monkeypatch, tmp_path):
    """The tool tells by them when others' memory counts."""
    room = {"free_mib": 10722, "usable_share": 0.9, "host_gib": 51}
    x = rl_run_block.Ahead({"players_ahead": room}, {"label": "A-2", "argv": ["sleep", "600"], "after": str(tmp_path / "sealed"), "unless": str(tmp_path / "HOLD")}, str(tmp_path / "A-1.log"))
    monkeypatch.setattr(gpu_gate, "card_memory_mib", lambda: (3000, 32607))
    monkeypatch.setattr(rl_run_block.vn_control, "mem_available_kib", lambda: 39 << 20)
    assert x.no_room() == MEMORY
    assert bp.ENDED_LATER not in MEMORY
    monkeypatch.setattr(rl_run_block.vn_control, "mem_available_kib", lambda: 11 << 20)
    said = x.forbidden()
    assert said == ENDED
    assert bp.ENDED_LATER in said
    assert bp.MACHINE_FULL.search(said)


def test_the_machine_is_watched_by_who_uses_it(bp, tmp_path):
    notes: list[str] = []
    m = bp.Machine(tmp_path / "machine.csv", notes.append)
    spins = "import os, time\nend = time.monotonic() + 1\nwhile time.monotonic() < end: pass\n"
    subprocess.run([sys.executable, "-c", spins], env=gpu_free_env({}), check=True)
    m.look()  # that one has ended in the meantime, and its work is ours all the same
    child = subprocess.Popen([sys.executable, "-c", spins + "print('spun', flush=True)\ntime.sleep(600)"], env=gpu_free_env({}), stdout=subprocess.PIPE)
    try:
        assert child.stdout is not None
        child.stdout.readline()
        m.look()
    finally:
        child.kill()
        child.communicate()
    ended, now = (x.split(",") for x in bp.written(tmp_path / "machine.csv"))
    assert float(ended[1]) > 0.2
    at, own, other, *_, gib = now
    assert float(gib) > 0
    assert bp.others_held(tmp_path / "machine.csv", float(at) - 1, 0.0, float(at) + 60, MEMORY) == max(float(ended[-1]), float(gib))
    assert bp.others_held(tmp_path / "machine.csv", float(at) + 60, 0.0, float(at) + 90, MEMORY) is None
    assert float(own) > 0.2
    assert float(other) >= 0
    cells: list[dict] = [{"begin": float(at) - 0.01, "end": float(at) + 1}, {"begin": 0.0, "end": 1.0}]
    bp.busy(tmp_path / "machine.csv", cells)
    assert cells[0]["machine"]["own processors"] == float(own)
    assert "machine" not in cells[1]
    assert not notes


def test_what_does_not_end_is_named_and_nothing_is_given_back(bp, tmp_path, monkeypatch, capsys):
    side = {"run": str(tmp_path), "permit": str(tmp_path / "permit.json")}
    write(tmp_path / "plan.json", {"sides": {"new": side}, "line_hold": str(tmp_path / "LO-HOLD")})
    (tmp_path / "LO-HOLD").touch()
    monkeypatch.setattr(bp, "ENDS_S", 0.3)
    monkeypatch.setattr(bp, "read", lambda _: {"verdict": "UNREAD"})
    stubborn = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(600)"
    child = subprocess.Popen([sys.executable, "-c", stubborn], cwd=tmp_path, env=gpu_free_env({}), stdout=subprocess.PIPE)
    try:
        assert child.stdout is not None
        child.stdout.readline()
        assert bp.works_in(side) == [child.pid]
        notes: list[str] = []
        assert bp.leaves_the_card(side, notes.append) == []
        assert child.wait() == -signal.SIGKILL
        assert len(notes) == 2
        assert (tmp_path / "PAUSE").exists()
    finally:
        child.kill()
        child.communicate()
    gone = SimpleNamespace(out=tmp_path, driver=child.pid, since=time.time_ns())
    monkeypatch.setattr(bp, "alive", lambda _: False)
    assert bp.ended(gone) == 0
    assert "gap.sh close" in capsys.readouterr().out
    monkeypatch.setattr(bp, "works_in", lambda _: [4])
    monkeypatch.setattr(bp, "leaves_the_card", lambda *_: [4])
    assert bp.ended(gone) == 0
    said = capsys.readouterr().out
    assert said.count("THE CARD IS NOT FREE") == 2
    assert "gap.sh" not in said
    assert "the card is free" not in said



def test_where_a_broken_block_says_why(bp):
    row = {"not_early": bp.BEGINS, "begin": 30.0, "job_s": 70.0}
    over = {"t": 40.0, "line": f"the block is over after 1 of at most 4 generations: {SMI}"}
    assert bp.why_not_early(row, [{"t": 1.0, "line": "validated A-976 after 1s"}, over, {"t": 101.0, "line": "the block is over after 1: BP-HOLD lies beside the run"}]) == over["line"]
    assert bp.why_not_early(row, []) == bp.BEGINS
    assert bp.why_not_early({"not_early": FULL}, [over]) == FULL


def test_a_generation_says_why_its_players_waited(bp, tmp_path):
    """The program's own words, under the key under which a job writes them when its players had loaded and were not told of the trainer before its turn."""
    assert LATE in (ROOT / "scripts/rl_run_phase.py").read_text()
    assert bp.LATE_TRAINER in LATE
    side, events = _sealed_run(tmp_path, "new", 1000.0, 207.0, 3)
    log = tmp_path / "new/jobs/A-977_a00_1.log"
    log.write_text(log.read_text() + "RUN_BLOCK " + json.dumps({"index": 1}) + "\nRUN_AHEAD " + json.dumps({"players": 6, "loading_seconds": 20.0, "not_early": LATE}) + "\n")
    row = bp.generation(side, 977, events)
    assert (row["early_s"], bp.why_not_early(row, [])) == (None, LATE)
    assert (bp.is_helped(bp.SETS["BW"], row), bp.is_helped(bp.SETS["BV"], row)) == (False, True)  # they had loaded
    log.write_text(log.read_text() + "RUN_AHEAD " + json.dumps({"players": 6, "played_seconds": 50.0}) + "\n")
    assert (bp.generation(side, 977, events)["early_s"], bp.generation(side, 977, events)["not_early"]) == (50.0, None)


def test_how_long_the_players_took_to_end(bp, tmp_path):
    """Today's by the last game and the stamp after the last end, with the set on by the program's file."""
    side, events = _sealed_run(tmp_path, "new", 1000.0, 207.0, 3)
    folder, log = tmp_path / "new/A/loop/gen_0976/collect", tmp_path / "new/jobs/A-976_a00_1.log"
    (folder / "stats.json").write_text(json.dumps({"rows": 1, "games": 1}))
    assert (bp.generation(side, 976, events)["ends"], bp.generation(side, 976, events)["hides_s"]) == (None, None)
    write_over(folder / "stats.json", {"rows": 1, "games": 1, "procs": [{"started_at": 5000.0, "wall_seconds": 80.0}, {"started_at": 5001.0, "wall_seconds": 90.0}]})
    log.write_text(log.read_text() + f"[simple_rl] stamp collect_played generation=976 mono_ns=1 wall_ns={round(5115.5 * 1e9)} pid=1\n")
    assert bp.generation(side, 976, events)["ends"] == {"seconds": 24.5}
    for stamp, hides in ((130.0, 24.5), (112.0, 12.0)):  # the overlap hides the ends, but no more than the work that lies between them and the trainer
        log.write_text(log.read_text() + f"[simple_rl] stamp collect_played generation=976 mono_ns={round(100e9)} wall_ns={round(5115.5 * 1e9)} pid=1\n"
                       f"[simple_rl] stamp trainer_build_started generation=976 mono_ns={round(stamp * 1e9)} wall_ns=1 pid=1\n")
        log.write_text(re.sub(r"(stamp collect_played generation=976 mono_ns=)\d+", rf"\g<1>{round(100e9)}", log.read_text()))
        assert bp.generation(side, 976, events)["hides_s"] == hides
    write(folder / "players_ended.json", {"exit_codes": {"0": 0}, "seconds": 21.0, "waited_seconds": 0.4})
    assert bp.generation(side, 976, events)["ends"] == {"seconds": 21.0, "waited_seconds": 0.4}
    assert bp.generation(side, 976, events)["hides_s"] is None  # they are hidden already


# ── The known games ────────────────────────────────────────────────────────


@pytest.fixture
def known(bp, monkeypatch) -> Any:
    monkeypatch.setitem(sys.modules, "besideplay", bp)
    monkeypatch.setitem(sys.modules, "clocktest", _load("clocktest", ROOT / "docs/experiments/source/2026-12-24-compiled-forward-clock/clocktest.py.txt"))
    return _load("known", SOURCE.with_name("known.py.txt"))


def test_only_the_known_games_played_as_asked_are_the_same(known):
    asked = {"digest": "d", "rows": 7}
    good = {**asked, "forward_form_realised": "lean16_compiled", "forward_helpers_realised": False, "forward_fill": None, "seconds": 200.0,
            "compiled_forward": [{"programs": 7, "from_disk": 7}] * 2, "ended": {"exit_codes": {"0": 0, "1": 0}, "seconds": 2.0, "waited_seconds": 2.0}}
    assert known.answer(good, asked, "p")["same"] is True
    for other in ({"digest": "e"}, {"rows": 8}, {"forward_form_realised": "module"}, {"forward_helpers_realised": None}, {"forward_fill": {"why": "there was none"}},
                  {"compiled_forward": [{"programs": 7, "from_disk": 7}, {"programs": 7, "from_disk": 6}]}, {"compiled_forward": []}, {"ended": {}},
                  {"ended": {"exit_codes": {"0": 0}}}, {"ended": {"exit_codes": {"0": 0, "1": 1}}}):
        assert known.answer({**good, **other}, asked, "p")["same"] is False, other


@pytest.mark.skipif(Path("/dev/dxg").exists(), reason="the program refuses a rehearsal where a card exists")
def test_the_known_games_are_played_from_a_copy_of_new_programs(tmp_path, monkeypatch):
    """The real way on the processor: the programs are compiled, copied, and a tiny generation is played from the copy without helpers, sealed while its players end. Its content is
    that of a collect that was made the usual way; and another known answer is said to be another."""
    import torch

    from chess_anti_engine.simple_rl import collect
    from scripts.simple_rl_collect_gates import content_digest
    from tests.simple_rl_helpers import quiet_stockfish
    from tests.test_collect_compiled_forward import _collect, _settings

    monkeypatch.setattr(collect, "_open_stockfish", quiet_stockfish)
    given, scripts, pin = tmp_path / "given", tmp_path / "bank/scripts", tmp_path / "pin"
    for d in (given, scripts, pin):
        d.mkdir(parents=True)

    def usual(folder: Path) -> tuple[str, int]:
        """(digest, rows) of the second of two generations, made the usual way."""
        for g in (1, 2):
            stats, gen = _collect(folder, _settings(eval_chunk_rows=96, games=2), g)
            shutil.copyfile(gen / "manifest.json", folder / f"manifest_{g}.json")
        return content_digest(gen)["content_sha256"], stats["rows"]

    digest, rows = usual(given)
    answer = {"digest": digest, "rows": rows, "pin": "another"}
    said = {"generations": [{"generation": 2, "net": "net2.pt", "manifest": "manifest_2.json", "previous_manifest": "manifest_1.json"}], "known": answer}
    write(given / "generations.json", said)
    for name, source in (("known.py", SOURCE.with_name("known.py.txt")), ("besideplay.py", SOURCE),
                         ("clocktest.py", ROOT / "docs/experiments/source/2026-12-24-compiled-forward-clock/clocktest.py.txt")):
        shutil.copyfile(source, scripts / name)
    # the pin of the rehearsal: this checkout, with an engine that says nothing
    (pin / "sitecustomize.py").write_text(f"import sys\nsys.path.append({str(ROOT)!r})\nfrom chess_anti_engine.simple_rl import collect\nfrom tests.simple_rl_helpers import quiet_stockfish\n"
                                          "collect._open_stockfish = quiet_stockfish\n")
    who = ["-c", "user.name=a", "-c", "user.email=a@example.invalid", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "the pin"]):
        subprocess.run(["git", "-C", str(pin), *who, *args], check=True, capture_output=True)

    def plays() -> tuple[int, dict, str]:
        done = subprocess.run([sys.executable, "-B", str(scripts / "known.py"), "run", "--out", str(tmp_path / "known"), "--pin", str(pin), "--dry", str(given / "generations.json")],
                              env=gpu_free_env(dict(os.environ)), capture_output=True, text=True, timeout=MOST_S, check=False)
        logs = "".join(p.read_text()[-3000:] for p in (tmp_path / "known/logs").glob("*.log"))
        assert (tmp_path / "known/answer.json").exists(), done.stdout + done.stderr + logs
        return done.returncode, read(tmp_path / "known/answer.json"), done.stdout

    code, got, words = plays()
    _says(tmp_path, given, digest, got)
    if got["digest"] != digest:  # seen once in about 45 plays on GitHub (2026-12-27), and not in 240 twins of the usual collect. The next time says where, and which side is the odd one
        (tmp_path / "again").mkdir()
        cpu = next((x.partition(":")[2].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")), "unknown")
        pytest.fail(f"on {cpu} ({torch.backends.cpu.get_cpu_capability()}): the usual collect made {digest}, and again {usual(tmp_path / 'again')[0]}; the program played {got}")
    assert (code, got["same"], got["digest"], got["other_games_before"]) == (0, True, digest, []), got
    assert " SAME " in words.splitlines()[-1]
    assert got["ends"]["exit_codes"] == {"0": 0, "1": 0}
    listings = list((tmp_path / "known/K/forward-cache").rglob("filled.json"))
    assert len(listings) == 1


@pytest.mark.parametrize(("played", "says", "makings"), [
    ("d", "SAME", 1), ("ed", "SAME", 2), ("efd", "SAME", 3), ("efg", "OTHER", 3), ("eee", "OTHER", 3), ("h", "OTHER", 1), ("eh", "OTHER", 2), ("e-", "no answer", 2)])
def test_other_games_are_an_answer_only_after_three_makings(known, tmp_path, monkeypatch, capsys, played, says, makings):
    """A stopwatch in torch decides a part of the choices when programs are made. ``h``: the known games by players with helpers, which no new making would mend; ``-``: a cell that failed."""
    good = {"rows": 7, "forward_form_realised": "lean16_compiled", "forward_helpers_realised": False, "forward_fill": None, "seconds": 200.0,
            "compiled_forward": [{"programs": 7, "from_disk": 7}], "ended": {"exit_codes": {"0": 0}}}
    out, given, made = tmp_path / "known", tmp_path / "generations.json", []
    write(given, {"generations": [{"generation": 533}], "known": {"digest": "d", "rows": 7}})

    class Driver:
        def __init__(self, a: Any) -> None:
            self.out, self.made_by = Path(a.out), {"pin": "p"}
            for name in ("F", "K", "other-1", "logs"):  # of an earlier try
                (self.out / name).mkdir(parents=True)
            for name in ("fill.json", "known.json"):
                (self.out / name).write_text("{}")

        def collect(self, name: str, *_: Any) -> bool:
            assert not (self.out / "F").exists()  # nothing of the making before
            assert not (self.out / "K").exists()
            assert not (self.out / "fill.json").exists()
            assert not (self.out / "known.json").exists()
            made.append(name)
            (self.out / "logs/fill.log").write_text(f"making {len(made)}")
            (self.out / "F/forward-cache").mkdir(parents=True)
            write(self.out / "fill.json", {"finished": True})
            return True

        def child(self, *_: Any) -> bool:
            x = played[len(made) - 1]
            assert (self.out / "K/forward-cache").is_dir()
            if x != "-":
                write(self.out / "known.json", {**good, "digest": "d" if x == "h" else x, "forward_helpers_realised": x == "h"})
            return x != "-"

    monkeypatch.setattr(known.ct, "Driver", Driver)
    monkeypatch.setattr(known.Path, "exists", lambda self, real=Path.exists: str(self) != "/dev/dxg" and real(self))
    code = known.run(SimpleNamespace(out=str(out), pin="", dry=str(given)))
    words = capsys.readouterr().out.splitlines()
    assert (code, len(made)) == (0 if says == "SAME" else 1, makings)
    assert says in words[-1]
    assert (out / "answer.json").exists() is (says != "no answer")
    if says != "no answer":
        said = read(out / "answer.json")
        assert (said["same"], said["pin"], said["other_games_before"]) == (says == "SAME", "p", list(played[:makings - 1]))
    others = [k for k, x in enumerate(played[:makings], 1) if x in "efg"]  # every making that gave other games is kept, beside that of the earlier try
    assert sorted(p.name for p in out.glob("other-*")) == ["other-1", *(f"other-{k + 1}" for k in others)]
    for k in others:
        assert read(out / f"other-{k + 1}/known.json")["digest"] == played[k - 1]
        assert (out / f"other-{k + 1}/fill.log").read_text() == f"making {k}"
        assert (out / f"other-{k + 1}/F/forward-cache").is_dir()


# ── Before a launch ────────────────────────────────────────────────────────


@pytest.fixture
def bank(bp, tmp_path) -> SimpleNamespace:
    pin, bank = tmp_path / "pin", tmp_path / "BESIDE-PLAY"
    (pin / "scripts/runs").mkdir(parents=True)
    (bank / "scripts").mkdir(parents=True)

    def git(*args: str) -> str:
        who = ["-c", "user.name=a", "-c", "user.email=a@example.invalid", "-c", "commit.gpgsign=false"]
        return subprocess.run(["git", "-C", str(pin), *who, *args], check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    (pin / "scripts/control.py").write_text("1\n")
    git("add", ".")
    git("commit", "-qm", "the program")
    program = git("rev-parse", "HEAD")
    (pin / "scripts/runs/bp.py").write_text("2\n")
    git("add", ".")
    git("commit", "-qm", "the table")
    parent = tmp_path / "LO-01"
    for name in ("A/loop/gen_0975/train/model.pt", "A/loop/gen_0500/collect/manifest.json"):
        (parent / name).parent.mkdir(parents=True)
        (parent / name).write_text("four")
    (bank / "inputs").mkdir()
    (bank / "inputs/parent-files.txt").write_text("4 A/loop/gen_0975/train/model.pt\n4 A/loop/gen_0500/collect/manifest.json\n")
    (bank / "inputs/programs/triton").mkdir(parents=True)
    (bank / "inputs/programs/triton/kernel").write_text("a kernel")
    (bank / "known").mkdir()
    write(bank / "known/answer.json", {"pin": git("rev-parse", "HEAD"), "same": True})
    (bank / "parent.env").write_text(f"PARENT={parent}\nEND_SHA=0\nPROGRAMS_TREE={bp.tree(bank / 'inputs/programs')}\n")
    (bank / "pin.env").write_text(f"PIN={pin}\nPIN_SHA={git('rev-parse', 'HEAD')}\nPROGRAM_SHA={program}\nNOT_THE_PROGRAM=scripts/runs/bp.py scripts/runs/td.py\nSET=BW\n")
    (bank / "scripts/machine.py").write_text("import sys\n")

    def seals() -> None:
        (bank / "SHA256SUMS").write_text("".join(f"{sha(bank / x)}  {x}\n" for x in ("pin.env", "scripts/machine.py")))
        (bank / "PARENT-SUMS").write_text("".join(f"{sha(bank / x)}  {x}\n" for x in ("parent.env", "inputs/parent-files.txt")))

    seals()
    return SimpleNamespace(at=bank, pin=pin, seals=seals, git=git, parent=parent)


@pytest.fixture
def links(tmp_path, monkeypatch) -> SimpleNamespace:
    """The line's folder with its third and fourth link, and the test's own, whose pin.env names no link."""
    from scripts import vn_checks

    monkeypatch.setattr(vn_checks, "inventory", lambda *_: ["probe.npz"])
    monkeypatch.setattr(vn_checks, "diagnostics", lambda _: [])
    ops, bank, programs = tmp_path / "ops", tmp_path / "ops/BESIDE-PLAY", tmp_path / "compiled"
    for d in (bank / "inputs/programs", programs / "triton"):
        d.mkdir(parents=True)
    (programs / "triton/kernel").write_text("a kernel")
    (bank / "inputs/programs/older").touch()
    (bank / "PARENT-SUMS").write_text("those of before\n")
    (bank / "pin.env").write_text(f"PIN={ROOT}\nLINKS={ops}\nSET=BW\n")
    write(ops / "TOOL-start.json", {})
    parent, onward = ops / "LO-03-20261226", ops / "LO-04-20261227"
    for link in (parent, ops / "LO-02-20261226"):
        for x in ("probe.npz", "gen_1215/phase.json", "gen_1215/collect/manifest.json"):
            (link / "A/loop" / x).parent.mkdir(parents=True, exist_ok=True)
            (link / "A/loop" / x).write_text("{}")
        write(link / "end.json", {"generations": {"A": [{"generation": 1215}]}, "link": link.name})
    write(parent / "start.json", {"parent": {"run": str(ops / "LO-02-20261226"), "end_sha256": sha(ops / "LO-02-20261226/end.json")}, "bases": {"A": 1095}})
    write(ops / "LO-02-20261226/start.json", {"parent": None, "bases": {"A": 975}})
    _next_link(onward, parent, programs, base=1215)
    return SimpleNamespace(ops=ops, bank=bank, parent=parent, onward=onward)


def test_the_parent_and_its_programs_are_found_without_a_name(bp, links, capsys):
    """The tables ask for LO-03, whatever else lies there, and the programs are those of the link that went on from it, taken only when that has sealed its first generation: today's
    setting has to play that one again. A refusal before that leaves the parent that was named."""
    kept = {p: p.read_text() for p in (links.bank / "PARENT-SUMS", links.bank / "inputs/programs/older")}

    def says() -> tuple[int, str]:
        return bp.main(["parent", "--bank", str(links.bank)]), capsys.readouterr().out

    for table in (*bp.SETS, bp.TODAY):
        assert run_table.load(table)["parent"]["kind"] == "LO-03"
    end, start = links.parent / "end.json", read(links.onward / "start.json")
    end.rename(end.with_name("away"))
    code, said = says()
    assert (code, "BW and TW go on from LO-03, and 0 sealed links of the line have that name" in said) == (1, True)
    end.with_name("away").rename(end)
    for other in ({"run": str(links.ops / "LO-02-20261226")}, {"end_sha256": "0" * 64}):
        write_over(links.onward / "start.json", {**start, "parent": {**start["parent"], **other}})
        code, said = says()
        assert (code, "0 links went on from LO-03-20261226" in said) == (1, True)
    write_over(links.onward / "start.json", start)
    shutil.copytree(links.onward, links.ops / "LO-04-20261228")
    assert "2 links went on from LO-03-20261226" in says()[1]
    shutil.rmtree(links.ops / "LO-04-20261228")
    assert {p: p.read_text() for p in kept} == kept
    for name, words in (("gen_1216/phase.json", "LO-04-20261227 has not sealed generation 1216 yet"), ("forward-cache/filled.json", "LO-04-20261227 has no whole folder of compiled programs")):
        path = links.onward / "A/loop" / name
        path.rename(path.with_name("away"))
        code, said = says()
        assert (code, words in said) == (1, True)
        assert (links.bank / "inputs/programs/older").exists()
        assert not (links.bank / "PARENT-SUMS").exists()  # nobody is named now
        path.with_name("away").rename(path)
    code, said = says()
    assert code == 0, said
    to = links.bank / "inputs/programs"
    assert read_env(links.bank / "parent.env") == {"PARENT": str(links.parent), "END_SHA": sha(end), "LINE": str(links.onward / "A/loop"), "PROGRAMS": str(to), "PROGRAMS_TREE": bp.tree(to)}
    assert (links.bank / "inputs/parent-files.txt").read_text() == "2 A/loop/gen_1215/phase.json\n2 A/loop/probe.npz\n"
    assert (links.bank / "PARENT-SUMS").read_text() == "".join(f"{sha(links.bank / x)}  {x}\n" for x in ("parent.env", "inputs/parent-files.txt"))
    assert sorted(p.name for p in to.rglob("*") if p.is_file()) == ["filled.json", "kernel"]
    assert bp.tree(to) == bp.tree(links.onward / "A/loop/forward-cache")


def test_no_command_line_of_the_test_names_a_link(bp):
    """The line's program looks for its own processes by their command lines, so one that names a link holds up its resume. The scripts give the tool their own folder only."""
    for name in ("parent", "prepare", "known", "launch"):
        script = (SOURCE.parent / f"{name}.sh.txt").read_text()
        assert not re.search(r"val (PARENT|LINE|LIKE|PROGRAMS|LINKS|DECISION)\)", script), name
        assert "end.json" not in script
    with pytest.raises(SystemExit):
        bp.main(["opens", "--bank", "a", "--out", "b", "--parent", "c"])


@pytest.mark.parametrize("name", ["A/loop/gen_0975/train/model.pt", "A/loop/gen_0500/collect/manifest.json"])
def test_no_launch_from_a_parent_that_the_packer_has_thinned(bp, bank, capsys, monkeypatch, name):
    """Its last generation or its copy of an earlier one: every start of a link reads both again."""
    monkeypatch.setattr(bp.shutil, "disk_usage", lambda _: SimpleNamespace(free=140 << 30))

    def says() -> tuple[int, str]:
        return bp.main(["check", "--bank", str(bank.at)]), capsys.readouterr().out

    assert says()[0] == 0
    (bank.parent / name).write_text("thr")
    assert says()[0] == 1
    (bank.parent / name).unlink()
    code, said = says()
    assert code == 1
    assert f"1 of the 2 files that every start looks for in LO-01 are gone or others, first {name}" in said
    (bank.at / "inputs/parent-files.txt").write_text("")
    code, said = says()
    assert code == 1
    assert "parent-files.txt does not say what a start looks for in the parent's folder: give parent.sh again" in said
    assert "PARENT-SUMS" in said
    bank.seals()
    code, said = says()
    assert code == 1  # a list with nothing in it is wrong by itself, too
    assert "parent-files.txt does not say what a start looks for in the parent's folder: give parent.sh again" in said
    assert "PARENT-SUMS" not in said
    (bank.at / "PARENT-SUMS").unlink()
    assert says() == (1, "WRONG: no parent is named: give parent.sh\n")


def test_what_is_in_the_way_of_a_launch(bp, bank, capsys, monkeypatch):
    free = [140 << 30]
    monkeypatch.setattr(bp.shutil, "disk_usage", lambda _: SimpleNamespace(free=free[0]))
    monkeypatch.setattr(bp, "free_mib", lambda: 82 * 1024)
    others = {"others": 6.0, "largest": "python3", "gib": 3.0}
    monkeypatch.setattr(bp, "OTHERS_LOOK_S", 0.0)
    monkeypatch.setattr(bp, "between", lambda *_: others)
    look = "others: 6.0 processors in 0 s, mostly python3; 3 GiB\n"
    monkeypatch.setattr(bp.os, "nice", lambda _: 0)

    def says(*more: str) -> tuple[int, str]:
        return bp.main(["check", "--bank", str(bank.at), *more]), capsys.readouterr().out

    assert says() == (0, "nothing is in the way\n")
    free[0] -= 1  # each claim wants 120 GiB, and the second one finds the first one's copy
    code, said = says()
    assert code == 3
    assert "NOT YET: 139 GiB are free on the disk, and 140 are wanted: each of the two claims asks for 120" in said
    assert says("--launch")[0] == 1
    (bank.at / "run-1").mkdir()
    assert "prepare.sh" in says("--launch")[1]
    parent, end, _ = (x.partition("=")[2] for x in (bank.at / "parent.env").read_text().splitlines())
    for other in ({"set": "BW"}, {"set": "BW", "parent": f"{parent}-older", "end_sha": end}, {"set": "BW", "parent": parent, "end_sha": "1"}):  # prepared before a newer parent was named
        write(bank.at / "run-1/plan.json", other)
        code, said = says("--launch")
        (bank.at / "run-1/plan.json").unlink()
        assert code == 1
        assert "and the parent named now is LO-01, or it has another end seal: delete run-1 and give prepare.sh again" in said
    write(bank.at / "run-1/plan.json", {"parent": parent, "end_sha": end, "set": "BV"})
    code, said = says("--launch")
    assert code == 1
    assert "run-1 was made for BV, and pin.env names BW: delete run-1 and give prepare.sh again" in said
    write_over(bank.at / "run-1/plan.json", {"parent": parent, "end_sha": end, "set": "BW"})
    free[0] = 60 << 30  # the copies are there
    assert says("--launch") == (0, f"ready: run-1\n{look}nothing is in the way\n")
    assert says() == (0, "nothing is in the way\n")
    free[0] -= 1
    assert says("--launch") == (3, f"ready: run-1\n{look}NOT YET: 59 GiB are free on the disk, and 60 are wanted\n")
    free[0] += 1
    named = (bank.at / "parent.env").read_text()
    (bank.at / "parent.env").write_text(named.replace(parent, f"{parent}/"))
    bank.seals()
    assert says("--launch") == (0, f"ready: run-1\n{look}nothing is in the way\n")
    (bank.at / "parent.env").write_text(named)
    bank.seals()
    answer = read(bank.at / "known/answer.json")
    for known, code, words in ({**answer, "pin": "another"}, 3, "NOT YET: the known games were not played at this pin: give known.sh"), ({**answer, "same": False, "digest": "e", "known": "d"}, 1,
                                "WRONG: at this pin the known games were other games."), ({**answer, "same": False, "digest": "d", "known": "d"}, 1, "WRONG: at this pin the known games were not played as asked."):
        write_over(bank.at / "known/answer.json", known)
        assert (says("--launch")[0], words in says("--launch")[1]) == (code, True)
        assert says()[0] == 0  # prepare.sh may come before them
    write_over(bank.at / "known/answer.json", {**answer, "other_games_before": ["e" * 64]})
    code, said = says("--launch")
    assert code == 0
    assert f"known games: before the last making of the programs 1 gave other games: {'e' * 64}. They lie in known/other-*" in said
    (bank.at / "known/answer.json").unlink()
    assert "give known.sh" in says("--launch")[1]
    write(bank.at / "known/answer.json", answer)
    kernel = bank.at / "inputs/programs/triton/kernel"
    kernel.write_text("another one")
    assert says()[0] == 1
    assert "give parent.sh again" in says()[1]
    kernel.write_text("a kernel")
    others["others"] = 6.1
    code, said = says("--launch")
    assert (code, said.splitlines()[-1]) == (3, "NOT YET: other jobs use 6.1 processors, and a launch begins with at most 6")
    others["others"] = 6.0
    monkeypatch.setattr(bp, "free_mib", lambda: 82 * 1024 - 1)
    code, said = says("--launch")
    assert code == 3
    assert "81 GiB of the machine's memory are free, and 82 are wanted" in said
    monkeypatch.setattr(bp, "free_mib", lambda: 82 * 1024)
    (bank.at / "run-2").mkdir()  # a prepare.sh that broke off: the older pair is not taken for the newest
    assert says("--launch")[0] == 1
    (bank.at / "run-2").rmdir()
    (bank.at / "run-1/began").touch()
    assert says("--launch")[0] == 1
    (bank.at / "run-1/began").unlink()
    (bank.at / "HOLD").touch()
    assert says("--launch")[0] == says()[0] == 3
    (bank.at / "HOLD").unlink()
    (bank.at.parent / "CPU-QUIET").write_text("another test\n")
    assert says()[0] == 3
    (bank.at.parent / "CPU-QUIET").write_text(f"{bank.at.name}\n")
    assert says()[0] == 0
    (bank.at / "scripts/machine.py").write_text("print('LO plays')\nraise SystemExit(1)\n")
    assert "SHA256SUMS" in says()[1]
    bank.seals()
    assert says("--launch") == (3, f"ready: run-1\n{look}NOT YET: LO plays\n")
    monkeypatch.setattr(bp.os, "nice", lambda _: 19)
    assert "nice 19" in says("--launch")[1]
    (bank.pin / "scripts/control.py").write_text("3\n")
    assert "without changes" in says()[1]
    bank.git("commit", "-qam", "other code")
    sealed = (bank.at / "pin.env").read_text()
    (bank.at / "pin.env").write_text(sealed.replace("SET=BW", "SET=BR"))
    bank.seals()
    assert "names no set that this test knows: SET=BR, and it has to be one of BW, BV" in says()[1]
    (bank.at / "pin.env").write_text(sealed.replace("PROGRAM_SHA=", "PROGRAM_SHA=0123456789"))
    bank.seals()
    code, said = says()
    assert code == 1
    assert "git diff cannot tell" in said
    (bank.at / "pin.env").write_text(sealed)
    (bank.at / "pin.env").write_text((bank.at / "pin.env").read_text().replace("PIN_SHA=", f"PIN_SHA={bank.git('rev-parse', 'HEAD')}\nOLD="))
    bank.seals()
    code, said = says()
    assert code == 1
    assert "other code than the reviewed program: ['scripts/control.py']" in said


# ── The tables ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["BW", "BV"])
def test_the_two_settings_differ_in_the_set_only(bp, name):
    """And today's is the long line's own, but for its length and its beginning. Its links are shorter, and so more of them reach the line's last reading: nobody makes them."""
    lo, today, new = (run_table.load(x) for x in ("LO", bp.TODAY, name))
    assert {k for k in today.keys() | new.keys() if today.get(k) != new.get(k)} == {"name", "record", "block", "run_change", "seal_beside_ends"}
    older = {"older_net": True, "trainer_first": True} if bp.SETS[name]["older_net"] else {}
    assert new["block"] == {"generations": bp.PAIR["new"], "lanes": 1, "players_ahead": True, **older}
    assert bool(older) is (name == "BW")
    assert (new["run_change"], new["seal_beside_ends"]) == ({**today["run_change"], "forward_helpers": False}, True)
    for table in (today, new):
        run_chain.goes_on(run_checks.Checks(lo, 3), run_table.Table(table))
    assert {k for k in lo.keys() | today.keys() if lo.get(k) != today.get(k)} == {"name", "record", "parent", "chain", "lines"}
    assert today["lines"]["A"]["generations"] > bp.MOST * max(bp.PAIR.values())  # a link that has made its last one is sealed, and its supervisor ends otherwise than by a pause
    assert {**today["lines"]["A"], "generations": 0} == {**lo["lines"]["A"], "generations": 0}
    assert {k for k in lo["chain"] if lo["chain"][k] != today["chain"][k]} == {"links"}


def _says(tmp_path, given, digest, got):
    """This branch only."""
    import os as _os

    import torch
    cpu = next((x.partition(":")[2].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")), "unknown")
    out = Path(_os.environ["SAID"]).open("a")
    n = [torch.get_num_threads(), torch.get_num_interop_threads()]
    print("PLAY", "same" if got["digest"] == digest else "OTHER", cpu, torch.backends.cpu.get_cpu_capability(), n, "usual", digest[:8], "program", got["digest"][:8], got["other_games_before"], file=out, flush=True)
    if got["digest"] == digest:
        return
    from chess_anti_engine.replay.shard import load_shard_arrays
    from chess_anti_engine.simple_rl import collect
    from scripts.simple_rl_collect_gates import _shards, content_digest
    from tests.test_collect_compiled_forward import _collect, _settings

    def arrays(gen):
        r = {}
        for s in _shards(gen):
            a, _ = load_shard_arrays(s, lazy=False, validate=True)
            r |= {f"{s.name}/{k}": a[k] for k in a}
            with np.load(s.with_name(s.name.replace(".zarr", ".meta.npz"))) as z:
                r |= {f"{s.name}/meta/{k}": z[k] for k in z.files}
        return {k: np.asarray(x) for k, x in r.items()}

    again = []
    for k in range(4):
        folder = tmp_path / f"twin{k}"
        folder.mkdir()
        for g in (1, 2):
            _, gen = _collect(folder, _settings(eval_chunk_rows=96, games=2), g)
        again.append(content_digest(gen)["content_sha256"][:8])
        same_net = [(folder / f"net{g}.pt").read_bytes() == (given / f"net{g}.pt").read_bytes() for g in (1, 2)]
        print("  usual again", again[-1], "net files the same", same_net, file=out, flush=True)
    a, b = arrays(given / "run/gen_0002/collect"), arrays(tmp_path / "known/K/gen_0002/collect")
    for name in sorted(set(a) | set(b)):
        x, y = a.get(name), b.get(name)
        if x is None or y is None or x.shape != y.shape:
            print("  ", name, None if x is None else x.shape, None if y is None else y.shape, file=out)
        elif x.tobytes() != y.tobytes():
            rows = np.flatnonzero((x != y).reshape(len(x), -1).any(1)) if x.ndim else []
            far = float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()) if x.dtype.kind in "fiub" else None
            print("  ", name, x.dtype, x.shape, "rows", list(rows[:8]), len(rows), "most", far, file=out)
    for side, folder in (("usual", given / "run/gen_0002/collect"), ("program", tmp_path / "known/K/gen_0002/collect")):
        print("  ", side, (folder / "games.jsonl").read_text()[:1500], file=out)
    out.close()
