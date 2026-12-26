"""The tool of the test on the card (docs/experiments/2026-12-26-beside-play-on-the-card.md): it opens two links of a tiny line, drives them by the program's own command
through the four cells, and reads them. Supervisors, conductors and jobs are real processes (tests/block_tiny.py); the card is a file.

The rule of the word and the refusals before a launch are tested one by one, on made-up numbers."""

from __future__ import annotations

import contextlib
import json
import os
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

import pytest

from chess_anti_engine.utils import gpu_gate
from scripts import rl_run_block, run_ahead, run_table
from scripts.tied_prepare import read, sha, write
from tests import block_tiny as bt
from tests import run_tiny as rt
from tests import vp_tiny
from tests._child_env import gpu_free_env
from tests.test_catch_up_record import _load
from tests.test_run_block_line import vp as vp

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/experiments/source/2026-12-26-beside-play-on-the-card/besideplay.py.txt"
OPENER = '''import sys
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader

sys.path.insert(0, {root!r})
if sys.argv[1] in ("opens", "lineage"):
    from tests import block_tiny

    block_tiny.stand_in()
    from scripts import tied_control

    tied_control.native_inventory = lambda root: {{}}  # the test's checkout has the extensions of one Python only
loader = SourceFileLoader("besideplay", {tool!r})
tool = module_from_spec(spec_from_loader("besideplay", loader))
loader.exec_module(tool)
tool.PER_CELL = 2
tool.check = lambda a: print("ready: run-1" if a.launch else "nothing is in the way") or 0  # tested by itself
sys.exit(tool.main())
'''
MOST_S = 900.0


@pytest.fixture(scope="module")
def bp() -> Any:
    return _load("besideplay", SOURCE)


class Test:
    """Two links that the tool has opened, each of four generations after the sealed tiny VP run, in cells of two."""

    __test__ = False

    def __init__(self, at: Path, vp: SimpleNamespace, dry: bool = False, kit: bool = False) -> None:
        """``dry``: only the claim's checks. ``kit``: opened by the bank's prepare.sh."""
        self.at, self.out, self.since, self.table = at.resolve(), at.resolve() / "run-1", 0, ""
        self.kit = self.at
        chain = rt.a_chain(vp.probe, n=4)
        block = {"generations": 2, "lanes": 1, "players_ahead": True, "older_net": True}
        tables = {"TD": {**chain, "name": "TD"}, "BP": {**chain, "name": "BP", "block": block}}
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
        given = {"pin": str(ROOT), "revision": str(vp_tiny.REVISION["sha"]), "like": str(self.at / "like.json"), "parent": str(vp.run), "end-sha": sha(vp.run / "end.json"),
                 "decision": str(self.at / "decision.json"), "programs": str(self.at / "compiled")}
        if kit:
            self.kit = self.at / "kit"
            self.out = self.kit / "run-1"
            (self.kit / "scripts").mkdir(parents=True)
            for name in ("prepare.sh", "launch.sh"):
                shutil.copyfile(SOURCE.with_name(f"{name}.txt"), self.kit / name)
            opener.replace(self.kit / "scripts/besideplay.py")
            names = {"PIN": "pin", "PIN_SHA": "revision", "LIKE": "like", "PARENT": "parent", "END_SHA": "end-sha", "DECISION": "decision", "PROGRAMS": "programs"}
            env = {**{k: given[x] for k, x in names.items()}, "CPU": sys.executable, "PYTHONS": "", "LINE": "", "LINE_HOLD": str(self.hold)}
            (self.kit / "pin.env").write_text("".join(f"{k}={x}\n" for k, x in env.items()))
            (self.kit / "inputs").mkdir()
            subprocess.run([sys.executable, "-B", str(self.kit / "scripts/besideplay.py"), "lineage", "--pin", str(ROOT), "--parent", str(vp.run), "--out",
                            str(self.kit / "inputs/parent-files.txt")], env=gpu_free_env(self.env), check=True, timeout=MOST_S)
            command = ["bash", str(self.kit / "prepare.sh")]
        else:
            command = [sys.executable, "-B", str(opener), "opens", "--out", str(self.out), *(y for k, x in given.items() for y in (f"--{k}", x)), "--hold", str(self.hold),
                       "--bank-hold", str(self.at / "HOLD"), *(["--dry"] if dry else [])]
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


@pytest.fixture
def opened(tmp_path, vp) -> Iterator[Test]:
    t = Test(tmp_path / "t", vp) if (tmp_path / "t").mkdir() is None else None
    assert t is not None
    yield t
    assert not [p for r in t.runs.values() for p in bt.left(r)]


# ── The whole way ──────────────────────────────────────────────────────────


def test_four_cells_and_a_card_that_answers_late(opened, bp):
    """The driver's own readings take six seconds from the beginning. While the players of the second generation play early the program's readings hang too: that play is lost, the
    block is over, and nothing is stopped."""
    t = opened
    sealed = t.runs["new"] / "A/loop/forward-cache/triton/kernel/__grp__a.json"
    assert read(sealed) == {"child_paths": {"a.so": str(sealed.with_name("a.so"))}}
    write_over(t.reads, {"memory.used": 9000, "utilization.gpu": 90, "slow_s": 6})
    t.file.write_text(json.dumps({**read(t.file), "meets": {str(t.base + 1): "hangs"}}))  # the first generation does not learn before that: its end is the second one's turn
    driver = t.begins()
    t.until(lambda: t.met(f"{t.base + 2}-plays").exists(), driver)
    bt.shows(t.card, hangs=1)
    t.met("hangs").touch()
    t.until(lambda: "the block is over after 1 of" in (t.out / "new.txt").read_text(), driver)
    time.sleep(2)
    bt.shows(t.card)
    assert t.ends(driver) == 0, t.words()
    assert read(t.out / "stopped.json") == {"why": None}
    d = t.reading()
    assert [c["generations"] for c in d["cells"]] == [[t.base + 1, t.base + 2]] * 2 + [[t.base + 3, t.base + 4]] * 2
    assert [c["side"] for c in d["cells"]] == ["new", "today", "today", "new"]
    times = [x for c in d["cells"] for x in (c["begin"], c["end"])]
    assert all(b > a - 0.5 for a, b in pairwise(times)), times  # the driver hears of a check up to 0.05 s late, when the next job has begun already
    assert all(x > 0 for c in d["cells"] for x in c["each"])
    assert [c["early"] for c in d["cells"]] == [[False, False], [False, False], [False, False], [False, True]]
    assert d["data"]["wrong"] == []
    assert d["trouble"] == []
    (lost,) = d["lost"]
    assert lost["generation"] == t.base + 2
    assert bp.SLOW.search(lost["why"]), lost
    assert lost["seconds"] > 0
    assert d["verdict"] in ("LEARNER BESIDE PLAY", "LOAD AHEAD ALONE")
    assert d["card"]["slow"] == d["card"]["readings"] >= 2
    assert d["card"]["longest_s"] >= 6
    for c in d["cells"]:
        assert c["machine"]["own processors"] > 0.3, c["machine"]
        assert 0 <= c["machine"]["waits for a processor"] <= 1
    early = d["generations"]["new"][3]["since_the_seal"]
    assert 0 < early["players ready"] <= early["first moves"] < early["played"], early
    assert d["generations"]["today"][1]["since_the_seal"]["turn"] < d["generations"]["today"][1]["since_the_seal"]["first moves"]
    assert d["generations"]["today"][1]["trained_s"] > 0
    assert d["generations"]["today"][1]["waited_for_batches_s"] >= 0
    assert set(d["loading"]["too_late"]) == {"blocks of 2", "blocks of 12"}
    assert "SLOW READING" in (t.at / "driver.txt").read_text()
    nets = {k: x["net_of"] for k, x in d["data"]["played"].items()}
    assert nets == {**{f"today {t.base + k}": t.base + k - 1 for k in range(1, 5)}, **{f"new {t.base + k}": t.base + max(k - 2, 0) for k in range(1, 5)}}
    for run in t.runs.values():
        assert (run / "end.json").exists()
        assert (t.out / "evidence" / run.name / "end.json").exists()
        assert not (run.parent / f"{run.name[:2]}-HOLD").exists()
    assert f"{t.base + 1}-{t.base + 2}" in t.table

    # the same files, with one thing planted in each
    today = t.runs["today"] / "A/loop"
    t.changes(sealed=str(today))
    assert "in all generations" in t.reading()["data"]["notes"][0]
    theirs = t.at / "line"
    for k in range(1, 5):
        (theirs / f"gen_{t.base + k:04d}/collect").mkdir(parents=True)
        shutil.copyfile(today / f"gen_{t.base + k:04d}/collect/manifest.json", theirs / f"gen_{t.base + k:04d}/collect/manifest.json")
    t.changes(sealed=str(theirs))

    def other(k: int) -> None:
        path = theirs / f"gen_{t.base + k:04d}/collect/manifest.json"
        said = read(path)
        said["outputs"]["games"]["sha256"] = "0" * 64
        write_over(path, said)

    other(3)
    d = t.reading()
    assert f"up to generation {t.base + 2}, and others from {t.base + 3} on" in d["data"]["notes"][0]
    assert d["data"]["wrong"] == []
    other(1)
    assert t.reading()["verdict"] == "NOT THE SAME DATA"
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
    assert "0.05 minutes are over" in read(t.out / "stopped.json")["why"]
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
    assert "the driver left processes of BP-01-" in done
    assert "did not end after" not in done
    assert "NOT FREE" not in done
    assert "run-1 == UNREAD" in done
    assert not supervisor()
    assert not bp.works_in(new)
    assert (t.runs["new"] / "PAUSE").exists()
    assert not (t.runs["new"] / "end.json").exists()  # it did not simply play to its end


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
        assert "run-1 is ready and unused" in gives("prepare.sh", 0)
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
        assert said.index("THE DRIVER HAS ENDED") < said.index("run-1 == UNREAD") < said.rindex("back.sh") < said.rindex("CPU-QUIET")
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


def _facts(today: float = 262.0, new: float = 222.0, **more: Any) -> dict:
    cells = [{"cell": i, "side": side, "seconds": new if side == "new" else today, "readings": 800} for i, side in enumerate(("new", "today", "today", "new"))]
    return {"stopped": None, "cells": cells, "data": {"wrong": []}, "lost": [], "trouble": [], "card": {"peak_mib": 15000}, **more}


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


@pytest.mark.parametrize(("facts", "word"), [
    ({}, "LEARNER BESIDE PLAY"), ({"new": 262 / 1.0999}, "LOAD AHEAD ALONE"), ({"new": 262 / 1.1001}, "LEARNER BESIDE PLAY"), ({"new": 300.0}, "LOAD AHEAD ALONE"),
    ({"lost": [{"generation": 978, "why": SMI}]}, "LEARNER BESIDE PLAY"), ({"lost": [{"generation": 978, "why": FULL}]}, "DOES NOT FIT"),
    ({"lost": [{"generation": 978, "why": PLAN}]}, "NOT THE SAME DATA"), ({"lost": [{"generation": 978, "why": "it was started ahead and ended with 1"}]}, "UNREAD"),
    ({"card": {"peak_mib": 24 * 1024}}, "LEARNER BESIDE PLAY"), ({"card": {"peak_mib": 24 * 1024 + 1}}, "DOES NOT FIT"), ({"card": {"peak_mib": None}}, "LEARNER BESIDE PLAY"),
    ({"stopped": "the 100 minutes are over"}, "UNREAD"), ({"trouble": ["new 977: a job failed or was broken off"]}, "UNREAD"), ({"cells": []}, "UNREAD"),
    ({"lost": [{"generation": 977, "why": f"{OVER} {rl_run_block.looks({'block': {'generations': 4}}, 1, 'OK shared')[0]}"}]}, "LEARNER BESIDE PLAY"),
    ({"lost": [{"generation": 977, "why": f"{OVER} {HOLDS} nvidia-smi --query-gpu=memory.used"}]}, "LEARNER BESIDE PLAY"),
    ({"lost": [{"generation": 977, "why": f"{OVER} {HOLDS} python3 train.py"}]}, "UNREAD"),
    ({"stopped": "signal 15", "data": {"wrong": ["another net"]}}, "NOT THE SAME DATA")])
def test_the_rule_of_the_word(bp, facts, word):
    d = bp.word(_facts(**facts))
    assert d["verdict"] == word, d
    assert bp.FOLLOWS[word]


def test_a_memory_that_was_hardly_read_is_named(bp):
    facts = _facts()
    for c in facts["cells"]:
        c["readings"] = 20
    assert "HARDLY READ" in " ".join(bp.word(facts)["because"])
    assert "HARDLY READ" not in " ".join(bp.word(_facts())["because"])


def test_a_retry_after_a_late_answer_gives_the_hold_away_again(bp, tmp_path):
    """``works`` sees only a job that was let in and has no record yet, and never the words that an early job is quoted with."""
    write(tmp_path / "permit.json", {})
    side = bp.Side("new", {"run": str(tmp_path / "BP"), "hold": str(tmp_path / "BP-HOLD"), "line": "A", "permit": ""}, tmp_path)
    jobs = tmp_path / "BP/jobs"
    jobs.mkdir(parents=True)
    log = jobs / "A-979_a00_0.log"
    log.write_text("gpu_gate: rl_run_block: REFUSED: memory probe failed: TimeoutExpired\n| RUN_ADMITTED\n")
    assert not side.works(979)
    log.write_text("RUN_GPU {}\nRUN_ADMITTED\n")
    assert side.works(979)
    assert not side.works(978)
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
    (f"gpu_gate: rl_run_phase: REFUSED: {HOLDS} /usr/bin/python3 /home/x/nvidia-smi", "another job is on the card"),
    ("gpu_gate: rl_run_phase: REFUSED: memory.used 9000 MiB > ceiling 4608 MiB", None)])
def test_what_the_gate_says_ends_a_launch_only_for_another_job(bp, tmp_path, line, stops):
    drive = _drive(bp, tmp_path)
    side, jobs = drive.sides["new"], tmp_path / "BP/jobs"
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
    sides = {k: {"run": str(at / name), "hold": str(at / f"{name}-HOLD"), "line": "A", "permit": "", "base": 975} for k, name in bp.NAMES.items()}
    write(at / "plan.json", {"sides": sides, "per_cell": 4, "line_hold": str(at / "LO-HOLD"), "bank_hold": str(at / "HOLD")})
    return bp.Drive(at, time.time_ns(), 90, lambda: (0, 0))


def test_the_order_of_the_cells(bp, tmp_path):
    assert _drive(bp, tmp_path).attempts() == [("new", 979), ("today", None), ("new", None)]


def test_a_card_that_never_answers_is_written_down_and_stops_nothing(bp, tmp_path):
    notes: list[str] = []

    def fails() -> tuple[int, int]:
        raise OSError("nvmlInit_v2 answered 9")

    card = bp.Card(tmp_path / "card.csv", fails, notes.append)
    for _ in range(10):
        card.look()
    assert len(notes) == 2
    assert "Nothing is stopped for that" in notes[0]
    cells: list[dict] = [{"begin": 0.0, "end": 9e9}]
    assert bp.held(tmp_path / "card.csv", cells)["peak_mib"] is None
    assert cells[0]["card_peak_mib"] is None


def test_half_a_line_of_a_killed_driver_is_left_out(bp, tmp_path):
    (tmp_path / "card.csv").write_text("10.00,9000,90,0.01,5.0,60000\n11.00,9100,90,6.00,5.0,50000\n12.00,99")
    held = bp.held(tmp_path / "card.csv", [])
    assert held == {"readings": 2, "peak_mib": 9100, "least_free_mib": 50000, "slow": 1, "longest_s": 6.0}
    assert bp.written(tmp_path / "events.jsonl") == []


def _sealed_run(at: Path, name: str, first: float, each: float, refused: float = 0.0) -> tuple[dict, list[dict]]:
    """The records of eight generations that take ``each`` seconds, the first four from ``first`` on and the others after a pause, and what the supervisor said of them:
    a resume checks the first four once more. ``refused``: for so long the gate let the first job not in."""
    run, said = at / name, []
    (run / "jobs").mkdir(parents=True)
    now = first
    for k in range(8):
        g = 976 + k
        folder = run / f"A/loop/gen_{g:04d}"
        (folder / "collect").mkdir(parents=True)
        write(folder / "phase.json", {})
        write(folder / "collect/stats.json", {"rows": 1, "games": 1})
        if k == 4:
            said += [{"t": now + 500 + j, "side": name, "line": f"validated A-{976 + j} after 1s"} for j in range(4)]
            now += 1000
        if k == 0 and refused:
            write(run / f"jobs/A-{g}_a00_0.json", {"begin": round(now * 1e9), "end": round((now + 1) * 1e9), "code": 8})
            (run / f"jobs/A-{g}_a00_0.log").write_text("gpu_gate: REFUSED\n")
        wait = refused if k == 0 else 0.0
        write(run / f"jobs/A-{g}_a00_1.json", {"begin": round((now + wait) * 1e9), "end": round((now + each - 1) * 1e9), "code": 0, "gpu": {"status": "OK"}})
        (run / f"jobs/A-{g}_a00_1.log").write_text("RUN_ADMITTED\n")
        now += each
        said.append({"t": now, "side": name, "line": f"validated A-{g} after 1s"})
    return {"run": str(run), "line": "A", "base": 975}, said


def test_each_run_is_timed_by_its_own_words(bp, tmp_path):
    """Both runs call their jobs A-976 to A-983. A refusal of the gate before the first job counts, as it does before every other one."""
    today, a = _sealed_run(tmp_path, "today", 5000.0, 262.0, refused=20.0)
    new, b = _sealed_run(tmp_path, "new", 1000.0, 222.0)
    events = sorted(a + b, key=lambda e: e["t"])
    write(tmp_path / "plan.json", {"sides": {"today": today, "new": new}, "per_cell": 4})
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    write(tmp_path / "stopped.json", {"why": None})
    with pytest.MonkeyPatch.context() as m:
        m.setattr(bp, "data", lambda *_: {"wrong": [], "played": {}, "notes": []})
        d = bp.read(SimpleNamespace(out=tmp_path))
    assert [c["seconds"] for c in d["cells"]] == [222.0, 262.0, 262.0, 222.0]
    assert d["ratio"] == round(262 / 222, 4)
    assert d["generations"]["today"][0]["refused"] == 1


def test_from_which_loading_time_on_the_gain_is_gone(bp):
    """Today a generation takes 262 s; in the new setting the first of a cell too, and the later ones 207, with their first moves 25 s after the seal before."""
    def row(first_moves: float, early: float | None) -> dict:
        return {"early_s": early, "since_the_seal": {"first moves": first_moves}}

    rows: dict[str, list[dict | None]] = {"today": [row(114, None), None], "new": [row(114, None), row(24, 80.0), row(26, 80.0)]}
    cells = [{"side": "today", "each": [262.0] * 4}, {"side": "new", "each": [262.0, 207.0, 207.0, 207.0]}]
    d = bp.loading(rows, cells, 4)
    assert d["first_moves"] == {"today": 114, "new": 25}
    assert d["slowest"] == {"today": 114, "new": 26}
    assert d["too_late"] == {"blocks of 4": {"1.10": 48.2, "1.00": 80.0}, "blocks of 12": {"1.10": 54.0, "1.00": 80.0}}
    # with first moves so late the ratio is the one named
    assert statistics.mean([262, *[207 + 48.2 - 25] * 3]) == pytest.approx(262 / 1.1, abs=0.1)
    assert bp.loading({"today": rows["today"], "new": [row(114, None)]}, cells, 4) is None


def test_the_machine_is_watched_by_who_uses_it(bp, tmp_path):
    notes: list[str] = []
    m = bp.Machine(tmp_path / "machine.csv", notes.append)
    spins = "import os, time\nend = time.monotonic() + 1\nwhile time.monotonic() < end: pass\n"
    subprocess.run([sys.executable, "-c", spins], env=gpu_free_env({}), check=True)
    child = subprocess.Popen([sys.executable, "-c", spins + "print('spun', flush=True)\ntime.sleep(600)"], env=gpu_free_env({}), stdout=subprocess.PIPE)
    try:
        assert child.stdout is not None
        child.stdout.readline()
        m.look()
    finally:
        child.kill()
        child.communicate()
    at, own, other, *_ = bp.written(tmp_path / "machine.csv")[0].split(",")
    assert float(own) > 0.2
    assert float(other) >= 0
    cells: list[dict] = [{"begin": float(at) - 1, "end": float(at) + 1}, {"begin": 0.0, "end": 1.0}]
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


# ── Before a launch ────────────────────────────────────────────────────────


@pytest.fixture
def bank(tmp_path) -> SimpleNamespace:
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
    (bank / "pin.env").write_text(f"PARENT={parent}\nPIN={pin}\nPIN_SHA={git('rev-parse', 'HEAD')}\nPROGRAM_SHA={program}\nNOT_THE_PROGRAM=scripts/runs/bp.py scripts/runs/td.py\n")
    (bank / "scripts/machine.py").write_text("import sys\n")

    def seals() -> None:
        (bank / "SHA256SUMS").write_text("".join(f"{sha(bank / x)}  {x}\n" for x in ("pin.env", "scripts/machine.py")))

    seals()
    return SimpleNamespace(at=bank, pin=pin, seals=seals, git=git, parent=parent)


@pytest.mark.parametrize("name", ["A/loop/gen_0975/train/model.pt", "A/loop/gen_0500/collect/manifest.json"])
def test_no_launch_from_a_parent_that_the_packer_has_thinned(bp, bank, capsys, monkeypatch, name):
    """Its last generation or its copy of an earlier one: every start of a link reads both again."""
    monkeypatch.setattr(bp.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 << 30))

    def says() -> tuple[int, str]:
        return bp.main(["check", "--bank", str(bank.at)]), capsys.readouterr().out

    assert says()[0] == 0
    (bank.parent / name).write_text("thr")
    assert says()[0] == 1
    (bank.parent / name).unlink()
    code, said = says()
    assert code == 1
    assert f"1 of the 2 files that every start looks for in LO-01 are gone or others, first {name}" in said
    (bank.at / "inputs/parent-files.txt").unlink()
    code, said = says()
    assert code == 1
    assert "besideplay.py lineage" in said


def test_what_is_in_the_way_of_a_launch(bp, bank, capsys, monkeypatch):
    monkeypatch.setattr(bp.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 << 30))
    monkeypatch.setattr(bp, "free_mib", lambda: 80 * 1024)
    monkeypatch.setattr(bp.os, "nice", lambda _: 0)

    def says(*more: str) -> tuple[int, str]:
        return bp.main(["check", "--bank", str(bank.at), *more]), capsys.readouterr().out

    assert says() == (0, "nothing is in the way\n")
    assert says("--launch")[0] == 1
    (bank.at / "run-1").mkdir()
    assert "prepare.sh" in says("--launch")[1]
    write(bank.at / "run-1/plan.json", {})
    assert says("--launch") == (0, "ready: run-1\nnothing is in the way\n")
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
    assert says("--launch") == (3, "ready: run-1\nNOT YET: LO plays\n")
    monkeypatch.setattr(bp.os, "nice", lambda _: 19)
    assert "nice 19" in says("--launch")[1]
    (bank.pin / "scripts/control.py").write_text("3\n")
    assert "without changes" in says()[1]
    bank.git("commit", "-qam", "other code")
    sealed = (bank.at / "pin.env").read_text()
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


def test_the_two_settings_differ_in_the_block_only():
    """And today's is the long line's own, but for its length, its beginning and its readings."""
    lo, today, new = (run_table.load(x) for x in ("LO", "TD", "BP"))
    assert {k for k in today.keys() | new.keys() if today.get(k) != new.get(k)} == {"name", "record", "block"}
    assert new["block"] == {"generations": 4, "lanes": 1, "players_ahead": True, "older_net": True}
    assert {k for k in lo.keys() | today.keys() if lo.get(k) != today.get(k)} == {"name", "record", "parent", "chain", "lines"}
    assert {**today["lines"]["A"], "generations": 0} == {**lo["lines"]["A"], "generations": 0}
    assert {k for k in lo["chain"] if lo["chain"][k] != today["chain"][k]} == {"links", "days", "readings"}
