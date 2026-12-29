"""Card test 2 of the job that stays (docs/experiments/2026-12-28-job-stays.md): its own commands on a tiny line, from the claim of the copy to the word, with real supervisors, conductors,
jobs and players (tests/block_tiny.py). And the rule of the word, on made-up numbers."""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.simple_rl import phase_stamps
from chess_anti_engine.utils import gpu_gate
from scripts import run_ahead, run_block, run_table
from scripts.runs import lq, st
from scripts.tied_prepare import read, sha, write
from tests import block_tiny as bt
from tests import run_tiny as rt
from tests import vp_tiny
from tests._child_env import gpu_free_env
from tests.test_catch_up_record import _load
from tests.test_run_block_line import _made
from tests.test_run_block_line import vp as vp
from tests.test_run_older_net import _older

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs/experiments/2026-12-28-job-stays.md"
SOURCE = ROOT / "docs/experiments/source/2026-12-28-job-stays"
OPENER = '''import sys

sys.path.insert(0, {root!r})
if sys.argv[1] == "prepare":
    from tests import block_tiny

    block_tiny.stand_in()
    from scripts import tied_control

    tied_control.native_inventory = lambda root: {{}}  # the test's checkout has the extensions of one Python only
from tests.test_catch_up_record import _load
tool = _load("staystest", __import__("pathlib").Path({tool!r}))
tool.FREE_GIB = tool.COPY_GIB = tool.REST_GIB = 1  # of the machine that runs this test
sys.exit(tool.main())
'''
MOST_S = 900.0
N = 5


@pytest.fixture(scope="module")
def tool() -> Any:
    return _load("staystest", SOURCE / "staystest.py.txt")


@pytest.fixture(scope="module")
def line(vp, tmp_path_factory) -> bt.World:
    """The link that the line made after the parent, with a job and new players for each generation."""
    w = _older(vp, tmp_path_factory.mktemp("line") / "w", N)
    w.has(memory_gib=21, meets={})
    return _made(w, [0])


class Kit:
    """The test's folder, as a person has it."""

    def __init__(self, at: Path, vp: SimpleNamespace, line: bt.World) -> None:
        self.at = at.resolve()
        chain = rt.changed({**rt.a_chain(vp.probe, n=N + 2), "run_change": {"collect_procs": 2}}, ("lines", "A", "limits", "measured_at", "line", "collect_procs"), 2)
        table = {**chain, "name": "ST", "block": {**st.TABLE["block"], "generations": N + 2}, "seal_beside_ends": True}  # the block would go on after the test's last generation
        here, bank, self.links = self.at / "programs", self.at / "bank", self.at / "links"
        for d in (bank / "openings", self.at / "VSC", here, self.at / "home", self.links):
            d.mkdir(parents=True)
        (self.at / "VSC/end.json").write_text("{}")
        (bank / "openings/next.jsonl").write_text(rt.BOOK)
        (bank / "openings/theirs.jsonl").write_text(rt.THEIRS)
        write(self.at / "like.json", {"bank": str(bank), "gpu_python": sys.executable, "vsc": str(self.at / "VSC")})
        self.theirs = self.at / "onward"
        shutil.copytree(line.run, self.theirs, symlinks=True)
        (self.theirs / "A/loop/forward-cache/triton/kernel").mkdir(parents=True)
        write(self.theirs / "A/loop/forward-cache/triton/kernel/__grp__a.json", {"child_paths": {"a.so": "/the/line's/own/a.so"}})
        write(self.theirs / "A/loop/forward-cache/filled.json", {"key": {}})
        for link in (vp.run, self.theirs):
            (self.links / link.name).symlink_to(link)
        self.file, card, self.marker = here / "world.json", here / "card.json", self.at / "LINE-HOLD"
        bt.shows(card)
        made = bt.programs(here, supervisor=("stand_in", "walks"), conductor=("card", "holds"), job=("stand_in", "plays"))
        said = {"next_main_line": "A", "owner_decides": [], "unread_arms": [], "openings": ["openings/theirs.jsonl", sha(bank / "openings/theirs.jsonl")]}
        self.file.write_text(json.dumps({"top": os.getpid(), "tables": {"ST": table}, "probe": vp.probe, "n": dict(vp_tiny.N), "said": said, "vsc_end": sha(self.at / "VSC/end.json"),
                                         "programs": made, "kills": []}))
        self.env = gpu_free_env({**os.environ, bt.WORLD: str(self.file), "HOME": str(self.at / "home"), run_ahead.SETTING: "2", "FIRST": "1"})
        for name in (gpu_gate.ENV_ALLOW, gpu_gate.ENV_PASSED, gpu_gate.ENV_TEST):
            self.env.pop(name, None)
        (self.at / "tool.py").write_text((SOURCE / "staystest.py.txt").read_text())
        (self.at / "staystest.py").write_text(OPENER.format(root=str(ROOT), tool=str(self.at / "tool.py")))
        for name in ("prepare.sh", "start.sh"):
            text = (SOURCE / f"{name}.txt").read_text()
            shutil.copyfile(SOURCE / f"{name}.txt", self.at / name)
            assert "staystest.py" in text
        self.pin = {"SET": "ST", "PIN": ROOT, "PIN_SHA": vp_tiny.REVISION["sha"], "LINKS": self.links, "LIKE": self.at / "like.json", "CARD_MIB": bt.CARD["memory.total"], "MARKER": self.marker,
                    "CPU": sys.executable, "GPU_PYTHON": sys.executable}
        (self.at / "pin.env").write_text("".join(f"{k}={x}\n" for k, x in self.pin.items()))
        (self.at / "SHA256SUMS").write_text(f"{sha(self.at / 'pin.env')}  pin.env\n")
        self.out, self.run, self.base, self.table = self.at / "run-1", self.at, 0, ""

    def gives(self, name: str, code: int, **more: str) -> str:
        done = subprocess.run(["bash", str(self.at / name)], env={**self.env, **more}, capture_output=True, text=True, timeout=MOST_S, check=False)
        assert done.returncode == code, done.stdout + done.stderr
        return done.stdout

    def prepared(self) -> None:
        self.gives("prepare.sh", 0)
        plan = read(self.out / "plan.json")
        plan["sides"]["new"]["env"] = {k: self.env[k] for k in (bt.WORLD, "HOME", "CUDA_VISIBLE_DEVICES", "PYTORCH_NVML_BASED_CUDA_CHECK", run_ahead.SETTING)}
        (self.out / "plan.json").unlink()
        write(self.out / "plan.json", plan)
        self.run, self.base = Path(plan["sides"]["new"]["run"]), plan["sides"]["new"]["base"]

    def drives(self, *more: str) -> subprocess.Popen:
        """The command that start.sh gives, without its look at the checkout, which has changes while somebody works on it."""
        was = subprocess.run([sys.executable, "-B", str(self.at / "tool.py"), "mark", "--marker", str(self.marker)], env=gpu_free_env(self.env), capture_output=True, text=True, check=True).stdout.strip()
        given = {"--minutes": "60", "--generations": str(N), "--ends-gib": "1", **dict(zip(more[::2], more[1::2], strict=True))}
        with (self.at / "driver.txt").open("ab") as to:
            return subprocess.Popen([sys.executable, "-B", str(self.at / "tool.py"), "run", "--bank", str(self.at), "--out", str(self.out), "--marker", str(self.marker), "--was", was,
                                     *(x for pair in given.items() for x in pair)], env=gpu_free_env(self.env), stdin=subprocess.DEVNULL, stdout=to, stderr=subprocess.STDOUT, start_new_session=True)

    def ends(self, driver: subprocess.Popen, seconds: float = MOST_S) -> int:
        """Its exit code. Nothing of the run lives then."""
        try:
            code = driver.wait(seconds)
            assert not bt.left(self.run)
            return code
        finally:
            for pid in sorted(gpu_gate.descendants({driver.pid, *bt.left(self.run)}, gpu_gate.process_table(Path("/proc")))) if driver.returncode is None or bt.left(self.run) else ():
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            driver.wait()

    def reads(self) -> dict:
        done = subprocess.run([sys.executable, "-B", str(self.at / "tool.py"), "read", "--out", str(self.out)], env=gpu_free_env(self.env), capture_output=True, text=True, timeout=MOST_S, check=False)
        assert done.returncode == 0, done.stderr[-3000:]
        self.table = done.stdout
        return read(self.out / "decision.json")


@pytest.fixture
def kit(tmp_path, vp, line) -> Kit:
    (tmp_path / "t").mkdir()
    return Kit(tmp_path / "t", vp, line)


def test_from_the_claim_to_the_word(kit):
    """Five generations of one block, on a copy: the line's own, by its sealed files. Then a sealed game of the line is another one."""
    (kit.at / "HOLD").touch()
    assert "NOT YET: HOLD lies" in kit.gives("prepare.sh", 1)
    assert "the claim's checks accept the permit" in kit.gives("prepare.sh", 0, DRY="1")
    (kit.at / "HOLD").unlink()
    assert not kit.out.exists()
    kit.prepared()
    listing = kit.run / "A/loop/forward-cache/triton/kernel/__grp__a.json"
    assert read(listing) == {"child_paths": {"a.so": str(listing.with_name("a.so"))}}
    assert "run-1 is ready and unused" in kit.gives("prepare.sh", 0)
    kit.marker.touch()
    kit.file.write_text(json.dumps({**json.loads(kit.file.read_text()), "meets": {str(kit.base + 2): "enough"}, "meets_at": "last_update"}))
    driver = kit.drives()
    _until(lambda: len(list((kit.run / f"A/loop/gen_{kit.base + 3:04d}/collect/procs").glob("*/done.json"))) == 2, driver)
    seen = time.monotonic()
    time.sleep(3)
    kit.file.with_name("met-enough").touch()
    assert kit.ends(driver) == 0, (kit.at / "driver.txt").read_text()[-4000:]
    d = kit.reads()
    assert (d["word"], d["stopped"], d["asked"]) == ("SHORT GO ON", None, []), d["because"]
    assert (d["line"]["generations"], d["slow"], len(d["line"]["cycles"])) == ([kit.base + 1, kit.base + N], None, N - 2)
    assert "NO WORD ON THE SPEED OR THE DRIVER: fewer than five cycles" in kit.table
    assert [(r["place"][1], r["plays"], r["differs"], r["compared"]) for r in d["rows"]] == [(i, i + 1, [], True) for i in range(N)]
    assert len({r["place"][0] for r in d["rows"]}) == 1
    assert (len(d["gaps"]), len(d["cycles"])) == (N - 1, N - 2)
    looks = [json.loads(x) for x in (kit.out / "driver.jsonl").read_text().splitlines()]
    assert max(x["processes"] for x in looks) >= 4  # the conductor, the job and its two players
    assert all(set(r["pids"]) == {"0", "1"} and r["job"] == d["rows"][0]["job"] and r["pids"] == d["rows"][0]["pids"] for r in d["rows"])
    assert "at the block's start, which is not judged, the first moves were" in kit.table
    # A play ends with its last record. The job stamps its end only when its trainer is done, 3 s after that here
    third, log = d["rows"][2], next(kit.run.glob(f"jobs/A-{kit.base + 3}_a*_0.log")).read_text()
    stamp = next(s for x in log.splitlines() if (s := phase_stamps.parse_line(x)) is not None and s.phase == "collect_played")
    assert third["at"]["first moves"] < third["at"]["last record"] < seen + 0.5
    assert stamp.mono_ns / 1e9 > seen + 3
    assert d["gaps"][2] == max(d["gaps"][1:]) > 2.5
    assert all(set(r["players"]) == {"0", "1"} and r["trainer"]["anon_mib"] > 0 for r in d["rows"])
    assert sorted(p.name for p in (kit.run / "A/loop").glob(f"gen_*{kit.base + N + 1}")) == []  # the hold ended the players before they began with a sixth one
    assert (kit.out / "evidence" / kit.run.name / f"A/loop/gen_{kit.base + N:04d}/collect/stats.json").exists()
    assert f"rm -r {kit.out}/links" in kit.table
    games = kit.theirs / f"A/loop/gen_{kit.base + 3:04d}/collect/games.jsonl"
    games.write_bytes(games.read_bytes() + b"\n")
    d = kit.reads()
    assert (d["word"], d["because"]) == ("NOT THE SAME DATA", f"other than the line's own in generation {kit.base + 3}: games")


def _until(there: Callable[[], bool], driver: subprocess.Popen) -> None:
    deadline = time.monotonic() + MOST_S
    while not there():
        assert driver.poll() is None
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_it_ends_itself_and_the_card_is_free(kit):
    """When the owner's marker is touched while one generation learns and the next one plays; and at once at HOLD, with too little memory, when the marker goes and when the time is over."""
    kit.prepared()
    kit.marker.touch()
    for why, more, does in (("HOLD was laid", (), (kit.at / "HOLD").touch), ("the test ends below 1e+06 GiB", ("--ends-gib", "1000000"), lambda: None), ("minutes are over", ("--minutes", "0.001"), lambda: None),
                            ("LINE-HOLD was touched", (), kit.marker.unlink)):
        driver = kit.drives(*more)
        does()
        assert kit.ends(driver, 120) == 1
        assert why in read(kit.out / "stopped.json")["why"]
        for name in ("began", "stopped.json"):
            (kit.out / name).unlink()
        (kit.run / "PAUSE").unlink()
        (kit.at / "HOLD").unlink(missing_ok=True)
    kit.marker.touch()
    driver = kit.drives()
    _until((kit.run / f"A/loop/gen_{kit.base + 3:04d}").exists, driver)
    os.utime(kit.marker)
    began = time.monotonic()
    assert kit.ends(driver, 120) == 1
    assert time.monotonic() - began < 60
    d = kit.reads()
    assert d["word"] == "UNREAD"
    assert re.search(r"LINE-HOLD was touched or taken away.*The [12] sealed ones are the line's own", d["because"])


def test_what_a_start_refuses(kit):
    assert "nothing done" in kit.gives("start.sh", 1, DRY="yes")
    assert "GENERATIONS is 5 to 12" in kit.gives("start.sh", 1, GENERATIONS="4")
    assert "GAP=1 is not given" in kit.gives("start.sh", 1)
    assert "LINE-HOLD does not lie there" in kit.gives("start.sh", 1, GAP="1")
    kit.marker.touch()
    assert "the pin is not at its commit" in kit.gives("start.sh", 1, GAP="1")  # vp_tiny's commit is none
    (kit.at / "pin.env").write_text("")
    assert "does not match SHA256SUMS" in kit.gives("start.sh", 1, GAP="1")
    assert not list(kit.at.glob("run-*"))


def test_the_next_copy_has_a_number_that_no_run_had(tmp_path):
    """After run-1 its log lay beside it, and prepare.sh took ``1.log`` for its number: it ended before it had made a copy (2026-12-28). A run whose folder is gone, or lies elsewhere
    behind a link, has had its number too: start.sh would write on in its log."""
    shutil.copyfile(SOURCE / "prepare.sh.txt", tmp_path / "prepare.sh")
    asked = tmp_path / "asked"  # in the place of Python
    asked.write_text('#!/bin/sh\necho "$@"\n')
    asked.chmod(0o755)
    (tmp_path / "pin.env").write_text(f"CPU={asked}\n")
    (tmp_path / "SHA256SUMS").write_text(f"{sha(tmp_path / 'pin.env')}  pin.env\n")
    for name in ("run-2", "run-10", "run-11-kept"):
        (tmp_path / name).mkdir()
        for file in ("plan.json", "began"):
            (tmp_path / name / file).touch()
        (tmp_path / f"{name}.log").touch()

    def makes() -> str:
        done = subprocess.run(["bash", str(tmp_path / "prepare.sh")], capture_output=True, text=True, timeout=60, check=False)
        assert (done.returncode, done.stderr) == (0, "")
        name = done.stdout.split()[-6]
        assert done.stdout.splitlines()[1] == f"-I -B {tmp_path}/staystest.py prepare --bank {tmp_path} --out {tmp_path}/{name}"
        assert done.stdout.endswith(f" {name} is ready: start.sh takes it\n")
        return name

    assert makes() == "run-11"
    (tmp_path / "run-12.log").touch()
    assert makes() == "run-13"
    (tmp_path / "run-13").symlink_to(tmp_path / "run-10")
    assert makes() == "run-14"


# ── The word ───────────────────────────────────────────────────────────────


def _facts(gaps: tuple[float, ...] = (50.0, 9.0, 10.0, 11.0), cycles: tuple[float, ...] = (180.0, 181.0, 182.0), **more: Any) -> dict[str, Any]:
    def row(k: int) -> dict[str, Any]:
        held = {"anon_mib": 3000 + 10 * k, "card_mib": 900, "card_requests": 40, "pinned_requests": 7}
        return {"generation": 1456 + k, "place": [77, k], "plays": k + 1, "broke": None, "differs": [], "compared": True, "players": {str(p): dict(held) for p in range(6)},
                "trainer": {"anon_mib": 8000, "card_mib": 7600}, "asked": {"asked_since": dict(none), **({"asked_in_step": dict(none)} if k else {})}}

    none = {"card": 0, "pinned": 0}
    return {"stopped": None, "wanted": 5, "rows": [row(k) for k in range(5)], "gaps": list(gaps), "cycles": list(cycles), "learns": [110.0, 100.0, 101.0, 102.0, 95.0], "asked": [], "slow": False, "longest": 0.0, **more}


@pytest.mark.parametrize(("does", "says", "why"), [
    (lambda f: None, "GO ON", "the median gap is 10.0 s"),
    (lambda f: f.update(gaps=[9.0, 15.1, 15.1, 9.0]), "TOO SLOW", "the median gap is 15.1 s, and 15 are the most"),
    (lambda f: f.update(gaps=[90.0, 15.0, 15.0, 80.0]), "GO ON", "15.0 s"),
    (lambda f: f.update(asked=["x"]), "GO ON", "1 requests to the driver or waits there beside players held nothing up"),
    (lambda f: f.update(asked=["x"], longest=20.0), "THEY ASK", "the longest of 20 s"),
    (lambda f: f.update(asked=["x"], longest=19.0), "GO ON", ""),
    (lambda f: f.update(asked=["x"], gaps=[9.0, 9.0, 9.0, 35.0]), "THEY ASK", "the longest gap is 35.0 s"),
    (lambda f: f.update(asked=["x"], gaps=[9.0, 9.0, 9.0, 34.0], cycles=[180.0, 230.0, 181.0]), "GO ON", ""),  # plays alone differ by as much
    (lambda f: f.update(asked=["x"], learns=[122.0, 100.0, 101.0, 102.0, 95.0]), "THEY ASK", "take 122 s and then at most 102"),
    (lambda f: f.update(learns=[222.0, 100.0, 101.0, 102.0, 95.0]), "GO ON", ""),
    (lambda f: f.update(cycles=[180.0, 230.0, 181.0]), "GO ON", ""),  # nobody asked, so nothing says that a request was the reason
    (lambda f: f["rows"][3].update(differs=["games", "rows"]), "NOT THE SAME DATA", "generation 1459: games, rows"),
    (lambda f: (f["rows"][1].update(differs=["net"]), f.update(stopped="signal 15")), "NOT THE SAME DATA", "1457: net"),
    (lambda f: f["rows"][2].update(broke="the trainer is late"), "THE BLOCK BROKE", "1458: the trainer is late"),
    (lambda f: f["rows"][4].update(place=[78, 0]), "THE BLOCK BROKE", "(78, 0, 5)"),
    (lambda f: f["rows"][4].update(plays=1), "THE BLOCK BROKE", "(77, 4, 1)"),
    (lambda f: f.update(gaps=[9.0, 15.1, 15.1, 9.0], slow=True), "TOO SLOW", "the driver answered slowly, so this closes nothing"),
    (lambda f: f.update(gaps=[9.0, 15.1, 15.1, 9.0], slow=None), "TOO SLOW", "the state of the driver is not known"),
    # What is sealed when somebody breaks it off after five generations or more is read by the same rule. Too little memory, or a fault, is no such reason
    (lambda f: f.update(wanted=12, stopped="the 80 minutes are over"), "GO ON", "5 generations are the line's own"),
    (lambda f: f.update(wanted=12, stopped="LQ-HOLD was touched or taken away: somebody wants the card"), "GO ON", ""),
    (lambda f: f.update(wanted=12, stopped="HOLD was laid into the test's folder", gaps=[9.0, 16.0, 16.0, 9.0]), "TOO SLOW", ""),
    (lambda f: (f.update(wanted=12, stopped="signal 15"), f["rows"].pop()), "UNREAD", "signal 15. The 4 sealed ones are the line's own"),
    (lambda f: f.update(wanted=12, stopped="900 MiB of the machine's memory are free, and the test ends below 20 GiB"), "UNREAD", "below 20 GiB"),
    (lambda f: f.update(wanted=12, stopped="a fault of the driver: ValueError"), "UNREAD", "a fault of the driver"),
    (lambda f: f["rows"].pop(), "UNREAD", "only 4 of 5"),
    (lambda f: f["rows"][4].update(compared=False), "UNREAD", "no sealed files of [1460]"),
    # 308 MiB more in three generations are 1,027 in the ten from the second to the twelfth, and 307 are 1,023
    (lambda f: f["rows"][4]["players"]["2"].update(anon_mib=3010 + 308), "TOO MUCH MEMORY", "player 2: 1027 MiB more of the machine's memory"),
    (lambda f: f["rows"][4]["players"]["2"].update(anon_mib=3010 + 307), "GO ON", ""),
    (lambda f: f["rows"][4]["trainer"].update(card_mib=7600 + 615), "TOO MUCH MEMORY", "the trainer: 2050 MiB more of the card's")])
def test_the_rule_of_the_word(tool, does, says, why):
    f = _facts()
    does(f)
    word, because = tool.word(f)
    assert word == ("SHORT GO ON" if says == "GO ON" else says), because  # by five generations
    assert why in because
    assert word in tool.FOLLOWS


def test_a_whole_block_says_go_on_and_its_memory_is_not_carried_on(tool):
    f = _facts(gaps=(50.0, *[9.0] * 10), cycles=(180.0,) * 10, wanted=12, learns=[100.0] * 12)
    rows: list[Any] = [{**copy.deepcopy(f["rows"][1]), "generation": 1456 + k, "place": [77, k], "plays": k + 1} for k in range(12)]
    f["rows"] = rows
    assert tool.word(f)[0] == "GO ON"
    rows[11]["players"]["2"]["anon_mib"] = 3010 + 1024
    assert tool.word(f)[0] == "GO ON"
    rows[11]["players"]["2"]["anon_mib"] += 1
    assert tool.word(f) == ("TOO MUCH MEMORY", "carried on to the twelfth generation: a memory limit: player 2: 1025 MiB more of the machine's memory than after the block's second generation, "
                                               "and 1024 are allowed")


@pytest.mark.parametrize(("cycles", "slow", "says"), [
    ([230.0] * 9, False, "THE DRIVER ANSWERED QUICKLY: a cycle takes 230 s in the line's 1564 to 1575, and over 255 is slow. It takes 184 s here: 1.25 times as fast from seal to seal"),
    ([248.0] * 9, False, "QUICKLY"), ([230.0] * 4 + [266.0] * 5, True, "THE DRIVER ANSWERED SLOWLY: a cycle takes 266 s"), ([230.0] * 4, None, "NO WORD ON THE SPEED OR THE DRIVER: fewer than five")])
def test_the_state_of_the_driver_is_that_of_the_line_beside_the_test(tool, cycles, slow, says):
    line = {"generations": [1564, 1575], "cycles": cycles}
    assert tool.slowly(line) is slow
    assert says in tool.compared({"slow": slow, "cycles": [180.0, 184.0, 190.0], "line": line})


def test_the_lines_pace_is_read_from_its_own_logs(tool, tmp_path):
    bp = tool.shared(ROOT)
    now = int(time.time())
    for g in range(1, 30):
        block, index = divmod(g - 1, 12)
        jobs = tmp_path / f"LQ-0{1 + (g > 24)}-20261228/jobs"
        jobs.mkdir(parents=True, exist_ok=True)
        base = 1000 + 230 * g + 60 * block
        stamps = [("collect_first_move", base, " proc=0/2"), ("collect_first_move", base + 4, " proc=1/2"), ("collect_sealed", base + 160, "")]
        (jobs / f"A-{g}_a00_0.log").write_text(f'RUN_BLOCK {{"conductor": {block}, "first": "A-1", "index": {index}}}\n' + "".join(
            f"[simple_rl] stamp {x} generation={g} mono_ns={t * 10**9} wall_ns=1 pid=5{proc}\n" for x, t, proc in stamps))
        write(jobs / f"A-{g}_a00_0.json", {"code": 0})
        os.utime(jobs / f"A-{g}_a00_0.json", (now - 39 + g, now - 39 + g))
    plan = {"sealed": str(tmp_path / "LQ-01-20261228/A/loop")}
    assert tool.pace(bp, plan, now - 14, None) == {"generations": [13, 24], "cycles": [230.0] * 10}  # the twelve before it: up to the 24th
    assert tool.pace(bp, plan, now - 14, "14:29") == {"generations": [14, 29], "cycles": [230.0] * 13}
    assert tool.pace(bp, plan, 5.0, None) == {"generations": [], "cycles": []}


def test_who_asked_the_driver_beside_players(tool):
    """What the players asked for in their first play, and the trainer up to its first update, was asked for with nobody else at work."""
    rows = _facts()["rows"]
    assert tool.asked(rows) == []
    for r in rows[1:]:
        r["players"]["4"]["pinned_requests"] = 9
    rows[0]["asked"]["asked_since"]["pinned"] = 3
    rows[3]["asked"]["asked_in_step"]["card"] = 1
    assert tool.asked(rows) == ["generation 1456: the trainer asked 3 times for pinned memory after its first update", "generation 1459: the trainer asked 1 times for card memory",
                                "generation 1457: player 4 asked 2 times for pinned memory"]


def test_who_stood_in_the_driver_is_seen_from_outside(tool, tmp_path):
    """Three seconds or longer, by looks one second apart; not over a hole in them, and not after the last seal, when the players end."""
    at, wait = tmp_path / "driver.jsonl", "dxgvmb_send_sync_msg"
    assert tool.stands(at) == []
    there = {"7/70": range(100, 104), "8/80": range(100, 103), "8/81": [*range(120, 122), *range(128, 131)], "9/90": range(140, 160), "5/50": range(170, 175), "7/71": range(300, 310)}
    at.write_text("".join(json.dumps({"t": t, "processes": 9, "in": {who: wait for who, when in there.items() if t in when}}) + "\n" for t in range(90, 320) if not 122 <= t < 128))
    spells = tool.stands(at)
    assert [(s["pid"], s["from"], s["to"]) for s in spells] == [(7, 100, 103), (9, 140, 159), (5, 170, 174), (7, 300, 309)]
    rows = [{"generation": 1456 + k, "job": 5, "pids": {"0": 7, "1": 9}, "at": {"sealed": sealed, "first update": sealed + 10}} for k, sealed in enumerate((125, 150, 250))]
    beside, start, longest = tool.stood(spells, rows)
    assert longest == 19
    assert start == [f"player 0 stood 3 s or more in {wait}, in the first play"]
    assert beside == [f"player 1 stood 19 s or more in {wait}, 15 s after the seal of 1456", f"the trainer stood 4 s or more in {wait}, 20 s after the seal of 1457"]


# ── Tables and record ──────────────────────────────────────────────────────


def test_the_tests_table_is_the_lines_with_the_job_that_stays():
    new = run_table.load("ST")
    assert {k for k in {*lq.TABLE, *new} if lq.TABLE.get(k) != new.get(k)} == {"name", "record", "parent", "chain", "lines", "block"}
    assert new["block"] == {**lq.TABLE["block"], "trainer_holds": True, "stays": "at_seal"}
    assert new["parent"] == {"kind": "LQ-02", "line": "A", "chosen_by": "continues"}
    assert {**new["chain"], "links": lq.TABLE["chain"]["links"]} == lq.TABLE["chain"]
    assert {**new["lines"]["A"], "generations": 120} == lq.TABLE["lines"]["A"]
    assert new["lines"]["A"]["generations"] > 12  # with its last one the link would be sealed for good


def test_the_record_says_what_the_tool_does(tool):
    text = RECORD.read_text()
    words = re.findall(r"^\| \*\*([A-Z ]+)\*\* \|", text, re.MULTILINE)
    assert words == ["NOT THE SAME DATA", "THE BLOCK BROKE", "UNREAD", "TOO MUCH MEMORY", "TOO SLOW", "THEY ASK", "GO ON", "SHORT GO ON"]
    assert set(words) == set(tool.FOLLOWS)
    for said in (f"at most {tool.GAP_S:.0f} s", f"stood there for {tool.STAND_S:.0f} s or more", f"above {tool.SLOW_S:.0f} s", f"for {tool.LATER_S:.0f} s or more at one time",
                 f"one gap is {tool.GAP_S + tool.LATER_S:.0f} s or more", f"below {tool.ENDS_GIB} GiB", f"{tool.FREE_GIB} GiB",
                 f"{run_block.PLAYER_MORE_MIB:,} MiB for one player, {run_block.PLAYERS_MORE_MIB:,} for all of them and {run_block.TRAINER_MORE_MIB:,} for the trainer",
                 f"{run_block.TRAINER_LATE_S:.0f} s after the last record"):
        assert said in text, said
