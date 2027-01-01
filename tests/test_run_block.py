"""Blocks (scripts/run_block.py) without a net: the supervisor's own ``launch`` and the real conductor, whose jobs are a few lines of Python and end in
a moment; what a log must show; the table's group; the gate's look between two jobs. The tiny line by blocks is in tests/test_run_block_line.py.
No GPU: the card is block_tiny's."""

from __future__ import annotations

import contextlib
import datetime
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from chess_anti_engine.simple_rl import phase_stamps
from chess_anti_engine.utils import child_group, gpu_gate
from scripts import rl_run_block, rl_run_phase, run_block, run_control, run_table, vm_control, vn_control
from scripts.run_checks import Checks
from scripts.tied_prepare import read, sha, write
from tests import block_tiny as bt
from tests import run_tiny as rt
from tests import vp_tiny
from tests._child_env import gpu_free_env
from tests.test_run_table import Made

ADMITTED = "print('gpu_gate: rl_run_phase: OK inherited', 'RUN_ADMITTED', sep=chr(10), flush=True)\n"
SEES = """import json, os, sys, time
stat = {k: v.strip() for k, _, v in (x.partition(':') for x in open('/proc/self/status')) if k in ('SigBlk', 'SigIgn', 'SigCgt', 'Umask', 'NoNewPrivs')}
fds = {fd: os.readlink('/proc/self/fd/' + fd) for fd in sorted(os.listdir('/proc/self/fd')) if os.path.exists('/proc/self/fd/' + fd)}
print('SEES ' + json.dumps({'env': dict(os.environ), 'cwd': os.getcwd(), 'argv': sys.orig_argv[1:3], 'stat': stat, 'fds': fds, 'parent': os.getppid()}), flush=True)
"""


class Bench:
    """A run whose supervisor is this process: its directory as far as ``launch``, the conductor and a job read it."""

    def __init__(self, at: Path, monkeypatch: pytest.MonkeyPatch, most: int = 3, block: bool = True, ahead: dict | None = None) -> None:
        self.at, self.run = at, at / "TB-01-20261231"
        for x in ("attempts", "jobs", "programs", "home"):
            (self.run / x if x in ("attempts", "jobs") else at / x).mkdir(parents=True)
        permit = at / "permit.json"
        permit.write_text("{}")
        me = Path("/proc/self/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
        si: dict[str, Any] = {"run": str(self.run), "permit": str(permit), "pin": sha(permit), "gpu_python": sys.executable, "shared_need_mib": 7000}
        if block:
            si["block"] = {"generations": most, "lanes": 1}
        if ahead is not None:
            si["block"]["players_ahead"], si["players_ahead"] = True, ahead
        write(self.run / "start.json", si)
        write(self.run / "attempts/00.json", {"k": 0, "pid": os.getpid(), "argv": me[1:]})
        self.card = at / "programs/card.json"
        self.shows()
        made, self.world = bt.programs(at / "programs", conductor=("card", "holds")), at / "programs/world.json"
        write(self.world, {"top": os.getpid(), "programs": made})
        monkeypatch.setenv(bt.WORLD, str(self.world))
        monkeypatch.setenv("HOME", str(at / "home"))
        monkeypatch.setattr(run_block, "PROGRAM", Path(made["conductor"]))
        for name in (gpu_gate.ENV_ALLOW, gpu_gate.ENV_PASSED, gpu_gate.ENV_TEST):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(vn_control, "stop_reason", lambda *a: None)
        walk: Any = object.__new__(run_control.Run)
        walk.si, walk.att, walk.run, walk.start_hash = si, {"k": 0}, self.run, sha(self.run / "start.json")
        walk.ahead = walk.block = walk.playing = walk.pending = None
        walk.CHECKS = SimpleNamespace(t=SimpleNamespace(name="TB"))
        self.walk, self.n = walk, 0

    def shows(self, **card: int) -> None:
        bt.shows(self.card, **card)

    def launch(self, says: str, more: Sequence[str] = ()) -> SimpleNamespace:
        """The next generation, whose job runs these lines: its record, its log, and the place that it says."""
        self.n += 1
        label = f"A-{self.n}"
        log = self.run / f"jobs/{label}_a00_0.log"
        rec = self.walk.launch({"label": label, "argv": [sys.executable, "-c", says, *more], "attempt": 0}, log, 0, 0)
        text = log.read_text()
        return SimpleNamespace(**rec, text=text, place=run_block.place(text, "RUN"), file=log)

    def alone(self) -> bool:
        """Nothing of a block is left: no process, and no open link to the last one."""
        last = self.walk.playing
        return self.walk.block is None and (last is None or last.block.link.fileno() < 0) and not bt.left(self.run)


@pytest.fixture
def bench(tmp_path, monkeypatch) -> Iterator[Any]:
    made: list[Bench] = []

    def make(**more: Any) -> Bench:
        made.append(Bench(tmp_path / str(len(made)), monkeypatch, **more))
        return made[-1]

    yield make
    for b in made:
        b.walk.end_block("the test ends")
    assert all(b.alone() for b in made)


# ── The conductor ──────────────────────────────────────────────────────────


def test_a_job_in_a_block_starts_as_it_does_without_one(bench, capsys):
    """The same command, folder, input, output, signals and environment. Only its parent is another, and that it has the gate's pass."""
    single, block = bench(block=False), bench(most=2)
    alone = json.loads(single.launch(ADMITTED + SEES).text.partition("SEES ")[2])
    made = [block.launch(ADMITTED + SEES) for _ in range(3)]
    assert [r.code for r in made] == [0, 0, 0]
    first, second, third = (r.place["conductor"] for r in made)
    assert (first == second, first == third) == (True, False)
    assert [r.place for r in made] == [{"first": "A-1", "index": 0, "conductor": first}, {"first": "A-1", "index": 1, "conductor": first},
                                       {"first": "A-3", "index": 0, "conductor": third}]
    assert capsys.readouterr().out == "the block is over after 2 of at most 2 generations: it has made its 2 generations\n"
    for r in made:
        seen = json.loads(r.text.partition("SEES ")[2])
        assert seen["parent"] == r.place["conductor"] != alone["parent"] == os.getpid()
        assert seen["env"].pop(gpu_gate.ENV_PASSED) == f"{seen['parent']}:rl_run_block"
        assert seen["fds"].pop("1") == seen["fds"].pop("2") == str(r.file)
        worlds = {bt.WORLD, "HOME"}
        assert {k: x for k, x in seen["env"].items() if k not in worlds} == {k: x for k, x in alone["env"].items() if k not in worlds}
        assert seen["cwd"] == str(block.run)
        assert (seen["argv"], seen["stat"]) == (alone["argv"], alone["stat"])
        assert seen["fds"]["0"] == "/dev/null"
        assert len(seen["fds"]) == len(alone["fds"]) - 2  # the two that were taken out: nothing else is open


@pytest.mark.parametrize("name", ["vn_control", "vk_control", "vlc_control", "vm_control"])
def test_supervisors_pin_blas_threads_despite_inherited_mkl(tmp_path, monkeypatch, name):
    """The actual launch path supplies its own one-thread environment, rather than relying on the parent shell."""
    import importlib

    mod: Any = importlib.import_module("scripts." + name)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")

    class Captured(Exception):
        pass

    seen: dict[str, str] = {}

    def capture(*_args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs["env"])
        raise Captured

    walk: Any = SimpleNamespace(run=tmp_path, si={}, att={})
    monkeypatch.setattr(mod, "stop_reason", lambda *a: None)
    monkeypatch.setattr(mod, "write", lambda *a: None)
    with monkeypatch.context() as m:
        m.setattr(mod.subprocess, "Popen", capture)
        with pytest.raises(Captured):
            mod.Run.launch(walk, {"label": "I", "argv": ["not launched"]}, tmp_path / "launch.log", 0, 0)
    keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    assert [seen[k] for k in keys] == ["1", "1", "1"]
    assert [os.environ[k] for k in keys] == ["3", "2", "4"]


@pytest.mark.parametrize("block", [False, True])
def test_one_thread_reaches_a_job_and_its_child(bench, monkeypatch, block):
    """Run the actual supervisor (and conductor for a block), using the existing fake card and CPU-only torch."""
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    b = bench(block=block)
    code = """import json, os, subprocess, sys, torch
keys = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
mine = [os.environ[k] for k in keys] + [torch.get_num_threads()]
child = subprocess.check_output([sys.executable, '-c',
    'import os, json, torch; print(json.dumps([os.environ[k] for k in '
    '("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")] + [torch.get_num_threads()]))'],
    text=True, timeout=30)
print('THREADS ' + json.dumps([mine, json.loads(child)]), flush=True)
"""
    rec = b.launch(ADMITTED + code)
    assert rec.code == 0, rec.text
    report = next(line.removeprefix("THREADS ") for line in rec.text.splitlines() if line.startswith("THREADS "))
    assert json.loads(report) == [["1", "1", "1", 1], ["1", "1", "1", 1]]
    assert [os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")] == ["3", "2", "4"]


def test_only_the_first_job_of_a_block_waits_for_the_gate(bench):
    b = bench()
    first, second = (b.launch(ADMITTED) for _ in range(2))
    assert [x for x in first.text.splitlines() if "note:" not in x and not x.startswith("RUN_BLOCK")] == [
        "gpu_gate: rl_run_block: OK", 'RUN_GPU {"foreign": [], "memory_used_mib": 3000, "status": "OK", "utilisation_pct": 0}',
        "gpu_gate: rl_run_phase: OK inherited", "RUN_ADMITTED"]
    assert second.text.splitlines()[1:] == ['RUN_GPU {"foreign": [], "memory_used_mib": 3000, "status": "OK", "utilisation_pct": null}',
                                            "gpu_gate: rl_run_phase: OK inherited", "RUN_ADMITTED"]
    for r in (first, second):
        b.walk.admission(r.text, 0)
        assert b.walk.admitted(r.text)


@pytest.mark.parametrize(("says", "code"), [
    ("import sys; sys.exit(3)", 3), ("import os, signal; os.kill(os.getpid(), signal.SIGKILL)", -9),
    ("import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])", 0)])
def test_a_job_that_did_not_end_well_ends_its_block(bench, capsys, says, code):
    """It failed, it was killed, or it left a process behind, which is ended as it is without a block."""
    b = bench()
    r = b.launch(ADMITTED + says)
    assert (r.code, r.interrupted, r.place["index"]) == (code, None, 0)
    assert b.alone()
    assert capsys.readouterr().out == "the block is over after 1 of at most 3 generations: A-1 was refused, stopped or failed\n"
    again = b.launch(ADMITTED)
    assert (again.code, again.place["first"], again.place["index"]) == (0, "A-2", 0)


@pytest.mark.parametrize("how", ["memory", "process"])
def test_a_card_that_is_no_longer_the_blocks_own_ends_the_block_and_the_gate_decides(bench, capsys, how):
    b = bench()
    assert b.launch(ADMITTED).code == 0
    most = gpu_gate.DEFAULT_MEMORY_CEILING_MIB
    b.shows(memory_used=most + 1 if how == "memory" else most)
    other = subprocess.Popen([sys.executable, "-c", f"import time\nf = open({bt.DEVICE!r})\nprint(flush=True)\ntime.sleep(60)"], stdout=subprocess.PIPE) if how == "process" else None
    try:
        if other is not None:
            assert other.stdout is not None
            other.stdout.readline()
        r = b.launch(ADMITTED)
        why = f"GPU memory.used {most + 1} MiB > ceiling {most} MiB" if other is None else f"a process holds the GPU device: pid {other.pid}"
        assert (r.code, r.place, r.interrupted) == (8, None, None)
        assert f"gpu_gate: rl_run_block: REFUSED: {why}" in r.text
        assert "RUN_GATE_REFUSED" in r.text.splitlines()
        b.walk.admission(r.text, 8)
        said, = capsys.readouterr().out.splitlines()  # of the block that made A-1, and nothing of the one that the gate refused
        assert said.startswith(f"the block is over after 1 of at most 3 generations: {why}")
        assert b.alone()
    finally:
        if other is not None:
            other.kill()
            other.wait()
    b.shows()
    assert b.launch(ADMITTED).place["index"] == 0


def test_a_job_that_is_refused_itself(bench, capsys):
    """It inherits the pass and cannot hold the device. The first job of a block that is refused ends a block that made nothing, and nothing is said of that."""
    refused = f"import sys\nprint({REFUSED.format('rl_run_phase')!r}, end='')\nsys.exit(8)\n"
    b = bench()
    for index, said in ((0, ""), (1, "the block is over after 2 of at most 3 generations: A-3 was refused, stopped or failed\n")):
        if index:
            assert b.launch(ADMITTED).code == 0
        r = b.launch(refused)
        b.walk.admission(r.text, 8)
        assert (r.code, r.place["index"], capsys.readouterr().out) == (8, index, said)
        assert b.alone()


def test_a_stop_reaches_the_job_and_waits_for_its_answer(bench, monkeypatch):
    """The job answers a SIGTERM for as long as it may without a block: the group's leader, now the conductor, does not end before it."""
    b = bench()
    ready = b.run / "ready"
    monkeypatch.setattr(vn_control, "stop_reason", lambda *a: "marker" if ready.exists() else None)
    r = b.launch("import signal, sys, time\n" + ADMITTED + "def ends(*_):\n    time.sleep(3)\n    print('put away', flush=True)\n    sys.exit(5)\n"
                 "signal.signal(signal.SIGTERM, ends)\nopen('ready', 'w').close()\ntime.sleep(60)\n")
    assert (r.code, r.interrupted, r.text.splitlines()[-1]) == (5, "marker", "put away")
    assert b.alone()


def test_a_stop_that_comes_before_the_job_exists_is_passed_on_to_it(bench, monkeypatch):
    """Only the conductor hears it. Unless it tells the job, that one goes on until the whole group is killed, and the conductor's end stands for the job's."""
    b = bench()
    monkeypatch.setattr(run_block, "PROGRAM", Path(bt.programs(b.at / "programs", conductor=("card", "stopped"))["conductor"]))
    here = b.at / "programs/stop"
    monkeypatch.setattr(vn_control, "stop_reason", lambda *a: "marker" if here.exists() else None)
    r = b.launch(ADMITTED + "import time\ntime.sleep(60)\n")
    assert (r.code, r.interrupted, b.walk.playing.code) == (-signal.SIGTERM, "marker", -signal.SIGTERM)
    assert r.place["index"] == 0
    assert b.alone()


def test_a_conductor_that_is_lost_takes_its_job_with_it(bench):
    b = bench()
    r = b.launch(ADMITTED + "import os, signal, time\nos.kill(os.getppid(), signal.SIGKILL)\ntime.sleep(60)\n")
    assert (r.code, r.interrupted, b.walk.playing.code) == (-9, None, None)
    assert b.alone()


@pytest.mark.parametrize("how", [signal.SIGKILL, signal.SIGSTOP])
def test_a_conductor_that_is_lost_between_two_jobs_costs_a_pass_of_the_gate(bench, monkeypatch, capsys, how):
    """It has ended, or it does not answer: the next generation begins a new block."""
    monkeypatch.setattr(run_block, "ANSWER_S", 1)
    b = bench()
    assert b.launch(ADMITTED).code == 0
    lost = b.walk.block.process
    lost.send_signal(how)
    r = b.launch(ADMITTED)
    assert (r.code, r.place["first"], r.place["index"]) == (0, "A-2", 0)
    assert lost.returncode == -signal.SIGKILL
    assert capsys.readouterr().out.startswith("the block is over after 1 of at most 3 generations: its conductor has ended")


def test_a_conductor_that_fails_between_two_jobs_says_why(bench, capsys):
    """Its own output goes nowhere then: the log of the job before is final. Here it ends by itself and has the time to write there; a supervisor stops it once it has its word."""
    b = bench()
    b.world.write_text(json.dumps({**read(b.world), "fails": 1}))
    first = b.launch(ADMITTED)
    why = b.walk.block.begins("A-2", [sys.executable, "-c", ""], str(b.run / "jobs/A-2_a00_0.log"))
    assert (first.code, b.walk.block.process.wait(60), first.file.read_text()) == (0, 1, first.text)
    b.walk.end_block(why)
    assert re.fullmatch(r"the block is over after 1 of at most 3 generations: its conductor failed: RuntimeError: made up, in two lines "
                        r"\(block_tiny\.py:\d+ looks < rl_run_block\.py:\d+ main\)\n", capsys.readouterr().out)


def test_a_conductor_that_fails_beside_a_job_says_why(bench, capsys):
    """As when it cannot open the log of a job that it has promised to start. The supervisor has no answer to wait for then, and hears it as the end of that job."""
    b = bench()
    assert b.launch(ADMITTED).code == 0
    b.walk.playing = job = b.walk.block.begins("A-2", [sys.executable, "-c", ""], str(b.run / "jobs/none.log"))
    assert (job.wait(), job.returncode) == (1, 1)
    b.walk.end_block(b.walk.block.why)
    assert "its conductor failed: FileNotFoundError: " in capsys.readouterr().out


def test_a_conductor_without_its_supervisor_starts_nothing_more(bench):
    """The end of its input is the end of the block, and a job that runs is not disturbed: it looks at its parents itself."""
    b = bench()
    assert b.launch(ADMITTED).code == 0
    block, log = b.walk.block, b.run / "jobs/A-2_a00_0.log"
    log.touch()
    job = {"label": "A-2", "argv": [sys.executable, "-c", "import time; time.sleep(1); print('made')"], "log": str(log)}
    block.link.sendall(json.dumps(job).encode() + b"\n")
    assert block.hears(60) == {"over": None}
    block.link.close()
    assert block.process.wait(60) != 0  # it had nobody to tell how the job ended
    assert log.read_text().splitlines()[2:] == ["made"]  # and says nothing of that where the job's words stand


def test_a_hold_and_the_end_of_the_walk_let_the_card_go(bench, monkeypatch, capsys):
    b = bench()
    assert b.launch(ADMITTED).code == 0
    b.walk.hold("A-2", 0)  # no marker: the block stays open
    assert b.walk.block is not None
    marker = b.at / "TB-HOLD"
    marker.touch()
    free: list[bool] = []

    def waits(_s: float) -> None:
        free.append(b.alone())
        marker.unlink()

    monkeypatch.setattr(run_control, "time", SimpleNamespace(sleep=waits, monotonic_ns=time.monotonic_ns))
    b.walk.hold("A-2", 0)
    assert free == [True]
    assert "the block is over after 1 of at most 3 generations: TB-HOLD lies beside the run" in capsys.readouterr().out


@pytest.mark.parametrize("fault", ["start", "parent", "lanes", "set"])
def test_a_conductor_that_no_supervisor_of_the_run_started_asks_nothing_of_the_gate(bench, fault):
    b = bench()
    command = run_block.argv(b.walk.si, "0" * 64 if fault == "start" else b.walk.start_hash, False)
    if fault == "parent":
        command = [sys.executable, "-c", f"import subprocess, sys; sys.exit(subprocess.Popen({command!r}, start_new_session=True).wait())"]
    if fault == "lanes":
        path = b.run / "start.json"
        path.write_text(path.read_text().replace('"lanes": 1', '"lanes": 2').replace('"lanes":1', '"lanes":2'))
        command = run_block.argv(b.walk.si, sha(path), False)
    env = {**os.environ, **({gpu_gate.ENV_PASSED: f"{os.getpid()}:rl_run_block"} if fault == "set" else {})}
    out = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, start_new_session=True, check=False)
    assert out.returncode == 1
    assert {"start": "not started by a run's supervisor", "parent": "wrong supervisor", "lanes": "the second lane is not built",
            "set": "fresh GPU check required"}[fault] in out.stderr
    assert "gpu_gate:" not in out.stdout + out.stderr


def test_a_job_knows_the_conductor_of_its_own_run(bench):
    b = bench()
    assert b.launch(ADMITTED).code == 0
    si, start, conductor = b.walk.si, b.walk.start_hash, b.walk.block.process.pid
    assert run_block.starter(si, start, conductor) == os.getpid()
    for args in ((si, "0" * 64, conductor), ({**si, "run": "/another"}, start, conductor), ({**si, "gpu_python": "/py"}, start, conductor), (si, start, os.getpid())):
        with pytest.raises(ValueError, match="not started by the conductor of a block"):
            run_block.starter(*args)


def test_the_conductor_asks_the_gate_for_what_the_start_record_says(monkeypatch, capsys):
    asked: list[Any] = []
    monkeypatch.setattr(rl_run_block, "require_gpu_idle", lambda tool, **kw: asked.append((tool, kw)) or SimpleNamespace(status="OK shared", readings={}))
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    for name in (gpu_gate.ENV_ALLOW, gpu_gate.ENV_PASSED, gpu_gate.ENV_TEST):
        monkeypatch.delenv(name, raising=False)
    for share in (True, False):
        assert rl_run_block.gate({"shared_need_mib": 7000}, share).status == "OK shared"
    assert asked == [("rl_run_block", {"device": "cuda", "shared_need_mib": n}) for n in (7000, None)]
    monkeypatch.setattr(rl_run_block, "require_gpu_idle", lambda *a, **kw: SimpleNamespace(status="OK allowed", readings={}))
    with pytest.raises(Exception, match="fresh GPU admission required"):
        rl_run_block.gate({"shared_need_mib": 7000})
    monkeypatch.setattr(rl_run_block, "require_gpu_idle", lambda *a, **kw: (_ for _ in ()).throw(SystemExit(8)))
    with pytest.raises(SystemExit):
        rl_run_block.gate({"shared_need_mib": 7000})
    assert capsys.readouterr().out == "RUN_GATE_REFUSED\n"
    assert run_block.argv({"gpu_python": "/py", "run": "/r"}, "ab", True)[-1] == "--own-gpu" != run_block.argv({"gpu_python": "/py", "run": "/r"}, "ab", False)[-1]


@pytest.mark.parametrize("alone", [False, True])
def test_a_job_that_asks_for_the_card_alone_gets_such_a_conductor(bench, alone):
    b = bench()
    r = b.launch(ADMITTED + "import os\nprint(open(f'/proc/{os.getppid()}/cmdline').read().split(chr(0))[-2])", more=["--own-gpu"] if alone else [])
    assert (r.code, r.text.splitlines()[-1] == "--own-gpu") == (0, alone)


# ── The next job, ahead of its turn ────────────────────────────────────────

ROOM = {"held_mib": 2128, "free_mib": 10722, "usable_share": 0.83, "host_gib": 26}  # two players beside a learn step
# A job as its conductor sees it. Started ahead it says that it has begun, waits for its turn and then puts its words into its log. Its number is its argument.
STARTS = ADMITTED + """import json, os, signal, socket, sys, time
n, fd = int(sys.argv[1]), os.environ.pop('RUN_STARTED_AHEAD', None)
def until(so, what):
    end = time.monotonic() + 60
    while not so():
        if time.monotonic() > end:
            sys.exit('60 seconds without this: ' + what)
        time.sleep(0.01)
def there(name):
    until(lambda: os.path.exists(name), name)
def ended(name):
    pid = open(name).read()
    def gone():
        try:
            return open(f'/proc/{pid}/stat').read().rpartition(')')[2].split()[0] == 'Z'
        except (FileNotFoundError, ProcessLookupError):
            return True
    until(gone, 'the end of ' + name)
if fd is not None:
"""
BEGINS = """    open(f'pid-{n}', 'w').write(str(os.getpid()))
    os.rename(f'pid-{n}', f'waits-{n}')
"""
WAITS = BEGINS + """    link, said = socket.socket(fileno=int(fd)), b''
    while not said.endswith(b'\\n'):
        said += link.recv(4096) or sys.exit('nobody is there')
"""
GOES = """    words, log = os.pread(1, 1 << 20, 0), os.open(json.loads(said)['log'], os.O_WRONLY | os.O_APPEND)
    os.dup2(log, 1)
    os.write(1, words + b'RUN_AHEAD {"players": 2}\\n')
"""
SEALS = "open(f'sealed-{n}', 'w').close()\n"  # the collect of this job
MEETS = SEALS + "there(f'waits-{n + 1}')\n"
WHOLE = STARTS + WAITS + GOES
# The same, and while it waits it holds the card's device, and so does a player of it.
HOLDING = STARTS + """    import subprocess
    device = open('/dev/full')
    player = subprocess.Popen(['sleep', '60'], stdin=device)
""" + WAITS + GOES + """    player.kill()
    player.wait()
"""


class Jobs(Bench):
    """A bench on which a job may be started ahead: these are known beforehand, as those of a walk."""

    def __init__(self, at: Path, monkeypatch: pytest.MonkeyPatch, *says: str, room: dict | None = None, **more: Any) -> None:
        super().__init__(at, monkeypatch, ahead={**ROOM, **(room or {})}, **more)
        self.says, self.marker = says, at / "TB-HOLD"
        self.walk.next_job = self.next_job

    def next_job(self, label: str) -> dict | None:
        n = int(label.partition("-")[2])
        return None if n == len(self.says) else {"label": f"A-{n + 1}", "argv": [sys.executable, "-c", self.says[n], str(n + 1)], "after": str(self.run / f"sealed-{n}"),
                                                 "unless": str(self.marker)}

    def makes(self) -> SimpleNamespace:
        return self.launch(self.says[self.n], [str(self.n + 1)])

    def pid(self, n: int) -> int:
        """Of the job that was started ahead as the ``n``th."""
        return int((self.run / f"waits-{n}").read_text())


@pytest.fixture
def jobs(tmp_path, monkeypatch) -> Iterator[Any]:
    made: list[Jobs] = []

    def make(*says: str, **more: Any) -> Jobs:
        made.append(Jobs(tmp_path / str(len(made)), monkeypatch, *says, **more))
        return made[-1]

    yield make
    for b in made:
        b.walk.end_block("the test ends")
    assert all(b.alone() for b in made)


def test_the_next_job_waits_beside_this_one_and_goes_on_in_its_turn(jobs):
    """Each log is what it is without: the block's words, the job's own word from the gate, its work. The gate, which refuses whoever else holds the card, knows
    those that wait for the block's own."""
    assert bt.DEVICE in HOLDING
    b = jobs(WHOLE + MEETS + "print('made 1')", HOLDING + MEETS + "print('made', os.getpid())", HOLDING + SEALS + "print('made 3')")
    first = b.makes()
    assert first.text.splitlines()[-4:] == ['RUN_AHEAD {"why": "it begins a block"}', "gpu_gate: rl_run_phase: OK inherited", "RUN_ADMITTED", "made 1"]
    b.shows(memory_used=3000 + ROOM["held_mib"])  # the players that wait
    second = b.makes()
    assert second.text.splitlines() == [
        f'RUN_BLOCK {{"conductor": {first.place["conductor"]}, "first": "A-1", "index": 1}}',
        'RUN_GPU {"foreign": [], "memory_used_mib": 5128, "own_mib": 2128, "status": "OK", "utilisation_pct": null}',
        "gpu_gate: rl_run_phase: OK inherited", "RUN_ADMITTED", 'RUN_AHEAD {"players": 2}', f"made {b.pid(2)}"]
    third = b.makes()
    assert third.place == {"conductor": first.place["conductor"], "first": "A-1", "index": 2}
    assert [(r.code, r.interrupted, run_block.ahead(r.text, "RUN")) for r in (first, second, third)] == [(0, None, 0), (0, None, 2), (0, None, 2)]
    for r in (first, second, third):
        b.walk.admission(r.text, 0)
    assert not (b.run / "waits-4").exists()  # a block of three


LEAVES = "it was started ahead and ended with "


@pytest.mark.parametrize(("case", "why"), [
    ("hold", "TB-HOLD lies beside the run"), ("card", "3000 of the card's 32607 MiB are in use, and the players and the learn step may take 24064"),
    ("memory", "25 GiB of the machine's memory are free, and 26 are wanted"), ("unsealed", "the generation before it ended first"),
    ("lost", LEAVES + "-9"), ("failed", LEAVES + "1"), ("other", "another job was started ahead"), ("gone", "it could not be started ahead: FileNotFoundError")])
def test_a_job_that_does_not_run_ahead_is_started_in_its_turn(jobs, case, why):
    """And its log says why."""
    dies = {"lost": "os.kill(os.getpid(), signal.SIGKILL)", "failed": "raise ValueError('no such net')"}.get(case)
    this = {"unsealed": "time.sleep(1)", "other": MEETS, "lost": MEETS + "ended('waits-2')", "failed": MEETS + "ended('waits-2')"}.get(case, SEALS + "time.sleep(1.5)")
    b = jobs(WHOLE + this, (WHOLE if dies is None else STARTS + "    print('it loads', flush=True)\n" + BEGINS + "    " + dies + "\n") + "print('made')",
             room={"free_mib": 24064} if case == "card" else None)
    if case == "hold":
        b.marker.touch()
    if case == "memory":
        b.world.write_text(json.dumps({**read(b.world), "memory_gib": 25}))
    if case == "gone":
        named = b.next_job
        b.walk.next_job = lambda label: None if (job := named(label)) is None else {**job, "argv": ["/no/such/program"]}
    assert b.makes().code == 0
    if case == "other":
        b.says = (b.says[0], b.says[1] + "\n")
    r = b.makes()
    assert (r.code, r.place["index"], r.text.splitlines()[-1]) == (0, 1, "made")
    said, = (x for x in r.text.splitlines() if x.startswith("RUN_AHEAD "))
    assert json.loads(said.partition(" ")[2])["why"].startswith(why)
    assert run_block.ahead(r.text, "RUN") == 0
    b.walk.admission(r.text, 0)
    lost = [x for x in r.text.splitlines() if x.startswith("ahead: ")]
    assert ("ahead: it loads" in lost, any("no such net" in x for x in lost)) == (dies is not None, case == "failed")
    if case == "other":
        assert not (Path("/proc") / str(b.pid(2))).exists()


STUBBORN = STARTS + "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" + BEGINS + "    time.sleep(60)\nprint('made')"


def test_a_hold_ends_a_job_that_waits_while_the_one_before_it_goes_on(jobs):
    b = jobs(WHOLE + MEETS + "open('../TB-HOLD', 'w').close()\nended('waits-2')\nprint('it is gone')", STUBBORN)
    r = b.makes()
    assert (r.code, r.text.splitlines()[-1]) == (0, "it is gone")
    b.marker.unlink()
    assert run_block._line(b.makes().text, "RUN_AHEAD") == {"why": "TB-HOLD lies beside the run"}


def test_a_job_that_waits_ends_before_its_memory_can_stop_the_supervisor(jobs):
    """With so little left the supervisor would pause the run at its next job. Once the players are gone it is free again."""
    b = jobs(WHOLE + MEETS + """at = '../programs/world.json'
world = json.load(open(at))
open(at + '.new', 'w').write(json.dumps({**world, 'memory_gib': 19}))
os.rename(at + '.new', at)
ended('waits-2')
print('it is gone')""", WHOLE + "print('made')", room={"host_gib": 1})
    r = b.makes()
    assert (r.code, r.text.splitlines()[-1]) == (0, "it is gone")
    assert run_block._line(b.makes().text, "RUN_AHEAD") == {"why": "only 19 GiB of the machine's memory are free, and the supervisor starts no job with less than 20"}


@pytest.mark.parametrize("waiting", [WHOLE, STUBBORN])
@pytest.mark.parametrize("how", ["failed", "killed", "conductor", "stop", "memory"])
def test_whatever_ends_the_block_ends_the_job_that_waits(jobs, monkeypatch, how, waiting):
    ends = {"failed": "sys.exit(3)", "killed": "os.kill(os.getpid(), signal.SIGKILL)", "conductor": "os.kill(os.getppid(), signal.SIGKILL)\ntime.sleep(60)",
            "stop": "open('ready', 'w').close()\ntime.sleep(60)", "memory": ""}[how]
    b = jobs(WHOLE + MEETS + ends, waiting)
    monkeypatch.setattr(vn_control, "stop_reason", lambda *a: "marker" if (b.run / "ready").exists() else None)
    r = b.makes()
    if how == "memory":
        b.shows(memory_used=gpu_gate.DEFAULT_MEMORY_CEILING_MIB + ROOM["held_mib"] + 1)
        assert "gpu_gate: rl_run_block: REFUSED: GPU memory.used" in b.makes().text  # the block was over, and the gate refused the next one
    else:
        assert (r.code, r.interrupted) == {"failed": (3, None), "killed": (-9, None), "conductor": (-9, None), "stop": (-15, "marker")}[how]
    assert not (Path("/proc") / str(b.pid(2))).exists()
    assert b.alone()


def test_a_job_that_is_lost_at_its_turn_leaves_its_words_to_the_log(jobs):
    """Marked: the log says that it was not let in, for it had not said so there itself."""
    b = jobs(WHOLE + MEETS, STARTS + WAITS + "    print('it goes', flush=True)\n    sys.exit(5)")
    assert b.makes().code == 0
    r = b.makes()
    assert (r.code, run_block.ahead(r.text, "RUN")) == (5, None)
    assert r.text.splitlines()[2:] == ["ahead: gpu_gate: rl_run_phase: OK inherited", "ahead: RUN_ADMITTED", "ahead: it goes"]
    assert not b.walk.admitted(r.text)


def test_no_job_waits_for_a_place_in_another_block(jobs):
    """The job after a block's last one begins the next block, with a pass of the gate of its own. Players that waited for it would hold the card that the gate looks at."""
    b = jobs(WHOLE + MEETS, WHOLE + SEALS + "time.sleep(1.5)", WHOLE + "print('made')", most=2)
    made = [b.makes() for _ in range(3)]
    assert [(r.code, r.place["first"], r.place["index"], run_block.ahead(r.text, "RUN")) for r in made] == [(0, "A-1", 0, 0), (0, "A-1", 1, 2), (0, "A-3", 0, 0)]
    assert not (b.run / "waits-3").exists()


def test_no_job_waits_beside_a_foreign_one(jobs, tmp_path):
    """The owner allows to share the card. Then every generation asks the gate anew, and nobody has reckoned with players that wait beside a learn step and a stranger."""
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    with Path(bt.DEVICE).open("w") as device:
        other = subprocess.Popen(["sleep", "600"], cwd=foreign, env={}, stdout=device)
    try:
        b = jobs(WHOLE + SEALS + "time.sleep(1.5)", WHOLE + "print('made')")
        b.world.write_text(json.dumps({**read(b.world), "foreign": other.pid}))
        leave = b.at / "home" / gpu_gate.SHARING_FILE.removeprefix("~/")
        leave.parent.mkdir(parents=True)
        leave.write_text(f"{datetime.datetime.now().astimezone().date()}\nforeign={foreign}\n")
        made = [b.makes() for _ in range(2)]
        gate = [json.loads(x.partition(" ")[2])["status"] for r in made for x in r.text.splitlines() if x.startswith("RUN_GPU ")]
        assert gate == ["OK shared"] * 2
        assert [(r.code, r.place["index"], run_block.ahead(r.text, "RUN")) for r in made] == [(0, 0, 0)] * 2
        assert not (b.run / "waits-2").exists()
    finally:
        other.kill()
        other.wait()


@pytest.fixture
def ahead(tmp_path, monkeypatch) -> Iterator[Any]:
    """The conductor's side of a job that may start ahead, in this process: its generation's collect is sealed, and there is room. ``card``: what is in use there,
    and how often somebody has looked."""
    card = SimpleNamespace(used=3000, looks=0)

    def memory() -> tuple[int, int]:
        card.looks += 1
        return card.used, 32607

    monkeypatch.setattr(gpu_gate, "card_memory_mib", memory)
    monkeypatch.setattr(vn_control, "mem_available_kib", lambda: 64 << 20)
    (tmp_path / "sealed").touch()
    x = rl_run_block.Ahead({"players_ahead": ROOM}, {"label": "A-2", "argv": ["sleep", "600"], "after": str(tmp_path / "sealed"), "unless": str(tmp_path / "TB-HOLD")},
                           str(tmp_path / "A-1.log"))
    yield SimpleNamespace(job=x, card=card)
    x.ends("the test ends")


def test_a_job_that_waits_ends_when_the_supervisor_is_lost(ahead, monkeypatch):
    """Whoever could ask for it is gone, and what a conductor does without its supervisor comes to its end with the job that runs."""
    ahead.job.looks()
    assert ahead.job.runs()
    monkeypatch.setattr(os, "getppid", os.getpid)  # as for one whose parent has ended: it has another
    ahead.job.looks()
    assert (ahead.job.why, ahead.job.process.returncode) == ("the supervisor has ended", -signal.SIGKILL)


def test_the_room_is_looked_for_once_when_the_collect_is_sealed(ahead):
    """What the learn step has taken since then would be charged a second time, and each look costs a call of nvidia-smi."""
    ahead.card.used = 17000
    for _ in range(3):
        ahead.job.looks()
        ahead.card.used = 3000
    assert ahead.card.looks == 1
    assert ahead.job.why == "17000 of the card's 32607 MiB are in use, and the players and the learn step may take 10722"


@pytest.mark.parametrize("asked", [True, False])
def test_players_hear_once_that_the_trainer_beside_them_has_made_its_first_update(monkeypatch, tmp_path, asked):
    """By its own stamp, whole and in the log of the job before theirs. What that log quotes was said by others."""
    monkeypatch.setattr(gpu_gate, "card_memory_mib", lambda: (3000, 32607))
    monkeypatch.setattr(vn_control, "mem_available_kib", lambda: 64 << 20)
    log, block = tmp_path / "A-1.log", {"players_ahead": True, "older_net": True, **({"trainer_first": True} if asked else {})}
    (tmp_path / "sealed").touch()
    log.write_text("RUN_ADMITTED\n")
    x = rl_run_block.Ahead({"players_ahead": ROOM, "block": block}, {"label": "A-2", "argv": ["sleep", "600"], "after": str(tmp_path / "sealed"), "unless": str(tmp_path / "TB-HOLD")}, str(log))
    first = phase_stamps.format_stamp(phase_stamps.Stamp("first_update", 1, 5, 6, 7, None, None))
    try:
        x.looks()
        assert x.runs()
        assert x.link is not None
        x.link.close()
        x.link, theirs = socket.socketpair()
        theirs.setblocking(False)

        def hears(said: str) -> bytes:
            with log.open("a") as f:
                f.write(said)
            x.looks()
            with contextlib.suppress(BlockingIOError):
                return theirs.recv(4096)
            return b""

        assert hears(f"{phase_stamps.QUOTED}{first}\n{first.replace('first_update', 'updates_started')}\n{first[:30]}") == b""
        assert hears(first[30:]) == b""
        assert hears("\n[trainer] ") == (b'{"begin": true}\n' if asked else b"")
        assert hears(f"x\n{first}\n") == b""
        x.goes("/its/log")
        assert theirs.recv(4096) == b'{"log": "/its/log"}\n'
        theirs.close()
    finally:
        x.ends("the test ends")


@pytest.mark.parametrize("hangs", [2, 3])
def test_a_card_that_does_not_answer_is_asked_three_times(ahead, monkeypatch, hangs):
    """nvidia-smi can take longer than the 20 seconds that it has, also beside a job that learns alone. That says nothing about the room."""
    answers = [*[subprocess.TimeoutExpired("nvidia-smi", 20)] * hangs, (3000, 32607), (3000, 32607)]
    asked: list[Any] = []

    def memory() -> tuple[int, int]:
        asked.append(answers.pop(0))
        if isinstance(asked[-1], Exception):
            raise asked[-1]
        return asked[-1]

    monkeypatch.setattr(gpu_gate, "card_memory_mib", memory)
    ahead.job.looks()
    assert ahead.job.why == "the card did not say how much of it is in use: TimeoutExpired: Command 'nvidia-smi' timed out after 20 seconds"
    for _ in range(4):
        ahead.job.looks()
    assert len(asked) == 3
    assert ahead.job.runs() is (hangs == 2)


def test_after_a_stop_no_job_is_started_ahead(tmp_path):
    """The stop is for the whole block. Its job may take a while to answer, and seal its collect in that time."""
    old, looked = signal.getsignal(signal.SIGTERM), []
    job = "import os, signal, sys, time\nos.kill(os.getppid(), signal.SIGTERM)\ntime.sleep(0.5)\nopen(sys.argv[1], 'w').close()\ntime.sleep(1)\n"  # its parent, ``plays``, listens already
    after: Any = SimpleNamespace(looks=lambda: looked.append((tmp_path / "stopped").exists()))
    try:
        assert rl_run_block.plays([sys.executable, "-c", job, str(tmp_path / "stopped")], None, after) == 0
    finally:
        signal.signal(signal.SIGTERM, old)
    assert True not in looked


@pytest.mark.parametrize("over", ["at its turn", "while it waits"])
def test_a_job_that_waits_ends_with_its_block(tmp_path, monkeypatch, over):
    """The conductor ends it before it gives the card back. The job's own guards are for a conductor that is lost."""
    write(tmp_path / "start.json", {"block": {"generations": 3, "lanes": 1}})
    did: list[Any] = []

    class Waits:
        def __init__(self, _: dict, job: dict, _log: str) -> None:
            self.job = job

        def is_for(self, job: dict) -> bool:
            return job["label"] == self.job["label"]

        def ends(self, why: str) -> None:
            did.append((self.job["label"], why))

    stubs = {"require": lambda *_: None, "gate": lambda *_, **__: SimpleNamespace(status="OK", readings={}), "looks": lambda *_: ("the card is in use", {}), "writes_to": lambda _: None,
             "says": lambda **x: did.append(x), "plays": lambda *_: int(over == "while it waits"), "alone_again": lambda _: True, "Ahead": Waits}
    for name, stub in stubs.items():
        monkeypatch.setattr(rl_run_block, name, stub)
    monkeypatch.setattr(vn_control, "require_supervisor", lambda *_: None)
    asked = [json.dumps({"label": f"A-{g}", "argv": [], "log": "", "next": {"label": f"A-{g + 1}"}}).encode() for g in (1, 2)]
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=asked))
    monkeypatch.setattr(sys, "argv", ["conductor", "--run", str(tmp_path), "--start-sha", "0" * 64])
    assert rl_run_block.main() == 0
    assert did[-2:] == [{"code": 1, "goes_on": False} if over == "while it waits" else {"over": "the card is in use"}, ("A-2", "the block is over")]


def test_the_log_and_the_sealed_collect_must_agree_on_the_players_that_loaded_ahead(tmp_path):
    """At every record and in a recount. A generation without an output has nothing to compare."""
    walk: Any = object.__new__(run_control.Run)
    walk.si, walk.dest = {"block": {"generations": 3, "lanes": 1, "players_ahead": True}}, lambda spec: tmp_path
    (tmp_path / "collect").mkdir()
    at = {"first": "A-1", "index": 0, "conductor": 7}

    def recorded(said: str | None, sealed: dict | None, done: bool = True) -> dict:
        (tmp_path / "collect/stats.json").unlink(missing_ok=True)
        if sealed is not None:
            write(tmp_path / "collect/stats.json", sealed)
        walk.trace = [{"attempt": 0, "code": 0, "gpu": {"status": "OK"}}]
        log = "\n".join([f"RUN_BLOCK {json.dumps(at)}", *([] if said is None else [f"RUN_AHEAD {said}"])])
        walk.in_its_place({"kind": "generation", "label": "A-1"}, {"block": at}, log, done)
        return walk.trace[-1]

    assert recorded('{"players": 2, "loading_seconds": 1.0}', {"loaded_ahead": 2})["players_ahead"] == 2
    assert recorded('{"why": "it begins a block"}', {})["players_ahead"] == 0
    assert "players_ahead" not in recorded(None, None)
    assert "players_ahead" not in recorded(None, {}, done=False)
    for said, sealed in (('{"players": 2}', {}), ('{"players": 2}', {"loaded_ahead": 1}), ('{"why": "it begins a block"}', {"loaded_ahead": 2}), (None, {})):
        with pytest.raises(ValueError, match="players had loaded ahead by the log of A-1, and not by its sealed collect"):
            recorded(said, sealed)


# ── The walk ───────────────────────────────────────────────────────────────


class Line(Made):
    """The table's whole walk in this process, with its real ``launch``: its conductors and its jobs are processes. A job looks at its parents and at the
    gate as a real one does, and makes its generation up (``block_tiny.makes``). ``kills``: block_tiny's, of a job or its conductor."""

    def __init__(self, at: Path, most: int | None, n: int = 5, kills: tuple[tuple[str, int, str], ...] = (), foreign: int | None = None) -> None:
        group = {} if most is None else {"block": {"generations": most, "lanes": 1}}
        super().__init__(at, {**rt.a_chain(n=n), "name": "TB", **group}, chain={"fork": {"base": 9}, "links": [], "readings": []})
        self.patches = [p for p in self.patches if getattr(p, "attribute", None) not in ("launch", "_controls")]
        permit = {**read(self.permit), "gpu_python": sys.executable}
        self.permit.unlink()
        write(self.permit, permit)
        here = at / "programs"
        here.mkdir()
        made = bt.programs(here, conductor=("alone", "holds"), job=("alone", "makes"))
        write(here / "world.json", {"top": os.getpid(), "programs": made, "foreign": foreign, "kills": [dict(zip(("stage", "generation", "who"), x, strict=True)) for x in kills]})
        self.card = here / "card.json"
        bt.shows(self.card)
        env = {bt.WORLD: str(here / "world.json"), "HOME": str(at)}
        self.patches += [patch.object(run_control.Run, "PHASE", Path(made["job"])), patch.object(run_block, "PROGRAM", Path(made["conductor"])), patch.dict(os.environ, env),
                         patch.object(run_control.Run, "GATE_WAIT_S", 0)]  # a refusal, which no test here expects, is a pause at once
        for name in (gpu_gate.ENV_ALLOW, gpu_gate.ENV_PASSED, gpu_gate.ENV_TEST):
            assert name not in os.environ

    def jobs(self) -> dict[str, dict]:
        return {j["name"]: j for j in read(self.run / "end.json")["jobs"]}

    def places(self) -> list[tuple[str, int]]:
        """(the block's first generation, the place in it) of every sealed generation."""
        return [(j["block"]["first"], j["block"]["index"]) for name, j in self.jobs().items() if not name.startswith("I_") and (j["code"] == 0 or j["recovered"])]


@pytest.fixture(scope="module")
def sealed(tmp_path_factory) -> Iterator[SimpleNamespace]:
    """Generations 10 to 14 in blocks of three, and what the walk said."""
    said = io.StringIO()
    with patch.object(run_table, "N_MIN", 1), Line(tmp_path_factory.mktemp("line").resolve(), 3) as w:
        with contextlib.redirect_stdout(said):
            assert w.start() == 0
        yield SimpleNamespace(w=w, said=said.getvalue())


def test_a_line_in_blocks(sealed):
    """Every generation has its own request, log, record and receipt."""
    w = sealed.w
    assert w.places() == [("A-10", 0), ("A-10", 1), ("A-10", 2), ("A-13", 0), ("A-13", 1)]
    assert [x for x in sealed.said.splitlines() if x.startswith("the block")] == [
        "the block is over after 3 of at most 3 generations: it has made its 3 generations", "the block is over after 2 of at most 3 generations: the walk is at its end"]
    start, checks = read(w.run / "start.json"), Checks(w.table, 1)
    assert start["block"] == {"generations": 3, "lanes": 1}
    assert checks.registered(start)
    assert not any(checks.registered({**start, "block": other}) for other in (None, {"generations": 4, "lanes": 1}))
    records = {p.stem: read(p) for p in sorted((w.run / "jobs").glob("*.json"))}
    assert {k: r.get("block") for k, r in records.items()} == {k: j.get("block") for k, j in w.jobs().items()}
    assert "block" not in records["I_a00_0"]
    assert {r["code"] for r in records.values()} == {0}
    assert not bt.left(w.run)
    out = w.recount()
    assert [out[k] for k in ("generation", "replays", "stopped_lines", "rejected")] == [14, 0, {}, {}]


def test_the_supervisor_names_the_job_after_this_one_and_what_forbids_it(sealed):
    """For the conductor, which starts it ahead (``Ahead``): as it will ask for it in its turn, when it may start, and the HOLD that the run itself waits for."""
    w = sealed.w
    walk = run_control.Run.of(Checks(w.table, 1))(read(w.run / "start.json"), False)
    for g in (12, 13):
        folder, asked = w.run / f"A/loop/gen_{g:04d}", read(w.run / f"jobs/A-{g + 1}_a00_0.json")["request"]
        assert (folder / "phase.json").exists()
        assert walk.next_job(f"A-{g}") == {"label": f"A-{g + 1}", "argv": asked["argv"], "after": str(folder / "collect/manifest.json"), "unless": str(w.run.parent / "TB-HOLD")}
    assert walk.next_job("A-14") is None  # the last
    walk.si = {**walk.si, "seal_beside_ends": True}  # then the seal is there while those players still end, and two crews must not meet on the card
    after = walk.next_job("A-12")
    assert after is not None
    assert after["after"] == str(w.run / "A/loop/gen_0012/collect/players_ended.json")


def test_a_line_without_blocks_knows_nothing_of_them(tmp_path, capfd):
    with Line(tmp_path, None, n=2) as w:
        assert w.start() == 0
        w.recount()
        start, checks = read(w.run / "start.json"), Checks(w.table, 1)
        assert "block" not in start
        assert [checks.registered({**start, **more}) for more in ({}, {"block": {"generations": 2, "lanes": 1}})] == [True, False]
        assert all("block" not in r for r in w.jobs().values())
        assert all("rl_run_block" not in p.read_text() for p in (w.run / "jobs").iterdir())
    assert "the block" not in capfd.readouterr().out


@pytest.mark.parametrize(("stage", "who", "codes", "word"), [
    ("placed", "conductor", [75, 0], run_control.NOT_PLAYED),  # the conductor's words in a log are one write: half of them would hold up every resume
    ("begun", "conductor", [75, 0], run_control.NOT_PLAYED), ("begun", "job", [75, 0], run_control.NOT_PLAYED),
    ("played", "conductor", [75, 0], "failed"), ("played", "job", [75, 0], "failed"),
    ("done", "conductor", [0], run_control.CONDUCTOR), ("done", "job", [13], "failed")])
def test_a_lost_process_of_a_block(tmp_path, stage, who, codes, word):
    """What happens is what happened without blocks: a job lost before its first move is a pause, one lost later a failure that is played again, and one that was
    killed with everything written ends the run. A conductor counts as its job, but a job that had finished is sealed, for its conductor's end says nothing of it."""
    with Line(tmp_path, 4, n=4, kills=((stage, 11, who),)) as w:
        got = [w.start()]
        assert not bt.left(w.run)
        while got[-1] == 75 and len(got) < 4:
            got.append(w.resume())
        assert got == codes
        rec = read(w.run / "jobs/A-11_a00_0.json")
        assert (rec["code"], rec["interrupted"], rec["complete"], rec["block"]["index"]) == (-9, word, stage == "done", 1)
        if codes == [13]:
            assert "left a complete output" in read(w.run / "stopped.json")["reason"]
            return
        assert w.places() == [("A-10", 0), *([("A-11", 0), ("A-11", 1), ("A-11", 2)] if len(codes) == 2 else [("A-10", 1), ("A-12", 0), ("A-12", 1)])]
        assert w.recount()["replays"] == (word == "failed")


def test_a_pause_in_a_block_and_a_supervisor_that_is_lost(tmp_path):
    """A marker between two jobs ends the block with the walk. A supervisor that is gone leaves a finished job without a record: the resume seals it, in its
    place, and begins a new block."""
    with Line(tmp_path, 5) as w:
        real = run_control.Run.classify

        def lost(run: Any, spec: dict, rec: dict, text: str) -> None:
            if spec["label"] == "A-11" and rec["attempt"] == 0:
                raise vp_tiny.SupervisorLost
            real(run, spec, rec, text)
            if spec["label"] == "A-12" and rec["attempt"] == 1:
                (w.run / "PAUSE").touch()

        with patch.object(run_control.Run, "classify", lost):
            with pytest.raises(vp_tiny.SupervisorLost):
                w.start()
            assert not bt.left(w.run)
            assert w.resume() == 75
            assert not bt.left(w.run)
            (w.run / "PAUSE").unlink()
            assert w.resume() == 0
        assert w.places() == [("A-10", 0), ("A-10", 1), ("A-12", 0), ("A-13", 0), ("A-13", 1)]
        assert w.jobs()["A-11_a00_0"]["recovered"] == "launch log mtime only; start unknown"
        w.recount()


def test_a_line_beside_a_foreign_job_asks_the_gate_for_every_generation(tmp_path):
    """The owner allows to share the card. A block that began beside a foreign job is over after its first generation; one that began after that job's end goes on."""
    foreign, leave = tmp_path / "foreign", tmp_path / "line" / gpu_gate.SHARING_FILE.removeprefix("~/")
    for folder in (foreign, leave.parent):
        folder.mkdir(parents=True)
    leave.write_text(f"{datetime.datetime.now().astimezone().date()}\nforeign={foreign}\n")
    with Path(bt.DEVICE).open("w") as device:
        other = subprocess.Popen(["sleep", "600"], cwd=foreign, env={}, stdout=device)
    real = run_control.Run.classify

    def ends(run: Any, spec: dict, rec: dict, text: str) -> None:
        real(run, spec, rec, text)
        if spec["label"] == "A-11":
            other.kill()
            other.wait()

    try:
        with patch.object(run_control.Run, "classify", ends), Line(tmp_path / "line", 4, n=4, foreign=other.pid) as w:
            assert w.start() == 0
            assert w.places() == [("A-10", 0), ("A-11", 0), ("A-12", 0), ("A-12", 1)]
            assert [j["gpu"]["status"] for name, j in w.jobs().items() if name.startswith("A-")] == ["OK shared", "OK shared", "OK", "OK"]
            w.recount()
    finally:
        other.kill()
        other.wait()


class Skips:
    """The real clock, but the pause between two tries of a job is over at once and counts as five minutes."""

    def __init__(self) -> None:
        self.ns = 0

    def sleep(self, s: float) -> None:
        if s < 1:
            time.sleep(s)
        else:
            self.ns += 300 * vm_control.NS

    def __getattr__(self, name: str) -> Any:
        real = getattr(time, name)
        return (lambda: real() + self.ns) if name in ("time_ns", "monotonic_ns") else real


def test_while_the_gate_refuses_the_last_line_says_that_the_run_waits(tmp_path):
    """Whoever watches the log goes by its last line. One stands there from the first refusal on, and a new one every ten minutes, as without blocks."""
    said, last = io.StringIO(), []
    classify, waits = run_control.Run.classify, run_control.Run.waits

    def taken(run: Any, spec: dict, rec: dict, text: str) -> None:
        classify(run, spec, rec, text)
        if spec["label"] == "A-10":
            bt.shows(w.card, memory_used=9000)

    def waited(run: Any, *a: Any) -> None:
        waits(run, *a)
        last.append(said.getvalue().splitlines()[-1])
        if len(last) == 4:
            bt.shows(w.card)

    with patch.object(run_table, "N_MIN", 1), patch.object(run_control.Run, "classify", taken), patch.object(run_control.Run, "waits", waited), \
            Line(tmp_path, 3, n=2) as w, patch.object(run_control.Run, "GATE_WAIT_S", None), patch.object(vn_control, "time", Skips()):
        with contextlib.redirect_stdout(said):
            assert w.start() == 0
        assert w.places() == [("A-10", 0), ("A-11", 0)]
        assert w.recount()["refusals"] == 4
    assert [x.partition(" gpu_gate")[0] for x in last] == [f"waiting for {ago} min: the GPU for A-11, refused {n} times." for ago, n in ((0, 1), (0, 1), (10, 3), (10, 3))]
    assert [x.partition("generations: ")[2][:15] for x in said.getvalue().splitlines() if x.startswith("the block")] == ["GPU memory.used", "the walk is at "]


PLACE, PASS = "which follows on nothing", "no full pass of the gate at the beginning of the block"


@pytest.mark.parametrize(("label", "edit", "why"), [
    ("A-11", {"index": 2}, PLACE), ("A-12", {"index": 1}, PLACE), ("A-11", {"conductor": 1}, PLACE), ("A-11", {"first": "A-11"}, PLACE), ("A-10", {"first": "A-9"}, PLACE),
    ("A-11", {"index": 0}, PASS), ("A-13", {"index": 3}, PASS), ("A-11", None, "a generation outside a block")])
def test_the_audit_finds_a_generation_out_of_its_place(sealed, label, edit, why):
    """The log is the evidence. It says another place than it had, and the record agrees with it."""
    path = sealed.w.run / f"jobs/{label}_a00_0.log"
    rec = path.with_suffix(".json")
    text, old = path.read_text(), rec.read_text()
    at: Any = run_block.place(text, "RUN")

    def finds(log: str, block: dict | None) -> dict:
        path.write_text(log)
        rec.write_text(json.dumps({**{k: x for k, x in json.loads(old).items() if k != "block"}, "log": sha(path), **({} if block is None else {"block": block})}))
        return run_control.Run.of(Checks(sealed.w.table, 1))(read(sealed.w.run / "start.json"), False).finish()

    try:
        assert finds(text, at)["jobs"]
        if edit is None:
            alone = "gpu_gate: rl_run_phase: OK\n" + "".join(x + "\n" for x in text.splitlines() if x.startswith(("RUN_GPU", "RUN_ADMITTED", "[simple_rl]")))
            with pytest.raises(ValueError, match=why):
                finds(alone, None)
            return
        with pytest.raises(ValueError, match="the job's place in its block"):
            finds(text, {**at, **edit})
        with pytest.raises(ValueError, match=why):
            finds(text.replace(json.dumps(at, sort_keys=True), json.dumps({**at, **edit}, sort_keys=True)), {**at, **edit})
    finally:
        path.write_text(text)
        rec.write_text(old)


# ── The logs ───────────────────────────────────────────────────────────────


def test_a_generation_follows_on_the_one_before_it_or_begins_a_block():
    ok = {"status": "OK"}
    at = {"first": "A-5", "index": 0, "conductor": 77}
    first = {"block": at, "gpu": ok, "code": 0, "attempt": 0}
    second = {**first, "block": {**at, "index": 1}}

    def follows(job: dict, before: dict, label: str = "A-6", most: int = 4) -> bool:
        return run_block.follows(job, before, label, most)

    assert follows(first, {}, "A-5")
    assert follows(second, first)
    assert follows({**first, "gpu": {"status": "OK shared"}}, {}, "A-5")
    assert not follows(first, {}, "A-6")  # it says that another one began the block
    for job, before in ((second, {}), (second, second), (second, {**first, "code": -9}), (second, {**first, "code": None}), (second, {**first, "attempt": 1}),
                        (second, {**first, "block": {**at, "conductor": 78}}), (second, {**first, "block": {**at, "first": "A-4"}}),
                        (second, {**first, "gpu": {"status": "OK shared"}}), ({**second, "gpu": {"status": "OK shared"}}, first),
                        (second, {k: x for k, x in first.items() if k != "block"}), ({**first, "block": {**at, "index": 2}}, first)):
        assert not follows(job, before), (job, before)
    assert not follows(second, first, most=1)


FULL = 'gpu_gate: rl_run_block: note: idle\ngpu_gate: rl_run_block: OK\nRUN_BLOCK {"conductor": 7, "first": "A-5", "index": 0}\nRUN_GPU {"status": "OK"}\n'
NEXT = 'RUN_BLOCK {"conductor": 7, "first": "A-5", "index": 1}\nRUN_GPU {"status": "OK"}\n'
IN = "gpu_gate: rl_run_phase: OK inherited\nRUN_ADMITTED\n"
REFUSED = "gpu_gate: {0}: REFUSED: a process\ngpu_gate: {0}: refused to start GPU work now\nRUN_GATE_REFUSED\n"


@pytest.mark.parametrize(("log", "code", "holds"), [
    (FULL + IN, 0, True), (NEXT + IN, 0, True), (FULL.replace('OK\n', 'OK shared\n', 1).replace('"OK"', '"OK shared"') + IN, 0, True),
    (REFUSED.format("rl_run_block"), 8, True), (NEXT + REFUSED.format("rl_run_phase"), 8, True),
    (IN, 0, False), (NEXT.partition("\n")[2] + IN, 0, False), (NEXT.partition("\n")[0] + "\n" + IN, 0, False),  # no conductor, no place, no look at the card
    (NEXT.replace("1}", "0}") + IN, 0, False), ("gpu_gate: rl_run_block: OK\n" + NEXT + IN, 0, False),  # a beginning without a pass, a pass in the middle
    (FULL.replace("block: OK", "block: OK allowed") + IN, 0, False), (FULL.replace('"OK"', '"OK shared"') + IN, 0, False),
    (FULL.replace("block: OK", "block: OK allowed").replace('"OK"', '"OK allowed"') + IN, 0, False), (NEXT.replace('"OK"', '"OK allowed"') + IN, 0, False),
    ("gpu_gate: rl_run_block: OK\nRUN_ADMITTED\n", 0, False),
    (FULL, 0, False), (FULL + "gpu_gate: rl_run_phase: OK\nRUN_ADMITTED\n", 0, False), (FULL + IN + "RUN_ADMITTED\n", 0, False),
    (NEXT + NEXT + IN, 0, False), (FULL + IN, 8, False), (REFUSED.format("rl_run_block"), 0, False), (FULL + IN + "BUSY-GPU OVERRIDE\n", 0, False)])
def test_what_the_log_of_a_job_in_a_block_must_say_of_the_gate(log, code, holds):
    walk: Any = object.__new__(run_control.Run)
    walk.si = {"block": {"generations": 4, "lanes": 1}}
    if holds:
        walk.admission(log, code)
        assert walk.admitted(log) is (code == 0)
        return
    with pytest.raises(ValueError):  # noqa: PT011
        walk.admission(log, code)
    assert code == 8 or not walk.admitted(log)


def test_a_run_without_blocks_does_not_know_their_logs():
    walk: Any = object.__new__(run_control.Run)
    walk.si = {}
    assert walk.admitted(rt.Walk.LOG)
    assert not walk.admitted(FULL + IN)


# ── The job's own check ────────────────────────────────────────────────────


def test_a_job_inherits_only_the_pass_of_its_conductor(tmp_path, monkeypatch, capsys):
    says = SimpleNamespace(status="OK inherited", readings={})
    monkeypatch.setattr(rl_run_phase, "require_gpu_idle", lambda *a, **kw: says)
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delenv(gpu_gate.ENV_ALLOW, raising=False)
    passed = f"{os.getppid()}:rl_run_block"

    def gate(value: str | None, block: bool = True, **job: bool) -> str:
        (tmp_path / "start.json").write_text(json.dumps({"shared_need_mib": 7000, **({"block": {"generations": 4, "lanes": 1}} if block else {})}))
        monkeypatch.setenv(gpu_gate.ENV_PASSED, value or "")
        if value is None:
            monkeypatch.delenv(gpu_gate.ENV_PASSED)
        rl_run_phase.gate(tmp_path, **job)
        return capsys.readouterr().out

    for value in (passed, passed + ":shared"):
        assert gate(value) == "RUN_ADMITTED\n"
    for value in (f"{os.getpid()}:rl_run_block", f"{os.getppid()}:arena", ""):
        with pytest.raises(Exception, match="not the pass of the block's conductor"):
            gate(value)
    for other in ({"block": False}, {"identity": True}):
        with pytest.raises(Exception, match="fresh GPU check required"):
            gate(passed, **other)
    with pytest.raises(Exception, match="fresh GPU admission required"):
        gate(None)
    says.status = "OK"
    with pytest.raises(Exception, match="not the pass of the block's conductor"):
        gate(passed)  # its own full pass beside the conductor
    assert gate(None) == gate(None, identity=True) == 'RUN_GPU {"status": "OK"}\nRUN_ADMITTED\n'


# rl_run_phase.goes_ahead with players that are none, once for each word on the command line. What it did goes to the file that is named first.
WAITS_FOR_ITS_TURN = """import json, os, socket, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
out, run, *cases = sys.argv[1:]
from chess_anti_engine.simple_rl import collect, compiled_forward, players_ahead
from chess_anti_engine.stockfish import uci
from scripts import rl_run_phase
from scripts.tied_prepare import sha
did, case = [], ''
class Crew:
    @classmethod
    def of(cls, folder, g, checkpoint, settings):
        did.append(['loads', str(folder), g, str(checkpoint), settings.forward_form])
        return cls()
    def lost(self):
        return 'collect process 1 ended while it loaded' if case == 'lost' else None
    def says(self, log):
        return {'players': 2}
    def end(self):
        did.append('ends its players')
    def __enter__(self):
        return self
    def __exit__(self, *_):
        self.end()
def phase(run, line, g):
    loop = run / line / 'loop'
    return SimpleNamespace(collect={**settings, 'forward_form': 'lean16_compiled' if case == 'due' else 'module'}, loop=loop, d=loop / f'gen_{g:04d}', g=g, prev=loop / f'gen_{g - 1:04d}')
uci._child_reap_guard = lambda pid: did.append(['bound to', pid])
rl_run_phase.gate = lambda run, share: did.append(['the gate', share])
players_ahead.Crew, compiled_forward.why_fill = Crew, lambda folder: f'nothing in {folder.name}'
settings, said = json.loads((Path(run) / 'settings.json').read_text()), {}
sys.argv = ['job', '--start-sha', sha(Path(run) / 'start.json'), '--line', 'A', '--generation', '12']
for case in cases:
    did.clear()
    log = Path(run) / f'{case}.log'
    log.write_text('the conductor\\n')
    words = tempfile.TemporaryFile()
    os.dup2(words.fileno(), 1)
    ours, theirs = socket.socketpair()
    print('before its turn', flush=True)
    if case != 'alone':
        ours.sendall(json.dumps({'log': str(log)}).encode() + b'\\n')
    ours.close()
    try:
        with rl_run_phase.goes_ahead(Path(run), SimpleNamespace(phase=phase), theirs.detach()) as crew:
            did.append('no players' if crew is None else 'its players')
            print('in its turn', flush=True)
            if case == 'fails':
                raise ValueError('a check of its own')
    except (ValueError, SystemExit) as exc:
        did.append(str(exc))
    said[case] = {'did': [*did], 'log': log.read_text().splitlines()}
Path(out).write_text(json.dumps(said))
"""


def test_what_a_job_does_before_its_turn_and_with_what_it_goes_on(tmp_path):
    """It dies with its conductor, asks the gate before it loads anything, and ends its players itself, however it ends. When one of them is lost, or their programs are due
    to be made anew, it goes on as a job that was started then, and its log says why."""
    from dataclasses import asdict

    from tests.test_collect_compiled_forward import _settings

    write(tmp_path / "start.json", {"players_ahead": ROOM})
    (tmp_path / "settings.json").write_text(json.dumps(asdict(_settings())))
    env = gpu_free_env({**os.environ, "PYTHONPATH": str(bt.ROOT), gpu_gate.ENV_PASSED: f"{os.getpid()}:rl_run_block"})
    subprocess.run([sys.executable, "-c", WAITS_FOR_ITS_TURN, str(tmp_path / "out.json"), str(tmp_path), "whole", "lost", "due", "fails", "alone"], env=env, cwd=tmp_path, check=True)
    got, loop = read(tmp_path / "out.json"), tmp_path / "A/loop"
    begins = [["bound to", os.getpid()], ["the gate", True]]
    loads = ["loads", str(loop / "gen_0011/collect"), 11, str(loop / "gen_0010/train/model_avg.pt"), "module"]
    assert {k: x["did"] for k, x in got.items()} == {
        "whole": [*begins, loads, "its players", "ends its players"], "lost": [*begins, loads, "ends its players", "no players", "ends its players"], "due": [*begins, "no players"],
        "fails": [*begins, loads, "its players", "ends its players", "a check of its own"], "alone": [*begins, loads, "ends its players", "the conductor has ended the block"]}
    why = {"lost": "collect process 1 ended while it loaded", "due": "the compiled programs are due to be made anew: nothing in forward-cache"}
    for k, x in got.items():
        told = json.dumps({"why": why[k]} if k in why else {"players": 2})
        assert x["log"] == ["the conductor", *([] if k == "alone" else ["before its turn", f"RUN_AHEAD {told}", "in its turn"])]


# ── The table ──────────────────────────────────────────────────────────────


def test_a_table_may_ask_for_blocks_and_every_other_table_stays_as_it_is(monkeypatch):
    monkeypatch.setattr(run_table, "N_MIN", 1)
    chain = rt.a_chain()
    asks = {**chain, "block": {"generations": 12, "lanes": 1}}
    assert run_table.Table(chain).block is None
    assert run_table.Table(asks).block == {"generations": 12, "lanes": 1}
    assert run_table.Table(asks).digest != run_table.Table(chain).digest
    assert "block" in run_table.block(asks)
    for flag in (True, False):
        table = run_table.Table({**chain, "block": {**asks["block"], "players_ahead": flag}})
        assert table.block == {"generations": 12, "lanes": 1, "players_ahead": flag}
        assert table.digest != run_table.Table(asks).digest
        assert "`block.players_ahead`" in run_table.block(table.table)
    for value, why in (({"generations": 12, "lanes": 1, "players_ahead": 1}, "block.players_ahead"), ({"generations": 12, "lanes": 1, "players_ahead": None}, "block.players_ahead"),
                       ({"generations": 12, "lanes": 2}, "the second lane is not built"), ({"generations": 12, "lanes": 3}, "block.lanes"),
                       ({"generations": 1, "lanes": 1}, "block.generations"), ({"generations": 12.0, "lanes": 1}, "block.generations"),
                       ({"generations": 12}, "lanes"), ({"lanes": 1}, "generations"), ({"generations": 12, "lanes": 1, "ahead": 1}, "ahead"),
                       ({"generations": True, "lanes": 1}, "block.generations"), (None, "block"), ({}, "block")):
        with pytest.raises((ValueError, KeyError, TypeError), match=why):
            run_table.Table({**chain, "block": value})
    with pytest.raises(ValueError, match="only a chain's generations are made in blocks"):
        run_table.Table({**rt.after_a(), "block": {"generations": 2, "lanes": 1}})


# ── The gate's look between two jobs ───────────────────────────────────────


def test_a_conductor_looks_again_only_while_it_may_go_on(monkeypatch):
    looked: list[int] = []
    monkeypatch.setattr(gpu_gate, "still_alone", lambda **how: looked.append(len(how["queries"])) or (None, 3000))
    start = {"block": {"generations": 3, "lanes": 1}}
    assert rl_run_block.looks(start, 2, "OK") == (None, {"status": "OK", "memory_used_mib": 3000, "utilisation_pct": None, "foreign": []})
    assert rl_run_block.looks(start, 3, "OK") == ("it has made its 3 generations", {})
    assert rl_run_block.looks(start, 1, "OK shared") == ("the gate passed beside a foreign job, and each generation asks it anew", {})
    assert len(looked) == 1


def test_a_conductor_does_not_ask_the_card_while_its_players_play(monkeypatch):
    """Only then. One that waits for its turn may have players that have not begun, and those hold their memory and are no reason not to ask. The look at the processes stays."""
    looked: list[dict[str, Any]] = []
    monkeypatch.setattr(gpu_gate, "still_alone", lambda queries, **how: looked.append(how) or ("somebody", None))
    start = {"block": {"generations": 3, "lanes": 1, "players_ahead": True}, "players_ahead": {"held_mib": 6384}}
    seen = {"status": "OK", "memory_used_mib": None, "utilisation_pct": None, "foreign": []}
    assert rl_run_block.looks(start, 1, "OK", waits=True, playing=True) == ("somebody", {**seen, "own_mib": 6384, "not_asked": "its players play already"})
    assert rl_run_block.looks(start, 1, "OK") == ("somebody", seen)
    older = {**start, "block": {**start["block"], "older_net": True, "trainer_first": True}}
    assert rl_run_block.looks(older, 1, "OK", waits=True) == ("somebody", {**seen, "own_mib": 6384})
    assert looked == [{"asks": False}, {}, {"own_mib": 6384}]


@pytest.mark.parametrize("playing", [False, True])
def test_the_log_names_a_query_that_was_let_be(monkeypatch, playing):
    monkeypatch.setattr(gpu_gate, "still_alone", lambda queries, **how: queries.append("pid 7: nvidia-smi") or (None, 3000))
    why, seen = rl_run_block.looks({"block": {"generations": 3, "lanes": 1}}, 1, "OK", playing=playing)
    assert (why, seen["queries"]) == (None, ["pid 7: nvidia-smi"])


# ── The end of a block ─────────────────────────────────────────────────────


def test_the_reason_is_said_before_anything_is_ended(bench, monkeypatch, capsys):
    """An end that takes minutes, or fails, hides it from nobody."""
    b, real = bench(), run_block.stop_child_group
    assert b.launch(ADMITTED).code == 0
    said: list[str] = []

    def fails(*_: Any, **_how: Any) -> None:
        said.append(capsys.readouterr().out)
        raise child_group.ChildGroupAlive("the group is still running")

    monkeypatch.setattr(run_block, "stop_child_group", fails)
    with pytest.raises(child_group.ChildGroupAlive):
        b.walk.end_block("a foreign job")
    assert said == ["the block is over after 1 of at most 3 generations: a foreign job\n"]
    real(b.walk.playing.block.process)


def test_whatever_ends_a_block_gives_the_driver_its_time(bench, monkeypatch):
    """The supervisor's end of a block, and its stop of a job in one. A job outside a block is stopped as ever."""
    asked: list[dict[str, Any]] = []
    for where in (run_block, vn_control):
        real = where.stop_child_group
        monkeypatch.setattr(where, "stop_child_group", lambda child, real=real, **how: asked.append(how) or real(child, **how))
    b, its_time = bench(), {"kill_wait": run_block.ENDING_S}
    assert b.launch(ADMITTED).code == 0
    assert asked == [its_time]  # that nothing of the job is left
    b.walk.end_block("the test ends it")
    assert b.launch(ADMITTED + "import sys\nsys.exit(1)\n").code == 1
    assert asked == [its_time] * 3
    assert bench(block=False).launch(ADMITTED).code == 0
    assert asked[3:] == [{}]


def test_players_play_already_when_their_mark_lies_in_their_folder(tmp_path):
    job = {"label": "A-7", "folder": str(tmp_path / "gen_0007")}
    assert not rl_run_block.plays_already({"label": "A-7"})  # a line without early play
    assert not rl_run_block.plays_already(job)
    run_block.begins_early(tmp_path / "gen_0007")
    assert rl_run_block.plays_already(job)
    (tmp_path / "gen_0007" / run_block.EARLY).unlink()
    assert not rl_run_block.plays_already(job)


def test_why_no_player_had_begun_before_a_turn():
    def log(index: int, **said: Any) -> str:
        return f"RUN_BLOCK {json.dumps({'first': 'A-5', 'index': index, 'conductor': 1})}\nRUN_AHEAD {json.dumps(said)}\n"

    late = "its turn came before the first update of the trainer beside it was heard of"
    for said, why in ((log(1, players=2, not_early=late), late), (log(2, why="a player was lost"), "a player was lost"), (log(1, players=2), ""), (log(0, why="it begins a block"), None),
                      (log(1, players=2, played_seconds=4.0), None), (log(1, why="another plan", thrown_away={"seconds": 3.0, "to": "x"}), None), ("", None)):
        assert run_block.not_early(said, "RUN") == why
