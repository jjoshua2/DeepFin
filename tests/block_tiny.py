"""A tiny line (tests/run_tiny.py) made by real processes on the CPU: the supervisor's own command, the conductors of its blocks and the jobs of
its generations, which find each other, stop each other and outlive each other as in a real run.

Each of the three is started from a small program file with a name of its own (``World``), because the GPU gate of a real run on the
same host goes by the names of the real ones. It puts the stand-ins of run_tiny and vp_tiny in place in its process and calls the real
program's ``main``. Replaced beside those: the card (a device that every host has, and numbers from a file in place of nvidia-smi's), the
part of the process table that the gate looks at (this test's own processes), and the identity collect. Real are the gate's rules, the
checks of a job on its parents, every start, every signal and every wait."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import multiprocessing
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from chess_anti_engine.simple_rl import collect, held_memory, phase_stamps, players_ahead
from chess_anti_engine.utils import gpu_gate
from scripts import rl_run_block, rl_run_phase, rl_vn_phase, run_ahead, run_block, run_checks, run_control, run_reading, run_table, vm_control, vn_control, vo_search, vp_values
from scripts.simple_rl_collect_gates import content_digest
from scripts.tied_prepare import read, sha, write
from tests import run_tiny as rt
from tests import vp_tiny
from tests.held_stand_in import LearnsOnACard

ROOT = Path(__file__).resolve().parents[1]
WORLD = "BLOCK_TINY_WORLD"  # the environment's name for the world's file
DEVICE = "/dev/full"
ROOM = SimpleNamespace(total=2**50, used=0, free=2**50)
CARD = {"memory.used": 3000, "memory.free": 29000, "memory.total": 32607, "utilization.gpu": 0}
PROGRAM = '''import sys

sys.path.insert(0, {root!r})
from tests import block_tiny

if __name__ in ("__main__", "__mp_main__"):  # also in the processes that a job's collect starts
    block_tiny.{place}()
if __name__ == "__main__":
    sys.exit(block_tiny.{role}())
'''


def programs(here: Path, **roles: tuple[str, str]) -> dict[str, str]:
    """The program files in ``here``, one for each of ``roles``: what it is, and the two functions of this module that it calls, first the one that puts
    the stand-ins in place."""
    for place, role in roles.values():
        (here / f"{role}.py").write_text(PROGRAM.format(root=str(ROOT), place=place, role=role))
    return {what: str(here / f"{role}.py") for what, (_, role) in roles.items()}


# ── In the processes ───────────────────────────────────────────────────────

HELD: list[Any] = []  # the replacements of vp_tiny end with their context manager


def _world() -> dict:
    return json.loads(Path(os.environ[WORLD]).read_text())


def _targets(who: str, pids: dict[str, int]) -> list[int]:
    """The named process, or all three with what the job started; this one last. Each is looked at first: it must run one of this world's programs. A
    ``player`` is a process that this one has started itself."""
    if who == "player":
        return [pids[who]]
    names, out = set(_world()["programs"].values()), []
    for x in ("supervisor", "conductor", "job") if who == "all" else (who,):
        pid = pids.get(x, 0)
        if pid > 1 and names & set(Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")):
            below = gpu_gate.descendants({pid}, gpu_gate.process_table(Path("/proc"))) if (x, who) == ("job", "all") else set()
            out += [*sorted(below - {pid}), pid]
    return sorted(out, key=lambda pid: pid == os.getpid())


def _kill(pid: int) -> None:
    """Whoever goes on after this finds it gone, and has another parent if it was its own: a kill takes effect a moment after it was sent."""
    os.kill(pid, signal.SIGKILL)
    with contextlib.suppress(OSError):  # it has no entry any more
        while Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] not in "ZX":
            time.sleep(0.001)


def _at(stage: str, g: int, pids: dict[str, int], kill: Callable[[int], None] = _kill) -> None:
    """The kill that the world has for this moment, once. Its file holds whom it was sent to."""
    for i, x in enumerate(_world().get("kills", [])):
        done = Path(os.environ[WORLD]).with_name(f"killed-{i}")
        if (x["stage"], x["generation"]) == (stage, g) and not done.exists():
            targets = _targets(x["who"], pids)
            done.write_text(json.dumps(targets))
            for pid in targets:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGSTOP) if x.get("hangs") else kill(pid)


def _met(name: str) -> Path:
    """A file that says that something has happened. What happened before it is over for good."""
    return Path(os.environ[WORLD]).with_name(f"met-{name}")


def _dies_with_its_next_write(folder: Path) -> None:
    """The next write of this process to a file of ``folder`` is whole and its last: the kernel sends the kill with it (dnotify), so there is no
    second one, however soon it would come."""
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)  # stays open: the notice ends with it
    fcntl.fcntl(fd, fcntl.F_SETSIG, signal.SIGKILL)
    fcntl.fcntl(fd, fcntl.F_NOTIFY, fcntl.DN_MODIFY)


def _parents() -> dict[str, int]:
    """The processes above a job, by the names of their programs."""
    table, out, pid = gpu_gate.process_table(Path("/proc")), {"job": os.getpid()}, os.getppid()
    names = {Path(p).name: role for role, p in _world()["programs"].items()}
    while pid > 1 and pid in table:
        said = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
        role = next((names[Path(x).name] for x in said if Path(x).name in names), None)
        if role is None:
            break
        out[role], pid = pid, table[pid][1]
    return out


def card() -> None:
    """The gate's card, in this process: a device that every host has, the numbers of a file, and of the processes this test's own. The suite hides
    the real card from its processes, and the gate would let such a one pass without a look."""
    here, top, check, processes = Path(os.environ[WORLD]).parent, _world()["top"], gpu_gate.check, gpu_gate.process_table
    foreign = _world().get("foreign")  # a process that the test started, and that nobody of this repository did

    def smi(args: Any) -> str:
        said = read(here / "card.json")
        if said.get("hangs"):
            raise subprocess.TimeoutExpired("nvidia-smi", gpu_gate._SMI_TIMEOUT_S)
        return f"{said[args[0].removeprefix('--query-gpu=')]}\n"

    def ours(proc_root: Path) -> dict[int, tuple[int, int]]:
        table = processes(proc_root)
        mine = gpu_gate.descendants({top}, table) | gpu_gate.ancestors(os.getpid(), table)
        return {p: (x[0], 1) if p == foreign else x for p, x in table.items() if p in mine}

    vn_control.mem_available_kib = lambda: _world().get("memory_gib", 2**10) << 20
    run_block.TRAINER_LATE_S = _world().get("late_s", run_block.TRAINER_LATE_S)
    gpu_gate.check = lambda tool, **kw: check(tool, env={k: x for k, x in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}, **kw)
    gpu_gate.process_table, gpu_gate._run_smi, gpu_gate.UTIL_SAMPLES = ours, smi, 1
    gpu_gate._gpu_devices = lambda dev_root: {DEVICE: os.stat(DEVICE).st_rdev}
    gpu_gate.QUERY_PROGRAM = _world().get("query", gpu_gate.QUERY_PROGRAM)  # another program of the system in its place: not every host has that one


def alone() -> None:
    """For the conductors and the jobs of a supervisor that runs in a test's own process: its command line is the test runner's."""
    card()
    top = _world()["top"]

    def supervisor(run: Path, pid: int) -> tuple[dict, dict]:
        att = vn_control.current_attempt(run)
        vn_control.check(att["pid"] == pid == top, "wrong supervisor")
        return read(run / "start.json"), att

    vn_control.require_supervisor = supervisor
    run_block.PROGRAM = Path(_world()["programs"]["conductor"])
    vn_control.shutil.disk_usage = lambda path: ROOM


def stand_in() -> None:
    """For the supervisor and the jobs of a ``World``, until the process ends."""
    w = _world()
    card()
    HELD.append(vp_tiny.replaced(w["n"]))
    HELD[0].__enter__()
    vp_values.DRIFT_PROBE, vo_search.SPREAD_MIN, vo_search.BEHIND_LEGACY_MIN = w["probe"], 1e-4, 0.0  # tests/test_run_goes_on.py says why
    run_table.N_MIN, run_table.load, run_table.check_record = 1, w["tables"].__getitem__, lambda *a: None
    run_checks.card_mib = lambda: CARD["memory.total"]
    if any("players_ahead" in (t.get("block") or {}) for t in w["tables"].values()):
        collect.compiled_players = lambda *a: True  # its claim wants players whose memory was measured
    if any((t.get("block") or {}).get("trainer_holds") for t in w["tables"].values()):
        held_memory.Card = LearnsOnACard  # the real one refuses a trainer on the CPU
    run_control.recount_decision = lambda *a: w["said"]
    nets = run_reading.nets_there
    run_reading.nets_there = lambda home, wanted: nets(home, wanted[-1:])  # the tiny fork made one net, not four
    run_control.CONTROL = run_control.Run.CONTROL = Path(w["programs"]["supervisor"])
    run_control.Run.PHASE, run_block.PROGRAM = Path(w["programs"]["job"]), Path(w["programs"]["conductor"])
    vn_control.shutil.disk_usage = lambda path: ROOM
    run_control.LOOK_S = 0.5
    if "silent_s" in w:
        run_block.SILENT_S = run_block.LOADING_S = w["silent_s"]
    vn_control.VSC_NAME, vn_control.VSC_END = "VSC", w["vsc_end"]
    vn_control.tc.source = vn_control.tc.verify_actor = lambda *a: None
    vn_control.identity_compare = lambda si: {"same": True, "differences": []}


def walks() -> int:
    """The supervisor's command. The moments of its own: a job that made its generation has ended and has no record; it has one; it is validated."""
    def moment(name: str, stage: str) -> Any:
        real = getattr(run_control.Run, name)

        def then(run: Any, spec: dict, *a: Any) -> Any:
            if run.live and (run.dest(spec) / "phase.json").exists():
                _at(stage, spec["generation"], {"supervisor": os.getpid(), **({"conductor": run.block.process.pid} if run.block else {})})
            return real(run, spec, *a)

        return patch.object(run_control.Run, name, then)

    with moment("classify", "ended"), moment("post", "recorded"), moment("report", "validated"):
        return run_control.main()


def holds() -> int:
    """A conductor's command. Its own moments are ``gate``, before it asks for the card, and ``placed``: its first write into a job's log ends it. The world's ``deaf``: it
    never hears that a trainer has made its first update. Its ``fails``: before this job of its block the conductor fails, and what it leads takes some seconds to end."""
    def gate(start: dict, share: bool = True) -> Any:
        g = read(Path(start["run"]) / "active.json")["label"].partition("-")[2]
        _at("gate", int(g), {"conductor": os.getpid(), "supervisor": os.getppid()})
        return real(start, share)

    def writes_to(path: str) -> None:
        log = Path(path)
        if log.suffix == ".log":
            _at("placed", int(log.name.partition("_")[0].partition("-")[2]), {"conductor": os.getpid()}, lambda _pid: _dies_with_its_next_write(log.parent))
        opens(path)

    def looks(start: dict, made: int, *a: Any, **kw: Any) -> tuple[str | None, dict]:
        if made == _world().get("fails"):
            rl_run_block.Staying.ends = lambda self: time.sleep(5)
            raise RuntimeError("made up,\nin two lines")
        return sees(start, made, *a, **kw)

    real, opens, sees, rl_run_block.looks = rl_run_block.gate, rl_run_block.writes_to, rl_run_block.looks, looks
    if "kills" not in _world():
        return rl_run_block.main()
    deaf = patch.object(rl_run_block, "UPDATED", re.compile(rb"never")) if _world().get("deaf") else contextlib.nullcontext()
    with patch.object(rl_run_block, "gate", gate), patch.object(rl_run_block, "writes_to", writes_to), deaf:
        return rl_run_block.main()


def stopped() -> int:
    """A conductor that gets a stop after it has set its handler and before its job exists. It waits there for it, and says so with the file ``stop`` beside
    the world's."""
    real = subprocess.Popen

    def starts(*a: Any, **kw: Any) -> subprocess.Popen:
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        Path(os.environ[WORLD]).with_name("stop").touch()
        while signal.SIGTERM not in signal.sigpending():
            time.sleep(0.01)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})  # the handler runs now
        return real(*a, **kw)

    with patch.object(subprocess, "Popen", starts):
        return rl_run_block.main()


def _identity(run: Path) -> None:
    done = vm_control.job_dest(run, {"label": "I", "kind": "identity"}) / vm_control.completion_file({"kind": "identity"})
    done.parent.mkdir(parents=True)
    done.write_text("{}")


def makes() -> int:
    """A job that looks at its parents and at the gate as a real one does, and makes its generation up. Its moments: ``begun``, before the gate;
    ``played``, after a first move; ``done``, with its completion file written."""
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    for name in ("--run", "--start-sha", "--line", "--generation"):
        parser.add_argument(name)
    parser.add_argument("--skip-resume-files", action="store_true")
    a = parser.parse_args()
    run, label, g = Path(a.run), "I" if a.job == "identity" else f"{a.line}-{a.generation}", int(a.generation or 0)
    _at("begun", g, _parents())
    rl_vn_phase._controls(run, label)
    rl_run_phase.gate(run, identity=label == "I")
    rl_vn_phase._controls(run, label)
    if label == "I":
        _identity(run)
        return 0
    d = run / a.line / f"loop/gen_{g:04d}"
    (d / "collect").mkdir(parents=True)
    (d / "collect/games.jsonl").write_text(json.dumps({"g": g}) + "\n")
    print(phase_stamps.format_stamp(phase_stamps.Stamp("collect_first_move", g, 1, 1, os.getpid(), 0, 1)), flush=True)
    _at("played", g, _parents())
    rl_vn_phase._controls(run, label)
    (d / "phase.json").write_text(json.dumps({"line": a.line, "g": g}))
    _at("done", g, _parents())
    return 0


def plays() -> int:
    """A job's command. Its moments are the phase stamps, and ``in play``: a game has ended and others go on. A job whose supervisor is gone has none: it goes
    on until its next look at its parents. One that was started ahead has three before those: ``loading``, its players have been started; ``waits``, they have loaded;
    ``turn``, it goes on. Where its players do not wait: ``plays``, they have been told what to play, ``early game``, one of their games has ended, and ``unmarked``, at its
    turn, when the mark of early play is gone from its folder. One that stays has no ``waits`` and no ``turn``, but is ``asked`` before its turn whether it goes on, and
    ``told`` that it is its turn, before the gate has ``let in`` this generation too. The world's
    ``meets`` holds a job at its first update, or at its ``meets_at``, until something has happened: {its generation: the name of ``_met``}. Its ``other_plan`` is the generation whose players
    are told to play by another plan than the job finds at its turn."""
    real, real_gate, turn, crew_of, crews = phase_stamps.format_stamp, rl_run_phase.gate, rl_run_phase.its_turn, players_ahead.Crew.of, []
    begins, part, goes_on_with, real_unlink, started_with = rl_run_phase._plays_early, rl_run_phase._part, rl_run_phase._goes_on_with, Path.unlink, dict(os.environ)

    def here() -> int:
        """Its generation. A job that stays has another one after each turn."""
        return int(sys.argv[sys.argv.index("--generation") + 1]) if "--generation" in sys.argv else 0

    def gate(*a: Any, **kw: Any) -> None:
        """A real job asks the gate before it loads torch, which the stand-ins here have done long ago."""
        if kw.get("again"):
            moment("told", here())
        with patch.dict(sys.modules):
            del sys.modules["torch"]
            real_gate(*a, **kw)
        if kw.get("again"):
            moment("let in", here())

    def moment(stage: str, g: int) -> None:
        if stage == _world().get("meets_at", "first_update") and (name := _world().get("meets", {}).get(str(g))) is not None:
            deadline = time.monotonic() + 300
            while not _met(name).exists() and time.monotonic() < deadline:
                time.sleep(0.02)
        if "supervisor" in (pids := _parents()):
            _at(stage, g, {**pids, **({"player": crews[0].children[-1].pid} if crews else {})}, lose)

    def lose(pid: int) -> None:
        _kill(pid)
        if crews and pid == crews[0].children[-1].pid:
            crews[0].children[-1].join()  # it is gone before this job goes on

    def started(*a: Any, **kw: Any) -> Any:
        crews.append(crew_of(*a, **kw))
        meets("loading")
        return crews[0]

    def meets(stage: str, g: int | None = None) -> None:
        g = here() if g is None else g
        _met(f"{g}-{stage}").write_text(json.dumps([os.getpid(), *(c.pid for c in crews[0].children)] if crews else [os.getpid()]))
        moment(stage, g)

    def its_turn(link: Any, crew: Any = None) -> str:
        if crews:
            crews[0].lost()
        meets("waits")
        log = turn(link, crew)
        moment("turn", here())
        return log

    def goes_on(phase: Any, crew: Any) -> Any:
        """Of a job that stays: before it is told its turn."""
        if run_block.STAYING in started_with:
            meets("asked", phase.g)
        return goes_on_with(phase, crew)

    def plays_early(before: Any, crew: Any, g: int, *a: Any) -> None:
        def first_game() -> None:
            while not any(p.stat().st_size for p in (before.loop / f"gen_{g:04d}/collect/procs").glob("*/games.jsonl")):
                time.sleep(0.002)
            meets("early game", g)

        def another(*a: Any) -> Any:
            due = part(*a)
            return replace(due, plan={**due.plan, "opening_cursor_before": "of another plan"})

        with patch.object(rl_run_phase, "_part", another if _world().get("other_plan") == g else part):
            begins(before, crew, g, *a)
        meets("plays", g)
        threading.Thread(target=first_game, daemon=True).start()

    def unlink(path: Path, *a: Any, **kw: Any) -> None:
        real_unlink(path, *a, **kw)
        if path.name == run_block.EARLY:
            moment("unmarked", here())

    def in_play(run: Path, line: str, g: int) -> None:
        games = run / f"{line}/loop/gen_{g:04d}/collect/procs"
        while not (games.parent / "manifest.json").exists():
            if any(p.stat().st_size for p in games.glob("*/games.jsonl")):
                return moment("in play", g)
            time.sleep(0.002)

    def stamped(s: phase_stamps.Stamp) -> str:
        if multiprocessing.parent_process() is None:
            moment(s.phase, s.generation)
            if s.phase == "collect_started":
                threading.Thread(target=in_play, args=(Path(sys.argv[sys.argv.index("--run") + 1]), sys.argv[sys.argv.index("--line") + 1], s.generation),
                                 daemon=True).start()
        return real(s)

    def identity(run: Path, admit: Any) -> int:
        admit()
        rl_vn_phase._controls(run, "I")
        _identity(run)
        return 0

    host = SimpleNamespace(**{**vars(sys), "implementation": SimpleNamespace(cache_tag="cpython-310")})  # for the command's check of its interpreter
    with patch.object(phase_stamps, "format_stamp", stamped), patch.object(rl_vn_phase, "identity", identity), patch.object(rl_vn_phase, "sys", host), \
            patch.object(rl_run_phase, "gate", gate), patch.object(rl_run_phase, "its_turn", its_turn), patch.object(rl_run_phase, "_plays_early", plays_early), \
            patch.object(rl_run_phase, "_goes_on_with", goes_on), \
            patch.object(players_ahead.Crew, "of", started), patch.object(Path, "unlink", unlink):
        return rl_run_phase.main()


# ── From outside ───────────────────────────────────────────────────────────


def shows(path: Path, **card: int) -> None:
    """What nvidia-smi says from now on. ``hangs``: it gives no answer in time."""
    new = path.with_suffix(".new")
    new.write_text(json.dumps({**CARD, **{k.replace("_", "."): x for k, x in card.items()}}))
    new.replace(path)


def left(run: Path) -> list[int]:
    """The processes that work in the run's folder: conductors, jobs and what those started, whoever is their parent by now."""
    found = []
    for p in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError):
            if os.readlink(p / "cwd") == str(run):
                found.append(int(p.name))
    return found


class World:
    """The first link of ``table``, continued from the sealed tiny VP run, in a folder of its own. Or link ``link``, continued from the sealed link ``parent`` beside it, whose
    table and the ones before it are ``known``. ``reading``: the decision made at the end of that link, as its recount gives it."""

    def __init__(self, at: Path, vp: SimpleNamespace, table: dict, *, parent: Path | None = None, link: int = 1, known: dict[str, dict] | None = None,
                 reading: dict | None = None) -> None:
        self.at, self.line = at.resolve(), table["control"]
        self.base = max(int(d.name[4:]) for d in ((parent or vp.run) / self.line / "loop").glob("gen_*"))
        with patch.object(run_table, "N_MIN", 1), rt.around(vp):
            self.walk = rt.Walk(self.at, table, parent or vp.run, link=link, known=known, reading=reading)
        self.run, self.permit = self.walk.run, self.walk.permit
        permit = {**read(self.permit), "gpu_python": sys.executable}
        self.permit.unlink()
        write(self.permit, permit)
        here = self.at / ("programs" if parent is None else f"programs-{self.run.name}")
        here.mkdir()
        (self.at / "home").mkdir(exist_ok=parent is not None)
        self.file, self.card = here / "world.json", here / "card.json"
        shows(self.card)
        made = programs(here, supervisor=("stand_in", "walks"), conductor=("card", "holds"), job=("stand_in", "plays"))
        said = reading or {"next_main_line": table["parent"]["line"], "owner_decides": [], "unread_arms": [],
                           "openings": ["openings/theirs.jsonl", sha(self.at / "bank/openings/theirs.jsonl")]}
        self.file.write_text(json.dumps({  # not sorted: the digest of a table goes by its order
            "top": os.getpid(), "tables": {**(known or {}), table["name"]: table}, "probe": vp.probe, "n": dict(vp_tiny.N), "said": said, "vsc_end": sha(self.at / "VSC/end.json"),
            "programs": made}))
        self.command = [sys.executable, "-IB", made["supervisor"]]
        self.env = {**os.environ, WORLD: str(self.file), "HOME": str(self.at / "home"), "CUDA_VISIBLE_DEVICES": "", "PYTORCH_NVML_BASED_CUDA_CHECK": "1",
                    run_ahead.SETTING: "2"}
        for name in (gpu_gate.ENV_ALLOW, gpu_gate.ENV_PASSED, gpu_gate.ENV_TEST):
            self.env.pop(name, None)
        self.words, self.most = here.with_name(here.name.replace("programs", "said") + ".txt"), 900.0
        self.words.touch()

    def has(self, **more: Any) -> None:
        """What its processes will find. ``kills``, what the run will lose: {stage, generation, who}, each once; with ``hangs`` it is only stopped. ``meets``,
        ``other_plan``: ``plays``. ``memory_gib``: the free part of the machine's. ``silent_s``: when a player is called silent."""
        self.file.write_text(json.dumps({**read(self.file), **more}))

    def met(self, name: str) -> Path:
        return self.file.with_name(f"met-{name}")

    @property
    def said(self) -> str:
        """All that the supervisor's commands have said."""
        return self.words.read_text()

    def begins(self, action: str, *more: str) -> subprocess.Popen:
        """The supervisor's command, as a person gives it."""
        argv = [*self.command, action, "--permit", str(self.permit), "--sha256", sha(self.permit), *more]
        with self.words.open("ab") as to:
            return subprocess.Popen(argv, env=self.env, cwd=self.at, stdin=subprocess.DEVNULL, stdout=to, stderr=subprocess.STDOUT, start_new_session=True)

    def waits(self, process: subprocess.Popen) -> int:
        """Its exit code. One that is not there after ``most`` seconds fails the test, and nothing of the run is left then."""
        try:
            return process.wait(self.most)
        finally:
            if process.returncode is None:
                self.ends(process)

    def ends(self, process: subprocess.Popen) -> None:
        """Every process of this run, and what those started."""
        table = gpu_gate.process_table(Path("/proc"))
        for pid in sorted(gpu_gate.descendants({process.pid, *vm_control.survivors(self.run)}, table)):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        process.wait()

    def until(self, there: Callable[[], bool], process: subprocess.Popen) -> None:
        """Waits for something that the run does."""
        deadline = time.monotonic() + self.most
        while not there():
            if process.poll() is not None or time.monotonic() > deadline:
                self.ends(process)
                raise AssertionError(self.said[-4000:])
            time.sleep(0.05)

    def does(self, action: str, *more: str) -> int:
        return self.waits(self.begins(action, *more))

    def resumes(self) -> int:
        """As the command wants it: once no process of an earlier attempt names the run."""
        deadline = time.monotonic() + self.most
        while left := vm_control.survivors(self.run):
            if time.monotonic() > deadline:
                for pid in left:
                    os.kill(pid, signal.SIGKILL)
                raise AssertionError(f"processes of the run did not end: {left}")
            time.sleep(0.2)
        return self.does("resume", "--start-sha256", sha(self.run / "start.json"))

    def to_its_end(self, most: int = 20) -> list[int]:
        """The run and as many resumes as it takes: the exit codes. A command that comes to its end leaves no process of the run."""
        codes = [self.does("run")]
        while codes[-1] not in (0, vm_control.EXIT_STOPPED) and len(codes) < most:
            assert codes[-1] < 0 or not left(self.run)
            codes.append(self.resumes())
        assert not left(self.run)
        return codes

    def verified(self) -> dict:
        assert self.does("verify", "--end-sha256", sha(self.run / "end.json")) == 0, self.said
        return json.loads(self.said.splitlines()[-1])

    def killed(self) -> list[list[int]]:
        """Whom each kill was sent to; one that was not is missing here."""
        return [json.loads(p.read_text()) for p in sorted(self.file.parent.glob("killed-*"), key=lambda p: int(p.name.partition("-")[2]))]

    # What a run made
    def jobs(self) -> list[dict]:
        """The trace of the end seal, the generations' part."""
        return [j for j in read(self.run / "end.json")["jobs"] if not j["name"].startswith("I_")]

    def broken_off(self) -> list[tuple[int, str]]:
        """(generation, why) of every job record of one that was interrupted or failed, in their order."""
        found = [(r["attempt"], int(p.stem.split("_")[0].partition("-")[2]), r["interrupted"]) for p in (self.run / "jobs").glob(f"{self.line}-*.json")
                 if (r := read(p))["interrupted"] is not None]
        return [(g, why) for _, g, why in sorted(found)]

    def folder(self, g: int) -> Path:
        """Of the link's ``g``th generation, counted from 1."""
        return self.run / f"{self.line}/loop/gen_{self.base + g:04d}"

    def generations(self) -> list[Path]:
        """The folders of those that there are."""
        return [d for d in sorted((self.run / self.line / "loop").glob("gen_*")) if int(d.name[4:]) > self.base]

    def in_play(self, g: int) -> bool:
        return any("stamp collect_first_move " in p.read_text() for p in (self.run / "jobs").glob(f"{self.line}-{self.base + g}_*.log"))

    def bits(self) -> dict[str, str]:
        """What those generations hold, by its content: the games, their openings and rows, the nets with the optimizer's state, what was presented, the reports.
        The files of the rows and of the raw net differ from one run to the next with the same content. What a clock or the run's own path reaches is left out."""
        out = {}
        for d in self.generations():
            out[f"{d.name}/rows"] = str(content_digest(d / "collect")["content_sha256"])
            for p in sorted(q for q in d.rglob("*") if q.is_file() and ".zarr/" not in str(q) and not q.name.startswith("events.out")):
                out[f"{d.name}/{p.relative_to(d)}"] = {".json": _report, ".pt": _net}.get(p.suffix, sha)(p)
        return out


# Of a report: what a clock, a digest of a file, a path or the machine gives; and what says how a generation came to its compiled net and its players:
# ``forward_fill``, when it compiled the net anew, ``loaded_ahead`` and ``played_ahead``, when its players had loaded or begun before its turn, ``stays``, that they had played
# others before it, and ``ledger_read``, whether its learn step counted the earlier presentations or carried them on.
CLOCKED = re.compile(r"wall|seconds|_s$|_ns$|_at$|_unix$|per_hour|per_second|pid|time|sha256|parents|path|git|host|rss|mib|load|timing|cpu|elapsed|start_sha|collect_sha|train_sha|"
                     r"forward_fill|loaded_ahead|played_ahead|ledger_read|^stays$", re.I)


def _report(p: Path) -> str:
    def steady(x: Any) -> Any:
        if isinstance(x, dict):  # ``trainer_holds``, ``card_rest``: the machine's memory that a trainer took and its wait, which only a run that asks for them speaks of
            return {k: steady(v) for k, v in x.items() if k not in ("trainer_holds", "card_rest") and not CLOCKED.search(k)}
        return [steady(v) for v in x] if isinstance(x, list) else x

    return json.dumps(steady(json.loads(p.read_text())), sort_keys=True)


def _net(p: Path) -> str:
    import torch

    h = hashlib.sha256()

    def add(x: Any) -> None:
        if isinstance(x, dict):
            for k in sorted(x, key=repr):
                h.update(repr(k).encode())
                add(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                add(v)
        else:
            h.update(f"{x.dtype} {tuple(x.shape)}".encode() + x.contiguous().numpy().tobytes() if torch.is_tensor(x) else repr(x).encode())

    add(torch.load(p, map_location="cpu", weights_only=False))
    return h.hexdigest()
