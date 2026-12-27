"""The conductor of a block (scripts/run_block.py): one pass of the GPU gate for several generation jobs, which it starts one after the other.

Started only by scripts/run_control.py, with a socket as its standard input. A line from there asks for one job: its label, its command and
its log. Before every job but the first it looks whether the card is still the block's own, and says ``over`` if not. It says how the job
ended, and goes on only after one that ended with 0 and left no process behind. The end of its input is the end of the block.

It holds the GPU device open and no memory on it: no torch. The first job's log begins with the gate's own words; every job's has the
block's ``RUN_BLOCK`` and ``RUN_GPU`` lines before the job writes there. The two are one write, because a stop may end this process at any
moment before the job starts: a further job's log with the first line alone would be refused by every resume (run_block.follows).

A line may name the next job too (``block.players_ahead``). Its process is then started as soon as the collect of the job that runs is
sealed, and waits for its turn (``Ahead``; the job's side of it is rl_run_phase.goes_ahead). Nothing depends on it: one that was not started, or
is lost while it waits, is started in its turn.

With ``block.older_net`` its players do not wait: they play before its turn. What they have played is gone on with only by that job, at its turn. Else it is moved aside
before the job is started in its turn, once nothing is left that could still write there (``cleared``), and the job's ``RUN_AHEAD`` line says so.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.simple_rl.phase_stamps import QUOTED
from chess_anti_engine.utils import gpu_gate
from chess_anti_engine.utils.child_group import group_members
from chess_anti_engine.utils.gpu_gate import ENV_ALLOW, ENV_PASSED, ENV_TEST, GateDecision, require_gpu_idle
from scripts import run_block, vn_control, vp_checks
from scripts.tied_phase_checks import require
from scripts.tied_prepare import read, sha

DRAIN_S = 2  # what a job that has ended left running may take to end by itself, as under a supervisor (child_group.stop_child_group)
LOOK_S = 0.25  # between two looks for the moment at which the next job may be started ahead


def gate(start: dict, share: bool = True) -> GateDecision:
    """The full admission of rl_run_phase.gate, once for the block. ``share``: False asks for the card alone."""
    require("torch" not in sys.modules, "torch already imported")
    require(not {ENV_ALLOW, ENV_PASSED, ENV_TEST}.intersection(os.environ), "fresh GPU check required")
    need = start["shared_need_mib"] if share else None
    try:
        result = require_gpu_idle("rl_run_block", device="cuda", shared_need_mib=need)
    except SystemExit as exc:
        if exc.code == 8:
            print("RUN_GATE_REFUSED", flush=True)
        raise
    require(result.status in vp_checks.GATE_PASSES, "fresh GPU admission required")
    return result


def writes_to(path: str) -> None:
    """This process's output, and that of the job it starts next, goes to the end of ``path``."""
    to = os.open(path, os.O_WRONLY | os.O_APPEND)
    for fd in (1, 2):
        os.dup2(to, fd)
    os.close(to)


def says(**word: object) -> None:
    os.write(0, json.dumps(word).encode() + b"\n")


# ── The next job, ahead of its turn ────────────────────────────────────────

UPDATED = re.compile(rb"^\[simple_rl\] stamp first_update .*\n", re.MULTILINE)  # simple_rl.phase_stamps
NO_ANSWER_TRIES = 3  # so often the card is asked for its memory before a job is started ahead, when it does not answer in time


class Ahead:
    """The job after the one that runs, started while that one learns; the processes of its collect load meanwhile (rl_run_phase.goes_ahead). ``why``: why it
    does not run. None: it does."""

    def __init__(self, start: dict, job: dict, log: str) -> None:
        """``job``: its label and command, ``after``, the file that seals the collect before its own, and ``unless``, the run's HOLD. ``log``: of the job before it, which
        says when its trainer has made the first update."""
        self.start, self.job, self.supervisor = start, job, os.getppid()
        self.why: str | None = "the generation before it ended first"
        self.tries = NO_ANSWER_TRIES
        self.process: subprocess.Popen | None = None
        self.said: Any = None  # the file that keeps its words until its turn
        self.link: socket.socket | None = None
        self.log, self.read, self.waits = log, 0, run_block.trainer_first(start)  # whether its players wait for that update

    def looks(self) -> None:
        """Called again and again while the job before it runs. Once the collect of that one is sealed its players have ended, so two crews never meet on
        the card. Whatever goes wrong here is a reason not to start this one, and nothing to the job that runs."""
        try:
            if self.why is None:
                if (why := self.forbidden()) is not None:
                    self.ends(why)
                elif self.waits and self.learns():
                    self.waits = False
                    self.tells(begin=True)
            elif self.tries and os.path.exists(self.job["after"]):
                self.tries -= 1
                try:
                    self.why = self.forbidden() or self.no_room()
                    self.tries = 0
                except subprocess.TimeoutExpired as exc:  # nobody knows yet whether there is room: asked again at the next look
                    self.why = f"the card did not say how much of it is in use: {type(exc).__name__}: {exc}"
                if self.why is None:
                    self.begins()
        except Exception as exc:
            self.ends(f"it could not be started ahead: {type(exc).__name__}: {exc}")

    def forbidden(self) -> str | None:
        """What also ends it while it waits. With less memory than that the supervisor pauses the run in place of starting a job, and what these players
        hold must never be the cause."""
        if os.path.lexists(self.job["unless"]):
            return f"{Path(self.job['unless']).name} lies beside the run"
        if (free := vn_control.mem_available_kib()) < vn_control.MEMORY_KIB:
            return f"only {free >> 20} GiB of the machine's memory are free, and the supervisor starts no job with less than {vn_control.MEMORY_KIB >> 20}"
        return None if os.getppid() == self.supervisor else "the supervisor has ended"

    def no_room(self) -> str | None:
        """The learn step has only begun: what it may take is not in use yet."""
        room = self.start["players_ahead"]
        used, most = gpu_gate.card_memory_mib()
        if used + room["free_mib"] > room["usable_share"] * most:
            return f"{used} of the card's {most} MiB are in use, and the players and the learn step may take {room['free_mib']}"
        free = vn_control.mem_available_kib() >> 20
        return None if free >= room["host_gib"] else f"{free} GiB of the machine's memory are free, and {room['host_gib']} are wanted"

    def begins(self) -> None:
        self.said = tempfile.TemporaryFile()  # noqa: SIM115
        self.link, theirs = socket.socketpair()
        with theirs:
            self.process = subprocess.Popen(self.job["argv"], stdin=subprocess.DEVNULL, stdout=self.said, stderr=subprocess.STDOUT, pass_fds=[theirs.fileno()],
                                            env={**os.environ, run_block.LINK: str(theirs.fileno())})

    def runs(self) -> bool:
        if self.why is None and self.process is not None and (code := self.process.poll()) is not None:
            self.why = f"it was started ahead and ended with {code}"
        return self.why is None

    def is_for(self, job: dict) -> bool:
        """Whether this one runs and is ``job``. Another one is ended."""
        if self.runs() and any(self.job[k] != job[k] for k in ("label", "argv")):
            self.ends("another job was started ahead")
        return self.runs()

    def learns(self) -> bool:
        """Whether the job before it has said since the last look that its first update is made."""
        with open(self.log, "rb") as f:
            f.seek(self.read)
            new = f.read()
        self.read += new.rfind(b"\n") + 1  # half a line is read again
        return UPDATED.search(new) is not None

    def tells(self, **word: Any) -> None:
        """One that has ended since is found by its exit code."""
        assert self.link is not None
        with contextlib.suppress(OSError):
            self.link.sendall(json.dumps(word).encode() + b"\n")

    def goes(self, log: str) -> None:
        """Its turn: it goes on in this log."""
        self.tells(log=log)

    def words(self) -> bytes:
        """The end of what it said, for a log in which it did not say it. Marked, so that nobody reads it for the words of the job that made the generation."""
        said = b"" if self.said is None else os.pread(self.said.fileno(), 1 << 20, 0)  # its processes write by the same offset
        return b"".join(QUOTED.encode() + x + b"\n" for x in said.splitlines()[-40:])

    def rest(self, log: Path) -> bytes:
        """For its log, when it has ended after its turn: what it did not bring there itself. One whose players had begun says how far it came (rl_run_phase._Words),
        and what they said after that belongs to the job like the rest."""
        assert self.link is not None
        heard = b""
        with contextlib.suppress(OSError):
            while more := self.link.recv(4096, socket.MSG_DONTWAIT):
                heard += more
        if told := heard.splitlines():
            return os.pread(self.said.fileno(), 1 << 20, json.loads(told[-1])["passed"])
        return self.words() if run_block.ahead(log.read_text(errors="replace"), "RUN") is None else b""

    def ends(self, why: str) -> None:
        """It does not run after this. Its players and what else it started end with it, by their own guard."""
        self.why = why
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait()

    def mine(self) -> set[int]:
        """Its processes."""
        return set() if self.process is None else gpu_gate.descendants({self.process.pid}, gpu_gate.process_table(Path("/proc")))


# ── The jobs ───────────────────────────────────────────────────────────────


def plays_already(job: dict) -> bool:
    """Whether the players of this job have begun: they make their generation's folder first, with their mark in it (rl_run_phase._plays_early). A job that was started
    ahead may have none that play: they still load or wait for the trainer beside them, or one was lost."""
    return "folder" in job and run_block.only_early(Path(job["folder"]))


def looks(start: dict, made: int, status: str, waits: bool = False, playing: bool = False) -> tuple[str | None, dict]:
    """Before a further job: (why the block is over, or None; what was seen of the card). ``waits``: it was started ahead, and its players hold memory. ``playing``: they play
    already. Only then nvidia-smi is not asked: a card at work may answer only when they have ended, and a look that gets no answer in time ends the block and throws
    their play away. A foreign job of this system is still seen by its process, and a program of the Windows side not at all."""
    if made >= start["block"]["generations"]:
        return f"it has made its {made} generations", {}
    if status != "OK":
        return "the gate passed beside a foreign job, and each generation asks it anew", {}
    own = {"own_mib": start["players_ahead"]["held_mib"]} if waits else {}
    if playing:
        return gpu_gate.still_alone(asks=False)[0], {"status": "OK", "memory_used_mib": None, "utilisation_pct": None, "foreign": [], **own, "not_asked": "its players play already"}
    why, used = gpu_gate.still_alone(**own)
    return why, {"status": "OK", "memory_used_mib": used, "utilisation_pct": None, "foreign": [], **own}


def plays(argv: list[str], job: subprocess.Popen | None = None, after: Ahead | None = None) -> int:
    """The job's exit code. ``job``: its process, when it runs already. ``after``: the next one, which may be started meanwhile.

    A stop goes to the whole group (child_group.stop_child_group), which has only as long as its leader lives: the job
    answers it, and this process waits for that. A handler, not SIG_IGN, which the job would inherit. A stop that comes before there is a job
    is passed on to it."""
    stopped: list[int] = []
    signal.signal(signal.SIGTERM, lambda signum, _: stopped.append(signum))
    try:
        if job is None:
            job = subprocess.Popen(argv, stdin=subprocess.DEVNULL)
            if stopped:
                job.terminate()  # it did not exist yet when its group got the stop
        while after is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                return job.wait(LOOK_S)
            if not stopped:
                after.looks()
        return job.wait()
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


def alone_again(after: Ahead | None = None) -> bool:
    """Nothing of the job that has ended is left in this process's group, which it leads. ``after``: the next one's processes are there too."""
    def left() -> set[int]:
        mine = set() if after is None else after.mine()
        return set(group_members(os.getpid())) - mine

    deadline = time.monotonic() + DRAIN_S
    while left() or left():  # two looks in a row, as child_group.group_empty
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def its_own(job: dict, now: Ahead | None) -> Ahead | None:
    """What was started ahead for this job, if it still runs."""
    return now if now is not None and now.is_for(job) else None


def cleared(job: dict, waited: Ahead | None) -> bool:
    """Whether this job can begin: it was started ahead and goes on, or there is no early play of its generation, or nobody is left who could still write to it."""
    return waited is not None or "folder" not in job or not os.path.lexists(job["folder"]) or alone_again()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--start-sha", required=True)
    parser.add_argument("--own-gpu", action="store_true")
    args = parser.parse_args()
    require(sha(args.run / "start.json") == args.start_sha and os.getpgrp() == os.getpid(), "not started by a run's supervisor")
    vn_control.require_supervisor(args.run, os.getppid())
    start = read(args.run / "start.json")
    require(start["block"]["lanes"] == 1, "the second lane is not built")
    passed = gate(start, share=not args.own_gpu)
    seen, first = {"status": passed.status, **passed.readings}, None
    now: Ahead | None = None
    after: Ahead | None = None
    try:
        for made, line in enumerate(sys.stdin.buffer):
            job = json.loads(line)
            now, after = after, None
            waited = its_own(job, now)
            left = not cleared(job, waited)
            require(made > 0 or not left, "processes are left that may still write into the generation's folder")
            if made:
                over, seen = looks(start, made, passed.status, waited is not None, waited is not None and plays_already(job))
                if waited is not None and (waited := its_own(job, now)) is None:  # lost during that look, which can last for two minutes
                    left = not cleared(job, None)
                over = over or ("what was started ahead has not ended" if left else None)
                says(over=over)
                if over:
                    break
            first = first or job["label"]
            writes_to(job["log"])
            place = {"first": first, "index": made, "conductor": os.getpid()}
            words = f"RUN_BLOCK {json.dumps(place, sort_keys=True)}\nRUN_GPU {json.dumps(seen, sort_keys=True)}\n".encode()
            if "next" in job:
                if waited is None:
                    why = now.why if now is not None else "it begins a block" if not made else "nobody named it before its turn"
                    lost = run_block.puts_away(args.run, Path(job["folder"]), job["log"]) if "folder" in job else None
                    words += f"RUN_AHEAD {json.dumps({'why': why, **({} if lost is None else {'thrown_away': lost})})}\n".encode()
                if job["next"] is not None and made + 1 < start["block"]["generations"] and passed.status == "OK":
                    after = Ahead(start, job["next"], job["log"])
            os.write(1, words)  # all or none
            if waited is not None:
                waited.goes(job["log"])
            elif now is not None:
                os.write(1, now.words())
            code = plays(job["argv"], None if waited is None else waited.process, after)
            goes_on = code == 0 and alone_again(after)
            if waited is not None:
                os.write(1, waited.rest(Path(job["log"])))
            writes_to(os.devnull)  # the log is final
            says(code=code, goes_on=goes_on)
            if not goes_on:
                break
    finally:
        for x in (now, after):
            if x is not None:
                x.ends("the block is over")
    return 0


if __name__ == "__main__":
    sys.exit(main())
