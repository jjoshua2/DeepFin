"""A block: several generations of a line under one pass of the GPU gate.

Without it every generation's job passes the gate for itself, which takes some five seconds with nothing on the card. In a run whose
table has a ``block`` (scripts/run_table.py) the supervisor starts one program more, the conductor (scripts/rl_run_block.py). It passes
the gate, holds the GPU device open and no memory on it, and starts the generations' jobs one after the other, whenever the supervisor
asks for the next. They are the jobs that the supervisor starts without it: the same command, environment, folder and log, a request, a
record, a seal and a receipt for each generation, checked before the next one starts. All that is new for a job is its parent, and that
it inherits the gate's pass.

What holds:

  - One conductor makes at most ``block.generations``. A block also ends when a job did not end with 0 or left a process behind, when
    the run waits (its HOLD), pauses or ends, when the gate passed beside a foreign job, and when the card is no longer the block's own
    (gpu_gate.still_alone, looked at before every further job). The next generation then begins a new block, and that asks the gate.
  - All processes of a block are one process group, the conductor's, so a stop reaches every one of them.
  - A conductor that loses its supervisor starts nothing more. The job that runs ends at its next look at its parents, as without a block.
  - The log of every generation says which block it was made in, as which one, by which process, and what was seen of the card
    (``RUN_BLOCK``, ``RUN_GPU``). The supervisor checks at every record, and again in a recount, that a generation begins a block with a
    full pass of its own or follows on the one before it.

Here is the supervisor's side of it. No torch.
"""

from __future__ import annotations

import contextlib
import json
import select
import socket
import subprocess
from pathlib import Path
from typing import Any

from chess_anti_engine.utils.child_group import stop_child_group
from scripts import tied_control as tc
from scripts.tied_prepare import check

PROGRAM = Path(__file__).resolve().parent / "rl_run_block.py"
TOOL = "rl_run_block"
INHERITED = ("OK inherited",)  # the gate's word for a job inside a block
ANSWER_S = 120  # the conductor's look at the card takes a second, and at most four of nvidia-smi's own limits


# ── The processes ──────────────────────────────────────────────────────────


def argv(start: dict, start_sha: str, alone: bool) -> list[str]:
    """The conductor's command. ``alone``: it asks the gate for the card alone, as a job with ``--own-gpu`` does."""
    return [start["gpu_python"], "-IBu", str(PROGRAM), "--run", start["run"], "--start-sha", start_sha, *(["--own-gpu"] if alone else [])]


def starter(start: dict, start_sha: str, pid: int) -> int:
    """The parent of process ``pid``, which must be the conductor of a block of this run."""
    said = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    check(said in [argv(start, start_sha, alone) for alone in (False, True)], "not started by the conductor of a block")
    return int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[1])


class Block:
    """One conductor, and the socket on which it is asked for jobs. ``popen``: what starts it, all but its input."""

    def __init__(self, command: list[str], **popen: Any) -> None:
        self.link, theirs = socket.socketpair()
        self.heard = b""
        self.made = 0  # the jobs that it was given
        self.goes_on = False  # it waits for the next one
        with theirs:
            popen["stdin"] = theirs
            self.process = subprocess.Popen(command, **popen)

    def hears(self, wait: float = 0) -> dict | None:
        """The conductor's next word. None: there is none within ``wait`` seconds, or it has ended."""
        while b"\n" not in self.heard and select.select([self.link], [], [], wait)[0]:
            try:
                more = self.link.recv(4096)
            except ConnectionResetError:
                more = b""
            if not more:
                return None
            self.heard += more
        word, end, rest = self.heard.partition(b"\n")
        if not end:
            return None
        self.heard = rest
        return json.loads(word)

    def _asks(self, label: str, command: list[str], log: str) -> None:
        self.goes_on = False
        self.link.sendall(json.dumps({"label": label, "argv": command, "log": log}).encode() + b"\n")

    def first(self, label: str, command: list[str], log: str) -> Job:
        """The job that the block begins with. It waits for the gate, and its log tells of that. A conductor that has ended already gives it its own
        exit code."""
        with contextlib.suppress(OSError):
            self._asks(label, command, log)
        self.made = 1
        return Job(self)

    def begins(self, label: str, command: list[str], log: str) -> Job | str:
        """A further job, which the conductor starts, or why it does not: then the block is over."""
        try:
            self._asks(label, command, log)
        except OSError:
            return "its conductor has ended"
        word = self.hears(ANSWER_S)
        if word is None or word["over"] is not None:
            return "its conductor has ended, or does not answer" if word is None else word["over"]
        self.made += 1
        return Job(self)

    def end(self) -> None:
        """Nothing of the block is left after this. No job runs, or it is stopped with the conductor."""
        self.goes_on = False
        self.link.close()
        if self.process.returncode is None:
            stop_child_group(self.process)


class Job:
    """One job of a block, for the supervisor's ``launch`` a child like any other (chess_anti_engine/utils/child_group.py): ``pid`` is the conductor's,
    which leads the group that a stop must reach, and ``returncode`` the job's."""

    def __init__(self, block: Block) -> None:
        self.block, self.pid = block, block.process.pid
        self.code: int | None = None

    @property
    def returncode(self) -> int | None:
        """The job's exit code, once its conductor waits for the next one: nothing is left of the job then. Of a conductor that does not
        go on, only when it has been reaped, with its whole group; its own code stands in when it said none of the job."""
        while self.code is None and (word := self.block.hears()) is not None:
            self.code, self.block.goes_on = word.get("code"), word.get("goes_on", False)
        ended = self.block.process.returncode
        return self.code if self.code is not None and (self.block.goes_on or ended is not None) else ended

    def poll(self) -> int | None:
        return self.block.process.poll()

    def wait(self) -> int | None:
        return self.block.process.wait()


# ── What the logs must show ────────────────────────────────────────────────


def _line(log: str, word: str) -> dict | None:
    said = [x for x in log.splitlines() if x.startswith(f"{word} ")]
    return json.loads(said[0].partition(" ")[2]) if len(said) == 1 else None


def place(log: str, tag: str) -> dict | None:
    """Where in its block a job was: {"first": the block's first job, "index": from 0, "conductor": a pid}; None: the log does not say it once."""
    return _line(log, f"{tag}_BLOCK")


def told(log: str, tag: str) -> bool:
    """Whether a conductor wrote in this log: every job inside a block has such a log, and no other job."""
    return any(x.startswith((f"gpu_gate: {TOOL}: ", f"{tag}_BLOCK ")) for x in log.splitlines())


def admission(log: str, code: int, tool: str, tag: str, passes: tuple[str, ...]) -> None:
    """``tied_control.admission`` inside a block. The conductor passed the gate, in this log when the block begins with this job, and the job
    ``tool`` inherited the pass. A refusal is the conductor's, before it started anything, or the job's that could not hold the device."""
    at, card = place(log, tag), _line(log, f"{tag}_GPU")
    if at is None or card is None:
        check(code == 8, "no place in a block")
        return tc.admission(log, True, code, TOOL, tag)
    prefix = f"gpu_gate: {TOOL}: "
    said = [x[len(prefix):] for x in log.splitlines() if x.startswith(prefix) and not x.startswith(prefix + "note:")]
    check(card["status"] in passes and said == ([] if at["index"] else [card["status"]]), "no full pass of the gate at the beginning of the block")
    return tc.admission(log, True, code, tool, tag, INHERITED)


def follows(job: dict, before: dict, label: str, most: int) -> bool:
    """Whether a job of the trace (its attempt, code, ``gpu`` and ``block``) has the place that it says: it begins a block, or it is the next one
    of the block of the job just ``before`` it, which ended well, in the same attempt and on a card that both had alone."""
    at = job["block"]
    if at["index"] == 0:
        return at["first"] == label
    return (at["index"] < most and before.get("block") == {**at, "index": at["index"] - 1} and before["code"] == 0
            and before["attempt"] == job["attempt"] and all((x.get("gpu") or {}).get("status") == "OK" for x in (before, job)))
