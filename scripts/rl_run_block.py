"""The conductor of a block (scripts/run_block.py): one pass of the GPU gate for several generation jobs, which it starts one after the other.

Started only by scripts/run_control.py, with a socket as its standard input. A line from there asks for one job: its label, its command and
its log. Before every job but the first it looks whether the card is still the block's own, and says ``over`` if not. It says how the job
ended, and goes on only after one that ended with 0 and left no process behind. The end of its input is the end of the block.

It holds the GPU device open and no memory on it: no torch. The first job's log begins with the gate's own words; every job's has the
block's ``RUN_BLOCK`` and ``RUN_GPU`` lines before the job writes there. The two are one write, because a stop may end this process at any
moment before the job starts: a further job's log with the first line alone would be refused by every resume (run_block.follows).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_anti_engine.utils import gpu_gate
from chess_anti_engine.utils.child_group import group_empty
from chess_anti_engine.utils.gpu_gate import ENV_ALLOW, ENV_PASSED, ENV_TEST, GateDecision, require_gpu_idle
from scripts import vn_control, vp_checks
from scripts.tied_phase_checks import require
from scripts.tied_prepare import read, sha

DRAIN_S = 2  # what a job that has ended left running may take to end by itself, as under a supervisor (child_group.stop_child_group)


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


def looks(start: dict, made: int, status: str) -> tuple[str | None, dict]:
    """Before a further job: (why the block is over, or None; what was seen of the card)."""
    if made >= start["block"]["generations"]:
        return f"it has made its {made} generations", {}
    if status != "OK":
        return "the gate passed beside a foreign job, and each generation asks it anew", {}
    why, used = gpu_gate.still_alone()
    return why, {"status": "OK", "memory_used_mib": used, "utilisation_pct": None, "foreign": []}


def plays(argv: list[str]) -> int:
    """The job's exit code. A stop goes to the whole group (child_group.stop_child_group), which has only as long as its leader lives: the job
    answers it, and this process waits for that. A handler, not SIG_IGN, which the job would inherit. A stop that comes before there is a job
    is passed on to it."""
    stopped: list[int] = []
    signal.signal(signal.SIGTERM, lambda signum, _: stopped.append(signum))
    try:
        job = subprocess.Popen(argv, stdin=subprocess.DEVNULL)
        if stopped:
            job.terminate()  # it did not exist yet when its group got the stop
        return job.wait()
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


def alone_again() -> bool:
    """Nothing of the job that has ended is left in this process's group, which it leads."""
    deadline = time.monotonic() + DRAIN_S
    while not group_empty(os.getpid()):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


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
    for made, line in enumerate(sys.stdin.buffer):
        job = json.loads(line)
        if made:
            over, seen = looks(start, made, passed.status)
            says(over=over)
            if over:
                break
        first = first or job["label"]
        writes_to(job["log"])
        place = {"first": first, "index": made, "conductor": os.getpid()}
        os.write(1, f"RUN_BLOCK {json.dumps(place, sort_keys=True)}\nRUN_GPU {json.dumps(seen, sort_keys=True)}\n".encode())  # both or none
        code = plays(job["argv"])
        goes_on = code == 0 and alone_again()
        writes_to(os.devnull)  # the log is final
        says(code=code, goes_on=goes_on)
        if not goes_on:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
