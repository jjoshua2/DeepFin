"""A real child for the supervisors' launch tests: its helper outlives it and writes to the launch log late.

The 2026-12-18 VM run in miniature. The leader starts a helper in its own process group that ignores
SIGTERM/SIGINT, shares the launch log and learns of the leader's end only from a closed pipe: the exit condition of
Python's multiprocessing resource tracker, which then wrote its "leaked semaphore objects" warning. Both are tiny,
CPU-only scripts. The tests signal nothing themselves; the helper's state is read from /proc only.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

LEADER = """
import os, subprocess, sys, time
mode, helper, d = sys.argv[1:4]
r, w = os.pipe()
subprocess.Popen([sys.executable, helper, mode, d, str(r)], pass_fds=[r])
os.close(r)
print("leader up", flush=True)
while not os.path.exists(d + "/helper_ready"):
    time.sleep(0.01)
open(d + "/leader_ready", "w").close()
if mode.startswith("exit"):
    sys.exit(int(mode[4:]))
time.sleep(60)
"""
HELPER = """
import os, signal, sys, time
mode, d, r = sys.argv[1], sys.argv[2], int(sys.argv[3])
signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.signal(signal.SIGINT, signal.SIG_IGN)
with open(d + "/helper_pid", "w") as f:
    f.write(str(os.getpid()))
open(d + "/helper_ready", "w").close()
os.read(r, 1)  # returns at end of file: the leader is gone
time.sleep(0.3)
print("late line from the helper", flush=True)
if mode == "stay":
    time.sleep(6)  # holds the log open; bounded so that a failing run leaves nothing behind
    print("second late line", flush=True)
"""
FINAL_LOG = "leader up\nlate line from the helper\n"


def argv(tmp: Path, mode: str) -> list[str]:
    """Command line of the leader. ``mode``: "stop" and "stay" wait to be stopped (the helper of "stay" never
    finishes by itself); "exit<code>" exits with that code once the helper is up."""
    (tmp / "leader.py").write_text(LEADER)
    (tmp / "helper.py").write_text(HELPER)
    return [sys.executable, str(tmp / "leader.py"), mode, str(tmp / "helper.py"), str(tmp)]


def up(tmp: Path) -> bool:
    return (tmp / "leader_ready").exists()


def settled(log: Path) -> str:
    """The log once the helper's late line is in it (it is already there unless the hash was taken early)."""
    limit = time.monotonic() + 10
    while "late line" not in log.read_text() and time.monotonic() < limit:
        time.sleep(0.05)
    return log.read_text()


def helper_state(tmp: Path) -> str:
    """The helper's /proc state letter, "X" once it is gone. Looked at, never signalled."""
    stat = Path(f"/proc/{int((tmp / 'helper_pid').read_text())}/stat")
    try:
        return stat.read_text().rpartition(")")[2].split()[0]
    except OSError:
        return "X"
