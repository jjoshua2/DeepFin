"""Signal a supervised child's own process group, and refuse everything else.

``os.killpg(1, sig)`` is ``kill(-1, sig)``: it signals every process the user owns. A fake child with
pid 1 in a test did exactly that twice on 2026-12-17. Every supervisor that terminates a child it
started with ``start_new_session=True`` goes through :func:`signal_child_group`, which signals only a
group whose leader is that child, never pid 0/1, never this process and never this process's group.

A supervisor that hashes its child's log must know the log is final: the child's exit is not enough,
because any other member of its group (Python's multiprocessing resource tracker ignores SIGTERM and
SIGINT and writes a warning once its pipe closes) still holds the log and can write after it. So the
supervisor polls with :func:`child_running`, which leaves the exited child unreaped, and ends with
:func:`stop_child_group`, which returns only once the whole group is gone. Unreaped, the child keeps
its pid, so the group id cannot be reused and the group can still be signalled safely.
"""
from __future__ import annotations

import os
import signal
import time
from typing import Any

TICK = 0.05


class ChildGroupRefused(RuntimeError):
    """The pid does not lead a separate, existing process group; nothing was signalled."""


class ChildGroupAlive(RuntimeError):
    """Members of the child's group are still running after the hard kill, or cannot be signalled."""


def signal_child_group(pid: int, sig: int) -> None:
    if type(pid) is not int or pid <= 1 or pid == os.getpid():
        raise ChildGroupRefused(f"refusing to signal process group of pid {pid!r}")
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError as exc:
        raise ChildGroupRefused(f"pid {pid} has no process group") from exc
    if pgid != pid or pgid <= 1 or pgid == os.getpgrp():
        raise ChildGroupRefused(f"pid {pid} does not lead its own group (group {pgid})")
    os.killpg(pgid, sig)


def child_running(child: Any) -> bool:
    """Whether the child has yet to exit. Unlike ``child.poll()`` this does not reap it, so its pid (the
    group's id) stays reserved until :func:`stop_child_group` has emptied the group."""
    if child.returncode is not None:
        return False
    try:
        return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
    except ChildProcessError:  # reaped elsewhere
        return child.poll() is None


def group_members(pgid: int) -> list[int]:
    """Running members of process group ``pgid`` other than its leader. A zombie holds no open file."""
    found = []
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == pgid:
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="utf-8", errors="replace") as f:
                state, _ppid, group = f.read().rpartition(")")[2].split()[:3]
        except (OSError, ValueError):
            continue  # exited during the scan
        if int(group) == pgid and state not in ("Z", "X"):
            found.append(int(name))
    return found


def _wait(done: Any, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while not done():
        if time.monotonic() >= deadline:
            return False
        time.sleep(TICK)
    return True


def stop_child_group(child: Any, *, term_wait: float = 6, drain_wait: float = 2, kill_wait: float = 5) -> None:
    """Return only when the child and every other member of its group have exited, then reap the child.

    A running child's group gets SIGTERM and ``term_wait`` to exit. The rest of the group then has
    ``drain_wait`` to finish by itself (and write its last lines); whatever is left gets SIGKILL."""
    pid = child.pid
    if child.returncode is not None:
        # Reaped by the caller (``child.poll()``): the pid is no longer ours, so nothing may be signalled.
        if not _wait(lambda: not group_members(pid), drain_wait):
            raise ChildGroupAlive(f"child {pid} was reaped while its group still runs; poll with child_running")
        return
    if child_running(child):
        signal_child_group(pid, signal.SIGTERM)
        _wait(lambda: not child_running(child), term_wait)
    if child_running(child) or not _wait(lambda: not group_members(pid), drain_wait):
        signal_child_group(pid, signal.SIGKILL)
        if not _wait(lambda: not child_running(child) and not group_members(pid), kill_wait):
            raise ChildGroupAlive(f"group of child {pid} outlived SIGKILL")
    child.wait()
