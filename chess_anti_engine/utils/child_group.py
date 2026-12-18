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
its pid, so the group id cannot be reused and the group can still be signalled safely. A child that
is no longer ours to reap (``returncode`` set, by ``child.poll()`` or because something else reaped
it) is never signalled: its pid may already belong to another process.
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
    group's id) stays reserved until :func:`stop_child_group` has emptied the group.

    If something else reaped the child, its ``returncode`` is set here: it is no longer held."""
    if child.returncode is not None:
        return False
    try:
        return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
    except ChildProcessError:
        if child.poll() is None:  # Popen records 0 for a child it cannot wait for
            child.returncode = 0
        return False


def _signal_held(child: Any, sig: int) -> bool:
    """Signal the child's group only while this process positively holds the unreaped child."""
    child_running(child)  # sets returncode if the child was reaped behind our back
    if child.returncode is not None:
        return False
    signal_child_group(child.pid, sig)
    return True


def _pids() -> list[int]:
    return [int(name) for name in os.listdir("/proc") if name.isdigit()]


def _stat(pid: int) -> tuple[str, int] | None:
    """(state, process group) of a process, or None once it is gone."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
            state, _ppid, group = f.read().rpartition(")")[2].split()[:3]
        return state, int(group)
    except (OSError, ValueError):
        return None


def _threads(pid: int) -> int:
    try:
        return len(os.listdir(f"/proc/{pid}/task"))
    except OSError:
        return 0


def group_members(pgid: int) -> list[int]:
    """Members of process group ``pgid``, other than its leader, that can still write. A zombie holds no
    open file, unless only its main thread exited: then its other threads are still listed."""
    found = []
    for pid in _pids():
        stat = None if pid == pgid else _stat(pid)
        if stat is None or stat[1] != pgid or stat[0] == "X":
            continue
        if stat[0] != "Z" or _threads(pid) > 1:
            found.append(pid)
    return found


def group_empty(pgid: int) -> bool:
    """Two scans in a row find no member: one scan is a snapshot that a member forking during it can evade."""
    return not group_members(pgid) and not group_members(pgid)


def _wait(done: Any, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while not done():
        if time.monotonic() >= deadline:
            return False
        time.sleep(TICK)
    return True


def stop_child_group(child: Any, *, term_wait: float = 6, drain_wait: float = 2, kill_wait: float = 5) -> None:
    """Return only when the child and every other member of its group have exited, then reap the child.

    A running child's group gets SIGTERM and ``term_wait`` for the child to exit. The rest of the group then
    has ``drain_wait`` to finish by itself (and write its last lines). What is left gets SIGTERM, if the group
    has not had one, and ``drain_wait`` again; then SIGKILL and ``kill_wait``. Raises :class:`ChildGroupAlive`
    if the group is still running after that.

    Signals are sent only while the child is still ours to reap. For a child that is not (see the module
    text), the group gets ``drain_wait`` and is never signalled; if it is still running, that is an error."""
    pid = child.pid

    def quiet() -> bool:
        return not child_running(child) and group_empty(pid)

    termed = child_running(child) and _signal_held(child, signal.SIGTERM)
    if termed:
        _wait(lambda: not child_running(child), term_wait)
    if child_running(child) or not _wait(quiet, drain_wait):
        steps = [(signal.SIGKILL, kill_wait)] if termed else [(signal.SIGTERM, drain_wait), (signal.SIGKILL, kill_wait)]
        for sig, timeout in steps:
            if not _signal_held(child, sig) or _wait(quiet, timeout):
                break
        if not quiet():
            raise ChildGroupAlive(f"group of child {pid} is still running"
                                  + ("" if child.returncode is None else "; the child was reaped, nothing signalled"))
    if child.returncode is None:
        child.wait()
