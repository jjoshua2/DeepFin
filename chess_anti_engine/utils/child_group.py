"""Signal a supervised child's own process group, and refuse everything else.

``os.killpg(1, sig)`` is ``kill(-1, sig)``: it signals every process the user owns. A fake child with
pid 1 in a test did exactly that twice on 2026-12-17. Every supervisor that terminates a child it
started with ``start_new_session=True`` goes through :func:`signal_child_group`, which signals only a
group whose leader is that child, never pid 0/1, never this process and never this process's group.
"""
from __future__ import annotations

import os
import signal
import subprocess
from typing import Any


class ChildGroupRefused(RuntimeError):
    """The pid does not lead a separate, existing process group; nothing was signalled."""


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


def stop_child_group(child: Any, *, term_wait: float = 6, kill_wait: float = 5) -> None:
    """SIGTERM a running child's group, then SIGKILL it if it outlives ``term_wait``."""
    if child.poll() is not None:
        return
    signal_child_group(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=term_wait)
    except subprocess.TimeoutExpired:
        signal_child_group(child.pid, signal.SIGKILL)
        child.wait(timeout=kill_wait)
