"""Session-wide refusal of ``os.kill`` / ``os.killpg`` calls that would signal far more than one child.

``os.kill(0, s)`` signals our own group, ``os.kill(-1, s)`` and ``os.killpg(1, s)`` every process the user
owns; a fake child with pid 1 did that twice on 2026-12-17, killing unrelated sessions and jobs.
``install()`` (called first thing by ``tests/conftest.py``) replaces both functions for the whole suite.
A test that replaces them itself (``monkeypatch.setattr(os, "kill", ...)``) still never signals anything.
"""
from __future__ import annotations

import os
from typing import Any


class KillGuardError(RuntimeError):
    """A test asked for a signal to pid 0, a negative pid, pid 1 or the test runner's own group."""


_real: dict[str, Any] = {}
_runner_group: list[int] = []


def guarded_kill(pid: int, sig: int) -> None:
    if pid <= 0 or pid == 1:
        raise KillGuardError(f"os.kill({pid}, {sig}) refused under pytest")
    _real["kill"](pid, sig)


def guarded_killpg(pgid: int, sig: int) -> None:
    if pgid <= 1 or pgid in _runner_group:
        raise KillGuardError(f"os.killpg({pgid}, {sig}) refused under pytest")
    _real["killpg"](pgid, sig)


def install() -> None:
    if _real:
        return
    _real.update(kill=os.kill, killpg=os.killpg)
    _runner_group.append(os.getpgrp())
    os.kill = guarded_kill
    os.killpg = guarded_killpg
