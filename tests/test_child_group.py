"""The child-group signal helper and the suite-wide kill guard.

Every test here replaces the underlying ``os`` signalling functions with recorders BEFORE it exercises
any code, so a broken helper or guard still cannot signal a real process. No test passes a made-up pid
to a real ``os.kill`` or ``os.killpg``.
"""

from __future__ import annotations

import os
import signal
import subprocess
from unittest.mock import patch

import pytest

from chess_anti_engine.utils import child_group
from tests import kill_guard

OWN_PID, OWN_GROUP = 5000, 4000


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, *args) -> None:
        self.calls.append(args)


def _patched(groups: dict[int, int]):
    """os.killpg -> recorder; process groups come from ``groups`` (pid -> pgid), never the real table."""
    rec = Recorder()

    def getpgid(pid: int) -> int:
        if pid not in groups:
            raise ProcessLookupError(pid)
        return groups[pid]

    stack = [
        patch.object(child_group.os, "killpg", rec),
        patch.object(child_group.os, "getpgid", getpgid),
        patch.object(child_group.os, "getpgrp", lambda: OWN_GROUP),
        patch.object(child_group.os, "getpid", lambda: OWN_PID),
    ]
    return rec, stack


def _run(groups: dict[int, int], pid, sig=signal.SIGTERM) -> list[tuple]:
    rec, stack = _patched(groups)
    for p in stack:
        p.start()
    try:
        child_group.signal_child_group(pid, sig)
    finally:
        for p in reversed(stack):
            p.stop()
    return rec.calls


def test_signals_only_a_child_that_leads_its_own_group():
    assert _run({7001: 7001}, 7001) == [(7001, signal.SIGTERM)]


@pytest.mark.parametrize(("pid", "groups"), [
    (1, {1: 1}),                       # killpg(1) is kill(-1): every process the user owns
    (0, {0: 0}),
    (-1, {}),
    (True, {1: 1}),                    # bool is an int subclass; refused by type
    ("7001", {7001: 7001}),
    (OWN_PID, {OWN_PID: OWN_PID}),     # this process
    (7002, {7002: OWN_GROUP}),         # a member of our own group
    (OWN_GROUP, {OWN_GROUP: OWN_GROUP}),  # our own group's leader
    (7003, {7003: 1}),                 # group 1
    (7004, {7004: 6000}),              # not the leader of its group
    (7005, {}),                        # gone
])
def test_refuses_everything_else_without_signalling(pid, groups):
    rec, stack = _patched(groups)
    for p in stack:
        p.start()
    try:
        with pytest.raises(child_group.ChildGroupRefused):
            child_group.signal_child_group(pid, signal.SIGTERM)
    finally:
        for p in reversed(stack):
            p.stop()
    assert rec.calls == []


class FakeChild:
    def __init__(self, pid: int, *, exits_on_term: bool, running: bool = True) -> None:
        self.pid, self.exits_on_term, self.running = pid, exits_on_term, running
        self.waits: list[float] = []

    def poll(self):
        return None if self.running else 0

    def wait(self, timeout: float):
        self.waits.append(timeout)
        if not self.exits_on_term and len(self.waits) == 1:
            raise subprocess.TimeoutExpired("child", timeout)
        self.running = False
        return 0


def test_stop_child_group_terms_then_kills_and_skips_a_finished_child():
    for exits, expected in ((True, [signal.SIGTERM]), (False, [signal.SIGTERM, signal.SIGKILL])):
        rec, stack = _patched({7001: 7001})
        for p in stack:
            p.start()
        try:
            child_group.stop_child_group(FakeChild(7001, exits_on_term=exits))
        finally:
            for p in reversed(stack):
                p.stop()
        assert [c[1] for c in rec.calls] == expected
        assert {c[0] for c in rec.calls} == {7001}
    rec, stack = _patched({7001: 7001})
    for p in stack:
        p.start()
    try:
        child_group.stop_child_group(FakeChild(7001, exits_on_term=True, running=False))
        with pytest.raises(child_group.ChildGroupRefused):
            child_group.stop_child_group(FakeChild(1, exits_on_term=True))  # the reviewer's fake child
    finally:
        for p in reversed(stack):
            p.stop()
    assert rec.calls == []


def test_supervisors_use_the_shared_helper():
    """VTP's and VLC's supervisors stop children only through stop_child_group."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for name in ("scripts/tied_control.py", "scripts/vlc_control.py"):
        text = (root / name).read_text()
        assert "stop_child_group(child)" in text
        assert "os.killpg" not in text
        assert "os.kill(" not in text


# ── The suite-wide guard ───────────────────────────────────────────────────


def test_guard_is_installed_for_the_whole_suite():
    assert os.kill is kill_guard.guarded_kill
    assert os.killpg is kill_guard.guarded_killpg
    assert kill_guard._runner_group == [os.getpgrp()]


def _guarded(call, *args):
    """Run a guard function with its real targets replaced by recorders."""
    kill, killpg = Recorder(), Recorder()
    with patch.dict(kill_guard._real, kill=kill, killpg=killpg):
        try:
            call(*args)
            refused = False
        except kill_guard.KillGuardError:
            refused = True
    return refused, kill.calls, killpg.calls


@pytest.mark.parametrize("pid", [0, -1, -7001, 1])
def test_guard_refuses_kill_of_groups_and_init(pid):
    refused, kill, killpg = _guarded(kill_guard.guarded_kill, pid, signal.SIGTERM)
    assert refused
    assert (kill, killpg) == ([], [])


@pytest.mark.parametrize("pgid", [1, 0, -1, "runner"])
def test_guard_refuses_killpg_of_init_and_the_runner(pgid):
    pgid = kill_guard._runner_group[0] if pgid == "runner" else pgid
    refused, kill, killpg = _guarded(kill_guard.guarded_killpg, pgid, signal.SIGTERM)
    assert refused
    assert (kill, killpg) == ([], [])


def test_guard_passes_a_real_child_target_through():
    refused, kill, _ = _guarded(kill_guard.guarded_kill, 7001, 0)
    assert not refused
    assert kill == [(7001, 0)]
    other = kill_guard._runner_group[0] + 1
    refused, _, killpg = _guarded(kill_guard.guarded_killpg, other, signal.SIGTERM)
    assert not refused
    assert killpg == [(other, signal.SIGTERM)]
