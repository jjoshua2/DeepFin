"""The child-group signal helper and the suite-wide kill guard.

Every test here replaces the underlying ``os`` signalling functions with recorders BEFORE it exercises
any code, so a broken helper or guard still cannot signal a real process. No test passes a made-up pid
to a real ``os.kill`` or ``os.killpg``.
"""

from __future__ import annotations

import os
import signal
from collections.abc import Mapping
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


NEVER = -1  # a group member no signal removes


class FakeChild:
    """A fake Popen. ``exits_on`` is the signal its leader dies of; ``others`` maps the group's other members to
    the signal they die of (None: they finish by themselves when first looked at after the leader is gone)."""

    def __init__(self, pid: int, *, exits_on: int | None = signal.SIGTERM, others: Mapping[int, int | None] | None = None,
                 reaped: bool = False) -> None:
        self.pid, self.exits_on = pid, exits_on
        self.others: dict[int, int | None] = dict(others or {})
        self.returncode = 0 if reaped else None
        self.running, self.reaps = not reaped, 0

    def poll(self):
        return self.returncode

    def wait(self):
        assert not self.running
        self.reaps += 1
        self.returncode = -1
        return self.returncode


def _stop(child: FakeChild, groups: dict[int, int] | None = None, **waits) -> list[tuple]:
    """stop_child_group against a fake child: every os and /proc access is replaced, and time does not pass."""
    rec, stack = _patched({child.pid: child.pid} if groups is None else groups)
    now = [0.0]

    def killpg(pgid: int, sig: int) -> None:
        rec(pgid, sig)
        if sig in (child.exits_on, signal.SIGKILL):
            child.running = False
        child.others = {p: s for p, s in child.others.items() if s == NEVER or sig not in (s, signal.SIGKILL)}

    def members(pgid: int) -> list[int]:
        assert pgid == child.pid
        if not child.running:
            child.others = {p: s for p, s in child.others.items() if s is not None}
        return list(child.others)

    def running(c: FakeChild) -> bool:
        assert c.returncode is None  # a reaped pid is never asked about again
        return c.running

    stack += [
        patch.object(child_group.os, "killpg", killpg),
        patch.object(child_group, "child_running", running),
        patch.object(child_group, "group_members", members),
        patch.object(child_group.time, "monotonic", lambda: now[0]),
        patch.object(child_group.time, "sleep", lambda s: now.__setitem__(0, now[0] + s)),
    ]
    for p in stack:
        p.start()
    try:
        child_group.stop_child_group(child, **waits)
    finally:
        for p in reversed(stack):
            p.stop()
    return rec.calls


TERM, KILL = signal.SIGTERM, signal.SIGKILL


@pytest.mark.parametrize(("child", "expected"), [
    (lambda: FakeChild(7001), [TERM]),                                   # leader exits on SIGTERM, group empty
    (lambda: FakeChild(7001, exits_on=KILL), [TERM, KILL]),              # leader ignores SIGTERM
    (lambda: FakeChild(7001, others={7002: None}), [TERM]),              # a straggler finishes by itself: no kill
    (lambda: FakeChild(7001, others={7002: KILL}), [TERM, KILL]),        # a straggler ignores SIGTERM and stays
    (lambda: FakeChild(7001, exits_on=None, others={7002: KILL}), [TERM, KILL]),
])
def test_stop_child_group_returns_only_with_the_whole_group_gone(child, expected):
    c = child()
    calls = _stop(c)
    assert [s for _, s in calls] == expected
    assert {p for p, _ in calls} == {7001}
    assert (c.running, c.others, c.reaps) == (False, {}, 1)  # reaped last, after the group emptied


def test_stop_child_group_after_a_normal_exit_drains_or_kills_the_group():
    """The leader already exited (unreaped): no SIGTERM; a straggler that stays is killed through the group."""
    cases: list[tuple[dict[int, int | None], list[int]]] = [({}, []), ({7002: None}, []), ({7002: KILL}, [KILL])]
    for others, expected in cases:
        c = FakeChild(7001, others=others)
        c.running = False
        assert [s for _, s in _stop(c)] == expected
        assert (c.others, c.reaps) == ({}, 1)


def test_stop_child_group_fails_closed():
    stuck = FakeChild(7001, others={7002: NEVER})  # survives SIGKILL (uninterruptible)
    with patch.object(FakeChild, "wait", lambda self: pytest.fail("reaped with a live group")), \
            pytest.raises(child_group.ChildGroupAlive):
        _stop(stuck)
    # A child the caller already reaped: nothing is signalled, and a live group is an error, not a silent return.
    assert _stop(FakeChild(7001, reaped=True)) == []
    with pytest.raises(child_group.ChildGroupAlive):
        _stop(FakeChild(7001, reaped=True, others={7002: KILL}))
    with pytest.raises(child_group.ChildGroupRefused):
        _stop(FakeChild(1))  # the reviewer's fake child
    with pytest.raises(child_group.ChildGroupRefused):
        _stop(FakeChild(7001), groups={7001: 6000})  # not the leader of its group


def test_supervisors_use_the_shared_helper():
    """VTP's and VLC's supervisors stop children only through stop_child_group."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for name in ("scripts/tied_control.py", "scripts/vlc_control.py", "scripts/vm_control.py"):
        text = (root / name).read_text()
        assert "stop_child_group(child)" in text
        assert "child.poll()" not in text  # poll() reaps: the group could no longer be signalled safely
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
