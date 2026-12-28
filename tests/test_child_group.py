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
from scripts import run_block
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
    the signal they die of (None: they finish by themselves when first looked at after the leader is gone; a
    float: so many seconds after the hard kill, as one that stands in a request to the graphics driver).
    ``lost``: something else reaped the leader, so waiting for it fails as it does for a pid that is not ours;
    ``lost_on``: that happens when this signal arrives."""

    def __init__(self, pid: int, *, exits_on: int | None = signal.SIGTERM,
                 others: Mapping[int, float | None] | None = None, exited: bool = False, polled: bool = False,
                 lost: bool = False, lost_on: int | None = None) -> None:
        self.pid, self.exits_on, self.lost, self.lost_on = pid, exits_on, lost, lost_on
        self.others: dict[int, float | None] = dict(others or {})
        self.late: dict[int, float] = {}  # when those end that need longer
        self.returncode = 0 if polled else None
        self.running, self.reaps = not (exited or polled or lost), 0

    def poll(self):
        if self.lost and self.returncode is None:
            self.returncode = 0  # what Popen records for a child it cannot wait for
        return self.returncode

    def wait(self):
        assert not self.running
        assert not self.lost
        self.reaps += 1
        self.returncode = -1
        return self.returncode


def _stop(child: FakeChild, groups: dict[int, int] | None = None, by=child_group.stop_child_group, **waits) -> list[tuple]:
    """stop_child_group, or its caller ``by``, against a fake child: every os and /proc access is replaced, and time does not pass.
    The fake pid reaches only these replacements; child_running and the held check run for real against them."""
    rec, stack = _patched({child.pid: child.pid} if groups is None else groups)
    now = [0.0]

    def killpg(pgid: int, sig: int) -> None:
        rec(pgid, sig)
        if sig in (child.exits_on, signal.SIGKILL):
            child.running = False
        if sig == child.lost_on:
            child.lost = True
        if sig == signal.SIGKILL:
            child.late |= {p: now[0] + s for p, s in child.others.items() if isinstance(s, float) and p not in child.late}
        child.others = {p: s for p, s in child.others.items() if s == NEVER or p in child.late or sig not in (s, signal.SIGKILL)}

    def members(pgid: int) -> list[int]:
        assert pgid == child.pid
        if not child.running:
            child.others = {p: s for p, s in child.others.items() if s is not None and now[0] < child.late.get(p, float("inf"))}
        return list(child.others)

    def waitid(idtype: int, pid: int, options: int):
        assert (idtype, pid) == (os.P_PID, child.pid)
        assert options & os.WNOWAIT  # never reaps
        assert child.returncode is None  # a reaped pid is never waited for again
        if child.lost:
            raise ChildProcessError(pid)
        return None if child.running else object()

    stack += [
        patch.object(child_group.os, "killpg", killpg),
        patch.object(child_group.os, "waitid", waitid),
        patch.object(child_group, "group_members", members),
        patch.object(child_group.time, "monotonic", lambda: now[0]),
        patch.object(child_group.time, "sleep", lambda s: now.__setitem__(0, now[0] + s)),
    ]
    for p in stack:
        p.start()
    try:
        by(child, **waits)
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
    (lambda: FakeChild(7001, exits_on=KILL, others={7002: KILL}), [TERM, KILL]),
    # The leader exited by itself (unreaped): no signal unless a member stays; then SIGTERM before SIGKILL.
    (lambda: FakeChild(7001, exited=True), []),
    (lambda: FakeChild(7001, exited=True, others={7002: None}), []),
    (lambda: FakeChild(7001, exited=True, others={7002: TERM}), [TERM]),
    (lambda: FakeChild(7001, exited=True, others={7002: KILL}), [TERM, KILL]),
])
def test_stop_child_group_returns_only_with_the_whole_group_gone(child, expected):
    c = child()
    calls = _stop(c)
    assert [s for _, s in calls] == expected
    assert {p for p, _ in calls} <= {7001}
    assert (c.running, c.others, c.reaps) == (False, {}, 1)  # reaped last, after the group emptied


@pytest.mark.parametrize(("child", "expected"), [
    (lambda: FakeChild(7001, polled=True, others={7002: KILL}), []),     # the caller reaped it with poll()
    (lambda: FakeChild(7001, lost=True, others={7002: KILL}), []),       # something else reaped it
    # Reaped by something else after the SIGTERM that was sent while it was still held: no SIGKILL follows.
    (lambda: FakeChild(7001, lost_on=TERM, others={7002: KILL}), [TERM]),
    (lambda: FakeChild(7001, exited=True, lost_on=TERM, others={7002: KILL}), [TERM]),
])
def test_a_child_that_is_no_longer_held_is_never_signalled(child, expected):
    """Its pid may belong to another process by now. A group still running is an error, not a silent return."""
    c = child()
    with patch.object(child_group, "signal_child_group", wraps=child_group.signal_child_group) as sig, \
            pytest.raises(child_group.ChildGroupAlive):
        _stop(c)
    assert [a.args[1] for a in sig.call_args_list] == expected
    assert c.returncode is not None
    assert c.reaps == 0


def test_stop_child_group_fails_closed():
    stuck = FakeChild(7001, others={7002: NEVER})  # survives SIGKILL (uninterruptible)
    with patch.object(FakeChild, "wait", lambda self: pytest.fail("reaped with a live group")), \
            pytest.raises(child_group.ChildGroupAlive):
        _stop(stuck)
    # Not held and the group already empty: nothing to signal, nothing to reap.
    for gone in (FakeChild(7001, polled=True), FakeChild(7001, lost=True)):
        assert _stop(gone) == []
        assert (gone.returncode, gone.reaps) == (0, 0)
    with pytest.raises(child_group.ChildGroupRefused):
        _stop(FakeChild(1))  # the reviewer's fake child
    with pytest.raises(child_group.ChildGroupRefused):
        _stop(FakeChild(7001), groups={7001: 6000})  # not the leader of its group


def test_a_block_waits_for_players_that_stand_in_the_driver_and_nobody_else_does(capsys):
    """48 s in card test 2 (2026-12-28), and up to 203 s seen before that. What has not ended after four minutes is an error there too."""
    for seconds in (48.0, 203.0):
        stands = FakeChild(7001, exits_on=KILL, others={7002: seconds, 7003: KILL})
        assert _stop(stands, by=run_block.ends) == [(7001, TERM), (7001, KILL)]
        assert (stands.others, stands.reaps) == ({}, 1)
        assert capsys.readouterr().out == f"it took {seconds + 6:.0f} s until all processes of the block had ended\n"  # 6 s after the first signal
        with pytest.raises(child_group.ChildGroupAlive):
            _stop(FakeChild(7001, exits_on=KILL, others={7002: seconds}))
    with pytest.raises(child_group.ChildGroupAlive):
        _stop(FakeChild(7001, exits_on=KILL, others={7002: 300.0}), by=run_block.ends)
    _stop(FakeChild(7001, others={7002: KILL}), by=run_block.ends)
    assert capsys.readouterr().out == ""  # an ordinary end says nothing of its time


# ── The group scan (every /proc access replaced) ───────────────────────────


def _scan(table: dict[int, tuple[str, int, int] | None], pgid: int = 7001) -> list[int]:
    """group_members over a made-up process table: pid -> (state, group, threads), None for a vanished entry."""
    def stat(pid: int) -> tuple[str, int] | None:
        row = table[pid]
        return None if row is None else row[:2]

    def threads(pid: int) -> int:
        row = table[pid]
        return 0 if row is None else row[2]

    with patch.object(child_group, "_pids", lambda: list(table)), patch.object(child_group, "_stat", stat), \
            patch.object(child_group, "_threads", threads):
        return child_group.group_members(pgid)


def test_group_scan_counts_what_can_still_write():
    assert _scan({
        7001: ("Z", 7001, 1),   # the unreaped leader itself
        7002: ("S", 7001, 1),   # a sleeping member
        7003: ("R", 7001, 4),
        7004: ("Z", 7001, 1),   # a zombie: no open file
        7005: ("Z", 7001, 3),   # only its main thread exited; the others still run
        7006: ("X", 7001, 1),
        7007: ("S", 6000, 1),   # another group
        7008: None,             # exited during the scan
    }) == [7002, 7003, 7005]


def test_group_is_empty_only_after_two_empty_scans():
    """A member that forks during one scan can be missed by it; the group counts as empty on the second."""
    for scans, empty in (([[], []], True), ([[], [7002]], False), ([[7002], []], False)):
        seen = list(scans)
        with patch.object(child_group, "group_members", lambda pgid: seen.pop(0)):  # noqa: B023
            assert child_group.group_empty(7001) is empty


def test_proc_readers_on_this_process():
    """The real readers, pointed only at this test process."""
    me = os.getpid()
    assert me in child_group._pids()
    stat = child_group._stat(me)
    assert stat is not None
    assert stat == ("R", os.getpgrp())
    assert child_group._threads(me) >= 1
    assert child_group._stat(0) is None
    assert child_group._threads(0) == 0


def test_supervisors_use_the_shared_helper():
    """VTP's and VLC's supervisors stop children only through stop_child_group."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for name in ("scripts/tied_control.py", "scripts/vlc_control.py", "scripts/vm_control.py",
                 "scripts/vk_control.py", "scripts/vn_control.py"):
        text = (root / name).read_text()
        assert "stop_child_group(child)" in text
        assert "child.poll()" not in text  # poll() reaps: the group could no longer be signalled safely
        assert "os.killpg" not in text
        assert "os.kill(" not in text
    # VO's and VP's supervisors have no launch of their own: they run vn_control.Run's.
    for name, base in (("scripts/vo_control.py", "vn_control"), ("scripts/vp_control.py", "vo_control")):
        text = (root / name).read_text()
        assert f"class Run({base}.Run):" in text
        assert not any(x in text for x in ("subprocess", "os.kill", "def launch", "child.poll()"))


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
