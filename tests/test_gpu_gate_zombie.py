"""A process that exits during the gate's scan must not refuse the gate (seen live twice).

An exiting task drops its mm before it becomes a zombie: from then on its cmdline reads empty and its
/proc/<pid>/fd reads EACCES even for its own user. The gate's pre-check (empty cmdline + State: Z) misses a
task that turns zombie between that check and the fd read; the state is re-read after the EACCES. A live
process whose fds are unreadable must still refuse. CPU only; no torch, no device.
"""

from __future__ import annotations

import os
import platform
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chess_anti_engine.utils import gpu_gate as g

UID = os.getuid()
SELF = 4_000_000  # a fake self pid, so the real zombie below is not excluded as our descendant
GPU_RDEV = 0xBEEF


def _proc_dir(root: Path, pid: int, ppid: int, argv: list[str]) -> Path:
    d = root / str(pid)
    d.mkdir(parents=True)
    (d / "status").write_text(f"Name:\tx\nUid:\t{UID}\t{UID}\t{UID}\t{UID}\nPPid:\t{ppid}\n")
    (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    (d / "environ").write_bytes(b"")
    return d


def _seams(root: Path, **kw: Any) -> g.Seams:
    base: dict[str, Any] = {"proc_root": root, "uid": UID, "pid": SELF, "sleep": lambda s: None,
                            "gpu_rdevs": lambda: {GPU_RDEV}}
    base.update(kw)
    return g.Seams(**base)


@pytest.fixture
def zombie():
    """A real, unreaped child that has exited: the kernel shows it as State Z with an EACCES fd dir."""
    if not sys.platform.startswith("linux"):
        pytest.skip("needs Linux /proc")
    child = subprocess.Popen(["true"])
    pdir = Path(f"/proc/{child.pid}")
    deadline = time.monotonic() + 5
    while g._proc_state(pdir) != "Z":
        assert time.monotonic() < deadline, "child never became a zombie"
        time.sleep(0.01)
    try:
        yield child.pid
    finally:
        child.wait()  # reap


def test_real_zombie_reads_as_dead_and_its_fds_are_eacces(zombie):
    pdir = Path(f"/proc/{zombie}")
    assert g._proc_state(pdir) == "Z"
    with pytest.raises(PermissionError):
        list((pdir / "fd").iterdir())
    assert g._exited_holding_nothing(pdir, lambda s: None)


def test_real_zombie_in_the_scan_is_not_a_refusal(zombie, tmp_path):
    """The real /proc entry, scanned whole: no refusal names the zombie."""
    root = tmp_path / "proc"
    _proc_dir(root, SELF, 1, ["python3", "-c", "pass"])
    (root / str(zombie)).symlink_to(f"/proc/{zombie}")
    reason, _, _ = g.probe_processes(_seams(root), SELF, UID)
    assert reason is None, reason


def test_task_turning_zombie_after_the_precheck_is_not_a_refusal(zombie, tmp_path):
    """The live race: cmdline still non-empty at the pre-check, then the fd read hits a (real) zombie's EACCES."""
    root = tmp_path / "proc"
    _proc_dir(root, SELF, 1, ["python3", "-c", "pass"])
    d = _proc_dir(root, zombie, 1, ["helper", "--x"])
    (d / "fd").symlink_to(f"/proc/{zombie}/fd")
    (d / "stat").symlink_to(f"/proc/{zombie}/stat")
    (d / "task").symlink_to(f"/proc/{zombie}/task")
    reason, _, notes = g.probe_processes(_seams(root), SELF, UID)
    assert reason is None, reason
    assert any(f"pid {zombie}" in n and "zombie/dead" in n for n in notes), notes


@pytest.mark.parametrize("comm", ["helper", "a) Z (b", "x y) X"])
def test_unreadable_fds_of_a_live_process_still_refuse(tmp_path, comm):
    """Not a zombie (state S): fail closed. A comm containing ') Z' must not be mistaken for the state."""
    root = tmp_path / "proc"
    _proc_dir(root, SELF, 1, ["python3", "-c", "pass"])
    d = _proc_dir(root, 702, 1, ["helper"])
    (d / "stat").write_text(f"702 ({comm}) S 1 702 702 0 -1 4194560\n")
    (d / "fd").mkdir()
    (d / "fd").chmod(0)
    sleeps: list[float] = []
    try:
        reason, _, _ = g.probe_processes(_seams(root, sleep=sleeps.append), SELF, UID)
    finally:
        (d / "fd").chmod(0o755)
    assert reason is not None
    assert "cannot read the fds of pid 702" in reason, reason
    assert len(sleeps) == 4  # it waited briefly (5 reads, 4 sleeps) for an exit before refusing


@pytest.mark.parametrize("state", ["Z", "X", "x"])
def test_stat_state_field_after_last_paren(tmp_path, state):
    d = tmp_path / "9"
    d.mkdir()
    (d / "stat").write_text(f"9 (a) S (b) {state} 1 9 9 0\n")
    assert g._proc_state(d) == state
    assert g._is_zombie(d)


def test_state_falls_back_to_status(tmp_path):
    d = tmp_path / "9"
    d.mkdir()
    (d / "status").write_text("Name:\tx\nState:\tZ (zombie)\n")
    assert g._is_zombie(d)
    (d / "status").write_text("Name:\tx\nState:\tR (running)\n")
    assert not g._is_zombie(d)


def _stat_line(pid: int, state: str) -> str:
    return f"{pid} (helper) {state} 1 {pid} {pid} 0 -1 4194560\n"


def _fake_task(d: Path, tid: int, state: str) -> None:
    t = d / "task" / str(tid)
    t.mkdir(parents=True)
    (t / "stat").write_text(_stat_line(tid, state))


def test_leader_zombie_with_a_live_thread_is_not_dead(tmp_path):
    d = tmp_path / "9"
    d.mkdir()
    (d / "stat").write_text(_stat_line(9, "Z"))
    _fake_task(d, 9, "Z")
    assert g._is_zombie(d)
    _fake_task(d, 10, "S")
    assert not g._is_zombie(d)


def test_unreadable_task_dir_is_not_dead(tmp_path):
    d = tmp_path / "9"
    d.mkdir()
    (d / "stat").write_text(_stat_line(9, "Z"))
    _fake_task(d, 9, "Z")
    (d / "task").chmod(0)
    try:
        assert not g._is_zombie(d)
    finally:
        (d / "task").chmod(0o755)


def test_real_process_whose_leader_exited_but_a_thread_holds_the_device_refuses(tmp_path):
    """The leader reads Z with an empty cmdline and an EACCES fd dir, but another thread still holds the fd table."""
    if not sys.platform.startswith("linux") or platform.machine() != "x86_64":
        pytest.skip("needs Linux /proc and the x86_64 exit syscall number")
    code = ("import ctypes,threading,time;f=open('/dev/null');"
            "threading.Thread(target=time.sleep,args=(30,)).start();time.sleep(0.1);ctypes.CDLL(None).syscall(60,0)")
    child = subprocess.Popen([sys.executable, "-c", code])
    try:
        pdir = Path(f"/proc/{child.pid}")
        deadline = time.monotonic() + 10
        while g._proc_state(pdir) != "Z":
            assert time.monotonic() < deadline, "leader never exited"
            time.sleep(0.01)
        assert not g._is_zombie(pdir)
        root = tmp_path / "proc"
        _proc_dir(root, SELF, 1, ["python3", "-c", "pass"])
        (root / str(child.pid)).symlink_to(f"/proc/{child.pid}")
        null_rdev = os.stat("/dev/null").st_rdev
        reason, _, _ = g.probe_processes(_seams(root, gpu_rdevs=lambda: {null_rdev}), SELF, UID)
        assert reason is not None
        assert f"pid {child.pid}" in reason, reason
    finally:
        child.kill()
        child.wait()


def test_a_process_that_turns_zombie_during_the_poll_is_skipped(tmp_path):
    """EACCES while the task is still exiting (state R); it becomes Z on the 3rd state read."""
    root = tmp_path / "proc"
    _proc_dir(root, SELF, 1, ["python3", "-c", "pass"])
    d = _proc_dir(root, 702, 1, ["helper"])
    (d / "stat").write_text(_stat_line(702, "R"))
    (d / "fd").mkdir()
    (d / "fd").chmod(0)
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        if len(sleeps) == 2:
            (d / "stat").write_text(_stat_line(702, "Z"))

    try:
        reason, _, notes = g.probe_processes(_seams(root, sleep=sleep), SELF, UID)
    finally:
        (d / "fd").chmod(0o755)
    assert reason is None, reason
    assert len(sleeps) == 2
    assert any("pid 702" in n and "zombie/dead" in n for n in notes), notes


def test_per_fd_eacces_on_a_zombie_is_skipped(tmp_path):
    root = tmp_path / "proc"
    _proc_dir(root, SELF, 1, ["python3", "-c", "pass"])
    d = _proc_dir(root, 702, 1, ["helper"])
    (d / "stat").write_text(_stat_line(702, "Z"))
    (d / "fd").mkdir()
    (d / "fd" / "3").write_text("")

    def fd_stat(_path: Path) -> Any:
        raise PermissionError("denied")

    reason, _, notes = g.probe_processes(_seams(root, fd_stat=fd_stat), SELF, UID)
    assert reason is None, reason
    assert any("pid 702" in n and "zombie/dead" in n for n in notes), notes
    (d / "stat").write_text(_stat_line(702, "S"))
    reason, _, _ = g.probe_processes(_seams(root, fd_stat=fd_stat), SELF, UID)
    assert reason is not None
    assert "cannot read fd 3 of pid 702" in reason, reason


def test_pid_that_vanishes_after_eacces_is_skipped(tmp_path):
    root = tmp_path / "proc"
    _proc_dir(root, SELF, 1, ["python3", "-c", "pass"])
    d = _proc_dir(root, 702, 1, ["helper"])
    (d / "stat").write_text(_stat_line(702, "S"))
    (d / "fd").mkdir()
    (d / "fd" / "3").write_text("")

    def fd_stat(_path: Path) -> Any:
        shutil.rmtree(d)
        raise PermissionError("denied")

    reason, _, notes = g.probe_processes(_seams(root, fd_stat=fd_stat), SELF, UID)
    assert reason is None, reason
    assert any("pid 702" in n for n in notes), notes


# ── The look between two children of one launch: it waits, and lets a process be that the kernel is ending ──

LIVES, ENDS = 0x400000, 0x40040C  # a task's flags as Linux 6.18 showed them of a live process and of one in the middle of its end; 0x4 is PF_EXITING
TODAYS = "cannot read the fds of pid 702 ({}): [Errno 13] Permission denied: '{}/fd'; its GPU use cannot be checked"


def _device(rdev: int) -> Any:
    return SimpleNamespace(st_mode=stat.S_IFCHR, st_rdev=rdev)


class Shut:
    """Process 702, whose fds cannot be read. ``then`` comes over it after ``at`` seconds of the look's waiting."""

    def __init__(self, tmp_path: Path, argv: list[str], tasks: dict[int, tuple[str, int]], then: Callable[[Shut], None] | None = None, at: float = 1.0) -> None:
        self.root, self.slept, self.then, self.at = tmp_path / "proc", 0.0, then, at
        _proc_dir(self.root, SELF, 1, ["python3", "-c", "pass"])
        self.d = _proc_dir(self.root, 702, 1, argv)
        for tid, (state, flags) in tasks.items():
            (self.d / "task" / str(tid)).mkdir(parents=True)
            (self.d / "task" / str(tid) / "stat").write_text(f"{tid} (a) R (b) {state} 1 702 702 0 -1 {flags} 7 7\n")
        (self.d / "stat").write_text((self.d / "task/702/stat").read_text())
        (self.d / "fd").mkdir()
        (self.d / "fd/3").write_text("")
        (self.d / "fd").chmod(0)
        self.stats: dict[Path, Any] = {self.d / "fd/3": _device(0)}  # None: it cannot be read

    def opens(self, rdev: int | None = 0) -> None:
        """``rdev``: of the device behind its fd; None: the list of its fds can be read, and the fd itself cannot."""
        self.stats[self.d / "fd/3"] = None if rdev is None else _device(rdev)
        (self.d / "fd").chmod(0o755)

    def shuts(self) -> None:
        (self.d / "fd").chmod(0)

    def goes(self) -> None:
        (self.d / "fd").chmod(0o755)
        shutil.rmtree(self.d)

    def sleep(self, s: float) -> None:
        self.slept += s
        if self.then is not None and self.slept >= self.at:
            then, self.then = self.then, None
            then(self)

    def fd_stat(self, path: Path) -> Any:
        if self.stats[path] is None:
            raise PermissionError("denied")
        return self.stats[path]

    def looks(self) -> tuple[str | None, list[str]]:
        """still_alone's reason, and whom it names."""
        named: list[str] = []
        try:
            return g.still_alone(_seams(self.root, sleep=self.sleep, fd_stat=self.fd_stat), asks=False, queries=named)[0], named
        finally:
            if self.d.exists():
                (self.d / "fd").chmod(0o755)

    def todays(self, argv: str) -> str:
        return g.one_line(TODAYS.format(argv, self.d))  # still_alone gives one line, cut at 200 characters


ONE = {702: ("D", LIVES)}


def _turns_zombie(p: Shut) -> None:
    for f in (p.d / "stat", p.d / "task/702/stat"):
        f.write_text(_stat_line(702, "Z"))


@pytest.mark.parametrize("then", [Shut.goes, _turns_zombie], ids=["is gone", "is a zombie"])
def test_a_process_that_ends_during_the_look_ends_no_block(tmp_path, then):
    p = Shut(tmp_path, [], ONE, then)
    assert p.looks() == (None, [])
    assert 1.0 <= p.slept < 1.2  # no longer than it has to


def test_a_process_that_lives_and_stays_unreadable_is_refused_with_todays_words(tmp_path):
    p = Shut(tmp_path, ["own.py", "--x"], ONE)
    assert p.looks() == (p.todays("own.py --x"), [])
    assert p.slept == pytest.approx(3.08)  # the three seconds that docs/operations.md names, after the full check's tenth


@pytest.mark.parametrize(("rdev", "why"), [(GPU_RDEV, "a process holds the GPU device: pid 702 via fd 3: own.py"), (0, None)], ids=["holds the card", "holds nothing"])
def test_a_process_that_becomes_readable_is_judged_by_its_fds(tmp_path, rdev, why):
    assert Shut(tmp_path, ["own.py"], ONE, lambda p: p.opens(rdev)).looks() == (why, [])


def test_one_that_becomes_readable_and_is_a_query_is_let_be_like_any_query(tmp_path):
    def shows(p: Shut) -> None:
        p.opens(GPU_RDEV)
        (p.d / "exe").symlink_to("/usr/lib/wsl/lib/nvidia-smi")
        p.stats[p.d / "exe"] = SimpleNamespace(st_uid=0, st_mode=stat.S_IFREG | 0o555)

    assert Shut(tmp_path, ["nvidia-smi", "-q"], ONE, shows).looks() == (None, ["pid 702: nvidia-smi -q"])


def test_one_whose_single_fd_cannot_be_read_then_is_not_waited_for_a_second_time(tmp_path):
    p = Shut(tmp_path, ["own.py"], ONE, lambda p: p.opens(None))
    assert p.looks() == ("cannot read fd 3 of pid 702 (own.py): denied; its GPU use cannot be checked", [])
    assert p.slept < 1.3


@pytest.mark.parametrize("tasks", [{702: ("D", ENDS)}, {702: ("Z", ENDS), 703: ("D", ENDS)}, {702: ("D", ENDS), 703: ("X", LIVES)}], ids=["one task", "the leader is dead", "a thread is dead"])
def test_a_process_that_the_kernel_is_ending_ends_no_block_and_is_named(tmp_path, tasks):
    """As on 2026-12-29: no command line, unreadable fds, and an end that lasts until the card is free."""
    p = Shut(tmp_path, [], tasks)
    assert p.looks() == (None, ["pid 702: the kernel is ending it, and its fds cannot be read: <empty cmdline>"])
    assert p.slept == pytest.approx(g.LOOK_AGAIN_S + 0.08)


@pytest.mark.parametrize(("then", "named"), [(Shut.goes, []), (Shut.shuts, ["pid 702: the kernel is ending it, and its fds cannot be read: own.py"])], ids=["it is gone", "it is still ending"])
def test_one_whose_end_begins_between_the_list_of_its_fds_and_the_look_at_one(tmp_path, then, named):
    p = Shut(tmp_path, ["own.py"], {702: ("D", ENDS)}, then, at=0.1)
    p.opens(None)
    assert p.looks() == (None, named)


@pytest.mark.parametrize("tasks", [{702: ("Z", ENDS), 703: ("S", LIVES)}, {702: ("D", ENDS), 703: ("R", LIVES), 704: ("D", ENDS)}], ids=["behind a dead leader", "among others"])
def test_one_thread_that_lives_is_enough_to_refuse(tmp_path, tasks):
    p = Shut(tmp_path, [], tasks)
    assert p.looks() == (p.todays("<empty cmdline>"), [])


@pytest.mark.parametrize("text", ["702 (x) D 1 702", "702 (x) D 1 702 702 0 -1 many 7", ""], ids=["too short", "no number", "empty"])
def test_what_cannot_be_read_of_a_task_is_no_end(tmp_path, text):
    p = Shut(tmp_path, [], {702: ("D", ENDS)})
    (p.d / "task/702/stat").write_text(text)
    assert p.looks() == (p.todays("<empty cmdline>"), [])


def test_one_that_goes_right_after_the_last_look_is_gone(tmp_path, monkeypatch):
    p = Shut(tmp_path, [], ONE)
    monkeypatch.setattr(g, "_in_its_end", lambda _: p.goes() or False)
    assert p.looks() == (None, [])


class Threads:
    """A process's folder whose threads differ from look to look; the last look stays. A thread is its flags, or None: gone before it could be read."""

    def __init__(self, *looks: list[int | None], flags: int | None = None) -> None:
        self.looks, self.flags = list(looks), flags

    def __truediv__(self, _: str) -> Threads:
        return self

    def iterdir(self) -> list[Threads]:
        now = self.looks.pop(0) if len(self.looks) > 1 else self.looks[0]
        return [Threads(flags=flags) for flags in now]

    def read_text(self) -> str:
        if self.flags is None:
            raise FileNotFoundError
        return f"7 (x) D 1 7 7 0 -1 {self.flags} 0"


@pytest.mark.parametrize(("looks", "end"), [
    ([[ENDS, None], [ENDS]], True), ([[ENDS], [ENDS, None], [ENDS]], True), ([[ENDS], [ENDS, LIVES]], False), ([[ENDS, LIVES], [ENDS], [ENDS, LIVES]], False),
    ([[ENDS], [ENDS, LIVES]] * 20, False),
], ids=["a thread goes", "one goes in the second look", "a new thread was missed", "one was missed in the second look", "no two looks agree"])
def test_one_look_alone_does_not_decide_that_a_process_is_ending(looks, end):
    folder: Any = Threads(*looks)
    assert g._in_its_end(folder) is end


def test_no_task_is_no_end(tmp_path):
    p = Shut(tmp_path, [], {702: ("D", ENDS)})
    shutil.rmtree(p.d / "task/702")
    assert p.looks() == (p.todays("<empty cmdline>"), [])


def test_a_process_in_its_end_hides_no_job_behind_it(tmp_path):
    p = Shut(tmp_path, [], {702: ("D", ENDS)})
    d = _proc_dir(p.root, 703, 1, ["own.py"])
    (d / "fd").mkdir()
    (d / "fd/5").write_text("")
    p.stats[d / "fd/5"] = _device(GPU_RDEV)
    why, named = p.looks()
    assert (why, len(named)) == ("a process holds the GPU device: pid 703 via fd 5: own.py", 1)


@pytest.mark.parametrize("tasks", [{702: ("D", ENDS)}, ONE], ids=["in its end", "lives"])
def test_the_full_check_waits_and_refuses_as_before(tmp_path, tasks):
    """A launch asks again by itself. Only the look between two children gives a process time, and lets one be."""
    p = Shut(tmp_path, [], tasks)
    try:
        assert g.probe_processes(_seams(p.root, sleep=p.sleep, fd_stat=p.fd_stat), SELF, UID)[0] == TODAYS.format("<empty cmdline>", p.d)
    finally:
        p.opens()
    assert p.slept == pytest.approx(0.08)


def test_an_allowlisted_agent_costs_no_wait(tmp_path):
    p = Shut(tmp_path, ["/usr/bin/ssh-agent", "-s"], ONE)
    assert p.looks() == (None, [])
    assert p.slept == pytest.approx(0.08)


def test_the_kernel_sets_the_flag_on_a_real_ended_process_and_not_on_a_real_live_one(zombie):
    """The ninth field is read, and this kernel means by it what the gate does."""
    assert g._in_its_end(Path(f"/proc/{zombie}"))
    fields = Path(f"/proc/{zombie}/stat").read_text().rpartition(")")[2].split()
    assert int(fields[6]) & g._PF_EXITING  # not by its state alone
    assert not g._in_its_end(Path("/proc/self"))
