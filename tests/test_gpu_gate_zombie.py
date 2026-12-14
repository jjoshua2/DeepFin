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
import subprocess
import sys
import time
from pathlib import Path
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
