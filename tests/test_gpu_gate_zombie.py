"""A process that exits during the gate's scan must not refuse the gate (seen live twice).

An exiting task drops its mm before it becomes a zombie: from then on its cmdline reads empty and its
/proc/<pid>/fd reads EACCES even for its own user. The gate's pre-check (empty cmdline + State: Z) misses a
task that turns zombie between that check and the fd read; the state is re-read after the EACCES. A live
process whose fds are unreadable must still refuse. CPU only; no torch, no device.
"""

from __future__ import annotations

import os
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
    assert len(sleeps) == g._EXIT_POLLS - 1  # it waited briefly for an exit before refusing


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
