"""The suite's OpenMP wait policy takes effect: idle intra-op workers sleep.

`tests/conftest.py` exports ``OMP_WAIT_POLICY=PASSIVE`` before anything imports
torch. libgomp (the runtime torch's CPU wheel bundles) reads it once, when the
library loads, so a value set afterwards is silently ignored in this process.
These tests check that it was set in time, that children (inherited or scratch
env) read it, and that it changes what an idle worker does.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests import conftest
from tests._child_env import gpu_free_env

# The caller's own OMP_WAIT_POLICY or GOMP_SPINCOUNT decides how workers wait.
_CALLER_POLICY = bool(conftest._OMP_WAIT_FROM_CALLER)


def test_conftest_set_the_policy_before_openmp_loaded() -> None:
    """A late setting is a no-op here: libgomp parses its environment at load."""
    assert conftest._OMP_WAIT_LATE == [], (
        f"{conftest._OMP_WAIT_LATE} was loaded before conftest set OMP_WAIT_POLICY; "
        "this process keeps libgomp's default spin-wait")
    if "OMP_WAIT_POLICY" not in conftest._OMP_WAIT_FROM_CALLER:
        assert os.environ.get("OMP_WAIT_POLICY") == "PASSIVE"
    assert "OMP_WAIT_POLICY=" in conftest.openmp_wait_regime_line()
    assert "LATE" not in conftest.openmp_wait_regime_line()


def test_openmp_runtimes_are_found_whatever_their_suffix() -> None:
    maps = [
        "7f00-7f01 r-xp 00000000 08:01 1 /venv/torch/lib/libgomp.so.1",
        "7f02-7f03 r-xp 00000000 08:01 2 /usr/lib/x86_64-linux-gnu/libgomp.so.1.0.0",
        "7f04-7f05 r-xp 00000000 08:01 3 /wheel.libs/libgomp-a34b3233.so.1",
        "7f06-7f07 r-xp 00000000 08:01 4 /opt/intel/lib/libiomp5.so",
        "7f08-7f09 r-xp 00000000 08:01 5 /usr/lib/libgompish.txt",
        "7f0a-7f0b r-xp 00000000 08:01 6 /usr/lib/libc.so.6",
        "7f0c-7f0d rw-p 00000000 00:00 0 ",
    ]
    assert conftest.openmp_runtimes_in(maps) == [
        "libgomp-a34b3233.so.1", "libgomp.so.1", "libgomp.so.1.0.0", "libiomp5.so"]


def test_the_suites_own_policy_is_not_taken_for_a_callers() -> None:
    """An xdist worker or a nested pytest inherits the outer conftest's value."""
    own = {"OMP_WAIT_POLICY": "PASSIVE", conftest._OMP_WAIT_SENTINEL: "PASSIVE"}
    assert conftest.caller_omp_wait_settings(own) == []
    assert conftest.caller_omp_wait_settings({**own, "OMP_WAIT_POLICY": "ACTIVE"}) == ["OMP_WAIT_POLICY"]
    if not _CALLER_POLICY:
        assert os.environ.get(conftest._OMP_WAIT_SENTINEL) == "PASSIVE"


@pytest.mark.skipif(_CALLER_POLICY, reason="the caller exported its own OMP_WAIT_POLICY/GOMP_SPINCOUNT")
def test_a_nested_session_still_runs_the_proof(tmp_path: Path) -> None:
    """A pytest started from this session inherits PASSIVE from this conftest; it
    must still run the proof tests, not skip them as "the caller's setting"."""
    target = f"{Path(__file__).resolve()}::test_an_inheriting_torch_child_runs_libgomp_without_spinning"
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-rs",  # -q comes from addopts
         "--basetemp", str(tmp_path / "nested"), target],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=300, check=False,
    )
    tail = out.stdout[-2000:]
    assert out.returncode == 0, tail
    assert "1 passed" in out.stdout, tail
    assert "SKIPPED" not in out.stdout, tail


def test_a_callers_spincount_counts_as_the_callers_choice() -> None:
    assert conftest.caller_omp_wait_settings({}) == []
    assert conftest.caller_omp_wait_settings({"OMP_WAIT_POLICY": " "}) == []
    assert conftest.caller_omp_wait_settings({"GOMP_SPINCOUNT": "300000"}) == ["GOMP_SPINCOUNT"]
    assert conftest.caller_omp_wait_settings(
        {"OMP_WAIT_POLICY": "ACTIVE", "GOMP_SPINCOUNT": "0"}) == ["OMP_WAIT_POLICY", "GOMP_SPINCOUNT"]


_SHOW_ENV = "import os; os.environ['OMP_DISPLAY_ENV'] = 'VERBOSE'; import torch"


def _spincount_line(stderr: str) -> str:
    """GOMP_SPINCOUNT as libgomp itself parsed it at load (OMP_DISPLAY_ENV)."""
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip().startswith("GOMP_SPINCOUNT")]
    assert lines, f"libgomp printed no GOMP_SPINCOUNT; stderr:\n{stderr[-2000:]}"
    return lines[0]


@pytest.mark.skipif(_CALLER_POLICY, reason="the caller exported its own OMP_WAIT_POLICY/GOMP_SPINCOUNT")
def test_an_inheriting_torch_child_runs_libgomp_without_spinning() -> None:
    """libgomp's default (variable unset) is GOMP_SPINCOUNT 300000; PASSIVE is 0."""
    out = subprocess.run([sys.executable, "-c", _SHOW_ENV],
                         capture_output=True, text=True, timeout=120, check=True)
    assert _spincount_line(out.stderr) == "GOMP_SPINCOUNT = '0'"


@pytest.mark.skipif(_CALLER_POLICY, reason="the caller exported its own OMP_WAIT_POLICY/GOMP_SPINCOUNT")
def test_a_scratch_env_torch_child_runs_libgomp_without_spinning() -> None:
    """A child given an env built from scratch gets the policy from `gpu_free_env`."""
    out = subprocess.run([sys.executable, "-c", _SHOW_ENV],
                         env=gpu_free_env({"PATH": os.environ.get("PATH", "/usr/bin:/bin")}),
                         capture_output=True, text=True, timeout=120, check=True)
    assert _spincount_line(out.stderr) == "GOMP_SPINCOUNT = '0'"


_PROBE = r"""
import os, time
import torch
torch.set_num_threads(2)
x = torch.randn(64, 4096)
tick = os.sysconf("SC_CLK_TCK")
def workers_cpu():
    t = 0
    for tid in os.listdir("/proc/self/task"):
        if int(tid) != os.getpid():
            with open(f"/proc/self/task/{tid}/stat") as fh:
                f = fh.read().rsplit(")", 1)[1].split()
            t += int(f[11]) + int(f[12])
    return t / tick
for _ in range(20):
    torch.relu(x).sum()
c0, t0 = workers_cpu(), time.monotonic()
for _ in range(100):
    torch.relu(x).sum()
    time.sleep(0.005)
print(workers_cpu() - c0, time.monotonic() - t0)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
@pytest.mark.skipif(_CALLER_POLICY, reason="the caller exported its own OMP_WAIT_POLICY/GOMP_SPINCOUNT")
def test_an_idle_intra_op_worker_sleeps_between_forwards() -> None:
    """The behaviour the policy is for, in a child of the suite's environment.

    A 2-thread pool runs a tiny forward, then waits 5 ms, 100 times. With
    libgomp's default the partner thread spins through every gap: measured 1.04
    worker CPU-s per 1.05 s of wall clock idle (and the spinner competes for the
    CPU its team needs under load, #1706). With PASSIVE it sleeps: 0.01 s. The
    bound is far from both; host load can only lower a spinner's share, so a
    loaded host can let a regression through but cannot fail a correct setup.
    """
    out = subprocess.run(
        [sys.executable, "-c", _PROBE],  # inherits the suite's environment
        capture_output=True, text=True, timeout=120, check=True,
    )
    cpu, wall = (float(v) for v in out.stdout.split())
    assert cpu < 0.25 * wall, f"idle OpenMP workers used {cpu:.2f} CPU-s in {wall:.2f} s: they spin"
