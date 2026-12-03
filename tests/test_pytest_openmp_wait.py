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

import pytest

from tests import conftest
from tests._child_env import gpu_free_env

_CALLER_POLICY = conftest._OMP_WAIT_FROM_CALLER


def test_conftest_set_the_policy_before_openmp_loaded() -> None:
    """A late setting is a no-op here: libgomp parses its environment at load."""
    assert conftest._OMP_WAIT_LATE == [], (
        f"{conftest._OMP_WAIT_LATE} was loaded before conftest set OMP_WAIT_POLICY; "
        "this process keeps libgomp's default spin-wait")
    if not _CALLER_POLICY:
        assert os.environ.get("OMP_WAIT_POLICY") == "PASSIVE"
    assert "OMP_WAIT_POLICY=" in conftest.openmp_wait_regime_line()
    assert "LATE" not in conftest.openmp_wait_regime_line()


_SHOW_ENV = "import os; os.environ['OMP_DISPLAY_ENV'] = 'VERBOSE'; import torch"


def _spincount_line(stderr: str) -> str:
    """GOMP_SPINCOUNT as libgomp itself parsed it at load (OMP_DISPLAY_ENV)."""
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip().startswith("GOMP_SPINCOUNT")]
    assert lines, f"libgomp printed no GOMP_SPINCOUNT; stderr:\n{stderr[-2000:]}"
    return lines[0]


@pytest.mark.skipif(_CALLER_POLICY, reason="the caller exported its own OMP_WAIT_POLICY")
def test_an_inheriting_torch_child_runs_libgomp_without_spinning() -> None:
    """libgomp's default (variable unset) is GOMP_SPINCOUNT 300000; PASSIVE is 0."""
    out = subprocess.run([sys.executable, "-c", _SHOW_ENV],
                         capture_output=True, text=True, timeout=120, check=True)
    assert _spincount_line(out.stderr) == "GOMP_SPINCOUNT = '0'"


@pytest.mark.skipif(_CALLER_POLICY, reason="the caller exported its own OMP_WAIT_POLICY")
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
@pytest.mark.skipif(_CALLER_POLICY, reason="the caller exported its own OMP_WAIT_POLICY")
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
