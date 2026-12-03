"""pytest hides the GPU by default (tests/conftest.py, 2026-12-03).

Three times an agent's pytest, started without ``CUDA_VISIBLE_DEVICES=``, reached
the real device beside a running GPU job; on 2026-12-02 one stopped the RL proof
for nine hours. The safe behaviour is now the default, as the thread cap is.

⚑ No test here may touch the GPU, whatever the venv: a GPU experiment may be
running. The opt-in case therefore uses a mask that names no device, and asserts
on the environment only.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests import conftest

_REPO = Path(__file__).resolve().parents[1]
_PROBE = "CAE_GPU_PROBE_EXPECT"
# Non-empty, so "left alone" is observable, but names no device: torch's NVML-based
# count parses it to zero devices before loading NVML, so nothing opens /dev/dxg.
_NO_DEVICE_MASK = "not-a-device"


def test_child_probe() -> None:
    """Runs only inside the child sessions below; skips in a normal run."""
    expect = os.environ.get(_PROBE)
    if expect is None:
        pytest.skip("child probe: run by the tests below")
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == expect
    if expect == "":  # hidden: safe to ask torch (the NVML path returns 0 before loading NVML)
        assert not torch.cuda.is_available()
        assert torch.cuda.device_count() == 0


def _child_env(env_extra: dict[str, str | None]) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "CAE_TEST_GPU", _PROBE)}
    # This session already passed the CUDA-build refusal, possibly through
    # CAE_TEST_GPU=1, which is removed above to vary the GPU opt-in. Carry that
    # authorization separately, or every child exits 4 before its probe.
    if conftest.cuda_build_allowed(os.environ) is not None:
        env["CAE_TEST_ALLOW_CUDA_BUILD"] = "1"
    env.update({key: value for key, value in env_extra.items() if value is not None})
    return env


def test_a_child_keeps_this_sessions_cuda_build_authorization(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CAE_TEST_ALLOW_CUDA_BUILD", "CAE_TEST_GPU"):
        monkeypatch.delenv(name, raising=False)
    assert "CAE_TEST_ALLOW_CUDA_BUILD" not in _child_env({})
    monkeypatch.setenv("CAE_TEST_GPU", "1")
    env = _child_env({})
    assert "CAE_TEST_GPU" not in env
    assert env["CAE_TEST_ALLOW_CUDA_BUILD"] == "1"
    assert conftest.cuda_build_refusal(env, "12.8", gpu_host=True) is None


def _child(env_extra: dict[str, str | None], *args: str) -> subprocess.CompletedProcess[str]:
    env = _child_env(env_extra)
    # gpu-guard: allow: the child is pytest and its conftest's GPU mask is the subject; without the opt-in the child's conftest masks any value (the probe checks the env before any torch.cuda call), and the opt-in case passes a mask that names no device
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", "-p", "no:randomly", *args],
        cwd=_REPO, env=env, capture_output=True, text=True, timeout=900, check=False,
    )


@pytest.mark.parametrize(("mask", "opt_in", "expect", "said"), [
    (None, None, "", "GPU: hidden (default) — set CAE_TEST_GPU=1 to allow"),
    ("", None, "", "GPU: hidden (default) — set CAE_TEST_GPU=1 to allow"),
    ("0", None, "", "GPU: hidden (default; overrode CUDA_VISIBLE_DEVICES='0') — set CAE_TEST_GPU=1 to allow"),
    (_NO_DEVICE_MASK, "1", _NO_DEVICE_MASK,
     f"GPU: allowed (CAE_TEST_GPU=1; CUDA_VISIBLE_DEVICES {_NO_DEVICE_MASK!r}, left alone)"),
])
def test_a_session_hides_the_gpu_unless_opted_in_and_says_so_first(
    mask: str | None, opt_in: str | None, expect: str, said: str,
) -> None:
    env: dict[str, str | None] = {"CUDA_VISIBLE_DEVICES": mask, "CAE_TEST_GPU": opt_in, _PROBE: expect}
    out = _child(env, "tests/test_pytest_hides_gpu.py", "-k", "child_probe")
    assert out.returncode == 0, out.stdout + out.stderr
    lines = [line for line in out.stdout.splitlines() if line.strip()]
    assert lines[0].startswith("torch build:"), out.stdout  # the session's first lines
    assert lines[1] == said, out.stdout
    cap = next(i for i, line in enumerate(lines) if line.startswith("torch threads:"))
    assert lines[cap + 1] == said, out.stdout  # and beside the thread-cap line at the end
    assert "PASSED tests/test_pytest_hides_gpu.py::test_child_probe" in out.stdout, out.stdout


def test_the_regime_line_names_every_case() -> None:
    assert conftest.gpu_regime_line(False, None) == "GPU: hidden (default) — set CAE_TEST_GPU=1 to allow"
    assert conftest.gpu_regime_line(False, "") == "GPU: hidden (default) — set CAE_TEST_GPU=1 to allow"
    assert "overrode CUDA_VISIBLE_DEVICES='1'" in conftest.gpu_regime_line(False, "1")
    assert conftest.gpu_regime_line(True, "0") == "GPU: allowed (CAE_TEST_GPU=1; CUDA_VISIBLE_DEVICES '0', left alone)"
    # (an opted-in child with NO mask could reach a real device on a CUDA venv: unit-tested only)
    assert conftest.gpu_regime_line(True, None) == "GPU: allowed (CAE_TEST_GPU=1; CUDA_VISIBLE_DEVICES unset, left alone)"


def test_this_session_is_hidden_unless_opted_in() -> None:
    if os.environ.get("CAE_TEST_GPU", "").strip().lower() in {"1", "true", "yes"}:
        pytest.skip("this session opted in")
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""


@pytest.mark.skipif(torch.version.cuda is not None,
                    reason="a CUDA torch build opens /dev/dxg at the first backward() even with the GPU hidden "
                           "(WSL2, conftest note 2026-11-22); running this would itself touch the device")
def test_the_incident_test_file_never_opens_the_gpu_device() -> None:
    """The real trap: `tests/test_aurora_adamw_foreach.py` was in the run that stopped the
    RL proof (2026-12-02). Under the default, with the mask unset by the caller, its
    session ends without the GPU device among its fds."""
    out = _child({"CUDA_VISIBLE_DEVICES": None, "CAE_TEST_GPU": None}, "tests/test_aurora_adamw_foreach.py")
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    assert "GPU: hidden (default)" in out.stdout
    assert ("GPU device: /dev/dxg not opened by this process" in out.stdout
            or "GPU device: no /dev/dxg on this host" in out.stdout), out.stdout[-2000:]


@pytest.mark.parametrize(("env", "cuda", "gpu_host", "refused"), [
    ({}, "12.8", True, True),                                    # the trap: the shared CUDA venv on WSL2
    ({"CAE_TEST_ALLOW_CUDA_BUILD": "0"}, "12.8", True, True),
    ({"CAE_TEST_ALLOW_CUDA_BUILD": ""}, "12.8", True, True),
    ({}, None, True, False),                                     # the CPU build: what CI and the lint venv run
    ({"CAE_TEST_ALLOW_CUDA_BUILD": "1"}, "12.8", True, False),   # the override
    ({"CAE_TEST_GPU": "1"}, "12.8", True, False),                # the GPU opt-in implies it
    ({}, "12.8", False, False),                                  # no /dev/dxg: not a WSL2 GPU host (CI)
])
def test_a_cuda_build_on_a_wsl2_gpu_host_is_refused_unless_overridden(
    env: dict[str, str], cuda: str | None, gpu_host: bool, refused: bool,
) -> None:
    why = conftest.cuda_build_refusal(env, cuda, gpu_host)
    assert (why is not None) == refused, why
    if why is not None:
        assert "CPU backward() opens the GPU device" in why
        assert "lint-ci-pin/bin/python -m pytest" in why
        assert "only when no GPU job is running: CAE_TEST_ALLOW_CUDA_BUILD=1" in why
    else:
        assert conftest.torch_build_line(env, cuda, gpu_host).startswith("torch build:")


class _Config:
    def __init__(self, worker: bool) -> None:
        if worker:
            self.workerinput = {"workerid": "gw0"}


class _Session:
    def __init__(self, worker: bool) -> None:
        self.config = _Config(worker)


def test_session_start_refuses_a_faked_cuda_build_on_a_faked_gpu_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both probes faked: the real GPU is never touched."""
    monkeypatch.setattr(conftest, "torch_cuda_build", lambda: "12.8")
    monkeypatch.setattr(conftest, "host_has_gpu_device", lambda device="/dev/dxg": True)
    for name in ("CAE_TEST_ALLOW_CUDA_BUILD", "CAE_TEST_GPU"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(pytest.exit.Exception) as refused:
        conftest.pytest_sessionstart(_Session(worker=False))  # pyright: ignore[reportArgumentType]
    assert refused.value.returncode == pytest.ExitCode.USAGE_ERROR
    assert "CUDA build (CUDA 12.8)" in str(refused.value)
    conftest.pytest_sessionstart(_Session(worker=True))  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("cuda", ["12.8", None])
def test_the_build_probe_reads_torch_version_cuda(monkeypatch: pytest.MonkeyPatch, cuda: str | None) -> None:
    """A probe that always said None would turn the refusal off with the suite green
    and print "CPU — safe" under the CUDA venv."""
    monkeypatch.setattr(torch.version, "cuda", cuda)
    assert conftest.torch_cuda_build() == cuda


@pytest.mark.parametrize("exists", [True, False])
def test_the_device_probe_reads_the_given_path(tmp_path: Path, exists: bool) -> None:
    """Not the real /dev/dxg: a stand-in path that does or does not exist."""
    device = tmp_path / "dxg"
    if exists:
        device.touch()
    assert conftest.host_has_gpu_device(str(device)) is exists
