"""Session-wide pytest configuration.

⚑⚑ THE SUITE SHARES A BOX WITH LIVE TRAINING, AND BY DEFAULT IT DOES NOT SHARE
POLITELY. torch's intra-op pool sizes itself to the machine, so a single
``python -m pytest`` on tiny unit-test tensors was measured at **848% CPU** on
2026-08-14 while a training arm was mid-iteration — 8.5 cores taken from
selfplay, on a box whose selfplay workers deliberately run at ``nice 15``. It
does not corrupt anything; it costs the live run wall clock, silently, and the
person who started the tests never sees the bill.

So the cap is applied HERE rather than left to whoever remembers the environment
variable. ``conftest.py`` is loaded by pytest on every invocation — bare,
``-k``-filtered, from an agent, from a script, from an IDE — which is the only
placement that does not depend on memory.

To lift it, when training is paused or on a machine with nothing else running::

    CAE_TEST_THREADS=auto python -m pytest        # torch decides (pre-2026-08-14)
    CAE_TEST_THREADS=8    python -m pytest        # an explicit number

The regime is printed on EVERY run, so a capped session is never mistaken for a
slow one. ⚑ See ``pytest_terminal_summary`` below for why it is emitted there
and not from ``pytest_report_header``.

⚑⚑ PYTEST HIDES THE GPU BY DEFAULT (2026-12-03). Three times an agent's pytest,
started without ``CUDA_VISIBLE_DEVICES=``, reached the real device while a GPU
job was running; on 2026-12-02 one stopped the RL proof for nine hours. So the
very first thing this file does is set ``CUDA_VISIBLE_DEVICES=""`` unless the
operator opted in with ``CAE_TEST_GPU=1``, overriding a non-empty value and
saying so. The regime is printed on the session's first lines and again at the
end, with whether this process opened ``/dev/dxg`` (see ``gpu_regime_line``).

The other resident here is the ``pytest_runtest_protocol`` hookwrapper at the
bottom of the file — a guard against a different kind of shared state, the
process-global repetition-fix encoder flag. Same placement argument: a conftest
is the only site that does not depend on the next test author remembering.
"""
from __future__ import annotations

import atexit
import contextlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import types
import weakref
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

# ⚑⚑ FIRST, before torch can initialise CUDA anywhere: hide the GPU unless opted
# in. CUDA reads the mask when it initialises (lazily, on first use), not at
# `import torch`, so this is in time even if a plugin imported torch already;
# children inherit it. Values other than the opt-in never reach the device.
_GPU_ENV = "CAE_TEST_GPU"
_GPU_OPTED_IN = os.environ.get(_GPU_ENV, "").strip().lower() in {"1", "true", "yes"}
_CUDA_MASK_BEFORE = os.environ.get("CUDA_VISIBLE_DEVICES")
if not _GPU_OPTED_IN:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

# ⚑⚑ SECOND: no test may signal pid 0/1, a negative pid or this runner's group (tests/kill_guard.py).
from tests.kill_guard import install as _install_kill_guard  # noqa: E402

_install_kill_guard()


def openmp_runtimes_in(maps_lines: Iterable[str]) -> list[str]:
    """Basenames of the OpenMP runtimes in ``/proc/<pid>/maps`` lines: any
    ``libgomp``/``libiomp``/``libomp`` shared object, whatever its version suffix
    (``libgomp.so.1``, ``libgomp.so.1.0.0``) or wheel hash (``libgomp-a34b3233.so.1``)."""
    names = set()
    for line in maps_lines:
        fields = line.split()
        if len(fields) < 6 or not fields[-1].startswith("/"):
            continue
        base = os.path.basename(fields[-1])
        if base.startswith(("libgomp", "libiomp", "libomp")) and ".so" in base:
            names.add(base)
    return sorted(names)


def openmp_runtimes_loaded() -> list[str]:
    """The OpenMP runtimes mapped into this process (Linux; [] elsewhere)."""
    try:
        with open("/proc/self/maps", encoding="utf-8") as fh:
            return openmp_runtimes_in(fh)
    except OSError:
        return []


# Exported next to the policy when THIS file set it, so an xdist worker or a nested
# pytest that inherits the suite's own value does not take it for an operator's.
_OMP_WAIT_SENTINEL = "CAE_TEST_OMP_WAIT_SET_BY_CONFTEST"


def caller_omp_wait_settings(env: Mapping[str, str]) -> list[str]:
    """The libgomp wait settings the caller exported (non-empty). A caller's
    ``GOMP_SPINCOUNT`` overrides the policy inside libgomp, so either one means
    the caller, not this file, decides how idle workers wait. An
    ``OMP_WAIT_POLICY`` equal to the sentinel's value was set by an outer pytest
    session's conftest (an xdist controller, a test that runs pytest), not by a
    caller."""
    policy = (env.get("OMP_WAIT_POLICY") or "").strip()
    out = ["OMP_WAIT_POLICY"] if policy and policy != env.get(_OMP_WAIT_SENTINEL) else []
    if (env.get("GOMP_SPINCOUNT") or "").strip():
        out.append("GOMP_SPINCOUNT")
    return out


# ⚑⚑ OPENMP WORKERS SLEEP, NOT SPIN, IN THE SUITE (2026-12-03). torch's CPU wheel
# (here and in CI) runs its intra-op pool on the bundled GNU OpenMP runtime
# (`torch/lib/libgomp.so.1`; no libiomp5, so `KMP_BLOCKTIME` does not apply).
# libgomp's default wait policy spins a worker at the barrier for a while after
# every parallel region: a test model that runs a forward, then waits a few ms
# (a stub's sleep, a lock, the next batch), keeps its partner thread on a full
# core the whole time -- measured 1.04 CPU-s per 1.05 s at 5 ms gaps, against
# 0.01 s with PASSIVE. On an oversubscribed host the spinner also takes the CPU
# its own team needs: at +16 busy loops the degrade tests failed 9/13/7 of 112
# with the default and 1 of 112 with PASSIVE (#1706). And a spinning idle
# worker is exactly how a pytest run steals cores from a live training run.
# libgomp reads the variable ONCE, when the library loads, so this must run
# before anything imports torch; `_OMP_WAIT_LATE` records whether it did.
# A caller's non-empty value wins (and a caller's GOMP_SPINCOUNT overrides the
# policy inside libgomp); an empty one is replaced, since libgomp rejects it as
# invalid. Children inherit it; a scratch env gets it from
# `tests._child_env.gpu_free_env`. Proof: `tests/test_pytest_openmp_wait.py`.
_OMP_WAIT_ENV = "OMP_WAIT_POLICY"
_OMP_WAIT_FROM_CALLER = caller_omp_wait_settings(os.environ)
_OMP_WAIT_LATE = openmp_runtimes_loaded()
if _OMP_WAIT_ENV not in _OMP_WAIT_FROM_CALLER:
    os.environ[_OMP_WAIT_ENV] = os.environ[_OMP_WAIT_SENTINEL] = "PASSIVE"

import pytest  # noqa: E402 - after the GPU mask, on purpose

from tests.serial_phase import runs_in_serial_phase  # noqa: E402

# ⚑⚑ COMPILED TESTS GET A PRIVATE CACHE AND THE SYSTEM C++ COMPILER (2026-12-03).
# A bare `python -m pytest` used to compile wherever the engine's defaults point:
# `~/.cache/deepfin/worker_cache`, the PRODUCTION UCI engine's default cache, which
# held 155 test-built kernels. It also compiled with the first `g++` on PATH. On
# this host that is GCC 15.3 (`~/.local/bin`), whose kernels need GLIBCXX_3.4.32,
# while the process loads the system libstdc++ (6.0.30, newest GLIBCXX_3.4.30).
# Every compiled-engine test then died in warm-up ("evaluator warmup failed at
# batch=1"). `scripts/validate.py` (CI) already does both
# (`configure_compile_environment`); this applies the same rule to every pytest
# session: a per-session temporary cache and CXX=/usr/bin/c++. A caller's
# non-empty value wins for each variable, so a run under validate.py keeps its own.
# ⚑ Not imported from scripts/validate.py: whatever this file imports becomes a
# dependency of EVERY test in the change-scoping impact map (scripts/test_impact.py),
# so a docs-only change would run the whole suite. `tests/test_pytest_compile_env.py`
# pins this copy to validate's.
_COMPILE_ENV_KEYS = ("DEEPFIN_COMPILE_CACHE", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CXX")
# Exported with the cache root when THIS file chose the cache, so an xdist worker
# or a nested pytest that inherits the suite's own values keeps that private cache
# and does not take the values for a caller's (the proof tests then run there too).
# A sentinel that leaks into an operator's shell (e.g. copied from a child's env)
# only makes a later bare session reuse that root instead of a fresh one: harmless.
_COMPILE_SENTINEL = "CAE_TEST_COMPILE_CACHE_SET_BY_CONFTEST"


def session_compile_environment(cache_root: Path) -> dict[str, str]:
    """The compile variables a test session uses for ``cache_root`` (validate.py's rule)."""
    env = {
        "DEEPFIN_COMPILE_CACHE": str(cache_root),
        "TORCHINDUCTOR_CACHE_DIR": str(cache_root / "compile_cache" / "torchinductor"),
        "TRITON_CACHE_DIR": str(cache_root / "compile_cache" / "triton"),
    }
    if sys.platform.startswith("linux") and os.access("/usr/bin/c++", os.X_OK):
        env["CXX"] = "/usr/bin/c++"
    return env


def caller_compile_settings(env: Mapping[str, str]) -> frozenset[str]:
    """The compile variables a CALLER set: non-empty, and not the values an outer
    pytest session's conftest set for its private cache (named by the sentinel)."""
    own_root = (env.get(_COMPILE_SENTINEL) or "").strip()
    own = session_compile_environment(Path(own_root)) if own_root else {}
    return frozenset(k for k in _COMPILE_ENV_KEYS
                     if (env.get(k) or "").strip() and env.get(k) != own.get(k))


_COMPILE_ENV_FROM_CALLER = caller_compile_settings(os.environ)
_COMPILE_CACHE_TMP: tempfile.TemporaryDirectory[str] | None
if "DEEPFIN_COMPILE_CACHE" in _COMPILE_ENV_FROM_CALLER:
    _COMPILE_CACHE_TMP = None
    _COMPILE_CACHE_ROOT = os.environ["DEEPFIN_COMPILE_CACHE"]
elif (os.environ.get(_COMPILE_SENTINEL) or "").strip():
    _COMPILE_CACHE_TMP = None  # an outer session's private cache: share it, do not make another
    _COMPILE_CACHE_ROOT = os.environ[_COMPILE_SENTINEL]
else:
    _COMPILE_CACHE_TMP = tempfile.TemporaryDirectory(prefix="deepfin-pytest-compile-")
    _COMPILE_CACHE_ROOT = _COMPILE_CACHE_TMP.name
_compile_env = session_compile_environment(Path(_COMPILE_CACHE_ROOT))
for _key in _COMPILE_ENV_KEYS:
    if _key in _compile_env and _key not in _COMPILE_ENV_FROM_CALLER:
        os.environ[_key] = _compile_env[_key]
if "DEEPFIN_COMPILE_CACHE" not in _COMPILE_ENV_FROM_CALLER:
    os.environ[_COMPILE_SENTINEL] = _COMPILE_CACHE_ROOT

if TYPE_CHECKING:
    # Type-only: the runtime lookup goes through `sys.modules` so that this
    # conftest never drags numpy and zarr into a run that has nothing to do
    # with replay. See `_reap_replay_prefetch_threads`.
    from chess_anti_engine.replay.disk_buffer import DiskReplayBuffer

_ENV = "CAE_TEST_THREADS"
_DEFAULT_THREADS = 2
# Values that mean "do not cap". `auto` is the documented spelling; the rest are
# what people actually type when they mean it.
#
# ⚑ "false"/"no"/"n" are here for a YAML reason, not a typing one: this variable
# is set in `.github/workflows/ci.yml`, and YAML 1.1 parses a bare `off` as the
# BOOLEAN False, which reaches the process as the string "false". Documenting
# `off` while rejecting "false" would cap CI silently. The same trap is recorded
# in this repo's memory as `yaml_off_parses_as_boolean_false`.
#
# ⚑ The EMPTY string is deliberately NOT here. It is the one spelling nobody types
# on purpose: YAML `CAE_TEST_THREADS:` with no value, or `~`/`null`, arrives as ""
# — and an author who writes that means "leave it at the default", not "give this
# run every core on the box". Unset (`None`) and set-but-empty are distinguished
# below, so "" takes the announced fail-closed path like any other garbage.
_UNCAPPED = frozenset({"auto", "off", "none", "no", "n", "false", "0"})


def classify_thread_cap(raw: str | None) -> tuple[int | None, bool]:
    """Resolve ``raw`` to ``(cap, fell_back_from_garbage)``.

    The second element exists so the regime line can SAY that it ignored what you
    typed. A silent fallback and a deliberate cap are indistinguishable at the
    prompt otherwise, which is how ``CAE_TEST_THREADS=atuo`` caps forever.
    """
    if raw is None:
        return _DEFAULT_THREADS, False
    cleaned = raw.strip().lower()
    if cleaned in _UNCAPPED:
        return None, False
    try:
        return max(1, int(cleaned)), False
    except ValueError:
        # An unparseable value must not silently fall back to "no cap" — that is
        # the failure mode this whole file exists to prevent. Failing CLOSED is
        # deliberate: failing open steals ~8.5 cores from a live run and bills
        # someone else, failing closed only makes your own tests slow.
        return _DEFAULT_THREADS, True


def resolve_thread_cap() -> int | None:
    """The configured cap, or None when the caller asked for no cap.

    Exposed rather than inlined so ``tests/test_pytest_thread_cap.py`` can assert
    the REALIZED thread count against the same rule that set it. A cap nothing
    checks is exactly the kind of knob this codebase accepts and then ignores.
    """
    cap, _ = classify_thread_cap(os.environ.get(_ENV))
    return cap


# ⚑⚑ `CUDA_VISIBLE_DEVICES=` (empty) does NOT keep a process off the GPU on
# WSL2. `torch.cuda.is_available()` defaults to `cudaGetDeviceCount`, which runs
# `cuInit`, and on WSL2 the driver opens the adapter (/dev/dxg) BEFORE it
# applies the visibility mask -- and holds that fd for the life of the process.
# Measured 2026-11-22 with torch 2.10.0+cu128 and 2.11.0+cu128: with the
# variable empty, `is_available()` returns False and the process holds
# /dev/dxg; `device_count()` (the NVML path, which returns 0 for an empty mask
# before it even loads NVML) opens nothing. The suite reached the real device
# eight times from `tests/test_uci_selfcheck.py` alone (a real `check_torch`,
# and engine children started with `--device auto`). A test must never
# initialise the real GPU: on this box that has crashed training before.
#
# `PYTORCH_NVML_BASED_CUDA_CHECK=1` routes `is_available()` through that NVML
# path. torch reads it on EVERY `is_available()` call (`os.getenv` in
# `torch.cuda._nvml_based_avail`), not at import, so a plugin that imported
# torch before this line does not make it late. Children inherit it, like the
# thread caps below; a child started with an `env` built from scratch does not.
# Caveat: if NVML discovery/initialisation fails, torch falls back to
# `cudaGetDeviceCount` (and so to `cuInit`). With a GPU visible (the variable
# unset), NVML counts it and `is_available()` is still True. `setdefault`: an
# explicitly exported value (e.g. `0`) still wins.
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
# ⚑ What this does NOT cover (accepted, 2026-11-22): on WSL2 the first CPU
# `backward()` makes the C++ autograd engine count CUDA devices
# (`cudaGetDeviceCount` -> `cuInit`), which opens /dev/dxg for the process
# lifetime even with `CUDA_VISIBLE_DEVICES=` empty and the NVML switch on;
# tests that run a backward pass therefore still touch the adapter; nothing is
# allocated (no visible device, no context). Reproduction:
#     x = torch.ones(3, requires_grad=True)
#     (x * 2).sum()            # no /dev/dxg fd yet
#     (x * 2).sum().backward() # /dev/dxg fd now held

_RAW = os.environ.get(_ENV)
_CAP, _CAP_IS_FALLBACK = classify_thread_cap(_RAW)

if _CAP is not None:
    # Set the OpenMP/BLAS variables FIRST: several of them are read once, at
    # library load, so setting them after `import torch` is a no-op. `setdefault`
    # keeps an explicitly-exported value winning over ours.
    #
    # ⚑ This half is NOT redundant with the torch calls below, and a measurement
    # says so: deleting it leaves this process capped (torch's own API carries
    # the CPU bill) but un-caps every CHILD process, because subprocesses inherit
    # these variables and never load this file. The e2e tests boot real workers.
    for _var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(_var, str(_CAP))

    import torch

    # ⚑ And ALSO through torch's API, because the environment variables above are
    # already too late if any plugin imported torch before this file was loaded.
    # Belt and braces here is not decoration: which of the two takes effect
    # depends on plugin import order, which is not ours to control.
    torch.set_num_threads(_CAP)
    try:
        torch.set_num_interop_threads(_CAP)
    except RuntimeError:
        # Raises once the inter-op pool has been started. Intra-op is where the
        # 848% came from, and that call above always lands, so this is a genuine
        # no-op rather than a swallowed failure.
        pass


# ⚑⚑ A CUDA TORCH BUILD ON A WSL2 GPU HOST IS REFUSED (2026-12-03). Hiding the GPU
# is not enough there: the first CPU `backward()` makes the autograd engine count
# CUDA devices (`cudaGetDeviceCount` -> `cuInit`), and on WSL2 the driver opens
# /dev/dxg before it applies the mask and holds it for the process's life. A GPU
# job's guard treats any process holding /dev/dxg as holding the GPU: on
# 2026-12-02/03 two pytest runs from the shared CUDA venv stopped (and nearly
# stopped) a running GPU experiment. The CPU torch build loads no CUDA at all.
_ALLOW_CUDA_BUILD_ENV = "CAE_TEST_ALLOW_CUDA_BUILD"
_CPU_PYTEST = "~/chess-artifacts/venvs/lint-ci-pin/bin/python -m pytest"


def _enabled(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes"}


def torch_cuda_build() -> str | None:
    """The CUDA version torch was BUILT with, or None for a CPU build. Reads
    ``torch.version.cuda`` (a constant): CUDA is not initialised."""
    import torch

    return torch.version.cuda


def host_has_gpu_device(device: str = "/dev/dxg") -> bool:
    """WSL2's GPU device node exists (a stat; nothing is opened)."""
    return os.path.exists(device)


def cuda_build_allowed(env: Mapping[str, str]) -> str | None:
    """The override that allows a CUDA build here, or None."""
    for name in (_ALLOW_CUDA_BUILD_ENV, _GPU_ENV):  # CAE_TEST_GPU=1 implies the override
        if _enabled(env.get(name)):
            return name
    return None


def cuda_build_refusal(env: Mapping[str, str], cuda: str | None, gpu_host: bool) -> str | None:
    """Why this session must not start, or None."""
    if cuda is None or not gpu_host or cuda_build_allowed(env) is not None:
        return None
    return "\n".join([
        f"Refusing to run: this torch is a CUDA build (CUDA {cuda}) on a host with /dev/dxg (WSL2).",
        "Under a CUDA build the first CPU backward() opens the GPU device even with the GPU hidden, and a",
        "running GPU job's guard treats that as holding the GPU and stops the job (2026-12-02: 9 hours lost).",
        f"Safe recipe: the CPU build, what CI runs (torch 2.14.0+cpu): `{_CPU_PYTEST} ...`",
        f"Override only when no GPU job is running: {_ALLOW_CUDA_BUILD_ENV}=1 (or {_GPU_ENV}=1).",
    ])


def torch_build_line(env: Mapping[str, str], cuda: str | None, gpu_host: bool) -> str:
    if cuda is None:
        return "torch build: CPU — safe beside a GPU job"
    if not gpu_host:
        return f"torch build: CUDA {cuda}, no /dev/dxg on this host"
    return (f"torch build: CUDA {cuda} on a /dev/dxg host — ALLOWED by {cuda_build_allowed(env)}=1 "
            "(only when no GPU job is running)")


def gpu_regime_line(opted_in: bool = _GPU_OPTED_IN, before: str | None = _CUDA_MASK_BEFORE) -> str:
    """The GPU regime of this session, as decided at the top of this file."""
    if opted_in:
        shown = "unset" if before is None else repr(before)
        return f"GPU: allowed ({_GPU_ENV}=1; CUDA_VISIBLE_DEVICES {shown}, left alone)"
    if before:
        return (f"GPU: hidden (default; overrode CUDA_VISIBLE_DEVICES={before!r}) — "
                f"set {_GPU_ENV}=1 to allow")
    return f"GPU: hidden (default) — set {_GPU_ENV}=1 to allow"


def gpu_device_fds(device: str = "/dev/dxg") -> list[str] | None:
    """This process's fds that ARE the GPU device (by rdev, as the RL guard checks),
    or None when the host has no such device. Stats only: nothing is opened."""
    try:
        target = os.stat(device).st_rdev
    except OSError:
        return None
    held = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            st = os.stat(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if st.st_rdev == target and (st.st_mode & 0o170000) == 0o020000:  # a character device
            held.append(fd)
    return held


def gpu_device_line() -> str:
    held = gpu_device_fds()
    if held is None:
        return "GPU device: no /dev/dxg on this host"
    if not held:
        return "GPU device: /dev/dxg not opened by this process"
    return (f"GPU device: ⚑ /dev/dxg OPENED by this process (fd {', '.join(held)}). The RL guard treats that "
            "as holding the GPU. On WSL2 a CUDA torch build opens it at the first backward() even with "
            "the GPU hidden; run the suite with a CPU torch build (CI's) beside a GPU job")


def compile_env_line() -> str:
    """Where compiled tests put their kernels, and which C++ compiler builds them."""
    cache = os.environ.get("DEEPFIN_COMPILE_CACHE", "")
    where = (f"the caller's cache {cache}" if "DEEPFIN_COMPILE_CACHE" in _COMPILE_ENV_FROM_CALLER
             else "a private per-session cache")
    return f"compile: {where}; CXX={os.environ.get('CXX', 'PATH default')}"


def openmp_wait_regime_line() -> str:
    """The OpenMP wait policy this process runs with, and whether it took effect."""
    runtimes = ", ".join(openmp_runtimes_loaded()) or "no OpenMP runtime loaded yet"
    policy = os.environ.get(_OMP_WAIT_ENV, "")
    if _OMP_WAIT_LATE:
        return (f"OpenMP ({runtimes}): ⚑ {_OMP_WAIT_ENV}={policy} is LATE here -- "
                f"{', '.join(_OMP_WAIT_LATE)} was loaded before conftest (a plugin imported torch); "
                "children get it, this process does not")
    if _OMP_WAIT_FROM_CALLER:
        spin = os.environ.get("GOMP_SPINCOUNT", "")
        return (f"OpenMP ({runtimes}): {_OMP_WAIT_ENV}={policy}"
                f"{f', GOMP_SPINCOUNT={spin}' if spin else ''} "
                f"(caller set {', '.join(_OMP_WAIT_FROM_CALLER)}) -- the caller decides how idle workers wait")
    return (f"OpenMP ({runtimes}): {_OMP_WAIT_ENV}={policy} (set by conftest before the library loaded) -- "
            f"idle workers sleep instead of spinning; export {_OMP_WAIT_ENV} to override")


def thread_cap_regime_line() -> str:
    """One line describing the REALIZED regime, not the configured one."""
    import torch

    if _CAP is None:
        return f"torch threads: UNCAPPED ({torch.get_num_threads()}) — {_ENV} is set to no-cap"
    line = (
        f"torch threads: capped at {_CAP} (realized {torch.get_num_threads()}) "
        f"to leave CPU for live training — lift with {_ENV}=auto"
    )
    if _CAP_IS_FALLBACK:
        line += f" [⚑ {_ENV}={_RAW!r} is not a number — ignored, capped anyway]"
    return line


_REPO_ROOT = Path(__file__).resolve().parents[1]


# ⚑ STALE C EXTENSIONS: a test run against a .so built from OTHER sources tests
# the wrong code and says nothing (2026-12-01: a reviewer's worktrees held .so
# files copied from a worktree one C commit behind, and every test ran against
# them). The mtime gate cannot see it: a copy is NEWER than the sources. So the
# session starts by comparing each built extension with the build record setup.py
# wrote beside it (sha256 of the .so and of every source it was compiled from;
# chess_anti_engine/ext_build_record.py) — about 0.1 s — and refuses to run when
# any built extension is stale, was replaced after its build, or has no record
# (copied without one: unverifiable). A missing extension is not this check's
# business; its tests fail on import.
_EXT_FRESHNESS_OPT_OUT = "CAE_TEST_SKIP_EXT_FRESHNESS"


def _load_by_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None, path
    assert spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolves annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def _ext_freshness_skipped(env: Mapping[str, str]) -> str | None:
    """Why the check does not run, or None when it does. It runs in CI too: CI builds
    from source and writes build records, so a refusal there would be a real bug."""
    if env.get(_EXT_FRESHNESS_OPT_OUT, "") not in ("", "0"):
        return f"OFF — {_EXT_FRESHNESS_OPT_OUT}={env[_EXT_FRESHNESS_OPT_OUT]!r} (results may come from a stale or mutated build)"
    return None


def _freshness_rows(root: Path) -> list[tuple[str, str | None, str]]:
    """The launch gate's own content check (``record_rows``), for this tree."""
    if not (root / "scripts" / "check_c_extensions_fresh.py").is_file():
        return []  # not this repo's tree (a subprocess pytest in a tmp dir)
    tool = _load_by_path("_cae_conftest_ext_fresh", root / "scripts" / "check_c_extensions_fresh.py")
    return tool.record_rows(root)


def stale_extension_problems(root: Path, env: Mapping[str, str]) -> list[str]:
    """Built extensions under ``root`` that do not provably match its sources and flags."""
    if _ext_freshness_skipped(env) is not None:
        return []
    return [problem for _module, problem, _flavour in _freshness_rows(root) if problem]


def is_live_checkout(root: Path) -> bool:
    """The launch gate's own clause (``check_c_extensions_fresh.is_live_checkout``)."""
    tool_path = _REPO_ROOT / "scripts" / "check_c_extensions_fresh.py"
    return bool(_load_by_path("_cae_conftest_ext_fresh", tool_path).is_live_checkout(root))


def stale_extension_message(problems: Sequence[str], *, live: bool = False) -> str:
    if live:
        remedy = [
            "This is the pinned LIVE checkout: do NOT rebuild here (running runtimes pin these .so files "
            "by hash). Run the tests from a worktree under ~/projects/chess-worktrees/ instead.",
        ]
    else:
        remedy = [
            "Rebuild them here: `pip install --no-deps -e .` (or `python setup.py build_ext --inplace --force`; "
            "after .c/.h changes on the production host, `python3 scripts/build_production_extensions.py`).",
            "A .so copied from another worktree must be copied WITH its .build-record.json, which then proves "
            "whether it matches these sources.",
        ]
    return "\n".join([
        "C extensions under test do not match the sources in this tree:",
        *(f"  - {problem}" for problem in problems),
        *remedy,
        f"Deliberately testing a mutated or sanitizer build (a mutant harness, ASan): set {_EXT_FRESHNESS_OPT_OUT}=1.",
    ])


def extension_freshness_line(root: Path, env: Mapping[str, str]) -> str:
    """The session's freshness regime: in the header and beside the thread-cap line."""
    skipped = _ext_freshness_skipped(env)
    if skipped is not None:
        return f"C extension freshness check: {skipped}"
    rows = _freshness_rows(root)
    matching = sum(problem is None for _, problem, _ in rows)
    flavours = ", ".join(sorted({flavour for _, problem, flavour in rows if problem is None})) or "none"
    return (f"C extension freshness check: {matching} of {len(rows)} built extension(s) match their build "
            f"records (built: {flavours}); opt out with {_EXT_FRESHNESS_OPT_OUT}=1")


def change_scoped_deselection(items: list[pytest.Item]) -> list[pytest.Item]:
    """Items of the test files ``scripts/validate.py`` listed for deselection.

    The runner decides once (see ``validate.script_test_deselection``) and
    passes a file of repo-relative test paths in ``CAE_DESELECT_LIST``; xdist
    workers inherit it. Unset, missing or unreadable deselects nothing, so a
    direct or local run is unchanged.
    """
    listing = os.environ.get("CAE_DESELECT_LIST")
    if not listing:
        return []
    try:
        with open(listing, encoding="utf-8") as handle:
            deselected = {line.strip() for line in handle if line.strip()}
    except (OSError, ValueError):  # ValueError: undecodable bytes
        return []
    paths = {path: Path(path).resolve() for path in {item.path for item in items}}
    selected = {path for path, real in paths.items()
                if real.is_relative_to(_REPO_ROOT) and real.relative_to(_REPO_ROOT).as_posix() in deselected}
    return [item for item in items if item.path in selected]


_FILE_DURATIONS = _REPO_ROOT / "tests" / "ci_file_durations.json"
# The marker expression of each of validate.py's two phases (`split_serial_phase`), and whether it runs the serial files.
PHASE_EXPRESSIONS = {"(not slow) and not serial": False, "(not slow) and serial": True}


class _OtherPhaseFile(pytest.File):
    """A test file that belongs to validate.py's other phase whole. It is not imported: the phase's marker expression
    would deselect each of its tests. (Every xdist worker used to import every serial file for that.)"""

    def collect(self) -> Iterable[pytest.Item]:
        return ()


@pytest.hookimpl(wrapper=True)
def pytest_collect_file(
    file_path: Path, parent: pytest.Collector,
) -> Generator[None, list[pytest.Collector], list[pytest.Collector]]:
    collectors = yield
    runs_serial = PHASE_EXPRESSIONS.get(parent.config.option.markexpr)
    if runs_serial is None or not collectors or runs_in_serial_phase(file_path) is runs_serial:
        return collectors
    return [_OtherPhaseFile.from_parent(parent, path=file_path)]


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report() -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
    """Refuse a test marked ``serial`` by hand in a file of the parallel phase: that phase deselects it, and the serial
    phase does not import its file. (A collection error, because under xdist the text of an exception raised in
    ``pytest_collection_modifyitems`` is lost.)"""
    report = yield
    by_hand = [node.nodeid for node in report.result or () if isinstance(node, pytest.Item)
               and node.get_closest_marker("serial") and not runs_in_serial_phase(node.path)]
    if by_hand:
        report.outcome, report.result = "failed", []
        report.longrepr = (f"marked `serial` by hand in a file of the parallel phase, so neither phase would run: {by_hand}. "
                           "The marker is per file: add the file to SERIAL_TEST_FILES in tests/serial_phase.py.")
    return report


def longest_file_first(items: list[pytest.Item], durations: Path = _FILE_DURATIONS) -> list[pytest.Item]:
    """``items`` with the files in descending order of their recorded CI seconds, each file's own order kept.

    Under ``--dist loadfile`` a file stays on one worker, so a long file started late keeps the other workers idle
    until it ends. A file without a record goes first: it may be long."""
    try:
        seconds = [phase.items() for phase in json.loads(durations.read_text(encoding="utf-8")).values()]
        known = {name: float(value) for phase in seconds for name, value in phase}
    except (OSError, ValueError, AttributeError, TypeError):  # the order never decides what runs
        return items
    keys = {path: (-known.get(f"tests/{path.name}", float("inf")), str(path)) for path in {item.path for item in items}}
    return sorted(items, key=lambda item: keys[item.path])


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if hasattr(config, "workerinput"):  # an xdist worker; the controller hands out files in this order
        items[:] = longest_file_first(items)
    drop = change_scoped_deselection(items)
    if drop:
        dropped = set(map(id, drop))
        items[:] = [item for item in items if id(item) not in dropped]
        config.hook.pytest_deselected(items=drop)
    for item in items:
        if runs_in_serial_phase(item.path):
            item.add_marker(pytest.mark.serial)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Emit the regime line — one site, at the end, at every verbosity.

    ⚑ There is deliberately NO ``pytest_report_header`` companion. It was here and
    was removed: ``terminal_summary`` already fires at every verbosity, so the
    header only duplicated the line under ``-v`` while being dead under ``-q`` —
    and a mutation that made it return ``""`` was not detectable by any test,
    which is the signature of code carrying no weight.

    ⚑ MEASURED, not assumed. Two earlier emit sites each looked right and printed
    NOTHING: ``pytest_report_header`` alone is skipped entirely at ``-q``'s
    verbosity of -1, and this repo's ``pyproject.toml`` puts ``-q`` in
    ``addopts`` — so the documented default invocation was the broken case. And
    ``config.pluginmanager.get_plugin("terminalreporter")`` returns **None**
    inside a conftest's ``pytest_configure``, making a write through it a branch
    that cannot fire. The end of the run is also where the reader actually is
    when they wonder why the suite felt slow.
    """
    terminalreporter.write_line(thread_cap_regime_line())
    terminalreporter.write_line(gpu_regime_line())
    terminalreporter.write_line(gpu_device_line())
    terminalreporter.write_line(openmp_wait_regime_line())
    terminalreporter.write_line(compile_env_line())
    terminalreporter.write_line(extension_freshness_line(_REPO_ROOT, os.environ))


@pytest.fixture(scope="session")
def thread_cap() -> int | None:
    """The session's configured cap, for tests that need to reason about it."""
    return _CAP


PREFETCH_THREAD_NAME_PREFIX = "replay-prefetch-"

_REAPED_PREFETCH_BUFFERS = 0


def reaped_prefetch_buffer_count() -> int:
    """How many prefetch-thread-bearing buffers this session has reaped so far.

    Exposed for the same reason ``resolve_thread_cap`` is: so a test can assert
    against the REALIZED number rather than infer it. "No prefetch thread is
    alive" is the outcome that matters, but on its own it does not say WHO
    achieved it — and a fixture that has quietly stopped reaping looks identical
    to one that reaps, right up until the day something else stops cleaning up
    too. ``tests/test_replay_prefetch_thread_lifecycle.py`` pins this above zero
    on a run known to have built buffers, so the day the reaping moves elsewhere
    (say ``close()`` becomes reachable from ``__del__``) it is reported instead
    of silently inherited.
    """
    return _REAPED_PREFETCH_BUFFERS


@pytest.fixture(autouse=True)
def _no_gate_of_a_test_opens_the_gpu() -> Iterator[None]:
    """A pass of the launch gate opens the GPU device and keeps it (``gpu_gate.hold_gpu_device``). A test that gives the gate a made-up
    machine but not a made-up ``/dev`` would hold the real one until the session ends, and every launch on this machine would be refused."""
    from chess_anti_engine.utils import gpu_gate

    hold = gpu_gate.hold_gpu_device

    def only_a_made_up_one(path: str) -> None:
        assert not path.startswith("/dev/"), f"a test's gate was about to hold {path}: give its Seams a dev_root"
        hold(path)

    # By hand, not via ``monkeypatch``: requesting it here would undo a test's own patches (its clock, its signal handler) only after the
    # other fixtures of this file have been torn down with them.
    setattr(gpu_gate, "hold_gpu_device", only_a_made_up_one)
    try:
        yield
    finally:
        setattr(gpu_gate, "hold_gpu_device", hold)


@pytest.fixture(autouse=True)
def _reap_replay_prefetch_threads() -> Iterator[None]:
    """Close every ``DiskReplayBuffer`` whose prefetch thread this test started.

    ``DiskReplayBuffer`` starts a daemon prefetch thread the first time a sample
    triggers a shuffle refresh, and ``close()`` is what stops it. Tests that
    never call ``close()`` therefore hand the thread to the REST OF THE SESSION,
    and it keeps polling on a 0.1s tick forever. Measured on ``main``
    (2026-08-24): ``pytest tests/test_replay_disk_buffer.py`` alone finishes with
    **17** live ``replay-prefetch-*`` threads, and every later test in that
    process runs alongside all of them.

    ⚑⚑ THE LEAK IS NOT MERELY UNTIDY — IT WRITES INTO OTHER TESTS' STDOUT. The
    orphaned thread still holds the shard paths it was constructed with, and
    once pytest removes the owning ``tmp_path`` those paths are still TRACKED in
    ``_shard_paths``. ``_note_shard_load_failure`` classifies a tracked-but-
    unreadable shard as a REAL fault rather than the benign trim race, so each
    orphan prints ``[disk_buf] WARNING: shuffle refresh failed to load a TRACKED
    shard ...`` — into whichever unrelated test happens to be running. The
    throttle is per buffer (``_SHARD_LOAD_WARN_INTERVAL_S``, 60s), so N orphans
    give N lines a minute, not one.

    ⚑ ``__del__`` IS NOT THE SAFETY NET IT LOOKS LIKE, AND CANNOT BE. It calls
    ``close()``, but a running ``threading.Thread`` is an external GC root and
    the thread's ``target`` is the BOUND METHOD ``self._prefetch_loop`` — so a
    buffer with a live prefetch thread is strongly reachable from
    ``threading._active`` and is never collected. Measured directly: drop the
    last reference, ``gc.collect()`` three times, and the thread is still alive.
    The finaliser works only in the case that does not matter (no thread ever
    started), which is why the reaping has to be explicit here.

    Mechanism: wrap ``_ensure_prefetch_thread`` — the single site that creates
    the thread — so each buffer that actually starts one is recorded, then
    ``close()`` them at teardown. Recording at the CREATION site rather than at
    ``__init__`` keeps the reap set exact: buffers built with
    ``deterministic_refresh`` or ``refresh_interval <= 0`` never start a thread
    and are never touched.

    ⚑ A function-scoped autouse fixture is right HERE even though the
    ``pytest_runtest_protocol`` hookwrapper below argues the opposite for the
    encoder flag, and the difference is snapshot-vs-reap. That hook must observe
    state that EXISTS BEFORE any fixture runs, so a function-scoped fixture is
    too late. This one only reaps objects the test itself created during the
    call phase, so being set up last costs nothing — and being function-scoped
    is what makes it safe, since a module-scoped fixture's buffer would
    otherwise be closed out from under the module's second test. Checked when
    this was written: no fixture in this suite constructs a ``DiskReplayBuffer``
    at all, every construction is inside a test body.

    ⚑ ``sys.modules`` is consulted rather than importing ``disk_buffer`` here.
    This fixture is autouse for the WHOLE suite and a conftest import would pull
    numpy and zarr into every run that has nothing to do with replay. Test
    modules are imported during collection, which completes before the first
    test executes, so the module is already present whenever any collected test
    could build a buffer.
    """
    disk_buffer = sys.modules.get("chess_anti_engine.replay.disk_buffer")
    if disk_buffer is None:
        yield
        return

    cls = disk_buffer.DiskReplayBuffer
    # ⚑ WEAK references, and the choice is load-bearing rather than tidy. A
    # strong list here would make the FIXTURE the thing keeping every buffer
    # alive, which silently invalidates any test that reasons about the
    # buffer's own reachability — `test_prefetch_thread_keeps_its_buffer_alive_
    # so_del_cannot_close_it` would pass no matter what the thread did. Weak is
    # also sufficient: a buffer with a running prefetch thread is reachable from
    # `threading._active` and cannot be collected, so the referent is still
    # there at teardown precisely when there is a thread to stop. If one HAS
    # been collected, `__del__` already ran `close()` and there is nothing left
    # to do.
    started: weakref.WeakSet[DiskReplayBuffer] = weakref.WeakSet()
    # The THREADS are tracked separately, also weakly, because `close()` is not
    # proof of shutdown: it joins for only 1.0s and then drops
    # `_prefetch_thread` even if the thread is still alive (a slow or stalled
    # shard read), which would hand the next test a live thread this fixture
    # believed it had reaped. A weakref to a Thread does not keep the BUFFER
    # alive (the reachability argument above is undisturbed); a running thread
    # is pinned by `threading._active`, and one that has finished may be
    # collected — then there is nothing left to join.
    threads: weakref.WeakSet[threading.Thread] = weakref.WeakSet()
    real = cls._ensure_prefetch_thread

    def _tracking_ensure_prefetch_thread(self: DiskReplayBuffer) -> None:
        real(self)
        # Record only on success: `_ensure_prefetch_thread` returns without
        # starting anything for the suppressed configurations above.
        if self._prefetch_thread is not None:
            started.add(self)
            threads.add(self._prefetch_thread)

    cls._ensure_prefetch_thread = _tracking_ensure_prefetch_thread
    try:
        yield
    finally:
        global _REAPED_PREFETCH_BUFFERS
        cls._ensure_prefetch_thread = real
        # Materialise before closing: `close()` can drop the last strong
        # reference and mutating a WeakSet while iterating it raises.
        for buf in list(started):
            # A test that deliberately leaves a buffer in a broken state must not
            # turn teardown into an error; the thread is what we are here for.
            with contextlib.suppress(Exception):
                buf.close()
            _REAPED_PREFETCH_BUFFERS += 1
        started.clear()
        # `close()` returning is NOT proof the thread stopped (1.0s join, then
        # the reference is dropped) — wait out any straggler ourselves. This
        # also covers a thread that outlived a test's OWN `close()` call, which
        # the buffer no longer remembers but this WeakSet does. The stop event
        # is already set, so a live thread here is finishing one shard read;
        # 30s is a shared ceiling, not a per-thread hang budget.
        deadline = time.monotonic() + 30.0
        for t in list(threads):
            t.join(timeout=max(0.0, deadline - time.monotonic()))
            if t.is_alive():
                # Loud, not fatal: the next tests may see its output, and that
                # must be attributable to THIS test, not mistaken for theirs.
                print(
                    f"[conftest] WARNING: prefetch thread {t.name} survived "
                    "close() plus a 30s join and may pollute later tests",
                    file=sys.stderr,
                )
        threads.clear()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol() -> Iterator[None]:
    """Snapshot/restore the process-global ``history_rep_fix`` encoder flag.

    ``rep_fix._current`` and the globals it pushes into ``_lc0_ext`` and
    ``_mcts_tree`` are PROCESS state, not per-test state: whichever test touched
    them last decides how every later test in the same pytest process encodes
    its repetition planes. A test does not have to mention the flag to change
    it — ``pick_moves_for_boards`` applies ``model.history_rep_fix`` on the way
    in and ``build_model`` applies the checkpoint's value, so any test that
    builds a model or runs a search sets it as a side effect. That makes the
    leak a cross-FILE ordering flake: a test passes or fails on a value some
    other file left behind, and the two files never mention each other.

    ⚑⚑ A HOOKWRAPPER, NOT AN AUTOUSE FIXTURE, AND THE DIFFERENCE IS THE WHOLE
    GUARANTEE. This was a function-scoped autouse fixture first, and a
    function-scoped fixture is set up AFTER every broader-scoped one — so a
    module- or session-scoped fixture that changes the flag has already changed
    it by the time the snapshot is taken, and the snapshot records the mutated
    value as if it were the baseline. MEASURED on
    ``pytest tests/test_param_count.py tests/test_action_decode_strict.py``,
    whose module-scoped ``production_model`` builds the production config
    (``history_rep_fix: true``): with the fixture, 31/31 tests ended holding
    ``True`` and the session exited holding ``True`` — the leak the guard claims
    to close, intact. ``pytest_runtest_protocol`` wraps the whole
    setup/call/teardown protocol for one item, so the snapshot precedes every
    fixture of every scope, and cross-file isolation stops depending on
    collection order.

    ⚑ The consequence, stated rather than discovered later: a broader-scoped
    fixture's flag mutation no longer survives into the NEXT test of its own
    module either — the fixture VALUE is still cached, only the process flag is
    rewound. Checked before choosing this granularity: no test in this suite
    relies on such persistence. The only higher-scoped fixture that turns the
    flag ON is ``test_param_count.py``'s ``production_model``, whose three
    consumers read ``state_dict``/``named_parameters`` and never encode a board;
    the other module-scoped model builders (``test_mcts_c_tree``,
    ``test_threaded_selfplay``, ``test_widen_ffn_aligned``, ``test_e2e_smoke``)
    all build with the flag OFF, which is what a rewind gives them anyway.
    ``test_rep_fix_autouse_restore.py`` pins both halves.

    ⚑ It is SENTINEL-BLIND: it observes ``rep_fix.current()``, so a direct poke
    at an extension's ``set_history_rep_fix`` bypasses it entirely — the C
    global is write-only from Python, so there is nothing to read back. Every
    such poke today lives in ``tests/test_history_rep_fix.py``, which repairs
    itself in ``_force_flag_off``; a new direct-poke author is outside this
    guard and must do the same.

    ⚑ Restoring passes ``boards_discarded=True`` because ``apply`` refuses a
    flip without it, and the keyword is TRUE here rather than a rubber stamp.
    Per ``rep_fix``'s module docstring, per-slot repetition flags are recorded
    at push time and never recomputed, so a ``CBoard`` carried across a flip
    encodes planes matching NEITHER regime (audit E3 measured
    ``[1,0,1,0,1,0,1,0]`` against ``[1,1,1,1,1,1,1,0]`` under either clean
    regime). This hook only acts when the finished test CHANGED the flag — and a
    board that outlived that test was already mis-encoded in the direction the
    test left it, before this hook ran. Restoring does not create that hazard;
    it replaces an order-dependent suite baseline with a deterministic one. The
    E3 guard still fires inside the test, where the live board is.

    ⚑ ``apply`` cannot express "never set" — it takes a ``bool``. So the
    never-set snapshot restores in two steps: put the extensions on their
    documented default (off), which is exactly the state a never-set flag leaves
    them in, then restore the module's own ``None`` sentinel so ``current()``
    reports the truth rather than a value nobody chose.

    ``rep_fix`` is imported lazily: a conftest is loaded on EVERY pytest
    invocation and this package pulls in numpy and chess, and an environment
    without the compiled encoders should fail in the test that needs them
    (``apply`` raises ``RepFixUnavailableError`` on a missing setter) rather
    than at collection. On the common path,
    where the test left the flag alone, nothing is called at all. The hook takes
    no parameters because pluggy passes an implementation only the hookspec
    arguments it actually declares, and this one needs none.

    ⚑ ``hookwrapper=True`` (old style) rather than pytest 8's ``wrapper=True``,
    deliberately: ``pyproject.toml`` declares ``pytest>=7.0`` and the newer
    spelling does not exist there. Do not "modernize" this without raising the
    floor. The old style also gives the behaviour wanted here for free — a
    failing test does not raise at the ``yield``, so the restore runs whatever
    the test did.
    """
    from chess_anti_engine.encoding import rep_fix

    before = rep_fix.current()
    yield
    if rep_fix.current() is before:
        return
    rep_fix.apply(bool(before), boards_discarded=True)
    if before is None:
        rep_fix._current = None


# ── Test runs must not write into the checkout ───────────────────────────────
#
# Two production defaults are relative to the checkout and are right for
# production but wrong for a test process:
#
# * ``Trainer`` writes ``SummaryWriter(log_dir=str(log_dir or "tb"))``: with no
#   ``log_dir`` the events go to ``./tb`` in the CURRENT DIRECTORY, i.e. the
#   checkout pytest runs from (127 event files per full-suite run). Production
#   always passes ``log_dir`` (``tune/trainable.py`` -> ``<work_dir>/tb``).
# * ``scripts/arena_standard.py`` banks every game under
#   ``DEFAULT_GAME_LOG_DIR = REPO_ROOT / "runs" / "arena_games"``; a test that
#   drives ``run_arena`` without patching it appends to ``runs/`` in the checkout.
#
# The defaults are left alone; only the TEST process redirects them to a
# session temp dir. An explicit ``log_dir`` passes through untouched, and a test
# that monkeypatches ``DEFAULT_GAME_LOG_DIR`` itself still wins.
#
# Each patch is applied when its module is imported (a meta-path finder wraps
# the loader), or at once if it already is, so a test that imports the module
# lazily is covered and a test that never touches it pays nothing.

_TRAINER_MODULE = "chess_anti_engine.train.trainer"
_ARENA_MODULE = "scripts.arena_standard"
_TB_DEFAULT = "tb"
_checkout_redirect_root: Path | None = None


def _redirect_trainer_default_tb(module: types.ModuleType) -> None:
    real = getattr(module, "SummaryWriter")
    if getattr(real, "_cae_default_tb_redirect", False):
        return

    def _summary_writer(*args: object, **kwargs: object) -> object:
        root = _checkout_redirect_root
        if root is not None and kwargs.get("log_dir") == _TB_DEFAULT and not args:
            kwargs["log_dir"] = str(root / "trainer_default_tb")
        return real(*args, **kwargs)

    setattr(_summary_writer, "_cae_default_tb_redirect", True)
    setattr(module, "SummaryWriter", _summary_writer)


def _redirect_arena_game_log_dir(module: types.ModuleType) -> None:
    if _checkout_redirect_root is not None:
        setattr(module, "DEFAULT_GAME_LOG_DIR", _checkout_redirect_root / "arena_games")


_CHECKOUT_REDIRECTS = {
    _TRAINER_MODULE: _redirect_trainer_default_tb,
    _ARENA_MODULE: _redirect_arena_game_log_dir,
}


class _CheckoutRedirectImportHook(importlib.abc.MetaPathFinder):
    """Meta-path finder: patch a redirected module right after it executes."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        del target
        patch = _CHECKOUT_REDIRECTS.get(fullname)
        if patch is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        original_exec = loader.exec_module

        def _exec_module(module: types.ModuleType) -> None:
            original_exec(module)
            patch(module)

        setattr(loader, "exec_module", _exec_module)
        return spec


@pytest.fixture(scope="session", autouse=True)
def _test_writes_stay_outside_the_checkout(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    global _checkout_redirect_root
    _checkout_redirect_root = tmp_path_factory.mktemp("checkout_redirects")
    hook = _CheckoutRedirectImportHook()
    sys.meta_path.insert(0, hook)
    for name, patch in _CHECKOUT_REDIRECTS.items():
        if name in sys.modules:
            patch(sys.modules[name])
    try:
        yield
    finally:
        # Untested on purpose: it runs after the last test, and a missed removal
        # is harmless. It only matters for an in-process re-run (pytest.main
        # twice), where a second hook would stack in front of the first. The
        # import system stops at the first finder that returns a spec, so only
        # one hook ever wraps a loader, and both patches are idempotent: the
        # trainer patch checks its `_cae_default_tb_redirect` marker, and the
        # arena patch assigns a constant.
        with contextlib.suppress(ValueError):
            sys.meta_path.remove(hook)


class InProcessHardExit(BaseException):
    """``os._exit`` was called from the pytest process itself.

    A ``BaseException`` so ``except Exception`` in the code under test cannot
    swallow it. Raised instead of exiting: a real ``os._exit`` in this process
    ends the whole run with the status the caller chose -- ``0`` for a clean
    UCI ``quit`` -- so the run would look green with every later test unrun."""


# The pid of the pytest process (an xdist worker is its own), set by
# ``pytest_configure``, which only a pytest process runs. Not taken at import:
# a ``spawn`` multiprocessing child that imports a test module imports this
# conftest afresh, and must not mistake itself for the pytest process.
_PYTEST_PID: int | None = None
_REAL_OS_EXIT = os._exit
_INTERCEPTED_HARD_EXITS: list[str] = []
_SESSION_STATE = {"started": False, "finished": False}


def _guarded_os_exit(status: int) -> None:
    # Forked children (multiprocessing, os.fork in tests) inherit this wrapper
    # but have their own pid, and spawned children never ran pytest_configure:
    # both get the real exit.
    if _PYTEST_PID is None or os.getpid() != _PYTEST_PID:
        _REAL_OS_EXIT(status)
    where = os.environ.get("PYTEST_CURRENT_TEST", "<outside any test>")
    _INTERCEPTED_HARD_EXITS.append(f"os._exit({status}) in {where}")
    raise InProcessHardExit(
        f"os._exit({status}) called inside the pytest process ({where}); it would "
        "have ended the run silently. Stub the caller (see _reset_uci_wedge_latch)."
    )


os._exit = _guarded_os_exit


def pytest_configure(config: pytest.Config) -> None:
    global _PYTEST_PID
    _PYTEST_PID = os.getpid()
    # xdist would hand out the files with the most tests first, so the slow ones, which hold few, came last. Off: it
    # keeps the order of `longest_file_first`.
    config.option.loadscopereorder = False


def pytest_sessionstart(session: pytest.Session) -> None:
    # Before "started": a refusal here ends the session through pytest with its
    # own status (4), not as a session that ended from inside (3).
    if not hasattr(session.config, "workerinput"):  # an xdist worker: the controller checked
        cuda, gpu_host = torch_cuda_build(), host_has_gpu_device()
        refusal = cuda_build_refusal(os.environ, cuda, gpu_host)
        if refusal:
            pytest.exit(refusal, returncode=pytest.ExitCode.USAGE_ERROR)
        problems = stale_extension_problems(_REPO_ROOT, os.environ)
        if problems:
            pytest.exit(stale_extension_message(problems, live=is_live_checkout(_REPO_ROOT)),
                        returncode=pytest.ExitCode.USAGE_ERROR)
        # The header: each regime (and its escape hatch) where a reader starts, not only
        # at the end. The torch build and GPU regime first (test_pytest_hides_gpu pins
        # that order), then the extension freshness. The terminal reporter exists by now
        # (it is None in pytest_configure).
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(torch_build_line(os.environ, cuda, gpu_host))
            reporter.write_line(gpu_regime_line())
            reporter.write_line(extension_freshness_line(_REPO_ROOT, os.environ))
    _SESSION_STATE["started"] = True


_EXIT_MARK = pytest.StashKey[int]()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    item.stash[_EXIT_MARK] = len(_INTERCEPTED_HARD_EXITS)


@pytest.hookimpl(wrapper=True, tryfirst=True)  # outermost: sees the final xfail/skip outcome
def pytest_runtest_makereport(item: pytest.Item):
    """Fail the offending test's own report when an ``os._exit`` was
    intercepted during it (setup, call or teardown), even if the code under
    test swallowed the ``InProcessHardExit``. The session-level check below
    cannot do this under xdist: a worker's ``session.exitstatus`` never reaches
    the controller, so a swallowed exit there read as a green run."""
    report = yield
    new = _INTERCEPTED_HARD_EXITS[item.stash.get(_EXIT_MARK, len(_INTERCEPTED_HARD_EXITS)):]
    item.stash[_EXIT_MARK] = len(_INTERCEPTED_HARD_EXITS)
    # Anything but an existing failure: a pass, a skip raised after the
    # swallowed exit, or an xfail-marked test that then failed (XFAIL reads green).
    if new and not report.failed:
        report.outcome = "failed"
        # pytest counts a failure only without ``wasxfail`` (_pytest/main.py):
        # left in place, a flipped xfail reads FAILED yet the run exits 0.
        if hasattr(report, "wasxfail"):
            del report.wasxfail
        report.longrepr = (
            "conftest: intercepted in-process " + "; ".join(new)
            + " (the code under test swallowed InProcessHardExit; outside pytest this "
            "would have ended the process)"
        )
    return report


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Fail the run if any test reached ``os._exit`` in-process, even when the
    code under test caught the ``InProcessHardExit`` it raised."""
    _SESSION_STATE["finished"] = True
    if _INTERCEPTED_HARD_EXITS and session.exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    for line in _INTERCEPTED_HARD_EXITS:
        sys.stderr.write(f"conftest: intercepted in-process {line}\n")


def _check_session_reached_its_end() -> None:
    # A run that started but is exiting without ``pytest_sessionfinish`` was
    # ended from inside (an exit path that bypassed pytest): never let it
    # leave with a status that reads as success.
    if (_SESSION_STATE["started"] and not _SESSION_STATE["finished"]
            and os.getpid() == _PYTEST_PID):
        sys.stderr.write("conftest: the pytest session ended before pytest_sessionfinish; "
                         "exiting 3\n")
        sys.stderr.flush()
        _REAL_OS_EXIT(3)


atexit.register(_check_session_reached_its_end)


@pytest.fixture(autouse=True)
def _reset_uci_wedge_latch():
    """Each test is a fresh engine session for the multi-GPU wedge latch
    (``chess_anti_engine.uci.wedge``): a device wedged or failed in one test
    must not be left out of, or make workers park in, the next. Imports no torch.

    In-process ``uci.__main__.main()`` calls: after a device fault the real
    ``quit`` leaves with ``os._exit`` (no interpreter teardown), which would end
    the pytest process. While the module is loaded, ``_hard_exit`` becomes a
    recorder that returns, so ``main()`` falls through to its ordinary close
    and returns its status. The real exit is covered by the subprocess tests
    (``tests/test_uci_degrade_gaps_subprocess.py``). A module imported only
    inside a test escapes this stub; the module-level ``os._exit`` guard above
    then raises ``InProcessHardExit`` and fails the run instead of ending it."""
    import sys

    from chess_anti_engine.uci import wedge

    # Patched by hand, not via ``monkeypatch``: an autouse fixture requesting
    # ``monkeypatch`` reorders its teardown against other fixtures (it undid a
    # test's ``signal.signal`` patch only after that test's handler restore).
    uci_main = sys.modules.get("chess_anti_engine.uci.__main__")
    real_hard_exit = getattr(uci_main, "_hard_exit", None) if uci_main is not None else None
    if real_hard_exit is not None:
        setattr(uci_main, "_hard_exit", lambda rc: None)
    wedge.reset_session_for_tests()
    try:
        yield
    finally:
        wedge.reset_session_for_tests()
        if real_hard_exit is not None:
            setattr(uci_main, "_hard_exit", real_hard_exit)


@pytest.fixture(autouse=True)
def _restore_uci_debug_flag():
    """``debug on`` sets a process-wide flag (`uci.protocol.set_uci_debug`);
    a test that turned it on (``tests/test_uci_tb_shortcut_deadline``'s
    engine, reached from ``test_uci_syzygy_path_probe_wait``) left every later
    engine in debug mode, whose extra tablebase root probe broke the call
    counts in ``test_uci_tb_leaf_c`` / ``test_uci_tb_root_c`` when the files
    shared a process. Restored to the value the test started with. Imports
    nothing heavy (the module is only read once already loaded)."""
    protocol = sys.modules.get("chess_anti_engine.uci.protocol")
    before = protocol.uci_debug_enabled() if protocol is not None else False
    try:
        yield
    finally:
        protocol = sys.modules.get("chess_anti_engine.uci.protocol")
        if protocol is not None and protocol.uci_debug_enabled() != before:
            protocol.set_uci_debug(before)


def _pytest_owned(handler: object) -> bool:
    return type(handler).__module__.startswith("_pytest")


@pytest.fixture(autouse=True)
def _restore_process_logging_configuration():
    """Undo what a test's in-process ``uci.__main__.main()`` (its
    `_configure_logging`) or any other logging setup left behind: the root
    logger's own handlers and level, each existing logger's handlers /
    propagation / level (torch's loggers are rerouted), ``logging.lastResort``,
    the thread and unraisable hooks, and ``logging.captureWarnings``.

    The last one broke ``test_uci_stderr_full_midsession``: a ``main()`` run
    in ``test_uci_search_options`` left ``captureWarnings(True)`` on; pytest
    then restored ``warnings.showwarning`` after that test, but logging's
    saved original stayed set, so the next ``captureWarnings(True)`` was a
    no-op and warnings were no longer routed through logging. pytest's own
    capture handlers come and go per phase and are left to pytest."""
    import logging
    import warnings

    root = logging.getLogger()
    root_handlers = [h for h in root.handlers if not _pytest_owned(h)]
    root_level = root.level
    loggers = {
        name: (lg, list(lg.handlers), lg.propagate, lg.level)
        for name, lg in logging.Logger.manager.loggerDict.items()
        if isinstance(lg, logging.Logger)
    }
    captured = logging._warnings_showwarning  # pyright: ignore[reportAttributeAccessIssue]  -- CPython private, not in typeshed
    showwarning = warnings.showwarning
    last_resort = logging.lastResort
    excepthook, unraisablehook = threading.excepthook, sys.unraisablehook
    try:
        yield
    finally:
        logging._warnings_showwarning = captured  # pyright: ignore[reportAttributeAccessIssue]
        warnings.showwarning = showwarning
        logging.lastResort = last_resort
        threading.excepthook, sys.unraisablehook = excepthook, unraisablehook
        for handler in [h for h in root.handlers if not _pytest_owned(h)]:
            if handler not in root_handlers:
                root.removeHandler(handler)
        for handler in root_handlers:
            if handler not in root.handlers:
                root.addHandler(handler)
        root.setLevel(root_level)
        for lg, handlers, propagate, level in loggers.values():
            if lg.handlers != handlers:
                lg.handlers = handlers
            lg.propagate = propagate
            lg.level = level


# #1794: engine-owned threads must not outlive their test file (see
# tests/_thread_owners.py). `close_thread_owners` is the opt-in fixture a file
# uses to close what its tests build; the guard below fails the file that
# leaves one alive.
@pytest.fixture
def close_thread_owners() -> Iterator[list[object]]:
    """Close every engine object the test builds, newest first (opt in per
    file with ``pytestmark = pytest.mark.usefixtures("close_thread_owners")``)."""
    from tests import _thread_owners

    yield from _thread_owners.closing_owners()


@pytest.fixture(scope="module", autouse=True)
def _no_engine_thread_outlives_its_file() -> Iterator[None]:
    """After a test FILE's last test, no engine-owned thread (by name:
    RPG groups, pool workers, device-call runners, the deadline watchdog,
    the CUDA owner thread, hang watchdogs, the per-go search thread) that the
    file started may still be alive after a 10 s grace: an error naming each
    thread and the test that started it. A later file's process-wide thread
    check then never depends on file order (#1793, #1794)."""
    from tests import _thread_origin, _thread_owners

    _thread_origin.install()
    before = _thread_owners.owned_threads()
    yield
    leaked = _thread_owners.leaked_owned_threads(before)
    if leaked:
        pytest.fail(
            "engine-owned threads started in this file are still alive after its last test "
            "(close what the tests build: `pytestmark = pytest.mark.usefixtures(\"close_thread_owners\")`):\n"
            + _thread_owners.describe(leaked),
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _reset_tablebase_label_handles() -> Iterator[None]:
    """Forget the selfplay label table handles after every test.

    ``tb.label_tables`` caches one handle per path and loads its tables into
    the process-global C prober. A cached handle would carry one test's
    monkeypatched ``tablebase.get_tablebase`` stand-in, or a C set another test
    re-initialised, into the next test. Only touched when a test imported it.
    """
    yield
    module = sys.modules.get("chess_anti_engine.tb.label_tables")
    if module is not None:
        module.reset_for_tests()


# ── This branch only: every test runs with the thread counts that tests/test_ceres_materialize.py leaves behind, and whoever changes them is named ──
import torch as _torch  # noqa: E402

_torch.get_num_threads()  # as in the real case torch is there before
_LEFT = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _plants(where: str = "") -> None:
    got = {n: os.environ.get(n) for n in _LEFT}
    if where and any(v != "02" for v in got.values()):  # "02" is two threads too, and tells who wrote "2"
        with (_REPO_ROOT / "thread-leaks.txt").open("a") as f:
            f.write(f"{where} {got}\n")
    for n in _LEFT:
        os.environ[n] = "02"


_plants()


@pytest.hookimpl(specname="pytest_runtest_protocol", hookwrapper=True, tryfirst=True)
def _names_a_test(item, nextitem):
    del nextitem
    yield
    _plants(item.nodeid)


@pytest.hookimpl(specname="pytest_make_collect_report", hookwrapper=True)
def _names_a_file(collector):
    yield
    _plants(f"collecting {collector.nodeid}")
