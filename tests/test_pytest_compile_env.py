"""Compiled tests compile into a private per-session cache with the system C++ compiler.

See the block above ``_COMPILE_ENV_KEYS`` in `tests/conftest.py`: a bare pytest
run used to write kernels into the production engine's default cache
(``~/.cache/deepfin/worker_cache``) and build them with whatever ``g++`` came first
on PATH, whose libstdc++ the test process could not load.

Under ``scripts/validate.py`` (CI) the caller sets all four variables itself, so
the two in-process proofs skip there as "the caller chose"; the nested bare
session below runs them in CI anyway.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests import conftest
from tests._child_env import gpu_free_env

_ENGINE_DEFAULT_CACHE = Path("~/.cache/deepfin/worker_cache").expanduser()
_KEYS = conftest._COMPILE_ENV_KEYS
_HAS_SYSTEM_CXX = sys.platform.startswith("linux") and os.access("/usr/bin/c++", os.X_OK)


@pytest.mark.skipif("DEEPFIN_COMPILE_CACHE" in conftest._COMPILE_ENV_FROM_CALLER,
                    reason="the caller chose the compile cache")
def test_the_compile_cache_is_private_to_this_session() -> None:
    root = Path(conftest._COMPILE_CACHE_ROOT)
    assert root.name.startswith("deepfin-pytest-compile-"), root
    assert Path(os.environ["DEEPFIN_COMPILE_CACHE"]) == root
    assert os.environ[conftest._COMPILE_SENTINEL] == str(root)
    for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        if key not in conftest._COMPILE_ENV_FROM_CALLER:
            assert Path(os.environ[key]).is_relative_to(root), key
    for key in ("DEEPFIN_COMPILE_CACHE", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        assert not Path(os.environ[key]).is_relative_to(_ENGINE_DEFAULT_CACHE), key
    assert "private per-session cache" in conftest.compile_env_line()


@pytest.mark.skipif(not _HAS_SYSTEM_CXX, reason="no system C++ compiler at /usr/bin/c++")
@pytest.mark.skipif("CXX" in conftest._COMPILE_ENV_FROM_CALLER, reason="the caller chose CXX")
def test_compiled_kernels_are_built_by_the_system_compiler() -> None:
    assert os.environ.get("CXX") == "/usr/bin/c++"
    assert "CXX=/usr/bin/c++" in conftest.compile_env_line()


def test_the_suites_own_compile_env_is_not_taken_for_a_callers(tmp_path: Path) -> None:
    """An xdist worker or a nested pytest inherits the outer conftest's values."""
    own = {**conftest.session_compile_environment(tmp_path), conftest._COMPILE_SENTINEL: str(tmp_path)}
    assert conftest.caller_compile_settings(own) == frozenset()
    assert conftest.caller_compile_settings({**own, "CXX": "/opt/gcc/bin/g++"}) == {"CXX"}
    no_sentinel = {k: v for k, v in own.items() if k != conftest._COMPILE_SENTINEL}
    assert conftest.caller_compile_settings(no_sentinel) == frozenset(no_sentinel)


def test_a_bare_session_compiles_privately_with_the_system_compiler(tmp_path: Path) -> None:
    """The two in-process proofs, run in a nested session with none of the four
    variables (nor the sentinel) set: what a bare local `pytest` sees. Under
    validate.py the outer session's values are the caller's, so this is how CI
    proves them; locally it also checks that a nested session runs them."""
    # Empty, not absent: gpu_free_env would restore absent ones, and conftest treats "" as unset.
    unset = dict.fromkeys((*_KEYS, conftest._COMPILE_SENTINEL), "")
    here = Path(__file__).resolve()
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-rs",  # -q comes from addopts
         "--basetemp", str(tmp_path / "nested"),
         f"{here}::test_the_compile_cache_is_private_to_this_session",
         f"{here}::test_compiled_kernels_are_built_by_the_system_compiler"],
        cwd=here.parents[1], env=gpu_free_env({**os.environ, **unset}), capture_output=True, text=True, timeout=300, check=False,
    )
    tail = out.stdout[-2000:]
    assert out.returncode == 0, tail
    assert f"{2 if _HAS_SYSTEM_CXX else 1} passed" in out.stdout, tail
    assert "SKIPPED" not in out.stdout or not _HAS_SYSTEM_CXX, tail


def test_the_rule_matches_validate_py(tmp_path: Path) -> None:
    """conftest keeps its own copy (an import would make every test depend on
    scripts/validate.py in the impact map); it must equal CI's rule."""
    from scripts import validate

    env: dict[str, str] = {}
    validate.configure_compile_environment(env, tmp_path)
    assert {k: env[k] for k in _KEYS if k in env} == conftest.session_compile_environment(tmp_path)


@pytest.mark.parametrize("how", ["inherited", "scratch"])
def test_a_child_the_tests_spawn_gets_the_sessions_compile_env(how: str) -> None:
    """The engine subprocesses are what compile. A child started the way
    `tests/test_uci_smoke.py` starts the engine (``gpu_free_env(os.environ.copy())``),
    or from a scratch env through ``gpu_free_env``, must see the session's cache
    and compiler, not only this process."""
    base = os.environ.copy() if how == "inherited" else {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    out = subprocess.run(
        [sys.executable, "-c", f"import json, os; print(json.dumps({{k: os.environ.get(k) for k in {_KEYS!r}}}))"],
        env=gpu_free_env(base), capture_output=True, text=True, timeout=60, check=True,
    )
    seen = json.loads(out.stdout)
    assert seen == {k: os.environ.get(k) for k in _KEYS}
    if "DEEPFIN_COMPILE_CACHE" not in conftest._COMPILE_ENV_FROM_CALLER:
        assert seen["DEEPFIN_COMPILE_CACHE"] == conftest._COMPILE_CACHE_ROOT
