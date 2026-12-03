"""Compiled tests compile into a private per-session cache with the system C++ compiler.

See the block above ``_COMPILE_ENV_KEYS`` in `tests/conftest.py`: a bare pytest
run used to write kernels into the production engine's default cache
(``~/.cache/deepfin/worker_cache``) and build them with whatever ``g++`` came first
on PATH, whose libstdc++ the test process could not load.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from tests import conftest

_ENGINE_DEFAULT_CACHE = Path("~/.cache/deepfin/worker_cache").expanduser()


@pytest.mark.skipif("DEEPFIN_COMPILE_CACHE" in conftest._COMPILE_ENV_FROM_CALLER,
                    reason="the caller chose the compile cache")
def test_the_compile_cache_is_private_to_this_session() -> None:
    assert conftest._COMPILE_CACHE_TMP is not None
    root = Path(conftest._COMPILE_CACHE_TMP.name)
    assert Path(os.environ["DEEPFIN_COMPILE_CACHE"]) == root
    for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        if key not in conftest._COMPILE_ENV_FROM_CALLER:
            assert Path(os.environ[key]).is_relative_to(root), key
    for key in ("DEEPFIN_COMPILE_CACHE", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        assert not Path(os.environ[key]).is_relative_to(_ENGINE_DEFAULT_CACHE), key
    assert "private per-session cache" in conftest.compile_env_line()


@pytest.mark.skipif(not sys.platform.startswith("linux") or not os.access("/usr/bin/c++", os.X_OK),
                    reason="no system C++ compiler at /usr/bin/c++")
@pytest.mark.skipif("CXX" in conftest._COMPILE_ENV_FROM_CALLER, reason="the caller chose CXX")
def test_compiled_kernels_are_built_by_the_system_compiler() -> None:
    assert os.environ.get("CXX") == "/usr/bin/c++"
    assert "CXX=/usr/bin/c++" in conftest.compile_env_line()


def test_the_rule_matches_validate_py(tmp_path: Path) -> None:
    """conftest keeps its own copy (an import would make every test depend on
    scripts/validate.py in the impact map); it must equal CI's rule."""
    from scripts import validate

    env: dict[str, str] = {}
    validate.configure_compile_environment(env, tmp_path)
    keys = ("DEEPFIN_COMPILE_CACHE", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CXX")
    assert {k: env[k] for k in keys if k in env} == conftest.session_compile_environment(tmp_path)


def test_a_child_spawned_like_the_engine_tests_inherits_the_redirect() -> None:
    """The engine subprocesses are what compile: a child started the way
    `tests/test_uci_smoke.py` starts the engine (``gpu_free_env(os.environ.copy())``)
    must see the session's cache and compiler, not only this process."""
    import json
    import subprocess

    from tests._child_env import gpu_free_env

    keys = ("DEEPFIN_COMPILE_CACHE", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CXX")
    out = subprocess.run(
        [sys.executable, "-c", f"import json, os; print(json.dumps({{k: os.environ.get(k) for k in {keys!r}}}))"],
        env=gpu_free_env(os.environ.copy()), capture_output=True, text=True, timeout=60, check=True,
    )
    seen = json.loads(out.stdout)
    assert seen == {k: os.environ.get(k) for k in keys}
    if "DEEPFIN_COMPILE_CACHE" not in conftest._COMPILE_ENV_FROM_CALLER:
        assert conftest._COMPILE_CACHE_TMP is not None
        assert seen["DEEPFIN_COMPILE_CACHE"] == conftest._COMPILE_CACHE_TMP.name
