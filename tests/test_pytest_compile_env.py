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
