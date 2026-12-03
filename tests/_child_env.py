"""The environment for a python child a test starts with an `env` built from
scratch (no ``os.environ``).

Such a child does not inherit what `tests/conftest.py` sets for the suite, so
without these two variables it sees the GPU outright. On WSL2 even
``CUDA_VISIBLE_DEVICES=""`` alone is not enough: ``torch.cuda.is_available()``
then still runs ``cuInit``, which opens and holds /dev/dxg. See the comment
above ``PYTORCH_NVML_BASED_CUDA_CHECK`` in `tests/conftest.py`.
`tests/test_child_env_guard.py` fails on a new scratch env for a python child
that does not go through `gpu_free_env`.
"""
from __future__ import annotations

import os

GPU_FREE = {"CUDA_VISIBLE_DEVICES": "", "PYTORCH_NVML_BASED_CUDA_CHECK": "1"}


# What `tests/conftest.py` sets for the whole suite, which a scratch-env child would
# otherwise lose: the OpenMP wait policy, the private compile cache and the system C++
# compiler (and their sentinels, so a nested pytest knows them as the suite's own).
SUITE_ENV_KEYS = (
    "OMP_WAIT_POLICY", "CAE_TEST_OMP_WAIT_SET_BY_CONFTEST",
    "DEEPFIN_COMPILE_CACHE", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CXX",
    "CAE_TEST_COMPILE_CACHE_SET_BY_CONFTEST",
)


def gpu_free_env(env: dict[str, str]) -> dict[str, str]:
    """``env`` plus the two variables that keep a child off the real GPU.

    Also the suite-wide settings of `tests/conftest.py` (``SUITE_ENV_KEYS``),
    unless ``env`` sets its own: most of these children are engines that load
    torch and may compile. Without them a scratch-env child would spin idle
    OpenMP workers (a core each) and compile into the production engine's
    default cache with the PATH compiler. ``OMP_WAIT_POLICY`` defaults to PASSIVE
    even outside a pytest session.
    """
    suite = {k: os.environ[k] for k in SUITE_ENV_KEYS if os.environ.get(k)}
    suite.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    return {**suite, **env, **GPU_FREE}
