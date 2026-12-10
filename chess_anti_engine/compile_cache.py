"""Shared TorchInductor/Triton cache configuration, and the C++ compiler
Inductor builds CPU kernels with.

Lives in its own stdlib-only module so the UCI engine can reuse the selfplay
worker's cache layout without importing ``chess_anti_engine.worker`` (whose
module-level imports pull in the replay/zarr stack the ``match`` install does
not ship). ``worker._configure_shared_compile_cache`` is this function.
"""
from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, MutableMapping
from pathlib import Path

# A compiler whose own libstdc++ is no newer than this is the fallback when
# nothing better can be established (what tests/conftest.py and
# scripts/validate.py pin for every test and CI run).
SYSTEM_CXX = "/usr/bin/c++"
_GLIBCXX = re.compile(rb"GLIBCXX_3\.4\.(\d+)")


def configure_shared_compile_cache(*, cache_dir: Path) -> str:
    """Point TorchInductor/Triton caches at a shared worker cache root, and
    pin a compatible C++ compiler (`pin_compatible_cxx`). Returns that
    function's one-line account of the compiler choice.

    Uses forced env var assignment (not setdefault) so it overrides the
    system default /tmp location.  All workers sharing the same cache_dir
    reuse autotuned kernels and FX graph compilations.
    """
    compile_cache_root = cache_dir / "compile_cache"
    inductor_dir = compile_cache_root / "torchinductor"
    triton_dir = compile_cache_root / "triton"
    inductor_dir.mkdir(parents=True, exist_ok=True)
    triton_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
    os.environ["TRITON_CACHE_DIR"] = str(triton_dir)
  # Enable FX graph cache so compiled graphs persist across restarts.
    os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
    return pin_compatible_cxx()


def max_glibcxx(library: Path) -> int | None:
    """The newest ``GLIBCXX_3.4.<n>`` version a libstdc++ defines: ``n``."""
    try:
        found = _GLIBCXX.findall(library.read_bytes())
    except OSError:
        return None
    return max((int(n) for n in found), default=None)


def loaded_libstdcxx() -> Path | None:
    """The libstdc++ this process runs on: the mapped copy, else the one the
    dynamic loader resolves ``libstdc++.so.6`` to (loading it, which torch
    does anyway: every DT_NEEDED on the soname then resolves to this copy)."""
    if not sys.platform.startswith("linux"):
        return None
    mapped = _mapped_libstdcxx()
    if mapped is None:
        try:
            ctypes.CDLL("libstdc++.so.6")
        except OSError:
            return None
        mapped = _mapped_libstdcxx()
    return mapped


def _mapped_libstdcxx() -> Path | None:
    try:
        maps = Path("/proc/self/maps").read_text()
    except OSError:
        return None
    for line in maps.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[5]).name.startswith("libstdc++.so"):
            return Path(fields[5])
    return None


def compiler_glibcxx(cxx: str) -> tuple[int | None, str]:
    """``(n, version)``: the newest GLIBCXX_3.4.<n> the libstdc++ that `cxx`
    links against defines -- the most its kernels can require -- and its
    ``-dumpfullversion``. ``n`` is None when that cannot be established."""
    def ask(*args: str) -> str:
        try:
            return subprocess.run(
                [cxx, *args], capture_output=True, text=True, timeout=10, check=True,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    version = ask("-dumpfullversion") or "?"
    lib = ask("-print-file-name=libstdc++.so.6")
    if not lib or not Path(lib).is_absolute():  # the bare name: not found
        return None, version
    return max_glibcxx(Path(lib)), version


def choose_cxx(
    environ: Mapping[str, str], loaded: int | None,
) -> tuple[str | None, str]:
    """``(value for CXX or None to leave it unset, why)``.

    A caller's CXX is kept. Otherwise the candidates, in order: Inductor's
    default (the ``g++`` on PATH), the ``c++`` on PATH, SYSTEM_CXX,
    ``/usr/bin/g++``. The first whose libstdc++ is no newer than the loaded
    one (`loaded`, its newest GLIBCXX_3.4.<n>) is chosen. A kernel built
    against a newer libstdc++ fails to load in this process ("GLIBCXX_3.4.32
    not found": GCC 15 on a host whose system libstdc++ ends at 3.4.30).
    """
    explicit = environ.get("CXX", "")
    if explicit:
        return explicit, f"CXX={explicit} (set by the caller; not checked)"
    path = environ.get("PATH", os.defpath)
    default = shutil.which("g++", path=path)
    candidates: list[str] = []
    for cxx in (default, shutil.which("c++", path=path), SYSTEM_CXX, "/usr/bin/g++"):
        if cxx and os.access(cxx, os.X_OK) and cxx not in candidates:
            candidates.append(cxx)
    if loaded is None:
        if os.access(SYSTEM_CXX, os.X_OK):
            return SYSTEM_CXX, (f"CXX={SYSTEM_CXX}: the loaded libstdc++ could not be read, "
                                "so the system compiler (fallback)")
        return None, "CXX left unset: the loaded libstdc++ could not be read"
    rejected: list[str] = []
    for cxx in candidates:
        needs, version = compiler_glibcxx(cxx)
        if needs is not None and needs <= loaded:
            why = (f"GCC {version}, libstdc++ to GLIBCXX_3.4.{needs}; this process loads "
                   f"libstdc++ to GLIBCXX_3.4.{loaded}")
            if cxx == default:
                return None, f"CXX unset: Inductor's default g++ ({cxx}) is compatible ({why})"
            skipped = f"; rejected {', '.join(rejected)}" if rejected else ""
            return cxx, f"CXX={cxx} ({why}){skipped}"
        rejected.append(f"{cxx} (GCC {version}, libstdc++ to "
                        f"{'unknown' if needs is None else f'GLIBCXX_3.4.{needs}'})")
    if os.access(SYSTEM_CXX, os.X_OK):
        return SYSTEM_CXX, (f"CXX={SYSTEM_CXX} (fallback): no candidate's libstdc++ is known "
                            f"to fit the loaded GLIBCXX_3.4.{loaded}; rejected {', '.join(rejected)}")
    return None, (f"CXX left unset: no compiler fits the loaded libstdc++ (GLIBCXX_3.4."
                  f"{loaded}); rejected {', '.join(rejected) or 'none found'}")


def pin_compatible_cxx(environ: MutableMapping[str, str] | None = None) -> str:
    """Set CXX for Inductor's CPU kernels to a compiler whose libstdc++ the
    process can load (`choose_cxx`); returns why. Linux only.

    Inductor reads CXX once, when ``torch._inductor.config`` is imported (its
    ``cpp.cxx``), so this also sets that if it is already imported. Triton's
    CUDA launchers are C, built with CC, and are not affected. ``cpp.cxx`` is
    part of Inductor's FX-graph cache key, so a changed choice compiles each
    graph once more, CUDA graphs included.
    """
    env = os.environ if environ is None else environ
    if not sys.platform.startswith("linux"):
        return "CXX not managed off Linux"
    library = loaded_libstdcxx()
    loaded = None if library is None else max_glibcxx(library)
    chosen, why = choose_cxx(env, loaded)
    if chosen is not None and not env.get("CXX"):
        env["CXX"] = chosen
    config = sys.modules.get("torch._inductor.config")
    if config is not None and env is os.environ:
        setattr(config.cpp, "cxx", (None, chosen or "g++"))
    return why
