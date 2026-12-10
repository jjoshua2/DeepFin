"""The C++ compiler Inductor builds CPU kernels with (`compile_cache.pin_compatible_cxx`).

A host whose first ``g++`` on PATH is newer than the libstdc++ the process
loads (GCC 15 kernels need GLIBCXX_3.4.32; a system libstdc++ ending at 3.4.30
cannot load them) failed every compiled CPU engine start at warm-up. tests/
conftest.py pins CXX for test sessions; these tests unset it on purpose.
"""
from __future__ import annotations

import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from chess_anti_engine import compile_cache as cc
from tests._child_env import gpu_free_env

REPO = Path(__file__).resolve().parents[1]
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")


def _fake_compiler(bin_dir: Path, name: str, *, version: str, glibcxx: int) -> Path:
    """A compiler stub answering the two questions `compiler_glibcxx` asks; its
    "libstdc++" defines GLIBCXX_3.4.0 .. GLIBCXX_3.4.<glibcxx>."""
    lib = bin_dir.parent / f"lib-{name}" / "libstdc++.so.6"
    lib.parent.mkdir(parents=True, exist_ok=True)
    lib.write_bytes(b"\0".join(f"GLIBCXX_3.4.{n}".encode() for n in range(glibcxx + 1)))
    bin_dir.mkdir(parents=True, exist_ok=True)
    stub = bin_dir / name
    stub.write_text(textwrap.dedent(f"""\
        #!/bin/sh
        case "$1" in
          -dumpfullversion) echo {version} ;;
          -print-file-name=libstdc++.so.6) echo {lib} ;;
          *) exit 1 ;;
        esac
    """))
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return stub


def test_a_too_new_default_gxx_is_passed_over_for_a_compatible_one(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    _fake_compiler(bin_dir, "g++", version="15.3.0", glibcxx=32)
    cxx = _fake_compiler(bin_dir, "c++", version="11.4.0", glibcxx=30)
    chosen, why = cc.choose_cxx({"PATH": str(bin_dir)}, loaded=30)
    assert chosen == str(cxx)
    assert "GCC 11.4.0" in why
    assert f"rejected {bin_dir / 'g++'} (GCC 15.3.0, libstdc++ to GLIBCXX_3.4.32)" in why


def test_a_compatible_default_gxx_leaves_cxx_unset(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    gxx = _fake_compiler(bin_dir, "g++", version="11.4.0", glibcxx=30)
    chosen, why = cc.choose_cxx({"PATH": str(bin_dir)}, loaded=30)
    assert chosen is None
    assert f"Inductor's default g++ ({gxx}) is compatible" in why


def test_an_explicit_cxx_is_respected(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    _fake_compiler(bin_dir, "c++", version="11.4.0", glibcxx=30)
    chosen, why = cc.choose_cxx({"PATH": str(bin_dir), "CXX": "/opt/x/g++"}, loaded=30)
    assert chosen == "/opt/x/g++"
    assert "set by the caller" in why


def test_nothing_compatible_falls_back_to_the_system_compiler_or_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_dir = tmp_path / "bin"
    _fake_compiler(bin_dir, "g++", version="15.3.0", glibcxx=32)
    system = _fake_compiler(tmp_path / "sys", "c++", version="11.4.0", glibcxx=30)
    monkeypatch.setattr(cc, "SYSTEM_CXX", str(system))
    chosen, why = cc.choose_cxx({"PATH": str(bin_dir)}, loaded=10)
    assert chosen == str(system)
    assert "(fallback)" in why
    monkeypatch.setattr(cc, "SYSTEM_CXX", str(tmp_path / "absent"))
    chosen, why = cc.choose_cxx({"PATH": str(bin_dir)}, loaded=10)
    # /usr/bin/g++, if present, is a candidate too, but no real libstdc++ ends at 3.4.10.
    assert chosen is None
    assert "no compiler fits" in why


_PROBE = textwrap.dedent("""
    import json, os, sys
    from chess_anti_engine import compile_cache as cc
    inductor_first = sys.argv[1] == "inductor-first"
    if inductor_first:
        import torch._inductor.config
    from pathlib import Path
    why = cc.configure_shared_compile_cache(cache_dir=Path(sys.argv[2]))
    import torch._inductor.config as config
    from torch._inductor.cpp_builder import get_cpp_compiler
    lib = cc.loaded_libstdcxx()
    used = get_cpp_compiler()
    print(json.dumps({
        "why": why, "cxx": os.environ.get("CXX"), "inductor": used,
        "inductor_needs": cc.compiler_glibcxx(used)[0],
        "loaded": None if lib is None else cc.max_glibcxx(lib),
    }))
""")


@linux_only
@pytest.mark.parametrize("order", ["pin-first", "inductor-first"])
def test_a_process_with_a_too_new_gxx_first_on_path_compiles_with_a_compatible_one(
    tmp_path: Path, order: str,
) -> None:
    """The consumer's own view: the compiler Inductor's `get_cpp_compiler`
    returns, whether ``torch._inductor.config`` was imported before the pin
    (it reads CXX once, at import) or after."""
    if not os.access(cc.SYSTEM_CXX, os.X_OK):
        pytest.skip(f"no {cc.SYSTEM_CXX}")
    import json

    bin_dir = tmp_path / "bin"
    too_new = _fake_compiler(bin_dir, "g++", version="99.0.0", glibcxx=99)
    env = {k: v for k, v in os.environ.items() if k != "CXX"}
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', os.defpath)}"
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    child_env = gpu_free_env(env)
    child_env.pop("CXX", None)  # gpu_free_env carries the suite's CXX pin
    done = subprocess.run(
        [sys.executable, "-c", _PROBE, order, str(tmp_path / "cache")],
        capture_output=True, text=True, env=child_env, cwd=str(tmp_path),
        timeout=300, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert got["inductor"] != str(too_new), got
    assert got["inductor"] == got["cxx"], got
    assert got["loaded"] is not None, got
    assert got["inductor_needs"] is not None, got
    assert got["inductor_needs"] <= got["loaded"], got
    assert f"rejected {too_new} (GCC 99.0.0, libstdc++ to GLIBCXX_3.4.99)" in got["why"], got

