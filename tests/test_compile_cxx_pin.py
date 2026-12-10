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


def _fake_compiler(bin_dir: Path, name: str, *, version: str, glibcxx: int,
                   lib_known: bool = True, clang: bool = False) -> Path:
    """A compiler stub answering the questions `compiler_glibcxx` asks; its
    "libstdc++" defines GLIBCXX_3.4.0 .. GLIBCXX_3.4.<glibcxx>. ``lib_known``
    False answers ``-print-file-name`` with the bare name (not found); a
    ``clang`` stub answers ``--version`` as clang does and rejects
    ``-dumpfullversion``."""
    lib = bin_dir.parent / f"lib-{name}" / "libstdc++.so.6"
    lib.parent.mkdir(parents=True, exist_ok=True)
    lib.write_bytes(b"\0".join(f"GLIBCXX_3.4.{n}".encode() for n in range(glibcxx + 1)))
    bin_dir.mkdir(parents=True, exist_ok=True)
    stub = bin_dir / name
    version_line = (f'echo "Ubuntu clang version {version}"' if clang
                    else f'echo "{name} (GCC) {version}"')
    dump = "exit 1" if clang else f"echo {version}"
    stub.write_text(textwrap.dedent(f"""\
        #!/bin/sh
        case "$1" in
          --version) {version_line} ;;
          -dumpfullversion) {dump} ;;
          -print-file-name=libstdc++.so.6) echo {lib if lib_known else "libstdc++.so.6"} ;;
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


def test_a_system_compiler_measured_too_new_is_not_chosen_as_a_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1904 review case E: the default's libstdc++ is unknown and the process
    loads an older libstdc++ than every compiler. The system compiler was
    measured as too new, so CXX stays unset and the account says so."""
    bin_dir = tmp_path / "bin"
    _fake_compiler(bin_dir, "g++", version="15.3.0", glibcxx=32, lib_known=False)
    system = _fake_compiler(tmp_path / "sys", "c++", version="11.4.0", glibcxx=30)
    monkeypatch.setattr(cc, "SYSTEM_CXX", str(system))
    # /usr/bin/g++, if present, is a candidate too; no real libstdc++ ends at 3.4.10.
    chosen, why = cc.choose_cxx({"PATH": str(bin_dir)}, loaded=10)
    assert chosen is None
    assert "CXX left unset" in why
    expected = (f"rejected {bin_dir / 'g++'} (GCC 15.3.0, libstdc++ to unknown), "
                f"{system} (GCC 11.4.0, libstdc++ to GLIBCXX_3.4.30)")
    assert expected in why


def test_an_unreadable_loaded_libstdcxx_leaves_cxx_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1904 review case G: nothing can be checked, so nothing is picked unchecked."""
    bin_dir = tmp_path / "bin"
    _fake_compiler(bin_dir, "g++", version="15.3.0", glibcxx=32)
    system = _fake_compiler(tmp_path / "sys", "c++", version="11.4.0", glibcxx=30)
    monkeypatch.setattr(cc, "SYSTEM_CXX", str(system))
    chosen, why = cc.choose_cxx({"PATH": str(bin_dir)}, loaded=None)
    assert chosen is None
    assert "the loaded libstdc++ could not be read" in why


def test_a_clang_compiler_is_labelled_clang(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    clang = _fake_compiler(bin_dir, "g++", version="18.1.3", glibcxx=30, clang=True)
    needs, label = cc.compiler_glibcxx(str(clang))
    assert (needs, label) == (30, "clang 18.1.3")
    chosen, why = cc.choose_cxx({"PATH": str(bin_dir)}, loaded=30)
    assert chosen is None
    assert "(clang 18.1.3, libstdc++ to GLIBCXX_3.4.30;" in why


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



def test_the_engine_prints_the_compiler_account_after_uciok(tmp_path: Path) -> None:
    """UCI expects nothing on stdout before the reply to `uci`: the account
    comes once, right after the first `uciok` (no warm-up is waited for)."""
    import json

    import torch

    from chess_anti_engine.model import ModelConfig, build_model

    ck = tmp_path / "checkpoint_000001"
    ck.mkdir()
    arch = {"embed_dim": 16, "num_layers": 1, "num_heads": 2, "ffn_mult": 2.0,
            "input_extra_features": "v2_threats"}
    torch.manual_seed(0)
    model = build_model(ModelConfig(kind="transformer", embed_dim=16, num_layers=1, num_heads=2,
                                    ffn_mult=2.0, input_extra_features="v2_threats"))
    torch.save({"model": model.state_dict(), "step": 0}, ck / "trainer.pt")
    (tmp_path / "params.json").write_text(json.dumps({"model": "transformer", **arch}))
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    done = subprocess.run(
        [sys.executable, "-u", "-m", "chess_anti_engine.uci", "--checkpoint", str(ck),
         "--device", "cpu", "--compile-cache-dir", str(tmp_path / "cache")],
        input="uci\nuci\nquit\n", capture_output=True, text=True, env=gpu_free_env(env),
        cwd=str(tmp_path), timeout=300, check=False,
    )
    lines = done.stdout.splitlines()
    compile_lines = [i for i, ln in enumerate(lines) if ln.startswith("info string compile:")]
    uciok = [i for i, ln in enumerate(lines) if ln == "uciok"]
    assert len(uciok) == 2, done.stdout + done.stderr
    # Once, after the first uciok and before the second (the main thread prints
    # it straight after uciok; a build-thread line could only land in between).
    assert len(compile_lines) == 1, done.stdout
    assert uciok[0] < compile_lines[0] < uciok[1], done.stdout
