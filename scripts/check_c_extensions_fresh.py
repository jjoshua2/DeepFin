#!/usr/bin/env python3
"""Fail when in-place C extensions are missing or older than their sources.

With ``--check-symbols`` (``scripts/train.sh`` passes it) the extensions are
also imported and every required symbol and the ``_mcts_tree`` ABI checked.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExtensionSpec:
    module: str
    dependencies: tuple[str, ...]
    # OPTIONAL: no production code imports it yet, so a checkout that has not
    # rebuilt since it was added must still pass. Present-but-stale is still
    # an error; only "missing" is allowed.
    optional: bool = False


# setup.py is a compile input, not merely packaging metadata: it owns extension
# macro sets, native/LTO flags and which translation units receive them. A
# setup-only change can therefore change the binary while leaving every C/header
# mtime untouched. Keep it in every extension's freshness dependency set.
_SETUP_DEP = "setup.py"

EXTENSION_SPECS: tuple[ExtensionSpec, ...] = (
    ExtensionSpec(
        "chess_anti_engine.encoding._features_ext",
        (
            _SETUP_DEP,
            "chess_anti_engine/encoding/_features_ext.c",
            "chess_anti_engine/encoding/_features_impl.h",
            "chess_anti_engine/encoding/_bitboard_planes_impl.h",
            # This extension is built WITHOUT DEEPFIN_FAST_SLIDERS, so the
            # preprocessor never actually opens the slider header. It is listed
            # anyway because this list mirrors the textual include graph (that
            # is what the coverage test walks, and what keeps a missing entry
            # from hiding): the cost of the extra edge is one unnecessary
            # rebuild, and the cost of omitting it would be a silent stale .so
            # the day someone does give this extension the macros.
            "chess_anti_engine/encoding/_slider_attacks_impl.h",
        ),
    ),
    ExtensionSpec(
        "chess_anti_engine.encoding._lc0_ext",
        (
            _SETUP_DEP,
            "chess_anti_engine/encoding/_lc0_ext.c",
            "chess_anti_engine/encoding/_cboard_impl.h",
            "chess_anti_engine/encoding/_features_impl.h",
            "chess_anti_engine/encoding/_bitboard_planes_impl.h",
            "chess_anti_engine/encoding/_slider_attacks_impl.h",
        ),
    ),
    ExtensionSpec(
        "chess_anti_engine.encoding._perft_ext",
        (
            _SETUP_DEP,
            "chess_anti_engine/encoding/_perft_ext.c",
            "chess_anti_engine/encoding/_cboard_impl.h",
            "chess_anti_engine/encoding/_bitboard_planes_impl.h",
            "chess_anti_engine/encoding/_slider_attacks_impl.h",
        ),
    ),
    ExtensionSpec(
        "chess_anti_engine.mcts._mcts_tree",
        (
            _SETUP_DEP,
            "chess_anti_engine/mcts/_mcts_tree.c",
            "chess_anti_engine/mcts/_position_dag.h",
            "chess_anti_engine/mcts/_value_provider.h",
            "chess_anti_engine/mcts/_search_terminal.h",
            "chess_anti_engine/encoding/_cboard_impl.h",
            "chess_anti_engine/encoding/_features_impl.h",
            "chess_anti_engine/encoding/_packed_row_impl.h",
            "chess_anti_engine/encoding/_bitboard_planes_impl.h",
            "chess_anti_engine/encoding/_slider_attacks_impl.h",
        ),
    ),
    ExtensionSpec(
        "chess_anti_engine.nnue._nnue_ext",
        (
            _SETUP_DEP,
            "chess_anti_engine/nnue/_nnue_ext.c",
            "chess_anti_engine/nnue/_nnue_impl.h",
            "chess_anti_engine/nnue/_nnue_provider.h",
            "chess_anti_engine/nnue/_nnue_state.h",
            "chess_anti_engine/nnue/_fastq_see.h",
            "chess_anti_engine/nnue/_fastq_certificate.h",
            "chess_anti_engine/nnue/_fastq_search.h",
            "chess_anti_engine/nnue/_arm_providers.h",
            "chess_anti_engine/nnue/_nnue_dag_store.h",
            "chess_anti_engine/nnue/_nnue_dag_api.h",
            "chess_anti_engine/mcts/_position_dag.h",
            "chess_anti_engine/mcts/_value_provider.h",
            "chess_anti_engine/mcts/_check_resolver.h",
            "chess_anti_engine/mcts/_search_terminal.h",
            "chess_anti_engine/encoding/_cboard_impl.h",
            # Reached through _cboard_impl.h, not included directly — the
            # freshness question is what the OBJECT was compiled from, so the
            # graph is transitive and the list has to be too.
            "chess_anti_engine/encoding/_bitboard_planes_impl.h",
            "chess_anti_engine/encoding/_slider_attacks_impl.h",
        ),
    ),
    # Syzygy prober (vendored Fathom). Two translation units: _tb_ext.c (the
    # Python glue; only it is walked by the include-coverage test) and
    # _tb_fathom.c, which includes the unmodified Fathom sources -- so the
    # second unit and everything it pulls in are listed by hand. tbconfig.h is
    # reached through an angle-bracket include the walker does not follow.
    ExtensionSpec(
        "chess_anti_engine.tb._tb_ext",
        (
            _SETUP_DEP,
            "chess_anti_engine/tb/_tb_ext.c",
            "chess_anti_engine/tb/_tb_fathom.c",
            "chess_anti_engine/tb/_tb_fathom.h",
            "chess_anti_engine/tb/fathom/src/tbprobe.c",
            "chess_anti_engine/tb/fathom/src/tbprobe.h",
            "chess_anti_engine/tb/fathom/src/tbchess.c",
            "chess_anti_engine/tb/fathom/src/tbconfig.h",
            "chess_anti_engine/tb/fathom/src/stdendian.h",
            "chess_anti_engine/encoding/_cboard_impl.h",
            "chess_anti_engine/encoding/_bitboard_planes_impl.h",
            "chess_anti_engine/encoding/_slider_attacks_impl.h",
        ),
        optional=True,  # until a production call site imports it
    ),
)


def _module_base(root: Path, module: str) -> Path:
    return root.joinpath(*module.split("."))


def _extension_outputs(root: Path, module: str) -> list[Path]:
    base = _module_base(root, module)
    return [base.with_name(base.name + suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES]


def _first_existing(paths: list[Path]) -> Path | None:
    return next((path for path in paths if path.exists()), None)


def _gcc_major(path: Path) -> int | None:
    match = re.search(rb"GCC: [^\x00\r\n]*?(\d+)\.\d+", path.read_bytes())
    return int(match.group(1)) if match is not None else None


class _ElfFormatError(ValueError):
    """The file is not a well-formed ELF image this reader can trust."""


def _elf_section(data: bytes, name: str) -> bytes | None:
    """Return the contents of ELF section ``name``, or None if it is absent.

    A deliberately small reader (section headers + the section-name string
    table only) so the production gate does not need binutils or pyelftools.
    Every offset is bounds-checked against the file before it is used, and any
    malformed header raises ``_ElfFormatError`` -- a corrupt or truncated file
    is a clean rejection, never a traceback out of the startup gate.
    """
    if len(data) < 0x34 or data[:4] != b"\x7fELF":
        raise _ElfFormatError("not an ELF file")
    elf_class, elf_data = data[4], data[5]
    if elf_class not in (1, 2) or elf_data not in (1, 2):
        raise _ElfFormatError(f"unknown ELF class/data bytes {elf_class}/{elf_data}")
    end = "<" if elf_data == 1 else ">"
    try:
        if elf_class == 2:
            if len(data) < 0x40:
                raise _ElfFormatError("truncated ELF header")
            shoff = struct.unpack_from(end + "Q", data, 0x28)[0]
            shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", data, 0x3A)
            header = end + "IIQQQQIIQQ"
        else:
            shoff = struct.unpack_from(end + "I", data, 0x20)[0]
            shentsize, shnum, shstrndx = struct.unpack_from(end + "HHH", data, 0x2E)
            header = end + "IIIIIIIIII"
        header_size = struct.calcsize(header)
        if shoff == 0 or shnum == 0:
            raise _ElfFormatError("no section header table")
        if shentsize < header_size:
            raise _ElfFormatError(f"section header entry size {shentsize} < {header_size}")
        if shstrndx >= shnum:
            raise _ElfFormatError(f"section-name table index {shstrndx} >= {shnum}")
        if shoff + (shnum - 1) * shentsize + header_size > len(data):
            raise _ElfFormatError("section header table runs past end of file")

        def section_bytes(sec: tuple[int, ...]) -> bytes:
            offset, size = sec[4], sec[5]
            if offset + size > len(data):
                raise _ElfFormatError("section runs past end of file")
            return data[offset:offset + size]

        sections = [
            struct.unpack_from(header, data, shoff + i * shentsize) for i in range(shnum)
        ]
        # Fields: name, type, flags, addr, offset, size, ...
        names = section_bytes(sections[shstrndx])
        wanted = name.encode()
        for sec in sections:
            start = sec[0]
            if start >= len(names):
                continue
            stop = names.find(b"\x00", start)
            if stop < 0:
                stop = len(names)
            if names[start:stop] == wanted:
                return section_bytes(sec)
    except (struct.error, OverflowError) as exc:
        raise _ElfFormatError(f"malformed ELF headers: {exc}") from exc
    return None


# A -march value that names the ISA baseline rather than the build host. The
# portable build pins -march=x86-64 explicitly (setup.py), and distro GCCs may
# default to a -v2/-v3 level; neither is the host tuning production relies on.
_GENERIC_MARCH = frozenset({"x86-64", "x86-64-v2", "x86-64-v3", "x86-64-v4"})


def production_recipe_problem(path: Path) -> str | None:
    """Why ``path`` fails the production recipe gate, or None if it passes.

    What passes is a NON-BASELINE -march RECORDED WITH LTO -- not, strictly,
    "native": an explicit ``-march=haswell`` with recorded switches passes by
    design. The gate exists to catch the portable build (setup.py pins
    ``-march=x86-64``) or a distro ``x86-64-vN`` default reaching production.

    ⚑ The evidence is the ``.GCC.command.line`` SECTION, never a byte search of
    the file. With ``-g`` every object carries DWARF producer strings, and a
    plain portable LTO build's LTO-translation producer reads
    ``GNU GIMPLE ... -march=x86-64 ... -fltrans`` -- so "-march=" and "-fltrans"
    both occur in a build that is neither native nor recorded. (The deployed
    native build's GIMPLE producer ALSO says -march=x86-64: the ltrans stage
    records its own default and carries the real ISA as per-function target
    options, so producer strings cannot discriminate in either direction.)

    The section exists only under -frecord-gcc-switches, which setup.py adds
    only when CAE_EXT_NATIVE and CAE_EXT_LTO are both set. The GCC driver
    expands -march=native before cc1 records it (e.g. ``-march=znver3`` plus
    explicit ``-m`` ISA flags and ``--param=l1-cache-size=...``), and when the
    same command line repeats -march the driver keeps only the last, so the
    LAST recorded -march is the effective one.

    Unknown-CPU fallback (why a newer-than-GCC host is not falsely rejected):
    GCC 15's ``host_detect_local_cpu`` (gcc/config/i386/driver-i386.cc) never
    substitutes an ``x86-64-vN`` level. An unrecognised Intel model is mapped
    to the nearest named core by feature probing (skylake-avx512, alderlake,
    haswell, ...); an unrecognised vendor/family falls to ``core2`` /
    ``nocona`` with every detected ISA flag appended explicitly. Plain
    ``x86-64`` is chosen only for a 64-bit CPU without SSSE3 *and* SSE3 (an
    emulator), where native and baseline are the same code anyway.

    The LTO-translation marker (-fltrans in a GNU GIMPLE producer) is kept as
    proof the link actually ran LTO code generation.
    """
    data = path.read_bytes()
    try:
        section = _elf_section(data, ".GCC.command.line")
    except _ElfFormatError as exc:
        return f"unreadable ELF ({exc})"
    if section is None:
        return "no .GCC.command.line section (not built with -frecord-gcc-switches)"
    lines = [raw.decode("utf-8", "replace") for raw in section.split(b"\x00") if raw.strip()]
    if not lines:
        return "empty .GCC.command.line section"
    for line in lines:
        tokens = line.split()
        marches = [tok.split("=", 1)[1] for tok in tokens if tok.startswith("-march=")]
        if not marches:
            return f"recorded command line has no -march=: {line[:120]!r}"
        if marches[-1] in _GENERIC_MARCH:
            return f"recorded -march={marches[-1]} is a generic ISA baseline, not a host-tuned build"
        # A link-time record (GNU GIMPLE ... -fltrans) is LTO evidence too; it
        # appears when the recording switch also reaches the link step.
        if not any(tok in ("-flto", "-fltrans") or tok.startswith("-flto=") for tok in tokens):
            return "recorded command line has no -flto"
    if not re.search(rb"GNU GIMPLE [^\x00]*-fltrans", data):
        return "no LTO translation (-fltrans) producer record"
    return None


# --- build records: what each built file was compiled FROM ---------------------
# ⚑ The ONE content check, shared by this launch gate (main) and the test suite's
# session start (tests/conftest.py). An mtime comparison cannot see a .so copied
# from another tree: the copy is NEWER than the sources (2026-12-01).


def _record_module(root: Path) -> Any:
    """chess_anti_engine/ext_build_record.py of ``root``, loaded by path (stdlib only)."""
    path = root / "chess_anti_engine" / "ext_build_record.py"
    spec = importlib.util.spec_from_file_location("_cae_fresh_ext_build_record", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolves annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def _enabled(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes"}  # setup.py's _env_enabled


def build_flag_problem(build_env: dict) -> str | None:
    """Why a recorded build environment is not one to test or run as production code.

    A sanitizer or unoptimised build changes timing, memory and, for ASan, what may be
    loaded at all. A PORTABLE build is not refused: it is setup.py's default, what CI
    and ``pip install -e .`` build, and the C semantics are the same (CI also tests
    the native PEXT arm). The production launch additionally demands the native+LTO
    recipe from the binary itself (``--require-production-recipe``)."""
    sanitizer = str(build_env.get("CAE_EXT_SANITIZE", "")).strip()
    if sanitizer:
        return f"built with CAE_EXT_SANITIZE={sanitizer!r} (a sanitizer build, not the production recipe)"
    # The compiler command carries flags too (CC="gcc -fsanitize=address"), and a
    # sanitizer runtime can come in at link time alone. A record lists only the
    # variables that were SET, so a record older than the LDFLAGS field reads as
    # "LDFLAGS unset" and is accepted (its .so and sources are still verified).
    for name in ("CC", "CFLAGS", "LDFLAGS"):
        odd = [flag for flag in str(build_env.get(name, "")).split() if _odd_build_flag(flag)]
        if odd:
            return f"built with {name} {' '.join(odd)} (not the production recipe)"
    return None


def _odd_build_flag(flag: str) -> bool:
    return (flag.startswith("-fsanitize") or flag in ("-O0", "-Og")
            or re.fullmatch(r"-l(?:a|t|ub|l|m|hwa)san|-static-lib(?:a|t|ub|l|hwa)san", flag) is not None)


def build_flavour(build_env: dict) -> str:
    native, lto = _enabled(build_env.get("CAE_EXT_NATIVE")), _enabled(build_env.get("CAE_EXT_LTO"))
    return "native+LTO" if native and lto else "native" if native else "portable+LTO" if lto else "portable"


def record_rows(root: Path) -> list[tuple[str, str | None, str]]:
    """(module, problem or None, flavour) for every extension BUILT under ``root``.

    A problem is: the build record is missing or unreadable (a copy made without
    it cannot be verified), the built file is not the one its record describes, a
    source's CONTENT differs from what was compiled, or the recorded build flags
    fail ``build_flag_problem``. A missing extension is not this check's business."""
    record = _record_module(root)
    rows: list[tuple[str, str | None, str]] = []
    for spec in EXTENSION_SPECS:
        built = _first_existing(_extension_outputs(root, spec.module))
        if built is None:
            continue
        result = record.check_record(built, root=root, inputs=spec.dependencies)
        if result.verdict != "ok":
            rows.append((spec.module, f"{spec.module}: {result.detail}", "?"))
            continue
        try:
            build_env = dict(json.loads(record.record_path(built).read_text(encoding="utf-8")).get("build_env") or {})
        except (OSError, ValueError, TypeError) as exc:
            rows.append((spec.module, f"{spec.module}: unreadable build record ({exc})", "?"))
            continue
        problem = build_flag_problem(build_env)
        rows.append((spec.module, f"{spec.module}: {problem}" if problem else None, build_flavour(build_env)))
    return rows


def record_issues(root: Path) -> list[str]:
    return [problem for _module, problem, _flavour in record_rows(root) if problem]


def check_extensions(
    root: Path,
    *,
    min_gcc_major: int | None = None,
    require_production_recipe: bool = False,
    require_build_records: bool = False,
) -> list[str]:
    """Return actionable freshness problems for in-place C extensions.

    ``require_build_records`` adds the content check (``record_issues``) on top of
    the mtime one; it only ever refuses more. The launch gate (``main``) sets it."""
    issues: list[str] = record_issues(root) if require_build_records else []
    for spec in EXTENSION_SPECS:
        output = _first_existing(_extension_outputs(root, spec.module))
        if output is None:
            if not spec.optional:
                issues.append(f"{spec.module} is missing")
            continue
        if min_gcc_major is not None:
            compiler_major = _gcc_major(output)
            if compiler_major is None:
                issues.append(f"{spec.module} has no detectable GCC compiler identity")
            elif compiler_major < int(min_gcc_major):
                issues.append(
                    f"{spec.module} was built with GCC {compiler_major}; "
                    f"production requires GCC >= {int(min_gcc_major)}",
                )
        if require_production_recipe:
            problem = production_recipe_problem(output)
            if problem is not None:
                issues.append(
                    f"{spec.module} does not record the native+LTO production recipe: {problem}",
                )
        output_mtime = output.stat().st_mtime_ns
        for dep_rel in spec.dependencies:
            dep = root / dep_rel
            if not dep.exists():
                issues.append(f"{spec.module} dependency is missing: {dep_rel}")
                continue
            if dep.stat().st_mtime_ns > output_mtime:
                issues.append(f"{spec.module} is older than {dep_rel}")
    return issues


def absent_optional_extensions(root: Path) -> list[str]:
    """Optional extensions with no built output (not a failure, but not 'present')."""
    return [
        spec.module for spec in EXTENSION_SPECS
        if spec.optional and _first_existing(_extension_outputs(root, spec.module)) is None
    ]


_SYMBOL_PROBE = (
    "import json\n"
    "from chess_anti_engine.ext_check import extension_problems\n"
    "print(json.dumps(extension_problems()))\n"
)


def symbol_problems(root: Path, *, python: str | None = None, timeout_s: float = 300.0) -> list[str]:
    """Import + required-symbol + ABI problems of the extensions under ``root``.

    Runs ``chess_anti_engine.ext_check.extension_problems`` (the check the UCI
    startup gate, the worker and ``run.py`` share) in a child interpreter with
    ``root`` first on ``sys.path``, so it inspects the checkout being gated
    rather than whatever this process imported.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        proc = subprocess.run(
            [python or sys.executable, "-c", _SYMBOL_PROBE],
            cwd=root, env=env, capture_output=True, text=True, timeout=timeout_s, check=False,
        )
    except subprocess.TimeoutExpired:
        return [f"symbol/ABI check timed out after {timeout_s:.0f}s"]
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if proc.returncode != 0 or not lines:
        tail = " | ".join(proc.stderr.strip().splitlines()[-3:])
        return [f"symbol/ABI check could not run (exit {proc.returncode}): {tail}"]
    try:
        problems = json.loads(lines[-1])
    except json.JSONDecodeError:
        return [f"symbol/ABI check printed no result: {lines[-1][:200]}"]
    return [str(p) for p in problems]


# The pinned live deployment (CLAUDE.md): running runtimes pin its .so files by
# hash, so nothing may be rebuilt there; the gate and pytest both say so.
LIVE_CHECKOUT = Path.home() / "projects" / "chess"
_LIVE_BRANCH_PREFIX = "refs/heads/ops/live-"


def is_live_checkout(root: Path, live_checkout: Path | None = None) -> bool:
    """The live checkout's path, or any checkout on an ``ops/live-*`` branch, read from
    its HEAD file only (no git command, no lock file touched)."""
    try:
        if root.resolve() == (live_checkout or LIVE_CHECKOUT).resolve():
            return True
        dot_git = root / ".git"
        if dot_git.is_file():  # a worktree: "gitdir: <path>"
            line = dot_git.read_text(encoding="utf-8").strip()
            if not line.startswith("gitdir:"):
                return False
            gitdir = Path(line.split(":", 1)[1].strip())
            if not gitdir.is_absolute():  # git allows a path relative to the .git file
                gitdir = root / gitdir
            head = gitdir / "HEAD"
        else:
            head = dot_git / "HEAD"
        return head.read_text(encoding="utf-8").strip().startswith("ref: " + _LIVE_BRANCH_PREFIX)
    except OSError:
        return False


LIVE_REMEDY = (
    "This is the pinned LIVE checkout (its path or an ops/live-* branch): do NOT rebuild here; "
    "running runtimes pin these .so files by hash. Instead, launch from a deploy worktree where "
    "build_production_extensions.py compiled the extensions and wrote their build records, or "
    "verify the pinned .so sha256s against the deploy record before launching anything from here."
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root to inspect.")
    parser.add_argument("--quiet", action="store_true", help="Suppress success output.")
    parser.add_argument(
        "--min-gcc-major", type=int, default=None,
        help="Require every extension's ELF compiler identity to meet this GCC major.",
    )
    parser.add_argument(
        "--require-production-recipe", action="store_true",
        help=(
            "Require a .GCC.command.line record with -flto and a non-baseline "
            "-march (recorded with LTO), plus an LTO translation producer record."
        ),
    )
    parser.add_argument(
        "--check-symbols", action="store_true",
        help=(
            "Also import the extensions and require every symbol and the ABI "
            "that chess_anti_engine.ext_check lists (the UCI startup gate's check)."
        ),
    )
    args = parser.parse_args()

    root = args.root.resolve()
    issues = check_extensions(
        root,
        min_gcc_major=args.min_gcc_major,
        require_production_recipe=args.require_production_recipe,
        require_build_records=True,
    )
    if args.check_symbols and not any(issue.endswith(" is missing") for issue in issues):
        issues += symbol_problems(root)
    if issues:
        print("C extension freshness check failed:")
        for issue in issues:
            print(f"  - {issue}")
        if is_live_checkout(root):
            print(LIVE_REMEDY)
            return 1
        print("Run: python3 scripts/build_production_extensions.py")
        if any("build record" in issue for issue in issues):
            print("  It compiles every extension here and writes the build record beside each one; a .so "
                  "copied from another checkout (including the live one) has no record and is refused.")
        return 1
    if not args.quiet:
        absent = absent_optional_extensions(root)
        if absent:
            print(
                "Required C extensions are present and up to date; "
                f"optional extension(s) not built: {', '.join(absent)}.",
            )
        else:
            print("C extensions are present and up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
