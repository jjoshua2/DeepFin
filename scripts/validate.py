#!/usr/bin/env python3
"""Run the same named validation suites locally and in CI.

Examples: python scripts/validate.py cpu; python scripts/validate.py lint
PEXT requires a separately built BMI2 extension set; this command never rebuilds.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
import importlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import hashlib
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import test_impact
else:
    # Direct script execution puts scripts/ on sys.path; package imports use the branch above.
    import test_impact  # pyright: ignore[reportImplicitRelativeImport]

ROOT = Path(__file__).resolve().parents[1]
# Path of a file listing, one per line, the test files tests/conftest.py deselects.
DESELECT_LIST_ENV = "CAE_DESELECT_LIST"
PEXT_TESTS = (
    "tests/test_slider_tables.py",
    "tests/test_perft.py",
    "tests/test_cboard_move_parity.py",
    "tests/test_cboard_terminal.py",
    "tests/test_check_resolver.py",
    "tests/test_fastq_see.py",
    "tests/test_fastq_search.py",
    "tests/test_qsearch_dag_parity.py",
    "tests/test_nnue_position_dag.py",
    "tests/test_fuzz_smoke.py",
    "tests/test_c_extension_freshness.py",
)
CAPPED_TESTS = (
    "tests/test_gen_random_selfplay_shards.py::test_generated_shard_loads_through_the_real_replay_buffer",
    "tests/test_gen_nnue_selfplay_shards.py::test_native_shard_loads_through_the_real_replay_buffer",
    "tests/test_pytest_thread_cap.py",
)
# The OS-thread join tests (chess_anti_engine/utils/thread_join.py). Meaningful
# only on CPython < 3.13, where Thread.join can return before the OS thread has
# run its thread-local destructors; the join-race CI leg runs them on 3.10 with
# the engine's minimal install plus the client extras the worker sites import
# (.github/join-race-py310-requirements.txt).
# The leg also runs two torch-free match_vs_uci tests that only 3.10 (production)
# can exercise for real: there asyncio's and concurrent.futures' TimeoutError are
# not the builtin, and a hung `go movetime` raises asyncio's (#1662 review).
JOIN_RACE_TESTS = (
    "tests/test_thread_join.py",
    "tests/test_thread_join_sites.py",
    "tests/test_uci_degrade_gaps.py::test_join_waits_until_the_os_thread_ran_its_tls_destructors",
    "tests/test_match_vs_uci_aborts_and_nodes.py::test_the_timeout_classes_include_asyncio_and_futures_by_identity",
    "tests/test_match_vs_uci_aborts_and_nodes.py::test_a_movetime_hang_is_bounded_by_python_chess_and_aborts_unscored",
)
# The engine without python-chess (#1831): CI's match-no-chess leg installs the
# core (`match`) set plus pytest -- python-chess really absent, not refused by an
# import hook -- and runs these. preflight refuses (fails) the suite where
# python-chess is importable: there the tests pass whether or not the engine
# needs it.
MATCH_NO_CHESS_TESTS = (
    "tests/test_uci_no_pychess.py",
    "tests/test_uci_tb_dropped_names.py",
    "tests/test_uci_match_install.py",
)
# What a pull request that changes only docs/experiments/*.md can break: the
# tests that read those records. CI runs this suite instead of capped + cpu for
# such a PR (.github/workflows/ci.yml, "Classify the change").
# tests/test_validation_runner.py fails when a test file mentions
# docs/experiments and is missing here.
RECORD_TESTS = (
    "tests/test_after_2175_record.py",
    "tests/test_beside_play_tool.py",
    "tests/test_bigger_net_stage1_record.py",
    "tests/test_catch_up_record.py",
    "tests/test_catch_up_tool.py",
    "tests/test_core_d2_short_horizon_metadata.py",
    "tests/test_core_k0_saved_endpoint_recovery.py",
    "tests/test_cost_of_net_shapes_record.py",
    "tests/test_early_nets_record.py",
    "tests/test_compiled_forward_clock_record.py",
    "tests/test_compiled_forward_record.py",
    "tests/test_fast_value_tool.py",
    "tests/test_faster_forward_record.py",
    "tests/test_grow_replay_record.py",
    "tests/test_hard_starts_extra_readings.py",
    "tests/test_hard_starts_replay_record.py",
    "tests/test_input_planes_tool.py",
    "tests/test_job_stays_card_test.py",
    "tests/test_late_second_showing_record.py",
    "tests/test_long_line_after_ls_record.py",
    "tests/test_long_line_bridge_3255_record.py",
    "tests/test_long_line_checks_record.py",
    "tests/test_long_line_faster_record.py",
    "tests/test_long_line_job_stays_record.py",
    "tests/test_long_line_whole_set_record.py",
    "tests/test_nets_side_by_side_record.py",
    "tests/test_optimizer_arms_tool.py",
    "tests/test_player_count_record.py",
    "tests/test_players_ahead_record.py",
    "tests/test_puct_vs_default_cell.py",
    "tests/test_no_absolute_home_paths.py",
    "tests/test_raised_net_route.py",
    "tests/test_recorded_pass_record.py",
    "tests/test_run_table_record.py",
    "tests/test_share_card_record.py",
    "tests/test_small_bt6_record.py",
    "tests/test_two_link_nets_record.py",
    "tests/test_two_link_nets_withdrawn.py",
    "tests/test_taught_mistakes.py",
    "tests/test_trainer_holds_record.py",
    "tests/test_uci_search_switches_cell.py",
    "tests/test_unit_link_record.py",
    "tests/test_validation_runner.py",
    "tests/test_verify_evidence_stamps.py",
    "tests/test_vn_record.py",
    "tests/test_vo_record.py",
    "tests/test_vp_record.py",
    "tests/test_wide_flat_record.py",
    "tests/test_width_cost_record.py",
)
# Slow test files that a pull request runs only when it touches them directly:
# when it changes the file itself, or a source file the test imports or names, a package
# those imports execute, or what its conftest.py imports
# (scripts/test_impact.py impact_deselection). Otherwise they run on main only,
# in the full suite of every push, and a break they alone would catch shows up
# there after the merge. A pull request whose change the impact map cannot follow
# runs everything, these included. Picked on 2026-12-03 from
# tests/ci_file_durations.json and CI history: together about 1,400 test seconds,
# none of them failed in any of the 72 pull request runs with a failing test file
# between 2026-11-13 and 2026-12-02, and a pull request touched one directly in 92
# of 240 merges since 2026-11-18. Add a file only with that kind of record.
MAIN_ONLY_TESTS = (
    "tests/test_gpu_gate_take_effect.py",
    "tests/test_pucv_pool_compact_forward.py",
    "tests/test_simple_rl_collect_game_resume.py",
    "tests/test_simple_rl_resume.py",
    "tests/test_simple_rl_sibling.py",
    "tests/test_simple_rl_snapshots_arms.py",
    "tests/test_uci_degrade_gaps_subprocess.py",
    "tests/test_uci_final_info_matches_bestmove.py",
    "tests/test_uci_quit_blocked_stdout.py",
    "tests/test_uci_selfcheck.py",
)
# Per-file test seconds measured in CI, by phase; scripts/ci_file_durations.py
# regenerates it from the junit reports. It only balances the shards: a file it
# does not list is still assigned (at the median), so a stale file cannot drop a test.
SHARD_DURATIONS = "tests/ci_file_durations.json"
# One xdist second costs this much wall time next to one serial-phase second.
XDIST_WEIGHT = 0.25
# A pull request's scoped suite gets one more shard (at most MAX_SHARDS) only while that shortens the
# predicted longest shard by more than a shard's set-up costs, and none once the longest fits the target:
# fewer jobs queue less behind other runs for the plan's concurrent-job limit. The full suite always gets
# MAX_SHARDS.
MAX_SHARDS = 10
SCOPED_SHARD_TARGET_SECONDS = 180.0
# From a shard's start to its first pytest: checkout, install, build and the plan (33 to 70 s in CI, 2026-12-21).
SHARD_SETUP_SECONDS = 55.0
THREAD_VARS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
)


def suite_command(suite: str) -> list[str]:
    if suite == "lint":
        return ["bash", "scripts/lint.sh"]
    paths = {"pext": PEXT_TESTS, "capped": CAPPED_TESTS, "join-race": JOIN_RACE_TESTS,
             "match-no-chess": MATCH_NO_CHESS_TESTS, "records": RECORD_TESTS}.get(suite, ())
    return [sys.executable, "-m", "pytest", "-m", "not slow", "--tb=short", "--durations=20", *paths]


def parallel_args(suite: str, workers: str) -> list[str]:
    """pytest-xdist arguments for the full CPU suite.

    Only the ``cpu`` suite is spread across processes: ``capped`` and ``pext``
    are short and ``capped`` exists to observe one process's thread setting.
    ``loadfile`` keeps every test of a file in one worker, so module-scoped
    fixtures and file-local shared state behave as they do serially.
    """
    if suite != "cpu" or workers == "1":
        return []
    return ["-n", workers, "--dist", "loadfile"]


def split_serial_phase(command: list[str]) -> tuple[list[str], list[str]]:
    """Split a pytest command into its xdist phase and its one-process phase.

    Tests marked ``serial`` read process-wide state (live threads, the SIGALRM
    handler) or assume an unloaded host, so they run afterwards in one process.
    """
    marker = command.index("-m", 3) + 1
    parallel, serial = list(command), list(command)
    parallel[marker] = f"({command[marker]}) and not serial"
    serial[marker] = f"({command[marker]}) and serial"
    return parallel, serial


def parse_shard(text: str) -> tuple[int, int]:
    """``K/N`` as ``(K, N)`` with ``1 <= K <= N``; anything else is a ValueError."""
    match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", text)
    if match is None or int(match[1]) > int(match[2]):
        raise ValueError(f"--shard must be K/N with 1 <= K <= N, got {text!r}")
    return int(match[1]), int(match[2])


def shard_universe(root: Path) -> list[str]:
    """Every file pytest collects under ``tests/`` (its default ``python_files``)."""
    tests = root / "tests"
    found = {*tests.rglob("test_*.py"), *tests.rglob("*_test.py")}
    return sorted(path.relative_to(root).as_posix() for path in found if path.is_file())


def shard_cost(serial: float, xdist: float, xdist_max: float) -> float:
    """Predicted wall seconds of one shard's tests.

    The serial phase is one process, so its seconds add up. The xdist phase
    spreads files over workers but ``--dist loadfile`` keeps a file on one
    worker, so it cannot finish before its longest file does.
    """
    return serial + max(xdist_max, xdist * XDIST_WEIGHT)


def assign_shards(files: Iterable[str], durations: Mapping[str, Mapping[str, float]], count: int) -> list[list[str]]:
    """Partition ``files`` into ``count`` shards of balanced predicted wall time.

    Deterministic greedy packing: longest file first, each into the shard whose
    cost after taking it is lowest (ties to the lowest shard). The partition is
    over ``files`` — the files on disk — never over the timings: a file with no
    timing gets the median as serial-phase seconds, the phase that is not
    spread over workers.
    """
    serial, xdist = durations.get("serial", {}), durations.get("xdist", {})
    known = [float(value) for value in (*serial.values(), *xdist.values())]
    median = statistics.median(known) if known else 1.0
    timed: list[tuple[float, float, str]] = []
    for name in sorted(set(files)):
        in_serial, in_xdist = float(serial.get(name, 0.0)), float(xdist.get(name, 0.0))
        if name not in serial and name not in xdist:
            in_serial = median
        timed.append((in_serial, in_xdist, name))
    timed.sort(key=lambda item: (-(item[0] + item[1]), item[2]))
    shards: list[list[str]] = [[] for _ in range(count)]
    loads = [(0.0, 0.0, 0.0)] * count
    for in_serial, in_xdist, name in timed:
        after = [(load[0] + in_serial, load[1] + in_xdist, max(load[2], in_xdist)) for load in loads]
        best = min(range(count), key=lambda index: (shard_cost(*after[index]), index))
        loads[best] = after[best]
        shards[best].append(name)
    return [sorted(shard) for shard in shards]


def shard_durations(root: Path) -> Mapping[str, Mapping[str, float]]:
    try:
        durations = json.loads((root / SHARD_DURATIONS).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot read {SHARD_DURATIONS}: {exc}") from exc
    if not isinstance(durations, dict):
        raise RuntimeError(f"cannot read {SHARD_DURATIONS}: not a JSON object")
    return durations


def shard_files(root: Path, index: int, count: int, universe: list[str] | None = None) -> list[str]:
    """The test files of shard ``index`` (1-based) of ``count``, over ``universe`` (default: every test file)."""
    files = shard_universe(root) if universe is None else universe
    try:
        return assign_shards(files, shard_durations(root), count)[index - 1]
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"cannot read {SHARD_DURATIONS}: {exc}") from exc


def plan_shard_count(files: list[str], durations: Mapping[str, Mapping[str, float]], scoped: bool,
                     max_shards: int = MAX_SHARDS, target: float = SCOPED_SHARD_TARGET_SECONDS,
                     setup: float = SHARD_SETUP_SECONDS) -> int:
    """How many parallel jobs to split ``files`` over.

    The full suite (``scoped`` false) always uses ``max_shards``. A scoped suite
    uses the count with the lowest ``longest shard + setup * count`` (the fewest
    on a tie), looking no further than the first count whose predicted longest
    shard is at most ``target`` seconds; never more shards than files, and at
    least one. So one file longer than ``target`` does not ask for every shard.
    """
    if not scoped:
        return max_shards
    serial, xdist = durations.get("serial", {}), durations.get("xdist", {})
    known = [float(value) for value in (*serial.values(), *xdist.values())]
    median = statistics.median(known) if known else 1.0
    costs: list[float] = []  # of 1, 2, ... shards
    for count in range(1, max(1, min(max_shards, len(files))) + 1):
        loads = []
        for shard in assign_shards(files, durations, count):
            in_serial = [float(serial.get(name, 0.0)) if name in serial or name in xdist else median
                         for name in shard]
            in_xdist = [float(xdist.get(name, 0.0)) for name in shard]
            loads.append(shard_cost(sum(in_serial), sum(in_xdist), max(in_xdist, default=0.0)))
        costs.append(max(loads) + setup * count)
        if max(loads) <= target:
            break
    return costs.index(min(costs)) + 1


def scope_digest(files: Iterable[str]) -> str:
    """A short fingerprint of a test-file selection, so every shard can prove it planned the same one."""
    return hashlib.sha256("".join(f"{name}\n" for name in sorted(files)).encode("utf-8")).hexdigest()[:16]


def shard_exit_code(codes: list[int], any_selected: bool) -> int:
    """Exit code of a sharded run from its pytest processes' codes, in launch order.

    pytest exits 5 when it selected no test. In a shard that says nothing about
    a lost test: both phases get the same explicit paths and complementary
    marker expressions, so every test pytest can select runs in exactly one of
    them, and a phase is empty whenever none of the shard's tests is of its
    kind. What a file holds is known only to pytest (a file may define no test,
    only slow ones, or skip itself at import), so no expectation is derived
    from file names. An empty phase passes when another phase ran tests. A
    shard that ran no test at all passes only when change scoping deselected
    every one of its files.
    """
    ran = [code for code in codes if code != 5]
    if ran:
        if len(ran) < len(codes):
            print("a phase selected no test in this shard; the other phase ran its tests", flush=True)
        return next((code for code in ran if code), 0)
    if any_selected:
        print("no test ran in this shard although it has selected test files", flush=True)
        return 5
    print("change scoping deselected every test file of this shard", flush=True)
    return 0


# Change-scoped selection of script-only test files. Any doubt runs everything:
# an unmappable or unsafe changed path, a git failure, or no pull request at all.
_SCRIPT_FILE = re.compile(r"scripts/([\w-]+)\.(?:py|sh)")
_TEST_FILE = re.compile(r"tests/(test_\w*)\.py")
# `scripts.X` (imports, importlib strings, `-m`), a `X.py`/`X.sh` file name in
# any spelling of its path, and the bare imports a script run by filename uses.
_SCRIPT_REF = re.compile(
    r"\bscripts\.(\w+)|([\w-]+)\.(?:py|sh)\b|^[ \t]*(?:from[ \t]+\.?|import[ \t]+)(\w+)(?![\w.])", re.MULTILINE,
)
_SCRIPTS_FROM_IMPORT = re.compile(r"\bfrom\s+scripts\s+import\s+(\([^)]*\)|[^\n]*)")
_TESTS_FROM_IMPORT = re.compile(r"\bfrom\s+(?:tests|\.)\s+import\s+(\([^)]*\)|[^\n]*)")
# Any quoted name: catches dynamic imports such as import_module("scripts." + NAME).
# It only adds dependency edges, never makes a file script-only.
_QUOTED_NAME = re.compile(r"[\"']([\w-]+)[\"']")
_TEST_REF = re.compile(r"\b(?:tests\.|from\s+\.)(test_\w+)|\b(test_\w+)\.py\b")
_PACKAGE_REF = re.compile(r"\bchess_anti_engine\b")
# A test that reads docs/, tests/ or scans scripts/ depends on files no
# reference names, so it is never treated as script-only.
_TREE_READ = re.compile(
    r"[\"'](?:docs|tests)[\"']|\bdocs/|\btests/(?!test_\w*\.py)"
    r"|[\"']scripts[\"']\s*\)?\s*\.\s*(?:r?glob|iterdir)\(|(?:glob|listdir|walk|scandir)\(\s*[\"'][^\"']*scripts"
)


def _script_refs(text: str) -> set[str]:
    refs = {name for match in _SCRIPT_REF.finditer(text) for name in match.groups() if name}
    for match in _SCRIPTS_FROM_IMPORT.finditer(text):
        refs.update(re.findall(r"\w+", match.group(1)))
    return refs


def _test_refs(text: str) -> set[str]:
    refs = {name for match in _TEST_REF.finditer(text) for name in match.groups() if name}
    for match in _TESTS_FROM_IMPORT.finditer(text):
        refs.update(re.findall(r"\w+", match.group(1)))
    return refs


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def script_test_deselection(
    changed: Iterable[str], root: Path, read: Callable[[Path], str] = _read_text,
) -> tuple[frozenset[str] | None, str]:
    """Script-only test files (``tests/test_*.py``) the change set cannot affect.

    Returns ``(None, reason)`` when scoping is not permitted, so everything runs.
    A script-only file references an existing ``scripts/`` module and never
    mentions ``chess_anti_engine``. Scoping is permitted only when every changed
    path is under ``scripts/`` (as a top-level ``.py``/``.sh`` module), is a
    ``tests/test_*.py`` file, is under ``docs/`` or is a top-level ``*.md``;
    anything else may reach every test, and so does a change to this file,
    which must not judge its own edit. A file is affected when it, or any
    script or test file it references transitively, changed.
    """
    paths = {path.strip().replace("\\", "/") for path in changed if path.strip()}
    if not paths:
        return None, "no changed files"
    seeds: set[str] = set()
    for path in sorted(paths):
        if path == "scripts/validate.py":
            return None, f"{path} defines this rule"
        if path.startswith("docs/") or ("/" not in path and path.endswith(".md")):
            continue
        if match := _TEST_FILE.fullmatch(path):
            seeds.add(f"t:{match[1]}")
        elif path.startswith("scripts/"):
            match = _SCRIPT_FILE.fullmatch(path)
            if match is None or match[1] == "__init__":
                return None, f"cannot map {path} to a script module"
            seeds.add(f"s:{match[1]}")
        else:
            return None, f"{path} may affect any test"
    try:
        scripts = sorted(path for path in (root / "scripts").iterdir()
                         if path.is_file() and path.suffix in (".py", ".sh") and path.stem != "__init__")
        tests = sorted((root / "tests").glob("test_*.py"))
        # A deleted top-level md still counts: a test reading it must run.
        top_md = sorted({path.name for path in root.glob("*.md")}
                        | {path for path in paths if "/" not in path and path.endswith(".md")})
        sources = {path: read(path) for path in (*scripts, *tests)}
    except OSError as exc:
        return None, f"cannot read the tree: {exc}"
    existing = {path.stem for path in scripts}
    script_names = existing | {seed[2:] for seed in seeds if seed.startswith("s:")}
    test_names = {path.stem for path in tests} | {seed[2:] for seed in seeds if seed.startswith("t:")}
    top_md_read = re.compile("|".join(rf"[\"'/]{re.escape(name)}\b" for name in top_md) or r"(?!)")
    dependents: dict[str, set[str]] = {}
    candidates: list[Path] = []
    script_paths = set(scripts)
    for path in (*scripts, *tests):
        text = sources[path]
        node = f"{'s' if path in script_paths else 't'}:{path.stem}"
        script_refs = _script_refs(text)
        quoted = set(_QUOTED_NAME.findall(text))
        for ref in {f"s:{name}" for name in (script_refs | quoted) & script_names} | {
                f"t:{name}" for name in (_test_refs(text) | quoted) & test_names}:
            dependents.setdefault(ref, set()).add(node)
        if (node.startswith("t:") and script_refs & existing and not _PACKAGE_REF.search(text)
                and not _TREE_READ.search(text) and not top_md_read.search(text)):
            candidates.append(path)
    affected, frontier = set(seeds), list(seeds)
    while frontier:
        for node in dependents.get(frontier.pop(), ()):
            if node not in affected:
                affected.add(node)
                frontier.append(node)
    deselected = frozenset(f"tests/{path.name}" for path in candidates if f"t:{path.stem}" not in affected)
    return deselected, f"{len(paths)} changed files; {len(candidates)} script-only test files"


def _git(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True, timeout=300).stdout
    return [line for line in out.splitlines() if line.strip()]


def changed_files(changed_vs: str | None, environ: Mapping[str, str]) -> tuple[list[str] | None, str]:
    """The change set to scope script-only tests by, or ``(None, reason)``.

    ``--changed-vs REF`` diffs a local branch from its merge base with REF and
    adds uncommitted and untracked files. On a GitHub pull request the checkout
    is the PR's merge commit at depth 1: its parents are fetched and it is
    diffed against its first parent, the base it was merged onto, which is
    exactly the PR's change set. Diffing against the base branch's current tip
    instead would drop any file the base later changed identically. A HEAD that
    is not a two-parent merge, any other run, or any git failure returns None
    so that everything runs.
    """
    try:
        if changed_vs:
            files = _git("diff", "--name-only", "--no-renames", f"{changed_vs}...HEAD")
            files += _git("diff", "--name-only", "--no-renames", "HEAD")
            files += _git("ls-files", "--others", "--exclude-standard")
        elif environ.get("GITHUB_ACTIONS") == "true" and environ.get("GITHUB_EVENT_NAME") == "pull_request":
            # GITHUB_ACTIONS too: a --depth fetch would make a local full clone shallow.
            (head,) = _git("rev-parse", "HEAD")
            # GITHUB_SHA is the PR's test merge. Any other two-parent HEAD (a PR
            # head that merged main in) would diff as what main brought, not the PR.
            if head != environ.get("GITHUB_SHA"):
                return None, "HEAD is not the pull request's merge commit"
            _git("fetch", "--no-tags", "--depth=2", "origin", head)
            if len(_git("rev-list", "--parents", "-n1", "HEAD")[0].split()) != 3:
                return None, "HEAD is not a two-parent merge commit"
            files = _git("diff", "--name-only", "--no-renames", "HEAD^1", "HEAD")
        else:
            return None, "not a pull request (use --changed-vs REF to opt in locally)"
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        return None, f"change detection failed: {exc}"
    if not files:
        return None, "no changed files detected"
    return sorted(set(files)), "ok"


def validation_environment(suite: str, threads: str, backend: str) -> dict[str, str]:
    env = dict(os.environ)
    # lint.sh resolves command-line tools from PATH when there is no local venv.
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CAE_TEST_THREADS"] = "2" if suite == "capped" else threads
    env["CAE_EXPECT_SLIDER_BACKEND"] = backend
    # Only main() may scope a run; an inherited change set must not.
    env.pop(DESELECT_LIST_ENV, None)
    if suite == "match-no-chess":
        # tests/test_uci_match_install.py then also asserts the absence itself.
        env["DEEPFIN_EXPECT_NO_PYTHON_CHESS"] = "1"
    if env["CAE_TEST_THREADS"] != "auto":
        for name in THREAD_VARS:
            env[name] = env["CAE_TEST_THREADS"]
    return env


def parallel_environment(env: dict[str, str]) -> dict[str, str]:
    """One compute thread per xdist worker: the workers are the parallelism.

    Uncapped workers would each start a thread per core and starve the tests
    that measure wall-clock time.
    """
    out = dict(env)
    out["CAE_TEST_THREADS"] = "1"
    for name in THREAD_VARS:
        out[name] = "1"
    return out


def configure_compile_environment(env: dict[str, str], cache_root: Path) -> None:
    """Keep test compilation away from live artifacts and compiler overrides."""
    env["DEEPFIN_COMPILE_CACHE"] = str(cache_root)
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "compile_cache" / "torchinductor")
    env["TRITON_CACHE_DIR"] = str(cache_root / "compile_cache" / "triton")
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    env["MAX_JOBS"] = "1"
    # A newer compiler placed on PATH can emit libstdc++ requirements the
    # installed Torch runtime cannot load. Prefer Linux's system compiler;
    # retain an explicit CXX when validating a deliberately chosen toolchain.
    if sys.platform.startswith("linux") and os.access("/usr/bin/c++", os.X_OK):
        env.setdefault("CXX", "/usr/bin/c++")


def python_version() -> tuple[int, int]:
    """The running interpreter's (major, minor); a seam for the join-race refusal test."""
    return sys.version_info[0], sys.version_info[1]


def preflight(suite: str, backend: str, require_cpu_wheel: bool) -> None:
    checkout_venv = ROOT / ".venv"
    if suite == "lint" and checkout_venv.is_dir() and Path(sys.prefix).resolve() != checkout_venv.resolve():
        # lint.sh intentionally prefers this checkout's .venv/bin tools over
        # PATH. Venv executables can share a base-python symlink, so compare
        # environment prefixes rather than executable targets.
        raise RuntimeError(
            f"lint environment mismatch: invoking environment is {sys.prefix}, "
            f"but scripts/lint.sh selects tools from {checkout_venv}. "
            f"Run: {checkout_venv / 'bin/python'} scripts/validate.py lint"
        )
    if suite == "join-race" and python_version() >= (3, 13):
        # FAIL, never skip: from 3.13 Thread.join joins the OS thread itself,
        # so these tests pass with or without the wait they guard.
        raise RuntimeError(
            f"the join-race suite needs CPython < 3.13 (this is {platform.python_version()}): "
            "only there can Thread.join return before the OS thread has exited"
        )
    if suite == "match-no-chess" and importlib.util.find_spec("chess") is not None:
        # FAIL, never skip: with python-chess installed the suite cannot tell
        # an engine that needs it from one that does not.
        raise RuntimeError(
            "the match-no-chess suite needs an environment without python-chess "
            "(uv sync --locked --extra cpu --extra match-test)"
        )
    import torch

    print(f"torch={torch.__version__} cuda_build={torch.version.cuda}", flush=True)
    if require_cpu_wheel and torch.version.cuda is not None:
        raise RuntimeError("CPU wheel required; install the locked CPU environment before validating")
    if suite == "lint":
        return
    # Running by filename puts scripts/, not the checkout root, on sys.path.
    sys.path.insert(0, str(ROOT))
    from scripts.check_c_extensions_fresh import check_extensions

    issues = check_extensions(ROOT)
    if issues:
        raise RuntimeError(
            "C extension freshness check failed:\n  " + "\n  ".join(issues)
            + "\nRebuild in this checkout with this interpreter and the intended slider recipe; "
            "see docs/development.md."
        )
    for name in ("encoding._lc0_ext", "mcts._mcts_tree", "nnue._nnue_ext"):
        module = importlib.import_module(f"chess_anti_engine.{name}")
        actual = module.SLIDER_BACKEND
        source = module.__file__
        print(f"{name}: backend={actual} file={source}", flush=True)
        if source is None or not Path(source).resolve().is_relative_to(ROOT):
            raise RuntimeError(f"{name} imported from another checkout; reinstall this checkout")
        if actual != backend:
            raise RuntimeError(f"{name}: expected {backend}, found {actual}; rebuild the intended slider arm")


def change_scope(changed_vs: str | None, environ: Mapping[str, str],
                 impact: bool = True) -> tuple[frozenset[str] | None, str]:
    """The test files the change set cannot affect, or ``(None, reason)`` to run everything.

    ``scripts/test_impact.py`` follows imports and file references across the
    tree and refuses any change set it cannot follow; the script-only rule above
    is older and narrower. A file either rule skips is skipped, and so is a
    ``MAIN_ONLY_TESTS`` file that the change does not touch directly. No pull request,
    a git failure or a change the impact map refuses runs everything. With
    ``impact`` false only the script-only rule applies: a CI shard that has no
    plan to check against keeps the selection it had before planning existed.
    """
    files, reason = changed_files(changed_vs, environ)
    if files is None:
        return None, reason
    if not impact:
        return script_test_deselection(files, ROOT)
    impact_deselected, impact_reason = test_impact.impact_deselection(files, ROOT, main_only=MAIN_ONLY_TESTS)
    if impact_deselected is None:
        return None, impact_reason
    script_only, _ = script_test_deselection(files, ROOT)
    return impact_deselected | (script_only or frozenset()), f"{len(files)} changed files; {impact_reason}"


def apply_change_scope(env: dict[str, str], changed_vs: str | None, workdir: Path,
                       impact: bool = True) -> frozenset[str]:
    """Compute the deselection once and hand pytest its file list; print the outcome.

    Returns the deselected test files (empty when scoping is off). ``impact`` is
    passed to :func:`change_scope`.

    Every pytest process (each xdist worker and the serial phase) only reads
    the list, so the rule runs once per validation.
    """
    deselected, reason = change_scope(changed_vs, os.environ, impact)
    if deselected is None:
        print(f"change scoping: off ({reason}); running every test file", flush=True)
        return frozenset()
    print(f"change scoping: on ({reason}); deselecting {len(deselected)} test files (unaffected, or main-only "
          "and not touched directly)", flush=True)
    if deselected:
        listing = workdir / "deselected-test-files.txt"
        listing.write_text("".join(f"{path}\n" for path in sorted(deselected)), encoding="utf-8")
        env[DESELECT_LIST_ENV] = str(listing)
    return deselected


def scoped_selection(changed_vs: str | None) -> tuple[list[str], bool, str]:
    """``(test files to run, whether change scoping removed any, reason)``."""
    universe = shard_universe(ROOT)
    deselected, reason = change_scope(changed_vs, os.environ)
    if deselected is None:
        return universe, False, reason
    return [name for name in universe if name not in deselected], True, reason


def print_plan(changed_vs: str | None) -> int:
    """CI's ``classify`` job: the scoped selection's size, shard count and fingerprint.

    Prints ``key=value`` lines for ``$GITHUB_OUTPUT`` on stdout and a summary on
    stderr. Needs only the standard library: no torch, no build.
    """
    selected, scoped, reason = scoped_selection(changed_vs)
    count = plan_shard_count(selected, shard_durations(ROOT), scoped)
    print(f"change scoping: {'on' if scoped else 'off'} ({reason}); {len(selected)} test files "
          f"in {count} shards", file=sys.stderr, flush=True)
    print(f"scoped={'true' if scoped else 'false'}\nselected={len(selected)}\nshards={count}\n"
          f"matrix={json.dumps(list(range(1, count + 1)))}\ndigest={scope_digest(selected)}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("cpu", "pext", "capped", "lint", "join-race", "match-no-chess",
                                          "records"))
    parser.add_argument("--threads", default=os.environ.get("CAE_TEST_THREADS", "2"),
                        help="Positive count or auto; defaults to CAE_TEST_THREADS or 2. capped always uses 2.")
    parser.add_argument("--workers", default=os.environ.get("CAE_TEST_WORKERS"),
                        help="pytest-xdist processes for the cpu suite: a positive count or auto. Defaults to "
                             "CAE_TEST_WORKERS, else auto when threads is auto (CI) and 1 otherwise, so a "
                             "capped local run stays in one process.")
    parser.add_argument("--expect-backend", choices=("magic", "pext"),
                        default=os.environ.get("CAE_EXPECT_SLIDER_BACKEND"),
                        help="Defaults to magic, or pext for the pext suite.")
    parser.add_argument("--require-cpu-wheel", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/validation"),
                        help="JUnit XML directory, relative to the checkout unless absolute; one file per suite.")
    parser.add_argument("--changed-vs", metavar="REF",
                        help="cpu suite: skip the test files that the changes since the merge base with REF "
                             "(plus uncommitted and untracked files) cannot affect, and MAIN_ONLY_TESTS they "
                             "do not touch directly, as CI does on a pull request. See docs/development.md.")
    parser.add_argument("--shard", metavar="K/N",
                        help="cpu suite: run only the test files of shard K of N (both phases). The N shards "
                             "partition every test file; CI runs them as parallel jobs.")
    parser.add_argument("--plan", action="store_true",
                        help="cpu suite: print the change-scoped selection's size, shard count and fingerprint "
                             "as key=value lines (CI's classify job) and exit; needs no torch.")
    parser.add_argument("--expect-scope", metavar="DIGEST",
                        help="with --shard: shard only the change-scoped selection, and fail unless its "
                             "fingerprint equals DIGEST (the --plan output), so every shard splits one selection.")
    args = parser.parse_args(argv)
    if args.changed_vs and args.suite != "cpu":
        parser.error("--changed-vs applies only to the cpu suite")
    if args.plan:
        if args.suite != "cpu" or args.shard is not None:
            parser.error("--plan applies only to the cpu suite, without --shard")
        try:
            return print_plan(args.changed_vs)
        except (OSError, RuntimeError) as exc:
            print(f"planning failed: {exc}", file=sys.stderr, flush=True)
            return 1
    if args.expect_scope is not None and args.shard is None:
        parser.error("--expect-scope applies only with --shard")
    shard: tuple[int, int] | None = None
    any_selected = True
    run_pytest = True
    selected: list[str] = []
    if args.shard is not None:
        if args.suite != "cpu":
            parser.error("--shard applies only to the cpu suite")
        try:
            shard = parse_shard(args.shard)
        except ValueError as exc:
            parser.error(str(exc))
    if args.threads != "auto" and (not args.threads.isdecimal() or int(args.threads) < 1):
        parser.error("--threads must be a positive integer or auto")
    workers = args.workers or ("auto" if args.threads == "auto" else "1")
    if workers != "auto" and (not workers.isdecimal() or int(workers) < 1):
        parser.error("--workers must be a positive integer or auto")
    backend = args.expect_backend or ("pext" if args.suite == "pext" else "magic")
    if args.suite == "pext" and backend != "pext":
        parser.error("the pext suite requires --expect-backend pext")
    env = validation_environment(args.suite, args.threads, backend)
    command = suite_command(args.suite)
    xdist = parallel_args(args.suite, workers)
    serial_command: list[str] | None = None
    if xdist:
        command, serial_command = split_serial_phase(command)
        command += xdist
    started = time.monotonic()
    print(f"suite={args.suite} root={ROOT}\npython={sys.executable} {platform.python_version()} "
          f"platform={platform.platform()}\nthreads={env['CAE_TEST_THREADS']} workers={workers} "
          f"expected_backend={backend} CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']!r}", flush=True)
    try:
        with ExitStack() as stack:
            if args.suite != "lint":
                report = ROOT / args.report_dir / f"{args.suite}.xml"
                report.parent.mkdir(parents=True, exist_ok=True)
                # A preflight failure must not leave an earlier PASS report.
                report.unlink(missing_ok=True)
                command.append(f"--junitxml={report}")
                print(f"junit_report={report}", flush=True)
                # Removed even when this run has no serial phase: a stale one
                # from an earlier run must not sit beside a fresh report.
                serial_report = report.with_name(f"{args.suite}-serial.xml")
                serial_report.unlink(missing_ok=True)
                if serial_command is not None:
                    serial_command.append(f"--junitxml={serial_report}")
                cache_root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="deepfin-validate-")))
                configure_compile_environment(env, cache_root)
                print(f"compile_cache={cache_root} CXX={env.get('CXX', 'PATH default')} "
                      "compile_threads=1 MAX_JOBS=1", flush=True)
            preflight(args.suite, backend, args.require_cpu_wheel)
            if shard is not None and args.expect_scope is not None:
                # Shard the change-scoped selection itself; every shard must have planned the same one.
                universe, scoped, reason = scoped_selection(args.changed_vs)
                print(f"change scoping: {'on' if scoped else 'off'} ({reason}); {len(universe)} test files "
                      f"in {shard[1]} shards", flush=True)
                if scope_digest(universe) != args.expect_scope:
                    raise RuntimeError(f"this shard's selection ({scope_digest(universe)}) differs from the plan's "
                                       f"({args.expect_scope}); rerun the workflow")
                selected = shard_files(ROOT, *shard, universe=universe)
                print(f"shard {shard[0]}/{shard[1]}: {len(selected)} test files", flush=True)
                if not selected and not scoped:
                    raise RuntimeError(f"shard {shard[0]}/{shard[1]} has no test files")
                any_selected = run_pytest = bool(selected)
                for phase in (command, serial_command):
                    if phase is not None:
                        phase.extend(selected)
            elif shard is not None:
                # Explicit paths, so each shard collects only its own files.
                selected = shard_files(ROOT, *shard)
                print(f"shard {shard[0]}/{shard[1]}: {len(selected)} test files", flush=True)
                if not selected:
                    raise RuntimeError(f"shard {shard[0]}/{shard[1]} has no test files")
                for phase in (command, serial_command):
                    if phase is not None:
                        phase.extend(selected)
            if args.suite == "cpu" and args.expect_scope is None:
                scope_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="deepfin-scope-")))
                # A shard without a plan (CI's `classify` failed) keeps the script-only rule
                # alone: the gate's serial-phase check assumes a nearly whole suite.
                deselected = apply_change_scope(env, args.changed_vs, scope_dir, shard is None)
                if shard is not None:
                    any_selected = any(name not in deselected for name in selected)
            if not run_pytest:
                code = shard_exit_code([], any_selected)
            else:
                print(f"executing: {shlex.join(command)}", flush=True)
                code = subprocess.run(command, cwd=ROOT, env=parallel_environment(env) if xdist else env,
                                      check=False).returncode
            if run_pytest and serial_command is not None:
                # Always run it: a failure in one phase must not hide the other's.
                print(f"executing: {shlex.join(serial_command)}", flush=True)
                serial_code = subprocess.run(serial_command, cwd=ROOT, env=env, check=False).returncode
                if shard is not None:
                    code = shard_exit_code([code, serial_code], any_selected)
                else:
                    code = code or serial_code
            elif run_pytest and shard is not None:
                code = shard_exit_code([code], any_selected)
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"validation preflight/launch failed: {exc}", file=sys.stderr, flush=True)
        code = 1
    elapsed = time.monotonic() - started
    print(f"{args.suite}: {'PASS' if code == 0 else 'FAIL'} in {elapsed:.2f}s (exit {code})", flush=True)
    if code:
        print("Fix the reported failure and rerun the same validation command; "
              "the selected suite did not pass.", file=sys.stderr)
    return code if code >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
