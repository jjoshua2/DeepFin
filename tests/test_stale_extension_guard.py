"""The session-start guard against testing a stale C extension (tests/conftest.py).

2026-12-01: a reviewer's worktrees held ``.so`` files copied from a worktree one
C commit behind their sources, and every test silently ran against them. The
mtime gate cannot see it (a copy is newer than the sources); the build record
setup.py writes beside each extension can.
"""
from __future__ import annotations

import importlib.machinery
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from chess_anti_engine.ext_build_record import hash_inputs, record_path, write_record
from chess_anti_engine import ext_build_record as record_mod
from scripts import check_c_extensions_fresh as fresh_tool
from scripts.check_c_extensions_fresh import EXTENSION_SPECS
from tests import conftest
from tests._child_env import gpu_free_env

_REPO = Path(__file__).resolve().parents[1]
_SPEC = next(spec for spec in EXTENSION_SPECS if spec.module.endswith("._perft_ext"))
_OPT_OUT = "CAE_TEST_SKIP_EXT_FRESHNESS"


def _tree(root: Path) -> Path:
    """A minimal checkout: the two files the guard reads, one built extension
    (fake bytes) with its sources, and the build record of that "build"."""
    for rel in ("scripts/check_c_extensions_fresh.py", "chess_anti_engine/ext_build_record.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_REPO / rel, root / rel)
    for rel in _SPEC.dependencies:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"/* {rel} */\n")
    built = root.joinpath(*_SPEC.module.split("."))
    built = built.with_name(built.name + importlib.machinery.EXTENSION_SUFFIXES[0])
    built.write_bytes(b"\x7fELF built from the sources above")
    hashes = hash_inputs(root, _SPEC.dependencies)
    assert hashes is not None
    write_record(built, module=_SPEC.module, input_hashes=hashes)
    return built


def _env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != _OPT_OUT}
    env.update(extra)
    return env


def test_a_build_matching_its_record_passes(tmp_path: Path) -> None:
    _tree(tmp_path)
    assert conftest.stale_extension_problems(tmp_path, _env()) == []
    assert "1 of 1 built extension(s) match" in conftest.extension_freshness_line(tmp_path, _env())


def test_an_extension_built_from_other_sources_is_refused(tmp_path: Path) -> None:
    """The reviewer's case: the copied object and its record describe the sources
    one C commit back; this tree's source differs."""
    _tree(tmp_path)
    changed = next(rel for rel in _SPEC.dependencies if rel.endswith(".c"))
    (tmp_path / changed).write_text("/* the next C commit */\n")
    (problem,) = conftest.stale_extension_problems(tmp_path, _env())
    assert _SPEC.module in problem
    assert changed in problem


def test_a_copy_without_its_record_is_refused_as_unverifiable(tmp_path: Path) -> None:
    built = _tree(tmp_path)
    record_path(built).unlink()
    (problem,) = conftest.stale_extension_problems(tmp_path, _env())
    assert "no build record" in problem


def test_an_object_replaced_after_its_build_is_refused(tmp_path: Path) -> None:
    built = _tree(tmp_path)
    built.write_bytes(b"\x7fELF some other build")
    (problem,) = conftest.stale_extension_problems(tmp_path, _env())
    assert "not the file its build record describes" in problem


def test_an_extension_that_is_not_built_is_not_this_guards_business(tmp_path: Path) -> None:
    built = _tree(tmp_path)
    built.unlink()
    assert conftest.stale_extension_problems(tmp_path, _env()) == []


def test_the_opt_out_skips_the_check_and_says_so(tmp_path: Path) -> None:
    built = _tree(tmp_path)
    record_path(built).unlink()  # would be refused
    assert conftest.stale_extension_problems(tmp_path, _env(**{_OPT_OUT: "1"})) == []
    assert f"OFF — {_OPT_OUT}='1'" in conftest.extension_freshness_line(tmp_path, _env(**{_OPT_OUT: "1"}))


def test_ci_is_checked_too(tmp_path: Path) -> None:
    """CI builds from source and writes records; a refusal there is a real bug, not noise."""
    built = _tree(tmp_path)
    record_path(built).unlink()
    assert conftest.stale_extension_problems(tmp_path, _env(GITHUB_ACTIONS="true"))


def _same_size_edit(path: Path) -> None:
    before = path.stat()
    data = bytearray(path.read_bytes())
    data[-2] = ord("Z") if data[-2] != ord("Z") else ord("Y")
    path.write_bytes(bytes(data))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))  # and the same mtime
    assert path.stat().st_size == before.st_size


def test_a_same_size_source_edit_with_the_same_mtime_is_refused(tmp_path: Path) -> None:
    """#1658 review: a sizes-only comparison survived; content is what is compared."""
    _tree(tmp_path)
    changed = next(rel for rel in _SPEC.dependencies if rel.endswith(".c"))
    _same_size_edit(tmp_path / changed)
    (problem,) = conftest.stale_extension_problems(tmp_path, _env())
    assert changed in problem


def test_a_same_size_replacement_of_the_built_file_is_refused(tmp_path: Path) -> None:
    built = _tree(tmp_path)
    _same_size_edit(built)
    (problem,) = conftest.stale_extension_problems(tmp_path, _env())
    assert "not the file its build record describes" in problem


def _set_build_env(built: Path, build_env: dict[str, str]) -> None:
    record = json.loads(record_path(built).read_text())
    record["build_env"] = build_env
    record_path(built).write_text(json.dumps(record))


@pytest.mark.parametrize(("build_env", "refused", "flavour"), [
    ({}, None, "portable"),
    ({"CAE_EXT_NATIVE": "1", "CAE_EXT_LTO": "1"}, None, "native+LTO"),
    ({"CAE_EXT_NATIVE": "1"}, None, "native"),
    ({"CAE_EXT_SANITIZE": "address,undefined"}, "CAE_EXT_SANITIZE='address,undefined'", None),
    ({"CFLAGS": "-O0 -g"}, "CFLAGS -O0", None),
    ({"CFLAGS": "-fsanitize=address"}, "CFLAGS -fsanitize=address", None),
    ({"CC": "gcc -fsanitize=address"}, "CC -fsanitize=address", None),          # #1678 review: CC was not read
    ({"CC": "gcc -O0"}, "CC -O0", None),
    ({"CC": "/opt/gcc-15/bin/gcc"}, None, "portable"),
    ({"LDFLAGS": "-fsanitize=address"}, "LDFLAGS -fsanitize=address", None),  # #1678 review: not even recorded
    ({"LDFLAGS": "-lasan"}, "LDFLAGS -lasan", None),
    ({"LDFLAGS": "-static-libubsan"}, "LDFLAGS -static-libubsan", None),
    ({"LDFLAGS": "-Wl,-O1 -Wl,--as-needed"}, None, "portable"),
])
def test_recorded_build_flags_are_compared(tmp_path: Path, build_env: dict[str, str], refused: str | None,
                                           flavour: str | None) -> None:
    """#1658 review: flags were recorded but never compared, so an ASan build passed as fresh."""
    built = _tree(tmp_path)
    _set_build_env(built, build_env)
    problems = conftest.stale_extension_problems(tmp_path, _env())
    if refused:
        (problem,) = problems
        assert refused in problem
    else:
        assert problems == []
        assert f"(built: {flavour})" in conftest.extension_freshness_line(tmp_path, _env())


@pytest.mark.parametrize("layout", ["checkout", "worktree"])
def test_the_live_checkout_is_told_not_to_rebuild(tmp_path: Path, layout: str) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    if layout == "checkout":
        (root / ".git").mkdir()
        (root / ".git" / "HEAD").write_text("ref: refs/heads/ops/live-20260725\n")
    else:
        gitdir = tmp_path / "gitdir"
        gitdir.mkdir()
        (gitdir / "HEAD").write_text("ref: refs/heads/ops/live-20260725\n")
        (root / ".git").write_text(f"gitdir: {gitdir}\n")
    assert conftest.is_live_checkout(root)
    message = conftest.stale_extension_message(["x: stale"], live=True)
    assert "do NOT rebuild here" in message
    assert "Rebuild them here" not in message
    assert conftest.is_live_checkout(fresh_tool.LIVE_CHECKOUT)
    (root / ".git" / "HEAD" if layout == "checkout" else tmp_path / "gitdir" / "HEAD").write_text(
        "ref: refs/heads/main\n")
    assert not conftest.is_live_checkout(root)
    assert "Rebuild them here" in conftest.stale_extension_message(["x: stale"])


def test_the_live_checkout_path_counts_whatever_branch_it_is_on(tmp_path: Path) -> None:
    """The live path is live even after someone switched its branch (the branch
    clause alone would then say it is not)."""
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    assert not fresh_tool.is_live_checkout(tmp_path)
    assert fresh_tool.is_live_checkout(tmp_path, live_checkout=tmp_path)


def test_a_relative_gitdir_resolves_against_the_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Codex P2 on 4f451e93d: `gitdir: ../gitdir` was resolved against the cwd."""
    root = tmp_path / "tree"
    root.mkdir()
    (tmp_path / "gitdir").mkdir()
    (tmp_path / "gitdir" / "HEAD").write_text("ref: refs/heads/ops/live-20260725\n")
    (root / ".git").write_text("gitdir: ../gitdir\n")
    elsewhere = tmp_path / "a" / "b"  # where ../gitdir does NOT exist
    elsewhere.mkdir(parents=True)
    monkeypatch.chdir(elsewhere)
    assert fresh_tool.is_live_checkout(root)


def test_ldflags_are_recorded() -> None:
    """#1678 review: a sanitizer or another runtime can be linked in through LDFLAGS."""
    assert "LDFLAGS" in record_mod._BUILD_ENV_KEYS


@pytest.mark.parametrize("live", [True, False])
def test_the_launch_gate_tells_the_live_checkout_not_to_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], live: bool,
) -> None:
    """#1678 review: only pytest had the live message; the train.sh gate told LIVE to rebuild."""
    _full_tree(tmp_path)
    for record in tmp_path.rglob("*.build-record.json"):
        record.unlink()
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/ops/live-20260725\n" if live else "ref: refs/heads/main\n")
    monkeypatch.setattr(sys, "argv", ["check", "--root", str(tmp_path)])
    assert fresh_tool.main() == 1
    out = capsys.readouterr().out
    assert "no build record" in out
    assert ("do NOT rebuild here" in out) is live
    assert ("Run: python3 scripts/build_production_extensions.py" in out) is not live


def test_opt_out_zero_or_empty_still_checks(tmp_path: Path) -> None:
    built = _tree(tmp_path)
    record_path(built).unlink()
    for value in ("", "0"):
        assert conftest.stale_extension_problems(tmp_path, _env(**{_OPT_OUT: value}))


def _session_tree(root: Path) -> Path:
    """`_tree` plus this repo's conftest and a probe test that leaves a mark if it runs."""
    _tree(root)
    (root / "tests").mkdir()
    for rel in ("tests/__init__.py", "tests/conftest.py", "tests/serial_phase.py",
                "tests/_thread_origin.py", "tests/_thread_owners.py", "tests/kill_guard.py"):
        shutil.copy2(_REPO / rel, root / rel)
    (root / "tests" / "test_probe.py").write_text(
        "from pathlib import Path\n\n\ndef test_probe():\n"
        "    (Path(__file__).parent / 'ran').write_text('yes')\n"
    )
    return root


def _child_pytest(root: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    # This tree's `tests` package first; the real package (which conftest's other
    # hooks import) from this checkout, behind it.
    env = dict(env, PYTHONPATH=os.pathsep.join([str(root), str(_REPO)]))
    return subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_probe.py", "-q", "-p", "no:cacheprovider",
         "-p", "no:randomly", "-W", "ignore::pytest.PytestUnknownMarkWarning"],
        cwd=root, env=gpu_free_env(env), capture_output=True, text=True, timeout=300, check=False,
    )


def test_a_stale_tree_stops_the_session_before_any_test_runs(tmp_path: Path) -> None:
    root = _session_tree(tmp_path)
    changed = next(rel for rel in _SPEC.dependencies if rel.endswith(".c"))
    (root / changed).write_text("/* the next C commit */\n")
    out = _child_pytest(root, _env())
    assert out.returncode == pytest.ExitCode.USAGE_ERROR, out.stdout + out.stderr
    text = out.stdout + out.stderr
    assert "C extensions under test do not match the sources in this tree" in text
    assert changed in text
    assert "pip install --no-deps -e ." in text
    assert _OPT_OUT in text
    assert not (root / "tests" / "ran").exists()

    out = _child_pytest(root, _env(**{_OPT_OUT: "1"}))
    assert out.returncode == 0, out.stdout + out.stderr
    assert (root / "tests" / "ran").exists()
    assert f"C extension freshness check: OFF — {_OPT_OUT}='1'" in out.stdout
    assert "torch threads:" in out.stdout  # beside the thread-cap regime line


def test_a_fresh_tree_runs_and_reports_the_check(tmp_path: Path) -> None:
    root = _session_tree(tmp_path)
    out = _child_pytest(root, _env())
    assert out.returncode == 0, out.stdout + out.stderr
    assert (root / "tests" / "ran").exists()
    assert "C extension freshness check: 1 of 1 built extension(s) match their build records" in out.stdout
    # The header, not only the end: after the torch-build and GPU lines (#1672).
    header = [line for line in out.stdout.splitlines() if line.strip()][:3]
    assert header[0].startswith("torch build:"), out.stdout
    assert header[2].startswith("C extension freshness check:"), out.stdout
    assert _OPT_OUT in header[2]


class _Config:
    def __init__(self, worker: bool) -> None:
        if worker:
            self.workerinput = {"workerid": "gw0"}


class _Session:
    def __init__(self, worker: bool) -> None:
        self.config = _Config(worker)


def test_session_start_refuses_on_the_controller_and_leaves_xdist_workers_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = _tree(tmp_path)
    record_path(built).unlink()
    monkeypatch.setattr(conftest, "_REPO_ROOT", tmp_path)
    for var in (_OPT_OUT,):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(pytest.exit.Exception) as refused:
        conftest.pytest_sessionstart(_Session(worker=False))  # pyright: ignore[reportArgumentType]
    assert refused.value.returncode == pytest.ExitCode.USAGE_ERROR
    conftest.pytest_sessionstart(_Session(worker=True))  # pyright: ignore[reportArgumentType]


def _full_tree(root: Path) -> None:
    """Every required extension built (fake bytes) with its sources and build record."""
    for rel in ("scripts/check_c_extensions_fresh.py", "chess_anti_engine/ext_build_record.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_REPO / rel, root / rel)
    for spec in EXTENSION_SPECS:
        for rel in spec.dependencies:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            if not (root / rel).exists():
                (root / rel).write_text(f"/* {rel} */\n")
    for spec in EXTENSION_SPECS:
        built = root.joinpath(*spec.module.split("."))
        built = built.with_name(built.name + importlib.machinery.EXTENSION_SUFFIXES[0])
        built.write_bytes(b"\x7fELF " + spec.module.encode())
        hashes = hash_inputs(root, spec.dependencies)
        assert hashes is not None
        write_record(built, module=spec.module, input_hashes=hashes)


@pytest.mark.parametrize("case", ["fresh", "copied_without_record", "same_size_source_edit", "replaced_object",
                                  "sanitizer_build", "source_edit"])
def test_the_launch_gate_and_the_test_suite_agree(tmp_path: Path, case: str) -> None:
    """ONE implementation (record_rows): the train.sh gate refuses exactly when the session does,
    plus the gate's own mtime / missing checks, which only ever refuse more."""
    from scripts import check_c_extensions_fresh as gate

    _full_tree(tmp_path)
    spec = next(s for s in EXTENSION_SPECS if s.module.endswith("._mcts_tree"))
    built = gate._first_existing(gate._extension_outputs(tmp_path, spec.module))
    assert built is not None
    source = tmp_path / next(rel for rel in spec.dependencies if rel.endswith(".c"))
    if case == "copied_without_record":
        record_path(built).unlink()
    elif case == "same_size_source_edit":
        _same_size_edit(source)
    elif case == "replaced_object":
        _same_size_edit(built)
    elif case == "sanitizer_build":
        _set_build_env(built, {"CAE_EXT_SANITIZE": "address"})
    elif case == "source_edit":
        source.write_text("/* the next C commit, longer */\n")
    suite = conftest.stale_extension_problems(tmp_path, _env())
    launch = gate.check_extensions(tmp_path, require_build_records=True)
    assert bool(suite) == bool(launch) == (case != "fresh"), (suite, launch)
    assert set(suite) <= set(launch)
    if case in ("copied_without_record", "same_size_source_edit", "replaced_object", "sanitizer_build"):
        assert gate.check_extensions(tmp_path) == [], "the mtime-only gate passes it: the incident"


def test_the_launch_gate_cli_refuses_a_copy_without_its_record(tmp_path: Path) -> None:
    _full_tree(tmp_path)
    for record in tmp_path.rglob("*.build-record.json"):
        record.unlink()
    out = subprocess.run([sys.executable, str(_REPO / "scripts" / "check_c_extensions_fresh.py"), "--root",
                          str(tmp_path)], capture_output=True, text=True, timeout=120, check=False)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "no build record" in out.stdout
    assert "build_production_extensions.py" in out.stdout
    assert "has no record and is refused" in out.stdout
