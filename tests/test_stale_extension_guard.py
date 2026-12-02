"""The session-start guard against testing a stale C extension (tests/conftest.py).

2026-12-01: a reviewer's worktrees held ``.so`` files copied from a worktree one
C commit behind their sources, and every test silently ran against them. The
mtime gate cannot see it (a copy is newer than the sources); the build record
setup.py writes beside each extension can.
"""
from __future__ import annotations

import importlib.machinery
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from chess_anti_engine.ext_build_record import hash_inputs, record_path, write_record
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
    env = {k: v for k, v in os.environ.items() if k not in (_OPT_OUT, "GITHUB_ACTIONS")}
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


@pytest.mark.parametrize(("extra", "said"), [
    ({_OPT_OUT: "1"}, f"OFF — {_OPT_OUT}='1'"),
    ({"GITHUB_ACTIONS": "true"}, "not run in CI"),
])
def test_the_opt_out_and_ci_skip_the_check_and_say_so(tmp_path: Path, extra: dict[str, str], said: str) -> None:
    built = _tree(tmp_path)
    record_path(built).unlink()  # would be refused
    assert conftest.stale_extension_problems(tmp_path, _env(**extra)) == []
    assert said in conftest.extension_freshness_line(tmp_path, _env(**extra))


def test_opt_out_zero_or_empty_still_checks(tmp_path: Path) -> None:
    built = _tree(tmp_path)
    record_path(built).unlink()
    for value in ("", "0"):
        assert conftest.stale_extension_problems(tmp_path, _env(**{_OPT_OUT: value}))


def _session_tree(root: Path) -> Path:
    """`_tree` plus this repo's conftest and a probe test that leaves a mark if it runs."""
    _tree(root)
    (root / "tests").mkdir()
    for rel in ("tests/__init__.py", "tests/conftest.py", "tests/serial_phase.py"):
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
    for var in (_OPT_OUT, "GITHUB_ACTIONS"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(pytest.exit.Exception) as refused:
        conftest.pytest_sessionstart(_Session(worker=False))  # pyright: ignore[reportArgumentType]
    assert refused.value.returncode == pytest.ExitCode.USAGE_ERROR
    conftest.pytest_sessionstart(_Session(worker=True))  # pyright: ignore[reportArgumentType]
