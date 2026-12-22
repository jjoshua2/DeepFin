"""The shared gate must execute its advertised scope and propagate failures."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

import pytest
import torch

from scripts import validate


@pytest.fixture(autouse=True)
def _platform_string_is_cached() -> None:
    """platform.platform() shells out once per process (``uname -p``) and caches.

    Tests here replace ``subprocess.run``; without the cache each would depend
    on an earlier test having run ``validate.main`` unpatched.
    """
    platform.platform()


@pytest.fixture(autouse=True)
def _no_change_scoping(monkeypatch: pytest.MonkeyPatch) -> None:
    # On a CI pull request these are set, and main() would shell out to git
    # through the subprocess.run fakes below; scoping has its own test file.
    for name in ("GITHUB_ACTIONS", "GITHUB_EVENT_NAME", "GITHUB_BASE_REF", validate.DESELECT_LIST_ENV):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("suite", ["cpu", "pext", "capped"])
def test_each_test_run_isolates_inherited_caches_and_cleans_up_after_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, suite: str,
) -> None:
    shared_cache = tmp_path / "live-cache"
    shared_cache.mkdir()
    sentinel = shared_cache / "active-artifact"
    sentinel.write_text("preserve")
    for name in ("DEEPFIN_COMPILE_CACHE", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        monkeypatch.setenv(name, str(shared_cache))
    monkeypatch.setenv("TORCHINDUCTOR_COMPILE_THREADS", "16")
    monkeypatch.setenv("MAX_JOBS", "16")
    monkeypatch.setattr(validate, "preflight", lambda *_args: None)
    report = tmp_path / "child-environment.json"
    reported_keys = (
        "DEEPFIN_COMPILE_CACHE", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_COMPILE_THREADS", "MAX_JOBS",
    )
    caches: list[Path] = []
    for exit_code in (0, 7):
        code = (
            "import json, os; from pathlib import Path; "
            "root = Path(os.environ['DEEPFIN_COMPILE_CACHE']); "
            "assert root.is_dir(); "
            "(root / 'test-artifact').write_text('temporary'); "
            f"Path({str(report)!r}).write_text(json.dumps({{key: os.environ[key] for key in {reported_keys!r}}})); "
            f"raise SystemExit({exit_code})"
        )
        monkeypatch.setattr(validate, "suite_command", lambda _suite, code=code: [sys.executable, "-c", code])
        assert validate.main([suite, "--threads", "2", "--expect-backend",
                              "pext" if suite == "pext" else "magic",
                              "--report-dir", str(tmp_path / "reports")]) == exit_code
        env = json.loads(report.read_text())
        cache = Path(env["DEEPFIN_COMPILE_CACHE"])
        assert cache != shared_cache
        assert env["TORCHINDUCTOR_CACHE_DIR"] == str(cache / "compile_cache" / "torchinductor")
        assert env["TRITON_CACHE_DIR"] == str(cache / "compile_cache" / "triton")
        assert env["TORCHINDUCTOR_COMPILE_THREADS"] == env["MAX_JOBS"] == "1"
        assert not cache.exists()
        caches.append(cache)
    assert caches[0] != caches[1]
    assert sentinel.read_text() == "preserve"
    assert list(shared_cache.iterdir()) == [sentinel]
    assert os.environ["DEEPFIN_COMPILE_CACHE"] == str(shared_cache)


@pytest.mark.parametrize("explicit_compiler", [None, "/chosen/toolchain/c++"])
def test_linux_compile_environment_avoids_path_compiler_but_respects_explicit_choice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, explicit_compiler: str | None,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "access", lambda *_args: True)
    env = {"PATH": "/newer-gcc/bin:/usr/bin"}
    if explicit_compiler is not None:
        env["CXX"] = explicit_compiler
    validate.configure_compile_environment(env, tmp_path)
    assert env["CXX"] == (explicit_compiler or "/usr/bin/c++")


def test_capped_regression_overrides_ci_auto_and_child_thread_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CAE_TEST_THREADS", "auto")
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    env = validate.validation_environment("capped", "auto", "magic")
    assert env["CAE_TEST_THREADS"] == "2"
    assert all(env[key] == "2" for key in validate.THREAD_VARS)
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["OMP_NUM_THREADS"] == "16"
    command = validate.suite_command("capped")
    assert command[-1] == "tests/test_pytest_thread_cap.py"
    assert "test_gen_random_selfplay_shards.py::" in command[-3]
    assert "test_gen_nnue_selfplay_shards.py::" in command[-2]


@pytest.mark.parametrize("suite", ["cpu", "pext", "capped", "lint"])
def test_runner_propagates_real_child_failure_and_prints_regime(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, suite: str,
) -> None:
    monkeypatch.delenv("CAE_TEST_THREADS", raising=False)
    monkeypatch.delenv("CAE_EXPECT_SLIDER_BACKEND", raising=False)
    monkeypatch.setattr(validate, "preflight", lambda *_args: None)
    # A real failed child demonstrates that the runner cannot print PASS after
    # a failed lint/test command, including an otherwise empty child stdout.
    monkeypatch.setattr(validate, "suite_command", lambda _suite: [sys.executable, "-c", "raise SystemExit(7)"])
    assert validate.main([suite, "--report-dir", str(tmp_path / "reports")]) == 7
    out = capsys.readouterr()
    assert f"{suite}: FAIL" in out.out
    assert "threads=2" in out.out
    assert "CUDA_VISIBLE_DEVICES=''" in out.out
    assert "exit 7" in out.out
    assert "rerun" in out.err
    assert "PASS" not in out.out


def test_missing_native_build_stops_before_pytest(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path,
) -> None:
    monkeypatch.setattr(validate, "ROOT", tmp_path)
    report = tmp_path / "artifacts/validation/cpu.xml"
    report.parent.mkdir(parents=True)
    report.write_text("stale passing result")
    called: list[object] = []
    monkeypatch.setattr(subprocess, "run", lambda *args, **_kwargs: called.append(args))
    assert validate.main(["cpu", "--threads", "2", "--expect-backend", "magic"]) == 1
    assert not called
    assert not report.exists()
    assert "freshness check failed" in capsys.readouterr().err


def test_cpu_wheel_requirement_rejects_cuda_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    with pytest.raises(RuntimeError, match="CPU wheel required"):
        validate.preflight("lint", "magic", True)
    # CUDA development environments may still run the CPU suite, which hides
    # devices in the child. The wheel assertion is a separate CI requirement.
    validate.preflight("lint", "magic", False)


def _fake_lint_venv(root: Path, torch_version: str) -> Path:
    """A stand-in environment whose tools record how lint.sh called them."""
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").write_text(f"#!/bin/sh\necho {torch_version}\n")
    for name in ("ruff", "basedpyright", "vulture"):
        (bin_dir / name).write_text(f'#!/bin/sh\necho "$0 $*" > "{root}/{name}.argv"\n'
                                    f'echo "$NODE_OPTIONS" > "{root}/{name}.node_options"\n')
    for path in bin_dir.iterdir():
        path.chmod(0o755)
    return root


def _run_lint(venv: Path | None, *args: str,
              node_options: str = "--trace-warnings") -> subprocess.CompletedProcess[str]:
    # NODE_OPTIONS is always the test's own value, never whatever the runner inherited.
    env = {key: value for key, value in os.environ.items() if key != "CAE_LINT_VENV"}
    env["NODE_OPTIONS"] = node_options
    if venv is not None:
        env["CAE_LINT_VENV"] = str(venv)
    return subprocess.run(["bash", "scripts/lint.sh", *args], cwd=validate.ROOT, env=env,
                          capture_output=True, text=True, check=False, timeout=120)


def test_lint_venv_supplies_the_tools_and_basedpyrights_interpreter(tmp_path: Path) -> None:
    pin = validate.ROOT.joinpath("pyproject.toml").read_text().split('cpu = ["torch==')[1].split('"')[0]
    venv = _fake_lint_venv(tmp_path / "pinned", f"{pin}+cpu")
    result = _run_lint(venv, "tests/test_param_count.py")
    assert result.returncode == 0, result.stdout + result.stderr
    # Every tool is the environment's own, and basedpyright resolves imports from it.
    for name in ("ruff", "basedpyright", "vulture"):
        assert (venv / f"{name}.argv").read_text().startswith(f"{venv}/bin/{name} "), name
    assert f"--pythonpath {venv}/bin/python tests/test_param_count.py" in (venv / "basedpyright.argv").read_text()
    assert f"lint environment (CAE_LINT_VENV): python={pin}+cpu torch={pin}+cpu pyproject_pin={pin}" in result.stdout
    assert "WARNING" not in result.stderr
    # Another torch is named, loudly, because its findings are not CI's.
    other = _fake_lint_venv(tmp_path / "other", "2.10.0+cu128")
    result = _run_lint(other, "tests/test_param_count.py")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"WARNING: lint is NOT using the pinned torch (2.10.0+cu128 here, {pin} in pyproject.toml)" in result.stderr


@pytest.mark.parametrize(("caller", "received"), [
    # No caller limit, or a smaller one: 8 GB is appended (node honours the last flag).
    ("--trace-warnings", "--trace-warnings --max-old-space-size=8192"),
    ("--max-old-space-size=4096", "--max-old-space-size=4096 --max-old-space-size=8192"),
    ("--max_old_space_size=2048", "--max_old_space_size=2048 --max-old-space-size=8192"),
    # A caller limit at least as large is left alone.
    ("--max-old-space-size=8192", "--max-old-space-size=8192"),
    ("--trace-warnings --max-old-space-size=16384", "--trace-warnings --max-old-space-size=16384"),
])
def test_lint_gives_basedpyright_at_least_an_8gb_node_heap(tmp_path: Path, caller: str, received: str) -> None:
    # Node's default ~4 GB heap makes basedpyright flush its type cache mid-scan,
    # which reports used `import a.b` statements as unused at random.
    venv = _fake_lint_venv(tmp_path / "venv", "0")
    result = _run_lint(venv, "tests/test_param_count.py", node_options=caller)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (venv / "basedpyright.node_options").read_text().strip() == received
    # Only basedpyright's job gets the flag.
    assert (venv / "ruff.node_options").read_text().strip() == caller


def test_lint_venv_without_the_tools_stops_before_linting(tmp_path: Path) -> None:
    venv = _fake_lint_venv(tmp_path / "partial", "0")
    (venv / "bin/basedpyright").unlink()
    result = _run_lint(venv, "tests/test_param_count.py")
    assert result.returncode == 2
    assert "CAE_LINT_VENV has no executable bin/basedpyright" in result.stderr
    assert not (venv / "ruff.argv").exists()


@pytest.mark.parametrize("matching_prefix", [False, True])
def test_lint_checks_environment_prefix_before_launching_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str], matching_prefix: bool,
) -> None:
    checkout_venv = tmp_path / ".venv"
    checkout_venv.mkdir()
    monkeypatch.setattr(validate, "ROOT", tmp_path)
    # Keep sys.executable unchanged: two environments can point at the same
    # base interpreter while supplying different versions of the lint tools.
    monkeypatch.setattr(sys, "prefix", str(checkout_venv if matching_prefix else tmp_path / "other-env"))
    commands: list[list[str]] = []

    def run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    result = validate.main(["lint", "--threads", "2"])
    output = capsys.readouterr()
    if matching_prefix:
        assert result == 0
        assert commands == [["bash", "scripts/lint.sh"]]
    else:
        assert result == 1
        assert not commands
        assert "lint environment mismatch" in output.err
        assert str(checkout_venv / "bin/python") in output.err
        assert "PASS" not in output.out


def test_pext_cannot_silently_validate_magic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAE_EXPECT_SLIDER_BACKEND", "magic")
    with pytest.raises(SystemExit) as exc:
        validate.main(["pext"])
    assert exc.value.code == 2


def test_backend_mismatch_fails_before_test_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import check_c_extensions_fresh

    monkeypatch.setattr(check_c_extensions_fresh, "check_extensions", lambda _root: [])

    class NativeModule:
        SLIDER_BACKEND = "magic"
        __file__ = str(validate.ROOT / "chess_anti_engine/encoding/_lc0_ext.so")

    monkeypatch.setattr(validate.importlib, "import_module", lambda _name: NativeModule)
    with pytest.raises(RuntimeError, match="expected pext, found magic"):
        validate.preflight("pext", "pext", False)


def test_named_commands_keep_whole_repo_lint_and_full_cpu_scope() -> None:
    assert validate.suite_command("lint") == ["bash", "scripts/lint.sh"]
    command = validate.suite_command("cpu")
    assert command[:3] == [sys.executable, "-m", "pytest"]
    assert command[command.index("-m", 3) + 1] == "not slow"
    assert not any(arg.startswith("tests/") for arg in command)
    command = validate.suite_command("pext")
    paths = [arg for arg in command if arg.startswith("tests/")]
    assert paths
    assert all((validate.ROOT / path).is_file() for path in paths)
    assert "tests/test_slider_tables.py" in command
    assert "tests/test_c_extension_freshness.py" in command


@pytest.mark.parametrize("passes", [True, False])
def test_runner_saves_real_pytest_results_and_timings_even_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, passes: bool,
) -> None:
    probe = tmp_path / "test_probe.py"
    probe.write_text(f"def test_observed_behavior():\n    assert {passes!r}\n")
    previous = tmp_path / "artifacts/validation/cpu.xml"
    previous.parent.mkdir(parents=True)
    previous.write_text("previous run")
    command = [*validate.suite_command("cpu"), str(probe)]
    monkeypatch.setattr(validate, "ROOT", tmp_path)
    monkeypatch.setattr(validate, "preflight", lambda *_args: None)
    monkeypatch.setattr(validate, "suite_command", lambda _suite: command.copy())
    assert validate.main(["cpu", "--threads", "2", "--report-dir", "results"]) == (0 if passes else 1)
    report = ET.parse(tmp_path / "results/cpu.xml")
    cases = report.findall(".//testcase")
    assert len(cases) == 1
    assert cases[0].get("name") == "test_observed_behavior"
    assert float(cases[0].attrib["time"]) >= 0
    assert (cases[0].find("failure") is None) == passes
    assert previous.read_text() == "previous run"


def test_ci_invokes_shared_suites_and_canary_keeps_same_lint_scope() -> None:
    import yaml

    ci: dict[str, Any] = yaml.safe_load((validate.ROOT / ".github/workflows/ci.yml").read_text())
    commands = [step.get("run", "") for job in ci["jobs"].values() for step in job["steps"]]
    for suite in ("cpu", "pext", "capped", "lint", "join-race", "match-no-chess"):
        assert any(f"scripts/validate.py {suite} --require-cpu-wheel" in command for command in commands)
    assert not any("python -m pytest" in command or "ruff check" in command for command in commands)
    canary: dict[str, Any] = yaml.safe_load((validate.ROOT / ".github/workflows/lint-canary.yml").read_text())
    assert any("scripts/validate.py lint --require-cpu-wheel" in step.get("run", "")
               for step in canary["jobs"]["canary"]["steps"])


def test_record_only_fast_path_keeps_the_full_suites_as_the_default() -> None:
    import yaml

    ci: dict[str, Any] = yaml.safe_load((validate.ROOT / ".github/workflows/ci.yml").read_text())
    jobs = ci["jobs"]
    flag = "needs.classify.outputs.records_only"
    assert jobs["classify"]["outputs"] == {
        "records_only": "${{ steps.scope.outputs.records_only }}",
        **{key: f"${{{{ steps.plan.outputs.{key} }}}}" for key in ("scoped", "shards", "matrix", "digest")},
    }
    # The shards run unless the flag is exactly 'true' (unset on any classifier failure),
    # and also when the classify job itself failed.
    shards = jobs["test-shard"]
    assert shards["needs"] == "classify"
    assert shards["if"] == f"${{{{ !cancelled() && {flag} != 'true' }}}}"
    steps = {step.get("name"): step for step in jobs["test"]["steps"]}
    records = steps["Record-reading tests (record-only pull request)"]
    assert records["if"] == f"{flag} == 'true'"
    assert "scripts/validate.py records --require-cpu-wheel" in records["run"]
    scope, plan = (step for step in jobs["classify"]["steps"] if "id" in step)
    assert scope["id"] == "scope"
    # The shard plan may fail open (its outputs stay unset: the full suite runs).
    assert plan["id"] == "plan"
    assert plan["continue-on-error"] is True
    assert plan["run"] == 'python scripts/validate.py cpu --plan >> "$GITHUB_OUTPUT"'
    classify = scope["run"]
    assert "'^docs/experiments/[^/]+\\.md$'" in classify
    assert '[ "$n" -gt 0 ] && [ "$other" -eq 0 ]' in classify
    assert "previous_filename" in classify


def _ci_concurrency_group(github: dict[str, Any], key: str = "group") -> str:
    """ci.yml's concurrency ``key`` for a ``github`` context (the operators it uses only)."""
    import re

    import yaml

    ci: dict[str, Any] = yaml.safe_load((validate.ROOT / ".github/workflows/ci.yml").read_text())

    def value(match: re.Match[str]) -> str:
        found: Any = github
        for key in match.group(1).split("."):
            found = found.get(key) if isinstance(found, dict) else None  # a missing property is null
        return repr(found)

    def format_(text: str, *args: object) -> str:
        return text.format(*args)

    def evaluate(match: re.Match[str]) -> str:
        expression = re.sub(r"\bgithub\.([\w.]+)", value, match.group(1))
        expression = expression.replace("&&", " and ").replace("||", " or ")
        return str(eval(expression, {"format": format_}))

    return re.sub(r"\$\{\{(.*?)\}\}", evaluate, ci["concurrency"][key])


def test_ci_concurrency_never_lets_a_pull_request_run_cancel_a_push_run() -> None:
    # GitHub can deliver a pull_request event late, after the PR merged, with
    # github.ref naming the base branch. Keyed by ref, that stale run cancelled
    # main's push run on 2026-12-02; a PR is keyed by its number instead.
    main = {"workflow": "CI", "ref": "refs/heads/main"}
    push = _ci_concurrency_group({**main, "event_name": "push"})
    late = _ci_concurrency_group({**main, "event_name": "pull_request", "event": {"pull_request": {"number": 7}}})
    manual = _ci_concurrency_group({**main, "event_name": "workflow_dispatch"})
    update = _ci_concurrency_group({"workflow": "CI", "ref": "refs/pull/7/merge", "event_name": "pull_request",
                                    "event": {"pull_request": {"number": 7}}})
    assert push == "ci-CI-refs/heads/main"
    assert manual == "ci-CI-manual-refs/heads/main"
    # A new push to the same PR still supersedes its earlier run.
    assert late == update == "ci-CI-pr-7"


def test_ci_never_cancels_a_started_push_run() -> None:
    # Main's push run holds the only run of the main-only test files, and a burst
    # of merges cancelled four in a row on 2026-12-03. A newer push still replaces
    # one that is waiting; a pull request or manual run still cancels its predecessor.
    main = {"workflow": "CI", "ref": "refs/heads/main"}
    assert _ci_concurrency_group({**main, "event_name": "push"}, "cancel-in-progress") == "False"
    assert _ci_concurrency_group({**main, "event_name": "workflow_dispatch"}, "cancel-in-progress") == "True"
    assert _ci_concurrency_group({"workflow": "CI", "ref": "refs/pull/7/merge", "event_name": "pull_request",
                                  "event": {"pull_request": {"number": 7}}}, "cancel-in-progress") == "True"


def test_ci_shards_the_cpu_suite_and_the_required_check_needs_every_shard() -> None:
    import yaml

    ci: dict[str, Any] = yaml.safe_load((validate.ROOT / ".github/workflows/ci.yml").read_text())
    shards = ci["jobs"]["test-shard"]
    assert shards["strategy"]["fail-fast"] is False
    count = _ci_shard_count()
    assert count == validate.MAX_SHARDS
    assert shards["strategy"]["matrix"]["shard"] == (
        f"${{{{ fromJSON(needs.classify.outputs.matrix || '{json.dumps(list(range(1, count + 1)))}') }}}}")
    steps = {step.get("name"): step for step in shards["steps"]}
    cpu = steps["Ordinary CPU suite (one shard)"]
    assert "if" not in cpu
    # Without a plan: --shard K/10 and no --expect-scope, as before planning existed.
    assert cpu["env"]["SHARDS"] == f"${{{{ needs.classify.outputs.shards || '{count}' }}}}"
    assert cpu["env"]["SCOPE_DIGEST"] == "${{ needs.classify.outputs.digest }}"
    assert cpu["run"] == ('python scripts/validate.py cpu --require-cpu-wheel --shard "${{ matrix.shard }}/$SHARDS" '
                          '${SCOPE_DIGEST:+--expect-scope "$SCOPE_DIGEST"}')
    assert steps["Capped local regression"]["if"] == "matrix.shard == 1"
    assert steps["Upload test timings and results"]["with"]["name"] == "cpu-test-results-shard-${{ matrix.shard }}"
    # `test` is the required check: it always runs, and off the record-only path
    # anything but a successful matrix (failed, cancelled, skipped) fails it.
    test = ci["jobs"]["test"]
    assert test["needs"] == ["classify", "test-shard", "match-no-chess"]
    assert test["if"] == "always()"
    gate = test["steps"][0]
    assert gate["if"] == "needs.classify.outputs.records_only != 'true'"
    assert gate["env"] == {"SHARDS_RESULT": "${{ needs.test-shard.result }}"}
    assert '[ "$SHARDS_RESULT" = "success" ]' in gate["run"].splitlines()
    assert "continue-on-error" not in gate
    # After the gate, the shards' reports must show the serial phase ran tests.
    download, serial = test["steps"][1:3]
    # Checked whenever the whole suite ran (not change-scoped, not record-only).
    assert download["if"] == serial["if"] == f"{gate['if']} && needs.classify.outputs.scoped != 'true'"
    assert download["uses"].startswith("actions/download-artifact@")
    assert download["with"] == {"pattern": "cpu-test-results-shard-*", "path": "shard-reports"}
    assert "shard-reports/*/cpu-serial.xml" in serial["run"]
    assert '[ "$n" -gt 0 ]' in serial["run"].splitlines()[-1]
    assert "continue-on-error" not in download
    assert "continue-on-error" not in serial
    assert "continue-on-error" not in test
    # The no-python-chess job counts too (#1901 review): anything but success
    # off the record-only path fails the required check.
    match = next(step for step in test["steps"] if step.get("name") == "Require the no-python-chess job to have passed")
    assert match["if"] == gate["if"]
    assert match["env"] == {"MATCH_RESULT": "${{ needs.match-no-chess.result }}"}
    assert '[ "$MATCH_RESULT" = "success" ]' in match["run"].splitlines()
    assert "continue-on-error" not in match
    assert ci["jobs"]["match-no-chess"]["if"] == f"${{{{ !cancelled() && {gate['if']} }}}}"


def _ci_shard_count() -> int:
    import yaml

    ci: dict[str, Any] = yaml.safe_load((validate.ROOT / ".github/workflows/ci.yml").read_text())
    # The matrix is `classify`'s plan, falling back to a literal list when there is none.
    fallback = ci["jobs"]["test-shard"]["strategy"]["matrix"]["shard"].split("|| '", 1)[1].split("'", 1)[0]
    matrix = json.loads(fallback)
    assert matrix == list(range(1, len(matrix) + 1))
    return len(matrix)


def test_shards_partition_every_test_file_in_both_phases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Read from the pytest commands the runner launches, one run per shard."""
    monkeypatch.delenv("CAE_TEST_WORKERS", raising=False)
    monkeypatch.setattr(validate, "preflight", lambda *_args: None)
    monkeypatch.setattr(validate, "apply_change_scope", lambda *_args: frozenset())
    seen: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(validate.subprocess, "run", fake_run)
    count = _ci_shard_count()
    # Every file pytest would collect by its default python_files patterns.
    tests = validate.ROOT / "tests"
    collected = sorted({path.relative_to(validate.ROOT).as_posix()
                        for pattern in ("test_*.py", "*_test.py") for path in tests.rglob(pattern)})
    assert len(collected) > 800
    timings = json.loads((validate.ROOT / validate.SHARD_DURATIONS).read_text())
    assigned: list[str] = []
    for index in range(1, count + 1):
        seen.clear()
        assert validate.main(["cpu", "--threads", "auto", "--shard", f"{index}/{count}",
                              "--report-dir", str(tmp_path)]) == 0
        parallel, serial = ([arg for arg in command if arg.startswith("tests/")] for command in seen)
        assert parallel == serial
        assert parallel
        assigned += parallel
    assert sorted(assigned) == collected
    # Files the timings do not list are assigned too, and a stale timing adds nothing.
    extra = [*collected, "tests/test_not_in_the_timings.py", "tests/sub/other_test.py"]
    assert not {*extra[-2:]} & {*timings["serial"], *timings["xdist"]}
    stale = {phase: {**files, "tests/test_deleted_long_ago.py": 500.0} for phase, files in timings.items()}
    for durations in (timings, stale, {}):
        shards = validate.assign_shards(extra, durations, count)
        assert len(shards) == count
        assert sorted(name for shard in shards for name in shard) == sorted(extra)
    assert validate.assign_shards(collected, timings, count) == validate.assign_shards(reversed(collected), timings, count)


@pytest.mark.parametrize("value", ["0/10", "11/10", "1/0", "3", "1/10/2", "a/b", "-1/10", " 1/10", "1.0/10", ""])
def test_shard_rejects_malformed_and_out_of_range_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str,
) -> None:
    def no_launch(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a rejected --shard must not launch anything")

    monkeypatch.setattr(validate, "preflight", no_launch)
    monkeypatch.setattr(validate.subprocess, "run", no_launch)
    with pytest.raises(SystemExit) as exit_info:
        validate.main(["cpu", f"--shard={value}", "--report-dir", str(tmp_path)])
    assert exit_info.value.code == 2


def test_shard_applies_only_to_the_cpu_suite(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        validate.main(["capped", "--shard", "1/2", "--report-dir", str(tmp_path)])
    assert exit_info.value.code == 2
    assert validate.parse_shard("10/10") == (10, 10)


def test_shard_universe_is_recursive_and_takes_both_pytest_name_patterns(
    tmp_path: Path, pytestconfig: pytest.Config,
) -> None:
    for name in ("tests/test_top.py", "tests/sub/test_nested.py", "tests/b_test.py", "tests/sub/deep/c_test.py",
                 "tests/helper.py", "tests/conftest.py", "scripts/test_outside.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    assert validate.shard_universe(tmp_path) == [
        "tests/b_test.py", "tests/sub/deep/c_test.py", "tests/sub/test_nested.py", "tests/test_top.py"]
    # The hand-written universe matches pytest only while these stay as they are.
    assert pytestconfig.getini("testpaths") == ["tests"]
    assert pytestconfig.getini("python_files") == ["test_*.py", "*_test.py"]


@pytest.mark.parametrize(
    ("deselect", "phase_codes", "expected"),
    [
        # pytest exits 5 when a phase selected no test. One empty phase passes
        # when the other ran tests, whichever it is and whatever the files are.
        ((), (5, 0), 0),
        ((), (0, 5), 0),
        ((), (0, 0), 0),
        # A real failure is never hidden by the other phase being empty or green.
        ((), (5, 1), 1),
        ((), (1, 5), 1),
        ((), (0, 2), 2),
        ((), (3, 0), 3),
        ((), (1, 2), 1),
        # A shard that ran nothing at all fails while any of its files is selected.
        ((), (5, 5), 5),
        (("tests/test_b.py",), (5, 5), 5),
        (("tests/test_b.py",), (0, 5), 0),
        # Change scoping deselected every file of the shard.
        (("tests/test_a.py", "tests/test_b.py"), (5, 5), 0),
        (("tests/test_a.py", "tests/test_b.py"), (5, 2), 2),
    ],
)
def test_an_empty_shard_phase_passes_and_a_shard_that_ran_nothing_does_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, deselect: tuple[str, ...],
    phase_codes: tuple[int, int], expected: int,
) -> None:
    monkeypatch.delenv("CAE_TEST_WORKERS", raising=False)
    (tmp_path / "tests").mkdir()
    for stem in ("a", "b"):
        (tmp_path / f"tests/test_{stem}.py").write_text("def test_x():\n    pass\n")
    (tmp_path / validate.SHARD_DURATIONS).write_text("{}")
    monkeypatch.setattr(validate, "ROOT", tmp_path)
    monkeypatch.setattr(validate, "preflight", lambda *_args: None)
    monkeypatch.setattr(validate, "apply_change_scope", lambda *_args: frozenset(deselect))
    codes = iter(phase_codes)
    monkeypatch.setattr(validate.subprocess, "run",
                        lambda command, **_kwargs: subprocess.CompletedProcess(command, next(codes)))
    assert validate.main(["cpu", "--threads", "auto", "--shard", "1/1", "--report-dir", "results"]) == expected
    # Unsharded, an empty phase stays a failure.
    if 5 in phase_codes:
        codes = iter(phase_codes)
        assert validate.main(["cpu", "--threads", "auto", "--report-dir", "results"]) != 0
    # One process for both phases: 5 passes only when no file is selected at all.
    codes = iter((5,))
    single = validate.main(["cpu", "--threads", "2", "--shard", "1/1", "--report-dir", "results"])
    assert single == (0 if len(deselect) == 2 else 5)


_MARK_SERIAL_CONFTEST = """
import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        if "subprocess" in item.path.read_text():
            item.add_marker(pytest.mark.serial)
"""


@pytest.mark.parametrize(
    ("lone_xdist_file", "serial_passes", "expected"),
    [
        # A test file that defines no test (tests/test_run_bootstrap.py was one).
        ('"""Helpers only."""\n', True, 0),
        ("import pytest\n\n\n@pytest.mark.slow\ndef test_x():\n    pass\n", True, 0),
        ('import pytest\n\npytest.skip("not here", allow_module_level=True)\n', True, 0),
        ('"""Helpers only."""\n', False, 1),
    ],
)
def test_a_file_with_no_runnable_test_cannot_fail_its_shard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lone_xdist_file: str, serial_passes: bool, expected: int,
) -> None:
    """Real pytest runs: the only xdist-phase file of a shard selects nothing.

    This failed shard 8/10 once a new file moved the partition so that
    tests/test_run_bootstrap.py, then test-less, was the shard's one non-serial file.
    """
    monkeypatch.delenv("CAE_TEST_WORKERS", raising=False)
    (tmp_path / "tests").mkdir()
    (tmp_path / "conftest.py").write_text(_MARK_SERIAL_CONFTEST)
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    serial\n    slow\n")
    (tmp_path / "tests/test_serial.py").write_text(
        f"import subprocess\n\n\ndef test_runs():\n    assert subprocess and {serial_passes!r}\n")
    (tmp_path / "tests/test_lone.py").write_text(lone_xdist_file)
    (tmp_path / validate.SHARD_DURATIONS).write_text("{}")
    monkeypatch.setattr(validate, "ROOT", tmp_path)
    monkeypatch.setattr(validate, "preflight", lambda *_args: None)
    monkeypatch.setattr(validate, "apply_change_scope", lambda *_args: frozenset())
    # Two phases without needing xdist here: only the split matters, and plain
    # pytest reports an empty selection with the same exit code 5.
    monkeypatch.setattr(validate, "parallel_args", lambda *_args: ["-p", "no:cacheprovider"])
    assert validate.main(["cpu", "--threads", "auto", "--shard", "1/1", "--report-dir", "results"]) == expected
    assert not ET.parse(tmp_path / "results/cpu.xml").findall(".//testcase[@name='test_x']")
    assert len(ET.parse(tmp_path / "results/cpu-serial.xml").findall(".//testcase[@name='test_runs']")) == 1


def test_change_scope_hands_the_shard_the_same_deselection_it_hands_pytest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(validate, "changed_files", lambda *_args: (["docs/x.md"], "ok"))
    monkeypatch.setattr(validate, "script_test_deselection",
                        lambda *_args: (frozenset({"tests/test_b.py"}), "one"))
    main_only: list[object] = []

    def impact(*_args: object, **kwargs: object) -> tuple[frozenset[str], str]:
        main_only.append(kwargs.get("main_only"))
        return frozenset({"tests/test_c.py"}), "two"

    monkeypatch.setattr(validate.test_impact, "impact_deselection", impact)
    env: dict[str, str] = {}
    # A file either rule skips is skipped.
    assert validate.apply_change_scope(env, None, tmp_path) == frozenset({"tests/test_b.py", "tests/test_c.py"})
    assert Path(env[validate.DESELECT_LIST_ENV]).read_text().split() == ["tests/test_b.py", "tests/test_c.py"]
    assert main_only == [validate.MAIN_ONLY_TESTS]  # the map also leaves the main-only files to main
    # The impact map refusing the change set runs everything, whatever the script-only rule says.
    monkeypatch.setattr(validate.test_impact, "impact_deselection",
                        lambda *_args, **_kwargs: (None, "a C source changed"))
    assert validate.apply_change_scope({}, None, tmp_path) == frozenset()
    monkeypatch.setattr(validate, "changed_files", lambda *_args: (None, "not a pull request"))
    assert validate.apply_change_scope({}, None, tmp_path) == frozenset()


def _scoped_tree(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, names: list[str],
                 deselected: frozenset[str] | None) -> None:
    (tmp_path / "tests").mkdir()
    for name in names:
        (tmp_path / name).write_text("def test_x():\n    pass\n")
    (tmp_path / validate.SHARD_DURATIONS).write_text(json.dumps({"serial": dict.fromkeys(names, 60.0), "xdist": {}}))
    monkeypatch.setattr(validate, "ROOT", tmp_path)
    monkeypatch.setattr(validate, "preflight", lambda *_args: None)
    monkeypatch.setattr(validate, "change_scope", lambda *_args: (deselected, "fake"))


def _plan(capsys: pytest.CaptureFixture[str]) -> dict[str, str]:
    assert validate.main(["cpu", "--plan"]) == 0
    return dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())


def test_plan_without_scoping_is_the_full_suite_on_every_shard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    names = [f"tests/test_{index}.py" for index in range(12)]
    _scoped_tree(monkeypatch, tmp_path, names, None)
    monkeypatch.setattr(validate.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("planning runs nothing"))
    plan = _plan(capsys)
    assert plan == {"scoped": "false", "selected": "12", "shards": str(validate.MAX_SHARDS),
                    "matrix": json.dumps(list(range(1, validate.MAX_SHARDS + 1))),
                    "digest": validate.scope_digest(names)}


def test_plan_sizes_a_scoped_selection_and_every_shard_splits_exactly_that_selection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("CAE_TEST_WORKERS", raising=False)
    names = [f"tests/test_{index:02d}.py" for index in range(12)]
    skipped = frozenset(names[::3])
    _scoped_tree(monkeypatch, tmp_path, names, skipped)
    plan = _plan(capsys)
    kept = [name for name in names if name not in skipped]
    count = int(plan["shards"])
    assert plan["scoped"] == "true"
    assert plan["selected"] == str(len(kept))
    assert count == 3  # 8 files of 60 serial seconds fit 180-second shards three ways, not ten
    assert plan["digest"] == validate.scope_digest(kept)
    seen: list[list[str]] = []
    monkeypatch.setattr(validate.subprocess, "run",
                        lambda command, **_kwargs: seen.append(command) or subprocess.CompletedProcess(command, 0))
    ran: list[str] = []
    for index in range(1, count + 1):
        seen.clear()
        assert validate.main(["cpu", "--threads", "auto", "--shard", f"{index}/{count}",
                              "--expect-scope", plan["digest"], "--report-dir", "results"]) == 0
        parallel, serial = ([arg for arg in command if arg.startswith("tests/")] for command in seen)
        assert parallel == serial
        ran += parallel
    assert sorted(ran) == kept
    # Scoped shards name their files explicitly; pytest gets no deselection list to apply.
    assert validate.DESELECT_LIST_ENV not in os.environ


def test_a_shard_whose_selection_differs_from_the_plan_fails_without_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    names = ["tests/test_a.py", "tests/test_b.py"]
    _scoped_tree(monkeypatch, tmp_path, names, frozenset({"tests/test_a.py"}))
    monkeypatch.setattr(validate.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("must not run pytest"))
    stale = validate.scope_digest(names)  # planned before scoping, e.g. a fetch failed only here
    assert validate.main(["cpu", "--threads", "auto", "--shard", "1/1", "--expect-scope", stale,
                          "--report-dir", "results"]) == 1


def test_a_scoped_shard_left_without_files_passes_without_running_pytest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    names = ["tests/test_a.py", "tests/test_b.py"]
    _scoped_tree(monkeypatch, tmp_path, names, frozenset(names))
    monkeypatch.setattr(validate.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("must not run pytest"))
    assert validate.main(["cpu", "--threads", "auto", "--shard", "1/1", "--expect-scope", validate.scope_digest([]),
                          "--report-dir", "results"]) == 0


def test_plan_and_expect_scope_are_refused_outside_their_mode(tmp_path: Path) -> None:
    for argv in (["capped", "--plan"], ["cpu", "--plan", "--shard", "1/2"], ["cpu", "--expect-scope", "ab"]):
        with pytest.raises(SystemExit):
            validate.main([*argv, "--report-dir", str(tmp_path)])


def test_shard_count_fits_the_target_and_the_full_suite_always_gets_every_shard() -> None:
    timings = {"serial": {f"tests/test_s{index}.py": 100.0 for index in range(6)},
               "xdist": {f"tests/test_x{index}.py": 40.0 for index in range(8)}}
    files = sorted({*timings["serial"], *timings["xdist"]})
    assert validate.plan_shard_count(files, timings, scoped=False) == validate.MAX_SHARDS

    def longest(count: int) -> float:
        return max(validate.shard_cost(sum(timings["serial"].get(name, 0.0) for name in shard),
                                       sum(timings["xdist"].get(name, 0.0) for name in shard),
                                       max((timings["xdist"].get(name, 0.0) for name in shard), default=0.0))
                   for shard in validate.assign_shards(files, timings, count))

    count = validate.plan_shard_count(files, timings, scoped=True, target=200.0, setup=0.0)
    assert longest(count) <= 200.0 < longest(count - 1)  # the fewest shards that fit
    assert 1 < count < validate.MAX_SHARDS
    assert validate.plan_shard_count(files[:2], timings, scoped=True, target=1.0) == 2  # never more than files
    assert validate.plan_shard_count([], timings, scoped=True) == 1


@pytest.mark.parametrize(("serial", "unmeasured", "expected"), [
    ([1000.0], 0, 1),  # one file cannot be split, however long
    ([1000.0, *[5.0] * 9], 0, 1),  # one very long file: the rest is cheaper beside it than a second set-up
    ([1000.0, *[30.0] * 9], 0, 2),  # ... until the rest is worth one; never ten shards that all wait for the long file
    ([170.0], 0, 1), ([100.0, 79.0], 0, 1),  # fits the target: no second shard
    ([1000.0] * 30, 0, 10),  # never more than ten, though thirty would pay for their set-up
    ([100.0, 100.0], 0, 2), ([90.0] * 40, 0, 8),  # longest + set-ups: 925 at 7, 890 at 8, 945 at 9, 910 at 10
    ([], 0, 1), ([], 40, 1),  # no timing at all: a second a file
    ([100.0] * 3, 9, 4),  # a file without a timing counts as the median, so the twelve plan like twelve of 100 s
])
def test_a_shard_is_added_only_while_it_shortens_the_longest_by_more_than_its_set_up(
    serial: list[float], unmeasured: int, expected: int,
) -> None:
    timings = {"serial": {f"tests/test_{index}.py": seconds for index, seconds in enumerate(serial)}, "xdist": {}}
    files = [*timings["serial"], *(f"tests/test_new_{index}.py" for index in range(unmeasured))]
    assert validate.plan_shard_count(files, timings, scoped=True) == expected


def test_every_test_that_reads_the_records_is_in_the_records_suite() -> None:
    readers = {f"tests/{path.name}" for path in (validate.ROOT / "tests").glob("test_*.py")
               if "docs/experiments" in path.read_text()}
    assert readers <= set(validate.RECORD_TESTS), sorted(readers - set(validate.RECORD_TESTS))
    assert validate.suite_command("records")[-len(validate.RECORD_TESTS):] == list(validate.RECORD_TESTS)


def test_main_only_test_files_exist_and_are_test_files() -> None:
    # A renamed or deleted entry would silently stop being main-only; keep the list exact.
    universe = set(validate.shard_universe(validate.ROOT))
    assert list(validate.MAIN_ONLY_TESTS) == sorted(set(validate.MAIN_ONLY_TESTS))
    assert set(validate.MAIN_ONLY_TESTS) <= universe, sorted(set(validate.MAIN_ONLY_TESTS) - universe)
    assert not set(validate.MAIN_ONLY_TESTS) & set(validate.RECORD_TESTS)


def test_only_the_cpu_suite_is_spread_across_processes() -> None:
    assert validate.parallel_args("cpu", "auto") == ["-n", "auto", "--dist", "loadfile"]
    assert validate.parallel_args("cpu", "3") == ["-n", "3", "--dist", "loadfile"]
    assert validate.parallel_args("cpu", "1") == []
    for suite in ("capped", "pext", "lint"):
        assert validate.parallel_args(suite, "auto") == []


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--threads", "auto"], ["-n", "auto", "--dist", "loadfile"]),
        (["--threads", "2"], []),
        (["--threads", "2", "--workers", "4"], ["-n", "4", "--dist", "loadfile"]),
        (["--threads", "auto", "--workers", "1"], []),
    ],
)
def test_worker_default_follows_the_thread_regime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str], expected: list[str],
) -> None:
    monkeypatch.delenv("CAE_TEST_WORKERS", raising=False)
    monkeypatch.setattr(validate, "preflight", lambda *_args: None)
    seen: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(validate.subprocess, "run", fake_run)
    assert validate.main(["cpu", *argv, "--report-dir", str(tmp_path)]) == 0
    extra = [arg for arg in seen[0] if arg in {"-n", "--dist", "loadfile"} or arg in {"auto", "4"}]
    assert extra == expected


@pytest.mark.parametrize(
    ("phase_codes", "expected"),
    [((0, 0), 0), ((0, 3), 3), ((3, 0), 3), ((1, 2), 1)],
)
def test_parallel_cpu_run_adds_a_one_process_serial_phase(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, phase_codes: tuple[int, int], expected: int,
) -> None:
    monkeypatch.delenv("CAE_TEST_WORKERS", raising=False)
    monkeypatch.setattr(validate, "preflight", lambda *_args: None)
    seen: list[list[str]] = []
    envs: list[dict[str, str]] = []
    codes = iter(phase_codes)

    def fake_run(command: list[str], *, env: dict[str, str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        envs.append(env)
        return subprocess.CompletedProcess(command, next(codes))

    monkeypatch.setattr(validate.subprocess, "run", fake_run)
    # Either phase's failure is the run's result, and both phases always run.
    assert validate.main(["cpu", "--threads", "auto", "--report-dir", str(tmp_path)]) == expected
    parallel, serial = seen
    # Workers are the parallelism in the xdist phase; the serial phase is uncapped.
    assert envs[0]["CAE_TEST_THREADS"] == envs[0]["OMP_NUM_THREADS"] == "1"
    assert envs[1]["CAE_TEST_THREADS"] == "auto"
    assert parallel[parallel.index("-m", 3) + 1] == "(not slow) and not serial"
    assert serial[serial.index("-m", 3) + 1] == "(not slow) and serial"
    assert "-n" in parallel
    assert "-n" not in serial
    assert f"--junitxml={tmp_path / 'cpu.xml'}" in parallel
    assert f"--junitxml={tmp_path / 'cpu-serial.xml'}" in serial


def test_one_process_cpu_run_keeps_a_single_unsplit_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.delenv("CAE_TEST_WORKERS", raising=False)
    monkeypatch.setattr(validate, "preflight", lambda *_args: None)
    seen: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(validate.subprocess, "run", fake_run)
    assert validate.main(["cpu", "--threads", "2", "--report-dir", str(tmp_path)]) == 0
    (command,) = seen
    assert command[command.index("-m", 3) + 1] == "not slow"


def test_known_files_keep_their_phase_and_the_marker_reaches_their_tests(request: pytest.FixtureRequest) -> None:
    """An empty serial phase passes in a shard, so the marking must not rot unseen."""
    from tests.serial_phase import runs_in_serial_phase

    tests = validate.ROOT / "tests"
    for name in ("test_uci_degrade_gaps_subprocess.py", "test_gpu_gate_take_effect.py",
                 "test_validation_runner.py", "test_selfplay_label_overlap.py"):
        assert runs_in_serial_phase(tests / name), name
    for name in ("test_simple_rl_collect_game_resume.py", "test_param_count.py"):
        assert not runs_in_serial_phase(tests / name), name
    # This file starts processes; tests/conftest.py must have marked this test.
    assert request.node.get_closest_marker("serial") is not None


def test_serial_phase_rule_and_explicit_list(tmp_path: Path) -> None:
    from tests.serial_phase import SERIAL_TEST_FILES, runs_in_serial_phase

    missing = sorted(name for name in SERIAL_TEST_FILES if not (validate.ROOT / "tests" / name).is_file())
    assert not missing
    cases = {
        "test_a.py": ("import subprocess\n", True),
        "test_b.py": ("import signal\nsignal.alarm(1)\n", True),
        "test_c.py": ("import threading\nassert threading.enumerate()\n", True),
        "test_d.py": ("import threading\nthreading.Event()\n", False),
        "test_e.py": ("x = 1\n", False),
    }
    for name, (source, expected) in cases.items():
        path = tmp_path / name
        path.write_text(source)
        assert runs_in_serial_phase(path) is expected, name
    listed = tmp_path / sorted(SERIAL_TEST_FILES)[0]
    listed.write_text("x = 1\n")
    assert runs_in_serial_phase(listed)


def test_a_file_that_only_runs_programs_goes_back_to_the_serial_phase_with_a_clock(tmp_path: Path) -> None:
    from tests.serial_phase import RUNS_PROGRAMS_TO_THE_END, runs_in_serial_phase

    for name in sorted(RUNS_PROGRAMS_TO_THE_END):
        assert not runs_in_serial_phase(validate.ROOT / "tests" / name), name
    for number, (line, expected) in enumerate((
        ("", False), ("import time\ntime.sleep(1)\n", True), ("import signal\nsignal.alarm(1)\n", True),
        ("child = subprocess.Popen(['x'])\n", True), ("child.kill()\n", True), ("child.send_signal(2)\n", True),
        ("subprocess.run(['x'], timeout=5)\n", True), ("subprocess.run(['x'], timeout=59.5)\n", True),
        ("subprocess.run(['x'], timeout=60)\n", False), ("subprocess.run(['x'], timeout=300.0)\n", False),
    )):
        path = tmp_path / str(number) / min(RUNS_PROGRAMS_TO_THE_END)
        path.parent.mkdir()
        path.write_text("import subprocess\n" + line)
        assert runs_in_serial_phase(path) is expected, line


def _run_probe_files(tmp_path: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Real pytest with this suite's conftest over the ``test_*_probe.py`` files in ``tmp_path``."""
    from tests._child_env import gpu_free_env

    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider", "-o", "addopts=",
         "--rootdir", str(tmp_path), *arguments, *map(str, sorted(tmp_path.glob("test_*_probe.py")))],
        cwd=tmp_path, env=gpu_free_env({**os.environ, "PYTHONPATH": str(validate.ROOT), "CAE_TEST_THREADS": "auto"}),
        capture_output=True, text=True, timeout=300, check=False)


def _phase_expressions() -> tuple[str, str]:
    parallel, serial = (command[command.index("-m", 3) + 1]
                        for command in validate.split_serial_phase(validate.suite_command("cpu")))
    return parallel, serial


def test_a_test_marked_serial_by_hand_in_a_parallel_file_fails_the_run(tmp_path: Path) -> None:
    """The parallel phase deselects it and the serial phase does not import its file: without the refusal no phase
    runs it and nothing says so."""
    (tmp_path / "test_by_hand_probe.py").write_text(
        "import pytest\ndef test_plain():\n    pass\n@pytest.mark.serial\ndef test_marked():\n    raise AssertionError\n")
    parallel, _ = _phase_expressions()
    done = _run_probe_files(tmp_path, "-m", parallel, "-n", "1", "--dist", "loadfile")
    assert done.returncode not in {0, 5}, done.stdout + done.stderr  # 5, no test ran, passes in a shard
    assert "marked `serial` by hand" in done.stdout, done.stdout + done.stderr
    assert "test_by_hand_probe.py::test_marked" in done.stdout


def test_each_phase_imports_and_runs_only_its_own_files_in_our_order(tmp_path: Path) -> None:
    """Real pytest under the two expressions validate.py passes. The parallel phase hands out the files in the order the
    workers collected them, not the file with the most tests first (xdist's own order)."""
    probe = ("import pathlib\ndef note(text):\n    with pathlib.Path(__file__).with_name('log').open('a') as log:\n"
             "        log.write(text + '\\n')\nnote('import ' + __name__)\n")
    for name, first_line, tests in (("a", "", 1), ("b", "", 4), ("serial", "import subprocess\n", 2)):
        (tmp_path / f"test_{name}_probe.py").write_text(
            first_line + probe + "".join(f"def test_{number}():\n    note(__name__)\n" for number in range(tests)))
    parallel, serial = _phase_expressions()
    ran: list[list[str]] = []
    for arguments in (["-m", parallel, "-n", "1", "--dist", "loadfile"], ["-m", serial]):
        log = tmp_path / "log"
        log.unlink(missing_ok=True)
        done = _run_probe_files(tmp_path, *arguments)
        assert done.returncode == 0, done.stdout + done.stderr
        ran.append(log.read_text().splitlines())
    assert ran == [["import test_a_probe", "import test_b_probe", "test_a_probe", *["test_b_probe"] * 4],
                   ["import test_serial_probe", *["test_serial_probe"] * 2]]


def test_the_longest_files_come_first_and_a_file_keeps_its_order(tmp_path: Path) -> None:
    from tests import conftest

    record = tmp_path / "durations.json"
    record.write_text(json.dumps({"serial": {"tests/test_mid.py": 5.0}, "xdist": {"tests/test_long.py": 9.0,
                                                                                  "tests/test_short.py": 0.1}}))
    items: list[Any] = [SimpleNamespace(path=Path("tests") / f"test_{name}.py", name=number) for number, name in enumerate(
        ("short", "short", "mid", "long", "new", "long"))]
    ordered = conftest.longest_file_first(items, record)
    assert [(item.path.stem, item.name) for item in ordered] == [
        ("test_new", 4), ("test_long", 3), ("test_long", 5), ("test_mid", 2), ("test_short", 0), ("test_short", 1)]
    assert conftest.longest_file_first(items, tmp_path / "missing.json") == items


@pytest.mark.parametrize("argv", [["--threads", "auto"], ["--threads", "2"]])
def test_a_failed_preflight_leaves_no_earlier_serial_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str],
) -> None:
    monkeypatch.delenv("CAE_TEST_WORKERS", raising=False)
    stale = tmp_path / "cpu-serial.xml"
    stale.write_text("earlier PASS")

    def failing_preflight(*_args: object) -> None:
        raise RuntimeError("no cpu wheel")

    monkeypatch.setattr(validate, "preflight", failing_preflight)
    assert validate.main(["cpu", *argv, "--report-dir", str(tmp_path)]) == 1
    assert not stale.exists()


def test_join_race_suite_runs_the_join_tests_and_refuses_an_unexposed_interpreter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    command = validate.suite_command("join-race")
    assert "tests/test_thread_join.py" in command
    assert "tests/test_thread_join_sites.py" in command
    # Real only on 3.10, where asyncio's TimeoutError is not the builtin (#1662 review).
    match_tests = "tests/test_match_vs_uci_aborts_and_nodes.py::"
    for name in ("test_the_timeout_classes_include_asyncio_and_futures_by_identity",
                 "test_a_movetime_hang_is_bounded_by_python_chess_and_aborts_unscored"):
        assert match_tests + name in command
    assert validate.parallel_args("join-race", "auto") == []
    monkeypatch.setattr(validate, "python_version", lambda: (3, 13))
    with pytest.raises(RuntimeError, match=r"CPython < 3\.13"):
        validate.preflight("join-race", "magic", False)


def test_match_no_chess_suite_runs_the_engine_tests_and_refuses_python_chess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    command = validate.suite_command("match-no-chess")
    for path in ("tests/test_uci_no_pychess.py", "tests/test_uci_tb_dropped_names.py",
                 "tests/test_uci_match_install.py"):
        assert path in command
    env = validate.validation_environment("match-no-chess", "2", "magic")
    assert env["DEEPFIN_EXPECT_NO_PYTHON_CHESS"] == "1"
    # The dev environment has python-chess: the suite must refuse, not pass vacuously.
    monkeypatch.setattr(validate.importlib.util, "find_spec", lambda name: object())
    with pytest.raises(RuntimeError, match="without python-chess"):
        validate.preflight("match-no-chess", "magic", False)


def test_every_named_suite_selector_names_an_existing_test() -> None:
    """A renamed or moved test fails here, in the required suite. Otherwise only the suite
    that lists it would notice, and join-race runs on a separate, optional 3.10 leg.

    Only a file, or a file and a top-level ``def`` test (``path::test_x``), is understood. A
    selector naming a class method, an ``async def`` test or a parametrize id fails here, loudly,
    until this check learns that form."""
    import ast

    for selector in (*validate.PEXT_TESTS, *validate.CAPPED_TESTS, *validate.JOIN_RACE_TESTS,
                     *validate.MATCH_NO_CHESS_TESTS, *validate.RECORD_TESTS):
        path, _, name = selector.partition("::")
        source = validate.ROOT / path
        assert source.is_file(), selector
        if name:
            defined = {node.name for node in ast.parse(source.read_text(encoding="utf-8")).body
                       if isinstance(node, ast.FunctionDef)}
            assert name in defined, selector
