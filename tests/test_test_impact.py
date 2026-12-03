"""The static map that decides which test files a pull request can affect.

Each test builds a small tree with the repository's directory names and checks
which test files :func:`scripts.test_impact.impact_deselection` keeps. A file
the map keeps runs; a file it deselects is skipped on the pull request and runs
only in the full suite on main.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import test_impact


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def _kept(root: Path, changed: list[str]) -> set[str]:
    deselected, reason = test_impact.impact_deselection(changed, root)
    assert deselected is not None, reason
    tests = {path.relative_to(root).as_posix() for path in (root / "tests").rglob("*.py")
             if test_impact.TEST_FILE.match(path.relative_to(root).as_posix())}
    return tests - deselected


_PACKAGE = {
    "chess_anti_engine/__init__.py": "",
    "chess_anti_engine/core/__init__.py": "from .board import Board\nfrom .clock import Clock\n",
    "chess_anti_engine/core/board.py": "from chess_anti_engine.core.rules import legal\n\nclass Board: ...\n",
    "chess_anti_engine/core/rules.py": "def legal(): ...\n",
    "chess_anti_engine/core/clock.py": "class Clock: ...\n",
    "chess_anti_engine/other.py": "VALUE = 1\n",
    "tests/__init__.py": "",
    "tests/test_board.py": "from chess_anti_engine.core import Board\n",
    "tests/test_clock.py": "from chess_anti_engine.core import Clock\n",
    "tests/test_other.py": "import chess_anti_engine.other\n",
    "tests/test_lazy.py": "def test_x():\n    from chess_anti_engine.core.rules import legal\n",
}


def test_a_change_reaches_its_importers_transitively_and_nothing_else(tmp_path: Path) -> None:
    root = _tree(tmp_path, _PACKAGE)
    # rules <- board <- (re-exported by core) <- test_board; test_lazy imports rules inside a function.
    assert _kept(root, ["chess_anti_engine/core/rules.py"]) == {"tests/test_board.py", "tests/test_lazy.py"}
    assert _kept(root, ["chess_anti_engine/other.py"]) == {"tests/test_other.py"}
    assert _kept(root, ["tests/test_clock.py"]) == {"tests/test_clock.py"}


def test_a_package_init_reaches_every_file_that_executes_it(tmp_path: Path) -> None:
    root = _tree(tmp_path, _PACKAGE)
    assert _kept(root, ["chess_anti_engine/core/__init__.py"]) == {
        "tests/test_board.py", "tests/test_clock.py", "tests/test_lazy.py"}
    # Every import executes the top-level package.
    assert _kept(root, ["chess_anti_engine/__init__.py"]) == {
        "tests/test_board.py", "tests/test_clock.py", "tests/test_lazy.py", "tests/test_other.py"}


def test_a_star_import_makes_a_package_depend_on_everything_it_could_bind(tmp_path: Path) -> None:
    root = _tree(tmp_path, {**_PACKAGE, "chess_anti_engine/core/__init__.py": "from .board import *\nfrom .clock import Clock\n"})
    assert "tests/test_clock.py" in _kept(root, ["chess_anti_engine/core/board.py"])


def test_a_deleted_module_still_reaches_its_former_importers(tmp_path: Path) -> None:
    root = _tree(tmp_path, {**_PACKAGE, "tests/test_gone.py": "from chess_anti_engine.gone import thing\n"})
    assert _kept(root, ["chess_anti_engine/gone.py"]) == {"tests/test_gone.py"}


@pytest.mark.parametrize("changed", [
    ".github/workflows/ci.yml", "uv.lock", "pyproject.toml", "setup.py", "tests/conftest.py",
    "chess_anti_engine/conftest.py", "tests/serial_phase.py", "tests/__init__.py",
    "scripts/validate.py", "scripts/test_impact.py",
    # Files the map does not follow: data, configs, C sources, fixtures.
    "configs/pbt2_small.yaml", "chess_anti_engine/encoding/features.c", "tests/data/fixture.json", "Makefile",
])
def test_changes_the_map_cannot_follow_run_everything(tmp_path: Path, changed: str) -> None:
    root = _tree(tmp_path, _PACKAGE)
    deselected, reason = test_impact.impact_deselection(["chess_anti_engine/other.py", changed], root)
    assert deselected is None
    assert changed in reason


def test_no_changed_files_runs_everything(tmp_path: Path) -> None:
    assert test_impact.impact_deselection([], _tree(tmp_path, _PACKAGE))[0] is None


def test_string_literals_that_name_modules_and_files_are_dependencies(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "scripts/__init__.py": "",
        "scripts/run.py": "import chess_anti_engine.other\n",
        "scripts/launch.sh": "python scripts/run.py \"$@\"\n",
        "tests/_fake_engine.py": "print('bestmove')\n",
        "tests/test_cli.py": 'CMD = ["python", "-m", "chess_anti_engine.core.clock"]\n',
        "tests/test_shell.py": 'SCRIPT = "scripts/launch.sh"\n',
        "tests/test_engine.py": 'ENGINE = "_fake_engine.py"\n',
        "tests/test_by_name.py": 'import importlib\nMOD = importlib.import_module("scripts." + "run")\nNAME = "run"\n',
        "tests/test_comment.py": "# chess_anti_engine.core.clock is only mentioned here\n"
                                 "def test_x():\n    \"\"\"Unlike scripts/run.py.\"\"\"\n",
    })
    assert _kept(root, ["chess_anti_engine/core/clock.py"]) == {
        "tests/test_cli.py", "tests/test_clock.py"}
    # The shell script runs run.py, which imports other.
    assert _kept(root, ["chess_anti_engine/other.py"]) == {
        "tests/test_other.py", "tests/test_shell.py", "tests/test_by_name.py"}
    assert _kept(root, ["tests/_fake_engine.py"]) == {"tests/test_engine.py"}


def test_the_package_naming_a_script_in_a_message_does_not_run_it(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "scripts/__init__.py": "",
        "scripts/run.py": "VALUE = 2\n",
        "chess_anti_engine/hint.py": 'HINT = "see scripts/run.py"\n',
        "chess_anti_engine/loader.py": 'import runpy\nRESULT = runpy.run_path("scripts/run.py")\n',
        "tests/test_hint.py": "import chess_anti_engine.hint\n",
        "tests/test_loader.py": "import chess_anti_engine.loader\n",
    })
    assert _kept(root, ["scripts/run.py"]) == {"tests/test_loader.py"}


def test_docs_and_top_level_markdown_reach_only_their_readers(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "docs/model_heads.md": "# heads\n",
        "README.md": "# readme\n",
        "chess_anti_engine/message.py": 'ERROR = "see docs/model_heads.md"\n',
        "tests/test_message.py": "import chess_anti_engine.message\n",
        "tests/test_doc.py": 'from pathlib import Path\nTEXT = Path("docs/model_heads.md").read_text()\n',
        "tests/test_readme.py": 'README = "README.md"\n',
        "tests/test_readme_comment.py": "# README.md describes this\n",
    })
    assert _kept(root, ["docs/model_heads.md"]) == {"tests/test_doc.py"}
    assert _kept(root, ["docs/new_page.md"]) == {"tests/test_doc.py"}
    assert _kept(root, ["README.md"]) == {"tests/test_readme.py"}


def test_a_test_that_walks_the_repository_reads_every_directory(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "tests/test_walker.py": "from pathlib import Path\n"
                                "ROOT = Path(__file__).parents[1]\nFILES = sorted(ROOT.rglob('*.py'))\n",
        "tests/test_ast.py": "import ast\nfrom pathlib import Path\n"
                             "NODES = list(ast.walk(ast.parse(Path(__file__).read_text())))\n",
    })
    assert _kept(root, ["chess_anti_engine/other.py"]) == {"tests/test_other.py", "tests/test_walker.py"}
    assert "tests/test_walker.py" in _kept(root, ["docs/anything.md"])


def test_a_string_naming_a_repository_directory_reads_it(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "tools/__init__.py": "",
        "tools/helper.py": "VALUE = 3\n",
        "tests/test_lists_tools.py": 'from pathlib import Path\nNAMES = sorted(Path("tools").glob("*.py"))\n',
    })
    assert _kept(root, ["tools/helper.py"]) == {"tests/test_lists_tools.py"}


def test_a_relative_dotted_name_resolves_under_the_package(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "tests/test_registry.py": 'import importlib\nMODULES = ["core.clock"]\n'
                                  'LOADED = [importlib.import_module(f"chess_anti_engine.{name}") for name in MODULES]\n',
    })
    assert "tests/test_registry.py" in _kept(root, ["chess_anti_engine/core/clock.py"])


def test_python_the_tokenizer_cannot_read_is_read_as_plain_text(tmp_path: Path) -> None:
    root = _tree(tmp_path, {**_PACKAGE, "tests/test_broken.py": 'X = """unterminated chess_anti_engine.other\n'})
    assert "tests/test_broken.py" in _kept(root, ["chess_anti_engine/other.py"])


def test_running_a_package_as_a_program_depends_on_its_main(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "chess_anti_engine/uci/__init__.py": "",
        "chess_anti_engine/uci/__main__.py": "from chess_anti_engine.other import VALUE\n",
        "tests/test_engine_cli.py": 'CMD = ["python", "-m", "chess_anti_engine.uci"]\n',
        "tests/test_run_module.py": 'import runpy\nrunpy.run_module("chess_anti_engine.uci", run_name="__main__")\n',
        "tests/test_imports_uci.py": "import chess_anti_engine.uci\n",
    })
    assert _kept(root, ["chess_anti_engine/uci/__main__.py"]) == {"tests/test_engine_cli.py", "tests/test_run_module.py"}
    assert {"tests/test_engine_cli.py", "tests/test_run_module.py"} <= _kept(root, ["chess_anti_engine/other.py"])


def test_a_test_that_lists_tracked_files_reads_the_whole_checkout(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "tests/test_tracked.py": "import subprocess\nfrom pathlib import Path\n"
                                 "ROOT = Path(__file__).parents[1]\n"
                                 'FILES = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)\n',
    })
    assert "tests/test_tracked.py" in _kept(root, ["chess_anti_engine/other.py"])
    assert _kept(root, ["CLAUDE.md"]) == {"tests/test_tracked.py"}  # top-level files are tracked files too


def test_what_a_conftest_imports_reaches_every_test_under_it(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "chess_anti_engine/guard.py": "from chess_anti_engine.other import VALUE\n",
        "tests/conftest.py": 'import pytest\n\nPHASES = ["test_clock.py"]\n\n\n@pytest.fixture(autouse=True)\n'
                             "def _guard():\n    from chess_anti_engine import guard\n    yield guard\n",
    })
    everything = {"tests/test_board.py", "tests/test_clock.py", "tests/test_other.py", "tests/test_lazy.py"}
    assert _kept(root, ["chess_anti_engine/other.py"]) == everything
    # A test file the conftest names in a string is not an import of every test.
    assert _kept(root, ["tests/test_clock.py"]) == {"tests/test_clock.py"}


def test_a_script_that_imports_from_a_test_file_depends_on_it(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "scripts/__init__.py": "",
        "scripts/reuse.py": "from tests.test_clock import CASES\n",
        "scripts/mention.py": 'HINT = "see tests/test_board.py"\n',
        "tests/test_reuse.py": "import scripts.reuse\n",
        "tests/test_mention.py": "import scripts.mention\n",
    })
    assert _kept(root, ["tests/test_clock.py"]) == {"tests/test_clock.py", "tests/test_reuse.py"}
    assert _kept(root, ["tests/test_board.py"]) == {"tests/test_board.py"}


def test_the_package_running_a_script_by_a_path_built_from_parts_depends_on_it(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "scripts/__init__.py": "",
        "scripts/arena.py": "VALUE = 2\n",
        "chess_anti_engine/launch.py": 'import sys\nfrom pathlib import Path\nROOT = Path(__file__).parents[1]\n'
                                       'CMD = [sys.executable, str(ROOT / "scripts" / "arena.py")]\n',
        "chess_anti_engine/names.py": 'GPU_SCRIPTS = frozenset({"arena.py"})\n',
        "tests/test_launch.py": "import chess_anti_engine.launch\n",
        "tests/test_names.py": "import chess_anti_engine.names\n",
    })
    assert _kept(root, ["scripts/arena.py"]) == {"tests/test_launch.py"}


def _kept_main_only(root: Path, changed: list[str], main_only: set[str]) -> set[str]:
    deselected, reason = test_impact.impact_deselection(changed, root, main_only=main_only)
    assert deselected is not None, reason
    tests = {path.relative_to(root).as_posix() for path in (root / "tests").rglob("*.py")
             if test_impact.TEST_FILE.match(path.relative_to(root).as_posix())}
    return tests - deselected


def test_a_main_only_test_runs_on_a_pull_request_only_when_touched_directly(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "chess_anti_engine/guard.py": "VALUE = 2\n",
        "scripts/__init__.py": "",
        "scripts/launch.py": "",
        "tests/conftest.py": "import pytest\n\n\n@pytest.fixture(autouse=True)\n"
                             "def _guard():\n    from chess_anti_engine import guard\n    yield guard\n",
        "tests/test_slow.py": "from chess_anti_engine.core.board import Board\n\n"
                              'LAUNCHER = "scripts/launch.py"\n',
    })
    slow = {"tests/test_slow.py"}
    # rules reaches test_slow only through board: an indirect dependency leaves it to main.
    assert _kept(root, ["chess_anti_engine/core/rules.py"]) >= slow
    assert _kept_main_only(root, ["chess_anti_engine/core/rules.py"], slow) == {
        "tests/test_board.py", "tests/test_lazy.py"}
    # The file itself, a module it imports, a file it names, the package its import
    # executes and what its conftest imports are direct.
    for changed in ("tests/test_slow.py", "chess_anti_engine/core/board.py", "scripts/launch.py",
                    "chess_anti_engine/core/__init__.py", "chess_anti_engine/guard.py"):
        assert "tests/test_slow.py" in _kept_main_only(root, [changed], slow), changed
    # A file the change does not reach at all stays deselected, main-only or not.
    assert "tests/test_slow.py" not in _kept_main_only(root, ["chess_anti_engine/other.py"], slow)
    # A change set the map refuses still runs everything, main-only files included.
    assert test_impact.impact_deselection(["setup.py"], root, main_only=slow)[0] is None


def test_a_directory_a_main_only_test_reads_is_not_a_direct_dependency(tmp_path: Path) -> None:
    root = _tree(tmp_path, {
        **_PACKAGE,
        "scripts/__init__.py": "",
        "scripts/tool.py": "",
        "tests/test_walks_scripts.py": 'from pathlib import Path\n\nTOOLS = sorted(Path("scripts").glob("*.py"))\n',
    })
    slow = {"tests/test_walks_scripts.py"}
    assert "tests/test_walks_scripts.py" in _kept(root, ["scripts/tool.py"])
    assert "tests/test_walks_scripts.py" not in _kept_main_only(root, ["scripts/tool.py"], slow)


def test_a_main_only_test_whose_direct_dependency_was_deleted_still_runs(tmp_path: Path) -> None:
    root = _tree(tmp_path, {**_PACKAGE, "tests/test_slow.py": "import chess_anti_engine.gone\n"})
    assert "tests/test_slow.py" in _kept_main_only(root, ["chess_anti_engine/gone.py"], {"tests/test_slow.py"})
