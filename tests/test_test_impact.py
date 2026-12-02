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
