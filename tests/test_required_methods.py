"""The startup gate's tree / CBoard method lists match the package's uses (#1803).

`ext_check.REQUIRED_MCTSTREE_METHODS` / `REQUIRED_CBOARD_METHODS` were kept by
hand, and the coverage scans in `test_c_core_required.py` see module-level
imports and `hasattr` / `getattr` probes on modules, never a method used on an
instance (`tree.repetition_walks(...)`). Review A on #1800 dropped
`repetition_walks` from the list and every test stayed green.

Here the used set is derived from the package: every attribute read
(`<expr>.<name>`, called or not) and every `getattr` / `hasattr` with a literal
name, kept where the name is a method of the built class. Each used method must
be required, baseline (`ext_check.BASELINE_*_METHODS`: every admitted build has
it) or, for CBoard, selfcheck's engine-only extra; each listed one must still be
used. Name matching is approximate (another class may share a name): a false
"used" only asks for a baseline line, never a silent pass.
"""
from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

import pytest

from chess_anti_engine import ext_check
from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.uci import selfcheck

PACKAGE = Path(__file__).resolve().parent.parent / "chess_anti_engine"


@cache
def _used_names() -> frozenset[str]:
    names: set[str] = set()
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                names.add(node.attr)
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id in {"getattr", "hasattr"} and len(node.args) >= 2
                  and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
                names.add(node.args[1].value)
    return frozenset(names)


def _methods(cls: type) -> set[str]:
    return {n for n in dir(cls) if not n.startswith("_") and callable(getattr(cls, n))}


CASES = {
    "MCTSTree": (MCTSTree, ext_check.REQUIRED_MCTSTREE_METHODS, (), ext_check.BASELINE_MCTSTREE_METHODS),
    "CBoard": (CBoard, ext_check.REQUIRED_CBOARD_METHODS, selfcheck.UCI_EXTRA_CBOARD_METHODS,
               ext_check.BASELINE_CBOARD_METHODS),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_used_method_is_required_or_baseline(name: str) -> None:
    cls, required, extra, baseline = CASES[name]
    used = _methods(cls) & _used_names()
    unlisted = sorted(used - set(required) - set(extra) - set(baseline))
    assert not unlisted, (
        f"{name} methods the package uses that the startup gate does not check: {unlisted}. "
        f"Add each to ext_check.REQUIRED_{name.upper()}_METHODS, or to BASELINE_{name.upper()}_METHODS "
        "only if it predates the ABI floor"
    )


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_listed_method_is_still_used(name: str) -> None:
    cls, required, extra, baseline = CASES[name]
    used = _methods(cls) & _used_names()
    for label, listed in (("REQUIRED", required), ("extra", extra), ("BASELINE", baseline)):
        stale = sorted(set(listed) - used)
        assert not stale, f"{name} {label} methods with no use left in the package: {stale}"


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_lists_are_disjoint_methods_of_the_class(name: str) -> None:
    cls, required, extra, baseline = CASES[name]
    listed = [*required, *extra, *baseline]
    assert len(listed) == len(set(listed)), sorted({m for m in listed if listed.count(m) > 1})
    assert not set(listed) - _methods(cls), sorted(set(listed) - _methods(cls))
    assert all(isinstance(v, str) and v for v in baseline.values())


def test_the_scan_sees_instance_calls_and_literal_probes() -> None:
    """The two shapes the old scans missed: a method called on an instance and
    a `getattr(tree, "<literal>")` probe (`reset_compact`, `batch_descend_puct_tb`)."""
    used = _used_names()
    assert {"repetition_walks", "root_terminal_actions", "reset_compact", "batch_descend_puct_tb",
            "encode_full"} <= used
    # A name only a stub / C source / test mentions is not "used".
    assert "walker_descend_puct" not in used
    assert "get_children_priors" not in used
