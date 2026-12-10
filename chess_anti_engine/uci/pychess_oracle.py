"""python-chess as the engine's two remaining oracles, resolved once per
process and OFF every move's clock (#1831 slice 9, #1889 review).

The UCI engine plays without python-chess. Two places still use it when it is
installed:

- an unreachable (tolerated) root's cross-check (`engine._movegen_disagreement`),
  which needs ``chess.Board``;
- the name of a refused table file in the SyzygyPath load report
  (`tb_root._why_dropped`), which needs ``chess.syzygy``.

Importing python-chess costs 30-45 ms (CPU); a failed import re-scans
``sys.path`` every time (Python does not cache the failure). Done where it is
first needed -- a `position` with an unreachable root -- the import ran while
`position` was handled, and the `go` sent straight after was charged for the
wait ("go waited 31 ms behind earlier commands"): with a binding clock, time
the move did not have. So `resolve` imports both once, caching EITHER
outcome (the modules, or the refusal), and the engine calls it from
`Engine.__init__`. In the
engine process that runs on the build thread before `ready_at`, and every
`go`'s clock starts no earlier than `ready_at` (`__main__._clock_origin`), so
the import is finished before any clock can run. The lookups below NEVER
import: unresolved, they read only modules some other code already imported
(``sys.modules``), and otherwise answer "not available".
"""
from __future__ import annotations

import importlib
import sys
import threading
from types import ModuleType

_lock = threading.Lock()
_resolved_once = False
# After `resolve`: both modules, or neither and the refusal as a sentence.
_modules: dict[str, ModuleType] = {}
_missing: str | None = None


def resolve() -> None:
    """Import python-chess and ``chess.syzygy`` once for this process, and
    remember the outcome; every later call returns at once. Call it only off
    the clock (`Engine.__init__`; SyzygyPath load)."""
    global _resolved_once, _missing
    with _lock:
        if _resolved_once:
            return
        try:
            chess = importlib.import_module("chess")
            syzygy = importlib.import_module("chess.syzygy")
        except ImportError as exc:
            _missing = f"python-chess is not available ({exc})"
        else:
            _modules.update({"chess": chess, "chess.syzygy": syzygy})
        _resolved_once = True


def _resolved(name: str) -> ModuleType | str:
    if not _resolved_once:
        # Not resolved (an `Engine` built without `__init__`, or a direct
        # call from a test or tool): never import here -- this may be on a
        # clock. A module some other code already imported costs nothing.
        module = sys.modules.get(name)
        return module if module is not None else (
            "python-chess was not resolved before this position (no engine was constructed)")
    if _missing is not None:
        return _missing
    return _modules[name]


def board_oracle() -> ModuleType | str:
    """python-chess's ``chess`` module, or why it cannot be used (a
    sentence). Never imports."""
    return _resolved("chess")


def syzygy_oracle() -> ModuleType | str:
    """python-chess's ``chess.syzygy`` module, or why it cannot be used.
    Never imports."""
    return _resolved("chess.syzygy")
