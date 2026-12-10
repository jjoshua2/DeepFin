"""python-chess as the engine's one remaining oracle, resolved once per
process and OFF every move's clock (#1831 slice 9, #1889 review).

The UCI engine plays without python-chess. One place still uses it when it is
installed: an unreachable (tolerated) root's cross-check
(`engine._movegen_disagreement`), which needs ``chess.Board``. (The SyzygyPath
load report names table files with `utils.syzygy_names`, never python-chess.)

Importing python-chess costs 30-45 ms on a quiet CPU, 95-108 ms under load
(#1889 delta review); a failed import re-scans
``sys.path`` every time (Python does not cache the failure). Done where it is
first needed -- a `position` with an unreachable root -- the import ran while
`position` was handled, and the `go` sent straight after was charged for the
wait ("go waited 31 ms behind earlier commands"): with a binding clock, time
the move did not have. So `resolve` imports it once, caching EITHER
outcome (the module, or the refusal), and the engine calls it from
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
# After `resolve`: the module, or none and the refusal as a sentence.
_modules: dict[str, ModuleType] = {}
_missing: str | None = None


def resolve() -> None:
    """Import python-chess once for this process, and remember the outcome;
    every later call returns at once. Call it only off the clock
    (`Engine.__init__`)."""
    global _resolved_once, _missing
    with _lock:
        if _resolved_once:
            return
        try:
            chess = importlib.import_module("chess")
        except ImportError as exc:
            _missing = f"python-chess is not available ({exc})"
        else:
            _modules["chess"] = chess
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
