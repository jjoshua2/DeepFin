"""python-chess, imported on first use (#1831 slice 9).

The UCI engine's import graph runs through modules that also serve
self-play, training and tooling on python-chess boards (``encoding``,
``moves``, ``mcts``, ``tablebase``, ...). Those modules bind the name
``chess`` to THIS module instead of to python-chess::

    if TYPE_CHECKING:
        import chess
    else:
        from chess_anti_engine.utils import lazy_chess as chess

so the type checker still sees python-chess, while at run time each
``chess.<name>`` resolves through `__getattr__` below on its first access:
python-chess is imported then (``chess.<submodule>`` too, for a submodule
such as ``syzygy``), and the value is cached in this module, so every later
access is a plain module-attribute read, as before. Importing one of those
modules therefore imports no python-chess; only code that touches a
python-chess name does.

Module-level code of those modules must not touch one (that would import
python-chess at import time again): the constants they need at import come
from `chess_anti_engine.utils.chess_ints`. ``tests/test_uci_no_pychess.py``
drives the real engine in a subprocess with every ``chess`` import refused.
"""
from __future__ import annotations

import importlib
from typing import Any

# Why python-chess could not be imported, once that is known. Python does not
# cache a failed import (each attempt re-scans sys.path), and attribute probes
# come in floods -- `pickle.whichmodule` walks every module in sys.modules for
# every object Inductor pickles -- so the first failure answers them all.
_unavailable: str | None = None


def __getattr__(name: str) -> Any:
    global _unavailable
    # Dunder probes (``__wrapped__``, ``__path__`` from inspect, pickle,
    # pytest's collection, ...) are not python-chess names: they must not
    # import it.
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(name)
    if _unavailable is not None:
        raise AttributeError(
            f"module 'chess' has no attribute {name!r}: python-chess is not installed ({_unavailable})"
        )
    try:
        chess = importlib.import_module("chess")
    except ImportError as exc:
        _unavailable = str(exc)
        # Without python-chess every name is absent, and says so as an
        # AttributeError: attribute PROBES -- `hasattr`, `getattr(m, n, d)`,
        # `pickle.whichmodule`, which walks every module in sys.modules when
        # Inductor pickles an FX graph for its cache key -- absorb only that.
        # A ModuleNotFoundError here aborted every torch.compile of the engine
        # in a match install (#1901 review). Real `chess.<name>` users still
        # see the cause, chained.
        raise AttributeError(
            f"module 'chess' has no attribute {name!r}: python-chess is not installed ({exc})"
        ) from exc
    try:
        value = getattr(chess, name)
    except AttributeError:
        try:
            value = importlib.import_module(f"chess.{name}")
        except ModuleNotFoundError as exc:
            if exc.name != f"chess.{name}":
                raise
            raise AttributeError(f"module 'chess' has no attribute {name!r}") from None
    globals()[name] = value
    return value
