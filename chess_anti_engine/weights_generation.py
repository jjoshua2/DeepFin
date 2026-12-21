"""A process-local weights generation per network object, bumped by every declared in-place weight change.

Anything that keeps a network's outputs beyond one call (the cross-ply leaf cache, ``mcts/leaf_cache.py``)
reads the generation into its identity of the network, so results computed before a change are never served
after it. Code that changes a network's weights in place calls ``weights_changed(model)`` after the change and
before the network's next use; the shared loader (``model.load_state_dict_tolerant``) does.

No dependencies beyond the standard library, so the loaders can import it without importing the search.
"""
from __future__ import annotations

import threading
import weakref
from collections.abc import Callable
from typing import Any

# Re-entrant: a garbage collection inside a locked section can run a weakref callback below, which locks.
_LOCK = threading.RLock()
# id(obj) -> (weakref to obj, generation)
_GENERATION_OF: dict[int, tuple[weakref.ref[Any], int]] = {}
# Called with the object after its generation moved (the leaf cache empties that network's cache).
_LISTENERS: list[Callable[[object], None]] = []


def _forget(key: int) -> Callable[[weakref.ref[Any]], None]:
    def callback(ref: weakref.ref[Any]) -> None:
        with _LOCK:
            got = _GENERATION_OF.get(key)
            if got is not None and got[0] is ref:
                del _GENERATION_OF[key]
    return callback


def generation(obj: object | None) -> int:
    """How many weight changes were declared for ``obj`` (0 for one never declared, and for None)."""
    if obj is None:
        return 0
    with _LOCK:
        got = _GENERATION_OF.get(id(obj))
        return got[1] if got is not None and got[0]() is obj else 0


def weights_changed(obj: object) -> int:
    """Declare that ``obj``'s weights changed in place. Returns its new generation.

    ``obj`` must support weak references (every ``torch.nn.Module`` does): the record dies with the object, so
    a later object at the same address starts again at 0.
    """
    key = id(obj)
    with _LOCK:
        got = _GENERATION_OF.get(key)
        if got is not None and got[0]() is obj:
            ref, gen = got[0], got[1] + 1
        else:
            ref, gen = weakref.ref(obj, _forget(key)), 1
        _GENERATION_OF[key] = (ref, gen)
        listeners = list(_LISTENERS)
    for listener in listeners:
        listener(obj)
    return gen


def add_listener(listener: Callable[[object], None]) -> None:
    """Call ``listener(obj)`` after every ``weights_changed(obj)`` (registered once per listener)."""
    with _LOCK:
        if listener not in _LISTENERS:
            _LISTENERS.append(listener)
