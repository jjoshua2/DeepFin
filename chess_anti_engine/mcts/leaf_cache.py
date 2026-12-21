"""Cross-ply leaf cache for the C Gumbel search: one cache per network, bound to its identity.

About a fifth of the leaves a self-play search evaluates have exactly the encoded input of a leaf evaluated
one or two plies earlier. ``_mcts_tree.LeafEvalCache`` (C) keeps the network's answers for such leaves; this
module decides WHICH cache a search may use and WHAT identity its answers belong to.

THE IDENTITY RULE. Every search computes a 64-bit token from the network the evaluator runs (the model
object, and each parameter's and buffer's storage pointer and in-place version counter, so a weight load into
the same model changes it), the evaluator classes in front of it, the policy temperature and the leaf
transport. The C cache serves an entry only to a search with the token it was written under and empties
itself when a search arrives with another, so a hit across a net swap -- a new model, a reloaded one, an
in-place ``load_state_dict`` -- is impossible rather than unlikely, and no caller has to remember to clear it.
An evaluator whose network cannot be identified (a broker client: the weights live in another process) is
refused unless it declares ``leaf_cache_identity``: a value that changes whenever its network does.

ONE CACHE PER NETWORK. Caches are kept per identity owner (the model, or the declaring evaluator), so the
per-call ``LocalModelEvaluator`` the CPU path builds still finds last ply's cache, and two networks used
alternately in one process each keep their own.

The cache never changes a search: a hit keeps its place in the batch and only loses its row (see the
``LeafEvalCache`` comment in ``_mcts_tree.c``).
"""
from __future__ import annotations

import hashlib
import itertools
import threading
import weakref
from typing import Any

import torch

from chess_anti_engine.mcts import _mcts_tree as _ext

# The C cache type (ext_check requires it, so every entry point refuses a build without it).
LeafEvalCache: Any = _ext.LeafEvalCache

# Recommended capacity: about two plies of leaves of one 128-board collect process (~10k distinct leaves),
# rounded up to the table's power-of-two size. 16,384 entries are ~9.4 MB.
DEFAULT_CAPACITY = 16_384

# Attribute names evaluators use for the thing they wrap (the inference_cache.resolve_encoding_source walk).
_WRAPPED_ATTRS: tuple[str, ...] = ("model", "_model", "_inner", "_eval", "_evaluator")
_MAX_WRAPPER_DEPTH = 8
# Evaluator settings that change its outputs for the same rows; recorded in the token per wrapper.
_EVALUATOR_OUTPUT_ATTRS: tuple[str, ...] = ("device", "_use_amp", "_amp_dtype")
DECLARED_IDENTITY_ATTR = "leaf_cache_identity"

# Re-entrant: a garbage collection inside a locked section can run a weakref callback below, which locks.
_LOCK = threading.RLock()
_SERIALS = itertools.count(1)
# id(obj) -> (weakref, serial): a serial is never reused, unlike id() after the object dies.
_SERIAL_OF: dict[int, tuple[weakref.ref[Any], int]] = {}
# id(owner) -> (weakref to owner, cache)
_CACHE_OF: dict[int, tuple[weakref.ref[Any], Any]] = {}


def _forget(key: int, table: dict[int, Any]) -> Any:
    def callback(ref: weakref.ref[Any]) -> None:
        with _LOCK:
            got = table.get(key)
            if got is not None and got[0] is ref:
                del table[key]
    return callback


def _serial(obj: object) -> int:
    """A process-unique number for ``obj`` that no later object can inherit (``id`` can be reused)."""
    key = id(obj)
    with _LOCK:
        got = _SERIAL_OF.get(key)
        if got is not None and got[0]() is obj:
            return got[1]
        try:
            ref = weakref.ref(obj, _forget(key, _SERIAL_OF))
        except TypeError as exc:
            raise ValueError(
                f"leaf cache: cannot track the identity of a {type(obj).__name__} (no weak references)"
            ) from exc
        serial = next(_SERIALS)
        _SERIAL_OF[key] = (ref, serial)
        return serial


def _module_identity(module: torch.nn.Module) -> tuple[int, ...]:
    """The model object plus every parameter's and buffer's storage and in-place version."""
    parts = [_serial(module)]
    for tensor in itertools.chain(module.parameters(), module.buffers()):
        try:
            version = int(tensor._version)
        except RuntimeError as exc:  # inference tensors keep no version counter
            raise ValueError(
                "leaf cache: the evaluator's model holds inference-mode tensors, whose in-place updates leave no "
                "trace, so a weight swap could not be detected; leave the leaf cache off for this evaluator"
            ) from exc
        parts.extend((int(tensor.data_ptr()), version, int(tensor.numel())))
    return tuple(parts)


def _wrapper_identity(node: object) -> str:
    settings = tuple(repr(getattr(node, name, None)) for name in _EVALUATOR_OUTPUT_ATTRS)
    return f"{type(node).__module__}.{type(node).__qualname__}{settings}"


def network_identity(evaluator: object) -> tuple[object, tuple[object, ...]]:
    """``(owner, identity)`` of the network behind ``evaluator``, read live.

    The owner is the object caches are kept per: the first object in the wrapper chain that declares
    ``leaf_cache_identity``, else the torch model the chain ends in. Raises ValueError when neither exists.
    """
    node: object = evaluator
    wrappers: list[str] = []
    for _ in range(_MAX_WRAPPER_DEPTH):
        if hasattr(node, DECLARED_IDENTITY_ATTR):
            declared = getattr(node, DECLARED_IDENTITY_ATTR)
            value = declared() if callable(declared) else declared
            if value is None:
                break
            return node, ("declared", _serial(node), tuple(wrappers), repr(value))
        if isinstance(node, torch.nn.Module):
            return node, ("module", tuple(wrappers), _module_identity(node))
        wrappers.append(_wrapper_identity(node))
        for name in _WRAPPED_ATTRS:
            inner = getattr(node, name, None)
            if inner is not None and inner is not node:
                node = inner
                break
        else:
            break
    raise ValueError(
        f"leaf cache: cannot identify the network behind {type(evaluator).__name__}: no torch model in its "
        f"wrapper chain ({', '.join(_WRAPPED_ATTRS)}) and no {DECLARED_IDENTITY_ATTR!r}. Without an identity "
        "a net swap could be served stale results; leave the leaf cache off for this evaluator."
    )


def network_token(identity: tuple[object, ...], *, policy_temp: float, transport: str) -> int:
    """The 64-bit token the C cache binds entries to: the network plus every transform between its output
    and the C search (``policy_temp`` tempers the dense logits in Python; ``transport`` is "dense" or
    "legal_bf16", whose logits are rounded to bf16)."""
    blob = repr((identity, float(policy_temp), str(transport))).encode()
    return int.from_bytes(hashlib.blake2b(blob, digest_size=8).digest(), "little")


def table_capacity(capacity: int) -> int:
    """Entries a ``LeafEvalCache(capacity)`` holds: rounded up to a power-of-two number of LEAF_CACHE_WAYS-way sets."""
    ways = int(_ext.LEAF_CACHE_WAYS)
    sets = 1
    while sets * ways < int(capacity):
        sets <<= 1
    return sets * ways


def cache_for(owner: object, capacity: int) -> Any:
    """The cache kept for ``owner`` (created on first use; replaced when ``capacity`` asks for another size)."""
    key = id(owner)
    with _LOCK:
        got = _CACHE_OF.get(key)
        if (got is not None and got[0]() is owner
                and int(got[1].stats()["capacity"]) == table_capacity(capacity)):
            return got[1]
        cache = LeafEvalCache(int(capacity))
        try:
            ref = weakref.ref(owner, _forget(key, _CACHE_OF))
        except TypeError as exc:
            raise ValueError(f"leaf cache: cannot key a cache on a {type(owner).__name__}") from exc
        _CACHE_OF[key] = (ref, cache)
        return cache


def start_args(
    evaluator: object, *, capacity: int, policy_temp: float, transport: str, tb_probe: object | None,
) -> tuple[Any, int, int]:
    """``(cache, token, tb_max_pieces)``: the three trailing ``start_gumbel_sims`` arguments of one search.

    ``tb_max_pieces`` is the probe's own ``max_pieces``, the same number ``gumbel_c._tb_override`` hands
    ``get_pending_tb_leaves``, so every leaf whose WDL the probe could override is one the cache skips.
    """
    if type(capacity) is not int or not 1 <= capacity <= int(_ext.LEAF_CACHE_MAX_CAPACITY):
        raise ValueError(f"leaf cache capacity must be an integer in [1, {_ext.LEAF_CACHE_MAX_CAPACITY}], got {capacity!r}")
    owner, identity = network_identity(evaluator)
    tb_pieces = 0 if tb_probe is None else int(getattr(tb_probe, "max_pieces", 0))
    return (cache_for(owner, capacity), network_token(identity, policy_temp=policy_temp, transport=transport),
            max(0, tb_pieces))


def counters() -> dict[str, int]:
    """Process-cumulative C counters (all zero while no search used a cache)."""
    return {k: int(v) for k, v in _ext.leaf_cache_counters().items()}


def clear_all() -> int:
    """Empty every cache in this process (e.g. a health check that must reach the evaluator). Returns the count."""
    with _LOCK:
        caches = [cache for ref, cache in _CACHE_OF.values() if ref() is not None]
    for cache in caches:
        cache.clear()
    return len(caches)
