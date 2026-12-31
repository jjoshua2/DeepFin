"""Cross-ply leaf cache for the C Gumbel search: one cache per network, bound to its identity.

Some of the leaves a self-play search evaluates have exactly the encoded input of a leaf the same network
evaluated one or two plies earlier; how many depends on tree reuse and the repetition rule
(docs/simple_rl_loop.md, "Leaf cache"). ``_mcts_tree.LeafEvalCache`` (C) keeps the network's answers for such leaves; this module decides WHICH cache a
search may use and WHAT identity its answers belong to.

THE IDENTITY RULE. Every search computes a 64-bit token for the network the evaluator runs, the evaluator
objects in front of it, the policy temperature and the leaf transport. The C cache serves an entry only to a
search holding the token it was written under, and empties itself when a search arrives with another token.

THE CONTRACT for code that changes a network's weights. Call ``weights_changed(model)``
(``chess_anti_engine/weights_generation.py``; re-exported here) after the change and before the next search.
Swap weights only BETWEEN ``run_gumbel_root_many_c`` calls: a search binds its token when it starts, so a
change during a search mixes the old weights' answers into it (the next search still starts clean: the new
weights generation is part of its token). The shared loader (``model.load_state_dict_tolerant``, which
``load_model_from_checkpoint`` and so the collect and the UCI engine use) and the in-place swap sites
(``inference_threaded``, ``train/async_eval``) call it.

The token also follows the weights by itself, as a backstop for code that forgets:
  * each parameter's and buffer's in-place version counter, storage pointer, dtype, shape and strides
    (``load_state_dict``, no-grad ``copy_``, the foreach optimizers, ``half()``, ``p.data = ...``);
  * a sample of each tensor's contents (its first, middle and last element). This catches writes that leave
    the version counter alone: ``p.data.copy_`` / ``mul_`` / the EMA idiom ``p.data.lerp_``, and fused
    optimizer steps;
  * every module's ``training`` flag (dropout and batch-norm change outputs);
  * every evaluator object's settings: all its attributes that hold a plain value (bool, number, string,
    dtype, device), minus the counters its classes list in ``LEAF_CACHE_VOLATILE_ATTRS`` (a subclass's list
    adds to its bases'). None counts as unset, so an attribute that is None until the first forward builds a
    stream, buffer or graph never changes the token. A new setting enters the token without anyone listing
    it. An unlisted counter empties the cache on every search (no hits, ``clears`` about equal to the
    searches): the safe direction, and a loud one: the first change of each evaluator attribute between two
    searches is logged by name, and the collect flags a process whose cache never hit
    (``leaf_cache_never_hit`` in ``stats.json``). A class whose counters are not listed can refuse the cache
    by name instead (``LEAF_CACHE_UNSUPPORTED``, as ``ThreadedDispatcher`` does).
What the backstop cannot see. A setting that changes outputs must be a plain attribute of an evaluator object
in the walked chain, or the change must be declared with ``weights_changed``: settings held in non-plain
objects (lists, tuples, dicts, enums, dataclasses, numpy scalars, callables), on objects the walk does not
visit (``_eager_graphs``), or as non-tensor attributes of the model's modules (``loop_passes``) are invisible
to the token. The production chain (``DirectGPUEvaluator``; in UCI also ``EncodedEvalCache`` and the
dispatchers) holds none today. Nor can it see a write that bypasses the version counter AND leaves every
sampled element unchanged (a sparse update of a few interior elements, a write from another process through
shared memory).

COST. The model's structure (its module and tensor lists and the sample's one-element views) is read once and
rebuilt only when it changes: every search checks the identities of every module's parameters, buffers and
submodules, then every tensor's storage pointer, dtype, shape and strides, and reads the version counters, the
training flags and the sampled elements.

An evaluator whose network cannot be identified is refused: a broker client (the weights live in another
process), a multi-GPU dispatcher, an AOT-compiled model. The exception is an evaluator that declares
``leaf_cache_identity``: a value that changes whenever its network does. A model holding inference-mode
tensors is refused too: those tensors keep no version counter.

ONE CACHE PER NETWORK. Caches are kept per identity owner (the model, or the declaring evaluator), so the
per-call ``LocalModelEvaluator`` the CPU path builds still finds last ply's cache, and two networks used
alternately in one process each keep their own.

The cache never changes a search: a hit keeps its place in the batch and only loses its row (see the
``LeafEvalCache`` comment in ``_mcts_tree.c``).
"""
from __future__ import annotations

import array
import hashlib
import inspect
import itertools
import logging
import threading
import types
import weakref
from typing import Any, cast

import numpy as np
import torch

from chess_anti_engine.weights_generation import add_listener, generation, weights_changed

__all__ = ["weights_changed"]

# Recommended capacity: about two plies of leaves of one 128-board collect process at 100/16 sims
# (~10k distinct leaves), rounded up to the table's power-of-two size. 16,384 entries are ~9.4 MB.
DEFAULT_CAPACITY = 16_384

# Attribute names evaluators use for the thing they wrap (the inference_cache.resolve_encoding_source walk).
_WRAPPED_ATTRS: tuple[str, ...] = ("model", "_model", "_inner", "_eval", "_evaluator")
_MAX_WRAPPER_DEPTH = 8
DECLARED_IDENTITY_ATTR = "leaf_cache_identity"
# Class attribute: names of instance attributes that change on every call (counters, timings) and do not
# change the evaluator's outputs. Everything else of a plain type is a setting and enters the token.
VOLATILE_ATTRS_ATTR = "LEAF_CACHE_VOLATILE_ATTRS"
# None is not among them: it counts as unset (see _settings).
_SETTING_TYPES: tuple[type, ...] = (bool, int, float, str, torch.dtype, torch.device)
# Class attribute: a reason string. An evaluator class that sets it is refused by name (its counters are not
# listed, so the cache could never hit behind it).
UNSUPPORTED_ATTR = "LEAF_CACHE_UNSUPPORTED"
_MISSING = object()
_UNSET = "<None or not a plain value>"

# Re-entrant: a garbage collection inside a locked section can run a weakref callback below, which locks.
_LOCK = threading.RLock()
_SERIALS = itertools.count(1)
# id(obj) -> (weakref, serial): a serial is never reused, unlike id() after the object dies.
_SERIAL_OF: dict[int, tuple[weakref.ref[Any], int]] = {}
# id(owner) -> (weakref to owner, cache)
_CACHE_OF: dict[int, tuple[weakref.ref[Any], Any]] = {}
# id(model) -> (weakref to model, [its _ModuleState]); rebuilt when its structure or storage changes
_STATE_OF: dict[int, tuple[weakref.ref[Any], list[Any]]] = {}
# Full structure walks so far (tests check that an unchanged model does not take one per search).
_STRUCTURE_BUILDS = [0]
# id(owner) -> (weakref to owner, [the evaluator settings its last search saw])
_LAST_SETTINGS_OF: dict[int, tuple[weakref.ref[Any], list[Any]]] = {}
# (evaluator class, attribute) already reported as changing between searches
_WARNED_SETTINGS: set[tuple[str, str]] = set()
_log = logging.getLogger(__name__)


class UnidentifiableNetwork(ValueError):
    """The network behind an evaluator cannot be identified, so the cache must not serve it."""


def _ext() -> Any:
    """The compiled search module, imported on first use (importing this module does not load the C search).
    ext_check requires every symbol read from it."""
    from chess_anti_engine.mcts import _mcts_tree

    return _mcts_tree


def _new_table(capacity: int) -> Any:
    """A new C table. Tests replace this to force fingerprint collisions."""
    return _ext().LeafEvalCache(int(capacity))


def _forget(key: int, table: dict[int, Any]) -> Any:
    def callback(ref: weakref.ref[Any]) -> None:
        with _LOCK:
            got = table.get(key)
            if got is not None and got[0] is ref:
                del table[key]
    return callback


def _track(obj: object, table: dict[int, tuple[weakref.ref[Any], Any]], fresh: Any) -> tuple[int, Any]:
    """``(key, value)`` of ``obj`` in ``table``, inserting ``fresh()`` for an object not seen before. Caller holds
    _LOCK."""
    key = id(obj)
    got = table.get(key)
    if got is not None and got[0]() is obj:
        return key, got[1]
    try:
        ref = weakref.ref(obj, _forget(key, table))
    except TypeError as exc:
        raise UnidentifiableNetwork(
            f"leaf cache: cannot track the identity of a {type(obj).__name__} (no weak references)") from exc
    value = fresh()
    table[key] = (ref, value)
    return key, value


def _serial(obj: object) -> int:
    """A process-unique number for ``obj`` that no later object can inherit (``id`` can be reused)."""
    with _LOCK:
        return _track(obj, _SERIAL_OF, lambda: next(_SERIALS))[1]


def _empty_the_cache_of(owner: object) -> None:
    """``weights_changed`` listener: ``owner``'s own cache is emptied at once. (The new weights generation in
    every later token is what covers the rest: a cache keyed by a wrapper of ``owner``, and entries a search
    that started before the change writes after this.)"""
    with _LOCK:
        got = _CACHE_OF.get(id(owner))
        cache = got[1] if got is not None and got[0]() is owner else None
    if cache is not None:
        cache.clear()


add_listener(_empty_the_cache_of)


def _volatile(cls: type) -> frozenset[str]:
    """The counters ``cls`` and its bases list in LEAF_CACHE_VOLATILE_ATTRS: a subclass's list adds to its bases',
    it never shadows them."""
    return frozenset(name for c in cls.__mro__ for name in vars(c).get(VOLATILE_ATTRS_ATTR, ()))


def _settings(node: object) -> tuple[tuple[str, str], ...]:
    """Every attribute of ``node`` holding a plain value, minus the counters its classes list. None counts as
    unset: an attribute that is None until the first forward builds a stream, buffer or graph never changes the
    token, while a change between None and a plain value still does (the attribute appears or disappears)."""
    volatile = _volatile(type(node))
    attrs = getattr(node, "__dict__", {})
    return tuple(sorted((name, repr(value)) for name, value in attrs.items()
                        if name not in volatile and isinstance(value, _SETTING_TYPES)))


def _wrapper_identity(node: object) -> tuple[object, ...]:
    return (f"{type(node).__module__}.{type(node).__qualname__}", _settings(node))


def _element_views(t: torch.Tensor) -> list[torch.Tensor]:
    """One-element views of ``t``'s first, middle and last element. Basic indexing, so each view aliases the
    storage (a ``reshape(-1)`` of a non-contiguous tensor would copy and never see a later write)."""
    n = int(t.numel())
    if n == 0 or t.is_sparse or t.device.type == "meta":
        return []
    d = t.detach()
    if d.dim() == 0:
        return [d.reshape(1)]
    views = []
    for i in sorted({0, n // 2, n - 1}):
        *lead, last = (int(k) for k in np.unravel_index(i, tuple(d.shape)))
        views.append(d[(*lead, slice(last, last + 1))])
    return views


def _structure_signature(modules: list[torch.nn.Module]) -> tuple[int, ...]:
    """The identities of every parameter, buffer and submodule each module holds. The cached state keeps the
    tensors alive and the submodules are checked for liveness first, so no id can be reused unseen."""
    return tuple(id(v) for m in modules for d in (m._parameters, m._buffers, m._modules) for v in d.values())


class _ModuleState:
    """What the token reads of one model that changes only with its structure or its storage: the module and
    tensor lists, the tensors' storage keys, and the one-element views of the content sample. Built by a full
    walk; every search checks it cheaply (the structure signature, then each tensor's storage pointer, dtype,
    shape and strides) and rebuilds it when either check fails. It holds the tensors (so no id or storage address it compares
    against can be reused), so a replaced parameter's old storage stays alive until the next search rebuilds the
    state, or until the model is freed (the table entry goes with it)."""

    __slots__ = ("groups", "keys", "orig", "signature", "static", "subs", "tensors")

    def __init__(self, module: torch.nn.Module) -> None:
        _STRUCTURE_BUILDS[0] += 1
        modules = list(module.modules())
        # Weak: no submodule keeps the model's cache entry alive (the root is passed in on every search).
        self.subs = [weakref.ref(m) for m in modules[1:]]
        self.signature = _structure_signature(modules)
        self.tensors: list[torch.Tensor] = [*module.parameters(), *module.buffers()]
        self.keys = _storage_keys(self.tensors)
        # Constant while the keys match: the storage pointers, dtypes and shapes, hashed once per build.
        self.static = (array.array("Q", [k[0] for k in self.keys]).tobytes()
                       + repr([(k[1], tuple(k[2]), k[3]) for k in self.keys]).encode())
        orig = module._modules.get("_orig_mod")
        self.orig = None if orig is None else weakref.ref(orig)
        groups: dict[tuple[str, torch.dtype], list[torch.Tensor]] = {}
        for t in self.tensors:
            views = _element_views(t)
            if views:
                groups.setdefault((str(t.device), t.dtype), []).extend(views)
        self.groups = [(f"{device}/{dtype}".encode(), views)
                       for (device, dtype), views in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))]

    def modules_now(self, module: torch.nn.Module) -> list[torch.nn.Module]:
        """The root and every submodule, right after a build (they are all alive: the root holds them)."""
        return [module, *cast("list[torch.nn.Module]", [ref() for ref in self.subs])]

    def live_modules(self, module: torch.nn.Module) -> list[torch.nn.Module] | None:
        """The root and every submodule as when the state was built, or None if a submodule has died."""
        modules = [module]
        for ref in self.subs:
            m = ref()
            if m is None:
                return None
            modules.append(m)
        return modules


def _storage_keys(tensors: list[torch.Tensor]) -> list[tuple[int, torch.dtype, torch.Size, tuple[int, ...]]]:
    """Each tensor's storage pointer, dtype, shape and strides: a layout change behind the same pointer and
    shape (``p.data = p.data.t()`` on a square weight) is a new key, so new views and a new token."""
    return [(t.data_ptr(), t.dtype, t.shape, t.stride() if t.layout == torch.strided else ()) for t in tensors]


def _content_sample(state: _ModuleState) -> bytes:
    """The first, middle and last element of every tensor, read through the cached views: one gather and one
    host copy per (device, dtype) group."""
    parts = []
    with torch.no_grad():
        for label, views in state.groups:
            parts.append(label)
            parts.append(torch.cat(views).cpu().view(torch.uint8).numpy().tobytes())
    return b"".join(parts)


def _module_identity(module: torch.nn.Module) -> tuple[object, ...]:
    """The model object, its weights generations, every module's training flag, and a digest of every
    parameter's and buffer's version counter, storage pointer, dtype, shape, strides and sampled contents."""
    with _LOCK:
        box = _track(module, _STATE_OF, lambda: [None])[1]
    state: _ModuleState | None = box[0]
    modules = None if state is None else state.live_modules(module)
    if state is None or modules is None or _structure_signature(modules) != state.signature:
        state = _ModuleState(module)
        modules = state.modules_now(module)
    tensors = state.tensors
    try:
        versions = [t._version for t in tensors]
    except RuntimeError as exc:  # inference tensors keep no version counter
        raise UnidentifiableNetwork(
            "leaf cache: the evaluator's model holds inference-mode tensors, whose in-place updates leave no "
            "trace, so a weight swap could not be detected; leave the leaf cache off for this evaluator"
        ) from exc
    if _storage_keys(tensors) != state.keys:  # p.data = ..., .to(), .half(), swap_tensors, .t(): new views
        state = _ModuleState(module)
        modules = state.modules_now(module)
        versions = [t._version for t in state.tensors]
    box[0] = state
    digest = hashlib.blake2b(digest_size=16)
    digest.update(array.array("q", versions).tobytes())
    digest.update(state.static)
    digest.update(_content_sample(state))
    orig = None if state.orig is None else state.orig()
    return (_serial(module), generation(module), generation(orig), bytes(m.training for m in modules),
            digest.hexdigest())


def _wrapped(node: object) -> object | None:
    """The object ``node`` wraps: one of its OWN attributes named in _WRAPPED_ATTRS, or a property or slot of
    that name. Never a forwarded attribute (a ``__getattr__`` wrapper would hand over its inner evaluator's
    model and skip that evaluator) and never a method (``_eval`` is a common method name)."""
    own = getattr(node, "__dict__", {})
    for name in _WRAPPED_ATTRS:
        static = own.get(name, _MISSING)
        if static is _MISSING:
            static = inspect.getattr_static(type(node), name, None)
            if not isinstance(static, (property, types.MemberDescriptorType)):
                continue
        inner = getattr(node, name, None)
        if inner is not None and inner is not node:
            return inner
    return None


def network_identity(evaluator: object) -> tuple[object, tuple[object, ...]]:
    """``(owner, identity)`` of the network behind ``evaluator``, read live.

    The owner is the object caches are kept per: the first object in the wrapper chain that declares
    ``leaf_cache_identity``, else the torch model the chain ends in. Raises ValueError when neither exists.
    """
    node: object = evaluator
    wrappers: list[tuple[object, ...]] = []
    for _ in range(_MAX_WRAPPER_DEPTH):
        refused = getattr(type(node), UNSUPPORTED_ATTR, None)
        if refused:
            raise UnidentifiableNetwork(f"leaf cache: refused behind {type(node).__name__}: {refused}")
        # Looked up statically: a wrapper that forwards unknown attributes (``__getattr__``, as
        # EncodedEvalCache does) must not lend its inner evaluator's declaration or model to itself.
        if inspect.getattr_static(node, DECLARED_IDENTITY_ATTR, _MISSING) is not _MISSING:
            declared = getattr(node, DECLARED_IDENTITY_ATTR)
            value = declared() if callable(declared) else declared
            if value is None:
                break
            return node, ("declared", _serial(node), generation(node), (*wrappers, _wrapper_identity(node)), repr(value))
        if isinstance(node, torch.nn.Module):
            return node, ("module", tuple(wrappers), _module_identity(node))
        wrappers.append(_wrapper_identity(node))
        inner = _wrapped(node)
        if inner is None:
            break
        node = inner
    raise UnidentifiableNetwork(
        f"leaf cache: cannot identify the network behind {type(evaluator).__name__}: no torch model in its "
        f"wrapper chain ({', '.join(_WRAPPED_ATTRS)}) and no {DECLARED_IDENTITY_ATTR!r}. Without an identity "
        "a net swap could be served stale results; leave the leaf cache off for this evaluator."
    )


def identifiable(evaluator: object) -> bool:
    """Whether ``network_identity`` accepts ``evaluator`` (a caller that must not fail falls back to no cache)."""
    try:
        network_identity(evaluator)
    except UnidentifiableNetwork:
        return False
    return True


def _note_setting_changes(owner: object, identity: tuple[object, ...]) -> None:
    """Log, once per evaluator class and attribute, an evaluator attribute that changed since ``owner``'s last
    search. It changed the token, so the cache was emptied: right for a setting, a lost cache for a counter."""
    current = list(cast("tuple[tuple[str, tuple[tuple[str, str], ...]], ...]",
                        identity[1] if identity[0] == "module" else identity[3]))
    with _LOCK:
        box = _track(owner, _LAST_SETTINGS_OF, lambda: [None])[1]
        previous, box[0] = box[0], current
    if previous is None or len(previous) != len(current):
        return
    for (cls_was, was), (cls, now) in zip(previous, current):
        if cls_was != cls:
            continue
        old, new = dict(was), dict(now)
        for name in sorted(set(old) | set(new)):
            if old.get(name) == new.get(name) or (cls, name) in _WARNED_SETTINGS:
                continue
            _WARNED_SETTINGS.add((cls, name))
            _log.warning(
                "leaf cache: %s.%s changed between two searches (%s -> %s), so the cache was emptied. Right if it "
                "is a setting; if it is a counter or a timing, list it in %s.%s or the cache never hits",
                cls, name, old.get(name, _UNSET), new.get(name, _UNSET), cls.rsplit(".", 1)[-1], VOLATILE_ATTRS_ATTR)


def network_token(identity: tuple[object, ...], *, policy_temp: float, transport: str) -> int:
    """The 64-bit token the C cache binds entries to: the network plus every transform between its output
    and the C search (``policy_temp`` tempers the dense logits in Python; ``transport`` is "dense" or
    "legal_bf16", whose logits are rounded to bf16)."""
    blob = repr((identity, float(policy_temp), str(transport))).encode()
    return int.from_bytes(hashlib.blake2b(blob, digest_size=8).digest(), "little")


def table_capacity(capacity: int) -> int:
    """Entries a ``LeafEvalCache(capacity)`` holds: a power-of-two number of LEAF_CACHE_WAYS-way sets."""
    ways = int(_ext().LEAF_CACHE_WAYS)
    sets = 1
    while sets * ways < int(capacity):
        sets <<= 1
    return sets * ways


def cache_for(owner: object, capacity: int) -> Any:
    """The cache kept for ``owner`` (created on first use; replaced when ``capacity`` asks for another size)."""
    with _LOCK:
        key = id(owner)
        got = _CACHE_OF.get(key)
        if (got is not None and got[0]() is owner
                and int(got[1].stats()["capacity"]) == table_capacity(capacity)):
            return got[1]
        _CACHE_OF.pop(key, None)
        return _track(owner, _CACHE_OF, lambda: _new_table(capacity))[1]


def start_args(
    evaluator: object, *, capacity: int, policy_temp: float, transport: str, tb_probe: object | None,
) -> tuple[Any, int, int]:
    """``(cache, token, tb_max_pieces)``: the three trailing ``start_gumbel_sims`` arguments of one search.

    ``tb_max_pieces`` is the probe's own ``max_pieces``, the same number ``gumbel_c._tb_override`` hands
    ``get_pending_tb_leaves``, so every leaf whose WDL the probe could override is one the cache skips.
    """
    limit = int(_ext().LEAF_CACHE_MAX_CAPACITY)
    if type(capacity) is not int or not 1 <= capacity <= limit:
        raise ValueError(f"leaf cache capacity must be an integer in [1, {limit}], got {capacity!r}")
    owner, identity = network_identity(evaluator)
    _note_setting_changes(owner, identity)
    tb_pieces = 0 if tb_probe is None else int(getattr(tb_probe, "max_pieces", 0))
    return (cache_for(owner, capacity), network_token(identity, policy_temp=policy_temp, transport=transport),
            max(0, tb_pieces))


def counters() -> dict[str, int]:
    """Process-cumulative C counters (all zero while no search used a cache)."""
    return {k: int(v) for k, v in _ext().leaf_cache_counters().items()}


def entries_held() -> int:
    """How many answers the caches of this process hold now."""
    with _LOCK:
        return sum(int(cache.stats()["entries"]) for ref, cache in _CACHE_OF.values() if ref() is not None)


def drop_all() -> int:
    """Forget every cache of this process, so that its next search makes a new one, bound to no network, as in a process that has just started.
    For a process that goes on with another net. Returns how many answers they held."""
    held = entries_held()
    with _LOCK:
        _CACHE_OF.clear()
    return held


def clear_all() -> int:
    """Empty every cache in this process (e.g. a health check that must reach the evaluator). Returns the count."""
    with _LOCK:
        caches = [cache for ref, cache in _CACHE_OF.values() if ref() is not None]
    for cache in caches:
        cache.clear()
    return len(caches)
