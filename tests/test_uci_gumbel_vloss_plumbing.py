"""The UCI classic-Gumbel path must apply virtual loss like its four siblings.

Same defect class as ``tests/test_selfplay_gumbel_batching_plumbing.py``: a
value that is accepted and then silently ignored. ``SearchWorker`` takes
``vloss_weight`` (UCI ``--vloss-weight``, default 3) and hands it to the walker
pool (deleted since, #1786), the multi-GPU pucv pool, the root-parallel Gumbel pool and the pucv
chunker — but ``_run_gumbel_chunk`` passed only ``target_batch``, so the one
path that actually runs Gumbel (``--walkers 1``) ran with ``vloss_weight=0``:
the pre-C17 duplicate-leaf search, where a later halving rep re-walks an
unchanged tree onto a leaf already in flight and back-propagates the same value
twice. The flag existed, the field existed, and neither reached the search.

Assertions run the real ``_run_gumbel_chunk`` and capture what the C entry point
was called with, rather than reading source text: an AST check cannot tell
``vloss_weight=self._vloss_weight`` from ``vloss_weight=0``.
"""
from __future__ import annotations

import ast
import inspect
from typing import Any, cast

import numpy as np

from chess_anti_engine.mcts.gumbel import (
    PLAY_SEARCH_TARGET_BATCH,
    PLAY_SEARCH_VLOSS_WEIGHT,
    GumbelConfig,
)
from chess_anti_engine.position import startpos
from chess_anti_engine.uci import search as search_mod
from chess_anti_engine.uci.search import SearchWorker

# Every place SearchWorker hands a search a virtual-loss weight. A new search
# backend added here without `vloss_weight` is the exact regression this file
# exists for, so the sweep is over the call names rather than line numbers.
_SEARCH_LAUNCH_CALLS = {
    "run_gumbel_root_many_c",
    "MultiGpuPucvConfig",
    "RootParallelGumbelConfig",
    "PucvChunker",
}


def _bare_worker(*, vloss_weight: int, minibatch: int = 0, leaf_cache: int = 0) -> SearchWorker:
    """A SearchWorker carrying only what ``_run_gumbel_chunk`` reads.

    ``__init__`` wants a real evaluator and a compiled-extension ABI check; the
    chunk method itself only touches these fields.
    """
    w = SearchWorker.__new__(SearchWorker)
    w._device = "cpu"
    w._rng = np.random.default_rng(0)
    w._cfg = GumbelConfig(simulations=4)
    # Never called: the C entry point is stubbed out in every test below.
    w._evaluator = cast(Any, object())
    w._root_pol_logits = None
    w._root_wdl_logits = None
    w._root_wdl_tb_probed = False
    w._tree = None
    w._root_id = None
    w._last_gumbel_action_idx = None
    w._minibatch_size = int(minibatch)
    w._vloss_weight = int(vloss_weight)
    w._gumbel_leaf_cache_entries = int(leaf_cache)
    # Mirrors `SearchWorker.__init__`'s unconditional default. NOT a `getattr`
    # fallback at the read site: the real search must never quietly substitute a
    # noise scale nobody set, so 0.0 lives at construction on both sides.
    w._root_noise_scale = 0.0
    w._history_fill = True
    return w


def test_the_bare_worker_sets_every_field_the_chunk_reads() -> None:
    """The fixture is a hand-maintained mirror; this is what stops it drifting.

    ``_bare_worker`` bypasses ``__init__``, so a new ``self._x`` read added to
    ``_run_gumbel_chunk`` surfaces as an ``AttributeError`` inside four
    unrelated virtual-loss tests -- which is how ``_root_noise_scale`` (PR #377)
    turned into four red tests that named neither the field nor the fixture.
    Failing here instead names the missing field directly.

    This checks the TEST DOUBLE, not the product: every real construction path
    goes through ``__init__``, which sets these unconditionally. The only
    production construction is ``uci/__main__.py``'s.

    Scope, stated because an earlier version of this claim was wrong in a way
    that stopped people looking: there are **four** ``__init__``-bypassing
    constructions in the tree, not one --
    ``tests/test_uci_batch_margin.py:23``, this file's :52, and
    ``tests/test_uci_time_manager.py`` :299 and :346 (the latter two via
    ``object.__new__``). ``search.py``'s ``getattr(self, "_rpg_pool", None)``
    exists for them. This guard covers only ``_run_gumbel_chunk``'s fixture;
    the other three do not reach that method, so they are out of its scope
    rather than silently covered by it.
    """
    # Parsed from the MODULE, not `inspect.getsource(method)`: a method's source
    # is indented, and this file's comments sit at column 2 -- below the code --
    # so `textwrap.dedent` cannot straighten it either.
    module = ast.parse(inspect.getsource(search_mod))
    fn = next(
        node for node in ast.walk(module)
        if isinstance(node, ast.FunctionDef) and node.name == "_run_gumbel_chunk"
    )
    reads = {
        node.attr
        for node in ast.walk(fn)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr.startswith("_")
    }
    worker = _bare_worker(vloss_weight=3)
    missing = sorted(
        name for name in reads
        if not hasattr(worker, name) and not hasattr(type(worker), name)
    )
    assert not missing, (
        f"_run_gumbel_chunk reads {missing} but _bare_worker never sets them. "
        "Add them to the fixture with the same default __init__ uses -- do NOT "
        "add a getattr fallback in search.py, which would let a real search run "
        "on a value nobody set."
    )


def _capture_chunk_kwargs(monkeypatch: Any, worker: SearchWorker) -> dict[str, Any]:
    """Run one real ``_run_gumbel_chunk`` and return the C call's kwargs."""
    seen: dict[str, Any] = {}

    def fake_gumbel(**kwargs: Any):
        seen.update(kwargs)
        # (probs, actions, values, masks, tree, root_ids) — the six the caller unpacks.
        return ([None], [0], [0.0], [None], object(), [0])

    monkeypatch.setattr(search_mod, "run_gumbel_root_many_c", fake_gumbel)
    worker._run_gumbel_chunk(4, startpos(), None)
    assert seen, "the C gumbel entry point was never called"
    return seen


def test_the_gumbel_chunk_passes_virtual_loss_to_the_search(monkeypatch: Any) -> None:
    """The defect proper: the kwarg was absent, so the C default 0 applied."""
    kwargs = _capture_chunk_kwargs(monkeypatch, _bare_worker(vloss_weight=3))

    assert "vloss_weight" in kwargs, (
        "the UCI Gumbel path drops vloss_weight again -- every --walkers 1 game "
        "is running the pre-C17 duplicate-leaf search"
    )


def test_the_chunk_passes_the_workers_value_not_a_literal(monkeypatch: Any) -> None:
    """Guards the 'passed but wired to a constant' variant.

    ``vloss_weight=3`` written literally would satisfy the test above while
    leaving ``--vloss-weight`` dead -- which is how ``matrix_weight_decay``
    became decorative.
    """
    kwargs = _capture_chunk_kwargs(monkeypatch, _bare_worker(vloss_weight=7))

    assert kwargs["vloss_weight"] == 7
    assert kwargs["vloss_weight"] != PLAY_SEARCH_VLOSS_WEIGHT


def test_disabling_virtual_loss_still_reaches_the_search(monkeypatch: Any) -> None:
    """0 must survive too: it is the A/B control arm for the C17 measurement."""
    kwargs = _capture_chunk_kwargs(monkeypatch, _bare_worker(vloss_weight=0))

    assert kwargs["vloss_weight"] == 0


def test_the_minibatch_knob_still_reaches_the_search(monkeypatch: Any) -> None:
    """``target_batch`` was already wired; keep it wired next to the new kwarg."""
    kwargs = _capture_chunk_kwargs(monkeypatch, _bare_worker(vloss_weight=3, minibatch=64))

    assert kwargs["target_batch"] == 64


def test_every_search_backend_in_the_worker_is_handed_a_virtual_loss() -> None:
    """A future sixth backend must not repeat the omission.

    Source-level on purpose: this is a coverage claim over call SITES, which is
    not observable from any single search run.
    """
    tree = ast.parse(inspect.getsource(search_mod))
    missing: list[str] = []
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        name = node.func.id
        if name not in _SEARCH_LAUNCH_CALLS:
            continue
        found.add(name)
        if not any(kw.arg == "vloss_weight" for kw in node.keywords):
            missing.append(f"{name} at line {node.lineno}")

    assert found == _SEARCH_LAUNCH_CALLS, (
        f"search backends moved or were renamed: expected {sorted(_SEARCH_LAUNCH_CALLS)}, "
        f"found {sorted(found)}. Re-point this sweep, do not delete it."
    )
    assert not missing, f"search launched without a virtual-loss weight: {missing}"


def test_the_engine_flag_and_the_worker_default_are_the_same_constant() -> None:
    """The UCI default and the arena's 'play' shape must not drift apart.

    ``scripts/arena_standard.py --search-shape play`` claims to reproduce the
    engine's search; it reads PLAY_SEARCH_VLOSS_WEIGHT, so the engine has to be
    reading it too, not a duplicated literal.

    Two halves, because neither alone is enough. The REALIZED default is read
    off the actual parser -- ``_build_parser()`` exists so the CLI can be built
    without starting an engine -- which catches a value that drifted. The
    STRUCTURAL half then requires it to be spelled as the shared constant: a
    literal ``default=3`` is an ``ast.Constant``, agrees with the value check
    today, and drifts silently the day the constant moves.
    """
    from chess_anti_engine.uci import __main__ as uci_main

    sig_default = inspect.signature(SearchWorker.__init__).parameters["vloss_weight"].default
    assert sig_default == PLAY_SEARCH_VLOSS_WEIGHT

    parser_default = {
        a.dest: a.default for a in uci_main._build_parser()._actions
    }["vloss_weight"]
    assert parser_default == PLAY_SEARCH_VLOSS_WEIGHT

    defaults: list[ast.expr] = []
    for node in ast.walk(ast.parse(inspect.getsource(uci_main._build_parser))):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.Constant) and first.value == "--vloss-weight":
            defaults += [kw.value for kw in node.keywords if kw.arg == "default"]

    assert len(defaults) == 1, "--vloss-weight is not declared exactly once"
    assert isinstance(defaults[0], ast.Name), (
        "--vloss-weight has a hard-coded default again; it must read "
        "PLAY_SEARCH_VLOSS_WEIGHT so the engine and the arena cannot diverge"
    )
    assert defaults[0].id == "PLAY_SEARCH_VLOSS_WEIGHT"


def test_the_play_constants_are_todays_engine_behaviour() -> None:
    """Introducing the constants must not have moved the numbers."""
    assert PLAY_SEARCH_VLOSS_WEIGHT == 3  # lc0 default, walker mode since 2026-04
    assert PLAY_SEARCH_TARGET_BATCH == 0  # UCI MinibatchSize default = GSS_GPU_BATCH


def test_the_leaf_cache_knob_reaches_the_search(monkeypatch: Any) -> None:
    """UCI ``GumbelLeafCache`` -> ``set_gumbel_leaf_cache_entries`` -> the C runner's ``leaf_cache_entries``,
    the worker's value (not a literal), 0 included."""
    assert _capture_chunk_kwargs(monkeypatch, _bare_worker(vloss_weight=3, leaf_cache=4096))["leaf_cache_entries"] == 4096
    assert _capture_chunk_kwargs(monkeypatch, _bare_worker(vloss_weight=3))["leaf_cache_entries"] == 0
    worker = _bare_worker(vloss_weight=3)
    worker.set_gumbel_leaf_cache_entries(777)
    kwargs = _capture_chunk_kwargs(monkeypatch, worker)
    assert kwargs["leaf_cache_entries"] == 777
    # An evaluator the cache cannot identify must cost the engine its cache, never its move.
    assert kwargs["leaf_cache_unidentified"] == "off"


class _DispatcherShaped:
    """Shaped like ``DegradingMultiGPUDispatcher``: the networks sit in ``_evals``, which the cache's identity
    walk does not follow, so the network behind it cannot be identified."""

    def __init__(self) -> None:
        self._evals = [object(), object()]
        self.rows = 0

    def evaluate_encoded(self, x: Any, relations: Any = None, **_kw: Any) -> tuple[Any, Any]:
        del relations
        from chess_anti_engine.moves import POLICY_SIZE

        self.rows += len(x)
        return np.zeros((len(x), POLICY_SIZE), np.float32), np.zeros((len(x), 3), np.float32)


def test_an_unidentifiable_evaluator_searches_without_the_cache(monkeypatch: Any, caplog: Any) -> None:
    """The real chunk and the real C search (no stub of the entry point): with the cache on and an evaluator
    the cache cannot identify, every chunk searches (the evaluator answers leaves), the cache counters do not
    move, and the engine warns once, not once per move."""
    import logging

    from chess_anti_engine.mcts import gumbel_c
    from chess_anti_engine.mcts._mcts_tree import leaf_cache_counters

    monkeypatch.setattr(gumbel_c, "_LEAF_CACHE_UNIDENTIFIED_WARNED", set())
    worker = _bare_worker(vloss_weight=3, leaf_cache=4096)
    ev = _DispatcherShaped()
    before = dict(leaf_cache_counters())
    with caplog.at_level(logging.WARNING, logger=gumbel_c.__name__):
        for _ in range(3):
            worker._run_gumbel_chunk(8, startpos(), None, evaluator=ev)
            worker._tree = None
            worker._root_id = None
    assert ev.rows > 0, "the search never reached the evaluator"
    assert dict(leaf_cache_counters()) == before
    warnings = [r for r in caplog.records if "cannot identify the network" in r.getMessage()]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
