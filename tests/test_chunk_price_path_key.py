"""The chunk price is the installed path's, keyed by objects, not addresses (#1791 edge).

Review C on #1791: a `go searchmoves` runs on the classic Gumbel path whatever
is installed, but its chunks were timed under the installed path's topology,
so a classic 16-sim chunk could price the installed path's gos. After #1786
the installed alternatives are the pucv chunker (UseVL), the multi-GPU pool
and RPG. A chunk that ran on another path is now neither judged against nor
folded into the installed path's chunk-time model, and so neither moves the
go gate's price (`fastest_min_chunk_ms`).

Review A on #1800: the topology key was built from ``id()``s, so a replacement
evaluator allocated at a freed one's address kept the old price. Each member
is now keyed by a serial stamped on the object the first time it is seen.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import chess
import pytest

import chess_anti_engine.uci.search as search_module
from chess_anti_engine.inference_cache import EncodedEvalCache
from chess_anti_engine.uci.search import (
    _TOPOLOGY_SERIAL_ATTR,
    SearchWorker,
    _topology_serial,
)
from chess_anti_engine.uci.time_manager import Deadline
from tests.test_native_search_boundaries import _puct_config, _puct_worker
from tests.test_uci_info_line_protocol import _SpreadEvaluator


def _run(worker: SearchWorker, *, nodes: int, root_moves: tuple[str, ...] = ()) -> None:
    worker.reset_tree()
    worker.run(chess.Board(), stop_event=threading.Event(), deadline=Deadline(None),
               max_nodes=nodes, optimum_ms=None, root_moves=root_moves)


def test_a_searchmoves_chunk_beside_the_pucv_chunker_does_not_price_it() -> None:
    worker = _puct_worker(_SpreadEvaluator(), _puct_config())
    try:
        _run(worker, nodes=24)
        assert worker._last_chunk_route == "pucv"
        n_before = worker._cm_n
        assert n_before > 0
        key, model, price = worker._cm_key, list(worker._cm), worker._fastest_min_chunk
        _run(worker, nodes=24, root_moves=("e2e4", "d2d4"))
        assert worker._last_chunk_route == "classic"
        assert worker._cm_n == n_before
        assert worker._cm_key == key
        assert worker._cm == model
        assert worker._fastest_min_chunk == price
        _run(worker, nodes=24)
        assert worker._cm_n > n_before  # an unrestricted chunk still folds in
    finally:
        worker.close()


def test_a_classic_worker_still_prices_its_searchmoves_chunks() -> None:
    """On the classic path a `searchmoves` chunk IS the installed path."""
    worker = SearchWorker(_SpreadEvaluator(), device="cpu", chunk_sims=16)
    try:
        assert worker._installed_chunk_route() == "classic"
        _run(worker, nodes=32, root_moves=("e2e4", "d2d4"))
        assert worker._last_chunk_route == "classic"
        assert worker._cm_n > 0
    finally:
        worker.close()


class _Plain:
    pass


def test_topology_members_are_keyed_by_a_stamped_serial() -> None:
    a, b = _Plain(), _Plain()
    ka, kb = _topology_serial(a), _topology_serial(b)
    assert isinstance(ka, int)
    assert ka != kb
    assert _topology_serial(a) == ka  # stable
    assert vars(a)[_TOPOLOGY_SERIAL_ATTR] == ka
    assert _topology_serial(None) == 0
    slotted = object()  # no __dict__: falls back to a tagged id
    assert _topology_serial(slotted) == ("id", id(slotted))


def test_a_replacement_evaluator_never_inherits_the_price() -> None:
    worker = SearchWorker(_SpreadEvaluator(), device="cpu", chunk_sims=16)
    try:
        before = worker._chunk_rate_topology()
        old = worker._evaluator
        replacement = _SpreadEvaluator()
        worker._evaluator = replacement
        after = worker._chunk_rate_topology()
        assert after != before
        worker._evaluator = old
        assert worker._chunk_rate_topology() == before
    finally:
        worker.close()


class _Ev:
    def __init__(self) -> None:
        self.payload = [0] * 4


def test_an_evaluator_at_a_freed_ones_address_never_keeps_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review A on #1806 (F1): a replacement evaluator allocated at a freed
    one's address must still change the topology key. ``id`` is patched to a
    constant in the search module, so every object "is at the same address"
    deterministically: an ``id()`` key (main's code before #1806) keeps the key
    on every run; the stamped serial changes it. (Was a 200-try free-and-
    reallocate loop: about 33 s in CI with torch loaded, and it could skip.)"""
    monkeypatch.setattr(search_module, "id", lambda _obj: 0x5EED, raising=False)
    w = SimpleNamespace(_evaluator=_Ev(), _pucv=None, _pucv_pool=None, _rpg_pool=None,
                        failed_pool_devices=lambda: ())
    before = SearchWorker._chunk_rate_topology(w)  # pyright: ignore[reportArgumentType]
    w._evaluator = _Ev()  # the old one is freed; its successor reports the same id
    assert search_module.id(w._evaluator) == 0x5EED  # pyright: ignore[reportAttributeAccessIssue]
    assert SearchWorker._chunk_rate_topology(w) != before  # pyright: ignore[reportArgumentType]


def test_a_wrapper_never_reports_its_inner_evaluators_serial() -> None:
    """Review A on #1806 (F2): `EncodedEvalCache.__getattr__` forwards unknown
    attributes to its inner evaluator, so reading the stamp with ``getattr``
    would give a rebuilt cache around a stamped evaluator the inner's serial
    (and the old price). The stamp is read from the object's own ``vars()``."""
    inner = _SpreadEvaluator()
    inner_serial = _topology_serial(inner)
    source = SimpleNamespace(input_extra_features=(), input_history_encoding="none", policy_encoding="lc0_1858",
                             use_dynamic_relations=False)
    cache = EncodedEvalCache(inner, encoding_source=source)
    assert getattr(cache, _TOPOLOGY_SERIAL_ATTR) == inner_serial  # the forwarding is real
    assert _topology_serial(cache) != inner_serial
    assert _topology_serial(EncodedEvalCache(inner, encoding_source=source)) not in {inner_serial, _topology_serial(cache)}
