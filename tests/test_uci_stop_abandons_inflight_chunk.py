"""`stop` / `ponderhit` abandon the in-flight classic Gumbel chunk between NN batches.

An open-ended phase (ponder, ``go infinite``) has no deadline, so a ``stop``
used to wait for the whole uninterruptible chunk (300-700 ms on CPU at
ChunkSims 2048). Capping every chunk instead cost nps through smaller NN
batches. Now the classic chunk polls the stop event after each NN batch is
backed up and, once set, discards the pending batch unevaluated
(`MCTSTree.abandon_gumbel_sims`): ``stop`` waits for one batch.

Opt-in: only `SearchWorker.run(stop_sensitive=True)` passes the handle; with no
handle `run_gumbel_root_many_c` drains exactly as before (checked here
node-for-node against a never-firing hook).
"""
from __future__ import annotations

import threading
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.moves import index_to_move
from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.time_manager import Deadline
from tests.test_uci_info_line_protocol import _SpreadEvaluator

FEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R2QKB1R w KQ - 0 9"


class _CountingEvaluator(_SpreadEvaluator):
    """`_SpreadEvaluator` that sets ``event`` once it has served ``after`` batches."""

    def __init__(self) -> None:
        self.calls = 0
        self.after: int | None = None
        self.event: threading.Event | None = None

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> Any:
        out = super().evaluate_encoded(x, relations)
        self.calls += 1
        if self.after is not None and self.event is not None and self.calls >= self.after:
            self.event.set()
        return out


def _worker(ev: _CountingEvaluator, *, chunk: int = 256, walkers: int = 1) -> SearchWorker:
    w = SearchWorker(
        ev, device="cpu", chunk_sims=chunk, n_walkers=walkers,
        gumbel_cfg=GumbelConfig(simulations=chunk, topk=16, temperature=0.0, add_noise=False),
    )
    w._minibatch_size = 16  # several NN batches per chunk: boundaries to abandon at
    return w


def _children(tree: MCTSTree, nid: int) -> list[tuple[int, int]]:
    """``[(child node id, visits)]`` of ``nid``'s visited children."""
    actions, visits = tree.get_children_visits(nid)
    out = []
    for a, n in zip(actions.tolist(), visits.tolist(), strict=True):
        if int(n) > 0:
            out.append((int(tree.find_child(nid, int(a))), int(n)))
    return out


def _assert_tree_consistent(tree: MCTSTree, root: int) -> int:
    """No virtual loss anywhere; every visited node's visits are its children's
    plus at most its own evaluation (a half-backed-up simulation breaks this).
    Returns the root's visits as the sum of its children's (completed sims)."""
    leaked = [nid for nid in range(tree.node_count()) if int(tree.get_virtual_loss(nid)) != 0]
    assert not leaked, f"virtual loss left on {len(leaked)} nodes"
    stack = [(root, None)]
    while stack:
        nid, n_self = stack.pop()
        kids = _children(tree, nid)
        if n_self is not None and kids:
            spare = n_self - sum(n for _, n in kids)
            assert spare in (0, 1), (nid, n_self, kids)
        stack.extend((c, n) for c, n in kids if c >= 0)
    return sum(n for _, n in _children(tree, root))


# A fresh worker's first evaluator call is the root eval (one row), made
# before the chunk's drain; the drain's batches follow it.
_ROOT_EVAL_CALLS = 1


def _abandon_after(worker: SearchWorker, ev: _CountingEvaluator, board: chess.Board,
                   batches: int, chunk: int) -> tuple[int, bool]:
    """Run a fresh worker's first classic chunk, told to stop after ``batches``
    drain batches. Returns (completed sims, whether the abandon fired there)."""
    stop = threading.Event()
    ev.calls, ev.after, ev.event = 0, _ROOT_EVAL_CALLS + batches, stop
    before = worker._root_visit_snapshot()
    worker._run_gumbel_chunk(chunk, board, None, None, abandon_event=stop)
    ev.after = ev.event = None
    return worker._root_visits_added(before), ev.calls == _ROOT_EVAL_CALLS + batches


def _batches_in_a_full_chunk(chunk: int) -> int:
    ev = _CountingEvaluator()
    w = _worker(ev, chunk=chunk)
    try:
        w._run_gumbel_chunk(chunk, chess.Board(FEN), None, None)
        return ev.calls - _ROOT_EVAL_CALLS
    finally:
        w.close()


def test_abandoning_at_every_batch_boundary_leaves_a_consistent_reusable_tree() -> None:
    """(a) After an abandon at batch k: no virtual loss, no half backup, the
    abandoned batch is never backed up later (the search is done: `continue`
    refuses, a second abandon is a no-op). (b) The reused tree then continues
    like a control that completed the same number of simulations without an
    abandon: the same simulation count and a visit distribution within the
    natural spread of chunk structure."""
    chunk = 256
    board = chess.Board(FEN)
    n_batches = _batches_in_a_full_chunk(chunk)
    assert n_batches >= 4, n_batches  # several boundaries to abandon at
    fired_somewhere = 0
    for k in range(1, n_batches):
        ev = _CountingEvaluator()
        w = _worker(ev, chunk=chunk)
        try:
            completed, fired = _abandon_after(w, ev, board, k, chunk)
            fired_somewhere += fired
            tree, root = w._tree, w._root_id
            assert tree is not None
            assert root is not None
            assert _assert_tree_consistent(tree, root) == completed
            assert 0 < completed < chunk, (k, completed)
            assert tree.abandon_gumbel_sims() is False  # nothing pending any more
            with pytest.raises(RuntimeError, match="not in needs_eval state"):
                tree.continue_gumbel_sims(np.zeros((1, 4672), np.float32),
                                          np.zeros((1, 3), np.float32))
            # (b) continue on the reused tree, then compare with a control.
            w._run_gumbel_chunk(chunk, board, None, None)
            assert _assert_tree_consistent(tree, root) == completed + chunk
            got = dict(_children(tree, root))
            ev2 = _CountingEvaluator()
            ctl = _worker(ev2, chunk=chunk)
            try:
                ctl._run_gumbel_chunk(completed, board, None, None)
                ctl._run_gumbel_chunk(chunk, board, None, None)
                assert ctl._tree is not None
                assert ctl._root_id is not None
                want = dict(_children(ctl._tree, ctl._root_id))
            finally:
                ctl.close()
            total_got, total_want = sum(got.values()), sum(want.values())
            assert abs(total_got - total_want) <= 2, (k, total_got, total_want)
            # Node ids differ between trees: compare by root action.
            g = _visits_by_action(tree, root)
            c = _visits_by_action(ctl._tree, ctl._root_id)
            tv = 0.5 * sum(abs(g.get(a, 0) / total_got - c.get(a, 0) / total_want)
                           for a in set(g) | set(c))
            # Tolerance from the natural spread of chunk structure: two clean
            # controls whose first chunk differs by one 16-sim step differ by
            # TV 0.02-0.30 on this position (abandon vs control: 0.14-0.32;
            # an abandoned chunk's visits are spread like an early halving
            # round, not concentrated like a finished small search).
            assert tv <= 0.35, (k, tv, g, c)
        finally:
            w.close()
    assert fired_somewhere == n_batches - 1  # every boundary really abandoned


def test_an_abandon_inside_the_full_width_prelude_leaves_nothing_pending() -> None:
    """`root_full_width` runs the chunk as several start/drain phases; a stop in
    an early phase must also discard what the later phases start, not leave
    their batches pending with virtual loss on the tree."""
    board = chess.Board(FEN)
    for k in (1, 2, 3):
        ev = _CountingEvaluator()
        w = SearchWorker(
            ev, device="cpu", chunk_sims=256, n_walkers=1,
            gumbel_cfg=GumbelConfig(simulations=256, topk=16, temperature=0.0,
                                    add_noise=False, root_full_width=True),
        )
        w._minibatch_size = 16
        try:
            completed, _ = _abandon_after(w, ev, board, k, 256)
            assert w._tree is not None
            assert w._root_id is not None
            assert _assert_tree_consistent(w._tree, w._root_id) == completed
            assert w._tree.abandon_gumbel_sims() is False
        finally:
            w.close()


def _visits_by_action(tree: MCTSTree | None, root: int | None) -> dict[int, int]:
    assert tree is not None
    assert root is not None
    actions, visits = tree.get_children_visits(root)
    return {int(a): int(n) for a, n in zip(actions.tolist(), visits.tolist(), strict=True)}


def test_a_hook_that_never_fires_changes_nothing_node_for_node() -> None:
    """With a stop handle that is never set, the search is the no-handle search:
    the same visits per root action, the same Q, the same survivor."""
    board = chess.Board(FEN)
    results = []
    for handle in (None, threading.Event()):
        ev = _CountingEvaluator()
        w = _worker(ev, chunk=512)
        try:
            for _ in range(3):
                w._run_gumbel_chunk(512, board, None, None, abandon_event=handle)
            assert w._tree is not None
            assert w._root_id is not None
            actions, visits, qs = w._tree.get_children_q(w._root_id, 0.0)
            results.append((actions.tolist(), visits.tolist(), np.asarray(qs).tolist(),
                            w._last_gumbel_action_idx, ev.calls))
        finally:
            w.close()
    assert results[0] == results[1]


@pytest.mark.parametrize("walkers", [1, 2])
def test_a_stopped_open_ended_search_answers_with_the_visit_leader(walkers: int) -> None:
    """`stop` in a ponder / `go infinite` phase: the classic chunk abandons at
    the next batch (walkers 2 already stop between walker batches), and the
    answer is the legal visit leader of the completed simulations -- not a
    mid-round halving survivor."""
    board = chess.Board(FEN)
    ev = _CountingEvaluator()
    w = _worker(ev, chunk=2048, walkers=walkers)
    stop = threading.Event()
    ev.after, ev.event = 6, stop
    infos: list[Any] = []
    try:
        result = w.run(board, stop_event=stop, deadline=Deadline(None), max_nodes=None,
                       stop_sensitive=True, info_cb=lambda **f: infos.append(f))
        assert chess.Move.from_uci(result.bestmove_uci) in board.legal_moves
        # `info` stays consistent with the answer: the final line's PV starts
        # with the bestmove and counts the completed simulations.
        assert result.pv and result.pv[0] == result.bestmove_uci
        assert infos, "no info line"
        last = infos[-1]
        assert list(last["pv"])[0] == result.bestmove_uci
        assert last["nodes"] == result.nodes
        tree, root = w._tree, w._root_id
        assert tree is not None
        assert root is not None
        completed = _assert_tree_consistent(tree, root)
        assert 0 < completed < 2048, completed  # stopped inside the first chunk
        assert result.nodes == completed
        visits = _visits_by_action(tree, root)
        leader = max(visits, key=lambda a: visits[a])
        if walkers == 1:
            assert w._last_gumbel_action_idx is None  # no survivor of an unfinished round
            assert result.bestmove_uci == index_to_move(leader, board).uci()
            assert ev.calls <= 6 + 1  # the batch in flight at the stop, at most one more
    finally:
        w.close()


def test_timed_and_node_bounded_searches_never_abandon() -> None:
    """Opt-in: without `stop_sensitive` (a timed move, `go nodes`) a set stop
    event is read only between chunks, as before -- the chunk in flight runs to
    its end."""
    board = chess.Board(FEN)
    ev = _CountingEvaluator()
    w = _worker(ev, chunk=256)
    stop = threading.Event()
    ev.after, ev.event = 2, stop
    try:
        result = w.run(board, stop_event=stop, deadline=Deadline(None), max_nodes=4096)
        assert result.nodes >= 256  # the first chunk ran to completion
        assert w._last_gumbel_action_idx is not None
    finally:
        w.close()
