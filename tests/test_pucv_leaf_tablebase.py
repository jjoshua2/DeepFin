"""Native descendants with immutable fake NN outputs, no models or real tables.

Parallel cases require the safe-handle/no-eviction prerequisite (PR1244); source
preparation does not authorize executing these tests with stale native images.
"""

from __future__ import annotations

import dis
import linecache
import sys
import threading
from types import SimpleNamespace

import chess
import chess.syzygy
import numpy as np
import pytest

from chess_anti_engine import tablebase as tbmod
from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.mcts import puct_vl
from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.mcts.puct_tb import descend_batch
from chess_anti_engine.moves.encode import move_to_index
from chess_anti_engine.uci import multi_gpu_pucv_pool as multi
from chess_anti_engine.uci.root_parallel_gumbel import (
    RootParallelGumbelConfig,
    RootParallelGumbelPool,
    _CandidateArena,
    _SearchState,
    _WorkItem,
)
from chess_anti_engine.uci.search import PoolSearchCounts, SearchWorker
from chess_anti_engine.uci.search import _as_position


class Event:
    def __init__(self):
        self.waits = 0

    def synchronize(self):
        self.waits += 1


class RawEvaluator:
    n_slots = 2

    def __init__(self, gather=4):
        self.raw = np.zeros((gather, 3), np.float32)
        self.raw.flags.writeable = False
        self.policy = np.zeros((gather, 4672), np.float32)
        self.policy.flags.writeable = False
        self.inputs = [np.zeros((gather, 146, 8, 8), np.float32) for _ in range(2)]
        self.receipts = []

    def get_input_buffer(self, n, slot=0):
        return self.inputs[slot][:n]

    def evaluate_inplace_async(self, n, *, slot=0):
        del slot
        receipt = (self.policy[:n], self.raw[:n], Event())
        self.receipts.append(receipt)
        return receipt


class Tables:
    def __init__(self, value, *, material="KPvK"):
        self.wdl = {material: object()}
        self.dtz = {}
        self.value = value
        self.positions = []

    def probe_wdl(self, board):
        self.positions.append(board.fen())
        if self.value is None:
            raise chess.syzygy.MissingTableError("controlled missing material")
        return self.value


def probe_for(monkeypatch, value, *, capacity=3):
    tables = Tables(value, material={3: "KPvK", 4: "KRPvK"}[capacity])
    monkeypatch.setattr(tbmod, "get_tablebase", lambda _path: tables)
    probe = tbmod.SyzygyProbe("controlled", max_pieces=capacity)
    assert probe.max_pieces == capacity  # Public constructor must enable this path.
    return probe, tables


def branch(board, moves):
    tree = MCTSTree()
    tree.reserve(1024, 8192)
    root = tree.add_root(0, 0.0, CBoard.from_board(board))
    actions = np.array(
        [move_to_index(chess.Move.from_uci(m), board) for m in moves], np.int32
    )
    tree.expand(root, actions, np.full(len(actions), 1 / len(actions), np.float64))
    return tree, root, actions


def run(kind, evaluator, tree, root, board, probe, *, cache=0, sims=1, gather=1):
    if kind == "single":
        helper = puct_vl.PucvChunker(evaluator, gather=gather, eval_cache_entries=cache)
        return helper.run(tree, root, CBoard.from_board(board), sims, tb_probe=probe)
    with multi.MultiGpuPucvPool(
        multi.MultiGpuPucvConfig(n_gpus=1, gather=gather, eval_cache_entries=cache),
        evaluators=[evaluator],
    ) as pool:
        return pool.run(
            tree=tree,
            root_id=root,
            root_cboard=CBoard.from_board(board),
            target_sims=sims,
            stop_event=threading.Event(),
            tb_probe=probe,
        )


@pytest.mark.parametrize("kind", ["single", "multi"])
@pytest.mark.parametrize("cache", [0, 8])
@pytest.mark.parametrize("turn", [chess.WHITE, chess.BLACK])
@pytest.mark.parametrize(("wdl", "status"), [(2, 1), (-2, -1), (0, 2), (1, 2), (-1, 2)])
def test_actual_descendant_value_solved_sign_and_raw_cache(
    monkeypatch, kind, cache, turn, wdl, status
):
    board = chess.Board(
        "7k/8/8/8/8/8/P7/K7 w - - 0 1" if turn else "k7/p7/8/8/8/8/8/7K b - - 0 1"
    )
    move = "a2a3" if turn else "a7a6"
    expected = board.copy(stack=True)
    expected.push_uci(move)
    probe, tables = probe_for(monkeypatch, wdl)
    evaluator = RawEvaluator()
    tree, root, actions = branch(board, [move])
    assert run(kind, evaluator, tree, root, board, probe, cache=cache) == 1
    child = tree.find_child(root, int(actions[0]))
    assert tables.positions == [expected.fen()]
    assert tree.get_solved_status(child) == status
    assert tree.get_solved_status(root) == (-status if status != 2 else 2)
    assert tree.node_q(root) == pytest.approx(-status if status != 2 else 0)
    assert np.array_equal(evaluator.raw, np.zeros_like(evaluator.raw))
    assert not evaluator.raw.flags.writeable
    assert all(tree.get_virtual_loss(i) == 0 for i in range(tree.node_count()))


@pytest.mark.parametrize("kind", ["single", "multi"])
@pytest.mark.parametrize(("move", "value"), [("a1b1", 2), ("a2a3", None)])
def test_positive_clock_and_missing_legacy_tables_keep_nn(
    monkeypatch, kind, move, value
):
    board = chess.Board("7k/8/8/8/8/8/P7/K7 w - - 0 1")
    probe, tables = probe_for(monkeypatch, value)
    tree, root, actions = branch(board, [move])
    run(kind, RawEvaluator(), tree, root, board, probe)
    assert len(tables.positions) == int(value is None)
    assert tree.get_solved_status(tree.find_child(root, int(actions[0]))) == 0
    assert probe.hits == 0
    assert tree.node_q(root) == pytest.approx(0)
    assert all(tree.get_virtual_loss(i) == 0 for i in range(tree.node_count()))


def test_a_tree_without_the_native_tb_descend_is_refused_not_skipped(monkeypatch):
    """With a live probe the TB descend is required. An extension built without
    ``batch_descend_puct_tb`` must fail loudly; falling back to the plain
    descend would silently skip every tablebase leaf."""
    probe, _ = probe_for(monkeypatch, 2)
    assert probe.max_pieces > 0
    plain_calls: list[tuple] = []
    tree = SimpleNamespace(batch_descend_puct=lambda *args: plain_calls.append(args))
    with pytest.raises(RuntimeError, match="lacks batch_descend_puct_tb"):
        descend_batch(
            tree, 0, CBoard.from_board(chess.Board()), 1, 1.4, 0, 0.2, 0,
            np.empty((1, 146, 8, 8), np.float32), puct_vl._alloc_buffers(1),
            0, None, None, (), probe,
        )
    assert plain_calls == []


def test_native_sparse_snapshots_are_owned_and_off_abi_unchanged(monkeypatch):
    board = chess.Board("7k/8/8/8/8/8/P7/K7 w - - 0 1")
    tree, root, _ = branch(board, ["a2a3", "a1b1"])
    bufs = puct_vl._alloc_buffers(2)
    probe, _ = probe_for(monkeypatch, 2)
    snapshot = descend_batch(
        tree,
        root,
        CBoard.from_board(board),
        2,
        1.4,
        0,
        0.2,
        3,
        np.empty((2, 146, 8, 8), np.float32),
        bufs,
        0,
        None,
        None,
        (),
        probe,
    )
    assert snapshot is not None
    rows, boards = snapshot
    assert rows.tolist() == [0]
    expected = board.copy(stack=True)
    expected.push_uci("a2a3")
    assert boards[0].fen() == expected.fen()
    saved = boards[0].fen()
    puct_vl.release_batch_rows(tree, bufs, 2, vloss_weight=3)
    # A different descend cannot replace the prior call's copied board.
    other, rid, _ = branch(chess.Board(), ["e2e4"])
    other_snapshot = descend_batch(
        other,
        rid,
        CBoard.from_board(chess.Board()),
        1,
        1.4,
        0,
        0.2,
        0,
        np.empty((1, 146, 8, 8), np.float32),
        bufs,
        0,
        None,
        None,
        (),
        probe,
    )
    assert other_snapshot is not None
    assert other_snapshot[1] == []
    assert boards[0].fen() == saved
    old = tree.batch_descend_puct(
        root,
        CBoard.from_board(board),
        1,
        1.4,
        0,
        0.2,
        0,
        np.empty((1, 146, 8, 8), np.float32),
        bufs["leaf_ids"],
        bufs["path_buf"],
        bufs["path_lens"],
        bufs["legal_buf"],
        bufs["legal_lens"],
        bufs["term_qs"],
        bufs["is_term"],
    )
    assert old == 1


@pytest.mark.parametrize("kind", ["single", "multi"])
def test_sparse_rows_keep_positive_clock_pending_slot_separate(monkeypatch, kind):
    board = chess.Board("7k/8/8/8/8/8/P7/K7 w - - 0 1")
    probe, tables = probe_for(monkeypatch, -2)
    tree, root, actions = branch(board, ["a2a3", "a1b1"])
    run(kind, RawEvaluator(), tree, root, board, probe, sims=2, gather=1)
    assert len(tables.positions) == 1
    assert tree.get_solved_status(tree.find_child(root, int(actions[0]))) == -1
    assert tree.get_solved_status(tree.find_child(root, int(actions[1]))) == 0
    assert all(tree.get_virtual_loss(i) == 0 for i in range(tree.node_count()))


@pytest.mark.parametrize("kind", ["single", "multi"])
@pytest.mark.parametrize("cache", [0, 8])
def test_cache_hit_is_raw_and_reprobed_per_fresh_tree(monkeypatch, kind, cache):
    board = chess.Board("7k/8/8/8/8/8/P7/K7 w - - 0 1")
    probe, tables = probe_for(monkeypatch, 2)
    ev = RawEvaluator()
    if kind == "single":
        helper = puct_vl.PucvChunker(ev, gather=1, eval_cache_entries=cache)
    else:
        helper = multi.MultiGpuPucvPool(
            multi.MultiGpuPucvConfig(1, gather=1, eval_cache_entries=cache),
            evaluators=[ev],
        )
    try:
        for value in (2, -2):
            tables.value = value
            tree, root, actions = branch(board, ["a2a3"])
            if isinstance(helper, puct_vl.PucvChunker):
                helper.run(tree, root, CBoard.from_board(board), 1, tb_probe=probe)
            else:
                helper.run(
                    tree=tree,
                    root_id=root,
                    root_cboard=CBoard.from_board(board),
                    target_sims=1,
                    stop_event=threading.Event(),
                    tb_probe=probe,
                )
            assert (
                tree.get_solved_status(tree.find_child(root, int(actions[0])))
                == value // 2
            )
        assert len(ev.receipts) == (1 if cache else 2)
        assert len(tables.positions) == 2
        assert np.array_equal(ev.raw, np.zeros_like(ev.raw))
    finally:
        if isinstance(helper, multi.MultiGpuPucvPool):
            helper.close()


@pytest.mark.parametrize("pawn_move", [True, False])
@pytest.mark.parametrize("turn", [chess.WHITE, chess.BLACK])
@pytest.mark.parametrize(
    ("value", "status"), [(2, 1), (-2, -1), (1, 2), (-1, 2), (None, 0)]
)
def test_rpg_first_forced_candidate_is_probed_before_backprop(
    monkeypatch, turn, value, status, pawn_move
):
    board = chess.Board(
        "7k/8/8/8/8/8/P7/K7 w - - 0 1" if turn else "k7/p7/8/8/8/8/8/7K b - - 0 1"
    )
    move = ("a2a3" if turn else "a7a6") if pawn_move else ("a1b1" if turn else "a8b8")
    status = status if pawn_move else 0
    probe, tables = probe_for(monkeypatch, value)
    tree, root, actions = branch(board, [move])
    cid = tree.find_child(root, int(actions[0]))
    arena = _CandidateArena(int(actions[0]), cid)
    st = _SearchState(
        tree,
        root,
        CBoard.from_board(board),
        board.fen(),
        np.zeros(4672),
        actions,
        0.0,
        tb_probe=probe,
    )
    pool = object.__new__(RootParallelGumbelPool)
    pool._cfg = RootParallelGumbelConfig(1)
    pool._gcfg = GumbelConfig(input_extra_features="v1")
    ev = RawEvaluator()
    assert pool._expand_candidate(ev, arena, st) == 1
    expected = board.copy(stack=True)
    expected.push_uci(move)
    assert tables.positions == ([expected.fen()] if pawn_move else [])
    assert arena.expanded
    assert tree.get_solved_status(cid) == status
    # The proof stops at the candidate; the root is decided by
    # `_resolve_root_solved` (after each phase), which applies the
    # pruned-terminal-draw rule that C propagation cannot.
    assert tree.get_solved_status(root) == 0
    assert pool._resolve_root_solved(st) == (-status if status not in (0, 2) else status)
    assert tree.get_solved_status(root) == (-status if status not in (0, 2) else status)
    assert arena.terminal_value == (
        None if status == 0 else 0 if status == 2 else status
    )
    assert np.array_equal(ev.raw, np.zeros_like(ev.raw))


def test_rpg_descendant_solved_path_includes_global_root(monkeypatch):
    board = chess.Board("7k/8/8/8/1p6/8/P7/K7 w - - 0 1")
    probe, tables = probe_for(monkeypatch, 2)
    ev = RawEvaluator()
    tree, root, actions = branch(board, ["a2a3"])
    cid = tree.find_child(root, int(actions[0]))
    cb = CBoard.from_board(board)
    cb.push_index(int(actions[0]))
    child_board = board.copy(stack=True)
    child_board.push_uci("a2a3")
    reply = move_to_index(chess.Move.from_uci("b4a3"), child_board)
    tree.expand(cid, np.array([reply], np.int32), np.array([1.0]))
    arena = _CandidateArena(int(actions[0]), cid, cb, expanded=True)
    with RootParallelGumbelPool(
        RootParallelGumbelConfig(1, gather=1),
        GumbelConfig(input_extra_features="v1"),
        evaluators=[ev],
    ) as pool:
        pool._state = _SearchState(
            tree,
            root,
            CBoard.from_board(board),
            board.fen(),
            np.zeros(4672),
            actions,
            0,
            tb_probe=probe,
        )
        chunker = pool._chunkers[0]
        assert chunker is not None
        assert (
            pool._run_item(0, ev, chunker, _WorkItem(arena, 1, 0), threading.Event())
            == 1
        )
        # A descendant's proof reaches the candidate only; the global root is
        # resolved from the candidates by `_resolve_root_solved`.
        assert tree.get_solved_status(root) == 0
        st = pool._state
        assert st is not None
        assert pool._resolve_root_solved(st) == 1
    child_board.push_uci("b4a3")
    assert tables.positions == [child_board.fen()]
    assert tree.get_solved_status(cid) == -1
    assert tree.get_solved_status(root) == 1
    assert all(tree.get_virtual_loss(i) == 0 for i in range(tree.node_count()))


@pytest.mark.parametrize("kind", ["single", "multi"])
@pytest.mark.parametrize("boundary", ["registration", "probe", "mark"])
def test_tb_fault_drains_receipts_before_once_only_vl_release(
    monkeypatch, kind, boundary
):
    board = chess.Board("7k/8/8/8/8/8/P7/K7 w - - 0 1")
    probe, _ = probe_for(monkeypatch, 2)
    tree, root, _ = branch(board, ["a2a3"])
    ev = RawEvaluator()
    released, fired = [], []
    original_release = puct_vl.release_batch_rows

    def release(tree_arg, bufs, n, **kwargs):
        assert all(receipt[2].waits >= 1 for receipt in ev.receipts)
        released.append(n)
        return original_release(tree_arg, bufs, n, **kwargs)

    monkeypatch.setattr(puct_vl, "release_batch_rows", release)

    def fail(*_args, **_kwargs):
        raise MemoryError("controlled TB boundary")

    if boundary == "probe":
        monkeypatch.setattr(probe, "apply", fail)
    if boundary == "mark":
        monkeypatch.setattr(
            puct_vl if kind == "single" else multi, "mark_batch_solved", fail
        )
    pipeline = (
        puct_vl.PucvChunker._run_pipelined
        if kind == "single"
        else multi.MultiGpuPucvPool._pipeline_until_done
    )
    instructions = {i.offset: i for i in dis.get_instructions(pipeline)}

    def trace(frame, event, arg):
        del arg
        if frame.f_code is pipeline.__code__:
            frame.f_trace_opcodes = True
            ins = instructions.get(frame.f_lasti)
            line_no = frame.f_lineno
            line = (
                linecache.getline(frame.f_code.co_filename, line_no).strip()
                if line_no is not None
                else ""
            )
            if (
                boundary == "registration"
                and not fired
                and len(ev.receipts) == 2
                and event == "opcode"
                and ins is not None
                and ins.opname == "STORE_SUBSCR"
                and line.startswith("receipts[")
            ):
                fired.append(True)
                raise MemoryError("controlled TB boundary")
        return trace

    previous, previous_threads = sys.gettrace(), threading.gettrace()
    # Only registration needs opcode injection. Probe/mark faults must unwind
    # without a tracer replacing their original exception at a line-less opcode.
    if boundary == "registration":
        sys.settrace(trace)
        threading.settrace(trace)
    try:
        with pytest.raises(MemoryError, match="controlled TB boundary"):
            run(kind, ev, tree, root, board, probe, sims=2, gather=1)
    finally:
        if boundary == "registration":
            sys.settrace(previous)
            threading.settrace(previous_threads)
    assert len(ev.receipts) == 2
    assert sum(released) == (1 if boundary == "mark" else 2)
    assert bool(fired) == (boundary == "registration")
    assert all(tree.get_virtual_loss(i) == 0 for i in range(tree.node_count()))


@pytest.mark.parametrize("route", ["single", "multi", "rpg"])
def test_search_dispatch_passes_the_live_probe_to_each_route(route, monkeypatch):
    worker = object.__new__(SearchWorker)
    board = chess.Board("7k/8/8/8/8/8/P7/K7 w - - 0 1")
    worker._tree, worker._root_id, _ = branch(board, ["a2a3"])
    worker._pucv_cboard = worker._pucv_pool_cboard = CBoard.from_board(board)
    worker._pucv = worker._pucv_pool = worker._rpg_pool = None
    worker._pool_search_counts = PoolSearchCounts()
    observed = []

    def consume(**kwargs):
        observed.append(kwargs["tb_probe"])
        return (0.0, -1) if route == "rpg" else 1

    helper = SimpleNamespace(
        run=consume, last_stats=lambda: SimpleNamespace(
            phases=(), root_finished=False,
            leaves=0, evaluated_rows=0, terminal_leaves=0, duplicate_leaves=0,
        )
    )
    setattr(
        worker,
        {"single": "_pucv", "multi": "_pucv_pool", "rpg": "_rpg_pool"}[route],
        helper,
    )
    probe, _ = probe_for(monkeypatch, 2)
    worker._tb_probe = probe
    worker._run_one_chunk(1, _as_position(board), threading.Event(), probe, None, True)
    assert observed == [probe]
    assert worker.leaf_tb_inactive_mode() is None


class _RecordedDescents:
    """Wraps the pool's `descend_batch` (#1824): records the leaf ids each
    worker's descent selected, and can force either outcome of the race.

    Pool workers descend lock-free; a descent applies its virtual loss only
    after it has selected its leaf (`batch_descend_puct` in `_mcts_tree.c`),
    so a second worker that selects inside that window does not see it and
    can pick the same leaf. ``mode``:

    * ``"natural"``: no interference; either outcome can happen.
    * ``"collide"``: the race CI hit, made deterministic. The first descent's
      virtual loss is hidden until the second descent has selected, then
      restored, so the first worker's own release still balances it.
    * ``"serial"``: the other outcome, made deterministic. The second descent
      starts only once the first has returned with its virtual loss applied,
      so it sees it and picks the other child."""

    def __init__(self, monkeypatch, *, mode: str) -> None:
        assert mode in ("natural", "collide", "serial"), mode
        self.leaves: list[int] = []
        self._real = multi.descend_batch
        self._collide = mode == "collide"
        self._serial = mode == "serial"
        self._lock = threading.Lock()
        self._first_selected = threading.Event()
        self._second_selected = threading.Event()
        monkeypatch.setattr(multi, "descend_batch", self)

    def __call__(self, tree, root_id, root_cb, n, *args):
        bufs = args[5]  # (c_puct, fpu_root, fpu_red, vloss, enc, bufs, ...)
        with self._lock:
            order = len(self.leaves)
            self.leaves.append(-1)  # claim a slot in call order
        if (self._collide or self._serial) and order == 1:
            assert self._first_selected.wait(5)
        snapshots = self._real(tree, root_id, root_cb, n, *args)
        self.leaves[order] = int(bufs["leaf_ids"][0])  # gather=1: one row
        if self._serial and order == 0:
            self._first_selected.set()  # returned: its virtual loss is applied
        if self._collide and order == 0:
            start, length = 0, int(bufs["path_lens"][0])
            path = np.array(bufs["path_buf"][start : start + length], dtype=np.int32)
            tree.remove_vloss_path(path)
            self._first_selected.set()
            assert self._second_selected.wait(5)
            tree.apply_vloss_path(path)
        elif self._collide and order == 1:
            self._second_selected.set()
        return snapshots


@pytest.mark.parametrize("mode", ["natural", "collide", "serial"],
                         ids=["natural", "collision", "distinct"])
def test_multi_workers_keep_distinct_owned_snapshots(monkeypatch, mode):
    """Each pool worker's leaf probe reads the board of the leaf ITS descent
    selected (call-owned snapshots, no shared pending state), and the tree's
    accounting stays exact.

    Distinct leaves across workers are NOT guaranteed (#1824: CI once saw both
    workers probe a2a3): descents are lock-free, so two workers can select the
    same leaf. That collision costs one wasted evaluation and counts a second
    visit with the same value -- exactly how a duplicate selection inside one
    batch is counted (`_distinct_leaf_rows`) -- but it cannot unbalance
    virtual loss, lose a visit or corrupt a solved status, which is what this
    test pins in both cases."""
    board = chess.Board("7k/8/8/8/8/8/P7/K7 w - - 0 1")
    probe, tables = probe_for(monkeypatch, 2)
    tree, root, actions = branch(board, ["a2a3", "a2a4"])
    children = {int(tree.find_child(root, int(a))): m for a, m in zip(actions, ["a2a3", "a2a4"])}
    barrier = threading.Barrier(2)
    descents = _RecordedDescents(monkeypatch, mode=mode)

    class ConcurrentEvaluator(RawEvaluator):
        def evaluate_inplace_async(self, n, *, slot=0):
            barrier.wait(timeout=2)
            return super().evaluate_inplace_async(n, slot=slot)

    evaluators = [ConcurrentEvaluator(), ConcurrentEvaluator()]
    with multi.MultiGpuPucvPool(
        multi.MultiGpuPucvConfig(2, gather=1), evaluators=evaluators
    ) as pool:
        assert (
            pool.run(
                tree=tree,
                root_id=root,
                root_cboard=CBoard.from_board(board),
                target_sims=2,
                stop_event=threading.Event(),
                tb_probe=probe,
            )
            == 2
        )

    def fen_after(move: str) -> str:
        child = board.copy(stack=True)
        child.push_uci(move)
        return child.fen()

    assert len(descents.leaves) == 2
    assert all(leaf in children for leaf in descents.leaves), descents.leaves
    # The forced modes pin which outcome happened, so each outcome is checked
    # every run; the assertions below never read the mode -- they hold for
    # whichever outcome the natural run gets (Codex P2 on #1836).
    if mode == "collide":
        assert descents.leaves[0] == descents.leaves[1], "the forced race did not collide"
    if mode == "serial":
        assert descents.leaves[0] != descents.leaves[1], "the serialised descents collided"
    # Every evaluation was probed, each with its own worker's leaf.
    assert sorted(tables.positions) == sorted(fen_after(children[leaf]) for leaf in descents.leaves)
    assert all(len(ev.receipts) == 1 for ev in evaluators)
    # Accounting: both visits landed, no virtual loss left anywhere.
    _child_actions, visits = tree.get_children_visits(root)
    assert int(np.sum(visits)) == 2
    assert all(tree.get_virtual_loss(i) == 0 for i in range(tree.node_count()))
    # Expanded once: a collided leaf's second integration must not expand it
    # again (the `expanded` re-check under `tree_lock` and the pre-check in
    # `batch_integrate_leaves`). The arena holds the root, its two children
    # and one child per legal move of each DISTINCT probed leaf, whichever
    # leaves were probed (6 nodes on a collision, 9 without); a double
    # expansion adds a second set.
    def legal_after(move: str) -> int:
        child = board.copy(stack=True)
        child.push_uci(move)
        return child.legal_moves.count()

    distinct = set(descents.leaves)
    for leaf in distinct:
        leaf_actions, _leaf_visits = tree.get_children_visits(leaf)
        assert len(leaf_actions) == legal_after(children[leaf]), (leaf, len(leaf_actions))
    assert tree.node_count() == 1 + len(children) + sum(legal_after(children[leaf]) for leaf in distinct)
    # The forced outcomes, exactly (K+P vs K: 3 legal replies to each pawn move).
    if mode == "collide":
        assert tree.node_count() == 6
    if mode == "serial":
        assert tree.node_count() == 9
    # Every probed child is solved; the root only when both children were probed.
    for leaf in distinct:
        assert tree.get_solved_status(leaf) == 1
    probed_both = set(descents.leaves) == set(children)
    assert tree.get_solved_status(root) == (-1 if probed_both else 0)


@pytest.mark.parametrize(
    ("fen", "move", "capacity", "terminal"),
    [
        (chess.STARTING_FEN, "e2e4", 3, False),
        ("4k3/8/8/8/8/8/P7/4K2R w K - 0 1", "a2a3", 4, False),
        ("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "f7g7", 3, True),
    ],
)
def test_native_batch_filters_material_castling_and_terminal(
    fen, move, capacity, terminal, monkeypatch
):
    board = chess.Board(fen)
    tree, root, _ = branch(board, [move])
    bufs = puct_vl._alloc_buffers(1)
    probe, _ = probe_for(monkeypatch, 2, capacity=capacity)
    snapshots = descend_batch(
        tree,
        root,
        CBoard.from_board(board),
        1,
        1.4,
        0,
        0.2,
        3,
        np.empty((1, 146, 8, 8), np.float32),
        bufs,
        0,
        None,
        None,
        (),
        probe,
    )
    assert snapshots is not None
    rows, boards = snapshots
    assert rows.size == 0
    assert boards == []
    assert bool(bufs["is_term"][0]) == terminal
    puct_vl.release_batch_rows(tree, bufs, 1, vloss_weight=3)
    assert all(tree.get_virtual_loss(i) == 0 for i in range(tree.node_count()))


@pytest.mark.parametrize("planes", [146, 175])
@pytest.mark.parametrize("history_args", [(), (1,), (2,)])
def test_snapshot_api_preserves_old_encoding_and_full_history(
    planes, history_args, monkeypatch
):
    board = chess.Board("7k/8/8/8/8/8/P7/K7 w - - 0 1")
    board.push_uci("a1b1")
    board.push_uci("h8g8")
    expected = board.copy(stack=True)
    expected.push_uci("a2a3")
    outputs = []
    enabled, _ = probe_for(monkeypatch, 2)
    for probe in (None, enabled):
        tree, root, _ = branch(board, ["a2a3"])
        bufs = puct_vl._alloc_buffers(1, planes)
        enc = np.empty((1, planes, 8, 8), np.float32)
        snapshot = descend_batch(
            tree,
            root,
            CBoard.from_board(board),
            1,
            1.4,
            0,
            0.2,
            0,
            enc,
            bufs,
            0,
            None,
            None,
            history_args,
            probe,
        )
        if probe is not None:
            assert snapshot is not None
            assert snapshot[0].tolist() == [0]
            assert snapshot[1][0].fen() == expected.fen()
        outputs.append((enc, bufs))
    assert np.array_equal(outputs[0][0], outputs[1][0])
    for name in ("leaf_ids", "path_lens", "legal_lens", "is_term"):
        assert np.array_equal(outputs[0][1][name], outputs[1][1][name])
    for name, length in (
        ("path_buf", int(outputs[0][1]["path_lens"][0])),
        ("legal_buf", int(outputs[0][1]["legal_lens"][0])),
    ):
        assert np.array_equal(
            outputs[0][1][name][:length], outputs[1][1][name][:length]
        )
