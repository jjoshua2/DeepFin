"""``stop_at_pending``: one PUCT batch in flight, ended by the first leaf already in it.

Without it the single-thread PUCT path evaluates a leaf that is still waiting
for its result again and counts every copy as a visit. Each test here runs the
native tree through ``PucvChunker``, the object the UCI ``UseVL`` path runs; the
engine's own option is covered in ``test_uci_stop_at_pending.py``.
"""
from __future__ import annotations

import math
import zlib
from collections import Counter

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.mcts.puct_tb import (
    descend_batch,
    descend_until_pending,
    mark_batch_solved,
    override_leaf_values,
)
from chess_anti_engine.mcts.puct_vl import PucvChunker, PucvCounts, _alloc_buffers
from chess_anti_engine.moves.encode import move_to_index
from tests.test_pucv_leaf_tablebase import probe_for

FEN = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
# Re8 is mate, so terminal leaves turn up among the live ones.
MATE_FEN = "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1"
C_PUCT, FPU_ROOT, FPU_REDUCTION = 1.75, 0.0, 0.33
SCALING = (3.89, 38739.0)


class _Event:
    def __init__(self, owner: HashEval) -> None:
        self._owner = owner

    def synchronize(self) -> None:
        self._owner.in_flight -= 1


class HashEval:
    """Outputs depend on one row's bytes alone (no BLAS, no batch effect), so
    two searches differ only if they selected different leaves."""

    n_slots = 2

    def __init__(self, *, max_batch: int = 512, fail_at: int | None = None) -> None:
        self._bufs = [np.zeros((max_batch, 146, 8, 8), np.float32) for _ in range(2)]
        self._fail_at = fail_at
        self.batches: list[int] = []
        self.in_flight = 0
        self.max_in_flight = 0

    def get_input_buffer(self, bsz: int, slot: int = 0) -> np.ndarray:
        return self._bufs[slot][:bsz]

    def evaluate_inplace_async(self, bsz: int, *, slot: int = 0):
        if self._fail_at is not None and len(self.batches) >= self._fail_at:
            raise TimeoutError("evaluator gone")
        self.batches.append(int(bsz))
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        pol = np.zeros((bsz, 4672), np.float32)
        wdl = np.zeros((bsz, 3), np.float32)
        for i in range(bsz):
            rng = np.random.default_rng(zlib.crc32(self._bufs[slot][i].tobytes()))
            pol[i] = 1.5 * rng.standard_normal(4672, np.float32)
            wdl[i] = rng.standard_normal(3, np.float32)
        return pol, wdl, _Event(self)


def _root(fen: str, moves: tuple[str, ...] = ()) -> tuple[MCTSTree, int, CBoard]:
    """An expanded root; ``moves`` restricts it to those children."""
    board = chess.Board(fen)
    cb = CBoard.from_board(board)
    if moves:
        legal = np.array([move_to_index(chess.Move.from_uci(m), board) for m in moves], np.int32)
        priors = np.full(legal.size, 1.0 / legal.size)
    else:
        legal = cb.legal_move_indices().astype(np.int32)
        raw = np.exp(np.random.default_rng(7).standard_normal(legal.size))
        priors = raw / raw.sum()
    tree = MCTSTree()
    root = tree.add_root(0, 0.0, cb)
    tree.expand(root, legal, priors)
    return tree, root, cb


def _chunker(
    evaluator: HashEval, *, gather: int = 32, vloss: int = 1, mode: int = 1,
    stop: bool = True, cache: int = 0, history: str = "legacy",
) -> PucvChunker:
    return PucvChunker(
        evaluator, gather=gather, c_puct=C_PUCT, fpu_at_root=FPU_ROOT,
        fpu_reduction=FPU_REDUCTION, vloss_weight=vloss, vloss_mode=mode,
        cpuct_factor=SCALING[0], cpuct_base=SCALING[1], eval_cache_entries=cache,
        input_history_encoding=history, stop_at_pending=stop,
    )


def _search(
    evaluator: HashEval, sims: int, *, fen: str = FEN, gather: int = 32, vloss: int = 1,
    mode: int = 1, stop: bool = True, cache: int = 0, probe=None, moves: tuple[str, ...] = (),
) -> tuple[MCTSTree, int, PucvCounts]:
    tree, root, cb = _root(fen, moves)
    chunker = _chunker(
        evaluator, gather=gather, vloss=vloss, mode=mode, stop=stop, cache=cache,
    )
    chunker.counts = PucvCounts()
    assert chunker.run(tree, root, cb, sims, tb_probe=probe) == sims
    return tree, root, chunker.counts


def _sequential(evaluator: HashEval, sims: int, *, fen: str = FEN, probe=None) -> tuple[MCTSTree, int]:
    """Textbook PUCT from the single-leaf primitives: select, evaluate, back up."""
    tree, root, cb = _root(fen)
    tree.set_cpuct_scaling(*SCALING)
    bufs = _alloc_buffers(1)
    for _ in range(sims):
        snapshots = descend_batch(
            tree, root, cb, 1, C_PUCT, FPU_ROOT, FPU_REDUCTION, 0, evaluator.get_input_buffer(1), bufs, 0, None,
            None, (), probe,
        )
        pol, wdl, event = evaluator.evaluate_inplace_async(1)
        event.synchronize()
        wdl, solved = override_leaf_values(probe, snapshots, wdl)
        tree.batch_integrate_leaves(
            1, bufs["path_buf"], bufs["path_lens"], bufs["legal_buf"], bufs["legal_lens"],
            bufs["is_term"], pol, wdl, 0,
        )
        mark_batch_solved(tree, bufs, solved)
    return tree, root


def _walk(tree: MCTSTree, root: int) -> dict[tuple[int, ...], tuple[int, float, int]]:
    """``{moves from the root: (visits, Q, solved)}`` for every visited node."""
    out: dict[tuple[int, ...], tuple[int, float, int]] = {}
    todo: list[tuple[int, tuple[int, ...]]] = [(root, ())]
    while todo:
        node, line = todo.pop()
        if not tree.is_expanded(node):
            continue
        actions, visits, _ = tree.get_children_q(node, 0.0)
        for action, n in zip(actions.tolist(), visits.tolist(), strict=True):
            if n > 0:
                child = tree.find_child(node, action)
                key = (*line, action)
                out[key] = (int(n), tree.node_q(child), tree.get_solved_status(child))
                todo.append((child, key))
    return out


def _root_visits(tree: MCTSTree, root: int) -> dict[int, int]:
    return {line[0]: row[0] for line, row in _walk(tree, root).items() if len(line) == 1}


def _expanded(tree: MCTSTree) -> int:
    """Nodes expanded by the search (the root was expanded before it)."""
    return sum(tree.is_expanded(i) for i in range(tree.node_count())) - 1


def _virtual_loss(tree: MCTSTree) -> list[int]:
    return [tree.get_virtual_loss(i) for i in range(tree.node_count())]


# --- the native batch ----------------------------------------------------------


def _descend(tree: MCTSTree, root: int, cb: CBoard, n: int, vloss: int, *, stop: bool, probe=None):
    bufs = _alloc_buffers(n)
    args = (tree, root, cb, n, C_PUCT, FPU_ROOT, FPU_REDUCTION, vloss, np.empty((n, 146, 8, 8), np.float32),
            bufs, 1, None, None, (), probe)
    rows = descend_until_pending(*args)[1] if stop else n
    if not stop:
        descend_batch(*args)
    return bufs, rows


@pytest.mark.parametrize("with_tb", [False, True])
@pytest.mark.parametrize("vloss", [0, 1, 3])
def test_a_batch_ends_before_the_first_leaf_it_already_holds(monkeypatch, vloss: int, with_tb: bool) -> None:
    probe = probe_for(monkeypatch, None)[0] if with_tb else None
    tree, root, cb = _root(FEN)
    bufs, rows = _descend(tree, root, cb, 64, vloss, stop=True, probe=probe)
    ids = bufs["leaf_ids"][:rows].tolist()
    assert len(set(ids)) == rows < 64
    if vloss == 0:
        assert rows == 1   # nothing steers the second descent away

    # The same tree without the check: the same rows, then a repeat.
    twin, twin_root, _ = _root(FEN)
    plain, _ = _descend(twin, twin_root, cb, 64, vloss, stop=False, probe=probe)
    assert plain["leaf_ids"][:rows].tolist() == ids
    assert int(plain["leaf_ids"][rows]) in ids

    # The descent that ended the batch left nothing behind: every pending visit
    # belongs to a returned row.
    expected = [0] * tree.node_count()
    for i in range(rows):
        start = i * (bufs["path_buf"].size // 64)
        for node in bufs["path_buf"][start + 1:start + int(bufs["path_lens"][i])].tolist():
            expected[node] += 1 if vloss else 0
    assert _virtual_loss(tree) == expected


def test_the_native_flag_refuses_a_value_it_does_not_have() -> None:
    tree, root, cb = _root(FEN)
    bufs = _alloc_buffers(1)
    with pytest.raises(ValueError, match="stop_at_pending must be 0 or 1"):
        tree.batch_descend_puct(
            root, cb, 1, 1.75, 0.0, 0.33, 1, np.empty((1, 146, 8, 8), np.float32),
            bufs["leaf_ids"], bufs["path_buf"], bufs["path_lens"], bufs["legal_buf"],
            bufs["legal_lens"], bufs["term_qs"], bufs["is_term"], 1, None, None, 0, 2,
        )


@pytest.mark.parametrize("n", [0, -1])
@pytest.mark.parametrize("stop", [0, 1])
def test_an_empty_batch_returns_the_shape_of_a_full_one(n: int, stop: int) -> None:
    tree, root, cb = _root(FEN)
    bufs = _alloc_buffers(1)
    tail = (
        C_PUCT, FPU_ROOT, FPU_REDUCTION, 1, np.empty((1, 146, 8, 8), np.float32),
        bufs["leaf_ids"], bufs["path_buf"], bufs["path_lens"], bufs["legal_buf"],
        bufs["legal_lens"], bufs["term_qs"], bufs["is_term"], 1, None, None, 0, stop,
    )
    assert tree.batch_descend_puct(root, cb, n, *tail) == 0
    empty = tree.batch_descend_puct_tb(root, cb, n, 5, *tail)
    assert (empty[0].tolist(), *empty[1:]) == (([], [], 0) if stop else ([], []))
    assert len(tree.batch_descend_puct_tb(root, cb, 1, 5, *tail)) == len(empty)


def _virtual_mean_paths(
    tree: MCTSTree, root: int, root_visits: int, n: int, vloss: int,
    *, unknown: float = 1.0, root_waits: bool = True,
) -> list[list[int]]:
    """The next ``n`` paths under the virtual-mean rule, written out from its text.

    A waiting visit raises a node's visit count and leaves its mean alone; a child
    with waiting visits and no result yet stands at its parent's mean. The root
    holds no count of its own, so its waiting visits are its children's. The
    first-play value uses the parent's finished visits. ``unknown=-1`` and
    ``root_waits=False`` are the two ways to get this wrong.
    """
    waiting: Counter[int] = Counter()
    paths: list[list[int]] = []
    for _ in range(n):
        node, finished, reduction, path = root, root_visits, FPU_ROOT, [root]
        while tree.is_expanded(node):
            actions, visits = tree.get_children_visits(node)
            priors = tree.get_children_priors(node)[1].tolist()
            children = [tree.find_child(node, action) for action in actions.tolist()]
            held = sum(waiting[c] for c in children) if node != root or root_waits else 0
            total = finished + vloss * held
            mean = tree.node_q(node)
            c_puct = C_PUCT + SCALING[0] * math.log((total + SCALING[1]) / SCALING[1])
            explore = c_puct * math.sqrt(max(total, 1))
            tried: list[tuple[float, int]] = []
            untried: list[tuple[float, int]] = []
            tried_prior = 0.0
            for i, (child, done, prior) in enumerate(zip(children, visits.tolist(), priors, strict=True)):
                count = done + vloss * waiting[child]
                if count == 0:
                    untried.append((prior, -i))
                    continue
                tried_prior += prior
                value = -tree.node_q(child) if done else unknown * mean
                tried.append((value + explore * prior / (1 + count), -i))
            best = max(tried, default=None)
            if untried:
                prior, slot = max(untried)
                first_play = mean - reduction * math.sqrt(tried_prior) + explore * prior
                if best is None or first_play > best[0]:
                    best = (first_play, slot)
            assert best is not None
            node, finished, reduction = children[-best[1]], int(visits[-best[1]]), FPU_REDUCTION
            path.append(node)
        waiting.update(path[1:])
        paths.append(path)
    return paths


def test_waiting_visits_follow_the_virtual_mean_rule() -> None:
    """Batches on searched trees, against the rule in Python; each of the two
    wrong readings of it selects other leaves somewhere in the same batches."""
    n = 64
    native: list[list[int]] = []
    rule: list[list[int]] = []
    wrong_sign: list[list[int]] = []
    root_ignores: list[list[int]] = []
    for sims in (5, 30, 100, 256):
        for vloss in (1, 3):
            tree, root, _ = _search(HashEval(), sims, gather=8)
            assert not any(tree.get_solved_status(i) for i in range(tree.node_count()))
            tree.set_cpuct_scaling(*SCALING)
            rule += _virtual_mean_paths(tree, root, sims, n, vloss)
            wrong_sign += _virtual_mean_paths(tree, root, sims, n, vloss, unknown=-1.0)
            root_ignores += _virtual_mean_paths(tree, root, sims, n, vloss, root_waits=False)
            bufs, _ = _descend(tree, root, CBoard.from_board(chess.Board(FEN)), n, vloss, stop=False)
            assert not bufs["is_term"].any()   # a finished game would be backed up inside the batch
            rows = bufs["path_buf"].reshape(n, -1)
            native += [rows[i, :bufs["path_lens"][i]].tolist() for i in range(n)]
    assert native == rule
    assert native != wrong_sign
    assert native != root_ignores


# --- the search ------------------------------------------------------------------


@pytest.mark.parametrize("fen", [FEN, MATE_FEN])
@pytest.mark.parametrize("gather", [1, 4, 32])
@pytest.mark.parametrize("sims", [1, 7, 256])
def test_every_counted_node_is_one_evaluation_or_a_finished_game(fen: str, gather: int, sims: int) -> None:
    evaluator = HashEval()
    tree, root, counts = _search(evaluator, sims, fen=fen, gather=gather)
    assert sum(_root_visits(tree, root).values()) == sims == counts.nodes
    assert counts.repeat == counts.cached == 0
    assert counts.evals + counts.terminal == sims
    # Read off the tree, not the counter: each evaluated leaf expanded one node.
    assert _expanded(tree) == counts.evals
    assert max(evaluator.batches) <= gather
    assert len(evaluator.batches) == counts.forwards <= counts.batches
    assert evaluator.max_in_flight == 1
    assert not any(_virtual_loss(tree))
    if sims == 256:
        assert (counts.collisions > 0) == (gather > 1)
        assert (counts.terminal > 0) == (fen == MATE_FEN)


def test_without_it_waiting_leaves_are_evaluated_and_counted_again() -> None:
    """The setting of the first UCI match, and the control for the counters."""
    evaluator = HashEval()
    tree, root, counts = _search(evaluator, 256, vloss=3, mode=0, stop=False)
    assert sum(_root_visits(tree, root).values()) == 256 == counts.nodes
    assert counts.repeat > 0
    assert _expanded(tree) == counts.evals == 256 - counts.repeat - counts.terminal
    assert (counts.batches, counts.collisions) == (8, 0)
    assert evaluator.max_in_flight == 2


@pytest.mark.parametrize("fen", [FEN, MATE_FEN])
def test_gather_1_is_sequential_puct(fen: str) -> None:
    reference = _walk(*_sequential(HashEval(), 200, fen=fen))
    assert _walk(*_search(HashEval(), 200, fen=fen, gather=1)[:2]) == reference
    # Any weight at gather 1; and weight 0 at any gather, where the second
    # descent of every batch reaches the first one's leaf.
    assert _walk(*_search(HashEval(), 200, fen=fen, gather=1, vloss=3, mode=0)[:2]) == reference
    assert _walk(*_search(HashEval(), 200, fen=fen, gather=32, vloss=0)[:2]) == reference
    # Gather 1 alone is not sequential: the next leaf is selected before the
    # last one's result is in.
    assert _walk(*_search(HashEval(), 200, fen=fen, gather=1, vloss=3, mode=0, stop=False)[:2]) != reference


def test_gather_1_is_sequential_puct_with_tablebase_leaves(monkeypatch) -> None:
    fen = "7k/8/8/8/8/p7/P7/K7 w - - 0 1"   # KPvKP: taking the pawn reaches KPvK
    probe, tables = probe_for(monkeypatch, 2)
    reference = _walk(*_sequential(HashEval(), 120, fen=fen, probe=probe))
    assert tables.positions
    assert any(solved for _, _, solved in reference.values())
    assert _walk(*_search(HashEval(), 120, fen=fen, gather=1, probe=probe)[:2]) == reference
    tree, root, counts = _search(HashEval(), 120, fen=fen, gather=32, probe=probe)
    assert sum(_root_visits(tree, root).values()) == 120 == counts.nodes
    assert counts.repeat == 0
    assert any(solved for _, _, solved in _walk(tree, root).values())
    assert not any(_virtual_loss(tree))


def test_it_visits_the_root_more_like_sequential_puct() -> None:
    reference = _root_visits(*_sequential(HashEval(), 256))

    def distance(visits: dict[int, int]) -> float:
        return sum(abs(visits.get(a, 0) - reference.get(a, 0)) for a in {*visits, *reference}) / 512

    fixed = distance(_root_visits(*_search(HashEval(), 256)[:2]))
    batched = distance(_root_visits(*_search(HashEval(), 256, vloss=3, mode=0, stop=False)[:2]))
    assert fixed < batched / 2


def test_it_works_with_a_rooted_history_encoding() -> None:
    """The native flag follows the history argument, which legacy mode omits."""
    planes = []
    for encoding in ("legacy", "lc0_root_legacy_meta"):
        evaluator = HashEval()
        tree, root, cb = _root(FEN)
        chunker = _chunker(evaluator, history=encoding)
        chunker.counts = PucvCounts()
        assert chunker.run(tree, root, cb, 64) == 64
        assert (chunker.counts.evals, chunker.counts.repeat) == (64, 0)
        assert chunker.counts.collisions > 0
        planes.append(evaluator.get_input_buffer(1).copy())
    assert not np.array_equal(*planes)


def test_a_finished_game_neither_ends_a_batch_nor_reaches_the_network() -> None:
    """The root's only child is checkmate: every descent selects that leaf."""
    evaluator = HashEval()
    tree, root, counts = _search(
        evaluator, 40, fen="7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", gather=16, moves=("f7g7",),
    )
    assert evaluator.batches == []
    assert (counts.nodes, counts.terminal, counts.batches, counts.forwards, counts.collisions) == (
        40, 40, 3, 0, 0)
    assert sum(_root_visits(tree, root).values()) == 40
    assert tree.get_solved_status(root) == 1


@pytest.mark.parametrize("cache", [0, 512])
def test_a_failed_evaluation_leaves_no_visit_pending(cache: int) -> None:
    evaluator = HashEval(fail_at=3)
    tree, root, cb = _root(FEN)
    chunker = _chunker(evaluator, cache=cache)
    with pytest.raises(TimeoutError, match="evaluator gone"):
        chunker.run(tree, root, cb, 256)
    assert len(evaluator.batches) == 3
    assert sum(_root_visits(tree, root).values()) == sum(evaluator.batches)
    assert not any(_virtual_loss(tree))


def test_cached_leaves_are_counted_apart() -> None:
    evaluator = HashEval()
    chunker = _chunker(evaluator, cache=512)
    walks = []
    for _ in range(2):
        tree, root, cb = _root(FEN)
        chunker.counts = PucvCounts()
        assert chunker.run(tree, root, cb, 100) == 100
        walks.append((_walk(tree, root), chunker.counts))
    (cold_walk, cold), (warm_walk, warm) = walks
    assert cold_walk == warm_walk
    assert (cold.evals + cold.cached + cold.terminal, cold.repeat) == (100, 0)
    assert (warm.evals, warm.repeat, warm.cached, warm.forwards) == (0, 0, 100 - warm.terminal, 0)


# Root visits (in child order) of the two-in-flight search, recorded on main at
# 2e97ab8b1, before the option existed: {(gather, vloss weight, pending mode): visits}.
MAIN_VISITS: dict[tuple[int, int, int], list[int]] = {
    (1, 3, 0): [
        1, 2, 2, 1, 13, 1, 16, 79, 3, 2, 2, 12, 6, 20, 8, 25, 1, 1, 1, 5, 1, 1, 2, 3, 2,
        5, 0, 7, 8, 1, 14, 4, 7,
    ],
    (32, 3, 0): [
        5, 6, 7, 4, 7, 3, 11, 27, 5, 7, 13, 12, 8, 9, 7, 19, 5, 4, 4, 7, 3, 5, 5, 11, 6,
        9, 5, 6, 6, 7, 7, 7, 9,
    ],
    (32, 1, 1): [
        2, 3, 2, 1, 2, 1, 28, 11, 3, 2, 4, 4, 3, 2, 2, 11, 1, 1, 0, 1, 0, 2, 1, 3, 3, 2,
        0, 2, 2, 3, 0, 1, 153,
    ],
}


@pytest.mark.parametrize("setting", sorted(MAIN_VISITS))
def test_off_is_the_search_main_ran(setting: tuple[int, int, int]) -> None:
    gather, vloss, mode = setting
    tree, root, _ = _search(HashEval(), 256, gather=gather, vloss=vloss, mode=mode, stop=False)
    assert tree.get_children_visits(root)[1].tolist() == MAIN_VISITS[setting]
