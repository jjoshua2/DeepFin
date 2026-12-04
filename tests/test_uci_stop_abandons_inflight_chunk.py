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

import dataclasses
import hashlib
import threading
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
from chess_anti_engine.mcts.gumbel import _completed_q_transform
from chess_anti_engine.moves import index_to_move, move_to_index
from chess_anti_engine.uci.search import SearchWorker, _DeadlineAbandon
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


def _worker(ev: _CountingEvaluator, *, chunk: int = 256, walkers: int = 1,
            repetition_draw: str = "any_twofold") -> SearchWorker:
    w = SearchWorker(
        ev, device="cpu", chunk_sims=chunk, n_walkers=walkers,
        gumbel_cfg=GumbelConfig(simulations=chunk, topk=16, temperature=0.0, add_noise=False,
                                repetition_draw=repetition_draw),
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
    stack: list[tuple[int, int | None]] = [(root, None)]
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


def test_root_full_width_refuses_an_abandon_hook_and_uci_does_not_pass_one() -> None:
    """The full-width prelude runs as several one-batch native searches with no
    abandon point, so `run_gumbel_root_many_c` refuses ``abandon_fn`` with it
    (UCI never sets `root_full_width`); a UCI worker so configured keeps the
    uninterruptible chunk instead of raising on `stop`."""
    board = chess.Board(FEN)
    with pytest.raises(ValueError, match="not supported with root_full_width"):
        run_gumbel_root_many_c(
            None, [board], device="cpu", rng=np.random.default_rng(0),
            cfg=GumbelConfig(simulations=64, topk=8, temperature=0.0, add_noise=False,
                             root_full_width=True),
            evaluator=_CountingEvaluator(), abandon_fn=lambda: False,
        )
    ev = _CountingEvaluator()
    w = SearchWorker(
        ev, device="cpu", chunk_sims=256, n_walkers=1,
        gumbel_cfg=GumbelConfig(simulations=256, topk=16, temperature=0.0,
                                add_noise=False, root_full_width=True),
    )
    w._minibatch_size = 16
    stop = threading.Event()
    try:
        assert w._chunk_abandon_event(stop, True) is None
        ev.after, ev.event = _ROOT_EVAL_CALLS + 1, stop
        result = w.run(board, stop_event=stop, deadline=Deadline(None), max_nodes=None,
                       stop_sensitive=True)
        assert result.nodes >= 256  # the chunk in flight ran to its end
    finally:
        w.close()


class _SaltedEvaluator(_CountingEvaluator):
    """`_CountingEvaluator` with a per-instance salt: an independent synthetic net."""

    def __init__(self, salt: int) -> None:
        super().__init__()
        self.salt = salt.to_bytes(8, "little")

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> Any:
        del relations
        b = int(x.shape[0])
        rows = np.ascontiguousarray(x).reshape(b, -1)
        pol = np.zeros((b, 4672), dtype=np.float32)
        wdl = np.zeros((b, 3), dtype=np.float32)
        for i in range(b):
            digest = hashlib.blake2b(self.salt + rows[i].tobytes(), digest_size=8).digest()
            r = np.random.default_rng(int.from_bytes(digest, "little"))
            pol[i, :] = r.standard_normal(4672, dtype=np.float32)
            wdl[i, :] = r.standard_normal(3, dtype=np.float32)
        self.calls += 1
        if self.after is not None and self.event is not None and self.calls >= self.after:
            self.event.set()
        return pol, wdl


_BIAS_FENS = (
    FEN,
    chess.STARTING_FEN,
    "r2q1rk1/pp1bbppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 10",
    "2r2rk1/pp2qppp/2n1pn2/3p4/3P4/P1N1PN2/1PQ2PPP/2R2RK1 b - - 0 15",
)


def _top_share(worker: SearchWorker) -> float:
    visits = _visits_by_action(worker._tree, worker._root_id)
    return max(visits.values()) / sum(visits.values())


class _SnapshotEvaluator(_SaltedEvaluator):
    """Records the root's children (visits, Q) when drain batch ``at`` is about to
    be evaluated: the tree then holds exactly the earlier batches' backups (the
    pending batch carries only virtual loss, which N and Q do not include)."""

    def __init__(self, salt: int, tree: MCTSTree, at: int) -> None:
        super().__init__(salt)
        self.tree = tree
        self.at = at
        self.snapshot: Any = None

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> Any:
        if self.calls + 1 == _ROOT_EVAL_CALLS + self.at:
            a, n, q = self.tree.get_children_q(0, 0.0)
            self.snapshot = (a.tolist(), n.tolist(), np.asarray(q).tolist())
        return super().evaluate_encoded(x, relations)


def test_an_abandon_keeps_exactly_the_completed_backups() -> None:
    """Exact, no tolerance: the tree after an abandon at boundary k has the same
    root-child visits and Q as an uninterrupted run of the same chunk at the
    moment batch k+1 is evaluated. The abandon discards the pending batch and
    changes no completed statistic."""
    board = chess.Board(FEN)
    for seed, k in ((0, 1), (1, 3), (2, 6), (3, 9)):
        tree = MCTSTree()
        ev = _SnapshotEvaluator(seed, tree, k + 1)
        ctl = _worker(ev, chunk=256)
        ctl._tree = tree
        ab_ev = _SaltedEvaluator(seed)
        ab = _worker(ab_ev, chunk=256)
        ab._tree = MCTSTree()
        try:
            ctl._run_gumbel_chunk(256, board, None, None)
            _abandon_after(ab, ab_ev, board, k, 256)
            assert ab._root_id == 0
            a, n, q = ab._tree.get_children_q(0, 0.0)
            assert ev.snapshot == (a.tolist(), n.tolist(), np.asarray(q).tolist()), (seed, k)
        finally:
            ctl.close()
            ab.close()


def test_abandon_then_continue_has_no_systematic_value_bias_against_a_clean_control() -> None:
    """Aggregate check the per-case TV bound cannot make. Over 40 independent
    synthetic nets and positions: abandon at a random boundary, continue one
    chunk, and compare with a clean control that completed the same number of
    simulations first. The mean signed difference of the root value must have
    a 99% CI that includes 0, so a consistent bias (an abandoned batch leaking
    into the backups) would show even where each case is within noise.

    The top move's visit share is NOT bias-free against this control, and
    should not be. An abandoned chunk stopped inside a halving round, so its
    visits are spread over more candidates than a finished small search's
    (measured: -16 pp before the continuation chunk). The continuation then
    dilutes that gap (to about -2.6 pp). It is a property of where the chunk
    stopped, not of the tree; `test_an_abandon_keeps_exactly_the_completed_backups`
    pins that the completed statistics themselves are untouched. What is
    asserted here is only that direction: the gap shrinks."""
    chunk = 256
    rng = np.random.default_rng(20261201)
    d_value: list[float] = []
    gap_before: list[float] = []
    gap_after: list[float] = []
    for seed in range(40):
        board = chess.Board(_BIAS_FENS[seed % len(_BIAS_FENS)])
        k = int(rng.integers(1, 9))  # a 256-sim chunk has ~16 drain batches of 16
        ev = _SaltedEvaluator(seed)
        w = _worker(ev, chunk=chunk)
        ctl = _worker(_SaltedEvaluator(seed), chunk=chunk)
        try:
            completed, fired = _abandon_after(w, ev, board, k, chunk)
            assert fired, (seed, k)
            ctl._run_gumbel_chunk(completed, board, None, None)
            gap_before.append(_top_share(w) - _top_share(ctl))
            got = w._run_gumbel_chunk(chunk, board, None, None)
            want = ctl._run_gumbel_chunk(chunk, board, None, None)
            gap_after.append(_top_share(w) - _top_share(ctl))
        finally:
            w.close()
            ctl.close()
        d_value.append(got - want)
    arr = np.asarray(d_value)
    mean = float(arr.mean())
    half = 2.576 * float(arr.std(ddof=1)) / np.sqrt(arr.size)
    assert mean - half <= 0.0 <= mean + half, ("root value", mean, half, d_value)
    assert abs(float(np.mean(gap_after))) < abs(float(np.mean(gap_before))), (gap_before, gap_after)


class _AsyncEvaluator(_CountingEvaluator):
    """Has the async protocol, so 64+ boards without a tree take the pipeline."""

    def evaluate_encoded_async(self, *_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the pipeline must refuse abandon_fn before evaluating")


def test_the_pipelined_multi_board_path_refuses_abandon_fn() -> None:
    """Accepted-then-ignored guard: the pipelined path has no abandon, so it
    raises instead of running without one."""
    boards = [chess.Board(FEN)] * 64
    with pytest.raises(ValueError, match="abandon_fn is supported on the single-tree"):
        run_gumbel_root_many_c(
            None, boards, device="cpu", rng=np.random.default_rng(0),
            cfg=GumbelConfig(simulations=16, topk=4, temperature=0.0, add_noise=False),
            evaluator=_AsyncEvaluator(), abandon_fn=lambda: False,
        )


def _visits_by_action(tree: MCTSTree | None, root: int | None) -> dict[int, int]:
    assert tree is not None
    assert root is not None
    actions, visits = tree.get_children_visits(root)
    return {int(a): int(n) for a, n in zip(actions.tolist(), visits.tolist(), strict=True)}


@pytest.mark.parametrize("repetition_draw", ["any_twofold", "in_tree_twofold"])
def test_a_hook_that_never_fires_changes_nothing_node_for_node(repetition_draw: str) -> None:
    """With a stop handle that is never set, the search is the no-handle search:
    the same visits per root action, the same Q, the same survivor -- under
    either `RepetitionDraw` rule, on a root whose history makes them differ."""
    board = _repeated_start()
    results = []
    for handle in (None, threading.Event()):
        ev = _CountingEvaluator()
        w = _worker(ev, chunk=512, repetition_draw=repetition_draw)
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
    answer is a legal visit leader of the completed simulations
    (`test_an_early_abandon_breaks_visit_ties_by_the_halving_score` pins
    which one)."""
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
        assert result.pv
        assert result.pv[0] == result.bestmove_uci
        assert infos, "no info line"
        last = infos[-1]
        assert last["pv"][0] == result.bestmove_uci
        assert last["nodes"] == result.nodes
        tree, root = w._tree, w._root_id
        assert tree is not None
        assert root is not None
        completed = _assert_tree_consistent(tree, root)
        assert 0 < completed < 2048, completed  # stopped inside the first chunk
        assert result.nodes == completed
        visits = _visits_by_action(tree, root)
        top = max(visits.values())
        played = move_to_index(chess.Move.from_uci(result.bestmove_uci), board)
        assert visits[int(played)] == top  # a visit leader
        if walkers == 1:
            assert w._last_gumbel_action_idx == int(played)
            assert ev.calls <= 6 + 1  # the batch in flight at the stop, at most one more
    finally:
        w.close()


def _abandoned_root(seed: int, batches: int, *, board: chess.Board | None = None,
                    repetition_draw: str = "any_twofold") -> tuple[int, Any]:
    """`run_gumbel_root_many_c` on a fresh tree, told to stop after ``batches``
    drain batches: (returned action, the root's statistics)."""
    from chess_anti_engine.mcts.gumbel_c import RootSearchStats

    ev = _SaltedEvaluator(seed)
    stop = threading.Event()
    ev.after, ev.event = _ROOT_EVAL_CALLS + batches, stop
    stats: list[RootSearchStats | None] = [None]
    cfg = GumbelConfig(simulations=2048, topk=16, temperature=0.0, add_noise=False,
                       repetition_draw=repetition_draw)
    res = run_gumbel_root_many_c(
        None, [board if board is not None else chess.Board(_BIAS_FENS[seed % len(_BIAS_FENS)])],
        device="cpu",
        rng=np.random.default_rng(0), cfg=cfg, evaluator=ev, tree=MCTSTree(),
        target_batch=16, abandon_fn=stop.is_set, root_stats_out=stats,
    )
    assert ev.calls == _ROOT_EVAL_CALLS + batches  # it really stopped there
    return int(res[1][0]), (stats[0], cfg)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_an_early_abandon_breaks_visit_ties_by_the_halving_score(seed: int) -> None:
    """A stop inside the first round leaves its candidates tied on visits. The
    answer is the tied child with the best halving score (no noise here: log
    prior + sigma(completed Q)), recomputed here independently of the C ranking
    with the Python reference transform -- never the first child in array
    order."""
    for batches in (1, 2, 3, 5, 8):
        action, (st, cfg) = _abandoned_root(seed, batches)
        _assert_halving_tie_break(action, st, cfg, (seed, batches))


def _assert_halving_tie_break(action: int, st: Any, cfg: GumbelConfig, where: Any) -> None:
    """``action`` is the visit leader with the best halving score (log prior +
    sigma(completed Q), the Python reference transform)."""
    assert st is not None
    visits = np.asarray(st.visits)
    top = visits.max()
    tied = np.flatnonzero(visits == top)
    sigma = _completed_q_transform(
        actions=st.legal, priors=np.exp(st.log_prior), visits=visits,
        qvalues=np.asarray(st.completed_q), raw_value=st.net_value, cfg=cfg, root=True,
    )
    score = np.asarray(st.log_prior) + np.asarray(sigma)
    want = int(st.legal[tied[int(np.argmax(score[tied]))]])
    assert action == want, (where, action, want, len(tied))


def _repeated_start() -> chess.Board:
    """The start position after Nf3 Nf6 Ng1 Ng8: Nf3 now repeats a position of
    the game BEFORE the root, a draw under `any_twofold` only."""
    board = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
        board.push_uci(uci)
    return board


def test_the_abandon_ranks_by_the_halving_score_under_either_repetition_rule() -> None:
    """#1593's `RepetitionDraw`: the abandon's rank-only re-score is the halving
    path's own scoring under either rule (`gss_score_candidates`; the rule only
    decides which leaves are terminal). On a root whose history makes the rules
    disagree, the abandoned answer is the reference tie-break under each, and
    the rule really changed the search (a control for the option)."""
    nf3 = int(move_to_index(chess.Move.from_uci("g1f3"), _repeated_start()))
    q_nf3: dict[str, list[float]] = {}
    for rule in ("any_twofold", "in_tree_twofold"):
        q_nf3[rule] = []
        for seed in (0, 1):
            for batches in (1, 2, 3, 5, 8):
                action, (st, cfg) = _abandoned_root(
                    seed, batches, board=_repeated_start(), repetition_draw=rule)
                _assert_halving_tie_break(action, st, cfg, (rule, seed, batches))
                i = int(np.flatnonzero(np.asarray(st.legal) == nf3)[0])
                if int(np.asarray(st.visits)[i]) > 0:
                    q_nf3[rule].append(float(np.asarray(st.completed_q)[i]))
    # Nf3 is a twofold draw (Q exactly 0) under `any_twofold` only.
    assert q_nf3["any_twofold"], "Nf3 was never visited"
    assert all(q == 0.0 for q in q_nf3["any_twofold"]), q_nf3
    assert any(q != 0.0 for q in q_nf3["in_tree_twofold"]), q_nf3


def test_a_ponderhit_after_an_early_abandon_continues_the_tree() -> None:
    """`ponderhit` ends the ponder phase like `stop`; the real phase then
    searches the same tree. After an abandon at the second batch, a node-bounded
    search on the same worker completes its chunks, keeps the tree consistent,
    and plays its finished halving survivor."""
    board = chess.Board(FEN)
    ev = _CountingEvaluator()
    w = _worker(ev, chunk=256)
    stop = threading.Event()
    ev.after, ev.event = _ROOT_EVAL_CALLS + 2, stop
    try:
        first = w.run(board, stop_event=stop, deadline=Deadline(None), max_nodes=None,
                      stop_sensitive=True)
        assert 0 < first.nodes < 256
        ev.after = ev.event = None
        second = w.run(board, stop_event=threading.Event(), deadline=Deadline(None),
                       max_nodes=first.nodes + 512)
        assert w._tree is not None
        assert w._root_id is not None
        total = _assert_tree_consistent(w._tree, w._root_id)
        assert second.nodes >= 256  # completed chunks
        assert total >= first.nodes + second.nodes - 1  # the abandoned visits were kept
        assert w._last_gumbel_action_idx is not None
        assert second.bestmove_uci == index_to_move(w._last_gumbel_action_idx, board).uci()
    finally:
        w.close()


@pytest.mark.parametrize(("kwargs", "expect_handle"), [
    ({"deadline_ms": 400, "max_nodes": None}, "deadline"),  # a clocked `go`
    ({"deadline_ms": None, "max_nodes": 600}, "none"),  # `go nodes`
    ({"deadline_ms": None, "max_nodes": 600, "stop_sensitive": True}, "stop"),  # ponder / infinite
])
def test_only_an_open_ended_run_hands_the_search_an_abandon_handle(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any], expect_handle: str,
) -> None:
    """The handle `SearchWorker.run` passes into `_run_gumbel_chunk`: None for
    `go nodes`, the phase's stop event for ponder / `go infinite`, and for a
    clocked `go` a deadline-only `_DeadlineAbandon` (#1750) -- never the stop
    event, which a timed move reads between chunks."""
    board = chess.Board(FEN)
    w = _worker(_CountingEvaluator(), chunk=256)
    seen: list[Any] = []
    real = w._run_gumbel_chunk

    def spy(*args: Any, **kw: Any) -> float:
        seen.append(kw.get("abandon_event"))
        return real(*args, **kw)

    monkeypatch.setattr(w, "_run_gumbel_chunk", spy)
    stop = threading.Event()
    try:
        deadline_ms = kwargs.pop("deadline_ms")
        w.run(board, stop_event=stop, deadline=Deadline(deadline_ms), **kwargs)
    finally:
        w.close()
    assert seen
    if expect_handle == "stop":
        assert all(h is stop for h in seen), seen
    elif expect_handle == "none":
        assert all(h is None for h in seen), seen
    else:
        assert all(isinstance(h, _DeadlineAbandon) for h in seen), seen
        stop.set()
        assert not any(h.is_set() and not h.fired for h in seen), seen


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


@pytest.mark.parametrize("after", [0, 1])
def test_a_stop_inside_a_mate_hunt_chunk_abandons_it_and_answers_the_proven_mate(
    monkeypatch: pytest.MonkeyPatch, after: int,
) -> None:
    """#1643's `go mate N` hunt runs its group chunks on narrowed roots. The
    engine never hunts in an open-ended phase (`go mate N infinite` drops the
    mate stop, ponder passes no `mate_moves`), so a hunt chunk gets no abandon
    handle there; `SearchWorker.run` takes the pair, though, and then a hunt
    chunk follows the one rule (`_chunk_abandon_event`). A stop inside a hunt
    group's FIRST chunk abandons it between batches; `_park_mate_hunt` must
    still put the worker back on the real root with every proof kept: the
    answer is legal at the real root and is the shortest mate proven -- the
    group's mate in 2 (Qg3, the only one) when the abandoned chunk proved
    it, else the solved root's mate in 3."""
    from chess_anti_engine.uci import search as uci_search
    from tests.test_uci_mate_witness import (
        SHORT, TWO_MATES, _CheckSeeker, _first_hunt_chunk_then, _gumbel,
    )

    board = chess.Board(TWO_MATES)
    stop = threading.Event()
    seeker = _CheckSeeker()
    served = {"armed": False, "n": 0, "after_stop": 0, "fired": 0}
    plain_eval = seeker.evaluate_encoded

    def counting_eval(x: Any, relations: Any = None) -> Any:
        out = plain_eval(x, relations)
        if served["armed"]:
            if stop.is_set():
                served["after_stop"] += 1
            served["n"] += 1
            if served["n"] >= after:
                stop.set()
        return out

    monkeypatch.setattr(seeker, "evaluate_encoded", counting_eval)
    plain_runner = uci_search.run_gumbel_root_many_c

    def spying_runner(*args: Any, **kwargs: Any) -> Any:
        hook = kwargs.get("abandon_fn")
        if hook is not None and served["armed"]:
            def spied() -> bool:
                fired = bool(hook())
                served["fired"] += int(fired)
                return fired
            kwargs["abandon_fn"] = spied
        return plain_runner(*args, **kwargs)

    monkeypatch.setattr(uci_search, "run_gumbel_root_many_c", spying_runner)

    def arm(_worker: SearchWorker, _board: chess.Board, *, before: bool) -> None:
        # after 0: the stop lands as the chunk starts; 1: during its first
        # NN batch (this chunk has two, so either leaves a boundary).
        served["armed"] = before
        if before and after == 0:
            stop.set()

    calls = _first_hunt_chunk_then(monkeypatch, arm)
    # topk 2: two whole-root chunks prove a mate in 3; the first hunt group's
    # chunk takes several NN batches (a stop has a boundary to abandon at).
    worker = SearchWorker(seeker, device="cpu", chunk_sims=64, n_walkers=1,
                          gumbel_cfg=dataclasses.replace(_gumbel(), topk=2))
    try:
        result = worker.run(board, stop_event=stop, deadline=Deadline(None), max_nodes=None,
                            mate_moves=2, stop_sensitive=True)
        assert calls[0] == 1
        assert served["fired"] == 1, served  # the hunt chunk was abandoned ...
        # ... at the first boundary: a stop at the chunk's start still lets
        # its first (already started) batch be evaluated, then nothing more.
        assert served["after_stop"] == (1 if after == 0 else 0), served
        assert worker.last_stop_reason == "external"
        assert chess.Move.from_uci(result.bestmove_uci) in board.legal_moves
        assert result.score_mate in (2, 3), result
        assert (result.score_mate == 2) == (result.bestmove_uci == SHORT), result
        # The worker is parked on the answer's root, whose board is the real one
        # and whose tree carries no half-backed-up simulation.
        tree, root = worker._tree, worker._root_id
        assert tree is not None
        assert root is not None
        _assert_tree_consistent(tree, root)
        assert int(tree.get_solved_status(root)) == 1  # its proof is kept
        played = int(move_to_index(chess.Move.from_uci(result.bestmove_uci), board))
        assert int(tree.get_solved_status(tree.find_child(root, played))) != 0
    finally:
        worker.close()


def test_an_abandon_on_a_proven_root_returns_the_proof_preserving_move() -> None:
    """Codex P2 (#1648): a root proven won while a round is unfinished keeps its
    proof through an abandon. The state is constructed: the evaluator caps the
    leaf buffer below a rep (mid-rep batches, so the round's candidates differ
    by a visit), and at the abandon point a candidate that LAGS the leaders is
    proven (its reply side lost), which proves the root. Before the fix the
    abandoned round kept all its candidates, the witness ranked first so
    `get_gumbel_remaining` did not collapse them, and `_abandoned_answer`
    returned the more-visited unproven leader (8 of 24 such cases).
    `abandon_gumbel_sims` now collapses a proven root's candidates to the
    proof-preserving child, as the next round's `gss_begin_round` would."""
    board = chess.Board(FEN)
    constructed = lagging = 0
    for seed in (0, 1):
        for batches in range(1, 7):
            ev = _SaltedEvaluator(seed)
            ev.search_leaf_row_cap = 6  # pyright: ignore[reportAttributeAccessIssue]  # mid-rep flushes
            stop = threading.Event()
            ev.after, ev.event = _ROOT_EVAL_CALLS + batches, stop
            tree = MCTSTree()
            witness: dict[str, int] = {}

            def hook(tree: MCTSTree = tree, stop: threading.Event = stop,
                     witness: dict[str, int] = witness) -> bool:
                if not stop.is_set():
                    return False
                cands = tree.get_gumbel_remaining(True)[0]
                visits = _visits_by_action(tree, 0)
                top = max(visits[a] for a in cands)
                lag = [a for a in cands if visits[a] < top
                       and int(tree.get_virtual_loss(tree.find_child(0, a))) == 0]
                if lag:
                    child = int(tree.find_child(0, lag[-1]))
                    tree.mark_solved_path(np.array([0, child], np.int32), -1)
                    witness.update(action=lag[-1], visits=visits[lag[-1]], top=top)
                return True

            res = run_gumbel_root_many_c(
                None, [board.copy()], device="cpu", rng=np.random.default_rng(0),
                cfg=GumbelConfig(simulations=2048, topk=16, temperature=0.0, add_noise=False),
                evaluator=ev, tree=tree, target_batch=16, abandon_fn=hook,
            )
            if not witness:
                continue
            constructed += 1
            lagging += witness["visits"] < witness["top"]
            assert int(tree.get_solved_status(0)) == 1
            action = int(res[1][0])
            assert int(tree.get_solved_status(tree.find_child(0, action))) == -1, (
                seed, batches, witness, action)
    assert constructed >= 6, constructed
    assert lagging == constructed  # every witness trailed the visit leader


def _two_proof_children_case(seed: int, batches: int, kind: str, rule: str) -> Any:
    """Abandon a search after ``batches`` batches (leaf buffer capped at 6 rows,
    a 128-simulation budget, so later batches are past the first halving) on
    the history root (the plain FEN for "loss": under `any_twofold` the history
    root's Nf3 is already a twofold draw, which no reply-side win can
    override), having proven the root at the abandon point. Two root
    children are made proof children: the most-visited child and a child of
    HIGHER prior with fewer visits (none: returns None). ``kind`` "win" proves
    both lost for the reply side; "draw" proves both drawn and every other
    child won for the reply side; "loss" proves every child won for the reply
    side. Returns (root status, {action: (log prior, visits, status)},
    candidates before the abandon, candidates after it, returned action)."""
    from chess_anti_engine.mcts.gumbel_c import RootSearchStats

    board = chess.Board(FEN) if kind == "loss" else _repeated_start()
    cfg = GumbelConfig(simulations=128, topk=16, temperature=0.0, add_noise=False,
                       repetition_draw=rule)
    # The root's priors (one root evaluation, deterministic per seed).
    stats: list[RootSearchStats | None] = [None]
    run_gumbel_root_many_c(
        None, [board.copy()], device="cpu", rng=np.random.default_rng(0),
        cfg=dataclasses.replace(cfg, simulations=16), evaluator=_SaltedEvaluator(seed),
        tree=MCTSTree(), root_stats_out=stats,
    )
    st = stats[0]
    assert st is not None
    prior = {int(a): float(p) for a, p in zip(st.legal, st.log_prior, strict=True)}

    ev = _SaltedEvaluator(seed)
    ev.search_leaf_row_cap = 6  # pyright: ignore[reportAttributeAccessIssue]  # mid-rep flushes
    stop = threading.Event()
    ev.after, ev.event = _ROOT_EVAL_CALLS + batches, stop
    tree = MCTSTree()
    seen: dict[str, Any] = {}

    def hook() -> bool:
        if not stop.is_set():
            return False
        visits = _visits_by_action(tree, 0)
        children = {a: int(tree.find_child(0, a)) for a in visits}
        if min(children.values()) < 0:
            return True
        # Proof children among the still-unsolved (a twofold draw stays one).
        open_ = [a for a in visits if int(tree.get_solved_status(children[a])) == 0]
        lo = max(open_, key=lambda a: (visits[a], -prior[a]))
        his = [a for a in open_ if visits[a] < visits[lo] and prior[a] > prior[lo]]
        if not his:
            return True
        hi = max(his, key=lambda a: prior[a])
        for a, cid in children.items():
            if kind == "win":
                status = -1 if a in (hi, lo) else 0
            elif kind == "draw":
                status = 2 if a in (hi, lo) else 1
            else:
                status = 1
            if status:
                tree.mark_solved_path(np.array([0, cid], np.int32), status)
        before = list(tree.get_gumbel_remaining(True)[0])
        assert tree.abandon_gumbel_sims()
        seen.update(
            before=before, after=list(tree.get_gumbel_remaining(True)[0]),
            root=int(tree.get_solved_status(0)),
            kids={a: (prior[a], visits[a], int(tree.get_solved_status(cid)))
                  for a, cid in children.items()},
        )
        return True

    res = run_gumbel_root_many_c(
        None, [board.copy()], device="cpu", rng=np.random.default_rng(0), cfg=cfg,
        evaluator=ev, tree=tree, target_batch=16, abandon_fn=hook,
    )
    if not seen:
        return None
    return seen["root"], seen["kids"], seen["before"], seen["after"], int(res[1][0])


@pytest.mark.parametrize("rule", ["any_twofold", "in_tree_twofold"])
def test_an_abandoned_proven_root_picks_the_proof_child_by_prior_like_the_halving_path(
    rule: str,
) -> None:
    """With two or more proof-preserving children, the abandon answers the one
    the next round's `gss_begin_round` would keep -- the highest prior among
    them -- never the most visited (the construction makes those differ). A
    proven-win root and a proven-draw root; a proven-LOSS root has no outcome
    to preserve and keeps its candidates."""
    checked = {1: 0, 2: 0, -1: 0}
    for seed in (0, 1, 2):
        for batches in (2, 4, 7, 9, 11):
            for kind in ("win", "draw", "loss"):
                case = _two_proof_children_case(seed, batches, kind, rule)
                if case is None:
                    continue
                root, kids, before, after, action = case
                where = (kind, seed, batches, root)
                assert root in (1, 2, -1), where
                if root == -1:
                    assert sorted(after) == sorted(before), where
                    assert len(after) > 1, where
                    checked[-1] += 1
                    continue
                proof = -1 if root == 1 else 2
                proofs = [a for a, (_p, _n, s) in kids.items() if s == proof]
                assert len(proofs) >= 2, where
                by_prior = max(proofs, key=lambda a: kids[a][0])
                by_visits = max(proofs, key=lambda a: (kids[a][1], -kids[a][0]))
                assert after == [by_prior], (where, after, by_prior, by_visits)
                assert action == by_prior, (where, action, by_prior, by_visits)
                # Count only the states where a most-visited rule would differ.
                checked[root] += by_prior != by_visits
    assert min(checked.values()) >= 3, checked
