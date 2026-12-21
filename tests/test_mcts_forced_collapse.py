"""Tests for forced-move chain collapse.

When MCTS descent reaches a leaf whose own position has exactly one legal
move (forced reply: recapture, sole king escape, etc.), the chain is
inlined into the tree at prior=1.0 per ply. This saves NN evals on every
future visit through the subtree, since the policy would collapse to
one-hot anyway. See try_forced_collapse in _mcts_tree.c.

The proven-root early-exit logic in gss_begin_round (zeroing budget when
root.solved != UNKNOWN) is one structurally-trivial line; the related
solved-state plumbing is exercised by tests/test_mcts_solved_propagation.py.
"""
from __future__ import annotations

import chess
import numpy as np

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.mcts._mcts_tree import MCTSTree, set_forced_collapse_cap
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
from chess_anti_engine.moves.encode import move_to_index

SOLVED_UNKNOWN = 0


def test_collapse_inlines_single_legal_reply_into_tree():
    """Walker descends to a child whose own position has exactly one legal
    move; collapse expands the chain by one node before NN eval, advancing
    the leaf past the forced reply."""
    t = MCTSTree()
  # Pre-check root: white plays Qd1-a1+ pinning bK on a8 along the a-file.
  # Post-check, black has only Kb8 legal (Ka7 blocked by Qa1; Kb7 blocked
  # by white K on c6).
    pre_check = chess.Board("k7/8/2K5/8/8/8/8/3Q4 w - - 0 1")
    qa1_check = chess.Move.from_uci("d1a1")
    assert qa1_check in pre_check.legal_moves

    cb_pre = CBoard.from_board(pre_check)
    root = t.add_root(0, 0.0)
    qa1_idx = move_to_index(qa1_check, pre_check)
    t.expand(root, np.array([qa1_idx], dtype=np.int32), np.array([1.0], dtype=np.float64))
    assert t.node_count() == 2  # root + qa1 child

    enc = np.zeros((1, 146, 8, 8), dtype=np.float32)
    leaf_id, node_path, _legal, term_q = t.walker_descend_puct(
        root, cb_pre, 2.5, 1.0, 1.0, 0, enc,
    )
    assert t.node_count() == 3  # collapse inlined Kb8 as the qa1-child's only child
    assert len(node_path) == 3  # root → qa1_child → kb8_grandchild
    assert term_q is None  # post-Kb8 is non-terminal
    assert t.get_solved_status(leaf_id) == SOLVED_UNKNOWN


def _leaves_at_cap(root_fen: str, first_move: str, cap: int) -> list[tuple[str, list[int], list[int]]]:
    """(FEN, stored legal moves, the board's own legal moves) of every leaf a
    32-sim Gumbel search sends to the network, with the forced-collapse cap at
    ``cap`` and the root prior on ``first_move``."""
    root = chess.Board(root_fen)
    tree = MCTSTree()
    leaves: list[tuple[str, list[int], list[int]]] = []

    class RecordLeaves:
        def evaluate_encoded(self, x, relations=None):
            del relations
            n = np.asarray(x).shape[0]
            flat, counts = tree.get_pending_legal_indices()
            off = 0
            for row, cb in enumerate(tree.pending_leaf_cboards()):
                stored = sorted(int(i) for i in flat[off:off + counts[row]])
                off += int(counts[row])
                leaves.append((cb.fen(), stored, sorted(int(i) for i in cb.legal_move_indices())))
            return np.zeros((n, 4672), np.float32), np.zeros((n, 3), np.float32)

    pre_pol = np.zeros((1, 4672), np.float32)
    pre_pol[0, move_to_index(chess.Move.from_uci(first_move), root)] = 20.0
    previous = set_forced_collapse_cap(cap)
    try:
        run_gumbel_root_many_c(
            None, [root], device="cpu", rng=np.random.default_rng(0),
            cfg=GumbelConfig(simulations=32, topk=2, temperature=0.0, add_noise=False),
            evaluator=RecordLeaves(), vloss_weight=1, tree=tree,
            pre_pol_logits=pre_pol, pre_wdl_logits=np.zeros((1, 3), np.float32),
        )
    finally:
        assert set_forced_collapse_cap(previous) == cap
    return leaves


def test_a_capped_collapse_stores_the_legal_moves_of_the_board_it_stopped_on():
    """The Gumbel walk reuses the legal list try_forced_collapse generated for
    the leaf. When the depth cap stops the chain right AFTER a push, there is
    no list for the new board and a fresh one must be generated. With the cap
    at 1 every forced reply ends that way: after Qa1+ the leaf (black, only
    Kb8) collapses to the white-to-move board, whose stored legal moves must
    be its own, not the single forced reply. That the cap of 1 really reached
    the walk is the next test's claim: this board is a leaf at any cap.

    MUTANT: dropping the `*n_legal_out = -1` reset before the push in
    try_forced_collapse stores [Kb8] for the post-Kb8 boards and fails this.
    """
    leaves = _leaves_at_cap("k7/8/2K5/8/8/8/8/3Q4 w - - 0 1", "d1a1", 1)
    assert any(fen.startswith("1k6/8/2K5/8/8/8/8/Q7 w") for fen, _, _ in leaves), leaves
    assert not [leaf for leaf in leaves if leaf[1] != leaf[2]]


def test_the_forced_collapse_cap_reaches_the_leaf_walk():
    """``set_forced_collapse_cap`` must change where the walk stops, or the
    test above no longer exercises the capped exit and passes for nothing.
    After Qa2+ two plies are forced: Kxa2, then Ka7 (white's only move). The
    board between them is a leaf only when the cap ends the chain there; the
    production cap runs through to the black-to-move board after Ka7.

    MUTANT: passing a literal 16 to try_forced_collapse in gss_prepare_batch
    (the hook is accepted and ignored) leaves the test above green and fails
    this one.
    """
    root, first_move = "8/6p1/K3Q3/8/1q6/8/8/k7 w - - 0 1", "e6a2"
    mid_chain, chain_end = "8/6p1/K7/8/1q6/8/k7/8 w", "8/K5p1/8/8/1q6/8/k7/8 b"
    capped = _leaves_at_cap(root, first_move, 1)
    full = _leaves_at_cap(root, first_move, 16)

    stopped = [leaf for leaf in capped if leaf[0].startswith(mid_chain)]
    assert stopped, capped
    only_move = move_to_index(chess.Move.from_uci("a6a7"), chess.Board(stopped[0][0]))
    assert all(stored == [only_move] for _, stored, _ in stopped), stopped

    assert not [leaf for leaf in full if leaf[0].startswith(mid_chain)]
    # Not absent because the line was never searched: the full walk went past it.
    assert any(fen.startswith(chain_end) for fen, _, _ in full), full
