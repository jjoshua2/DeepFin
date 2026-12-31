"""`GumbelConfig.repetition_draw` (#1581): the search-time twofold rule.

``any_twofold`` (default) scores a position that occurred anywhere earlier in
the game -- the history before the search root included -- as an exact draw the
first time the search reaches it. ``in_tree_twofold`` (lc0) counts only an
earlier occurrence at or after the root. Every test here observes the rule
change a search (or a terminal verdict); none reads source text.
"""
from __future__ import annotations

import dataclasses
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.mcts.gumbel import (
    REPETITION_DRAW_ANY_TWOFOLD,
    REPETITION_DRAW_IN_TREE_TWOFOLD,
    GumbelConfig,
    is_repetition_since,
    repetition_rule_code,
    validate_gumbel_config,
)
from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
from chess_anti_engine.mcts.vloss import MAX_PATH
from chess_anti_engine.moves import index_to_move, move_to_index

RULES = (REPETITION_DRAW_ANY_TWOFOLD, REPETITION_DRAW_IN_TREE_TWOFOLD)


class MaterialEval:
    """WDL from side-to-move material read off planes 0..11 (us P..K, them P..K);
    flat policy. Deterministic and batch-invariant."""

    def evaluate_encoded(self, x: Any, relations: Any = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        x = np.asarray(x, dtype=np.float32)
        n = x.shape[0]
        cnt = x[:, :12].reshape(n, 12, 64).sum(-1)
        w = np.array([1, 3, 3, 5, 9, 0], np.float32)
        v = np.tanh(((cnt[:, :6] * w).sum(1) - (cnt[:, 6:12] * w).sum(1)) / 6.0)
        wdl = np.stack([v * 3.0, np.zeros(n), -v * 3.0], 1).astype(np.float32)
        return np.zeros((n, 4672), np.float32), wdl


class ZeroEval:
    """Every position level, flat policy: the search wanders, so cycles occur."""

    def evaluate_encoded(self, x: Any, relations: Any = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        n = np.asarray(x).shape[0]
        return np.zeros((n, 4672), np.float32), np.zeros((n, 3), np.float32)


# Black (to move) is a queen and rook down. History 1...Nf6 2.Kg1 Ng8 3.Kh1 returns
# to the start, so 3...Nf6 repeats a PRE-ROOT position exactly once.
_REPRO_FEN = "6nk/8/8/8/8/Q7/8/1R5K b - - 0 1"
_REPRO_MOVES = ("g8f6", "h1g1", "f6g8", "g1h1")


def _repro_board(moves: tuple[str, ...] = _REPRO_MOVES) -> chess.Board:
    b = chess.Board(_REPRO_FEN)
    for u in moves:
        b.push_uci(u)
    return b


def _cfg(rule: str, sims: int = 64) -> GumbelConfig:
    return GumbelConfig(simulations=sims, topk=16, temperature=0.0, add_noise=False, repetition_draw=rule)


def _c_search(board: chess.Board, cfg: GumbelConfig, evaluator: Any = None, **kw: Any) -> Any:
    return run_gumbel_root_many_c(
        None, [board], device="cpu", rng=np.random.default_rng(0), cfg=cfg,
        evaluator=MaterialEval() if evaluator is None else evaluator, vloss_weight=1, **kw,
    )


def _idx(board: chess.Board, uci: str) -> int:
    return int(move_to_index(chess.Move.from_uci(uci), board))


@pytest.mark.parametrize("rule", RULES)
def test_a_pre_root_twofold_follows_the_rule(rule: str) -> None:
    """The repro of #1581 under both rules.

    any_twofold: the losing side's 3...Nf6 repeats a pre-root position, scores
    an exact draw and takes the whole target. in_tree_twofold: the earlier
    occurrence is before the root, so Nf6 is searched like any other move and
    loses its pull. python-chess confirms the premise: the child is a twofold
    counted from the game start and not counted from the root.
    """
    board = _repro_board()
    child = board.copy()
    child.push_uci("g8f6")
    assert child.is_repetition(2)
    assert not child.is_repetition(3)
    assert not is_repetition_since(child, len(board.move_stack))
    rep = _idx(board, "g8f6")
    c_probs, _c_act, c_vals = _c_search(board, _cfg(rule))[:3]
    if rule == REPETITION_DRAW_ANY_TWOFOLD:
        assert c_probs[0][rep] > 0.9
        assert c_vals[0] == pytest.approx(0.0, abs=1e-9)
    else:
        assert c_probs[0][rep] < 0.5
        assert c_vals[0] < -0.5


def test_without_pre_root_history_both_rules_search_identically() -> None:
    """A FEN-only root has no pre-root occurrence, so the rule cannot matter:
    the two searches are byte-identical (in-tree twofolds fire in both)."""
    board = chess.Board(_repro_board().fen())
    a = _c_search(board, _cfg(REPETITION_DRAW_ANY_TWOFOLD), evaluator=ZeroEval())
    b = _c_search(board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD), evaluator=ZeroEval())
    assert a[0][0].tobytes() == b[0][0].tobytes()
    assert a[1] == b[1]
    assert a[2] == b[2]


@pytest.mark.parametrize("rule", RULES)
def test_a_genuine_threefold_is_a_draw_under_both_rules(rule: str) -> None:
    """Nh5-f6 reaches a position for the THIRD time (two pre-root occurrences):
    game over, a draw, so the losing side takes it under either rule."""
    board = _repro_board(("g8f6", "h1g1", "f6h5", "g1h1", "h5f6", "h1g1", "f6h5", "g1h1"))
    child = board.copy()
    child.push_uci("h5f6")
    assert child.is_repetition(3)
    rep = _idx(board, "h5f6")
    c_probs, _a, c_vals = _c_search(board, _cfg(rule))[:3]
    assert c_probs[0][rep] > 0.9
    assert c_vals[0] == pytest.approx(0.0, abs=1e-9)


def test_is_repetition_since_counts_from_the_given_ply() -> None:
    board = _repro_board()
    child = board.copy()
    child.push_uci("g8f6")
    root_len = len(board.move_stack)
    # Counted from the original start the occurrence is in-tree again.
    assert is_repetition_since(child, 0)
    assert not is_repetition_since(child, root_len)
    assert child.fen() == chess.Board(child.fen()).fen()   # the helper restored the stack


# --- tree reuse -----------------------------------------------------------------

# Only kings can move (the pawns are blocked), so cycles are everywhere.
_BLOCKED_FEN = "4k3/8/8/p1p1p1p1/P1P1P1P1/8/8/4K3 w - - 0 1"


def _stale_twofold_marks(tree: MCTSTree, rid: int, root: chess.Board) -> dict[int, int]:
    """Visited twofold-DRAW leaves of rid's subtree whose earlier occurrence is
    BEFORE the root (a twofold by the legacy rule, not by the in-tree rule),
    mapped to their visit counts."""
    root_len = len(root.move_stack)
    out: dict[int, int] = {}
    stack: list[tuple[int, chess.Board]] = [(rid, root)]
    while stack:
        nid, b = stack.pop()
        if not tree.is_expanded(nid):
            continue
        actions, visits = tree.get_children_visits(nid)
        for a, v in zip(np.asarray(actions), np.asarray(visits)):
            if v <= 0:
                continue
            cid = tree.find_child(nid, int(a))
            cb = b.copy()
            cb.push(index_to_move(int(a), cb))
            if tree.is_expanded(cid):
                stack.append((cid, cb))
            elif (tree.get_solved_status(cid) == 2 and cb.is_repetition(2)
                  and not is_repetition_since(cb, root_len) and not cb.is_repetition(3)):
                out[int(cid)] = int(v)
    return out


@pytest.mark.parametrize("rule", RULES)
def test_reuse_reverts_pre_root_twofold_marks_after_two_moves(rule: str) -> None:
    """Search, play two moves, search again on the carried subtree.

    A twofold DRAW mark is relative to the root it was made under: the line
    Ke2 Kf8 Ke1 Ke8 returns to the FIRST root, an in-tree twofold then; after
    1.Ke2 Kf8 that position is pre-root. Under the in-tree rule the reused search
    must revert those marks (and subtract their visits from every ancestor);
    under the legacy rule they stay -- the positive control that makes the
    in-tree assertion non-vacuous.
    """
    board = chess.Board(_BLOCKED_FEN)
    out = _c_search(board, _cfg(rule, sims=512), evaluator=ZeroEval())
    tree, rids = out[4], out[5]
    rid = int(rids[0])
    for u in ("e1e2", "e8f8"):
        rid = tree.find_child(rid, _idx(board, u))
        board.push_uci(u)
        assert rid >= 0
    stale_before = _stale_twofold_marks(tree, rid, board)
    assert stale_before, "the first search made no mark that the advance makes pre-root (vacuous)"

    _c_search(board, _cfg(rule, sims=8), evaluator=ZeroEval(), tree=tree, root_node_ids=[rid])
    stale_after = _stale_twofold_marks(tree, rid, board)
    if rule == REPETITION_DRAW_IN_TREE_TWOFOLD:
        assert stale_after == {}
    else:
        assert set(stale_before) <= set(stale_after)


def test_invalidation_subtracts_the_reverted_visits_from_the_root() -> None:
    board = chess.Board(_BLOCKED_FEN)
    out = _c_search(board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=512), evaluator=ZeroEval())
    tree, rid = out[4], int(out[5][0])
    for u in ("e1e2", "e8f8"):
        rid = tree.find_child(rid, _idx(board, u))
        board.push_uci(u)
    stale = _stale_twofold_marks(tree, rid, board)
    assert stale
    # Visits below the root: every reverted leaf's visits leave each ancestor,
    # so the root's children lose exactly their sum.
    below = int(np.asarray(tree.get_children_visits(rid)[1]).sum())
    from chess_anti_engine.encoding.cboard_encode import CBoard

    assert tree.invalidate_repetition_draws(rid, CBoard.from_board(board)) == len(stale)
    assert int(np.asarray(tree.get_children_visits(rid)[1]).sum()) == below - sum(stale.values())
    assert all(tree.get_solved_status(c) == 0 for c in stale)
    assert _stale_twofold_marks(tree, rid, board) == {}
    # Idempotent: nothing left to revert.
    assert tree.invalidate_repetition_draws(rid, CBoard.from_board(board)) == 0


# Black has exactly one legal move every turn (Ka8-b8-a8: a7/b6 blocked, b7 hit by
# a6, c8 by Bh3, c7 by Nd5), so a black node is solved by its single child alone.
_SHUTTLE_FEN = "k7/p7/Pp6/1P1N4/8/7B/6PP/7K w - - 0 1"


def test_invalidation_drops_an_ancestor_proof_that_rested_on_a_reverted_draw() -> None:
    """The bottom-up re-resolve, exercised: 1.Kg1 Kb8 2.Kh1 Ka8 returns to the
    first root, an in-tree twofold DRAW, and the black node after 2.Kh1 (one legal
    move) is solved DRAW from that leaf alone. After 1.Kg1 Kb8 is played the leaf
    repeats a pre-root position, so it is reverted -- and the proof above it must
    go with it, or the reused search would treat 2.Kh1 as a proven draw."""
    from chess_anti_engine.encoding.cboard_encode import CBoard

    board = chess.Board(_SHUTTLE_FEN)
    out = _c_search(board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=512), evaluator=ZeroEval())
    tree, rid = out[4], int(out[5][0])
    for u in ("h1g1", "a8b8"):
        rid = tree.find_child(rid, _idx(board, u))
        board.push_uci(u)
    after_kh1 = tree.find_child(rid, _idx(board, "g1h1"))
    assert after_kh1 >= 0
    assert tree.get_solved_status(after_kh1) == 2, "no proof rests on the twofold leaf (vacuous)"
    assert tree.invalidate_repetition_draws(rid, CBoard.from_board(board)) >= 1
    assert tree.get_solved_status(after_kh1) == 0


# -- the per-chunk walk skip (#1593 review M1) ---------------------------------
#
# The UCI loop runs a 64-2048-sim chunk at a time and gumbel_c calls
# `invalidate_repetition_draws` on every reused root, so the subtree walk ran
# once per chunk on a root that had not moved. It now runs only when it could
# revert something: `repetition_walks()` counts the walks that ran.


def _cb(board: chess.Board) -> Any:
    from chess_anti_engine.encoding.cboard_encode import CBoard

    return CBoard.from_board(board)


def _advanced_in_tree_tree() -> tuple[MCTSTree, int, chess.Board]:
    """An in-tree search, then 1.Ke2 Kf8 played: the carried root's subtree
    holds twofold marks that are pre-root now (see the reuse test above)."""
    board = chess.Board(_BLOCKED_FEN)
    out = _c_search(board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=512), evaluator=ZeroEval())
    tree, rid = out[4], int(out[5][0])
    for u in ("e1e2", "e8f8"):
        rid = tree.find_child(rid, _idx(board, u))
        board.push_uci(u)
    assert _stale_twofold_marks(tree, rid, board), "nothing to revert (vacuous)"
    return tree, rid, board


def _chunk(tree: MCTSTree, rid: int, board: chess.Board, sims: int = 32) -> int:
    """One reused in-tree chunk, as the UCI loop runs it; returns its root."""
    out = _c_search(board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=sims), evaluator=ZeroEval(),
                    tree=tree, root_node_ids=[rid])
    return int(out[5][0])


def test_an_unmoved_root_is_walked_once_not_on_every_chunk() -> None:
    """The first chunk on a moved root walks and reverts; the chunks after it
    on the same root do not walk, and a python-chess replay of the tree finds
    nothing a walk would have reverted after each. A search that starts from a fresh root (one
    with history, so pre-root repeats exist) never needs a walk at all."""
    tree, rid, board = _advanced_in_tree_tree()
    walks = tree.repetition_walks()
    assert _chunk(tree, rid, board) == rid
    assert tree.repetition_walks() == walks + 1
    assert _stale_twofold_marks(tree, rid, board) == {}
    for _ in range(3):
        assert _chunk(tree, rid, board) == rid
        assert tree.repetition_walks() == walks + 1
        assert _stale_twofold_marks(tree, rid, board) == {}
    # A walk forced now (the clean root moved to node 0 and back) reverts
    # nothing: the skipped walks would have reverted nothing either.
    tree.invalidate_repetition_draws(0, _cb(chess.Board(_BLOCKED_FEN)))
    assert tree.invalidate_repetition_draws(rid, _cb(board)) == 0
    assert tree.repetition_walks() == walks + 3

    fresh_board = chess.Board(_BLOCKED_FEN)
    for u in ("e1e2", "e8f8", "e2e1", "f8e8"):
        fresh_board.push_uci(u)
    out = _c_search(fresh_board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=256), evaluator=ZeroEval())
    fresh, root = out[4], int(out[5][0])
    for _ in range(3):
        assert _chunk(fresh, root, fresh_board) == root
        assert _stale_twofold_marks(fresh, root, fresh_board) == {}
    assert fresh.repetition_walks() == 0


def test_a_root_that_moved_or_changed_ply_or_history_is_walked() -> None:
    """The skip holds only for the same node with the same root board. A root
    advanced to is walked (and reverted); the same node offered at another
    absolute ply, or with another game history, is walked too, because the
    in-tree test reads the ply and the walk's repetition test the history."""
    tree, rid, board = _advanced_in_tree_tree()
    _chunk(tree, rid, board)
    walks = tree.repetition_walks()
    assert tree.invalidate_repetition_draws(rid, _cb(board)) == 0
    assert tree.repetition_walks() == walks                     # skipped

    for u in ("e2e1", "f8e8"):
        rid = tree.find_child(rid, _idx(board, u))
        board.push_uci(u)
        assert rid >= 0
    _chunk(tree, rid, board)
    assert tree.repetition_walks() == walks + 1                 # moved: walked
    assert _stale_twofold_marks(tree, rid, board) == {}
    assert tree.invalidate_repetition_draws(rid, _cb(board)) == 0
    assert tree.repetition_walks() == walks + 1                 # unmoved: skipped

    renumbered = _renumbered(_BLOCKED_FEN, 9, tuple(m.uci() for m in board.move_stack))
    tree.invalidate_repetition_draws(rid, _cb(renumbered))
    assert tree.repetition_walks() == walks + 2                 # other ply: walked

    # Ke1/Ke8 again at the same ply, by another route: other history.
    other = chess.Board(_BLOCKED_FEN)
    for u in ("e1d1", "e8d8", "d1e1", "d8e8"):
        other.push_uci(u)
    assert other.board_fen() == board.board_fen()
    assert other.ply() == board.ply()
    tree.invalidate_repetition_draws(rid, _cb(board))           # back to the clean root
    walks = tree.repetition_walks()
    tree.invalidate_repetition_draws(rid, _cb(other))
    assert tree.repetition_walks() == walks + 1                 # other history: walked


def _draw_leaves(tree: MCTSTree, rid: int) -> set[int]:
    out: set[int] = set()
    todo = [rid]
    while todo:
        nid = todo.pop()
        actions, visits = tree.get_children_visits(nid)
        for a, v in zip(np.asarray(actions), np.asarray(visits)):
            cid = tree.find_child(nid, int(a))
            if v > 0 and tree.is_expanded(cid):
                todo.append(cid)
            elif v > 0 and tree.get_solved_status(cid) == 2:
                out.add(cid)
    return out


@pytest.mark.parametrize("games", [1, 40])
def test_the_walk_reverts_exactly_the_marks_that_a_replay_of_the_tree_finds(games: int) -> None:
    """The walk replays only the lines to a draw leaf, and only as far as a
    position from before the root can come back. With 40 games in one tree it
    replays every line of the one it is asked for. Both must find what a
    python-chess replay of the whole kept part finds, and touch no other draw.
    The positions have pawn moves and captures in the tree, not only shuffles."""
    reverted, kept, odd = {1: 0, 2: 0}, 0, False
    for fen in (_BLOCKED_FEN, _SHUTTLE_FEN, "8/5k2/3p4/3P1p2/5P2/4K3/8/2B3n1 w - - 0 1"):
        for before in (0, 4):
            board = chess.Board(fen)
            for _ in range(before // 4):       # there and back: the history before the search's root
                for _ply in range(2):
                    board.push(next(m for m in board.legal_moves if board.piece_type_at(m.from_square) == chess.KING))
                for m in (board.move_stack[-2], board.move_stack[-1]):
                    board.push(chess.Move(m.to_square, m.from_square))
            out = run_gumbel_root_many_c(
                None, [board.copy() for _ in range(games)], device="cpu", rng=np.random.default_rng(0),
                cfg=_cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=1200 if games == 1 else 600), evaluator=ZeroEval(), vloss_weight=1)
            tree, root = out[4], int(out[5][games // 2])
            for a1, v1 in zip(*map(np.asarray, tree.get_children_visits(root))):
                first = tree.find_child(root, int(a1))
                if v1 == 0 or not tree.is_expanded(first):
                    continue
                b1 = board.copy()
                b1.push(index_to_move(int(a1), b1))
                roots = [(first, b1)]           # one ply on: only the position just left can come back
                if odd := not odd:              # two plies on
                    roots = []
                    for a2, v2 in zip(*map(np.asarray, tree.get_children_visits(first))):
                        rid = tree.find_child(first, int(a2))
                        if v2 > 0 and tree.is_expanded(rid):
                            b2 = b1.copy()
                            b2.push(index_to_move(int(a2), b2))
                            roots.append((rid, b2))
                for rid, now in roots:
                    stale, draws = set(_stale_twofold_marks(tree, rid, now)), _draw_leaves(tree, rid)
                    assert tree.invalidate_repetition_draws(rid, _cb(now)) == len(stale)
                    assert _draw_leaves(tree, rid) == draws - stale
                    reverted[len(now.move_stack) - before] += len(stale)
                    kept += len(draws - stale)
    assert min(reverted.values()) > 5, reverted
    assert kept > 15, kept


def test_the_engine_walks_the_kept_tree_before_it_sizes_the_first_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inside the chunk the walk would run past the time that the chunk was cut
    to, and would be measured as a part of it."""
    from chess_anti_engine.uci.protocol import parse_command
    from tests.test_uci_search_options import _make_engine, _setoption

    engine = _make_engine()
    worker, seen = engine._worker, []
    size = worker._chunk_budget

    def sized(allowed: set[int] | None) -> int:
        seen.append(worker._tree.repetition_walks() if worker._tree is not None else None)
        return size(allowed)

    try:
        _setoption(engine, f"setoption name RepetitionDraw value {REPETITION_DRAW_IN_TREE_TWOFOLD}")
        engine.dispatch(parse_command(f"position fen {_BLOCKED_FEN}"))
        engine.dispatch(parse_command("go nodes 512"))
        engine._wait_for_search()
        first = worker._tree
        assert first is not None
        assert first.repetition_walks() == 0
        monkeypatch.setattr(worker, "_chunk_budget", sized)
        engine.dispatch(parse_command(f"position fen {_BLOCKED_FEN} moves e1e2 e8f8"))
        engine.dispatch(parse_command("go nodes 2048"))
        engine._wait_for_search()
        assert worker._tree is first, "the tree was not kept (vacuous)"
        assert set(seen) == {1}
        assert first.repetition_walks() == 1
    finally:
        worker.close()


def _other_root_search(tree: MCTSTree, rid: int, board: chess.Board) -> None:
    """A search on the first root (node 0), an ancestor of ``rid``: its marks
    under ``rid`` are relative to node 0's ply."""
    del rid, board
    first = chess.Board(_BLOCKED_FEN)
    _c_search(first, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=32), evaluator=ZeroEval(),
              tree=tree, root_node_ids=[0])


def _two_root_search(tree: MCTSTree, rid: int, board: chess.Board) -> None:
    """One search on node 0 and ``rid`` together. ``rid`` last, so its reuse
    walk leaves it the clean root; only the search itself can forget it."""
    run_gumbel_root_many_c(
        None, [chess.Board(_BLOCKED_FEN), board], device="cpu", rng=np.random.default_rng(0),
        cfg=_cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=32), evaluator=ZeroEval(), vloss_weight=1,
        tree=tree, root_node_ids=[0, rid],
    )


def _first_visited_child(tree: MCTSTree, rid: int) -> int:
    actions, visits = tree.get_children_visits(rid)
    a = int(np.asarray(actions)[int(np.argmax(np.asarray(visits)))])
    return int(tree.find_child(rid, a))


# The PUCT descents (walkers, UseVL / pool): c_puct, fpu at root, fpu
# reduction, vloss weight; and a registered input plane count.
_PUCT_ARGS = (1.4, 0.0, 0.2, 1)
_PUCT_PLANES = 146


def _walker_descend(tree: MCTSTree, rid: int, board: chess.Board) -> tuple[Any, Any, float | None]:
    """Return the leaf's path, legal moves and terminal Q (None for a live leaf)."""
    enc = np.zeros((1, _PUCT_PLANES, 8, 8), dtype=np.float32)
    _leaf, path, legal, term_q = tree.walker_descend_puct(rid, _cb(board), *_PUCT_ARGS, enc)
    return path, legal, term_q


# A tablebase piece limit for the `_tb` descents (what production calls once a
# tablebase is loaded). These positions have more pieces, so no leaf is probed.
_TB_MAX_PIECES = 5


def _walker_descend_tb(tree: MCTSTree, rid: int, board: chess.Board) -> None:
    enc = np.zeros((1, _PUCT_PLANES, 8, 8), dtype=np.float32)
    tree.walker_descend_puct_tb(rid, _cb(board), *_PUCT_ARGS, enc, _TB_MAX_PIECES)


def _batch_descend(
    tree: MCTSTree, rid: int, board: chess.Board, n: int = 8, *, tb: bool = False,
) -> dict[str, Any]:
    """One batched descent of ``n`` leaves, as the UseVL / pool chunker runs it
    (``tb``: its tablebase variant)."""
    bufs: dict[str, Any] = {
        "n": n,
        "enc": np.zeros((n, _PUCT_PLANES, 8, 8), dtype=np.float32),
        "leaf_ids": np.zeros(n, dtype=np.int32),
        "path_buf": np.zeros(n * MAX_PATH, dtype=np.int32),
        "path_lens": np.zeros(n, dtype=np.int32),
        "legal_buf": np.zeros(n * 256, dtype=np.int32),
        "legal_lens": np.zeros(n, dtype=np.int32),
        "term_qs": np.zeros(n, dtype=np.float64),
        "is_term": np.zeros(n, dtype=np.int8),
    }
    out = (bufs["enc"], bufs["leaf_ids"], bufs["path_buf"], bufs["path_lens"],
           bufs["legal_buf"], bufs["legal_lens"], bufs["term_qs"], bufs["is_term"])
    if tb:
        tree.batch_descend_puct_tb(rid, _cb(board), n, _TB_MAX_PIECES, *_PUCT_ARGS, *out)
    else:
        assert tree.batch_descend_puct(rid, _cb(board), n, *_PUCT_ARGS, *out) == n
    return bufs


_FORGETTING_OPS = {
    "mark_solved_path": lambda t, r, b: t.mark_solved_path(
        np.array([r, _first_visited_child(t, r)], dtype=np.int32), 2),
    "backprop": lambda t, r, b: t.backprop(np.array([r, _first_visited_child(t, r)], dtype=np.int32), 0.0),
    "backprop_many": lambda t, r, b: t.backprop_many(
        [np.array([r, _first_visited_child(t, r)], dtype=np.int32)], [0.0]),
    "select_leaves": lambda t, r, b: t.select_leaves(np.array([r], dtype=np.int32), 1.0, 0.0, 0.0),
    "search_on_another_root": _other_root_search,
    "search_on_two_roots": _two_root_search,
    "walker_descend_puct": _walker_descend,
    "batch_descend_puct": _batch_descend,
    # The `_tb` variants share each body's forget today; a split must keep it.
    "walker_descend_puct_tb": _walker_descend_tb,
    "batch_descend_puct_tb": lambda t, r, b: _batch_descend(t, r, b, tb=True),
}


@pytest.mark.parametrize("op", sorted(_FORGETTING_OPS))
def test_anything_else_that_adds_visits_or_marks_forces_the_next_walk(op: str) -> None:
    """The skip assumes every visit and mark since the last walk came from an
    in-tree search on that root alone. Each other writer -- Python-driven
    backup and marking, the PUCT selection, a Gumbel search on another root
    or on several -- must make the next call on the unmoved root walk."""
    tree, rid, board = _advanced_in_tree_tree()
    _chunk(tree, rid, board)
    walks = tree.repetition_walks()
    tree.invalidate_repetition_draws(rid, _cb(board))
    assert tree.repetition_walks() == walks                     # the skip, before
    _FORGETTING_OPS[op](tree, rid, board)
    walks = tree.repetition_walks()   # a search op walks its own reused roots
    tree.invalidate_repetition_draws(rid, _cb(board))
    assert tree.repetition_walks() == walks + 1, op


def _walker_descend_to_an_eval(tree: MCTSTree, rid: int, board: chess.Board) -> Any:
    """Walker descents until one stops at a leaf that needs the network (a
    terminal is backed up, as the walker pool does)."""
    for _ in range(64):
        path, legal, term_q = _walker_descend(tree, rid, board)
        if term_q is None:
            return path, legal
        tree.backprop(path, term_q)
    raise AssertionError("every descent ended at a terminal")


def _walker_integrate(tree: MCTSTree, pending: Any) -> None:
    path, legal = pending
    tree.walker_integrate_leaf(path, legal, np.zeros(4672, dtype=np.float32),
                               np.zeros(3, dtype=np.float32), _PUCT_ARGS[3])


def _batch_descend_to_an_eval(tree: MCTSTree, rid: int, board: chess.Board) -> dict[str, Any]:
    bufs = _batch_descend(tree, rid, board)
    assert not bufs["is_term"].all(), "every leaf terminal: nothing to integrate (vacuous)"
    return bufs


def _batch_integrate(tree: MCTSTree, bufs: dict[str, Any]) -> None:
    n = bufs["n"]
    tree.batch_integrate_leaves(
        n, bufs["path_buf"], bufs["path_lens"], bufs["legal_buf"], bufs["legal_lens"],
        bufs["is_term"], np.zeros((n, 4672), dtype=np.float32), np.zeros((n, 3), dtype=np.float32),
        _PUCT_ARGS[3],
    )


_PUCT_INTEGRATIONS = {
    "walker_integrate_leaf": (_walker_descend_to_an_eval, _walker_integrate),
    "batch_integrate_leaves": (_batch_descend_to_an_eval, _batch_integrate),
}


@pytest.mark.parametrize("op", sorted(_PUCT_INTEGRATIONS))
def test_integrating_a_puct_leaf_forces_the_next_walk(op: str) -> None:
    """A PUCT descent and the integration of its evaluated leaf are separate
    calls, with the network in between. The descent already forgets the clean
    root; the integration (which expands the leaf and backs up its value) must
    too, so a walk that re-made the clean root between the two cannot keep the
    skip."""
    tree, rid, board = _advanced_in_tree_tree()
    _chunk(tree, rid, board)
    descend, integrate = _PUCT_INTEGRATIONS[op]
    pending = descend(tree, rid, board)
    tree.invalidate_repetition_draws(rid, _cb(board))
    walks = tree.repetition_walks()
    tree.invalidate_repetition_draws(rid, _cb(board))
    assert tree.repetition_walks() == walks                     # the skip, re-made
    integrate(tree, pending)
    tree.invalidate_repetition_draws(rid, _cb(board))
    assert tree.repetition_walks() == walks + 1, op


def _rebuild_first_root(tree: MCTSTree) -> None:
    """The first root again, at node 0, on the emptied tree."""
    assert tree.add_root(0, 0.0, _cb(chess.Board(_BLOCKED_FEN))) == 0


def _reset(tree: MCTSTree) -> None:
    tree.reset()
    _rebuild_first_root(tree)


def _reset_compact(tree: MCTSTree) -> None:
    tree.reset_compact()
    _rebuild_first_root(tree)


def _compact_at_node_0(tree: MCTSTree) -> None:
    n = tree.node_count()
    assert tree.compact_to_subtree(0) == 0
    assert tree.node_count() == n, "compaction at node 0 dropped nodes (ids moved)"


_RENUMBERING_OPS = {
    "reset": _reset,
    "reset_compact": _reset_compact,
    "compact_to_subtree": _compact_at_node_0,
}


@pytest.mark.parametrize("op", sorted(_RENUMBERING_OPS))
def test_anything_that_renumbers_the_nodes_forces_the_next_walk(op: str) -> None:
    """reset and reset_compact reuse node ids from 0, and compact_to_subtree
    renumbers every kept node, so the clean root's id stops meaning the node
    that was walked. Each must make the next call walk, even where the id and
    the root board come back unchanged: node 0 with the first root's board
    after a reset, and every id after a compaction at node 0 (which keeps
    them all)."""
    tree, _rid, _board = _advanced_in_tree_tree()
    first = _cb(chess.Board(_BLOCKED_FEN))
    tree.invalidate_repetition_draws(0, first)
    walks = tree.repetition_walks()
    tree.invalidate_repetition_draws(0, first)
    assert tree.repetition_walks() == walks                     # the skip, before
    _RENUMBERING_OPS[op](tree)
    tree.invalidate_repetition_draws(0, first)
    assert tree.repetition_walks() == walks + 1, op


class _DrawEverywhereProbe:
    """A tablebase stand-in that proves every eligible leaf a draw."""

    max_pieces = 32

    def __init__(self) -> None:
        self.marked = 0

    def apply(self, boards: Any, wdl: Any, indices: Any = None, solved_out: Any = None) -> None:
        del wdl, indices
        if solved_out is not None:
            solved_out[:] = 2
            self.marked += len(boards)


def test_a_tablebase_draw_keeps_the_skip_and_a_forced_walk_reverts_nothing() -> None:
    """The walk reverts only UNEXPANDED draw leaves; a tablebase DRAW lands on
    a leaf the running search evaluated, which it expands. So an in-tree chunk
    on the clean root that marks tablebase draws keeps the skip -- and a walk
    forced afterwards (the clean root moved to node 0 and back) reverts
    nothing, i.e. skipping it lost nothing."""
    tree, rid, board = _advanced_in_tree_tree()
    _chunk(tree, rid, board)
    walks = tree.repetition_walks()
    probe = _DrawEverywhereProbe()
    _c_search(board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=512), evaluator=ZeroEval(),
              tree=tree, root_node_ids=[rid], tb_probe=probe)
    assert probe.marked > 0
    assert tree.repetition_walks() == walks
    assert _stale_twofold_marks(tree, rid, board) == {}
    tree.invalidate_repetition_draws(0, _cb(chess.Board(_BLOCKED_FEN)))
    assert tree.repetition_walks() == walks + 1
    assert tree.invalidate_repetition_draws(rid, _cb(board)) == 0
    assert tree.repetition_walks() == walks + 2


def _renumbered(fen: str, fullmove: int, moves: tuple[str, ...]) -> chess.Board:
    """Same position and history, different absolute numbering."""
    b = chess.Board(fen)
    b.fullmove_number = fullmove
    for u in moves:
        b.push_uci(u)
    return b


def test_reuse_under_the_in_tree_rule_refuses_a_renumbered_root() -> None:
    """Codex P2 on #1593: the board/history context match ignores the absolute
    ply, but the in-tree rule compares the root's ply with the plies cached in the
    carried subtree. A root whose numbering moved (only fullmove_number differs)
    must get a fresh root, and the search must leave no pre-root twofold DRAW."""
    moves = ("e1e2", "e8f8")
    first = _renumbered(_BLOCKED_FEN, 30, ())
    out = _c_search(first, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=512), evaluator=ZeroEval())
    tree, rid = out[4], int(out[5][0])
    for u in moves:
        rid = tree.find_child(rid, _idx(first, u))
        first.push_uci(u)
    board = _renumbered(_BLOCKED_FEN, 1, moves)
    from chess_anti_engine.encoding.cboard_encode import CBoard

    cb = CBoard.from_board(board)
    assert tree.root_context_matches(rid, cb), "history context differs (vacuous)"
    assert not tree.root_context_matches(rid, cb, True)

    again = _c_search(board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=256), evaluator=ZeroEval(),
                      tree=tree, root_node_ids=[rid])
    new_rid = int(again[5][0])
    assert new_rid != rid
    assert _stale_twofold_marks(tree, new_rid, board) == {}


def test_reuse_under_the_default_rule_still_accepts_a_renumbered_root() -> None:
    """Positive control: the legacy rule never reads the ply, so its reuse is
    unchanged."""
    moves = ("e1e2", "e8f8")
    first = _renumbered(_BLOCKED_FEN, 30, ())
    out = _c_search(first, _cfg(REPETITION_DRAW_ANY_TWOFOLD, sims=256), evaluator=ZeroEval())
    tree, rid = out[4], int(out[5][0])
    for u in moves:
        rid = tree.find_child(rid, _idx(first, u))
        first.push_uci(u)
    board = _renumbered(_BLOCKED_FEN, 1, moves)
    again = _c_search(board, _cfg(REPETITION_DRAW_ANY_TWOFOLD, sims=8), evaluator=ZeroEval(),
                      tree=tree, root_node_ids=[rid])
    assert int(again[5][0]) == rid


@pytest.mark.parametrize("rule", RULES)
def test_the_native_entry_refuses_a_renumbered_root_only_under_the_in_tree_rule(rule: str) -> None:
    """start_gumbel_sims' own context gate carries the same ply check."""
    from chess_anti_engine.encoding.cboard_encode import CBoard

    tree = MCTSTree()
    tree.set_repetition_rule(repetition_rule_code(rule))
    board = _renumbered(_BLOCKED_FEN, 30, ("e1e2", "e8f8"))
    cb = CBoard.from_board(board)
    rid = tree.add_root(1, 0.0, cb)
    legal = cb.legal_move_indices().astype(np.int32)
    tree.expand(rid, legal, np.full(legal.size, 1.0 / legal.size))
    other = CBoard.from_board(_renumbered(_BLOCKED_FEN, 1, ("e1e2", "e8f8")))
    pri = np.zeros(4672, np.float64)
    pri[legal] = 1.0 / legal.size

    def start() -> Any:
        return tree.start_gumbel_sims(
            [other], np.asarray([rid], np.int32), [[int(legal[0])]], [np.zeros(4672, np.float64)], [pri],
            np.ones(1, np.int32), np.zeros(1, np.float64), 0.1, 50.0, 2.5, 1.2, True,
            np.empty((32, 146, 8, 8), np.float32), 0, 1, 0,
        )

    if rule == REPETITION_DRAW_IN_TREE_TWOFOLD:
        with pytest.raises(ValueError, match="different board/history context"):
            start()
    else:
        start()


def test_a_rule_change_on_a_reused_tree_rebuilds_it() -> None:
    """Codex P2 on #1593: a tree searched under one rule holds expanded nodes that
    were terminal-tested under it and are never re-tested on descent. Searching
    it under the other rule with its root ids must rebuild, giving exactly the
    fresh search's result, not reuse the stale subtree."""
    board = _repro_board()
    out = _c_search(board, _cfg(REPETITION_DRAW_IN_TREE_TWOFOLD, sims=256))
    tree, rid = out[4], int(out[5][0])
    nf6 = tree.find_child(rid, _idx(board, "g8f6"))
    assert nf6 >= 0
    assert tree.is_expanded(nf6), "Nf6 was not expanded under the in-tree rule (vacuous)"

    reused = _c_search(board, _cfg(REPETITION_DRAW_ANY_TWOFOLD), tree=tree, root_node_ids=[rid])
    fresh = _c_search(board, _cfg(REPETITION_DRAW_ANY_TWOFOLD))
    assert reused[0][0].tobytes() == fresh[0][0].tobytes()
    assert reused[1] == fresh[1]
    assert reused[2] == fresh[2]
    assert tree.node_count() == fresh[4].node_count()


# White is a light-squared bishop up behind a locked pawn chain. Neither king can
# cross it, and the bishop (light squares of ranks 1-3) never reaches a black
# piece, so no line ends in mate or stalemate: under ZeroEval every evaluation and
# every terminal is exactly 0, while MaterialEval scores each position +-tanh(0.5).
_BISHOP_UP_FEN = "4k3/8/8/p1p1p1p1/P1P1P1P1/8/8/4KB2 w - - 0 1"


def _subtree_max_abs_q(tree: MCTSTree, rid: int) -> float:
    worst, stack = 0.0, [rid]
    while stack:
        nid = stack.pop()
        worst = max(worst, abs(tree.node_q(nid)))
        if tree.is_expanded(nid):
            actions, visits = tree.get_children_visits(nid)
            stack.extend(tree.find_child(nid, int(a))
                         for a, v in zip(np.asarray(actions), np.asarray(visits)) if v > 0)
    return worst


@pytest.mark.parametrize("rule", RULES)
def test_a_fresh_root_takes_no_tt_value_from_the_old_subtree_under_the_in_tree_rule(rule: str) -> None:
    """Codex P2 on #1593 (4765328119): TT donors evaluated under another root.

    After the game advances, a carried root whose support NARROWED is rebuilt
    as a fresh root, and the old subtree stays in the tree uninvalidated. Under
    the in-tree rule an old node's Q counts twofold draws relative to the OLD
    root, some of them pre-root now, so it must not supply a TT value to the
    fresh root's leaves. Search 1 uses MaterialEval and search 2 uses ZeroEval,
    and this position has no mate or stalemate, so any nonzero Q under the fresh
    root was copied from a search-1 donor.

    The default rule is the positive control: its donor eligibility is unchanged,
    the old values still arrive, and that shows the scenario reaches the TT.

    MUTANTS: dropping the in-tree donor check fails the in-tree case (the old
    values leak in). Applying the check under both rules fails the default case.
    Refusing every donor under the in-tree rule passes here; the scripted deep
    transposition in the next test fails it.
    """
    from chess_anti_engine.mcts._mcts_tree import tt_stats

    board = chess.Board(_BISHOP_UP_FEN)
    out = _c_search(board, _cfg(rule, sims=512))
    tree, node = out[4], int(out[5][0])
    for _ in range(2):  # play the two most-visited plies
        actions, visits = tree.get_children_visits(node)
        a = int(np.asarray(actions)[int(np.argmax(visits))])
        node = tree.find_child(node, a)
        board.push(index_to_move(a, board))
    actions, visits = tree.get_children_visits(node)
    allowed = {int(a) for a in np.asarray(actions)[np.argsort(-np.asarray(visits))[:3]]}
    assert 0 < len(allowed) < board.legal_moves.count()

    tt_stats(reset=True)
    again = _c_search(board, _cfg(rule), evaluator=ZeroEval(), tree=tree, root_node_ids=[node],
                      allowed_root_indices_batch=[allowed])
    fresh = int(again[5][0])
    assert fresh != node, "the narrowed root was reused, not rebuilt (vacuous)"
    stats = tt_stats()
    assert stats["probe_hits"] > 0, stats
    leaked = _subtree_max_abs_q(tree, fresh)
    if rule == REPETITION_DRAW_IN_TREE_TWOFOLD:
        assert leaked == 0.0, stats
        assert again[2][0] == 0.0
    else:
        assert leaked > 0.0, stats
        assert stats["reuse"] > 0, stats


# Bare kings and two pawns. 1.a3 Kd8 2.h3 and 1.h3 Ke7 2.Kf1 Kd7 3.Ke1 Kd8 4.a3
# reach the same position, each line just after a pawn move, so the two carry
# equal repetition stacks from there on; their encoder histories (the seven
# previous positions) agree once both are seven plies past it. The second line is
# four plies longer, so the first reaches every shared position earlier.
_TT_ROOT_FEN = "4k3/8/8/8/8/8/P6P/4K3 w - - 0 1"
_TT_LINES = (
    ("a2a3", "e8d8", "h2h3"),
    ("h2h3", "e8e7", "e1f1", "e7d7", "f1e1", "d7d8", "a2a3"),
)
_TT_TAIL = ("d8c8", "e1f2", "c8b8", "f2g3", "b8b7", "g3g4", "b7c7", "g4f5",
            "c7c6", "f5e5", "c6b6", "e5d5", "b6b5", "d5d4")


def _position_key(fen: str) -> str:
    return " ".join(fen.split()[:4])


class _ScriptedEval:
    """Level value and flat policy, except that a scripted position puts nearly
    all its prior on the scripted move, so each simulation walks its line one
    ply deeper. Counts the evaluations of each position (the pending leaf
    boards are the encoded rows, in order)."""

    def __init__(self, tree: MCTSTree, script: dict[str, str]) -> None:
        self.tree, self.script = tree, script
        self.evaluated: dict[str, int] = {}

    def evaluate_encoded(self, x: Any, relations: Any = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        n = np.asarray(x).shape[0]
        pol = np.zeros((n, 4672), np.float32)
        for row, cb in enumerate(self.tree.pending_leaf_cboards()):
            key = _position_key(cb.fen())
            self.evaluated[key] = self.evaluated.get(key, 0) + 1
            uci = self.script.get(key)
            if uci is not None:
                pol[row, _idx(chess.Board(cb.fen()), uci)] = 20.0
        return pol, np.zeros((n, 3), np.float32)


def test_an_exact_context_donor_inside_the_root_subtree_still_gives_its_value() -> None:
    """#1593 review N4: the in-tree rule refuses only donors OUTSIDE the query
    root's subtree. A donor inside it, with the recipient's exact context, must
    still supply its value.

    The two root candidates are the two `_TT_LINES`, then the same tail. For
    the first six tail plies the lines' histories differ (a context reject, so
    both lines evaluate the position); from the seventh on they match, and the
    shorter line's node is the donor: the longer line never evaluates it. In
    one cold search every donor is inside the root's subtree, and a FEN root
    has no pre-root history, so the in-tree rule takes exactly the default
    rule's donors.

    MUTANT: refusing every donor under the in-tree rule fails this (each shared
    position is evaluated twice, with no reuse).
    """
    from chess_anti_engine.mcts._mcts_tree import tt_stats

    root = chess.Board(_TT_ROOT_FEN)
    script: dict[str, str] = {}
    for line in _TT_LINES:
        b = root.copy()
        for ply, uci in enumerate(line + _TT_TAIL):
            if ply:  # the root's candidates come from its prior below
                key = _position_key(b.fen())
                assert script.setdefault(key, uci) == uci
            b.push_uci(uci)
    b = root.copy()
    for uci in _TT_LINES[0]:
        b.push_uci(uci)
    tail_keys: list[str] = []
    for uci in _TT_TAIL:
        b.push_uci(uci)
        tail_keys.append(_position_key(b.fen()))
    pre_pol = np.zeros((1, 4672), np.float32)
    for line in _TT_LINES:
        pre_pol[0, _idx(root, line[0])] = 20.0

    seen: dict[str, tuple[dict[str, int], list[int]]] = {}
    for rule in RULES:
        tree = MCTSTree()
        ev = _ScriptedEval(tree, script)
        tt_stats(reset=True)
        _c_search(root, dataclasses.replace(_cfg(rule), topk=2), evaluator=ev, tree=tree,
                  pre_pol_logits=pre_pol, pre_wdl_logits=np.zeros((1, 3), np.float32))
        seen[rule] = (tt_stats(), [ev.evaluated.get(k, 0) for k in tail_keys])
    stats, evaluated = seen[REPETITION_DRAW_IN_TREE_TWOFOLD]
    assert evaluated == [2] * 6 + [1] * 8, (evaluated, stats)
    assert stats["reuse"] >= 8, stats
    assert seen[REPETITION_DRAW_ANY_TWOFOLD] == seen[REPETITION_DRAW_IN_TREE_TWOFOLD]


# --- the tree object and the config ---------------------------------------------


@pytest.mark.parametrize("tb", [False, True])
@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("threefold", [False, True])
def test_puct_repetition_with_game_history(rule: str, tb: bool, threefold: bool) -> None:
    """One legal branch in the tree forces a visit to the repeated position.
    Both native entry points must preserve a genuine threefold, even when
    both previous occurrences are outside the search."""
    board, move = _repro_board(), "g8f6"
    if threefold:
        board = _repro_board(("g8f6", "h1g1", "f6h5", "g1h1", "h5f6", "h1g1", "f6h5", "g1h1"))
        move = "h5f6"
    after = board.copy()
    after.push_uci(move)
    assert after.is_repetition(2)
    assert after.is_repetition(3) == threefold
    assert not board.is_game_over()
    draw = threefold or rule == REPETITION_DRAW_ANY_TWOFOLD
    for batch in (False, True):
        tree = MCTSTree()
        tree.set_repetition_rule(repetition_rule_code(rule))
        rid = tree.add_root(1, 0.0, _cb(board))
        action = _idx(board, move)
        tree.expand(rid, np.array([action], np.int32), np.ones(1))
        if batch:
            bufs = _batch_descend(tree, rid, board, 1, tb=tb)
            assert bool(bufs["is_term"][0]) == draw
            _batch_integrate(tree, bufs)
        else:
            enc = np.zeros((1, _PUCT_PLANES, 8, 8), np.float32)
            if tb:
                _, path, legal, q, _ = tree.walker_descend_puct_tb(rid, _cb(board), *_PUCT_ARGS, enc, _TB_MAX_PIECES)
            else:
                path, legal, q = _walker_descend(tree, rid, board)
            assert q == (0.0 if draw else None)
            if not draw:
                _walker_integrate(tree, (path, legal))
        assert tree.get_solved_status(tree.find_child(rid, action)) == (2 if draw else 0)


@pytest.mark.parametrize("rule", RULES)
def test_forced_reply_repeats_a_position_from_before_the_root(rule: str) -> None:
    board = chess.Board(_SHUTTLE_FEN)
    for uci in ("h1g1", "a8b8"):
        board.push_uci(uci)
    tree = MCTSTree()
    tree.set_repetition_rule(repetition_rule_code(rule))
    root = tree.add_root(1, 0.0, _cb(board))
    tree.expand(root, np.array([_idx(board, "g1h1")], np.int32), np.ones(1))
    path, legal, q = _walker_descend(tree, root, board)
    assert len(path) == 3  # forced ...Ka8 returns to the initial position
    assert q == (0.0 if rule == REPETITION_DRAW_ANY_TWOFOLD else None)
    if q is None:
        _walker_integrate(tree, (path, legal))


def test_the_tree_rule_is_validated_and_survives_reset() -> None:
    tree = MCTSTree()
    assert tree.get_repetition_rule() == 0
    tree.set_repetition_rule(1)
    tree.reset()
    assert tree.get_repetition_rule() == 1
    with pytest.raises(ValueError, match="repetition rule"):
        tree.set_repetition_rule(2)
    with pytest.raises(ValueError, match="root offset"):
        tree.set_repetition_rule(0, 2)
    assert tree.get_repetition_rule() == 1


def test_a_caller_tree_is_reset_to_the_config_rule_on_every_search() -> None:
    """The rule is tree-object state: a default-config search on a tree last
    searched under the in-tree rule must run the default rule."""
    tree = MCTSTree()
    tree.set_repetition_rule(1)
    board = _repro_board()
    probs = _c_search(board, _cfg(REPETITION_DRAW_ANY_TWOFOLD), tree=tree)[0]
    assert tree.get_repetition_rule() == 0
    assert probs[0][_idx(board, "g8f6")] > 0.9


def test_an_unknown_rule_is_refused() -> None:
    with pytest.raises(ValueError, match="repetition_draw"):
        repetition_rule_code("lc0")
    with pytest.raises(ValueError, match="repetition_draw"):
        validate_gumbel_config(dataclasses.replace(GumbelConfig(), repetition_draw="lc0"), where="t")
    with pytest.raises(ValueError, match="repetition_draw"):
        _c_search(_repro_board(), _cfg("lc0"))


# --- every config surface ---------------------------------------------------------


def _nf6_share(cfg: GumbelConfig) -> float:
    board = _repro_board()
    return float(_c_search(board, cfg)[0][0][_idx(board, "g8f6")])


def test_selfplay_search_config_reaches_the_search() -> None:
    from chess_anti_engine.selfplay.config import GameConfig, SearchConfig
    from chess_anti_engine.selfplay.network_turn import build_selfplay_gumbel_config

    shares = {}
    for rule in RULES:
        cfg = build_selfplay_gumbel_config(
            search=SearchConfig(gumbel_repetition_draw=rule), game=GameConfig(), simulations=64,
        )
        assert cfg.repetition_draw == rule
        shares[rule] = _nf6_share(dataclasses.replace(cfg, add_noise=False, topk=16))
    assert shares[REPETITION_DRAW_ANY_TWOFOLD] > 0.9 > 0.5 > shares[REPETITION_DRAW_IN_TREE_TWOFOLD]


def test_simple_rl_collect_flag_reaches_the_search_config(tmp_path: Any) -> None:
    import scripts.simple_rl_loop as loop
    from chess_anti_engine.simple_rl.collect import CollectSettings, build_configs, validate_settings

    arch = {"input_history_encoding": "lc0_root_legacy_meta", "input_extra_features": "v2_threats"}
    seen = {}
    for rule in RULES:
        argv = ["collect", "--run-dir", str(tmp_path), "--openings-dir", str(tmp_path), "--generation", "1"]
        if rule != REPETITION_DRAW_ANY_TWOFOLD:
            argv += ["--repetition-draw", rule]
        settings = loop.collect_settings(loop.parser().parse_args(argv))
        validate_settings(settings)
        seen[rule] = build_configs(settings, arch, tmp_path / "starts.txt")["search"].gumbel_repetition_draw
    assert seen == {r: r for r in RULES}
    with pytest.raises(ValueError, match="repetition_draw"):
        validate_settings(dataclasses.replace(CollectSettings(games=1), repetition_draw="lc0"))


def test_arena_override_reaches_the_played_move() -> None:
    from chess_anti_engine.selfplay.match import pick_moves_for_boards
    from scripts.arena_standard import apply_search_overrides, resolve_search_shape

    base = resolve_search_shape("play")
    side = apply_search_overrides(base, spec="repetition_draw=in_tree_twofold")
    assert side.realized_gumbel()["repetition_draw"] == REPETITION_DRAW_IN_TREE_TWOFOLD
    assert "repetition_draw" not in base.gumbel
    with pytest.raises(SystemExit, match="repetition_draw"):
        apply_search_overrides(base, spec="repetition_draw=lc0")
    board = _repro_board()
    played = {}
    for rule in RULES:
        played[rule] = pick_moves_for_boards(
            None, [board], device="cpu", rng=np.random.default_rng(0), mcts_type="gumbel",  # pyright: ignore[reportArgumentType]
            mcts_simulations=64, temperature=0.0, gumbel_add_noise=False,
            gumbel_overrides={"repetition_draw": rule, "topk": 16}, gumbel_vloss_weight=1,
            evaluator=MaterialEval(),
        )[0]
    assert played[REPETITION_DRAW_ANY_TWOFOLD] == _idx(board, "g8f6")
    assert played[REPETITION_DRAW_IN_TREE_TWOFOLD] != _idx(board, "g8f6")


def test_uci_option_reaches_the_live_search() -> None:
    from chess_anti_engine.uci.protocol import parse_command
    from tests.test_uci_search_options import _make_engine, _setoption

    solved = {}
    for rule in RULES:
        engine = _make_engine()
        try:
            _setoption(engine, f"setoption name RepetitionDraw value {rule}")
            assert engine._worker.realized_search_values()["repetition_draw"] == rule
            engine.dispatch(parse_command(f"position fen {_REPRO_FEN} moves {' '.join(_REPRO_MOVES)}"))
            engine.dispatch(parse_command("go nodes 256"))
            engine._wait_for_search()
            worker = engine._worker
            assert worker._tree is not None
            assert worker._root_id is not None
            child = worker._tree.find_child(worker._root_id, _idx(_repro_board(), "g8f6"))
            solved[rule] = worker._tree.get_solved_status(child) if child >= 0 else None
            # The kept tree holds the marks of its own rule: another rule starts without it, the same one keeps it.
            _setoption(engine, f"setoption name RepetitionDraw value {rule}")
            assert worker._tree is not None
            _setoption(engine, f"setoption name RepetitionDraw value {RULES[1 - RULES.index(rule)]}")
            assert worker._tree is None
        finally:
            engine._worker.close()
    assert solved[REPETITION_DRAW_ANY_TWOFOLD] == 2
    assert solved[REPETITION_DRAW_IN_TREE_TWOFOLD] != 2


def test_the_engine_as_it_starts_searches_a_position_that_the_game_had_once(capsys: pytest.CaptureFixture[str]) -> None:
    """The default of #1581, on the path the program takes (`_build_engine`, no
    rule given): the move back into an earlier position of the game is searched,
    not taken for a proven draw, and the losing side knows that it is losing.
    `any_twofold`, the default until 2026-12-24, is the control."""
    from chess_anti_engine.uci.__main__ import _build_engine
    from chess_anti_engine.uci.engine import EngineOptions
    from chess_anti_engine.uci.protocol import parse_command

    seen = {}
    choices: tuple[dict[str, Any], ...] = ({}, {"repetition_draw": REPETITION_DRAW_ANY_TWOFOLD})
    for given in choices:
        engine = _build_engine(
            evaluator=MaterialEval(), primary_device="cpu", chunk_sims=256, topk=32, vloss_weight=3,
            pucv_vloss_mode=0, max_batch=64, vl_gather=0, eval_cache_entries=0, use_multi_gpu_pucv=False,
            input_extra_features="v2_threats", options=EngineOptions(), **given,
        )
        try:
            capsys.readouterr()
            engine.dispatch(parse_command(f"position fen {_REPRO_FEN} moves {' '.join(_REPRO_MOVES)}"))
            engine.dispatch(parse_command("go nodes 256"))
            engine._wait_for_search()
            tree, root = engine._worker._tree, engine._worker._root_id
            assert tree is not None
            assert root is not None
            child = tree.find_child(root, _idx(_repro_board(), "g8f6"))
            said = capsys.readouterr().out
            seen[bool(given)] = (engine._options.repetition_draw, tree.get_repetition_rule(), tree.get_solved_status(child),
                                 "bestmove g8f6" in said, " score cp 0 " in said)
        finally:
            engine.close()
            engine._worker.close()
    assert seen[True] == (REPETITION_DRAW_ANY_TWOFOLD, 0, 2, True, True)
    assert seen[False][:2] == (REPETITION_DRAW_IN_TREE_TWOFOLD, 1)
    assert seen[False][2] != 2
    assert seen[False][4] is False


def test_only_the_engine_has_the_in_tree_rule_by_default() -> None:
    """Self-play, the collects and the shared play shape keep the rule that
    their data and matches were made with; a run changes it in its own settings."""
    from chess_anti_engine.mcts.gumbel import PLAY_SEARCH_DEFAULTS
    from chess_anti_engine.selfplay.config import SearchConfig
    from chess_anti_engine.simple_rl.collect import CollectSettings

    assert GumbelConfig().repetition_draw == REPETITION_DRAW_ANY_TWOFOLD
    assert SearchConfig().gumbel_repetition_draw == REPETITION_DRAW_ANY_TWOFOLD
    fields = {f.name: f.default for f in dataclasses.fields(CollectSettings)}
    assert fields["repetition_draw"] == REPETITION_DRAW_ANY_TWOFOLD
    assert "repetition_draw" not in PLAY_SEARCH_DEFAULTS


def _puct_engine(path: str, rule: str | None = None) -> Any:
    """Real UCI search paths, with CPU evaluation on both pool workers."""
    from chess_anti_engine.encoding.encode import input_plane_count
    from chess_anti_engine.uci.__main__ import _build_engine
    from chess_anti_engine.uci.engine import EngineOptions
    from tests.test_uci_search_options import _DetAsyncEval, _setoption

    class AsyncMaterialEval(_DetAsyncEval):
        def __init__(self) -> None:
            super().__init__(input_plane_count("v2_threats"))

        def evaluate_encoded(self, x: Any, relations: Any = None) -> tuple[np.ndarray, np.ndarray]:
            return MaterialEval().evaluate_encoded(x, relations)

    multi: dict[str, Any] = {} if path == "pucv" else {
        "devices": ("cpu", "cpu"),
        "rebuild_multi_gpu_pucv_factories": lambda *_a, **_kw: [AsyncMaterialEval, AsyncMaterialEval],
    }
    engine = _build_engine(
        evaluator=AsyncMaterialEval(), primary_device="cpu", chunk_sims=256, topk=32, vloss_weight=3,
        repetition_draw=rule, pucv_vloss_mode=0, max_batch=64, vl_gather=8, eval_cache_entries=0,
        use_multi_gpu_pucv=path == "pucv_pool", use_root_parallel_gumbel=path == "rpg",
        input_extra_features="v2_threats", options=EngineOptions(
            use_multi_gpu_pucv=path == "pucv_pool", search_parallel="gumbel" if path == "rpg" else "pucv",
        ), **multi,
    )
    if path == "pucv":
        _setoption(engine, "setoption name VLGather value 32")
        _setoption(engine, "setoption name UseVL value true")
    return engine


def _puct_go(engine: Any, path: str, fen: str, moves: tuple[str, ...], nodes: int) -> tuple[MCTSTree, int]:
    from chess_anti_engine.uci.protocol import parse_command

    engine.dispatch(parse_command(f"position fen {fen}" + (" moves " + " ".join(moves) if moves else "")))
    engine.dispatch(parse_command(f"go nodes {nodes}"))
    thread = engine._search_thread
    assert thread is not None
    thread.join(30)
    assert not thread.is_alive()
    worker = engine._worker
    assert worker.realized_search_path() == path
    assert worker.last_stop_reason == "max_nodes"
    assert worker._tree is not None
    assert worker._root_id is not None
    return worker._tree, worker._root_id


@pytest.mark.parametrize("path", ["pucv", "pucv_pool", "rpg"])
@pytest.mark.parametrize("startup", [None, REPETITION_DRAW_ANY_TWOFOLD])
def test_puct_searches_the_pre_root_repeat_at_startup_and_after_setoption(
    path: str, startup: str | None, capsys: pytest.CaptureFixture[str],
) -> None:
    from chess_anti_engine.uci.protocol import parse_command
    from tests.test_uci_search_options import _setoption

    engine = _puct_engine(path, startup)
    try:
        first = startup or REPETITION_DRAW_IN_TREE_TWOFOLD
        for rule in (first, RULES[1 - RULES.index(first)]):
            if rule != first:
                _setoption(engine, f"setoption name RepetitionDraw value {rule}")
                assert engine._worker._tree is None
            engine.dispatch(parse_command("searchconfig"))
            tree, root = _puct_go(engine, path, _REPRO_FEN, _REPRO_MOVES, 256)
            said = capsys.readouterr().out
            assert f"searchconfig RepetitionDraw = {rule} [LIVE]" in said
            assert "reaches only part" not in said
            assert "RepetitionDraw is " not in said
            assert tree.get_repetition_rule() == repetition_rule_code(rule)
            child = tree.find_child(root, _idx(_repro_board(), "g8f6"))
            assert child >= 0
            if rule == REPETITION_DRAW_ANY_TWOFOLD:
                assert tree.get_solved_status(child) == 2
                assert not tree.is_expanded(child)
                assert " score cp 0 " in said
            else:
                assert tree.is_expanded(child)
                assert tree.get_solved_status(child) != 2
                assert tree.node_q(root) < -0.8
                assert " score cp -" in said
    finally:
        engine.close()
        engine._worker.close()


@pytest.mark.parametrize("path", ["pucv", "pucv_pool", "rpg"])
def test_puct_cycle_becomes_pre_root_after_two_moves(path: str) -> None:
    """...Ke8 returns to the original search root. In RPG this is one ply
    BEFORE the candidate's board. After the first two moves are played the
    same leaf must become searchable, even in a retained subtree."""
    engine = _puct_engine(path)
    try:
        first, root = _puct_go(engine, path, _BLOCKED_FEN, (), 4096)
        moves = ("e1e2", "e8f8")
        board = chess.Board(_BLOCKED_FEN)
        for move in moves:
            root = first.find_child(root, _idx(board, move))
            board.push_uci(move)
        assert root >= 0
        # A cycle back to the candidate would also become stale. Check
        # this exact return to the game root to catch an off-by-one in RPG.
        back = ("e2e1", "f8e8")
        original, line = root, board.copy()
        for move in back:
            original = first.find_child(original, _idx(line, move))
            assert original >= 0
            line.push_uci(move)
        assert original in _stale_twofold_marks(first, root, board)
        tree, now = _puct_go(engine, path, _BLOCKED_FEN, moves, 2048)
        if path == "rpg":
            assert tree is not first  # new candidate arenas every move
        else:
            assert tree is first
            assert now == root
            assert tree.repetition_walks() == 1
        assert not _stale_twofold_marks(tree, now, board)
        for move in back:
            now = tree.find_child(now, _idx(board, move))
            assert now >= 0
            assert tree.is_expanded(now)
            board.push_uci(move)
    finally:
        engine.close()
        engine._worker.close()


def test_the_first_handshake_names_the_rule_that_the_search_will_run() -> None:
    """The handshake is answered before the engine is built, from the arguments."""
    from chess_anti_engine.uci.__main__ import _build_parser, _engine_search_kwargs, _startup_engine_options

    for given in (None, *RULES):
        for mode, pool in (("pucv", False), ("pucv", True), ("gumbel", False), ("gumbel", True)):
            args = _build_parser().parse_args(["--checkpoint", "x", *(("--repetition-draw", given) if given else ())])
            options = _startup_engine_options(args, search_parallel=mode, restore_multi_gpu_pucv=pool)
            assert options.repetition_draw == _engine_search_kwargs(args)["repetition_draw"] == (
                given or REPETITION_DRAW_IN_TREE_TWOFOLD), (given, mode, pool)


def test_sibling_exclusion_follows_the_collect_rule() -> None:
    from chess_anti_engine.simple_rl import sibling as sib

    root = _repro_board()
    child = root.copy()
    child.push_uci("g8f6")
    assert sib.search_terminal(child) == "repetition"
    assert sib.search_terminal(child, repetition_draw=REPETITION_DRAW_ANY_TWOFOLD) == "repetition"
    assert sib.search_terminal(child, repetition_draw=REPETITION_DRAW_IN_TREE_TWOFOLD) is None
    three = _repro_board(("g8f6", "h1g1", "f6h5", "g1h1", "h5f6", "h1g1", "f6h5", "g1h1"))
    three.push_uci("h5f6")
    assert sib.search_terminal(three, repetition_draw=REPETITION_DRAW_IN_TREE_TWOFOLD) == "game_over"
    with pytest.raises(ValueError, match="repetition_draw"):
        sib.search_terminal(child, repetition_draw="lc0")


@pytest.mark.parametrize("rule", RULES)
def test_a_searchmoves_go_after_a_puct_go_counts_the_rebuilt_trees_visits(
    rule: str, capsys: pytest.CaptureFixture[str],
) -> None:
    """Switching to restricted Gumbel must keep counting visits even if
    narrowing the root rebuilds it. A stale count once stopped at nodes 0."""
    from tests.test_uci_search_options import _make_pucv_engine, _setoption
    from chess_anti_engine.uci.protocol import parse_command

    engine = _make_pucv_engine()
    worker = engine._worker
    try:
        assert worker.realized_search_path() == "pucv"
        _setoption(engine, f"setoption name RepetitionDraw value {rule}")
        engine.dispatch(parse_command("position startpos"))
        for go in ("go nodes 2000", "go nodes 2000 searchmoves e2e4 d2d4"):
            capsys.readouterr()
            engine.dispatch(parse_command(go))
            thread = engine._search_thread
            assert thread is not None
            thread.join(120)
            assert not thread.is_alive(), go
            out = capsys.readouterr().out
            assert worker.last_stop_reason == "max_nodes", (go, worker.last_stop_reason)
            assert " nodes 0 " not in out, go
        # Both searches use the requested rule.
        assert worker._tree is not None
        assert int(worker._tree.get_repetition_rule()) == repetition_rule_code(rule)
    finally:
        worker.close()
