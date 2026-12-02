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
    run_gumbel_root_many,
    search_terminal_value,
    validate_gumbel_config,
)
from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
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
def test_c_and_python_reference_agree_on_a_pre_root_twofold(rule: str) -> None:
    """The repro of #1581, through both search paths, under both rules.

    any_twofold: the losing side's 3...Nf6 repeats a pre-root position, scores
    an exact draw and takes the whole target. in_tree_twofold: the earlier
    occurrence is before the root, so Nf6 is searched like any other move and
    loses its pull. C and the Python reference must agree in both.
    """
    board = _repro_board()
    rep = _idx(board, "g8f6")
    c_probs, _c_act, c_vals = _c_search(board, _cfg(rule))[:3]
    py_probs, _py_act, py_vals, _ = run_gumbel_root_many(
        None, [board], device="cpu", rng=np.random.default_rng(0), cfg=_cfg(rule), evaluator=MaterialEval(),
    )
    np.testing.assert_allclose(c_probs[0], py_probs[0], atol=1e-5)
    assert c_vals[0] == pytest.approx(py_vals[0], abs=1e-6)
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
    py_probs = run_gumbel_root_many(
        None, [board], device="cpu", rng=np.random.default_rng(0), cfg=_cfg(rule), evaluator=MaterialEval(),
    )[0]
    assert c_probs[0][rep] > 0.9
    assert py_probs[0][rep] > 0.9
    assert c_vals[0] == pytest.approx(0.0, abs=1e-9)


def test_python_terminal_helpers_follow_the_rule() -> None:
    board = _repro_board()
    child = board.copy()
    child.push_uci("g8f6")
    root_len = len(board.move_stack)
    assert search_terminal_value(child, rule=REPETITION_DRAW_ANY_TWOFOLD, root_stack_len=root_len) == 0.0
    assert search_terminal_value(child, rule=REPETITION_DRAW_IN_TREE_TWOFOLD, root_stack_len=root_len) is None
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
    Refusing every donor under the in-tree rule survives. An exact-context donor
    inside one root's subtree needs a deep transposition (eight equal plies of
    history past an irreversible move), which no search this size reaches.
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


# --- the tree object and the config ---------------------------------------------


def test_the_tree_rule_is_validated_and_survives_reset() -> None:
    tree = MCTSTree()
    assert tree.get_repetition_rule() == 0
    tree.set_repetition_rule(1)
    tree.reset()
    assert tree.get_repetition_rule() == 1
    with pytest.raises(ValueError, match="repetition rule"):
        tree.set_repetition_rule(2)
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
        finally:
            engine._worker.close()
    assert solved[REPETITION_DRAW_ANY_TWOFOLD] == 2
    assert solved[REPETITION_DRAW_IN_TREE_TWOFOLD] != 2


def test_a_startup_rule_on_a_non_gumbel_uci_path_is_announced(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """`--repetition-draw in_tree_twofold` with `--walkers 2` must say NO EFFECT at
    startup (the setoption path already does); the default, or a Gumbel path,
    says nothing."""
    from tests.test_uci_search_options import _make_engine

    engine = _make_engine()
    try:
        engine.announce_inert_startup_options(("repetition_draw",))
        assert "RepetitionDraw" not in capsys.readouterr().out   # default value
        engine._options.set_search_value("repetition_draw", REPETITION_DRAW_IN_TREE_TWOFOLD)
        engine.announce_inert_startup_options(("repetition_draw",))
        assert "RepetitionDraw" not in capsys.readouterr().out   # gumbel path: live
        monkeypatch.setattr(engine._worker, "realized_search_path", lambda: "walker")
        engine.announce_inert_startup_options(("repetition_draw",))
        out = capsys.readouterr().out
        assert "RepetitionDraw is in_tree_twofold at startup" in out
        assert "NO EFFECT" in out
        assert "walker" in out
    finally:
        engine._worker.close()


@pytest.mark.parametrize("walkers", [1, 2])
def test_build_engine_announces_the_startup_rule_only_where_it_is_inert(
    walkers: int, capsys: pytest.CaptureFixture[str],
) -> None:
    """The wiring: the real `_build_engine` (what `--repetition-draw` reaches)
    makes the announcement after the search path is installed."""
    from chess_anti_engine.encoding.encode import input_plane_count
    from chess_anti_engine.uci.__main__ import _build_engine
    from chess_anti_engine.uci.engine import EngineOptions
    from tests.test_uci_search_options import _DetEval

    engine = _build_engine(
        evaluator=_DetEval(input_plane_count("v2_threats")), primary_device="cpu", chunk_sims=64, topk=16, vloss_weight=1,
        repetition_draw=REPETITION_DRAW_IN_TREE_TWOFOLD, n_walkers=walkers, walker_gather=1,
        pucv_vloss_mode=0, max_batch=64, vl_gather=64, eval_cache_entries=0, use_multi_gpu_pucv=False,
        input_extra_features="v2_threats", options=EngineOptions(),
    )
    try:
        out = capsys.readouterr().out
        assert ("RepetitionDraw is in_tree_twofold at startup" in out) == (walkers > 1)
    finally:
        engine._worker.close()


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
