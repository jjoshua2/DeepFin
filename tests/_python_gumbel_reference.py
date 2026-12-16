"""TEST-ONLY: the pure-Python Gumbel root search, kept as a parity oracle.

This is the reference search that used to live in the package as
``chess_anti_engine.mcts.gumbel.run_gumbel_root_many`` (with its tree
primitives in ``mcts/puct.py``). Production never ran it: selfplay, the arena,
puzzle eval and the UCI engine search with the compiled
``mcts.gumbel_c.run_gumbel_root_many_c``, and a missing compiled runner is
refused rather than replaced by this. It stays here, outside the package, only
so the C-vs-Python parity tests keep an independent implementation of the
same search to compare against.

The volatility-aware arm (``volatility_q_scale`` / ``volatility_fpu``) was the
one reason the package kept this search; it was removed with the Python route
on 2026-12-16 and is not reproduced here. The full route, volatility arm
included, is readable at commit ``1eb529ca7b66b33b9836263439d34e90c144082b``
(see ``docs/archive/python_reference_route.md``).

Shared pieces still live in the package and are imported, not copied:
``GumbelConfig``, ``_completed_q_transform``, ``_select_top_m_with_gumbel``,
the halving arithmetic, ``target_log_prior`` and ``gumbel_policy_diagnostics``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal, overload

import chess
import numpy as np
import torch

from chess_anti_engine.encoding import encode_positions_batch
from chess_anti_engine.encoding.features import relation_matrices
from chess_anti_engine.inference import BatchEvaluator, LocalModelEvaluator
from chess_anti_engine.mcts.gumbel import (
    REPETITION_DRAW_IN_TREE_TWOFOLD,
    GumbelConfig,
    _completed_q_transform,
    _policy_logits_to_full,
    _select_top_m_with_gumbel,
    c_only_knobs_set,
    python_only_knobs_set,
    gumbel_policy_diagnostics,
    halving_keep_count,
    halving_visits_per_action,
    is_repetition_since,
    target_log_prior,
)
from chess_anti_engine.mcts.root_tactics import (
    forced_draw_actions,
    immediate_mate_root_policy,
    immediate_terminal_draw_indices,
    one_hot_root_policy,
)
from chess_anti_engine.mcts.puct import _value_scalar_from_wdl_logits as _wdl_to_q
from chess_anti_engine.mcts.sampling import sample_action_with_temperature
from chess_anti_engine.moves import POLICY_SIZE
from chess_anti_engine.moves.encode import index_to_move_fast, legal_move_indices
from chess_anti_engine.utils.numpy_helpers import softmax_1d as _softmax

GumbelManyResult = tuple[list[np.ndarray], list[int], list[float], list[np.ndarray]]
GumbelManyDiagnosticsResult = tuple[
    list[np.ndarray], list[int], list[float], list[np.ndarray], list[dict[str, float] | None]
]


# ── tree primitives (formerly mcts/puct.py) ───────────────────────────────


class Node:
    __slots__ = ("N", "W", "_action_idx", "_board", "_move", "children", "expanded", "parent", "prior", "to_play")

    _board: chess.Board | None
    _move: chess.Move | None
    _action_idx: int | None
    parent: Node | None
    prior: float
    N: int
    W: float
    children: dict[int, Node]
    expanded: bool
    to_play: chess.Color

    def __init__(
        self,
        board: chess.Board | None,
        *,
        parent: Node | None,
        prior: float,
        move: chess.Move | None = None,
        action_idx: int | None = None,
    ):
        self._board = board
        self._move = move
        self._action_idx = action_idx
        self.parent = parent
        self.prior = float(prior)
        self.N = 0
        self.W = 0.0
        self.children = {}
        self.expanded = False
        if board is not None:
            self.to_play = board.turn
        elif parent is not None:
            self.to_play = not parent.to_play
        else:
            self.to_play = chess.WHITE

    @property
    def board(self) -> chess.Board:
        if self._board is None:
            assert self.parent is not None
            if self._move is None:
                assert self._action_idx is not None
                self._move = index_to_move_fast(self._action_idx, self.parent.board)
  # Preserve full history so search-time encodings keep LC0 history
  # and repetition planes consistent with python-chess semantics.
            self._board = self.parent.board.copy(stack=True)
            self._board.push(self._move)
        return self._board

    @property
    def Q(self) -> float:
        return self.W / self.N if self.N > 0 else 0.0


def _expand_sparse(node: Node, legal_indices: np.ndarray, priors: np.ndarray) -> None:
    """Expand using pre-computed legal indices and their priors (avoids 4672-bool mask)."""
    node.expanded = True
    for i in range(len(legal_indices)):
        a = int(legal_indices[i])
        node.children[a] = Node(None, parent=node, prior=float(priors[i]), action_idx=a)


def _backprop(path: list[Node], value: float) -> None:
  # value is from perspective of the leaf's side-to-move.
    v = float(value)
    for n in reversed(path):
        n.N += 1
        n.W += v
        v = -v  # switch perspective each ply


def _terminal_value(board: chess.Board) -> float:
    res = board.result(claim_draw=True)
    if res == "1/2-1/2":
        return 0.0
    if res == "1-0":
        return 1.0 if board.turn == chess.WHITE else -1.0
    return 1.0 if board.turn == chess.BLACK else -1.0


def search_terminal_value(
    board: chess.Board, *, rule: str, root_stack_len: int,
) -> float | None:
    """The Python reference search's terminal test for a NON-root node: the
    value from the side to move, or None when the search continues.

    Mirrors ``cboard_search_terminal_rule``: game over, else a twofold under
    ``rule``. A genuine threefold is a draw under both rules (python-chess's
    ``is_game_over()`` does not count it, so the in-tree branch adds it).
    """
    if board.is_game_over():
        return _terminal_value(board)
    if rule == REPETITION_DRAW_IN_TREE_TWOFOLD:
        if board.is_repetition(3) or is_repetition_since(board, root_stack_len):
            return 0.0
        return None
    if board.is_repetition(2):
        return 0.0
    return None


def assert_python_path_can_run(cfg: GumbelConfig, *, where: str) -> None:
    """Refuse a config this reference search does not implement.

    C-only knobs (``C_ONLY_GUMBEL_KNOBS``, ``root_full_width``) and the removed
    volatility knobs (``PY_ONLY_GUMBEL_KNOBS``) would otherwise be dropped
    silently, and a parity test would compare two different searches.
    """
    removed = python_only_knobs_set(cfg)
    if removed:
        raise ValueError(
            f"{where}: {', '.join(removed)} (volatility-aware search) is not "
            "implemented by the test reference search; it was removed with the "
            "Python route (docs/archive/python_reference_route.md)."
        )
  # `root_full_width` is C-runner only too, but deliberately NOT in
  # C_ONLY_GUMBEL_KNOBS: that set also makes `validate_gumbel_config` refuse
  # the knob at every eval boundary, and the arena's `--search-shape training`
  # must be able to carry it. The Python reference search has no round 0, so
  # it refuses here instead of running a narrower search than the record names.
    if bool(cfg.root_full_width):
        raise ValueError(
            f"{where}: root_full_width is read by run_gumbel_root_many_c only; the "
            "Python reference search has no full-width round 0 and would run the "
            "plain topk search. Route to the C path or turn it off."
        )
    offenders = c_only_knobs_set(cfg)
    if not offenders:
        return
    raise ValueError(
        f"{where}: {', '.join(offenders)} are C-path only; call "
        "run_gumbel_root_many_c (mcts/gumbel_c.py) instead. This path has no "
        "code for them -- its descent is unconditionally Gumbel -- so it would "
        "drop them silently and return a search that looks like a clean null. "
        "Restore the default, or route to the C path "
        "(see C_ONLY_GUMBEL_KNOBS)."
    )

def _masked_priors(pol_logits: np.ndarray, board: chess.Board) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (full_priors, mask, legal_indices)."""
    legal_idx = legal_move_indices(board)
    if legal_idx.size == 0:
        return (np.zeros(POLICY_SIZE, dtype=np.float64),
                np.zeros(POLICY_SIZE, dtype=np.bool_),
                legal_idx)
  # Compute softmax only over legal moves
    legal_logits = pol_logits[legal_idx].astype(np.float64)
    legal_logits -= legal_logits.max()
    e = np.exp(legal_logits)
    s = float(e.sum())
    legal_priors = (e / s) if s > 0 else np.full_like(e, 1.0 / e.size)
  # Scatter into full-size arrays
    pri = np.zeros(POLICY_SIZE, dtype=np.float64)
    pri[legal_idx] = legal_priors
    mask = np.zeros(POLICY_SIZE, dtype=np.bool_)
    mask[legal_idx] = True
    return pri, mask, legal_idx


def _completed_q(*, root_q: float, root: Node, action: int) -> float:
    child = root.children.get(int(action))
    if child is None or child.N <= 0:
        return float(root_q)
    return float(-child.Q)


def _improved_policy_probs(
    *,
    node: Node,
    cfg: GumbelConfig,
) -> tuple[list[int], np.ndarray]:
    children = node.children
    actions = list(children.keys())
    if not actions:
        return [], np.zeros((0,), dtype=np.float64)

    n_act = len(actions)
    logits = np.empty(n_act, dtype=np.float64)
    visits = np.empty(n_act, dtype=np.float64)
    qvalues = np.empty(n_act, dtype=np.float64)
    priors = np.empty(n_act, dtype=np.float64)
    v_pi = node.Q

    for i, a in enumerate(actions):
        ch = children[a]
        n = ch.N
        priors[i] = max(ch.prior, 1e-12)
        logits[i] = math.log(priors[i])
        visits[i] = float(n)
        qvalues[i] = (-ch.W / n) if n > 0 else v_pi

    q_logits = _completed_q_transform(
        actions=actions,
        priors=priors,
        visits=visits,
        qvalues=qvalues,
        raw_value=float(v_pi),
        cfg=cfg,
    )
    probs = _softmax(logits + q_logits)
    return actions, probs


def _select_full_gumbel_child(node: Node, *, cfg: GumbelConfig) -> tuple[int, Node]:
    children = node.children
    actions, probs = _improved_policy_probs(node=node, cfg=cfg)
    if not actions:
        raise ValueError("Cannot select from an unexpanded node with no children")

    total_visits = 0
    for a in actions:
        total_visits += children[a].N
    inv_total = 1.0 / float(1 + total_visits)

    best_idx = 0
    best_score = -1e30
    for i, a in enumerate(actions):
        score = float(probs[i]) - float(children[a].N) * inv_total
        if score > best_score:
            best_score = score
            best_idx = i
    a = int(actions[best_idx])
    return a, children[a]


def _init_root_from_logits(
    board: chess.Board,
    *,
    pol_logits: np.ndarray,
    root_q: float,
) -> tuple[Node, np.ndarray, np.ndarray]:
    root = Node(board.copy(stack=True), parent=None, prior=1.0)
    if root.board.is_game_over():
        root.N = 1
        root.W = _terminal_value(root.board)
        zeros = np.zeros((POLICY_SIZE,), dtype=np.float64)
        return root, zeros, zeros.astype(np.bool_)
    pri, mask, legal_idx = _masked_priors(pol_logits, root.board)
    if legal_idx.size > 0:
        _expand_sparse(root, legal_idx, pri[legal_idx])
    root.N = 1
    root.W = float(root_q)
    return root, pri, mask


def _collect_forced_leaf(
    *,
    root: Node,
    forced_action: int,
    cfg: GumbelConfig,
) -> tuple[Node | None, list[Node], float | None]:
    child = root.children.get(int(forced_action))
    if child is None:
        return None, [root], float(root.Q)

    node = child
    path = [root, child]
    while node.expanded and node.children:
  # Unconditionally the Gumbel descent: `cfg.full_tree` defaults True and
  # nothing in the tree ever sets it false, so the PUCT arm that used to
  # live here was dead code advertising c_puct/fpu_reduction as live
  # Gumbel knobs (play-path audit 2026-08-03, F12). The PUCT descent is
  # reached through mcts/puct*.py and uci/, not from here.
  #
  # ⚑ "Unconditionally" is why `full_tree` is in `C_ONLY_GUMBEL_KNOBS`: the C
  # path DOES branch on it (`sel->full_tree`), so a config carrying
  # `full_tree=False` gets two different searches depending on which path a
  # dispatcher picked, silently. `assert_python_path_can_run` at the top of
  # `run_gumbel_root_many` refuses it here rather than ignoring it; deleting
  # that call and re-reading this comment is the mutant.
        _, node = _select_full_gumbel_child(node, cfg=cfg)
        path.append(node)
  # Expanded nodes with children are never terminal — skip is_game_over()
  # here. Terminal detection happens after the loop exits.

    tv = search_terminal_value(
        node.board, rule=str(cfg.repetition_draw),
        root_stack_len=len(root.board.move_stack),
    )
    if tv is not None:
        return None, path, tv
    return node, path, None


def _evaluate(
    eval_impl: BatchEvaluator,
    xs: np.ndarray,
    *,
    relations: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if relations is not None:
        return eval_impl.evaluate_encoded(xs, relations=relations)
    return eval_impl.evaluate_encoded(xs)


def _resolve_root_logits(
    boards: list[chess.Board],
    *,
    model: torch.nn.Module | None,
    evaluator: BatchEvaluator | None,
    device: str,
    cfg: GumbelConfig,
    pre_pol_logits: np.ndarray | None,
    pre_wdl_logits: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, BatchEvaluator | None]:
    """Phase 1: root pol/wdl logits + a leaf evaluator.

    Reuses caller-provided ``pre_*_logits`` (one forward pass saved per ply
    when called from selfplay). Always resolves a ``leaf_eval`` for use by
    sequential halving — even when pre-logits short-circuit phase 1.
    """
    if pre_pol_logits is not None and pre_wdl_logits is not None:
        pol = _policy_logits_to_full(pre_pol_logits, cfg=cfg)
        wdl = np.asarray(pre_wdl_logits, dtype=np.float32)
        leaf_eval = evaluator if evaluator is not None else (
            LocalModelEvaluator(model, device=device) if model is not None else None
        )
        return pol, wdl, leaf_eval

    eval_impl = evaluator
    if eval_impl is None:
        if model is None:
            raise ValueError("run_gumbel_root_many requires model or evaluator")
        eval_impl = LocalModelEvaluator(model, device=device)
    xs = encode_positions_batch(
        boards,
        add_features=True,
        input_history_encoding=cfg.input_history_encoding,
        input_extra_features=cfg.input_extra_features,
    )
    rel = (
        np.stack([relation_matrices(b) for b in boards], axis=0)
        if cfg.compute_relations else None
    )
    pol, wdl = _evaluate(eval_impl, xs, relations=rel)
    pol = _policy_logits_to_full(pol, cfg=cfg)
    return pol, wdl, eval_impl


def _evaluate_and_backprop_leaves(
    leaf_nodes: list[Node],
    leaf_paths: list[list[Node]],
    leaf_eval: BatchEvaluator | None,
    cfg: GumbelConfig,
) -> None:
    """Batched leaf NN eval + expand + backprop. No-op when ``leaf_nodes`` is empty."""
    if not leaf_nodes:
        return
    if leaf_eval is None:
        raise ValueError("run_gumbel_root_many requires model or evaluator")
    leaf_xs = encode_positions_batch(
        [node.board for node in leaf_nodes],
        add_features=True,
        input_history_encoding=cfg.input_history_encoding,
        input_extra_features=cfg.input_extra_features,
    )
    leaf_rel = (
        np.stack([relation_matrices(node.board) for node in leaf_nodes], axis=0)
        if cfg.compute_relations else None
    )
    pol_logits_leaf, wdl_logits_leaf = _evaluate(leaf_eval, leaf_xs, relations=leaf_rel)
    pol_logits_leaf = _policy_logits_to_full(pol_logits_leaf, cfg=cfg)
    for node, path, pol_logits, wdl_logits in zip(
        leaf_nodes, leaf_paths, pol_logits_leaf, wdl_logits_leaf, strict=True,
    ):
        pri, _, legal_idx = _masked_priors(pol_logits, node.board)
        if legal_idx.size > 0:
            _expand_sparse(node, legal_idx, pri[legal_idx])
        _backprop(path, _wdl_to_q(wdl_logits.reshape(-1)))


@dataclass
class _BoardSearchState:
    """Per-board state for sequential halving. ``finished`` short-circuits halving."""
    root: Node
    priors: np.ndarray
    search_legal: np.ndarray
    candidates: list[int] | None
    remaining: list[int] | None
    gumbels: dict[int, float] | None
    finished_probs: np.ndarray | None
    finished_action: int | None
    finished_value: float | None
    # On-board drawing moves a winning-looking root pruned (see
    # `_build_improved_policy_for_board`'s fallback; mirrors gumbel_c).
    pruned_draws: tuple[int, ...] = ()


def _init_board_search_state(
    board: chess.Board,
    *,
    pol_logits: np.ndarray,
    root_q: float,
    sim_budget: int,
    cfg: GumbelConfig,
    rng: np.random.Generator,
) -> _BoardSearchState:
    """Phase 2 per-board: init root, early-exit trivial cases, else select top-m."""
    root, pri, mask = _init_root_from_logits(board, pol_logits=pol_logits, root_q=root_q)
    legal = np.nonzero(mask)[0].astype(int)

    def _finish(probs: np.ndarray, action: int, value: float) -> _BoardSearchState:
        return _BoardSearchState(
            root=root, priors=pri, search_legal=legal, candidates=None, remaining=None, gumbels=None,
            finished_probs=probs, finished_action=action, finished_value=value,
        )

    if root.board.is_game_over():
        return _finish(np.zeros((POLICY_SIZE,), dtype=np.float32), 0, float(root.Q))

    if legal.size == 0:
        return _finish(np.zeros((POLICY_SIZE,), dtype=np.float32), 0, root_q)

    mate = immediate_mate_root_policy(board)
    if mate is not None:
        probs, action, value = mate
        return _finish(probs, action, value)

    pruned_draws: tuple[int, ...] = ()
    if root_q > 0.0 and legal.size > 1:
        terminal_draws = immediate_terminal_draw_indices(board)
        if terminal_draws:
            keep = np.array([int(a) not in terminal_draws for a in legal], dtype=np.bool_)
            # Prune only while at least two moves survive: a single survivor
            # is not a forced move (mirrors gumbel_c, which documents why).
            if np.count_nonzero(keep) > 1:
                pruned_draws = tuple(forced_draw_actions(board, legal[~keep].tolist()))
                pri[np.fromiter(terminal_draws, dtype=np.int64)] = 0.0
                legal = legal[keep]

    if legal.size == 1:
        a0 = int(legal[0])
        p = np.zeros((POLICY_SIZE,), dtype=np.float32)
        p[a0] = 1.0
        return _finish(p, a0, root_q)

    cands, gumbels = _select_top_m_with_gumbel(
        legal=legal, pri=pri, sim_budget=sim_budget,
        topk=int(cfg.topk), add_noise=cfg.add_noise,
        gumbel_scale=float(cfg.gumbel_scale), rng=rng,
    )
    return _BoardSearchState(
        root=root, priors=pri, search_legal=legal,
        candidates=cands, remaining=list(cands), gumbels=gumbels,
        finished_probs=None, finished_action=None, finished_value=None,
        pruned_draws=pruned_draws,
    )


def _collect_forced_leaves_round(
    *,
    active: list[int],
    states: list[_BoardSearchState],
    visits_per_action: dict[int, int],
    budget_remaining: list[int],
    rep: int,
    cfg: GumbelConfig,
) -> tuple[list[Node], list[list[Node]]]:
    """One sequential-halving round: walk forced lines from root, collect non-terminal leaves.

    Backprops terminal-value paths immediately; returns leaves that need NN eval.
    """
    leaf_nodes: list[Node] = []
    leaf_paths: list[list[Node]] = []
    for bi in active:
        st = states[bi]
        rem = st.remaining
        if rem is None or rep >= visits_per_action[bi]:
            continue
        for ci, action in enumerate(rem):
            # A partial final round still scores every survivor, but cannot
            # dispatch a forced line after this board's tokens are exhausted.
            if rep * len(rem) + ci >= budget_remaining[bi]:
                break
            leaf, path, terminal_value = _collect_forced_leaf(
                root=st.root, forced_action=int(action), cfg=cfg,
            )
            if terminal_value is not None:
                _backprop(path, float(terminal_value))
            elif leaf is not None:
                leaf_nodes.append(leaf)
                leaf_paths.append(path)
    return leaf_nodes, leaf_paths


def _halve_remaining_for_board(
    st: _BoardSearchState,
    *,
    root_q: float,
    cfg: GumbelConfig,
) -> None:
    """Re-rank ``st.remaining`` by completed-Q and halve it. No-op when ≤1 candidate left."""
    rem = st.remaining
    if rem is None or st.gumbels is None or len(rem) <= 1:
        return
    pri = st.priors
    gmap = st.gumbels
    root = st.root
    legal = st.search_legal
    visits = np.empty(legal.size, dtype=np.float64)
    qvalues = np.empty(legal.size, dtype=np.float64)
    for i, a in enumerate(legal):
        ch = root.children.get(int(a))
        n = 0 if ch is None else int(ch.N)
        visits[i] = float(n)
        qvalues[i] = (-ch.W / n) if (ch is not None and n > 0) else float(root_q)
    q_logits = _completed_q_transform(
        actions=legal,
        priors=pri[legal],
        visits=visits,
        qvalues=qvalues,
        raw_value=float(root_q),
        cfg=cfg,
        root=True,
    )
    q_by_action = {int(a): float(q_logits[i]) for i, a in enumerate(legal.tolist())}
    rem.sort(
        key=lambda a: (
            float(gmap.get(int(a), 0.0))
            + float(np.log(max(float(pri[int(a)]), 1e-12)))
            + q_by_action.get(int(a), 0.0)
        ),
        reverse=True,
    )
    st.remaining = rem[: halving_keep_count(len(rem), int(cfg.halving_div))]


def _build_improved_policy_for_board(
    st: _BoardSearchState,
    *,
    root_q: float,
    cfg: GumbelConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, float]:
    """Phase 4: completed-Q policy improvement at the searched root + temperature sample."""
    root = st.root
    pri = st.priors
    remaining = st.remaining
    if remaining is None or st.candidates is None:
        return np.zeros((POLICY_SIZE,), dtype=np.float32), 0, root_q

    legal = st.search_legal
    visits = np.empty(legal.size, dtype=np.float64)
    qvalues = np.empty(legal.size, dtype=np.float64)
    for i, a in enumerate(legal):
        ch = root.children.get(int(a))
        n = 0 if ch is None else int(ch.N)
        visits[i] = float(n)
        qvalues[i] = (-ch.W / n) if (ch is not None and n > 0) else float(root_q)
    log_prior = np.log(np.maximum(pri[legal], 1e-12))

  # imp_all drives the PLAYED move (the temperature sample); imp_store is what
  # is written to the shard. They are the SAME object unless one of the two
  # target-only knobs is set, so the off path computes exactly once, as before.
  # Kept parallel to the C path's copy in gumbel_c.py -- change both together.
    q_play = _completed_q_transform(
        actions=legal,
        priors=pri[legal],
        visits=visits,
        qvalues=qvalues,
        raw_value=float(root_q),
        cfg=cfg,
        root=True,
    )
    imp_all = _softmax(log_prior + q_play)
  # Two independent target-only adjustments, one to each term of the same
  # softmax: `target_max_visit_cap` shrinks sigma on the Q term,
  # `target_untempered_prior` undoes policy_temp on the prior term. Either off
  # arm reuses the play-side value rather than recomputing an identical one, so
  # turning on only one of them costs only that one.
    target_cap = int(cfg.target_max_visit_cap)
    store_rescale = bool(cfg.target_q_rescale)
    log_prior_store = target_log_prior(log_prior, cfg=cfg)
    if target_cap <= 0 and store_rescale and log_prior_store is log_prior:
        imp_store = imp_all
    else:
  # The q_play reuse is only an identity while BOTH sigma knobs are off --
  # reusing it with `target_q_rescale` False would silently ignore the flag
  # (the accepted-then-ignored shape), so the reuse condition names both.
        q_store = q_play if (target_cap <= 0 and store_rescale) else _completed_q_transform(
            actions=legal,
            priors=pri[legal],
            visits=visits,
            qvalues=qvalues,
            raw_value=float(root_q),
            cfg=cfg,
            root=True,
            max_visit_cap=target_cap,
            rescale=store_rescale,
        )
        imp_store = _softmax(log_prior_store + q_store)
    probs = np.zeros((POLICY_SIZE,), dtype=np.float32)
    probs[legal] = imp_store.astype(np.float32)

    best_a = int(remaining[0])
  # Gumbel sequential halving leaves the survivor at remaining[0]; map
  # that back to its position in the full ``legal`` array (= imp_all).
    argmax_idx = int(np.searchsorted(legal, best_a)) if legal.size > 0 else 0
    action = sample_action_with_temperature(
        rng, legal, imp_all, float(cfg.temperature), argmax_idx=argmax_idx,
    )
    value = _completed_q(root_q=root_q, root=root, action=best_a)
  # Pruned-draw fallback, kept parallel to gumbel_c.py's: every visited move
  # below 0 means the pruned on-board draw is the best move by the search's own
  # values.
    visited = visits > 0
    if st.pruned_draws and visited.any() and float(qvalues[visited].max()) < 0.0:
        return one_hot_root_policy(min(st.pruned_draws), value=0.0)
    return probs, action, value


@torch.no_grad()
@overload
def run_gumbel_root_many(
    model: torch.nn.Module | None,
    boards: list[chess.Board],
    *,
    device: str,
    rng: np.random.Generator,
    cfg: GumbelConfig,
    evaluator: BatchEvaluator | None = None,
    pre_pol_logits: np.ndarray | None = None,
    pre_wdl_logits: np.ndarray | None = None,
    per_game_simulations: list[int] | None = None,
    per_game_add_noise: list[bool] | None = None,
    per_game_gumbel_scale: list[float] | None = None,
    return_diagnostics: Literal[False] = False,
) -> GumbelManyResult: ...


@overload
def run_gumbel_root_many(
    model: torch.nn.Module | None,
    boards: list[chess.Board],
    *,
    device: str,
    rng: np.random.Generator,
    cfg: GumbelConfig,
    evaluator: BatchEvaluator | None = None,
    pre_pol_logits: np.ndarray | None = None,
    pre_wdl_logits: np.ndarray | None = None,
    per_game_simulations: list[int] | None = None,
    per_game_add_noise: list[bool] | None = None,
    per_game_gumbel_scale: list[float] | None = None,
    return_diagnostics: Literal[True],
) -> GumbelManyDiagnosticsResult: ...


def run_gumbel_root_many(
    model: torch.nn.Module | None,
    boards: list[chess.Board],
    *,
    device: str,
    rng: np.random.Generator,
    cfg: GumbelConfig,
    evaluator: BatchEvaluator | None = None,
    pre_pol_logits: np.ndarray | None = None,
    pre_wdl_logits: np.ndarray | None = None,
    per_game_simulations: list[int] | None = None,
    per_game_add_noise: list[bool] | None = None,
    per_game_gumbel_scale: list[float] | None = None,
    return_diagnostics: bool = False,
) -> GumbelManyResult | GumbelManyDiagnosticsResult:
    """Root Gumbel search with sequential halving.

    This follows the paper's root-search structure much more closely than the
    previous shallow approximation:
      1. Evaluate the root once for priors + root value.
      2. Sample top-m root actions using gumbel(log π(a)).
      3. Allocate actual subtree simulations to those candidates via
         sequential halving, forcing each simulation through a chosen root
         action and then using ordinary tree search below the root.
      4. Build the returned policy from completed-Q policy improvement on the
         searched root.

    Returns (probs_list, actions, root_values), where root_values are the best
    searched child values from the root perspective.
    """
  # BEFORE the empty-batch early return on purpose: a guard a caller can step
  # around by passing `[]` is a guard whose absence nothing would show.
    assert_python_path_can_run(cfg, where="run_gumbel_root_many")
    n_boards = len(boards)
    if n_boards == 0:
        if return_diagnostics:
            return [], [], [], [], []
        return [], [], [], []

    sim_budget = max(1, int(cfg.simulations))
    if per_game_simulations is not None:
        if len(per_game_simulations) != n_boards:
            raise ValueError(
                f"per_game_simulations length {len(per_game_simulations)} does not match "
                f"boards length {n_boards}"
            )
        budget_remaining = [max(1, int(v)) for v in per_game_simulations]
    else:
        budget_remaining = [sim_budget] * n_boards

  # ── 1. Batch root evaluation + resolve leaf evaluator for phase 3 ────────
    pol_logits_batch, wdl_logits_batch, leaf_eval = _resolve_root_logits(
        boards,
        model=model, evaluator=evaluator, device=device,
        cfg=cfg,
        pre_pol_logits=pre_pol_logits, pre_wdl_logits=pre_wdl_logits,
    )
    root_qs = [_wdl_to_q(wdl_logits_batch[i]) for i in range(n_boards)]

  # ── 2. Per-board root init + Gumbel candidate selection ──────────────────
    states: list[_BoardSearchState] = []
    for i, b in enumerate(boards):
        board_cfg = replace(
            cfg,
            add_noise=bool(per_game_add_noise[i]) if per_game_add_noise is not None else bool(cfg.add_noise),
            gumbel_scale=(
                float(per_game_gumbel_scale[i])
                if per_game_gumbel_scale is not None
                else float(cfg.gumbel_scale)
            ),
        )
        st = _init_board_search_state(
            b,
            pol_logits=pol_logits_batch[i],
            root_q=float(root_qs[i]),
            sim_budget=budget_remaining[i],
            cfg=board_cfg,
            rng=rng,
        )
        states.append(st)

  # ── 3. Sequential halving with real subtree simulations ──────────────────
    while True:
        active = [
            i for i, st in enumerate(states)
            if st.finished_probs is None
            and st.remaining is not None
            and len(st.remaining) >= 1
            and budget_remaining[i] > 0
        ]
        if not active:
            break

        visits_per_action: dict[int, int] = {}
        for bi in active:
            rem = states[bi].remaining
            assert rem is not None
            visits_per_action[bi] = halving_visits_per_action(
                len(rem), int(budget_remaining[bi]), int(cfg.halving_div),
            )

        max_reps = max(visits_per_action.values(), default=0)
        for rep in range(max_reps):
            leaf_nodes, leaf_paths = _collect_forced_leaves_round(
                active=active, states=states,
                visits_per_action=visits_per_action, budget_remaining=budget_remaining,
                rep=rep, cfg=cfg,
            )
            _evaluate_and_backprop_leaves(leaf_nodes, leaf_paths, leaf_eval, cfg)

        for bi in active:
            st = states[bi]
            rem = st.remaining
            if rem is None:
                continue
            budget_remaining[bi] = max(
                0, int(budget_remaining[bi] - visits_per_action[bi] * len(rem)),
            )
            _halve_remaining_for_board(st, root_q=float(root_qs[bi]), cfg=cfg)

  # ── 4. Build improved policies + legal masks ─────────────────────────────
    probs_out: list[np.ndarray] = []
    actions_out: list[int] = []
    values_out: list[float] = []
    legal_masks_out: list[np.ndarray] = []
    diagnostics_out: list[dict[str, float] | None] = []
    for i, st in enumerate(states):
        if st.finished_probs is not None:
            probs_out.append(st.finished_probs)
            actions_out.append(int(st.finished_action or 0))
            values_out.append(float(st.finished_value if st.finished_value is not None else root_qs[i]))
            diagnostics_out.append(None)
        else:
            probs, action, value = _build_improved_policy_for_board(
                st, root_q=float(root_qs[i]), cfg=cfg, rng=rng,
            )
            probs_out.append(probs)
            actions_out.append(action)
            values_out.append(value)
            legal = st.search_legal
            diagnostics_out.append(gumbel_policy_diagnostics(
                probs=probs, action=int(action), legal=legal, candidates=st.candidates,
            ))

        mask = np.zeros((POLICY_SIZE,), dtype=np.bool_)
        for a in st.root.children:
            mask[a] = True
        legal_masks_out.append(mask)

    if return_diagnostics:
        return probs_out, actions_out, values_out, legal_masks_out, diagnostics_out
    return probs_out, actions_out, values_out, legal_masks_out


