from __future__ import annotations

import threading
from unittest.mock import MagicMock

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.moves import POLICY_SIZE, move_to_index
from chess_anti_engine.position import Position, startpos
from chess_anti_engine.uci import search as uci_search
from chess_anti_engine.uci.search import (
    _after,
    _allowed_root_indices,
    _multipv_lines,
    pool_root_support_corruption_count,
    pool_root_support_rebuild_count,
    SearchWorker,
)
from chess_anti_engine.uci.search import _as_position
from chess_anti_engine.uci.time_manager import Deadline


class _NeutralEvaluator:
    """Zero policy logits and zero WDL logits for any batch."""

    def evaluate_encoded(
        self, x: np.ndarray, relations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del relations  # interface conformance for BatchEvaluator
        batch = int(x.shape[0])
        return (
            np.zeros((batch, POLICY_SIZE), dtype=np.float32),
            np.zeros((batch, 3), dtype=np.float32),
        )


def test_allowed_root_indices_ignores_invalid_searchmoves() -> None:
    board = chess.Board()

    allowed = _allowed_root_indices(_as_position(board), ("e2e4", "notamove", "e7e5"))

    assert allowed == {int(move_to_index(chess.Move.from_uci("e2e4"), board))}


def test_best_move_is_restricted_to_searchmoves() -> None:
    board = chess.Board()
    e2e4 = int(move_to_index(chess.Move.from_uci("e2e4"), board))
    d2d4 = int(move_to_index(chess.Move.from_uci("d2d4"), board))
    tree = MCTSTree()
    root = tree.add_root(0, 0.0)
    tree.expand(
        root,
        np.array([e2e4, d2d4], dtype=np.int32),
        np.array([0.5, 0.5], dtype=np.float64),
    )
    tree.backprop(np.array([root, tree.find_child(root, d2d4)], dtype=np.int32), 1.0)

    _, _, pv = _multipv_lines(tree, root, 1, 0.0, allowed_root_indices={e2e4})[0]
    assert pv == [e2e4]
    # The production chooser (bestmove, the `go depth` line, the in-search
    # info lead) honours the same restriction.
    worker = SearchWorker(MagicMock(), device="cpu")
    worker._tree, worker._root_id = tree, root
    try:
        assert worker._played_root_action(_as_position(board), {e2e4}) == e2e4
        assert worker._played_root_action(_as_position(board), None) == d2d4
    finally:
        worker.close()


@pytest.mark.parametrize("pool_path", ["pucv", "pucv_pool"])
def test_unrestricted_pool_rebuilds_a_root_left_narrowed_by_searchmoves(
    pool_path: str,
) -> None:
    """A searchmoves Gumbel root must not hide moves from the next pool search.

    The first call is the real SearchWorker Gumbel path and leaves a persistent
    root containing only e2e4. We then activate each pool-prep route and ask for
    an unrestricted root. Prep must replace that tree with one expanded over
    every legal root move while reusing the already-cached NN root evaluation.
    """

    board = chess.Board()
    e2e4_move = chess.Move.from_uci("e2e4")
    e2e4 = int(move_to_index(e2e4_move, board))
    worker = SearchWorker(
        _NeutralEvaluator(),
        device="cpu",
        chunk_sims=1,
        gumbel_cfg=GumbelConfig(
            simulations=1,
            topk=2,
            temperature=0.0,
            add_noise=False,
        ),
    )

    first = worker.run(
        board,
        stop_event=threading.Event(),
        deadline=Deadline(None),
        max_nodes=1,
        root_moves=("e2e4",),
    )
    assert first.bestmove_uci == "e2e4"
    assert worker._tree is not None
    assert worker._root_id is not None
    narrowed_tree = worker._tree
    narrowed_actions, _ = narrowed_tree.get_children_visits(worker._root_id)
    assert set(map(int, narrowed_actions)) == {e2e4}

    cached_policy = worker._root_pol_logits
    cached_wdl = worker._root_wdl_logits
    assert cached_policy is not None
    assert cached_wdl is not None

    worker._pucv = None
    worker._pucv_pool = None
    if pool_path == "pucv":
        worker._pucv = MagicMock()
    else:
        worker._pucv_pool = MagicMock()

    worker._pre_expand_root_for_pool(_as_position(board), allowed_root_indices=None)

    assert worker._tree is not None
    assert worker._root_id is not None
    assert worker._tree is not narrowed_tree
    actions, _ = worker._tree.get_children_visits(worker._root_id)
    expected = {
        int(move_to_index(move, board))
        for move in board.legal_moves
    }
    assert set(map(int, actions)) == expected
    assert worker._root_pol_logits is cached_policy
    assert worker._root_wdl_logits is cached_wdl


@pytest.mark.parametrize("pool_path", ["pucv", "pucv_pool"])
def test_pool_prep_keeps_an_already_full_root(pool_path: str) -> None:
    """The support guard must not turn normal same-position reuse into rebuilds."""
    board = chess.Board()
    legal = np.array(
        [int(move_to_index(move, board)) for move in board.legal_moves],
        dtype=np.int32,
    )
    tree = MCTSTree()
    root = tree.add_root(0, 0.0)
    tree.expand(
        root,
        legal,
        np.full(legal.size, 1.0 / legal.size, dtype=np.float64),
    )

    worker = SearchWorker(MagicMock(), device="cpu")
    worker._tree = tree
    worker._root_id = root
    worker._tree_fen = board.fen()
    worker._root_pol_logits = np.zeros((1, POLICY_SIZE), dtype=np.float32)
    worker._root_wdl_logits = np.zeros((1, 3), dtype=np.float32)
    worker._pucv = None
    worker._pucv_pool = None
    if pool_path == "pucv":
        worker._pucv = MagicMock()
    else:
        worker._pucv_pool = MagicMock()

    worker._pre_expand_root_for_pool(_as_position(board), allowed_root_indices=None)

    assert worker._tree is tree
    assert worker._root_id == root


def test_run_reaches_the_pool_root_support_guard() -> None:
    """Reachability through the REAL ``run()``, not the prep helper by hand.

    Every other test of this guard calls ``_pre_expand_root_for_pool``
    directly, so all of them would still pass if ``run()`` stopped calling it —
    the guard would be dead on the production path and no test would notice.
    This drives two real searches on ONE worker at ONE position: a
    ``searchmoves`` search (routed to classic Gumbel, which leaves the
    persistent root expanded over e2e4 alone), then an unrestricted search with
    a PUCT chunker installed. The second search must run on a root carrying the
    board's full legal support, in a different tree.

    It also pins the verdict MAPPING: a root missing legal moves is the routine
    searchmoves aftermath, so the rebuild counter moves and the corruption
    counter does not.
    """
    board = chess.Board()
    e2e4 = int(move_to_index(chess.Move.from_uci("e2e4"), board))
    worker = SearchWorker(
        _NeutralEvaluator(),
        device="cpu",
        chunk_sims=1,
        gumbel_cfg=GumbelConfig(
            simulations=1, topk=2, temperature=0.0, add_noise=False,
        ),
    )

    first = worker.run(
        board,
        stop_event=threading.Event(),
        deadline=Deadline(None),
        max_nodes=1,
        root_moves=("e2e4",),
    )
    assert first.bestmove_uci == "e2e4"
    assert worker._tree is not None
    assert worker._root_id is not None
    narrowed_tree = worker._tree
    narrowed_actions, _ = narrowed_tree.get_children_visits(worker._root_id)
    assert set(map(int, narrowed_actions)) == {e2e4}

    pool = MagicMock()
    pool.run.return_value = 1
    worker._pucv = pool
    rebuilds_before = pool_root_support_rebuild_count()
    corruptions_before = pool_root_support_corruption_count()

    worker.run(
        board,
        stop_event=threading.Event(),
        deadline=Deadline(None),
        max_nodes=1,
    )

    assert pool.run.called, "the chunker must actually have been searched"
    assert worker._tree is not None
    assert worker._root_id is not None
    assert worker._tree is not narrowed_tree
    actions, _ = worker._tree.get_children_visits(worker._root_id)
    assert set(map(int, actions)) == {
        int(move_to_index(move, board)) for move in board.legal_moves
    }
    assert pool_root_support_rebuild_count() == rebuilds_before + 1
    assert pool_root_support_corruption_count() == corruptions_before


def test_pool_root_carrying_a_nonlegal_action_is_counted_as_corruption() -> None:
    """The other half of the verdict mapping.

    A root that holds every legal move AND something that is not a legal move
    of this position is not searchmoves aftermath — no supported path produces
    it. It must still rebuild (behaviour is identical for both verdicts) but it
    is the alarm, so the corruption counter moves too.
    """
    board = chess.Board()
    legal_list = [int(move_to_index(move, board)) for move in board.legal_moves]
    legal_set = set(legal_list)
    intruder = next(i for i in range(POLICY_SIZE) if i not in legal_set)
    actions = np.array([*legal_list, intruder], dtype=np.int32)
    tree = MCTSTree()
    root = tree.add_root(0, 0.0)
    tree.expand(
        root, actions, np.full(actions.size, 1.0 / actions.size, dtype=np.float64),
    )

    worker = SearchWorker(MagicMock(), device="cpu")
    worker._tree = tree
    worker._root_id = root
    worker._tree_fen = board.fen()
    worker._root_pol_logits = np.zeros((1, POLICY_SIZE), dtype=np.float32)
    worker._root_wdl_logits = np.zeros((1, 3), dtype=np.float32)
    worker._pucv = MagicMock()
    worker._pucv_pool = None
    rebuilds_before = pool_root_support_rebuild_count()
    corruptions_before = pool_root_support_corruption_count()

    worker._pre_expand_root_for_pool(_as_position(board), allowed_root_indices=None)

    assert worker._tree is not tree
    assert worker._tree is not None
    assert worker._root_id is not None
    rebuilt_actions, _ = worker._tree.get_children_visits(worker._root_id)
    assert set(map(int, rebuilt_actions)) == legal_set
    assert pool_root_support_rebuild_count() == rebuilds_before + 1
    assert pool_root_support_corruption_count() == corruptions_before + 1


def test_rpg_searchmoves_run_carries_no_tree_to_the_next_search() -> None:
    """RPG is excluded from the pool-root support guard on purpose, so pin what
    actually protects it: ``_run_one_chunk`` calls ``reset_tree()`` before an
    RPG ``searchmoves`` chunk, leaving nothing for a later unrestricted RPG
    search to inherit. ``_tree_fen`` is the witness — ``run()`` sets it at the
    top of the search and only ``reset_tree()`` clears it, so ``None`` here
    means the reset ran after the position was installed.

    Delete that ``reset_tree()`` and this test fails; without it the guard's
    "rpg" exclusion would be a real hole rather than a redundancy.
    """
    board = chess.Board()
    worker = SearchWorker(
        _NeutralEvaluator(),
        device="cpu",
        chunk_sims=1,
        gumbel_cfg=GumbelConfig(
            simulations=1, topk=2, temperature=0.0, add_noise=False,
        ),
    )
    worker._rpg_pool = MagicMock()

    result = worker.run(
        board,
        stop_event=threading.Event(),
        deadline=Deadline(None),
        max_nodes=1,
        root_moves=("e2e4",),
    )

    assert result.bestmove_uci == "e2e4"
    assert worker._tree_fen is None


def test_reused_root_info_is_restricted_to_searchmoves() -> None:
    board = chess.Board()
    e2e4 = int(move_to_index(chess.Move.from_uci("e2e4"), board))
    d2d4 = int(move_to_index(chess.Move.from_uci("d2d4"), board))
    tree = MCTSTree()
    root = tree.add_root(0, 0.0)
    tree.expand(
        root,
        np.array([e2e4, d2d4], dtype=np.int32),
        np.array([0.5, 0.5], dtype=np.float64),
    )
    tree.backprop(np.array([root, tree.find_child(root, d2d4)], dtype=np.int32), 1.0)

    worker = SearchWorker(MagicMock(), device="cpu")
    worker._tree = tree
    worker._root_id = root
    seen: list[tuple[str, ...]] = []

    def _info_cb(**kwargs) -> None:
        seen.append(kwargs["pv"])

    pv_indices, _, _ = worker._maybe_emit_pv_info(
        root=_as_position(board),
        deadline=Deadline(None),
        last_value=0.0,
        total_nodes=1,
        info_cb=_info_cb,
        max_depth=1,
        last_info_ms=-10_000,
        tb_probe=None,
        allowed_root_indices={e2e4},
    )

    assert pv_indices == [e2e4]
    assert seen == [("e2e4",)]


def test_result_ponder_failure_does_not_poison_bestmove(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If converting the ponder move raises, the bestmove must still be
    returned instead of letting the exception propagate and turning the
    whole search into ``bestmove 0000``."""
    worker = SearchWorker(MagicMock(), device="cpu")
    board = chess.Board()
    e2e4 = int(move_to_index(chess.Move.from_uci("e2e4"), board))
    e7e5 = int(move_to_index(chess.Move.from_uci("e7e5"), board))

    tree = MCTSTree()
    root = tree.add_root(0, 0.0)
    tree.expand(
        root,
        np.array([e2e4, e7e5], dtype=np.int32),
        np.array([0.5, 0.5], dtype=np.float64),
    )
    worker._tree = tree
    worker._root_id = root
    worker._last_gumbel_action_idx = e2e4

    calls = 0
    original = uci_search._index_to_uci

    def _raising(b: Position, idx: int) -> str | None:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError("ponder crash")
        return original(b, idx)

    monkeypatch.setattr(uci_search, "_index_to_uci", _raising)

    result = worker._build_final_search_result(
        root=_as_position(board),
        total_nodes=1,
        last_value=0.0,
        tb_probe=None,
        include_ponder=True,
    )

    assert result.bestmove_uci == "e2e4"
    assert result.ponder_uci is None


def test_after_returns_none_when_a_move_cannot_be_pushed() -> None:
    """`_after` (the ponder move's position, slice 7): None for an action or
    string that is not a legal move there, never a raise."""
    root = startpos()
    root.push("e2e4")
    root.push("e7e5")
    assert _after(root, 0) is None  # a1a2: blocked by the a2 pawn
    assert _after(root, -1) is None
    assert _after(root, "e2e5") is None
    after = _after(root, "g1f3")
    assert after is not None
    assert after.move_history() == ["g1f3"]  # no earlier history unless asked
    kept = _after(root, root.parse_uci("g1f3"), history=True)
    assert kept is not None
    assert kept.move_history() == ["e2e4", "e7e5", "g1f3"]
    assert root.move_history() == ["e2e4", "e7e5"]  # the caller's position is untouched


def test_ponder_is_not_computed_when_not_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = SearchWorker(MagicMock(), device="cpu")
    board = chess.Board()
    e2e4 = int(move_to_index(chess.Move.from_uci("e2e4"), board))

    tree = MCTSTree()
    root = tree.add_root(0, 0.0)
    tree.expand(
        root,
        np.array([e2e4], dtype=np.int32),
        np.array([1.0], dtype=np.float64),
    )
    worker._tree = tree
    worker._root_id = root
    worker._last_gumbel_action_idx = e2e4

    monkeypatch.setattr(
        uci_search,
        "_reply_at_child",
        lambda *_args, **_kwargs: pytest.fail("ponder reply should not be computed"),
    )

    result = worker._build_final_search_result(
        root=_as_position(board),
        total_nodes=1,
        last_value=0.0,
        tb_probe=None,
        include_ponder=False,
    )

    assert result.bestmove_uci == "e2e4"
    assert result.ponder_uci is None


def test_ponder_aligns_with_gumbel_bestmove_not_most_visited_root() -> None:
    """When the Gumbel survivor differs from the most-visited root child,
    the ponder reply must come from the Gumbel survivor's child node, not
    from the most-visited root child's reply."""
    worker = SearchWorker(MagicMock(), device="cpu")
    board = chess.Board()
    e2e4 = int(move_to_index(chess.Move.from_uci("e2e4"), board))
    d2d4 = int(move_to_index(chess.Move.from_uci("d2d4"), board))
    # Policy indices are perspective-dependent; encode replies on the child board.
    after_e2e4 = board.copy(stack=False)
    after_e2e4.push(chess.Move.from_uci("e2e4"))
    e7e5 = int(move_to_index(chess.Move.from_uci("e7e5"), after_e2e4))

    after_d2d4 = board.copy(stack=False)
    after_d2d4.push(chess.Move.from_uci("d2d4"))
    d7d5 = int(move_to_index(chess.Move.from_uci("d7d5"), after_d2d4))

    tree = MCTSTree()
    root = tree.add_root(0, 0.0)
    tree.expand(
        root,
        np.array([e2e4, d2d4], dtype=np.int32),
        np.array([0.3, 0.7], dtype=np.float64),
    )
    # d2d4 is most-visited; expand its child with d7d5
    child_d2d4 = tree.find_child(root, d2d4)
    tree.expand(
        child_d2d4,
        np.array([d7d5], dtype=np.int32),
        np.array([1.0], dtype=np.float64),
    )
    # e2e4 is the Gumbel survivor; expand its child with e7e5
    child_e2e4 = tree.find_child(root, e2e4)
    tree.expand(
        child_e2e4,
        np.array([e7e5], dtype=np.int32),
        np.array([1.0], dtype=np.float64),
    )

    worker._tree = tree
    worker._root_id = root
    worker._last_gumbel_action_idx = e2e4  # Gumbel survivor, NOT most visited

    result = worker._build_final_search_result(
        root=_as_position(board),
        total_nodes=1,
        last_value=0.0,
        tb_probe=None,
        include_ponder=True,
    )

    assert result.bestmove_uci == "e2e4"
    # Ponder must be e7e5 (reply after e2e4), NOT d7d5 (reply after d2d4)
    assert result.ponder_uci == "e7e5"


def test_sampled_multi_ply_mate_pv_does_not_emit_proven_mate_score() -> None:
    """A Gumbel/MCTS PV can end in mate without proving mate at the root.

    Only direct root proofs such as the terminal shortcut's mate case should
    emit UCI ``score mate``. Otherwise sampled PVs can look like definite mate
    scores in match logs and then disappear on the next root.
    """
    worker = SearchWorker(MagicMock(), device="cpu")

    board = chess.Board()
    board.push_san("f3")
    board.push_san("e5")
    g2g4_move = chess.Move.from_uci("g2g4")
    g2g4 = int(move_to_index(g2g4_move, board))

    after_g2g4 = board.copy(stack=False)
    after_g2g4.push(g2g4_move)
    qd8h4 = int(move_to_index(chess.Move.from_uci("d8h4"), after_g2g4))
    after_mate = after_g2g4.copy(stack=False)
    after_mate.push(chess.Move.from_uci("d8h4"))
    assert after_mate.is_checkmate()

    tree = MCTSTree()
    root = tree.add_root(0, 0.0)
    tree.expand(root, np.array([g2g4], dtype=np.int32), np.array([1.0], dtype=np.float64))
    child_g2g4 = tree.find_child(root, g2g4)
    tree.expand(child_g2g4, np.array([qd8h4], dtype=np.int32), np.array([1.0], dtype=np.float64))

    worker._tree = tree
    worker._root_id = root
    worker._last_gumbel_action_idx = g2g4

    result = worker._build_final_search_result(
        root=_as_position(board), total_nodes=2, last_value=0.0, tb_probe=None,
    )

    assert result.bestmove_uci == "g2g4"
    assert result.pv == ("g2g4", "d8h4")
    assert result.score_mate is None


def test_immediate_mate_beats_high_prior_stalemate_root_move() -> None:
    """Mate-in-1 must bypass Gumbel root top-k pruning.

    Regression for a scaling-match game where the net had a huge advantage
    but selected Bf7 stalemate while Rb8# was legal.
    """

    class StalemateBiasedEvaluator:
        def __init__(self, board: chess.Board) -> None:
            self.calls = 0
            self.stalemate_idx = int(move_to_index(chess.Move.from_uci("g6f7"), board))

        def evaluate_encoded(
            self, x: np.ndarray, relations: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray]:
            del relations  # interface conformance for BatchEvaluator
            self.calls += 1
            batch = int(x.shape[0])
            pol = np.full((batch, POLICY_SIZE), -1000.0, dtype=np.float32)
            pol[:, self.stalemate_idx] = 1000.0
            wdl = np.tile(
                np.array([[10.0, -10.0, -10.0]], dtype=np.float32),
                (batch, 1),
            )
            return pol, wdl

    board = chess.Board("5k2/1R6/P4BB1/P7/2P5/8/3K3P/8 w - - 5 70")
    assert board.san(chess.Move.from_uci("b7b8")) == "Rb8#"
    after_stalemate = board.copy(stack=False)
    after_stalemate.push(chess.Move.from_uci("g6f7"))
    assert after_stalemate.is_stalemate()

    evaluator = StalemateBiasedEvaluator(board)
    worker = SearchWorker(
        evaluator,
        device="cpu",
        chunk_sims=1,
        gumbel_cfg=GumbelConfig(simulations=1, topk=1, temperature=0.0, add_noise=False),
    )

    result = worker.run(
        board,
        stop_event=threading.Event(),
        deadline=Deadline(None),
        max_nodes=1,
    )

    assert result.bestmove_uci == "b7b8"
    assert result.pv == ("b7b8",)
    assert result.score_mate == 1
    assert evaluator.calls == 0


def test_searchmoves_filter_reaches_c_mate_shortcut() -> None:
    """An out-of-list mate-in-1 must not poison the C-path result value.

    The root has Rb8# available, but UCI restricts the search to Bf7, a
    stalemating move. The Python pre-check respects ``searchmoves``; the C root
    shortcut must see the same restricted root set instead of returning the
    out-of-list mate value.
    """

    board = chess.Board("5k2/1R6/P4BB1/P7/2P5/8/3K3P/8 w - - 5 70")
    assert board.san(chess.Move.from_uci("b7b8")) == "Rb8#"
    after_allowed = board.copy(stack=False)
    after_allowed.push(chess.Move.from_uci("g6f7"))
    assert after_allowed.is_stalemate()

    worker = SearchWorker(
        _NeutralEvaluator(),
        device="cpu",
        chunk_sims=1,
        gumbel_cfg=GumbelConfig(simulations=1, topk=1, temperature=0.0, add_noise=False),
    )

    result = worker.run(
        board,
        stop_event=threading.Event(),
        deadline=Deadline(None),
        max_nodes=1,
        root_moves=("g6f7",),
    )

    assert result.bestmove_uci == "g6f7"
    assert result.score_mate is None
    assert result.score_cp == 0
