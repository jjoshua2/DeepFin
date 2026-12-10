"""#1831 slice 7: the search root's readers on `Position`, checked against the
board-era code VERBATIM (`tests/_board_era_search.py`, from main at 72dba6c).

Corpus: seeded random games (with their history), plus the positions the
reviewers keep probing -- en passant with and without pins, castling through
and out of check, every promotion (captures and under-promotions), one legal
move, mate and stalemate, the 50- and 75-move counters at the boundary, threefold
and fivefold repetition states reached through history, insufficient
material, and 3-7 man tablebase positions.

Stated behaviour changes, pinned where they differ (never elsewhere):

- of several mates in one, the lowest action id (the C root shortcut's, and
  `_unsearched_root_move`'s, already) -- python-chess's legal order before;
- of several forced draws (the drawing escape), the lowest action id;
- of equal prior logits (`_root_policy_move`), the lowest action id;
- `_index_to_uci(root, -1)`: `Position`'s first legal move;
- a raw king-takes-rook searchmove (``e1h1``) names no move (python-chess read
  it as the castle and `move_to_index` gave a three-square king move's id, the
  #1862 defect; the engine spells it before any route since #1862);
- a PV action that names no legal move ends the printed line (the board era
  printed python-chess's first legal move in its place).
"""
from __future__ import annotations

import random
import threading

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.mcts.root_tactics import forced_draw_actions, forced_draw_actions_cboard
from chess_anti_engine.moves import POLICY_SIZE, move_to_index
from chess_anti_engine.position import MalformedMoveError, Position
from chess_anti_engine.uci import search as S
from chess_anti_engine.uci import tb_root as tb_root_module
from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.tb_root import tables_root
from chess_anti_engine.uci.time_manager import Deadline
from tests import _board_era_search as B

_SPECIAL = [
    # en passant: legal; pinned along the rank; pinned on a diagonal; a capture into check
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/8/8/K2pP2r/8/8/8/7k w - d6 0 1",
    "8/8/8/2k5/3pP3/8/8/6BK b - e3 0 1",  # the capture stays on the pin line
    "8/8/8/8/k2pP2Q/8/8/4K3 b - e3 0 1",
    "4k3/8/8/2pP4/8/8/8/4K3 w - c6 0 1",
    # castling: free; through an attacked square; out of check; blocked; rights without rook
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    "4kr2/8/8/8/8/8/8/R3K2R w KQ - 0 1",
    "4k3/8/8/8/8/8/5q2/R3K2R w KQ - 0 1",
    "2r1k3/8/8/8/8/8/8/R3K2R w KQ - 0 1",
    "4k3/8/8/8/8/8/8/RN2K1NR w KQ - 0 1",
    "4k3/8/8/8/8/8/8/4K2R w KQ - 0 1",
    # promotions: pushes, captures, under-promotions, both sides
    "r3k3/1P6/8/8/8/8/6p1/4K2R w K - 0 1",
    "r3k3/1P6/8/8/8/8/6p1/4K2R b K - 0 1",
    "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    # one legal move; mate; stalemate; mate in one (one and two of them)
    "7k/8/5Q2/8/8/8/8/K7 b - - 0 1",
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
    "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",
    "k7/8/1K6/8/8/8/8/2R4R w - - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/r5K1 w - - 0 1",
    # the 50- and 75-move counters at the boundary, with a quiet mate in one
    "6k1/5ppp/8/8/8/8/8/R5K1 w - - 98 80",
    "6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 80",
    "6k1/5ppp/8/8/8/8/8/R5K1 w - - 100 80",
    "6k1/5ppp/8/8/8/8/8/R5K1 w - - 149 80",
    "6k1/5ppp/8/8/8/8/8/R5K1 w - - 150 80",
    "6k1/5ppp/8/8/8/8/5PPP/r5K1 w - - 99 80",
    # insufficient material; mating material against a bare king
    "8/8/4k3/8/8/2K5/8/8 w - - 0 1",
    "8/8/4k3/8/8/2K5/2B5/8 w - - 0 1",
    "8/8/4k3/8/8/2K5/2N5/8 b - - 0 1",
    "8/8/4k3/8/8/2K5/2Q5/8 w - - 0 1",
    "8/8/4k3/8/8/2K5/2R5/8 b - - 0 1",
    # 3-7 man tablebase positions
    "8/8/8/4k3/8/8/2K5/2R5 w - - 0 1",
    "8/8/8/8/3k4/8/3KP3/8 w - - 0 1",
    "8/8/5k2/8/2B5/8/3NK3/8 w - - 0 1",
    "8/8/4k3/3p4/3P4/2K5/8/2R5 w - - 0 1",
    "8/2p5/8/3k4/8/2K5/2P5/2R4r w - - 0 1",
    "8/2p5/8/3k4/8/2K5/2P5/2R4r b - - 37 60",
]

_SHUFFLE = ["g1f3", "g8f6", "f3g1", "f6g8"]


def _histories() -> list[chess.Board]:
    """Positions reached through history: every ply of a knight shuffle from
    the start position to the fifth occurrence, and after a pawn move cuts it."""
    out: list[chess.Board] = []
    board = chess.Board()
    for uci in _SHUFFLE * 4:
        board.push_uci(uci)
        out.append(board.copy())
    board.push_uci("e2e4")
    for uci in ["g8f6", "g1f3", "f6g8", "f3g1"] * 2:
        board.push_uci(uci)
        out.append(board.copy())
    # a repetition through a rook move that gave up a castling right
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    for uci in ["h1h2", "h8h7", "h2h1", "h7h8", "h1h2", "h8h7", "h2h1", "h7h8"]:
        board.push_uci(uci)
        out.append(board.copy())
    return out


def _corpus() -> list[chess.Board]:
    rng = random.Random(1831)
    boards: list[chess.Board] = []
    for _ in range(36):
        board = chess.Board()
        for ply in range(rng.randrange(8, 140)):
            legal = list(board.legal_moves)
            if not legal:
                break
            # prefer captures/promotions now and then, to reach endgames
            tactical = [m for m in legal if board.is_capture(m) or m.promotion]
            board.push(rng.choice(tactical if tactical and rng.random() < 0.6 else legal))
            if ply % 9 == 4:
                boards.append(board.copy())
        boards.append(board.copy())
    boards += [chess.Board(fen) for fen in _SPECIAL]
    boards += _histories()
    return boards


_CORPUS = _corpus()


def _mates(board: chess.Board) -> set[int]:
    out = set()
    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate():
            board.pop()
            out.add(int(move_to_index(move, board)))
        else:
            board.pop()
    return out


def _ktr(board: chess.Board) -> set[str]:
    """King-takes-own-rook strings python-chess reads as a legal castle."""
    out = set()
    king = board.king(board.turn)
    if king is None:
        return out
    back = chess.square_rank(king)
    for move in board.legal_moves:
        if move.from_square == king and board.is_castling(move):
            rook_file = 7 if board.is_kingside_castling(move) else 0
            out.add(chess.Move(king, chess.square(rook_file, back)).uci())
    return out


def test_the_corpus_reaches_every_class_it_claims() -> None:
    """Not vacuous: the corpus holds each of the probed classes."""
    seen = dict.fromkeys(("ep", "castle", "promo", "underpromo", "one_legal", "mate", "stalemate",
                          "rep3", "rep5", "hm100", "hm150", "insufficient", "tb", "check"), 0)
    for board in _CORPUS:
        moves = list(board.legal_moves)
        seen["ep"] += any(board.is_en_passant(m) for m in moves)
        seen["castle"] += any(board.is_castling(m) for m in moves)
        seen["promo"] += any(m.promotion for m in moves)
        seen["underpromo"] += any(m.promotion and m.promotion != chess.QUEEN for m in moves)
        seen["one_legal"] += len(moves) == 1
        seen["mate"] += board.is_checkmate()
        seen["stalemate"] += board.is_stalemate()
        seen["rep3"] += board.is_repetition(3)
        seen["rep5"] += board.is_fivefold_repetition()
        seen["hm100"] += board.halfmove_clock >= 100
        seen["hm150"] += board.halfmove_clock >= 150
        seen["insufficient"] += board.is_insufficient_material()
        seen["tb"] += chess.popcount(board.occupied) <= 7
        seen["check"] += board.is_check()
    assert all(seen.values()), seen


@pytest.mark.parametrize("index", range(len(_CORPUS)))
def test_the_root_readers_match_the_board_era(index: int) -> None:
    board = _CORPUS[index]
    root = S._as_position(board)
    assert root.fen() == board.fen()
    assert root.move_history() == [m.uci() for m in board.move_stack]
    by_action = {int(move_to_index(m, board)): m for m in board.legal_moves}
    assert set(root.legal_actions()) == set(by_action)
    assert tb_root_module.men(root) == chess.popcount(board.occupied)
    assert S._board_root_key(root) == B._board_root_key(board)
    assert S._tb_root_key(root, None, False, 3) == B._tb_root_key(board, None, False, 3)
    assert S._declined_root_reason(root) == B._declined_root_reason(board)
    assert S._mating_material_against_a_bare_king(root) == B._mating_material_against_a_bare_king(board)
    assert S._has_mate_in_one(root.copy()) == B._has_mate_in_one(board.copy())
    assert S._root_move_count(root, None) == board.legal_moves.count()

    # Mate in one: identical when there is at most one; else the lowest action id.
    old = B._try_immediate_checkmate(board.copy())
    new = S._try_immediate_checkmate(root)
    mates = _mates(board.copy()) if old is not None else set()
    if old is None:
        assert new is None
    elif len(mates) == 1:
        assert new == old
    else:
        assert new is not None
        assert root.parse_uci(new.bestmove_uci) == min(mates)
        assert (new.score_mate, new.nodes, new.score_cp) == (old.score_mate, old.nodes, old.score_cp)

    for action, move in by_action.items():
        assert S._board_move_mate(root, action) == B._board_move_mate(board, move), move
        assert S._board_move_is_draw(root, action) == B._board_move_is_draw(board, move), move
        assert S._mates_in_one(root, action) == B._mates_in_one(board.copy(), action), move
        assert S._index_to_uci(root, action) == B._index_to_uci(board, action)
        assert S._uci_to_index(root, move.uci()) == B._uci_to_index(board, move.uci())

    # searchmoves: every legal string, junk, and (dropped now) king-takes-rook
    ktr = _ktr(board)
    strings = [m.uci() for m in board.legal_moves] + ["0000", "e2e5", "E2E4", "e7e8Q", "zz", "a1a1", *ktr]
    rng = random.Random(index)
    for subset in (strings, rng.sample(strings, k=min(3, len(strings))), list(ktr)):
        if not subset:
            continue
        old_allowed = B._allowed_root_indices(board, tuple(subset))
        new_allowed = S._allowed_root_indices(root, tuple(subset))
        dropped = {int(move_to_index(chess.Move.from_uci(u), board)) for u in ktr if u in subset}
        legal_spelled = {int(move_to_index(m, board)) for m in board.legal_moves if m.uci() in subset}
        assert old_allowed is not None
        assert new_allowed is not None
        assert new_allowed == (old_allowed - dropped) | (old_allowed & legal_spelled)
    for uci in ("0000", "zz", "e2e5", *ktr):
        expected = None if uci in ktr else B._uci_to_index(board, uci)
        assert S._uci_to_index(root, uci) == expected

    # PV walks: legal, then cut at an illegal action
    for _ in range(4):
        walk = board.copy(stack=False)
        pv: list[int] = []
        for _ in range(6):
            legal = list(walk.legal_moves)
            if not legal:
                break
            move = rng.choice(legal)
            pv.append(int(move_to_index(move, walk)))
            walk.push(move)
        assert S._uci_pv(root, pv) == B._uci_pv(board, pv)
        if pv:
            # An action that names no legal move ends the line now; the board
            # era substituted python-chess's first legal move for it
            # (`index_to_move_fast`) and printed that in the PV.
            cut = [*pv[:2], 4671, *pv[2:]]
            assert S._uci_pv(root, cut) == B._uci_pv(board, cut)[:len(pv[:2])]

    legal = sorted(by_action)
    assert set(forced_draw_actions_cboard(root.cboard(), legal)) == set(forced_draw_actions(board.copy(), legal))
    if legal:
        assert S._index_to_uci(root, -1) == root.legal_moves()[0]


@pytest.mark.parametrize("index", range(len(_CORPUS)))
def test_the_tables_root_reads_as_the_full_history_does(index: int) -> None:
    """`tb_root.tables_root` (what the tables are handed since #1831 slice 8;
    `_pychess_board` before it) keeps only the moves since the last zeroing
    one: every repetition and claim rule the tables read gives python-chess's
    answer on the FULL board, here and after every legal move."""
    board = _CORPUS[index]
    root = S._as_position(board)
    short = tables_root(root)
    assert short.fen() == board.fen()
    assert len(short.move_history()) <= board.halfmove_clock
    assert short.move_history() == root.move_history()[len(root.move_history()) - len(short.move_history()):]
    assert short.is_repetition(3) == board.is_repetition(3)
    assert short.is_repetition(2) == board.is_repetition(2)
    assert short.can_claim_threefold_repetition() == board.can_claim_threefold_repetition()
    assert short.can_claim_fifty_moves() == board.can_claim_fifty_moves()
    assert tb_root_module._is_over(short) == board.is_game_over(claim_draw=False)
    for move in list(board.legal_moves):
        short.push(move.uci())
        board.push(move)
        try:
            assert short.is_repetition(3) == board.is_repetition(3), move
            assert short.can_claim_threefold_repetition() == board.can_claim_threefold_repetition(), move
        finally:
            short.pop()
            board.pop()


def test_as_position_leaves_a_position_alone_and_replays_a_board() -> None:
    root = S._as_position(chess.Board())
    assert isinstance(root, Position)
    assert S._as_position(root) is root
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    for uci in ("e1g1", "e8c8", "a1d1"):
        board.push_uci(uci)
    replayed = S._as_position(board)
    assert replayed.move_history() == ["e1g1", "e8c8", "a1d1"]
    assert replayed.fen() == board.fen()


def test_as_position_refuses_a_null_move_by_name() -> None:
    """A null move has no `Position` form; the refusal names it and its ply
    (not the opaque malformed-UCI error of replaying "0000")."""
    board = chess.Board()
    board.push_uci("e2e4")
    board.push(chess.Move.null())
    board.push_uci("d2d4")
    with pytest.raises(ValueError, match=r"null move at ply 2") as raised:
        S._as_position(board)
    assert not isinstance(raised.value, MalformedMoveError)
    worker = SearchWorker.__new__(SearchWorker)
    with pytest.raises(ValueError, match=r"null move at ply 2"):
        worker.tree_root_bestmove(board)


# --- readers on a real tree ---------------------------------------------------


class _Prefers:
    """A policy that prefers checks a little (so mates get proven quickly)
    and a level WDL; the sync and async buffer calls."""

    n_slots = 2

    def __init__(self) -> None:
        from chess_anti_engine.encoding import input_plane_count

        planes = input_plane_count(GumbelConfig().input_extra_features)
        self._buffers = [np.zeros((512, planes, 8, 8), np.float32) for _ in range(self.n_slots)]

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        n = int(np.asarray(x).shape[0])
        rng = np.random.default_rng(n)
        return rng.normal(size=(n, POLICY_SIZE)).astype(np.float32), np.zeros((n, 3), np.float32)

    def get_input_buffer(self, bsz: int, slot: int = 0) -> np.ndarray:
        return self._buffers[slot][:bsz]

    def evaluate_inplace_async(
        self, bsz: int, *, slot: int = 0, relations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, None]:
        pol, wdl = self.evaluate_encoded(self._buffers[slot][:bsz], relations)
        return pol, wdl, None


_TREE_ROOTS = [
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",      # mate in one, a won root
    "5k2/8/2r5/8/5q2/8/6PP/7K w - - 0 1",        # lost: every move allows mate in one
    "8/5q2/8/P1k3P1/8/8/1r6/7K w - - 0 1",       # lost: Kg1 mated in 2, the rest in 1
    "k7/8/1K6/8/8/8/8/2R4R w - - 0 1",           # two mates in one
    "8/8/8/4k3/8/8/2K5/2R5 w - - 0 1",           # KRK
    "7k/5Q2/5K2/8/8/8/8/8 w - - 0 1",            # mates and stalemates side by side
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4",  # Qxf7#
]

# Roots the search must PROVE lost, or the lost-root readers below compare
# nothing; the second's losses differ in length, so the longest is a choice.
_LOST_ROOTS = {
    "5k2/8/2r5/8/5q2/8/6PP/7K w - - 0 1",
    "8/5q2/8/P1k3P1/8/8/1r6/7K w - - 0 1",
}
_LONGEST_LOSS_IS_NOT_THE_VISIT_LEADER = "8/5q2/8/P1k3P1/8/8/1r6/7K w - - 0 1"


def _nodes(tree, root_id: int, board: chess.Board, root: Position, depth: int):
    """(node, board, Position) for every expanded node to ``depth`` plies."""
    out = [(root_id, board, root)]
    if depth == 0:
        return out
    actions, _ = tree.get_children_visits(root_id)
    for a in actions.tolist():
        child = int(tree.find_child(root_id, int(a)))
        if child < 0 or not tree.is_expanded(child):
            continue
        b = board.copy()
        b.push(B.index_to_move(int(a), b))
        p = root.copy()
        p.push(int(a))
        out += _nodes(tree, child, b, p, depth - 1)
    return out


@pytest.mark.parametrize("fen", _TREE_ROOTS)
def test_the_tree_readers_match_the_board_era(fen: str) -> None:
    worker = SearchWorker(
        _Prefers(), device="cpu", chunk_sims=64,
        gumbel_cfg=GumbelConfig(simulations=64, topk=8, temperature=0.0, add_noise=False),
    )
    try:
        board = chess.Board(fen)
        # a corpus root that is already over has no tree to compare: a corpus bug
        assert not board.is_game_over(claim_draw=True), f"{fen} is game over"
        root = S._as_position(board)
        worker.run(root, stop_event=threading.Event(), deadline=Deadline(None), max_nodes=1500,
                   allow_terminal_shortcuts=False)
        tree, rid = worker._tree, worker._root_id
        assert tree is not None, f"{fen} was answered without a tree"
        assert rid is not None, f"{fen} was answered without a tree"
        assert rid >= 0, f"{fen} was answered without a tree"
        actions, visits = tree.get_children_visits(rid)
        old_worker = B.BoardEraWorker(
            _tree=tree, _root_id=rid, _tree_fen=worker._tree_fen, _root_pol_logits=worker._root_pol_logits,
            _root_pol_key=worker._root_pol_key, _cfg=worker._cfg,
            _last_gumbel_action_idx=worker._last_gumbel_action_idx,
        )
        # every proven-mate read, every node to depth 3
        for node, b, p in _nodes(tree, rid, board, root, 3):
            old_walk, new_walk = S._MateWalk(), S._MateWalk()
            assert (S._proven_mate_plies(tree, node, p.copy(history=False), new_walk)
                    == B._proven_mate_plies(tree, node, b.copy(stack=False), old_walk))
            old_book = B._book_answer(tree, node, b.copy(stack=False))
            new_book = S._book_answer(tree, node, p.copy(history=False))
            assert new_book == old_book
        walk_old, walk_new = S._MateWalk(), S._MateWalk()
        for a in actions.tolist():
            old_mate = B._proven_line_mate(tree, rid, board, int(a), walk_old)
            new_mate = S._proven_line_mate(tree, rid, root, int(a), walk_new)
            assert new_mate == old_mate
            old_pv = B._mate_line_pv(tree, rid, board, int(a), old_mate, walk_old)
            new_pv = S._mate_line_pv(tree, rid, root, int(a), new_mate, walk_new)
            if old_pv is None or new_pv is None:
                assert old_pv == new_pv
            else:
                # identical but for the final mating move, which is the lowest
                # action id of several mates now (python-chess order before)
                assert new_pv[:-1] == old_pv[:-1]
                assert len(new_pv) == len(old_pv)
        assert (S._shortest_proven_mate(tree, rid, root, None)
                == B._shortest_proven_mate(tree, rid, board, None))
        assert worker.tree_root_bestmove(root) == old_worker.tree_root_bestmove(board)
        chosen = int(actions[int(np.argmax(visits))])
        if fen in _LOST_ROOTS:
            assert int(tree.get_solved_status(rid)) == -1, f"{fen} was not proven lost"
        old_longest = old_worker._longest_proven_loss(board, actions, visits, chosen)
        assert worker._longest_proven_loss(root, actions, visits, chosen) == old_longest
        if fen == _LONGEST_LOSS_IS_NOT_THE_VISIT_LEADER:
            # the board era moved off the visit leader (mated in 1) to Kg1
            assert old_longest != chosen
            assert board.san(B.index_to_move(old_longest, board)) == "Kg1"
        old_escape = old_worker._drawing_escape_action(board, None)
        new_escape = worker._drawing_escape_action(root, None)
        assert (old_escape is None) == (new_escape is None)
        old_prior = old_worker._root_policy_move(board, None)
        new_prior = worker._root_policy_move(root, None)
        assert (old_prior is None) == (new_prior is None)
        if old_prior is not None and new_prior is not None:
            row = np.asarray(S._policy_logits_to_full(np.asarray(worker._root_pol_logits, np.float32),
                                                      cfg=worker._cfg)).reshape(-1)
            assert row[new_prior] == row[int(move_to_index(old_prior, board))]
    finally:
        worker.close()


class _Winning(_Prefers):
    """`_Prefers` with a WDL that calls every position won for the side to
    move: the root looks winning, so the search prunes its drawing moves."""

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        pol, wdl = super().evaluate_encoded(x, relations)
        wdl[:] = np.asarray((4.0, 0.0, -4.0), np.float32)
        return pol, wdl


# Lost on the board: Bb3, Bb1 and Kh2 each allow mate in one; Bxc4 leaves bare
# kings, a draw on the board (#1872 delta review: no tree root had a REAL escape).
_ESCAPE_ROOT = "8/8/8/8/2q5/8/B7/5k1K w - - 0 1"


def test_a_lost_root_escapes_into_its_pruned_draw_as_the_board_era_did() -> None:
    """The winning-looking root prunes Bxc4 (it ends the game drawn), every
    searched move is then proven lost, and the drawing escape plays Bxc4:
    through the classic runner's pruned-draw survivor, and -- with that
    survivor withheld -- through the proven-lost tree. Both answers equal the
    board-era code's."""
    worker = SearchWorker(
        _Winning(), device="cpu", chunk_sims=64,
        gumbel_cfg=GumbelConfig(simulations=64, topk=8, temperature=0.0, add_noise=False),
    )
    try:
        board = chess.Board(_ESCAPE_ROOT)
        root = S._as_position(board)
        worker.run(root, stop_event=threading.Event(), deadline=Deadline(None), max_nodes=1500,
                   allow_terminal_shortcuts=True)
        tree, rid = worker._tree, worker._root_id
        assert tree is not None
        assert rid is not None
        assert rid >= 0
        draw = root.parse_uci("a2c4")
        assert tree.find_child(rid, draw) == -1  # pruned: never searched
        assert int(tree.get_solved_status(rid)) == -1  # every searched move proven lost
        for survivor in (worker._last_gumbel_action_idx, None):
            worker._last_gumbel_action_idx = survivor
            old_worker = B.BoardEraWorker(
                _tree=tree, _root_id=rid, _tree_fen=worker._tree_fen,
                _root_pol_logits=worker._root_pol_logits, _root_pol_key=worker._root_pol_key,
                _cfg=worker._cfg, _last_gumbel_action_idx=survivor,
            )
            new_escape = worker._drawing_escape_action(root, None)
            assert new_escape == draw, survivor
            assert old_worker._drawing_escape_action(board, None) == new_escape, survivor
    finally:
        worker.close()
