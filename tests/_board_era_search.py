"""The board-era root readers of `uci/search.py`, VERBATIM from main at
72dba6c (#1831 before slice 7), as the oracle `test_uci_search_root_on_position`
compares the `Position` versions against. Not production code: nothing
imports this but that test. Only the imports and the class wrapper are new.
"""
# ruff: noqa
# pyright: basic, reportAttributeAccessIssue=false, reportArgumentType=false, reportOptionalMemberAccess=false, reportUnusedImport=false
from __future__ import annotations

from typing import Any

import chess
import numpy as np

from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.mcts.gumbel import _policy_logits_to_full
from chess_anti_engine.mcts.root_tactics import forced_draw_actions as root_forced_draw_actions
from chess_anti_engine.mcts.root_tactics import immediate_mate_move
from chess_anti_engine.moves import index_to_move, move_to_index
from chess_anti_engine.uci.score import q_to_cp
from chess_anti_engine.uci.search import (
    _MATE_WALK_MAX_PLIES,
    _MATE_WALK_NODE_LIMIT,
    _TREE_ANSWER_MIN_VISITS,
    SearchResult,
    _MateWalk,
    _most_visited_children,
)


def _shortest_proven_mate(
    tree: MCTSTree, root_id: int, board: chess.Board, support: set[int] | None,
) -> tuple[int | None, int | None, int]:
    """``(moves, root action, walk visits)`` of the shortest proven mate for
    the mover at ``root_id`` among the actions in ``support`` (all when None);
    ``(None, None, visits)`` when there is none. One shared `_MateWalk` budget."""
    actions, _ = tree.get_children_visits(root_id)
    walk = _MateWalk()
    best: int | None = None
    witness: int | None = None
    for action in actions.tolist():
        if support is not None and int(action) not in support:
            continue
        mate = _proven_line_mate(tree, root_id, board, int(action), walk)
        if mate is not None and mate > 0 and (best is None or mate < best):
            best = mate
            witness = int(action)
    return best, witness, walk.visits


def _delivers_mate(board: chess.Board, pv: tuple[str, ...], mate: int) -> bool:
    """Whether ``pv`` is legal on ``board`` and checkmates in ``2 * mate - 1`` plies."""
    if len(pv) != 2 * mate - 1:
        return False
    b = board.copy(stack=False)
    for uci in pv:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            return False
        if move not in b.legal_moves:
            return False
        b.push(move)
    return b.is_checkmate()


def _mates_in_one(board: chess.Board, action: int) -> bool:
    """Whether root ``action`` checkmates on ``board``."""
    move = index_to_move(action, board)
    if move not in board.legal_moves:
        return False
    board.push(move)
    try:
        return board.is_checkmate()
    finally:
        board.pop()


def _proven_mate_plies(
    tree: MCTSTree, node_id: int, board: chess.Board,
    walk: _MateWalk, depth: int = 0,
) -> int | None:
    """Plies to checkmate from ``node_id`` inside its proven subtree, or None.

    ``board`` is the node's position (pushed and popped in place). Only
    SOLVED_WIN (1) / SOLVED_LOSS (-1) nodes have a distance; a leaf counts only
    if it really is checkmate. Returns None once ``walk`` is exhausted."""
    if walk.exhausted:
        return None
    if node_id in walk.memo:
        return walk.memo[node_id]
    status = tree.get_solved_status(node_id)
    if status not in (1, -1):
        return None
    if depth > _MATE_WALK_MAX_PLIES:
        return None
    if walk.visits >= walk.budget:
        walk.exhausted = True
        return None
    walk.visits += 1
    walk.memo[node_id] = None  # in progress: a transposition cycle proves nothing
    actions, _ = tree.get_children_visits(node_id)
    result: int | None
    if status == 1 and _has_mate_in_one(board):
        result = 1  # exact, expanded or not (a tablebase-solved leaf included)
    elif actions.size == 0:
        result = 0 if status == -1 and board.is_checkmate() else None
    elif status == 1:
        result = None
        for action in actions.tolist():
            child = tree.find_child(node_id, int(action))
            if child < 0 or tree.get_solved_status(child) != -1:
                continue
            board.push(index_to_move(int(action), board))
            try:
                d = _proven_mate_plies(tree, child, board, walk, depth + 1)
            finally:
                board.pop()
            if d is not None and (result is None or d + 1 < result):
                result = d + 1
    elif actions.size != board.legal_moves.count():
        result = None  # a LOSS proof must cover every legal move
    else:
        result = 0
        for action in actions.tolist():
            child = tree.find_child(node_id, int(action))
            if child < 0 or tree.get_solved_status(child) != 1:
                result = None
                break
            board.push(index_to_move(int(action), board))
            try:
                d = _proven_mate_plies(tree, child, board, walk, depth + 1)
            finally:
                board.pop()
            if d is None:
                result = None
                break
            result = max(result, d + 1)
    if walk.exhausted:
        # A partial walk proves nothing about this node; drop the marker so no
        # later lookup reads it as a finished answer.
        walk.memo.pop(node_id, None)
        return None
    walk.memo[node_id] = result
    return result


def _has_mate_in_one(board: chess.Board) -> bool:
    for move in board.legal_moves:
        if board.gives_check(move):
            board.push(move)
            mate = board.is_checkmate()
            board.pop()
            if mate:
                return True
    return False


def _proven_line_mate(
    tree: MCTSTree, root_id: int, board: chess.Board, action: int,
    walk: _MateWalk | None = None,
) -> int | None:
    """UCI ``score mate`` value for the line that starts with root ``action``:
    +N when the side to move mates in N moves along a proven line, -N when it
    is mated in N, None when the search has proven no distance for it -- or
    when ``walk`` (shared by the caller's other lines) ran out of budget."""
    walk = _MateWalk() if walk is None else walk
    if walk.exhausted:
        return None
    child = tree.find_child(root_id, int(action))
    if child < 0:
        return None
    status = tree.get_solved_status(child)
    if status not in (1, -1):
        return None
    after = board.copy(stack=False)
    after.push(index_to_move(int(action), after))
    d = _proven_mate_plies(tree, child, after, walk)  # None whenever the walk ran out
    if d is None:
        return None
    plies = d + 1
    # The child is LOSS: we deliver mate on an odd ply. WIN: we are mated on an even one.
    return (plies + 1) // 2 if status == -1 else -(plies // 2)


def _mate_line_pv(
    tree: MCTSTree, root_id: int, board: chess.Board, action: int,
    mate: int | None, walk: _MateWalk,
) -> list[int] | None:
    """The PV that delivers the ``score mate`` ``mate`` of root ``action``, or
    None (no mate, or a line this cannot rebuild: keep the visit PV).

    A visit PV need not be the mate line: below a WIN node it follows the most
    visited proven child, which may mate later than the shortest proof (or
    only by a tablebase WDL), so ``score mate 2`` could print a five-move pv.
    This follows the proof instead: ``walk`` is the walk that produced
    ``mate`` (`_proven_line_mate` / `_proven_line_mates`), and its memo holds
    the distance of every node on the line, so each step takes the child the
    node's distance was read from (the mover's shortest mate, the defender's
    longest) down to checkmate. A WIN node at distance 1 (the board shortcut,
    expanded or not) ends with its mating move. Exact board facts with no
    tree proof (`_board_move_mate`): +1 is ``action`` itself, -1 is ``action``
    and the opponent's mate in one."""
    if mate is None:
        return None
    child = tree.find_child(root_id, int(action))
    d = walk.memo.get(child) if child >= 0 else None
    after = board.copy(stack=False)
    after.push(index_to_move(int(action), after))
    pv = [int(action)]
    if d is None:
        if mate == 1:
            return pv
        reply = immediate_mate_move(after) if mate == -1 else None
        return [*pv, reply[1]] if reply is not None else None
    node = child
    while d > 0:
        if d == 1 and int(tree.get_solved_status(node)) == 1:
            reply = immediate_mate_move(after)
            return [*pv, reply[1]] if reply is not None else None
        actions, _ = tree.get_children_visits(node)
        step: tuple[int, int] | None = None
        for a in actions.tolist():
            c = int(tree.find_child(node, int(a)))
            if c >= 0 and walk.memo.get(c) == d - 1:
                step = (int(a), c)
                break
        if step is None:
            return None
        after.push(index_to_move(step[0], after))
        pv.append(step[0])
        node, d = step[1], d - 1
    return pv


def _board_root_key(board: chess.Board) -> tuple[str, tuple[str, ...]]:
    """Identifies ``board`` for the board-facts cache: the FEN plus the moves
    since the last irreversible one (what the repetition guard reads)."""
    stack = board.move_stack
    hm = board.halfmove_clock
    tail = tuple(m.uci() for m in stack[len(stack) - hm:]) if hm and stack else ()
    return board.fen(), tail


def _board_move_mate(board: chess.Board, move: chess.Move) -> int | None:
    """Exact ``score mate`` for ``move`` from the board alone: 1 when it mates,
    -1 when the opponent then has a mate in one (the worst value a move can
    have, and one the opponent can always take), else None. None too when the
    move makes a draw claimable (50-move counter, threefold): the mover may
    claim it instead of facing the mate."""
    after = board.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        return 1
    if after.halfmove_clock >= 100 or not _has_mate_in_one(after):
        return None
    full = board.copy()  # the repetition check needs the move stack
    full.push(move)
    return None if full.is_repetition(3) else -1


def _board_move_is_draw(board: chess.Board, move: chess.Move) -> bool:
    """True when ``move`` ends the game drawn on the board: stalemate,
    insufficient material, or the 75-move rule (exact score 0). A draw that is
    merely claimable (threefold, 50-move) is not one: the game goes on."""
    after = board.copy(stack=False)
    after.push(move)
    return (after.is_stalemate() or after.is_insufficient_material()
            or after.is_seventyfive_moves())


def _allowed_root_indices(board: chess.Board, root_moves: tuple[str, ...]) -> set[int] | None:
    """Convert UCI ``searchmoves`` to legal root policy indices."""
    if not root_moves:
        return None
    allowed: set[int] = set()
    for uci in root_moves:
        try:
            move = chess.Move.from_uci(str(uci))
        except ValueError:
            continue
        if move not in board.legal_moves:
            continue
        allowed.add(int(move_to_index(move, board)))
    return allowed


def _tb_root_key(board: chess.Board, allowed_root_indices: set[int] | None,
                 include_ponder: bool, tb_epoch: int) -> tuple[Any, ...]:
    """What makes two shortcut calls the same question: the position with its
    history (the threefold and 50-move rules read it), `searchmoves`, ponder,
    and the table epoch (`SearchWorker.drop_tb_answers`: every table or rule
    change and every new game). An epoch rather than the option values: it
    covers whatever reaches the table consumers, including an option added
    later, where a list of values would silently miss one."""
    return (board.fen(), tuple(m.uci() for m in board.move_stack),
            None if allowed_root_indices is None else frozenset(allowed_root_indices),
            include_ponder, tb_epoch)


def _declined_root_reason(board: chess.Board) -> str:
    """Why `CBoard.is_game_over()` refused to expand this root.

    Mirrors `cboard_is_game_over` (`_cboard_impl.h`), which returns true for
    **claimable** draws — positions that still have legal moves and must still
    be played. Only the reason string differs between these; the consequence
    (no tree, answer from the prior) is the same, and naming it is the point:
    "threefold repetition" tells an operator the engine is shuffling unsearched,
    which is a different problem from a 50-move counter running out.

    Threefold is reached through the MOVE STACK, so it fires for any position
    the game actually repeated into — not a rare class in real match play.
    """
    if board.is_repetition(3):
        return "threefold repetition"
    if board.halfmove_clock >= 100:
        return f"50-move counter at {board.halfmove_clock}"
    if board.is_insufficient_material():
        return "insufficient material"
    return "CBoard.is_game_over()"


def _mating_material_against_a_bare_king(board: chess.Board) -> bool:
    """The side to move can still force mate and the opponent has only its king:
    a drawing move then throws the win away, whatever a net value says (the
    #1711 review's Qc7, stalemating a bare king with a queen)."""
    them = not board.turn
    return (board.occupied_co[them] == board.kings & board.occupied_co[them]
            and not board.has_insufficient_material(board.turn))


def _try_immediate_checkmate(
    board: chess.Board,
    *,
    allowed_root_indices: set[int] | None = None,
) -> SearchResult | None:
    """Return an immediate mating move before root candidate pruning.

    Gumbel search only expands its top-k root candidates. If the policy puts
    a mate-in-1 outside that set, the tree may never discover it and can even
    prefer a high-prior terminal draw. A legal mate is tactically decisive and
    cheap to detect directly at the root.
    """
    mate = immediate_mate_move(board, allowed_root_indices=allowed_root_indices)
    if mate is None:
        return None
    move, _ = mate
    return SearchResult(
        bestmove_uci=move.uci(),
        ponder_uci=None,
        nodes=1,
        pv=(move.uci(),),
        score_cp=q_to_cp(1.0),
        tbhits=0,
        score_mate=1,
    )


def _uci_pv(root_board: chess.Board, pv_indices: list[int]) -> tuple[str, ...]:
    b = root_board.copy(stack=False)
    out: list[str] = []
    for idx in pv_indices:
        try:
            mv = index_to_move(int(idx), b)
        except Exception:
            break
        if mv not in b.legal_moves:
            break
        out.append(mv.uci())
        b.push(mv)
    return tuple(out)


def _book_answer(tree: Any, node: int, board: chess.Board) -> int | None:
    """The reply book's move at ``node`` (``board`` is its position): the
    most-visited child, except on a node the tree has proven. Proven won: the
    most-visited child proven lost for the opponent (the visit leader can be a
    move searched before the proof, which is not the win). Proven lost: the
    most-visited child after which the opponent has no mate in one, if there is
    one (the visit leader of a lost node is arbitrary and can be mated at once;
    `tree_root_bestmove` applies the same rule at the root). None: no visited
    child."""
    ranked = _most_visited_children(tree, node, 256, None)  # every visited child
    if not ranked:
        return None
    status = int(tree.get_solved_status(int(node)))
    if status == 1:
        for action, child in ranked:
            if int(tree.get_solved_status(int(child))) == -1:
                return action
    elif status == -1:
        # Worst case ~14 ms per fully scanned node (every visited child
        # checked for a mate in one), at most 4 x 8 = 32 nodes a snapshot;
        # proven-lost nodes are rare and the snapshot runs at most every
        # `_REPLY_BOOK_INTERVAL_S` between chunks.
        for action, _child in ranked:
            after = board.copy(stack=False)
            after.push(index_to_move(action, board))
            if not _has_mate_in_one(after):
                return action
    return ranked[0][0]


def _index_to_uci(board: chess.Board, idx: int) -> str:
    if idx < 0:
  # Fallback: any legal move. Should not happen except on game-ended positions.
        legal = list(board.legal_moves)
        return legal[0].uci() if legal else "0000"
    return index_to_move(int(idx), board).uci()


def _uci_to_index(board: chess.Board, uci: str) -> int | None:
    """Root action index of legal move ``uci``; None for "0000" or anything illegal."""
    try:
        move = chess.Move.from_uci(uci)
    except ValueError:
        return None
    if not move or move not in board.legal_moves:
        return None
    return int(move_to_index(move, board))


def _board_after(board: chess.Board, idx: int) -> chess.Board | None:
    b = board.copy(stack=False)
    try:
        move = index_to_move(int(idx), board)
    except Exception:
        return None
    if move not in b.legal_moves:
        return None
    b.push(move)
    return b



class BoardEraWorker:
    """The board-era `SearchWorker` root readers, verbatim. Give it the
    worker attributes they read (``_tree``, ``_root_id``, ``_tree_fen``,
    ``_root_pol_logits``, ``_root_pol_key``, ``_cfg``,
    ``_last_gumbel_action_idx``)."""

    def __init__(self, **attrs: Any) -> None:
        self.__dict__.update(attrs)

    def _root_policy_move(
        self, board: chess.Board, allowed_root_indices: set[int] | None,
    ) -> chess.Move | None:
        """Argmax of the CACHED root policy prior over ``board``'s legal moves.

        ``None`` when no root eval has been cached (the failure happened before
        or inside ``_ensure_root_eval_cached``), when the cache belongs to a
        different position than ``board``, or nothing survives the
        ``searchmoves`` filter. Pure bookkeeping — no evaluator call, no tree.
        """
        logits = self._root_pol_logits
        if logits is None or self._root_pol_key != board.fen():
            return None
  # The cached logits are the RAW head output (compact lc0_1858 on the
  # production net); the C path converts them exactly here before indexing by
  # policy index, so use the same converter rather than indexing raw.
        row = np.asarray(
            _policy_logits_to_full(np.asarray(logits, dtype=np.float32), cfg=self._cfg),
            dtype=np.float32,
        ).reshape(-1)
        best_move: chess.Move | None = None
        best_logit = -np.inf
        for move in board.legal_moves:
            idx = int(move_to_index(move, board))
            if allowed_root_indices is not None and idx not in allowed_root_indices:
                continue
            if idx < 0 or idx >= row.size:
                continue
            value = float(row[idx])
            if value > best_logit:
                best_logit = value
                best_move = move
        return best_move

    def tree_root_bestmove(
        self, board: chess.Board, *, searchmoves: tuple[str, ...] = (),
    ) -> str | None:
        """The most-visited root move of the CURRENT tree when its root is
        ``board`` and that move has at least `_TREE_ANSWER_MIN_VISITS` visits,
        else ``None`` (the caller then prefers the previous search's choice or
        the prior over a near-unvisited tree). Ties go to the higher completed
        Q (the C tree keeps no per-child prior), then the lower action id.

        The root match is by FEN, which ignores repetition history: a tree
        reached through a different move order answers the same position. That
        is acceptable for an unsearched fallback move -- the engine re-checks
        legality, and history only changes which draws are claimable.
        On a root proven lost the visit leader is arbitrary, so the same
        proven-root choices as a finished search apply first, cheaply: a move
        that draws on the board when every searched move is proven lost (the
        drawing escape), else -- at any visit count -- the most-visited move
        after which the opponent has no mate in one, if there is one (the full
        longest-loss walk is too slow for an at-once answer). On a root proven
        won, a child proven lost for the opponent, at any visit count (the
        visit leader can be a move searched before the proof).
        Reads the tree only. Call only while no search runs on this worker."""
        tree, root_id = self._tree, self._root_id
        if tree is None or root_id is None or root_id < 0 or self._tree_fen != board.fen():
            return None
        allowed = _allowed_root_indices(board, searchmoves)
        try:
            actions, visits, qs = tree.get_children_q(int(root_id), 0.0)
        except Exception:
            return None
        try:
            escape = self._drawing_escape_action(board, allowed)
            if escape is not None:
                return index_to_move(int(escape), board).uci()
            root_status = int(tree.get_solved_status(int(root_id)))
        except Exception:
            root_status = 0
        lost_root = root_status == -1
        if root_status == 1:
            # Proven won: the visit leader can predate the proof; play a
            # child proven lost for the opponent (the most-visited one, ties
            # as below), as `_book_answer` does. At any visit count.
            won: tuple[int, float, int] | None = None
            for a, n, q in zip(actions.tolist(), visits.tolist(), qs.tolist(), strict=True):
                if allowed is not None and int(a) not in allowed:
                    continue
                child = int(tree.find_child(int(root_id), int(a)))
                if child < 0 or int(tree.get_solved_status(child)) != -1:
                    continue
                key = (int(n), float(q), -int(a))
                if won is None or key > won:
                    won = key
            if won is not None:
                return index_to_move(-won[2], board).uci()
        if lost_root:
            longest: tuple[int, int, float, int] | None = None
            for a, n, q in zip(actions.tolist(), visits.tolist(), qs.tolist(), strict=True):
                if allowed is not None and int(a) not in allowed:
                    continue
                after = board.copy(stack=False)
                after.push(index_to_move(int(a), after))
                key = (int(not _has_mate_in_one(after)), int(n), float(q), -int(a))
                if longest is None or key > longest:
                    longest = key
            if longest is not None:
                return index_to_move(-longest[3], board).uci()
        best: tuple[int, float, int] | None = None
        for a, n, q in zip(actions.tolist(), visits.tolist(), qs.tolist(), strict=True):
            if allowed is not None and int(a) not in allowed:
                continue
            key = (int(n), float(q), -int(a))
            if best is None or key > best:
                best = key
        if best is None or best[0] < _TREE_ANSWER_MIN_VISITS:
            return None
        return index_to_move(-best[2], board).uci()

    def _drawing_escape_action(
        self, board: chess.Board, allowed_root_indices: set[int] | None,
    ) -> int | None:
        """A drawing move to play instead of a proven loss, or None.

        When the network thinks the root is winning, every search path prunes
        root moves that draw at once (classic `gumbel_c`, root-parallel
        `prepare_root`). If every move that WAS searched is then proven lost,
        the root is lost on the tree (classic, pool) or drawn only through the
        pruned draw (root-parallel), and the search would play a losing move.
        Only a move that ends the game drawn on the board counts
        (`root_forced_draw_actions`), not one the opponent may merely claim.

        The classic runner makes the same choice itself, before any proof,
        when every move it searched scored below 0 (`gumbel_c` pruned-draw
        fallback): its survivor is then a pruned draw that is not a tree child,
        which `_emitted_action` cannot select, so it is honoured here."""
        tree, root_id = self._tree, self._root_id
        if tree is None or root_id is None:
            return None
        # getattr: tree-only workers built without __init__ (the tests' and
        # tools' bare instances) have no classic survivor.
        gi = getattr(self, "_last_gumbel_action_idx", None)
        if (
            gi is not None
            and tree.find_child(root_id, int(gi)) == -1
            and (allowed_root_indices is None or int(gi) in allowed_root_indices)
            and root_forced_draw_actions(board, [int(gi)])
        ):
            return int(gi)
        status = int(tree.get_solved_status(root_id))
        if status not in (-1, 2):
            return None
        children, _ = tree.get_children_visits(root_id)
        child_status = [
            int(tree.get_solved_status(tree.find_child(root_id, int(a))))
            for a in children.tolist()
        ]
        if status == 2 and any(cs == 2 for cs in child_status):
            return None  # a searched move draws: normal proof-preserving choice
        if any(cs != 1 for cs in child_status):
            return None  # a searched move is not proven lost
        legal = [int(move_to_index(m, board)) for m in board.legal_moves]
        if allowed_root_indices is not None:
            legal = [a for a in legal if a in allowed_root_indices]
        draws = root_forced_draw_actions(board, legal)
        return draws[0] if draws else None

    def _longest_proven_loss(
        self, board: chess.Board, actions: np.ndarray, visits: np.ndarray, chosen: int,
    ) -> int:
        """On a proven-lost root, the move that delays mate longest.

        Every child is proven lost, so the visit leader / halving survivor is
        arbitrary and can be the fastest loss (mated in 1 where another move
        survives longer). Each child is ranked by how many moves it is mated
        in: exactly 1 when the opponent has a mate in one on the board after
        it (checked first, a board fact that needs no tree); else the proven
        line's distance, measured by a mate walk with its own fair share of
        the node budget (`_MATE_WALK_NODE_LIMIT` over the children, so one
        child's large proof cannot leave the later ones unmeasured). A walk
        that runs out counts as mated in 2 -- all that is known, since mate in
        one was ruled out -- and ranks just above a measured mate in 2. A
        child whose proof has no mate distance (a tablebase loss, a proof the
        walk cannot measure) ranks first. Ties keep ``chosen``, then visits."""
        tree, root_id = self._tree, self._root_id
        if (tree is None or root_id is None or actions.size < 2 or chosen < 0
                or int(tree.get_solved_status(root_id)) != -1):
            return chosen
        share = max(1, _MATE_WALK_NODE_LIMIT // int(actions.size))
        walk = _MateWalk(share)  # the memo is shared: it holds finished answers only
        best_key: tuple[float, int, int, int] | None = None
        best = chosen
        for action, n in zip(actions.tolist(), visits.tolist(), strict=True):
            after = board.copy(stack=False)
            after.push(index_to_move(int(action), after))
            exhausted = 0
            if _has_mate_in_one(after):
                moves = 1.0
            else:
                walk.visits, walk.exhausted = 0, False
                mate = _proven_line_mate(tree, root_id, board, int(action), walk)
                if walk.exhausted:
                    moves, exhausted = 2.0, 1
                else:
                    moves = float("inf") if mate is None else float(abs(mate))
            key = (moves, exhausted, int(int(action) == chosen), int(n))
            if best_key is None or key > best_key:
                best_key, best = key, int(action)
        return best
