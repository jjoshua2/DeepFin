"""The resign check's "do the strict rules already end this game?" question
(``network_turn._decided_by_rule``) answers exactly as before it took the
strict scan's native shortcuts: ``resolve_if_decided`` on the full
python-chess history, ``is not None``.

Real games (``tests/data/strict_resign_real_games.json``: selfplay games of
every resolution kind) are played side by side in one state's slots, so a
slot mix-up shows; synthetic walks add the claimable-only answers (a
threefold claim by a move, a fifty-move claim at a clock of 99) the real
games, collected under ``threefold``, rarely reach. Tables are a consistent
hashed WDL/DTZ pair, so every <= 6-man position is decided by them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import chess
import chess.syzygy
import pytest

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.moves import index_to_move, move_to_index
from chess_anti_engine.selfplay import network_turn
from chess_anti_engine.selfplay.config import GameConfig
from chess_anti_engine.selfplay.strict_tb import StrictSelfplayTablebase

FIXTURE = Path(__file__).parent / "data" / "strict_resign_real_games.json"
RULES = ("threefold", "claimable")


class HashedTables:
    """A consistent WDL/DTZ pair per position, hashed from its FEN."""

    def __init__(self) -> None:
        self.wdl: dict[str, object] = {}
        self.dtz: dict[str, object] = {}

    @staticmethod
    def _h(board: chess.Board) -> int:
        return int.from_bytes(hashlib.sha256(board.fen().encode()).digest()[:4], "little")

    def probe_wdl(self, board: chess.Board) -> int:
        return self._h(board) % 5 - 2

    def probe_dtz(self, board: chess.Board) -> int:
        h = self._h(board)
        wdl = h % 5 - 2
        if wdl == 0:
            return 0
        magnitude = 1 + (h >> 8) % 100 + (100 if abs(wdl) == 1 else 0)
        return magnitude if wdl > 0 else -magnitude

    def close(self) -> None:
        pass


def _owner() -> StrictSelfplayTablebase:
    owner = object.__new__(StrictSelfplayTablebase)
    owner.tablebase = cast(chess.syzygy.Tablebase, cast(object, HashedTables()))
    owner._closed = False
    owner.asset_inventory_sha256 = "b" * 64
    return owner


def _game(rule: str) -> GameConfig:
    return GameConfig(
        syzygy_outcome_mode="rule50_match_v1", syzygy_path="synthetic-full-pair", draw_rule=rule,
        syzygy_in_search=True, syzygy_adjudicate=True, syzygy_adjudicate_fraction=1.0,
        syzygy_rescore_policy=True,
    )


def _start(line: str) -> chess.Board:
    fen, _, moves = line.partition(" | ")
    board = chess.Board(fen)
    for uci in moves.split():
        board.push_uci(uci)
    return board


def _play_side_by_side(starts: list[chess.Board], games: list[list[int]]) -> tuple[int, int]:
    """Advance every slot one ply per step; after each step ask every slot under
    both rules. Returns (questions, decided answers)."""
    owner = _owner()
    refs = [start.copy(stack=True) for start in starts]
    natives = [CBoard.from_board(start) for start in starts]
    histories: list[list[int]] = [[] for _ in starts]
    state = cast(Any, SimpleNamespace(
        starting_boards=list(starts), cboards=natives, move_idx_history=histories,
        strict_tb=owner, full_history_cache={}, game=_game("threefold"),
    ))
    asked = decided = 0
    for ply in range(max(len(g) for g in games) + 1):
        for rule in RULES:
            state.game = _game(rule)
            for slot, ref in enumerate(refs):
                old = owner.resolve_if_decided(ref, move_offset=len(histories[slot]), draw_rule=rule) is not None
                assert network_turn._decided_by_rule(state, slot) is old, (
                    rule, slot, ref.fen(), [m.uci() for m in ref.move_stack[-12:]])
                asked += 1
                decided += old
        for slot, actions in enumerate(games):
            if ply < len(actions):
                move = index_to_move(actions[ply], refs[slot])
                assert move in refs[slot].legal_moves
                refs[slot].push(move)
                natives[slot].push_index(actions[ply])
                histories[slot].append(actions[ply])
    return asked, decided


def test_real_games_side_by_side_answer_as_before() -> None:
    doc = json.loads(FIXTURE.read_text())
    games = doc["games"]
    assert len({(g["resolution"], g["result"]) for g in games}) == 8  # every resolution kind is present
    starts = [_start(g["start"]) for g in games]
    asked, decided = _play_side_by_side(starts, [g["actions"] for g in games])
    for start, game in zip(starts, games):
        board = start.copy(stack=True)
        for action in game["actions"]:
            board.push(index_to_move(action, board))
        assert board.fen() == game["final_fen"]
    assert asked > 2000
    assert decided > 0  # the tablebase-adjudicated and natural endings are asked too


def _scripted(fen: str, ucis: list[str]) -> tuple[chess.Board, list[int]]:
    start = chess.Board(fen)
    board = start.copy(stack=True)
    actions = []
    for uci in ucis:
        move = chess.Move.from_uci(uci)
        assert move in board.legal_moves, (board.fen(), uci)
        actions.append(move_to_index(move, board))
        board.push(move)
    return start, actions


SHUFFLE = ["g1f3", "g8f6", "f3g1", "f6g8"] * 2 + ["g1f3"]


@pytest.mark.parametrize(("fen", "ucis"), [
    # Knight shuffles: a threefold claim by a move (claimable) comes a ply before the threefold.
    (chess.STARTING_FEN, SHUFFLE),
    # A clock of 98 with 8 men: the fifty-move claim at 99 is claimable-only.
    ("r3k2r/8/8/8/8/8/8/R3K2R w - - 98 80", ["a1a2", "a8a7", "a2a1"]),
    # 7 men with a castling right, castled, then captured down into the tables.
    ("4k3/7p/8/3n4/8/8/1P1P4/R3K3 w Q - 0 40", ["e1c1", "d5c3", "d2c3", "h7h6", "c1b1"]),
], ids=["shuffle", "clock99", "into_tables"])
def test_rule_edges_answer_as_before(fen: str, ucis: list[str]) -> None:
    start, actions = _scripted(fen, ucis)
    asked, _ = _play_side_by_side([start], [actions])
    assert asked == 2 * (len(ucis) + 1)


def _quiet_walk(fen: str, plies: int) -> list[str]:
    """Deterministic quiet moves to positions not seen before: the clock climbs
    with a full, repetition-free history, so the native shortcut holds every
    position until the clock reaches 99."""
    board = chess.Board(fen)
    seen = {board._transposition_key()}
    ucis = []
    for _ in range(plies):
        for move in sorted(board.legal_moves, key=lambda m: m.uci()):
            if board.is_zeroing(move):
                continue
            board.push(move)
            fresh = board._transposition_key() not in seen
            if fresh:
                break
            board.pop()
        else:
            raise AssertionError("the walk ran out of fresh quiet moves")
        seen.add(board._transposition_key())
        ucis.append(move.uci())
    return ucis


def test_a_clock_of_99_reached_with_full_history_answers_as_before() -> None:
    fen = "r3k3/p7/8/8/8/8/P7/R3K2R w - - 0 1"  # 7 men: never in the tables
    ucis = _quiet_walk(fen, 100)
    start, actions = _scripted(fen, ucis)
    _play_side_by_side([start], [actions])
    board = start.copy(stack=True)
    for uci in ucis[:99]:
        board.push_uci(uci)
    assert board.halfmove_clock == 99
    assert board.can_claim_fifty_moves()  # decided under claimable, not under threefold
    assert not board.can_claim_threefold_repetition()


def test_the_claimable_rule_reaches_the_question() -> None:
    """The edges above answer differently under the two rules at some ply, so a
    resign check that ignores the configured rule cannot pass them."""
    owner = _owner()
    start, actions = _scripted(chess.STARTING_FEN, SHUFFLE)
    board = start.copy(stack=True)
    differs = 0
    for action in actions:
        board.push(index_to_move(action, board))
        answers = {rule: owner.resolve_if_decided(board, move_offset=0, draw_rule=rule) is not None
                   for rule in RULES}
        differs += answers["threefold"] != answers["claimable"]
    assert differs > 0
