"""Opt-in finite selfplay TB ownership, history and outcome witnesses.

This board is for rules decisions and SF transport. It deliberately does not
replace SelfplayState.replay_board or change its encoding-history contract.
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict

import chess
import chess.syzygy

from chess_anti_engine.utils.claimable_outcome import outcome_claim_draw, outcome_for_rule, validate_draw_rule
from chess_anti_engine.tablebase import (
    MatchTablebaseError,
    WdlDtzTablebase,
    _dtz_of_played_move,
    _rule50_dtz_key,
    get_c_label_tablebase,
    open_strict_match_tablebase,
    rule50_match_status,
    rule50_match_status_given,
)

if TYPE_CHECKING:
    from chess_anti_engine.encoding._lc0_ext import CBoard
    from chess_anti_engine.tb.label_tables import LabelTablebase
    from .config import GameConfig

_log = logging.getLogger(__name__)


class _HistoryState(Protocol):
    """Only the read-only history/config surface needed by these helpers."""

    @property
    def starting_boards(self) -> Sequence[chess.Board] | None: ...

    @property
    def move_idx_history(self) -> Sequence[Sequence[int]]: ...

    @property
    def cboards(self) -> Sequence[CBoard]: ...

    @property
    def game(self) -> GameConfig: ...


@dataclass(frozen=True)
class TablebaseWitness:
    mode: str
    origin: str
    root_fen: str
    moves: tuple[str, ...]
    final_fen: str
    move_offset: int
    turn: bool
    halfmove_clock: int
    wdl: int | None
    dtz: int | None
    status: int | None
    result: str
    max_pieces: int
    asset_inventory_sha256: str
    # Inventory identity is names/stat metadata, not a claim of byte hashing.
    asset_identity_scope: str = "resolved-file-path,size,mtime_ns;not-content-hash"


@dataclass
class _HistoryReplay:
    """One slot's replayed game, extended in place as the game grows.

    ``start`` is the exact starting-board OBJECT the replay began from, with
    the length and FEN it had then; ``actions`` the played action ids already
    pushed onto ``board`` (``ucis`` the same moves as UCI strings, ``root_fen``
    the replay's root). Reuse requires all of them to still describe the slot,
    so a recycled slot (new starting board), a resumed game or any rewritten
    history rebuilds from scratch. ``verified`` is the (action count, native
    FEN) pair the last native-board comparison passed for: the comparison is
    skipped only while both are unchanged, i.e. when it would compare the same
    two strings again.
    """

    start: chess.Board
    start_plies: int
    start_fen: str
    actions: list[int]
    board: chess.Board
    root_fen: str
    ucis: list[str]
    verified: tuple[int, str] | None = None


def _push_checked_actions(board: chess.Board, actions: Sequence[int]) -> None:
    from chess_anti_engine.moves import index_to_move

    for action in actions:
        move = index_to_move(int(action), board)
        if move not in board.legal_moves:
            raise ValueError("strict selfplay has an illegal played action")
        board.push(move)


def _reusable_replay(
    entry: _HistoryReplay | None, start: chess.Board, history: Sequence[int],
) -> _HistoryReplay | None:
    if entry is None:
        return None
    n = len(entry.actions)
    if (entry.start is not start or entry.start_plies != len(start.move_stack)
            or len(history) < n or list(history[:n]) != entry.actions
            or entry.start_fen != start.fen()):
        return None
    return entry


def full_history_board(state: _HistoryState, slot: int) -> chess.Board:
    """The slot's original opening plus every played action, legality-checked.

    Returns a fresh board the caller may mutate."""
    return _replayed_history(state, slot).board.copy(stack=True)


def replayed_history_board(state: _HistoryState, slot: int) -> chess.Board:
    """``full_history_board`` without the defensive copy, for READ-ONLY use.

    The board is the slot's cached replay: a caller that pushes, pops without
    restoring, or keeps it past the slot's next move corrupts later answers.
    python-chess's claim checks (which pop and restore) are fine.
    """
    return _replayed_history(state, slot).board


def _replayed_history(state: _HistoryState, slot: int) -> _HistoryReplay:
    """The checked replay behind ``full_history_board``; its board is READ-ONLY.

    When ``state`` carries a
    ``full_history_cache`` (``SelfplayState`` does) the replay is incremental:
    only actions appended since the previous call are decoded, checked and
    pushed, instead of re-validating the whole game on every step. The
    O(plies) full replay ran several times per slot per step in strict
    selfplay (TB adjudication, every SF label submit, finalize), i.e. O(plies^2)
    python-chess legal-move generation per game -- a third of the main
    thread's wall in a CPU profile of the collector shape. Checks are
    unchanged: each action is legality-checked once against the identical
    prefix position, and the native-board FEN comparison runs whenever the
    action count or the native board's FEN differs from the last verified pair.

    Contract: ``state.starting_boards[slot]`` is REPLACED (a new object) when a
    slot starts a new game, never mutated in place. Reuse is keyed on that
    object's identity, ply count, FEN and the action-history prefix; the FEN
    check is a backstop for an in-place mutation, not a licence for one.
    """
    if state.starting_boards is None:
        raise ValueError("strict selfplay requires the original opening history")
    start = state.starting_boards[slot]
    history = state.move_idx_history[slot]
    cache: dict[int, _HistoryReplay] | None = getattr(state, "full_history_cache", None)
    entry = _reusable_replay(cache.get(slot) if cache is not None else None, start, history)
    if entry is None:
        board = start.copy(stack=True)
        if not board.is_valid() or not board.root().is_valid():
            raise ValueError("strict selfplay requires a valid original opening")
        entry = _HistoryReplay(start=start, start_plies=len(start.move_stack),
                               start_fen=start.fen(), actions=[], board=board,
                               root_fen=board.root().fen(),
                               ucis=[move.uci() for move in board.move_stack])
    if cache is not None:
        # Dropped while extending: a failed check leaves the board part-pushed.
        cache.pop(slot, None)
    new_actions = [int(a) for a in history[len(entry.actions):]]
    _push_checked_actions(entry.board, new_actions)
    entry.actions.extend(new_actions)
    entry.ucis.extend(move.uci() for move in entry.board.move_stack[len(entry.ucis):])
    native_fen = state.cboards[slot].fen()
    if entry.verified != (len(entry.actions), native_fen):
        if entry.board.fen() != chess.Board(native_fen).fen():
            raise ValueError("strict selfplay history/native position or clocks disagree")
        entry.verified = (len(entry.actions), native_fen)
    if cache is not None:
        cache[slot] = entry
    return entry


class SfHistoryKwargs(TypedDict, total=False):
    root_fen: str
    root_moves: tuple[str, ...]


def sf_history_kwargs(state: _HistoryState, slot: int) -> SfHistoryKwargs:
    if getattr(state.game, "syzygy_outcome_mode", "theoretical_wdl") != "rule50_match_v1":
        return {}
    entry = _replayed_history(state, slot)
    return {"root_fen": entry.root_fen, "root_moves": tuple(entry.ucis)}


class StrictSelfplayTablebase:
    """One owned, no-eviction handle per finite call, never a global cache.

    ``tablebase`` (python-chess) is the owned handle: the inventory below is
    read from it, and the in-search probe falls back to it. The probes here
    (:attr:`prober`) read the path's C label handle (``c_tables``, vendored
    Fathom; ``tb/label_tables``) while that is on the C prober: python-chess's
    ``probe_wdl`` / ``probe_dtz`` contract with python-chess's answers, without
    python-chess's per-table set-up or per-probe cost. A path the C prober
    cannot serve exactly probes ``tablebase``, as before. (Should another
    loader replace the process's C set mid-call, the one probe that sees it is
    answered by python-chess's shared reader, later ones by ``tablebase``.)

    ``c_prober=False`` keeps every probe on the owned python-chess handle: the
    verifier (``verified_outcome.VerifiedOutcomeVerifier``) checks the
    producer with an independent reader, so a C-prober defect cannot pass
    both."""

    c_tables: LabelTablebase | None = None

    def __init__(self, path: str, *, c_prober: bool = True):
        self.tablebase = open_strict_match_tablebase(path, max_pieces=6)
        self._closed = False
        try:
            # Capacity alone is insufficient for the strict 3–6-man contract.
            expected = set(chess.syzygy.tablenames(piece_count=6))
            for kind, tables in (("WDL", self.tablebase.wdl), ("DTZ", self.tablebase.dtz)):
                present = {chess.syzygy.normalize_tablename(name) for name in tables}
                missing = expected - present
                if missing:
                    raise MatchTablebaseError(f"strict selfplay missing {kind} materials: {sorted(missing)}")
            inventory = []
            for tables in (self.tablebase.wdl, self.tablebase.dtz):
                for table_path in sorted({str(Path(table.path).resolve()) for table in tables.values()}):
                    stat = Path(table_path).stat()
                    inventory.append((table_path, stat.st_size, stat.st_mtime_ns))
            self.asset_inventory_sha256 = hashlib.sha256(
                json.dumps(inventory, separators=(",", ":")).encode()
            ).hexdigest()
            self.c_tables, why_not = (get_c_label_tablebase(path) if c_prober
                                      else (None, "c_prober=False (an independent reader)"))
            if self.c_tables is not None:
                _log.info("strict adjudication and policy probes read %r through the C prober (Fathom)", path)
            else:
                # A deliberate choice is not a degradation; a C prober that cannot serve is.
                _log.log(logging.WARNING if c_prober else logging.INFO,
                         "strict adjudication and policy probes read %r through python-chess: %s",
                         path, why_not)
        except BaseException:
            self.close()
            raise

    @property
    def prober(self) -> WdlDtzTablebase:
        """The C label handle while it is on the C prober, else ``tablebase``."""
        c_tables = self.c_tables
        if c_tables is not None and c_tables.backend == "fathom":
            return c_tables
        return self.tablebase

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.tablebase.close()

    def _natural_and_status(self, board: chess.Board, draw_rule: str) -> tuple[chess.Outcome | None, int | None]:
        # The game-end rule decides "natural"; the TB status is computed only
        # when the game is not over under that rule (#1604).
        natural = outcome_for_rule(board, validate_draw_rule(draw_rule))
        return natural, rule50_match_status_given(board, self.prober, natural, max_pieces=6)

    def resolve_if_decided(self, board: chess.Board, *, move_offset: int,
                           draw_rule: str) -> TablebaseWitness | None:
        """``resolve`` when its result would not be ``"*"``, else None.

        The per-step adjudication scan asks this of every live game and keeps
        only decided witnesses; building the full witness (root FEN, every
        move as UCI) for the undecided majority was pure overhead. A witness
        is unresolved exactly when there is no natural outcome and no rule-50
        status, which is all this computes first. ``board`` is only read (the
        claim checks pop and restore it); the witness is built from a copy.
        """
        natural, status = self._natural_and_status(board, draw_rule)
        if natural is None and status is None:
            return None
        return self.resolve(board.copy(stack=True), move_offset=move_offset, draw_rule=draw_rule)

    def resolve(self, board: chess.Board, *, move_offset: int, draw_rule: str) -> TablebaseWitness:
        """The game's state under ``draw_rule`` (``claimable`` / ``threefold``;
        required, so no caller decides the game-end rule by omission)."""
        natural, status = self._natural_and_status(board, draw_rule)
        wdl = dtz = None
        if natural is not None:
            origin, result = "NATURAL", natural.result()
        else:
            eligible = chess.popcount(board.occupied) <= 6 and not board.castling_rights
            if eligible:
                # The shared primitive validated both probes. Retain raw values
                # in the witness as well as the conservative resolved status.
                wdl = int(self.prober.probe_wdl(board))
                dtz = int(self.prober.probe_dtz(board))
            if status is None:
                origin, result = "UNRESOLVED", "*"
            elif status == 2:
                origin, result = "TB_ADJUDICATED", "1/2-1/2"
            else:
                white_wins = (status == 1) == board.turn
                origin, result = "TB_ADJUDICATED", "1-0" if white_wins else "0-1"
        return TablebaseWitness(
            mode="rule50_match_v1", origin=origin,
            root_fen=board.root().fen(), moves=tuple(m.uci() for m in board.move_stack),
            final_fen=board.fen(), move_offset=move_offset, turn=board.turn,
            halfmove_clock=board.halfmove_clock, wdl=wdl, dtz=dtz,
            status=status, result=result, max_pieces=6,
            asset_inventory_sha256=self.asset_inventory_sha256,
        )

    def policy_move(self, board: chess.Board) -> chess.Move | None:
        """Strict policy-only DTZ ranking, abstaining on history-ambiguous roots/children.

        Probe every legal child before abstaining, so missing covered material
        cannot masquerade as an ordinary conservative abstention.

        Independent of the game-end ``draw_rule``: a position where a threefold
        is one move away is history-ambiguous for a DTZ ranking under either
        rule (under ``threefold`` the side that wants the draw simply plays the
        repeating move), so the policy target abstains there in both.
        """
        if outcome_claim_draw(board) is not None:
            return None
        if chess.popcount(board.occupied) > 6 or board.castling_rights:
            return None
        prober = self.prober
        status = rule50_match_status(board, prober, max_pieces=6)
        candidates: list[tuple[tuple[int, int, int], chess.Move]] = []
        unresolved = status is None
        for move in list(board.legal_moves):
            child = board.copy(stack=True)
            child.push(move)
            child_status = rule50_match_status(child, prober, max_pieces=6)
            if child_status is None:
                unresolved = True
                continue
            try:
                dtz = _dtz_of_played_move(child, prober)
            except (KeyError, IndexError, chess.syzygy.MissingTableError) as exc:
                raise MatchTablebaseError("missing strict policy child") from exc
            rank = 0 if child_status == 2 else -child_status
            counter = 0 if child.halfmove_clock == 0 or child.is_checkmate() else board.halfmove_clock
            candidates.append(((rank, *_rule50_dtz_key(dtz, counter)), move))
        if unresolved or not candidates:
            return None
        return max(candidates, key=lambda item: item[0])[1]


def validate_stockfish_contract(stockfish: object, path: str) -> None:
    """The actual instance, including every pooled replacement, must be explicit."""
    if (getattr(stockfish, "syzygy_path", None) != path
            or getattr(stockfish, "syzygy_50_move_rule", None) is not True
            or getattr(stockfish, "syzygy_probe_limit", None) != 6):
        raise ValueError("strict selfplay requires explicit SF full TB path, rule50=true, probe_limit=6")
    # Pool construction synchronously capability-checks all engines. The single
    # engine sets this flag only after its requested options' ready barrier.
    engines = getattr(stockfish, "_engines", (stockfish,))
    if not engines or any(not getattr(engine, "syzygy_ready_after_requests", False) for engine in engines):
        raise ValueError("strict selfplay SF capability/readiness contract was not realized")
