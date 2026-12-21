"""The strict per-step scan's native shortcuts give the python-chess scan's answers.

``strict_tb.scan_decided_witness`` (the scan ``manager._tb_adjudicate_active_games``
runs over every live game, every step) recognises most undecided positions on the
native board and compares the replay with the native board field by field. These
tests walk many games position by position -- seeded random play biased towards
repetitions, plus edge cases (stalemate and mate with many men, insufficient
material with seven men, clocks crossing 99/100, legal and pinned en passant,
castling rights lost by king and rook moves, an opening stack) -- and compare every
answer, under both draw rules, with the original algorithm: an incrementally
legality-checked python-chess replay, the normalising FEN comparison, then
``resolve_if_decided``. Tables are synthetic (a WDL/DTZ pair hashed from the FEN),
so no table files are needed.
"""
from __future__ import annotations

import hashlib
import random
from types import SimpleNamespace
from typing import Any, cast

import chess
import chess.syzygy
import pytest

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.moves import index_to_move, move_to_index
from chess_anti_engine.selfplay import strict_tb
from chess_anti_engine.selfplay.config import GameConfig
from chess_anti_engine.selfplay.strict_tb import StrictSelfplayTablebase, scan_decided_witness

GAME = GameConfig(
    syzygy_outcome_mode="rule50_match_v1", syzygy_path="synthetic-full-pair",
    syzygy_in_search=True, syzygy_adjudicate=True,
    syzygy_adjudicate_fraction=1.0, syzygy_rescore_policy=True,
)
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


def _reference(board: chess.Board, native: CBoard, owner: StrictSelfplayTablebase, offset: int,
               rule: str) -> object:
    """The scan before the native shortcuts: FEN comparison, then python-chess."""
    if board.fen() != chess.Board(native.fen()).fen():
        return "disagree"
    return owner.resolve_if_decided(board, move_offset=offset, draw_rule=rule)


def _fast(state: Any, owner: StrictSelfplayTablebase, rule: str) -> object:
    try:
        return scan_decided_witness(state, 0, owner, draw_rule=rule)
    except ValueError as exc:
        if "disagree" not in str(exc):
            raise
        state.full_history_cache.clear()
        return "disagree"


def _pick(rng: random.Random, board: chess.Board, repeat_bias: float) -> chess.Move:
    legal = list(board.legal_moves)
    if repeat_bias < 0:  # quiet moves to positions not seen since the last zeroing move
        seen = {board._transposition_key()}
        probe = board.copy(stack=True)
        while probe.move_stack and not probe.is_zeroing(probe.move_stack[-1]):
            probe.pop()
            seen.add(probe._transposition_key())
        fresh = []
        for move in legal:
            if board.is_zeroing(move):
                continue
            board.push(move)
            if board._transposition_key() not in seen:
                fresh.append(move)
            board.pop()
        return rng.choice(fresh or legal)
    if len(board.move_stack) >= 2 and rng.random() < repeat_bias:
        back = board.move_stack[-2]
        undo = chess.Move(back.to_square, back.from_square)
        if undo in legal:
            return undo
    quiet = [m for m in legal if not board.is_zeroing(m)]
    if quiet and rng.random() < repeat_bias:
        return rng.choice(quiet)
    return rng.choice(legal)


class Counts:
    def __init__(self) -> None:
        self.positions = 0
        self.native = 0
        self.decided = 0
        self.disagree = 0


def _walk(start: chess.Board, rng: random.Random, *, plies: int, repeat_bias: float, counts: Counts,
          scripted: tuple[str, ...] = (), corrupt: float = 0.0) -> None:
    owner = _owner()
    native = CBoard.from_board(start)
    reference = start.copy(stack=True)
    actions: list[int] = []
    state = cast(Any, SimpleNamespace(
        starting_boards=[start], cboards=[native], move_idx_history=[actions],
        game=GAME, full_history_cache={},
    ))
    for ply in range(plies + 1):
        shown = native
        if corrupt and rng.random() < corrupt:
            shown = _corrupted(native, rng)
        state.cboards[0] = shown
        want: object = None
        for rule in RULES:
            want = _reference(reference, shown, owner, len(actions), rule)
            got = _fast(state, owner, rule)
            assert got == want, (rule, reference.fen(), shown.fen(), [m.uci() for m in reference.move_stack])
        counts.positions += 1
        counts.decided += want not in (None, "disagree")
        counts.disagree += want == "disagree"
        counts.native += (want != "disagree" and strict_tb._native_certainly_undecided(native, max_pieces=strict_tb.STRICT_MAX_PIECES))
        if ply == plies or not any(reference.generate_legal_moves()):
            return
        if ply < len(scripted):
            move = reference.parse_uci(scripted[ply])
        else:
            move = _pick(rng, reference, repeat_bias)
        action = move_to_index(move, reference)
        assert index_to_move(action, reference) == move
        actions.append(action)
        reference.push(move)
        native.push_index(action)


def _corrupted(native: CBoard, rng: random.Random) -> CBoard:
    """The native board with one field changed: some changes the FEN shows, some it does not."""
    fields = {"pawns": native.pawns, "knights": native.knights, "bishops": native.bishops,
              "rooks": native.rooks, "queens": native.queens, "kings": native.kings,
              "occ_white": native.occ_white, "occ_black": native.occ_black, "turn": int(native.turn),
              "castling": native.castling, "ep_square": -1 if native.ep_square is None else native.ep_square,
              "halfmove_clock": native.halfmove_clock, "ply": native.ply}
    which = rng.choice(["clock", "ply", "castling", "ep", "ep_none"])
    if which == "clock":
        fields["halfmove_clock"] += 1
    elif which == "ply":
        fields["ply"] += 2
    elif which == "castling":
        fields["castling"] ^= 1 << rng.randrange(4)
    elif which == "ep":
        # An ep square behind a pawn that just could have double-pushed, which
        # the FEN prints only if a capture there is available.
        fields["ep_square"] = rng.choice([16, 17, 18, 19, 20, 21, 22, 23, 40, 41, 42, 43, 44, 45, 46, 47])
    else:
        fields["ep_square"] = -1
    order = ("pawns", "knights", "bishops", "rooks", "queens", "kings", "occ_white", "occ_black", "turn",
             "castling", "ep_square", "halfmove_clock", "ply")
    return CBoard.from_raw(*(fields[name] for name in order))


def _board(fen: str, moves: tuple[str, ...] = (), *, chess960: bool = False) -> chess.Board:
    board = chess.Board(fen, chess960=chess960)
    for uci in moves:
        board.push_uci(uci)
    return board


EDGE_STARTS = [
    # (start, scripted moves, random plies)
    (_board(chess.STARTING_FEN), ("f2f3", "e7e5", "g2g4", "d8h4"), 0),          # mate with 32 men
    (_board(chess.STARTING_FEN, ("e2e4", "e7e5", "g1f3", "b8c6")),            # opening stack, knight shuffles
     ("f3g1", "c6b8", "g1f3", "b8c6", "f3g1", "c6b8", "g1f3", "b8c6"), 40),
    (_board("k7/P7/K7/8/6p1/6Pp/7P/8 b - - 0 1"), (), 0),                     # stalemate, 7 men
    (_board("4k3/8/1b1b4/8/8/8/1B1B1B2/4K3 w - - 0 1"), (), 30),              # insufficient, 7 men
    (_board("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 90 40"),  # clock crosses 99/100
     ("e1f1", "e8f8", "f1e1", "f8e8", "h1g1", "a8b8"), 30),
    (_board("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 96 40"),  # clock 99, no repeat
     ("a1b1", "a8b8", "b1c1", "b8c8"), 0),
    (_board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"),  # legal ep
     ("e5f6", "g8f6"), 30),
    (_board("8/1p4p1/8/K2pP2r/8/8/1P4P1/7k w - d6 0 1"), (), 30),             # pinned (pseudo-only) ep
    (_board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),                          # rights lost by rook capture
     ("a1a8", "e8e7", "a8a1", "h8h1", "e1d2"), 30),
    (_board("8/8/4k3/8/2R5/8/4P3/4K3 w - - 0 1"), (), 30),                    # few men: tablebase status
    (_board("8/2p5/3k4/8/2R5/2N5/4P3/4K3 w - - 0 1"), (), 30),                # seven men around the boundary
]


@pytest.mark.parametrize("case", range(len(EDGE_STARTS)))
def test_native_scan_equals_python_scan_on_edge_cases(case):
    start, scripted, plies = EDGE_STARTS[case]
    counts = Counts()
    for seed in range(6):
        _walk(start.copy(stack=True), random.Random(1000 * case + seed), plies=len(scripted) + plies,
              repeat_bias=0.7, counts=counts, scripted=scripted)
    assert counts.positions > 0


def test_native_scan_equals_python_scan_on_random_games():
    counts = Counts()
    rng = random.Random(20261221)
    for game in range(45):
        opening = tuple(rng.choice(["e2e4 e7e5", "d2d4 d7d5", "g1f3 g8f6", "c2c4 e7e5", ""]).split())
        _walk(_board(chess.STARTING_FEN, opening), random.Random(game), plies=140,
              repeat_bias=(0.0, 0.5, 0.85)[game % 3], counts=counts)
    # Not vacuous: both branches ran on many positions, and some were decided.
    assert counts.positions > 5_000
    assert counts.native > counts.positions // 4
    assert counts.positions - counts.native > counts.positions // 10
    assert counts.decided > 300


def test_native_scan_refuses_exactly_where_the_fen_comparison_does():
    counts = Counts()
    for game in range(16):
        _walk(_board(chess.STARTING_FEN), random.Random(500 + game), plies=60, repeat_bias=0.5,
              counts=counts, corrupt=0.3)
    assert counts.disagree > 50
    assert counts.positions - counts.disagree > 400


@pytest.mark.parametrize("seed", range(3))
def test_a_clock_of_99_reached_without_a_repeat(seed):
    # A native board knows its whole reversible run only from a zeroing move on,
    # so the clock must climb to 99 in play: quiet, never-repeating moves.
    start = _board("rnbqkbnr/8/8/pppppppp/PPPPPPPP/8/8/RNBQKBNR w KQkq - 0 1")
    counts = Counts()
    _walk(start, random.Random(seed), plies=101, repeat_bias=-1, counts=counts)
    assert counts.positions == 102
    assert counts.native >= 95  # every position below clock 99 took the shortcut


LEGAL_EP = "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"
NO_EP = "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3"


@pytest.mark.parametrize(("python_fen", "native_fen", "refused"), [
    (LEGAL_EP, LEGAL_EP, False),
    (LEGAL_EP, NO_EP, True),                                       # native lost a legal ep square
    (NO_EP, LEGAL_EP, True),                                       # native gained a capturable one
    (chess.STARTING_FEN, chess.STARTING_FEN.replace(" - ", " e6 "), False),  # not capturable: not printed
    (LEGAL_EP, LEGAL_EP.replace(" 0 3", " 1 3"), True),            # clock
    (LEGAL_EP, LEGAL_EP.replace(" 0 3", " 0 4"), True),            # fullmove number
    (LEGAL_EP, LEGAL_EP.replace("KQkq", "Qkq"), True),             # castling right
])
def test_native_fields_the_fen_prints_are_compared(python_fen, native_fen, refused):
    start = _board(python_fen)
    native = CBoard.from_board(_board(native_fen))
    state = cast(Any, SimpleNamespace(starting_boards=[start], cboards=[native], move_idx_history=[[]],
                                      game=GAME, full_history_cache={}))
    owner = _owner()
    assert (_reference(start, native, owner, 0, "threefold") == "disagree") is refused
    assert (_fast(state, owner, "threefold") == "disagree") is refused


def test_a_chess960_replay_takes_no_native_shortcut():
    # King on b1 with rights on both corner rooks: python-chess prints KQ, the
    # re-parsed native FEN (standard chess) drops both. The FEN comparison
    # refuses; a field comparison alone would not.
    start = _board("4k3/pppppppp/8/8/8/8/PPPPPPPP/RK5R w KQ - 0 1", chess960=True)
    native = CBoard.from_board(start)
    state = cast(Any, SimpleNamespace(starting_boards=[start], cboards=[native], move_idx_history=[[]],
                                      game=GAME, full_history_cache={}))
    owner = _owner()
    assert _reference(start, native, owner, 0, "threefold") == "disagree"
    with pytest.raises(ValueError, match="disagree"):
        scan_decided_witness(state, 0, owner, draw_rule="threefold")


@pytest.mark.parametrize("rule", ["threefld", "", "twofold"])
def test_a_misspelt_draw_rule_raises_on_the_shortcut_too(rule):
    # The opening position takes the native shortcut (32 men, no repeat); the
    # rule must still be refused there, as resolve_if_decided refuses it.
    start = _board(chess.STARTING_FEN)
    native = CBoard.from_board(start)
    assert strict_tb._native_certainly_undecided(native, max_pieces=strict_tb.STRICT_MAX_PIECES)
    state = cast(Any, SimpleNamespace(starting_boards=[start], cboards=[native], move_idx_history=[[]],
                                      game=GAME, full_history_cache={}))
    owner = _owner()
    with pytest.raises(ValueError, match="draw_rule"):
        owner.resolve_if_decided(start, move_offset=0, draw_rule=rule)
    with pytest.raises(ValueError, match="draw_rule"):
        scan_decided_witness(state, 0, owner, draw_rule=rule)
