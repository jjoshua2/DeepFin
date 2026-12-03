"""Rule-50 ranking for the DTZ root move, with a generated fake tablebase.

The native extension is not required: these tests call the Python selector
UCI's root shortcut and selfplay's TB policy target both use. When the
extension is absent, a stand-in keeps ``tablebase.py`` importable. That
stand-in is never evaluated.
"""
from __future__ import annotations

import importlib
import sys
import types
from collections.abc import Callable

import chess
import pytest


def _allow_import_without_native_extension() -> None:
    """``tablebase.py`` imports the native board type at module scope.

    This worktree has no built extension, and these tests never construct a
    CBoard. When the extension imports, CI uses that module unchanged.
    """
    name = "chess_anti_engine.encoding._lc0_ext"
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
    except ModuleNotFoundError:
        stand_in = types.ModuleType(name)
        setattr(stand_in, "CBoard", type("CBoard", (), {}))
        sys.modules[name] = stand_in


_allow_import_without_native_extension()

from chess_anti_engine import tablebase as tbmod  # noqa: E402


class ScriptedTable:
    """Clock-0 WDL/DTZ answers. Zeroing moves are detected by the selector,
    so their next-phase DTZ is deliberately a worse number than the quiet
    line: a picker that ranks raw child DTZ chooses the quiet move."""

    def __init__(
        self,
        *,
        root_turn: chess.Color,
        pawn_square: chess.Square,
        quiet_child_dtz: int,
        zero_child_dtz: int,
        root_wdl: int = 2,
        child_wdl: int = -2,
    ) -> None:
        self.root_turn = root_turn
        self.pawn_square = pawn_square
        self.quiet_child_dtz = quiet_child_dtz
        self.zero_child_dtz = zero_child_dtz
        self.root_wdl = root_wdl
        self.child_wdl = child_wdl

    def probe_wdl(self, board: chess.Board) -> int:
        if board.turn == self.root_turn:
            return self.root_wdl
        return self.child_wdl

    def probe_dtz(self, board: chess.Board) -> int:
        if board.turn == self.root_turn:
            return 1
        if board.piece_at(self.pawn_square) is None:
            return self.zero_child_dtz
        return self.quiet_child_dtz


class MoveTable:
    """Non-zeroing DTZ keyed by the move just pushed. Unlisted moves use
    ``default``."""

    def __init__(
        self,
        *,
        root_turn: chess.Color,
        by_uci: dict[str, int],
        default: int,
        root_wdl: int = 2,
        child_wdl: int = -2,
        root_dtz: int = 1,
    ) -> None:
        self.root_turn = root_turn
        self.by_uci = by_uci
        self.default = default
        self.root_wdl = root_wdl
        self.child_wdl = child_wdl
        self.root_dtz = root_dtz

    def probe_wdl(self, board: chess.Board) -> int:
        if board.turn == self.root_turn:
            return self.root_wdl
        return self.child_wdl

    def probe_dtz(self, board: chess.Board) -> int:
        if board.turn == self.root_turn:
            return self.root_dtz
        return self.by_uci.get(board.peek().uci(), self.default)


def _install(monkeypatch: pytest.MonkeyPatch, table: object) -> None:
    monkeypatch.setattr(tbmod, "get_tablebase", lambda _path: table)


def test_high_clock_prefers_zeroing_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board("4k3/8/8/8/8/8/p7/R3K3 w - - 96 40")
    capture = chess.Move.from_uci("a1a2")
    assert capture in board.legal_moves
    _install(monkeypatch, ScriptedTable(
        root_turn=chess.WHITE, pawn_square=chess.A2,
        quiet_child_dtz=-20, zero_child_dtz=-80,
    ))
    assert tbmod.probe_best_move(board, "generated") == capture
    picked = tbmod.try_tb_root_move(board, "generated")
    assert picked is not None
    assert picked[0] == capture
    assert picked[1] == 2


def test_black_high_clock_prefers_zeroing_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board("r3k3/P7/8/8/8/8/8/4K3 b - - 96 40")
    capture = chess.Move.from_uci("a8a7")
    assert capture in board.legal_moves
    _install(monkeypatch, ScriptedTable(
        root_turn=chess.BLACK, pawn_square=chess.A7,
        quiet_child_dtz=-20, zero_child_dtz=-80,
    ))
    assert tbmod.probe_best_move(board, "generated") == capture


def test_unpreserved_table_win_is_not_reported_as_certain(monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board("7k/8/8/8/8/8/8/KQ6 w - - 96 40")
    assert not any(board.is_capture(move) for move in board.legal_moves)
    _install(monkeypatch, MoveTable(
        root_turn=chess.WHITE, by_uci={}, default=-30,
    ))
    picked = tbmod.try_tb_root_move(board, "generated")
    assert picked is not None
    assert picked[1] == 1


def test_shorter_non_zeroing_win_still_beats_a_longer_one(monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board("8/8/k7/8/8/8/8/4K2R w - - 0 1")
    quiet = []
    for move in board.legal_moves:
        board.push(move)
        terminal = board.is_checkmate() or board.halfmove_clock == 0
        board.pop()
        if not terminal:
            quiet.append(move)
    assert len(quiet) >= 2
    fast, slow = quiet[0], quiet[1]
    _install(monkeypatch, MoveTable(
        root_turn=chess.WHITE,
        by_uci={fast.uci(): -4, slow.uci(): -30},
        default=-30,
    ))
    assert tbmod.probe_best_move(board, "generated") == fast


def test_longer_loss_still_beats_a_faster_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    # No capture and no mate, so every move stays a scripted loss.
    board = chess.Board("8/8/k7/8/8/8/8/4K2R w - - 0 1")
    quiet = []
    for move in board.legal_moves:
        board.push(move)
        terminal = board.is_checkmate() or board.halfmove_clock == 0
        board.pop()
        if not terminal:
            quiet.append(move)
    assert len(quiet) >= 2
    fast_loss, slow_loss = quiet[0], quiet[1]
    _install(monkeypatch, MoveTable(
        root_turn=chess.WHITE,
        by_uci={fast_loss.uci(): 4, slow_loss.uci(): 40},
        default=4,
        root_wdl=-2,
        child_wdl=2,
    ))
    assert tbmod.probe_best_move(board, "generated") == slow_loss


def test_missing_table_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board("4k3/8/8/8/8/8/p7/R3K3 w - - 0 1")
    monkeypatch.setattr(tbmod, "get_tablebase", lambda _path: None)
    assert tbmod.probe_best_move(board, "generated") is None
    assert tbmod.try_tb_root_move(board, "generated") is None


def test_checkmate_at_high_clock_stays_a_certain_win(monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board("k7/8/1K6/8/8/8/8/6Q1 w - - 96 40")
    mate = chess.Move.from_uci("g1g8")
    board.push(mate)
    assert board.is_checkmate()
    board.pop()
    _install(monkeypatch, MoveTable(
        root_turn=chess.WHITE, by_uci={}, default=-4,
    ))
    picked = tbmod.try_tb_root_move(board, "generated")
    assert picked is not None
    assert picked[0] == mate
    assert picked[1] == 2


def test_probe_error_falls_back_from_root_shortcut(monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board("8/8/k7/8/8/8/8/4K2R w - - 0 1")
    quiet = []
    for move in board.legal_moves:
        board.push(move)
        terminal = board.is_checkmate() or board.halfmove_clock == 0
        board.pop()
        if not terminal:
            quiet.append(move)
    assert len(quiet) >= 2
    broken, kept = quiet[0], quiet[1]

    class _Flaky(MoveTable):
        def probe_dtz(self, board: chess.Board) -> int:
            if board.peek().uci() == broken.uci():
                raise KeyError("generated missing")
            return super().probe_dtz(board)

    _install(monkeypatch, _Flaky(
        root_turn=chess.WHITE,
        by_uci={kept.uci(): -4},
        default=-30,
    ))
    assert tbmod.probe_best_move(board, "generated") is None
    assert tbmod.try_tb_root_move(board, "generated") is None


def test_available_fifty_move_claim_does_not_turn_a_loss_into_a_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Child clock 99 can claim by playing on. The quiet line is a two-ply
    # loss; the capture is a blessed loss. The claim must not outrank it.
    board = chess.Board("4k3/8/8/8/8/8/p7/R3K3 w - - 98 40")
    quiet = chess.Move.from_uci("e1f2")
    capture = chess.Move.from_uci("a1a2")
    board.push(quiet)
    assert board.halfmove_clock == 99
    assert board.can_claim_fifty_moves()
    assert not board.is_fifty_moves()
    board.pop()
    _install(monkeypatch, ScriptedTable(
        root_turn=chess.WHITE, pawn_square=chess.A2,
        quiet_child_dtz=1, zero_child_dtz=-80,
        child_wdl=1,
    ))
    picked = tbmod.try_tb_root_move(board, "generated")
    assert picked is not None
    assert picked[0] == capture
    assert picked[1] == -1


def test_boundary_win_at_clock_99_is_still_a_win(monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board("4k3/8/8/8/8/8/p7/R3K3 w - - 99 40")
    capture = chess.Move.from_uci("a1a2")
    _install(monkeypatch, ScriptedTable(
        root_turn=chess.WHITE, pawn_square=chess.A2,
        quiet_child_dtz=-4, zero_child_dtz=-80,
    ))
    picked = tbmod.try_tb_root_move(board, "generated")
    assert picked is not None
    assert picked[0] == capture
    assert picked[1] == 2


def test_loss_within_100_plies_is_a_certain_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board("8/8/k7/8/8/8/8/4K2R w - - 0 1")
    _install(monkeypatch, MoveTable(
        root_turn=chess.WHITE, by_uci={}, default=60,
        root_wdl=-2, child_wdl=2,
    ))
    picked = tbmod.try_tb_root_move(board, "generated")
    assert picked is not None
    assert picked[1] == -2


def test_loss_past_100_plies_stays_a_draw_under_the_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    board = chess.Board("8/8/k7/8/8/8/8/4K2R w - - 50 40")
    _install(monkeypatch, MoveTable(
        root_turn=chess.WHITE, by_uci={}, default=60,
        root_wdl=-2, child_wdl=2,
    ))
    picked = tbmod.try_tb_root_move(board, "generated")
    assert picked is not None
    assert picked[1] == -1


def test_ineligible_castling_position_is_not_probed(monkeypatch: pytest.MonkeyPatch) -> None:
    called = False

    def _boom(_path: str) -> None:
        nonlocal called
        called = True
        return None

    monkeypatch.setattr(tbmod, "get_tablebase", _boom)
    board = chess.Board()
    assert tbmod.probe_best_move(board, "generated") is None
    assert called is False


def test_missing_winning_child_does_not_select_a_known_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board("4k3/8/8/8/8/8/p7/R3K3 w - - 0 40")

    class Partial(ScriptedTable):
        def probe_wdl(self, board: chess.Board) -> int:
            if board.turn != self.root_turn and board.halfmove_clock == 0:
                raise KeyError("generated missing winning capture")
            return super().probe_wdl(board)

    _install(monkeypatch, Partial(
        root_turn=chess.WHITE, pawn_square=chess.A2,
        quiet_child_dtz=4, zero_child_dtz=-80,
    ))
    original = board.fen()
    assert tbmod.try_tb_root_move(board, "generated") is None
    assert board.fen() == original


@pytest.mark.parametrize("clock", [100, 149])
def test_immediate_mate_outranks_an_available_draw_claim(
    monkeypatch: pytest.MonkeyPatch, clock: int,
) -> None:
    board = chess.Board(f"k7/8/1K6/8/8/8/8/6Q1 w - - {clock} 40")
    _install(monkeypatch, MoveTable(root_turn=chess.WHITE, by_uci={}, default=-4))
    assert tbmod.try_tb_root_move(board, "generated") == (chess.Move.from_uci("g1g8"), 2)


def test_zeroing_win_after_available_claim_resets_the_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board("4k3/8/8/8/8/8/p7/R3K3 w - - 100 40")
    _install(monkeypatch, ScriptedTable(
        root_turn=chess.WHITE, pawn_square=chess.A2,
        quiet_child_dtz=-20, zero_child_dtz=-80,
    ))
    assert tbmod.try_tb_root_move(board, "generated") == (chess.Move.from_uci("a1a2"), 2)


@pytest.mark.parametrize("fen", [
    "k7/8/1K6/8/8/8/8/6Q1 w - - 150 40",
    "4k3/8/8/8/8/8/p7/R3K3 w - - 150 40",
])
def test_finished_seventyfive_move_draw_has_no_root_shortcut(
    monkeypatch: pytest.MonkeyPatch, fen: str,
) -> None:
    board = chess.Board(fen)
    assert board.is_seventyfive_moves()
    monkeypatch.setattr(tbmod, "get_tablebase", lambda _path: pytest.fail("finished root probed"))
    assert tbmod.probe_best_move(board, "generated") is None
    assert tbmod.try_tb_root_move(board, "generated") is None


def test_finished_fivefold_draw_has_no_root_shortcut(monkeypatch: pytest.MonkeyPatch) -> None:
    board = chess.Board("7k/8/8/8/8/8/R7/K7 w - - 0 1")
    for _ in range(4):
        for uci in ("a2b2", "h8g8", "b2a2", "g8h8"):
            board.push_uci(uci)
    assert board.is_fivefold_repetition()
    monkeypatch.setattr(tbmod, "get_tablebase", lambda _path: pytest.fail("finished root probed"))
    assert tbmod.probe_best_move(board, "generated") is None
    assert tbmod.try_tb_root_move(board, "generated") is None


@pytest.mark.parametrize(("clock", "wdl"), [(96, 2), (97, 2), (98, 1)])
def test_a_win_exactly_on_the_edge_is_not_reported_as_certain(
    monkeypatch: pytest.MonkeyPatch, clock: int, wdl: int,
) -> None:
    """h1h5's child stores DTZ -1, so the move wins in 2 by the stored value:
    certain while 2 + clock <= 99, NOT at exactly 100 (a stored DTZ can be one
    ply short, and exact 3 + 98 is a 50-move draw). The root itself stores 1
    (1 + 98 = 99), which does not decide a win: only the chosen move's DTZ
    does (the control for the losing side's second witness). The move choice
    does not change: h1h5 is the shortest win at every clock."""
    board = chess.Board(f"8/8/k7/8/8/8/8/4K2R w - - {clock} 40")
    _install(monkeypatch, MoveTable(
        root_turn=chess.WHITE, by_uci={"h1h5": -1}, default=-30, root_dtz=1))
    picked = tbmod.try_tb_root_move(board, "generated")
    assert picked == (chess.Move.from_uci("h1h5"), wdl)
    assert tbmod.probe_best_move(board, "generated") == chess.Move.from_uci("h1h5")


@pytest.mark.parametrize(("clock", "wdl"), [(93, -2), (94, -1), (95, -1)])
def test_a_loss_exactly_on_the_edge_is_not_reported_as_certain(
    monkeypatch: pytest.MonkeyPatch, clock: int, wdl: int,
) -> None:
    """Every move loses in 6 by the stored value: certain while 6 + clock <=
    99, not at exactly 100, a 50-move draw beyond."""
    board = chess.Board(f"8/8/k7/8/8/8/8/4K2R w - - {clock} 40")
    _install(monkeypatch, MoveTable(
        root_turn=chess.WHITE, by_uci={}, default=5, root_wdl=-2, child_wdl=2,
    ))
    picked = tbmod.try_tb_root_move(board, "generated")
    assert picked is not None
    assert picked[0] == next(iter(board.legal_moves))
    assert picked[1] == wdl


@pytest.mark.parametrize(("root_wdl", "child_dtz"), [(2, -99), (-2, 99)])
def test_a_clock_0_root_at_dtz_100_reports_a_certain_result(
    monkeypatch: pytest.MonkeyPatch, root_wdl: int, child_dtz: int,
) -> None:
    """Every child stores DTZ -99 (or +99), so every move's DTZ is 100 (or
    -100) from the root. At clock 0 that is certain -- lc0's clock-0 rule,
    and Fathom's "n = 100 immediately after a capture or pawn move" is
    "certainly a win" -- so the root reports +-2, as a clock-0 leaf does. One
    clock later the sum is 101: the draw class. The move is the same."""
    sign = 1 if root_wdl > 0 else -1
    _install(monkeypatch, MoveTable(
        root_turn=chess.WHITE, by_uci={}, default=child_dtz,
        root_wdl=root_wdl, child_wdl=-root_wdl,
    ))
    picks: dict[int, tuple[chess.Move, int]] = {}
    for clock in (0, 1):
        board = chess.Board(f"8/8/k7/8/8/8/8/4K2R w - - {clock} 40")
        picked = tbmod.try_tb_root_move(board, "generated")
        assert picked is not None
        assert picked[0] == tbmod.probe_best_move(board, "generated")
        picks[clock] = picked
    assert picks[0][1] == 2 * sign  # main had 2; the first follow-up reported 1
    assert picks[1][1] == sign
    assert picks[0][0] == picks[1][0]


@pytest.mark.parametrize(("clock", "root_dtz", "wdl"), [
    (94, -5, -2),   # the root's own 5 + 94 = 99: every defence loses in time
    (94, -6, -1),   # 6 + 94 = 100: undecided by either DTZ
    (94, 0, -1),    # a root DTZ that contradicts the WDL decides nothing
    (94, 1, -1),
    (93, -6, -2),   # the chosen move's 6 + 93 = 99 decides it alone
    (95, -5, -1),   # the chosen move's 6 + 95 = 101: a 50-move draw
])
def test_a_losing_root_on_the_edge_is_also_decided_by_its_own_dtz(
    monkeypatch: pytest.MonkeyPatch, clock: int, root_dtz: int, wdl: int,
) -> None:
    """Every move loses in 6 by the stored value; the root stores
    ``root_dtz``. At the chosen move's sum of exactly 100, the leaf rule on
    the root's own DTZ decides the loss (follow-up review R2-MN1); the move
    is the same in every row."""
    board = chess.Board(f"8/8/k7/8/8/8/8/4K2R w - - {clock} 40")
    _install(monkeypatch, MoveTable(
        root_turn=chess.WHITE, by_uci={}, default=5, root_wdl=-2, child_wdl=2,
        root_dtz=root_dtz,
    ))
    picked = tbmod.try_tb_root_move(board, "generated")
    assert picked == (next(iter(board.legal_moves)), wdl)
    leaf = tbmod.rule50_leaf_status(-2, clock, dtz=lambda: root_dtz)
    if leaf == -1:  # the leaf rule's LOSS on this root is never a lesser root score
        assert wdl == -2


def test_the_root_dtz_is_read_only_for_a_loss_exactly_on_the_edge() -> None:
    """``_wdl_adjusted_for_rule50``'s second witness: read for a loss at a
    positive counter whose sum is exactly 100, never for a win, a decided
    sum or a draw."""
    calls: list[int] = []

    def own(value: int) -> Callable[[], int]:
        def probe() -> int:
            calls.append(value)
            return value
        return probe

    assert tbmod._wdl_adjusted_for_rule50(-6, 94, root_dtz=own(-5)) == -2
    assert calls == [-5]
    for dtz, clock in ((2, 98), (-6, 93), (-6, 95), (-100, 0), (100, 0), (0, 50)):
        tbmod._wdl_adjusted_for_rule50(dtz, clock, root_dtz=own(-1))
    assert calls == [-5]
    assert tbmod._wdl_adjusted_for_rule50(2, 98, root_dtz=own(1)) == 1  # a win: not read
    assert calls == [-5]
    assert tbmod._wdl_adjusted_for_rule50(-6, 94, root_dtz=lambda: None) == -1
    assert tbmod._wdl_adjusted_for_rule50(-6, 94) == -1


def test_the_root_wdl_shares_the_leaf_rule_edge() -> None:
    """``_wdl_adjusted_for_rule50`` (root score) and ``rule50_leaf_status``
    (leaves) apply one edge to a stored DTZ. At a positive counter: certain
    through 99, a draw from 101, undecided at 100 (reported as the draw class
    at the root). At counter 0, lc0's clock-0 rule: certain through 100 (a
    clock-0 leaf is decided by its WDL alone)."""
    for dtz in (1, 2, 23, 99, 100, 101, -1, -28, -100, -101):
        for clock in range(101):
            total = abs(dtz) + clock
            sign = 1 if dtz > 0 else -1
            certain = total <= (100 if clock == 0 else 99)
            want = 2 * sign if certain else sign
            assert tbmod._wdl_adjusted_for_rule50(dtz, clock) == want, (dtz, clock)
            edge = tbmod._rule50_dtz_edge(dtz, clock)
            assert edge == (sign if certain else None if total == 100 else 2), (dtz, clock)
            if clock:
                leaf = tbmod.rule50_leaf_status(2 * sign, clock, dtz=lambda d=dtz: d)
                assert leaf == edge
            elif abs(dtz) <= 100:
                leaf = tbmod.rule50_leaf_status(2 * sign, 0, dtz=lambda: pytest.fail("read"))
                assert leaf == edge
    assert tbmod._wdl_adjusted_for_rule50(100, 0) == 2  # the review of the follow-up, MJ1
    assert tbmod._wdl_adjusted_for_rule50(-100, 0) == -2
    assert tbmod._wdl_adjusted_for_rule50(100, 1) == 1
    assert tbmod._wdl_adjusted_for_rule50(0, 50) == 0
    assert tbmod._wdl_adjusted_for_rule50(101, 0) == 1  # a zeroing move into a cursed win
    assert tbmod._wdl_adjusted_for_rule50(-101, 0) == -1
