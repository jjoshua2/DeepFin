"""The UCI root shortcut's reported WDL at the 50-move edge (C prober).

``RootTablebase.root_move`` and its python-chess reference
``tablebase.try_tb_root_move`` report +-2 only when the chosen move's result
is certain at the counter, the leaf rule's edge
(``tablebase._rule50_dtz_edge``): ``|dtz| <= 100`` at counter 0 (lc0's
clock-0 rule), ``|dtz| + counter <= 99`` at a positive counter. A positive
counter's sum of exactly 100 cannot be decided from the stored DTZ (one ply
short it is a 50-move draw, exact it is the result), so the score claims no
win or loss there: a policy, which under-reports a real win on a table
whose stored value is exact. The move choice
(``tablebase._rule50_dtz_key``) is not affected. Torch-free: the committed
3-man fixture runs in CI; the review's real-table position needs
``CAE_SYZYGY_PATH``.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import chess
import pytest

import chess_anti_engine.tablebase as tbmod
from chess_anti_engine.tb import _tb_ext
from chess_anti_engine.uci import tb_root
from tests.test_tb_prober import _TABLES, needs_tables

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "syzygy_3man"
_KRK = "8/8/8/4k3/8/8/3K4/3R4 {stm} - - {clock} 1"  # KRvK: White DTZ 23, Black DTZ -28


@pytest.fixture(autouse=True)
def _no_c_tables_left_behind() -> Iterator[None]:
    tb_root.unload()
    yield
    tb_root.unload()


def _both(path: str, fen: str) -> tuple[tuple[chess.Move, int], int]:
    """(C root_move, its root DTZ), checked equal to the python-chess reference."""
    board = chess.Board(fen)
    handle = tb_root.RootTablebase(tb_root.load(path), rule50=True)
    got = handle.root_move(board)
    picked = handle.select(board)
    assert got is not None
    assert picked is not None
    assert got == tbmod.try_tb_root_move(board, path, rule50=True), fen
    return got, picked[1]


@pytest.mark.parametrize(("stm", "edge"), [("w", 77), ("b", 72)])
def test_the_root_reports_a_result_only_inside_the_edge(stm: str, edge: int) -> None:
    """KRvK on the fixture: the shortest win (DTZ 23) and the longest loss
    (DTZ -28) are certain one clock before the edge and 50-move draws one
    clock after it. At the edge the stored DTZ cannot decide, and the root
    reports the draw class (score 0) by policy: these KRvK values are exact,
    so both edge positions are in fact forced mates delivered at clock 100.
    The same move every time."""
    path = str(FIXTURE)
    sign = 1 if stm == "w" else -1
    seen: dict[int, tuple[chess.Move, int]] = {}
    for clock in (edge - 1, edge, edge + 1):
        (move, wdl), dtz = _both(path, _KRK.format(stm=stm, clock=clock))
        assert abs(dtz) + clock == 100 + clock - edge
        seen[clock] = (move, wdl)
    assert seen[edge - 1][1] == 2 * sign
    assert seen[edge][1] == sign  # policy, not a draw (was +-2 under the former `<= 100`)
    assert seen[edge + 1][1] == sign
    assert len({move for move, _ in seen.values()}) == 1


@pytest.mark.parametrize("dtz", [100, -100])
def test_a_clock_0_root_at_dtz_100_is_reported_as_certain(
    monkeypatch: pytest.MonkeyPatch, dtz: int,
) -> None:
    """The C root on a scripted per-move DTZ of +-100 (the fixture has no DTZ
    as long as that): certain at clock 0, the draw class at clock 1 (sum
    101), the same move. The counter the C root passes for a non-zeroing
    move is the root's clock."""
    handle = tb_root.RootTablebase(tb_root.load(str(FIXTURE)), rule50=True)
    monkeypatch.setattr(
        handle, "_dtz_by_move", lambda board: {m.uci(): dtz for m in board.legal_moves})
    sign = 1 if dtz > 0 else -1
    stm = "w" if dtz > 0 else "b"
    at_0 = handle.root_move(chess.Board(f"8/8/k7/8/8/8/8/4K2R {stm} - - 0 40"))
    at_1 = handle.root_move(chess.Board(f"8/8/k7/8/8/8/8/4K2R {stm} - - 1 40"))
    assert at_0 is not None
    assert at_1 is not None
    assert at_0[1] == 2 * sign
    assert at_1[1] == sign
    assert at_0[0] == at_1[0]


@needs_tables
def test_the_reviewed_root_is_not_reported_as_a_win() -> None:
    """The review of #1619: at ``8/8/8/5K2/1n5k/8/8/2R5 w - - 98`` the shortcut
    plays c1c4 (child ``8/8/8/5K2/1nR4k/8/8/8 b - - 99`` stores DTZ -1, exact
    -2: every Black reply reaches clock 100 with White still to zero, a
    50-move draw). It still plays c1c4, but no longer reports a win; one clock
    earlier the same move is a certain win."""
    assert _TABLES is not None
    fen = "8/8/8/5K2/1n5k/8/8/2R5 w - - {clock} 120"
    tb_root.load(_TABLES)
    if _tb_ext.probe_dtz_fen("8/8/8/5K2/1nR4k/8/8/8 b - - 0 1") is None:
        pytest.skip(f"no KRvKN DTZ table in {_TABLES}")
    (move, wdl), dtz = _both(_TABLES, fen.format(clock=98))
    assert (move.uci(), dtz, wdl) == ("c1c4", 2, 1)
    (move, wdl), _ = _both(_TABLES, fen.format(clock=97))
    assert (move.uci(), wdl) == ("c1c4", 2)
