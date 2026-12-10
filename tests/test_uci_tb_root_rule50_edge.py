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
from chess_anti_engine.position import from_fen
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


def _both(path: str, fen: str) -> tuple[tuple[str, int], int]:
    """(C root_move, its root DTZ), checked equal to the python-chess reference."""
    board = chess.Board(fen)
    handle = tb_root.RootTablebase(tb_root.load(path), rule50=True)
    got = handle.root_move(from_fen(fen))
    picked = handle.select(from_fen(fen))
    assert got is not None
    assert picked is not None
    want = tbmod.try_tb_root_move(board, path, rule50=True)
    assert want is not None
    assert got == (want[0].uci(), want[1]), fen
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
    seen: dict[int, tuple[str, int]] = {}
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
        handle, "_dtz_by_move", lambda root: dict.fromkeys(root.legal_moves(), dtz))
    sign = 1 if dtz > 0 else -1
    stm = "w" if dtz > 0 else "b"
    at_0 = handle.root_move(from_fen(f"8/8/k7/8/8/8/8/4K2R {stm} - - 0 40"))
    at_1 = handle.root_move(from_fen(f"8/8/k7/8/8/8/8/4K2R {stm} - - 1 40"))
    assert at_0 is not None
    assert at_1 is not None
    assert at_0[1] == 2 * sign
    assert at_1[1] == sign
    assert at_0[0] == at_1[0]


@pytest.mark.parametrize(("root_dtz", "wdl"), [(-5, -2), (-6, -1), (None, -1)])
def test_a_losing_c_root_on_the_edge_is_also_decided_by_its_own_dtz(
    monkeypatch: pytest.MonkeyPatch, root_dtz: int | None, wdl: int,
) -> None:
    """The C root on scripted DTZs: every move -6 at clock 94 (sum 100). The
    root's own stored DTZ decides the loss when the leaf rule does on it
    (5 + 94 = 99), and nothing when it does not or no table covers it."""
    handle = tb_root.RootTablebase(tb_root.load(str(FIXTURE)), rule50=True)
    monkeypatch.setattr(
        handle, "_dtz_by_move", lambda root: dict.fromkeys(root.legal_moves(), -6))
    monkeypatch.setattr(handle, "_root_dtz", lambda root: root_dtz)
    board = chess.Board("8/8/k7/8/8/8/8/4K2R b - - 94 40")
    got = handle.root_move(from_fen(board.fen()))
    assert got is not None
    assert got == (next(iter(board.legal_moves)).uci(), wdl)


def test_a_winning_c_root_on_the_edge_does_not_read_its_own_dtz(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The win-side control: every move +2 at clock 98 (sum 100) stays the
    draw class (score 0) and the root's own DTZ is never probed, though a
    stored 1 there would satisfy the leaf rule (1 + 98 = 99)."""
    handle = tb_root.RootTablebase(tb_root.load(str(FIXTURE)), rule50=True)
    monkeypatch.setattr(
        handle, "_dtz_by_move", lambda root: dict.fromkeys(root.legal_moves(), 2))

    def no_probe(_root: object) -> int | None:
        raise AssertionError("a win reads only the chosen move's DTZ")

    monkeypatch.setattr(handle, "_root_dtz", no_probe)
    got = handle.root_move(from_fen("8/8/k7/8/8/8/8/4K2R w - - 98 40"))
    assert got is not None
    assert got[1] == 1


@needs_tables
@pytest.mark.parametrize("fen", [
    "8/8/8/5K2/1nR4k/8/8/8 b - - {clock} 1",   # KRvKN, the review's example
    "7k/8/7R/7n/8/8/8/2K5 b - - {clock} 1",    # KRvKN
    "8/8/2b5/8/1K6/8/2R1k3/8 b - - {clock} 1",  # KRvKB
])
def test_a_reviewed_losing_root_matches_the_leaf_rule(fen: str) -> None:
    """Follow-up review R2-MN1 on real tables: the root stores -1 and every
    reply has DTZ -2 from the root. At clock 98 the leaf rule says LOSS
    (1 + 98 = 99) and the root now reports -2 too (the chosen move alone
    gives 2 + 98 = 100; it printed score 0). At clock 99 every reply reaches
    clock 100, a claim. Root and leaf never contradict, the C root equals
    the python-chess reference, and the move is the same at 96-98."""
    assert _TABLES is not None
    tb_root.load(_TABLES)
    own = _tb_ext.probe_dtz_fen(fen.format(clock=0))
    if own is None:
        pytest.skip(f"no DTZ table for {fen} in {_TABLES}")
    assert own == -1
    seen: dict[int, tuple[str, int]] = {}
    for clock in (96, 97, 98, 99):
        (move, wdl), dtz = _both(_TABLES, fen.format(clock=clock))
        leaf = tbmod.rule50_leaf_status(-2, clock, dtz=lambda: own)
        assert not (leaf == -1 and wdl != -2), (clock, leaf, wdl)
        assert not (wdl == -2 and leaf == 2), (clock, leaf, wdl)
        if clock < 99:
            assert dtz == -2
        seen[clock] = (move, wdl)
    assert [seen[c][1] for c in (96, 97, 98, 99)] == [-2, -2, -2, 0]
    assert len({seen[c][0] for c in (96, 97, 98)}) == 1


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
    assert (move, dtz, wdl) == ("c1c4", 2, 1)
    (move, wdl), _ = _both(_TABLES, fen.format(clock=97))
    assert (move, wdl) == ("c1c4", 2)
