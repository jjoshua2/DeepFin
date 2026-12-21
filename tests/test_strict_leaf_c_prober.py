"""The strict search probe on the C prober writes what it writes on python-chess.

``SyzygyProbe(rule50_aware=True, c_prober=True)`` (strict selfplay's leaf probe)
reads the natural outcome from the native board where that is exact and WDL/DTZ
from the C prober (vendored Fathom). Every test here runs the same leaves through
both probes -- one with ``c_prober`` and one without, on the same path and the same
strict python-chess handle -- and compares the rows written, the solved statuses,
hits, probes and errors, under both draw rules. Leaves come from the prober
equivalence generators (random placements, a king on the edge for mates and
stalemates, real en-passant squares), at clocks from 0 to 120, plus leaves with a
game history (repetitions the FEN-only probe must not see) and leaves above the
tables. The committed 3-man fixture runs in CI; the production pair (or
``CAE_SYZYGY_PATH``), where found, adds 4-6 men, en passant and cursed wins.
"""
from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import chess
import chess.syzygy
import numpy as np
import pytest

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.moves import move_to_index
from chess_anti_engine.selfplay.strict_tb import StrictSelfplayTablebase
from chess_anti_engine.tablebase import (
    MatchTablebaseError, SyzygyProbe, get_c_label_tablebase, open_strict_match_tablebase,
)
from chess_anti_engine.tb import _tb_ext, label_tables
from scripts.tb_prober_equivalence import gen_edge_king, gen_ep, gen_random
from tests.test_uci_tb_root_c import _TABLES, needs_tables

FIXTURE = str(Path(__file__).resolve().parent / "fixtures" / "syzygy_3man")
RULES = ("threefold", "claimable")
FIXTURE_CLASSES = ("KQvK", "KRvK", "KBvK", "KNvK", "KPvK")
# Above the 3-man fixture: natural outcomes are still read, eligibility refuses the rest.
ABOVE_FIXTURE = ("KQvKR", "KRvKP", "KPvKP", "KQRvKRN", "KBvKB", "KBBvKB")
PRODUCTION_CLASSES = ("KQvKR", "KPvKP", "KRPvKR", "KBNvK", "KNNvKP", "KPPvKP", "KQPvKQ", "KRBvKR", "KBPvKN",
                      "KQvKBN", "KRvKNN", "KPPvKPP")


# Mates and stalemates above the 3-man tables (the table cannot stand in for the
# natural outcome there), at reset and positive clocks; a clock-99 claim.
EXPLICIT = (
    "7k/5Q2/6K1/8/8/8/8/R7 b - - 0 1", "7k/5Q2/6K1/8/8/8/8/R7 b - - 37 60",     # stalemate, 4 men
    "k7/P7/K7/8/6p1/6Pp/7P/8 b - - 0 1", "k7/P7/K7/8/6p1/6Pp/7P/8 b - - 12 50",  # stalemate, 7 men
    "R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1", "R5k1/5ppp/8/8/8/8/8/6K1 b - - 41 70",  # back-rank mate, 6 men
    "8/8/8/8/8/5k2/8/5K1q w - - 99 80", "8/8/8/8/1q6/5k2/8/5K2 b - - 99 80",     # clock-99 claim
)


@pytest.fixture(autouse=True)
def _fresh_c_tables() -> Iterator[None]:
    label_tables.reset_for_tests()
    if _tb_ext.path() is not None:
        _tb_ext.free()
    yield
    label_tables.reset_for_tests()


class _Recording:
    """The strict python-chess handle, counting what reaches it."""

    def __init__(self, tablebase: chess.syzygy.Tablebase) -> None:
        self.tablebase = tablebase
        self.wdl = tablebase.wdl
        self.dtz = tablebase.dtz
        self.calls = 0

    def probe_wdl(self, board: chess.Board) -> int:
        self.calls += 1
        return self.tablebase.probe_wdl(board)

    def probe_dtz(self, board: chess.Board) -> int:
        self.calls += 1
        return self.tablebase.probe_dtz(board)


def _table_men(path: str) -> int:
    strict = open_strict_match_tablebase(path, max_pieces=3)
    try:
        return min(max(sum(ch.isupper() for ch in key) for key in tables) for tables in (strict.wdl, strict.dtz))
    finally:
        strict.close()


def _pair(path: str, max_pieces: int, rule: str) -> tuple[SyzygyProbe, SyzygyProbe, _Recording]:
    strict = open_strict_match_tablebase(path, max_pieces=max_pieces)
    recording = _Recording(strict)
    handle = cast(chess.syzygy.Tablebase, cast(object, recording))
    python = SyzygyProbe(path, max_pieces=max_pieces, rule50_aware=True, tablebase=handle, draw_rule=rule)
    c = SyzygyProbe(path, max_pieces=max_pieces, rule50_aware=True, tablebase=handle, draw_rule=rule,
                    c_prober=True)
    assert python.c_tables is None
    assert c.c_tables is not None
    assert c.c_tables.backend == "fathom"
    return python, c, recording


def _one(probe: SyzygyProbe, cb: CBoard, *, root: bool) -> tuple[object, ...]:
    wdl = np.full((1, 3), 0.5, dtype=np.float32)
    solved = np.zeros(1, dtype=np.int8)
    before = (probe.hits, probe.probes)
    try:
        if root:
            probe.apply([cb], wdl, solved_out=solved)
        else:
            probe.apply([cb], wdl, indices=np.array([0]), solved_out=solved)
    except MatchTablebaseError as exc:
        return ("error", str(exc).split(":")[0])
    return (wdl.tobytes(), int(solved[0]), probe.hits - before[0], probe.probes - before[1])


class Tally:
    def __init__(self) -> None:
        self.leaves = 0
        self.hits = 0
        self.decisive = 0
        self.cursed = 0
        self.ep = 0
        self.natural = 0
        self.python_calls_in_c = 0


def _compare(path: str, max_pieces: int, boards: list[tuple[chess.Board, CBoard]], tally: Tally) -> None:
    for rule in RULES:
        python, c, recording = _pair(path, max_pieces, rule)
        for board, cb in boards:
            # The C tree hands over castling-free leaves (any man count passes
            # here, as if pre-filtered); the root call filters for itself.
            root = cb.castling != 0
            want = _one(python, cb, root=root)
            calls = recording.calls
            got = _one(c, cb, root=root)
            tally.python_calls_in_c += recording.calls - calls
            assert got == want, (rule, cb.fen())
            tally.leaves += 1
            if want[0] != "error":
                tally.hits += cast(int, want[2])
                tally.decisive += want[1] in (1, -1)
            natural = board.outcome(claim_draw=False)
            tally.natural += natural is not None
            if (chess.popcount(board.occupied) <= max_pieces and not board.castling_rights and natural is None
                    and board.is_valid()):
                strict = python._tablebase
                assert strict is not None
                tally.cursed += abs(int(strict.probe_wdl(board))) == 1
            tally.ep += board.ep_square is not None
        recording.tablebase.close()


def _positions(classes: tuple[str, ...], n_per: int, seed: int) -> list[tuple[chess.Board, CBoard]]:
    rng = random.Random(seed)
    out: list[tuple[chess.Board, CBoard]] = []
    for cls in classes:
        for gen in (gen_random, gen_edge_king, gen_ep):
            got = tries = 0
            while got < n_per and tries < 40 * n_per:
                tries += 1
                board = gen(rng, cls)
                if board is None:
                    continue
                out.append((board, CBoard.from_board(board)))
                got += 1
    return out


def _with_history(classes: tuple[str, ...], games: int, plies: int, seed: int) -> list[tuple[chess.Board, CBoard]]:
    """Leaves whose native board carries a game (repetitions included); the probe
    reads the FEN-only position, which must not see any of it."""
    rng = random.Random(seed)
    out: list[tuple[chess.Board, CBoard]] = []
    for game in range(games):
        board = None
        while board is None:
            board = gen_random(rng, classes[game % len(classes)])
        board.halfmove_clock = rng.choice((0, 40, 90))
        cb = CBoard.from_board(board)
        for _ in range(plies):
            legal = list(board.legal_moves)
            if not legal:
                break
            back = board.move_stack[-2] if len(board.move_stack) >= 2 else None
            undo = None if back is None else chess.Move(back.to_square, back.from_square)
            move = undo if undo in legal and rng.random() < 0.6 else rng.choice(legal)
            cb.push_index(move_to_index(move, board))
            board.push(move)
            out.append((board.copy(stack=False), cb.copy()))
    return out


def test_fixture_leaves_are_identical_on_the_c_prober():
    boards = _positions(FIXTURE_CLASSES, 60, 1) + _positions(ABOVE_FIXTURE, 25, 2)
    boards += _with_history(FIXTURE_CLASSES, 30, 40, 3)
    for fen in EXPLICIT:
        boards.append((chess.Board(fen), CBoard.from_board(chess.Board(fen))))
    tally = Tally()
    _compare(FIXTURE, 3, boards, tally)
    assert tally.leaves > 2_500
    assert tally.hits > 1_000
    assert tally.decisive > 200
    assert tally.natural > 100
    # Not vacuous: the C probe answered nearly every leaf without python-chess's tables.
    assert tally.python_calls_in_c < tally.leaves // 20


@needs_tables
def test_production_leaves_are_identical_on_the_c_prober():
    assert _TABLES is not None
    if _table_men(_TABLES) < 6:
        pytest.skip(f"{_TABLES!r} has no 6-man WDL and DTZ (the production pair has)")
    boards = _positions(PRODUCTION_CLASSES, 25, 11) + _with_history(PRODUCTION_CLASSES, 12, 30, 12)
    tally = Tally()
    _compare(_TABLES, 6, boards, tally)
    assert tally.leaves > 2_000
    assert tally.ep > 100
    assert tally.cursed > 5
    assert tally.decisive > 100
    assert tally.python_calls_in_c < tally.leaves // 20


def test_c_prober_is_refused_outside_the_rule50_aware_probe():
    with pytest.raises(ValueError, match="c_prober"):
        SyzygyProbe(FIXTURE, c_prober=True)
    with pytest.raises(TypeError, match="c_prober"):
        SyzygyProbe(FIXTURE, max_pieces=3, rule50_aware=True, c_prober=cast(bool, cast(object, 1)),
                    tablebase=open_strict_match_tablebase(FIXTURE, max_pieces=3))


def test_a_path_the_c_prober_cannot_serve_keeps_python_chess(tmp_path, caplog):
    # A set missing materials (only KQvK) is not exact on the C prober: every
    # leaf stays on python-chess, and the constructor says why.
    for name in ("KQvK.rtbw", "KQvK.rtbz"):
        (tmp_path / name).write_bytes((Path(FIXTURE) / name).read_bytes())
    strict = open_strict_match_tablebase(str(tmp_path), max_pieces=3)
    with caplog.at_level("WARNING"):
        probe = SyzygyProbe(str(tmp_path), max_pieces=3, rule50_aware=True, tablebase=strict, c_prober=True)
    assert probe.c_tables is None
    assert "through python-chess" in caplog.text


def test_a_c_set_replaced_under_the_probe_drops_to_python_chess():
    python, c, recording = _pair(FIXTURE, 3, "threefold")
    cb = CBoard.from_board(chess.Board("8/8/8/4k3/8/8/3K4/3R4 w - - 0 1"))
    want = _one(python, cb, root=False)
    calls = recording.calls
    assert _one(c, cb, root=False) == want
    assert recording.calls == calls  # answered by the C prober
    _tb_ext.init(FIXTURE)  # another loader re-initialises the process's C set
    assert _one(c, cb, root=False) == want
    assert recording.calls == calls + 2  # WDL and DTZ answered by python-chess
    assert c.c_tables is not None
    assert c.c_tables.backend == "python-chess"


def _strict_pair(path: str, *, real: bool) -> tuple[StrictSelfplayTablebase, StrictSelfplayTablebase]:
    """The strict owner as built (C label handle) and the same owner on python-chess only."""
    if real:
        c_owner = StrictSelfplayTablebase(path)
    else:  # the 3-man fixture is below the strict 6-man contract: build the owner by hand
        c_owner = object.__new__(StrictSelfplayTablebase)
        c_owner.tablebase = open_strict_match_tablebase(path, max_pieces=3)
        c_owner._closed = False
        c_owner.asset_inventory_sha256 = "c" * 64
        c_owner.c_tables, _why = get_c_label_tablebase(path)
    python_owner = object.__new__(StrictSelfplayTablebase)
    python_owner.tablebase, python_owner._closed = c_owner.tablebase, False
    python_owner.asset_inventory_sha256 = c_owner.asset_inventory_sha256
    assert c_owner.c_tables is not None
    assert c_owner.prober is c_owner.c_tables
    assert python_owner.prober is python_owner.tablebase
    return c_owner, python_owner


def _strict_answers(owner: StrictSelfplayTablebase, board: chess.Board, rule: str) -> tuple[object, ...]:
    out: list[object] = []
    for call in (lambda: owner.resolve(board.copy(stack=True), move_offset=7, draw_rule=rule),
                 lambda: owner.resolve_if_decided(board, move_offset=7, draw_rule=rule),
                 lambda: owner.policy_move(board)):
        try:
            out.append(call())
        except MatchTablebaseError as exc:
            out.append(("error", str(exc).split(":")[0]))
    return tuple(out)


def _compare_strict(path: str, boards: list[chess.Board], *, real: bool) -> int:
    c_owner, python_owner = _strict_pair(path, real=real)
    recording = _Recording(c_owner.tablebase)
    c_owner.tablebase = cast(chess.syzygy.Tablebase, cast(object, recording))
    decided = 0
    for board in boards:
        for rule in RULES:
            want = _strict_answers(python_owner, board, rule)
            got = _strict_answers(c_owner, board, rule)
            assert got == want, (rule, board.fen())
            decided += want[1] is not None
    assert recording.calls == 0  # every strict probe was answered by the C prober
    return decided


def _game_boards(classes: tuple[str, ...], games: int, plies: int, seed: int) -> list[chess.Board]:
    return [board for board, _cb in _with_history(classes, games, plies, seed)]


def test_fixture_strict_adjudication_and_policy_are_identical_on_the_c_prober():
    boards = [board for board, _cb in _positions(FIXTURE_CLASSES, 15, 21)]
    boards += _game_boards(FIXTURE_CLASSES, 8, 30, 22)
    assert _compare_strict(FIXTURE, boards, real=False) > 150


@needs_tables
def test_production_strict_adjudication_and_policy_are_identical_on_the_c_prober():
    assert _TABLES is not None
    if _table_men(_TABLES) < 6:
        pytest.skip(f"{_TABLES!r} has no 6-man WDL and DTZ (the production pair has)")
    boards = [board for board, _cb in _positions(PRODUCTION_CLASSES, 4, 31)]
    boards += _game_boards(PRODUCTION_CLASSES, 4, 20, 32)
    assert _compare_strict(_TABLES, boards, real=True) > 60


# A decisive fixture leaf at a reset clock: White wins (KQvK), the probe writes WIN.
_KQK = "8/8/8/4k3/8/8/3K4/3Q4 w - - 0 1"


def _no_answer(_board: CBoard) -> int | None:
    return None


def _refuses(_board: CBoard) -> int | None:
    raise ValueError("not a legal chess position")


@pytest.mark.parametrize("which", ["probe_wdl", "probe_dtz"])
@pytest.mark.parametrize("fake", [_no_answer, _refuses], ids=["none", "valueerror"])
def test_a_c_probe_without_an_answer_is_answered_by_python_chess(monkeypatch, which, fake):
    # Table-free on the C side: whatever C fails to answer (no table, a refused
    # position) goes to python-chess whole -- never a default draw.
    python, c, recording = _pair(FIXTURE, 3, "threefold")
    cb = CBoard.from_board(chess.Board(_KQK))
    want = _one(python, cb, root=False)
    assert want[1] == 1  # python-chess: a won leaf (solved WIN), not a draw
    monkeypatch.setattr(label_tables._tb_ext, which, fake)
    calls = recording.calls
    assert _one(c, cb, root=False) == want
    assert recording.calls == calls + 2  # the strict python-chess handle answered WDL and DTZ
    assert c.c_tables is not None
    assert c.c_tables.backend == "fathom"  # a missing answer is not a demotion


def test_the_leafs_own_cboard_reaches_the_c_prober(monkeypatch):
    python, c, _recording = _pair(FIXTURE, 3, "threefold")
    cb = CBoard.from_board(chess.Board(_KQK))
    seen: list[CBoard] = []
    real = _tb_ext.probe_wdl

    def spy(board: CBoard) -> int | None:
        seen.append(board)
        return real(board)

    monkeypatch.setattr(label_tables._tb_ext, "probe_wdl", spy)
    assert _one(c, cb, root=False) == _one(python, cb, root=False)
    assert len(seen) == 1
    assert seen[0] is cb  # in place: no FEN, no copy, no rebuilt board


@needs_tables
def test_the_verifiers_owner_keeps_its_own_python_chess_reader():
    assert _TABLES is not None
    if _table_men(_TABLES) < 6:
        pytest.skip(f"{_TABLES!r} has no 6-man WDL and DTZ (the production pair has)")
    owner = StrictSelfplayTablebase(_TABLES, c_prober=False)
    try:
        assert owner.c_tables is None
        assert owner.prober is owner.tablebase
    finally:
        owner.close()
