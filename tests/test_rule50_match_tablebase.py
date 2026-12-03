"""Fake-tablebase checks for opt-in claim-aware match decisions and search leaves."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, ClassVar, cast

import chess
import chess.syzygy
import numpy as np
import pytest

from chess_anti_engine.mcts.gumbel_c import _tb_override
from chess_anti_engine import tablebase as tbmod


def board_at(clock: int = 0, *, turn: bool = chess.WHITE) -> chess.Board:
    color = "w" if turn else "b"
    return chess.Board(f"7k/8/8/8/8/8/8/KQ6 {color} - - {clock} 1")


class FakeProbe:
    def __init__(self, wdl: int, dtz: int) -> None:
        self.wdl_value = wdl
        self.dtz_value = dtz
        self.wdl = {"KQvK": object()}
        self.dtz = {"KQvK": object()}
        self.calls: list[str] = []

    def probe_wdl(self, _board: chess.Board) -> int:
        self.calls.append("wdl")
        return self.wdl_value

    def probe_dtz(self, _board: chess.Board) -> int:
        self.calls.append("dtz")
        return self.dtz_value


def typed_probe(probe: FakeProbe) -> chess.syzygy.Tablebase:
    """Give a duck-typed fake the production handle type for static checking."""
    return cast(chess.syzygy.Tablebase, cast(object, probe))


@pytest.mark.parametrize(
    ("wdl", "dtz", "status"),
    [(2, 1, 1), (1, 101, 2), (0, 0, 2), (-1, -101, 2), (-2, -1, -1)],
)
@pytest.mark.parametrize("turn", [chess.WHITE, chess.BLACK])
def test_fresh_clock_wdl_and_colors(wdl: int, dtz: int, status: int, turn: bool) -> None:
    board = board_at(turn=turn)
    probe = FakeProbe(wdl, dtz)
    assert tbmod.rule50_match_status(board, typed_probe(probe)) == status
    expected = (
        "1/2-1/2" if status == 2 else
        "1-0" if (status == 1) == (turn == chess.WHITE) else "0-1"
    )
    assert tbmod.rule50_match_result(board, typed_probe(probe)) == expected
    assert probe.calls == ["wdl", "dtz", "wdl", "dtz"]


@pytest.mark.parametrize(("wdl", "dtz"), [(2, 3), (-2, -3)])
def test_positive_clock_is_unresolved_even_with_short_dtz(wdl: int, dtz: int) -> None:
    assert tbmod.rule50_match_status(board_at(0), typed_probe(FakeProbe(wdl, dtz))) == (1 if wdl > 0 else -1)
    assert tbmod.rule50_match_status(board_at(1), typed_probe(FakeProbe(wdl, dtz))) is None
    assert tbmod.rule50_match_status(board_at(95), typed_probe(FakeProbe(wdl, dtz))) is None
    assert tbmod.rule50_match_status(board_at(96), typed_probe(FakeProbe(wdl, dtz))) is None
    assert tbmod.rule50_match_status(board_at(98), typed_probe(FakeProbe(wdl, dtz))) is None


@pytest.mark.parametrize(("wdl", "dtz"), [(2, 101), (-2, -101), (1, 100), (-1, -100)])
def test_wdl_dtz_magnitude_class_must_agree(wdl: int, dtz: int) -> None:
    with pytest.raises(tbmod.MatchTablebaseError, match="magnitude mismatch"):
        tbmod.rule50_match_status(board_at(), typed_probe(FakeProbe(wdl, dtz)))


def test_natural_claimable_terminal_precedes_tablebase() -> None:
    mate = chess.Board("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1")
    probe = FakeProbe(-2, -1)
    assert tbmod.rule50_match_result(mate, typed_probe(probe)) == "1-0"
    assert tbmod.rule50_match_result(board_at(100), typed_probe(probe)) == "1/2-1/2"
    repeated = chess.Board()
    for san in ("Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1", "Ng8"):
        repeated.push_san(san)
    assert repeated.can_claim_threefold_repetition()
    assert tbmod.rule50_match_result(repeated, typed_probe(probe)) == "1/2-1/2"
    assert probe.calls == []


def test_ineligible_is_unknown_but_missing_eligible_probes_raise() -> None:
    probe = FakeProbe(2, 1)
    assert tbmod.rule50_match_status(chess.Board(), typed_probe(probe)) is None
    assert probe.calls == []
    class MissingWdl(FakeProbe):
        def probe_wdl(self, _board: chess.Board) -> int:
            raise chess.syzygy.MissingTableError("missing WDL")
    class MissingDtz(FakeProbe):
        def probe_dtz(self, _board: chess.Board) -> int:
            raise chess.syzygy.MissingTableError("missing DTZ")
    with pytest.raises(tbmod.MatchTablebaseError, match="missing eligible"):
        tbmod.rule50_match_status(board_at(), typed_probe(MissingWdl(2, 1)))
    with pytest.raises(tbmod.MatchTablebaseError, match="missing eligible"):
        tbmod.rule50_match_status(board_at(), typed_probe(MissingDtz(2, 1)))


def test_theoretical_label_mapping_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    probe = FakeProbe(1, 101)
    monkeypatch.setattr(tbmod, "get_tablebase", lambda _path: probe)
    assert tbmod.tb_adjudicate_result(board_at(), "fake") == "1-0"
    assert tbmod.rule50_match_result(board_at(), typed_probe(probe)) == "1/2-1/2"


class FakeOpenTablebase:
    instances: ClassVar[list[FakeOpenTablebase]] = []

    def __init__(self, *, max_fds: int | None = 128) -> None:
        self.max_fds = max_fds
        self.wdl: dict[str, object] = {}
        self.dtz: dict[str, object] = {}
        self.closed = False
        self.instances.append(self)

    def add_directory(self, path: str) -> None:
        name = Path(path).name
        if name == "broken":
            raise OSError("broken")
        if name in ("wdl", "all"):
            self.wdl["KQRvKBN"] = object()
        if name in ("dtz", "all"):
            self.dtz["KQRvKBN"] = object()

    def close(self) -> None:
        self.closed = True


def test_strict_open_capacity_components_and_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeOpenTablebase.instances.clear()
    monkeypatch.setattr(tbmod.chess.syzygy, "Tablebase", FakeOpenTablebase)
    wdl, dtz, empty, broken = (tmp_path / name for name in ("wdl", "dtz", "empty", "broken"))
    for directory in (wdl, dtz, empty, broken):
        directory.mkdir()
    opened = tbmod.open_strict_match_tablebase(f"{wdl}{os.pathsep}{dtz}")
    assert isinstance(opened, FakeOpenTablebase)
    assert opened.wdl
    assert opened.dtz
    assert not opened.closed
    assert opened.max_fds is None  # eviction off: see tablebase.new_tablebase
    opened.close()
    for parts, problem in (
        (f"{wdl}{os.pathsep}{empty}", "no new tables"),
        (f"{wdl}{os.pathsep}{broken}", "could not open"),
        (str(wdl), "capacity below"),
        (f"{wdl}{os.pathsep}{wdl}", "duplicate"),
        (f"{wdl}{os.pathsep}{dtz}{os.pathsep}", "empty or padded"),
    ):
        before = len(FakeOpenTablebase.instances)
        with pytest.raises(tbmod.MatchTablebaseError, match=problem):
            tbmod.open_strict_match_tablebase(parts)
        for handle in FakeOpenTablebase.instances[before:]:
            assert handle.closed
    alias = tmp_path / "alias"
    alias.symlink_to(wdl, target_is_directory=True)
    with pytest.raises(tbmod.MatchTablebaseError, match="duplicate"):
        tbmod.open_strict_match_tablebase(f"{wdl}{os.pathsep}{alias}")


class FakeCBoard:
    def __init__(self, board: chess.Board) -> None:
        self.board = board
        self.occ_white = board.occupied_co[chess.WHITE]
        self.occ_black = board.occupied_co[chess.BLACK]
        self.castling = 0

    def fen(self) -> str:
        return self.board.fen()


class FakeTree:
    def __init__(self, cboard: FakeCBoard) -> None:
        self.cboard = cboard
        self.marked: tuple[np.ndarray, np.ndarray] | None = None

    def get_pending_tb_leaves(self, _max_pieces: int) -> tuple[np.ndarray, list[FakeCBoard]]:
        return np.array([0], dtype=np.int32), [self.cboard]

    def mark_tb_solved(self, indices: np.ndarray, statuses: np.ndarray) -> None:
        self.marked = indices.copy(), statuses.copy()


def test_seven_to_six_leaf_decisive_then_boundary_unknown() -> None:
    root = chess.Board("6nk/1b5p/8/8/8/8/8/KQR5 w - - 95 1")
    assert chess.popcount(root.occupied) == 7
    child = root.copy()
    child.push(chess.Move.from_uci("b1b7"))
    assert chess.popcount(child.occupied) == 6
    assert child.halfmove_clock == 0  # capture zeroes the clock
    boundary = chess.Board("6nk/7p/8/8/8/8/8/KQR5 b - - 95 1")
    assert chess.popcount(boundary.occupied) == 6
    for leaf, expected_status in ((child, 1), (boundary, 0)):
        fake_tb = FakeProbe(2, 3)
        fake_tb.wdl = {"KQRvKBN": object()}
        fake_tb.dtz = {"KQRvKBN": object()}
        probe = tbmod.SyzygyProbe(
            "fake", max_pieces=6, rule50_aware=True, tablebase=typed_probe(fake_tb),
        )
        tree = FakeTree(FakeCBoard(leaf))
        logits = np.zeros((1, 3), dtype=np.float32)
        _tb_override(cast(Any, tree), probe, logits)
        assert (tree.marked is not None) == bool(expected_status)
        if expected_status:
            assert tree.marked is not None
            assert tree.marked[1].tolist() == [expected_status]
            assert logits[0, 0] > logits[0, 1]
        else:
            assert logits.tolist() == [[0.0, 0.0, 0.0]]


@pytest.mark.parametrize(("draw_rule", "marked"), [("claimable", [2]), (None, [2]), ("threefold", None)])
def test_the_strict_search_probe_follows_the_games_draw_rule_at_clock_99(
    draw_rule: str | None, marked: list[int] | None,
) -> None:
    # Codex on #1622: at clock 99 a fifty-move draw is CLAIMABLE (any
    # non-zeroing move), so the legacy rule calls this leaf a proven draw. Under
    # threefold the game goes on and Ra8# wins: the leaf must stay unresolved
    # (a positive-clock TB win), never be pruned as drawn.
    leaf = chess.Board("6k1/8/6K1/8/8/8/8/R7 w - - 99 120")
    assert leaf.can_claim_fifty_moves()
    assert leaf.outcome(claim_draw=False) is None
    assert chess.Move.from_uci("a1a8") in leaf.legal_moves
    fake_tb = FakeProbe(2, 1)
    fake_tb.wdl = {"KQRvKBN": object()}  # capacity only: rule50_aware demands 6-man tables
    fake_tb.dtz = {"KQRvKBN": object()}
    kwargs: dict[str, Any] = {} if draw_rule is None else {"draw_rule": draw_rule}
    probe = tbmod.SyzygyProbe("fake", max_pieces=6, rule50_aware=True, tablebase=typed_probe(fake_tb), **kwargs)
    assert probe.draw_rule == (draw_rule or "claimable")  # omitted = the legacy rule
    tree = FakeTree(FakeCBoard(leaf))
    logits = np.zeros((1, 3), dtype=np.float32)
    _tb_override(cast(Any, tree), probe, logits)
    if marked is None:
        assert tree.marked is None
        assert logits.tolist() == [[0.0, 0.0, 0.0]]   # the net's WDL is kept
        assert fake_tb.calls == ["wdl", "dtz"]       # asked the TB, which cannot certify at clock 99
    else:
        assert tree.marked is not None
        assert tree.marked[1].tolist() == marked
        assert fake_tb.calls == []                   # the claim decided it, no TB query


_BARE_KING = "8/8/8/8/8/2k5/8/K6q w - - {clock} 120"   # white to move, a bare king: never zeroes
_RA8_MATE = "6k1/8/6K1/8/8/8/8/R7 w - - {clock} 120"     # Ra8# on the move


_DRAW = tbmod._DRAW_LOGITS.tolist()


@pytest.mark.parametrize(("fen", "clock", "wdl", "dtz", "draw_rule", "value", "solved", "probed"), [
    # MINOR 1 of the #1622 review: under threefold the clock-99 claim no longer
    # draws the leaf, but the draw is certain anyway (a1a2 reaches clock 100):
    # the DTZ bound keeps it -- as the draw VALUE, not a solved status (MINOR 1
    # of the follow-up's review: strict adjudication plays it on). Under
    # claimable the claim decides, solved, with no query.
    (_BARE_KING, 99, -2, -20, "threefold", _DRAW, None, True),
    (_BARE_KING, 99, -2, -20, "claimable", _DRAW, [2], False),
    # Below clock 99 the bound decides under threefold only; claimable keeps its
    # legacy answer (unresolved), byte-identical.
    (_BARE_KING, 90, -2, -20, "threefold", _DRAW, None, True),
    (_BARE_KING, 90, -2, -20, "claimable", None, None, True),
    # Its exact edge: |dtz| + clock = 100 stays unresolved (a stored DTZ can be
    # one ply short), 101 is a draw.
    (_BARE_KING, 80, -2, -20, "threefold", None, None, True),
    (_BARE_KING, 81, -2, -20, "threefold", _DRAW, None, True),
    # The winning side: a win whose DTZ cannot fit is a draw; Codex's mate in
    # one at clock 99 (|dtz| = 1) stays with the net -- never valued a draw, and
    # never proved won either (the decisive direction is not used).
    (_RA8_MATE, 90, 2, 15, "threefold", _DRAW, None, True),
    (_RA8_MATE, 99, 2, 1, "threefold", None, None, True),
    (_RA8_MATE, 98, 2, 1, "threefold", None, None, True),
])
def test_the_threefold_search_probe_keeps_the_draws_its_dtz_proves(
    fen: str, clock: int, wdl: int, dtz: int, draw_rule: str,
    value: list[float] | None, solved: list[int] | None, probed: bool,
) -> None:
    leaf = chess.Board(fen.format(clock=clock))
    assert leaf.outcome(claim_draw=False) is None
    fake_tb = FakeProbe(wdl, dtz)
    fake_tb.wdl = {"KQRvKBN": object()}  # capacity only: rule50_aware demands 6-man tables
    fake_tb.dtz = {"KQRvKBN": object()}
    probe = tbmod.SyzygyProbe("fake", max_pieces=6, rule50_aware=True, tablebase=typed_probe(fake_tb),
                              draw_rule=draw_rule)
    tree = FakeTree(FakeCBoard(leaf))
    logits = np.zeros((1, 3), dtype=np.float32)
    _tb_override(cast(Any, tree), probe, logits)
    assert logits.tolist() == ([[0.0, 0.0, 0.0]] if value is None else [value])  # None: the net's WDL is kept
    assert (None if tree.marked is None else tree.marked[1].tolist()) == solved
    assert probe.hits == (value is not None)
    assert fake_tb.calls == (["wdl", "dtz"] if probed else [])


_GRID_BOARDS = [_BARE_KING, _RA8_MATE]
_GRID_TABLES = [(2, 1), (2, 3), (2, 15), (2, 20), (-2, -1), (-2, -20), (1, 101), (0, 0), (-1, -101)]
_GRID_CLOCKS = [0, 1, 50, 80, 81, 85, 90, 97, 98, 99, 100]


@pytest.mark.parametrize("draw_rule", ["claimable", "threefold"])
def test_every_solved_search_leaf_is_what_adjudication_would_say(draw_rule: str) -> None:
    # MINOR 1 of the follow-up's review: strict adjudication runs on every live
    # game at every step, so the strict collect relies on a solved leaf being
    # exactly what adjudication returns for that position -- a solved status
    # adjudication leaves open can become a reused root with no proven move
    # (the emergency solved-root path). The DTZ bound's draws are therefore a
    # value only, and only where adjudication plays on.
    for fen in _GRID_BOARDS:
        for wdl, dtz in _GRID_TABLES:
            if (wdl > 0) != (fen == _RA8_MATE) and wdl not in (-1, 0, 1):
                continue  # keep the TB answer consistent with whose move it is
            for clock in _GRID_CLOCKS:
                leaf = chess.Board(fen.format(clock=clock))
                fake_tb = FakeProbe(wdl, dtz)
                fake_tb.wdl = {"KQRvKBN": object()}
                fake_tb.dtz = {"KQRvKBN": object()}
                probe = tbmod.SyzygyProbe("fake", max_pieces=6, rule50_aware=True,
                                          tablebase=typed_probe(fake_tb), draw_rule=draw_rule)
                tree = FakeTree(FakeCBoard(leaf))
                logits = np.zeros((1, 3), dtype=np.float32)
                _tb_override(cast(Any, tree), probe, logits)
                adjudicated = tbmod.rule50_match_status(leaf, typed_probe(FakeProbe(wdl, dtz)), draw_rule=draw_rule)
                solved = None if tree.marked is None else int(tree.marked[1][0])
                where = (fen, wdl, dtz, clock, draw_rule)
                assert solved == adjudicated, where
                if solved is None and logits.any():
                    # A value-only leaf: the bound's draw, under a non-legacy rule only.
                    assert draw_rule == "threefold", where
                    assert logits.tolist() == [_DRAW], where
                    assert abs(wdl) == 2, where
                    assert clock > 0, where
                    assert abs(dtz) + clock >= 101, where


def test_adjudication_does_not_use_the_search_probes_dtz_bound() -> None:
    # The bound is a search-leaf value: a game adjudicated at clock 90 with a
    # TB win still plays on (the strict collect, arena and match keep their rule).
    leaf = chess.Board(_BARE_KING.format(clock=90))
    for rule in ("threefold", "claimable"):
        assert tbmod.rule50_match_status(leaf, typed_probe(FakeProbe(-2, -20)), draw_rule=rule) is None
        assert tbmod.rule50_match_result(leaf, typed_probe(FakeProbe(-2, -20)), draw_rule=rule) is None
        assert tbmod.rule50_match_status_given(leaf, typed_probe(FakeProbe(-2, -20)), None) is None
    assert tbmod.rule50_match_status_and_dtz_draw(leaf, typed_probe(FakeProbe(-2, -20)), None) == (None, True)
    # The second value never qualifies a resolved status, nor the edge.
    assert tbmod.rule50_match_status_and_dtz_draw(
        chess.Board(_BARE_KING.format(clock=80)), typed_probe(FakeProbe(-2, -20)), None) == (None, False)
    assert tbmod.rule50_match_status_and_dtz_draw(
        chess.Board(_BARE_KING.format(clock=0)), typed_probe(FakeProbe(-2, -20)), None) == (-1, False)
    assert tbmod.rule50_match_status_and_dtz_draw(
        chess.Board(_BARE_KING.format(clock=50)), typed_probe(FakeProbe(-1, -101)), None) == (2, False)


def test_the_draw_rule_is_read_only_by_the_rule50_aware_probe() -> None:
    # The legacy probe has no natural-outcome check: a rule passed to it would
    # be accepted and ignored, so it is refused; an unknown rule is refused too.
    with pytest.raises(ValueError, match="rule50-aware"):
        tbmod.SyzygyProbe("fake", max_pieces=6, draw_rule="threefold")
    fake_tb = FakeProbe(2, 1)
    fake_tb.wdl = {"KQRvKBN": object()}
    fake_tb.dtz = {"KQRvKBN": object()}
    with pytest.raises(ValueError, match="draw_rule"):
        tbmod.SyzygyProbe("fake", max_pieces=6, rule50_aware=True, tablebase=typed_probe(fake_tb),
                          draw_rule="twofold")


def test_rule50_probe_requires_explicit_tablebase() -> None:
    with pytest.raises(tbmod.MatchTablebaseError, match="explicitly opened"):
        tbmod.SyzygyProbe("fake", max_pieces=6, rule50_aware=True)
    with pytest.raises(ValueError, match="cursed_as_draw"):
        tbmod.SyzygyProbe("fake", max_pieces=6, rule50_aware=True, cursed_as_draw=False)
    with pytest.raises(TypeError, match="rule50_aware"):
        tbmod.SyzygyProbe("fake", max_pieces=6, rule50_aware=cast(Any, 1))


def test_rule50_search_probe_raises_on_missing_eligible_dtz() -> None:
    class MissingDtz(FakeProbe):
        def probe_dtz(self, _board: chess.Board) -> int:
            raise chess.syzygy.MissingTableError("missing DTZ")

    fake_tb = MissingDtz(2, 1)
    fake_tb.wdl = {"KQRvKBN": object()}
    fake_tb.dtz = {"KQRvKBN": object()}
    probe = tbmod.SyzygyProbe("fake", max_pieces=6, rule50_aware=True, tablebase=typed_probe(fake_tb))
    leaf = FakeCBoard(chess.Board("6nk/7p/8/8/8/8/8/KQR5 b - - 0 1"))
    logits = np.zeros((1, 3), dtype=np.float32)
    solved = np.zeros(1, dtype=np.int8)
    with pytest.raises(tbmod.MatchTablebaseError, match="missing eligible"):
        probe.apply(cast(Any, [leaf]), logits, solved_out=solved)
    assert solved.tolist() == [0]
    assert logits.tolist() == [[0.0, 0.0, 0.0]]
