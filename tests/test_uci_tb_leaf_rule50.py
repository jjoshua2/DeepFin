"""The UCI leaf probe's 50-move rule on the committed 3-man fixture (runs in CI).

``CLeafProbe`` hands `tablebase.rule50_leaf_status` the leaf's DTZ at a
positive halfmove clock when a DTZ table covers the leaf, and keeps a
decisive answer only when the leaf's board knows every position since the
last zeroing move with none repeated (``CBoard.repetition_free_since_zeroing``).
These tests pin both review findings on #1619:

* the edge: decisive at ``|dtz| + clock <= 99``, a draw at ``>= 101``, no
  answer at exactly 100 (a stored DTZ can be one ply short);
* repetition history: a repeat since the zeroing move can turn a short DTZ
  into a threefold draw, so such a leaf, and a leaf whose run is unknown (a
  FEN with a positive clock), gets no win/loss; its 50-move draw stands (a
  repeat only adds draws).

The leaves carry real move histories (``_with_history``), as the search's do:
the game moves the engine was given plus the tree path. This module imports
neither torch nor the engine, so it runs wherever the C extensions are built;
`test_the_reviewed_clock_99_leaves_are_not_proven` also needs real tables
(``CAE_SYZYGY_PATH``) and skips in CI.
"""
from __future__ import annotations

import random
import types
from collections.abc import Iterator
from pathlib import Path

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.moves.encode import move_to_index
from chess_anti_engine.tb import _tb_ext
from chess_anti_engine.uci import tb_leaf, tb_root
from chess_anti_engine.uci.tb_leaf import CLeafProbe
from tests.test_tb_prober import _TABLES, needs_tables

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "syzygy_3man"

_KRK = "8/8/8/4k3/8/8/3K4/3R4 {stm} - - {clock} 1"  # KRvK: White DTZ 23, Black DTZ -28
_KPK_DRAW = "8/8/8/8/4k3/8/4P3/4K3 w - - 60 1"
# Reviewer D / Codex on #1619: from the KRvK start, Black reaches clock 7 with
# WDL -2 and DTZ -28, yet f5e5 repeats the start a third time.
_REPEAT_LINE = ("d2e2", "e5f6", "e2d2", "f6e5", "d2c2", "e5f5", "c2d2")


@pytest.fixture(autouse=True)
def _no_c_tables_left_behind() -> Iterator[None]:
    tb_root.unload()
    yield
    tb_root.unload()


def _position_key(board: chess.Board) -> str:
    """Repetition identity: pieces, side to move, castling, legal ep."""
    return board.epd()


def _with_history(fen: str, plies: int, *, seed: int = 0) -> chess.Board:
    """A board at ``fen``'s position whose move stack is ``plies`` reversible
    moves from a clock-0 start, through positions that never repeat: its
    halfmove clock is ``plies`` and its whole run since the zeroing move is
    known. Built backwards by un-moving non-pawn pieces of the side that just
    moved, then replayed forwards (python-chess checks every move)."""
    target = chess.Board(fen)
    rng = random.Random(seed)
    for _attempt in range(100):
        cur = target.copy(stack=False)
        seen = {_position_key(cur)}
        moves: list[chess.Move] = []
        while len(moves) < plies:
            mover = not cur.turn
            options: list[tuple[chess.Board, chess.Move, str]] = []
            for square, piece in cur.piece_map().items():
                if piece.color != mover or piece.piece_type == chess.PAWN:
                    continue
                # A non-pawn piece's moves are symmetric: it came from a square it attacks.
                for source in cur.attacks(square):
                    if cur.piece_at(source) is not None:
                        continue
                    prev = cur.copy(stack=False)
                    prev.remove_piece_at(square)
                    prev.set_piece_at(source, piece)
                    prev.turn = mover
                    move = chess.Move(source, square)
                    key = _position_key(prev)
                    if key in seen or not prev.is_valid() or move not in prev.legal_moves:
                        continue
                    options.append((prev, move, key))
            if not options:
                break
            cur, move, key = rng.choice(options)
            seen.add(key)
            moves.append(move)
        if len(moves) < plies:
            continue
        cur.halfmove_clock = 0
        cur.fullmove_number = 1
        board = chess.Board(cur.fen())
        for move in reversed(moves):
            board.push(move)
        assert _position_key(board) == _position_key(target)
        assert board.halfmove_clock == plies
        return board
    raise AssertionError(f"no {plies}-ply repetition-free history found for {fen}")


def _leaf(stm: str, clock: int, *, seed: int = 0) -> CBoard:
    """The KRvK test position at ``clock`` with a known, repetition-free run."""
    board = _with_history(_KRK.format(stm=stm, clock=0), clock, seed=seed)
    cb = CBoard.from_board(board)
    assert int(cb.halfmove_clock) == clock
    assert cb.repetition_free_since_zeroing()
    return cb


def _status(probe: CLeafProbe, cb: CBoard, *, with_indices: bool) -> int:
    """``solved_out`` for one leaf; an unanswered leaf keeps the net's row."""
    net = np.full((2, 3), 0.25, dtype=np.float32)
    solved = np.zeros(1, dtype=np.int8)
    idx = np.array([1], dtype=np.int32) if with_indices else None
    probe.apply([cb], net, indices=idx, solved_out=solved)
    if solved[0] == 0:
        assert np.array_equal(net, np.full((2, 3), 0.25, dtype=np.float32))
    return int(solved[0])


def _pushed(start_fen: str, ucis: tuple[str, ...]) -> CBoard:
    """``ucis`` played on a CBoard with the C push, as the search's tree does."""
    board = chess.Board(start_fen)
    cb = CBoard.from_board(board)
    for uci in ucis:
        move = chess.Move.from_uci(uci)
        cb.push_index(int(move_to_index(move, board)))
        board.push(move)
    return cb


# -- the edge: |dtz| + clock <= 99 decisive, 100 unanswered, >= 101 a draw -----


@pytest.mark.parametrize("with_indices", [False, True])
def test_a_positive_clock_leaf_win_is_decided_by_its_dtz_with_the_conservative_edge(
    with_indices: bool,
) -> None:
    """KRvK, White to move, DTZ 23: a win through clock 76 (23 + 76 = 99), no
    answer at 77 (= 100: a stored DTZ can be one ply short, so this may be a
    50-move draw), a draw from 78. Black's DTZ -28: a loss through 71, no
    answer at 72, a draw from 73. Before the fix 77 and 72 were proven."""
    tables = tb_root.load(str(FIXTURE))
    assert tables.n_dtz > 0
    assert _tb_ext.probe_dtz_fen(_KRK.format(stm="w", clock=0)) == 23
    assert _tb_ext.probe_dtz_fen(_KRK.format(stm="b", clock=0)) == -28
    rule50 = CLeafProbe(tables, cursed_as_draw=True)
    white = {clock: _status(rule50, _leaf("w", clock), with_indices=with_indices)
             for clock in (0, 1, 76, 77, 78, 80)}
    assert white == {0: 1, 1: 1, 76: 1, 77: 0, 78: 2, 80: 2}
    black = {clock: _status(rule50, _leaf("b", clock), with_indices=with_indices)
             for clock in (0, 71, 72, 73)}
    assert black == {0: -1, 71: -1, 72: 0, 73: 2}
    # A draw is a draw at any clock, with or without a known run.
    drawn = CBoard.from_board(chess.Board(_KPK_DRAW))
    assert _status(rule50, drawn, with_indices=with_indices) == 2
    assert (rule50.hits, rule50.probes) == (9, 11)
    assert rule50.dtz_probes == 8  # every positive-clock win/loss; clock 0 and the draw need none
    # Without the 50-move rule the clock decides nothing.
    no_rule = CLeafProbe(tables, cursed_as_draw=False)
    assert _status(no_rule, _leaf("w", 80), with_indices=with_indices) == 1
    assert no_rule.dtz_probes == 0
    rule50.reset_counts()  # every per-search counter, DTZ probes included
    assert (rule50.hits, rule50.probes, rule50.dtz_probes) == (0, 0, 0)


def _wdl_only(tmp_path: Path, stems: tuple[str, ...]) -> str:
    """A copy of the fixture's WDL files for ``stems`` with no DTZ files."""
    out = tmp_path / "wdl_only"
    out.mkdir()
    for stem in stems:
        (out / f"{stem}.rtbw").write_bytes((FIXTURE / f"{stem}.rtbw").read_bytes())
    return str(out)


@pytest.mark.parametrize("with_indices", [False, True])
def test_without_a_dtz_table_a_positive_clock_win_is_no_tb_answer(
    tmp_path: Path, with_indices: bool,
) -> None:
    """WDL present, DTZ absent: the clock-0 rule (#1589) even with a known,
    repetition-free run -- decisive only at a reset clock, no TB answer at a
    positive one; a draw stays a draw."""
    tables = tb_root.load(_wdl_only(tmp_path, ("KRvK", "KPvK")))
    assert tables.n_dtz == 0
    rule50 = CLeafProbe(tables, cursed_as_draw=True)
    assert _status(rule50, _leaf("w", 0), with_indices=with_indices) == 1
    assert _status(rule50, _leaf("w", 1), with_indices=with_indices) == 0
    assert _status(rule50, _leaf("b", 40), with_indices=with_indices) == 0
    drawn = CBoard.from_board(chess.Board(_KPK_DRAW))
    assert _status(rule50, drawn, with_indices=with_indices) == 2
    assert (rule50.hits, rule50.probes, rule50.dtz_probes) == (2, 4, 0)


def test_a_batch_whose_dtz_answers_may_be_from_a_replaced_set_is_refused(monkeypatch) -> None:
    """``probe_dtz`` takes no generation: when the set changed during a batch
    that used it, the whole batch is refused like a stale WDL batch (no
    answers, all probes, one stale batch); a batch with no DTZ probe stands."""
    tables = tb_root.load(str(FIXTURE))
    rule50 = CLeafProbe(tables, cursed_as_draw=True)
    monkeypatch.setattr(rule50, "is_current", lambda: False)
    leaves = [_leaf("w", clock) for clock in (0, 40, 80)]
    net = np.full((3, 3), 0.25, dtype=np.float32)
    solved = np.zeros(3, dtype=np.int8)
    assert rule50.apply(leaves, net, solved_out=solved) == 0
    assert solved.tolist() == [0, 0, 0]
    assert np.array_equal(net, np.full((3, 3), 0.25, dtype=np.float32))
    assert (rule50.hits, rule50.probes, rule50.stale_batches) == (0, 3, 1)
    assert rule50.apply(leaves[:1], net, solved_out=solved) == 1  # clock 0: no DTZ used


# -- repetition history ---------------------------------------------------------


@pytest.mark.parametrize("with_indices", [False, True])
def test_a_repeat_since_the_zeroing_move_leaves_a_positive_clock_win_unanswered(
    with_indices: bool,
) -> None:
    """Codex's line (reproduced by reviewer D): the leaf reads LOSS by DTZ
    (28 + 7 <= 99) but is a draw, because Black's f5e5 repeats the start a
    third time. It was SOLVED_LOSS; now it keeps the net's WDL. The same
    position with a repetition-free run of the same length is still a proven
    loss, so the guard, not the edge, is what withholds it. The guard
    withholds only the win/loss: the same repeat at clock 73 (28 + 73 = 101)
    is still answered as the 50-move draw."""
    start = _KRK.format(stm="w", clock=0)
    board = chess.Board(start)
    for uci in _REPEAT_LINE:
        board.push_uci(uci)
    assert board.halfmove_clock == 7
    assert board.turn == chess.BLACK
    claim = board.copy()
    claim.push_uci("f5e5")
    assert claim.is_repetition(3)  # the line is a draw for Black
    tables = tb_root.load(str(FIXTURE))
    rule50 = CLeafProbe(tables, cursed_as_draw=True)
    for leaf in (CBoard.from_board(board), _pushed(start, _REPEAT_LINE)):
        assert _tb_ext.probe_wdl(leaf) == -2
        assert _tb_ext.probe_dtz(leaf) == -28
        assert not leaf.repetition_free_since_zeroing()
        assert _status(rule50, leaf, with_indices=with_indices) == 0
    control = CBoard.from_board(_with_history(board.fen(), 7, seed=3))
    assert control.repetition_free_since_zeroing()
    assert _status(rule50, control, with_indices=with_indices) == -1
    late = _with_history(start, 66, seed=5)  # a known run, then the repeat line
    for uci in _REPEAT_LINE:
        late.push_uci(uci)
    late_leaf = CBoard.from_board(late)
    assert int(late_leaf.halfmove_clock) == 73
    assert not late_leaf.repetition_free_since_zeroing()
    assert _status(rule50, late_leaf, with_indices=with_indices) == 2
    assert (rule50.hits, rule50.probes, rule50.dtz_probes) == (2, 4, 4)


@pytest.mark.parametrize("with_indices", [False, True])
def test_a_leaf_that_repeats_an_earlier_position_is_unanswered(with_indices: bool) -> None:
    """The leaf itself is a twofold (reachable when the search's repetition
    rule is ``in_tree_twofold`` and the earlier occurrence predates the root):
    White DTZ 23 at clock 4 fits the clock, but no DTZ answer is given."""
    start = _KRK.format(stm="w", clock=0)
    leaf = _pushed(start, ("d2e2", "e5f6", "e2d2", "f6e5"))
    assert leaf.is_repetition()
    assert int(leaf.halfmove_clock) == 4
    assert not leaf.repetition_free_since_zeroing()
    rule50 = CLeafProbe(tb_root.load(str(FIXTURE)), cursed_as_draw=True)
    assert _status(rule50, leaf, with_indices=with_indices) == 0
    assert (rule50.hits, rule50.probes, rule50.dtz_probes) == (0, 1, 1)


@pytest.mark.parametrize("with_indices", [False, True])
def test_a_leaf_whose_run_since_the_zeroing_move_is_unknown_gets_no_dtz_win(
    with_indices: bool,
) -> None:
    """A FEN with a positive clock and no (or too few) moves: the positions
    before it are unknown, so a repeat cannot be ruled out. Its win/loss is
    unanswered until a zeroing move (with the run known it is decided); its
    50-move draw is answered. The boundary is exact: a window one position
    short (the position before a clock-1 FEN) is unknown too."""
    rule50 = CLeafProbe(tb_root.load(str(FIXTURE)), cursed_as_draw=True)
    bare = CBoard.from_board(chess.Board(_KRK.format(stm="b", clock=7)))
    assert not bare.repetition_free_since_zeroing()
    assert _status(rule50, bare, with_indices=with_indices) == 0
    one_short = CBoard.from_board(chess.Board(_KRK.format(stm="w", clock=1)))  # 23 + 1 fits
    assert not one_short.repetition_free_since_zeroing()
    assert _status(rule50, one_short, with_indices=with_indices) == 0
    assert not _pushed(_KRK.format(stm="w", clock=1), ("d1a1",)).repetition_free_since_zeroing()
    assert _pushed(_KRK.format(stm="w", clock=0), ("d1a1",)).repetition_free_since_zeroing()
    partial = chess.Board(_KRK.format(stm="w", clock=5))
    partial.push_uci("d1a1")  # 1 known ply of a 6-ply run
    assert not CBoard.from_board(partial).repetition_free_since_zeroing()
    assert _status(rule50, CBoard.from_board(partial), with_indices=with_indices) == 0
    assert _status(rule50, _leaf("b", 7), with_indices=with_indices) == -1
    late = CBoard.from_board(chess.Board(_KRK.format(stm="b", clock=73)))  # 28 + 73 = 101
    assert not late.repetition_free_since_zeroing()
    assert _status(rule50, late, with_indices=with_indices) == 2
    assert (rule50.hits, rule50.probes, rule50.dtz_probes) == (2, 5, 5)


@pytest.mark.parametrize("with_indices", [False, True])
def test_without_the_50_move_rule_a_repeat_still_withholds_a_positive_clock_win(
    with_indices: bool,
) -> None:
    """``Syzygy50MoveRule`` off: the clock bounds nothing, but a threefold is
    still a draw. Reviewer D's line read SOLVED_LOSS in this mode; it now
    keeps the net's WDL, and so does a FEN with a positive clock and no moves.
    A known, repetition-free run is a proven loss at any clock (no DTZ needed),
    clock 0 needs no history, and a draw stays a draw."""
    no_rule = CLeafProbe(tb_root.load(str(FIXTURE)), cursed_as_draw=False)
    start = _KRK.format(stm="w", clock=0)
    board = chess.Board(start)
    for uci in _REPEAT_LINE:
        board.push_uci(uci)
    for leaf in (CBoard.from_board(board), _pushed(start, _REPEAT_LINE)):
        assert not leaf.repetition_free_since_zeroing()
        assert _status(no_rule, leaf, with_indices=with_indices) == 0
    control = CBoard.from_board(_with_history(board.fen(), 7, seed=3))
    assert _status(no_rule, control, with_indices=with_indices) == -1
    assert _status(no_rule, _leaf("b", 80), with_indices=with_indices) == -1  # 28 + 80 > 100
    bare = CBoard.from_board(chess.Board(_KRK.format(stm="b", clock=7)))
    assert _status(no_rule, bare, with_indices=with_indices) == 0
    clock_0 = CBoard.from_board(chess.Board(_KRK.format(stm="b", clock=0)))
    assert _status(no_rule, clock_0, with_indices=with_indices) == -1
    drawn = CBoard.from_board(chess.Board(_KPK_DRAW))  # clock 60, no moves
    assert _status(no_rule, drawn, with_indices=with_indices) == 2
    assert (no_rule.hits, no_rule.probes, no_rule.dtz_probes) == (4, 7, 0)


@pytest.mark.parametrize(("code", "solved"), [(3, 1), (1, -1)])
def test_without_the_50_move_rule_a_repeat_withholds_a_cursed_win_or_blessed_loss(
    monkeypatch: pytest.MonkeyPatch, code: int, solved: int,
) -> None:
    """Rule off, a cursed win / blessed loss (WDL +-1) is a result too, and
    the repetition guard covers it as it covers +-2. The 3-man fixture has
    no cursed material, so a stand-in for the C WDL batch answers ``code``
    (WDL ``code - 2``) for every board and passes the real table generation
    through. With the rule on the same answer is a draw at any clock, even
    on the repeat line."""
    tables = tb_root.load(str(FIXTURE))
    real = tb_leaf._tb_ext

    def probe_wdl_batch(boards: list[CBoard], generation: int) -> bytes | None:
        return bytes([code] * len(boards)) if generation == real.generation() else None

    monkeypatch.setattr(tb_leaf, "_tb_ext", types.SimpleNamespace(
        probe_wdl_batch=probe_wdl_batch, generation=real.generation,
        probe_dtz=real.probe_dtz,
    ))
    start = _KRK.format(stm="w", clock=0)
    board = chess.Board(start)
    for uci in _REPEAT_LINE:
        board.push_uci(uci)
    repeat = CBoard.from_board(board)
    assert not repeat.repetition_free_since_zeroing()
    control = CBoard.from_board(_with_history(board.fen(), 7, seed=3))
    bare = CBoard.from_board(chess.Board(_KRK.format(stm="b", clock=7)))
    clock_0 = CBoard.from_board(chess.Board(_KRK.format(stm="b", clock=0)))
    no_rule = CLeafProbe(tables, cursed_as_draw=False)
    got = [_status(no_rule, cb, with_indices=False)
           for cb in (repeat, _pushed(start, _REPEAT_LINE), control, bare, clock_0)]
    assert got == [0, 0, solved, 0, solved]
    assert (no_rule.hits, no_rule.probes, no_rule.dtz_probes) == (2, 5, 0)
    rule50 = CLeafProbe(tables, cursed_as_draw=True)
    assert [_status(rule50, cb, with_indices=True) for cb in (repeat, bare, control)] == [2, 2, 2]
    assert rule50.dtz_probes == 0


# Reviewer D on #1619, on the production tables: stored WDL -2 / DTZ -1, one
# ply short. At clock 99 every king move reaches clock 100 (a 50-move draw);
# the `<= 100` rule answered LOSS.
_REVIEWED_CLOCK_99 = (
    "8/8/8/5K2/1nR4k/8/8/8 b - - 0 1",  # KRvKN
    "8/7K/8/P6P/1k6/p7/8/8 w - - 0 1",  # KPPvKP
)


@needs_tables
@pytest.mark.parametrize("fen", _REVIEWED_CLOCK_99)
def test_the_reviewed_clock_99_leaves_are_not_proven(fen: str) -> None:
    """The reviewer's two leaves with a known, repetition-free run (so only
    the edge decides): no TB answer at clock 99 (1 + 99 = 100), the loss at
    clock 98. Needs real tables (CI ships only the 3-man fixture)."""
    assert _TABLES is not None
    tables = tb_root.load(_TABLES)
    if _tb_ext.probe_dtz_fen(fen) is None:
        pytest.skip(f"no DTZ table for {fen} in {_TABLES}")
    assert _tb_ext.probe_wdl_fen(fen) == -2
    assert _tb_ext.probe_dtz_fen(fen) == -1
    probe = CLeafProbe(tables, cursed_as_draw=True)
    at_99 = CBoard.from_board(_with_history(fen, 99, seed=1))
    assert int(at_99.halfmove_clock) == 99
    assert at_99.repetition_free_since_zeroing()
    assert _status(probe, at_99, with_indices=False) == 0
    at_98 = CBoard.from_board(_with_history(fen, 98, seed=2))
    assert _status(probe, at_98, with_indices=False) == -1
    assert (probe.hits, probe.probes, probe.dtz_probes) == (1, 2, 2)


def test_repetition_free_since_zeroing_matches_python_chess() -> None:
    """``CBoard.repetition_free_since_zeroing`` against an independent
    python-chess oracle, on random games with pawn moves, captures, castling,
    repeats and FENs with positive clocks (one of them a window exactly one
    position short), for boards built by ``from_board`` and by the C push.
    Oracle: the run since the zeroing move is known (a zeroing move was
    played, or the start FEN's clock was 0) and no position in it, the
    current one included, occurs twice."""
    rng = random.Random(20261202)
    starts = (
        "8/8/8/4k3/8/8/3K4/3R4 w - - 0 1",
        "8/8/8/4k3/8/8/3K4/3R4 b - - 9 1",
        "8/8/8/4k3/8/8/3K4/3R4 w - - 1 1",  # the window one position short
        "8/3k4/8/1p1P4/1P1K4/8/7r/7R w - - 0 1",
        "8/3k4/8/1p1P4/1P1K4/8/7r/7R w - - 3 1",
        "4k3/8/8/3pP3/8/8/8/4K2R w - d6 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",  # rights that castling and rook moves drop
    )
    seen_classes = {True: 0, False: 0}
    for game in range(240):
        start = starts[game % len(starts)]
        board = chess.Board(start)
        cb = CBoard.from_board(board)
        start_clock = board.halfmove_clock
        keys = [_position_key(board)]
        zeroed = False
        for _ply in range(rng.randrange(1, 40)):
            legal = list(board.legal_moves)
            if not legal:
                break
            # Mostly king/rook shuffles, so repeats are common.
            quiet = [m for m in legal if not board.is_zeroing(m)]
            move = rng.choice(quiet if quiet and rng.random() < 0.85 else legal)
            if board.is_zeroing(move):
                zeroed = True
                keys = []
            cb.push_index(int(move_to_index(move, board)))
            board.push(move)
            keys.append(_position_key(board))
            known = zeroed or start_clock == 0
            want = known and len(keys) == len(set(keys))
            assert cb.repetition_free_since_zeroing() == want, (start, board.move_stack)
            assert CBoard.from_board(board).repetition_free_since_zeroing() == want, (
                start, board.move_stack)
            seen_classes[want] += 1
    assert min(seen_classes.values()) > 200, seen_classes


def test_the_engine_startup_gate_requires_what_the_rule_calls(monkeypatch) -> None:
    """A build without ``CBoard.repetition_free_since_zeroing`` or
    ``_tb_ext.probe_dtz`` would fail mid-search; the engine's startup gate
    names each instead. The shared worker gate does not require them."""
    import chess_anti_engine.encoding._lc0_ext as lc0_ext
    from chess_anti_engine import ext_check
    from chess_anti_engine.uci import selfcheck as sc

    assert sc.uci_extension_problems() == []
    assert "repetition_free_since_zeroing" not in ext_check.REQUIRED_CBOARD_METHODS
    stand_in = type("CBoard", (), {
        m: None for m in dir(CBoard)
        if m != "repetition_free_since_zeroing" and not m.startswith("__")
    })
    monkeypatch.setattr(lc0_ext, "CBoard", stand_in)
    problems = sc.uci_extension_problems()
    assert any("CBoard.repetition_free_since_zeroing" in p for p in problems), problems
    monkeypatch.undo()
    real = ext_check.missing_symbols
    monkeypatch.setattr(
        ext_check, "missing_symbols",
        lambda name, symbols: (["probe_dtz"] if name == sc.TB_EXT and "probe_dtz" in symbols
                               else real(name, symbols)),
    )
    problems = sc.uci_extension_problems()
    assert any(p.startswith(f"{sc.TB_EXT} lacks probe_dtz") for p in problems), problems
