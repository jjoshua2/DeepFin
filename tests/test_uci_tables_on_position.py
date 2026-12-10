"""#1831 slice 8: the root tablebase (`uci/tb_root.py`), its give-up screen
(`uci/tb_screen.py`) and the tables' side of the search read the engine's
`Position`, and the engine keeps no python-chess projection of the GUI's
position.

Every converted reader is compared, on the same table set, with its board-era
code copied verbatim into `tests/_board_era_tables.py` (9906d3d, before this
slice): the per-move DTZ, the pick (with and without `searchmoves`), the
reported result, the leaf class of the root and of every child, whether the
root could be answered, the shortcut's whole `SearchResult` (ponder move
included), the screen's key and its whole outcome (root class, keeping moves
in order, refuted moves) with and without a prior order.

The table sets: the 3-man fixture in the repository (always), and the set
`CAE_SYZYGY_PATH` names (the production pair, by hand: CI ships no tables).
The corpus is `test_uci_tb_root_c._differential_boards` -- random roots of
every material class, the same roots just before the 50-move boundary,
en-passant roots, mates and stalemates in one, roots whose history makes a
child a threefold, cursed wins and blessed losses where the tables have them
-- plus roots with castling rights the gate must refuse.
"""
from __future__ import annotations

import os
import random
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.encoding.cboard_encode import encode_cboard
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.moves import POLICY_SIZE
from chess_anti_engine.position import Position, from_fen, startpos
from chess_anti_engine.tablebase import is_tb_eligible
from chess_anti_engine.uci import search as S
from chess_anti_engine.uci import tb_root
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import CmdSetOption, parse_command
from chess_anti_engine.uci.search import SearchWorker, _as_position, _try_tb_root_bestmove
from chess_anti_engine.uci.tb_root import RootTablebase, legal_in_generation_order, tables_root
from chess_anti_engine.uci.tb_screen import TbScreen, screen_key
from chess_anti_engine.uci.time_manager import Deadline
from tests import _board_era_tables as B
from tests.test_uci_compliance_p2 import _go, _Out, _tiny_worker
from tests.test_uci_search_root_on_position import _CORPUS
from tests.test_uci_tb_root_c import _differential_boards

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = str(REPO_ROOT / "tests" / "fixtures" / "syzygy_3man")
_ENV_TABLES = os.environ.get("CAE_SYZYGY_PATH", "").strip() or None

_SETS = [pytest.param(FIXTURE, id="fixture")]
if _ENV_TABLES is not None and _ENV_TABLES != FIXTURE:
    _SETS.append(pytest.param(_ENV_TABLES, id="CAE_SYZYGY_PATH"))

# Castling rights: Syzygy has no castling, so the gate refuses these (KRvK,
# KRvKR and the rook-less right python-chess's clean rights drop).
_CASTLING_ROOTS = (
    "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
    "r3k3/8/8/8/8/8/8/4K2R b Kq - 0 1",
    "4k3/8/8/8/8/8/8/R3K3 w Q - 3 20",
)


# Mates and a stalemate in one inside the 3-man fixture, and en-passant roots
# (4-man: answered only by a set with 4-man tables).
_EXTRA_ROOTS = (
    "6k1/8/6K1/8/8/8/8/R7 w - - 0 1",      # Ra8#
    "k7/8/1K6/8/8/8/8/7Q w - - 7 30",      # Qa8#, Qh8#, Qa1# ... and Qc7 stalemates
    "7k/8/6K1/8/8/8/8/1Q6 w - - 98 90",    # Qb8# at the 50-move boundary
    "8/8/8/3pP3/8/8/8/k6K w - d6 0 1",     # exd6 e.p. (KPvKP)
    "8/8/8/8/3Pp3/8/8/K6k b - d3 0 1",     # exd3 e.p. (KPvKP)
)


# KRvK with history (#1748): the DTZ-best win b1b7 lets the opponent complete
# a threefold; and a line where c2d2 alone (as `searchmoves`) hands one back.
_HISTORY_ROOTS = (
    ("6k1/1R6/8/8/8/8/8/K7 w - - 0 1", "b7b1 g8h8 b1b7 h8g8 b7b1 g8h8"),
    ("8/8/8/4k3/8/8/3K4/3R4 w - - 0 1", "d2e2 e5f6 e2d2 f6e5 d2c2 e5f5"),
)


def _history_board(fen: str, moves: str) -> chess.Board:
    board = chess.Board(fen)
    for uci in moves.split():
        board.push_uci(uci)
    return board


@pytest.fixture(autouse=True)
def _no_c_tables_left_behind() -> Iterator[None]:
    tb_root.unload()
    yield
    tb_root.unload()


# --- the tie order ----------------------------------------------------------------


def _random_game_boards(seed: int, games: int) -> list[chess.Board]:
    rng = random.Random(seed)
    out: list[chess.Board] = []
    for _ in range(games):
        board = chess.Board()
        for _ in range(rng.randrange(20, 160)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
            out.append(board.copy(stack=False))
    return out


@pytest.mark.parametrize("source", ["corpus", "games"])
def test_the_tie_order_is_python_chess_generation_order(source: str) -> None:
    """`legal_in_generation_order` lists `Position`'s legal moves in exactly
    the order python-chess generates them: every piece and pawn group, in
    and out of check, promotions, en passant (pinned too) and castling."""
    boards = list(_CORPUS) if source == "corpus" else _random_game_boards(18310, 120)
    seen = {"check": 0, "ep": 0, "promotion": 0, "castling": 0}
    for board in boards:
        want = [m.uci() for m in board.legal_moves]
        assert legal_in_generation_order(_as_position(board)) == want, board.fen()
        seen["check"] += board.is_check()
        seen["ep"] += any(board.is_en_passant(m) for m in board.legal_moves)
        seen["promotion"] += any(m.promotion for m in board.legal_moves)
        seen["castling"] += any(board.is_castling(m) for m in board.legal_moves)
    assert min(seen.values()) >= 3, seen


def test_the_gates_read_as_python_chess_does() -> None:
    """Men, eligibility (castling rights refused) and python-chess's
    ``is_game_over(claim_draw=False)`` on `Position`, over the corpus."""
    boards = list(_CORPUS) + [chess.Board(f) for f in _CASTLING_ROOTS]
    for board in boards:
        root = _as_position(board)
        assert tb_root.men(root) == chess.popcount(board.occupied), board.fen()
        assert tb_root.is_eligible(root) == is_tb_eligible(board), board.fen()
        assert tb_root._is_over(root) == board.is_game_over(claim_draw=False), board.fen()
    for fen in _CASTLING_ROOTS:
        assert not tb_root.is_eligible(from_fen(fen))


def test_the_tables_root_and_screen_key_are_the_board_eras() -> None:
    """`tables_root` holds what `_pychess_board` held (the moves since the
    last zeroing one, from the FEN before them), and the screen key is the
    one the board era computed, over the corpus -- whose histories include
    zeroing moves -- and for every root, its full history or not."""
    with_zeroing = 0
    for board in _CORPUS:
        root = _as_position(board)
        old = B._pychess_board(root)
        tables = tables_root(root)
        assert tables.fen(en_passant="fen") == old.fen(en_passant="fen"), board.fen()
        assert tables.move_history() == [m.uci() for m in old.move_stack], board.fen()
        assert screen_key(root) == screen_key(tables) == B.screen_key(old), board.fen()
        with_zeroing += len(tables.move_history()) < len(root.move_history())
    assert with_zeroing >= 5, with_zeroing


# --- the readers on real tables ---------------------------------------------------


def _boards(path: str) -> list[chess.Board]:
    loaded = tb_root.load(path)
    largest = min(loaded.largest_dtz, 6)
    per_class = 12 if path == FIXTURE else 4
    boards = _differential_boards(path, largest, seed=20261208, per_class=per_class)
    return (boards + [chess.Board(f) for f in _CASTLING_ROOTS + _EXTRA_ROOTS]
            + [_history_board(f, m) for f, m in _HISTORY_ROOTS])


def _order_pair(root: Position, board: chess.Board, logits: np.ndarray) -> tuple[Any, Any]:
    """The production `SearchWorker._prior_order` and the board-era one, on
    the same cached logits keyed to this root."""
    cfg = GumbelConfig()
    worker = SearchWorker.__new__(SearchWorker)
    worker._root_pol_logits = logits
    worker._root_pol_key = root.fen()
    worker._cfg = cfg
    old = B.BoardEraPrior(logits, board.fen(), cfg)
    return worker._prior_order, old._prior_order


def _screen_outcome(screen: Any) -> tuple[Any, ...]:
    return screen.root_status, list(screen.keeping), sorted(screen.refuted)


@pytest.mark.parametrize("path", _SETS)
def test_the_tables_read_a_position_as_they_read_the_board(path: str, capsys: pytest.CaptureFixture[str]) -> None:
    boards = _boards(path)
    loaded = tb_root.load(path)
    rng = random.Random(f"slice8:{path == FIXTURE}")
    counts = {"roots": 0, "answered": 0, "screened": 0, "handed_back": 0,
              "history": 0, "refused_castling": 0, "allowed": 0}
    for board in boards:
        root = _as_position(board)
        tables = tables_root(root)
        old_board = B._pychess_board(root)
        assert tables.fen() == old_board.fen()
        assert tables.move_history() == [m.uci() for m in old_board.move_stack]
        assert screen_key(tables) == screen_key(root) == B.screen_key(old_board)
        counts["roots"] += 1
        counts["history"] += bool(tables.move_history())
        counts["refused_castling"] += board.has_castling_rights(chess.WHITE) or board.has_castling_rights(
            chess.BLACK)
        for rule50 in (True, False):
            new_tb = RootTablebase(loaded, rule50=rule50)
            old_tb = B.BoardEraRootTablebase(loaded, rule50=rule50)
            where = (board.fen(), [m.uci() for m in board.move_stack], rule50)
            assert new_tb.could_answer(tables) == old_tb.could_answer(old_board), where
            assert new_tb.rule50_status(tables) == old_tb.rule50_status(old_board), where
            old_moves = old_tb.move_dtz(old_board)
            new_moves = new_tb.move_dtz(tables)
            assert new_moves == (None if old_moves is None else [(m.uci(), d) for m, d in old_moves]), where
            old_pick = old_tb.pick(old_board)
            assert new_tb.pick(tables) == (None if old_pick is None else (old_pick[0].uci(), *old_pick[1:])), where
            old_move = old_tb.root_move(old_board)
            assert new_tb.root_move(tables) == (None if old_move is None else (old_move[0].uci(), old_move[1])), where
            counts["answered"] += old_move is not None
            counts["handed_back"] += old_pick is not None and old_pick[2]
            legal = [m.uci() for m in board.legal_moves]
            if legal and old_moves is not None:
                allowed = frozenset(rng.sample(legal, rng.randrange(1, len(legal) + 1)))
                old_pick = old_tb.pick(old_board, allowed=allowed)
                assert new_tb.pick(tables, allowed=allowed) == (
                    None if old_pick is None else (old_pick[0].uci(), *old_pick[1:])), (where, allowed)
                counts["allowed"] += 1
                # With history, every move alone too (`searchmoves` one move:
                # a lone win that hands back a threefold is flagged a draw).
                for uci in legal if board.move_stack else ():
                    old_pick = old_tb.pick(old_board, allowed=frozenset({uci}))
                    assert new_tb.pick(tables, allowed=frozenset({uci})) == (
                        None if old_pick is None else (old_pick[0].uci(), *old_pick[1:])), (where, uci)
                    counts["handed_back"] += old_pick is not None and old_pick[2]
            for move in board.legal_moves:  # every child's leaf class
                child, old_child = tables.copy(), old_board.copy()
                child.push(move.uci())
                old_child.push(move)
                assert new_tb.rule50_status(child) == old_tb.rule50_status(old_child), (where, move.uci())
            for ponder in (False, True):
                new_short = _try_tb_root_bestmove(tables.copy(), root.copy(), new_tb, include_ponder=ponder)
                old_short = B._try_tb_root_bestmove(old_board.copy(), root.copy(), old_tb, include_ponder=ponder)
                assert new_short == old_short, (where, ponder)
            # The give-up screen, run here synchronously: unordered, then by
            # a prior with distinct and with tied logits.
            if old_tb.could_answer(old_board):
                for kind in ("none", "distinct", "tied"):
                    order_new = order_old = None
                    if kind != "none":
                        nrng = np.random.default_rng(len(counts) + counts["roots"])
                        # (1, N): the batch-of-one row the root eval caches.
                        logits = (nrng.normal(size=(1, POLICY_SIZE)) if kind == "distinct"
                                  else nrng.integers(0, 3, size=(1, POLICY_SIZE))).astype(np.float32)
                        order_new, order_old = _order_pair(tables, old_board, logits)
                        # The screen swallows an order that raises: prove both order.
                        ordered = order_new(tables, legal_in_generation_order(tables))
                        assert ordered is not None, where
                        assert sorted(ordered) == sorted(legal), where
                        old_ordered = order_old(old_board, list(old_board.legal_moves))
                        assert old_ordered is not None
                        assert ordered == [m.uci() for m in old_ordered], where
                    new_screen = TbScreen(tables, new_tb, order_new)
                    old_screen = B.BoardEraTbScreen(old_board, old_tb, order_old)
                    new_screen._run()
                    old_screen._run()
                    assert _screen_outcome(new_screen) == _screen_outcome(old_screen), (where, kind)
                counts["screened"] += 1
    with capsys.disabled():
        print(f"\ntables-on-Position parity ({'fixture' if path == FIXTURE else 'CAE_SYZYGY_PATH'}, "
              f"DTZ up to {loaded.largest_dtz}-man): {counts}")
    floors = {"roots": 60, "answered": 60, "screened": 30, "history": 10,
              "refused_castling": 3, "allowed": 60, "handed_back": 1}
    for name, floor in floors.items():
        assert counts[name] >= floor, (name, counts)


@pytest.mark.parametrize("path", _SETS)
def test_the_corpus_reaches_the_dtz_edge_cases(path: str) -> None:
    """What the comparison above covers: the 50-move boundary, en passant,
    mates in one and roots whose history makes a child a threefold on every
    set; cursed wins / blessed losses where the set has 5-man DTZ tables."""
    boards = _boards(path)
    loaded = tb_root.load(path)
    seen = {"clock>=90": 0, "ep": 0, "mate_in_1": 0, "threefold_child": 0, "cursed_or_blessed": 0}
    from chess_anti_engine.tb import _tb_ext

    for board in boards:
        seen["clock>=90"] += board.halfmove_clock >= 90
        seen["ep"] += any(board.is_en_passant(m) for m in board.legal_moves)
        threefold = mate = False
        for move in board.legal_moves:
            board.push(move)
            mate |= board.is_checkmate()
            threefold |= board.is_repetition(3)
            board.pop()
        seen["mate_in_1"] += mate
        seen["threefold_child"] += threefold
        if is_tb_eligible(board) and chess.popcount(board.occupied) <= loaded.largest:
            try:
                seen["cursed_or_blessed"] += _tb_ext.probe_wdl_fen(board.fen()) in (-1, 1)
            except ValueError:
                pass  # a position Fathom refuses (a mated root): no class
    floors = {"clock>=90": 10, "ep": 2, "mate_in_1": 3, "threefold_child": 3}
    if loaded.largest_dtz >= 5:
        floors["cursed_or_blessed"] = 3
    for name, floor in floors.items():
        assert seen[name] >= floor, (name, seen)


# --- thread ownership ------------------------------------------------------------


def test_the_screen_reads_its_own_copy_of_the_root() -> None:
    """The screen's helper reads only the `Position` it copied at start (a
    `Position` fills its move tables lazily): a later change to the
    caller's root never reaches it."""
    root = from_fen("8/8/8/4k3/8/8/8/KR6 w - - 0 1")
    screen = TbScreen(root, RootTablebase.__new__(RootTablebase))
    assert screen.root is not root
    before = screen.root.fen()
    root.push("b1b2")
    assert screen.root.fen() == before
    assert screen.root.move_history() == []


def test_the_bounded_probe_gets_its_own_copy_of_the_tables_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """The helper's tables root is a copy of the one the shortcut keeps (and
    hands its screen): never the same object."""
    built: list[Position] = []
    real_tables_root = S.tables_root

    def recording_tables_root(root: Position) -> Position:
        built.append(real_tables_root(root))
        return built[-1]

    probed: list[Position] = []
    real_try = S._try_tb_root_bestmove

    def recording_try(tables: Position, root: Position, *a: Any, **k: Any) -> Any:
        probed.append(tables)
        return real_try(tables, root, *a, **k)

    monkeypatch.setattr(S, "tables_root", recording_tables_root)
    monkeypatch.setattr(S, "_try_tb_root_bestmove", recording_try)
    worker = _tiny_worker()
    engine = Engine(worker)
    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value=FIXTURE))
        root = from_fen("8/8/8/4k3/8/8/8/KR6 w - - 0 1")
        assert worker._try_tb_shortcut(root, Deadline(10_000), None, include_ponder=False,
                                       stop_event=threading.Event()) is not None
        assert len(built) == 1
        assert len(probed) == 1
        assert probed[0] is not built[0]
        assert probed[0].fen() == built[0].fen()
    finally:
        engine.close()


# --- the engine's production path keeps no python-chess board ---------------------


def test_admission_and_a_tablebase_go_build_no_python_chess_board(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `position` (startpos with moves, then a FEN) and a `go` answered by
    the root tablebase construct no python-chess board and push no
    python-chess move: the engine reads its `Position` only (#1831 slice 8).
    Only an unreachable (tolerated) root still builds one, as the oracle of
    `_movegen_disagreement`."""
    import chess_anti_engine.uci.engine as engine_module

    out = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=out, stderr=sys.stderr))
    worker = _tiny_worker()
    engine = Engine(worker)
    built: list[str] = []
    real_init = chess.Board.__init__
    real_push = chess.Board.push

    def counting_init(self: chess.Board, *a: Any, **k: Any) -> None:
        built.append("Board")
        real_init(self, *a, **k)

    def counting_push(self: chess.Board, move: chess.Move) -> None:
        built.append(f"push {move.uci()}")
        real_push(self, move)

    try:
        engine.dispatch(CmdSetOption(name="SyzygyPath", value=FIXTURE))
        monkeypatch.setattr(chess.Board, "__init__", counting_init)
        monkeypatch.setattr(chess.Board, "push", counting_push)
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5 g1f3"))
        engine.dispatch(parse_command("position fen 8/8/8/4k3/8/8/8/KR6 w - - 0 1 moves b1b2 e5e6"))
        _go(engine, "go movetime 2000")
        assert out.bestmoves(), out.lines
        assert any(" tbhits " in ln for ln in out.lines if ln.startswith("info depth")), out.lines
        assert built == [], built
    finally:
        monkeypatch.undo()
        engine.close()


def test_the_warmups_encode_the_start_position_as_before() -> None:
    """`__main__`'s warm-ups encode `startpos().cboard()` (no python-chess
    board): the same planes as the python-chess start position they used."""
    for extra in ("v1", "v2_threats"):
        new = encode_cboard(startpos().cboard(), input_extra_features=extra)
        old = encode_cboard(CBoard.from_board(chess.Board()), input_extra_features=extra)
        assert np.array_equal(new, old), extra
