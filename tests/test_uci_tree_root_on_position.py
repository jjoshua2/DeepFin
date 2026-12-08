"""#1831 slice 5: the search tree's root is moved on `Position`.

`Engine._sync_tree_root` and the ponderhit hand `SearchWorker.advance_root`
the engine's `Position` (the tree's root) and UCI strings -- the engine
position's own moves, so a king-takes-rook castle arrives as the castle --
and the ponder tiers read the ponder tree with `child_bestmove` on the ponder
root's `Position`. No python-chess board is built for either.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

import chess
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.position import Position, from_fen, startpos
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import Deadline, SearchWorker
from tests.test_uci_compliance_p2 import _go, _Out, _tiny_worker

pytestmark = pytest.mark.usefixtures("close_thread_owners")


@pytest.fixture
def capture(monkeypatch: pytest.MonkeyPatch) -> _Out:
    out = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=out, stderr=out))
    return out


def _spy_advance(monkeypatch: pytest.MonkeyPatch, worker: SearchWorker) -> list[tuple[str, list[str]]]:
    """(the root's FEN, the moves) per `advance_root` call; the root is a `Position`."""
    calls: list[tuple[str, list[str]]] = []
    real = worker.advance_root

    def advance_root(root: Any, moves: Any) -> bool:
        assert isinstance(root, Position), type(root)
        calls.append((root.fen(), list(moves)))
        return real(root, moves)

    monkeypatch.setattr(worker, "advance_root", advance_root)
    return calls


def _fen_after(*moves: str) -> str:
    position = startpos()
    for move in moves:
        position.push(move)
    return position.fen()


def test_the_tree_root_is_synced_from_the_position(monkeypatch, capture: _Out) -> None:
    """The second go descends from the applied prefix (e4 e5) by the engine
    position's own moves: the king-takes-rook castle the GUI sent (``e1h1``)
    arrives as ``e1g1``. A ponder go then stops one ply short of its line."""
    engine = Engine(_tiny_worker())
    try:
        calls = _spy_advance(monkeypatch, engine._worker)
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5"))
        _go(engine, "go nodes 16")
        engine.dispatch(parse_command(
            "position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1h1"))
        _go(engine, "go nodes 16")
        assert calls[-1] == (_fen_after("e2e4", "e7e5"), ["g1f3", "b8c6", "f1c4", "g8f6", "e1g1"])
        engine.dispatch(parse_command(
            "position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1h1 f8c5 d2d3"))
        engine.dispatch(parse_command("go ponder"))
        engine.dispatch(parse_command("stop"))
        thread = engine._search_thread
        if thread is not None:
            thread.join(10)
    finally:
        engine.close()
    after_castle = ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1")
    assert calls[-1] == (_fen_after(*after_castle), ["f8c5"]), calls
    assert len(capture.bestmoves()) == 3, capture.lines


def test_a_ponderhit_advances_the_ponder_root_position(monkeypatch, capture: _Out) -> None:
    """`ponderhit` descends the ponder tree from the ponder root's `Position`
    (the line before the predicted reply) by that reply."""
    engine = Engine(_tiny_worker())
    try:
        calls = _spy_advance(monkeypatch, engine._worker)
        engine.dispatch(parse_command("position startpos moves e2e4 e7e5 g1f3"))
        started_runs = len(calls)
        engine.dispatch(parse_command("go ponder wtime 60000 btime 60000"))
        deadline = time.monotonic() + 10
        while engine._worker._tree is None and time.monotonic() < deadline:
            time.sleep(0.01)  # the ponder phase has a tree before the ponderhit
        time.sleep(0.05)
        engine.dispatch(parse_command("ponderhit"))
        thread = engine._search_thread
        if thread is not None:
            thread.join(10)
    finally:
        engine.close()
    assert capture.bestmoves(), capture.lines
    assert calls[started_runs:][-1] == (_fen_after("e2e4", "e7e5"), ["g1f3"]), calls


def test_a_move_that_is_not_legal_at_the_root_falls_off_the_tree() -> None:
    """`advance_root` and `child_bestmove` read moves on `Position`: an
    illegal or malformed one is no child -- False / None, never an exception."""
    worker = _tiny_worker()
    try:
        worker.run(chess.Board(), stop_event=threading.Event(), deadline=Deadline(None), max_nodes=64)
        root = startpos()
        for move in ("e2e5", "zz", "0000", "e1h1"):
            assert worker.child_bestmove(root, move) is None, move
            assert worker.advance_root(root, [move]) is False, move
        assert worker.advance_root(from_fen(chess.STARTING_FEN), []) is True
    finally:
        worker.close()


_EP_ROOT = ("e2e4", "a7a6", "e4e5", "d7d5")  # e5xd6 en passant is legal: the FEN names d6


@pytest.mark.parametrize(("tree_moves", "wrong_fen"), [
    ((), "rnbqkbnr/1ppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),  # only the pieces: no a7 pawn
    ((), "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w Qkq - 0 1"),   # only castling rights
    ((), "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"),  # only the side to move
    (_EP_ROOT, "rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3"),  # only the ep square
], ids=["pieces", "castling", "side", "en-passant"])
def test_advance_root_from_a_root_that_is_not_the_trees_resets(
    monkeypatch, caplog, tree_moves: tuple[str, ...], wrong_fen: str,
) -> None:
    """`advance_root` walks only from the tree's own root (`child_bestmove`
    refuses the same). Handed a position differing in ONE FEN field -- the
    pieces, the castling rights, the side to move or the en-passant square --
    it answers False (the caller resets the tree) and warns once per process.
    The walked move is an expanded child of the tree's root, so only the
    guard can refuse it."""
    from chess_anti_engine.uci import search as search_module

    monkeypatch.setattr(search_module, "_ADVANCE_ROOT_MISMATCH_WARNED", [False])
    worker = _tiny_worker()
    tree_board = chess.Board()
    for move in tree_moves:
        tree_board.push_uci(move)
    tree_root = from_fen(tree_board.fen())
    wrong = from_fen(wrong_fen)
    assert wrong.fen() != tree_root.fen()
    assert sum(a != b for a, b in zip(wrong.fen().split(), tree_root.fen().split(), strict=True)) == 1
    try:
        worker.run(tree_board, stop_event=threading.Event(), deadline=Deadline(None), max_nodes=256)
        expanded = [m for m in tree_root.legal_moves() if worker.child_bestmove(tree_root, m) is not None]
        assert expanded, "no expanded root child to walk into"
        move = expanded[0]
        with caplog.at_level("WARNING", logger=search_module._log.name):
            assert worker.advance_root(wrong, [move]) is False
            assert worker.advance_root(wrong, [move]) is False
        warned = [r for r in caplog.records if "is not the tree's root" in r.getMessage()]
        assert len(warned) == 1
        assert worker.advance_root(tree_root, [move]) is True  # control: the tree's own root
    finally:
        worker.close()
