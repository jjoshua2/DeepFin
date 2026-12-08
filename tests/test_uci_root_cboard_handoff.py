"""The search's root board comes from the engine's `Position` (#1831 slice 3).

`Engine` hands `SearchWorker.run` its position's native board
(`root_cboard=self._position.cboard()`), and every root site copies it
(`SearchWorker._root_cboard`) instead of rebuilding one from the python-chess
projection's move stack. Checked from the consumer's side: what `run`
received, that no root site called `CBoard.from_board` during the go, and
that a go answers exactly as it does without the hand-off.
"""
from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import chess
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.mcts import gumbel_c
from chess_anti_engine.uci import root_parallel_gumbel
from chess_anti_engine.uci import search as search_module
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchWorker
from tests.test_uci_compliance_p2 import _go, _Out, _tiny_worker

# A history with repetitions (the knight shuffle), an en-passant capture and a
# castle, so the history planes and repetition stack carry something.
_LINES = (
    "position startpos moves e2e4 e7e5 g1f3 b8c6 f3g1 c6b8 g1f3 b8c6 f3g1 c6b8",
    "position fen r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1 moves e1g1 e8c8 a2a4 h7h5 a4a5 b7b5 a5b6",
    "position fen 4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1 moves e2e4",
)


def _evaluator() -> Any:
    import torch

    from chess_anti_engine.inference import DirectGPUEvaluator
    from chess_anti_engine.inference_dispatcher import ThreadSafeGPUDispatcher
    from chess_anti_engine.model import ModelConfig, build_model

    torch.manual_seed(0)
    model = build_model(ModelConfig(input_extra_features="v1", embed_dim=16, num_layers=1,
                                    num_heads=2, ffn_mult=2.0))
    model.eval()
    return ThreadSafeGPUDispatcher(DirectGPUEvaluator(model, device="cpu", max_batch=64, use_amp=False,
                                                      n_slots=2))


def _worker(path: str) -> SearchWorker:
    """A tiny worker on each search path that builds a root board."""
    worker = _tiny_worker()
    if path == "pucv":
        worker.set_use_pucv(True)
    elif path == "pucv_pool":
        worker.install_multi_gpu_pucv([_evaluator()], gather=8, as_factories=False)
    elif path == "rpg":
        worker.install_root_parallel_gumbel([_evaluator()], gather=8, as_factories=False)
    assert worker.realized_search_path() == path
    return worker


_PATHS = ("gumbel", "pucv", "pucv_pool", "rpg")


@pytest.fixture
def capture(monkeypatch: pytest.MonkeyPatch) -> _Out:
    out = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=out, stderr=out))
    return out


def _spy_run(monkeypatch: pytest.MonkeyPatch, worker: SearchWorker) -> list[CBoard | None]:
    """What `run` itself received as ``root_cboard``, one entry per call."""
    received: list[CBoard | None] = []
    real_run = worker.run

    def run(board: chess.Board, **kwargs: Any) -> Any:
        received.append(kwargs.get("root_cboard"))
        return real_run(board, **kwargs)

    monkeypatch.setattr(worker, "run", run)
    return received


def _count_from_board(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every `CBoard.from_board` call the search module, the Gumbel C path or
    the root-parallel pool makes (their module-level ``CBoard`` names,
    swapped for a counter)."""
    calls: list[str] = []

    def from_board(board: chess.Board) -> CBoard:
        calls.append(board.fen())
        return CBoard.from_board(board)

    monkeypatch.setattr(search_module, "CBoard", SimpleNamespace(from_board=from_board))
    monkeypatch.setattr(gumbel_c, "CBoard", SimpleNamespace(from_board=from_board))
    monkeypatch.setattr(root_parallel_gumbel, "CBoard", SimpleNamespace(from_board=from_board))
    return calls


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("line", _LINES)
def test_the_search_root_is_the_positions_native_board(monkeypatch, capture, line: str, path: str) -> None:
    engine = Engine(_worker(path))
    try:
        received = _spy_run(monkeypatch, engine._worker)
        engine.dispatch(parse_command(line))
        board = engine._board.copy()
        calls = _count_from_board(monkeypatch)
        _go(engine, "go nodes 24")
    finally:
        engine.close()
    assert capture.bestmoves(), capture.lines
    assert len(received) == 1, received
    assert received[0] is not None, received
    root = received[0]
    native = CBoard.from_board(board)
    assert (root.fen(), root.zobrist_hash, root.hist_len) == (native.fen(), native.zobrist_hash, native.hist_len)
    assert root.hist_len > 0
    assert calls == [], f"a root site rebuilt the board from python-chess: {calls}"


_VOLATILE = re.compile(r" (time|nps|hashfull) \d+")


def _answer(monkeypatch: pytest.MonkeyPatch, line: str, path: str, *, hand_off: bool) -> list[str]:
    out = _Out()
    with monkeypatch.context() as m:
        m.setattr(engine_module, "sys", SimpleNamespace(stdout=out, stderr=out))
        engine = Engine(_worker(path))
        try:
            if not hand_off:
                real_run = engine._worker.run

                def run(board: chess.Board, **kwargs: Any) -> Any:
                    kwargs["root_cboard"] = None
                    return real_run(board, **kwargs)

                m.setattr(engine._worker, "run", run)
            engine.dispatch(parse_command(line))
            _go(engine, "go nodes 48")
        finally:
            engine.close()
    return [_VOLATILE.sub("", ln) for ln in out.lines if ln.startswith(("info depth", "info string", "bestmove"))]


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("line", _LINES)
def test_a_go_answers_the_same_with_and_without_the_hand_off(monkeypatch, line: str, path: str) -> None:
    with_hand_off = _answer(monkeypatch, line, path, hand_off=True)
    without = _answer(monkeypatch, line, path, hand_off=False)
    assert with_hand_off, with_hand_off
    assert with_hand_off[-1].startswith("bestmove"), with_hand_off
    assert with_hand_off == without


def test_a_board_other_than_the_runs_is_rebuilt() -> None:
    """The hint is bound to the run's board object and its move count: a
    ponder phase's board, or the run's board after a push, is rebuilt."""
    worker = _tiny_worker()
    board = chess.Board()
    board.push_uci("e2e4")
    hint = CBoard.from_board(board)
    worker._root_cb_hint = (board, len(board.move_stack), hint)
    got = worker._root_cboard(board)
    assert got is not hint
    assert got.fen() == hint.fen()
    other = board.copy()
    assert worker._root_cboard(other).fen() == hint.fen()  # rebuilt, same position
    board.push_uci("e7e5")
    assert worker._root_cboard(board).fen() == CBoard.from_board(board).fen() != hint.fen()


# ── the pair is taken on the command thread, and checked in `run` ──────────
_LINE_A = "position startpos moves e2e4 e7e5"
_LINE_B = ("d2d4", "d7d5")  # another line of the same length


def _other_line() -> Any:
    from chess_anti_engine.position import startpos

    other = startpos()
    for move in _LINE_B:
        other.push(move)
    return other


def test_a_position_stored_after_the_go_never_reaches_the_search(monkeypatch, capture) -> None:
    """Review on #1850: `_run_one_phase` read `self._position` on the search
    thread, so a `_position` stored between the go and the phase start (a
    different line of equal length, `_board` not yet replaced) became the root
    board at every root site. `_handle_go` now takes the native board on the
    command thread beside the board it describes."""
    engine = Engine(_tiny_worker())
    try:
        received = _spy_run(monkeypatch, engine._worker)
        engine.dispatch(parse_command(_LINE_A))
        board = engine._board.copy()
        real_run_search = engine._run_search

        def run_search(*args: Any, **kwargs: Any) -> Any:
            engine._position = _other_line()  # the torn store, after the go was taken
            return real_run_search(*args, **kwargs)

        monkeypatch.setattr(engine, "_run_search", run_search)
        _go(engine, "go nodes 16")
    finally:
        engine.close()
    assert capture.bestmoves(), capture.lines
    (root,) = received
    assert root is not None
    native = CBoard.from_board(board)
    assert (root.fen(), root.zobrist_hash) == (native.fen(), native.zobrist_hash)


def test_a_root_board_of_another_position_is_dropped_with_a_warning(monkeypatch, capture, caplog) -> None:
    """The cheap check in `run`: a ``root_cboard`` that does not hold the
    searched board's position (here `_position` and `_board` torn at the go
    itself) is dropped, logged once at WARNING, and the root is rebuilt from
    the board -- never searched as the root."""
    monkeypatch.setattr(search_module, "_ROOT_CBOARD_MISMATCH_WARNED", [False], raising=False)
    engine = Engine(_tiny_worker())
    try:
        engine.dispatch(parse_command(_LINE_A))
        board = engine._board.copy()
        engine._position = _other_line()
        calls = _count_from_board(monkeypatch)
        with caplog.at_level("WARNING", logger=search_module.__name__):
            _go(engine, "go nodes 16")
        hint = engine._worker._root_cb_hint
    finally:
        engine.close()
    assert capture.bestmoves(), capture.lines
    assert hint is None
    assert calls, calls
    assert set(calls) == {board.fen()}, calls
    warnings = [r for r in caplog.records if "does not hold the searched board" in r.getMessage()]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]


def test_a_ponder_phase_gets_no_root_board_and_no_warning(monkeypatch, capture, caplog) -> None:
    """A ponder phase searches the position before the predicted reply, a
    board `_handle_go` builds itself: it is handed no native board (so no
    mismatch can be logged), and rebuilds its own."""
    monkeypatch.setattr(search_module, "_ROOT_CBOARD_MISMATCH_WARNED", [False], raising=False)
    engine = Engine(_tiny_worker())
    try:
        received = _spy_run(monkeypatch, engine._worker)
        engine.dispatch(parse_command(_LINE_A))
        with caplog.at_level("WARNING", logger=search_module.__name__):
            engine.dispatch(parse_command("go ponder nodes 16"))
            engine.dispatch(parse_command("stop"))
            thread = engine._search_thread
            if thread is not None:
                thread.join(10)
    finally:
        engine.close()
    assert capture.bestmoves(), capture.lines
    assert received, received
    assert received[0] is None, received
    assert not [r for r in caplog.records if "does not hold the searched board" in r.getMessage()]



def test_a_ponderhit_searches_both_phases_with_no_root_board_mismatch(monkeypatch, capture, caplog) -> None:
    """`go ponder` then `ponderhit`: the ponder phase (the position before the
    predicted reply) and the phase after it are each handed either their own
    board's native board or none -- never another position's, so the check in
    `run` never fires."""
    monkeypatch.setattr(search_module, "_ROOT_CBOARD_MISMATCH_WARNED", [False], raising=False)
    engine = Engine(_tiny_worker())
    try:
        received = _spy_run(monkeypatch, engine._worker)
        engine.dispatch(parse_command(_LINE_A))
        with caplog.at_level("WARNING", logger=search_module.__name__):
            engine.dispatch(parse_command("go ponder wtime 2000 btime 2000"))
            engine.dispatch(parse_command("ponderhit"))
            thread = engine._search_thread
            if thread is not None:
                thread.join(10)
    finally:
        engine.close()
    assert capture.bestmoves(), capture.lines
    assert len(received) >= 1, received
    assert not [r for r in caplog.records if "does not hold the searched board" in r.getMessage()]


@pytest.mark.parametrize(("searched", "other"), [
    # the same pieces and side, only the en-passant square differs
    ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
     "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"),
    # only one castling right differs, each in turn
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "r3k2r/8/8/8/8/8/8/R3K2R w Qkq - 0 1"),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "r3k2r/8/8/8/8/8/8/R3K2R w Kkq - 0 1"),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "r3k2r/8/8/8/8/8/8/R3K2R w KQq - 0 1"),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "r3k2r/8/8/8/8/8/8/R3K2R w KQk - 0 1"),
    # only the side to move differs
    ("4k3/8/8/8/8/8/8/4K2R w - - 0 1", "4k3/8/8/8/8/8/8/4K2R b - - 0 1"),
    # only a piece's kind differs (same occupancy)
    ("4k3/8/8/8/8/8/8/4K2R w - - 0 1", "4k3/8/8/8/8/8/8/4K2Q w - - 0 1"),
    # only a piece's colour differs (same kind and square)
    ("4k3/8/8/8/8/8/8/4K2R w - - 0 1", "4k3/8/8/8/8/8/8/4K2r w - - 0 1"),
])
def test_the_check_tells_apart_positions_one_field_apart(searched: str, other: str) -> None:
    board = chess.Board(searched)
    assert search_module._native_board_holds(CBoard.from_board(board), board)
    assert not search_module._native_board_holds(CBoard.from_board(chess.Board(other)), board)
