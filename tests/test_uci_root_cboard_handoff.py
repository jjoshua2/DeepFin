"""The search's root is the engine's `Position` (#1831 slices 3 and 7).

Slice 3 handed `SearchWorker.run` the position's native board beside a
python-chess board (``root_cboard``, a hint checked against the board and
dropped on a mismatch); slice 7 hands it the `Position` itself, taken on the
command thread (`_handle_go`), and every root site copies its native board
(`SearchWorker._root_cboard`). There is no second board left to disagree
with, so the hint, its check and its warning are gone. Checked from the
consumer's side: what `run` received, that no root site called
`CBoard.from_board` during the go, and that its native board is identical to
the one python-chess's projection would rebuild (FEN, zobrist, history
length and the 175 input planes).
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.encoding._lc0_ext import CBoard
from chess_anti_engine.mcts import gumbel_c
from chess_anti_engine.position import Position, startpos
from chess_anti_engine.uci import root_parallel_gumbel
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchWorker
from tests.test_uci_compliance_p2 import _go, _Out, _tiny_worker
from tests.position_as_board import board_of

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


def _spy_run(monkeypatch: pytest.MonkeyPatch, worker: SearchWorker) -> list[tuple[Position, dict[str, Any]]]:
    """What `run` itself received (a copy of its root, and its keywords), one
    entry per call."""
    received: list[tuple[Position, dict[str, Any]]] = []
    real_run = worker.run

    def run(root: Any, **kwargs: Any) -> Any:
        assert isinstance(root, Position), type(root)
        received.append((root.copy(), dict(kwargs)))
        return real_run(root, **kwargs)

    monkeypatch.setattr(worker, "run", run)
    return received


def _count_from_board(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every `CBoard.from_board` call the Gumbel C path or the root-parallel
    pool makes (their module-level ``CBoard`` names, swapped for a counter;
    the search module no longer names it)."""
    calls: list[str] = []

    def from_board(board: chess.Board) -> CBoard:
        calls.append(board.fen())
        return CBoard.from_board(board)

    monkeypatch.setattr(gumbel_c, "CBoard", SimpleNamespace(from_board=from_board))
    monkeypatch.setattr(root_parallel_gumbel, "CBoard", SimpleNamespace(from_board=from_board))
    return calls


def _planes(cb: CBoard) -> Any:
    from chess_anti_engine.encoding.cboard_encode import encode_cboard

    return np.asarray(encode_cboard(cb, input_extra_features="v2_threats"))


def _same_root(root: Position, board: chess.Board) -> None:
    """``root``'s native board is the one python-chess's projection of the
    same game rebuilds: FEN, zobrist, history length and every input plane."""
    got, native = root.cboard(), CBoard.from_board(board)
    assert root.fen() == board.fen()
    assert (got.fen(), got.zobrist_hash, got.hist_len) == (native.fen(), native.zobrist_hash, native.hist_len)
    a, b = _planes(got), _planes(native)
    assert a.shape[0] == 175
    assert np.array_equal(a, b)


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("line", _LINES)
def test_the_search_root_is_the_engines_position(monkeypatch, capture, line: str, path: str) -> None:
    engine = Engine(_worker(path))
    try:
        received = _spy_run(monkeypatch, engine._worker)
        engine.dispatch(parse_command(line))
        board = board_of(engine._position).copy()
        calls = _count_from_board(monkeypatch)
        _go(engine, "go nodes 24")
    finally:
        engine.close()
    assert capture.bestmoves(), capture.lines
    assert len(received) == 1, received
    root, kwargs = received[0]
    assert "root_cboard" not in kwargs  # slice 7: no hint beside the root
    _same_root(root, board)
    assert root.cboard().hist_len > 0
    assert calls == [], f"a root site rebuilt the board from python-chess: {calls}"


# ── the root is taken on the command thread ────────────────────────────────
_LINE_A = "position startpos moves e2e4 e7e5"
_LINE_B = ("d2d4", "d7d5")  # another line of the same length


def _other_line() -> Position:
    other = startpos()
    for move in _LINE_B:
        other.push(move)
    return other


def test_a_position_stored_after_the_go_never_reaches_the_search(monkeypatch, capture) -> None:
    """Review on #1850: a `_position` stored between the go and the phase
    start (a different line of equal length) must not become the root:
    `_handle_go` takes its copy on the command thread."""
    engine = Engine(_tiny_worker())
    try:
        received = _spy_run(monkeypatch, engine._worker)
        engine.dispatch(parse_command(_LINE_A))
        board = board_of(engine._position).copy()
        real_run_search = engine._run_search

        def run_search(*args: Any, **kwargs: Any) -> Any:
            engine._position = _other_line()  # the torn store, after the go was taken
            return real_run_search(*args, **kwargs)

        monkeypatch.setattr(engine, "_run_search", run_search)
        _go(engine, "go nodes 16")
    finally:
        engine.close()
    assert capture.bestmoves(), capture.lines
    ((root, _),) = received
    _same_root(root, board)


def test_the_search_thread_owns_its_root(monkeypatch, capture) -> None:
    """Nothing mutable is shared across threads: the `Position` `run`
    receives is not the engine's own object (a `Position` fills its tables
    lazily, so a shared one would be written by two threads)."""
    engine = Engine(_tiny_worker())
    seen: list[int] = []
    real_run = engine._worker.run

    def run(root: Any, **kwargs: Any) -> Any:
        seen.append(id(root))
        return real_run(root, **kwargs)

    monkeypatch.setattr(engine._worker, "run", run)
    try:
        engine.dispatch(parse_command(_LINE_A))
        own = id(engine._position)
        _go(engine, "go nodes 16")
    finally:
        engine.close()
    assert capture.bestmoves(), capture.lines
    assert seen
    assert own not in seen


def test_the_root_board_is_a_copy_of_the_roots() -> None:
    """`_root_cboard` hands each root site its own copy of the root's native
    board (the search pushes and pops on it)."""
    worker = _tiny_worker()
    root = startpos()
    root.push("e2e4")
    first, second = worker._root_cboard(root), worker._root_cboard(root)
    assert first is not second
    assert first.fen() == second.fen() == root.fen()


# ── every ponder phase, every search path (review of #1854) ─────────────────
_PONDER_LINES = {
    # predicted reply repeats a game position (knight shuffle)
    "rep": "position startpos moves e2e4 e7e5 g1f3 b8c6 f3g1 c6b8 g1f3 b8c6 f3g1",
    # predicted reply is an en-passant capture
    "ep_reply": "position fen 4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1 moves e2e4 d4e3",
    # predicted reply castles long (rights change)
    "castle_reply": "position fen r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1 moves e1g1 e8c8",
    # predicted reply is a capture-promotion
    "promo_reply": "position fen 1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1 moves e1d1 e8d7 a7b8q",
    # FEN with an ep square no pawn can use, then moves
    "raw_ep": "position fen rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1 moves g8f6 g1f3",
    # Shredder/X-FEN castling letters
    "xfen": "position fen r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w HAha - 0 1 moves h2h3 a7a6",
    # predicted reply zeroes a long clock
    "clock": "position fen k7/8/8/8/8/8/3PR3/4K3 w - - 90 80 moves e2e3 a8b8 d2d4",
    # a halfmove clock past the native board's 8-bit field
    "clock300": "position fen k7/8/8/8/8/8/4R3/4K3 w - - 300 200 moves e2e3 a8b8",
    # king-takes-rook castling as the predicted reply
    "ktr": "position fen r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1 moves a2a3 e8h8",
    # a bare FEN: no predicted reply to pop, both phases search the GUI's position
    "bare": "position fen r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
}


@pytest.mark.parametrize("mode", ["stop", "ponderhit"])
@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("name", sorted(_PONDER_LINES))
def test_every_ponder_phase_is_handed_its_own_root(monkeypatch, capture, name: str, path: str,
                                                   mode: str) -> None:
    """From the review of #1854: every phase of a ponder go, on all four
    search paths and on lines where a native board could go wrong, searches
    its own phase's position -- the one before the predicted reply, then the
    GUI's -- whose native board is identical to `CBoard.from_board` on FEN,
    zobrist, history length and the 175 input planes."""
    engine = Engine(_worker(path))
    received = _spy_run(monkeypatch, engine._worker)
    try:
        engine.dispatch(parse_command(_PONDER_LINES[name]))
        assert engine._position_error is None, engine._position_error
        real = board_of(engine._position).copy(stack=True)
        # A long clock: with a short one the move's deadline can pass before a loaded host has switched phases, and
        # the engine then answers from the ponder tree. Only the root of the second phase matters, so `stop` ends it.
        engine.dispatch(parse_command("go ponder wtime 60000 btime 60000 winc 100 binc 100"))
        for calls, command in enumerate(("ponderhit", "stop") if mode == "ponderhit" else ("stop",), start=1):
            t0 = time.monotonic()
            while len(received) < calls and time.monotonic() - t0 < 20:
                time.sleep(0.01)
            time.sleep(0.05)
            engine.dispatch(parse_command(command))
        thread = engine._search_thread
        if thread is not None:
            thread.join(30)
    finally:
        engine.close()
    assert capture.bestmoves(), capture.lines
    want = 2 if mode == "ponderhit" else 1
    assert len(received) == want, [r.fen() for r, _ in received]
    ponder_board = real.copy(stack=True)
    if name != "bare":
        ponder_board.pop()
    for (root, _), expect in zip(received, [ponder_board, real][:want], strict=True):
        _same_root(root, expect)
