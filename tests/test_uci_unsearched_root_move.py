"""The unsearched root answer: the cached prior, under the search's root rules.

Before the first in-search info line (none is due before ~1 s of search), a
stalled clocked `go` is answered by the deadline watchdog from the bestmove
fallback chain, whose first resort on a fresh root is the cached root prior
(`source=root_policy`). Its raw argmax ignored what every search does at the
root without a tree: a mate in one, the drawing move of a lost-looking root,
and not playing a forced draw from a winning-looking one. On the drawing-escape
root below the watchdog answered the prior's losing queen move.
"""
from __future__ import annotations

import sys
import threading
from types import SimpleNamespace
from typing import Any

import chess
import pytest
import torch

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.inference_dispatcher import ThreadSafeGPUDispatcher
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.mcts.root_tactics import forced_draw_actions
from chess_anti_engine.model import ModelConfig, build_model
from chess_anti_engine.moves import move_to_index
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchWorker

LOST = [-8.0, 0.0, 8.0]  # every position looks lost for the side to move
WON = [8.0, 0.0, -8.0]
# White is in check; only bxa7 (stalemate) does not lose. Seed 1's prior: d3a3.
ESCAPE = ("8/q7/1P6/8/8/3Q4/8/K1k5 w - - 0 1", 1, "d3a3", "b6a7")
# Qg6 stalemates. Seed 5's prior: c2g6.
WON_STALEMATE = ("7k/2K5/8/8/8/8/2Q5/8 w - - 0 1", 5, "c2g6")
# 50-move clock at 98: Kd8 forces the draw; after Kb8 Black may claim, or
# decline with Qe8#. Seed 2's prior: c8b8 (Codex P2 on #1711).
REPLY_CLAIM = ("2K5/8/1k6/1q6/8/8/P7/8 w - - 98 1", 2, "c8b8", "c8d8")
# Qf8 / Qg7 mate. Seed 0's prior: f7g8.
MATE_IN_ONE = ("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", 0, "f7g8")


def _evaluator(seed: int, value: list[float] | None) -> Any:
    torch.manual_seed(seed)
    model = build_model(ModelConfig(
        input_extra_features="v1", embed_dim=16, num_layers=1, num_heads=2, ffn_mult=2.0,
    ))
    model.eval()
    if value is not None:
        params = dict(model.named_parameters())
        with torch.no_grad():
            params["value_wdl.net.2.weight"].zero_()
            params["value_wdl.net.2.bias"].copy_(torch.tensor(value))
    return ThreadSafeGPUDispatcher(DirectGPUEvaluator(
        model, device="cpu", max_batch=64, use_amp=False, n_slots=2,
    ))


def _worker(evaluator: Any) -> SearchWorker:
    return SearchWorker(
        evaluator, device="cpu", chunk_sims=8, n_walkers=1,
        gumbel_cfg=GumbelConfig(input_extra_features="v1", simulations=64, add_noise=False),
    )


def _cached(fen: str, seed: int, value: list[float] | None) -> tuple[SearchWorker, chess.Board]:
    board = chess.Board(fen)
    worker = _worker(_evaluator(seed, value))
    worker._ensure_root_eval_cached(board, None)
    return worker, board


def test_a_lost_looking_root_answers_its_on_board_draw() -> None:
    fen, seed, prior, draw = ESCAPE
    worker, board = _cached(fen, seed, LOST)
    try:
        raw = worker._root_policy_move(board, None)
        assert raw is not None
        assert raw.uci() == prior  # fixture: the prior's top move loses
        assert worker.root_policy_bestmove(board) == draw
        assert worker.root_policy_bestmove(board, searchmoves=(prior,)) == prior
    finally:
        worker.close()


def test_a_draw_the_opponent_may_decline_is_not_the_lost_roots_draw() -> None:
    fen, seed, prior, forced = REPLY_CLAIM
    worker, board = _cached(fen, seed, LOST)
    try:
        raw = worker._root_policy_move(board, None)
        assert raw is not None
        assert raw.uci() == prior  # fixture: the prior's top move allows Qe8#
        assert worker.root_policy_bestmove(board) == forced
    finally:
        worker.close()


def test_the_fresh_root_eval_answers_the_same_draw() -> None:
    fen, seed, _prior, draw = ESCAPE
    board = chess.Board(fen)
    worker = _worker(_evaluator(seed, LOST))
    try:
        assert worker.fresh_root_policy_bestmove(board) == draw
    finally:
        worker.close()


def test_a_winning_looking_root_does_not_answer_a_forced_draw() -> None:
    fen, seed, prior = WON_STALEMATE
    worker, board = _cached(fen, seed, WON)
    try:
        raw = worker._root_policy_move(board, None)
        assert raw is not None
        assert raw.uci() == prior  # fixture: the prior's top move stalemates
        answer = worker.root_policy_bestmove(board)
        assert answer is not None
        assert answer != prior
        move = chess.Move.from_uci(answer)
        assert not forced_draw_actions(board.copy(), [move_to_index(move, board)])
        # The only allowed move is the draw: it is still the answer. With one
        # other move the classic path keeps the draw in (it prunes only while
        # two others remain), and so does this answer.
        assert worker.root_policy_bestmove(board, searchmoves=(prior,)) == prior
        assert worker.root_policy_bestmove(board, searchmoves=(prior, "c2c3")) == prior
    finally:
        worker.close()


def test_a_mate_in_one_is_the_answer_whatever_the_prior() -> None:
    fen, seed, prior = MATE_IN_ONE
    worker, board = _cached(fen, seed, None)
    try:
        raw = worker._root_policy_move(board, None)
        assert raw is not None
        assert raw.uci() == prior  # fixture: the prior's top move does not mate
        answer = worker.root_policy_bestmove(board)
        assert answer is not None
        board.push_uci(answer)
        assert board.is_checkmate()
    finally:
        worker.close()


# --- the watchdog firing before the first chunk (k = 0) -----------------------


class _Out:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self._cond = threading.Condition()

    def write(self, s: str) -> int:
        with self._cond:
            self.lines.extend(ln for ln in s.splitlines() if ln)
            self._cond.notify_all()
        return len(s)

    def flush(self) -> None:
        pass

    def wait_bestmove(self, timeout: float = 15.0) -> str:
        with self._cond:
            assert self._cond.wait_for(
                lambda: any(ln.startswith("bestmove ") for ln in self.lines), timeout,
            ), self.lines
            return next(ln for ln in self.lines if ln.startswith("bestmove ")).split()[1]


class _HangsAfterRootEval:
    """Evaluator proxy: the first batch call (the cached root eval) runs, every
    later one blocks until ``release`` -- the first chunk never completes."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls = 0
        self.release = threading.Event()

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if not callable(attr) or not name.startswith("evaluate"):
            return attr

        def call(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self.calls > 1:
                assert self.release.wait(30)
            return attr(*args, **kwargs)

        return call


def test_the_watchdog_before_the_first_chunk_answers_the_drawing_move(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fen, seed, prior, draw = ESCAPE
    out = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=out, stderr=sys.stderr))
    evaluator = _HangsAfterRootEval(_evaluator(seed, LOST))
    worker = _worker(evaluator)
    engine = Engine(worker, options=EngineOptions())
    try:
        engine.dispatch(parse_command(f"position fen {fen}"))
        engine.dispatch(parse_command("go movetime 300"))
        assert out.wait_bestmove() == draw
        fired = [ln for ln in out.lines if "deadline watchdog" in ln]
        assert len(fired) == 1, out.lines
        assert f"source=root_policy move={draw}" in fired[0], fired
        assert not [ln for ln in out.lines if ln.startswith("info") and " pv " in ln], out.lines
        assert prior != draw
    finally:
        evaluator.release.set()
        engine.close()
        worker.close()
