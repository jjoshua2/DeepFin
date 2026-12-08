"""A parked ponder go answers for the GUI's position (#1864 review).

`go ponder` with a predicted reply searches the position BEFORE that reply;
the GUI's position is the one after it, and every answer of the go is a move
there. When `stop` has to park a search that will not stop, the answer comes
from `_live_go` -- which must hold the GUI's position (`self._position`), not
the ponder search's root: holding the search root, the parked answer was the
other side's move ("search did not stop in time ... source=first_legal"), an
illegal bestmove that forfeits. Shipped code was right; nothing pinned it.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.encoding import input_plane_count
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.moves import POLICY_SIZE
from chess_anti_engine.position import Position
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchResult, SearchWorker
from tests.test_uci_compliance_p2 import _Out

pytestmark = pytest.mark.usefixtures("close_thread_owners")

_PATHS = ["gumbel", "pucv", "pucv_pool", "rpg"]
_POSITION = "position startpos moves e2e4 e7e5"  # predicted reply e7e5; we are White


class _Level:
    """A level policy and WDL; the sync and async buffer calls every path uses."""

    n_slots = 2

    def __init__(self) -> None:
        planes = input_plane_count(GumbelConfig().input_extra_features)
        self._buffers = [np.zeros((512, planes, 8, 8), np.float32) for _ in range(self.n_slots)]

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        n = int(np.asarray(x).shape[0])
        return np.zeros((n, POLICY_SIZE), np.float32), np.zeros((n, 3), np.float32)

    def get_input_buffer(self, bsz: int, slot: int = 0) -> np.ndarray:
        return self._buffers[slot][:bsz]

    def evaluate_inplace_async(
        self, bsz: int, *, slot: int = 0, relations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, None]:
        pol, wdl = self.evaluate_encoded(self._buffers[slot][:bsz], relations)
        return pol, wdl, None


def _worker(path: str) -> SearchWorker:
    evaluator = _Level()
    worker = SearchWorker(
        evaluator, device="cpu", chunk_sims=8,
        gumbel_cfg=GumbelConfig(simulations=8, topk=4, temperature=0.0, add_noise=False),
    )
    if path == "pucv":
        worker.set_use_pucv(True)
    elif path == "pucv_pool":
        worker.install_multi_gpu_pucv([evaluator], gather=1)
    elif path == "rpg":
        worker.install_root_parallel_gumbel([evaluator], gather=1)
    return worker


class _Wedged:
    """Holds `run` until released, ignoring `stop` (a search that will not stop)."""

    def __init__(self, worker: SearchWorker) -> None:
        self.release = threading.Event()
        self.entered = threading.Event()
        original = worker.run

        def run(root: Position | chess.Board, **kwargs: Any) -> SearchResult:
            self.entered.set()
            assert self.release.wait(20)
            return original(root, **kwargs)

        worker.run = run  # type: ignore[method-assign]


@pytest.fixture
def out(monkeypatch: pytest.MonkeyPatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=capture))
    return capture


def test_a_ponder_go_records_the_guis_position_for_its_parked_answer(out: _Out) -> None:
    del out
    engine = Engine(_worker("gumbel"))
    try:
        engine.dispatch(parse_command(_POSITION))
        engine.dispatch(parse_command("go ponder wtime 60000 btime 60000"))
        live = engine._live_go
        assert live is not None
        assert str(engine._popped_ponder_move) == "e7e5"  # the search root is one ply short
        assert live.root.fen() == engine._position.fen()
        assert live.root.move_history() == engine._position.move_history()
        engine.dispatch(parse_command("stop"))
        engine.dispatch(parse_command("isready"))
    finally:
        engine.close()


@pytest.mark.parametrize("path", _PATHS)
def test_a_parked_ponder_go_answers_a_legal_move_of_the_guis_position(
    out: _Out, monkeypatch: pytest.MonkeyPatch, path: str,
) -> None:
    monkeypatch.setattr(engine_module, "_GO_WAIT_NO_CLOCK_S", 0.1)
    worker = _worker(path)
    wedge = _Wedged(worker)
    engine = Engine(worker)
    try:
        engine.dispatch(parse_command(_POSITION))
        engine.dispatch(parse_command("go ponder wtime 60000 btime 60000"))
        assert wedge.entered.wait(10)
        n0 = len(out.lines)
        engine.dispatch(parse_command("stop"))
        lines = out.lines[n0:]
        wedge.release.set()
        engine.dispatch(parse_command("isready"))
    finally:
        wedge.release.set()
        engine.close()
    assert any("search did not stop in time" in ln for ln in lines), lines
    best = [ln.split()[1] for ln in lines if ln.startswith("bestmove ")]
    assert len(best) == 1, lines
    gui = chess.Board()
    for uci in ("e2e4", "e7e5"):
        gui.push_uci(uci)
    assert chess.Move.from_uci(best[0]) in gui.legal_moves, (best, lines)
