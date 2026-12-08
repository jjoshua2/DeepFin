"""Two routes that had nothing to answer with.

1. A `go ponder` with a predicted reply searches the position BEFORE that
   reply. Its phase was handed the go's ``searchmoves`` -- OUR replies, moves
   of the GUI's position -- which matched no root move there: the phase
   returned at once with nothing searched, the whole ponder was wasted, and a
   ``stop`` answered the list's first entry. It now searches unrestricted;
   the searchmoves restrict the answer (after ``ponderhit``, and the ponder
   tiers on the reply's subtree).
2. Root-parallel Gumbel dropped its root eval when an identical position was
   re-sent, so an unsearched answer's ``root_policy`` tier (#1729) never had
   one on rpg. It now keeps it, as the other three paths do; a different
   position still resets. A COLD engine's at-once answer is pinned too: the
   same on every path (first listed searchmove with no time for an eval, the
   fresh eval's pick otherwise).
3. `dispatch`'s searchmoves spelling (#1862) ran before the try that
   guarantees every go a bestmove; it is now inside it.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.encoding import input_plane_count
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.moves import POLICY_SIZE, move_to_index
from chess_anti_engine.position import Position, from_fen, startpos
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchResult, SearchWorker
from chess_anti_engine.uci.time_manager import Deadline
from tests.test_uci_compliance_p2 import _go, _Out

pytestmark = pytest.mark.usefixtures("close_thread_owners")

_PATHS = ["gumbel", "pucv", "pucv_pool", "rpg"]


class _Prefers:
    """A fixed policy (action ids are side-to-move relative): the king's-pawn
    double push first (e2e4 / e7e5), the queen's-pawn double push second
    (d2d4 / d7d5), then c2c4 and g1f3 (the rest of the root's top four), then
    b2b3 -- ranked fifth, outside the search's top-4 root candidates, so no
    search visits it and only the root prior knows it beats a2a3 --
    everything else level; a level WDL. For the classic path and the PUCT
    pools (the async buffer calls)."""

    n_slots = 2

    def __init__(self) -> None:
        self._logits = np.zeros(POLICY_SIZE, dtype=np.float32)
        board = chess.Board()
        for uci, logit in (("e2e4", 13.0), ("d2d4", 12.0), ("c2c4", 11.0), ("g1f3", 10.0), ("b2b3", 6.0)):
            self._logits[int(move_to_index(chess.Move.from_uci(uci), board))] = logit
        planes = input_plane_count(GumbelConfig().input_extra_features)
        self._buffers = [np.zeros((512, planes, 8, 8), np.float32) for _ in range(self.n_slots)]

    def evaluate_encoded(self, x: np.ndarray, relations: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        n = int(np.asarray(x).shape[0])
        return np.repeat(self._logits[None, :], n, axis=0), np.zeros((n, 3), dtype=np.float32)

    def get_input_buffer(self, bsz: int, slot: int = 0) -> np.ndarray:
        return self._buffers[slot][:bsz]

    def evaluate_inplace_async(
        self, bsz: int, *, slot: int = 0, relations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, None]:
        pol, wdl = self.evaluate_encoded(self._buffers[slot][:bsz], relations)
        return pol, wdl, None


class _Recording(SearchWorker):
    """Records each phase's ``root_moves``."""

    def __init__(self, evaluator: _Prefers) -> None:
        super().__init__(
            evaluator, device="cpu", chunk_sims=8,
            gumbel_cfg=GumbelConfig(simulations=8, topk=4, temperature=0.0, add_noise=False),
        )
        self.root_moves: list[tuple[str, ...]] = []
        self.entered = threading.Event()
        self.returned = threading.Event()  # the first `run` (phase) came back

    def run(self, root: Position | chess.Board, **kwargs: Any) -> SearchResult:
        self.root_moves.append(tuple(kwargs.get("root_moves") or ()))
        self.entered.set()
        try:
            return super().run(root, **kwargs)
        finally:
            self.returned.set()


def _worker(path: str) -> _Recording:
    evaluator = _Prefers()
    worker = _Recording(evaluator)
    if path == "pucv":
        worker.set_use_pucv(True)
    elif path == "pucv_pool":
        worker.install_multi_gpu_pucv([evaluator], gather=1)
    elif path == "rpg":
        worker.install_root_parallel_gumbel([evaluator], gather=1)
    return worker


@pytest.fixture
def out(monkeypatch: pytest.MonkeyPatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=capture))
    return capture


# --- 1. the ponder phase searches unrestricted ------------------------------


@pytest.mark.parametrize("path", _PATHS)
def test_a_ponder_with_searchmoves_searches_and_stop_answers_from_its_tree(out: _Out, path: str) -> None:
    """``position startpos moves e2e4``, ``go ponder searchmoves a7a6 d7d5``:
    the ponder phase searches the start position with no filter, and after
    ``stop`` the answer is the ponder tree's pick inside the searchmoves
    (d7d5, the policy's preference over a7a6) -- not the list's first entry."""
    worker = _worker(path)
    engine = Engine(worker)
    try:
        engine.dispatch(parse_command("position startpos moves e2e4"))
        n0 = len(out.lines)
        engine.dispatch(parse_command("go ponder wtime 60000 btime 60000 searchmoves a7a6 d7d5"))
        assert worker.entered.wait(5)
        time.sleep(1.0)
        engine.dispatch(parse_command("stop"))
        engine.dispatch(parse_command("isready"))
        lines = out.lines[n0:]
    finally:
        engine.close()
    assert worker.root_moves[0] == ()
    assert [ln.split()[1] for ln in lines if ln.startswith("bestmove ")] == ["d7d5"], lines
    assert any("source=ponder_" in ln for ln in lines), lines


_RULE50_START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 100 1"


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("ending", ["stop", "ponderhit_stop"])
def test_a_ponder_whose_phase_returns_at_once_holds_its_answer(out: _Out, path: str, ending: str) -> None:
    """A ponder phase WITH a predicted reply that returns early (here the
    pre-reply root is the start position at halfmove 100, a claimable
    50-move draw the search declines at once) is not a release: no bestmove
    until ``stop`` -- or, after ``ponderhit``, until the ``infinite`` go's own
    ``stop`` -- and then exactly one, inside the searchmoves and legal for
    Black in the GUI's position.

    The hold is tested on ``gumbel`` and ``rpg`` only, where the phase is
    asserted to have REALLY returned early (so these cases cannot quietly go
    vacuous). On ``pucv`` / ``pucv_pool`` that phase does not return early on
    this position (asserted too): those cases characterise the answer route
    (one bestmove inside the searchmoves after ``stop``), not the hold."""
    worker = _worker(path)
    engine = Engine(worker)

    def bestmoves(start: int) -> list[str]:
        return [ln.split()[1] for ln in out.lines[start:] if ln.startswith("bestmove ")]

    try:
        engine.dispatch(parse_command(f"position fen {_RULE50_START} moves g1f3"))
        n0 = len(out.lines)
        engine.dispatch(parse_command("go ponder infinite searchmoves e7e5 a7a6"))
        assert worker.entered.wait(5)
        thread = engine._search_thread
        assert thread is not None
        time.sleep(0.3)
        assert thread.is_alive()
        assert bestmoves(n0) == [], out.lines[n0:]
        if path in ("gumbel", "rpg"):
            assert worker.returned.is_set(), "the ponder phase must have returned early (the hold under test)"
        else:  # answer-route characterisation: no early return to hold here
            assert not worker.returned.is_set(), "the phase returned early: this case now tests the hold"
        if ending == "ponderhit_stop":
            engine.dispatch(parse_command("ponderhit"))
            time.sleep(0.3)
            assert bestmoves(n0) == [], out.lines[n0:]
        engine.dispatch(parse_command("stop"))
        thread.join(10)
        engine.dispatch(parse_command("isready"))
        got = bestmoves(n0)
    finally:
        engine.close()
    assert len(got) == 1, out.lines[n0:]
    assert got[0] in ("e7e5", "a7a6"), out.lines[n0:]
    gui = chess.Board(_RULE50_START)
    gui.push_uci("g1f3")
    assert chess.Move.from_uci(got[0]) in gui.legal_moves


@pytest.mark.usefixtures("out")
def test_a_ponder_with_no_predicted_reply_keeps_its_searchmoves() -> None:
    """A bare `go ponder` (no predicted reply) searches the GUI's position
    itself: its searchmoves filter that phase."""
    worker = _worker("gumbel")
    engine = Engine(worker)
    try:
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go ponder wtime 60000 btime 60000 searchmoves a2a3 d2d4"))
        assert worker.entered.wait(5)
        engine.dispatch(parse_command("stop"))
        engine.dispatch(parse_command("isready"))
    finally:
        engine.close()
    assert worker.root_moves[0] == ("a2a3", "d2d4")


# --- 2. root-parallel Gumbel keeps an identical root's eval ------------------


def test_an_identical_resent_root_keeps_its_eval_on_rpg() -> None:
    """`advance_root` with no move on the tree's own root: True, the tree
    dropped (no cross-move reuse on rpg), the root eval kept. A different
    root, or any move, is still False (the engine resets)."""
    worker = _worker("rpg")
    try:
        worker.run(chess.Board(), stop_event=threading.Event(), deadline=Deadline(None), max_nodes=32)
        policy = worker._root_pol_logits
        assert policy is not None
        assert worker.advance_root(from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"), []) is False
        assert worker.advance_root(startpos(), ["e2e4"]) is False
        assert worker._root_pol_logits is policy  # neither touched the caches; the engine resets
        assert worker.advance_root(startpos(), []) is True
        assert worker._tree is None
        assert worker._tree_fen == chess.STARTING_FEN
        assert worker._root_pol_logits is policy
        assert worker.root_policy_bestmove(chess.Board(), searchmoves=("a2a3", "b2b3")) == "b2b3"
    finally:
        worker.close()


@pytest.mark.parametrize("path", _PATHS)
def test_an_at_once_answer_on_a_resent_position_is_the_root_policy_tiers(out: _Out, path: str) -> None:
    """A searched go, the same position re-sent, then ``go wtime 3
    searchmoves a2a3 b2b3``: neither move was searched (b2b3 ranks outside
    the top-4 root candidates), so only the cached root prior can prefer
    b2b3 -- the answer is that tier's (`source=root_policy`), on every path,
    rpg included. A different position sent next has no eval to read."""
    engine = Engine(_worker(path))
    try:
        engine.dispatch(parse_command("position startpos"))
        _go(engine, "go nodes 32")
        engine.dispatch(parse_command("position startpos"))
        n0 = len(out.lines)
        _go(engine, "go wtime 3 btime 3 searchmoves a2a3 b2b3")
        engine.dispatch(parse_command("isready"))
        lines = out.lines[n0:]
        assert [ln.split()[1] for ln in lines if ln.startswith("bestmove ")] == ["b2b3"], lines
        assert any("source=root_policy" in ln for ln in lines), lines
        engine.dispatch(parse_command("position startpos moves g1f3"))
        n1 = len(out.lines)
        _go(engine, "go wtime 3 btime 3 searchmoves a7a6 d7d5")
        engine.dispatch(parse_command("isready"))
        assert not any("source=root_policy" in ln for ln in out.lines[n1:]), out.lines[n1:]
    finally:
        engine.close()


@pytest.mark.parametrize("path", _PATHS)
def test_a_cold_engines_at_once_answer_is_the_same_on_every_path(out: _Out, path: str) -> None:
    """No search yet, so no tree, reply book or root prior. With no time for
    one forward pass (``wtime 3``: under `_CLOCK_EXHAUSTED_MIN_EVAL_S` once
    MoveOverheadMs is charged) the answer is the first listed searchmove
    (``first_legal``); with a movetime the fresh eval runs and picks inside
    the searchmoves (b2b3 over a2a3). Identical on all four paths."""
    seen: list[tuple[list[str], bool]] = []
    for go in ("go wtime 3 btime 3 searchmoves a2a3 b2b3", "go movetime 5 searchmoves a2a3 b2b3"):
        engine = Engine(_worker(path))
        try:
            engine.dispatch(parse_command("position startpos"))
            n0 = len(out.lines)
            _go(engine, go)
            engine.dispatch(parse_command("isready"))
            lines = out.lines[n0:]
        finally:
            engine.close()
        source = "first_legal" if "wtime" in go else "fresh_root_eval"
        seen.append(([ln.split()[1] for ln in lines if ln.startswith("bestmove ")],
                     any(f"source={source}" in ln for ln in lines)))
    assert seen == [(["a2a3"], True), (["b2b3"], True)], seen


# --- 3. the spelling step is inside dispatch's answer guarantee --------------


def test_a_fault_while_spelling_searchmoves_still_answers_the_go(
    out: _Out, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`dispatch` spells king-takes-rook searchmoves before routing a go. A
    fault there is inside the try that guarantees every go one bestmove: the
    failed-go answer replies from the strings as sent."""
    def boom(*_args: object) -> object:
        raise RuntimeError("spelling fault")

    monkeypatch.setattr(Engine, "_with_castles_spelled", boom)
    engine = Engine(_worker("gumbel"))
    try:
        engine.dispatch(parse_command("position startpos"))
        n0 = len(out.lines)
        _go(engine, "go nodes 8 searchmoves a2a3")  # joins the reply-only thread
        engine.dispatch(parse_command("isready"))
        lines = out.lines[n0:]
    finally:
        engine.close()
    assert [ln.split()[1] for ln in lines if ln.startswith("bestmove ")] == ["a2a3"], lines
