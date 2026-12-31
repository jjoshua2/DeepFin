"""A small last chunk must not replace the move a wider chunk chose.

Every Gumbel chunk is a sequential halving of its own over the top
``(sims + 1) // 2`` root moves by prior, and the engine plays the last chunk's
survivor. `go nodes 2049` (a chunk of 2048 and one of 1) dropped the free queen
that `go nodes 2048` takes, because the move has a low prior. The same happened
to a timed move whose last chunk was small.

The evaluator here counts material and moves a virtual clock: no network, and
no result depends on the speed of the machine.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from chess_anti_engine.mcts.gumbel import PLAY_SEARCH_DEFAULTS, GumbelConfig
from chess_anti_engine.moves import COMPACT_TO_FULL_POLICY
from chess_anti_engine.position import from_fen
from chess_anti_engine.uci import search as search_module
from chess_anti_engine.uci import time_manager as time_manager_module
from chess_anti_engine.uci.search import SearchResult, SearchWorker
from chess_anti_engine.uci.time_manager import Deadline

# Nxd5 wins a queen for nothing. With the priors below it is number 29 of 32.
FREE_QUEEN = "rnb1kbnr/ppp1pppp/8/3q4/8/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 3"
BEST = "c3d5"
TOP_PRIOR = "f1b5"

_PIECE_VALUES = np.array([1.0, 3.0, 3.0, 5.0, 9.0, 0.0], dtype=np.float32)


class VirtualClock:
    """`time.monotonic` for the search: only the evaluator moves it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class SlowMaterialEvaluator:
    """Material as the value, one fixed policy for every position, and a device
    time of ``call_ms + row_ms * rows`` (times noise) on the virtual clock."""

    def __init__(
        self, clock: VirtualClock, *, call_ms: float = 1.0, row_ms: float = 1.0 / 17.0,
        noise: float = 0.0, seed: int = 3,
    ) -> None:
        self.clock = clock
        self.call_ms, self.row_ms, self.noise = call_ms, row_ms, noise
        self.slowdown = 1.0
        self.rng = np.random.default_rng(seed)
        self.policy = np.random.default_rng(1).normal(0.0, 0.3, len(COMPACT_TO_FULL_POLICY)).astype(np.float32)
        best = from_fen(FREE_QUEEN).parse_uci(BEST)
        self.policy[int(np.flatnonzero(np.equal(COMPACT_TO_FULL_POLICY, best))[0])] -= 0.45

    def evaluate_encoded(
        self, x: np.ndarray, relations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del relations
        rows = np.asarray(x, dtype=np.float32)
        factor = self.slowdown * float(np.exp(self.rng.normal(0.0, self.noise)))
        self.clock.now += (self.call_ms + self.row_ms * len(rows)) * factor / 1000.0
        men = rows[:, :12].sum(axis=(2, 3))
        balance = (men[:, :6] * _PIECE_VALUES).sum(1) - (men[:, 6:12] * _PIECE_VALUES).sum(1)
        edge = np.clip(balance / 6.0, -4.0, 4.0)
        wdl = np.stack([edge, np.zeros_like(edge), -edge], axis=1).astype(np.float32)
        return np.repeat(self.policy[None], len(rows), axis=0), wdl


def slow_worker(
    monkeypatch: pytest.MonkeyPatch, *, chunk_sims: int = 2048, **device: Any,
) -> tuple[SearchWorker, SlowMaterialEvaluator]:
    """A real search worker whose clock is the evaluator's virtual one."""
    clock = VirtualClock()
    monkeypatch.setattr(search_module, "time", SimpleNamespace(monotonic=clock, perf_counter=clock))
    monkeypatch.setattr(time_manager_module, "time", SimpleNamespace(monotonic=clock))
    evaluator = SlowMaterialEvaluator(clock, **device)
    cfg = GumbelConfig(
        simulations=chunk_sims, add_noise=False, temperature=0.0, input_history_encoding="lc0_root",
        input_extra_features="v2_threats", policy_encoding="lc0_1858", **cast(Any, PLAY_SEARCH_DEFAULTS),
    )
    worker = SearchWorker(evaluator, device="cpu", gumbel_cfg=cfg, chunk_sims=chunk_sims)
    monkeypatch.setattr(worker, "_net_history_can_be_filled", lambda: False)
    return worker, evaluator


def spy_chunks(monkeypatch: pytest.MonkeyPatch, worker: SearchWorker) -> list[tuple[int, int | None]]:
    """``(simulations asked, the chunk's own survivor)`` of every chunk run."""
    seen: list[tuple[int, int | None]] = []
    real = worker._run_one_chunk

    def run(chunk: int, *args: Any, **kwargs: Any) -> tuple[float, int]:
        out = real(chunk, *args, **kwargs)
        seen.append((int(chunk), worker._last_gumbel_action_idx))
        return out

    monkeypatch.setattr(worker, "_run_one_chunk", run)
    return seen


def go(worker: SearchWorker, *, nodes: int | None = None, movetime: int | None = None) -> SearchResult:
    return worker.run(
        from_fen(FREE_QUEEN), stop_event=threading.Event(), deadline=Deadline(movetime),
        max_nodes=nodes, fixed_time_margin=movetime is not None,
    )


@pytest.mark.parametrize("tail", [1, 8, 16, 32])
def test_a_small_tail_of_go_nodes_keeps_the_move_the_full_chunk_found(
    monkeypatch: pytest.MonkeyPatch, tail: int,
) -> None:
    full, _ = slow_worker(monkeypatch)
    found = go(full, nodes=2048)
    assert found.bestmove_uci == BEST

    worker, _ = slow_worker(monkeypatch)
    chunks = spy_chunks(monkeypatch, worker)
    result = go(worker, nodes=2048 + tail)
    assert [sims for sims, _ in chunks] == [2048, tail]
    assert chunks[1][1] != from_fen(FREE_QUEEN).parse_uci(BEST)  # the tail alone would play another move
    assert result.bestmove_uci == BEST
    assert result.nodes == 2048 + tail
    assert result.score_cp == found.score_cp  # the score of the move played, not of the tail's choice


def test_timed_moves_with_a_small_last_chunk_keep_the_move_found(monkeypatch: pytest.MonkeyPatch) -> None:
    worker, _ = slow_worker(monkeypatch)
    worker.calibrate_chunk_model()
    chunks = spy_chunks(monkeypatch, worker)
    best = from_fen(FREE_QUEEN).parse_uci(BEST)
    dropped = 0
    for movetime in range(200, 700, 50):
        worker.reset_tree()
        chunks.clear()
        result = go(worker, movetime=movetime)
        assert result.bestmove_uci == BEST, (movetime, chunks)
        dropped += chunks[-1][1] != best
    assert dropped >= 2  # that many of these moves ended on a chunk that chose another move


def test_a_small_chunk_that_ranks_the_chosen_move_may_replace_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The chosen move is in the small chunk's candidates and loses there, on
    the values of the whole tree: that is a decision, not an oversight."""
    worker, _ = slow_worker(monkeypatch)
    root = from_fen(FREE_QUEEN)
    chosen: list[int | None] = []
    real = worker._run_one_chunk

    def run(chunk: int, *args: Any, **kwargs: Any) -> tuple[float, int]:
        out = real(chunk, *args, **kwargs)
        chosen.append(worker._last_gumbel_action_idx)
        if chunk == 2048:  # as if the wide chunk had chosen the top prior move
            worker._last_gumbel_action_idx = root.parse_uci(TOP_PRIOR)
        return out

    monkeypatch.setattr(worker, "_run_one_chunk", run)
    result = go(worker, nodes=2048 + 16)
    assert chosen[1] not in (None, root.parse_uci(TOP_PRIOR), root.parse_uci(BEST))
    assert root.parse_uci(result.bestmove_uci) == chosen[1]


def test_chunks_of_one_size_go_on_choosing_anew(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a slow device every chunk is small. None is better placed to choose
    than the next, so the last one decides, as before."""
    worker, _ = slow_worker(monkeypatch, chunk_sims=16)
    root = from_fen(FREE_QUEEN)
    chosen: list[int | None] = []
    real = worker._run_one_chunk

    def run(chunk: int, *args: Any, **kwargs: Any) -> tuple[float, int]:
        out = real(chunk, *args, **kwargs)
        chosen.append(worker._last_gumbel_action_idx)
        if len(chosen) == 1:  # visited by nobody's halving, chosen by an equal chunk
            worker._last_gumbel_action_idx = root.parse_uci(BEST)
        return out

    monkeypatch.setattr(worker, "_run_one_chunk", run)
    result = go(worker, nodes=48)
    assert len(chosen) == 3
    assert chosen[-1] != root.parse_uci(BEST)
    assert root.parse_uci(result.bestmove_uci) == chosen[-1]


def test_a_chunk_of_full_width_always_decides(monkeypatch: pytest.MonkeyPatch) -> None:
    """A chunk that ranks ``topk`` root moves is no narrower than a larger one,
    whatever it leaves out."""
    worker, _ = slow_worker(monkeypatch)
    worker._cfg.topk = 16
    assert worker._full_width_chunk_sims() == 31
    root = from_fen(FREE_QUEEN)
    chosen: list[int | None] = []
    real = worker._run_one_chunk

    def run(chunk: int, *args: Any, **kwargs: Any) -> tuple[float, int]:
        out = real(chunk, *args, **kwargs)
        chosen.append(worker._last_gumbel_action_idx)
        if chunk == 2048:  # a visited move outside the top 16
            tree, root_id = worker._tree, worker._root_id
            assert tree is not None
            assert root_id is not None
            actions, visits = tree.get_children_visits(root_id)
            monkeypatch.setattr(worker, "_filtered_root_visits",
                                lambda _allowed: (actions, np.maximum(visits, 1)))
            worker._last_gumbel_action_idx = root.parse_uci(BEST)
        return out

    monkeypatch.setattr(worker, "_run_one_chunk", run)
    result = go(worker, nodes=2048 + 31)
    assert chosen[1] != root.parse_uci(BEST)
    assert root.parse_uci(result.bestmove_uci) == chosen[1]


def test_a_small_tail_that_ranks_every_allowed_move_decides(monkeypatch: pytest.MonkeyPatch) -> None:
    """`searchmoves` with three moves: 8 simulations rank them all."""
    worker, _ = slow_worker(monkeypatch)
    chunks = spy_chunks(monkeypatch, worker)
    root = from_fen(FREE_QUEEN)
    asked: list[int] = []
    monkeypatch.setattr(worker, "_survivor_to_hold", asked.append)
    result = worker.run(
        root, stop_event=threading.Event(), deadline=Deadline(None), max_nodes=2048 + 8,
        root_moves=(BEST, TOP_PRIOR, "e2e4"),
    )
    assert [sims for sims, _ in chunks] == [2048, 8]
    assert not asked
    assert result.bestmove_uci == BEST
    assert root.parse_uci(BEST) == chunks[1][1]


class _FakeTree:
    """A root (id 0) with children 10 + i for action i."""

    def __init__(self, visits: list[int], root_status: int = 0, child_status: int = 0) -> None:
        self.visits, self.root_status, self.child_status = visits, root_status, child_status

    def get_children_visits(self, node: int) -> tuple[np.ndarray, np.ndarray]:
        assert node == 0
        return np.arange(len(self.visits), dtype=np.int32), np.array(self.visits, dtype=np.int32)

    def get_solved_status(self, node: int) -> int:
        return self.root_status if node == 0 else self.child_status

    def find_child(self, node: int, action: int) -> int:
        assert node == 0
        return 10 + action


@pytest.mark.parametrize(("visits", "root_status", "child_status", "unranked"), [
    ([9, 50], 0, 0, True),
    ([9, 51], 0, 0, False),  # a new visit: the chunk ranked it
    ([9, 0], 0, 0, False),  # another tree than the one the move was found in
    ([9, 50], 1, 0, False),  # a proven root: the proof chooses
    ([9, 50], 2, 0, False),
    ([9, 50], 0, 1, False),  # the move is proven lost
    ([9, 50], 0, 2, True),  # a proven draw may be the best there is
])
def test_when_a_chunk_counts_as_not_having_ranked_the_move(
    visits: list[int], root_status: int, child_status: int, unranked: bool,
) -> None:
    worker: Any = object.__new__(SearchWorker)
    worker._root_id = 0
    worker._tree = _FakeTree([9, 50])
    worker._last_gumbel_action_idx = 1
    held = worker._survivor_to_hold(1)
    assert held == (1, 50)
    worker._tree = _FakeTree(visits, root_status, child_status)
    assert worker._survivor_was_not_ranked(held) is unranked


def test_no_survivor_among_the_visited_root_moves_is_held() -> None:
    worker: Any = object.__new__(SearchWorker)
    worker._root_id, worker._tree = 0, _FakeTree([9, 0])
    for action in (None, 1, 7):  # a PUCT path, an unvisited move, a pruned draw (no child)
        worker._last_gumbel_action_idx = action
        assert worker._survivor_to_hold(1) is None
