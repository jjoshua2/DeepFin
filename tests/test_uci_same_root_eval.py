"""#1729: an identical `position` re-sent keeps the root's cached NN eval.

Re-sending the same position re-roots the tree on the same node
(`advance_root` with no move). That used to drop the root eval, so a `go`
with no time to search or evaluate (`go wtime 1`) found no prior for a board
the engine had just evaluated and played its first legal move.
"""
from __future__ import annotations

import sys
import threading
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest

import chess_anti_engine.uci.engine as engine_module
import chess_anti_engine.uci.search as search_module
from chess_anti_engine.moves import move_to_index
from chess_anti_engine.uci.engine import Engine
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.time_manager import Deadline
from chess_anti_engine.position import from_fen
from tests.test_uci_mate_witness import _CheckSeeker, _gumbel
from tests.test_uci_time_forfeits import _Out

_NET_MOVE = "e2e4"  # the prior's argmax; the first legal move is b1c3 (g1h3 before #1831 slice 6)


@pytest.fixture
def out(monkeypatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


def _worker() -> SearchWorker:
    board = chess.Board()
    return SearchWorker(_CheckSeeker(board, {_NET_MOVE: 6.0}), device="cpu", chunk_sims=8,
                        gumbel_cfg=_gumbel())


def test_a_no_move_reroot_keeps_the_root_eval_and_a_move_drops_it() -> None:
    board = chess.Board()
    assert next(iter(board.legal_moves)).uci() != _NET_MOVE
    worker = _worker()
    try:
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(30_000),
                   max_nodes=256)
        assert worker._root_pol_key == board.fen()
        assert worker.advance_root(from_fen(board.fen()), [])
        assert worker._root_pol_key == board.fen()
        assert worker._root_pol_logits is not None
        assert worker._root_wdl_logits is not None
        assert worker.root_policy_bestmove(board) == _NET_MOVE
        # A real move re-roots on another position: its eval is not this one's.
        tree, root = worker._tree, worker._root_id
        assert tree is not None
        assert root is not None
        expanded = [m for m in board.legal_moves
                    if (cid := tree.find_child(root, int(move_to_index(m, board)))) >= 0
                    and tree.is_expanded(cid)]
        assert expanded
        assert worker.advance_root(from_fen(board.fen()), [expanded[0].uci()])
        assert worker._root_pol_key is None
        assert worker._root_pol_logits is None
    finally:
        worker.close()


def test_go_wtime_1_on_a_resent_position_answers_from_its_prior(out) -> None:
    """The issue's sequence: a short search caches the root eval, the same
    position is re-sent, then a go with 1 ms on the clock (no search, no time
    for a fresh eval). Main answered `source=first_legal move=g1h3`."""
    engine = Engine(_worker())
    try:
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go nodes 4"))
        assert len(out.wait_bestmoves(1)) == 1
        # The bestmove is printed before the search thread exits; a go that
        # arrives first finds the worker busy and, with 1 ms on the clock,
        # cannot wait for it (CI flake on #1807). Join it first.
        engine._wait_for_search()
        start = len(out.lines)
        engine.dispatch(parse_command("position startpos"))
        engine.dispatch(parse_command("go wtime 1 btime 1 winc 0 binc 0"))
        assert out.wait_bestmoves(2)[-1] == _NET_MOVE, out.text()
        text = "\n".join(out.lines[start:])
        assert "clock too short to search" in text
        assert f"source=root_policy move={_NET_MOVE}" in text
    finally:
        engine.close()


_MARK = np.array([-12.0, 12.0, -12.0], dtype=np.float32)  # what the fake probe writes


class _MarkingProbe:
    """A root probe that writes `_MARK` (a TB draw) into every row it is
    given; it probes no leaf (``max_pieces`` 0)."""

    max_pieces = 0
    hits = 0

    def reset_counts(self) -> None:
        self.hits = 0

    def apply(self, cboards: Any, wdl: Any, indices: Any = None, solved_out: Any = None) -> int:
        del solved_out
        for i in (range(len(cboards)) if indices is None else [int(j) for j in indices]):
            wdl[i] = _MARK
        return len(cboards)


def test_a_kept_fresh_eval_reaches_the_search_tb_probed(monkeypatch) -> None:
    """#1733 review: the fresh-eval fallback caches a root WDL WITHOUT the
    Syzygy probe. Kept across an identical position, it reached the search as
    `pre_wdl_logits_tb_probed=True`, so the search skipped its root probe and
    started from the raw net WDL. The kept eval says whether it was probed,
    and the search's root WDL is probed either way."""
    board = chess.Board()
    worker = _worker()
    worker.set_tb_probe(_MarkingProbe())
    seen: list[tuple[Any, bool]] = []
    real = search_module.run_gumbel_root_many_c

    def recording(*args: Any, **kwargs: Any) -> Any:
        seen.append((np.array(kwargs["pre_wdl_logits"], copy=True),
                     bool(kwargs.get("pre_wdl_logits_tb_probed", False))))
        return real(*args, **kwargs)

    monkeypatch.setattr(search_module, "run_gumbel_root_many_c", recording)
    try:
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(30_000),
                   max_nodes=256)
        assert worker._root_wdl_tb_probed
        worker.fresh_root_policy_bestmove(board)  # the fallback: one unprobed eval
        assert not worker._root_wdl_tb_probed
        assert not np.array_equal(np.asarray(worker._root_wdl_logits).reshape(-1), _MARK)
        assert worker.advance_root(from_fen(board.fen()), [])
        assert not worker._root_wdl_tb_probed  # kept, and still says unprobed
        seen.clear()
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(30_000),
                   max_nodes=64)
        assert seen
        wdl, probed = seen[0]
        if probed:
            assert np.array_equal(np.asarray(wdl).reshape(-1), _MARK), wdl
    finally:
        worker.close()


def test_a_reroot_refuses_an_eval_cached_for_another_board() -> None:
    """#1733 review M6: the key check is what stops an eval cached for another
    board from being kept (and then reused for priors with no key check)."""
    board = chess.Board()
    worker = _worker()
    try:
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(30_000),
                   max_nodes=256)
        other = chess.Board()
        other.push_uci("e2e4")
        worker._root_pol_key = other.fen()
        assert worker.advance_root(from_fen(board.fen()), [])
        assert worker._root_pol_logits is None
        assert worker._root_wdl_logits is None
        assert worker._root_pol_key is None
    finally:
        worker.close()
