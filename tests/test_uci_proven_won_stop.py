"""A clocked go on a proven WON root stops once the answer is fixed (#1747).

A root proven through a tablebase-solved child kept its whole clock with 2
walkers: the walker pool keeps expanding below the tablebase node (its
children are unproven), so the #1734 no-growth stop never fired. The answer
was already decided: selection's solved pre-pass sends every descent into the
highest-prior proving child, and final selection plays the visit leader among
the proving children -- once that leader IS the pre-pass child, more clock
cannot change the move (`SearchWorker._proven_won_answer_is_fixed`).
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.moves import index_to_move, move_to_index
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.time_manager import Deadline
from tests.test_uci_compliance_p2 import _Out
from tests.test_uci_final_info_matches_bestmove import _parse_info, _segments
from tests.test_uci_mate_witness import TWO_MATES, _mate_worker

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "syzygy_3man"
# Kxb2 goes into KRvK (the 3-man fixture): the only proving move.
TB_ONE = "k7/8/8/8/8/8/1r6/K6R w - - 0 1"
# In check from b2: Kxb2 and Rxb2 both go into KRvK.
TB_TWO = "k7/8/8/8/8/8/1r5R/1K6 w - - 0 1"


@pytest.fixture
def out(monkeypatch: pytest.MonkeyPatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


def _engine(walkers: int, fen: str, multi_pv: int, out: _Out) -> tuple[Engine, SearchWorker]:
    worker = _mate_worker(walkers, fen=fen)
    engine = Engine(worker, options=EngineOptions(search_walkers=walkers))
    for line in (f"setoption name SyzygyPath value {FIXTURE}",
                 f"setoption name MultiPV value {multi_pv}", "isready"):
        engine.dispatch(parse_command(line))
    end = time.monotonic() + 60.0
    while "readyok" not in out.lines and time.monotonic() < end:
        time.sleep(0.01)
    assert "readyok" in out.lines, out.text()
    return engine, worker


def _final_lines(seg: list[str], multi_pv: int) -> list[tuple[int, str, tuple[str, int]]]:
    """``(multipv, first move, score)`` of the final info line set."""
    infos = [_parse_info(ln) for ln in seg if ln.startswith("info ") and " pv " in ln]
    last: dict[int, dict[str, Any]] = {}
    for info in infos:
        last[int(info.get("multipv", 1))] = info
    return [(k, last[k]["pv"][0], last[k]["score"]) for k in sorted(last) if k <= multi_pv]


def chess_move_uci(action: int, board: chess.Board) -> str:
    return index_to_move(action, board).uci()


def _go(engine: Engine, out: _Out, fen: str, go: str) -> tuple[list[str], str, float]:
    start = len(out.lines)
    answered = len(out.bestmoves())
    t0 = time.monotonic()
    for line in ("ucinewgame", f"position fen {fen}", go):
        engine.dispatch(parse_command(line))
    assert len(out.wait_bestmoves(answered + 1, timeout=120.0)) == answered + 1, out.text()
    took = time.monotonic() - t0
    seg, best = _segments(out.lines[start:])[-1]
    return seg, best, took


_FENS = pytest.mark.parametrize(("fen", "kind"), [
    (TB_ONE, "tablebase"), (TB_TWO, "tablebase"), (TWO_MATES, "mate"),
], ids=["tb-quiet", "tb-in-check", "mate"])


@pytest.mark.parametrize("multi_pv", [1, 3])
@_FENS
def test_more_clock_changes_nothing_once_the_answer_is_fixed(
    monkeypatch: pytest.MonkeyPatch, out: _Out, fen: str, kind: str, multi_pv: int,
) -> None:
    """The proof that the stop cannot change the answer, in ONE run (2 walkers
    are not deterministic across runs before the proof): the go runs its whole
    clock with the stop disabled; at the first moment the stop would have
    fired, the move final selection plays and every other root child's visits
    and Q are recorded. At the end of the clock the played move is the same,
    and no other root child gained a visit or changed its Q -- so neither the
    bestmove nor any other MultiPV line (built from those children) can
    differ from what the stopped go reports. The final line set's moves and
    scores are compared too."""
    del kind
    real = SearchWorker._proven_won_answer_is_fixed
    snap: dict[str, Any] = {}

    def record_then_continue(self: SearchWorker, allowed: set[int] | None) -> bool:
        if not snap and real(self, allowed):
            tree, rid = self._tree, self._root_id
            assert tree is not None
            assert rid is not None
            actions, visits = self._filtered_root_visits(allowed)
            played = self._emitted_action(actions, visits, allowed)
            q_actions, _q_visits, q = tree.get_children_q(rid, 0.0)
            snap["played"] = played
            snap["others"] = {int(a): int(v) for a, v in zip(actions.tolist(), visits.tolist())
                              if int(a) != played}
            snap["q"] = {int(a): float(x) for a, x in zip(q_actions.tolist(), q.tolist())
                         if int(a) != played}
        return False

    monkeypatch.setattr(SearchWorker, "_proven_won_answer_is_fixed", record_then_continue)
    engine, worker = _engine(2, fen, multi_pv, out)
    try:
        seg, best, took = _go(engine, out, fen, "go movetime 1500")
        assert snap, "the answer never became fixed"
        tree, rid = worker._tree, worker._root_id
        assert tree is not None
        assert rid is not None
        actions, visits = worker._filtered_root_visits(None)
        q_actions, _q_visits, q = tree.get_children_q(rid, 0.0)
        board = chess.Board(fen)
        assert best == chess_move_uci(snap["played"], board)
        assert {int(a): int(v) for a, v in zip(actions.tolist(), visits.tolist())
                if int(a) != snap["played"]} == snap["others"]
        assert {int(a): float(x) for a, x in zip(q_actions.tolist(), q.tolist())
                if int(a) != snap["played"]} == snap["q"]
        assert took > 1.0  # it did run on
        assert _final_lines(seg, multi_pv)[0][1] == best
    finally:
        engine.close()


@pytest.mark.parametrize("multi_pv", [1, 3])
@_FENS
def test_the_stopped_go_answers_what_the_full_clock_answers(
    monkeypatch: pytest.MonkeyPatch, out: _Out, fen: str, kind: str, multi_pv: int,
) -> None:
    """The stopped go and the same go run to its full clock (the stop
    disabled) play the same move with the same leading line: move and score.
    The other MultiPV lines are unproven moves whose order can differ between
    two runs from visits made BEFORE the proof (2 walkers, thread timing) --
    the test above shows the clock after the proof never moves them."""
    engine, worker = _engine(2, fen, multi_pv, out)
    try:
        seg, best, took = _go(engine, out, fen, "go movetime 1500")
        stopped = (best, _final_lines(seg, multi_pv)[0], worker.last_stop_reason)
        monkeypatch.setattr(SearchWorker, "_proven_won_answer_is_fixed",
                            lambda _self, _allowed: False)
        seg_full, best_full, took_full = _go(engine, out, fen, "go movetime 1500")
        full = (best_full, _final_lines(seg_full, multi_pv)[0], worker.last_stop_reason)
    finally:
        engine.close()
    assert stopped[:2] == full[:2], (stopped, full)
    if kind == "tablebase":
        assert stopped[2] == "proven_won_answer_fixed", stopped
        assert full[2] == "time_margin", full
        assert took < took_full, (took, took_full)
        assert took < 1.2, took
        assert any("proof fixes the move" in ln for ln in seg), seg[-3:]
    else:
        # A mate proof reached from a fresh tree can still grow here; the
        # stopped go may also stop on #1734's no-growth rule.
        assert stopped[2] in ("solved_root", "proven_won_answer_fixed"), stopped
        assert full[2] in ("solved_root", "time_margin"), full


def test_the_measurement_note_reports_a_proven_root_searched_on(
    monkeypatch: pytest.MonkeyPatch, out: _Out,
) -> None:
    """With the stop out of the way (as for a drawn or lost root today), the
    final line says when the root was proven and what the clock bought after
    that: the number a rule for drawn / lost roots needs from a game log."""
    monkeypatch.setattr(SearchWorker, "_proven_won_answer_is_fixed",
                        lambda _self, _allowed: False)
    engine, worker = _engine(2, TB_ONE, 1, out)
    try:
        seg, _best, _took = _go(engine, out, TB_ONE, "go movetime 600")
        assert worker.root_proven_at is not None
    finally:
        engine.close()
    notes = [ln for ln in seg if "proven won root searched on" in ln]
    assert notes, seg[-3:]
    assert "nodes more" in notes[-1]


@pytest.mark.parametrize("go", ["go nodes 3000 movetime 5000", "go depth 3 movetime 5000",
                                "go mate 3 movetime 1500"])
def test_bounded_gos_keep_their_own_stop(out: _Out, go: str) -> None:
    """`go nodes` / `depth` / `mate` keep their own bounds, as in #1734."""
    engine, worker = _engine(2, TB_ONE, 1, out)
    try:
        _go(engine, out, TB_ONE, go)
        assert worker.last_stop_reason != "proven_won_answer_fixed"
    finally:
        engine.close()


def test_go_infinite_on_a_proven_won_root_still_waits_for_its_stop(out: _Out) -> None:
    """`go infinite` (and ponder: `stop_sensitive`) answers only after `stop`."""
    engine, worker = _engine(2, TB_ONE, 1, out)
    try:
        answered = len(out.bestmoves())
        for line in ("ucinewgame", f"position fen {TB_ONE}", "go infinite"):
            engine.dispatch(parse_command(line))
        time.sleep(1.0)
        assert len(out.bestmoves()) == answered, out.text()
        assert worker._root_solved_status() == 1
        engine.dispatch(parse_command("stop"))
        assert len(out.wait_bestmoves(answered + 1, timeout=30.0)) == answered + 1
        assert worker.last_stop_reason != "proven_won_answer_fixed"
    finally:
        engine.close()


@pytest.mark.parametrize("searchmoves", ["h1h8 a1b2", "h1h8 h1h7"])
def test_a_searchmoves_go_never_takes_the_walker_rule(out: _Out, searchmoves: str) -> None:
    """Review D, F-3: with walkers installed, a `searchmoves` go runs the
    CLASSIC route (`_run_one_chunk`: the walker paths have no root filter).
    The rule is gated on the route the chunk ran, so it never fires there;
    the answer is one of the allowed moves (the proof itself when allowed,
    which classic's solved-root stop answers)."""
    engine, worker = _engine(2, TB_ONE, 1, out)
    try:
        _seg, best, _took = _go(engine, out, TB_ONE, f"go movetime 800 searchmoves {searchmoves}")
        assert worker._last_chunk_on_walkers is False
    finally:
        engine.close()
    assert best in searchmoves.split()
    assert worker.last_stop_reason != "proven_won_answer_fixed"
    if "a1b2" in searchmoves:
        assert best == "a1b2"


def test_a_growing_classic_proven_root_keeps_its_clock_with_walkers_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review D, F-3: #1734 Q5's growing classic proven root (a shorter mate
    could still change `score mate N`) keeps its clock -- also with 2 walkers
    installed, when `searchmoves` sends the go down the classic route."""
    from tests.test_uci_mate_witness import _proven_root_worker

    worker, board = _proven_root_worker(2)
    nodes = [worker._tree_node_count()]

    def growing_chunk(self: SearchWorker, *_args: Any, **_kwargs: Any) -> tuple[float, int]:
        self._last_chunk_on_walkers = False  # the classic route, as for `searchmoves`
        nodes[0] += 8
        return 0.9, 8

    monkeypatch.setattr(SearchWorker, "_run_one_chunk", growing_chunk)
    monkeypatch.setattr(SearchWorker, "_tree_node_count", lambda _self: nodes[0])
    try:
        start = time.monotonic()
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(300),
                   max_nodes=None, root_moves=tuple(m.uci() for m in board.legal_moves))
        assert worker.last_stop_reason not in ("solved_root", "proven_won_answer_fixed")
        assert time.monotonic() - start > 0.2
    finally:
        worker.close()


def test_a_note_survives_the_final_emissions_dedup() -> None:
    """Review D, F-2 (Codex P2 x2): when the stopping chunk also hit the
    periodic emission, the final emission repeats the same lines and was
    dropped as a duplicate -- with the stop's note (or #1747's measurement)
    in it. A new note is always printed; a repeat without one still is not."""
    worker = _mate_worker(2, fen=TB_ONE)
    board = chess.Board(TB_ONE)
    try:
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(None),
                   max_nodes=200)
        shown: list[dict[str, Any]] = []

        def show(**fields: Any) -> None:
            shown.append(fields)

        # The same lines as a periodic emission just showed (same ranking).
        worker._emit_pv_info(show, board, 0.9, 200, 10, None, lead_move="a1b2")
        assert shown
        before = len(shown)
        worker._emit_pv_info(show, board, 0.9, 200, 10, None, lead_move="a1b2")
        assert len(shown) == before  # same lines, no note: deduplicated as before
        worker._emit_pv_info(show, board, 0.9, 200, 10, None, lead_move="a1b2",
                             note="proven won root: the proof fixes the move")
        assert any("proof fixes the move" in (f.get("string") or "") for f in shown[before:]), (
            shown[before:])
    finally:
        worker.close()


def _two_proof_tree(walkers: int = 2) -> tuple[SearchWorker, chess.Board, int, int]:
    """A worker whose tree holds TB_TWO's root with both captures marked as
    proven losses for the opponent: ``(worker, board, low, high)``, the two
    capture action indices ordered by their tree prior."""
    board = chess.Board(TB_TWO)
    # Distinct root priors (the flat test policy gives every move the same).
    worker = _mate_worker(walkers, {"b1b2": 0.0, "h2b2": 2.0, "b1a1": -2.0, "b1c1": -2.0},
                          fen=TB_TWO)
    worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(None),
               max_nodes=200)
    tree, rid = worker._tree, worker._root_id
    assert tree is not None
    assert rid is not None
    caps = [int(move_to_index(chess.Move.from_uci(u), board)) for u in ("b1b2", "h2b2")]
    actions, priors = tree.get_children_priors(rid)
    prior = {int(a): float(p) for a, p in zip(actions.tolist(), priors.tolist())}
    low, high = sorted(caps, key=lambda a: prior[a])
    assert prior[low] < prior[high]
    for a in caps:
        tree.mark_solved_path(np.array([rid, tree.find_child(rid, a)], np.int32), -1)
    assert worker._root_solved_status() == 1
    return worker, board, low, high


@pytest.mark.parametrize(("leader", "fixed"), [("high", True), ("low", False), ("sibling", True)])
def test_the_answer_is_fixed_only_once_the_pre_pass_child_leads(
    monkeypatch: pytest.MonkeyPatch, leader: str, fixed: bool,
) -> None:
    """Two proving moves. Every later descent goes to the higher-prior one
    (the pre-pass). While the lower-prior one still leads on visits from
    before the proof, final selection would play it now but the other later
    -- the stop must wait; once the pre-pass child leads, the move is fixed.
    "sibling": a NON-proving move leads overall on pre-proof visits while the
    pre-pass child leads among the proving ones -- still fixed (final
    selection plays only a proving child; review D's surviving mutant took
    the leader over all children)."""
    worker, _board, low, high = _two_proof_tree()
    try:
        actions, visits = worker._filtered_root_visits(None)
        lead = low if leader == "low" else high
        top = int(visits.max())
        visits = np.where(actions == lead, top + 100, np.minimum(visits, 1))
        if leader == "sibling":
            sibling = next(int(a) for a in actions.tolist() if int(a) not in (low, high))
            visits = np.where(actions == sibling, top + 200, visits)
        monkeypatch.setattr(worker, "_filtered_root_visits",
                            lambda _allowed: (actions, visits.astype(np.int32)))
        assert worker._proven_won_answer_is_fixed(None) is fixed
    finally:
        worker.close()


def test_a_proof_outside_searchmoves_does_not_fix_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``searchmoves`` excludes the higher-prior proving move: the pre-pass
    child among the ALLOWED moves is the lower-prior one, so its lead fixes
    the answer; counted over every move it would not (the excluded move is
    the pre-pass child there)."""
    worker, _board, low, high = _two_proof_tree()
    try:
        actions, visits = worker._filtered_root_visits(None)
        allowed = {int(a) for a in actions.tolist()} - {high}
        visits = np.where(actions == low, int(visits.max()) + 100, np.minimum(visits, 1))
        visits = np.where(actions == high, 0, visits).astype(np.int32)
        monkeypatch.setattr(
            worker, "_filtered_root_visits",
            lambda allowed_idx: (actions, visits) if allowed_idx is None else (
                actions[np.isin(actions, list(allowed_idx))],
                visits[np.isin(actions, list(allowed_idx))]))
        assert worker._proven_won_answer_is_fixed(allowed) is True
        assert worker._proven_won_answer_is_fixed(None) is False
    finally:
        worker.close()


def test_the_rule_is_for_won_roots_only() -> None:
    """A drawn or lost proven root, or an unproven one, never counts as fixed
    (#1747 leaves those to today's rule)."""
    worker = _mate_worker(2, fen=chess.STARTING_FEN)
    try:
        worker.run(chess.Board(), stop_event=threading.Event(), deadline=Deadline(None),
                   max_nodes=200)
        assert worker._root_solved_status() == 0
        assert worker._proven_won_answer_is_fixed(None) is False
        tree, rid = worker._tree, worker._root_id
        assert tree is not None
        assert rid is not None
        tree.mark_solved_path(np.array([rid], np.int32), 2)
        assert worker._proven_won_answer_is_fixed(None) is False
    finally:
        worker.close()
