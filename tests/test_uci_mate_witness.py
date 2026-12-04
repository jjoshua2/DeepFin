"""`go mate N` / `score mate N`: what the engine prints is the mate it proved.

1. A `mate` stop plays the root move whose proof met the bound. Final selection
   is outcome-only (Gumbel survivor, then visits among proven wins), and
   root-parallel Gumbel proves several candidates at once: it answered
   `go mate 2` with a proven mate in 3 (the high-prior survivor), after stopping
   because a different move mates in 2.
2. A `score mate N` line's pv is the line that delivers that mate. The visit PV
   follows the most visited proven child below a WIN node, which can mate later
   than the proof the distance was read from (`score mate 2 ... pv` of nine plies).

Both run the real engine (`Engine.dispatch` over parsed UCI lines, as the stdin
loop does) on deterministic CPU evaluators: a flat value and a policy that
favours checks, so small searches prove short mates.
"""
from __future__ import annotations

import dataclasses
import sys
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest
import torch

import chess_anti_engine.uci.engine as engine_module
from chess_anti_engine.encoding.encode import encode_position
from chess_anti_engine.encoding.plane_decode import _board_from_bitboards, decode_step0_bitboards
from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.mcts.gumbel import GumbelConfig
from chess_anti_engine.mcts.solved_root import SolvedRootWitnessUnavailable
from chess_anti_engine.moves import POLICY_SIZE, move_to_index
from chess_anti_engine.uci import protocol
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.protocol import parse_command
from chess_anti_engine.uci.score import q_to_cp
from chess_anti_engine.uci.search import SearchWorker, _pv_from_root_action, _uci_pv, _uci_to_index
from chess_anti_engine.uci.time_manager import Deadline
from tests.test_uci_compliance_p2 import _Out
from tests.test_uci_final_info_matches_bestmove import _parse_info, _segments
from tests.test_uci_info_line_protocol import _SpreadEvaluator

# White mates in 2 with the quiet Qg3 (f4g3) only; Re5+ (e4e5) mates in 3 by checks.
TWO_MATES = "8/8/8/7k/4RQ2/2K5/8/8 w - - 0 1"
SHORT, LONG = "f4g3", "e4e5"

# K+Q+R v K roots with a mate in 2 or 3 and no mate in 1 (the immediate-mate
# shortcut would answer those without a tree).
MATE_ROOTS = (
    "K6k/8/4R3/8/5Q2/8/8/8 w - - 0 1",
    "8/3K1k2/6R1/8/8/6Q1/8/8 w - - 0 1",
    "5k2/8/6Q1/8/1R6/8/8/7K w - - 0 1",
    "2R5/8/2Q1K3/8/8/8/8/k7 w - - 0 1",
    "8/8/8/6K1/3Q4/k7/8/6R1 w - - 0 1",
    "8/k7/4R3/8/1Q6/8/8/4K3 w - - 0 1",
    "8/8/QK6/6R1/8/7k/8/8 w - - 0 1",
    "8/8/8/R7/7Q/4K3/8/6k1 w - - 0 1",
    "1k6/7Q/8/R7/8/8/K7/8 w - - 0 1",
    "1R6/1K5k/8/8/8/8/8/Q7 w - - 0 1",
    "8/1K4R1/8/8/2Q5/k7/8/8 w - - 0 1",
    "8/8/8/2QK4/7k/8/6R1/8 w - - 0 1",
    "8/1K3Q2/3k4/8/R7/8/8/8 w - - 0 1",
    "7K/3R4/1Q6/8/8/8/8/2k5 w - - 0 1",
    "8/8/7R/8/4K3/8/1Q6/6k1 w - - 0 1",
    TWO_MATES,
)


@pytest.fixture(autouse=True)
def _debug_off() -> Iterator[None]:
    protocol.set_uci_debug(False)
    yield
    protocol.set_uci_debug(False)


@pytest.fixture
def out(monkeypatch) -> _Out:
    capture = _Out()
    monkeypatch.setattr(engine_module, "sys", SimpleNamespace(stdout=capture, stderr=sys.stderr))
    return capture


class _CheckSeeker:
    """Flat value; the policy favours checks (mates most). At ``root`` (matched
    on the side-to-move piece planes) the policy is ``root_logits`` instead."""

    def __init__(self, root: chess.Board | None = None,
                 root_logits: dict[str, float] | None = None) -> None:
        self._root_key = None
        self._root_pol = np.zeros(POLICY_SIZE, np.float32)
        if root is not None:
            self._root_key = decode_step0_bitboards(
                encode_position(root, input_extra_features="v1")[None])[0]
            for uci, logit in (root_logits or {}).items():
                self._root_pol[int(move_to_index(chess.Move.from_uci(uci), root))] = logit

    def evaluate_encoded(self, x: Any, relations: Any = None) -> tuple[np.ndarray, np.ndarray]:
        del relations
        keys = decode_step0_bitboards(np.asarray(x))
        pol = np.zeros((len(keys), POLICY_SIZE), np.float32)
        for i, key in enumerate(keys):
            if self._root_key is not None and np.array_equal(key, self._root_key):
                pol[i] = self._root_pol
                continue
            # Side-to-move frame: moves index the same as on the real board.
            b = _board_from_bitboards(key[:6], key[6:], -1)
            for move in b.legal_moves:
                if b.gives_check(move):
                    b.push(move)
                    mate = b.is_checkmate()
                    b.pop()
                    pol[i, int(move_to_index(move, b))] = 8.0 if mate else 4.0
        return pol, np.zeros((len(keys), 3), np.float32)


class _SeekerModule(torch.nn.Module):
    """`_CheckSeeker` as a model, for the device pools' DirectGPUEvaluator."""

    def __init__(self, seeker: _CheckSeeker) -> None:
        super().__init__()
        self.seeker = seeker
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, *_args: Any, **_kwargs: Any) -> dict[str, torch.Tensor]:
        pol, wdl = self.seeker.evaluate_encoded(x.detach().float().cpu().numpy())
        return {"policy": torch.from_numpy(pol), "wdl": torch.from_numpy(wdl)}


def _gumbel() -> GumbelConfig:
    return GumbelConfig(input_extra_features="v1", simulations=64, topk=16,
                        temperature=0.0, add_noise=False)


def _go(engine: Engine, out: _Out, fen: str, go: str) -> tuple[list[str], str]:
    start = len(out.lines)
    answered = len(out.bestmoves())
    for line in (f"position fen {fen}", go):
        engine.dispatch(parse_command(line))
    assert len(out.wait_bestmoves(answered + 1, timeout=120.0)) == answered + 1, out.text()
    seg, best = _segments(out.lines[start:])[-1]
    return seg, best


def _assert_mate_lines_deliver(seg: list[str], best: str, fen: str, bound: int | None) -> int:
    """Every `score mate` line's pv is legal and ends in checkmate within the
    announced distance (``mate N``: the mover mates in exactly 2N-1 plies;
    ``mate -N``: the mover is mated in exactly 2N -- shorter means the pv shows
    a weaker defence than the one the distance was read from); the final line leads with
    `bestmove`. Returns the final line's distance (``0 < N <= bound`` when a
    bound is given)."""
    infos = [_parse_info(ln) for ln in seg if ln.startswith("info ") and " pv " in ln]
    assert infos, seg
    for info in infos:
        kind, n = info["score"]
        if kind != "mate" or n == 0:
            continue
        b = chess.Board(fen)
        for tok in info["pv"]:
            move = chess.Move.from_uci(tok)
            assert move in b.legal_moves, (fen, info)
            b.push(move)
        assert b.is_checkmate(), f"{fen}: score mate {n} pv {info['pv']} does not mate"
        assert len(info["pv"]) == (2 * n - 1 if n > 0 else -2 * n), (
            f"{fen}: score mate {n} pv {info['pv']}")
    last = infos[-1]
    assert last["pv"][0] == best, (fen, last, best)
    kind, n = last["score"]
    assert kind == "mate", (fen, last)
    if bound is not None:
        assert 0 < n <= bound, f"{fen}: go mate {bound} answered {best} with score mate {n}"
    return n


def test_root_parallel_go_mate_plays_the_move_that_met_the_bound(out: _Out) -> None:
    board = chess.Board(TWO_MATES)
    logits = {LONG: 8.0, SHORT: 2.0}  # the survivor is the longer mate
    worker = SearchWorker(_CheckSeeker(board, logits), device="cpu", chunk_sims=64,
                          gumbel_cfg=_gumbel())
    worker.install_root_parallel_gumbel(
        [DirectGPUEvaluator(_SeekerModule(_CheckSeeker(board, logits)).eval(), device="cpu",
                            max_batch=64, use_amp=False, n_slots=2) for _ in range(2)],
        gather=8, as_factories=False,
    )
    engine = Engine(worker)
    try:
        seg, best = _go(engine, out, TWO_MATES, "go mate 2")
        assert worker.last_stop_reason == "mate"
        assert _assert_mate_lines_deliver(seg, best, TWO_MATES, 2) == 2
        assert best == SHORT
        # Non-vacuous: the longer mate was proven too, and outcome-only final
        # selection (no witness) would have played it.
        unrestricted = worker._build_final_search_result(
            board=board, total_nodes=0, last_value=1.0, tb_probe=None)
        assert (unrestricted.bestmove_uci, unrestricted.score_mate) == (LONG, 3)
    finally:
        engine.close()


@pytest.mark.parametrize("walkers", [1, 2])
def test_score_mate_pv_is_the_line_that_delivers_it(out: _Out, walkers: int) -> None:
    # Pseudo-random priors and values: the visit PV wanders off the mate line.
    worker = SearchWorker(_SpreadEvaluator(), device="cpu", chunk_sims=64, n_walkers=walkers,
                          walker_gather=8, gumbel_cfg=_gumbel())
    engine = Engine(worker)
    answered = visit_pv_differs = 0
    try:
        for fen in MATE_ROOTS:
            seg, best = _go(engine, out, fen, "go mate 3 nodes 6000")
            if worker.last_stop_reason != "mate":
                continue
            answered += 1
            _assert_mate_lines_deliver(seg, best, fen, 3)
            # Non-vacuous: count roots whose visit PV is not the mate line.
            board = chess.Board(fen)
            tree, root = worker._tree, worker._root_id
            assert tree is not None
            assert root is not None
            action = _uci_to_index(board, best)
            assert action is not None
            visit_pv = _uci_pv(board, _pv_from_root_action(tree, root, action))
            mate_pv = [_parse_info(ln) for ln in seg if " pv " in ln][-1]["pv"]
            visit_pv_differs += list(visit_pv) != mate_pv
    finally:
        engine.close()
    assert answered >= 10, answered
    assert visit_pv_differs >= 1, visit_pv_differs


@pytest.mark.parametrize("walkers", [1, 2])
@pytest.mark.parametrize("fen", [
    "8/5k2/8/5P2/8/7r/4q3/2K5 w - - 0 1",  # every white move allows a mate in one
    "7k/8/6KQ/8/8/8/8/8 b - - 0 1",  # Kg8 only (unsearched on classic), then Qg7#
    "k7/8/1K6/8/8/8/8/1Q6 b - - 0 1",  # mated in 2
])
def test_a_mated_line_shows_the_opponents_mate(out: _Out, walkers: int, fen: str) -> None:
    """`score mate -N`: the pv runs to the opponent's mate, not the visit line."""
    worker = SearchWorker(_SpreadEvaluator(), device="cpu", chunk_sims=64, n_walkers=walkers,
                          walker_gather=8, gumbel_cfg=_gumbel())
    engine = Engine(worker)
    mated = 0
    try:
        for go in ("go nodes 64", "go nodes 2000"):
            seg, best = _go(engine, out, fen, go)
            infos = [_parse_info(ln) for ln in seg if " pv " in ln]
            mated += any(f["score"][0] == "mate" and f["score"][1] < 0 for f in infos)
            if infos[-1]["score"][0] == "mate":
                _assert_mate_lines_deliver(seg, best, fen, None)
    finally:
        engine.close()
    if fen.startswith("k7") and walkers == 1:
        return  # classic proves no distance here (scored in cp): nothing to check
    assert mated, fen


# --- #1595: `go mate N` past a root solved by a longer mate -------------------
# Only a mate in 3 here (Qc3 / Rg2 lines), no mate in 2.
ONLY_MATE_IN_3 = "8/1K4R1/8/8/2Q5/k7/8/8 w - - 0 1"


def _mate_worker(walkers: int, root_logits: dict[str, float] | None = None,
                 fen: str = TWO_MATES) -> SearchWorker:
    seeker = _CheckSeeker(chess.Board(fen), root_logits) if root_logits else _CheckSeeker()
    return SearchWorker(seeker, device="cpu", chunk_sims=64, n_walkers=walkers,
                        walker_gather=8, gumbel_cfg=_gumbel())


@pytest.mark.parametrize("walkers", [1, 2])
def test_go_mate_keeps_hunting_past_a_longer_proven_mate(out: _Out, walkers: int) -> None:
    """The root prior favours Re5+ (mate in 3), so it is proven first and
    solves the root. Classic Gumbel then stopped (`mate_solved_root`) and the
    walker pool spent every visit on the proven move: both answered e4e5 with
    `score mate 3`, although Qg3 mates in 2. Qg3's prior is the lowest, so
    it is in the last group the hunt reaches."""
    worker = _mate_worker(walkers, {LONG: 8.0, SHORT: -4.0})
    engine = Engine(worker)
    try:
        seg, best = _go(engine, out, TWO_MATES, "go mate 2 movetime 20000")
        assert (best, worker.last_stop_reason) == (SHORT, "mate"), seg[-3:]
        assert _assert_mate_lines_deliver(seg, best, TWO_MATES, 2) == 2
    finally:
        engine.close()


@pytest.mark.parametrize("walkers", [1, 2])
@pytest.mark.parametrize("go", ["go mate 2 nodes 3000", "go mate 2 movetime 3000"])
def test_go_mate_with_only_a_longer_mate_answers_it_at_its_bound(
    out: _Out, walkers: int, go: str,
) -> None:
    """No mate in 2 exists: the hunt runs until the go's own bound stops it,
    then answers the proven mate in 3 with its real distance, never 2."""
    worker = _mate_worker(walkers)
    engine = Engine(worker)
    try:
        seg, best = _go(engine, out, ONLY_MATE_IN_3, go)
        thread = engine._search_thread  # the stop reason is set as the search returns
        if thread is not None:
            thread.join(10)
        if "nodes" in go:
            assert worker.last_stop_reason == "max_nodes"
        else:
            assert worker.last_stop_reason in ("time_margin", "external")
        assert _assert_mate_lines_deliver(seg, best, ONLY_MATE_IN_3, None) == 3
    finally:
        engine.close()


def _hunt_path_worker(path: str) -> SearchWorker:
    """A `_mate_worker` on the classic path, two walkers, or beside a live
    two-device multi-GPU PUCV pool."""
    worker = _mate_worker(2 if path == "walkers" else 1)
    if path == "pool":
        worker.install_multi_gpu_pucv(
            [DirectGPUEvaluator(_SeekerModule(_CheckSeeker()).eval(), device="cpu",
                                max_batch=64, use_amp=False, n_slots=2) for _ in range(2)],
            gather=8, as_factories=False,
        )
    return worker


@pytest.mark.parametrize(("path", "rule", "hunts"), [
    ("walkers", "any_twofold", True),  # controls: these searches do reach a hunt
    ("pool", "any_twofold", True),
    ("walkers", "in_tree_twofold", False),
    ("pool", "in_tree_twofold", False),
    ("classic", "in_tree_twofold", True),
])
def test_go_mate_hunts_only_on_a_tree_kept_under_the_configured_repetition_rule(
    out: _Out, monkeypatch, path: str, rule: str, hunts: bool,
) -> None:
    """#1593: a hunt chunk is restricted, so classic Gumbel, which resets a
    carried tree IN PLACE when its repetition rule is not the configured one
    (same object, every node renumbered from 0): each saved root id would then
    name another node. The walker and pool descents build their trees under
    the default rule whatever `RepetitionDraw` says, so under `in_tree_twofold`
    there is no hunt on such a tree and the go answers the proven mate from the
    whole root at its bound, as before the hunt (a tree a `go ... searchmoves`
    rebuilt is another matter: see the next test). Classic Gumbel applies the
    rule every chunk: it still hunts."""
    supports: list[set[int] | None] = []
    hooked = SearchWorker._run_one_chunk

    def logged(self, chunk, board, stop, tb_probe, allowed, **kwargs):
        supports.append(None if allowed is None else set(allowed))
        return hooked(self, chunk, board, stop, tb_probe, allowed, **kwargs)

    monkeypatch.setattr(SearchWorker, "_run_one_chunk", logged)
    worker = _hunt_path_worker(path)
    engine = Engine(worker)
    realized = {"classic": "gumbel", "walkers": "walker", "pool": "pucv_pool"}[path]
    try:
        # What `setoption name RepetitionDraw` calls. Not the setoption itself:
        # the engine's default options name classic Gumbel, so any setoption on
        # these hand-installed walker / pool paths trips its path invariant,
        # which tears them down to classic.
        worker.set_gumbel_field("repetition_draw", rule)
        assert worker.realized_search_path() == realized
        seg, best = _go(engine, out, ONLY_MATE_IN_3, "go mate 2 nodes 3000")
        thread = engine._search_thread  # the stop reason is set as the search returns
        if thread is not None:
            thread.join(10)
        assert worker.realized_search_path() == realized  # searched on that path
        assert worker._cfg.repetition_draw == rule
        assert worker.last_stop_reason == "max_nodes"
        assert any(sup is not None for sup in supports) is hunts, supports
        mate = _assert_mate_lines_deliver(seg, best, ONLY_MATE_IN_3, None)
        if hunts:
            assert mate == 3
            return
        # No mate in 2 exists: any proven mate shown is real and at least 3.
        assert mate >= 3
        board = chess.Board(ONLY_MATE_IN_3)
        tree, root = worker._tree, worker._root_id
        assert tree is not None
        assert root is not None
        assert tree.get_repetition_rule() == 0  # the premise: not the configured 1
        actions, _ = tree.get_children_visits(root)
        assert {int(a) for a in actions.tolist()} == {
            int(move_to_index(m, board)) for m in board.legal_moves}
    finally:
        engine.close()


# 1.Qc4+ Ka3 from here reaches ONLY_MATE_IN_3.
BEFORE_ONLY_MATE_IN_3 = "8/1K4R1/8/8/8/2Q5/k7/8 w - - 0 1"


def test_go_mate_on_walkers_hunts_on_a_tree_a_searchmoves_go_rebuilt(out: _Out, monkeypatch) -> None:
    """The no-hunt above is about the tree the walker descent built. A
    `go ... searchmoves` runs classic Gumbel, whose first chunk rebuilds the
    carried tree under `in_tree_twofold`, and the tree keeps that rule while
    it is carried: after 1.Qc4+ Ka3 the walker go searches it, the hunt can
    run on it without a rebuild, and it does (finding no mate in 2)."""
    supports: list[set[int] | None] = []
    hooked = SearchWorker._run_one_chunk

    def logged(self, chunk, board, stop, tb_probe, allowed, **kwargs):
        supports.append(None if allowed is None else set(allowed))
        return hooked(self, chunk, board, stop, tb_probe, allowed, **kwargs)

    monkeypatch.setattr(SearchWorker, "_run_one_chunk", logged)
    worker = _hunt_path_worker("walkers")
    engine = Engine(worker)
    try:
        worker.set_gumbel_field("repetition_draw", "in_tree_twofold")  # as in the test above
        _go(engine, out, BEFORE_ONLY_MATE_IN_3, "go nodes 400 searchmoves c3c4 g7g3")
        thread = engine._search_thread
        if thread is not None:
            thread.join(10)
        assert worker._tree is not None
        assert worker._tree.get_repetition_rule() == 1  # rebuilt by the searchmoves chunk
        supports.clear()
        seg, best = _go(engine, out, f"{BEFORE_ONLY_MATE_IN_3} moves c3c4 a2a3", "go mate 2 nodes 3000")
        thread = engine._search_thread
        if thread is not None:
            thread.join(10)
        assert worker.realized_search_path() == "walker"
        assert worker._tree is not None
        assert worker._tree.get_repetition_rule() == 1  # carried, not a fresh descent tree
        assert worker.last_stop_reason == "max_nodes"
        assert supports[0] is None, supports            # the walker go itself
        assert any(sup is not None for sup in supports), supports  # then the hunt
        assert _assert_mate_lines_deliver(seg, best, ONLY_MATE_IN_3, None) == 3
    finally:
        engine.close()


def test_plain_go_still_stops_on_a_solved_root(out: _Out) -> None:
    """No mate request: a root solved by the longer mate ends the search as
    before (classic: nothing left to grow), with that mate reported."""
    worker = _mate_worker(1, {LONG: 8.0})
    engine = Engine(worker)
    try:
        seg, best = _go(engine, out, TWO_MATES, "go nodes 20000")
        assert worker.last_stop_reason == "no_progress"
        assert best == LONG
        assert _assert_mate_lines_deliver(seg, best, TWO_MATES, None) == 3
    finally:
        engine.close()


def test_mate_hunt_groups_never_hold_a_lone_move() -> None:
    """A one-move root is never simulated, so a lone move waits for another
    leftover, or is paired with a proven non-winning move once nothing else
    is queued."""
    from chess_anti_engine.uci.search import _MateHunt

    paired = _MateHunt(tree=None, home_root=0, home_support=None, pad=[9],
                       home_actions=frozenset(), home_visits=0)
    paired.add_group([1])
    assert paired.groups == [frozenset({1, 9})]
    waiting = _MateHunt(tree=None, home_root=0, home_support=None, pad=[],
                        home_actions=frozenset(), home_visits=0)
    waiting.add_group([1])
    assert (waiting.groups, waiting.stray) == ([], [1])
    waiting.add_group([2, 3])
    assert (waiting.groups, waiting.stray) == ([frozenset({1, 2, 3})], [])


def test_mate_hunt_home_fingerprint_is_its_actions_and_visits() -> None:
    """`_mate_hunt_home_intact` decides whether the hunt's saved home id still
    names the solved root after a chunk. An in-place `tree.reset()` renumbers
    every node, and a rebuilt node at that id can hold the same position (a
    transposition) -- the same child actions -- with other visits. Actions
    alone called it intact; the visit total tells it apart. Both fingerprint
    fields are required, so a construction site cannot leave one out."""
    from chess_anti_engine.mcts._mcts_tree import MCTSTree
    from chess_anti_engine.uci.search import _MateHunt, _mate_hunt_home_intact

    actions = np.array([3, 5, 8], dtype=np.int32)
    priors = np.full(3, 1.0 / 3.0, dtype=np.float64)

    def build(tree: MCTSTree, child_visits: list[int]) -> int:
        root = tree.add_root(0, 0.0)
        tree.expand(root, actions, priors)
        for a, n in zip(actions.tolist(), child_visits):
            for _ in range(n):
                tree.backprop(np.array([root, tree.find_child(root, int(a))], dtype=np.int32), 0.0)
        return root

    tree = MCTSTree()
    home = build(tree, [4, 2, 1])
    acts, visits = tree.get_children_visits(home)
    hunt = _MateHunt(tree=tree, home_root=home, home_support=None, pad=[],
                     home_actions=frozenset(int(a) for a in acts.tolist()),
                     home_visits=int(visits.sum()))
    assert hunt.home_visits == 7
    assert _mate_hunt_home_intact(tree, hunt)
    # Rebuilt in place (same object, ids from 0): the same actions at the home
    # id, other visits.
    tree.reset()
    assert build(tree, [1, 1, 0]) == home
    assert {int(a) for a in tree.get_children_visits(home)[0].tolist()} == set(hunt.home_actions)
    assert not _mate_hunt_home_intact(tree, hunt)
    required = {f.name for f in dataclasses.fields(_MateHunt)
                if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}
    assert {"home_actions", "home_visits"} <= required


def test_go_mate_hunt_round_robin_does_not_starve_a_later_group(out: _Out) -> None:
    """topk 2: the first group (Qh6+ / Qg5+, both hanging the queen) can never
    be solved, so only round robin reaches the group holding Qg3 (mate in 2,
    lowest prior). Without it the hunt spends the whole bound on group one."""
    seeker = _CheckSeeker(chess.Board(TWO_MATES),
                          {LONG: 10.0, "f4h6": 9.0, "f4g5": 9.0, SHORT: -4.0})
    worker = SearchWorker(seeker, device="cpu", chunk_sims=64, n_walkers=1,
                          gumbel_cfg=dataclasses.replace(_gumbel(), topk=2))
    engine = Engine(worker)
    try:
        seg, best = _go(engine, out, TWO_MATES, "go mate 2 nodes 8000")
        assert (best, worker.last_stop_reason) == (SHORT, "mate"), seg[-3:]
    finally:
        engine.close()


def test_a_hunts_info_lines_lead_with_the_shortest_proven_mate(out: _Out) -> None:
    """The watchdog plays the last info line's head, so the hunt ranks the
    shortest proven mate first. Root-parallel Gumbel leaves a root where Re5+
    (mate in 3, the visit and outcome leader) and Qg3 (mate in 2) are both
    proven; a hunt for `go mate 1` on it must print Qg3's line first."""
    board = chess.Board(TWO_MATES)
    logits = {LONG: 8.0, SHORT: 2.0}
    worker = SearchWorker(_CheckSeeker(board, logits), device="cpu", chunk_sims=64,
                          gumbel_cfg=_gumbel())
    worker.install_root_parallel_gumbel(
        [DirectGPUEvaluator(_SeekerModule(_CheckSeeker(board, logits)).eval(), device="cpu",
                            max_batch=64, use_amp=False, n_slots=2) for _ in range(2)],
        gather=8, as_factories=False,
    )
    engine = Engine(worker)
    try:
        _go(engine, out, TWO_MATES, "go mate 2")
        lines: list[dict[str, Any]] = []

        def emit() -> dict[str, Any]:
            worker._emit_pv_info(lambda **fields: lines.append(fields), board, 1.0, 0, 0,
                                 None, allowed_root_indices=None)
            return lines[-1]

        before = emit()
        assert (before["pv"][0], before["score_mate"]) == (LONG, 3), before  # non-vacuous
        worker._start_mate_hunt(board, None, 1)
        led = emit()
        assert (led["pv"][0], led["score_mate"]) == (SHORT, 2), led
    finally:
        engine.close()


def _first_hunt_chunk_then(monkeypatch, action, move: str | None = None) -> list[int]:
    """Run ``action(worker, board, before=...)`` around the first hunt chunk
    (a restricted chunk of a go without searchmoves) -- the first one whose
    group holds ``move`` when given; returns a call counter."""
    calls = [0]
    original = SearchWorker._run_one_chunk

    def wrapped(self, chunk, board, stop, tb_probe, allowed, **kwargs):
        if (allowed is not None and calls[0] == 0
                and (move is None or _uci_to_index(board, move) in allowed)):
            calls[0] += 1
            action(self, board, before=True)
            result = original(self, chunk, board, stop, tb_probe, allowed, **kwargs)
            action(self, board, before=False)
            return result
        return original(self, chunk, board, stop, tb_probe, allowed, **kwargs)

    monkeypatch.setattr(SearchWorker, "_run_one_chunk", wrapped)
    return calls


def test_a_stop_right_after_a_groups_first_chunk_keeps_its_proof(monkeypatch) -> None:
    """Codex P2: a stop landing right after a group's FIRST chunk (no
    `_mate_hunt_advance` ran to record its new root) must still answer the
    group's shorter proven mate, not the solved root's longer one. The stop
    lands right after the first chunk of Qg3's group."""
    stop_event = threading.Event()

    def stop_after(_worker, _board, *, before: bool) -> None:
        if not before:
            stop_event.set()

    calls = _first_hunt_chunk_then(monkeypatch, stop_after, SHORT)
    # topk 2: the first search proves Re5+ (mate in 3) beside Qh6+; the first
    # hunt group is {Qh6+, Qg3}, where one chunk proves Qg3's mate in 2.
    seeker = _CheckSeeker(chess.Board(TWO_MATES), {LONG: 10.0, "f4h6": 9.0, SHORT: 5.0})
    worker = SearchWorker(seeker, device="cpu", chunk_sims=64, n_walkers=1,
                          gumbel_cfg=dataclasses.replace(_gumbel(), topk=2))
    try:
        result = worker.run(chess.Board(TWO_MATES), stop_event=stop_event,
                            deadline=Deadline(30_000), max_nodes=None, mate_moves=2)
        assert calls[0] == 1
        assert worker.last_stop_reason == "external"
        assert (result.bestmove_uci, result.score_mate) == (SHORT, 2)
    finally:
        worker.close()


@pytest.mark.parametrize("walkers", [1, 2])
def test_a_tree_replaced_mid_hunt_ends_the_hunt_cleanly(monkeypatch, walkers: int) -> None:
    """Codex P2: device recovery (`_reset_tree_keep_root_eval`, then the same
    restricted chunk rerun) replaces the tree under a hunt. The saved root ids
    belong to the dropped tree; reading them on the new one must not happen.
    The search goes on afresh and still answers the mate in 2. At walkers 2
    the next (unrestricted) chunk is a walker chunk, which needs the fresh
    tree's root expanded (#1670: without the rebuild it asserted and the
    engine played an unsearched fallback move)."""

    def replace_tree(worker, board, *, before: bool) -> None:
        if before:
            worker._reset_tree_keep_root_eval(board)

    calls = _first_hunt_chunk_then(monkeypatch, replace_tree)
    supports: list[set[int] | None] = []
    hooked = SearchWorker._run_one_chunk

    def logged(self, chunk, board, stop, tb_probe, allowed, **kwargs):
        supports.append(None if allowed is None else set(allowed))
        return hooked(self, chunk, board, stop, tb_probe, allowed, **kwargs)

    monkeypatch.setattr(SearchWorker, "_run_one_chunk", logged)
    worker = _mate_worker(walkers, {LONG: 8.0, SHORT: -4.0})
    try:
        result = worker.run(chess.Board(TWO_MATES), stop_event=threading.Event(),
                            deadline=Deadline(30_000), max_nodes=6000, mate_moves=2)
        assert calls[0] == 1
        assert result.nodes > 0
        # The hunt ended with its tree: the next chunk searches the whole
        # root afresh (a stale hunt would go on with its next group).
        replaced = next(i for i, sup in enumerate(supports) if sup is not None)
        assert supports[replaced + 1] is None, supports[:replaced + 2]
        assert (result.bestmove_uci, result.score_mate, worker.last_stop_reason) == (
            SHORT, 2, "mate")
    finally:
        worker.close()


def test_a_tree_reset_in_place_mid_hunt_ends_the_hunt_cleanly(monkeypatch) -> None:
    """#1593: classic Gumbel resets a carried tree IN PLACE when its
    repetition rule is not the configured one -- the same object, so the
    identity check passes, but every node is renumbered and the solved root's
    id names the first group's narrowed root. Flipping the tree's rule before
    the first hunt chunk fires that real reset; the hunt must end as for a
    replaced tree, and the search still answers the mate in 2."""
    seen: dict[str, Any] = {}

    def children(tree, node: int) -> set[int] | None:
        if not tree.is_expanded(node):
            return None
        return {int(a) for a in tree.get_children_visits(node)[0].tolist()}

    def flip_rule(worker, _board, *, before: bool) -> None:
        tree, home = worker._tree, worker._root_id
        assert tree is not None
        if before:
            assert home is not None
            seen.update(tree=tree, home=home, children=children(tree, home))
            tree.set_repetition_rule(1)  # the configured rule is any_twofold (0)
        else:
            seen.update(same=tree is seen["tree"], after=children(tree, seen["home"]))

    calls = _first_hunt_chunk_then(monkeypatch, flip_rule)
    supports: list[set[int] | None] = []
    hooked = SearchWorker._run_one_chunk

    def logged(self, chunk, board, stop, tb_probe, allowed, **kwargs):
        supports.append(None if allowed is None else set(allowed))
        return hooked(self, chunk, board, stop, tb_probe, allowed, **kwargs)

    monkeypatch.setattr(SearchWorker, "_run_one_chunk", logged)
    worker = _mate_worker(1, {LONG: 8.0, SHORT: -4.0})
    try:
        result = worker.run(chess.Board(TWO_MATES), stop_event=threading.Event(),
                            deadline=Deadline(30_000), max_nodes=6000, mate_moves=2)
        assert calls[0] == 1
        # Non-vacuous: that chunk reset the SAME tree, and the saved id now
        # names another node.
        assert seen["same"]
        assert seen["after"] != seen["children"], seen
        reset = next(i for i, sup in enumerate(supports) if sup is not None)
        # The hunt ended: the next chunk searches the whole root afresh (a
        # stale hunt goes on with a group, or stops on the stale root).
        assert supports[reset + 1:reset + 2] == [None], supports[:reset + 2]
        assert (result.bestmove_uci, result.score_mate, worker.last_stop_reason) == (
            SHORT, 2, "mate")
    finally:
        worker.close()


class _LosablePrimary(_CheckSeeker):
    """The primary (root-eval) evaluator on ``devices[0]``: every call raises
    once ``lost`` is set (the device failed mid-search)."""

    lost = False

    def evaluate_encoded(self, x: Any, relations: Any = None) -> tuple[np.ndarray, np.ndarray]:
        if self.lost:
            raise RuntimeError("CUDA error: device lost (injected)")
        return super().evaluate_encoded(x, relations)


class _OneDevicePool:
    """What the search sees of a live multi-GPU PUCV pool with one device:
    its rows (`PoolRowsEvaluator`, the restricted rerun after a primary
    failure) come from ``seeker``; a pool chunk records the root it is
    handed and stops the go."""

    n_devices = 1
    gather = 8

    def __init__(self, seeker: _CheckSeeker) -> None:
        self._seeker = seeker
        self.rows = 0
        self.chunks: list[tuple[bool, set[int], bool]] = []

    def worker_row_cap(self) -> int:
        return self.gather

    def evaluate_rows(self, xs: Any, relations: Any = None, *,
                      idle_limit: bool = False) -> tuple[np.ndarray, np.ndarray]:
        del relations, idle_limit
        self.rows += len(xs)
        return self._seeker.evaluate_encoded(xs)

    def run(self, *, tree: Any, root_id: int, root_cboard: Any,
            stop_event: threading.Event, **_kwargs: Any) -> int:
        actions, _ = tree.get_children_visits(root_id)
        self.chunks.append((bool(tree.is_expanded(root_id)),
                            {int(a) for a in actions.tolist()}, root_cboard is not None))
        stop_event.set()
        return 0

    def last_stats(self) -> SimpleNamespace:
        return SimpleNamespace(leaves=0, evaluated_rows=0, terminal_leaves=0, duplicate_leaves=0)

    def close(self) -> None:
        """No device threads to end (`SearchWorker.close` closes the pool)."""


@pytest.mark.parametrize("witness", [False, True], ids=["chunk", "witness"])
def test_a_tree_lost_beside_a_pool_rebuilds_the_pool_root(monkeypatch, witness: bool) -> None:
    """A tree is replaced under a hunt only beside a live multi-GPU PUCV
    pool: the primary fails during a hunt chunk (restricted, so classic
    Gumbel on the primary), and the chunk is rerun on the pool's rows on a
    fresh tree. The hunt then ends and the search goes on unrestricted, on
    the pool, whose chunk needs an expanded root with the board's whole
    support -- and the go's one root pre-expansion ran before the hunt.
    Before, `_run_pucv_pool_chunk` raised AssertionError (no tree) and the
    engine played its unsearched fallback move. ``witness``: the rerun chunk
    ends in `SolvedRootWitnessUnavailable`, the loop's other caller."""
    board = chess.Board(TWO_MATES)
    logits = {LONG: 8.0, SHORT: -4.0}
    primary = _LosablePrimary(board, logits)
    pool = _OneDevicePool(_CheckSeeker(board, logits))

    def lose_primary(worker, _board, *, before: bool) -> None:
        if before:
            # The pool goes live only now, so the search up to here ran on
            # the classic path: it proved the root and started the hunt.
            worker._pucv_pool = pool
            primary.lost = True
        elif witness:
            raise SolvedRootWitnessUnavailable(
                {0: 1}, (None, None, None, None, worker._tree, [worker._root_id]), {}, {0: 0},
            )

    calls = _first_hunt_chunk_then(monkeypatch, lose_primary)
    worker = SearchWorker(primary, device="cpu", chunk_sims=64, n_walkers=1,
                          walker_gather=8, gumbel_cfg=_gumbel())
    try:
        result = worker.run(board, stop_event=threading.Event(),
                            deadline=Deadline(30_000), max_nodes=6000, mate_moves=2)
        assert calls[0] == 1
        # The real recovery ran: primary marked failed, chunk rerun on the pool.
        assert worker._primary_failed
        assert pool.rows > 0
        legal = {int(move_to_index(m, board)) for m in board.legal_moves}
        # (expanded, children, root board): the whole root, not the hunt group's.
        assert pool.chunks == [(True, legal, True)], pool.chunks
        assert worker.last_stop_reason == "external"
        assert chess.Move.from_uci(result.bestmove_uci) in board.legal_moves
    finally:
        worker.close()


# --- #1687: a proven mate outlives a tree replaced mid-hunt ---------------


def _info_collector() -> tuple[list[dict[str, Any]], Any]:
    lines: list[dict[str, Any]] = []
    return lines, lambda **fields: lines.append(fields)


@pytest.mark.parametrize("witness", [False, True], ids=["chunk", "witness"])
def test_a_proven_mate_survives_a_tree_lost_beside_a_pool(monkeypatch, witness: bool) -> None:
    """The hunt holds a proven mate (Re5+, mate in 3: the solved root) when the
    primary fails in a hunt chunk and the beside-pool recovery reruns it on a
    fresh tree; the pool's first chunk then stops the go. The proof lived in
    the dropped tree: main answered the fresh tree's ordinary move with no
    mate score (`c3c4`). The answer must stay the proven mate, with the line
    that delivers it on the final info line."""
    board = chess.Board(TWO_MATES)
    logits = {LONG: 8.0, SHORT: -4.0}
    primary = _LosablePrimary(board, logits)
    pool = _OneDevicePool(_CheckSeeker(board, logits))

    def lose_primary(worker, _board, *, before: bool) -> None:
        if before:
            worker._pucv_pool = pool
            primary.lost = True
        elif witness:
            raise SolvedRootWitnessUnavailable(
                {0: 1}, (None, None, None, None, worker._tree, [worker._root_id]), {}, {0: 0},
            )

    calls = _first_hunt_chunk_then(monkeypatch, lose_primary)
    lines, info_cb = _info_collector()
    worker = SearchWorker(primary, device="cpu", chunk_sims=64, n_walkers=1,
                          walker_gather=8, gumbel_cfg=_gumbel())
    try:
        result = worker.run(board, stop_event=threading.Event(), deadline=Deadline(30_000),
                            max_nodes=6000, mate_moves=2, info_cb=info_cb)
        assert calls[0] == 1
        assert worker._primary_failed  # the real recovery ran
        assert pool.chunks
        assert (result.bestmove_uci, result.score_mate) == (LONG, 3)
        assert _delivers(board, result.pv, 3), result.pv
        assert (lines[-1]["pv"], lines[-1]["score_mate"]) == (result.pv, 3), lines[-1]
        # Its cp is a won root's, not the fresh, unsearched tree's (0 here).
        assert result.score_cp == lines[-1]["score_cp"] == q_to_cp(1.0)
        # In-search lines after the loss lead with it too (the watchdog's seed).
        assert worker._info_lead_move == LONG
    finally:
        worker.close()


class _VisitingPool(_OneDevicePool):
    """A pool chunk that searches: backs up 1..5 visits (and a value) into
    each of the fresh root's first ``moves`` children, then stops the go."""

    def __init__(self, seeker: _CheckSeeker, moves: int) -> None:
        super().__init__(seeker)
        self._moves = moves

    def run(self, *, tree: Any, root_id: int, root_cboard: Any,
            stop_event: threading.Event, **kwargs: Any) -> int:
        actions, _ = tree.get_children_visits(root_id)
        for i, action in enumerate(actions.tolist()[:self._moves]):
            path = np.array([root_id, tree.find_child(root_id, action)], dtype=np.int32)
            for _ in range(i % 5 + 1):
                tree.backprop(path, (i % 7 - 3) / 10.0)
        return super().run(tree=tree, root_id=root_id, root_cboard=root_cboard,
                           stop_event=stop_event, **kwargs)


def _carried_mate_block(monkeypatch, multi_pv: int, moves: int, witness: bool):
    """The #1687 beside-pool loss at MultiPV ``multi_pv``: returns the result,
    the final info block (from the carried line on) and the worker's fresh
    tree's searched root moves (index -> visits)."""
    board = chess.Board(TWO_MATES)
    logits = {LONG: 8.0, SHORT: -4.0}
    primary = _LosablePrimary(board, logits)
    pool = _VisitingPool(_CheckSeeker(board, logits), moves)

    def lose_primary(worker, _board, *, before: bool) -> None:
        if before:
            worker._pucv_pool = pool
            primary.lost = True
        elif witness:
            raise SolvedRootWitnessUnavailable(
                {0: 1}, (None, None, None, None, worker._tree, [worker._root_id]), {}, {0: 0},
            )

    _first_hunt_chunk_then(monkeypatch, lose_primary)
    lines, info_cb = _info_collector()
    worker = SearchWorker(primary, device="cpu", chunk_sims=64, n_walkers=1,
                          walker_gather=8, gumbel_cfg=_gumbel())
    worker.set_multi_pv(multi_pv)
    try:
        result = worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(30_000),
                            max_nodes=6000, mate_moves=2, info_cb=info_cb)
        assert worker._primary_failed  # the real recovery ran
        assert pool.chunks
        tree, root = worker._tree, worker._root_id
        assert tree is not None
        assert root is not None
        actions, visits = tree.get_children_visits(root)
        searched = {int(a): int(v) for a, v in zip(actions.tolist(), visits.tolist(), strict=True)
                    if v > 0}
    finally:
        worker.close()
    carried = max(i for i, f in enumerate(lines)
                  if f.get("string") == "mate proven before the search tree was replaced")
    return result, lines[carried:], searched


@pytest.mark.parametrize("witness", [False, True], ids=["chunk", "witness"])
@pytest.mark.parametrize("multi_pv", [3, 60])
def test_a_carried_mates_final_block_has_every_multipv_line(
    monkeypatch, multi_pv: int, witness: bool,
) -> None:
    """#1700: under MultiPV a carried answer's final block was its one line.
    It is the carried line as `multipv 1` (the move bestmove plays), then the
    fresh tree's searched lines minus the carried move, most visited first,
    as `multipv 2..k` -- at MultiPV 60 as many as the fresh tree searched."""
    board = chess.Board(TWO_MATES)
    result, block, searched = _carried_mate_block(monkeypatch, multi_pv, 12, witness)
    assert (result.bestmove_uci, result.score_mate) == (LONG, 3)
    assert (block[0]["multipv"], block[0]["pv"], block[0]["score_mate"]) == (1, result.pv, 3)
    def board_index(uci: str) -> int:
        index = _uci_to_index(board, uci)
        assert index is not None, uci
        return index

    long_idx = board_index(LONG)
    others = {a: v for a, v in searched.items() if a != long_idx}
    assert 3 <= len(others) < multi_pv or multi_pv == 3  # fills MultiPV 3, not 60
    rest = block[1:]
    assert len(rest) == min(multi_pv - 1, len(others)), (len(rest), others)
    assert [f["multipv"] for f in rest] == list(range(2, 2 + len(rest)))
    heads = [board_index(f["pv"][0]) for f in rest]
    assert len(set(heads)) == len(heads)
    assert long_idx not in heads
    assert all(h in others for h in heads)
    visits = [others[h] for h in heads]
    assert visits == sorted(visits, reverse=True), visits
    assert min(visits) >= max((v for a, v in others.items() if a not in heads), default=0)
    for f in rest:
        assert f["score_mate"] is None
        assert f["score_cp"] is not None
        b = board.copy()
        for uci in f["pv"]:
            move = chess.Move.from_uci(uci)
            assert move in b.legal_moves, f["pv"]
            b.push(move)


def test_a_carried_mate_with_no_searched_fresh_moves_adds_no_lines(monkeypatch) -> None:
    """The fresh tree searched nothing before the stop: no other line has a
    searched score, so the block is the carried line alone -- not the fresh
    root's unvisited children at its default value."""
    result, block, searched = _carried_mate_block(monkeypatch, 3, 0, False)
    assert searched == {}
    assert (result.bestmove_uci, result.score_mate) == (LONG, 3)
    assert [(f["multipv"], f["pv"]) for f in block] == [(1, result.pv)]


def test_a_carried_mates_other_lines_stay_inside_searchmoves() -> None:
    """Reviewer R2 on #1713: lines 2..k after a carried line are drawn from
    the go's `searchmoves` only -- visited moves inside the subset, minus the
    carried move. A subset holding only the carried move adds no line."""
    board = chess.Board()
    worker = _mate_worker(1, fen=chess.STARTING_FEN)
    worker.set_multi_pv(8)
    try:
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(30_000),
                   max_nodes=512)
        tree, root = worker._tree, worker._root_id
        assert tree is not None
        assert root is not None
        actions, visits = tree.get_children_visits(root)
        by_visits = [int(a) for a, v in sorted(zip(actions.tolist(), visits.tolist(), strict=True),
                                               key=lambda av: -av[1]) if v > 0]
        unvisited = [int(a) for a, v in zip(actions.tolist(), visits.tolist(), strict=True) if v == 0]
        assert len(by_visits) >= 6  # visited moves outside the subset exist
        assert unvisited
        carried = by_visits[0]
        carried_uci = next(m.uci() for m in board.legal_moves if _uci_to_index(board, m.uci()) == carried)
        inside = {by_visits[2], by_visits[4]}

        def other_lines(allowed: set[int]) -> list[dict[str, Any]]:
            lines, info_cb = _info_collector()
            worker._emit_pv_info(info_cb, board, 0.0, 512, 0, None,
                                 allowed_root_indices=allowed, after_line=carried_uci)
            return lines

        lines = other_lines({carried, *inside, unvisited[0]})
        assert [f["multipv"] for f in lines] == [2, 3]
        assert {_uci_to_index(board, f["pv"][0]) for f in lines} == inside
        assert other_lines({carried}) == []
    finally:
        worker.close()


_PROVEN_LOST = "7k/p4Q2/6K1/8/8/8/8/8 b - - 0 1"  # a7a6 / a7a5, then Qg7#
_PROVEN_DRAWN = "7k/6Q1/8/8/8/8/8/K7 b - - 0 1"  # Kxg7 only: K v K


def _proven_root_worker(walkers: int, fen: str = TWO_MATES,
                        status: int = 1) -> tuple[SearchWorker, chess.Board]:
    """A worker whose tree's root is ``fen`` proven ``status`` (won: a
    `go mate 3`; lost / drawn: a 4,000-node search)."""
    board = chess.Board(fen)
    worker = _mate_worker(walkers, fen=fen)
    if status == 1:
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(30_000),
                   max_nodes=None, mate_moves=3)
    else:
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(30_000),
                   max_nodes=4000)
    assert worker._root_solved_status() == status
    return worker, board


@pytest.mark.parametrize(("walkers", "fen", "status", "multi_pv"), [
    (1, TWO_MATES, 1, 1), (2, TWO_MATES, 1, 1), (1, TWO_MATES, 1, 3), (2, TWO_MATES, 1, 3),
    (1, _PROVEN_LOST, -1, 1), (2, _PROVEN_LOST, -1, 3), (2, _PROVEN_DRAWN, 2, 1),
], ids=["won-w1", "won-w2", "won-w1-mpv3", "won-w2-mpv3", "lost-w1", "lost-w2-mpv3",
        "drawn-w2"])
def test_a_clocked_go_on_a_proven_root_answers_from_the_proof_at_once(
    walkers: int, fen: str, status: int, multi_pv: int,
) -> None:
    """#1727: `go movetime 700` re-sent on a root the tree has proven.
    Classic Gumbel completes nothing on it and idled to its deadline; the
    walker pool (2 walkers) only revisits the proven lines -- on TWO_MATES
    1,690 chunks, 106k visits, 0 new nodes on CPU -- and ran to it. On two GPU
    roots the last chunk overran and the watchdog answered. Both now stop on
    the first chunk that does not grow the tree and answer the proof: won,
    lost or drawn, at any MultiPV. (The drawn root is forced: classic Gumbel
    returns its one move unsimulated and never proves it, so walkers only.)"""
    worker, board = _proven_root_worker(walkers, fen, status)
    worker.set_multi_pv(multi_pv)
    try:
        start = time.monotonic()
        result = worker.run(board.copy(), stop_event=threading.Event(),
                            deadline=Deadline(700), max_nodes=None)
        elapsed = time.monotonic() - start
        assert worker.last_stop_reason == "solved_root"
        assert elapsed < 0.3, elapsed
        assert chess.Move.from_uci(result.bestmove_uci) in board.legal_moves
        if status == 1:
            assert result.score_mate is not None
            assert _delivers(board, result.pv, result.score_mate), result.pv
    finally:
        worker.close()


@pytest.mark.parametrize(("bound", "reason"), [("nodes", "no_progress"), ("depth", "max_depth")])
def test_a_bounded_clocked_go_on_a_proven_root_keeps_its_own_stop_rule(
    bound: str, reason: str,
) -> None:
    """#1734 review R2: `go nodes N` / `go depth N` with a clock on a proven
    root are left out of the solved-root stop and keep their own: `nodes`
    stops on `no_progress` (classic Gumbel completes nothing there), `depth`
    on its bound (the proven line already reaches it)."""
    worker, board = _proven_root_worker(1)
    try:
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(700),
                   max_nodes=1_000_000 if bound == "nodes" else None,
                   max_depth=64 if bound == "depth" else None)
        assert worker.last_stop_reason == reason
    finally:
        worker.close()


def test_a_clocked_proven_root_that_still_grows_keeps_its_clock(monkeypatch) -> None:
    """#1734 review Q5: the stop is for a proven root the chunk could NOT
    grow. One whose chunks still add nodes (a shorter mate may yet be found)
    searches to its clock as before. The chunk is stubbed: it completes 8
    visits and adds 8 nodes each time."""
    worker, board = _proven_root_worker(1)
    nodes = [worker._tree_node_count()]

    def growing_chunk(_self, *_args, **_kwargs):
        nodes[0] += 8
        return 0.9, 8

    monkeypatch.setattr(SearchWorker, "_run_one_chunk", growing_chunk)
    monkeypatch.setattr(SearchWorker, "_tree_node_count", lambda _self: nodes[0])
    try:
        start = time.monotonic()
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(300),
                   max_nodes=None)
        assert worker.last_stop_reason != "solved_root"
        assert time.monotonic() - start > 0.2
    finally:
        worker.close()


def test_walkers_on_a_proven_won_root_never_grow_the_tree() -> None:
    """#1741: the solved-root stop answers after ONE chunk that does not grow
    the tree. On a root proven by mate lines no later chunk can grow it
    either: selection takes a proven-winning child outright, so every walker
    descent follows the proven lines into solved nodes. Pinned with the stop
    out of the way (a node bound): 20,000 more visits by 2 walkers add no
    node. If selection ever explores beside a mate proof, this fails and the
    one-chunk rule must be revisited. (A proof through a tablebase-solved
    node does grow -- walkers expand below it -- so there the stop does not
    fire and the go keeps its clock; this test does not cover that case.
    GPU window 9 read a rising `hashfull` on r1bk4 as growth; on CPU with the
    SL net its 280-node tree took 38.4M visits in 120 s and stayed at 280
    nodes -- `hashfull` was the arena reserve.)"""
    worker, board = _proven_root_worker(2)
    try:
        nodes = worker._tree_node_count()
        chunks: list[int] = []
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(60_000),
                   max_nodes=20_000, on_chunk=chunks.append)
        assert len(chunks) >= 2, chunks  # several walker chunks, not one
        assert chunks[-1] >= 20_000, chunks
        assert worker._tree_node_count() == nodes
        assert worker._root_solved_status() == 1
    finally:
        worker.close()


def test_walkers_on_an_unproven_root_do_grow_the_tree() -> None:
    """The control: the same worker and bound on a root it has not proven
    (the start position) add nodes, so the test above can fail."""
    worker = _mate_worker(2, fen=chess.STARTING_FEN)
    try:
        board = chess.Board()
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(60_000),
                   max_nodes=512)
        nodes = worker._tree_node_count()
        worker.run(board.copy(), stop_event=threading.Event(), deadline=Deadline(60_000),
                   max_nodes=4_000)
        assert worker._tree_node_count() > nodes
    finally:
        worker.close()


@pytest.mark.parametrize("walkers", [1, 2])
def test_go_infinite_on_a_proven_root_still_waits_for_its_stop(walkers: int) -> None:
    """UCI: `go infinite` (and ponder) answers only after `stop`, proven root
    or not."""
    worker, board = _proven_root_worker(walkers)
    stop = threading.Event()
    box: dict[str, Any] = {}
    thread = threading.Thread(target=lambda: box.setdefault("r", worker.run(
        board.copy(), stop_event=stop, deadline=Deadline(None), max_nodes=None,
        stop_sensitive=True)))
    try:
        thread.start()
        thread.join(0.2)
        assert thread.is_alive()
        stop.set()
        thread.join(10.0)
        assert not thread.is_alive()
        result = box["r"]
        assert result.score_mate is not None
        assert _delivers(board, result.pv, result.score_mate), result.pv
    finally:
        stop.set()
        thread.join(10.0)
        worker.close()


_MATE_IN_ONE_1728 = "r1n2knr/pp1Qppb1/6pp/1P5q/P2p4/N2bPP1P/2PB4/R3K1NR w KQ - 6 19"  # Qd8#


@pytest.mark.parametrize("go", ["go depth 6", "go movetime 300"])
def test_a_mate_in_one_under_multipv_prints_its_one_scored_line(out: _Out, go: str) -> None:
    """#1728: under a limited go, a mate in one on a FRESH position is played
    without searching -- no tree, so under MultiPV 3 no other move has a score
    and the go prints one line: `multipv 1`, `nodes 1`, `score mate 1`. The
    same rule as a carried mate's block (#1713): no line without a score."""
    engine = Engine(_mate_worker(1, fen=_MATE_IN_ONE_1728))
    try:
        engine.dispatch(parse_command("setoption name MultiPV value 3"))
        seg, best = _go(engine, out, _MATE_IN_ONE_1728, go)
        pv_lines = [ln for ln in seg if " pv " in ln]
        assert best == "d7d8"
        assert len(pv_lines) == 1, seg
        assert " multipv 1 " in pv_lines[0]
        assert " nodes 1 " in pv_lines[0]
        assert " score mate 1 " in pv_lines[0]
        assert pv_lines[0].endswith(" pv d7d8")
    finally:
        engine.close()


@pytest.mark.parametrize("go", ["go depth 6", "go movetime 300", "go nodes 5000"])
def test_a_mate_in_one_on_a_kept_tree_prints_that_trees_searched_lines(
    out: _Out, go: str,
) -> None:
    """#1728 review: a `go infinite` searches a mate-in-one root (an open-ended
    go takes no shortcut) and keeps its tree; a limited `go` on the same
    position then answers the mate without searching. Lines 2..3 are owed
    (#1713: up to k lines, the moves the tree visited, real scores only):
    they come from the kept tree, ranked after the mate, at its node count.
    Main printed the mate's line alone."""
    engine = Engine(_mate_worker(1, fen=_MATE_IN_ONE_1728))
    try:
        engine.dispatch(parse_command("setoption name MultiPV value 3"))
        engine.dispatch(parse_command(f"position fen {_MATE_IN_ONE_1728}"))
        engine.dispatch(parse_command("go infinite"))
        until = time.monotonic() + 60.0
        while not any(" multipv 3 " in ln for ln in list(out.lines)):
            assert time.monotonic() < until, out.text()
            time.sleep(0.02)
        engine.dispatch(parse_command("stop"))
        assert len(out.wait_bestmoves(1, timeout=60.0)) == 1, out.text()
        seg, best = _go(engine, out, _MATE_IN_ONE_1728, go)
        pv_lines = [ln for ln in seg if " pv " in ln]
        assert best == "d7d8"
        assert [_parse_info(ln)["multipv"] for ln in pv_lines] == [1, 2, 3], seg
        assert " score mate 1 " in pv_lines[0]
        assert pv_lines[0].endswith(" pv d7d8")
        heads = [_parse_info(ln)["pv"][0] for ln in pv_lines[1:]]
        assert "d7d8" not in heads, seg
        assert len(set(heads)) == 2, seg
        assert all(" nodes 1 " in ln for ln in pv_lines), seg
        assert all(" score cp " in ln or " score mate " in ln for ln in pv_lines[1:]), seg
    finally:
        engine.close()


@pytest.mark.parametrize(("infinite", "go", "allowed"), [
    # an unrestricted kept tree: lines 2..3 only from the new go's searchmoves
    ("go infinite", "go depth 6 searchmoves d7d8 a1c1 h1h2", {"a1c1", "h1h2"}),
    # a kept tree that visited none of them: the mate's line alone
    ("go infinite searchmoves d7d8 a1a2 a1b1", "go depth 6 searchmoves d7d8 a1c1 h1h2", set()),
])
def test_a_mate_in_one_on_a_kept_tree_keeps_to_the_new_gos_searchmoves(
    out: _Out, infinite: str, go: str, allowed: set[str],
) -> None:
    """#1735 review: the kept tree's lines after a mate-in-one answer obey the
    NEW go's `searchmoves`. A move it excludes never prints, even when the
    kept tree searched it (the review's N1 mutant leaked a1a2 / a1b1)."""
    engine = Engine(_mate_worker(1, fen=_MATE_IN_ONE_1728))
    try:
        engine.dispatch(parse_command("setoption name MultiPV value 3"))
        engine.dispatch(parse_command(f"position fen {_MATE_IN_ONE_1728}"))
        engine.dispatch(parse_command(infinite))
        until = time.monotonic() + 60.0
        while not any(" multipv 3 " in ln for ln in list(out.lines)):
            assert time.monotonic() < until, out.text()
            time.sleep(0.02)
        time.sleep(0.2)  # a few more chunks: the kept tree's other moves gain visits
        engine.dispatch(parse_command("stop"))
        assert len(out.wait_bestmoves(1, timeout=60.0)) == 1, out.text()
        seg, best = _go(engine, out, _MATE_IN_ONE_1728, go)
        pv_lines = [ln for ln in seg if " pv " in ln]
        assert best == "d7d8"
        assert pv_lines[0].endswith(" pv d7d8"), seg
        heads = [_parse_info(ln)["pv"][0] for ln in pv_lines[1:]]
        assert set(heads) <= allowed, seg
        if not allowed:
            assert len(pv_lines) == 1, seg
    finally:
        engine.close()


def _delivers(board: chess.Board, pv: tuple[str, ...], mate: int) -> bool:
    b = board.copy()
    for uci in pv:
        move = chess.Move.from_uci(uci)
        if move not in b.legal_moves:
            return False
        b.push(move)
    return b.is_checkmate() and len(pv) == 2 * mate - 1


@pytest.mark.parametrize("walkers", [1, 2])
def test_a_proven_mate_survives_a_tree_replaced_before_a_stop(monkeypatch, walkers: int) -> None:
    """Walker path: the tree is replaced under the hunt (dropped before its
    first group chunk) and the go is stopped right after that chunk, before
    the fresh search can prove anything. The proven Re5+ mate in 3 is still
    the answer."""
    stop_event = threading.Event()

    def replace_then_stop(worker, board, *, before: bool) -> None:
        if before:
            worker._reset_tree_keep_root_eval(board)
        else:
            stop_event.set()

    calls = _first_hunt_chunk_then(monkeypatch, replace_then_stop)
    worker = _mate_worker(walkers, {LONG: 8.0, SHORT: -4.0})
    try:
        result = worker.run(chess.Board(TWO_MATES), stop_event=stop_event,
                            deadline=Deadline(30_000), max_nodes=None, mate_moves=2)
        assert calls[0] == 1
        assert worker.last_stop_reason == "external"
        assert (result.bestmove_uci, result.score_mate) == (LONG, 3)
        assert _delivers(chess.Board(TWO_MATES), result.pv, 3), result.pv
    finally:
        worker.close()


def test_a_carried_mate_is_replaced_by_a_shorter_fresh_proof(monkeypatch) -> None:
    """The carry is a floor, not a pin: after the tree is lost the fresh
    search goes on and proves Qg3's mate in 2, which is the answer -- and the
    final info line's (Codex P2: the carried move kept the info-line lead)."""

    def replace_tree(worker, board, *, before: bool) -> None:
        if before:
            worker._reset_tree_keep_root_eval(board)

    calls = _first_hunt_chunk_then(monkeypatch, replace_tree)
    leads: list[str | None] = []
    park = SearchWorker._park_mate_hunt

    def parked(self, *args, **kwargs):
        support = park(self, *args, **kwargs)
        leads.append(self._info_lead_move)
        return support

    monkeypatch.setattr(SearchWorker, "_park_mate_hunt", parked)
    lines, info_cb = _info_collector()
    worker = _mate_worker(1, {LONG: 8.0, SHORT: -4.0})
    try:
        result = worker.run(chess.Board(TWO_MATES), stop_event=threading.Event(),
                            deadline=Deadline(30_000), max_nodes=6000, mate_moves=2,
                            info_cb=info_cb)
        assert calls[0] == 1
        assert (result.bestmove_uci, result.score_mate, worker.last_stop_reason) == (
            SHORT, 2, "mate")
        # The carried move's lead is released: the final line is the answer's,
        # and no stale lead is left to rank a later line (here the final line
        # comes from Qg3's group root, which does not hold Re5+, so only the
        # lead field itself shows the stale ranking).
        assert (lines[-1]["pv"][0], lines[-1]["score_mate"]) == (SHORT, 2), lines[-1]
        assert worker._info_lead_move in (None, SHORT), worker._info_lead_move
        # The fresh hunt took the lead over from the carried move in-search
        # (the watchdog's seed), not only at the end.
        assert leads[0] == LONG
        assert SHORT in leads, leads
    finally:
        worker.close()


def test_a_carried_lead_is_released_when_the_fresh_root_proves_a_shorter_mate(
    monkeypatch,
) -> None:
    """Codex P2: when the fresh tree's own root proves a shorter mate (no
    hunt in between to take the lead over), the carried move must not keep
    ranking the final info line: it would print Re5+ while bestmove plays
    Qg3. The tree is lost at the first hunt chunk and, from then on, the
    root prior favours Qg3, so the fresh search proves its mate in 2
    directly at the root."""
    board = chess.Board(TWO_MATES)
    seeker = _CheckSeeker(board, {LONG: 8.0, SHORT: -4.0})
    short = int(move_to_index(chess.Move.from_uci(SHORT), board))
    long_ = int(move_to_index(chess.Move.from_uci(LONG), board))

    def lose_tree_and_flip_prior(worker, b, *, before: bool) -> None:
        if before:
            worker._reset_tree_keep_root_eval(b)
            for pol in (seeker._root_pol, worker._root_pol_logits[0]):
                pol[short], pol[long_] = 8.0, -4.0

    calls = _first_hunt_chunk_then(monkeypatch, lose_tree_and_flip_prior)
    lines, info_cb = _info_collector()
    worker = SearchWorker(seeker, device="cpu", chunk_sims=64, n_walkers=1,
                          walker_gather=8, gumbel_cfg=_gumbel())
    try:
        result = worker.run(board, stop_event=threading.Event(), deadline=Deadline(30_000),
                            max_nodes=6000, mate_moves=2, info_cb=info_cb)
        assert calls[0] == 1
        assert (result.bestmove_uci, result.score_mate, worker.last_stop_reason) == (
            SHORT, 2, "mate")
        assert (lines[-1]["pv"][0], lines[-1]["score_mate"]) == (SHORT, 2), lines[-1]
    finally:
        worker.close()


@pytest.mark.parametrize("fen", [
    "7k/p4Q2/6K1/8/8/8/8/8 b - - 0 1",  # proven LOST: mated next move
    "8/q7/1P6/8/8/3Q4/8/K1k5 w - - 0 1",  # lost but for a stalemating DRAW (bxa7)
])
def test_a_lost_or_drawn_root_carries_no_mate_across_a_tree_loss(monkeypatch, fen: str) -> None:
    """Only a won root hunts, so only a won root has a proof to carry: a
    proven loss (or a lost root with a drawing escape) whose tree is lost
    beside a pool in a `searchmoves` chunk answers a legal move and never a
    mate for the mover."""
    board = chess.Board(fen)
    primary = _LosablePrimary(board, {})
    pool = _OneDevicePool(_CheckSeeker())

    def lose_primary(worker, _board, *, before: bool) -> None:
        if before:
            worker._pucv_pool = pool
            primary.lost = True

    calls = _first_hunt_chunk_then(monkeypatch, lose_primary)
    worker = SearchWorker(primary, device="cpu", chunk_sims=64, n_walkers=1,
                          walker_gather=8, gumbel_cfg=_gumbel())
    try:
        result = worker.run(board, stop_event=threading.Event(), deadline=Deadline(30_000),
                            max_nodes=2000, mate_moves=2,
                            root_moves=tuple(m.uci() for m in board.legal_moves))
        assert calls[0] == 1
        assert chess.Move.from_uci(result.bestmove_uci) in board.legal_moves
        assert result.score_mate is None or result.score_mate <= 0, result
    finally:
        worker.close()


def test_a_group_proof_no_shorter_than_the_carry_does_not_take_the_answer() -> None:
    """Codex P2: a fresh hunt whose group proves a mate no shorter than the
    carried one must not move the worker onto that group's root. The group's
    support need not hold the carried move, so its info lines (the watchdog's
    seed) would lead with the group's mate instead of the shorter carried
    one. Driven by hand: the solved root holds Re5+ (mate in 3), the carry is
    Qg3's mate in 2, and Qg3's own group then proves that same mate in 2."""
    from chess_anti_engine.uci.search import _ProvenMate

    board = chess.Board(TWO_MATES)
    worker = _mate_worker(1, {LONG: 8.0, SHORT: -4.0})
    try:
        worker.run(board, stop_event=threading.Event(), deadline=Deadline(30_000),
                   max_nodes=64, mate_moves=2)  # one chunk: Re5+ proves the root
        home = worker._root_id
        assert home is not None
        assert worker._root_solved_status() == 1
        carried = _ProvenMate(SHORT, 2, ("f4g3", "h5h6", "e4h4"))
        hunt = worker._start_mate_hunt(board, None, 2, carried)
        short = _uci_to_index(board, SHORT)
        group = next(g for g in hunt.groups if short in g)
        hunt.current = group
        for _ in range(40):  # search Qg3's group until its root proves the mate
            worker._root_id = hunt.roots.get(group, hunt.home_root)
            worker._run_gumbel_chunk(64, board, None, set(group))
            tree = worker._tree
            assert tree is not None
            hunt.roots[group] = int(worker._root_id)
            if int(tree.get_solved_status(int(worker._root_id))) == 1:
                break
        worker._park_mate_hunt(board, hunt)
        assert hunt.best_root == home
        assert worker._root_id == home
        assert worker._info_lead_move == SHORT
    finally:
        worker.close()


def test_a_proven_mate_record_keeps_only_a_line_that_delivers_it(monkeypatch) -> None:
    """The record of a proof is what outlives the tree, so it must be the
    proof: on a real solved root it holds Re5+'s mate in 3 and a line that
    plays out to mate; asked for another distance, or handed a walked line
    that stops short of the mate, it records nothing."""
    from chess_anti_engine.uci import search as search_module

    board = chess.Board(TWO_MATES)
    worker = _mate_worker(1, {LONG: 8.0, SHORT: -4.0})
    try:
        worker.run(board, stop_event=threading.Event(), deadline=Deadline(30_000),
                   max_nodes=64, mate_moves=2)  # one chunk: Re5+ proves the root
        tree, root = worker._tree, worker._root_id
        assert tree is not None
        assert root is not None
        action = _uci_to_index(board, LONG)
        record = search_module._proven_mate_record(tree, root, board, action, 3)
        assert record is not None
        assert (record.uci, record.mate) == (LONG, 3)
        assert _delivers(board, record.pv, 3), record.pv
        assert search_module._proven_mate_record(tree, root, board, action, 4) is None
        walked = search_module._mate_line_pv
        monkeypatch.setattr(search_module, "_mate_line_pv",
                            lambda *a, **k: (walked(*a, **k) or [])[:-1])
        assert search_module._proven_mate_record(tree, root, board, action, 3) is None
    finally:
        worker.close()


def test_the_carry_keeps_the_shorter_of_two_proofs() -> None:
    """Two lost hunts in one go: whichever order the proofs arrive in, the
    shorter mate is the one carried."""
    from chess_anti_engine.uci.search import _ProvenMate, _shorter_proof

    mate2 = _ProvenMate(SHORT, 2, ("f4g3", "h5h6", "e4h4"))
    mate3 = _ProvenMate(LONG, 3, ("e4e5", "h5g6", "e5g5", "g6h6", "f4h4"))
    assert _shorter_proof(mate3, mate2) == mate2
    assert _shorter_proof(mate2, mate3) == mate2
    assert _shorter_proof(None, mate3) == mate3
    assert _shorter_proof(mate3, None) == mate3


def test_a_carried_record_that_does_not_replay_here_is_never_played(monkeypatch) -> None:
    """The carried line is re-checked against the board when it is answered,
    not only when recorded: a record that does not replay here (forced in:
    another root's mate in 3) is dropped, and the go answers its own search,
    a legal move with no mate claimed for it. (A guard against an illegal or
    non-mating line, not a proof: see the next go's test with a rook added.)"""
    from chess_anti_engine.uci import search as search_module

    elsewhere = search_module._ProvenMate(
        "c4c3", 3, ("c4c3", "a3a2", "g7g2", "a2b1", "c3b2"))  # ONLY_MATE_IN_3's
    monkeypatch.setattr(search_module, "_proven_mate_record", lambda *_a, **_k: elsewhere)
    stop_event = threading.Event()

    def replace_then_stop(worker, board, *, before: bool) -> None:
        if before:
            worker._reset_tree_keep_root_eval(board)
        else:
            stop_event.set()

    calls = _first_hunt_chunk_then(monkeypatch, replace_then_stop)
    board = chess.Board(TWO_MATES)
    worker = _mate_worker(2, {LONG: 8.0, SHORT: -4.0})
    try:
        result = worker.run(board, stop_event=stop_event, deadline=Deadline(30_000),
                            max_nodes=None, mate_moves=2)
        assert calls[0] == 1
        assert result.bestmove_uci != "c4c3"
        assert chess.Move.from_uci(result.bestmove_uci) in board.legal_moves
        assert result.score_mate is None, result
    finally:
        worker.close()


def test_a_carried_mate_never_reaches_the_next_go(monkeypatch) -> None:
    """A go whose tree was lost answers its carried mate; the next go, on
    another position, answers its own search: legal there, no mate."""
    stop_event = threading.Event()

    def replace_then_stop(worker, board, *, before: bool) -> None:
        if before:
            worker._reset_tree_keep_root_eval(board)
        else:
            stop_event.set()

    _first_hunt_chunk_then(monkeypatch, replace_then_stop)
    worker = _mate_worker(2, {LONG: 8.0, SHORT: -4.0})
    try:
        first = worker.run(chess.Board(TWO_MATES), stop_event=stop_event,
                           deadline=Deadline(30_000), max_nodes=None, mate_moves=2)
        assert (first.bestmove_uci, first.score_mate) == (LONG, 3)  # carried
        nxt = chess.Board()
        second = worker.run(nxt, stop_event=threading.Event(), deadline=Deadline(30_000),
                            max_nodes=256)
        assert chess.Move.from_uci(second.bestmove_uci) in nxt.legal_moves
        assert second.score_mate is None, second
    finally:
        worker.close()


def test_a_carried_mate_is_not_answered_on_a_position_where_it_only_replays(monkeypatch) -> None:
    """Replaying one line to mate is not a proof: on another position the
    defender can have other replies. Go 1 proves Re5+ (mate in 3) on
    TWO_MATES and loses its tree, so it answers the carried mate. Go 2 is the
    same position plus a black rook on a5: the old line still replays to
    mate there, but Re5+ hangs the rook (Rxe5). Only the carry living for one
    go keeps it out, so go 2 must not answer Re5+ as a mate in 3."""
    from chess_anti_engine.uci.search import _delivers_mate

    stop_event = threading.Event()

    def replace_then_stop(worker, board, *, before: bool) -> None:
        if before:
            worker._reset_tree_keep_root_eval(board)
        else:
            stop_event.set()

    _first_hunt_chunk_then(monkeypatch, replace_then_stop)
    worker = _mate_worker(2, {LONG: 8.0, SHORT: -4.0})
    try:
        first = worker.run(chess.Board(TWO_MATES), stop_event=stop_event,
                           deadline=Deadline(30_000), max_nodes=None, mate_moves=2)
        assert (first.bestmove_uci, first.score_mate) == (LONG, 3)  # carried
        with_rook = chess.Board("8/8/8/r6k/4RQ2/2K5/8/8 w - - 0 1")
        # Non-vacuous: the carried line passes the answer-time replay here ...
        assert _delivers_mate(with_rook, first.pv, 3)
        after = with_rook.copy()
        after.push_uci(LONG)
        # ... yet it is no forced mate: the rook takes.
        assert chess.Move.from_uci("a5e5") in after.legal_moves
        second = worker.run(with_rook, stop_event=threading.Event(), deadline=Deadline(30_000),
                            max_nodes=64)
        assert chess.Move.from_uci(second.bestmove_uci) in with_rook.legal_moves
        assert (second.bestmove_uci, second.score_mate) != (LONG, 3), second
    finally:
        worker.close()


def test_a_proven_mate_survives_two_tree_losses_in_one_go(monkeypatch) -> None:
    """The tree is lost under the first hunt (which holds Re5+'s mate in 3),
    the fresh search proves the root again and hunts again, and that second
    hunt loses its tree too while holding no record of its own. The first
    loss's mate is still the answer: a second loss adds to the carry, it
    does not replace it."""
    from chess_anti_engine.uci import search as search_module

    hunts = [0]
    start = SearchWorker._start_mate_hunt

    def counted(self, *args, **kwargs):
        hunts[0] += 1
        return start(self, *args, **kwargs)

    record = search_module._proven_mate_record
    monkeypatch.setattr(search_module, "_proven_mate_record",
                        lambda *a, **k: record(*a, **k) if hunts[0] < 2 else None)
    monkeypatch.setattr(SearchWorker, "_start_mate_hunt", counted)
    stop_event = threading.Event()
    lost_in = set()
    original = SearchWorker._run_one_chunk

    def chunk(self, n, board, stop, tb_probe, allowed, **kwargs):
        lose = allowed is not None and hunts[0] not in lost_in
        if lose:
            lost_in.add(hunts[0])
            self._reset_tree_keep_root_eval(board)
        result = original(self, n, board, stop, tb_probe, allowed, **kwargs)
        if lose and hunts[0] == 2:
            stop_event.set()
        return result

    monkeypatch.setattr(SearchWorker, "_run_one_chunk", chunk)
    # Walkers 2: the walker chunk after the stop simulates nothing, so the
    # answer cannot come from a third proof of the fresh tree.
    worker = _mate_worker(2, {LONG: 8.0, SHORT: -4.0})
    try:
        result = worker.run(chess.Board(TWO_MATES), stop_event=stop_event,
                            deadline=Deadline(30_000), max_nodes=None, mate_moves=2)
        assert lost_in == {1, 2}, (lost_in, hunts)
        assert (result.bestmove_uci, result.score_mate) == (LONG, 3), result
        assert _delivers(chess.Board(TWO_MATES), result.pv, 3), result.pv
    finally:
        worker.close()


def test_a_carried_mate_line_must_replay_on_the_root() -> None:
    """A carried line is kept only if it is legal on this root and mates in
    exactly 2N-1 plies: a line from another position, a non-mating line or a
    wrong distance is dropped, never played."""
    from chess_anti_engine.uci.search import _delivers_mate

    board = chess.Board(TWO_MATES)
    assert _delivers_mate(board, ("f4g3", "h5h6", "e4h4"), 2)
    assert not _delivers_mate(board, ("f4g3", "h5h6", "e4h4"), 3)  # wrong distance
    assert not _delivers_mate(board, ("f4g3", "h5h6", "e4e5"), 2)  # legal, no mate
    assert not _delivers_mate(board, ("c4c3", "a3a2", "g7g2", "a2b1", "c3b2"), 3)  # other root


def test_a_hunt_chunk_that_raises_leaves_the_answers_root(monkeypatch) -> None:
    """A hunt chunk that raises (anything but the witness exception) must not
    leave the worker on the group's root: a re-`go` on the position reuses
    the worker's root. The first group holds no mate in 2 (Qg3, the only
    one, has the lowest prior), so the answer's root is the solved one."""
    roots: list[int | None] = []

    def raise_after(worker, _board, *, before: bool) -> None:
        roots.append(worker._root_id)
        if not before:
            raise RuntimeError("injected hunt chunk failure")

    calls = _first_hunt_chunk_then(monkeypatch, raise_after)
    worker = _mate_worker(1, {LONG: 8.0, SHORT: -4.0})
    try:
        with pytest.raises(RuntimeError, match="injected hunt chunk failure"):
            worker.run(chess.Board(TWO_MATES), stop_event=threading.Event(),
                       deadline=Deadline(30_000), max_nodes=6000, mate_moves=2)
        assert calls[0] == 1
        home, group = roots
        assert group is not None
        assert group != home  # the chunk ran on the group's own root
        assert worker._root_id == home
    finally:
        worker.close()


@pytest.mark.parametrize("walkers", [1, 2])
def test_a_watchdog_answer_mid_hunt_is_the_roots_proven_mate(
    out: _Out, monkeypatch, walkers: int,
) -> None:
    """The deadline watchdog answers an overrunning timed go with the last
    info line's move. During a hunt that line must describe the real root
    (led by its proven mate), never a group root, whose best move can be any
    prior-ordered subset's -- a cp-scored non-mate here. The overrun is
    forced: once an info line has gone out after the hunt started, the next
    hunt chunk sleeps past the movetime."""
    budget_s = 4.0
    slept = [False]
    original = SearchWorker._run_one_chunk

    def overrun(self, chunk, board, stop, tb_probe, allowed, **kwargs):
        result = original(self, chunk, board, stop, tb_probe, allowed, **kwargs)
        lines = list(out.lines)
        hunt = [i for i, ln in enumerate(lines) if "unproven root moves" in ln]
        if (allowed is not None and hunt and not slept[0]
                and any(" pv " in ln for ln in lines[hunt[0] + 1:])):
            slept[0] = True
            time.sleep(budget_s + 1.0)
        return result

    monkeypatch.setattr(SearchWorker, "_run_one_chunk", overrun)
    worker = _mate_worker(walkers)
    engine = Engine(worker)
    try:
        seg, best = _go(engine, out, ONLY_MATE_IN_3, f"go mate 2 movetime {int(budget_s * 1000)}")
        assert slept[0], "the hunt never printed an info line to overrun after"
        assert any("deadline watchdog answers" in ln and "source=last_pv" in ln
                   for ln in seg), seg[-4:]
        last = [_parse_info(ln) for ln in seg if " pv " in ln][-1]
        assert last["pv"][0] == best, (last, best)
        assert last["score"][0] == "mate", last
        assert _assert_mate_lines_deliver(seg, best, ONLY_MATE_IN_3, None) == 3
    finally:
        # The overrunning chunk is still asleep after the watchdog answered;
        # `close` waits only 3 s for it, so wait out the sleep first.
        thread = engine._search_thread
        if thread is not None:
            thread.join(budget_s + 5.0)
        engine.close()


# -- #1587 x #1299: a ponder phase's mate lines, for the GUI's board -----------

# Ponder roots: Black to move, every reply mated in 2; the predicted reply leads
# to a position with no mate in 1. A root with ONE legal reply will not do: the
# classic path returns a forced root's move without simulating it, so the reply
# has no subtree.
#
# The second root is the regression case for ranking the predicted reply's line
# first: the prior favours the OTHER reply (g4h3), so it leads the visits and,
# before that fix, no line for the GUI's board was printed at all (the `mates`
# assert below failed).
PONDER_MATES = (
    ("K7/6k1/4R3/8/5Q2/8/8/8 b - - 0 1", "g7h8", {"g7h8": 8.0}),  # -> MATE_ROOTS[0]
    ("8/8/8/8/4RQk1/2K5/8/8 b - - 0 1", "g4h5",  # -> TWO_MATES
     {"g4h3": 8.0, "g4h5": 2.0}),
)


@pytest.mark.parametrize(("fen", "reply", "logits"), PONDER_MATES)
def test_a_ponder_mate_line_is_for_the_guis_board_and_delivers_the_mate(
    out: _Out, fen: str, reply: str, logits: dict[str, float],
) -> None:
    """The ponder search proves Black is mated (`score mate -N`, pv led by the
    reply). #1587 re-expresses its lines for the GUI's board (reply stripped,
    `mate N` for us); #1299 makes a mate line's pv the line that delivers the
    mate. Together: every `score mate` line the GUI sees is ours (N > 0), legal
    on the GUI's board, and mates in exactly 2N-1 plies."""
    root = chess.Board(fen)
    worker = SearchWorker(_CheckSeeker(root, logits), device="cpu", chunk_sims=64,
                          n_walkers=1, gumbel_cfg=_gumbel())
    engine = Engine(worker, options=EngineOptions(ponder=True))
    gui = chess.Board(fen)
    gui.push_uci(reply)
    try:
        start = len(out.lines)
        engine.dispatch(parse_command(f"position fen {fen} moves {reply}"))
        engine.dispatch(parse_command("go ponder wtime 10000 btime 10000"))
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline and not any(
            " score mate " in ln for ln in out.lines[start:]
        ):
            time.sleep(0.05)
        engine.dispatch(parse_command("stop"))
        assert out.wait_bestmoves(1, timeout=60.0), out.text()
        infos = [_parse_info(ln) for ln in out.lines[start:]
                 if ln.startswith("info ") and " pv " in ln]
        mates = [info for info in infos if info.get("score", ("cp", 0))[0] == "mate"]
        assert mates, infos  # non-vacuous: the ponder phase proved and printed a mate
        for info in mates:
            n = info["score"][1]
            assert n > 0, f"the opponent's side of the line reached the GUI: {info}"
            b = gui.copy()
            for tok in info["pv"]:
                move = chess.Move.from_uci(tok)
                assert move in b.legal_moves, (gui.fen(), info)
                b.push(move)
            assert b.is_checkmate(), f"score mate {n} pv {info['pv']} does not mate"
            assert len(info["pv"]) == 2 * n - 1, info
            assert n in (2, 3), info  # the GUI's board has no mate in 1
    finally:
        engine.close()
