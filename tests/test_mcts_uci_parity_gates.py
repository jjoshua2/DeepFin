from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.mcts.gumbel import GumbelConfig
from tests._python_gumbel_reference import run_gumbel_root_many
from chess_anti_engine.moves import POLICY_ENCODING_LC0_1858, POLICY_SIZE, move_to_index
from chess_anti_engine.position import Position, from_fen, startpos
from chess_anti_engine.uci import search as uci_search
from chess_anti_engine.uci.search import SearchWorker, _as_position
from tests.position_as_board import board_of
from chess_anti_engine.uci.time_manager import Deadline

try:
    from chess_anti_engine.mcts.gumbel_c import run_gumbel_root_many_c
except ImportError:  # pragma: no cover - extension absent
    run_gumbel_root_many_c = None


class _ZeroEvaluator:
    def __init__(self) -> None:
        self.calls = 0

    def evaluate_encoded(
        self, x: np.ndarray, relations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del relations  # interface conformance for BatchEvaluator
        self.calls += 1
        batch = int(x.shape[0])
        return (
            np.zeros((batch, POLICY_SIZE), dtype=np.float32),
            np.zeros((batch, 3), dtype=np.float32),
        )


@dataclass
class _FakeTbRoot:
    """Stands in for ``uci.tb_root.RootTablebase`` (the C root shortcut)."""

    rule50 = True
    # `RootTablebase.tables.largest`: the search asks the tables only about a
    # root within it (#1831 slice 7; the real `move_dtz` answers None above
    # it). This fake answers any root, so it covers every man count.
    tables = SimpleNamespace(largest=32)

    def __init__(self, root_move) -> None:
        self.root_move = root_move

    @staticmethod
    def could_answer(root: Position) -> bool:
        """`RootTablebase.could_answer`: the bounded shortcut asks it first (#1789)."""
        return not board_of(root).is_game_over()


class _FakeTbProbe:
    _path: str = "fake-tb"
    cursed_as_draw: bool = True
    hits: int = 0
    probes: int = 0
    max_pieces: int = 32

    def reset_counts(self) -> None:
        self.hits = 0
        self.probes = 0

    def apply(
        self,
        _leaf_cboards: list[Any],
        _wdl: np.ndarray,
        _indices: np.ndarray | None = None,
        solved_out: np.ndarray | None = None,
    ) -> int:
        if solved_out is not None:
            solved_out[:] = 0
        return 0


def _edge_case_boards() -> list[chess.Board]:
    single_legal = chess.Board("7k/6Q1/4K3/8/8/8/8/8 b - - 0 1")
    assert len(list(single_legal.legal_moves)) == 1

    checkmate = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
    assert checkmate.is_checkmate()

    bare_kings = chess.Board("8/8/8/8/8/8/4k3/4K3 w - - 0 1")
    assert bare_kings.is_game_over()
    assert bare_kings.result(claim_draw=True) == "1/2-1/2"

    return [
        chess.Board(),
        chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
        chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"),
        single_legal,
        checkmate,
        bare_kings,
    ]


def _root_logits(n: int) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.zeros((n, POLICY_SIZE), dtype=np.float32),
        np.zeros((n, 3), dtype=np.float32),
    )


def _expected_root_mask(board: chess.Board) -> np.ndarray:
    mask = np.zeros((POLICY_SIZE,), dtype=np.bool_)
    if board.is_game_over():
        return mask
    for move in board.legal_moves:
        mask[int(move_to_index(move, board))] = True
    return mask


def _expected_root_value(board: chess.Board) -> float:
    if board.is_checkmate():
        return -1.0
    if board.is_game_over(claim_draw=True):
        return 0.0
    return 0.0


def _assert_uci_line_is_legal(board: chess.Board, line: tuple[str, ...]) -> None:
    replay = board.copy(stack=False)
    for uci in line:
        move = chess.Move.from_uci(uci)
        assert move in replay.legal_moves
        replay.push(move)


def test_gumbel_cross_impl_root_outputs_match_edge_case_oracles() -> None:
    boards = _edge_case_boards()
    pre_pol, pre_wdl = _root_logits(len(boards))
    cfg = GumbelConfig(simulations=1, topk=8, temperature=0.0, add_noise=False)

    py_probs, py_actions, py_values, py_masks = run_gumbel_root_many(
        None,
        boards,
        device="cpu",
        rng=np.random.default_rng(11),
        cfg=cfg,
        evaluator=_ZeroEvaluator(),
        pre_pol_logits=pre_pol,
        pre_wdl_logits=pre_wdl,
    )
    run_c = run_gumbel_root_many_c
    assert run_c is not None
    c_probs, c_actions, c_values, c_masks = run_c(
        None,
        boards,
        device="cpu",
        rng=np.random.default_rng(11),
        cfg=cfg,
        evaluator=_ZeroEvaluator(),
        pre_pol_logits=pre_pol,
        pre_wdl_logits=pre_wdl,
    )[:4]

    assert py_actions == c_actions
    np.testing.assert_allclose(py_values, c_values, atol=0.0)
    for board, py_prob, c_prob, py_value, c_value, py_mask, c_mask in zip(
        boards, py_probs, c_probs, py_values, c_values, py_masks, c_masks, strict=True,
    ):
        expected_mask = _expected_root_mask(board)
        expected_value = _expected_root_value(board)
        assert py_value == expected_value
        assert c_value == expected_value
        assert np.array_equal(py_mask, expected_mask)
        assert np.array_equal(c_mask, expected_mask)
        assert np.array_equal(py_mask, c_mask)
  # The PUCT sibling above compares the distributions themselves; this test
  # asserted masks only, so it could not fail on a policy divergence at all.
        np.testing.assert_allclose(py_prob, c_prob, atol=0.0)
        assert np.count_nonzero(py_prob[~py_mask]) == 0
        assert np.count_nonzero(c_prob[~c_mask]) == 0


class _HashEvaluator:
    """Deterministic, position-dependent, non-degenerate.

    `_ZeroEvaluator` returns the same value for every position, which makes the
    tree degenerate: every leaf is worth the same, so a search that revisits a
    leaf reaches the same answer as one that does not. Parity measured against
    it is therefore blind to anything the search does with *differences*
    between positions -- which is all of the interesting behaviour.
    """

    def evaluate_encoded(
        self, x: np.ndarray, relations: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del relations  # interface conformance for BatchEvaluator
        batch = int(x.shape[0])
        flat = np.asarray(x, dtype=np.float32).reshape(batch, -1)
        pol = np.empty((batch, POLICY_SIZE), dtype=np.float32)
        wdl = np.empty((batch, 3), dtype=np.float32)
        for i in range(batch):
            digest = hashlib.sha256(flat[i].tobytes()).digest()[:8]
            rng = np.random.default_rng(int.from_bytes(digest, "little"))
            pol[i] = rng.standard_normal(POLICY_SIZE, dtype=np.float32)
            wdl[i] = rng.standard_normal(3, dtype=np.float32)
        return pol, wdl


@pytest.mark.skipif(run_gumbel_root_many_c is None, reason="gumbel_c extension not available")
@pytest.mark.parametrize("simulations", [1, 16, 64])
def test_gumbel_cross_impl_matches_under_a_real_evaluator(simulations: int) -> None:
    """C and Python must agree on the policy, not just on the legal mask.

    Two things make this a gate rather than a restatement of the test above:

    * a **non-degenerate** evaluator, so the search has real value differences
      to act on; and
    * `target_batch=1`, which flushes leaves once per sequential-halving rep --
      the semantics the Python reference implements.

    At the production `target_batch` (0 -> `GSS_GPU_BATCH`) the C path
    accumulates leaves across *several* reps before flushing, and because
    `vloss_weight` is 0 a later rep re-walks an unchanged tree and lands on the
    same leaf. That is a genuine algorithmic difference, not a formula bug, so
    it is deliberately NOT asserted here -- see the C17 entry in
    `docs/rl_loop_audit.md`. Measured with this evaluator, production batching
    diverges enough to pick a *different move* (L1 up to 1.90 at 256 sims).

    Capped at 64 simulations because a residual divergence appears from 96 up.
    That residual is not papered over with a tolerance — it is pinned by
    `test_gumbel_cross_impl_residual_above_64_sims` below and recorded as C27
    in `docs/rl_loop_audit.md`.
    """
    boards = _edge_case_boards()
    pre_pol, pre_wdl = _root_logits(len(boards))
    cfg = GumbelConfig(
        simulations=simulations, topk=8, temperature=0.0, add_noise=False,
    )

    py_probs, py_actions, py_values, py_masks = run_gumbel_root_many(
        None,
        boards,
        device="cpu",
        rng=np.random.default_rng(11),
        cfg=cfg,
        evaluator=_HashEvaluator(),
        pre_pol_logits=pre_pol,
        pre_wdl_logits=pre_wdl,
    )
    run_c = run_gumbel_root_many_c
    assert run_c is not None
    c_probs, c_actions, c_values, c_masks = run_c(
        None,
        boards,
        device="cpu",
        rng=np.random.default_rng(11),
        cfg=cfg,
        evaluator=_HashEvaluator(),
        pre_pol_logits=pre_pol,
        pre_wdl_logits=pre_wdl,
        target_batch=1,
    )[:4]

    assert py_actions == c_actions
    np.testing.assert_allclose(py_values, c_values, atol=0.0)
    for py_prob, c_prob, py_mask, c_mask in zip(
        py_probs, c_probs, py_masks, c_masks, strict=True,
    ):
        assert np.array_equal(py_mask, c_mask)
        np.testing.assert_allclose(py_prob, c_prob, atol=0.0)


@pytest.mark.skipif(run_gumbel_root_many_c is None, reason="gumbel_c extension not available")
@pytest.mark.xfail(
    strict=True,
    reason="C27: C and Python break EXACT TIES in a different order, and this "
           "fixture is all ties -- `_root_logits` is zeros (uniform root prior) "
           "and add_noise=False (no Gumbel tie-break), so root ranking is decided "
           "entirely by iteration order. Give the root any non-degenerate prior "
           "and the residual is exactly 0 at every budget: see "
           "test_gumbel_cross_impl_matches_with_a_non_degenerate_root_prior. "
           "Kept as a strict xfail because the tie-break order genuinely differs "
           "and this pins it -- see docs/rl_loop_audit.md C27.",
)
@pytest.mark.parametrize("simulations", [96, 128, 256])
def test_gumbel_cross_impl_residual_above_64_sims(simulations: int) -> None:
    """Pin the residual C-vs-Python divergence that survives matched batching.

    Same setup as the gate above, only with a larger budget. Production runs
    256 simulations, so this is the regime the training targets are actually
    built in.

    Measured on these six boards (1 of 6 diverges at every budget):

        sims=64   L1 0        rel 0
        sims=96   L1 0.00384  rel 0.0064
        sims=128  L1 0.0575   rel 0.097
        sims=192  L1 0.0974   rel 0.130
        sims=256  L1 0.0317   rel 0.135

    The selected MOVE agrees at every budget, so this is a distribution-shape
    difference rather than a different decision — which is why it is recorded
    and pinned rather than treated as a release blocker. It is NOT explained by
    C16/C17: those are artifacts of cross-rep leaf accumulation, and this
    persists with `target_batch=1`.
    """
    boards = _edge_case_boards()
    pre_pol, pre_wdl = _root_logits(len(boards))
    cfg = GumbelConfig(
        simulations=simulations, topk=8, temperature=0.0, add_noise=False,
    )
    run_c = run_gumbel_root_many_c
    assert run_c is not None

    py_probs, _, _, _ = run_gumbel_root_many(
        None, boards, device="cpu", rng=np.random.default_rng(11), cfg=cfg,
        evaluator=_HashEvaluator(), pre_pol_logits=pre_pol, pre_wdl_logits=pre_wdl,
    )
    c_probs, _, _, _ = run_c(
        None, boards, device="cpu", rng=np.random.default_rng(11), cfg=cfg,
        evaluator=_HashEvaluator(), pre_pol_logits=pre_pol, pre_wdl_logits=pre_wdl,
        target_batch=1,
    )[:4]

    for py_prob, c_prob in zip(py_probs, c_probs, strict=True):
        np.testing.assert_allclose(py_prob, c_prob, atol=0.0)


@pytest.mark.skipif(run_gumbel_root_many_c is None, reason="gumbel_c extension not available")
@pytest.mark.parametrize("simulations", [96, 128, 256])
def test_gumbel_cross_impl_matches_with_a_non_degenerate_root_prior(
    simulations: int,
) -> None:
    """The same budgets C27 pins, with the ties removed: parity is EXACT.

    The xfail above runs on a uniform root prior (`_root_logits` is all zeros)
    with `add_noise=False`, so every root candidate scores identically and the
    ranking is pure iteration order. That is the entire residual: give the root
    a real prior and C and Python agree bit-for-bit at 96, 128 and 256 sims --
    the production budget included.

    This matters for how C27 is read. Production roots come from a network, so
    exact ties are measure-zero there, and the residual pinned above is a
    property of the FIXTURE, not of the search. Localised 2026-07-27 by
    disabling each C-only feature in turn (transposition table, forced-move
    chain collapse, solved-state propagation, 2-fold/3-fold/50-move draw
    claims): every one left the divergence bit-identical, and only removing the
    ties removed it.
    """
    boards = _edge_case_boards()
    rng = np.random.default_rng(7)
    pre_pol = rng.standard_normal((len(boards), POLICY_SIZE)).astype(np.float32)
    pre_wdl = rng.standard_normal((len(boards), 3)).astype(np.float32)
    cfg = GumbelConfig(
        simulations=simulations, topk=8, temperature=0.0, add_noise=False,
    )
    run_c = run_gumbel_root_many_c
    assert run_c is not None

    py_probs, py_actions, _, _ = run_gumbel_root_many(
        None, boards, device="cpu", rng=np.random.default_rng(11), cfg=cfg,
        evaluator=_HashEvaluator(), pre_pol_logits=pre_pol, pre_wdl_logits=pre_wdl,
    )
    c_probs, c_actions, _, _ = run_c(
        None, boards, device="cpu", rng=np.random.default_rng(11), cfg=cfg,
        evaluator=_HashEvaluator(), pre_pol_logits=pre_pol, pre_wdl_logits=pre_wdl,
        target_batch=1,
    )[:4]

    assert py_actions == c_actions
    for py_prob, c_prob in zip(py_probs, c_probs, strict=True):
        np.testing.assert_allclose(py_prob, c_prob, atol=0.0)


def test_uci_tb_solved_root_shortcuts_without_evaluating() -> None:
    # A legal KRK root (the earlier FEN had the kings touching: python-chess's
    # first move there took the king, which no `Position` can push).
    board = chess.Board("8/8/8/8/8/2k5/8/R3K3 w - - 0 1")
    best = next(iter(board.legal_moves))
    calls: list[str] = []

    def fake_root_move(probe_root: Position, *, allowed: object = None,
                       ) -> tuple[str, int] | None:
        del allowed
        probe_board = board_of(probe_root)  # the double keeps python-chess's first legal move
        calls.append(probe_board.fen())
        if probe_board.is_game_over():
            return None
        return next(iter(probe_board.legal_moves)).uci(), 2

    evaluator = _ZeroEvaluator()
    worker = SearchWorker(evaluator, device="cpu", chunk_sims=4)
    worker.set_tb_probe(_FakeTbProbe())
    worker.set_tb_root(_FakeTbRoot(fake_root_move))  # pyright: ignore[reportArgumentType]

    result = worker.run(
        board,
        stop_event=threading.Event(),
        deadline=Deadline(None),
        max_nodes=4,
    )

    assert evaluator.calls == 0
    assert calls
    assert result.bestmove_uci == best.uci()
    assert result.nodes == 1
    assert result.tbhits == 1
    assert result.score_cp == uci_search._TB_WIN_CP
    assert result.pv == (best.uci(),)


def test_uci_gumbel_chunk_forces_deterministic_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_temperatures: list[float] = []

    def fake_run_gumbel_root_many_c(**kwargs: Any):
        seen_temperatures.append(float(kwargs["cfg"].temperature))
        return ([], [0], [0.0], [], object(), [0])

    monkeypatch.setattr(uci_search, "run_gumbel_root_many_c", fake_run_gumbel_root_many_c)
    worker = SearchWorker(
        _ZeroEvaluator(),
        device="cpu",
        chunk_sims=4,
        gumbel_cfg=GumbelConfig(simulations=4, topk=4, temperature=1.0, add_noise=True),
    )

    value = worker._run_gumbel_chunk(4, startpos(), tb_probe=None)

    assert value == 0.0
    assert seen_temperatures == [0.0]
    assert worker._last_gumbel_action_idx == 0


def test_uci_gumbel_chunk_threads_terminal_shortcut_gate_to_c(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_flags: list[bool] = []

    def fake_run_gumbel_root_many_c(**kwargs: Any):
        seen_flags.append(bool(kwargs["allow_terminal_root_shortcuts"]))
        return ([], [0], [0.0], [], object(), [0])

    monkeypatch.setattr(uci_search, "run_gumbel_root_many_c", fake_run_gumbel_root_many_c)
    worker = SearchWorker(
        _ZeroEvaluator(),
        device="cpu",
        chunk_sims=4,
        gumbel_cfg=GumbelConfig(simulations=4, topk=4, temperature=1.0, add_noise=True),
    )

    worker._run_gumbel_chunk(
        4, startpos(), tb_probe=None, allow_terminal_shortcuts=False,
    )

    assert seen_flags == [False]


def test_uci_searchmoves_runs_the_filtered_gumbel_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    board = chess.Board()
    root = _as_position(board)
    allowed = {int(move_to_index(chess.Move.from_uci("e2e4"), board))}
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    worker = SearchWorker(
        _ZeroEvaluator(),
        device="cpu",
        chunk_sims=4,
        gumbel_cfg=GumbelConfig(simulations=4, topk=4, temperature=1.0, add_noise=True),
    )

    try:
        def fake_gumbel(*args: Any, **kwargs: Any) -> float:
            calls.append(("gumbel", args, kwargs))
            return 0.25

        monkeypatch.setattr(worker, "_run_gumbel_chunk", fake_gumbel)

        value, completed = worker._run_one_chunk(
            4,
            root,
            threading.Event(),
            None,
            allowed,
            True,
        )

        assert value == 0.25
        # The fake chunk touched no tree, so the real count (root visit growth)
        # is 0 — the requested chunk is no longer reported as completed.
        assert completed == 0
        # The exact call the UCI path makes into the classic Gumbel search. A
        # chunk outside an open-ended phase (a clocked `go`, `go nodes`) passes
        # no abandon handle: the chunk in flight is never cut short.
        assert calls == [
            (
                "gumbel",
                (4, root, None, allowed),
                {"allow_terminal_shortcuts": True, "witness_stop_fn": None,
                 "abandon_event": None},
            ),
        ]
        # Mirrored: a ponder / `go infinite` chunk (`abandon_on_stop`) hands the
        # very stop event it polls to the search as its abandon handle.
        calls.clear()
        stop = threading.Event()
        worker._run_one_chunk(4, root, stop, None, allowed, True, abandon_on_stop=True)
        assert calls == [
            (
                "gumbel",
                (4, root, None, allowed),
                {"allow_terminal_shortcuts": True, "witness_stop_fn": None,
                 "abandon_event": stop},
            ),
        ]
    finally:
        worker.close()


def _abandon_route_worker(monkeypatch: pytest.MonkeyPatch) -> tuple[SearchWorker, list[dict[str, Any]]]:
    """A worker whose classic Gumbel chunk is a spy recording its kwargs."""
    calls: list[dict[str, Any]] = []
    worker = SearchWorker(
        _ZeroEvaluator(), device="cpu", chunk_sims=4, gumbel_cfg=GumbelConfig(simulations=4, topk=4, temperature=0.0, add_noise=False),
    )

    def fake_gumbel(*_args: Any, **kwargs: Any) -> float:
        calls.append(kwargs)
        return 0.25

    monkeypatch.setattr(worker, "_run_gumbel_chunk", fake_gumbel)
    return worker, calls


@pytest.mark.parametrize("open_ended", [False, True])
def test_a_restricted_chunk_beside_a_pool_passes_the_same_abandon_handle(
    monkeypatch: pytest.MonkeyPatch, open_ended: bool,
) -> None:
    """`searchmoves` beside a live multi-GPU pool (`_run_restricted_chunk_beside_pool`):
    the primary's run and the rerun on the pool's devices after a primary
    failure both get `_chunk_abandon_event`'s handle -- None for a clocked /
    node-bounded chunk, the phase's stop event for an open-ended one."""
    board = chess.Board()
    allowed = {int(move_to_index(chess.Move.from_uci("e2e4"), board))}
    worker, calls = _abandon_route_worker(monkeypatch)
    stop = threading.Event()
    want = stop if open_ended else None
    try:
        monkeypatch.setattr(worker, "_rows_source", object)
        worker._run_one_chunk(4, _as_position(board), stop, None, allowed, True, abandon_on_stop=open_ended)
        assert [c.get("abandon_event", "missing") for c in calls] == [want]
        assert type(calls[0]["evaluator"]).__name__ == "GuardedPrimaryEvaluator"
        # The primary has failed: the same chunk on the pool's devices.
        calls.clear()
        worker._primary_failed = True
        monkeypatch.setattr(uci_search, "PoolRowsEvaluator", lambda _source: "pool-rows")
        worker._run_one_chunk(4, _as_position(board), stop, None, allowed, True, abandon_on_stop=open_ended)
        assert [c.get("abandon_event", "missing") for c in calls] == [want]
        assert calls[0]["evaluator"] == "pool-rows"
    finally:
        worker.close()


@pytest.mark.parametrize("open_ended", [False, True])
def test_the_rpg_device_failure_fallback_passes_the_same_abandon_handle(
    monkeypatch: pytest.MonkeyPatch, open_ended: bool,
) -> None:
    """A root-parallel Gumbel device fails: the pool is retired and the SAME go
    continues on the classic path, whose chunk gets `_chunk_abandon_event`'s
    handle like any other."""
    from chess_anti_engine.uci.root_parallel_gumbel import RPGDeviceFailure

    board = chess.Board()
    worker, calls = _abandon_route_worker(monkeypatch)
    stop = threading.Event()
    try:
        monkeypatch.setattr(worker, "_rpg_pool", object())

        def failing_rpg(*_args: Any, **_kwargs: Any) -> tuple[float, int]:
            raise RPGDeviceFailure("cuda:1", "raised", "test")

        def retire(_exc: Any, _board: Any) -> None:
            worker._rpg_pool = None

        monkeypatch.setattr(worker, "_run_rpg_chunk", failing_rpg)
        monkeypatch.setattr(worker, "_retire_rpg_after_failure", retire)
        monkeypatch.setattr(worker, "_pre_expand_root_for_pool", lambda *_a, **_k: None)
        worker._run_one_chunk(4, _as_position(board), stop, None, None, True, abandon_on_stop=open_ended)
        assert [c.get("abandon_event", "missing") for c in calls] == [stop if open_ended else None]
    finally:
        monkeypatch.setattr(worker, "_rpg_pool", None)
        worker.close()


def test_uci_build_engine_threads_policy_encoding_into_gumbel_config() -> None:
    from chess_anti_engine.uci.__main__ import _build_engine

    engine = _build_engine(
        evaluator=_ZeroEvaluator(),
        primary_device="cpu",
        chunk_sims=4,
        topk=4,
        vloss_weight=1,
        pucv_vloss_mode=0,
        max_batch=64,
        vl_gather=64,
        eval_cache_entries=0,
        use_multi_gpu_pucv=False,
        policy_encoding=POLICY_ENCODING_LC0_1858,
    )

    assert engine._worker._cfg.policy_encoding == POLICY_ENCODING_LC0_1858


def test_uci_searchmoves_reach_the_tb_shortcut_as_its_allowed_moves() -> None:
    """#1740: the root shortcut answers under `searchmoves` too, asked for the
    best of THOSE moves (it skipped them before, and the restricted search's
    first chunk could run past a short clock into the watchdog)."""
    board = chess.Board()
    allowed_move = chess.Move.from_uci("e2e4")
    assert allowed_move in board.legal_moves
    allowed_idx = int(move_to_index(allowed_move, board))
    asked: list[object] = []

    def fake_root_move(_root: Position, *, allowed: object = None,
                       ) -> tuple[str, int] | None:
        asked.append(allowed)
        return allowed_move.uci(), 2

    evaluator = _ZeroEvaluator()
    worker = SearchWorker(
        evaluator,
        device="cpu",
        chunk_sims=1,
        gumbel_cfg=GumbelConfig(simulations=1, topk=8, temperature=0.0, add_noise=False),
    )
    worker.set_tb_probe(_FakeTbProbe())
    worker.set_tb_root(_FakeTbRoot(fake_root_move))  # pyright: ignore[reportArgumentType]

    result = worker.run(
        board,
        stop_event=threading.Event(),
        deadline=Deadline(None),
        max_nodes=1,
        root_moves=(allowed_move.uci(),),
    )

    assert asked == [frozenset({allowed_move.uci()})]
    assert evaluator.calls == 0
    assert result.nodes == 1
    assert result.bestmove_uci == allowed_move.uci()
    assert result.pv[0] == allowed_move.uci()
    assert uci_search._allowed_root_indices(_as_position(board), (allowed_move.uci(),)) == {allowed_idx}


def test_uci_advance_root_reuses_tree_and_preserves_new_root_contract() -> None:
    board = chess.Board()
    evaluator = _ZeroEvaluator()
    worker = SearchWorker(
        evaluator,
        device="cpu",
        chunk_sims=16,
        gumbel_cfg=GumbelConfig(simulations=16, topk=8, temperature=0.0, add_noise=False),
    )

    first = worker.run(
        board,
        stop_event=threading.Event(),
        deadline=Deadline(None),
        max_nodes=16,
    )
    first_move = chess.Move.from_uci(first.bestmove_uci)
    assert first_move in board.legal_moves
    assert worker._tree is not None
    assert worker._root_id is not None
    tree = worker._tree
    old_root = int(worker._root_id)
    first_idx = int(move_to_index(first_move, board))
    child_root = tree.find_child(old_root, first_idx)
    assert child_root >= 0
    assert tree.is_expanded(child_root)

    assert worker.advance_root(from_fen(board.fen()), [first_move.uci()])
    board.push(first_move)
    assert worker._tree is tree
    assert worker._root_id == child_root
    assert worker._tree_fen == board.fen()

    second = worker.run(
        board,
        stop_event=threading.Event(),
        deadline=Deadline(None),
        max_nodes=16,
    )
    second_move = chess.Move.from_uci(second.bestmove_uci)
    assert second_move in board.legal_moves
    _assert_uci_line_is_legal(board, second.pv)
    assert worker._tree is tree
    assert worker._root_id == child_root

    actions, _visits = tree.get_children_visits(child_root)
    mask = np.zeros((POLICY_SIZE,), dtype=np.bool_)
    mask[actions] = True
    assert np.array_equal(mask, _expected_root_mask(board))


def test_uci_advance_root_refuses_reuse_when_kept_subtree_above_half_memory_cap() -> None:
    board = chess.Board()
    worker = SearchWorker(
        _ZeroEvaluator(),
        device="cpu",
        chunk_sims=16,
        gumbel_cfg=GumbelConfig(simulations=16, topk=8, temperature=0.0, add_noise=False),
    )

    first = worker.run(
        board,
        stop_event=threading.Event(),
        deadline=Deadline(None),
        max_nodes=16,
    )
    first_move = chess.Move.from_uci(first.bestmove_uci)
    assert worker._tree is not None
    assert worker._root_id is not None
    tree = worker._tree
    old_root = int(worker._root_id)

    # Any compacted tree keeps its fixed buffers (initial node slots + the
    # transposition table, ~1.2 MB), so a 2-byte cap (half = 1 byte) makes the
    # kept subtree's footprint exceed half the cap. advance_root schedules the
    # compaction; resolving it (as the next run() does, under the move clock)
    # refuses the reuse and drops the tree instead of compacting it.
    worker._max_tree_bytes = 2

    assert worker.advance_root(from_fen(board.fen()), [first_move.uci()])
    assert worker._compaction_pending
    assert worker._tree is tree
    assert worker._root_id != old_root
    assert worker._resolve_pending_compaction(Deadline(None), None) == "refused"
    assert worker._tree is None
    assert worker._root_id is None
