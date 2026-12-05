"""Root-parallel Gumbel pool tests (design_multi_gpu_search.md §4, CPU evaluators).

Covers:
  - halving schedule/budget arithmetic pinned against the classic C
    implementation's (`gss_begin_round` / `gss_score_and_halve` in
    mcts/_mcts_tree.c)
  - semantics under parallelism: g in {2, 4} produce IDENTICAL phase
    schedules, halving decisions, final move, and root child visits to the
    serial reference (the same orchestrator forced to g=1) with a
    deterministic pure-function evaluator stub
  - ownership invariant: no candidate arena is touched by two groups
    concurrently (test-only touch hook)
  - stop behavior: stop_event mid-phase returns promptly with a selection
    from completed work, and the pool stays usable
  - degenerate dispatch: single device / SearchParallel pucv never construct
    the module
  - SearchWorker / Engine integration smoke + teardown
"""
from __future__ import annotations

import threading
import time
import zlib
from typing import Any

import chess
import numpy as np
import pytest

from chess_anti_engine.inference import DirectGPUEvaluator
from chess_anti_engine.inference_dispatcher import ThreadSafeGPUDispatcher
from chess_anti_engine.mcts._mcts_tree import MCTSTree
from chess_anti_engine.mcts.headroom import MAX_NODES_PER_SIM
from chess_anti_engine.mcts.gumbel import GumbelConfig, _root_sigma_scale
from chess_anti_engine.model import ModelConfig, build_model
from chess_anti_engine.moves import move_to_index
from chess_anti_engine.uci.engine import Engine, EngineOptions
from chess_anti_engine.uci.root_parallel_gumbel import (
    RootParallelGumbelConfig,
    RootParallelGumbelPool,
    halving_keep_count,
    halving_schedule,
    halving_visits_per_action,
)
from chess_anti_engine.uci.search import SearchWorker
from chess_anti_engine.uci.time_manager import Deadline


def _make_evaluator(max_batch: int = 64) -> Any:
    cfg = ModelConfig(input_extra_features="v1", embed_dim=16, num_layers=1, num_heads=2, ffn_mult=2.0)
    model = build_model(cfg)
    model.eval()
    inner = DirectGPUEvaluator(
        model, device="cpu", max_batch=max_batch, use_amp=False, n_slots=2,
    )
    return ThreadSafeGPUDispatcher(inner)


class _DeterministicStubEvaluator:
    """Pure-function evaluator: pol/wdl logits are a deterministic hash of the
    encoded input row, so the same position gets the same eval no matter which
    instance/thread/group computes it. That makes per-candidate simulation
    outcomes identical across group counts — exactly the premise under which
    the design's semantics contract promises identical root decisions."""

    n_slots = 2

    def __init__(
        self, max_batch: int = 64, planes: int = 146, sleep_s: float = 0.0,
    ) -> None:
        self.calls = 0
        # Rows, not calls: an equal-compute comparison between two search
        # regimes needs the number of positions evaluated.
        self.rows = 0
        self._sleep_s = float(sleep_s)
        self._lock = threading.Lock()
        self._bufs = [
            np.zeros((max_batch, planes, 8, 8), dtype=np.float32),
            np.zeros((max_batch, planes, 8, 8), dtype=np.float32),
        ]

    def get_input_buffer(self, bsz: int, slot: int = 0) -> np.ndarray:
        return self._bufs[slot][:bsz]

    def evaluate_inplace_async(
        self, bsz: int, *, slot: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, None]:
        with self._lock:
            self.calls += 1
            self.rows += int(bsz)
        if self._sleep_s > 0.0:
            time.sleep(self._sleep_s)
        pol = np.empty((bsz, 4672), dtype=np.float32)
        wdl = np.empty((bsz, 3), dtype=np.float32)
        for i in range(bsz):
            seed = zlib.crc32(self._bufs[slot][i].tobytes()) & 0xFFFFFFFF
            r = np.random.default_rng(seed)
            pol[i] = r.standard_normal(4672).astype(np.float32)
            wdl[i] = r.standard_normal(3).astype(np.float32)
        return pol, wdl, None


def _root_eval(seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng(seed)
    pol = r.standard_normal(4672).astype(np.float32)
    wdl = np.array([0.4, 0.1, -0.3], dtype=np.float32)
    return pol, wdl


def _make_pool(
    g: int,
    *,
    topk: int = 8,
    gather: int = 8,
    rng_seed: int = 7,
    sleep_s: float = 0.0,
    split_idle_groups: bool = False,
) -> RootParallelGumbelPool:
    # Default split_idle_groups=False: deterministic bit-identity tests
    # require exclusive ownership (same VL interleaving as serial g=1).
    # Production multi-GPU install leaves the config default True.
    evaluators = [_DeterministicStubEvaluator(sleep_s=sleep_s) for _ in range(g)]
    cfg = RootParallelGumbelConfig(
        n_groups=g, gather=gather, split_idle_groups=split_idle_groups,
    )
    gcfg = GumbelConfig(input_extra_features="v1",
        simulations=64, topk=topk, add_noise=True, gumbel_scale=1.0,
        temperature=0.0,
    )
    return RootParallelGumbelPool(
        cfg, gcfg, evaluators=evaluators, rng=np.random.default_rng(rng_seed),
    )


def _run_search(
    pool: RootParallelGumbelPool, *, target_sims: int,
) -> tuple[float, int, Any, np.ndarray, np.ndarray]:
    board = chess.Board()
    pol, wdl = _root_eval()
    tree = MCTSTree()
    tree.reserve(50_000, 500_000)
    rid = pool.prepare_root(tree=tree, board=board, pol_logits=pol, wdl_logits=wdl)
    value, action = pool.run(
        target_sims=target_sims, stop_event=threading.Event(),
    )
    actions, visits = tree.get_children_visits(rid)
    return value, action, pool.last_stats(), actions, visits


# --- schedule/budget arithmetic vs the classic C implementation ---------------


def _c_reference_schedule(
    n_cands: int, budget: int, div: int = 2,
) -> list[tuple[int, int]]:
    """Line-for-line mirror of the classic C schedule (mcts/_mcts_tree.c):

    - gss_begin_round: rem<=1 -> vpa=budget; else rounds_left counts
      ceil-divisions by div down to 1 and vpa = max(1, budget/(rem*rounds));
    - gss_score_and_halve: budget -= vpa*rem (floored at 0), then
      keep = clamp(ceil(rem/div), 1, rem-1) when rem > 1.
    """
    phases: list[tuple[int, int]] = []
    rem, b = int(n_cands), int(budget)
    while b > 0 and rem > 0:
        if rem <= 1:
            vpa = b
        else:
            rounds_left, tmp = 0, rem
            while tmp > 1:
                rounds_left += 1
                tmp = (tmp + div - 1) // div
            vpa = max(1, b // (rem * rounds_left))
        phases.append((rem, vpa))
        b = max(0, b - vpa * rem)
        if rem > 1:
            keep = (rem + div - 1) // div
            rem = max(1, min(keep, rem - 1))
    return phases


def test_halving_schedule_matches_classic_c_arithmetic() -> None:
    for div in (2, 3):
        for n_cands in (1, 2, 3, 4, 5, 8, 12, 16, 32):
            for budget in (1, 2, 7, 16, 50, 64, 200, 800, 2048):
                assert halving_schedule(n_cands, budget, div) == (
                    _c_reference_schedule(n_cands, budget, div)
                ), f"schedule mismatch at n={n_cands} b={budget} div={div}"


def test_halving_helpers_edge_cases() -> None:
  # Lone survivor absorbs the whole remaining budget (gss_begin_round).
    assert halving_visits_per_action(1, 37) == 37
  # keep is clamped to guarantee progress: 2 candidates always halve to 1.
    assert halving_keep_count(2) == 1
    assert halving_keep_count(3) == 2
    assert halving_keep_count(2, halving_div=4) == 1


def test_rpg_halving_uses_fresh_network_root_value() -> None:
    """Regression for the root baseline shared with classic Gumbel.

    The hand-built state is intentionally discriminating at the PLAY root-log
    scale: the fresh network root value keeps action 10, while reconstructing
    the old running W[root]/N[root] baseline keeps action 20. A broad search
    parity check can miss this because the baseline perturbation is usually
    divided down by many root visits before it can change a ranking.
    """
    actions = np.array([10, 20, 30, 40], dtype=np.int32)
    visits = np.array([1, 1, 0, 0], dtype=np.int32)
    qs = np.array([-0.575, -0.550, 0.0, 0.0], dtype=np.float64)
    pri = np.zeros(64, dtype=np.float64)
    pri[actions] = np.array([0.45, 0.001, 0.2745, 0.2745], dtype=np.float64)

    class _Tree:
        @staticmethod
        def get_children_q(
            root_id: int, default_q: float,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            assert root_id == 7
            assert default_q == 0.0
            return actions.copy(), visits.copy(), qs.copy()

    class _State:
        pass

    st: Any = _State()
    st.tree = _Tree()
    st.root_id = 7
    st.pri = pri
    st.root_q_init = 0.575

    # Construct without starting worker threads; _score_and_halve reads only
    # these two configs plus the synthetic state above.
    pool: Any = object.__new__(RootParallelGumbelPool)
    pool._cfg = RootParallelGumbelConfig(n_groups=1)
    pool._gcfg = GumbelConfig(
        c_visit_root=900.0,
        c_scale_root=7.0,
        q_visit_exp_root=-1.0,
        add_noise=False,
        temperature=0.0,
    )

    visited = visits > 0
    n_total = float(visits.sum())
    stale_root_q = (
        st.root_q_init + float((qs[visited] * visits[visited]).sum())
    ) / (n_total + 1.0)

    def _reference_winner(raw_value: float) -> int:
        pri_children = np.maximum(pri[actions], np.finfo(np.float64).tiny)
        sum_probs = float(pri_children[visited].sum())
        weighted_q = float(
            (pri_children[visited] * qs[visited]).sum()
        ) / sum_probs
        mixed = (float(raw_value) + n_total * weighted_q) / (n_total + 1.0)
        completed = np.where(visited, qs, mixed)
        lo = float(completed.min())
        hi = float(completed.max())
        scale = _root_sigma_scale(
            max_visit=int(visits.max(initial=0)),
            cfg=pool._gcfg,
        )
        q_logits = scale * (completed - lo) / max(hi - lo, 1e-8)
        candidate_scores = (
            np.log(np.maximum(pri[actions[:2]], 1e-12)) + q_logits[:2]
        )
        return int(actions[int(np.argmax(candidate_scores))])

    fresh = _reference_winner(float(st.root_q_init))
    stale = _reference_winner(stale_root_q)
    assert fresh == 10
    assert stale == 20
    assert fresh != stale, "fixture stopped discriminating the two baselines"

    survivor = pool._score_and_halve(st, [10, 20], {10: 0.0, 20: 0.0})
    assert survivor == [fresh]


# --- semantics under parallelism ----------------------------------------------


def test_parallel_groups_identical_to_serial_reference() -> None:
    """g in {2, 4} must reproduce the serial (g=1 forced through the same
    orchestrator) phase schedule, per-phase survivors, final move, value, and
    root child visits exactly — the deterministic stub makes per-candidate
    outcomes a pure function of the position, so any deviation is a
    scheduling/ownership bug."""
    target = 192
    ref_pool = _make_pool(1)
    try:
        ref = _run_search(ref_pool, target_sims=target)
    finally:
        ref_pool.close()
    ref_value, ref_action, ref_stats, ref_actions, ref_visits = ref

    assert ref_stats.phases, "serial reference ran no phases"
    for g in (2, 4):
        pool = _make_pool(g)
        try:
            assert pool.n_groups == g
            value, action, stats, actions, visits = _run_search(
                pool, target_sims=target,
            )
        finally:
            pool.close()
        assert action == ref_action, f"final move diverged at g={g}"
        assert value == ref_value, f"root value diverged at g={g}"
        schedule = [
            (p.candidates, p.visits_per_action, p.survivor_actions)
            for p in stats.phases
        ]
        ref_schedule = [
            (p.candidates, p.visits_per_action, p.survivor_actions)
            for p in ref_stats.phases
        ]
        assert schedule == ref_schedule, f"halving decisions diverged at g={g}"
        np.testing.assert_array_equal(actions, ref_actions)
        np.testing.assert_array_equal(visits, ref_visits)


def test_run_schedule_matches_pure_helper() -> None:
    """The live run's (candidates, vpa) sequence must equal the pure
    ``halving_schedule`` for the sampled candidate count."""
    pool = _make_pool(2, topk=8)
    try:
        _, _, stats, _, _ = _run_search(pool, target_sims=128)
    finally:
        pool.close()
    n0 = stats.phases[0].candidates
    assert [
        (p.candidates, p.visits_per_action) for p in stats.phases
    ] == halving_schedule(n0, 128, 2)
  # All budgeted work landed (no stop): each phase ran cands * vpa sims.
    for p in stats.phases:
        assert p.sims_completed == p.candidates * p.visits_per_action
    assert stats.target_sims == 128
    assert stats.elapsed_seconds >= 0.0
    assert sum(stats.group_sims) == sum(
        p.sims_completed for p in stats.phases
    )


# --- ownership invariant --------------------------------------------------------


def test_ownership_invariant_no_concurrent_touch() -> None:
    """Exclusive phases: one owner per candidate. Late-phase split may
    co-own a survivor (shared claim); then multiple groups may touch."""
    pool = _make_pool(4, topk=16)
    active: dict[int, set[int]] = {}
    violations: list[tuple[str, int, int, object]] = []
    hlock = threading.Lock()

    def hook(event: str, action: int, group: int) -> None:
        with hlock:
            if event == "claim":
                owners = active.setdefault(action, set())
                # Exclusive claim: set was empty. Shared split: set non-empty OK.
                owners.add(group)
            elif event == "touch":
                if group not in active.get(action, set()):
                    violations.append((event, action, group, set(active.get(action, ()))))
            elif event == "release":
                owners = active.get(action)
                if owners is not None:
                    owners.discard(group)
                    if not owners:
                        active.pop(action, None)

    pool.touch_hook = hook
    try:
        _run_search(pool, target_sims=256)
    finally:
        pool.close()
    assert not violations, f"arena ownership violated: {violations[:5]}"
    assert pool.owner_history, "no work was dispatched"


def test_phase_vpa_min_floor_for_multi_gpu() -> None:
    """min_vpa floors early-phase visits without exceeding remaining budget."""
    pool = _make_pool(2, gather=256, split_idle_groups=False)
    try:
        pool._cfg.min_vpa = 64
        # classic at 20 cands / 512 budget is 5; floor lifts toward min(64, 512//20).
        assert pool._phase_vpa(20, 512) == 25
        # classic already large: unchanged.
        assert pool._phase_vpa(20, 8000) == halving_visits_per_action(20, 8000)
        # min_vpa off.
        pool._cfg.min_vpa = 0
        assert pool._phase_vpa(20, 512) == 5
    finally:
        pool.close()


def test_resolve_rpg_schedule_knobs_auto_off_fixed() -> None:
    from chess_anti_engine.uci.root_parallel_gumbel import resolve_rpg_schedule_knobs

    # Single group: always off regardless of auto.
    assert resolve_rpg_schedule_knobs(
        n_groups=1, gather=256, open_vpa=-1, min_vpa=-1, min_keep=-1,
    ) == (0, 0, 0, 0.50)
    # Multi auto: open/min_vpa → gather, min_keep → n_groups.
    assert resolve_rpg_schedule_knobs(
        n_groups=2, gather=256, open_vpa=-1, min_vpa=-1, min_keep=-1,
    ) == (256, 256, 2, 0.50)
    # Explicit off.
    assert resolve_rpg_schedule_knobs(
        n_groups=2, gather=256, open_vpa=0, min_vpa=0, min_keep=0,
    ) == (0, 0, 0, 0.50)
    # Fixed values.
    open_v, min_v, keep, frac = resolve_rpg_schedule_knobs(
        n_groups=4, gather=512, open_vpa=128, min_vpa=64, min_keep=3,
        open_budget_frac=0.35,
    )
    assert (open_v, min_v, keep, frac) == (128, 64, 3, 0.35)


def test_open_phase_vpa_caps_and_skips_single_group() -> None:
    """open_vpa is multi-GPU only and respects budget + open_budget_frac."""
    pool = _make_pool(2, gather=64, split_idle_groups=False)
    try:
        pool._cfg.open_vpa = 128
        pool._cfg.open_budget_frac = 0.40
        # 20 cands, budget 1000 → frac cap = 400//20 = 20, budget cap = 50.
        assert pool._open_phase_vpa(20, 1000) == 20
        # Large budget: target wins.
        assert pool._open_phase_vpa(8, 50_000) == 128
        # Single group: always off even if configured.
        pool._cfg.n_groups = 1
        assert pool._open_phase_vpa(8, 50_000) == 0
        pool._cfg.n_groups = 2
        pool._cfg.open_vpa = 0
        assert pool._open_phase_vpa(8, 50_000) == 0
    finally:
        pool.close()


def test_open_phase_keeps_all_candidates_then_halves() -> None:
    """Open scout does not eliminate candidates; SH phases follow."""
    pool = _make_pool(2, topk=8, gather=8, split_idle_groups=False)
    try:
        pool._cfg.open_vpa = 16
        pool._cfg.open_budget_frac = 0.50
        pool._cfg.min_vpa = 0
        pool._cfg.min_keep = 0
        _value, _action, stats, _actions, _visits = _run_search(
            pool, target_sims=256,
        )
        assert stats.phases, "expected at least one phase"
        open_phases = [p for p in stats.phases if p.kind == "open"]
        assert len(open_phases) == 1, stats.phases
        op = open_phases[0]
        assert op.index == 0
        assert op.visits_per_action > 0
        # No-halve: survivors after open equal the open candidate count.
        assert len(op.survivor_actions) == op.candidates
        # Remaining budget runs classic SH (kind=halve).
        halve_phases = [p for p in stats.phases if p.kind == "halve"]
        assert halve_phases, "expected sequential-halving after open"
        # Candidate count must eventually drop below the open set.
        assert any(
            p.candidates < op.candidates for p in halve_phases
        ) or any(
            len(p.survivor_actions) < p.candidates for p in halve_phases
        )
    finally:
        pool.close()


def test_halving_keep_min_floor() -> None:
    """min_keep floors survivors without keeping everyone."""
    pool = _make_pool(4, gather=32, split_idle_groups=False)
    try:
        pool._cfg.min_keep = 4
        # classic keep for 8 is 4; floor at 4 → still 4.
        assert pool._halving_keep(8) == 4
        # classic keep for 6 is 3; floor lifts to min(4, 5) = 4.
        assert pool._halving_keep(6) == 4
        # Must still eliminate at least one: n=4 → keep <= 3.
        assert pool._halving_keep(4) == 3
        pool._cfg.min_keep = 0
        assert pool._halving_keep(6) == halving_keep_count(6)
    finally:
        pool.close()


def test_late_phase_split_fills_idle_groups() -> None:
    """When survivors < groups and budgets are large, shard work so all
    groups receive jobs (design §2 late-phase split)."""
    from chess_anti_engine.uci.root_parallel_gumbel import (
        _CandidateArena,
        _WorkItem,
    )

    pool = _make_pool(4, topk=4, gather=32, split_idle_groups=True)
    try:
        arena = _CandidateArena(action=7, cid=1)
        items = [_WorkItem(arena=arena, budget=400, phase_index=3)]
        shards = pool._shard_phase_items(items)
        assert len(shards) >= 2, f"expected split, got {len(shards)}"
        assert sum(s.budget for s in shards) == 400
        assert all(s.shared for s in shards)
        # Small jobs must not shatter.
        tiny = [_WorkItem(arena=arena, budget=10, phase_index=0)]
        assert pool._shard_phase_items(tiny) == tiny
        # Flag off: no sharding.
        pool._cfg.split_idle_groups = False
        assert pool._shard_phase_items(items) == items
    finally:
        pool.close()


# --- stop behavior ---------------------------------------------------------------


def test_stop_mid_phase_returns_promptly_and_pool_survives() -> None:
    """A stop raised MID-PHASE is honoured within a bounded number of batches,
    the move comes from completed work, and the pool survives for the next chunk.

    ⚑ Asserted on the mechanism, not on wall clock. The stop used to come from
    a 0.3 s timer and the test then required real visits; on a loaded host the
    16 candidate expansions (20 ms each) had not finished by then -- 65 of 100
    trials under CPU load, 2 of 100 on an ordinarily busy host, ended with zero
    visits -- while stop->return itself stayed at ~40 ms p99 either way. So the
    stop is raised from inside the evaluator after a fixed number of batches,
    and the assertions are how many batches ran after it plus one generous
    stop->return bound (5 s), which catches a join that waits after the stop
    without evaluating anything."""
    stop_after = 40  # > the 16 expansions: simulations have completed by then
    n_groups = 2
    stop = threading.Event()
    lock = threading.Lock()
    seen: dict[str, float] = {"batches": 0, "at_stop": -1, "stop_t": 0.0}

    class StopsMidPhase(_DeterministicStubEvaluator):
        def evaluate_inplace_async(self, bsz: int, *, slot: int = 0):
            out = super().evaluate_inplace_async(bsz, slot=slot)
            with lock:
                seen["batches"] += 1
                if seen["batches"] == stop_after:
                    seen["at_stop"] = seen["batches"]
                    seen["stop_t"] = time.monotonic()
                    stop.set()
            return out

    cfg = RootParallelGumbelConfig(n_groups=n_groups, gather=4, split_idle_groups=False)
    gcfg = GumbelConfig(input_extra_features="v1", simulations=64, topk=16, add_noise=True,
                        gumbel_scale=1.0, temperature=0.0)
    # 10k sims at ~400 sims/s would run ~25 s unstopped; `run` reserves the
    # arena for its whole budget up front, so a 200k-sim budget would reserve
    # ~3 GB here.
    pool = RootParallelGumbelPool(
        cfg, gcfg, evaluators=[StopsMidPhase(sleep_s=0.02) for _ in range(n_groups)],
        rng=np.random.default_rng(7),
    )
    try:
        board = chess.Board()
        pol, wdl = _root_eval()
        tree = MCTSTree()
        tree.reserve(50_000, 500_000)
        rid = pool.prepare_root(
            tree=tree, board=board, pol_logits=pol, wdl_logits=wdl,
        )
        assert pool._state is not None
        legal = set(np.nonzero(pool._state.pri > 0)[0].astype(int).tolist())
        value, action = pool.run(target_sims=10_000, stop_event=stop)
        stop_to_return = time.monotonic() - seen["stop_t"]
        assert seen["at_stop"] == stop_after, "the run ended before the stop was raised"
  # The one wall-clock bound kept, as a MECHANISM bound: the join after a stop
  # must not wait out a chunk or a 10k-sim phase (which the batch count cannot
  # see: a wait with no evaluation adds no batch). Measured stop->return max
  # 46 ms idle and under 2x CPU oversubscription, so 5 s is ~100x headroom and
  # is not a host-speed bound.
        assert stop_to_return < 5.0, f"run returned {stop_to_return:.1f}s after the stop"
  # Each group polls the stop between chunker steps (2 x gather sims, so about
  # two batches); at most the batch each group already has in flight may still
  # be evaluated after the stop. Measured: at most 2 in total over 100 trials,
  # idle or under 2x CPU oversubscription. A group that ignored the stop would
  # keep going toward the 10k budget: hundreds of batches.
        after_stop = seen["batches"] - seen["at_stop"]
        assert after_stop <= 2 * n_groups, f"{after_stop} batches ran after the stop"
        assert action in legal
        assert np.isfinite(value)
  # Selection came from completed work: the survivor has real visits.
        _actions, visits = tree.get_children_visits(rid)
        assert int(visits.sum()) > 0
  # Pool remains usable for the next chunk.
        value2, action2 = pool.run(
            target_sims=32, stop_event=threading.Event(),
        )
        assert action2 in legal
        assert np.isfinite(value2)
    finally:
        pool.close()


def test_a_run_never_reallocs_the_arena_under_a_descending_group() -> None:
    """Each group descends its candidate subtree with the GIL released while
    another group's expansion grows the ONE shared arena: a realloc then is a
    use-after-free in the descending group. ``run`` reserves the run's worst
    case up front (as the walker and multi-device PUCV pools do), so every
    evaluation -- which runs while the other group descends -- sees one arena."""
    tree = MCTSTree()  # no reserve: the smallest arena
    seen: list[tuple[int, int]] = []

    class Watched(_DeterministicStubEvaluator):
        def evaluate_inplace_async(self, bsz: int, *, slot: int = 0):
            stats = tree.memory_stats()
            seen.append((int(stats["node_cap"]), int(stats["child_cap"])))
            return super().evaluate_inplace_async(bsz, slot=slot)

    cfg = RootParallelGumbelConfig(n_groups=2, gather=8, split_idle_groups=False)
    gcfg = GumbelConfig(input_extra_features="v1", simulations=64, topk=8,
                        add_noise=True, gumbel_scale=1.0, temperature=0.0)
    pool = RootParallelGumbelPool(cfg, gcfg, evaluators=[Watched(), Watched()],
                                  rng=np.random.default_rng(7))
    try:
        pol, wdl = _root_eval()
        pool.prepare_root(tree=tree, board=chess.Board(), pol_logits=pol, wdl_logits=wdl)
        before = tree.memory_stats()
        seen.clear()  # (prepare_root runs no group evaluation; keep it exact)
        pool.run(target_sims=300, stop_event=threading.Event())
        after = tree.memory_stats()
        assert int(after["node_count"]) > int(before["node_cap"])  # outgrew the old arena
        assert len(seen) >= 8
        assert set(seen) == {(int(after["node_cap"]), int(after["child_cap"]))}
        assert int(after["node_cap"]) >= int(before["node_count"]) + 300 * MAX_NODES_PER_SIM
        assert int(after["child_cap"]) >= int(before["child_count"]) + 300 * MAX_NODES_PER_SIM
    finally:
        pool.close()


# --- degenerate roots -------------------------------------------------------------


def test_single_legal_move_finishes_without_search() -> None:
  # Black king a8, white queen b2 (controls the whole b-file), white king a1:
  # black's only legal move is Ka8-a7. Classic finishes such roots without
  # search; the pool must reproduce that (no group evals at all).
    board = chess.Board("k7/8/8/8/8/8/1Q6/K7 b - - 0 1")
    legal = list(board.legal_moves)
    assert len(legal) == 1
    pool = _make_pool(2)
    try:
        pol, wdl = _root_eval()
        tree = MCTSTree()
        tree.reserve(10_000, 100_000)
        pool.prepare_root(tree=tree, board=board, pol_logits=pol, wdl_logits=wdl)
        evals_before = sum(
            ev.calls for ev in pool._evals  # stub evaluators
        )
        _value, action = pool.run(target_sims=64, stop_event=threading.Event())
        evals_after = sum(ev.calls for ev in pool._evals)
        assert evals_after == evals_before, "finished root must not search"
        assert action == int(move_to_index(legal[0], board))
        # Finished roots signal completion without inventing simulation work.
        stats = pool.last_stats()
        assert stats.root_finished
        assert not stats.phases
        assert sum(stats.group_sims) == 0
    finally:
        pool.close()


def test_finished_root_completes_without_simulations_under_searchworker() -> None:
    """SearchWorker must terminate a finished root without inventing nodes."""
    board = chess.Board("k7/8/8/8/8/8/1Q6/K7 b - - 0 1")
    assert len(list(board.legal_moves)) == 1
    worker = _make_worker(chunk_sims=32)
    worker.install_root_parallel_gumbel(
        [_make_evaluator(max_batch=64), _make_evaluator(max_batch=64)],
        gather=8, as_factories=False,
    )
    try:
        result = worker.run(
            board, stop_event=threading.Event(),
            deadline=Deadline(5_000), max_nodes=32,
        )
        assert result.bestmove_uci
        assert result.nodes == 0, (
            f"finished-root RPG must not invent work, got nodes={result.nodes}"
        )
    finally:
        worker.close()


def test_prepare_root_honors_terminal_shortcut_gate() -> None:
    """allow_terminal_shortcuts=False must skip mate-in-1 finish (ponder/analysis)."""
    # Back-rank mate in 1: Re8#.
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")
    legal = list(board.legal_moves)
    mate_uci = None
    for m in legal:
        board.push(m)
        is_mate = board.is_checkmate()
        board.pop()
        if is_mate:
            mate_uci = m.uci()
            break
    assert mate_uci is not None, "fixture must contain a mate-in-1"
    pol, wdl = _root_eval()
    # Winning root eval so mate shortcut is eligible under classic rules.
    wdl = np.array([5.0, 0.0, -5.0], dtype=np.float32)

    pool = _make_pool(1)
    try:
        tree = MCTSTree()
        tree.reserve(10_000, 100_000)
        pool.prepare_root(
            tree=tree, board=board, pol_logits=pol, wdl_logits=wdl,
            allow_terminal_shortcuts=True,
        )
        assert pool._state is not None
        assert pool._state.finished_action is not None, "mate shortcut should fire"

        tree2 = MCTSTree()
        tree2.reserve(10_000, 100_000)
        pool.prepare_root(
            tree=tree2, board=board, pol_logits=pol, wdl_logits=wdl,
            allow_terminal_shortcuts=False,
        )
        assert pool._state is not None
        assert pool._state.finished_action is None, (
            "ponder/analysis must not mate-shortcut when gate is off"
        )
        assert pool._state.search_legal.size > 1
    finally:
        pool.close()


# --- SearchWorker integration -------------------------------------------------------


def _make_worker(chunk_sims: int = 64) -> SearchWorker:
    return SearchWorker(
        _make_evaluator(max_batch=64), device="cpu",
        gumbel_cfg=GumbelConfig(input_extra_features="v1",
            simulations=chunk_sims, add_noise=False, temperature=0.0,
        ),
        chunk_sims=chunk_sims, n_walkers=1,
    )


def test_searchworker_install_root_parallel_gumbel_produces_bestmove() -> None:
    worker = _make_worker()
    p0 = _make_evaluator(max_batch=64)
    p1 = _make_evaluator(max_batch=64)
    worker.install_root_parallel_gumbel([p0, p1], gather=8, as_factories=False)
    try:
        result = worker.run(
            chess.Board(), stop_event=threading.Event(),
            deadline=Deadline(10_000), max_nodes=128,
        )
        assert len(result.bestmove_uci) >= 4
        assert result.nodes >= 64
        stats = worker.last_root_parallel_gumbel_stats()
        assert stats is not None
        assert stats.phases
        assert stats.phases[0].candidates >= 2
  # The played move is the halving survivor, classic-Gumbel style.
        assert worker._last_gumbel_action_idx is not None
    finally:
        worker.close()


def test_searchworker_rpg_refuses_cross_move_tree_reuse() -> None:
    """v1: fresh per-candidate arenas each move — advance_root must refuse."""
    worker = _make_worker()
    p0 = _make_evaluator(max_batch=64)
    worker.install_root_parallel_gumbel([p0], gather=8, as_factories=False)
    try:
        board = chess.Board()
        worker.run(
            board, stop_event=threading.Event(),
            deadline=Deadline(10_000), max_nodes=64,
        )
        assert worker._tree is not None
        move = next(iter(board.legal_moves))
        assert worker.advance_root(board, [move]) is False
    finally:
        worker.close()


def test_searchworker_clear_root_parallel_gumbel_reverts() -> None:
    worker = _make_worker()
    p0 = _make_evaluator(max_batch=64)
    worker.install_root_parallel_gumbel([p0], gather=8, as_factories=False)
    assert worker._rpg_pool is not None
    assert worker._is_shared_tree_path(None)
    worker.clear_root_parallel_gumbel()
    assert worker._rpg_pool is None
    assert not worker._is_shared_tree_path(None)
    result = worker.run(
        chess.Board(), stop_event=threading.Event(),
        deadline=Deadline(5_000), max_nodes=64,
    )
    assert result.bestmove_uci
    worker.close()


def test_install_multi_gpu_pucv_clears_rpg_and_vice_versa() -> None:
    worker = _make_worker()
    try:
        worker.install_root_parallel_gumbel(
            [_make_evaluator()], gather=8, as_factories=False,
        )
        assert worker._rpg_pool is not None
        worker.install_multi_gpu_pucv(
            [_make_evaluator()], gather=8, as_factories=False,
        )
        assert worker._rpg_pool is None
        assert worker._pucv_pool is not None
        worker.install_root_parallel_gumbel(
            [_make_evaluator()], gather=8, as_factories=False,
        )
        assert worker._pucv_pool is None
        assert worker._rpg_pool is not None
    finally:
        worker.close()


# --- degenerate dispatch (Engine option surface) --------------------------------------


def test_engine_search_parallel_refused_below_two_devices() -> None:
    """SearchParallel gumbel with < 2 device factories must never construct
    the pool and must revert the option to pucv."""
    worker = _make_worker()
    engine = Engine(
        worker,
        rebuild_multi_gpu_pucv_factories=lambda _mb, _g: [_make_evaluator],
        options=EngineOptions(),
    )
    try:
        engine._set_search_parallel("gumbel")
        assert worker._rpg_pool is None
        assert engine._options.search_parallel == "pucv"
    finally:
        engine.close()


def test_engine_search_parallel_no_factories_wired() -> None:
    worker = _make_worker()
    engine = Engine(worker, options=EngineOptions())
    try:
        engine._set_search_parallel("gumbel")
        assert worker._rpg_pool is None
        assert engine._options.search_parallel == "pucv"
  # pucv value is always accepted and never constructs the module.
        engine._set_search_parallel("pucv")
        assert worker._rpg_pool is None
    finally:
        engine.close()


def test_engine_search_parallel_installs_and_reverts() -> None:
    worker = _make_worker()

    def factories(_mb: int, _g: int) -> list[Any]:
        return [_make_evaluator, _make_evaluator]

    engine = Engine(
        worker,
        rebuild_multi_gpu_pucv_factories=factories,
        options=EngineOptions(),
    )
    try:
        engine._set_search_parallel("gumbel")
        assert worker._rpg_pool is not None
        assert engine._options.search_parallel == "gumbel"
        result = worker.run(
            chess.Board(), stop_event=threading.Event(),
            deadline=Deadline(10_000), max_nodes=64,
        )
        assert result.bestmove_uci
        engine._set_search_parallel("pucv")
        assert worker._rpg_pool is None
        assert engine._options.search_parallel == "pucv"
    finally:
        engine.close()


def test_engine_max_batch_reinstalls_gumbel() -> None:
    """MaxBatch rebuild must reinstall SearchParallel=gumbel, not drop it."""
    worker = _make_worker()
    builds: list[tuple[int, int]] = []

    def factories(mb: int, g: int) -> list[Any]:
        builds.append((mb, g))
        return [_make_evaluator, _make_evaluator]

    def rebuild_eval(mb: int, _cache: int = 0, *, n_walkers: int | None = None) -> Any:
        del n_walkers
        return _make_evaluator(max_batch=mb)

    engine = Engine(
        worker,
        rebuild_evaluator=rebuild_eval,
        rebuild_multi_gpu_pucv_factories=factories,
        options=EngineOptions(max_batch=64, eval_cache_entries=0),
    )
    try:
        engine._set_search_parallel("gumbel")
        assert worker._rpg_pool is not None
        n_before = len(builds)
        engine._set_max_batch("128")
        assert engine._options.search_parallel == "gumbel"
        assert worker._rpg_pool is not None, "MaxBatch must reinstall RPG pool"
        assert len(builds) > n_before
        assert builds[-1][0] == 128
    finally:
        engine.close()


def test_engine_leaving_gumbel_restores_use_vl() -> None:
    """SearchParallel pucv after gumbel must restore UseVL when multi-GPU is off."""
    worker = _make_worker()
    # Primary evaluator is 2-slot async so UseVL can install.
    worker = SearchWorker(
        _make_evaluator(max_batch=64), device="cpu",
        gumbel_cfg=GumbelConfig(input_extra_features="v1", simulations=64, add_noise=False, temperature=0.0),
        chunk_sims=64, n_walkers=1,
    )
    worker.set_use_pucv(True, gather=32)
    assert worker._pucv is not None

    def factories(_mb: int, _g: int) -> list[Any]:
        return [_make_evaluator, _make_evaluator]

    engine = Engine(
        worker,
        rebuild_multi_gpu_pucv_factories=factories,
        options=EngineOptions(use_vl=True, vl_gather=32, use_multi_gpu_pucv=False),
    )
    try:
        engine._set_search_parallel("gumbel")
        assert worker._rpg_pool is not None
        assert worker._pucv is None  # install tore down single-thread PUCV
        engine._set_search_parallel("pucv")
        assert worker._rpg_pool is None
        assert worker._pucv is not None, "UseVL path must be restored after leaving Gumbel"
    finally:
        engine.close()


def test_clear_rpg_invalidates_tree_for_classic() -> None:
    """Clearing RPG must drop the persistent tree so classic does not score
    with a stale root N/W left by candidate-only backprop."""
    worker = _make_worker()
    worker.install_root_parallel_gumbel(
        [_make_evaluator(max_batch=64), _make_evaluator(max_batch=64)],
        gather=8, as_factories=False,
    )
    try:
        worker.run(
            chess.Board(), stop_event=threading.Event(),
            deadline=Deadline(10_000), max_nodes=64,
        )
        assert worker._tree is not None
        worker.clear_root_parallel_gumbel()
        assert worker._rpg_pool is None
        assert worker._tree is None, "RPG tree must not be reused by classic"
    finally:
        worker.close()


def test_searchmoves_fallback_resets_rpg_tree() -> None:
    """searchmoves forces classic Gumbel; any RPG-shaped tree must be dropped."""
    worker = _make_worker()
    worker.install_root_parallel_gumbel(
        [_make_evaluator(max_batch=64), _make_evaluator(max_batch=64)],
        gather=8, as_factories=False,
    )
    try:
        board = chess.Board()
        worker.run(
            board, stop_event=threading.Event(),
            deadline=Deadline(10_000), max_nodes=64,
        )
        assert worker._tree is not None
        dirty = worker._tree
        # Same position with searchmoves — classic fallback must not reuse dirty.
        result = worker.run(
            board, stop_event=threading.Event(),
            deadline=Deadline(5_000), max_nodes=32,
            root_moves=("e2e4",),
        )
        assert result.bestmove_uci == "e2e4"
        assert worker._tree is not dirty, "classic fallback must not reuse RPG tree"
    finally:
        worker.close()


def test_use_multi_gpu_pucv_forces_search_parallel_pucv() -> None:
    """Enabling UseMultiGpuPUCV must not leave search_parallel=gumbel sticky
    (MaxBatch would silently reinstall RPG)."""
    worker = _make_worker()

    def factories(_mb: int, _g: int) -> list[Any]:
        return [_make_evaluator, _make_evaluator]

    def rebuild_eval(mb: int, _cache: int = 0, *, n_walkers: int | None = None) -> Any:
        del n_walkers
        return _make_evaluator(max_batch=mb)

    engine = Engine(
        worker,
        rebuild_evaluator=rebuild_eval,
        rebuild_multi_gpu_pucv_factories=factories,
        options=EngineOptions(max_batch=64, eval_cache_entries=0),
    )
    try:
        engine._set_search_parallel("gumbel")
        assert worker._rpg_pool is not None
        assert engine._options.search_parallel == "gumbel"
        engine._set_use_multi_gpu_pucv("true")
        assert worker._rpg_pool is None
        assert worker._pucv_pool is not None
        assert engine._options.search_parallel == "pucv"
        assert engine._options.use_multi_gpu_pucv is True
        # MaxBatch must keep PUCV, not flip back to Gumbel.
        engine._set_max_batch("128")
        assert engine._options.search_parallel == "pucv"
        assert worker._pucv_pool is not None
        assert worker._rpg_pool is None
    finally:
        engine.close()


def test_search_walkers_under_gumbel_does_not_materialize_walker() -> None:
    """SearchWalkers setoption while SearchParallel=gumbel must not spawn a live
    walker pool beside RPG -- nor after leaving it: any value above 1 runs as 1
    walker (#1786), so nothing is stored for a leave-gumbel restore."""
    worker = _make_worker()

    def factories(_mb: int, _g: int) -> list[Any]:
        return [_make_evaluator, _make_evaluator]

    engine = Engine(
        worker,
        rebuild_multi_gpu_pucv_factories=factories,
        options=EngineOptions(search_walkers=1),
    )
    try:
        engine._set_search_parallel("gumbel")
        assert worker._rpg_pool is not None
        assert worker._walker_pool is None
        engine._set_search_walkers("4")
        assert engine._options.search_walkers == 1
        assert worker._n_walkers == 1
        assert worker._walker_pool is None, "must not allocate walker beside RPG"
        assert worker._rpg_pool is not None
        engine._set_search_parallel("pucv")
        assert worker._rpg_pool is None
        assert worker._walker_pool is None, "SearchWalkers 4 runs as 1 walker (#1786)"
        assert worker._n_walkers == 1
    finally:
        engine.close()


def test_install_rpg_wires_eval_cache_entries() -> None:
    """EvalCacheEntries must reach per-group PucvChunkers (not a silent no-op)."""
    worker = SearchWorker(
        _make_evaluator(max_batch=64), device="cpu",
        gumbel_cfg=GumbelConfig(input_extra_features="v1", simulations=64, add_noise=False, temperature=0.0),
        chunk_sims=64, n_walkers=1, eval_cache_entries=128,
    )
    try:
        worker.install_root_parallel_gumbel(
            [_make_evaluator(max_batch=64), _make_evaluator(max_batch=64)],
            gather=8, as_factories=False,
        )
        assert worker._rpg_pool is not None
        assert worker._rpg_pool._cfg.eval_cache_entries == 128
        for ch in worker._rpg_pool._chunkers:
            assert ch is not None
            assert ch.cache_stats() is not None, "chunker must own an eval cache"
    finally:
        worker.close()


def test_option_matrix_multi_gpu_transitions() -> None:
    """Focused SearchParallel × UseMultiGpuPUCV × MaxBatch/VLGather/SearchWalkers/UseVL
    matrix: advertised options and live path must stay consistent across
    transitions (the surface both review passes kept finding bugs on)."""
    def factories(_mb: int, _g: int) -> list[Any]:
        return [_make_evaluator, _make_evaluator]

    def rebuild_eval(mb: int, _cache: int = 0, *, n_walkers: int | None = None) -> Any:
        del n_walkers
        return _make_evaluator(max_batch=mb)

    def live_path(worker: SearchWorker) -> str:
        if worker._rpg_pool is not None:
            return "rpg"
        if worker._pucv_pool is not None:
            return "pucv_pool"
        if worker._walker_pool is not None:
            return "walker"
        if worker._pucv is not None:
            return "use_vl"
        return "classic"

    # A: gumbel → multi-pucv (forces sp=pucv) → MaxBatch stays pucv → off
    # restores UseVL (regression found in option-matrix recheck).
    worker = SearchWorker(
        _make_evaluator(max_batch=64), device="cpu",
        gumbel_cfg=GumbelConfig(input_extra_features="v1", simulations=32, add_noise=False, temperature=0.0),
        chunk_sims=32, n_walkers=1,
    )
    worker.set_use_pucv(True, gather=32)
    engine = Engine(
        worker,
        rebuild_evaluator=rebuild_eval,
        rebuild_multi_gpu_pucv_factories=factories,
        options=EngineOptions(
            max_batch=64, use_vl=True, vl_gather=32, search_walkers=1,
        ),
    )
    try:
        engine._set_search_parallel("gumbel")
        assert live_path(worker) == "rpg"
        engine._set_use_multi_gpu_pucv("true")
        assert live_path(worker) == "pucv_pool"
        assert engine._options.search_parallel == "pucv"
        engine._set_max_batch("128")
        assert live_path(worker) == "pucv_pool"
        assert engine._options.search_parallel == "pucv"
        engine._set_use_multi_gpu_pucv("false")
        assert engine._options.use_multi_gpu_pucv is False
        assert live_path(worker) == "use_vl", (
            f"UseVL must be restored after multi-pucv off, got {live_path(worker)}"
        )
    finally:
        engine.close()

    # B: multi-pucv → gumbel (flag preserved) → leave restores multi-pucv
    worker = _make_worker(chunk_sims=32)
    engine = Engine(
        worker,
        rebuild_multi_gpu_pucv_factories=factories,
        options=EngineOptions(max_batch=64),
    )
    try:
        engine._set_use_multi_gpu_pucv("true")
        assert live_path(worker) == "pucv_pool"
        engine._set_search_parallel("gumbel")
        assert live_path(worker) == "rpg"
        assert engine._options.use_multi_gpu_pucv is True
        engine._set_search_parallel("pucv")
        assert live_path(worker) == "pucv_pool"
    finally:
        engine.close()

    # C: gumbel → SearchWalkers 4 (runs as 1, #1786) + UseVL deferred → leave
    # materialises UseVL
    worker = _make_worker(chunk_sims=32)
    engine = Engine(
        worker,
        rebuild_multi_gpu_pucv_factories=factories,
        options=EngineOptions(vl_gather=32),
    )
    try:
        engine._set_search_parallel("gumbel")
        engine._set_search_walkers("4")
        engine._set_use_vl("true")
        assert worker._walker_pool is None
        assert worker._pucv is None
        assert worker._n_walkers == 1
        assert worker._use_pucv is True
        engine._set_search_parallel("pucv")
        assert live_path(worker) == "use_vl"
        assert worker._n_walkers == 1
    finally:
        engine.close()

    # D: multi-pucv → SearchWalkers 4 (runs as 1, #1786) → off: classic, no walker
    worker = _make_worker(chunk_sims=32)
    engine = Engine(
        worker,
        rebuild_multi_gpu_pucv_factories=factories,
        options=EngineOptions(),
    )
    try:
        engine._set_use_multi_gpu_pucv("true")
        engine._set_search_walkers("4")
        assert worker._pucv_pool is not None
        assert worker._walker_pool is None, "must not dual-allocate walker beside multi-pucv"
        assert worker._n_walkers == 1
        engine._set_use_multi_gpu_pucv("false")
        assert live_path(worker) == "classic"
        assert worker._n_walkers == 1
    finally:
        engine.close()

    # E: gumbel → VLGather / EvalCacheEntries keep RPG and apply knobs
    worker = SearchWorker(
        _make_evaluator(max_batch=64), device="cpu",
        gumbel_cfg=GumbelConfig(input_extra_features="v1", simulations=32, add_noise=False, temperature=0.0),
        chunk_sims=32, n_walkers=1, eval_cache_entries=0,
    )
    engine = Engine(
        worker,
        rebuild_evaluator=rebuild_eval,
        rebuild_multi_gpu_pucv_factories=factories,
        options=EngineOptions(max_batch=256, vl_gather=64, eval_cache_entries=0),
    )
    try:
        engine._set_search_parallel("gumbel")
        engine._set_vl_gather("128")
        assert live_path(worker) == "rpg"
        assert worker._rpg_pool is not None
        assert worker._rpg_pool._cfg.gather == 128
        engine._set_eval_cache_entries("64")
        assert live_path(worker) == "rpg"
        assert worker._rpg_pool is not None
        assert worker._rpg_pool._cfg.eval_cache_entries == 64
    finally:
        engine.close()


def test_terminal_candidate_respects_stop_event() -> None:
    """Terminal forced-sim backprop must poll stop between chunks."""
    from chess_anti_engine.uci.root_parallel_gumbel import (
        _CandidateArena,
        _WorkItem,
    )

    pool = _make_pool(1, gather=8)
    try:
        board = chess.Board()
        pol, wdl = _root_eval()
        tree = MCTSTree()
        tree.reserve(50_000, 500_000)
        rid = pool.prepare_root(
            tree=tree, board=board, pol_logits=pol, wdl_logits=wdl,
        )
        assert pool._state is not None
        # Expand one legal as a pre-marked terminal child so _run_item takes
        # the forced-sim path without an NN expand.
        legal = pool._state.search_legal
        assert legal.size > 0
        action = int(legal[0])
        cid = int(tree.find_child(rid, action))
        assert cid >= 0
        arena = _CandidateArena(
            action=action, cid=cid, terminal_value=1.0, expanded=True,
        )
        chunker = pool._chunkers[0]
        assert chunker is not None
        # Unstopped: full residual budget is applied (chunked, but complete).
        done_full = pool._run_item(
            0, pool._evals[0], chunker,
            _WorkItem(arena=arena, budget=100, phase_index=0),
            None,
        )
        assert done_full == 100

        # Already stopped: must not apply any residual.
        stop = threading.Event()
        stop.set()
        done_stopped = pool._run_item(
            0, pool._evals[0], chunker,
            _WorkItem(arena=arena, budget=50_000, phase_index=0),
            stop,
        )
        assert done_stopped == 0, (
            f"stopped terminal item must complete 0 sims, got {done_stopped}"
        )
    finally:
        pool.close()


# --- construction validation ------------------------------------------------------------


def test_pool_rejects_bad_construction() -> None:
    cfg = RootParallelGumbelConfig(n_groups=2)
    gcfg = GumbelConfig(input_extra_features="v1", )
    with pytest.raises(ValueError, match="need 2 evaluators"):
        RootParallelGumbelPool(
            cfg, gcfg, evaluators=[_DeterministicStubEvaluator()],
        )
    with pytest.raises(ValueError, match="exactly one"):
        RootParallelGumbelPool(cfg, gcfg)
    pool = _make_pool(1)
    try:
        with pytest.raises(RuntimeError, match="prepare_root"):
            pool.run(target_sims=8, stop_event=threading.Event())
    finally:
        pool.close()
