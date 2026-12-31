from __future__ import annotations

from dataclasses import asdict

import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, wait
from typing import Any

import chess
import numpy as np
import torch

from chess_anti_engine.encoding import rep_fix
from chess_anti_engine.ext_check import CCoreIncompleteError, incomplete_message, refuse_fallback
from chess_anti_engine.inference import BatchEvaluator
from chess_anti_engine.replay.buffer import ReplaySample
from chess_anti_engine.selfplay.carry import (
    CarryOver,
    require_carry_supported,
    restore_game,
    save_game,
)
from chess_anti_engine.selfplay.config import (
    DiffFocusConfig,
    GameConfig,
    OpponentConfig,
    SearchConfig,
    TemperatureConfig,
    validate_sf_budget_transport,
)
from chess_anti_engine.selfplay.diff_focus_norm import DiffFocusNormalizer
from chess_anti_engine.selfplay.finalize import finalize_game
from chess_anti_engine.selfplay.network_turn import run_network_turn
from chess_anti_engine.selfplay.opening import OpeningConfig
from chess_anti_engine.selfplay.provenance import (
    GameProvenance,
    GameStartProvenance,
    capture_game_start,
)
from chess_anti_engine.selfplay.state import (
    BatchStats,
    CompletedGameBatch,
    SelfplayState,
)
from chess_anti_engine.selfplay.stockfish_turn import (
    finish_sf_annotation_and_moves,
    finish_pending_curriculum_moves,
    has_pending_sf_labels_for_records,
    poll_async_sf_labels,
    submit_async_curriculum_move_queries,
    submit_async_sf_labels_from_curriculum_moves,
    submit_async_sf_label_queries,
)
from chess_anti_engine.stockfish.pool import StockfishPool
from chess_anti_engine.stockfish.uci import StockfishUCI
from chess_anti_engine.tablebase import (
    RESCORE_MODE_RULE_AWARE,
    outcome_result,
    require_rule_aware_tables,
    rule_aware_rescore_path,
)
from chess_anti_engine.selfplay.strict_tb import (
    scan_decided_witness,
    validate_stockfish_contract,
)
from chess_anti_engine.utils.syzygy_config import validate_selfplay_syzygy


def _tb_adjudicate_active_games(state: SelfplayState) -> int:
    """Scan active games; if any current position is TB-eligible and
    probable AND this game's per-game roll said "adjudicate", mark the
    game done and stash the TB-proven result. Runs once per step;
    per-active-game cost is ~10µs after the popcount prefilter rejects
    non-endgame positions.

    Games whose roll landed on "play through" (controlled by
    ``syzygy_adjudicate_fraction``) are skipped here and finish naturally,
    so the NN continues training on endgame positions with its own labels
    rather than losing endgame skill entirely.
    """
    strict_tb = getattr(state, "strict_tb", None)
    if strict_tb is not None:
        adjudicated = 0
        for i in range(state.batch_size):
            if state.finalized_arr[i] or i in state.pending_sf_moves:
                continue
            if state.done_arr[i]:
                continue  # finalizer rechecks full-history rules, including caps
            # resolve_if_decided on the checked read-only replay; undecided
            # positions are mostly recognised on the native board.
            witness = scan_decided_witness(state, i, strict_tb, draw_rule=state.game.draw_rule)
            if witness is None:
                continue  # positive-clock decisive TB remains play-on
            state.strict_tb_witnesses[i] = witness
            if witness.origin == "TB_ADJUDICATED":
                state.tb_result_arr[i] = witness.result
                adjudicated += 1
            state.done_arr[i] = 1
        return adjudicated
    assert state.tb_probe is not None
    assert state.game.syzygy_path is not None
    max_p = state.tb_probe.max_pieces
    adjudicated = 0
    for i in range(state.batch_size):
        if state.done_arr[i] or state.finalized_arr[i] or state.tb_result_arr[i] is not None:
            continue
        if not state.tb_adj_roll_arr[i]:
            continue
        if i in state.pending_sf_moves:
            continue
        cb = state.cboards[i]
        occ = int(cb.occ_white) | int(cb.occ_black)
        if occ.bit_count() > max_p or int(cb.castling) != 0:
            continue
        # FEN-seeded games must get at least one NET decision before TB
        # adjudication, else a TB-eligible endgame seed is finalized with zero
        # samples. The helper covers both seatings — not just ply 0 — so a
        # curriculum seed where the opponent replies first (net_side_to_move
        # False) is also protected until the net moves (Codex review, PR #108).
        if state._fenlist_awaiting_net_move(i):
            continue
        board = chess.Board(cb.fen())
        # The game's outcome rule (default rule50_v1: a cursed win is a draw, a
        # positive-clock win/loss is unresolved and the game plays on until a
        # zeroing move makes it decidable).
        result = outcome_result(board, state.game.syzygy_path, state.game.syzygy_outcome_mode)
        if result is not None:
            state.tb_result_arr[i] = result
            state.done_arr[i] = 1
            adjudicated += 1
    return adjudicated


def _run_step(
    state: SelfplayState,
    *,
    net_idxs: list[int],
    sp_opp_idxs: list[int],
    cur_opp_idxs: list[int],
    stockfish: StockfishUCI | StockfishPool,
    on_timing: Callable[[str, float], None] | None = None,
    witness_stop_fn: Callable[[], bool] | None = None,
) -> tuple[float, float]:
    """Network + SF turn for one step. Returns ``(net_seconds, sf_seconds)``.

    Pipelines SF I/O with GPU work: curriculum SF queries dispatch first
    (disjoint boards), then the combined net+sp_opp MCTS turn runs while
    those queries fly, then selfplay-opp SF dispatches before collecting
    curriculum responses, etc.
    """
    t_net = 0.0
    t_sf = 0.0
    is_pool = isinstance(stockfish, StockfishPool)
    mixed = bool(getattr(state.game, "doled_stockfish_one_in", False))
    # GameConfig.sf_labels False: no P1 label query of any kind (read per step,
    # like every other state.game field, so an in-place swap applies next step).
    labels = bool(getattr(state.game, "sf_labels", True))

    # Curriculum SF first — boards are disjoint, so we overlap SF I/O with
    # the combined network turn below.
    cur_futures: dict[int, Any] | None = None
    if cur_opp_idxs and is_pool:
        t0 = time.perf_counter()
        submit_async_curriculum_move_queries(state, cur_opp_idxs)
        dt = time.perf_counter() - t0
        t_sf += dt
        if on_timing is not None:
            on_timing("sf_submit_curriculum", dt)
        t0 = time.perf_counter()
        if not mixed and labels:
            submit_async_sf_labels_from_curriculum_moves(state, cur_opp_idxs)
        dt = time.perf_counter() - t0
        t_sf += dt
        if on_timing is not None:
            on_timing("sf_submit_label", dt)

    # Combined network turn: merge net_idxs + sp_opp_idxs into one MCTS call
    # for GPU batch-size doubling. Disjoint + independent.
    combined_net_idxs = net_idxs + sp_opp_idxs
    previous_sp_records = {
        i: state.samples_per_game[i][-1] if state.samples_per_game[i] else None
        for i in combined_net_idxs if mixed or bool(state.selfplay_arr[i])
    }
    if combined_net_idxs:
        t0 = time.perf_counter()
        if witness_stop_fn is None:
            run_network_turn(state, combined_net_idxs)
        else:
            run_network_turn(state, combined_net_idxs, witness_stop_fn=witness_stop_fn)
        dt = time.perf_counter() - t0
        t_net += dt
        if on_timing is not None:
            on_timing("network", dt)

    # Selfplay games and finite mixed games use the label budget at P1. Production curriculum
    # games get their label from the next SF-opponent query, but selfplay slots
    # would otherwise advance another network turn before annotation and lose
    # the previous record as "latest".
    # Forced turns advance the board without creating a record. Only a new
    # record belongs to this post-move position, even if its predecessor is
    # still unlabeled (pending query, failed query or a full label queue).
    sp_label_idxs = [] if not labels else [
        i for i in combined_net_idxs
        if (mixed or bool(state.selfplay_arr[i])) and not state.done_arr[i]
        and state.samples_per_game[i]
        and state.samples_per_game[i][-1] is not previous_sp_records[i]
    ]
    if sp_label_idxs and is_pool:
        t0 = time.perf_counter()
        submit_async_sf_label_queries(state, sp_label_idxs)
        dt = time.perf_counter() - t0
        t_sf += dt
        if on_timing is not None:
            on_timing("sf_submit_label", dt)

    if cur_opp_idxs:
        t0 = time.perf_counter()
        if is_pool:
            if not mixed:
                finish_pending_curriculum_moves(state, block=False)
        else:
            finish_sf_annotation_and_moves(
                state, cur_opp_idxs, play_curriculum_moves=True,
                attach_labels=not mixed and labels,
                for_move=mixed,
                futures=cur_futures,
            )
        dt = time.perf_counter() - t0
        t_sf += dt
        if on_timing is not None:
            on_timing("sf_finish_curriculum", dt)

    if sp_label_idxs and not is_pool:
        t0 = time.perf_counter()
        finish_sf_annotation_and_moves(
            state, sp_label_idxs,
            play_curriculum_moves=False, futures=None,
        )
        dt = time.perf_counter() - t0
        t_sf += dt
        if on_timing is not None:
            on_timing("sf_finish_label", dt)

    return t_net, t_sf


def _finalize_completed_slots(
    state: SelfplayState,
    *,
    all_samples: list[ReplaySample],
    on_game_complete: Callable[[CompletedGameBatch], None] | None,
    batch_size: int,
    continuous: bool,
    target: int,
    defer_pending_labels: bool = False,
    recycle: bool = True,
    on_game_provenance: Callable[[GameProvenance], None] | None = None,
    game_starts: list[GameStartProvenance] | None = None,
    released_rows: list[int] | None = None,
    stop_after: int | None = None,
) -> None:
    """Finalize done-but-not-yet-finalized games; recycle slots while target allows.

    ``stop_after`` (carried games): finalize no game once this many have completed; the rest stay done in their slots.

    ``released_rows`` (finite mode with ``retain_samples=False``): after each
    game's callbacks have run, its rows are dropped from ``all_samples`` and
    their count added to ``released_rows[0]``, so the call holds only in-flight
    games instead of every sample it ever produced.

    ``recycle=False`` is the STOP teardown: finished games are still finalized
    and delivered exactly as in the running loop, but their slots are NOT
    re-opened. ``recycle_slot`` pops the next seed off the shared dole /
    SF-refute queue, and nothing plays a slot opened at teardown --
    ``suspend_inflight_games`` skips it as an empty slot -- so recycling there
    took seeds out of the queue the worker carries to its next session.
    """
    for i in range(batch_size):
        if stop_after is not None and state.games_completed >= stop_after:
            return
        if state.done_arr[i] and not state.finalized_arr[i]:
            if (
                defer_pending_labels
                and has_pending_sf_labels_for_records(state, state.samples_per_game[i])
            ):
                continue
            if on_game_provenance is None:
                finalize_game(state, i, all_samples, on_game_complete)
            else:
                assert game_starts is not None
                finalize_game(
                    state, i, all_samples, on_game_complete,
                    on_game_provenance=on_game_provenance, game_start=game_starts[i],
                )
            if released_rows is not None:
                released_rows[0] += len(all_samples)
                all_samples.clear()
            state.finalized_arr[i] = 1
            state.games_completed += 1
            deal = getattr(state, "deal_fn", None)  # absent from lightweight state doubles
            if recycle and (continuous or state.games_started < target) and (deal is None or deal()):
                ordinal = state.games_started
                state.recycle_slot(i)
                if game_starts is not None:
                    game_starts[i] = capture_game_start(state, i, ordinal)


def _wait_for_starved_sf(
    state: SelfplayState, *, control_poll: bool,
) -> None:
    """Wait on SF with a bounded control or background interval."""
    timeout_s = 0.05 if control_poll else 0.25
    if state.pending_sf_moves:
        finish_pending_curriculum_moves(
            state, block=True, block_timeout_s=timeout_s,
        )
    elif state.pending_sf_labels:
        wait(
            tuple(p.future for p in state.pending_sf_labels if p.future is not None),
            timeout=timeout_s,
            return_when=FIRST_COMPLETED,
        )


# The selfplay tree is reset once it holds more nodes than this.
_TREE_RESET_NODES = 500_000
# A reset keeps the tree's memory up to this footprint and gives a larger one back. A tree
# of 128 games at 100 and 16 simulations is reset at about 100 MiB.
_TREE_KEEP_BYTES = 256 * 1024 * 1024


def _reset_search_tree(tree: Any) -> None:
    """Drop every node of the selfplay tree, and keep its memory for the next plies.

    ``reset()`` and ``reset_compact()`` leave the same empty tree. Only the second gives
    the memory back, and the next few plies then take it again page by page. So it is
    used only where one large step has grown the tree past ``_TREE_KEEP_BYTES``.

    ``MCTSTree.reset_compact`` is required (``ext_check``); an old build
    without it is refused, whatever the tree's size.
    """
    reset_compact = getattr(tree, "reset_compact", None)
    if reset_compact is None:
        refuse_fallback(
            "play_batch tree reset", "MCTSTree.reset_compact",
            "MCTSTree.reset() without compaction",
        )
    if tree.footprint_bytes() > _TREE_KEEP_BYTES:
        reset_compact()
    else:
        tree.reset()


def _require_compiled_search() -> None:
    """Refuse a play_batch whose compiled search runners failed to import.

    ``network_turn`` imports ``gumbel_c`` under ``try`` and used to
    run the pure-Python search when either failed (a stale or partial build),
    with no warning. That search was removed with the Python route (restore
    commit 1eb529ca, docs/archive/python_reference_route.md), so there is
    nothing to opt in to: a missing runner is always refused. The missing
    per-ply / classify symbols are refused by ``SelfplayState.create``.
    """
    # Read at call time (not bound at import) so the flags a stale build set
    # at import are what is checked.
    from chess_anti_engine.selfplay.network_turn import (
        _GUMBEL_C_IMPORT_ERROR,
        _HAS_GUMBEL_C,
    )

    missing = [
        f"{name} ({err or 'not imported'})" for name, ok, err in (
            ("mcts.gumbel_c.run_gumbel_root_many_c", _HAS_GUMBEL_C, _GUMBEL_C_IMPORT_ERROR),
        ) if not ok
    ]
    if missing:
        raise CCoreIncompleteError(incomplete_message("play_batch", missing))


def play_batch(
    model: torch.nn.Module | None,
    *,
    device: str,
    rng: np.random.Generator,
    stockfish: StockfishUCI | StockfishPool,
    evaluator: BatchEvaluator | None = None,
    games: int,
    target_games: int = 0,
    on_game_complete: Callable[[CompletedGameBatch], None] | None = None,
    on_game_provenance: Callable[[GameProvenance], None] | None = None,
    on_timing: Callable[[str, float], None] | None = None,
    on_step: Callable[[], None] | None = None,
    on_state_ready: Callable[[SelfplayState], None] | None = None,
    on_suspend: Callable[[SelfplayState], None] | None = None,
    stop_fn: Callable[[], bool] | None = None,
    pause_fn: Callable[[], bool] | None = None,
    slot_oversubscribe: float = 1.0,
    # Config groups (frozen dataclasses with sensible defaults).
    opponent: OpponentConfig = OpponentConfig(),
    temp: TemperatureConfig = TemperatureConfig(),
    search: SearchConfig = SearchConfig(),
    opening: OpeningConfig = OpeningConfig(),
    diff_focus: DiffFocusConfig = DiffFocusConfig(),
    game: GameConfig = GameConfig(),
    fen_dole_queue: list[str] | None = None,
    fen_sf_refute_queue: list[str] | None = None,
    diff_focus_norm: DiffFocusNormalizer | None = None,
    game_rng_base: int | None = None,
    doled_game_indices: Sequence[int] | None = None,
    game_journal: Callable[[list[dict[str, Any]]], None] | None = None,
    forced_prefixes: Mapping[int, Sequence[Mapping[str, Any]]] | None = None,
    deal_fn: Callable[[], bool] | None = None,
    retain_samples: bool = True,
    curriculum_stockfish: StockfishPool | None = None,
    carry: CarryOver | None = None,
) -> tuple[list[ReplaySample], BatchStats]:
    """Play a batch of games.

    Design goals:
    - keep GPU busy via batched inference
    - keep SF queries minimal (one per SF ply)
    - compute volatility targets from a consistent network-side WDL series without per-ply overhead

    Continuous mode (stop_fn provided, target_games=0): runs forever with all
    finished slots recycled immediately, until stop_fn() returns True.  Samples
    are delivered incrementally via on_game_complete; the returned sample list
    is empty to avoid unbounded memory growth.

    Finite mode (target_games > 0 or stop_fn is None): plays exactly
    target_games (or `games` if target_games=0) then returns all samples.

    ``retain_samples=False`` (finite mode, requires ``on_game_complete``): each
    game's rows are delivered through the callback and then dropped, so memory
    holds in-flight games only; the returned list is empty and
    ``BatchStats.positions`` still counts every row produced. Game generation is
    unchanged (same RNG draws, same rows). The default keeps every row for the
    whole call, about 9 MB per 100-row game -- a long collect OOMed on it.

    ``on_game_provenance`` is finite-only, opt-in observation of EVERY completed
    game, including games with zero retained samples. Its frozen payload carries
    original history and raw record/terminal provenance, without tensors. Start
    ordinals are assigned at slot creation within this call. Exceptions propagate.

    ``fen_dole_queue`` (opt-in, opening_fen_dole_per_iter>0): a mutable FIFO of
    seed lines the server doled for this iteration. Selfplay slots drain it (via
    the SelfplayState, deterministic even coverage). Mid-session refill must
    mutate the SHARED list in place; never rebind ``state.fen_dole_queue``
    (that orphans the worker's live queue — PR #154). None = no doled seeds.

    ``fen_sf_refute_queue`` (opt-in SF-refute channel): selfplay slots drain
    this FIFO for short SF-as-opponent openings (``opening_fen_sf_refute_*``;
    selfplay-tagged for finalize/PID, SF opponent for N plies via
    ``sf_refute_opp_plies_left``). Same in-place-refill rule as the selfplay
    dole queue.

    ``pause_fn`` (continuous mode): while it returns True the loop HOLDS —
    no new work is scheduled but every in-flight game keeps its state — and
    resumes where it left off once it returns False. This is how the
    train-phase selfplay pause preserves partial games instead of abandoning
    them (pre-2026-07 behavior was a full session teardown per iteration,
    discarding ~all in-flight slots and censoring any game longer than one
    selfplay window out of the replay buffer). ``on_step`` keeps being called
    during the hold so the caller's manifest poll can clear the pause and
    hot-swap the freshly trained model before play resumes.

    ``on_suspend`` (optional) is called once at a REAL teardown (stop_fn true),
    after finished games are finalized, with the live state — every slot it
    still sees is an in-flight game whose compute is about to be discarded.
    The worker uses it to persist those games (selfplay/resume.py) so the next
    session can resume them instead of restarting the length distribution from
    zero (audit C14/C14b).

    ``slot_oversubscribe`` multiplies concurrent slots only in continuous
    mode. Finite calls still play exactly their requested target. The default
    1.0 preserves current scheduling; values above one provide independent
    network work while curriculum slots wait on asynchronous Stockfish moves.

    ``game_rng_base`` / ``doled_game_indices`` (opt-in, the simple_rl collect):
    per-game RNG streams. The k-th game drawn from ``fen_dole_queue`` is game
    ``doled_game_indices[k]`` of the caller's list and draws every random number
    from its own generator, seeded by (``game_rng_base``, that index), never from
    ``rng``. A replayed opening then plays the game it would have played in an
    uninterrupted call, up to floating-point differences of batched network
    outputs. Requires a finite call in which every game is a doled selfplay game.

    ``game_journal`` / ``forced_prefixes`` (opt-in, need per-game streams): the
    move journal of a killable caller and the replay of games that were in flight
    at a kill. See ``SelfplayState.game_journal``.

    ``deal_fn`` (opt-in, finite mode): drain. While it returns False no finished
    slot is refilled; the in-flight games finish and the call returns with the
    games completed so far (fewer than ``target_games``).

    ``carry`` (opt-in, finite mode, per-game streams; ``selfplay/carry.py``): the
    call starts with the unfinished games in ``carry.taken`` on its first boards
    and returns once ``target_games`` games have finished, with every board still
    occupied: those games are in ``carry.left``, for a later call to play on. The
    queue then holds ``target_games + games`` openings, the taken games' first, and
    every one of them is dealt.

    ``diff_focus_norm`` (opt-in, ``diff_focus_norm_shared``) is an already-built
    difficulty-scale estimator to ADOPT rather than build. The worker uses it to
    hand one instance to all ``--selfplay-threads`` calls, so the quantile
    warm-up is paid once per worker instead of once per thread (128 instances
    live => 131,072 plies of warm-up per restart). ``None`` builds a private
    estimator exactly as before.
    """
    # Direct callers (eval, scripts) reach here without the worker/driver
    # checks, so refuse knobs the single-engine route would silently ignore.
    validate_sf_budget_transport(
        sf_move_nodes=game.sf_move_nodes,
        sf_label_nodes_floor=game.sf_label_nodes_floor,
        sf_label_nodes_cap=game.sf_label_nodes_cap,
        sf_label_escalate_q_gap=game.sf_label_escalate_q_gap,
        pooled=isinstance(stockfish, StockfishPool),
    )
    validate_selfplay_syzygy(asdict(game))
    # Before any game: a rule_aware table set that cannot decide (a blind
    # directory, or a table without its DTZ half) would read
    # no_deciding_position under a "+rule_aware" stamp (#1616 review).
    require_rule_aware_tables(game)
    if game.syzygy_rescore_mode == RESCORE_MODE_RULE_AWARE:
        logging.getLogger(__name__).info(
            "syzygy_rescore_mode=rule_aware: result labels rescored from table set %r",
            rule_aware_rescore_path(game),
        )
    _require_compiled_search()
    if game.syzygy_outcome_mode == "rule50_match_v1":
        if on_game_provenance is None:
            raise ValueError("rule50_match_v1 requires on_game_provenance, including censored/zero-row attempts")
        if (stop_fn is not None and int(target_games) <= 0) or on_suspend is not None:
            raise ValueError("rule50_match_v1 requires finite play_batch without suspend/resume")
        if search.volatility_q_scale or search.volatility_fpu:
            raise ValueError("rule50_match_v1: volatility search knobs are not supported (the search that read them was removed)")
        from chess_anti_engine.selfplay.network_turn import _HAS_GUMBEL_C
        if not _HAS_GUMBEL_C:
            raise ValueError("rule50_match_v1 requires native Gumbel TB support")
        assert game.syzygy_path is not None
        validate_stockfish_contract(stockfish, game.syzygy_path)
    requested_batch = int(games)
    continuous = stop_fn is not None and int(target_games) <= 0
    if continuous and on_game_provenance is not None:
        raise ValueError("on_game_provenance requires finite play_batch mode")
    target = int(target_games) if int(target_games) > 0 else requested_batch
    batch_size = min(requested_batch, target)
    deals = target  # the games this call puts on its boards
    if carry is not None:
        require_carry_supported(
            carry, boards=requested_batch, game_rng_base=game_rng_base, finite=not continuous and stop_fn is None,
            tree_reuse=bool(search.gumbel_tree_reuse), stockfish_games=bool(game.doled_stockfish_one_in),
            resumable=game_journal is not None or bool(forced_prefixes) or deal_fn is not None)
        batch_size, deals = requested_batch, target + requested_batch
    slot_factor = float(slot_oversubscribe)
    if not math.isfinite(slot_factor) or slot_factor < 1.0:
        raise ValueError(
            f"slot_oversubscribe must be finite and >= 1.0, got {slot_oversubscribe!r}"
        )
    if continuous:
        batch_size = max(batch_size, math.ceil(requested_batch * slot_factor))
    if batch_size <= 0:
        raise ValueError("play_batch requires at least one game")

    # Apply the gated repetition-plane fix (process-global in the C encoders)
    # to match the configured value before any encoding happens this batch.
    # boards_discarded: this runs before SelfplayState.create, i.e. before any
    # CBoard of this batch exists, and the previous batch's boards died with its
    # state — so nothing pushed under an older flag value can survive here.
    rep_fix.apply(bool(game.history_rep_fix), boards_discarded=True)

    state = SelfplayState.create(
        model=model,
        device=device,
        rng=rng,
        stockfish=stockfish,
        evaluator=evaluator,
        batch_size=batch_size,
        continuous=continuous,
        target=deals,
        opponent=opponent,
        temp=temp,
        search=search,
        opening=opening,
        diff_focus=diff_focus,
        game=game,
        fen_dole_queue=fen_dole_queue,
        fen_sf_refute_queue=fen_sf_refute_queue,
        diff_focus_norm=diff_focus_norm,
        game_rng_base=game_rng_base,
        doled_game_indices=doled_game_indices,
        game_journal=game_journal,
        forced_prefixes=forced_prefixes,
        deal_fn=deal_fn,
        curriculum_stockfish=curriculum_stockfish,
    )

    strict_contract = (
        game.syzygy_outcome_mode, game.syzygy_path, game.stockfish_syzygy_path,
        game.syzygy_in_search, game.syzygy_adjudicate,
        game.syzygy_adjudicate_fraction, game.syzygy_rescore_policy,
    )
    stop_after = None if carry is None else target
    try:
        if carry is not None:
            for i, saved in enumerate(carry.taken):
                restore_game(state, i, saved)
        game_starts = (
            [capture_game_start(state, i, i) for i in range(batch_size)]
            if on_game_provenance is not None else None
        )

        # Hand the live state to the caller so it can apply live-safe reco changes
        # (selfplay_fraction, opponent regret, SF node budgets) by swapping the
        # config dataclasses in place — every consumer reads them fresh per
        # step/move/recycle, so no session restart is needed.
        if on_state_ready is not None:
            on_state_ready(state)

        all_samples: list[ReplaySample] = []
        if not retain_samples and on_game_complete is None:
            raise ValueError("retain_samples=False needs on_game_complete: the rows would be lost")
        released_rows: list[int] | None = None if retain_samples else [0]

        # At worst only one slot can act per scheduling step. Charge a ply
        # (including SF submission) or finalization, with a separate wait path
        # so the engine's reply deadline governs SF waits.
        max_steps = 2**62 if continuous else 1 + int(deals) * (int(game.max_plies) + 1)
        steps = 0
        t_net = 0.0
        t_sf = 0.0

        if carry is not None:  # the games the previous call saw end in the step it stopped at
            _finalize_completed_slots(
                state, all_samples=all_samples, on_game_complete=on_game_complete,
                on_game_provenance=on_game_provenance, game_starts=game_starts, released_rows=released_rows,
                batch_size=batch_size, continuous=False, target=deals, stop_after=stop_after)

        while steps < max_steps:
            if stop_after is not None and state.games_completed >= stop_after:
                break
            if on_step is not None:
                t0 = time.perf_counter()
                on_step()
                if on_timing is not None:
                    on_timing("check_model", time.perf_counter() - t0)
            if stop_fn is not None and stop_fn():
                # Continuous scheduling may have deferred a completed game while
                # its label was still running. Preserve those finished games at a
                # true teardown; only genuinely in-flight boards remain abandoned.
                t0 = time.perf_counter()
                if state.pending_sf_labels:
                    poll_async_sf_labels(state)
                _finalize_completed_slots(
                    state,
                    all_samples=all_samples,
                    on_game_complete=on_game_complete,
                    on_game_provenance=on_game_provenance, game_starts=game_starts,
                    released_rows=released_rows,
                    batch_size=batch_size,
                    continuous=continuous,
                    target=target,
                    defer_pending_labels=False,
                    # Teardown: finalize, never re-open. A slot recycled here pops a
                    # doled / SF-refute seed that suspend then skips as empty, so the
                    # seed would leave the queue without ever being played.
                    recycle=False,
                )
                if on_timing is not None:
                    on_timing("finalize", time.perf_counter() - t0)
                # Whatever is still in flight here is what a teardown historically
                # threw away — the games, their plies, and above all the ~698k-node
                # SF labels already bought for them. The hook gets its chance after
                # the finished games are finalized, so it only ever sees genuinely
                # in-flight boards.
                if on_suspend is not None:
                    t0 = time.perf_counter()
                    on_suspend(state)
                    if on_timing is not None:
                        on_timing("suspend_inflight", time.perf_counter() - t0)
                break

            if pause_fn is not None and pause_fn():
                t0 = time.perf_counter()
                while pause_fn() and not (stop_fn is not None and stop_fn()):
                    if on_step is not None:
                        on_step()
                    time.sleep(0.25)
                if on_timing is not None:
                    on_timing("pause_hold", time.perf_counter() - t0)
                continue  # re-check stop_fn before scheduling any work

            if state.pending_sf_labels:
                t0 = time.perf_counter()
                poll_async_sf_labels(state)
                if on_timing is not None:
                    on_timing("sf_label_poll", time.perf_counter() - t0)

            if state.pending_sf_moves:
                t0 = time.perf_counter()
                if game.doled_stockfish_one_in:
                    # Admit the whole SF turn before the next network batch.
                    # CPU reply order must not change batch shape or deal order.
                    _, waiting = wait(tuple(state.pending_sf_moves.values()),
                                      timeout=0.05 if on_step is not None else 0.25)
                    if waiting:
                        # Surface failures even while another engine is busy.
                        for future in state.pending_sf_moves.values():
                            if future.done():
                                future.result()
                        if on_timing is not None:
                            on_timing("sf_block_starved", time.perf_counter() - t0)
                        continue
                finish_pending_curriculum_moves(state, block=False)
                if on_timing is not None:
                    on_timing("sf_finish_curriculum", time.perf_counter() - t0)

            if game.syzygy_outcome_mode == "rule50_match_v1":
                if any(state.resumed_from_disk):
                    raise ValueError("strict TB selfplay cannot adopt resumed games")
                current = state.game
                if strict_contract != (
                    current.syzygy_outcome_mode, current.syzygy_path, current.stockfish_syzygy_path,
                    current.syzygy_in_search, current.syzygy_adjudicate,
                    current.syzygy_adjudicate_fraction, current.syzygy_rescore_policy,
                ):
                    raise ValueError("strict TB session settings require a new finite call")

            # Tablebase adjudication before classify_active_slots. Any TB-eligible
            # game gets marked done; classify then skips it and finalize uses the
            # stashed TB result. Runs at most once per game (state.tb_result_arr
            # is the idempotency key).
            # state.game (not closed-over session-start ``game``) — matches recycle.
            if state.tb_probe is not None and state.game.syzygy_adjudicate:
                t0 = time.perf_counter()
                _tb_adjudicate_active_games(state)
                if on_timing is not None:
                    on_timing("tb_adjudicate", time.perf_counter() - t0)

            t0 = time.perf_counter()
            net_idxs, sp_opp_idxs, cur_opp_idxs, all_done = state.classify_active_slots()
            # Finish recovered requests before this game's next net/SF turn. This
            # bounds recovery admission and keeps its backlog from crowding out a
            # newly-created label. Other slots continue while the pool works.
            recovering = {
                p.slot for p in state.pending_sf_labels if getattr(p, "resumed", False)
                and p.record in state.samples_per_game[p.slot]
            }
            net_idxs = [i for i in net_idxs if i not in recovering]
            sp_opp_idxs = [i for i in sp_opp_idxs if i not in recovering]
            cur_opp_idxs = [i for i in cur_opp_idxs if i not in recovering]
            next_labels = len(net_idxs) + len(sp_opp_idxs) + len(cur_opp_idxs)
            if recovering and len(state.pending_sf_labels) + next_labels > state.batch_size * 8:
                # Reserve admission for the entire next turn, including other
                # games. Near-full recovery must not crowd out their new rows.
                net_idxs, sp_opp_idxs, cur_opp_idxs = [], [], []
            classified_count = len(net_idxs) + len(sp_opp_idxs) + len(cur_opp_idxs)
            if state.pending_sf_moves:
                # Pending moves originate in cur_opp_idxs, and their boards do not
                # advance into another partition until the future is removed.
                cur_opp_idxs = [idx for idx in cur_opp_idxs if idx not in state.pending_sf_moves]
            if on_timing is not None:
                pending_excluded = (
                    classified_count - len(net_idxs) - len(sp_opp_idxs) - len(cur_opp_idxs)
                )
                runnable_count = len(net_idxs) + len(sp_opp_idxs) + len(cur_opp_idxs)
                on_timing("classify", time.perf_counter() - t0)
                on_timing("slot_observations", 1.0)
                on_timing("runnable_net_sum", float(len(net_idxs)))
                on_timing("runnable_sp_opp_sum", float(len(sp_opp_idxs)))
                on_timing("runnable_cur_opp_sum", float(len(cur_opp_idxs)))
                on_timing(
                    "sf_pending_excluded_sum",
                    float(pending_excluded),
                )
                if pending_excluded > 0 and runnable_count > 0:
                    on_timing("sf_pending_with_runnable_steps", 1.0)
                on_timing(
                    "games_in_flight_sum",
                    float(max(0, state.games_started - state.games_completed)),
                )
            if all_done:
                break
            if (
                not net_idxs
                and not sp_opp_idxs
                and not cur_opp_idxs
                and (state.pending_sf_moves or state.pending_sf_labels)
            ):
                t0 = time.perf_counter()
                _wait_for_starved_sf(state, control_poll=on_step is not None)
                if on_timing is not None:
                    on_timing("sf_block_starved", time.perf_counter() - t0)
                t0 = time.perf_counter()
                if state.pending_sf_labels:
                    poll_async_sf_labels(state)
                _finalize_completed_slots(
                    state, all_samples=all_samples,
                    on_game_complete=on_game_complete,
                    on_game_provenance=on_game_provenance, game_starts=game_starts,
                    released_rows=released_rows,
                    batch_size=batch_size, continuous=continuous, target=deals,
                    defer_pending_labels=continuous, stop_after=stop_after,
                )
                if on_timing is not None:
                    on_timing("finalize", time.perf_counter() - t0)
                continue

            steps += 1
            net_dt, sf_dt = _run_step(
                state, net_idxs=net_idxs, sp_opp_idxs=sp_opp_idxs,
                cur_opp_idxs=cur_opp_idxs, stockfish=stockfish,
                on_timing=on_timing, witness_stop_fn=stop_fn,
            )
            t_net += net_dt
            t_sf += sf_dt

            t0 = time.perf_counter()
            if state.pending_sf_labels:
                poll_async_sf_labels(state)
            _finalize_completed_slots(
                state, all_samples=all_samples,
                on_game_complete=on_game_complete,
                on_game_provenance=on_game_provenance, game_starts=game_starts,
                released_rows=released_rows,
                batch_size=batch_size, continuous=continuous, target=deals,
                defer_pending_labels=continuous, stop_after=stop_after,
            )
            if on_timing is not None:
                on_timing("finalize", time.perf_counter() - t0)

            # Reset tree when it grows unbounded. Live root_ids can't be preserved
            # across reset, but the next ply's MCTS root-init rebuilds them with no
            # algorithmic loss — only the few-ply tree-reuse window vanishes.
            # Without this, continuous selfplay leaks tree nodes for the lifetime
            # of the worker (the prior `all(rid < 0)` guard never fired with
            # >1 slot since at least one root_id stays >= 0 at all times).
            if (
                state.mcts_tree is not None
                and state.mcts_tree.node_count() > _TREE_RESET_NODES
            ):
                t0 = time.perf_counter()
                _reset_search_tree(state.mcts_tree)
                for _i in range(len(state.root_ids)):
                    state.root_ids[_i] = -1
                if on_timing is not None:
                    on_timing("tree_reset", time.perf_counter() - t0)

        if carry is not None:
            carry.left[:] = [save_game(state, i) for i in range(batch_size)]
        logging.getLogger("chess_anti_engine.worker").info(
            "play_batch timing: net=%.1fs sf=%.1fs (net %.0f%%, sf %.0f%%)",
            t_net, t_sf,
            t_net / max(0.001, t_net + t_sf) * 100,
            t_sf / max(0.001, t_net + t_sf) * 100,
        )
        if continuous:
            # Games still holding a slot when the session tears down. With the
            # pause hold this is only paid at REAL teardowns (restart-keyed reco
            # change, task/trial reassignment, shutdown), not every iteration.
            #
            # ⚑ THIS IS NOT THE WASTE. It was called `in_flight_abandoned` until
            # in-flight resume landed (selfplay/resume.py), and the name asserted a
            # fate play_batch cannot see: suspension happens in the CALLER, after
            # this line, so these games may be persisted and restored next session.
            # The 2026-07-30 teardown logged `in_flight_abandoned=24` beside
            # `suspended games=20` for the same games. Discarded compute is
            # `in_flight_at_exit` MINUS the resume line's `suspended`, plus
            # whatever the next session's `resumed` fails to restore -- read
            # `selfplay resume: suspended games=` and `selfplay resume totals`
            # next to this line, never this line alone.
            #
            # Renamed outright rather than aliased: the token feeds no metric
            # series, no CSV column and no test -- only these logs -- so there is
            # no record for a second counter to protect. Logs written BEFORE the
            # rename still carry the old token; grep both when spanning it.
            _in_flight = max(0, int(state.games_started) - int(state.games_completed))
            logging.getLogger("chess_anti_engine.worker").info(
                "play_batch exit: completed=%d started=%d in_flight_at_exit=%d"
                " (persisted-or-abandoned; see 'selfplay resume: suspended games=')",
                int(state.games_completed), int(state.games_started), _in_flight,
            )
        sf_nodes = int(getattr(stockfish, "nodes", 0) or 0)
        return all_samples, state.stats.to_batch_stats(
            games=state.games_completed,
            positions=len(all_samples) + (released_rows[0] if released_rows is not None else 0),
            sf_nodes=sf_nodes if sf_nodes > 0 else None,
        )
    finally:
        if game.syzygy_outcome_mode == "rule50_match_v1":
            state.close_tablebase()
