"""Finalize a completed game into ``ReplaySample`` objects + stats updates.

``finalize_game`` is the orchestrator; the underscore-prefixed helpers
break it into stages: terminal-result resolution, optional syzygy rescore,
volatility / SF-delta-6 computation, aggregate-stats update, and per-game
``ReplaySample`` build (which writes per-head legal masks + is_selfplay
tagging on each row).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, cast

import chess
import numpy as np

from chess_anti_engine.moves import (
    FULL_TO_COMPACT_POLICY,
    POLICY_SIZE,
    drain_decode_fallback_count,
    move_to_index_for_encoding,
    policy_index_for_encoding,
    policy_mask_to_encoding,
    policy_size_for_encoding,
    policy_vector_to_encoding,
)
from chess_anti_engine.encoding._lc0_ext import (
    CBoard,
    prepare_sf_multipv as _prepare_sf_multipv_c,  # pyright: ignore[reportAttributeAccessIssue]
)
from chess_anti_engine.replay.buffer import ReplaySample
from chess_anti_engine.selfplay.blindspot_harvest import (
    HarvestConfig,
    run_harvest as run_blindspot_harvest,
)
from chess_anti_engine.selfplay.game import _result_to_wdl
from chess_anti_engine.selfplay.strict_tb import full_history_board
from chess_anti_engine.utils.claimable_outcome import result_for_rule
from chess_anti_engine.utils.short_value import (
    GAP_NO_RECORD,
    GAP_STOCKFISH_PLY,
    GAP_TWO_RECORDS,
    parse_short_value_horizons,
    short_value_targets,
)
from chess_anti_engine.selfplay.provenance import (
    GameProvenance,
    GameStartProvenance,
    NetRecordProvenance,
    TerminalResolution,
)
from chess_anti_engine.selfplay.state import (
    CompletedGameBatch,
    SelfplayState,
    _NetRecord,
)
from chess_anti_engine.selfplay.stockfish_turn import (
    flip_wdl_pov,
    flush_async_sf_labels_for_records,
)
from chess_anti_engine.selfplay.seed_manifest import opening_source_code, resolve_seed_ids
from chess_anti_engine.selfplay.temperature import apply_policy_temperature
from chess_anti_engine.replay.shard import SF_CP_SENTINEL, SF_MULTIPV_PAD_ROW, SF_MULTIPV_RAW_MAX
from chess_anti_engine.stockfish.wdl import mate_to_effective_cp
from chess_anti_engine.stockfish.pool import StockfishPool
from chess_anti_engine.stockfish.uci import StockfishResult
from chess_anti_engine.tablebase import (
    RESCORE_MODE_RULE_AWARE,
    RuleAwareRescore,
    is_tb_eligible,
    probe_best_move,
    rescore_game_rule_aware,
    rescore_game_samples,
    rule_aware_rescore_path,
)
from chess_anti_engine.train.constants import SF_OWN_REGRET_CAP_CP
from chess_anti_engine.train.targets import categorical_target_value, hlgauss_target

_LOG = logging.getLogger("chess_anti_engine.selfplay")

# `SF_OWN_REGRET_CAP_CP` -- the cp cap the per-move SF regret vector below is
# normalized by -- is IMPORTED, not defined here, since `train/losses.py` reads
# it too and must not import the selfplay package (C extension). The name stays
# bound in this module (and is used below), so every existing
# `finalize.SF_OWN_REGRET_CAP_CP` reader is unaffected; the definition and the
# reasoning live in train/constants.py.


@lru_cache(maxsize=24)
def _cached_ternary_hlgauss(value: float, num_bins: int, sigma: float) -> np.ndarray:
    """Read-only outcome kernel shared only as a source for per-row copies."""
    target = hlgauss_target(value, num_bins=num_bins, sigma=sigma)
    target.setflags(write=False)
    return target


def _finalization_hlgauss_target(value: float, *, num_bins: int, sigma: float) -> np.ndarray:
    value = float(value)
    if value in (-1.0, 0.0, 1.0):
        return _cached_ternary_hlgauss(value, int(num_bins), float(sigma)).copy()
    return hlgauss_target(value, num_bins=num_bins, sigma=sigma)


def _sf_terminal_result(
    *,
    turn_is_white: bool,
    sf_res: StockfishResult | None,
    adjudication_threshold: float,
) -> str:
    """Map SF's evaluation of a timed-out position to a result string."""
    if sf_res is None or sf_res.wdl is None:
        return "1/2-1/2"
    wdl_stm = sf_res.wdl
    wdl_white = (
        np.asarray(wdl_stm, dtype=np.float32) if turn_is_white
        else flip_wdl_pov(wdl_stm)
    )
    if float(wdl_white[0]) > float(adjudication_threshold):
        return "1-0"
    if float(wdl_white[2]) > float(adjudication_threshold):
        return "0-1"
    return "1/2-1/2"




def _compute_terminal_result(
    state: SelfplayState, cb: CBoard,
) -> tuple[str, bool, StockfishResult | None]:
    """Determine the final result string for a finalized slot.

    Returns ``(result, was_adjudicated, sf_res)``.  When the game ended
    naturally (checkmate/stalemate/threefold/fifty-move) the CBoard
    already reports a non-"*" result; otherwise we adjudicate with a
    high-nodes SF eval.  ``sf_res`` is returned so the caller can log the
    final-position WDL on max-ply games.
    """
    result = cb.result()
    if result != "*":
        return result, False, None

    sf_res: StockfishResult | None = None
    try:
        if isinstance(state.stockfish, StockfishPool):
            sf_res = state.stockfish.submit(
                cb.fen(), nodes=int(state.terminal_eval_nodes),
            ).result()
        else:
            sf_res = state.stockfish.search(
                cb.fen(), nodes=int(state.terminal_eval_nodes),
            )
    except (OSError, ValueError, RuntimeError):
        sf_res = None

    result = _sf_terminal_result(
        turn_is_white=bool(cb.turn),
        sf_res=sf_res,
        adjudication_threshold=float(state.game.timeout_adjudication_threshold),
    )
    return result, True, sf_res


def _rescore_with_syzygy(
    state: SelfplayState,
    i: int,
    b: chess.Board | None,
    records: list[_NetRecord],
    result: str,
    *,
    on_result: Callable[[str], None] | None = None,
    on_decision: Callable[[RuleAwareRescore], None] | None = None,
) -> tuple[str, dict[int, np.ndarray]]:
    """Apply syzygy-tablebase rescoring + per-sample policy overrides.

    Returns ``(result, tb_policy_overrides)``.  ``result`` may be
    overridden when the TB proves the outcome; ``tb_policy_overrides``
    is populated only when ``game.syzygy_rescore_policy`` is enabled.
    ``on_decision`` receives the :class:`RuleAwareRescore` when (and only
    when) ``syzygy_rescore_mode: rule_aware`` ran. ``b``: the game's final board
    with its moves; the strict route does not read it (None there).
    """
    strict_tb = getattr(state, "strict_tb", None)
    if strict_tb is not None:
        # Strict mode never rewrites a whole game's outcome using an earlier
        # theoretical position. Only policy targets may be corrected here.
        if not state.game.syzygy_rescore_policy:
            return result, {}
        assert state.starting_boards is not None
        replay = state.starting_boards[i].copy(stack=True)
        final = full_history_board(state, i)
        starting_len = len(replay.move_stack)
        records_at_ply: dict[int, int] = {}
        for t, record in enumerate(records):
            if int(record.ply_index) in records_at_ply:
                raise ValueError("duplicate strict policy record ply")
            records_at_ply[int(record.ply_index)] = t
        overrides: dict[int, np.ndarray] = {}
        drop_unread = bool(getattr(state.game, "drop_unread", False))
        keep_fast_plies = bool(getattr(state.game, "record_fast_ply_value", False))
        abstained = state.strict_tb_policy_abstained.setdefault(i, [])
        for move in final.move_stack[starting_len:]:
            t = records_at_ply.get(replay.ply())
            if t is not None:
                rec = records[t]
                if rec.move_offset != len(replay.move_stack) - starting_len or rec.pov_color != replay.turn:
                    raise ValueError("strict TB policy record/history/POV join mismatch")
                in_the_tables = chess.popcount(replay.occupied) <= 6 and not replay.castling_rights
                if drop_unread and not (in_the_tables and (rec.has_policy or keep_fast_plies)):
                    best = None  # policy_move has none outside the tables, and no row is built of the others
                    in_the_tables = False
                else:
                    best = strict_tb.policy_move(replay)
                if best is not None:
                    action = move_to_index_for_encoding(best, replay, policy_encoding=state.game.policy_encoding)
                    p = np.zeros(policy_size_for_encoding(state.game.policy_encoding), dtype=np.float32)
                    p[int(action)] = 1.0
                    overrides[t] = p
                elif in_the_tables:
                    abstained.append(replay.ply())
            replay.push(move)
        return result, overrides
    tb_policy_overrides: dict[int, np.ndarray] = {}
    rescore_path = rule_aware_rescore_path(state.game)
    if (rescore_path is None and not state.game.syzygy_path) or state.starting_boards is None:
        return result, tb_policy_overrides

    assert b is not None
    starting = state.starting_boards[i]
    move_stack = list(b.move_stack)
    # ``b`` was rebuilt via ``copy(stack=False)`` + replayed moves
    # (``SelfplayState.replay_board``), so ``b.move_stack`` holds only the
    # moves played since the opening.

    if rescore_path is not None:
        # Opt-in (#1596): keep a result the board ended by rule; otherwise the
        # EARLIEST position the shared 50-move rule decides sets it. Probes
        # `syzygy_rescore_path`, which may hold more men than the play tables.
        # Read under the game's own draw rule (#1604), as the terminal result
        # was; GameConfig keeps it "threefold" off the strict route, and
        # rule_aware is refused on that route.
        decision = rescore_game_rule_aware(
            starting, move_stack, result, rescore_path,
            draw_rule=state.game.draw_rule,
        )
        if on_decision is not None:
            on_decision(decision)
        if decision.reason == "tb_position" and on_result is not None:
            on_result(decision.result)
        result = decision.result
    elif state.game.syzygy_path:  # always true here (guard above); narrows for the type checker
        replay_board = starting.copy()
        replay_boards: list[chess.Board] = []
        for mv in move_stack:
            replay_board.push(mv)
            replay_boards.append(replay_board.copy())

        tb_result = rescore_game_samples(
            replay_boards, state.game.syzygy_path, state.game.syzygy_outcome_mode,
        )
        if tb_result is not None:
            result = tb_result
            if on_result is not None:
                on_result(tb_result)

    if not state.game.syzygy_path:
        return result, tb_policy_overrides  # policy overrides use the play tables
    if not state.game.syzygy_rescore_policy:
        return result, tb_policy_overrides

    # Map each record's absolute game ply to its position in the records list.
    # The replay walks every ply in ``move_stack`` (including forced-move plies
    # that the 1-legal shortcut in ``run_network_turn`` push but skip
    # recording), so a naive ``sample_idx`` counter would overshoot ``t``
    # by the number of skipped forced plies — stamping TB overrides from
    # K+P endgame positions onto the wrong records.
    # ⚑ FIRST record at a ply wins, matching `blindspot_harvest.pre_move_boards`
    # exactly. These two walkers key the same map off the same field over the
    # same replay, and this one used a dict comprehension (LAST wins) while that
    # one used `setdefault` (FIRST wins) — two different answers to one question,
    # which is a silent divergence rather than a design. Duplicates should not
    # occur (each ply produces at most one record), so this only bites on
    # already-corrupt input; when it does, both walkers now blame the same record.
    record_at_ply: dict[int, int] = {}
    for t, rec in enumerate(records):
        record_at_ply.setdefault(int(rec.ply_index), t)

    replay_board = starting.copy()
    for mv in move_stack:
        cur_ply = int(replay_board.ply())
        t = record_at_ply.get(cur_ply)
        if t is not None and is_tb_eligible(replay_board):
            best = probe_best_move(replay_board, state.game.syzygy_path)
            if best is not None:
                try:
                    a = int(move_to_index_for_encoding(
                        best,
                        replay_board,
                        policy_encoding=state.game.policy_encoding,
                    ))
                except (ValueError, KeyError):
                    a = -1
                if a >= 0:
                    p = np.zeros(
                        (policy_size_for_encoding(state.game.policy_encoding),),
                        dtype=np.float32,
                    )
                    p[a] = 1.0
                    tb_policy_overrides[t] = p
        replay_board.push(mv)

    return result, tb_policy_overrides


@dataclass
class _PerGameCounters:
    """Per-game counters emitted on the ``on_game_complete`` callback."""

    w: int = 0
    d: int = 0
    l: int = 0
    total_draw_games: int = 0
    selfplay_games: int = 0
    selfplay_adjudicated_games: int = 0
    selfplay_draw_games: int = 0
    curriculum_games: int = 0
    curriculum_adjudicated_games: int = 0
    curriculum_draw_games: int = 0
    outcome_stats: dict[str, int] | None = None


@dataclass(frozen=True)
class _DiffFocusGameStats:
    records: int = 0
    kept: int = 0
    keep_prob_sum: float = 0.0
    keep_limited: int = 0
    sample_weight_sum: float = 0.0
    sample_weight_limited: int = 0
    priority_sum: float = 0.0
    priority_sq_sum: float = 0.0
    priority_min: float = 0.0
    priority_max: float = 0.0


@dataclass(frozen=True)
class _GumbelPolicyGameStats:
    records: int = 0
    top_prob_sum: float = 0.0
    action_prob_sum: float = 0.0
    entropy_sum: float = 0.0
    eff_moves_sum: float = 0.0
    candidate_mass_sum: float = 0.0
    non_candidate_top_prob_sum: float = 0.0
    argmax_is_candidate_sum: int = 0
    argmax_is_action_sum: int = 0
    legal_count_sum: int = 0
    candidate_count_sum: int = 0


_OPENING_SOURCES = {
    "book1", "book2", "random", "start",
    "fenlist", "fenlist_backed",
    # SF-refute channel (PR #209): keep fenlist* prefix for PID exclusion.
    "fenlist_sf_refute", "fenlist_sf_refute_backed",
}


def _opening_source_for_stats(state: SelfplayState, i: int) -> str:
    try:
        source = str(state.opening_source_arr[i])
    except (AttributeError, IndexError):
        return "unknown"
    if source in _OPENING_SOURCES:
        return source
    # Forward-compat: any fenlist* source stays greppable / PID-excluded.
    if source.startswith("fenlist"):
        return source
    return "unknown"


def _inc_outcome(stats: dict[str, int], key: str, amount: int = 1) -> None:
    stats[str(key)] = int(stats.get(str(key), 0)) + int(amount)


# "Materially moved" threshold for escalated SF labels, in the harvester's q
# units (q = wdl[W] - wdl[L] in [-1, 1]): the deciding telemetry for the
# sf_label_escalate_* bet is how often the deep re-search actually changes the
# label, not just how often it fires.
_LABEL_ESCALATION_MOVED_Q: float = 0.2


def _count_label_escalations(records: list[_NetRecord]) -> tuple[int, int]:
    """(escalated, materially-moved) SF-label counts for one game's records.

    A record was escalated when the deep re-query replaced its label —
    stockfish_turn preserves the shallow label as ``sf_wdl_original``. It
    "moved" when |escalated q − original q| >= _LABEL_ESCALATION_MOVED_Q.
    Default-off no-op: with escalation disabled no record ever carries
    ``sf_wdl_original``, so this returns (0, 0) and no outcome key appears.
    """
    escalated = 0
    moved = 0
    for rec in records:
        orig = getattr(rec, "sf_wdl_original", None)
        if orig is None:
            continue
        escalated += 1
        cur = getattr(rec, "sf_wdl", None)
        if cur is None:
            continue
        q_orig = float(orig[0]) - float(orig[2])
        q_cur = float(cur[0]) - float(cur[2])
        if abs(q_cur - q_orig) >= _LABEL_ESCALATION_MOVED_Q:
            moved += 1
    return escalated, moved


def _merge_outcome_stats(dst: dict[str, int], src: dict[str, int]) -> None:
    for key, val in src.items():
        _inc_outcome(dst, str(key), int(val))


def _note_zero_row_game(state: SelfplayState, counters: _PerGameCounters) -> None:
    """Mark a finalized game that kept no row with ``zero_row_*`` outcome keys.

    ⚑ Such a game still emits its ``CompletedGameBatch`` -- with no samples --
    because that batch is the ONLY channel by which its W/D/L reaches the
    shard meta -> ingest ``matching_w/d/l`` -> PID sample (#1597,
    owner-approved: the dropped games were the shortest, decisive ones, so the
    controller read a rosier win rate). The worker buffer folds a rows-free
    batch's counters into the next flushed shard. The keys say how many of a
    shard's games are such games; ``zero_row_pid_*`` are exactly the ones
    ``state.stats.w/d/l`` counted.
    """
    keys: dict[str, int] = {"zero_row_games": 1}
    if counters.curriculum_games:
        keys["zero_row_curriculum_games"] = 1
    for flag, outcome in ((counters.w, "w"), (counters.d, "d"), (counters.l, "l")):
        if flag:
            keys[f"zero_row_pid_{outcome}"] = 1
    _merge_outcome_stats(state.stats.outcome_stats, keys)
    if counters.outcome_stats is not None:
        _merge_outcome_stats(counters.outcome_stats, keys)


def _compute_diff_focus_game_stats(
    records: list[_NetRecord],
    samples: list[ReplaySample],
) -> _DiffFocusGameStats:
    eligible = [rec for rec in records if bool(rec.has_policy)]
    n = len(eligible)
    if n <= 0:
        return _DiffFocusGameStats()

    keep_sum = 0.0
    keep_limited = 0
    weight_sum = 0.0
    weight_limited = 0
    priority_sum = 0.0
    priority_sq_sum = 0.0
    priority_min = float("inf")
    priority_max = float("-inf")

    for rec in eligible:
        keep_prob = float(rec.keep_prob)
        sample_weight = float(rec.sample_weight)
        priority = float(rec.priority)
        keep_sum += keep_prob
        weight_sum += sample_weight
        keep_limited += 1 if keep_prob < 1.0 else 0
        weight_limited += 1 if sample_weight < 1.0 else 0
        priority_sum += priority
        priority_sq_sum += priority * priority
        priority_min = min(priority_min, priority)
        priority_max = max(priority_max, priority)

    return _DiffFocusGameStats(
        records=n,
        # Count only policy-bearing samples: with record_fast_ply_value the
        # samples list also carries value-only fast rows (has_policy=0), which
        # are not in the diff-focus-eligible denominator above — counting them
        # would report keep rates > 1.0 and corrupt the replay-filter telemetry.
        kept=sum(1 for s in samples if bool(s.has_policy)),
        keep_prob_sum=keep_sum,
        keep_limited=keep_limited,
        sample_weight_sum=weight_sum,
        sample_weight_limited=weight_limited,
        priority_sum=priority_sum,
        priority_sq_sum=priority_sq_sum,
        priority_min=priority_min,
        priority_max=priority_max,
    )


def _compute_gumbel_policy_game_stats(records: list[_NetRecord]) -> _GumbelPolicyGameStats:
    n = 0
    top_prob_sum = 0.0
    action_prob_sum = 0.0
    entropy_sum = 0.0
    eff_moves_sum = 0.0
    candidate_mass_sum = 0.0
    non_candidate_top_prob_sum = 0.0
    argmax_is_candidate_sum = 0
    argmax_is_action_sum = 0
    legal_count_sum = 0
    candidate_count_sum = 0

    for rec in records:
        if not bool(rec.has_policy):
            continue
        diag = rec.gumbel_policy_diag
        if not diag:
            continue
        n += 1
        top_prob_sum += float(diag.get("top_prob", 0.0))
        action_prob_sum += float(diag.get("action_prob", 0.0))
        entropy_sum += float(diag.get("entropy", 0.0))
        eff_moves_sum += float(diag.get("eff_moves", 0.0))
        candidate_mass_sum += float(diag.get("candidate_mass", 0.0))
        non_candidate_top_prob_sum += float(diag.get("non_candidate_top_prob", 0.0))
        argmax_is_candidate_sum += int(float(diag.get("argmax_is_candidate", 0.0)) > 0.5)
        argmax_is_action_sum += int(float(diag.get("argmax_is_action", 0.0)) > 0.5)
        legal_count_sum += round(float(diag.get("legal_count", 0.0)))
        candidate_count_sum += round(float(diag.get("candidate_count", 0.0)))

    return _GumbelPolicyGameStats(
        records=n,
        top_prob_sum=top_prob_sum,
        action_prob_sum=action_prob_sum,
        entropy_sum=entropy_sum,
        eff_moves_sum=eff_moves_sum,
        candidate_mass_sum=candidate_mass_sum,
        non_candidate_top_prob_sum=non_candidate_top_prob_sum,
        argmax_is_candidate_sum=argmax_is_candidate_sum,
        argmax_is_action_sum=argmax_is_action_sum,
        legal_count_sum=legal_count_sum,
        candidate_count_sum=candidate_count_sum,
    )


def _update_gumbel_policy_stats(state: SelfplayState, stats: _GumbelPolicyGameStats) -> None:
    if stats.records <= 0:
        return
    state.stats.gumbel_policy_diag_n += int(stats.records)
    state.stats.gumbel_policy_top_prob_sum += float(stats.top_prob_sum)
    state.stats.gumbel_policy_action_prob_sum += float(stats.action_prob_sum)
    state.stats.gumbel_policy_entropy_sum += float(stats.entropy_sum)
    state.stats.gumbel_policy_eff_moves_sum += float(stats.eff_moves_sum)
    state.stats.gumbel_policy_candidate_mass_sum += float(stats.candidate_mass_sum)
    state.stats.gumbel_policy_non_candidate_top_prob_sum += float(
        stats.non_candidate_top_prob_sum,
    )
    state.stats.gumbel_policy_argmax_is_candidate_sum += int(stats.argmax_is_candidate_sum)
    state.stats.gumbel_policy_argmax_is_action_sum += int(stats.argmax_is_action_sum)
    state.stats.gumbel_policy_legal_count_sum += int(stats.legal_count_sum)
    state.stats.gumbel_policy_candidate_count_sum += int(stats.candidate_count_sum)


def _update_diff_focus_stats(state: SelfplayState, stats: _DiffFocusGameStats) -> None:
    if stats.records <= 0:
        return
    old_n = int(state.stats.diff_focus_records)
    state.stats.diff_focus_records += int(stats.records)
    state.stats.diff_focus_kept += int(stats.kept)
    state.stats.diff_focus_keep_prob_sum += float(stats.keep_prob_sum)
    state.stats.diff_focus_keep_limited += int(stats.keep_limited)
    state.stats.diff_focus_sample_weight_sum += float(stats.sample_weight_sum)
    state.stats.diff_focus_sample_weight_limited += int(stats.sample_weight_limited)
    state.stats.diff_focus_priority_sum += float(stats.priority_sum)
    state.stats.diff_focus_priority_sq_sum += float(stats.priority_sq_sum)
    if old_n <= 0:
        state.stats.diff_focus_priority_min = float(stats.priority_min)
        state.stats.diff_focus_priority_max = float(stats.priority_max)
    else:
        state.stats.diff_focus_priority_min = min(
            float(state.stats.diff_focus_priority_min), float(stats.priority_min),
        )
        state.stats.diff_focus_priority_max = max(
            float(state.stats.diff_focus_priority_max), float(stats.priority_max),
        )


def _update_aggregate_stats(
    state: SelfplayState,
    i: int,
    *,
    result: str,
    was_adjudicated: bool,
    game_plies: int,
) -> _PerGameCounters:
    """Fold one game's outcome into ``state.stats``; return its counters."""
    c = _PerGameCounters(outcome_stats={})
    is_sp = bool(state.selfplay_arr[i])
    source = _opening_source_for_stats(state, i)
    assert c.outcome_stats is not None
    outcome_stats = c.outcome_stats
    _inc_outcome(outcome_stats, f"opening_{source}_games")
    # The observable half of in-flight resume (selfplay/resume.py): a game that
    # was suspended at a session teardown and then actually reached a shard.
    # Without this the feature could only be argued for from a log line; with
    # it, `resumed_inflight_games` in result.json's outcome_stats is the proof.
    resumed = getattr(state, "resumed_from_disk", ())
    if i < len(resumed) and resumed[i]:
        _inc_outcome(outcome_stats, "resumed_inflight_games")
    # ...and the OTHER half: games that were persisted but could not be brought
    # back (`resume_discarded_games`). A discard happens at session start with
    # no game of its own to be counted against, so resume parks it on the state
    # and the first finalized game carries it out on the same path the success
    # takes. Drained, not copied: it must be counted exactly once.
    pending = getattr(state, "pending_outcome_stats", None)
    if pending:
        _merge_outcome_stats(outcome_stats, dict(pending))
        pending.clear()
    # Action ids that named no legal move and were silently replaced with the
    # first legal one (`moves/encode.index_to_move_fast`). PROCESS-wide since
    # the last finalized game, not this game's own count — concurrent games in
    # one worker share the counter and the shard sums them regardless. It rides
    # the same path the resume counters do, so a substitution is a number in
    # result.json rather than a stderr line nobody diffs; a counter no
    # production path reads would be the same defect it exists to expose.
    decode_fallbacks = drain_decode_fallback_count()
    if decode_fallbacks:
        _inc_outcome(outcome_stats, "action_decode_fallbacks", decode_fallbacks)
    if source.startswith("fenlist"):
        # Blind-spot FEN seeds are otherwise invisible in result.json (the
        # per-source outcome_stats aren't plumbed through the ingest-time
        # `matching_*` counters). Log each finalized seed so its volume/type is
        # greppable in worker logs: curriculum seeds are starved at high SF
        # nodes, so `type=selfplay` counts are the ones actually injecting the
        # SF-labelled blind-spot value data.
        _LOG.info(
            "fenlist seed finalized: type=%s result=%s plies=%d",
            "selfplay" if is_sp else "curriculum", result, int(game_plies),
        )

    if is_sp:
        state.stats.selfplay_games += 1
        c.selfplay_games = 1
        _inc_outcome(outcome_stats, f"selfplay_{source}_games")
        if was_adjudicated:
            state.stats.selfplay_adjudicated_games += 1
            c.selfplay_adjudicated_games = 1
        if source.startswith("fenlist") and state.starting_boards is not None:
            # Outcome from the perspective of the side to move at the seed,
            # keyed by source so the two seed kinds never mix (their health
            # semantics are OPPOSITE):
            #   selfplay_fenlist_stm_*        — seed = deep-SF-confirmed LOST
            #     position; healthy training keeps stm_l dominant, frequent
            #     stm draws/wins mean the game-outcome component of the WDL
            #     blend is re-teaching "this position was fine after all".
            #   selfplay_fenlist_backed_stm_* — seed = the HOLDABLE decision
            #     point before the blunder (gate blame-backup); stm draws/
            #     wins are the avoidance signal, i.e. the GOAL.
            # Telemetry only: selfplay games never enter the PID winrate
            # sample (state.stats.w/d/l).
            seed_stm_white = state.starting_boards[i].turn == chess.WHITE
            if result == "1/2-1/2":
                stm_outcome = "d"
            elif (result == "1-0" and seed_stm_white) or (
                result == "0-1" and not seed_stm_white
            ):
                stm_outcome = "w"
            else:
                stm_outcome = "l"
            _inc_outcome(outcome_stats, f"selfplay_{source}_stm_{stm_outcome}")
    else:
        state.stats.curriculum_games += 1
        c.curriculum_games = 1
        if was_adjudicated:
            state.stats.curriculum_adjudicated_games += 1
            c.curriculum_adjudicated_games = 1

    if result == "1/2-1/2":
        state.stats.total_draw_games += 1
        c.total_draw_games = 1
        _inc_outcome(outcome_stats, f"opening_{source}_draws")
        if is_sp:
            state.stats.selfplay_draw_games += 1
            c.selfplay_draw_games = 1
            _inc_outcome(outcome_stats, f"selfplay_{source}_draws")
        else:
            state.stats.curriculum_draw_games += 1
            c.curriculum_draw_games = 1

    if not is_sp:
        net_col = state.net_color(i)
        side = "net_white" if net_col == chess.WHITE else "net_black"
        if result == "1/2-1/2":
            outcome = "d"
        elif (result == "1-0" and net_col == chess.WHITE) or (
            result == "0-1" and net_col == chess.BLACK
        ):
            outcome = "w"
        else:
            outcome = "l"
        # Blind-spot FEN seeds force the net onto the historically-losing seat, so
        # they are systematic losses. They MUST NOT enter the PID winrate sample
        # (state.stats.w/d/l is reported to the controller, which would otherwise
        # ease SF across the whole batch) — exclude them exactly like selfplay
        # games, but still record per-source telemetry so seed performance is
        # visible via the curriculum_fenlist_* outcome keys.
        count_in_pid = not source.startswith("fenlist")
        if count_in_pid:
            if outcome == "d":
                state.stats.d += 1
                c.d = 1
            elif outcome == "w":
                state.stats.w += 1
                c.w = 1
            else:
                state.stats.l += 1
                c.l = 1
        _inc_outcome(outcome_stats, f"curriculum_{side}_{outcome}")
        _inc_outcome(outcome_stats, f"curriculum_{source}_{outcome}")
        _inc_outcome(outcome_stats, f"curriculum_{source}_{side}_{outcome}")

        if count_in_pid:
            if c.w:
                state.stats.plies_win += game_plies
            elif c.d:
                state.stats.plies_draw += game_plies
            elif c.l:
                state.stats.plies_loss += game_plies

    # sf_label_escalate_* telemetry: fires only when escalation replaced a
    # label this game (keys stay ABSENT with the flag off — see
    # _count_label_escalations), and rides the normal outcome_stats plumbing
    # (state.stats + CompletedGameBatch -> shard meta -> result.json).
    game_records = getattr(state, "samples_per_game", None)
    n_escalated, n_moved = (
        _count_label_escalations(game_records[i]) if game_records is not None else (0, 0)
    )
    if n_escalated:
        _inc_outcome(outcome_stats, "sf_label_escalated", n_escalated)
    if n_moved:
        _inc_outcome(outcome_stats, "sf_label_escalated_moved", n_moved)

    _merge_outcome_stats(state.stats.outcome_stats, outcome_stats)
    return c


def _compute_volatility_and_sf_delta(
    state: SelfplayState,
    records: list[_NetRecord],
    ply_to_index: dict[int, int],
) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
    """Compute per-sample volatility targets + log SF eval delta6.

    Single pass over ``records``.  Updates ``state.stats.sf_d6_sum`` and
    ``state.stats.sf_d6_n`` as a side-effect.
    """
    n = len(records)
    vol_targets: list[np.ndarray | None] = [None] * n
    sf_vol_targets: list[np.ndarray | None] = [None] * n
    use_search = state.volatility_source == "search"

    for t in range(n):
        th = ply_to_index.get(int(records[t].ply_index) + 6)
        if th is None:
            continue
        if use_search:
            w0 = records[t].search_wdl_est
            w6 = records[th].search_wdl_est
        else:
            w0 = records[t].net_wdl_est
            w6 = records[th].net_wdl_est
        vol_targets[t] = np.abs(w6 - w0).astype(np.float32, copy=False)

        sf0 = records[t].sf_wdl
        sf6 = records[th].sf_wdl
        if (sf0 is not None) and (sf6 is not None):
            sf_vol_targets[t] = np.abs(sf6 - sf0).astype(np.float32, copy=False)
            wr0 = float(sf0[0]) + 0.5 * float(sf0[1])
            wr6 = float(sf6[0]) + 0.5 * float(sf6[1])
            state.stats.sf_d6_sum += abs(wr6 - wr0)
            state.stats.sf_d6_n += 1

    return vol_targets, sf_vol_targets


@dataclass(frozen=True, slots=True)
class _SfRegretSuffix:
    total: float
    d95: float
    d98: float
    max_single: float
    h4: float
    h6: float
    h12: float
    h24: float
    h50: float
    count: int


def _suffix_sf_regret_features(
    records: list[_NetRecord],
    *,
    is_selfplay: bool,
) -> list[_SfRegretSuffix]:
    """Future opponent-SF loss summaries from each network-turn sample to game end.

    Discounted d95/d98 suffixes advance once per network record; h4..h50
    sources use ply-index windows.
    """
    zero = _SfRegretSuffix(
        total=0.0,
        d95=0.0,
        d98=0.0,
        max_single=0.0,
        h4=0.0,
        h6=0.0,
        h12=0.0,
        h24=0.0,
        h50=0.0,
        count=0,
    )
    if is_selfplay:
        return [zero for _ in records]
    out = [zero for _ in records]
    regrets: list[float] = []
    has_regret: list[bool] = []
    for rec in records:
        raw = rec.sf_played_regret
        if raw is not None and np.isfinite(float(raw)):
            regrets.append(max(0.0, float(raw)))
            has_regret.append(True)
        else:
            regrets.append(0.0)
            has_regret.append(False)

    def _horizon_sum(start: int, horizon: int) -> float:
        end_ply = int(records[start].ply_index) + int(horizon)
        total = 0.0
        for j in range(start, len(records)):
            if int(records[j].ply_index) >= end_ply:
                break
            total += regrets[j]
        return total

    running_sum = 0.0
    running_d95 = 0.0
    running_d98 = 0.0
    running_max = 0.0
    running_count = 0
    for t in range(len(records) - 1, -1, -1):
        value = regrets[t]
        if has_regret[t]:
            running_sum += value
            running_d95 = value + 0.95 * running_d95
            running_d98 = value + 0.98 * running_d98
            running_max = max(running_max, value)
            running_count += 1
        else:
            running_d95 *= 0.95
            running_d98 *= 0.98
        out[t] = _SfRegretSuffix(
            total=running_sum,
            d95=running_d95,
            d98=running_d98,
            max_single=running_max,
            h4=_horizon_sum(t, 4),
            h6=_horizon_sum(t, 6),
            h12=_horizon_sum(t, 12),
            h24=_horizon_sum(t, 24),
            h50=_horizon_sum(t, 50),
            count=running_count,
        )
    return out


def _stable_game_id(
    *,
    start_fen: str,
    opening_source: str,
    move_trace: str,
    result: str,
    total_plies_played: int,
) -> int:
    game_key = (
        f"{opening_source}|{start_fen}|{move_trace}|{result}|"
        f"{int(total_plies_played)}"
    )
    return (
        int.from_bytes(hashlib.blake2b(game_key.encode("utf-8"), digest_size=8).digest(), "big")
        & ((1 << 63) - 1)
    )


def _build_sf_refute_opp_sample(
    state: SelfplayState,
    rec: _NetRecord,
    *,
    result: str,
    game_id: int,
    is_selfplay_slot: bool,
    seed_id: int = -1,
    seed_family_id: int = -1,
    opening_source_code_val: int = 255,
) -> ReplaySample:
    """Build the minimal row for an SF-to-move position.

    Refute rows use the stored soft SF distribution; mixed outcome-only rows
    have no policy or auxiliary targets. For both, wdl =
    game outcome from the SF-seat POV (``rec.pov_color``), sf_wdl = the STM
    cp-logistic label, plus the outcome-derived categorical. Every aux head
    (policy_soft/future/sf, volatility, moves_left, sf_p0*) is left absent so its
    presence flag masks it. ``is_network_turn=True`` so the MAIN policy CE and
    the wdl loss (both gated by ``net_mask`` in losses.py) actually train the
    row; ``is_selfplay`` + the ``fenlist_sf_refute*`` source keep it out of the
    PID sample. See docs/model_heads.md for the POV conventions.
    """
    enc = state.game.policy_encoding
    wdl = _result_to_wdl(result, pov_white=rec.pov_color == chess.WHITE)
    scalar_v = 1.0 if wdl == 0 else (0.0 if wdl == 1 else -1.0)
    cat = _finalization_hlgauss_target(
        categorical_target_value(
            scalar_v, rec.sf_wdl,
            blend_frac=getattr(state.game, "categorical_blend_frac", 0.0),
        ),
        num_bins=state.game.categorical_bins,
        sigma=state.game.hlgauss_sigma,
    )
    legal_mask = (
        None if rec.legal_mask is None else
        policy_mask_to_encoding(
            rec.legal_mask, policy_encoding=enc,
        ).astype(np.uint8, copy=False)
    )
    return ReplaySample(
        x=rec.x,
        policy_target=policy_vector_to_encoding(rec.policy_probs, policy_encoding=enc),
        wdl_target=int(wdl),
        x_lc0_root=rec.x_lc0_root,
        relations=getattr(rec, "relations", None),
        input_history_encoding=state.game.input_history_encoding,
        history_rep_fix=bool(state.game.history_rep_fix),
        priority=1.0,
        game_id=game_id,
        ply_index=int(rec.ply_index),
        seed_id=seed_id,
        seed_family_id=seed_family_id,
        opening_source_code=opening_source_code_val,
        played_by_stockfish=True,
        has_policy=bool(rec.has_policy),
        sf_wdl=rec.sf_wdl,
        categorical_target=cat if rec.has_policy else None,
        legal_mask=legal_mask,
        # Existing loss gate also covers value; has_policy excludes the mixed seat.
        is_network_turn=True,
        is_selfplay=is_selfplay_slot,
    )


def _build_replay_samples(
    state: SelfplayState,
    i: int,
    records: list[_NetRecord],
    *,
    result: str,
    tb_policy_overrides: dict[int, np.ndarray],
    vol_targets: list[np.ndarray | None],
    sf_vol_targets: list[np.ndarray | None],
    total_plies_played: int,
    ply_to_index: dict[int, int],
) -> list[ReplaySample]:
    """Materialize one game's per-ply records into ``ReplaySample`` objects.

    Applies the declared policy-row retention, computes WDL /
    categorical / moves-left / future-policy targets, and substitutes
    TB policy overrides where available.  ``i`` is the slot index, used
    only to read ``state.selfplay_arr[i]`` for the per-sample
    ``is_selfplay`` tag.
    """
    out: list[ReplaySample] = []
    is_selfplay_slot = bool(state.selfplay_arr[i])
    starting_boards = state.starting_boards
    start_board = None if starting_boards is None else starting_boards[i]
    start_fen = start_board.fen() if start_board is not None else ""
    opening_source = str(state.opening_source_arr[i]) if i < len(state.opening_source_arr) else ""
    move_trace = ",".join(str(int(m)) for m in state.move_idx_history[i])
    game_id = _stable_game_id(
        start_fen=start_fen,
        opening_source=opening_source,
        move_trace=move_trace,
        result=result,
        total_plies_played=total_plies_played,
    )
    opening_source_code_val = opening_source_code(opening_source)
  # No seed-list path: the id is the start position's content hash in every
  # run mode (audit A24). Passing a path used to make a local run tag a seed
  # differently from a distributed one, splitting one seed in two downstream.
    seed_id, seed_family_id = resolve_seed_ids(
        start_fen, source_code=opening_source_code_val,
    )
    suffix_sf_regret = _suffix_sf_regret_features(records, is_selfplay=is_selfplay_slot)
    want_sf_p0_regret = bool(
        is_selfplay_slot and getattr(state.game, "record_sf_p0_regret", False)
    )
    prepared_multipv: dict[int, tuple[np.ndarray | None, np.ndarray | None]] = {}

    def prepare_multipv(record_idx: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        cached = prepared_multipv.get(record_idx)
        if cached is not None:
            return cached
        raw = getattr(records[record_idx], "sf_multipv_raw", None)
        if raw is None:
            result: tuple[np.ndarray | None, np.ndarray | None] = (None, None)
        else:
            result = _prepare_sf_multipv_for_finalize(
                np.asarray(raw),
                policy_encoding=state.game.policy_encoding,
                want_regret=want_sf_p0_regret,
            )
        prepared_multipv[record_idx] = result
        return result

    keep_fast_plies = bool(getattr(state.game, "record_fast_ply_value", False))
    short_value_horizons = parse_short_value_horizons(getattr(state.game, "short_value_horizons", ""))
    single_reply = (
        _single_reply_plies(state, i, records, end_ply=total_plies_played) if short_value_horizons else frozenset()
    )
    short_value, has_short_value = _game_short_value_targets(
        records, result=result, total_plies_played=total_plies_played,
        horizons=short_value_horizons, single_reply_plies=single_reply,
    )
    if short_value_horizons:
        state.short_value_coverage[i] = _short_value_coverage(
            state, i, records, has_short_value, single_reply, end_ply=total_plies_played,
        )
    for t, rec in enumerate(records):
        # SF-refute opp rows (SF-to-move position) take a dedicated minimal-target
        # build: refute policy + value, or the mixed seat’s outcome-only target.
        if bool(getattr(rec, "is_sf_refute_opp", False) or getattr(rec, "is_sf_outcome_only", False)):
            out.append(_build_sf_refute_opp_sample(
                state, rec, result=result, game_id=game_id,
                is_selfplay_slot=is_selfplay_slot,
                seed_id=seed_id, seed_family_id=seed_family_id,
                opening_source_code_val=opening_source_code_val,
            ))
            continue
        row_has_policy = bool(rec.has_policy)
        if row_has_policy and getattr(state.game, "policy_row_retention", "legacy") == "legacy":
            # sample_weight / diff-focus keep_prob are POLICY-difficulty
            # subsampling signals (q-surprise/KL of the search vs the prior),
            # so they only gate policy rows. Value-only fast rows bypass them:
            # subsampling value rows by policy difficulty would both shrink
            # the fast-ply value multiplier and bias the kept rows toward
            # positions where the low-sim search disagreed with the prior.
            rng_i = state.rng_for(i) if getattr(state, "game_rngs", None) is not None else state.rng
            if float(rec.sample_weight) < 1.0 and rng_i.random() > float(rec.sample_weight):
                continue
            if float(rec.keep_prob) < 1.0 and rng_i.random() > float(rec.keep_prob):
                continue
        if not row_has_policy and not keep_fast_plies:
            # Fast-ply (playout-capped) records are dropped by default. With
            # record_fast_ply_value they become value-only rows (has_policy=0):
            # outcome/search-WDL/moves_left are valid targets regardless of sim
            # count — the KataGo playout-cap design trains value on ALL plies
            # for exactly this reason. losses.py masks only the MAIN policy
            # head by has_policy; the aux heads use their own flags
            # (has_policy_soft/has_future/has_sf_p0*), so every policy-head
            # target is cleared below for fast rows to keep them value-only.
            # Fast plies never get SF label queries either way
            # (_slot_latest_record_needs_sf_label gates on has_policy).
            continue

        wdl = _result_to_wdl(result, pov_white=rec.pov_color == chess.WHITE)

        total = max(1, int(total_plies_played))
        moves_left = float(max(0, total - int(rec.ply_index))) / max(
            1.0, float(state.game.max_plies),
        )

        scalar_v = 1.0 if wdl == 0 else (0.0 if wdl == 1 else -1.0)
        suffix_regret = suffix_sf_regret[t]
        cat = _finalization_hlgauss_target(
            categorical_target_value(
                scalar_v, rec.sf_wdl,
                blend_frac=getattr(state.game, "categorical_blend_frac", 0.0),
                search_wdl=getattr(rec, "search_wdl_est", None),
                search_blend_frac=getattr(state.game, "categorical_search_blend_frac", 0.0),
            ),
            num_bins=state.game.categorical_bins,
            sigma=state.game.hlgauss_sigma,
        )

        eff_probs = tb_policy_overrides.get(
            t,
            policy_vector_to_encoding(rec.policy_probs, policy_encoding=state.game.policy_encoding),
        )
        # Value-only fast rows (has_policy=0) must not carry aux policy-head
        # targets: has_policy_soft/has_future are derived from target presence
        # in the shard, so populating them here would train policy_soft /
        # policy_future on low-sim visit distributions despite the row being
        # value-only. Gate every policy-head target on THIS row's has_policy.
        soft = (
            apply_policy_temperature(eff_probs, state.game.soft_policy_temp)
            if row_has_policy else None
        )

        future = None
        future_lmask = None
        future_idx = (
            ply_to_index.get(int(rec.ply_index) + 2) if row_has_policy else None
        )
        # Don't gate on records[future_idx].has_policy — the future record's
        # MCTS distribution is valid supervision regardless of sim count
        # (fast-sim is noisier than full but still ground truth for "what the
        # network played"). Gating dropped 75% of targets.
        if future_idx is not None:
            future = policy_vector_to_encoding(
                records[future_idx].policy_probs,
                policy_encoding=state.game.policy_encoding,
            )
            future_legal_mask = records[future_idx].legal_mask
            if future_legal_mask is not None:
                future_lmask = policy_mask_to_encoding(
                    future_legal_mask,
                    policy_encoding=state.game.policy_encoding,
                ).astype(np.uint8, copy=False)

        vol = vol_targets[t]
        sf_vol = sf_vol_targets[t]
        sf_search_gap = None
        if rec.sf_wdl is not None:
            sf_arr = np.asarray(rec.sf_wdl, dtype=np.float32)
            search_arr = np.asarray(rec.search_wdl_est, dtype=np.float32)
            if sf_arr.shape == (3,) and search_arr.shape == (3,):
                sf_sig = float(sf_arr[0] - sf_arr[2])
                search_sig = float(search_arr[0] - search_arr[2])
                sf_search_gap = abs(sf_sig - search_sig)
        sf_policy_target = None
        if rec.sf_policy_target is not None and state.game.record_dense_sf_policy:
            sf_policy_target = policy_vector_to_encoding(
                rec.sf_policy_target,
                policy_encoding=state.game.policy_encoding,
            )

        # P0 own-move teacher for policy_own: SF's analysis of THIS position is
        # the *prior* ply's sf_policy (SF labels run at P1 = after a move). Only
        # valid when the immediately-preceding ply is a stored full record with
        # an SF label — i.e. two consecutive full plies, which only happens in
        # selfplay (the net plays every ply). See replay/buffer.py.
        sf_p0_policy_target = None
        if (
            row_has_policy
            and getattr(state.game, "record_sf_p0_policy", False)
            and is_selfplay_slot
        ):
            prev_idx = ply_to_index.get(int(rec.ply_index) - 1)
            prev_sf = (
                records[prev_idx].sf_policy_target
                if prev_idx is not None and records[prev_idx].has_policy
                else None
            )
            if prev_sf is not None:
                sf_p0_policy_target = policy_vector_to_encoding(
                    prev_sf, policy_encoding=state.game.policy_encoding,
                )

        # P0 own-move SF cp-regret vector for policy_own (regret-weighted SF
        # teacher). Uses the SAME one-ply shift as sf_p0_policy_target: the prior
        # full ply's raw MultiPV is SF's read of THIS position. Per-move values in
        # [0,1] (best move -> 0.0), NOT a distribution. See replay/buffer.py.
        sf_p0_regret = None
        if (
            row_has_policy
            and getattr(state.game, "record_sf_p0_regret", False)
            and is_selfplay_slot
        ):
            prev_idx = ply_to_index.get(int(rec.ply_index) - 1)
            prev_raw = (
                getattr(records[prev_idx], "sf_multipv_raw", None)
                if prev_idx is not None and records[prev_idx].has_policy
                else None
            )
            if prev_raw is not None:
                assert prev_idx is not None
                _, sf_p0_regret = prepare_multipv(prev_idx)

        sf_multipv_padded, _ = prepare_multipv(t)

        # Raw root prior top-1, translated from the internal full-4672 action id
        # into the shard's policy encoding (same step sf_move_index takes).
        # ⚑ compact_policy_index returns -1 for a move outside the compact
        # vocabulary; storing that would put an out-of-range index in a shard
        # whose has_ flag says it is valid, and shard.validate_arrays range-checks
        # exactly this. Drop the row's value instead of writing the sentinel.
        # ⚑ The flag is re-read HERE, at the boundary the shard is built on, not
        # only where the value is captured. `record_prior_top1` is resume-exempt,
        # so a record restored from a session that had it ON arrives carrying a
        # prior into a session that has it OFF — and a kill switch that leaves
        # some rows covered is not a kill switch. Gating the WRITE makes the flag
        # authoritative for the bytes: OFF ⇒ zero covered rows, whatever the
        # in-memory record holds. (The other direction, OFF→ON, cannot be
        # repaired here — the prior needs the ply's logits, which are long gone —
        # so an ON session may still emit a few uncovered rows from in-flight
        # games. That is coverage below 100%, never a WRONG value, and every row
        # carries its own has_prior_top1 flag.)
        prior_top1_index: int | None = None
        if (
            bool(state.game.record_prior_top1)
            and rec.prior_top1_index is not None
            and rec.prior_top1_prob is not None
        ):
            mapped = policy_index_for_encoding(
                int(rec.prior_top1_index),
                policy_encoding=state.game.policy_encoding,
            )
            if mapped >= 0:
                prior_top1_index = int(mapped)

        out.append(
            ReplaySample(
                x=rec.x,
                policy_target=eff_probs,
                wdl_target=int(wdl),
                x_lc0_root=rec.x_lc0_root,
                relations=getattr(rec, "relations", None),
                input_history_encoding=state.game.input_history_encoding,
                history_rep_fix=bool(state.game.history_rep_fix),
                # Value-only fast rows get a neutral priority: rec.priority is a
                # difficulty score from the playout-capped (low-sim) search and
                # is not calibrated against full-ply priorities, so letting it
                # into the surprise-weighted sampler would systematically skew
                # the policy/value row mix.
                priority=float(rec.priority) if row_has_policy else 1.0,
                priority_policy_kl=(
                    None if rec.priority_policy_kl is None else float(rec.priority_policy_kl)
                ),
                priority_q_delta=(
                    None if rec.priority_q_delta is None else float(rec.priority_q_delta)
                ),
                priority_sf_search_gap=sf_search_gap,
                game_id=game_id,
                ply_index=int(rec.ply_index),
                seed_id=seed_id,
                seed_family_id=seed_family_id,
                opening_source_code=opening_source_code_val,
                has_policy=row_has_policy,
                sf_wdl=rec.sf_wdl,
                sf_multipv_raw=sf_multipv_padded,
                sf_label_meta=getattr(rec, "sf_label_meta", None),
                sf_move_index=(
                    None if rec.sf_move_index is None else
                    policy_index_for_encoding(
                        int(rec.sf_move_index),
                        policy_encoding=state.game.policy_encoding,
                    )
                ),
                sf_played_move_index=(
                    None if rec.sf_played_move_index is None else
                    policy_index_for_encoding(
                        int(rec.sf_played_move_index),
                        policy_encoding=state.game.policy_encoding,
                    )
                ),
                prior_top1_index=prior_top1_index,
                # Dropped together with the index: a probability whose move we
                # could not name is not a usable half of the (prior, played)
                # pair, and storing it alone would make has_prior_top1_prob
                # over-report the pair's coverage.
                prior_top1_prob=(
                    None if prior_top1_index is None
                    else float(cast("float", rec.prior_top1_prob))
                ),
                sf_played_rank=(
                    None if rec.sf_played_rank is None else int(rec.sf_played_rank)
                ),
                sf_played_regret=(
                    None if rec.sf_played_regret is None else float(rec.sf_played_regret)
                ),
                future_sf_regret_sum=suffix_regret.total,
                future_sf_regret_d95=suffix_regret.d95,
                future_sf_regret_d98=suffix_regret.d98,
                future_sf_regret_max=suffix_regret.max_single,
                future_sf_regret_h4=suffix_regret.h4,
                future_sf_regret_h6=suffix_regret.h6,
                future_sf_regret_h12=suffix_regret.h12,
                future_sf_regret_h24=suffix_regret.h24,
                future_sf_regret_h50=suffix_regret.h50,
                future_sf_regret_count=suffix_regret.count,
                sf_policy_target=sf_policy_target,
                sf_p0_policy_target=sf_p0_policy_target,
                has_sf_p0=(sf_p0_policy_target is not None),
                sf_p0_regret=sf_p0_regret,
                has_sf_p0_regret=(sf_p0_regret is not None),
                moves_left=moves_left,
                is_network_turn=True,
                categorical_target=cat,
                policy_soft_target=soft,
                future_policy_target=future,
                has_future=(future is not None),
                volatility_target=vol,
                has_volatility=(vol is not None),
                sf_volatility_target=sf_vol,
                has_sf_volatility=(sf_vol is not None),
                search_wdl=rec.search_wdl_est,
                legal_mask=(
                    None if rec.legal_mask is None else
                    policy_mask_to_encoding(
                        rec.legal_mask,
                        policy_encoding=state.game.policy_encoding,
                    ).astype(np.uint8, copy=False)
                ),
                sf_legal_mask=(
                    None if rec.sf_legal_mask is None else
                    policy_mask_to_encoding(
                        rec.sf_legal_mask,
                        policy_encoding=state.game.policy_encoding,
                    ).astype(np.uint8, copy=False)
                ),
                future_legal_mask=future_lmask,
                is_selfplay=is_selfplay_slot,
            ),
        )
        if short_value is not None and bool(has_short_value[t]):
            # Set after construction, so with the setting off (the default) the
            # sample is built by exactly the call it always was.
            out[-1].short_value_target = short_value[t].astype(np.float32)
        if bool(getattr(state.game, "record_root_stats", False)):
            budget = getattr(rec, "search_budget", None)
            if budget is not None:
                out[-1].search_budget = int(budget)
            # Fast (playout-capped) rows keep their search statistics too:
            # their policy target is masked, but a value target built from
            # the survivor's Q must not fall back to another definition.
            _attach_root_stats_to_sample(out[-1], rec)

    return out


def _has_search_value(rec: _NetRecord) -> bool:
    """True when ``rec`` carries this network's own search value of its ply (a Stockfish-refute or outcome-only
    record carries a neutral placeholder instead)."""
    return (
        not bool(getattr(rec, "is_sf_refute_opp", False) or getattr(rec, "is_sf_outcome_only", False))
        and getattr(rec, "search_wdl_est", None) is not None
    )


def _single_reply_plies(
    state: SelfplayState, i: int, records: list[_NetRecord], *, end_ply: int,
) -> frozenset[int]:
    """Plies of slot ``i``'s finished game, from its first record on, that have no search value and exactly ONE
    legal move.

    ``network_turn._apply_forced_moves`` plays such a ply without a search and without a record. Read off the
    game's own moves, with the board and the test that shortcut uses, rather than remembered per ply: nothing to
    reset with the slot or to carry through a resume. A game whose every ply was searched is not replayed.
    """
    if not records:
        return frozenset()
    searched = {int(rec.ply_index) for rec in records if _has_search_value(rec)}
    unsearched = set(range(min(int(rec.ply_index) for rec in records), int(end_ply))) - searched
    if not unsearched:
        return frozenset()
    if state.starting_boards is None:
        raise ValueError("short_value_horizons: a ply without a search value needs the game's starting board")
    board = CBoard.from_board(state.starting_boards[i])
    out: set[int] = set()
    for action in state.move_idx_history[i]:
        ply = int(board.ply)
        if ply in unsearched and board.legal_move_indices().size == 1:
            out.add(ply)
        board.push_index(int(action))
    return frozenset(out)


def _short_value_coverage(
    state: SelfplayState, i: int, records: list[_NetRecord], has: np.ndarray, single_reply: frozenset[int],
    *, end_ply: int,
) -> dict[str, Any]:
    """What ended one game's short-term value recursion, for the collect's games.jsonl and stats.json.

    ``gap_ply`` / ``gap_cause``: the last ply of the game, from its first record on, without a known value (no
    earlier record has a target) and why (``short_value.SHORT_VALUE_GAP_CAUSES``); both None when every record has
    its target. ``single_reply_plies``: the plies after it that took their value from the one legal move."""
    flagged = {int(rec.ply_index) for rec, h in zip(records, has, strict=True) if h}
    first = min((int(rec.ply_index) for rec in records), default=int(end_ply))
    gap = next((p for p in range(int(end_ply) - 1, first - 1, -1) if p not in flagged and p not in single_reply), None)
    cause: str | None = None
    if gap is not None:
        at_gap = [rec for rec in records if int(rec.ply_index) == gap]
        stockfish = not bool(state.selfplay_arr[i]) and (gap % 2 == 0) != bool(state.net_color_arr[i])
        if sum(_has_search_value(rec) for rec in at_gap) > 1:
            cause = GAP_TWO_RECORDS
        elif stockfish or any(rec.is_sf_refute_opp or rec.is_sf_outcome_only for rec in at_gap):
            cause = GAP_STOCKFISH_PLY
        else:
            cause = GAP_NO_RECORD
    return {
        "gap_ply": gap, "gap_cause": cause,
        "single_reply_plies": sum(gap is None or p > gap for p in single_reply),
    }


def _game_short_value_targets(
    records: list[_NetRecord], *, result: str, total_plies_played: int, horizons: tuple[int, ...],
    single_reply_plies: frozenset[int] = frozenset(),
) -> tuple[np.ndarray | None, np.ndarray]:
    """Short-term value targets of one finished game's records (``utils/short_value.py``).

    ``(None, all-False)`` with no horizon configured (the default): nothing is
    computed. Otherwise the per-ply value is each record's ``search_wdl_est``
    -- the search's own root value as a (W, D, L) triple from that ply's side
    to move, written by the compiled recorder for EVERY searched ply, full and
    fast alike (a full ply's comes from the full budget, a fast ply's from the
    fast one) -- and the fill past the last ply is ``result``, the outcome the
    row's ``wdl_target`` is built from (after resignation, tablebase
    adjudication, rescoring and the draw rules). A ply with one legal move is
    never searched and has no record: ``single_reply_plies``
    (:func:`_single_reply_plies`) names it, and it is worth what the position
    after its move is worth, the next ply's value or ``result``. Any other ply
    without a search value is a gap (a Stockfish ply: no record, or one with a
    neutral placeholder): no record at or before it gets a target.
    """
    n = len(records)
    if not horizons:
        return None, np.zeros(n, dtype=bool)
    usable = [_has_search_value(rec) for rec in records]
    values = np.zeros((n, 3), dtype=np.float64)
    for j, rec in enumerate(records):
        if usable[j]:
            values[j] = np.asarray(rec.search_wdl_est, dtype=np.float64).reshape(3)
    return short_value_targets(
        ply_index=[int(rec.ply_index) for rec in records],
        pov_white=[rec.pov_color == chess.WHITE for rec in records],
        search_wdl=values, usable=usable,
        outcome_white=_result_to_wdl(result, pov_white=True),
        end_ply=int(total_plies_played), horizons=horizons, single_reply_plies=single_reply_plies,
    )


def _attach_root_stats_to_sample(sample: ReplaySample, rec: _NetRecord) -> None:
    """Project a record's root search statistics into compact policy space.

    Written only as a complete set: a row whose searched support contains a
    move outside the compact vocabulary (or that has no statistics -- a solved
    root, a resumed record) carries none, so the per-field ``has_`` flags can
    never describe half a search. The flags are re-read from the GameConfig at
    this boundary, like ``record_prior_top1``.
    """
    stats = getattr(rec, "root_stats", None)
    played = getattr(rec, "played_action", None)
    if stats is None or played is None:
        return
    legal = np.asarray(stats.legal, dtype=np.int64)
    compact = FULL_TO_COMPACT_POLICY[legal]
    survivor = int(FULL_TO_COMPACT_POLICY[int(stats.survivor)])
    played_c = int(FULL_TO_COMPACT_POLICY[int(played)])
    width = int(np.asarray(sample.policy_target).shape[0])
    if (compact < 0).any() or survivor < 0 or played_c < 0 or width != int(FULL_TO_COMPACT_POLICY.max()) + 1:
        return
    log_prior = np.zeros((width,), dtype=np.float32)
    q = np.zeros((width,), dtype=np.float32)
    visits = np.full((width,), -1.0, dtype=np.float32)
    log_prior[compact] = np.asarray(stats.log_prior, dtype=np.float32)
    q[compact] = np.asarray(stats.completed_q, dtype=np.float32)
    visits[compact] = np.asarray(stats.visits, dtype=np.float32)
    sample.root_log_prior = log_prior
    sample.root_child_q = q
    sample.root_child_visits = visits
    sample.root_net_value = float(stats.net_value)
    sample.root_net_wdl = np.asarray(stats.net_wdl, dtype=np.float32)
    sample.root_survivor_q = float(stats.survivor_q)
    sample.root_node_q = float(stats.node_q)
    sample.root_start_visits = int(stats.start_visits)
    prelude = getattr(stats, "prelude_visits", None)
    if prelude is not None:   # root_full_width on: the realised round-0 simulations
        sample.root_prelude_visits = int(prelude)
    sample.root_survivor_index = survivor
    sample.played_move_index = played_c


def _resolve_terminal_result(
    state: SelfplayState, i: int,
) -> tuple[str, bool, bool, StockfishResult | None]:
    """Resolve the game's terminal result. Returns (result, was_adjudicated,
    was_tb_adjudicated, sf_res). Updates per-bucket counters in state.stats.

    A resigned game (selfplay/resign.py) is a loss for the side that resigned,
    on either route: the board has no result, and the strict route's resolve
    would censor it as unresolved, so neither is asked. A position the game's
    rules decide is never a resign (network_turn._decided_by_rule refuses the
    trigger there); on the strict route that is re-checked on the full history
    first, and a resign in a decided position is refused."""
    resign = getattr(state, "resign", None)
    strict_tb = getattr(state, "strict_tb", None)
    if resign is not None and resign.resigned[i]:
        trigger = resign.trigger[i]
        assert trigger is not None
        if strict_tb is not None and strict_tb.resolve_if_decided(
                full_history_board(state, i), move_offset=len(state.move_idx_history[i]),
                draw_rule=state.game.draw_rule) is not None:
            raise ValueError(f"slot {i} resigned at ply {trigger.ply} in a position the game's rules already "
                             "decide: a decided position is never a resign")
        return trigger.result, False, False, None
    if strict_tb is not None:
        witness = strict_tb.resolve(
            full_history_board(state, i), move_offset=len(state.move_idx_history[i]),
            draw_rule=state.game.draw_rule,
        )
        state.strict_tb_witnesses[i] = witness
        is_tb = witness.origin == "TB_ADJUDICATED"
        if is_tb:
            state.stats.tb_adjudicated_games += 1
        return witness.result, False, is_tb, None
    cb = state.cboards[i]
    tb_stash = state.tb_result_arr[i]
    was_tb_adjudicated = tb_stash is not None

    if was_tb_adjudicated:
        state.stats.tb_adjudicated_games += 1
        assert tb_stash is not None
        return tb_stash, False, True, None

    result, was_adjudicated, sf_res = _compute_terminal_result(state, cb)
    if was_adjudicated:
        state.stats.adjudicated_games += 1
    return result, was_adjudicated, False, sf_res


def _log_terminal_anomalies(
    state: SelfplayState, i: int, *,
    result: str, game_plies: int, was_adjudicated: bool,
    sf_res: StockfishResult | None,
) -> None:
    """Log unexpectedly short curriculum wins + dump max_plies-game FENs."""
    cb = state.cboards[i]
    max_plies = int(state.game.max_plies)

    if (
        not state.selfplay_arr[i]
        and result in ("1-0", "0-1")
        and game_plies < max_plies - 10
    ):
        outcome = state.replay_board(i).outcome(claim_draw=True)
        term = outcome.termination.name if outcome else "adjudicated"
        _LOG.debug(
            "Short win: %s at %d plies (max=%d), term=%s, adj=%s, is_over=%s",
            result, game_plies, max_plies, term,
            was_adjudicated, cb.is_game_over(),
        )

    played_plies = game_plies - int(state.starting_ply_arr[i])
    if was_adjudicated and played_plies >= max_plies:
        wdl_str = (
            f"{float(sf_res.wdl[0]):.3f}/{float(sf_res.wdl[1]):.3f}/{float(sf_res.wdl[2]):.3f}"
            if (sf_res is not None and sf_res.wdl is not None) else "none"
        )
        _LOG.warning(
            "MAX_PLY_GAME plies=%d result=%s sf_wdl(stm)=%s fen=%s",
            game_plies, result, wdl_str, cb.fen(),
        )


def _outcome_rule(state: SelfplayState) -> str:
    """The tablebase outcome rule these labels were produced under: the game's
    ``syzygy_outcome_mode``, or "none" without a tablebase path (recorded in
    ShardMeta / GameProvenance).

    With the opt-in ``syzygy_rescore_mode: rule_aware`` the RESULT label comes
    from :func:`rescore_game_rule_aware` instead of that mode's own rescore, so
    the stamp says so ("<mode>+rule_aware"): the field is buffer and compaction
    identity, and a shard must not mix the two labels under one name. The
    default (``last_wdl``) stamp is unchanged."""
    rule = str(state.game.syzygy_outcome_mode) if state.game.syzygy_path else "none"
    if rule_aware_rescore_path(state.game) is not None:
        rule = f"{rule}+{RESCORE_MODE_RULE_AWARE}"
    return rule


def _emit_completed_game_batch(
    *, samples: list[ReplaySample], counters,
    game_plies: int, is_cm: bool, is_sm: bool,
    was_adjudicated: bool, was_tb_adjudicated: bool,
    sf_d6_sum: float, sf_d6_n: int,
    diff_focus: _DiffFocusGameStats,
    gumbel_policy: _GumbelPolicyGameStats,
    input_history_encoding: str,
    history_rep_fix: bool,
    syzygy_outcome_mode: str,
    on_game_complete: Callable[[CompletedGameBatch], None],
) -> None:
    """Build + dispatch CompletedGameBatch for one finalized game."""
    on_game_complete(
        CompletedGameBatch(
            samples=samples,
            input_history_encoding=input_history_encoding,
            history_rep_fix=bool(history_rep_fix),
            syzygy_outcome_mode=str(syzygy_outcome_mode),
            positions=len(samples),
            w=counters.w,
            d=counters.d,
            l=counters.l,
            total_game_plies=game_plies,
            adjudicated_games=1 if was_adjudicated else 0,
            tb_adjudicated_games=1 if was_tb_adjudicated else 0,
            total_draw_games=counters.total_draw_games,
            selfplay_games=counters.selfplay_games,
            selfplay_adjudicated_games=counters.selfplay_adjudicated_games,
            selfplay_draw_games=counters.selfplay_draw_games,
            curriculum_games=counters.curriculum_games,
            curriculum_adjudicated_games=counters.curriculum_adjudicated_games,
            curriculum_draw_games=counters.curriculum_draw_games,
            checkmate_games=1 if is_cm else 0,
            stalemate_games=1 if is_sm else 0,
            plies_win=game_plies if counters.w else 0,
            plies_draw=game_plies if counters.d else 0,
            plies_loss=game_plies if counters.l else 0,
            sf_d6_sum=float(sf_d6_sum),
            sf_d6_n=int(sf_d6_n),
            diff_focus_records=int(diff_focus.records),
            diff_focus_kept=int(diff_focus.kept),
            diff_focus_keep_prob_sum=float(diff_focus.keep_prob_sum),
            diff_focus_keep_limited=int(diff_focus.keep_limited),
            diff_focus_sample_weight_sum=float(diff_focus.sample_weight_sum),
            diff_focus_sample_weight_limited=int(diff_focus.sample_weight_limited),
            diff_focus_priority_sum=float(diff_focus.priority_sum),
            diff_focus_priority_sq_sum=float(diff_focus.priority_sq_sum),
            diff_focus_priority_min=float(diff_focus.priority_min),
            diff_focus_priority_max=float(diff_focus.priority_max),
            gumbel_policy_diag_n=int(gumbel_policy.records),
            gumbel_policy_top_prob_sum=float(gumbel_policy.top_prob_sum),
            gumbel_policy_action_prob_sum=float(gumbel_policy.action_prob_sum),
            gumbel_policy_entropy_sum=float(gumbel_policy.entropy_sum),
            gumbel_policy_eff_moves_sum=float(gumbel_policy.eff_moves_sum),
            gumbel_policy_candidate_mass_sum=float(gumbel_policy.candidate_mass_sum),
            gumbel_policy_non_candidate_top_prob_sum=float(
                gumbel_policy.non_candidate_top_prob_sum,
            ),
            gumbel_policy_argmax_is_candidate_sum=int(gumbel_policy.argmax_is_candidate_sum),
            gumbel_policy_argmax_is_action_sum=int(gumbel_policy.argmax_is_action_sum),
            gumbel_policy_legal_count_sum=int(gumbel_policy.legal_count_sum),
            gumbel_policy_candidate_count_sum=int(gumbel_policy.candidate_count_sum),
            outcome_stats=dict(counters.outcome_stats or {}),
        ),
    )


def _sf_move_score(cp: int, mate: int) -> float | None:
    """Per-move ordering score for SF regret (higher = better for the mover).

    Mate handling is DELEGATED to `mate_to_effective_cp`, the single mate ->
    score mapping, so this ordering and the training targets built in
    `train/target_builder.py` cannot disagree about which move is best. (They
    used to: this function's mate band dominated cp while the target builder's
    sat inside it, so on 1.34% of live scored rows the regret target and the
    policy target named different best moves on the same position and the same
    head.) `sf_multipv_row_score` in `encoding/_lc0_ext.c` mirrors this
    arithmetic and `tests/test_native_sf_finalize.py` pins the two together.

    A SENTINEL cp with no mate means the row carries no score and is skipped.
    """
    if mate != 0:
        return mate_to_effective_cp(int(mate))
    if cp == SF_CP_SENTINEL:
        return None
    return float(cp)


def _build_sf_p0_regret_vector(
    rows: np.ndarray | None, *, policy_encoding: str,
) -> np.ndarray | None:
    """Per-move normalized cp-regret vector from raw MultiPV rows (P0 position).

    ``rows`` are ``(K, 5)`` ``[move_idx, cp, mate, w, d]`` in FULL policy space
    (the same layout as ``sf_multipv_raw``). Returns a dense value vector in the
    shard's policy encoding where each present move's entry is
    ``clamp(best_score - score, 0, CAP) / CAP`` (best move -> 0.0). NOT a
    distribution: values are independent per-move regrets in [0, 1], never
    renormalized.

    Legal moves SF surfaced no PV for (legal count > multipv) are worse than
    every scored move but their true regret is unknown, so they default to the
    midpoint between the worst scored regret and the max (1.0) — adaptive to the
    position, parameter-free, and >= every covered move (strictly above it
    unless a covered move already hit the 1.0 cap, in which case both are 1.0).
    When all legal moves are scored, only illegal indices carry this default and
    they are masked out by the legal-masked policy at loss time. (Raise multipv
    if the uncovered tail ever matters.)
    """
    if rows is None:
        return None
    scored: list[tuple[int, float]] = []
    for r in rows.tolist():
        move_idx = int(r[0])
        if move_idx < 0:
            continue
        score = _sf_move_score(int(r[1]), int(r[2]))
        if score is None:
            continue
        scored.append((move_idx, score))
    if not scored:
        return None
    best = max(score for _, score in scored)
    # MultiPV move indices are distinct, so a plain list (not a dedup dict) holds
    # the per-move regrets while we track the worst for the uncovered default.
    covered: list[tuple[int, np.float32]] = []
    worst_regret = 0.0
    for move_idx, score in scored:
        regret_cp = min(max(best - score, 0.0), SF_OWN_REGRET_CAP_CP)
        r = regret_cp / SF_OWN_REGRET_CAP_CP
        covered.append((move_idx, np.float32(r)))
        worst_regret = max(worst_regret, r)
    default_regret = np.float32((worst_regret + 1.0) / 2.0)
    reg_full = np.full((POLICY_SIZE,), default_regret, dtype=np.float32)
    for move_idx, r in covered:
        reg_full[move_idx] = r
    # Remap full -> shard encoding by GATHER only (value vector, never
    # renormalized — policy_vector_to_encoding would renormalize to sum 1).
    return policy_mask_to_encoding(reg_full, policy_encoding=policy_encoding)


def _padded_sparse_multipv(
    rows: np.ndarray | None, *, policy_encoding: str,
) -> np.ndarray | None:
    """Pad raw MultiPV rows to the shard's fixed width and convert the move
    column from full policy space to the shard's policy encoding (same
    convention as ``sf_move_index``)."""
    if rows is None:
        return None
    out = np.empty((SF_MULTIPV_RAW_MAX, rows.shape[1]), dtype=np.int16)
    out[:] = np.asarray(SF_MULTIPV_PAD_ROW, dtype=np.int16)
    k = min(int(rows.shape[0]), SF_MULTIPV_RAW_MAX)
    out[:k] = rows[:k]
    for j in range(k):
        out[j, 0] = policy_index_for_encoding(
            int(rows[j, 0]), policy_encoding=policy_encoding,
        )
    return out


def _prepare_sf_multipv_python(
    rows: np.ndarray, *, policy_encoding: str, want_regret: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Reference implementation retained for parity tests and benchmarks."""
    return (
        cast(np.ndarray, _padded_sparse_multipv(rows, policy_encoding=policy_encoding)),
        (
            _build_sf_p0_regret_vector(rows, policy_encoding=policy_encoding)
            if want_regret else None
        ),
    )


def _prepare_sf_multipv_native(
    rows: np.ndarray, *, policy_encoding: str, want_regret: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    encoded_size = policy_size_for_encoding(policy_encoding)
    padded, regret = _prepare_sf_multipv_c(
        np.ascontiguousarray(rows, dtype=np.int16),
        FULL_TO_COMPACT_POLICY,
        encoded_size,
        SF_MULTIPV_RAW_MAX,
        SF_CP_SENTINEL,
        SF_OWN_REGRET_CAP_CP,
        bool(want_regret),
    )
    return cast(np.ndarray, padded), cast(np.ndarray | None, regret)


_prepare_sf_multipv_for_finalize = _prepare_sf_multipv_native


def _refuse_an_unreplayed_journal(state: SelfplayState, i: int) -> None:
    """A game replayed after a kill (SelfplayState.forced_prefixes) ends only
    after its last journaled ply: its moves are forced, and every decision that
    can end it is either fixed by the position or replayed from the journal
    (resign: network_turn._observe_resign). Ending earlier means the replay and
    the journal disagree, and the remaining journaled moves would be lost."""
    prefixes = getattr(state, "forced_prefixes", None)
    if not prefixes or not getattr(state, "slot_dole_index", None):
        return
    left = prefixes.get(state.slot_dole_index[i])
    if left:
        raise ValueError(f"replayed game {state.slot_dole_index[i]} ended at ply {int(state.cboards[i].ply)} "
                         f"with {len(left)} journaled plies not replayed (from ply {min(left)})")


def finalize_game(
    state: SelfplayState,
    i: int,
    all_samples: list[ReplaySample],
    on_game_complete: Callable[[CompletedGameBatch], None] | None,
    *,
    on_game_provenance: Callable[[GameProvenance], None] | None = None,
    game_start: GameStartProvenance | None = None,
) -> None:
    """Finalize a completed game: compute labels, build samples, update stats.

    Side effects:
    * Updates ``state.stats`` (aggregate counters for the whole batch).
    * Appends new ``ReplaySample`` instances to ``all_samples``.
    * Invokes ``on_game_complete`` with a ``CompletedGameBatch`` whenever it
      is provided -- with ``samples=[]`` when the game kept no row, so its
      W/D/L still reaches the upload (#1597).
    * Emits immutable ``on_game_provenance`` metadata even without retained
      samples, when supplied with the identity captured at slot creation.
    * Clears ``all_samples`` in continuous mode (samples are delivered
      through the callback; retaining them would cause unbounded memory
      growth for long-running workers).
    """
    cb = state.cboards[i]
    if on_game_provenance is not None and game_start is None:
        raise ValueError("game provenance requires identity captured at slot start")
    _refuse_an_unreplayed_journal(state, i)
    strict = getattr(state, "strict_tb", None) is not None
    b = None if strict and bool(getattr(state.game, "drop_unread", False)) else state.replay_board(i)
    game_plies = int(cb.ply)
    state.stats.total_game_plies += game_plies

    is_cm = cb.is_checkmate()
    is_sm = cb.is_stalemate()
    if is_cm:
        state.stats.checkmate_games += 1
    elif is_sm:
        state.stats.stalemate_games += 1

    result, was_adjudicated, was_tb_adjudicated, sf_res = _resolve_terminal_result(
        state, i,
    )
    resolved_result = result
    if getattr(state, "strict_tb", None) is not None and result == "*":
        state.stats.censored_games += 1
        if on_game_provenance is not None:
            assert game_start is not None
            played = tuple(int(m) for m in state.move_idx_history[i])
            on_game_provenance(GameProvenance(
                start=game_start,
                game_id=_stable_game_id(
                    start_fen=game_start.start_fen, opening_source=game_start.opening_source,
                    move_trace=",".join(str(m) for m in played), result="*", total_plies_played=game_plies,
                ),
                played_move_indices=played, final_fen=cb.fen(),
                records=tuple(NetRecordProvenance(
                    move_offset=int(r.move_offset), ply_index=int(r.ply_index),
                    pov_color=bool(r.pov_color), has_policy=bool(r.has_policy),
                    is_sf_refute_opp=bool(r.is_sf_refute_opp),
                ) for r in state.samples_per_game[i]),
                result="*", resolved_result="*", natural_result="*", resolution="unresolved",
                tablebase_rescore_result=None,
                cap_reached=game_plies-game_start.start_ply >= int(state.game.max_plies),
                total_plies=game_plies, retained_samples=0, native_result=str(cb.result()),
                tablebase_witness=state.strict_tb_witnesses[i],
                syzygy_outcome_mode=_outcome_rule(state),
            ))
        return
    _log_terminal_anomalies(
        state, i,
        result=result, game_plies=game_plies,
        was_adjudicated=was_adjudicated, sf_res=sf_res,
    )

    records = state.samples_per_game[i]
    flush_async_sf_labels_for_records(state, records)
    rescore_results: list[str] | None = [] if on_game_provenance is not None else None
    rescore_decisions: list[RuleAwareRescore] = []
    if rescore_results is None:
        result, tb_policy_overrides = _rescore_with_syzygy(
            state, i, b, records, result, on_decision=rescore_decisions.append,
        )
    else:
        result, tb_policy_overrides = _rescore_with_syzygy(
            state, i, b, records, result, on_result=rescore_results.append,
            on_decision=rescore_decisions.append,
        )
    rescore_decision = rescore_decisions[0] if rescore_decisions else None
    counters = _update_aggregate_stats(
        state, i, result=result,
        was_adjudicated=was_adjudicated, game_plies=game_plies,
    )
    if rescore_decision is not None:
        # Proof of effect for the opt-in mode: keys appear only when it runs.
        assert counters.outcome_stats is not None
        keys = {f"tb_rescore_rule_aware_{rescore_decision.reason}": 1}
        if rescore_decision.rescored:
            keys["tb_rescore_rule_aware_changed"] = 1
        _merge_outcome_stats(counters.outcome_stats, keys)
        _merge_outcome_stats(state.stats.outcome_stats, keys)

    ply_to_index = {int(rec.ply_index): idx for idx, rec in enumerate(records)}
    sf_d6_sum_before = state.stats.sf_d6_sum
    sf_d6_n_before = state.stats.sf_d6_n
    vol_targets, sf_vol_targets = _compute_volatility_and_sf_delta(
        state, records, ply_to_index,
    )
    game_sf_d6_sum = state.stats.sf_d6_sum - sf_d6_sum_before
    game_sf_d6_n = state.stats.sf_d6_n - sf_d6_n_before

    sample_start = len(all_samples)
    all_samples.extend(_build_replay_samples(
        state, i, records,
        result=result,
        tb_policy_overrides=tb_policy_overrides,
        vol_targets=vol_targets,
        sf_vol_targets=sf_vol_targets,
        total_plies_played=int(cb.ply),
        ply_to_index=ply_to_index,
    ))

    harvest_path = getattr(state.game, "blindspot_harvest_out_path", "")
    if harvest_path and state.starting_boards is not None and b is not None:  # drop_unread refuses a harvest
        # Side output only (never mutates samples); run_blindspot_harvest is
        # fail-safe (logs + returns 0 on any error, never raises into finalize).
        starting = state.starting_boards[i]
        src = str(state.opening_source_arr[i]) if i < len(state.opening_source_arr) else ""
        gid = _stable_game_id(
            start_fen=starting.fen(), opening_source=src,
            move_trace=",".join(str(int(m)) for m in state.move_idx_history[i]),
            result=result, total_plies_played=int(cb.ply),
        )
        run_blindspot_harvest(
            starting, b, records,
            game_id=str(gid), out_path=str(harvest_path), cfg=HarvestConfig(),
            result=result,
            is_selfplay=bool(state.selfplay_arr[i]) if i < len(state.selfplay_arr) else False,
        )

    provenance: GameProvenance | None = None
    if on_game_provenance is not None:
        assert game_start is not None
        resolution: TerminalResolution
        resign = getattr(state, "resign", None)
        if resign is not None and resign.resigned[i]:
            resolution = "resign"
        elif was_tb_adjudicated:
            resolution = "tablebase_adjudication"
        elif not was_adjudicated:
            resolution = "natural"
        elif sf_res is None or sf_res.wdl is None:
            resolution = "sf_default_draw"
        else:
            resolution = "sf_adjudication"
        played = tuple(int(m) for m in state.move_idx_history[i])
        provenance = GameProvenance(
            start=game_start,
            game_id=_stable_game_id(
                start_fen=game_start.start_fen,
                opening_source=game_start.opening_source,
                move_trace=",".join(str(m) for m in played),
                result=result, total_plies_played=game_plies,
            ),
            played_move_indices=played,
            final_fen=cb.fen(),
            records=tuple(NetRecordProvenance(
                move_offset=int(rec.move_offset), ply_index=int(rec.ply_index),
                pov_color=bool(rec.pov_color), has_policy=bool(rec.has_policy),
                is_sf_refute_opp=bool(rec.is_sf_refute_opp),
            ) for rec in records),
            result=result, resolved_result=resolved_result,
            natural_result=(
                result_for_rule(full_history_board(state, i), state.game.draw_rule)
                if getattr(state, "strict_tb", None) is not None else str(cb.result())
            ), resolution=resolution,
            tablebase_rescore_result=rescore_results[0] if rescore_results else None,
            cap_reached=game_plies - game_start.start_ply >= int(state.game.max_plies),
            total_plies=game_plies, retained_samples=len(all_samples) - sample_start,
            native_result=str(cb.result()) if getattr(state, "strict_tb", None) is not None else None,
            tablebase_witness=getattr(state, "strict_tb_witnesses", {}).get(i),
            tablebase_policy_applied_plies=(
                tuple(int(records[t].ply_index) for t in sorted(tb_policy_overrides))
                if getattr(state, "strict_tb", None) is not None else ()
            ),
            tablebase_policy_abstained_plies=tuple(getattr(state, "strict_tb_policy_abstained", {}).get(i, ())),
            tablebase_rescore_reason=None if rescore_decision is None else rescore_decision.reason,
            tablebase_rescore_ply=None if rescore_decision is None else rescore_decision.ply,
            tablebase_rescore_fen=None if rescore_decision is None else rescore_decision.fen,
            tablebase_rescore_tables=None if rescore_decision is None else rule_aware_rescore_path(state.game),
            syzygy_outcome_mode=_outcome_rule(state),
        )

    if on_game_complete is not None:
        game_samples = list(all_samples[sample_start:])
        diff_focus_stats = _compute_diff_focus_game_stats(records, game_samples)
        gumbel_policy_stats = _compute_gumbel_policy_game_stats(records)
        _update_diff_focus_stats(state, diff_focus_stats)
        _update_gumbel_policy_stats(state, gumbel_policy_stats)
        if not game_samples:
            _note_zero_row_game(state, counters)
        # Emitted with or without rows: see _note_zero_row_game.
        _emit_completed_game_batch(
            samples=game_samples, counters=counters,
            game_plies=game_plies, is_cm=is_cm, is_sm=is_sm,
            was_adjudicated=was_adjudicated,
            was_tb_adjudicated=was_tb_adjudicated,
            sf_d6_sum=game_sf_d6_sum, sf_d6_n=game_sf_d6_n,
            diff_focus=diff_focus_stats,
            gumbel_policy=gumbel_policy_stats,
            input_history_encoding=state.game.input_history_encoding,
            history_rep_fix=bool(state.game.history_rep_fix),
            syzygy_outcome_mode=_outcome_rule(state),
            on_game_complete=on_game_complete,
        )
    else:
        game_samples = list(all_samples[sample_start:])
        _update_diff_focus_stats(
            state, _compute_diff_focus_game_stats(records, game_samples),
        )
        _update_gumbel_policy_stats(
            state, _compute_gumbel_policy_game_stats(records),
        )
        if not game_samples:
            _note_zero_row_game(state, counters)

    if on_game_provenance is not None:
        assert provenance is not None
        on_game_provenance(provenance)

    # In continuous mode, samples flow through ``on_game_complete`` and
    # ``all_samples`` would otherwise grow without bound.
    if state.continuous:
        all_samples.clear()


__all__ = ["finalize_game"]
