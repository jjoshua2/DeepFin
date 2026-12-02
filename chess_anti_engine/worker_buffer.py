from __future__ import annotations

import logging
import math
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path

from chess_anti_engine.encoding.lc0 import normalize_lc0_history_encoding
from chess_anti_engine.replay.buffer import ReplaySample
from chess_anti_engine.replay.shard import (
    delete_shard_path,
    LOCAL_SHARD_SUFFIX,
    ShardMeta,
    samples_to_arrays,
    save_local_shard_arrays,
)

log = logging.getLogger(__name__)


@dataclass
class _BufferedUpload:
    samples: list[ReplaySample] = field(default_factory=list)
    model_sha: str | None = None
    model_step: int | None = None
    input_history_encoding: str | None = None
    history_rep_fix: bool | None = None
  # Tablebase outcome rule of the buffered labels (ShardMeta field): part of
  # the buffer's identity, a change flushes rather than mixing.
    syzygy_outcome_mode: str | None = None
  # Opponent difficulty in force when these games were buffered. Part of the
  # buffer's IDENTITY, alongside the model sha: a change flushes rather than
  # mixing, so a shard's recorded difficulty is exact, not an average of two.
  # See ShardMeta.opponent_wdl_regret_limit for why the field exists at all.
    opponent_wdl_regret_limit: float | None = None
    sf_nodes: int | None = None
    games: int = 0
    positions: int = 0
    w: int = 0
    d: int = 0
    l: int = 0
    total_game_plies: int = 0
    adjudicated_games: int = 0
    tb_adjudicated_games: int = 0
    total_draw_games: int = 0
    selfplay_games: int = 0
    selfplay_adjudicated_games: int = 0
    selfplay_draw_games: int = 0
    curriculum_games: int = 0
    curriculum_adjudicated_games: int = 0
    curriculum_draw_games: int = 0
    plies_win: int = 0
    plies_draw: int = 0
    plies_loss: int = 0
    checkmate_games: int = 0
    stalemate_games: int = 0
    sf_d6_sum: float = 0.0
    sf_d6_n: int = 0
    diff_focus_records: int = 0
    diff_focus_kept: int = 0
    diff_focus_keep_prob_sum: float = 0.0
    diff_focus_keep_limited: int = 0
    diff_focus_sample_weight_sum: float = 0.0
    diff_focus_sample_weight_limited: int = 0
    diff_focus_priority_sum: float = 0.0
    diff_focus_priority_sq_sum: float = 0.0
    diff_focus_priority_min: float = float("inf")
    diff_focus_priority_max: float = -float("inf")
    gumbel_policy_diag_n: int = 0
    gumbel_policy_top_prob_sum: float = 0.0
    gumbel_policy_action_prob_sum: float = 0.0
    gumbel_policy_entropy_sum: float = 0.0
    gumbel_policy_eff_moves_sum: float = 0.0
    gumbel_policy_candidate_mass_sum: float = 0.0
    gumbel_policy_non_candidate_top_prob_sum: float = 0.0
    gumbel_policy_argmax_is_candidate_sum: int = 0
    gumbel_policy_argmax_is_action_sum: int = 0
    gumbel_policy_legal_count_sum: int = 0
    gumbel_policy_candidate_count_sum: int = 0
    outcome_stats: dict[str, int] = field(default_factory=dict)
    first_buffered_at_s: float | None = None
    # Lease the buffered games were played under (None = root / untracked).
    # Read for ONE purpose: a counters-only remainder (zero-row games, no rows
    # yet) never joins another trial's games -- see _buffer_add_completed_game.
    trial_id: str | None = None

    def reset(self) -> None:
        import dataclasses as _dc
        fresh = _BufferedUpload()
        for f in _dc.fields(self):
            setattr(self, f.name, getattr(fresh, f.name))


def _trials_conflict(a: str | None, b: str | None) -> bool:
    """Two NAMED trials that differ. The root (``None``/"") never conflicts: a
    single-trial worker moves between its one trial and the root around every
    model swap (``_sync_model`` clears the lease), and that must change nothing."""
    return bool(a) and bool(b) and a != b


# Process-lifetime count of zero-row games dropped at a trial change (see
# _buffer_add_completed_game); every drop logs a WARNING with the running total.
_DROPPED_CROSS_TRIAL_ZERO_ROW: dict[str, int] = {"games": 0, "w": 0, "d": 0, "l": 0}
# Incompatible counters-only remainders cannot be represented as a shard.
_DROPPED_CROSS_MODE_ZERO_ROW = {"games": 0, "w": 0, "d": 0, "l": 0}


def dropped_cross_trial_zero_row_games() -> dict[str, int]:
    return dict(_DROPPED_CROSS_TRIAL_ZERO_ROW)


def _buffer_elapsed_s(*, buf: _BufferedUpload, now_s: float) -> float:
    if buf.first_buffered_at_s is None:
        return 0.0
    return max(0.0, float(now_s) - float(buf.first_buffered_at_s))


def _buffer_should_flush(
    *,
    buf: _BufferedUpload,
    now_s: float,
    last_send_s: float,
    target_positions: int,
    flush_seconds: float,
) -> bool:
    if buf.positions <= 0:
        return False
    if int(target_positions) > 0 and int(buf.positions) >= int(target_positions):
        return True
    return bool(float(flush_seconds) > 0.0 and float(now_s) - float(last_send_s) >= float(flush_seconds))


def _merge_outcome_stats(dst: dict[str, int], src) -> None:
    if not isinstance(src, dict):
        return
    for key, val in src.items():
        key_s = str(key)
        if not re.fullmatch(r"[a-z0-9_]{1,96}", key_s):
            continue
        try:
            val_i = int(val or 0)
        except (TypeError, ValueError):
            continue
        dst[key_s] = int(dst.get(key_s, 0)) + val_i


def _difficulty_matches(
    buf: _BufferedUpload,
    regret: float | None,
    sf_nodes: int | None,
) -> bool:
    """Whether ``buf``'s recorded difficulty is the one now in force.

    ``None`` on the incoming side means "the caller does not track difficulty"
    -- the local/bench paths -- and must not force a flush on every game, so it
    matches anything. A caller that DOES pass values gets an exact comparison,
    including None-vs-value: "no regret limit" and "regret limit 0.0" are
    different opponents, not the same one written two ways.
    """
    if regret is None and sf_nodes is None:
        return True
    same_regret = (
        buf.opponent_wdl_regret_limit is None if regret is None
        else (
            buf.opponent_wdl_regret_limit is not None
            and math.isclose(
                float(buf.opponent_wdl_regret_limit), float(regret),
                rel_tol=0.0, abs_tol=1e-9,
            )
        )
    )
    same_nodes = (
        buf.sf_nodes is None if sf_nodes is None
        else buf.sf_nodes is not None and int(buf.sf_nodes) == int(sf_nodes)
    )
    return same_regret and same_nodes


def _accumulate_game_counters(buf: _BufferedUpload, game_batch) -> None:
    """Fold one CompletedGameBatch's game-level counters into ``buf`` (no rows)."""
    buf.games += int(getattr(game_batch, "games", 0))
    buf.positions += int(getattr(game_batch, "positions", 0))
    buf.w += int(getattr(game_batch, "w", 0))
    buf.d += int(getattr(game_batch, "d", 0))
    buf.l += int(getattr(game_batch, "l", 0))
    buf.total_game_plies += int(getattr(game_batch, "total_game_plies", 0))
    buf.adjudicated_games += int(getattr(game_batch, "adjudicated_games", 0))
    buf.tb_adjudicated_games += int(getattr(game_batch, "tb_adjudicated_games", 0))
    buf.total_draw_games += int(getattr(game_batch, "total_draw_games", 0))
    buf.selfplay_games += int(getattr(game_batch, "selfplay_games", 0))
    buf.selfplay_adjudicated_games += int(getattr(game_batch, "selfplay_adjudicated_games", 0))
    buf.selfplay_draw_games += int(getattr(game_batch, "selfplay_draw_games", 0))
    buf.curriculum_games += int(getattr(game_batch, "curriculum_games", 0))
    buf.curriculum_adjudicated_games += int(getattr(game_batch, "curriculum_adjudicated_games", 0))
    buf.curriculum_draw_games += int(getattr(game_batch, "curriculum_draw_games", 0))
    buf.plies_win += int(getattr(game_batch, "plies_win", 0))
    buf.plies_draw += int(getattr(game_batch, "plies_draw", 0))
    buf.plies_loss += int(getattr(game_batch, "plies_loss", 0))
    buf.checkmate_games += int(getattr(game_batch, "checkmate_games", 0))
    buf.stalemate_games += int(getattr(game_batch, "stalemate_games", 0))
    buf.sf_d6_sum += float(getattr(game_batch, "sf_d6_sum", 0.0))
    buf.sf_d6_n += int(getattr(game_batch, "sf_d6_n", 0))
    old_diff_records = int(buf.diff_focus_records)
    incoming_diff_records = int(getattr(game_batch, "diff_focus_records", 0))
    buf.diff_focus_records += incoming_diff_records
    buf.diff_focus_kept += int(getattr(game_batch, "diff_focus_kept", 0))
    buf.diff_focus_keep_prob_sum += float(getattr(game_batch, "diff_focus_keep_prob_sum", 0.0))
    buf.diff_focus_keep_limited += int(getattr(game_batch, "diff_focus_keep_limited", 0))
    buf.diff_focus_sample_weight_sum += float(getattr(game_batch, "diff_focus_sample_weight_sum", 0.0))
    buf.diff_focus_sample_weight_limited += int(
        getattr(game_batch, "diff_focus_sample_weight_limited", 0),
    )
    buf.diff_focus_priority_sum += float(getattr(game_batch, "diff_focus_priority_sum", 0.0))
    buf.diff_focus_priority_sq_sum += float(getattr(game_batch, "diff_focus_priority_sq_sum", 0.0))
    if incoming_diff_records > 0:
        incoming_min = float(getattr(game_batch, "diff_focus_priority_min", 0.0))
        incoming_max = float(getattr(game_batch, "diff_focus_priority_max", 0.0))
        if old_diff_records <= 0:
            buf.diff_focus_priority_min = incoming_min
            buf.diff_focus_priority_max = incoming_max
        else:
            buf.diff_focus_priority_min = min(float(buf.diff_focus_priority_min), incoming_min)
            buf.diff_focus_priority_max = max(float(buf.diff_focus_priority_max), incoming_max)
    buf.gumbel_policy_diag_n += int(getattr(game_batch, "gumbel_policy_diag_n", 0))
    buf.gumbel_policy_top_prob_sum += float(getattr(game_batch, "gumbel_policy_top_prob_sum", 0.0))
    buf.gumbel_policy_action_prob_sum += float(
        getattr(game_batch, "gumbel_policy_action_prob_sum", 0.0),
    )
    buf.gumbel_policy_entropy_sum += float(getattr(game_batch, "gumbel_policy_entropy_sum", 0.0))
    buf.gumbel_policy_eff_moves_sum += float(
        getattr(game_batch, "gumbel_policy_eff_moves_sum", 0.0),
    )
    buf.gumbel_policy_candidate_mass_sum += float(
        getattr(game_batch, "gumbel_policy_candidate_mass_sum", 0.0),
    )
    buf.gumbel_policy_non_candidate_top_prob_sum += float(
        getattr(game_batch, "gumbel_policy_non_candidate_top_prob_sum", 0.0),
    )
    buf.gumbel_policy_argmax_is_candidate_sum += int(
        getattr(game_batch, "gumbel_policy_argmax_is_candidate_sum", 0),
    )
    buf.gumbel_policy_argmax_is_action_sum += int(
        getattr(game_batch, "gumbel_policy_argmax_is_action_sum", 0),
    )
    buf.gumbel_policy_legal_count_sum += int(
        getattr(game_batch, "gumbel_policy_legal_count_sum", 0),
    )
    buf.gumbel_policy_candidate_count_sum += int(
        getattr(game_batch, "gumbel_policy_candidate_count_sum", 0),
    )
    _merge_outcome_stats(buf.outcome_stats, getattr(game_batch, "outcome_stats", None))


def _buffer_add_completed_game(
    *,
    buf: _BufferedUpload,
    game_batch,
    now_s: float,
    model_sha: str,
    model_step: int,
    opponent_wdl_regret_limit: float | None = None,
    sf_nodes: int | None = None,
    max_positions: int = 0,
    buffered_positions_offset: int = 0,
    trial_id: str | None = None,
) -> None:
    incoming_trial = str(trial_id) if trial_id else None
    if buf.positions <= 0 and buf.games > 0 and _trials_conflict(buf.trial_id, incoming_trial):
        # ⚑ A counters-only remainder (zero-row games, no rows) from ANOTHER
        # trial: the lease moved before a row-bearing game could carry it. It
        # would otherwise merge into this trial's first shard -- built from
        # this trial's games, so judged NON-stale -- and land in its PID
        # sample. No counters-only upload exists to send it to its own trial
        # (`samples_to_arrays` refuses an empty shard), so it is dropped,
        # COUNTED and logged. (Counters riding WITH rows follow those rows,
        # exactly like the rows themselves: the existing model-sha staleness
        # rule judges them.)
        for key, val in (("games", buf.games), ("w", buf.w), ("d", buf.d), ("l", buf.l)):
            _DROPPED_CROSS_TRIAL_ZERO_ROW[key] += int(val)
        log.warning(
            "dropping %d zero-row game(s) (w=%d d=%d l=%d) buffered for trial %s: "
            "the lease moved to trial %s before a row-bearing game could carry them "
            "(process total dropped: %s)",
            int(buf.games), int(buf.w), int(buf.d), int(buf.l), buf.trial_id,
            incoming_trial, dict(_DROPPED_CROSS_TRIAL_ZERO_ROW),
        )
        buf.reset()
    if incoming_trial and not buf.trial_id:
        buf.trial_id = incoming_trial
    raw_mode = getattr(game_batch, "syzygy_outcome_mode", None)
    incoming_mode = None if raw_mode is None else str(raw_mode)
    has_rows = (getattr(game_batch, "positions", 0) > 0
                and bool(getattr(game_batch, "samples", None)))
    has_games = int(getattr(game_batch, "games", 0)) > 0
    if not has_rows and has_games and buf.positions > 0 and buf.syzygy_outcome_mode != incoming_mode:
        raise ValueError("buffered upload model metadata mismatch")
    if has_rows:
        new_positions = int(getattr(game_batch, "positions", 0))
        total_buffered = int(buffered_positions_offset) + int(buf.positions)
        if max_positions > 0 and total_buffered + new_positions > int(max_positions):
            log.warning("upload buffer at %d positions; dropping %d-position game batch (cap=%d)",
                        total_buffered, new_positions, int(max_positions))
            return
    if (has_rows or has_games) and buf.positions <= 0 and buf.games > 0 and buf.syzygy_outcome_mode != incoming_mode:
        for key, val in (("games", buf.games), ("w", buf.w), ("d", buf.d), ("l", buf.l)):
            _DROPPED_CROSS_MODE_ZERO_ROW[key] += int(val)
        log.warning("dropping %d zero-row games at tablebase mode change %s -> %s (total %s)",
                    buf.games, buf.syzygy_outcome_mode, incoming_mode, dict(_DROPPED_CROSS_MODE_ZERO_ROW))
        buf.reset()
        buf.trial_id = incoming_trial
    if not has_rows:
        if has_games:
            if buf.positions <= 0:
                buf.syzygy_outcome_mode = incoming_mode
            # Empty shards are not accepted, so these counters travel with
            # the next shard under the same trial and outcome rule. Model and
            # difficulty do not affect the provenance of these absent rows.
            _accumulate_game_counters(buf, game_batch)
        return
    incoming_rep_fix = bool(getattr(game_batch, "history_rep_fix", False))
    if buf.positions > 0:
        game_input_history = getattr(game_batch, "input_history_encoding", None)
        incoming_history = (
            normalize_lc0_history_encoding(str(game_input_history))
            if game_input_history is not None
            else None
        )
        if (
            str(buf.model_sha or "") != str(model_sha)
            or int(buf.model_step or 0) != int(model_step)
  # Difficulty is part of the buffer's identity, for the same reason the
  # model sha is: the shard records ONE value for it, so two values in
  # one shard would make the record a lie. The levers are live-applied
  # (worker._RECO_LIVE_KEYS), so they CAN move without the sha moving --
  # a flush here is the only thing standing between that and a shard
  # whose stated difficulty is neither of the two it actually played.
            or not _difficulty_matches(buf, opponent_wdl_regret_limit, sf_nodes)
            or (
                incoming_history is not None
                and buf.input_history_encoding is not None
                and str(buf.input_history_encoding) != incoming_history
            )
            or (
                buf.history_rep_fix is not None
                and bool(buf.history_rep_fix) != incoming_rep_fix
            )
            or buf.syzygy_outcome_mode != incoming_mode
        ):
            raise ValueError("buffered upload model metadata mismatch")
        if incoming_history is not None and buf.input_history_encoding is None:
            buf.input_history_encoding = incoming_history
        if buf.history_rep_fix is None:
            buf.history_rep_fix = incoming_rep_fix
    else:
        buf.model_sha = str(model_sha)
        buf.model_step = int(model_step)
        buf.opponent_wdl_regret_limit = (
            float(opponent_wdl_regret_limit)
            if opponent_wdl_regret_limit is not None else None
        )
        buf.sf_nodes = int(sf_nodes) if sf_nodes is not None else None
        game_input_history = getattr(game_batch, "input_history_encoding", None)
        if game_input_history is not None:
            buf.input_history_encoding = normalize_lc0_history_encoding(str(game_input_history))
        buf.history_rep_fix = incoming_rep_fix
        buf.syzygy_outcome_mode = incoming_mode
    if buf.first_buffered_at_s is None:
        buf.first_buffered_at_s = float(now_s)
    buf.samples.extend(game_batch.samples)
    _accumulate_game_counters(buf, game_batch)


def _pending_elapsed_path(shard_path: Path) -> Path:
    return shard_path.with_suffix(shard_path.suffix + ".elapsed_s")


def _flush_upload_buffer_to_pending(
    *,
    pending_dir: Path,
    username: str,
    buf: _BufferedUpload,
    now_s: float,
    trial_id: str | None = None,
) -> tuple[Path | None, float]:
    if buf.positions <= 0 or not buf.samples:
        return None, 0.0
    model_sha = str(buf.model_sha or "")
    if not model_sha:
        raise ValueError("buffered upload missing model sha")
    if buf.model_step is None:
        raise ValueError("buffered upload missing model step")
    ts = int(now_s)
    token = secrets.token_hex(4)
    shard_path = pending_dir / (
        f"{ts}_{model_sha[:8]}_{buf.games}g_{buf.positions}p_{token}{LOCAL_SHARD_SUFFIX}"
    )
    elapsed_s = _buffer_elapsed_s(buf=buf, now_s=now_s)
    meta = ShardMeta(
        username=str(username),
        run_id=(str(trial_id).strip() if trial_id is not None else "") or None,
        generated_at_unix=ts,
        model_sha256=str(model_sha),
        model_step=int(buf.model_step),
        input_history_encoding=buf.input_history_encoding,
        history_rep_fix=bool(buf.history_rep_fix or False),
        syzygy_outcome_mode=buf.syzygy_outcome_mode,
  # Exact, not an average: _difficulty_matches forces a flush before two
  # difficulties can share a buffer.
        opponent_wdl_regret_limit=(
            float(buf.opponent_wdl_regret_limit)
            if buf.opponent_wdl_regret_limit is not None else None
        ),
        sf_nodes=int(buf.sf_nodes) if buf.sf_nodes is not None else None,
        games=int(buf.games),
        positions=int(buf.positions),
        wins=int(buf.w),
        draws=int(buf.d),
        losses=int(buf.l),
        total_game_plies=int(buf.total_game_plies),
        adjudicated_games=int(buf.adjudicated_games),
        tb_adjudicated_games=int(buf.tb_adjudicated_games),
        total_draw_games=int(buf.total_draw_games),
        selfplay_games=int(buf.selfplay_games),
        selfplay_adjudicated_games=int(buf.selfplay_adjudicated_games),
        selfplay_draw_games=int(buf.selfplay_draw_games),
        curriculum_games=int(buf.curriculum_games),
        curriculum_adjudicated_games=int(buf.curriculum_adjudicated_games),
        curriculum_draw_games=int(buf.curriculum_draw_games),
        plies_win=int(buf.plies_win),
        plies_draw=int(buf.plies_draw),
        plies_loss=int(buf.plies_loss),
        checkmate_games=int(buf.checkmate_games),
        stalemate_games=int(buf.stalemate_games),
        sf_d6_sum=float(buf.sf_d6_sum),
        sf_d6_n=int(buf.sf_d6_n),
        diff_focus_records=int(buf.diff_focus_records),
        diff_focus_kept=int(buf.diff_focus_kept),
        diff_focus_keep_prob_sum=float(buf.diff_focus_keep_prob_sum),
        diff_focus_keep_limited=int(buf.diff_focus_keep_limited),
        diff_focus_sample_weight_sum=float(buf.diff_focus_sample_weight_sum),
        diff_focus_sample_weight_limited=int(buf.diff_focus_sample_weight_limited),
        diff_focus_priority_sum=float(buf.diff_focus_priority_sum),
        diff_focus_priority_sq_sum=float(buf.diff_focus_priority_sq_sum),
        diff_focus_priority_min=(
            float(buf.diff_focus_priority_min) if int(buf.diff_focus_records) > 0 else 0.0
        ),
        diff_focus_priority_max=(
            float(buf.diff_focus_priority_max) if int(buf.diff_focus_records) > 0 else 0.0
        ),
        gumbel_policy_diag_n=int(buf.gumbel_policy_diag_n),
        gumbel_policy_top_prob_sum=float(buf.gumbel_policy_top_prob_sum),
        gumbel_policy_action_prob_sum=float(buf.gumbel_policy_action_prob_sum),
        gumbel_policy_entropy_sum=float(buf.gumbel_policy_entropy_sum),
        gumbel_policy_eff_moves_sum=float(buf.gumbel_policy_eff_moves_sum),
        gumbel_policy_candidate_mass_sum=float(buf.gumbel_policy_candidate_mass_sum),
        gumbel_policy_non_candidate_top_prob_sum=float(
            buf.gumbel_policy_non_candidate_top_prob_sum,
        ),
        gumbel_policy_argmax_is_candidate_sum=int(buf.gumbel_policy_argmax_is_candidate_sum),
        gumbel_policy_argmax_is_action_sum=int(buf.gumbel_policy_argmax_is_action_sum),
        gumbel_policy_legal_count_sum=int(buf.gumbel_policy_legal_count_sum),
        gumbel_policy_candidate_count_sum=int(buf.gumbel_policy_candidate_count_sum),
        outcome_stats=dict(buf.outcome_stats),
    )
    arrs = samples_to_arrays(list(buf.samples))
    elapsed_path = _pending_elapsed_path(shard_path)
    try:
        save_local_shard_arrays(shard_path, arrs=arrs, meta=meta)
        elapsed_path.write_text(f"{float(elapsed_s):.6f}\n", encoding="utf-8")
    except BaseException:
        delete_shard_path(shard_path)
        elapsed_path.unlink(missing_ok=True)
        raise
    buf.reset()
    return shard_path, float(elapsed_s)


def _maybe_flush_upload_buffer(
    *,
    pending_dir: Path,
    username: str,
    buf: _BufferedUpload,
    now_s: float,
    last_send_s: float,
    target_positions: int,
    flush_seconds: float,
    force: bool = False,
    trial_id: str | None = None,
) -> tuple[Path | None, float]:
    if not force and not _buffer_should_flush(
        buf=buf,
        now_s=now_s,
        last_send_s=last_send_s,
        target_positions=target_positions,
        flush_seconds=flush_seconds,
    ):
        return None, 0.0
    return _flush_upload_buffer_to_pending(
        pending_dir=pending_dir,
        username=username,
        buf=buf,
        now_s=now_s,
        trial_id=trial_id,
    )
