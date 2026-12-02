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
    # Trial the buffered games were played for (None = the root trial), set
    # by the first game of a TRIAL-SCOPED caller (the worker). When
    # ``trial_scoped``: a counters-only remainder never joins another trial's
    # games (_buffer_add_completed_game) and a shard is written only under
    # its own trial (_flush_upload_buffer_to_pending).
    trial_id: str | None = None
    trial_scoped: bool = False

    def reset(self) -> None:
        import dataclasses as _dc
        fresh = _BufferedUpload()
        for f in _dc.fields(self):
            setattr(self, f.name, getattr(fresh, f.name))


class _TrialUntracked:
    """Default of ``_buffer_add_completed_game(trial_id=...)``: the caller
    (bench, local, older tests) does not scope its buffer to a trial."""


_TRIAL_UNTRACKED = _TrialUntracked()


def _trials_conflict(a: str | None, b: str | None) -> bool:
    """Two NAMED trials that differ. ``None``/"" is the root (unleased) route:
    a leased worker between model swaps has no trial yet (``_sync_model``
    clears it) and the next lease names the trial its games go to, so the root
    never conflicts. That keeps the single-trial production path -- which only
    ever moves between its one trial and the root -- exactly as before."""
    return bool(a) and bool(b) and a != b


# Process-lifetime count of games (and their rows) dropped because they were
# played for a trial the worker no longer leases and cannot be delivered to it:
# a counters-only remainder at a trial change (_buffer_add_completed_game) or a
# buffer flushed under another trial's lease (_flush_upload_buffer_to_pending).
# Every drop logs a WARNING carrying this running total.
_DROPPED_CROSS_TRIAL: dict[str, int] = {"games": 0, "rows": 0, "w": 0, "d": 0, "l": 0}


def dropped_cross_trial_games() -> dict[str, int]:
    return dict(_DROPPED_CROSS_TRIAL)


def _drop_cross_trial_buffer(buf: _BufferedUpload, *, other_trial: str | None, why: str) -> None:
    for key, val in (("games", buf.games), ("rows", buf.positions), ("w", buf.w),
                     ("d", buf.d), ("l", buf.l)):
        _DROPPED_CROSS_TRIAL[key] += int(val)
    log.warning(
        "dropping %d game(s) / %d row(s) (w=%d d=%d l=%d) played for trial %s: %s "
        "trial %s (process total dropped: %s)",
        int(buf.games), int(buf.positions), int(buf.w), int(buf.d), int(buf.l),
        buf.trial_id or "<root>", why, other_trial or "<root>", dict(_DROPPED_CROSS_TRIAL),
    )
    buf.reset()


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
    trial_id: str | None | _TrialUntracked = _TRIAL_UNTRACKED,
) -> None:
    scoped = not isinstance(trial_id, _TrialUntracked)
    incoming_trial = str(trial_id) if scoped and trial_id else None
    trial_conflict = scoped and buf.trial_scoped and _trials_conflict(buf.trial_id, incoming_trial)
    if trial_conflict and buf.positions <= 0 and buf.games > 0:
        # ⚑ A counters-only remainder (zero-row games) from ANOTHER trial: the
        # lease moved. It cannot be delivered to its own trial -- there is no
        # counters-only upload (`samples_to_arrays` refuses an empty shard and
        # the server's compactor skips `positions <= 0`) -- and joining it to
        # this trial's next shard would book trial A's W/D/L into trial B's PID
        # sample. So it is dropped, COUNTED and logged.
        _drop_cross_trial_buffer(buf, other_trial=incoming_trial,
                                 why="no counters-only upload exists and the lease moved to")
        trial_conflict = False
    if trial_conflict:
        # A surviving ROW buffer of another trial must not absorb this game
        # (rows or not): flush first, exactly like a model/difficulty change.
        raise ValueError("buffered upload model metadata mismatch")
    if buf.games <= 0 and buf.positions <= 0:
        buf.trial_id = incoming_trial
        buf.trial_scoped = scoped
    elif scoped and buf.trial_scoped and not buf.trial_id and incoming_trial:
        buf.trial_id = incoming_trial  # the root adopts the first named trial
    if getattr(game_batch, "positions", 0) <= 0 or not getattr(game_batch, "samples", None):
        if int(getattr(game_batch, "games", 0)) > 0:
            # ⚑ A finished game that kept NO row (#1597, owner-approved). Its
            # counters -- above all the W/D/L the PID reads via ingest
            # `matching_w/d/l` -- must be uploaded like any other game's, or
            # the controller's sample silently loses the shortest (decisive)
            # games. There are no rows to write, and an empty shard is
            # refused, so they ride the NEXT flushed shard: no identity check
            # (a zero-row game carries no row whose model/difficulty it could
            # contradict), and every flush path already requires positions > 0,
            # so a counters-only buffer stays put -- across a model swap and a
            # session teardown -- until rows arrive. Lost only if the worker
            # process exits first.
            _accumulate_game_counters(buf, game_batch)
        return
    new_positions = int(getattr(game_batch, "positions", 0))
    total_buffered = int(buffered_positions_offset) + int(buf.positions)
    if max_positions > 0 and total_buffered + new_positions > int(max_positions):
  # Backstop: if flush-to-disk has been failing, drop rather than OOM.
  # Normal flow flushes at upload_target_positions; this cap only bites
  # when something is wrong (disk full, permissions, etc.).
        log.warning(
            "upload buffer at %d positions; dropping %d-position game batch (cap=%d)",
            total_buffered, new_positions, int(max_positions),
        )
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
    shard_trial = str(trial_id).strip() if trial_id is not None else ""
    if buf.trial_scoped and _trials_conflict(buf.trial_id, shard_trial):
        # ⚑ Every counter in a shard -- above all W/D/L, the PID's sample --
        # must belong to the trial (lease) it is written and uploaded under.
        # These games were played for another trial, and the worker learns of
        # the move only after it happened (the lease reply), so they cannot be
        # sent under their own lease any more (the worker flushes and uploads
        # the buffer it holds at that moment BEFORE switching:
        # WorkerSession._retire_trial_buffer). Dropped, counted and logged --
        # never parked in pending/ for a trial that may never come back.
        _drop_cross_trial_buffer(buf, other_trial=shard_trial,
                                 why="the lease it would be uploaded under is")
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
        run_id=shard_trial or None,
        generated_at_unix=ts,
        model_sha256=str(model_sha),
        model_step=int(buf.model_step),
        input_history_encoding=buf.input_history_encoding,
        history_rep_fix=bool(buf.history_rep_fix or False),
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
