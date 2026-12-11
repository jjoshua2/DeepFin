"""Mutable state bundle for ``play_batch``.

Groups the parallel per-slot arrays/lists, shared caches, capability flags,
and stats accumulators that ``play_batch`` threads through every helper.

The C fast paths (``batch_process_ply``, ``batch_encode_146``,
``classify_games``, ``temperature_resample``) consume plain Python lists of
``CBoard`` objects and ``np.int8`` arrays — those layouts are preserved
verbatim so extraction stays zero-cost. Capability handles are
``Callable | None``; callers guard on the boolean ``has_c_ply`` /
``has_classify_c`` flags.

``_StatsAcc`` mirrors ``BatchStats``'s counter field names and exposes
``.to_batch_stats(...)`` to produce the immutable return value.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, overload

import chess
import numpy as np

from chess_anti_engine.inference import BatchEvaluator, LocalModelEvaluator
from chess_anti_engine.replay.buffer import ReplaySample
from chess_anti_engine.selfplay.config import (
    DiffFocusConfig,
    GameConfig,
    OpponentConfig,
    SearchConfig,
    TemperatureConfig,
)
from chess_anti_engine.selfplay.diff_focus_norm import DiffFocusNormalizer
from chess_anti_engine.selfplay.opening import (
    OpeningConfig,
    resolve_slot_opening,
    try_take_sf_refute_opening,
)
from chess_anti_engine.stockfish.pool import StockfishPool
from chess_anti_engine.stockfish.uci import StockfishUCI
from chess_anti_engine.tablebase import SyzygyProbe
from chess_anti_engine.selfplay.strict_tb import StrictSelfplayTablebase, TablebaseWitness
from chess_anti_engine.selfplay.resign import ResignTracker, resign_config_from_game

if TYPE_CHECKING:
    import torch

    from chess_anti_engine.encoding._lc0_ext import CBoard


# Soft-resign thresholds: if the network's win probability stays below
# SOFT_RESIGN_THRESHOLD for SOFT_RESIGN_CONSECUTIVE consecutive plies we
# downweight the sample (but still play it out — anti-engine training
# benefits from learning losing positions).
SOFT_RESIGN_THRESHOLD: float = 0.05
SOFT_RESIGN_CONSECUTIVE: int = 5


# ── Public stats types ──────────────────────────────────────────────────────
# Moved here from manager.py so finalize/network-turn extraction modules can
# construct them without a circular import back through manager.  Manager
# re-exports both names for backward compatibility with external callers
# (worker.py, bench scripts, tests).

@dataclass
class BatchStats:
    games: int
    positions: int
    w: int
    d: int
    l: int
    total_game_plies: int = 0
    adjudicated_games: int = 0
    tb_adjudicated_games: int = 0
    censored_games: int = 0
    total_draw_games: int = 0
    selfplay_games: int = 0
    selfplay_adjudicated_games: int = 0
    selfplay_draw_games: int = 0
    curriculum_games: int = 0
    curriculum_adjudicated_games: int = 0
    curriculum_draw_games: int = 0
    checkmate_games: int = 0
    stalemate_games: int = 0
    plies_win: int = 0
    plies_draw: int = 0
    plies_loss: int = 0

    # Adaptive difficulty PID diagnostics (optional)
    sf_nodes: int | None = None
    sf_nodes_next: int | None = None
    pid_ema_winrate: float | None = None

    # Log-only: mean abs delta of SF's winrate-like eval over 6 plies.
    # When training only on network turns, this is computed between SF reply
    # evals attached to samples t and t+3 (i.e. 6 plies apart).
    sf_eval_delta6: float = 0.0
    sf_eval_delta6_n: int = 0

    diff_focus_records: int = 0
    diff_focus_kept: int = 0
    diff_focus_keep_prob_sum: float = 0.0
    diff_focus_keep_limited: int = 0
    diff_focus_sample_weight_sum: float = 0.0
    diff_focus_sample_weight_limited: int = 0
    diff_focus_priority_sum: float = 0.0
    diff_focus_priority_sq_sum: float = 0.0
    diff_focus_priority_min: float = 0.0
    diff_focus_priority_max: float = 0.0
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


@dataclass
class CompletedGameBatch:
    """One completed game's worth of samples + per-game counters.

    Delivered to ``play_batch``'s ``on_game_complete`` callback for EVERY
    finished game.  Counters mirror the accumulator fields in ``BatchStats`` so
    the driver can sum them up to reconstruct the aggregate stats for the whole
    batch.  ⚑ ``samples`` may be EMPTY (``positions == 0``): a game that kept no
    row is still delivered so its W/D/L reaches the upload (#1597).  A consumer
    must not index ``samples[0]`` without checking.
    """

    samples: list[ReplaySample]
    input_history_encoding: str | None = None
    # Whether the gated repetition-plane fix was active when these samples
    # were encoded — part of shard identity alongside input_history_encoding.
    history_rep_fix: bool = False
    # The tablebase outcome rule the labels were produced under (ShardMeta
    # field of the same name): the game's ``syzygy_outcome_mode``, or "none"
    # without a tablebase path. None only from producers predating the field.
    syzygy_outcome_mode: str | None = None
    games: int = 1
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
    checkmate_games: int = 0
    stalemate_games: int = 0
    plies_win: int = 0
    plies_draw: int = 0
    plies_loss: int = 0
    # SF eval delta over 6-ply lookahead, summed over the (t, t+6) pairs in
    # this game's records. Aggregated across the shard for a single
    # sf_eval_delta6 mean reported in TensorBoard.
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
    diff_focus_priority_min: float = 0.0
    diff_focus_priority_max: float = 0.0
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


@overload
def _owned(arr: np.ndarray) -> np.ndarray: ...
@overload
def _owned(arr: None) -> None: ...


def _owned(arr: np.ndarray | None) -> np.ndarray | None:
    """Return ``arr`` owning its data, copying only when it is a view.

    A record that stores a row view (``batch[j]``) keeps the WHOLE parent
    batch array alive until the record's game finalizes — for the (N, 175,
    8, 8) eval batches that is up to ~50 MB pinned per stored 44.8 KB row.
    """
    if arr is None or arr.base is None:
        return arr
    return arr.copy()


class _NetRecord:
    """Per-ply sample record.  Uses ``__slots__`` to avoid dict overhead."""
    __slots__ = (
        "gumbel_policy_diag",
        "has_policy",
        "is_sf_outcome_only",
        "is_sf_refute_opp",
        "keep_prob",
        "legal_mask",
        "move_offset",
        "net_wdl_est",
        "played_action",
        "ply_index",
        "policy_probs",
        "pos_hash",
        "pov_color",
        "prior_top1_index",
        "prior_top1_prob",
        "priority",
        "priority_policy_kl",
        "priority_q_delta",
        "relations",
        "root_stats",
        "sample_weight",
        "search_budget",
        "search_wdl_est",
        "sf_label_meta",
        "sf_legal_mask",
        "sf_move_index",
        "sf_multipv_raw",
        "sf_played_move_index",
        "sf_played_rank",
        "sf_played_regret",
        "sf_policy_target",
        "sf_wdl",
        "sf_wdl_original",
        "x",
        "x_lc0_root",
    )

    x: np.ndarray
    policy_probs: np.ndarray
    net_wdl_est: np.ndarray
    search_wdl_est: np.ndarray
    x_lc0_root: np.ndarray | None
    relations: np.ndarray | None
    pov_color: bool
    ply_index: int
    # Number of moves in ``move_idx_history`` played BEFORE this record's
    # position. The one piece of bookkeeping that lets selfplay/resume.py
    # re-encode ``x`` from a replayed move list instead of persisting the
    # 44.8 KB of planes: it names the exact position each record was taken at,
    # without relying on ply_index. ``ply_index`` is absolute game ply on BOTH
    # play paths, but it still cannot serve here: it counts from the start of
    # the GAME, while this counts from the start of ``move_idx_history``, and a
    # seeded opening puts those two origins an arbitrary number of plies apart.
    # -1 = not tracked; such a game is never resumed.
    move_offset: int
    # ``CBoard.zobrist_hash`` of the position this record was taken at, read at
    # capture time. selfplay/resume.py checks it after replaying the move list:
    # without it, a move list that is off by one still replays to legal
    # positions of the right colour and would hand mislabeled planes to the
    # replay buffer in silence. 0 = not tracked.
    pos_hash: int
    has_policy: bool
    priority: float
    priority_policy_kl: float | None
    priority_q_delta: float | None
    sample_weight: float
    keep_prob: float
    legal_mask: np.ndarray | None
    sf_policy_target: np.ndarray | None
    sf_move_index: int | None
    sf_wdl: np.ndarray | None
    # Pre-escalation label (record POV), set ONLY when sf_label_escalate_*
    # replaced sf_wdl with a deep re-search — preserved so the blind-spot
    # harvester judges the ORIGINAL gap (see blindspot_harvest._harvest_sf_wdl)
    # and finalize can count materially-moved labels. Never emitted to replay.
    sf_wdl_original: np.ndarray | None
    sf_multipv_raw: np.ndarray | None
    sf_label_meta: np.ndarray | None
    sf_played_move_index: int | None
    sf_played_rank: int | None
    sf_played_regret: float | None
    # Raw root policy prior top-1 (full 4672 action id) and its prior mass,
    # read off the net's logits BEFORE search re-ranks them. Same theta as the
    # move search then chose, by construction -- that pairing is the whole
    # point, and it exists nowhere else once policy_probs (the SEARCH-improved
    # target) is the only thing that reaches a shard. None when
    # GameConfig.record_prior_top1 is off, and on rows with no net prior at all
    # (the SF-refute opponent row built in selfplay/stockfish_turn.py).
    # ⚑ prior_top1_prob is a softmax at T = 1.0 over the legal moves: the NET's
    # mass on that move, NOT the mass search seeded its tree with (search
    # divides the root logits by gumbel_policy_temp, production 1.5, so the
    # search's prior is flatter and this number is the higher of the two). The
    # INDEX is unaffected -- argmax is temperature-invariant. Rationale for
    # storing the untempered one: selfplay/network_turn._prior_top1.
    prior_top1_index: int | None
    prior_top1_prob: float | None
    sf_legal_mask: np.ndarray | None
    gumbel_policy_diag: dict[str, float] | None
    # SF-refute opp row: this record is the SF-to-move position of a refute ply
    # (not a net turn). finalize builds it via a dedicated minimal-target path
    # (main policy + wdl/sf_wdl only); every other head is masked. Default False
    # keeps ordinary net-turn records untouched.
    is_sf_refute_opp: bool
    is_sf_outcome_only: bool
    # GameConfig.record_root_stats only (default None): the
    # mcts.gumbel_c.RootSearchStats this row's policy target was built from,
    # and the full-4672 action actually played (after move temperature).
    # Never persisted by selfplay/resume.py; a resumed record has None.
    root_stats: Any
    played_action: int | None
    # Simulations this ply ran (full vs fast budget); record_root_stats only.
    search_budget: int | None

    def __init__(
        self, x: np.ndarray, policy_probs: np.ndarray,
        net_wdl_est: np.ndarray, search_wdl_est: np.ndarray,
        pov_color, ply_index, has_policy, priority,
        sample_weight, keep_prob, legal_mask: np.ndarray | None = None,
        sf_policy_target: np.ndarray | None = None, sf_move_index=None,
        sf_wdl: np.ndarray | None = None,
        x_lc0_root: np.ndarray | None = None,
        relations: np.ndarray | None = None,
        priority_policy_kl=None, priority_q_delta=None,
        gumbel_policy_diag=None, move_offset=-1, pos_hash=0,
    ):
        # Every array field is stored OWNED (see _owned): callers pass rows of
        # (N, ...) batch arrays (`c_x[j]`, `xs_batch[j]`, broker-response
        # rows), and a stored view pins its whole parent batch until this
        # record's game finalizes. 2026-08-07: with ~16 slots x hundreds of
        # in-flight plies that pinned tens of GB per worker and OOM-killed the
        # trainer. The x_lc0_root call sites already copied for exactly this
        # reason; this makes the record itself enforce it.
        self.x = _owned(x)
        self.policy_probs = _owned(policy_probs)
        self.net_wdl_est = _owned(net_wdl_est)
        self.search_wdl_est = _owned(search_wdl_est)
        self.x_lc0_root = _owned(x_lc0_root)
        self.relations = _owned(relations)
        self.pov_color = pov_color
        self.ply_index = ply_index
        self.move_offset = int(move_offset)
        self.pos_hash = int(pos_hash)
        self.has_policy = has_policy
        self.priority = priority
        self.priority_policy_kl = priority_policy_kl
        self.priority_q_delta = priority_q_delta
        self.sample_weight = sample_weight
        self.keep_prob = keep_prob
        self.legal_mask = _owned(legal_mask)
        self.sf_policy_target = _owned(sf_policy_target)
        self.sf_move_index = sf_move_index
        self.sf_wdl = _owned(sf_wdl)
        self.sf_wdl_original = None
        self.sf_multipv_raw = None
        self.sf_label_meta = None
        self.sf_played_move_index = None
        self.sf_played_rank = None
        self.sf_played_regret = None
        self.prior_top1_index = None
        self.prior_top1_prob = None
        self.sf_legal_mask = None
        self.gumbel_policy_diag = gumbel_policy_diag
        self.is_sf_refute_opp = False
        self.is_sf_outcome_only = False
        self.root_stats = None
        self.played_action = None
        self.search_budget = None


@dataclass
class _StatsAcc:
    """Mutable accumulator for per-game counters.

    Field names match ``BatchStats`` so ``to_batch_stats`` is a near-direct
    copy.  Replaces the ``_st_*`` locals + 8 ``nonlocal`` declarations that
    previously threaded these counters through ``_finalize_game``.
    """

    w: int = 0
    d: int = 0
    l: int = 0
    total_game_plies: int = 0
    adjudicated_games: int = 0
    tb_adjudicated_games: int = 0
    censored_games: int = 0
    total_draw_games: int = 0
    selfplay_games: int = 0
    selfplay_adjudicated_games: int = 0
    selfplay_draw_games: int = 0
    curriculum_games: int = 0
    curriculum_adjudicated_games: int = 0
    curriculum_draw_games: int = 0
    checkmate_games: int = 0
    stalemate_games: int = 0
    plies_win: int = 0
    plies_draw: int = 0
    plies_loss: int = 0

    # Log-only volatility metric: SF winrate delta across 6 plies.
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
    diff_focus_priority_min: float = 0.0
    diff_focus_priority_max: float = 0.0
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

    def to_batch_stats(
        self, *, games: int, positions: int, sf_nodes: int | None,
    ) -> BatchStats:
        """Snapshot the accumulator into an immutable ``BatchStats``.

        ``games`` and ``positions`` come from the driver (``play_batch``);
        ``sf_nodes`` is read from the stockfish object at return time.
        The PID diagnostics are always ``None`` for the base run — the
        outer worker sets them after its adaptive-difficulty controller
        finishes its update.
        """
        mean_sf_d6 = (
            float(self.sf_d6_sum / max(1, self.sf_d6_n)) if self.sf_d6_n > 0 else 0.0
        )
        return BatchStats(
            games=int(games),
            positions=int(positions),
            w=self.w,
            d=self.d,
            l=self.l,
            total_game_plies=int(self.total_game_plies),
            adjudicated_games=int(self.adjudicated_games),
            tb_adjudicated_games=int(self.tb_adjudicated_games),
            censored_games=int(self.censored_games),
            total_draw_games=int(self.total_draw_games),
            selfplay_games=int(self.selfplay_games),
            selfplay_adjudicated_games=int(self.selfplay_adjudicated_games),
            selfplay_draw_games=int(self.selfplay_draw_games),
            curriculum_games=int(self.curriculum_games),
            curriculum_adjudicated_games=int(self.curriculum_adjudicated_games),
            curriculum_draw_games=int(self.curriculum_draw_games),
            checkmate_games=int(self.checkmate_games),
            stalemate_games=int(self.stalemate_games),
            plies_win=int(self.plies_win),
            plies_draw=int(self.plies_draw),
            plies_loss=int(self.plies_loss),
            sf_nodes=sf_nodes if (sf_nodes is not None and sf_nodes > 0) else None,
            sf_nodes_next=None,
            pid_ema_winrate=None,
            sf_eval_delta6=mean_sf_d6,
            sf_eval_delta6_n=int(self.sf_d6_n),
            diff_focus_records=int(self.diff_focus_records),
            diff_focus_kept=int(self.diff_focus_kept),
            diff_focus_keep_prob_sum=float(self.diff_focus_keep_prob_sum),
            diff_focus_keep_limited=int(self.diff_focus_keep_limited),
            diff_focus_sample_weight_sum=float(self.diff_focus_sample_weight_sum),
            diff_focus_sample_weight_limited=int(self.diff_focus_sample_weight_limited),
            diff_focus_priority_sum=float(self.diff_focus_priority_sum),
            diff_focus_priority_sq_sum=float(self.diff_focus_priority_sq_sum),
            diff_focus_priority_min=float(self.diff_focus_priority_min),
            diff_focus_priority_max=float(self.diff_focus_priority_max),
            gumbel_policy_diag_n=int(self.gumbel_policy_diag_n),
            gumbel_policy_top_prob_sum=float(self.gumbel_policy_top_prob_sum),
            gumbel_policy_action_prob_sum=float(self.gumbel_policy_action_prob_sum),
            gumbel_policy_entropy_sum=float(self.gumbel_policy_entropy_sum),
            gumbel_policy_eff_moves_sum=float(self.gumbel_policy_eff_moves_sum),
            gumbel_policy_candidate_mass_sum=float(self.gumbel_policy_candidate_mass_sum),
            gumbel_policy_non_candidate_top_prob_sum=float(
                self.gumbel_policy_non_candidate_top_prob_sum,
            ),
            gumbel_policy_argmax_is_candidate_sum=int(self.gumbel_policy_argmax_is_candidate_sum),
            gumbel_policy_argmax_is_action_sum=int(self.gumbel_policy_argmax_is_action_sum),
            gumbel_policy_legal_count_sum=int(self.gumbel_policy_legal_count_sum),
            gumbel_policy_candidate_count_sum=int(self.gumbel_policy_candidate_count_sum),
            outcome_stats=dict(self.outcome_stats),
        )


@dataclass
class _CExtensionCaps:
    """C extension probes consumed by ``SelfplayState.create``."""
    mcts_tree: Any
    has_c_ply: bool
    has_classify_c: bool
    c_process_ply: Callable[..., Any] | None
    batch_enc_146: Callable[..., Any] | None
    batch_enc_146_lc0_root: Callable[..., Any] | None
    batch_enc_146_lc0_root_legacy_meta: Callable[..., Any] | None
    batch_enc_146_bf16: Callable[..., Any] | None
    batch_enc_146_lc0_root_bf16: Callable[..., Any] | None
    batch_enc_146_lc0_root_legacy_meta_bf16: Callable[..., Any] | None
    c_classify: Callable[..., Any] | None
    c_temp_resample: Callable[..., Any] | None


def _init_color_and_selfplay_arrays(
    batch_size: int, *, rng: np.random.Generator, selfplay_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Alternate net color per slot; roll selfplay vs curriculum per slot."""
    net_color_arr = np.array(
        [1 if (i % 2 == 0) else 0 for i in range(batch_size)],
        dtype=np.int8,
    )
    sp_frac = max(0.0, min(1.0, float(selfplay_fraction)))
    selfplay_arr = np.array(
        [1 if rng.random() < sp_frac else 0 for _ in range(batch_size)],
        dtype=np.int8,
    )
    return net_color_arr, selfplay_arr


def _validate_per_game_streams(
    *, game: GameConfig, opening: OpeningConfig, target: int, continuous: bool,
    fen_dole_queue: list[str] | None, fen_sf_refute_queue: list[str] | None,
    doled_game_indices: Sequence[int] | None,
) -> None:
    """Per-game RNG streams key every game by the index of the doled opening it
    plays, so every game must be one: a finite call, slots initially selfplay (an opt-in doled opponent is
    assigned after the opening is drawn), and
    exactly one index per queued opening. The tablebase-adjudication roll also
    draws from the shared stream, so it must be certain (fraction 1.0)."""
    if continuous:
        raise ValueError("per-game RNG streams need a finite play_batch")
    if float(game.selfplay_fraction) != 1.0:
        raise ValueError("per-game RNG streams need selfplay_fraction 1.0 (a curriculum game draws from the "
                         "shared stream)")
    if game.doled_stockfish_one_in and not opening.opening_fen_selfplay_only:
        raise ValueError("mixed doled mode requires the ordinary doled opening path")
    if fen_sf_refute_queue:
        raise ValueError("per-game RNG streams do not cover SF-refute openings")
    if bool(game.syzygy_adjudicate) and float(game.syzygy_adjudicate_fraction) < 1.0:
        raise ValueError("per-game RNG streams need syzygy_adjudicate_fraction 1.0 (the per-game tablebase-"
                         "adjudication roll in recycle_slot draws from the shared stream)")
    if fen_dole_queue is None or int(opening.opening_fen_dole_per_iter) <= 0 or not opening.opening_fen_list_path:
        raise ValueError("per-game RNG streams need every game drawn from fen_dole_queue")
    if doled_game_indices is None or len(doled_game_indices) != len(fen_dole_queue):
        raise ValueError("per-game RNG streams need one doled_game_indices entry per queued opening")
    if len(doled_game_indices) != int(target):
        raise ValueError(f"per-game RNG streams: {len(doled_game_indices)} doled game indices for a target of "
                         f"{target} games")


def _unbound_game_rngs(n: int) -> list[np.random.Generator | None]:
    return [None] * n


def _index_forced_prefixes(
    prefixes: Mapping[int, Sequence[Mapping[str, Any]]] | None,
) -> dict[int, dict[int, dict[str, Any]]] | None:
    """Forced prefixes by dole index then board ply; the highest ply is marked ``last``."""
    if not prefixes:
        return None
    out: dict[int, dict[int, dict[str, Any]]] = {}
    for index, entries in prefixes.items():
        plies = {int(e["p"]): dict(e) for e in entries}
        if len(plies) != len(entries):
            raise ValueError(f"forced prefix of game {index} journals a ply twice")
        if plies:
            plies[max(plies)]["last"] = True
            out[int(index)] = plies
    return out


def _fenlist_net_color(source: str, board: chess.Board, cfg: OpeningConfig) -> int | None:
    """Net color (1=white, 0=black) for a fenlist-seeded slot: the net faces the
    FEN's side to move — the seat that historically blundered. None when the slot
    is not a fenlist seed or the feature is off, so the caller keeps its default
    alternating color. Shared by create() and recycle_slot() so the rule can't
    drift between fresh and recycled slots (Codex review, PR #108).
    """
    if source.startswith("fenlist") and cfg.opening_fen_net_side_to_move:
        return 1 if board.turn else 0
    return None


def _init_tb_state(
    batch_size: int, *, rng: np.random.Generator, game: GameConfig,
) -> tuple[SyzygyProbe | None, list[str | None], np.ndarray]:
    """Build TB probe + per-slot result/adjudicate-roll arrays.

    When ``syzygy_adjudicate`` is on, end games early at the first TB-eligible
    position (saves compute on known-result endgames). When ``syzygy_in_search``
    is on, the probe is also passed to MCTS to override NN wdl logits at
    TB-eligible leaves. The per-slot adjudicate roll lets us play through
    some endgames so the NN doesn't lose endgame skill.
    """
    tb_probe: SyzygyProbe | None = None
    if game.syzygy_path and (game.syzygy_adjudicate or game.syzygy_in_search):
        # rule50_v1: the clock-0 leaf rule; theoretical_wdl: the legacy
        # clock-blind probe, so the legacy mode is an exact rollback.
        tb_probe = SyzygyProbe(
            game.syzygy_path,
            rule50_clock=game.syzygy_outcome_mode != "theoretical_wdl",
        )
    tb_result_arr: list[str | None] = [None] * batch_size
    tb_adj_roll_arr = np.zeros(batch_size, dtype=np.int8)
    if tb_probe is not None and game.syzygy_adjudicate:
        tb_adj_frac = max(0.0, min(1.0, float(game.syzygy_adjudicate_fraction)))
        for _i in range(batch_size):
            if rng.random() < tb_adj_frac:
                tb_adj_roll_arr[_i] = 1
    return tb_probe, tb_result_arr, tb_adj_roll_arr


def _probe_c_extensions() -> _CExtensionCaps:
    """Probe C fast-path imports (tree, per-ply, classify/resample).

    Each block is independent — partial availability is fine. ``batch_process_ply``
    and the encoders are imported together so the ``None``-fallbacks can't drift
    (drift would break the xs_batch invariant in the network turn).

    A missing symbol used to select the Python search / per-ply recorder /
    slot classifier silently; it now raises unless the caller is inside
    ``ext_check.python_reference_paths`` (tests of the reference path).
    """
    from chess_anti_engine.ext_check import (
        MCTS_TREE_EXT,
        REQUIRED_MCTSTREE_METHODS,
        missing_symbols,
        refuse_fallback,
    )
    import chess_anti_engine.mcts._mcts_tree as _tree_ext

    _missing = missing_symbols(MCTS_TREE_EXT, (
        "MCTSTree", "batch_process_ply",
        "batch_encode_146", "batch_encode_146_lc0_root", "batch_encode_146_lc0_root_legacy_meta",
        "batch_encode_146_bf16", "batch_encode_146_lc0_root_bf16",
        "batch_encode_146_lc0_root_legacy_meta_bf16",
        "classify_games", "temperature_resample",
    ))
    # The tree's own methods: without them gumbel_c / the tree reset would
    # take a degraded path (fp32 leaves, uncompacted reset, no TB descent).
    _tree_cls = getattr(_tree_ext, "MCTSTree", None)
    if _tree_cls is not None:
        _missing += [
            f"MCTSTree.{name}" for name in REQUIRED_MCTSTREE_METHODS
            if not hasattr(_tree_cls, name)
        ]
    if _missing:
        refuse_fallback(
            "SelfplayState.create", _missing,
            "the Python Gumbel search / Python per-ply recorder / Python slot classifier",
        )
    mcts_tree = None
    try:
        from chess_anti_engine.mcts._mcts_tree import MCTSTree as _MCTSTree
        mcts_tree = _MCTSTree()
    except ImportError:
        pass

    c_process_ply: Callable[..., Any] | None = None
    batch_enc_146: Callable[..., Any] | None = None
    batch_enc_146_lc0_root: Callable[..., Any] | None = None
    batch_enc_146_lc0_root_legacy_meta: Callable[..., Any] | None = None
    batch_enc_146_bf16: Callable[..., Any] | None = None
    batch_enc_146_lc0_root_bf16: Callable[..., Any] | None = None
    batch_enc_146_lc0_root_legacy_meta_bf16: Callable[..., Any] | None = None
    has_c_ply = False
    try:
        from chess_anti_engine.mcts._mcts_tree import (
            batch_encode_146 as _batch_enc_146,
        )
        from chess_anti_engine.mcts._mcts_tree import (
            batch_encode_146_lc0_root as _batch_enc_146_lc0_root,
        )
        from chess_anti_engine.mcts._mcts_tree import (
            batch_encode_146_lc0_root_legacy_meta as _batch_enc_146_lc0_root_legacy_meta,
        )
        from chess_anti_engine.mcts._mcts_tree import (
            batch_encode_146_bf16 as _batch_enc_146_bf16,
        )
        from chess_anti_engine.mcts._mcts_tree import (
            batch_encode_146_lc0_root_bf16 as _batch_enc_146_lc0_root_bf16,
        )
        from chess_anti_engine.mcts._mcts_tree import (
            batch_encode_146_lc0_root_legacy_meta_bf16 as _batch_enc_146_lc0_root_legacy_meta_bf16,
        )
        from chess_anti_engine.mcts._mcts_tree import (
            batch_process_ply as _c_process_ply,
        )
        c_process_ply = _c_process_ply
        batch_enc_146 = _batch_enc_146
        batch_enc_146_lc0_root = _batch_enc_146_lc0_root
        batch_enc_146_lc0_root_legacy_meta = _batch_enc_146_lc0_root_legacy_meta
        batch_enc_146_bf16 = _batch_enc_146_bf16
        batch_enc_146_lc0_root_bf16 = _batch_enc_146_lc0_root_bf16
        batch_enc_146_lc0_root_legacy_meta_bf16 = _batch_enc_146_lc0_root_legacy_meta_bf16
        has_c_ply = True
    except ImportError:
        logging.getLogger("chess_anti_engine.selfplay").warning(
            "C per-ply fast path unavailable (batch_process_ply/batch_encode_146 "
            "or batch_encode_146_bf16 not importable from _mcts_tree); falling "
            "back to Python. Rebuild the C extension for production.",
        )

    c_classify: Callable[..., Any] | None = None
    c_temp_resample: Callable[..., Any] | None = None
    has_classify_c = False
    try:
        from chess_anti_engine.mcts._mcts_tree import classify_games as _c_classify
        from chess_anti_engine.mcts._mcts_tree import (
            temperature_resample as _c_temp_resample,
        )
        c_classify = _c_classify
        c_temp_resample = _c_temp_resample
        has_classify_c = True
    except ImportError:
        pass

    return _CExtensionCaps(
        mcts_tree=mcts_tree,
        has_c_ply=has_c_ply,
        has_classify_c=has_classify_c,
        c_process_ply=c_process_ply,
        batch_enc_146=batch_enc_146,
        batch_enc_146_lc0_root=batch_enc_146_lc0_root,
        batch_enc_146_lc0_root_legacy_meta=batch_enc_146_lc0_root_legacy_meta,
        batch_enc_146_bf16=batch_enc_146_bf16,
        batch_enc_146_lc0_root_bf16=batch_enc_146_lc0_root_bf16,
        batch_enc_146_lc0_root_legacy_meta_bf16=batch_enc_146_lc0_root_legacy_meta_bf16,
        c_classify=c_classify,
        c_temp_resample=c_temp_resample,
    )


def build_diff_focus_normalizer(
    diff_focus: DiffFocusConfig,
) -> DiffFocusNormalizer | None:
    """The normalizer for ``diff_focus``, or None when the group is off.

    ⚑ ``norm_slope`` is validated HERE even though this function never uses it.
    ``_mcts_tree.c`` refuses ``df_norm_scale > 0`` with a non-positive
    ``df_norm_slope`` -- correctly, since a zero slope would clamp every
    ``keep_prob`` to ``min_keep`` and discard ~97.5% of plies -- but that refusal
    only fires on the first ply batch AFTER ``norm_warmup`` plies have been
    observed, i.e. thousands of games into a session, and it names the C argument
    rather than the yaml key. A value that is accepted at configuration time and
    detonates later is this codebase's `a dead knob can arm a crash`. Refuse at
    construction instead, naming the key the operator actually typed.

    Public so the worker can build the ONE instance it shares across selfplay
    threads (``diff_focus_norm_shared``) through the same validation rather than
    around it.
    """
    if not bool(diff_focus.norm_enabled):
        return None
    if not float(diff_focus.norm_slope) > 0.0:
        raise ValueError(
            "diff_focus_norm_enabled requires diff_focus_norm_slope > 0, got "
            f"{float(diff_focus.norm_slope)!r}; it REPLACES diff_focus_slope "
            "when normalization is armed, so 0 would clamp every keep_prob to "
            "diff_focus_min",
        )
    return DiffFocusNormalizer(
        window=int(diff_focus.norm_window),
        warmup=int(diff_focus.norm_warmup),
        quantile=float(diff_focus.norm_quantile),
    )


@dataclass(frozen=True)
class StockfishMoveObservation:
    """One Stockfish opponent reply in the finite collector, as written to the
    game receipt's ``stockfish_moves`` (field names are the receipt keys).

    ``rank`` and ``regret`` order the played move among the usable MultiPV
    rows by their reported scores. Those rows can come from different depths
    (``pv_depth_min`` < ``pv_depth_max``, ``mixed_depth``), so the engine's
    ``bestmove`` is not always rank 1: ``played_is_bestmove`` is the direct
    record, and ``bestmove_forced`` marks a reply the regret-0 limit made play
    the bestmove without sampling. ``last_info_nodes`` is the ``nodes`` field of
    the last info line Stockfish printed (receipts before schema 3 call it
    ``searched_nodes``): a lower bound, short of the total when Stockfish
    withholds its final line after an aborted search with a losing best score.
    ``root_cp`` / ``root_mate`` are that last printed PV 1 score as Stockfish
    printed it, signed from the side to move's (Stockfish's) point of view:
    negative is Stockfish losing. At most one is set; both None when the search
    printed no score. ``root_score_kind`` is ``cp``, ``mate`` or ``tablebase``
    for the same score (no sign). When the final line is withheld the score is
    an earlier iteration's, often still a cp score.
    """

    ply: int
    move: int
    usable_pvs: int
    eligible_moves: int
    bestmove_fallback: bool
    rank: int | None
    regret: float | None
    requested_nodes: int
    last_info_nodes: int | None
    played_is_bestmove: bool
    bestmove_forced: bool
    legal_moves: int
    pv_depth_min: int | None
    pv_depth_max: int | None
    mixed_depth: bool
    root_score_kind: str | None
    root_cp: int | None
    root_mate: int | None


@dataclass
class SelfplayState:
    """Bundle of mutable state driving one ``play_batch`` invocation.

    Attributes are grouped by concern:

    * **Config** — frozen dataclasses from the caller.
    * **Per-slot arrays** — numpy ``int8`` arrays consumed by the C fast
      paths; must stay contiguous and in-place for zero-copy.
    * **Per-slot lists** — Python-level state (boards, move history, samples).
    * **Shared caches** — NN-eval cache and persistent MCTS tree.
    * **C capability handles** — ``None`` when the extension is unavailable.
    * **Control counters** — rolling-batch recycling bookkeeping.
    * **Stats** — see ``_StatsAcc``.
    """

    # ── Config (session-fixed; the live-reco subset — game, opponent,
    #    base_nodes, terminal_eval_nodes — is reassigned by apply_live_overrides
    #    so PID/difficulty changes apply without a session restart) ────────────
    device: str
    rng: np.random.Generator
    stockfish: StockfishUCI | StockfishPool
    evaluator: BatchEvaluator
    # Raw module reference kept alongside the evaluator because the MCTS
    # entry points (``run_mcts_many`` / ``run_gumbel_root_many``) still take
    # ``model`` as a positional argument — the evaluator is passed via the
    # ``evaluator=`` kwarg.  ``None`` is only valid when a pre-built
    # evaluator is supplied and no non-evaluator MCTS path is triggered.
    model: torch.nn.Module | None
    opponent: OpponentConfig
    temp: TemperatureConfig
    search: SearchConfig
    opening: OpeningConfig
    diff_focus: DiffFocusConfig
  # Running robust scale for `difficulty`. None when diff_focus.norm_enabled is
  # off, so the feature's presence is a real object-vs-None read rather than a
  # flag consulted in three places. Lives on the state because ONE instance must
  # span every ply batch of a session: the quantile window is the point, and a
  # per-call estimator would never arm.
  # ⚑ NOT per worker unless `norm_shared` is on: one state per `play_batch`
  # call, and the worker runs one `play_batch` per selfplay THREAD (32 live).
    diff_focus_norm: DiffFocusNormalizer | None
    game: GameConfig
    batch_size: int
    continuous: bool
    target: int
    volatility_source: str  # "raw" or "search"
    base_nodes: int
    terminal_eval_nodes: int

    # ── Per-slot parallel arrays consumed by C fast paths ────────────────────
    done_arr: np.ndarray
    finalized_arr: np.ndarray
    net_color_arr: np.ndarray
    selfplay_arr: np.ndarray
    starting_ply_arr: np.ndarray

    # ── Tablebase adjudication state (per-slot + shared probe) ───────────────
    tb_probe: SyzygyProbe | None
    tb_result_arr: list[str | None]
    tb_adj_roll_arr: np.ndarray

    # ── Per-slot lists ───────────────────────────────────────────────────────
    boards: list[chess.Board]
    cboards: list[CBoard]
    starting_boards: list[chess.Board] | None
    move_idx_history: list[list[int]]
    samples_per_game: list[list[Any]]  # list[_NetRecord]; avoid import cycle
    opening_source_arr: list[str]
    consecutive_low_winrate: list[int]
    last_net_full: list[bool]
    # Pair-scheduling carry: force this slot's next net turn full (see
    # SearchConfig.full_ply_pair_fraction). Consumed by network_turn.
    force_full_next: list[bool]
    root_ids: list[int]
    pending_sf_labels: list[Any]
    pending_sf_moves: dict[int, Any]
    curriculum_stockfish: StockfishPool | None = None
    sf_move_observations: dict[int, list[StockfishMoveObservation]] = field(default_factory=dict)
    # Per-slot count of SF label escalations fired for the CURRENT game
    # (sf_label_escalate_max_per_game budget; see stockfish_turn). Sized by
    # create(); reset in recycle_slot. Charged at escalation-submit time —
    # finalize flushes a game's pending labels before its slot recycles, so
    # a charge can't leak into the next game.
    sf_label_escalations: list[int] = field(default_factory=list)
    # Per-slot: this game was restored from a persisted in-flight state
    # (selfplay/resume.py) rather than started here. Purely observational —
    # finalize counts it into outcome_stats so a resumed game that actually
    # reaches a shard is a number in result.json, not an assumption. Reset by
    # recycle_slot, so it only ever marks the resumed game itself.
    resumed_from_disk: list[bool] = field(default_factory=list)
    # outcome_stats counts produced OUTSIDE any single game's finalize — today
    # only the in-flight resume's DISCARD count, which is a session-start event
    # with no game to hang it on. `resumed_inflight_games` (the success) already
    # reaches result.json through the per-game counters; a failure that is
    # visible only in a worker log is not observable where the success is, so
    # the next finalized game drains this into its own outcome_stats and the
    # count rides the ordinary CompletedGameBatch -> shard meta -> result.json
    # path. A session that finalizes no game at all reports it in the log only.
    pending_outcome_stats: dict[str, int] = field(default_factory=dict)
    strict_tb: StrictSelfplayTablebase | None = None
    strict_tb_witnesses: dict[int, TablebaseWitness] = field(default_factory=dict)
    strict_tb_policy_abstained: dict[int, list[int]] = field(default_factory=dict)
    # Per-slot incremental replay behind `strict_tb.full_history_board`. A
    # derived cache, never state: every entry is checked against the slot's
    # current starting board and move history before use and rebuilt on any
    # mismatch, so it needs no reset hook and cannot outlive its game.
    full_history_cache: dict[int, Any] = field(default_factory=dict)

    # ── Shared caches (None when C tree unavailable) ─────────────────────────
    mcts_tree: Any = None

    # ── C capability flags + handles ─────────────────────────────────────────
    has_c_ply: bool = False
    has_classify_c: bool = False
    c_process_ply: Callable[..., Any] | None = None
    batch_enc_146: Callable[..., Any] | None = None
    batch_enc_146_lc0_root: Callable[..., Any] | None = None
    batch_enc_146_lc0_root_legacy_meta: Callable[..., Any] | None = None
    batch_enc_146_bf16: Callable[..., Any] | None = None
    batch_enc_146_lc0_root_bf16: Callable[..., Any] | None = None
    batch_enc_146_lc0_root_legacy_meta_bf16: Callable[..., Any] | None = None
    c_classify: Callable[..., Any] | None = None
    c_temp_resample: Callable[..., Any] | None = None

    # ── Server-doled blind-spot FEN seeds (None/empty = no dole this session) ─
    # Mutable FIFO of seed lines (seed_board_from_line grammar) handed down by
    # the worker when the server doles a batch this iteration. create() and
    # recycle_slot() pop from it for selfplay slots (see resolve_slot_opening);
    # the worker replaces the whole list each doled iteration.
    fen_dole_queue: list[str] | None = None
    # SF-refutation channel: round-robin slice of the same list, drained only by
    # selfplay rolls (selfplay_arr=1). SF is the opponent while
    # sf_refute_opp_plies_left > 0, then net-net (stockfish_turn push countdown).
    fen_sf_refute_queue: list[str] | None = None
    # Per-slot remaining SF opponent plies in an SF-refute game (0 = not active).
    sf_refute_opp_plies_left: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))

    # ── Per-game RNG streams (opt-in; the simple_rl collect) ─────────────────
    # When ``game_rng_base`` is set, the k-th game drawn from ``fen_dole_queue``
    # in this call is game ``doled_game_indices[k]`` of its caller's list, and
    # EVERY random draw of that game (full/fast schedule, Gumbel noise, move
    # temperature, row subsampling) comes from its own generator, seeded by
    # (game_rng_base, that index) -- never from the batch-shared ``rng``. A game
    # then plays the same moves whichever games share its batch and whenever it
    # starts, up to floating-point differences of batched network outputs.
    game_rng_base: int | None = None
    doled_game_indices: list[int] | None = None
    game_rngs: list[np.random.Generator | None] | None = None
    games_doled: int = 0
    slot_dole_index: list[int] = field(default_factory=list)
    # Move journal (opt-in, needs per-game streams): ``game_journal(entries)`` is
    # called once per network turn, BEFORE the moves are applied, with one entry
    # per moving game: dole index ``i``, board ply ``p``, played action ``m``,
    # full-search flag ``f`` and the game's stream state before (``s0``) and
    # after (``s1``) the ply's draws. ``forced_prefixes`` maps a dole index to the
    # journaled entries of a game that was in flight at a kill: those plies are
    # replayed with the stream reset to ``s0``, ``f`` and ``m`` forced, and the
    # stream set to ``s1`` after the last one, so the game continues as the
    # original would have, with no re-draw of a game known to be long.
    game_journal: Callable[[list[dict[str, Any]]], None] | None = None
    forced_prefixes: dict[int, dict[int, dict[str, Any]]] | None = None
    # Drain (opt-in): while ``deal_fn()`` is False, a finished slot is not
    # refilled, so the in-flight games finish and the call returns early with
    # fewer than ``target`` games. A game's inclusion is fixed when it is dealt.
    deal_fn: Callable[[], bool] | None = None
    # Calibrated hard resign (opt-in, ``GameConfig.resign_threshold``; needs the
    # per-game streams above): per-slot streaks, playthrough rolls and triggers.
    # None = off, and nothing reads or draws anything for it.
    resign: ResignTracker | None = None

    # ── Control counters (mutated by recycle_slot / main loop) ───────────────
    games_started: int = 0
    games_completed: int = 0

    # ── Stats accumulator ────────────────────────────────────────────────────
    stats: _StatsAcc = field(default_factory=_StatsAcc)

    @classmethod
    def create(
        cls,
        *,
        model: torch.nn.Module | None,
        device: str,
        rng: np.random.Generator,
        stockfish: StockfishUCI | StockfishPool,
        evaluator: BatchEvaluator | None,
        batch_size: int,
        continuous: bool,
        target: int,
        opponent: OpponentConfig,
        temp: TemperatureConfig,
        search: SearchConfig,
        opening: OpeningConfig,
        diff_focus: DiffFocusConfig,
        game: GameConfig,
        fen_dole_queue: list[str] | None = None,
        fen_sf_refute_queue: list[str] | None = None,
        diff_focus_norm: DiffFocusNormalizer | None = None,
        game_rng_base: int | None = None,
        doled_game_indices: Sequence[int] | None = None,
        game_journal: Callable[[list[dict[str, Any]]], None] | None = None,
        forced_prefixes: Mapping[int, Sequence[Mapping[str, Any]]] | None = None,
        deal_fn: Callable[[], bool] | None = None,
        curriculum_stockfish: StockfishPool | None = None,
    ) -> SelfplayState:
        """Build a ``SelfplayState`` from ``play_batch``'s arguments.

        Performs the same setup work (opening boards, CBoards, parallel
        arrays, cache construction, capability probing) that previously
        lived inline at the top of ``play_batch``.

        ``diff_focus_norm`` is an ALREADY-BUILT estimator to adopt instead of
        building one (``diff_focus_norm_shared``: the worker hands the same
        object to every selfplay thread so the warm-up is paid once per worker
        rather than once per thread). ``None`` -- the default and what every
        caller did before -- builds a private one, unchanged.
        """
        # Local import to avoid import cycle; _lc0_ext is the C CBoard module.
        from chess_anti_engine.encoding._lc0_ext import CBoard as _CBoard

        # A supplied estimator with the group OFF would be a normalizer that
        # exists and is never read -- the signature defect. Refuse it here, at
        # the one place that decides whether the feature exists at all.
        if diff_focus_norm is not None and not bool(diff_focus.norm_enabled):
            raise ValueError(
                "a diff_focus_norm estimator was supplied but "
                "diff_focus_norm_enabled is False; the estimator would be fed "
                "and never read",
            )
        norm = (
            diff_focus_norm if diff_focus_norm is not None
            else build_diff_focus_normalizer(diff_focus)
        )

        if evaluator is None:
            if model is None:
                raise ValueError("play_batch requires model or evaluator")
            evaluator = LocalModelEvaluator(model, device=device)
        if (game_journal is not None or forced_prefixes) and game_rng_base is None:
            raise ValueError("a move journal or forced prefixes need per-game RNG streams (game_rng_base)")
        if game_rng_base is not None:
            _validate_per_game_streams(
                game=game, opening=opening, target=target, continuous=continuous,
                fen_dole_queue=fen_dole_queue, fen_sf_refute_queue=fen_sf_refute_queue,
                doled_game_indices=doled_game_indices,
            )
        resign_cfg = resign_config_from_game(game)
        if game.doled_stockfish_one_in and (
            game_rng_base is None or game_journal is not None or forced_prefixes
        ):
            raise ValueError("mixed doled mode requires per-game seeds and whole-game restart")
        if resign_cfg is not None and game_rng_base is None:
            # The playthrough roll is keyed by (game_rng_base, dole index), so a
            # resumed call replays the same decisions; without the key it would
            # depend on arrival order. Refused rather than resigning unkeyed.
            raise ValueError("resign_threshold needs per-game RNG streams (game_rng_base): the playthrough roll "
                             "is keyed by each game's doled index")

        # Roll the selfplay/curriculum type FIRST so fenlist seeding can be gated on
        # it: with opening_fen_selfplay_only, curriculum slots never draw a seed, so
        # the dose can't starve the PID curriculum sample (see the starvation ticket).
        # resolve_slot_opening also drains fen_dole_queue for selfplay slots when the
        # server doled seeds this session (deterministic even coverage).
        net_color_arr, selfplay_arr = _init_color_and_selfplay_arrays(
            batch_size, rng=rng, selfplay_fraction=game.selfplay_fraction,
        )
        # SF-refute only on SELFPLAY rolls (selfplay_arr=1): keeps book curriculum
        # / PID capacity intact. Opponent is still SF for M plies via classify
        # (sf_refute_opp_plies_left > 0 → curriculum_opp path).
        sf_refute_opp_plies_left = np.zeros(batch_size, dtype=np.int32)
        refute_plies = max(0, int(opening.opening_fen_sf_refute_plies))
        starts = []
        doled_before: list[bool] = []
        for i in range(batch_size):
            queued = len(fen_dole_queue) if fen_dole_queue is not None else 0
            is_sp = bool(selfplay_arr[i])
            if is_sp:
                refute = try_take_sf_refute_opening(
                    cfg=opening, fen_sf_refute_queue=fen_sf_refute_queue,
                )
                if refute is not None:
                    starts.append(refute)
                    sf_refute_opp_plies_left[i] = refute_plies
                    continue
            starts.append(
                resolve_slot_opening(
                    rng=rng, cfg=opening,
                    is_selfplay=is_sp,
                    fen_dole_queue=fen_dole_queue,
                )
            )
            doled_before.append(fen_dole_queue is not None and len(fen_dole_queue) < queued)
        boards = [start.board for start in starts]
        opening_source_arr = [start.source for start in starts]
        # Use from_board (not from_raw) to preserve ply count + history from openings.
        cboards = [_CBoard.from_board(b) for b in boards]
        starting_boards = [b.copy() for b in boards]
        starting_ply_arr = np.asarray([b.ply() for b in boards], dtype=np.int32)
        for i, start in enumerate(starts):
            col = _fenlist_net_color(start.source, boards[i], opening)
            if col is not None:
                net_color_arr[i] = col
        c_caps = _probe_c_extensions()

        # Normalize volatility source.
        vs = str(game.volatility_source).lower().strip()
        if vs not in ("raw", "search"):
            vs = "raw"

        base_nodes = int(getattr(stockfish, "nodes", 0) or 0)
        terminal_eval_nodes = cls.terminal_eval_nodes_for(base_nodes)

        strict_tb = None
        tb_result_arr: list[str | None]
        try:
            if game.syzygy_outcome_mode == "rule50_match_v1":
                assert game.syzygy_path is not None
                strict_tb = StrictSelfplayTablebase(game.syzygy_path)
                tb_probe = SyzygyProbe(
                    game.syzygy_path, max_pieces=6, cursed_as_draw=True,
                    rule50_aware=True, tablebase=strict_tb.tablebase,
                    # The in-search probe's natural check follows the game's
                    # rule, or a clock-99 leaf is a proven draw the game no
                    # longer grants (#1604, Codex on #1622).
                    draw_rule=game.draw_rule,
                )
                tb_result_arr = [None] * batch_size
                tb_adj_roll_arr = np.ones(batch_size, dtype=np.int8)
            else:
                tb_probe, tb_result_arr, tb_adj_roll_arr = _init_tb_state(
                    batch_size, rng=rng, game=game,
                )
            out = cls(
                device=device,
                rng=rng,
                stockfish=stockfish,
                evaluator=evaluator,
                model=model,
                opponent=opponent,
                temp=temp,
                search=search,
                opening=opening,
                diff_focus=diff_focus,
                diff_focus_norm=norm,
                game=game,
                batch_size=batch_size,
                continuous=continuous,
                target=target,
                volatility_source=vs,
                base_nodes=base_nodes,
                terminal_eval_nodes=terminal_eval_nodes,
                done_arr=np.zeros(batch_size, dtype=np.int8),
                finalized_arr=np.zeros(batch_size, dtype=np.int8),
                net_color_arr=net_color_arr,
                selfplay_arr=selfplay_arr,
                starting_ply_arr=starting_ply_arr,
                strict_tb=strict_tb,
                tb_probe=tb_probe,
                tb_result_arr=tb_result_arr,
                tb_adj_roll_arr=tb_adj_roll_arr,
                boards=boards,
                cboards=cboards,
                starting_boards=starting_boards,
                move_idx_history=[[] for _ in range(batch_size)],
                samples_per_game=[[] for _ in range(batch_size)],
                opening_source_arr=opening_source_arr,
                consecutive_low_winrate=[0] * batch_size,
                last_net_full=[True] * batch_size,
                force_full_next=[False] * batch_size,
                root_ids=[-1] * batch_size,
                pending_sf_labels=[],
                pending_sf_moves={},
                curriculum_stockfish=curriculum_stockfish,
                sf_label_escalations=[0] * batch_size,
                resumed_from_disk=[False] * batch_size,
                mcts_tree=c_caps.mcts_tree,
                has_c_ply=c_caps.has_c_ply,
                has_classify_c=c_caps.has_classify_c,
                c_process_ply=c_caps.c_process_ply,
                batch_enc_146=c_caps.batch_enc_146,
                batch_enc_146_lc0_root=c_caps.batch_enc_146_lc0_root,
                batch_enc_146_lc0_root_legacy_meta=c_caps.batch_enc_146_lc0_root_legacy_meta,
                batch_enc_146_bf16=c_caps.batch_enc_146_bf16,
                batch_enc_146_lc0_root_bf16=c_caps.batch_enc_146_lc0_root_bf16,
                batch_enc_146_lc0_root_legacy_meta_bf16=c_caps.batch_enc_146_lc0_root_legacy_meta_bf16,
                c_classify=c_caps.c_classify,
                c_temp_resample=c_caps.c_temp_resample,
                fen_dole_queue=fen_dole_queue,
                fen_sf_refute_queue=fen_sf_refute_queue,
                sf_refute_opp_plies_left=sf_refute_opp_plies_left,
                games_started=batch_size,
                game_rng_base=game_rng_base,
                doled_game_indices=None if doled_game_indices is None else [int(x) for x in doled_game_indices],
                game_rngs=None if game_rng_base is None else _unbound_game_rngs(batch_size),
                slot_dole_index=[-1] * batch_size,
                game_journal=game_journal,
                forced_prefixes=_index_forced_prefixes(forced_prefixes),
                deal_fn=deal_fn,
                resign=None if resign_cfg is None or game_rng_base is None else ResignTracker(
                    config=resign_cfg, batch_size=batch_size, game_rng_base=int(game_rng_base)),
            )
            for i, doled in enumerate(doled_before):
                if out.game_rng_base is not None:
                    out._bind_game_rng(i, doled=doled)
            return out
        except BaseException:
            if strict_tb is not None:
                strict_tb.close()
            raise


    def rng_for(self, i: int) -> np.random.Generator:
        """The generator slot ``i``'s game draws from: its own under per-game
        streams, else the batch-shared one."""
        if self.game_rngs is not None:
            g = self.game_rngs[i]
            if g is None:
                raise RuntimeError(f"slot {i} has no per-game generator")
            return g
        return self.rng

    def game_rngs_for(self, idxs: Sequence[int]) -> list[np.random.Generator] | None:
        """Per-game generators of ``idxs`` in order, or None under the shared stream."""
        return None if self.game_rngs is None else [self.rng_for(i) for i in idxs]

    def _bind_game_rng(self, i: int, *, doled: bool) -> None:
        """Give slot ``i``'s new game its own generator, keyed by the caller's
        index of the doled opening it just took (and its net colour by that
        index's parity, as an uninterrupted call would assign it)."""
        assert self.game_rng_base is not None
        assert self.doled_game_indices is not None
        assert self.game_rngs is not None
        if not doled:
            raise RuntimeError(f"slot {i} started a game that was not drawn from the doled openings; "
                               "per-game streams key every game by its doled index")
        if self.games_doled >= len(self.doled_game_indices):
            raise RuntimeError("more doled games started than doled_game_indices lists")
        index = int(self.doled_game_indices[self.games_doled])
        self.games_doled += 1
        self.slot_dole_index[i] = index
        self.game_rngs[i] = np.random.default_rng(
            np.random.SeedSequence(int(self.game_rng_base), spawn_key=(index,)))
        col = _fenlist_net_color(self.opening_source_arr[i], self.boards[i], self.opening)
        self.net_color_arr[i] = (1 if index % 2 == 0 else 0) if col is None else col
        one_in = getattr(getattr(self, "game", None), "doled_stockfish_one_in", None)
        if one_in is not None:
            self.selfplay_arr[i] = int(index % (2 * one_in) < 2 * one_in - 2)
            self.net_color_arr[i] = int(index % 2 == 0)
        if self.resign is not None:
            self.resign.start_game(i, index)

    def forced_entry(self, i: int) -> dict[str, Any] | None:
        """The journaled entry for slot ``i``'s current ply, if its game is being
        replayed and this ply was journaled."""
        if not self.forced_prefixes or not self.slot_dole_index:
            return None
        plies = self.forced_prefixes.get(self.slot_dole_index[i])
        return None if plies is None else plies.get(int(self.cboards[i].ply))

    def consume_forced_entry(self, i: int) -> None:
        """Drop the entry slot ``i`` just replayed (and the game's prefix once empty)."""
        if not self.forced_prefixes or not self.slot_dole_index:
            return
        index = self.slot_dole_index[i]
        plies = self.forced_prefixes.get(index)
        if plies is None:
            return
        # the board has not moved yet: the entry is the current ply's
        plies.pop(int(self.cboards[i].ply), None)
        if not plies:
            del self.forced_prefixes[index]

    def net_color(self, i: int) -> chess.Color:
        """Return ``chess.Color`` for slot ``i``'s network-assigned color."""
        return chess.WHITE if self.net_color_arr[i] else chess.BLACK

    def _classify_active_slots_c(
        self,
    ) -> tuple[list[int], list[int], list[int], bool]:
        """C fast-path classify; ``has_classify_c`` guarantees handle is set."""
        assert self.c_classify is not None
        _c_net, _c_sp, _c_cur = self.c_classify(
            self.cboards,
            self.net_color_arr,
            self.done_arr,
            self.finalized_arr,
            self.selfplay_arr,
            self.starting_ply_arr,
            int(self.game.max_plies),
            False,  # every board-push path updates done_arr immediately
        )
        net_idxs = _c_net.tolist()
        sp_idxs = _c_sp.tolist()
        cur_idxs = _c_cur.tolist()
        all_done = (
            not net_idxs
            and not sp_idxs
            and not cur_idxs
            and not np.any(self.finalized_arr == 0)
        )
        return net_idxs, sp_idxs, cur_idxs, all_done

    def _fenlist_awaiting_net_move(self, i: int) -> bool:
        """True while a fenlist-seeded slot hasn't yet given the net a decision.

        2 plies covers both seatings — the net decides at ply 0 when it is the
        seed's side to move, ply 1 when the opponent replies first. TB
        adjudication and the ply-timeout skip such slots so a seed is never
        finalized with zero training samples (Codex review, PR #108).
        """
        if self.starting_boards is None or not str(self.opening_source_arr[i]).startswith("fenlist"):
            return False
        # cboards[i].ply is absolute (~137 for a fullmove-69 seed); the
        # parallel starting-ply snapshot makes this check allocation-free.
        return (self.cboards[i].ply - int(self.starting_ply_arr[i])) < 2

    def _mark_timed_out_slots(self, active_idxs: list[int]) -> None:
        """Mark active slots as done if game-over or past ``max_plies``."""
        max_plies = int(self.game.max_plies)
        for i in active_idxs:
            if self.done_arr[i]:
                continue
            # Count plies PLAYED since the opening, not absolute ply: fenlist
            # seeds start at an absolute ply ~100+, so `ply >= max_plies` could
            # time a seed out before the net ever moves if max_plies < seed ply
            # (Codex review). Books/random/startpos begin near ply 0, so this is
            # equivalent for them.
            played = self.cboards[i].ply - int(self.starting_ply_arr[i])
            if self.cboards[i].is_game_over() or played >= max_plies:
                self.done_arr[i] = 1

    def _slot_uses_sf_opponent(self, i: int) -> bool:
        """True when the non-net seat should be Stockfish this step.

        Normal curriculum: ``selfplay_arr==0``. SF-refute (selfplay-tagged for
        finalize/PID): ``sf_refute_opp_plies_left > 0`` forces SF even when
        ``selfplay_arr==1``.
        """
        if i < len(self.sf_refute_opp_plies_left) and int(self.sf_refute_opp_plies_left[i]) > 0:
            return True
        return not bool(self.selfplay_arr[i])

    def _classify_live_slots_python(
        self,
    ) -> tuple[list[int], list[int], list[int]]:
        """Partition live (non-finalized, non-done) slots by whose move is next."""
        live = [
            i
            for i in range(self.batch_size)
            if not self.finalized_arr[i] and not self.done_arr[i]
        ]
        net_idxs = [i for i in live if self.cboards[i].turn == self.net_color(i)]
        sp_idxs = [
            i
            for i in live
            if self.cboards[i].turn != self.net_color(i)
            and not self._slot_uses_sf_opponent(i)
        ]
        cur_idxs = [
            i
            for i in live
            if self.cboards[i].turn != self.net_color(i)
            and self._slot_uses_sf_opponent(i)
        ]
        return net_idxs, sp_idxs, cur_idxs

    def classify_active_slots(
        self,
    ) -> tuple[list[int], list[int], list[int], bool]:
        """Partition active slots by whose move is next.

        Returns ``(net_idxs, selfplay_opp_idxs, curriculum_opp_idxs,
        all_finalized)``:

        * ``net_idxs`` — slots whose side to move is the network-assigned
          color (played via MCTS / the network).
        * ``selfplay_opp_idxs`` — selfplay slots where the "opponent" side
          to move is still the network (these also run through MCTS,
          merged into the network turn).
        * ``curriculum_opp_idxs`` — non-selfplay slots where the side to
          move is the curriculum opponent (handled by Stockfish), plus
          SF-refute selfplay slots still in their SF-opponent phase.
        * ``all_finalized`` — ``True`` when every slot has finalized and
          the main loop can break early.

        Dispatches to the C ``classify_games`` fast path when available and
        no SF-refute phase is active (C only reads ``selfplay_arr``); otherwise
        falls back to the Python per-slot loop (which also marks timed-out
        slots as done, matching the original semantics).
        """
        refute_active = (
            len(self.sf_refute_opp_plies_left) > 0
            and bool(np.any(self.sf_refute_opp_plies_left > 0))
        )
        if self.has_classify_c and not refute_active:
            return self._classify_active_slots_c()

        active_idxs = [
            i for i in range(self.batch_size) if not self.finalized_arr[i]
        ]
        if not active_idxs:
            return [], [], [], True
        self._mark_timed_out_slots(active_idxs)
        net_idxs, sp_idxs, cur_idxs = self._classify_live_slots_python()
        return net_idxs, sp_idxs, cur_idxs, False

    @staticmethod
    def terminal_eval_nodes_for(base_nodes: int) -> int:
        """SF node budget for terminal-position eval, derived from the opponent
        node budget. Single source of truth for create() and the live-reco
        path (apply_live_overrides) so the two never drift."""
        return (5 * int(base_nodes)) if int(base_nodes) > 0 else 1000

    def apply_live_overrides(
        self,
        *,
        game: GameConfig,
        opponent: OpponentConfig,
        base_nodes: int,
    ) -> None:
        """Reassign the live-reco config subset on a running session.

        The caller (worker._apply_live_reco) has already transplanted only the
        live-safe fields onto ``game``/``opponent``; here we swap those refs and
        re-derive the node budgets. recycle_slot / the stockfish turn read these
        fresh each step, so the change takes effect immediately without a
        restart. The Stockfish engine's own node count is updated separately by
        the caller (set_nodes)."""
        self.game = game
        self.opponent = opponent
        self.base_nodes = int(base_nodes)
        self.terminal_eval_nodes = self.terminal_eval_nodes_for(base_nodes)

    def recycle_slot(self, i: int) -> None:
        """Reset slot ``i`` to a fresh opening position.

        Called when a game finalizes in continuous mode (or when more
        games remain in the target).  Mirrors the original inline
        ``_recycle_slot`` closure exactly.
        """
        # Local import mirrors create() above.
        from chess_anti_engine.encoding._lc0_ext import CBoard as _CBoard

        # Roll the type FIRST (mirrors create()), then gate fenlist seeding on it so
        # opening_fen_selfplay_only never seeds a curriculum slot (starvation ticket).
        # resolve_slot_opening also drains fen_dole_queue for selfplay slots so doled
        # seeds recycle into fresh games across the iteration (interleaved coverage).
        # SF-refute only on selfplay rolls (selfplay_arr stays 1 for finalize/PID).
        sp_frac = max(0.0, min(1.0, float(self.game.selfplay_fraction)))
        self.selfplay_arr[i] = 1 if self.rng.random() < sp_frac else 0
        self.sf_refute_opp_plies_left[i] = 0
        opening_start = None
        if self.selfplay_arr[i]:
            opening_start = try_take_sf_refute_opening(
                cfg=self.opening, fen_sf_refute_queue=self.fen_sf_refute_queue,
            )
            if opening_start is not None:
                self.sf_refute_opp_plies_left[i] = max(
                    0, int(self.opening.opening_fen_sf_refute_plies),
                )
        queued = len(self.fen_dole_queue) if self.fen_dole_queue is not None else 0
        if opening_start is None:
            opening_start = resolve_slot_opening(
                rng=self.rng, cfg=self.opening,
                is_selfplay=bool(self.selfplay_arr[i]),
                fen_dole_queue=self.fen_dole_queue,
            )
        doled = self.fen_dole_queue is not None and len(self.fen_dole_queue) < queued
        self.boards[i] = opening_start.board
        self.opening_source_arr[i] = opening_start.source
        self.cboards[i] = _CBoard.from_board(self.boards[i])
        if self.starting_boards is not None:
            self.starting_boards[i] = self.boards[i].copy()
        self.starting_ply_arr[i] = self.boards[i].ply()
        self.move_idx_history[i] = []
        self.done_arr[i] = 0
        self.finalized_arr[i] = 0
        self.net_color_arr[i] = 1 if (self.games_started % 2 == 0) else 0
        col = _fenlist_net_color(opening_start.source, self.boards[i], self.opening)
        if col is not None:
            self.net_color_arr[i] = col
        # Clear TB adjudication stash from the previous game in this slot;
        # without this, the stale non-None value would make the adjudicator
        # skip the new game forever. Re-roll the per-game "do I adjudicate"
        # flag from the configured fraction.
        self.tb_result_arr[i] = None
        self.strict_tb_witnesses.pop(i, None)
        self.strict_tb_policy_abstained.pop(i, None)
        if self.tb_probe is not None and self.game.syzygy_adjudicate:
            self.tb_adj_roll_arr[i] = 1 if self.rng.random() < max(
                0.0, min(1.0, float(self.game.syzygy_adjudicate_fraction)),
            ) else 0
        self.samples_per_game[i] = []
        self.consecutive_low_winrate[i] = 0
        self.last_net_full[i] = True
        self.force_full_next[i] = False
        self.root_ids[i] = -1  # Reset tree reuse for new game.
        self.pending_sf_moves.pop(i, None)
        self.sf_move_observations.pop(i, None)
        if i < len(self.sf_label_escalations):
            self.sf_label_escalations[i] = 0  # Fresh per-game escalation budget.
        if i < len(self.resumed_from_disk):
            self.resumed_from_disk[i] = False  # This slot's game starts here.
        if self.game_rng_base is not None:
            self._bind_game_rng(i, doled=doled)  # after the colour above: the index decides it
        self.games_started += 1

    def close_tablebase(self) -> None:
        # play_batch calls this only after all synchronous search/finalization
        # frames return. SF futures do not borrow this Python handle.
        if self.strict_tb is not None:
            self.strict_tb.close()

    def replay_board(self, i: int) -> chess.Board:
        """Return a ``chess.Board`` at the current position of slot ``i``.

        When the C per-ply fast path is active ``self.boards[i]`` is kept at
        the opening position and we replay ``self.move_idx_history[i]``.
        In the Python fallback the board has already been mutated in place,
        so it's returned as-is.

        The replayed board's move stack starts at the opening position, so
        repetition claims spanning the opening boundary are not visible to
        consumers (``outcome(claim_draw=True)``, search-root repetition
        checks). This matches the C play path, which also tracks history
        from the opening position; the position itself is always exact.
        """
        from chess_anti_engine.moves import index_to_move

        if not self.has_c_ply:
            return self.boards[i]
        b = self.boards[i].copy(stack=False)
        for mi in self.move_idx_history[i]:
            b.push(index_to_move(mi, b))
        # KNOWN LIMITATION (Codex, PR feat/seed-history): copy(stack=False) drops
        # the opening's preceding moves, so a Python-path (volatility / no-C)
        # search encodes a seed's LC0 history repeat-filled rather than from its
        # real prior plies. The production C path preserves it (cboards use
        # _CBoard.from_board, which keeps opening history — see line ~681), so
        # this only affects the default-off Python search. A correct fix must
        # keep encoding-history (seed's prior plies) while tracking repetition
        # from the opening as the C path does — a single move_stack can't do
        # both, so it is a focused follow-up, not a one-liner here.
        return b


__all__ = [
    "SOFT_RESIGN_CONSECUTIVE",
    "SOFT_RESIGN_THRESHOLD",
    "BatchStats",
    "CompletedGameBatch",
    "SelfplayState",
    "_NetRecord",
    "_StatsAcc",
]
