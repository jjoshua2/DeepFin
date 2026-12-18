"""ReplaySample — the single-position training record.

Leaf module: imported by both replay.buffer and replay.shard (keeping it here
avoids a buffer <-> shard import cycle).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class ReplaySample:
    x: np.ndarray  # (C,8,8) float32
    policy_target: np.ndarray  # (POLICY_SIZE,) float32 distribution
    wdl_target: int  # 0/1/2

  # Sampling priority (KataGo-style surprise weighting)
    priority: float = 1.0
    priority_policy_kl: float | None = None
    priority_q_delta: float | None = None
    priority_sf_search_gap: float | None = None
    game_id: int | None = None
    ply_index: int | None = None
    seed_id: int | None = None
    seed_family_id: int | None = None
    opening_source_code: int | None = None
    played_by_stockfish: bool = False  # Independent of the training loss mask.
    has_policy: bool = True
    x_lc0_root: np.ndarray | None = None  # Optional alternate LC0-root input planes.
    relations: np.ndarray | None = None  # Optional (5,64,64) uint8 dynamic relation matrices.
    input_history_encoding: str | None = None
  # Whether the gated repetition-plane fix was active when x was encoded.
  # Part of replay identity alongside input_history_encoding: same encoding
  # name, different planes. Default False matches every pre-fix sample.
    history_rep_fix: bool = False

  # Optional auxiliary targets (for spec completeness; not all are trained yet)
  #
  # NOTE: With the "train on network turns only" scheme, SF targets (policy + eval)
  # are attached to the *network-turn* sample, representing Stockfish's reply to the
  # network's move and the evaluation after that reply.
    sf_wdl: np.ndarray | None = None  # (3,) float32
    sf_move_index: int | None = None  # action index for SF chosen move
    sf_played_move_index: int | None = None  # regret-sampled curriculum reply, if different from best
    sf_played_rank: int | None = None  # 1=best among MultiPV candidates
    sf_played_regret: float | None = None  # best_score - played_score in WDL winrate units
  # The generating net's RAW root policy prior, captured at selfplay time
  # BEFORE search re-ranks it. Together with policy_target (the search-improved
  # distribution) these give a SAME-MODEL (prior top-1 vs MCTS choice) pair on
  # every row: both come from the one theta that played the ply, by
  # construction. Nothing else in the schema records the generating prior --
  # _NetRecord.policy_probs never leaves selfplay memory -- so a checkpoint's
  # prior can otherwise only be paired against a DIFFERENT (historical) net's
  # played move. Written only when selfplay.record_prior_top1 is on.
  # index is in the SHARD's policy encoding (compact when policy_encoding is
  # lc0_1858), like sf_move_index -- so it MUST be mirror-remapped, not copied.
  # ⚑ WRITERS of this field, re-derived rather than assumed (an earlier review
  # response claimed selfplay/finalize was the ONLY one; it is not, and the one
  # it missed is the one the mirror correctness argument rests on). Three write
  # a value, one propagates it:
  #   1. selfplay/finalize._build_replay_samples -- the selfplay assembler, and
  #      the only writer on the selfplay -> shard path. This is where the
  #      record_prior_top1 kill switch is enforced for the bytes.
  #   2. replay/shard.arrays_to_samples -- reconstitutes it when a shard is read
  #      back off disk.
  #   3. replay/augment.mirror_sample -- a DYNAMIC setattr looping over
  #      POLICY_INDEX_FIELDS, which writes the MIRRORED index. It is invisible
  #      to a grep for the field name, and this field's correctness under
  #      mirroring depends on it entirely.
  #   4. train/trainer -- dataclasses.replace(sample, ...) re-passes every field
  #      as a kwarg, so it carries an existing value into a new instance. A
  #      propagating writer, not an originating one.
  # (finalize._build_sf_refute_opp_sample constructs a ReplaySample and never
  # sets it; maybe_mirror_batch_arrays remaps the numpy COLUMN, not this class;
  # selfplay/resume writes _NetRecord.prior_top1_index, a different type.)
    prior_top1_index: int | None = None
  # ⚑ Softmax at T = 1.0 over the legal moves: the NET's mass on that move, NOT
  # the mass the search seeded its tree with (search divides root logits by
  # gumbel_policy_temp, production 1.5, so the search's prior is flatter and
  # this number is the higher of the two). The INDEX is unaffected -- argmax is
  # temperature-invariant. Rationale for storing the untempered one:
  # selfplay/network_turn._prior_top1.
    prior_top1_prob: float | None = None  # in [0, 1]

    sf_policy_target: np.ndarray | None = None  # (POLICY_SIZE,) float32 SF reply distribution
    sf_multipv_raw: np.ndarray | None = None  # (SF_MULTIPV_RAW_MAX, 5) int16 raw MultiPV rows
    sf_label_meta: np.ndarray | None = None   # (6,) int32 record-level SF eval metadata
    search_wdl: np.ndarray | None = None  # (3,) float32 — MCTS-improved value head prediction
  # Short-term value targets (utils/short_value.py): (len(SHORT_VALUE_HORIZONS), 3), one (W, D, L) triple per
  # registered horizon from this row's side to move; an all-zero slot is a horizon the collect did not build.
  # Written only by a collect with GameConfig.short_value_horizons set (default: none).
    short_value_target: np.ndarray | None = None
    future_sf_regret_sum: float | None = None  # cumulative future SF reply regret in expected-score units
    future_sf_regret_d95: float | None = None
    future_sf_regret_d98: float | None = None
    future_sf_regret_max: float | None = None
    future_sf_regret_h4: float | None = None
    future_sf_regret_h6: float | None = None
    future_sf_regret_h12: float | None = None
    future_sf_regret_h24: float | None = None
    future_sf_regret_h50: float | None = None
    future_sf_regret_count: int | None = None
    moves_left: float | None = None
    is_network_turn: bool | None = None
    is_selfplay: bool | None = None

    categorical_target: np.ndarray | None = None  # (num_bins,) float32

    policy_soft_target: np.ndarray | None = None  # (POLICY_SIZE,) float32
    future_policy_target: np.ndarray | None = None  # (POLICY_SIZE,) float32
    has_future: bool | None = None

  # SF's recommended move for THIS position (P0 teacher for policy_own).
  # Only the prior ply's sf_policy_target is SF's analysis of *this* position
  # (SF labels run at P1 = after a move). In selfplay the net plays every ply,
  # so two consecutive full plies let the earlier record's sf_policy serve as
  # this record's own-move teacher. None except on those eligible rows.
    sf_p0_policy_target: np.ndarray | None = None  # (POLICY_SIZE,) float32
    has_sf_p0: bool | None = None

  # Per-move normalized SF cp-regret at THIS position (P0), same one-ply shift
  # as sf_p0_policy_target. Value vector in [0,1] (best move 0.0), NOT a
  # distribution. Drives the regret-weighted SF teacher (train.w_sf_own_regret).
    sf_p0_regret: np.ndarray | None = None  # (POLICY_SIZE,) float32
    has_sf_p0_regret: bool | None = None

    volatility_target: np.ndarray | None = None  # (3,) float32
    has_volatility: bool | None = None

    sf_volatility_target: np.ndarray | None = None  # (3,) float32
    has_sf_volatility: bool | None = None

  # LC0-style illegal move masking: 1=legal, 0=illegal, shape (POLICY_SIZE,).
  # Applied to policy logits before softmax during training to avoid wasting
  # probability mass on illegal moves. None for old shards (masking skipped).
    legal_mask: np.ndarray | None = None  # (POLICY_SIZE,) bool/uint8 — legal at t, net POV
  # Legal mask at t+1 (opponent POV) for policy_sf head.
    sf_legal_mask: np.ndarray | None = None
  # Legal mask at t+2 (net POV, next own move) for policy_future head.
    future_legal_mask: np.ndarray | None = None

  # Root search statistics (selfplay GameConfig.record_root_stats; default
  # off). Policy-sized vectors in the SHARD's policy encoding, aligned like
  # policy_target, float32. root_child_visits is -1 off the searched support,
  # which is how a reader tells "searched, 0 visits" from "not a candidate";
  # root_log_prior and root_child_q are 0 there. root_child_q holds completed
  # Q (child Q when visited, root_net_value when not). root_log_prior is the
  # SEARCH's prior (tempered by gumbel_policy_temp).
  # mcts.gumbel_c.rebuild_improved_policy re-derives the stored target from
  # these plus root_net_value and the run's GumbelConfig.
  # Three DIFFERENT root values (see mcts.gumbel_c.RootSearchStats):
  #   root_net_value  raw net value (W-L of root_net_wdl, the net's softmaxed WDL)
  #   root_survivor_q completed Q of the halving survivor (the search's value)
  #   root_node_q     tree root-node Q: visit average over every forced
  #                   candidate, biased BELOW root_survivor_q -- diagnosis only
  # root_start_visits: child visits already on the root when this search began
  # (tree reuse), so the row's realised budget is that plus the sims run.
  # search_budget: simulations run on this ply (full vs fast under playout
  # cap randomisation); written for every net-turn row, policy or not.
  # root_prelude_visits: simulations GumbelConfig.root_full_width's round 0 ran
  # before halving (one per unvisited searched child; 0 on a fast ply). Written
  # only when the knob is on. The root's visits are root_start_visits +
  # root_prelude_visits + search_budget (less if a proven root stopped early).
  # The two indices are move indices -> registered in POLICY_INDEX_FIELDS.
    root_log_prior: np.ndarray | None = None
    root_child_q: np.ndarray | None = None
    root_child_visits: np.ndarray | None = None
    root_net_value: float | None = None
    root_net_wdl: np.ndarray | None = None
    root_survivor_q: float | None = None
    root_node_q: float | None = None
    root_start_visits: int | None = None
    root_survivor_index: int | None = None
    played_move_index: int | None = None
    search_budget: int | None = None
    root_prelude_visits: int | None = None
