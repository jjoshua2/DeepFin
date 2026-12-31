from __future__ import annotations

import logging
from dataclasses import dataclass

from chess_anti_engine.encoding.features import EXTRA_FEATURES_V2_THREATS
from chess_anti_engine.mcts.gumbel import DEFAULT_VOLATILITY_ANCHOR, SELFPLAY_GUMBEL_C_SCALE, GumbelConfig
from chess_anti_engine.utils.search_type import require_gumbel_search
from chess_anti_engine.utils.syzygy_config import refuse_unread_rescore_path, validate_rescore_options
from chess_anti_engine.encoding.lc0 import LC0_HISTORY_LEGACY
from chess_anti_engine.moves import MODEL_POLICY_ENCODING
from chess_anti_engine.selfplay.resign import validate_resign_options
from chess_anti_engine.stockfish.wdl import (
    SEARCH_WDL_DRAW_MODES,
    SEARCH_WDL_DRAW_NET_RAW,
    SEARCH_WDL_DRAW_PARAMETRIC_Q,
)
from chess_anti_engine.train.targets import DEFAULT_CATEGORICAL_BINS
from chess_anti_engine.utils.claimable_outcome import DEFAULT_DRAW_RULE, DRAW_RULE_THREEFOLD, validate_draw_rule
from chess_anti_engine.utils.short_value import parse_short_value_horizons

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class OpponentConfig:
    wdl_regret_limit: float | None = None


@dataclass(frozen=True)
class TemperatureConfig:
    temperature: float = 1.0
    drop_plies: int = 0
    after: float = 0.0
    decay_start_move: int = 20
    decay_moves: int = 60
    endgame: float = 0.6
    selfplay_temperature: float | None = None
    selfplay_decay_start_move: int | None = None
    selfplay_decay_moves: int | None = None
    selfplay_endgame: float | None = None
  # Direct finite-call research control, not a Worker/YAML setting. False
  # (default) = the schedule above counts the 1-based FULLMOVE number of the
  # board, so a game that starts after a 16-ply book is already at move 9.
  # True = it counts PLIES played since the game's starting position (0 at
  # the first move after the book), so decay_start_move/decay_moves are in
  # plies and every opening gets the same early-exploration window however
  # long its book line is (scripts/simple_rl_loop.py).
    schedule_plies_from_start: bool = False


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 50
    mcts_type: str = "gumbel"
    playout_cap_fraction: float = 0.25
    # Research bet (default 0.0 = off, byte-identical iid schedule): fraction
    # of base full plies that FORCE the slot's next net turn full too. The
    # base rate is rescaled to playout_cap_fraction/(1+pair) so the TOTAL
    # full-ply fraction — and therefore search cost and SF label volume — is
    # unchanged; fulls just arrive in consecutive pairs. Why: the sf_p0
    # policy-teacher (one-ply label shift, selfplay rows) only exists where
    # ply t-1 is ALSO a full labeled ply — iid scheduling makes that
    # playout_cap_fraction (~25%) of full rows; pairing doubles teacher
    # coverage for free. 1.0 = every base full is paired (~2x coverage).
    full_ply_pair_fraction: float = 0.0
    fast_simulations: int = 8
    gumbel_topk: int = 16
    # Clamps max_visit when sizing sigma(q) for the STORED training target
    # only -- 'search deep, trust it like a shallow search'. The played move
    # keeps the uncapped sigma, so play strength is untouched and an arena
    # cannot see this knob. 0 = off and bit-identical.
    # Rationale: mcts.gumbel.GumbelConfig.target_max_visit_cap.
    gumbel_target_max_visit_cap: int = 0
    # Undoes gumbel_policy_temp on the STORED target's log_prior term only.
    # Temperature's real job -- putting more candidates INTO the search -- is
    # kept; what stops is the tempering compounding through the loop, because
    # the stored row is the next generation's training target and gets divided
    # by T again on the next pass. Play is untouched, so an arena cannot see
    # this either. False = off and bit-identical.
    # Rationale: mcts.gumbel.GumbelConfig.target_untempered_prior.
    gumbel_target_untempered_prior: bool = False
    # Full-width first round at the root: every unvisited legal root child is
    # evaluated once before sequential halving, and the topk candidates are
    # chosen with sigma(q) from those evaluations. The round-0 simulations are
    # spent on top of `simulations` and counted in the row's search_budget.
    # False = off and bit-identical. Rationale: mcts.gumbel.GumbelConfig.root_full_width.
    gumbel_root_full_width: bool = False
    # Search-time twofold rule (#1581): "any_twofold" (default, bit-identical:
    # an earlier occurrence anywhere in the game is a draw) or
    # "in_tree_twofold" (lc0: only an occurrence at or after the root).
    # Rationale: mcts.gumbel.GumbelConfig.repetition_draw.
    gumbel_repetition_draw: str = "any_twofold"
    # Floor on the completed-Q spread the min-max rescale divides by (#1582).
    # 1e-8 = the legacy epsilon, bit-identical.
    # Rationale: mcts.gumbel.GumbelConfig.q_spread_floor.
    gumbel_q_spread_floor: float = 1e-8
    # lc0's PolicyTemperature for SELFPLAY search: the policy-head logits are
    # divided by this before they seed the tree, at the root AND at every leaf
    # (mcts.gumbel.apply_policy_temp, shared by the Python and C paths).
    # >1 softens the prior, <1 sharpens it, 1.0 = exact no-op.
    #
    # 1.0 is the production default and keeps the search bit-identical. It is
    # NOT free to move: policy_temp != 1.0 disables the compact-legal bf16 leaf
    # transport in gumbel_c (the C bf16 leaf softmax has no temperature hook,
    # so the alternative would be UNTEMPERED leaf priors), and with it the bf16
    # input transport. Price it on the broker path before raising it --- see
    # docs/experiment_ledger.md, "selfplay search policy temperature".
    gumbel_policy_temp: float = 1.0
    gumbel_c_scale: float = SELFPLAY_GUMBEL_C_SCALE
  # Direct finite-call research controls (scripts/simple_rl_loop.py), not
  # Worker/YAML settings. Defaults equal GumbelConfig's own defaults, so the
  # production mapping is bit-identical while they are untouched.
  # gumbel_c_visit -> GumbelConfig.c_visit: the sigma(q) floor at the root
  # halving AND in the descent, so it moves play and the stored target alike.
  # gumbel_target_q_rescale -> GumbelConfig.target_q_rescale: store-arm only
  # (see that field). ⚑ With a POSITIVE move temperature the played move is
  # sampled from the stored target, so a store-arm knob then reaches play too
  # (network_turn._resample_actions_with_temperature).
    gumbel_c_visit: float = 50.0
    gumbel_target_q_rescale: bool = True
  # gumbel_tree_reuse: True (production) carries the chosen child's subtree
  # into the next ply's search (network_turn passes root_node_ids), so a
  # "N sims" row's visits and sigma include inherited visits. False searches
  # every ply from a fresh root on exactly its own budget.
    gumbel_tree_reuse: bool = True
    gumbel_scale: float = 1.0
    gumbel_scale_after: float = 0.0
    gumbel_scale_decay_start_move: int = 0
    gumbel_scale_decay_moves: int = 0
    curriculum_gumbel_scale: float = 0.0
    curriculum_gumbel_scale_after: float = 0.0
    curriculum_gumbel_scale_decay_start_move: int = 0
    curriculum_gumbel_scale_decay_moves: int = 0
  # Volatility-aware Gumbel search: REMOVED with the pure-Python search route
  # (restore commit 1eb529ca). Kept so existing configs load; any non-zero
  # value is refused (yaml loader, and the C runner's assert_c_path_can_run).
    volatility_q_scale: float = 0.0
    volatility_fpu: float = 0.0
    volatility_anchor: float = DEFAULT_VOLATILITY_ANCHOR
  # C-search batching (audit C17). Both default 0 = byte-identical to the
  # behaviour before they existed, which is also what production runs today:
  # selfplay passed NEITHER of these, so the C runner fell back to
  # GSS_GPU_BATCH=1024 leaves per batch with no virtual loss.
  #
  # Within one sequential-halving round the tree cannot update, so every visit
  # allocated to a candidate descends to the SAME leaf. Measured at the realized
  # per-thread shape (~24 concurrent games, production 25/75 sim mix): 56.4% of
  # rows sent to the GPU are byte-identical duplicates. The rate is a function of
  # leaves-per-board = 1024/boards-per-call, so it is only meaningful quoted with
  # a board count -- 0.565 @12, 0.564 @24, 0.608 @48.
  #
  # gumbel_vloss_weight > 0 makes an in-flight leaf unattractive to the next
  # descent, so a batch fills with DISTINCT leaves instead: 2.2-2.4x more distinct
  # positions for ~4% fewer rows at the same batch size. LEGACY (the only mode
  # selfplay uses) values the pending visit as a loss; that pessimism IS the
  # spreading mechanism, which is why VLOSS_MODE_VIRTUAL_MEAN -- theoretically
  # cleaner, no value bias -- cannot fill a batch and is not offered here.
  #
  # gumbel_target_batch = 1 also removes the duplicates, by flushing every rep,
  # but costs ~8x the GPU round trips. Kept only as a control arm.
    gumbel_target_batch: int = 0
    gumbel_vloss_weight: int = 0
  # The rule below the root (finite simple-RL collects only, not Worker/YAML settings; the defaults are
  # GumbelConfig's, so the mapping is bit-identical while they are untouched).
  # gumbel_interior_raw_value -> GumbelConfig.interior_raw_value: the Gumbel descent completes unvisited
  # children from the network value of the node, as mctx does, instead of the running mean.
  # gumbel_full_tree -> GumbelConfig.full_tree: False descends below the root by PUCT at gumbel_c_puct /
  # gumbel_fpu_reduction (the root stays Gumbel). The C search refuses interior_raw_value with it.
    gumbel_interior_raw_value: bool = False
    gumbel_full_tree: bool = True
    gumbel_c_puct: float = GumbelConfig.c_puct
    gumbel_fpu_reduction: float = GumbelConfig.fpu_reduction
  # Per-board halving rounds (run_gumbel_root_many_c(per_board_rounds=...)).
  # False (default) = the boards of a search call share each sequential-halving
  # round, the search before the field existed. True needs
  # gumbel_target_batch 1 (refused otherwise): each board then starts its next
  # round as soon as its own visits are back, which cuts the network calls the
  # call takes and keeps every board's search what it is alone under the
  # in-tree twofold rule with a per-row evaluator (run_gumbel_root_many_c).
    gumbel_per_board_rounds: bool = False
  # Cross-ply leaf cache capacity (mcts/leaf_cache.py), 0 = off. EXECUTION-ONLY,
  # unlike the search knobs above: a hit keeps its place in its batch and only loses its
  # row, so the search is the cache-off search (with a forward that gives a row
  # the same output in any batch) and the network sees fewer rows. Passed to
  # the runner as `leaf_cache_entries`, beside the search shape, not in it.
    gumbel_leaf_cache_entries: int = 0

    def __post_init__(self) -> None:
        # Selfplay has one search, compiled Gumbel: "puct" is refused, and a
        # mixed-case "Gumbel" is normalised.
        object.__setattr__(self, "mcts_type", require_gumbel_search(self.mcts_type))
        if type(self.gumbel_per_board_rounds) is not bool:
            raise ValueError(f"gumbel_per_board_rounds must be a bool, got {self.gumbel_per_board_rounds!r}")
        if self.gumbel_per_board_rounds and self.gumbel_target_batch != 1:
            raise ValueError("gumbel_per_board_rounds needs gumbel_target_batch 1 (the runner refuses any other), "
                             f"got {self.gumbel_target_batch!r}")


@dataclass(frozen=True)
class DiffFocusConfig:
    enabled: bool = True
    q_weight: float = 6.0
    pol_scale: float = 3.5
    slope: float = 3.0
    min_keep: float = 0.025

  # ── Scale-free normalization (default OFF = bit-identical to the above) ──
  # `slope`/`min_keep` above are FIXED ABSOLUTE thresholds on a `difficulty`
  # whose scale is set by KL(prior || search target) -- i.e. by the SEARCH
  # config, which the diff-focus group does not own. The 2026-08-09 search
  # bundle moved that scale ~11.7x and silently saturated the clamp
  # (keep_rate 0.803 -> 0.956). See selfplay/diff_focus_norm.py for the
  # mechanism and the measured population definition.
  #
  # When `norm_enabled`, `difficulty` is divided by a running reference
  # quantile of ONE SelfplayState's own recent policy-bearing plies before the
  # clamp, and `norm_slope` REPLACES `slope` (they are in different units --
  # reusing one number for both would be a silent recalibration).
  # ⚑ "this worker's" is what this comment said until 2026-08-12 and it is
  # wrong: one estimator per SelfplayState == per `play_batch` call == per
  # selfplay THREAD (32 live per worker). `norm_shared` below is what makes it
  # per worker. Sizing anything off "per worker" understates it by 32x.
    norm_enabled: bool = False
  # Ring size, in policy-bearing plies, of ONE estimator's quantile window (see
  # the note on norm_enabled: that is per selfplay THREAD unless `norm_shared`).
  # 8192 puts the median's relative sd at 1.81% on real post-bundle data.
    norm_window: int = 8192
  # Plies required before the estimator arms. Below it the ORIGINAL
  # unnormalized branch runs, so warm-up is a documented regime, not a
  # third behaviour.
    norm_warmup: int = 1024
  # Reference quantile. Median: keeps zero at zero, equivariant under any
  # positive rescaling, 50% breakdown point.
    norm_quantile: float = 0.5
  # Replaces `slope` when normalization is active. 1.62 reproduces the mean
  # realized keep_rate of the whole healthy era (iters 1-735 of trial 379f6,
  # mean 0.8156) -- NOT the 0.8029 of iters 560-735, which is the bottom of a
  # 700-iteration monotone drift that is itself an artifact of the same
  # unnormalized scale.
    norm_slope: float = 1.62
  # Upper cap on the normalized `priority`, in units of the reference
  # quantile. 0 disables. Bounds how far the replay sampler can concentrate
  # on the extreme tail; does not affect `keep_prob`, which already saturates
  # at 1.0 far below this (at 1/norm_slope = 0.62 of the reference quantile).
    norm_clip: float = 8.0
  # Share ONE estimator across every selfplay thread of a worker process
  # instead of building one per `play_batch` call. Default OFF = today's
  # per-thread behaviour, bit-identical.
  #
  # ⚑ `norm_warmup` is per INSTANCE, and production runs
  # `--threaded-selfplay --selfplay-threads 32` on 4 workers => 128 instances,
  # so the realized warm-up is 128 x 1024 = 131,072 policy-bearing plies per
  # restart (~8.7% of the 1.5M replay window), and each instance also sees only
  # 1/32 of its worker's ply rate so it takes 32x the wall clock. Measured on
  # the live replay window 2026-08-12: ~160k of 1,498,168 rows (10.7%) written
  # unarmed across the two restart transients it held, priorities to 17.59
  # against a `norm_clip` of 8.0, each transient not clear until ~37 minutes in.
  # Sharing divides both costs by `selfplay_threads` and changes no arithmetic on
  # the armed path. See selfplay/diff_focus_norm.py.
    norm_shared: bool = False


@dataclass(frozen=True)
class GameConfig:
    max_plies: int = 240
    selfplay_fraction: float = 0.0
    # Finite, doled simple-RL experiment only.
    doled_stockfish_one_in: int | None = None
    doled_stockfish_value_rows: bool = False
    # Direct finite-call research control, not a Worker/YAML setting. Keep raw
    # difficulty diagnostics while bypassing both stochastic policy-row drops.
    # Fast/value-only eligibility and outcome adjudication are separate controls.
    policy_row_retention: str = "legacy"
    # Optional curriculum move budget, supported only by the asynchronous
    # StockfishPool route. 0 uses the main SF label/eval node budget.
    sf_move_nodes: int = 0
    # On fast-sim (playout-capped) plies, SF's per-slot node budget is scaled by
    # this factor (full-sim plies always use 1.0). INTENDED optimization, not a
    # weakened training target: SF labels (sf_policy/sf_wdl) only attach to full
    # plies (has_policy <=> is_full <=> last_net_full), which always get full
    # nodes -- so this never touches a training target. It only lets the
    # opponent play cheaply on the ~75% throwaway fast plies, saving SF compute.
    # Default 0.25 preserves the long-standing equilibrated behavior; raise
    # toward 1.0 only for a more consistently strong opponent (costs SF compute
    # on fast plies + a PID re-equilibration).
    sf_fast_ply_node_scale: float = 0.25
    # Research bet (default 0 = off): cap the node budget of LABEL-ONLY SF
    # queries (the selfplay P1 analysis queries) at this value, decoupling
    # label cost from the PID-controlled OPPONENT budget. The PID ramps
    # sf_nodes for opponent strength (winrate servo), but labels ride the same
    # number: at ~700k nodes nearly every recorded selfplay ply pays a ~700k
    # SF analysis, which dominates iteration wall time. The value-anchor
    # rationale assumes sf_wdl_use_cp_logistic=true: the cp-logistic label
    # (slope ~0.006) can barely distinguish 100k-node cp from 700k-node cp, so
    # the anchor loses ~nothing. With cp_logistic OFF, capped labels are SF's
    # native (sharper) WDL at the reduced depth — __post_init__ warns on that
    # combination because the load-bearing anchor silently degrades. The
    # MultiPV POLICY teachers (sf_policy/sf_p0/regret) do get a shallower
    # teacher — that's the tradeoff to watch (audit teacher regret). Applies
    # ONLY to label-only queries: curriculum opponent moves keep the full
    # budget, and curriculum label reuse (free full-strength move futures) is
    # untouched.
    sf_label_nodes_cap: int = 0
  # Floor for LABEL-ONLY SF queries (default 0 = off), the cap's mirror: raise
  # label queries to at least this budget, decoupling label QUALITY upward
  # from the PID-controlled opponent budget. Why it exists: with both knobs at
  # 0 the teacher rides the PID difficulty knob — the 2026-08-04 fresh restart
  # started sf_nodes at 50k, silently cutting the label teacher 11x versus the
  # old lineage's realized ~698k (median depth 8 at MultiPV 40, mate-blind in
  # sharp positions). The floor pins teacher depth while the PID stays free to
  # ramp opponent difficulty from anywhere. Cost: label queries no longer get
  # cheaper when the PID lowers sf_nodes; at ~700k the labels dominate
  # iteration wall time (that is the old lineage's long-standing cost shape).
  # Applied after the cap, so on a conflicting config (floor > cap > 0) the
  # floor wins — __post_init__ warns. Label-escalation re-queries are
  # unaffected (they have their own budget). Curriculum move queries are never
  # floored. Floor and cap need the StockfishPool route: the single-engine route
  # labels curriculum plies with the move query itself, so they are refused
  # there (single_engine_sf_budget_violations).
    sf_label_nodes_floor: int = 0
  # Research bet (default 0.0 = off; provable no-op: the gate returns before
  # any engine call and no record field is ever written): adaptive escalation
  # of the SF label on net-vs-label disagreement. When
  # |net search root Q - label Q| >= this gap (harvester nq/sq units:
  # q = wdl[W] - wdl[L] in [-1, 1], record POV), the label query is re-run
  # cold-TT (ucinewgame) at sf_label_escalate_nodes and the deep result
  # REPLACES the recorded label (sf_wdl + sf_policy target + sparse rows +
  # meta). Why: deep-SF audits of harvested net-vs-label disagreements show
  # the ~700k-node label is WRONG in 70-81% of high-gap cases (deep SF sides
  # with the net) — escalation fixes that label noise at the source. The
  # ORIGINAL label is preserved on the record (sf_wdl_original) so the
  # blind-spot harvester still sees the original gap — otherwise escalation
  # would hide exactly the positions it mines. Pool (async) label path only;
  # the sync StockfishUCI fallback path ignores the flag. Refused on a single
  # engine (single_engine_sf_budget_violations) rather than silently ignored.
    sf_label_escalate_q_gap: float = 0.0
  # Node budget for the escalated re-query. Never capped by
  # sf_label_nodes_cap and never touches the PID opponent budget.
    sf_label_escalate_nodes: int = 3_000_000
  # Hard per-game escalation cap — an escalated query costs ~10-30s of SF
  # CPU; uncapped it would crater selfplay throughput. First-N-over-threshold
  # (the streaming label path attaches results as they arrive, so a game's
  # gaps cannot be ranked up front; see _maybe_submit_label_escalation).
    sf_label_escalate_max_per_game: int = 2
    sf_policy_temp: float = 0.25
    sf_policy_label_smooth: float = 0.05
    sf_wdl_use_cp_logistic: bool = False
    sf_wdl_cp_slope: float = 0.010
    sf_wdl_cp_draw_width: float = 60.0
  # Candidate scoring for the SF POLICY target softmax (labels only — the
  # curriculum move-selection scores stay w+0.5d, the PID wdl_regret unit).
  # "wdl": w + 0.5*d, saturates in decisive positions (all moves ~1.0 when
  # clearly won, so the target cannot rank them). "cp": raw effective
  # centipawns (mate folded via mate_to_effective_cp), screened 07-31 +
  # conjugacy-audited 08-04 — decisive-position blunder mass roughly halved.
  # cp mode softmaxes at sf_policy_cp_temp (CENTIPAWN units; 16.2 matches the
  # screen's production-sharpness calibration, ~1.18 nats mean entropy) —
  # sf_policy_temp is win-fraction units and is not used in cp mode.
    sf_policy_score_mode: str = "wdl"
    sf_policy_cp_temp: float = 16.2
  # How the stored `search_wdl` training target's DRAW axis is built
  # (selfplay/network_turn.py, and its C twin in mcts/_mcts_tree.c). Research
  # bet, default "net_raw" = the production construction, bit-identical.
  #
  # "net_raw": D is the net's RAW root draw output, untouched by search, and it
  #   also CLAMPS the searched q to +-(1 - D). search_wdl is 0.31 of the trained
  #   value target (train/losses.py), so ~31% of its draw mass is the net
  #   grading itself, and the clamp caps the target's confidence on decisive
  #   rows (measured: binds on 12.27% of the lowest-d_raw quartile).
  # "parametric_q": the WHOLE triple comes from the searched q, through the
  #   cp-logistic family's own implied draw curve — the same family, and the
  #   same two knobs, the SF component of the blend uses. Zero net-WDL input,
  #   so the component's entire content is the search; and D -> 0 as |q| -> 1
  #   by construction, so no confidence cap exists to reintroduce.
  #   docs/model_heads.md holds the definition and derivation; the C recorder
  #   (_mcts_tree.c) is the only implementation.
    search_wdl_draw_mode: str = SEARCH_WDL_DRAW_NET_RAW
    soft_policy_temp: float = 2.0
    timeout_adjudication_threshold: float = 0.90
    volatility_source: str = "raw"
  # Tablebase outcome rule (chess_anti_engine/tablebase.py, module docstring):
  # "rule50_v1" (default since 2026-12-01, owner decision) -- cursed wins /
  # blessed losses are draws, wins/losses decisive only at a reset halfmove
  # clock -- for in-play adjudication, label rescoring and the in-search probe;
  # "theoretical_wdl" the legacy theoretical labels; "rule50_match_v1" the
  # strict finite route. Recorded in ShardMeta.syzygy_outcome_mode.
    syzygy_outcome_mode: str = "rule50_v1"
    syzygy_path: str | None = None
    # Optional lower-IO Syzygy path for ordinary high-volume Stockfish
    # searches. When set, selfplay can still route non-adjudicated <=6-piece
    # roots to syzygy_path for DTZ-correct play-throughs.
    stockfish_syzygy_path: str | None = None
    syzygy_rescore_policy: bool = False
  # How finalize relabels a finished game's RESULT from the tablebase (the
  # non-strict path). "last_wdl" (default, historical): the LAST position
  # `syzygy_outcome_mode` decides (`tablebase.rescore_game_samples`); under
  # theoretical_wdl that also overrides threefold and fifty-move draws (#1596).
  # "rule_aware" (opt-in, OWNER DECISION: changes labels when enabled): a game
  # the board ended by rule keeps its result; otherwise the EARLIEST position
  # the shared 50-move rule decides (`tablebase.rescore_game_rule_aware`; no
  # rule of its own; the natural outcome is read under the game's draw_rule,
  # "threefold" off the strict route). `syzygy_rescore_path` is the table set
  # that mode probes (None = syzygy_path); it may be LARGER than the set the
  # game was generated with, and it replaces syzygy_path rather than adding
  # to it, so it lists the 3-6-man directories too.
  # A GameConfig with a rescore path but no rule_aware is refused (builders
  # drop a stale one first: utils.syzygy_config.effective_rescore_path), and
  # play_batch refuses a rule_aware table set without WDL and DTZ for every
  # table, or without every other table its captures and promotions reach
  # (tablebase.require_rule_aware_tables). The shard stamp then reads
  # "<syzygy_outcome_mode>+rule_aware". Refused on the strict route.
  # Restart-only on the trainer, like syzygy_outcome_mode (and syzygy_path
  # too while rule_aware reads it as its table set).
    syzygy_rescore_mode: str = "last_wdl"
    syzygy_rescore_path: str | None = None
  # If true, end the game as soon as the position becomes TB-eligible and
  # use the TB-proven WDL as the outcome. Saves the rest of the MCTS work
  # that would have been spent playing out a known-result endgame.
    syzygy_adjudicate: bool = False
  # Fraction of games that actually adjudicate when syzygy_adjudicate is
  # on. 1.0 = always (max compute savings). < 1.0 lets some games play
  # through the endgame so the NN keeps training on endgame samples with
  # its own labels — prevents it from silently losing endgame skill while
  # the TB does the work.
    syzygy_adjudicate_fraction: float = 1.0
  # If true, override leaf WDL logits during MCTS with TB truth (UCI-style
  # in-tree probing). Pinned Q values collapse noisy endgame search paths.
    syzygy_in_search: bool = False
    categorical_bins: int = DEFAULT_CATEGORICAL_BINS
    hlgauss_sigma: float = 0.04
    # Research bet (default 0.0 = off, byte-identical to the ternary target):
    # blend the categorical (HL-Gauss) value target toward SF's objective eval
    # expected score so the 32-bin distributional head trains on a continuous
    # value instead of three {-1,0,+1} spikes.
    categorical_blend_frac: float = 0.0
    # Optional 3rd blend source for the categorical target: the net's own search
    # WDL (mirrors the main value head's search_wdl_frac). 0.0 = SF-only blend.
    categorical_search_blend_frac: float = 0.0
    policy_encoding: str = MODEL_POLICY_ENCODING
    input_history_encoding: str = LC0_HISTORY_LEGACY
    input_extra_features: str = EXTRA_FEATURES_V2_THREATS
    record_lc0_root_input: bool = False
  # Gated candidate: correct the lc0-root per-slot repetition planes. The C
  # encoder otherwise under-reports repetitions older than the cleared
  # hash_stack window (see encoding/rep_fix.py). Changes net inputs, so it is
  # warm-start + arena gated — default off keeps the encoding byte-identical.
    history_rep_fix: bool = False
  # Compute + store dynamic board-relation matrices: search evals get them as
  # attention-bias input, and samples carry them into shards for training.
    record_relations: bool = False
  # Persist the generating net's raw root policy prior top-1 (index + prob) on
  # every net-turn row. ~4 bytes/row. Default TRUE: the point of the field is
  # that the (prior top-1, MCTS move) same-model pair accumulates PASSIVELY in
  # every shard from the moment this code deploys, and a default-off knob would
  # need a yaml key to do anything -- which is the "wired but never enabled"
  # failure this field exists to route around. Flip to false only as a
  # throughput kill switch, and only on code that already defines this key: an
  # unknown yaml key is fatal at launch (see CLAUDE.md).
    record_prior_top1: bool = True
  # Write the dense sf_policy_target alongside the sparse MultiPV rows.
  # Flip to False only once (a) the full replay window carries sparse labels
  # AND (b) training runs with train.sf_policy_sparse_ce: true — the sparse
  # CE is then the sole policy_sf supervision and the dense vector is dead
  # weight in the shard.
    record_dense_sf_policy: bool = True
  # Research bet: record the P0 own-move SF teacher (the prior full ply's
  # sf_policy) on eligible selfplay rows, so policy_own can be taught toward
  # SF's recommended move for its own position (not just its own MCTS visits).
  # Default off (adds a policy-sized shard field). Pairs with train.w_sf_own.
    record_sf_p0_policy: bool = False

  # Research bet: record the P0 own-move SF cp-regret vector (per-move
  # normalized regret at the net's own position, from the prior full ply's raw
  # MultiPV) on eligible selfplay rows, so policy_own can be trained to minimize
  # expected SF regret directly. Default off (policy-sized shard field). Pairs
  # with train.w_sf_own_regret.
    record_sf_p0_regret: bool = False

  # Research bet (default off): keep fast-ply (playout-capped, has_policy=False)
  # records as VALUE-ONLY training rows instead of dropping them in finalize.
  # This is the missing half of KataGo's playout-cap randomization: cheap plies
  # exist to generate more games per compute, and their positions still carry
  # valid outcome/search-WDL/moves_left targets (~4x value rows per game, zero
  # extra SF cost — fast plies never get SF label queries). Policy heads stay
  # masked out via has_policy=0 (losses.py already handles it). Mind the batch
  # policy-density dilution (~1:4) and the positions-denominated replay window
  # spanning ~4x fewer games.
    record_fast_ply_value: bool = False

  # Inline blind-spot harvesting: if set, finished games append value-blind
  # positions (net's search says fine, in-loop SF says lost) as seed lines with
  # real history to this file (selfplay/blindspot_harvest.py). "" = off. Purely
  # a side output itself; the cadenced monitor later vets and promotes candidates
  # into opening_fen_list_path through the validated feed step.
    blindspot_harvest_out_path: str = ""

  # Direct finite-call research control, not a Worker/YAML setting (default
  # off; adds three policy-sized float32 shard arrays per policy row plus
  # scalars). Stores what the stored policy target was built from -- log
  # prior over the searched support, completed Q and visit count per root
  # child, the raw net value/WDL, the survivor's completed Q, the root-node
  # Q, the visits inherited by tree reuse, the halving survivor and the move
  # played -- so a target can be re-derived under different sigma knobs
  # without re-searching (mcts.gumbel_c.rebuild_improved_policy); and the
  # ply's simulation budget on every net-turn row. Compiled Gumbel path only.
    record_root_stats: bool = False

  # Game-end draw rule (utils/claimable_outcome.DRAW_RULES, issue #1604).
  # "threefold": drawn only once the position HAS occurred three times, or at
  # clock 100 -- the rule the native C board ends every game on, so it is what
  # the native route (rule50_v1 or theoretical_wdl) has always played. Its TB
  # adjudication does not read this field. "claimable" (the
  # strict rule50_match_v1 route's legacy rule): drawn as soon as the side to
  # move COULD claim. Only the strict route reads it; the native route refuses
  # "claimable" rather than accept and ignore it.
    draw_rule: str = DEFAULT_DRAW_RULE

  # Calibrated hard resign (selfplay/resign.py; the simple_rl collect only).
  # Direct finite-call research control, not a Worker/YAML setting: it needs
  # per-game RNG streams (``play_batch(game_rng_base=...)``) and is refused
  # without them. None (default) = off: no game ends by resignation and every
  # other resign field must stay at its default. Otherwise a game whose side to
  # move has a FULL-search root value <= resign_threshold on
  # resign_consecutive consecutive counted plies of its own, at least
  # resign_min_ply plies after the start, outside tablebase reach, resigns --
  # unless its per-game roll (probability resign_playthrough) plays it out to
  # measure the false-resign rate.
    resign_threshold: float | None = None
    resign_consecutive: int = 1
    resign_min_ply: int = 0
    resign_playthrough: float = 0.1

  # Short-term value targets (utils/short_value.py; the simple_rl collect only).
  # Direct finite-call research control, not a Worker/YAML setting. "" (default)
  # = off: finalize builds nothing and every row is what it was. Otherwise the
  # registered horizons (mean plies, increasing, comma-separated: "8", "4,8")
  # whose exponentially averaged future search values finalize stores on each
  # written row as ``short_value_target`` (rows whose remaining plies all have a
  # known value: a search, or one legal move). A STRING, in one canonical
  # spelling, so the value is the same object before and after a JSON record:
  # scripts/core_finite_collect.py rebuilds this config from one and compares
  # ``asdict`` with the saved copy (a tuple would come back as a list and differ).
    short_value_horizons: str = ""

  # P1 Stockfish label queries on network-turn records (stockfish_turn.
  # submit_async_sf_label_queries / finish_sf_annotation_and_moves, and the
  # label taken from a curriculum SF reply). True (default) = every collect
  # before the field. False: no label query is made, so every row's SF label
  # fields are absent (sf_wdl, sf_move_index, sf_multipv_raw, sf_label_meta,
  # sf_legal_mask, sf_volatility_target, priority_sf_search_gap: a shard of such
  # rows stores neither them nor their has_ flags, which readers zero-fill).
  # The games are the same games: no move, resign, adjudication or search reads
  # a label (the non-strict ply-cap adjudication is its own terminal query and
  # stays). Direct
  # finite-call control (the simple_rl collect's --no-sf-labels), not a
  # Worker/YAML setting: production trains on sf_wdl and the SF policy heads.
  # Refused with every GameConfig option that reads a label.
    sf_labels: bool = True

  # Leave out work of play that no game and no row reads. False (default) = all
  # of it is done, as before the field. True:
  #   * the record of a ply whose row is not built (a fast one without
  #     record_fast_ply_value) holds no planes, prior top-1 or root statistics,
  #     and its policy is worked out only where something reads it
  #     (network_turn.what_is_read);
  #   * no diagnostics of the search's policies (CompletedGameBatch.gumbel_policy_*);
  #   * on the strict tablebase route finalize asks for the best move only of
  #     positions in the tables whose row is built, and replays no board for the
  #     other route; a leaf asks for its DTZ only where the fifty-move rule needs it.
  # The games and the rows are the same, byte for byte. A record without planes
  # cannot be written to a resume file (selfplay/resume.py refuses it). Direct
  # finite-call control (the simple_rl collect's --drop-unread), not a
  # Worker/YAML setting.
    drop_unread: bool = False

    def __post_init__(self) -> None:
        validate_draw_rule(self.draw_rule)
        if self.drop_unread and self.blindspot_harvest_out_path:
            raise ValueError("drop_unread with blindspot_harvest_out_path: the harvest reads every ply's record")
        if not self.sf_labels:
            readers = {
                "record_sf_p0_policy": bool(self.record_sf_p0_policy),
                "record_sf_p0_regret": bool(self.record_sf_p0_regret),
                "sf_label_escalate_q_gap": float(self.sf_label_escalate_q_gap or 0.0) > 0.0,
                "categorical_blend_frac": float(self.categorical_blend_frac) != 0.0,
                "blindspot_harvest_out_path": bool(self.blindspot_harvest_out_path),
            }
            on = sorted(k for k, v in readers.items() if v)
            if on:
                raise ValueError(f"sf_labels=False with {', '.join(on)}: each reads the Stockfish label "
                                 "that sf_labels=False never queries")
        parse_short_value_horizons(self.short_value_horizons)
        validate_resign_options(threshold=self.resign_threshold, consecutive=self.resign_consecutive,
                                min_ply=self.resign_min_ply, playthrough=self.resign_playthrough)
        if self.draw_rule != DRAW_RULE_THREEFOLD and self.syzygy_outcome_mode != "rule50_match_v1":
            raise ValueError(
                f"draw_rule={self.draw_rule!r} needs syzygy_outcome_mode='rule50_match_v1': the native "
                "route ends games on the C board's genuine threefold / clock-100 rule only"
            )
        if self.policy_row_retention not in ("legacy", "all_eligible"):
            raise ValueError("policy_row_retention must be 'legacy' or 'all_eligible'")
        if int(self.sf_label_nodes_cap or 0) > 0 and not self.sf_wdl_use_cp_logistic:
            _LOG.warning(
                "sf_label_nodes_cap=%d with sf_wdl_use_cp_logistic=false: capped "
                "label queries produce SF's NATIVE WDL at the reduced depth, "
                "degrading the load-bearing sf_wdl anchor. The cap's cost-free "
                "rationale only holds for cp-logistic labels — enable "
                "sf_wdl_use_cp_logistic or drop the cap.",
                int(self.sf_label_nodes_cap),
            )
        cap = int(self.sf_label_nodes_cap or 0)
        floor = int(self.sf_label_nodes_floor or 0)
        if 0 < cap < floor:
            _LOG.warning(
                "sf_label_nodes_floor=%d exceeds sf_label_nodes_cap=%d: the "
                "floor is applied after the cap and wins, so the cap is "
                "effectively dead. Drop one of the two.",
                floor, cap,
            )
        # Hard error, not a warning: a typo'd mode would silently fall back to
        # "wdl" at every consumer (they all compare == "cp"), reverting the
        # target change while the config claims it is live.
        if self.sf_policy_score_mode not in ("wdl", "cp"):
            raise ValueError(
                f"sf_policy_score_mode must be 'wdl' or 'cp', got "
                f"{self.sf_policy_score_mode!r}"
            )
        if float(self.sf_policy_cp_temp) <= 0.0:
            raise ValueError(
                f"sf_policy_cp_temp must be > 0 (centipawns), got "
                f"{self.sf_policy_cp_temp!r}"
            )
        # Literal-compared like the modes below: a typo must not silently keep
        # the historical rescore while the config claims the arm is live. Also
        # refuses rule_aware with no table path and rule_aware on the strict
        # route (each accepted-then-ignored), and -- a GameConfig is built
        # whole -- a rescore path without rule_aware. The production builders
        # (TrialConfig, the worker reco) pass a stale path through
        # effective_rescore_path first, so a reverted trial never trips this.
        rescore_options = {
            "syzygy_rescore_mode": self.syzygy_rescore_mode,
            "syzygy_rescore_path": self.syzygy_rescore_path,
            "syzygy_path": self.syzygy_path,
        }
        validate_rescore_options(rescore_options, outcome_mode=self.syzygy_outcome_mode)
        refuse_unread_rescore_path(rescore_options)
        # Same reason as sf_policy_score_mode: every consumer compares against a
        # literal, so a typo'd mode would silently keep producing the OLD target
        # while the config claims the arm is live.
        if self.search_wdl_draw_mode not in SEARCH_WDL_DRAW_MODES:
            raise ValueError(
                f"search_wdl_draw_mode must be one of "
                f"{list(SEARCH_WDL_DRAW_MODES)}, got {self.search_wdl_draw_mode!r}"
            )
        # The parametric curve is only defined for a positive-width draw zone.
        # Refused here rather than in the C call so a bad pairing dies at config
        # build, before a single ply is recorded.
        if self.search_wdl_draw_mode == SEARCH_WDL_DRAW_PARAMETRIC_Q and not (
            float(self.sf_wdl_cp_slope) > 0.0 and float(self.sf_wdl_cp_draw_width) > 0.0
        ):
            raise ValueError(
                "search_wdl_draw_mode='parametric_q' needs sf_wdl_cp_slope > 0 and "
                f"sf_wdl_cp_draw_width > 0 (the SAME curve the SF component of the "
                f"value blend uses), got slope={self.sf_wdl_cp_slope!r} "
                f"width={self.sf_wdl_cp_draw_width!r}"
            )
        if (
            self.search_wdl_draw_mode == SEARCH_WDL_DRAW_PARAMETRIC_Q
            and not self.sf_wdl_use_cp_logistic
        ):
            _LOG.warning(
                "search_wdl_draw_mode='parametric_q' with sf_wdl_use_cp_logistic="
                "false: the search component's draw curve is the cp-logistic one "
                "while the SF component is SF's NATIVE WDL, so the two halves of "
                "the blended value target are no longer the same family. Intended "
                "pairing is cp-logistic on both.",
            )


def sf_workers_use_pool(sf_workers: int) -> bool:
    """THE pool-vs-single-engine predicate for a worker's ``--sf-workers``.

    ``WorkerSession._sync_stockfish`` builds a ``StockfishPool`` exactly when
    this is true and a single synchronous ``StockfishUCI`` otherwise. Every
    check that asks "which route will this worker take" (the worker's own
    session-start refusal, the driver's launch refusal, the live-reload
    decline) calls this instead of restating the comparison, so the guards
    cannot drift from the construction they guard.
    """
    return int(sf_workers) > 1


def single_engine_sf_budget_violations(
    *,
    sf_move_nodes: int,
    sf_label_nodes_floor: int,
    sf_label_nodes_cap: int,
    sf_label_escalate_q_gap: float,
    pooled: bool,
) -> list[str]:
    """Budget knobs the synchronous single-engine route would accept and ignore.

    On that route one query per curriculum ply is both the opponent's played
    move and the P1 label (``finish_sf_annotation_and_moves`` with
    ``play_curriculum_moves=True`` -> ``_eff_sf_nodes(for_move=False,
    for_label=False)``), so it can honour neither a separate move budget nor a
    label-only floor/cap without changing the opponent's strength. Applying the
    floor/cap to that combined query would move the PID's actuator; ignoring
    them is the silent-no-op defect. Refusing is the only honest option.
    ``sf_label_escalate_q_gap`` is ignored outright there: label escalation
    re-queries a pending POOL label future, and ``_maybe_submit_label_escalation``
    returns before any engine call on any non-pool engine.

    Returns one sentence per violated key; empty on the pool route or when
    every knob is 0 (the shared-budget behaviour every checked-in config uses).
    """
    if pooled:
        return []
    out: list[str] = []
    if int(sf_move_nodes or 0) > 0:
        out.append(
            f"sf_move_nodes > 0 requires StockfishPool (got {int(sf_move_nodes)}); "
            "the synchronous single-engine route cannot honour a separate "
            "curriculum move budget"
        )
    for key, value in (
        ("sf_label_nodes_floor", sf_label_nodes_floor),
        ("sf_label_nodes_cap", sf_label_nodes_cap),
    ):
        if int(value or 0) > 0:
            out.append(
                f"{key} > 0 requires StockfishPool (got {int(value)}); on the "
                "synchronous single-engine route a curriculum label is the "
                "opponent's move query, which takes neither floor nor cap, so it "
                "would apply to selfplay labels only"
            )
    if float(sf_label_escalate_q_gap or 0.0) > 0.0:
        out.append(
            "sf_label_escalate_q_gap > 0 requires StockfishPool (got "
            f"{float(sf_label_escalate_q_gap)!r}); label escalation runs only on "
            "the pool's asynchronous label path, so the synchronous single-engine "
            "route never escalates a label"
        )
    return out


def single_engine_sf_budget_message(problems: list[str]) -> str:
    """The refusal sentence for a non-empty violation list, with the fix."""
    return (
        "; ".join(problems) + ". Set each listed key to 0, or use at least 2 effective SF "
        "workers (worker --sf-workers; for driver-launched workers, "
        "distributed_worker_sf_workers)."
    )


def validate_sf_budget_transport(
    *,
    sf_move_nodes: int,
    sf_label_nodes_floor: int,
    sf_label_nodes_cap: int,
    sf_label_escalate_q_gap: float,
    pooled: bool,
) -> None:
    """Raise ``ValueError`` on any single-engine budget violation (see above)."""
    problems = single_engine_sf_budget_violations(
        sf_move_nodes=sf_move_nodes, sf_label_nodes_floor=sf_label_nodes_floor,
        sf_label_nodes_cap=sf_label_nodes_cap,
        sf_label_escalate_q_gap=sf_label_escalate_q_gap, pooled=pooled,
    )
    if problems:
        raise ValueError(single_engine_sf_budget_message(problems))


__all__ = [
    "DiffFocusConfig",
    "GameConfig",
    "OpponentConfig",
    "SearchConfig",
    "TemperatureConfig",
    "sf_workers_use_pool",
    "single_engine_sf_budget_message",
    "single_engine_sf_budget_violations",
    "validate_sf_budget_transport",
]
