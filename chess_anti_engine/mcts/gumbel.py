from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np

from chess_anti_engine.encoding.lc0 import LC0_HISTORY_LEGACY
from chess_anti_engine.encoding.features import EXTRA_FEATURES_V2_THREATS
from chess_anti_engine.moves import (
    MODEL_POLICY_ENCODING,
    policy_batch_to_full_if_needed,
)

if TYPE_CHECKING:
    import chess

def _gumbel(rng: np.random.Generator, size: int) -> np.ndarray:
    u = rng.random(size=size)
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    return -np.log(-np.log(u))


# Search-time twofold rule (#1581); `GumbelConfig.repetition_draw`.
# "any_twofold" (default, the legacy rule): a position that occurred ANYWHERE
# earlier in the game -- the pre-root history included -- is scored as an exact
# draw (q 0, solved DRAW) the first time the search reaches it.
# "in_tree_twofold" (lc0's rule): only an earlier occurrence at or after the
# search root counts; a position that repeats the pre-root history alone is
# searched normally and is a draw only on a genuine threefold.
REPETITION_DRAW_ANY_TWOFOLD = "any_twofold"
REPETITION_DRAW_IN_TREE_TWOFOLD = "in_tree_twofold"
# The value is the C code (`REPETITION_DRAW_*` in _search_terminal.h) that
# `MCTSTree.set_repetition_rule` takes.
REPETITION_DRAW_RULES: dict[str, int] = {
    REPETITION_DRAW_ANY_TWOFOLD: 0,
    REPETITION_DRAW_IN_TREE_TWOFOLD: 1,
}


def repetition_rule_code(rule: str) -> int:
    """The C code of a ``repetition_draw`` value; ValueError on anything else."""
    try:
        return REPETITION_DRAW_RULES[str(rule)]
    except KeyError:
        raise ValueError(
            f"repetition_draw must be one of {sorted(REPETITION_DRAW_RULES)}, got {rule!r}"
        ) from None


def is_repetition_since(board: chess.Board, min_stack_len: int) -> bool:
    """True when ``board``'s position occurred earlier at a move-stack length of
    at least ``min_stack_len`` (the root's, for the in-tree rule). The Python
    twin of ``cboard_is_repetition_since`` (_search_terminal.h)."""
    key = board._transposition_key()
    popped: list[chess.Move] = []
    try:
        while len(board.move_stack) > int(min_stack_len):
            move = board.pop()
            popped.append(move)
            if board.is_irreversible(move):
                return False
            if board._transposition_key() == key:
                return True
        return False
    finally:
        while popped:
            board.push(popped.pop())


# Floor on the completed-Q spread the min-max rescale divides by (#1582),
# `GumbelConfig.q_spread_floor`. 1e-8 is the legacy epsilon (bit-identical).
DEFAULT_Q_SPREAD_FLOOR = 1e-8
# A spread is at most 2 (Q in [-1, 1]); a floor above it compresses every
# spread, which is a different transform rather than a floor.
MAX_Q_SPREAD_FLOOR = 2.0


# Dataset-mean default for the volatility anchor; re-derive per experiment
# — this is the single source the
# SearchConfig/TrialConfig/worker plumbing defaults mirror.
DEFAULT_VOLATILITY_ANCHOR = 0.05

# Single source of truth for the SELFPLAY/RL Gumbel value-transform scale — the
# `gumbel_c_scale` the yaml pins and every plumbing default mirrors (SearchConfig,
# TrialConfig, the worker reco fallback, the published recommended_worker).
#
# DELIBERATELY different from PLAY_SEARCH_DEFAULTS["c_scale"] = 0.025 below. Do NOT
# "clean up" the two to agree: the optimal q_scale keys off the TOTAL sim budget, so
# no single value is sim-invariant and each deployment gets its own measured optimum.
#   selfplay @256 sims (2026-06-16 puzzle screen, n=1000): 0.1 -> 0.688 accuracy,
#     0.05 -> 0.652, 0.025 -> 0.598. Lowering it HURTS the RL regime.
#   UCI/match @8000 sims: 0.025 measured +301 Elo, adopted for the high-sim regime.
# tests/test_selfplay_gumbel_c_scale.py fails if anyone unifies them.
SELFPLAY_GUMBEL_C_SCALE = 0.1

# Single source of truth for the production PLAY/EVAL Gumbel search settings (UCI,
# puzzle eval, the standardized arena, the training-gate match). Reference this
# from every such entry point so the tuned optimum never drifts across call sites.
# DISTINCT from SELFPLAY/training search, which is YAML/reco-driven and intentionally
# keeps c_scale=0.1, no root split, linear root (the c_scale=0.025 win + root-log are
# high-sim PLAY tunings; for low-sim selfplay they are a no-op-to-sub-significant lever
# that needs a live A/B, not an offline flip). Search SHAPE only — NOT the sim count
# (that varies: UCI chunk_sims, puzzle --sims, arena matched_sims). Keys are
# GumbelConfig fields. Provenance (frozen deep-SF audit, paired regret-vs-sims):
# c_scale=0.025 +301 Elo @8k; c_visit_root=900 (inert under root-log, kept);
# c_scale_root=7/q_visit_exp_root=-1 LOG root keeps q_scale ~100 from 256 to millions
# of nodes instead of exploding (~25000 @1M) and reversing under more search.
#
# EVERY key here must be a knob a Gumbel search can actually act on. The four
# PUCT knobs that used to live here (c_puct / cpuct_factor / cpuct_base /
# fpu_reduction) were removed 2026-08-03: see INERT_GUMBEL_KNOBS below and
# PLAY_PUCT_DEFAULTS for their new home.
PLAY_SEARCH_DEFAULTS: dict[str, float | int] = {
    "c_scale": 0.025,
    "c_visit": 50.0,
    "c_visit_root": 900.0,
    "c_scale_root": 7.0,
    "q_visit_exp_root": -1.0,
    "topk": 32,
  # 1.0 is a numeric no-op (`apply_policy_temp` returns the logits unchanged),
  # so adding it here changed no search. It is here because ABSENCE was the
  # defect: `policy_temp` is a live positive control in the very audit that
  # named the four inert knobs, and it was the one shape knob no play-path
  # config surface could set -- not this dict, not `--*-gumbel`'s realized
  # dump, not the UCI CLI. A knob that cannot be set is not "at its default",
  # it is unreachable, and an unreachable knob reads as a settled question.
    "policy_temp": 1.0,
}

# GumbelConfig fields that PROVABLY cannot change a Gumbel search's output, and
# so must never appear in a "realized Gumbel search config" (play-path audit
# 2026-08-03, F2, repro `scratchpad/code_audit_20260803/repro_inert_knobs.py`:
# perturbing each gives L1 0.000000 over the returned policy and 0/4 moves
# changed, against positive controls topk/halving_div/policy_temp that move it).
#
# Why they are inert: the PUCT descent (`tree_select_child`, the ONLY consumer
# of c_puct/fpu_reduction in the tree) is reached only when `sel->full_tree` is
# false (`_mcts_tree.c:3160-3169`), and `GumbelConfig.full_tree` defaults True
# with nothing anywhere setting it false. cpuct_factor/cpuct_base are not even
# arguments of `start_gumbel_sims`; the C reads them off the tree via
# `set_cpuct_scaling`, which only the PUCT entry points call.
#
# The fields stay on GumbelConfig because `uci/search.py` reads them OFF the
# shared config object to drive its genuine PUCT descents (pucv, the multi-GPU
# pool, rpg's intra-candidate search) -- they are live there, and only there.
INERT_GUMBEL_KNOBS: frozenset[str] = frozenset(
    {"c_puct", "cpuct_factor", "cpuct_base", "fpu_reduction"}
)

# GumbelConfig fields no search in the package implements. They belonged to the
# volatility-aware arm of the pure-Python Gumbel search, which was removed with
# the rest of the Python search route on 2026-12-16 (restore commit
# 1eb529ca7b66b33b9836263439d34e90c144082b, docs/archive/python_reference_route.md).
# The fields and their yaml/CLI keys stay ACCEPTED so an existing config still
# loads, but a non-default value is refused loudly, never dropped: the yaml
# loader refuses it (`utils/config_yaml._check_volatility_search_unsupported`)
# and every search dispatch lands on `assert_c_path_can_run`, which refuses it
# (`tests/test_uci_search_options.py::test_the_c_path_refuses_a_python_only_knob`).
# The name is historical.
PY_ONLY_GUMBEL_KNOBS: frozenset[str] = frozenset(
    {"volatility_q_scale", "volatility_fpu"}
)

# The MIRROR: GumbelConfig fields the PYTHON reference search
# (`run_gumbel_root_many`, removed 2026-12-16; restore commit 1eb529ca) did not
# implement, while the C fast path does.
# Same silent-null shape from the other side, and it had no guard at all until
# 2026-08-24 (narrowed task #264 residual).
#
# CLASSIFICATION METHOD -- membership here is decided by finding the line that
# READS the field on each path, never by the field's name or by which module it
# "feels" like it belongs to. Per field:
#
#   full_tree
#     C  READS IT: `gumbel_c.run_gumbel_root_many_c` takes `_full_tree =
#        bool(cfg.full_tree)` and passes it to `start_gumbel_sims`, which
#        stores it as `g->sel.full_tree` (`_mcts_tree.c`, the `full_tree`
#        argument of the `start_gumbel_sims` signature).
#        `tree_gumbel_collect_leaf` then branches on `sel->full_tree`
#        (`_mcts_tree.c`, the `} else if (sel->full_tree) {` arm) to pick
#        `tree_gumbel_select_child` when true and `tree_select_child` -- the
#        PUCT descent -- when false.
#     PY IGNORED IT: `_collect_forced_leaf` (removed; restore commit 1eb529ca)
#        descended through
#        `_select_full_gumbel_child` UNCONDITIONALLY. The PUCT arm that used to
#        stand there was deleted as dead code (play-path audit 2026-08-03,
#        F12), so the string `cfg.full_tree` does not occur anywhere in this
#        module -- which is exactly what
#        `test_the_python_gumbel_descent_has_no_puct_arm_left`
#        (tests/test_inert_gumbel_knobs.py) asserts.
#
# ⚑ The two sets are NOT symmetric in how much a guard can close. A Python-only
# knob is honoured by the path it names, so `assert_c_path_can_run` at the C
# dispatch is the whole fix: reroute or zero it. A C-only knob at a non-default
# value is honoured by the C and ignored by the Python, so it needs TWO guards:
# `assert_python_path_can_run` on the Python dispatch (removed with the
# Python route, 2026-12-16), AND a refusal at the eval boundaries
# (`validate_gumbel_config`), because those instruments BANK the realized shape
# before anything has chosen a path.
C_ONLY_GUMBEL_KNOBS: frozenset[str] = frozenset({"full_tree"})

# Per-knob tail appended to the generic refusal in `_c_only_knob_problems`.
# A table rather than a sentence inside that loop: the loop's own text is true
# of EVERY C-only knob, while this one is true of `full_tree` alone, and a
# second knob added to the set above would otherwise silently inherit a
# paragraph about a PUCT descent it has nothing to do with. `.get(name, "")`,
# so a knob with nothing extra to say simply says nothing.
_C_ONLY_KNOB_DETAIL: dict[str, str] = {
    "full_tree": (
        ". A false full_tree also swaps the C descent to PUCT at "
        "c_puct/fpu_reduction, the knobs INERT_GUMBEL_KNOBS makes this same "
        "CLI refuse"
    ),
}


def _knob_differs_from_default(cfg: GumbelConfig, base: GumbelConfig, name: str) -> bool:
    """True when ``cfg.name`` is off its default. ONE rule for both knob sets.

    Compared as floats rather than raw, because the `--*-gumbel` parsers turn
    every override into one: `full_tree=0` reaches this as `0.0` and
    `full_tree=1` as `1.0`, against a `True` default that floats to `1.0`. So an
    explicit request for the shipped default is accepted whichever way it is
    spelled, and a bool field needs no special case.

    ⚑ Deliberately STRICTER than the consumer's own coercion for a bool.
    `full_tree=2` floats to `2.0` and is an offender here, while the C's
    `bool(cfg.full_tree)` would read it as True and run the default search --
    accepted, silently coerced, and banked as `2.0` in a realized-shape record
    naming a value nothing ran. That is this codebase's signature defect in
    miniature, so the strict comparison is the point rather than an accident of
    using `float`.

    A value `float()` cannot read is an offender too: it is certainly not the
    default, and raising a bare `TypeError` from inside a guard tells the
    operator nothing about which knob was wrong. `OverflowError` is in the
    catch because `float(10**400)` raises THAT and not `ValueError` -- one
    integer literal wide enough and the guard would have propagated the wrong
    exception type out of a function whose callers only wrap `ValueError`.

    ⚑ The plain `==` comes FIRST, before any coercion. Both current sets hold
    numeric fields, but a future C-only knob that is a `str` (an enum-shaped
    descent mode, say) would otherwise be a permanent offender AT ITS OWN
    DEFAULT: `float("linear")` raises, the fallback returns True, and every
    config in the repo fails the guard. Equality is also what "off its default"
    means; the float coercion is only here for the spellings equality misses.
    """
    default = getattr(base, name)
    value = getattr(cfg, name)
    if value == default:
        return False
    try:
        return float(value) != float(default)
    except (TypeError, ValueError, OverflowError):
        return True


def python_only_knobs_set(cfg: GumbelConfig) -> tuple[str, ...]:
    """Python-path-only fields on ``cfg`` that are at a non-default value."""
    base = GumbelConfig()
    return tuple(
        sorted(k for k in PY_ONLY_GUMBEL_KNOBS if _knob_differs_from_default(cfg, base, k))
    )


def c_only_knobs_set(cfg: GumbelConfig) -> tuple[str, ...]:
    """C-path-only fields on ``cfg`` that are at a non-default value."""
    base = GumbelConfig()
    return tuple(
        sorted(k for k in C_ONLY_GUMBEL_KNOBS if _knob_differs_from_default(cfg, base, k))
    )


def assert_c_path_can_run(cfg: GumbelConfig, *, where: str) -> None:
    """Refuse to enter the C Gumbel path with a knob set that it will not read:
    a removed volatility knob, or ``interior_raw_value`` on a PUCT descent.

    Raising beats warning here. A warning on a knob that silently does nothing
    still produces a complete, reproducible, wrong measurement. The only search
    that read these knobs (the Python route's volatility arm) is gone, so the
    caller's one correct move is to zero them.
    """
    if cfg.interior_raw_value and not cfg.full_tree:
        raise ValueError(
            f"{where}: interior_raw_value acts on the Gumbel descent only, and "
            "a false full_tree descends by PUCT, which never reads it. Turn one "
            "of the two off."
        )
    offenders = python_only_knobs_set(cfg)
    if not offenders:
        return
    raise ValueError(
        f"{where}: {', '.join(offenders)} are Python-path only knobs of the "
        "volatility-aware Gumbel search, which was removed with the pure-Python "
        "search route (restore commit 1eb529ca, "
        "docs/archive/python_reference_route.md). The C path has no code for "
        "them, so it would drop them silently and return a search that looks "
        "like a clean null. Set them to 0 (see PY_ONLY_GUMBEL_KNOBS)."
    )


# Lc0 classic-search defaults (Oct 2025 engine flags page) for the UCI engine's
# PUCT descent -- pucv and the multi-GPU PUCV pool, which really do
# consume these. NOT a Gumbel surface: do not merge back into
# PLAY_SEARCH_DEFAULTS (tests/test_inert_gumbel_knobs.py fails if you do).
PLAY_PUCT_DEFAULTS: dict[str, float] = {
    "c_puct": 1.75,
    "cpuct_factor": 3.89,
    "cpuct_base": 38739.0,
    "fpu_reduction": 0.33,
}

# The two C-path search controls that are NOT GumbelConfig fields, so no
# `dataclasses.replace`-based override surface can reach them --- not
# PLAY_SEARCH_DEFAULTS above, not `gumbel_overrides`, not arena_standard's
# `--cand-gumbel`. That is precisely how they went missing: every arena Elo in
# docs/experiment_ledger.md was measured at `vloss_weight=0`, the pre-C17
# duplicate-leaf search, while production selfplay ran `gumbel_vloss_weight: 1`
# (ledger 2026-07-28, "SECOND, INDEPENDENT arena/production divergence"). They
# are function arguments of `run_gumbel_root_many_c`, so they have to be passed
# explicitly at every call site; these constants are the PLAY/UCI side of that
# pair, mirrored by `uci.search.SearchWorker` and the `--vloss-weight` /
# `MinibatchSize` defaults so the play shape cannot drift from the engine.
# The TRAINING side is not here: it is yaml-driven (`gumbel_vloss_weight` /
# `gumbel_target_batch` in the selfplay SearchConfig) and must be read from the
# production config, never hard-coded.
PLAY_SEARCH_VLOSS_WEIGHT = 3
PLAY_SEARCH_TARGET_BATCH = 0


@dataclass
class GumbelConfig:
    simulations: int = 50
    topk: int = 16
    temperature: float = 1.0
    # Prior temperature on the policy-head logits before they seed the tree
    # (logits/policy_temp). >1 softens the prior, <1 sharpens it; 1.0 = no-op.
    policy_temp: float = 1.0
    c_visit: float = 50.0
    # Library default == the SELFPLAY/RL optimum; PLAY/EVAL entry points override
    # it from PLAY_SEARCH_DEFAULTS. `GumbelConfig()` is used as "the RL shape by
    # construction" (scripts/audit_targets.py), so the two must stay bound.
    c_scale: float = SELFPLAY_GUMBEL_C_SCALE
    c_puct: float = 2.5
    # Lc0 classic visit-dependent Cpuct (PUCT descent only). factor<=0 = fixed.
    # Library default factor=0 preserves training bit-identity; UCI play uses
    # PLAY_SEARCH_DEFAULTS (1.75 / 3.89 / 38739).
    cpuct_factor: float = 0.0
    cpuct_base: float = 38739.0
    fpu_reduction: float = 1.2
    # ⚑ The three DESCENT value-transform knobs that used to sit here --
    # `q_visit_exp` (exponent on max_visit), `q_global_scale` (scale the descent
    # by the ROOT's max child-visit) and `q_visit_floor` (additive decoupled
    # floor) -- were DELETED, never promoted. They were sweep leftovers from the
    # root/descent split work: no config in this repo ever set one, they are
    # absent from PLAY_SEARCH_DEFAULTS, and the axis that DID pay off is the
    # separate ROOT family (`c_scale_root` / `q_visit_exp_root` / `c_visit_root`)
    # below, which production PLAY runs as the log root.
    #
    # The C still accepts all three as optional `start_gumbel_sims` arguments, so
    # `gumbel_c` passes their former defaults (1.0 / 0 / -1.0) as literals -- see
    # the call sites there. That keeps the search bit-identical while removing the
    # knob: deleting a knob pinned at its default is behaviour-identical by
    # construction, and `tests/test_descent_qknob_deletion_parity.py` measures it.
    # ── sigma does two jobs with one number; this splits them ──────────────
    # The improved policy softmax(log_prior + sigma*Qbar) is used for TWO
    # different purposes that want DIFFERENT sigmas:
    #   PLAY   -- the move actually made. Wants the strength-optimal sigma; the
    #             c_scale sweep put that near 0.2 for this net.
    #   TARGET -- the row stored for training. Wants a SMALLER sigma, because a
    #             move the target never puts mass on is a move the next
    #             generation's prior stops proposing, so search never revisits
    #             it. Sharpening the target is not free the way sharpening play
    #             is: play errors cost one game, target errors are absorbed.
    # ⇒ the strength-optimal sigma is an UPPER BOUND on the training-optimal
    # sigma, and running one number for both pins the target to that bound.
    #
    # This knob expresses the split the way the operator thinks about it --
    # "search deep, but only TRUST the result as much as a shallow search" --
    # by clamping the max_visit that feeds sigma for the STORED target only:
    #     sigma_target = c_scale * (c_visit + min(max_visit, cap))
    # Sims-invariant by construction: raise `mcts_simulations` later and the
    # target's trust stays put, which a bare c_scale override cannot do.
    #
    # 0 = OFF and bit-identical (one sigma, current behaviour). The played move
    # is NEVER affected: sequential halving keeps the uncapped sigma, and so
    # does the temperature sample. That also means an arena is structurally
    # blind to this knob -- the only yardsticks are target quality against the
    # deep-SF ruler and, downstream, a training run.
    target_max_visit_cap: int = 0
    # ── the OTHER term of the same softmax: log_prior ─────────────────────
    # `policy_temp` divides the policy-head logits before they seed the tree,
    # so the prior that reaches `softmax(log_prior + sigma*Qbar)` is the
    # TEMPERED one. That is right for CANDIDATE SELECTION -- softening the
    # prior is how temperature puts more moves INTO the search -- and wrong for
    # the row we store, because the stored row is the next generation's
    # training target and the head is tempered AGAIN on the next pass:
    #     L -> L/T -> target = L/T + sigma*Qbar -> head learns it -> L/T again
    # whose fixed point is L* = sigma*Qbar * T/(T-1), i.e. 3*sigma*Qbar at
    # T=1.5. The policy head's independently learned information is discounted
    # geometrically toward a target determined ENTIRELY by Q.
    #
    # lc0 runs PolicyTemperature 1.45 safely because it trains on VISIT COUNTS,
    # which carry no additive log_prior term, so tempering never re-enters the
    # target algebraically. Gumbel-MuZero's completed-Q target does. Same knob,
    # different target algebra, opposite safety.
    #
    # Measured on live shards 2026-08-10 (ledger commit 46c1489e6): stored
    # H(policy_target) 0.9849 -> 1.2136 against a pre-registered 1.14 plateau
    # bar, and median KL(prior||target) up 11.8x. In a loop that is converging
    # that KL SHRINKS; it grew an order of magnitude because the target kept
    # running away from the head chasing it.
    #
    # True = keep the tempered prior for candidate selection and undo the
    # temperature in the STORED target's log_prior term only. False = OFF and
    # bit-identical. Like `target_max_visit_cap` this leaves the played move on
    # the tempered arm, so an arena cannot see it -- the yardstick is target
    # quality against the deep-SF audit set.
    target_untempered_prior: bool = False
    # ── the THIRD target-only knob: sigma's UNITS, not its size ───────────
    # mctx's `rescale_values`, store-arm only. True (default, production) =
    # completed-Q is min-max stretched to [0,1] before sigma, so the locally
    # best move gets the full c_scale*(c_visit+max_visit) logits of authority
    # whether the Q spread is a decisive 0.5 or 0.01 of 1-3-visit noise --
    # at 100 sims / topk 16 most candidates hold 1-3 visits, so noise gets
    # decisive weight on top of an already-sharp prior (the 2026-08-20 audit's
    # mechanism for "target sharper than the net and right only 46%").
    # False = sigma in ABSOLUTE Q units: authority proportional to the real
    # value distinction. Play arm always rescales (the search is frozen);
    # like the two knobs above, an arena is structurally blind to this one and
    # the yardstick is target quality against the deep-SF audit set.
    # ⚑ PROBE-ONLY: not yaml-wired. If it is ever wired, it MUST join the
    # positive-move-temperature refusal in utils/config_yaml.py (:~646)
    # alongside the cap/untempered pair, for the identical
    # _resample_actions_with_temperature reason.
    target_q_rescale: bool = True
    # Sequential-halving divisor: each round keeps ceil(n_cands/halving_div).
    # 2 = standard halving (keep top half; default). 3/4 = more aggressive
    # elimination (fewer rounds, visits concentrate on survivors sooner).
    # BOTH paths read it: the C at construction (`start_gumbel_sims`), the
    # Python reference search through the shared `halving_keep_count` /
    # `halving_rounds_left` below -- see their note, the Python path having its
    # own hardcoded div-2 copy was a real defect.
    halving_div: int = 2
    # Search-time twofold rule (#1581): REPETITION_DRAW_ANY_TWOFOLD (default,
    # bit-identical: an earlier occurrence anywhere in the game, history
    # included, scores the position as a draw) or REPETITION_DRAW_IN_TREE_TWOFOLD
    # (lc0: only an occurrence at or after the root; a carried subtree's stale
    # draw marks are reverted at the next search). BOTH paths read it: the C
    # through `MCTSTree.set_repetition_rule` before `start_gumbel_sims`, the
    # removed Python reference search read it in `search_terminal_value`
    # (restore commit 1eb529ca).
    repetition_draw: str = REPETITION_DRAW_ANY_TWOFOLD
    # Floor on the completed-Q spread that the min-max rescale divides by
    # (`rescale` in `_completed_q_transform`; `fmax(max_q - min_q, F)` at both C
    # sites, root halving and descent). The default 1e-8 is the legacy epsilon
    # and bit-identical: ANY spread is stretched to [0, 1], so in a decided
    # position -- every Q within rounding of +-1 -- a 1e-6 difference gets the
    # full c_scale*(c_visit+max_visit) authority and decides the move (#1582).
    # A larger F leaves spreads below F compressed to spread/F, so differences
    # far below F stop overriding the prior; spreads >= F are unchanged. BOTH
    # paths read it: the C as the trailing `start_gumbel_sims` arg (always
    # passed; a build without it is refused by ext_check), the Python in
    # `_completed_q_transform`.
    q_spread_floor: float = DEFAULT_Q_SPREAD_FLOOR
    # What the DESCENT uses as a node's own value v when it fills in the Q of
    # unvisited moves: (v + T * weighted_q) / (T + 1), T = visits below the node.
    # False (default, bit-identical) = the running mean W/N. That mean already
    # contains the visited moves' Q, so they count twice and the network value
    # weighs 1/(T+1)^2 instead of 1/(T+1). True = the network's raw value of the
    # node, as in the Gumbel MuZero paper and mctx. The root halving and the
    # returned policy use the raw root value under either setting.
    # Classic Gumbel descent only: root-parallel and PUCT descend by PUCT.
    interior_raw_value: bool = False
    # Root-halving c_visit override (value-transform floor at the root sequential-
    # halving site only; descent keeps c_visit). Root and descent want different
    # floors: a large root floor (~670) makes one c_scale fit every sim count's
    # root q_scale, while a small descent floor (c_visit~50) keeps deep subtrees
    # from over-trusting Q. >= 0 sets the root floor; < 0 (default) = use c_visit
    # at both sites (legacy). BOTH paths read it: the C at construction
    # (`start_gumbel_sims`), the Python reference search in `_root_sigma_scale`.
    c_visit_root: float = -1.0
    # Root-halving-ONLY value-transform overrides (root and descent want
    # DIFFERENT transforms: the high-sim plateau is a root over-trust problem,
    # but the good mid-sim regret needs a tiny LINEAR descent q_scale). The root
    # reads c_scale_root / q_visit_exp_root; the descent keeps c_scale and is
    # always LINEAR in max_visit. Set q_visit_exp_root<0 for a LOG root
    # (slow-growth, sim-invariant 256->millions) while the descent stays linear.
    # Sentinels: c_scale_root<0 -> use c_scale; q_visit_exp_root>=90 -> exponent
    # 1.0, i.e. a LINEAR root (what selfplay runs). That sentinel used to read
    # the deleted `q_visit_exp`, whose default was 1.0, so pinning it to the
    # literal is the same search. BOTH paths read these: the C resolves the
    # sentinels at construction (`start_gumbel_sims`), the Python reference
    # search resolves them per call in `_root_sigma_scale`.
    c_scale_root: float = -1.0
    q_visit_exp_root: float = 99.0
  # ⚑ C-PATH ONLY -- see `C_ONLY_GUMBEL_KNOBS` above for which line reads it on
  # which path (the Python path and its `assert_python_path_can_run` guard
  # were removed 2026-12-16; restore commit 1eb529ca). True = the
  # Gumbel descent below the root, which is what BOTH paths run and the only
  # thing the Python path can run.
    full_tree: bool = True
  # Full-width first round at the root (default False = off, bit-identical).
  # True = before sequential halving, every searched legal root child that has
  # no visits yet gets exactly one simulation (one evaluation each, batched),
  # and the topk candidates are then chosen by gumbel + log prior + sigma(q)
  # using those evaluations (the Gumbel paper's rule once all actions have a
  # Q) instead of gumbel + log prior alone. sigma is the PLAY-arm root
  # transform (no target-only knobs); its scale uses the root's max child
  # visit count -- 1 on a fresh root, the carried count on a reused one, where
  # at production c_visit the re-ranking is close to "rank by Q". The halving
  # schedule over the candidates is unchanged and still spends `simulations`;
  # the round-0 simulations are spent ON TOP and counted apart
  # (RootSearchStats.prelude_visits -> the row's root_prelude_visits; they are
  # in root_child_visits; search_budget stays the budget given). Selfplay runs
  # round 0 on FULL plies only: a playout-cap fast ply stores no policy target,
  # so it skips round 0 (`per_game_root_full_width`). Sibling sidecars: with it
  # on, a candidate eliminated after the first halving round has 2 visits, not 1,
  # so more children pass the materialiser's min_visits=2 and pair weights shift
  # up -- never compare sidecars across knob settings without a Confounds line.
  # Read by the C runner only
  # (`run_gumbel_root_many_c`); the Python reference search refuses it.
    root_full_width: bool = False
    add_noise: bool = True  # Backward-compatible gate; use gumbel_scale for partial noise.
    gumbel_scale: float = 1.0
    input_history_encoding: str = LC0_HISTORY_LEGACY
    input_extra_features: str = EXTRA_FEATURES_V2_THREATS
  # ⚑ NOT A SEARCH FIELD -- CARRIED METADATA. Unlike the two encoding fields
  # above it, NEITHER search path reads this: `gumbel_c` drives the C encoders
  # off `cfg.input_history_encoding` / `cfg.input_extra_features`, and the
  # policy WIDTH is inferred from the array instead, by
  # `_policy_logits_to_full` -> `moves.policy_batch_to_full_if_needed`, which
  # takes no encoding argument. (Every `*_for_encoding` helper in `moves/encode`
  # that still has a `policy_encoding` parameter opens with `del
  # policy_encoding`; train space is always compact 1858.) So this is inference
  # by SHAPE, and it covers a 1858 net and a 4672 ONNX net without being told.
  #
  # Its real consumers, both of which pass it along rather than act on it:
  #   * `selfplay.match.pick_moves_for_boards` and `uci.__main__._build_engine`
  #     WRITE it from the loaded checkpoint's own `model.policy_encoding`;
  #     `tests/test_arena_match_smoke.py` pins that threading.
  #   * `eval.puzzles.run_puzzle_eval` is the only production READ
  #     (`gumbel_cfg.policy_encoding`), and it reads it only as the fallback
  #     source for writing the same field back onto a `dataclasses.replace`.
  # Net: zero consumers, so it is metadata that says which head produced the
  # logits, not a knob.
  #
  # ⚑ Grepping the NAME finds a third site that is not a third reader:
  # `inference_cache._ENCODING_ATTRS` lists `"policy_encoding"` as part of the
  # eval-cache identity, so a cached row cannot be served across an encoding
  # change. It reads that attribute off whatever `resolve_encoding_source`
  # walks the wrapper chain to -- in production the MODEL -- and a
  # `GumbelConfig` is never in that chain. Same name, different object; it does
  # not make the paragraph above false.
  #
  # Documented rather than deleted (the write sites and
  # their test are real and a 4672-output net is a live case), and rather than
  # guarded (a guard on a non-default value would refuse `az_4672`, which the
  # ONNX loader legitimately sets -- `onnx/load.py`). Both halves of that map
  # are pinned by `test_neither_search_path_reads_policy_encoding` and
  # `test_the_only_production_reader_of_policy_encoding_is_still_the_one_named`
  # (tests/test_c_only_gumbel_knobs.py), so this paragraph cannot rot into a
  # comment about a field that has since grown a consumer.
    policy_encoding: str = MODEL_POLICY_ENCODING
  # Compute dynamic board-relation matrices per eval and pass them to the
  # evaluator as attention-bias input (model.use_dynamic_relations).
    compute_relations: bool = False
  # ── Volatility-aware search: REMOVED (both default OFF) ─────────────────
  # Only the pure-Python search implemented these, and it was removed on
  # 2026-12-16 (restore commit 1eb529ca). The fields stay so existing configs
  # load; a non-zero volatility_q_scale / volatility_fpu is refused
  # (`assert_c_path_can_run`, the yaml loader). What they used to mean:
  # volatility_q_scale: exponent scaling the sigma(q) value-transform
  # constant per node by predicted volatility. The effective scale is
  #   c_scale * (volatility_anchor / vol)^volatility_q_scale
  # clipped to [1/volatility_factor_clip, volatility_factor_clip] x c_scale,
  # so at vol == anchor the behavior is IDENTICAL to today. High predicted
  # volatility -> smaller sigma -> flatter value transform -> candidates
  # survive halving longer; low volatility -> trust the value sooner.
    volatility_q_scale: float = 0.0
  # volatility_fpu: pessimistic first-play urgency — unvisited children's
  # completed value becomes mixed_value - volatility_fpu * vol (Q units).
    volatility_fpu: float = 0.0
  # Dataset-mean anchor for the volatility head's scalar summary (mean of
  # the 3 head components). Derive from a recent shard window before an
  # experiment and pin it here —
  # the normalization must stay frozen within an arena sweep.
    volatility_anchor: float = DEFAULT_VOLATILITY_ANCHOR
    volatility_factor_clip: float = 4.0


# Sanity band for the policy prior temperature, in the ONE place both the
# loader (`trial_config._policy_temperature`) and the hot-path predicate
# (`policy_temp_active`) read it from.
#
# ⚑ These are semantic bounds, not float32 bounds, and deliberately far tighter.
# The float32 cliffs are ~1e-38 (a logit of magnitude 1 divides to +inf) and
# ~1e39 (every logit divides to zero / denormal, i.e. an exactly uniform prior).
# Anything past ~20 is already uniform IN EFFECT long before it is numerically
# invalid --- at T=1e300 `apply_policy_temp` returns all-zero logits, which is
# search with the policy head switched off, and `math.isfinite` waves it
# through. That is the failure the band exists to close, so the band has to sit
# where the knob stops being a temperature rather than where IEEE754 stops.
#
# 0.05 / 20.0 are 8x beyond the widest values anything here has used: the
# sharpest tested is 0.4, the softest 2.5, and production runs 1.5 with a
# decided floor of 1.2. A run wanting more than a 13x departure from production
# is not tuning a prior temperature and should say so in the ledger first.
POLICY_TEMP_MIN = 0.05
POLICY_TEMP_MAX = 20.0


def policy_temp_active(policy_temp: float) -> bool:
    """True when ``policy_temp`` will actually change the priors.

    THE single definition of "tempering is on". ``apply_policy_temp`` below,
    both bf16 fast-path gates in ``gumbel_c`` and the worker's realized-shape
    log line all call this, so the transport gate, the arithmetic and the
    operator-facing claim can never drift apart: a guard has to share the
    criterion's instrument or it is guarding a different question.

    Out-of-band values read as *off* rather than raising because this is the hot
    path; config loading rejects the same set (``trial_config._policy_temperature``)
    so they cannot reach here from the yaml in the first place.

    ⚑ The band, not just ``isfinite``, is what makes this safe. ``nan`` falls out
    via the comparison and ``inf`` used to read as ACTIVE --- ``apply_policy_temp``
    then returns all-zero logits, a uniform prior over every legal move,
    announced in the realized-shape log line as tempering working normally. But
    ``isfinite`` closes only the literal: ``1e300`` produces the identical
    all-zero prior and ``1e-300`` produces all-inf, both finite and both
    ACTIVE under a bare ``pt > 0``. The yaml cannot deliver any of them, but
    ``arena_standard.py --cand-gumbel policy_temp=1e300`` reaches
    ``dataclasses.replace`` without passing the loader's validator. This
    predicate is THE definition of "tempering is on", so it agrees with the
    loader on the whole rejection set rather than leaving one entry point a hole.
    """
    pt = float(policy_temp)
    return math.isfinite(pt) and POLICY_TEMP_MIN <= pt <= POLICY_TEMP_MAX and pt != 1.0


# The divisor the C sequential halving silently raises anything smaller to:
# `g->halving_div = (halving_div >= 2) ? halving_div : 2` (_mcts_tree.c).
MIN_HALVING_DIV = 2

# The candidate count the candidate-selection sites silently raise
# anything smaller to: `m = max(2, ...)` in `gumbel_c._realized_candidate_width`
# and in the removed Python reference search
# (`_init_board_search_state`, restore commit 1eb529ca). ⚑ `topk` never
# reaches the C at all (zero occurrences in `_mcts_tree.c`): the C is handed the already-chosen
# candidate LIST, so "the C signature rejects it" -- which an earlier revision
# of this file claimed as the reason topk needed no check -- was false, and
# `topk` 0 / 1 / -5 all run m=2 while every record names the operator's number.
# `topk` is in PLAY_SEARCH_DEFAULTS, so that record is written on every row.
MIN_TOPK = 2


def validate_gumbel_config(cfg: GumbelConfig, *, where: str) -> None:
    """Refuse a search config carrying a value the search will not run.

    THE band's second home is not allowed to exist, so this is where every
    externally-built ``GumbelConfig`` is checked -- CLI overrides, ``setoption``
    seeds, anything that reaches ``dataclasses.replace`` without passing the
    yaml loader's validator (``trial_config._policy_temperature``).

    Call it at CONSTRUCTION/OVERRIDE boundaries, not per search call: the hot
    path deliberately cannot raise (``policy_temp_active`` reads an out-of-band
    temperature as *off* because it runs per leaf), and that is exactly why the
    refusal has to happen where the config is built instead.

    ⚑ It refuses rather than repairs. Clamping ``policy_temp=1e300`` to 20.0
    would run a search the operator did not ask for, and defaulting it to 1.0 is
    what happens today -- silently, under a record naming 1e300. A sweep over
    out-of-band temperatures produces identical arms banked as different
    settings, which is the c_puct Swiss (play-path audit 2026-08-03 F2) with a
    live knob instead of a dead one.

    What it checks, and why each one is a silent no-op rather than a crash:

    * **every numeric field finite.** Each sentinel in this file is a
      COMPARISON, and every comparison against ``nan`` is False, so a non-finite
      knob does not fail loudly -- it takes the fallback arm. ``nan`` is neither
      ``< 90`` nor ``>= 90``, so ``q_visit_exp_root=nan`` silently reverts the
      root to the linear exponent 1.0; ``c_scale_root=nan`` silently reverts to
      ``c_scale``; ``policy_temp=inf`` reads as off.
    * **``policy_temp`` inside the band.** ⚑ 1.0 is INSIDE the band and valid --
      it is the identity, and ``policy_temp_active`` reports it as "off" for
      that reason alone, not because it is out of range. So the check cannot be
      ``not policy_temp_active(...)``: that would refuse the shipped default and
      the whole PLAY shape with it. Everything genuinely outside the band
      reaches ``apply_policy_temp`` and returns the priors untouched.
    * **``halving_div >= MIN_HALVING_DIV``** and **``topk >= MIN_TOPK``**, both
      integral. Below the minimum each is silently raised (see the constants);
      a fractional value is silently TRUNCATED by the ``int()`` every consumer
      applies, so ``halving_div=2.9`` and ``topk=2.9`` are 2.
    * **``C_ONLY_GUMBEL_KNOBS`` at their defaults** -- today ``full_tree``. See
      ``_c_only_knob_problems`` below for why this one needs a second guard
      when ``PY_ONLY_GUMBEL_KNOBS`` does not.

    What it deliberately does NOT check, so this does not grow into a second
    opinion about knobs that already have one:

    * the sentinel RANGES (``c_scale_root < 0``, ``c_visit_root < 0``,
      ``q_visit_exp_root >= 90``, ``target_max_visit_cap <= 0``). Every value
      inside one of those is a legitimate spelling of "off" rather than a
      request that got dropped, and ``mcts.search_options.branch_note`` is the
      shipped answer for telling an operator so.
    * ``INERT_GUMBEL_KNOBS`` and ``PY_ONLY_GUMBEL_KNOBS`` -- refused by the
      ``--*-gumbel`` parsers and by ``assert_c_path_can_run`` respectively. A
      knob with a guard does not need a second one.
    * ``simulations`` and the rest: no measured silent-clamp site. The rule for
      adding one is the rule these three met -- point at the line that swallows
      the value, not at an intuition about what "should" be out of range.

    Raises ``ValueError``; CLI surfaces wrap it in ``SystemExit`` so an operator
    gets the message and not a traceback.
    """
    problems: list[str] = []
    for f in fields(cfg):
        value = getattr(cfg, f.name)
      # ⚑ Coerce, do not isinstance-whitelist. `np.float32(nan)` is not an
      # instance of `float` (only float64 subclasses it), so a whitelist SKIPS
      # numpy scalars -- an accept-then-ignore inside the guard against
      # accept-then-ignore. `str` is excluded first because the encoding fields
      # are strings and `float("nan")` would parse one spelled that way.
      # `OverflowError` is in the catch because `float(10**400)` raises THAT,
      # not `ValueError` -- an int too wide for a float used to escape this
      # loop as an exception type no caller wraps.
        if isinstance(value, (bool, str)):
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(numeric):
            problems.append(
                f"{f.name}={value!r} is not finite, so every gate that reads it "
                "takes its fallback arm instead of failing: the search runs a "
                "shape nobody asked for and the record names yours"
            )
  # Deliberately NOT skipped for a non-finite value already reported above:
  # `nan`/`inf` are out of band too, and the operator-facing phrase "outside
  # the band" is what tells them the knob -- not the float -- is the problem.
    pt = float(cfg.policy_temp)
    if pt != 1.0 and not policy_temp_active(pt):
        problems.append(
            f"policy_temp={pt!r} is outside the band where it does anything "
            f"([{POLICY_TEMP_MIN}, {POLICY_TEMP_MAX}] inclusive; 1.0 is inside "
            "it and valid -- the identity), so apply_policy_temp would return "
            "the priors untouched and the search would run UNTEMPERED (T=1.0) "
            "while every record of it names your value"
        )
    problems.extend(
        _clamped_int_problems(
            "halving_div", cfg.halving_div, minimum=MIN_HALVING_DIV,
            clamped_by=(
                "the C search (`g->halving_div = (halving_div >= 2) ? "
                "halving_div : 2`, _mcts_tree.c)"
            ),
            runs_instead="STANDARD halving",
        )
    )
    problems.extend(
        _clamped_int_problems(
            "topk", cfg.topk, minimum=MIN_TOPK,
            clamped_by=(
                "the candidate-selection site (`m = max(2, ...)` in "
                "gumbel_c._realized_candidate_width; topk never reaches the C)"
            ),
            runs_instead=f"a {MIN_TOPK}-candidate root",
        )
    )
    if str(cfg.repetition_draw) not in REPETITION_DRAW_RULES:
        problems.append(
            f"repetition_draw={cfg.repetition_draw!r} is not one of "
            f"{sorted(REPETITION_DRAW_RULES)}"
        )
    floor = float(cfg.q_spread_floor)
    if math.isfinite(floor) and not 0.0 < floor <= MAX_Q_SPREAD_FLOOR:
        problems.append(
            f"q_spread_floor={floor!r} is outside (0, {MAX_Q_SPREAD_FLOOR}]: the C "
            "search refuses <= 0, and a floor above the largest possible spread "
            "compresses every spread rather than flooring the small ones"
        )
    if cfg.interior_raw_value not in (False, True):
        problems.append(
            f"interior_raw_value={cfg.interior_raw_value!r} is not a bool; the "
            "search would run it as True while the record names your value"
        )
    problems.extend(_c_only_knob_problems(cfg))
    if problems:
        raise ValueError(f"{where}: " + "; ".join(problems))


def _c_only_knob_problems(cfg: GumbelConfig) -> list[str]:
    """Refusals for a C-path-only knob moved off its default.

    ⚑ This is a SECOND guard on a knob that already has one
    (``assert_python_path_can_run``, removed with the Python search on 2026-12-16), which the
    docstring above says a knob does not need. ``full_tree`` is the exception, and the reason is what makes it
    different from ``PY_ONLY_GUMBEL_KNOBS``:

    * A Python-only knob is HONOURED by the path it names. The C dispatch guard
      is therefore the whole fix -- reroute, or zero it -- and the config is
      runnable either way.
    * A C-only knob is honoured by the C and IGNORED by the Python. The dispatch
      guard makes the Python path fail loudly instead of lying, but the
      instruments that call this validator BANK a realized shape
      (``arena_standard.SideSearch.realized_gumbel`` into the JSONL,
      ``audit_targets`` into its header) at config-assembly time. (The Python
      search was removed 2026-12-16, restore commit 1eb529ca; the
      refusal stays for the PUCT-descent reason below.)

    ⚑ That is true of MOST callers, not all, and the refusal is deliberately
    unconditional anyway. There are seven ``validate_gumbel_config`` callers;
    ``scripts/gen_random_selfplay_shards.py`` is a counter-example -- it calls
    this validator and ``assert_c_path_can_run`` on adjacent lines, so ITS path
    is known at assembly time and the "banked before the path is chosen"
    argument does not apply to it. It is refused all the same, and no parameter
    is offered to exempt it, for two reasons. A gate whose callers can opt out
    is a gate that eventually nobody is inside, and a caller genuinely wanting a
    PUCT descent has a cheaper honest route: construct the ``GumbelConfig``
    directly and hand it to ``run_gumbel_root_many_c``, which never consults
    this function. So the C capability survives exactly where it is asked for
    explicitly, and is refused on every path that would record it.

    Of the seven, only ``arena_standard`` and ``audit_targets`` can carry a
    USER-SUPPLIED ``full_tree`` today -- they are the two with a generic
    ``k=v`` ``GumbelConfig`` override surface. The other five expose named
    flags with no ``full_tree`` among them, so for those the refusal is a
    tripwire against a future flag rather than a live rejection.

    And the value it would let through is worse than a null. A FALSE
    ``full_tree`` does not turn the descent off, it switches it to
    ``tree_select_child``, the PUCT descent driven by
    ``c_puct``/``fpu_reduction`` -- the very knobs ``INERT_GUMBEL_KNOBS`` makes
    these same CLIs refuse, on the stated grounds that ``full_tree=True`` makes
    them unreachable. So an accepted ``--cand-gumbel full_tree=0`` would run a
    PUCT descent the operator cannot tune, pinned at ``GumbelConfig``'s own
    untuned ``c_puct=2.5`` / ``fpu_reduction=1.2`` rather than the tuned
    ``PLAY_PUCT_DEFAULTS`` 1.75 / 0.33 -- and it would falsify the refusal
    message printed two branches away in the same parser.

    ``full_tree=1`` (the shipped default, spelled explicitly) passes, for the
    same reason ``policy_temp=1.0`` does: it is a real request for the search
    that actually runs, on BOTH paths, so banking it is truthful.

    The C capability itself is untouched: ``run_gumbel_root_many_c`` still
    accepts and honours a false ``full_tree`` for a caller that constructs the
    config directly and knows which path it is on. What is refused is reaching
    it through an instrument that would bank the answer.

    ⚑ The prose above deliberately spells that value "a false ``full_tree``"
    rather than as an assignment: ``test_nothing_sets_full_tree_false_anywhere_
    in_the_tree`` (tests/test_inert_gumbel_knobs.py) greps every non-comment
    line of the package for the assignment, because something SETTING it false
    un-inerts ``INERT_GUMBEL_KNOBS``. Discussing the value is not setting it,
    and the grep is worth more than the nicer sentence.
    """
    offenders = c_only_knobs_set(cfg)
    if not offenders:
        return []
    return [
        f"{name}={getattr(cfg, name)!r} is C-path only (mcts.gumbel."
        "C_ONLY_GUMBEL_KNOBS): run_gumbel_root_many_c reads it and branches the "
        "C descent on it, the Python reference search does not read it at all, "
        "and the realized-shape record is written before any search runs"
        f"{_C_ONLY_KNOB_DETAIL.get(name, '')}"
        for name in offenders
    ]


def _clamped_int_problems(
    name: str, raw: float | int, *, minimum: int, clamped_by: str,
    runs_instead: str,
) -> list[str]:
    """Refusals for an integer knob that is silently clamped and truncated.

    Two ways to lose a value in one knob, so two messages: below ``minimum`` it
    is raised by the consumer, and a fractional value is truncated by the
    ``int()`` every consumer applies. Neither says anything at runtime.
    """
  # A non-finite value is reported by the finiteness pass; comparing it here
  # would take the fallback arm and report nothing.
    value = float(raw)
    if not math.isfinite(value):
        return []
    out: list[str] = []
    if value < minimum:
        out.append(
            f"{name}={raw!r} is below {minimum}, which {clamped_by} silently "
            f"raises to {minimum}, so the search would run {runs_instead} "
            "under a record naming your value"
        )
    elif not value.is_integer():
        out.append(
            f"{name}={raw!r} is not an integer and every consumer applies "
            f"int(), so the search would run {name}={int(value)} under a "
            "record naming your value"
        )
    return out


def apply_policy_temp(pol: np.ndarray, *, cfg: GumbelConfig) -> np.ndarray:
    """Scale policy logits by the prior temperature before they seed the tree.
    T>1 softens the prior, T<1 sharpens it, 1.0 (or <=0) = no-op. Shared by the
    Python and C (gumbel_c) search paths so both honor policy_temp identically."""
    pt = float(getattr(cfg, "policy_temp", 1.0))
    if policy_temp_active(pt):
        return pol / pt
    return pol


def _policy_logits_to_full(pol_logits: np.ndarray, *, cfg: GumbelConfig) -> np.ndarray:
    pol = apply_policy_temp(np.asarray(pol_logits, dtype=np.float32), cfg=cfg)
    return policy_batch_to_full_if_needed(pol, fill_value=-1e9)


def target_log_prior(log_prior: np.ndarray, *, cfg: GumbelConfig) -> np.ndarray:
    """The STORED improved policy's ``log_prior`` term, with ``policy_temp`` undone.

    Returns ``log_prior`` ITSELF (same object, so callers can test identity and
    skip the second softmax entirely) whenever the two terms coincide: the knob
    is off, or tempering was not applied in the first place.

    ── why multiplying by T *is* the raw-logit derivation, not an approximation

    The call site builds the prior as a softmax over the search's legal set of
    the ALREADY-TEMPERED logits (the inline root softmax in ``gumbel_c``; the
    removed Python search did the same, restore commit 1eb529ca), and ``apply_policy_temp`` is literally
    ``logits / T``. So for every legal action ``a``::

        log pri[a] = raw[a]/T - logsumexp(raw[legal]/T)
        T * log pri[a] = raw[a] - T*logsumexp(raw[legal]/T)

    The subtracted term does not depend on ``a``, and the improved policy is a
    softmax, which is invariant to an additive constant. ``T * log_prior`` is
    therefore EXACTLY the untempered log-prior the raw logits would have given,
    not a reconstruction of it -- no second softmax, no extra array.

    ── why not plumb the raw logits down instead

    They were not uniformly available. The removed Python search's
    ``_build_improved_policy_for_board`` sees only ``_BoardSearchState.priors``,
    and ``gumbel_c``'s compact-root arm never
    materialises full-width logits at all (it receives bf16 logits for the legal
    subset). Carrying them to both sites would add two new hot-path shapes to
    recompute a value that is already exact here.

    ── the two places the identity has an edge, both harmless

    * ``log_prior`` is floored at ``log(1e-12)``. A prior AT that floor scales to
      ``T*log(1e-12)`` rather than its true (smaller) untempered value, i.e. this
      over-states a move that already holds < 1e-12 of the prior mass. After the
      softmax it is ~1e-18 either way; both arms round it to nothing.
    * The identity assumes ``pri`` is a PURE tempered softmax over the search's
      legal set. It is -- Gumbel adds its noise to the SCORE, not to the prior,
      and ``gumbel_c`` prunes terminal-draw moves BEFORE the softmax, not after.
      That assumption is not left as a comment:
      ``tests/test_untempered_target_prior.py`` runs both search paths and
      compares against a prior recomputed from the model's raw logits.

    ⚑ The gate is ``policy_temp_active``, THE definition of "tempering is on",
    shared with ``apply_policy_temp``. It has to be the same predicate: a
    non-active-but-finite ``policy_temp`` (1e300, 1e-300, nan) leaves the priors
    UNTEMPERED, and undoing a temperature that was never applied would multiply
    the log-prior by 1e300. A guard that does not share the criterion's
    instrument is guarding a different question.
    """
    if not bool(cfg.target_untempered_prior):
        return log_prior
    pt = float(getattr(cfg, "policy_temp", 1.0))
    if not policy_temp_active(pt):
        return log_prior
    return log_prior * pt


def gumbel_policy_diagnostics(
    *,
    probs: np.ndarray,
    action: int,
    legal: np.ndarray,
    candidates: list[int] | np.ndarray | None,
) -> dict[str, float]:
    """Cheap diagnostics for the final Gumbel training policy."""
    legal = np.asarray(legal, dtype=np.int64)
    if legal.size == 0:
        return {}

    p = np.asarray(probs, dtype=np.float64)
    legal_p = np.maximum(p[legal], 0.0)
    total = float(legal_p.sum(dtype=np.float64))
    if total <= 0.0 or not np.isfinite(total):
        return {}
    legal_p = legal_p / total

    top_local = int(np.argmax(legal_p))
    top_action = int(legal[top_local])
    top_prob = float(legal_p[top_local])
    action_prob = float(p[int(action)]) if 0 <= int(action) < p.shape[0] else 0.0
    positive = legal_p[legal_p > 0.0]
    entropy = float(-(positive * np.log(positive)).sum(dtype=np.float64))

    cand_mask = np.zeros_like(legal, dtype=np.bool_)
    cand_count = 0
    if candidates is not None:
        cand_set = {int(a) for a in candidates}
        cand_count = len(cand_set)
        if cand_count > 0:
            cand_mask = np.array([int(a) in cand_set for a in legal], dtype=np.bool_)
    cand_mass = float(legal_p[cand_mask].sum(dtype=np.float64)) if cand_count > 0 else 0.0
    non_cand_top = (
        float(legal_p[~cand_mask].max(initial=0.0)) if cand_count > 0 else 0.0
    )

    return {
        "top_prob": top_prob,
        "action_prob": max(0.0, float(action_prob)),
        "entropy": entropy,
        "eff_moves": float(np.exp(entropy)),
        "candidate_mass": cand_mass,
        "non_candidate_top_prob": non_cand_top,
        "argmax_is_candidate": 1.0 if (cand_count > 0 and bool(cand_mask[top_local])) else 0.0,
        "argmax_is_action": 1.0 if top_action == int(action) else 0.0,
        "legal_count": float(legal.size),
        "candidate_count": float(cand_count),
    }


def _sigma_scale(*, max_visit: int, cfg: GumbelConfig) -> float:
    return float(cfg.c_scale) * (float(cfg.c_visit) + float(max_visit))


def _root_sigma_scale(*, max_visit: int, cfg: GumbelConfig) -> float:
    """Root-halving sigma(q) scale — mirrors the C root site exactly.

    Must match ``_mcts_tree.c`` ``gss_score_and_halve`` so the final improved
    policy reconstructed at the searched root uses the SAME q_scale the C
    halving loop used to eliminate candidates. Otherwise ``probs_out`` and any
    ``temperature > 0`` sampling (e.g. ``arena_standard`` at 0.1) are scored
    with the legacy linear transform while the played move came from the
    root-log transform — two different search shapes for one PLAY config.

    Falls back to the descent knobs when the root-only ones are unset
    (``c_visit_root``/``c_scale_root`` < 0), matching the C construction-time
    resolution.

    ⚑ ``q_visit_exp_root >= 90`` resolves to the literal exponent ``1.0``. It
    used to resolve to ``cfg.q_visit_exp``, one of the three deleted descent
    knobs, whose default was exactly 1.0 -- so this is the same arithmetic with
    the dead branch removed, not a behaviour change. The C keeps the same
    resolution (``q_visit_exp_root < 90 ? q_visit_exp_root : q_visit_exp``)
    because ``gumbel_c`` passes it the literal 1.0 for ``q_visit_exp``.
    The deleted ``q_visit_floor`` branch (``floor + csr*mv_term`` when >= 0)
    was likewise unreachable at its -1.0 default.
    """
    cvr = float(cfg.c_visit_root) if float(cfg.c_visit_root) >= 0.0 else float(cfg.c_visit)
    csr = float(cfg.c_scale_root) if float(cfg.c_scale_root) >= 0.0 else float(cfg.c_scale)
    qer = float(cfg.q_visit_exp_root) if float(cfg.q_visit_exp_root) < 90.0 else 1.0
    mv = float(max_visit)
    if qer < 0.0:
        return csr * math.log1p(cvr + mv)
    mv_term = mv if qer == 1.0 else mv**qer
    return csr * (cvr + mv_term)


def volatility_search_enabled(cfg: GumbelConfig) -> bool:
    """True when any volatility-aware search mechanism is switched on."""
    return float(cfg.volatility_q_scale) != 0.0 or float(cfg.volatility_fpu) != 0.0


def _completed_q_transform(
    *,
    actions: list[int] | np.ndarray,
    priors: np.ndarray,
    visits: np.ndarray,
    qvalues: np.ndarray,
    raw_value: float,
    cfg: GumbelConfig,
    epsilon: float | None = None,
    root: bool = False,
    max_visit_cap: int = 0,
    rescale: bool = True,
) -> np.ndarray:
    """DeepMind mctx completed-by-mix-value Q transform for Gumbel scores.

    ``rescale`` is mctx's ``rescale_values``: True (the default, and the only
    production behaviour) min-max stretches completed-Q to [0,1] BEFORE the
    sigma scale, so the locally-best move gets the full
    ``c_scale*(c_visit+max_visit)`` logits of authority regardless of the
    ABSOLUTE Q spread -- a 0.01 spread of 1-3-visit noise and a decisive 0.5
    spread get identical weight. False keeps sigma in absolute Q units
    (only the softmax-invariant min shift is applied), so authority is
    proportional to the real value distinction. Used only by the stored-target
    arm (``GumbelConfig.target_q_rescale``); the play arm always rescales.

    ``epsilon`` is the spread floor the rescale divides by; None (every caller)
    reads ``cfg.q_spread_floor``, whose default is the legacy 1e-8.

    ``max_visit_cap`` > 0 clamps the ``max_visit`` that feeds sigma(q). Used
    only by the stored-target arm of the improved policy (see
    ``GumbelConfig.target_max_visit_cap``); 0 = no clamp = legacy.

    ⚑ It shrinks SIGMA ONLY -- it is not "the transform a smaller search would
    have produced", and must not be described that way. The completed-Q vector
    still comes from the full search: the visit counts, the visit-weighted
    ``mixed_value`` and therefore the value imputed to every UNVISITED child are
    all untouched. The two coincide exactly only when every child is visited, so
    the mix-value branch is untaken -- which at production's sims/legal-move
    ratio is the exception, not the rule (with two unvisited children out of
    five the capped and genuinely-shallow transforms differ by ~0.03 in Q-scale
    units). The honest statement is the one in
    ``GumbelConfig.target_max_visit_cap``: search deep, TRUST the result like a
    shallow search.
    """
    actions_arr = np.asarray(actions, dtype=np.int64)
    visits_f = np.asarray(visits, dtype=np.float64)
    q = np.asarray(qvalues, dtype=np.float64)
    prior = np.maximum(np.asarray(priors, dtype=np.float64), np.finfo(np.float64).tiny)

    if actions_arr.size == 0:
        return np.zeros((0,), dtype=np.float64)

    visited = visits_f > 0.0
    sum_visits = float(visits_f.sum(dtype=np.float64))
    sum_probs = float(prior[visited].sum(dtype=np.float64)) if visited.any() else 0.0
    if sum_probs > 0.0 and np.isfinite(sum_probs):
        weighted_q = float((prior[visited] * q[visited] / sum_probs).sum(dtype=np.float64))
    else:
        weighted_q = float(raw_value)
    mixed_value = (float(raw_value) + sum_visits * weighted_q) / (sum_visits + 1.0)

    completed = np.where(visited, q, mixed_value)
    min_q = float(completed.min())
    max_q = float(completed.max())
    completed = completed - min_q
    if rescale:
        floor = float(cfg.q_spread_floor) if epsilon is None else float(epsilon)
        completed = completed / max(max_q - min_q, floor)
    max_visit = int(visits_f.max(initial=0.0))
    if max_visit_cap > 0 and max_visit > max_visit_cap:
        max_visit = int(max_visit_cap)
    scale = (
        _root_sigma_scale(max_visit=max_visit, cfg=cfg)
        if root
        else _sigma_scale(max_visit=max_visit, cfg=cfg)
    )
    return scale * completed


def _select_top_m_with_gumbel(
    *,
    legal: np.ndarray,
    pri: np.ndarray,
    sim_budget: int,
    topk: int,
    add_noise: bool,
    gumbel_scale: float,
    rng: np.random.Generator,
) -> tuple[list[int], dict[int, float]]:
    """Sample top-m root actions via Gumbel(logit + noise). Caller filters trivial cases.

    Returns (cands, gumbels_for_all_legal). ``m`` is bounded so sequential halving
    can still allocate ≥1 visit per action per round.
    """
    log_pri = np.log(np.maximum(pri[legal], 1e-12))
    scale = float(gumbel_scale) if add_noise else 0.0
    g = scale * _gumbel(rng, legal.size) if scale > 0.0 else np.zeros(legal.size, dtype=np.float64)
    score: np.ndarray = g + log_pri

    if sim_budget <= 1:
        m = 1
    else:
        m_cap = max(2, (sim_budget + 1) // 2)
        m = max(2, int(min(int(topk), int(legal.size), int(m_cap))))

    kth = min(m - 1, int(score.size) - 1)
    top_idx = np.argpartition(-score, kth)[:m]
    cands = legal[top_idx].astype(int).tolist()
    gumbels = {int(a): float(gg) for a, gg in zip(legal.tolist(), g.tolist(), strict=True)}
    return cands, gumbels


# --- pure halving-schedule arithmetic (mirrors _mcts_tree.c) ------------------
#
# ⚑ These lived in `uci/root_parallel_gumbel.py`, which meant the Python
# reference search (`run_gumbel_root_many`) had its own hardcoded copy of the
# div-2 schedule and never read `cfg.halving_div` at all. One implementation
# now, imported by the root-parallel UCI search (and, until its removal on
# 2026-12-16, by the Python reference search).


def halving_rounds_left(n_candidates: int, halving_div: int = 2) -> int:
    """Ceil-divisions of ``n_candidates`` by ``halving_div`` down to 1.

    Mirrors the ``while (tmp > 1) { rounds_left++; tmp = (tmp+div-1)/div; }``
    loop in ``gss_begin_round``.
    """
    div = max(MIN_HALVING_DIV, int(halving_div))
    rounds = 0
    tmp = int(n_candidates)
    while tmp > 1:
        rounds += 1
        tmp = (tmp + div - 1) // div
    return rounds


def halving_visits_per_action(
    n_candidates: int, budget_remaining: int, halving_div: int = 2,
) -> int:
    """Per-candidate sims for the current round (``gss_begin_round``)."""
    if n_candidates <= 1:
        return int(budget_remaining)
    rounds_left = halving_rounds_left(n_candidates, halving_div)
    return max(1, int(budget_remaining) // (int(n_candidates) * rounds_left))


def halving_keep_count(n_candidates: int, halving_div: int = 2) -> int:
    """Survivors after one halving round (``gss_score_and_halve``)."""
    div = max(MIN_HALVING_DIV, int(halving_div))
    keep = (int(n_candidates) + div - 1) // div
    return max(1, min(keep, int(n_candidates) - 1))
