# Model heads — outputs, targets, losses

Reference detail for `ChessNet`'s multi-task heads (moved out of CLAUDE.md;
source of truth for the loss wiring is `train/losses.py`).

Policy heads emit policy-size logits — **lc0_1858 compact in production**,
legacy az_4672 (search itself uses the 4672 action ids; the shared lookups are
in `moves/torch_maps.py`).

| Head output | Shape | Training target | Target source | Loss | Weight knob |
|---|---|---|---|---|---|
| `policy` / `policy_own` | policy logits | `policy_t` (soft) | Gumbel completed-Q **improved policy** over all legal moves (`rec.policy_probs` = softmax(log prior + σ(completed Q)) at the searched root — the paper's recommended target, NOT raw visit counts). Move-selection temperature affects only the played move, not this target. **Optionally retempered at loss time by `policy_target_temp` (default 1.0 = identity, accepted range [0.5, 4.0], startup-only) — see the note below.** | CE, legal-masked | `w_policy` |
| `policy_soft` | policy logits | `policy_soft_t` (soft) | Same improved policy as `policy_t`, retempered via `apply_policy_temperature(soft_policy_temp)` (typically softer) | CE, legal-masked | `w_soft` |
| `policy_future` | policy logits | `future_policy_t` (soft) | The t+2 record's `policy_probs` — improved policy at position t+2 (predict-own-reply) | CE, masked by the t+2 legal set `future_legal_mask` on rows with `has_future_legal_mask` (unmasked only where the row carries no mask) | `w_future` |
| `policy_sf` | policy logits | `sf_policy_t` (soft) | Softmax over SF's MultiPV candidate WDL scores + label smoothing. SF labels are queried at **P1** (after the net's move), so this is the **opponent's reply distribution**, NOT a move-teacher for the sample's own position — the `sf_p0_*` fields (one-ply shift, selfplay rows) provide that. `sf_move_index` is the stored bestmove pointer, used only by the `sf_move_acc` metric. | CE (soft), masked by the P1 legal set `sf_legal_mask` on rows with `has_sf_legal_mask`; with `sf_policy_sparse_ce` on, rows carrying `sf_multipv_raw` use sparse CE (`train/sparse_sf_ce.py`) instead | `w_sf_move` |
| `wdl` | 3 logits | three-way soft blend | `game_frac`·game outcome (one-hot) + `sf_wdl_frac`·SF eval + `search_wdl_frac`·own MCTS root WDL (fracs live-tunable). `sf_wdl` is a **cp-logistic** label (`sf_wdl_use_cp_logistic`, slope/draw-width in config), soft by construction, not SF's native near-one-hot WDL. See the blend note below. Within `wdl_terminal_outcome_plies` of the game's end part of the search share moves to the outcome (default 0 = off) | soft CE on the blend | `w_wdl` + the three `*_frac` knobs |
| `sf_eval` | 3 logits | `sf_wdl` (soft) | SF's WDL eval only (auxiliary, **not** used in MCTS) | Soft CE | `w_sf_eval` |
| `sf_eval` (second meaning: **short-term value**, simple RL loop only) | 3 logits | `short_value_t` (soft) | Exponentially weighted average of the game's own search root values from the row's ply on, one horizon, the final outcome past the last ply (`utils/short_value.py`). See the note below | Soft CE, rows with `has_short_value`, times `value_row_weight` where present | `w_sf_eval`, set by the loop's `w_short_value` |
| `categorical` | 32 logits | `categorical_t` (HL-Gauss) | Game outcome as 32-bin Gaussian distribution (distributional value) | CE | `w_categorical` |
| `volatility` | N scalars | `volatility_t` | Net-derived position volatility signal | Huber (δ=0.1) | `w_volatility` |
| `sf_volatility` | N scalars | `sf_volatility_t` | SF-derived position volatility signal | Huber (δ=0.1) | `w_sf_volatility` |
| `moves_left` | 1 scalar | `moves_left` | Plies remaining in the game | smooth L1 | `w_moves_left` |
| `policy_own` (`sf_own`) | policy logits | `sf_p0_policy_t` (soft) | SF's move distribution at the sample's OWN position (P0, the one-ply-shifted `sf_p0_*` fields, eligible selfplay rows only) | CE, legal-masked, rows with `has_sf_p0` | `w_sf_own` (default 0) |
| `policy_own` (`sf_own_regret`) | policy logits | `sf_p0_regret_t` | Per-move normalized SF cp-regret at P0 | expected regret Σ p·r, scaled by `sf_regret_gate_scale`, rows with `has_sf_p0_regret` | `w_sf_own_regret` (default 0; see the warning at the term in `losses.py`) |
| `policy_own` (`sf_policy_floor`) | policy logits | `sf_p0_regret_t` + the stored target's argmax | One-sided probability floor on the SF-approved moves (`sf_policy_floor_deficit`) | floor deficit, rows with `has_sf_p0_regret` | `w_sf_policy_floor` (default 0) |
| `policy_own` (`sf_shape`) | policy logits | `sf_p0_regret_t` | SF's conditional distribution over the moves it surfaced (`sf_shape_conditional_kl`) | conditional KL, rows with `has_sf_p0_regret` | `w_sf_shape` (default 0) |

The table lists every term of the objective (`EXACT_OBJECTIVE_NAMES` in
`train/losses.py`: 14 terms). Each term enters `total` only when its weight is
non-zero (`if w == 0.0: continue`), so a zero-weighted head receives no gradient
at all, not a `0 * loss` one. Every term is a masked mean over its own rows
(`masked_mean`, denominator clamped to 1; exact-epoch replay,
`report_exact_masked_sums`, renormalizes each term corpus-wide instead). Under simple-RL
`value_rows_per_game > 0` or `value_game_weighting` other than `position` the
`wdl` term's per-row loss is multiplied by the batch's `value_row_weight` before
that mean (the denominator stays the network-turn row count). Under simple-RL
`policy_surprise_mix > 0` the MAIN `policy` term's per-row loss is likewise
multiplied by the batch's `policy_row_weight` (the denominator stays the policy-row
count); no other term reads it.

**Simple-RL (scratch loop) status.** By default the loop trains `policy_own` and
`wdl` only. `policy_soft`, `policy_future` and `moves_left` are trained only with
`--w-soft` / `--w-future` / `--w-moves-left` (default 0), and there `policy_soft_t`
is derived in the learn step from the stored main target at `--soft-policy-temp`
rather than read from the shard; every SF term is always 0. See
[simple RL loop](simple_rl_loop.md#auxiliary-targets-and-policy-surprise-weighting).

⚑ **`policy_target_temp` — the MAIN policy target's optional loss-time reshape,
and it touches TWO heads.** Default `1.0` is an exact identity (the function
returns the same tensor object), and the production yaml does not set the key.
When it is set, `compute_loss` replaces `pol_target` with
`retemper_main_policy_target(pol_target, temp=...)` = `p ** (1/T)` renormalised —
so `policy_own` trains on the reshaped target, **and so does the
`soft_policy_min_tv` TV gate, which is computed from the reshaped target and
therefore decides which rows `policy_soft` trains on at all** (measured
kept_frac 1.000 → 0.000 across T 1.0 → 1.3 on a fixture straddling the
threshold). Support is unchanged: zeros stay zero. Eval is separately pinned to
`1.0` in `Trainer._eval_loss_kwargs`, so the holdout ruler does not move with the
arm — which also means over-flattening is invisible on the holdout and is caught
only by the range guard. Details and the full rationale live in
`retemper_main_policy_target`'s docstring in `train/losses.py`; the experiment is
pre-registered in `docs/experiment_ledger.md` (PR #373) and NO arm has run.

Implementation details:

- Each of the 4 policy heads is a separate `AttentionPolicyHead` (Q/K/underpromo
  projections) that shares the trunk — and, with `policy_embedding_mode` on
  (`linear` in the SL base and the RL lineage built on it), one shared `policy_embedding`
  projection in front of all four. Uses `Q@K^T` with `1/√d` scaling plus a
  learnable `log_temp` scalar per head (added Apr 2026 — the `1/√d` scale alone
  squashed output sharpness below what MCTS targets required). `log_temp` is a
  1-D parameter, so the Aurora/Muon split puts it in the AdamW no-decay group at
  the base `lr` (not the matrix multiplier).
- `wdl` is the ONLY value head used in MCTS search. `sf_eval` and `categorical`
  are auxiliary supervision signals that share the trunk but don't feed the
  search.
- **`sf_eval` has two meanings; the batch says which.** The head
  (`ChessNet.value_sf_eval`, its own token projection and MLP on the trunk output)
  was built for the Stockfish WDL label. The simple RL loop has no Stockfish labels
  and always passed `w_sf_eval` 0, so there the head never had a gradient. With the
  loop's `w_short_value > 0` the same head is trained on the short-term value target
  instead: when a batch carries `short_value_t` (with `has_short_value`),
  `compute_loss` takes that as the `sf_eval` term's target and masks by
  `is_network_turn * has_short_value`; without it the term is the Stockfish one,
  unchanged. A batch carrying both `short_value_t` and `sf_wdl` is refused (one head
  cannot train two targets), and so is `report_exact_masked_sums`. The reported
  loss keeps its name (`sf_eval_ce` / `sf_eval_loss`). A checkpoint whose
  `value_sf_eval` was trained this way is not a Stockfish-eval head: do not read
  its output as one. Details: [simple RL loop](simple_rl_loop.md), "Short-term
  value target".
- Rows are recorded per net turn with `has_policy` ⇔ full-sim ply. Only the
  MAIN policy CE masks by `has_policy`; the aux policy heads mask by their own
  presence flags, so value-only rows must have those targets cleared at
  finalize (they are — see `_build_replay_samples`).

## Reported value-loss names (read before quoting one)

Three names, two quantities. `losses.py` returns:

| key | metric column | what it is |
|---|---|---|
| `wdl_ce` | `wdl_loss`, `test_wdl_loss`, `wdl_loss_{selfplay,curriculum,open,mid,end}` | **the trained loss** — soft CE against the three-way blend, the term `w_wdl` multiplies in `total` |
| `blended_wdl_ce` | `blended_wdl_loss` | the same tensor under its explicit name, kept for existing readers |
| `wdl_onehot_ce` | `wdl_onehot_loss`, `test_wdl_onehot_loss` | **diagnostic only** — hard one-hot CE against the recorded game result. No gradient reaches the update through it |

Until 2026-07-26 the `wdl_loss` family reported the one-hot diagnostic, so the
holdout's value column tracked a number no gradient came from (they differ:
0.7599 vs 0.7859 at iter 42). The columns therefore have a **one-time step at
that deploy** — a change of quantity, not of the net. Anything computing a
gradient share, a head weight, or a value verdict must use the trained loss;
`wdl_onehot_loss` belongs only in "how does the head score against raw results"
readings, and never in a denominator of gradient contribution
(docs/rl_loop_audit.md I3/I7).

## The WDL blend and its evidence limits

**Treat the SF share as an experimental choice, not an established optimum.**
The main `value_wdl` head trains on one soft-CE against a three-way blend built
in `losses.py`:
`game_frac`·outcome + `sf_wdl_frac`·SF cp-logistic label +
`search_wdl_frac`·own search-root WDL (no separate `w_sf_wdl` knob exists —
the blend replaced the old dual loss). An old run reported a winrate fall
0.64 → 0.40 after removing SF value supervision (2026-04-17, reverted in
52ab9c0), but the [ledger](experiment_ledger.md) records the operator's 2026-08-23
instruction that this ancient, uncontrolled result must not be cited as a
mechanism without a fresh preregistered re-ablation. It neither establishes
that SF supervision is necessary for the current model nor explains a new
regression. Compare a declared target change with a matched control under
the actual optimizer, data and dose, then require fresh playing evidence
before claiming strength.

**Game outcome under tablebases.** The outcome in the blend (and the
`categorical` target) is the game result after Syzygy adjudication and
rescoring. Under the default `syzygy_outcome_mode: rule50_v1` a cursed win or
blessed loss is a DRAW, and a tablebase win counts only at a reset halfmove
clock; before 2026-12-01 production labels used `theoretical_wdl`, which
counted cursed wins as wins. `ShardMeta.syzygy_outcome_mode` records which
(see [development](development.md#tablebases)).

The cp-logistic SF label is deliberately soft. The historical calibration
check (2026-07-01) describes that run's selfplay distribution, not every
future model or teacher effort. Sharpness or agreement with deep SF alone
cannot establish conversion ability. `value_sf_eval` is an auxiliary head,
not a substitute for the `wdl` head used in search.

**How the search component is CONSTRUCTED (`search_wdl_draw_mode`, default
`net_raw` = the production construction).** The blend's third component is a
`(W, D, L)` triple built per ply in `mcts/_mcts_tree.c`'s `batch_process_ply`
(the only implementation; the Python fallback twin was removed 2026-12-16), from the
survivor child's searched `best_q`. Its W−L axis is genuinely search-updated;
its D axis, in the default mode, is not:

- **`net_raw`** — `D = wdl_net[1]`, the net's RAW root draw output, never
  touched by search, and the same number then CLAMPS the searched q to
  `±(1 − D)`. So `search_wdl_frac` of the trained target's draw mass is the net
  grading itself, and the target's win probability is capped on decisive rows
  (measured 2026-08-12: the clamp binds on 12.27 % of the lowest-`d_raw`
  quartile, 3.97 % overall). This is the historical construction and stays the
  default.
- **`parametric_q`** — the WHOLE triple from the searched q, with no net-WDL
  input at all: `D(q) = coth(w) − sqrt(csch(w)² + q²)` where
  `w = sf_wdl_cp_slope × sf_wdl_cp_draw_width`. That is the cp-logistic
  family's own implied draw curve — the SAME family and the SAME two knobs the
  SF component uses — so the two halves of the blend cannot drift apart, and
  the curve parameters must never be hard-coded at either site.
  `D(0) = tanh(w/2)` matches the SF label's draw mass at cp = 0 (0.34521 at
  production 0.006/120), `D(±1) = 0` exactly, and `0.5·(1 − D ± q) ≥ 0` holds
  everywhere on `q ∈ [−1, 1]`, so the triple is a simplex point by construction
  and no confidence cap exists. The only implementation is the C recorder
  (`_mcts_tree.c`, `py_batch_process_ply`); the Python twin
  `stockfish/wdl.py::parametric_draw_from_q` was removed 2026-12-16 (restore
  commit 1eb529ca), and `tests/test_search_wdl_draw_mode.py` checks the C
  output against the production `cp_to_wdl_array` curve directly.
  Derivation (exact, not a fit): with `x = exp(slope·cp)` and `W = exp(w)`,
  `cp_to_wdl` gives `q = W(x² − 1)/[W x² + (1 + W²)x + W]` and
  `D = (W² − 1)x/[W x² + (1 + W²)x + W]`; dividing by `x` and eliminating
  `x + 1/x` through `(x + 1/x)² − (x − 1/x)² = 4` leaves
  `D² − 2 coth(w) D + (1 − q²) = 0`, whose root below 1 is the curve above.
  ⚑ "By construction" is a claim about the ALGEBRA. The triple is STORED in
  float32, and rounding `D` up across that cast can leave `1 − D < |q|` and
  drive `W` negative — measured at `w = 10`, margin 0 at `w ≈ 5`, production
  `w = 0.72`. The C recorder therefore clamps `W` to `[0, 1 − D]` **in
  float32**.

**A proven draw stores (0, 1, 0) in either mode (#1777).** When the search's
returned value is a proven draw -- the root is solved as a draw, the returned
move's child is solved as a draw (a repetition, a genuine threefold, a
tablebase draw, a stalemate) with its exact 0, or the pruned-draw fallback
played an on-board draw -- the compiled search reports it
(`run_gumbel_root_many_c(value_exact_draw_out=...)`) and the recorder stores
draw mass 1. Before, such a row stored the net's draw guess with the rest split
W = L around q = 0 (e.g. `(0.50, 0.0004, 0.50)`). The stored (0, 1, 0) is the
proof's only carrier in a row: the simple-RL learner's survivor-Q value source
keeps it instead of rebuilding a split from q = 0 and the net's draw
(`learn.proven_draw_rows`). Rows written before the fix keep their encoding and
are NOT repaired: W == L is not a proof (the shard stores `search_wdl` as
float16, which rounds near-zero search values to equal channels, and an
averaged zero is not a solved draw). `root_survivor_q == 0` exactly (float32)
estimates them, with averaged zeros as its known false positives. A draw-valued
DTZ leaf (positive clock, |dtz| + clock >= 101) is never marked solved, so it
is not flagged either.

⚑ **What `parametric_q` gives up.** `cp_to_wdl`'s own draw mass is that same
function of its own q, so under this mode BOTH the SF component and the search
component carry `D = D(q_component)` on one shared curve: the trained target's
draw axis then holds no information independent of the two W−L signals. Removing
the self-reference and removing the net's position-specific draw knowledge
(fortresses, opposite-coloured bishops) are the same act. That is the trade the
arm is testing, not a side effect.

Restart-keyed and resume-fingerprinted (it decides what a stored row MEANS).
⚑ Those protect one worker's own session; they do NOT protect against a worker
on OLDER CODE, which drops the key and keeps writing `net_raw` rows into the
same replay window with nothing distinguishing them. `PROTOCOL_VERSION` is not
the fix — `_check_worker_compat` is an exact-equality gate, so bumping it 426s
the fleet in both directions of a rolling deploy (see `version.py`). The gate is
`min_worker_version`, which requires bumping `PACKAGE_VERSION` in the same
deploy. Pinned by `tests/test_search_wdl_draw_mode.py`, including bit-identity
of the `net_raw` path and C/Python agreement in both modes.

**Terminal-proximal outcome share (`wdl_terminal_outcome_plies`, default 0 =
OFF).** The global `game_frac` stays 0 and deep-game outcome labels stay out of
the target — they previously carried a value collapse. But the outcome's noise
as a value label RAMPS with distance to the terminal: measured offline over
149k rows (2026-08-07) sd ≈ 0.10 at d = 1–2 plies, 0.22 at 5–6, crossing the
search component's own noise at d ≈ 6–7, 0.77 deep. Within a few plies of the
end the outcome is the cleanest of the three estimators — crisper even than the
deliberately-soft cp-logistic SF label. So for rows with d ≤ N the blend hands
part of the **search** share to the one-hot outcome, on a linear taper:

```
d      = round(moves_left × max_plies)          # moves_left is plies-remaining / ply cap
taper  = clamp((plies − d) / (plies − full_plies), 0, 1)
w_out  = realized_search_frac × taper  ( + realized_sf_frac × wdl_terminal_outcome_sf_frac × taper )
```

with `wdl_terminal_outcome_plies` (the distance at which the taper reaches
zero; planned production 7) and `wdl_terminal_outcome_full_plies` (the distance
at or below which the whole share moves; default 2). At 7/2: d ≤ 2 gives the
outcome the entire search share, d = 6 gives it 20 % of it, d ≥ 7 is unchanged.
Both fracs are the **realized** ones at that step — `sf_wdl_frac` is
PID-recomputed every iteration, so nothing here may hard-code 0.69/0.31. Rows
with `has_moves_left = 0` keep the unchanged blend (the field defaults to 0.0,
which would otherwise decode as d = 0, the maximum transfer); rows with no
search label already fall back to the outcome, so the transfer is a no-op for
them by construction. Off (`plies: 0`) the blend is **bit-identical** to the
pre-feature one.

`wdl_terminal_outcome_sf_frac` (default **0.0** — the SF share is then never
touched at any d) is the fraction of the SF share the outcome may additionally
take on the same taper. It exists for the offline screen's aggressive arm;
raising this knob transfers supervision from SF to outcomes and needs a
separate controlled target experiment (see above). For a worked example with
`wdl_terminal_outcome_sf_frac=0.5` and SF 0.69 / search 0.31:
d ≤ 2 → SF 0.345 / search 0.0 /
outcome 0.655; d = 6 → SF 0.621 / search 0.248 / outcome 0.131.

Proof of effect is the `wdl_terminal_outcome_frac` column in progress.csv (the
mean weight moved onto the outcome across all batch rows, exactly 0.0 while the
knob is off), read with its `wdl_terminal_outcome_rows` count — not the echoed
config value. Pinned by `tests/test_wdl_terminal_outcome.py`.

**`sf_wdl_conf_power` and `sf_wdl_draw_scale` are NOT blend knobs.** Despite the
`sf_wdl` prefix, both feed exactly one mask (`_compute_sf_wdl_mask` in
`losses.py`) whose only consumer is the auxiliary `sf_eval` head. The blend's SF
component is weighted by `sf_available * keep`, and `keep` carries only the
`sf_search_dampen_sf_low/high` terms (both 0.0 in production). Change either
knob and `wdl_ce` is bit-identical; only `sf_eval_ce` moves (~0.006 % of total
loss). There is **no** knob that damps the SF component of the value target by
SF's own draw confidence — adding one is a training-affecting change and needs a
ledger entry. Pinned by `tests/test_sf_wdl_conf_knobs_are_aux_only.py`.
