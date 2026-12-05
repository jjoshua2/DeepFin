# 2026-12-05: RL — pooled fast-volume generation (G1p): one net from the SL base on G1's pool + G1c's pool, each row once (registered, not launched)

Bank: `~/chess-artifacts/operations/rl-fv-g1p-20261205/` (`G1P/` below). Read only: fast-volume G1's bank
`~/chess-artifacts/operations/rl-fast-volume/` (`FV/`) and G1c's bank `~/chess-artifacts/operations/rl-fv-g1c-20261204/`
(`G1C/`, sealed). Nothing here touches the live training deployment or its yaml. **G2 stays held** pending the owner's
A/B/C decision (PR #1723, untouched).

Code this run needs, both on main before launch:
- PR #1802: the bit-packed in-RAM training window (`--pack-window-rows`);
- PR #1804: the multi-source union collect (`simple_rl_loop.py union --accept-collect-rules ...`).

**Correction to the G1c record (2026-12-04), stated, not rewritten there:** its "pooled follow-up" section says
"`6fe291886` makes the trainer refuse mixed-rule pools". That is wrong. `6fe291886` refuses mixed draw rules in the
Ordo and arena result pools (`claimable_outcome.require_single_draw_rule`, `ordo_pooled_fit --allow-mixed-draw-rules`);
it does not touch simple_rl's trainer. What blocks a pooled simple_rl phase is the arm structure: one generation
references exactly one source collect (`reference.py`), `settings_diff` refuses a source whose collect settings differ
from the arm's, and the trainer holds the whole window in host RAM (below). PR #1804 and PR #1802 remove those
blocks.

## Question and hypothesis

**Owner request (2026-12-04, G1c):** "if its identical we have double the data and if its better than we won so it's
win/win either way". G1c's action rule pools G1 + G1c unless p256 shows G1c worse.

**Hypothesis (one variable: distinct rows, used once).** At the fast-volume recipe the net is data-limited: one
shuffled pass over ≈ 4.8M distinct fast-volume rows (G1's ≈ 2.4M + G1c's ≈ 2.4M train rows) from the SL base makes a
stronger net at 256 sims than one pass over either pool alone.

What each banked result predicts:
- **Fit probe (2026-12-01, read 12-02: "(A) data-limited"):** the SL base keeps lowering held-out loss on fresh 64-sim
  targets well past one epoch on a fixed set → more distinct rows should help. Predicts G1p > both parents.
- **More data used once (RL run 1, kC vs parent +5.08 [+0.48, +9.67]; data volume 3.47× rows once improved):** rows
  used once scale. Predicts G1p > both parents at 64 sims; says nothing at 256.
- **Wide window W (2026-11-29, W vs G3 +0.52 [−4.84, +5.89], not resolved):** one off-policy pass over four banked pools
  matched, did not beat, the four-generation chain. Predicts a small or no gain from pooling off-policy rows.
- **G1's gain shrinks with depth (+19.2 at 64 sims, +1.5 [−5.6, +8.6] at 256):** whatever fast-volume training learns
  is mostly a 64-sim gain. Predicts G1p's 256-sim gain over its parents is small even if its 64-sim gain is real.
- **G1c pilot mechanism readings (12-05):** the in-tree rule takes effect in search (R1 0.0019 [0.0004, 0.0037] vs G1
  0.906) but the data's repetition footprint moves little (R2 0.462 vs 0.350; threefold-ended 10.7 % vs 12.4 %). Predicts
  G1 ≈ G1c, which is the case in which pooling is the registered action.

## The pooled data

| Pool | Collected at | Rule set (search + game end) | Train mirror rule in its own run | Rows | Train rows (holdout 0.05) |
|---|---|---|---|---:|---:|
| G1 (`FV/run/rt_G1`, the no-rescale retarget of `pool_G1`) | `d08b03adb` | any_twofold + claimable | all (legacy) | 2,515,881 | 2,390,870 |
| G1c (`G1C/run/rt_G1c`, its retarget) | `67626f7c5` | in_tree_twofold + threefold | no_castling_rights | ≈ 2.5M (filled at launch) | ≈ 2.4M |
| **union** (`G1P/run/union`) | | both, named exactly | **no_castling_rights for every row** | ≈ 5.0M | ≈ 4.8M |

- Built by PR #1804's `union`: both retargets' shards copied byte for byte and renumbered (G1c first, the primary,
  then G1), games and starts concatenated, nothing rebuilt. The union refuses unless both sources were played by the SL
  base (`a39f900c…`, both manifests' `checkpoint` and both `gen_0000` models), use the same TRAIN openings, are
  uncapped, and differ only in seed, games, repetition_draw, draw_rule, q_spread_floor and execution-only fields
  (every difference is recorded per source). `--accept-collect-rules
  in_tree_twofold+threefold,any_twofold+claimable` names exactly the two rule sets; any other set is refused.
- **Game ids are not remapped.** A game id is the content hash of the game (opening, moves, result, length). An id
  shared by both pools is the identical game: the held-out split, the probe and `value_row_choice` treat it
  identically, so each pool's held-out games are exactly those it held out in its own run and an identical game can
  never be trained from one pool and held out from the other. Measured on G1 vs the G1c pilot: 3 shared ids among
  316,003 + 7,983 (the wide-window precedent: 13 repeated ids in 91,750 games, kept and counted). The union records
  the count. (Spec deviation, stated: the coordinator's brief asked for remapped unique ids; remapping would break the
  same-games held-out property it also asked for, and would let a shared game leak across the split.)
- **Each row is presented exactly once**: one exact-once phase, `--presentations 1`. The mirror is an augmentation of
  that presentation (a coin per presented row, restricted by the rule), not a second view, so no row has more than one
  view.
- **Mirror rule: `no_castling_rights` for both pools' rows** (owner, 2026-12-01). Verified in code: the rule is a
  trainer-side batch tag (`learn.with_mirror_rule` → `augment.maybe_mirror_batch_arrays`), applied per served batch to
  whatever rows the batch holds; nothing about it is stored in a shard. G1's rows were mirrored under `all` in G1's own
  run; here they are not mirrored when they carry castling rights. The train check requires the realised rule and a
  castling-rights row count > 0 from BOTH sources.

## Training (G1's recipe, twice the rows)

- From the SL base, G1's flags (`FV`'s `TRAIN` + G1's arm flags): Aurora, hparams from the init checkpoint, fresh
  optimizer state, batch 512, holdout 0.05, outcome-only value (`--value-outcome-weight 1 --value-search-weight 0`),
  `--no-target-q-rescale`, L3 `cosine-phase` 9e-06 → 3e-06, plus `--mirror-rule no_castling_rights` and
  `--pack-window-rows`.
- **Steps.** The plan doubles: ≈ 9,340 updates (G1 4,670) at the same batch, so the per-row coefficient (1 / 512) and
  rows per step are unchanged. `cosine-phase` sets the cosine period to the phase's planned updates, so the schedule has
  G1's shape (9e-06 → 3e-06) stretched over twice the steps: each LR value is applied to twice the rows. The SL base's
  LR ended at the RL rates (2026-11-27), so no step is above a rate the base has already trained at. Snapshots at the
  half and the end, as G1.
- Recalibration vs the SL base, bounds and the bake are G1's steps unchanged.

## RAM (measured)

The trainer loads the whole window into host RAM (`learn.load_window` → `collect.gather_rows`; it does not stream).
Measured on G1's own retarget shards (`window_bench.py`, `G1P/prelaunch/bench_*.json`):

| Window | Bytes per train row | Peak RSS |
|---|---:|---:|
| unpacked, 152k / 305k rows | 27,992 | 5.76 / 9.94 GiB (slope 27.5 KB/row → ≈ 64 GiB at G1's 2.39M) |
| **packed, all of G1 (2,390,870 train + 125,011 held out)** | **6,807** | **20.7 GiB** |

G1p ≈ 4.8M train + 0.25M held-out rows: packed ≈ 4.8M × 6.8 KB + 0.25M × 28 KB ≈ 39.6 GB + the process ≈ **42 GiB**
(unpacked it would be ≈ 140 GB; the host has 98 GiB). **G1P's RAM floor before smoke and train: 56 GiB available**
(42 GiB + 14 GiB margin for the load temporaries, ≈ 1–1.5 GB per shard, and the process; G1's own floor of 86 GiB
covered an unpacked window measured at 27.5 KB/row, ≈ 64 GiB). A packed 317k-game run would
need ≈ 21 GiB + margin: floor 35 GiB (the template's 86 GiB stays in the sealed G1c bank, unchanged).

## Reads

**Deciding yardstick (one):** G1p vs **the better parent** at 256 sims, 8,000 games (2,000 opening units), both seats
`--draw-rule threefold`, `repetition_draw=in_tree_twofold`, matched sims, training shape, no noise, max plies 600, the
production Syzygy pair, G1c's openings design (`G1C/openings/chunk_c00..c09.txt`, stride-2 interleaved EVAL rows),
seed 2026120551. **The better parent** is G1c if G1c's p256 point estimate vs G1 is ≥ 0, else G1 (pre-committed;
pooling runs only when p256's UB95 ≥ 0, so the better parent is the one the data favour). Exact command:
`G1P/launch_g1p_reads.sh` (leg `q256:256:10:G1P:BEST`), estimator `readout_g1p.py` (G1c's `readout_g1c.py`, same
pinned `contrast_v` / `contrast_v2`).

**Claim rule (the coordinator's, as G1c):** LB95 > 0 → "the pooled net is BETTER at 256 sims"; else UB95 < +3 →
"EQUIVALENT at 256 sims"; else NOT RESOLVED. A max-plies draw share above 0.25 % holds the verdict.

**Minimum detectable effect.** Expected half-width ≈ 5.0 Elo (SE 2.55). P(LB95 > 0) = 0.50 at a true +5, 0.88 at +8,
0.975 at +10, and > 0.999 at the owner's bar of ≈ +15; the effect detected with 80 % power is ≈ +7.1 Elo. P(UB95 < +3)
at a true 0 is ≈ 0.22.

**Secondary legs (reported, no rule):** G1p vs the other parent at 256 (4,000 games); G1p vs SL at 256 (4,000) and at 64
(8,000). Order: the deciding leg first, then these; the 64-sim leg is cut to 4,000 if the 20 GPU-h cap would be
passed.

**Mechanism readings (accompany the verdict; no rule):** the lineage-mechanism instruments
(`~/chess-artifacts/operations/rl-lineage-mechanism-20261201/scripts/`), each on G1p vs G1 and vs G1c:
raw-policy deep-SF regret (readings 1 / 3, `roots_children.py` + `analyze.py`), stored-input 1-ply value regret on the
frozen audit set (reading 2c's `run_r2c_g1.sh` with the net swapped), policy KL child vs parent (reading 5,
`r5_roots.py` + `r5_analyze.py`), and sibling ordering (reading 4b, `reading4b.py`). CPU, after the deciding leg.

## Trigger and branches (pre-committed)

- **G1p runs when** G1c's p256 shows UB95 ≥ 0 (G1c not worse), per G1c's action rule.
- **If G1c is better (LB95 > 0):** pooling would add rows of the convention the read just found weaker. Pre-committed:
  do **not** pool G1; **extend G1c** instead: a second 317k-game collect with G1c's exact flags at a new seed, then the
  union of G1c + G1c-ext (one rule set, so `--accept-collect-rules in_tree_twofold+threefold`), trained exactly as
  above. This bank's launcher takes the second source as a parameter; the extension's collect is its own short
  registration (≈ 13.6 h collect). **Owner decision flagged** (it costs a collect).
- **If G1c is equivalent or not resolved:** G1p as registered.
- **If G1c is worse (UB95 < 0):** no G1p (G1c's rule: stop and unpick the bundle).

## Confounds

1. **Two draw conventions in one label set.** G1's rows: search any_twofold, games end at a claimable threefold;
   G1c's: in-tree twofold, genuine threefold. From G1c's pilot vs G1: repetition-solved twofold children 0.0019 vs
   0.906 of rows with one (the policy target's repeat-move values differ on ≈ 3 % of rows, G1's R4); losing-side target
   mass on an available repeat 0.462 vs 0.350; threefold-ended games 10.7 % vs 12.4 %; losing-side rows labelled draw
   from a repetition-ended game 4.3 % vs 5.1 %. The pooled net sees both on the ≈ 3 % of rows with a repeating child.
2. **Two mirror histories.** G1's rows were mirrored under `all` in G1's run; here `no_castling_rights` applies to all
   rows. G1p vs G1 therefore also changes G1's rows' augmentation.
3. **Steps double** (≈ 9,340 vs 4,670) with the same LR shape: G1p differs from each parent in total updates as well as
   rows. Not separable here (the rows ARE the steps at batch 512 and one view).
4. **The in-RAM representation changed** (`--pack-window-rows`, PR #1802). Proven bit-identical: every served batch
   tensor of a fixed-seed epoch, mirrored under both rules, plus the held-out rows, byte for byte against the unpacked
   loader, on a real collect in CI and on two real G1 and two real G1c-pilot shards by hand (reproduced by the
   reviewer on three other banked shards); every one of G1's 2,390,870 train rows passed the load-time binary-plane
   check; and whole two-generation `simple_rl_loop` runs with and without the flag give equal weights, summaries and
   presented rows and seal (CI, `tests/test_simple_rl_packed_rows_e2e.py`). The flag is memory-only: not in the run
   config or the snapshot resume key, so it can be switched on mid-phase.
5. **Code since G1c's pin `67626f7c5`.** The G1p pin is main's merge of PRs #1802 and #1804. The training path changed
   by **#1797** (proven-draw rows keep search WDL (0, 1, 0)): a **proven no-op at value-search-weight 0** — the changed
   branch runs only when `uses_survivor_value()` (search weight > 0 and source survivor_q); G1/G1c/G1p use
   outcome-only value with `stored_search_wdl`. Checked: `prepare_targets` output on 40,014 G1 retarget rows and
   21,389 G1c-pilot rows, under G1's own train settings, is byte-identical at `67626f7c5` and at `23987c167`
   (sha256 `db1017261d1f…` / `ce07c9c6fbab…` at both; `G1P/prelaunch/targets_*.json`). Every other change since
   `67626f7c5` is in UCI, search, TB probing, inference and tests, outside the training path (diff `--stat` in the bank).
6. Each parent's own seed; G1p's train seed is G1c's (2026120441), recorded.

## Budget and timeline

| Stage | Where | Estimate |
|---|---|---|
| union (copy ≈ 14 GB) + checks | CPU | ≈ 0.3 h |
| plan + smoke | CPU + GPU | ≈ 0.6 h |
| train (≈ 9,340 updates at G1's ≈ 0.77 s) | GPU | ≈ 2.0 h |
| panel, fits, bounds, bake | GPU + CPU | ≈ 0.5 h |
| **subtotal to `G1P_DONE`** | | **≈ 3.4 h** (≈ 3 GPU-h) |
| deciding leg (8,000 games at 256) | GPU | ≈ 6.7 h |
| secondary legs | GPU | ≈ 8–9 h; cap 20 GPU-h total |
| mechanism readings | CPU | ≈ 4 h, after the deciding leg |

## Recovery

Every step resumable (exit 0 skipped); the union is a new artifact built in a `.partial` dir and renamed (a kill leaves
nothing a rerun refuses); nothing writes into `FV/` or `G1C/`; `touch G1P/run/STAGE_STOP` stops at a stage boundary;
HOLD files stop until the owner decides. The live deployment is untouched.

## Launch preconditions

1. PRs #1802 and #1804 reviewed by a non-author and merged; the pin is main at that merge, extensions built by the
   production interpreter.
2. G1c's p256 verdict read and the trigger above fires.
3. G1c's retarget sealed (`G1C/run/rt_G1c`) and the union's dry run (`G1P/smoke/dry_chain.sh`) re-run on it.
4. This record reviewed by a non-author.
