# RL: one pass from the SL base over the four banked pools of the lineage (wide replay window) vs the four-generation chain (read 11-29: W vs G3 +0.52 [−4.84, +5.89], not resolved at 9,600 games, final)

Bank: `~/chess-artifacts/operations/rl-wide-window/` (new). Read only: the four banked collects of the lineage (below),
the no-rescale bank's `rt_check.py` and `rt_pool` (pool_C's retarget), the gen-3 bank's `rt_fidelity_a1.py`,
`rt_pool` (pool_G3's retarget), `pool_G3`, `G3_baked.pt` and G3's train manifest, the pre-cooldown bank's
`ref_banked_pc.py`, the value follow-up's `common23/`, phase B's `stage2_flags.sh` and arm_C metrics, `kC_baked.pt`,
`sl_base.pt`. Pin `d08b03adb`, the commit every phase A / B, value follow-up, no-rescale and gen-3 run used. Nothing is
collected.

## Verdict (read 2026-11-29)

**By the pre-committed rule: not resolved at 9,600 games.** W vs G3 at 64 sims, 9,600 games (looks 1 and 2, seeds
2026112951 and 2026112952, 2,070 opening keys, 0 max-plies draws): **E = +0.52 [−4.84, +5.89]**. Neither bound clears 0
and |E| < 2, so the rule's label is "not resolved at 9,600 games; quote the interval". It is final; the extension was
not called. Success is false, damage is false (`~/chess-artifacts/operations/rl-wide-window/run/contrast64_looks2.json` [`5b115b72`], `~/chess-artifacts/operations/rl-wide-window/run/verdict.json`
[`8ce5c501`]). W's W/D/L over both seats: 2,723 / 4,152 / 2,725.

**Plain reading (not a rule outcome).** One shuffled, off-policy pass from the SL base over the lineage's banked rows
lands where the four sequential generations landed: W vs the SL base reads +8.47, G3 vs the SL base read +8.69, kC vs
the SL base +8.52 (separate matches). The direct W vs G3 interval bounds the difference between the two complete
recipes at equal rows and updates (Confounds 1–5 change together) to about −5 to +6 Elo. It does not isolate what fresh
on-policy games contribute: an offsetting confound could hide a larger effect.

**Reported reads** (no rule; seed 2026112951; 2,400 per seat at 64 sims, 1,600 per seat at 16 / 1):

| Read | Games | E (Elo) [95 %] | W / D / L | File |
|---|---|---|---|---|
| W vs kC, 64 sims | 4,800 | −6.30 [−13.35, +0.76] | 1,303 / 2,107 / 1,390 | `~/chess-artifacts/operations/rl-wide-window/run/contrast_kC64.json` [`b0ec431f`] |
| W vs the SL base, 64 sims | 4,800 | **+8.47 [+1.22, +15.72]** | 1,453 / 2,011 / 1,336 | `~/chess-artifacts/operations/rl-wide-window/run/contrast_SL64.json` [`49958af1`] |
| W vs G3, 16 sims | 3,200 | +1.30 [−8.72, +11.32] | 1,117 / 978 / 1,105 | `~/chess-artifacts/operations/rl-wide-window/run/contrast16.json` [`4f4a7b58`] |
| W vs G3, 1 sim | 3,200 | **+29.42 [+17.36, +41.49]** | 1,572 / 327 / 1,301 | `~/chess-artifacts/operations/rl-wide-window/run/contrast1.json` [`0e88e915`] |

Every seat had 0 max-plies draws.
- W vs kC and W vs the SL base are separate matches from W vs G3; Elo is not transitive across them. W vs kC's interval
  touches 0 from below; nothing is claimed from it.
- The 1-sim read is the value-veto instrument, not a strength read. G3 lost to RO by −97.72 at 1 sim; W, which never
  trained on its own games and was recalibrated once against the SL base, does not show that collapse against G3. The
  cause of G3's 1-sim weakness stays unread; this is one more observation beside it.

**The recipe took effect** (every check passed):
- **Phases:** realised updates equal the plan in all four (4,284 / 4,410 / 4,130 / 4,199 = 17,023, exactly the expected
  plan; `~/chess-artifacts/operations/rl-wide-window/run/train_W1.check.json` [`0797d46f`], `~/chess-artifacts/operations/rl-wide-window/run/train_W2.check.json` [`9577fcd4`],
  `~/chess-artifacts/operations/rl-wide-window/run/train_W3.check.json` [`3476e16e`], `~/chess-artifacts/operations/rl-wide-window/run/train_W4.check.json` [`db6bf40e`]). Presented rows 2,192,986 /
  2,257,805 / 2,114,440 / 2,149,513, each once, equal to the expected trainable rows.
- **same_W1–4 all ok** (`~/chess-artifacts/operations/rl-wide-window/run/same_W1.json` [`c0fe00f2`], `~/chess-artifacts/operations/rl-wide-window/run/same_W2.json` [`cd7abe29`], `~/chess-artifacts/operations/rl-wide-window/run/same_W3.json`
  [`1c975bdd`], `~/chess-artifacts/operations/rl-wide-window/run/same_W4.json` [`dc9542f1`]): each phase read its own chunk, started from the previous phase's
  model (W1 from the SL base), G3's settings except seed / snapshots / multiplier, outcome-only, rescale off.
- **Optimizer:** `opt_W1`–`opt_W4` ok, each on its own init's saved lrs (`~/chess-artifacts/operations/rl-wide-window/run/opt_W1.json` [`ee1774da`],
  `~/chess-artifacts/operations/rl-wide-window/run/opt_W4.json` [`46eb94ce`]). Smoke peak reserved 15.07 / 16.96 / 16.96 GiB over its three updates; group 0 at
  6.0e-5 and groups 1–3 at 3e-6 after update 1 (`~/chess-artifacts/operations/rl-wide-window/run/lr_W.json` [`8360d2da`]).
- **Held-out trajectory** (each phase's own chunk hold-out, `metrics.json` `heldout_before` → `heldout_after`, policy
  CE): W1 0.9781 → 0.8876, W2 0.8921 → 0.8908, W3 0.8753 → 0.8751, W4 0.8851 → 0.8842. Almost all of the measurable
  held-out gain came in the first phase; the later three moved their own hold-out by at most 0.0013.
- **Recalibration** against the SL base (`~/chess-artifacts/operations/rl-wide-window/run/recal_bounds_W.json` [`7a804c79`]): final T 0.6111, b −0.4489,
  inside the box (b's lower edge is −0.4542), R2 ok against the half-way snapshot (T 0.5958, b −0.3776).
- **Bake** (`~/chess-artifacts/operations/rl-wide-window/run/W_baked.pt.json` [`5e98af90`], `~/chess-artifacts/operations/rl-wide-window/run/W_baked.pt.verify.json` [`012ae554`]): policy
  bit-identical; `W_baked.pt` sha256 `17743cbe7b15fec2a6e412f568eee9dfc9d31738c45d23800cef47ccb2a4e4e4`.

### Timeline (EST, 11-29)

| Time | Event |
|---|---|
| 10:17–10:35 | The author's CPU retargets of pilot and kC (`retarget_pilot` / `retarget_kC`, exit 0) |
| 11:02:27 | Launch, launcher `d1e78615…`; retarget steps skipped (exit 0); `rtcheck` / `rtfid` for pilot and kC |
| 11:16:45 | `reuse`; `union` (chunks built 11:16:45–11:27:42) |
| 11:27:42–11:35:27 | `ref_W1`, `plan_W1`, `smoke_W` |
| 11:35:27–13:35:34 | Four phases (train 28.8 / 28.6 / 27.0 / 28.1 min, each with ref, plan, opt, same) |
| 13:35:34–13:55:27 | fits, bounds, bake |
| 13:56:24–15:57:38 | Deciding seats, looks 1 and 2 |
| 15:57:39 | `read64_2`: final, no extension |
| 15:57:39–18:11:35 | Reported seats: kC, SL base, 16 sims, 1 sim |
| 18:11:37 | `WW_DONE`, launcher exit 0 |

Source: `~/chess-artifacts/operations/rl-wide-window/run/resume.log` [`b4229146`]. Launch-to-done wall time 7.2 h; 6.7 h from the smoke to the end (the estimate was 6.8 GPU-h).

**Output hashes.** `~/chess-artifacts/operations/rl-wide-window/SHA256SUMS.outputs` covers 233 files: every json, exit, log, started and txt file in `run/`, the
fits, the four phases' train manifest / metrics / `presented.npz` and reference manifests, `chunks/union.json`, the
arena game logs, results, PGNs and logs (smoke included), and `W_baked.pt`. It does not cover the retargets or the
chunks. Its sha256 is `f46d0d0d806a49c9e9881edd24cb7d2c74ecb5dd98937ac187eda7e789893486`.

## Why

The chain has stopped stacking. Generation 3 (G3) read −1.00 [−6.15, +4.15] against its parent RO at 64 sims, 9,600
games, not resolved; G3 vs kC read −1.66 [−8.74, +5.41] and G3 vs the SL base +8.69 [+1.27, +16.10] (4,800 games
each, seed 2026112931; [gen-3 record](2026-11-28-rl-gen3-from-ro.md#verdict-read-2026-11-29)). kC alone read +8.52
[+4.00, +13.05] against the base (12,800 games, seed 2026112612). The two reads against the base are separate matches,
and G3's ±7.4 interval cannot separate +8 from +15.

**The chain is four generations, not three.** SL base → gen1 (`gen1_baked.pt` `8dd6ac8c…`, the pilot's arm Zq, trained on
the pilot pool) → kC (trained on gen1's five banked collections) → RO (on kC's pool_C) → G3 (on RO's pool_G3). Each
generation trained once over its parent's games, recalibrated against its parent and baked.

**The search still corrects the prior every generation.** The Codex scoping of 11-29 (banked as
`~/chess-artifacts/operations/rl-wide-window/scoping-20261129/codex_g3_scoping.out` [`f0e3cfa0`]) measured KL(target‖prior)
falling only from .298 (SL → pilot) to .241 (RO → pool_G3), with about one target argmax in five still changed by search.
Its first-ranked next experiment is a banked replay-window test.

**Hypothesis (one variable named: the training window).** The per-generation window (one actor's ~2.7M rows, ~5.3k
updates at the floor rate, then a recalibration) limits the chain, not the target. Trained once from the SL base over
the union of all four pools, W plays at least as well as G3.

## What W is, exactly: the chain's own rows, shuffled

The four pools are exactly the rows the chain trained on, and the chain's hold-out rule (a hash of the game id) puts the
same games on the hold-out side in both. So W presents **the same 8.71M train rows** as the four generations together
(722,742 + 2,636,964 + 2,648,696 + 2,706,342 = 8,714,744 presented rows in gen1, kC, RO and G3, each train dir's
`summary.drawn_rows`) and runs **the same number of updates** (1,412 + 5,151 + 5,174 + 5,286 = 17,023 in the
chain; W's expected plan is 17,023 too, see the plan table; the pin's planner decides per phase). It starts where the chain started (the SL base).

So W does **not** test "more data per generation" against the chain's total dose: the totals are matched by
construction. Against G3 alone it is ~3.2× the window. What W changes relative to the chain is listed in Confounds; the
question it answers is the one the coordinator posed: **does one off-policy pass from the SL base over the lineage's
banked rows match or beat the four sequential generations?** A yes says the chain's sequencing (on-policy collection,
per-generation recalibration) buys nothing over replaying a wide window, and the next spend goes to volume / window; a
no says sequencing matters.

## Row admission

Every banked 64-sim self-play collect of this lineage, nothing else. Paths are under `~/chess-artifacts/operations/`.

| Source | Collect (read only) | Actor (sha256) | Collector pin | Games | Rows | Shards | Retarget used |
|---|---|---|---|---:|---:|---:|---|
| pilot | `rl-run1-pilot/collect` | SL base `a39f900c…` | `0c795fb7a` | 8,000 | 761,979 | 39 | `rl-wide-window/run/rt_pilot` (new, this record) |
| kC | `rl-run1-volume/pool_kC` (gen2, succ_pilot, succ_cont, b01_r2, fresh_indep) | gen1 `8dd6ac8c…` | `0c795fb7a` | 27,840 | 2,767,035 | 150 | `rl-wide-window/run/rt_kC` (new, this record) |
| C | `rl-deep-fast/stage2/phaseb/pool_C` | kC `c48a7b2c…` | `d08b03adb` | 27,955 | 2,785,627 | 141 | `rl-policy-norescale/run/rt_pool` (reused) |
| G3 | `rl-gen3-from-ro/run/pool_G3` | RO `40b5117d…` | `d08b03adb` | 27,955 | 2,846,291 | 144 | `rl-gen3-from-ro/run/rt_pool` (reused) |
| **union** | | | | **91,750** | **9,160,932** | **474** | 4 chunks (below) |

Raw manifests (sha256, pinned in the launcher): pilot `61fc049f…`, kC `e3a2292e…`, C `f5ba4cb3…`, G3 `d4b72b87…`.
Reused retargets: C `a8271124…` (its own bank's `rt_check.json` / `rt_fidelity.json` ok), G3 `9b14ac0d…` (its own bank's
`rt_check.json` / Amendment-1 `rt_fidelity.json` ok).

**Not admitted:** the 12-ply UHO collection (3,072 games, a different opening book, never trained by the chain), every
arena game log, every collect at other sims or root allocations (deep/fast `run_D`, `run_Dtopup`), and the RL run 1
reference collects (references, not rows).

**Compatibility.** Checked on the real manifests (`pool_ww.py` enforces it at launch):
- Every source played the same recipe: 64 sims, topk 16, full-prob 1, c_scale 0.1, c_visit 50, max 450 plies, the
  pilot TRAIN openings (same sha256), the production Syzygy pair, evaluator cap 4096, a clean collector pin.
- The settings differ only in seed and game count, plus two keys the older collector pin (`0c795fb7a`) did not record:
  `eval_chunk_rows` (None vs 512) and `root_full_width` (None vs false). Neither existed as a choice then (the
  pre-pin cuda-graph cap was already 512 rows; full-width root search was added later). `pool_ww.py` accepts exactly
  these two as None-vs-the-new-default, lists them per source, and refuses any other difference.
- The 0c795-era collects carry every root statistic the retarget needs. The pin's `gumbel_cfg_for` rebuilds their search
  config without error (checked on all three manifest generations).

**Shared trajectories.** Game ids are a hash of the game (opening, moves, result, plies), so a repeated id is a repeated
trajectory. Across the 91,750 games there are **13 repeated ids** (14 extra copies, 416 rows, 0.0045 % of the union):
8 shared by C and G3, 2 by pilot and C, 1 by kC and G3, 1 by kC and C, and 1 by kC, C and G3. Every pair agrees on
opening, result, plies and rows; all are short draws or quick mates.
- **Deviation from the brief, stated: kept and counted, not removed.** The copies were played by different actors, so
  their stored search targets differ; they are not the same observation twice. The hold-out is a function of the game
  id, so all copies of a game fall on the same side of the train / hold-out split (no leak). Removing them would need
  a shard rewriter that no bank has used. Phase B's `pool_df.py` set the precedent (an identical game in two sources is
  kept and counted). If the reviewer wants them out, the cost is a small row-masking pass in `pool_ww.py`.

## Design: one arm (W), no control arm

**Start.** `sl_base.pt` (`a39f900c…`). Its saved optimizer groups 0 / 2 lr are 6e-05 / 2.9999999999999997e-06, so the
trainer's matrix multiplier from the checkpoint is 20, group 0 realises 6e-5 and groups 1–3 3e-6, as every generation
did. Its Aurora hyperparameters (betas, decay, polar steps) equal RO's saved ones field for field (checked with the
gen-3 bank's stdlib checkpoint reader).

**Targets.** Every row's stored policy target is the no-rescale rebuild:
- pilot and kC are retargeted here, with the pin's `simple_rl_loop.py retarget --no-target-q-rescale` (the author ran
  these two CPU steps before launch with the launcher's exact command, in its step-file format; the launcher's gates
  re-run on them);
- C and G3 reuse the retargets their own banks made and gated.

Value is outcome-only (`--value-outcome-weight 1 --value-search-weight 0`). The trainer gets `--no-target-q-rescale`.

**Trainer recipe = G3's.** Phase B's `TRAIN` flags (lr 3e-6 flat, floor 3e-6, batch 512, Aurora, hparams from the init
checkpoint, fresh optimizer state, holdout 0.05, mirror 0.5, presentations 1) plus the arm flags above.

**The forced deviation: a chunked pass.** The pin's trainer loads a phase's train rows into preallocated host arrays
(`collect.gather_rows`): about 28 KB per row for the keys it reads (x alone is 175×8×8 float16). One phase over 9.16M
rows would need about 250 GB; this host has 98 GB (phase B's floor was 86 GiB available for 2.79M rows). So W is **four
consecutive one-generation phases W1–W4**, one per chunk:
- `pool_ww.py` deals the union's 474 shards into four chunks with `numpy.random.default_rng(2026112941)`: each source's
  shards are permuted and dealt round-robin, the deal index running on across sources. No game spans two shards
  (checked on all four pools), so every game, and every row, is in exactly one chunk. Each chunk holds about a quarter
  of every source.
- W1 trains from the SL base on chunk 1; W_k trains from W_(k−1)'s `train/model.pt` on chunk k. Each phase is G3's
  recipe unchanged: fresh optimizer state and hparams / saved lrs from its own init checkpoint. Within a phase the
  trainer shuffles uniformly (`seed_for(seed, "train", 1)`); each row is presented once.
- There is **no recalibration or bake between phases** (one pass, one bake at the end).
- The rows are off-policy for every phase (the owner's 2026-11-27 waiver). Each phase's collect is sealed as a
  reference to its chunk by the pre-cooldown bank's `ref_banked_pc.py` (the pin's own `reference_collect`, pinned).
  The chunk's `gen_0000` is the SL base, so the reference records the SL base as actor; the true per-source actors are
  in each chunk manifest's `pool.sources` block.
- Chunk sizes (rows / trainable rows / planned updates) are in the plan table below. The launcher refuses a chunk above
  2,600,000 rows (P7).

Plan (`pool_ww.py --plan-only` on the real sources, `~/chess-artifacts/operations/rl-wide-window/prelaunch/union_plan.json` [`24ba8249`]):

| Chunk | Shards (pilot / kC / C / G3) | Rows | Trainable rows (expected) | Updates (expected) | Snapshots |
|---|---|---:|---:|---:|---|
| 1 | 10 / 38 / 35 / 36 | 2,302,189 | 2,192,986 | 4,284 | 2,142, 4,284 |
| 2 | 10 / 37 / 36 / 36 | 2,370,844 | 2,257,805 | 4,410 | 2,205, 4,410 |
| 3 | 10 / 37 / 35 / 36 | 2,230,150 | 2,114,440 | 4,130 | 2,065, 4,130 |
| 4 | 9 / 38 / 35 / 36 | 2,257,749 | 2,149,513 | 4,199 | 2,100, 4,199 |
| **all** | 39 / 150 / 141 / 144 | **9,160,932** | **8,714,744** | **17,023** | |

Trainable rows apply the pin's hold-out rule (`common.is_holdout_game(game_id, 0.05)`) to every row; updates are
ceil(trainable / 512), the rule that reproduces G3's (2,706,342 → 5,286) and RO's (2,648,696 → 5,174) plans
(`~/chess-artifacts/operations/rl-wide-window/prelaunch/chunk_trainable_expected.json` [`1d6ed0e8`]). **Both totals equal the
chain's exactly** (8,714,744 presented rows and 17,023 updates over gen1, kC, RO and G3): the same rows, the same
hold-out, the same number of updates. The launcher's planner, not this table, sets each phase's plan.

**Recalibration.** One fit set after W4: W4's two snapshots ((U4+1)/2, U4) and its final net, fit with
`scripts/fit_value_recal.py` (pinned) against **the SL base as reference** on **pool_G3's hold-out games** (G3's own fit
rows; those games are on W's hold-out side too). Then lib23's `recal_bounds.py` gate and `bake_recal.py`.
- The reference rule every generation used is "the parent". W's parent is the SL base.
- **Correction to the brief:** kC's reference was **not** the SL base. It was its parent `gen1_baked.pt`
  (`~/chess-artifacts/operations/rl-run1-volume/recal_final.json` [`ff8f6394`] names `rl-run1-gen2/gen1/gen1_baked.pt`).
  The SL base was the reference only for gen1 itself.

## Take-effect and identity checks (each a HOLD if it fails)

- `rtcheck_<s>` / `rtfid_<s>` for the two new retargets (the no-rescale bank's `rt_check.py`, the gen-3 bank's Amendment-1
  `rt_fidelity_a1.py`). Run by the author on CPU before launch (not the launcher's step files; the launcher re-runs them):
  - pilot: `rt_check` ok (changed_frac 0.801); `rt_fidelity_a1` ok (8 class rows of 1,200, 0.67 %; 1,192 of 1,192
    outside the class reproduce; (b) 1,200 / 1,200; (c) worst 2.3e-8; `~/chess-artifacts/operations/rl-wide-window/prelaunch/rtchk_pilot.json` [`762e13e0`],
    `~/chess-artifacts/operations/rl-wide-window/prelaunch/rtfid_pilot.json` [`aca3f6fc`]);
  - kC: `rt_check` ok (changed_frac 0.775); `rt_fidelity_a1` ok (42 class rows of 4,500, 0.93 %; 4,456 of 4,458
    outside the class reproduce, 0.99955 ≥ 0.999, worst 1.4e-3 on the two misses; (b) 4,500 / 4,500; (c) worst
    4.5e-5; `~/chess-artifacts/operations/rl-wide-window/prelaunch/rtchk_kC.json` [`729c4c5c`], `~/chess-artifacts/operations/rl-wide-window/prelaunch/rtfid_kC.json` [`8292a213`]).
- `reuse`: the two reused retargets' manifests are the pinned files and their banks' gate outputs are the pinned passing files.
- `union`: `pool_ww.py` P1–P7 (sealed retargets of the pinned raw collects, outputs re-hash, actors, settings, openings,
  evaluator cap, game ids, every row in exactly one chunk, the RAM bound).
- per phase k: `ref_W<k>` + its check (reference to chunk k, actor the chunk's gen-0, W's seed, rescale off); `plan_W<k>`
  (the pin's planner); `train_W<k>` then realised = planned and the snapshots; `opt_W<k>` (the value follow-up's
  `opt_check_v.py` against phase B's arm_C with phase k's init checkpoint and **its own saved lrs**, read by the bank's
  stdlib `saved_lr.py`, since a trained model's saved group-0 lr drifts in the last digits, e.g. G3's train model
  5.9999999988297964e-05); `same_W<k>` (gen0 and init = phase k's init checkpoint by sha256, train settings equal G3's
  but seed / snapshots / multiplier, each checked against its expected value, outcome-only, every presented row once,
  presented = the plan's trainable rows).
- `smoke_W` before W1: the 3-update GPU memory smoke on chunk 1 from the SL base with W1's exact flags, by the launcher
  itself: per-update peak reserved GiB recorded for all three updates, group 0 at 6e-5 and groups 1–3 at 3e-6 after
  update 1.

## Yardstick and rule

**Deciding read: W vs `G3_baked.pt` (`f2b8022f…`) at 64 sims**, seat-balanced, paired by opening key, the gen-3 look
structure, estimator unchanged (the value follow-up's pinned `contrast_v2.py` helpers through `contrast_ww.py`: slope
1600 / ln 10, z 1.96, clustered by opening key; `--on-max-plies draw` with the 0.25 %-per-seat HOLD bound).
- Look 1: seed 2026112951, 1,600 games per seat. Look 2: seed 2026112952, 3,200 per seat. Read at 9,600 games.
- Exact command (the launcher's `read64 2`):
  `contrast_ww.py 64 --out run/contrast64_looks2.json --base <G3_baked.pt> --role decide --look 2026112951 W=<wG364_1_A>,<wG364_1_B> --look 2026112952 W=<wG364_2_A>,<wG364_2_B>`
- **Rule at 9,600 games:** the interval lies entirely above 0 (LB > 0) → "W better than G3" (success); entirely below 0
  (UB < 0) → "W worse than G3" (damage); otherwise |E| ≥ 2 → extend once (look 3, seed 2026112953, 3,200 per seat,
  read at 16,000 games: LB > 0 better, UB < 0 worse, else "not resolved at 16,000 games; quote the interval");
  otherwise "not resolved at 9,600 games; quote the interval".

**Reported only (no rule):** W vs `kC_baked.pt` and W vs the SL base at 64 sims (seed 2026112951, 2,400 per seat, 4,800
games each); W vs G3 at 16 sims and 1 sim (seed 2026112951, 1,600 per seat). The 1-sim read is the value-veto
instrument, not a strength read.

**What each outcome is taken to mean.** Success: a shuffled replay of the lineage's rows beats the four-generation
chain's endpoint → the next spend goes to window / volume (more banked or fresh rows per pass). Damage: sequencing
(on-policy collection, per-generation recalibration, or the stock-target rows of gen1 / kC) carried value that W lacks.
Not resolved: the window is not the limiter at this precision.

## Confounds (named)

1. **Window and sequencing together.** W differs from the chain in window (one pass over all four actors' rows) and in
   order (random chunks vs actor-chronological generations).
2. **Off-policy share.** Every W phase trains on rows from four different actors, none of them the phase's own net;
   each chain generation trained on its parent's own games.
3. **Targets of the early rows.** gen1 and kC trained on the **stock** (min-max rescaled) policy target with the 0.5 /
   0.5 value blend; W trains every row on the no-rescale target with outcome-only value (the owner's brief). RO and G3
   used W's targets.
4. **No intermediate recalibration.** The chain recalibrated and baked after each generation (three intermediate bakes
   before G3's training); W recalibrates once, against the SL base.
5. **Four fresh-optimizer restarts** at chunk boundaries (forced by RAM). The chain also restarted the optimizer at each
   of its four generations, so the count matches; the positions differ.
6. **Different opponents per read.** W vs G3 is a direct match; W vs kC and vs the SL base are separate matches on
   seed 2026112951; Elo is not transitive across them.
7. **Selection.** G3 is the chain's endpoint, not a selected best child; the chain's own selection (RO was 1 of 5 kC
   children scanned) is upstream of G3.

**Cleaner one-variable designs, not substituted (flagged for the reviewer):**
- *Order only:* the same four chunks presented chronologically (pilot → kC → C → G3, each pool its own phase, no
  bakes). Against W this isolates shuffle vs chronological order at identical rows, targets and updates. Cost ≈ W's
  training (≈ 2.1 GPU-h) plus a 9,600-game read (≈ 2 GPU-h).
- *Sequencing only:* replay the chain's own targets (stock + blend on gen1 / kC rows) in W's shuffled chunks; isolates
  order + recalibration from the target history. Not the owner's brief (every pool on the no-rescale target).
- *Window at fixed dose* (Codex's run #1): from `RO_baked`, G3-only vs a 50 : 50 mix of pool_G3 and pool_C at the same
  ~2.65M rows. Isolates window width at fixed updates; ≈ 4.6 GPU-h for two arms and 12,800 games.

## Recovery

Nothing live changes. Pools and every other bank are read only; outputs go under `rl-wide-window/run/` only. A HOLD
stops the launcher with nothing past the failing step; the owner decides. A failed training phase reruns from its
start (the earlier phases' exit-0 steps are kept). The chunks are new artifacts (about 23 GB) and can be deleted after
the verdict.

## Bank and launcher

`~/chess-artifacts/operations/rl-wide-window/` (launcher `launch_ww.sh`, sha256 `d1e78615f4bd09f176901954c2e2d805250b0b79f5ac2ea9cef53ee7b8376b4e`):

| File | sha256 | Role |
|---|---|---|
| `launch_ww.sh` | `d1e78615` | the launcher (pins below) |
| `SHA256SUMS` | `b7d4ba5c` | lists the five files below; pinned in the launcher |
| `pool_ww.py` | `e0473398` | the union → four chunk pools (numpy + the pin's `common.py`; no torch) |
| `saved_lr.py` | `87995aef` | a checkpoint's saved group-0 / group-2 lr (stdlib) |
| `contrast_ww.py` | `aa98c6de` | contrast_g3.py with arm W, role `decide`, labels naming G3 |
| `gpu_guard_ww.sh` | `0473c7e2` | gpu_guard_g3.sh with stage `ww`, this bank, and the gen-3 bank's lock (read only) |
| `gpu_scan.sh` | `d1aee351` | unchanged copy |

Pinned read-only inputs: `rt_check.py` `0121fcc9…`, `rt_fidelity_a1.py` `5131a488…`, `ref_banked_pc.py` `4c79fb3c…`,
`SHA256SUMS.step23` `9f7cc7b2…`, `stage2_flags.sh` `043b4810…`, `fit_value_recal.py` `37e27420…` and `retarget.py`
`2147719a…` at the pin, G3's train manifest `1609636b…`, phase B's arm_C metrics `1a99a9fa…`.

**Guards kept from the gen-3 launcher:** `WW_GO`; the operator release file (`ww idle_mib=<MiB> <ISO time>`) and the
memory / utilisation / process-scan guard, re-run before every smoke, train, fit, bake and seat; every bank lock
(deep/fast, value follow-up, no-rescale, pre-cooldown, gen-3) read only; `CUDA_VISIBLE_DEVICES` empty refused; the
test-only variables refused; the inputs record (84); the max-plies draw rule with the 0.25 % bound; HOLD files (81);
host-RAM floor 86 GiB before the smoke and every phase; disk floors (20 GiB per retarget, 60 GiB before the union);
settings comparisons by value, never a run-dir path (the hparams-source path is excluded and its file compared by
sha256).

**Launch:** `echo go > ~/chess-artifacts/operations/rl-wide-window/WW_GO`, add the `ww` release line, then
`setsid nohup ~/chess-artifacts/operations/rl-wide-window/launch_ww.sh > run/ww.log 2>&1 &`. Stop:
`kill -TERM $(cat run/ww.pid)`.

### Time

Measured basis: G3's stage markers (same pin, same host). GPU-hours:
- smoke ≈ 0.1; four phases ≈ 2.1 (G3: 36 min for 2.71M rows incl. load; W ≈ 8.71M rows); fits + bake ≈ 0.35;
- deciding 9,600 games ≈ 2.0 (G3: 41 + 79 min); extension, if called, +1.3;
- reported: vs kC and vs the SL base ≈ 1.95 (59 + 57 min), 16 and 1 sims ≈ 0.3.

**Total ≈ 6.8 GPU-h, 8.1 if extended.** Before the first GPU step the launcher spends ≈ 1 h on CPU (the two new gates,
hashing and copying ≈ 23 GB of chunks) while holding the GPU guard's lock; the GPU is idle then.

### Harness (fake HOME, no torch, no GPU)

`test/harness_ww.sh` with `test/fake_ww.py`: one clean pass plus the key guard tests, PASS=21 WRONG=0
(`~/chess-artifacts/operations/rl-wide-window/test/harness_ww.out` [`9678caab`]). `pool_ww.py`, `rt_check.py`,
`rt_fidelity_a1.py` (with the gen-3 bank's stub pin), `saved_lr.py`, `opt_check_v.py`, `contrast_ww.py` /
`contrast_v2.py`, `seat_state_v.py`, `recal_bounds.py` and every inline check run for real on four tiny sealed fake raw
collects whose actors are the real checkpoints. Covered: refusals 90 / 94 / 93 / 92 / 81; a source with a non-legacy
settings difference holds at `union` (P3) after its retarget and gates pass; a phase whose realised updates differ from
its plan holds after that phase and the next never starts; the clean pass (4 sources in order, every row once, the
shared trajectory counted, legacy keys only on pilot / kC, every chunk mixed, each phase from the previous one's model,
each opt check on its own init's saved lrs, the fits against the SL base on pool_G3's collect, every seat with
`--on-max-plies draw`, the deciding read against G3); and a relaunch that does nothing.

### Not verified without torch or the GPU (stated plainly)

- That the pin's `reference_collect` accepts a chunk (settings_diff against W's flags): the chunk carries the G3
  retarget's settings with W's seed and its own game count, the same form the pre-cooldown banked stage used.
- The planner's per-chunk trainable rows and updates; the plan table above counts rows, the updates are the pin's.
- Host RAM for a 2.3M-row phase (expected below phase B's 2.79M-row use) and the GPU peaks (the smoke measures them).
- That the reused retargets are byte-unchanged since their gates ran is checked by manifest sha256, not by re-hashing
  every shard at launch (`pool_ww.py` re-hashes every source's shards before building the chunks).
