# RL: does a stock-lineage RL net keep its gain over the SL base at depth? The L3 depth ladder — L3 vs SL at 256 and 64 sims, two seeds, on the G1 depth read's openings and settings (registered 2026-12-04; not launched)

Registration only. Nothing has run on the GPU; the coordinator holds GPU custody and launches after review.
Bank: `~/chess-artifacts/operations/rl-nets-depth256-20261204/` (`NB/` below): `README.md`, `launch_nets.sh`,
`readout_nets.py`, `design/`, `mechanism/`, `tests/`, `SHA256SUMS`. This adds no repo code. The launcher runs
`scripts/arena_standard.py` from the same detached worktree as the G1 256-sim read and the G1 depth ladder, at `PIN`
= `6591d9780`.

**Scope of every statement below: EVAL rows 0–999.** That is 519 × 1.d4, 348 × 1.c4, a tail of flank first moves
and **no 1.e4**, under genuine threefold. Nothing here speaks to other openings.

**Design decisions are the coordinator's** (experiment choice is delegated to the coordinator). They were made on the
PR #1768 review, which replaced an A/B draft:
- one net, L3 (kC dropped);
- 64-sim legs added, so the run is a depth ladder for L3, as #1752 was for G1;
- the leg order chosen so that a truncated run still reads;
- the cap of 9.5 GPU-h;
- the narrowed decision mapping.

## Why

- **G1's ladder:** G1_baked − SL was +18.11 [+12.01, +24.21] at 64 sims and +1.48 [−5.63, +8.58] at 256 sims, on
  these 1,000 openings. The paired depth contrast was +16.63 [+7.38, +25.62] ("the gain shrinks with depth on this
  slice"; [ladder](2026-12-04-g1-depth-ladder.md), [256-sim read](2026-12-04-g1-depth-256.md)).
- **No other RL net has been played above 64 sims.**
- **The question:** is the shrinkage specific to the fast-volume recipe, or would a stock-lineage net's gain shrink
  too? One stock net is laddered on the same openings so that its depth change can be set beside G1's.

## Prior work checked (evidence log on main, grepped first)

- **No other net above 64 sims.** No row plays any RL net other than G1 above 64 sims. The only other depth rows are
  at 16 and 1 sims, where gains grow toward 1 sim.
- **Banked 64-sim finals vs SL** (full EVAL book, claimable rule):

  | Net | Elo vs SL | Games |
  |---|---|---|
  | L3 | +9.12 [+1.74, +16.50] | 4,800 |
  | G3 | +8.69 | |
  | kC | +8.52 [+4.00, +13.05] | 12,800 |
  | W | +8.47 | |

- **Those gains are not established on this slice.** Reviewer E re-read the banked 64-sim games by EVAL row (#1768,
  comment 7418710838; the read's own estimator; the "all" rows reproduce the finals). On rows 0–999:
  - **L3:** +4.36 [−9.61, +18.33], on only 319 units;
  - **kC:** −0.65 [−9.46, +8.16], on 804 units. Its gain lies off this slice: +13.4 on other first moves, +2.4 on
    d4/c4. This matches the 11-26 finding that kC's primary was fragile to the 1.e4 c5 family.

  So a 256-sim read alone could not tell "lost its gain" from "never had it here". That is why this design measures
  the 64-sim gain itself.

## The net (pinned by sha256 and by path + step; present locally)

**L3:** `rl-lr-reraise/run/L3_baked.pt`, sha256 `2c2a746394132fcbdf36089cf8b18a0bc3154829aa531d8e57ce20490ba74919`.

- **Lineage:** SL base → four phases over W's four-pool union (8.71M rows) from 3× the LR floor, 4,284 + 4,410 +
  4,130 + 4,199 = **17,023 updates** (`run/lrchk_L3p{1..4}.json`). Phase 1's init is the SL base (`same_L3p1.json`
  checks `gen0_is_the_init`).
- **Raw file:** the raw phase-4 model (`17db7755…`) is archived to E: (`ARCHIVED_TO_E_20261201.md`).
- **Bake:** the baked file is local. The bake (T 0.6296, b −0.4193; `L3_baked.pt.json`) changes the WDL logit layer
  only. The reference is `rl-run1-pilot/sl_base.pt` (`a39f900c…`).
- The launcher sha-checks both files (exit 92).

**Why L3.**
- **The closest stock analogue of G1.** L3 is the stock net nearest to G1's recipe: same init (the SL base) and the
  same LR re-raise schedule. The fast-volume record fixed "(SL base, L3)" as G1's start point. The differences are
  game type, volume and data: stock 64-sim games, one pass over the union.
- **The best 64-sim point.** It has the highest banked 64-sim point vs SL.
- **The only usable candidate.** kC's slice gain reads about 0, so a kC leg here could show neither a gain kept at
  depth nor one lost.

## Design

Four legs. Each leg is G1's 256-sim read with L3 swapped in and the sims and seed as listed; everything else is
identical:
- `matched_sims`, training search shape, T 0.1, no Gumbel noise, compile off;
- max plies 600 scored as a draw, genuine threefold, strict six-man Syzygy (the production pair);
- 128 concurrent games, eval batch 4096, pin `6591d9780`;
- the depth bank's opening files, read in place and sha-pinned through its `SHA256SUMS.v2` [`2d9b8bbb`]: EVAL rows
  0–999, 5 chunks of 200, both colours, both seats;
- 4,000 games per leg. Even chunks play seat A then B, odd chunks B then A.

| Order | Labels | Sims | Seed | ≈ GPU-h |
|---|---|---|---|---|
| leg 1 | `n256_L3_cNN_{A,B}` | 256 v 256 | 2026113051 (G1's 256-sim seed) | 3.35 |
| leg 2 | `n64_L3_cNN_{A,B}` | 64 v 64 | 2026113051 | 0.95 |
| leg 3 | `n64r2_L3_cNN_{A,B}` | 64 v 64 | 2026120402 (the G1 ladder's replicate-2 seed) | 0.95 |
| leg 4 | `n256r2_L3_cNN_{A,B}` | 256 v 256 | 2026120402 | 3.35 |

**Total:** about 8.6 GPU-h and 16,000 games.

**The seeds are real replicates.** The arena's rng drives T 0.1 move selection. Opening sampling is untouched (200
rows feed 200 pairs). G1's two 64-sim replicates correlate about 0.10 by opening.

**Same slice for every leg, by design.** That is what pairs L3 with G1's +1.48 on the same units.

### Reading points (registered, so that a stopped run still reads)

The owner's held G2 decision can pre-empt the GPU at any time. STOP yields between runs, and completed legs stay DONE
and are never replayed. The readout reads the largest complete prefix of legs and labels itself:

| Point | Legs complete | What is read | Label in `readout.json` |
|---|---|---|---|
| **T1** | 1 | E_256 on 4,000 games (seed 1), half-width ≈ 7.1; the 256-sim rule only | `partial: leg 1 only` |
| **T2** | 1–3 | adds E_64 (both seeds, half-width ≈ 6.1) and D on the seed-1 256-sim games (half-width ≈ 9.2) | `partial: legs 1-3 (leg 4 not played)` |
| **T3** | 1–4 | E_256 on both seeds (≈ 5.3), E_64, D (≈ 7.9) | `complete` |

A state between points reads at the point below it. With legs 1 and 2 done, it reads at T1, and leg 2's games are not
read.

**When the readout runs:**
- The launcher runs it once, when every leg is done.
- A run stopped early is read by hand, once, with the same command, after it has stopped. Never mid-run.

## The deciding yardstick (one command)

```bash
CUDA_VISIBLE_DEVICES= python NB/readout_nets.py NB/run/arenas <depth bank>/run/arenas --base <sl_base.pt> \
  --out NB/run/readout.json
```

**Estimator.** The fast-volume estimator, imported unchanged and sha-checked:
- `VF/contrast_v.py` [`2be3fee9`]: `read_log`, `arm_excess`, `mean_ci`;
- `VF/common23/contrast_v2.py` [`ab514cae`]: `check_orientation`, `max_plies_account`, `header_settings`,
  `result_row`.

**Units.** Per opening unit o and leg, d(o) = (e_A(o) + e_B(o)) / 2 is the seat-balanced per-game excess from L3's
side. Legs at the same sims are averaged by opening, giving d_64(o) and d_256(o).

**Estimates:**
- **E_64 and E_256:** mean_o, with the read's normal 95 % interval (SE = sd_o / √1000, z 1.96). E_256 is on G1's
  +1.48 scale.
- **Primary depth contrast:** D = mean_o (d_64(o) − d_256(o)). Its 95 % interval is a percentile bootstrap over
  opening units (B = 20,000, `random.Random(20261204)`), exactly as in G1's ladder. The normal interval is reported
  beside it.
- **Elo:** linear slope 1600 / ln 10.

**Comparability refusals (exit 2).** Every leg is compared with the banked G1 256-sim read, chunk by chunk and seat
by seat:
- identical pair→opening maps;
- identical game-log header settings, except sims and the registered seed;
- nine identical, present results-row fields: `git_sha`, `max_concurrent_games`, `eval_max_batch_realised`,
  `eval_cuda_graphs`, `compile`, `openings_sha256`, `device`, `config_hash`, `on_max_plies`;
- sims as registered;
- L3 on the registered side with its sha256.

**Secondary (labelled; decides nothing):**
- E_256(L3) − E_G1(256), paired by opening;
- per leg: E, W/D/L, draw rate and seat excess.

## Pre-committed rule

Every verdict string ends with the scope, "(EVAL rows 0-999: 1.d4 / 1.c4 lines, no 1.e4)".

**256 sims (T1, T2, T3):**
- **LB95(E_256) > 0 → "gains at 256 sims".**
- **Otherwise → "no gain above ⟨UB95⟩ Elo at 256 sims"**, with "(inverts)" appended if UB95 < 0. This states only
  what the interval excludes.

**Depth (T2, T3). Conditional on LB95(E_64) > 0**, i.e. a 64-sim gain established on this slice:
- **D bootstrap LB95 > 0 → "the gain shrinks with depth".**
- **D UB95 < 0 → "the gain grows with depth".**
- **Otherwise → "depth change NOT RESOLVED"** with its half-width.
- **If LB95(E_64) ≤ 0 → "no 64-sim gain established; recipe vs yardstick unread on L3"**, whatever D reads. D is
  reported and not read. The only licensed 256-sim statement is then the 256 line above.

**HOLD and INCOMPLETE:**
- **HOLD** replaces every verdict if any read run has max-plies draws above 0.25 % of its games (the owner decides).
- **INCOMPLETE** while leg 1 is not done.

**No fixed "+8.5" bar.** The lineage's full-book 64-sim size is not this net's gain on this slice. The bar is L3's
own E_64, measured here, through D.

**Multiplicity.** There is one net. The two primary statements (the 256 line, and the depth line gated on E_64) are
reported separately. No family claim is made across them.

**Power** (`NB/design/power_sim.py` → `power_sim.json`, my own simulation, 4,000 draws per cell):
- **Method.** G1's banked per-opening units on these openings (256-sim read; the ladder's two 64-sim replicates) are
  resampled jointly by opening, centred, shifted to the true effects, and scored by the rule. D uses the normal
  interval there, a stand-in for the bootstrap. The two-seed 256 average is scaled by 0.741, the ratio measured on
  G1's two 64-sim replicates.

  | True E_64 / E_256 | P(gate open: LB95(E_64) > 0) | P(LB95(E_256) > 0) | P(gate open and "shrinks"), T3 / T2 |
  |---|---|---|---|
  | +9 / +9 (no shrinkage) | 0.83 | 0.92 | 0.025 / 0.023 |
  | +9 / +4.5 (half) | 0.83 | 0.40 | 0.19 / 0.16 |
  | +9 / +0.7 (G1-like ratio) | 0.83 | 0.05 | 0.52 / 0.41 |
  | +9 / 0 | 0.83 | 0.03 | 0.58 / 0.46 |
  | +4.4 / 0 (E's slice point) | 0.30 | 0.03 | 0.15 / 0.11 |
  | 0 / 0 | 0.025 | 0.027 | 0.010 / 0.009 |
  | +15 / +1.5 (G1-sized) | 1.00 | 0.08 | 0.91 / 0.81 |

- **What the power means.** If L3's slice gain is as small as E's post-hoc point (+4.4), the depth question will
  most likely read "unread on L3". That is the honest outcome, and it is registered as such.

## Mechanism reading (registered now; decides nothing)

Banked readings, net − SL (negative regret or KL = better). Sources and sha256s are in `NB/mechanism/predictions.json`.

| | G1 | L3 |
|---|---|---|
| 64 sims vs SL, full book (claimable) | +19.22 | +9.12 |
| 64 sims vs SL, this slice | +18.11 (threefold, ladder) | +4.36 [−9.61, +18.33] (post hoc, claimable, 319 units) |
| 256 sims vs SL, this slice | +1.48 [−5.63, +8.58] | this read |
| R1 raw-policy argmax regret vs deep SF (cp) | −1.68 [−4.83, +1.09] | **−5.9 [−10.4, −2.0]** |
| R3 sibling ordering | **+.0059 [+.0027, +.0095]** | +.0021 [−.0008, +.0053] |
| Stored-input 1-ply value regret (cp) | −0.25 [−2.63, +2.23] | not measured |
| KL to R64n / R256n / R800 | −.040 / −.040 / −.024 | −.036 / −.047 / −.018 |

**Hypotheses and what each predicts:**
- **H0 (recipe):** L3's slice gain persists at 256. D is not > 0, and LB95(E_256) > 0 if the gain is large enough.
- **H1 (search-substitutable prior):** L3 carries a larger raw-policy gain than G1, so it shrinks at least as much
  (D > 0).
- **H2 (value ordering is depth-robust):** L3 shows no resolved ordering gain, so it shrinks. H2 is already strained
  by G1 alone (one net, post hoc): G1 has the only resolved ordering gain and still read +1.5 at 256.

**How the reading will be written.** It applies only when the gate is open (LB95(E_64) > 0):
- **"Shrinks"** is consistent with H1 and H2 and inconsistent with H0.
- **D NOT RESOLVED with LB95(E_256) > 0** is consistent with H0.
- **Anything else** is unread.
- **Gate closed:** if LB95(E_64) ≤ 0, the hypotheses are unread on L3.
- **No causal claim:** L3 and G1 differ in recipe, data, volume and lineage depth at once.

## Decision mapping (stated now; on this slice only; the owner decides)

**(a) The generation yardstick.**
- **Gate open and "shrinks":** two RL nets of different recipes (G1, L3) lose their 64-sim gain at 256 on this
  slice. Recommendation: a generation's strength claim on this slice needs a 256-sim leg; 64-sim reads stay as the
  screen.
- **Gate open, D NOT RESOLVED, and LB95(E_256) > 0:** L3 keeps a gain at 256 on this slice where G1's read excludes
  only gains above +8.6. This is evidence that the 64-sim yardstick is not uniformly misleading for stock recipes on
  this slice. It is not a claim that fast-volume "loses depth" in general.
- **Every other outcome:** no change to the yardstick from this read.

**(b) Which recipe line continues.**
- **L3 gains at 256 on this slice:** report "a stock-line net shows a 256-sim gain on this slice while G1's 256-sim
  read excludes only gains above +8.6". This is input to the line choice, not a ranking of recipes.
- **L3 reads "no gain above ⟨UB⟩ at 256":** report exactly that bound. Neither line has shown a 256-sim gain above
  the stated bounds on this slice.

**(c) The held G2: inputs to the owner's A/B/C, not a choice among them.**
- **"Shrinks" for L3 too:** whatever G2 option is chosen, a G2 judged only at 64 sims carries the same caveat on
  this slice. A 256-sim leg in its gate would be the informative addition.
- **This read neither launches nor cancels G2.** A STOP for G2 leaves the completed legs readable (reading points).

## Not claimed

- Anything about openings outside EVAL rows 0–999 (no 1.e4), or other sim counts.
- That fast-volume generally loses depth, or that G1 has no gain at 256. G1's read is NOT RESOLVED, +1.48
  [−5.63, +8.58].
- Anything about kC, G3, W or RO at depth.

## Confounds

- **Rule and openings.** L3's and G1's 64-sim reads elsewhere used a different draw rule (claimable) and openings
  (full book). This design measures both nets' slice values under threefold, G1's in the ladder and L3's here.
- **Many differences at once.** L3 differs from G1 in recipe, data, volume and lineage depth at once (four
  sequential phases vs one fast generation; different bake parameters and value recalibration). A difference in
  their depth behaviour is not attributed to any single one.
- **Same slice as G1 by design.** It pairs with +1.48, so nothing here speaks to other openings.
- **The baked file plays.** The bake is the registered play-time form (12-02: raw − baked −22.56 pooled at 64 sims).

## The sampler race (fixed in this launcher)

**The problem.**
- The template launchers started their nvidia-smi sampler before the arena. nvidia-smi holds `/dev/dxg` while it
  queries.
- The arena's first act is the GPU gate (`chess_anti_engine/utils/gpu_gate.py`, `require_gpu_idle`), which refuses
  any `/dev/dxg` holder.
- The G1 ladder lost two runs to this: `aborted_*_d64_c01_A` and `aborted_*_d64_c02_A`, rc 8, 0 games. The sampler
  ticked at +0, +3 and +6 s, and the refusals came at 6–7 s.

**The fix in `launch_nets.sh`.**
- The sampler starts only after the run's log shows the gate's pass line, `gpu_gate: arena_standard: OK…`. The gate
  prints it flushed to stderr, which the launcher captures.
- The sampler is killed and reaped at the end of each run.
- If the arena exits without a pass line, no sampler starts. The peak is then NA, and the first-run memory check
  fails closed (77).
- The CPU smoke never calls nvidia-smi.

**Proof.**
- **Harness case J.** The stub arena emulates the gate. It refuses (rc 8) if any nvidia-smi call lands inside its
  2.5 s scan window. With the fix, every run passes and is sampled. With the template's order restored as a mutant,
  the gate refuses.
- **Case K.** A gate refusal starts no sampler.

## Recovery and yield

**The depth launcher's gates, unchanged:**
- **Before every run:**
  - card idle: ≤ 3,894 MiB and ≤ 5 %, with a 30 s grace; else exit 8 with the measured value and the `/dev/dxg`
    holders;
  - host RAM ≥ 58 GiB (exit 89);
  - fast-volume custody (exit 83);
  - the GPU-time cap across launches, **34,200 s = 9.5 GPU-h** (the coordinator's; exit 78);
  - the projection gate (exit 75): once leg 1's chunk 0 is done, its two runs' wall × 5 chunks × 2.58 must not
    exceed the cap. The 2.58 is two 256-sim legs plus two 64-sim legs at 0.29 of a 256-sim leg, the banked ratio. It
    trips if a 256-sim run averages above about 1,325 s; G1's averaged 1,205 s.
  - the first-run memory ceiling of 31,000 MiB, where unmeasured counts as over (exit 77). G1's 256-sim read peaked
    at 8,065 MiB.
- **STOP:** yields before the next run.
- **Timeout:** a run past 5,400 s is killed and set aside (exit 76). A failed run is set aside with its exit code.
  Neither is resumed: a relaunch replays the run from its first game.
- **TERM:** accounts the attempt and leaves the run PARTIAL. A relaunch refuses PARTIAL runs (87).
- **Inputs:** `run/inputs.txt` binds the launcher's sha256, the design, the leg order, both nets, the depth bank's
  `SHA256SUMS.v2`, the estimator files and every arena setting.
- **GO file:** `NETS_GO` must hold exactly `design=L3-ladder`. Anything else is refused (91), including a GO file
  from the A/B draft. A missing GO file is refused (90).

**Tests (all CPU; outputs in `NB/tests/RESULTS.txt`):**
- **Readout:** 40 synthetic tests, and 18 mutants, each killed. The tests cover:
  - each reading point and the states between points;
  - the conditional gate and its strictness;
  - the bootstrap-not-normal interval for D;
  - the scope suffix;
  - leg averaging, the D sign and the leg order;
  - each comparability refusal, HOLD, G1-read completeness and the paired secondary.
- **Launcher loop on stubs:** the template's cases, plus:
  - the four-leg order, with each leg's sims, seed and openings;
  - a stale A/B GO file refused;
  - truncation at the leg-1 and leg-3 boundaries, where completed legs are kept and never replayed;
  - the race case J and the gate-refusal case K.
- **Launcher mutants** (counts in `RESULTS.txt`): sampler before the gate; sampler never started; idle check removed;
  failed run left in place; openings from this bank; seed 2 = seed 1; leg order; projection ignoring the 64-sim legs;
  GO accepting anything; STOP not checked per run; scores in the timeline.
- **Refusal dry run:** on the real PIN worktree and the real nets.
- **CPU smoke:** all four legs through the real arena at the PIN, on the CPU interpreter, with no nvidia-smi.

## Launch

The coordinator launches after review. The card must be idle, and no fast-volume launcher may be alive.

```bash
B=~/chess-artifacts/operations/rl-nets-depth256-20261204
echo "design=L3-ladder" > $B/NETS_GO
env -u CUDA_VISIBLE_DEVICES setsid nohup $B/launch_nets.sh > $B/launch.out 2>&1 < /dev/null &
```

**Expected:**
- **GPU time:** about 8.6 GPU-h (cap 9.5).
- **Games:** 16,000.
- **Half-widths:** E_256 ≈ 5.3, E_64 ≈ 6.1, D ≈ 7.9 Elo.

Read `NB/run/readout.json` at the end, or by hand after a STOP, and record the verdict here in the same session.
