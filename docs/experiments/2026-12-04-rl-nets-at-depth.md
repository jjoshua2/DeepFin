# RL: do the stock-lineage RL nets beat the SL base at 256 sims? L3 and kC vs SL, 256 v 256, under the G1 depth read's exact settings (registered 2026-12-04; not launched)

Registration only. Nothing has run on the GPU; the coordinator holds GPU custody and launches after review.
Bank: `~/chess-artifacts/operations/rl-nets-depth256-20261204/` (`NB/` below): `README.md`, `launch_nets.sh`,
`readout_nets.py`, `design/`, `mechanism/`, `tests/`, `SHA256SUMS`. This adds no repo code. The launcher runs
`scripts/arena_standard.py` from the same detached worktree as the G1 256-sim read and the depth ladder, at `PIN` =
`6591d9780`.

**One choice is left to the coordinator / owner: design A (two nets, one leg each) or design B (one net, two legs).**
Both are registered below with their rules, power and cost. The launcher reads the choice from its GO file, and
`run/inputs.txt` records it before the first game. The author recommends B (reasons under "Design A or design B").

## Why

- **G1 at 64 sims:** G1_baked − SL is +18.11 [+12.01, +24.21] on this slice (the ladder's two replicates). The
  full-book 64-sim read was +19.22 [+14.84, +23.59].
- **G1 at 256 sims:** +1.48 [−5.63, +8.58], on the same 1,000 openings (EVAL rows 0–999, the 1.d4 / 1.c4 slice).
- **The ladder's verdict:** "the gain shrinks with depth on this slice", paired Elo(64) − Elo(256) +16.63
  [+7.38, +25.62] ([depth ladder](2026-12-04-g1-depth-ladder.md), [256-sim read](2026-12-04-g1-depth-256.md)).
- **No other RL net has ever been played above 64 sims.**

So two explanations remain open:
- **The recipe.** The shrinkage belongs to the fast-volume recipe: 317k fast games, 8-sim fast plies, and an
  outcome recalibration with draw bias b +0.51.
- **The yardstick.** The shrinkage belongs to every RL generation judged at 64 sims. Then the whole series'
  64-sim yardstick overstates strength at depth.

The question: **does any banked stock-lineage RL net beat the SL base at 256 sims?**

## Prior work checked (evidence log on main, grepped first)

- **No row plays any RL net other than G1 above 64 sims.** The only search-depth rows for other nets are at 16 and
  1 sims (11-20 P1 ladder; 11-28/29/30 "16 and 1 sims, reported only"). Those rows show gains *growing* toward 1 sim,
  the opposite direction.
- **The candidates' banked 64-sim finals against the SL base** (all seat-balanced, full EVAL book, the draw rule of
  the time: claimable; genuine threefold became the arena rule on 12-01):

  | Net | vs SL at 64 sims | Source row |
  |---|---|---|
  | L3 | **+9.12 [+1.74, +16.50]** (4,800 games) | 11-30 "LR re-raise: L3 vs the SL base" |
  | G3 | +8.69 [+1.27, +16.10] | 11-29 "Generation 3: G3 vs the SL base" |
  | kC | **+8.52 [+4.00, +13.05]** (12,800 games) | 11-26 "Data volume: kC vs the SL base" |
  | W | +8.47 [+1.22, +15.72] | 11-29 "Wide replay window: W vs the SL base" |
  | baked gen 1 / gen 2 | +4.94 / +3.85, intervals include 0 | 11-22 |
  | C1, C2, D1, D2 | −12 to −16 | 11-30 / 12-01 |
  | RO | no direct read vs SL (+5.54 [+1.20, +9.88] vs kC) | 11-28 |

- **The lineage plateaus at about +8.5.** G3 vs kC is −1.66 [−8.74, +5.41]. W vs G3 is +0.52. L3 vs W is +5.74
  [+0.82, +10.66], yet L3 vs SL is only +9.12. The fast-volume record took +8.5 (W's one-pass gain) as the lineage's
  size.

## The nets (pinned by sha256 and by path + step; all present locally)

| Net | File (under `~/chess-artifacts/operations/`) | sha256 | Lineage, from the manifests |
|---|---|---|---|
| **L3** | `rl-lr-reraise/run/L3_baked.pt` | `2c2a746394132fcbdf36089cf8b18a0bc3154829aa531d8e57ce20490ba74919` | SL base → 4 phases of W's four-pool union (8.71M rows) from 3× the LR floor, 4,284 + 4,410 + 4,130 + 4,199 = **17,023 updates** (`run/lrchk_L3p{1..4}.json`; phase 1's init is the SL base, `same_L3p1.json` checks `gen0_is_the_init`). The raw phase-4 model `arm_L3p4/gen_0001/train/model.pt` (`17db7755…`) is archived to E: (`ARCHIVED_TO_E_20261201.md`). The baked file is local: the bake (T 0.6296, b −0.4193; manifest `L3_baked.pt.json`) changes the WDL logit layer only. |
| **kC** | `rl-run1-volume/kC_baked.pt` | `c48a7b2c1cc734a75b9673e2bfbe20233bc5cfb9fe7c622a1290259a5b2b6cc5` | SL base → Zq (`ad16d2f1…`) → baked gen 1 (`8dd6ac8c…`, `gen_0000/manifest.json` init) → kC raw, one pass over the pooled kC bank, **5,151 updates** (`arm_kC/gen_0001/train/model.pt` `6d679b16…`, manifest `counts.updates`) → bake (T 0.7013, b −0.1995; `kC_baked.pt.json`). |
| SL base (reference) | `rl-run1-pilot/sl_base.pt` | `a39f900c…` | as in every G1 read |

The launcher sha-checks all three files before anything runs (exit 92).

**Why these two (decision value per GPU-hour):**
- **L3 is G1's nearest stock analogue.** Like G1 it starts from the SL base and uses the LR re-raise schedule; the
  fast-volume record fixed "(SL base, L3)" as G1's start point. It differs in the games: stock 64-sim games, one
  off-policy pass over the four-pool union, against G1's 317k fast games. It also has the highest banked point vs
  SL (+9.12). So **if any stock net keeps its gain at 256, L3 is the one whose result best separates "recipe" from
  "yardstick".**
- **kC is the stock chain's root** and has the most precise 64-sim read (LB +4.00, 12,800 games). RO and G3 descend
  from it, and G3 is not better than it (−1.66). Its mechanism profile also differs most from L3's (see Mechanism).

**Not chosen:**
- **G3:** descends from kC through RO, not better than kC at 64 sims; its point is inside kC's interval.
- **W:** L3 is W's rows and order with the re-raised LR, and beats W by +5.74 [+0.82, +10.66].
- **RO:** no direct read vs SL. Its child G3 shows the chain does not stack.
- **The rest:** gen 1 / gen 2 (intervals include 0) and C1–D2 (below SL).

## Design

Each leg is G1's 256-sim read with the net swapped in. Everything else is identical:
- the arena command (`matched_sims`, training search shape, T 0.1, no Gumbel noise, compile off);
- sims 256 v 256; max plies 600 scored as a draw; genuine threefold; strict six-man Syzygy (the production pair);
- 128 concurrent games, eval batch 4096;
- seed 2026113051 (design B's second leg: 2026120402, the ladder's replicate-2 seed);
- the PIN worktree `6591d9780`;
- **the same opening files**, read in place from the depth bank and sha-pinned through its `SHA256SUMS.v2`
  [`2d9b8bbb`]: EVAL rows 0–999, 5 chunks of 200, both colours, both seats. That is 4,000 games per leg.

Even chunks play seat A then B, odd chunks B then A. Seat A has the net as candidate, seat B the SL base.

**Scope: the 1.d4 / 1.c4 slice only (stated, not widened).**
- The point of this read is comparison with G1 on the same 1,000 openings. The secondary E_net − E_G1(256) is then
  paired by opening.
- A second slice would cost a full extra leg (3.35 GPU-h) per net. Within an 8 GPU-h stage that buys either a
  second net or a second slice, not both.
- The ladder's post-hoc slice table shows G1's 64-sim gain is not slice-specific: +18.99 on d4/c4 first moves,
  +19.39 on the rest.
- So the verdicts below are about this slice. Whether a stock net's 64-sim gain is itself the same on this slice is
  not measured (no 64-sim leg; see "Why no 64-sim leg").

### Design A or design B (a judgment call: both registered, the GO file chooses)

| | **A: breadth** | **B: precision** |
|---|---|---|
| Legs | L3 (seed 2026113051), then kC (seed 2026113051) | L3 seed 2026113051, then L3 seed 2026120402 |
| Games | 4,000 per net | 8,000 on L3 (two legs averaged by opening) |
| GPU time | ≈ 6.7 h (2 × 3.35; cap 8 h) | ≈ 6.7 h (2 × 3.35; cap 8 h) |
| Half-width per net | ≈ 7.1 Elo | ≈ 5.3 Elo |
| P(LB95 > 0), true 256-sim gain +8.5 (no shrinkage) | 0.65 per net | **0.89** |
| P(UB95 < +8.5), true +0.7 (G1's shrink ratio applied to +8.5) | 0.58 per net | **0.83** |
| P(UB95 < +8.5), true 0 | 0.64 per net | 0.88 |
| "No lineage net gains" (both UB95 < X), both true +0.7 | ≈ 0.34 | — (one net) |
| Answers | "any of two recipe lines" (stock chain and LR re-raise), each weakly | one line (LR re-raise, G1's closest analogue), strongly |

**The author recommends B.**
- The two nets' 64-sim gains are indistinguishable (+9.12 and +8.52, overlapping intervals), so a second net adds
  less information than a second leg on the first.
- A's per-net power of about 0.6 makes NOT RESOLVED the likeliest single outcome for each net. Its "neither gains"
  family claim succeeds only about a third of the time even if both nets shrink like G1.
- **A is the better choice** if the owner's question is literally "any net": A tests two lines, and a single
  surviving gain in either answers "recipe, not yardstick".

Either way the stage is ≤ 8 GPU-h. No later stage is registered (see Decision mapping).

**Why no 64-sim leg (the paired depth contrast) per net.**
- A 64 v 64 leg costs ≈ 0.95 GPU-h. A paired contrast with one 64-sim leg has unit SD 0.248 (measured: G1's
  replicate 1 minus its 256-sim read). Its half-width is then ≈ 10.7 Elo.
- Against a net whose whole 64-sim gain is ≈ 8.5, the probability of resolving even total shrinkage is 0.34.
- So the 64-sim leg does not change a decision at this effect size. The 256-sim point against SL answers the
  question directly: "does it gain at depth".
- What is given up: these legs cannot say whether a stock net's gain *shrinks* on this slice. They can only say
  whether it is present at 256 and whether it is of the 64-sim size.

## The deciding yardstick (one command)

After the last run, the launcher runs it (CPU):

```bash
CUDA_VISIBLE_DEVICES= python NB/readout_nets.py NB/run/arenas <depth bank>/run/arenas --base <sl_base.pt> \
  --design <A|B> --out NB/run/readout.json
```

- **Estimator.** The fast-volume estimator, imported unchanged and sha-checked:
  - `VF/contrast_v.py` [`2be3fee9`]: `read_log`, `arm_excess`, `mean_ci`;
  - `VF/common23/contrast_v2.py` [`ab514cae`]: `check_orientation`, `max_plies_account`, `header_settings`,
    `result_row`.
- **Units.** Per opening unit o, d(o) = (e_A(o) + e_B(o)) / 2 is the seat-balanced per-game excess from the net's
  side. In design B, d(o) is averaged over the two legs first.
- **Primary, per net.** E_net = mean_o d(o), SE = sd_o / √1000, with the read's normal 95 % interval (z 1.96). Elo is
  the linear slope 1600 / ln 10 (694.87 per unit). This is exactly the G1 256-sim read's estimator, so E_net and
  G1's +1.48 are on one scale.
- **Comparability refusals (exit 2).** Every leg is checked against the banked G1 256-sim read, chunk by chunk and
  seat by seat:
  - identical pair→opening maps;
  - identical game-log header settings, except the seed of a leg registered with 2026120402;
  - nine identical, present results-row fields: `git_sha`, `max_concurrent_games`, `eval_max_batch_realised`,
    `eval_cuda_graphs`, `compile`, `openings_sha256`, `device`, `config_hash`, `on_max_plies`;
  - sims 256, and the net on the registered side with its registered sha256.

**Secondary (labelled; decides nothing; defined now):**
- E_net − E_G1(256), paired by opening on the same units.
- Per leg: the net's W/D/L, draw rate and seat excess.
- Design B: each leg's E.
- Design A: E_kC − E_L3 paired by opening (the mechanism prediction H3 below).

## Pre-committed rule

**X = +8.5 Elo**, the lineage's banked 64-sim size:
- W's one-pass gain, +8.47, is the threshold the fast-volume record already used.
- kC's +8.52 and L3's +9.12 sit on it.
- **Assumption, stated:** the stock nets' 64-sim gains hold on this slice. That is not measured. G1's full-book and
  slice 64-sim gains agree within 1.1 Elo.

**Per net**, applied once, when every registered run is DONE (the G1 256-sim read is complete and banked):

- **LB95 > 0 → "gains at 256 sims".**
- **UB95 < +8.5 → "no gain of the lineage's 64-sim size at 256 sims"**, with "(inverts)" appended if UB95 < 0.
- **Otherwise → NOT RESOLVED**, reported with its half-width.
- **HOLD** instead of any verdict if any run has max-plies draws above 0.25 % of its games (the owner decides).
- **INCOMPLETE** while any run is not done.

**Multiplicity (design A, two nets):**
- **"Some lineage net gains at 256"** is claimed only if some net's Bonferroni lower bound (z 2.2414, family-wise
  two-sided 0.05) is above 0. A net can read "gains" on its own 95 % rule and still not carry the family claim; the
  readout reports both.
- **"No lineage net gains of the 64-sim size"** requires *every* net's UB95 < X. This is an intersection-union test,
  which needs no adjustment.
- Otherwise the family is "not resolved". Design B has one net, so its family verdict is that net's verdict.

**Power** (`NB/design/power_sim.py` → `power_sim.json`, my own simulation, 4,000 draws per cell):
- **Design A.** The 1,000 banked per-opening d(o) of the G1 256-sim read are centred, shifted to the true effect,
  and resampled; each simulated read is scored with the rule above. The realized per-opening SD was 0.165.
- **Design B.** The same, with the SD scaled by 0.741. That is sd(average of 2 replicates) / sd(1 replicate),
  measured on G1's two banked 64-sim ladder replicates.
- **Both designs:**
  - the mean half-width matches the realized G1 read (7.10 against 7.10);
  - the false "gains" rate at a true 0 is 0.026;
  - the full table is in the A/B comparison above.

## Mechanism reading (registered now; decides nothing)

Banked readings, net − SL (negative regret or KL = net better). Sources and sha256s: `NB/mechanism/predictions.json`.

| | G1 | L3 | kC |
|---|---|---|---|
| 64 sims vs SL (full book) | +19.22 | +9.12 | +8.52 |
| 256 sims vs SL (this slice) | +1.48 [−5.63, +8.58] | this read | this read |
| R1 raw-policy argmax regret vs deep SF (cp) | −1.68 [−4.83, +1.09] | **−5.9 [−10.4, −2.0]** | **−4.1 [−8.0, −0.6]** |
| R3 sibling ordering (clear+ pairs) | **+.0059 [+.0027, +.0095]** | +.0021 [−.0008, +.0053] | −.0009 [−.0037, +.0020] |
| Stored-input 1-ply value regret (cp) | −0.25 [−2.63, +2.23] | not measured | **+4.17 [+1.88, +6.68]** (raw; bake −0.17) |
| KL to the SL base's R64n | −.040 | −.036 | −.041 |
| KL to R256n | −.040 | −.047 | −.053 |
| KL to R800 | −.024 | −.018 | −.032 |
| dKL(R800) / dKL(R64n) | 0.59 | 0.49 | 0.77 |

**Predictions, by hypothesis:**
- **H0 (recipe):** G1's shrinkage is fast-volume specific. Predicts "gains at 256" for the stock nets.
- **H1 (search-substitutable prior):** a gain carried by the raw policy is what more search recovers on its own.
  - L3 and kC carry *larger* raw-policy gains than G1.
  - Predicts both shrink at least as much as G1: "no gain" for both.
- **H2 (value ordering is depth-robust):** neither stock net has an ordering gain, and kC's 1-ply value regret is
  4 cp worse than SL's.
  - Predicts "no gain" for both.
  - **Already strained by G1 alone** (one net, post hoc): G1 has the only resolved ordering gain and still read +1.5
    at 256.
- **H3 (KL toward the deeper target):** kC moved furthest toward the 800-sim target relative to the 64-sim one.
  Predicts E_kC(256) − E_L3(256) > 0 (design A only; report-only, no rule).

**How the reading will be written after the readout:**
- **A "gains at 256" verdict for either net** is consistent with H0 and inconsistent with H1 and H2 as stated.
- **"No gain" for every net read** is consistent with H1 and H2 and does not separate them.
- **NOT RESOLVED** is "unread".
- **No causal claim.** Three nets cannot separate recipe from volume, lineage depth or game type.

## Decision mapping (stated now; the owner decides)

**(a) The generation yardstick.**
- **"No gain of the 64-sim size" (B: L3; A: both nets):** the shrinkage is a property of the RL series' 64-sim
  yardstick, not of the fast-volume recipe. Recommendation:
  - a generation's strength claim needs a 256-sim leg vs its parent or the SL base;
  - 64-sim reads stay as the screen.
- **"Gains at 256" (B: L3; A: the family claim):** the shrinkage is G1-specific. Recommendation:
  - 64 sims stays the generation yardstick for the stock recipes;
  - fast-volume generations, specifically, need a 256-sim confirmation.
- **NOT RESOLVED:** no change to the yardstick from this read. Whether to buy more 256-sim games goes to the owner;
  no stage 2 is registered, because none was identified that changes a decision at ≤ 8 GPU-h.

**(b) Which recipe line continues.**
- **A stock net gains at 256 while G1 did not:** the stock line has the only depth-robust RL gain banked. Then
  fast-volume's 64-sim edge (+19.2, and +14.5 vs BT4 at 64 sims) is not evidence of strength at depth.
- **No net gains:** no line has a 256-sim gain. The choice between lines cannot rest on 64-sim reads, and the
  fast-volume line's advantage is limited to 64 sims.

**(c) The held G2: inputs to the owner's A/B/C, not a choice among them.**
- **"No gain" for the stock nets:** whatever G2 option is chosen, a G2 judged only at 64 sims carries the same
  caveat as every RL net. A 256-sim leg in its gate would be the informative addition.
- **"Gains at 256" for a stock net:** fast-volume specifically loses depth. That is a fact about the recipe that G2
  would inherit.
- This read neither launches nor cancels G2.

## Not claimed

- That a stock net's gain *shrinks* with depth. There is no paired 64-sim leg on this slice.
- Strength on other opening books or at other sim counts.
- Anything about G1 beyond its banked reads.

## Confounds

- **The 64-sim comparison points are not on this slice or under this rule.** L3's and kC's 64-sim reads used the
  full EVAL book under the claimable rule. X assumes their size carries over. G1's did, within 1.1 Elo.
- **G1 and the stock nets differ in many ways at once:** game type, volume, lineage depth (1 vs 2 generations
  for kC; 4 sequential phases for L3), bake parameters and value recalibration. A difference between them is not
  attributed to any single one.
- **The baked files are what plays.** The bake is the registered play-time form (12-02: raw − baked −22.56 pooled
  at 64 sims).
- **Design B's two legs share openings and differ only in seed.** Their correlation is in the power model through
  the 0.741 ratio, which was measured at 64 sims.

## The sampler race (fixed in this launcher)

**What happened.** The template launchers started their nvidia-smi sampler *before* the arena:
- nvidia-smi holds `/dev/dxg` while it queries.
- The arena's first act is the GPU gate (`chess_anti_engine/utils/gpu_gate.py`, `require_gpu_idle`), which refuses
  any `/dev/dxg` holder.
- The ladder lost two runs to this (`aborted_*_d64_c01_A`, `aborted_*_d64_c02_A`: "REFUSED: a process holds the GPU
  device: … nvidia-smi --query-gpu=…", rc 8, 0 games).

**The fix in `launch_nets.sh`:**
- The sampler starts only after the run's log shows the gate's pass line, `gpu_gate: arena_standard: OK…`. The gate
  prints it flushed to stderr, which the launcher captures.
- The sampler is killed **and reaped** at the end of each run.
- If the arena exits without a pass line, no sampler starts. The run's peak is then NA, and the first-run memory
  check fails closed (77).
- The CPU smoke never calls nvidia-smi. The template's smoke did, which put the card in the smoke.

**Proof (harness case J):**
- The stub arena emulates the gate. During a 2.5 s scan window (2.5 sampling periods) it refuses with rc 8 if any
  nvidia-smi call lands inside the window.
- With the fix, all 8 runs pass their gates and every run is sampled (peak 12,000, never NA).
- With the template's order restored (mutant), the gate refuses.
- **Case K:** an arena that refuses at its gate starts no sampler (no samples, peak NA, run set aside with rc 8).

## Recovery and yield

**The depth launcher's gates, unchanged:**
- **Before every run:**
  - card idle (≤ 3,894 MiB and ≤ 5 %, 30 s grace, else exit 8 with the measured value and the `/dev/dxg` holders);
  - host RAM ≥ 58 GiB (exit 89);
  - fast-volume custody (exit 83);
  - the GPU-time cap across launches, **28,800 s = 8 GPU-h** (exit 78);
  - the projection gate (exit 75): once leg 1's chunk 0 is done, its two runs' wall × 10 (5 chunks × 2 legs) > the
    cap;
  - the first-run memory ceiling of 31,000 MiB, unmeasured counts as over (exit 77). G1's 256-sim read peaked at
    8,065 MiB.
- **STOP:** yields before the next run.
- **Timeout:** a run past 5,400 s is killed and set aside (exit 76). A failed run is set aside with its exit code.
  Neither is resumed; a relaunch replays it from its first game.
- **TERM:** accounts the attempt and leaves the run PARTIAL. A relaunch refuses PARTIAL runs (87).
- **Inputs:** `run/inputs.txt` binds the launcher's sha256, **the design**, the three nets, the depth bank's
  `SHA256SUMS.v2`, the estimator files and every arena setting. Changing the design after games exist is refused
  (84).
- **GO file:** `NETS_GO` must hold exactly `design=A` or `design=B`. Anything else is refused (91). There is no GO
  file at all at registration (90).

**Tests (all CPU; outputs in `NB/tests/RESULTS.txt`):**
- **Readout:** 33 synthetic tests (`NB/tests/test_readout_nets.py`); 15 mutants (`NB/tests/mutants_readout.sh`), each
  killed. They cover: the X boundary and value, design B's two-leg average, the Bonferroni family gain claim, the
  intersection-union "none" claim, the Bonferroni z, the seed / opening-map / sims / arm-sha / results-row checks,
  the leg-vs-G1 check, HOLD, the G1 read's completeness, and the H3 contrast's sign.
- **Launcher loop on stubs:** 59 checks (`NB/tests/loop_tests_nets.sh`): the ladder's cases (cap, projection,
  memory ceiling, custody, timeout, TERM, failed run, busy card) plus design A and B run order, seeds and nets, a
  design switch after games refused (84), the race case J and the gate-refusal case K.
- **Launcher mutants:** the template's sampler-before-gate order restored (gate refuses rc 8: J and A fail) and the
  sampler never started (peak NA → 77), each killed; seven more in `RESULTS.txt`.
- **Refusal dry run:** 23 cases, each with its registered exit code, on the real PIN worktree and the real nets.
- **CPU smoke:** through the real arena at the PIN, both legs of each design, on the CPU interpreter, no nvidia-smi.

## Launch

The coordinator launches after review. The card must be idle, and no fast-volume launcher may be alive. Replace
`<A|B>` with the chosen design:

```bash
B=~/chess-artifacts/operations/rl-nets-depth256-20261204
echo "design=<A|B>" > $B/NETS_GO
env -u CUDA_VISIBLE_DEVICES setsid nohup $B/launch_nets.sh > $B/launch.out 2>&1 < /dev/null &
```

**Expected:**
- **GPU time:** about 6.7 GPU-h. G1's 256-sim read took 12,045 s for 10 runs, and either design plays 20 such runs.
  Cap 8 h.
- **Games:** 8,000.
- **Half-width:** 7.1 Elo per net (A) or 5.3 Elo on L3 (B).

Read `NB/run/readout.json` and record the verdict here in the same session.
