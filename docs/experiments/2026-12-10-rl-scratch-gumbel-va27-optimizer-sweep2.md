# 2026-12-10 RL — VA27 optimizer sweep 2: Muon and Aurora at movement-matched rates on VA27's frozen phase, decided by held-out policy loss

> **Registered 2026-12-10; not launched.** It runs after [VA extension 2](2026-12-09-rl-scratch-gumbel-va-extension-2.md)
> ends. The readiness check requires extension 2's finished or KILLED line and no live extension driver. Bank
> `rl-scratch-gumbel-20261206`, apparatus `va27_optimizer_sweep2_apparatus/`, output `run_VA27_optimizer_sweep2/`.

> **Every candidate keeps VA's value settings: value-head LR multiplier 0.25 and WDL loss weight 0.25.** Neither is
> changed by any cell. A WDL weight of 0.1 has never been tested on VA and is not part of this sweep.
>
> - **How the multiplier works.** It is not a param group. It is a step hook (`ValueHeadStepScale` in
>   `simple_rl/learn.py`): before each optimizer step it copies the value head's parameters, and after the step it
>   sets each one to `old + 0.25 × (new − old)`. The head therefore moves exactly 0.25 times what the optimizer
>   computed, whatever the optimizer is.
> - **Under Muon and Aurora.** The head's 6 tensors sit in the AdamW groups, at the base rate, and the hook scales
>   them in the same way.
> - **Proof for the first comparison's six recipes and VA27.** All seven train manifests record the same fields.
>   - `config.settings.value_head_lr_mult` is 0.25 and `config.settings.w_wdl` is 0.25.
>   - In `summary.value_head_lr`: `applied` is true, `mult` is 0.25, `steps_scaled` is 321 of 321 and
>     `realised_step_ratio` is 0.250000.
>   - All 6 head tensors were scaled (`scaled_tensors` = `head_params` = 6).
>   - `summary.realised_w_wdl` is 0.25.
>   - Under NAdamW the head sits in NAdam groups 0 and 1; under Muon and Aurora it sits in AdamW groups 2 and 3, at a
>     final effective rate of 0.25 × base.
> - **Enforcement for the new cells.** `sweep2_rule.py verify` runs before the next stage starts. It refuses a train
>   stage (INVALID, exit 12) unless:
>   - its settings equal VA27's, apart from the four optimizer keys plus the matrix scope and multiplier;
>   - `value_head_lr.applied` is true and `mult` is 0.25;
>   - `steps_scaled` is 321 and `realised_step_ratio` is within 1e-4 of 0.25;
>   - every head tensor was scaled;
>   - `realised_w_wdl` is 0.25.
>
>   The stub dry run below includes a cell whose realised ratio was set to 1.0: the driver stopped with INVALID.

## Why this sweep

**The owner's direction (2026-12-09):**

- The held-out policy loss ranks the recipes "Adam then muon then aurora for each lr tested so testing aurora at the
  higher production value seems reasonable".
- Deep-search matches are not the best way to pick an optimizer, because search can be tuned separately. With a good
  target, the goal is low held-out loss.
- He asked for 1-node policy and 1-ply value readings.
- Later: "It's possible aurora is slightly unstable at the matching learning rate and to match Adam movement size we
  dont have to go all the way to that learning rate."

This sweep is therefore decided by held-out loss, and its grid matches movement, not rate.

**What the first comparison banked** ([record](2026-12-09-rl-scratch-gumbel-va27-optimizer.md), including the
reported-only addendum added by this PR). Averaged-net held-out policy cross-entropy on the phase's 4,537 held-out
rows; VA26 raw starts at 1.6939.

| Net | Held-out policy CE | Fraction of VA27 avg's distance from VA26 raw |
|---|---|---|
| VA27 (NAdamW 1e-3, carried state) | 1.5932 | 1.000 |
| aurora_3e-4 | 1.6004 | 0.773 |
| muon_3e-4 | 1.6022 | 0.614 |
| nadamw_3e-4 | 1.6082 | 0.314 |
| aurora_1e-4 | 1.6121 | 0.278 |
| muon_1e-4 | 1.6128 | 0.223 |
| nadamw_1e-4 | 1.6252 | 0.118 |

At each tested base rate the order is Aurora lowest, then Muon, then NAdamW. But the split recipes also moved further
at the same base rate, because their matrix LR is 20 × base. At 3e-4, Aurora moved 0.77 of VA27's distance and NAdamW
0.31. Family and step size are confounded. Across all seven nets, the Spearman correlation between distance moved and
held-out CE is exactly 1.00. The family ordering is the distance ordering.

**Prior evidence on high split rates, cited honestly.** On arm K's generation-15 phase, the 1e-3 split recipes
"performed substantially worse" in 200-pair matches (`run_K_stab/`). That was K's older recipe, and that screen had an
82-Elo swing from a shuffle change. High split rates were never tested on VA's recipe, and never read by held-out
loss.

## Hypothesis and controls

At matched movement, a Muon or Aurora recipe fits the phase's held-out search targets better than fresh NAdamW does.
Its averaged net would then have a lower held-out policy CE than both:

- **fresh NAdamW at base 1e-3**, which shares the reset and the base rate. It separates "reset" from "family" and sets
  the movement target;
- **VA27's existing average**, the incumbent, which carried its optimizer state.

## Freeze the phase (unchanged from the first comparison)

Every cell trains the same phase as the first comparison (registration #1880), at pin `5bc99931f`:

- **Start and data.** VA26's raw checkpoint (`71ef14b1…`), trained on the banked VA26 and VA27 collects.
- **Schedule.** 321 updates over the same 164,304 ordered rows, batch 512, two presentations.
- **Seeds and settings.** Seed `2026120601`, the same probe, mirror rule, 5 % holdout and zclip flag, and VA's value
  settings above.
- **Average.** An average over all 321 updates.
- **Optimizer.** Fresh state and a 25-step warm-up, then flat.

The plan is `prepare_sweep2.py`, copied from the first comparison's `prepare_va27_optimizer.py` with its `plan_jobs` /
`changed_argv` / `prepare_phase` pattern. It verifies the VA27 receipts (manifest `b08ffe97…`, every input digest, the
presented rows `da64feb2…`). It parses every train command with the pin's own parser. It refuses any setting change
other than the expected optimizer keys, and validates each 321-update plan. The realised-recipe reader is
`sweep2_rule.py verify`, copied from `model_sha`. It checks each sealed stage for:

- pin, counts and input digests;
- settings;
- optimizer class, the 48 matrix tensors and the realised group LRs;
- the value settings above;
- the identical ordered `(gen, row)` arrays;
- the output digests.

The old run's pinned files are not imported or touched.

## The grid: eight trainings, movement-matched

**Distance** is the averaged net's distance from VA26 raw, as a fraction of the VA27 average's (32.255). It is
computed over the 271 unique floating-point tensors.

**Predicted distances.** Each family's two banked points fit a power law in the base rate:

| Family | Exponent | Rate that reaches 1.0 |
|---|---|---|
| NAdamW | 0.890 | 1.10e-3 |
| Muon | 0.923 | 5.09e-4 |
| Aurora | 0.930 | 3.96e-4 |

The fit puts fresh NAdamW at 1e-3 at **0.916, not 1.0**. Matching that exactly would need Aurora at 3.6e-4 and Muon
at 4.6e-4. The rounder 4e-4 and 5e-4 are predicted at 1.10 and 1.07 times the control's distance, inside the ±15 %
match tolerance below. These are extrapolations, up to 3.3 times beyond the banked rates.

**Lower brackets (added in review).** The control's own prediction is the long extrapolation, 3.3 times beyond NAdamW's
banked rates, and the matched cells were rounded up. So `aurora_4e-4` alone is matched only if the control lands at
0.878 or more, and `muon_5e-4` alone only at 0.856 or more. One cell below each predicted match is therefore added:
`aurora_3e-4` (predicted 0.773) and `muon_4e-4` (predicted 0.801; the review's 0.800 came from rounded distances). With
them, some cell of each family is within ±15 % for any control distance from about 0.67 to 1.19 (Aurora) and 0.70 to
1.16 (Muon).

| Cell | Optimizer | Base LR | Matrix LR (20 × base) | Predicted distance | Predicted ÷ control's | Role |
|---|---|---|---|---|---|---|
| `nadamw_1e-3` | NAdamW | 1e-3 | — | 0.916 | 1.00 | control and movement target |
| `aurora_3e-4` | Aurora | 3e-4 | 6e-3 | 0.773 | 0.84 | lower bracket; replicate of the banked first-comparison cell |
| `aurora_4e-4` | Aurora | 4e-4 | 8e-3 | 1.010 | 1.10 | Aurora's predicted match |
| `aurora_6e-4` | Aurora | 6e-4 | 1.2e-2 | 1.473 | 1.61 | one step above |
| `aurora_1e-3` | Aurora | 1e-3 | 2e-2 | 2.369 | 2.59 | far end, where instability would show |
| `muon_4e-4` | Muon | 4e-4 | 8e-3 | 0.801 | 0.87 | lower bracket |
| `muon_5e-4` | Muon | 5e-4 | 1e-2 | 0.984 | 1.07 | Muon's predicted match |
| `muon_1e-3` | Muon | 1e-3 | 2e-2 | 1.865 | 2.04 | far end |

**Recipe details.**

- **Split recipes.** Each split cell uses scope `block_all` (the same 48 matrix tensors as the first comparison) and
  AdamW for the remaining groups.
- **Matrix LR.** The pin can set it independently (`--matrix-lr-multiplier`, refused above 100). This sweep keeps 20
  × base and adds no cells for it.
- **Matrix rates against past failures.** The matrix rates reach 2e-2. For comparison, 6e-3 was the
  matrix rate of the production warm start recorded as model-destroying. On this scratch net, 6e-3 trained finitely in
  the first comparison. A diverging or non-finite cell is a reported instability reading, not a crash of the run.

## Deciding yardstick and rule

**Yardstick.** The deciding reading is the averaged net's held-out policy cross-entropy against the stored search
target, on the phase's 4,537 held-out rows:

- **Sample.** The held-out split is by game: a game is held out when sha256 of its `game_id` falls below 0.05, giving
  190 games. The rows are the train stage's own holdout, and its fp32 forward.
- **Contrast.** Candidate minus control, paired per row.
- **Interval.** A 95 % percentile interval from 10,000 resamples of the 190 held-out games, seed `2026120921`. It uses
  the ratio estimator, per-game sums over per-game row counts, with one weight matrix shared by every contrast.

Exact command, from any directory after the run seals:

```bash
bank=<the scratch Gumbel bank rl-scratch-gumbel-20261206>
CUDA_VISIBLE_DEVICES= <the shared venv python> -I "$bank/va27_optimizer_sweep2_apparatus/sweep2_rule.py" rule
```

**Movement match (mechanical).**

- **Primary cell.** For each family, the primary cell is the valid cell whose realised distance is closest to the
  fresh NAdamW 1e-3 control's realised distance. Closeness is the smallest |d_cell ÷ d_control − 1|, with ties going
  to the lower rate. It is chosen by distance, never by CE.
- **Matched.** The primary cell is movement-matched if that |ratio − 1| is at most **0.15**.
- **Unmatched families.** An unmatched family is reported and cannot advance.

**Rule.** A family's primary cell ADVANCES only if all of the following hold:

1. it is movement-matched;
2. its CE difference against VA27's average has a 95 % upper bound below zero;
3. its CE difference against `nadamw_1e-3`'s average has a 95 % upper bound below zero;
4. its averaged-net value NLL minus VA27's, under the same bootstrap, has a 95 % upper bound below **+0.010**;
5. it is valid: the train stage verifies, including the value settings; every held-out reading of its raw and averaged
   nets is finite; and no update skipped a non-finite gradient.

If both primary cells advance, the one with the lower averaged-net CE goes forward. If none does, the word is
`HOLD VA`. If VA27's or the control's readings are missing or invalid, it is `UNREAD`. The other cells are reported
only: the rate curve per family. An advance only qualifies the recipe for a separate, registered on-policy fork from
VA30, with the unchanged VA extension as its control. It changes no recipe by itself.

**Value NLL margin.** The margin is +0.010, set from the banked spread before any new reading:

- the seven averages' value NLL spans 0.6444 to 0.6480, 0.0036 wide;
- the first comparison's by-game intervals for value NLL against VA27 have half-widths of 0.0032 to 0.0069, with upper
  bounds up to +0.0077.

A candidate equal to VA27 in value fit therefore passes. One worse by about 0.004 fails roughly half the time,
depending on its interval width.

**Power, stated before the run.** I recomputed the first comparison's intervals with this bootstrap, on the banked
per-row readings in `analysis_va27opt_nosearch_20261209/`. They agree with that analysis's own to 0.0003.

| Contrast | Interval half-width |
|---|---|
| A recipe against VA27 | 0.0047 to 0.0088 |
| Aurora or Muon 3e-4 against NAdamW 3e-4 | 0.0050 to 0.0052 |
| Aurora against Muon at the same rate | 0.0006 to 0.0015 |

The width grows with how different the two nets are. A primary cell therefore needs a true CE advantage of roughly
0.005 to 0.009 nats over each control to advance with even odds, and roughly 1.4 times that (0.007 to 0.013) for about
80 % power on each condition. For scale, VA27 led the best first-comparison recipe, aurora_3e-4, by 0.0072.
`HOLD VA` is a likely word. It would mean no matched cell beat both controls by that much on this phase, not that the
families are equal.

## Reported only (pre-stated; decides nothing)

These readings are reported for every cell, with its realised distance beside every CE so step size is visible:

- **Held-out fit.** Averaged-net value NLL; raw-net policy CE and value NLL; the raw-minus-average CE gap.
- **Movement.** Realised distance, predicted distance and the cosine with VA27's step.
- **Training.** End-of-phase training policy and WDL losses.
- **Gradient norms.** The trainer's last metrics chunk (updates 126–321) gives the per-group norms. The trainer's
  headline `grad_norm_mean` covers only the AdamW group under a split optimizer, and it logs the matrix group as
  `grad_norm_aurora` under Muon too. The whole-model figure is the hypot of the two chunk-mean group norms (an
  approximation: the per-update hypot is not logged).
- **Instability.** Any non-finite skip or diverging cell, read from the rate curve per family.
- **Control against VA27.** The control's difference against VA27, which measures what a reset at the same base rate
  does.
- **Reproducibility.** `aurora_3e-4` is the first comparison's recipe on the same phase, rows and seed. Its averaged-net
  CE and distance against the banked `aurora_3e-4` cell (CE 1.6004, distance 0.773) are reported as a reproducibility
  reading. It decides nothing.
- **A far cell with the lowest CE.** An unmatched far cell may have a lower CE than every matched cell, or than VA27.
  That is reported as a step-size reading, not a family reading: in the first comparison CE followed distance exactly,
  and there is no NAdamW cell at that distance to compare with. It advances nothing.

**Optional follow-up readings, not part of the rule.** The diagnostic agent's banked no-search scripts
(`analysis_va27opt_nosearch_20261209/scripts/`) can be run later on the new nets:

- policy-only top-1 deep-SF regret;
- a policy-argmax match against VA27;
- value 1-ply regret.

They are not scheduled here. Note the tool caveat from that analysis: `arena_standard.py --sims 1` with the loop's
settings at temperature 0.1 is not a policy-only player (argmax on 41–52 % of positions). The argmax match needs that
analysis's separate script.

## Limits, stated before the run

- **Held-out CE measures imitation of the search target on one phase.** This project has seen loss gains that were
  confidence inflation, and a value head that memorises games. So an advance buys an on-policy fork, not adoption.
- **One frozen seed and one phase.** The first comparison's direct and Stockfish matches resolved no strength
  difference among its recipes, and its no-search readings did not agree in rank.
- **Matched movement is matched distance, not matched direction.** The first comparison's cosines with VA27's step
  were 0.66 to 0.78 for NAdamW and 0.38 to 0.50 for the split recipes.

## Apparatus and recovery

All files are in the bank's `va27_optimizer_sweep2_apparatus/`, sealed by its `SHA256SUMS` (digest
`9107e80bb16f700551c764a3e9db55e4cb9350cf4c01b7f7cd99108c4ca11cb7`). The readiness check verifies the four Python
files; the driver verifies the check; the driver's own hash is here. The rule file is unchanged from the six-cell
registration.

| File | SHA-256 |
|---|---|
| `sweep2_spec.py` | `50d7623fedde11e038bdbe542807060d9d01df19cf09fab0bc09b25f25b4ffa4` |
| `prepare_sweep2.py` | `9cc8afead65b69afe06744d7789549ec2d3be5562d2acca153a0ef2e658c7e0f` |
| `sweep2_fwd.py` | `345f5cf1a2c3d9844f7dba26f2ca459bedd53aec44916324d4c97ec2ae193d4c` |
| `sweep2_rule.py` | `446049479e59fdb00d8eb9ab00ffbb37724e5bd22b1630589ababb7f40cf5137` |
| `check_VA27opt2_ready.sh` (`REC_PR=1891`) | `fa2523ee65e52d0fe4a3c43390cea98c58e040a0985c9e1d786d02fbd637287e` |
| `run_VA27opt2.sh` | `4f10550f4354d7a310e605a6f4d51eeb2616626cd946d6c7c01626708b08c41f` |

**Stages.** The driver runs these in order, with STOP_ALL and the readiness check before every GPU stage, plus the
production GPU gate: three idle samples 20 s apart, and the stage's own `require_gpu_idle`.

1. **CPU plan.** On resume the saved plan must equal a fresh one.
2. **Eight trainings, control first.** Each sealed stage is verified before the next starts.
3. **One held-out forward** (`sweep2_fwd.py`) for VA27 and every cell, averaged and raw. It checks every checkpoint's
   digest and every recomputed mean against the train manifest's own held-out number, within 5e-4.
4. **The rule**, which writes `report.json` and its lines in `arms.log`.

**Failures.**

- A training that exits non-zero moves its partial stage aside and stops the driver with exit 1. The second failure of
  the same cell writes `<cell>/FAILED`, and the driver goes on without it; the rule reads that cell as invalid.
- A sealed stage that no longer verifies is INVALID (exit 12).

Exit codes: 0 done or STOP_ALL; 1 a stage failed; 3 not ready; 8 GPU not idle; 9 refused input; 12 INVALID.

**Readiness** (`check_VA27opt2_ready.sh`) requires all of:

- the registered Python files;
- the VA pin worktree clean at `5bc99931f` with its native build;
- VA27's train manifest unchanged;
- **VA extension 2 ended**: its `VA ext2: finished` or `VA ext2: KILLED` line in `arms.log`, and no live
  `arms_VAext2.pid`;
- this PR merged;
- no STOP_ALL, and no `run_VA27_optimizer_sweep2/STOP`;
- no live `launcher.pid` or other `arms_*.pid`, and no other live process running a bank script;
- no dry-run override on the registered bank.

**Do not start the driver while extension 2 is live.** Extension 2's own check stops it if any process is running a
bank script. The launch command below therefore waits for the end of extension 2 in plain bash, which runs no bank
script, for at most 8 hours. Then it runs the driver under the same bounded rerun wrapper as extension 2, with `rc`
captured before the echo. If extension 2 ends any other way (INVALID, `STOP_ALL`, its reruns exhausted), it writes no
finished or KILLED line. The wait then expires after 8 h with "not started", and the readiness check cannot pass while
that line is missing. Running the sweep in that case needs a separate decision:

```bash
cd <the scratch Gumbel bank rl-scratch-gumbel-20261206> && setsid nohup bash -c 'w=0; until grep -qE "VA ext2: (finished|KILLED)" arms.log && ! { p=$(cat arms_VAext2.pid 2>/dev/null) && [ -n "$p" ] && [ -d "/proc/$p" ]; }; do [ $w -ge 480 ] && { echo "$(date -Is) sweep2 launch: VA extension 2 did not end within 8 h; not started"; exit 3; }; sleep 60; w=$((w + 1)); done; for i in 1 2 3 4 5 6 7 8; do ./va27_optimizer_sweep2_apparatus/run_VA27opt2.sh; rc=$?; echo "$(date -Is) run_VA27opt2 attempt $i rc=$rc"; case $rc in 1|3|8) sleep 600;; *) break;; esac; done' >> launch_VA27opt2_driver.out 2>&1 < /dev/null &
```

**GPU estimate: about 26–31 minutes; allow 40.** The parts:

- eight trainings at about 2.4 min each (the first comparison's mean train stage), about 19 min;
- one forward over 18 nets on 4,537 rows, about 4 min;
- nine idle checks of about 40 s each, about 6 min.

The two lower brackets add about 5–6 GPU-minutes.

**Dry run (CPU only, on stub banks; never the registered bank, never a bank script).**

- **Real code, stubbed GPU.** The stub banks link VA's loop directory read-only. The driver, readiness check, CPU plan,
  `verify` and the rule ran unmodified. Only the trainer and the forward were stubs; the trainer stub writes each
  cell's manifest from the first comparison's sealed manifest of the same family, with that cell's settings and rates.
- **Forward checked separately.** The real `sweep2_fwd.py` ran on CPU on VA27's two nets. Its per-row CE and NLL match
  the banked GPU readings within 1.04e-5. The means are identical to 6 decimals, the game ids are identical, and the
  distances equal the banked 54.728 / 1.697.
- **Harness substitutions.** The CPU interpreter cannot load the pin's cp310 extensions, so the harness stubbed two
  calls: the loader's `rep_fix.apply` and the collect-only evaluator-cap check inside `validate_before_pinning`. The
  real run executes both.

The table below was first run on the six-cell grid. After the lower brackets were added, A, B, D, E, J and the
first mutant were rerun on the installed eight-cell files, with the same results. One case was added, L: the control
lands low at 0.80, so the lower brackets become the matched cells (`aurora_3e-4` at 0.975×, `muon_4e-4` at 1.000×).
`aurora_3e-4` advances even though `aurora_4e-4` has a lower CE: the primary cell is chosen by distance. In the
eight-cell D, Aurora's closest cell is `aurora_3e-4` at 0.761×, still unmatched. The far cell `aurora_1e-3` has the
lowest CE (−0.030 against VA27) and advances nothing.

| Scenario | Result |
|---|---|
| A: the matched Aurora cell beats both controls | `ADVANCE aurora_4e-4` |
| B: it beats VA27 but not the control | `HOLD VA` |
| D: Aurora's closest cell is 1.30 × the control's distance; the unmatched far cells have the lowest CE | `HOLD VA` (unmatched; no far cell advances) |
| E: as A with value NLL +0.02 | `HOLD VA` (guard) |
| F: the matched cell's training crashes twice | rc 1, then `FAILED` recorded, run continues, `HOLD VA` |
| G: the matched cell skipped non-finite gradients | invalid; Aurora's primary becomes the unmatched `aurora_6e-4`; `HOLD VA` |
| H: one cell's value-head step ratio 1.0 | `INVALID`, exit 12 |
| I: extension 2 still running | not ready, exit 3, no PID file or output written |
| I2: a stub whose `run_VA` linked the live bank directory, while extension 2 was training | not ready, exit 3: the check saw extension 2's live `run_VA/launcher.pid` |
| J: rerun after completion | nothing retrained, forward skipped, identical `report.json`; a tampered sealed checkpoint gives `INVALID`, exit 12 |
| K: any dry-run override with the registered bank path | `REFUSED`, exit 9, before anything runs |
| L (eight cells): the control lands at 0.80; the lower brackets match | `ADVANCE aurora_3e-4` |

**Mutants on the rule, both caught:**

- **One control instead of both** (drop condition 3). Scenario B turns from `HOLD VA` into
  `ADVANCE aurora_4e-4`.
- **Unpaired bootstrap** (candidate and control resampled independently). Scenario A turns from
  `ADVANCE aurora_4e-4` into `HOLD VA`, and its interval widens from about ±0.001 to about ±0.06.

The stub rows add independent per-row noise, so the stub intervals are narrower than the real ones; the power above
comes from the banked real rows.

## Confounds

- **One phase and one seed.** The cells differ from VA27 in reset as well as family; the control shares the reset.
- **Averages include the warm-up.** Each average includes its 25 warm-up updates.
- **Movement is matched only if the realised distances land as predicted.** If no cell of a family lands within ±15 %
  of the control, that family is unread, not lost.
