# 2026-12-10: RL — arm VS10: one game in ten against handicapped Stockfish (a strength meter and a harm screen) from VA50, against arm VA's generations 51–60 (registered; first attempt stopped INVALID after stage 1 on 2026-12-11; Amendment 1 stopped at its decision point after stage 1 on 2026-12-11; Amendment 2 registered; **meter-validation stage READ 2026-12-11: METER TRACKS**, M +34.3 [+12.3, +56.3]; in-loop arm ran 2026-12-12; **READ 2026-12-12: HARM AT ONE DEPTH, not adopted** — VS60 − VA60 −27.1 [−51.7, −2.5] at 100 sims vs e1750, +12.7 [−11.1, +36.5] at 256 vs e2050; the registered HARM mechanism not supported; meter-only variant not recommended by the author)

Bank: `rl-scratch-gumbel-20261206`. Nothing is launched by this record.

> **Verdict (2026-12-12)** is the last section of this record: HARM AT ONE DEPTH by the registered rule, so the 10 % share with its rows trained is not adopted; the registered next candidate is the meter-only variant.
>
> **Amendment 2 (2026-12-11)** follows Amendment 1 at the end of this record. Amendment 1 stopped at its decision point (the MultiPV-40 grid is a plateau; start 0.005). Amendment 2 adds a meter-validation stage on sealed nets, moves stage 1 and stage 2's opponent to MultiPV 6 with controller 0.04 / 1.0 / 0.02, and adds an out-of-range stop.
>
> **Amendment 1 (2026-12-11)** is at the end of this record. The first attempt stopped INVALID after stage 1: two validity checks tested the wrong thing, and the curve has a measured cliff between regret 0 (.042) and 0.05 (.708) that the registered grid and controller values were too coarse for. The amendment registers a fine-grid stage 1, corrected checks, controller values 0.005 / 1.0 / 0.0025, a meter-saturation flag, a CONTROLLER STEP MIS-SIZED flag, a decision point that stops before stage 2 if the .50 point is at or below 0.010, and a reported-only MultiPV-6 diagnostic, under new file names. **Confound:** the claimed-regret axis is a label, not true regret; at regret 0.05 about 11 % of Stockfish's replies lose more than 0.2 of win fraction, so both the meter and the harm screen are read against an opponent that blunders. The text below is the registration as written; parts the amendment replaces are marked "superseded by Amendment 1".

**Sealed values.** #1905 is merged (`1f07ce89f`). #1908, which is #1907 reopened against main after its base branch went away, is merged too. The apparatus is filled with:

- **`VS_PIN`** = main `4acb64300` (`4acb64300261f975c75b44ca8926d9194c442d0e`), main after #1908 merged.
- **`PID_MAX_STEP`** = 0.04. This is the controller's step cap per update, which here is per generation. *(Superseded by Amendment 1.)*
- **`PID_EMA_ALPHA`** = 1.0. This is the controller's EMA alpha. *(Unchanged by Amendment 1.)*
- **`PID_EMERGENCY_EASE_STEP`** = 0.02. This is how far the emergency branch raises regret, capped by the step cap. *(Superseded by Amendment 1.)*

The installed hashes are in "Apparatus".

**#1908** adds `--sf-opponent-pid-max-step`, `--sf-opponent-pid-ema-alpha` and `--sf-opponent-pid-emergency-ease-step`:

- **Defaults** are the production values (0.01, 0.03, 0.01), and default trajectories are unchanged.
- **The settings keys** (`sf_opponent_pid_max_step`, `sf_opponent_pid_ema_alpha`, `sf_opponent_pid_emergency_ease_step`) are written in every run config and collect manifest, defaults included.
- **The seal.** Every controller collect records the dynamics in force in `stockfish_opponent.json`'s `controller` section, as `regret_max_step`, `ema_alpha` and `regret_emergency_ease_step`.
  - The names were read from #1907's own collect output at its head `019f6a046`.
  - They were read again at the pin, from a collect run with the registered values (see "Checks already run").
- **The values come from the review of #1907** (its comment 7602707715). That review reran the PR's simulation with the real `DifficultyPID`, for one 384-game observation per generation, and stratified it by start error. It changed the step cap from the PR's draft 0.08 to 0.04. Both tables are in "The controller values".

**What refuses while a value is unfilled or wrong.** These guards stay in the installed files:

- **the driver:** it checks the readiness check's registered hash;
- **the readiness check:**
  - it names each placeholder;
  - it pins the launcher, `prepare_run_VS.sh` and the rule file by hash;
  - it requires the VS pin worktree at `4acb64300`, clean, with every extension built for cpython-310 from its own sources;
- **the launcher:** it refuses an `ARM=VS` loop on a placeholder, and also unless its three controller flags equal the rule file's registered values (`vs10_rule.py ctrl-values`);
- **`prepare_run_VS.sh`:** it calls the rule file's `ready`;
- **`vs10_rule.py`:** `ready` exits 1 on a placeholder or on a value outside the collector's own range (a float in (0, 0.2] / (0, 1] / (0, 0.2]). Every other subcommand exits 2, except:
  - `words` and `power`, which are arithmetic on synthetic inputs;
  - `ctrl-check`, which takes explicit values and one collect directory.

## The controller values

*(The choice of values below is superseded by Amendment 1; the tables are kept as the first attempt's evidence.)*

**#1908's simulation**, copied from its PR body. It ran 200 seeds over 27 scenarios: strength growth 0 / 5 / 10 Elo per generation, slope 50 / 150 / 400 Elo per 0.1 regret, and starts exact or ±0.1.

| Blocks × games | Max step | Alpha | Emergency | Score error, points | Regret error | Wrong-way moves |
|---|---:|---:|---:|---:|---:|---:|
| 4 × 96 | .01 | .03 | .01 | 5.49 | .0274 | 21.4 % |
| 1 × 384 | .01 | .03 | .01 | 12.34 | .0557 | 4.4 % |
| 1 × 384 | .04 | 1.0 | .01 | 8.54 | .0366 | 1.7 % |
| 1 × 384 | .08 | 1.0 | .01 | 8.31 | .0327 | 2.1 % |
| 1 × 384 | .08 | 1.0 | .02 | 7.30 | .0290 | 2.1 % |

**Read plainly** (#1908): one block per generation tracks worse than four. It gives 7.39 points of mean score error at the selected 0.04 / 1.0 / 0.02 and 7.30 at 0.08 / 1.0 / 0.02, against 5.49 for four blocks. That is the price of not slowing collection.

**The review's stratified table** (#1907, comment 7602707715). It uses the same model, uniforms and 200 seeds with the real `DifficultyPID`, stratified by start offset, with offsets ±0.03 and ±0.05 added. The metric is mean |generation score − 0.5| over ten generations, in points.

| max step / alpha / emergency | exact start | exact start, gens 5–9 | \|offset\| ≤ 0.05 | gens 5–9 | signed | gens > 10 pts off |
|---|---:|---:|---:|---:|---:|---:|
| 0.01 / 0.03 / 0.01 (production) | 2.34 | 2.68 | 5.16 | 3.74 | +2.03 | 13.9 % |
| 0.02 / 1.0 / 0.02 | 2.49 | 2.75 | 4.10 | 2.88 | +1.37 | 8.1 % |
| 0.04 / 1.0 / 0.02 | 2.63 | 2.80 | 4.05 | 3.20 | +0.58 | 7.4 % |
| 0.08 / 1.0 / 0.02 (draft) | 3.20 | 3.12 | 4.57 | 3.81 | −0.18 | 10.6 % |
| 0.04 / 1.0 / 0.04 | 2.95 | 3.07 | 4.84 | 4.20 | +1.52 | 13.2 % |
| 0.08 / 1.0 / 0.08 | 3.86 | 3.76 | 7.23 | 6.50 | +3.06 | 23.8 % |

**The review's emergency-ease grid** (alpha 1.0; same comment). "Too hard" is a start 0.1 below balance. "CAL" is a start drawn from a seven-cell calibration: 192 games per cell, cells at regret 0.25 … 0.55, start-error SD 0.018 / 0.006 / 0.003 at slopes 50 / 150 / 400. Score error is in points; regret error is absolute.

| max step / emergency | 27 scen. score | regret | too-hard score | too-easy score | exact score | CAL score | CAL gens 5–9 | CAL gens > 10 pts | next 3 gens after a false trigger |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.04 / 0.02 | 7.39 | .0326 | 8.82 | 10.23 | 3.13 | 3.22 | 3.56 | 2.4 % | 3.88 |
| 0.04 / 0.04 | 7.09 | .0311 | 7.30 | 10.48 | 3.50 | 3.64 | 3.90 | 5.2 % | 5.97 |
| 0.04 / 0.08 (capped to 0.04) | 7.09 | .0311 | 7.30 | 10.48 | 3.50 | 3.64 | 3.90 | 5.2 % | 5.97 |
| 0.08 / 0.02 | 7.30 | .0290 | 9.37 | 8.84 | 3.68 | 3.71 | 3.78 | 5.4 % | 3.82 |
| 0.08 / 0.04 | 6.95 | .0279 | 7.89 | 9.22 | 3.73 | 3.84 | 3.94 | 5.6 % | 6.06 |
| 0.08 / 0.08 | 8.44 | .0320 | 10.35 | 10.48 | 4.49 | 4.69 | 4.56 | 9.6 % | 9.28 |
| *ref.* 0.02 / 0.02 | 9.45 | .0432 | 8.60 | 16.73 | 3.04 | 3.15 | 3.65 | 2.2 % | 4.46 |
| *ref.* production 0.01 / 0.01, alpha .03 | 12.34 | .0557 | 12.61 | 21.39 | 3.03 | 3.13 | 3.78 | 2.3 % | 3.13 |

**Why 0.04 / 1.0 / 0.02:**

- **Why the PR's table favoured 0.08.** It averages 27 scenarios equally, and 18 of them start 0.1 away from balance. 0.08 wins only by catching up from those starts, which the calibration exists to avoid.
- **Starts within ±0.05 of balance:** 4.05 points at 0.04 against 4.57 at 0.08.
- **Starts drawn from the modelled calibration:** 3.22 points against 3.71, and 2.4 % against 5.4 % of generations more than 10 points off.
- **On the steepest slope from an exact start**, 0.08 leaves 13 % of generations more than 10 points off, because sampling noise alone moves the fit by up to the cap.
- **Alpha below 1.0 was never better than 1.0** in the grid.
- **Emergency 0.02 against 0.04.** The larger step helps too-hard starts (7.30 against 8.82), but a false trigger then costs about 6.0 points over the next three generations against about 3.9.
- **0.04 / 1.0 / 0.02 keeps most of the rescue if the calibration misses.** Too-easy starts give 10.23, against 16.73 at 0.02 and 21.39 at production. Too-hard starts give 8.82, about the same as at 0.02.
- **It needs no change to the emergency branch** (see the limitation under "The controller's update").
- **The simulation's score model is synthetic:** logistic in strength plus slope × regret, with 30 % draws at balance. The real slope is known only after stage 1.

## Question, hypothesis, design

**The owner's ask.** About 10 % of the scratch loop's games against handicapped Stockfish, "just enough to keep it calibrated for strength and have an independent progress meter", at the original opponent budget: 5,000 nodes, MultiPV 40.

**The owner's second question.** Does unhandicapped 5,000-node Stockfish stay out of reach? Stage 1 answers it as a reported reading.

**Two purposes, kept apart:**

- **A harm screen (decides).** Does training on a tenth of the games against Stockfish, with the controller holding the score at .50, cost strength against arm VA? The outside ruler decides it.
- **A meter (reported only, no word).** This is the per-generation score against Stockfish at the regret in force, the regret trajectory and an implied gain, each with an interval.

**Arm VS10.** VA50 continues for ten generations, VS51–60. Nets are named VS51 … VS60; the run is `run_VS`. It uses arm VA's settings, trainer recipe and averaging exactly: 3840 games, 6 × 128, 100/16 sims, full-search share 0.25, value-head LR ×0.25, `w_wdl` 0.25, tail average. Added to that:

- **`--sf-opponent-one-in 10`.** In every group of 20 doled games per worker, the last two are against Stockfish, DeepFin White then Black. That is 384 Stockfish games per generation.
  - 5,000 nodes, MultiPV 40, `--sf-opponent-workers 2` (12 single-thread engines).
  - The pinned binary has sha256 `2764e7ef…`.
- **DeepFin's rows from those games are trained** (train rows on). Stockfish-seat value rows are off, and hard resign is off.
- **The controller is on at target .50** (`--sf-opponent-pid --sf-opponent-pid-target 0.5`). Only the regret lever moves; nodes stay frozen at 5,000 and `--sf-opponent-pid-nodes` is off.
- **One block of 384 Stockfish games per generation** (`--sf-opponent-block-games 384`). The block is the generation, so there is one process round and one drain, the same shape as VA. The controller gets one observation per generation, with a sample floor of B/2 = 192.
- **Step cap, EMA alpha and emergency ease step** are `PID_MAX_STEP` = 0.04, `PID_EMA_ALPHA` = 1.0 and `PID_EMERGENCY_EASE_STEP` = 0.02. The controller may move regret anywhere in [0, 1.0]. *(Values superseded by Amendment 1: 0.005 / 1.0 / 0.0025.)*
- **The controller's update, as read at #1907's head `019f6a046`** (`stockfish/pid.py`; construction in `build_stockfish_controller`). Take n resolved games with score s, target .50 (which is also the safety floor), and SE = max(sample SD/√n, 0.01, 0.5/√n):
  - **The EMA moves on every observation:** EMA ← (1 − α)·EMA + α·s. At α = 1 it is the latest score.
  - **The sample floor is 192 games** since the last adjust. Below it there is no step, and the games are pooled into the next observation.
  - **The emergency branch.** If s + 1.5·SE < .50, regret goes up by min(emergency step, step cap). At 384 games SE ≈ 0.0255, so the branch fires below about .462.
  - **Otherwise** the controller holds inside both deadbands, or steps toward the weighted-fit crossing, clipped to ± the step cap. Tighten gain is 1, crash ease is off and the cap is absolute.
  - So the realised step is at most the step cap in every branch.
  - **The fit needs at least 3 observations**, so the first two generations take half-cap steps. It weights each observation by 1/SE², with no recency weighting, so over ten generations of a growing net it pools stale strengths.
  - **A controller limitation: the ease is not monotone in the shortfall.** Below about .462 the emergency branch eases by min(emergency step, step cap) = 0.02. A moderate miss can ease by up to the full cap through the fit.
    - A start that is too hard therefore recovers at 0.02 per generation by that branch alone, at most 0.18 over nine updates.
    - The review measured this pre-emption. At 0.04 / 0.02 it makes no measurable difference: too-hard starts score 8.82 as is, against 9.00 when the branch eases by the larger of the two.
    - At 0.08 it does matter: 9.37 against 8.04. That was one reason not to register 0.08.
    - It is recorded as a limitation, with no code change.
  - **False emergency triggers.** At a true .50 with 30 % draws, the branch fires by noise in about 3.4 % of generations, because the SE floor (.0255) sits above the realised score SD (about .021). Each false trigger costs about 3.9 points of mean error over the next three generations at emergency 0.02.
- **Starting regret** is set by stage 1's registered rule; no human chooses it.

**Generation g's collect is played by generation g−1's average.** So the Stockfish games of generations 51–60 measure VA50, VS51 … VS59. The meter has no reading of VS60.

**Control.** Arm VA's generations 51–60 as the [after-extension-3 run](2026-12-10-rl-scratch-gumbel-after-va-extension-3.md) plays them. VA55's interim cells and VA60's cells are reused and never replayed. VA50's cells are extension 3's. There is no second control run (see "Pin").

**Why one block per generation.** In this code every block is its own process round: respawn, then a drain while the block's longest game finishes. At 96 games per block, each worker plays 160 games per block in 128 slots, so there would be four drains per generation instead of VA's one. The predicted collect ratio, scaled from VA51/55's timings, was 1.2–1.8×. That defeats "10 % without a slowdown". With one block, the collect-time stop measures the Stockfish CPU cost alone.

## Stage 1: calibration (mechanical; about 20 min of the GPU queue)

*(The grid, two validity checks and the start rule's flags are superseded by Amendment 1; the first attempt's seven cells are kept as observations.)*

**What plays.** VA50's playing net (its sealed `model_avg.pt`) with VA's collect search unchanged: 100/16 sims, share 0.25, root noise 1.0, `c_scale` 1.0, top-k 16, in-tree twofold, threefold, 6 × 128, `eval_chunk_rows` 512. It plays all-Stockfish collects at the VS pin with these settings:

- `--sf-opponent-one-in 1 --sf-opponent-no-train-rows`, so each cell seals zero rows and zero shards;
- regret ∈ {0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8}; *(Superseded by Amendment 1.)*
- **192 games per cell**, 96 per colour, one block, 5,000 nodes, MultiPV 40, 12 engines;
- seed 2026121010, the same for every cell.

**Openings.** The 2,980 rows of the 4,000-row EVAL split that no ladder ever played. That is EVAL minus anchor_rule's main200 rows, its cal20 rows and the 800 rows of `ladder2_800.jsonl`. The last set is re-derived with ladder 2's own draw and checked byte-for-byte against the banked file.

- They are written as `openings_vs10cal/train.jsonl`: sha256 `d8be005965540d025168f8b805434388c2ca7ad170d9a08cd485a51aeea9b2ac`, books 1 / 2 = 2,771 / 209, `eval_max_plies` 16.
- They are disjoint from training (the TRAIN split) and from every ladder opening.
- In this code each doled game has its own opening, so **openings are not paired across colours**.
- Colours are balanced, and the SE is the game-level standard error (the collect's own estimator). A Wilson 95 % interval is reported beside it, because the game-level SE is 0 at a score of 0 or 1.

**Each cell's validity** (any failure: INVALID, exit 12; the cells are kept for inspection):

- the sealed summary matches its file, and the cell played VA50's sealed average and the calibration openings;
- it ran at the VS pin with a clean tree;
- regret is fixed with the controller off, and every block is at it;
- 192 games assigned and finished, 96 per colour;
- **at least one scored game**;
- zero rows;
- requested nodes all 5,000, with the searched-node mean in [4,900, 5,100]; *(Superseded by Amendment 1.)*
- bestmove fallback rate ≤ 0.2 %;
- MultiPV 40;
- at regret 0, every reply is rank 1 with zero realised regret; *(Superseded by Amendment 1.)*
- **every registered calibration key and every off key is present at its value** (an absent key fails), and every other key equals VA51's.

**Reported per cell:** score with SE and Wilson interval, unresolved share, W/D/L by colour, mean rank and mean realised regret.

**The owner's question is the zero-regret cell,** reported as a reading.

**Starting regret: the registered rule** (`vs10_rule.py start_from_fit`). It fits; it does not pick a crossing.

1. Fit a **weighted isotonic regression** (pool adjacent violators) of score on regret over the seven cells, weighted by scored games.
2. The start is the fitted curve's .50 point, linear between grid points, rounded to 3 decimals. A flat stretch exactly at .50 gives its midpoint.
3. If the fit at regret 0 is ≥ .50, start at 0 and flag "no room on the hard side". Nodes stay frozen in this arm. *(Superseded by Amendment 1.)*
4. If the fit at 0.8 is < .50, start at 0.8 and flag it; the controller may still raise regret to 1.0. If the fit there is also < .35, the flag is **"controller saturated at the grid's end"**, and the verdict record must say the meter was not usable as designed. *(Superseded by Amendment 1.)*

**Reported flags:**

- "non-monotone raw cells", when an earlier cell outscores a later one by more than 2 SE of the difference;
- "the raw cells cross .50 more than once".

**The start's uncertainty** is a parametric bootstrap: 2,000 resamples, binomial per cell, seeded, so it can be re-derived. The 95 % interval is printed.

Synthetic cells (stub dry run):

| Cells (regret: score) | Fit | Start | Bootstrap 95 % | Flags |
|---|---|---|---|---|
| 0: .02, .05: .08, .1: .15, .2: .30, .4: .62, .6: .80, .8: .90 (smooth) | equals the raw cells | **0.325** | [0.293, 0.361] | none |
| 0: .10, .05: .53, .1: .30, .2: .46, .4: .70, .6: .85, .8: .92 (a noise crossing at .05) | .099, .417, .417, .458, .698, .849, .922 | **0.235** | [0.173, 0.270] | raw cells cross .50 three times; non-monotone, .05 > .1 by 4.6 SE |
| 0: .01 … .8: .20 | — | 0.8 | — | no .50 point; controller saturated |
| 0: .55 … | — | 0 | — | no room on the hard side |

The lowest-crossing rule of the earlier draft would have started the noisy case at about 0.046.

**The stage boundary: no human choice can sit between stage 1 and stage 2.**

- If `run_VScal/calibration.json` is absent, the driver plays the cells (sealed ones are kept), checks them, and the rule writes the file. The file carries every cell's manifest and summary digests.
- **Always**, including when the file is present, the driver then re-checks every cell and re-derives the whole file from the sealed cells. The bootstrap is seeded, so the re-derivation is exact. The file must equal the re-derivation, else INVALID (exit 12).
- The launcher (`vs10_rule.py start`) and every generation's validity check repeat that re-derivation.
- So a hand-written or edited file can never be a skip. Two stub tests confirm it:
  - a stub with a hand-written `calibration.json` (start 0.6) and no cells: **INVALID, exit 12**;
  - the reviewer's edit of a real `calibration.json` to 0.6: validity fails.

## Stage 2: VS51–60

**Stops.**

- The collect-time stop runs after VS51 (below).
- **Interim at VS55** uses pairs [0, 400) on extension 3's read rungs: **KILLED** if VS55 − VA55 has UB95 < −20 at both depths.
- **Final:** VS60's 800-pair cells on the read rungs, with the fallback rung where a contrast net leaves [0.25, 0.75] (as arm VF).

**Validity of every VS generation** (`vs10_rule.py valid`; any failure: INVALID, exit 12).

Stage 1 re-derived (above), then arm VA's checks at the VS pin:

- value head ×0.25 applied on every update, and `realised_w_wdl` 0.25;
- an exact-once schedule with 2 presentations;
- a tail average over every update, sealed;
- the train restored g−1's raw model, and the collect played g−1's average;
- SearchConfig 100/16/0.25;
- every stored row is a 100-sim full-search row with a policy target;
- train settings identical to VA's same generation.

**Settings.**

- **Every registered key and every off key must be present at its value.** An absent key fails, exactly as a wrong value does.
- Every other key must equal VA's same-generation collect.
- `run_config.json`'s changes must be VA's three plus exactly one: the registered Stockfish keys whose values differ from the parser defaults, with the defaults as "was". An empty or partial fourth change fails.

| Kind | Key: value |
|---|---|
| Registered | `sf_opponent_one_in`: 10 |
| | `sf_opponent_regret`: the stage-1 start |
| | `sf_opponent_nodes`: 5000 |
| | `sf_opponent_multipv`: 40 *(6 since Amendment 2)* |
| | `sf_opponent_workers`: 2 |
| | `sf_opponent_sha256`: `2764e7ef…` |
| | `sf_opponent_pid`: true |
| | `sf_opponent_pid_target`: 0.5 |
| | `sf_opponent_block_games`: 384 |
| | `sf_opponent_pid_max_step`: 0.04 (Amendment 1: 0.005) |
| | `sf_opponent_pid_ema_alpha`: 1.0 |
| | `sf_opponent_pid_emergency_ease_step`: 0.02 (Amendment 1: 0.0025) |
| At their off values | `sf_opponent_value_rows`: false |
| | `sf_opponent_no_train_rows`: false |
| | `sf_opponent_pid_nodes`: false |
| | `resign_threshold`: null |
| | `resign_consecutive`: 1 |
| | `resign_min_ply`: 0 |
| | `resign_playthrough`: 0.1 |
| | `resign_false_max`: 0.05 |

**The Stockfish games, read from the consumer's own records:**

- `stockfish_opponent.json` matches its seal at read time, for every generation including VS60, which has no successor to check its seal.
- 384 Stockfish games in both the receipts and the summary, with exactly one White and one Black seat per group of 20.
- The summary's unresolved and scored counts equal the receipts'.
- One block of 384, nodes 5,000 and MultiPV 40.
- Requested nodes all 5,000, with the searched-node mean in [4,900, 5,100]. *(Superseded by Amendment 1.)*
- **Bestmove fallback rate ≤ 0.2 % per generation.** The pilot had 0 fallbacks in 2,574 replies; the rule-of-three 95 % bound is 0.12 %.

**The controller:**

- **Restored from the previous generation's seal.** For VS52 onward, the parent digest equals the previous sealed summary, the start state equals the previous end state, and the block's regret equals the previous end regret. VS51 starts fresh at the stage-1 start.
- Regret lever only, at target .50, with nodes 5,000 in both the start and the end state.
- **Every Stockfish receipt is a controller observation** (`pid_eligible`), and the block's W/D/L equal the receipts' tally.
- **The sealed `regret_max_step`, `ema_alpha` and `regret_emergency_ease_step` equal the registered values.** An absent or renamed field fails.
- **Behavioural proof from the consumer's own outputs.** The seal could name the right values while other dynamics ran, so the realised values are also checked:
  - **The realised EMA** (end state, and the block's `ema_score`) equals (1 − α) × the start EMA + α × the block's score, within 1e-12.
  - **The realised step follows its branch.** It is a hold below the sample floor, using the start state's pooled games. Under the emergency branch it is exactly min(emergency step, step cap), clamped to [0, 1].
  - **The realised step**, end regret minus the regret in force, is at most the step cap.

**Train rows on:**

- Every **resolved** Stockfish game carries rows. The one registered exception is a game in which DeepFin played ≤ 24 plies: at full-search share 0.25, the chance of no full-search ply beyond that is 0.75²⁵ < 0.001. Such games may be at most 2 % of the resolved ones.
- Unresolved (capped) games carry no rows by design: capped games' rows are dropped, since `allow_capped_collect_rows` is off.
- **Stored rows / VA's same generation must lie in [0.88, 1.05].**
  - The expected value is about 0.95: 3,456 self-play games at VA's 22.4 rows per game, plus one side's full-search rows from 384 Stockfish games.
  - The band allows Stockfish games of 0.15–1.2× a self-play game's rows, plus VA's own ±3 % spread (84,860–87,036 at 51–55).
- Rows and updates are printed beside VA's.

Hard resign off.

**Meter usability: a flag, never INVALID** (the games were still played and trained on). A generation's meter is **UNUSABLE** in either of these cases:

- unresolved Stockfish games are more than **2 %** of 384, i.e. more than 8;
- fewer than 192 are scored, the controller's floor, so it does not update.

The basis is that VA capped 0 of 19,200 games at 51–55 (450-ply cap). At 2 %, excluding unresolved games moves the score by at most 0.01. A stub with 300 unresolved games is flagged UNUSABLE and stays valid.

**Collect-time stop, after VS51.**

- The reading is VS51's collect `active_seconds` / VA51–60's mean. VA's realised collect time at 51–55 is 354–377 s.
- If it is above **1.5**, the run is **STOPPED, exit 13**. VS51 is kept, nothing more is trained, and the coordinator decides.
- **CPU budget assumption:** 6 collect processes, 12 single-thread Stockfish engines and the owner's other jobs share 32 cores.
- **Estimate.** About 26,300 replies at about 85 ms each is about 37 core-minutes, or about 3.1 min of ideal reply work over 12 engines. Replies are asynchronous, so they overlap network play.
- The worker-finish spread and the slowest worker are logged every generation beside VA's.
- **"Material" for the persistent-worker follow-up** means the collect-time excess over VA's is above 10 % of VA's collect time.

## The rule (decides): a harm screen

**Primary.** VS60 − VA60 through Stockfish on extension 3's read rungs (e1750 at 100 sims, e2050 at 256; fallbacks e1900 / e2200), 800 pairs per depth. It uses `anchor_rule`'s paired delta method by opening pair, with the band [0.25, 0.75].

**Words**, in order; the first that holds is the word:

1. **UNREAD**: a depth has no reading.
2. **HELPS**: LB95 > 0 at both depths.
3. **HARM**: UB95 < 0 at both depths.
4. **HARM AT ONE DEPTH**: UB95 < 0 at exactly one depth. This loop's known pattern is depth-specific; extension 3 read +67.6 at 100 sims and +19.0 at 256.
5. **NO EVIDENCE OF HARM**: anything else. This is explicitly **not** "no harm".

**Consequences, pre-stated** (the rule line prints them):

- **HELPS:** the 10 % share with the controller, train rows on, joins the baseline candidate.
- **NO EVIDENCE OF HARM:** the share is kept **for the meter**. The line prints the deficit not excluded at each depth (the LB95s) and says that training on these rows is "not shown harmless".
- **HARM or HARM AT ONE DEPTH (or KILLED):** not adopted. The next candidate is the meter-only variant, `--sf-opponent-no-train-rows`, where the games are played and metered but not trained on.
- **UNREAD:** none registered; the coordinator decides.

**Power.** The table uses extension 2's realised 800-pair paired SEs: 12.2 at 100 sims, 12.4 at 256. Extension 3's realised SEs (11.3 / 11.6) give slightly more power: 0.88 / 0.56 / 0.17 for HARM at −40 / −30 / −20.

| true VS60 − VA60 (100 sims, 256 sims) | P(HELPS) | P(HARM) | P(HARM AT ONE DEPTH) | P(NO EVIDENCE OF HARM) |
|---|---|---|---|---|
| (−60, −60) | 0.00 | 1.00 | 0.00 | 0.00 |
| (−40, −40) | 0.00 | 0.81 | 0.18 | 0.01 |
| (−30, −30) | 0.00 | 0.47 | 0.43 | 0.10 |
| (−20, −20) | 0.00 | 0.14 | 0.47 | 0.40 |
| (−10, −10) | 0.00 | 0.02 | 0.22 | 0.76 |
| (0, 0) | 0.00 | 0.00 | 0.05 | 0.95 |
| (+10, +10) | 0.02 | 0.00 | 0.01 | 0.98 |
| (+20, +20) | 0.14 | 0.00 | 0.00 | 0.86 |
| (+40, +40) | 0.81 | 0.00 | 0.00 | 0.19 |
| (0, −20) | 0.00 | 0.01 | 0.37 | 0.62 |
| (0, −40) | 0.00 | 0.02 | 0.88 | 0.10 |
| (−40, 0) | 0.00 | 0.02 | 0.89 | 0.09 |

What the table means:

- A true −40 at one depth only reads HARM AT ONE DEPTH with probability about 0.9. A true −20 at both depths is not adopted (HARM or HARM AT ONE DEPTH) with probability 0.61.
- The price is a 5 % false "harm at one depth" at a true zero.
- **NO EVIDENCE OF HARM remains compatible with a real cost of 10–20 Elo.** That is why its consequence is "kept for the meter", not "harmless".
- The interim kill uses about 400 pairs, with SEs about 17. It fires on a true −40 at both depths with probability about 0.05: it stops only a disaster.

## Reported only: the meter (no word, no agreement test)

**Why there is no test.** The implied gain's SE is about 23–28 Elo: 384 games at one end, interpolated 192-game cells at the other. With a ladder SE of about 11.5, a truly agreeing meter would pass a "same sign, ratio in [0.5, 2]" test only 32–39 % of the time at a true gain of 20, and a signal-free meter would pass 15–24 % of the time. One arm cannot validate a meter. So every reading below is printed with its interval and nothing is concluded from them.

**Per generation** (one block = one generation):

- the net that played (generation 51 = VA50, generation g = VS(g−1));
- the score and its Wilson interval over the scored games;
- the regret in force, and realised regret and rank;
- the unresolved count;
- the end regret;
- the UNUSABLE flag where it applies.

**The regret trajectory.** The OLS slope of the regret in force against generation, with a 95 % t interval. The interval is descriptive: the controller moves at most `PID_MAX_STEP` per generation, and successive generations are not independent.

**The generation-51 check (free).** Generation 51's Stockfish games are VA50 at the stage-1 start, in the one-in-ten setting on training openings. The stage-1 fitted curve predicts .50 there by construction. The reading is the score minus the curve, with the interval of the difference: the generation's binomial SE combined with the curve's SE from its two neighbouring cells. It measures the offset between the two settings before any training.

**The implied gain**, at the last usable generation; normally generation 60, i.e. **VS59** − VA50:

- Implied gain = logit-Elo(that generation's score) − logit-Elo(the stage-1 fitted curve at its regret in force).
- The 95 % interval is a delta-method SE combining two parts:
  - the generation's binomial SE;
  - the curve's SE, interpolated from its two neighbouring raw cells' binomial SEs. This approximates the isotonic fit's own SE, and it carries the curve-slope uncertainty.
- **Beside it, with no comparison made: the ladder's VS60 − VA50 at both depths**, with its intervals. The **one-generation offset** is stated, VS59 against VS60; no extra cells are added.

**Meter caveats:**

- **It measures the collect-time agent.** That agent plays 100/16 sims with root noise on. It is not the 100- or 256-sim agent the ladder measures.
- **It is valid only while search settings are frozen.**
- **Unresolved (capped) games are excluded** from the score and from the controller's observation.
- **Different openings.** Stage-2 openings are unpaired and come from the training split. The curve comes from EVAL rows, in all-Stockfish collects.
- **The rate limit bounds the implied gain.** Over nine controller updates, regret can move at most 9 × `PID_MAX_STEP` = 0.36, so the part of the gain the regret can carry is capped by the curve's span over that range. *(Amendment 1: 9 × 0.005 = 0.045, and 9 × 0.0025 = 0.0225 by the emergency branch alone.)*
  - Easing by the emergency branch alone is at most 0.18 (9 × 0.02), when the net scores below about .46.
  - **The implied-gain cap.** It is computed at readout from the sealed `calibration.json` with start r₀, and reported beside the implied gain.
    - The regret in force at generation 60 can be no lower than r_min = max(0, r₀ − 0.36). So the regret term can carry at most −logit-Elo(curve(r_min)), because logit-Elo(.50) = 0.
    - Any gain beyond that appears only in the score term, as generation 60's score staying above .50. There it is read with the generation's binomial interval, which widens as the score approaches 1.
    - If r_min = 0, the cap is the stage-1 zero cell: VA50 against unhandicapped Stockfish. A net that outgrows it is then measured by the score term alone.
    - It cannot be stated before stage 1 has run, because the curve does not exist yet.
- **It is partly self-referential.** A net trained on these games is partly trained against its own ruler.

## Pin: option A, a new pin with identity evidence

- **The arm needs code newer than VA's pin `5bc99931f`.** That pin is a local commit on `7617972af`. The final pin, main at `4acb64300`, is 294 commits later.
- **A backport (option B) was rejected.** #1900/#1905 depend on intermediate refactors (the resign module, the block scheduler, collect record checks).
- **The pin is option A:** main after #1908 merged, `4acb64300`.

**Loop-path files that differ between VA's pin and the final pin `4acb64300`** (40 files, recounted at the pin):

- 52 files differ under `chess_anti_engine/` plus `scripts/simple_rl_loop.py`.
- 12 of them are excluded as off the loop path: 11 under `uci/` (including the new `selfcheck_golden.npz`) and `tune/trainable_report.py`.
- At #1905's head the count was 38. The two added since then are:
  - **`stockfish/pid.py`.** A lever step that lands within 1e-12 of a bound is set to the bound. The controller runs only with `--sf-opponent-pid`, so it is not exercised with every switch off.
  - **`encoding/rep_fix.py`.** A `scoped()` context manager used only by `deepfin --selfcheck`; `apply()` is unchanged.
- Since #1905's head, `simple_rl/collect.py`, `simple_rl/common.py` and `scripts/simple_rl_loop.py` also gained #1908's three flags, and `utils/lazy_chess.py` a UCI-only attribute-probe fix.

The 40 files:

- **compiled encoder and search sources:** `encoding/_lc0_ext.c` (about 100 changed lines), `_cboard_impl.h`, `_lc0_ext.pyi`;
- **encoding:** `cboard_encode.py`, `encode.py`, `features.py`, `lc0.py`, `rep_fix.py`;
- **moves:** `moves/encode.py`;
- **MCTS:** `gumbel.py`, `gumbel_c.py`, `puct.py`, `root_tactics.py`;
- **selfplay:** `config.py`, `finalize.py`, `manager.py`, `network_turn.py` (about 100), `provenance.py`, `resign.py`, `state.py`, `stockfish_turn.py`;
- **simple_rl:** `collect.py` (+1,035 / −117), `common.py`, `reference.py`, `stockfish_opponent.py`, `union.py`, `weight_average.py`;
- **replay and train:** `replay/sample.py`, `train/trainer.py`;
- **the controller:** `stockfish/pid.py`;
- **shared modules:** `tablebase.py`, `position.py`, `bounded_stderr.py`, `ext_check.py`;
- **utils:** `bitboards.py`, `chess_ints.py`, `claimable_outcome.py`, `lazy_chess.py`, `syzygy_names.py`;
- **the driver:** `scripts/simple_rl_loop.py`.

**Diff review, of code that the CPU runs do not exercise:**

- No evaluator, CUDA-graph or chunking module changed. In the collect, the evaluator change is a record refactor and refusal wording.
- `tablebase.py` and `mcts/gumbel_c.py` changed only by lazy python-chess imports and a UCI-only `boards=None` option.
- The trainer diff is metrics only.

**Everything else in the list is covered only by the identity runs below.** The CUDA collect and the resume and damage paths are not covered by them.

**Identity runs at #1905's head `98bff0967`** (CPU only). Both pins' extensions were built fresh in scratch worktrees. The run is VA's exact recipe scaled down: a tiny net, 24 games, 2 processes, 8/4 sims, batch 32, tail average, threefold, in-tree twofold, the production Syzygy pair and the same seed. Three comparisons, all identical in substance:

| Comparison | games / starts / shard arrays | presented, snapshots, `model_avg.pt` | `model.pt` contents |
|---|---|---|---|
| Fresh generations 1–2 on each pin | identical | identical (byte-for-byte) | every record identical |
| A run sealed at the old pin through generation 2, then generation 3 at each pin (the VS situation) | identical | identical | every record identical |
| Fresh generation 1 at max-plies 450 (tablebase adjudication exercised, `tb_adjudicated_share` 0.25 on both) | identical | identical | every record identical |

Notes on the table:

- **What "every record" covers in `model.pt`:** weights, optimizer, scheduler, RNG, zclip, step and arch.
- **The bytes that differ are all metadata:**
  - timestamps and timings;
  - `model.pt`'s zip root name, which embeds the temp file's PID;
  - new manifest keys at their off values;
  - two new `metrics.json` columns (`grad_norm_matrix`, `grad_norm_total`);
  - the git sha and run paths.

**The scaled rerun at the final pin** was registered here before it ran; the result follows the decision rule below. As registered, it runs on CPU with 4 cores, about 30 minutes in total, with the same seed on both pins and full-length games (450-ply cap).

- **Sizing, measured.** VA's architecture (`s256x8`) collected 16 games in 252 s on 4 cores at #1905's head (8/4 sims, 2 processes). A 256-game generation would therefore take about 67 min per pin, so VA's architecture does not fit at 256 games.
- **The rerun therefore has two legs:**
  - **(i) 256 games**, 2 processes, the tiny net: fresh generations 1–2 plus a generation-3 continuation of an old-pin run;
  - **(ii) VA's architecture**, 32 games, 2 processes: a generation-3 continuation of an old-pin run (about 8–9 min per pin).
- The sealing commit states what ran, and the A1 / A2 rule below applies to both legs.

**Decision rule, fixed now.** If the rerun is identical up to metadata, the result is **A1**: VA60 stays the control and the pin difference is listed in Confounds. If any differing byte touches something a net could learn from or play with (rows, targets, search, encoding, sampling order, optimizer state), the result is **A2**:

- a switches-off control VA′51–60 at the new pin, interleaved with VS in blocks of five;
- the primary contrast becomes VS60 − VA′60;
- VA60's cells stay as a reported bridge;
- VA′60 − VA60 is reported in its own right.

**The scaled rerun at the final pin `4acb64300`: identical up to metadata, so the result is A1.** VA60 stays the control, and the pin difference is listed in Confounds.

- **Setup:** VA's pin `5bc99931f` against `4acb64300`, both with fresh cpython-313 extension builds.
  - CPU only, on 2 cores, which is fewer than the 4 registered; the coordinator's host rule for this round set the limit.
  - Same seed, 450-ply cap, concurrency 16, 8/4 sims, tail average, threefold, in-tree twofold, the production Syzygy pair, every Stockfish switch off.

| Leg | What ran | Games / rows per collect | Learnable content |
|---|---|---|---|
| (i) tiny net | fresh generations 1–2 on each pin | 256 / 8,029 and 256 / 5,669 on both | identical |
| (i) tiny net | a run sealed at the old pin through generation 2, then generation 3 on each pin | 256 / 5,180 on both | identical |
| (ii) VA's architecture (`s256x8`) | a run sealed at the old pin through generation 2, then generation 3 on each pin | 32 / 749 on both | identical |

- **What "learnable content" covers:**
  - `games.jsonl` (timing keys excluded), `starts.txt` and `stats.json` (timing excluded);
  - every zarr shard array and meta `npz`, decoded;
  - every record in `model.pt`, `model_avg.pt` and the snapshots, compared as tensors;
  - `presented.npz`, `metrics.json` and the train summary.
- **The comparator is not vacuous.** A run against itself gives 0 differences. A copy with one game move, one shard value and one weight tensor mutated gives exactly those 3.
- **The bytes that differ are all metadata:**
  - throughput rates (games per hour, rows and updates per second);
  - the two new `metrics.json` columns `grad_norm_matrix` and `grad_norm_total`;
  - the shard `.zattrs` field `generated_at_unix`, which is why the manifests' shard and model digests differ;
  - `model.pt`'s zip root name;
  - the new collect-manifest settings keys at their off values (the resign keys and every `sf_opponent_*` key);
  - git, runtime, paths and timestamps.
- **Throughput is not compared.** The new-pin generation-3 tiny run ran at about a third of the old pin's games per hour, but it overlapped the start of the live bank collect, at load average about 30. The two fresh runs before it timed within 7 % of each other.

## Cost and wall-clock (estimates)

| Stage | GPU-h |
|---|---|
| Stage 1: 7 cells, mostly Stockfish-bound; about 2–3 min each plus gates (superseded by Amendment 1: about 25 min with the diagnostic) | ≈ 0.35 |
| VS51–60: VA's realised 15.5 min per generation (24.5 at 51 and 56), collect up to 1.5× | ≈ 2.9–3.4 |
| Interim cells: 8, about 15 min plus gates | ≈ 0.35 |
| Final cells: 16, about 31 min plus gates | ≈ 0.75 |
| Direct match and report | ≈ 0.4 |
| **Total** | **≈ 4.8–5.3** (≈ 5.9 if both depths need fallback cells) |

**Wall-clock.** About 5–6 h after arm VF finishes.

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; installed at sealing)

*(The first attempt's files, kept in the bank unchanged. Amendment 1 runs from new files under new names; its launch waiter replaces the one below.)*

The scratch originals were built and dry-run, then filled and installed into the bank as new files by copy. No existing bank file changed (see "Checks already run"). The readiness check pins every hash below except its own and the driver's. The driver checks the readiness check's hash at start; the driver's own hash is recorded here.

| Installed file | sha256 |
|---|---|
| `run_VS.sh` | `66f0f8d519005fcf9cbab431acf12be56b9a19f22b1bcd80ff538d1f67d7456e` |
| `check_VS_ready.sh` | `0260892cc5934ee0d7b26695a2d018e3e16ff281eaf4684b96ebe983f7b2deb5` |
| `launch_scratch_VS.sh` | `3824949e9202f99088f91093243fa2d64d58a438f46f6f8b26674b63b28812b7` |
| `prepare_run_VS.sh` | `65bbce72551a5d8028991465f5af17c59636cf00c21135b618b6ca1b2fdd3dcd` |
| `vs10_rule.py` | `c2f2127a9424708a84e95eac8fccd2d6e1dc8b69162f932de7ed5c03ad801b02` |
| `openings_vs10cal/train.jsonl` | `d8be005965540d025168f8b805434388c2ca7ad170d9a08cd485a51aeea9b2ac` |

**The VS pin worktree** is the launcher's `rl-scratch-gumbel-pin-vs10`. It is detached at `4acb64300`, and its 6 extensions were built by `scripts/build_production_extensions.py` with the production interpreter (cpython-310). No torch is imported by the build.

| New file | Copied from | Role |
|---|---|---|
| `run_VS.sh` | `run_VF.sh` | the driver: control cells, stage 1 with re-derivation, `run_VS` build, generations, interim, final, direct, report |
| `check_VS_ready.sh` | `check_VF_ready.sh` | readiness, details below |
| `vs10_rule.py` | new; imports `va_next_rule.py` (unchanged) | stage-1 checks and fit, `cal-verify`, validity, collect-time, meter, words, power, kill, report |
| `launch_scratch_VS.sh` | `launch_scratch_VF.sh` + `ARM=VS` | the loop at the VS pin with the Stockfish flags; the start only via `vs10_rule.py start` (re-derived) |
| `prepare_run_VS.sh` | `prepare_run_VF.sh` | builds `run_VS` from `run_VA`'s sealed generations 0–50; refuses while the rule file's controller values are placeholders |
| `openings_vs10cal/` | built by a small stdlib script, kept with the analysis | the 2,980 calibration openings, `d8be0059…` |

**What `check_VS_ready.sh` requires:**

- the VS pin worktree at its pin and clean;
- every compiled extension built for the production interpreter (cpython-310) from that tree's own sources;
- the xmatch and ladder worktrees at their pins;
- every script sha-pinned, and the calibration openings pinned;
- no placeholder;
- the after-extension-3 run and arm VF both finished;
- this record's PR merged;
- no STOP_ALL, and no other bank stage running.

**Exit codes:**

| Code | Meaning |
|---|---|
| 0 | done, KILLED or STOP_ALL |
| 1 | a stage failed |
| 3 | not ready (including VF unfinished) |
| 8 | GPU not idle |
| 9 | refused input |
| 12 | INVALID |
| 13 | STOPPED at the collect-time check |

**Launch, after sealing.** *(Superseded by Amendment 1.)* Use a script file outside the bank, started by its absolute path:

```bash
#!/bin/bash
# <a file outside the bank>, started BY ABSOLUTE PATH as: setsid nohup bash /abs/path/to/<that file> >> <bank>/launch_VS_driver.out 2>&1 < /dev/null &
cd <the scratch Gumbel bank rl-scratch-gumbel-20261206> || exit 9
w=0
until grep -q "VF: finished" arms.log && ! { p=$(cat arms_VF.pid 2>/dev/null) && [ -n "$p" ] && [ -d "/proc/$p" ]; }; do
  [ $w -ge 960 ] && { echo "$(date -Is) VS launch: arm VF did not finish within 16 h; not started"; exit 3; }
  sleep 60; w=$((w + 1))
done
for i in 1 2 3 4 5 6 7 8; do ./run_VS.sh; rc=$?; echo "$(date -Is) run_VS attempt $i rc=$rc"; case $rc in 1|3|8) sleep 600;; *) break;; esac; done
```

How it ends:

- VF's KILLED path also logs "VF: finished", so the waiter proceeds after it.
- If VF stops short (INVALID, STOPPED or a failure), the waiter expires after 16 h without starting VS.
- Exit 12 or 13 from the driver ends the wrapper; the coordinator decides.

## Checks already run (CPU only; ≤ 4 cores, nice 19; the fill round on ≤ 2 cores)

### At the final pin `4acb64300` (the fill round)

**Every flag the launcher passes is accepted at the pin.**

- The filled `launch_scratch_VS.sh` was sourced for `ARM=VS` with a stand-in start of 0.325, giving the exact `run` argument list: 132 items, including every Stockfish and controller flag.
- `scripts/simple_rl_loop.py` at `4acb64300` ran on that list:
  - `parser()` parses it;
  - `collect_settings()` gives `sf_opponent_pid_max_step` 0.04, `sf_opponent_pid_ema_alpha` 1.0 and `sf_opponent_pid_emergency_ease_step` 0.02, with the other Stockfish keys as registered;
  - `validate_settings()` passes against the pinned binary;
  - `train_settings()` passes;
  - `build_stockfish_controller` builds step cap 0.04, alpha 1.0, emergency 0.02 (multiplier 0), safety floor .50, sample floors 192 / 192, tighten gain 1, crash ease off, an absolute cap and a maximum of 1.0.

**The `run_config.json` change is exactly what the rule expects.** The pin's own `check_run_config` ran on the same arguments against a copy of `run_VA`'s `run_config.json`, which holds three changes.

- It appended a fourth change, the ten non-default Stockfish keys with the parser defaults as "was".
- The four changes equal `vs10_rule.py`'s expectation, arm VA's three plus `expected_change(0.325)`, exactly.

**The three values are sealed by a real collect at the pin.**

- #1908's own one-block fixture ran with 0.04 / 1.0 / 0.02: six processes, one in ten, 12 Stockfish games per block, three chained generations at targets .9 and .5.
- Each `stockfish_opponent.json` → `controller` reads `regret_max_step` 0.04, `ema_alpha` 1.0 and `regret_emergency_ease_step` 0.02.
- Each manifest records the three settings keys and git `4acb64300`, clean.
- `vs10_rule.py ctrl-check` passes all six collects:
  - target .9 fires the emergency branch every generation, 0.03 → 0.05 → 0.07 → 0.09, which is min(0.02, 0.04) per generation;
  - target .5 holds.

**The readiness check passes on a stub bank.** It was filled exactly as installed (`REC_PR` 1906 and the three hashes) and run against a stub bank holding the filled files, with only the merge test faked. It printed READY, having checked:

- the real VS pin worktree at `4acb64300`, clean, with 6 extensions built for cpython-310 from its own sources;
- the real xmatch and ladder worktrees at their pins;
- every registered file hash;
- the calibration openings `d8be0059…`.

### Before the fill

**The real calibration command, with a tiny actor and real Stockfish.** This ran at #1905's head with the pinned binary, production tablebases, 5,000 nodes and MultiPV 40, 8 games per cell (2 processes):

- regret 0 and regret 0.4 each sealed `stockfish_opponent.json`, receipts and **zero rows / zero shards**;
- bestmove fallback 0;
- searched nodes 5,000–5,015 per reply;
- at regret 0, all 172 replies were rank 1 with zero realised regret; at 0.4, 302 of 412 replies were rank 1.

**The VS mechanism across the pin boundary.** A tiny run was sealed at the old pin through generation 2. Generations 3–4 then ran at #1905's head with VS's Stockfish flags:

- `run_config.json` recorded one change: only the non-default Stockfish keys, with the parser defaults as "was".
- Generation 4's collect named generation 3's sealed controller summary as its parent, and that digest matched.
- Stockfish seats sat at indices 18 and 19.
- **Stockfish-game rows were 0 in generation 3.** All four Stockfish games reached that tiny run's 80-ply cap and were unresolved, so their rows were dropped. Generation 4 had 10. This is why the "train rows on" check exempts only unresolved games and very short ones.

**The launcher's Stockfish flags, at the PR's draft values, parsed by #1907's head (`019f6a046`).** This ran before the review changed the step cap; the parse was repeated at the final pin with the registered values (above).

- `parser()`, `collect_settings()` and `validate_settings()` were run against the pinned binary. All three controller flags realise as given.
- `build_stockfish_controller` builds a regret lever with:
  - step cap 0.08, alpha 1.0 and emergency 0.02 (emergency multiplier 0);
  - safety floor .50 and a sample floor of 192 / 192;
  - tighten gain 1, crash ease off, an absolute cap, and a maximum of 1.0.
- The validation arithmetic holds: 640 games per worker is a multiple of 20; B = 384 is even; N × B = 3840 is the whole generation.

**The controller checks on #1907's real collect output (head `019f6a046`).** #1907's own one-block fixture ran on CPU at its head: six processes, 120 games, one in ten, 12 Stockfish games per block, step cap 0.04, alpha 0.5, emergency 0.02. Three chained generations ran at each of two targets. `vs10_rule.py ctrl-check` read their outputs:

- **The field names exist as registered:**
  - the seal's `regret_max_step`, `ema_alpha` and `regret_emergency_ease_step`;
  - the block's `wins`, `draws`, `losses` and `ema_score`;
  - the state's `ema_winrate`, `games_since_adjust` and `held_*`;
  - the receipts' `pid_eligible`.
- **Both branches pass.** Target .9 fires the emergency branch every generation (0.03 → 0.05 → 0.07 → 0.09). Target .5 holds.
- **Each mutant fails:**
  - emergency 0.01 given (the production default);
  - step cap 0.01 given;
  - alpha 0.03 given, on an observation that moves the EMA;
  - a seal under the old name `max_step`;
  - **a seal that claims alpha 0.03 while 0.5 ran.** The seal agrees with the value given, and the realised-EMA check alone catches it.

**Driver dry runs.** These used stub banks copied from the finished after-extension-3 stub bank, with the real `run_VS.sh`, `vs10_rule.py` (test controller values 0.02 / 0.2 / 0.015, stub only; the stub controller follows #1907's update arithmetic), `va_next_rule.py` and `anchor_rule.check`. The loop, collect, prepare and match were stubbed. Each row is a scenario with the outcome observed:

| Scenario | Result |
|---|---|
| Everything valid | 40 control cells valid; 7 cells valid; isotonic start 0.325 [0.293, 0.361]; `calibration.json` re-derived; VS51–60 valid; collect time 1.146; interim CONTINUE; **HARM AT ONE DEPTH** (the stub reads −40.6 [−65.2, −16.1] at 256 and +51.6 at 100) with its consequence; meter, generation-51 check and implied gain VS59 − VA50 with interval reported |
| Calibration: fallback 1 % / wrong checkpoint / unregistered `topk` / a rank-2 reply at regret 0 / wrong openings / 190 games / **a cell with no scored game** | each **INVALID, exit 12** |
| **Hand-written `calibration.json` (start 0.6), no cells** | **INVALID, exit 12** |
| VS: a Stockfish seat moved / fallback 0.3 % / nodes 5,200 / not restored at VS53 / unregistered `topk` / no rows from Stockfish games / step 0.05 > cap 0.02 / a 16-sim row budget | each **INVALID, exit 12** |
| **300 of 384 Stockfish games unresolved at VS57** (receipts and summary agree) | valid; **meter UNUSABLE** for that generation; the controller holds below the 192-game floor and pools into VS58, and the check follows both |
| **DeepFin scores .11 every generation** (the emergency branch fires) | valid; regret rises 0.015 per generation |
| The same, but the controller ran emergency 0.01, or 0.03 (above the cap), or alpha 0.03, under a correct seal | each **INVALID, exit 12** |
| Sealed emergency 0.01 / sealed alpha 0.03 / one Stockfish receipt not `pid_eligible` / the block's W/D/L off by one / the emergency key at 0.01 in the collect settings | each **INVALID, exit 12** |
| VS51 collect 600 s vs 357.7 s (1.68) | **STOPPED, exit 13** |
| Noisy calibration cells | start 0.235 from the fit; both flags |
| Saturated curve / regret 0 at .55 | start 0.8 with the flags / start 0 with the flag |
| VS55 far below VA55 | **KILLED** at the interim |
| VS60 below VA60 at both depths / above at both | **HARM** / **HELPS** |

**The design reviewer's 19 mutants** were run against the revised `valid` on the finished stub bank. **All 19 still fail validity**; the baseline passes:

- registered keys `sf_opponent_pid_ema_alpha`, `sf_opponent_pid_max_step` or `sf_opponent_workers` absent;
- off key `sf_opponent_value_rows` absent;
- alpha at the production default; value rows on; `no_train_rows` on;
- 383 of 384 Stockfish games with zero rows;
- a Black seat recorded White; 3,839 receipts;
- a controller start state not the previous seal's;
- 300 unresolved games in the summary only;
- VS60's summary edited after sealing;
- 40,000 rows;
- the `run_config` change empty, lacking the pid and one-in keys, or with nodes 2,500;
- `calibration.json` edited to 0.6;
- controller end-state nodes 9,000.

**The reviewer's second set** (`mine2.py`):

- Eight of nine still fail as intended, and the in-band control (rows 0.90 × VA's) passes.
- N1b deletes the seal field `max_step`. #1907/#1908 does not write that name, so as written the mutant changes nothing. Retargeted at `regret_max_step`, it fails.
- **Seven more mutants for this revision all fail:**
  - the emergency key absent from the collect settings, or at the default 0.01;
  - the sealed emergency field absent, or 0.02 against a registered 0.015;
  - the seal under the old name;
  - an end EMA off the alpha arithmetic;
  - the `run_config` change without the emergency key.

**Refusals.** The launcher refuses on placeholders, on controller flags that differ from the rule file's registered values (emergency 0.01 against 0.015 was refused, and so was an unfilled rule file), on `VS_START` disagreeing with the verified start, on an edited `calibration.json` (no verified start) and on a missing pin worktree; each exits 9. `prepare_run_VS.sh` refuses (exit 1, nothing built) while the rule file's controller values are placeholders. The readiness check reports READY when filled and NOT READY in each negative case:

- placeholders;
- VF not finished, or its pid live;
- an edited rule file;
- changed openings;
- unfilled controller values;
- an extension whose source differs from its build record.

## Confounds and limits

- **The pin.** VS runs at `4acb64300`, 294 commits later than VA's pin. The switches-off difference was measured as metadata-only on CPU, both at #1905's head and at the final pin; the scaled two-leg rerun gave **A1** (see "Pin"). The CUDA collect path is covered by diff review only, and 40 loop-path files differ.
  - **The resume and damage paths of the collect changed between the pins** (#1859, #1883 and follow-ups). Any VS generation that is interrupted and resumed is listed.
  - The loop's own arenas run `arena_standard.py` at the VS pin. They are reported only, and the ladder and direct match use their own pins.
- **About 5 % fewer rows and updates per generation.**
  - VA51–55 stored 84,860–87,036 rows (22.1–22.7 per game) and trained 318–322 updates.
  - VS is expected at about 0.95× the rows: 3,456 self-play games plus one side's rows of 384 Stockfish games. That is about 303–306 updates per generation from VS52 on; VS51's window still holds VA50's rows.
  - Both are printed per generation.
- **A shared transposition table.** The search's transposition table is process-wide, so self-play and Stockfish games in one worker share it. #1905's review saw a self-play game diverge on its first move after an earlier game became a Stockfish game.
- **A time-separated control.** VS runs after VA51–60 and VF, not interleaved. The rungs are node-limited, so box drift touches timings, not readings.
- **The Stockfish games supply DeepFin rows of a different kind:** positions the net reaches against an engine.
- **The controller's dynamics come from #1908 and its review.** With one observation per generation, regret moves at most `PID_MAX_STEP` per generation, and eases by only `PID_EMERGENCY_EASE_STEP` when the score is below about .46 (the limitation above).
  - The PR's simulation, read plainly: one block per generation tracks worse than four, with 7.3 against 5.5 points of mean score error over its 27 scenarios. That is the price of not slowing collection.
  - The review's stratified reading: from a calibrated start, 0.04 / 1.0 / 0.02 gives 3.22 points with 2.4 % of generations more than 10 points off.
  - The simulation's score model is synthetic. The real slope is known only after stage 1.
  - A start 0.1 off with a steep slope is not recoverable in ten generations, so the start must come from the calibration. The tables are in "The controller values".
- **The meter is not an independent ruler, and cannot be validated by one arm.** See the meter section.
- **One trajectory and one seed.** Only differences against the same rung are read.
- **The harm screen's power** is in the table. NO EVIDENCE OF HARM is not "no harm".

## Amendment 1 (2026-12-11)

**Status.** The first attempt stopped INVALID (exit 12) after stage 1. Nothing was trained and `run_VS` was never built. This amendment registers a corrected stage 1 and corrected checks. **It launches nothing.** The registered text above stays as written; where this amendment replaces a part, that part is marked "superseded by Amendment 1".

### What happened

The driver started at 02:38 on 2026-12-11 with the installed apparatus. Its first two steps went as follows:

1. **The control cells.** It validated the 40 sealed control cells.
2. **The calibration cells.** It sealed the seven calibration cells between 02:39 and 02:49, then checked them. Two checks failed:
   - **regret 0:** "every reply rank 1 with zero realised regret";
   - **regret 0.40, 0.60 and 0.80:** "searched-node mean in [4900, 5100]".

It stopped with INVALID and kept the cells.

**The seven sealed cells** (`run_VScal`; 192 all-Stockfish games each; VA50's average; 5,000 nodes, MultiPV 40):

| Regret | Score | W / D / L | Replies | Searched nodes: summary mean | Median | Mean over replies with > 1 legal move | Max | Mean claimed regret | Rank-1 replies |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.042 | 6 / 4 / 182 | 8,392 | 5,004.4 | 5,003 | 5,007.2 | 5,172 | 0.0001 | 8,352 |
| 0.05 | 0.708 | 124 / 24 / 44 | 8,582 | 4,971.4 | 5,003 | 4,998.6 | 5,215 | 0.0053 | 5,743 |
| 0.10 | 0.737 | 131 / 21 / 40 | 8,208 | 4,963.8 | 5,003 | 4,995.1 | 5,115 | 0.0113 | 5,258 |
| 0.20 | 0.930 | 174 / 9 / 9 | 5,740 | 4,930.8 | 5,003 | 4,988.3 | 5,092 | 0.0258 | 3,533 |
| 0.40 | 0.990 | 190 / 0 / 2 | 3,671 | **4,864.1** | 5,003 | 4,987.4 | 5,132 | 0.0493 | 2,536 |
| 0.60 | 1.000 | 192 / 0 / 0 | 2,948 | **4,821.4** | 5,003 | 4,979.0 | 5,312 | 0.0460 | 2,388 |
| 0.80 | 1.000 | 192 / 0 / 0 | 2,980 | **4,837.1** | 5,002 | 4,978.9 | 5,312 | 0.0452 | 2,477 |

No cell is unresolved, and every cell's bestmove fallback rate is 0. The installed `vs10_rule.py cal-check`, run again on scratch copies of the seven cells, prints the same seven lines as `arms.log`, character for character.

### The diagnosis

The collect reviewer replayed the cells with the registered binary. Its scripts and outputs are banked, with SHA256SUMS, in the new bank directory `analysis_vs10_stage1_diagnosis_20261211/`. The directory also holds the amendment author's own re-reading, `verification/verify_diag.py` and its output.

**What the author verified from the banked outputs:**

1. **No code defect; the regret-0 check tested bookkeeping.**
   - **The bestmove by construction.** At regret 0 the collector passes the UCI bestmove as the move to play (`play_bestmove` in `stockfish_turn.py` at the pin).
   - **Rank and regret are bookkeeping.** They are computed afterwards against the highest score among the MultiPV candidates (`_sf_played_move_diagnostics`).
   - **The replay.** 200 regret-0 replies were replayed with the same binary and settings. All 200 reproduce the bestmove, the node count, and the logged rank and regret. The 200 include all 40 replies of rank > 1, and every one of those 40 has MultiPV lines that finished at mixed depths.
   - **Why a non-maximal bestmove happens.** At 5,000 nodes and MultiPV 40, each line completes only depth 1–3. Win-fraction scores also saturate: in the early regret-0 positions, 38 % have a shallow best score ≥ 0.99, and 25 % have two or more candidates tied at the maximum. So a bestmove that is not the score maximum is expected.
   - The pilot's "all rank 1" (172 replies) came from a tiny actor and a short sample.
2. **The node means below 4,900 come from two reply kinds.**
   - **One legal move.** Stockfish returns at once: 15–167 such replies per cell.
   - **Lost positions.** These are replies with more than one legal move but fewer than 4,900 logged nodes: 15–129 per cell, all in games DeepFin won. All 711 of them were replayed, and each logged count is reproduced exactly. Of the replays (715 rows, including four duplicates), 591 end with a mate score against Stockfish and 124 with a tablebase-loss score.
   - **"More than one legal move" can be read from the receipts.** `usable_pvs > 1` equals "more than one legal move" (python-chess) on every one of the 46,521 replies.
3. **The cliff between 0 and 0.05 is real, and the claimed regret is not true regret.**
   - The score jumps from 0.042 at regret 0 to 0.708 at 0.05.
   - **Claimed against true regret in the 0.05 cell.** The claimed regret per reply is 0.0056. The true regret from a 1M-node re-search is 0.065. The cell's own rank-1 / rank > 1 counts (5,743 / 2,839) weight the 140 / 360-reply samples.
   - **11.4 % of replies lose more than 0.2** of win fraction.
   - **The regret-0 cell is not error-free either:** true regret 0.011 per reply, with 2.5 % above 0.2.
   - So the handicap acts through real blunders, and the claimed-regret axis is a label, not a measure of strength given away.
4. **Nodes is not a usable lever at regret 0.** Over the same 240 positions, the bestmove's true regret stays between 0.023 and 0.031 per reply for every budget from 25 to 20,000 nodes, at MultiPV 2 and 40. Regret 0.05 gives 0.054 there.
5. **The controller simulation reproduces exactly.** `sim_curve.py` was re-run at the VS pin `4acb64300` and gives every row of the reviewer's `sim_curve.json` identically. Its `DifficultyPID` construction matches `build_stockfish_controller` in every regret-lever field: floors 192 / 192, regret in [0, 1], safety floor .50, emergency multiplier 0, stage end −1.

**What was not verifiable, and so is modelled, not measured:**

- The curve between regret 0 and 0.05 in the simulation: 0+ → .12, .005 → .24, .01 → .38, .02 → .50, .03 → .59. The reviewer describes it as "fitted on the band replay". The banked outputs give expected true regret per regret limit (band replay), not scores, and the author could not re-derive these score values from them.
- So **"the .50 point is near 0.02, with a slope of about 10 score per unit of regret" is a modelling assumption.** Measuring it is exactly what the fine grid is for.

**What the first attempt's rule would have done** with the seven cells (computed on the scratch copies): it fits the isotonic curve through 0 (.042) and 0.05 (.708) and interpolates linearly across the discontinuity, giving a start of 0.034 [0.032, 0.038].

### What stays as registered

Everything in stage 2 is unchanged except these items: the controller values, the node check, the meter-saturation flag and the file names below. That covers:

- the arm, the control, the rungs, the words and consequences, and the power table;
- the interim kill and the collect-time stop;
- the meter and its caveats, with the rate limit now 9 × 0.005;
- the pin `4acb64300`, the binary, the openings and the stage-1 collect command;
- the loop run `run_VS` (nets VS51–60) and the direct-match run `run_x_VS_VA`.

### Amended stage 1

*(Superseded by Amendment 2.)*

- **The fine grid at the same budget.** Seven new cells play at regret 0.005, 0.01, 0.015, 0.02, 0.025, 0.03 and 0.04: 192 games each, 5,000 nodes, MultiPV 40, seed 2026121010, the same openings, VA50's average, the pin `4acb64300`.
  - They are written to `run_VS2cal/regret-0.005` … `regret-0.040`.
  - The collect command is the first attempt's, except for the regret value.
- **No identity rerun.** No code changes:
  - the pin, the collect command and every flag but the regret value are those the first attempt sealed;
  - the amended files are a bash driver and launcher plus a standard-library rule file, none of which is on the loop path;
  - the pin-identity evidence (A1, under "Pin") is untouched by this amendment.
- **The first attempt's seven cells are kept as sealed observations.** They are never replayed, and they are referenced read-only by path (`run_VScal/regret-R/gen_0001/collect`) and by the sha256 of their `manifest.json`, `stockfish_opponent.json` and `games.jsonl` (`OLD_CELLS` in `vs10_rule2.py`).
  - The driver re-checks them under the corrected checks before anything plays (`old-check`); an edited cell is INVALID with nothing played.
  - **0.05 joins the fit.** The fit's grid is 0.005 … 0.04 plus 0.05.
  - **0.00 is reported and excluded from the fit.** Regret 0 plays the bestmove, which is another regime: any regret above 0 admits saturated ties. It still answers the owner's question: VA50 against unhandicapped 5,000-node MultiPV-40 Stockfish scores 0.042, Wilson [0.021, 0.080].
  - **0.10–0.80 are reported only.**
- **The start rule:** the .50 point of the weighted isotonic fit over the fit's grid, linear between grid points, rounded to 3 decimals. It is re-derived from every sealed cell before every use, as before. The flags are re-thought for the fine grid:
  - **No crossing at the low end.** If the fit at 0.005 is ≥ .50, the start is 0.005, flagged. If the fit there is also > 0.65, the flag is **"saturated at the grid's low end"**: the .50 point lies in (0, 0.005], inside the discontinuity at 0, and the meter was not usable as designed.
  - **No crossing at the high end.** If the fit at 0.05 is < .50, the start is 0.05, flagged; the controller may still raise regret. If the fit there is also < 0.35, the flag is **"saturated at the grid's high end"**.
  - **Non-monotone:** an earlier raw cell outscores a later one by more than 2 SE of the difference. Repeated raw crossings of .50 are also flagged.
  - **CONTROLLER STEP MIS-SIZED** (see "The controller values").
  - Flags are reported with the verdict. None stops the arm, except through the decision point below.

**Stub outcomes of the start rule** (synthetic cells; `run_VS2.sh` dry runs):

| Synthetic curve (fit's grid) | Fit | Start | Bootstrap 95 % | Flags |
|---|---|---|---|---|
| smooth: .198, .328, .432, .521, .578, .620, .682, .708 | the raw cells | **0.019** | [0.015, 0.022] | none |
| noisy: .198, .620, .302, .448, .578, .620, .682, .708 | .198, .457, .457, .457, .578, .620, .682, .708 | **0.022** | [0.017, 0.024] | raw cells cross .50 three times; non-monotone (.01 > .015 by 6.2 SE, .01 > .02 by 3.4 SE) |
| everything ≥ .70 | .698 … .750 | **0.005** | [0.005, 0.005] | no crossing at the low end; saturated at the low end |
| everything ≤ .30 | .036 … .302 | **0.05** | [0.05, 0.05] | no crossing at the high end; saturated at the high end |

### The decision point after stage 1 (registered)

*(Superseded by Amendment 2.)*

After the fine cells are checked and fitted and the MultiPV-6 diagnostic has run, the driver derives the decision from the verified `calibration.json` (`vs10_rule2.py stage1-decision`, after `cal-verify`). It **STOPS before stage 2 with exit 13** if either of these holds:

- the start rule reports **"saturated at the grid's low end"**;
- the **start is ≤ 0.010**.

The log line reads: "STOPPED: the .50 point is at or below 0.010 -- the meter would sit on the discontinuity; the coordinator decides (start …)".

- **Why.** The collect reviewer's sensitivity simulation (table below) shows the lever landing on regret 0, the other regime, in up to 40 % of generations when the .50 point is at or below 0.005. About 5 GPU-hours of stage 2 would then be spent on an unusable meter against an almost unhandicapped opponent.
- **What is kept.** Every stage-1 and diagnostic cell stays sealed. The diagnostic runs before the stop because the coordinator decides from it.
- **Exit 13 is not retryable.** A resume re-derives the decision from the sealed cells and stops again without replaying anything. It is the same code as the collect-time stop, so a wrapper treats it as terminal.
- **The other two CONTROLLER STEP MIS-SIZED conditions only flag**, and stage 2 runs: an adjacent rise above 0.25, or a mean slope below 8.
- **Rounding.** The start is rounded to 3 decimals, so the smallest start that continues is 0.011. The rule's comparison was also checked directly: 0.010 stops and 0.0101 does not.

### Corrected validity checks

Each old check tested the wrong thing. The evidence is in "The diagnosis". The new checks apply to every stage-1 cell, to every diagnostic cell (at MultiPV 6) and to every stage-2 generation (over its Stockfish receipts).

| First attempt's check | What it actually tested | Amended check | The seven sealed cells under it |
|---|---|---|---|
| regret 0: every reply rank 1 with zero realised regret | whether the bestmove happens to be the score maximum of mixed-depth MultiPV lines (bookkeeping) | **regret 0: single-eligible-move rate = 1.0**: every reply's eligible set is the UCI bestmove alone, which is the sealed trace of the regret-0 path. The draft's "fallback ≤ 0.2 %" line was redundant with the check on every cell and is replaced. No regret-0 cell is replayed. | 0.00: rate 1.000, pass (0.252, 0.222, 0.151, 0.085, 0.059, 0.050 at 0.05 … 0.80) |
| searched-node mean in [4,900, 5,100] | the share of one-legal-move replies and of lost positions, which grows with regret | **median** of the summary's histogram in [0.99, 1.02] × requested = [4,950, 5,100]; **mean over replies with more than one legal move** (receipts, `usable_pvs > 1`) ≥ 0.98 × requested = 4,900; **max** ≤ 1.1 × requested = 5,500; searched nodes recorded for every reply (histogram count = receipts' replies = the summary's moves) | all seven pass (median 5,002–5,003; mean 4,978.9–5,007.2; max 5,092–5,312) |

**Unchanged:** requested nodes all 5,000, fallback ≤ 0.2 % in every cell and generation, MultiPV, settings, checkpoint, openings and pin. The calibration cells now also check the sealed `games` output against its file, since the node check reads the receipts.

**On copies of the seven sealed cells:**

- `vs10_rule2.py old-check` (pinned digests plus the corrected checks) prints all seven "ok", exit 0.
- The installed `vs10_rule.py cal-check` fails exactly as `arms.log` says.

### The controller values

*(Superseded by Amendment 2: 0.04 / 1.0 / 0.02 on the MultiPV-6 curve.)*

`PID_MAX_STEP` = **0.005**, `PID_EMA_ALPHA` = **1.0**, `PID_EMERGENCY_EASE_STEP` = **0.0025**, as float literals in `vs10_rule2.py` and `launch_scratch_VS2.sh`. The launcher refuses unless its flags equal `vs10_rule2.py ctrl-values`, which prints "0.005 1.0 0.0025". The first attempt's 0.04 / 1.0 / 0.02 is superseded. What is **measured** is the jump from .042 to .708 across regret 0 → 0.05, so one 0.04 step can cross most of it. The "about 10× too coarse" sizing comes from the **modelled** curve below 0.05.

**CONTROLLER STEP MIS-SIZED (registered flag, computed from `calibration.json`).** It is reported with the verdict if any of these holds:

- the start is ≤ 0.010;
- the fit rises by more than 0.25 between two adjacent fit cells, so one 0.005 step can cross more than 25 points;
- (fit at 0.04 − fit at 0.005) / 0.035 < 8 per unit of regret, a shallow curve on which the step is too small for a growing net.

The flag never changes the step. Deriving the step from the measured slope was rejected: it would add an untested code path, and the slope between two adjacent 192-game cells has an SE near 10 per unit of regret. When the start is ≤ 0.010, the decision point stops the arm before stage 2. Otherwise the arm continues and the meter is read with this caveat.

**The re-derivation checks** in `valid` are generic in the three values:

- **EMA:** at α = 1, the end EMA equals the block's score, within 1e-12.
- **The emergency branch:** it moves regret up by exactly min(0.0025, 0.005) = 0.0025.
- **Every branch:** |realised step| ≤ 0.005.
- **The sample floors:** unchanged at 192 / 192 (B/2; built by the collector from the 384-game block, read back at the pin). Below the floor the check requires a hold.
- **The rate limits for the meter:** 9 × 0.005 = 0.045 over nine updates, and 9 × 0.0025 = 0.0225 by the emergency branch alone.

**METER SATURATION (registered flag).** From the first generation whose regret in force or end regret is ≤ 0.005, the meter is flagged **SATURATED** for that generation and every later one. 0.005 is the fine grid's low end; below it lies the discontinuity at 0, where the stage-1 curve no longer converts score to strength.

- The arm continues, and it is **not** a validity failure.
- `valid` and `meter` print it, and the driver logs it.
- An implied gain read at a regret outside the fit's grid says so; the curve is held at the grid's end.

**The collect reviewer's simulation**, copied from `sim_curve.json` and checked row by row against a re-run at the pin (identical). **Its conclusions hold on the modelled curve only**, including every "0 %" in the "At 0" column; the sensitivity table further down varies that curve.

- **Setup:** the real `DifficultyPID` with the collector's construction; 384 games per generation; 10 generations; 200 seeds; draws 0.6 × min(p, 1 − p).
- **The curve:** measured above 0.05; the modelled interpolation below it (see "The diagnosis"). Net growth shifts logit(p) by g × generation × ln 10 / 400.
- **The start:** a seven-cell calibration on the same curve, 192 games per cell, with a weighted logit-linear fit clipped to [0, 0.2]. That is not the registered isotonic rule.
  - With the fine cells, the start has mean 0.0227 and SD 0.0012.
  - With the first attempt's coarse cells, it has mean 0.0083 and SD 0.0093.
- **Score error** is 100 × mean |generation score − .50|, in points. **"> 10 pts"** is the share of generations more than 10 points off. **"At 0"** is the share of generations played at regret 0.

| Cells | max step / emergency | Score error at 0 / 10 / 30 Elo per generation | > 10 pts at 0 / 10 / 30 | At 0 (30 Elo) | Generation-9 regret, mean (0 / 10 / 30) |
|---|---|---|---|---:|---|
| fine | 0.0025 / 0.0025 | 2.17 / 4.69 / 15.51 | 0.0 / 2.45 / 72.5 % | 0 % | 0.0207 / 0.0141 / 0.0122 |
| fine | 0.005 / 0.005 | 2.25 / 3.17 / 7.73 | 0.05 / 0.65 / 30.3 % | 0 % | 0.0210 / 0.0117 / 0.0035 |
| **fine** | **0.005 / 0.0025 (registered)** | **2.18 / 3.15 / 7.71** | **0.05 / 0.55 / 30.2 %** | **0 %** | **0.0207 / 0.0117 / 0.0034** |
| fine | 0.01 / 0.01 | 2.64 / 4.20 / 7.89 | 0.8 / 6.6 / 25.5 % | 1.05 % | 0.0215 / 0.0124 / 0.0060 |
| fine | 0.01 / 0.005 | 2.42 / 3.75 / 6.64 | 0.1 / 4.15 / 20.65 % | 2.15 % | 0.0213 / 0.0109 / 0.0036 |
| fine | 0.02 / 0.01 | 3.00 / 6.61 / 12.66 | 3.4 / 12.0 / 52.95 % | 8.8 % | 0.0215 / 0.0114 / 0.0053 |
| fine | 0.04 / 0.02 (first attempt) | 5.21 / 10.04 / 18.55 | 10.15 / 36.6 / 82.35 % | 1.35 % | 0.0220 / 0.0193 / 0.0101 |
| coarse | 0.005 / 0.005 | 6.50 / 6.86 / 10.63 | 16.3 / 14.95 / 41.35 % | 3.85 % | 0.0208 / 0.0124 / 0.0049 |
| coarse | 0.04 / 0.02 (first attempt) | 8.12 / 8.15 / 12.20 | 27.55 / 25.4 / 44.6 % | 5.85 % | 0.0240 / 0.0130 / 0.0068 |

What the table says:

- **At 0 and 10 Elo per generation of growth,** 0.005 / 0.0025 is the best row. At 30 Elo per generation, 0.01 / 0.005 is better (6.64 points against 7.71).
- **At 30 Elo per generation, regret approaches the floor** (generation-9 mean 0.0034). That is the case the meter-saturation flag exists for.
- **The fine grid matters more than the step.** With the same 0.005 / 0.005, the coarse cells give 6.50 points at no growth, against 2.25 for the fine cells.

**Sensitivity to the unmeasured curve.** This is the design reviewer's simulation, copied from its comment on #1916 and checked row by row against it. It uses the real `DifficultyPID` at the pin with the collector's construction. The measured cells are kept, the curve below 0.05 is varied, and the start is an isotonic .50 point from eight 192-game cells. Values are the mean |score − .50| in points at 0 / 10 / 30 Elo of growth per generation:

| Curve below 0.05 | 0.0025 / 0.0025 | **0.005 / 0.0025** | 0.01 / 0.005 | 0.04 / 0.02 | Generations played at regret 0, registered values |
|---|---|---|---|---|---|
| the record's model (.50 at 0.02, slope ≈ 11) | 2.1 / 4.2 / 14.2 | **2.1 / 3.3 / 7.4** | 2.4 / 3.8 / 7.5 | 4.7 / 8.8 / 17.9 | 0 / 0 / 0 % |
| later and steeper (.50 at 0.035, slope ≈ 18) | 2.2 / 3.5 / 12.1 | **2.3 / 3.3 / 7.0** | 2.9 / 4.7 / 5.3 | 5.0 / 7.5 / 14.4 | 0 / 0 / 0 % |
| half the slope (.50 at 0.03, slope ≈ 6) | 2.0 / 5.2 / 16.0 | **2.1 / 4.2 / 14.4** | 2.2 / 3.3 / 13.6 | 3.8 / 6.1 / 18.3 | 0 / 0 / 0 % |
| flat (.50 at 0.012, slope ≈ 4) | 2.0 / 5.7 / 16.7 | **2.0 / 7.3 / 17.6** | 2.0 / 10.9 / 20.3 | 4.5 / 10.8 / 21.1 | 0 / 7 / 17 % |
| cliff at the bottom (.50 at 0.005) | 2.2 / 3.4 / 13.7 | **2.4 / 5.5 / 16.4** | 3.7 / 8.8 / 19.3 | 6.7 / 12.9 / 22.1 | 0 / 2 / 25 % |
| cliff at the bottom (.50 at 0.0025) | 4.3 / 8.3 / 17.8 | **6.1 / 20.0 / 26.1** | 12.2 / 17.6 / 26.7 | 14.5 / 18.7 / 25.9 | 5 / 35 / 40 % |

- **0.005 / 0.0025 is within about a point of the best choice** wherever the .50 point sits well inside the grid. The first attempt's 0.04 / 0.02 is never best.
- **It is the wrong size in two cases:** a .50 point at or below 0.005, where the lever lands on regret 0 in up to 40 % of generations (the decision point stops there), and a shallow curve with a growing net (flagged as CONTROLLER STEP MIS-SIZED).

**Confound, stated now.**

- The handicap acts through real blunders: about 11 % of replies at regret 0.05 lose more than 0.2 of win fraction.
- The claimed-regret axis is not true regret: 0.0056 claimed against 0.065 true per reply at 0.05.
- So the curve, the controller's lever and the meter all live on a label that depends on Stockfish's shallow MultiPV lines at this budget. They are internally consistent (same budget, same binary), but a regret value here is not comparable to the production PID's regret or to any other budget.
- The controller simulation's curve below 0.05 is modelled until stage 1 measures it.

### Reported-only diagnostic: MultiPV 6

*(Superseded by Amendment 2.)*

**What runs.** After the registered grid, inside stage 1, the same all-Stockfish calibration plays at **MultiPV 6** (5,000 nodes) at regret 0, 0.01, 0.02, 0.05, 0.10 and 0.20. That is 192 games per cell, about 10 GPU-minutes. It goes in its own directory, `run_VS2diag/regret-R`.

**Its checks** are those of a stage-1 cell at MultiPV 6. An INVALID diagnostic cell is logged and is never a stop.

**Its table** (`diagnostic.json`) prints each cell beside the MultiPV-40 cell at the same regret.

**It never feeds the start rule.** It is enforced three ways:

- `calibrate` refuses a fit cell whose sealed MultiPV is not 40;
- the cell check requires MultiPV 40;
- the settings check requires `sf_opponent_multipv` 40.

**The flag path accepts it at the pin.** At `4acb64300`, `parser()`, `collect_settings()` and `validate_settings()` (against the pinned binary) accept the calibration collect command at MultiPV 6 for regret 0, 0.01 and 0.2, and at MultiPV 40 for 0.005 and 0.04. Each realises the regret and MultiPV given, with nodes 5,000, the controller off, `no_train_rows` on and one-in 1. The collector's own bound is MultiPV ≥ 2.

### Apparatus for Amendment 1 (new files under new names; not installed)

The first attempt's files stay in the bank unchanged. Their run directories `run_VScal` and `run_VSnext` are not written by Amendment 1: the cells are read only from `run_VScal`.

| New file | Copied from | Changes |
|---|---|---|
| `run_VS2.sh` | `run_VS.sh` (`66f0f8d5…`) | stage 1 as above: `old-check` first, the fine cells into `run_VS2cal`, `cal-check`, `calibrate`, the diagnostic into `run_VS2diag`, `cal-verify`, the decision point (`stage1-decision`, exit 13), `start`; cells in `run_VS2next`; log prefix `VS2:`, pid file `arms_VS2.pid`, `launch_VS2.out`; checks `check_VS2_ready.sh`'s hash |
| `check_VS2_ready.sh` | `check_VS_ready.sh` (`0260892c…`) | pins the three new files below; the VF condition is removed; nothing about any other run except "not running" |
| `launch_scratch_VS2.sh` | `launch_scratch_VS.sh` (`3824949e…`) | controller 0.005 / 1.0 / 0.0025; `vs10_rule2.py` for `ctrl-values` and `start`; `prepare_run_VS2.sh` in messages |
| `prepare_run_VS2.sh` | `prepare_run_VS.sh` (`65bbce72…`) | `vs10_rule2.py ready`; the record note; the same `run_VS` from the same sources |
| `vs10_rule2.py` | `vs10_rule.py` (`c2f2127a…`) | the fine grid, `OLD_CELLS`, the corrected checks, the flags, the controller values, the saturation flag, CONTROLLER STEP MIS-SIZED, `stage1-decision`, the regret-0 eligible-set check, the diagnostic (`diag-plan`, `diag-check`, `diag`), `old-check` |

The readiness check pins the launcher, the prepare script and the rule file; the driver checks the readiness check's hash at start; the driver's own hash is recorded here. The bank holds none of these files until the coordinator installs them after review. The design review's FIX round (decision point, regret-0 eligible-set check, CONTROLLER STEP MIS-SIZED) re-stamped `run_VS2.sh`, `check_VS2_ready.sh` and `vs10_rule2.py`; the launcher and the prepare script are unchanged.

| File | sha256 |
|---|---|
| `run_VS2.sh` | `0bf591d1a4907b8742d59f43fc6540d021062feddf07955d21287b32a532c040` |
| `check_VS2_ready.sh` | `f7cbdafe183ecea08a07276004c3ca88f6bda49d74030e3125151ca75c4c3721` (`REC_PR` 1916) |
| `launch_scratch_VS2.sh` | `df8973d296348dbbee5b96b6822de51ac64e88f4b6e788bc8e0f0b0c5220d548` |
| `prepare_run_VS2.sh` | `8dfa9ceb9ccab72db9a6564836fa1de807e225352abed2ca4a6f79edb4693b3d` |
| `vs10_rule2.py` | `5d9c83ddf8adbf1479c5a2aedea45b7a6a9f2f65168e2ab74009346b92bffbc0` |

**What `check_VS2_ready.sh` requires:**

- the fork has finished: "VA next: finished", `arms_VAnext.pid` not live, `run_VAnext/rule.json` readable;
- VA60 is sealed: run_VA generation 60's train manifest seals `model_avg`, and the driver hashes the file and re-checks the control cells;
- this amendment's PR is merged;
- the pinned files and worktrees are as before, with the new hashes;
- no STOP_ALL;
- **no other bank stage alive by `/proc`:** no live `run_*/launcher.pid` except `run_VS` / `run_x_VS_VA`, no live `arms_*.pid` except `arms_VS2.pid`, and no live process running any bank script.

It does **not** require "VF: finished". It has no condition about the depth run either, beyond that run not being alive.

**The waiter condition (for the coordinator).** *(Superseded by Amendment 2.)*

1. Wait until the depth run (DEQ) is over by `/proc` alone: its queue wrapper process and `arms_DEQ.pid` are both gone. The wrapper matters because it may retry the driver after a 10-minute sleep, during which `arms_DEQ.pid` is absent.
2. Then require DEQ's terminal line ("DEQ: finished", or a terminal line the coordinator accepts).
3. Then this PR merged and the five files installed with the hashes above.
4. Then start `run_VS2.sh` by absolute path from a wrapper outside the bank. Retry on exit 1, 3 or 8; stop on 0, 9, 12 or 13. Exit 13 is either the collect-time stop or the decision point after stage 1; neither is retryable, and the log line names which one fired.

**While DEQ is alive, run no bank script at all, including `check_VS2_ready.sh`.** DEQ's own readiness check counts any live bank-script process, and it would stop DEQ.

**Cost.**

- **Stage 1:** about 25 min of GPU queue. That is 7 fine cells plus 6 diagnostic cells at about 1–1.5 min each (the first attempt's cells took 30–82 s), plus gates.
- **Stage 2:** as registered.

### Checks run for Amendment 1 (CPU only, ≤ 2 cores, nice 19)

**The diagnosis.**

- `verify_diag.py` was run on the banked outputs (above).
- `sim_curve.py` was re-run at the pin and is identical.
- The installed rule's `cal-check` on copies of the seven cells reproduces the logged failures; `vs10_rule2.py old-check` passes all seven.

**At the pin `4acb64300`.**

- The amended loop argument list (132 items, a stand-in start of 0.019) parses and validates.
- `build_stockfish_controller` builds step cap 0.005, alpha 1.0, emergency 0.0025 (multiplier 0), safety floor .50, floors 192 / 192, tighten gain 1, crash ease off, regret in [0, 1].
- `check_run_config` on a copy of `run_VA`'s `run_config.json` (three changes) appends one change, and the four changes equal `vs10_rule2.py`'s expectation exactly (`expected_change(0.019)`).
- The calibration and diagnostic collect commands validate (above).

**Driver dry runs** use stub banks copied from the finished after-extension-3 stub bank. The first attempt's seven cells are faked into `run_VScal` and their digests written into the stub's copy of `vs10_rule2.py`; nothing else in it changes. The real `run_VS2.sh`, `vs10_rule2.py`, `va_next_rule.py` and `anchor_rule.check` run; the collect, loop, prepare and match are stubbed. The stub's per-reply nodes reproduce the first attempt's shape: 2 % one-legal-move replies at 490 nodes and 1.5 % lost positions at 4,400. Every scenario met its registered expectation:

| Scenario | Result |
|---|---|
| Everything valid | 7 + 7 cells valid; start 0.019 [0.015, 0.022]; diagnostic tabled; VS51–60 valid; the controller steps 0.002 per generation; METER SATURATED from generation 57; the arm continues to its word (HARM AT ONE DEPTH in the stub) |
| 6 % one-legal-move replies in every new cell (the first attempt's rule fails these: mean about 4,720) / the same in every VS generation | **valid**, same start |
| A rank-2 reply in the regret-0 cell | **valid** |
| Single-eligible-move rate 0.99 in the first attempt's regret-0 cell | **INVALID, exit 12, nothing played** |
| The same in the regret-0 diagnostic cell | logged INVALID (reported); stage 2 runs from the same start |
| Median 4,900 / 30 % of multi-move replies at 4,500 / one reply at 5,600 / one receipt missing (a new cell; and the first two in a VS generation) | each **INVALID, exit 12**, naming the one failing node check |
| Fallback 0.3 % in the regret-0 cell of the first attempt | **INVALID, exit 12, nothing played** |
| The first attempt's 0.05 cell edited **and resealed** after pinning | **INVALID, exit 12, nothing played** (pinned digests) |
| A MultiPV-6 cell sealed where the fit's 0.01 cell belongs | **INVALID, exit 12** (MultiPV and settings) |
| `calibrate` on that bank | **refused**: "sealed MultiPV 6 is not 40: refused by the fit" |
| A diagnostic cell with fallback 1 % | logged INVALID (reported); stage 2 runs from the same start |
| Hand-written `run_VS2cal/calibration.json` | **INVALID, exit 12** |
| Wrong checkpoint / unregistered `topk` / a cell with no scored game | each **INVALID, exit 12** |
| Low-end, high-end and noisy curves | the start and flags in the table above; the low-end saturated curve now **STOPS, exit 13** at the decision point, after all six diagnostic cells |
| A curve whose .50 point is exactly 0.010 | start 0.01; CONTROLLER STEP MIS-SIZED (start); **STOPPED, exit 13**, after the diagnostic; no `run_VS` |
| A curve whose .50 point rounds to 0.011 | start 0.011; no flag; "stage-1 decision: continue"; stage 2 runs |
| A start of 0.0101 (direct call of the decision function; the driver rounds to 3 decimals) | continue; 0.010 stops |
| A fit rise of 0.297 between 0.005 and 0.01 (start 0.012) / a shallow curve, slope 5.06 (start 0.022) | CONTROLLER STEP MIS-SIZED flagged; "continue"; stage 2 runs to its word |
| Resume (driver rerun, nothing rebuilt) after each of the two stops | **STOPPED, exit 13** again; collects 20 before and 20 after; the cell and diagnostic trees byte-identical; no `run_VS` |
| Emergency branch (150 losses) | valid; regret 0.019 → 0.0215 (up 0.0025) |
| The controller ran emergency 0.02 or 0.01, or alpha 0.5, or stepped 0.04, under a correct seal; a seal of `regret_max_step` 0.04; the settings key at 0.04 | each **INVALID, exit 12** |
| A slower controller (0.001 per generation) | valid; no saturation flag |
| VS51 collect 600 s | **STOPPED, exit 13** |

**Code mutants of `vs10_rule2.py`** (applied to the stub copy; each must turn an expectation above into a failure):

- **Detected:**
  - the first attempt's node rule restored (exit 12 on the 6 %-single scenario);
  - the pinned-digest check dropped (the edited cell runs to the end);
  - regret 0 added to the fit (the fit line changes);
  - the saturation threshold disabled (no flag);
  - the first attempt's regret-0 rank check restored (exit 12 on a rank-2 reply);
  - the controller values reverted to 0.04 (every generation INVALID);
  - all three MultiPV guards dropped (the MultiPV-6 cell is accepted, exit 0);
  - the fit's refusal alone dropped (`calibrate` then accepts the MultiPV-6 cell);
  - the regret-0 check reverted to the draft's fallback line (the 0.99 eligible-set cell runs, exit 0);
  - the decision point disabled, or `<=` → `<` (the 0.010 curve runs stage 2, exit 0);
  - each CONTROLLER STEP MIS-SIZED condition disabled (start, rise, slope: the flag is absent in its scenario).
- **Driver mutants, detected:** the stop logged without exiting (stage 2 runs, exit 0); the decision point moved before the diagnostic (exit 13 with no diagnostic cells); a decision taken once and remembered by a marker file (the resume runs stage 2: 39 more collects, exit 0).
- **Not detected, disclosed:**
  - dropping the cell check's MultiPV line together with the fit's refusal. The settings check still refuses the cell (exit 12), so the guard is layered and the behaviour is unchanged.
  - dropping the saturation clause from the decision point. It is equivalent: "saturated at the grid's low end" is raised only when there is no crossing at the low end, and then the start is 0.005, which the start clause already stops. The clause is kept because it is the registered wording.

**Readiness** (`check_VS2_ready.sh` filled as a stub, on a stub bank, with the real VS pin worktree and a faked merge test). It reports **READY**:

- with no VF line;
- with a "VF: STOPPED" line;
- with a live `arms_VS2.pid`.

It reports **NOT READY** in each of these cases:

- a live `arms_DEQ.pid`;
- a live `arms_VS.pid`;
- a live `run_DEQ/launcher.pid`;
- a live process running a bank script;
- no "VA next: finished";
- VA60 unsealed;
- the PR unmerged;
- an edited rule file;
- an unfilled PR number;
- STOP_ALL.

**Refusals on the registered bank.** `run_VS2.sh` with a dry-run override set exits 9 ("override set while the bank is the registered bank"), and without the registered `check_VS2_ready.sh` it exits 9 ("not the registered file"). Each refusal comes before any write, and the bank's top-level listing was unchanged.

One dry-run scenario hit the second refusal by accident: the harness was edited while it ran, and that scenario's driver started without its stub-bank override. It refused at its first check; nothing was written, and the bank listing confirms it. The scenario was rerun.

**Bank writes by this amendment:** the new directory `analysis_vs10_stage1_diagnosis_20261211/` only, written by copy and then made read-only. The top-level listing before and after differs by that directory alone. `SHA256SUMS` covers 32 files; the sha256 of `SHA256SUMS` itself is `fa2ec0e678d1bd6fd5a5dc740e4026309cc15270014d48b6ec164dd25751d9b4`.

### Confounds added by Amendment 1

- **The claimed-regret axis is a label, not true regret.** The handicap acts through real blunders (see "The controller values").
- **The harm screen is about that opponent.** VS's one game in ten, whose DeepFin rows are trained on, is played against a Stockfish that blunders: about 11 % of its replies at regret 0.05 lose more than 0.2. So a HARM, HARM AT ONE DEPTH, HELPS or NO EVIDENCE OF HARM reading is about training on games against that opponent at this budget, not against a uniformly weakened or a stronger Stockfish.
- **Limits of the corrected node checks** (from the design review):
  - A cell in which 4 % of the multi-move replies searched 3,000 nodes passes (multi-move mean about 4,920). The threshold has to tolerate the real lost-position replies (1.2–3.8 % of replies, down to 1,375 nodes), so a shortfall that small on ordinary positions is not distinguishable. At 8 % the cell fails.
  - "No crossing at the high end" cannot fire on the real bank, because the sealed 0.05 cell scores .708.
- **A two-session calibration.** The fit joins seven new cells to one cell (0.05) sealed in the first attempt. That cell has the same pin, binary, openings, seed and checkpoint. Box load may differ between sessions, but the budget is node-limited.
- **The controller dynamics come from a simulation on a modelled curve below 0.05.** If stage 1 measures a different slope, the step is mis-sized in proportion to it. That case is flagged as CONTROLLER STEP MIS-SIZED, and the decision point stops the arm when the start is ≤ 0.010.

## Amendment 2 (2026-12-11)

**Status.** Amendment 1 STOPPED with exit 13 at its registered decision point after stage 1. Nothing was trained and `run_VS` was never built. This amendment registers four things:

1. a **meter-validation stage** on sealed nets, first and on its own;
2. stage 1 at **MultiPV 6**;
3. stage 2 at MultiPV 6 with the controller 0.04 / 1.0 / 0.02 and an **out-of-range stop**;
4. a reported-only **mechanism reading** for the HARM hypothesis.

**It launches nothing.** The registered text above stays as written. Where this amendment replaces a part, that part is marked "superseded by Amendment 2".

**Review round (2026-12-11, before any launch).** The non-author review of #1923 asked for FIX on two points, and the coordinator decided both. Everything below already carries the result:

- **The meter allocation is amended.** VA50 now plays a second-seed pair, and its score pools Amendment 1's two sealed 192-game cells. VA60 is reported only, never in M. Power at the two deciding cells goes from 0.70 to 0.89.
- **The driver's resume test** is now the launcher's `gen N done:` line, not `vs_prev` DONE alone.
- **Record additions:**
  - what METER DOES NOT TRACK means and the options after it;
  - the range stop's sensitivity off the fitted curve;
  - the value-bias noise floor (VF60 − VA60);
  - the decision to keep training on the Stockfish games' rows.

### What stopped

The Amendment 1 driver started at 10:16 on 2026-12-11 with the installed apparatus:

1. It validated the 40 sealed control cells and the first attempt's seven cells under the corrected checks (all "ok").
2. It sealed the seven fine cells between 10:16 and 10:33. All seven passed the corrected checks.
3. The registered rule fitted the start at **0.005**, with the flag "no crossing at the low end".
4. It played the six MultiPV-6 diagnostic cells between 10:33 and 10:46. All six passed.
5. `cal-verify` re-derived `calibration.json` exactly.
6. At 10:45:45 the decision point logged: "STOPPED: the .50 point is at or below 0.010 -- the meter would sit on the discontinuity; the coordinator decides (start 0.005; every stage-1 and diagnostic cell is sealed and kept)".

The stop fired on the start clause. It was not the saturation clause: the fit at 0.005 is .505, which is below .65.

**The MultiPV-40 calibration** (`run_VS2cal`; 0.05 and the reported cells from `run_VScal`). VA50's average, 192 games per cell, 5,000 nodes.

| Regret | Source | Score | SE | Wilson 95 % | Isotonic fit | Mean claimed regret |
|---:|---|---:|---:|---|---:|---:|
| 0.000 | `run_VScal` (reported) | 0.042 | 0.013 | [0.021, 0.080] | — | 0.0001 |
| 0.005 | `run_VS2cal` | 0.505 | 0.034 | [0.435, 0.575] | 0.505 | 0.0004 |
| 0.010 | `run_VS2cal` | 0.573 | 0.032 | [0.502, 0.641] | 0.573 | 0.0009 |
| 0.015 | `run_VS2cal` | 0.641 | 0.032 | [0.571, 0.705] | 0.600 | 0.0014 |
| 0.020 | `run_VS2cal` | 0.560 | 0.032 | [0.489, 0.628] | 0.600 | 0.0018 |
| 0.025 | `run_VS2cal` | 0.612 | 0.032 | [0.541, 0.678] | 0.612 | 0.0022 |
| 0.030 | `run_VS2cal` | 0.654 | 0.031 | [0.584, 0.717] | 0.651 | 0.0029 |
| 0.040 | `run_VS2cal` | 0.649 | 0.031 | [0.579, 0.713] | 0.651 | 0.0040 |
| 0.050 | `run_VScal` | 0.708 | 0.030 | [0.640, 0.768] | 0.708 | 0.0053 |
| 0.100 | `run_VScal` (reported) | 0.737 | 0.030 | [0.670, 0.794] | — | 0.0113 |
| 0.200 | `run_VScal` (reported) | 0.930 | 0.017 | [0.884, 0.958] | — | 0.0258 |

The flags were "no crossing" (the fit is ≥ .50 already at 0.005) and CONTROLLER STEP MIS-SIZED (the start is ≤ 0.010; the slope is 4.18 < 8 per unit). The bootstrap interval for the start was [0.005, 0.008].

**The MultiPV-6 diagnostic** (`run_VS2diag`). The same collect at MultiPV 6, 192 games per cell.

| Regret | Score | SE | Wilson 95 % | Unresolved | Mean rank | Single-eligible-move rate | MultiPV 40 at this regret |
|---:|---:|---:|---|---:|---:|---:|---:|
| 0.00 | 0.003 | 0.003 | [0.000, 0.024] | 0 | 1.02 | 1.000 | 0.042 |
| 0.01 | 0.258 | 0.029 | [0.201, 0.324] | 0 | 1.36 | 0.256 | 0.573 |
| 0.02 | 0.227 | 0.027 | [0.173, 0.291] | 0 | 1.42 | 0.248 | 0.560 |
| 0.05 | 0.298 | 0.031 | [0.238, 0.367] | 1 | 1.53 | 0.213 | 0.708 |
| 0.10 | 0.411 | 0.033 | [0.344, 0.482] | 0 | 1.63 | 0.187 | 0.737 |
| 0.20 | 0.505 | 0.033 | [0.435, 0.575] | 1 | 1.75 | 0.153 | 0.930 |

### The diagnosis: what the MultiPV-6 lever is

A replay with the registered binary and the production Syzygy pair is banked by copy with `SHA256SUMS` in the new bank directory `analysis_vs10_amendment1_stop_20261211/` (16 files). It took 200 random replies from each MultiPV-6 cell at regret 0, 0.01, 0.05 and 0.20, re-searched each as the collector does, and gave each candidate a 500,000-node reference. All 800 replies reproduced their sealed node count and their sealed eligible-move count.

**Why MultiPV 40 failed.** At 5,000 nodes and MultiPV 40, each line completes only depth 1–3. Any regret above 0 admits every move tied at a saturated top score (win fraction ≥ 0.99). So the fine grid sits on a plateau (.505–.708 from 0.005 to 0.05), with the whole cliff between 0 and 0.005.

**Depth at MultiPV 6.** Lines reach depth 5–7 (mean minimum / maximum about 5.5 / 6.3). Rows still mix depths in 71–78 % of replies.

**Per-reply handicap.** "Blunder" means a true regret above 0.2. The intervals are bootstrapped over games.

| Regret | Played ≠ bestmove | Claimed regret per reply | True regret per reply | Blunders |
|---:|---:|---:|---|---|
| 0 | 0 % | 0.0024 (bookkeeping) | 0.0075 [0.003, 0.014] | 0.5 % |
| 0.01 | 58.5 % | 0.0006 | 0.030 [0.015, 0.048] | 7.0 % [3.6, 10.8] |
| 0.05 | 63 % | 0.0036 | 0.051 [0.030, 0.074] | 8.0 % |
| 0.20 | 70 % | 0.0195 | 0.057 [0.037, 0.080] | 12.0 % [7.7, 16.9] |

- **The claimed regret understates the true regret** by 3× to 50×.
- **The 0 → 0.01 jump is mostly saturated ties again.** At 0.01, of the replies that were not the bestmove:
  - 63 % were ties at a saturated top (true regret 0.010, 3 % blunders);
  - 32 % were picks below the top inside the band (true 0.050, 8 % blunders);
  - 5 % were unsaturated ties.
  85 % of the 0.01 replies come in positions Stockfish is winning. Games lengthen from 87 to 146 plies because Stockfish stops converting.
- **From 0.05 to 0.20 the dial is real and continuous.** The cells rise by about 8 SE over the range. 0.01–0.05 is flat at about .23–.30.
- **Fit.** A logit-linear fit to the 0.05, 0.10 and 0.20 cells gives about 950 Elo per unit of regret, with the .50 point at r ≈ 0.19 and dp/dr ≈ 1.37 there.
- **Headroom on the hard side** (the net improving): about 131 Elo before the .50 point reaches 0.05. The flat region then runs to about 183 Elo, and the cliff at 0 follows.
- **Headroom on the easy side** above 0.20 is not measured. The band saturates at 6 lines (mean eligible moves 4.4 of 5.8 at 0.20). The new cells at 0.25–0.40 measure it.

**The other levers do not work for this run:**

- **Nodes is not usable now.** MultiPV 6 at 5,000 nodes and regret 0 scores 0.003. Fewer nodes only reach the depth MultiPV 40 already has.
- **Mixing, or a tie-aware band score (issue #1914), needs engine code.** Neither is in this amendment.

**Validity checks the pin's receipts support.** All pass on every sealed MultiPV-6 cell (`checks.txt` in the analysis directory):

- bestmove fallback 0;
- every reply's claimed regret ≤ the limit (0 violations above regret 0);
- eligible moves ≤ usable lines;
- the searched-node median in [0.99, 1.02] × requested (5,002–5,003);
- the mean over replies with more than one legal move ≥ 0.98 × requested (4,996–5,003);
- the max ≤ 1.1 × requested.

At regret 0, 107 of 6,958 replies log a claimed regret above 0. That is the mixed-depth bookkeeping of the bestmove path, so the regret check is not applied at regret 0.

### What is superseded by Amendment 2

| Superseded | By |
|---|---|
| Amendment 1's stage 1 (the fine MultiPV-40 grid, its start rule's low-end flags) | stage 1 at MultiPV 6 (below) |
| Amendment 1's decision point (start ≤ 0.010) | the decision point below (METER DOES NOT TRACK, or the .50 point below 0.05) |
| Controller 0.005 / 1.0 / 0.0025 (Amendment 1) and 0.04 / 1.0 / 0.02's first registration | 0.04 / 1.0 / 0.02 on the MultiPV-6 curve (below) |
| `sf_opponent_multipv` 40 in stage 2 | 6 |
| METER SATURATED (regret ≤ 0.005) | the out-of-range stop (below 0.05) and the above-range flag (above 0.40) |
| CONTROLLER STEP MIS-SIZED's three conditions | two conditions on the MultiPV-6 grid (below) |
| The loop `run_VS`, the cells `run_VS2next`, the direct match `run_x_VS_VA` | `run_VS3`, `run_VS3next`, `run_x_VS3_VA` |
| Amendment 1's files and waiter | Amendment 2's files and waiter (below) |
| Amendment 2's first meter allocation (8 cells; VA50 replayed at 384 only; VA60 played as a tested net) and its power table (SE 14.5) | the amended allocation (review round): VA50 at two seeds pooled with Amendment 1's sealed cells, VA60 reported only, SE 11.2 |
| the first registration's value-bias arrow "both above 0: the mechanism's prediction holds" | the reading beside its noise floor VF60 − VA60, no arrow |
| Amendment 1's reported-only diagnostic | it became stage 1's data (three of its cells join the fit) |

### What stays as registered

Everything in stage 2 except the opponent's settings:

- the arm: VS51–60 from VA50, one game in ten, DeepFin's rows from the Stockfish games **trained**;
- the control VA51–60 and the rungs;
- the words, their consequences and the power table;
- the interim kill and the collect-time stop;
- the validity checks, including Amendment 1's corrected node checks;
- the meter (reported only) and its caveats;
- the pin `4acb64300`, the binary and the calibration openings.

A meter-only run (`--sf-opponent-no-train-rows`) stays the registered next candidate if the arm reads HARM, HARM AT ONE DEPTH or KILLED.

**Training on the Stockfish games' rows was decided again here.** The author recommended a meter-only first run, because outcomes against an opponent that throws away won positions could inflate the value targets. The coordinator decided to keep training on the rows. That concern is now the registered HARM hypothesis, with its mechanism reading below. The meter-only run is the fallback, reached through HARM, HARM AT ONE DEPTH or KILLED.

Note what this means for a modest real cost. NO EVIDENCE OF HARM keeps the rows, and at 800 pairs per depth a true −20 at both depths is "not adopted" with probability 0.61. So the most likely outcome of a 10–20 Elo cost is that the rows stay.

### The meter-validation stage (new; runs first)

**Question (registered).** Does the handicapped-Stockfish score move with net strength, in the direction and at roughly the size the outside ladder implies? This answers the owner's "independent progress meter" question with no training confound and no controller. It also says whether the in-loop meter is worth reading at all.

**Nets.** Four sealed nets whose outside-ladder differences are already measured. The rule file pins each one's `model_avg` sha256 (`METER_NETS`). The driver refuses (exit 9, nothing played) unless the train manifest and the file itself both still give the pinned value. It re-checks this on every pass.

| Net | Run, generation | `model_avg` sha256 | Outside, against VA50: 100 sims vs e1750 | 256 sims vs e2050 |
|---|---|---|---|---|
| VA50 | `run_VA` 50 | `be6a165c…` | — | — |
| VA60 | `run_VA` 60 | `9f645786…` | +19.3 [−5.0, +43.6] | +37.3 [+13.3, +61.2] |
| VA67 | `run_VA` 67 | `9d714c43…` | +36.2 [+12.8, +59.6] | +81.8 [+58.8, +104.9] |
| VD60 | `run_VD` 60 | `90136509…` | +35.7 [+11.9, +59.6] | +84.9 [+61.3, +108.5] |

The VA67 and VD60 rows are the depth-at-equal-cost verdict's "added" rows on VA50's extension-3 cells (pairs [0, 800)). The VA60 row is from the after-extension-3 record.

**Cells: the amended allocation (review of #1923, the coordinator's decision).** The first registration gave every net two 384-game cells. The non-author review showed that VA50 carries two thirds of Var(M) while VA60 carries none of it. The allocation below replaces that registration and keeps VA60 as a reported reading. Every played cell is the all-Stockfish calibration collect of stage 1 with these settings:

- MultiPV 6, 5,000 nodes;
- **384 games per cell**, the 2,980 calibration openings;
- zero rows;
- the VS pin, VA's collect search.

| Cell (`run_VS3meter/…`) | Net | Regret | Seed | Role |
|---|---|---|---|---|
| `VA50/regret-0.100`, `-0.200` | VA50 | 0.10, 0.20 | A: 2026121110, 2026121120 | pooled into VA50 |
| `VA50-seedB/regret-0.100`, `-0.200` | VA50 | 0.10, 0.20 | B: 2026121111, 2026121121 | pooled into VA50 |
| `run_VS2diag/regret-0.100`, `-0.200` (Amendment 1's, **not played**) | VA50 | 0.10, 0.20 | 2026121010 | pooled into VA50; read only, by path and pinned digests |
| `VA67/…`, `VD60/…` | VA67, VD60 | 0.10, 0.20 | A | in M |
| `VA60/…` | VA60 | 0.10, 0.20 | A | **reported only** (the ordering reading; never in M) |

That is 10 played cells and two sealed ones.

- **Within a regret, every net's seed-A cell plays the same 384 openings in the same seats.** The dole is seeded and does not depend on the checkpoint: Amendment 1's six diagnostic cells, one seed, have identical opening ids game for game.
- **VA50's three cells at a regret are three independent opening samples.** The driver checks this from the seeds sealed in their manifests; equal seeds are INVALID.
- **The reviewer measured the same-opening correlation** on the sealed cells: about 0.05 at MultiPV 6. Pairing therefore buys under 5 % of the SE, and pooling VA50's samples costs nothing that the unpaired estimator would use.

**Amendment 1's two VA50 cells are pooled, not replaced.** They have the same collect, pin, binary, checkpoint and openings set at another seed. They are read only, by path and by the pinned digests of `OLD_CELLS`.

- `meter-old-check` re-checks them before any meter cell plays, and `meter-check` re-checks them with the cells. A missing or altered cell is INVALID with exit 12, and nothing is played.
- This reverses the first registration's "replay, not top up" for VA50. A composite VA50 does no harm to an unpaired estimator, and the extra 192 games per regret are free.

**Each played cell's validity** (any failure: INVALID, exit 12; cells kept):

- the stage-1 cell checks at MultiPV 6 (below), with 384 games, 192 per colour;
- the cell's seed;
- the checkpoint is the named net's pinned `model_avg`.

The two pooled cells pass the same checks at 192 games and their own seed, and must also match their pinned digests.

**The estimator (registered).**

- **The pooling rule for VA50** at each regret (`pool_cells`). Let cell k have n_k scored games, score s_k (draws as half points) and its own game-level SE se_k. Then:
  - N = Σ n_k;
  - the pooled score is Σ n_k s_k / N, so every game counts once;
  - its SE is √(Σ (n_k se_k)²) / N, because the samples are independent.
- **Conversion to Elo.** Each pooled VA50 score and each single cell of VA60, VA67 and VD60 is converted to logistic Elo. The SE is carried through the delta method. Unresolved games are excluded.
- **A net's meter Elo** is the mean over its two regrets.
- **M = mean(meter Elo of VA67, VD60) − meter Elo of VA50**, with SE √((SE₆₇² + SE_D60²)/4 + SE₅₀²). VA60 never enters M.
- **The SE treats the nets as unpaired.** That is conservative, but by under 5 % (see the correlation above). The paired-by-game difference on the seed-A cells is reported beside it.
- **The outside step it is read against:** E100 = mean(+36.2, +35.7) = **+35.95** at 100 sims; E256 = +83.35 at 256 sims (reported beside).
- The collect agent plays 100/16 sims with root noise, so the 100-sim step is the bar. The bar stays there (the coordinator's decision).

**Words.** The first that holds is the word:

1. **METER TRACKS:** LB95(M) > 0. The meter shows the strong nets above VA50.
2. **METER DOES NOT TRACK:** UB95(M) < E100. The meter excludes even the 100-sim outside step.
3. **NOT RESOLVED:** anything else.

The first two cannot both hold while SE(M) > E100 / (2 × 1.96) = 9.2. The planned SE is about 11.2.

**What METER DOES NOT TRACK means here.** At SE 11.2 the word can fire only when the observed M is below E100 − 1.96 × 11.2 ≈ **+14**, under 40 % of the outside step.

- Such a meter would be compressed that far. By this record's own simulation, the in-loop regret slope then resolves about +50–60 Elo over ten generations at 2σ. So the meter could not show VA's +19 to +37 per ten generations at all.
- **A false stop does have a real chance.** The collect agent plays three quarters of its moves at 16 sims, and this line's outside steps grow with depth (+36 at 100 sims, +83 at 256). A good meter could therefore read a true step of half the 100-sim step. At a true +18 the word fires with probability about 0.36.
- **Such a false stop ends an arm whose meter would not have been readable** in the loop anyway.
- No bar fixes this at this cost. Moving the bar to half the outside step drops P(DOES NOT TRACK at 0) to about 0.36. Resolving +18 from 0 at 0.8 power needs SE ≈ 6.4, about five times the games.

**Consequences, pre-stated:**

- **METER DOES NOT TRACK:** STOPPED, exit 13, before any stage-1 cell. The coordinator then decides between two named options. The harm screen does not depend on the meter.
  - (a) Run the arm as a diversity test, the calibration-games question alone with no meter claim, under a short amendment that registers that.
  - (b) Drop the one-in-ten share.
- **METER TRACKS or NOT RESOLVED:** the arm continues. Its in-loop meter is read with the stage's word beside it.

**Power at the registered allocation.**

- These are planning numbers. SE(M) = 11.2 comes from the first registration's planning SE (14.5, from 384-game cells near .45 with about 15 % draws) rescaled to VA50's 960 games per regret: per-cell Elo SE 16.7, VA50 7.5, the strong pair 8.4.
- `vs10_rule3.py meter-power` prints the table, and the reviewer's recomputation gives the same values.
- The realised SE is printed with the reading.
- The last column is a stated sensitivity, not the rule. The bar E100 is itself an estimate with SE ≈ 10.4 (the two outside readings share VA50's cells), so that column assumes a true outside step of E100 with Ê ~ N(E100, 10.4²).

| True meter step M (Elo) | P(METER TRACKS) | P(METER DOES NOT TRACK) | P(NOT RESOLVED) | P(DOES NOT TRACK), bar SE 10.4 |
|---:|---:|---:|---:|---:|
| −20 | 0.00 | 1.00 | 0.00 | 0.99 |
| 0 | 0.02 | **0.89** | 0.08 | 0.82 |
| +10 | 0.14 | 0.64 | 0.22 | 0.60 |
| +18 (half of E100) | 0.36 | 0.36 | 0.28 | 0.40 |
| +25 | 0.61 | 0.16 | 0.23 | 0.24 |
| +36 (E100) | **0.89** | 0.02 | 0.08 | 0.08 |
| +50 | 0.99 | 0.00 | 0.01 | 0.01 |
| +83 (E256) | 1.00 | 0.00 | 0.00 | 0.00 |

The first registration's allocation (SE 14.5) gave 0.70 / 0.70 at the two bold cells and 0.24 / 0.24 / 0.53 at +18. With the bar's own SE included, a meter that reproduces the true outside step reads DOES NOT TRACK with probability 0.08 at SE 11.2 (0.06 at 14.5), against the nominal 0.02.

**What the stage cannot show:**

- **That the meter's Elo scale equals the ladder's.** The opponents differ: the handicapped Stockfish loses through its own blunders, and the e1750 / e2050 rungs are UCI-Elo-limited. TRACKS establishes direction and that the step is not grossly compressed. It does not establish a calibration.
- **Steps of about +20.** VA60 − VA50 (+19.3 outside) has an SE of about 20 on the meter, so it is reported only, as the ordering reading.
- **Anything about the controller**, or about how the meter behaves when the net trains on its own ruler's games (the in-loop case).
- **Whether the meter separates lines.** VA67 and VD60 are about equal outside, and they are pooled.
- **The outside readings' own uncertainty** is not in the words; the sensitivity column above shows its size.

**Reported beside the word:**

- each net against VA50, per regret and pooled, with the outside readings, VA60 included;
- the paired-by-game score differences on the seed-A cells;
- the meter's ordering of VA50, VA60 and VA67;
- per cell: score, Wilson interval, unresolved count, plies (mean and median), tablebase-adjudicated share and decisive share;
- VA50's three cells per regret side by side, with the pooled value.

**A separate invocation.** `run_VS3.sh meter` runs this stage alone. It needs nothing from the arm: no `run_VS3`, no calibration, no control cells. It ends with exit 0 (METER TRACKS or NOT RESOLVED) or 13. `run_VS3.sh` (the arm) runs the same stage first. If the stage is complete, the arm re-derives `meter.json` from the sealed cells (identical, or INVALID) and plays nothing again.

### Stage 1 at MultiPV 6 (supersedes Amendment 1's stage 1)

- **The grid** is {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40}, at 192 games, 5,000 nodes, MultiPV 6, seed 2026121010, the calibration openings, VA50's average and the VS pin.
- **New cells:** 0.15, 0.25, 0.30 and 0.40 into `run_VS3cal/regret-R`.
- **0.05, 0.10 and 0.20 are Amendment 1's sealed diagnostic cells.** They have the same collect, seed, openings, checkpoint and pin. They are read only, by path (`run_VS2diag/regret-R/gen_0001/collect`) and by the sha256 of their `manifest.json`, `stockfish_opponent.json` and `games.jsonl` (`OLD_CELLS` in `vs10_rule3.py`). The driver re-checks them before any stage-1 cell plays (`old-check`). An edited cell is INVALID with nothing played.
- **0.00, 0.01 and 0.02 are reported only.** Regret 0 plays the bestmove (another regime), and 0.01–0.02 lie in the flat region below the range. The regret-0 cell answers the owner's question at MultiPV 6: VA50 against unhandicapped 5,000-node MultiPV-6 Stockfish scores **0.003**, Wilson [0.000, 0.024].
- **Each cell's checks:**
  - Amendment 1's corrected checks (node median / multi-move mean / max, fallback, settings, openings, checkpoint, pin, zero rows, at least one scored game), at MultiPV 6;
  - every Stockfish game at the cell's regret;
  - every reply's claimed regret ≤ the regret (not at regret 0);
  - eligible moves ≤ usable lines for every reply.
- **The start rule:** the .50 point of the weighted isotonic fit over the grid, linear between grid points, rounded to 3 decimals. It is re-derived from every sealed cell before every use.
- **Flags:**
  - **OUT OF RANGE at the low end:** the fit at 0.05 is ≥ .50.
  - **No crossing at the high end:** the fit at 0.40 is < .50. The start is then 0.40 and the controller may still raise regret. If the fit there is also < .35, the flag is "saturated at the grid's high end".
  - Non-monotone raw cells (> 2 SE) and repeated crossings.
  - **CONTROLLER STEP MIS-SIZED:** an adjacent rise of more than 6.25 per unit of regret (one 0.04 step can cross more than 25 points), or a mean slope over the grid below 0.5 per unit (one step moves under 2 points).

**The decision point before stage 2** (`stage1-decision`, after the meter's and stage 1's re-derivations). STOPPED, exit 13, every cell kept, if either holds:

- the meter-validation word is METER DOES NOT TRACK;
- the .50 point is below 0.05, i.e. the low-end flag. The meter would then be out of range at the start.

On resume it re-derives the decision and stops again without playing anything. There is no margin above 0.05: a start in [0.05, 0.09) can trip the stage-2 stop after VS51. The measured curve puts the .50 point near 0.19.

**Stub outcomes of the start rule** (synthetic cells; `run_VS3.sh` dry runs):

| Synthetic VA50 curve on the grid | Start | Bootstrap 95 % | Outcome |
|---|---|---|---|
| the measured shape: .302, .411, .458, .505, .542, .568, .630 | **0.194** | [0.141, 0.26] | continue |
| ≥ .50 at 0.05 (.55 …) | 0.05 | — | OUT OF RANGE at the low end; **STOPPED, exit 13**; no `run_VS3` |
| .401 at 0.05, .526 at 0.10 | **0.09** | — | continue; the out-of-range stop fires after VS52 at step 0.04 |
| .490 at 0.05, .599 at 0.10 | **0.055** | — | continue |

### The opponent in stage 2 (supersedes the MultiPV and controller rows of "Settings")

| Key | Registered | Amendment 1 | **Amendment 2** |
|---|---|---|---|
| `sf_opponent_multipv` | 40 | 40 | **6** |
| `sf_opponent_regret` (start) | stage 1 | stage 1 | **stage 1 at MultiPV 6** |
| `sf_opponent_pid_max_step` | 0.04 | 0.005 | **0.04** |
| `sf_opponent_pid_ema_alpha` | 1.0 | 1.0 | **1.0** |
| `sf_opponent_pid_emergency_ease_step` | 0.02 | 0.0025 | **0.02** |

- Every other registered and off key is unchanged.
- `run_config.json`'s fourth change is the registered Stockfish keys whose values differ from the parser defaults, now including `sf_opponent_multipv`: 4 → 6.
- `validate` checks, per generation: one block at MultiPV 6; every Stockfish game at the regret in force; every reply's claimed regret within it; eligible ≤ usable.

**The OUT-OF-RANGE STOP (registered).** It runs after each generation's validity check (`range-check`). If generation g (51 … 59) ended with a sealed controller regret below 0.05, the arm is STOPPED with exit 13 before generation g + 1. VS g is kept and nothing more is trained.

- **Why.** Below 0.05 the curve is flat (.23–.30 down to 0.01) and then falls off the cliff at regret 0 (.003). A regret there no longer converts score to strength, and the opponent changes kind.
- At generation 60 the same condition is a flag only (METER OUT OF RANGE).
- A regret above 0.40 is flagged as "above the measured range": the curve is held at the grid's end there.
- It is re-derived from the sealed collect on every pass, so a resume stops again.
- **How often it fires depends on the curve.** In the simulation below, on the fitted curve, the registered values cross 0.05 in 0 % of generations at every growth rate up to 15 Elo per generation. Off the fitted curve that no longer holds. The non-author review rebuilt the simulation with the pin's `DifficultyPID`, the registered start rule and stop, and 400 seeds:

| Curve | Runs ending in the range stop at 0 / 3 / 6 / 15 Elo per generation | Other |
|---|---|---|
| the fit (950 Elo per unit, .50 at 0.189) | 0 / 0 / 0 / 0 % | |
| slope halved | 0 / 0 / 0 / **31 %** | start SD 0.031 |
| slope doubled | 0 / 0 / 0 / 0 % | |
| .50 at 0.12 | 0 / 0 / 1.2 / **97 %** | |
| .50 at 0.12, flat region to 0.08 | 0 / 0 / 0.8 / 91 % | |
| .50 at 0.12, slope halved | 0 / 0.5 / 31 / 99 % | stage-1 low-end stop in 4.5 % of runs |
| .50 at 0.28 | 0 / 0 / 0 / 0 % | |
| .50 at 0.28 with saturation above 0.25 | 0 / 0 / 0 / 0 % | start 0.394; **above 0.40 (a flag) in 80–99 % of runs** |

  The stop becomes likely when (start − 0.05) × slope is below about the meter Elo the net gains in nine generations. A net that trains on its ruler's games can gain on the meter faster than it gains outside, so a start at or below about 0.12 is where to expect the stop. No alternative setting does better across these curves (the review's comparison: 0.02 / 1.0 / 0.01 is 2 points worse at 15 Elo per generation on the fit; 0.08 / 1.0 / 0.04 ends 27 % of runs in the range stop at 15 on the fit and 98 % with the slope halved).

### The controller values: 0.04 / 1.0 / 0.02

`PID_MAX_STEP` = **0.04**, `PID_EMA_ALPHA` = **1.0** and `PID_EMERGENCY_EASE_STEP` = **0.02** are float literals in `vs10_rule3.py` and `launch_scratch_VS3.sh`. The launcher refuses unless its flags equal `vs10_rule3.py ctrl-values`, which prints "0.04 1.0 0.02". The re-derivation checks of `valid` are generic in the three values (Amendment 1).

**The simulation** (`sim_mpv6.py`, banked with the analysis):

- the real `DifficultyPID`, built as the collector builds it;
- the fitted MultiPV-6 curve, capped at regret 0.40 (and 0.25 as a sensitivity), since the easy side is unmeasured;
- 384 games per generation, 10 generations, 200 seeds;
- the start from a simulated seven-cell calibration (start SD 0.009).

The table gives, at net growth of 0 / 3 / 6 / 15 Elo per generation:

- the mean |score − .50| in points;
- the share of generations more than 10 points off at 15 Elo per generation;
- the fitted regret slope per generation (× 10⁻³; mean, with SD in brackets).

| Cap | Step / alpha / emergency | Score error (points) | > 10 points at 15 | Regret slope (× 10⁻³) |
|---|---|---|---:|---|
| 0.40 | 0.01 / 0.03 / 0.01 (production) | 1.86 / 2.24 / 3.20 / 7.79 | 35 % | +0.2 / −1.2 / −2.5 / −4.0 |
| 0.40 | 0.02 / 1.0 / 0.01 | 1.87 / 2.18 / 2.85 / 6.21 | 16 % | +0.1 / −1.4 / −3.4 / −7.6 |
| 0.40 | **0.04 / 1.0 / 0.02 (registered)** | **1.99 / 2.24 / 2.64 / 4.16** | **3.6 %** | **+0.2 (1.3) / −1.7 (1.8) / −4.3 (2.2) / −12.2 (2.2)** |
| 0.40 | 0.04 / 1.0 / 0.04 | 2.12 / 2.33 / 2.71 / 4.17 | 3.9 % | +0.2 / −1.7 / −4.3 / −12.3 |
| 0.40 | 0.08 / 1.0 / 0.04 | 2.25 / 2.59 / 3.15 / 3.55 | 3.3 % | +0.3 / −1.2 / −3.6 / −14.4 (3 % of generations fall below 0.05) |
| 0.25 | 0.01 / 0.03 / 0.01 (production) | 3.06 / 4.11 / 5.69 / 11.08 | 59 % | — |
| 0.25 | **0.04 / 1.0 / 0.02 (registered)** | **2.52 / 2.67 / 2.94 / 4.70** | **2.6 %** | −2.7 / −5.4 / −8.2 / −15.6 |
| 0.25 | 0.08 / 1.0 / 0.04 | 2.78 / 3.06 / 3.20 / 3.39 | 2.1 % | (3.3 % of generations fall below 0.05) |

- **0.04 / 1.0 / 0.02 is within about 0.15 points of the best setting at 0–3 Elo per generation, and the best that never leaves the range on the fitted curve.** Off it, see the out-of-range stop's sensitivity table above.
- The production values track as well at no growth but fall 8 points behind at 15 Elo per generation.
- 0.08 tracks a fast-growing net better but crosses below 0.05 in 3 % of generations.
- **As a meter, the regret slope resolves about +50–60 Elo over ten generations at 2σ, not +20–30.** At 3 Elo per generation the slope is −1.7 ± 1.8 × 10⁻³.
- **The simulation's curve is a fit to three cells.** Stage 1 measures it on seven, and CONTROLLER STEP MIS-SIZED flags a curve on which the step is wrong.

### The HARM hypothesis and its mechanism reading (reported only)

**Registered hypothesis (HARM).** The Stockfish games' outcomes come from an opponent that throws away won positions: at regret 0.2, 12 % of its replies lose more than 0.2 of win fraction, and 64 % of its replies come in positions it is winning. Training on those outcomes inflates DeepFin's value targets, so VS's value head becomes over-optimistic in its own self-play positions.

**Prediction (registered, reported only, no word).** If the mechanism operates, on held-out self-play positions:

- VS60's mean (predicted value − realised outcome) exceeds VA60's;
- VS60's value NLL exceeds VA60's;
- both by more than the same reading gives for an arm without Stockfish games (the noise floor below).

**The null is not zero.** The non-author review ran the registered function on CPU on real sealed rows (generation 60 only), with arm VF standing in for `run_VS3`. Arm VF has no Stockfish games, yet "VS60 − VA60" read bias −0.011 [−0.017, −0.005] on its own rows and NLL +0.012 [+0.0005, +0.024] on VA's rows. Ordinary arm differences and the home advantage are of the size this reading resolves (five generations give intervals near ±0.002 to ±0.003 on the bias). So:

- the reading now prints the same quantities for **VF60 − VA60** as its noise floor;
- the first registration's line "both above 0: the mechanism's prediction holds" is removed;
- no arrow or word is printed.

**The reading** (`vs10_rule3.py value-bias`, run once after the direct match, with the production interpreter at the VS pin; a failure is logged and never stops the driver):

- **Rows.** The held-out self-play rows of generations 56–60 of `run_VA`, `run_VS3` and `run_VF` (the floor). These are the train stage's own hold-out games: `is_holdout_game` at each generation's sealed `holdout_frac`, read by the pin's `load_generation_rows_where`, `holdout_mask` and `TRAIN_KEYS`. Neither net ever trained on them. The Stockfish games' rows are excluded by game id from `games.jsonl`.
- **Scoring.** `run_VA`'s rows are scored by VS60, VA60 and VF60; `run_VS3`'s rows by VS60 and VA60; `run_VF`'s rows by VF60 and VA60. Each net uses its sealed playing weights, the pin's `load_model_from_checkpoint` and the train stage's `_forward` (`VBIAS_SOURCES`).
- **Quantities.** Predicted value = W − L of softmax(`wdl`), side to move. Realised = +1 / 0 / −1 from `wdl_target`. NLL is as the train stage's `heldout_metrics` computes it.
- **Output.** Per source: each net's bias and NLL, and the paired differences on the same rows, all with game-clustered 95 % intervals (rows of one game are not independent).
  - On `run_VA`'s rows: VS60 − VA60, VF60 − VA60 and VS60 − VF60. On these rows neither VS60 nor VF60 is at home, so VS60 − VF60 is the floor-corrected reading.
  - On `run_VS3`'s rows: VS60 − VA60.
  - On `run_VF`'s rows: VF60 − VA60.
  - If VF60 cannot be read, the floor prints "not read" and the VS60 − VA60 lines still print.
- **What it cannot show.**
  - Each source is the distribution of its own run's nets, so each net has a home advantage on its own run's rows. That is why both sources are printed.
  - A bias is not a strength difference: the HARM word stays the ladder's.
  - The exclusion of the Stockfish games' rows by a non-empty id set is untested: no sealed collect with trained Stockfish rows exists yet. A failure there is loud and harmless: the rule's word is logged before this step, and a non-zero exit or an empty file logs "not read".

**Conversion readings, per generation** (from the Stockfish receipts; reported with the in-loop meter):

- the Stockfish games' plies, tablebase-adjudicated share and decisive share;
- the share of Stockfish replies not at rank 1;
- DeepFin's score in games where Stockfish made a pick of claimed regret ≥ 0.05, against the rest;
- the number of DeepFin rows these games carry, and their value-target mean (+1 win, 0 draw, −1 loss, from DeepFin's side).

### Apparatus for Amendment 2 (new files under new names; not installed)

Amendment 1's files and run directories stay in the bank unchanged. `run_VS2diag` is read only. Amendment 2 writes `run_VS3meter`, `run_VS3cal`, `run_VS3next`, `run_VS3` and `run_x_VS3_VA`. Its log prefix is "VS3:", its pid file `arms_VS3.pid` and its output files `launch_VS3.out` / `launch_xVS3.out`.

| New file | Copied from | Changes |
|---|---|---|
| `run_VS3.sh` | `run_VS2.sh` (`0bf591d1…`) | the meter stage first (net guard, cells, `meter-word`, `meter-decision`; mode `meter` ends there); stage 1 at MultiPV 6 (`old-check` on `run_VS2diag`, new cells into `run_VS3cal`); the decision point; `run_VS3` built by the lean prepare; `range-check` after every generation; on a resume a generation whose launcher logged `gen N done:` (written after its last loop match) is not launched again, and one without that line is (the launcher replays its missing matches); the pooled sealed cells re-checked before any meter cell plays (`meter-old-check`); the value-bias reading after the direct match; `train_dir` maps VS → `run_VS3`; checks `check_VS3_ready.sh`'s hash |
| `check_VS3_ready.sh` | `check_VS2_ready.sh` (`f7cbdafe…`) | pins the three files below; requires VA50, VA67 and VD60 sealed besides VA60; this run's own pid files are exempt in 7. |
| `launch_scratch_VS3.sh` | `launch_scratch_VS2.sh` (`df8973d2…`) | `ARM=VS3` (`run_VS3`); MultiPV 6; controller 0.04 / 1.0 / 0.02; `vs10_rule3.py` for `ctrl-values` and `start` |
| `prepare_run_VS3.sh` | arm VFE's **lean** `prepare_run_VFE.sh` (`56d0849d…`) | destination `run_VS3`, the record, `vs10_rule3.py ready` |
| `vs10_rule3.py` | `vs10_rule2.py` (`5d9c83dd…`) | `METER_NETS`, `net-guard`, `meter-plan` / `meter-check` / `meter-word` / `meter-decision` / `meter-words` / `meter-power`; the MultiPV-6 grid and `OLD_CELLS` (`run_VS2diag`); the per-reply checks; the start flags and the decision point; controller 0.04 / 1.0 / 0.02; `range-check` and the range flags; conversion readings; `value-bias`; review round: the amended meter allocation (`METER_CELLS`, `METER_SEEDS_B`, `METER_POOLED_OLD`, `pool_cells`, `meter-old-check`, the distinct-seed check, VA60 reported only), the power table at SE 11.2 with the bar-SE column, the value-bias noise floor (`VBIAS_SOURCES`, VF60), `report` prints an unfinished loop match as "missing" |

**The lean prepare at the VS pin.** Arm VFE's lean copy keeps every manifest, `games.jsonl`, `stats.json`, `presented.npz` and shard meta file of generations 0–49, generation 50 whole, and the two weight files the loop's matches read. Its reads were established for the loop at arm VA's pin `5bc99931f`. The VS pin's `learn.py`, `lineage.py` and `presentation.py` are byte-identical to that pin's. Its `collect.py` diff (1,152 lines) adds within-generation resume / damage handling and the Stockfish opponent. A search of the diff found no new read of another generation's weights or row stores. `union.py`, `reference.py` and `weight_average.py` change only settings tables and refusals.

| File | sha256 |
|---|---|
| `run_VS3.sh` | `0a53abc97cacf3c81c9588136cc8d3ad7a9c4d6643e32ea05f5f6893df075b91` |
| `check_VS3_ready.sh` | `0fccbb8c65773df3735e0a617c1f46f3361c8b0d6b4f5fde711e47729e8ea8aa` (`REC_PR` 1923) |
| `launch_scratch_VS3.sh` | `f2401d065d4073ca3326b7eb8bb2c40d0f0ff5318e278bbbf1b1ba17bf4018e3` |
| `prepare_run_VS3.sh` | `7d8b8decbdd4b505589234dbc7d4979a35373534463ca9468bb4729f7d52a38c` |
| `vs10_rule3.py` | `45a4b024f797aa60277de2e5844da2b0fea354ab90d88115aba9dc7069e9b2d2` |

**What `check_VS3_ready.sh` requires:** Amendment 1's conditions with the new files, plus these:

- the meter nets VA50, VA67 and VD60 sealed with `model_avg` (VA60 was already required);
- no other bank stage alive by `/proc`: no live `run_*/launcher.pid` except `run_VS3` / `run_x_VS3_VA`, no live `arms_*.pid` except `arms_VS3.pid`, and no live process running any bank script.

**The waiter conditions (for the coordinator).** There are two invocations.

*The meter-validation stage, right after arm VFE.*

1. Wait until arm VFE is over by `/proc` alone: its queue wrapper process and `arms_VFE.pid` are both gone.
2. Then require VFE's terminal line ("VFE: finished", or a terminal line the coordinator accepts).
3. Then require this PR merged and the five files installed with the hashes above.
4. Then start `run_VS3.sh meter` by absolute path from a wrapper outside the bank. Retry on exit 1, 3 or 8. Stop on 0, 9, 12 or 13.

*The arm, after arm VG.*

1. The same three conditions for arm VG: its wrapper and `arms_VG.pid` gone, then its terminal line.
2. The meter invocation ended with exit 0.
3. Then start `run_VS3.sh` (no argument) the same way.

If the meter invocation never ran, the arm invocation runs the meter stage first. Exit 13 is the meter's DOES NOT TRACK, the .50 point below 0.05, the out-of-range stop or the collect-time stop. None is retryable, and the log line names which one fired.

**While another bank stage is alive, run no bank script at all, including `check_VS3_ready.sh`.** Every readiness check counts live bank-script processes, and it would stop the other stage.

**Cost.**

- **Meter stage: about 44 GPU-minutes** at the amended allocation. That is 10 cells of 384 games; Amendment 1's two pooled cells are not replayed. Amendment 1's 192-game MultiPV-6 cells took 0.75–1.9 min, so a 384-game cell takes 2.5–3.5 min, plus about 40 s of gate per cell.
- **Stage 1:** about 9 min (4 cells of 192 games).
- **Stage 2, interim, final and direct:** as registered, about 4.4–4.9 GPU-h.
- **Value-bias reading:** about 10 min, for three sources and three nets including the floor. The review's CPU run of one generation and two sources took 3.4 min.
- **Total ≈ 5.3–5.8 GPU-h,** of which the meter invocation is about 0.75 h.

**Disk** (bank volume: 118 GB free at registration, 108 GB at this review round, 97 % used):

| Item | Size |
|---|---|
| meter cells (10 × about 125 MB; Amendment 1's 192-game cells are 64 MB) | ≈ 1.25 GB |
| stage-1 cells | ≈ 0.25 GB |
| `run_VS3`: the lean base (≈ 1.2 GB, as `run_VFE`) plus ten generations at about 0.5 GB | ≈ 6–6.5 GB |
| cells and direct blocks | < 0.1 GB |
| **Total** | **≈ 8.3 GB** |

### Checks run for Amendment 2 (CPU only, ≤ 2 cores, nice 19)

**Driver dry runs** (`run_VS3.sh` with the stub overrides, on stub banks copied from the finished after-extension-3 stub bank).

- A stub VA67 is added, and Amendment 1's six MultiPV-6 cells are faked into `run_VS2diag`.
- The stub's copy of `vs10_rule3.py` differs only in its pinned digests (`OLD_CELLS`, `METER_NETS`), which are replaced by the stub's.
- The real `run_VS3.sh`, `vs10_rule3.py`, `va_next_rule.py` and `anchor_rule.check` run. The collect, loop, prepare, match and value-bias step are stubbed.
- The stub meter nets play VA50's curve shifted by an Elo offset per net (default VA60 +25, VA67 / VD60 +60).
- Every scenario met its registered expectation:

| Scenario | Result |
|---|---|
| Everything valid | 8 meter cells valid (first registration's allocation; see the review round below); M +60.4 [+30.0, +90.8] → **METER TRACKS**; 4 + 6 stage-1 cells valid; the fit .302 … .630, start **0.194**; VS51–60 valid; the rule's word (HARM AT ONE DEPTH in the stub); value-bias lines; exit 0 |
| `run_VS3.sh meter` | the meter stage only (no control cells, no stage-1 cell, no `run_VS3`), "finished: the meter-validation stage", exit 0 |
| Strong nets +25 | **NOT RESOLVED**; the arm continues to its word, exit 0 |
| All nets equal | **METER DOES NOT TRACK** (M 0, UB95 +30.4 < +35.95); **STOPPED, exit 13**, before any stage-1 cell, in both invocations |
| VA67's file replaced / VD60 retrained and resealed after pinning | **REFUSED, exit 9**, "NOT the pinned net", nothing played |
| A meter cell played another checkpoint / 192 games / the other regret's seed | each **INVALID, exit 12**, naming the check |
| A hand-written `meter.json` / `calibration.json` | **INVALID, exit 12** |
| A reply's claimed regret above the limit / eligible above usable (a meter cell; a VS generation) | each **INVALID, exit 12** |
| A MultiPV-40 cell sealed where the 0.15 fit cell belongs | **INVALID, exit 12** (MultiPV 6) |
| Amendment 1's 0.10 cell edited **and resealed** | **INVALID, exit 12, nothing played** (pinned digests) |
| A calibration cell played another checkpoint | **INVALID, exit 12** |
| Fit ≥ .50 at 0.05 | OUT OF RANGE at the low end; **STOPPED, exit 13**; no `run_VS3` |
| The launcher's controller values 0.005 / 1.0 / 0.0025 against the rule's 0.04 / 1.0 / 0.02 | the launcher refuses (rc 9); "VS stopped short at generation 51"; exit 1 |
| The seal names `regret_max_step` 0.005 / the controller ran emergency 0.04 | each **INVALID, exit 12** |
| Emergency branch (150 losses) | valid; regret 0.194 → 0.214 (up 0.02) |
| `sf_opponent_multipv` 40 in a generation's collect | **INVALID, exit 12** |
| Step 0.04 per generation from 0.194 | VS51–54 valid; end regret 0.034 after VS54 → **STOPPED, exit 13**; VS55 never starts |
| Start 0.09, step 0.04 | end regret exactly 0.05 after VS51 continues; 0.01 after VS52 → **STOPPED, exit 13** |
| Start 0.055, step 0.00055 | VS59 ends 0.05005 (continues); VS60 ends 0.0495 → flag only ("a flag only", METER OUT OF RANGE), the arm reaches its word, exit 0 |
| The value-bias step fails | "not read"; the arm finishes, exit 0 |
| VS51 collect 600 s | **STOPPED, exit 13** |
| **Resume** after each stop: METER DOES NOT TRACK, the low-end stop, the out-of-range stop, the collect-time stop; and after `run_VS3.sh meter` | the same exit again; `calls.log` and the `run_VS3meter` / `run_VS3cal` / `run_VS3` trees byte-identical (nothing played or trained) |

**Code mutants** (applied to stub copies; a mutant is detected when the scenario aimed at it fails its expectation). 24 of 25 were detected. The one miss was expected.

| Mutant | Scenario | Result |
|---|---|---|
| METER TRACKS needs LB95 > E100 instead of > 0 | everything valid (review round: strong nets +40) | detected (word NOT RESOLVED) |
| METER DOES NOT TRACK never fires | all nets equal | detected (exit 0, the arm ran) |
| METER DOES NOT TRACK against E256 instead of E100 | strong nets +25 | detected (exit 13) |
| the DOES NOT TRACK stop message dropped in the stage-1 decision | all nets equal | detected (no STOPPED line; the exit code still 13 from `meter-decision`) |
| the out-of-range stop never fires | step 0.04 | detected (exit 0, VS55–60 trained) |
| the stop at ≤ 0.05 instead of < 0.05 | start 0.09, step 0.04 | detected (stopped after VS51) |
| the stop also at generation 60 | start 0.055 | detected (exit 13) |
| the low-end start stop removed | fit ≥ .50 at 0.05 | detected (`run_VS3` built; the in-loop stop caught it after VS51) |
| the 0.40 cell dropped from the grid | everything valid | detected (fit line) |
| the reported 0.02 cell put into the fit | everything valid | detected (fit line) |
| the rule's controller values 0.005 / 1.0 / 0.0025 | everything valid | detected (the real launcher refuses, exit 1) |
| `net_guard` disabled | VA67's file replaced | detected (no net-guard line; the cell's own seal check still refused, exit 9) |
| the meter cell's checkpoint check removed | VA60's cell played another checkpoint | detected (exit 0) |
| the per-reply regret check removed | a reply above the limit | detected (exit 0) |
| the eligible ≤ usable check removed | eligible above usable | detected (exit 0) |
| one seed for both meter regrets | everything valid | detected (seed line only: the plan and the check change together) |
| the MultiPV check removed from the cell checks | a MultiPV-40 cell | **not detected, expected**: the settings check still requires `sf_opponent_multipv` 6 (exit 12) |
| the pinned digests of Amendment 1's cells not checked | 0.10 cell edited and resealed | detected (the edited cell joined the fit) |
| the stored `meter.json` not compared with its re-derivation | `meter.json` edited to METER TRACKS after a real DOES NOT TRACK | detected (no INVALID; the re-derived word still stopped it, exit 13) |
| driver: the range-check exit 13 ignored | step 0.04 | detected (VS55 started) |
| driver: `run_VS3.sh meter` does not exit after the stage | meter mode | detected (control cells, stage 1 and `run_VS3` ran) |
| driver: the net-guard result ignored | VA67's file replaced | detected (the cell's seal check refused, without the net-guard line) |
| driver: a range stop remembered in a marker instead of re-derived | resume after the range stop | detected (the resume trained VS55) |
| driver: the meter decision remembered in a marker | resume after DOES NOT TRACK | detected (the resume played stage 1) |
| driver: sealed generations re-launched on resume | resume after the range stop | detected (launcher calls on resume) |

**Two scenario expectations failed on the first pass.** In both, the driver did the right thing and the scenario was wrong or too strict:

- Two message patterns in the scenarios were wrong; they were corrected to the driver's actual wording.
- The resume after the range stop and after the collect-time stop called the launcher again for the sealed generations. The launcher is a no-op on a sealed generation, and nothing changed. The driver now skips the launcher for a sealed generation (`done_to`), and both resumes then made no call. The last driver mutant above pins this.

**On the real files, outside the stub:**

- **The real rule on the real sealed files** (a scratch copy of `vs10_rule3.py`, run from outside the bank; both subcommands only read).
  - `old-check` with the full VS pin passes all six of Amendment 1's MultiPV-6 cells ("ok"), with the pinned digests and the stage-1 checks.
  - `net-guard` finds all four meter nets to be "the pinned net" (manifest and file hash).
  - In the stub these pins are replaced by the stub's, so only this run tests the registered values.
- **The real launcher's cross-check.** A scratch copy of `launch_scratch_VS3.sh` was run with only `BANK` and `PY` re-pointed at a scratch directory.
  - With the rule file at 0.005 / 1.0 / 0.0025, it refuses: "controller values '0.04 1.0 0.02' are not vs10_rule3.py's registered '0.005 1.0 0.0025'".
  - With the registered rule file, it passes that check and refuses at the next one, `run_VS3` not built.
  - Both refusals come before any write.
- **The real prepare.** `prepare_run_VS3.sh` with `RULE` pointing at a copy whose `PID_MAX_STEP` is `None` refuses ("controller values are placeholders"). With the registered rule file it reaches its own source check.
- **The pin accepts the commands.** At `4acb64300`, the pin's `parser()` and `collect_settings()` accept the meter and calibration collect commands: regret 0.10 / 384 games / seed 2026121110 (VA67), 0.20 / 384 / 2026121120 (VD60), and 0.15 and 0.40 / 192 / 2026121010. Each realises one-in 1, no train rows, block = games, regret, nodes 5,000, MultiPV 6, workers 2 and the controller off.
  - This ran without torch (torch imports blocked), so `collect.validate_settings` was not run here: it imports torch at the pin. The non-author review ran it with torch (CPU) on the four commands, and all passed.
  - Amendment 1's six MultiPV-6 cells passed it live, with the same flags except games and seed.
- **The value-bias reading's torch part** was first run by the non-author review (CPU, one generation). This review round ran it again with the floor; see below.
- **`vs10_rule3.py meter-words` and `meter-power`** reproduce the word boundaries and the power table above.

**Review round (after the non-author review of #1923 at `c7d4ba66a`; CPU only, ≤ 2 cores, nice 19).**

- **The stub suite rerun on the amended files: 45 of 45 scenarios pass (the first round's 35, amended where the allocation changed their numbers, plus the eleven below).** The changed and new scenarios:

| Scenario | Result |
|---|---|
| Everything valid | 10 meter cells and both pooled cells valid; VA50 pooled over 3 cells (960 scored games) per regret; M = mean(VA67, VD60) − VA50 +60.2 [+36.7, +83.8], SE 12.0 → **METER TRACKS**; VA60 "reported (never in M)"; value-bias lines with VF60 − VA60 and VS60 − VF60; no loop match "missing"; exit 0 |
| Strong nets +20 | **NOT RESOLVED**; the arm continues, exit 0 |
| Strong nets +40 | M +40.1 [+16.6, +63.6] → **METER TRACKS**; exit 0 |
| Amendment 1's 0.10 cell edited and resealed | the pooled-cell check refuses before any meter cell plays: **INVALID, exit 12, nothing played** |
| Amendment 1's 0.05 cell edited and resealed (not pooled) | meter stage passes; stage 1's `old-check` refuses: **INVALID, exit 12, nothing played** |
| Amendment 1's pooled 0.20 cell missing (`games.jsonl` removed); also in `run_VS3.sh meter` | **INVALID, exit 12, nothing played** |
| VA50's seed-B 0.20 cell played at seed A | **INVALID, exit 12** (the cell's seed, and "distinct opening samples … INVALID") |
| VF60 unreadable for the floor | "noise floor (VF60 − VA60): not read"; VS60 − VA60 still printed; exit 0 |
| Loop stopped (rc 8) after VS60's `vs_prev`, before `avg_vs_raw`; then a resume | first run exit 1; the resume calls the launcher for 60 (no `gen 60 done:` line), which replays `avg_vs_raw`; report has no "missing"; exit 0 |
| The same after VS56's `vs_prev` (`avg_vs_raw`, `vs_back5`, `vs_g0001` still to play) | the resume replays all three; exit 0 |
| A finished run, then VS56's `vs_back5` DONE removed and the driver rerun | the report prints "56: missing" for `vs_back5_s256` |
| Amendment 1's 0.10 cell at .30 (the others .41) | VA50's pooled 0.10 score 0.388 (game-weighted; equal weights would give 0.373) |

- **Mutants for this round: all detected.**

| Mutant | Scenario | Result |
|---|---|---|
| Amendment 1's cells dropped from the pooling (and its check) | everything valid; pooled 0.20 cell missing | detected (the pooling line; with the cell missing, stage 1 still refuses, but only after the meter played) |
| VA50's seed B equal to seed A | everything valid | detected (exit 12: the distinct-seed check) |
| VA60 enters M | everything valid | detected (M's line) |
| pooling weights cells equally instead of by games | the .30 cell | detected (0.373 instead of 0.388) |
| the floor's pairs dropped from `run_VA`'s rows | everything valid | detected (no VS60 − VF60 line) |
| `report` omits an unfinished loop match | `vs_back5` DONE removed | detected (no "missing") |
| driver: `done_to` back to `vs_prev` DONE | loop stopped after VS60's `vs_prev` | detected (the resume never replays `avg_vs_raw`; the report prints "60: missing") |
| driver: the pooled-cell pre-check result ignored | pooled 0.20 cell missing | detected (meter cells played before the refusal) |

- **Every mutant from the first round was rerun on the amended files: all 25 detected except the expected miss (MultiPV dropped from the cell check; the settings check still refuses). One scenario had to be changed: METER TRACKS needing LB95 > E100 was no longer caught by the everything-valid scenario, because at SE 12 its LB95 (+36.7) clears E100. It is now tested with strong nets at +40 (M +40.1 [+16.6, +63.6]), where the mutant turns TRACKS into NOT RESOLVED.**
- **The value-bias reading on real rows.** The amended `value-bias` was run on CPU (lint-ci-pin interpreter, `PYTHONPATH` = the VS pin's sources, generation 60 only, 7.9 min), following the review's method. `run_VA` was used as itself; arm VF stood in for both `run_VS3` and the floor, so VS60 = VF60. It exited 0, and the results reproduce the review's numbers:
  - on `run_VA`'s rows (4,626 rows, 195 games), VS60 − VA60 NLL was +0.0123 [+0.0005, +0.0240];
  - on the stand-in's rows (3,207 rows, 283 games), bias was −0.0111 [−0.0169, −0.0053];
  - VS60 − VF60 was exactly 0, as it must be when the two nets are the same file;
  - the floor source printed the same values as the stand-in source.
- **The real rule on the real sealed files:** `meter-old-check` ok for both pooled cells; `old-check` ok for all six; `net-guard` "the pinned net" for all four.
- **The readiness check on a stub bank.** This used the non-author review's harness (the registered `check_VS3_ready.sh` with this round's hashes, a scratch git checkout as the pin worktree, `XF_BANK` / `XF_PINW` / `XF_FAKE_MERGED`), with 20 cases: all as expected. READY when everything holds, and READY with this run's own three pid files live or a live non-bank script. NOT READY, naming the cause, for: VA50, VA67 or VD60 unsealed; each pinned file edited; the PR not merged; STOP_ALL; another arm's pid; Amendment 1's `run_VS` launcher pid; a bank script run by absolute path or bare name; a tracked edit in the pin worktree; an extension not built for cpython-310; a placeholder controller value; the after-extension-3 run unfinished.

**Bank writes by this amendment:** none. The analysis directory `analysis_vs10_amendment1_stop_20261211/` was banked by the diagnosis job before this amendment.

### Confounds added by Amendment 2

- **The handicap acts through real blunders.** At regret 0.2, 12 % [7.7, 16.9] of Stockfish's replies lose more than 0.2 of win fraction, and the true regret is 0.057 per reply against 0.0195 claimed. The harm screen, the meter and the meter-validation stage are all about this opponent at this budget. The MultiPV-6 regret axis is not comparable to MultiPV 40's, to production's PID regret, or to any other budget.
- **The meter's resolution.** In-loop, the regret slope resolves about +50–60 Elo over ten generations at 2σ, not +20–30. The meter-validation stage, at the amended allocation, resolves about +36: P(TRACKS) = P(DOES NOT TRACK at 0) ≈ 0.89, SE ≈ 11.2.
- **The meter measures the collect agent:** 100/16 sims with root noise, and 75 % of DeepFin's moves are 16-sim fast moves. Its steps can be smaller than the 100-sim ladder's, which makes METER DOES NOT TRACK more likely for a meter that is real but compressed. At a true +18 it fires ≈ 0.36. Such a meter could not resolve VA's +19 to +37 per ten generations in the loop anyway (see "What METER DOES NOT TRACK means here").
- **A two-session calibration.** Three fit cells come from Amendment 1's session and four from this one, with the same pin, binary, openings, seed and checkpoint.
- **VD60 is another line** (256-sim collect). It is pooled with VA67 because both read about +36 at 100 sims outside.
- **The value-bias reading's rows come from each run's own nets**, so each net has a home advantage on one source.
- **The out-of-range stop truncates the harm screen.** If it fires, VS60 does not exist and the rule's word is not read; the coordinator decides. On the fitted curve the simulation puts its rate at 0 % up to 15 Elo per generation. Off it the rate is not small: 31 % at 15 Elo per generation with the slope halved, and 97 % with the .50 point at 0.12 (the review's table under the out-of-range stop).

### Meter-validation result (2026-12-11, read)

**The word, by the registered rule: METER TRACKS.** M = mean(VA67, VD60) − VA50 = **+34.3 Elo [+12.3, +56.3]** (SE 11.2). LB95 > 0 is the first clause that holds. The outside ladder against VA50 is +35.95 at 100 sims and +83.35 at 256 sims, so M is 0.95 of the 100-sim step and 0.41 of the 256-sim step.

**Registered consequence.** The stage does not stop the arm. The in-loop arm runs as its own invocation (`run_VS3.sh`, no argument), queued behind arm VG. Its in-loop meter is read with this word beside it.

**Source.**
- The driver (`run_VS3.sh meter`, attempt 1, exit 0) played the ten cells and finished the stage at 17:35 local, with the log line "meter.json re-derived from the 12 sealed meter cells".
- I re-derived the whole reading separately, from the per-game records in each cell's `games.jsonl`, not from the collect's summaries or the log. The script, its output and `SHA256SUMS` are banked in the new bank directory `analysis_vs10_meter_validation_20261211/`.
- Checks the re-derivation made:
  - every cell's files match its manifest seal and the digests in `run_VS3meter/meter.json`;
  - every cell's seed, regret and MultiPV 6 match the plan;
  - VA50's six cells name one checkpoint (`be6a165c…`);
  - every per-game score and SE equals the summary's.
- M, its SE and the word equal the driver's to four decimals. **No number differs from the driver's log.**

**The cells** (384 games per played cell; the two `run_VS2diag` cells are Amendment 1's sealed 192-game cells, pooled into VA50):

| Cell | Seed | Scored (unresolved) | W–D–L | Score (SE) | Elo (SE) | Plies mean / median | Tablebase-adjudicated | Decisive |
|---|---|---|---|---|---|---|---:|---:|
| VA50 0.10 | 2026121110 | 384 (0) | 128–50–206 | 0.398 (0.023) | −71.6 (16.9) | 130.1 / 126 | 55.2 % | 87.0 % |
| VA50-seedB 0.10 | 2026121111 | 383 (1) | 115–61–207 | 0.380 (0.023) | −85.1 (16.7) | 136.7 / 130 | 57.8 % | 83.9 % |
| `run_VS2diag` 0.10 | 2026121010 | 192 (0) | 65–28–99 | 0.411 (0.033) | −62.2 (23.5) | 132.3 / 127 | 53.1 % | 85.4 % |
| VA60 0.10 | 2026121110 | 384 (0) | 127–59–198 | 0.408 (0.023) | −65.0 (16.6) | 130.5 / 127 | 53.9 % | 84.6 % |
| VA67 0.10 | 2026121110 | 384 (0) | 141–63–180 | 0.449 (0.023) | −35.4 (16.3) | 125.3 / 120 | 51.6 % | 83.6 % |
| VD60 0.10 | 2026121110 | 384 (0) | 130–59–195 | 0.415 (0.023) | −59.4 (16.5) | 131.8 / 128 | 58.6 % | 84.6 % |
| VA50 0.20 | 2026121120 | 384 (0) | 197–52–135 | 0.581 (0.023) | +56.6 (16.7) | 113.8 / 110 | 41.9 % | 86.5 % |
| VA50-seedB 0.20 | 2026121121 | 384 (0) | 203–37–144 | 0.577 (0.024) | +53.8 (17.1) | 113.7 / 111 | 41.4 % | 90.4 % |
| `run_VS2diag` 0.20 | 2026121010 | 191 (1) | 82–29–80 | 0.505 (0.033) | +3.6 (23.2) | 125.7 / 113 | 52.1 % | 84.4 % |
| VA60 0.20 | 2026121120 | 384 (0) | 216–51–117 | 0.629 (0.023) | +91.6 (17.0) | 119.6 / 108 | 39.3 % | 86.7 % |
| VA67 0.20 | 2026121120 | 384 (0) | 224–52–108 | 0.651 (0.022) | +108.3 (17.2) | 115.8 / 109 | 39.3 % | 86.5 % |
| VD60 0.20 | 2026121120 | 384 (0) | 203–47–134 | 0.590 (0.023) | +63.1 (16.9) | 114.4 / 111 | 41.1 % | 87.8 % |

VA50 pooled by the registered rule, 959 scored games per regret: **0.394 (SE 0.015) at 0.10**, −75.1 Elo (SE 10.6); **0.564 (SE 0.015) at 0.20**, +44.8 Elo (SE 10.6).

**Against VA50 on the meter** (net Elo = mean over the two regrets; unpaired), beside the outside ladder:

| Net | Meter − VA50 | Outside, 100 sims | Outside, 256 sims | Meter / outside 256 |
|---|---|---|---|---:|
| VA60 (reported only, never in M) | +28.4 [+0.9, +56.0] | +19.3 [−5.0, +43.6] | +37.3 [+13.3, +61.2] | 0.76 |
| VA67 | **+51.6 [+24.1, +79.0]** | +36.2 [+12.8, +59.6] | +81.8 [+58.8, +104.9] | 0.63 |
| VD60 | **+17.0 [−10.4, +44.4]** | +35.7 [+11.9, +59.6] | +84.9 [+61.3, +108.5] | 0.20 |

Per regret against VA50's pooled score (Elo, unpaired):

| Regret | VA60 | VA67 | VD60 |
|---|---|---|---|
| 0.10 | +10.1 [−28.5, +48.6] | +39.6 [+1.6, +77.7] | +15.7 [−22.8, +54.1] |
| 0.20 | +46.8 [+7.6, +86.1] | +63.5 [+24.0, +103.1] | +18.3 [−20.7, +57.3] |

The meter orders the VA line VA50 < VA60 < VA67, as the outside ladder does.

**What TRACKS establishes and what it does not.**
- **It establishes** that one pooled contrast, the mean of the two strong nets against VA50, has a lower bound above zero (+12.3). The meter moves in the right direction for that contrast.
- **It does not establish the meter's scale.** M is 0.95 of the outside 100-sim step but 0.41 of the 256-sim step. The registered bar is the 100-sim step, and nothing here says which depth the meter's Elo corresponds to.
- **It does not establish that the meter ranks nets the way the outside ladder does.** VD60 − VA50 alone is not resolved on the meter (+17.0 [−10.4, +44.4]), while the outside ladder puts VD60 level with VA67 (+0.5 at 100 sims, −3.1 at 256). On the meter, **VA67 − VD60 = +34.6 [+1.8, +67.4]** (SE 16.7, unpaired).
  - Per regret, paired by game on the shared seed-A openings and seats, the score difference is +0.034 (SE 0.033) at 0.10 and +0.061 (SE 0.032) at 0.20.
  - This record reports the disagreement and does not explain it.

**VA50's seed-to-seed spread.** Each cell's score is tested against the weighted mean using its own game-level SE (Cochran's Q, χ² with 2 df).
- **At 0.20:** 0.581 / 0.577 / 0.505 (seeds A, B and Amendment 1's). Q = 3.89, p = 0.14. Amendment 1's 192-game cell sits 1.85 and 1.74 SE below the two 384-game cells, which agree with each other (z +0.12).
- **At 0.10:** 0.398 / 0.380 / 0.411. Q = 0.71, p = 0.70.
- Both spreads are inside binomial noise at the 5 % level.

**Mechanism readings (game shape).**
- At 0.10 the cells adjudicate 52–59 % of games by tablebase, with plies averaging 125–137. At 0.20 the played cells adjudicate 39–42 %, with plies averaging 114–120.
- Amendment 1's 0.20 cell, the low one of VA50's three, has 52.1 % adjudicated and 125.7 mean plies. That is the 0.10 cells' shape rather than the other 0.20 cells'.
- Decisive share is 84–90 % everywhere.
- These are readings only.

**Resolution as an in-loop progress signal** (the owner's "independent progress meter" question).

**The arm reads the meter through its controller, so the fixed-regret numbers below are a best case.** The controller holds the score near .50 by moving the regret, so the in-loop meter reads progress through the regret trajectory and the curve's slope, not through a fixed-regret score. The applicable figure is the registered controller simulation's: about +50–60 Elo over ten generations at 2σ. Also, in the loop the net trains on its own ruler's games (the HARM hypothesis and "What the stage cannot show"). Nothing measured here covers that case.

**Every threshold below is in METER Elo.** The conversion from meter Elo to outside Elo is unknown. This stage read 0.95 of the outside 100-sim step and 0.41 of the 256-sim step. A gain of +37 outside (256 sims) per ten generations would be about +15 on the meter at 0.41. That is below every threshold in this paragraph: an OLS trend over ten generations has power 0.13 for it, and needs about 23 generations for 0.8.

**The best case, from the sealed cells.**
- **Per-generation SE.** The ten played cells' per-game score SD is 0.4535 (draws as half points). At the arm's 384 Stockfish games per generation, a reading at a fixed regret near score .50 has SE 0.023 in score, about **16.1 meter Elo per generation**.
- **Two single generations.** A difference has SE 22.7, so LB95 > 0 needs an observed difference above about +45. A true +35 step between two single generations shows with power 0.34.
- **Two nets that each stay fixed,** each read over k generations' games, with a true +35 step between them: power 0.59 at k = 2 and 0.87 at k = 4 (8 generations in all).
- **A steady gain.** The estimator is an OLS trend over the per-generation readings, and the test is LB95 > 0 on the cumulative gain.
  - The generation counts where that LB95 is first expected to clear zero have only about even odds: power 0.59 at 10 generations for +3.9 per generation (+35 over 51–60), 0.55 at 10 for +3.7, 0.51 at 15 for +1.9.
  - **For power 0.8:** about **12 generations at +3.9** meter Elo per generation, **13 at +3.7** and **19 at +1.9**.

**The curve's slope.** VA50's pooled curve between regret 0.10 and 0.20 is **1,199 meter Elo per unit of regret [905, 1,492]**, an interval that contains the simulation's 950.
- All four nets together give **1,313 (SE 101) [1,115, 1,511]** (inverse-variance weighted; the four slopes are mutually consistent, Q = 2.14, 3 df, p = 0.54). That interval excludes 950.
- **The two readings are not independent of the simulation's input.** The 950 fit used Amendment 1's 0.10 and 0.20 cells, and those two cells are now pooled into VA50.
- Stage 1 measures the curve on seven cells before the arm starts.

**Disk.** The stage wrote ten cells, 655 MB, under `run_VS3meter/`. The banked analysis directory is about 37 kB.

## Verdict (2026-12-12): **HARM AT ONE DEPTH**, not adopted, by the registered rule

The arm invocation (`run_VS3.sh`, no argument) ran 2026-12-12 01:11:52 → 05:54:22 EST (4.71 h) in one attempt
(`run_VS3  attempt 1 rc=0`). It logged no INVALID, no exit 13, no retry and no flag.

- **Before stage 2.** The meter stage was re-derived from its 12 sealed cells (METER TRACKS, nothing played), the 40
  control cells were valid, and Amendment 1's six MultiPV-6 cells passed `old-check`. Stage 1 played its four new
  cells (0.15, 0.25, 0.30, 0.40) between 01:12:38 and 01:19:52. The fit equals the raw cells (.298, .411, .482, .505,
  .609, .742, .867 at 0.05 … 0.40; monotone, no flag), so the start is **0.189**, bootstrap 95 % [0.134, 0.217].
- **VS51–60.** Each generation passed validity. The collect-time check read 1.139 (bar 1.5). The range check held
  every generation (lowest regret 0.129). Every meter generation was usable (0 of 384 unresolved each time, bestmove
  fallback 0).
- **The interim** (VS55 − VA55, pairs [0, 400)) said CONTINUE.
- **The final cells.** Both nets were in band on the deciding rungs over all 800 pairs, so no fallback rung was played.
- `run_VS3next/rule.json` reads word HARM AT ONE DEPTH.

**The word, mechanically.** The rule's first clause that holds:

- UNREAD: no. Both depths read on the deciding rung.
- HELPS (LB95 > 0 at both depths): no. The lower bounds are −51.7 and −11.1.
- HARM (UB95 < 0 at both depths): no. The upper bounds are −2.5 at 100 sims and +36.5 at 256.
- **HARM AT ONE DEPTH (UB95 < 0 at exactly one depth): yes**, at 100 sims.

| Deciding reading, VS60 − VA60, 800 pairs | Score VS60 / VA60 | Difference (paired delta method) |
|---|---|---|
| 100 sims vs e1750 | 0.5228 / 0.5616 | **−27.1 [−51.7, −2.5]**, SE 12.6 |
| 256 sims vs e2050 | 0.6475 / 0.6306 | **+12.7 [−11.1, +36.5]**, SE 12.2 |

**Registered consequence (verbatim, "The rule"):** "**HARM or HARM AT ONE DEPTH (or KILLED):** not adopted. The next
candidate is the meter-only variant, `--sf-opponent-no-train-rows`, where the games are played and metered but not
trained on." Amendment 2 kept it: "A meter-only run (`--sf-opponent-no-train-rows`) stays the registered next candidate
if the arm reads HARM, HARM AT ONE DEPTH or KILLED." So the 10 % share with its rows trained is **not adopted**.
Whether to run the meter-only variant is the coordinator's call; my recommendation is under "The meter as a progress
instrument".

**What this does not show.**

- **Not that training on the Stockfish games costs strength.** It shows one contrast between two single nets: VS60
  read below VA60 against e1750 at 100 sims, with an upper bound 2.5 Elo below zero. At 256 sims the point estimate
  is +12.7, and the interval admits a gain or a loss of about the same size. By the power table, a true zero at both
  depths reads HARM AT ONE DEPTH 5 % of the time.
- **Not the registered HARM mechanism.** The value-bias reading moves the other way (below).
- **Not a strength claim of any kind,** for or against.

### How the numbers were checked

I re-derived every deciding number, every reported Stockfish and direct-match reading, the outside − direct gap, the
meter, the conversion readings and the rows from frozen copies of the sealed files, with `rederive_vs3.py`. It uses
the standard library only, imports no bank rule file, and implements the estimators from this record's definitions.

**Checks made before a cell is read:**

- the cell's recorded net sha equals the net's sealed `model_avg.pt` sha, hashed from the bank (VS60 `82c18d4d…`,
  VA60 `9f645786…`, VS55 `428bd011…`, VA55 `9a4050f3…`, VA50 `be6a165c…`);
- the opponent is the pinned binary (`2764e7ef…`) at `go nodes 4096` with the rung's `UCI_Elo`;
- the pair offset and pair count are right;
- every game's opening id equals the ladder file's row at its pair id;
- both colours of every pair were played;
- each cell has exactly one sealed copy in the read directories.

All 1,215 input copies were hashed against the bank originals at copy time: 0 mismatches.

**VA60's cells are the same sealed files the VG verdict read.** Its 16 deciding cells are the fork's (`run_VAnext`,
chunks 0–7 at each depth), and all 64 of their `DONE`, games, settings and summary files have the same sha256 as in the
VG verdict's input list. They were not replayed. VS60's and VA60's cells were played by the same ladder pin
(`e1ee5c606`).

**Result: everything reproduces.** Every number in the driver's lines agrees with the re-derivation to the printed
precision. Nothing failed to reproduce.

| Reading | Driver (`arms.log`) | Re-derived (delta method) | Re-derived (pair bootstrap, 4,000) |
|---|---|---|---|
| **100 sims: VS60 − VA60** | **−27.1 [−51.7, −2.5]**, SE 12.6 | −27.13 [−51.73, −2.53], SE 12.55 | [−52.31, −3.05] |
| **256 sims: VS60 − VA60** | **+12.7 [−11.1, +36.5]**, SE 12.2 | +12.71 [−11.12, +36.54], SE 12.16 | [−11.12, +36.51] |
| Interim VS55 − VA55, [0, 400) | −22.4 [−55.1, +10.3] / −10.6 [−43.9, +22.7] | −22.44 [−55.14, +10.25] / −10.65 [−43.95, +22.66] | |
| VS60 − VA50, [0, 800) | −7.8 [−31.7, +16.0] / +50.0 [+26.7, +73.3] | −7.84 [−31.73, +16.04] / +50.01 [+26.70, +73.31] | |
| Direct VS60 vs VA60, 100 sims (pentanomial 94/27/172/17/90) | +7.8 [−16.0, +31.7] | +7.82 [−15.98, +31.70] | |
| Direct, 256 sims (pentanomial 96/39/163/32/70) | +25.7 [+2.7, +48.9] | +25.67 [+2.65, +48.91] | |
| Gap outside − direct, 100 sims | −35.0 [−68.6, −0.9] (driver's bootstrap) | −34.95, analytic [−69.18, −0.72] | own bootstrap [−68.31, −0.52] |
| Gap outside − direct, 256 sims | −13.0 [−46.2, +21.8] | −12.96, analytic [−46.14, +20.22] | own bootstrap [−45.94, +18.95] |
| Both depths, mean gap | −24.0 [−47.1, +0.2], "not resolved" | −23.96, analytic [−47.79, −0.12] | |
| Meter scores, regrets, conversion, rows, updates, collect times | as logged | identical, from `games.jsonl`, `stockfish_opponent.json`, `stats.json` and the train manifests | |
| Stage-1 start / implied gain VS59 − VA50 | 0.189 / −9 [−58, +41] | 0.189 (isotonic refit from the ten cells' games) / −8.5 [−58.2, +41.2] | |

The direct pentanomials were counted from the per-game logs and equal each block's `results.jsonl`.

**One interval sits differently, and the word does not change.** The both-depth mean gap's analytic interval
[−47.79, −0.12] just excludes zero. The driver's registered bootstrap [−47.1, +0.2] just includes it and prints "not
resolved". That reading is reported only, and the driver's estimator is the registered one.

### Reported only (decides nothing)

| Reading | Pairs | 100 sims (e1750) | 256 sims (e2050) |
|---|---|---|---|
| Interim VS55 − VA55 (CONTINUE) | [0, 400) | −22.4 [−55.1, +10.3] | −10.6 [−43.9, +22.7] |
| VS60 − VA50 (gain from the fork point) | [0, 800) | −7.8 [−31.7, +16.0] | +50.0 [+26.7, +73.3] |
| VA60 − VA50 (VA's 51–60 gain) | [0, 800) | +19.3 [−5.0, +43.6] | +37.3 [+13.3, +61.2] |
| Direct VS60 − VA60 (2 × 200 pairs per depth, seeds 2026120602 / 2026120603) | 400 | +7.8 [−16.0, +31.7] | +25.7 [+2.7, +48.9] |
| Outside − direct gap (driver) | | −35.0 [−68.6, −0.9] | −13.0 [−46.2, +21.8] |

**Loop matches** (the driver's lines, not re-derived; 100 sims, 200 pairs). The steps against the previous generation,
51–60, sum to −20.0 and alternate in sign through generation 59 (−38.4, +33.1, −3.5, +11.3, −13.9, +16.5, −17.4, +20.0, −21.7, −6.1). The
averaged net beat its raw final in every generation (+38.4 to +171.7). `vs_back5` at 256 sims read +22.6 (51) and
+7.8 (56).

### Where VS60 sits among VA50's descendants (reported only; not registered)

These are the sealed cells of every net from VA50 that the ladder has read on the same 800 pairs and rungs. No new cell
was played. Each net is read against VA50 with the paired estimator above; "VS60 − net" is paired on the same pairs.

| Net (generations from VA50; recipe) | Net − VA50, 100 sims | Net − VA50, 256 sims | VS60 − net, 100 sims | VS60 − net, 256 sims |
|---|---|---|---|---|
| VA60 (10; main line) | +19.3 [−5.0, +43.6] | +37.3 [+13.3, +61.2] | −27.1 (deciding) | +12.7 (deciding) |
| VA63 (13; main line) | +2.8 [−20.6, +26.2] | +56.7 [+33.0, +80.4] | −10.7 [−34.7, +13.3] | −6.7 [−30.5, +17.1] |
| VA67 (17; main line) | +36.2 [+12.8, +59.6] | +81.8 [+58.8, +104.9] | −44.0 [−68.5, −19.6] | −31.8 [−56.1, −7.6] |
| VD60 (10; 256-sim collect) | +35.7 [+11.9, +59.6] | +84.9 [+61.3, +108.5] | −43.6 [−68.0, −19.2] | −34.9 [−58.9, −10.9] |
| VF60 (10; more fast moves) | +4.1 [−18.9, +27.2] | +52.4 [+28.9, +75.9] | −12.0 [−35.3, +11.3] | −2.4 [−26.6, +21.8] |
| VFE60 (10; VF at equal rows) | +35.0 [+10.9, +59.2] | +60.3 [+36.3, +84.3] | −42.9 [−66.8, −19.0] | −10.3 [−34.9, +14.2] |
| VG60 (10; resign) | +32.6 [+9.6, +55.6] | +62.5 [+38.7, +86.3] | −40.4 [−64.4, −16.5] | −12.5 [−36.7, +11.7] |
| VG62 (12; resign) | +4.8 [−18.5, +28.1] | +50.7 [+26.5, +74.9] | −12.6 [−35.6, +10.3] | −0.7 [−24.1, +22.7] |
| **VS60** (10; this arm) | **−7.8 [−31.7, +16.0]** | **+50.0 [+26.7, +73.3]** | | |

- **At 256 sims VS60 (+50.0) is level with VF60 (+52.4) and VG62 (+50.7)** and above VA60 (+37.3), the lowest of
  the ten- to twelve-generation nets there. VG60, VFE60 and VD60 read higher (+60.3 to +84.9).
- **At 100 sims VS60 is the lowest of all nine.** Three nets read within 13 Elo of it, none resolved: VA63, VF60 and
  VG62.
- **VA60 has the flattest depth profile of the nine.** Its 100-sim reading minus its 256-sim reading, both against
  VA50, is −18.0. The other eight read −25.3 (VFE60) to −57.9 (VS60). The same line moves through that range within
  three generations: VA60 reads +19.3 / +37.3 and VA63 +2.8 / +56.7.
- So the deciding contrast pairs the net with the steepest profile against the net with the flattest. That is
  arithmetic on these cells, not a measured cause.

### Mechanism (the owner's requirement: every generation verdict carries one)

**Measured.**

**1. The registered HARM mechanism is not supported.** The hypothesis: outcomes against an opponent that throws away
won positions inflate the value targets, so VS's value head becomes over-optimistic on its own self-play positions. It
predicts VS60 − VA60 > 0 in bias (predicted − realised) and in NLL, beyond the floor VF60 − VA60. The driver's reading
(on the GPU; held-out self-play rows of generations 56–60, Stockfish games excluded):

| Rows (held-out self-play, gens 56–60) | VS60 − VA60 bias | VF60 − VA60 bias (floor) | VS60 − VF60 bias | VS60 − VA60 NLL |
|---|---|---|---|---|
| `run_VA` (21,800 rows, 946 games; neither VS60 nor VF60 at home) | −0.0096 [−0.0123, −0.0069] | −0.0003 [−0.0028, +0.0021] | **−0.0092 [−0.0119, −0.0065]** | −0.0004 [−0.0075, +0.0067] |
| `run_VS3` (20,479 rows, 867 games; VS60 at home) | −0.0106 [−0.0136, −0.0077] | | | +0.0021 [−0.0042, +0.0084] |
| `run_VF` (15,562 rows, 1,355 games; VF60 at home) | | −0.0094 [−0.0117, −0.0070] | | (floor NLL −0.0009 [−0.0070, +0.0052]) |

I re-derived this reading on CPU from the sealed weights (`value_bias_cpu.py`; the VS pin's own row loader, hold-out
function, forward and checkpoint loader from a detached checkout of `4acb64300`, with my own selection, clustering and
differences). Every number in the table reproduces to four decimals, row and game counts included; 1,840 Stockfish-game
rows fell in the hold-out on `run_VS3` and were excluded. As an added reading that is not
registered (the registered reading uses self-play rows only), the script also scored those 1,840 held-out
Stockfish-game rows (120 games): realised mean −0.285, VS60 predicts −0.043 and VA60 +0.014, so
**VS60 − VA60 = −0.057 [−0.072, −0.042]** there. Both nets are over-optimistic on these positions, VS60 by less.

- **On the neutral rows,** VS60 is *less* optimistic than VF60 by 0.009, with an interval that excludes zero. The
  floor there is zero (−0.0003). The sign is the opposite of the prediction.
- **On home rows,** VS60 − VA60 (−0.0106) is the same size as the floor's home reading VF60 − VA60 (−0.0094). That
  is consistent with an ordinary home advantage and nothing beyond it.
- **No NLL difference is resolved on any row set** (all within ±0.003, every interval spans zero).
- So no row set shows VS60 over-optimistic, and none shows it worse calibrated beyond the floor.

**2. What the Stockfish games put into the value target.** DeepFin's rows from the 3,840 Stockfish games of VS51–60:

- **52,101 rows, 6.2 % of VS's rows.** Their value-target mean, pooled, is **−0.166**, and −0.079 to −0.277 per
  generation, while DeepFin *scored* 0.515 in those games.
- **The cause is game length.** DeepFin's wins are short: 1,695 games of 94.7 plies on average, 10.0 rows each. Its
  losses are long: 1,581 games of 147.6 plies, 16.2 rows each. Draws run 154.8 plies with 17.1 rows each. That is
  consistent with Stockfish's handicapped blunders ending DeepFin's wins quickly; its losses come after long games.
- **The size of the effect.** At 6.2 % of the rows, these rows move a generation's mean value target by about
  **−0.011**, against what the self-play rows alone would give. That equals, within its interval, the neutral-row
  pessimism VS60 − VF60 = −0.0092.
- **Checked from the shards.** Every one of the 52,101 rows was read back from `run_VS3`'s shards: the row counts
  equal `games.jsonl`'s in every generation, every row's `wdl_target` is DeepFin's game result, and the per-generation
  means equal those above (generation 51 −0.095 … generation 60 −0.277; range −0.079 to −0.277). The self-play held-out rows' realised mean is +0.011 to +0.021 (by
  source), so the shift against self-play rows alone is 0.062 × (−0.166 − 0.013) ≈ −0.011.

**3. The Stockfish games themselves** (per generation, re-derived):

- DeepFin scored 0.440–0.564 at regret 0.129–0.189.
- Games ran 117.9–132.7 plies on average. 41–53 % were tablebase-adjudicated and 83–88 % were decisive.
- 28.5–32.7 % of Stockfish's replies were not its rank-1 move.
- 366–380 of 384 games per generation contain at least one Stockfish pick of claimed regret ≥ 0.05. The registered
  "picked vs the rest" split therefore compares nearly all games with 4–18, and it says nothing.
- At generation 60, DeepFin's 0.440 came with Black scoring 0.370, against 0.510 with White.

**4. Rows and updates.** VS 51–60 stored 840,122 rows against VA's 864,606 (0.972×). It trained 3,125 updates against
3,209 (0.974×, 309–318 against 318–327 per generation). Its collect time was 3,938 s against 3,623 s (1.087×; per
generation 1.022–1.151).

**5. The ladder games, VS60 against VA60.**

- **At 100 sims** VS60 loses more games: W / D / L 0.501 / 0.043 / 0.456 against 0.539 / 0.044 / 0.416. Draws are
  equal, and its wins are shorter (85.7 against 91.5 plies).
- **At 256 sims:** 0.613 / 0.070 / 0.318 against 0.603 / 0.055 / 0.342.
- **No stratum carries the 100-sim deficit.** By colour: White −34.3 [−68.2, −0.4], Black −20.4 [−54.4, +13.6]
  (Q p = 0.57). By book: p = 0.75. By chunk of 100 pairs: p = 0.70.
- By the opening's first move the spread is larger: 1.c4 −83.6, 1.d4 −52.4, 1.e4 −13.1, 1.Nf3 +60.0, other −2.9
  (Q = 9.1, 4 df, p = 0.059). That is one of four post-hoc groupings and is not significant after any correction for
  them. At 256 sims the same groups read +38.1 / +34.4 / −14.0 / −10.5 / +43.1 (p = 0.37).

**6. The two rulers disagree at 100 sims.** Self-play has VS60 level with or above VA60: direct +7.8 at 100 and +25.7
at 256. Stockfish has it below at 100: −27.1. The gap at 100 is −35.0 [−68.6, −0.9]. Earlier arms on this ladder
showed gaps of the same size in both directions:

- VF: both-depth gap +28.7 [+6.1, +52.9];
- VG: −22.9 at 100 sims.

So a one-ruler reading of about ±30 is not unusual here.

**Conjecture (not measured).**

- **The depth split is mostly about the two snapshots' depth profiles.** VS60 reads level with VF60 and VG62 at 256
  sims and about 12 Elo below them at 100 (unresolved). VA60 has the flattest profile of nine
  nets. With τ ≈ 10 Elo of snapshot noise per net, a 100-sim contrast of −27 between these two nets is within what
  snapshot choice moves. VA60 − VA63 on the same cells is +16.5 at 100 sims and −19.4 at 256.
- **The Stockfish rows shift the value head's level down, and they do not inflate it.** The shift is largest where the
  rows come from (−0.057 on held-out Stockfish-game positions) and about 0.01 on neutral self-play rows. The
  neutral-row pessimism and the arithmetic of item 2 agree. Whether a −0.01 level shift costs anything at 100 sims is not tested
  here. A level offset in a value head that only ranks moves within one position should matter little to search.
- **The row and update shortfall** (−2.8 % rows, −2.6 % updates) is small beside arm VF's −29 % / −27 %, which read
  −15.1 / +15.1, unresolved. It is unlikely to explain −27 alone. It cannot be separated from the other changes.
- **Not tested:** whether training against an opponent that blunders changes DeepFin's play against the e1750 rung's
  own strength-limited Stockfish. Nothing here measures it.

### The meter as a progress instrument (reported only; no word)

Generation g's Stockfish games are played by net g − 1. "Meter Elo" is Elo(score) − Elo(VA50's stage-1 curve at the
regret in force). The SE combines the generation's binomial SE with the curve's neighbouring-cell SEs (the registered
approximation). All re-derived.

| Gen (net) | Regret in force → end | Score [Wilson] | Meter Elo vs VA50's curve (SE) |
|---|---|---|---|
| 51 (VA50) | 0.189 → 0.169 | 0.564 [0.514, 0.613] | +44.5 (27.1) |
| 52 (VS51) | 0.169 → 0.169 | 0.523 [0.473, 0.573] | +22.8 (25.5) |
| 53 (VS52) | 0.169 → 0.169 | 0.514 [0.464, 0.564] | +16.4 (25.4) |
| 54 (VS53) | 0.169 → 0.169 | 0.521 [0.471, 0.570] | +21.0 (25.5) |
| 55 (VS54) | 0.169 → 0.169 | 0.496 [0.446, 0.546] | +3.8 (25.4) |
| 56 (VS55) | 0.169 → 0.149 | 0.542 [0.492, 0.591] | +35.5 (25.5) |
| 57 (VS56) | 0.149 → 0.129 | 0.549 [0.499, 0.599] | +48.1 (30.4) |
| 58 (VS57) | 0.129 → 0.129 | 0.491 [0.441, 0.541] | +27.0 (25.3) |
| 59 (VS58) | 0.129 → 0.129 | 0.508 [0.458, 0.557] | +38.7 (25.3) |
| 60 (VS59) | 0.129 → 0.149 (emergency branch) | 0.440 [0.391, 0.490] | **−8.5 (25.4)** |

**What ten generations showed.**

- **The controller moved four times, each by 0.02:** down after generations 51, 56 and 57, and back up after 60 by
  the emergency branch (0.440 + 1.5 × 0.0255 < .50). Regret's OLS slope is −0.0065 per generation, descriptive only.
- **VA50 itself reads +44.5 [−8.6, +97.6] at generation 51.** That is the offset between the loop setting (one in
  ten, training openings) and the stage-1 curve (all-Stockfish, EVAL openings): the registered generation-51 check,
  +0.064 [−0.012, +0.140] in score, not resolved.
- **The registered implied gain VS59 − VA50 is −8.5 [−58.2, +41.2].** Measured against generation 51's own reading,
  which removes that offset, it is −53.1 [−125.8, +19.7]. Beside it, the ladder's VS60 − VA50 reads −7.8 at 100 sims
  and +50.0 at 256 (one generation later; no comparison is registered).
- **The trend.** An OLS trend over the ten readings is −1.2 meter Elo per generation, SE 2.9 from the per-point SEs. Those SEs count the curve's error as independent from generation to generation; it is largely shared, and from the games alone the SE is 1.96 (±34.6 over nine steps).
  That is −10.9 ± 50.4 over nine steps.

**How coarse it is.** A single generation moves the reading by a full step. Generation 60's 0.440 took the reading from
+38.7 to −8.5, a swing of 47 meter Elo between adjacent generations (about 1.9 SE of the difference: both generations were read at regret 0.129, so the curve's error cancels and the difference's SE is 25.2, from the games alone), and it fired the
emergency branch. Each reading has SE ≈ 25 meter Elo: 17.7 from the 384 games, the rest from the curve. The registered
simulation said about ±50–60 over ten generations at 2σ, and the realised trend's interval, between ±35 (games only) and ±50 (curve error counted per point), is of that size. VA's own ten-generation
outside gain (VA60 − VA50 +19.3 / +37.3) is below that resolution even before the meter's compression (0.41–0.95 of the
outside step in the validation stage).

**What the meter costs.**

- **In this arm,** the Stockfish games added 8.7 % to collect time (+31.4 s a generation). Collect + train went
  from 79.9 to 85.8 min over ten generations, and whole generations from 2.79 to 2.92 h (+7.8 min, loop matches
  included).
- **The meter-only variant** would keep that time and drop the 52,101 Stockfish-game rows as well. It would store
  0.911× VA's rows at 1.087× VA's collect time: 0.839× VA's self-play rows per collect-second.
- **The outside ladder,** by comparison: one net's 800 pairs at both depths took 40.6 GPU-min here (the final cells,
  04:46:28 → 05:27:06). That gives SE ≈ 12 outside Elo per depth on a paired difference.

**Recommendation (the coordinator decides).** **Do not queue the meter-only variant as the next in-loop arm.**

- **In the loop it cannot resolve this line's progress.** It reads about ±50 meter Elo over ten generations, against
  a VA step of +19 to +37 outside per ten generations.
- **It reads the collect agent on a scale of unknown conversion.**
- **It costs about 9 % of the rows per generation for the whole run,** on top of the 8.7 % collect time.
- **The outside ladder already resolves about ±24 per depth for about 41 GPU-min per net.**
- **If an independent second ruler is still wanted,** the meter-validation design is the better buy. It uses
  fixed-regret all-Stockfish cells on sealed nets: 2 × 384 games at regret 0.10 and 0.20, 2.8 min per cell as realised
  on 2026-12-11, so about 5.5–6 min per net (gates included). A per-net meter SE ≈ 12 is reachable that way, so a difference between two nets has SE ≈ 17 meter Elo (VA67 − VD60 read 16.7), with no controller, no
  training rows lost and no own-ruler confound. It could be played every ten generations beside the ladder.
- This is a recommendation, not a registered consequence. The registered consequence names the meter-only variant as
  the next candidate.

### Limits

- **Single-generation endpoints on each side.** The deciding intervals cover match noise only. The interleaved record
  registered τ ≈ 10 Elo of snapshot noise per net as its planning value
  ([interleaved arms VE / VW](2026-12-11-rl-scratch-gumbel-interleaved-arms-ve-vw.md), Power). With τ = 10 on each of
  VS60 and VA60, the 95 % spread becomes ±1.96 × √(SE² + 2τ²):
  - −27.1 [−64.2, +9.9] at 100 sims;
  - +12.7 [−23.8, +49.3] at 256.

  Under that model neither depth excludes zero. The registered rule does not include τ, and the word stands as
  registered. The illustration says how far the word extends from these two snapshots to the recipes.
- **800 pairs per depth.** Power at a true −20 at both depths was 0.61 for "not adopted", and at a true zero 0.05 for
  a false HARM AT ONE DEPTH.
- **The depths disagree,** and both are co-primary. The owner's rule is that a strength claim needs both depths
  outside error bars. Neither direction meets it here: −27.1 at 100 and +12.7 at 256.
- **VA60's cells come from the fork session** (2026-12-10). VS60's were played on 2026-12-12 by the same ladder pin
  against the node-limited rungs.
- **The value-bias reading** is the driver's (GPU), re-derived on CPU from the sealed weights as stated above.
  It shares the pin's loader and forward with the driver, so it checks the selection, the arithmetic and the
  sealed weights, not the forward pass itself.
- **Confounds as registered:** the VS pin `4acb64300` against VA's pin (A1), a shared transposition table between
  self-play and Stockfish games in one worker, the Stockfish opponent blunders (about 12 % of replies at regret 0.2
  lose more than 0.2), a time-separated control, and one trajectory and one seed per arm.
- **The meter's curve is VA50's.** It is applied to nets trained on the ruler's own games. The validation stage tested
  sealed nets only.

### Cost (actual)

| Stage | Wall (EST) | h |
|---|---|---|
| First attempt, stage 1 (INVALID) | 2026-12-11 02:38:06 → 02:49:08 | 0.18 |
| Amendment 1, stage 1 + diagnostic (STOPPED at its decision point) | 2026-12-11 10:16:08 → 10:45:45 | 0.49 |
| Amendment 2, meter-validation stage | 2026-12-11 17:07:47 → 17:35:22 | 0.46 |
| Amendment 2, the arm: stage 1 (4 cells) | 2026-12-12 01:12:38 → 01:19:52 | 0.12 |
| — VS51–55 (collect, train, loop matches) | 01:20:33 → 02:52:46 | 1.54 |
| — interim cells (8) | 02:53:32 → 03:13:07 | 0.33 |
| — VS56–60 | 03:13:08 → 04:45:40 | 1.54 |
| — final cells (16) | 04:46:28 → 05:27:06 | 0.68 |
| — direct match (4 blocks) | 05:27:06 → 05:50:59 | 0.40 |
| — value bias + report | 05:50:59 → 05:54:22 | 0.06 |
| **The arm invocation, end to end** | 01:11:52 → 05:54:22 | **4.71** |
| **All four invocations** | | **5.84** |

The GPU was the run's alone throughout; gates and reads between stages are included. Amendment 2's estimate was
≈ 5.3–5.8 GPU-h. The two Amendment 2 invocations took 5.17 h.

### Reproduction

Inputs were copied read-only from the bank to a scratch directory. The scripts ran on CPU only (2 cores, nice 19, the
lint-ci-pin Python 3.13):

```bash
python -I rederive_vs3.py <scratch copy of the inputs> rederive_vs3.json > rederive_vs3.log
PYTHONPATH=<detached checkout of 4acb64300, extensions built> python -B value_bias_cpu.py <the bank, read only> value_bias_cpu.json > value_bias_cpu.log
```

Bank directory `analysis_vs3_verdict_20261212/` (read-only; `SHA256SUMS` sha256 `1bbac48e7179af4fedcdfe97b10172622708a2db07c33cc119a001d61541050b`):

| File | sha256 |
|---|---|
| `README.txt` | `e6f10e9a6bd76686061d2941cffbf37e5ea88e85240f12876c2d301c89970a91` |
| `inputs_sha256.txt` (1,215 input files with bank-relative paths) | `10ab0e7dccbf7991543c4326238ba5d95663920094e70c71570de1b275297a27` |
| `rederive_vs3.json` | `6959a9080299609000161e929c765cd922a8104ee15bce936fbdc38be11b97c1` |
| `rederive_vs3.log` | `84dcdcb676ed72daf5e6dbfc3f672150b6d3d992eb4bf44790631e4890f76571` |
| `rederive_vs3.py` | `d53a53ff12d4766cddbf0dbde2691ebadf9cc3a70c3675e188b8469de5431f31` |
| `value_bias_cpu.json` | `edadbd3ccb70d09ce71c2253e892af232881fc8b2efe713ce387c3e877353864` |
| `value_bias_cpu.log` | `500e5ad6334e7ab3b1c91455a00c6c8acafd060d2dc22d626dad0557a6f5717d` |
| `value_bias_cpu.py` | `c0fcd9fa9cb8be87a322a9aa9e83c2ae4a4fd900f08e6d64516a8067f77d55d0` |
| `vs3_arms_log_lines.txt` (the 341 ` VS3: ` lines of `arms.log`) | `a441725883cc22e0426245aa0dd22a5d79730a301d87a2a4380e0066aff85198` |

**Bank writes by this verdict:** the new directory `analysis_vs3_verdict_20261212/` only, written by a no-clobber copy and
then made read-only. Nothing else in the bank was written.
