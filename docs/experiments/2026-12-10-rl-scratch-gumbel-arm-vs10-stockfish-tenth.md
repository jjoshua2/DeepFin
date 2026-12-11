# 2026-12-10: RL — arm VS10: one game in ten against handicapped Stockfish (a strength meter and a harm screen) from VA50, against arm VA's generations 51–60 (registered; not launched)

Bank: `rl-scratch-gumbel-20261206`. Nothing is launched by this record.

**Sealed values.** #1905 is merged (`1f07ce89f`). #1908, which is #1907 reopened against main after its base branch went away, is merged too. The apparatus is filled with:

- **`VS_PIN`** = main `4acb64300` (`4acb64300261f975c75b44ca8926d9194c442d0e`), main after #1908 merged.
- **`PID_MAX_STEP`** = 0.04. This is the controller's step cap per update, which here is per generation.
- **`PID_EMA_ALPHA`** = 1.0. This is the controller's EMA alpha.
- **`PID_EMERGENCY_EASE_STEP`** = 0.02. This is how far the emergency branch raises regret, capped by the step cap.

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
- **Step cap, EMA alpha and emergency ease step** are `PID_MAX_STEP` = 0.04, `PID_EMA_ALPHA` = 1.0 and `PID_EMERGENCY_EASE_STEP` = 0.02. The controller may move regret anywhere in [0, 1.0].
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

**What plays.** VA50's playing net (its sealed `model_avg.pt`) with VA's collect search unchanged: 100/16 sims, share 0.25, root noise 1.0, `c_scale` 1.0, top-k 16, in-tree twofold, threefold, 6 × 128, `eval_chunk_rows` 512. It plays all-Stockfish collects at the VS pin with these settings:

- `--sf-opponent-one-in 1 --sf-opponent-no-train-rows`, so each cell seals zero rows and zero shards;
- regret ∈ {0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8};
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
- requested nodes all 5,000, with the searched-node mean in [4,900, 5,100];
- bestmove fallback rate ≤ 0.2 %;
- MultiPV 40;
- at regret 0, every reply is rank 1 with zero realised regret;
- **every registered calibration key and every off key is present at its value** (an absent key fails), and every other key equals VA51's.

**Reported per cell:** score with SE and Wilson interval, unresolved share, W/D/L by colour, mean rank and mean realised regret.

**The owner's question is the zero-regret cell,** reported as a reading.

**Starting regret: the registered rule** (`vs10_rule.py start_from_fit`). It fits; it does not pick a crossing.

1. Fit a **weighted isotonic regression** (pool adjacent violators) of score on regret over the seven cells, weighted by scored games.
2. The start is the fitted curve's .50 point, linear between grid points, rounded to 3 decimals. A flat stretch exactly at .50 gives its midpoint.
3. If the fit at regret 0 is ≥ .50, start at 0 and flag "no room on the hard side". Nodes stay frozen in this arm.
4. If the fit at 0.8 is < .50, start at 0.8 and flag it; the controller may still raise regret to 1.0. If the fit there is also < .35, the flag is **"controller saturated at the grid's end"**, and the verdict record must say the meter was not usable as designed.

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
| | `sf_opponent_multipv`: 40 |
| | `sf_opponent_workers`: 2 |
| | `sf_opponent_sha256`: `2764e7ef…` |
| | `sf_opponent_pid`: true |
| | `sf_opponent_pid_target`: 0.5 |
| | `sf_opponent_block_games`: 384 |
| | `sf_opponent_pid_max_step`: 0.04 |
| | `sf_opponent_pid_ema_alpha`: 1.0 |
| | `sf_opponent_pid_emergency_ease_step`: 0.02 |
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
- Requested nodes all 5,000, with the searched-node mean in [4,900, 5,100].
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
- **The rate limit bounds the implied gain.** Over nine controller updates, regret can move at most 9 × `PID_MAX_STEP` = 0.36, so the part of the gain the regret can carry is capped by the curve's span over that range.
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
| Stage 1: 7 cells, mostly Stockfish-bound; about 2–3 min each plus gates | ≈ 0.35 |
| VS51–60: VA's realised 15.5 min per generation (24.5 at 51 and 56), collect up to 1.5× | ≈ 2.9–3.4 |
| Interim cells: 8, about 15 min plus gates | ≈ 0.35 |
| Final cells: 16, about 31 min plus gates | ≈ 0.75 |
| Direct match and report | ≈ 0.4 |
| **Total** | **≈ 4.8–5.3** (≈ 5.9 if both depths need fallback cells) |

**Wall-clock.** About 5–6 h after arm VF finishes.

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; installed at sealing)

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

**Launch, after sealing.** Use a script file outside the bank, started by its absolute path:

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
