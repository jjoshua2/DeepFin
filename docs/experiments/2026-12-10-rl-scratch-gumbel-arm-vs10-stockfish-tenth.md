# 2026-12-10: RL — arm VS10: one game in ten against handicapped Stockfish (a strength meter and a harm screen) from VA50, against arm VA's generations 51–60 (registered; not launched)

Bank: `rl-scratch-gumbel-20261206`. Nothing is launched by this record.

**Pending before sealing.** Three values are named placeholders, and every apparatus file refuses while any is unset:

- **`VS_PIN`.** The pin is main after the follow-up PR, stacked on #1905, merges.
- **`PID_MAX_STEP`.** The controller's step cap per update, which here is per generation.
- **`PID_EMA_ALPHA`.** The controller's EMA alpha.

The follow-up PR adds `--sf-opponent-pid-max-step` and `--sf-opponent-pid-ema-alpha`. Their defaults are the production values (0.01, 0.03), and default behaviour is byte-identical. The PR also simulates the real `DifficultyPID` to choose one (step, alpha) pair for a design with one 384-game observation per generation.

When it merges, this record gets the values, the simulation table, the identity rerun at that pin and the installed hashes, in a follow-up commit.

## Question, hypothesis, design

**The owner's ask.** About 10 % of the scratch loop's games against handicapped Stockfish, "just enough to keep it calibrated for strength and have an independent progress meter", at the original opponent budget: 5,000 nodes, MultiPV 40.

**The owner's second question.** Does unhandicapped 5,000-node Stockfish stay out of reach? Stage 1 answers it as a reported reading.

**Two purposes, kept apart:**

- **A harm screen (decides).** Does training on a tenth of the games against Stockfish, with the controller holding the score at .50, cost strength against arm VA? The outside ruler decides it.
- **A meter (reported only).** This is the per-generation score against Stockfish at the regret in force, plus the regret trajectory. It is an in-loop progress signal, and it is judged by whether it agrees with the outside ruler.

**Arm VS10.** VA50 continues for ten generations, VS51–60. Nets are named VS51 … VS60; the run is `run_VS`. It uses arm VA's settings, trainer recipe and averaging exactly: 3840 games, 6 × 128, 100/16 sims, full-search share 0.25, value-head LR ×0.25, `w_wdl` 0.25, tail average. Added to that:

- **`--sf-opponent-one-in 10`.** In every group of 20 doled games per worker, the last two are against Stockfish, DeepFin White then Black. That is 384 Stockfish games per generation.
  - 5,000 nodes, MultiPV 40, `--sf-opponent-workers 2` (12 single-thread engines).
  - The pinned binary has sha256 `2764e7ef…`.
- **DeepFin's rows from those games are trained** (train rows on). Stockfish-seat value rows are off, and hard resign is off.
- **The controller is on at target .50** (`--sf-opponent-pid --sf-opponent-pid-target 0.5`). Only the regret lever moves; nodes stay frozen at 5,000 and `--sf-opponent-pid-nodes` is off.
- **One block of 384 Stockfish games per generation** (`--sf-opponent-block-games 384`). The block is the generation, so there is one process round and one drain, the same shape as VA. The controller gets one observation per generation, with a sample floor of B/2 = 192.
- **Step cap and EMA alpha** are `PID_MAX_STEP` and `PID_EMA_ALPHA` (pending).
- **Starting regret** is set by stage 1's registered rule; no human chooses it.

**Control.** Arm VA's generations 51–60 as the [after-extension-3 run](2026-12-10-rl-scratch-gumbel-after-va-extension-3.md) plays them. VA55's interim cells and VA60's cells are reused and never replayed. VA50's cells are extension 3's. There is no second control run (see "Pin").

**Why one block per generation.** An earlier draft had blocks of 96, giving 4 controller updates per generation. In this code every block is its own process round: 6 respawns, plus a drain while the block's longest game finishes. At 96, each worker plays 160 games per block in 128 slots. That gives four drains per generation instead of VA's one. Scaled from VA51/55's collect timings (about 355 s, about 71 s per game slot), the predicted collect ratio was 1.2–1.8×. That defeats "10 % without a slowdown". With one block, the collect-time stop measures the Stockfish CPU cost alone.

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

- it played VA50's sealed average and the calibration openings, at the VS pin with a clean tree;
- regret is fixed with no controller, and every block is at it;
- 192 games assigned and finished, 96 per colour;
- zero rows;
- requested nodes all 5,000, with the searched-node mean in [4,900, 5,100];
- bestmove fallback rate ≤ 0.2 %;
- MultiPV 40;
- at regret 0, every reply is rank 1 with zero realised regret;
- the collect settings equal VA51's, except the registered calibration set at its values (games, seed, the Stockfish keys). Every other new key sits at its off value.

**Reported per cell:** score with SE and Wilson interval, unresolved share, W/D/L by colour, mean rank and mean realised regret.

**The owner's question is the zero-regret cell,** reported as a reading.

**Starting regret: the registered rule** (`vs10_rule.py start_rule`):

1. If regret 0 scores ≥ .50, start at 0 and flag "the lever has no room on the hard side". Nodes stay frozen in this arm.
2. Otherwise take the lowest-regret adjacent pair of grid cells whose scores bracket .50: one below .50 and the other at or above it, in either order. Interpolate score against regret linearly to .50, round to 3 decimals and clamp to the grid.
3. If no pair brackets .50, use the nearest end, regret 0.8, and state it. If 0.8 also scores under .35, stage 2 still runs from 0.8, flagged **"controller saturated at the grid's end"**. The verdict record must then say the meter was not usable as designed.

## Stage 2: VS51–60

**Stops.**

- The collect-time stop runs after VS51 (below).
- **Interim at VS55** uses pairs [0, 400) on extension 3's read rungs: **KILLED** if VS55 − VA55 has UB95 < −20 at both depths.
- **Final:** VS60's 800-pair cells on the read rungs, with the fallback rung where a contrast net leaves [0.25, 0.75] (as arm VF).

**Validity of every VS generation** (`vs10_rule.py valid`; any failure: INVALID, exit 12).

Arm VA's checks, at the VS pin:

- value head ×0.25 applied on every update, and `realised_w_wdl` 0.25;
- an exact-once schedule with 2 presentations;
- a tail average over every update, sealed;
- the train restored g−1's raw model, and the collect played g−1's average;
- SearchConfig 100/16/0.25;
- every stored row is a 100-sim full-search row with a policy target;
- train settings identical to VA's same generation.

Plus the Stockfish checks:

- **Realised Stockfish games = 384.** All are assigned and finished. Read from the game receipts: exactly one White and one Black Stockfish seat per group of 20, at indices 18 and 19.
- **One block of 384**, nodes 5,000 and MultiPV 40.
- **Realised nodes:** requested all 5,000, with the searched-node mean in [4,900, 5,100].
- **Bestmove fallback rate ≤ 0.2 % per generation.** The pilot had 0 fallbacks in 2,574 replies; the rule-of-three 95 % bound is 0.12 %.
- **Controller restored from the previous generation's seal.**
  - For VS52 onward: the collect's `stockfish_controller_parent` input is the previous collect's sealed `stockfish_opponent.json` sha256. The start state equals the previous end state, and the block's regret equals the previous end regret.
  - For VS51: there is no parent (VA50's collect has no controller), and it starts fresh at the stage-1 start.
- **The controller's realised step** (end regret minus the regret in force) is at most `PID_MAX_STEP`. This is the consumer-side proof that the step cap took effect. When the follow-up PR lands, its sealed record of the step and alpha is checked too.
- **The controller is the regret lever only, at target .50.**
- **Train rows on:** the receipts of the Stockfish games carry rows > 0 (the collect's own count of retained rows).
- Hard resign off.

**run_config check.** The run's `run_config.json` changes are arm VA's three plus exactly one, made at VS51 by the launcher's `ALLOW_CHANGE`. That one holds only registered Stockfish keys, at their registered values. A CPU run at #1905's head confirms that a change records only the keys that differ from their defaults.

**The registered settings set:** every key in VA's same-generation collect manifest must be equal, and the new keys are of two kinds.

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
| | `sf_opponent_pid_max_step`: `PID_MAX_STEP` |
| | `sf_opponent_pid_ema_alpha`: `PID_EMA_ALPHA` |
| At their off values | `sf_opponent_value_rows`: false |
| | `sf_opponent_no_train_rows`: false |
| | `sf_opponent_pid_nodes`: false |
| | `resign_threshold`: null |
| | `resign_consecutive`: 1 |
| | `resign_min_ply`: 0 |
| | `resign_playthrough`: 0.1 |
| | `resign_false_max`: 0.05 |

Any other differing key is INVALID.

**Collect-time stop, after VS51.**

- The reading is VS51's collect `active_seconds` / VA51–60's mean. VA's realised collect time is about 353–368 s.
- If it is above **1.5**, the run is **STOPPED, exit 13**. VS51 is kept, nothing more is trained, and the coordinator decides.
- **CPU budget assumption:** 6 collect processes, 12 single-thread Stockfish engines and the owner's other jobs share 32 cores.
- **Estimate.** About 26,300 replies at about 85 ms each is about 37 core-minutes, or about 3.1 min of ideal reply work over 12 engines. Replies are asynchronous (`submit_async_curriculum_move_queries`), so they overlap network play.
- The worker-finish spread and the slowest worker are logged every generation beside VA's.
- **"Material" for the persistent-worker follow-up** means that the collect-time excess over VA's is above 10 % of VA's collect time. With one block there is no respawn term to separate.

## The rule (decides): a harm screen

**Primary.** VS60 − VA60 through Stockfish on extension 3's read rungs (e1750 at 100 sims, e2050 at 256; fallbacks e1900 / e2200), 800 pairs per depth. It uses `anchor_rule`'s paired delta method by opening pair, with the band [0.25, 0.75].

**Words**, in order; the first that holds is the word:

1. **UNREAD**: a depth has no reading.
2. **HELPS**: LB95 > 0 at both depths.
3. **HARM**: UB95 < 0 at both depths.
4. **NO EVIDENCE OF HARM**: anything else. This is explicitly **not** "no harm".

**Power.** The table uses extension 2's realised 800-pair paired SEs: 12.2 at 100 sims, 12.4 at 256.

| true VS60 − VA60 at both depths | P(HELPS) | P(HARM) | P(NO EVIDENCE OF HARM) |
|---|---|---|---|
| −60 | 0.00 | 1.00 | 0.00 |
| −40 | 0.00 | 0.81 | 0.19 |
| −30 | 0.00 | 0.47 | 0.53 |
| −20 | 0.00 | 0.14 | 0.86 |
| −10 | 0.00 | 0.02 | 0.98 |
| 0 | 0.00 | 0.00 | 1.00 |
| +10 | 0.02 | 0.00 | 0.98 |
| +20 | 0.14 | 0.00 | 0.86 |
| +40 | 0.81 | 0.00 | 0.19 |

So this screen detects a true deficit of about 40 Elo at both depths with 0.8 probability. It sees 20 Elo only 14 % of the time. **NO EVIDENCE OF HARM is compatible with a real cost of 20–30 Elo.**

The interim kill uses about 400 pairs, with SEs about 17. It fires on a true −40 with probability about 0.05: it stops only a disaster.

**Consequences, pre-stated:**

- **NO EVIDENCE OF HARM or HELPS:** the 10 % share with the controller becomes part of the baseline candidate, for its meter.
- **HARM:** the meter-only variant (`--sf-opponent-no-train-rows`: the games are played and metered, not trained on) is the next candidate.
- **KILLED:** the same as HARM.
- **UNREAD:** report it; the coordinator decides.

## Reported only: the meter and its agreement with the outside ruler

**Per generation and per block** (one block = one generation): the score against Stockfish with SE, the regret in force, realised regret and rank, the unresolved share, and whether the controller adjusted.

**The regret trajectory** across 51–60. This is the OLS slope of the regret in force against generation, with a 95 % t interval. The interval is descriptive: successive generations are not independent, and the controller moves at most `PID_MAX_STEP` per generation.

**The meter-implied gain.** VS60's score at its regret in force is compared with VA50's stage-1 curve, linearly interpolated at that regret. Gain = logit-Elo(VS60's score) − logit-Elo(VA50's interpolated score).

**Agreement with the outside ruler.** The implied gain is compared with VS60 − VS50 through the ladder (VS50 is VA50) at both depths. It is reported as same or opposite sign, and as a ratio, where "rough size agreement" means a ratio in [0.5, 2].

**Also reported:**

- the direct VS60 vs VA60 match: 2 × 400 games per depth, pooled, with outside / direct;
- the loop's own matches;
- generation times.

**Meter caveats.**

- **It measures the collect-time agent.** That agent plays 100/16 sims with root noise on. It is not the 100- or 256-sim agent the ladder measures.
- **It is valid only while search settings are frozen.** Any change to the search settings shifts the meter. A shift looks the same as the net improving.
- **It is partly self-referential.** A net trained on these games is partly trained against its own ruler. That is why the ladder cells and the direct match stay in.

## Pin: option A, a new pin with identity evidence

- **The arm needs code newer than VA's pin `5bc99931f`.** That pin is a local commit on `7617972af`. Main at #1905 is 278 commits later.
- **A backport (option B) was rejected.** #1900/#1905 depend on intermediate refactors (the resign module, the block scheduler, collect record checks). A transplant would be large and error-prone.
- **The pin is option A:** main after the follow-up PR merges.
- **The identity evidence was measured at #1905's head `98bff0967`.** It is rerun at the final pin before sealing.
- **The setup.** CPU only. Both pins' extensions were built fresh in scratch worktrees. The run is VA's exact recipe scaled down: a tiny net, 24 games, 2 processes, 8/4 sims, batch 32, tail average, threefold, in-tree twofold, the production Syzygy pair and the same seed.

**Three comparisons, old pin against new, all identical in substance:**

| Comparison | games / starts / shard arrays | presented, snapshots, `model_avg.pt` | `model.pt` contents |
|---|---|---|---|
| Fresh generations 1–2 on each pin | identical | identical (byte-for-byte) | every record identical |
| A run sealed at the old pin through generation 2, then generation 3 at each pin (the VS situation) | identical | identical | every record identical |
| Fresh generation 1 at max-plies 450 (tablebase adjudication exercised, `tb_adjudicated_share` 0.25 on both) | identical | identical | every record identical |

Notes on the table:

- **Continuation.** The new pin adopted the old run's `run_config.json` with no change and no refusal.
- **What "every record" covers in `model.pt`:** weights, optimizer, scheduler, RNG, zclip, step and arch.
- **The bytes that differ are all metadata:**
  - timestamps and timings: the shard `.zattrs` `generated_at_unix`, `stats.json` timings, manifest times;
  - `model.pt`'s zip root name, which embeds the temp file's PID;
  - new manifest keys at their off values (`resign_*`, `sf_opponent_*`, `doled_stockfish_*`);
  - two new `metrics.json` columns (`grad_norm_matrix`, `grad_norm_total`; trainer commit e3ea38c, metrics only);
  - the git sha and run paths.

**Diff review of what CPU cannot exercise:**

- No evaluator, CUDA-graph or chunking module changed between the pins. In the collect, the evaluator change is a record refactor and refusal wording.
- `tablebase.py` and `mcts/gumbel_c.py` changed only by lazy python-chess imports and a UCI-only `boards=None` option.
- The trainer diff is metrics only.
- The large `uci/*` and `position.py` changes are off the loop's path. Cells run at their own pins.

**Decision rule, fixed now.** If the rerun at the final pin is again identical up to metadata, the result is **A1**: VA60 stays the control and the pin difference is listed in Confounds. If any differing byte touches something a net could learn from or play with, the result is **A2**. That covers rows, targets, search, encoding, sampling order and optimizer state. A2 means:

- a switches-off control VA′51–60 at the new pin, interleaved with VS in blocks of five;
- the primary contrast becomes VS60 − VA′60;
- VA60's cells stay as a reported bridge;
- VA′60 − VA60 is reported in its own right, answering "does the new pin reproduce the old one".

## Cost and wall-clock (estimates)

| Stage | GPU-h |
|---|---|
| Stage 1: 7 cells, mostly Stockfish-bound; about 2–3 min each plus gates | ≈ 0.35 |
| VS51–60: VA's realised 15.5 min per generation (24.5 at 51 and 56), collect up to 1.5× | ≈ 2.9–3.4 |
| Interim cells: 8, about 15 min plus gates | ≈ 0.35 |
| Final cells: 16, about 31 min plus gates | ≈ 0.75 |
| Direct match and report | ≈ 0.4 |
| **Total** | **≈ 4.8–5.3** (≈ 5.9 if both depths need fallback cells) |

**Wall-clock.** About 5–6 h after arm VF finishes. VF is expected around 00:30–01:00, so the VS readout would come about 06:00–07:00 if the gates clear.

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; installed at sealing)

The scratch originals have been built and dry-run. **The files are installed into the bank with their placeholders filled once the follow-up PR merges.** Their sha256 values are recorded here then, and the readiness check pins them.

| New file | Copied from | Role |
|---|---|---|
| `run_VS.sh` | `run_VF.sh` | the driver: control cells, stage 1, `run_VS` build, generations, interim, final, direct, report |
| `check_VS_ready.sh` | `check_VF_ready.sh` | readiness, details below |
| `vs10_rule.py` | new; imports `va_next_rule.py` (unchanged) | stage-1 checks and rule, validity, collect-time, meter, words, power, kill, report |
| `launch_scratch_VS.sh` | `launch_scratch_VF.sh` + `ARM=VS` | the loop at the VS pin with the Stockfish flags |
| `prepare_run_VS.sh` | `prepare_run_VF.sh` | builds `run_VS` from `run_VA`'s sealed generations 0–50 |
| `openings_vs10cal/` | built by a small stdlib script, kept with the analysis | the 2,980 calibration openings, `d8be0059…` |

**What `check_VS_ready.sh` requires:**

- the VS pin worktree at its pin and clean;
- every compiled extension built for the production interpreter (cpython-310) from that tree's own sources, with each build record's artifact and input digests matching the files;
- the xmatch and ladder worktrees at their pins;
- every script sha-pinned, and the calibration openings pinned;
- no placeholder left;
- the after-extension-3 run finished, and arm VF finished (VS queues behind VF);
- this record's PR merged;
- no STOP_ALL, and no other bank stage running.

**Other launcher guards.** The launcher refuses an `ARM=VS` loop in any of these cases:

- placeholders remain;
- `run_VS` was not built by `prepare_run_VS.sh`;
- the collect shape is not VA's;
- `VS_START` differs from `run_VScal/calibration.json`'s start;
- the collect's Stockfish binary is not `2764e7ef…`.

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

## Checks already run (CPU only; ≤ 4 cores, nice 19)

**The real calibration command, with a tiny actor and real Stockfish.** This ran at #1905's head with the pinned binary, production tablebases, 5,000 nodes and MultiPV 40, 8 games per cell (2 processes):

- regret 0 and regret 0.4 each sealed `stockfish_opponent.json`, receipts and **zero rows / zero shards**;
- bestmove fallback 0;
- searched nodes 5,000–5,015 per reply;
- at regret 0, all 172 replies were rank 1 with zero realised regret; at 0.4, 302 of 412 replies were rank 1.

The collect accepted 128 slots per worker with 4 games per worker.

**The VS mechanism across the pin boundary.** A tiny run was sealed at the old pin through generation 2. Generations 3–4 then ran at #1905's head with VS's Stockfish flags (`one-in 10`, MultiPV 40, pid on, small blocks), with `--allow-config-change` at generation 3 only:

- `run_config.json` recorded one change: only the non-default Stockfish keys.
- Generation 4's collect named generation 3's sealed controller summary as its `stockfish_controller_parent`, and that digest matched.
- Stockfish seats sat at indices 18 and 19 of each group of 20, White then Black.
- **Stockfish-game rows were 0 in generation 3.** All four Stockfish games reached that tiny run's 80-ply cap and were unresolved, so their rows were dropped. Generation 4 had 10. This is why the "train rows on" check reads the receipts' retained rows rather than a setting.

**The launcher's Stockfish flags** were parsed by the new pin's own `parser()` and `collect_settings()`. The realised settings were `one_in` 10, regret 0.325, nodes 5,000, MultiPV 40, workers 2, pid on, target 0.5, block 384, `no_train_rows` off and `value_rows` off.

- The two follow-up flags are not parseable until the follow-up PR exists.
- The validation arithmetic holds: 3840 / 6 = 640 games per worker, a multiple of 2N = 20; B = 384 is even; a block of N × B = 3840 indices is the whole generation.

**Driver dry runs.** These used stub banks copied from the finished after-extension-3 stub bank, with the real `run_VS.sh`, `vs10_rule.py` (test controller values 0.02 / 0.2, stub only), `va_next_rule.py` and `anchor_rule.check`. The loop, collect, prepare and match were stubbed. Each row is a scenario with the outcome observed:

| Scenario | Result |
|---|---|
| Everything valid | 40 control cells valid; 7 calibration cells valid; start 0.325 (interpolated between 0.2 and 0.4); VS51–60 valid; collect time 1.146; interim CONTINUE; word read; meter, ladder agreement, direct, loop matches and times reported |
| Calibration: fallback 1 % / wrong checkpoint / unregistered `topk` / a rank-2 reply at regret 0 / wrong openings / 190 games | each **INVALID, exit 12**, before stage 2 |
| VS: a Stockfish seat moved / fallback 0.3 % / searched-node mean 5,200 / controller not restored at VS53 / unregistered `topk` / no rows from Stockfish games / step 0.05 > cap 0.02 / a 16-sim row budget | each **INVALID, exit 12**, the failing check named |
| VS51 collect 600 s vs VA's 357.7 s (1.68) | **STOPPED, exit 13**, before VS52 |
| Calibration curve never reaching .50 (0.8 scores 0.20) | start 0.8, both flags logged ("no bracketing", "controller saturated … meter not usable as designed"); the run continues |
| Regret 0 scores 0.55 | start 0, flag "no room on the hard side" |
| VS55 far below VA55 | **KILLED** at the interim |
| VS60 below VA60 at both depths / above at both | **HARM** / **HELPS** |

**Launcher refusals** were checked on the real file, and on a copy pointed at a stub bank with test values:

- placeholders: exit 9;
- `VS_START` 0.3 against the calibrated 0.325: exit 9;
- `VS_START` unset: exit 9;
- the VS pin worktree missing: exit 9.

**The readiness check** (real file, stub bank):

- **READY** with everything in place.
- **NOT READY** in each of these cases:
  - with the placeholders as registered now;
  - no "VF: finished";
  - a live `arms_VF.pid`;
  - an edited rule file;
  - changed calibration openings;
  - unfilled controller values;
  - an extension whose source differs from its build record.

## Confounds and limits

- **The pin.** VS runs 278 commits later than VA's pin. The difference was measured as metadata-only for switches-off collect and train on CPU; it is rerun at the final pin. The CUDA collect path is covered by diff review only.
  - **The resume and damage paths of the collect changed between the pins** (#1859, #1883 and follow-ups). Any VS generation that is interrupted and resumed is listed.
  - The loop's own arenas run `arena_standard.py` at the VS pin. They are reported only, and the ladder and direct match use their own pins.
- **A time-separated control.** VS runs after VA51–60 and VF, not interleaved. The rungs are node-limited, so box drift touches timings, not readings.
- **Fewer self-play games.** 3,456 of the 3,840 games are self-play, against VA's 3,840. The Stockfish games supply DeepFin rows of a different kind: positions the net reaches against an engine.
- **VS51's training window includes VA50's rows.**
- **The controller's dynamics are the follow-up's choice.** With one observation per generation, the meter's regret moves at most `PID_MAX_STEP` per generation. A start that is off by more than ten steps cannot be corrected inside the arm.
- **The meter is not an independent ruler.** See the caveats above.
- **Stage-1 openings are EVAL rows; stage-2 Stockfish games draw training openings.** The meter-implied gain compares the two.
- **One trajectory and one seed.** Only differences against the same rung are read.
- **The harm screen's power.** It sees a 40-Elo deficit at both depths with 0.8 probability and 20 Elo 14 % of the time. NO EVIDENCE OF HARM is not "no harm".
