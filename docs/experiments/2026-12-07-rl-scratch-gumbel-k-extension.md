# 2026-12-07: RL — does the playout-cap loop keep improving? Arm K extended to generation 21 (registered; launched 2026-12-07 16:15; **READ 2026-12-08: first block STILL IMPROVING, second block UNREAD — ended at generation 19**)

Follow-up to [arm K](2026-12-07-rl-scratch-gumbel-playout-cap.md). Owner request (2026-12-07): "If K still shows
credible gains at its registered endpoint, propose a separate, bounded extension toward generation 20 with fixed rules
for what counts as continued improvement or a plateau. A later plateau would still be useful; one better checkpoint
doesn't show the loop can keep improving."

## What arm K has shown so far (generations 1–8; 9–11 running when this was written)

Step Elo (400 games, 100 sims, each against the previous generation): +336, +191, +298, +242, +115, +138, +80 for
steps 2–8, every one with LB95 > 0. Cross-arm at equal generations: K4 − P4 = +361 [+311, +426], K8 − P8 =
+822 [+700, +∞). Over generations 2–8 held-out value NLL is 0.56–0.70 against training value loss 0.57–0.84 (arm P at
generation 8: 1.39 against 0.18). Arm K's own verdict is written in its record when generation 11 and its cross-arm matches are read.

## Question, hypothesis and control

- **Question**: does the same recipe keep a resolvable gain per five generations for another ten generations, at a
  level far above arm P's? (Arm P's own block, generation 11 vs 6, was +61 [+28, +94]: STILL IMPROVING by the rule
  below, slowly. The rule tests "still gaining at all", not "gaining faster than arm P".)
- **Hypothesis**: it keeps gaining at 256 sims in both five-generation blocks.
- **Control**: none is run. Each block is the net against its own ancestor five generations back, so the comparison
  is within the arm. Arm P's corresponding block (generation 11 vs 6 at 256 sims) was +61 [+28, +94].

## Design

- Arm K **unchanged** (same run directory, pin, seed chain, settings, 3,840 games per generation, each row presented
  twice), continued from generation 11 to generation **21** — 21, not 20, because the loop's own anchored match
  falls every five generations from generation 1 (6, 11, 16, 21).
- The midpoint snapshot at update 125 stays on (diagnostic, reported only).
- **Launch condition**: arm K's verdict at generation 11 is SUCCESS by its own rule. Otherwise this record is
  closed unlaunched.

## Deciding yardstick

The loop's anchored match at generations 16 and 21: the generation-G net against generation G−5, 400 games, **256
sims**, same paired openings and search settings as every other match of the run
(`ARM=K MAX_GEN=21 launch_scratch.sh loop`, arena `vs_back5_s256`). The same match at generation 11 (vs 6), played
inside arm K's registered run, is the reference block.

## Pre-committed rule

Each block (first: generation 16 vs 11; second: 21 vs 16) gets exactly one word, from the banked final of its
256-sim match, in this order of precedence:

1. **REGRESSED**: UB95 < 0.
2. **STILL IMPROVING**: LB95 > 0.
3. **PLATEAU**: UB95 < +50 (the block supports under 10 Elo per generation).
4. **NOT RESOLVED**: anything else (the interval contains 0 and reaches +50 or more).

At 400 games these intervals are about ±33 wide, so in practice an estimate above about +33 reads STILL IMPROVING,
below about +17 PLATEAU, and between them NOT RESOLVED; a block cannot be both STILL IMPROVING and PLATEAU.

**Stopping**: the run stops at generation 16 only if the first block is REGRESSED. After any other first-block word
it continues to generation 21.

**Verdict of the extension** (first block, second block):

| First (16 vs 11) | Second (21 vs 16) | Verdict |
|---|---|---|
| STILL IMPROVING | STILL IMPROVING | KEEPS IMPROVING |
| STILL IMPROVING | PLATEAU | PLATEAU FROM GENERATION 16 |
| PLATEAU | PLATEAU | PLATEAU FROM GENERATION 11 |
| PLATEAU | STILL IMPROVING | FLAT 11–16, IMPROVING 16–21 (no plateau established) |
| REGRESSED | (not played) | REGRESSED FROM GENERATION 11 |
| any other | REGRESSED | REGRESSED FROM GENERATION 16 |
| any pair containing NOT RESOLVED (and no REGRESSED) | | the two block words as they stand; no overall claim |

The verdict also states that the run's `run_config.json` lists exactly one settings change (`snapshot_updates`), since
arm K launches adopt a settings change instead of refusing it.

## Mechanism readings (every generation, reported with the verdict)

Step Elo at 100 sims; training value loss against held-out value NLL; held-out policy CE; KL(target ‖ prior); the
midpoint-versus-final held-out value NLL and policy CE; rows per game; draw rate; collection wall time.

## Recovery and cost

- The run is resumable at every sealed stage; nothing outside its own run directory is written.
- Estimated GPU time: ten generations at 20–29 minutes each end to end (collection is getting slower as games
  lengthen) plus two 256-sim matches ≈ 4.5 hours.
- The launcher also plays generations 16 and 21 against generation 1 at 100 sims. That match is saturated (generation
  6 already won 199 of 200 pairs) and is reported only.

## Confounds

- No control arm: a plateau here does not say which ingredient ran out (net capacity, 100-sim targets, two
  presentations per row, the window). The follow-up arms (each row once; diff focus; value rows per game) are separate
  records.
- 400-game matches at 256 sims resolve about ±35 Elo; a real gain under about 7 Elo per generation cannot be told
  from a plateau by this rule and would be reported as PLATEAU or NOT RESOLVED.
- Step Elo at 100 sims is reported only; it oscillated by ±100 in arm P.

## Launch note (2026-12-07 16:15)

Read from the bank `rl-scratch-gumbel-20261206` (`chain_ext_after_K.sh`, `chain_ext.out`, `arms.log`,
`launch_scratch.sh`, `run_K/timeline.txt`, `run_K/loop/run_config.json`). Times are local (UTC−5).

- **Launched 16:15:33** by the coordinator's conditional chain script `chain_ext_after_K.sh`. Once the arm K driver
  had exited and `arms.log` showed "arm K reached generation 11 with its four cross-arm matches", the script checked:
  (a) arm K's registered rule, that is K11 LB95 > 0 against both P11 and P10 and K's own steps 7–11 summing to
  ≥ +100; (b) the record PR #1839 being merged; (c) no `STOP_ALL` file. It logged "K11 vs P11 LB95 767.523;
  K11 vs P10 LB95 648.612; steps 7-11 sum 390.66…; rule SUCCESS=1". PR #1839 was merged at 14:48 (GitHub), before
  the launch; the script launches only when GitHub reports it merged. Arm K's verdict, SUCCESS, is in
  [its record](2026-12-07-rl-scratch-gumbel-playout-cap.md).
- **Same launcher, pin and settings as arm K generations 5–11**: `ARM=K MAX_GEN=21 launch_scratch.sh loop`.
  `launch_scratch.sh` is unchanged since its 11:57 amendment (before generation 5), at pin `7617972af`. Same run
  directory `run_K/`, so the run continues from generation 11's final checkpoint and optimizer state.
  `run_K/loop/run_config.json` → `changes` still lists exactly one entry, `snapshot_updates` (null → 125, adopted at
  generation 5); the extension start added none.
- **First stage**: generation 12's collect started at 16:16:14 (`run_K/timeline.txt`).
- **Confounds / side jobs**: the coordinator runs short GPU side jobs in the extension's stage gaps: collection
  benchmark cells, midpoint-vs-final matches of generations 8, 11 and 10, and shadow-retrain screens of generations
  8 and 3. They pass the same GPU gate and never run at the same time as a stage. They write nothing into `run_K`
  and do not change the run's data or training; they only delay the next stage. The extension's verdict must
  itemise that lost time, as arm K's verdict does.

## Verdict (2026-12-08): first block **STILL IMPROVING**; second block **UNREAD** (unread, insufficient evidence)

Read from the bank `rl-scratch-gumbel-20261206`:
- `run_K/arenas/g00GG_*/results.jsonl` (candidate and reference sha256 checked against the sealed train manifests);
- `run_K/readout.json`, `run_K/loop/gen_NNNN/{collect,train}/manifest.json` and `train/snapshots/step_125/metrics.json`;
- `run_K/timeline.txt`, `run_K/loop/run_config.json`, `run_K/quarantine/README.txt`, `arms.log`;
- arm S's control match `run_x_K_K/arenas/g0019_K_vs_Kg14_cs1.0_s256/`;
- the side jobs' own logs and output files (`run_K_mid_matches.log`, `run_K_stab.log`, `run_K_vw/`, and the benchmark
  bank `engine-python-to-c-20261207/`).

Times are local (UTC−5). Elo values are quoted as each arena printed them (rounded from the unrounded estimate);
`results.jsonl` stores two decimals, so a stored x.x5 can print either way.

### Rule and verdict

| Block | Reading (candidate minus reference; 400 games, 256 sims) | Word |
|---|---|---|
| First: K16 − K11 | **+46.3 [+11.8, +81.8]** | **STILL IMPROVING** (LB95 > 0) |
| Second: K21 − K16 | not played | **UNREAD** |

The registered verdict table has no row for an unplayed block. So the verdict is the first block's word as it stands,
and no overall claim: neither KEEPS IMPROVING nor PLATEAU FROM GENERATION 16 can be read. The second block is
**unread, insufficient evidence**. It is not deferred, because nothing is scheduled to read it.

**Why the run ended at generation 19.**
- The machine hung during generation 19's collect at ≈ 20:52 on 2026-12-07 and rebooted at 21:33. The last write in
  the partial collect was at 20:51:30.
- After the reboot the owner redirected the GPU to the value-settings arm (arm V) and the averaging arm (arm S).
  Generations 20–21 were deliberately not run.
- Generation 19 was then produced only as arm S's control (`MAX_GEN=19`).
  - A resume of the hang-damaged partial collect, 02:43:49–02:48:20 on 2026-12-08, failed. It hit a zero-length shard
    file left by the hang (`JSONDecodeError`) and sealed nothing.
  - The partial collect was moved unchanged to `run_K/quarantine/gen_0019_hang_20261207/`.
  - Generation 19 was then collected whole from K18, 04:17:28–04:25:31, with the same launcher, seed and settings.
- K19's collect manifest therefore reads `timing_independent: true` and `procs_game_resumed: {}`, like K12–K18. It is an
  ordinary uninterrupted collect, not the resumed collect that arm S's record anticipated.

**Settings**: `run_K/loop/run_config.json` → `changes` still lists exactly one entry, `snapshot_updates` (null → 125,
adopted at generation 5), read on 2026-12-08 after generation 19. Every train and collect manifest of generations 12–19
records git `7617972af`, `dirty: false`.

`run_K/readout.txt` ends with "VERDICT SUCCESS: steps 2-6 LB95>0 … sum steps 2-11 = +1572.9". That line is the loop's
built-in rule from arm P's record. It plays no part in this verdict.

### Strength trajectory (generations 12–19)

| Gen | Step Elo [95 %] (N vs N−1, 400 games, 100 sims) | rows | rows / game | updates | plies after book | draw | collect s |
|---|---|---|---|---|---|---|---|
| 12 | +77.7 [+44.0, +113.0] | 80,726 | 21.0 | 304 | 84.5 | 0.086 | 1,078 |
| 13 | −36.6 [−71.1, −2.8] | 84,763 | 22.1 | 309 | 88.6 | 0.090 | 1,222 |
| 14 | +88.7 [+53.0, +126.4] | 86,698 | 22.6 | 320 | 90.6 | 0.072 | 1,020 |
| 15 | **−257.6 [−304.5, −217.6]** | 84,834 | 22.1 | 319 | 89.7 | 0.075 | 1,004 |
| 16 | +187.4 [+151.4, +227.5] | 85,260 | 22.2 | 316 | 89.5 | 0.073 | 977 |
| 17 | −26.1 [−61.5, +8.7] | 85,833 | 22.4 | 318 | 90.2 | 0.078 | 995 |
| 18 | −1.7 [−35.7, +32.1] | 89,122 | 23.2 | 324 | 93.9 | 0.068 | 1,112 |
| 19 | +75.0 [+40.4, +111.0] | 86,566 | 22.5 | 326 | 91.8 | 0.064 | 377 |

Reported beside the rule, none of them a registered yardstick of this record:
- **K16 − K1** at 100 sims (the loop's anchored match): +1040.4 [+851.0, +∞]. It is saturated: K16 won both games of
  199 of 200 opening pairs and drew one pair 1–1.
- **K19 − K14 at 256 sims: −53.4 [−86.5, −21.2]**, from arm S's control matches
  (`run_x_K_K/arenas/g0019_K_vs_Kg14_cs1.0_s256`, same openings, seed and search; candidate and reference sha256
  checked). Over the five generations after generation 14, which contain the collapse, K went backwards at 256 sims.
  The sum of step point estimates 15–19 is −23.1, the same sign. A chain of 100-sim steps is not a measurement of a
  256-sim gap, so this is only a consistency check.
- The steps of generations 12–19 sum to +106.8. Six of the eight steps are resolved from zero: four positive (12, 14,
  16, 19) and two negative (13, and 15, the collapse diagnosed in `analysis_collapse_g15/REPORT.md`). Step 16 recovered
  most of step 15. Steps 17–18 are not resolved from zero.
- What the first block shows: K16 is stronger than K11 at 256 sims. Generation 16 is the recovery step after the
  collapse (+187.4), so the block's word depends on where in the oscillation generation 16 fell.
  K19 − K14 = −53.4 says the gain did not persist as a steady climb.

### Mechanism readings (generations 12–19)

| Gen | train value loss (phase mean) | held-out value NLL before → after | gap (after − train) | held-out policy CE before → after | value NLL mid / final − mid | policy CE mid / final − mid | target H | prior H | KL(target ‖ prior) |
|---|---|---|---|---|---|---|---|---|---|
| 12 | 0.601 | 0.581 → 0.575 | −0.025 | 1.993 → 1.942 | 0.583 / −0.008 | 1.956 / −0.014 | 0.24 | 1.92 | 1.74 |
| 13 | 0.614 | 0.737 → 0.733 | +0.119 | 1.941 → 1.892 | 0.721 / +0.012 | 1.901 / −0.009 | 0.25 | 1.95 | 1.70 |
| 14 | 0.589 | 0.674 → 0.645 | +0.056 | 2.168 → 2.096 | 0.661 / −0.015 | 2.130 / −0.034 | 0.30 | 1.81 | 1.89 |
| 15 | 0.590 | 0.616 → **0.635** | +0.044 | 2.037 → 2.015 | 0.594 / **+0.041** | 2.007 / **+0.008** | 0.22 | 2.04 | 1.84 |
| 16 | 0.588 | 0.624 → 0.578 | −0.011 | 2.327 → 2.286 | 0.580 / −0.003 | 2.290 / −0.004 | 0.32 | 1.95 | 1.99 |
| 17 | 0.553 | 0.585 → 0.621 | +0.067 | 2.055 → 2.026 | 0.669 / −0.048 | 2.045 / −0.019 | 0.30 | 2.07 | 1.79 |
| 18 | 0.522 | 0.535 → 0.538 | +0.016 | 2.166 → 2.149 | 0.525 / +0.013 | 2.164 / −0.015 | 0.30 | 2.02 | 1.84 |
| 19 | 0.489 | 0.622 → 0.607 | +0.118 | 2.178 → 2.156 | 0.593 / +0.014 | 2.175 / −0.020 | 0.31 | 2.05 | 1.85 |

"Before" is the previous generation's net on this generation's held-out games, "after" the new net on the same games;
"mid" is the update-125 snapshot on the same games.

- **Phase-mean training value loss fell from 0.59–0.61 (generations 12–16) to 0.489 at generation 19**, while held-out
  value NLL stayed at 0.54–0.73. The train–held-out gap is +0.118 at generation 19, the largest of the arm
  except generation 13's +0.119. The value head may be starting to fit its training rows better than new games.
  Three generations are too few to call that a trend.
- **Generation 15 is the only phase of generations 1–19 whose final has a higher held-out policy CE than its own
  midpoint** (+0.008). Midpoint sources: for generations 5–19, the live run's
  `run_K/loop/gen_NNNN/train/snapshots/step_125/metrics.json`. Generation 3's is the shadow
  `run_K_mid/g0003/loop/gen_0003/train/snapshots/step_125/metrics.json`. Generations 1, 2 and 4 come from the shadow
  retrains of arm K's midpoint diagnostic, `run_K_mid/g000G/loop/gen_000G/train/snapshots/step_{109,170,126}/`, whose
  finals equal the live finals (arm K's record, "Midpoint diagnostic"). Generation 15 is also the phase whose held-out
  value NLL rose the most from midpoint to final (+0.041; next largest +0.018, generation 8). These are the collapse's signatures on the loop's own records.
- Policy: every phase lowered held-out policy CE on its own held-out games ("before → after"). The level is not
  comparable across generations because the games change; KL(target ‖ prior) stayed at 1.70–1.99.
- Rows per game 21.0–23.2; draw rate 0.064–0.090; 36–43 % of games tablebase-adjudicated.

### GPU time and what delayed or disturbed the run

Method as in arm K's verdict:
- Stage start and end lines come from `run_K/timeline.txt`.
- The start of real work inside a stage comes from the stage's own files: a collect's `starts.txt` mtime, and the
  `created` field of an arena's `games.jsonl` header.
- The launcher's usual overhead is 40–41 s between stages and 7–9 s from a stage's start line to its work.
- Any excess over that is a delay. It is attributed by the gate's refusal text and by the timestamps in the side job's
  own log or output files.

**One GPU job ran at a time**: the gate admits one GPU job, and no side-job timestamp found falls inside a K stage's
work window.

| Component | seconds | hours |
|---|---|---|
| Wall: generation 12's start 16:16:14 to the last write before the hang, 20:51:30 | 16,516 | 4.59 |
| — K's stages before the hang, without side-job delays (generations 12–18: 7 collect+train, 10 arenas) | 11,040 | 3.07 |
| — generation 19's first collect, lost in the hang (20:42:13–20:51:30; quarantined) | 557 | 0.15 |
| — launcher overhead at its usual length | 654 | 0.18 |
| — delays caused by side jobs (itemised below) | 4,265 | 1.18 |
| After the reboot: the failed resume (02:43:49–02:48:20) | 271 | 0.08 |
| After the reboot: generation 19 collected whole, and its step match (04:17:28–04:28:55, the two stages) | 647 | 0.18 |

GPU time spent by the extension:
- K's own work: 3.07 + 0.18 = **3.25 h** for eight generations, the three generation-16 matches and the step matches.
- Wasted by the hang and its aftermath: 0.15 + 0.08 = 0.23 h.
- Total **3.48 h**, against the registered ≈ 4.5 h for ten generations and two 256-sim matches.

Generation 19's collect took 377 s, against 977–1,222 s for generations 12–18. After the reboot, collection ran in the
parallel regime (≈ 3× faster). That is a timing difference only: the collect is timing-independent, and K19's
manifest says so.

**Delays and disturbances, itemised** (excess over the usual overhead):

| Window | Stage delayed | Excess | Cause (evidence) |
|---|---|---|---|
| 16:36:44–16:39:22 | generation 12 step arena | 117 s | benchmark cell `collect_slice3/6x128c` (bank `engine-python-to-c-20261207`, outputs in the window) |
| 16:44:27–16:46:51 | generation 13 collect | 103 s | benchmark cell `collect_slice3/6x128` |
| 17:10:20–17:16:09 | generation 13 step arena | 308 s | generation-8 midpoint-vs-final match, 17:10:30–17:15:19 (`run_K_mid_matches.log`) |
| 17:20:50–17:26:11 | generation 14 collect | 280 s | generation-11 midpoint-vs-final match, 17:20:59–17:25:21 |
| 17:44:56–17:50:03 | generation 14 step arena | 266 s | generation-10 midpoint-vs-final match, 17:45:06–17:49:20 |
| 17:55:32–18:03:40 | generation 15 collect | 480 s | **gate refused 4 times** (timeline); generation-8 value-head screen retrains (`run_K_vw/g0008_{ctl,vlr010,vlr025,vlr050}`, logs written in the window) |
| 18:22:26–18:29:14 | generation 15 step arena | 367 s | generation-3 value-head screen retrains (`run_K_vw/g0003_*`) |
| 18:33:24–18:35:54 | generation 16 collect | 109 s | benchmark cell `collect_slice3/6x128_rep2` |
| 18:54:08–18:59:17 | generation 16 step arena | 268 s | generation-15 midpoint-vs-final match, 18:54:17–18:58:19 |
| 19:03:54–19:06:32 | generation 16 vs 11 (256 sims) | 117 s | WSL diagnostic cell `wsl_diag_20261207/control1` |
| 19:16:38–19:23:04 | generation 16 vs 1 | 377 s | **gate refused once**, naming the `ctl220` generation-15 retrain (19:15:58–19:17:48, `run_K_stab.log`); the remaining ≈ 5 min (19:17:48–19:23:04) has no GPU job in the bank's files (unattributed) |
| 19:26:46–19:33:57 | generation 17 collect | 423 s | **gate refused once**; `snaps` generation-15 retrain 19:26:07–19:28:15, then the `snaps_swa_from150_n8` match 19:28:30–19:32:53 |
| 19:53:04–19:59:09 | generation 17 step arena | 356 s | **gate refused once**, naming an `arena_standard.py`: the `snaps_ema07` match, 19:53:14–19:58:12 |
| 20:03:45–20:09:14 | generation 18 collect | 288 s | `snaps_swa_from25_n13` match, 20:03:55–20:08:21 |
| 20:29:52–20:32:08 | generation 18 step arena | 95 s | `nfresh` generation-15 retrain attempt (`run_K_stab/nfresh/loop`, written in the window) |
| 20:36:21–20:42:13 | generation 19 collect | 311 s | `nfresh` retrain (20:36:21–20:36:28) and its match, 20:36:36–20:41:24 |

Subtotals:
- benchmark and diagnostic cells: 446 s;
- midpoint-vs-final matches: 1,122 s;
- value-head screens of generations 8 and 3: 847 s;
- generation-15 stability screens: 1,850 s, of which ≈ 316 s are unattributed (see the generation 16 vs 1 row).

The seven gate refusals in `run_K/timeline.txt` are the four at generation 15's collect, one each at generation 16 vs 1,
generation 17's collect and generation 17's step arena.

Disturbances that changed more than timing:
- **The hang** (≈ 20:52 on 2026-12-07; reboot 21:33). It killed generation 19's first collect and left zero-length
  files in process 02's sealed shard and in three commit records.
- **The failed resume** (02:43:49–02:48:20 on 2026-12-08). Processes 0–2 were kept as finished and 3–5 were replayed at
  game granularity. The resume then stopped reading the damaged shard and sealed nothing.
- **The quarantine.** The whole partial collect, plus the resume attempt's files, was moved unchanged to
  `run_K/quarantine/gen_0019_hang_20261207/`. It is not an input to anything.
- **Generation 19 collected whole on 2026-12-08** from K18 (collect checkpoint sha256 = K18's `model.pt`), in the
  post-reboot fast-collection state. It is an ordinary uninterrupted collect with the same launcher, plan seed and
  settings; only its wall time differs from K12–K18.

### What this does not show

- Whether the loop keeps improving from generation 16: the second block was not played.
- Anything about generations 20–21.
- One seed. The 256-sim block is a single 400-game match, about ±35 Elo.
- The cause of the step-15 collapse. That is diagnosed in `analysis_collapse_g15/REPORT.md` and in the generation-15
  screens record (2026-12-08). The fixes it suggested are tested by arms V and S, each with its own record.
