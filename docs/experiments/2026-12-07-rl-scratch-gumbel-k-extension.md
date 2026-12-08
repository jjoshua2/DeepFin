# 2026-12-07: RL — does the playout-cap loop keep improving? Arm K extended to generation 21 (registered; **launched 2026-12-07 16:15, running**)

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
