# 2026-12-07: RL — does the playout-cap loop keep improving? Arm K extended to generation 21 (registered, not launched)

Follow-up to [arm K](2026-12-07-rl-scratch-gumbel-playout-cap.md). Owner request (2026-12-07): "If K still shows
credible gains at its registered endpoint, propose a separate, bounded extension toward generation 20 with fixed rules
for what counts as continued improvement or a plateau. A later plateau would still be useful; one better checkpoint
doesn't show the loop can keep improving."

## What arm K has shown so far (generations 1–8; 9–11 running when this was written)

Step Elo (400 games, 100 sims, each against the previous generation): +336, +191, +298, +242, +115, +138, +80 for
steps 2–8, every one with LB95 > 0. Cross-arm at equal generations: K4 − P4 = +361 [+311, +426], K8 − P8 =
+822 [+700, +∞). Held-out value NLL 0.56–0.70 against training value loss 0.57–0.95 (arm P at generation 8: 1.39
against 0.18). Arm K's own verdict is written in its record when generation 11 and its cross-arm matches are read.

## Question, hypothesis and control

- **Question**: does the same recipe keep gaining for another ten generations, or does it flatten the way arm P did
  after generation 6?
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

Read per block (16 vs 11, then 21 vs 16), from the banked finals:

- **STILL IMPROVING** (the block): LB95 > 0.
- **PLATEAU** (the block): UB95 < +50, i.e. under 10 Elo per generation is the most the block supports.
- Anything else (interval contains 0 and reaches +50 or more) is **NOT RESOLVED** for that block.
- **Early stop**: block 16 vs 11 with UB95 < 0 (the net got weaker) → stop at generation 16, verdict REGRESSED.

Verdict of the extension: **KEEPS IMPROVING** if both blocks are STILL IMPROVING; **PLATEAU FROM GENERATION g** if a
block is PLATEAU (g = that block's first generation); otherwise the per-block words are reported as they stand. A
block that is both STILL IMPROVING and PLATEAU (LB95 > 0 and UB95 < +50) is reported as **IMPROVING SLOWLY**.

## Mechanism readings (every generation, reported with the verdict)

Step Elo at 100 sims; training value loss against held-out value NLL; held-out policy CE; KL(target ‖ prior); the
midpoint-versus-final held-out value NLL and policy CE; rows per game; draw rate; collection wall time.

## Recovery and cost

- The run is resumable at every sealed stage; nothing outside its own run directory is written.
- Estimated GPU time: ten generations at about 21 minutes each plus two 256-sim matches ≈ 4 hours.

## Confounds

- No control arm: a plateau here does not say which ingredient ran out (net capacity, 100-sim targets, two
  presentations per row, the window). The follow-up arms (each row once; diff focus; value rows per game) are separate
  records.
- 400-game matches at 256 sims resolve about ±35 Elo; a real gain under about 7 Elo per generation cannot be told
  from a plateau by this rule and would be reported as PLATEAU or NOT RESOLVED.
- Step Elo at 100 sims is reported only; it oscillated by ±100 in arm P.
