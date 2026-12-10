# 2026-12-10: RL — VA extension 3: arm VA continued unchanged from generation 40 to 50, decided through Stockfish (registered; ran 2026-12-10 05:02–10:32; **READ 2026-12-10: NOT RESOLVED** — VA50 − VA40 +67.6 [+45.5, +89.7] at 100 sims vs e1750, +19.0 [−3.7, +41.7] at 256 vs e2050)

Bank: `rl-scratch-gumbel-20261206`. Nothing is launched by this record. The coordinator starts the driver after this
PR is merged and after VA27 optimizer sweep 2 has finished.

**Ran** 2026-12-10 05:02:45 → 10:32:20 (one attempt). [Verdict below](#verdict-2026-12-10-not-resolved-by-the-registered-rule).

**Why this run exists.** [VA extension 2](2026-12-09-rl-scratch-gumbel-va-extension-2.md) read **STILL IMPROVING**
(finished 2026-12-10 04:24:17). Through Stockfish, VA40 − VA30 was:

- +47.4 [+23.6, +71.3] at 100 sims against e1600;
- +64.0 [+39.7, +88.3] at 256 sims against e1900.

Its pre-stated consequence was: "the recipe continues, and the next bounded extension is proposed". This is that
extension. Arm VA continues unchanged for ten more generations, and the run is decided exactly as extension 2 was,
with one change made in advance: the rungs.

**The rung problem, handled before any VA50 cell.** VA40 already scores 0.663 against e1600 at 100 sims and 0.705
against e1900 at 256. At extension 2's realised outside rate (+4.7 and +6.4 Elo per generation over 30 → 40), VA50
would score about 0.72 and 0.78 there. That is at or past the [0.25, 0.75] band a reading needs. So:

- **The primary rungs move up one calibrated step**, to e1750 at 100 sims and e2050 at 256. Extension 2 calibrated
  these on VA30 as its secondary rungs (VA30 scored 0.338 and 0.475 on `cal20`), but did not play them.
- VA40 plays all 800 pairs on them first. These cells also report VA40's score there.
- **Extension 2's rungs, e1600 and e1900, become a reported-only bridge.**
- **One stronger fallback rung per depth** is calibrated on VA40 by ladder 2's procedure before any VA50 cell.

Parents:

- extension 2: the driver, readiness check, rule file, validity check and the sealed VA40 cells;
- [the VA extension](2026-12-08-rl-scratch-gumbel-va-extension.md): the validity check's origin;
- [ladder 2](2026-12-08-rl-scratch-gumbel-ladder2-outside-transfer.md): the frozen outside settings.

## Design

### Generations 41–50

- **Settings.** Arm VA continues **unchanged**: the same launcher (`launch_scratch_VA.sh`, sha256 `3c798d1b…`,
  `ARM=VA`, only `MAX_GEN` rises), the same pin `5bc99931f`, run directory `run_VA/` continued in place, and the same
  settings. The average plays and the raw net trains on.
- **Validity after each generation.** Extension 2's `valid_to`, unchanged except that it starts at generation 41:
  - VA's value settings realised on every update (value-head ratio 0.25, WDL weight 0.25);
  - the tail average over every update, sealed as `model_avg`;
  - train restored generation g−1's raw net, and collect played g−1's average;
  - the step and average-vs-raw matches name those files;
  - the pin is clean;
  - `run_config.json` lists exactly K's, V's and VA's one change each.

  A failed check stops the driver INVALID (exit 12).
- **The loop's own matches**, as before: `vs_prev_s100` and `avg_vs_raw_s100` every generation, and the launcher's
  fifth-generation `vs_back5_s256` and `vs_g0001_s100` at generations 41 and 46.

### The deciding yardstick: VA50 − VA40 through Stockfish

- **Nets.** VA50 − VA40, both averages (`model_avg.pt`). VA40's sha256 is pinned (`c9aba81e…`). VA45 and VA50 are
  read from their sealed manifests, and the driver hashes each file before its first cell.
- **Ladder 2's frozen settings, unchanged from extension 2.**
  - `scripts/bt4_node_odds_match.py` at match pin `e1ee5c606`.
  - Stockfish `run_anchor/bin/stockfish` (sha256 `2764e7ef…`): 8 processes, Threads 1, Hash 16, the production
    Syzygy pair, `go nodes 4096`, and the strength limiter.
  - Our side at the loop arenas' search (`c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold`),
    temperature 0.1, no root noise.
  - Threefold, 600 plies, and seed `2026120814`.
  - `run_ladder2/ladder2_800.jsonl` (sha256 `c557de6f…`), in 100-pair chunks, both colours.
- **Primary rungs: e1750 at 100 sims and e2050 at 256.** They are built exactly as ladder 2's e-rungs
  (`UCI_LimitStrength true`, `UCI_Elo N`, `go nodes 4096`), via `ladder2_rule.py`. VA40 and VA50 each play all 800
  pairs on both.
- **Estimate.** As in extension 2: the difference of the two nets' Elo against the same rung, paired by opening pair,
  by the delta method (`anchor_rule.diff`).
- **Cell validity.** Each cell is checked by `anchor_rule.check`, unchanged, before it gets DONE.

### VA40 band check, fallback rung and bridge (mechanical; no discretion after the fact)

- **The band** is [0.25, 0.75] for both choosing and reading, as in extension 2. A depth is read on a rung only if
  both nets score inside it over all 800 pairs there.
- **VA40 band check.** It runs after VA40's 16 primary cells and before generation 41.
  - If VA40 is outside [0.25, 0.75] on either primary rung, the driver stops (exit 1) and generation 41 is not
    started. The rungs are then re-registered. A fallback rung is stronger, so it could not rescue a VA40 that is
    already below the band.
  - The expected scores are well inside the band. VA30 scored 0.338 and 0.475 on `cal20`; adding extension 2's +47 and
    +64 projects VA40 at about 0.40 (e1750, 100 sims) and 0.57 (e2050, 256). At the same realised rate VA50 would score
    about 0.47 and 0.65.
  - The realistic failure is on the low side at 100 sims, and its chance is a few percent. If it happens, the run stops
    before generation 41 and the rungs are then re-registered. The first 16 cells (about 28 min) settle the question.
  - On that stop the rerun wrapper repeats the same deterministic exit 1 up to eight times, 600 s apart, and then ends
    (about 70 min). No cell is replayed and no generation starts.
- **Fallback rung: one per depth, chosen on VA40 by ladder 2's calibration procedure, before any VA50 cell.** This
  is the same code as extension 2's secondary-rung selection, with only the net and the candidates changed.
  - 20 pairs of `run_anchor/cal20.jsonl`, seed `2026120813`, against three stronger rungs per depth, weakest first:
    e1900 / e2050 / e2200 at 100 sims, and e2200 / e2350 / e2500 at 256.
  - The rung where VA40 scores nearest 0.5 within [0.25, 0.75] is chosen; a tie goes to the stronger rung.
  - None in the band, or a missing cell, means that depth has no fallback (NONE).
  - The choice is written once, to `run_VAext3/secondary.json`.
  - e2500 is new. It is built exactly as the other e-rungs, in the same in-memory ladder where extension 2 added e2200
    and e2350.
- **When the fallback is played.** Only if, after VA50's 800 primary pairs, a net is out of band on that depth's
  primary rung and the depth has a fallback. Then VA50 and VA40 each play all 800 pairs on it.
- **Which rung is read at each depth:**
  1. the primary, if both nets are in band there with all 800 pairs;
  2. otherwise the fallback, if both are in band there;
  3. otherwise that depth is **UNREAD**.
- **The bridge (reported only).** VA40's 800-pair cells on e1600 and e1900 are extension 2's sealed cells. They are
  re-validated by the same cell check and never replayed. VA50 plays **pairs [0, 400)** on both bridge rungs, 8 cells
  and about 20 GPU-min.
  - It gives a VA40 → VA50 reading on the same rungs as every earlier stretch, which is what the per-generation rate
    comparison needs.
  - It is cheap, and the projected VA50 scores (about 0.72 and 0.78) make a full 800-pair bridge both costly and
    near-saturated.
  - It never decides. If VA50 is above 0.75 there, the bridge is reported with that caveat.

### Rule (pre-committed, mechanical; the same words and thresholds as extension 2)

**The deciding yardstick, as the exact command.** The driver runs it at stage 9; it writes `run_VAext3/rule.json`
and prints the per-depth readings, the rung each is read on, and the word:

```bash
python3 -I <bank>/va_ext3_rule.py rule <bank>/run_VAext3 <bank>
```

Applied to VA50 − VA40 on the read rung at each depth, the first clause that holds gives the word:

- **UNREAD**: a depth has no in-band rung;
- **STILL IMPROVING**: the 95 % lower bound is above 0 at **both** depths;
- **PLATEAU**: the 95 % upper bound is below +30 at **both** depths;
- **NOT RESOLVED**: otherwise.

A resolved regression (both upper bounds below 0) reads PLATEAU under these words; the verdict will say so if it
happens.

| VA50 − VA40 at 100 [LB95, UB95] | at 256 [LB95, UB95] | word |
|---|---|---|
| [+5, +50] | [+3, +52] | STILL IMPROVING |
| [-10, +35] | [+5, +52] | NOT RESOLVED |
| [-15, +28] | [-20, +27] | PLATEAU |
| [-15, +28] | [-10, +33] | NOT RESOLVED |
| [-40, +5] | [-45, +2] | PLATEAU |
| [+10, +60] | [-8, +40] | NOT RESOLVED |

**Power** (`va_ext3_rule.py power`). It uses extension 2's realised 800-pair paired SEs, 12.2 at 100 sims and 12.4 at
256. It assumes the same true gain at both depths and independent depths, with a normal approximation:

| true gain at both depths | P(STILL IMPROVING) | P(PLATEAU) | P(NOT RESOLVED) |
|---|---|---|---|
| +0 | 0.00 | 0.47 | 0.53 |
| +10 | 0.02 | 0.14 | 0.85 |
| +20 | 0.14 | 0.02 | 0.85 |
| +30 | 0.47 | 0.00 | 0.53 |
| +40 | 0.81 | 0.00 | 0.19 |
| +60 | 1.00 | 0.00 | 0.00 |

- STILL IMPROVING needs a true gain of about +30 at both depths for even odds, and about +40 for 81 %. Extension 2's
  realised rate projects about +47 / +64 over ten generations.
- PLATEAU fires about half the time at a true gain of zero.
- A true gain of +10 to +25 mostly reads NOT RESOLVED.
- The primary rungs put VA40 near the middle of the band, where the slope of Elo in score is smallest. So the SEs
  should be no larger than extension 2's.

**Pre-stated consequences.** Each is registered separately; nothing here changes a recipe by itself.

- **STILL IMPROVING:** the recipe continues, and the next bounded extension is proposed.
- **PLATEAU:** register the deeper-self-play arm, as the owner directed: 256-sim full searches from VA50, arm D's
  design.
- **NOT RESOLVED:** no recipe change. What runs next is more pairs for the same two nets, on a new disjoint 800-row
  sample, never a changed rule.
- **UNREAD:** no word; a recalibration of the out-of-band depth is registered separately.

### Interim and kill rule (as extension 2)

- **VA45 interim (reported only).** After generation 45, VA45 plays pairs [0, 400) on both primary rungs, and
  VA45 − VA40 is read on those pairs.
- **Kill.** The driver stops after the interim if VA45 − VA40 has a 95 % upper bound **below −20 at both depths**.
  That reads **KILLED, not PLATEAU**: generations 46–50 are not run.

### Reported only (decides nothing)

- **The direct VA50 − VA40 match.** 2 × 400 games per depth at 100 and 256 sims, seeds 2026120602 / 2026120603. It
  uses the same `launch_scratch_VA.sh xmatch` path, with each block checked by `dcheck` and pooled by the unchanged
  `blocks_rule.py pool`.
- **The outside / direct ratio and gap.** Extension 2's estimator (2,000 resamples, seed 2026121001), with outside
  taken as VA50 − VA40 on the read rung over all 800 pairs.
- **The contrast on the other rung**, if both nets played all 800 pairs there.
- **The bridge:** VA50 − VA40 on e1600 and e1900, pairs [0, 400), with both scores.
- **The loop's matches for 41–50:** step matches with their sum, average-vs-raw, and the fifth-generation matches.
- **Outside gain per generation by stretch** (`va_ext3_rule.py stretches`), since the owner will ask whether the rate
  is slowing. Each row is the difference through one rung divided by the generations in the stretch, with its
  interval divided the same way. Rates are compared only within a rung.

  | Stretch | Rungs | Pairs |
  |---|---|---|
  | 21 → 26 | e1600 / e1900 | 800 |
  | 26 → 30 | e1600 / e1900 | 800 (VA30's pairs [400, 800) are now sealed by extension 2) |
  | 30 → 40 | e1600 / e1900 | 800 |
  | 40 → 50 | e1600 / e1900, the bridge | [0, 400) |
  | 40 → 50 | e1750 / e2050, the deciding rungs | 800 |

  On the cells sealed today the same code gives the per-generation rates below (100 / 256 sims):

  | Stretch | Per generation at 100 / 256 sims | Total |
  |---|---|---|
  | 21 → 26 | +6.2 [+1.7, +10.7] / +5.6 [+0.9, +10.4] | +31.0 / +28.2 |
  | 26 → 30 | +8.8 [+2.9, +14.7] / +7.8 [+1.6, +13.9] | +35.1 / +31.1 (ladder 2's 400-pair reading was +52.8 / +38.8) |
  | 30 → 40 | +4.7 [+2.4, +7.1] / +6.4 [+4.0, +8.8] | +47.4 / +64.0 |

  No test of a slowdown is registered. The verdict will say whether the 40 → 50 intervals overlap the earlier ones on
  the bridge rungs.
- **Mechanism contrasts, VA50 vs VA40**, from a CPU-only analysis directory after the run, not from the driver.

### Stage order (one driver; a failure stops cleanly)

| # | stage | cells / generations |
|---|---|---|
| 1 | VA40's sealed extension 2 cells on the bridge rungs re-validated (not replayed) | 16 checks |
| 2 | VA40 primary cells, all 800 pairs; VA40 band check | 16 cells |
| 3 | fallback-rung calibration on VA40 → `secondary.json` | 6 cells of 20 pairs |
| 4 | generations 41–45 | 5 |
| 5 | VA45 interim cells, pairs [0, 400); kill check | 8 cells |
| 6 | generations 46–50 | 5 |
| 7 | VA50 primary cells, all 800 pairs | 16 cells |
| 8 | fallback rung where a primary depth leaves the band (contingent) | 16 cells per depth |
| 9 | the rule | — |
| 10 | VA50 bridge cells, pairs [0, 400) (reported only) | 8 cells |
| 11 | direct VA50 − VA40 | 4 blocks |
| 12 | reported-only readings | — |

The units of resume, the gates and the stop checks are extension 2's:

- a readiness check and `STOP_ALL` before every generation, cell and block;
- a cell gets DONE only after `anchor_rule.check` passes; a cell without DONE is moved aside and replayed whole;
- the generation is the loop's own unit of resume, and the launcher skips a direct block with DONE;
- nothing is deleted.

## Readiness, driver, recovery

The three files are **parameterised copies** of extension 2's sealed files. To review, diff each against its
counterpart in the bank (`diff -u run_VAext2.sh run_VAext3.sh`, and the same for the check and the rule). The changes:

- **`va_ext3_rule.py` vs `va_ext2_rule.py`** (136 lines added, 64 removed):
  - the nets: VA40 pinned, VA45, VA50;
  - the rungs: `PRIMARY` e1750 / e2050, a new `BRIDGE` e1600 / e1900, and fallback candidates one step stronger;
  - e2500 added to the in-memory ladder;
  - the `banked` cells are now VA40's extension 2 bridge cells;
  - a new `va40-check` and a new `plan bridge`;
  - `net_cells` reads VA40's bridge cells from `run_VAext2/`;
  - power uses the realised SEs 12.2 / 12.4;
  - the direct block names are `g0050_VA_vs_VAg40_*`;
  - the report adds the bridge and the new `stretches`, and covers loop generations 41–50.

  The word, its thresholds, the band, the kill rule, the delta-method diff, the ratio estimator and `dcheck` are
  unchanged code.
- **`run_VAext3.sh` vs `run_VAext2.sh`** (74 added, 67 removed):
  - the header;
  - `X2_` dry-run variables renamed `X3_`, and the output, PID, log and rule-file names;
  - `valid_to` starts at generation 41;
  - the stage list: stage 1 validates VA40's bridge cells, stage 2 plays VA40's primary cells and runs the VA40 band
    check, generations 41–45 / 46–50, and the new bridge stage 10;
  - the direct match is VA50 vs VA40.

  The gate, retry, cell runner, check, resume and the `xmatch` call are unchanged.
- **`check_VAext3_ready.sh` vs `check_VAext2_ready.sh`** (34 added, 30 removed):
  - the rule file and its sha;
  - the pinned net is VA40;
  - "VA30 direct finished" is replaced by "extension 2 finished, with no live `arms_VAext2.pid`";
  - ladder 2's calibration check is replaced by "`run_VAext2/rule.json` reads STILL IMPROVING and its
    `secondary.json` names e1750 / e2050";
  - the PID exception is `arms_VAext3.pid`, and the override names are `X3_`.

  The worktree pins, the unchanged `ladder2_rule.py` / `anchor_rule.py` / `blocks_rule.py` hashes, `STOP_ALL`, the
  merged-PR check and the process scan are unchanged.

**Readiness** (`check_VAext3_ready.sh`, run before every stage) requires all of:

- `launch_scratch_VA.sh` unchanged;
- the three worktrees clean at their pins;
- the registered rule file and the three unchanged helper files;
- VA40 sealed;
- extension 2 read STILL IMPROVING with e1750 / e2050 calibrated;
- extension 2 finished, with no live `arms_VAext2.pid`;
- this PR merged;
- no `STOP_ALL`;
- no other bank driver or bank-script process;
- no dry-run override on the registered bank.

**Launch, after this PR merges and after sweep 2 has finished.** The coordinator starts it from **a script file
outside the bank**, so that no command line names a bank script. A bank-script process is what both this check and
sweep 2's check refuse on. **The script must be started by its absolute path.** Both readiness checks resolve a
relative `*.sh` argument against the process's current directory. A waiter started as `bash launch.sh` resolves
inside the bank once it has run `cd <bank>`, and so counts as a bank-script process. Sweep 2's readiness would then
fail on every rerun, sweep 2 would never write its finished line, and this script would wait 8 h and not start. The
script waits in plain bash for sweep 2's finished line, at most 8 hours, then runs the
same bounded rerun wrapper as extension 2, with `rc` captured before the echo:

```bash
#!/bin/bash
# <a file outside the bank>, started BY ABSOLUTE PATH as: setsid nohup bash /abs/path/to/<that file> >> <bank>/launch_VAext3_driver.out 2>&1 < /dev/null &
cd <the scratch Gumbel bank rl-scratch-gumbel-20261206> || exit 9
w=0
until grep -q "VA27 sweep2: finished" arms.log && ! { p=$(cat arms_VA27opt2.pid 2>/dev/null) && [ -n "$p" ] && [ -d "/proc/$p" ]; }; do
  [ $w -ge 480 ] && { echo "$(date -Is) ext3 launch: sweep 2 did not finish within 8 h; not started"; exit 3; }
  sleep 60; w=$((w + 1))
done
for i in 1 2 3 4 5 6 7 8; do ./run_VAext3.sh; rc=$?; echo "$(date -Is) run_VAext3 attempt $i rc=$rc"; case $rc in 1|3|8) sleep 600;; *) break;; esac; done
```

If sweep 2 ends without its finished line, the wait expires with "not started"; starting extension 3 then is a
separate decision.

Exit codes are extension 2's:

- 0: done, KILLED or STOP_ALL;
- 1: a stage failed, including the VA40 band check;
- 3: not ready;
- 8: GPU not idle;
- 9: refused input;
- 12: INVALID.

## Cost (from extension 2's actuals)

Extension 2 took **4.72 h wall** (23:41 → 04:24) for 10 generations, 38 cells and 4 direct blocks:

| Part | Actual |
|---|---|
| Generations | 174 min: about 15.6 min each, and about 25 min at 31 and 36, which also ran the fifth-generation matches |
| 100-sim cells | 16, mean 1.33 min |
| 256-sim cells | 16, mean 2.21 min |
| Calibration cells | 6, mean 0.59 min |
| Gates and checks between cells | about 42 s each |
| Rule, direct blocks and report | 22 min |

**Extension 3: 54 cells**:

- VA40 primary: 16;
- calibration: 6;
- VA45 interim: 8;
- VA50 primary: 16;
- bridge: 8.

That is 24 cells at 100 sims, 24 at 256 and 6 calibration cells. Estimate:

| Part | Estimate |
|---|---|
| Generations | 174 min |
| Cells | 32 + 53 + 4 min |
| Gates | 54 × 42 s ≈ 38 min |
| Direct and report | 22 min |
| **Total** | **≈ 5.4 h** |

A fallback adds 16 cells: about 33 min at 100 sims, or 47 min at 256. **Allow 6.7 h with both.** Cell times on the
stronger limiter rungs may differ slightly, since the node count is unchanged.

## Dry runs (CPU only; stub banks; the real driver and rule file; stub launcher, stub match, stub readiness)

These used extension 2's stub kit, unchanged except for generations 41–50.

- **The stub bank** holds copies of VA40's 16 sealed extension 2 cells, VA30's cells, the ladder 2 cells, extension
  2's `rule.json` / `secondary.json`, VA40's manifest and a read-only link to its weights.
- **What was real:** the driver, the rule file and `anchor_rule.check` ran unmodified.
- **What was stubbed:** the launcher, the match (seeded results from fixed win probabilities) and readiness. The real
  readiness check was tested separately.

| Scenario | Result |
|---|---|
| Happy path | VA40's bridge cells validated; VA40 in band (0.406 / 0.563); fallback chosen (e1900 / e2200); ten generations valid; interim CONTINUE; VA50 read on e1750 / e2050; `STILL IMPROVING`; bridge, direct, ratio and stretches reported. On the copied real cells the stretch rows equal extension 2's +47.4 / +64.0 and ladder 2's +31.0 / +28.2 |
| VA40 at 0.147 on e1750 | band check fails, exit 1, no generation started |
| VA45 far below VA40 | `KILLED`, exit 0, generations 46–50 not run |
| VA50 at 0.851 on e2050 | the 256-sim depth is read on the fallback e2200 (both in band); `STILL IMPROVING` |
| VA50 slightly below VA40 | `PLATEAU` |
| Rerun after completion | no cell replayed, direct blocks skipped, identical `rule.json` |
| Any dry-run override with the registered bank path | `REFUSED`, exit 9 |

**The real readiness check on a stub bank:**

- READY as built;
- NOT READY with no extension 2 finished line;
- NOT READY with extension 2's word changed to NOT RESOLVED;
- NOT READY with a live process named in `arms_VAext2.pid`.

**Mutant, caught:** STILL IMPROVING when the lower bound clears 0 at *either* depth. On a split case (+47.2
[+22.7, +71.8] at 100, −3.1 [−27.1, +20.9] at 256) the real rule reads NOT RESOLVED; the mutant reads
STILL IMPROVING.

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; none launched)

| File | sha256 |
|---|---|
| `run_VAext3.sh` | `6a346d3424a1041aadb7fe5b44eaffc4018ea2ffba498e79bd8d302f48247af4` |
| `check_VAext3_ready.sh` (`REC_PR=1894`) | `b04c8e7250efcd3bac09e4326e987bf2d5cd2e3172f54abd169b4621c442c189` |
| `va_ext3_rule.py` | `c8b351e48db1fb115543f6186e2e541cb71eb4576af51075ef44382c27d69d7c` |

The unchanged helpers are verified by the readiness check: `ladder2_rule.py` `50f62394…`, `anchor_rule.py`
`e0eb86a7…`, `blocks_rule.py` `52f2ba61…` and `launch_scratch_VA.sh` `3c798d1b…`.

## Confounds and limits

- **The rung changes between extensions 2 and 3.** Differences are read only within a rung. A per-generation rate on
  e1750 / e2050 is not compared with one on e1600 / e1900; the bridge carries that comparison.
- **The limiter rungs are nominal labels**, not Elo. Only differences against the same rung are read.
- **One trajectory, one seed.** The strongest claim available is that, against a fixed Stockfish setting, the loop
  gained or did not gain at both depths over ten more generations.
- **The bridge is half-size and near the top of the band** for VA50. It is reported, never decided on.
- **Self-play has overstated the outside gain** in extension 2: both-depth ratio 0.63 [0.42, 0.89]. Self-play step
  matches therefore remain reported only.

## Verdict (2026-12-10): **NOT RESOLVED** by the registered rule

The driver ran 2026-12-10 05:02:45 → 10:32:20 in one attempt (wrapper `run_VAext3 attempt 1 rc=0`). It wrote
`run_VAext3/rule.json` with the word `NOT RESOLVED`, read on the primary rungs at both depths. No fallback rung was
needed.

**What the word says, and what it does not say:**

- **It is not a plateau.** The 95 % upper bound is above +30 at both depths (+89.7 and +41.7).
- **It is not "still improving".** The 256-sim lower bound is below 0 (−3.7).
- At 100 sims VA50 is clearly ahead of VA40 against e1750. At 256 sims the gain against e2050 is small and
  unresolved. The rule needs both depths, so the word is NOT RESOLVED.

### How the numbers here were checked

I recomputed every reading below from the per-game rows with my own standard-library script (`recompute_ext3.py`). It
imports no bank code, and it read:

- the cells' `games_*.jsonl`;
- the direct blocks' `games.jsonl`;
- the loop arenas' `games.jsonl`.

The method is extension 2's:

- **Pair score:** the mean of the two colours.
- **Elo:** 400·log10(m/(1−m)).
- **Paired differences:** by opening pair, with the delta method.
- **Bootstraps:** percentile, resampling opening pairs.

All levels, differences, standard errors and the word agree with the driver's lines to 0.1 Elo. The ratio and gap
intervals use the driver's seed (2026121001) and agree to 0.1. The files are banked in
`analysis_vaext3_verdict_20261210/` (`SHA256SUMS` sha256 `924ab20a6f51b3070cf0c9af766b5517dd6228e019303c4438f7f091a052d288`). Nothing in this verdict was executed from the
bank: scripts ran from scratch copies, CPU only.

### The deciding reading

All 800 pairs per net per depth.

| Depth, rung | VA40 score (Elo vs rung) | VA50 score (Elo vs rung) | VA50 − VA40, paired |
|---|---|---|---|
| 100 sims, e1750 | 0.437 (−43.9 [−60.6, −27.4]) | 0.534 (+23.7 [+7.2, +40.3]) | **+67.6 [+45.5, +89.7]** (SE 11.3) |
| 256 sims, e2050 | 0.552 (+36.6 [+20.5, +52.9]) | 0.579 (+55.6 [+38.9, +72.6]) | **+19.0 [−3.7, +41.7]** (SE 11.6) |

**Interim** (generation 45, pairs [0, 400), reported only): VA45 − VA40 read +7.5 [−25.3, +40.3] at 100 sims and +4.4
[−29.2, +38.0] at 256. The kill check said CONTINUE.

### Reported only (decides nothing)

**The direct match VA50 − VA40**, two 400-game blocks per depth, pooled:

| Depth | VA50 − VA40 | Pentanomial |
|---|---|---|
| 100 sims | +60.5 [+37.0, +84.6] | 124/29/166/23/58 |
| 256 sims | +70.0 [+47.3, +93.3] | 123/31/175/24/47 |

**Outside against direct**, from the driver's estimator (2,000 resamples, seed 2026121001):

| | Ratio | Gap, outside − direct |
|---|---|---|
| 100 sims | 1.12 [0.67, 1.92] | +7.0 [−25.6, +37.8] |
| 256 sims | 0.27 [−0.05, 0.66] | **−51.0 [−85.8, −18.6]** |
| Both depths | 0.66 [0.40, 1.00] | −22.0 [−45.3, +0.0], not resolved |

**The bridge** (extension 2's rungs, VA50 on pairs [0, 400) only):

| Depth, rung | VA40 score | VA50 score | VA50 − VA40, paired |
|---|---|---|---|
| 100 sims, e1600 | 0.669 | 0.698 | +23.6 [−12.1, +59.3] (SE 18.2) |
| 256 sims, e1900 | 0.693 | 0.767 (**above the 0.75 band**) | +65.8 [+28.2, +103.4] (SE 19.2) |

VA40's scores here are on pairs [0, 400). Over all 800 pairs they are 0.663 and 0.705.

**The loop's own matches, generations 41–50:**

- **`vs_prev_s100` steps** (each interval about ±32; the steps sum to +60.5):

  | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 | 50 |
  |---|---|---|---|---|---|---|---|---|---|
  | +47.2 | +41.9 | −11.3 | −12.2 | +21.7 | −13.0 | −14.8 | −29.6 | −10.4 | +41.0 |

- **`avg_vs_raw_s100`:** between +43.7 and +147.2 at every generation. The average beats the raw net.
- **`vs_back5_s256`:** +13.0 [−18.0, +44.3] at generation 41 and +51.6 [+19.0, +85.2] at generation 46.

### Outside gain per generation, by stretch

These rates are comparable only within a rung. Rows on e1600 / e1900 are not comparable with rows on e1750 / e2050.

| Stretch | Rung at 100 sims | Per generation at 100 (total) | Rung at 256 sims | Per generation at 256 (total) | Pairs |
|---|---|---|---|---|---|
| 21 → 26 | e1600 | +6.2 [+1.7, +10.7] (+31.0) | e1900 | +5.6 [+0.9, +10.4] (+28.2) | 800 |
| 26 → 30 | e1600 | +8.8 [+2.9, +14.7] (+35.1) | e1900 | +7.8 [+1.6, +13.9] (+31.1) | 800 |
| 30 → 40 | e1600 | +4.7 [+2.4, +7.1] (+47.4) | e1900 | +6.4 [+4.0, +8.8] (+64.0) | 800 |
| 40 → 50, bridge | e1600 | +2.4 [−1.2, +5.9] (+23.6) | e1900 | +6.6 [+2.8, +10.3] (+65.8) | 400 |
| 40 → 50, primary | e1750 | +6.8 [+4.5, +9.0] (+67.6) | e2050 | +1.9 [−0.4, +4.2] (+19.0) | 800 |

The 40 → 50 bridge row at 256 has VA50 above the band.

### Mechanism readings (reported only; readings with their limits, not conclusions)

**(a) The two rungs at each depth disagree, in opposite directions.**

- At 100 sims, the higher rung reads the larger gain: +67.6 on e1750 against +23.6 on e1600.
- At 256 sims, the higher rung reads the smaller gain: +19.0 on e2050 against +65.8 on e1900.
- Is the primary-minus-bridge difference itself resolved? The test uses the same two nets on the same pairs [0, 400),
  paired by opening pair, by the delta method over all four arms, with a check by bootstrap (seed 2026121011,
  2,000 resamples):
  - **100 sims:** (e1750 gain) − (e1600 gain) = +39.6 [−6.8, +85.9] (SE 23.7; bootstrap [−7.3, +83.1]). **Not
    resolved.**
  - **256 sims:** (e2050 gain) − (e1900 gain) = −52.1 [−100.7, −3.5] (SE 24.8; bootstrap [−103.7, −6.0]).
    **Resolved, but only just**, and the e1900 arm has VA50 above the band (0.767), where a score difference maps to
    Elo least reliably.
- **The depth contrast**, (gain at 100) − (gain at 256) on the same pairs (bootstrap seed 2026121012), flips with the
  rung pair:
  - **Primary rungs** e1750 / e2050, all 800 pairs: +48.6 [+16.1, +81.3]. Resolved: the gain is larger at 100 sims.
  - **Bridge rungs** e1600 / e1900, pairs [0, 400): −42.2 [−95.5, +11.4]. Not resolved, and the opposite sign.
- **So "the gain shrinks with depth" is not established by this run.** On the deciding rungs the 100-sim gain is the
  larger one. On the bridge rungs it points the other way. How big a depth effect looks depends on which rung measures
  it.
- **Limits.**
  - The bridge is half-size, and VA50 is out of band on e1900.
  - The rungs are nominal limiter labels, not Elo.
  - Neither reading separates "the net's gain differs by depth" from "the measuring opponent's sensitivity differs by
    strength".

**(b) Transfer of self-play gains to a stronger outside opponent.**

- At 256 sims the outside gain is resolved below the direct one: a gap of −51.0 [−85.8, −18.6] and a ratio of 0.27.
  At 100 sims it is not (+7.0, ratio 1.12).
- Over both depths the ratio is 0.66 [0.40, 1.00], close to extension 2's 0.63 [0.42, 0.89].
- The per-depth pattern reversed between the two extensions:
  - Extension 2, on e1600 / e1900: ratio 0.46 at 100 sims (overstated) and 0.89 at 256.
  - Extension 3, on e1750 / e2050: ratio 1.12 at 100 sims and 0.27 at 256.
- Extension 3's bridge reproduces extension 2's pattern on extension 2's rungs. Taking the bridge against the direct
  match, the ratio is about 0.39 at 100 sims (+23.6 / +60.5) and about 0.94 at 256 (+65.8 / +70.0). That is a point
  ratio; the bridge interval is wide.
- **What the data can say:**
  - In aggregate, the outside gain has been the smaller one in both extensions: both-depth ratio 0.63 [0.42, 0.89]
    in extension 2, and 0.66 [0.40, 1.00] here. Only extension 2 resolved it. Here the both-depth gap, −22.0
    [−45.3, +0.0], is not resolved.
  - Which depth carries the shortfall follows the rung pair, not the extension.
- **What it cannot say:**
  - Whether self-play gains transfer less against a stronger opponent as such. The stronger rung shrank the 256-sim
    gain but grew the 100-sim gain, so "stronger opponent → less transfer" fits one depth and contradicts the other.
  - One trajectory, and two nominal rungs per depth, cannot separate the net from the yardstick.

**(c) The interim against the final.**

- On the shared pairs [0, 400) of the deciding rungs, the second half of the extension is:

  | Depth, rung | VA50 − VA45 | VA50 − VA40, same 400 pairs |
  |---|---|---|
  | 100 sims, e1750 | **+55.7 [+22.0, +89.4]** (SE 17.2), resolved | +63.2 [+31.5, +94.9] |
  | 256 sims, e2050 | +9.3 [−26.0, +44.6] (SE 18.0), not resolved | +13.7 [−17.8, +45.3] |

- At 100 sims, VA50 − VA45 is resolved on its own. As a point reading, almost all of the 40 → 50 gain sits in
  generations 46–50.
- **Did the two halves gain at different rates? Not resolved.** The test is (VA50 − VA45) − (VA45 − VA40) on the same
  400 pairs, by the delta method over the three arms. The script is `halves.py`, banked after review in
  `analysis_vaext3_verdict_halves_20261210/` (`SHA256SUMS` sha256 `4284914dbfe2291105470fbca8442d09fea3a440138b1da376442533e8ae746c`):

  | Depth, rung | Second half minus first half |
  |---|---|
  | 100 sims, e1750 | +48.3 [−10.2, +106.8] (SE 29.8) |
  | 256 sims, e2050 | +4.9 [−56.4, +66.2] (SE 31.3) |

  The timing is a point pattern only. A steady rate across the ten generations stays compatible, so the interim's
  near-zero VA45 reading (+7.5) may be noise around a steady rate.
- At 256 sims neither half is resolved.
- The loop's self-play steps do not show the same timing. The `vs_prev_s100` steps for generations 46–49 are all
  negative, and generation 50 is +41.0. Self-play steps and outside levels measure different things, and each step is
  ±32.
- **Limits.** These are 400 pairs per half. The VA45 cells exist only at the interim rungs and pairs. One trajectory
  could not show whether an uneven pace is typical, even if this one were resolved.

**(d) Held-out policy CE, VA50 against VA40** (CPU only, the lint-ci-pin python; the extension 2 method and scripts,
unchanged):

- **Check.** VA50's own nets reproduce the train manifest's held-out readings exactly:
  - average: policy CE 1.5397, value NLL 0.6217;
  - raw: 1.5871 / 0.6370.
  VA40's nets on the fixed set reproduce extension 2's values exactly (2.2109 / 2.1875).
- **Readings.** Game-clustered, z = mean / SE:

  | Set | VA50avg − VA40avg policy CE | VA50 − VA40 (raw) policy CE | VA50avg − VA40avg value NLL |
  |---|---|---|---|
  | Newest: generation 50's held-out rows (4,682 rows, 210 games) | **−0.156 (z −14.8)** | −0.135 (z −11.9) | −0.013 (z −2.3) |
  | Fixed older: the generation-15 set (4,309 rows, 193 games) | +0.016 (z +1.1) | **+0.038 (z +2.4)** | −0.001 (z −0.2) |

- **What it shows.**
  - On its own newest games, VA50 fits clearly better than VA40. That is **expected by construction**, as in
    extension 2: VA50 trained on data from the same distribution. It is not strength evidence.
  - On the fixed older set there is no improvement. The averaged nets are level, and the raw VA50 is slightly worse
    (z +2.4).
  - Extension 2 had the same signature (VA40avg − VA30avg: −0.148 on its newest set, +0.030 on the fixed set). So
    the loop keeps fitting its own current distribution, without gaining on older positions.
  - The raw VA50's value head is pessimistic on its own games (q bias −0.054, z −13.7 against VA40). The average
    removes this (q bias +0.005). This is the same averaging effect seen before.
- **Limits.** Policy CE against the loop's own search targets measures agreement with the loop's search, not
  strength. One older set and one newest set.

### Cost and attempts

- **Wall clock:** 05:02:45 → 10:32:20, that is **5.49 h**, in one attempt (rc 0).
- **No waits:** the log has no gate-wait or retry line. The whole span counts as GPU time.
- **Registered estimate:** about 5.4 h, with no fallback rung needed.

### Consequence (as registered, plus one coordinator decision; no new registration)

- **This record's own pre-stated consequence** for NOT RESOLVED was "no recipe change; more pairs for the same two
  nets, on a new disjoint 800-row sample".
- **It was superseded before the readout.** The [after-extension-3 registration](2026-12-10-rl-scratch-gumbel-after-va-extension-3.md)
  (#1898) merged at 09:36:19, before the word was written at 09:50:12. At that point 10 of VA50's 16 deciding cells
  were already sealed; no cell was replayed or altered. It maps PLATEAU and NOT RESOLVED to **the fork**:
  - VD, with 256-sim full searches, against VA from VA50, ten generations each;
  - decided by VD60 − VA60 through Stockfish on extension 3's read rungs.
- **The fork started automatically** at 10:32:34. The after-extension-3 driver re-derived this word from the sealed
  cells and chose the fork branch.
- **The "more pairs" readout was not run.** Coordinator decision, 2026-12-10, recorded here as a decision and not
  as a new registration: it is not run now.
  - **Why.** The registration merged as #1898 before the readout mapped NOT RESOLVED to the fork, and the GPU is
    committed to the fork and arm VF for about 14 h.
  - **What answers the practical question instead.** Is the loop still gaining at 256 sims? The fork's reported
    VA60 − VA40 reading addresses it: the same primary rungs, 20 generations, VA40's cells reused.
  - **If that reading is still unresolved at 256 after the fork,** a more-pairs readout for VA40 / VA50 is
    reconsidered then, under its own registration.
  - **This leaves one question open today:** is the 256-sim gain from VA40 to VA50 real?
- **Arm VF** ([#1899](2026-12-10-rl-scratch-gumbel-arm-vf-more-fast-moves.md)) is queued behind the fork. No recipe
  changes on this word.

### Confounds and limits (readout)

- **The two depths read on different rungs**, chosen in advance by calibration. A between-depth comparison inherits
  the rungs' different sensitivities; see (a).
- **The bridge is half-size**, and VA50 is out of band on e1900. It decides nothing.
- **One trajectory, one seed.**
