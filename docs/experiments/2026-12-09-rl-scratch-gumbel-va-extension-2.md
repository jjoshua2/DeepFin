# 2026-12-09: RL — VA extension 2: arm VA continued unchanged from generation 30 to 40, decided through Stockfish (registered; not launched)

Bank: `rl-scratch-gumbel-20261206`. Nothing is launched by this record. The coordinator starts the driver by hand
after this PR is merged.

**Why this run exists.** The owner has a standing request: when a loop still shows credible gains at its registered
endpoint, run a separate bounded extension with fixed rules for what counts as continued improvement or a plateau.
The owner's direction of 2026-12-09 is to keep the 100-sim collection recipe for now, and to try deeper self-play
first if it plateaus. On the outside rungs VA was still gaining from VA26 to VA30: +52.8 [+18.9, +86.6] at 100 sims
and +38.8 [+4.6, +73.0] at 256
([ladder 2](2026-12-08-rl-scratch-gumbel-ladder2-outside-transfer.md), pairs [0, 400)). The
[direct VA30 − VA26 match](2026-12-09-rl-scratch-gumbel-va30-direct.md) read +13.5 [−8.9, +36.0] at 100 sims and
+34.4 [+11.3, +57.9] at 256. The [VA27 optimizer comparison](2026-12-09-rl-scratch-gumbel-va27-optimizer.md) read
HOLD VA. So VA continues unchanged.

**The yardstick changes from earlier extensions.** Self-play step matches are not used to decide. The self-play to
outside conversion has differed between stretches: 0.35 [0.16, 0.58] for VA21 → VA26 and 1.91 [0.71, 6.25] for VA26 → VA30
(gap not resolved). The extension is
therefore decided through Stockfish.

Parents:

- [the VA extension](2026-12-08-rl-scratch-gumbel-va-extension.md) (generations 22–26; the validity check);
- [the equal-compute record](2026-12-08-rl-scratch-gumbel-equal-compute-and-arm-q.md) (run 1 trained generations
  27–30 with the same driver pattern);
- ladder 2 (the frozen outside settings and VA30's banked cells);
- the VA30 direct match (its estimator for the reported ratio).

## Design

### Generations 31–40

- **Settings.** Arm VA continues **unchanged**: same launcher (`launch_scratch_VA.sh`, sha256 `3c798d1b…`, `ARM=VA`,
  only `MAX_GEN` rises), same pin `5bc99931f`, same run directory `run_VA/` (continued in place), same settings. The
  average plays and the raw net trains on.
- **Validity after each generation.** The VA extension's check (`valid_to`, the same code as `run_VAext.sh` /
  `run_E.sh`, starting at generation 31):
  - V's value settings realised on every update;
  - the tail average over every update, sealed as `model_avg`;
  - train restored generation g−1's raw net, and collect played g−1's average;
  - the step and average-vs-raw matches name those files;
  - the pin is clean;
  - `run_config.json` lists exactly K's, V's and VA's one change each.

  A failed check stops the driver INVALID (exit 12).
- **The loop's own matches**, as before:
  - every generation: `vs_prev_s100` and `avg_vs_raw_s100`;
  - generations 31 and 36: the launcher's fifth-generation `vs_back5_s256` and `vs_g0001_s100`.

### The deciding yardstick: VA40 − VA30 through Stockfish

- **Nets.** VA40 − VA30, both averages (`model_avg.pt`). VA30's sha256 is pinned (`fcd46342…`). VA35 and VA40 are
  read from their sealed manifests, and the driver hashes each file before its first cell.
- **Ladder 2's frozen settings:**
  - `scripts/bt4_node_odds_match.py` at match pin `e1ee5c606`;
  - Stockfish `run_anchor/bin/stockfish` (sha256 `2764e7ef…`), 8 processes, Threads 1, Hash 16, the production
    Syzygy pair, `go nodes 4096`, the strength limiter;
  - our side at the loop arenas' search (`c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold`),
    temperature 0.1, no root noise;
  - threefold, 600 plies, seed `2026120814` (ladder 2's main seed);
  - `run_ladder2/ladder2_800.jsonl` (sha256 `c557de6f…`), 100-pair chunks, both colours.
- **Primary rungs.** e1600 at 100 sims and e1900 at 256, ladder 2's rungs. e1900 is ladder 2's frozen calibration;
  the readiness check requires `run_ladder2/calibration.json` to still say so.
- **800 opening pairs per net per depth.**
  - VA30's pairs [0, 400) at both primary rungs are already sealed in `run_ladder2/cells/`. They are re-validated by
    the same cell check and **never replayed**.
  - VA30 plays only pairs [400, 800).
  - VA40 plays all 800.
- **Estimate.** The difference of the two nets' Elo against the same rung, paired by opening pair with the delta
  method. This is `anchor_rule.diff`, the code `ladder2_rule.py` reads with.
- **Cell validity.** Each cell is checked by `anchor_rule.check`, unchanged, before it gets DONE. The check covers:
  - our sha, sims, search, temperature, noise and Syzygy;
  - the opponent's `go`, options, binary sha256, id and tablebase load;
  - the openings sha, offset and pairs;
  - draw rule, ply cap and git head;
  - every pair of the chunk exactly once per colour.

### Saturation guard and the secondary rung (mechanical; no discretion after the fact)

- **The band.** Ladder 2 used two bands:
  - [0.25, 0.75] to choose a rung by calibration;
  - < 0.10 or > 0.90 to refuse a cell's Elo as saturated.

  **This run uses [0.25, 0.75] for both choosing and reading.** A depth is read on a rung only if both nets score
  inside [0.25, 0.75] over all 800 pairs there.
- **Headroom.** VA30 scored 0.606 against e1600 at 100 sims (+74.5 [+51.3, +98.4]) and 0.623 against e1900 at 256
  (+86.9 [+63.2, +111.4]), over pairs [0, 400). A score of 0.75 is +190.8 Elo. VA40 leaves the band at a gain above
  about +116 at 100 sims and about +104 at 256.

  | VA30 → VA40 outside gain (10 generations) | VA40 vs e1600 at 100 | VA40 vs e1900 at 256 |
  |---|---|---|
  | +56 to +62 (the lowest rate so far) | 0.687 (+62) | 0.695 (+56) |
| +80 | 0.709 | 0.723 |
  | +105 | 0.738 | 0.751 |
  | +130 (about the highest rate so far) | 0.764 | 0.777 |

  Outside gains per generation so far are +6.2 / +5.6 (VA21 → VA26), +13.2 / +9.7 (VA26 → VA30) and +9.3 / +5.8
  (VA21 → VA30), at 100 / 256 sims. That projects +56 to +132 over ten generations. At the low end VA40 stays in band
  on both primary rungs (about 0.69 / 0.70); at the upper end the primary rungs may leave it. A secondary rung is
  therefore registered at **both** depths (the coordinator asked for 100 sims; 256 is at the same risk on the same
  projection).
- **Secondary rungs, chosen now by ladder 2's calibration procedure on VA30, before any VA40 cell:**
  - 20 pairs of `run_anchor/cal20.jsonl`, seed `2026120813`, against three stronger rungs per depth (weakest first):
    e1750 / e1900 / e2050 at 100 sims and e2050 / e2200 / e2350 at 256;
  - the rung where VA30 scores nearest 0.5 within [0.25, 0.75] is chosen, and a tie goes to the stronger rung;
  - none in the band, or a cell missing, means that depth has no secondary rung (NONE);
  - the choice is written once to `run_VAext2/secondary.json`;
  - e2200 and e2350 are built exactly as ladder 2's e-rungs (`UCI_LimitStrength true`, `UCI_Elo N`, `go nodes 4096`).
- **When the secondary is played.** Only if the primary rung fails the band at that depth after VA40's 800 pairs, and
  that depth has a secondary rung. Then VA40 and VA30 each play all 800 pairs on it, chunk by chunk. This is
  contingent, so the 1.3 GPU-h it can cost is spent only when needed.
- **Which rung is read at each depth:**
  1. the primary, if both nets are in band there with all 800 pairs;
  2. otherwise the secondary, if both are in band there;
  3. otherwise that depth is **UNREAD**. The rule gives no word, and a recalibration is registered separately.

### Rule (pre-committed, mechanical)

**The deciding yardstick, as the exact command** (run by the driver at stage 9; it writes `run_VAext2/rule.json` and
prints the per-depth readings, the rung each is read on, and the word):

```bash
python3 -I <bank>/va_ext2_rule.py rule <bank>/run_VAext2 <bank>
```

Applied to VA40 − VA30 on the read rung at each depth. The first clause that holds gives the word:

- **UNREAD** — a depth has no in-band rung, or a cell is saturated;
- **STILL IMPROVING** — the 95 % lower bound is above 0 at **both** depths;
- **PLATEAU** — the 95 % upper bound is below +30 at **both** depths;
- **NOT RESOLVED** — otherwise.

A resolved regression (both upper bounds below 0) reads PLATEAU under these words. The record will say so if it
happens.

| VA40 − VA30 at 100 [LB95, UB95] | at 256 [LB95, UB95] | word |
|---|---|---|
| [+5, +50] | [+3, +52] | STILL IMPROVING |
| [-10, +35] | [+5, +52] | NOT RESOLVED |
| [-15, +28] | [-20, +27] | PLATEAU |
| [-15, +28] | [-10, +33] | NOT RESOLVED |
| [-40, +5] | [-45, +2] | PLATEAU |
| [+10, +60] | [-8, +40] | NOT RESOLVED |

**Power** (`va_ext2_rule.py power`). It uses ladder 2's 800-pair paired SEs for VA26 − VA21: 11.4 at 100 sims and
12.2 at 256. It assumes the same true gain at both depths and independent depths (different games), with a normal
approximation:

| true gain at both depths | P(STILL IMPROVING) | P(PLATEAU) | P(NOT RESOLVED) |
|---|---|---|---|
| +0 | 0.00 | 0.52 | 0.48 |
| +10 | 0.02 | 0.16 | 0.83 |
| +20 | 0.16 | 0.02 | 0.83 |
| +30 | 0.52 | 0.00 | 0.48 |
| +40 | 0.85 | 0.00 | 0.15 |
| +60 | 1.00 | 0.00 | 0.00 |

- STILL IMPROVING needs a true gain of about +30 at both depths for even odds, and about +40 for 85 %. The historical
  rate projects +56 to +132 over ten generations.
- PLATEAU fires about half the time at a true gain of zero, and rarely above +10.
- A true gain of +10 to +25 over ten generations mostly reads NOT RESOLVED.
- Near the top of the band the slope of Elo in score is about 1.3× larger, so the SE can rise to about 13–15. At SE
  14 at both depths the same code gives:

  | true gain at both depths | P(STILL IMPROVING) | P(PLATEAU) | P(NOT RESOLVED) |
  |---|---|---|---|
  | +0 | 0.00 | 0.33 | 0.67 |
  | +10 | 0.01 | 0.09 | 0.90 |
  | +20 | 0.09 | 0.01 | 0.90 |
  | +30 | 0.33 | 0.00 | 0.67 |
  | +40 | 0.66 | 0.00 | 0.34 |
  | +60 | 0.98 | 0.00 | 0.02 |

**In short.** PLATEAU is a strict word. It needs an estimate below about +3 to +8 at both depths (30 − 1.96 × SE), so
even at a true gain of zero it fires only a third to a half of the time (about 0.33 at SE 14). A missing PLATEAU is
therefore not evidence of gain. STILL IMPROVING is likely only for a true gain of about +40 or more at both depths
(about 0.66 at SE 14). A true gain of +10 to +30 over ten generations will most likely read NOT RESOLVED.

**Pre-stated consequences** (each is registered separately; nothing here changes a recipe by itself):

- **STILL IMPROVING:** the recipe continues, and the next bounded extension is proposed.
- **PLATEAU:** register the deeper-self-play arm, as the owner directed: 256-sim full searches from VA40, arm D's
  design.
- **NOT RESOLVED:** no recipe change. What runs next is more pairs for the same two nets, never a changed rule. That
  means a new disjoint 800-row sample from the EVAL book (2,980 eligible rows remain outside main200, cal20 and
  ladder2_800), registered separately.
- **UNREAD:** no word; a recalibration of the out-of-band depth is registered separately.

### Interim and kill rule

- **VA35 interim (reported only).** After generation 35, VA35 plays pairs [0, 400) at both primary rungs. VA35 − VA30
  is read on those pairs.
- **Kill.** The driver stops after the interim if VA35 − VA30 has a 95 % upper bound **below −20 at both depths**
  (cells unsaturated). That reads **KILLED, not PLATEAU**: generations 36–40 are not run, and the regression is
  diagnosed with no new settings.
- The loop's per-generation validity checks above also stop the run, as INVALID.

### Reported only (decides nothing)

- **The direct VA40 − VA30 match.** One fixed final sample: 2 × 400 games per depth at 100 and 256 sims, seeds
  2026120602 / 2026120603. It uses the same `launch_scratch_VA.sh xmatch` path as `run_va30_direct.sh` (`ARM` unset,
  `XCS=1.0`). Each block is checked by `va_ext2_rule.py dcheck` (`va30_direct.py`'s block check), and the blocks are
  pooled by the unchanged `blocks_rule.py pool`.
- **The outside / direct ratio and gap.** `va30_direct.py`'s estimator, generalised by argument in `va_ext2_rule.py
  report` (same bootstrap: 2,000 resamples, seed 2026121001). Outside is VA40 − VA30 on the read rung over all 800
  pairs. The gap names the direction: understated / overstated / not resolved.
- **The contrast on the other rung**, if both nets played all 800 pairs there.
- **The loop's matches for 31–40:** step matches with their sum, average-vs-raw, and the fifth-generation matches.
- **Mechanism contrasts, VA40 vs VA30.** Policy cross-entropy and value NLL on the same held-out rows, and
  policy-target entropy. These come from a CPU-only analysis directory after the run, by the VA extension's method
  (`analysis_vaext_mech`), not from the driver.

### Stage order (one driver; the GPU is never left idle between stages; a failure stops cleanly)

| # | stage | cells / generations |
|---|---|---|
| 1 | VA30's banked ladder 2 cells re-validated (not replayed) | 8 checks |
| 2 | VA30's missing primary cells, pairs [400, 800) | 8 cells |
| 3 | secondary-rung calibration on VA30 → `secondary.json` | 6 cells of 20 pairs |
| 4 | generations 31–35 | 5 |
| 5 | VA35 interim cells, pairs [0, 400); kill check | 8 cells |
| 6 | generations 36–40 | 5 |
| 7 | VA40 primary cells, all 800 pairs | 16 cells |
| 8 | secondary rung where a primary depth leaves the band (contingent) | 16 cells per depth |
| 9 | the rule | — |
| 10 | direct VA40 − VA30 | 4 blocks |
| 11 | reported-only readings | — |

Before every generation, cell and block there is a readiness check and `STOP_ALL`. Units of resume:

- **A cell.** It gets DONE only after `anchor_rule.check` passes. A cell without DONE is moved aside to
  `<cell>.partial_<UTC>` and replayed whole.
- **A generation.** The loop's own unit of resume.
- **A direct block.** The launcher skips a block with DONE.

Nothing is deleted. The GPU gate is the launcher's own for generations and direct blocks, and ladder 2's driver gate
(three idle samples 20 s apart, then the match script's own gate with retries) for cells.

## Readiness, driver, recovery

**`check_VAext2_ready.sh`** runs before every stage. It refuses unless all of these hold:

- `launch_scratch_VA.sh` is the registered file.
- Arm VA's loop worktree (`5bc99931f`), the xmatch worktree (`7617972af`) and the ladder worktree (`e1ee5c606`) are
  each at their pin with no tracked edits.
- `va_ext2_rule.py` and the unchanged `ladder2_rule.py`, `anchor_rule.py` and `blocks_rule.py` are the registered
  files.
- VA30 is sealed: the manifest names the pinned sha, and the file hashes to it.
- `run_ladder2/calibration.json` names e1900.
- The VA30 direct match has finished (its finished line in `arms.log`).
- This PR is merged.
- There is no `STOP_ALL`.
- No other bank stage or driver runs:
  - no live `launcher.pid` in a `run_*` directory except `run_VA` and `run_x_VA_VA`;
  - no live `arms_*.pid` except `arms_VAext2.pid`;
  - no live process running a bank `*.sh` or `*.py` that is not an ancestor of the check.
- No dry-run override (`X2_FAKE_MERGED`, `X2_PINW`) is set on the registered bank.

**`run_VAext2.sh`:**

- At start it verifies the check's sha256 and refuses its dry-run overrides (`X2_PY`, `X2_L`, `X2_READY`,
  `X2_FAKE_MATCH`, `X2_DRY`) on the registered bank. Both refusals exit 9 before anything is written.
- It re-checks the ladder pin worktree, the Stockfish binary, `cal20.jsonl` and `ladder2_800.jsonl` by sha256.
- It runs the stages above.
- Exit codes: 0 done, KILLED or `STOP_ALL`; 1 a stage failed (the rerun resumes); 3 not ready; 8 GPU not idle;
  9 refused; 12 INVALID.

**The command** (the coordinator runs it after this PR is merged; never started automatically):

```bash
cd <bank> && setsid nohup bash -c 'for i in 1 2 3 4 5 6 7 8; do ./run_VAext2.sh; rc=$?; echo "$(date -Is) run_VAext2 attempt $i rc=$rc"; case $rc in 1|3|8) sleep 600;; *) break;; esac; done' >> launch_VAext2_driver.out 2>&1 < /dev/null &
```

**Why the command is a bounded rerun loop.** The driver exits rather than waits in three cases:

- the GPU is not idle for 600 s: exit 8 from a cell, or exit 1 from a generation or direct block;
- readiness fails: exit 3. The check asks GitHub before every stage, about 60 times, so one network blip is enough.

This is how arm Q's first driver died on 2026-12-08. The wrapper reruns the driver up to eight times, ten minutes
apart, on exit codes 1, 3 and 8 only. Exit 0 (done, KILLED or `STOP_ALL`), 9 (refused) and 12 (INVALID) end it.

- **Exit 1 is rerun, by decision.** A deterministic failure wastes at most eight short attempts. A busy GPU during a
  generation no longer ends the night.
- **Every rerun is the same registered driver, and idempotent** (as under Recovery). DONE cells are kept, unfinished
  cells are moved aside and replayed, sealed generations are skipped, direct blocks with DONE are skipped, and
  `secondary.json` is written once and never rewritten.
- **Logging.** Each attempt's start is logged by the driver ("start: …" in `arms.log`). Each attempt's exit code is
  logged by the wrapper (`run_VAext2 attempt <i> rc=<rc>` in `launch_VAext2_driver.out`). `rc` is captured before
  the `echo`, so it is the driver's code and not `date`'s.
- `touch <bank>/STOP_ALL` still stops it. The driver exits 0 and the wrapper ends.
- The wrapper shell is an ancestor of every readiness check, so the check does not count it as a bank script.

**Wrapper checks** (CPU, scratch directory):

- *A fake driver returning a code sequence* (the same line, with the sleep set to 0):
  - 8, 1, 3, 0 → four attempts, rc 8 / 1 / 3 / 0, then stop;
  - 8, 1, 12 → three attempts, stop at 12;
  - 9 → one attempt;
  - ten 1s → exactly eight attempts;
  - 3, 0 → two attempts.
- *The installed driver on a stub bank*, with a readiness stub that fails once mid-run: attempt 1 exits 3 before cell
  `e1900_VA30_s256_c4`, and attempt 2 resumes and finishes (rc 0, STILL IMPROVING). 38 cells were played, each once,
  with no partial asides.

**Launch notes.**

- **Start it from a clean shell.** The driver does not strip an inherited gate-pass marker or `CUDA_VISIBLE_DEVICES`
  from its environment. Both pass through to the launcher, the arena and the match.
- The readiness check refuses while any bank `*.sh` or `*.py` runs, including a `tail` or editor that names one by its
  bank path. Close it and rerun.

**Recovery.** `touch <bank>/STOP_ALL` stops the driver between stages. `run_VA/loop/STOP` drains the loop. Rerunning
the same command resumes:

- a cell with DONE is kept, and a cell without DONE is moved aside and replayed;
- a sealed generation is skipped by the loop;
- a direct block with DONE is skipped.

**What it writes:**

- `run_VAext2/` (cells, `secondary.json`, `rule.json`, `select.err`);
- generations 31–40 and their loop matches under `run_VA/` (as every extension has);
- four direct blocks and their summaries under `run_x_VA_VA/`;
- `launch_VAext2.out`, `launch_xVAext2.out`, `arms_VAext2.pid` (removed on exit) and lines in `arms.log`.

Rollback (owner) means deleting those. Generations 31–40 can be removed only together with everything that read them.
It touches no live yaml, production run or shared input; this is the scratch bank only.

**Banked** (rule 4):

- every cell's `games_<cell>.jsonl` (pair, colour, result), settings and PGN;
- every direct block's `games.jsonl` and `results.jsonl`;
- every generation's manifests and loop matches.

## Cost (from banked timings)

| part | banked timing | ≈ time |
|---|---|---|
| generations 31–40 | VA gens 29 / 30 took 15.0 / 14.3 min with their two loop matches; gens 31 and 36 add `vs_back5_s256` (6.8 min at gen 21) and `vs_g0001_s100` (1.2 min) plus two gates | 166 min |
| outside cells, 100 sims × 16 (VA30 4, VA35 4, VA40 8) | ladder 2 / VA27 deciding cells ≈ 1.3 min + ≈ 40 s gate | 32 min |
| outside cells, 256 sims × 16 | ≈ 2.15 min + ≈ 40 s gate | 45 min |
| calibration cells × 6 | ladder 2's 20-pair cells took 40–42 s + gate | 8 min |
| direct blocks × 4 | 2.7–2.9 / 6.7–7.3 min + gates | 22 min |
| **total without a secondary rung** | | **≈ 4.6 GPU-h** |
| contingent secondary rung: 100 sims / 256 sims | 16 cells each | +32 / +45 min (at most ≈ 5.8 GPU-h) |

## Dry runs (CPU only; stub banks; the real driver and rule file; stub launcher, stub match, stub readiness)

**Stub setup.** Each stub bank holds:

- copies of VA30's real manifest (its model file linked read-only for hashing) and `run_config.json`;
- VA30's eight real ladder 2 cells, `calibration.json`, `ladder2_800.jsonl` and `cal20.jsonl`;
- the reference search record;
- the four rule files.

The stubs behave as follows:

- **Stub loop.** It writes generations 31..G with manifests that pass `valid_to`, model files whose sha256 the
  manifests name, and the loop matches.
- **Stub match.** It writes the files `anchor_rule.check` reads, with seeded wins and losses at a fixture probability
  per cell.
- **Stub xmatch.** It writes `results.jsonl` and `games.jsonl` from a fixture pentanomial.

| scenario | exit | result |
|---|---|---|
| improving (VA40 0.69 / 0.72 vs VA30 0.61 / 0.64) | 0 | all 11 stages; banked cells valid; secondary rungs frozen (e1900 / e2050); interim CONTINUE; +59.7 / +59.0 → STILL IMPROVING; direct, ratio, gap and loop lines |
| VA40 at 0.82 vs e1600 | 0 | "100 sims: a net leaves [0.25, 0.75] …"; VA40 and VA30 play e1900 at 100; that depth is read there |
| VA40 = VA30 | 0 | −16.5 / −11.7 → PLATEAU |
| VA35 far below VA30 | 0 | interim KILLED; generations 36–40 not run |
| VA40 at 0.85 vs e1600, no secondary rung in band at 100 | 0 | 100 sims UNREAD → UNREAD |
| generation 33 collected from the raw net (mutant) | 12 | INVALID from `valid_to` |
| a VA40 cell recorded with another search (mutant) | 12 | INVALID from `anchor_rule.check` |
| a banked VA30 cell's settings altered (mutant) | 12 | "INVALID banked cell e1900_VA30_s256_c2: ours.sims" |
| the loop fails at generation 37 | 1 | stops; the rerun plays no cell twice (22 cells, then 16 more) and reads STILL IMPROVING |
| not ready / `STOP_ALL` | 3 / 0 | stops before anything runs |

**Rule mutants** (`va_ext2_rule.py`):

- **The band check removed.** The out-of-band scenario reads e1600 at +185.1 instead of switching to the secondary,
  and the word flips from NOT RESOLVED to STILL IMPROVING.
- **The kill on the lower bound.** A null VA35 is KILLED instead of CONTINUE.

**Override refusals.** These use a copy whose registered-bank constant points at a scratch bank:

- each of `X2_PY`, `X2_L`, `X2_READY`, `X2_FAKE_MATCH` and `X2_DRY` → exit 9, nothing written;
- a missing or altered check file → exit 9;
- **mutant**: with the refusal block removed, the same call proceeds and writes 34 lines to `arms.log` and 14 cells
  into the "registered" bank.

**Installed files.** Installed in the bank and pointed at a stub bank, the registered check reads NOT READY for
exactly one reason: PR 1886 is unmerged. Every other condition passes: the three pinned worktrees, the four scripts,
VA30's seal, ladder 2's e1900 and the VA30 direct finished line. With a merge faked, it reads READY. It catches each
of these: a one-byte change to `va_ext2_rule.py`, `STOP_ALL`, and a missing VA30-direct finished line. The installed
driver, on a stub bank with the stubs, finishes with exit 0 and STILL IMPROVING. Neither installed file was run
against the live bank.

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; none launched)

| file | sha256 | role |
|---|---|---|
| `run_VAext2.sh` | `41e078275ad6bf549f10b49dd154d4dd61c4f00c55e44f00afcebf7b29fbbf65` | driver (pins `check_VAext2_ready.sh`) |
| `check_VAext2_ready.sh` | `8ebee413cc999e2fe64d132f169b38fa49edf73d198129bd261fdd2156894594` | readiness (`REC_PR=1886`; pins `va_ext2_rule.py`) |
| `va_ext2_rule.py` | `7c7e09bb458a9b28f7510cfc60d7da532382f918a493ec8c2582288aaf14b771` | plans, rung choice, kill check, rule, direct check, reported readings |
| `launch_scratch_VA.sh`, `ladder2_rule.py`, `anchor_rule.py`, `blocks_rule.py` | `3c798d1b…`, `50f62394…`, `e0eb86a7…`, `52f2ba61…` | unchanged, called |

## Confounds and limits

- **One trajectory.** VA30 → VA40 is ten generations of one loop seed.
- **Limiter rungs are nominal** (ladder 2). Only differences between nets against the same rung are read. A
  secondary-rung reading is a different estimand from a primary one.
- **The two nets share openings by pair and colour only.** Search and Stockfish's limiter are not deterministic.
- **Time.** VA30's pairs [0, 400) were played at midday on 2026-12-09 (about 12:10–13:15 EST). Its pairs [400, 800)
  and every VA35 / VA40 cell are played later, on a different day's load. The binary, pin, settings and openings are
  sha-checked, but machine state and thermal load are not.
- **The reported ratio** uses different opening samples for outside and direct, as before.
