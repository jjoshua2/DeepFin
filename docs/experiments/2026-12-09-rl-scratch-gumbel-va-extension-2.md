# 2026-12-09: RL — VA extension 2: arm VA continued unchanged from generation 30 to 40, decided through Stockfish (registered; ran 2026-12-09/10; **READ 2026-12-10: STILL IMPROVING** — VA40 − VA30 +47.4 [+23.6, +71.3] at 100 sims vs e1600, +64.0 [+39.7, +88.3] at 256 vs e1900)

Bank: `rl-scratch-gumbel-20261206`. Registered by this record and started by the coordinator after merge; ran
2026-12-09 23:41:05 → 2026-12-10 04:24:17. [Verdict below](#verdict-2026-12-10-still-improving-by-the-registered-rule).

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

## Verdict (2026-12-10): **STILL IMPROVING** by the registered rule

The driver ran 2026-12-09 23:41:05 → 2026-12-10 04:24:17 (attempt 1, rc 0). It wrote `run_VAext2/rule.json`:
`STILL IMPROVING`, read on the primary rungs at both depths.

**What it supports, and no more:** against a fixed Stockfish setting, the loop gained at both depths over ten more
generations, on one trajectory.

### How the numbers here were checked

Every reading below was recomputed from the per-game rows by my own standard-library script, which imports no bank
code. It covers:

- the cells' `games_*.jsonl`;
- the direct blocks' `games.jsonl`;
- the loop arenas' `games.jsonl`.

The method:

- **Pair score:** the mean of the two colours.
- **Elo:** 400·log10(m/(1−m)).
- **Paired differences:** by opening pair, with the delta method.
- **Bootstraps:** percentile, resampling opening pairs.

All levels, differences, standard errors and the word agree with the driver's lines to 0.1 Elo. Bootstrap intervals
agree to within about 2 Elo, which is Monte Carlo noise from a different seed and resampling order. The recompute
files are banked in `analysis_vaext2_verdict_20261210/` (`SHA256SUMS` sha256 `9dc23165426f07aa9177d537fe65e055e39a26bb81880188941ffb1de6098eb3`).

### The deciding reading

All 800 pairs per net per depth.

| Depth, rung | VA30 score (Elo vs rung) | VA40 score (Elo vs rung) | VA40 − VA30, paired |
|---|---|---|---|
| 100 sims, e1600 | 0.600 (+70.2 [+53.2, +87.5]) | 0.663 (+117.7 [+100.8, +135.0]) | **+47.4 [+23.6, +71.3]** (SE 12.2) |
| 256 sims, e1900 | 0.623 (+87.4 [+70.2, +104.9]) | 0.705 (+151.3 [+134.1, +169.3]) | **+64.0 [+39.7, +88.3]** (SE 12.4) |

Clause by clause:

1. **UNREAD?** No. Both nets are inside [0.25, 0.75] on both primary rungs, so the secondary rungs were not
   played. They were calibrated on VA30 before any VA40 cell, as registered: e1750 at 100 sims (VA30 0.338 over 20
   pairs; e1900 0.213, e2050 0.088) and e2050 at 256 (0.475; e2200 0.325, e2350 0.150).
2. **STILL IMPROVING?** Yes. The 95 % lower bound is above 0 at both depths: +23.6 and +39.7.

The word is **STILL IMPROVING**.

### Run validity

- **Generations 31–40: all valid.** Each passed the per-generation check:
  - 315 to 333 updates, each averaged into `model_avg`;
  - realised value-head step ratio 0.25000000 every generation;
  - `realised_w_wdl` 0.25 and policy-target temperature 1.0 every generation;
  - train restored generation g−1's raw net, and collect played g−1's average.
- **Cells: 38, all sealed.**
  - Counted: 8 VA30, 6 calibration, 8 VA35 and 16 VA40.
  - Each has `DONE` after `anchor_rule.check`, and none was moved aside as partial.
  - VA30's 8 banked ladder 2 cells were re-validated and not replayed.
- **No gate refusals and no reruns.** The extension 2 lines of `arms.log` and the three launch logs contain no
  refusal or retry. The wrapper logged one attempt, rc 0.
- **Why generations 31 and 36 took about 25 minutes instead of about 15.5.** The loop's timeline shows the cause. In
  every generation collect plus train took 7.5 to 8.0 minutes, and the two per-generation matches took about 2.8
  minutes each. Generations 31 and 36 also ran the launcher's fifth-generation matches, as registered:
  - `vs_back5_s256`: 6.9 and 6.6 minutes;
  - `vs_g0001_s100`: 1.3 and 1.4 minutes;
  - with their gates.

  Nothing else differed.

### Interim (reported only)

VA35 − VA30 on pairs [0, 400):

| Depth | VA35 − VA30 |
|---|---|
| 100 sims | +27.3 [−5.4, +60.1] (SE 16.7) |
| 256 sims | +45.1 [+11.4, +78.7] (SE 17.2) |

The kill check read CONTINUE.

### Reported only (decides nothing)

**The direct VA40 − VA30 match** pools 2 × 400 games per depth:

| Depth | VA40 − VA30 | Pentanomial |
|---|---|---|
| 100 sims | +103.7 [+80.8, +127.5] | 141/37/172/13/37 |
| 256 sims | +72.2 [+48.7, +96.4] | 125/43/159/17/56 |

**Outside against direct**, from the driver's estimator (2,000 resamples, seed 2026121001):

| | Ratio | Gap, outside − direct |
|---|---|---|
| 100 sims | 0.46 [0.23, 0.75] | −56.3 [−89.6, −22.1] |
| 256 sims | 0.89 [0.50, 1.50] | −8.3 [−43.1, +26.7] |
| Both depths | **0.63 [0.42, 0.89]** | −32.3 [−56.0, −8.6] |

- At both depths together, **self-play overstated the outside gain**. My recompute gives the same point values, with
  both-depth intervals of 0.63 [0.44, 0.90] and −32.3 [−55.3, −7.7].
- The direction has changed between stretches:
  - VA21 → VA26: 0.35, overstated;
  - VA26 → VA30: 1.91, not resolved;
  - VA30 → VA40: 0.63, overstated.

  Self-play step matches stay reported only.

**The loop's own matches, generations 31–40:**

- **`vs_prev_s100` steps:**

  | 31 | 32 | 33 | 34 | 35 | 36 | 37 | 38 | 39 | 40 |
  |---|---|---|---|---|---|---|---|---|---|
  | +16.5 | +11.3 | −5.2 | −21.7 | +37.5 | +48.1 | −22.6 | +12.2 | +18.3 | +11.3 |

  - Each step's interval is about ±32.
  - Only 35 and 36 are resolved above 0, and none is resolved below.
  - **The steps sum to +105.5.** This is close to the direct 100-sim reading (+103.7) and about twice the outside one
    (+47.4).
- **Average against raw (`avg_vs_raw_s100`):** every generation is resolved above 0. The values run from +50.7
  (generation 31) to +205.0 (generation 32), and the other eight are +53.4 to +133.9. The average keeps beating the
  raw net it is built from at 100 sims.
- **Fifth-generation matches:**
  - `vs_back5_s256`: +34.0 [+0.5, +68.1] at 31 and +57.0 [+26.2, +88.7] at 36;
  - `vs_g0001_s100`: 400 of 400 games won at both 31 and 36, so no Elo is defined.

### Outside gain per generation, by stretch (reported only)

All on e1600 (100 sims) and e1900 (256 sims), and differences only within a rung.

| Stretch | Pairs | Total, 100 / 256 | Per generation, 100 sims | Per generation, 256 sims |
|---|---|---|---|---|
| VA21 → VA26 (5 generations) | 800 | +31.0 / +28.2 | +6.2 [+1.7, +10.7] | +5.6 [+0.9, +10.4] |
| VA26 → VA30 (4) | 800 | +35.1 / +31.1 | +8.8 [+2.9, +14.7] | +7.8 [+1.6, +13.9] |
| VA26 → VA30 (4), ladder 2's half | [0, 400) | +52.8 / +38.8 | +13.2 [+4.7, +21.7] | +9.7 [+1.2, +18.3] |
| VA30 → VA40 (10) | 800 | +47.4 / +64.0 | +4.7 [+2.4, +7.1] | +6.4 [+4.0, +8.8] |

**Is the rate slowing? Not resolved.**

- VA30's pairs [400, 800), now sealed by this run, bring the 26 → 30 stretch down from ladder 2's 400-pair +13.2 /
  +9.7 per generation to +8.8 / +7.8. The apparent speed-up there was mostly sampling.
- Differences of per-generation rates (bootstrap over the 800 shared pairs, all stretches resampled jointly):

  | Rate difference per generation | 100 sims | 256 sims |
  |---|---|---|
  | (30 → 40) − (26 → 30) | −4.0 [−11.3, +3.3] | −1.4 [−9.3, +6.4] |
  | (30 → 40) − (21 → 26) | −1.4 [−6.5, +3.8] | +0.8 [−4.5, +6.2] |
  | (30 → 40) − (21 → 30) | −2.6 [−7.0, +1.9] | −0.2 [−4.5, +4.4] |

- The 100-sim point estimates are lower for 30 → 40 than for either earlier stretch. At 256 sims they are about level.
- No difference is resolved. These data do not exclude a slowdown as large as the lower bounds above (6.5 to 11.3 Elo
  per generation at 100 sims, 4.5 to 9.3 at 256), and they do not exclude no slowdown.

### Mechanism: VA40 against VA30 (reported only)

Bank `analysis_vaext2_verdict_20261210/mech/`. The method is the VA extension's (`analysis_vaext_mech/`):

- a CPU forward pass of each banked net on banked rows;
- game-clustered means and paired contrasts, with z = mean / clustered SE.

`mech_vaext.py` is a byte-identical copy. It was run through a small wrapper, because the CPU-only python cannot load
the pin's cp310 C extensions. The wrapper replaces `rep_fix.apply`, whose only role on this path is to check that
every board encoder agrees on the repetition-plane regime. This analysis encodes no boards: the planes are read from
the shards. The check that nothing else changed: VA40's raw net on the generation-40 held-out rows reproduces its
train manifest's held-out reading exactly (policy CE 1.5935, value NLL 0.7155).

There are two row sets, never mixed:

- **gen-40 held-out:** generation 40's collect, held-out game split, 4,529 rows from 201 games. Neither net trained on
  them.
- **fixed (older):** arm K's generation-15 held-out rows, 4,309 rows from 193 games.

Paired contrasts, mean (z):

| contrast | rows | value NLL | policy CE | Q | confident-wrong |
|---|---|---|---|---|---|
| VA40 average − VA30 average | gen-40 held-out | **−0.024 (−3.8)** | **−0.148 (−12.8)** | −0.007 (−2.7) | −0.02 pp (−0.1) |
| | fixed | +0.005 (+0.8) | +0.030 (+2.6) | −0.002 (−0.7) | +0.05 pp (+0.2) |
| VA40 raw − VA30 raw | gen-40 held-out | −0.011 (−1.3) | −0.153 (−11.1) | +0.037 (+8.2) | +0.57 pp (+1.9) |
| | fixed | −0.000 (−0.0) | −0.016 (−1.2) | +0.045 (+8.7) | +0.81 pp (+2.3) |
| VA40 average − VA40 raw | gen-40 held-out | −0.017 (−3.0) | −0.045 (−7.9) | −0.014 (−6.1) | −0.97 pp (−4.1) |
| | fixed | −0.004 (−0.8) | +0.023 (+3.1) | −0.020 (−6.5) | −1.04 pp (−3.5) |
| VA30 average − VA30 raw | gen-40 held-out | −0.004 (−0.9) | −0.050 (−8.9) | +0.030 (+11.7) | −0.38 pp (−2.0) |
| | fixed | −0.010 (−2.6) | −0.022 (−3.2) | +0.027 (+9.9) | −0.28 pp (−1.3) |

Q bias (mean Q − outcome) on the gen-40 held-out rows:

| Net | Q bias |
|---|---|
| VA30 raw | −0.018 |
| VA30 average | +0.012 |
| VA40 raw | +0.019 |
| VA40 average | +0.005 |

**Policy-target entropy** (`target_entropy.py`): every row of each generation's collect, about 85,000 rows from
3,840 games per generation, game-clustered.

| Generation | 26 | 30 | 31 | 35 | 36 | 40 |
|---|---|---|---|---|---|---|
| Target entropy (nats) | 0.203 | 0.200 | 0.199 | 0.193 | 0.199 | 0.202 |
| Top-1 target mass | 0.922 | 0.922 | 0.922 | 0.924 | 0.923 | 0.921 |

The SE is about 0.0016 for entropy and 0.0006 for top-1 mass. Legal moves per row are 27.4 to 28.0.

- **The net tracks its own moving data: better fit on the loop's latest games, none on an older fixed set.**
  - On the generation-40 rows, VA40's average fits the search targets much better than VA30's: −0.148 nats, z
    −12.8.
  - Its value NLL is lower by 0.024 (z −3.8). In the VA21 → VA26 extension the averages' value NLL did not move
    (−0.002, z −0.3), so this is new in this stretch.
  - On the older fixed set, the policy is slightly worse (+0.030, z 2.6) and value is unchanged. The VA21 → VA26
    extension showed the same pattern (+0.025, z 2.3).
  - **The generation-40 advantage is expected by construction.** Those rows are held out by game, so neither net
    trained on them. But VA40 trained on the other 95 % of generation 40's games and on generation 39's, and the
    policy targets on those rows are the search outputs of VA39's average. VA30 predates all of that: a net ten
    generations older is being asked to predict a later net's search on a later net's positions.
  - **Read together with the fixed older set, the pair says the net tracks its own moving data, not that it fits a
    fixed task better.** On positions from neither net's recent window, VA40's average is slightly worse on policy
    (+0.030) and level on value.
  - **Neither reading is evidence for or against strength.** These are fit statistics on banked rows, and the
    strength claim rests on the Stockfish contrast alone.
- **Raw nets.** The main change apart from policy fit is again a Q-level shift: +0.037 and +0.045 (z 8.2, 8.7), from
  a pessimistic VA30 raw net to an optimistic VA40 raw net. The averages sit near the outcome on both sets, and their
  Q moved by less than 0.01.
- **Average against raw at generation 40.** On the current games the average is better on every reading: policy
  −0.045, value −0.017 (z −3.0), confident-wrong −0.97 pp (z −4.1). On the older fixed set its policy is slightly
  worse (+0.023, z 3.1). This fits the loop matches, where the average beats the raw net in every generation.
- **The training target did not get sharper or flatter.** Target entropy is 0.200 at generation 30 and 0.202 at 40
  (difference +0.002, SE 0.002). Top-1 mass is 0.922 and 0.921. Over the stretch the gain came with an unchanged
  target sharpness.

### GPU time

**4.72 h wall** (23:41:05 → 04:24:17) against the registered ≈ 4.6 h (≤ 5.8 with secondary rungs, which were not
needed).

| Part | Actual |
|---|---|
| Generations | 174 min: 15.4–16.1 min each, and 24.8 / 24.5 at 31 / 36 |
| 100-sim cells | 16, mean 1.33 min |
| 256-sim cells | 16, mean 2.21 min |
| Calibration cells | 6, mean 0.59 min |
| Gates between consecutive cells | about 42 s each |
| Rule, direct blocks and report | 22 min |

### Consequence (as registered)

STILL IMPROVING: the recipe continues, and the next bounded extension is proposed. It is registered as
[VA extension 3](2026-12-10-rl-scratch-gumbel-va-extension-3.md)
([#1894](https://github.com/jjoshua2/DeepFin/pull/1894)): VA40 → VA50, decided the same way on rungs one calibrated
step up (e1750 / e2050), with e1600 / e1900 kept as a reported-only bridge.

### Limits

- One trajectory and one loop seed. The limiter rungs are nominal labels, and only differences against the same rung
  are read.
- Self-play and the outside rungs disagree in size: the both-depth ratio is 0.63. So the size of a self-play gain is
  not evidence about the size of the outside gain.
- Mechanism readings are fit statistics on banked rows, not strength.
