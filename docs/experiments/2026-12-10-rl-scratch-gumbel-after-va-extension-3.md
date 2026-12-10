# 2026-12-10: RL — after VA extension 3: extension 4 if still improving, otherwise a fork from VA50 with deeper full searches (arm VD) against arm VA (registered; not launched)

Bank: `rl-scratch-gumbel-20261206`. Nothing is launched by this record. The coordinator starts the driver after this PR
is merged; the driver refuses while [VA extension 3](2026-12-10-rl-scratch-gumbel-va-extension-3.md) is still running.

**Why this run exists.** Extension 3 (VA40 → VA50) ends about 10:45–11:00 today. Its interim read VA45 − VA40 +7.5
[−25.3, +40.3] at 100 sims (e1750) and +4.4 [−29.2, +38.0] at 256 (e2050), well below extension 2's pace. This record
fixes now, before extension 3's word exists, what runs next for each word, so the GPU does not idle and nothing is
chosen after the fact.

## The branch is chosen by extension 3's word, mechanically

The driver reads extension 3's word from `run_VAext3/rule.json` itself. First it **re-derives** that word from extension
3's own sealed cells (`va_next_rule.py ext3-verify`): VA50 − VA40 on the rung `rule.json` names per depth, with the same
band test, delta method and thresholds. It refuses (exit 9) if the rung, the difference or the word disagree.

| Extension 3's word | What runs | Name |
|---|---|---|
| STILL IMPROVING | arm VA continues unchanged, generations 51–60 | **extension 4** |
| PLATEAU or NOT RESOLVED | two arms from VA50, ten generations each: VA (control) and VD (deeper full searches) | **the fork** |
| KILLED, UNREAD, or no `rule.json` | nothing; REFUSED (exit 9), the coordinator decides | — |

While extension 3 runs (no finished line, or a live `arms_VAext3.pid`) the readiness check fails and the driver exits 3.

## Shared settings

- **The yardstick is extension 3's, unchanged:**
  - ladder 2's frozen settings (match pin `e1ee5c606`, Stockfish `2764e7ef…`, `go nodes 4096`, the strength limiter);
  - `ladder2_800.jsonl` (`c557de6f…`), seed `2026120814`;
  - 800 opening pairs per net per depth, in 100-pair chunks, both colours;
  - the difference of two nets' Elo against the same rung, paired by opening pair (delta method);
  - each cell checked by the unchanged `anchor_rule.check` before it gets DONE.
- **Rungs.** The deciding rung at each depth is the rung extension 3 **read** that depth on (`rule.json` "rungs").
  Normally that is e1750 at 100 sims and e2050 at 256.
- **Fallback.** Per depth, extension 3's frozen `secondary.json` rung (calibrated on VA40 before any VA50 cell: e1900
  at 100 sims, VA40 0.288; e2200 at 256, VA40 0.388). It is used only if extension 3 read that depth on its primary
  rung, and it is played only if a contrast net leaves [0.25, 0.75] on the deciding rung. If extension 3 already read a
  depth on its fallback, that depth has no further fallback, and an exit there reads UNREAD.
- **Band headroom.** VA40 scored 0.437 (e1750, 100 sims) and 0.552 (e2050, 256) over all 800 pairs. VA45 − VA40 is
  about +5. A net leaves [0.25, 0.75] on the high side only above about +235 Elo over VA40 at 100 sims and about +155
  at 256, or on the low side below about −147 / −227. Both arms' plausible range, ±60 over VA50, stays inside the
  band. The fallback is registered regardless, as extension 3 did.
- **VA50's seal.** VA50's sha cannot be pinned today. The driver takes VA50 as `gen_0050`'s sealed `model_avg` (the
  manifest sha, and the file hashing to it). It then re-validates VA50's extension 3 cells with `anchor_rule.check`
  against that sha, so the net used here is the net extension 3's cells were played with. VA40 stays pinned
  (`c9aba81e…`).
- **Reuse, never replay.** VA50's 16 extension 3 cells on the read rungs are re-validated and reused as the base. In
  the fork, VA40's 16 extension 3 cells on extension 3's primary rungs are also reused, for the 20-generation reading.
- **The training recipe is VA's in every arm:**
  - value-head LR ×0.25 and `w_wdl` 0.25, verified on every update;
  - tail weight average over every update; the average plays and the raw net trains on;
  - 3,840 games a generation;
  - pin `5bc99931f`.

## Branch 1 — extension 4 (extension 3 read STILL IMPROVING)

Arm VA continues unchanged from generation 50 to 60, decided exactly as extension 3 was.

- **Generations 51–60.** `launch_scratch_VA.sh`, `ARM=VA`; only `MAX_GEN` rises. After each generation, extension 3's
  validity check (`valid_to`, the same code, from generation 51).
- **Interim.** After generation 55, VA55 plays pairs [0, 400) on the deciding rungs. VA55 − VA50 is reported. The run
  stops **KILLED, not PLATEAU** if the 95 % upper bound is below −20 at both depths.
- **Deciding.** VA60 plays all 800 pairs on both deciding rungs. **VA60 − VA50**, with extension 3's words and
  thresholds unchanged:
  - **UNREAD** if a depth has no in-band rung;
  - **STILL IMPROVING** if the 95 % lower bound is above 0 at both depths;
  - **PLATEAU** if the 95 % upper bound is below +30 at both depths;
  - **NOT RESOLVED** otherwise.
- **Reported only:**
  - the direct VA60 − VA50 match (2 × 400 games per depth at 100 and 256 sims, seeds 2026120602 / 2026120603, checked
    and pooled as before);
  - outside − direct gap;
  - the loop matches 51–60;
  - measured generation times.
- **Consequences as extension 3's:**
  - STILL IMPROVING: the next bounded extension is proposed.
  - PLATEAU: register the fork from VA60.
  - NOT RESOLVED: more pairs for the same nets.

## Branch 2 — the fork (extension 3 read PLATEAU or NOT RESOLVED)

### Arms

- **VA (control):** unchanged. `run_VA` continues, generations 51–60, through `launch_scratch_VA.sh`.
- **VD (deeper):** VA's settings exactly, except the collect's full-search simulations, which go from **100 to 256**.
  - Every other collect setting stays VA's: the playout cap's fast moves (16 sims), the full-search share (0.25),
    `c_scale` 1.0, `c_visit` 50 and top-k 16. So do every arena and every training setting.
  - **Collect processes 6 → 4 is a forced, throughput-only change.** At 256 sims the pin's collect refuses 6
    processes × 128 games on its own GPU-memory check (38.2 GiB needed against 26.4 usable; 4 × 128 needs 25.5 GiB).
    Games per generation stay at 3,840.
  - It runs from its own run directory, `run_VD`, built from `run_VA`'s sealed generations 0–50 by
    `prepare_run_VD.sh` (arm D's `prepare_run_D.sh` with the fork generation 21 → 50). The prepare script verifies
    every copied output against its sealed sha before one atomic rename. It copies about 28 GB, CPU and disk only.
  - Launcher: `launch_scratch_VD.sh`, arm D's launcher with the arm renamed VD and the fork generation 50.
- **The sims knob takes effect on the collect path, and every VD generation proves it with an observation.** The pin
  is unchanged, since `5bc99931f` already drives 256 sims for arm D. After each VD generation, arm D's check runs
  unchanged and fails the run INVALID (exit 12) unless:
  - the collect manifest records sims 256, fast_sims 16, full_prob 0.25 and collect_procs 4;
  - the `SearchConfig` the collect built has `simulations` 256;
  - every stored row's `search_budget` is 256;
  - **the realised root visits that the C search wrote into the shards** (summed root-child visits per stored row)
    have median 256 and max 256, at least 95 % of rows have exactly 256, and at least 90 % of rows carry visits.
- **One variable, checked against VA.** After each VA block a cross-check confirms, for every VD generation:
  - VD's train settings are identical to VA's same generation;
  - its collect settings differ from VA's in `sims` and `collect_procs` only;
  - its opening list (`starts.txt`) is VA's.

### Ordering and stages

The arms are interleaved in blocks of five: **VD 51–55, VA 51–55, VD 56–60, VA 56–60**. Each generation is already one
launcher call, so interleaving costs nothing, and it spreads any drift in the shared box over both arms. The cross-check
runs after each VA block, when VA's same generations exist.

| # | stage | cells / generations |
|---|---|---|
| 0 | extension 3's word re-derived from its cells; branch chosen | — |
| 1 | VA50's and VA40's extension 3 cells re-validated (not replayed) | 32 checks |
| 2 | `run_VD` built from `run_VA` 0–50 | — |
| 3 | VD 51–55, then VA 51–55; cross-check | 10 |
| 4 | interim: VD55 and VA55, pairs [0, 400) on the deciding rungs; kill check | 16 cells |
| 5 | VD 56–60, then VA 56–60; cross-check | 10 |
| 6 | VD60 and VA60, all 800 pairs on the deciding rungs | 32 cells |
| 7 | fallback rung where a contrast net leaves the band (contingent) | 32 cells per depth |
| 8 | the rule | — |
| 9 | direct VD60 − VA60 | 4 blocks |
| 10 | reported-only readings | — |

### Interim and kill (VD only)

- After the first block of each arm, **VD55 − VA55** is read on pairs [0, 400) of the deciding rungs.
- **VD only** is killed if the 95 % upper bound is below −20 at both depths.
- After a kill, VA finishes 56–60 alone, VA60 plays its 800 pairs (for its own 60 − 50 reading, reported), and the
  word is **KILLED**.
- There is no early success.

### Rule (pre-committed, mechanical)

The deciding yardstick, as the exact command (the driver runs it; it writes `run_VAnext/rule.json`):

```bash
python3 -I <bank>/va_next_rule.py rule <bank>/run_VAnext <bank>
```

On **VD60 − VA60**, on the read rung at each depth, the first clause that holds gives the word:

- **UNREAD**: a depth has no in-band rung;
- **DEEPER HELPS**: the 95 % lower bound is above 0 at **both** depths;
- **NO HELP**: the 95 % upper bound is below +30 at **both** depths;
- **NOT RESOLVED**: otherwise.

| VD60 − VA60 at 100 [LB95, UB95] | at 256 [LB95, UB95] | word |
|---|---|---|
| [+5, +50] | [+3, +52] | DEEPER HELPS |
| [-10, +35] | [+5, +52] | NOT RESOLVED |
| [-15, +28] | [-20, +27] | NO HELP |
| [-15, +28] | [-10, +33] | NOT RESOLVED |
| [-40, +5] | [-45, +2] | NO HELP |
| [+10, +60] | [-8, +40] | NOT RESOLVED |

**Power** (`va_next_rule.py power fork`), at extension 2's realised paired SEs (12.2 / 12.4), the same true difference
at both depths, normal approximation:

| true difference at both depths | P(DEEPER HELPS) | P(NO HELP) | P(NOT RESOLVED) |
|---|---|---|---|
| −20 | 0.00 | 0.96 | 0.04 |
| +0 | 0.00 | 0.47 | 0.53 |
| +10 | 0.02 | 0.14 | 0.85 |
| +20 | 0.14 | 0.02 | 0.85 |
| +30 | 0.47 | 0.00 | 0.53 |
| +40 | 0.81 | 0.00 | 0.19 |
| +60 | 1.00 | 0.00 | 0.00 |

Extension 4's power is the same table, with STILL IMPROVING / PLATEAU in place of DEEPER HELPS / NO HELP.

**DEEPER HELPS is a per-generation claim, not a per-GPU-hour claim.** The arms play equal games, not equal compute.
The verdict must state the word and the measured cost ratio in the same sentence: VD's generation is about 21 min
against VA's about 15.5 (about 1.35×; the measured values replace these).

### Prior evidence, stated plainly

[Arm D](2026-12-08-rl-scratch-gumbel-arm-d-deep-collect.md) is the same intervention earlier in the trajectory: forked
at VA21, five generations, 256-sim full searches.

- In self-play, D26 − VA26 read STRONGER: +30.0 [+5.6, +54.8] at 100 sims and +44.5 [+22.1, +67.4] at 256, with the
  256-sim blocks disagreeing.
- **The closest precedent to this fork's reading** (equal generations, through Stockfish): D26 − VA26 on 200 pairs
  read +6.2 [−42.5, +55.0] at 100 sims and +44.6 [−17.4, +106.7] at 256. It is unresolved
  ([ladder 2](2026-12-08-rl-scratch-gumbel-ladder2-outside-transfer.md)).
- **The registered equal-compute control** was the direct match D26 − VA30
  ([run 1](2026-12-08-rl-scratch-gumbel-equal-compute-and-arm-q.md)). Pooled over 800 games it read +16.5 [−5.9, +39.1]
  at 100 sims and +18.3 [−4.2, +40.8] at 256: NOT RESOLVED.
- **Ladder 2's reported-only second tier** read the same D26 − VA30 through Stockfish on the first 400 pairs:
  −6.8 [−40.3, +26.7] at 100 sims and −12.8 [−45.8, +20.2] at 256. That is not resolved, and of the opposite sign to the
  direct reading.
- This fork is at equal **generations**, ten of them, read through Stockfish. It is not a replication of the
  equal-compute reading, and it adds no cells for one. Elo per GPU-hour comes from the registered cells.

### Reported only (decides nothing)

- **Each arm's 60 − 50** (VA60 − VA50 and VD60 − VA50; VD50 is VA50) on the deciding rungs, with the extension rule's
  words, against VA50's extension 3 cells.
- **VA60 − VA40**, the 20-generation reading, against VA40's banked cells on extension 3's primary rungs. It is
  reported only if VA60 has all 800 in-band pairs there.
- **The direct VD60 − VA60 match.** 2 × 400 games per depth at 100 and 256 sims, seeds 2026120602 / 2026120603,
  through `launch_scratch_VA.sh xmatch`, unchanged (as arm D's D26 − VA26 was). Each block is checked; the blocks are
  pooled; the outside − direct gap is reported.
- **Held-out policy CE** of each arm's averaged net on the **other** arm's generation-60 held-out games, run afterwards
  on CPU by the extension mechanism method. Expected by construction: each net fits its own arm's data better (the
  extension 2 verdict's caveat). It is not strength evidence.
- **GPU time per arm.** The measured minutes per generation, from each loop's timeline (collect + train + loop
  matches; `va_next_rule.py gpu-hours`), and the total hours per arm.
- **Elo per GPU-hour.** Each arm's outside 60 − 50 divided by its own generation hours, with the interval divided the
  same way.
- The loop matches 51–60 of both arms.

### Pre-stated consequences (each registered separately)

- **DEEPER HELPS:** VD's collection becomes the baseline candidate. The owner is told the word together with the
  measured cost ratio.
- **NO HELP or NOT RESOLVED:** the 100-sim recipe stays. The verdict names the next single-variable candidate; it is
  not pre-chosen here.
- **KILLED:** the 100-sim recipe stays, and VA60's 60 − 50 reading is reported.
- **UNREAD:** a recalibration of the out-of-band depth is registered separately.

## Readiness, driver, recovery

Five new bank files. Each is a parameterised copy of a sealed file, and can be reviewed as a diff against it:

| New file | Copied from | Lines (+ / −) | What changed |
|---|---|---|---|
| `run_VAnext.sh` | `run_VAext3.sh` | +240 / −146 | branch selection by the re-derived word; the extension 4 stage list; the fork stage list; VD's validity (arm D's check from `run_D.sh`, from generation 51) plus the cross-check; the prepare call; the direct block helper. The gate, retry, cell runner, cell check and `xmatch` call are unchanged |
| `check_VAnext_ready.sh` | `check_VAext3_ready.sh` | +42 / −39 | also pins `launch_scratch_VD.sh` and `prepare_run_VD.sh`; requires extension 3 finished with no live PID, and its `rule.json` / `secondary.json` readable; PID exceptions for `run_VD` / `run_x_VD_VA` / `arms_VAnext.pid`; `X4_` overrides |
| `va_next_rule.py` | `va_ext3_rule.py` | +309 / −268 | branches; rungs from extension 3's outputs; `ext3-verify`; the fork's words; per-arm GPU hours and Elo per GPU-hour. `anchor_rule.check`, the band test, the delta method, `dcheck` and the outside / direct estimator are extension 3's code |
| `launch_scratch_VD.sh` | `launch_scratch_D.sh` | +18 / −11 | the arm is VD (`run_VD`) and the fork generation 50; settings are arm D's exactly |
| `prepare_run_VD.sh` | `prepare_run_D.sh` | +27 / −27 | fork generation 50, destination `run_VD`, copied-arena globs and fifth-generation list to generation 50 |

**Readiness** (`check_VAnext_ready.sh`, before every stage) requires:

- the launchers and the prepare script byte-identical to the registered files;
- the three worktrees clean at their pins;
- the rule file and the unchanged helpers;
- VA40 sealed;
- extension 3 finished, with no live PID, and its outputs readable;
- this PR merged;
- no `STOP_ALL`;
- no other bank driver or bank-script process;
- no dry-run override on the registered bank.

Exit codes are extension 3's:

| Code | Meaning |
|---|---|
| 0 | done, KILLED or STOP_ALL |
| 1 | a stage failed |
| 3 | not ready, including extension 3 still running |
| 8 | GPU not idle |
| 9 | refused: no registered branch, extension 3's outputs disagree with its cells, or a dry-run override on the registered bank |
| 12 | INVALID |

Units of resume:

- a cell: DONE only after `anchor_rule.check` passes; a partial cell is moved aside and replayed whole;
- a generation: the loop's own;
- a direct block: the launcher's;
- `run_VD`: built in `run_VD.partial` and renamed only after every check passes.

Nothing is deleted.

**Launch, after this PR merges.** From a script file **outside the bank, started by its absolute path**, as extension
3 required. A relative path would resolve inside the bank after `cd` and count as a bank-script process. The script
waits for extension 3's finished line and for its PID to go, at most 6 h, then runs the bounded rerun wrapper:

```bash
#!/bin/bash
# <a file outside the bank>, started BY ABSOLUTE PATH as: setsid nohup bash /abs/path/to/<that file> >> <bank>/launch_VAnext_driver.out 2>&1 < /dev/null &
cd <the scratch Gumbel bank rl-scratch-gumbel-20261206> || exit 9
w=0
until grep -q "VA ext3: finished" arms.log && ! { p=$(cat arms_VAext3.pid 2>/dev/null) && [ -n "$p" ] && [ -d "/proc/$p" ]; }; do
  [ $w -ge 360 ] && { echo "$(date -Is) VAnext launch: extension 3 did not finish within 6 h; not started"; exit 3; }
  sleep 60; w=$((w + 1))
done
for i in 1 2 3 4 5 6 7 8; do ./run_VAnext.sh; rc=$?; echo "$(date -Is) run_VAnext attempt $i rc=$rc"; case $rc in 1|3|8) sleep 600;; *) break;; esac; done
```

If extension 3 ends KILLED (no `rule.json`), the waiter never sees a finished line and expires; the driver would refuse
anyway (exit 9).

## Cost (from extension 3's realised timings)

Extension 3's realised timings so far:

| Item | Realised |
|---|---|
| Generation | 15.3–15.8 min; 25.1 / 25.2 at the fifth generations 41 / 46 |
| 100-sim cell | mean 1.43 min (12 cells) |
| 256-sim cell | mean 2.43 min (12 cells) |
| Gate between cells | about 42 s |
| Direct blocks and report | 22 min, from extension 2 |
| VD generation (arm D's measured collect + train 13.1 min against VA's 7.7–8.0) | about 20.8 min; about 30.4 at fifth generations |

| Branch | Generations | Cells | Gates | Other | Total | With fallback at both depths |
|---|---|---|---|---|---|---|
| Extension 4 | 174 min | 24 cells: 46 min | 17 min | direct + report 22 min | **≈ 4.3 h** | ≈ 5.7 h |
| Fork | VA 174 + VD 227 min | 48 cells: 93 min | 34 min | prepare ≈ 10 min, direct + report 22 min | **≈ 9.3 h** | ≈ 10.7 h |

## Dry runs (CPU only; stub banks copied from extension 3's stub banks; the real driver and rule file)

**What was real and what was stubbed.**

- **Real:** the driver, the rule file, `anchor_rule.check` and the VD validity check.
- **Stubbed:**
  - both launchers: fake loop generations with real-format manifests, collect stats, `starts.txt`, and zarr shards
    carrying root-child visits;
  - the prepare script: a plain copy;
  - the match: seeded games from fixed win probabilities;
  - readiness.
- Extension 3's stub banks carried a real extension 3 `rule.json` for each word.

| Scenario | Result |
|---|---|
| Extension 3 PLATEAU, VD better | fork chosen; extension 3's word re-derived and agreed; 32 banked cells valid; `run_VD` built; VD 51–55 and VA 51–55 valid; cross-check ok; interim CONTINUE; 56–60 valid; **DEEPER HELPS**; direct, gap, each arm's 60 − 50, VA60 − VA40, GPU hours (2.88 / 3.80 h) and Elo per GPU-hour reported |
| Extension 3 NOT RESOLVED | fork chosen |
| Extension 3 STILL IMPROVING | extension 4 chosen; no VD generation and no prepare; interim, VA60 cells, rule, direct VA60 − VA50 |
| VD55 far below VA55 | **KILLED (VD only)**; VA ran 56–60 alone (VD 5 generations, VA 10); VA60's 60 − 50 reported |
| VD60 at 0.851 on e2050 | the 256-sim depth read on the frozen fallback e2200 (both in band) |
| Rerun after completion | no prepare, no cell replayed, direct blocks skipped |
| Extension 3's `rule.json` word edited | re-derived word disagrees → **REFUSED, exit 9** |
| No extension 3 `rule.json` (extension 3 KILLED) | **REFUSED, exit 9** |
| Any dry-run override with the registered bank | **REFUSED, exit 9** |

**Mutants, all caught:**

- **The sims flag accepted but ignored by the search** (realised root visits 100 while the manifests say 256): VD
  generation 51 is INVALID, exit 12, before any VA generation.
- **VD on a different opening list:** the cross-check after VA 51–55 is INVALID, exit 12.
- **A word that accepts LB > 0 at either depth:** on (+10, +60) at 100 and (−8, +40) at 256, the real rule reads NOT
  RESOLVED; the mutant reads DEEPER HELPS (and STILL IMPROVING for extension 4).

**Not dry-run:**

- The real `prepare_run_VD.sh`. Its checks need real sealed manifests. It is arm D's script with the fork generation
  changed, it verifies every copied output before its atomic rename, and a failure leaves `run_VD.partial` and stops
  the driver (exit 1) before any VD generation.
- The real `launch_scratch_VD.sh`. It is arm D's launcher, which ran five generations; the diff is the arm name and the
  fork generation.

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; none launched)

| File | sha256 |
|---|---|
| `run_VAnext.sh` | `9df71b8365e87f6c57c20120205775845c84d238334c1b03e478402227112b85` |
| `check_VAnext_ready.sh` (`REC_PR=1898`) | `2b49cf2c626ff5c5b4405de46048e6d19d76ccb3c98d5c97a9e51d7f5e7e00b0` |
| `va_next_rule.py` | `d9f4ac07e30acfa54e26a107c3b7851a4de276580797965ed8d364f7dd7bcbb4` |
| `launch_scratch_VD.sh` | `148a4ae94b76622fc5bce87a8926d732261752db33da7f08f1b6418e4c6e8ab0` |
| `prepare_run_VD.sh` | `8467d1ce7f7b231175d637918caa0909f0a3ac9a00f07eb3a5ef6f1e79eba450` |

The readiness check also verifies these unchanged files:

- `launch_scratch_VA.sh` `3c798d1b…`
- `ladder2_rule.py` `50f62394…`
- `anchor_rule.py` `e0eb86a7…`
- `blocks_rule.py` `52f2ba61…`

## Confounds and limits

- **Forced second change in VD.** Collect processes go from 6 to 4, forced by the pin's GPU-memory check. It is a
  throughput-only change: games per generation, every search setting and every training setting are identical, and
  the opening lists are verified identical. The realised-root-visits check is the proof that the sims knob took
  effect.
- **Equal generations, not equal compute.** DEEPER HELPS is a per-generation claim; the cost ratio is reported in the
  same sentence of the verdict.
- **One trajectory and one seed per arm.** The limiter rungs are nominal labels, and only differences against the same
  rung are read.
- **Self-play has overstated the outside gain** (extension 2's both-depth ratio was 0.63), so loop matches stay
  reported only.
