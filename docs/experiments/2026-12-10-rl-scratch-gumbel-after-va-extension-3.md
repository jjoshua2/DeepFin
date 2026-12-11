# 2026-12-10: RL — after VA extension 3: extension 4 if still improving, otherwise a fork from VA50 with deeper full searches (arm VD) against arm VA (registered; ran 2026-12-10 10:32–19:47, the fork; **READ 2026-12-10: NOT RESOLVED** — VD60 − VA60 +16.4 [−8.0, +40.8] at 100 sims vs e1750, +47.6 [+23.3, +71.8] at 256 vs e2050)

Bank: `rl-scratch-gumbel-20261206`. Nothing is launched by this record. The coordinator starts the driver after this PR
is merged; the driver refuses while [VA extension 3](2026-12-10-rl-scratch-gumbel-va-extension-3.md) is still running.

**Ran** 2026-12-10 10:32:34 → 19:47:19 (one attempt; extension 3 read NOT RESOLVED, so the fork ran). [Verdict below](#verdict-2026-12-10-not-resolved-by-the-registered-rule-the-fork).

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

## Verdict (2026-12-10): **NOT RESOLVED** by the registered rule (the fork)

The driver ran 2026-12-10 10:32:34 → 19:47:19 in one attempt (wrapper `run_VAnext attempt 1 rc=0`). It re-derived
extension 3's word (NOT RESOLVED, agreeing with its `rule.json`), chose **the fork**, and wrote `run_VAnext/rule.json`
with the word `NOT RESOLVED`, read on the deciding rungs e1750 (100 sims) and e2050 (256 sims). Every contrast net was
in band on all 800 pairs, so no fallback rung was played. The interim kill check said CONTINUE.

**The word, with the measured cost ratio in the same sentence (as registered):** VD60 − VA60 reads NOT RESOLVED, at a
measured cost of **1.33× VA's GPU time per generation** (22.3 against 16.8 min, collect + train + loop matches;
1.69× for collect + train alone, 13.5 against 8.0 min).

**What the word says, and what it does not say:**

- **No strength claim is made for deeper collect.** The rule needs the 95 % lower bound above 0 at both depths.
- **At 256 sims the reading is outside its error bars:** +47.6 [+23.3, +71.8].
- **At 100 sims it is not:** +16.4 [−8.0, +40.8].
- **It is not NO HELP.** The 256-sim upper bound (+71.8) is far above +30.

### How the numbers here were checked

I recomputed every reading below from the sealed per-game rows with my own standard-library script
(`recompute_fork.py`). It imports no bank code. It read:

- the cells' `games_*.jsonl`: this run's 48 cells, and extension 3's sealed cells for VA50 and VA40;
- the four direct blocks' `games.jsonl`;
- the loop arenas' `games.jsonl`;
- the loops' `timeline.txt`, collect `stats.json`, and the driver's lines in `arms.log` for the timings.

It also checks that every cell's `checkpoint_sha256` equals its net's sealed train-manifest `model_avg` sha, and that
the direct blocks name VD60 and VA60 by sha. No game was unresolved.

The method is extension 3's:

- **Pair score:** the mean of the two colours.
- **Elo:** 400·log10(m/(1−m)).
- **Paired differences:** by opening pair, with the delta method.
- **Bootstraps:** percentile, resampling opening pairs.

All levels, differences, standard errors, the word, the direct pentanomials and the gap intervals (the driver's seed,
2026121001) agree with the driver's lines to 0.1 Elo. So do the GPU hours (2.79 / 3.72 h) and the four Elo-per-GPU-hour
lines. I found no disagreement with the log. The files are banked in `analysis_vafork_verdict_20261210/` in the
scratch-loop bank (see [Reproduction](#reproduction)). Nothing in this verdict was executed from the bank: scripts ran
from a scratch directory, CPU only, niced to 2 cores, while arm VF ran on the GPU.

### The deciding reading

All 800 pairs per net per depth.

| Depth, rung | VA60 score (Elo vs rung) | VD60 score (Elo vs rung) | VD60 − VA60, paired |
|---|---|---|---|
| 100 sims, e1750 | 0.562 (+43.0 [+25.8, +60.5]) | 0.585 (+59.4 [+42.3, +76.8]) | **+16.4 [−8.0, +40.8]** (SE 12.5) |
| 256 sims, e2050 | 0.631 (+92.9 [+76.4, +109.9]) | 0.692 (+140.5 [+123.6, +158.1]) | **+47.6 [+23.3, +71.8]** (SE 12.4) |

**Interim** (generation 55, pairs [0, 400), reported only): VD55 − VA55 read −11.0 [−44.1, +22.1] at 100 sims and +25.2
[−8.8, +59.3] at 256. The kill check said CONTINUE.

### Reported only (decides nothing)

**The direct match VD60 − VA60**, two 400-game blocks per depth (seeds 2026120602 / 2026120603), pooled:

| Depth | VD60 − VA60 | Pentanomial (WW/WD/DD+WL/LD/LL) | Blocks |
|---|---|---|---|
| 100 sims | +18.7 [−5.0, +42.5] | 105/18/168/33/76 | +10.4, +27.0 |
| 256 sims | +46.7 [+23.5, +70.4] | 113/30/170/25/62 | +49.8, +43.7 |

**Outside against direct** (the driver's estimator, 2,000 resamples, seed 2026121001). The gap is outside − direct:

| | Gap |
|---|---|
| 100 sims | −2.3 [−36.4, +30.9] |
| 256 sims | +0.8 [−33.7, +36.1] |
| Both depths | −0.7 [−23.8, +23.0], not resolved |

The direct match and the Stockfish readings agree at both depths. In extensions 2 and 3, by contrast, the outside gain
was the smaller one in aggregate.

**Each arm's gain from VA50, and the 20-generation reading** (same rungs, all 800 pairs; VA50's and VA40's extension 3
cells reused, not replayed):

| Contrast | 100 sims, e1750 | 256 sims, e2050 | Extension rule's word |
|---|---|---|---|
| VA60 − VA50 | +19.3 [−5.0, +43.6] | +37.3 [+13.3, +61.2] | NOT RESOLVED |
| VD60 − VA50 | +35.7 [+11.9, +59.6] | +84.9 [+61.3, +108.5] | STILL IMPROVING |
| VA60 − VA40 (20 generations) | +86.9 [+62.8, +110.9] | +56.3 [+34.2, +78.4] | — |
| VD60 − VA40 (not in the driver's report) | +103.3 [+79.1, +127.5] | +103.9 [+80.5, +127.3] | — |

These readings answer extension 3's open question in part. Its coordinator decision said the fork's VA60 − VA40 would
address whether the loop is still gaining at 256 sims. It is resolved at both depths (+56.3 at 256). This is a
20-generation reading and does not say whether VA40 → VA50 alone gained at 256.

**Generation 55 to 60 on the interim's 400 pairs** (point readings only, none resolved except as noted):

| Depth, rung | VD55 − VA50 | VA55 − VA50 | VD60 − VD55 | VA60 − VA55 |
|---|---|---|---|---|
| 100 sims, e1750 | +15.8 [−16.5, +48.0] | +26.8 [−6.2, +59.8] | +21.7 [−11.5, +55.0] | −5.8 [−40.3, +28.8] |
| 256 sims, e2050 | **+64.3 [+29.4, +99.3]** | **+39.1 [+4.5, +73.7]** | +19.4 [−13.5, +52.2] | +17.5 [−17.4, +52.4] |

No timing pattern across generations is supported: the 55 → 60 steps are each unresolved.

**The loop's own matches, generations 51–60** (each interval about ±32):

- **`vs_prev_s100` steps.** VA's steps sum to +0.7 and VD's to +125.8. The only resolved steps are VA 53 (−46.3), VD 55
  (+57.0) and VD 57 (+38.4).

  | Arm | 51 | 52 | 53 | 54 | 55 | 56 | 57 | 58 | 59 | 60 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | VA | −9.6 | +17.4 | −46.3 | +13.0 | +27.0 | +12.2 | −9.6 | +19.1 | −13.9 | −8.7 |
  | VD | +11.3 | −0.9 | −4.3 | +16.5 | +57.0 | −21.7 | +38.4 | −12.2 | +13.0 | +28.7 |

  Neither sum matches the outside readings: VA60 − VA50 was +19.3 and VD60 − VA50 +35.7 at 100 sims. Self-play steps
  remain reported only.
- **`avg_vs_raw_s100`** (the average against the raw net, every generation; the average beats the raw net in every
  generation of both arms):

  | Arm | 51 | 52 | 53 | 54 | 55 | 56 | 57 | 58 | 59 | 60 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | VA | +59.6 | +111.4 | +118.1 | +44.5 | +79.5 | +28.7 | +54.3 | +75.9 | +143.1 | +67.7 |
  | VD | +129.0 | +202.6 | +177.2 | +61.4 | +234.1 | +43.7 | +113.3 | +72.2 | +85.0 | +53.4 |

- **`vs_back5_s256`:** VA +32.2 (51), +37.5 (56); VD +41.0 (51), +34.0 (56).

### Cost

**GPU time per arm** (each loop's timeline, "collect+train start" to "done:", generations 51–60; the registered
measure). The table also shows collect + train alone, without the loop's own matches. Those matches cost about 8.8 min
per generation in both arms, including the extra `vs_back5_s256` and `vs_g0001_s100` matches at generations 51 and 56.

| | VA 51–60 | VD 51–60 | VD / VA |
|---|---|---|---|
| Generation (collect + train + loop matches) | 2.79 h (16.8 min each; 51 and 56: 24.6, 23.5) | 3.72 h (22.3 min each; 51 and 56: 32.3, 30.8) | **1.33** |
| Collect + train only | 1.33 h (8.0 min each) | 2.25 h (13.5 min each) | 1.69 |
| Collect alone (`active_seconds`, mean) | 6.0 min | 11.6 min | 1.92 |
| Stored rows per generation (mean) | 86,461 | 83,237 | 0.963 |
| Optimizer updates per generation (mean) | 320.9 | 309.7 | 0.965 |

Rows per generation:

| Arm | 51 | 52 | 53 | 54 | 55 | 56 | 57 | 58 | 59 | 60 |
|---|---|---|---|---|---|---|---|---|---|---|
| VA | 85,793 | 86,437 | 84,860 | 86,036 | 87,036 | 86,237 | 87,148 | 85,105 | 86,281 | 89,673 |
| VD | 84,792 | 84,208 | 82,121 | 82,701 | 83,870 | 83,314 | 82,895 | 82,128 | 82,014 | 84,327 |

VD's generation 53 includes about 1.6 min of GPU-gate retries before its `vs_prev_s100` match (two refusals, rc 8). It
is counted in VD's hours, as the registered measure counts it. VA had none.

**Gain from VA50 per unit cost, and the VD − VA difference.** The interval for the difference is built on the same
800 opening pairs. Each arm's gain is Elo(X60) − Elo(VA50) through the same rung, and the cost is treated as fixed.
The contrast is gain_VD / cost_VD − gain_VA / cost_VA, with a delta-method interval (one influence value per opening
pair, over the three nets). A percentile bootstrap over opening pairs (seed 2026121014, 2,000 resamples) gives the
same resolved / not-resolved call in every row. Its endpoints differ from the delta method's by at most 0.8, except
the per-million-rows 256-sim upper end (+89.5 against +87.4).

| Per | Depth | VA | VD | **VD − VA** | Resolved? |
|---|---|---|---|---|---|
| GPU-hour (registered measure) | 100 | +6.9 [−1.8, +15.6] | +9.6 [+3.2, +16.0] | **+2.7 [−5.2, +10.6]** | no |
| GPU-hour (registered measure) | 256 | +13.3 [+4.8, +21.9] | +22.8 [+16.5, +29.2] | **+9.5 [+1.7, +17.3]** | yes |
| GPU-hour (collect + train only) | 100 | +14.5 [−3.8, +32.8] | +15.9 [+5.3, +26.4] | +1.4 [−14.7, +17.4] | no |
| GPU-hour (collect + train only) | 256 | +28.0 [+10.0, +46.0] | +37.7 [+27.2, +48.2] | +9.7 [−6.2, +25.6] | no |
| Generation | 100 | +1.9 [−0.5, +4.4] | +3.6 [+1.2, +6.0] | +1.6 [−0.8, +4.1] | no |
| Generation | 256 | +3.7 [+1.3, +6.1] | +8.5 [+6.1, +10.9] | +4.8 [+2.3, +7.2] | yes |
| Million stored rows | 100 | +22.3 [−5.8, +50.4] | +42.9 [+14.3, +71.6] | +20.6 [−8.2, +49.4] | no |
| Million stored rows | 256 | +43.1 [+15.4, +70.8] | +102.0 [+73.7, +130.3] | +58.9 [+30.3, +87.4] | yes |

- **Per generation**, the difference is the deciding reading divided by ten.
- **Per stored row**, it is slightly larger, because VD stored 3.7 % fewer rows.
- **Per GPU-hour, at 256 sims, VD gained more on the registered measure.** That reading depends on counting the loop's
  monitoring matches as cost. Those matches cost the same in both arms, so they dilute VD's extra collect time. On
  collect + train alone (ratio 1.69), the 256-sim difference is +9.7 [−6.2, +25.6], not resolved.
- **At 100 sims, no per-cost difference is resolved** on any basis.

**Wall clock of the run** (driver lines in `arms.log`): **9.25 h**, against a registered estimate of about 9.3 h with no
fallback rung needed.

| Stage | Minutes |
|---|---|
| Prepare `run_VD` (copy and verify generations 0–50) | 8.3 |
| VD 51–55 | 117.0 |
| VA 51–55, then the cross-check | 89.0 |
| Interim cells (16), with gates | 39.9 |
| VD 56–60 | 115.5 |
| VA 56–60, then the cross-check | 89.0 |
| Final cells (32), with gates | 75.0 |
| Direct blocks (4) and report | 21.0 |

The mean cell took 1.28 min at 100 sims and 2.18 min at 256 (24 cells each).

### Mechanism readings (reported only; readings with their limits, not conclusions)

The banked per-generation files were read with `mech_tables.py`: each loop's collect `stats.json` and `games.jsonl`,
and each train `manifest.json`. Each arm has ten generations. A Welch interval over the generations is given for each
arm difference. Generations are one serially dependent trajectory per arm, so these intervals are descriptive, not
inferential. **Generation 51 is the clean comparison of the data itself.** Both arms collected it with the same net
(VA50's average, sha `be6a165c8a9c`) and the same opening list (`starts.txt` byte-identical). The only difference in
that data is the search: 256 against 100 full-search simulations, with collect processes 4 against 6.

**(a) What the deeper search changed in the policy targets: sharper, and further from the prior.** This is present at
generation 51 with the same net, so it comes from the search, not from the net. Generation 51 is one generation
with no per-row interval here, but its three target differences are each at least 7 times the larger arm's
generation-to-generation SD.

| Collect statistic (all stored rows) | VA mean 51–60 | VD mean 51–60 | VD − VA (Welch 95 %) | Generation 51, VA / VD |
|---|---|---|---|---|
| Target entropy (nats) | 0.199 | 0.145 | **−0.054 [−0.060, −0.048]** | 0.194 / 0.138 |
| KL(target ‖ prior) | 1.336 | 1.548 | **+0.212 [+0.191, +0.234]** | 1.374 / 1.622 |
| Target top-1 = prior top-1 | 0.501 | 0.453 | **−0.048 [−0.053, −0.043]** | 0.488 / 0.439 |
| Root children visited | 14.42 | 14.40 | −0.02 [−0.06, +0.02] | 14.46 / 14.41 |
| Mean root node Q | −0.062 | −0.093 | −0.032 [−0.034, −0.029] | −0.059 / −0.089 |
| Survivor Q − root node Q | 0.109 | 0.122 | +0.013 [+0.011, +0.015] | 0.108 / 0.118 |

- With 256 visits per root, the stored policy target is about 27 % lower in entropy. It disagrees with the net's prior
  top move about 5 points more often. Its KL from the prior is about 16 % larger.
- The project treats KL(target ‖ prior) as the training signal. On that reading, each VD row carries more policy
  signal than each VA row.
- The breadth of the root search is unchanged (top-k 16; about 14.4 children visited in both arms). The extra visits
  deepen the same children.
- The root's backed-up Q is lower at 256 visits, already at generation 51. **Observation only.** The data here do not
  say why. The value target takes no search value (`realised_search_wdl_frac` 0.0), so this Q does not enter the value
  target.

**(b) What changed in training.** These readings come from the train manifests, generations 51–60.

| Train statistic | VA mean | VD mean | VD − VA (Welch 95 %) |
|---|---|---|---|
| Policy change per generation on the fixed 2,048-row probe set (KL previous → new) | 0.116 | 0.124 | +0.009 [+0.001, +0.016] |
| Probe top-1 agreement with the previous generation | 0.796 | 0.778 | −0.018 [−0.028, −0.009] |
| Net's prior entropy on its own collect positions | 1.444 | 1.553 | +0.109 [+0.084, +0.134] |
| Held-out policy entropy, average net | 1.444 | 1.563 | +0.119 [+0.104, +0.134] |
| Held-out policy CE, average net, against its own arm's targets | 1.523 | 1.667 | +0.144 [+0.119, +0.169] |
| Held-out value NLL, average net | 0.632 | 0.629 | −0.003 [−0.056, +0.050] |
| Average − raw held-out policy CE | −0.046 | −0.051 | −0.005 [−0.013, +0.003] |
| Average − raw held-out value NLL | −0.010 | −0.014 | −0.005 [−0.010, +0.001] |
| l2 raw-to-average | 32.29 | 31.76 | −0.53 [−0.73, −0.33] |
| Optimizer updates | 320.9 | 309.7 | −11.2 [−15.0, −7.4] |

- **VD's net moves its policy a little more per generation** on the same fixed probe set (the two runs' `probe.npz` are
  byte-identical), despite 3.5 % fewer updates.
- **VD's net is less confident, not more,** on its own positions (prior entropy) and on held-out rows, although it
  trains on sharper targets. Its prior entropy was the same as VA's at generation 51 (1.477 / 1.471, the same net), and
  it rose over the generations. *Hypothesis:* targets that disagree with the prior more often are harder to predict,
  and a likelihood fit to harder targets spreads its mass. The positions also differ between arms. These data cannot
  separate the two.
- **Held-out policy CE is not comparable across arms** in this table: each arm is scored against its own search's
  targets. The cross-arm reading in (d) holds the targets fixed.
- **Value head: nothing.** Held-out value NLL, and the average-against-raw difference in value NLL, do not differ
  between arms.
- **Weight averaging: nothing specific.** l2 raw-to-average is 1.6 % smaller in VD. It has 3.5 % fewer updates per
  generation, and the data cannot separate these. The averaged-against-raw loop gaps in (c) are larger on average in
  VD but not resolved.

**(c) Games and rows.**

| Statistic | VA mean | VD mean | VD − VA (Welch 95 %, generations 51–60) | Generation 51, VD − VA (game-level 95 %) |
|---|---|---|---|---|
| Game length (plies) | 106.5 | 103.1 | **−3.3 [−4.5, −2.2]** | −1.0 [−2.4, +0.3] |
| Stored rows per game | 22.5 | 21.7 | −0.84 [−1.13, −0.55] | −0.26 [−0.65, +0.12] |
| Decisive rate | 0.902 | 0.905 | +0.003 [−0.002, +0.009] | −0.002 [−0.016, +0.012] |
| Games ending in mate | 0.555 | 0.571 | +0.017 [+0.005, +0.028] | +0.014 [−0.008, +0.036] |
| Tablebase-adjudicated share | 0.432 | 0.417 | −0.015 [−0.028, −0.002] | — |
| White wins | 0.460 | 0.473 | +0.013 [+0.005, +0.021] | +0.014 [−0.008, +0.037] |
| Full-search share of plies after the book | 0.2472 | 0.2470 | −0.0002 [−0.0009, +0.0006] | 0.2463 / 0.2463 |
| `avg_vs_raw_s100` loop gap (Elo) | +78.3 (sd 35.8) | +117.2 (sd 67.0) | +38.9 [−13.0, +90.8] | +59.6 / +129.0 |

- **The full-search share is identical:** 0.247 of the plies after the book in both arms (registered full-search
  probability 0.25). Every VD row's search budget was 256 with realised root visits median 256 (the driver's validity lines). The knob took effect, and only it
  changed.
- **Over the ten generations VD's games are about 3 plies shorter.** They end in mate a little more often and are
  adjudicated by tablebase a little less often. VD stores 3.7 % fewer rows, and so takes 3.5 % fewer updates.
  **At generation 51, with the same net, none of these is resolved.** They appear as VD's nets diverge, so they are
  readings of how VD's nets play, not of the search alone.
- **The decisive rate shows nothing.**
- **The averaged-against-raw loop gaps** are larger on average in VD and twice as variable (202.6 at 52 and 234.1 at
  55), but the difference is not resolved.

**(d) Held-out policy CE across arms** (the registered reported-only reading; the extension mechanism method, CPU
only). Each arm's generation-60 average is scored on both arms' generation-60 held-out games, and on the fixed older
generation-15 set:

- **Check.** Each net reproduces its own train manifest's held-out readings exactly on its own arm's set: VD60avg 1.6537
  / 0.6536 and VD60 1.7044 / 0.6614 (policy CE / value NLL); VA60avg 1.5408 / 0.5419 and VA60 1.5906 / 0.5468.
  VA50avg on the fixed set reproduces extension 3's value (2.2266).
- **The sets.** VD generation 60: 4,223 rows, 197 games, target entropy 0.145. VA generation 60: 4,626 rows, 195 games,
  target entropy 0.210. Fixed generation 15 (arm K's held-out games; neither arm's targets): 4,309 rows, 193 games,
  target entropy 0.218.
- **Readings.** Game-clustered, z = mean / SE. Within a set the targets are fixed, so a CE difference is also a
  difference in KL(target ‖ net):

  | Set | VD60avg − VA60avg policy CE | VD60avg − VA50avg | VA60avg − VA50avg | VD60avg − VA60avg value NLL |
  |---|---|---|---|---|
  | VD's generation-60 held-out | **−0.204 (z −14.2)** | **−0.241 (z −17.0)** | −0.037 (z −2.8) | −0.007 (z −1.0) |
  | VA's generation-60 held-out | **+0.179 (z +15.4)** | +0.018 (z +1.6) | **−0.160 (z −14.3)** | +0.005 (z +0.7) |
  | Fixed older (generation 15) | −0.004 (z −0.3) | +0.038 (z +2.6) | +0.041 (z +3.2) | −0.011 (z −1.4) |

- **What it shows.**
  - **Each arm's net fits its own arm's targets better,** by about 0.2 nats in each direction. That is **expected by
    construction**, as registered, and it is not strength evidence.
  - Each arm's ten generations moved its policy toward its own search's targets and barely toward the other's:
    - on VD's targets, VA gained only 0.037 over VA50, against VD's 0.241;
    - on VA's targets, VD did not improve on VA50 (+0.018).
  - **Hypothesis, not a finding:** the two kinds of targets pull the policy in different directions, more than a
    sharpening of the same distribution would. **Limit:** each arm's held-out set is its own games, so the two sets
    differ in positions as well as in targets; this reading cannot separate the two.
  - **On the fixed older set the two averages are level** (−0.004). Both are slightly worse than VA50 there (+0.04).
    This is the same "fits its own current distribution" signature extensions 2 and 3 showed.
  - **Raw nets on the fixed set.** The raw VD60 is worse than the raw VA60 (+0.056, z +3.7). VD's averaging removes
    this: average − raw is −0.065 (z −9.5) for VD against −0.005 (z −0.7) for VA. Point reading; one set.
  - **Value NLL shows no arm difference on any set** (|z| ≤ 1.4).
- **Limits.** Policy CE against a loop's own search targets measures agreement with that search, not strength. Each
  set is about 200 games.

**What these readings support, and what they do not:**

- **Supported, as what changed in the data:** at 256 visits the policy targets are sharper and further from the prior.
  This shows already with the same net (generation 51), and it holds at every generation. Mechanically, this is the
  change deeper collect made to what the net trains on.
- **A hypothesis, not established:** that this richer policy signal is what made VD stronger at 256 sims. It is
  consistent with the direction of the readings: a larger per-row KL, a net that moves more per generation, and a gain
  that shows at the depth that matches its training searches. One trajectory per arm cannot show that the targets
  *caused* the 256-sim gain, or why the 100-sim gain is smaller. *A second hypothesis, also unestablished:* a net
  trained on 256-visit targets is better matched to being searched at 256 visits.
- **Also supported, as what changed in the net:** each arm's policy moved toward its own search's targets and not
  toward the other's (d); on positions neither arm trained on, the two averages are level.
- **Looked at, and showing nothing:** the decisive and draw rates, the full-search share, root breadth, held-out value
  NLL on every set (own, cross-arm, fixed), the average-against-raw differences in held-out CE and NLL, and the loop's averaged-against-raw gaps (not
  resolved).
- **The depth pattern is a point pattern.** VD60 − VA60 is larger at 256 (+47.6) than at 100 (+16.4). The difference
  between the depths, on the same 800 pairs, is +31.2 [−2.8, +65.2] by the delta method (bootstrap [−1.8, +64.6], seed
  2026121013): not resolved. The two depths are also read on different rungs. Extension 3 showed that the rung choice
  can flip a depth contrast.
- **Contrast with fast-volume G1 on the SL base.** There, the gain over the SL base *shrank* with depth: +19.2 at 64
  sims, +1.5 [−5.6, +8.6] at 256. Here the point reading is larger at the deeper evaluation. G1 was a different
  intervention (more data volume, starting from the SL base), and here the depth difference itself is not resolved.
  The data do not support a general statement about which kinds of change transfer to deeper search.

### Consequence (as registered)

- **The pre-stated consequence of NOT RESOLVED:** "the 100-sim recipe stays. The verdict names the next
  single-variable candidate; it is not pre-chosen here."
- **The candidates queued now** are arm VF (more fast moves, [#1899](2026-12-10-rl-scratch-gumbel-arm-vf-more-fast-moves.md))
  and arm VS10 (one game in ten against Stockfish), both from VA50 against VA51–60.
- The coordinator's decision follows. Its intent for the next depth record departs from the pre-stated consequence
  in one respect, stated there; nothing changes until that record is registered.

### Coordinator decision

The registered word NOT RESOLVED stands and no strength claim is made for deeper collect. By the registered
consequence the 100-sim recipe stays. Arms VF (more fast moves) and VS10 (one game in ten against Stockfish) run next
as registered, both from VA50 against VA51–60.

The depth question gets its own record before any further GPU time. The coordinator's intent for that record
**departs from "the 100-sim recipe stays" in one respect**: it would carry the 256-sim line forward beside the
control instead of dropping it. The grounds are that VD60 has the higher score on both rungs, and is ahead of VA60
outside error bars at 256 sims, where the Stockfish reading and the 256-sim direct match agree; at 100 sims neither
reading is outside its error bars. That record will fix in advance the 100-sim sample size and an equal-GPU-hour
comparison, because the cost-adjusted advantage at 256 sims depends on the cost measure. Nothing changes until it is
registered. This is an operating intent, not a claim that deeper collect is stronger at both depths.

### Confounds and limits (readout)

- **One trajectory and one seed per arm.** Every arm difference here is one draw.
- **Sequential, not concurrent.** The arms ran one after the other on the same GPU and host, interleaved in blocks of
  five, with VD first in each block: VD 51–55, VA 51–55, VD 56–60, VA 56–60. The cells interleaved VD and VA chunk
  by chunk. The wall-clock cost is a single-box measurement.
- **The forced second change**, from the registration: collect processes 6 → 4 in VD. It is a throughput-only change
  that also changes the collect seeds. Games, openings, search settings other than the simulations, and training
  settings were verified identical by the driver's cross-check at 55 and 60.
- **Equal generations, not equal compute.** VD cost 1.33× per generation on the registered measure, and 1.69× on
  collect + train alone. The per-cost contrasts above are reported only.
- **Fewer rows, fewer updates in VD** (−3.7 %, −3.5 %). This is a consequence of its shorter games, not a separate
  knob, but VD's nets did take slightly fewer optimizer steps.
- **Different Stockfish rungs at the two depths** (e1750 at 100, e2050 at 256). A between-depth comparison inherits
  their different sensitivities. The rungs are nominal limiter labels, and only differences against the same rung are
  read.
- **The GPU hours include the loop's monitoring matches**, which are equal in both arms, and about 1.6 min of gate
  retries in VD's generation 53.
- **The self-play loop matches overstate the outside gains** in both arms (VD's steps sum to +125.8 against +35.7
  outside at 100 sims), so they stay reported only.

### Reproduction

All scripts ran from a scratch copy, never from the bank, with the bank path as an argument. The outputs were then
copied into `analysis_vafork_verdict_20261210/` in the scratch-loop bank.

```bash
# standard library only (system python3), CPU, niced, 2 cores
nice -n 19 taskset -c 30,31 python3 -I recompute_fork.py <bank> .   > recompute.log    # -> out.json
nice -n 19 taskset -c 30,31 python3 -I mech_tables.py    <bank> .   > mech_tables.log  # -> mech_tables.json, mech_summary.json, mech_gen51_games.json
# cross-arm held-out CE: the lint-ci-pin python (CPU-only torch), code tree = the loop's pin worktree at 5bc99931f
CUDA_VISIBLE_DEVICES= nice -n 19 taskset -c 30,31 <lint-ci-pin python> -I -B run_mech.py mech_fork.py <pin tree> mech/<set dir> <SET> -- VD60avg VA60avg VD60 VA60 VA50avg
#   SET = "vset VD 60" | "vset VA 60" | "held15"     (run_ce.sh runs the three in turn)
<lint-ci-pin python> -I mech/contrast_fork.py mech/contrasts.json vd60_heldout=mech/vsetVD60/per_row.npz va60_heldout=mech/vsetVA60/per_row.npz fixed_k15=mech/held15/per_row.npz > mech/contrasts.txt
```

- `run_mech.py` is byte-identical to extension 3's copy.
- `mech_fork.py` is extension 3's `mech_vaext.py` with two marked changes: `vset ARM G` selects `run_VA` or `run_VD`,
  and the per-row target entropy and top probability are banked.
- `contrast_fork.py` is extension 3's `contrast_vaext3.py` with the fork's contrast pairs.

Bank directory `analysis_vafork_verdict_20261210/` (read-only; `SHA256SUMS` sha256 `f4dc946ba2c2edbdc56a37a65dcea9a911dc4c94cd80acb697d1bb558c110c8e`, which also covers README.txt, the per-set logs and the summary.json files):

| File | sha256 |
|---|---|
| `recompute_fork.py` | `b308f80678d7ff6b5b064fc6ddbf90420c4efbb095c446b4378c7e51702ade8b` |
| `recompute.log` | `b6767cdc85125395d58a9d7bba7b8f590b48b229458224baa2be0413af04408f` |
| `out.json` | `86fc4233d25b0d5d96e2de0d4d4b2e89d55b30d29c6cd9ead92df447da66dd2e` |
| `mech_tables.py` | `c6f85d25cba81997cf65c52fdc85fe27723ea7656a719c21146ef5aa71b3da20` |
| `mech_tables.log` | `92294d9ce6df798a566138b42bfe7aaa5a9f84063a378bcb4dc0dbec1241e784` |
| `mech_tables.json` | `ad5891baf0f430cc52c0cc7066621451e5ae047c04d874f96c1d07eea79bf3f8` |
| `mech_summary.json` | `bd7c20a9dea4a2b50680e4da14dbba6c12d3cb2d59f31a2c691e0128a6dd3e2c` |
| `mech_gen51_games.json` | `6874d4a5dbab6ff50528f228d1a5f07cda4d6e2ea2cecd6b48c00dcc84c2f45f` |
| `run_ce.sh` | `9123bbfe3db09e1799e3b16498f6e5b39a96bfab29001269c947c65e8ba2c865` |
| `run_mech.py` | `03e196595d0a42231d7da8fd0dc6626fa4ddfd6a48cee6baa43e8b9071e7f512` |
| `mech_fork.py` | `b9ce53ed2c0958cc5b835fc830b2c536ddab458b423d098990e578070db521ec` |
| `mech/contrast_fork.py` | `9c99a9afdb37cb95b514246d422804450320eff9a2cee5e46565a104863bd6f2` |
| `mech/contrasts.txt` | `1a8c52740fbcf758906bb1a39dbc377ee1001b96b0aeeef8bfb666629c24a167` |
| `mech/contrasts.json` | `1b8b33a4aed7868e8d7e01df135faf30386c31a4a13e3c5f3cab667926a3d94e` |
| `mech/vsetVD60/per_row.npz` | `f05686ae293ee54aa5bec30eeea28d66538174bd900e95e347137ad749c240f4` |
| `mech/vsetVA60/per_row.npz` | `aa865b0ea035cfa5fb921cb4de895164bc5d26dbf25dfec5cfdc075081104767` |
| `mech/held15/per_row.npz` | `76c953b4ccf5ec70eb3e109ce616304b240a90b4d267d6c3faea9a9b125b0661` |
