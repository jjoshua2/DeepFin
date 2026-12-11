# 2026-12-10: RL — arm VF: more fast moves (full-search share 0.25 → 0.125, games 3840 → 5376) from VA50, against arm VA's generations 51–60 (registered; ran 2026-12-10/11; **READ 2026-12-11: NOT RESOLVED** — VF60 − VA60 −15.1 [−39.5, +9.2] at 100 sims vs e1750, +15.1 [−8.9, +39.1] at 256 vs e2050)

Bank: `rl-scratch-gumbel-20261206`. Nothing is launched by this record.

**Ran** 2026-12-10 19:47:50 → 2026-12-11 02:37:46 (attempt 7; attempts 1–6 were GPU-gate refusals, nothing was replayed). [Verdict below](#verdict-2026-12-11-not-resolved-by-the-registered-rule).

**Read this first: fast-ply positions are not trained on at all in this recipe.**

- VA's collect runs with `fast_value_rows` off, and the pin's finalize step drops every fast-ply record before it
  becomes a row.
- The evidence is VA's generation 49:
  - rows 89,438;
  - `policy_rows` 89,438;
  - `rows_by_search_budget` `{"100": 89,438}`;
  - collect setting `fast_value_rows: false`.
- Every training row, for the policy and for the value heads alike, comes from a 100-sim full-search ply.
- So VF is **"more distinct games, fewer rows per game, about 30 % fewer updates at equal collect time"**. It is not
  "more value-only rows". Halving the full-search share halves the rows per game: about 23 to about 11.5.
- At 1.4× the games, VF's generation has about 0.70× VA's rows. The trainer presents each row twice over a
  two-generation window, so updates per generation scale with rows: about 330 → about 230.
- Keeping fast-ply positions as value-only rows exists in the pin as `--fast-value-rows`. It is **a separate follow-up
  variable, not registered here.**

## Question, hypothesis, design

- **Question (the owner's).** Does a higher share of fast moves help, with the speed spent on more games?
- **Hypothesis.** At the same collect GPU time per generation, more distinct games beat more positions per game, despite
  fewer optimizer steps.
- **Alternative.** The lost rows and updates cost more than the extra game diversity gains.
- **Arm VF** is VA50 continued for ten generations, VF51–60, with arm VA's settings, pin, trainer recipe and averaging
  exactly, except:
  - **the playout cap's full-search share `FULL_PROB` 0.25 → 0.125** (fast plies 75 % → 87.5 %). This is the variable.
  - **games per generation 3840 → 5376**, so the collect's GPU time per generation matches VA's.
- Full-search simulations stay at 100 and fast plies at 16. Collect processes stay 6 × 128; 5376 is exactly 7 × 768.
  `c_scale` stays 1.0, `fast_value_rows` stays off, and the value-head LR ×0.25, `w_wdl` 0.25 and tail average are
  unchanged.
- **Where the factor 1.4 comes from.** The average simulations per ply are 0.25 × 100 + 0.75 × 16 = 37 for VA and
  0.125 × 100 + 0.875 × 16 = 26.5 for VF; 37 / 26.5 = 1.40.
  - Collect time is not exactly proportional to simulations, because each ply has fixed overhead. So the factor is a
    prior, confirmed on VF51.
  - VA's collect `active_seconds`, generations 41–50: 353–368 s.
- **Control.** Arm VA's generations 51–60, as the [after-extension-3 run](2026-12-10-rl-scratch-gumbel-after-va-extension-3.md)
  plays them (extension 4 or the fork; VA is unchanged in both). VA55's interim cells and VA60's cells are reused and
  never replayed. VA50's cells are extension 3's. **There is no second control run.**
- **Why equal collect time is the primary comparison.**
  - It is the owner's framing, and it is cost-fair: the variable buys games, not idle GPU.
  - Equal games would mostly measure "half the data".
  - Equal rows (7,680 games, collect about 1.43× VA's) would isolate diversity at equal updates, but at about 1.4× the
    cost. It is the named follow-up if VF reads NOT RESOLVED.

## Launch order and the control's existence

- VF runs after the after-extension-3 run has finished.
- The driver refuses (exit 9) until VA55's interim cells and VA60's 800-pair cells on extension 3's read rungs exist
  and pass `anchor_rule.check` against the sealed `gen_0055` / `gen_0060` averages.
- **If extension 4 is KILLED at VA55**, VA60 never exists and VF does not run; the coordinator decides. On the real
  path the readiness check fails first, naming the kill, so each driver attempt exits 3. The launch wrapper below
  retries eight times, 10 min apart, and then stops. The driver's own refusal for missing control cells (exit 9) is the
  second line of defence.
- If the fork's VD is killed, VA still finishes 56–60 and plays VA60's cells, so VF can run.

## Yardstick (unchanged from the after-extension-3 run)

- **Rungs and pairs:**
  - the deciding rung per depth is extension 3's read rung (normally e1750 at 100 sims, e2050 at 256);
  - the fallback is extension 3's frozen secondary rung (e1900 / e2200) where extension 3 read its primary rung;
  - ladder 2's frozen settings, `ladder2_800.jsonl`, seed 2026120814, 800 pairs per net per depth;
  - each cell is checked by `anchor_rule.check`.
- **Primary contrast: VF60 − VA60** on the deciding rung at each depth, paired by opening pair (delta method). The
  fallback is played by both nets when a contrast net leaves [0.25, 0.75] on the deciding rung. VA60's fallback cells
  are reused if the control played them.
- **Rule (pre-committed, mechanical).** The first clause that holds gives the word:
  - **UNREAD** if a depth has no in-band rung;
  - **HELPS** if the 95 % lower bound is above 0 at **both** depths;
  - **NO HELP** if the 95 % upper bound is below +30 at **both** depths;
  - **NOT RESOLVED** otherwise.

  The exact command (the driver runs it):

  ```bash
  python3 -I <bank>/va_vf_rule.py rule <bank>/run_VFnext <bank>
  ```

| VF60 − VA60 at 100 [LB95, UB95] | at 256 [LB95, UB95] | word |
|---|---|---|
| [+5, +50] | [+3, +52] | HELPS |
| [-10, +35] | [+5, +52] | NOT RESOLVED |
| [-15, +28] | [-20, +27] | NO HELP |
| [-15, +28] | [-10, +33] | NOT RESOLVED |
| [-40, +5] | [-45, +2] | NO HELP |
| [+10, +60] | [-8, +40] | NOT RESOLVED |

**Power** (`va_vf_rule.py power`), at extension 2's realised paired SEs (12.2 / 12.4), the same true difference at both
depths, normal approximation:

| true difference at both depths | P(HELPS) | P(NO HELP) | P(NOT RESOLVED) |
|---|---|---|---|
| −20 | 0.00 | 0.96 | 0.04 |
| +0 | 0.00 | 0.47 | 0.53 |
| +10 | 0.02 | 0.14 | 0.85 |
| +20 | 0.14 | 0.02 | 0.85 |
| +30 | 0.47 | 0.00 | 0.53 |
| +40 | 0.81 | 0.00 | 0.19 |
| +60 | 1.00 | 0.00 | 0.00 |

## Stages, the collect-time stop, the interim

| # | stage | |
|---|---|---|
| 1 | the control's 40 cells checked: VA50 on the read rungs (16), VA55 pairs [0, 400) (8), VA60 all 800 pairs (16) | not replayed |
| 2 | `run_VF` built from `run_VA`'s sealed generations 0–50 (`prepare_run_VF.sh`) | CPU / disk |
| 3 | VF51, its validity, then **the collect-time check** | 1 generation |
| 4 | VF52–55; **interim** VF55 − VA55 on pairs [0, 400) of the deciding rungs | 4 generations, 8 cells |
| 5 | VF56–60; VF60's cells; the fallback where needed; the rule | 5 generations, 16 cells (+ up to 32) |
| 6 | the direct VF60 − VA60 match; the reported-only readings | 4 blocks |

- **Collect-time check (after VF51).** VF51's collect `active_seconds` divided by VA's mean over generations 51–60 must
  lie in **[0.85, 1.15]**.
  - Outside the band, the driver **stops (exit 13)** for the coordinator.
  - The registered remedy is to rebuild VF from VA50 with games rescaled by the ratio and rounded to a multiple of 768,
    discarding VF51.
  - Games never change inside a running arm, so nothing mixed is trained on.
- **Interim (after VF55).** VF55 − VA55 is reported. The arm stops **KILLED** if the 95 % upper bound is below −20 at
  both depths. There is no early success.

## Validity: every VF generation, with the consumer-side proof that the knob took effect

After each VF generation the driver fails the run INVALID (exit 12) unless all of the following hold.

- **Arm VA's checks:**
  - the value head is applied with mult 0.25 and a realised ratio of 0.25 on every update;
  - `realised_w_wdl` is 0.25;
  - the tail average covers every update, and its record sha equals the sealed `model_avg`;
  - the schedule is exact-once with 2 presentations;
  - the train restored generation g−1's raw net, and the collect played g−1's average;
  - VA's pin, clean;
  - the loop matches name the right nets.
- **The collect's own record:**
  - settings sims 100, fast_sims 16, full_prob 0.125, collect_procs 6, games 5376, `fast_value_rows` off;
  - the `SearchConfig` it built has simulations 100, fast_simulations 16 and `playout_cap_fraction` 0.125;
  - `rows_by_search_budget` is `{"100": rows}` and `policy_rows` equals rows, so there are no value-only rows.
- **The realised full-ply share** = rows / (games × mean plies after book) must lie in **[0.110, 0.135]**, against a
  registered 0.125.
  - VA realises 0.246 of its registered 0.25: generation 49 gives 89,438 / (3,840 × 94.46).
  - This is read from the rows the collect actually wrote. A `full_prob` accepted but ignored would land near 0.25 and
    fail.
- **Against VA's same generation:**
  - the train settings are identical;
  - the collect settings differ in `full_prob` and `games` only;
  - `run_config.json`'s fourth change is exactly `{full_prob 0.25 → 0.125, games 3840 → 5376}`.
  - Opening lists differ by construction, because more games advance the opening cycle further, so they are not
    compared.

## Reported only (decides nothing)

- the direct VF60 − VA60 match: 2 × 400 games per depth at 100 and 256 sims, seeds 2026120602 / 2026120603, checked,
  pooled, and the outside − direct gap;
- VF60 − VA50 and VA60 − VA50 with the extension rule's words;
- GPU hours per arm, and Elo per GPU-hour for each arm's 60 − 50;
- measured minutes per generation;
- per generation for both arms: games, rows, policy rows, value-only rows (must be 0), realised full-ply share, window
  rows, updates and collect seconds;
- VF's loop matches.

## Pre-stated consequences

- **HELPS:** VF's settings become the baseline candidate. The owner is told with the measured cost per generation.
  `--fast-value-rows` on top of VF is the next single variable.
- **NO HELP:** the 0.25 share stays. `--fast-value-rows` at the 0.25 share is the next candidate for the fast-move
  idea.
- **NOT RESOLVED:** the equal-rows variant (7,680 games) or more pairs. The choice is made in the verdict.
- **KILLED:** the 0.25 share stays.
- **STOPPED at the collect-time check:** rebuild with rescaled games, as above.

## Cost (from extension 3's realised timings)

| Item | Estimate |
|---|---|
| VF generation | about 15.3 min (collect matched to VA's 6.0 min; train about 33 s against VA's 47 s; loop matches unchanged); about 24.8 at the fifth generations 51 / 56 |
| Ten generations | about 172 min |
| 24 cells | 12 at 100 sims × 1.43 min plus 12 at 256 × 2.43 min ≈ 46 min, plus 17 min of gates |
| Prepare | about 10 min, CPU / disk only, about 25–28 GB |
| Direct match and report | about 22 min |
| **Total** | **≈ 4.5 GPU-h**; ≈ 5.9 h with the fallback at both depths |

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; none launched)

| New file | Copied from | Lines (+ / −) | sha256 |
|---|---|---|---|
| `run_VF.sh` | `run_VAnext.sh` | +167 / −198 | `ab0ba44c5cc0b60a05c64dc9cb8abcd8735b169d1acd4c000a639286e5168d7a` |
| `check_VF_ready.sh` (`REC_PR=1899`) | `check_VAnext_ready.sh` | +40 / −43 | `0ce9324fbd57c5647e8687c8771818e29da73409a1237821f6f5db871c11f79c` |
| `va_vf_rule.py` | new; imports `va_next_rule.py` (unchanged) | 265 lines | `ad57ea80ecf06e788746c7a2640cacd5d0f283d2d46ee0a37cede73b8c39e443` |
| `launch_scratch_VF.sh` | `launch_scratch_VD.sh` | +21 / −18 | `c1b6befdfa3d54cd5cc9b9c2756b78c8590b3f5cec6b1fddb1ea04132a6ddd2f` |
| `prepare_run_VF.sh` | `prepare_run_VD.sh` | +20 / −20 | `a6c280687d8cebd98e763b8284342ff861db928bf79c2fb08134838e50aa7011` |

The readiness check also pins these unchanged files:

- `launch_scratch_VA.sh` `3c798d1b…`
- `va_next_rule.py` `d9f4ac07…`
- `ladder2_rule.py` `50f62394…`
- `anchor_rule.py` `e0eb86a7…`
- `blocks_rule.py` `52f2ba61…`

The driver keeps the after-extension-3 driver's gate (`memory_ceiling`), retry, cell runner, cell check and resume
units. Before the rule, it re-checks with `anchor_rule.check` every reused control cell on a fallback rung it reads:
VA60's from the after-extension-3 run, and VA50's from extension 3 or that run. A failure is INVALID, exit 12. This
was added after review: such cells can decide the word when a depth is read on the fallback. Its exit codes are those of the after-extension-3 driver, plus one:

| Code | Meaning |
|---|---|
| 0 | done, KILLED or STOP_ALL |
| 1 | a stage failed |
| 3 | not ready |
| 8 | GPU not idle |
| 9 | refused: no control, or a dry-run override on the registered bank |
| 12 | INVALID |
| 13 | STOPPED at the collect-time check |

**Launch, after this PR merges.** Use a script file **outside the bank, started by its absolute path**, as for the
after-extension-3 run. A relative path would resolve inside the bank after `cd` and count as a bank-script process.

The script waits, at most 16 h, until the after-extension-3 run has either finished or been KILLED at VA55, and its PID
has gone. It then runs the bounded rerun wrapper:

```bash
#!/bin/bash
# <a file outside the bank>, started BY ABSOLUTE PATH as: setsid nohup bash /abs/path/to/<that file> >> <bank>/launch_VF_driver.out 2>&1 < /dev/null &
cd <the scratch Gumbel bank rl-scratch-gumbel-20261206> || exit 9
w=0
until grep -qE "VA next: (finished|KILLED: VA55)" arms.log && ! { p=$(cat arms_VAnext.pid 2>/dev/null) && [ -n "$p" ] && [ -d "/proc/$p" ]; }; do
  [ $w -ge 960 ] && { echo "$(date -Is) VF launch: the after-extension-3 run did not end within 16 h; not started"; exit 3; }
  sleep 60; w=$((w + 1))
done
for i in 1 2 3 4 5 6 7 8; do ./run_VF.sh; rc=$?; echo "$(date -Is) run_VF attempt $i rc=$rc"; case $rc in 1|3|8) sleep 600;; *) break;; esac; done
```

How the wrapper ends:

- **Exit 13** (STOPPED at the collect-time check) ends the wrapper; the coordinator decides.
- **Extension 4 KILLED at VA55:** every attempt fails readiness (exit 3). The wrapper stops after the eighth attempt,
  about 80 min later, without starting VF.
- **The after-extension-3 run stops short** of both lines, for example on an INVALID or a stage failure: the waiter
  expires after 16 h without starting VF.

## Dry runs (CPU only; stub banks copied from the after-extension-3 stub banks; the real driver and rule file)

**What was real and what was stubbed.**

- **Real:** the driver, `va_vf_rule.py`, `va_next_rule.py` and `anchor_rule.check`.
- **Stubbed:**
  - the VF loop: fake generations whose collect settings are VA's same generation with the two changes, and whose stats
    carry rows, policy rows, plies and seconds;
  - the prepare script: a plain copy;
  - the match: seeded games from fixed win probabilities;
  - readiness.

| Scenario | Result |
|---|---|
| Control from the fork | 40 control cells valid; `run_VF` built; VF51–60 valid with the cross-check; collect time 1.012, inside; interim CONTINUE; **HELPS**; direct, gap, both arms' 60 − 50, GPU hours, Elo per GPU-hour and the rows table reported |
| Control from extension 4, VF55 far below VA55 | **KILLED**, 5 VF generations |
| Control from the fork with VD killed, VF60 at 0.863 on e2050 | read on the fallback e2200; VA60's 8 fallback cells played by this run (0 reused cells to re-check) |
| Control from the fork read on the fallback e2200 at 256 sims, VF60 at 0.863 on e2050 | read on e2200; **8 reused VA60 fallback cells re-checked and valid**, none replayed |
| Extension 4 KILLED at VA55 (no VA60), **with stub readiness** (always READY) | **REFUSED, exit 9**, naming the missing cells. On the real path the real readiness check fails first (exit 3), as tested below |
| Rerun after completion | no prepare, no cell replayed, direct blocks skipped |
| Any dry-run override with the registered bank | **REFUSED, exit 9** |

**Mutants, all caught:**

- **`full_prob` accepted but ignored** (realised share 0.246): VF51 INVALID, exit 12.
- **Fast plies stored as value-only rows** (500 rows without a policy target): VF51 INVALID, exit 12.
- **Collect time 450 s against VA's 357.7 s** (ratio 1.258): **STOPPED, exit 13**, before VF52.
- **A corrupted reused VA60 fallback cell** (its recorded net sha256 overwritten): INVALID, exit 12, before the rule;
  no `rule.json` is written. The previous driver, without the re-check, read HELPS on the same bank.
- **The word logic** is the after-extension-3 rule file's. Its "either depth" mutant was caught there. On (+10, +60) /
  (−8, +40) VF reads NOT RESOLVED.

**The real readiness check** (`check_VF_ready.sh`) was run on a stub bank:

| Case | Result |
|---|---|
| Everything in place | READY |
| No "VA next: finished" line | NOT READY |
| Extension 4 KILLED at VA55 | NOT READY, naming the kill |
| A live `arms_VAnext.pid` | NOT READY |
| An edited `va_next_rule.py` | NOT READY |

**Not dry-run:** the real `prepare_run_VF.sh` and `launch_scratch_VF.sh`. They are the VD files with the destination,
the arm name and the two settings changed. The launcher refuses a VF loop unless SIMS is 100, FAST_SIMS 16, FULL_PROB
0.125, COLLECT_PROCS 6 and GAMES 5376.

## Confounds and limits

- **Fewer updates.** VF trains about 30 % fewer optimizer steps per generation at the same LR. This is inherent to the
  variable at a fixed recipe, and it is reported per generation.
- **A time-separated control.** VF runs after VA51–60, not interleaved. The rungs are node-limited, so box drift
  touches timings, not readings.
- **VF51's training window** includes VA50's rows, collected at the 0.25 share. VF52 onward is pure VF data.
- **Different openings by construction.** Over ten generations VF draws 53,760 games from the opening cycle against
  VA's 38,400. The two arms play different opening sets, and VF's walks further through the cycle. They are not
  compared.
- **A smaller training window.** The two-generation window holds about 0.70× VA's rows (about 119k against VA's
  168k at generation 50).
- **A shorter average.** The tail average spans about 230 updates per phase instead of about 330. VF's playing net
  is an average over fewer optimizer steps.
- **One trajectory and one seed per arm.** Only differences against the same rung are read.

## Verdict (2026-12-11): **NOT RESOLVED** by the registered rule

The driver started 2026-12-10 19:47:50 and finished 2026-12-11 02:37:46 (`run_VF attempt 7 rc=0`).

- **Attempts 1–6 stopped on GPU-gate refusals.** The card was in use from outside the run: the gate saw 9,771–15,656 MiB
  of GPU memory in use before generation 56.
- **The first five attempts** stopped before generation 56's collect.
- **Attempt 6** ran generation 56's collect + train, then stopped at the gate before its first loop match.
- **Attempt 7** resumed: generations 51–55, generation 56's collect + train and the interim cells were already sealed,
  and nothing was replayed.

The driver wrote `run_VFnext/rule.json` with the word `NOT RESOLVED`, read on the deciding rungs e1750 (100 sims) and
e2050 (256 sims). Both nets were in band on all 800 pairs, so no fallback rung was played. The collect-time check
passed (VF51 384.6 s against VA's mean 362.3 s, ratio 1.061, inside [0.85, 1.15]). The interim kill check said
CONTINUE. Every VF generation passed validity: rows equal policy rows, there are no value-only rows, every row was
searched at 100 simulations, and the realised full-ply share was 0.1227–0.1243.

| Depth, rung | VA60 score (Elo vs rung) | VF60 score (Elo vs rung) | VF60 − VA60, paired |
|---|---|---|---|
| 100 sims, e1750 | 0.562 (+43.0 [+25.8, +60.5]) | 0.540 (+27.9 [+11.7, +44.1]) | **−15.1 [−39.5, +9.2]** (SE 12.4) |
| 256 sims, e2050 | 0.631 (+92.9 [+76.4, +109.9]) | 0.651 (+108.0 [+91.3, +125.2]) | **+15.1 [−8.9, +39.1]** (SE 12.2) |

**What the word says, and what it does not say:**

- **It is not HELPS.** Both lower bounds are below 0.
- **It is not NO HELP.** The 256-sim upper bound (+39.1) is above +30.
- **No strength claim is made in either direction.** Neither depth's reading is outside its error bars.

**The registered consequence of NOT RESOLVED**, quoted: "the equal-rows variant (7,680 games) or more pairs. The
choice is made in the verdict." The coordinator chose the equal-rows variant; see [Coordinator
decision](#coordinator-decision).

### How the numbers here were checked

The fork verdict's standard-library script was adapted as `recompute_vf.py`. The changes are VD → VF, VF's cell,
direct-match and loop paths, and the cost split below. It imports no bank code. It read:

- this run's 24 cells;
- the control's cells, which are not replayed: VA55 and VA60 from the after-extension-3 run, VA50 and VA40 from
  extension 3;
- the four direct blocks;
- the loop arenas;
- both loops' `timeline.txt`, collect `stats.json` and train manifests.

Every cell's `checkpoint_sha256` equals its net's sealed train-manifest `model_avg` sha. No game was unresolved. The
method is the fork verdict's:

- pair score = the mean of the two colours;
- Elo = 400·log10(m/(1−m));
- paired differences by opening pair, with the delta method;
- percentile bootstraps over opening pairs.

All levels, differences, SEs, the word, the interim, the direct pentanomials, the gaps (the driver's seed 2026121001),
each arm's 60 − 50, the GPU hours (2.79 / 3.21 h), the Elo-per-GPU-hour lines and the rows / updates table agree with
the driver's lines to 0.1. I found no disagreement. Nothing was executed from the bank: scripts ran from a scratch
directory, CPU only, niced to 2 cores, while arm VS10's calibration stage and then the depth-at-equal-cost run were on the GPU. Outputs are banked in
`analysis_vf_verdict_20261211/` in the scratch-loop bank (see [Reproduction](#reproduction)).

### Reported only (decides nothing)

| Reading | 100 sims | 256 sims |
|---|---|---|
| Interim VF55 − VA55, pairs [0, 400) | −49.0 [−82.7, −15.3] | −13.9 [−47.3, +19.6] |
| VF60 − VA60, same pairs [0, 400) | −5.3 [−41.3, +30.7] | −7.2 [−41.4, +27.1] |
| VF60 − VF55, pairs [0, 400) | +38.0 [+5.1, +70.8] | +24.2 [−10.2, +58.6] |
| VF60 − VA50 (extension rule's word: NOT RESOLVED) | +4.1 [−18.9, +27.2] | +52.4 [+28.9, +75.9] |
| VA60 − VA50 (NOT RESOLVED) | +19.3 [−5.0, +43.6] | +37.3 [+13.3, +61.2] |
| VF60 − VA40 (not in the driver's report) | +71.7 [+48.8, +94.7] | +71.4 [+47.8, +95.0] |
| Depth difference of VF60 − VA60, (256) − (100), same 800 pairs | +30.2 [−3.2, +63.7] (bootstrap [−2.6, +63.2], seed 2026121013), not resolved | |

- **The interim was resolved against VF at 100 sims.** The final reading is not. VF60 − VF55 on the interim pairs is
  +38.0 [+5.1, +70.8].
- **On the full 800 pairs the 100-sim reading moved from −49 to −15.** On the interim's own 400 pairs it moved to
  −5.3. No timing pattern is claimed: the interim is one 400-pair draw.

**The direct match VF60 − VA60**, two 400-game blocks per depth (seeds 2026120602 / 2026120603, the opening book
`eval.pgn`, 16 book plies, temperature 0.1), pooled:

| Depth | VF60 − VA60, direct | Pentanomial (WW/WD/DD+WL/LD/LL) | Blocks |
|---|---|---|---|
| 100 sims | **−39.7 [−64.1, −15.7]** | 69/34/149/33/115 | −19.1, −60.5 |
| 256 sims | −17.8 [−40.0, +4.2] | 69/24/187/37/83 | −32.2, −3.5 |

**The two rulers disagree, at a resolved margin.**

- **The registered yardstick is the Stockfish reading.** The direct match is reported only and decides nothing.
- **At 100 sims the direct match puts VF behind outside its error bars** (−39.7 [−64.1, −15.7]). The Stockfish
  reading does not (−15.1 [−39.5, +9.2]).
- **The gap, outside − direct** (the driver's estimator, 2,000 resamples, seed 2026121001):

  | | Gap |
  |---|---|
  | 100 sims | +24.6 [−8.1, +60.8], not resolved |
  | 256 sims | **+32.9 [+0.9, +66.2]**, resolved |
  | Both depths | **+28.7 [+6.1, +52.9]**, resolved (the driver's label: "self-play understated") |

- **Neither ruler is chosen here.** The word comes from the registered one.
- **Recorded facts, not an explanation:**
  - The two rulers use different openings: `ladder2_800.jsonl` for Stockfish, `eval.pgn` for the direct match.
  - VF also trained on a different part of the opening cycle than VA (53,760 against 38,400 games, by construction).
  - The two direct blocks differ by 41 Elo at 100 sims and 29 at 256.
  - In the fork the same two rulers agreed (gap −0.7 [−23.8, +23.0]).

**The loop's own matches, VF 51–60** (each interval about ±32):

| | 51 | 52 | 53 | 54 | 55 | 56 | 57 | 58 | 59 | 60 |
|---|---|---|---|---|---|---|---|---|---|---|
| `vs_prev_s100` (sum +73.2; VA's +0.7) | +23.5 | −4.3 | −5.2 | −5.2 | +27.9 | +29.6 | +24.4 | −7.8 | −6.9 | −2.6 |
| `avg_vs_raw_s100` | +76.8 | +94.3 | +71.3 | +66.8 | +189.7 | +117.2 | +263.4 | +120.1 | +223.7 | **−9.6** |

- None of the `vs_prev_s100` steps is resolved.
- `vs_back5_s256`: VF +22.6 at generation 51 and −12.2 at 56 (VA: +32.2, +37.5).
- At generation 60, VF's average did not beat its raw net (−9.6 [−42.8, +23.5]). It is the only generation of either
  arm in generations 51–60 with a negative point reading (VA, VD and VF).

### Cost

**GPU time per arm, split into compute and gate waits** (each loop's timeline, generations 51–60):

- **Phase compute** is the sum, per generation, of the start → end intervals of collect + train and of each loop
  match.
- **Gate checks and waits** are everything else between "collect+train start" and "done:".
- **The registered measure** (the log's) is the whole span, which includes both.

| | VA 51–60 | VF 51–60 | VF / VA |
|---|---|---|---|
| Registered measure (whole span) | 2.79 h | 3.21 h | 1.147 |
| **Phase compute** | **2.52 h** | **2.58 h** | **1.022** |
| Gate checks / waits | 0.27 h (1.3–2.7 min per generation) | 0.63 h, of which 24.2 min is generation 56 | — |
| Collect + train only | 1.33 h | 1.34 h | 1.009 |
| Collect alone (`active_seconds`, mean) | 362.3 s | 381.4 s | 1.053 |
| Games per generation | 3,840 | 5,376 | 1.40 |
| Stored rows per generation (mean) | 86,461 | 61,306 | **0.709** |
| Optimizer updates per generation (mean) | 320.9 | 233.3 | **0.727** |
| Training-window rows (mean) | 164,100 | 119,200 | 0.726 |

- **Generation 56's 49.7 min on the registered measure** is 25.6 min of phase compute and 24.2 min of waiting. The
  wait runs from the end of its collect + train (23:42:48, attempt 6) to its first loop match (00:04:58, attempt 7).
- **Its collect + train interval also holds one gate retry.** By difference from the collect's active seconds and the
  train's wall seconds, that retry is about 50 s more start-up overhead than VF's other generations.
- **VF's collects in generations 56–60 were slower** than in 52–55: 384–422 s against 345–377 s. So were its loop
  matches: about 14.5 min against VA's 13.4. Neither the games, the settings nor the game length (106.9–109.1 plies)
  explains a 10 % step. *Outside GPU use during those generations would explain it, but it cannot be established from
  the banked files.* If it happened, VF's measured compute is inflated by a few percent, against VF.

**Gain from VA50 per unit cost, and the VF − VA difference** (the fork verdict's method):

- Each arm's gain is Elo(X60) − Elo(VA50) on the same 800 opening pairs through the same rung, with the cost fixed.
- The difference has a delta-method interval, with one influence value per opening pair over the three nets.
- A percentile bootstrap (seed 2026121014, 2,000 resamples) gives the same resolved / not-resolved call in every row.

| Per | Depth | VA | VF | **VF − VA** | Resolved? |
|---|---|---|---|---|---|
| GPU-hour, **phase compute** | 100 | +7.6 [−2.0, +17.3] | +1.6 [−7.3, +10.5] | **−6.0 [−15.6, +3.5]** | no |
| GPU-hour, **phase compute** | 256 | +14.8 [+5.3, +24.3] | +20.3 [+11.2, +29.4] | **+5.5 [−3.9, +14.9]** | no |
| GPU-hour, registered measure | 100 | +6.9 [−1.8, +15.6] | +1.3 [−5.9, +8.5] | −5.6 [−13.9, +2.7] | no |
| GPU-hour, registered measure | 256 | +13.3 [+4.8, +21.9] | +16.3 [+9.0, +23.7] | +3.0 [−5.1, +11.1] | no |
| GPU-hour, collect + train only | 100 | +14.5 [−3.8, +32.8] | +3.1 [−14.1, +20.2] | −11.4 [−29.6, +6.8] | no |
| GPU-hour, collect + train only | 256 | +28.0 [+10.0, +46.0] | +39.0 [+21.5, +56.5] | +11.0 [−7.0, +28.9] | no |
| Generation | 100 | +1.9 [−0.5, +4.4] | +0.4 [−1.9, +2.7] | −1.5 [−4.0, +0.9] | no |
| Generation | 256 | +3.7 [+1.3, +6.1] | +5.2 [+2.9, +7.6] | +1.5 [−0.9, +3.9] | no |
| Million stored rows | 100 | +22.3 [−5.8, +50.4] | +6.8 [−30.8, +44.4] | −15.5 [−50.3, +19.2] | no |
| Million stored rows | 256 | +43.1 [+15.4, +70.8] | +85.5 [+47.1, +123.8] | +42.3 [+7.7, +76.9] | uncorrected interval excludes 0 (see note) |
| Thousand optimizer updates | 100 | +6.0 [−1.6, +13.6] | +1.8 [−8.1, +11.7] | −4.2 [−13.4, +5.0] | no |
| Thousand optimizer updates | 256 | +11.6 [+4.2, +19.1] | +22.5 [+12.4, +32.5] | +10.8 [+1.7, +20.0] | uncorrected interval excludes 0 (see note) |

- **Per GPU-hour, no difference is resolved** on any time basis, at either depth.
- **Per stored row and per update at 256 sims, VF's intervals exclude zero, uncorrected** (+42.3 [+7.7, +76.9] and
  +10.8 [+1.7, +20.0]); VF had 29 % fewer rows and 27 % fewer updates. **Note on multiplicity:** twelve per-unit
  contrasts were examined (six cost bases × two depths). These two have p ≈ 0.02 each, do not survive a correction
  for twelve (or for eight), and are near-duplicates (the row and update ratios are 0.709 and 0.727). Mechanically
  they say that VF60 − VA50 at 256 sims is clearly positive and VF's divisor is 29 % smaller; VF60 − VA60 at 256
  itself is not resolved. At 100 sims no per-unit difference is resolved, and every point estimate is negative.

**Wall clock of the run** (driver lines in `arms.log`): **6.83 h**, against a registered estimate of about 4.5 GPU-h.
Without the interruption it was 4.91 h.

| Stage | Minutes |
|---|---|
| Prepare `run_VF` | 6.1 |
| VF 51–55 | 84.3 |
| Interim cells (8), with gates | 19.6 |
| **Interruption:** gate refusals and driver restarts until generation 56's collect + train started | **115.5** |
| VF 56–60 (includes generation 56's 22-min arena wait) | 115.8 |
| Final cells (16), with gates | 44.0 |
| Direct blocks (4) and report | 24.5 |

The mean cell took 1.50 min at 100 sims and 2.42 min at 256.

### Mechanism readings (reported only; readings with their limits, not conclusions)

These come from the banked per-generation files, read by `mech_tables_vf.py`: the fork verdict's `mech_tables.py`
with `run_VD` → `run_VF`, the game count, and window rows / train seconds added to the table. Each arm has ten
generations. Each difference has a Welch interval over the generations; it is descriptive, because each arm is one
serially dependent trajectory. Generation 51 was collected by both arms with the same net (VA50's average). VF's
openings differ by construction.

**(a) What halving the full-search share changed in the data: the amount, not the kind.**

| Collect statistic | VA mean 51–60 | VF mean 51–60 | VF − VA (Welch 95 %) | Generation 51, VA / VF |
|---|---|---|---|---|
| Distinct games | 3,840 | 5,376 | +40 % | 3,840 / 5,376 |
| Stored rows | 86,461 | 61,306 | **−25,160 (−29.1 %)** | 85,793 / 61,657 |
| Rows per game | 22.5 | 11.4 | −11.1 [−11.4, −10.8] | 22.3 / 11.5 |
| Full-search share of plies after the book | 0.2472 | 0.1236 | — (registered 0.25 / 0.125) | 0.2463 / 0.1243 |
| Target entropy, stored rows (nats) | 0.199 | 0.200 | +0.001 [−0.006, +0.009] | 0.194 / 0.195 |
| KL(target ‖ prior) | 1.336 | 1.344 | +0.009 [−0.005, +0.022] | 1.374 / 1.356 |
| Target top-1 = prior top-1 | 0.501 | 0.495 | −0.006 [−0.010, −0.001] | 0.488 / 0.493 |
| Net's prior entropy on its collect positions | 1.444 | 1.439 | −0.005 [−0.023, +0.013] | 1.477 / 1.486 |
| Root children visited | 14.42 | 14.43 | +0.01 [−0.04, +0.05] | 14.46 / 14.47 |
| Game length (plies) | 106.5 | 107.6 | +1.2 [+0.1, +2.2] | 106.1 / 107.7 (game-level +1.6 [+0.3, +2.9]) |
| Decisive rate | 0.902 | 0.904 | +0.002 [−0.004, +0.008] | 0.898 / 0.897 |
| Games ending in mate | 0.555 | 0.569 | +0.015 [+0.003, +0.026] | 0.567 / 0.566 |
| Tablebase-adjudicated share | 0.432 | 0.417 | −0.015 [−0.027, −0.002] | 0.416 / 0.419 |

- **The trained rows are the same kind of row.** They are 100-sim full searches with the same target sharpness, the
  same KL from the prior and the same root breadth. The top-1 agreement differs by 0.006, small against the fork's
  0.048. Per row, VF's policy targets carry the same signal as VA's.
- **What changed is the amount and the spread.** VF has 29 % fewer rows per generation from 40 % more games, so about
  half the rows per game.
- **VF's games are about 1 ply longer.** This holds already at generation 51 with the same net (+1.6 [+0.3, +2.9],
  game-level). *Hypothesis:* more of each game is played at 16 sims, slightly weaker per move. The openings also
  differ, so this is not separated.
- **Mate and tablebase shares differ slightly** over the ten generations, but not at generation 51.

**(b) What changed in training.**

| Train statistic | VA mean | VF mean | VF − VA (Welch 95 %) |
|---|---|---|---|
| Optimizer updates per generation | 320.9 | 233.3 | **−87.6 (−27.3 %)** |
| Training-window rows | 164,100 | 119,200 | −44,900 (−27.4 %) |
| Train wall seconds | 45.6 | 39.5 | −6.1 [−11.6, −0.6] |
| l2 raw-to-average | 32.29 | 27.63 | **−4.66 [−5.31, −4.01]** |
| Average − raw held-out policy CE | −0.046 | −0.052 | −0.006 [−0.014, +0.003] |
| Average − raw held-out value NLL | −0.010 | −0.012 | −0.002 [−0.009, +0.005] |
| `avg_vs_raw_s100` loop gap (Elo) | +78.3 (sd 35.8) | +121.4 (sd 82.1) | +43.1 [−18.6, +104.8] |
| Train policy loss | 1.453 | 1.444 | −0.008 [−0.017, +0.000] |
| Train value loss | 0.627 | 0.626 | −0.000 [−0.013, +0.012] |

- **Updates and window rows fell by about 27 %.** VF51 had 277 updates, because its window still held VA50's rows;
  VF52 onward had 225–232.
- **The raw-to-average distance fell by 14 %** (27.6 against 32.3). That is consistent with a tail average over
  27 % fewer updates. The two cannot be separated here.
- **The average beats the raw net by more on average in VF, and far more variably.** Its loop gaps run from −9.6 at
  generation 60 to +263.4 at 57. The difference is not resolved.
- **The held-out average-against-raw differences show nothing.**

**(c) What changed in the net.**

| Statistic | VA mean | VF mean | VF − VA (Welch 95 %) |
|---|---|---|---|
| Policy change per generation on the fixed probe set (KL previous → new) | 0.116 | 0.120 | +0.004 [−0.003, +0.012] |
| Probe top-1 agreement with the previous generation | 0.796 | 0.796 | −0.001 [−0.010, +0.009] |
| Held-out policy CE, average net, own arm's targets | 1.523 | 1.527 | +0.004 [−0.022, +0.031] |
| Held-out policy entropy, average net | 1.444 | 1.432 | −0.012 [−0.029, +0.004] |
| Held-out value NLL, average net | 0.632 | 0.631 | −0.001 [−0.053, +0.051] |

- **VF's net moves its policy as much per generation as VA's,** on the same fixed probe set (`probe.npz`
  byte-identical), despite 27 % fewer updates.
- **Its confidence and its held-out fit to its own targets are level with VA's.** Here, unlike in the fork, the
  targets are of the same kind, so the own-arm CE is roughly comparable.

**(d) Held-out policy CE across arms** (the fork verdict's method and scripts; CPU only):

- **Check.** On its own arm's set, each net reproduces its train manifest's held-out readings exactly:
  - VF60avg 1.5618 / 0.6334 and VF60 1.6317 / 0.6428 (policy CE / value NLL);
  - VA60avg 1.5408 / 0.5419 and VA60 1.5906 / 0.5468.

  VA50avg on the fixed set reproduces 2.2266.
- **The sets:**

  | Set | Rows | Games | Target entropy |
  |---|---|---|---|
  | VF's generation-60 held-out games | 3,207 | 283 | 0.195 |
  | VA's generation-60 held-out games | 4,626 | 195 | 0.210 |
  | Fixed generation 15 (neither arm's data) | 4,309 | 193 | 0.218 |

  VF's set has more games and fewer rows per game, as its data does.
- **Readings** (game-clustered, z = mean / SE; within a set the targets are fixed):

  | Set | VF60avg − VA60avg policy CE | VF60avg − VA50avg | VA60avg − VA50avg | VF60avg − VA60avg value NLL |
  |---|---|---|---|---|
  | VF's generation-60 held-out | **−0.106 (z −7.9)** | **−0.108 (z −8.6)** | −0.002 (z −0.2) | −0.003 (z −0.3) |
  | VA's generation-60 held-out | **+0.118 (z +10.1)** | −0.042 (z −4.0) | **−0.160 (z −14.3)** | +0.012 (z +2.0) |
  | Fixed older (generation 15) | +0.002 (z +0.2) | +0.044 (z +3.5) | +0.041 (z +3.2) | −0.005 (z −0.8) |

- **What it shows.**
  - **Each arm fits its own arm's held-out positions better,** by about 0.11 nats each way. That is expected by
    construction. The per-row targets are of the same kind here, so this is about positions (and openings), not
    target sharpness. It is about half the fork's 0.2.
  - **The asymmetry.** On VF's positions, VA's ten generations gained nothing over VA50 (−0.002). On VA's positions,
    VF gained 0.042 over VA50, against VA's own 0.160. *Point readings on about 200–280 games each.*
  - **On the fixed older set the two averages are level** (+0.002). Both are slightly worse than VA50 (+0.04), the
    same "fits its current distribution" signature as before.
  - **Value NLL:** no arm difference on VF's set or the fixed set. On VA's set VF is worse by 0.012 (z +2.0), at the
    edge.
- **Limits.** Policy CE against a loop's own search targets measures agreement with that search, not strength.

**What these readings support, and what they cannot separate:**

- **Established, as what changed:**
  - In the data, the number of trained rows per generation (−29 %), the number of distinct games (+40 %) and how far
    the arm walks through the opening cycle.
  - In training, the updates per generation (−27 %), the window (−27 %) and the length of the tail average.
  - **Not** the per-row policy target: its kind, sharpness and KL from the prior are unchanged.
- **Read against "fewer trained rows / fewer updates cost strength":**
  - At 100 sims every reading points that way. VF60 − VA60 is −15.1, VF60 − VA50 is +4.1 against VA's +19.3, and the
    direct match is −39.7, resolved. The interim was −49.0, resolved.
  - Of these, only the reported-only direct match and interim are resolved. None of the registered or per-unit
    readings at 100 is.
- **Read against "more distinct games help":**
  - At 256 sims every Stockfish point reading points that way. VF60 − VA60 is +15.1, and VF60 − VA50 is +52.4 against VA's
    +37.3.
  - Per stored row (+42.3 [+7.7, +76.9]) and per update (+10.8 [+1.7, +20.0]), VF's point gain is larger; the
    intervals are uncorrected for the twelve contrasts examined and do not survive that correction (see Cost).
  - The direct match at 256 points the other way (−17.8, not resolved).
- **What cannot be separated: rows, updates, the window, the average's length and the game count moved together.**
  This is the registered design: games scale to hold collect time, and rows and updates follow. It is a confound for
  any mechanism claim. A resolved per-row or per-update advantage could mean diverse rows are worth more. It could
  equally mean diminishing returns per update at this LR, with a fixed amount of improvement available per generation.
  These data cannot tell the two apart.
  - *Hypothesis:* the equal-rows variant (7,680 games), named in the registration, would hold rows and updates level
    and isolate the game count.
- **The depth pattern repeats the fork's, against the same control.** VF60 − VA60 is larger at 256 than at 100 by
  +30.2 [−3.2, +63.7] (not resolved). In the fork, VD60 − VA60 was larger by +31.2. Both contrasts use VA60's cells.
  A VA60 draw that happens to be low at 256 or high at 100 would show the same way in both. This is a reason not to
  read the two depth patterns as independent evidence.

### Consequence (as registered)

The registration's consequence for NOT RESOLVED is "the equal-rows variant (7,680 games) or more pairs. The choice is
made in the verdict." The full-search share is not changed: only HELPS would have made VF's settings the baseline
candidate.

### Coordinator decision

The registered word NOT RESOLVED stands. Its registered consequence is a choice between the equal-rows variant (7,680 games per generation at the 0.125 full-search share) and more pairs. The coordinator chooses the equal-rows variant: rows, updates, the window and the game count all moved together in this arm, so it cannot say which of them mattered, and no number of extra pairs on VF60 and VA60 separates them (the two depths' point estimates also differ in sign; that depth difference is itself not resolved). The equal-rows variant is not equal cost — its collect takes roughly 1.5 times VA's, which this record's own collect-time stop would refuse — so it gets its own record, which must register the cost basis of its comparison, and is queued behind arm VS10's amended run. Until it reads, the full-search share stays at 0.25 in the base recipe and no strength claim is made in either direction. The direct match and the Stockfish reading disagree for this pair at a margin outside its error bars; the cause is not established and neither reading is preferred. Training the value head on fast-move positions (`--fast-value-rows`) remains a separate variable, not registered here. An earlier coordinator note read this arm as 'limited by trained rows, not distinct games'. That reading is withdrawn: this arm cannot separate rows from games, and its per-unit readings differ in sign between the depths.

### Confounds and limits (readout)

- **One trajectory and one seed per arm.**
- **Time-separated control.** VF ran after the fork's VA and VD on the same GPU and host. It was not interleaved.
- **The interruption.** Before generation 56 there was a 115.5-min interruption: six gate-refused driver attempts while
  the card was in use from outside. Within generation 56 there was a gate retry and a 22-min arena wait. Nothing was
  replayed: generations 51–55 and generation 56's collect + train were sealed before the interruption ended. The nets
  are unaffected, but the wall-clock cost is not a clean measurement.
- **Possible outside GPU contention in generations 56–60.** Collect and loop-match times rose about 10 %. This
  touches the cost readings only; the rungs are node-limited.
- **Updates were not held equal.** VF trained 27 % fewer steps per generation, at the same LR. This is inherent to the
  registered design. Rows, updates, the window, the average's length and the game count are confounded.
- **The control's cells are shared with the fork.** VA55's and VA60's cells serve both verdicts. Their sampling error
  is common to both arm contrasts.
- **The two rulers disagree, at a resolved margin** (both-depth gap +28.7 [+6.1, +52.9]). The word comes from the
  registered ruler (Stockfish).
- **Different opening sets by construction:** 53,760 games against 38,400 from the same cycle.
- **VF51's window included VA50's rows**, collected at the 0.25 share.

### Reproduction

All scripts ran from a scratch copy, never from the bank, with the bank path as an argument. Outputs were copied into
`analysis_vf_verdict_20261211/` in the scratch-loop bank.

```bash
# standard library only (system python3), CPU, niced, 2 cores
nice -n 19 taskset -c 30,31 python3 -I recompute_vf.py     <bank> .  > recompute.log    # -> out.json
nice -n 19 taskset -c 30,31 python3 -I mech_tables_vf.py   <bank> .  > mech_tables.log  # -> mech_tables.json, mech_summary.json, mech_gen51_games.json
# cross-arm held-out CE: the lint-ci-pin python (CPU-only torch), code tree = the loop's pin worktree at 5bc99931f
CUDA_VISIBLE_DEVICES= nice -n 19 taskset -c 30,31 <lint-ci-pin python> -I -B run_mech.py mech_fork.py <pin tree> mech/<set dir> <SET> -- VF60avg VA60avg VF60 VA60 VA50avg
#   SET = "vset VF 60" | "vset VA 60" | "held15"     (run_ce.sh lists the three)
<lint-ci-pin python> -I mech/contrast_vf.py mech/contrasts.json vf60_heldout=mech/vsetVF60/per_row.npz va60_heldout=mech/vsetVA60/per_row.npz fixed_k15=mech/held15/per_row.npz > mech/contrasts.txt
```

- `run_mech.py` and `mech_fork.py` are byte-identical to the fork verdict's copies.
- `mech_fork.py` takes the arm as an argument, so no change was needed.
- `contrast_vf.py` is the fork verdict's `contrast_fork.py` with VD → VF in its contrast pairs (one constant).
- `recompute_vf.py` and `mech_tables_vf.py` are the fork verdict's scripts with the changes listed above.

Bank directory `analysis_vf_verdict_20261211/` (read-only; `SHA256SUMS` sha256 `9fded2fc7549b6ded7448dd1e21083cb67301888957a97a913d88a2a206d3ad5`, which also covers README.txt, the per-set logs and the summary.json files):

| File | sha256 |
|---|---|
| `recompute_vf.py` | `1e413d6c876b7c912476585d360f40cd666ab0c856ae42921518ae91fc9f25a9` |
| `recompute.log` | `ccbb34584c6c2506174676013f4804fee91b2d2ceb8fac6ed7c417ca6f6fe71e` |
| `out.json` | `14260bcf363f414a356da9e858b9e092f1b7a895fda096800faae2efd001d585` |
| `mech_tables_vf.py` | `f6f8b2ff34f72b80590bf2550287efd30b18ccb9c8500911609730a79b90dde3` |
| `mech_tables.log` | `946c9bd5019d3cc77bb239469a60146a9bbbfc218d1cb2ca6b01942295988b04` |
| `mech_tables.json` | `24f4e5eed39430d174b226a60e0c6bac36e5bf500001444e1319382e0bfc8726` |
| `mech_summary.json` | `de5a71045b7c97fc9ed914879207324bdc43d89e5d63a27e0c43f68884a97520` |
| `mech_gen51_games.json` | `dabe7b16e4afb5e4d5b40ed0b66a0ec550f5e75c12a3228baa278dd6e97022e3` |
| `run_ce.sh` | `45ee5f1085f842d029d39b6c0ee070387f22b5b52967e65f0f272a142cf82aa9` |
| `run_mech.py` | `03e196595d0a42231d7da8fd0dc6626fa4ddfd6a48cee6baa43e8b9071e7f512` |
| `mech_fork.py` | `b9ce53ed2c0958cc5b835fc830b2c536ddab458b423d098990e578070db521ec` |
| `mech/contrast_vf.py` | `da59f6e13f9689474ea9819272fa617b029b4fee74385966a94f0b3dea86a2b0` |
| `mech/contrasts.txt` | `4a64ef4a4831e70d419aabc449db1f2b5bef068316c0ac0eaaf8f885e8eb0418` |
| `mech/contrasts.json` | `8e0cb21847cec656f1069191635443c35ede6e326e0e419c43a7a1b1878048f6` |
| `mech/vsetVF60/per_row.npz` | `d454705a3c0d30b470a60ecc696a4589846e5a1948e9a7ce4e372e02bd00e5b7` |
| `mech/vsetVA60/per_row.npz` | `bbc9604b4f74d7a5a841078382aa2ecdf3bfb8db938adb44ba9e9ab08290a0fc` |
| `mech/held15/per_row.npz` | `75e85ff1fea0c1f33633a8644b399525775607495d875487440e2ef7d34e6db8` |
