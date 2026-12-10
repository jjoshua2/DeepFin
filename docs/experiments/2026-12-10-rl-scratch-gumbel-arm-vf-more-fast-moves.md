# 2026-12-10: RL — arm VF: more fast moves (full-search share 0.25 → 0.125, games 3840 → 5376) from VA50, against arm VA's generations 51–60 (registered; not launched)

Bank: `rl-scratch-gumbel-20261206`. Nothing is launched by this record.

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
