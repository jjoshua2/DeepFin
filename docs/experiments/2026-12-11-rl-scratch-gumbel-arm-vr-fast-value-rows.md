# 2026-12-11: RL — arm VR: fast-ply value rows (`--fast-value-rows`, with `--batch-size 2048` to hold the optimizer steps) from VA50, against VA60 at equal generations (WITHDRAWN BY THE COORDINATOR, NOT LAUNCHED)

**WITHDRAWN BY THE COORDINATOR, NOT LAUNCHED (2026-12-11).** This arm will not run in this form, and its driver must not
be started. The reasons:

- **The premise is gone.** The value-memorisation premise was withdrawn in this record's own FIX round 1: held-out value
  NLL minus the phase's train WDL loss is +0.015 on average over VA 51–60.
- **A win could not be attributed.** `--batch-size 2048` overlaps the averaging and learning-rate levers, so a win
  could not be credited to the fast-ply value rows.
- **Even HELPS would not be adoptable.** The arm is judged at equal generations, not at equal cost.

Its six-hour slot goes to the interleaved arms run
([record](2026-12-11-rl-scratch-gumbel-interleaved-arms-ve-vw.md)). The registration below is kept unchanged as the
record of what was proposed.

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator starts the driver after this PR is
merged and its files are installed. The driver refuses while any other bank stage or driver is running. It does not
depend on the outcome of arm VS10's amended run, the depth run or arm VFE
([record](2026-12-11-rl-scratch-gumbel-arm-vfe-equal-rows.md)); it is queued after them.

**FIX round 1 (after the non-author review, before any launch).** The review found the registered arm was not one
variable. `--fast-value-rows` alone took about 4× the optimizer steps a generation for every parameter, trunk included,
each from about 128 policy rows. It also found that the premise, that the value head memorises its games, does not hold
for the VA line. This round makes four changes and states the rest:

- **Two settings.** The arm now adds `--batch-size 2048` (VA 512). It holds VA's steps per generation, policy rows per
  batch, tail-average length, snapshot position and weight decay per generation.
- **Hypothesis rewritten.** The premise is withdrawn, with the numbers.
- **Equal-cost contrast.** It is taken from VR's ten realised generations on #1919's cost basis, never 10 × VR51.
- **Pre-flight.** VR51's training memory is checked before any deciding work; the driver stops over the ceiling.
- **Also:** the sharper row check is reported, the prepare script copies only what the loop reads, and the disk figure
  is corrected.

**FIX round 2 (the delta review's four minors; MERGE-WHEN-INSTALLED; reported readings and the pre-flight only, the
deciding word is unchanged).**

1. **c0(VR) counts the successful attempt only.** A failed attempt's minutes no longer enter c0(VR) or the realised
   cost check (#1919's parser; the reviewer's stub showed a 6-minute failed attempt moving c0 from 5.15 to 5.75 min and
   the control from VA64 to VA65).
2. **Each generation's non-collect minutes are scaled by its own collect rate** (simulations per second / 35,500),
   which removes the box's night-to-night drift; the raw mean is printed beside it. Still reported only.
3. **The pre-flight** sampler also records the minimum sample; the driver prints peak, minimum and difference (the
   absolute ceiling stays the test). The record now says what a decision after exit 13 looks like, and quotes the
   reviewer's CPU memory estimate as an estimate.
4. **A reported TRAIN RATE flag** per generation (drawn rows / train wall seconds, flagged below 0.6 × the median of
   VR 51–60): a step that spills into shared system memory runs slowly instead of failing.

**Context (2026-12-11).** Arm VFE started at 10:48 on its lean copy, and VFE51 sealed valid (7,680 games, 87,793 rows,
326 updates): the lean prepare that this arm copies (`prepare_run_VR.sh` differs only in its destination and header)
is now proven on the GPU stages, not only by code reading and the reviewer's stub.

**What this decides.** This is a **recipe** question: whether arm VA's loop should keep its fast-move positions as
value-only training rows, with the batch enlarged so that the optimizer's steps stay as VA's. It is **not a strength
claim** for either line.

## Question, hypothesis, prediction, risk

- **Question.** From VA50, does keeping every fast-move position as a value-only row, at VA's optimizer steps per
  generation, beat arm VA at equal generations, through Stockfish at both depths?
- **The memorisation premise is withdrawn.** The owner's hypothesis was that the value head memorises its games. Under
  VA's value settings the sealed manifests do not show it:
  - Held-out value NLL minus the phase's train WDL loss, VA 51–60: mean **+0.015**, range −0.078 to +0.158; VA 61–67
    the same picture.
  - Arm P, before arm V's value-head LR ×0.25 and `w_wdl` 0.25, showed 0.02 to 1.38.
  - A phase moves held-out value NLL by at most 0.013 (after minus before, VA 51–67). The swing from generation to
    generation (0.52–0.78) is the held-out set changing, not the net.
  - The gap that does exist is in policy: held-out policy CE minus train policy loss is +0.07 to +0.13 in every
    generation 51–60, mean +0.12. That is arm VFE's variable (distinct positions), not this arm's.
- **What remains of the hypothesis.** More value rows per game, at no collect cost, may still help the value head.
  These are the fast positions, about three quarters of the plies: about 3× the value rows. **The prior for HELPS is
  low**: the head shows no variance-limited gap, and the new rows are neighbours of rows already stored, from the same
  games, with the same outcome label.
- **Prediction (stated, not relied on).** VR60 − VA60 ≥ 0, any gain larger at 256 sims than at 100. Like-for-like
  held-out value NLL (see "What can and cannot be read about held-out NLL" below) no worse. NO HELP or NOT RESOLVED is
  the expected word.
- **Risk.** The correlated rows could pull the value head toward the outcome labels of the training games.
  Separately, the larger batch averages the WDL term over 2,048 rows, about 1,540 of them value-only, so its gradient
  is less noisy at the same LR.
- **Arm VR** is VA50 continued for ten generations, VR51–60. It uses arm VA's settings, pin (`5bc99931f`), trainer
  recipe and averaging exactly, **plus two recorded changes**:
  - the collect's `--fast-value-rows`;
  - the trainer's `--batch-size 2048`.

  Unchanged: full-search share 0.25, 3,840 games, 100 full-search simulations, 16 fast, `c_scale` 1.0, 6 × 128 collect
  processes, NAdam at flat LR 1e-3, value-head LR ×0.25, `w_wdl` 0.25, the tail average and `snapshot_updates` 125.
- **This is a two-setting arm.** The second setting exists only to hold the optimizer's step count constant. What
  still differs from VA:
  - the treatment, about 4× the value rows per step;
  - the gradient noise of the value term, which averages about 4× the rows;
  - VR51's step count (below).

## What the switch does (read from the code at the pin `5bc99931f` and at main `d70e359`)

- **It exists at the pin**, so identity rules A1 / A2 do not apply. `scripts/simple_rl_loop.py` defines
  `--fast-value-rows` (pin line 748, main line 825). It becomes `CollectSettings.fast_value_rows`, then
  `GameConfig.record_fast_ply_value` (`chess_anti_engine/simple_rl/collect.py`, pin line 177, main line 223). Its only
  consumer is `finalize.py` (pin line 1008, main line 1011). The C search path VA's collect runs honours it: the row
  decision is in Python finalisation, after the search.
- **Both settings are pinned.** Every parsed flag outside a short deny-list is pinned, `batch_size` included
  (`check_run_config`, pin `scripts/simple_rl_loop.py`). The loop refuses a change on a pinned run unless
  `--allow-config-change` is given, and then records every changed flag of that launch in ONE `run_config.json`
  `changes` entry. The launcher sets `ALLOW_CHANGE=1`, as every earlier fork did. The driver requires the fourth
  recorded change to be exactly `{batch_size: 512 → 2048, fast_value_rows: false → true}`.
- **Which positions become rows.** With the playout cap, each ply after the book is searched at 100 simulations with
  probability 0.25 (a full ply: a policy row) or at 16 (a fast ply). By default a fast ply stores no row. With the
  switch, every fast ply that was searched becomes a row with `has_policy = 0`. It carries the game-outcome WDL target,
  and every policy-head target is cleared (`finalize.py` around pin line 1035). Fast rows bypass the policy-difficulty
  subsampling (`sample_weight` / `keep_prob`), which only gates policy rows. Fast plies never get Stockfish queries
  (VA's `--sf-nodes 1` anyway).
- **Which heads train on them, and with what weight.** Only the WDL head. VA's trainer settings are `--w-policy 1
  --w-wdl 0.25 --value-outcome-weight 1 --value-search-weight 0`, with every auxiliary head at 0. The main policy loss
  is a masked mean over `has_policy` (`losses.py`: `masked_mean(pol_ce, net_mask * has_policy)`, normalised by the
  count of policy rows in the batch). So a value-only row adds nothing to the policy term and one full-weight sample to
  the WDL term.
- **The window, updates and batch composition (with `--batch-size 2048`).**
  - The trainer presents every stored row exactly twice over a two-generation window, as in VA (exact-once schedule,
    `presentations 2`, no gradient accumulation; the loop refuses `--accum-steps > 1` with this switch, so
    accumulation is not a substitute for the larger batch).
  - Rows per generation go from about 86k to about 346k: ≈ 86k policy rows and ≈ 260k value-only, b / a ≈ 3.05.
    VA's realised full-ply share is 0.246, not 0.25, because some full-ply rows are subsampled.
  - **Updates per generation: about 326 against VA's about 322.** `updates = ceil(drawn rows / 2048)`, and drawn rows
    are the previous generation's trainable rows plus this generation's (about 4× VA's).
  - **VR51 is the exception: about 202 updates, 0.63× VA51's 322.** Its window still holds VA50's rows (no value-only
    rows), so it draws 2.5× VA's rows, not 4×. A confound of one generation in ten, stated in the limits.
  - **A 2,048-row batch holds about 506 policy rows (VA 512).** The policy term's denominator and the number of policy
    steps per generation are VA's. Each policy row is still presented twice.
  - The tail average runs over about VA's number of updates. `snapshot_updates` 125 lands at about 38 % of the phase,
    as in VA (about 39 %). Decoupled weight decay per generation (LR × decay × steps) is VA's.
  - **What the larger batch changes on its own:** each step's WDL term averages 2,048 rows instead of 512. The value
    rows per step go up about 4×, about 1,540 of them value-only. That is the treatment. Per-step compute is about 4×
    VA's, which is what the reported equal-cost contrast prices.
  - **GPU memory for a 2,048-row step has not been measured.** The registered pre-flight below checks VR51's
    training-phase peak before any deciding work.
  - The training window is about 17–19 GiB unpacked, against VA's 4.3 GiB. `--pack-window-rows` (an unpinned flag whose
    served batches are byte-identical, the loop's out-of-memory recovery) stays **off**, as in VA. The readiness check
    requires 40 GiB of host memory available. VA60's window is 4.68 GB for 167k rows, so about 677k rows is about 17.6
    GiB; the host has 98 GiB.
- **One use per stored row, at most two views.** The owner's rule is never more than two views per row, mirrors
  included. Mirrors replace a presentation (`--mirror-prob 0.5` mirrors one of the two presentations); they do not add
  one. So VA and VR both give **exactly 2 views per row**. The driver requires each generation's presentation histogram
  for generation g−1 to be exactly `{"2": trainable_rows}`. VA realised it in every generation 51–60 (for example VA60:
  `{"2": 82107}`).
- **The silent-ignore risk, closed.** A switch accepted and then ignored would leave the collect exactly VA's. The
  driver proves the switch took effect from the consumers' own records, at every generation:
  - the collect's `stats.json` `rows_by_search_budget` is exactly `{"100": a, "16": b}`, with `a` = `policy_rows` and
    `a + b` = rows (VA: `{"100": rows}`);
  - b / a lies in [2.6, 3.4];
  - the trainer drew 2.2–3.0× VA's same generation's rows at VR51 and 3.4–4.6× from VR52, with
    `updates = ceil(drawn / 2048)` (the batch took effect: the trainer stepped by 2,048 rows);
  - the train manifest's settings differ from VA's same generation in `batch_size` only, 512 → 2048;
  - the held-out set's policy rows are 20–30 % of its rows;
  - generation g−1's trainable rows are VA50's at VR51 and 3.4–4.6× VA's from VR52.

  `prepare_run_VR.sh` copies only what the loop reads from VA's sealed generations 0–50 (arm VFE's lean copy), so no
  collect sealed without the switch can be reused as VR51's.
- **The sharper row check (reported at VR51).** (a + b) / (games × mean plies after book) should be near 1 when every
  after-book ply stored a row. VA's a / (games × plies) is 0.246–0.249. Reported only, to tighten the b / a band later.
  The b / a band [2.6, 3.4] is safe as it stands: sealed VA collects give 0.75 / share = 3.01–3.05.

## Yardstick and pairs

- **Ladder 2's settings, unchanged**, as in arm VFE's record:
  - match pin `e1ee5c606`, `scripts/bt4_node_odds_match.py`;
  - Stockfish `2764e7ef…` at `go nodes 4096` with `UCI_LimitStrength` / `UCI_Elo`;
  - seed 2026120814; threefold; 600 plies; the loop arena's search at c_scale 1.0;
  - the production Syzygy pair;
  - 100-pair chunks, both colours;
  - every cell checked by `anchor_rule.check`;
  - the paired delta method.
- **Openings: rows 0–1599 of `openings_ladder3/ladder3_2400.jsonl`** (sha256 `88f57a51…`), checked by
  `deq_rule.py openings-ok`. Rows 0–799 are `ladder2_800.jsonl` byte for byte.
  - **GUARD.** Rows 800–2399 are arm VS10's openings and must never read a VS10-line net. `va_vr_rule.py` refuses any
    net outside arms VA and VR, ASCII digits only. Probes: `VS12`, `VA６７`, `VA67x`, `va67`, `VFE60` and `VF60` are
    refused; `VR60` and `VA64` are allowed. A mutant admitting `VS` is shown by the `VS12` probe.
- **Rungs:** deciding e1750 at 100 sims and e2050 at 256; fallback e1900 / e2200 (the fork's plan, checked equal to
  the depth record's).
  - A depth is read on its deciding rung only if VR60 and VA60 both score in [0.25, 0.75] over **all 1,600 pairs**.
  - Otherwise both play all 16 chunks of the fallback rung.
  - Failing that, the depth is UNREAD.
- **VA60's 1,600 pairs are already sealed** on both deciding rungs: chunks 0–7 by the fork (ladder 2), 8–15 by the
  depth run (ladder3). Only VR60's cells are played. Reused cells are re-checked, never replayed.
- **Pairs: 1,600 per depth.** It costs 38 min more than 800 (8 more VR60 chunk-pairs at 4.74 min), within the
  coordinator's 1.5 h.

| Pairs per depth | SE 100 / 256 | Primary chunk-pairs to play (VR60) | Minutes |
|---|---|---|---|
| 800 | 12.4 / 12.2 | 8 | 38 |
| **1,600** | **8.8 / 8.6** | **16** | **76** |

**Power** (`va_vr_rule.py power`): SE scaled from arm VF's realised 800-pair paired SEs by √(800 / n); normal
approximation; the same true difference at both depths, depths independent.

| True VR60 − VA60 at both depths | 800 pairs: P(HELPS) / P(NO HELP) / P(NOT RESOLVED) | 1,600 pairs |
|---|---|---|
| −20 | 0.00 / 0.96 / 0.04 | 0.00 / 1.00 / 0.00 |
| 0 | 0.00 / 0.47 / 0.53 | 0.00 / 0.87 / 0.13 |
| +10 | 0.02 / 0.14 / 0.85 | 0.04 / 0.40 / 0.56 |
| +15 | 0.05 / 0.05 / 0.89 | 0.17 / 0.17 / 0.67 |
| +20 | 0.14 / 0.02 / 0.85 | 0.40 / 0.04 / 0.56 |
| +30 | 0.47 / 0.00 / 0.53 | 0.87 / 0.00 / 0.13 |
| +40 | 0.81 / 0.00 / 0.19 | 0.99 / 0.00 / 0.01 |

## Rule (pre-committed, mechanical): VR60 − VA60 through Stockfish, both depths co-primary

1,600 pairs per depth, at equal generations (ten each from VA50). The first word that holds (arm VF's thresholds):

| Word | Condition | Consequence (registered) |
|---|---|---|
| **UNREAD** | a depth has no rung with both nets in band over all 1,600 pairs | nothing changes; the coordinator decides |
| **HELPS** | LB95 > 0 at **both** depths | `--fast-value-rows` with `--batch-size 2048` joins the scratch base recipe (both, as tested); later arms fork from VR60 |
| **NO HELP** | UB95 < +30 at **both** depths | both settings stay off; the value-row axis is closed for now: no second value-row arm without a new idea |
| **NOT RESOLVED** | otherwise | both settings stay off (the default); the coordinator decides between more pairs and closing the axis |
| **KILLED** (interim) | below | both settings stay off; the axis is closed for now |

- **The exact command** (the driver runs it):

  ```bash
  python3 -I <bank>/va_vr_rule.py rule <bank>/run_VRnext <bank>
  ```

`va_vr_rule.py table`:

| VR60 − VA60 at 100 [LB95, UB95] | at 256 [LB95, UB95] | word |
|---|---|---|
| [+5, +50] | [+3, +52] | HELPS |
| [−10, +35] | [+5, +52] | NOT RESOLVED |
| [−15, +28] | [−20, +27] | NO HELP |
| [−15, +28] | [−10, +33] | NOT RESOLVED |
| [−40, +5] | [−45, +2] | NO HELP |
| [+10, +60] | [−8, +40] | NOT RESOLVED |
| [+1, +29] | [+2, +28] | HELPS |

- **Why equal generations decides, not equal cost.** The switch adds no collect time. It adds train compute: VA's
  number of updates, each about 4× the rows. The coordinator asked for that to be reported as the equal-cost contrast,
  from VR's ten realised generations. The hypothesis is about data, so the deciding contrast holds the games fixed.
- **The depth prediction is reported, not decided.** The rule needs LB95 > 0 at both depths. "Larger at 256 than at
  100" is reported as (VR60 − VA60 at 256) − (VR60 − VA60 at 100) on the same pairs, with a percentile bootstrap over
  opening pairs (seed 2026121102).

## Stages, the interim

| # | Stage | |
|---|---|---|
| 1 | VA 51–67's minutes exist (exit 9 otherwise); VA55's interim cells (the fork's) checked; the ladder3 file | not replayed |
| 2 | `run_VR` built from `run_VA`'s sealed generations 0–50 (`prepare_run_VR.sh`) | CPU / disk |
| 3 | VR51 and its validity; **the memory pre-flight** (over → STOPPED, exit 13); **the collect check** and **the row check** (reported) | 1 generation |
| 4 | VR52–55; **interim** VR55 − VA55 on pairs [0, 400) of the deciding rungs | 4 generations, 8 cells |
| 5 | VR56–60; **G derived from VR's ten realised generations and sealed**; VR60's cells; the fallback where needed; every cell read re-checked; the rule; then VA<G>'s chunks 0–7 for the reported equal-cost reading | 5 generations, 32 + 0–16 cells |
| 6 | the direct VR60 − VA60 match; G re-derived and compared; every cell read re-checked; the reported-only readings | 4 blocks |

- **Interim (after VR55): equal generations, against VA55**, whose cells are the fork's. VR55 − VA55 on pairs
  [0, 400) is reported. The arm stops **KILLED** if the 95 % upper bound is below −20 at both depths. There is no early
  success.
- **Collect check (after VR51, reported).** VR51's collect `active_seconds` divided by VA 51–60's mean (362 s). Outside
  [0.85, 1.15] the rule prints a **COLLECT CAVEAT**: the "no collect cost" premise did not hold. The word stands.
- **Every sealed cell the kill, the rule or the report reads is re-checked** with `anchor_rule.check` immediately
  before each of them, this run's and the reused ones. A failure is INVALID, exit 12. (Dry run: with the re-checks
  removed, a depth-run VA60 cell with a wrong recorded net sha was read and the run finished HELPS, exit 0.)

## The equal-cost contrast (reported only; from VR's ten realised generations on #1919's basis)

- **#1919's registered cost of a generation** is simulations / R + c0, with R = 35,500 simulations per second and
  c0 = 1.95 min:
  - simulations = 100 per full-search row + 16 per fast ply, from the sealed `stats.json`;
  - c0 is "everything outside the collect", measured as VA 51–60's mean of (collect + train minutes − collect active
    minutes) = **1.951 min** (re-derived here from the sealed timelines and stats).
- **VA's cumulative cost** is #1919's table unchanged (VA 51 … g, g ≤ 67): 60: 79.9, 61: 88.0, 62: 96.2, 63: 104.6,
  64: 112.7, 65: 120.8, 66: 129.0, 67: 137.0 min.
- **VR's cost = its simulations / R + 10 × c0(VR)**:
  - **c0(VR)** is the same measured quantity for VR, with two corrections (FIX round 2): VR 51–60's mean of
    (collect + train minutes of the **successful attempt** − collect active minutes) **× that generation's collect
    simulations per second / 35,500**. The raw mean is printed beside it.
  - **Successful attempts only.** A failed attempt's minutes never enter c0(VR) or the realised cost check; the report
    lists them as "failed attempts excluded" (#1919's rule: "a failed attempt's time never enters any cost sum").
  - **A known under-count, for the reader (the delta review of `ad4100470`, finding 1; no re-stamp).** If a
    generation's collect sealed inside a failed attempt, the rerun's successful attempt is training only, yet the
    whole collect's active minutes are still subtracted. That generation's non-collect minutes can then read low or
    negative and move the reported control earlier. **Reading rule:** when "failed attempts excluded" names a
    generation, read its `noncollect_raw_per_gen` in `run_VRnext/control.json`; if it is low or negative, take c0(VR)
    over the generations without a failed attempt instead. This becomes the rule if the rule file is ever re-stamped.
    The reading is reported only; no word depends on it.
  - **Deviation from #1919, stated.** #1919 could hold c0 at VA's 1.95 because VFE's rows and updates equalled VA's.
    VR's updates equal VA's but each does about 4× the row-work, so a fixed c0 would price VR's train at VA's.
    Re-measuring c0 for VR keeps #1919's simulation count for the collect and prices the train as realised.
  - **Box drift removed without an assumption.** The non-collect minutes carry night-to-night drift, which the
    simulation count removed from the collect. The same generation's collect measures the box's speed that night: its
    simulations per second against the registered 35,500. In the bank the two moved together (the reviewer: VA 61–67's
    non-collect minutes were 11 % above VA 51–60's while its collect rate was 7 % below), so each generation's
    non-collect minutes are multiplied by its collect rate / 35,500. A count-based price for the train (rows × a per-row
    rate measured at batch 512) is not registered: nothing measures the per-row rate at batch 2,048.
  - The reading stays reported only.
- **G = the VA generation whose cumulative cost is nearest to VR's; a tie goes to the later generation.**
  - It is derived after VR60 from the ten realised generations, never as 10 × VR51. VR51's window is 2.5× VA's, not
    4×, so it would understate VR's train cost (the review's finding 4).
  - G is sealed in `run_VRnext/control.json`, then re-derived and compared before the report. A disagreement is
    INVALID, exit 12. A mutant computing G from 10 × VR51 is caught (dry runs).
- **Outside 61–67** (G ≤ 60, or VR's cost more than half of VA67's registered cost beyond VA 51–67's total) **the
  reading is not taken**. There is no stop, because it decides nothing.
- **Expected G: VA62–VA65.** VR's simulations equal VA's (about 60.4 min over ten generations). c0(VR) is expected at
  4–6 min against VA's 1.95: about 326 updates at about 4× the row-work, and a window of 4× the rows to build. That
  gives VR about 100–120 min. Above about 81 min of total c0 (c0(VR) > 8.1 min) the reading is not taken.
- **What is read:** VR60 − VA<G> on pairs [0, 800) of the rung each depth was read on. VA<G>'s chunks 0–7 come from
  the depth run (VA63, VA67), arm VFE's cells (VA<G> if VFE played it), or this run (played after the rule).
- **The realised check:** VA 51–G's realised collect + train minutes against VR 51–60's (wall clock, successful
  attempts only). Outside ±5 % the report prints a COST CAVEAT beside the reading.

## The memory pre-flight (registered; after VR51, before any deciding work)

- **Why.** GPU memory for a 2,048-row training step at the pin has not been measured, and was not measured for this
  record (CPU-only rule). The pin's trainer logs no peak memory, and the pin cannot change without a new identity
  check.
- **How it is observed, from the real step.**
  - During VR51's loop the launcher samples the GPU's `memory.used` once a second. Sampling runs from the moment
    generation 51's collect manifest is sealed until the loop exits, so it covers the training phase at batch 2048,
    first step included. The sampler (`memwatch`) also exits if the launcher dies.
  - It writes the peak, **the minimum** (FIX round 2: the trough before training starts), `memory.total`, the sample
    count and the first and last sample times to `run_VR/preflight_vr51_mem.json`.
  - The driver prints **peak, minimum and their difference**. The absolute ceiling stays the test, because a spill
    depends on the total; the difference lets the reader attribute a stop to the step or to the desktop. A file
    without the minimum is unreadable (exit 13).
  - The readiness gate guarantees the GPU starts idle, so other processes count only up to the idle ceiling.
- **The check (driver, `va_vr_rule.py preflight`).** The arm **STOPS for the coordinator (exit 13, not retryable)**
  before the collect check, VR52 or any cell if either holds:
  - the peak exceeds **0.90 × memory.total** (29,346 MiB on the 32,607-MiB card);
  - the file is missing, lacks the minimum, or holds fewer than 30 samples.
- **A deviation from the queued wording, stated.** The queued pre-flight compares against "the launcher's memory
  ceiling", but that ceiling (`memory_ceiling`) is the idle-GPU gate: the idle baseline plus a margin. Any training
  step exceeds it. The registered ceiling is therefore 0.90 × the card's memory.
- **A CUDA out-of-memory failure in any VR generation** (`CUDA out of memory` / `OutOfMemoryError` in the part of
  `run_VR/loop.log` written by that attempt) also stops the arm with exit 13. The waiter's retries would only repeat
  it.
- **The expected memory, an estimate (the reviewer's, CPU only; not a GPU measurement).** With the pin's model code
  (16.00 M parameters, this arm's architecture, bf16 autocast as the trainer uses) the tensors saved for the backward
  pass are **7.97 MiB per row** (the slope between 16 and 64 rows; 10.74 in fp32): about 16.3 GiB at 2,048 rows, or
  about 11 GiB if CUDA autocast keeps everything in bf16, so **about 14–21 GiB** for the training process with
  allocator overhead, parameters, optimizer state and the context. **Expected `memory.used` about 15–25 GiB** with the
  desktop's 1–4 GiB, against the **29.3 GiB** ceiling: 4–14 GiB of margin. A false stop from desktop use needs the
  desktop to hold about 8 GiB or more while the step is at the top of that range; ordinary use does not, a game would
  (and runs stop for games anyway). A stop there costs VR51 only.
- **Exit 13 is not resumable by design.** A rerun reads the same `preflight_vr51_mem.json` and stops again. **A new
  decision is a record amendment**, reviewed like this one: either an amended ceiling in a re-stamped rule file (new
  sha256 in the record and the readiness check), or a re-registered batch (a new arm). The coordinator's options to
  weigh there: switch on `--pack-window-rows` (host memory, not GPU), measure a step in a pause window, or close the
  arm. The choice is recorded in the verdict.

## Validity: every VR generation

After each VR generation the driver fails the run INVALID (exit 12) unless all of the following hold.

- **Arm VA's checks:**
  - the value head applied with mult 0.25 and a realised ratio of 0.25 on every update;
  - `realised_w_wdl` 0.25;
  - the tail average over every update, its record sha equal to the sealed `model_avg`;
  - the exact-once schedule with 2 presentations;
  - the train restored generation g−1's raw net, and the collect played g−1's average;
  - VA's pin, clean;
  - the loop matches name the right nets.
- **The collect's own record:**
  - settings: sims 100, fast_sims 16, full_prob 0.25, collect_procs 6, games 3840, **`fast_value_rows` on**;
  - the `SearchConfig` it built: simulations 100, fast_simulations 16, `playout_cap_fraction` 0.25;
  - `stats.json` games 3,840.
- **The consumer-side proof** listed under "The silent-ignore risk, closed"; the realised full-ply share
  `policy_rows / (games × mean plies after book)` in [0.235, 0.260] (VA: 0.246–0.249).
- **Against VA's same generation:** train settings differ in `batch_size` only (512 → 2048); collect settings differ
  in `fast_value_rows` only; `run_config.json`'s fourth change is exactly
  `{batch_size 512 → 2048, fast_value_rows false → true}`.

## Reported only (decides nothing)

- **The depth difference** (256 − 100) of VR60 − VA60, on the same pairs, with its bootstrap interval.
- **The equal-cost contrast** VR60 − VA<G> (#1919's basis, VR's ten realised generations), with the cost check.
- **The memory pre-flight's reading** (peak, minimum, difference, total, samples) and **the row check** at VR51.
- **TRAIN RATE** (FIX round 2): per VR generation, drawn rows / train wall seconds from its own train manifest
  (`drawn_rows`, `wall_seconds`), with the median of VR 51–60; a generation below **0.6 × that median** is flagged
  **TRAIN RATE FLAG**. A step that outgrows dedicated GPU memory can spill into shared system memory on this box and run
  slowly instead of failing: the out-of-memory stop does not fire, the collect caveat does not look at training, and
  the realised c0(VR) would absorb the slowdown as cost. VA 51–60's median at batch 512 is printed for scale (VA55:
  164,271 rows in 45.0 s, about 3,650 rows / s; the reviewer's figure over VA's phases is about 3,100).
- **VR60 − VA50 and VA60 − VA50**, pairs [0, 800).
- **Per-unit contrasts, a family fixed now: exactly 8.** Each arm's gain from VA50 divided by its units over
  generations 51–60, on 4 cost bases (phase-compute GPU-hours, collect + train GPU-hours, million stored rows,
  thousand optimizer updates) × 2 depths, as in arm VFE's record. Delta-method intervals; **Holm at family α 0.05
  (two-sided)**. A per-unit difference is called "resolved" only if it survives Holm. Printed intervals are labelled
  uncorrected.
- **The direct VR60 − VA60 match:** 2 × 400 games per depth at 100 and 256 sims, seeds 2026120602 / 2026120603,
  checked, pooled, and the outside − direct gap.
- **The loop's memorisation reading,** per arm and generation: the phase's train WDL loss, the held-out value NLL
  after the phase, and their gap (within an arm only; see below).
- **The compute / gate-wait split** for VR 51–60, VA 51–60 and VA 51–G.
- **Per generation for both arms:** games, rows, policy rows, value-only rows, rows by search budget, realised
  full-ply share, window rows, updates and collect seconds.

### What can and cannot be read about held-out NLL

- **The loop's held-out value NLL is not comparable across the arms.** VR's held-out set is 5 % of its collect, so
  about 75 % value-only fast positions. VA's is 5 % of a collect of full-search positions only. A lower or higher VR
  number would mix the effect with the change of population.
- **What is read instead** (after the readout, CPU only, from a scratch copy, never from the bank, with the VF
  verdict's `mech_fork.py`; the copy extends its net and set lookups to `run_VR`, marked changes only, and is stated as a copy):
  - **the like-for-like reading of the prediction:** value NLL to the game outcome of `VR60avg`, `VA60avg` and
    `VA50avg` on two common sets of full-search positions that neither arm trained on: `held15` (arm K's fixed 4,309
    generation-15 held-out rows) and `vset VA 61` (VA's generation-61 held-out rows; neither VR60 nor VA60 saw any
    generation-61 row). VR60avg − VA60avg is reported with a game-clustered bootstrap from the banked per-row arrays.
    The prediction holds if it is negative on both sets;
  - **the memorisation reading, within each arm:** each arm's generation-60 net on its own generation-60 training rows
    (`vtrain 60 N`) against its own held-out rows (`vset <arm> 60`), and the loop's per-generation train-minus-held-out
    gap printed by the report.
- **The premise's numbers** are stated under "Question, hypothesis" above. The memorisation reading is reported to
  show whether VR opens a gap VA does not have, not to confirm a premise.

## Readiness, driver, recovery

**Readiness** (`check_VR_ready.sh`, run before every stage):

- the launchers, the prepare script, the rule file, the files it imports (`va_next_rule.py`, `deq_rule.py`,
  `ladder2_rule.py`, `anchor_rule.py`, `blocks_rule.py`) and the ladder3 openings file are the registered ones;
- the loop, xmatch and ladder worktrees are at their pins, clean;
- **VA 51–67 are sealed**; the fork's `run_VAnext/rule.json` parses;
- this PR is merged; no STOP_ALL;
- **at least 40 GiB of host memory available**;
- **no other bank stage running**, by `/proc`: no live `run_*/launcher.pid` except `run_VR` / `run_x_VR_VA`, no live
  `arms_*.pid` except `arms_VR.pid`, no other process running a bank `*.sh` / `*.py`.
- It does **not** depend on arm VS10's amended run, the depth run's word or arm VFE's word.

**Exit codes:** 0 done, KILLED or STOP_ALL; 1 a stage failed (retryable); 3 not ready (retryable); 8 GPU not idle
through every retry (retryable); 9 refused input; 12 INVALID; **13 STOPPED for the coordinator, not retryable**. 13
covers the VR51 memory pre-flight over its ceiling or unreadable, and a CUDA out-of-memory failure in a VR generation.

**For the coordinator's waiter (outside the bank).** The queue is VS10 amended → arm VFE → this arm.

- Start `run_VR.sh` by absolute path once both hold:
  - **(a)** no `arms_*.pid` and no `run_*/launcher.pid` in the bank names a live process (test `/proc/<pid>`, not the
    file's existence);
  - **(b)** arm VFE has ended: `arms.log` has a line containing `VFE: finished:`, `VFE: STOPPED` or `VFE: INVALID`,
    **or** VFE's waiter process has exited (on VFE's 0, 9, 12 or 13, or when its bounded retries end). So this arm
    cannot stall behind an unclean VFE end. A VFE stop for the coordinator (13) does not hold this arm: the two arms
    are independent.
- Retry on rc 1, 3 or 8, bounded (8 attempts, 10 min apart). Stop on 0, 9, 12 or 13.
- Use a script file outside the bank, started by its absolute path. Do not run it with its working directory in the
  bank while carrying a bare `*.sh` / `*.py` argument: the readiness check resolves such an argument against the bank
  and reports a live bank script (a waiter lost one retry to this on 2026-12-11).
- The driver's lines start `VR:` in `arms.log`; its terminal line is `VR: finished: …` (or `VR: INVALID …`). Pid file
  `arms_VR.pid`; launcher output `launch_VR.out`; outputs in `run_VRnext/`, `run_VR/`, `run_x_VR_VA/`.

**Recovery.** No live-deployment change; everything is in the bank. A rerun after rc 1 / 3 / 8 resumes. It replays only
an unfinished cell, skips sealed generations and direct blocks, and re-derives G (after VR60). If a training phase runs
out of host memory, `--pack-window-rows` may be switched on mid-run (unpinned, byte-identical batches): a coordinator
decision, recorded in the verdict. GPU memory: see the pre-flight (exit 13; not resumable, a new decision is a record
amendment).

## Cost (from arm VA's realised timings)

| Stage | Estimate |
|---|---|
| Prepare `run_VR` (lean copy, about 1.3 GB) | about 1 min, CPU / disk |
| VR 51–60: collect about 6.1 min a generation (unchanged); train VA's number of updates at about 4× the rows each, plus a window of 4× the rows to build; collect + train about 10–12 min a generation; loop matches as VA's (VA phase compute 2.53 h for ten generations, of which collect + train 1.33 h); plus gate waits | **≈ 3.4–3.7 h** |
| Interim cells (4 chunk-pairs) | ≈ 20 min |
| Primary cells: VR60 16 chunk-pairs × 4.74 min | **≈ 76 min** |
| Reported equal-cost cells: VA<G> 8 chunk-pairs (0 if already sealed or G out of range) | ≤ 38 min |
| Direct match and report | ≈ 25 min |
| **Total** | **≈ 6.0–6.4 h** |
| If a fallback rung is needed at 256 sims (VR60 + VA60, 16 chunks each at 2.80) | + up to ≈ 90 min |

**Disk: about 13–14 GB in all.**

- The lean copy is 1.34 GB, measured on run_VA by arm VFE's record. The first registration copied generations 0–49
  whole, 23 GB, as `run_VF` did; the review counted 35–40 GB for that design.
- Each generation adds about 1.1–1.2 GB: about 4× VA's collect rows (VA55's collect is 0.20 GB) and the train outputs
  (VA55's 0.30 GB).
- Free space on the bank's disk was 123 GB on 2026-12-11; arm VFE's run needs about 6.5 GB.

**Host memory:** the training window is about 17–19 GiB at peak. **GPU memory:** not measured; the reviewer's CPU
estimate is about 15–25 GiB of `memory.used` against the 29.3 GiB ceiling (see the pre-flight).

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; not installed; none launched)

| New file | Copied from | sha256 |
|---|---|---|
| `run_VR.sh` | `run_VFE.sh` (`f15151b5…`, arm VFE's first registration) | `031bbcf6f22753dcdf1a8666bde168c487dde0c6f7c0be7c4ba85bd02bd71a96` |
| `check_VR_ready.sh` (`REC_PR=1920`) | `check_VFE_ready.sh` (`90fb04a1…`) | `0e40abedf8f81fe4b1653619123670d50d5f000cafe415878087379708d4dbe0` |
| `va_vr_rule.py` | `va_vfe_rule.py` (`42382986…`); imports `va_next_rule.py` and `deq_rule.py` (both unchanged) | `8a0c1dcc3e7ae8a95eb62fd2916c46a9c0ac3de472809b9ce06a4d47969020e6` |
| `launch_scratch_VR.sh` | `launch_scratch_VF.sh` (`c1b6befd…`) | `ff2367453028a10ced130a293c4963b0708b71c54f845a3f6edf27d089b87089` |
| `prepare_run_VR.sh` | `prepare_run_VFE.sh` (lean, FIX round 1 of #1919, `56d0849d…`) | `8d603112848e05894629f2ff65fe394594b74b2c86d6792508fcec2614b28278` |

Re-stamped for FIX round 2: `run_VR.sh`, `check_VR_ready.sh`, `va_vr_rule.py` and `launch_scratch_VR.sh` changed
(previous version `e6e3e910…`, `e8a80706…`, `028166df…`, `27157368…`); `prepare_run_VR.sh` is unchanged.

- **`launch_scratch_VR.sh`**: a VR block (VA's settings plus `FAST_VALUE_ROWS=1`, which appends `--fast-value-rows` to
  the collect flags, and `BATCH=2048`, which the trainer flags carry as `--batch-size 2048`) and VR refusals:
  - the loop refuses unless SIMS 100, FAST_SIMS 16, FULL_PROB 0.25, COLLECT_PROCS 6, GAMES 3840, FAST_VALUE_ROWS 1 and
    BATCH 2048, and unless `run_VR` was built by `prepare_run_VR.sh`;
  - any other arm with `FAST_VALUE_ROWS` set or BATCH ≠ 512 is refused;
  - VR's generation 51 runs `memwatch`, the pre-flight's sampler (above; FIX round 2: it also writes the minimum);
  - the VF block is kept as copied.
- **`prepare_run_VR.sh`**: arm VFE's lean prepare (generation 50 whole; generations 0–49 without weights or row
  stores, except the two weight files the launcher's matches play) with the destination `run_VFE` → `run_VR`. Its header
  records why VR's two settings add no read of an earlier generation (code reading at the pin).
- **`run_VR.sh`**: arm VFE's gate, retry, cell runner, cell check, re-check, resume units and xmatch call, plus:
  - VR's validity (both settings' consumer-side proof);
  - the VR51 memory pre-flight and the out-of-memory stop (exit 13; FIX round 2: its stop line names the
    amendment route);
  - the row check;
  - the equal-cost generation, derived after VR60 and reported, with no stop;
  - the primary contrast VR60 − VA60, and the direct match against VA60.
- **`va_vr_rule.py`**: arm VFE's rule file with the arms, the contrast, the word source (VR60 − VA60), plus:
  - the equal-cost reading on #1919's basis over VR's realised generations;
  - the pre-flight check (FIX round 2: peak, minimum and difference; a file without the minimum is unreadable) and
    the collect check;
  - FIX round 2: c0(VR) from successful attempts only, each scaled by its collect rate / 35,500 (raw mean printed),
    the realised cost check on successful attempts, and the reported TRAIN RATE flag (`train-rate`);
  - the row check, the depth-difference bootstrap and the memorisation reading.
- The readiness check also pins these unchanged files: `launch_scratch_VA.sh` `3c798d1b…`, `va_next_rule.py`
  `d9f4ac07…`, `deq_rule.py` `901268c3…`, `ladder2_rule.py` `50f62394…`, `anchor_rule.py` `e0eb86a7…`,
  `blocks_rule.py` `52f2ba61…`, `openings_ladder3/ladder3_2400.jsonl` `88f57a51…`.

## Dry runs (CPU only, ≤ 2 cores, nice 19; stub banks; the real driver and rule file)

Rerun in full for FIX round 1 and again for FIX round 2.

- **Real:** `run_VR.sh`, `va_vr_rule.py`, `va_next_rule.py`, `deq_rule.py`, `anchor_rule.check`, `blocks_rule.py`;
  **the real `run_VA/timeline.txt`**; the real openings files; VA 51–67's real rows, plies, collect seconds, and their
  real trainer drawn rows, updates, presentation histograms, held-out counts and losses.
- **Stubbed:**
  - the VR loop: fake generations whose collect settings are VA's same generation with the switch on; policy rows are
    VA's same generation's, value-only rows 3.05× those; train settings are VA's with `batch_size` 2048; trainer
    records follow the window arithmetic at 2,048 rows a step (FIX round 2: with `wall_seconds` at 3,000 rows / s); the
    launcher's pre-flight file at VR51 (FIX round 2: with a minimum); a timeline with collect + train = collect active
    minutes + a non-collect knob, optionally preceded by a failed attempt;
  - the prepare script (a plain copy), the matches (seeded games from fixed win probabilities), readiness, and the
    depth run's cells.
- The stub's VA train manifests gained `batch_size` 512, which every real VA manifest carries (checked: VA51, 60, 67).
  The stub rule file is the registered one unchanged.

| Scenario | Result |
|---|---|
| Everything in place (non-collect minutes 3.8 at VR51, 5.3 after) | updates 202 at VR51 (0.627× VA51's), 326 at VR56 (1.012×); rows `{'100': 85793, '16': 261669}`; drawn ×2.51 at VR51 and ×4.05 after; pre-flight peak 21,500, minimum 1,800, difference 19,700 of 32,607 MiB, within; row check printed; interim CONTINUE; VA60's 1,600 pairs reused, VR60's 16 chunks played; **HELPS** (stub fixtures); equal-cost after VR60: 60.4 + 10 × 5.02 (scaled by each generation's collect rate; raw mean 5.15; no failed attempt) = 110.5 min → **VA64** (112.7), sealed, then agreeing before the report; its chunks 0–7 played after the rule; train rate median 3,000 rows / s, no generation flagged; every reported reading printed; exit 0 |
| A failed 6-minute attempt before VR55's successful one | c0(VR) unchanged (5.02; raw 5.15), "failed attempts excluded: VR55 6.0 min"; VA64 |
| The pre-flight file without its minimum / with a minimum of 20,000 MiB | **STOPPED, exit 13** (unreadable; the stop line names the amendment route) / within, difference 1,500 MiB printed |
| VR55's train at 0.5× / 0.7× the median rows per second | **TRAIN RATE FLAG at VR55** (1,500 < 1,800) / no generation flagged (2,100); HELPS either way |
| Train settings at batch 512 (no batch change at all) | **INVALID, exit 12** at VR51 (run_config change and train settings) |
| Train settings 512 while the change and the steps say 2048 (the train check isolated) | **INVALID, exit 12** at VR51, by the train-settings check only |
| Settings 2048 but the trainer stepped by 512 rows (accepted, then ignored) | **INVALID, exit 12** (updates ≠ ceil(drawn / 2048)) |
| `run_config.json` change without `batch_size` / a second train setting (lr) differing from VA's | **INVALID, exit 12** (each) |
| The switch recorded on but no value-only rows / collect settings record it off / b / a 2.5 / five rows of g−1 presented three times / updates off by 5 / held-out policy share 0.5 | **INVALID, exit 12** (each, at VR51) |
| Pre-flight peak 30,000 MiB / the file missing / 10 samples | **STOPPED, exit 13** after VR51; VR52 not started (each); the stop line says a rerun stops again and names the amendment route |
| A CUDA out-of-memory failure at VR51 / at VR53 | **STOPPED, exit 13** (each), not the retryable exit 1 |
| Arm VFE's VA64 cells sealed | equal-cost VA64, all reused, none played |
| Non-collect 9 min a generation / 1.95 min | equal-cost reading not taken ("beyond VA67" / "nearest VA60"); no stop; HELPS; exit 0 |
| VR51 collect 500 s | **COLLECT CAVEAT** beside the word; G unchanged (VA64) |
| VR 52–60 collect 480 s (simulations unchanged, the stub's non-collect minutes held at 5.3) | the scaling reads the box as slow (collect rate about 26.8 k / s), so c0(VR) 3.97 (raw 5.15) → G = **VA62** (96.2; 100.1 min); **COST CAVEAT** (VA / VR 0.764). A real slow night would slow the non-collect minutes too; the stub isolates the scaling |
| VR55 far below VA55 | **KILLED**, generations 56–60 not run |
| VR60 at 0.85 on e2050 | read on the fallback e2200; VR60 and VA60 play its 16 chunks |
| VR60 level with VA60 at 256 only / at both | **NOT RESOLVED** / **NO HELP** |
| A pre-seeded control.json naming VA65 | **INVALID, exit 12** after VR60, before any VR60 cell |
| A depth-run VA60 cell with a wrong recorded net sha | **INVALID, exit 12**, before the interim |
| Loop failure at VR53 | exit 1 (retryable) |

All 34 scenario runs pass (23.3 min wall on 2 cores; base and the cost-caveat row rerun after an expectation update
for the "(successful attempts)" wording and the scaled G). The filled driver reran the base scenario: PASS.

**Mutants, all caught** (each turns its scenario's expectation into a failure; 27 in total):

- **rule (15):**
  - HELPS at either depth;
  - every cell checked against ladder2's sha;
  - the depth run's VA60 cells not reused (replayed);
  - arm VFE's cells not reused;
  - the 61–67 range widened;
  - the collect-check band widened;
  - the kill threshold disabled;
  - the band test over 800 pairs;
  - new in this round:
    - G from 10 × VR51's registered cost (the review's finding 4): 98.0 min → VA62 instead of VA64;
    - #1919's c0 taken literally for VR (1.95 min): VA60, the reading not taken;
    - the pre-flight ceiling 0.95 instead of 0.90;
    - the sample floor 5 instead of 30;
  - new in FIX round 2:
    - **a failed attempt counted** (the depth run's every-attempt parser in c0(VR)): the failed-attempt scenario's
      c0 line changes;
    - **the scaling dropped** (the raw mean as c0(VR)): the base scenario's c0 line changes (5.15 instead of 5.02);
    - **the flag threshold** 0.3 instead of 0.6: the 0.5× generation is not flagged.
- **driver (11):**
  - every cell re-check removed: the wrong-sha VA60 cell is read, HELPS, exit 0;
  - the b / a check removed;
  - the exactly-two-views check removed;
  - the updates check removed;
  - both switch-setting checks removed;
  - new in this round:
    - updates checked against ceil(drawn / 512): the base scenario turns INVALID;
    - the train-settings check reduced to the batch values (a second differing setting passes);
    - the train-settings check accepting no batch change;
    - the `run_config.json` check accepting a change without `batch_size`;
    - the pre-flight's exit ignored (the 30,000-MiB peak runs on);
    - the out-of-memory detection removed (exit 1 instead of 13).

**The pre-flight sampler** (`memwatch`, extracted verbatim from the launcher, with a fake `nvidia-smi` on PATH):

- no sample is taken before the seal file exists;
- it samples with `--query-gpu=memory.used,memory.total --format=csv,noheader,nounits` and records the peak, the total
  and the count when the stop file appears;
- with its parent killed and no stop file, it still ends and writes its file, leaving no orphan;
- FIX round 2 (`mwtest/t3.sh`, the launcher's own function extracted by `sed`, then the rule's `preflight` reading
  its output from a temporary bank): 33 samples rising from 1,500 to 17,500 MiB → the file records minimum 1,500 and
  peak 17,500, and the rule prints "minimum 1500 MiB, difference 16000 MiB", rc 0;
- **mutant: the minimum not written** (the launcher's `printf` without `min_used_mib`): the rule reads the file as
  unreadable (rc 2, exit 13 in the driver): caught.

**The launcher** (a copy with the bank path pointed at a scratch directory, stopped right after its refusals; nothing
started; no gate, git or GPU call reached):

- ARM=VR carries `--fast-value-rows` and `--batch-size 2048`; ARM=VA carries neither (`--batch-size 512`);
- ARM=VR with BATCH 512 is refused ("arm VR needs BATCH 2048");
- ARM=VA with BATCH 2048 is refused ("BATCH 2048 is arm VR's only");
- a `run_VR` not built by the prepare script is refused.

**The real prepare script** on a synthetic run_VA (generations 0–50, manifests sealing `sha256_tree` digests), all
with exit codes:

- `CHECK_SOURCE_ONLY=1` passes, exit 0 (319 sealed outputs);
- the copy passes, exit 0: 205 outputs checked, 163 omitted ones listed in `omitted_outputs.json`, the provenance
  naming this record; generation 30's train keeps manifest, metrics and `presented.npz` only; generation 1 keeps
  `model.pt`, generation 46 `model_avg.pt`;
- an existing destination is refused, exit 1;
- a source `games.jsonl` edited after sealing is refused, exit 1 (the copy kept as `run_VR.partial`).

**The real readiness check** (filled with this record's hashes, FIX round 2's re-stamped files, on a stub bank with the
real pinned files and a faked merge test), 22 cases, each as expected:

- **READY:** everything in place with no VS2, DEQ or VFE line in `arms.log` at all (independence); 40 GiB available;
  a live `arms_VR.pid`, `run_VR/launcher.pid` or `run_x_VR_VA/launcher.pid` (its own).
- **NOT READY**, naming the cause:
  - a live `arms_DEQ.pid`, `arms_VS2.pid`, `arms_VFE.pid` or `run_VA/launcher.pid`;
  - a live process running a bank script;
  - VA64 unsealed;
  - an edited `deq_rule.py`, `va_vr_rule.py`, `launch_scratch_VR.sh`, `prepare_run_VR.sh` or ladder3 openings file;
  - no `run_VAnext/rule.json`;
  - 39 GiB available;
  - the PR unmerged; an unfilled PR number; STOP_ALL.

**Not dry-run:**

- the real loop at batch 2048: its GPU memory is the pre-flight's job;
- the real prepare script against the real bank: it would write into the bank while bank stages are live;
- any bank script while bank stages were live.

## Confounds and limits

- **A two-setting arm.** `--batch-size 2048` exists only to hold VA's optimizer steps per generation, policy rows per
  batch, tail-average length, snapshot position and weight decay per generation. What still differs, and the word
  cannot separate:
  - the value rows per step (about 4×, the treatment);
  - the gradient noise of the WDL term (averaged over 2,048 rows at the same LR);
  - VR51's step count (about 202 against 322: its window holds VA50's rows, which have no value-only rows);
  - the train compute per generation (priced by the reported equal-cost contrast).

  A HELPS adopts both settings, as tested.
- **The premise was withdrawn before the run.** The arm tests a weaker hypothesis with a low prior for HELPS (see
  "Question, hypothesis").
- **Correlated rows.** The new rows are neighbours of rows already stored, from the same games, with the same outcome
  label.
- **VR51's window** includes VA50's rows, which have no value-only rows.
- **The held-out value NLL** changes population (see above) and is not compared across arms.
- **Cells from different sessions.** VA60's cells are the fork's (0–7) and the depth run's (8–15); VR60's are this
  run's.
- **One trajectory and one seed per arm.**
