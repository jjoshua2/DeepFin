# 2026-12-11: RL — arm VR: fast-ply value rows (`--fast-value-rows`) from VA50, against VA60 at equal generations (registered; not launched)

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator starts the driver after this PR is
merged and its files are installed. The driver refuses while any other bank stage or driver is running. It does not
depend on the outcome of arm VS10's amended run, the depth run or arm VFE
([record](2026-12-11-rl-scratch-gumbel-arm-vfe-equal-rows.md)); it is queued after them.

**What this decides.** This is a **recipe** question: whether arm VA's loop should keep its fast-move positions as
value-only training rows. It is **not a strength claim** for either line.

## Question, hypothesis, prediction, risk

- **Question.** From VA50, does keeping every fast-move position as a value-only row beat arm VA at equal
  generations, through Stockfish at both depths?
- **Hypothesis (the owner's).** The value head memorises its games. The fast positions, about three quarters of the
  plies, give about 3× the value rows at no collect cost.
- **Prediction.** VR60 − VA60 > 0, with the larger gain at 256 sims than at 100; held-out value NLL improves (see
  "What can and cannot be read about held-out NLL" below).
- **Risk.** The new rows come from the same games as the existing ones, a few plies apart, with the same outcome
  label. Correlated rows can deepen the memorisation instead of curing it.
- **Arm VR** is VA50 continued for ten generations, VR51–60, with arm VA's settings, pin (`5bc99931f`), trainer
  recipe and averaging exactly, **plus the collect's `--fast-value-rows`**. Full-search share 0.25, 3,840 games, 100
  full-search simulations, 16 fast, `c_scale` 1.0, 6 × 128 collect processes, value-head LR ×0.25, `w_wdl` 0.25, the
  tail average and `snapshot_updates` 125 are unchanged.

## What the switch does (read from the code at the pin `5bc99931f` and at main `d70e359`)

- **It exists at the pin**, so identity rules A1 / A2 do not apply. `scripts/simple_rl_loop.py` defines
  `--fast-value-rows` (pin line 748, main line 825). It becomes `CollectSettings.fast_value_rows`, then
  `GameConfig.record_fast_ply_value` (`chess_anti_engine/simple_rl/collect.py`, pin line 177, main line 223). Its only
  consumer is `finalize.py` (pin line 1008, main line 1011). The C search path VA's collect runs honours it: the row
  decision is in Python finalisation, after the search.
- **It is a pinned setting.** The loop refuses a change to it on a pinned run unless `--allow-config-change` is given,
  and then records it in `run_config.json` `changes`. The launcher sets `ALLOW_CHANGE=1` for VR's first generation, as
  every earlier fork did. The driver requires the fourth recorded change to be exactly
  `{fast_value_rows: false → true}`.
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
- **The window, updates and batch composition.**
  - The trainer presents every stored row exactly twice over a two-generation window, as in VA (exact-once schedule,
    `presentations 2`, batch 512, no gradient accumulation; the loop refuses `--accum-steps > 1` with this switch).
  - Rows per generation go from about 86k to about 346k (≈ 86k policy + ≈ 260k value-only, b / a ≈ 3.05; VA's
    realised full-ply share is 0.246, not 0.25, because some full-ply rows are subsampled).
  - **Updates per generation go from about 320 to about 1,300**: `updates = ceil(drawn rows / 512)`, and drawn rows
    are the previous generation's trainable rows plus this generation's. VR51 is the exception, with about 2.5× VA's
    (its window still holds VA50's rows).
  - **A 512-row batch holds about 128 policy rows.** The policy term's denominator drops about 4×, and the policy head
    takes about 4× as many optimizer steps at the same LR, each from about 128 rows. Each policy row is still
    presented twice.
  - The tail average runs over about 4× as many updates, and `snapshot_updates` 125 lands at about 10 % of the phase
    instead of about 40 %.
  - The training window is about 17–19 GiB unpacked, against VA's 4.3 GiB. `--pack-window-rows` (an unpinned flag
    whose served batches are byte-identical, the loop's out-of-memory recovery) stays **off**, as in VA. The readiness
    check requires 40 GiB of host memory available.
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
    `updates = ceil(drawn / 512)`;
  - the held-out set's policy rows are 20–30 % of its rows;
  - generation g−1's trainable rows are VA50's at VR51 and 3.4–4.6× VA's from VR52.

  `prepare_run_VR.sh` copies only VA's sealed generations 0–50, so no collect sealed without the switch can be reused
  as VR51's.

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
| **HELPS** | LB95 > 0 at **both** depths | `--fast-value-rows` joins the scratch base recipe; later arms fork from VR60 |
| **NO HELP** | UB95 < +30 at **both** depths | the switch stays off; the value-row axis is closed for now: no second value-row arm without a new idea |
| **NOT RESOLVED** | otherwise | the switch stays off (the default); the coordinator decides between more pairs and closing the axis |
| **KILLED** (interim) | below | the switch stays off; the axis is closed for now |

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

- **Why equal generations decides, not equal cost.** The switch adds no collect time. It adds train time (about 4×
  the updates), which the coordinator asked to be reported as the equal-cost contrast, measured at VR51. The
  hypothesis is about data, so the deciding contrast holds the games fixed.
- **The depth prediction is reported, not decided.** The rule needs LB95 > 0 at both depths. "Larger at 256 than at
  100" is reported as (VR60 − VA60 at 256) − (VR60 − VA60 at 100) on the same pairs, with a percentile bootstrap over
  opening pairs (seed 2026121102).

## Stages, the interim

| # | Stage | |
|---|---|---|
| 1 | VA 51–67's minutes exist (exit 9 otherwise); VA55's interim cells (the fork's) checked; the ladder3 file | not replayed |
| 2 | `run_VR` built from `run_VA`'s sealed generations 0–50 (`prepare_run_VR.sh`) | CPU / disk |
| 3 | VR51 and its validity; **the collect check** (reported); **the equal-cost generation G** (reported) | 1 generation |
| 4 | VR52–55; **interim** VR55 − VA55 on pairs [0, 400) of the deciding rungs | 4 generations, 8 cells |
| 5 | VR56–60; G re-derived; VR60's cells; the fallback where needed; every cell read re-checked; the rule; then VA<G>'s chunks 0–7 for the reported equal-cost reading | 5 generations, 32 + 0–16 cells |
| 6 | the direct VR60 − VA60 match; every cell read re-checked; the reported-only readings | 4 blocks |

- **Interim (after VR55): equal generations, against VA55**, whose cells are the fork's. VR55 − VA55 on pairs
  [0, 400) is reported. The arm stops **KILLED** if the 95 % upper bound is below −20 at both depths. There is no early
  success.
- **Collect check (after VR51, reported).** VR51's collect `active_seconds` divided by VA 51–60's mean (362 s). Outside
  [0.85, 1.15] the rule prints a **COLLECT CAVEAT**: the "no collect cost" premise did not hold. The word stands.
- **Every sealed cell the kill, the rule or the report reads is re-checked** with `anchor_rule.check` immediately
  before each of them, this run's and the reused ones. A failure is INVALID, exit 12. (Dry run: with the re-checks
  removed, a depth-run VA60 cell with a wrong recorded net sha was read and the run finished HELPS, exit 0.)

## The equal-cost contrast (reported only; measured at VR51)

- **G = the VA generation 51–67 whose cumulative collect + train minutes from VA50** (run_VA's timeline, parsed by
  `deq_rule.gen_minutes`) **are nearest to 10 × VR51's**. A tie goes to the later generation. This is arm VFE's rule,
  with VR51 in place of VFE51.
- It is fixed after VR51 in `run_VRnext/control.json` and re-derived and compared at every later use. A
  disagreement is INVALID, exit 12.
- **Outside 61–67** (G ≤ 60, or the cost more than half a generation beyond VA67) **the reading is not taken**. There
  is no stop, because it decides nothing.
- **Expected G: VA64 or VA65.** VR51 is expected at about 6.1 min of collect plus about 4–6 min of train and start-up,
  so 10–12 min; 10 × that is 100–120 min against VA's cumulative 99.1 (62), 107.7 (63), 116.0 (64), 124.6 (65). Above
  about 14.2 min per generation the reading is not taken.
- **What is read:** VR60 − VA<G> on pairs [0, 800) of the rung each depth was read on. VA<G>'s chunks 0–7 come from the
  depth run (VA63, VA67), arm VFE's cells (VA<G> if VFE played it), or this run (played after the rule).
- **The realised check:** VA 51–G's realised collect + train minutes against VR 51–60's. Outside ±5 % the report prints
  a COST CAVEAT beside the reading.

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
- **Against VA's same generation:** train settings identical; collect settings differ in `fast_value_rows` only;
  `run_config.json`'s fourth change is exactly `{fast_value_rows false → true}`.

## Reported only (decides nothing)

- **The depth difference** (256 − 100) of VR60 − VA60, on the same pairs, with its bootstrap interval.
- **The equal-cost contrast** VR60 − VA<G>, with the cost check.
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
- **An observation from the existing data, stated before the run.** Under VA's value settings the memorisation gap is
  already small. In VA 51–60, train WDL loss minus held-out value NLL ranges from about −0.08 to +0.16. Arm P/M's
  0.17-against-0.7–1.6 gap was before arm V's value-head LR ×0.25 and `w_wdl` 0.25. The hypothesis's premise may
  already be largely addressed; that favours NO HELP or NOT RESOLVED.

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
through every retry (retryable); 9 refused input; 12 INVALID. There is no exit 13: nothing in this arm stops for the
coordinator before the rule.

**For the coordinator's waiter (outside the bank).** The queue is VS10 amended → arm VFE → this arm.

- Start `run_VR.sh` by absolute path once both hold:
  - **(a)** no `arms_*.pid` and no `run_*/launcher.pid` in the bank names a live process (test `/proc/<pid>`, not the
    file's existence);
  - **(b)** arm VFE has ended: `arms.log` has a line containing `VFE: finished:`, `VFE: STOPPED` or `VFE: INVALID`,
    **or** VFE's waiter process has exited (on VFE's 0, 9, 12 or 13, or when its bounded retries end). So this arm
    cannot stall behind an unclean VFE end. A VFE stop for the coordinator (13) does not hold this arm: the two arms
    are independent.
- Retry on rc 1, 3 or 8, bounded (8 attempts, 10 min apart). Stop on 0, 9 or 12.
- Use a script file outside the bank, started by its absolute path.
- The driver's lines start `VR:` in `arms.log`; its terminal line is `VR: finished: …` (or `VR: INVALID …`). Pid file
  `arms_VR.pid`; launcher output `launch_VR.out`; outputs in `run_VRnext/`, `run_VR/`, `run_x_VR_VA/`.

**Recovery.** No live-deployment change; everything is in the bank. A rerun after rc 1 / 3 / 8 resumes. It replays only
an unfinished cell, skips sealed generations and direct blocks, and re-derives G. If a training phase runs out of host
memory, `--pack-window-rows` may be switched on mid-run (unpinned, byte-identical batches): a coordinator decision,
recorded in the verdict.

## Cost (from arm VA's realised timings)

| Stage | Estimate |
|---|---|
| Prepare `run_VR` | about 6 min, CPU / disk |
| VR 51–60: collect about 6.1 min a generation (unchanged); train about 4× VA's updates (VA: about 320 at 7 updates/s, about 46 s), window building about 4×; collect + train about 10–12 min a generation; loop matches as VA's (VA phase compute 2.53 h for ten generations, of which collect + train 1.33 h); plus gate waits | **≈ 3.4–3.7 h** |
| Interim cells (4 chunk-pairs) | ≈ 20 min |
| Primary cells: VR60 16 chunk-pairs × 4.74 min | **≈ 76 min** |
| Reported equal-cost cells: VA<G> 8 chunk-pairs (0 if already sealed or G out of range) | ≤ 38 min |
| Direct match and report | ≈ 25 min |
| **Total** | **≈ 6.0–6.4 h** |
| If a fallback rung is needed at 256 sims (VR60 + VA60, 16 chunks each at 2.80) | + up to ≈ 90 min |
| With 800 pairs instead of 1,600 | − 38 min |

Disk: about 1.2 GB per generation (4× VA's collect rows and presentation records), about 12 GB in all. Host memory:
the training window is about 17–19 GiB at peak.

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; not installed; none launched)

| New file | Copied from | sha256 |
|---|---|---|
| `run_VR.sh` | `run_VFE.sh` (`f15151b5…`, arm VFE's record) | `0cf97dc9d12c77883b779168a4f351c329e0ff2ec0af3fce6ebfd270e433507f` |
| `check_VR_ready.sh` (`REC_PR=1920`) | `check_VFE_ready.sh` (`90fb04a1…`) | `acc05f28ff4193d0073cff71c1544987202c061bd81ab0ffa63efcfac986c23c` |
| `va_vr_rule.py` | `va_vfe_rule.py` (`42382986…`); imports `va_next_rule.py` and `deq_rule.py` (both unchanged) | `1c4d148058d5ca0a698dd1e65a65ea6711cbaa31439953445562a018c1f37dd3` |
| `launch_scratch_VR.sh` | `launch_scratch_VF.sh` (`c1b6befd…`) | `c2daea4fbab3f7b1ba263e4802a63c896994e9689d0b89316fb60bb387dab8f7` |
| `prepare_run_VR.sh` | `prepare_run_VF.sh` (`a6c28068…`) | `2eae3d3ac2d38d84a989ccda252a0f184497de8ec344caa80d990c1ce954b93c` |

- **`launch_scratch_VR.sh`**: a VR block (VA's settings plus `FAST_VALUE_ROWS=1`, which appends `--fast-value-rows` to
  the collect flags) and VR refusals. The loop refuses unless SIMS 100, FAST_SIMS 16, FULL_PROB 0.25, COLLECT_PROCS 6,
  GAMES 3840 and FAST_VALUE_ROWS 1, and unless `run_VR` was built by `prepare_run_VR.sh`. Any other arm with
  `FAST_VALUE_ROWS` set is refused. The VF block is kept as copied.
- **`prepare_run_VR.sh`**: the destination `run_VF` → `run_VR` and messages only.
- **`run_VR.sh`**: arm VFE's gate, retry, cell runner, cell check, re-check, resume units and xmatch call. It adds VR's
  validity (the switch's consumer-side proof); the equal-cost generation is reported, with no stop; the primary
  contrast is VR60 − VA60; the direct match is against VA60.
- **`va_vr_rule.py`**: arm VFE's rule file with the arms, the contrast, the word source (VR60 − VA60), the reported
  equal-cost reading, the collect check, the depth-difference bootstrap and the memorisation reading.
- The readiness check also pins these unchanged files: `launch_scratch_VA.sh` `3c798d1b…`, `va_next_rule.py`
  `d9f4ac07…`, `deq_rule.py` `901268c3…`, `ladder2_rule.py` `50f62394…`, `anchor_rule.py` `e0eb86a7…`,
  `blocks_rule.py` `52f2ba61…`, `openings_ladder3/ladder3_2400.jsonl` `88f57a51…`.

## Dry runs (CPU only, ≤ 2 cores, nice 19; stub banks; the real driver and rule file)

- **Real:** `run_VR.sh`, `va_vr_rule.py`, `va_next_rule.py`, `deq_rule.py`, `anchor_rule.check`, `blocks_rule.py`;
  **the real `run_VA/timeline.txt`**; the real openings files; VA 51–67's real rows, plies, collect seconds, and their
  real trainer drawn rows, updates, presentation histograms, held-out counts and losses.
- **Stubbed:** the VR loop (fake generations: collect settings VA's same generation with the switch on; policy rows
  VA's same generation's, value-only rows 3.05× those; trainer records built from the window arithmetic); the prepare
  script (a plain copy); the matches (seeded games from fixed win probabilities); readiness; the depth run's cells.
  The stub rule file is the registered one unchanged.

| Scenario | Result |
|---|---|
| Everything in place (VR51 13.2 min) | rows `{'100': 85793, '16': 261669}`, drawn ×2.51 at VR51 and ×4.05 after; interim CONTINUE; VA60's 1,600 pairs reused, VR60's 16 chunks played; **HELPS** (stub fixtures); equal-cost **VA66** (133.6 min), its chunks 0–7 played after the rule; every reported reading printed; exit 0 |
| The switch recorded on but no value-only rows | **INVALID, exit 12** at VR51 (rows by search budget) |
| Collect settings record the switch off | **INVALID, exit 12** at VR51 |
| b / a 2.5 (only the ratio check fails) | **INVALID, exit 12** |
| Five rows of g−1 presented three times | **INVALID, exit 12** |
| Updates ≠ ceil(drawn / 512) | **INVALID, exit 12** |
| Held-out policy share 0.5 | **INVALID, exit 12** |
| VR51 11.2 min / with arm VFE's VA64 cells sealed | equal-cost **VA64**: chunks 0–7 played / all reused, none played |
| VR51 15.0 / 7.5 min | equal-cost reading not taken ("beyond VA67" / "nearest VA59"); no stop; HELPS; exit 0 |
| VR51 collect 500 s | **COLLECT CAVEAT** beside the word |
| VR 52–60 at 16 min | **COST CAVEAT** beside the equal-cost reading |
| VR55 far below VA55 | **KILLED**, generations 56–60 not run |
| VR60 at 0.85 on e2050 | read on the fallback e2200; VR60 and VA60 play its 16 chunks |
| VR60 level with VA60 at 256 only / at both | **NOT RESOLVED** / **NO HELP** |
| A pre-seeded control.json naming VA65 | **INVALID, exit 12** |
| A depth-run VA60 cell with a wrong recorded net sha | **INVALID, exit 12**, before the interim |
| Loop failure at VR53 | exit 1 (retryable) |
| Rerun after completion | exit 0; no prepare, no cell replayed, direct blocks skipped |

**Mutants, all caught** (each turns its scenario's expectation into a failure):

- **rule:**
  - HELPS at either depth;
  - every cell checked against ladder2's sha;
  - the depth run's VA60 cells not reused (replayed);
  - arm VFE's cells not reused;
  - the 61–67 range widened;
  - the collect-check band widened;
  - the kill threshold disabled;
  - the band test over 800 pairs;
  - the guard admitting `VS` (probe).
- **driver:**
  - every cell re-check removed: the wrong-sha VA60 cell is read, HELPS, exit 0;
  - the b / a check removed;
  - the exactly-two-views check removed;
  - the updates check removed;
  - both switch-setting checks removed (the collect setting and the cross-arm diff). Each of the two alone is masked
    by the other, as intended.

**The launcher** (a copy with the bank path pointed at a scratch directory): `--fast-value-rows` is in the collect flags
for ARM=VR only (VA 0, VF 0); a VR block without `FAST_VALUE_ROWS` or with GAMES 7680 is refused; a `run_VR` not built
by the prepare script is refused.

**The real readiness check** (filled with this record's hashes, on a stub bank with the real pinned files and a faked
merge test). Every case gives its expected result:

- **READY:** everything in place with no VS2, DEQ or VFE line in `arms.log` at all (independence); 40 GiB available;
  a live `arms_VR.pid`, `run_VR/launcher.pid` or `run_x_VR_VA/launcher.pid` (its own).
- **NOT READY**, naming the cause:
  - a live `arms_DEQ.pid`, `arms_VS2.pid`, `arms_VFE.pid` or `run_VA/launcher.pid`;
  - a live process running a bank script;
  - VA64 unsealed;
  - an edited `deq_rule.py`, `va_vr_rule.py`, `launch_scratch_VR.sh` or ladder3 openings file;
  - no `run_VAnext/rule.json`;
  - 39 GiB available;
  - the PR unmerged; an unfilled PR number; STOP_ALL.

**Not dry-run:** the real `prepare_run_VR.sh` (VF's file with the destination changed); any bank script, while bank
stages were live.

## Confounds and limits

- **More than rows changes.** The switch also changes the following, and the word cannot separate them:
  - updates per generation (about 4×);
  - the policy head's step count and per-step batch (about 4× the steps from about 128 policy rows each, at the same
    LR);
  - the tail average's length;
  - the snapshot's position in the phase;
  - the train time.

  A HELPS is a verdict on the switch as the loop implements it, not on "value rows" alone.
- **Correlated rows.** The new rows are neighbours of rows already stored, from the same games, with the same outcome
  label.
- **VR51's window** includes VA50's rows, which have no value-only rows.
- **The held-out value NLL** changes population (see above) and is not compared across arms.
- **Cells from different sessions.** VA60's cells are the fork's (0–7) and the depth run's (8–15); VR60's are this
  run's.
- **One trajectory and one seed per arm.**
