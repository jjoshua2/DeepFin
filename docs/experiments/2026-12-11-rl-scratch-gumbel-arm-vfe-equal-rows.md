# 2026-12-11: RL — arm VFE: arm VF's full-search share with equal rows (games 5376 → 7680) from VA50, at equal collect + train cost against arm VA (registered; ran 2026-12-11 10:47–17:06; **READ 2026-12-11: NOT RESOLVED** — VFE60 − VA63 +36.9 [+20.3, +53.5] at 100 sims vs e1750, +8.0 [−9.3, +25.4] at 256 vs e2050; cost check 0.975, within ±5 %)

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator starts the driver after this PR is
merged and its files are installed. The driver refuses while any other bank stage or driver is running. It does not
depend on the outcome of arm VS10's amended run or on the depth run's word.

**What this decides.** This is a **base-recipe** question: whether the full-search share moves from 0.25 to 0.125,
with 7,680 games per generation. It is **not a strength claim** for either line.

**Why this run exists.** [Arm VF](2026-12-10-rl-scratch-gumbel-arm-vf-more-fast-moves.md) halved the full-search
share at equal collect time (5,376 games) and read **NOT RESOLVED**: VF60 − VA60 −15.1 [−39.5, +9.2] at 100 sims and
+15.1 [−8.9, +39.1] at 256. Its registered consequence for NOT RESOLVED was "the equal-rows variant (7,680 games) or
more pairs". The coordinator chose the equal-rows variant (VF record, "Coordinator decision"): in VF, rows, updates,
the window, the average's length and the game count all moved together, so VF cannot say which mattered, and no number
of extra pairs on VF60 and VA60 separates them. The equal-rows variant is not equal cost. Its collect takes about 1.43×
VA's, which VF's own collect-time stop would refuse, so this record registers its own cost basis.

**FIX round 1 (review comment 7620586299; all three majors accepted by the coordinator).** These are changed against
the first registration:

- The control generation is derived from VFE's ten realised generations after VFE60, not from 10 × VFE51.
- The cost is a registered simulation count, not wall-clock minutes from different nights.
- The collect-time stop is removed and replaced by a reported collect-rate flag.
- The prepare script copies only what the loop reads (about 1.3 GB, not 23 GB).

## Question, hypothesis, design

- **Question.** At arm VF's full-search share (0.125), with games raised until each generation stores as many rows as
  VA's, does the arm beat VA **at equal collect + train cost**?
- **Hypothesis.** Twice the distinct games for the same rows and updates is worth more than the extra collect time
  would buy in further VA generations.
- **Alternative.** The extra collect time is better spent on more VA generations.
- **Arm VFE** is VA50 continued for ten generations, VFE51–60, with arm VA's settings, pin (`5bc99931f`), trainer
  recipe and averaging exactly, except:
  - **the playout cap's full-search share `FULL_PROB` 0.25 → 0.125**, as in arm VF;
  - **games per generation 3,840 → 7,680** (arm VF: 5,376). 7,680 is 10 × 768 with the same 6 × 128 collect
    processes.
- **One variable against arm VF:** games 5,376 → 7,680. Everything else is as VF ran.
- **What equal rows means here.** VF stored 61,306 rows per generation from 5,376 games, 11.4 rows per game. At 7,680
  games that is about 87,600 rows, against VA's 86,461. The trainer presents each row twice over a two-generation
  window, so updates per generation follow rows: about 320, as in VA. Full-search simulations stay at 100 and fast
  plies at 16; `c_scale` 1.0; `fast_value_rows` off (fast plies are not trained on, as in VA and VF); value-head LR
  ×0.25, `w_wdl` 0.25 and the tail average unchanged.

## Equal cost from VA50: the control generation (registered rule)

The primary control is not VA60. It is **VA<G>**, the VA generation that cost as much as VFE's ten generations, from
the common ancestor VA50.

- **The registered cost of a generation, for both arms:**

  **cost = simulations / R + c0**, with **R = 35,500 simulations per second** and **c0 = 1.95 min**.

  - **Simulations** = 100 per stored full-search row (`policy_rows`) + 16 per fast ply (games × mean plies after book
    − full-search rows), from the generation's own sealed collect `stats.json`. Both arms search 100 / 16; validity
    checks both every generation.
  - **c0** is everything outside the collect: train, start-up and write. It is VA 51–60's realised mean (1.951 min).
    VFE's rows and updates equal VA's, and the ROWS check guards that premise.
- **Why a count and not wall minutes.** In the same box state, collect seconds follow total simulations within 3 %
  across three arms; on the slow night both arms dropped together:

  | Run | Simulations per second (realised) |
  |---|---|
  | VA 51–60 | 35.5 k |
  | VF 51–55 | 35.9 k |
  | VD 51–60 (256 per full-search row) | 36.6 k |
  | VA 61–67 (slow night) | 33.1 k |
  | VF 56–60 (slow night) | 32.9 k |

  VA 61–67's 10.5 % wall slowdown is about 2.9 % more simulations (longer games); the rest is the box. **The
  simulation count removes this night-to-night drift from the selector.** Generation-to-generation spread of
  simulations within an arm is 0.7–1.6 % (sd).
- **VFE's cost** = the sum of the registered costs of its **ten realised generations**, VFE51–60.
- **VA's cost** = the cumulative registered cost of VA 51 … g. VA 61–67 already exist (trained by the depth run), so g
  can be 51–67.
- **G = the g whose cumulative cost is nearest to VFE's; a tie goes to the later generation.**
  - **When G is fixed.** It is derived and sealed in `run_VFEnext/control.json` **after VFE60 has trained and before
    any deciding cell** (`plan final`). Timings are not outcomes: the ten-generation cost is known before VFE60 or VA<G>
    plays a deciding cell, and the interim reads VA55, not VA<G>.
  - It is re-derived from the sealed stats and compared before the rule. A disagreement is INVALID, exit 12.
  - The rule refuses to seal a G before VFE 51–60's costs all exist.
- **Outside 61–67 → STOPPED, exit 13, not retryable; the coordinator decides.** That is G ≤ 60, or VFE's cost more
  than half a generation beyond VA 51–67's total. This record trains no VA generation beyond 67.
- **Early stop after VFE51, for a gross miss only.** The projection 10 × VFE51's registered cost is printed. The driver
  stops (exit 13) only if its nearest VA generation is **58 or earlier, or 70 or later**, with VA's cost extended past 67
  by VA67's per-generation cost.
  - That margin is at least two generations beyond 61–67 on each side: below VA58.5 the projection is more than 37 %
    under the expected cost, and beyond VA69.5 it is 46 % over.
  - Generation-to-generation simulation spread is 1.4 % (sd, VA 51–60), and a first generation's simulations were
    within 0.98–1.02 of its arm's ten-generation mean (VA51 0.994, VF51 1.008, VD51 1.020, VA61 0.995).
  - **A slow first generation cannot trip it**: box speed is not in the cost. VD51's +13.6 % and VA61's +13.0 % were
    wall-clock. Even +14 % more simulations would give about 119.5 min, VA65: no stop.
  - **A failed attempt cannot trip it either**: the cost comes from the sealed collect of the successful attempt.

VA 51–67, registered cost (from the sealed `stats.json`):

| VA generation | 58 | 59 | 60 | 61 | 62 | 63 | 64 | 65 | 66 | 67 |
|---|---|---|---|---|---|---|---|---|---|---|
| Cumulative registered cost from VA50, min | 63.7 | 71.7 | 79.9 | 88.0 | 96.2 | **104.6** | **112.7** | 120.8 | 129.0 | 137.0 |

- **Expected G: VA63.** VF 51–60's simulations scaled to 7,680 games give about 10.72 min per VFE generation, 107.2 min
  in all, against 104.6 at VA63 and 112.7 at VA64 (VA63.4). VFE's cost per generation would have to exceed about
  10.87 min (about 1.7 % more simulations than expected) for VA64.
- **Wall-clock minutes stay a reported COST CAVEAT, never the selector.** The rule sums the realised collect + train
  minutes of VA 51–G and VFE 51–60. It counts **each generation's successful attempt only**: a failed attempt's minutes
  enter no cost sum and are listed separately. Outside ±5 % (VA / VFE), the word stands but `rule` writes a **COST
  CAVEAT** line, and the verdict must state the caveat beside the word.
- **Rows check.** The rule compares VFE 51–60's mean stored rows with VA 51–60's. Outside [0.90, 1.10] it writes a
  **ROWS CAVEAT** line and `rows_caveat: true` (the equal-rows premise did not hold); the word stands.
- **Exposure if the control is off by a generation.** The first registration said VA 61–67's slowness favours VFE by
  up to one generation. **That sentence is withdrawn**: under the simulation basis the expected control is VA63 at VA
  51–60's rate too. The real exposure is the other way, and it is why G is no longer fixed from one generation.
  - At VA's +1.9 / +3.7 Elo a generation (100 / 256 sims), a control one or two generations later than the right one
    moves P(HELPS) / P(NO HELP) at 1,600 pairs as below. NO HELP and NOT RESOLVED carry the same consequence, so only
    the HELPS boundary matters.
  - Computed with the power table's normal approximation; it reproduces the reviewer's numbers to ±0.01.

  | True VFE60 − (right control) | control one earlier | right control | one later | two later |
  |---|---|---|---|---|
  | +10 | 0.10 / 0.26 | 0.04 / 0.40 | 0.02 / 0.55 | 0.01 / 0.69 |
  | +15 | 0.28 / 0.08 | 0.17 / 0.17 | 0.08 / 0.28 | 0.03 / 0.42 |
  | +20 | 0.55 / 0.02 | 0.40 / 0.04 | 0.26 / 0.10 | 0.14 / 0.18 |
  | +30 | 0.93 / 0.00 | 0.87 / 0.00 | 0.77 / 0.00 | 0.63 / 0.01 |

## Yardstick

- **Ladder 2's settings, unchanged:**
  - match pin `e1ee5c606`, `scripts/bt4_node_odds_match.py`;
  - Stockfish `2764e7ef…` at `go nodes 4096` with `UCI_LimitStrength` / `UCI_Elo`;
  - seed 2026120814; threefold; 600 plies; the loop arena's search at c_scale 1.0;
  - the production Syzygy pair;
  - 100-pair chunks, both colours;
  - every cell checked by `anchor_rule.check`;
  - the paired delta method.
- **Openings: rows 0–1599 of `openings_ladder3/ladder3_2400.jsonl`** (sha256 `88f57a51…`, the depth record's file).
  Rows 0–799 are `ladder2_800.jsonl` byte for byte, so a chunk below 8 is the same games' setup in either file, and the
  fork's, extension 3's and arm VF's sealed cells on those rows are reused.
  - The driver checks the file with the depth record's `deq_rule.py openings-ok` (its sha and the ladder2 prefix).
  - **GUARD.** Rows 800–2399 are arm VS10's Stockfish-share openings and must never read a VS10-line net.
    `va_vfe_rule.py` refuses any net outside arms VA, VF and VFE, ASCII digits only, in every plan and reader. Probes:
    `VS12`, `VA６７`, `VA67x` and `va67` are refused; `VFE60`, `VF60` and `VA64` are allowed. A mutant admitting `VS`
    is shown by the `VS12` probe.
- **Rungs:** the fork's rung plan, checked equal to the depth record's: deciding rung e1750 at 100 sims and e2050 at
  256; fallback e1900 / e2200.
  - A depth is read on its deciding rung only if both VFE60 and VA<G> score in [0.25, 0.75] over **all 1,600 pairs**
    there.
  - Otherwise both play all 16 chunks of the fallback rung, and the fallback decides if both are in band there.
  - Failing that, the depth is UNREAD.

### Pairs: 1,600 per depth

| Pairs per depth | SE 100 / 256 | Primary chunk-pairs to play (VFE60 + VA<G>), G = 63 / 64–66 / 67 | Minutes (4.74 per chunk-pair) |
|---|---|---|---|
| 800 (ladder 2's rows) | 12.4 / 12.2 | 8 / 16 / 8 | 38 / 76 / 38 |
| **1,600 (ladder3 rows 0–1599)** | **8.8 / 8.6** | **24 / 32 / 16** | **114 / 152 / 76** |

- **What already exists, on the deciding rungs, after the depth run:**
  - VA60: chunks 0–7 (the fork, ladder 2) and 8–15 (the depth run's reported cells, ladder3);
  - VA63: chunks 0–7 (the depth run's reported cells);
  - VA67: chunks 0–23 (the depth run's primary);
  - VA64–66: none;
  - VF60: chunks 0–7 (arm VF, ladder 2); VA55 chunks 0–3 (the fork's interim); VA50 chunks 0–7 (extension 3).
- If the depth run read a depth on its fallback, its VA60 and VA63 cells for that depth are on the fallback rung, and
  this run plays VA63's deciding-rung chunks itself. Reused cells are never replayed and are re-checked before use.
- **1,600 pairs costs 76 min more than 800 at G = 63 or 64** (38 at G = 67), below the coordinator's 1.5 h limit, so
  1,600 is registered.
- **Power** (`va_vfe_rule.py power`): SE scaled from arm VF's realised 800-pair paired SEs (12.4 / 12.2) by
  √(800 / n); normal approximation; the same true difference at both depths, depths independent.

| True VFE60 − VA<G> at both depths | 800 pairs: P(HELPS) / P(NO HELP) / P(NOT RESOLVED) | 1,600 pairs |
|---|---|---|
| −20 | 0.00 / 0.96 / 0.04 | 0.00 / 1.00 / 0.00 |
| 0 | 0.00 / 0.47 / 0.53 | 0.00 / 0.87 / 0.13 |
| +10 | 0.02 / 0.14 / 0.85 | 0.04 / 0.40 / 0.56 |
| +15 | 0.05 / 0.05 / 0.89 | 0.17 / 0.17 / 0.67 |
| +20 | 0.14 / 0.02 / 0.85 | 0.40 / 0.04 / 0.56 |
| +30 | 0.47 / 0.00 / 0.53 | 0.87 / 0.00 / 0.13 |
| +40 | 0.81 / 0.00 / 0.19 | 0.99 / 0.00 / 0.01 |

**The expected effect, stated plainly.** Over 51–60 VA gained about +1.9 Elo a generation at 100 sims and +3.7 at 256.
VA63 is three generations past VA60, so it is expected about +6 / +11 above VA60. VF's equal-generation readings were
−15 / +15. Unless doubling the games adds roughly +20 at both depths over VF's reading, the likely words are NOT
RESOLVED or NO HELP. At 1,600 pairs NO HELP is likely (P ≥ 0.5) only for a true difference below about +8.

## Rule (pre-committed, mechanical): VFE60 − VA<G> through Stockfish, both depths co-primary

1,600 pairs per depth (3,200 games per net per depth). Words, the first that holds (arm VF's words and thresholds):

| Word | Condition | Consequence (registered) |
|---|---|---|
| **UNREAD** | a depth has no rung with both nets in band over all 1,600 pairs | nothing changes; the coordinator decides |
| **HELPS** | LB95 > 0 at **both** depths | the base recipe moves to full-search share 0.125 with 7,680 games per generation; later arms fork from VFE60 |
| **NO HELP** | UB95 < +30 at **both** depths | the share stays 0.25; the fast-move axis is closed for now: no third fast-move arm without a new idea |
| **NOT RESOLVED** | otherwise | the share stays 0.25 on cost; the fast-move axis is closed for now: no third fast-move arm without a new idea (**the same consequence as NO HELP**) |
| **KILLED** (interim) | below | the share stays 0.25; the axis is closed for now |

- **Precedence.** HELPS is checked before NO HELP (arm VF's order). Both can hold only with intervals narrower than
  30 Elo at both depths; the expected width at 1,600 pairs is about 34.
- **The exact command** (the driver runs it):

  ```bash
  python3 -I <bank>/va_vfe_rule.py rule <bank>/run_VFEnext <bank>
  ```

`va_vfe_rule.py table`:

| VFE60 − VA<G> at 100 [LB95, UB95] | at 256 [LB95, UB95] | word |
|---|---|---|
| [+5, +50] | [+3, +52] | HELPS |
| [−10, +35] | [+5, +52] | NOT RESOLVED |
| [−15, +28] | [−20, +27] | NO HELP |
| [−15, +28] | [−10, +33] | NOT RESOLVED |
| [−40, +5] | [−45, +2] | NO HELP |
| [+10, +60] | [−8, +40] | NOT RESOLVED |
| [+1, +29] | [+2, +28] | HELPS |

## Stages, the gross-miss projection, the interim

| # | Stage | |
|---|---|---|
| 1 | VA 51–67's minutes exist (exit 9 otherwise); VA55's interim cells (the fork's) checked; the ladder3 file | not replayed |
| 2 | `run_VFE` built from `run_VA`'s sealed generations 0–50 (`prepare_run_VFE.sh`) | CPU / disk |
| 3 | VFE51 and its validity; its collect rate (reported); **the gross-miss projection** (exit 13 only on a gross miss) | 1 generation |
| 4 | VFE52–55; **interim** VFE55 − VA55 on pairs [0, 400) of the deciding rungs | 4 generations, 8 cells |
| 5 | VFE56–60; **G derived from VFE 51–60's registered costs and sealed** (outside 61–67 → exit 13), before any deciding cell; VFE60's and VA<G>'s cells; the fallback where needed; every cell read re-checked; G re-derived and compared; the rule | 5 generations, 32–48 cells |
| 6 | the direct VFE60 − VA<G> match; every cell read re-checked; the reported-only readings | 4 blocks |

- **The collect-time stop is removed.**
  - Inside one arm, for identical work, a generation's collect seconds left ±10 % of the arm's first generation in 9
    of 34 cases (VA 3 of 16, VF 1 of 9, VD 5 of 9). VF54 would have failed the band.
  - It guarded nothing validity does not already prove: `stats.json` `games` is the realised count of finished games,
    and the realised share is checked.
  - **Replacement, reported only:** each generation's simulations per second. Outside **[28 k, 40 k]** the driver log
    and the report print **COLLECT RATE OUT OF BAND**. There is no stop.
- **Interim (after VFE55): equal generations, against VA55.** VFE55 − VA55 on pairs [0, 400) is reported. The arm
  stops **KILLED** if the 95 % upper bound is below −20 at both depths. There is no early success.
  - **Why equal generations and not equal cost.** VA55's cells exist (the fork's), so the interim costs only VFE55's 8
    cells. The equal-cost interim net would be about VA57, which has no cells: 8 more cells and a net nobody else reads.
    The kill is conservative under this choice: at equal generations VFE has the same rows and updates as VA and
    twice the games, and its equal-cost control is further ahead than VA55, so an arm resolved more than 20 Elo behind
    VA55 at both depths cannot be expected to pass at equal cost.
- **Every sealed cell the kill, the rule or the report reads is re-checked** with `anchor_rule.check` immediately
  before each of them: this run's, the depth run's, the fork's, extension 3's and arm VF's. A failure is INVALID, exit
  12. (Dry run: with this re-check removed, a depth-run VA63 cell with a wrong recorded net sha was read and the run
  finished HELPS, exit 0.)

## Validity: every VFE generation, with the consumer-side proof that the knobs took effect

After each VFE generation the driver fails the run INVALID (exit 12) unless all of the following hold.

- **Arm VA's checks:** the value head applied with mult 0.25 and a realised ratio 0.25 on every update;
  `realised_w_wdl` 0.25; the tail average over every update, its record sha equal to the sealed `model_avg`; the
  exact-once schedule with 2 presentations; the train restored generation g−1's raw net, and the collect played g−1's
  average; VA's pin, clean; the loop matches name the right nets.
- **The collect's own record:**
  - settings sims 100, fast_sims 16, full_prob 0.125, collect_procs 6, games 7680, `fast_value_rows` off;
  - the `SearchConfig` it built has simulations 100, fast_simulations 16 and `playout_cap_fraction` 0.125;
  - **the games the collect reports playing (`stats.json` `games`) are 7,680.** This is new against VF: a games
    setting accepted but ignored would leave the realised share unchanged and pass VF's checks;
  - `rows_by_search_budget` is `{"100": rows}` and `policy_rows` equals rows (no value-only rows).
- **The realised full-ply share** = rows / (games × mean plies after book) must lie in **[0.110, 0.135]** (VF realised
  0.1227–0.1243).
- **Against VA's same generation:** train settings identical; collect settings differ in `full_prob` and `games` only;
  `run_config.json`'s fourth change is exactly `{full_prob 0.25 → 0.125, games 3840 → 7680}`.

## Reported only (decides nothing)

- **VFE60 − VA60: equal rows, equal generations.** This is **the mechanism reading** that separates rows from games:
  rows, updates, the window and the average's length are held at VA's, and only the game count doubles. **It decides
  nothing.** It is read on pairs [0, 1600) where VA60's cells exist (the fork's 0–7 and the depth run's 8–15),
  otherwise on [0, 800). No cell is played for it.
- **VFE60 − VF60**: same share, more games. Pairs [0, 800), VF60's sealed cells.
- **VFE60 − VA50, VA<G> − VA50, VA60 − VA50**, pairs [0, 800).
- **Per-unit contrasts, a family fixed now: exactly 8.** Each arm's gain from VA50 (VFE60 − VA50 and VA60 − VA50,
  pairs [0, 800), the rung each depth was read on) divided by the arm's units over generations 51–60, as in the VF
  verdict, on 4 cost bases (phase-compute GPU-hours, collect + train GPU-hours, million stored rows, thousand
  optimizer updates) × 2 depths.
  - The difference has a delta-method interval with one influence value per opening pair over the three nets.
  - **Multiplicity:** the 8 are corrected together with **Holm at family α 0.05 (two-sided)**. A per-unit difference
    is called "resolved" **only if it survives Holm**; the printed intervals are labelled uncorrected. No other
    per-unit contrast is examined in the verdict without being labelled as outside this family.
- **The direct VFE60 − VA<G> match:** 2 × 400 games per depth at 100 and 256 sims, seeds 2026120602 / 2026120603,
  checked, pooled, and the outside − direct gap (extension 3's estimator).
- **The compute / gate-wait split** for VFE 51–60, VA 51–60 and VA 51–G, from each loop's timeline: whole span
  (collect + train start → `done:`), phase compute (collect + train plus each loop match's start → end), gate checks
  and waits (the rest), and collect + train.
- Per generation for both arms: games, rows, policy rows, value-only rows (must be 0), realised full-ply share, window
  rows, updates and collect seconds; VFE's loop matches.
- **Collect rate** per generation for VFE 51–60 and VA 51–G: simulations, collect seconds, simulations per second, with
  **COLLECT RATE OUT OF BAND** outside [28 k, 40 k]; failed attempts and their minutes, excluded from every cost sum.
- **The VF verdict's mechanism readings for VFE60**, after the readout, CPU only, from a scratch copy, never from the
  bank: `mech_tables_vf.py` with `run_VF` → `run_VFE` (one constant), and the cross-arm held-out CE with `mech_fork.py`
  unchanged (sets `vset VFE 60`, `vset VA 60`, `held15`; nets `VFE60avg VA60avg VF60avg VA<G>avg VA50avg`) and
  `contrast_vf.py` with VFE's contrast pairs (one constant). Copies are stated as copies.

## Readiness, driver, recovery

**Readiness** (`check_VFE_ready.sh`, run before every stage):

- the launchers, the prepare script, the rule file, the files it imports (`va_next_rule.py`, `deq_rule.py`,
  `ladder2_rule.py`, `anchor_rule.py`, `blocks_rule.py`) and the ladder3 openings file are the registered ones;
- the loop, xmatch and ladder worktrees are at their pins, clean;
- **VA 51–67 are sealed** (each train manifest seals `model_avg`; the driver hashes each file it uses);
- VA 51–67's collect `stats.json` exist (the registered cost basis); the fork's `run_VAnext/rule.json` parses (its
  rung plan);
- this PR is merged; no STOP_ALL;
- **no other bank stage running**, by `/proc`: no live `run_*/launcher.pid` except `run_VFE` / `run_x_VFE_VA`, no
  live `arms_*.pid` except `arms_VFE.pid`, no other process running a bank `*.sh` / `*.py`.
- It does **not** depend on arm VS10's amended run or on the depth run's word.

**Exit codes:**

| Code | Meaning |
|---|---|
| 0 | done, KILLED or STOP_ALL |
| 1 | a stage failed — retryable |
| 3 | not ready — retryable |
| 8 | GPU not idle through every retry — retryable |
| 9 | refused input (VA's minutes or the control's cells missing, an openings file, a dry-run override on the registered bank) |
| 12 | INVALID (a generation, a cell or the control generation is not the registered thing) |
| 13 | STOPPED, not retryable: the VFE51 projection a gross miss (nearest VA generation ≤ 58 or ≥ 70), or G (derived after VFE60) outside 61–67 |

**For the coordinator's waiter (outside the bank).** The queue is VS10 amended → this arm → arm VR.

- Start `run_VFE.sh` by absolute path once both hold:
  - **(a)** no `arms_*.pid` and no `run_*/launcher.pid` in the bank names a live process (test `/proc/<pid>`, not
    the file's existence; `arms_K.pid` is stale);
  - **(b)** arm VS10's amended run has ended: `arms.log` has a line containing `VS2: finished:` or `VS2: STOPPED`,
    **or** VS10's waiter process has exited (it exits on its driver's 0, 9, 12 or 13, or when its bounded retries or
    wait end), so this arm cannot stall when VS10 ends uncleanly.
- Retry on rc 1, 3 or 8, bounded (8 attempts, 10 min apart). Stop on 0, 9, 12 or 13.
- Use a script file outside the bank, started by its absolute path (a relative path would resolve inside the bank and
  count as a bank-script process).
- The driver's lines start `VFE:` in `arms.log`; its terminal line is `VFE: finished: …` (or `VFE: STOPPED …`,
  `VFE: INVALID …`). Pid file `arms_VFE.pid`; launcher output `launch_VFE.out`; outputs in `run_VFEnext/`, `run_VFE/`,
  `run_x_VFE_VA/`.

**Recovery.** No live-deployment change. Everything is in the bank. A rerun after rc 1 / 3 / 8 resumes: it replays only
an unfinished cell, skips sealed generations and direct blocks, and re-derives G from the sealed stats.

## Cost (from arms VA's and VF's realised timings)

| Stage | Estimate |
|---|---|
| Prepare `run_VFE` (lean copy, about 1.3 GB) | about 1 min, CPU / disk |
| VFE 51–60: collect + train about 11.0 min a generation (VF's 8.0 with 1.43× the collect; registered cost about 10.7); loop matches as VF's (phase compute VF 2.58 h, of which collect + train 1.34 h); plus gate waits | **≈ 3.4 h** |
| Interim cells (4 chunk-pairs) | ≈ 20 min |
| Primary cells: VFE60 16 chunk-pairs + VA<G> 8 (G = 63) or 16 (G = 64–66) or 0 (G = 67), × 4.74 min | **≈ 1.9 h (G = 63)**; 2.5 h (G = 64) |
| Direct match and report | ≈ 25 min |
| **Total** | **≈ 6.1 h (G = 63)**, 6.7 h (G = 64) |
| If a fallback rung is needed at 256 sims (VFE60 + VA<G>, 16 chunks each at 2.80) | + up to ≈ 90 min |
| With 800 pairs instead of 1,600 | − 76 min (G = 63 / 64), − 38 min (G = 67) |

**Disk.** About 6.5 GB in all: the prepare script's lean copy (1.34 GB, measured on run_VA) plus about 0.5 GB per VFE
generation. VFE's rows equal VA's; `run_VF` grew 5 GB over its ten generations. The first registration's copy of
generations 0–49 cost 23 GB, as `run_VF`'s did.

- **What the loop reads**, from the pin's code, is listed in `prepare_run_VFE.sh`'s header, and the lean copy keeps
  exactly that: every manifest, the presentation records and row metadata, games and starts, and the two older weight
  files the launcher's matches play (generation 1, generation 46).
- **Hard links are not used.** The lean copy makes them unnecessary. It also avoids reasoning about whether the
  loop's writers could alter a shared inode in a sealed run.

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; not installed; none launched)

| New file | Copied from | sha256 |
|---|---|---|
| `run_VFE.sh` | `run_VF.sh` (`ab0ba44c…`) | `eaecc38bddfef3572b7a5ac77d985eef330d3f83a9d4b78925ec56f85a29bf08` |
| `check_VFE_ready.sh` (`REC_PR=1919`) | `check_VF_ready.sh` (`0ce9324f…`) | `2e84d68caeddb964429732817c82a0b748f0a186c16c6e2b3ac26e752b4a1b4a` |
| `va_vfe_rule.py` | new; imports `va_next_rule.py` and `deq_rule.py` (both unchanged) | `779e517807871c807d577171aac6f00cbd35e4a59ffdfc37f4118fa994045687` |
| `launch_scratch_VFE.sh` | `launch_scratch_VF.sh` (`c1b6befd…`) | `935b025e7090467710e1046680d419652a448fa8c6288c75480c6a09748589fd` |
| `prepare_run_VFE.sh` | `prepare_run_VF.sh` (`a6c28068…`) | `56d0849dae876d181ebdc055995ac20b74fe0043c256109869e3734c9107926e` |

- **`launch_scratch_VFE.sh`**: a VFE block (VF's settings with GAMES 7680) and VFE refusals: the loop refuses unless
  SIMS 100, FAST_SIMS 16, FULL_PROB 0.125, COLLECT_PROCS 6 and GAMES 7680, and unless `run_VFE` was built by
  `prepare_run_VFE.sh`. The VF block is kept as copied.
- **`prepare_run_VFE.sh`**: VF's prepare script with:
  - the destination `run_VF` → `run_VFE`;
  - the **lean copy** of generations 0–49 (FIX round 1; see "Disk"). Generation 50 is copied whole. Every copied
    output is checked against its sealed sha256, or byte for byte against run_VA for the meta files of a partly copied
    shards output. The omitted outputs are listed with their sealed digests in `omitted_outputs.json`;
  - its header's source name corrected (it said `prepare_run_VFE.sh`).
- **`run_VFE.sh`**: VF's gate, retry, cell runner, cell check, resume units and xmatch call, plus:
  - ladder3 openings for its own cells, and the openings sha per cell's run;
  - the gross-miss projection after VFE51, and the collect-rate lines;
  - the control generation, derived after VFE60 and re-derived before the rule;
  - the re-check of every cell read;
  - the direct match against VA<G>;
  - the games validity check.
- The readiness check also pins these unchanged files: `launch_scratch_VA.sh` `3c798d1b…`, `va_next_rule.py`
  `d9f4ac07…`, `deq_rule.py` `901268c3…`, `ladder2_rule.py` `50f62394…`, `anchor_rule.py` `e0eb86a7…`,
  `blocks_rule.py` `52f2ba61…`, `openings_ladder3/ladder3_2400.jsonl` `88f57a51…`.
- The driver checks the readiness check's sha256 at its start; the driver's own sha256 is recorded here.

## Dry runs (CPU only, ≤ 2 cores, nice 19; stub banks; the real driver and rule file)

**What was real and what was stubbed.**

- **Real:** `run_VFE.sh`, `va_vfe_rule.py`, `va_next_rule.py`, `deq_rule.py`, `anchor_rule.check`, `blocks_rule.py`;
  **the real `run_VA/timeline.txt`** (VA 51–67's wall minutes); the real ladder2 and ladder3 openings files; VA
  51–67's real rows, plies and collect seconds (so their registered costs are the real ones).
- **Stubbed:**
  - the VFE loop: fake generations whose collect settings are VA's same generation with the two changes, with stats,
    train manifests, loop matches and timeline lines;
  - the prepare script (a plain copy);
  - the matches (seeded games from fixed win probabilities);
  - readiness;
  - the depth run's cells (made by the same fake match, ladder3 sha).
- The stub rule file is the registered one, unchanged.
- Base bank: arm VF's finished stub bank plus VA 61–67 seals, the depth run's 80 cells (VA60 chunks 8–15, VA63 0–7,
  VA67 0–23) and the files above.

| Scenario | Result |
|---|---|
| Everything in place (VFE plies 92.8, cost 10.76 min a generation) | projection VA63, no gross miss; **G = VA63** (107.6 against 104.6), sealed after "validity through generation 60" and before the first VFE60 cell, then agreed before the rule; interim CONTINUE; VA63's chunks 0–7 reused, 8–15 played; cost check (successful attempts) 0.982; rows check; **HELPS** (stub fixtures); every reported reading, the 8 per-unit lines, the collect-rate lines and the cost split printed; exit 0 |
| VFE costs 11.40 / 11.10 / 13.70 min a generation | **G = VA64** (all 16 chunks played) / **VA64** (111.0: nearest, where "last not above" would give VA63) / **VA67** (every primary VA67 cell reused; ROWS CAVEAT) |
| VFE51 at 10.76, VFE 52–60 at 11.40 | projection VA63; **G = VA64** from the ten realised generations |
| VFE51 slow by 14 % in wall minutes (12.5 min) | G VA63 unchanged; cost check prints VFE 111.2 |
| **A failed 5-minute first attempt, then a normal VFE51** (the reviewer's scenario) | no gross miss; **G = VA63**; cost check counts VFE 109.7 (successful attempts) and lists "failed attempts excluded: VFE51 5.0 min"; HELPS; exit 0 |
| Projection a gross miss (plies 170 / 45) | **STOPPED, exit 13** after VFE51 ("nearest" ≥ 70 / VA58); VFE52 not started |
| Realised ten-generation cost beyond VA67 / at VA60 (plies 130 / 60) | no gross miss at VFE51; **STOPPED, exit 13** after VFE60; no control.json; no deciding cell played |
| VFE51 collect 700 s (26.8 k simulations / s) | **COLLECT RATE OUT OF BAND** printed; no stop; exit 0 |
| Realised share 0.246 / stats games 5,376 under settings 7,680 / 500 value-only rows | each **INVALID, exit 12** at VFE51 |
| VFE55 far below VA55 | **KILLED**, generations 56–60 not run, no control derived |
| VFE60 at 0.85 on e2050 | read on the fallback e2200; VFE60 and VA63 play its 16 chunks |
| VFE 52–60 at 13 wall minutes each | **COST CAVEAT** beside the word; G unchanged (VA63) |
| Mean plies 82 (rows 0.89× VA's) | **ROWS CAVEAT** beside the word |
| VFE60 level with VA63 at 256 only | **NOT RESOLVED** |
| A pre-seeded control.json naming VA65 | **INVALID, exit 12** at the derivation after VFE60; no deciding cell played |
| A depth-run VA63 cell with a wrong recorded net sha | **INVALID, exit 12**, before the rule (the interim no longer reads VA<G>) |
| Loop failure at VFE53 | exit 1 (retryable) |
| Rerun after completion / after the G-out-of-range stop / after the failed-attempt run | exit 0, no prepare, no cell replayed / exit 13 again, still no control.json / exit 0 |

**Mutants, all caught** (each turns its scenario's expectation into a failure):

- **rule:**
  - **G from 10 × VFE51's cost** instead of the ten realised generations (VA63 instead of VA64);
  - **a failed attempt's minutes counted** (VFE 114.7 instead of 109.7);
  - **simulations as 100 × rows only** (the base readings change; G outside 61–67);
  - **R changed to 33,100 / c0 changed to 2.20 in the rule but not the record** (every printed cost differs from
    the record's table: caught by the base scenario's exact cost lines);
  - the gross-miss margin narrowed to 60 / 68 (a VA60 target stops at VFE51);
  - the control as the last VA generation not above VFE's cost;
  - the 61–67 range widened; the beyond-VA67 check dropped;
  - HELPS at either depth;
  - every cell checked against ladder2's sha;
  - the depth run's cells not reused;
  - the cost and rows caveat tolerances widened;
  - the kill threshold disabled;
  - the band test over 800 pairs;
  - the guard admitting `VS` (probe; the guard is unchanged).
- **driver:**
  - the cell re-check removed: the wrong-sha VA63 cell is read, HELPS, exit 0;
  - the gross-miss stop ignored: VFE52 starts;
  - the games validity check removed.

**The real prepare script (lean copy)** was dry-run on a synthetic run_VA (generations 0–50, small files, manifests
sealing `sha256_tree` digests):

- **Copy contents:**
  - generation 30 keeps its manifests, `metrics.json`, `presented.npz` and its meta files only;
  - generation 1 keeps `model.pt`, and generation 46 keeps `model_avg.pt`;
  - generation 50 is whole;
  - 163 omitted outputs are listed with their digests;
  - `CHECK_SOURCE_ONLY=1` passes on the source.
- **Refusals:**
  - a copy without the meta files is refused;
  - a copy without the two anchor weight files is refused;
  - a source `games.jsonl` edited after sealing is refused.
- On the real run_VA (read-only sizing, no copy) the lean copy is 0.91 GiB for generations 0–49 plus 0.43 GiB for
  generation 50.

**The real readiness check** (`check_VFE_ready.sh`, filled with this record's hashes, on a stub bank with the real
pinned files and a faked merge test). Every case gives its expected result:

- **READY:** everything in place with no VS2 or DEQ line in `arms.log` at all (independence); a live `arms_VFE.pid`,
  `run_VFE/launcher.pid` or `run_x_VFE_VA/launcher.pid` (its own).
- **NOT READY**, naming the cause:
  - a live `arms_DEQ.pid`, `arms_VS2.pid` or `run_VA/launcher.pid`;
  - a live process running a bank script;
  - VA64 unsealed;
  - an edited `deq_rule.py`, `va_vfe_rule.py`, `launch_scratch_VFE.sh` or ladder3 openings file;
  - no `run_VAnext/rule.json`; VA64's collect `stats.json` missing;
  - the PR unmerged; an unfilled PR number; STOP_ALL.

**Not dry-run:** `launch_scratch_VFE.sh` (VF's file with the arm name and the games changed); the real prepare script
against the real bank (it would copy into the bank while the depth run is live); a real loop resuming from a lean copy
(the read list is from the pin's code, cited in the prepare header; if the loop needed an omitted file, VFE51 would
fail with exit 1, retryable, and the file is still in run_VA).

## Confounds and limits

- **Not equal generations.** The primary compares ten VFE generations with about 13 VA generations. Equal cost is the
  registered question; VFE60 − VA60 is reported for the mechanism and decides nothing.
- **The cost basis is a registered model, not a stopwatch.** Simulations / 35.5 k + 1.95 min removes night-to-night
  box drift and failed attempts. It assumes the non-collect remainder is the same for both arms (equal rows and
  updates; the ROWS check guards it) and that a fast simulation costs as much as a full-search one per simulation (the
  three-arm fit within 3 % supports it). The realised wall-clock check is reported beside the word.
- **A time-separated control.** VA 61–67 were trained by the depth run, before VFE. The rungs are node-limited, so box
  drift touches timings, not readings.
- **Cells from different sessions.** VA<G>'s chunks 0–7 (G = 63) come from the depth run and its 8–15 from this run;
  VA60's from the fork and the depth run. The depth run's session diagnostic addresses this for VA67.
- **Different openings by construction.** Over ten generations VFE draws 76,800 games from the opening cycle against
  VA's 38,400 per ten generations.
- **VFE51's training window** includes VA50's rows, collected at the 0.25 share.
- **The shared full-search share.** VFE and VF both store 100-sim full-search rows only; fast plies are not trained on.
  Training the value head on fast-move positions is arm VR, a separate record.
- **One trajectory and one seed per arm.**

## Verdict (2026-12-11): **NOT RESOLVED** by the registered rule

The driver ran 2026-12-11 10:47:59 → 17:06:00 (6.30 h) in one attempt (`run_VFE attempt 1 rc=0`). No `VFE:` line
precedes 10:47:59. An empty `launch_VFE_driver.out.aborted_0828` (0 lines) is in the bank. The driver logged:
- no match gate refusals or retries;
- no failed generation attempt;
- no COLLECT RATE OUT OF BAND, COST CAVEAT or ROWS CAVEAT.

The loops' own gate checks and waits are in the compute split below.

- VFE 51–60 trained, and each generation passed validity: games 7,680, full-ply share 0.1229–0.1246, no value-only rows.
- The interim said CONTINUE.
- The control was derived after VFE60 and before any deciding cell: **VA63**. VFE 51–60's registered cost is
  107.67 min, against VA 51–63's cumulative 104.60 and VA 51–64's 112.70.
- Both nets were in band on the deciding rungs over all 1,600 pairs, so no fallback rung was played.
- `run_VFEnext/rule.json` reads NOT RESOLVED.
- The reported-only direct match and readings followed.

**The word:** VFE60 − VA63 reads **NOT RESOLVED**.

- **At 100 sims (e1750): +36.9 [+20.3, +53.5].** This interval **excludes zero**.
- **At 256 sims (e2050): +8.0 [−9.3, +25.4].** This interval **does not**.
- **The two depths are co-primary.** HELPS needs LB95 > 0 at **both** depths, and the 256-sim lower bound is −9.3.
  NO HELP needs UB95 < +30 at both, and the 100-sim upper bound is +53.5.
- **No strength claim either way**, and none from the 100-sim reading alone.
- **Cost check:** within ±5 %. Realised collect + train (successful attempts) is VA 51–63 107.7 min against VFE 51–60
  110.4 min, VA / VFE 0.975. The registered cost is 104.60 against 107.67, 0.971.
- **Rows check:** VFE 51–60 averaged 88,066 stored rows a generation against VA 51–60's 86,461, a ratio of 1.019,
  inside [0.90, 1.10].

**Registered consequence (verbatim, from the rule table):** "the share stays 0.25 on cost; the fast-move axis is closed
for now: no third fast-move arm without a new idea (**the same consequence as NO HELP**)".

### How the numbers here were checked

I recomputed every number below myself from the sealed per-game rows, using a standard-library script
(`recompute_vfe.py`) that imports no bank code. It is derived from the VF verdict's `recompute_vf.py`, with the same
estimators. It read 144 cells:

- this run's 56 cells (VFE60, VFE55, VA63 chunks 8–15);
- the depth run's 32 (VA63 chunks 0–7, VA60 chunks 8–15);
- the fork's 24 (VA60 chunks 0–7, VA55 chunks 0–3);
- arm VF's 16 (VF60);
- extension 3's 16 (VA50).

It also read the four direct blocks' `games.jsonl`, the loop arenas' `games.jsonl`, the loops' `timeline.txt`, every
generation's collect `stats.json` and train manifest, `run_VFEnext/control.json`, and the driver's lines in
`arms.log`.

Before each cell is read, the script checks:

- its `checkpoint_sha256` equals its net's sealed `model_avg` sha;
- its openings sha is ladder3's for `run_VFEnext` and `run_DEQ`, and the ladder2 prefix for the older runs;
- its `pair_offset`, simulations, `UCI_Elo` rung and `go nodes 4096` match its name;
- its file has 200 games, with both colours for every pair.

No game was unresolved. No cell name exists in two directories.

**Result:** everything below agrees with the driver's lines to 0.1 Elo, including:

- the levels, deciding differences, SEs, band checks and the word;
- the interim, every reported-only line and the direct match (pentanomials included);
- the outside − direct gaps (seed 2026121001);
- the eight per-unit lines and their p values;
- the compute split and the collect rates;
- the rows table and the loop matches;
- the control (it agrees with `control.json`), the cost check and the rows check.

I found no disagreement with the log.

A percentile bootstrap over opening pairs (2,000 resamples, seed 2026121101) gives [+20.3, +53.7] at 100 sims and
[−10.1, +25.2] at 256, the same picture as the delta-method intervals.

### Deciding readings (VFE60 − VA63, 1,600 pairs per depth, Stockfish at `go nodes 4096`)

| Depth (rung) | VA63 score | VFE60 score | VFE60 − VA63 | SE | HELPS needs LB > 0 |
|---|---|---|---|---|---|
| 100 sims (e1750) | 0.5470 (+32.8) | 0.5989 (+69.6) | **+36.9 [+20.3, +53.5]** | 8.5 | ✔ |
| 256 sims (e2050) | 0.6677 (+121.2) | 0.6778 (+129.2) | **+8.0 [−9.3, +25.4]** | 8.8 | ✘ |

- **The depth difference** (256) − (100) of VFE60 − VA63 is **−28.9 [−53.0, −4.7]** (per-pair correlation −0.01).
  This contrast was not registered and decides nothing.
- **By arithmetic, it is VFE60 − VA60's depth difference (+3.7) minus the control's VA63 − VA60 depth difference
  (+32.6); not a cause.** On the same 1,600 pairs:
  - VFE60 − VA63 = (VFE60 − VA60) − (VA63 − VA60);
  - VFE60 − VA60 is +31.6 / +35.3, depth difference **+3.7 [−19.9, +27.4]**;
  - VA63 − VA60 is −5.3 [−21.5, +11.0] / +27.3 [+10.1, +44.6], depth difference **+32.6 [+8.4, +56.8]**.
  - That is arithmetic on the same cells, not an explanation.
- **Halves of the pair set:** VFE60 − VA63 on [0, 800) reads +32.2 / +3.6, and on [800, 1600) +41.6 / +12.6.

### Reported only (decides nothing)

Each line is a paired difference by opening pair on the deciding rungs (e1750 at 100 sims, e2050 at 256).

| Reading | pairs | 100 sims | 256 sims |
|---|---|---|---|
| Interim VFE55 − VA55 (CONTINUE) | [0, 400) | −18.5 [−52.2, +15.2] | +9.4 [−24.5, +43.3] |
| **VFE60 − VA60** (equal rows, equal generations) | [0, 1600): 1,600 pairs overlap | +31.6 [+15.4, +47.8] | +35.3 [+18.0, +52.7] |
| VFE60 − VA60, by half | [0, 800) / [800, 1600) | +15.8 / +47.6 | +23.0 / +48.0 |
| **VFE60 − VF60** (one variable: games 5,376 → 7,680) | [0, 800) | +30.9 [+7.6, +54.2] | +7.9 [−16.9, +32.8] |
| VF60 − VA60 (arm VF's primary, recomputed) | [0, 800) | −15.1 [−39.5, +9.2] | +15.1 [−8.9, +39.1] |
| VFE60 − VA50 | [0, 800) | +35.0 [+10.9, +59.2] | +60.3 [+36.3, +84.3] |
| VA63 − VA50 (the control) | [0, 800) | +2.8 [−20.6, +26.2] | +56.7 [+33.0, +80.4] |
| VA60 − VA50 | [0, 800) | +19.3 [−5.0, +43.6] | +37.3 [+13.3, +61.2] |
| *added:* VF60 − VA50 | [0, 800) | +4.1 [−18.9, +27.2] | +52.4 [+28.9, +75.9] |
| *added:* VA63 − VA60 | [0, 1600) | −5.3 [−21.5, +11.0] | +27.3 [+10.1, +44.6] |
| *added:* VFE60 − VFE55 / VA60 − VA55 | [0, 400) | +31.0 / −5.8 | +15.4 / +17.5 |
| **Direct VFE60 − VA63** (2 × 400 games per depth, seeds 2026120602 / 2026120603) | 400 pairs | **+46.7 [+24.4, +69.5]** | **+34.4 [+11.5, +57.7]** |
| Outside − direct gap (extension 3's estimator) | | −9.9 [−38.6, +18.7] | −26.4 [−54.9, +3.5] |

- **VFE60 − VA60, equal rows and equal generations.** All 1,600 pairs overlap: VA60's cells cover [0, 800) from the
  fork and [800, 1600) from the depth run.
  - It reads +31.6 / +35.3, both lower bounds above 0. That is the registered mechanism reading: rows, updates, the
    window and the average's length held at VA's, and the game count doubled.
  - It decides nothing, and it is not an equal-cost comparison.
  - The halves differ: [0, 800) reads +15.8 / +23.0 and [800, 1600) +47.6 / +48.0. The differences, +31.8
    [−0.5, +64.2] and +25.0 [−9.8, +59.8], are not resolved.
  - VA60's two halves come from different sessions and different opening sources. VFE60 played both in this run.
- **VFE60 − VF60, the one variable against VF** (games 5,376 → 7,680; the same share and the same pin). It reads +30.9
  [+7.6, +54.2] at 100 sims and +7.9 [−16.9, +32.8] at 256, on VF60's 800 pairs.
- **VF's depth pattern against VFE's.**
  - The coordinator's comparison sets VF60 − VA60 (−15.1 / +15.1) against VFE60 − VA63 (+36.9 / +8.0). Those are
    different contrasts: equal generations against equal cost, 800 pairs against 1,600.
  - Like for like, on [0, 800) against VA60:
    - VF60 − VA60 is −15.1 / +15.1, with depth difference (256) − (100) +30.2 [−3.2, +63.7];
    - VFE60 − VA60 is +15.8 / +23.0, with depth difference +7.3 [−26.6, +41.1];
    - VFE60 − VF60's depth difference is −23.0 [−56.1, +10.2].
  - None of these depth differences is resolved.
- **The direct match reads larger than the Stockfish reading at 256 sims** (+34.4 against +8.0). The gap, −26.4
  [−54.9, +3.5] at 256 and −18.1 [−38.0, +2.1] over both depths, is not resolved. The direct match is self-play against
  the control, and it decides nothing.
- **The control's own gain from VA50 is uneven across depths:** VA63 − VA50 is +2.8 at 100 sims and +56.7 at 256. On
  [0, 1600), VA63 − VA60 is −5.3 at 100.

**Per-unit contrasts, the registered family of 8.** The gain from VA50 is VFE60 − VA50 against VA60 − VA50 on pairs
[0, 800), divided by each arm's units over generations 51–60. Intervals are uncorrected. **Holm at family α 0.05
(two-sided): none of the 8 survives**, so none is resolved.

| Unit (VFE / VA over 51–60) | 100 sims: VFE − VA [95 %], p | 256 sims: VFE − VA [95 %], p |
|---|---|---|
| phase-compute GPU-hour (3.117 / 2.524 h) | +3.6 [−5.0, +12.2], 0.413 | +4.6 [−4.3, +13.5], 0.314 |
| collect + train GPU-hour (1.841 / 1.332 h) | +4.6 [−11.4, +20.5], 0.575 | +4.8 [−11.6, +21.2], 0.569 |
| million stored rows (0.881 / 0.865) | +17.5 [−9.6, +44.5], 0.205 | +25.4 [−2.7, +53.4], 0.077 |
| thousand optimizer updates (3.275 / 3.209) | +4.7 [−2.6, +12.0], 0.207 | +6.8 [−0.8, +14.4], 0.078 |

The coordinator also asked for per game and per simulation. Those two bases are **outside the registered family**, and
are labelled so as the record requires:

- **Per thousand games** (76.8 / 38.4): −0.05 [−0.59, +0.49] at 100 sims, −0.19 [−0.73, +0.36] at 256.
- **Per billion simulations** (0.188 / 0.129): +36.6 [−127.0, +200.1] at 100 sims, +31.2 [−137.0, +199.3] at 256.
- Neither resolves uncorrected. None of the 12 survives Holm over all 12 either.

### Cost, compute split, collect rate, wall clock

| Run (minutes, from each loop's timeline) | whole span | phase compute | gate checks / waits | collect + train |
|---|---|---|---|---|
| VFE 51–60 | 203.2 | 187.0 | 16.2 | 110.4 |
| VA 51–60 | 167.7 | 151.5 | 16.2 | 79.9 |
| VA 51–63 | 231.4 | 209.8 | 21.6 | 107.7 |

- **Collect + train per VFE generation:** 11.9 (51), then 10.8–11.2. VA 61–63's were 10.0, 9.2 and 8.6.
- **Collect rate, VFE 51–60:** 32.8 k (51), then 34.3–35.7 k simulations per second; pooled 34.8 k. That is 18.6–18.9 M
  simulations per generation, against VA 51–60's 12.6–13.3 M.
- **Collect rate, VA 51–63:** 34.1–36.8 k at 51–60; 30.4, 32.6 and 35.0 k at 61–63.
- **None of these rates is outside [28 k, 40 k].**
- **Registered cost per VFE generation:** 10.67–10.84 min. The record expected about 10.72.
- **Wall clock of the run:**

  | Segment | minutes |
  |---|---|
  | start, checks, prepare | 0.6 |
  | VFE 51–55 | 106.7 |
  | interim (8 cells) | 20.9 |
  | VFE 56–60 | 105.3 |
  | primary cells (24), re-check, rule | 121.0 |
  | direct match and report | 23.6 |
  | **total** | **6.30 h** (record: ≈ 6.1 h) |

  The 56 cells took 103.1 min from start to done.

### Power

At this run's per-pair variance (SE 8.5 / 8.8 at 1,600 pairs), resolving a true **+8 at 256 sims** (LB95 > 0) needs:

- **7,500 pairs per depth at 50 % power** (4.7× this run);
- **15,400 at 80 %** (9.6×);
- 20,600 at 90 %.

The book's EVAL rows are used up, and ladder3 holds 2,400 rows, so any such test needs a new opening source.

At the observed +36.9 / +8.0, the registered rule at 1,600 pairs reads HELPS with probability 0.14.

### Mechanism (reported only; descriptive)

**Collect and training, VFE 51–60 against VA 51–60** (`mech_tables_vfe.py`; Welch over generations, descriptive,
because generations are serially dependent; * marks an interval excluding 0):

| Reading (per generation) | VA 51–60 | VFE 51–60 | VFE − VA 51–60 | VFE − VA 51–63 |
|---|---|---|---|---|
| games / stored rows | 3,840 / 86,461 | 7,680 / 88,066 | rows +1,605 [+575, +2,635]* | +763 [−552, +2,079] |
| rows per game | 22.5 | 11.5 | −11.1* | −11.3* |
| optimizer updates | 320.9 | 327.5 | +6.6 [+4.1, +9.1]* | +3.8 [−0.1, +7.7] |
| mean game plies | 106.5 | 108.1 | +1.6 [+0.6, +2.5]* | +0.7 [−0.7, +2.0] |
| draw rate (self-play) | 0.0984 | 0.0987 | +0.0003 [−0.0050, +0.0056] | +0.0002 [−0.0046, +0.0050] |
| target entropy | 0.199 | 0.197 | −0.002 [−0.007, +0.004] | −0.005 [−0.011, +0.001] |
| KL(target‖prior) | 1.336 | 1.327 | −0.009 [−0.024, +0.006] | −0.016 [−0.032, +0.000] |
| held-out policy CE (average, own set) | 1.523 | 1.509 | −0.014 [−0.033, +0.006] | −0.022 [−0.042, −0.001]* |
| held-out value NLL (average, own set) | 0.632 | 0.622 | −0.010 [−0.061, +0.041] | −0.001 [−0.043, +0.042] |
| value gap, held-out − train (raw) | +0.015 | +0.002 | −0.013 [−0.067, +0.041] | −0.009 [−0.052, +0.035] |
| collect active seconds | 362 | 539 | +177* | +165* |
| averaged minus raw, loop match | +78.3 | +72.1 | −6 [−42, +30] | +1 [−33, +36] |

- **What moved by design.** VFE stored as many rows as VA (+1.9 %) from twice the games (11.5 rows per game against
  22.5), at 1.49× the collect seconds. Updates rose by 2 % (6.6 a generation).
- **What did not move.** The per-row search targets are level: entropy, KL(target‖prior) and top-1 agreement. So is
  the self-play draw rate.
- **Games ran slightly longer:** +1.6 plies against VA 51–60, but level against VA 51–63, whose generations 61–63 ran
  long.
- **Held-out readings on each generation's own set.** Policy CE is lower by 0.014 against VA 51–60 (not resolved) and
  by 0.022 against VA 51–63 (the Welch interval excludes 0). Value NLL is level. Its spread over generations is smaller
  in VFE (sd 0.021 against 0.069). Each generation's held-out set is different, so these are statements about the sets.
- **What these do not support.** They do not say why VFE60 reads higher than VA63 at 100 sims and not at 256. No
  per-generation statistic separates the depths. Arm K's history showed that mean losses can stay blind to Elo moves of
  hundreds.

**Cross-arm held-out reading** (`mech_fork.py` unchanged; the nets' `model_avg.pt`; game-clustered contrasts,
`mech/contrast_vfe.py`). The check passes: VFE60avg on its own set reproduces its train manifest's held-out average
(policy CE 1.532).

| Set (rows, games) | VFE60avg − VA60avg: value NLL (z), policy CE (z) | VFE60avg − VA63avg | VFE60avg − VF60avg |
|---|---|---|---|
| VFE60 held-out | −0.001 (−0.1), **−0.098 (−9.3)** | +0.001 (+0.1), **−0.092 (−8.3)** | −0.002 (−0.4), **−0.115 (−9.5)** |
| VA60 held-out | +0.006 (+1.3), **+0.104 (+9.6)** | −0.001 (−0.3), **+0.074 (+7.0)** | −0.006 (−0.9), −0.014 (−1.2) |
| K gen 15, fixed | +0.001 (+0.2), +0.034 (+2.7) | −0.003 (−0.6), +0.032 (+2.3) | +0.006 (+1.0), +0.032 (+2.3) |

- **Each net fits its own generation's search targets best,** by about 0.1 nats. Held-out games are excluded, but the
  positions and targets come from the same generation's net and search, so this is expected by construction (the fork
  and VF verdicts found the same).
- **On the fixed older K15 set,** which none of these nets generated, VFE60avg's policy CE is about 0.03 higher than
  each of VA60's, VA63's and VF60's (z +2.3 to +2.7). Its value NLL is level with all three.
  - VFE60avg's mean q on K15 is lower: −0.012 against VA60avg, z −4.8.
  - These differences run opposite in sign to VFE60's 100-sim Stockfish lead. They are descriptive. They do not
    establish a cause for either.
- **VFE60avg's value NLL is level with each other net's on every set** (|z| ≤ 1.3).

**Loop matches, VFE 51–60** (re-derived from the arenas' games; 200 pairs; 100 sims unless marked):

- **Steps against the previous generation:** −4.3, −29.6, −7.8, −10.4, +7.8, +10.4, −0.9, −10.4, +2.6, +16.5 (sum
  −26.1). For VA the sum is +0.6 over 51–60 and +10.2 through 63.
- **Averaged net against raw final:** +112.3, +93.4, +60.5, +49.8, +76.8, +151.3, +12.2, +85.0, +41.0, +38.4. Every
  point estimate is positive, and every lower bound is above 0 except generation 57's (+12.2 [−20.2, +44.7]).
- **vs_back5 at 256 sims:** +27.9 [−3.3, +59.5] at generation 51 and +38.4 [+5.7, +71.7] at 56.
- **vs generation 1:** 400 / 400 at both 51 and 56.
- **The self-play steps do not track the outside reading.** They sum to −26.1, while VFE60 − VA50 through Stockfish
  is +35.0 / +60.3.

### Confounds and limits (readout)

- **One trajectory and one seed per arm.**
- **Not equal generations.** Ten VFE generations are compared with thirteen VA generations, at the registered cost
  basis. VFE60 − VA60 (equal generations) is reported for the mechanism and decides nothing.
- **The cost basis is a registered model.** The realised wall-clock check agrees within 3 % (0.975).
- **Time-separated nets and sessions:**
  - VA 61–63 were trained by the depth run, on the slow night;
  - VA63's cells come from two sessions (chunks 0–7 the depth run, 8–15 this run);
  - VA60's cells come from the fork and the depth run.
  - The rungs are node-limited.
- **Different openings by construction.** VFE drew 76,800 self-play games over ten generations against VA's 38,400.
- **Different rungs at the two depths.** Between-depth differences inherit the rungs' different sensitivities, so the
  unregistered depth difference (−28.9) is a description, not a finding.
- **The direct match and the Stockfish reading** differ by 26 Elo at 256 sims; that gap is not resolved.
- **The coordinator's list differs from the registered per-unit family.** It named per row, per update, per game and
  per simulation. The registered family of 8 is phase-compute GPU-hours, collect + train GPU-hours, rows and updates.
  Per game and per simulation are reported outside the family and labelled.

### Coordinator notes (not a verdict)

- **The registered consequence stands.** The full-search share stays 0.25 and no third fast-move arm is queued. Nothing here reopens the axis.
- **No re-read on more pairs is queued.** Resolving +8 at 256 sims needs about 7,500 pairs per depth for even odds. The ladder file holds 2,400 pairs, 1,600 of them already used by this readout, so a larger read would need a new opening set and a fresh registration judged on fresh pairs alone. It would cost more GPU time than a new ten-generation arm.
- **A design point for later arms.** Between VA60 and VA63 the control read −5.3 [−21.5, +11.0] / +27.3 [+10.1, +44.6] (reported only). The 256-sim step is above the line's earlier pace (≈ +11) by an unresolved margin. VA63 reads below both VA60 (−5.3, not resolved) and VA67 (VA67 − VA63 +33.3 [+10.0, +56.7] on pairs [0, 800), the other way) at 100 sims, and the primary's depth difference (−28.9) is, by arithmetic, VFE60 − VA60's (+3.7 [−19.9, +27.4]) minus the control's own (+32.6 [+8.4, +56.8]). Single-endpoint scatter of a size comparable to the effects these arms target is therefore plausible, but it is not measured. Later records should consider pooling several late generations per arm (with a cost basis for the pool) or replicate seeds. Arms VG, VR and VS10's amended run are already registered with single endpoints and are read as registered.
- **Not a strength claim.** The 100-sim interval excludes zero and the 256-sim one does not. Under the co-primary rule this is not a gain for the line, and VFE60 does not become the main line; the main line remains VA67.

### Reproduction

All scripts ran from a scratch copy, never from the bank, with the bank path as an argument. CPU only, niced, on 2
cores. The outputs were then copied into `analysis_vfe_verdict_20261211/` in the scratch-loop bank.

```bash
# standard library only (system python3)
nice -n 19 taskset -c 30,31 python3 -I recompute_vfe.py   <bank> .  > recompute.log    # -> out.json
nice -n 19 taskset -c 30,31 python3 -I mech_tables_vfe.py <bank> .  > mech_tables.log  # -> mech_tables.json, mech_summary.json, mech_summary_va5163.json, mech_gen51_games.json
# cross-arm held-out CE: the lint-ci-pin python (CPU-only torch), code tree = the loop's pin worktree at 5bc99931f
CUDA_VISIBLE_DEVICES= nice -n 19 taskset -c 30,31 <lint-ci-pin python> -I -B run_mech.py mech_fork.py <pin tree> mech/<set dir> <SET> -- VFE60avg VA60avg VF60avg VA63avg VA50avg
#   SET = "vset VFE 60" | "vset VA 60" | "held15"     (run_ce.sh runs the three in turn)
<lint-ci-pin python> -I mech/contrast_vfe.py mech/contrasts.json vfe60_heldout=mech/vsetVFE60/per_row.npz va60_heldout=mech/vsetVA60/per_row.npz fixed_k15=mech/held15/per_row.npz > mech/contrasts.txt
```

- `run_mech.py` and `mech_fork.py` are byte-identical to the VF verdict's copies (`03e19659…`, `b9ce53ed…`).
- `mech/contrast_vfe.py` is the VF verdict's `contrast_vf.py` with VFE's contrast pairs (one constant) and its
  docstring.
- `mech_tables_vfe.py` departs from the record's prescription of "one constant". It is the VF verdict's
  `mech_tables_vf.py` with three changes:
  - `run_VF` → `run_VFE`;
  - the collect check's game count 5,376 → 7,680, without which the copy refuses VFE's generations;
  - VA 61–63 also read, with a VFE 51–60 against VA 51–63 block appended.
  - Each change is marked in the file.

Bank directory `analysis_vfe_verdict_20261211/` (read-only; `SHA256SUMS` sha256 `1f27be4cc16abbe2433284d2458c696fa3105f40f440cc5618af90fa6e626038`, 25 entries, which also cover README.txt, the per-set logs and the summary.json files):

| File | sha256 |
|---|---|
| `mech/contrast_vfe.py` | `1a4a7bf356bb513499dd929bf36b9a18878f81ccd6e5c8c7522625b371a38393` |
| `mech/contrasts.json` | `acecea35c82d77fdc62a7624d350e286d19a16e8a094d03a6a3145f74d3dc053` |
| `mech/contrasts.txt` | `8a7f322ae4b3bbbe4e04f2a2e18275292339e4a00855ce3df4ea0320b27f2758` |
| `mech/held15/per_row.npz` | `de679ef07fcccfeb23ca8926e27fbb44f399c3984729bc402289a093c8a61365` |
| `mech/vsetVA60/per_row.npz` | `8ea309b1f0a5aac01a74f3a2ea5ae28072106fcabc1aad2c720e66caec8d8953` |
| `mech/vsetVFE60/per_row.npz` | `cd4154cb467f84d31d577a4053f682818840f6a7fbf75a47262ec93df242deab` |
| `mech_fork.py` | `b9ce53ed2c0958cc5b835fc830b2c536ddab458b423d098990e578070db521ec` |
| `mech_gen51_games.json` | `5a27a081d45b59b748c253fb2b6fd41ed8b250b898a513a07acf20ace4f83475` |
| `mech_summary.json` | `8ce21a44ae9ea7e4028f36d3d15bdbe7bfdaad2fa965b2ebfb2b5ad52d9549fd` |
| `mech_summary_va5163.json` | `b08878c4223b528b1f6567964b0aa2d10e37632e274d3d30ecf905c38e871865` |
| `mech_tables.json` | `4d7f3dce2f3ccdbc2b83a69e482218162e0d11d6ae239c1e5f02c1825308c548` |
| `mech_tables.log` | `89f9863d3fee7f7327f13cf6229d4ebb14b9503a3a3226d4558283c614ee155c` |
| `mech_tables_vfe.py` | `4d6433cdc8364df897ef7d8b646c478f58515978d30ec9eae3461ed82be79ce6` |
| `out.json` | `e758ad0d0436618fcc96ecc558ffe27c0faee0b160cc471383a3160ef63f021e` |
| `recompute.log` | `c7fc92cc2ad97449ff2311d7cee4f90b79740aefc3fa750ccb2dc2108f101582` |
| `recompute_vfe.py` | `0bf4d0ca71be4de39feff57657c55ff0f7dfee75ed4025ff945b1014fc8bd7ad` |
| `run_ce.sh` | `5cc632944ea1791b3a6c2b49cdf7b4cc53994c6ddd885b4c5968562682490e05` |
| `run_mech.py` | `03e196595d0a42231d7da8fd0dc6626fa4ddfd6a48cee6baa43e8b9071e7f512` |
