# 2026-12-10: RL — depth at equal cost from the fork point: VD60 against VA67 (registered; ran 2026-12-11 02:51–10:13; **READ 2026-12-11: NOT RESOLVED** — VD60 − VA67 +12.2 [−1.5, +25.9] at 100 sims vs e1750, +9.0 [−5.1, +23.1] at 256 vs e2050; cost check 1.049, within ±5 %)

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator starts the driver after this PR is
merged and its files are installed. The driver refuses while any other bank stage or driver is running. It does not
need arm VF or arm VS10 to have finished cleanly; neither may be running.

**What this decides.** This is a decision about the **base recipe** (100-sim or 256-sim full searches in collect). It
is **not a strength claim** for either line, and the rule's words say so.

**Why this run exists.** The fork ([after VA extension 3](2026-12-10-rl-scratch-gumbel-after-va-extension-3.md))
trained arm VD (256-sim full searches) and arm VA (100 sims) for 10 generations each from VA50, and read NOT RESOLVED:
VD60 − VA60 +16.4 [−8.0, +40.8] at 100 sims, +47.6 [+23.3, +71.8] at 256. That was equal generations, not equal cost.
VD spent more GPU time per generation: 1.33× on the whole-generation measure and 1.69× on collect + train alone. The
fork's reviewer found that the cost-adjusted advantage at 256 sims holds only below a cost ratio of about 1.44, which
lies between the two measures. The coordinator's decision there committed the next record to a fixed 100-sim sample
size and an equal-GPU-hour comparison.

**Design history.** A first design (VD 61–70 against VA 61–73 at equal *new* hours) was dropped before anything was
built into the bank, for three reasons:

1. VD70 − VA73 is not equal cost from the common ancestor. VD60 starts with a head start bought with about 0.92
   extra GPU-hours.
2. Its 13-generation count used the whole-generation measure. That measure counts the loop's monitoring matches
   (about 8.8 min per generation for both arms) as cost, which pulls the ratio toward 1 and favours VD.
3. No disjoint second opening set exists in the book (see Openings).

This record is the coordinator's replacement: equal cost **from VA50**, on the measure **least favourable to VD**.

## Equal cost from VA50 (from the loops' own timelines)

Minutes from each generation's `collect+train start` line to its `collect+train end rc=0` line in
`run_V{A,D}/timeline.txt` (collect + train only). For comparison, the whole-generation measure runs to `done:` and
includes the loop matches.

| Arm, generations | collect + train | whole generation |
|---|---|---|
| VD 51–60 | **135.2 min** (13.52 a generation) | 223.0 min (22.30) |
| VA 51–60 | 79.9 min (7.99 a generation) | 167.7 min (16.77) |

- **Collect + train:** VD60 cost 135.2 / 7.99 = 16.9 VA generations from VA50. 17 VA generations ≈ 135.8 min, so the
  equal-cost VA net is **VA67** (VA 61–67 = 7 generations). The realised check is reported with the readout (see
  Reported only).
- **Whole generation:** VD60 cost 223.0 / 16.77 = 13.3 VA generations, so the equal-cost net is **VA63**. This is
  reported only.
- **The fork already paid for VD 51–60.** This record trains **only VA 61–67**, with VA's recipe unchanged, and reads
  the existing VD60 against VA67. No VD generation is trained.
- **Equal cost is defined at the fork's measured rates.** VA67 is the registered net whatever VA 61–67 realise.
- **Realised check (pre-stated).** The rule sums the realised collect + train minutes of VA 51–67 and compares them
  with VD 51–60's 135.2 min. If the ratio VA / VD falls outside **±5 %** (0.95–1.05), the word stands, but `rule`
  writes a `COST CAVEAT` line beside it and `cost_caveat: true` into `rule.json`, and the verdict must state that
  caveat next to the word. Within ±5 % the line reads `cost check: … (within +-5 %)`.
- **How minutes are counted.** Every attempt of a generation counts. A failed attempt (`collect+train end rc=N`,
  N ≠ 0) adds its own start-to-end minutes, and the successful attempt is timed from its own start; idle time between
  attempts is not counted. Probe: start 08:00, end rc=1 08:06, start 08:30, end rc=0 08:38 → 14.0 min. The old parser
  gave 8.0, and a mutant restoring it is killed. Generations 51–60 of both arms had no retries, so the table above is
  unchanged.

## Arms and pins

- **VA 61–67.** `launch_scratch_VA.sh` (sha `3c798d1b…`, the file VA ran generations 17–60 with) with `ARM=VA` and
  `MAX_GEN=G` for G = 61 … 67. Only `MAX_GEN` rises: same recipe, pin and averaging as the fork's VA.
  - Pin `5bc99931f` (worktree `rl-scratch-gumbel-pin-7617972af-wavg2`). This is a continuation, not a pin move.
  - The launcher refuses any other HEAD. Tested on a copy whose only edits are the bank path, the worktree path and an
    exit after the pin check: rc 9 `REFUSED: … is not at 5bc99931f…` on another checkout; it passes on the real
    worktree.
  - The loop also refuses an edited `simple_rl_loop.py`, which is pinned in `run_config.json`.
  - The driver checks every generation's train and collect manifests for `git == {sha: 5bc99931f…, dirty: false}`.
    Mutant `g_pin` shows this check fires.
- **VD60.** The fork's net, unchanged: run_VD generation 60, `model_avg.pt` sha256 `90136509e337…`, trained at the same
  pin. The driver re-validates VD 51–60 with the fork's checks before anything runs, including VD's realised root
  visits and the cross-check against VA's same generations.
- **VA60** sha256 `9f6457863cc2…` (pinned).

## Yardstick

- Ladder 2's settings, unchanged:
  - match pin `e1ee5c606`, `scripts/bt4_node_odds_match.py`;
  - Stockfish `2764e7ef…` at `go nodes 4096` with `UCI_LimitStrength` / `UCI_Elo`;
  - seed 2026120814; threefold; 600 plies;
  - the loop arena's search at c_scale 1.0;
  - production Syzygy pair;
  - 100-pair chunks, both colours;
  - every cell checked by `anchor_rule.check`;
  - the paired delta method.
- Each pair uses its own opening row, and the RNG is `default_rng([seed, pair_offset])`. So a chunk is the same games'
  setup in any file whose rows agree.

### Openings: `openings_ladder3/ladder3_2400.jsonl`

- **sha256 `88f57a51eab63e9b5ee4c8564c769f66e72458660a5cc32305accee265540dcf`**: 2,400 rows, sealed.
- **Rows 0–799 are `ladder2_800.jsonl` byte for byte** (`c557de6f…`), the pairs VD60 and VA60 played in the fork.
  Their 32 sealed fork cells (both nets, both deciding rungs, pairs [0, 800)) are reused: validated, never replayed.
  The driver and the readiness check refuse unless the prefix matches.
- **Rows 800–2399** are 1,600 rows drawn without replacement by `random.Random(2026121101)` from the 2,980 rows of
  the 4,000-row EVAL split (`1d3d13ed…`) that are in none of main200, cal20 and ladder2_800. They are kept in the drawn
  order. Books 1 / 2: 1,507 / 93. (A 1,600-row version, sha `b4bb5a1e…`, was built for this PR's first head and never
  installed or used; it is superseded.)
- **Why these rows.** No row of the book is disjoint from ladder, calibration and training use at once:
  - EVAL is fully used: main200 200 + cal20 20 + ladder2_800 800 + 2,980.
  - Those 2,980 are exactly `openings_vs10cal/train.jsonl` (`d8be0059…`), arm VS10's Stockfish-share openings. The
    builder checks this.
  - TRAIN has been cycled through completely by VA's own loop (60 × 3,840 starts over 153,842 rows, cursor
    sampling).
  - The rows chosen overlap only VS10's Stockfish-share games. VA and VD never trained on them. No rung was calibrated
    on them; cal20 and extension 3's calibration used cal20.
- **GUARD (registered).** Rows 800–2399 must never be used to read a VS10-line net.
  - `deq_rule.py` refuses any net outside arms VA and VD, with ASCII digits only, in every plan and reader (`guard`).
    Probes: `VS12`, `VA６７` (full-width digits), `VA67x` and `va67` are refused; `VD60` is allowed. Rule mutants
    admitting `VS`, or Unicode `\d` digits, are each killed by a probe.
  - The driver's `net_sha` refuses any name other than `VA<g>` or `VD<g>`.
  - Any later record that reads a VS10-line net must not use these rows.
- **Builder:** `deq_rule.py openings EVAL VS10CAL LADDER2 OUT` (standard library). It sha-checks all three inputs,
  re-derives ladder 2's draw byte for byte, and checks:
  - the 2,980 = `openings_vs10cal`'s rows;
  - 2,400 distinct ids and lines;
  - no id shared with ladder2_800, main200 or cal20.
- **Position audit** (python-chess, scratch, CPU): the final positions of rows 800–2399 are 1,600 distinct positions.
  None of them equals a final position of ladder2_800, main200, cal20 or any of TRAIN's 153,842 rows. No TRAIN final
  position lies on any of their lines.

### Rungs and fallback

- The fork's rung plan, checked against `run_VAnext/rule.json` `rung_plan` (the driver refuses otherwise):
  - 100 sims: deciding rung **e1750**, fallback **e1900**;
  - 256 sims: deciding rung **e2050**, fallback **e2200** (extension 3's frozen secondary rungs, calibrated on VA40).
- A depth is read on its deciding rung only if **both** VD60 and VA67 score in [0.25, 0.75] over **all 2,400 pairs**
  there. Otherwise both play all 24 chunks of the fallback rung, and the fallback decides if both are in band there.
  Failing that, the depth is UNREAD.
- **Expected:** e1750 decides at 100 sims (VD60 0.585 there in the fork; VA67 about 0.59) and e2050 at 256 (VD60
  0.692, VA67 about 0.66). The fallback is expected only if the new 1,600 rows are much easier for VD60 than the fork's;
  its cost is in the Cost table.

## Rule (pre-committed, mechanical): VD60 − VA67 through Stockfish, both depths co-primary

2,400 pairs per depth (4,800 games per net per depth). Words, the first that holds:

| Word | Condition | Consequence (registered) |
|---|---|---|
| **UNREAD** | a depth has no rung with both nets in band over all 2,400 pairs | nothing changes; the coordinator decides; no third depth run from this record |
| **DEEPER WORSE AT EQUAL COST** | UB95 < 0 at **either** depth | the 100-sim recipe stays the base; VD is dropped; the main line is VA67 |
| **DEEPER AT LEAST AS GOOD AT EQUAL COST** | LB95 > 0 at 256 sims **and** LB95 > −15 at 100 sims (superior at the deeper evaluation, non-inferior at the shallow one) | 256-sim full searches become the base; the main line continues from VD60 and later arms fork from it; VD 61–70 as the next extension gets its own short record, written from this one's template |
| **NOT RESOLVED** | otherwise | the 100-sim recipe stays on cost; depth is unread; the main line is VA67; any further depth run needs a new record |

- **Precedence.** If both decisive conditions hold at once, DEEPER WORSE wins (it is checked first; the conservative
  word). That needs a 100-sim interval narrower than 15 Elo; the expected width at 2,400 pairs is about 28. Probe:
  `words -14 -1 5 40` → DEEPER WORSE AT EQUAL COST. A mutant swapping the two checks is killed by that probe.
- Strict inequalities. Boundary probes (`rule_mut.sh`):
  - LB100 −14.9 with LB256 +0.1 reads AT LEAST AS GOOD;
  - LB100 −15.0, or LB256 0.0, reads NOT RESOLVED;
  - UB −0.1 at one depth reads WORSE; UB 0.0 does not.

`deq_rule.py table`:

| VD60 − VA67 at 100 [LB95, UB95] | at 256 [LB95, UB95] | word |
|---|---|---|
| [-14, +20] | [+1, +35] | DEEPER AT LEAST AS GOOD AT EQUAL COST |
| [-16, +18] | [+5, +40] | NOT RESOLVED |
| [-10, +25] | [-2, +33] | NOT RESOLVED |
| [-40, -2] | [+10, +45] | DEEPER WORSE AT EQUAL COST |
| [-20, +15] | [-36, -1] | DEEPER WORSE AT EQUAL COST |
| [+5, +40] | [+20, +55] | DEEPER AT LEAST AS GOOD AT EQUAL COST |
| [-15, +20] | [+0, +35] | NOT RESOLVED |

### Power and the expected effect, stated plainly

- **Method.** SE scaled from the fork's realised 800-pair paired SEs (12.46 at 100, 12.37 at 256) by √(800 / n).
  Normal approximation, the two depths independent. Output of `deq_rule.py power`.
- **Pair count: 2,400 pairs per depth** (the coordinator's decision, on the reviewer's computation). SE ≈ 7.2 / 7.1.
  Against 1,600 pairs this costs 16 more chunk-pairs for the two primary nets, about 76 min.
- **Minutes per net** use the fork's realised start-to-next-start cell times (1.94 min at 100 sims, 2.80 at 256).

| pairs per depth | SE 100 / 256 | P(LB95 > −15 at 100), true 0 / +3 / +10 | P(LB95 > 0 at 256), true +15 / +22 / +35 | minutes per net (both depths) |
|---|---|---|---|---|
| 800 | 12.5 / 12.4 | 0.22 / 0.30 / 0.52 | 0.23 / 0.43 / 0.81 | 38 |
| 1200 | 10.2 / 10.1 | 0.31 / 0.42 / 0.69 | 0.32 / 0.59 / 0.93 | 57 |
| 1600 | 8.8 / 8.7 | 0.40 / 0.53 / 0.81 | 0.40 / 0.71 / 0.98 | 76 |
| 2000 | 7.9 / 7.8 | 0.48 / 0.63 / 0.89 | 0.48 / 0.80 / 0.99 | 95 |
| **2400** | **7.2 / 7.1** | **0.55 / 0.71 / 0.94** | **0.56 / 0.87 / 1.00** | **114** |

At 2,400 pairs, P(word) by the true VD60 − VA67 (each cell: WORSE / AT LEAST AS GOOD / NOT RESOLVED):

| true at 100 | at 256 +15 | at 256 +22 | at 256 +25 | at 256 +35 |
|---|---|---|---|---|
| −10 | 0.28 / 0.06 / 0.66 | 0.28 / 0.09 / 0.63 | 0.28 / 0.10 / 0.62 | 0.28 / 0.10 / 0.61 |
| 0 | 0.03 / 0.31 / 0.67 | 0.02 / 0.48 / 0.50 | 0.02 / 0.52 / 0.46 | 0.02 / 0.55 / 0.43 |
| +3 | 0.01 / 0.39 / 0.60 | 0.01 / **0.61** / **0.38** | 0.01 / 0.66 / 0.33 | 0.01 / 0.70 / 0.29 |
| +10 | 0.00 / 0.52 / 0.48 | 0.00 / 0.81 / 0.19 | 0.00 / 0.88 / 0.12 | 0.00 / 0.93 / 0.07 |
| +20 | 0.00 / 0.55 / 0.45 | 0.00 / 0.87 / 0.13 | 0.00 / 0.94 / 0.06 | 0.00 / 1.00 / 0.00 |

**The expected effect.** Over 51–60 VA gained +19.3 at 100 sims and +37.3 at 256 (VA60 − VA50), about +1.9 and +3.7
Elo a generation. If VA keeps that pace for 7 more generations, VD60 − VA67 is expected near **+3 at 100 sims and +22 at
256**:

- 16.4 − 7 × 1.93 = +2.9;
- 47.6 − 7 × 3.73 = +21.5.

At those values:

- the 100-sim non-inferiority (LB95 > −15) holds with probability about **0.71**. At 1,600 pairs it was a coin flip
  (0.53); it is still far from certain;
- the 256-sim superiority holds with probability about 0.87;
- the word is DEEPER AT LEAST AS GOOD with probability about **0.61** and NOT RESOLVED about **0.38**.
- With "LB95 > −15" and SE ≈ 7.2, the 100-sim condition passes only when the observed difference is above about −0.9.
  At a true difference of exactly 0 it fails about 45 % of the time. It behaves as "point estimate not below zero", not
  as a loose non-inferiority. The margin is kept at −15 on purpose: at −20 the chance of adopting depth when the truth
  is −10 / +22 rises sharply.

NOT RESOLVED keeps the cheaper recipe on cost and leaves depth unread. It does not close the question: any further
depth run needs a new record.

## Reported only (decides nothing)

- **VD60 − VA63**: equal cost on the whole-generation measure (ratio 1.33). Pairs [0, 800), on the rung each depth was
  read on. Expected near +11 / +36.
- **Session diagnostic (free; no extra cells).** The primary VD60 − VA67 split by rows **[0, 800)** (VD60's cells from
  the fork's session, VA67's from this run) and **[800, 2400)** (both nets from this run).
- **VD60 − VA60 on pairs [0, 1600)**: the fork's primary re-read on a larger sample. VA60 plays pairs [800, 1600); its
  fork cells cover [0, 800). This is a re-read and decides nothing.
- **VA67 − VA60**, pairs [0, 1600), with the extension rule's words: STILL IMPROVING (LB95 > 0 both) / PLATEAU (UB95 < +30
  both) / NOT RESOLVED. This is the plateau question for the main line.
- **Elo per GPU-hour** for VA67 − VA60, on both cost measures (VA 61–67's own hours).
- **Measured times:**
  - VA 61–67, both measures;
  - VD and VA 51–60, both measures;
  - the **realised equal-cost check**: VD 51–60 against VA 51–67 collect + train minutes and their ratio (plan 135.2
    / 135.8), with the ±5 % caveat (see Equal cost).
- **VA 61–67 loop matches.**
- **The fork verdict's mechanism readings for VA67.** These are run after the readout with the fork's reproduction
  scripts, CPU only, from a scratch copy, never from the bank directory:
  - cross-arm held-out CE with `mech_fork.py` **unchanged** (sha `b9ce53ed…`, via the byte-identical `run_mech.py`,
    code tree = the pin worktree at 5bc99931f): sets `vset VA 67`, `vset VD 60`, `held15`; nets `VA67avg VD60avg
    VA60avg`;
  - target entropy and KL(target‖prior) for VA 61–67 from each generation's collect `stats.json`. These are the fields
    `mech_tables.py` reads; its generation range is a constant, so a copy with `GENS = range(61, 68)` for run_VA only
    is needed;
  - `contrast_fork.py`'s contrast pairs are a constant, so a copy with (VD60avg, VA67avg) and (VA67avg, VA60avg) is
    needed.
  - Both copies change one constant each and are stated as copies.

No interim and no kill: no VD generation is trained. VA 61–67 is the main line's continuation if the 100-sim recipe
stays, and the control history if it does not, so no compute is wasted either way.

## Readiness, driver, recovery

**Stages** (`run_DEQ.sh`; each is resume-safe):

1. **Checks.**
   - The fork's word re-derived from its own sealed cells (rung, difference, NOT RESOLVED, `rung_plan`): exit 9
     otherwise.
   - VD60 and VA60 seals.
   - VD 51–60 (with realised visits and the cross-check) and VA 51–60 re-validated with the fork's checks: exit 12.
   - The 32 fork cells checked with `anchor_rule.check` against ladder2_800's sha.
   - `openings-ok`.
   - Ladder pin, Stockfish sha and `run_anchor/PIN` (real run only).
2. **VA 61–67.** One launcher call per generation. Then the loop's step match must be DONE, and the fork's validity
   checks run for VA 61 … G, plus `collect settings sims 100, collect_procs 6`.
3. **Decision.** The primary cells, chunk by chunk (VD60 chunks 8–23, VA67 chunks 0–23, deciding rungs). Then the
   fallback rung of any depth where VD60 or VA67 is out of band. Then **every DONE cell is re-checked**: all of
   `run_DEQ/cells`, plus the fork's 32. A DONE directory whose name is not a cell this run can play is refused. Then
   the rule, which writes `run_DEQ/rule.json` and logs `DEQ: deciding: … depth-at-equal-cost rule (mechanical): <WORD>`
   and the cost check or `COST CAVEAT` line.
4. **Reported.** The reported-only cells: VA63 chunks 0–7; VA60 chunks 8–15, or 0–15 if a fallback rung decided; on
   the rung each depth was read on. Then every DONE cell is re-checked again, then `report`, and the final line
   `DEQ: finished: …`.

**A cell that already carries DONE is never trusted.** When the plan reaches it, it is re-checked with
`anchor_rule.check` (exit 12 if it fails), and it is re-checked again before the rule and before the report. This
closes the reviewer's finding: a pre-seeded stale VD60 cell (wrong net sha, 64 sims, ladder 2's openings sha, another
git head, P(win) 0.74) moved the deciding reading by 9.5 Elo with exit 0 at the first head. It now exits 12.

**Exit codes:**

| Code | Meaning |
|---|---|
| 0 | done, or STOP_ALL |
| 1 | a stage failed (loop short, match failed, rule / report failed) — retryable |
| 3 | not ready (another stage running, PR not merged, a file differs) — retryable |
| 8 | GPU not idle through every retry — retryable |
| 9 | refused input (the fork's outputs disagree with its cells or do not read NOT RESOLVED, a seal, the openings file, a dry-run override on the registered bank) |
| 12 | INVALID (a generation or a cell is not the registered thing) |

**Behaviour:**

- **GPU gate:** `memory_ceiling` from the ladder pin plus three idle `nvidia-smi` samples before every cell, and the
  launcher's own gate for every generation. The match's rc 8 is retried after the gate, up to 20 times.
- **Markers:** STOP_ALL is honoured before every stage.
- **Resume:** a rerun replays only an unfinished cell (moved to `.partial_<UTC>`) and resumes the loop where it stopped.
- **Readiness** (`check_DEQ_ready.sh`, run before every stage):
  - the launcher, rule, ladder files and openings files are the registered ones;
  - both worktrees are at their pins, clean;
  - VD60 / VA60 are sealed;
  - the fork has finished (`VA next: finished` in arms.log) and its rule.json parses;
  - this PR is merged; no STOP_ALL;
  - **no other bank stage running**: no live `run_*/launcher.pid` except run_VA's, no live `arms_*.pid` except
    `arms_DEQ.pid`, and no other process running a bank `*.sh` / `*.py`. A stale pid file naming a dead process
    (`arms_K.pid` today) does not block.
  - It does **not** require VF or VS10 to have finished cleanly.

**For the coordinator's waiter (outside the bank):**

- Start `run_DEQ.sh` by absolute path once both conditions below hold:
  - **(a)** no `arms_*.pid` and no `run_*/launcher.pid` in the bank names a live process (test `/proc/<pid>`, not the
    file's existence; `arms_K.pid` is stale);
  - **(b)** `arms.log` has a line containing `VS: finished:` (`… arm VS10 rule line above; …` or `… arm VS10 KILLED
    at the interim`), **or** VS10's waiter process has exited. It exits when its 8-try loop gives up or its 16 h wait
    ends, so this arm cannot stall when VF or VS10 ends uncleanly.
- The earlier "arms_VS.pid was seen live and then dead" condition is withdrawn. It could stall for ever: if VF ends
  uncleanly, VS10's driver exits 3 within seconds on every retry and might never be seen live.
- Retry on rc 1, 3 or 8, bounded. Stop on 0, 9 or 12.
- The driver's own lines start `DEQ:` in arms.log. Its pid file is `arms_DEQ.pid`; launcher output goes to
  `launch_DEQ.out`; outputs to `run_DEQ/`.

**VS10 and VF are not disturbed by run_VA moving to 67.**

- Nothing in `run_VS.sh`, `vs10_rule.py`, `prepare_run_VS.sh`, `run_VF.sh` or `va_vf_rule.py` reads run_VA's latest
  generation or its timeline tail. They read generation-pinned files:
  - VA50's train manifest and VA51's collect manifest;
  - VA's same generation, 51–60, in their validity checks;
  - the fork's sealed cells in `run_VAnext`;
  - `gen_minutes(run_VA)`, whose default range is 51–60.
- `prepare_run_VS.sh` copies run_VA generations 0–50, `probe.npz`, `run_config.json` and arenas g0001–g0050.
  `run_config.json` is unchanged by VA 61–67: the driver's validity check requires exactly VA's three recorded changes
  after every generation.
- So no strict ordering is needed for correctness. The waiter queues this run after VS10 so that the GPU runs one
  stage at a time.

**Recovery.** No live-deployment change. Everything is in the bank. If INVALID or refused, the coordinator decides.
A rerun after rc 1/3/8 resumes.

## Cost (from the fork's realised timings)

| Stage | Estimate |
|---|---|
| Stage 1 checks (VD shards for 10 generations, cell checks) | ≤ 5 min |
| VA 61–67: two long generations (61, 66, with the extra loop matches; the fork's 51 / 56 took 24.6 / 23.5 min) and five short; 122.8 min expected, plus about 1 min of driver overhead each | ≈ 130 min |
| Primary cells: 40 chunk-pairs (VD60 16, VA67 24) × (1.94 + 2.80 min, the fork's realised start-to-next-start) | ≈ 190 min |
| Re-checks before the rule and the report | seconds |
| **Decision available at** | **≈ 5.4 h** |
| Reported cells: VA63 8 + VA60 8 chunk-pairs | ≈ 76 min |
| **Total without a fallback** | **≈ 6.7 h** |
| If the 256-sim fallback is needed (VD60 + VA67 × 24 at 2.80; reported cells move to e2200) | + ≈ 157 min |
| If the 100-sim fallback is needed | + ≈ 109 min |

## Dry runs (CPU only; stub bank; the real driver, readiness check and rule file)

- **The stub bank.** It is the fork's finished stub bank, with these changes:
  - VD60 / VA60 `model_avg.pt` are read-only symlinks to the real sealed files (the driver pins their shas);
  - the fork's VD60 / VA60 cells are replayed by the fake match on fixtures that make the fork read NOT RESOLVED
    (+14.3 [−10.2, +38.9], +50.8 [+26.7, +74.8]);
  - the timelines carry `collect+train end` lines;
  - the ladder3 file is installed.
- **What runs.** A fake loop writes VA 61–G; a fake match writes the files `anchor_rule.check` reads. Each run is
  `harness.sh` with `nice 19`, two cores, no GPU.
- Every row below is a fresh copy of the bank.

| Case | Exit | Observation |
|---|---|---|
| clean (VA67 fixtures 0.57 / 0.62) | 0 | 7 generations, 80 primary + 32 reported cells; 112 cells re-checked before the rule, 144 before the report; +25.3 [+11.0, +39.6] / +64.8 [+49.8, +79.7] (SE 7.3 / 7.6) → DEEPER AT LEAST AS GOOD; cost check 135.8 / 135.2 = 1.005 (within ±5 %); session diagnostic and re-reads logged |
| VA67 0.68 at 100 | 0 | −60.8 [−75.5, −46.1] → DEEPER WORSE |
| VA67 0.61 / 0.70 | 0 | −3.9 [−18.3, +10.4] / +3.6 [−11.6, +18.8] → NOT RESOLVED |
| VA67 0.78 on e2050 | 0 | "256 sims: … leaves [0.25, 0.75]"; 48 e2200 secondary cells; read on e2200 +27.0 [+13.3, +40.7]; reported VA60 (16) and VA63 (8) on e2200 |
| VA67 0.80 on e2050 and e2200 | 0 | 256 UNREAD → UNREAD |
| **the reviewer's stale DONE cell** pre-seeded as `e1750_VD60_s100_c8` (net sha `ff…`, 64 sims, ladder 2's openings sha, another git head, P(win) 0.74) | 12 | `INVALID cell e1750_VD60_s100_c8 (already DONE, re-checked)`, naming the sha, sims and opponent fields; the cell is never read |
| a stale DONE cell the plan never reaches (`e1900_VA67_s100_c2`, same defects) | 12 | `INVALID before the rule: cell e1900_VA67_s100_c2` |
| a DONE directory that is not a cell this run can play (`e1750_VS67_s100_c3`) | 12 | `INVALID before the rule: REFUSED: … carries DONE but is not a cell this run can play` |
| VA collect + train 9.5 min a generation (`STUB_CT_MIN`) | 0 | `COST CAVEAT: … VA / VD 1.083 OUTSIDE +-5 %: the word stands; …` beside the word; `rule.json` `cost_caveat: true` |
| generation 64 with a failed 6-min first attempt (`STUB_RETRY`) | 0 | generation 64 counted 14.0 min (6 + 8) |
| invalid cell (STUB_BAD_CELL), then rerun | 12, then 0 | the rerun re-checks the 9 DONE cells, replays only the bad one (103 new = 112 − 9) and finishes |
| STOP_ALL | 0 | "STOP_ALL present before start" |
| not ready | 3 | "not ready (start)" |
| loop fails at 63 / generation 62 without its step match | 1 / 1 | "VA stopped short at generation …" |
| dry-run override on the registered bank (DQ_DRY, DQ_FAKE_MATCH); unregistered check file | 9 / 9 / 9 | nothing written to the bank |

**Validity mutants.** Each breaks one check and must give exit 12 with that check's name logged.

- **VA generation 61** (fake loop `STUB_MUT=<name>:61`), all 14 PASS:
  - value-head ratio; realised_w_wdl; weight_average settings; presentations; model_avg sealed; average points;
    average sha;
  - train restored the raw model; collect played the average; pin; VA collect sims / procs;
  - step match reference; avg-vs-raw candidate; run_config changes.
- **Stage 1** (pre-run mutation of generation 55), all PASS:
  - VD collect settings; VD SearchConfig; rows_by_search_budget; **realised root visits (100 instead of 256)**;
  - cross-check train settings; cross-check collect settings; cross-check starts.txt;
  - VD run_config changes; a VA 51–60 value-head ratio.
- **Fork outputs and seals**, all PASS:
  - rule.json word → 9; rule.json difference → 9; rung_plan → 9;
  - a fork cell's games flipped → 9 (DISAGREE);
  - a fork cell's openings sha → 12;
  - VD60 seal → 9; the ladder3 file → 9; the ladder2 prefix → 9.
- **Stale cells:** the three stale-cell rows above, each → 12.

**Readiness mutants** (`check_DEQ_ready.sh` on stub banks), all PASS:

- READY on the clean stub.
- NOT READY for each of:
  - launcher edited; rule edited; anchor_rule edited; ladder3 edited;
  - VA60 seal;
  - no fork-finished line; rule.json missing;
  - PR not merged; PR placeholder;
  - STOP_ALL;
  - live `arms_VS.pid`; live `run_VF/launcher.pid`; a live process running a bank script;
  - a dry-run override on the registered bank.
- READY with a stale `arms_K.pid` and with run_VA's own `launcher.pid` live.

**Rule-code mutants** (`rule_mut.sh`; each applied to a scratch copy and discarded), all 10 KILLED by a probe:

- non-inferiority margin −15 → −20;
- WORSE at either → both;
- `>` → `>=` at 256; `>` → `>=` at 100;
- AND → OR;
- `<` → `<=` in WORSE;
- **the two decisive checks swapped** (killed only by `-14 -1 5 40`);
- the guard admitting `VS`;
- the guard on Unicode `\d` (killed by `VA６７`);
- `gen_minutes` dropping a failed attempt (14.0 → 8.0).

One equivalent mutant (`start.setdefault` for `start[g] =`) is behaviourally identical, because a failed attempt pops
its start. It was dropped from the list, not counted as killed.

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; installed after review; none launched)

| File | sha256 | Mode |
|---|---|---|
| `run_DEQ.sh` | `1ea705dabf770ddbb29b9be26e2b9a20788281ef44680aab19bcc061caef3f8b` | 0555 |
| `check_DEQ_ready.sh` | `a28371952aa22ceae9c768ffc76ff78fb03d47416780e77121927f121a898a4a` | 0555 |
| `deq_rule.py` | `901268c3110c5dee6fc5e44706524c4f4e3333e6bde9bd6b0267aa4b24003cb1` | 0444 |
| `openings_ladder3/ladder3_2400.jsonl` | `88f57a51eab63e9b5ee4c8564c769f66e72458660a5cc32305accee265540dcf` | 0444 |

- **Unchanged, verified by readiness:**
  - `launch_scratch_VA.sh` `3c798d1b…`
  - `ladder2_rule.py` `50f62394…`
  - `anchor_rule.py` `e0eb86a7…`
- `check_DEQ_ready.sh` carries `REC_PR=1913` (this PR). `run_DEQ.sh` verifies `check_DEQ_ready.sh`'s sha at its start. That check verifies `deq_rule.py`, the ladder files,
  the openings file and the launcher.
- Stub-test scripts (`harness.sh`, `fake_loop_deq.py`, `mutate_pre.py`, `mut_*.sh`, `rule_mut.sh`, `ready_mut.sh`,
  `audit_pos.py`) are kept with the analysis at install, not in the bank root.

## Confounds and limits

- **Sequential, not concurrent.**
  - VD60 was trained in the fork (2026-12-10); VA 61–67 train after VS10 / VF.
  - VD60's cells for pairs [0, 800) were played in the fork's session. Its pairs [800, 2400), and every VA67 cell, are
    played in this run. The session diagnostic (reported) splits the primary at row 800.
  - Same pins, Stockfish binary, node-limited opponent, seed and settings, so time of play enters only through
    run-to-run nondeterminism.
  - Within this run the two nets play each new chunk back to back.
- **One seed per arm.** VD60 is one 10-generation run; VA67 is one continuation.
- **The cost measure.** Collect + train is the measure least favourable to VD. On the whole-generation measure the
  equal-cost net is VA63 (reported). Neither measure counts the GPU time of the outside reading itself.
- **The non-inferiority margin** (−15 at 100 sims) is the coordinator's choice, fixed here before any VA61+ data
  exists. With SE ≈ 7.2 it behaves close to "the point estimate is not below zero" (see Power).
- **The new 1,600 rows** are VS10's Stockfish-share openings: the same book and split, but a different subset from
  the fork's pairs. VD60 − VA60 on pairs [0, 1600) and the session diagnostic (both reported) show whether the new
  rows read the contrast differently.
- **Realised cost.** Collect time depends on what else runs on the host. Equal cost is defined at the fork's rates;
  outside ±5 % realised, the word carries the COST CAVEAT.
- **Fit, calibration and throughput are not read as strength.** The word is about the base recipe at equal cost on
  this ruler, a node-limited, limiter-handicapped Stockfish at two search depths.

## Verdict (2026-12-11): **NOT RESOLVED** by the registered rule

The driver ran 2026-12-11 02:51:35 → 10:13:58 in two attempts.

- **Attempt 1** played VA 61–67 and 76 of the 80 primary cells. At 08:28:31, before cell `e1750_VD60_s100_c23`, the
  readiness check refused, and the wrapper logged `run_DEQ attempt 1 rc=3` (not ready, retryable). The cause was a
  coordinator queue process (its script lives outside the bank) whose working directory was in the bank and which
  carried a bare `queue_vs2.sh` argument. No such file exists in the bank. The "no other bank script running" guard
  resolves a bare relative `*.sh` argument against the process's working directory, so it counted the process as a
  running bank stage.
- **Attempt 2** started ten minutes later (08:38:32). It re-derived the fork's word, re-validated VD 51–60 and
  VA 51–60, and re-checked the fork's 32 cells. The loop found VA 61–67 already finished and trained nothing. It then
  played the last 4 primary cells, re-checked every cell, wrote `run_DEQ/rule.json` at 08:51:48, played the reported
  cells and finished with `run_DEQ attempt 2 rc=0`.

Both nets were in band on the deciding rungs over all 2,400 pairs (e1750 at 100 sims, e2050 at 256), so no fallback
rung was played.

**The word, with the cost check beside it (as registered):** VD60 − VA67 reads **NOT RESOLVED**. The cost check reads
*within ±5 %*: VA 51–67's realised collect + train is 141.7 min against VD 51–60's 135.2, a ratio of **1.049**
(`cost_caveat: false`).

- **The cost check passed by 10 seconds.** The exact minutes are 141.733 and 135.150, a ratio of 1.04871. The
  ±5 % limit is 141.91 min, so VA 51–67 ran 0.17 min under it.
- **Where the 6.6 min over VD's 135.2 sit (arithmetic, reported only).** VA 61–67 ran at 33.1 k simulations per
  second against VA 51–60's 35.5 k (see Cost). At 35.5 k, VA 61–67's collect would have taken about 3.1 min less, a
  ratio of about 1.026. VA 61–67 also played longer games, with more rows and more updates per generation.

**Registered consequence (verbatim):** "the 100-sim recipe stays on cost; depth is unread; the main line is VA67; any
further depth run needs a new record".

**What the word says, and what it does not say:**

- **It is not DEEPER AT LEAST AS GOOD.** That word needs LB95 > 0 at 256 sims and LB95 > −15 at 100. At 256 the lower
  bound is −5.1.
- **It is not DEEPER WORSE.** That word needs UB95 < 0 at either depth. Both upper bounds are above +23.
- **No strength claim either way.** Both point estimates favour VD60 (+12.2 at 100 sims, +9.0 at 256). Neither is
  outside its error bars.
- **Against the expectation.** The record expected about +3 at 100 sims and +22 at 256. The realised readings sit
  above that at 100 and below it at 256.
  - On one like-for-like pair set, [0, 1600), which VD60, VA67 and VA60 all played (`r1_likeforlike.py`, reported
    only):
    - VD60 − VA60 reads +23.5 / +44.1;
    - VA67 − VA60 reads +16.6 [+0.1, +33.1] / +39.0 [+22.3, +55.6];
    - VD60 − VA67 reads +6.9 [−10.1, +23.9] / +5.2 [−11.7, +22.1].
  - The record assumed VA would gain 7 × 1.93 = +13.5 at 100 and 7 × 3.73 = +26.1 at 256 over generations 61–67.
    Both lie inside VA67 − VA60's intervals. So a faster VA pace at 256 is not established.
  - VD60 − VA60 on the new rows [800, 1600) against the fork's rows [0, 800) differs by +14.1 [−19.5, +47.8] at 100
    and −6.9 [−41.4, +27.5] at 256. That is not resolved either.
  - Why the realised readings differ from the expectation is not resolved.

### How the numbers here were checked

I recomputed every number below myself from the sealed per-game rows, using a standard-library script
(`recompute_deq.py`) that imports no bank code. It read:

- the cells' `games_*.jsonl`: this run's 112 cells, the fork's 32 reused cells, and extension 3's VA50 cells (for
  one extra reported line);
- the loop arenas' `games.jsonl`;
- the loops' `timeline.txt`, collect `stats.json` and train manifests;
- the driver's lines in `arms.log`, for timings and the start / done audit.

Each cell is checked before it is read:

- its `checkpoint_sha256` equals its net's sealed train-manifest `model_avg` sha;
- its openings sha is ladder2_800's for fork and extension-3 cells, and `88f57a51…` for this run's;
- its `pair_offset` and simulations are the ones its name says;
- every pair has both colours.

No game was unresolved.

The method is the fork's:

- **Pair score:** the mean of the two colours.
- **Elo:** 400·log10(m/(1−m)).
- **Paired differences:** by opening pair, with the delta method.

**Result:** every level, difference, standard error, band check, the word, the cost check, every reported-only line,
the Elo-per-GPU-hour lines and the loop matches agree with the driver's lines to 0.1 Elo. I found no disagreement
with the log.

A percentile bootstrap over opening pairs (2,000 resamples, seed 2026121101) gives:

- **100 sims:** [−2.1, +26.3];
- **256 sims:** [−5.6, +22.6].

Both bootstrap intervals contain 0, as the delta-method intervals do.

### Deciding readings (VD60 − VA67, 2,400 pairs per depth, Stockfish at `go nodes 4096`)

| Depth (rung) | VA67 score | VD60 score | VD60 − VA67 | SE | rule's condition |
|---|---|---|---|---|---|
| 100 sims (e1750) | 0.5716 (+50.1) | 0.5886 (+62.3) | **+12.2 [−1.5, +25.9]** | 7.0 | LB > −15 ✔ (non-inferior) |
| 256 sims (e2050) | 0.6799 (+130.9) | 0.6910 (+139.8) | **+9.0 [−5.1, +23.1]** | 7.2 | LB > 0 ✘ |

All four scores are in [0.25, 0.75]. The 256-sim superiority condition fails, so the word is NOT RESOLVED.

### Integrity

**The fork's 32 cells (the reviewer's residual R1).**

- `run_VAnext/cells` holds exactly 32 cells named VD60 or VA60, all DONE: chunks 0–7 on e1750 and e2050, with no
  cell on a fallback rung. The directory holds 48 cells in all; the other 16 are VD55 and VA55 interim cells, which
  the driver never reads.
- The sha256 of the sorted listing (one name per line, with a trailing newline, as `ls | sort | sha256sum` writes it)
  is `da90cbfcea529a166c9bbc061cedf3d82e340a55e22e24218dcb18396dd9132c`. **It equals the value recorded at install.**
- No file in those 32 cells was modified after the fork finished (2026-12-10 19:47:19).
- Their scores reproduce the fork verdict's: VD60 0.5847 / 0.6919, VA60 0.5616 / 0.6306.
- The driver logged "32 sealed fork cells are valid … not replayed" in both attempts. Its re-checks before the rule and
  before the report each covered "every DONE cell in run_DEQ/cells and the fork's 32" (112 and 144 cells).

**Across the 08:28:31 stop: no cell was replayed or altered.**

- `run_DEQ/cells` holds 112 cell directories, each DONE:
  - VD60: 16 + 16;
  - VA67: 24 + 24;
  - VA63: 8 + 8;
  - VA60: 8 + 8.
- Every one has **exactly one** `start` line and **one** `done` line in `arms.log`. 76 finished before the stop, 36
  started after the restart, and none straddles it.
- The last cell before the stop finished at 08:28:30 (`e2050_VA67_s256_c22`). The first cell after started at 08:41:11
  (`e1750_VD60_s100_c23`).
- No file in any cell was modified more than 60 s after its own `done` line.
- There is no `.partial_*` entry anywhere under `run_DEQ`. The driver moves an unfinished cell there on resume, so
  none existed.
- VA 61–67 were not retrained. `run_VA/timeline.txt` has no `collect+train start` after 05:15, and no file in
  `gen_0061`–`gen_0067` or their arenas was modified after 05:16:30. On resume the loop re-printed its earlier `done:`
  lines and its `MAX_GEN … reached` lines, nothing else.
- The games-file sha256 of each of the 112 cells, with its start and done times, is in `cell_digests.txt`. Two
  digests refer to this list:
  - **`e0b051b5…`** (in the Reproduction table and `SHA256SUMS`) is the sha256 of the file `cell_digests.txt` itself,
    one `name sha start … done …` line per cell;
  - **`d055a26a468a75837c1523877da53af505f71f1b18b3ac9b9db893e2f816e7cc`** is the sha256 of the same 112 `name sha`
    lines without the times (`out.json`, `deq cells` → `digest_list_sha256`).
- There were three match GPU-gate refusals (rc 8): `e1750_VA67_s100_c8` in attempt 1, and the two 100-sim c23
  cells in attempt 2. Each succeeded on its first retry, inside the same start / done pair.
- Every games file of the 144 cells read has exactly 200 lines: 100 pairs × 2 colours, with no duplicate pair.

### Reported only (decides nothing)

Each line is a paired difference by opening pair on the deciding rungs (e1750 at 100 sims, e2050 at 256). The SE is
about 12 on 800 pairs and about 8.5 on 1,600.

| Reading | pairs | 100 sims | 256 sims |
|---|---|---|---|
| VD60 − VA63 (equal cost on the whole-generation measure) | [0, 800) | +32.9 [+8.9, +56.9] | +28.2 [+5.4, +50.9] |
| VD60 − VA67, session diagnostic: rows [0, 800) (VD60 from the fork's session) | [0, 800) | −0.4 [−24.5, +23.6] | +3.0 [−20.4, +26.4] |
| VD60 − VA67, session diagnostic: rows [800, 2400) (both from this run) | [800, 2400) | +18.5 [+1.8, +35.1] | +11.9 [−5.7, +29.6] |
| VD60 − VA60 (the fork's contrast re-read) | [0, 1600) | +23.5 [+6.7, +40.3] | +44.1 [+26.9, +61.4] |
| VA67 − VA60 (extension rule: **STILL IMPROVING**) | [0, 1600) | +16.6 [+0.1, +33.1] | +39.0 [+22.3, +55.6] |
| *added by this verdict:* VD60 − VA60 on the new rows only | [800, 1600) | +30.6 [+7.4, +53.7] | +40.7 [+16.2, +65.2] |
| *added:* VA67 − VA60, the fork's rows / the new rows | [0, 800) / [800, 1600) | +16.9 / +16.3 | +44.6 / +33.4 |
| *added:* VA63 − VA60 | [0, 800) | −16.5 [−39.9, +7.0] | +19.4 [−4.3, +43.1] |
| *added:* VA67 − VA63 | [0, 800) | +33.3 [+10.0, +56.7] | +25.1 [+1.6, +48.7] |
| *added:* VA67 − VA50 (VA50's extension-3 cells) | [0, 800) | +36.2 [+12.8, +59.6] | +81.8 [+58.8, +104.9] |
| *added:* VD60 − VA50 | [0, 800) | +35.7 [+11.9, +59.6] | +84.9 [+61.3, +108.5] |

How to read these lines:

- **VD60 − VA63 is larger than the primary.** That is consistent with VA63 being a weak snapshot:
  - VA67 − VA63 is +33.3 / +25.1;
  - VA63 − VA60 is −16.5 [−39.9, +7.0] / +19.4 [−4.3, +43.1], not resolved;
  - 61–67's loop steps against the previous generation range from −18 to +14.
  - One reported-only snapshot cannot separate a weak snapshot from a cost effect.
- **Session diagnostic.** On rows [0, 800), where VD60's cells come from the fork's session, VD60 and VA67 are level.
  On rows [800, 2400), where both nets were played in this run, VD60 leads by +18.5 / +11.9.
  - The two halves differ by 18.9 at 100 sims (SE about 15) and by 8.9 at 256 (SE about 15). Neither difference is
    distinguishable from chance.
  - The diagnostic also cannot separate session from opening set: rows 0–799 are ladder2_800, and rows 800–2399 are
    the VS10 EVAL draw. The two explanations are confounded by design.
- **VA67 − VA60 reads STILL IMPROVING** by the extension rule (LB95 > 0 at both depths). The 100-sim lower bound is
  +0.1, so that half of the condition only just holds. With VA50's own cells, VA67 − VA50 is +36.2 / +81.8. On the
  same pairs VD60 − VA50 reads +35.7 / +84.9: the two point estimates are about the same distance above the shared
  parent.

**What the VD60 − VA60 re-read on [0, 1600) is, and what it is not.**

- **What it is.** The fork's contrast (equal *generations*, VD60 against VA60) read on twice the fork's pairs. The
  800 new pairs come from this run's VA60 cells on rows 800–1599 and from VD60's primary cells there. On the new
  rows alone it reads +30.6 / +40.7, against the fork's +16.4 / +47.6 on the first 800. The halves differ by
  +14.1 [−19.5, +47.8] and −6.9 [−41.4, +27.5], neither resolved.
- **What it is not:**
  - **Not a registered deciding reading.** This record lists it under Reported only ("a re-read and decides
    nothing").
  - **Not a change to the fork's word.** The fork's word was NOT RESOLVED on its registered 800 pairs and stays so.
    The fork's table applied to 1,600 pairs would read DEEPER HELPS (both lower bounds above 0). But re-reading a
    closed contrast on a sample doubled after the readout is optional stopping. The fork registered 800 pairs, and
    the extra 800 come from a different opening source.
  - **Not an equal-cost comparison.** VD60 cost 1.69× VA60 on collect + train. The equal-cost question is this
    record's primary, and it reads NOT RESOLVED.

### Depth contrasts and a pooled reading (unregistered; not a claim)

These combine the two depths' per-pair influence values on the same 2,400 pairs. The two depths are nearly
uncorrelated per pair (r = −0.010).

- **VD60 − VA67, mean of the two depths:** **+10.6 [+0.8, +20.4]** (SE 5.0). The inverse-variance weighting gives the
  same (weight 0.516 on 100 sims). The bootstrap gives [+1.2, +20.6], with 1.6 % of resamples ≤ 0.
  - **This interval excludes 0, and it was not registered.** The rule was written as two co-primary conditions, with
    superiority required at 256. A pooled condition was not among its words, and reading one after the fact is a
    forking path. It is recorded here because the coordinator asked for it. It is a description of where the point
    estimates sit, not a finding.
  - **Where the point estimates sit (unregistered, not a claim):** both lean to depth, by about +10 (+12.2 at
    100 sims, +9.0 at 256). Neither is outside its error bars, and the registered rule decides.
- **(256) − (100) for VD60 − VA67:** −3.2 [−23.0, +16.6]. On the equal-cost contrast there is no sign that depth
  favours VD60 more at 256 than at 100.
- **For comparison, at equal generations, on pairs [0, 1600):**
  - VD60 − VA60: (256) − (100) is +20.6 [−3.3, +44.5];
  - VA67 − VA60: +22.4 [−1.0, +45.7].
  - Both point estimates are larger at 256 sims than at 100. Neither depth gap is outside its error bars.

### Power in hindsight (normal approximation, at the realised SEs 6.98 / 7.21)

- **The smallest true difference this run resolves** (LB95 > 0) is 13.7 / 14.1 at 50 % power, 19.5 / 20.2 at 80 %, and
  22.6 / 23.4 at 90 % (100 / 256 sims).
- **The registered words by true VD60 − VA67** (100 / 256):

  | true difference | P(AT LEAST AS GOOD) | P(WORSE) | P(NOT RESOLVED) |
  |---|---|---|---|
  | +10 / +10 | 0.27 | 0.00 | 0.73 |
  | +12.2 / +9.0 (the point estimates) | 0.23 | 0.00 | 0.77 |
  | +3 / +22 (the record's expectation) | 0.63 | 0.01 | 0.36 |

  The record's own computation at +3 / +22 was 0.61 / 0.01 / 0.38. The realised SEs (7.0 / 7.2) match its planned
  7.2 / 7.1.
- **The run had about a one-in-four chance of a decisive word if the truth is +10 at both depths.**
- **A decisive depth test at +10.** For LB95 > 0 at a true +10, at these per-pair variances, each depth needs:
  - 4,500 / 4,800 pairs at 50 % power (1.9× / 2.0× this run);
  - **9,200 / 9,800 at 80 %** (3.8× / 4.1×);
  - 12,300 / 13,100 at 90 %.
- **The registered two-condition rule at a true +10 / +10** reads AT LEAST AS GOOD with probability 0.50 at 4,800
  pairs per depth, 0.79 at 9,600 and 0.87 at 12,000.
- **What that would cost.** At 9,600 pairs per depth, both nets playing every chunk, this run's cell times
  (1.43 + 2.29 min a chunk) give about 12 GPU-hours of match play, about 16 h with the gates.
- **It would also need a new opening source.** The book's 4,000 EVAL rows are already used (see Openings), and
  ladder3 holds 2,400.

### Cost, simulation rate, GPU time and wall clock

**Collect + train and whole-generation minutes** (from the loops' timelines; every attempt counted; no generation
retried):

| Arm, generations | collect + train | whole generation |
|---|---|---|
| VA 51–60 | 79.9 min (7.99 a generation) | 167.7 min (16.77) |
| VA 61–67 | **61.8 min** (8.83): 10.0, 9.2, 8.6, 8.3, 8.6, 9.0, 8.1 | **137.4 min** (19.62): 30.1, 17.6, 16.1, 15.7, 15.7, 27.3, 14.9 |
| VD 51–60 | 135.2 min (13.52) | 223.0 min (22.30) |

Generations 61 and 66 are long on the whole-generation measure because they carry the extra loop matches
(`vs_back5_s256`, `vs_g0001_s100`). The record planned 122.8 min for VA 61–67 whole-generation; the realised figure
was 137.4.

**Simulations per second (reported only; the cost basis of PR #1919):**

- **Basis.** Simulations per generation = 100 per stored full-search row (VD: 256) + 16 per fast ply (games × mean
  plies after book − full-search rows), from each generation's sealed collect `stats.json`. The rate divides by the
  collect's `active_seconds`.

| Run | simulations per generation | mean plies after book | simulations per second (range over generations) |
|---|---|---|---|
| VA 51–60 | 12.86 M | 91.1 | **35.5 k** (34.1–36.8) |
| VA 61–67 | 13.23 M (+2.9 %) | 93.7 | **33.1 k** (30.4–35.4) |
| VD 51–60 | 25.37 M | 87.7 | 36.6 k (33.8–39.0) |

- **VA 61–67's collect was 10.3 % slower than 51–60's** (399.5 against 362.3 active seconds a generation). About 2.9 %
  of that is more simulations: VA 61–67's games ran 2.6 plies longer. The rest is a 6.8 % lower simulation rate,
  which #1919 attributes to the box state; this record does not measure its cause. The
  slowest generations were 61 (30.4 k), 66 (31.4 k) and 62 (32.6 k). This matches #1919's table (35.5 k earlier,
  33.1 k now).
- **Which VA generation matches VD 51–60 on simulations.**
  - VD 51–60 used **253.7 M** simulations. VA's cumulative count from VA50 is 128.6 M at VA60 and **221.1 M at VA67**,
    13 % short.
  - No existing VA generation reaches it. At 61–67's 13.2 M a generation the nearest would be **VA69** (about 248 M).
  - On #1919's full cost model (simulations / 35.5 k + 1.95 min, train included), VD 51–60 costs 138.6 min and VA 51–67
    costs 137.0, so **VA67** is nearest there. That agrees with this record's timeline-based choice.
  - Simulations alone leave out the training step, which is about a quarter of a VA generation's collect + train
    (#1919's c0 = 1.95 of 7.99 min). That is why the two bases name different generations. Neither basis is
    registered here.

**GPU time and wall clock of this run** (driver lines in `arms.log`):

| Segment | minutes |
|---|---|
| attempt 1 checks | 0.3 |
| VA 61–67 (generations, validity checks, loop matches) | 143.9 |
| gap to the first cell | 0.7 |
| 76 primary cells until the stop | 192.1 |
| **stop → attempt 2 (the wrapper's ten-minute retry wait)** | **10.0** |
| attempt 2 checks and resume | 2.6 |
| last 4 primary cells, re-checks, rule | 10.6 |
| 32 reported cells, re-checks, report | 82.2 |
| **end to end** | **442.4 (7.37 h)** |

- **Busy GPU time:** VA 61–67 whole generations 137.4 min, of which collect + train was 61.8 min. The cells add
  208.0 min (112 cells, start to done: 1.43 min mean at 100 sims, 2.29 at 256, including the three gate retries).
  The total is about **5.76 GPU-hours**.
- **The other 1.6 h** are driver checks, the gates before each cell (about 40 s each), and the 10-minute stop.
- **The decision was available at 08:51:48, 6.0 h after start.** The record planned 5.4 h (6.7 h total, against
  7.37 h realised). The overrun to the decision came from:
  - VA 61–67, +14 min against the planned ≈ 130;
  - the stop and the re-checks, +13 min;
  - the rest from the cells and gates.

**Elo per GPU-hour (reported only), VA67 − VA60 over VA 61–67's own hours:**

| Depth | whole generation (2.29 h) | collect + train (1.03 h) |
|---|---|---|
| 100 sims | +7.2 [+0.0, +14.4] | +16.1 [+0.1, +32.1] |
| 256 sims | +17.0 [+9.7, +24.3] | +37.8 [+21.6, +54.0] |

### Loop matches, VA 61–67 (re-derived from the arenas' `games.jsonl`, 200 pairs each, 100 sims unless marked)

| Gen | vs previous | averaged vs raw final | other |
|---|---|---|---|
| 61 | +13.9 [−17.9, +45.9] | +82.3 [+49.7, +116.3] | vs VA56 at 256 sims +5.2 [−26.9, +37.5]; vs gen 1 0.999 (+1161) |
| 62 | −18.3 [−48.7, +11.9] | +32.2 [+0.5, +64.5] | |
| 63 | +13.9 [−16.7, +44.7] | +21.7 [−10.6, +54.4] | |
| 64 | −5.2 [−37.2, +26.7] | +59.6 [+27.6, +92.7] | |
| 65 | −11.3 [−42.0, +19.3] | +141.0 [+106.6, +178.3] | |
| 66 | −15.6 [−45.6, +14.1] | +81.4 [+49.2, +115.0] | vs VA61 at 256 sims +47.2 [+17.4, +77.7]; vs gen 1 400 / 400 |
| 67 | +6.9 [−25.6, +39.6] | **+214.8 [+178.3, +256.3]** | |

- The steps against the previous generation sum to −15.7 at 100 sims. Through Stockfish, VA67 − VA60 is +16.6 at 100
  sims and +39.0 at 256.
- The self-play steps do not track the outside reading here. In the fork they summed above it; here they sum
  below it. The one in-loop 256-sim match, 66 vs 61, reads +47.2 [+17.4, +77.7]. It spans different generations
  from VA67 − VA60, so the two are not compared.

### Mechanism (reported only; descriptive)

**Collect and training, VA 61–67 against VA 51–60 and VD 51–60.** These are per-generation values from the sealed
`stats.json` and train manifests. The intervals are Welch intervals over generations; they are descriptive, because
generations are serially dependent.

| Reading (per generation) | VA 51–60 | VA 61–67 | VD 51–60 | VA 61–67 − VA 51–60 |
|---|---|---|---|---|
| stored rows | 86,461 | 89,001 | 83,237 | +2,541 [+1,015, +4,066] |
| mean game plies | 106.5 | 109.1 | 103.1 | +2.6 [+1.0, +4.2] |
| optimizer updates | 320.9 | 331.6 | 309.7 | +10.7 [+7.8, +13.6] |
| draw rate (self-play) | 0.098 | 0.099 | 0.095 | +0.001 [−0.005, +0.006] |
| target entropy | 0.199 | 0.207 | 0.145 | +0.008 [+0.001, +0.016] |
| KL(target‖prior) | 1.336 | 1.360 | 1.548 | +0.024 [+0.005, +0.043] |
| prior / target top-1 agreement | 0.501 | 0.492 | 0.453 | −0.009 [−0.015, −0.003] |
| held-out value NLL (average, own set) | 0.632 | 0.590 | 0.629 | −0.042 [−0.108, +0.024] |
| held-out policy CE (average, own set) | 1.523 | 1.551 | 1.667 | +0.028 [−0.002, +0.058] |
| value gap, held-out − train (raw) | +0.015 | −0.016 | +0.005 | −0.031 [−0.094, +0.033] |
| policy gap, held-out − train (raw) | 0.117 | 0.114 | 0.140 | −0.002 [−0.030, +0.025] |
| L2 raw-to-average | 32.29 | 32.79 | 31.76 | +0.50 [+0.34, +0.67] |
| raw weight L2 norm | 460.7 | 491.3 | 460.3 | +30.6 [+20.9, +40.3] |
| averaged minus raw, loop match | +78.3 | +90.5 | +117.2 | +12 [−52, +76] |

- **VA's data moved little across 61–67.** Games ran 2.6 plies longer, with 2.9 % more rows and 3.3 % more updates
  per generation. The targets were marginally softer and further from the prior: entropy +0.008, KL +0.024.
- **VD's targets differ far more.** Entropy is 0.145 against 0.207, KL(target‖prior) 1.55 against 1.36, and top-1
  agreement 0.45 against 0.49. These are the 256-sim searches' targets, as the fork verdict described. VD's rows
  carry a larger KL(target‖prior) per row. At equal cost VA trained 1.7× as many generations on rows with a smaller
  one. This record cannot say which matters more.
- **No sign here of memorisation growing.** The held-out − train gaps for value and policy are level with 51–60. VA67's
  own held-out value NLL (0.494) is the lowest of VA 50–67. But each generation's held-out set is different, so that
  is a statement about its set, not a trend.
- **The raw weights keep growing.** The raw weight norm went from 461 to 491 (VA60 477, VA67 502), and the raw net
  sits slightly further from its average (32.8 against 32.3).

**Cross-arm held-out reading** (`mech_fork.py` unchanged; the nets' `model_avg.pt`; game-clustered contrasts):

| Set (rows, games) | VA60avg value NLL / policy CE | VA67avg | VD60avg | VA67 − VA60 (z) | VD60 − VA67 (z) |
|---|---|---|---|---|---|
| VA67 held-out (4,379, 205) | 0.494 / 1.640 | 0.494 / **1.506** | 0.493 / 1.701 | value −0.001 (−0.2), policy **−0.135 (−13.6)** | value −0.000 (−0.1), policy **+0.195 (+15.8)** |
| VD60 held-out (4,223, 197) | 0.661 / 1.858 | 0.664 / 1.838 | 0.654 / **1.654** | value +0.003 (+0.6), policy −0.020 (−1.8) | value −0.011 (−1.5), policy **−0.184 (−12.7)** |
| K gen 15 held-out, fixed (4,309, 193) | 0.584 / 2.268 | 0.586 / 2.272 | 0.574 / 2.264 | value +0.002 (+0.3), policy +0.004 (+0.3) | value −0.012 (−1.4), policy −0.008 (−0.5) |

- **Check:** VA67avg and VD60avg on their own sets reproduce their train manifests' held-out averages (0.4936 /
  1.5059 and 0.6536 / 1.6537).
- **Each line fits its own generation's search targets best,** by about 0.13–0.20 nats of policy CE. Held-out games
  are excluded, but positions and targets come from the same generation's net and search, so this is expected by
  construction. The fork verdict found the same.
- **VA60 → VA67 moved nothing outside noise on positions VA67 did not generate.** On VD60's set: policy −0.020
  (z −1.8), value +0.003. On the fixed older K15 set: value +0.002, policy +0.004.
- **VD60avg and VA60avg are not level on VA67's set.** Neither net generated that set, and its policy CE differs by
  +0.061 (z +5.2; 1.701 against 1.640; `mech/contrasts_r1.txt`, added in review). So VD60's net fits the 100-sim
  targets of VA67's positions less well than VA60's net does.
  - On the fixed K15 set the same pair is level (−0.004, z −0.3).
  - VD60 was trained on 256-sim targets with different statistics (sharper, further from the prior; see above).
    That is consistent with the difference but does not establish its cause.
- **Value NLL is level between all three nets on every set** (|z| ≤ 1.5).
  - VD60avg's mean q on VA67's positions is higher: +0.013 against VA67avg (z +5.2) and +0.009 against VA60avg
    (z +3.8).

**What moved between VA60 and VA67 that could explain +39 at 256 sims against +16.6 at 100?**

- **The depth asymmetry is not itself resolved.** (256) − (100) for VA67 − VA60 is +22.4 [−1.0, +45.7].
- **The same direction appears in the equal-generation contrasts:**
  - VA60 − VA50 was +19.3 / +37.3 (fork record);
  - VD60 − VA60 here is +23.5 / +44.1, a depth gap of +20.6 [−3.3, +44.5];
  - VA67 − VA50 is +36.2 / +81.8.
  - None of these depth gaps is resolved, and the contrasts share the VA50 and VA60 cells, so they are not
    independent confirmations.
  - The primary equal-cost contrast points the other way: (256) − (100) for VD60 − VA67 is −3.2 [−23.0, +16.6].
  - The rungs differ between depths (e1750 against e2050), so any between-depth difference also reflects their
    different sensitivities.
  - The cause is not established.
- **None of the banked readings explains it.**
  - VA60 → VA67 moved held-out value NLL and policy CE outside noise on no set VA67 did not generate (above).
  - The collect statistics moved by a few percent at most.
  - Arm K's history already showed that mean losses are blind to Elo moves of hundreds.
- **Read the mechanism as "not located".** For VA60 → VA67, the cheap candidates are each level: value NLL, policy
  fit on positions VA67 did not generate, and target sharpness.

**Games against Stockfish, per net** (all games of the pairs read; draw share, mean plies):

| Net | 100 sims vs e1750: W / D / L, plies | 256 sims vs e2050: W / D / L, plies |
|---|---|---|
| VA50 (pairs [0, 800)) | 0.509 / 0.049 / 0.441, 94.6 | 0.552 / 0.054 / 0.394, 99.2 |
| VA60 ([0, 1600)) | 0.532 / 0.046 / 0.422, 96.1 | 0.602 / 0.059 / 0.338, 99.3 |
| VA63 ([0, 800)) | 0.516 / 0.045 / 0.439, 96.8 | 0.621 / 0.070 / 0.309, 96.6 |
| VA67 ([0, 2400)) | 0.552 / **0.039** / 0.409, 92.9 | 0.649 / 0.061 / 0.289, 94.7 |
| VD60 ([0, 2400)) | 0.565 / 0.047 / 0.388, 92.7 | 0.659 / 0.063 / 0.277, 97.4 |

- Draws are rare (4–7 %) for every net, so the score differences sit mainly in the win / loss split.
- **At 100 sims VA67 draws least** (3.9 %; 3.2 % on rows [0, 800)) and its games are as short as VD60's.
- **At 256 sims VA67's games are 2.7 plies shorter than VD60's,** with a similar draw share.
- About 30 % of games in every cell end by Syzygy adjudication.

**avg_vs_raw +215 at generation 67, read against the K / V stability history:**

- **What it measures.** The loop match pits generation 67's tail average (`model_avg.pt`, the net that plays, collects
  and was read here) against the same phase's raw final (`model.pt`).
  - +214.8 [+178.3, +256.3] is the largest of VA's 51 banked readings (generations 17–67; median +79.5; never
    negative).
  - It is not unprecedented: VD55 read +234.1, generation 32 +205.0 and VD52 +202.6. VD shares generations 17–50
    with VA.
- **Its likely meaning is a within-phase swing of the raw net,** the kind arm K's generation 15 showed. There the raw
  final lost 258 to a mid-phase snapshot through a value-function swing, and the uniform tail average removed it.
  This verdict has no snapshot matches for generation 67, so the swing is not confirmed. What is observed is that the
  average beats the raw final by +214.8.
  - **VA67avg shows no damage on the readings available.** Through Stockfish its point estimates are above VA50's,
    VA60's and VA63's on their shared pairs at both depths. Against VA55 (the fork's interim cells, pairs [0, 400)) it reads +44.1
    [+10.9, +77.2] at 256 sims but −1.8 [−34.8, +31.3] at 100 (0.5700 against 0.5725 on the same pairs;
    `r1_likeforlike.py`). Its held-out readings are level or better.
  - The swing does not reach this verdict, which reads averaged nets only.
- **Why it still matters for the main line.** The next phase trains from `model.pt` and its optimizer state, not
  from the average (`simple_rl_loop.py`: "the next phase trains from model.pt"). So VA68 starts from a raw net about
  215 Elo (at 100 sims) below the net that plays.
  - History: after the six earlier readings ≥ +140 on VA's line (21, 27, 32, 46, 59, 65) and VD's three (52, 53, 55),
    the next generation's step was between −21.7 and +16.5 each time, none outside its error bars.
  - This is a watch item for VA68's `vs_prev` and avg_vs_raw readings, not a finding.
- **The raw-weight norm is still rising** (VA67 502 against VA60 477). Whether that relates to the larger raw swings
  is not established.

### Coordinator decision

*Drafted by the verdict's author from the coordinator's points, and checked against the registered consequence
("the 100-sim recipe stays on cost; depth is unread; the main line is VA67; any further depth run needs a new
record"). Every point below falls inside that consequence.*

- **The main line continues from VA67, with 100-sim full searches.** This is the registered consequence of NOT
  RESOLVED.
- **VD's "provisional main line" status ends.** The fork's coordinator decision carried the 256-sim line forward
  beside the control as an operating intent, pending this record. This record has now read, and its consequence names
  VA67.
- **The 256-sim line is neither adopted nor closed.** Depth is unread at equal cost. VD60 stays banked and sealed.
- **No further depth arm is queued.** Reopening the question needs a new record, as registered. Power in hindsight
  sizes one: about 9,600 pairs per depth for 80 % power at a true +10, plus a new opening source.

### Confounds and limits (readout)

- **One trajectory and one seed per line.** VD60 and VA67 are one draw each from their recipes.
- **Equal cost holds on the registered measure only.**
  - It holds within ±5 % on collect + train (1.049, with 10 s to spare).
  - On the whole-generation measure the equal-cost net is VA63, and that reading (+32.9 / +28.2) rests on a single
    generation that may be a weak snapshot (see Reported only).
  - On simulations alone VA67 has used 13 % fewer than VD 51–60.
- **The two lines did not run on the same night.** VD 51–60 and VA 51–60 ran on 2026-12-10; VA 61–67 ran on the slow
  night of 12-11, at a 6.8 % lower simulation rate. The rate changes wall minutes, not the games. By the arithmetic
  above it accounts for about 3.1 of the 6.6 minutes by which VA exceeded VD. The cost check came within 0.13 points
  of its limit.
- **The session diagnostic is confounded with the opening source.** Rows 0–799 (ladder2_800) were played by VD60 in
  the fork's session, rows 800–2399 (VS10's EVAL draw) by both nets in this run. Neither half differs from the other
  outside chance.
- **Different Stockfish rungs at the two depths** (e1750 at 100, e2050 at 256). Between-depth differences inherit
  their different sensitivities. Only differences against the same rung are read.
- **The pooled reading is post hoc** and is reported only because it was asked for.
- **The readiness stop.** Attempt 1 stopped on a readiness refusal (rc 3), not on a failure, after 76 cells. The audit
  above finds no replayed or altered cell, but the run is two attempts, not one.
- **The mechanism readings are descriptive.** The Welch intervals over generations ignore serial dependence, and
  many readings were examined. None is used to explain the word.

### Reproduction

All scripts ran from a scratch copy, never from the bank, with the bank path as an argument. The outputs were then
copied into `analysis_deq_verdict_20261211/` in the scratch-loop bank.

```bash
# standard library only (system python3), CPU, niced, 2 cores
nice -n 19 taskset -c 30,31 python3 -I recompute_deq.py   <bank> .  > recompute.log    # -> out.json, cell_digests.txt
nice -n 19 taskset -c 30,31 python3 -I mech_tables_deq.py <bank> .  > mech_tables.log  # -> mech_tables.json, mech_summary.json
# cross-arm held-out CE: the lint-ci-pin python (CPU-only torch), code tree = the loop's pin worktree at 5bc99931f
CUDA_VISIBLE_DEVICES= nice -n 19 taskset -c 30,31 <lint-ci-pin python> -I -B run_mech.py mech_fork.py <pin tree> mech/<set dir> <SET> -- VA67avg VD60avg VA60avg
#   SET = "vset VA 67" | "vset VD 60" | "held15"     (run_ce.sh runs the three in turn)
<lint-ci-pin python> -I mech/contrast_deq.py mech/contrasts.json va67_heldout=mech/vsetVA67/per_row.npz vd60_heldout=mech/vsetVD60/per_row.npz fixed_k15=mech/held15/per_row.npz > mech/contrasts.txt
# added in review (round 1): new files only; nothing above changed
nice -n 19 taskset -c 30,31 python3 -I r1_likeforlike.py <bank> > r1_likeforlike.log
<lint-ci-pin python> -I mech/contrast_deq_r1.py mech/contrasts_r1.json va67_heldout=mech/vsetVA67/per_row.npz vd60_heldout=mech/vsetVD60/per_row.npz fixed_k15=mech/held15/per_row.npz > mech/contrasts_r1.txt
```

- `run_mech.py` and `mech_fork.py` are byte-identical to the fork verdict's copies (sha `03e19659…` and `b9ce53ed…`).
- `mech/contrast_deq_r1.py` (review) is `contrast_deq.py` with the pair (VD60avg, VA60avg) added.
- `r1_likeforlike.py` (review) is standard library and imports no bank code.
- `mech/contrast_deq.py` is the fork verdict's `contrast_fork.py` with one constant changed, `PAIRS` = (VD60avg,
  VA67avg), (VA67avg, VA60avg). Its docstring names it.
- `mech_tables_deq.py` departs from the record's prescription of "one constant changed".
  - It reuses the fork verdict's `mech_tables.py` lines verbatim: imports, `collect()`, `train()`, `loop_match()` and
    `KEYS`, so it reads the same fields.
  - It replaces the driver at the bottom. That driver now reads run_VA 50–67 and run_VD 51–60, and compares VA 61–67
    with both VA 51–60 and VD 51–60.
  - A copy with only `GENS = range(61, 68)` would have printed VA 61–67 alone, with no comparison.

Bank directory `analysis_deq_verdict_20261211/` (read-only; `SHA256SUMS` sha256 `9b764d2b0576286313254d4329187266b6724bdbfa3cc9565d85fdbd40c446b3` after review round 1, which added five files and `README_r1.txt` and changed none; it also covers README.txt, the per-set logs and the summary.json files; the first version was `392c962d…`):

| File | sha256 |
|---|---|
| `cell_digests.txt` | `e0b051b5baa326277c1c9913735fac7b04211f37af4f9ac1fb7688d08e8b2d13` |
| `mech/contrast_deq.py` | `0858532f8130100f6799ce28f7953b55229bad8c09bdf12336569b2092eddc76` |
| `mech/contrasts.json` | `2f027cfabb3ea6d7cec0bd89bf726c8a3689d0902703cdbe7e903b0a5d1178b8` |
| `mech/contrasts.txt` | `b50c52c2a2c44ea9ddcb50dee1c6de4540f4c025d083ace43f694e78082237d9` |
| `mech/held15/per_row.npz` | `a2a9c1022ee1da984925835f789ca2e91676a1eb457517a43dba03236b671685` |
| `mech/vsetVA67/per_row.npz` | `7c39f58edf8d134bc958e1cc5e8c2ccedf5210c2cdacfc0b7718b51547af4bfb` |
| `mech/vsetVD60/per_row.npz` | `ab8ec759cfe70976b2267d8f94e53d52ea1b75f41e6ce8d68e2f2381c5c0e765` |
| `mech_fork.py` | `b9ce53ed2c0958cc5b835fc830b2c536ddab458b423d098990e578070db521ec` |
| `mech_summary.json` | `c6c869ea7553eac5636a6756af469f8d08e5e7d27604730eebf4ace14e16d1e0` |
| `mech_tables.json` | `ccfb28f6df2358e6c5f794ad7ec31157bab9103c5124e8daaa90eece350a9a45` |
| `mech_tables_deq.py` | `68cd3f3ea093245c572defda07e0330c4aafe0ec83588be246cd96d2590058a8` |
| `out.json` | `c1b6896aac39fa6e6fc0696333f9c62a8c413469b0b6cbfd35e66a8477b9a2bb` |
| `recompute_deq.py` | `cf4673a7f02d5c124abd531a8f6dc5c8d8a779aa63d80e1a0fceb603f0568b98` |
| `run_ce.sh` | `7c7c2eb2c09d989adda9bae0ff2008c110e889ce4cc55f192575f8acfd64fbe7` |
| `run_mech.py` | `03e196595d0a42231d7da8fd0dc6626fa4ddfd6a48cee6baa43e8b9071e7f512` |
| `mech_tables.log` | `a7600cc92723f9d97e0a42175fb3905466f5e1fb549df9e6228fd64e89e76dc7` |
| `recompute.log` | `8011100a3ef8cc18c305da5b4eec89cb1c9cf0d98ce11a358e143db8446fa25f` |
| `r1_likeforlike.py` (review) | `7cc5dfb32ec6865b41493ccaa412d8890607f6405349dc5c89d62c3cda2a83d1` |
| `r1_likeforlike.log` (review) | `8bd25fecd72dc16001ed7e2e4245fdf2ce7856e36e22debcbfdba31bba27605a` |
| `mech/contrast_deq_r1.py` (review) | `4849b47b6259ba2ef11b57ccad7ac996af722c3ae73e9f712d15bd867f4ac8f3` |
| `mech/contrasts_r1.txt` (review) | `675384bf67528cf40fe50af7bc2b70aeb460612ea1f8147439e563c8c60ed59c` |
| `mech/contrasts_r1.json` (review) | `185d4a82edba07680ef25c99125ef31495b737ee1edef1d77239d12d9ffe24cf` |
