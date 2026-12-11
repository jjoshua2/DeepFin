# 2026-12-10: RL — depth at equal cost from the fork point: VD60 against VA67 (registered; not launched)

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
