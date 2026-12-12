# 2026-12-11: RL — interleaved arms VE (carried weight average) and VW (four-generation replay window) against the main line VA, from VA67, generations 68–79, no per-generation matches (registered; not launched)

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator installs the apparatus and starts the
driver after this PR is merged. The driver refuses while any other bank stage or driver is running. It takes arm VR's
slot ([VR record](2026-12-11-rl-scratch-gumbel-arm-vr-fast-value-rows.md), withdrawn by the coordinator in this PR).

**Revision 2 (2026-12-11, before install), after the non-author review (FIX, 7 findings).** The coordinator accepted
every finding and decided the two rule questions:

- **ADOPT** is now: the mean-of-depths point estimate > +5 and neither depth's UB95 < 0. It was: point > 0 at both
  depths and the mean-of-depths LB95 > −10.
- **PLATEAU** is now UB95 < +20 at both depths. It was +10.
- **The mean of the two depths** is computed paired across depths.
- **Power** is now simulated with the rule as computed. The first version widened the rule's interval with snapshot
  noise, which understated how often words fire.
- **A launcher refusal, a per-run STOP / PAUSE marker and a prepare refusal** now stop the driver with non-retryable
  codes (9, 10, 9), each with a named log line.
- **Corrected in this revision:**
  - the snapshot wording;
  - the cost total (≈ 10.65 h, the sum of its parts);
  - the table's rows;
  - the disk figure;
  - the notes on VW's recency, VE's prior and the main line's expected 100-sim reading.
- **The pinned sha256s are re-stamped.** Every dry run below was re-run on the final, placeholder-filled files.

**What this decides.**

1. Whether two levers that cost no GPU time join the main line's recipe:
   - **VE**, a weight average carried across generations;
   - **VW**, a four-generation replay window at the same number of updates.
2. What the main line gained from VA67 to VA76–79.

The VA generations trained here **are** the main line's generations 68–79, so the run advances the main line whatever
the arms read.

**Why this run exists.** Three ten-generation recipe arms forked from VA50 read NOT RESOLVED in a row: arm VF
([record](2026-12-10-rl-scratch-gumbel-arm-vf-more-fast-moves.md)), depth at equal cost
([record](2026-12-10-rl-scratch-gumbel-depth-equal-cost.md)) and arm VFE
([record](2026-12-11-rl-scratch-gumbel-arm-vfe-equal-rows.md)). A design study found four things:

- **(a) The loop matches cost about half the main line's GPU time and do not track the outside ruler.** Those are
  `vs_prev`, `avg_vs_raw` and the every-fifth-generation extras, each behind a 40 s gate. Over VA 51–67, collect +
  train took **8.34 min a generation** and the whole span with matches took **17.94 min**. Phase compute was 16.27
  min, of which the matches were about 7.9.
- **(b) One endpoint per arm carries snapshot noise that more opening pairs cannot remove.** The VA line's readings
  scatter around their trend by more than their sampling error (see Power).
- **(c) Arms forked from VA50 can never be adopted.** They stall the main line, now at VA67.
- **(d) Two averaging findings and the short replay window were never followed up.**

This design responds to each:

- no line plays a loop match;
- every line reads four generations, not one;
- the arms fork from the main line's current net and run beside it, interleaved;
- the two zero-cost levers are tested.

## Departures from the coordinator's brief (each is also in the hand-back)

1. **VE's decay is 0.996, not 0.998.** The only carried-EMA measurement is the arm S screen
   `snaps16_ema09_carried vs g16uniform`, +20.9 [−10.5, +52.6]. It averaged 25-update snapshots with 0.9 per snapshot,
   which is 0.9958 per update. Its mean age was about 240 updates, under one phase (K16's phases were 316–320 updates).
   - The same screen's **longer** average, `snaps16_all_uniform_n26`, was uniform over two phases (mean age about 320
     updates). It read **−25.2 [−58.8, +7.9]** against the single-phase average.
   - Decay 0.998 has a mean age of about 500 updates, 1.5 VA phases. That is past the one longer window measured, which
     pointed the wrong way.
   - Decay 0.996 has a mean age of 250 updates, the setting the screen measured (VA: 318–336 updates per phase).
   - The record registers exactly one decay: **0.996**, the flag string arm S registered for its ema mode
     (`--weight-average ema --weight-average-decay 0.996`). Changing it is one constant in the launcher, the rule and
     the validity check.
   - **VE's prior is lower than +20.9 suggests.** That reading was taken across K15's collapsed phase, where a carried
     average bridges the damage. The VA line does not collapse. So the expected gain here is smaller and is not
     registered as an expectation.
2. **VW is three changes, not one: there is no one-variable spelling at the pin.** At pin `5bc99931f`, the exact-once
   schedule caps the window at two generations (`presentations` must be 1 or 2). `--window`, `--updates` and
   `--passes` apply only with `--sample-with-replacement`. `--snapshot-updates` is refused with replacement.
   - The arm therefore changes together:
     - the window, two generations → four;
     - the sampler, exact-once → uniform with replacement;
     - the snapshot at update 125 is dropped. At the pin that snapshot is also the **in-phase resume point**
       (`learn.py` `resumable_snapshot` / `resume_from_snapshot`), so a crashed VW train restarts from update 0. Tail
       averaging is online over every update, and no validity check reads the snapshot. Dropping it is therefore no
       training confound beyond resume granularity. The cross-check confirms nothing else in the train settings
       changes.
   - **Each row still averages two presentations in its life:** 329 × 512 draws a phase over about 4 × 83.5 k window
     rows, for four phases. Under replacement the count is Poisson(2), so about 13.5 % of rows are never drawn (e^−2).
   - **Recency halves.** Under exact-once, about half of a phase's draws are the newest generation's rows. Under VW's
     uniform four-generation window, about a quarter are. That is a material on-policy change.
   - The window, the sampler and the recency change together are the **declared confound**. A VW word adopts or
     rejects the bundle. It cannot say which part did it, and a NOT RESOLVED does not close longer windows.
3. **VW's updates are 329.** That is arm VA's mean over VA 58–67: 3,286 / 10 = 328.6, realised range 318–336. VA's
   own count follows its rows; VW's is fixed.
4. **The pilot that fixes the rung plays the three generation-79 nets** on rows 1600–1799 (chunks 16–17), never reused.
   It uses a threshold of 0.68. There is **no in-run fallback after it**: a line out of band on the chosen rung leaves
   its contrast UNREAD at that depth. The coordinator decides; nothing replays.
5. **PLATEAU's bound is +20** (revision 2, the coordinator's decision; first registered as +10, under which P(PLATEAU)
   at a true 0 was 0.04). The baseline stays VA67 alone, a single snapshot. P(PLATEAU) with VA67's snapshot noise
   included is in Power.
6. **ADOPT is the mean-of-depths point > +5 with neither depth's UB95 < 0** (revision 2, the coordinator's decision).
   It replaces "point > 0 at both depths and mean-of-depths LB95 > −10". With the nets fixed, P(HELPS or ADOPT) is
   0.208 at a true 0 and 0.052 at a true −5 (Power).
7. **Exit codes.**
   - Generation validity failures exit 13, as the brief asks. A cell or seal failure stays 12, as in `run_VFE.sh`.
   - The following are **not retryable** (revision 2):
     - a launcher refusal (its exit 2 or 9) exits 9;
     - a per-run STOP / PAUSE marker that left the generation unsealed exits **10**;
     - a prepare refusal, or a leftover `run_<LINE>.partial`, exits 9, naming the leftover.
8. **The main line's launcher refuses any settings change** (`ALLOW_CHANGE` 1 → 0 for VA). The main line's
   `run_config.json` is never touched.
9. **The cost is about 10.65 h, not 5.1 h plus cells** (Cost; the total is the sum of its parts). The generations
   alone are about 5.6 h: a gate wait of at least 40 s and the driver's checks come before every phase.

## Lines and settings

Three lines from VA67, generations 68–79. They are trained **interleaved generation by generation** (VA68, VE68, VW68,
VA69, …), so box-state drift is shared.

| Line | Run | What differs from arm VA | Flags (launch_scratch_VI.sh) |
|---|---|---|---|
| **VA** | `run_VA` itself (main line) | nothing; arm VA's recipe, pin `5bc99931f` and tail average | VA's strings, byte for byte (dry run below) |
| **VE** | `run_VE` (lean copy of `run_VA` 0–67) | the playing average is the carried exponential, decay 0.996 per update, zero-initialised and bias-corrected at VE68, continued each phase from the previous phase's sealed `weight_average_state.pt`; the average plays (collect), the raw net trains on | `--weight-average ema --weight-average-decay 0.996` in place of `--weight-average tail --weight-average-tail-start 0` |
| **VW** | `run_VW` (lean copy; generations 65–66's row stores whole) | four-generation window sampled with replacement for 329 updates; no mid-phase snapshot | `--sample-with-replacement --window 4 --updates 329`, no `--snapshot-updates` |

- **Everything else is VA's** in all three lines: s256x8, 3,840 games a generation, 6 × 128 collect processes,
  100 / 16 sims, playout cap 0.25, c_scale 1.0, seed 2026120601, NAdamW 1e-3 flat, continued optimizer state, zclip,
  `--value-head-lr-mult 0.25`, `--w-wdl 0.25`, 5 % held out, mirror rule `no_castling_rights`.
- **VE68's and VW68's collects play VA67's average with VA's seed and settings.** They are VA68's collect up to GPU
  nondeterminism. The arms first differ in their generation-68 training.
- **Each arm adopts its change once**, at its generation 68, through `--allow-config-change`. The launcher allows a
  change only while `run_config.json` still holds VA's three changes, and never for VA.

### The flags take effect on the production path (CPU stub at the pin)

The pin `5bc99931f` was checked out in a scratch worktree with its extensions built (CPU-only torch, 2 cores, nice 19).
`scripts/simple_rl_loop.py run` ran unchanged at toy scale: a one-layer net, 16 games, 4 / 2 sims, batch 32,
`--snapshot-updates 5`, `--updates 40`. The setup:

- generations 1–4 with VA's train flags;
- then three copies: generation 5 (VA flags), and generations 5–7 with VE's or VW's flags, the first launch with
  `--allow-config-change`;
- a VW launch with VE's flags and no `--allow-config-change` was refused (exit 1, "run settings differ").

The banked output is `cpu_stub_manifests.txt` in the source directory. What the sealed manifests show:

| | VA gen 5 | VE gen 5 / 6 / 7 | VW gen 5 / 6 / 7 |
|---|---|---|---|
| `run_config.json` change recorded | none | `weight_average` tail → ema, `weight_average_decay` 0.99 → 0.996 | `sample_with_replacement` False → True, `window` None → 4, `updates` 0 → 40, `snapshot_updates` "5" → None |
| sampling, window generations | exact-once, [4, 5] | exact-once, [4, 5] / [5, 6] / [6, 7] | **with_replacement, [2, 3, 4, 5] / [3–6] / [4–7]**; each window generation's collect manifest is an input |
| `window_rows` = Σ (stored − held-out rows) over the window | 1,055 = 1,055 | identity holds each generation | 2,482 / 2,322 / 2,356, identity holds each generation |
| updates, rows drawn | 33, 1,055 (every row once) | 33 / 31 / 26 | **40, 1,280 = 40 × 32** every generation |
| value head | ratio 0.25 on 33 / 33 steps | on every update | **on every update (40 / 40)**: the pin's own check skips this under replacement; the validity check below does it |
| average | tail, 33 points | **ema, decay 0.996, start_share 0; gen 5 `zero_bias_corrected`, total 33; gen 6 `carried_state` from gen 5's sealed state (sha `8562641e…`), total 64; gen 7 total 90** | tail, 40 points |

**Which generations' rows were sampled.** The pin records no per-row draws under replacement: `presented.npz` is
empty. So one more phase, VW generation 8, ran through `draw_harness.py`, outside the production path. The harness
runs the loop's `main` unchanged and replays the sampler's own generator on a deep copy before each batch.

- **Draws by window generation:** 301 / 320 / 365 / 294 of 1,280 from generations 5 / 6 / 7 / 8. Their row shares are
  0.218 / 0.229 / 0.302 / 0.251; the realised draw shares are 0.235 / 0.250 / 0.285 / 0.230.
- **Per-row draw histogram:** 0: 1,457, 1: 758, 2: 188, 3: 42, 4: 5 (window 2,450 rows).
- The manifest agrees with the harness: `window_rows` 2,450, updates 40 and `drawn_rows` 1,280.

## Yardstick and the deciding cells

- **The ladder's settings, unchanged** (as arm VFE):
  - match pin `e1ee5c606`, `scripts/bt4_node_odds_match.py`;
  - Stockfish `2764e7ef…` at `go nodes 4096` with `UCI_LimitStrength` / `UCI_Elo`;
  - seed 2026120814; threefold; 600 plies; the loop arena's search at c_scale 1.0;
  - the production Syzygy pair;
  - 100-pair chunks, both colours;
  - every cell checked by `anchor_rule.check`;
  - paired delta method.
- **Openings: `openings_ladder3/ladder3_2400.jsonl`** (sha256 `88f57a51…`), checked by `deq_rule.py openings-ok`. Its
  rows 0–799 (ladder2's source) and 800–1599 (the second source) have disagreed: VFE60 − VA60 read +15.8 on one half
  and +47.6 on the other. **Every block is stratified: 200 pairs from each half.**

| Generation | Its 400-pair block (chunk c = pairs [100c, 100c + 100)) |
|---|---|
| 76 | chunks 0, 1, 8, 9 |
| 77 | chunks 2, 3, 10, 11 |
| 78 | chunks 4, 5, 12, 13 |
| 79 | chunks 6, 7, 14, 15 |

- **The cells.** Generation g of **every** line plays block g, the same block for all three lines, at both depths
  (100 and 256 sims). That is 1,600 pairs per line per depth, each generation on its own pairs.
- **VA67 plays all 16 chunks** on the chosen rung. Its 24 deciding-rung chunks from the depth run are reused, never
  replayed, and re-checked.
- **GUARD.** Rows 800–2399 are arm VS10's Stockfish-share openings and must never read a VS10-line net. `va_vi_rule.py`
  admits VA50, VA67 and VA / VE / VW 68–79 only, ASCII digits only. Probe: `VS12` is refused; a mutant admitting `VS`
  is caught.

### The rung (registered before any deciding cell)

- **The rung plan** is the fork's, checked equal to the depth record's: deciding rungs e1750 at 100 sims and e2050 at
  256; fallbacks e1900 / e2200.
- **The pilot plays after all 36 generations and before any deciding cell.** VA79, VE79 and VW79 each play chunks 16
  and 17 (pairs [1600, 1800)) on the deciding rung of each depth: 12 cells. They are **never reused** in any reading.
- **Per depth:** if the highest of the three pilot scores is **above 0.68**, every cell of that depth plays the
  fallback rung; otherwise the deciding rung.
  - The choice is sealed in `run_VInext/rungs.json`, re-derived from the sealed pilot cells and compared before the
    rule. A disagreement is INVALID (exit 12).
  - 0.68 leaves 0.07 of score to the band edge 0.75: about three SE of a 200-pair pilot score. Generations 76–78 are
    expected to be weaker than 79.
- **Expected:** e1750 at 100 sims and **e2200 at 256** (the fallback).
  - VA67 scored 0.585 / 0.571 / 0.559 on e1750 at 100 sims (chunks 0–7 / 8–15 / 16–23). Twelve generations at VA's
    1.3–3.2 Elo a generation add about 15–40 Elo, about 0.61–0.64.
  - At 256 sims VA67 scored 0.688 / 0.677 / 0.675 on e2050. Twelve generations at 3.8–4.5 a generation give about
    0.75–0.77.
  - On e2200, VA40 scored 0.388 in extension 3's 20-pair calibration, against 0.552 on e2050: about 115 Elo stronger.
    VA67 would sit near 0.52 there and VA79 near 0.59.
- **Band.** A contrast is read at a depth only if both lines' pooled scores over their 1,600 pairs lie in [0.25, 0.75]
  on the chosen rung, and no block is saturated. Otherwise that contrast is **UNREAD** at that depth.

### Estimator

For a contrast X − Y at one depth:

- **d_g** = Elo(X_g) − Elo(Y_g) on block g's 400 pairs (`anchor_rule.diff`, paired by opening), g = 76, …, 79. For the
  main line, Y_g is VA67 on block g.
- **D** = the mean of the four d_g.
- **SE(D)** = √(Σ SE_g²) / 4. The blocks are disjoint pairs, so the games are independent.
- **95 % interval** D ± 1.96 SE.
- **Reported next to it** (`rule` prints them):
  - the four d_g;
  - their between-generation SD and SD / 2, the empirical SE with 3 df, which includes snapshot noise;
  - Cochran's Q across the four blocks;
  - the estimate on each opening half alone.
- **The mean of the two depths, paired across depths** (revision 2). Per block g:
  `anchor_rule.lincomb([(+½, X_g@100), (−½, Y_g@100), (+½, X_g@256), (−½, Y_g@256)])`. The four cells share block g's
  pairs, so the per-pair influences combine with their cross-depth covariance. The four blocks are then pooled like D.
  - Its point is (D₁₀₀ + D₂₅₆) / 2; ADOPT reads only that point.
  - On the depth run's cells, the cross-depth correlation of the per-pair paired influence is +0.004 over 3,200
    pair-readings (`cross_depth_rho.py`). The two depths play different opponents in different games.

### Rule (pre-committed, mechanical)

**The exact command** (the driver runs it after the last deciding cell and the re-checks):

```bash
python3 -I <bank>/va_vi_rule.py rule <bank>/run_VInext <bank>
```

**Per arm (VE, VW): arm − VA, generations 76–79 pooled.** The first word that holds:

| Word | Condition | Consequence (registered) |
|---|---|---|
| **UNREAD** | a depth is unread (band, missing pairs, saturation) | nothing is adopted; the coordinator decides |
| **HELPS** (a strength claim) | LB95 > 0 at **both** depths | the main line continues from that arm's generation 79 with its setting |
| **ADOPT** (an operating choice for a zero-cost lever; no strength claim) | mean-of-depths point **> +5** **and** neither depth's UB95 < 0 | the same as HELPS |
| **HARM** | UB95 < 0 at **either** depth | not adopted |
| **NOT RESOLVED** | otherwise | not adopted; the lever is not re-run in this form |

- If both arms are HELPS or ADOPT, the main line continues from the one with the larger mean-of-depths estimate. The
  other is re-tested on top of it later, not assumed additive.
- With no arm adopted, the main line continues from VA79.
- HELPS and ADOPT both exclude HARM (LB95 > 0 at both depths, or neither UB95 < 0), so the words are disjoint as ordered.
- **The price of the zero-cost ADOPT word.** With snapshot noise τ 10 shared across depths (Power, configuration B),
  P(HELPS or ADOPT) is **0.30 at a true 0, 0.14 at a true −5 and 0.055 at a true −10**. With the nets fixed it is
  0.21, 0.05 and 0.01. An adopted lever is an operating choice, not evidence that it helps.

`va_vi_rule.py table` (synthetic bounds; all twelve rows the shipped `table` prints):

| arm − VA at 100 [LB95, UB95] | at 256 [LB95, UB95] | mean of depths (point) | word |
|---|---|---|---|
| [+3, +37] | [+2, +36] | +19.50 | HELPS |
| [−5, +29] | [+1, +35] | +15.00 | ADOPT |
| [−0.5, +33] | [−0.5, +34] | +16.50 | ADOPT |
| [−12, +22] | [−10, +24] | +6.00 | ADOPT |
| [−12, +24] | [−17, +18] | +3.25 | NOT RESOLVED |
| [−14, +20] | [−17, +18] | +1.75 | NOT RESOLVED |
| [−20, +14] | [+3, +37] | +8.50 | ADOPT |
| [−30, +4] | [−12, +22] | −4.00 | NOT RESOLVED |
| [−40, −6] | [−5, +29] | −5.50 | HARM |
| [−25, +9] | [−28, +6] | −9.50 | NOT RESOLVED |
| [+5, +39] | [−20, +14] | +9.50 | ADOPT |
| [+20, +54] | [−36, −2] | +9.00 | HARM |

**Main line: VA(76–79 pooled) − VA67**, on the same blocks and rung (the owner's standing request for fixed
improvement / plateau rules):

| Word | Condition |
|---|---|
| UNREAD | a depth is unread |
| **CONTINUED IMPROVEMENT** | LB95 > 0 at both depths |
| **PLATEAU** | UB95 < **+20** at both depths |
| NOT RESOLVED | otherwise |

The main-line word decides nothing about the arms. It is the registered reading of the main line's progress.

- **VA67 is a single snapshot.** Its snapshot noise is not in the interval, which is pair sampling only.
  P(PLATEAU) with that noise included is in Power.
- **At 100 sims a NOT RESOLVED is the expected reading at the recent pace.** VA50–67 gained +1.34 Elo a generation, so
  VA(76–79) − VA67 should be about +14 over the 10.5-generation lag. At SE 8.55, LB95 > 0 needs an estimate above
  +16.8, and UB95 < +20 needs one below +3.2. At 256 sims the same pace gives about +47.
  - P(CONTINUED IMPROVEMENT) at +14 / +47 is 0.37 with the nets fixed (Power).
  - Otherwise the reading is NOT RESOLVED, not PLATEAU.

## Power (registered; simulated with the rule as computed: `power_sim.py`)

**SEs.** The depth run's realised 2,400-pair paired SEs (VD60 − VA67) were 6.98 at 100 sims and 7.21 at 256. Scaled by
√(2400 / 1600), they give **8.55 / 8.83** for a pooled four-block contrast. **The rule's interval uses these pair-only
SEs**, because the rule computes its SE from the games. Snapshot noise enters only the truth the estimate scatters
around.

**Snapshot noise, and how it was derived** (`va_vi_rule.py snapshot <bank>`, read-only; `snapshot.out.txt`, re-run on
the final rule file and identical to revision 1). Each VA generation's sealed reading on the deciding rungs was fitted
to a weighted linear trend in the generation. Each generation used its largest chunk set inside rows 0–1599: VA40,
VA50 and VA60 / 63 / 67 on 0–7 or 0–15, VA45 and VA55 on 0–3. The between-net standard deviation was then estimated
by DerSimonian–Laird:

| Depth, span | Trend, Elo / generation | Q (df) | τ (DerSimonian–Laird) |
|---|---|---|---|
| 100 sims, VA40–67 | +3.24 | 22.86 (5) | 13.2 |
| 100 sims, VA50–67 | +1.34 | 6.44 (3) | 6.6 |
| 256 sims, VA40–67 | +3.75 | 6.78 (5) | 4.3 |
| 256 sims, VA50–67 | +4.52 | 3.92 (3) | 3.5 |

- **τ = 10 Elo per net is registered at both depths.** That is conservative at 256 sims.
- On 1,600 pairs, VA63's residual is −10.6 at 100 sims. The design study's "about 24 below trend" was VA63 on chunks
  0–7 alone.

**The simulation** (`power_sim.py`, 200,000 draws per row, Monte-Carlo SE ≤ 0.0011; output `power_sim.out.txt`).

- **The words come from `va_vi_rule.arm_word` / `main_word` themselves.** Per depth, the pooled estimate is truth +
  snapshot part + pair part, with interval ± 1.96 × the pair-only SE.
- **Arm − VA:** the snapshot part has variance τ² / 2 (four nets per line, two lines).
- **Main line − VA67:** the snapshot part has variance 1.25 τ². VA67 is one net, so its noise does not average out.
- **Configurations:**
  - **A:** pair sampling only, nets fixed.
  - **B:** τ 10, snapshot noise **shared** across depths.
  - **C:** τ 10, snapshot noise independent across depths.
  - **D:** pair only, with a cross-depth pair correlation of 0.3 (a sensitivity case; the measured value is +0.004).

**Arm − VA, true difference equal at both depths:**

| true | config | P(HELPS) | P(ADOPT) | P(HELPS or ADOPT) | P(HARM) | P(NOT RESOLVED) |
|---|---|---|---|---|---|---|
| −20 | A | 0.000 | 0.000 | 0.000 | 0.866 | 0.134 |
| −20 | B | 0.000 | 0.004 | 0.004 | 0.784 | 0.212 |
| −20 | C | 0.000 | 0.001 | 0.001 | 0.843 | 0.156 |
| −20 | D | 0.000 | 0.000 | 0.000 | 0.822 | 0.178 |
| −10 | A | 0.000 | 0.008 | 0.008 | 0.376 | 0.617 |
| −10 | B | 0.001 | 0.055 | 0.055 | 0.413 | 0.532 |
| −10 | C | 0.000 | 0.029 | 0.029 | 0.461 | 0.509 |
| −10 | D | 0.000 | 0.016 | 0.016 | 0.347 | 0.637 |
| −5 | A | 0.000 | 0.052 | 0.052 | 0.160 | 0.788 |
| −5 | B | 0.003 | 0.140 | 0.143 | 0.238 | 0.620 |
| −5 | C | 0.001 | 0.103 | 0.104 | 0.261 | 0.635 |
| −5 | D | 0.000 | 0.076 | 0.076 | 0.151 | 0.773 |
| +0 | A | 0.001 | 0.207 | 0.208 | 0.050 | 0.742 |
| +0 | B | 0.014 | 0.283 | 0.297 | 0.115 | 0.588 |
| +0 | C | 0.004 | 0.260 | 0.264 | 0.124 | 0.611 |
| +0 | D | 0.003 | 0.233 | 0.236 | 0.047 | 0.717 |
| +5 | A | 0.008 | 0.493 | 0.501 | 0.011 | 0.489 |
| +5 | B | 0.044 | 0.454 | 0.498 | 0.046 | 0.455 |
| +5 | C | 0.020 | 0.481 | 0.500 | 0.049 | 0.451 |
| +5 | D | 0.016 | 0.483 | 0.499 | 0.011 | 0.490 |
| +10 | A | 0.044 | 0.747 | 0.791 | 0.002 | 0.207 |
| +10 | B | 0.116 | 0.586 | 0.702 | 0.015 | 0.283 |
| +10 | C | 0.071 | 0.664 | 0.735 | 0.016 | 0.250 |
| +10 | D | 0.072 | 0.691 | 0.763 | 0.002 | 0.235 |
| +15 | A | 0.167 | 0.781 | 0.948 | 0.000 | 0.052 |
| +15 | B | 0.248 | 0.609 | 0.857 | 0.004 | 0.139 |
| +15 | C | 0.182 | 0.713 | 0.895 | 0.004 | 0.101 |
| +15 | D | 0.212 | 0.711 | 0.924 | 0.000 | 0.076 |
| +20 | A | 0.402 | 0.591 | 0.993 | 0.000 | 0.007 |
| +20 | B | 0.429 | 0.517 | 0.946 | 0.001 | 0.053 |
| +20 | C | 0.365 | 0.605 | 0.970 | 0.001 | 0.029 |
| +20 | D | 0.446 | 0.537 | 0.984 | 0.000 | 0.016 |
| +25 | A | 0.673 | 0.327 | 0.999 | 0.000 | 0.001 |
| +25 | B | 0.623 | 0.361 | 0.983 | 0.000 | 0.016 |
| +25 | C | 0.580 | 0.414 | 0.994 | 0.000 | 0.006 |
| +25 | D | 0.696 | 0.302 | 0.998 | 0.000 | 0.002 |
| +30 | A | 0.868 | 0.132 | 1.000 | 0.000 | 0.000 |
| +30 | B | 0.789 | 0.207 | 0.996 | 0.000 | 0.004 |
| +30 | C | 0.767 | 0.232 | 0.999 | 0.000 | 0.001 |
| +30 | D | 0.875 | 0.125 | 1.000 | 0.000 | 0.000 |

**Main line VA(76–79) − VA67:**

| true (100 / 256) | config | P(CONTINUED IMPROVEMENT) | P(PLATEAU) | P(NOT RESOLVED) |
|---|---|---|---|---|
| +0 / +0 | A | 0.001 | 0.401 | 0.599 |
| +0 / +0 | B | 0.048 | 0.444 | 0.507 |
| +0 / +0 | C | 0.013 | 0.340 | 0.647 |
| +10 / +10 | A | 0.044 | 0.044 | 0.912 |
| +10 / +10 | B | 0.184 | 0.184 | 0.632 |
| +10 / +10 | C | 0.096 | 0.097 | 0.808 |
| +20 / +20 | A | 0.401 | 0.001 | 0.598 |
| +20 / +20 | B | 0.445 | 0.048 | 0.507 |
| +20 / +20 | C | 0.339 | 0.013 | 0.648 |
| +30 / +30 | A | 0.869 | 0.000 | 0.131 |
| +30 / +30 | B | 0.729 | 0.007 | 0.263 |
| +30 / +30 | C | 0.673 | 0.001 | 0.326 |
| +14 / +47 | A | 0.373 | 0.000 | 0.627 |
| +14 / +47 | B | 0.421 | 0.001 | 0.578 |
| +14 / +47 | C | 0.415 | 0.000 | 0.585 |

**Detectable at 0.8 power at one depth.** The bound is 1.96 × the pair-only SE; the spread includes snapshot noise.

- pair sampling only: 24.0 at 100 sims, 24.7 at 256 sims
- arm contrast with tau 10 (spread sqrt(SE^2 + tau^2 / 2)): 26.1 at 100 sims, 26.8 at 256 sims
- main line with tau 10 (spread sqrt(SE^2 + 1.25 tau^2)): 28.6 at 100 sims, 29.3 at 256 sims

**The expected effect, stated plainly.**

- Neither lever has a measured effect at this point of the line.
- The one direct reading behind VE is +20.9 [−10.5, +52.6] at K16 (one match, 100 sims). It was taken across a collapsed
  phase (Departures 1), so VE's prior is lower than that.
- With the nets fixed:
  - a true +10 is adopted about four times in five;
  - a true +25 is HELPS two times in three;
  - a true −5 is adopted one time in twenty.
- With snapshot noise shared across depths, P(HELPS or ADOPT) at a true −5 is 0.14 and P(HARM) at a true 0 is 0.12.

## Stages

| # | Stage | Cost |
|---|---|---|
| 1 | start checks (VA67 sealed and nothing beyond it in `run_VA`, first start → `run_VInext/start.json`), the ladder3 file, the disk need | seconds |
| 2 | `run_VE` and `run_VW` built from `run_VA` 0–67 (`prepare_run_VI.sh VE` / `VW`, lean) | about 2 min, CPU / disk |
| 3 | generations 68–79, VA → VE → VW inside each generation; before each phase STOP_ALL, readiness, disk (≥ 5 GiB free) and memory (≥ 20 GiB available); after each, that line's validity through the generation | 36 phases |
| 4 | the rung pilot (12 cells), every pilot cell re-checked, `rungs.json` sealed | 6 chunk-pairs |
| 5 | the deciding cells (block by block, chunk by chunk, the three lines' generation-g nets and VA67 side by side), every cell read re-checked, the rung re-derived and compared, the rule | 48 + up to 16 chunk-pairs |
| 6 | reported-only readings | seconds |

## Validity: every generation of every line (consumer-side)

After each phase the driver runs `va_vi_rule.py valid <line> <g> <bank> <pin>` over generations 68…g. Any failed check
**stops the run, exit 13**, with the line, the generation and the failed checks named.

**All lines:**

- **value head:** applied, mult 0.25, realised ratio 0.25, `steps_scaled` = the phase's updates;
- `realised_w_wdl` 0.25;
- `model_avg` sealed and equal to the average record's sha;
- **the train** restored generation g − 1's **raw** `model.pt` (init and prev-trainer checkpoint shas);
- **the collect** played generation g − 1's **average**;
- both at VA's pin, clean;
- **collect settings:** sims 100, fast_sims 16, full_prob 0.25, collect_procs 6, games 3,840, `fast_value_rows` off;
  the built `SearchConfig` matches; **`stats.json` games 3,840**; every row a 100-sim policy row;
- **realised full-ply share** in [0.235, 0.265];
- **the window:** `window_generations` is the registered window, and each of its generations is a sealed collect input;
- **the rows:** `window_rows` = Σ over the window of (stored rows − held-out rows). The stored rows come from each
  collect's `stats.json`, the held-out rows from each phase's record. This ties the train to the rows it loaded, and
  the identity holds on VA 55–67's real manifests;
- **`run_config.json` changes** are exactly VA's three, plus the arm's one;
- **cross-check with VA's same generation** (VA itself: with VA67): collect settings identical, train settings
  different only in the arm's keys.

**Per line:**

| Line | Additional checks |
|---|---|
| VA, VE | exact-once with 2 presentations; snapshot at update 125; updates = ⌈window rows / 512⌉; rows drawn = window rows |
| VA, VW | tail average over every update 1…updates |
| VE | settings (ema, 0.0, 0.996); record mode ema, decay 0.996, `start_share` 0, every update 1…updates, `weight_average_state` sealed. VE68: `zero_bias_corrected`, no carried input, total = updates. Later: `carried_state`, carried input and record sha = VE(g−1)'s sealed state, total = VE(g−1)'s + updates |
| VW | settings (with replacement, window 4, updates 329, no snapshot); realised `with_replacement`, 329 updates, 329 × 512 rows drawn, window [g − 3 … g] |

**The keys that may differ from VA's same generation:**

- VE: `weight_average`, `weight_average_decay`;
- VW: `sample_with_replacement`, `snapshot_updates`, `updates`, `window`.

These are what the CPU stub's manifests showed.

## Reported only (decides nothing)

- **Each contrast on each opening half alone:** VE − VA, VW − VA, VE − VW and VA − VA67, 200 pairs per block.
- **VE − VW** pooled, as the reported head-to-head.
- **Elo per GPU-hour of the stripped main line against the old pace:**
  - new: (VA(76–79) − VA67) over 10.5 generations of VA 68–79's measured start → done minutes;
  - old: VA67 − VA50 on pairs [0, 800) of the deciding rungs over VA 51–67's minutes with matches (17.94 min a
    generation; collect + train 8.34);
  - labelled as different rungs, spans and nights.
- **Actual GPU hours** from `arms.log`:
  - the wall from the first to the last `VI:` line;
  - the summed successful generation launches;
  - the summed cells.
- **Per generation, per line:** collect rate (COLLECT RATE OUT OF BAND outside [28 k, 40 k] simulations per second, no
  stop) and every validity line (updates, window, rows drawn, value-head ratio, average record, games, rows, share).
- **`run_VA/readout.{txt,json}` stay at generation 67.** The VI launcher drops the per-generation readout, so this
  record's `rule` / `report` lines in `arms.log` are the readings of VA 68–79.

## Readiness, exit codes, waiter, recovery

**Readiness** (`check_VI_ready.sh`, before every stage; its sha256 is checked by the driver at start):

- the launcher, the prepare script and the rule file are the registered ones, and so are `va_next_rule.py`,
  `deq_rule.py`, `ladder2_rule.py`, `anchor_rule.py` and the ladder3 file;
- VA's loop worktree and the ladder worktree are at their pins, clean;
- VA67 is sealed; extension 3's `rule.json` parses;
- this PR is merged; no STOP_ALL;
- **no other bank stage running**: no live `run_*/launcher.pid` except `run_VE`'s and `run_VW`'s; no live `arms_*.pid`
  except `arms_VI.pid`; no other process running a bank script.
  - `run_VA/launcher.pid` is **not** exempt: the check runs between launches, so a live main-line launcher is
    someone else's.

**Exit codes:**

| Code | Meaning |
|---|---|
| 0 | done, or STOP_ALL |
| 1 | a stage failed — retryable |
| 3 | not ready, or memory short (< 20 GiB available before a phase) — retryable |
| 8 | GPU not idle through every retry — retryable |
| 9 | refused input, **not retryable**. Any one of: `run_VA` already beyond VA67 at the first start; `run_VE` / `run_VW` existing before it; **a prepare refusal, or a leftover `run_VE.partial` / `run_VW.partial`** (named: inspect it, remove it by its literal path, rerun); **a launcher refusal** (its exit 2 or 9: settings, pin, run, change count); free disk below the rest of the run's need (start) or 5 GiB (before a phase); the openings file; an unsealed net; a dry-run override on the registered bank |
| 10 | **PAUSED, not retryable:** a per-run `run_<LINE>/loop/STOP` or `PAUSE` marker stopped the launcher with the generation unsealed (named: remove the marker, rerun) |
| 12 | INVALID: a cell fails its check, or `rungs.json` disagrees with the pilot |
| 13 | STOPPED, not retryable: a generation failed validity; the line, generation and checks are named |

**For the coordinator's waiter (outside the bank).**

- Start `run_VI.sh` by its absolute path once no `arms_*.pid` and no `run_*/launcher.pid` names a live process.
- Retry on rc 1, 3 or 8, bounded (8 attempts, 10 min apart). Stop on 0, 9, 10, 12 or 13.
- Lines start `VI:` in `arms.log`. The terminal line is `VI: finished: …`, or one of `VI: STOPPED …`,
  `VI: INVALID …`, `VI: REFUSED …` or `VI: PAUSED …`.
- Pid file `arms_VI.pid`; output `launch_VI.out`; outputs in `run_VInext/`, `run_VA/loop/gen_0068…0079`, `run_VE/`,
  `run_VW/`.

**Recovery.** No live-deployment change; everything is in the bank. A rerun after rc 1 / 3 / 8 resumes: sealed
generations are skipped and re-validated, a partly run phase resumes inside the loop, and only an unfinished cell
replays.

- `start.json` pins VA67's seal across restarts.
- **The main line is not rolled back by anything here.** If the run stops at 13 inside VA's own line, the coordinator
  decides about VA's generations; the arms' runs are separate directories.

## Cost

Measured on VA 51–67's timelines: collect + train 8.34 min a generation (7.99 on 51–60, 8.83 on 61–67). The launcher's
gate before every phase takes at least 40 s (three idle samples 20 s apart). VW loads four generations, about
9.4 GB host RAM against VA's 4.7.

| Stage | Estimate |
|---|---|
| Prepares (`run_VE` 1.40 GiB, `run_VW` 1.65 GiB, measured read-only on `run_VA`) | about 2 min |
| 36 phases at about 9.4 min (8.34 + gate + checks; the slow-night rate gives 9.6) | **≈ 5.6 h** (5.5–5.8) |
| Rung pilot: 6 chunk-pairs × 4.74 min (the fork's realised cell minutes, 1.94 + 2.80) | ≈ 28 min |
| Deciding cells: 12 net readings × 4 chunk-pairs × 4.74 min | ≈ 3.8 h |
| VA67 on a fallback rung (expected at 256 sims only): 16 × 2.80 min; at 100 sims also: + 16 × 1.94 | ≈ 45 min (+ 31) |
| **Total, GPU-bound, sequential** (the sum of the rows above; `va_vi_rule.py cost`) | **≈ 10.65 h** expected (5.64 + 0.47 + 3.79 + 0.75); 9.9 h if both depths stay on the deciding rungs, 11.2 h if both fall back |

**Wall-clock expectation:** about 10.7–11 h from launch, plus any gate waits while the desktop is in use.

**Disk.** The bank filesystem showed **82.7 GiB free (98 %)** at the review, while VG was running:

| Item | Estimate |
|---|---|
| Lean copies | 3.05 GiB |
| VA 68–79 (the main line, made anyway) | 12 × 0.43 GiB |
| VE 68–79 | 12 × about 0.56 GiB (+ the 128 MiB float64 EMA state) |
| VW 68–79 | 12 × about 0.36 GiB (no snapshot) |
| Cells | under 0.1 GiB |
| **Total** | **≈ 19 GiB** (about 23 % of the 83 GiB free), of which 5.2 GiB would exist anyway |

The driver refuses to start below the rest of the run's need plus 5 GiB (25 GiB at the first start). Before every phase
it refuses below 5 GiB free.

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; not installed; none launched)

The files are banked in this PR under
[`source/2026-12-11-rl-scratch-gumbel-interleaved-arms-ve-vw/`](source/2026-12-11-rl-scratch-gumbel-interleaved-arms-ve-vw/)
with a `.txt` suffix. Install each without the suffix; the sha256 is the same.

| New file (bank name) | Copied from | sha256 |
|---|---|---|
| `run_VI.sh` | `run_VFE.sh` (`eaecc38b…`): gate, retry, cell runner, cell check, re-check and resume units | `0ee534ae28b953c6e5b12b96578dfc024c71d0c5f8ab9e146b7e6386b3c8ff4e` |
| `check_VI_ready.sh` (`REC_PR` = this PR) | `check_VFE_ready.sh` (`2e84d68c…`) | `284c71d8b691acb79fe0b59e248634fdd6cf64a48510d7b1bf5a6935c31dd5c4` |
| `va_vi_rule.py` | new; imports `va_next_rule.py` and `deq_rule.py` (both unchanged) | `d2c70d11a9daf7891af2b51f66109d19bf3f89e638312368cfaadc5155c6ff6f` |
| `launch_scratch_VI.sh` | `launch_scratch_VA.sh` (`3c798d1b…`): matches, pilot, h2h, xmatch and readout removed; VE / VW blocks; VA `ALLOW_CHANGE` 0 | `9341b22a7c46b8f9495a56df20a48a3bce46a5994ac9508310636afbb950c702` |
| `prepare_run_VI.sh` | `prepare_run_VFE.sh` (`56d0849d…`): fork 67, line argument, no arenas or old weights, VW's 65–66 collects whole | `508dfeea862a62be0745bf61900634880db874b573ab084b66286bdfc7d0ba62` |

**Revision 2: every dry run below ran on these five FINAL files**, placeholders filled, byte-identical to the table
(`fill.sh`).

- The readiness dry run runs the final `check_VI_ready.sh` unmodified. `REC_PR` is 1935; only the GitHub merge test is
  faked, by its own `XF_FAKE_MERGED` hook.
- The driver scenarios run the final `run_VI.sh`. Its `CHECK_SHA` test applies only to the registered bank, so on a
  stub bank nothing in it is bypassed beyond the declared `XF_*` dry-run hooks.

The readiness check also pins these unchanged files:

- `va_next_rule.py` `d9f4ac07…`
- `deq_rule.py` `901268c3…`
- `ladder2_rule.py` `50f62394…`
- `anchor_rule.py` `e0eb86a7…`
- `openings_ladder3/ladder3_2400.jsonl` `88f57a51…`

## Dry runs (CPU only, ≤ 2 cores, nice 19; scratch stub banks; the real driver, rule, launcher, prepare and check)

The harnesses and their outputs are in the source directory, with local paths replaced by placeholders:
`all_dry.sh` (runs them all), `fill.sh`, `build_stub_bank.sh`, `dry.sh`, `fake_launcher.py`, `fake_match.py`,
`stub_*.sh`, `scenarios.sh` / `.out`, `mutants.py` / `.out`, `synth_run_va.py`, `prepare_dry.sh` / `.out`,
`ready_dry.sh` / `.out`, `launcher_stub_home.sh`, `launcher_test.sh` / `.out`, `power_sim.py` / `.out`,
`cross_depth_rho.py` / `.out`, `snapshot.out`, `rule_outputs.txt`, `happy_driver.out`, the CPU stub scripts, and
`cpu_stub_manifests.txt`.

**What was real and what was stubbed (driver scenarios).**

- **Real:**
  - `run_VI.sh` and `va_vi_rule.py` (Python 3.10, the production venv's interpreter, stdlib only);
  - `va_next_rule.py`, `deq_rule.py` and `anchor_rule.check`;
  - the real ladder2 / ladder3 files and extension 3's `rule.json`;
  - VA 50–67's real manifests, stats and timeline, and VA50's and VA67's real `model_avg.pt`;
  - the depth run's 48 real VA67 cells and extension 3's 16 real VA50 cells.
- **Stubbed:**
  - the launcher: fake sealed generations whose fields are the ones the CPU stub's real manifests carry, with fault
    injection;
  - the prepare (a plain copy);
  - readiness;
  - the match: seeded games from a strength table, the settings taken from a real depth-run cell.

| Scenario | Result |
|---|---|
| Everything in place | 36 generations valid; pilot 100: max 0.630 → e1750; 256: max 0.762 → **e2200**; `rungs.json` sealed, agreed before the rule; 164 cells re-checked; words, consequence and every reported line printed; exit 0 |
| VE70 fails (exit 1), then rerun | exit 1 at VE70; the rerun starts 29 phases (VE70 … VW79), no prepare, exit 0; a further rerun starts 0 phases and 0 cells |
| STOP_ALL appears after VW69 | exit 0 before VA70; after removal the rerun finishes, exit 0 |
| VW window 2 / VW updates 300 / VW rows drawn = window rows / VE decay 0.998 / VE carry missing at VE71 / VE tail / window rows off by 1,000 / VA train settings changed / dirty pin / 3,000 games / an extra `run_config` change / VA collect full_prob 0.125 | each **exit 13 at that generation**, the checks named |
| Readiness fails / memory 10 GiB / disk 20 GiB at start | exit 3 / **3** / **9** |
| The launcher refuses VE70 (its exit 9) / VW68 (its exit 2) | **exit 9** each, "REFUSED: launch_scratch_VI.sh refused …" (revision 2) |
| A `PAUSE` marker in `run_VA/loop` leaves VA71 unsealed (launcher exit 0) | **exit 10**, "PAUSED: run_VA/loop/PAUSE marker present …"; after removing the marker the rerun resumes at VA71 and finishes, exit 0 (revision 2) |
| The VW prepare fails and leaves `run_VW.partial` | **exit 9** naming it; the rerun exits 9 again naming the leftover, with no generation started; after removing it the rerun finishes, exit 0 (revision 2) |
| `run_VA` already holds generation 68 | exit 9 before anything runs |
| A pre-seeded `rungs.json` that disagrees with the pilot | exit 12 before any deciding cell |
| A deciding cell with a wrong recorded net sha | exit 12 at that cell |
| A reused depth-run VA67 cell altered (sims 256) | **exit 12 at the re-check before the rule** |
| Strong at 100 sims (pilot max 0.703) | both depths on the fallback; VA67 plays 32 fallback cells; exit 0 |
| VE far above the band at 256 | VE **UNREAD**; next main-line net VA79 |
| VE +40 / +40 (`helps`) / every line level (`null`) | VE HELPS / VE NOT RESOLVED |

**Mutants** (`mutants.py`, on the final rule file): **all 26 caught** (`mutants.out.txt`). Each mutant edits one line of a copy of the final rule
file, and is caught when any probe's output differs from the registered file's.
  - **The probes:**
    - `table`;
    - 14 `words` probes and 7 `main-words` probes, including the reviewer's `−0.5 33 −0.5 34` and `−14 20 −17 18`,
      the adapted `−12 24 −17 18`, and the edges of ADOPT (mean exactly +5, a UB95 < 0 beside a mean > +5) and PLATEAU
      (UB95 19.9 / 21);
    - `rung-select`, `rule` and `plan` on five completed stub banks (happy, helps, null, unread, strong100);
    - twelve guard probes. They refuse `VS12`, `VS70`, `VA` with full-width digits, `VA67x`, `va67`, `VA66`, `VE67`
      and `VA80`, and admit `VE79`, `VA50`, `VA67` and `VW68`.
  - **Rule mutants (22):**
    - HELPS at either depth;
    - HELPS at LB95 > −1 (the reviewer's);
    - ADOPT without the neither-UB95-below-0 clause;
    - ADOPT threshold +5 → 0, and +5 → +10;
    - ADOPT `>=` for `>`;
    - ADOPT's mean from the 100-sim estimate only (the reviewer's), and from the 256-sim estimate only;
    - HARM only at both depths;
    - HARM at UB95 < −5;
    - PLATEAU +20 → +10, and +20 → +30;
    - PLATEAU at either depth;
    - CONTINUED IMPROVEMENT at either depth;
    - mean-of-depths weights ½ → 1;
    - mean of depths unpaired;
    - pooled SE / √n;
    - pilot threshold 0.68 → 0.78;
    - band check dropped;
    - unstratified blocks;
    - guard admitting `VS`;
    - "both qualify" picking the smaller estimate.
  - **Validity mutants (4):** VE's settings / record check, VW's realised sampling check, VE's carry check, and the
    cross-check with VA's same generation, each dropped. Each mutant lets its fault scenario exit 0 where the original
    exits 13.
  - **Of the reviewer's ten round-1 mutants,** the two it found missed are now caught. Three were equivalent (HARM
    before ADOPT, PLATEAU before CONTINUED IMPROVEMENT, `diff > 0` → `>= 0`).

**The real prepare script** (synthetic `run_VA`, generations 0–67, manifests sealing `sha256_tree` digests, run_K /
run_V / run_VA path prefixes): **11 / 11 pass** (`prepare_dry.out.txt`).
  - Source-only check, `run_VE` and `run_VW` build. Generation 67 is copied whole. Collect row stores are copied
    only for 67 (VE) or 65–67 (VW); no weights are kept below 67; every `meta.npz` is kept; the omitted outputs are
    listed.
  - Refusals (exit 1): rebuilding over an existing run; generation 30's `games.jsonl` edited after sealing (the copy
    is left as `.partial`); a fourth `run_config` change; generation 40's train recorded dirty; generation 65's row
    store altered for VW.
  - The same altered source still builds VE (65's store is not copied for VE). A generation 68 in the source is
    refused. A bad line argument exits 2.

**The final readiness check** (unmodified; a stub bank with the final apparatus and the real pinned files, a faked
merge test, a clean checkout for both worktrees): **14 / 14 pass** (`ready_dry.out.txt`).
  - READY:
    - with everything in place;
    - with live `run_VE` / `run_VW` launcher pids and `arms_VI.pid`;
    - with a stale `arms_VG.pid`.
  - NOT READY:
    - a live `run_VA/launcher.pid`;
    - a live `arms_VG.pid`;
    - a process running a bank script;
    - an edited `va_vi_rule.py`;
    - an edited ladder3 file;
    - VA67 unsealed;
    - no extension 3 `rule.json`;
    - STOP_ALL;
    - the PR not merged;
    - an unfilled PR number.

**The real launcher** (`launcher_test.sh`, under a stub home: the real pin worktree, a fake `nvidia-smi` printing an
idle GPU, a stub python that logs `simple_rl_loop.py`'s argv and seals the generation, the real python otherwise):
**9 / 9 pass** (`launcher_test.out.txt`).
  - VA68, VE68–69 and VW69 (after VW68) run.
  - `--allow-config-change` is passed **only** on VE68 and VW68, never to VA.
  - Refused (exit 2): MAX_GEN 80, ARM VS, and an empty MAX_GEN.
  - Refused (exit 9): VE without `prepared_from_VA67.json`, and VE whose `run_config.json` holds a fourth change.

- **Byte-for-byte check against VA's launcher:** `launch_scratch_VA.sh` and `launch_scratch_VI.sh` were sourced up to
  their settings for ARM=VA. Their COLLECT and TRAIN strings, pin, pin worktree, python, model, games, processes,
  concurrency and ply cap are **identical**. Only `ALLOW_CHANGE` differs (1 → 0).
- **VE's TRAIN string** differs from VA's only in `tail --weight-average-tail-start 0` →
  `ema --weight-average-decay 0.996`.
- **VW's** differs only in no `--snapshot-updates 125` and `--sample-with-replacement --window 4 --updates 329`.

**Not dry-run:**

- the real loop on the GPU at production scale. VW's 9.4 GB window and VE's first carried phase are first exercised by
  VW68 / VE69; the memory pre-flight and validity guard them;
- the real prepare against the real `run_VA`. It would hash about 30 GB beside a live GPU driver. The sizing ran
  read-only (1.40 / 1.65 GiB), and the JSON-only checks (VA's three changes, collect shape, pins of 17–67) pass on the
  real `run_VA`;
- `bt4_node_odds_match.py` itself (the ladder's unchanged runner).

## Confounds and limits

- **VW is window + sampler + recency + no snapshot** (Departures 2). A VW word adopts or rejects the bundle. It cannot
  say which part did it, and a NOT RESOLVED does not close longer windows.
- **One trajectory and one seed per line.** The four generations average snapshot noise, not seed variation.
- **The rung is chosen from generation-79 pilots.** All three lines and VA67 are read on the same rung, so the choice
  cannot favour a line.
- **VA67's cells** on a deciding rung come from the depth run (another night; node-limited, so box drift touches
  timings, not readings). On a fallback rung they are played here, block by block, beside the generation-g nets.
- **VE68 / VW68's collects** are VA68's collect up to GPU nondeterminism. The arms' own data enters from generation 69's
  collect.
- **The main-line reading compares a moving line with one net** (VA67). VA67's snapshot noise enters undiluted and is
  not in the rule's interval (Power).
  - Pooling VA63 and VA67 as the baseline was raised in review and not adopted. The coordinator kept VA67 alone.
- **The pace comparison** spans different rungs, generation ranges and nights: reported only.
