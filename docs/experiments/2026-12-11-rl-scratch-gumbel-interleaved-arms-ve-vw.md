# 2026-12-11: RL — interleaved arms VE (carried weight average) and VW (four-generation replay window) against the main line VA, from VA67, generations 68–79, no per-generation matches (registered; ran 2026-12-12 05:56–17:16; **READ 2026-12-12: VE ADOPT (an operating choice, not a strength claim), VW HARM, main line CONTINUED IMPROVEMENT** — VE − VA +15.4 [−2.2, +33.0] at 100 sims vs e1750, +0.3 [−15.5, +16.2] at 256 vs e2200, mean of depths +7.9; VW − VA −33.1 [−50.3, −15.9] / −36.4 [−53.1, −19.7]; VA(76–79) − VA67 +19.2 [+2.3, +36.2] / +23.4 [+7.1, +39.7]; the main line continues from VE79 with VE's setting)

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator installs the apparatus and starts the
driver after this PR is merged. The driver refuses while any other bank stage or driver is running. It takes arm VR's
slot ([VR record](2026-12-11-rl-scratch-gumbel-arm-vr-fast-value-rows.md), withdrawn by the coordinator in this PR).

> **Verdict (2026-12-12)** is the last section of this record: VE ADOPT by the registered rule (an operating choice;
> neither depth's interval excludes zero, so no strength claim), VW HARM at both depths (the bundle is not adopted), and
> the main line CONTINUED IMPROVEMENT. By the registered consequence the main line continues from VE79 with VE's setting.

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

## Verdict (2026-12-12): **VE ADOPT** (an operating choice, not a strength claim), **VW HARM**, main line **CONTINUED IMPROVEMENT**, by the registered rule

The driver (`run_VI.sh`) ran 2026-12-12 05:56:28 → 17:16:11 EST (11.33 h) in one attempt (`run_VI  attempt 1 rc=0`).
It logged no INVALID, no exit 13, no failed launch, no retry, no PAUSE or REFUSED line and no COLLECT RATE OUT OF BAND
(every phase 34.4–36.2 k simulations / s).

- **All 36 phases passed validity.** Every line played 3,840 games a generation with a full-ply share of 0.2454–0.2492
  and a value-head ratio of 0.25. VA and VE ran exact-once over two generations (323–338 updates). VW ran with
  replacement over four generations: 329 updates and 168,448 rows drawn every generation. VE's average was
  zero-initialised and bias-corrected at VE68, then carried through VE79 (total 3,944 updates).
- **The pilot chose e1750 at 100 sims and the fallback e2200 at 256.** At 100 sims the pilot read VA79 0.604, VE79 0.613
  and VW79 0.519 (max ≤ 0.68). At 256 sims it read 0.688, 0.764 and 0.666 on e2050 (max 0.764 > 0.68). This is the
  outcome the registration expected. VA67 therefore played its 16 chunks on e2200 in this run. Its 16 e1750 chunks were
  reused from the depth run.
- **Re-checks.** 44 sealed cells were re-checked before the rung choice and 164 before the rule. None was replayed.
  `rungs.json` was re-derived and agreed.
- `run_VInext/rule.json` reads: VE ADOPT, VW HARM, main line CONTINUED IMPROVEMENT, next main-line net VE79.

**The words, mechanically.** All three contrasts are in band at both depths. The pooled scores over 1,600 pairs are:

- at 100 sims vs e1750: VA 0.605, VE 0.626, VW 0.558, VA67 0.578;
- at 256 vs e2200: VA 0.506, VE 0.506, VW 0.453, VA67 0.472.

No block is saturated.

| Contrast (generations 76–79 pooled, 1,600 pairs per depth) | 100 sims vs e1750 | 256 sims vs e2200 | Mean of depths (paired) | First clause that holds | Word |
|---|---|---|---|---|---|
| **VE − VA** | +15.4 [−2.2, +33.0] (SE 9.0) | +0.3 [−15.5, +16.2] (SE 8.1) | **+7.9** [−4.2, +19.9] | HELPS no (LB95 −2.2 / −15.5); **ADOPT yes**: mean +7.9 > +5, and neither UB95 < 0 (+33.0 / +16.2) | **ADOPT** |
| **VW − VA** | −33.1 [−50.3, −15.9] (SE 8.8) | −36.4 [−53.1, −19.7] (SE 8.5) | −34.7 [−46.4, −23.0] | HELPS no; ADOPT no (mean −34.7); **HARM yes**: UB95 < 0 at both depths | **HARM** |
| **VA(76–79) − VA67** | +19.2 [+2.3, +36.2] (SE 8.7) | +23.4 [+7.1, +39.7] (SE 8.3) | (+21.3 [+9.5, +33.1]; not in the main-line rule) | **CONTINUED IMPROVEMENT yes**: LB95 > 0 at both depths | **CONTINUED IMPROVEMENT** |

Per generation (76, 77, 78, 79):

- VE − VA: +14.4, +27.2, +5.4, +14.6 at 100; −7.0, −16.1, +33.9, −9.6 at 256.
- VW − VA: −56.3, −48.3, −9.9, −17.9 at 100; −21.8, −43.5, −28.8, −51.4 at 256.
- VA − VA67: +28.5, +17.5, +7.6, +23.3 at 100; +22.2, +15.6, +30.1, +25.6 at 256.

**Registered consequences (verbatim, "Rule").**

- **VE, ADOPT.** The table registers ADOPT as "**an operating choice for a zero-cost lever; no strength claim**", with
  consequence "**the same as HELPS**", that is, "**the main line continues from that arm's generation 79 with its
  setting**". The driver printed: "the main line continues from VE79 with VE's setting". VW is not adopted, so the
  both-qualify clause does not apply.
- **VW, HARM.** The consequence is "**not adopted**". Under the declared confound, "**A VW word adopts or rejects the
  bundle. It cannot say which part did it**". The bundle rejected is: window 4, sampling with replacement, the newest
  generation's share of draws halved, and no update-125 snapshot.
- **Main line, CONTINUED IMPROVEMENT.** "**The main-line word decides nothing about the arms. It is the registered
  reading of the main line's progress.**"

**What ADOPT means here, and what this run did not show.**

- **ADOPT is an operating choice, not a strength claim.** The registration says so twice. One is the word's own row.
  The other: "**An adopted lever is an operating choice, not evidence that it helps.**"
- **VE was not shown stronger than VA at either depth.** Both intervals include zero: [−2.2, +33.0] at 100 sims and
  [−15.5, +16.2] at 256. The owner's rule is that a strength claim needs both depths outside error bars. Neither depth
  meets it.
- **The word rests on the 100-sim reading.** The 256-sim point is +0.3.
- **The registered price of the word.** "P(HELPS or ADOPT) is **0.30 at a true 0, 0.14 at a true −5 and 0.055 at a true
  −10**" with snapshot noise shared across depths; 0.21, 0.05 and 0.01 with the nets fixed. A null lever reads ADOPT
  (or HELPS) between one time in five and three times in ten.
- **What the run does show about VE.** A loss of about 16 Elo or more at 256 sims, or 2 or more at 100, sits outside
  the pair-sampling intervals of these eight snapshots (with τ = 10 snapshot noise, about 21 and 7; Limits). Their
  mean-of-depths reading is +7.9 [−4.2, +19.9].
- **VW HARM is a strength reading against the bundle at both depths.** Both upper bounds are below zero. It is not a
  reading on longer windows in general.
- **CONTINUED IMPROVEMENT is a reading of the main line's progress** from VA67 to VA76–79. Its interval counts pair
  sampling only (Limits).

### How the numbers were checked

I re-derived every deciding number, every reported Stockfish reading, the pilot, the rung choice, the pace and the
hours from frozen copies of the sealed files with `rederive_vi.py`. It uses the standard library only, imports no bank
rule file, and implements the estimators from this record's Estimator and Rule sections. It read 276 cells:

- this run's 124 (12 pilot, 96 deciding, VA67's 16 on e2200);
- VA67's 48 from the depth run;
- 104 cells of VA50, VA55, VA60 and VA63 from extension 3, the fork, the depth run, VFE and VG, for the trajectory.

**Checks made before a cell is read:**

- the recorded net sha equals the net's sealed `model_avg.pt`, hashed from the bank;
- the pinned Stockfish binary (`2764e7ef…`) at `go nodes 4096` with `UCI_LimitStrength` and the rung's `UCI_Elo`;
- the openings sha: ladder3 `88f57a51…`, or ladder2 `c557de6f…` for extension 3's VA50 cells;
- the pair offset, the pair count, the match pin `e1ee5c606`, threefold and 600 plies;
- both colours of every pair;
- every game's opening id equal to the settings' list;
- in every contrast, the same opening id for a pair id in both nets. ladder2's rows equal ladder3's rows 0–799 by id;
- one sealed copy of each cell across the read directories.

`start.json`'s VA67 seal equals the hashed VA67 `model_avg.pt` (`9d714c43…`). All 1,355 input copies were hashed
against the bank originals at copy time: 0 mismatches. A further 78 weight files were hashed in place.

**Result: everything reproduces.** Every number in the driver's `deciding` and `REPORTED ONLY` lines agrees with the
re-derivation to the printed precision. That covers the words, D, the SEs, the per-generation d_g, the between-generation
SDs, Cochran's Q, the opening halves, VE − VW, the pace, the hours, the collect rates and the per-generation validity
fields. The rule's json agrees to 10⁻⁶. **Nothing in the log failed to reproduce.**

| Reading | Driver (`arms.log` 17:16:08) | Re-derived (delta method) | Pair bootstrap (4,000, within blocks) |
|---|---|---|---|
| VE − VA, 100 sims | +15.4 [−2.2, +33.0], SE 9.0 | +15.43 [−2.19, +33.05], SE 8.99 | [−2.4, +33.6] |
| VE − VA, 256 sims | +0.3 [−15.5, +16.2], SE 8.1 | +0.34 [−15.54, +16.22], SE 8.10 | [−15.9, +15.7] |
| VE − VA, mean of depths | +7.9 [−4.2, +19.9], SE 6.2 | +7.88 [−4.18, +19.95], SE 6.15 | |
| VW − VA, 100 sims | −33.1 [−50.3, −15.9], SE 8.8 | −33.10 [−50.29, −15.92], SE 8.77 | [−50.6, −16.0] |
| VW − VA, 256 sims | −36.4 [−53.1, −19.7], SE 8.5 | −36.37 [−53.07, −19.67], SE 8.52 | [−53.1, −20.2] |
| VW − VA, mean of depths | −34.7 [−46.4, −23.0], SE 6.0 | −34.74 [−46.44, −23.03], SE 5.97 | |
| VA − VA67, 100 sims | +19.2 [+2.3, +36.2], SE 8.7 | same | [+3.1, +36.7] |
| VA − VA67, 256 sims | +23.4 [+7.1, +39.7], SE 8.3 | same | [+7.1, +39.6] |
| Pilot max / rung | 0.613 → e1750; 0.764 → e2200 | 0.6125 → e1750; 0.76375 → e2200 | |

### Reported only (decides nothing)

| Reading | 100 sims vs e1750 | 256 sims vs e2200 |
|---|---|---|
| VE − VW, 1,600 pairs | +48.5 [+31.4, +65.6] | +36.7 [+20.6, +52.8] |
| VE − VA, rows 0–799 / 800–1599 | +10.0 [−15.1, +35.2] / +20.6 [−4.1, +45.3] | +4.2 [−18.0, +26.4] / −3.5 [−26.2, +19.2] |
| VW − VA, rows 0–799 / 800–1599 | −39.5 [−63.8, −15.3] / −27.0 [−51.3, −2.6] | −35.3 [−58.7, −11.9] / −37.5 [−61.4, −13.6] |
| VE − VW, rows 0–799 / 800–1599 | +49.6 / +47.6 | +39.5 / +34.0 |
| VA − VA67, rows 0–799 / 800–1599 | +16.7 [−6.8, +40.2] / +21.9 [−2.6, +46.5] | +21.3 [−2.0, +44.6] / +25.5 [+2.5, +48.4] |
| Depth interaction D₁₀₀ − D₂₅₆, paired per block (not registered) | VE − VA +15.1 [−8.2, +38.4] (z 1.27); VW − VA +3.3 [−21.2, +27.8]; VA − VA67 −4.2 [−27.7, +19.4] | |

- **Elo per GPU-hour** (the driver's line, re-derived). These span different rungs, generation spans and nights, and
  are reported only.
  - New: VA(76–79) − VA67 over 10.5 generations × 8.37 min = 1.47 GPU-h. That is **+13.1 Elo / GPU-h at 100 sims**
    (e1750) and **+16.0 at 256** (e2200).
  - Old: VA67 − VA50 on pairs [0, 800) over 17 generations × 17.94 min = 5.08 GPU-h. That is +36.2 [+12.8, +59.6] →
    **+7.1** at 100 (e1750), and +81.8 [+58.8, +104.9] → **+16.1** at 256 (e2050).
- **The opening halves agree** for every contrast: no half reverses a resolved sign. VE − VA at 256 sims reads +4.2
  and −3.5, both near zero.
- **VE − VW at 100 sims is the only contrast with Cochran p < 0.05:** Q 8.46 on 3 df, p 0.037. It is reported only
  and moves no word.

**The pilot (registered as never reused).** These readings are not registered, and they are not part of any word.

- **VE79 − VA79, 200 pairs [1600, 1800):** +6.4 [−38.7, +51.4] at 100 sims on e1750, and **+66.9 [+15.8, +118.0]** at
  256 on e2050.
- On block 79 of the deciding cells, the same two nets read +14.6 and −9.6.
- **VW79 − VA79 on the pilot:** −60.1 [−104.7, −15.5] and −16.9 [−66.5, +32.8].
- These are other pairs and, at 256 sims, another rung. The point is the size of a single 200-pair block's scatter,
  about ±50.

### Mechanism (the owner's requirement: every verdict carries one)

All "measured" numbers come from the sealed train and collect manifests (`rederive_vi.json`, per generation and line)
and the cells. "Own held-out" means each line's own generation-g held-out rows (about 5 %), which differ between lines
from generation 69 on.

**Common to all three lines (measured).**

- **Generation 68's collect is byte-identical across VA, VE and VW**: one `games.jsonl` sha256, `37e2bc83…`.
- **Every generation's openings (`starts.txt`) are identical across the lines.** They share the seed, so the lines play
  common openings every generation.
- **VE68's raw net is VA68's raw net.** All 278 model tensors are equal under a CPU comparison (`raw68_compare.out`).
  Their `presented.npz` and held-out raw metrics are identical too. The `model.pt` files differ only outside the weights.
- So VE and VA first differ in VE68's **average**, and VE's own data enter at generation 69. VW first differs in its
  generation-68 training window.

#### VW: why a four-generation window with replacement at 329 updates loses about 35 Elo

**Measured.**

| Generations 69–79, mean | VA | VE | VW |
|---|---|---|---|
| newest generation's share of the window's rows (so of draws) | 0.501 | 0.501 | **0.250** |
| mean age of a drawn row, generations | 0.50 | 0.50 | **1.50** |
| presentations of a row over its life | exactly 2 (`presentation_histograms`: every completed generation `{2: n}`) | exactly 2 | Poisson, mean **2.03** (λ 2.022–2.036 for generations 68–76): **13.1 % never drawn**, about a third drawn 3 or more times; not recorded per row at the pin (`presented.npz` empty, histograms `{0: n}`), so this is the sampler's expectation from the manifests' window rows and draws |
| the newest generation's draws in its first phase (mean of 68–79) | 84,294 (every row once) | | **42,024** (expected) |
| train policy loss over the phase | 1.466 | 1.458 | **1.408** |
| own held-out policy CE, raw / average | 1.574 / 1.524 | 1.584 / 1.528 | **1.674 / 1.607** |
| train − held-out gap (raw CE − train policy loss) | 0.108 | 0.126 | **0.266** |
| own held-out policy entropy, raw | 1.486 | 1.475 | **1.421** |
| own held-out value NLL, raw / average | 0.633 / 0.614 | 0.608 / 0.599 | 0.627 / 0.617 |
| probe (fixed 2,048 rows, same file on every line): KL(previous → new), top-1 agreement | 0.114, 0.796 | 0.113, 0.799 | **0.145, 0.784** |
| collect: KL(search target ‖ prior) / prior entropy | 1.329 / 1.450 | 1.324 / 1.443 | **1.400 / 1.406** |

**Generation 68 is the one reading on common held-out rows.** These are the 4,979 held-out rows of the identical
generation-68 collect, which VA67 played. Before any training on them, VA67's raw net scored policy CE 1.6134 on these
rows, and that is every line's starting point.

| On generation 68's common held-out rows | raw policy CE | average policy CE | raw entropy | raw value NLL | average value NLL |
|---|---|---|---|---|---|
| VA68 (= VE68 raw) | 1.5875 | 1.5407 | 1.552 | 0.6734 | 0.6716 |
| VE68 | 1.5875 | 1.5413 | 1.552 | 0.6734 | 0.6725 |
| **VW68** | **1.7039** | **1.6014** | **1.368** | 0.6929 | **0.6669** |

- **VW68's training moved its raw policy away from the fresh targets.** Its CE rose from 1.613 to 1.704, while VA68's
  fell to 1.588.
- VW68's window held generations 65–68 in near-equal shares (83.7 k, 84.9 k, 83.1 k and 82.5 k rows), so about a
  quarter of its draws came from these rows' generation and about half from generations 65–66. VA's exact-once
  schedule had already presented those rows twice.
- VW68's average (the playing net) is sharper than VA68's (entropy 1.348 against 1.457) and worse on policy (+0.061
  nats). It is not worse on value: average NLL 0.6669 against 0.6716. VW68's raw net is worse on both (value NLL
  +0.020).
- **The harm sits in the policy, not the value head.** On the common rows the playing average is worse on policy only.
  On the lines' own rows over 69–79, value NLL is level with VA (0.617 against 0.614, average) while policy CE is about
  0.08–0.10 nats higher.
- **VW's policy is sharper and generalises worse.** Train loss is lower (1.408 against 1.466) and held-out CE higher,
  so the train − held-out gap is 2.5× VA's. The train losses are over different row mixes (about three quarters of
  VW's draws are older generations' rows, against half of VA's), so part of the lower train loss is expected without
  extra over-fitting; the held-out CE is the firmer reading. Its entropy is lower on held-out rows, and so is its
  collect prior's.
- **VW's own search corrects its prior more.** KL(target ‖ prior) is 1.400 against 1.329. **Its policy also moves more
  per generation, not less**: probe KL 0.145 against 0.114.
- **How stale the targets are, in Elo.** A drawn VW row is on average 1.0 generation older than a VA row, and the
  oldest window generation is 3 older. The main line gained 1.8 Elo a generation at 100 sims (+19.2 / 10.5) and 2.2 at
  256 (+23.4 / 10.5). So VW's policy targets come from searches about **2 Elo** weaker on average, and at most about
  5–7 Elo weaker for the oldest rows.
- **No compounding is resolved.** The per-generation VW − VA readings do not grow over 76–79 (Q p 0.17 at 100 sims and
  0.60 at 256).

**Which reading the data support.**

- **"Stale targets" in the sense of a weaker teacher is too small by an order of magnitude:** about 2 Elo against −35.
  If staleness is the channel, it acts through the targets' distribution: the old net's search improving the old net's
  prior, on positions the old net reached. Target strength is not it.
- **"Fewer presentations of the newest data" fits generation 68 poorly; elsewhere it is not tested.**
  - At generation 68 the fresh rows' CE got worse (1.613 → 1.704), not merely less improved. A pure recency deficit
    predicts a smaller gain, not a loss. This is the one reading against it.
  - Lifetime presentations are equal in expectation (2.03 against 2). This reading is about timing, though: the
    newest rows get about half the draws before the net plays the next collect (42,024 against 84,294), and lifetime
    equality does not bear on that.
  - VW's larger per-generation probe KL (0.145 against 0.114) is not a clean test either. With-replacement draws over
    a four-generation window can move the net for reasons other than recency.
- **What the banked data fit better is a third reading from inside the declared bundle.** Re-presentation through the
  with-replacement sampler and the window over-fits the policy: rows drawn 3 or more times, and generation 65–66 rows
  given a third presentation at VW68. The signs are a lower train loss, a sharper policy, a higher held-out CE on
  common and own rows, no value effect, and larger generation-to-generation moves.
- **This is a conjecture fitted to proxies.** None of these losses is a strength measurement. Over-fitting and stale
  distribution are not separated by any banked reading.
- **Between the two readings named in the brief, neither is supported over the other.** The measured part is where
  the harm sits (the policy, generalisation) and what it is not (a 2-Elo teacher gap, a lifetime shortfall of
  presentations).

**A discriminating follow-up** (named, not proposed for launch):

- **CPU only, no GPU.** Score VA79 and VW79, raw and average, on held-out rows grouped by age: generations 76–79 of
  both lines' collects, with the pin's loader. Stale-distribution predicts VW fits older generations relatively better
  and the newest worse. Over-fitting predicts VW worse at every age.
- **Two arms against VA at equal updates**, each changing one part of the bundle:
  - a two-generation window sampled with replacement (the sampler alone);
  - a four-generation window whose newest generation keeps half the draws, exact-once where the pin allows (the old
    rows alone).

#### VE: carried EMA against the within-phase tail average

**Measured.**

- **At generation 68 the two averages are the same net in effect.** On the common rows VE68's average scores CE 1.5413
  against VA68's 1.5407, and NLL 0.6725 against 0.6716. The bias-corrected EMA over one phase is close to the tail
  average.
- **VE's average differs by carrying.**
  - Decay 0.996 means an age of about 249 updates. The tail average's mean age is about 165.
  - VE's record reports about 499 effective points from VE73 on (285 at VE68), against VA's 323–338 tail points.
  - VE's playing net sits farther from its raw net: L2 35.2 against 32.8.
- **On own held-out rows (69–79), average − raw:**
  - policy CE −0.056 against VA's −0.050;
  - value NLL −0.009 against VA's −0.019.

  The rows are not common, so this is suggestive only.
- **VE's collects look like VA's:** KL(target ‖ prior) 1.324 against 1.329, prior entropy 1.443 against 1.450, draw
  rate 0.093 against 0.094, probe KL 0.113 against 0.114. Nothing in the banked losses separates the two lines beyond
  the average itself.
- **The 100-versus-256 pattern is not resolved from noise.**
  - The paired depth interaction D₁₀₀ − D₂₅₆ is +15.1 [−8.2, +38.4], z 1.27.
  - At 100 sims the four generations agree: Q 0.77, p 0.86, range +5.4 to +27.2.
  - At 256 sims one block carries the mean: generation 78's +33.9 against −7.0, −16.1 and −9.6. Q is 5.96, p 0.11.
    Without generation 78 the mean is −10.9; without any one of the others it is +2.8 to +5.8.
  - The never-reused pilot went the other way: VE79 − VA79 +6.4 at 100 and +66.9 at 256, on other pairs and e2050.
  - Single 200–400-pair blocks scatter by ±30–50 Elo here. "Helps at 100, not at 256" is not distinguishable from
    that scatter.

**Conjecture.**

- **A longer-memory playing average smooths phase-to-phase noise in the raw net.** The arm S / arm K screens showed the
  same thing in a collapsing line.
- **It may buy a small gain in a line that does not collapse.** On this run's readings the mean-of-depths interval
  puts that gain under about 20 Elo (UB95 +19.9; alone, +33.0 at 100 sims and +16.2 at 256), with zero not excluded.
  Nothing here shows a depth-specific effect.

#### Main line: VA50 → VA60 → VA67 → VA76–79

Absolute readings against the rung (score, Elo). "VA76–79" pools the four generations, each on its own pairs.

| Net (generations from VA50) | 100 sims vs e1750, pairs [0, 800) | 256 sims vs e2050, pairs [0, 800) | 256 sims vs e2200, pairs [0, 1600) |
|---|---|---|---|
| VA50 (0) | 0.534 (+23.7) | 0.579 (+55.6) | — |
| VA60 (10) | 0.562 (+43.0) | 0.631 (+92.9) | — |
| VA63 (13) | 0.538 (+26.5) | 0.656 (+112.3) | — |
| VA67 (17) | 0.585 (+59.9) | 0.688 (+137.5) | 0.472 (−19.5) |
| VA76–79 (26–29) | 0.608 (+76.3) | not played | 0.506 (+3.9) |

**Steps (paired on the same pairs).**

| Step | 100 sims vs e1750 | 256 sims |
|---|---|---|
| VA60 − VA50, [0, 800) | +19.3 [−5.0, +43.6] | +37.3 [+13.3, +61.2] (e2050) |
| VA63 − VA60, [0, 800) | −16.5 [−39.9, +7.0] | +19.4 [−4.3, +43.1] (e2050) |
| VA67 − VA63, [0, 800) | +33.3 [+10.0, +56.7] | +25.1 [+1.6, +48.7] (e2050) |
| VA67 − VA50, [0, 800) | +36.2 [+12.8, +59.6] | +81.8 [+58.8, +104.9] (e2050) |
| VA76–79 − VA67, [0, 800) | +16.5 [−7.0, +40.0] | +21.3 [−1.9, +44.5] (e2200) |
| **VA76–79 − VA67, [0, 1600)** (deciding) | **+19.2 [+2.3, +36.2]** | **+23.4 [+7.1, +39.7]** (e2200) |

- **Pace per generation.**
  - At 100 sims: +2.1 Elo a generation over VA50 → VA67 (+36.2 / 17), and +1.8 over VA67 → VA76–79 (+19.2 / 10.5).
  - At 256 sims: +4.8 a generation on e2050 (+81.8 / 17), and +2.2 on e2200 (+23.4 / 10.5).
  - The registration extrapolated +47 at 256. The realised +23.4 is half that.
- **The 256 rung change.**
  - VA67 reads +132.8 on e2050 and −19.5 on e2200 over pairs [0, 1600), so the rungs sit 152.3 [135.5, 169.0] apart
    for this net.
  - The one same-rung check is the never-reused pilot (unregistered, 200 pairs). On e2050 it reads VA79 − VA67 at
    **+23.7** [−26.8, +74.1]. That agrees with e2200's +23.4, but it is far too coarse to rule out a rung effect.
  - Whether the 256-sim pace slowed, or e2200 reads differences smaller than e2050, is not separated here.
- **Cost and pace.**
  - Dropping the loop matches cut a main-line generation from **17.94 to 8.37 min**. Collect + train was unchanged:
    8.34 → 8.37.
  - The same GPU-hour now buys 2.14 × the generations.
  - Elo per GPU-hour rose at 100 sims (+7.1 → +13.1) and held level at 256 (+16.1 → +16.0). The driver's caveat
    applies: different rungs, generation spans and nights, so this is reported only.
  - The new figure counts only VA's own generations, not the arms or the cells.

### Limits

- **The rung at 256 changed to e2200** by the registered pilot. The arm contrasts share the rung, so they are unaffected.
  The main-line reading at 256 is on e2200, and its comparison with the earlier e2050 pace is across rungs (above).
- **The pooled generations are one lineage per line, not independent snapshots.** The four d_g share each line's
  history, so they average snapshot noise only partly.
- **Snapshot noise τ ≈ 10 Elo per net** (the registered planning value) is not in any rule interval. As an illustration
  with τ = 10, spread √(SE² + τ²/2) for arm contrasts and √(SE² + 1.25 τ²) for the main line:
  - VE − VA reads +15.4 [−7.0, +37.8] and +0.3 [−20.7, +21.4].
  - VW − VA reads −33.1 [−55.2, −11.0] and −36.4 [−58.1, −14.7]. Both still exclude zero.
  - VA − VA67 reads +19.2 [−8.5, +46.9] and +23.4 [−3.9, +50.7]. Neither excludes zero.

  So CONTINUED IMPROVEMENT depends on VA67 not sitting high among its neighbours. Its registered residual from VA's
  50–67 trend was +6.7 at 100 sims (e1750) and −0.6 at 256 on e2050; no residual was registered on e2200, the rung read here.
  The words stand as registered.
- **VE and VA share generation 68's games** (byte-identical, with VW too) and VE68's raw net (tensor-identical). Every
  generation's openings are common to the three lines. This is the registered design: VE's own data begin at
  generation 69. Common openings reduce the variance of the differences; they do not bias them.
- **VA67's e1750 cells come from the depth run** (2026-12-11), as registered. Its e2200 cells and all line cells were
  played in this run, block by block, side by side.
- **The VW word is for the bundle:** window, sampler, recency and no snapshot. The mechanism above does not separate
  them.
- **One trajectory and one seed per line.**
- **The mechanism's losses are proxies.** Policy CE, entropy, probe KL and collect KL are not strength measurements.
  Only generation 68 is on common held-out rows.

### Cost (actual)

| Stage | Wall (EST, 2026-12-12) | h |
|---|---|---|
| Start checks + `run_VE` / `run_VW` lean prepares | 05:56:28 → 05:57:54 | 0.02 |
| 36 phases (VA → VE → VW per generation; launches VA 1.81 h, VE 1.82 h, VW 2.00 h start → rc=0) | 05:57:54 → 11:36:12 | 5.64 |
| Rung pilot (12 cells, 0.39 h start → done) + re-check + rung | 11:36:12 → 12:07:50 | 0.53 |
| Deciding cells (96 line cells 3.18 h + VA67's 16 on e2200 0.68 h, start → done; gates between) | 12:07:50 → 17:16:00 | 5.14 |
| Re-check (164 cells) + rule + report | 17:16:00 → 17:16:11 | 0.00 |
| **Total (GPU-bound, sequential; the GPU was the run's alone)** | 05:56:28 → 17:16:11 | **11.33** |

The registered estimate was ≈ 10.65 h with the fallback at 256 sims only. The deciding stage took 5.14 h against
≈ 4.54 h registered. The cells' own start → done time was 3.86 h; the 40 s gate before each cell and the per-cell
checks took the rest.

### What it means for the next run (information only; no registration here)

- **By the registered consequence, the main line continues from VE79 with VE's setting.** That is
  `--weight-average ema --weight-average-decay 0.996`, carried from VE79's sealed `weight_average_state.pt`. The raw
  net trains; the average plays.
- **VA79 is now a sibling, not the main line.** VW's bundle is not adopted.
- **This is an operating choice.** The next line's readings should not treat VE as having been shown stronger.
- **Resign joins with it.** Per the VG record's coordinator note, resign joins the scratch main-line recipe at the
  next registration after this run. So the next main-line run changes two things against VA's recipe: the carried
  average, and resign.

### Reproduction

Inputs were copied read-only from the bank to a scratch directory. The scripts ran from there on CPU only (2 cores,
nice 19, the lint-ci-pin Python 3.13). None ran from a bank path.

```bash
python -I copy_inputs.py <the bank> <scratch>/inputs
python -I rederive_vi.py <scratch>/inputs <scratch>/inputs_sha256.txt rederive_vi.json > rederive_vi.log
python -I pilot_bridge.py <scratch>/inputs <scratch>/inputs_sha256.txt > pilot_bridge.out
python -I starts_check.py <the bank, read only> > starts_check.out
python -I raw68_compare.py <the bank, read only> | cut -c1-400 > raw68_compare.out   # CPU torch, weights_only
```

Bank directory `analysis_vi_verdict_20261212/` (read-only; `SHA256SUMS` sha256
`8b25ebee2782f2ed41caf0e6e479a4f0c4078d86692d3869c1e808eeb2ed6e48`):

| File | sha256 |
|---|---|
| `README.txt` | `485575ea3ef0c9baa39e3359d2a40da5f3552eb8bafa446e44f97c04e5989bf8` |
| `copy_inputs.py` | `afbfa970430003548b64d33fb6acd45fb56d81a43abd36571d3aa313c872ff66` |
| `inputs_sha256.txt` (1,355 copied inputs + 78 weights hashed in place, bank-relative paths) | `e3c93c319961946ba89eefd0d9ac15a9ede170ac0fbf8f8e81961be21ae135ef` |
| `pilot_bridge.out` | `de1781ebf941e4651b79abd84d11029fe7137fb68fad74d8d41987437ece7b4a` |
| `pilot_bridge.py` | `25c03fd95bf7c6c8311eeb39f73410969063bf877e9d768ed94bd0febd754264` |
| `raw68_compare.out` | `caa0cbb1089f59bc36e335191077fa805be672e2382a2b3de9ad63951c97ca17` |
| `raw68_compare.py` | `1d60cbe4ca5537bdfa8c245b7373b4356a61284aeecd13f13fc26827c178a0b0` |
| `rederive_vi.json` | `371902446e6c3a8a0ca798e41a585793235b8abee9256252c265e91e54b21cb8` |
| `rederive_vi.log` | `439bbb7ae27b2f392c8376da282df7650f91be74830b8aa4369d27e18fc3d72f` |
| `rederive_vi.py` | `91bdd3ed82d6f0330198491c1434276087e1c4e4437821e80c04bdb06646b940` |
| `starts_check.out` | `d09947fae4865d74d9a1bdf499104d2e9ec7ef7a6b8931fd962007d2894ddeb5` |
| `starts_check.py` | `553e55e817d9537348407725419a48303cfc9c4c47ebc4c166bdba69505dc39d` |
| `vi_arms_log_lines.txt` (the 498 ` VI: ` lines of `arms.log`) | `35ff6593ed0b11de0772a20357118a99402a89809e5dd7bb678b1e2b68780d5a` |

**Bank writes by this verdict:** the new directory `analysis_vi_verdict_20261212/` only, written by a no-clobber copy
and then made read-only. Nothing else in the bank was written.
