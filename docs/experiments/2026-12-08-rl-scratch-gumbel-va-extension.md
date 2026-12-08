# 2026-12-08: RL — the VA extension: arm VA continued unchanged from generation 21 to 26 (registered; launched 2026-12-08 10:49:53; **READ 2026-12-08: STILL IMPROVING** — VA26 − VA21 pooled 800 games +92.0 [+68.3, +116.5] at 100 sims, +78.2 [+55.6, +101.4] at 256)

Arm VA (V's value settings plus the weight average playing) read SUCCESS against the V extension at both depths. This
record asks whether VA **keeps** gaining over five more generations, with nothing changed.

Parent: [the V extension and arm VA](2026-12-08-rl-scratch-gumbel-v-extension-and-arm-va.md) (Part 2 verdict SUCCESS).
Rule form: that record's Part 1 (the V extension), clause for clause.

## What is known when this is written

From the parent record's Part 2 verdict (bank `rl-scratch-gumbel-20261206`, `run_VA/`, `run_x_VA_V/`, `arms.log`):

- **VA21 − V21, pooled 800 games per depth**: +109.5 [+85.2, +134.8] at 100 sims and +112.8 [+89.4, +137.2] at 256.
  Unlike V's own five generations (V21 − V16 +157.7 at 100 against +29.2 at 256), the averaging gain has no depth gap.
- **At 100 sims most of the step chain is generation 17.** VA's steps 17–21 (average(g) vs the previous playing net, 400
  games, 100 sims): +137.0, +8.7, +5.2, +53.4, +5.2. After generation 17 they sum to about +72, with three of four
  not resolved from zero.
- **The average beats its own raw final in every generation, by +47 to +140** (+139.0, +47.2, +128.0, +98.1,
  +140.0; LB95 > 0 each time), **at 100 sims**. Arm S's gap fell from a collapse-inflated +321 to +131–150; VA's
  stayed at about S's later level.
- **At 256 sims the mechanism is different** (reported-only matches, one seed, generation 21): VA21's average − its
  raw net is +4.3 [−28.3, +37.1], and VA21 raw − V21 raw is +80.4 [+47.5, +114.9] (−90.6 at 100). So at depth the
  VA-over-V gain sits in the raw net trained on the average's games, and at 100 sims in playing the average. Average −
  raw at 256 has been measured for no other generation; this extension adds it for 22–26 (reported only).
- **The V extension's pace at 256 sims**: V21 − V16 +29.2 [+7.0, +51.6] over five generations, about **+6 Elo per
  generation**. The V extension read STILL IMPROVING on that.
- No held-out loss separates VA21's average from V21 on V's own games (value NLL −0.000, policy CE +0.017); the
  average's clear advantage is over its own raw net, in both heads.
- V's held-out value NLL was flat over generations 17–21 on V's own recent games (V21 − V16 −0.010, z −1.3) while the
  policy CE fell (−0.130, z −11.2). The owner suspects the value data is the limit, and asked to start optimising row
  selection. A training-window screen is not part of this run (Part 2).

## Part 1 — the VA extension

### Question, hypothesis and reference

- **Question**: does VA26 (its average) beat VA21 (its average) at 100 and 256 sims?
- **Hypothesis**: VA keeps improving at least at the V extension's pace at 256 sims, about +6 per generation (+30 over
  five).
- **Reference**: VA21's sealed average. This is a within-arm progress reading, like the V extension: there is no
  parallel control arm, so "still improving" means "VA26 is stronger than VA21", not "stronger than an alternative".

### Design — arm VA unchanged

- Same launcher (`launch_scratch_VA.sh`, sha256 `3c798d1b…`, the file arm VA ran 17–21 with), same pin
  `5bc99931fbc702118717370b4ff37294cd7db05e`, same run directory (`run_VA`), same settings: V's value settings
  (`--value-head-lr-mult 0.25 --w-wdl 0.25`) and `--weight-average tail --weight-average-tail-start 0`. The average
  plays (the next collect and every match); the raw `model.pt` and its optimizer state train on.
- Only `MAX_GEN` rises, 22 … 26, one generation per launcher call. Each generation runs the loop's own matches: the
  100-sim step (average(g) vs average(g−1)) and average-vs-raw, and at generation 26 the anchored pair (`vs_back5_s256`
  = VA26 vs VA21, both averages, and VA26 vs generation 1).
- Bank driver `run_VAext.sh`, readiness check `check_VAext_ready.sh` (both new; modelled on `run_Vext.sh` /
  `check_Vext_ready.sh`; no existing bank file is edited).

### Deciding yardstick (VA26 − VA21, both averages, at 100 and 256 sims): one fixed sample of 800 games per depth

Bank directory as working directory. Each side plays its playing weights (the launcher's `play_file`:
`model_avg.pt` for both generations).

```bash
# block 1 (seed 2026120602)
#   100 sims:
env -u ARM XA=VA XB=VA XGEN=26 XGEN_B=21 XCS=1.0 ./launch_scratch_VA.sh xmatch
#   256 sims: the loop's own match at generation 26 -> run_VA/arenas/g0026_vs_back5_s256/
# block 2 (seed 2026120603)
env -u ARM XA=VA XB=VA XGEN=26 XGEN_B=21 XCS=1.0 XSEED=2026120603 ./launch_scratch_VA.sh xmatch
env -u ARM XA=VA XB=VA XGEN=26 XGEN_B=21 XCS=1.0 XSIMS=256 XSEED=2026120603 ./launch_scratch_VA.sh xmatch
# deciding: blocks_rule.py pool <block 1> <block 2> per depth, then the rule below
```

- The arena settings are the parent record's: c_scale 1.0 on both seats, the loop's paired EVAL openings
  (`067675c2…`, 16 plies), 400 games per block, at arm K's pin for the xmatches (arena code byte-identical to VA's pin)
  and VA's pin for the loop's own match.
- `run_VAext.sh` requires every block record to have VA26's sealed `model_avg` sha as candidate and VA21's sealed
  `model_avg` sha as reference, with 400 of 400 games, and pools only those (`blocks_rule.py`, sha256 `52f2ba61…`,
  unchanged).
- Block 1 is reported as descriptive and decides nothing. There is no conditional look and no third block.

### Pre-committed rule (on the pooled 800 games per depth)

The V extension's rule, clause for clause, in this order (`blocks_rule.py rule vext`; the driver only rewrites its
printed label from "V21-V16" to "VA26-VA21"):

1. **REGRESSED**: VA26 − VA21 UB95 < 0 at **either** sim count.
2. **STILL IMPROVING**: VA26 − VA21 LB95 > 0 at **both** 100 and 256 sims.
3. **PLATEAU**: VA26 − VA21 UB95 < +40 at **both** sim counts.
4. **NOT RESOLVED**: anything else. A `null` bound reads as ±∞.

**INVALID** (no verdict): any generation 22–26 whose records do not show ALL of the following (`run_VAext.sh` checks
them after each generation and stops otherwise; the same checks `run_VA.sh` made for 17–21):
- V's value conditions: `value_head_lr` applied, mult 0.25, realised step ratio 0.25 on every update;
  `realised_w_wdl` 0.25;
- settings `weight_average` = (tail, 0.0, 0.99), the exact-once schedule with `presentations` 2;
- `model_avg.pt` sealed, its record covering every update 1 … `updates` (points = updates), its sha equal to the
  sealed file;
- the train restored generation g−1's raw `model.pt` (and its trainer state); the collect played generation g−1's
  sealed average;
- the step match and the average-vs-raw match played those files, by recorded sha;
- train and collect at `5bc99931f`, clean;
- `run_config.json` `changes` = K's, V's and VA's one change each, nothing added.

**The per-generation rate being tested.** The pooled 800-game interval is about ±24 per depth. So:
- STILL IMPROVING needs a pooled gain of about +24 or more at both depths, **about +5 per generation**. The V
  extension's +6 per generation at 256 (+29.2 [+7.0, +51.6]) sits just above that line.
- PLATEAU needs pooled estimates below about +16 at both depths (UB95 < +40), **about +3 per generation or less**.
- A true pace of about +3 to +5 per generation will usually read NOT RESOLVED.

**What each word means.**
- **REGRESSED**: VA26's average is weaker than VA21's at one depth or both.
- **STILL IMPROVING**: five more unchanged generations added a resolved gain at both depths. It does not say the gain
  is large: a reading at the line is about +5 per generation.
- **PLATEAU**: UB95 < +40 at both depths, and the gain is not resolved at both (STILL IMPROVING is read first). The
  clause bounds the gain, not the point estimate: whatever VA gained in 22–26 is below about +8 per generation at both
  depths (+40 over five), and the estimates can be as high as about +16. A resolved gain at one depth only can still
  read PLATEAU (for example +25 [+1, +39] at 100 sims with +10 [−14, +34] at 256). The next lever is not "more of the
  same generations".
- **NOT RESOLVED**: the match could not tell. A gain smaller than the match resolves, no effect, and a small loss all
  remain possible.

**How a depth split reads (stated before data).** The parent record found the two depths composed differently at
generation 21 (VA21 average − raw +140.0 at 100 sims and +4.3 at 256). The likeliest uneven outcome here is a resolved
gain at one depth only. For example, +100 [+76, +124] at 100 sims with +10 [−14, +34] at 256 reads **NOT RESOLVED**
(neither STILL IMPROVING, which needs both depths, nor PLATEAU, which needs UB95 < +40 at both). The reported-only
readings (average − raw at 256 for generations 22–26; VA26 raw − VA21 raw at 100 and 256) exist to locate such a split
in the raw net or in playing the average. They cannot change the word.

### Reported with the verdict (none enters the rule)

- VA's steps 22–26 and average-vs-raw per generation (the loop's 400-game matches), the count of steps with UB95 < 0.
- VA26 vs generation 1 at 100 sims (saturated last time).
- **Played by the driver after the rule line** (the coordinator's addition, 2026-12-08; 400 games each, the loop's arena
  at VA's pin, seed 2026120602, under `run_VAext_reported/`; each record is checked for its nets' sealed sha256 and its
  sims, and a record that fails the check is logged as refused, not read):
  - each generation's average − its own raw net at **256** sims, generations 22–26 (the loop plays this pair at 100
    only; on VA21 it was +140.0 at 100 but +4.3 [−28.3, +37.1] at 256, parent record);
  - VA26 raw − VA21 raw at 100 and at 256 sims: does the raw net that trains on the average's games keep improving?
    On arm VA's own generation 21, the raw-vs-raw reading against V21 changed sign with depth (Part 2 verdict of the
    parent record), so both depths are read.
- The parent record's mechanism statistics for VA22–VA26, raw and average, on the same fixed board set and VA's own
  generation-26 held-out rows (CPU, banked scripts of `analysis_va_mech/`).

## Part 2 — no window screen in this run

A training-window screen (generation 26's phase re-trained on the last 2, 4 or 8 generations' rows) is **not part of
this run**. The trainer's `--window` exists only with `--sample-with-replacement`, which draws rows at random: older
rows would average 2.25–2.5 views in a one-phase shadow, with a random tail above that, against the owner's standing
limit of exactly one use per stored row and never more than two views per row including mirrors. A window that keeps
that limit per row needs trainer support (an exact-once schedule over a multi-generation window). The screen will be
registered separately once that code exists. The driver has no screen section: no setting switches one on.

## Readiness and launch

`check_VAext_ready.sh` runs before every stage (each generation, each block match, each reported-only match) and exits 0 only
if all of these hold:
1. `launch_scratch_VA.sh` is byte-identical to the file arm VA ran with (`3c798d1b…`), names VA's pin, and VA's
   worktree is at the pin with no tracked edits;
2. `blocks_rule.py` is the registered file (`52f2ba61…`);
3. arm VA's registered run is complete: generation 21 sealed with its `model_avg`, its four deciding blocks banked
   with `DONE` markers, and `arms.log`'s "arm VA reached generation 21 with its cross-arm matches";
4. **this record's PR is merged** on GitHub;
5. no `STOP_ALL` in the bank;
6. **no other bank stage or driver is running**: no live `launcher.pid` in any `run_*` directory but the extension's
   own, no live `arms_*.pid` but `arms_VAext.pid`, and no other live process running a bank `*.sh` script that is not
   an ancestor of the check. That covers the outside-anchor ladder (`run_anchor.sh`, `arms_anchor.pid`), which runs
   before this extension, and any queue.

There is no chain script: the coordinator starts `run_VAext.sh` by hand after the outside-anchor ladder.

## GPU order and cost

From arm VA's measured stage times (`run_VA/timeline.txt`, generations 18–21): collect + train 7.5–7.6 minutes, the
step match 2.6–2.9, average-vs-raw 2.5–2.8, launcher overhead about 40 s between stages; the 256-sim block match
6.9–7.2 minutes.

| Part | Stages | ≈ GPU time |
|---|---|---|
| VA extension | 5 generations × ≈ 15 min (collect + train, step, average-vs-raw, overhead); generation 26's anchored matches ≈ 8 min (`vs_back5_s256` = block 1 at 256, and vs generation 1); block 1 at 100 sims, block 2 at 100 and 256 ≈ 14 min | **≈ 1.6 h** |
| Reported-only matches after the rule | average − raw at 256 for generations 22–26 (5 × ≈ 7 min); VA26 raw − VA21 raw at 100 and 256 (≈ 3 + 7 min) | **≈ 0.8 h** |

## Recovery

- The extension writes only `run_VA/` stages from generation 22 on, `run_x_VA_VA/` (new), and bank-level logs
  (`arms.log` lines, `launch_VAext.out`, `launch_xVAext.out`, `arms_VAext.pid`). Arm VA's generations 0–21 and its
  verdict files do not change. Rollback = delete `run_VA/loop/gen_0022` … `gen_0026`, `run_VA/arenas/g0022*` …
  `g0026*` and `run_x_VA_VA/` (owner).
- The reported-only matches write only `run_VAext_reported/` (new).
- `run_VA/loop/STOP` drains a running collect. `STOP_ALL` in the bank stops the driver between stages. Resume = rerun
  the driver: sealed stages, and finished matches are skipped.
- Exit codes: 0 done or `STOP_ALL`; 1 a stage failed; 3 not ready; 8 the GPU gate stayed busy (reported-only
  matches); 12 INVALID (extension).

## Confounds

- **One seed of the loop**; within-arm reference (no parallel control). The two match seeds share VA26 and VA21: they
  resample openings, not training.
- **VA's steps are mostly flat after generation 17**, so a resolved gain over five generations may need a pace the
  extension has not shown yet.

## Launch note

Launched 2026-12-08 10:49:53 after #1868 merged; finished 13:20:47, driver exit 0 (verdict below). CPU dry runs, before the PR (scratch, not banked):

- **Readiness check** on the real bank: every condition read correctly. It refused on the placeholder PR number and on
  the running reported-only queue (`queue_x.sh`, and its `launch_scratch_VA.sh xmatch` children, `run_x_V_S/launcher.pid`).
- **Generation validity** (`valid_to`, the driver's own code with the start generation varied) on arm VA's real
  records: generations 18–21 all ok; generation 17 refused (its collect is V's, played by V16's raw net at V's pin);
  with arm V's pin as the expected pin (mutant), every generation refused.
- **Deciding section** on a stub bank (fixture match records, stub launcher; the driver's own text): always 3 xmatches
  (block 1 at 256 is the loop's match). Scenarios: pooled STILL IMPROVING; pooled PLATEAU (zero gain); REGRESSED at 256
  only; NOT RESOLVED (+25 at 256); block 1 STILL IMPROVING at both depths but pooled PLATEAU (reads PLATEAU).
  Mutants: deciding on block 1 reads UNREADABLE; using arm VA's rule (`rule va`) on the PLATEAU data reads NOT
  RESOLVED instead of PLATEAU; an xmatch that played VA21's raw net instead of its average stops INVALID (exit 12).
- **Reported-only matches** on the same stub bank: seven matches (average − raw at 256 for generations 22–26, VA26 raw
  − VA21 raw at 100 and 256) with the named nets and sims, each logged as a checked reading; with every match realised
  at 100 sims (mutant, the failure the coordinator's own raw-vs-raw script had on its first 256-sim run), the six
  256-sim records are logged as "record refused" and not read. With `WINDOW_SCREEN=1` set in the environment
  (the variable an earlier draft read), the driver still plays only those matches and prepares no shadow.
Bank files (new; written as new files, nothing existing edited): `run_VAext.sh` (sha256 `8e02059d…`) and
`check_VAext_ready.sh` (sha256 `f906d778…`, `REC_PR=1868`). An earlier draft of the driver carried the window screen;
it was removed before launch (coordinator's decision, owner limit above). Installed in the bank, the check refused on "PR 1868 not
merged" and on running bank scripts (the coordinator's `xraw_match.sh` matches, then the outside-anchor ladder
`run_anchor.sh`), as it should.

## Verdict (2026-12-08): the VA extension — **STILL IMPROVING** by the registered rule

Launched 10:49:53 (`run_VAext.sh`), finished 13:20:47, driver exit 0. All five generations passed the registered
validity checks. The rule line is in `arms.log` at 12:33:31.

### The deciding reading

VA26 − VA21, both averages (`model_avg.pt`), two 400-game blocks per depth:

| depth | block 1 (seed 2026120602) | block 2 (seed 2026120603) | **pooled 800 games (deciding)** | pentanomial (pooled) |
|---|---|---|---|---|
| 100 sims | +107.5 [+75.2, +141.8] | +76.8 [+42.6, +112.5] | **+92.0 [+68.3, +116.5]** | 141/34/162/17/46 |
| 256 sims | +79.5 [+48.2, +112.2] (the loop's `vs_back5_s256`) | +76.8 [+44.6, +110.4] | **+78.2 [+55.6, +101.4]** | 127/29/181/20/43 |

**Rule** (the V extension's, clause for clause): REGRESSED does not fire (UB95 ≥ 0 at both depths). **STILL
IMPROVING** fires: LB95 > 0 at both 100 and 256 sims (+68.3 and +55.6). PLATEAU and NOT RESOLVED are not reached.
This is the word the driver printed, and the rule was applied as registered.

**Verified independently** (`analysis_vaext_mech/verify.py`, stdlib only, from the per-game rows in each match's
`games.jsonl`). I rebuilt each pair's score from the two games' `score_candidate` and recomputed the pentanomial, Elo
and normal interval for each block. All four blocks agree with their `results.jsonl` to 0.01 Elo. Each record shows:

- 400 of 400 games, seed 2026120602 or 2026120603 as registered;
- 100 or 256 sims on both seats;
- the EVAL book `067675c2…` at 16 plies;
- candidate sha = VA26's sealed `model_avg`, reference sha = VA21's sealed `model_avg` (`d1733d10…`); every sha in
  every match record (deciding and reported-only) checked against the generations' train manifests.

Pooling the two blocks' 400 pair scores per depth gives +92.0 [+68.3, +116.5] and +78.2 [+55.6, +101.4], the
driver's pooled lines exactly. The two seeds draw different opening samples: 200 distinct openings each, 12 shared,
the same 12 at both depths. Clustering the pooled pairs by opening (388 clusters) leaves the bounds at
[+68.3, +116.6] and [+55.3, +101.7]. That was the reviewer's computation, reproduced in
`analysis_vaext_mech/cluster_open.py`.

**Validity** (driver lines, `arms.log` 12:18:23): generations 22–26 all ok.

| generation | updates (= average points) | value-head step ratio | l2 raw-to-average |
|---|---|---|---|
| 22 | 317 | 0.25 | 31.36 |
| 23 | 319 | 0.25 | 31.28 |
| 24 | 320 | 0.25 | 31.50 |
| 25 | 321 | 0.25 | 31.64 |
| 26 | 321 | 0.25 | 31.86 |

VA26 against generation 1 at 100 sims: 200 of 200 pairs won (score 1.000). It is saturated, as last time.

### What the word supports, and what it does not

- **Five more unchanged generations added a resolved gain at both depths**, about +18 per generation at 100 sims and
  +16 at 256 as point estimates. That is well above the registered line of about +5 per generation, and above the V
  extension's +6 per generation at 256.
- It is **one five-generation reading on one loop seed**, within the arm. "VA26 is stronger than VA21" does not show
  that the loop keeps improving: the next five generations are a separate question, and one better checkpoint is not
  a trend.
- The match is **self-play family**. Both sides use the same search and arena settings and the same openings policy
  as the loop's own matches. It says nothing about strength against an outside opponent. **The outside ladder has not
  been run for VA26.** The only planned outside reading of VA26 is the one arm D's `anchor_D.sh` will play
  (VA26 and D26 against Stockfish e1600 at 100 and 256 sims, reported only), after arm D finishes.

### The steps and the five-generation reading (reported only)

The loop's own steps at 100 sims, average(g) − average(g−1), 400 games each:

| step | Elo |
|---|---|
| 22 | +13.9 [−18.8, +46.9] |
| 23 | −6.1 [−39.8, +27.5] |
| 24 | +10.4 [−19.9, +40.9] |
| 25 | +12.2 [−19.2, +43.7] |
| 26 | +31.4 [−2.3, +65.6] |

- **No step is individually resolved**, and none has UB95 < 0 (the registered count: 0).
- Their sum is **+61.8**. Treating the five as independent, its SE is about 37 Elo, so the sum's 95 % interval is
  roughly [−11, +134] (`verify.log`).
- The pooled five-generation reading is +92.0 [+68.3, +116.5]. The difference, about 30 Elo, is z ≈ 0.8 against the
  combined error. **The two are consistent.**
- Steps are not additive by construction (each is a different pair on its own opening sample). The steps alone could
  not have shown a resolved gain; the one direct match does.

### Depth composition (reported only; no cause is claimed)

| reading | 100 sims | 256 sims |
|---|---|---|
| VA26avg − VA21avg (pooled, deciding) | +92.0 [+68.3, +116.5] | +78.2 [+55.6, +101.4] |
| VA26raw − VA21raw (one block) | **+147.2 [+113.5, +183.7]** | **+36.6 [+5.6, +68.2]** |
| for comparison, V21 − V16 (raw, pooled; V extension) | +157.7 [+132.1, +184.9] | +29.2 [+7.0, +51.6] |

- **The averaged nets gained about the same at both depths.**
- **The raw nets show the 100-heavy pattern** of V16 → V21: a large gain at 100 and a small one at 256.

Average − raw per generation (the playing average against its own raw final, 400 games each; 100 sims = the loop's
match, 256 sims = `run_VAext_reported`):

| generation | 100 sims | 256 sims |
|---|---|---|
| 17 | +139.0 [+105.0, +175.7] | — |
| 18 | +47.2 [+16.0, +79.1] | — |
| 19 | +128.0 [+94.4, +164.0] | — |
| 20 | +98.1 [+63.7, +134.4] | — |
| 21 | +140.0 [+105.5, +177.4] | +4.3 [−28.3, +37.1] (parent record) |
| 22 | +54.3 [+20.6, +89.1] | +39.3 [+8.0, +71.1] |
| 23 | +62.3 [+30.4, +95.4] | +38.4 [+5.8, +71.6] |
| 24 | +72.2 [+40.6, +105.2] | +30.5 [−3.3, +64.8] |
| 25 | +124.0 [+89.8, +160.7] | +106.6 [+73.0, +142.2] |
| 26 | +56.1 [+25.3, +87.7] | +16.5 [−16.3, +49.6] |

At 256 sims the average − raw gap moved from +4.3 at generation 21 to +39 / +38 / +31 / +107 / +17 in 22–26. Read
plainly:

- Every one of these is a **single 400-game cell** with a 95 % half-width of about ±33.
- Three of the six 256-sim cells exclude zero (generations 22, 23 and 25). Three include it: generation 21's
  (+4.3 [−28.3, +37.1]), generation 24's (+30.5 [−3.3, +64.8]) and generation 26's (+16.5 [−16.3, +49.6]).
- Generation 25's cell is far from the others.

"Averaging contributes more at depth in later generations" and "the generation-21 cell was low and the others are
noise around a modest positive value" both fit these numbers. Two things would separate them, both on banked nets:

- a **second 400-game block** of average − raw at 256 for generations 21 and 26 (pooled to 800 each, the deciding
  format, about 14 min each);
- the same pair at 256 for a few more generations, read as a pre-stated regression of the gap on generation.

Neither is registered. Nothing in this record depends on which is true.

### Generation 25: a weak raw net, a normal average

The step into generation 25 (averages) is +12.2 [−19.2, +43.7], an ordinary step. But generation 25's average beat
its own raw final by +124.0 at 100 sims and +106.6 at 256, the largest gap at 256 in the extension. Its raw net was
weak; its average was not.

That is the pattern of arm K's generation 15, whose raw net collapsed inside one training phase (−258) while an
average of its snapshots did not ([arm S record](2026-12-07-rl-scratch-gumbel-average-plays-arm-s.md)). In K15 the
losses and gradient norms did not show it.

What the banked training traces for VA 24 / 25 / 26 show:

| trace (banked by the train stage) | VA24 | VA25 | VA26 |
|---|---|---|---|
| training loss, phase mean | 1.7013 | 1.6858 | 1.6830 |
| gradient norm p95 (the trace's two chunks) | 1.562 / 1.548 | **1.699 / 1.606** | 1.518 / 1.546 |
| z-clip fire rate (two chunks) | 0.024 / 0.031 | **0.088 / 0.061** | 0.032 / 0.041 |
| own generation's held-out rows: policy CE, average / raw | 1.5835 / 1.6307 | 1.5820 / 1.6286 | 1.6004 / 1.6494 |
| own generation's held-out rows: value NLL, average / raw | 0.6662 / 0.6767 | 0.6553 / 0.6620 | 0.6239 / 0.6274 |
| probe against the previous net: policy KL / top-1 agreement / mean \|ΔQ\| | 0.1516 / 0.767 / 0.064 | 0.1396 / 0.761 / 0.097 | 0.1453 / 0.736 / 0.085 |

- Generation 25 has the **highest gradient-norm p95 and z-clip rate of VA 17–26**. The other nine generations' clip
  rates are 0.016–0.053. It also has the largest mean |ΔQ| against its predecessor of the three.
- **This does not identify a collapse.** In arm K the same clip rate read 0.080 / 0.082 at K15, the collapse, and
  0.080 / 0.084 at K16, which did not collapse; losses and gradient norms did not show K15 at all.
- The held-out losses are ordinary. Average − raw at 25 is −0.047 policy CE and −0.007 value NLL, between generations
  24 and 26. The training loss is lower than generation 24's.
- Only one snapshot of generation 25's phase is banked: update 125 (`snapshots/step_125`).

**The K15 signature, on the same rows.** The value-bias statistic of the arm S and V records, on the same fixed set
(`analysis_collapse_g15/held_g15.npz`, arm K's generation-15 held-out rows: 4,309 rows from 193 games). Q is mean
side-to-move P(W) − P(L); CW is the confident-wrong share (max WDL probability ≥ 0.75 and the argmax is not the
outcome). Outcome mean +0.034 on all rows, +0.007 on ≥ 23 pieces. Clustered SE of Q ≥ 23 is 0.008–0.013 for every net.

| Net | Q, ≥ 23 pieces | Q, all | CW, all | CW, ≥ 23 | value NLL | policy CE |
|---|---|---|---|---|---|---|
| VA21 raw | −0.120 | −0.076 | 4.50 % | 2.45 % | 0.605 | 2.224 |
| VA21 average | +0.021 | +0.035 | 3.37 % | 1.19 % | 0.587 | 2.147 |
| VA22 raw / average | −0.019 / +0.024 | +0.002 / +0.035 | 4.36 / 3.57 % | 2.15 / 1.48 % | 0.595 / 0.589 | 2.178 / 2.142 |
| VA23 raw / average | +0.013 / +0.032 | +0.012 / +0.037 | 3.85 / 4.15 % | 1.41 / 1.48 % | 0.585 / 0.589 | 2.148 / 2.136 |
| VA24 raw / average | −0.006 / +0.029 | −0.006 / +0.033 | 4.01 / 3.88 % | 1.93 / 1.56 % | 0.587 / 0.586 | 2.176 / 2.145 |
| VA25 snapshot @ update 125 | +0.074 | +0.074 | 3.95 % | 1.70 % | 0.594 | 2.259 |
| **VA25 raw** | **+0.135** | +0.102 | 4.41 % | 2.37 % | 0.590 | 2.200 |
| VA25 average | +0.033 | +0.035 | 3.50 % | 1.26 % | 0.586 | 2.161 |
| VA26 raw / average | +0.026 / +0.034 | +0.016 / +0.036 | 3.57 / 3.62 % | 1.63 / 1.48 % | 0.593 / 0.589 | 2.177 / 2.171 |
| K14 | −0.071 | −0.032 | 2.46 % | 0.44 % | 0.616 | 2.037 |
| **K15 (the collapse)** | **−0.299** | −0.159 | 7.10 % | **7.86 %** | 0.635 | 2.015 |
| K16 | +0.124 | +0.085 | 4.90 % | 2.82 % | 0.618 | 2.009 |

Paired contrasts, mean (z):

| contrast | Q ≥ 23 | CW ≥ 23 | value NLL | policy CE |
|---|---|---|---|---|
| K15 − K14 (the collapse) | −0.228 (−34.8) | +7.41 pp (+6.3) | +0.018 (+1.4) | −0.022 (−2.7) |
| VA25 raw − VA24 raw | **+0.140 (+22.1)** | +0.44 pp (+1.0) | +0.003 (+0.5) | +0.025 (+2.4) |
| VA26 raw − VA25 raw | −0.109 (−16.3) | −0.74 pp (−1.7) | +0.003 (+0.4) | −0.023 (−2.1) |
| VA25 raw − its update-125 snapshot | +0.061 (+11.5) | +0.67 pp (+1.7) | −0.003 (−0.5) | −0.059 (−5.4) |
| VA25 average − VA24 average | +0.004 (+1.6) | −0.30 pp (−1.1) | −0.001 (−0.3) | +0.016 (+3.0) |
| VA25 average − VA25 raw | −0.102 (−21.9) | −1.11 pp (−2.6) | −0.005 (−0.9) | −0.039 (−5.2) |

On VA's own generation-26 held-out rows (3,793 rows, 181 games; outcome mean +0.031) the picture is the same:
VA25 raw − VA24 raw Q +0.115 (z 28.9), CW +0.47 pp (z 1.2), value NLL +0.001 (z 0.2).

What this shows, and what it does not:

- **VA25's raw net does not carry K15's signature.** K15's value went pessimistic (−0.299 on ≥ 23 pieces) and its
  confident-wrong share on ≥ 23 pieces rose to 7.86 % (+7.4 pp, z 6.3). VA25's raw value went **optimistic**
  (+0.135, a +0.140 step, z 22.1). Its confident-wrong share did not rise by a resolved amount (2.37 %, +0.44 pp,
  z 1.0), and its value NLL did not change.
- **It carries the raw-net Q oscillation already seen in this lineage**, of the same size as VA17's +0.116 and VA19's
  +0.134 (parent record). It is smaller than K's 0.22–0.42 moves and reverted in the next generation (−0.109).
- **The swing built across the phase, not in a late step.** The update-125 snapshot already read +0.074; the final
  moved a further +0.061 (z 11.5).
- **The average did not follow.** VA25's average sits at +0.033, with no resolved move from VA24's (+0.004, z 1.6).
  Every average 21–26 reads +0.021 to +0.034 on ≥ 23 pieces, near the outcome mean.
- So the weak raw net of generation 25 **coincides with** an optimistic Q bias that the average does not have. That is
  one generation. It is not shown to be the cause of the +124 / +107 Elo gap: VA21's raw net was as far off in the
  other direction (−0.120) and its average − raw read +140 at 100 sims but +4.3 at 256.
- **Not run:** the arm-K instrument for a within-phase collapse is a match of the final raw net against its own
  update-125 snapshot (about 3 min of GPU at 100 sims). The GPU belongs to arm D; this is a follow-up, not a reading.

### Mechanism: VA21 against VA26, and raw against average (reported only)

Bank `analysis_vaext_mech/` (new; `SHA256SUMS` sha256 `4b69f05c…`). The method is the same as `analysis_va_mech/`:
a CPU-only forward pass of each banked net on banked rows, then game-clustered means and paired contrasts
(`mech_vaext.py`, `contrast_vaext.py`). Every arm-VA number that a train manifest also reports matches it: VA26
raw and average on the generation-26 held-out rows, and VA25 as that generation's "before" net. Three row sets, never
mixed:

- **gen-26 held-out**: VA's generation-26 collect, the held-out game split, 3,793 rows from 181 games. No net
  here trained on them.
- **fixed (older)**: arm K's generation-15 held-out rows above, 4,309 rows from 193 games.
- **gen-26 train**: 4,008 rows from 180 whole games of the same collect that generation 26 **did** train on
  (drawn in a seeded game order, `default_rng(2026120801)`).

Paired contrasts, mean (z):

| contrast | rows | value NLL | policy CE | Q, all | CW, all |
|---|---|---|---|---|---|
| VA26 average − VA21 average | gen-26 held-out | −0.002 (−0.3) | **−0.109 (−11.9)** | −0.006 (−2.0) | −0.50 pp (−1.6) |
| | fixed | +0.002 (+0.2) | +0.025 (+2.3) | +0.001 (+0.2) | +0.26 pp (+0.8) |
| VA26 raw − VA21 raw | gen-26 held-out | −0.020 (−2.2) | −0.123 (−10.5) | +0.085 (+15.8) | −1.50 pp (−4.2) |
| | fixed | −0.012 (−1.4) | −0.047 (−3.7) | +0.092 (+21.4) | −0.93 pp (−2.5) |
| VA26 average − VA26 raw | gen-26 held-out | −0.003 (−1.1) | −0.049 (−6.5) | +0.030 (+10.2) | −0.66 pp (−2.2) |
| | fixed | −0.004 (−1.0) | −0.006 (−0.7) | +0.020 (+8.4) | +0.05 pp (+0.2) |
| VA21 average − VA21 raw | gen-26 held-out | −0.022 (−3.8) | −0.063 (−8.8) | +0.120 (+29.6) | −1.66 pp (−5.2) |
| | fixed | −0.018 (−3.7) | −0.077 (−10.4) | +0.112 (+29.2) | −1.14 pp (−4.0) |

Q bias (mean Q − outcome) on the gen-26 held-out rows: VA21 raw −0.137, VA24 raw −0.067, VA25 raw +0.049, VA26 raw
−0.052; every average −0.017 to −0.025.

- **The averaged nets' gain is not in the value head on either set.** VA26 average − VA21 average leaves value NLL
  unchanged on both sets (z 0.2, −0.3) and moves Q by ≤ 0.006. Its policy fits generation-26 games much better
  (−0.109 nats) and the older fixed set slightly worse (+0.025, z 2.3). These are fit statistics on banked rows, not
  strength. They locate the change that came with +92 / +78 Elo in the policy on the loop's current games.
- **Raw nets: the main change is the Q level.** VA21's raw net sat at −0.137 bias; VA26's at −0.052. Raw fit improved
  on both sets.
- **What separates raw from average at generation 26**: the average's Q is closer to the outcome (+0.020 to +0.030
  higher). Its policy CE is better on generation-26 games (−0.049) but not on the fixed set (−0.006, z −0.7). Value
  NLL is not resolved (z −1.1, −1.0), and the confident-wrong share is lower only on the generation-26 rows
  (−0.66 pp, z −2.2).
- **Every one of these differences was larger at generation 21**, on both sets: Q +0.11 to +0.12, value NLL −0.018 to
  −0.022 (z −3.7, −3.8), policy CE −0.063 to −0.077. That ordering matches average − raw at 100 sims (+140.0 at 21,
  +56.1 at 26). It is the reverse of the 256-sim cells (+4.3 at 21, +16.5 at 26). **No statistic here tracks the
  256-sim average − raw gap.**
- **Memorisation check (generation 26).** For each net: loss on the training rows minus loss on the held-out rows,
  each taken against VA25 (which trained on neither set) on the same rows. Sets are unpaired, so the SEs add.

  | net | value NLL: train − held-out, against VA25 | policy CE: same |
  |---|---|---|
  | VA26 raw | −0.037 (SE 0.012) | −0.267 (SE 0.017) |
  | VA26 average (against VA25 average) | −0.019 (SE 0.005) | −0.200 (SE 0.010) |

  The value head fits its own training rows 0.02–0.04 nats better than unseen rows of the same collect: resolved and
  small. In absolute terms VA26 reads 0.618 on train rows and 0.627 on held-out. **Arms P/M's value memorisation**
  (train 0.17 against held-out 0.7–1.6) **is absent.**

  The policy head fits its training rows' targets 0.20–0.27 nats better after its one use of each row. It still
  improves on held-out rows every generation: average 26 − average 25 is −0.025 on generation-26 held-out policy CE
  (z −5.0). These numbers do not show whether the train/held-out policy gap costs strength.

### Strength trajectory, generations 17 → 26 (direct matches only; no reading is added through a different opponent)

Arm VA, each net its playing weights (average) unless marked raw:

| generation | step at 100 sims (vs previous playing net) | anchored reading |
|---|---|---|
| 17 | +137.0 [+104.8, +171.5] (vs V16 raw) | |
| 18 | +8.7 [−23.4, +41.0] | |
| 19 | +5.2 [−26.4, +36.9] | |
| 20 | +53.4 [+20.7, +87.1] | |
| 21 | +5.2 [−26.0, +36.5] | VA21 − V16 at 256: +177.2 [+142.1, +216.0] (one block); VA21 − V21 pooled: +109.5 at 100, +112.8 at 256 |
| 22 | +13.9 [−18.8, +46.9] | |
| 23 | −6.1 [−39.8, +27.5] | |
| 24 | +10.4 [−19.9, +40.9] | |
| 25 | +12.2 [−19.2, +43.7] | |
| 26 | +31.4 [−2.3, +65.6] | **VA26 − VA21 pooled: +92.0 at 100, +78.2 at 256** |

**Direct matches against arm K's nets that exist in the bank** (one block each unless pooled). They are listed, not
summed: a chain through different opponents is not a measurement.

| match | 100 sims | 256 sims |
|---|---|---|
| K16 − K11 | — | +46.3 [+11.8, +81.8] |
| V14 − K14 | +68.6 [+34.7, +103.9] | — |
| V16 − K16 | +50.7 [+17.4, +85.0] | +227.6 [+191.4, +268.6] |
| V16 − K11 | — | +278.6 [+235.0, +330.9] |
| V21 − K14 | — | +120.1 [+86.7, +155.7] |
| K19 − K14 | — | −53.4 [−86.5, −21.2] |

No match between a VA net past 21 and any K net exists. Over the fifteen generations since V forked from K11 (ten
since VA forked from V16), every five-generation direct reading on this lineage is positive at 256 sims:

- V16 − K11 +278.6 [+235.0, +330.9];
- VA21 − V16 +177.2 [+142.1, +216.0];
- VA26 − VA21 +78.2 [+55.6, +101.4] (pooled; the only one with an 800-game sample).

At 100 sims only the last of the three has a direct match (+92.0 pooled).

Arm K's own lineage, by contrast, read K19 − K14 −53.4. These are separate pairs and separate opening samples. They
show the lineage gained at each stage, not a cumulative number.

### GPU time (actual)

The driver ran 10:49:53 → 13:20:47, **2.52 h** (registered estimate ≈ 2.4 h):

| part | wall time |
|---|---|
| loop, generations 22–26 (collect + train + the loop's matches, including block 1 at 256 inside generation 26's `vs_back5_s256`, 6.6 min, and VA26 vs generation 1) | 88.5 min |
| the three remaining deciding blocks (xmatch) | 15.1 min |
| reported-only matches (five average − raw at 256, two raw − raw) | 47.3 min |

Collect + train took 7.8–8.0 min per generation (collect walls 353–370 s for 22–26).

### What this means for the registered next steps

- **Arm D's control is exactly these generations**, VA22–VA26, sealed and unchanged now. Arm D was launched at
  13:21:23, after this driver finished. Its deciding reading is D26 − VA26.
- On VA's recipe the loop has now gained at both depths over five generations past VA21, on one seed. The
  five-generation direct reading is the only evidence of that; the steps alone are flat within error.
- The raw net trained on the average's games carries the 100-heavy depth pattern again (+147 / +37). That is the
  pattern arm D was registered to address, so D26 − VA26 is informative on top of this result.
- **Not shown here**: strength against an outside reference (the ladder has not played VA26); whether the gain
  continues; whether the 256-sim average − raw gap is a trend.
- **Open follow-ups (unregistered, on banked nets, GPU after arm D):** VA25 raw against its update-125 snapshot (the
  arm-K collapse instrument, about 3 min at 100 sims); a second 400-game block of average − raw at 256 for generations
  21 and 26 (about 14 min each).

### Limits

- One loop seed; a within-arm reference (no parallel control for VA22–26).
- All matches are self-play family (same search, same openings policy, the loop's EVAL book).
- Reported-only cells are single 400-game blocks (95 % half-width about ±33). The deciding reading is the only
  800-game sample per depth.
- The mechanism readings are fits on banked rows. They locate differences between nets; they do not measure strength.
