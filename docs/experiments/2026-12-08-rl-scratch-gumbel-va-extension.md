# 2026-12-08: RL — the VA extension: arm VA continued unchanged from generation 21 to 26, plus a reported-only training-window screen (registered; not launched)

Arm VA (V's value settings plus the weight average playing) read SUCCESS against the V extension at both depths. This
record asks whether VA **keeps** gaining over five more generations, with nothing changed. After its deciding matches,
a reported-only screen re-trains generation 26's phase on wider row pools: the first look at row selection.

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
  selection. That is the window screen below.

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
- **PLATEAU**: whatever VA gained in 22–26 is below about +8 per generation at both depths (+40 over five), with the
  point estimate near zero. The next lever is not "more of the same generations".
- **NOT RESOLVED**: the match could not tell. A gain smaller than the match resolves, no effect, and a small loss all
  remain possible.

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

## Part 2 — the window screen (reported only, after the deciding matches)

### What it asks

Does training generation 26's phase on a **wider row pool** (more past generations, the same number of updates)
change the phase's average, in play and in held-out loss? The owner's direction: start optimising row selection; the
value data is the suspected limit.

### The trainer's window setting, and what changes with it

The trainer has a window setting, but only on its non-default sampler (`chess_anti_engine/simple_rl/learn.py` at
the pin, `TrainSettings`; `scripts/simple_rl_loop.py` train flags):

- `--window K` is accepted **only with `--sample-with-replacement`**. Without it, `TrainSettings.validate` refuses:
  "window / updates / passes apply only with sample_with_replacement" (checked on CPU, below).
- With `--sample-with-replacement --window K`, the phase draws uniformly **with replacement** from the train rows of
  generations `g−K+1 … g` (`phase_generations`). The newest generation's 5 % hold-out stays out of the pool and is
  the phase's held-out set, as now; older generations' held-out rows stay out too.

What else changes with the flag pair:
1. **The sampler.** VA's registered schedule is exact-once: each trainable row is presented exactly twice in its
   life (`presentations` 2: once in its own generation's phase, once in the next), in shuffled passes without
   replacement, enforced by the presentation ledger. With replacement, the ledger's guarantees are off and rows are
   not tracked per presentation (`presented.npz` is empty). Per row, the count of draws is random (about Poisson).
2. **The update count.** Without `--updates`, the phase runs `passes` (default 1.0) × pool rows / batch updates, so
   window 4 would double the updates and window 8 quadruple them. The screen fixes `--updates` to VA26's realised
   update count (read from VA26's manifest; 315 at generation 21), so the rows drawn per phase are the same in every
   cell and only the pool changes.
3. **`--snapshot-updates 125` is refused with replacement.** It is dropped in the window cells. It is a weights-only
   mid-phase diagnostic; nothing trains from it.
4. **The random stream.** A different sampler draws different batches and mirror coins, so part of any cell's
   difference from VA26 is a different training draw of the same phase. That is why a window-2 cell with replacement is
   added (deviation, below).
5. Unchanged: optimizer, rate, value-head scaling, `w_wdl`, mirror rule, batch 512, the tail average over every update
   (its point count = the fixed update count), the start state (VA25's raw net and optimizer state).

### Cells

Each cell re-trains generation 26's phase in its own shadow copy of `run_VA/loop` (generations 0–25, generation 26's
sealed collect, `probe.npz`, `run_config.json`), at VA's pin, with the launcher's own flags. `run_VA` is only read.

| Cell | Train flags beyond VA's | Pool (generations) | Purpose |
|---|---|---|---|
| `ctl` | none (the registered exact-once schedule) | 25–26 | validity: must reproduce VA26's raw `model.pt` **and** `model_avg.pt` tensor for tensor |
| `w2r` | `--sample-with-replacement --window 2 --updates U`, no `--snapshot-updates` | 25–26 | the sampler change alone (and a second training draw) |
| `w4r` | same, `--window 4` | 23–26 | wider pool |
| `w8r` | same, `--window 8` | 19–26 | widest pool |

U = VA26's update count. The window cells adopt their settings into the shadow's `run_config.json` with
`--allow-config-change` (recorded there as `sample_with_replacement`, `snapshot_updates`, `updates`, `window`); the
control changes nothing.

**Readings, all reported only**:
- each w-cell's average against VA26's average, 400 games at 100 sims and 400 at 256 sims (the loop's arena, seed
  2026120602, sha-checked against the cell's and VA26's sealed `model_avg`);
- held-out value NLL and policy CE of the cell's raw net and its average on generation 26's held-out rows (the
  trainer's own `heldout_after` / `weight_average.heldout_average`; the same rows in every cell, since the hold-out is
  the newest generation's);
- the realised rows drawn and pool rows per cell (the driver logs updates × batch / `window_rows`);
- afterwards on CPU, game-clustered paired contrasts of each cell's average against VA26's average on those rows.

**Validity.** If `ctl` does not reproduce VA26 tensor for tensor (raw and average), the screen is invalid (exit 13) and
no cell is matched. Arm VA's generation 17 already reproduced V17's raw net bit for bit across two pins (278 tensors),
so reproduction is expected. Each cell must also show its registered settings in its manifest: start from VA25's raw
sha, value-head ratio 0.25 on every update, the tail average over every update, the pin clean, updates = U, and the
window generations `27−K … 26` (the control: VA26's own).

### Views per stored row (the owner's cap: at most 2 per row in its lifetime, mirrors included)

A mirror is not an extra view here: each presentation of a row is either mirrored or not (the mirror rule's coin). So
views = presentations. Rows per generation ≈ 80,000 (VA21's phase: 160,841 rows over generations 20–21), and U × 512
≈ 161,000 rows drawn per phase.

| Cell | Views per pool row in this phase | Generation 26 rows | Generation 25 rows | Older rows in the pool (lifetime) | If a whole arm ran this way |
|---|---|---|---|---|---|
| `ctl` | exactly 1 | 1 | 2 (exactly) | — | exactly 2 |
| `w2r` | ≈ 1.0 (random per row) | ≈ 1.0 | ≈ 2.0 | — | ≈ 2.0 on average |
| `w4r` | ≈ 0.5 | ≈ 0.5 | ≈ 1.5 | generations 23–24: ≈ 2.5 | ≈ 2.0 on average |
| `w8r` | ≈ 0.25 | ≈ 0.25 | ≈ 1.25 | generations 19–24: ≈ 2.25 | ≈ 2.0 on average |

The driver logs the realised mean per cell. **The cap holds per row only in the control.**
- With replacement, the draws per row are random. Even in a steady state with a mean of 2, about 32 % of rows would
  be drawn 3 or more times and about 14 % never.
- In this one-phase shadow, older rows already had their 2 presentations in VA's real phases, so w4r and w8r add
  views beyond the cap on average (2.5 and 2.25).
- The shadow nets never play a game or generate data. The extra views are still a confound: w4r and w8r differ from
  the control both by a wider pool and by more views of old rows.
- **A window that honours the cap per row needs code the trainer does not have**: an exact-once schedule spread over
  K generations (each row presented at most twice in its K-generation life, a fixed share of each generation's rows
  per phase, without replacement). That is for a separate code commission. The screen can be skipped by starting the
  driver with `WINDOW_SCREEN=0`.

### What the screen can and cannot say

- 400 games resolve about ±33 per depth. One training draw per cell, and w2r alone shows how far a second draw of
  the same phase moves the average.
- A w4r or w8r average that beats VA26's average and w2r's at both depths, with lower held-out value NLL, is a lead
  for a row-selection arm. It is not a verdict: one phase, one generation, the confound above.
- Nothing here changes VA's games or any rule.

## Readiness and launch

`check_VAext_ready.sh` runs before every stage (each generation, each block match, each window cell) and exits 0 only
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
| Window screen | 4 one-phase retrains ≈ 1.5–3 min each (the window-8 load is about 4× VA26's rows); 3 cells × (100-sim + 256-sim match) ≈ 3 × 9.7 min | **≈ 0.6 h** |

The shadows also cost CPU time and disk before each retrain: a copy of `run_VA/loop` (≈ 11 GB at generation 26) per
cell, ≈ 45 GB in all (the bank's disk had 295 GB free when this was written), and the loop's lineage re-hash of each
copy. Host memory grows with the window: window 8 loads about 640,000 train rows.

## Recovery

- The extension writes only `run_VA/` stages from generation 22 on, `run_x_VA_VA/` (new), and bank-level logs
  (`arms.log` lines, `launch_VAext.out`, `launch_xVAext.out`, `arms_VAext.pid`). Arm VA's generations 0–21 and its
  verdict files do not change. Rollback = delete `run_VA/loop/gen_0022` … `gen_0026`, `run_VA/arenas/g0022*` …
  `g0026*` and `run_x_VA_VA/` (owner).
- The reported-only matches write only `run_VAext_reported/` (new).
- The window screen writes only `run_VAext_window/` (new). It can be deleted whole after the readout (owner); a
  partial shadow is moved aside, never deleted, by the driver.
- `run_VA/loop/STOP` drains a running collect. `STOP_ALL` in the bank stops the driver between stages. Resume = rerun
  the driver: sealed stages, finished matches and finished window cells are skipped.
- Exit codes: 0 done or `STOP_ALL`; 1 a stage failed; 3 not ready; 8 the GPU gate stayed busy (window screen); 12
  INVALID (extension); 13 window screen invalid (the extension's verdict stands).

## Confounds

- **One seed of the loop**; within-arm reference (no parallel control). The two match seeds share VA26 and VA21: they
  resample openings, not training.
- **VA's steps are mostly flat after generation 17**, so a resolved gain over five generations may need a pace the
  extension has not shown yet.
- **The window cells change the sampler as well as the pool**, and add views to old rows (above).
- **The window screen runs after the extension on the same GPU**; it uses the extension's VA26 and VA25 files, so it
  cannot start before them.

## Launch note

Not launched. CPU dry runs, before the PR (scratch, not banked):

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
- **Window flags** at VA's pin (`TrainSettings` and the run-config check, on a scratch copy of `run_VA`'s
  `run_config.json`): `ctl` is no settings change; w2r / w4r / w8r reach `TrainSettings` as
  `sample_with_replacement=True`, `window` 2 / 4 / 8, `updates` 315, `snapshot_updates` (), `weight_average` tail,
  `value_head_lr_mult` 0.25, `w_wdl` 0.25, and are recorded as exactly the four keys above. Refused, as expected:
  `--snapshot-updates` with replacement; `--window` without replacement; the window flags without
  `--allow-config-change`.
- **Reported-only matches** on the same stub bank: seven matches (average − raw at 256 for generations 22–26, VA26 raw
  − VA21 raw at 100 and 256) with the named nets and sims, each logged as a checked reading; with every match realised
  at 100 sims (mutant, the failure the coordinator's own raw-vs-raw script had on its first 256-sim run), the six
  256-sim records are logged as refused. With `WINDOW_SCREEN=0` the driver logs
  the skip after those matches and prepares no shadow.
- **Window section** on a stub bank (stub loop writing each cell's record from its flags, tiny torch checkpoints, the
  driver's own text): cells in order, control without config change and with snapshots, window cells with the four
  flags and `--allow-config-change`, two matches per window cell; logged views per pool row 1.008 / 1.008 / 0.504 /
  0.252 for the stub's pools. A control whose tensors differ stops the screen (exit 13) before any match. A rerun
  skips the finished retrains.
- **Cell validity check** (the driver's code) on VA21's real record read as its own control: ok; read as a w2r cell,
  or with a wrong update count or start sha: INVALID. **Control tensor check** (CPU torch): VA21 against itself, 278
  tensors equal for both files; VA21 against VA20 (mutant), 237 of 278 differ, refused.

Bank files (new; written as new files, nothing existing edited): `run_VAext.sh` (sha256 `6b0be605…`) and
`check_VAext_ready.sh` (sha256 `5a1a64bf…`, `REC_PR=1868`). Installed in the bank, the check refused on "PR 1868 not
merged" and on a running bank script (another agent's `xraw_match.sh` matches), as it should.
