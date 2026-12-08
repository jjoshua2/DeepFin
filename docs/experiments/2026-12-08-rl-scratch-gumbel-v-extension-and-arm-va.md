# 2026-12-08: RL — arm V continued to generation 21 (the V extension), and arm VA: arm V forked at generation 16 with the weight average playing (registered; V extension launched 2026-12-08 04:47, **READ: STILL IMPROVING** — +157.7 at 100 sims but only +29.2 at 256; arm VA launched 2026-12-08 06:18, **READ: SUCCESS** — VA21 − V21 +109.5 at 100 sims and +112.8 at 256, no depth gap in the registered pair)

Two runs registered in one record because the first is the second's control:

1. **The V extension**: arm V unchanged, generations 17–21. Does V's recipe keep gaining?
2. **Arm VA**: the V extension forked at generation 16, with **one** change, `--weight-average tail` (arm S's averaging:
   each phase's uniform weight average plays the next games and every match, and the raw weights train on). Does
   averaging add to V's recipe?

Parents: [arm V](2026-12-07-rl-scratch-gumbel-value-head-arm-v.md) (verdict SUCCESS), [arm S](2026-12-07-rl-scratch-gumbel-average-plays-arm-s.md)
(registered, not launched), [the K extension](2026-12-07-rl-scratch-gumbel-k-extension.md) (rule form reused here).

## What is known when this is written

Read from the bank `rl-scratch-gumbel-20261206` (`arms.log`, `run_V/`, `run_x_V_K/`, `S_gate/`, `run_K_stab*.log`).

- **Arm V, verdict SUCCESS** (its record): V16 − K16 +50.7 [+17.4, +85.0] at 100 sims and +227.6 [+191.4, +268.6] at
  256 sims; V14 − K14 +68.6 [+34.7, +103.9] at 100 sims. V's steps 12–16 at 100 sims: +106.6, +42.8, −51.6, +57.9,
  −21.7. One step had UB95 < 0 (step 14), and step 16 is −21.7 [−54.8, +10.9]. V16 − K11 at 256 sims (the loop's
  `vs_back5_s256`, five generations) is **+278.6 [+235.0, +330.9]**. K16 − K11 is +46.3 [+11.8, +81.8].
- **V's last step is not resolved upward.** Steps 14 and 16 are negative point estimates, so the next five generations
  could gain, plateau or slip. A gain at 256 sims over five generations is what the extension asks about.
- **Weight averaging has only been measured on arm K's unstable trajectory.** Generation-15 shadows: a whole-phase
  average beat the raw mid-phase snapshot that was K's strongest point (+78.6 screened; +83.2 [+48.9, +119.2] by the
  launch-gate cell at arm S's merged pin). The generation-15 average beat K16's raw final by +213.6 [+177.1, +254.9].
  Both comparisons are against nets damaged by K's within-phase collapse. On a trajectory without a collapse (V's),
  nothing has measured what averaging adds.
- **Arm S's launch gate has passed at the merged pin.** The cell `run_K_stab/wavg_tail2` ran at
  `5bc99931fbc702118717370b4ff37294cd7db05e` (`S_gate/tail.json`, written 02:06). It read PASS, +83.2 [+48.88, +119.2]
  against K15's update-125 snapshot, with the raw `model.pt` tensor-equal to K15's final (278 tensors). Its `model_avg`
  sha256 (`0222c485…`) and pentanomial (71 / 17 / 74 / 11 / 27) are identical to the pre-merge pin's cell. So tail's
  output did not change in #1849's review round, as its reviewer showed by content.

## Part 1 — the V extension

### Question, hypothesis and control

- **Question**: does V's recipe still gain over the next five generations, at 100 and at 256 sims?
- **Hypothesis**: V21 beats V16 at both sim counts.
- **Control**: none is run. The block is V21 against its own ancestor V16 (within the arm, as in the K extension).
  V16 − K11 at 256 sims (+278.6, above) is the previous block's reference.

### Design

- **Arm V unchanged.** Same run directory `run_V/`, launcher `launch_scratch_V.sh` (sha256 `ade91a3f…`, the file
  generations 12–16 ran with; the readiness check refuses any other), pin `c39ae7857`, seed chain, settings
  (`--value-head-lr-mult 0.25 --w-wdl 0.25` on arm K's recipe), 3,840 games per generation, each row presented twice,
  snapshot at update 125. It continues from generation 16's final weights and optimizer state. Only `MAX_GEN` rises,
  and it is not pinned.
- **Driver** `run_Vext.sh` (bank): `ARM=V MAX_GEN=G launch_scratch_V.sh loop` for G = 17 … 21, one generation per
  call, with the validity check below after each. Then the block matches.
- **Generation 21** gets the loop's anchored matches: `vs_back5_s256` (V21 vs V16, 256 sims) and `vs_g0001_s100`
  (saturated, reported only).

### Deciding yardstick (V21 − V16 at 100 and 256 sims): one fixed sample of 800 games per depth

**The deciding sample is fixed at 800 games per depth**: two 400-game blocks per depth, **always both played**, read
**once** as one pooled sample. Each block has 200 EVAL openings, both colours, pair = unit. The blocks use the loop's
openings book and plies, search and c_scale 1.0 on both seats, with seed `2026120602` (block 1) and `2026120603`
(block 2). Each seed draws its own seeded opening sample from the EVAL book. Bank directory as working directory:

```bash
# block 1
env -u ARM XA=V XB=V XGEN=21 XGEN_B=16 XCS=1.0 ./launch_scratch_V.sh xmatch            # 100 sims -> run_x_V_V/arenas/g0021_V_vs_Vg16_cs1.0/
#   256 sims: the loop's own match at generation 21 -> run_V/arenas/g0021_vs_back5_s256/
# block 2 (seed 2026120603)
env -u ARM XA=V XB=V XGEN=21 XGEN_B=16 XCS=1.0 XSEED=2026120603 ./launch_scratch_VA.sh xmatch            # 100 sims
env -u ARM XA=V XB=V XGEN=21 XGEN_B=16 XCS=1.0 XSIMS=256 XSEED=2026120603 ./launch_scratch_VA.sh xmatch  # 256 sims
```

All run `scripts/arena_standard.py --mode matched_sims --search-shape training --games 400` with
`--draw-rule threefold --temperature 0.1`,
`c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold` on both seats,
`--no-gumbel-noise --compile off` and the production Syzygy pair.
- **Pins**: the xmatches run at arm K's pin and the loop's match at arm V's pin. Their arena code is byte-identical
  (arm V's record, Code). Block 2 goes through `launch_scratch_VA.sh` only because its xmatch takes `XSEED`. With ARM
  unset it plays V's raw nets.
- **Pooling**: the two banked records' pentanomial pair counts are summed. The Elo and interval are computed from the
  summed counts with the arena's own arithmetic, never by averaging two Elo numbers.
- **Mechanics**: `blocks_rule.py` (bank, standard library only) holds both rules and the pooling. It refuses to read
  anything but a pooled 800-game line, so a single block cannot decide. It re-derives each block's Elo from its
  pentanomial and refuses a record whose own numbers disagree. All 71 finished match records in the bank's `run_V`,
  `run_x_V_K`, `run_S` and `run_K` reproduce. Each block must be one complete record with V21's sealed sha as
  candidate, V16's as reference, the stated sims and seed.
- **Block 1's reading is reported beside the pooled one as descriptive and decides nothing.** There is no conditional
  look and no third block. The generation-by-generation steps stay 400-game descriptive readings.

**Why one fixed sample.** An earlier draft played block 2 only when block 1 was NOT RESOLVED. A conditional second
look read with ordinary fixed-sample 95 % intervals does not keep their nominal coverage (`docs/eval_protocol.md`
distinguishes fixed-N intervals from sequentially valid bounds), and pre-registering the trigger does not fix that.
With one fixed final sample, the fixed-N interval is the right one.

### Pre-committed rule (on the pooled 800 games per depth)

One word, in this order of precedence:

1. **REGRESSED**: UB95 < 0 at **either** sim count.
2. **STILL IMPROVING**: LB95 > 0 at **both** sim counts.
3. **PLATEAU**: UB95 < +40 at **both** sim counts (the block supports under 8 Elo per generation at both depths).
4. **NOT RESOLVED**: anything else.

A `null` (saturated) bound reads as ±∞.

| V21 − V16 at 100 sims (pooled) | V21 − V16 at 256 sims (pooled) | Verdict |
|---|---|---|
| LB95 > 0 | LB95 > 0 | STILL IMPROVING |
| UB95 < +40 (and ≥ 0) | UB95 < +40 (and ≥ 0) | PLATEAU |
| UB95 < 0 | any | REGRESSED |
| any | UB95 < 0 | REGRESSED |
| any other pair (for example improving at one depth only) | | NOT RESOLVED; both readings are reported as they stand |

**Why +40.** At 800 games a match near zero resolves about ±24 Elo (400 games: about ±34;
±34/√2 ≈ ±24). So STILL IMPROVING needs both estimates above about +24.
- Keeping the K extension's +50 at ±24 would make PLATEAU fire on estimates up to about +26. That is above the +24
  that STILL IMPROVING needs, so a block that most likely improved could read PLATEAU.
- +30 would need estimates below about +6.
- **+40 keeps the K extension's point-estimate cut-off.** There, +50 at ±34 meant estimates below about +16. Here,
  +40 at ±24 means estimates below about +16 too, so the two extension words still mean the same thing about the
  estimate.
- The NOT RESOLVED band between the clauses is then estimates of about +16 to +24, or a split between the depths.
- The two clauses cannot both hold: that would need an interval narrower than 40, and it is about 48.
- The sample cannot resolve a real gain under about 5 Elo per generation (under about 24 over the block).

**Stopping**: none. The extension runs to generation 21 unless a stage fails or a validity check fails.

**INVALID** (no verdict): any phase 17–21 whose train manifest does not show arm V's registered conditions:

- `value_head_lr.applied` true, `mult` 0.25, `realised_step_ratio` within 1e-4 of 0.25, and `steps_scaled` equal to
  `updates`;
- `realised_w_wdl` 0.25;
- no `model_avg` output and `weight_average` absent or off;
- train and collect `git` = arm V's pin, clean;
- `run_config.json` → `changes` still exactly K's one change and V's one change.

### Reported with the verdict (none enters the rule)

- Block 1's reading at each depth (400 games, descriptive), beside the deciding pooled reading.
- Every step 17–21 at 100 sims (`vs_prev_s100`), and the count with UB95 < 0 (V had one in 12–16).
- **V21 − K14 at 256 sims**:
  `env -u ARM XA=V XB=K XGEN=21 XGEN_B=14 XCS=1.0 XSIMS=256 ./launch_scratch_V.sh xmatch`. K14 is K's best measured net
  before its collapse, so this is the 256-sim comparison with a healthy K net that arm V's verdict could not make.
- **The collapse-diagnosis alarm statistic per generation** (arm V's verdict, Mechanism (ii)): mean side-to-move
  Q = P(W) − P(L) on all rows and on rows with ≥ 23 pieces, and the confident-wrong share. They are computed on the
  fixed board set `analysis_collapse_g15/held_g15.npz` (K's 4,309 generation-15 held-out rows) for V17–V21, by
  `analysis_arm_v_mech/mech_alarm.py V17 … V21` (bank, CPU only). The script reproduces K15's −0.159 / −0.299 / 7.10 %
  and the verdict's V16 row exactly (`mech_alarm_selftest_K15_V16.json`). V12–V16 and the K12–K16 series are in arm V's record.
- Held-out value NLL / policy CE per phase, the training-value-loss gap, and the probe's mean |ΔQ| per phase.
- GPU hours, from `run_V/timeline.txt`.

## Part 2 — arm VA (the V extension forked at generation 16, the average plays)

### Hypothesis, question and control

- **Hypothesis**: playing each phase's weight average adds strength to V's recipe within five generations.
- **Question**: does VA21 (its average) beat V21 (raw) head to head, at 100 and 256 sims?
- **Control**: the V extension above. VA and V share generations 0–16 and generation 17's games, and their seeds and
  openings per generation. VA21 − V21 therefore measures five phases of the one change.

### Design (arm VA) — the V extension, forked at generation 16, except

- **The only difference: `--weight-average tail --weight-average-tail-start 0`**, from generation 17's training phase
  on. That is arm S's decided averaging mode. Each phase keeps the uniform mean of the weights after every optimizer
  update 1 … last (final included), resets it each phase, and seals it as `train/model_avg.pt`. The average plays:
  it generates the next generation's games and plays every match (`weight_average.playing_output`, resolved from the
  sealed train manifest). The raw `model.pt` and its optimizer state train on. Everything else is the V extension's,
  including `--value-head-lr-mult 0.25 --w-wdl 0.25`.
- **Fork.** `prepare_run_VA.sh` (bank) builds `run_VA` from `run_V`. It copies generations 0–16 whole (generations
  0–11 and generation 12's collect are arm K's, which run_V copied; 12's train to 16 are V's), V's generation-17
  **collect**, the probe set, `run_config.json`, and the 22 finished matches of generations 1–16. Generation 17's
  games were played by V16 (no average exists in generations ≤ 16), at V's pin, with the seed and openings VA would
  use. They are the games VA would play, so VA's first stage is generation 17's **training** with averaging. From
  generation 18 on, VA's average plays VA's games. The copied state that has moved past generation 17 is not copied,
  as for arm S: the duplicate-row sketch and openings set (diagnostics; rebuilt from the sealed collects 1–17), the
  presentation ledger, and the sha cache. The script re-hashes every copied stage output against its sealed sha256.
  It checks that generation 17's collect was played by V16's sealed model, that V's trains 12–16 and collects 13–17
  ran at V's pin with a clean tree, and that `run_config.json` lists exactly K's one change and V's one change, with
  `w_wdl` 0.25, `value_head_lr_mult` 0.25 and no `weight_average`. It refuses otherwise. A dry run of those checks,
  read-only against `run_V` with the fork moved to 15 (generation 17 is not collected yet), passed: 101 sealed
  outputs of 32 stages and 21 matches. With arm V's pin replaced by arm K's in the check, it refused, listing the 8
  stages that ran at V's pin.
- **Settings change record.** VA's first launch adopts `weight_average` off → tail into its copy of V's
  `run_config.json` (`--allow-config-change`). `changes` then lists K's change, V's change, and that one.
- **Launcher** `launch_scratch_VA.sh` (bank): a copy of `launch_scratch_S.sh` plus arm V's two settings variables and
  `ARM=VA`. The expanded settings strings were compared:
  - for arms K, P, M and S it is byte-identical to `launch_scratch_S.sh`;
  - for arm K it is byte-identical to `launch_scratch_V.sh`;
  - `ARM=VA` differs from `launch_scratch_V.sh`'s `ARM=V` only by `--weight-average tail --weight-average-tail-start 0`
    in the train flags, the pin and worktree, and the run directory (the collect flags are identical).

  It refuses an arm VA loop in a `run_VA` the preparation step did not build, and refuses one without V's value
  settings and the averaging flags.

### Code — two pins, differing only by the averaging files

- **The control runs at arm V's pin `c39ae7857`** (arm K's `7617972af` plus #1842's code), as V's generations 12–16
  did.
- **Arm VA runs at arm S's pin `5bc99931fbc702118717370b4ff37294cd7db05e`.** That is `c39ae7857` plus #1849's code as
  merged (main `70ae7bc29`). `git diff --numstat c39ae7857 5bc99931f` lists only `chess_anti_engine/simple_rl/learn.py`
  (+158 / −14), `chess_anti_engine/simple_rl/lineage.py` (+48 / −0), `chess_anti_engine/simple_rl/weight_average.py`
  (new, +406) and `scripts/simple_rl_loop.py` (+55 / −11). Collection, search, trainer and arena code are byte-identical.
  `check_VA_ready.sh` re-checks before every stage that the four files are byte-identical to main `70ae7bc29`.
- **Off-path identity with V's settings** (CPU smoke, torch never imported, run_V's files read only; run at both
  pins):
  - V's exact generation-16 argv against a copy of V's `run_config.json` is not a settings change at either pin. At
    `5bc99931f` the new flags parse as `off` / 0.0 / 0.99.
  - `snapshot_resume_key` for V's phase-16 settings and inputs is identical at `c39ae7857` and `5bc99931f`
    (`d5be4a0f…`). An explicit `--weight-average off` gives the same key.
  - `playing_output(run_V, 16)` is V16's `model.pt`.
  - VA's flags are refused without `--allow-config-change`. With it they are recorded as exactly `weight_average`
    off → tail, and reach `TrainSettings` as tail / 0.0 / 0.99 together with `value_head_lr_mult` 0.25 and `w_wdl` 0.25.
    A decay with tail is refused.

  So with averaging off, the merged pin computes the same phase as V's pin. Arm VA is V's run plus averaging.
- **The pin predates #1855** (merged after it was built). #1855 changes five lines on an `ema`-only branch of
  `WeightAverage.restore`, which refuses a pre-correction ema snapshot, plus tests and docs. `tail` never reaches that
  branch, so the pin is not rebuilt.

### Launch gate

- **Arm S's gate, reused.** Arm VA runs arm S's averaging mode at arm S's pin, so arm S's launch gate is VA's:
  `S_gate/tail.json` must say PASS, come from a cell at `5bc99931f`, and describe files unchanged since it was
  written. `check_VA_ready.sh` enforces that before every stage. **Reading: PASS** (cell `wavg_tail2`, above).
- **No separate GPU shadow of V17.** A one-phase shadow of V17 with value-head-lr-mult and averaging both on would cost
  about 5 minutes. It is not run, because arm VA's generation 17 **is** that shadow: the same rows, start weights,
  optimizer state and settings as V17, with averaging added. The driver checks it right after that phase, before
  anything else runs:
  - VA17's raw `model.pt` must be tensor-equal to V17's (`check_VA_raw17.py`, CPU-only torch). Otherwise the arm
    stops INVALID.
  - The value-head conditions must hold with averaging on.

  The merged hook-order test of #1849 covers the order of the value-head step scaling and the average's update
  (the average takes the post-scaling weights). The real-code check above covers the raw side. Arm S's gate already
  showed raw training reproduces bit for bit with averaging on (278 tensors) across pins. **If the tensor check fails,
  the arm stops and the coordinator diagnoses it.** If V17 itself turns out not to be reproducible, this check needs
  an amended record, not a waiver.

### Deciding yardstick (VA21 − V21 at 100 and 256 sims)

Bank directory as working directory. `launch_scratch_VA.sh xmatch` plays each side's playing net: VA's `model_avg.pt`
and V's `model.pt`.

```bash
env -u ARM XA=VA XB=V XGEN=21 XCS=1.0 ./launch_scratch_VA.sh xmatch             # run_x_VA_V/xmatch_g0021_vs_g21.txt
env -u ARM XA=VA XB=V XGEN=21 XCS=1.0 XSIMS=256 ./launch_scratch_VA.sh xmatch   # run_x_VA_V/xmatch_g0021_vs_g21_s256.txt
```

These use the same arena settings as Part 1, at arm K's pin. The driver requires both match records to have VA21's
sealed `model_avg` sha as candidate and V21's raw `model.pt` sha as reference, with all 400 games played.

### Pre-committed rule

- **SUCCESS**: VA21 − V21 LB95 > 0 at **both** 100 and 256 sims.
- **HARM**: VA21 − V21 UB95 < 0 at **either** sim count.
- **NOT RESOLVED**: anything else. A `null` bound reads as ±∞.
- **INVALID** (no verdict): any generation 17–21 whose records do not show ALL of the following (`run_VA.sh` checks
  them after each generation and stops otherwise):
  - V's value conditions: `value_head_lr` applied, mult 0.25, realised ratio 0.25 on every update; `realised_w_wdl`
    0.25;
  - settings `weight_average` = (tail, tail start 0.0, decay 0.99 default);
  - `model_avg.pt` sealed;
  - the average's record shows every update 1 … `updates` (mode tail, points = updates), and its sha equals the
    sealed `model_avg`;
  - the train restored generation g−1's raw `model.pt`;
  - the collect played generation g−1's playing net;
  - the step match and the average-vs-raw match played the files named below, by recorded sha;
  - train at `5bc99931f`, clean;
  - `run_config.json` `changes` = K's, V's, then `weight_average` off → tail;
  - generation 17 only: VA17 raw tensor-equal to V17 raw.

**What each word means.**
- **HARM**: playing the average made the arm weaker than V within five generations, at one depth or both.
- **NOT RESOLVED**: the match could not tell. A gain smaller than the match resolves, no effect, and a small loss all
  remain possible. Nothing follows from it about whether the average's gain stacks.
- **SUCCESS**: VA21 is stronger at both depths.
- None of the three says anything about training **from** the average.

**One fixed final sample, as in Part 1.** Each depth's deciding reading is the pooled 800 games: block 1 (seed
2026120602) and block 2 (seed 2026120603), **always both played**, same nets, sims, openings book and plies, and
search.
- **Pooling and refusals**: summed pentanomial pair counts, read once by the rule with the arena's arithmetic.
  `blocks_rule.py` refuses any reading but the pooled one.
- **Block 1** is reported beside the pooled reading as descriptive and decides nothing. There is no conditional look
  and no third block. VA's generation-by-generation steps and average-vs-raw matches stay 400-game descriptive
  readings.
- **Minimum resolvable effect**: about ±24 per depth at 800 games. SUCCESS needs a pooled estimate above about +24 at
  both depths, and a gain under about +24 at either depth is outside what this arm can show.
- **Thresholds**: they stay at 0 (LB95 > 0, UB95 < 0). The tighter interval makes both SUCCESS and HARM reachable at
  smaller effects than at 400 games, symmetrically.

**The control must exist.** `check_VA_ready.sh` refuses to start arm VA until the V extension has sealed generation 21
and logged "V extension reached generation 21". VA cannot run without its control. Once it can, VA runs whatever word
the V extension read, including REGRESSED or PLATEAU: VA21 − V21 is a valid comparison of the one change either way.

### Mechanism readings (reported, not ruled on)

- **Average minus raw**, per generation 17–21: VA's average against its own raw final, 400 games at 100 sims
  (`run_VA/arenas/g00gg_avg_vs_raw_s100`, played inside the loop). Is the average the stronger net every time?
- **VA's step**, averaged(g) vs averaged(g−1): the loop's `vs_prev_s100`. Generation 17's step is VA17's average
  against V16's raw net.
- Steps with UB95 < 0 in VA and in the V extension.
- VA21 − V16 at 256 sims (the loop's `vs_back5_s256` at generation 21) beside V21 − V16 at 256.
- The off-policy distance: raw-to-average L2 per phase (train record).
- The collapse alarm statistic (Part 1) for VA17–VA21, for both the average and the raw net
  (`mech_alarm.py VA17avg VA17 …`).
- **The follow-up trigger (a hypothesis test, not a conclusion).** The trigger: the average beats its own raw net
  with LB95 > 0 in at least 3 of the 5 generations, and VA21 − V21 is not SUCCESS. One hypothesis fits that pattern:
  the per-generation gain does not carry forward, because the raw weights train on.
  - When the trigger fires, the train-from-average arm (each phase starts from the previous phase's average) is
    registered in its own record to **test** that hypothesis.
  - A NOT RESOLVED VA21 − V21 does not establish that the gain fails to stack. The match may simply be too small, and
    the follow-up record must say so.
  - The same trigger applies to arm S.

### How arm S's result bears on arm VA

Arm S asks whether averaging **rescues** arm K's recipe, a trajectory with a within-phase collapse. Arm VA asks whether
averaging **adds** to arm V's recipe, which did not collapse in 12–16.

- If S succeeds and VA does not: averaging mainly repairs instability that V's value settings already fix. The two
  would be substitutes.
- If both succeed: averaging is a general gain, and it becomes part of the baseline.
- S's verdict does not change VA's rule and does not block VA's launch.
- One exception, **enforced by `check_VA_ready.sh`**: if arm S's driver has logged INVALID on a validity or averaging
  check in `arms.log`, the shared averaging code (same pin, same mode) is suspect, and arm VA is refused until it is
  diagnosed. The check reads arm S's own driver lines: a generation's validity line containing INVALID, the stop
  line, or the cross-arm candidate-sha line. It was tested in both states:
  - on the real `arms.log` (arm S valid so far): passes;
  - on copies with each of the three INVALID forms appended: refused;
  - with an INVALID line of another arm appended: passes;
  - with the check removed (mutant): the INVALID copy passes.

**Arm S so far** (bank `run_S/arenas/`, read 03:26 on 2026-12-08, 400 games at 100 sims; arm S is still running):

| Generation | S step: average(g) vs previous playing net | S average(g) minus its own raw final |
|---|---|---|
| 15 | +169.5 [+133.3, +209.5] | +320.8 [+277.9, +373.3] |
| 16 | +42.8 [+9.8, +76.6] | +254.7 [+217.5, +297.8] |

S16's average against K11 at 256 sims (the loop's `vs_back5_s256`; sha-checked: candidate = S16's `model_avg`,
reference = K11) is **+262.0 [+220.6, +310.8]**, beside V16 − K11 +278.6 [+235.0, +330.9] and K16 − K11 +46.3
[+11.8, +81.8]. At generation 16 the two departures from K's recipe stand at about the same level against K11, with overlapping
intervals: averaging (S, forked at K14, two phases) and V's value settings (V, forked at K11, five phases). One match
each; reported only.

Both average-minus-raw readings are against raw nets on K's collapsing trajectory (S15 trains from K14 on K's
generation-15 rows; S16's raw training starts from K15's collapsed weights). They show that the average is far
stronger than the raw net in that regime. They do not say how large the gap is on V's trajectory, which did not
collapse. That is what VA's average-vs-raw line measures.

## GPU order and cost

GPU order (coordinator's decision): **arm S's generations 15–19, then K19, then arm S's cross-arm matches against
K19, then the V extension, then arm VA.**
- **K19 is collected whole from K18.** The hang-damaged partial generation-19 collect (machine hang 2026-12-07 ≈ 20:52,
  reboot 21:33) is quarantined unchanged under `run_K/quarantine/gen_0019_hang_20261207/`, with a README. It is not
  deleted and not an input to anything. The resume attempted at 02:43 on 2026-12-08 failed on a zero-length shard
  file.
- `check_Vext_ready.sh` and `check_VA_ready.sh` refuse while any other run's stage or driver is live. `check_VA_ready.sh` also refuses until the
V extension has finished. From arm V's measured stage times tonight (`run_V/timeline.txt`): collect + train 7.3–8.0
minutes per generation, the 100-sim step match 3.5 minutes, the 256-sim match 6.4 minutes, the anchored 100-sim match
2.1 minutes. That is ≈ 12 minutes per generation.

| Run | Stages | ≈ GPU time |
|---|---|---|
| V extension | 5 generations × 12 min; generation 21 anchored matches 8.5 min; V21 − V16 at 100 sims 3.5 min; V21 − K14 at 256 sims 6.5 min; block 2 at 100 and 256 sims ≈ 10 min (always) | **≈ 1.5 h** |
| Arm VA | generation 17: train ≈ 1 min + step 3.5 + average-vs-raw 3.5; generations 18–21: 4 × (12 + 3.5) min; generation 21 anchored 8.5 min; VA21 − V21 blocks 1 and 2 at 100 and 256 sims ≈ 20 min (always) | **≈ 1.6 h** |

Collection is in its fast state (≈ 40,000 games per hour at generation 16). In the starved state it would be about
three times slower.

## Recovery

- The V extension writes only `run_V/` stages from generation 17 on, `run_x_V_V/`, `run_x_V_K/` (new files), and
  bank-level logs (`arms.log` lines, `launch_Vext.out`, `launch_xVext.out`, `arms_Vext.pid`). Arm V's sealed
  generations 0–16 and its verdict files do not change. Rollback = delete `run_V/loop/gen_0017` … `gen_0021`,
  `run_V/arenas/g0017*` … `g0021*` and `run_x_V_V/` (owner).
- Arm VA writes only `run_VA/`, `run_x_VA_V/`, and bank-level logs (`launch_VA.out`, `launch_xVA.out`,
  `arms_VA.pid`). It only reads `run_V/`. Rollback = delete `run_VA/` and `run_x_VA_V/` (owner).
- `<run>/loop/STOP` drains a running collect. `STOP_ALL` in the bank stops either driver between stages. Resume =
  rerun the driver: sealed stages and finished matches are skipped. `prepare_run_VA.sh` refuses when `run_VA` exists.

## Confounds

- **One seed per arm.** VA and V share generations 0–16, generation 17's games, and the per-generation seeds and
  openings (paired), but there is one run of each. Arm V's own steps swing by ±50–100 Elo per generation.
- **The averaging mode was chosen on arm K** (arm S's mode rule, on generation-16 snapshots of K). It is not re-tuned
  for V.
- **Two code pins.** The control runs at `c39ae7857` and VA at `5bc99931f`. Off-path identity (above) and the
  generation-17 raw-equality check bound the difference to the averaging code.
- **V21 − V16 at 100 sims is an xmatch at arm K's pin; at 256 sims it is the loop's match at arm V's pin.** The arena
  code is byte-identical.
- **K14 is from a run with side jobs in its stage gaps** (arm V's record). They cost time, not data.
- The deciding sample cannot resolve a gain under about 5 Elo per generation, about 24 over the block (Part 1).

## Launch note

Not launched. Evidence for the checks above is in the bank's `dryrun_VA/` (SHA256SUMS):
- smoke logs at both pins;
- the preparation dry run and its wrong-pin mutant;
- `rule_test3/`: 27 cases of `blocks_rule.py` (registered rule). They cover pooling (the seed pair, order and
  same-match checks), single-block lines refused, both rules on pooled readings, and the +40 boundary. All 11 mutants
  are caught: deciding on block 1, PLATEAU at +50, PLATEAU or SUCCESS at one depth only, HARM needing both depths,
  pooling one block only, any seed pair, no same-match check, a null bound read as 0, no recompute check, sims
  unchecked;
- `driver_stub3/`: both drivers' deciding sections run on a stub bank; both always play 4 matches.
  - Scenarios: block 1 SUCCESS but pooled NOT RESOLVED (VA reads NOT RESOLVED); block 1 NOT RESOLVED but pooled
    SUCCESS; pooled HARM; block 1 STILL IMPROVING but pooled PLATEAU (the extension reads PLATEAU); pooled PLATEAU.
  - The "decide on block 1" driver mutant reads UNREADABLE. Combined with the parser guard removed, it reads SUCCESS /
    STILL IMPROVING against the registered NOT RESOLVED / PLATEAU. It fails both ways;
- `rule_test2/`, `driver_stub/`: the superseded conditional-second-block rule (kept, labelled in `README.txt`);
- `sinv_test/`: the arm S INVALID refusal.

Bank files:
- Part 1: `run_Vext.sh`, `check_Vext_ready.sh`;
- Part 2: `prepare_run_VA.sh`, `launch_scratch_VA.sh`, `run_VA.sh`, `check_VA_ready.sh`, `check_VA_raw17.py`;
- both: `blocks_rule.py`. Both readiness checks pin its sha256 (`52f2ba61…`), and that of `launch_scratch_VA.sh`. The coordinator starts `run_Vext.sh` after arm S,
then `prepare_run_VA.sh` and `run_VA.sh` after the V extension. The launch note will state the start times, the S
gate reading used, and any departure.

## Verdict, Part 1 (2026-12-08): the V extension — **STILL IMPROVING** by the registered rule; the 256-sim gain is small

Read from the bank `rl-scratch-gumbel-20261206`:
- `arms.log`;
- `run_V/arenas/`, `run_x_V_V/arenas/` and `run_x_V_K/arenas/`: every `results.jsonl` and `arena.log`;
- `run_V/loop/gen_NNNN/{collect,train}/manifest.json`, `run_V/readout.json`, `run_V/timeline.txt`, `run_x_V_V/timeline.txt`,
  `run_x_V_K/timeline.txt`, `run_V/loop/run_config.json`;
- `blocks_rule.py`, whose sha256 `52f2ba61…` is unchanged from the registration.

Times are local (UTC−5). Elo values are quoted as each arena printed them, rounded from the unrounded estimate.

Every match below:
- has 400 of 400 games and a `DONE` marker;
- uses the EVAL book (`openings_sha256` `067675c2…`, 16 plies);
- has candidate and reference sha256 equal to the sealed train manifests' `model.pt` (V21 and V16 in the deciding
  blocks).

The block seeds are 2026120602 (block 1) and 2026120603 (block 2). The pooled readings were recomputed with
`blocks_rule.py pool` from the two banked records per depth, and they reproduce the driver's lines.

### Rule and verdict

| V21 − V16 | 100 sims | 256 sims |
|---|---|---|
| **pooled, 800 games (deciding)** | **+157.7 [+132.1, +184.9]** (pentanomial 196 / 19 / 142 / 15 / 28) | **+29.2 [+7.0, +51.6]** (92 / 34 / 189 / 19 / 66) |
| block 1, seed 2026120602 (descriptive) | +173.9 [+136.9, +214.9] (104 / 11 / 65 / 6 / 14) | +31.4 [−0.4, +63.6] (47 / 18 / 93 / 8 / 34; the loop's `vs_back5_s256`) |
| block 2, seed 2026120603 (descriptive) | +142.1 [+107.3, +179.7] (92 / 8 / 77 / 9 / 14) | +27.0 [−4.1, +58.5] (45 / 16 / 96 / 11 / 32) |

The pooled LB95 is above 0 at both depths: **STILL IMPROVING**. `arms.log` 06:17:26 reads "V extension rule
(mechanical: V21 - V16 at 100 and 256 sims, pooled 800 games per depth): STILL IMPROVING".
- REGRESSED does not apply: neither UB95 is below 0.
- PLATEAU is not reached: the 256-sim UB95 is +51.6, above the +40 line, and the 100-sim UB95 is far above it.

**The headline caveat: the gain is 5.4 times larger at 100 sims than at 256** (+157.7 against +29.2). The registered
word is earned at both depths, but at 256 sims it rests on a small gain:
- +29 over five generations, about 6 Elo per generation;
- its interval runs from +7 to +52, so it reaches only just above the plateau line.

In this project, 64- and 100-sim gains have not been reliable predictors of deeper-search strength. The fast-volume G1
record is an example: +19 at 64 sims, +1.5 at 256. "Still improving" here means a resolved but small gain at 256
sims, not the 100-sim number.

**Validity** (the driver's check after each generation, `arms.log` 05:55:44, "V extension validity through generation
21"): generations 17–21 all ok. For each phase:
- `value_head_lr` applied with mult 0.25. The realised step ratio was 0.25 to within 2e-10, and `steps_scaled` equals
  the updates (314 / 308 / 298 / 307 / 315).
- `realised_w_wdl` is 0.25. There is no `model_avg` output and no weight average.
- Train and collect `git` are `c39ae7857`, clean.
- Each collect played generation g−1's raw `model.pt`, and each train stage started from it. The collects are whole:
  `timing_independent: true`, `procs_game_resumed: {}`.
- `run_config.json` → `changes` lists exactly K's one change (`snapshot_updates`) and V's one change (`value_head_lr_mult`
  and `w_wdl` 1.0 → 0.25).

### Steps and reported readings

| Gen | step (N vs N−1, 400 games, 100 sims) | train value loss | held-out value NLL before → after | gap (after − train) | held-out policy CE before → after | KL(target ‖ prior) | draw | collect s |
|---|---|---|---|---|---|---|---|---|
| 17 | +75.0 [+38.8, +112.8] | 0.621 | 0.634 → 0.625 | +0.004 | 2.010 → 1.985 | 1.77 | 0.083 | 371 |
| 18 | +39.3 [+8.1, +71.0] | 0.622 | 0.653 → 0.648 | +0.026 | 1.850 → 1.796 | 1.61 | 0.082 | 344 |
| 19 | −32.2 [−65.4, +0.3] | 0.620 | 0.633 → 0.626 | +0.006 | 1.824 → 1.771 | 1.61 | 0.072 | 338 |
| 20 | +30.5 [+0.2, +61.2] | 0.620 | 0.605 → 0.607 | −0.014 | 1.884 → 1.850 | 1.61 | 0.090 | 360 |
| 21 | +39.3 [+5.9, +73.4] | 0.628 | 0.606 → 0.610 | −0.018 | 1.781 → 1.768 | 1.55 | 0.084 | 368 |

- No step 17–21 has UB95 < 0 (`arms.log` "V extension stability": 0 steps). V had one such step in 12–16. Step 19 is
  the only negative point estimate.
- **V21 − K14 at 256 sims (reported only): +120.1 [+86.7, +155.7]** (`run_x_V_K/arenas/g0021_V_vs_Kg14_cs1.0_s256`).
  This is the first 256-sim comparison of V with a K net from before K's collapse.
- V21 vs generation 1 at 100 sims: all 400 games won (saturated).
- The probe's mean |ΔQ| per phase was 0.075–0.110, against 0.073–0.092 in generations 12–16. Snapshot (update 125) to
  final held-out value NLL: −0.045, −0.009, −0.008, +0.013, −0.005; policy CE: −0.001, −0.029, −0.018, −0.018, −0.021.

### GPU time

Driver started 04:47:40. Generations 17–21 ran 04:48:22–05:55:44, and the matches ran to 06:17:26 (`run_V/timeline.txt`,
`run_x_V_V/timeline.txt`, `run_x_V_K/timeline.txt`).

| Component | seconds | hours |
|---|---|---|
| collect + train, generations 17–21 | 2,287 | 0.64 |
| step matches (5 × 100 sims) | 816 | 0.23 |
| generation 21's anchored matches (V21 − V16 at 256 = block 1; V21 vs generation 1) | 490 | 0.14 |
| block 1 at 100 sims, block 2 at 100 and 256 sims, V21 − K14 at 256 | 1,138 | 0.32 |
| launcher overhead (40–42 s between stages) | 613 | 0.17 |
| **total, 04:48:22–06:17:26** | **5,344** | **1.48** |

That is 0.64 h of generations and 0.68 h of matches, against the registered ≈ 1.5 h. No side job delayed a stage, and
collection ran in the parallel state (338–371 s per collect).

### Mechanism (reported, not ruled on)

**Method.** CPU only, with game-clustered errors (ratio estimator of a row mean, G/(G−1) factor) and paired contrasts on
the same rows. There are two board sets, never mixed:
- **the fixed set** `analysis_collapse_g15/held_g15.npz`: K's 4,309 generation-15 held-out rows, 193 games, 1,349 rows
  with ≥ 23 pieces. It uses the same script as the arm V and arm S records, so the tables join. The V12–V16, K11 and
  K14 rows are the arrays banked with arm S's record (`analysis_arm_s_mech/`); V17–V21 are new.
- **V's own generation-21 held-out rows**: 4,450 rows, 200 games, the loop's 5 % split. No V net trained on them.
  Cross-check: V21 and V20 reproduce the train manifest's `heldout_after` (0.6102 / 1.7676) and `heldout_before`
  (0.6056 / 1.7812).

Banked in `analysis_vext_mech/` (`SHA256SUMS`):
- scripts: `mech_S.py`, identical to arm S's; `mech_vset.py`; `contrast_V.py`;
- per-row arrays, summaries and logs in `held15/` and `vset21/`;
- `contrasts.json`.

**(i) The value-bias statistic.** Q is mean side-to-move P(W) − P(L); CW is the confident-wrong share (max WDL
probability ≥ 0.75 and the argmax is not the outcome). Fixed set; clustered SE in parentheses. The outcome mean on
≥ 23 pieces is +0.007; K11 is the anchor.

| Net | Q, ≥ 23 pieces | Q, all | CW, all | CW, ≥ 23 | value NLL | Q ≥ 23 vs K11 (z) | Q ≥ 23 step (z) |
|---|---|---|---|---|---|---|---|
| V12 | +0.011 (0.009) | +0.038 | 3.46 % | 0.82 % | 0.608 | −0.030 (−5.2) | — |
| V13 | −0.014 (0.008) | +0.020 | 2.58 % | 0.74 % | 0.600 | −0.055 (−8.5) | −0.025 (−4.6) |
| V14 | −0.028 (0.008) | −0.017 | 2.97 % | 0.89 % | 0.612 | −0.069 (−10.8) | −0.014 (−2.6) |
| V15 | −0.014 (0.009) | −0.020 | 3.39 % | 1.26 % | 0.609 | −0.055 (−7.9) | +0.014 (+3.0) |
| V16 | −0.108 (0.009) | −0.053 | 3.55 % | 1.41 % | 0.598 | −0.150 (−19.9) | −0.094 (−16.9) |
| V17 | **+0.116 (0.009)** | +0.089 | 3.67 % | 1.78 % | 0.593 | +0.075 (+9.8) | **+0.224 (+40.5)** |
| V18 | +0.015 (0.009) | +0.023 | 3.88 % | 1.19 % | 0.600 | −0.027 (−3.8) | −0.101 (−19.2) |
| V19 | +0.079 (0.008) | +0.100 | 3.69 % | 1.85 % | 0.591 | +0.038 (+5.8) | +0.065 (+14.6) |
| V20 | +0.050 (0.009) | +0.072 | 3.37 % | 1.26 % | 0.590 | +0.009 (+1.2) | −0.029 (−6.4) |
| V21 | +0.005 (0.009) | +0.051 | 3.23 % | 0.96 % | 0.594 | −0.036 (−4.8) | −0.045 (−10.2) |

For comparison: K15 (the collapse) −0.299 with CW ≥ 23 7.86 %; K19 +0.154 with 8.23 %.

- **The pessimistic drift did not continue: it reversed in one generation.** V16's −0.108 became +0.116 at V17, a step
  of +0.224 (z 40.5) and the largest Q move of V's run. Over 17–21 Q then moved in both directions: +0.015, +0.079,
  +0.050, +0.005. V21 sits 0.036 below K11 (z −4.8) and at the outcome mean.
- **Q swings more than in V12–V15.** Step moves were 0.03–0.22 in 16–21, against ≤ 0.03 before. So V's value bias now
  oscillates, as K's did, but with smaller moves: K moved 0.22–0.42 in three of its four steps 16–19.
- **The confident-wrong share did not rise.** Over 17–21 it stayed at 3.2–3.9 % on all rows and 0.96–1.85 % on ≥ 23
  pieces, the same range as V12–V16. No step in 17–21 increased it by a resolved amount. The one resolved move is
  V20 − V19 on ≥ 23 pieces (−0.59 pp, z −2.1), and it is a decrease. K's collapse and K19 had 7.9–8.2 %.
- **The −32 step at 19 does not show the collapse signature.**
  - V19's Q moved optimistic (+0.065 over V18), not pessimistic as at K15.
  - Its CW on ≥ 23 pieces is 1.85 % (+0.67 pp over V18, z 1.9, not resolved).
  - Its value NLL on the fixed set is 0.591, among V's lowest.
  - On V's own generation-21 games, V19 has the highest value NLL of V16–V21 (0.6275, against 0.606–0.621). Its
    difference from V16 is +0.007 (z 0.8), not resolved.
  - The step itself is not resolved below zero (UB95 +0.3).

**(ii) The depth gap: what the banked data can and cannot say.** V21 − V16 on V's own generation-21 held-out games,
mean (z):

| Contrast | value NLL | policy CE | Q, all |
|---|---|---|---|
| V21 − V16 | −0.010 (−1.3) | **−0.130 (−11.2)** | +0.091 (+20.2) |
| V20 − V16 | −0.015 (−1.8) | −0.117 (−10.2) | +0.111 (+24.5) |
| V16 − K11 (the previous block's anchor) | **−0.040 (−2.9)** | −0.140 (−10.8) | −0.117 (−18.1) |
| V21 − K11 | −0.051 (−3.9) | −0.271 (−19.6) | −0.026 (−4.0) |

On the fixed (K-era) set, V21 − V16 is: value NLL −0.005 (z −0.7), policy CE +0.057 (z +4.6).

- **On V's own recent games, the policy improved over the block and the value did not measurably improve.**
  - Policy CE fell 0.130 (z −11.2). Value NLL fell 0.010 (z −1.3, not resolved), and V20 and V21 are no better than
    V17 and V18 (0.606–0.610).
  - This pattern is what "helps a shallow search more" would predict: a sharper prior moves a 100-sim search further
    than a 256-sim one, and a flat value head gives the deeper search little new to work with.
- **The previous block was different.** From K11 to V16 on the same games, value NLL improved by a resolved −0.040
  alongside a similar policy gain (−0.140). That block's 256-sim gain was large: V16 − K11 +278.6 [+235.0, +330.9].
  K's own matching block, K16 − K11, was +46.3 at 256.
- **What this cannot show.**
  - That the flat value causes the small 256-sim gain. The two blocks differ in their reference (K11 against V16),
    their generations and their games. V's generation-21 games are V20's, which favours V20 and V21 on both columns.
  - Whether the policy CE gain is a better policy or closer agreement with V20's own search targets. On the K-era
    boards the CE moved the other way (+0.057, z 4.6), which may be distribution shift.
  - No 256-sim match isolates the value head. A cause would need, for example, V21's policy with V16's value head in a
    256-sim match, and that has not been played.
- **The depth pattern is not stable across this project's readings.** Arm V's own verdict had the opposite shape:
  V16 − K16 +50.7 at 100 sims and +227.6 at 256. Neither reading predicts the other.

**(iii) Train vs held-out value gap (memorisation watch).** Over generations 17–21 the gap (held-out NLL after minus
phase-mean training value loss) was +0.004, +0.026, +0.006, −0.014, −0.018. In 12–16 it was −0.021 to +0.039. The
training value loss stayed at 0.620–0.628, so the value head is not fitting its training rows better than new games.
Arm K is the contrast: over the same generations its training value loss fell from 0.553 to 0.489, and its gap
reached +0.118 at K19.

### Caveats

- **One seed of the loop.** The two match seeds share V21 and V16: they resample openings, not training.
- **The 256-sim gain is small**: +29.2 over five generations, with UB95 +51.6 just above the +40 plateau line.
- **100-sim gains have not predicted deeper-search strength in this project.** 64- and 100-sim gains have not been
  reliable predictors (G1: +19 at 64 sims, +1.5 at 256), and arm V's own first block had the opposite depth shape.
- **V21 − K14 (+120.1 at 256) uses a reference with its own history**: K14 preceded K's collapse, and it was played
  with K's side jobs in its stage gaps (time, not data).

### Next

- **Arm VA** (V16 fork + `--weight-average tail`) is being prepared on the GPU. Its deciding matches are VA21 − V21 at
  100 and 256 sims (Part 2).
- Then the reported-only matches S19 − S16 (averages) and V19 − S19, each at 100 and 256 sims.
- Not registered, named only: a 256-sim match that swaps value heads between V16 and V21. It would test whether the
  flat value explains the depth gap.

## Verdict, Part 2 (2026-12-08): arm VA — **SUCCESS** by the registered rule, with no depth gap in the registered pair

Read from the bank `rl-scratch-gumbel-20261206`:
- `arms.log` (arm VA's driver lines 06:18:40 – 07:59:20);
- `run_VA/arenas/` and `run_x_VA_V/arenas/`: every `results.jsonl`, `arena.log` and `DONE` marker;
- `run_VA/loop/gen_NNNN/{collect,train}/manifest.json`, `run_VA/readout.json`, `run_VA/timeline.txt`,
  `run_x_VA_V/timeline.txt`, `run_VA/loop/run_config.json`;
- `blocks_rule.py`, whose sha256 `52f2ba61…` is unchanged from the registration.

Times are local (UTC−5). Elo values are quoted as each arena printed them, rounded from the unrounded estimate.

Every deciding match below:
- has 400 of 400 games and a `DONE` marker;
- uses the EVAL book (`openings_sha256` `067675c2…`, 16 plies) and c_scale 1.0 on both seats;
- has candidate sha256 = VA21's sealed `model_avg.pt` (`d1733d10…`) and reference sha256 = V21's sealed `model.pt`
  (`65127d33…`).

The block seeds are 2026120602 (block 1) and 2026120603 (block 2). The pooled readings were recomputed with
`blocks_rule.py pool` from the two banked records per depth, and they reproduce the driver's lines.

### Rule and verdict

| VA21 (average) − V21 (raw) | 100 sims | 256 sims |
|---|---|---|
| **pooled, 800 games (deciding)** | **+109.5 [+85.2, +134.8]** (pentanomial 156 / 32 / 156 / 12 / 44) | **+112.8 [+89.4, +137.2]** (152 / 33 / 163 / 18 / 34) |
| block 1, seed 2026120602 (descriptive) | +111.4 [+76.8, +148.3] (80 / 15 / 77 / 5 / 23) | +99.0 [+68.0, +131.6] (66 / 20 / 88 / 11 / 15) |
| block 2, seed 2026120603 (descriptive) | +107.5 [+73.9, +143.3] (76 / 17 / 79 / 7 / 21) | +127.0 [+92.1, +164.4] (86 / 13 / 75 / 7 / 19) |

The pooled LB95 is above 0 at both depths: **SUCCESS**. `arms.log` 07:59:20 reads "arm VA rule (mechanical: VA21 -
V21 at 100 and 256 sims, pooled 800 games per depth): SUCCESS (VA21-V21 LB95 > 0 at 100 and 256 sims)". HARM does
not apply: neither UB95 is below 0.

**The headline: unlike V's own five generations, the averaging gain has no depth gap.** V21 − V16 was +157.7 at 100
sims against +29.2 at 256 (5.4 times smaller at depth). VA21 − V21 is +109.5 at 100 and +112.8 at 256: the same size at
both depths, and the 256-sim interval is the tighter of the two. This holds for the registered pair (VA21's average
against V21's raw net); the reported-only raw-net matches below show that the two depths are composed differently
(at 100 sims the raw net is weaker than V's and playing the average more than makes up for it; at 256 most of the
gain is already in the raw net). On the same seed, VA21 − V16 at 256 sims (the loop's `vs_back5_s256`) is +177.2
[+142.1, +216.0], against V21 − V16 +31.4 [−0.4, +63.6] (block 1).

**Validity** (the driver's check after each generation, `arms.log` 07:36:53, "arm VA validity through generation 21"):
generations 17–21 all ok. For each phase:
- `value_head_lr` applied with mult 0.25, realised step ratio 0.25 to within 2e-10, `steps_scaled` equal to the
  updates (314 / 315 / 310 / 309 / 315); `realised_w_wdl` 0.25.
- Settings `weight_average` (tail, 0.0, 0.99). `model_avg.pt` sealed, its record covering every update 1 … last
  (**points = updates** in every phase), its sha equal to the sealed file.
- The train restored generation g−1's raw `model.pt` and trainer state; the collect played generation g−1's playing
  net (V16's raw net at generation 17, VA's average from 18 on). The step and average-vs-raw matches played those files
  by recorded sha.
- Train at `5bc99931f`, clean; collects 18–21 at `5bc99931f`, clean (generation 17's collect is V's, copied, at
  `c39ae7857`). The collects are whole: `timing_independent: true`, no resumed process.
- `run_config.json` → `changes` = K's `snapshot_updates`, V's `value_head_lr_mult` / `w_wdl` 1.0 → 0.25, and
  `weight_average` off → tail.
- **Generation 17: VA17's raw `model.pt` is tensor-equal to V17's (278 tensors, `check_VA_raw17.py`).** The files'
  sha256 differ (`01f868f3…` against `737c3673…`) because the checkpoint carries more than the tensors; the weights are
  identical.

**What "raw equal" does and does not hold for 18–21.** Equality is a generation-17 check only. VA17 trained on V's
copied generation-17 games from V16's raw state, so with averaging read-only the raw nets had to match, and they did.
From generation 18 on, VA's raw net trains on games **played by VA's average**, so VA18–VA21 raw differ from V18–V21
raw by design, and no tensor check applies. What holds for 18–21 is the chain above: each train started from VA's own
previous raw net, each collect was played by VA's previous average, and the settings are V's plus averaging. So
VA21 − V21 measures five phases of the one change, including its effect on the games, not averaging applied to V's
trajectory.

### Steps and reported readings

| Gen | step: average(g) vs previous playing net (400 games, 100 sims) | average − own raw final | train value loss | held-out value NLL before → after (raw) / average | held-out policy CE before → after (raw) / average | raw-to-average L2 | KL(target ‖ prior) | draw | collect s |
|---|---|---|---|---|---|---|---|---|---|
| 17 | +137.0 [+104.8, +171.5] | +139.0 [+105.0, +175.7] | 0.621 | 0.634 → 0.625 / 0.616 | 2.010 → 1.985 / 1.937 | 31.17 | 1.77 | 0.083 | 371 (V's) |
| 18 | +8.7 [−23.4, +41.0] | +47.2 [+16.0, +79.1] | 0.631 | 0.703 → 0.692 / 0.686 | 1.763 → 1.718 / 1.670 | 31.07 | 1.47 | 0.105 | 349 |
| 19 | +5.2 [−26.4, +36.9] | +128.0 [+94.4, +164.0] | 0.643 | 0.625 → 0.619 / 0.612 | 1.692 → 1.654 / 1.609 | 30.89 | 1.46 | 0.091 | 344 |
| 20 | +53.4 [+20.7, +87.1] | +98.1 [+63.7, +134.4] | 0.627 | 0.688 → 0.691 / 0.673 | 1.699 → 1.654 / 1.607 | 30.61 | 1.43 | 0.086 | 353 |
| 21 | +5.2 [−26.0, +36.5] | +140.0 [+105.5, +177.4] | 0.621 | 0.619 → 0.627 / 0.606 | 1.659 → 1.653 / 1.577 | 31.08 | 1.41 | 0.098 | 334 |

Held-out rows are each generation's own 5 % split of VA's games (generation 17's are V's). They differ between
generations and from V's, so the levels do not compare across rows; the raw-vs-average columns do (same rows).

- Generation 17's step is VA17's average against V16's raw net. From 18 on, the step is average against average.
- No step 17–21 has UB95 < 0 in VA or in the V extension (`arms.log` 07:59:20, "arm VA mechanism").
- **The average beat its own raw final in every generation**, with LB95 > 0 each time. It is also lower on the
  phase's held-out rows in every generation: value NLL by 0.006–0.021, policy CE by 0.045–0.076.
- The raw net's L2 norm rose from 286.4 to 308.5 over the five phases, and the raw-to-average distance stayed at
  30.6–31.2.
- VA21 vs generation 1 at 100 sims: all 400 games won (saturated).

### GPU time

Driver started 06:18:40; generations 17–21 ran 06:19:23–07:36:53 and the deciding matches 07:37:35–07:59:20
(`run_VA/timeline.txt`, `run_x_VA_V/timeline.txt`).

| Component | seconds | hours |
|---|---|---|
| collect + train, generations 17–21 (17 is training only, 80 s) | 1,868 | 0.52 |
| step matches (5 × 100 sims) | 835 | 0.23 |
| average-vs-raw matches (5 × 100 sims) | 803 | 0.22 |
| generation 21's anchored matches (VA21 − V16 at 256; VA21 vs generation 1) | 482 | 0.13 |
| the four deciding blocks (100 and 256 sims × 2 seeds) | 1,181 | 0.33 |
| launcher overhead (about 40 s between stages) | 828 | 0.23 |
| **total, 06:19:23–07:59:20** | **5,997** | **1.67** |

That is 0.52 h of generations and 0.92 h of matches, against the registered ≈ 1.6 h. The last block includes one
GPU-gate refusal and retry (07:52:13, about 50 s). Collection ran in the parallel state (334–353 s per collect).

### Mechanism (reported, not ruled on)

**Method.** As in Part 1: CPU only, game-clustered errors (ratio estimator of a row mean, G/(G−1) factor), paired
contrasts on the same rows. Three board sets, never mixed:
- **the fixed set** `analysis_collapse_g15/held_g15.npz` (K's 4,309 generation-15 held-out rows, 193 games, 1,349 with
  ≥ 23 pieces), the same set and script (`mech_S.py`) as the arm V, arm S and Part 1 tables, so the rows join. VA17–VA21
  raw and average are new; V17–V21 are Part 1's arrays (`analysis_vext_mech/`), K11 and V16 arm S's
  (`analysis_arm_s_mech/`).
- **VA's own generation-21 held-out rows** (3,921 rows, 177 games; played by VA20's average). Cross-check: VA21's raw
  net and average reproduce the train manifest's `heldout_after` (0.6272 / 1.6532) and `heldout_average`
  (0.6062 / 1.5774).
- **V's own generation-21 held-out rows** (4,450 rows, 200 games; played by V20's raw net), Part 1's set, with VA's
  nets added. V21's values recomputed here equal Part 1's arrays.

No net in either generation-21 set trained on its rows. Each set favours its own arm, whose previous net played the
games, so the two are read side by side.

Banked in `analysis_va_mech/` (`SHA256SUMS`): `mech_S.py` and `mech_vset.py` (identical to `analysis_vext_mech/`'s),
`contrast_VA.py`, per-row arrays, summaries and logs in `held15/`, `vsetVA21/`, `vsetV21/` (the nets added to
Part 1's `analysis_vext_mech/vset21/`; the script joins the two), `contrasts.json` and its printed tables `contrasts.txt`.

**(i) The value-bias statistic, raw and average.** Fixed set. Q is mean side-to-move P(W) − P(L); CW is the
confident-wrong share. The outcome mean on ≥ 23 pieces is +0.007; clustered SE of Q ≥ 23 is 0.008–0.009 throughout.

| Gen | VA average: Q ≥ 23 / CW ≥ 23 / value NLL / policy CE | VA raw: Q ≥ 23 / CW ≥ 23 / value NLL / policy CE | V (raw): Q ≥ 23 / CW ≥ 23 / value NLL / policy CE |
|---|---|---|---|
| 17 | +0.021 / 1.11 % / 0.589 / 2.046 | +0.116 / 1.78 % / 0.593 / 2.093 (= V17) | +0.116 / 1.78 % / 0.593 / 2.093 |
| 18 | +0.015 / 1.04 % / 0.592 / 2.058 | +0.073 / 1.56 % / 0.597 / 2.102 | +0.015 / 1.19 % / 0.600 / 2.084 |
| 19 | +0.016 / 0.96 % / 0.588 / 2.120 | +0.134 / 1.41 % / 0.599 / 2.167 | +0.079 / 1.85 % / 0.591 / 2.127 |
| 20 | +0.021 / 1.11 % / 0.584 / 2.139 | +0.067 / 1.63 % / 0.598 / 2.216 | +0.050 / 1.26 % / 0.590 / 2.133 |
| 21 | +0.021 / 1.19 % / 0.587 / 2.147 | **−0.120** / **2.45 %** / 0.605 / 2.224 | +0.005 / 0.96 % / 0.594 / 2.158 |

- **The average's value bias is flat; the raw net's swings.** The average's Q on ≥ 23 pieces stayed at +0.015 to
  +0.021 in all five generations (step moves ≤ 0.006, the largest z 2.4). The raw net moved by 0.04–0.19 per
  generation (z 8.8 to 36), ending at −0.120 at VA21, more pessimistic than V16 (−0.108), the net V's own drift ended on. Average minus
  raw on ≥ 23 pieces was −0.095, −0.059, −0.117, −0.046 and +0.141 (|z| 13–35). This is arm S's pattern (the average
  near the anchor, the raw net away from it) on a trajectory that did not collapse.
- **Confident-wrong is lowest for the average.** 0.96–1.19 % on ≥ 23 pieces, against 1.41–2.45 % for VA's raw nets and
  0.96–1.85 % for V's. On all rows the average is below its raw net in every generation (−0.4 to −1.3 pp, resolved at
  17, 19, 20, 21).
- On these K-era boards **VA21's average and V21 do not differ resolvably** in value NLL (−0.007, z −1.0) or policy CE
  (−0.011, z −0.9). The average is below its own raw net in value NLL every generation (−0.004 to −0.018; resolved at
  19–21, z −3.0 to −3.7) and in policy CE (−0.044 to −0.077, z −6 to −10.5).

**(ii) Value, policy or both: VA21's average against its raw net and against V21, on recent held-out games.** Mean
(z):

| Contrast | VA's generation-21 games: value NLL | policy CE | V's generation-21 games: value NLL | policy CE |
|---|---|---|---|---|
| VA21 average − V21 | **−0.029 (−3.4)** | **−0.158 (−14.1)** | −0.000 (−0.0) | +0.017 (+1.6) |
| VA21 average − VA21 raw | −0.021 (−3.7) | −0.076 (−10.8) | −0.027 (−3.5) | −0.064 (−10.3) |
| VA21 raw − V21 | −0.008 (−0.9) | −0.082 (−6.1) | +0.027 (+2.1) | +0.081 (+6.6) |
| VA21 average − VA20 average | −0.004 (−1.2) | −0.029 (−6.4) | +0.003 (+0.9) | −0.011 (−2.0) |
| V21 − V16 (on V's games: Part 1's contrast) | +0.010 (+1.3) | −0.029 (−2.4) | −0.010 (−1.3) | −0.130 (−11.2) |

- **On V's games, VA21's average is no better than V21 in either head**: value NLL −0.000 (z 0.0), policy CE +0.017
  (z +1.6). On VA's games it is better in both (−0.029, z −3.4; −0.158, z −14.1). Each set was played by its own arm's
  previous net and favours that arm, so neither alone is a fair head-to-head; together they show no advantage of the
  average over V21 that holds whoever's games are scored. On the fixed K-era boards the two do not differ either
  (above).
- **What holds on every set is the average against its own raw net**, in both heads: value NLL −0.021 / −0.027 / −0.018
  (VA's games / V's games / fixed set; z −3.7, −3.5, −3.7), policy CE −0.076 / −0.064 / −0.077 (z −10.3 to −10.8).
  VA21's raw net is worse than V21 on V's games in both heads (+0.027, z +2.1; +0.081, z +6.6).
- **So the losses do not say why the gain holds at depth.** Part 1's reading for V was "policy improved, value flat",
  which fits a gain that shrinks at depth. VA's gain does not shrink, but no per-position statistic here (value NLL,
  policy CE, value bias, confident-wrong share) separates VA21's average from V21; the clear differences are all
  between the average and its own raw net. Whatever lets the average play +112.8 stronger at 256 sims is not captured
  by these held-out summaries: for example, the ordering of sibling moves' values that a deeper search relies on, or
  consistency across the positions one search visits. That is a hypothesis, not a measurement. The reported-only
  raw-net matches below sharpen this: at 256 sims VA21's average is no stronger than its own raw net (+4.3), despite
  lower held-out losses in both heads, so these losses do not track strength at depth here.
- Between successive averages the pattern is V's: policy CE falls a little (VA21 − VA20 averages −0.029 and −0.011),
  value NLL does not move (−0.004, +0.003).

**(iii) Why steps 18, 19 and 21 are flat while average minus raw stays at +47 to +140 (100 sims).**
- **The step and the average-vs-raw match measure different things.** From generation 18 on, the step compares
  average with average, so the average's advantage over a raw net appears on both sides and cancels. Generation 17's
  step is the exception: VA17's average played V16's **raw** net, so it carries the one-time average-over-raw offset
  (+137.0 against V17's raw step of +75.0 on the same games). That is shown by the match design, not inferred.
- **All of this is at 100 sims.** The one 256-sim average-vs-raw reading (generation 21, below) is +4.3, not resolved,
  against +140.0 at 100. So the offset explained here is a 100-sim offset; at depth it was not found.
- **The averages move little from one generation to the next; the raw nets move a lot.** On the fixed set,
  successive averages differ by ≤ 0.006 in Q (above) and by −0.004 to +0.004 in value NLL; on VA's generation-21 games,
  VA21's average minus VA20's is −0.004 in value NLL (z −1.2) and −0.029 in policy CE (z −6.4). Successive raw nets
  differ in Q by 0.04–0.19. A small step between averages is what this predicts; it does not prove the averages
  stopped improving (four 400-game steps resolve ±33 each).
- **Average minus raw stays large because the raw net's error does not shrink.** The raw weights train at the full
  rate from their own state every phase; the raw-to-average distance stayed at 30.6–31.2 throughout and the raw net's
  value bias kept swinging, so each phase's average again removes about the same amount of per-phase noise. Arm S's
  gap "halved" from +321 (generation 15, the average against K's collapsed raw net) to +131–150. VA's +47–140 sits at
  S's later level: what came down in S was the collapse-inflated first reading, not the averaging benefit.
- **Not shown**: the raw trajectory's own progress (no raw(g) − raw(g−1) match was played), why generation 18's gap is
  the smallest (+47.2), and whether averaging over a longer window (or training from the average) would carry the gain
  forward. The 100-sim steps cannot separate "the average's quality plateaued" from "a small steady gain".

**(iv) Train vs held-out value gap (memorisation watch).** Held-out NLL after minus the phase-mean training value loss,
generations 17–21: raw +0.004, +0.061, −0.024, +0.063, +0.006; average −0.004, +0.056, −0.031, +0.046, −0.014. The
training value loss stayed at 0.621–0.643. The two large gaps (18, 20) come with held-out sets that were already hard
before the phase (NLL before training 0.703 and 0.688, against 0.619–0.634 in the other three; generation 18 also had
the highest draw share, 0.105): the start net, which never saw those rows, scored them as badly. So the gap tracks the
held-out set's difficulty, not fitting of training rows. Part 1's V gaps were +0.004 to +0.026 and −0.018; arm K's
reached +0.118.

### Reported-only cross-arm matches at generation 19 (no rule)

Played after arm VA on the idle GPU (`queue_x.sh`, then the coordinator's `queue_x2.sh`): same launcher, seed
2026120602, EVAL book (`067675c2…`), c_scale 1.0 on both seats, 400 of 400 games, `DONE`. Candidate and reference
sha256 equal the sealed playing weights: S's and VA's `model_avg` (S19 `d17c1e4e…`, S16 `0d6d7f85…`, VA19
`d193283f…`), V's raw `model.pt` (V19 `2a90fa3a…`). Values as the arena printed them.

| Match (`run_x_*/arenas/`) | 100 sims | 256 sims |
|---|---|---|
| S19 − S16, both averages (`run_x_S_S`) | +21.7 [−10.9, +54.8] | +13.9 [−20.3, +48.4] |
| V19 (raw) − S19 (average) (`run_x_V_S`) | −19.1 [−52.1, +13.5] | **−68.6 [−102.2, −36.2]** |
| VA19 − S19, both averages (`run_x_VA_S`) | **+104.7 [+70.8, +140.6]** | **+98.1 [+67.4, +130.3]** |
| for reference: VA21 − V21 (the registered reading, pooled 800 games) | +109.5 [+85.2, +134.8] | +112.8 [+89.4, +137.2] |

- **At generation 19, arm S's average beat arm V's raw net by 68.6 at 256 sims** (V19 − S19 −68.6; not resolved at
  100). This does not isolate averaging: average-over-raw at 256 was about zero for VA21 (below) and was never
  measured for S, and the arms differ in history (Limits).
- **V's value settings on top of arm S's averaging recipe add about +100** at both depths (VA19 − S19), and **arm VA
  (averaging on V's recipe) adds about +110 over arm V** (VA21 − V21). Read together, the two changes look roughly
  additive, and neither increment has a depth gap. "Averaging" here means the whole arm (the average plays and
  generates the games); the raw-net matches below show that at 256 most of VA's increment is in its raw net.
- **S's generations 17–19 added no resolved gain** (S19 − S16, both depths; also the arm S addendum).
- On the fixed board set, VA19's average against S19's has the same value NLL (−0.001, z −0.1), a lower
  confident-wrong share on ≥ 23 pieces (−1.8 pp, z −3.2; S19's average rose to 2.74 % from S16's 1.19 %), and a higher
  policy CE (+0.097, z +7.4). Those boards are K's generation-15 positions, closer to S's K-lineage games.
- **Limits.** S forked from K14 and VA from V16 (itself from K11), so the arms differ in history as well as settings;
  "additive" compares increments measured on different bases and generations (19 and 21). One loop seed each, one
  400-game match per cell (about ±33), no rule.

### Reported-only: collecting with the average — the raw nets, and the triangle at both depths (no rule)

Stated in `arms.log` before play by the coordinator (08:35:22 and 08:46:28). The second question (average − raw at
256) was stated before its own match but chosen after the raw-vs-raw result was seen: its log line cites the sign
flip. Arms V and VA share the recipe, the fork
(V16) and generation 17's games, and VA17 raw = V17 raw. For generations 18–21 the only difference between their raw
nets is which net generated the games: VA's average or V's raw net. Played with the bank's `xraw_match.sh` (the
loop's arena, openings, seed 2026120602 and search; 400 of 400 games; `DONE`; `weights.sha256` and the records'
candidate / reference sha256 equal the sealed files: VA21 average `d1733d10…`, VA21 raw `2246b1e9…`, V21 raw
`65127d33…`). **Realised sims checked in each record and arena log** (`sims_candidate` = `sims_reference` and
"matched_sims: candidate=N, reference=N"): 100 / 100 and 256 / 256 as labelled. The script's first 256-sim call was a
no-op (the launcher's own `SIMS=100` overwrote its argument; fixed 08:38:34 and replayed); the banked 256-sim record is
the replay, at 256.

| Match (`run_x_raw/`) | 100 sims | 256 sims |
|---|---|---|
| VA21 raw − V21 raw (`VA21raw_s100`, `VA21raw_s256`) | **−90.6 [−124.8, −58.0]** (22 / 6 / 89 / 14 / 69) | **+80.4 [+47.5, +114.9]** (67 / 15 / 84 / 10 / 24) |
| VA21 average − VA21 raw (the loop's `avg_vs_raw_s100`; `VA21avg_s256`) | +140.0 [+105.5, +177.4] | **+4.3 [−28.3, +37.1]** (42 / 16 / 90 / 9 / 43) |
| VA21 average − V21 raw (the registered reading, pooled 800 games; block 1 in brackets) | +109.5 [+85.2, +134.8] (+111.4) | +112.8 [+89.4, +137.2] (+99.0) |

- **The sign of the data effect flips with depth, and both readings are resolved.** The raw net trained on the
  average's games is weaker than V's raw net at the training depth (100 sims) and stronger at 256. Under the
  co-primary rule (a strength claim needs both depths), **nothing here says that collecting with the average helps or
  hurts strength**.
- **The play-time effect also depends on depth.** VA21's average beats its own raw net by +140.0 at 100 sims and by
  +4.3 (not resolved) at 256.
- **How transitive the triangle is.** At 256 sims, average − raw plus raw − V21 is +84.7 against the direct +112.8
  pooled (+99.0 on the same seed): within the matches' error. At 100 sims the sum is +49.4 against the direct +109.5
  (+111.4 on the same seed). The gap of about 60 is roughly two standard errors of the difference: the 100-sim side is at
  best loosely transitive.
- **Read together, as an observation**: at 256 sims most of the registered VA21 − V21 gain is carried by the raw net
  (the games it trained on; +84.7 through the triangle against +112.8 pooled, +99.0 on the same seed), not by playing
  the average; at 100 sims it is carried by playing the average, while the raw net
  trained on those games is weaker than V's. One generation, one seed, 400 games per new cell.

**The mechanism statistics for VA21 raw against V21 raw** (from (i) and (ii) above; mean, z):

| Board set | value NLL | policy CE | Q (≥ 23 pieces on the fixed set; all rows otherwise) | confident-wrong |
|---|---|---|---|---|
| fixed set (K's generation 15) | +0.012 (+1.3) | +0.066 (+5.1) | −0.125 (−19.8) | +1.3 pp all (+3.4), +1.5 pp ≥ 23 (+2.7) |
| V's generation-21 games | +0.027 (+2.1) | +0.081 (+6.6) | −0.118 (−20.3) | — |
| VA's generation-21 games | −0.008 (−0.9) | −0.082 (−6.1) | −0.139 (−20.2) | — |

- "A better value with a worse policy" would predict exactly "worse shallow, better deep". **The data does not show a
  better value.** VA21 raw's value NLL is no lower than V21's on any set: about equal on the fixed set and on its own
  games, and higher on V's games (+0.027, z +2.1). Its policy CE is higher on the two sets it was not trained near
  (z +5.1, +6.6) and lower only on its own arm's games.
- Its value bias is strongly pessimistic (Q −0.12 to −0.14 below V21 on every set) and its confident-wrong share is
  higher. VA's raw nets swing in Q by 0.04–0.19 per generation, and VA21 raw sits at the pessimistic end. A single raw
  net is therefore a noisy snapshot of the data effect.
- None of these per-position statistics predicts the +80.4 at 256. If anything they point the other way, which matches
  the 100-sim reading only. What makes VA21 raw stronger at depth is not measured here.

**For the V extension's depth gap** (V21 − V16 +157.7 at 100 sims against +29.2 at 256), as an observation: V's raw
net, trained on its own raw net's games, became relatively stronger at shallow search and weaker at deep search than
VA's raw net, which trained on the average's games (−90.6 at 100, +80.4 at 256 from VA's side). VA's raw net did not
show that shallow specialisation. Whether V's games cause the specialisation is not tested: the two raw nets also
differ in their value bias at this generation (above).

### Caveats

- **One seed of the loop.** The two match seeds share VA21 and V21: they resample openings, not training.
- **The gain's mechanism differs by depth** (reported-only raw-net matches above; one seed). At 256 sims most of the
  VA-over-V gain is in the raw net (VA21 raw − V21 raw +80.4; the average adds +4.3, not resolved; +84.7 through the
  triangle against +112.8 pooled, +99.0 on the same seed); at 100 sims it is
  the other way round (the raw net is 90.6 weaker than V's, and playing the average adds +140.0). This replaces a
  "one-time lift from playing the average" reading of the step chain. That reading rests on 100-sim matches only:
  VA17's average beat V16 by +137.0 (V17 +75.0 on the same games), then VA's steps sum to +72.5 (+8.7, +5.2, +53.4,
  +5.2, three of four not resolved), against V's +76.9 (+39.3, −32.2, +30.5, +39.3). The registered verdict (VA21's
  average stronger than V21 at both depths) is unchanged. It does not say averaging compounds per generation.
- **Not measured**: average − raw at 256 sims for any generation but 21, or for arm S. The loop plays that pair at 100
  sims only, so the 100-sim offset of +47 to +140 per generation (and arm S's +131–321) may not exist at depth.
- **"Playing the average" and "collecting data with the average" are now partly separated, and each depends on depth**
  (the raw-net matches above). The data effect on the raw net is −90.6 at 100 sims and +80.4 at 256. Playing the
  average over VA's own raw net is +140.0 at 100 and +4.3 at 256. Not separated: what playing the average adds on V's
  own games. V21's own tail average was never measured, and it **cannot be built from banked files**: V's
  phases saved only the update-125 snapshot and the final weights (`run_V/loop/gen_0021/train/snapshots/step_125`), so
  a two-point mean is the most the bank allows, not the every-update tail mean VA plays. The missing match: re-train V's
  generation-21 phase from V20's sealed state with `--weight-average tail` (a one-phase shadow; its raw net must equal
  V21's, as VA17's equalled V17's), then **V21-tail − V21** (what playing the average adds on V's own games) and
  **VA21 − V21-tail** (what five generations of the average's games add), each at 100 and 256 sims. About 2 minutes of
  training and 10 minutes per 400-game pair of matches.
- **The averaging mode was chosen on arm K**, not re-tuned for V.
- **Two code pins** (V at `c39ae7857`, VA at `5bc99931f`), bounded by the off-path identity checks and the generation-17
  raw equality (above).

### Next

- **The follow-up trigger** (Part 2, "Mechanism readings") did not fire: VA21 − V21 is SUCCESS. The average beat its
  raw net with LB95 > 0 in all five generations, but the trigger needs a non-SUCCESS deciding reading.
- **The VA extension** (VA21 → VA26, unchanged, the V extension's rule) and a reported-only training-window screen are
  registered in their own record (`2026-12-08-rl-scratch-gumbel-va-extension.md`, a separate PR).
- Named, not registered: the V21-tail shadow and its two matches (caveats above), which would measure playing the
  average on V's own games. With the raw-net matches above, that would complete the decomposition at both depths.
