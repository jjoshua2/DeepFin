# 2026-12-08: RL — arm V continued to generation 21 (the V extension), and arm VA: arm V forked at generation 16 with the weight average playing (registered; **not launched**)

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

### Deciding yardstick (V21 − V16 at 100 and 256 sims)

400 games each (200 EVAL openings, both colours, pair = unit), the loop's paired openings, seed `2026120602` and
search, c_scale 1.0 on both seats. Bank directory as working directory:

```bash
env -u ARM XA=V XB=V XGEN=21 XGEN_B=16 XCS=1.0 ./launch_scratch_V.sh xmatch   # 100 sims -> run_x_V_V/xmatch_g0021_vs_g16.txt
# 256 sims: the loop's own match at generation 21 -> run_V/arenas/g0021_vs_back5_s256/results.jsonl
```

Both run `scripts/arena_standard.py --mode matched_sims --search-shape training --games 400` with the same openings,
`--draw-rule threefold --temperature 0.1`, `c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold`
on both seats, `--no-gumbel-noise --compile off`, the production Syzygy pair and seed `2026120602`. The xmatch runs at
arm K's pin and the loop's match at arm V's pin. Their arena code is byte-identical (arm V's record, Code). The driver
reads the 256-sim record only if it is one complete record with V21's sealed sha as candidate, V16's as reference, and
256 sims.

### Pre-committed rule

One word, from the two banked finals, in this order of precedence:

1. **REGRESSED**: UB95 < 0 at **either** sim count.
2. **STILL IMPROVING**: LB95 > 0 at **both** sim counts.
3. **PLATEAU**: UB95 < +50 at **both** sim counts (the block supports under 10 Elo per generation at both depths).
4. **NOT RESOLVED**: anything else.

A `null` (saturated) bound reads as ±∞.

| V21 − V16 at 100 sims | V21 − V16 at 256 sims | Verdict |
|---|---|---|
| LB95 > 0 | LB95 > 0 | STILL IMPROVING |
| UB95 < +50 (and ≥ 0) | UB95 < +50 (and ≥ 0) | PLATEAU |
| UB95 < 0 | any | REGRESSED |
| any | UB95 < 0 | REGRESSED |
| any other pair (for example improving at one depth only) | | NOT RESOLVED; both readings are reported as they stand |

**Why +50, not +30.** At 400 games a match near zero resolves about ±34 Elo (V's own 100-sim steps 12–16:
half-widths 32–35; K16 − K11 at 256 sims: ±35). So LB95 > 0 needs an estimate above about +34, and UB95 < +30 would need one
below about −4. With +30, PLATEAU could fire only on a negative point estimate at both depths, so it could not tell a
plateau from a slip. +50 is the K extension's threshold: PLATEAU then needs both estimates below about +16. That keeps
the two arms' extension words comparable. The match cannot resolve a real gain under about 7 Elo per generation (under
about 34 over the block). Such a gain reads PLATEAU or NOT RESOLVED. The two clauses cannot both hold (they would need
an interval narrower than 50).

**Stopping**: none. The extension runs to generation 21 unless a stage fails or a validity check fails.

**INVALID** (no verdict): any phase 17–21 whose train manifest does not show arm V's registered conditions:

- `value_head_lr.applied` true, `mult` 0.25, `realised_step_ratio` within 1e-4 of 0.25, and `steps_scaled` equal to
  `updates`;
- `realised_w_wdl` 0.25;
- no `model_avg` output and `weight_average` absent or off;
- train and collect `git` = arm V's pin, clean;
- `run_config.json` → `changes` still exactly K's one change and V's one change.

### Reported with the verdict (none enters the rule)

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

A HARM or NOT RESOLVED reading says "playing the average, with the raw weights training on, does not add to V's
recipe within five generations". It says nothing about training **from** the average (see the follow-up trigger).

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
- **The follow-up trigger.** If the average beats its own raw net with LB95 > 0 in at least 3 of the 5 generations,
  but VA21 − V21 is not SUCCESS, the average's gain does not stack across generations. The raw weights train on and
  drift back. The follow-up is then the train-from-average arm (each phase starts from the previous phase's average),
  in a separate record. The same trigger applies to arm S.

### How arm S's result bears on arm VA

Arm S asks whether averaging **rescues** arm K's recipe, a trajectory with a within-phase collapse. Arm VA asks whether
averaging **adds** to arm V's recipe, which did not collapse in 12–16.

- If S succeeds and VA does not: averaging mainly repairs instability that V's value settings already fix. The two
  would be substitutes.
- If both succeed: averaging is a general gain, and it becomes part of the baseline.
- S's verdict does not change VA's rule and does not block VA's launch.
- One exception: arm S stopping **INVALID on an averaging record** blocks VA until it is diagnosed, since the code
  and pin are shared.

## GPU order and cost

GPU order (coordinator's decision): arm S first, then the V extension, then arm VA. `check_Vext_ready.sh` and
`check_VA_ready.sh` refuse while any other run's stage or driver is live. `check_VA_ready.sh` also refuses until the
V extension has finished. From arm V's measured stage times tonight (`run_V/timeline.txt`): collect + train 7.3–8.0
minutes per generation, the 100-sim step match 3.5 minutes, the 256-sim match 6.4 minutes, the anchored 100-sim match
2.1 minutes. That is ≈ 12 minutes per generation.

| Run | Stages | ≈ GPU time |
|---|---|---|
| V extension | 5 generations × 12 min; generation 21 anchored matches 8.5 min; V21 − V16 at 100 sims 3.5 min; V21 − K14 at 256 sims 6.5 min | **≈ 1.3 h** |
| Arm VA | generation 17: train ≈ 1 min + step 3.5 + average-vs-raw 3.5; generations 18–21: 4 × (12 + 3.5) min; generation 21 anchored 8.5 min; VA21 − V21 at 100 and 256 sims 10 min | **≈ 1.4 h** |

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
- The plateau threshold cannot resolve a gain under about 7 Elo per generation (Part 1).

## Launch note

Not launched. Evidence for the checks above (smoke logs at both pins, the preparation dry run and its wrong-pin
mutant, the rule-parser tests and their mutants) is in the bank's `dryrun_VA/` (SHA256SUMS). Bank files: `run_Vext.sh`, `check_Vext_ready.sh` (Part 1); `prepare_run_VA.sh`, `launch_scratch_VA.sh`,
`run_VA.sh`, `check_VA_ready.sh`, `check_VA_raw17.py` (Part 2). The coordinator starts `run_Vext.sh` after arm S,
then `prepare_run_VA.sh` and `run_VA.sh` after the V extension. The launch note will state the start times, the S
gate reading used, and any departure.
