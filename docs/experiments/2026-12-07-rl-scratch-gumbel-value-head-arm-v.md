# 2026-12-07: RL — arm V: arm K forked at generation 11 with the value head trained less (`--value-head-lr-mult 0.25 --w-wdl 0.25`) (launched 2026-12-08 00:46; **READ 2026-12-08: SUCCESS** — V16 − K16 +50.7 at 100 sims, +227.6 at 256; V14 − K14 +68.6)

Parent: [arm K, the playout-cap loop](2026-12-07-rl-scratch-gumbel-playout-cap.md) (verdict SUCCESS) and its
[extension to generation 21](2026-12-07-rl-scratch-gumbel-k-extension.md) (running). Owner request (2026-12-07): go
back a few generations and continue with "probably better value head settings": a lower learning rate for the value
head AND a lower value loss weight, both moderately. The value-head learning-rate knob is
`--value-head-lr-mult` (PR #1842, merged).

## What is known when this is written

**Held-out screens (a hint only).** Shadow retrains of one arm K training phase each, with one train setting
changed: the same rows, sampler seed, starting checkpoint and optimizer state as the real phase, scored on that phase's
held-out games (5 % of games, never trained on). Read from the bank `rl-scratch-gumbel-20261206`
(`run_K_vw/g000G_<variant>/loop/gen_000G/train/manifest.json`, logs `run_K_vw*.log` and `run_K_vlr*.log`):

| Generation 8 phase | held-out value NLL | held-out policy CE | realised value-head step ratio |
|---|---|---|---|
| real phase (arm K) | 0.665 | 1.985 | — |
| control: the new code at multiplier 1 | 0.665 (identical floats) | 1.985 (identical) | — |
| `--value-head-lr-mult` 0.5 / 0.25 / 0.1 | 0.663 / 0.660 / 0.655 | 1.985 / 1.982 / 1.984 | 0.500 / 0.250 / 0.100 |
| `--w-wdl` 0.5 / 0.25 / 0.1 / 0.03 | 0.666 / 0.663 / 0.656 / 0.654 | 1.985 / 1.984 / 1.983 / 1.983 | — |
| `--value-rows-per-game 8` | 0.651 | 1.977 | — |

Generation 3: real 0.608; value-head multiplier 0.5 / 0.25 / 0.1 → 0.605 / 0.605 / 0.601 (control identical to the
real phase). The screens ran PR #1842 at its first head (`aaf7a62dc`). The merged head (`29c74d6cc`) applies
the same step to the same tensors; its review fixes changed only the record fields, added a refusal (it does not fire
here, see Design) and added a post-phase check. A screen of exactly arm V's pair on generation 8 (`both025` in
`run_K_vlr2.log`) was still running when this was written. It is reported only.

**Why held-out loss is not the judge.** Arm K's midpoint snapshots (update 125 of about 300) against the same
phase's final net, 400 games at 100 sims (`run_K_mid_matches.log`): generation 8 midpoint − final **+61.4
[+28.9, +95.1]**, generation 10 **−75.0 [−110.0, −41.4]**, generation 11 **−87.8 [−124.7, −52.8]**. In all three
phases the midpoint had the lower held-out value NLL (by 0.018, 0.013, 0.004) and the higher held-out policy CE (by
0.029, 0.005, 0.019), yet it won once and lost twice. Held-out differences of about 0.01 did not predict the winner.
The screens above move by the same amount, so they cannot decide; a match is the test.

**The control collapsed at step 15.** From the running extension (`run_K/readout.txt`,
`run_K/arenas/g0015_vs_prev_s100/arena.log`, read at 18:33): arm K's steps 12–15 at 100 sims were +77.7
[+44.0, +113.0], −36.6 [−71.1, −2.8], +88.7 [+53.0, +126.4] and **−257.6 [−304.5, −217.6]**. In the step-15 match, K15
won both games of 7 opening pairs and lost both of 127, out of 200. Its training phase looked ordinary: held-out value
NLL 0.635 and policy CE 2.015, against 0.645 / 2.096 for K14. Generation 16 is being collected from that weak net
(its collect + train ended at 18:54). K14 is K's strongest measured net before the collapse. The rule below
therefore also reads V14 − K14 (amended before review, still before launch).

**The collapse happened inside generation 15's training phase** (reported only; it changes no clause of the rule).
The midpoint-vs-final match of generation 15 finished at 18:58 (`run_K_mid_matches.log`,
`run_K_mid/match_g0015_mid_vs_final/`, 400 games, 100 sims). The snapshot at update 125 minus the final net (update
319) was **+256.2 [+215.5, +303.8]**: the midpoint won both games of 130 pairs and lost both of 6. With step 15 at
−257.6, the net at update 125 was still about as strong as K14, and the loss happened in updates 125–319. The
held-out losses did not show it: value NLL 0.594 → 0.635 and policy CE 2.007 → 2.015 from midpoint to final. A phase
lost about 250 Elo in its last two hundred updates while its held-out losses looked ordinary. That is the sharpest
reason so far why a match, not held-out loss, is the judge.

## Hypothesis, question and control

- **Hypothesis (owner's)**: training the value head less, with a smaller value-head step and a smaller value loss
  weight, makes the loop stronger over the next five generations than arm K's unchanged recipe.
- **Question**: from the same generation-11 net, does V's generation 16 beat K's generation 16 head to head?
- **Control**: arm K's own generations 12–16, from the running extension (no new control compute). V and K share
  generations 0–11 and generation 12's games, so V16 − K16 measures five generations of training under the two
  recipes, starting from one net.

## Design (arm V) — arm K, forked at generation 11, except

- **The only differences from arm K: `--value-head-lr-mult 0.25 --w-wdl 0.25`**, from generation 12's training
  phase on. Everything else is the extension's: seed `2026120601`, 3,840 games per generation, playout cap 25 % at
  100 / 16 sims, c_scale 1.0, m 16, c_visit 50, fresh tree per move, corrected draw rules, Syzygy, NAdamW at 1e-3 flat
  with continued optimizer state, zclip, each row presented twice, 5 % of games held out, snapshot at update 125.
- **What the two knobs do.** `--value-head-lr-mult 0.25`: after every optimizer step each parameter of the WDL value
  head (`value_wdl`) is set to old + 0.25 × (new − old), so the head's whole update, adaptive step and decoupled
  weight decay together, is a quarter of what NAdamW computed. The optimizer state is untouched, so continuing from
  K11's optimizer is exact. `--w-wdl 0.25` scales the value loss. Under an Adam-family optimizer a loss scale is
  largely normalised away for parameters that only the value loss reaches, so this knob acts mainly on the shared
  trunk, which then takes a quarter of the value gradient against the full policy gradient, and on the gradient norm
  that zclip clips. The bundle is: the trunk listens less to the value target, and the head moves four times slower.
  The net (`s256x8`) has a coupled categorical head that reads `value_wdl`'s hidden layer. The loop trains it at
  weight 0, so the refusal added for that case does not fire, and no other gradient moves the scaled tensors.
- **Fork.** `run_V` gets copies of arm K's sealed generations 0–11 (init, collects, trains with optimizer state and
  `presented.npz`), the run's fixed probe set, K's `run_config.json`, and K's 15 finished matches of those
  generations. The launcher therefore does not replay them; they are matches of the shared nets.
- **Generation 12's games are K's.** K's sealed generation-12 collect is copied as well. It was played by K11 (its
  recorded input checkpoint is K11's sealed sha256), at K's pin, with the seed, opening cursor and settings V would
  use, so it is the collect V would play. A replay on the GPU would only be another sample from the same distribution,
  because batched GPU play is not bitwise reproducible. V's first stage is generation 12's **training** on these
  games under V's settings. From generation 13, V collects with its own nets, and V and K draw the same openings and
  per-generation seeds (common random numbers; the opening cursor lives in the copied collect manifests).
- **State that has moved past generation 12 in arm K is not copied.** Two kinds of file in K's run directory hold
  state from after generation 12:
  - The duplicate-row sketch and the openings-seen set (`dup_sketch/`, `openings_seen/`). K's files are now
    `through_gen_0014/0015`, and generation 12's were pruned. They feed two collect diagnostics only
    (`repeat_rate_vs_previous`, `openings_played_in_earlier_generation_share`), never the openings or the rows. V's
    generation-13 collect finds no `through_gen_0012` file and rebuilds both from the sealed collects 1–12
    (`collect.dup_sketch_before` / `openings_seen_before`). Checked before registration, read-only against arm K, by
    calling those two functions on K's sealed collects 1–12. The rebuilt openings set is byte-identical to the file K's
    generation-12 collect sealed (same sha256, 46,080 openings). The rebuilt sketch, after adding generations 13 and
    14, equals K's live `through_gen_0014` sketch element for element (1,110,977 hashes, no sampling threshold).
  - The presentation ledger (`presentation_ledger.json`, a derived view that every train rewrites; the counts the loop
    uses come from each phase's `presented.npz`, which are copied) and the stamp-keyed sha cache of run_K paths.
- **Settings change record.** V's first launch adds `--value-head-lr-mult 0.25 --w-wdl 0.25` to the copy of K's
  `run_config.json` with `--allow-config-change`. Its `changes` will list K's one change (`snapshot_updates`,
  generation 5) and then V's one change (`value_head_lr_mult` 1.0 → 0.25, `w_wdl` 1.0 → 0.25).
- **Code.** A local commit (`c39ae7857`, never pushed): arm K's pin `7617972af` plus only the non-test, non-doc
  diff of #1842 (its merge base `4999dfa24` to its merged head `29c74d6cc`, restricted to `chess_anti_engine` and
  `scripts`). `chess_anti_engine/simple_rl`, `chess_anti_engine/train`, `chess_anti_engine/model` and
  `scripts/simple_rl_loop.py` are identical at `7617972af` and `4999dfa24`, so the patch applies exactly.
  `git diff --numstat 7617972af c39ae7857` lists only `chess_anti_engine/simple_rl/learn.py` (+190 / −8) and
  `scripts/simple_rl_loop.py` (+12 / −2). Collection, search and arena code are byte-identical to arm K's. The C extensions were rebuilt there from identical sources: the build records' inputs
  and build environment match K's pin; only the artifacts' digests differ, from embedded paths.
  A CPU smoke at the pin, with torch never imported:
  - at the default multiplier 1, K's exact generation-12 argv against a copy of K's `run_config.json` is not a
    change;
  - `snapshot_resume_key` for K's phase-12 settings and inputs is identical at `7617972af` and at the arm V pin;
  - `--value-head-lr-mult 0.25 --w-wdl 0.25` is refused without `--allow-config-change` and, with it, recorded as
    exactly those two keys, reaching `TrainSettings` as 0.25 / 0.25.
- **Validity.** Every V phase must record, in its own train manifest, the five conditions listed under INVALID in
  the rule below. The driver checks them after each generation and stops the arm (INVALID) otherwise.
- **Launch condition**: arm K's extension has ended with "MAX_GEN 21 reached", there is no `STOP_ALL`, and this
  record is merged. Arm V then runs after the extension, never beside it (one GPU). `chain_V_after_ext.sh` enforces
  this and refuses any other ending automatically.
- **Launch after an early stop of the extension** (the owner may abort it if generation 16 is worse again). Arm V may
  then be launched manually, by running `prepare_run_V.sh` and then `run_V.sh`, under this record only if all of
  these hold:
  - K's generation-14 and generation-16 train stages are sealed;
  - no extension stage is running;
  - the registered rule is unchanged;
  - the launch note states the departure from the chain's launch condition.

  If K16 is not sealed, arm V is not launched under this record; it needs an amended record.

## Deciding yardstick (V16 − K16 at 100 and 256 sims, plus V14 − K14 at 100 sims)

**V16 minus K16 head to head**: arm V's generation-16 net (candidate) against arm K's generation-16 net (reference),
400 games (200 EVAL openings, both colours, pair = unit), the loop's own match settings and seed, at **100 sims** and
at **256 sims**. **Plus V14 minus K14** at 100 sims, the same match. K14 is K's strongest measured net before its
step-15 collapse, so this match tests that V is not shown worse than K before the collapse. The driver plays it after V's
training has finished, so it changes nothing in V. Exact commands (bank directory as working directory;
`launch_scratch_V.sh` is a copy of the launcher with a sims override for these matches):

```bash
env -u ARM XA=V XB=K XGEN=16 XCS=1.0 ./launch_scratch_V.sh xmatch            # 100 sims -> run_x_V_K/xmatch_g0016_vs_g16.txt
env -u ARM XA=V XB=K XGEN=16 XCS=1.0 XSIMS=256 ./launch_scratch_V.sh xmatch  # 256 sims -> run_x_V_K/xmatch_g0016_vs_g16_s256.txt
env -u ARM XA=V XB=K XGEN=14 XCS=1.0 ./launch_scratch_V.sh xmatch            # 100 sims -> run_x_V_K/xmatch_g0014_vs_g14.txt
```

Each runs, at arm K's pin `7617972af` (generation 14 in place of 16 for the third):

```bash
scripts/arena_standard.py --mode matched_sims --search-shape training --sims <100|256> --games 400 \
  --openings <openings>/eval.pgn --opening-plies <eval_max_plies of the split> --max-plies 600 --on-max-plies draw \
  --draw-rule threefold --temperature 0.1 \
  --cand-gumbel c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold \
  --ref-gumbel  c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold \
  --no-gumbel-noise --compile off --syzygy <production Syzygy pair> --max-concurrent-games 128 \
  --eval-max-batch 4096 --device cuda --seed 2026120602 \
  --candidate run_V/loop/gen_0016/train/model.pt --reference run_K/loop/gen_0016/train/model.pt
```

The reading is the first line of each text file (`candidate minus reference <elo> [<lb95>, <ub95>] over 400 games`),
from the banked final `results.jsonl`. The files end with a "WINNER P|M" line reused from the arm-choice head-to-head;
it means nothing here (the candidate is V in all three).

## Pre-committed rule

- **SUCCESS**: V16 − K16 LB95 > 0 at **both** 100 and 256 sims, **AND** V14 − K14 UB95 ≥ 0 (V not shown worse than K
  before K's collapse).
- **HARM**: V16 − K16 UB95 < 0 at **either** sim count, **or** V14 − K14 UB95 < 0.
- **NOT RESOLVED**: anything else.
- **INVALID** (no verdict): any V phase from generation 12 on whose train manifest summary does not show ALL of the
  following (exactly what the driver enforces after each generation):
  - `value_head_lr.applied` true;
  - `value_head_lr.mult` 0.25;
  - `value_head_lr.realised_step_ratio` within 1e-4 of 0.25;
  - `value_head_lr.steps_scaled` equal to the phase's `updates`;
  - `realised_w_wdl` 0.25.

The driver logs a mechanical reading of this rule in `arms.log`. The verdict is written here from the banked finals.

## Secondary (reported only, none enters the rule)

- **Stability**: the number of V's steps 12–16 (100 sims, each against the previous generation) with UB95 < 0, beside
  K's (K has two: 13 and 15, with 16 still to be read). The driver logs both.
- **V16 vs K11 at 256 sims** (the loop's own `vs_back5_s256` at generation 16; K11 is the common ancestor), beside
  **K16 vs K11 at 256 sims** from the extension (its first block). Same openings and seed.
- Per-generation step Elo at 100 sims for V12–V16, beside K12–K16. V12 vs K11 and K12 vs K11 were trained on the
  same rows in the same batch order, so they differ only in the two value settings.
- Held-out value NLL and policy CE per phase; the gap between training value loss and held-out value NLL; the
  midpoint-vs-final held-out losses.
- The realised value-head step ratio and `realised_w_wdl` of each phase (also the validity check above).
- V16 vs generation 1 at 100 sims (the loop's anchored match; saturated in arm K).
- `run_V/readout.txt` ends with arm K's built-in loop rule over the shared generations 2–11. It is not arm V's rule
  and plays no part in the verdict.

## Recovery

- Arm V writes only `run_V/`, `run_x_V_K/` and bank-level logs (`arms.log` lines, `launch_V.out`, `launch_xV.out`,
  `prepare_V.out`, `chain_V.out`, `arms_V.pid`). It only reads `run_K/`, and nothing in `run_K/` changes.
- `run_V/loop/STOP` drains a running collect and stops the launcher at the next stage boundary; `STOP_ALL` in the bank
  stops the driver between stages. Resume = rerun `run_V.sh`: sealed stages and finished matches are skipped. The
  preparation step is not rerun; it refuses when `run_V` exists. The launcher refuses an arm V loop in a `run_V` the
  preparation step did not build.
- Rollback = delete `run_V/` and `run_x_V_K/` (owner); arm K is untouched.

## Cost

From arm K's measured stage times (`run_K/timeline.txt`, generations 12–15): collect + train 18.8–26.9 minutes per
generation (training alone about 1 minute), the 100-sim step match 4.2–5.1 minutes, a 256-sim match about 10 minutes
of play at generation 11. Arm V: generation 12's training and match ≈ 0.1 h; generations 13–16 ≈ 4 × 27 min ≈ 1.8 h;
the generation-16 anchored matches ≈ 0.2 h; the three deciding matches ≈ 0.35 h. **≈ 2.5 GPU-h** (≈ 2.5–3 h of
wall time with gate waits), after the extension finishes.

## Confounds

- **The control collapsed at step 15** (K15 − K14 −257.6 [−304.5, −217.6], with ordinary-looking training losses), and
  K16 is trained on games from K15. K16 may therefore be a depressed control: a V16 − K16 win could be K's accident
  rather than V's settings. This is why the rule also requires V14 − K14 UB95 ≥ 0. A V16 − K16 win with V14 behind K14
  reads HARM, not SUCCESS. A V16 − K16 win with V14 − K14 unresolved is SUCCESS by the rule, but it still mostly
  measures K's collapse; the verdict must say so.
- **The collapse is a within-phase training instability of unknown cause.** Generation 15's midpoint (update 125)
  beat its own final net by +256.2 [+215.5, +303.8], so the loss happened in updates 125–319, with held-out losses that
  looked ordinary. K16 descends from that collapsed final net. V's two settings act on the value head (and on how much
  the trunk hears from the value loss). Nothing shows the collapse came from the value head, so V is not designed to
  test a fix for it. A V that does not collapse is not evidence that the value settings prevent this instability.
- **One arm each cannot separate "the value settings stabilise training" from seed luck** when single generations swing
  by hundreds of Elo (K's step 15 alone was −258). A V that shows no collapse over steps 12–16 is one draw. If V looks
  stable, the follow-up is a second V seed (and a second K seed) from the same fork; that is a separate record.
- **Two knobs bundled** (owner's preference). Which one helped or hurt is deliberately not attributed.
- **One seed.** V and K share the per-generation seeds and openings, which pairs them, but there is one run of each.
- **K16 comes from a run with side jobs** in its stage gaps (shadow retrains, midpoint matches, benchmark cells).
  They delay stages but change no data, so the difference is timing only.
- **V's generation 12 reuses K's collect** (above): K12 and V12 share every row of generation 12.
- **Copied stages are not re-verified by the loop.** Their manifests record arm K's paths, so the loop's lineage check
  skips them in `run_V`. The preparation step replaces that check: it re-hashes every copied stage output (73 outputs,
  24 stages) against its sealed sha256, and checks that generation 12's collect was played by K11 at K's pin and that
  `run_config.json` holds exactly K's one change. It refuses otherwise. A read-only run of those checks against
  `run_K` passed before registration.
- **The code pin differs from K's** by #1842 alone. At multiplier 1 that code installs nothing; V uses it at 0.25.

## Launch note (2026-12-08 00:46)

**Launched 00:46** by the coordinator (`queue_v.sh`: `prepare_run_V.sh`, then `run_V.sh`), as a **manual launch under
the early-stop conditions** in Design, not by `chain_V_after_ext.sh`. Arm K's extension had been ended by a hang at
20:52 and a reboot at 21:33, so the chain's condition ("MAX_GEN 21 reached") could not occur. The early-stop
conditions held: K14 and K16 train stages sealed, no extension stage running, the rule unchanged
(`arms.log` 00:47:18). `prepare_run_V.sh` verified 73 sealed outputs and 15 matches before the first stage.

**Pre-launch screen** (reported only). Generation-15 single-phase shadows from K14, with K's rows and optimizer state
except where the cell changes them. Each is scored against K15's update-125 snapshot: 400 games at 100 sims, same
openings, seed and reference (`run_K_stab*.log`). The full list follows; earlier drafts showed only a value-cell
subset.

| Shadow of generation 15 (landed) | Elo [95 %] vs K15 snapshot@125 |
|---|---|
| *before the 00:46 launch, value settings* | |
| V's settings, `--value-head-lr-mult 0.25 --w-wdl 0.25` (`vboth`, 00:14) | **+63.2 [+29.2, +98.5]** |
| both at 0.10 (`vboth010`, 00:19) | +46.3 [+12.0, +81.5] |
| `--w-wdl 0.25` alone (`wdl025`, 00:23) | +65.9 [+32.2, +100.9] |
| `--w-wdl 0.10` alone (`wdl010`, 00:31) | +20.9 [−12.2, +54.3] |
| `--value-head-lr-mult 0.25` alone (`vhead025`, 00:27) | +18.3 [−14.2, +51.0] |
| `--value-head-lr-mult 0.10` alone (`vhead010`, 00:35) | +5.2 [−27.3, +37.8] |
| `--value-head-lr-mult 0.05` alone (`vhead005`, 23:56) | +9.6 [−22.0, +41.2] |
| *before the launch, other changes* | |
| arm K's recipe on another shuffle seed (`seed2`, 23:23) | −338.0 [−392.9, −293.7] |
| NAdamW 1e-3, fresh optimizer state (`nfresh`, 20:41) | −118.1 [−155.9, −82.9] |
| Muon / Aurora at 1e-3 (`muon1`, `aurora1`) | −200.2 / −299.6 |
| Muon / Aurora at the lower rate (`muon03`, `aurora03`, 23:38 / 23:44) | +60.5 [+27.2, +95.0] / +64.1 [+32.4, +97.0] |
| tighter gradient clip (`clip15`, 23:52) | −156.6 [−194.9, −121.6] |
| the real averaging code, tail / ema (`wavg_tail`, `wavg_ema996`, 00:41 / 00:45) | +83.2 [+48.9, +119.2] / +81.4 [+47.8, +116.5] |
| *after the launch* | |
| NAdamW 3e-4, fresh state (`nfresh03`) | +96.2 [+63.5, +130.6] |
| NAdamW 3e-4, state kept (`lr03`) | +60.5 [+27.9, +94.3] |
| NAdamW 1e-4, fresh state (`nfresh01`) | +82.3 [+50.2, +115.8] |
| four other Muon / Aurora rate settings (`muon_m20e3_a3e4`, `muon_m6e3_a1e3`, `aurora_m20e3_a3e4`, `aurora_m6e3_a1e3`) | −180.6, −46.3, −78.6, −31.4 |
| for reference: K15's real final vs its own update-125 snapshot | −256.2 |

- **Neither value knob is separated on this phase.** Paired by opening pair (the cells share openings, seed and
  reference; 200 pairs each, from each arena's `games.jsonl`):
  - `wdl025` − `vhead025` = +0.068 score, SE 0.035, **z = 1.95**. That is uncorrected, in a screen of at least 7
    value cells.
  - `wdl025` − `wdl010` = +0.064, **z = 1.85** the other way: a lower loss weight did worse, so there is no monotone
    dose response.
  - `wdl010` − `vhead025` = +0.004 (z 0.12).

  Arm V bundles the two knobs and does not separate them.
- **The single-phase rescue is not specific to the value settings.** Changes that do not touch the value head rescued
  the same phase as well or better:
  - before the launch: Muon / Aurora at the lower rate (+60.5 / +64.1) and the real averaging code (+83.2 / +81.4);
  - after it: NAdamW 3e-4 with fresh state +96.2, with state kept +60.5, and NAdamW 1e-4 fresh +82.3.

  K's own recipe on another shuffle seed ends at −338.0. On this phase, smaller or averaged updates of several kinds
  avoid the collapse, and some other changes do not (`clip15`, Muon / Aurora at 1e-3).
- **What is specific to arm V is the five-generation result** below, not this screen.

### Registered launch plan (as written before launch)

Not launched. The coordinator starts `chain_V_after_ext.sh` (bank). It waits for the extension driver to exit,
requires the extension's "MAX_GEN 21 reached" line and no `STOP_ALL`, requires this record's PR to be merged, then
runs `prepare_run_V.sh` and `run_V.sh`. If the extension stops early (for example the owner aborts it after
generation 16, or REGRESSED at generation 16 by its own rule), the chain refuses automatically. A manual launch is
then allowed only under the early-stop conditions in Design: K14 and K16 train stages sealed, no extension stage
running, the rule unchanged, and the departure stated here. If K16 is not sealed, arm V needs an amended record.

## Verdict (2026-12-08): arm V — **SUCCESS** by the registered rule

Read from the bank `rl-scratch-gumbel-20261206`: `arms.log`, `run_x_V_K/xmatch_*.txt` and their arenas'
`results.jsonl` (the banked finals), `run_V/arenas/g00gg_*/results.jsonl`, `run_V/readout.json`,
`run_V/timeline.txt`, and `run_V/loop/gen_00gg/train/manifest.json`. Arm K is read from the same files under `run_K/`.
Times are local (UTC−5). The three match files end with a "WINNER" line reused from the arm-choice head-to-head. It
means nothing here: the candidate is V in all three, and V won all three.

**Run.** Launched 00:46 (Launch note). Generation 12's train (on K's generation-12 games) ended at 00:47:59, and
generation 16's anchored matches ended at 01:47:36. The three deciding matches ended at 02:01:03, so the whole arm
took **1.25 h of GPU wall time**, half of the registered ≈ 2.5 GPU-h estimate. Collection was in its fast state:
V's collects 13–16 took 339–381 s, against 977–1,222 s for K's collects of the same generations, which ran in the
starved state. No stage failed or was retried.

**Validity: ok on every phase 12–16.** Each train manifest shows `value_head_lr.applied` true, `mult` 0.25,
`realised_step_ratio` 0.2500 (deviation from 0.25 under 2e-10), `steps_scaled` equal to `updates` (304, 303, 314,
320, 315), and `realised_w_wdl` 0.25. `run_V/loop/run_config.json` → `changes` lists exactly K's one change
(`snapshot_updates` null → 125) and V's one change (`value_head_lr_mult` 1.0 → 0.25, `w_wdl` 1.0 → 0.25).

### Rule and verdict

Registered: "**SUCCESS**: V16 − K16 LB95 > 0 at **both** 100 and 256 sims, **AND** V14 − K14 UB95 ≥ 0".

| Clause | Reading (candidate V minus reference K; 400 games, c_scale 1.0 on both seats) | Result |
|---|---|---|
| V16 − K16 LB95 > 0 at 100 sims | **+50.7 [+17.4, +85.0]** | pass |
| V16 − K16 LB95 > 0 at 256 sims | **+227.6 [+191.4, +268.6]** | pass |
| V14 − K14 UB95 ≥ 0 (100 sims) | **+68.6 [+34.7, +103.9]** | pass (LB95 > 0) |
| HARM: any UB95 < 0 | none | not triggered |

Every match record has 400 of 400 games, with the sealed shas of the named nets as candidate and reference (V16
`b16af5ef…` vs K16 `d6bf89ff…`; V14 `de390035…` vs K14 `af85c9c4…`). The driver's mechanical reading (`arms.log`
02:01:03) is the same.

**Verdict: SUCCESS.** V14 − K14 is resolved positive, not only "not worse". So the V16 − K16 win is not only K's
step-15 collapse: V was already ahead of K's best pre-collapse net at generation 14.

### Strength trajectory (reported only)

| Gen | V step [95 %] (vs V(g−1), 100 sims) | K step [95 %] | V held-out value NLL / policy CE (own set) | K (own set) | probe mean \|ΔQ\| V / K |
|---|---|---|---|---|---|
| 12 | +106.6 [+72.9, +142.3] | +77.7 [+44.0, +113.0] | 0.572 / 1.940 | 0.575 / 1.942 | 0.092 / 0.113 |
| 13 | +42.8 [+11.1, +75.2] | −36.6 [−71.1, −2.8] | 0.660 / 1.906 | 0.733 / 1.892 | 0.079 / 0.118 |
| 14 | −51.6 [−85.4, −18.8] | +88.7 [+53.0, +126.4] | 0.623 / 1.832 | 0.645 / 2.096 | 0.083 / 0.115 |
| 15 | +57.9 [+26.0, +90.7] | −257.6 [−304.5, −217.6] | 0.630 / 1.877 | 0.635 / 2.015 | 0.073 / 0.134 |
| 16 | −21.7 [−54.8, +10.9] | +187.4 [+151.4, +227.5] | 0.680 / 1.794 | 0.578 / 2.286 | 0.085 / 0.167 |

- **Sum of steps 12–16**: V +133.9, K +59.6. **Stability**: V has 1 step with UB95 < 0 (14); K has 2 (13, 15).
- **Five generations at 256 sims from the common ancestor K11** (the loop's `vs_back5_s256`, same openings and seed):
  V16 − K11 **+278.6 [+235.0, +330.9]**, K16 − K11 +46.3 [+11.8, +81.8]. The difference of the two (+232) agrees
  with the direct V16 − K16 at 256 sims (+227.6).
- **Context, arm S** (registered separately; running when this was written; `run_S/arenas/g0016_vs_back5_s256`,
  sha-checked). S16's weight average against K11 at 256 sims is **+262.0 [+220.6, +310.8]**, beside V16 − K11 +278.6
  and K16 − K11 +46.3. S forked K at generation 14 and trained two phases with averaging; V forked at 11 and trained
  five phases with the value settings. Two different fixes of K's recipe stand at about the same level against K11 at
  generation 16 (one match each, intervals overlapping).
- V16 vs generation 1 at 100 sims: saturated (V won all 400 games). K16's was +1040 [+851, +∞].
- **Training value loss vs held-out value NLL** (phase mean of the training WDL loss): V 0.593 / 0.633 / 0.633 /
  0.640 / 0.640 against held-out 0.572 / 0.660 / 0.623 / 0.630 / 0.680, so gaps of −0.02 to +0.04. K: 0.601 / 0.614 /
  0.589 / 0.590 / 0.588 against 0.575 / 0.733 / 0.645 / 0.635 / 0.578, so gaps of −0.03 to +0.12. V's training value
  loss is higher, as a value head that learns four times more slowly should show. Its held-out value NLL is not
  worse for it.
- **Midpoint (update 125) vs final held-out value NLL**: V 0.572 → 0.572, 0.692 → 0.660, 0.623 → 0.623,
  0.626 → 0.630, 0.683 → 0.680; K 0.583 → 0.575, 0.721 → 0.733, 0.661 → 0.645, 0.594 → 0.635, 0.580 → 0.578.
  V's midpoint and final nets agree within 0.032; K's generation-15 phase moved +0.041 in its second half (the collapse
  phase).
- **Probe drift**: the value moves less per phase in V. The mean |ΔQ| between consecutive nets on the run's fixed
  probe set is 0.073–0.092 for V against 0.113–0.167 for K, as the quarter-size head step predicts. Policy drift is
  the same in both: KL(prev ‖ new) 0.128–0.155 for V, 0.110–0.146 for K.
- Own-set held-out numbers are **not comparable across arms**: from generation 13 on, each arm's held-out games are
  its own. Mechanism (i) below puts both nets on both sets.

### Mechanism (CPU, lint-ci-pin venv; reported, not ruled on)

Script and outputs: bank `analysis_arm_v_mech/`:
- `mech_V.py`, `cross_heldout.json`, `q_alarm_held_g15.json`, `mech.log`;
- the game-clustered errors: `mech_clustered.py`, `clustered.json`, `clustered.log`;
- the screen's paired comparisons: `paired_mine.py`, `paired_mine.out`.

 The run used CPU-only torch with CUDA hidden. Nets were loaded by the loop's own
`load_model_from_checkpoint`, and the metrics are the loop's own `heldout_metrics` (value NLL to the outcome over every
row, policy CE to the stored target over rows with a policy target). **Each net scored on its own set reproduces its
train manifest's held-out numbers to 4 decimals**, so the code path is the loop's.

**(i) Both nets on both held-out sets, per generation.** For each g in 12–16, the held-out rows of K's generation-g
collect and of V's (the loop's own split, 5 % of games by game-id hash, never trained on). Both arms' raw generation-g
nets are scored on both sets. Generation 12's two sets are the same rows (V trained on K's generation-12 games). Lower
is better. Pooled = row-weighted over the two sets.

| Gen | set (rows) | K value NLL | V value NLL | K policy CE | V policy CE |
|---|---|---|---|---|---|
| 12 | shared (4,119) | 0.5750 | **0.5719** | 1.9423 | **1.9405** |
| 13 | K's (3,570) | **0.7329** | 0.7363 | **1.8924** | 1.9104 |
| 13 | V's (3,757) | 0.6954 | **0.6598** | 1.9358 | **1.9065** |
| 13 | pooled | 0.7137 | **0.6971** | 1.9147 | **1.9084** |
| 14 | K's (4,334) | 0.6452 | **0.6247** | **2.0964** | 2.2015 |
| 14 | V's (4,148) | 0.6315 | **0.6234** | 1.8876 | **1.8322** |
| 14 | pooled | 0.6385 | **0.6241** | **1.9943** | 2.0209 |
| 15 | K's (4,309) | 0.6345 | **0.6090** | **2.0154** | 2.0912 |
| 15 | V's (4,442) | 0.6624 | **0.6303** | 1.9618 | **1.8766** |
| 15 | pooled | 0.6487 | **0.6198** | 1.9882 | **1.9823** |
| 16 | K's (4,159) | 0.5776 | **0.5647** | **2.2863** | 2.5435 |
| 16 | V's (3,855) | 0.6989 | **0.6798** | 1.9593 | **1.7942** |
| 16 | pooled | 0.6359 | **0.6201** | **2.1290** | 2.1831 |

- **Value: consistent sign; resolved only on V's own sets.** V's value NLL is lower than K's in 7 of the 8 per-set
  cells of generations 13–16, and pooled at every generation (by 0.003–0.029). Generation 13 on K's set is the
  exception (K lower by 0.003).
  - **Rows are not independent.** Each held-out set is about 160–205 games of about 21 rows. Game-clustered SEs of the
    paired per-row difference (K net NLL − V net NLL, same rows; `clustered.json`) are 1.5–2.4× the row-wise SEs:

    | Gen | K's set: K − V [clustered SE] (z) | V's set: K − V [clustered SE] (z) |
    |---|---|---|
    | 13 | −0.0034 [0.0106] (−0.33) | +0.0355 [0.0125] (**2.84**) |
    | 14 | +0.0204 [0.0120] (1.70) | +0.0081 [0.0094] (0.86) |
    | 15 | +0.0256 [0.0145] (1.76) | +0.0321 [0.0114] (**2.83**) |
    | 16 | +0.0129 [0.0088] (1.47) | +0.0190 [0.0118] (1.61) |

  - Two cells are resolved individually, both on **V's own** sets (generations 13 and 15). Both survive a Bonferroni
    correction over the 8 cells (|z| > 2.73).
  - On **K's** sets V is lower at 14, 15 and 16, but no cell is resolved (z ≤ 1.76). K's sets are the stricter test,
    since each net may predict games from its own trajectory better.
  - So V's value head is not shown to predict results better on games from either arm. The sign is consistent; the
    individual cells are mostly not resolved.
- **Policy**: each net fits its **own** arm's search targets better (home-set advantage in every generation 13–16).
  On K's games V is worse by 0.018–0.257, and on V's games K is worse by 0.029–0.165. A row's policy target is that
  arm's search visit distribution, and the search starts from that arm's prior, so cross-set policy CE measures
  agreement with the other arm's search, not strength. Pooled policy CE favours K at 14 and 16 and V at 13 and 15.
  It does not track the matches (V won at 14 and 16).
- **The own-set numbers misled in one place.** Own-set value NLL put K16 (0.578) far ahead of V16 (0.680). On common
  rows, V16's point estimate is lower on both sets (0.565 vs 0.578 on K's, 0.680 vs 0.699 on V's; neither difference
  is resolved, z 1.47 and 1.61). K's generation-16 held-out games were simply easier to predict.
- Held-out loss still does not decide strength (arm V's record, "Why held-out loss is not the judge"). These
  differences are 0.01–0.03, the size that failed to predict the winner of K's midpoint matches. The table describes
  what changed in the nets. The matches are the verdict.

**(ii) The collapse alarm statistic** (the diagnosis of K's step-15 collapse, `analysis_collapse_g15/REPORT.md`). It is
computed on that diagnosis's fixed board set, `held_g15.npz`: K's 4,309 generation-15 held-out rows, 1,349 of them with
≥ 23 pieces. The outcome mean on these rows (1 − y, side to move) is +0.034 on all rows and +0.007 on ≥ 23 pieces, with
6.3 % draws. Mean side-to-move Q = P(W) − P(L); confident-wrong = max WDL probability ≥ 0.75 with the argmax not the
outcome. K11 is the common ancestor. K15 reproduces the report exactly (−0.159 / −0.299 / 7.10 %).

| Net | mean Q (all) | mean Q (≥ 23 pieces) | confident-wrong (all) | confident-wrong (≥ 23) | value NLL |
|---|---|---|---|---|---|
| K11 (anchor) | +0.053 | +0.041 | 4.18 % | 0.82 % | 0.613 |
| K12 | +0.006 | −0.021 | 2.95 % | 0.67 % | 0.607 |
| K13 | −0.080 | −0.155 | 4.41 % | 2.37 % | 0.624 |
| K14 | −0.032 | −0.071 | 2.46 % | 0.44 % | 0.616 |
| **K15** | **−0.159** | **−0.299** | **7.10 %** | **7.86 %** | 0.635 |
| K16 | +0.085 | +0.124 | 4.90 % | 2.82 % | 0.618 |
| V12 | +0.038 | +0.011 | 3.46 % | 0.82 % | 0.608 |
| V13 | +0.020 | −0.014 | 2.58 % | 0.74 % | 0.600 |
| V14 | −0.017 | −0.028 | 2.97 % | 0.89 % | 0.612 |
| V15 | −0.020 | −0.014 | 3.39 % | 1.26 % | 0.609 |
| V16 | −0.053 | −0.108 | 3.55 % | 1.41 % | 0.598 |

- **V's Q stays near its anchor where K's swung.** On ≥ 23 pieces, K's mean Q runs +0.041 → −0.021 → −0.155 →
  −0.071 → **−0.299** → **+0.124**: a range of 0.42, pessimistic at 13 and 15 and optimistic at 16. V's runs
  +0.011 → −0.014 → −0.028 → −0.014 → −0.108: a range of 0.12, with no swing back. V's confident-wrong share stays at
  2.6–3.6 % (≥ 23 pieces: 0.7–1.4 %). K's reaches 7.1 % (7.9 %) at 15. V's value NLL on this K-made set is the
  lowest of the eleven nets at 16 (0.598).
- **But V drifts pessimistic.** V16's Q (−0.053 all, −0.108 on ≥ 23 pieces) is V's lowest. On ≥ 23 pieces it is
  0.149 below the anchor, where V12–V15 stayed within 0.07 of it, and it moves in the direction of K's collapse. The
  shift is resolved over boards (next bullet), but one generation of one run cannot tell a lasting drift from a
  single-phase move. The statistic is reported for every generation of the V extension (registered in [the V extension and arm VA](2026-12-08-rl-scratch-gumbel-v-extension-and-arm-va.md)), so 17–21 will
  show whether it continues.
- **The V-vs-K contrasts are resolved with game-clustered errors** (paired per-row differences on the same 4,309
  rows of 193 games; `clustered.json`):

  | Contrast | mean Q, ≥ 23 pieces (z) | mean Q, all (z) | confident-wrong, all (z) |
  |---|---|---|---|
  | V13 − K13 | +0.141 (19.4) | +0.100 (18.3) | −1.8 pp (−4.2) |
  | V15 − K15 | +0.285 (31.4) | +0.139 (17.4) | −3.7 pp (−5.6) |
  | V16 − K16 | −0.232 (−19.4) | −0.138 (−19.8) | −1.4 pp (−3.0) |
  | V16 − K11 (anchor) | −0.150 (−20.0) | −0.106 (−16.5) | −0.6 pp (−1.7) |

  The clustered SEs are 1.2–2.0× the row-wise ones.
  - The differences in the nets' value bias are large against board sampling: K was more pessimistic than V at 13
    and 15 and more optimistic at 16.
  - V's confident-wrong share is lower than K's at 13, 15 and 16 (z −4.2, −5.6, −3.0).
  - V16's shift from the anchor in Q is resolved; its confident-wrong difference from K11 is not (z −1.7).
  - This is the stronger of the two mechanism readings. Its uncertainty is over boards, for these fixed nets; the
    run-to-run spread (one seed per arm) is not measured.
- Consistent with the design: V's value moves less per phase (probe |ΔQ| above), and this set shows no K-like swing
  in V. It does not show **why** K collapsed. The registered confound stands: one V run without a collapse is not
  evidence that the value settings prevent the instability.

**(iii) The depth pattern: what is shown and what is not.** V16 − K16 is +50.7 at 100 sims and +227.6 at 256 sims,
4.5 times larger at the higher depth.

- *Shown*: V16 is stronger than K16 at both depths. V16 − K11 at 256 sims (+278.6) is six times K16 − K11 (+46.3),
  and V's lead at 256 is consistent with that pair of anchored readings.
- *Not shown*: that V's settings scale better with search in general. K16 is a net one generation after K's −258 step
  (its own step was +187.4, a rebound). A net that just swung may be weak specifically where deeper search leans on the value head. If so, the 256-sim gap
  would be partly K16's state, not V16's quality.
- V14 − K14 +68.6 [+34.7, +103.9] is the comparison against a K net before the collapse, and it exists **only at
  100 sims**. **No V − K reading at 256 sims exists for a generation where K was healthy.** The V extension's
  V21 − K14 at 256 sims, registered in [the V extension and arm VA](2026-12-08-rl-scratch-gumbel-v-extension-and-arm-va.md), will be the first such
  reading.

### Caveats (reported only)

- **One seed per arm.** V and K share generations 0–11, generation 12's games, and the per-generation seeds and
  openings, but there is one run of each. Single steps swing by 50–260 Elo in both arms.
- **V still has a step with UB95 < 0** (step 14, −51.6 [−85.4, −18.8]), and **step 16 is −21.7 [−54.8, +10.9]**. V's
  gain over K is not a monotone climb: V's steps sum to +133.9 over five generations, and two of them are negative point
  estimates.
- **V's strength against its own fork point at 256 sims** is measured only by the loop's anchored match V16 − K11
  (+278.6 [+235.0, +330.9]). There is no 256-sim reading of V at generations 12–15.
- **Two knobs bundled.** Arm V does not separate them, and neither does the pre-launch screen (Launch note: the
  paired `wdl025` − `vhead025` difference is z = 1.95 uncorrected among at least 7 value cells, and the loss-weight dose
  response is not monotone).
- **The single-phase rescue is not value-specific.** Non-value changes (lower or fresh-state NAdamW rates, Muon /
  Aurora at the lower rate, weight averaging) rescued the screened phase as well or better. Only the five-generation
  result is arm V's.
- The confounds registered above stand. In particular, a V that did not collapse is one draw and is not evidence
  that the value settings prevent K's instability.

### Consequence

**V's value settings (`--value-head-lr-mult 0.25 --w-wdl 0.25`) become the baseline for the next arms.** The next two
runs are registered in [the V extension and arm VA](2026-12-08-rl-scratch-gumbel-v-extension-and-arm-va.md): arm V continued to generation 21 unchanged, and the same fork with arm S's weight averaging as its one
change.