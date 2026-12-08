# 2026-12-07: RL — arm V: arm K forked at generation 11 with the value head trained less (`--value-head-lr-mult 0.25 --w-wdl 0.25`) (registered; **not launched**)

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

## Launch note

Not launched. The coordinator starts `chain_V_after_ext.sh` (bank). It waits for the extension driver to exit,
requires the extension's "MAX_GEN 21 reached" line and no `STOP_ALL`, requires this record's PR to be merged, then
runs `prepare_run_V.sh` and `run_V.sh`. If the extension stops early (for example the owner aborts it after
generation 16, or REGRESSED at generation 16 by its own rule), the chain refuses automatically. A manual launch is
then allowed only under the early-stop conditions in Design: K14 and K16 train stages sealed, no extension stage
running, the rule unchanged, and the departure stated here. If K16 is not sealed, arm V needs an amended record.
