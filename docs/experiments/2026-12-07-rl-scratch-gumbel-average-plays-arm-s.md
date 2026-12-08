# 2026-12-07: RL — arm S, "the average plays": arm K forked at generation 14; each phase's weight average generates the next games (registered; launched 2026-12-08 02:49; **READ 2026-12-08: SUCCESS**)

Parent: [arm K, the playout-cap loop](2026-12-07-rl-scratch-gumbel-playout-cap.md) (verdict SUCCESS) and its
[extension to generation 21](2026-12-07-rl-scratch-gumbel-k-extension.md), which stopped at a machine hang
(≈ 20:52, reboot 21:33 on 2026-12-07) with K18 sealed and K19's collect partial. Arm S runs before
[arm V](2026-12-07-rl-scratch-gumbel-value-head-arm-v.md), which stays registered and is not launched now.

Owner's hypothesis (2026-12-07): "if you were generating games from the stronger averaged net, that should compound
the help." Training keeps the raw weights at the full flat rate. A weight average of the training weights is the net
that plays the next generation's games and every match. The averaging mode (uniform per phase, or an exponential
average carried across generations) is ONE named setting, decided before launch by a pre-registered match (Design,
"Averaging mode").

## What is known (one generation, reported only)

Read from the bank `rl-scratch-gumbel-20261206`: `run_K/readout.json`, `run_K_mid_matches.log`, `run_K_stab.log`,
`run_K_stab/*/match_vs_g15snap125/results.jsonl`, `run_K_mid/match_g0015_mid_vs_final/results.jsonl`; averages made
by `average_snapshots.py`, screen driver `stability_screen2.sh`. All matches: 400 games, 100 sims, the loop's EVAL
openings, seed and search.

- **K collapsed inside generation 15's phase.** K15 − K14 **−257.6 [−304.5, −217.6]**. K15's own snapshot at update
  125 minus its final (update 319) **+256.2 [+215.5, +303.8]**. Its snapshot at update 220 minus the update-125
  snapshot −22.6 [−56.4, +10.7] (not resolved). Most of the loss therefore came after update 220.
- **The phase is deterministic given its inputs.** A shadow retrain of generation 15 with the same rows, seed,
  checkpoint and optimizer state reproduced the final weights and optimizer state bit for bit (all 278 weight tensors
  and every optimizer moment are equal; the file sha differs only in serialisation).
- **Averages of that phase**, each against the update-125 snapshot:

  | Average of generation 15's weights | Points | − snapshot 125 | Pentanomial WW / LL of 200 pairs |
  |---|---|---|---|
  | uniform, snapshots 150 … 300 + final | 8 | +22.6 [−8.5, +54.1] | 46 / 35 |
  | exponential over 13 points, decay 0.7 per 25 updates | 13 | +9.6 [−23.9, +43.1] | 47 / 42 |
  | **uniform, snapshots 25 … 300 + final** | 13 | **+78.6 [+44.8, +113.9]** | 69 / 28 |

  The screen averaged snapshots every 25 updates. Arm S averages after every update (Design).
- **K after the collapse** (from the extension's readout): step 16 +187.4 [+151.4, +227.5], step 17 −26.1
  [−61.5, +8.7]; K16 − K11 at 256 sims +46.3 [+11.8, +81.8].
- **Averages of generation 16** (shadow retrain of K's phase 16 with snapshots every 25 updates, which reproduced K16's
  held-out losses), each against **K16's raw final**:

  | Average | Points | − K16 raw final | WW / LL |
  |---|---|---|---|
  | uniform over phase 16 (snapshots 25 … 300 + final) | 13 | +157.7 [+121.6, +197.2] | 96 / 17 |
  | uniform over phases 15 + 16 | 26 | +176.1 [+140.7, +215.3] | 102 / 11 |
  | exponential carried across phases 15 + 16, decay 0.9 per 25-update snapshot (≈ 0.9958 per update, window ≈ 250 updates), started from phase 15's first snapshot | 26 | +199.1 [+162.3, +240.4] | 107 / 11 |

  The two best intervals overlap. The direct match between them decided the mode (below): carried exponential minus
  single-phase uniform **+20.9 [−10.5, +52.6]**. The point favours the carried exponential, but LB95 is not above 0,
  so by the registered rule arm S uses **tail**.
- **Generation 15's average against K16's raw final: +213.6 [+177.1, +254.9]** (the screened 13-point uniform
  average). That is more than generation 16's own average manages against the same reference (+157.7). Indirectly, on
  K's trajectory, generation 16's average is ≈ 56 Elo below generation 15's average. A phase trained from the collapsed
  raw weights, on games played by the collapsed net, went backwards relative to the averaged trajectory.
- **The collapse is neither order- nor optimizer-state-specific.** Generation 15 re-trained with another shuffle seed
  (`--seed 777`) ends −338.0 [−392.9, −293.7] against K15's update-125 snapshot. Re-trained from fresh NAdamW state
  (warm-up 25), it ends −118.1 [−155.9, −82.9].
- **Later single-phase cells** (all raw finals of generation 15 re-trained from K14, against K15's update-125
  snapshot; `run_K_stab.log`):

  | Generation-15 re-train | − K15 snapshot 125 |
  |---|---|
  | Muon `--lr 3e-4`, fresh state | +60.5 [+27.2, +95.0] |
  | Aurora `--lr 3e-4`, fresh state | +64.1 [+32.4, +97.0] |
  | hard gradient clip 1.5 (`--zclip-max-norm 1.5`) | −156.6 [−194.9, −121.6] |
  | value-head rate × 0.05 (`--value-head-lr-mult 0.05`, value loss weight unchanged) | +9.6 [−22.0, +41.2] |
  | NAdamW at lower rates (`nfresh03`, `lr03`, `nfresh01`); other value settings (`vboth`, `vboth010`, `wdl025`, `vhead025`, `wdl010`, `vhead010`) | queued, not landed when this was written |

  One phase at a lower rate gives a raw net about as good as the 13-point average of K's phase (+78.6). Slowing the
  value head alone also removes the collapse (not resolved against the snapshot).
- **The collapse is a value-function swing** (CPU diagnosis, bank `analysis_collapse_g15/REPORT.md`). Between
  updates 220 and 319, on the same held-out positions:
  - mean side-to-move Q on positions with ≥ 23 pieces moved from +0.115 to −0.299;
  - confident-wrong W/D/L went from 2.85 % to 7.10 %;
  - policy top-1 agreement stayed at ≈ 39 % (39.15 % → 39.01 %).

Held-out losses did not show the collapse (K15 midpoint → final: value NLL 0.594 → 0.635, policy CE
2.007 → 2.015), so matches judge.

## Hypothesis, question and control

- **Hypothesis (owner's)**: games generated by the phase's weight average, which is stronger than the raw final
  net, give better training data, and the gain compounds over generations.
- **Question**: from K's generation 14, is arm S's generation 19, playing its average, stronger than arm K's
  generation 19? Has it also progressed beyond K14?
- **Control**: arm K's own generations 15–19. K15–K18 are sealed. **K19 is not**: the machine hung at ≈ 20:52 on
  2026-12-07 and rebooted at 21:33, leaving K19's collect partial (a plan and six process directories, no manifest).
  The extension is not running. The coordinator's decision is to obtain K19 by re-running the same live launcher for
  arm K with `MAX_GEN=19` in a free GPU slot, before or after S.
  - That restart **resumes** the partial collect at game granularity: each process keeps its committed shards and
    replays every other game of its plan on that game's own stream. No game is dropped, so the kept games are not a
    survivorship sample.
  - The sealed K19 manifest will then read `timing_independent: false` and list `procs_game_resumed`, where K12–K18
    read `true` / `{}`. Its row digests are not comparable with an uninterrupted collect, because shard order and
    batched floating point differ.
  - The verdict quotes those two fields of K19's manifest and says that K19's games were collected after the reboot.
  - Generations 20–21 are not run. The extension's second registered block stays unread, and the extension's own
    record says so.
  - The control costs ≈ 30 min of GPU (the rest of K19's collect, its training and its step match).

## Design (arm S) — arm K forked at generation 14, except

- **The only difference from arm K, from generation 15's training phase on:**
  - every phase also keeps a **weight average of the weights after every optimizer update**, in the one mode decided
    before launch (next subsection), accumulated in float64;
  - it is sealed as `train/model_avg.pt` (and, for the exponential mode, the carried float64 state as
    `train/weight_average_state.pt`).

  The average **plays**: the next generation's collect and every match load it. The raw `train/model.pt`, with its
  optimizer state, is what the next phase **trains** from. Everything else is the extension's: seed `2026120601`,
  3,840 games per generation, playout cap 25 % at 100 / 16 sims, c_scale 1.0, NAdamW at 1e-3 flat with continued
  optimizer state, zclip, each row presented twice, 5 % held out, raw snapshot at update 125. The exact flags are given
  once, under "Code" below.
- **Averaging mode: tail (decided 2026-12-08).** The direct match below read +20.9 [−10.5, +52.6]. Its point
  favours the carried exponential, but the rule decides, and LB95 is not above 0. `S_AVG_MODE=tail` is now set in
  `launch_scratch_S.sh`. The registration of the rule follows, unchanged.
- **Averaging mode (one named setting, decided before launch).** The deciding observation is the direct match
  `snaps16_ema09_carried vs g16uniform` (bank `run_K_stab.log`). It plays the carried exponential average against the
  single-phase uniform average, both of generation 16, at 400 games and 100 sims with the screen's settings.
  - If the carried exponential's **LB95 > 0** against the single-phase uniform → **ema**:
    `--weight-average ema --weight-average-decay 0.996`. Merged #1849 semantics: an accumulator
    m ← 0.996 m + 0.004 w after every update, **started at zero** when the EMA begins (generation 15 in the fork). It
    publishes the **bias-corrected** m / (1 − 0.996^n), where n is the number of updates since the EMA began. No share
    is left on K14's weights or on any other non-post-step weight (`start_share` 0). Each later phase continues the
    previous phase's uncorrected accumulator and update count (`weight_average_state.pt`, float64). The window is
    ≈ 250 updates. *Correction, 2026-12-08:* this record first described the pre-review code, which started from the
    phase-start weights (K14's raw final, ≈ 28 % of generation 15's average). The code that merged does not.
  - **Otherwise → tail**: `--weight-average tail` (tail start 0). This is the uniform mean of updates 1 … last of each
    phase, the final included, and it starts again every phase.
  - Neither mode copies the screen exactly. The screen averaged 25-update snapshots, while arm S averages every update.
    The screen's exponential started from phase 15's first snapshot without bias correction, while the merged code
    starts at zero with bias correction. 0.996 per update is 0.9047 per 25 updates, against the screen's 0.9.
  - The decision is written into `launch_scratch_S.sh` (`S_AVG_MODE`) and into a launch note here before launch. The
    launcher, `check_S_ready.sh` and `run_S.sh` refuse while it is undecided.
- **Fork.** `run_S` gets copies of arm K's sealed generations 0–14, K's sealed **generation-15 collect**, the probe
  set, `run_config.json`, and K's 18 finished matches of generations 1–14.
  - The generation-15 collect was played by K14 (its recorded input is K14's sealed sha256), at K's pin, with S's seed
    and settings, so it is the collect S would play.
  - S's first stage is **generation 15's training with averaging**.
  - The diagnostics K holds past generation 15 (`dup_sketch/`, `openings_seen/`) are not copied. S's generation-16
    collect rebuilds them from the sealed collects 1–15. Checked read-only against arm K: the rebuilt openings set is
    byte-identical to the file K's generation-15 collect sealed (57,600 openings). The rebuilt sketch plus
    generations 16–17 equals K's live `through_gen_0017` sketch (1,366,904 hashes).
- **What S's raw weights are.** Generation 15's phase is deterministic given its inputs, and averaging only reads the
  weights after each step. So S15's raw `model.pt` is K15's raw net, the collapsed one, and S15's average is a
  whole-phase average of the same trajectory the screen sampled. From generation 16, S's raw training diverges from
  K's only through S's own games. The raw weights are never reset to the average. Arm S therefore tests exactly the
  owner's mechanism: better games make better training data. Training from the average is a different design, not
  tested here.
- **Which file every consumer loads, and the observation that proves it** (each checked by the driver every
  generation; see Validity):

  | Consumer | Loads | Proof (sha256s) |
  |---|---|---|
  | collect of generation g ≥ 16 | generation g−1's `model_avg.pt` | collect manifest `inputs.checkpoint` == generation g−1 train manifest `outputs.model_avg` |
  | collect of generation 15 (K's) | K14's `model.pt` | `inputs.checkpoint` == K14's `outputs.model` |
  | training of generation g | generation g−1's raw `model.pt` | train manifest `inputs.init_checkpoint` and `inputs.prev_trainer_checkpoint` == generation g−1 `outputs.model` |
  | step match g vs g−1 (100 sims) | g's `model_avg.pt` vs g−1's playing net (K14's `model.pt` for g = 15) | the match record's `candidate_sha256` / `reference_sha256` |
  | average-vs-raw match g (100 sims) | g's `model_avg.pt` vs g's `model.pt` | the same two fields |
  | generation-16 anchored matches | S16's `model_avg.pt` vs K11 (256 sims) and vs generation 1 (100 sims) | the same |
  | cross-arm matches | S19's `model_avg.pt` vs K's `model.pt` | the same; the driver also checks each candidate sha |

  At arm S's pin the loop resolves the playing file from the sealed record, not from current flags. Its lineage check
  also refuses a sealed collect or arena that consumed the other file, and a train stage that restored the average.
  The launcher copy resolves the same file for its own matches, and for every generation without an average it gives
  exactly the path the original launcher used.
- **Launch condition**: all of these hold, and the coordinator decides when (for example after stopping the
  extension at a sealed generation). There is no chain script: the coordinator runs `prepare_run_S.sh` and
  `run_S.sh` by hand.
  - the averaging PR is merged;
  - this record is merged;
  - arm S's pin is built and filled in (rebuilt if #1849 changed before merging);
  - the averaging mode is decided by the rule in Design and written as `S_AVG_MODE`;
  - the launch gate passes for that mode (Launch gate);
  - no stage or driver of another run is running. `check_S_ready.sh` checks this, and `run_S.sh` refuses before
    every stage otherwise.

## Launch gate — the real-code GPU check (registered; blocks the launch)

The mode rule is decided on two averages built offline from 25-update snapshots. Arm S runs neither: it averages every
update from update 1 (and the ema mode is zero-initialised and bias-corrected). The first net S plays is therefore
generation 15's `model_avg.pt` from new code, which nothing banked from the screen has measured. Before launch:

- **The check.** Shadow cells `run_K_stab/wavg_tail` and `run_K_stab/wavg_ema996` each re-train K's generation 15 at
  arm S's pin, with that mode's flags. Each cell's `model_avg.pt` then plays 400 games at 100 sims against K15's
  update-125 snapshot, with the screen's openings, seed and search.
- **The decision**, for the decided mode, by `check_S_gate.py` (bank, CPU-only torch):
  - **BLOCK** if the match's UB95 < 0. The every-update average would then be resolved weaker than a raw mid-phase
    snapshot, so "the average is the stronger net" would not hold for what S would play.
  - **BLOCK** if averaging was not read-only or was not recorded as registered. That is, if any of these fails:
    - the re-trained raw `model.pt` is tensor-equal to K15's final;
    - the train record shows mode = the decided mode, points = updates, first update 1, last update = updates;
    - for ema, it also shows decay 0.996, `initialised_from: zero_bias_corrected` and `start_share` 0 (merged
      semantics);
    - the match played this cell's `model_avg` against K15's snapshot (by recorded sha);
    - the cell's code was a clean tree, and its pin (the train manifest's `git` record) is **the pin the launcher
      will use**.
  - **Proceed otherwise**, and write the reading into the launch note.
- **If both modes run and only the other mode passes**, that mode is used. The launch note says that the direct-match
  rule was overridden, and why.
- **Enforcement.** The checker writes `S_gate/<mode>.json`, including the cell's code pin. `check_S_ready.sh`, run
  before every stage of `run_S.sh`, requires that file to say PASS for the decided mode, to come from the launcher's
  pin, and to describe a train manifest and match results that are unchanged since it was written.
- **Reading at the pre-merge pin `e3a60b112`** (cells `wavg_tail`, `wavg_ema996`; kept in the bank as
  `S_gate/old_pin_e3a60b112/`). Both modes passed, and the raw `model.pt` was tensor-equal to K15's final
  (278 tensors) in both:
  - tail: +83.2 [+48.9, +119.2];
  - ema (pre-review phase-start initialisation): +81.4 [+47.8, +116.5].
- **Re-run at the merged pin before launch.** #1849's review round changed the code. The reviewer showed that tail's
  output is identical by content between `029671343` and `5005e0008` (13 output files), but the gate is bound to the
  code that will run. So the tail cell is re-run at the merged pin (cell `run_K_stab/wavg_tail2`) on the GPU after
  arm V finishes, and checked with `check_S_gate.py tail`. The old-pin result is refused by `check_S_ready.sh`,
  because its pin does not match. That was tested on the real old cell, and a result whose pin matches was accepted.
- **The checker was tested on surrogate cells built from banked files** (bank `dryrun_S_gate/`). The surrogate raw
  net was the bit-identical generation-15 shadow, and its average was the screened 13-point average (+78.6). Results:

  | Surrogate case | Result |
  |---|---|
  | tail | PASS (278 tensors equal) |
  | ema | PASS |
  | a `null` upper bound | PASS (read as +∞) |
  | raw net replaced by the fresh-state re-train | BLOCK (237 tensors differ) |
  | UB95 −5 | BLOCK |
  | ema expected but tail recorded | BLOCK |
  | readiness check: missing result, a BLOCK result, or results edited after the gate | NOT READY |

## Code — the one place the flags are written

- **Averaging PR**: #1849 (`feat/simple-rl-weight-average`), **merged** as `70ae7bc29` at head `5005e0008`. Its
  review round changed `weight_average.py`, `learn.py` and one help string in `scripts/simple_rl_loop.py`: ema is now
  zero-initialised and bias-corrected, and tail's output is unchanged. The pin was rebuilt from the merged code.
- **Flags arm S passes** (`launch_scratch_S.sh`, ARM=S: `S_AVG_MODE` selects one line of `WAVG_FLAGS`):
  - `tail`: `--weight-average tail --weight-average-tail-start 0`. The average runs from update
    max(1, ceil(0 × planned)) = 1 to the last update, final included, uniform, and starts again each phase.
  - `ema` (not used; the mode is tail): `--weight-average ema --weight-average-decay 0.996`. m ← d·m + (1 − d)·w after
    every update, from m = 0. The published average is m / (1 − dⁿ). A phase continues from the previous phase's sealed
    `weight_average_state.pt` when that phase ran ema (its sha256 is checked). The record reads
    `initialised_from: zero_bias_corrected | carried_state` and `start_share: 0`.

  Pinned settings keys: `weight_average`, `weight_average_tail_start` and `weight_average_decay`. A knob the chosen
  mode would ignore is refused, for example a decay with `tail`. The playing net is `train/model_avg.pt`, resolved
  from the sealed train manifest (`weight_average.playing_output`), never from the current flags.
- **Pin `5bc99931fbc702118717370b4ff37294cd7db05e`** (merged code): a local commit, never pushed, on a new detached
  worktree. It is arm V's pin `c39ae7857` (arm K's `7617972af` plus #1842's code) plus #1849's non-test, non-doc code
  as merged. That code is main's merge diff `70ae7bc29^1..70ae7bc29` over the four averaging files; for those files
  this equals `8b899af3a..70ae7bc29`.
  - The PR branch range `8b899af3a..5005e0008` also contains main's #1850 (`uci/`, `position.py`), which is not part
    of #1849 and is not applied.
  - `chess_anti_engine/simple_rl`, `train`, `model`, `uci/model_loader.py` and `scripts/simple_rl_loop.py` are
    identical at `c39ae7857` and `8b899af3a`, so the patch applies exactly.
  - All four changed files are byte-identical to main `70ae7bc29`. `check_S_ready.sh` re-checks that before every
    stage. `lineage.py` is unchanged from the pre-merge pin.
  - `git diff --numstat c39ae7857 5bc99931f`:

    | File | Added | Removed |
    |---|---|---|
    | `chess_anti_engine/simple_rl/learn.py` | 158 | 14 |
    | `chess_anti_engine/simple_rl/lineage.py` | 48 | 0 |
    | `chess_anti_engine/simple_rl/weight_average.py` (new) | 406 | 0 |
    | `scripts/simple_rl_loop.py` | 55 | 11 |

  - The pre-merge pin `e3a60b112` (#1849 at `029671343`) stays untouched; the gate cells ran there.

  - Collection, search, trainer and arena code are byte-identical to arm K's.
  - The C extensions were rebuilt there from identical sources.
- **Off-path identity at the merged pin** (CPU smoke, torch never imported, arm K's files read only; same results as
  at the pre-merge pin):
  - K's exact generation-15 argv against a copy of K's `run_config.json` is not a settings change; the flags parse as
    `off` / 0.0 / 0.99.
  - The phase-15 `snapshot_resume_key` is identical at `c39ae7857` and at the pin (`d502f14a…`), and an explicit
    `--weight-average off` gives the same key.
  - `playing_output(run_K, 14)` is K14's `model.pt`.
  - Each mode's flags are refused without `--allow-config-change`. With it, they are recorded as exactly
    `weight_average` off → tail, or `weight_average` off → ema plus `weight_average_decay` 0.99 → 0.996. They reach
    `TrainSettings` as passed.

## Deciding yardsticks (exact commands; 400 games each, the loop's paired openings, seed and search)

Bank directory as the working directory. `launch_scratch_S.sh xmatch` plays each side's playing net: S's
`model_avg.pt`, K's `model.pt`.

```bash
# (1) S19 - K19 at 100 and 256 sims
env -u ARM XA=S XB=K XGEN=19 XCS=1.0 ./launch_scratch_S.sh xmatch                         # run_x_S_K/xmatch_g0019_vs_g19.txt
env -u ARM XA=S XB=K XGEN=19 XCS=1.0 XSIMS=256 ./launch_scratch_S.sh xmatch               # run_x_S_K/xmatch_g0019_vs_g19_s256.txt
# (2) progress beyond the common ancestor K14 (the pre-collapse best), 256 sims
env -u ARM XA=S XB=K XGEN=19 XGEN_B=14 XCS=1.0 XSIMS=256 ./launch_scratch_S.sh xmatch     # run_x_S_K/xmatch_g0019_vs_g14_s256.txt
env -u ARM XA=K XB=K XGEN=19 XGEN_B=14 XCS=1.0 XSIMS=256 ./launch_scratch_S.sh xmatch     # run_x_K_K/xmatch_g0019_vs_g14_s256.txt
```

Each runs `scripts/arena_standard.py` at arm K's pin `7617972af` with:
- `--mode matched_sims --search-shape training --sims <100|256> --games 400`;
- openings: `--openings <openings>/eval.pgn --opening-plies <eval_max_plies> --max-plies 600 --on-max-plies draw`;
- `--draw-rule threefold --temperature 0.1`;
- search on both seats: `c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold`;
- `--no-gumbel-noise --compile off --syzygy <production pair> --seed 2026120602`.

The reading is the first line of each text file, from the banked final `results.jsonl`. Its trailing "WINNER" line
is a reused label and means nothing here.

(3) and (4), played inside the loop (`ARM=S launch_scratch_S.sh loop`): for g = 15 … 19, S's average vs S's raw
final (`run_S/arenas/g00gg_avg_vs_raw_s100`), and S's step, average vs the previous playing net
(`g00gg_vs_prev_s100`). They are reported, not ruled on.

## Pre-committed rule

- **SUCCESS**: S19 − K19 LB95 > 0 at **100 AND 256 sims**, **AND** S19 − K14 LB95 > 0 at 256 sims.
- **HARM**: S19 − K19 UB95 < 0 at **either** sim count.
- **NOT RESOLVED**: anything else.
- **INVALID** (no verdict): any generation 15–19 whose records do not show ALL of the following (the driver checks
  them after each generation and stops otherwise):
  - settings `weight_average` equal to the decided mode: (tail, tail start 0, decay 0.99 default) or (ema, tail start
    0, decay 0.996);
  - `model_avg.pt` sealed;
  - the average's record shows every update 1 … `updates` (mode as decided, points = updates, first update 1, last
    update = updates), and its sha equals the sealed `model_avg`;
  - for ema only: decay 0.996 and `start_share` 0 recorded, and `weight_average_state.pt` sealed. Generation 15 is
    `initialised_from: zero_bias_corrected`, with no carried input. Each later generation is
    `initialised_from: carried_state`, from the state whose sha256 equals generation g−1's sealed
    `weight_average_state`;
  - the train stage restored generation g−1's raw `model.pt`;
  - the collect played generation g−1's playing net;
  - the step match and the average-vs-raw match played the files in the table above, by their recorded shas.

  The cross-arm matches must also have S19's `model_avg` sha as candidate.

A HARM or NOT RESOLVED reading is a reading of "the average plays while the collapsed raw weights train on" (S16's
raw training starts from K15's collapsed weights). It does not show that averaging does not help, and it says nothing
about training from the average.

**If K19 is not sealed** (the control re-run above did not happen or failed), the registered rule cannot be read. Arm S's verdict is then "unread
(control missing)". The reads that remain valid, reported only:
- S19 − K14 at 256 sims (the driver plays it first, without K19);
- S's steps 15–19;
- S's average-vs-raw matches;
- K19 − K14 is unavailable.

If K stopped at a sealed generation G (15 ≤ G < 19), an S_G − K_G match may be played and reported, outside this
rule.

## Mechanism readings (reported, not ruled on)

- (3) S's average minus its raw final at each generation 15–19, averaged(g) vs raw(g)
  (`g00gg_avg_vs_raw_s100`): is the average the stronger net every time?
- (4) S's step at each generation, averaged(g) vs averaged(g−1) (`g00gg_vs_prev_s100`, the loop's step match).
  Step 16 is the follow-up trigger in Confounds.
- Number of S steps 15–19 with UB95 < 0, beside K's (K: step 15, so far).
- Held-out value NLL and policy CE of the raw and averaged nets each phase (both are in the train record).
- KL(target ‖ prior) and target entropy of the games S's average generates, beside K's (readout columns).
- The off-policy distance, raw-to-average L2 per phase (in the train record), beside the raw weights' norm.
- S16 vs K11 at 256 sims (the loop's anchored match), beside K16 vs K11 +46.3 [+11.8, +81.8].

## Recovery

- Arm S writes only `run_S/`, `run_x_S_K/`, `run_x_K_K/` and bank logs (`arms.log` lines, `launch_S.out`,
  `launch_xS.out`, `arms_S.pid`). It only reads `run_K/`.
- `run_S/loop/STOP` drains a collect and stops at the next stage boundary; `STOP_ALL` stops the driver between
  stages.
- Resume = rerun `run_S.sh`: sealed stages and finished matches are skipped.
- `prepare_run_S.sh` refuses when `run_S` exists, and the launcher refuses an arm S loop in a `run_S` it did not
  build.
- Rollback = delete `run_S/`, `run_x_S_K/`, `run_x_K_K/` (owner).

## Cost

From arm K's measured stage times (`run_K/timeline.txt`, generations 12–17):
- collect + train: 18.2–26.9 minutes per generation (training alone about 0.8 minutes);
- a 100-sim match: 4.2–5.1 minutes;
- a 256-sim match: about 9.4 minutes (generation 16's anchored match).

Arm S:

| Stage | GPU time |
|---|---|
| generation 15's training | ≈ 3 min |
| generations 16–19 | ≈ 4 × 22 min |
| two 100-sim matches per generation | ≈ 50 min |
| the generation-16 anchored matches | ≈ 13 min |
| four cross-arm matches | ≈ 35 min |
| **total** | **≈ 3.2 GPU-h** (≈ 3.5 h of wall time with gate waits) |

Plus, outside arm S:
- the control's K19, ≈ 30 min (rest of the collect, training, step match), by re-running arm K's launcher with
  `MAX_GEN=19`;
- the launch gate's two shadow cells, ≈ 5 min each.

## Confounds

- **The main risk to S: S changes who plays the games, not where the raw weights start.** S's raw weights keep
  training from K15's collapsed raw net. On K's own trajectory, the phase trained from the collapsed raw weights went
  backwards relative to the averaged trajectory: generation 15's average beat K16's raw final by +213.6, generation
  16's own average by only +157.7, ≈ 56 below. S's games come from the average, which may or may not be enough.
  **Follow-up trigger:** if S's generation-16 average does not beat its generation-15 average (S's step-16 match,
  `g0016_vs_prev_s100`, LB95 ≤ 0), the follow-up is an arm that **trains from the average**. That design is not tested
  here.

- **Arm S keeps K's rate and K's value settings.** The raw net can still swing inside each phase. The later
  single-phase cells show that a lower rate (Muon / Aurora at 3e-4: +60.5 / +64.1) may do the same job as averaging.
  So may gentler value training alone: with the value head's step scaled × 0.05 and the loss weight unchanged, the
  RAW generation-15 final does not collapse (+9.6 [−22.0, +41.2], against −256.2 for the live recipe). The collapse itself is in the value function. A SUCCESS therefore shows that playing
  the average helps **this** recipe, not that averaging is the needed fix. The owner's stated priority (2026-12-07)
  is that value-loss weight and value-head rate matter more than batch size, so a value-settings arm is the likely next
  arm.
- **Collection speed after the reboot.** The traced collection cells after the reboot all ran in the parallel regime
  (38–40 k evaluations/s, with and without graph prewarm). S's collects and the rest of K19's may therefore run about
  3× faster than K's earlier generations. This is a timing difference only, not a data difference.
- **The control's K19 was collected after the reboot**, resumed from a partial collect (`timing_independent: false`,
  `procs_game_resumed` listed), unlike K12–K18. The games are the same plan's games, with none dropped. Only shard order
  and batched floating point differ.

- **Generation 15 is not the test.** K's phase 15 is deterministic, so S's generation 15 trains on the same rows to the
  same raw net. Its average is not the screened +78.6 net: the screen used 13 snapshots from update 25, while arm S
  averages every update from 1. The hypothesis, that games from the average
  help, is tested only by generations 16–19, which S generates itself.
- **One arm each.** K's single generations swing by hundreds of Elo (step 15 −257.6, step 16 +187.4). One S run cannot
  separate the effect from seed luck. A second seed of each arm is the follow-up if S looks better.
- **K19 may be a depressed or a lucky control.** K collapsed once already. That is why the rule also requires
  S19 − K14 > 0, and why K19 − K14 is played.
- **Off-policy games.** The average plays, but the raw net trains, so the games come from a different net than the
  weights being trained. The distance is the raw-to-average L2, recorded each phase.
- **S's raw weights start from K's collapsed K15.** Averaging does not repair them. A failure of S does not show that
  training from the average would fail.
- **Side jobs** (screens, matches) in K's stage gaps change K's timing, not its data.
- **Copied stages are not re-verified by the loop's lineage check** (their manifests record arm K's paths).
  `prepare_run_S.sh` replaces that check:
  - it re-hashes all 94 copied outputs of 30 stages against their seals;
  - it checks that generation 15's collect was played by K14 at K's pin;
  - it checks that `run_config.json` holds exactly K's one change.

  A read-only run against `run_K` passed.
- **New code.** The averaging change is new. The validity checks read every file choice from the consumers' own
  records each generation, and the first generation fails loudly if a file is wrong.

## Launch note

Not launched. **Averaging mode: tail.** It was decided 2026-12-08 by the registered rule, from
`snaps16_ema09_carried vs g16uniform` = +20.9 [−10.5, +52.6]. The point favours the carried exponential, but LB95 is
not above 0.

**Launch gate.** At the pre-merge pin `e3a60b112`, tail read +83.2 [+48.9, +119.2] and ema +81.4 [+47.8, +116.5],
both PASS with the raw net tensor-equal to K15's final. It is re-run at the merged pin `5bc99931f` (cell `wavg_tail2`)
before launch, and that reading goes here. **Re-run at the pin (2026-12-08 02:01:41–02:06:01): PASS, +83.2
[+48.9, +119.2]** (`S_gate/tail.json`). Its 278 raw tensors equal K15's final, and its `model_avg.pt` (sha256
`0222c485…`) is byte-identical to the pre-merge pin's. Arm S's own generation-15 average has the same sha256.

**Context: arm V launched** at 2026-12-08 00:46 and was running when this was written; S launches after it.
- V's pre-launch screen re-trained generation 15, each cell against K15's update-125 snapshot:
  - V's settings: +63.2 [+29.2, +98.5];
  - loss weight 0.25 alone: +65.9 [+32.2, +100.9];
  - head rate × 0.25 alone: +18.3 [−14.2, +51.0];
  - also landed: both at 0.10 +46.3 [+12.0, +81.5]; loss weight 0.10 alone +20.9 [−12.2, +54.3]; head rate × 0.10
    alone +5.2 [−27.3, +37.8].
- V's steps 12–16: +106.6, +42.8, −51.6, +57.9, −21.7 [−54.8, +10.9]. K's steps 12–16: +77.7, −36.6, +88.7, −257.6,
  +187.4.
- V's deciding matches had not landed. Bank files: `launch_scratch_S.sh` (copy of `launch_scratch.sh`, sha256 `cd65443d…`, which is unchanged),
`prepare_run_S.sh`, `run_S.sh`, `check_S_ready.sh`, `check_S_gate.py`.

## Verdict (2026-12-08): arm S — **SUCCESS** by the registered rule

Read from the bank `rl-scratch-gumbel-20261206`:
- `arms.log` (driver lines);
- `run_x_S_K/arenas/*/results.jsonl` and `run_x_K_K/arenas/*/results.jsonl` (the deciding matches);
- `run_S/arenas/g00GG_*/results.jsonl` (steps and average-vs-raw);
- `run_S/loop/gen_NNNN/{collect,train}/manifest.json`, `run_S/readout.json`, `run_S/timeline.txt`, `run_K/timeline.txt`;
- `S_gate/tail.json`, `run_K/loop/gen_0019/collect/manifest.json` and `run_K/quarantine/README.txt`.

Every match below was re-read from its `results.jsonl`:
- 400 of 400 games;
- seed 2026120602;
- candidate and reference sha256 checked against the sealed train manifests (S's playing net is its `model_avg.pt`;
  K's is its `model.pt`);
- a `DONE` marker present.

Times are local (UTC−5). Elo values are quoted as each arena printed them (rounded from the unrounded estimate);
`results.jsonl` stores two decimals, so a stored x.x5 can print either way (e.g. step 17 is stored −6.95 and printed
−6.9).

### Rule and verdict

| Clause | Reading (candidate minus reference; 400 games, c_scale 1.0 on both seats) | Result |
|---|---|---|
| S19 − K19 at 100 sims, LB95 > 0 | **+199.1 [+163.4, +238.9]** | pass |
| S19 − K19 at 256 sims, LB95 > 0 | **+170.6 [+133.4, +211.7]** | pass |
| S19 − K14 at 256 sims, LB95 > 0 | **+170.6 [+133.9, +211.2]** | pass |
| HARM: S19 − K19 UB95 < 0 at either | — | not triggered |
| reported: K19 − K14 at 256 sims | −53.4 [−86.5, −21.2] | — |

`arms.log` 04:47:15: "arm S rule (mechanical: S19 - K19 at 100 and 256 sims, S19 - K14 at 256): SUCCESS". In all three
S19 matches the candidate sha256 is S19's sealed `model_avg.pt` (`d17c1e4e…`).

**Verdict: SUCCESS.** Read narrowly, it says: for this recipe (K's rate and K's value settings, raw weights training on
from K15's collapsed net), letting the phase's weight average generate the games and play the matches gave a stronger
generation-19 playing net than arm K's raw net. It also beat the pre-collapse common ancestor K14.

**Validity** (the driver's check after every generation, `arms.log` 04:29:31, "arm S validity through generation 19"):
all five generations ok.

| Gen | updates = average points | first / last update | raw-to-average L2 | raw-weight L2 norm |
|---|---|---|---|---|
| 15 | 319 | 1 / 319 | 32.86 | 277.0 |
| 16 | 313 | 1 / 313 | 32.32 | 283.4 |
| 17 | 312 | 1 / 312 | 32.40 | 289.6 |
| 18 | 313 | 1 / 313 | 32.62 | 295.6 |
| 19 | 313 | 1 / 313 | 32.55 | 301.6 |

Each generation's checks passed:
- mode tail, tail start 0;
- `model_avg.pt` sealed, and the average record's sha equals it;
- the train stage restored generation g−1's raw `model.pt` (initial and trainer checkpoint);
- the collect played generation g−1's playing net (generation 15's collect is K's, played by K14);
- the step and average-vs-raw matches played the recorded files.

Every train manifest of generations 15–19 and every collect manifest of 16–19 records git `5bc99931f`, `dirty:
false`. Generation 15's collect is K's (`7617972af`). Every collect reads `timing_independent: true`. The off-policy
distance stayed at 11–12 % of the raw weights' norm. The norm grew 9 % over five phases.

### Strength trajectory (the loop's own matches, 400 games, 100 sims unless stated)

| Gen | step: avg(g) vs playing(g−1) | avg(g) vs raw(g) | KL(target ‖ prior) | target H | prior H | draw | collect s |
|---|---|---|---|---|---|---|---|
| 15 | +169.5 [+133.3, +209.5] (vs K14) | +320.8 [+277.9, +373.3] | 1.84 (K's games) | 0.22 | 2.04 | 0.075 | (K's) |
| 16 | +42.8 [+9.8, +76.6] | +254.7 [+217.5, +297.8] | 1.63 | 0.22 | 1.93 | 0.096 | 366 |
| 17 | −6.9 [−39.7, +25.6] | +133.9 [+99.1, +171.5] | 1.61 | 0.23 | 1.81 | 0.101 | 380 |
| 18 | −27.9 [−60.4, +4.2] | +130.9 [+97.9, +166.4] | 1.62 | 0.23 | 1.72 | 0.086 | 353 |
| 19 | +21.7 [−11.0, +54.9] | +150.3 [+114.9, +189.0] | 1.62 | 0.23 | 1.72 | 0.084 | 359 |

For comparison, K's steps 15–19 were −257.6, +187.4, −26.1, −1.7, +75.0 [+40.4, +111.0]. K's games over generations
16–19 had KL(target ‖ prior) 1.79–1.99 and target entropy 0.30–0.32.

- **S16 − K11 at 256 sims** (the loop's anchored match): **+261.9 [+220.6, +310.8]**. The same match for K16 read +46.3
  [+11.8, +81.8], and for arm V's V16 +278.6 [+235.0, +330.9].
- S16 vs generation 1 at 100 sims: +969.7 (saturated).
- Steps with UB95 < 0 (`arms.log` "arm S stability"): S none in 15–19; K one (step 15).
- The average was the stronger net every generation: average − raw was +131 to +321, every LB95 above +97.

**Generation 15 is not the test** (Confounds): S15's raw net is K15's, tensor-equal. Its step +169.5 is the average of
K's collapsed phase against K14, the same reading as the launch gate, measured at the step.

### Launch note and control

- **Launched** 2026-12-08 02:49:28 by the coordinator. `prepare_run_S.sh` built `run_S` from `run_K` at 02:49:27, then
  `run_S.sh` drove generations 15–19.
- Mode **tail**, decided before launch by the registered direct match (Launch note above). Launch gate **PASS** at the
  pin `5bc99931f`: +83.2 [+48.9, +119.2].
- Arm S's generations finished at 04:09:02. The driver then played S19 − K14 at 256 sims (04:09:43–04:16:26). It logged
  that K19 was not sealed and the rule could not yet be read (04:16:26).
- **The control, K19.** The resume of K19's hang-damaged partial collect, which this record anticipated, was tried at
  02:43 and failed: it read a zero-length shard file left by the hang and sealed nothing (`run_K/quarantine/README.txt`).
  - The partial collect was moved unchanged to `run_K/quarantine/gen_0019_hang_20261207/`.
  - K19 was then **collected whole** from K18 with the same launcher, seed and settings (04:17:28–04:25:31; step match
    to 04:28:55).
  - So K19's collect manifest is that of an ordinary uninterrupted collect: **`timing_independent: true`,
    `procs_game_resumed: {}`**, as in K12–K18, not the `false` / listed values anticipated above.
  - Its collect checkpoint sha256 equals K18's `model.pt` (`b84df079…`).
  - K19's games were collected after the reboot, in the parallel collection regime (377 s against K's earlier
    977–1,222 s); timing only.
- The driver's second pass (04:29:15–04:47:15) skipped every sealed stage and played the three K19 matches. It logged
  the rule.

### GPU time

| Item | Window | Time |
|---|---|---|
| launch gate (`wavg_tail2` retrain + match) | 02:01:41–02:06:01 | 0.07 h |
| arm S, generations 15–19 with their loop matches | 02:50:10–04:09:02 | 1.31 h |
| S19 − K14 at 256 | 04:09:43–04:16:26 | 0.11 h |
| the control K19 (collect, training, step match) | 04:17:28–04:28:55 | 0.19 h |
| S19 − K19 at 100 and 256, K19 − K14 at 256 | 04:30:13–04:47:15 | 0.28 h |
| **total** | | **1.96 GPU-h** |

The registered estimate was ≈ 3.2 GPU-h for arm S plus ≈ 0.7 h for the control and the gate. The difference is
collection: S's collects ran in the post-reboot parallel regime (353–380 s against the ≈ 1,000 s the estimate used).
No side job delayed arm S. Between stages the launcher's usual 40–41 s gaps are all that appear in
`run_S/timeline.txt`.

### Mechanism (reported, not ruled on)

**Fixed board set.** All readings below use one fixed set: `analysis_collapse_g15/held_g15.npz`.
- What it is: arm K's generation-15 held-out rows (the loop's 5 % game-id split), 4,309 rows from 193 games, 1,349 of
  them with ≥ 23 pieces. These are the rows behind arm V's alarm table, so the K and V rows below repeat those numbers.
- No net here trained on these rows. Every split is by game id, and these games' held-out rows never enter any window.
- Each net is evaluated on CPU.
- Errors are clustered by game (ratio estimator of a row mean, G/(G−1) factor). Contrasts are paired on the same rows.
- Cross-check: S15avg's value NLL 0.5867 and policy CE 1.9672 equal the loop's own `heldout_average` for generation 15,
  which is the same set. K15's values equal its `heldout_after`.
- Banked in `analysis_arm_s_mech/` (with `SHA256SUMS`): the scripts `mech_S.py` (per-net arrays) and `contrast_S.py`
  (clustered contrasts); `Smech/` with the per-row arrays, summary, contrasts and log for K11, K15–K19 and S15–S19 raw
  and average; `Smech_V/` with the same for K14 and V12–V16. The banked files' sha256 equal the author's working
  copies.

Outcome mean (1 − y, side to move) on these rows: +0.034 on all rows, +0.007 on ≥ 23 pieces.

**(i) The alarm statistic.** "Q" is mean side-to-move P(W) − P(L). "CW" is the confident-wrong share: max WDL
probability ≥ 0.75 and the argmax is not the outcome. Clustered SEs are in parentheses.

| Net | Q, ≥ 23 pieces | Q, all | CW, all | CW, ≥ 23 | value NLL | policy CE |
|---|---|---|---|---|---|---|
| K11 (anchor) | +0.041 (0.009) | +0.053 | 4.18 % | 0.82 % | 0.613 | 2.151 |
| K14 (S's fork point) | −0.071 (0.009) | −0.032 | 2.46 % | 0.44 % | 0.616 | 2.037 |
| K15 = S15 raw | **−0.299 (0.010)** | −0.159 | 7.10 % | 7.86 % | 0.635 | 2.015 |
| K16 | +0.124 (0.013) | +0.085 | 4.90 % | 2.82 % | 0.618 | 2.009 |
| K17 | −0.098 (0.014) | −0.050 | 5.15 % | 3.04 % | 0.632 | 2.042 |
| K18 | −0.110 (0.015) | −0.064 | 6.34 % | 5.71 % | 0.612 | 2.069 |
| K19 | **+0.154 (0.014)** | +0.083 | 6.52 % | **8.23 %** | 0.622 | 2.071 |
| S15 average | +0.005 (0.009) | +0.014 | 2.92 % | 0.89 % | **0.587** | 1.967 |
| S16 raw | −0.114 (0.009) | −0.103 | 4.87 % | 2.97 % | 0.626 | 1.993 |
| S16 average | +0.020 (0.008) | +0.023 | 3.23 % | 1.19 % | 0.589 | 1.953 |
| S17 raw | −0.052 (0.013) | +0.005 | 4.34 % | 3.11 % | 0.623 | 2.019 |
| S17 average | +0.021 (0.009) | +0.026 | 3.81 % | 2.15 % | 0.603 | 1.983 |
| S18 raw | −0.093 (0.011) | −0.062 | 4.71 % | 2.00 % | 0.619 | 2.040 |
| S18 average | +0.020 (0.009) | +0.028 | 3.64 % | 1.48 % | 0.592 | 1.996 |
| S19 raw | −0.138 (0.013) | −0.076 | 6.08 % | 6.23 % | 0.625 | 2.054 |
| S19 average | +0.033 (0.010) | +0.032 | 4.18 % | 2.74 % | 0.589 | 2.023 |
| V12 | +0.011 (0.009) | +0.038 | 3.46 % | 0.82 % | 0.608 | 2.127 |
| V13 | −0.014 (0.008) | +0.020 | 2.58 % | 0.74 % | 0.600 | 2.131 |
| V14 | −0.028 (0.008) | −0.017 | 2.97 % | 0.89 % | 0.612 | 2.137 |
| V15 | −0.014 (0.009) | −0.020 | 3.39 % | 1.26 % | 0.609 | 2.091 |
| V16 | −0.108 (0.009) | −0.053 | 3.55 % | 1.41 % | 0.598 | 2.101 |

Paired contrasts on ≥ 23-piece Q, mean (z):

| Contrast | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|
| S average − S raw | +0.304 (54.3) | +0.134 (24.6) | +0.073 (10.1) | +0.112 (18.9) | +0.171 (20.0) |
| S average − K11 (anchor) | −0.036 (−5.2) | −0.022 (−2.9) | −0.021 (−2.5) | −0.022 (−2.5) | −0.008 (−0.9) |
| S average − K(g) | +0.304 (54.3) | −0.104 (−11.2) | +0.118 (10.0) | +0.129 (11.1) | −0.120 (−9.8) |
| S average(g) − S average(g−1) | — | +0.015 (3.5) | +0.001 (0.2) | −0.001 (−0.2) | +0.014 (2.9) |

- **The average sits near the anchor while the raw net swings.**
  - S's average reads +0.005 to +0.033 on ≥ 23 pieces in every generation: within 0.04 of K11 and of the outcome
    mean. From one generation to the next it moved by at most 0.015.
  - S's raw net is on the pessimistic side every generation (−0.299, −0.114, −0.052, −0.093, −0.138).
  - K swung through both signs (−0.299, +0.124, −0.098, −0.110, +0.154). V stayed within 0.04 of zero for V12–V15,
    then V16 −0.108.
  - The average beat its own raw net on Q by 10–54 clustered SEs every generation.
- **After generation 16**:
  - The average's Q stayed put (step changes +0.001, −0.001, +0.014).
  - Its confident-wrong share crept up: all rows 3.2 % → 4.2 %, S19 average − S16 average +0.95 pp (z 3.3); ≥ 23
    pieces 1.2 % → 2.7 % (z 3.5).
  - The raw net drifted back toward pessimism after its closest approach at 17 (−0.052 → −0.093 → −0.138; S19 − S16
    raw −0.024, z −2.1).
  - Its confident-wrong share on ≥ 23 pieces rose to 6.2 %, near K15's 7.9 %.
  - **K19 shows the collapse signature in the optimistic direction**: Q +0.154, CW on ≥ 23 pieces 8.2 %. That is the
    highest of any net here, and it sits beside K19 − K14 = −53.4 at 256 sims.
  - S16 average − V16: Q +0.128 (z 20.6), value NLL −0.009 (z −1.2, not resolved).

**(ii) Why the average − raw Elo gap halved after generation 16** (+320.8, +254.7 → +133.9, +130.9, +150.3).
Decomposition on the same fixed rows, as raw(g), average(g) and average − raw, mean (z):

| Gen | value NLL raw / avg / avg − raw | policy CE raw / avg / avg − raw | Q ≥ 23 avg − raw | Elo avg − raw |
|---|---|---|---|---|
| 15 | 0.635 / 0.587 / −0.048 (−4.4) | 2.015 / 1.967 / −0.048 (−8.9) | +0.304 | +320.8 |
| 16 | 0.626 / 0.589 / −0.037 (−4.6) | 1.993 / 1.953 / −0.040 (−6.8) | +0.134 | +254.7 |
| 17 | 0.623 / 0.603 / **−0.020 (−3.4)** | 2.019 / 1.983 / −0.035 (−5.5) | **+0.073** | +133.9 |
| 18 | 0.619 / 0.592 / −0.028 (−4.1) | 2.040 / 1.996 / −0.045 (−6.9) | +0.112 | +130.9 |
| 19 | 0.625 / 0.589 / −0.037 (−5.1) | 2.054 / 2.023 / −0.031 (−5.3) | +0.171 | +150.3 |

The loop's own records (each generation's held-out games, a different set every generation) agree. The average's
value NLL gain over raw was −0.048, −0.035, −0.019, −0.027, −0.051, smallest at 17.

- **Generation 17 fits "the raw net overshot less, and the average was a little worse".** The raw net's Q was closest
  to the outcome (−0.052), so the average had less to correct (Q gap +0.073, NLL gap −0.020, both the smallest). S17's
  average was also worse than S16's on value NLL (+0.014, z 2.8) and policy CE (+0.030, z 5.5).
- **Generations 18–19 do not fit either story cleanly.** The raw net's value error grew back (Q gap +0.112, +0.171; NLL
  gap −0.028, −0.037, close to generation 16's −0.037). The average's value NLL returned to its generation-15/16 level
  (0.592, 0.589). Yet the Elo gap stayed near +131 to +150 instead of returning to +255.
- What does change monotonically after 16 is **policy CE, for both nets**: average 1.953 → 2.023 (S19 − S16 average
  +0.070, z 7.8), raw 1.993 → 2.054 (z 5.7).
  - These targets come from K14's searches of K's generation-15 games. As S's play moves away from those games, a rising
    CE may be distribution shift rather than a worse policy.
  - This fixed set cannot separate the two. It also cannot measure play: the Elo gap is the playing comparison, and the
    board-set statistics only describe the value and policy heads on old boards.
- Shown: the halving is not "the average got worse". Its value NLL is flat across 15–19 apart from generation 17.
  "Raw overshooting less" explains generation 17 but not 18–19. The rest is not explained by this decomposition.

**(iii) The plateau.**
- After +169.5 and +42.8, S's steps 17–19 sum to −13.1 (−6.9, −27.9, +21.7). Each step is about ±33 and none is
  resolved from zero.
- Shown: S's average did not measurably gain over its predecessor at 100 sims in each of generations 17–19.
- Not shown: that it plateaued, or that it declined.
  - Three unresolved steps cannot distinguish a small steady gain from flat.
  - S19 − K14 at 256 (+170.6) and S16 − K11 at 256 (+261.9) are against different references (K14 and K11, which
    differ by K's own steps 12–14), so their difference is not a decline measurement.
  - On the fixed board set, S19's average and S16's average have the same value NLL (−0.001, z −0.1). The S19 average
    has a higher confident-wrong share and policy CE (above).
- **A direct S19 − S16 reading (both averages, 100 and 256 sims) is needed** to say whether generations 17–19 added
  anything. It is **queued as a reported-only reading** on the GPU after arm VA. Beside it, V19 vs S19 at 100 and 256
  sims compares the two fixes at the same generation. Results will land in `run_x_S_S/` and `run_x_V_S/` and in
  `arms.log` lines starting "reported-only xmatch". Neither enters any rule, and an addendum will report them here.

**(iv) The registered follow-up trigger.** The trigger is: S's step 16 LB95 ≤ 0 → a train-from-average arm. Step 16
read +42.8 [+9.8, +76.6], so LB95 is +9.8 and the trigger did **not** fire by the rule. The open question is the later
flat steps 17–19, while the raw weights keep training from their own trajectory. Two arms address it: arm VA (the
average plays on arm V's value settings, registered in the 2026-12-08 V-extension / VA record) and a possible
train-from-average arm (no record yet).

### Caveats

- **One seed per arm.** K's single generations swing by hundreds of Elo.
- **S keeps K's rate and K's value settings.** SUCCESS means "playing the average helps this recipe", not that
  averaging is the needed fix.
- **Other routes gave a similar-size gain.**
  - A lower rate, or V's value settings, gives a similar-size gain on the screens (generation-15 screens record).
  - Against K11 at 256 sims: S16 +261.9, V16 +278.6, K16 +46.3. These are different arms from different fork points
    (S forked at 14, V at 11), not a head-to-head.
- **K's own control regressed**: K19 − K14 = −53.4 [−86.5, −21.2] at 256 sims. This inflates S19 − K19, which is
  why the rule also required S19 − K14 > 0 (+170.6, passed).
- **The control's K19 was collected whole after the reboot**, in the parallel collection regime. That is timing only:
  its manifest is timing-independent, like K12–K18.
- **Generation 15 is not the test.** S's own games begin at generation 16.
- Off-policy training: the raw weights trained on games from a net at an L2 distance of 32–33 (11–12 % of their
  norm). Whether that costs anything is not measured here.

### Next

- Queued, reported only (after arm VA): S19 − S16 (averages) and V19 − S19, each at 100 and 256 sims. Played 2026-12-08: see the addendum below.
- Arm VA (registered, queued after the V extension) tests the same averaging on V's value settings.
- Proposals only, each needing its own record: a train-from-average arm; a second S seed.

### Addendum (2026-12-08): the reported-only matches S19 − S16 and V19 − S19

Read from the bank: `run_x_S_S/arenas/` and `run_x_V_S/arenas/` (`results.jsonl`, `arena.log`, `DONE`), `arms.log`
lines "reported-only xmatch" (08:03:08 – 08:22:00). Each match has 400 of 400 games, seed 2026120602, the EVAL book
(`067675c2…`, 16 plies), c_scale 1.0 on both seats, and candidate / reference sha256 equal to the sealed playing
weights: S19's and S16's `model_avg` (`d17c1e4e…`, `0d6d7f85…`) and V19's raw `model.pt` (`2a90fa3a…`; V has no
average). Values as the arena printed them. Neither enters any rule.

| Match | 100 sims | 256 sims |
|---|---|---|
| S19 − S16 (both averages) | +21.7 [−10.9, +54.8] (50 / 11 / 89 / 14 / 36) | +13.9 [−20.3, +48.4] (52 / 11 / 80 / 15 / 42) |
| V19 (raw) − S19 (average) | −19.1 [−52.1, +13.5] (38 / 10 / 93 / 10 / 49) | **−68.6 [−102.2, −36.2]** (25 / 9 / 93 / 9 / 64) |

- **S's generations 17–19 added no resolved gain at either depth.** The direct S19 − S16 reading agrees with the step
  chain (−6.9, −27.9, +21.7): positive point estimates, intervals spanning zero at both depths. Shown: neither match
  resolves a gain; gains up to +54.8 at 100 sims and +48.4 at 256 (the upper limits) remain compatible (about ±33 is
  the matches' precision, not a bound). Not shown: a plateau, or a decline.
- **At 256 sims S19's average beats V19's raw net by +68.6** (UB95 −36.2 from V19's side); at 100 sims the match does
  not resolve. The two arms differ in more than the fix: V forked from K11 and changed the value settings, S forked
  from K14 and plays the average; V19 is raw. One match per depth.
- For comparison on V's own line (2026-12-08 V-extension / VA record, Part 2 verdict): arm VA, whose average both
  plays and generates the games, read +112.8 [+89.4, +137.2] over V21's raw net at 256 sims. That record's
  reported-only raw-net matches place most of that gain in VA's raw net at that depth (VA21 raw − V21 raw +80.4;
  VA21 average − VA21 raw +4.3, not resolved), not in playing the average. So the V19 − S19 reading cannot be assigned
  to play-time averaging either: average-over-raw at 256 was never measured for S.
