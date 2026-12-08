# 2026-12-07: RL — arm S, "the average plays": arm K forked at generation 14; each phase's weight average generates the next games (registered; **not launched**)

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
before launch, and that reading goes here.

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
