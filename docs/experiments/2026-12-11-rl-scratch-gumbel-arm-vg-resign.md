# 2026-12-11: RL — arm VG: calibrated hard resign (threshold −0.9) from VA50, a harm screen at equal generations against arm VA, plus the compute saving (registered; not launched)

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator starts the driver after this PR is
merged and its files are installed. The driver refuses while any other bank stage or driver is running. Queue:
VS10 amended → VFE → **VG (this arm)** → VR.

**What this decides.** This is a **base-recipe** question for the scratch loop: whether hard resign joins the recipe.
It is **not a strength claim**. It is also evidence for an open owner decision: hard resign in the production loop is
still the owner's call, and this record does not make it.

**The question in one line.** At equal generations, does resign cost strength against Stockfish (a harm screen), and
does it save at least 10 % of the registered compute?

## What exists in the code (VA's pin, main, VS10's pin)

- **Arm VA's pin `5bc99931f` has no hard resign.** Its only resign is the KataGo-style *soft* resign in
  `selfplay/network_turn.py` (`_compute_resign_weights`), which lowers a row's sample weight and plays on.
- **Hard resign is on main** since 2026-12-08 (`0d46825`, "simple_rl: optional calibrated resign (threshold +
  played-out fraction)"), and it is in **VS10's pin `4acb64300`**. The module is `chess_anti_engine/selfplay/resign.py`.
- **Flags** (`scripts/simple_rl_loop.py`, collect group, also on `run`):

  | Flag | Default | Meaning |
  |---|---|---|
  | `--resign-threshold V` | None (off) | in [−1, 0): resign when the side to move's search value is ≤ V |
  | `--resign-consecutive N` | 1 | counted plies of that side in a row at or below V |
  | `--resign-min-ply P` | 0 | no resign before P plies after the game's starting position |
  | `--resign-playthrough F` | 0.1 | share of triggering games that play on to measure the false-resign rate |
  | `--resign-false-max R` | 0.05 | a `stats.json` WARNING when the false rate's Wilson 95 % upper bound exceeds R; changes no game |

  With the threshold off, any other resign flag away from its default is refused (accepted-then-ignored guard).
- **The value read.** It is the root value the search returns, from the side to move's point of view, W−L in
  [−1, 1]: the completed Q of the sequential-halving survivor (the value of the move about to be played). Only
  **full-search** plies count; fast plies neither count nor reset a streak; unsearched plies do not count.
- **The trigger.** A side's streak reaches N at ≥ P plies after the start, and the position after the move is
  outside tablebase reach (more than 6 men, or castling rights) and not already decided by the rules. Only the first
  trigger of a game is recorded.
- **What a resign writes.** The trigger ply's row is kept and its move is played. The game then ends, **scored a loss
  for the side that triggered**, and **every stored row of the game carries that outcome** as its value label. A game
  that rolls playthrough records the trigger and plays on to its real end.
- **The playthrough roll** is per game, from (process seed, dole index) on its own random stream, so turning resign on
  does not perturb any game before its resign point.
- **Records.** `games.jsonl` gets a `resign` entry per game (null if never triggered; else ply, plies played, value,
  side, played out, and for played-out games whether resigning would have been wrong). Resigned games have
  `resolution: "resign"`. `stats.json` gets a `resign` key (settings, resigned / triggered / played-out / wrong counts,
  the Wilson interval, a plies-saved estimate, the warning). The loop's timeline summary copies it.
- **Adjudication interaction.** VA runs the strict tablebase route with the production Syzygy pair (3–6 men WDL):
  44 % of VA's games end by tablebase adjudication on reaching 6 men. Resign never fires in tablebase reach, so it can
  only shorten the part of a game **before** the 6-man boundary. The 450-ply cap is not involved (VA's games end long
  before it).
- **"Calibrated" means measured, not tuned.** The threshold is fixed. The playthrough share measures how often it was
  wrong; nothing adjusts it automatically.

## Pin: VS10's pin, A1 already established

- VG must run at a pin with the resign code. VS10's pin `4acb64300` has it, and VS10's record established **A1** there:
  with every new switch off, the scaled two-leg rerun against VA's pin was identical up to metadata (VS10 record,
  "Pin"). So **VA51–60 stay the control**, and the pin difference is listed under Confounds.
- The identity runs cover the switches-off path. The resign-**on** path is the treatment itself and is new code in VG
  only. Its unit tests are on main (`tests/test_simple_rl_resign.py` and the collect tests).
- New collect-settings keys at this pin, all checked per generation (see Validity): the five resign keys and fifteen
  Stockfish-opponent keys. VG sets the threshold; every Stockfish key must be at its off value.

## Expected saving, estimated from the bank before registering

The coordinator's condition: estimate the saving from VA51–60's sealed games first, and stop if it is under 5 %.

**Method** (`resign_replay.py`, banked in this PR under `docs/experiments/source/2026-12-11-rl-scratch-gumbel-arm-vg-resign/`
with its full output; CPU, read-only on the bank):

- VA's shards store, for every full-search row, `root_survivor_q` (the value the resign check reads) with `game_id`
  and `ply_index`. `games.jsonl` stores each game's moves, start ply, result and resolution.
- For each candidate rule the script replays the per-side streaks over the stored full-search rows, applies the
  tablebase-reach block on the position after each move (≤ 6 men, no castling; rebuilt from the opening line and the
  moves), and finds the trigger ply.
- Plies, full-search rows and simulations after the trigger ply are the saving. They are scaled by 0.9 because a tenth
  of triggering games play on. Simulations are 100 per full-search row and 16 per fast ply. The registered cost is
  #1919's: simulations / 35,500 per s + 1.95 min per generation.
- VA played every game out, so each replayed trigger's **true** correctness is known: a trigger is wrong when the
  triggering side did not lose (a draw counts as wrong).

**Results, VA 51–60 pooled (38,400 games):**

| Threshold | N | Games triggered | False rate (wrong / triggered) | Simulations saved | Registered cost saved | Rows saved |
|---|---|---|---|---|---|---|
| −0.99 | 1 | 0.570 | 20 / 21,869 = 0.0009 | 11.8 % | 8.9 % | 11.7 % |
| −0.97 | 1 | 0.617 | 56 / 23,687 = 0.0024 | 14.7 % | 11.1 % | 14.5 % |
| −0.95 | 1 | 0.641 | 92 / 24,613 = 0.0037 | 16.3 % | 12.3 % | 16.2 % |
| −0.95 | 2 | 0.475 | 45 / 18,232 = 0.0025 | 11.0 % | 8.3 % | 10.9 % |
| **−0.90** | **1** | **0.678** | **250 / 26,018 = 0.0096** | **19.2 %** | **14.5 %** | **19.1 %** |
| −0.90 | 2 | 0.524 | 111 / 20,116 = 0.0055 | 13.3 % | 10.1 % | 13.2 % |
| −0.85 | 1 | 0.706 | 467 / 27,096 = 0.0172 | 21.6 % | 16.3 % | 21.4 % |
| −0.80 | 1 | 0.728 | 741 / 27,959 = 0.0265 | 23.8 % | 18.0 % | 23.6 % |
| −0.70 | 1 | 0.770 | 1,396 / 29,575 = 0.0472 | 28.0 % | 21.2 % | 27.9 % |

(The full grid, with N = 1, 2, 3 at every threshold and per generation, is in the banked output.)

**The registered rule: threshold −0.9, consecutive 1, min-ply 0, playthrough 0.1, false-max 0.05.**

- **Expected saving 14.5 %** of the registered cost (13.6–16.5 % per generation, rising over 51–60 as VA's games
  lengthened), well above the 5 % stop and the 10 % bar of the consequence.
- **True false rate 0.96 %** of triggered games (0.49–1.23 % per generation), against the code's 5 % warning level.
- **Why not stricter.** −0.95 / N = 1 saves 12.3 % (2.3 points of margin over the bar), and any N = 2 rule sits near
  10 %. A recipe change that shortens games, or a net whose values move, could push those under the bar for reasons
  unrelated to harm.
- **Why not looser.** −0.85 saves 16.3 % at 1.7 % false; −0.7 reaches 4.7 %. The gain per point of false rate falls
  quickly below −0.9.
- **Limits of the estimate.** It replays VA's net. VG's net is trained on resigned games and its values may shift,
  which changes how often the rule fires (see the mechanism below). The realised saving is what (b) reads.

## Hypothesis and mechanism prediction

- **Hypothesis.** Hard resign at −0.9 saves about 14 % of the compute per generation at no detectable strength cost
  at equal generations.
- **What changes in the rows.** About 19 % fewer rows per generation, almost all of them **late positions in games
  already decided before the 6-man boundary**: the losing side's hopeless positions and the winning side's
  conversion. The value labels of the remaining rows are unchanged except in wrongly resigned games (about 1 % of
  resigned games, about 0.6 % of all games, get a flipped outcome).
- **A second consequence of fewer rows: fewer updates.** Updates per generation follow the window's rows
  (`ceil(drawn / 512)`), so VG trains about 19 % fewer optimizer steps per generation (about 261 against VA's 322).
  At equal generations this is part of the treatment, and it is the most likely source of any harm.
- **Value NLL.** The removed rows are the near-certain ones (|value| ≥ 0.9), where the loss is small. **VG's per-row
  train and held-out value losses should rise** by composition alone. This is not weakness, and the two arms' losses
  are not comparable. A real effect would show as the value head becoming **less confident in lost and won positions**
  (fewer such rows to fit): the triggered share would then fall over generations, which is self-limiting for the
  saving.
- **Endgame play.** The winning side's play between the resign point and the 6-man boundary is no longer trained
  (except in the 10 % played out). **Harm would show as worse conversion**: against Stockfish, VG60 drawing (or
  losing) positions VA60 wins, with VG's draw share up and its won games longer. The report prints each net's
  win / draw / loss shares and the length of its won games on the common games of the read rung.
- **What NO HARM would not exclude.** A small loss (the margin is −15 Elo) and harm that only appears later in
  training.

## Rule (pre-committed, mechanical)

**(a) Harm screen at equal generations: VG60 − VA60 through Stockfish, both depths co-primary.**

- Rungs, cells and estimator as the fork's and the depth run's: e1750 at 100 sims and e2050 at 256 sims, with the
  frozen fallbacks e1900 / e2200 when a contrast net leaves [0.25, 0.75]; 1,600 opening pairs per depth (rows 0–1599
  of `openings_ladder3/ladder3_2400.jsonl`; rows 0–799 are ladder2_800 byte for byte); paired estimate per opening
  pair (`anchor_rule.diff`).
- **VA60's cells.** Chunks 0–7 are the fork's (sealed). Chunks 8–15 are the depth run's reported-only VA60 cells,
  reused when it has sealed them; any it has not sealed are played by this driver.
- Words, the first that holds:

  | Word | Condition |
  |---|---|
  | UNREAD | a depth has no rung with both nets in band over all 1,600 pairs |
  | **HARM** | UB95 < 0 at **either** depth |
  | **NO HARM** | LB95 > −15 at **both** depths |
  | NOT RESOLVED | otherwise |

  Examples (`va_vg_rule.py table`): [−12, +22] / [−10, +24] → NO HARM; [−16, +18] / [−5, +30] → NOT RESOLVED;
  [−30, −1] / [−10, +25] → HARM; [−14, +20] / [−25, +9] → NOT RESOLVED.

**(b) Saving.** 1 − (sum of VG 51–60's registered costs) / (sum of VA 51–60's), each generation's registered cost
= its simulations / 35,500 per s + 1.95 min, with simulations = 100 per stored full-search row + 16 per fast ply
(games × mean plies after book − full-search rows), from each generation's sealed collect `stats.json` (#1919's
basis; VA 51–60 sum 79.9 min). Realised over all ten generations, never extrapolated from VG51. Reported beside it:

- the pooled false-resign rate of the played-out games with its Wilson 95 % interval (and each generation's), a
  FALSE-RESIGN CAVEAT if the upper bound exceeds 0.05 (reported; changes no word);
- rows per generation (the replay predicts VG / VA about 0.81);
- the game-length distribution (plies after book: mean and 10/25/50/75/90 % quantiles per arm, VG also by
  resolution).

**(c) Consequence.** **NO HARM and a saving ≥ 10 % → resign joins the base recipe ("ON"). Anything else → off
("OFF")**: HARM, NOT RESOLVED, UNREAD, KILLED, or a saving under 10 %.

**Power (read before launch).** SEs scaled from arm VF's realised 800-pair paired SEs (12.4 / 12.2) to 1,600 pairs
(8.8 / 8.6); normal approximation; the same true difference at both depths.

| True VG60 − VA60 | **Registered: 1,600 pairs, LB > −15** P(HARM) / P(NO HARM) / P(NOT RESOLVED) | 1,600 pairs, LB > −20 | 2,400 pairs, LB > −15 | 2,400 pairs, LB > −20 |
|---|---|---|---|---|
| −20 | 0.87 / 0.00 / 0.13 | 0.87 / 0.00 / 0.13 | 0.96 / 0.00 / 0.04 | 0.96 / 0.00 / 0.04 |
| −15 | 0.65 / 0.00 / 0.35 | 0.65 / 0.01 / 0.34 | 0.81 / 0.00 / 0.19 | 0.81 / 0.01 / 0.18 |
| −10 | 0.37 / 0.01 / 0.62 | 0.37 / 0.04 / 0.58 | 0.50 / 0.01 / 0.49 | 0.50 / 0.08 / 0.42 |
| −5 | 0.16 / 0.04 / 0.80 | 0.16 / 0.17 / 0.68 | 0.20 / 0.08 / 0.72 | 0.20 / 0.31 / 0.49 |
| 0 | 0.05 / **0.17** / 0.78 | 0.05 / 0.40 / 0.55 | 0.05 / 0.31 / 0.64 | 0.05 / 0.65 / 0.30 |
| +5 | 0.01 / 0.40 / 0.59 | 0.01 / 0.67 / 0.32 | 0.01 / 0.65 / 0.35 | 0.01 / 0.88 / 0.11 |
| +10 | 0.00 / 0.67 / 0.33 | 0.00 / 0.87 / 0.13 | 0.00 / 0.88 / 0.11 | 0.00 / 0.98 / 0.02 |

- **The registered design rarely says NO HARM when resign is truly harmless:** P(NO HARM | 0) = 0.17. At 1,600 pairs
  a 95 % interval is about ±17, wider than the 15-point margin, so NO HARM needs VG60 to come out ahead at both depths.
  NOT RESOLVED (resign stays off) is the most likely outcome.
- HARM is well powered for a real loss of 15 or more (0.65–0.87).
- The two alternative columns are **not registered**. They show what a wider margin or 800 more pairs per depth would
  buy (2,400 pairs needs VG60 and VA60 on ladder3 rows 1600–2399: 8 more chunk-pairs each, about 76 min). They are
  here so the coordinator can amend before launch if 0.17 is too low a chance of a usable answer.

## Stages and the interim

1. VA 51–60's registered costs exist; VA55's interim cells (the fork's) pass `anchor_rule.check`; the ladder files are
   the registered ones.
2. `run_VG` is built from run_VA's generations 0–50 by the lean prepare script.
3. VG51–55, each validated (below). Collect rate reported (COLLECT RATE OUT OF BAND outside [28 k, 40 k] simulations
   / s; no stop). **Interim:** VG55 − VA55 on pairs [0, 400) (equal generations): **KILLED** if UB95 < −20 at both
   depths; generations 56–60 are not run and the consequence is OFF.
4. VG56–60; VG60's 16 chunk-pairs and any VA60 cell no other run has sealed; the fallback rung where needed; every
   cell read re-checked by `anchor_rule.check`; the rule; every cell re-checked again; the reported readings.

There is no direct match and no early cost stop: the saving is read after VG60 from the sealed stats, and an
under-10 % saving only turns the consequence OFF.

## Validity: every VG generation, with proof from the consumer's own records that resign took effect

Checked after each generation; any failure stops the driver INVALID (exit 12).

- **Arm VA's checks:** value-head multiplier applied with realised ratio 0.25 on every update; `realised_w_wdl`
  0.25; tail averaging over every update, sealed; exact-once schedule with presentations 2; train restored the raw
  g−1 model; the collect played the g−1 average; train and collect at `4acb64300`, clean; the step and
  average-vs-raw matches name the right weights.
- **Collect settings:** every resign key present at its registered value; every Stockfish key present at its off
  value; **every other key equal to VA's same generation**; the SearchConfig built 100 / 16 / 0.25; every stored row a
  100-sim full-search row; 3,840 games in `stats.json` and in `games.jsonl`; realised full-ply share in
  [0.235, 0.260]. Train settings identical to VA's same generation.
- **Resign took effect** (the collect's own records, not the flags passed):
  - `stats.json`'s `resign` record carries the registered threshold, consecutive, min-ply, playthrough and false-max,
    counts full-search plies only, and covers 3,840 games;
  - `games.jsonl`'s resigned, triggered and played-out counts equal the record's;
  - every resigned game was not played out, triggered at a value ≤ −0.9, and is scored a loss for the side that
    triggered;
  - **the resigned share of games is in [0.30, 0.85]** (the replay gives 0.61; a flag accepted and then ignored gives
    0);
  - the played-out share of triggered games is in [0.06, 0.14] (registered 0.1; about 2,500 triggers per generation,
    SD 0.006).
- **Mid-run changes.** The live launcher passes `ALLOW_CHANGE=1` on every launch, so an edit to its resign flags
  between generations would be adopted. The check catches it: `run_config.json`'s changes must be exactly VA's three
  plus `resign_threshold` None → −0.9, and each generation's collect settings must carry the registered values.

## Reported only (decides nothing)

- VG60 − VA50 (gain from the fork point) and VA60 − VA50 on pairs [0, 800).
- Conversion against Stockfish: each net's win / draw / loss shares and the mean length of its won games on the
  common games of the read rung, per depth.
- The resign accounting per generation and pooled; the length distribution; rows and updates per generation.
- Each arm's train WDL loss and held-out value NLL (not like-for-like across arms; see the mechanism).
- The loop's own matches (step, average-vs-raw, back-5, generation-1) per generation; collect rates.

## Readiness, driver, recovery

**Readiness** (`check_VG_ready.sh`, run before every stage):

- the launcher, the prepare script, the rule file, the files it imports (`va_next_rule.py`, `deq_rule.py`,
  `ladder2_rule.py`, `anchor_rule.py`) and the ladder3 openings file are the registered ones;
- VG's worktree (VS10's, at `4acb64300`) and the ladder worktree are at their pins, clean;
- VA50, VA55 and VA60 are sealed; VA 51–60's collect `stats.json` and `games.jsonl` exist; the fork's
  `run_VAnext/rule.json` parses;
- this PR is merged; no STOP_ALL;
- no other bank stage running, by `/proc`: no live `run_*/launcher.pid` except `run_VG`'s, no live `arms_*.pid` except
  `arms_VG.pid`, no other process running a bank `*.sh` / `*.py`.

**Exit codes:**

| Code | Meaning |
|---|---|
| 0 | done, KILLED or STOP_ALL |
| 1 | a stage failed — retryable |
| 3 | not ready — retryable |
| 8 | GPU not idle through every retry — retryable |
| 9 | refused input (VA's stats or the control's cells missing, an openings file, a dry-run override on the registered bank) |
| 12 | INVALID (a generation or a cell is not the registered thing) |

**For the coordinator's waiter (outside the bank).** Start `run_VG.sh` by absolute path once no `arms_*.pid` and no
`run_*/launcher.pid` in the bank names a live process and VFE's driver has ended (`VFE: finished`, `VFE: STOPPED`,
`VFE: INVALID` in `arms.log`, or its waiter has exited). Retry on rc 1, 3 or 8, bounded (8 attempts, 10 min apart);
stop on 0, 9 or 12. The driver's lines start `VG:` in `arms.log`; pid file `arms_VG.pid`; launcher output
`launch_VG.out`; outputs in `run_VGnext/` and `run_VG/`.

**Recovery.** No live-deployment change; everything is in the bank. A rerun after rc 1 / 3 / 8 resumes: sealed
generations and cells are skipped and only an unfinished cell is replayed.

## Cost

| Stage | Estimate |
|---|---|
| Prepare `run_VG` (lean copy, 1.34 GiB) | about 1 min, CPU / disk |
| VG 51–60: registered cost about 6.8 min a generation (VA's 7.99 less 14.5 %), plus VA's loop matches and gate waits (VA: phase compute 2.52 h over ten generations) | **≈ 2.3 h** |
| Interim cells (4 chunk-pairs × 4.74 min) | ≈ 20 min |
| VG60's 16 chunk-pairs; VA60's chunks 8–15 only if the depth run has not sealed them (+ 38 min) | **≈ 76 min** (≈ 1.9 h with VA60's) |
| Report | ≈ 2 min |
| **Total** | **≈ 4.0 h** (≈ 4.6 h if VA60's chunks 8–15 are played here) |
| A fallback rung at 256 sims (VG60 + VA60, 16 chunks each at 2.80 min) | + up to ≈ 90 min |

**Disk.** About 5 GB: the lean copy (1.34 GiB, measured on run_VA: 0.91 GiB for generations 0–49, 0.43 GiB for
generation 50) plus about 0.35 GB per VG generation (VA's about 0.43 with 19 % fewer rows). No hard links or symlinks
into run_VA; the lean copy holds exactly what the loop reads (`prepare_run_VG.sh` header).

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; not installed; none launched)

@@APPARATUS@@

## Dry runs (CPU only, ≤ 2 cores, nice 19; stub banks; the real driver and rule file)

@@DRYRUNS@@

## Confounds and limits

- **The pin.** VG runs at `4acb64300`, 294 commits after VA's pin. Switches off, the two pins were identical up to
  metadata (VS10's A1); the CUDA collect path is covered by diff review only (VS10 record, "Pin").
- **Equal generations, not equal cost.** VG spends about 14 % less compute per generation, and trains about 19 % fewer
  updates. The harm screen asks whether the recipe change costs strength per generation; the saving is read
  separately. An equal-cost comparison would give VG about 1.7 extra generations and is not registered.
- **Fewer updates and fewer late positions are confounded by construction.** NO HARM covers both; HARM cannot say
  which caused it.
- **Low power for NO HARM** (0.17 at a true difference of 0; see Power). NOT RESOLVED is the likely word.
- **A time-separated control.** VA51–60 were trained before VG. The rungs are node-limited, so box drift touches
  timings, not readings.
- **Cells from different sessions.** VA60's chunks 0–7 are the fork's and 8–15 the depth run's (or this run's).
- **The trained-on outcomes of wrongly resigned games are flipped** (about 1 % of resigned games by the replay).
- **VG51's training window** includes VA50's rows, collected without resign.
- **One trajectory and one seed per arm.**
