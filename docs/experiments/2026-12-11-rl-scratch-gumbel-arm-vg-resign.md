# 2026-12-11: RL — arm VG: calibrated hard resign (threshold −0.9) from VA50, a gross-harm screen at equal generations against arm VA plus a four-condition adoption rule (registered; not launched)

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator starts the driver after this PR is
merged and its files are installed. The driver refuses while any other bank stage or driver is running. Queue:
VS10 amended → VFE → **VG (this arm)** → VR.

**What this decides.** This is a **base-recipe** question for the scratch loop: whether hard resign joins the recipe.
It is **not a strength claim**. It is also evidence for an open owner decision: hard resign in the production loop is
still the owner's call, and this record does not make it.

**The question in one line.** At equal generations, does resign cost **gross** strength against Stockfish, and if
not, do its saving, its false-resign rate and its conversion against Stockfish all clear fixed bars?

**Amendment before review (coordinator decision, 2026-12-11).** The first registration (1,600 pairs, NO HARM at
LB95 > −15, adoption = NO HARM and a saving ≥ 10 %) had P(NO HARM | true 0) = 0.17: a screen that most likely returns
NOT RESOLVED is not worth its GPU-hours. Changed: **2,400 pairs per depth**; **NO HARM at LB95 > −20** at both depths
(HARM unchanged: UB95 < 0 at either); adoption needs **all four** conditions in (c); the direct match VG60 vs VA60 is
added as reported only (VF's four blocks took 23.8 min, under the 25-minute limit). The interim kill is kept.

**What the screen is and is not.** It is a **gross-harm screen**. NO HARM excludes a loss of about 20 Elo or more at
either depth; it does not exclude a smaller loss. The saving cannot be weighed against Elo directly:

- the saving is about 14.5 % of VA's registered cost, so over ten generations VG saves 0.145 × 79.9 = 11.6 min, which
  is 11.6 / 7.99 = **1.45 VA generations**;
- VA gained VA60 − VA50 = +19.3 at 100 sims and +37.3 at 256 over generations 51–60 (the fork's record), so about
  1.9 and 3.7 Elo per generation;
- so the saving is worth about 1.45 × 1.9 = **+2.8** to 1.45 × 3.7 = **+5.4 Elo** at VA's rate;
- that is far below what any affordable match resolves (at 2,400 pairs the 95 % interval is about ±14).

So adoption cannot rest on Elo alone. It rests on no gross harm plus the three measured bars in (c).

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
  losing) positions VA60 wins, with VG's draw share up and its won games longer. Adoption condition (iv) reads
  exactly this, against thresholds fixed from VA's own spread.
- **What NO HARM would not exclude.** A loss smaller than about 20 Elo, and harm that only appears later in training.

## Rule (pre-committed, mechanical)

**(a) Gross-harm screen at equal generations: VG60 − VA60 through Stockfish, both depths co-primary.**

- Rungs, cells and estimator as the fork's and the depth run's: e1750 at 100 sims and e2050 at 256 sims, with the
  frozen fallbacks e1900 / e2200 when a contrast net leaves [0.25, 0.75]; **2,400 opening pairs per depth** (all of
  `openings_ladder3/ladder3_2400.jsonl`; rows 0–799 are ladder2_800 byte for byte; rows 800–2399 are the VS10
  Stockfish-share EVAL rows, which no VS10-line net may read — VA and VG are not VS10-line nets); paired estimate per
  opening pair (`anchor_rule.diff`).
- **VA60's cells.** Chunks 0–7 are the fork's (sealed). Chunks 8–15 are the depth run's reported-only VA60 cells,
  reused when it has sealed them by then; any it has not sealed are played by this driver. Chunks 16–23 are always
  played by this driver (the depth run reads VA60 on pairs [0, 1600) only).
- Words, the first that holds:

  | Word | Condition |
  |---|---|
  | UNREAD | a depth has no rung with both nets in band over all 2,400 pairs |
  | **HARM** | UB95 < 0 at **either** depth |
  | **NO HARM** | LB95 > **−20** at **both** depths |
  | NOT RESOLVED | otherwise |

  Examples (`va_vg_rule.py table`): [−16, +12] / [−14, +14] → NO HARM; [−22, +6] / [−5, +23] → NOT RESOLVED;
  [−30, −1] / [−10, +18] → HARM; [−12, +16] / [−25, +3] → NOT RESOLVED.

**(b) Saving.** 1 − (sum of VG 51–60's registered costs) / (sum of VA 51–60's), each generation's registered cost
= its simulations / 35,500 per s + 1.95 min, with simulations = 100 per stored full-search row + 16 per fast ply
(games × mean plies after book − full-search rows), from each generation's sealed collect `stats.json` (#1919's
basis; VA 51–60 sum 79.9 min). Realised over all ten generations, never extrapolated from VG51. Reported beside it:
rows per generation (the replay predicts VG / VA about 0.81) and the game-length distribution (plies after book: mean
and 10/25/50/75/90 % quantiles per arm, VG also by resolution).

**(c) Adoption.** **Resign joins the base recipe ("ON") only if ALL four hold; otherwise it stays off ("OFF"):**

| | Condition | Read from |
|---|---|---|
| (i) | the word is **NO HARM** (LB95 > −20 at both depths) | the rule's cells |
| (ii) | the realised saving is **≥ 10 %** | VG / VA 51–60 sealed `stats.json` |
| (iii) | the pooled false-resign rate of VG 51–60's **played-out** games is **≤ 5 %**; its Wilson 95 % upper bound is stated beside it | each generation's `stats.json` `resign` record |
| (iv) | **conversion is not worse beyond VA's own spread**, at both depths, on the common games of the read rung: VG60's draw share − VA60's **≤ +0.012**, and VG60's mean won-game length − VA60's **≤ +8.5 plies** | the rule's cells (`our_score`, `plies`) |

- A missing input counts as failed (no saving, an incomplete resign record, a depth unread, a net with no won game).
- **HARM → OFF**, and the record will say that the owner's production-resign question has a negative data point.
- KILLED at the interim, UNREAD and NOT RESOLVED → OFF.

**(iv)'s thresholds, fixed now from VA's own spread on sealed cells** (`conv_spread.py`, banked in the source
directory with its output). There are 7 sealed VA nets with cells on both deciding rungs: VA40, 45 and 50 (extension
3), 55 and 60 (the fork), and 63 and 67 (the depth run; VA63's cells sealed so far: 1,200 / 1,000 games). Between
consecutive nets, on their common games:

| Step | e1750 @ 100: Δ draw share | Δ won-game plies | e2050 @ 256: Δ draw share | Δ won-game plies |
|---|---|---|---|---|
| VA40 → VA45 (800 games) | +0.001 | +6.7 | +0.003 | +1.2 |
| VA45 → VA50 (800) | −0.007 | **−8.5** | −0.004 | −2.0 |
| VA50 → VA55 (800) | −0.006 | +3.2 | +0.005 | −0.7 |
| VA55 → VA60 (800) | +0.006 | +2.3 | +0.009 | +4.8 |
| VA60 → VA63 (1,200 / 1,000) | −0.007 | −3.8 | +0.011 | −6.0 |
| VA63 → VA67 (1,200 / 1,000) | **−0.012** | −6.5 | −0.010 | −0.5 |

- **The thresholds are the largest |change| over these 12 steps:** 0.012 in draw share and 8.5 plies in won-game
  length, at either depth.
- VA's draw shares are low (0.03–0.07), and its won games average 81–93 plies.
- Each step spans 3–5 generations and includes real progress as well as noise. So the bar is lenient: it flags only a
  conversion change larger than anything VA itself showed over 3–5 generations.
- At 2,400 pairs (4,800 games) the noise in the VG60 − VA60 difference is about 0.005 in draw share and about 1 ply in
  won-game length.

**Power (registered design).** SEs scaled from arm VF's realised 800-pair paired SEs (12.4 / 12.2) to 2,400 pairs
(7.2 / 7.0); normal approximation; the same true difference at both depths.

| True VG60 − VA60 | **Registered: 2,400 pairs, LB > −20** P(HARM) / P(NO HARM) / P(NOT RESOLVED) | First registration: 1,600 pairs, LB > −15 |
|---|---|---|
| −35 | **1.00** / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| −25 | **1.00** / 0.00 / 0.00 | 0.97 / 0.00 / 0.03 |
| −20 | 0.96 / 0.00 / 0.04 | 0.87 / 0.00 / 0.13 |
| −15 | **0.81** / 0.01 / 0.18 | 0.65 / 0.00 / 0.35 |
| −10 | 0.50 / 0.08 / 0.42 | 0.37 / 0.01 / 0.62 |
| −5 | 0.20 / 0.31 / 0.49 | 0.16 / 0.04 / 0.80 |
| 0 | 0.05 / **0.65** / 0.30 | 0.05 / 0.17 / 0.78 |
| +5 | 0.01 / 0.88 / 0.11 | 0.01 / 0.40 / 0.59 |
| +10 | 0.00 / 0.98 / 0.02 | 0.00 / 0.67 / 0.33 |

- P(NO HARM | true 0) is now 0.65.
- HARM power is 0.81 at −15, 1.00 at −25 and 1.00 at −35.
- NO HARM and HARM cannot both hold (at one depth that would need an interval narrower than 20).
- Adoption also needs (ii)–(iv), so P(ON | true 0) is below 0.65. The bank replay puts (ii) and (iii) well inside
  their bars (14.5 %; 0.96 % true false rate). (iv) is calibrated to VA's own spread.

## Stages and the interim

1. VA 51–60's registered costs exist; VA55's interim cells (the fork's) pass `anchor_rule.check`; the ladder files are
   the registered ones.
2. `run_VG` is built from run_VA's generations 0–50 by the lean prepare script.
3. VG51–55, each validated (below). Collect rate reported (COLLECT RATE OUT OF BAND outside [28 k, 40 k] simulations
   / s; no stop). **Interim:** VG55 − VA55 on pairs [0, 400) (equal generations): **KILLED** if UB95 < −20 at both
   depths; generations 56–60 are not run and the consequence is OFF.
4. VG56–60; VG60's 24 chunk-pairs, VA60's chunks 16–23 and any of its chunks 8–15 the depth run has not sealed; the
   fallback rung where needed; every cell read re-checked by `anchor_rule.check`; the rule (word and the four
   adoption conditions).
5. The direct match VG60 vs VA60, 2 × 400 games per depth, each block checked and pooled (reported only); every cell
   re-checked again; the reported readings.

There is no early cost stop: the saving is read after VG60 from the sealed stats, and an under-10 % saving only turns
adoption OFF.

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
- The direct match VG60 vs VA60 at both depths (2 × 400 games each), and its ratio to the Stockfish reading.
- The resign accounting per generation, the FALSE-RESIGN CAVEAT if a Wilson upper bound exceeds 0.05.
- The resign accounting per generation and pooled; the length distribution; rows and updates per generation.
- Each arm's train WDL loss and held-out value NLL (not like-for-like across arms; see the mechanism).
- The loop's own matches (step, average-vs-raw, back-5, generation-1) per generation; collect rates.

## Readiness, driver, recovery

**Readiness** (`check_VG_ready.sh`, run before every stage):

- the launcher, the prepare script, the rule file, the files it imports (`va_next_rule.py`, `deq_rule.py`,
  `ladder2_rule.py`, `anchor_rule.py`), `blocks_rule.py` and the ladder3 openings file are the registered ones, and
  `launch_scratch_VA.sh` (the direct match's xmatch) is the file arm VA ran with;
- VG's worktree (VS10's, at `4acb64300`), the xmatch worktree (`7617972af`) and the ladder worktree are at their pins,
  clean;
- VA50, VA55 and VA60 are sealed; VA 51–60's collect `stats.json` and `games.jsonl` exist; the fork's
  `run_VAnext/rule.json` parses;
- this PR is merged; no STOP_ALL;
- no other bank stage running, by `/proc`: no live `run_*/launcher.pid` except `run_VG`'s and `run_x_VG_VA`'s, no live
  `arms_*.pid` except `arms_VG.pid`, no other process running a bank `*.sh` / `*.py`.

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
`launch_VG.out` (xmatch: `launch_xVG.out`); outputs in `run_VGnext/`, `run_VG/` and `run_x_VG_VA/`.

**Recovery.** No live-deployment change; everything is in the bank. A rerun after rc 1 / 3 / 8 resumes: sealed
generations, cells and direct blocks are skipped and only an unfinished cell is replayed.

## Cost

| Stage | Estimate |
|---|---|
| Prepare `run_VG` (lean copy, 1.34 GiB) | about 1 min, CPU / disk |
| VG 51–60: registered cost about 6.8 min a generation (VA's 7.99 less 14.5 %), plus VA's loop matches and gate waits (VA: phase compute 2.52 h over ten generations) | **≈ 2.3 h** |
| Interim cells (4 chunk-pairs × 4.74 min) | ≈ 19 min |
| VG60 on 2,400 pairs (24 chunk-pairs) | ≈ 114 min |
| VA60 chunks 16–23 (always here) | ≈ 38 min |
| VA60 chunks 8–15, only if the depth run has not sealed them by then | + ≈ 38 min |
| Direct match (4 blocks; VF's took 23.8 min) | ≈ 24 min |
| Report | ≈ 2 min |
| **Total, the depth run's VA60 chunks 8–15 reused** | **≈ 5.6 h** |
| **Total, VA60 chunks 8–15 played here** | **≈ 6.2 h** |
| A fallback rung at 256 sims (VG60 + VA60, 24 chunks each at 2.80 min) | + up to ≈ 2.2 h |

**Disk.** About 5 GB: the lean copy (1.34 GiB, measured on run_VA: 0.91 GiB for generations 0–49, 0.43 GiB for
generation 50) plus about 0.35 GB per VG generation (VA's about 0.43 with 19 % fewer rows). No hard links or symlinks
into run_VA; the lean copy holds exactly what the loop reads (`prepare_run_VG.sh` header).

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; not installed; none launched)

| New file | Copied from | sha256 |
|---|---|---|
| `run_VG.sh` | `run_VFE.sh` (#1919's FIX round, `eaecc38b…`) | `e1b5048bfbcd2dd2e6848c3fca13d06883e7c7f0e7fb42c9939bd5a56f06b262` |
| `check_VG_ready.sh` (`REC_PR=1921`) | `check_VFE_ready.sh` (`2e84d68c…`) | `e6265a6761e4bf25c092a339318a56aed1a39b4d7193c56e750472653157459f` |
| `va_vg_rule.py` | new; imports `va_next_rule.py` and `deq_rule.py` (both unchanged) | `f7b2aad9135a1288cc8ae596b6fe06e0c1acb06e157c673d40173698a13c881e` |
| `launch_scratch_VG.sh` | `launch_scratch_VS.sh` (`3824949e…`) | `8c59c90f088517debde18d7cf5a28e13fad4812454a9e6643a44cb6ae500353f` |
| `prepare_run_VG.sh` | `prepare_run_VFE.sh` (lean, `56d0849d…`) | `3bb5e17b9c4705b161fb12cb57110a45b21f2842b0a575fa386d3bed66e40dfb` |

- **`launch_scratch_VG.sh`**: VS's launcher with one arm added. ARM=VG is VA's settings exactly at VS's pin and
  worktree (read-only use), plus `RESIGN_FLAGS` (the five resign flags above), passed after the collect flags on
  the loop's command line; every other arm expands to its original command. The loop refuses unless `run_VG` was built
  by the prepare script, the collect shape is VA's (SIMS 100, FAST_SIMS 16, FULL_PROB 0.25, 6 processes, 3,840 games),
  the resign flags are exactly the registered string, no Stockfish flag is set and the pin is VS's.
- **`prepare_run_VG.sh`**: VFE's lean prepare script with the destination `run_VG`. Its header records that the
  read list (established at VA's pin) was re-checked at `4acb64300` by code diff: `learn.py` and `lineage.py` are
  byte-identical between the pins, and `collect.py`'s readers of earlier generations are unchanged apart from an
  empty-rows guard and the resign stats (which read only the current generation).
- **`run_VG.sh`**: VFE's gate, retry, cell runner, cell check, re-check and resume units, plus the VG validity block,
  the VA60 cell plan (reuse the fork's and the depth run's, play the rest), the interim, the rule, the direct match
  (reported only; VA's unchanged `launch_scratch_VA.sh xmatch` with XA=VG XB=VA XGEN=60 XGEN_B=60, then
  `va_next_rule.py dcheck` and `blocks_rule.py pool`, as the fork and VF did) and the report. No projection, no
  control selection.
- **`va_vg_rule.py`**: the harm word (2,400 pairs, NO HARM LB95 > −20 at both depths, HARM UB95 < 0 at either), the
  four adoption conditions and the consequence, the saving, the pooled false-resign rate with its Wilson bound, the
  conversion readings against the fixed thresholds, the power table, and the reported-only readings.
- The readiness check also pins these unchanged files: `va_next_rule.py` `d9f4ac07…`, `deq_rule.py` `901268c3…`,
  `ladder2_rule.py` `50f62394…`, `anchor_rule.py` `e0eb86a7…`, `blocks_rule.py` `52f2ba61…`,
  `launch_scratch_VA.sh` `3c798d1b…`, `openings_ladder3/ladder3_2400.jsonl` `88f57a51…`, and the match pin's worktree
  (`7617972af`, the pin VA's matches ran at) besides VS's pin and the ladder pin.
- The driver checks the readiness check's sha256 at its start; the driver's own sha256 is recorded here.
- **The bank replay** (`resign_replay.py.txt` in the source directory) ran as
  `python -I resign_replay.py <BANK> <OPENINGS> <OUT>` (the lint venv: numpy, zarr, python-chess; CPU, 2 cores,
  67 s). sha256: script `1258b659a92721ffa75ece3a5f08b0977b82dc4a345c5d6b7e002a987d864782`, output
  `resign_replay.json` `5751bd713858ac11a6a8a84dc87cb8d2b606c67746a37e4606780d7dcc4d418f` (two runs, identical).
- **The conversion spread** (`conv_spread.py.txt` in the source directory; it fixed (iv)'s thresholds) read the
  sealed VA cells as `python -I conv_spread.py <BANK> <OUT>` (lint venv, CPU). sha256: script
  `a001411b6152bc695eb94022f8bd1d8360257057d840d80c98fd965be36b4b76`, output `conv_spread.json`
  `551bb43e1b58156f9edd6348cdc956c4a4723f8379e189323808dcabe9d6ed76`.

## Dry runs (CPU only, ≤ 2 cores, nice 19; stub banks; the real driver and rule file)

Rerun in full for the amendment (2,400 pairs, the −20 margin, the four adoption conditions, the direct match).

**What was real and what was stubbed.**

- **Real:** `run_VG.sh` (filled), `va_vg_rule.py`, `va_next_rule.py`, `deq_rule.py`, `blocks_rule.py`,
  `anchor_rule.check`; the real ladder2 and ladder3 openings files; VA 51–60's real rows, plies and collect seconds (so
  VA's registered costs are the real ones, sum 79.9 min).
- **Stubbed:** the VG loop (fake generations: collect settings = VA's same generation + the resign keys + the
  Stockfish keys off; `stats.json` with a resign record; 3,840-game `games.jsonl` with resigned, played-out and
  untriggered games; train manifests, loop matches, timeline); the prepare script (a plain copy); the matches (seeded
  win / draw / loss games with game lengths, from fixed probabilities); VA's launcher for the direct match (the
  `xmatch` stub VF's dry runs used); readiness; the depth run's cells (same fake match, ladder3 sha).
- Base bank: VFE's stub base (arm VF's finished stub bank + VA 61–67 seals + the depth run's cells, including VA60
  chunks 8–15), with synthetic VA 51–60 `games.jsonl` (40 games each, the length report only).

| Scenario | Result |
|---|---|
| Everything in place (VG plies 75, resigned share 0.6, 2 wrong per generation) | validity ok at every generation; interim CONTINUE; VA60's chunks 0–15 reused, 16–23 played (never 0–15); VG60's 48 cells played; 64 cells re-checked before the interim, 128 before the rule and again before the report; all 2,400 pairs in band at both depths; +26.0 [+12.0, +40.0] / +25.9 [+11.8, +39.9] (stub fixtures); **NO HARM**; (ii) **saving 13.5 %** (69.1 vs 79.9 min); (iii) pooled false resign 20 / 2,560 = 0.0078, Wilson upper bound 0.0120; (iv) draw +0.000 / +0.000, won-game plies −0.6 / −0.7, OK; **adoption ON**; the direct match's four blocks played through VA's `xmatch`, pooled and printed as reported only (+17.4 [−4.1, +39.0], stub); every reported line printed; exit 0 |
| The depth run's VA60 cells absent | this driver plays VA60's chunks 8–23 (never 0–7); decides; exit 0 |
| VG60 −41.9 [−55.8, −28.0] at 256 / −16.4 [−30.3, −2.4] at 256 only | **HARM** (UB < 0 at one depth), adoption OFF, the negative-data-point line printed |
| VG60 −11.5 [−25.6, +2.5] at 100 | **NOT RESOLVED** (LB < −20), OFF |
| VG60 −5.8 [−19.8, +8.3] at 100 (LB just above −20) | **NO HARM**, adoption ON |
| VG plies 84 (saving 6.1 %) with NO HARM | (ii) fails, **adoption OFF** |
| 20 wrong of 256 played-out per generation (0.0781, Wilson upper 0.0892) with NO HARM | (iii) fails, **adoption OFF** |
| VG60's draw share +0.029 at 256 / won-game plies +14.3 at 256, with NO HARM | (iv) WORSE, **adoption OFF** (each) |
| VG55 far below VA55 (−138 / −90) | **KILLED**, generations 56–60 not run, adoption OFF |
| VG60 at 0.85 on e2050 | read on the fallback e2200; VG60 and VA60 play its chunks |
| Resign flag accepted then ignored (settings say −0.9, no resign record, no resigned game) | **INVALID, exit 12** at VG51 |
| Resigned share 0.2 / played-out share 0.3 / a resigned game scored a win for the resigner / the record's count off by one | each **INVALID, exit 12** at VG51, naming its check |
| The collect ran threshold −0.8 / `sf_opponent_one_in` 10 / a non-registered key differing from VA's / a further `run_config.json` change / VA's pin | each **INVALID, exit 12**, naming its check |
| A depth-run VA60 cell with a wrong recorded net sha | **INVALID, exit 12**, before the interim |
| Loop failure at VG53, then a rerun | exit 1, then exit 0 from the sealed generations (NO HARM, same readings) |
| STOP_ALL | exit 0 before anything runs |

**Mutants, all caught** (each turns its scenario's expectation into a failure; 29 in total):

- **rule (20):** the NO HARM margin −15 instead of −20; 1,600 pairs instead of 2,400; each adoption condition dropped
  in turn ((i), (ii), (iii), (iv), and (iv)'s draw half and length half separately); the false-resign bar raised;
  HARM only at both depths; NO HARM at either depth; the saving bar lowered; simulations as 100 × rows only; RATE
  33,100 or c0 2.20 in the rule but not the record (the base scenario's exact saving line); every cell checked against
  ladder2's sha; the depth run's VA60 cells not reused; the kill threshold disabled; the band test over 800 pairs; the
  pooled false-resign interval over triggered instead of played-out games.
- **driver (9):** the cell re-check removed (the wrong-sha cell is read, exit 0); the resign-record checks removed
  (the ignored flag passes); each single check removed against its own scenario: resigned share, loss scoring, counts,
  played-out share, Stockfish keys off, other keys equal to VA's, `run_config.json` changes.

The full table took 18.8 min wall on 2 cores. The filled driver (`fill_vg.py 1921`) reran the base scenario: PASS.

**The real prepare script** on a synthetic run_VA (generations 0–50, manifests sealing `sha256_tree` digests;
unchanged by the amendment): `CHECK_SOURCE_ONLY=1` passes (319 outputs); the copy checks 205 outputs and lists 163
omitted ones; generation 30 keeps manifests, metrics, `presented.npz` and meta files only; generation 1 keeps
`model.pt` and 46 `model_avg.pt`; an existing destination is refused; a source `games.jsonl` edited after sealing is
refused (the copy kept as `run_VG.partial`).

**The launcher** (unchanged by the amendment; a copy pointed at a stub bank, stopped right after its refusals;
nothing started): ARM=VG refuses without `run_VG`; with it, passes at VS's pin and worktree with GAMES 3840,
FULL_PROB 0.25 and exactly
` --resign-threshold -0.9 --resign-consecutive 1 --resign-min-ply 0 --resign-playthrough 0.1 --resign-false-max 0.05`
on the command line; GAMES changed or an extra resign flag is refused. ARM=VA and ARM=VS refuse as before.

**The real readiness check** (filled, on a stub bank with the real pinned files, faked merge test), 25 cases, each as
expected: READY at baseline, with its own `arms_VG.pid`, `run_VG/launcher.pid` or `run_x_VG_VA/launcher.pid` live,
and at the end; NOT READY, naming the cause, for a live `arms_DEQ.pid`, `arms_VFE.pid`, `run_VA/launcher.pid` or
`run_VFE/launcher.pid`, a live bank script, VA60 unsealed, each of eight edited pinned files (`deq_rule.py`,
`va_vg_rule.py`, `va_next_rule.py`, `blocks_rule.py`, `launch_scratch_VA.sh`, `launch_scratch_VG.sh`,
`prepare_run_VG.sh`, the ladder3 openings), no `run_VAnext/rule.json`, a missing VA57 `stats.json` or `games.jsonl`,
the PR unmerged, an unfilled PR number, STOP_ALL.

**Not dry-run:** a real loop at `4acb64300` resuming from a lean copy (the read set was checked by code diff; if
the loop needed an omitted file, VG51 fails with exit 1, retryable, and the file is still in run_VA); the real
prepare script against the real bank (it would write into the bank while the depth run is live); the real direct
match (VA's launcher and `blocks_rule.py` are the unchanged files the fork and VF ran).

## Confounds and limits

- **The pin.** VG runs at `4acb64300`, 294 commits after VA's pin. Switches off, the two pins were identical up to
  metadata (VS10's A1); the CUDA collect path is covered by diff review only (VS10 record, "Pin").
- **Equal generations, not equal cost.** VG spends about 14 % less compute per generation, and trains about 19 % fewer
  updates. The harm screen asks whether the recipe change costs strength per generation; the saving is read
  separately. An equal-cost comparison would give VG about 1.7 extra generations and is not registered.
- **Fewer updates and fewer late positions are confounded by construction.** NO HARM covers both; HARM cannot say
  which caused it.
- **A gross-harm screen.** NO HARM excludes about −20 or worse, not a smaller loss; the saving is worth about +3 to
  +5 Elo at VA's rate, below what the screen resolves (see the amendment note at the top).
- **(iv)'s thresholds come from 3–5-generation steps between VA nets**, not single generations, and VA63's cells
  were still being sealed when they were fixed (1,200 / 1,000 games).
- **A time-separated control.** VA51–60 were trained before VG. The rungs are node-limited, so box drift touches
  timings, not readings.
- **Cells from different sessions.** VA60's chunks 0–7 are the fork's, 8–15 the depth run's (or this run's), 16–23
  this run's.
- **The trained-on outcomes of wrongly resigned games are flipped** (about 1 % of resigned games by the replay).
- **VG51's training window** includes VA50's rows, collected without resign.
- **One trajectory and one seed per arm.**
