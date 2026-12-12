# 2026-12-11: RL — arm VG: calibrated hard resign (threshold −0.9) from VA50, a gross-harm screen at equal cost against arm VA plus a four-condition adoption rule (registered; ran 2026-12-11 17:37 – 2026-12-12 01:09; **READ 2026-12-12: NO HARM, adoption ON** — VG62 − VA60 at equal cost +4.1 [−9.4, +17.6] at 100 sims vs e1750, +16.0 [+2.0, +30.0] at 256 vs e2050; saving 14.9 %; false resign 0.97 %; conversion not worse)

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator starts the driver after this PR is
merged and its files are installed. The driver refuses while any other bank stage or driver is running. Queue:
VS10 amended → VFE → **VG (this arm)** → VR.

**What this decides.** This is a **base-recipe** question for the scratch loop: whether hard resign joins the recipe.
It is **not a strength claim**. It is also evidence for an open owner decision: hard resign in the production loop is
still the owner's call, and this record does not make it.

**The question in one line.** At equal compute, does resign cost **gross** strength against Stockfish, and if
not, do its saving, its false-resign rate and its conversion against Stockfish all clear fixed bars?

**Amendment before review (coordinator decision, 2026-12-11).** The first registration (1,600 pairs, NO HARM at
LB95 > −15, adoption = NO HARM and a saving ≥ 10 %) had P(NO HARM | true 0) = 0.17: a screen that most likely returns
NOT RESOLVED is not worth its GPU-hours. Changed: **2,400 pairs per depth**; **NO HARM at LB95 > −20** at both depths
(HARM unchanged: UB95 < 0 at either); adoption needs **all four** conditions in (c); the direct match against VA60 is
added as reported only (VF's four blocks took 23.8 min, under the 25-minute limit). The interim kill is kept.

**FIX round (review of `6185b4729`; coordinator decision, 2026-12-11).** All findings accepted:

1. **The primary is at EQUAL COST, not equal generations.** VG runs generations 51–K, where K is the VG generation
   whose cumulative registered cost from VA50 is nearest VA 51–60's (rule (a′) below; ties to the earlier generation;
   expected K = 62; K < 61 or no stop by the cap VG64 → exit 13). The primary is **VG<K> − VA60** on 2,400 pairs with
   the same words and margins. VG60 − VA60 stays as a **reported** mechanism reading on pairs [0, 800). The saving
   (ii) stays as a stated number with the ≥ 10 % bar, now per generation. Power and cost recomputed.
2. **(iii)'s bar is 2.5 %** on the pooled played-out false-resign rate, with the Wilson interval stated; the
   per-generation rate and a first-half / second-half split are reported.
3. **The mechanism section** adds the change of label source (tablebase labels about 43 % → about 18 % of games,
   61 % of games labelled by the net's own value), the split of the replay's 250 wrong triggers (161 draws, 89 wins),
   and the tablebase-adjudicated and triggered shares per generation (reported by the driver too). The sentence about
   the playthrough roll is corrected (it holds for the roll only).
4. **(iv)'s length bar is +6.7 plies**, the largest *worsening* in VA's spread (+8.5 was an improvement); the draw
   bar stays +0.012. Each bar is stated in standard errors.

**FIX round 2 (review of `cfb875b39`; coordinator decision, 2026-12-11).** One driver defect fixed: a failure inside
generation K after its collect sealed `stats.json` (in training, averaging or a loop match) made every rerun dead-end
(`k-step` counted K from its collect statistics, sealed `k.json` and left the walk without finishing K: "REFUSED: VG62
is not sealed", exit 9). The walk now runs `gens K K` (idempotent: ready check, the launcher a no-op when sealed,
validity through K) before it leaves, so the rerun finishes and validates K. Only `run_VG.sh` is re-stamped. Record
notes: the power table's integer-K view, K = 61 as a live outcome (its cost), and what a stop at VG60 means for
adoption.

**Context (2026-12-11).** The depth run finished **NOT RESOLVED** (VD60 − VA67 +12.2 [−1.5, +25.9] @100, +9.0
[−5.1, +23.1] @256); the 100-sim recipe stays the base. It sealed VA60 on ladder3 rows 800–1599 at both rungs, so
VG's control cells for rows 0–1599 exist. Checked before this round (CPU, read-only): all 32 of VA60's cells on rows
0–1599 (the fork's chunks 0–7 on ladder2, the depth run's chunks 8–15 on ladder3 `88f57a51…`, both rungs) pass the
driver's own `va_next_rule.py check` with VA60's sha256 `9f645786…` (its `model_avg.pt` hashes to its seal), and the
rule's reader lists 16 cells from `run_VAnext` and 16 from `run_DEQ`. VA 61–64's collect and train settings are
VA60's (same pin), so VA's generations are a like-for-like cost basis.

**What the screen is and is not.** It is a **gross-harm screen**. NO HARM excludes a loss of about 20 Elo or more at
either depth; it does not exclude a smaller loss. The saving cannot be weighed against Elo directly:

- the saving is about 14.5 % of VA's registered cost, so over ten generations VG saves 0.145 × 79.9 = 11.6 min, which
  is 11.6 / 7.99 = **1.45 VA generations**;
- VA gained VA60 − VA50 = +19.3 at 100 sims and +37.3 at 256 over generations 51–60 (the fork's record), so about
  1.9 and 3.7 Elo per generation;
- so the saving is worth about 1.45 × 1.9 = **+2.8** to 1.45 × 3.7 = **+5.4 Elo** at VA's rate;
- that is far below what any affordable match resolves (at 2,400 pairs the 95 % interval is about ±14).

At equal cost VG spends that saving on extra generations (expected K = 62, two more than VA), so the primary
contrast already contains it. Adoption still cannot rest on Elo alone. It rests on no gross harm at equal cost plus
the three measured bars in (c).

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
- **The playthrough roll** is per game, from (process seed, dole index) on its own random stream, so **the roll
  itself** consumes nothing from the search's random streams and changes no game before its resign point. That is
  all it guarantees. Turning resign on still changes games: resigned games end early, so which game a worker plays
  next and how searches are batched change, and from VG52 on the collecting net is VG's own. VG's games are not VA's
  games cut short. (The reviewer's stub at `4acb64300`: with some games resigning, a played-out game in the same batch
  diverged from its resign-off twin at ply 29 of 40; with every triggering game played out, the games were identical
  to resign off.) Nothing in the rule depends on game-for-game identity.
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
- **True false rate 0.96 %** of triggered games (0.49–1.23 % per generation), against the code's 5 % warning level and the 2.5 % bar of (iii).
- **Why not stricter.** −0.95 / N = 1 saves 12.3 % (2.3 points of margin over the bar), and any N = 2 rule sits near
  10 %. A recipe change that shortens games, or a net whose values move, could push those under the bar for reasons
  unrelated to harm.
- **Why not looser.** −0.85 saves 16.3 % at 1.7 % false; −0.7 reaches 4.7 %. The gain per point of false rate falls
  quickly below −0.9.
- **Limits of the estimate.** It replays VA's net. VG's net is trained on resigned games and its values may shift,
  which changes how often the rule fires (see the mechanism below). The realised saving is what (b) reads.

## Hypothesis and mechanism prediction

- **Hypothesis.** Hard resign at −0.9 saves about 14 % of the compute per generation and costs no gross strength
  at equal compute.
- **What changes in the rows.** About 19 % fewer rows per generation, almost all of them **late positions in games
  already decided before the 6-man boundary**: the losing side's hopeless positions and the winning side's
  conversion. In wrongly resigned games the value labels flip: about 1 % of resigned games, about 0.6 % of all games.
  The replay's 250 wrong triggers over VA 51–60 split into **161 draws and 89 wins for the triggering side**, so a
  wrong resign more often turns a draw into a loss than a win into a loss.
- **The source of the value labels changes** (`resign_labels.py`, banked in the source directory; the same replay as
  the saving estimate, registered rule only). Every stored row carries its game's outcome, and resign changes who
  writes that outcome:
  - without resign, **43.2 %** of VA 51–60's 38,400 games end by tablebase adjudication, so their labels are exact;
  - with resign at −0.9 and playthrough 0.1, **18.3 %** of games would end by tablebase (the untriggered tablebase
    games, plus the tenth of triggered ones that play on), and **61.0 %** would be resigned, an outcome written by the
    net's own value read;
  - 40.8 % of the triggered games ended by tablebase adjudication when VA played them out: in those games resign
    trades an exact label for a net-written one (correct in all but about 1 %).

  So the value head trains on far fewer tablebase-certified outcomes and mostly on outcomes its own search declared.
  Per generation of VA (the triggered share is the one resign would fire on):

  | Gen | Ended by tablebase, no resign | Triggered | Tablebase-labelled with resign | Resigned (net-labelled) | Wrong triggers: draws / wins |
  |---|---|---|---|---|---|
  | 51 | 0.416 | 0.647 | 0.182 | 0.582 | 18 / 12 |
  | 52 | 0.432 | 0.671 | 0.191 | 0.604 | 15 / 10 |
  | 53 | 0.424 | 0.680 | 0.179 | 0.612 | 21 / 11 |
  | 54 | 0.434 | 0.668 | 0.192 | 0.601 | 18 / 8 |
  | 55 | 0.443 | 0.684 | 0.184 | 0.616 | 8 / 5 |
  | 56 | 0.435 | 0.676 | 0.186 | 0.609 | 16 / 10 |
  | 57 | 0.429 | 0.686 | 0.180 | 0.617 | 15 / 9 |
  | 58 | 0.416 | 0.676 | 0.175 | 0.608 | 18 / 6 |
  | 59 | 0.438 | 0.696 | 0.179 | 0.627 | 20 / 8 |
  | 60 | 0.452 | 0.691 | 0.183 | 0.622 | 12 / 10 |
  | **51–60** | **0.432** | **0.678** | **0.183** | **0.610** | **161 / 89** |

  The driver reports VG's realised version per generation (resigned share, triggered share, tablebase-adjudicated
  share, played-out wrong games split into draws and wins), so a drift in either share over 51–K is visible.
- **A second consequence of fewer rows: fewer updates.** Updates per generation follow the window's rows
  (`ceil(drawn / 512)`), so VG trains about 19 % fewer optimizer steps per generation (about 261 against VA's 322).
  At equal cost VG's extra generations give most of them back: over 51–62, about 0.81 × 12 / 10 = 0.97 of VA's
  updates over 51–60. The equal-generation reading (VG60 − VA60, reported) still carries the per-generation deficit,
  which is why it is the mechanism reading and not the primary.
- **Value NLL.** The removed rows are the near-certain ones (|value| ≥ 0.9), where the loss is small. **VG's per-row
  train and held-out value losses should rise** by composition alone. This is not weakness, and the two arms' losses
  are not comparable. A real effect would show as the value head becoming **less confident in lost and won positions**
  (fewer such rows to fit): the triggered share would then fall over generations, which is self-limiting for the
  saving.
- **Endgame play.** The winning side's play between the resign point and the 6-man boundary is no longer trained
  (except in the 10 % played out). **Harm would show as worse conversion**: against Stockfish, VG<K> drawing (or
  losing) positions VA60 wins, with VG's draw share up and its won games longer. Adoption condition (iv) reads
  exactly this, against thresholds fixed from VA's own spread.
- **What NO HARM would not exclude.** A loss smaller than about 20 Elo, and harm that only appears later in training.

## Rule (pre-committed, mechanical)

**(a′) The equal-cost generation K, decided generation by generation.**

- The cost basis is #1919's: each generation's registered cost = its simulations / 35,500 per s + 1.95 min, from its
  sealed collect `stats.json` (simulations as in (b)). The target is **VA 51–60's cumulative cost from VA50, 79.9
  min**. VG's cumulative cost from VA50 is the sum of VG 51…g's registered costs.
- **K is the VG generation whose cumulative cost is nearest the target.** After each VG generation g ≥ 60 the driver
  stops at g when VG<g+1>, projected at VG<g>'s registered cost, would be **farther** from the target than VG<g>
  (|cum_g − 79.9| ≤ |cum_g + cost_g − 79.9|); otherwise it trains VG<g+1>. **A tie stops** (the earlier generation;
  conservative for VG, which then has the smaller budget).
- **Registered range: 61 ≤ K ≤ 64.** A stop at VG60 (K < 61: a saving under about 5 %), or no stop by the cap VG64
  (a saving over about 31 %), **stops the driver with exit 13** for the coordinator. Exit 13 is not retryable: a rerun
  derives the same K from the same sealed stats and stops again. **A stop at VG60 has already decided adoption:** a
  saving under about 4.8 % cannot meet (ii)'s 10 % bar, so adoption is OFF whatever the harm screen would say; the
  stop saves the cells, it does not open a question. Only the cap (a saving over 31 %) leaves adoption undecided.
- **K is sealed** in `run_VGnext/k.json` (K, the target, every VG generation's cost and cumulative cost) when it is
  decided, and re-derived from the sealed stats before the rule and before the report; a disagreement is INVALID
  (exit 12).
- With a constant per-generation saving s, the walk gives (stop at n generations past VA50 when the cost per
  generation c ≥ 79.9 / (n + 0.5)):

  | Saving per generation | K |
  |---|---|
  | < 4.8 % | stop at VG60 → exit 13 |
  | 4.8–13.0 % | 61 |
  | **13.0–20.0 %** | **62** (the replay's 14.5 % → about 6.83 min a generation; cumulative 60: 68.3, 61: 75.1, 62: 82.0, 63: 88.8) |
  | 20.0–25.9 % | 63 |
  | 25.9–31.0 % | 64 |
  | > 31.0 % | no stop by VG64 → exit 13 |

  For comparison, VA's own cumulative cost from VA50: 60: 79.9, 61: 88.0, 62: 96.2, 63: 104.6, 64: 112.7.
- **K = 61 is a live outcome.** K = 62 needs a per-generation saving in [13.0 %, 20.0 %]; the replay's 14.5 % is 1.5
  points above the lower edge, and the replay's per-generation range is 13.6–16.5 %. Whole generations leave VG
  between about 6 % under and 4.5 % over VA's budget (cum_K / 79.9 in about [0.94, 1.045]), worth at most about ±1 /
  ±2 Elo at VA's rate: small against the −20 margin. The report prints VG 51–K's cumulative cost beside the target
  (the k-step line and (ii)'s line); it does not print the ratio cum_K / 79.9 itself, which would need a change to the
  rule file, so that division is left to the reader rather than re-stamping a second file this round.
- `va_vg_rule.py k-decide CUM LAST TARGET` prints the stopping comparison (`k-decide 78 4 80` → STOP, the tie).

**(a) Gross-harm screen at equal cost: VG<K> − VA60 through Stockfish, both depths co-primary.**

- Rungs, cells and estimator as the fork's and the depth run's: e1750 at 100 sims and e2050 at 256 sims, with the
  frozen fallbacks e1900 / e2200 when a contrast net leaves [0.25, 0.75]; **2,400 opening pairs per depth** (all of
  `openings_ladder3/ladder3_2400.jsonl`; rows 0–799 are ladder2_800 byte for byte; rows 800–2399 are the VS10
  Stockfish-share EVAL rows, which no VS10-line net may read — VA and VG are not VS10-line nets); paired estimate per
  opening pair (`anchor_rule.diff`).
- **VA60's cells.** Chunks 0–7 are the fork's (sealed). Chunks 8–15 are the depth run's VA60 cells, sealed on both
  rungs (verified above); any that were missing would be played by this driver. Chunks 16–23 are always played by
  this driver (the depth run read VA60 on pairs [0, 1600) only).
- **VG<K>'s cells:** all 24 chunk-pairs, played by this driver.
- Words, the first that holds:

  | Word | Condition |
  |---|---|
  | UNREAD | a depth has no rung with both nets in band over all 2,400 pairs |
  | **HARM** | UB95 < 0 at **either** depth |
  | **NO HARM** | LB95 > **−20** at **both** depths |
  | NOT RESOLVED | otherwise |

  Examples (`va_vg_rule.py table`): [−16, +12] / [−14, +14] → NO HARM; [−22, +6] / [−5, +23] → NOT RESOLVED;
  [−30, −1] / [−10, +18] → HARM; [−12, +16] / [−25, +3] → NOT RESOLVED.

**(b) Saving.** 1 − (VG 51–K's mean registered cost per generation) / (VA 51–60's mean, 7.99 min), each
generation's registered cost = its simulations / 35,500 per s + 1.95 min, with simulations = 100 per stored
full-search row + 16 per fast ply (games × mean plies after book − full-search rows), from each generation's sealed
collect `stats.json` (#1919's basis; VA 51–60 sum 79.9 min). Realised over all of VG 51–K, never extrapolated from
VG51. At equal cost the saving no longer enters the strength contrast as a separate credit (VG's extra generations
are the credit); it stays a stated number with the 10 % bar because a recipe change that saves less than that is not
worth its complexity. Reported beside it: rows and updates per generation and in total (VG 51–K against VA 51–60; the
replay predicts per generation VG / VA about 0.81, in total about 0.97 at K = 62) and the game-length distribution
(plies after book: mean and 10/25/50/75/90 % quantiles per arm, VG also by resolution).

**(c) Adoption.** **Resign joins the base recipe ("ON") only if ALL four hold; otherwise it stays off ("OFF"):**

| | Condition | Read from |
|---|---|---|
| (i) | the word is **NO HARM at equal cost** (VG<K> − VA60: LB95 > −20 at both depths) | the rule's cells |
| (ii) | the realised saving per generation is **≥ 10 %** | VG 51–K / VA 51–60 sealed `stats.json` |
| (iii) | the pooled false-resign rate of VG 51–K's **played-out** games is **≤ 2.5 %**; its Wilson 95 % interval is stated beside it | each generation's `stats.json` `resign` record |
| (iv) | **conversion is not worse beyond VA's own spread**, at both depths, on the common games of the read rung: VG<K>'s draw share − VA60's **≤ +0.012**, and VG<K>'s mean won-game length − VA60's **≤ +6.7 plies** | the rule's cells (`our_score`, `plies`) |

- A missing input counts as failed (no saving, an incomplete resign record, a depth unread, a net with no won game).
- **HARM → OFF**, and the record will say that the owner's production-resign question has a negative data point.
- KILLED at the interim, UNREAD and NOT RESOLVED → OFF. Exit 13 (K outside 61–64) decides nothing; the coordinator
  decides what follows.

**(iii)'s bar.** The replay's true false rate is 0.96 % of triggered games (0.49–1.23 % per generation); 2.5 % is
2.6 times that. At K = 62 the pool holds about 12 × 260 = 3,100 played-out games, so (normal approximation) the
condition passes with probability about 1.00 at a true 1 %, 0.98 at 2 %, 0.5 at 2.5 % and 0.06 at 3 %. Reported with
it (decide nothing): each generation's rate with its Wilson interval, and the first half (VG 51–55) against the
second half (VG 56–K), so a rate that climbs as VG's net learns from its own resigned games is visible.

**(iv)'s thresholds, fixed now from VA's own spread on sealed cells** (`conv_spread.py`, banked in the source
directory with its output). There are 7 sealed VA nets with cells on both deciding rungs: VA40, 45 and 50 (extension
3), 55 and 60 (the fork), and 63 and 67 (the depth run; VA63's cells sealed so far: 1,200 / 1,000 games). Between
consecutive nets, on their common games:

| Step | e1750 @ 100: Δ draw share | Δ won-game plies | e2050 @ 256: Δ draw share | Δ won-game plies |
|---|---|---|---|---|
| VA40 → VA45 (800 games) | +0.001 | **+6.7** | +0.003 | +1.2 |
| VA45 → VA50 (800) | −0.007 | −8.5 | −0.004 | −2.0 |
| VA50 → VA55 (800) | −0.006 | +3.2 | +0.005 | −0.7 |
| VA55 → VA60 (800) | +0.006 | +2.3 | +0.009 | +4.8 |
| VA60 → VA63 (1,200 / 1,000) | −0.007 | −3.8 | **+0.011** | −6.0 |
| VA63 → VA67 (1,200 / 1,000) | −0.012 | −6.5 | −0.010 | −0.5 |

- **The length bar is the largest worsening** (a positive change: longer won games) over these 12 steps: **+6.7
  plies** (VA40 → VA45 at e1750). The first version used the largest |change|, 8.5, which was an improvement
  (VA45 → VA50, shorter won games).
- **The draw bar stays +0.012** (the largest |change|, VA63 → VA67 at e1750, an improvement; the largest worsening is
  +0.011, so the bar is 0.001 more lenient than the worsening rule would give).
- **In standard errors** of the VG<K> − VA60 difference at 2,400 pairs (4,800 games per net; SEs scaled from VA60's
  sealed cells, 3,200 games per rung: draw share 0.046 / 0.059, won-game length SD 35.6 / 35.2 plies): the draw bar
  is **2.8 SE** at e1750 and **2.5 SE** at e2050 (SE 0.0042 / 0.0048); the length bar is **6.7 SE** and **7.2 SE**
  (SE 1.00 / 0.93 plies). The draw bar is therefore the one that noise alone could trip (about 0.3–0.6 % per depth
  at a true 0); the length bar flags only a real change.
- VA's draw shares are low (0.03–0.07), and its won games average 81–93 plies.
- Each step spans 3–5 generations and includes real progress as well as noise. So the bars are lenient: they flag only
  a conversion change larger than anything VA itself showed over 3–5 generations.

**Power (registered design, equal cost).** SEs scaled from arm VF's realised 800-pair paired SEs (12.4 / 12.2) to
2,400 pairs (7.2 at 256 / 7.0 at 100); normal approximation, depths independent. The effect is parameterised as
**VG's strength change per ten generations relative to VA** (δ, the same at both depths, as VG60 − VA60 would read it).
At equal cost VG<K> also has the saving's extra generations, worth +2.8 at 100 sims and +5.4 at 256 at VA's rate (1.45
VA generations, see the top), so the true primary contrast is δ + 2.8 / δ + 5.4.

| δ (per ten generations) | **Registered: equal cost, 2,400 pairs, LB > −20** P(HARM) / P(NO HARM) / P(NOT RESOLVED) | Previous version (equal generations, same pairs and margins) |
|---|---|---|
| −35 | **1.00** / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| −25 | **0.97** / 0.00 / 0.02 | 1.00 / 0.00 / 0.00 |
| −20 | 0.85 / 0.01 / 0.14 | 0.96 / 0.00 / 0.04 |
| −15 | **0.57** / 0.06 / 0.37 | 0.81 / 0.01 / 0.18 |
| −10 | 0.25 / 0.26 / 0.49 | 0.50 / 0.08 / 0.42 |
| −5 | 0.07 / **0.58** / 0.35 | 0.20 / 0.31 / 0.49 |
| 0 | 0.01 / **0.85** / 0.14 | 0.05 / 0.65 / 0.30 |
| +5 | 0.00 / 0.97 / 0.03 | 0.01 / 0.88 / 0.11 |
| +10 | 0.00 / 1.00 / 0.00 | 0.00 / 0.98 / 0.02 |

- **The table above is the low end of HARM power.** It adds the saving's worth as a continuous 1.45 VA generations
  with δ held fixed. K is an integer: at K = 62 VG has 2 extra generations and 12 generations of δ, so the true
  contrast is 2r + 1.2δ (r = VA's per-generation gain, 1.93 / 3.73); at K = 61 it is r + 1.1δ. Recomputed (same SEs;
  the reviewer of `cfb875b39` gets the same to rounding):

  | δ | continuous (the table) | K = 62 | K = 61 |
  |---|---|---|---|
  | 0 | 0.01 / 0.85 / 0.14 | 0.01 / 0.90 / 0.10 | 0.02 / 0.80 / 0.18 |
  | −5 | 0.07 / 0.58 / 0.35 | 0.06 / 0.61 / 0.32 | 0.11 / 0.47 / 0.42 |
  | −10 | 0.25 / 0.26 / 0.49 | 0.28 / 0.23 / 0.49 | 0.38 / 0.15 / 0.47 |
  | −15 | 0.57 / 0.06 / 0.37 | **0.67** / 0.03 / 0.29 | **0.74** / 0.02 / 0.24 |

  (P(HARM) / P(NO HARM) / P(NOT RESOLVED).) So P(HARM) at δ = −15 is 0.57 to 0.74 depending on the view and on K.
  Against a net −15 *at equal cost* the screen still has HARM power 0.81. No HARM trigger is registered on the
  equal-generation reading: over 800 pairs it would be a second look with poor operating characteristics (P(HARM)
  0.41 at δ = −15, a 4.9 % false alarm at δ = 0, the reviewer's figures), so it stays reported with its interval and
  no word.
- P(NO HARM) is 0.85 for a harmless change (δ = 0) and 0.58 at δ = −5 per ten generations (continuous view).
- **The price of the equal-cost design is HARM power:** 0.57 at δ = −15 (0.81 at equal generations), because the
  saving's extra generations offset part of a per-generation loss. That is the intended question: a per-generation
  loss the saving pays for is not harm at equal compute.
- NO HARM and HARM cannot both hold (at one depth that would need an interval narrower than 20).
- Adoption also needs (ii)–(iv), so P(ON | δ = 0) is below 0.85. The bank replay puts (ii) and (iii) inside their bars
  (14.5 %; 0.96 % true false rate).

## Stages and the interim

1. VA 51–60's registered costs exist; VA55's interim cells (the fork's) pass `anchor_rule.check`; the ladder files are
   the registered ones.
2. `run_VG` is built from run_VA's generations 0–50 by the lean prepare script.
3. VG51–55, each validated (below). Collect rate reported (COLLECT RATE OUT OF BAND outside [28 k, 40 k] simulations
   / s; no stop). **Interim (kept):** VG55 − VA55 on pairs [0, 400) (equal generations): **KILLED** if UB95 < −20 at
   both depths; no further generation is run and the consequence is OFF.
4. VG56–60, each validated; then **one generation at a time** under (a′): after each generation g ≥ 60 the driver
   prints the cumulative costs and either trains VG<g+1> or decides K (sealed in `k.json`); exit 13 if the stop is at
   VG60 or there is none by VG64.
5. VG<K>'s 24 chunk-pairs, VA60's chunks 16–23 and any of its chunks 8–15 not sealed; the fallback rung where needed;
   K re-derived and compared with `k.json`; every cell read re-checked by `anchor_rule.check`; the rule (word and the
   four adoption conditions). Then VG60's chunks 0–7 on the rung each depth was read on (the reported equal-generation
   reading), the direct match VG<K> vs VA60 (2 × 400 games per depth, each block checked and pooled; reported only),
   K re-derived again, every cell re-checked again, and the reported readings.

There is no early cost stop besides exit 13: the saving is read after VG<K> from the sealed stats, and an under-10 %
saving only turns adoption OFF.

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

- **VG60 − VA60 on pairs [0, 800), at equal generations: the mechanism reading** (VG60's chunks 0–7 on the rung each
  depth was read on; VA60's are the fork's). It carries the per-generation deficit in updates and positions that the
  primary pays back with extra generations.
- VG<K> − VA50 (gain from the fork point) and VA60 − VA50 on pairs [0, 800).
- The direct match VG<K> vs VA60 at both depths (2 × 400 games each), and its gap to the Stockfish reading.
- The equal-cost walk: every VG generation's registered cost and the cumulative costs against the target (`k.json`).
- The resign accounting per generation (resigned, triggered and tablebase-adjudicated shares; played-out wrong games
  with their Wilson interval, split into draws and wins for the resigning side; plies saved) and pooled, with the
  first-half / second-half split and a FALSE-RESIGN CAVEAT if the pooled Wilson upper bound exceeds the code's 0.05.
- The length distribution; rows and updates per generation and in total (VG 51–K against VA 51–60).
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
| 12 | INVALID (a generation or a cell is not the registered thing; K re-derived differs from `k.json`) |
| 13 | STOPPED: the equal-cost generation is outside 61–64 (a stop at VG60 — adoption is then already OFF through (ii) — or none by VG64); not retryable — a rerun derives the same K and stops again; the coordinator decides |

**For the coordinator's waiter (outside the bank).** Start `run_VG.sh` by absolute path once no `arms_*.pid` and no
`run_*/launcher.pid` in the bank names a live process and VFE's driver has ended (`VFE: finished`, `VFE: STOPPED`,
`VFE: INVALID` in `arms.log`, or its waiter has exited). Retry on rc 1, 3 or 8, bounded (8 attempts, 10 min apart);
stop on 0, 9, 12 or 13. The driver's lines start `VG:` in `arms.log`; pid file `arms_VG.pid`; launcher output
`launch_VG.out` (xmatch: `launch_xVG.out`); outputs in `run_VGnext/`, `run_VG/` and `run_x_VG_VA/`.

**Recovery.** No live-deployment change; everything is in the bank. A rerun after rc 1 / 3 / 8 resumes: sealed
generations, cells and direct blocks are skipped and only an unfinished cell is replayed; the walk re-derives K from
the sealed stats, so a rerun after a failure between generations resumes at the generation it needs. A failure
inside generation K after its collect sealed is finished by the rerun too: the walk calls `gens K K` before it
leaves, which runs the launcher (a no-op once K is sealed) and **validity through K**. Recovery is always a rerun of
the driver: never finish a VG generation by running the launcher by hand, because only the driver's `gens` runs the
validity check (the proof that resign took effect) for that generation.

## Cost

| Stage | Estimate |
|---|---|
| Prepare `run_VG` (lean copy, 1.34 GiB) | about 1 min, CPU / disk |
| VG 51–60: registered cost about 6.8 min a generation (VA's 7.99 less 14.5 %), plus VA's loop matches and gate waits (VA: phase compute 2.52 h over ten generations) | ≈ 2.3 h |
| VG 61–K (expected K = 62: two generations at the same rate) | **+ ≈ 28 min** |
| Interim cells (4 chunk-pairs × 4.74 min) | ≈ 19 min |
| VG<K> on 2,400 pairs (24 chunk-pairs) | ≈ 114 min |
| VA60 chunks 16–23 (always here) | ≈ 38 min |
| VA60 chunks 8–15 | 0 (the depth run sealed them; + ≈ 38 min only if one were missing) |
| VG60 chunks 0–7 on the read rungs (the reported equal-generation reading) | **+ ≈ 38 min** |
| Direct match (4 blocks; VF's took 23.8 min) | ≈ 24 min |
| Report | ≈ 2 min |
| **Total (K = 62)** | **≈ 6.7 h** (the previous version: 5.6 h) |
| **Total (K = 61**, one extra generation; a live outcome, see (a′)) | **≈ 6.5 h** |
| Each generation of K beyond 62 (up to the cap 64) | + ≈ 14 min |
| A fallback rung at 256 sims (VG<K> + VA60, 24 chunks each at 2.80 min) | + up to ≈ 2.2 h |

**Disk.** About 5.5 GB at K = 62: the lean copy (1.34 GiB, measured on run_VA: 0.91 GiB for generations 0–49, 0.43 GiB for
generation 50) plus about 0.35 GB per VG generation (VA's about 0.43 with 19 % fewer rows). No hard links or symlinks
into run_VA; the lean copy holds exactly what the loop reads (`prepare_run_VG.sh` header).

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; not installed; none launched)

| New file | Copied from | sha256 |
|---|---|---|
| `run_VG.sh` | `run_VFE.sh` (#1919's FIX round, `eaecc38b…`) | `da18433a863405932ac5dc47a909409f384d35132349b78ba179c82a99f50ed1` |
| `check_VG_ready.sh` (`REC_PR=1921`) | `check_VFE_ready.sh` (`2e84d68c…`) | `45f0bf059e20f87138860d8428249f347751815d7c4656e5a8675083b222e252` |
| `va_vg_rule.py` | new; imports `va_next_rule.py` and `deq_rule.py` (both unchanged) | `e465f54b02d1d4d582856b7295248de23b6e0c03600c002d475c6f712575ea18` |
| `launch_scratch_VG.sh` | `launch_scratch_VS.sh` (`3824949e…`) | `8c59c90f088517debde18d7cf5a28e13fad4812454a9e6643a44cb6ae500353f` |
| `prepare_run_VG.sh` | `prepare_run_VFE.sh` (lean, `56d0849d…`) | `3bb5e17b9c4705b161fb12cb57110a45b21f2842b0a575fa386d3bed66e40dfb` |

Re-stamped for the FIX round: `run_VG.sh`, `check_VG_ready.sh` and `va_vg_rule.py` changed (previous version
`e1b5048b…`, `e6265a67…`, `f7b2aad9…`); `launch_scratch_VG.sh` and `prepare_run_VG.sh` are unchanged. Re-stamped
again for FIX round 2: `run_VG.sh` only (the round-1 version was `45839f77…`); `check_VG_ready.sh` does not embed the
driver's hash (the driver embeds the check's), so the other four files keep their hashes.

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
  (reported only; VA's unchanged `launch_scratch_VA.sh xmatch` with XA=VG XB=VA XGEN=K XGEN_B=60, then
  `va_next_rule.py dcheck` and `blocks_rule.py pool`, as the fork and VF did) and the report. FIX round: after VG60
  the driver trains one generation at a time on `va_vg_rule.py k-step` (rc 10: train the next; rc 0: K decided and
  sealed; rc 13: exit 13), refuses a generation beyond VG64 on its own (exit 12), takes K from `k.json`
  (`va_vg_rule.py primary`) and then runs `gens K K` (FIX round 2: finishes and validates a K whose collect sealed
  before its train failed), re-derives K before the rule and before the report (`kstep`, INVALID on a disagreement),
  and plays VG60's chunks 0–7 for the reported equal-generation reading. No projection, no control selection.
- **`va_vg_rule.py`**: the equal-cost walk (`k-step`, `k-decide`, `primary`), the harm word on VG<K> − VA60 (2,400
  pairs, NO HARM LB95 > −20 at both depths, HARM UB95 < 0 at either), the four adoption conditions and the
  consequence (`FALSE_MAX = 0.025`, `CONV_LEN_MAX = 6.7`, `K_MIN, GEN_CAP = 61, 64`), the saving per generation, the
  pooled false-resign rate with its Wilson interval and halves, the per-generation resign accounting (label sources,
  wrong split), the conversion readings with their standard errors, the power table, and the reported-only readings.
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
- **The label-source replay** (`resign_labels.py.txt` in the source directory; the bank replay restricted to the
  registered rule, adding the resolution of every triggered game and the wrong split) ran as
  `python -I resign_labels.py <BANK> <OPENINGS> <OUT>` (lint venv, CPU, 2 cores, 57 s). sha256: script
  `cbbfe95317acaf8403ea6b22d2dd0fa1cbde21caa3490b1b56528c8bbdda360d`, output `resign_labels.json`
  `8b85d93d1582e15a7a61c7425d71ef7875acddcd67384f93426ae00f011cdeef` (two runs, identical output, the second after a docstring-only edit; its counts equal the bank
  replay's at −0.9 / N 1).

## Dry runs (CPU only, ≤ 2 cores, nice 19; stub banks; the real driver and rule file)

Rerun in full for the FIX round (equal-cost K, the 2.5 % bar, the +6.7 length bar, the new reported lines).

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
  chunks 8–15), with synthetic VA 51–60 `games.jsonl` (40 games each, the length report only). FIX round: VG61–64 fixtures equal to
  VG60's; new stub knobs for the wrong-game split, the tablebase share, late-generation plies and late wrong counts.

| Scenario | Result |
|---|---|
| Everything in place (VG plies 75, resigned share 0.6, 2 wrong per generation) | validity ok at every generation; interim CONTINUE; the walk prints VG 51–g cumulative 69.1 at VG60 → train VG61; 76.0 → train VG62; 82.9 → **K = 62** (sealed in `k.json`; re-derived before the rule and before the report, agreeing); VG63 never trained; VA60's chunks 0–15 reused, 16–23 played; VG62's 48 cells and VG60's chunks 0–7 played (never VG61's); 64 cells re-checked before the interim, 128 before the rule, 144 before the report; all 2,400 pairs in band; VG62 − VA60 +19.6 [+5.9, +33.4] / +31.2 [+17.0, +45.3] (stub fixtures); **NO HARM**; (ii) **saving 13.5 %** (VG 51–62 82.9 min over 12 generations, 6.91 a generation, vs 7.99); (iii) 24 / 3,072 = 0.0078, Wilson [0.0053, 0.0116], ≤ 0.025 OK, halves 0.0078 / 0.0078; (iv) draw +0.000 / +0.000, won-game plies +0.7 / −0.1, OK; **adoption ON**; the direct match VG62 vs VA60 (`g0062_VG_vs_VAg60_cs1.0`, four blocks) pooled as reported only; VG60 − VA60 on [0, 800) printed as the equal-generation reading; per-generation resign lines with tablebase-adjudicated share and the wrong split; stored rows VG / VA 0.983 in total; exit 0 |
| The depth run's VA60 cells absent | this driver plays VA60's chunks 8–23 (never 0–7); decides; exit 0 |
| VG plies 84 (cost 7.50 a generation) | cumulative 75.0 at VG60, 82.5 at VG61 → **K = 61**; VG62 never trained; VG61's cells and `g0061` direct match; saving 6.1 % → (ii) fails, **adoption OFF** |
| VG plies 86 (cost about 7.6) | the stop comes at VG60 → **exit 13** (STOPPED, not retryable); no VG61, no rule |
| VG plies 50 (cost about 5.3) | VG61–64 trained one at a time; cumulative 73.6 at VG64 → no stop by the cap → **exit 13**; no VG65, no rule |
| VG plies 60 (cost about 5.9) | cumulative 82.8 at VG64 → **K = 64** (the cap generation itself is allowed); saving 25.9 %; decides |
| VG61 alone at plies 120 | cumulative 79.0 at VG61, VG62 projected at VG61's cost farther → K = 61 (the projection uses the latest generation's cost) |
| `k-decide 78 4 80` / `70 7 80` / `77 7 80` | STOP (the tie) / CONTINUE / STOP |
| VG62 −20.8 [−34.7, −6.9] at 100 / −40.8 [−54.5, −27.0] at 256 | **HARM** (UB < 0 at one depth), adoption OFF, the negative-data-point line printed |
| VG62 −13.3 [−27.1, +0.5] at 100 | **NOT RESOLVED**, OFF |
| VG62 −3.2 [−17.0, +10.6] at 100 (LB just above −20) / −6.6 [−20.4, +7.2] (just below) | **NO HARM**, ON / **NOT RESOLVED**, OFF |
| VG60 far below VA60 (reported reading only) | the primary still decides: NO HARM, ON |
| 20 / 8 wrong of 256 played-out per generation (0.078 / 0.031) with NO HARM | (iii) fails, **adoption OFF** (the CAVEAT line at 0.078) |
| 2 wrong per generation in 51–55, 6 (4 draws) in 56–62 | halves 0.0078 / 0.0234; pooled 0.0169 ≤ 0.025, ON; VG60's line shows draws 4, wins 2 |
| Tablebase share 0.2 | the per-generation lines show tablebase-adjudicated 0.067 |
| VG62's draw share +0.029 at 256 / won-game plies +14.3 / **+6.8** at 256, with NO HARM | (iv) WORSE, **adoption OFF** (each) |
| VG55 far below VA55 (−138 / −90) | **KILLED**, no further generation, no `k.json`, adoption OFF |
| VG62 at 0.85 on e2050 | read on the fallback e2200; VG62, VA60 and VG60's chunks 0–7 play it |
| Resign flag accepted then ignored (settings say −0.9, no resign record, no resigned game) | **INVALID, exit 12** at VG51 |
| Resigned share 0.2 / played-out share 0.3 / a resigned game scored a win for the resigner / the record's count off by one | each **INVALID, exit 12** at VG51, naming its check |
| The collect ran threshold −0.8 / `sf_opponent_one_in` 10 / a non-registered key differing from VA's (at VG53, and at VG62 inside the walk) / a further `run_config.json` change / VA's pin | each **INVALID, exit 12**, naming its check |
| A depth-run VA60 cell with a wrong recorded net sha | **INVALID, exit 12**, before the interim |
| Loop failure at VG53 / at VG62 (inside the walk), then a rerun | exit 1 (no `k.json`), then exit 0 from the sealed generations; the rerun resumes the walk and seals K = 62 |
| FIX round 2: the launcher fails in VG62 **after its collect sealed `stats.json`**, then two reruns | exit 1 (no `k.json`); the rerun seals K = 62, then runs `VG to generation 62` and **validity through 62: ok**, decides (ON), exit 0; a third run agrees with the sealed `k.json`, exit 0 |
| STOP_ALL | exit 0 before anything runs |

**Mutants, all caught** (each turns its scenario's expectation into a failure; 34 in total):

- **rule (24):** **K from generations instead of cost** (always VG62: the plies-84 scenario then reads K = 62 and
  the plies-86 one decides instead of exit 13); **ties to the later generation** (`k-decide 78 4 80` → CONTINUE);
  **the cap ignored** (the driver's own VG64 guard then stops INVALID, exit 12, instead of exit 13); **the 5 % false
  bar** (0.031 then passes); **the length bar 8.5** (+6.8 then passes); the NO HARM margin −15 instead of −20; 1,600
  pairs instead of 2,400; each adoption condition dropped in turn ((i), (ii), (iii), (iv), and (iv)'s draw half and
  length half separately); HARM only at both depths; NO HARM at either depth; the saving bar lowered; simulations as
  100 × rows only; RATE 33,100 or c0 2.20 in the rule but not the record (the base scenario's exact saving line);
  every cell checked against ladder2's sha; the depth run's VA60 cells not reused; the kill threshold disabled; the
  band test over 800 pairs; the pooled false-resign interval over triggered instead of played-out games.
- **driver (10):** FIX round 2: **the `gens K K` line removed** (the reviewer's dead end reproduced: the rerun ends
  "REFUSED: VG62 is not sealed", exit 9); the cell re-check removed (the wrong-sha cell is read, exit 0); the resign-record checks removed
  (the ignored flag passes); each single check removed against its own scenario: resigned share, loss scoring, counts,
  played-out share, Stockfish keys off, other keys equal to VA's, `run_config.json` changes.

The full table (42 scenario rows, 34 mutant rows: the K-from-generations mutant against two scenarios) took 31.8 min
wall on 2 cores. The filled driver (`fill_vg.py 1921`) reran the base scenario: PASS. FIX round 2 reran the touched
paths on the fixed driver (base, K = 61 / 64, the late-cost K, exit 13 at VG60 and at the cap, the cap mutant, the
VG62 loop failure, the new collect-sealed failure and its mutant, the interim kill, HARM), all as expected, and the
filled driver's base scenario: PASS.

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

**The real readiness check** (filled, the re-stamped files, on a stub bank with the real pinned files, faked merge
test), 25 cases, each as expected: READY at baseline, with its own `arms_VG.pid`, `run_VG/launcher.pid` or `run_x_VG_VA/launcher.pid` live,
and at the end; NOT READY, naming the cause, for a live `arms_DEQ.pid`, `arms_VFE.pid`, `run_VA/launcher.pid` or
`run_VFE/launcher.pid`, a live bank script, VA60 unsealed, each of eight edited pinned files (`deq_rule.py`,
`va_vg_rule.py`, `va_next_rule.py`, `blocks_rule.py`, `launch_scratch_VA.sh`, `launch_scratch_VG.sh`,
`prepare_run_VG.sh`, the ladder3 openings), no `run_VAnext/rule.json`, a missing VA57 `stats.json` or `games.jsonl`,
the PR unmerged, an unfilled PR number, STOP_ALL.

**Not dry-run by the author:** a real loop at `4acb64300` resuming from a lean copy (the read set was checked by code
diff; if the loop needed an omitted file, VG51 fails with exit 1, retryable, and the file is still in run_VA). The
reviewer of `6185b4729` covered it on a stub (the loop script and nine library files byte-identical to `4acb64300`,
a tiny net on CPU): a whole copy and a lean copy of a three-generation run each resumed two generations with resign on
with identical weights, averages, games, statistics and presentation histograms; the same stub showed the resign-on
path's records and loss scoring as registered, and the batch divergence the playthrough paragraph now states. Also not
dry-run: the real
prepare script against the real bank (it would write into the bank while the depth run is live); the real direct
match (VA's launcher and `blocks_rule.py` are the unchanged files the fork and VF ran).

## Confounds and limits

- **The pin.** VG runs at `4acb64300`, 294 commits after VA's pin. Switches off, the two pins were identical up to
  metadata (VS10's A1); the CUDA collect path is covered by diff review only (VS10 record, "Pin").
- **Equal cost by the registered basis, not by wall clock.** K matches #1919's registered cost (simulations at a
  fixed rate plus a fixed 1.95 min per generation), not measured GPU time; VG's extra generations also pay the fixed
  per-generation overhead, which the basis counts. Generations are whole, so the match is to within half a
  generation's cost (at K = 62 the expected overshoot is about 2 min of 79.9).
- **K depends on VG's own game lengths**, which depend on VG's net. It does not depend on any strength reading, so it
  cannot select a favourable stopping point; a net whose games lengthen gets fewer generations, as it should at
  equal cost.
- **Fewer updates per generation, fewer late positions and the label-source change are confounded by
  construction.** NO HARM covers all three; HARM cannot say which caused it. The reported VG60 − VA60 (equal
  generations) shows the per-generation picture beside the equal-cost primary.
- **A gross-harm screen.** NO HARM excludes about −20 or worse at equal cost, not a smaller loss; HARM power is 0.57
  at δ = −15 per ten generations (see Power).
- **(iv)'s thresholds come from 3–5-generation steps between VA nets**, not single generations, and VA63's cells
  were still being sealed when they were fixed (1,200 / 1,000 games).
- **A time-separated control.** VA51–60 were trained before VG. The rungs are node-limited, so box drift touches
  timings, not readings.
- **Cells from different sessions.** VA60's chunks 0–7 are the fork's, 8–15 the depth run's (or this run's), 16–23
  this run's.
- **The trained-on outcomes of wrongly resigned games are flipped** (about 1 % of resigned games by the replay; 161
  of the replay's 250 were draws, 89 wins for the resigning side), and 61 % of games carry a net-written outcome
  instead of a played-out one (18 % tablebase-labelled instead of 43 %).
- **VG51's training window** includes VA50's rows, collected without resign.
- **One trajectory and one seed per arm.**

## Verdict (2026-12-12): **NO HARM**, adoption **ON**, by the registered rule

The driver ran 2026-12-11 17:37:48 → 2026-12-12 01:09:57 EST (7.54 h) in one attempt (`run_VG  attempt 1 rc=0`). An
empty `launch_VG_driver.out.rechained_1437` (0 lines) is in the bank. The driver logged no INVALID, no exit 13, no
failed generation attempt, no retry, no COLLECT RATE OUT OF BAND (every generation 33.6–36.2 k simulations / s) and no
FALSE-RESIGN CAVEAT.

- VG 51–62 trained, and each generation passed validity: games 3,840, full-ply share 0.2456–0.2497, value-head ratio
  0.25, resigned share 0.590–0.628 (band [0.30, 0.85]), played-out share of triggered games 0.094–0.118 (band [0.06,
  0.14]), every resign key at its registered value, cross-checked against VA's same generation.
- The interim (VG55 − VA55, pairs [0, 400)) said CONTINUE.
- **K = 62** by (a′): VG 51–g cumulative registered cost 68.1 (60), 74.8 (61), 81.5 (62) against VA 51–60's 79.9;
  VG63 projected at VG62's cost (88.2) would be farther. Sealed in `run_VGnext/k.json` at 21:21:08 and re-derived,
  agreeing, before the rule and before the report. cum_K / target = 1.021.
- Both nets were in band on the deciding rungs over all 2,400 pairs, so no fallback rung was played. 128 sealed cells
  were re-checked before the rule and 144 before the report; none was replayed.
- `run_VGnext/rule.json` reads word NO HARM, all four conditions true, consequence ON.

**The word, mechanically.** The rule's first clause that holds:

- UNREAD: no (both depths read on the deciding rung).
- HARM (UB95 < 0 at either depth): no. The upper bounds are +17.6 and +30.0.
- **NO HARM (LB95 > −20 at both depths): yes.** The lower bounds are −9.4 at 100 sims and +2.0 at 256.

**Adoption (c), all four hold → ON:**

| | Condition | Bar | Realised | Holds |
|---|---|---|---|---|
| (i) | word at equal cost | NO HARM | NO HARM | ✔ |
| (ii) | saving per generation | ≥ 10 % | **14.9 %** (VG 51–62 6.79 min a generation against VA 51–60's 7.99) | ✔ |
| (iii) | pooled played-out false-resign rate | ≤ 2.5 % | **31 / 3,207 = 0.97 %**, Wilson 95 % [0.68 %, 1.37 %] | ✔ |
| (iv) | conversion vs Stockfish, both depths | draw ≤ +0.012, won-game plies ≤ +6.7 | draw −0.002 / −0.004; won-game plies −3.3 / −1.8 | ✔ |

**Registered consequence (verbatim, (c)):** "**Resign joins the base recipe ("ON") only if ALL four hold; otherwise it
stays off ("OFF")**". All four hold, so resign joins the scratch loop's base recipe. The record's opening paragraph
still applies: this is "**not a strength claim**", and "hard resign in the production loop is still the owner's call,
and this record does not make it."

### How the numbers were checked

I re-derived every deciding number and every reported Stockfish and direct-match reading (not the loop matches or the
outside − direct gap) from frozen copies of the sealed files with `rederive_vg.py`
(standard library only; it imports no bank rule file and implements the estimators from this record's definitions). It
read 144 cells (VG62 and VA60 × 24 chunks × 2 depths; VG60 and VA50 × 8 × 2; VG55 and VA55 × 4 × 2), the four direct
blocks' per-game logs, and VA 51–60's and VG 51–62's collect `stats.json`, `games.jsonl` and train manifests. Before a
cell is read the script checks: its recorded net sha equals the net's sealed `model_avg.pt` sha (hashed from the bank:
VG62 `25dc9841…`, VA60 `9f645786…`); its openings sha is ladder3's (`88f57a51…`) for the depth run's and this run's
cells and ladder2's (`c557de6f…`) for the fork's and extension 3's; its pair offset, pair count and `go nodes 4096`;
both colours of every pair; and, in every contrast, the same opening id for a pair id in both nets. No cell name exists
in two read directories. VA60's 24 chunks came from the fork (0–7), the depth run (8–15) and this run (16–23), as
registered. Each input copy was hashed against the bank original (684 files, 0 mismatches).

**Result: everything reproduces.** Every number in the driver's lines agrees with the re-derivation to the printed
precision. Nothing failed to reproduce.

| Deciding reading (VG62 − VA60, 2,400 pairs, equal cost) | Driver (`arms.log`, 00:04:26) | Re-derived (delta method) | Re-derived (pair bootstrap, 4,000) |
|---|---|---|---|
| 100 sims vs e1750: VG62 / VA60 score | 0.558 / 0.552 | 0.5582 (+40.6) / 0.5524 (+36.5) | |
| **100 sims: VG62 − VA60** | **+4.1 [−9.4, +17.6]**, SE 6.9 | +4.10 [−9.35, +17.56], SE 6.87 | [−9.40, +17.63] |
| 256 sims vs e2050: VG62 / VA60 score | 0.654 / 0.633 | 0.6540 (+110.6) / 0.6328 (+94.6) | |
| **256 sims: VG62 − VA60** | **+16.0 [+2.0, +30.0]**, SE 7.1 | +16.01 [+2.02, +30.00], SE 7.14 | [+1.89, +29.73] |
| K / VG 51–62 cumulative cost / target | 62 / 81.5 / 79.9 | 62 / 81.53 / 79.87 | |
| (ii) saving | 14.9 % (simulations alone 19.8 %) | 14.94 % from `stats.json`, 14.94 % from `games.jsonl` rows and plies (19.76 %) | |
| (iii) false resign | 31 / 3,207 = 0.0097 [0.0068, 0.0137] | 31 / 3,207 = 0.0097 [0.0068, 0.0137], counted from `games.jsonl`; `stats.json` counts equal in every generation | |
| (iv) 100 sims (4,800 common games) | draw −0.002, won-length −3.3 | VG62 D 0.044 / VA60 0.046; won games 2,573 of 86.78 plies / 2,540 of 90.07 | |
| (iv) 256 sims (4,800 common games) | draw −0.004, won-length −1.8 | VG62 D 0.056 / VA60 0.060; won games 3,005 of 89.17 plies / 2,894 of 91.00 | |

From `games.jsonl` the script also confirmed that every resigned game (28,042) was not played out, triggered at a value
≤ −0.9 and was scored a loss for the resigning side.

### Reported only (decides nothing)

Every row of the table except the outside − direct gap was re-derived (the direct pentanomials from the per-game logs,
equal to each block's `results.jsonl`); all agree with the driver's lines.

| Reading | Pairs | 100 sims (e1750) | 256 sims (e2050) |
|---|---|---|---|
| Interim VG55 − VA55 (CONTINUE) | [0, 400) | −51.2 [−83.6, −18.7] | +4.7 [−28.8, +38.2] |
| VG60 − VA60 (equal generations, the mechanism reading) | [0, 800) | +13.3 [−11.0, +37.6] | +25.2 [+1.2, +49.3] |
| VG62 − VA50 (gain from the fork point) | [0, 800) | +4.8 [−18.5, +28.1] | +50.7 [+26.5, +74.9] |
| VA60 − VA50 (VA's 51–60 gain) | [0, 800) | +19.3 [−5.0, +43.6] | +37.3 [+13.3, +61.2] |
| Direct VG62 − VA60 (2 × 400 games per depth, seeds 2026120602 / 2026120603; pentanomials 90/30/196/20/64 and 100/42/147/36/75) | 400 | +27.0 [+5.1, +49.1] | +24.4 [+0.7, +48.3] |
| Outside − direct gap (driver) | | −22.9 [−48.2, +3.0] | −8.3 [−36.3, +18.8] |

- **By arithmetic on the same cells,** VG62 − VA60 on [0, 800) is (VG62 − VA50) − (VA60 − VA50) = **−14.5 at 100 sims
  and +13.4 at 256**. The 2,400-pair reading (+4.1 / +16.0) is higher at 100 sims, so pairs [800, 2400) read above
  the first 800 there. Not resolved either way; it is the same uncertainty the interval states.
- **The direct match reads higher than the Stockfish reading at 100 sims** (+27.0 against +4.1); the gap is not
  resolved. It is self-play on a different opening book and decides nothing.
- Loop matches (the driver's lines, not re-derived; 100 sims, 200 pairs): steps against the previous generation 51–62
  sum to +32.3 (VG55's step was −28.7); the averaged net beat its raw final in every generation (+49.9 to +232.8); vs_back5 at 256 sims +52.5 (51), +21.7
  (56), −3.5 (61); vs generation 1 400 / 400 (saturated; the driver prints `None`).

### Mechanism: what resign changed in the data

**Measured** (`rederive_vg.json`; VA 51–60 against VG 51–62, pooled):

| Reading | VA 51–60 | VG 51–62 | Bank replay prediction |
|---|---|---|---|
| games | 38,400 | 46,080 | |
| triggered share of games | — | 0.678 (0.666–0.700 per generation) | 0.678 |
| resigned share (outcome written by the net's value read) | 0 | 0.609 (0.590–0.628) | 0.610 |
| tablebase-adjudicated share of games | 0.432 (0.416–0.452) | 0.183 (0.161–0.195) | 0.183 |
| natural end (mate, rules) share of games | 0.568 | 0.209 | |
| share of **stored rows** by label source: tablebase / natural / resign | 0.505 / 0.495 / 0 | 0.263 / 0.192 / 0.544 | |
| self-play draw share | 0.098 | 0.095 | |
| plies after book, mean (q10 q25 q50 q75 q90) | 91.1 (53 72 91 108 127) | 72.9 (37 50 69 91 112) | |
| — resigned games | | 64.5 (35 46 61 80 98); per-generation median trigger ply after book 58–62 | |
| — tablebase-adjudicated games | 105.9 (80 89 102 118 136) | 105.3 (77 87 100 117 138) | |
| plies saved (the collect's estimate, per generation) | — | 0.178–0.206 | |
| stored rows per generation | 86,461 | 69,523 (ratio 0.804) | 0.81 |
| optimizer updates per generation | 320.9 | 261.6 (ratio 0.815) | ≈ 261 |
| rows / updates in total (VG 51–62 against VA 51–60) | 864,606 / 3,209 | 834,271 / 3,139 (0.965 / 0.978) | 0.97 |
| collect seconds per generation | 353–377 | 273–314 | |
| registered cost per generation, min | 7.88–8.21 | 6.59–6.91 | 6.83 |
| wrong played-out triggers: draws / wins for the resigning side | — | 24 / 7 (77 % draws) | 161 / 89 (64 % draws) |
| false-resign rate, first half (51–55) / second half (56–62) | — | 1.04 % / 0.91 % | 0.96 % true rate |
| train WDL loss after the phase | 0.598–0.645 | 0.688 (51), then 0.744–0.766 | rises by composition |
| held-out value NLL after the phase (each arm's own set) | 0.547–0.774 | 0.692–0.803 | rises by composition |

- **The realised rule matched the replay almost exactly.** Triggered, resigned and tablebase shares are within 0.001
  of the bank replay of VA's games; the saving (14.9 %) is 0.4 points above the replay's 14.5 %.
- **Where the cost went.** Resigned games end at a median of 61 plies after book; VA's median game is 91. Only plies
  before the 6-man boundary can be cut, and tablebase-adjudicated games that did reach it are the same length in both
  arms (105.3 against 105.9). Simulations fell 19.8 %; the registered cost fell 14.9 % because the fixed 1.95 min per
  generation does not shrink.
- **Where the training signal went.** About 20 % fewer rows and updates per generation; at equal cost the two extra
  generations returned 96.5 % of the rows and 97.8 % of the updates. Half of VA's rows carried a tablebase-exact
  outcome; in VG 26 % do, and 54 % carry an outcome the net's own search declared (about 1 % of those wrongly, by the
  played-out sample).
- **No sign of the predicted drift.** The registration said a real value effect would show as the value head becoming
  less confident in decided positions, with the triggered share falling over generations. It did not fall (0.666 at
  VG51, 0.691 at VG62), and the false-resign rate did not climb (1.04 % → 0.91 %).
- **Value losses are not comparable across arms.** VG's rows lack most near-certain late positions, and each arm's
  held-out set is its own generation's games. VG's higher train and held-out value losses are what the registration
  predicted from composition alone; they say nothing about value strength.
- **The registered harm channel did not appear.** Against Stockfish VG62's won games are shorter than VA60's (−3.3 /
  −1.8 plies, about 3.4 / 2.0 SE) and its draw share is not higher (−0.002 / −0.004).

**Conjecture (not measured here).** The removed plies are mostly the stretch between a decisive advantage and the
6-man boundary, where the value target is near ±1 and the search target is low-information, so dropping them costs
little per update; the saved compute bought two more generations, which returned almost all the updates. That would
explain cheaper with no measurable harm. Nothing in this run separates the three confounded changes (fewer late rows,
fewer updates per generation, net-written labels), and no per-row information measure was taken.

### Limits

- **Single-generation endpoints on each side.** The deciding intervals cover match noise only. The later interleaved
  record registered τ ≈ 10 Elo of snapshot noise per net as its planning value
  ([interleaved arms VE / VW](2026-12-11-rl-scratch-gumbel-interleaved-arms-ve-vw.md), Power). With τ = 10 on each
  of VG62 and VA60 the 95 % spread becomes ±1.96 × √(SE² + 2τ²) ≈ ±31: +4.1 [−26.7, +34.9] at 100 sims and +16.0
  [−15.0, +47.1] at 256. Under that model the 100-sim lower bound would sit below −20. The registered rule does not
  include τ and the word stands as registered; the illustration says how far the word extends from these two snapshots
  to the recipes.
- **VA60's own standing among its neighbours.** On pairs [0, 1600), VA63 − VA60 reads −5.3 [−21.5, +11.0] at 100 sims
  and +27.3 [+10.1, +44.6] at 256 ([VFE verdict](2026-12-11-rl-scratch-gumbel-arm-vfe-equal-rows.md)); on [0, 400),
  VA60 − VA55 is −5.8 / +17.5. VA60 may sit low among VA's 256-sim snapshots, which would favour VG at 256. This is
  not measured for VG62 against any other VA net.
- **NO HARM + cheaper is not "stronger".** NO HARM excludes a loss of about 20 Elo or more at equal cost for these two
  nets. It does not exclude a smaller loss, and the positive point estimates (+4.1 / +16.0; +13.3 / +25.2 at equal
  generations) are not a claim that resign makes the net stronger. The 256-sim interval excludes zero, but the rule has
  no strength word and the 100-sim one does not.
- **The interim at generation 55.** VG55 − VA55 at 100 sims read −51.2 [−83.6, −18.7]: its upper bound was 1.3 Elo
  above the −20 kill line, and the kill needed both depths (256 read +4.7). VG55's own loop step against VG54 was −28.7.
  By VG60 / VG62 the 100-sim reading was +13.3 / +4.1 (different pair sets). Whether VG55 was a one-snapshot dip is not
  established; the loop's own step match read VG55 − VG54 −28.7 [−61.1, +3.2] (not resolved).
- **What the false-resign sample covers.** Only the played-out tenth of triggered games (3,207 of 31,249), chosen by a
  per-game roll independent of the search, so it estimates the wrong-trigger rate of triggered games. "Wrong" means the
  triggering side did not lose when **VG's own net** played it out in the collect's regime (100-sim full plies, 16-sim fast plies); it is not a perfect-play judgement, and
  a game saved by an opponent's self-play error counts as wrong. The threshold is fixed at −0.9 and was not
  recalibrated per generation; a net whose values move later could change both the rate and the saving. Nothing here
  measures the label error in the 28,042 resigned games beyond that sample's rate.
- **Conversion is read against node-limited Stockfish rungs** (e1750 / e2050 at `go nodes 4096`), on the bars fixed
  from VA's 3–5-generation spread; it does not test endgame technique against stronger opposition.
- **The direct match and the outside reading disagree at 100 sims** by 22.9 Elo (not resolved).
- **Confounds as registered:** VG ran at VS10's pin `4acb64300` (A1 identity switches-off with VA's pin); VG51's
  window included VA50's rows (collected without resign); VA 51–60 were trained earlier; VA60's cells come from three
  sessions; one trajectory and one seed per arm.
- **Run length.** 7.54 h against the record's ≈ 6.7 h at K = 62: VG 51–55 83.7 min, interim 20.8, VG 56–60 80.5, VG
  61–62 38.0, primary cells + re-check + rule 163.1, VG60's reported cells 41.2, direct match + report 24.3.
- **A rule-file nit (no effect).** `va_vg_rule.py`'s `consequence()` docstring says "(iii) pooled false-resign rate <=
  5 %"; the code (`FALSE_MAX = 0.025`) and this record use 2.5 %, and 2.5 % decided.

### Coordinator decision (not part of the verdict)

The queued three-line interleaved run ([VA / VE / VW, generations 68–79](2026-12-11-rl-scratch-gumbel-interleaved-arms-ve-vw.md))
runs as registered, **without resign**, so its three lines stay comparable with each other and with VA's history.
Resign joins the scratch main-line recipe at the next registration after that run. Whether to enable hard resign in
the **production** loop remains the owner's decision; this record is evidence for that decision, not the decision.

### Reproduction

Inputs were copied read-only from the bank to a scratch directory; the script ran on the copy (CPU only, 2 cores, nice
19, the lint-ci-pin Python 3.13):

```bash
python -I rederive_vg.py <scratch copy of the inputs> rederive_vg.json > rederive_vg.log
```

Bank directory `analysis_vg_verdict_20261212/` (read-only; `SHA256SUMS` sha256
`36b2a6001c5e931caa7565e64e1d8a0714d1f7099d350ef2ab4a7155b2a88029`):

| File | sha256 |
|---|---|
| `README.txt` | `cc453584cbb01678b78273026d49b62036bbd1636b9d03202093e2aec372f8f7` |
| `inputs_sha256.txt` (684 input files with bank-relative paths) | `583734d3a878561d1c75c9be1c5c6335510d929fc86121a9abf97050558fe017` |
| `rederive_vg.json` | `589cd71e4fa2f200cb62e5a9d63fdaee6425137d9d73bfd123784f0510b18070` |
| `rederive_vg.log` | `46e58c65e65db8a3fdc4f99ec1bb6a41b06b41bba6a4d0178b53724afc40f361` |
| `rederive_vg.py` | `eb6547e9a4267099d641327ec9c85954753a7c9d4af048447a18bf70a36b5241` |
| `vg_arms_log_lines.txt` (the 333 ` VG: ` lines of `arms.log`) | `b354a744f9114bc79f8eafefeeff9431b460769d6520e02299c1dd7e37555320` |
