# 2026-12-08: RL — ladder 2: does the loop's self-play gain transfer to an outside opponent? (registered; not launched)

Bank: `rl-scratch-gumbel-20261206`. Writes only the new `run_ladder2/`. It runs **after run 2 (arm Q) has ended**, from
[the equal-compute / arm Q record](2026-12-08-rl-scratch-gumbel-equal-compute-and-arm-q.md). Its readiness check refuses
while any other bank driver runs. Nothing is launched by this record; the coordinator starts the driver by hand.

Parents:

- [the outside anchor](2026-12-08-rl-scratch-gumbel-outside-anchor-sf.md), whose settings, pin, Stockfish binary,
  validity check and interpretation guide this record reuses unchanged;
- [the VA extension](2026-12-08-rl-scratch-gumbel-va-extension.md) (STILL IMPROVING, by direct self-play matches);
- arm D's verdict record (PR #1875, in review), whose `analysis_d_mech/ladder_d.py` computed the readings below.

## Why

The loop's verdicts are read from **direct self-play matches** between nets of the same loop. "STILL IMPROVING" for
VA21 → VA26 rests on them. Through Stockfish the same five generations read near zero. Arm D's ladder analysis
(`analysis_d_mech/ladder_d.log`) paired the morning ladder's VA21 cells with arm D's VA26 cells on the 100 opening pairs
both have (chunk c0 of `main200.jsonl`):

| VA26 − VA21 | through Stockfish e1600 (100 pairs) | direct, pooled 800 games |
|---|---|---|
| 100 sims | +12.2 [−57.6, +82.0] | **+92.0 [+68.3, +116.5]** |
| 256 sims | +9.8 [−69.3, +88.9] | **+78.2 [+55.6, +101.4]** |

The intervals overlap and the outside estimates are near zero. The sample cannot say whether five generations of
self-play gain show up against an opponent outside the loop. That is the most important open question for the loop:
if the gain does not transfer, every self-play verdict so far measures something narrower than strength. This record
settles it with enough games.

Arm D's own reading through Stockfish (200 pairs) is also unresolved: D26 − VA26 +6.2 [−42.5, +55.0] at 100 and
+44.6 [−17.4, +106.7] at 256, against the direct pooled +30.0 [+5.6, +54.8] and +44.5 [+22.1, +67.4].

## Hypothesis, control, the ONE deciding yardstick

- **Hypothesis (transfer).** VA26 is stronger than VA21 against Stockfish at both depths, not only against VA21.
- **Alternative.** The self-play gain is (mostly) specific to the loop's own nets: VA26 − VA21 through Stockfish is
  much smaller than the direct reading.
- **Control.** VA21 itself, on the same opening pairs, the same opponent and the same seed: the statistic is a paired
  difference by opening pair.

**Deciding yardstick: VA26 − VA21 through Stockfish, per depth and combined** (`ladder2_rule.py report`, run by the
driver). Elo(VA26 vs SF) − Elo(VA21 vs SF) at each depth, against the same rung, paired by opening pair over all 800
pairs (the outside anchor's `lincomb`, delta method). The driver logs the line `ladder 2 rule (mechanical): <word>`.

### Words, per depth (first that holds)

1. **OUTSIDE GAIN**: LB95 > 0.
2. **NO OUTSIDE GAIN**: UB95 < +40, i.e. less than about half the direct readings (+92.0 / +78.2).
3. **NOT RESOLVED** otherwise.

A resolved gain smaller than +40 (e.g. [+5, +35]) reads OUTSIDE GAIN: a resolved gain is a gain. The ratio line
(below) then shows how much of the direct reading it is.

### Combined line (the owner's rule: a strength claim needs both depths outside error bars)

| 100 sims ↓ / 256 sims → | OUTSIDE GAIN | NO OUTSIDE GAIN | NOT RESOLVED |
|---|---|---|---|
| OUTSIDE GAIN | TRANSFERS | MIXED (outside gain at 100 sims only) | NOT RESOLVED |
| NO OUTSIDE GAIN | MIXED (outside gain at 256 sims only) | DOES NOT TRANSFER | NOT RESOLVED |
| NOT RESOLVED | NOT RESOLVED | NOT RESOLVED | NOT RESOLVED |

(`ladder2_rule.py dtable`.) Registered cases (`ladder2_rule.py table`):

| case | VA26 − VA21 at 100 [LB95, UB95] | at 256 [LB95, UB95] | 100-sim word | 256-sim word | combined |
|---|---|---|---|---|---|
| 1 | [+10, +60] | [+10, +60] | OUTSIDE GAIN | OUTSIDE GAIN | TRANSFERS |
| 2 | [+5, +35] | [+10, +60] | OUTSIDE GAIN | OUTSIDE GAIN | TRANSFERS |
| 3 | [-20, +30] | [+10, +60] | NO OUTSIDE GAIN | OUTSIDE GAIN | MIXED (outside gain at 256 sims only) |
| 4 | [-30, +20] | [+10, +60] | NO OUTSIDE GAIN | OUTSIDE GAIN | MIXED (outside gain at 256 sims only) |
| 5 | [-30, +20] | [-25, +35] | NO OUTSIDE GAIN | NO OUTSIDE GAIN | DOES NOT TRANSFER |
| 6 | [-30, +20] | [-40, +15] | NO OUTSIDE GAIN | NO OUTSIDE GAIN | DOES NOT TRANSFER |
| 7 | [-20, +60] | [-15, +65] | NOT RESOLVED | NOT RESOLVED | NOT RESOLVED |
| 8 | [+10, +60] | [-30, +20] | OUTSIDE GAIN | NO OUTSIDE GAIN | MIXED (outside gain at 100 sims only) |
| 9 | [-60, -5] | [-50, +10] | NO OUTSIDE GAIN | NO OUTSIDE GAIN | DOES NOT TRANSFER |
| 10 | [-15, +45] | [+10, +60] | NOT RESOLVED | OUTSIDE GAIN | NOT RESOLVED |

A depth gets no word if either VA21 or VA26 lacks all 800 pairs or is SATURATED by the anchor's rule.
The combined line then reads NO WORD. The D26 comparison has its own coverage requirement.

### What each outcome means (pre-stated)

- **TRANSFERS**: self-play matches remain the loop's fast yardstick. Ladder cells confirm verdicts after the fact:
  the trio's cells are banked on these 800 pairs, so a later net costs only its own cells.
- **DOES NOT TRANSFER**: every further arm's **deciding** reading moves to the ladder: the arm's net against the
  banked control cells on the same pairs, 1,600 games per depth, 16 cells, **≈ 0.6 GPU-h per arm**; a contrast
  between two new nets costs ≈ 1.2 GPU-h. The self-play verdicts so far (the VA extension's STILL IMPROVING, arm D's
  STRONGER, run 1's and run 2's words) are annotated "self-play only" in their records.
- **MIXED**: at the depth that transferred, self-play stays the fast yardstick. At the other depth, deciding readings
  move to the ladder (8 cells, ≈ 0.3 GPU-h per arm), and the self-play verdicts are annotated "outside gain at
  <depth> only". A strength claim still needs both depths.
- **NOT RESOLVED**: nothing changes, and the question is recorded as open. No automatic extension. Another 800 pairs
  of the trio on this design would cost ≈ 1.85 GPU-h; that needs its own record.

### Second pre-stated reading (same games; does NOT change arm D's registered verdict)

**D26 − VA26 through Stockfish**, with arm D's words applied to the two intervals: WORSE / STRONGER / DEPTH TRADE /
DEEPER-ONLY / NO GAIN / NOT RESOLVED, clauses and margins exactly as `d_rule.py rule`. `ladder2_rule.py` carries the
clauses as `d_words`. Running `ladder2_rule.py dcheck <bank>` shows they agree with `d_rule.rule` on 4,761 interval pairs (0
disagreements). It is reported with its own word. Arm D's verdict (STRONGER, by direct matches) stays as registered.

## Design

### Nets (playing weights, pinned by sealed sha256)

| net | role | weights | sha256 | games per depth |
|---|---|---|---|---|
| VA21 | deciding trio | `run_VA/loop/gen_0021/train/model_avg.pt` | `d1733d10…` | 1,600 |
| VA26 | deciding trio | `run_VA/loop/gen_0026/train/model_avg.pt` | `b1442231…` | 1,600 |
| D26 | deciding trio (second reading) | `run_D/loop/gen_0026/train/model_avg.pt` | `af4a150e…` | 1,600 |
| VA30 | second tier, reported only | `run_VA/loop/gen_0030/train/model_avg.pt` (run 1) | read from its sealed manifest | 800 |
| Q26 | second tier, reported only | `run_Q/loop/gen_0026/train/model_avg.pt` (run 2) | read from its sealed manifest | 800 |
| V16 | second tier, the link to the morning ladder | `run_V/loop/gen_0016/train/model.pt` (raw, as the ladder played it) | `b16af5ef…` | 800 |

A second-tier net whose manifest does not seal its playing weights (e.g. Q26 if arm Q is killed) is **skipped with a
logged line**, not a failure. A trio net whose sealed sha differs refuses the run (exit 9).

### Our side and the opponent: the outside anchor's frozen settings

Every cell is one `scripts/bt4_node_odds_match.py` process at the ladder's pin `e1ee5c606` (`run_anchor/PIN`, its
detached worktree), exactly as `run_anchor.sh`, `anchor_D.sh` and `anchor_Q.sh` play:

- our side: the loop arenas' search (`c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold`),
  temperature 0.1, no root noise, strict Syzygy, cold tree per move;
- Stockfish `run_anchor/bin/stockfish` (sha `2764e7ef…`), one thread, 16 MB hash, the production Syzygy pair, a cold
  search per move, `go nodes 4096`, the strength limiter (`UCI_LimitStrength` + `UCI_Elo`);
- threefold, 600 plies after the opening, both colours per opening pair; SF processes 8, torch threads 2.

### Rungs

- **100 sims: the frozen e1600 rung.** Banked scores there are 0.52–0.58 for these nets, which is informative.
- **256 sims: a stronger rung chosen by a small pre-stated calibration.** At e1600, VA26 scores 0.786 and D26 0.826,
  close enough to saturation to waste games (the per-pair SD of the Elo difference rises from about 356 to 404).
  - Calibration: VA26 at 256 sims, the 20 pairs of `run_anchor/cal20.jsonl` (disjoint from the deciding sample), 40
    games per candidate, against **e1750, e1900 and e2050**, seed 2026120813.
  - Rule (`ladder2_rule.py select`): the candidate whose score is nearest 0.5 **among those in [0.25, 0.75]**; a tie
    goes to the stronger rung. It is written once to `run_ladder2/calibration.json` before any deciding cell.
  - **Fallback**: if no candidate scores in [0.25, 0.75] (or a calibration cell is missing), 256 sims play the frozen
    e1600 rung. It is not saturated by the anchor's rule; the cost is wider intervals (half-width ≈ 28 instead of
    ≈ 25 at 800 pairs).
- e1900 is one of the anchor's own rungs. e1750 and e2050 are built exactly like its e-rungs (Threads 1, Hash 16,
  Syzygy, `UCI_LimitStrength=true`, `UCI_Elo` N, `go nodes 4096`); `ladder2_rule.py` adds them to the anchor's
  in-memory ladder so that `anchor_rule.py check` (unchanged) validates their cells. At these labels the limiter's
  pick depth (1 + skill level) may not complete within 4,096 nodes; then Stockfish picks at its last completed depth.
  The setting is still fixed and the same for every net.

Within each depth, the nets face the same Stockfish setting. If calibration selects a different rung at 256 sims,
the contrast (a256 − b256) − (a100 − b100) changes both search depth and opponent strength. A shared rating offset
cancels within each depth, while net-by-opponent interactions can still change the contrast. The deciding reading
compares nets within each depth.

### Openings: a new pre-registered sample from the same book

- The book is the ladder's: the 4,000-row EVAL split (`rl-run1-pilot/openings/eval.jsonl`, sha `1d3d13ed…`), 4,000
  distinct rows. `main200.jsonl` used 200 of them and `cal20.jsonl` 20.
- `ladder2_rule.py openings` draws **800 rows without replacement by `random.Random(2026120812)` from the 3,780 rows in
  neither main200 nor cal20**, kept in the drawn order. **Disjoint** from every opening the ladder played (0 shared ids
  with main200 or cal20). The book's two sources are represented as in the book (book 1: 93.0 % of the sample, 93.1 %
  of the book).
- `run_ladder2/ladder2_800.jsonl`, sha256 **`c557de6fe4e514101672d39feeb6eae2cddecf81affe12b6d8640710185759af`**. The
  driver writes it from the book and refuses unless the sha matches.
- Every net plays the **same pairs** at the same seed (2026120814): chunk c*k* = pairs [100*k*, 100*k* + 100). The
  trio plays chunks c0–c7 (800 pairs, 1,600 games per depth); the second tier plays c0–c3 (400 pairs, 800 games), the
  trio's first 400 pairs. Because the sample is drawn in random order, each chunk is a random subset of the book.

### Size (from the banked paired cells)

`size.py` (CPU, banked games rows). The per-pair correlation between two nets on the same opening is about zero
(ρ −0.11 to +0.06): the limiter's randomness dominates, so pairing buys little and the variance is set by each cell.

| banked pair | per-pair SD of the Elo difference | pairs for a 95 % half-width of 25 |
|---|---|---|
| VA26 − VA21, 100 sims, e1600 (100 pairs) | 356 | 780 |
| D26 − VA26, 100 sims, e1600 (200 pairs) | 352 | 761 |
| VA26 − VA21, 256 sims, e1600 (scores 0.77) | 404 | 1,003 |
| D26 − VA26, 256 sims, e1600 (scores 0.79–0.83) | 448 | 1,232 |

At a rung scoring near 0.5 the 256-sim cells behave like the 100-sim ones (SD ≈ 355). **800 pairs per net per depth
(1,600 games)** gives a half-width of about 24.7 at 100 sims and about 25 at the calibrated 256 rung (about 28 if the
fallback e1600 is used). That is why the 256 rung is calibrated rather than left at e1600: at e1600 the same half-width
would need about 1,000–1,230 pairs.

## Reported only (pre-stated; none of these changes a word)

- each cell's score and Elo vs its rung (or the saturated one-sided bound);
- **the ratio of outside to direct gain** for VA26 − VA21 and D26 − VA26 at each depth, with a percentile bootstrap
  interval (2,000 resamples, seed 2026120815): the ladder's opening pairs resampled together for both nets, the direct
  match's pairs resampled from its pentanomial. Direct files: `run_x_VA_VA` 100-sim blocks; `run_VA/arenas/
  g0026_vs_back5_s256` + `run_x_VA_VA` 256-sim block 2; `run_x_D_VA` blocks;
- **per-chunk estimates** of VA26 − VA21 and D26 − VA26 at each depth (8 chunks of 100 pairs), with **Cochran's Q
  test for chunk heterogeneity**. The morning and afternoon cells split strongly by chunk (D26 − VA26 at 256: +107.8 on
  c0, −10.6 on c1). There the chunks were fixed strides of the book; here they are random subsets played at different
  times. Heterogeneity can reflect drift during the run or differences among the sampled openings;
- the **between-net contrasts across depths** (VA26 vs VA21, D26 vs VA26, D26 vs VA21). If both depths use e1600,
  this compares depth gains directly. With different rungs, the report labels it a contrast across depths and opponents;
- **each net's own depth gain**: if the 256 rung is e1600 (fallback), directly; otherwise bridged by an offset
  Elo(VA26 vs e1600 at 256, arm D's banked 400 games) − Elo(VA26 vs the 256 rung, the 40-game calibration cell). This
  assumes the VA26 offset applies to that net and has wide sampling uncertainty (about ±120 on 40 calibration games);
- second tier, on pairs [0, 400): VA30 − VA26, VA30 − VA21, Q26 − VA26, Q26 − D26, VA26 − V16, VA21 − V16;
- V16 at 100 sims vs e1600 on the new sample beside the morning ladder's 400 games on main200 (same net, rung and
  sims: the opening-sample shift).

## Caveats

- **The opponent is randomised.** The limiter's Skill uses a time-seeded PRNG, so a replayed cell differs move for
  move. The per-game rows are banked, so a correction re-analyses the same games.
- **The Elo labels are nominal.** `UCI_Elo` is calibrated by Stockfish's authors at a time control, not at 4,096
  nodes. Only differences between nets against the same rung are read.
- **A difference through an opponent is not a direct Elo difference.** Non-transitivity is the point of the question,
  so "outside gain < direct gain" is a finding about the loop, not an error in either ruler.
- **One loop seed per arm.** VA21 → VA26 is one trajectory.
- The nets play the loop arenas' search, not a tuned play search. That is the regime the loop's verdicts are read in.

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; none launched)

| file | sha256 | role |
|---|---|---|
| `run_ladder2.sh` | `0af351cff194d97e3ffee4d7c170125253acdd2320df9fb511cce325768b0331` | driver (pins `check_ladder2_ready.sh`) |
| `check_ladder2_ready.sh` | `4a8a7396a80e925a3babac1840e6e83afbb80b577941f3388afca45b9c92755c` | readiness (`REC_PR=1877`) |
| `ladder2_rule.py` | `50f62394bddaf0b2b08cc6f44446b428a9109d5ce2d19685a667d2f9c071dd08` | nets, rungs, openings, calibration rule, plan, words, report |
| `anchor_rule.py`, `d_rule.py` | `e0eb86a7…`, `e34c8f90…` | unchanged, imported |

**The command** (the coordinator runs it once run 2 has ended; never started automatically):

```bash
cd <bank> && setsid nohup ./run_ladder2.sh >> launch_ladder2.out 2>&1 < /dev/null &
```

**Readiness** (`check_ladder2_ready.sh`, before every cell) refuses unless:

- `ladder2_rule.py`, `anchor_rule.py` and `d_rule.py` are the registered files;
- run 1 has finished, and run 2 has ended (its "arm Q finished" line or its "arm Q KILLED" line);
- this PR is merged;
- no `STOP_ALL`; no other bank driver, launcher or bank script runs (only `arms_ladder2.pid` is exempt);
- the pin worktree is at `e1ee5c606`, clean, with a built extension; the Stockfish binary and `cal20.jsonl` are the
  ladder's; the trio's manifests name the registered shas; both Syzygy directories exist;
- no dry-run override (`LADDER2_FAKE_MERGED`) on the registered bank.

**The driver** verifies the check's sha256 at start and refuses its dry-run overrides (`LADDER2_DRY`, `LADDER2_OUT`,
`LADDER2_FAKE_MATCH`, `LADDER2_READY`, `LADDER2_PY`) on the registered bank (exit 9, before writing anything). It
plays the calibration, freezes the rung, then the trio chunk by chunk (both depths, every net, then the next chunk,
so a stop leaves balanced cells), then the second tier. A cell is the unit of resume: DONE only after `anchor_rule.py
check` passes; a cell without DONE is moved aside to `.partial_<UTC>` and replayed whole. The GPU gate and the match's
own gate (rc 8, up to 20 retries) are the ladder's. `STOP_ALL` stops it between cells. Exit codes: 0 done or
STOP_ALL; 1 a match or the report failed; 3 not ready; 8 GPU not idle; 9 refused; 12 INVALID cell.

**Banked observations** (rule 4): every cell's `games_<cell>.jsonl` (pair id, colour, result, per game),
`settings_<cell>.json`, PGN and summary, beside `calibration.json`, `report.txt` and `report.json`.

**Recovery.** It writes only `run_ladder2/` and lines in `arms.log`. Rollback = delete `run_ladder2/` (owner). It
touches no live yaml, production run or shared input.

## Cost (from banked cell wall times)

Arm D's ladder played 8 cells of 200 games in 18 min including gates: ≈ 2.0 min a cell at 100 sims, ≈ 2.6 at 256.

| part | cells | ≈ GPU time |
|---|---|---|
| calibration (3 × 40 games at 256) | 3 | 0.06 h |
| deciding trio (3 nets × 2 depths × 8 chunks) | 48 | 1.85 h |
| second tier (3 nets × 2 depths × 4 chunks) | 24 | 0.9 h |
| **total** | 75 | **≈ 2.8 h** |

Against a stronger 256 rung games may run somewhat longer. If the run must be shortened, the second tier is cut
first (to chunks c0–c2, or dropped), never the trio.

## Dry runs (CPU only; stub banks, a fake match that writes the real match's files, the real driver, rule and check)

| scenario | exit | result |
|---|---|---|
| VA26 ahead at both depths | 0 | calibration SELECTED; OUTSIDE GAIN ×2 → TRANSFERS; second reading, ratios, chunks with Cochran Q, depth gains, second tier and the V16 link all printed |
| VA26 = VA21 at both depths | 0 | NO OUTSIDE GAIN ×2 → DOES NOT TRANSFER |
| ahead at 256 only | 0 | MIXED (outside gain at 256 sims only) |
| small difference | 0 | NOT RESOLVED at 100, OUTSIDE GAIN at 256 → NOT RESOLVED |
| every calibration score above 0.75 | 0 | FALLBACK e1600; per-net depth gains on the same rung |
| VA30 and Q26 not sealed | 0 | 16 cells skipped with a logged line each; the rest reads |
| a trio cell recorded at 257 sims (mutant) | 12 | INVALID from `anchor_rule.py check`: `ours.sims` |
| a trio cell with `UCI_Elo` 1700 (mutant) | 12 | INVALID: `opponent options` |
| a trio cell with another openings sha (mutant) | 12 | INVALID: `openings sha256` |
| a calibration cell with a wrong option (mutant) | 12 | INVALID; no `calibration.json` written, no deciding cell played |
| one cell's DONE removed, driver rerun | 0 | that one cell moved aside and replayed; nothing else replayed |
| `STOP_ALL` present | 0 | stops before anything |
| not ready | 3 | refused before anything |

**Rule mutants** (against the registered case table): deciding on 256 sims only → 3 rows change (3, 4, 10 →
TRANSFERS); margin removed (NO OUTSIDE GAIN = anything not a gain) → 2 rows (7, 10); margin at 0 → 6 rows (3–6, 8, 9).

**Override refusals** (a copy whose registered-bank constant points at a scratch directory): each of the five
overrides → exit 9, nothing written; a missing check file → exit 9.

**Override refusals, continued.** A `check_ladder2_ready.sh` that is not the registered file → exit 9.

**Readiness check** (a stub bank, the PR faked merged): READY; and READY when run 2 ended by its KILLED line. Each of
these was caught: PR unmerged; run 2 not ended; run 1 not finished; `ladder2_rule.py` or `d_rule.py` changed by one
byte; D26's manifest naming another sha; another stage's live `launcher.pid`; `STOP_ALL`; a placeholder PR number.

Installed in the bank and run read-only on 2026-12-08, the check is NOT READY for exactly the expected reasons: run 1
is live (its pid file, its launcher and driver), run 1 and run 2 have not ended, and PR 1877 is unmerged. The pin,
Stockfish binary, `cal20.jsonl`, both Syzygy directories, the three registered files and the trio's sealed shas
passed.

## Confounds

- One loop seed per arm; the limiter's randomness; nominal labels (Caveats).
- The 256-sim rung is chosen on VA26's own calibration games (other openings, other games). It sets the scale; the
  deciding statistic is a difference on the main sample, so the choice does not bias it.
- If the depths use different rungs, between-depth diagnostics can reflect net-by-opponent interactions.
- Ladder 2 runs after run 2; nothing else changes the nets it plays (all sealed).
