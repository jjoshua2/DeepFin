# 2026-12-13: RL — run VFE2: arm VFE's fast-move setting (full-search share 0.125, 7,680 games) against the main line at equal registered cost after VL2, generations 116–151 (registered; ran 2026-12-13 17:32 → 2026-12-14 08:00; **READ 2026-12-14: F NOT RESOLVED, main line CONTINUED IMPROVEMENT** — F138–141 − VH148–151 −5.4 [−22.1, +11.4] at 100 sims vs e2200, −4.2 [−20.4, +11.9] at 256 vs e2500, mean of depths −4.8 [−16.3, +6.7]; VH148–151 − VH115 +37.1 [+20.3, +53.9] / +38.0 [+21.7, +54.4]; the main line continues from VH151 unchanged, full-search share 0.25)

> **Verdict (2026-12-14)** is the last section of this record. F NOT RESOLVED by the registered rule: neither depth's
> interval excludes zero, and the mean of depths is −4.8. The main line continues from VH151 unchanged; the full-search
> share stays 0.25 at 3,840 games. Main line CONTINUED IMPROVEMENT at lr 5e-4 (+1.1 Elo a generation). Whether VL2's lr
> drop bought a step or a slope is still not separated: there is no 1e-3 control.

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator installs the apparatus and queues the
driver behind run VL2 ([record](2026-12-12-rl-scratch-gumbel-larger-net-vl.md), Amendment 1). The driver refuses to
start until VL2 has finished with a sealed decision naming an `s256x8` net, and while any other bank stage or driver is
running.

**What this decides.**

1. **F − M:** whether the main line adopts arm VFE's setting: half the full-search share (`--full-prob 0.125`, was
   0.25) and twice the games (`--games 7680`, was 3,840), so a generation stores about the same rows as M's from twice
   as many games and costs about 1.32× as much. F trains as many generations as fit M's 36-generation registered cost
   (expected K ≈ 27).
2. **The main line M** advances 36 generations (116–151) whatever F reads.

**Why this run exists.** Arm VFE was the strongest unresolved lead of the recipe arms
([record](2026-12-11-rl-scratch-gumbel-arm-vfe-equal-rows.md)): VFE60 − VA63 at equal cost +36.9 [+20.3, +53.5] at 100
sims, +8.0 [−9.3, +25.4] at 256 — NOT RESOLVED. That read was one generation-block of a fork without resign, the EMA
average or the exact-once sampler. The main line now carries all three (VI's VE recipe + arm VG's resign). VFE2 re-tests
the setting on today's recipe, at equal registered cost, against the same start net, through Stockfish at both depths.

**Hypothesis.** At equal registered cost, F's last four generations are stronger than M's last four at both depths
(more distinct games for the same rows; fewer generations).
**Control.** M: the same start net, the same recipe, interleaved by least cumulative cost on the same GPU.
**Yardstick.** F(115+K−3 … 115+K) − M(148–151), pooled over VI's four 400-pair blocks, at 100 and 256 sims against the
Stockfish ladder rung chosen by the registered pilot; VI's arm words (below).

## Departures from, and decisions left to, the coordinator

Each is also in the hand-back. None changes a registered decision silently.

1. **Disk: the run does not fit as the bank stands.** The registered start check (`va_vfe2_rule.py need-gib`) asks for
   **56.9 GiB** at the first start (M 36 × 0.58 + F 30 × 0.60 + the lean copy 8.0 + the 10 GiB floor). The bank had
   75.5 GiB free at 03:23 on 2026-12-13 with VL2 at generation 83 of 115 on both lines. VL2's remaining ≈ 65
   generations at 0.58 GiB leave **≈ 38 GiB** when VL2 ends. **Short by ≈ 19 GiB: the driver will refuse with exit 9
   (not retryable) unless the coordinator frees space first.** The record does not choose what. Candidates, measured
   read-only: `run_VL2next/bringup` (27 GiB: the VL and FL replays, unused since VL2's gate read BRING-UP SHORT)
   and the stopped `run_VLnext` (1.9 GiB). Nothing here deletes anything.
2. **The lean copy keeps the carried EMA states of generations 68–114** (47 × 122 MiB ≈ 5.6 GiB of the 8.0), as
   `prepare_run_VL.sh` does for `run_VH`. The loop pin's `build_weight_average` reads only generation g−1's state, so
   the older ones are probably never read — but "probably" is not GPU-proven, so they are kept. Dropping them is a
   coordinator decision (it changes the prepare's sha and needs a GPU-proven F116).
3. **Cost is count-based, from each generation's own sealed records, not wall time** (as VL2): no benchmark stage.
   `cost = sims / 35,500 / 60 + 1.19 + updates × 0.1421 / 60` minutes, with
   `sims = 100 × policy_rows + 16 × (games × mean_plies_after_book − policy_rows)` (stats.json) and `updates` from the
   train manifest. The constants are VL2's (#1919's basis). The same net on both lines, so the basis is shared.
4. **Cells cost more than the brief's 2.8 h**: deciding cells 2.53 h + the start net M115 on 12–16 chunks 0.95–1.26 h +
   pilot 0.63–0.95 h = 4.1–4.7 GPU-h (table under Cost).
5. **F's validity with resign at 7,680 games is not proven on a real artefact** (no such generation exists). Its bands
   are kept wide and honest (below): full-ply share [0.110, 0.135] (VFE's own band); resigned share [0.15, 0.90]; played-out
   share [0.06, 0.14]. Measured shift of the share by resign: +0.0013 (VA 0.2472 → VG 0.2484; VE 0.2471 → 0.2485), so F
   with resign is expected at ≈ 0.124–0.126, ≈ 0.009 inside the upper edge.
6. **Held-out losses are each line's OWN held-out rows**, not common rows. A common-rows evaluation needs a GPU pass that
   has never run in this apparatus; VI's precedent (own held-out, reported only) is followed. Reported only.
7. **The pilot reuses VL2's pilot chunks 18–19** (pairs 1,800–1,999, never a deciding cell anywhere) and starts at VL2's
   chosen rung. VL2's pilot cells are never reused (net names differ).
8. **Only VI's VE recipe is supported**: VL2's main line is VE; VW's branch in `prepare_run_VL.sh` is dropped.
9. **VL2 adopting VL (`main_line_next` = VL<K>, an `s384x10` net) → exit 9.** This run continues an `s256x8` line only;
   the coordinator decides what to run on the larger net.
10. **The main-line word decides nothing mechanical** (reported with its registered word, as in VI).
11. **The re-derivation of VL2's `rule.json` is float-exact** and needs the same interpreter VL2's rule ran under; both
    run under the production venv's python.

## Lines and settings

| Line | Run dir | Net | Generations | Recipe |
|---|---|---|---|---|
| M | the run VL2's decision names: `run_VE` (VE115) or `run_VH` (VH115) | `s256x8` | 116–151 | exactly the flags `launch_scratch_VL2.sh` gave that line: VI's VE recipe + arm VG's resign; VH also `--lr 5e-4 --reapply-optimizer-hparams` |
| F | `run_VFE2` (lean copy of M's run at 115, `prepare_run_VFE2.sh`) | `s256x8` | 116 … 115+K (≤ 151) | M's flags + `--full-prob 0.125 --games 7680` |

**VL2's decision, read mechanically** (`va_vfe2_rule.py vl2-decision`). At its first start the driver requires, in
order: the line `VL2: finished: …` in `arms.log`; `run_VL2next/rule.json` and `start.json` parse; VL2's main line was
VE; `main_line_next` follows from VL2's own words by VL2's registered consequence (VL HELPS/ADOPT → VL<K>; else VH
HELPS/ADOPT → VH115; else VE115); it is VE115 or VH115; and `va_vl2_rule.decide` re-derives the identical `rule.json`
from VL2's sealed cells and generations. Any failure → **exit 9** (not retryable). `start.json` pins M, the start
net, M115's `model.pt` and `model_avg.pt` sha256 and VL2's `rule.json` sha256 across restarts. At the first start it
also refuses if M's run holds anything beyond 115 or `run_VFE2` / `run_VFE2.partial` exists.

**F's change in `run_config.json`.** The real format is `run_VFE`'s fourth change,
`{"full_prob": {"was": 0.25, "now": 0.125}, "games": {"was": 3840, "now": 7680}}`. `run_VFE2` inherits M's five
recorded changes (VA's three, VE's one, then resign for VE or VH's lr/reapply/resign change), F's first launch adds the
sixth (`--allow-config-change` once); after that it must hold exactly six. M's run must hold exactly five, always.

**Pins.** Loop `4acb64300` (`rl-scratch-gumbel-pin-vs10`; every VL2 generation ran there). Ladder `e1ee5c606`
(`scratch-anchor-pin-e1ee5c606`). The readiness check verifies both worktrees before every phase and cell: HEAD at the
pin, no tracked edits, built extensions.

## The equal-cost schedule

Before every training phase `va_vfe2_rule.py next` computes each line's cumulative registered cost from its own sealed
generations from 116 (formula in Departures 3). The line with the **least cumulative cost** among the open ones trains
next; **ties M, F**. M closes at 36 generations. Once M has closed, F trains generation n+1 only while
`|cum_n + cost_n − T| < |cum_n − T|` (T = M's 36-generation cost; cost_n = F's last generation's cost as the predictor).
**K** = the F generation count whose cumulative cost is nearest T (ties to the earlier), sealed in `k.json`, re-derived
before the rule (exit 12 on disagreement). **K < 4 → F UNREAD.** F also closes at its false-resign stop or at 36.

Measured per-generation costs: M (VE80 6.778, VE81 6.676 min, from their sealed records); F estimated 8.8 min (arm
VFE's realised 10.68–10.86 min without resign × resign's measured shrink of the simulations, 0.787, on the same
updates). Ratio ≈ 1.32 → **K ≈ 27** (the dry run's hybrid F stub gives 8.81 min and K = 27).

## Yardstick and the deciding cells

- **Cells:** each read line's **last four generations** (M148–151; F(115+K−3) … F(115+K)) on VI's four stratified
  400-pair blocks — offset j = 0…3 plays VI's block of generation 76 + j (chunks (0, 1, 8, 9), (2, 3, 10, 11),
  (4, 5, 12, 13), (6, 7, 14, 15)) — at both depths. **M115 plays all 16 chunks** for the main-line word (VL2's cells of
  it reused where the rung is VL2's).
- **Each cell** (the driver, `run_cell`), at the ladder pin:

  ```
  python -u scripts/bt4_node_odds_match.py --checkpoint <net>/train/model_avg.pt --checkpoint-sha256 <its seal>
    --openings openings_ladder3/ladder3_2400.jsonl --openings-sha256 88f57a51… --pair-offset <100·chunk> --pairs 100
    --sims <100|256> --lc0-nodes <rung nodes> --seed 2026120814 --draw-rule threefold --max-plies 600 --device cuda
    --lc0-cmd run_anchor/bin/stockfish --lc0-procs 8 <rung engine options> --opponent-name SF_<rung>
    --pgn-event scratch-vfe2 --gumbel c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold
    --syzygy <production pair> --eval-max-batch 4096 --torch-threads 2 --out-dir <cell> --label <cell>
  ```
  then `va_next_rule.py check` (VI's `anchor_rule.check`) on the cell; every cell read is re-checked twice more before
  the rung choice and before the rule.
- **Rung:** one per depth, fixed by a never-reused **pilot**: each read line's final net (M151, F(115+K)) plays chunks
  18–19 starting at VL2's chosen rung; the walk moves one rung stronger while the mean pilot score is above 0.5 and weaker
  while below, ending at a bracket or the ladder's end. The chosen rung is the played one whose mean is nearest 0.5
  (ties: the stronger). Sealed in `rungs.json` before any deciding cell; re-derived and compared twice (exit 12).
  Band [0.25, 0.75] as VI.
- **Estimator:** VI's — mean over the four blocks of the per-block paired difference, SE = √(Σ SE²) / 4; the mean of
  depths paired across depths (`anchor_rule.lincomb`), pooled the same way.

### Rule (pre-committed, mechanical)

The exact command (the driver runs it after the last deciding cell, the re-checks and the K / rung re-derivations):

```
python -I va_vfe2_rule.py rule run_VFE2next <bank>
```

**F − M:** VI's arm words unchanged (`va_vi_rule.arm_word`), preceded by two states:

| Word | Condition |
|---|---|
| STOPPED (false resign) | F's false-resign stop fired (F's pooled played-out-wrong Wilson LB > 0.025) |
| UNREAD | K < 4, a block's cells missing, or a line outside [0.25, 0.75] at the chosen rung |
| HELPS | LB95 > 0 at both depths |
| ADOPT | mean-of-depths point > **+5** and neither depth's UB95 < 0 (an operating choice; **no strength claim**) |
| HARM (at this horizon) | UB95 < 0 at either depth |
| NOT RESOLVED | otherwise |

**The main line:** M148–151 − M115 with VI's main-line words (`va_vi_rule.main_word`: CONTINUED IMPROVEMENT /
PLATEAU (UB95 < +20 at both depths) / NOT RESOLVED). Decides nothing mechanical.

**Consequence (registered, every outcome):**

| F word | Consequence |
|---|---|
| HELPS or ADOPT | the main line continues from **F(115+K)** with F's setting (`--full-prob 0.125 --games 7680`) |
| NOT RESOLVED, HARM, UNREAD, STOPPED | the main line continues from **M151** unchanged; F's setting is not adopted |

`rule.json` records the words, the diffs, `K_F`, the rungs, `main_line_next` and the consequence; the driver's last line
is `VFE2: finished: VFE2 rule (mechanical): F <word>; main line <word>; next main-line net <net>`.

The words at their boundaries (`va_vfe2_rule.py words LB100 UB100 LB256 UB256`; the CLI uses the midpoint as the mean of
depths, the rule the paired estimate):

| [3, 37] | [2, 36] | +19.50 | HELPS | CONTINUED IMPROVEMENT |
| [-5, 29] | [1, 35] | +15.00 | ADOPT | NOT RESOLVED |
| [-0.5, 33] | [-0.5, 34] | +16.50 | ADOPT | NOT RESOLVED |
| [-12, 22] | [-10, 24] | +6.00 | ADOPT | NOT RESOLVED |
| [-14, 20] | [-17, 18] | +1.75 | NOT RESOLVED | NOT RESOLVED |
| [-20, 14] | [3, 37] | +8.50 | ADOPT | NOT RESOLVED |
| [-30, 4] | [-12, 22] | -4.00 | NOT RESOLVED | NOT RESOLVED |
| [-40, -6] | [-5, 29] | -5.50 | HARM | NOT RESOLVED |
| [-12, 24] | [-17, 18] | +3.25 | NOT RESOLVED | NOT RESOLVED |
| [5, 39] | [-20, 14] | +9.50 | ADOPT | NOT RESOLVED |
| [20, 54] | [-36, -2] | +9.00 | HARM | NOT RESOLVED |
| [-15, 19.99] | [-15, 19.99] | +2.49 | NOT RESOLVED | PLATEAU |
| [-17, 27] | [-17, 27] | +5.00 | NOT RESOLVED | NOT RESOLVED |

**Reported only:** every contrast split by ladder3 half; each line's registered cost and pooled false-resign rate; the
mechanism readings (below); wall hours by stage from `arms.log`; every generation's validity line.

**Mechanism readings (registered, reported only;** per line, mean [min, max] over its generations from 116):
games; stored full-search rows (= policy rows); rows per game; mean game plies; mean plies after book; resigned share;
played-out share of triggered games; updates; window rows; share of generation g−1's rows presented twice; own held-out
policy CE and value NLL; collect + train wall minutes; rows per collect + train minute (≈ per GPU-minute); registered
cost.

## Power (simulated with the rule as computed: `power_sim.py`)

The deciding contrast is always four blocks against four blocks, whatever K is (K ≥ 4), so the generation counts
(M 36, F ≈ 27) enter only through that design. Pair-only SE per depth: VI's 8.55 / 8.83. Snapshot noise τ = 10 per
net (VI's TAU_REG) for both lines: a four-block contrast carries (τ_F² + τ_M²) / 4. κ = the snapshot noise's
correlation across depths. 200,000 draws per row.

**F − M (VI's arm_word): true difference equal at both depths; snapshot spread sqrt(tau^2 + tau^2) / 2 = 7.1 per depth**

| true | kappa | P(HELPS) | P(ADOPT) | P(HELPS or ADOPT) | P(HARM) | P(NOT RESOLVED) |
|---|---|---|---|---|---|---|
| -20 | 1 | 0.000 | 0.004 | 0.004 | 0.782 | 0.214 |
| -20 | 0 | 0.000 | 0.001 | 0.001 | 0.844 | 0.155 |
| -10 | 1 | 0.001 | 0.054 | 0.055 | 0.414 | 0.531 |
| -10 | 0 | 0.000 | 0.030 | 0.030 | 0.460 | 0.510 |
| -5 | 1 | 0.003 | 0.139 | 0.143 | 0.237 | 0.620 |
| -5 | 0 | 0.001 | 0.104 | 0.104 | 0.264 | 0.632 |
| +0 | 1 | 0.014 | 0.283 | 0.297 | 0.114 | 0.589 |
| +0 | 0 | 0.004 | 0.259 | 0.263 | 0.124 | 0.612 |
| +5 | 1 | 0.045 | 0.455 | 0.500 | 0.046 | 0.454 |
| +5 | 0 | 0.020 | 0.477 | 0.497 | 0.049 | 0.454 |
| +10 | 1 | 0.118 | 0.586 | 0.705 | 0.015 | 0.280 |
| +10 | 0 | 0.070 | 0.666 | 0.736 | 0.016 | 0.248 |
| +20 | 1 | 0.427 | 0.520 | 0.946 | 0.001 | 0.053 |
| +20 | 0 | 0.365 | 0.605 | 0.971 | 0.001 | 0.028 |
| +30 | 1 | 0.791 | 0.205 | 0.996 | 0.000 | 0.004 |
| +30 | 0 | 0.767 | 0.232 | 0.999 | 0.000 | 0.001 |

**The main line M(148-151) - M115 (VI's main_word): true gain equal at both depths; snapshot spread sqrt(tau^2 / 4 + tau^2) = 11.2 per depth (one start net)**

| true gain | kappa | P(CONTINUED IMPROVEMENT) | P(PLATEAU) | P(NOT RESOLVED) |
|---|---|---|---|---|
| +0 | 1 | 0.049 | 0.443 | 0.509 |
| +0 | 0 | 0.013 | 0.338 | 0.649 |
| +10 | 1 | 0.184 | 0.184 | 0.632 |
| +10 | 0 | 0.097 | 0.097 | 0.806 |
| +20 | 1 | 0.444 | 0.048 | 0.508 |
| +20 | 0 | 0.342 | 0.013 | 0.645 |
| +30 | 1 | 0.729 | 0.008 | 0.264 |
| +30 | 0 | 0.673 | 0.001 | 0.326 |
| +45 | 1 | 0.957 | 0.000 | 0.042 |
| +45 | 0 | 0.953 | 0.000 | 0.047 |
| +60 | 1 | 0.998 | 0.000 | 0.002 |
| +60 | 0 | 0.998 | 0.000 | 0.002 |

The brief's expectations (true 0 → 0.30 ADOPT-or-HELPS; +10 → 0.70; +20 → 0.95; HARM at 0 → 0.11) are reproduced.

## Validity: every generation of every line (consumer-side)

After every phase the driver runs `va_vfe2_rule.py valid <line> <g>` (exit 13 on any failure), and after the schedule
and inside the rule every line is re-validated through its last sealed generation. Per generation g (M at
`run_<M>`, F at `run_VFE2`):

- value head applied, ×0.25, realised ratio 0.25 on every update; `realised_w_wdl` 0.25;
- `model_avg.pt` sealed and the average record's sha256 equal to it;
- train and collect at the loop pin, clean;
- collect settings sims 100, fast_sims 16, `full_prob` (M 0.25 / F 0.125), procs 6, `games` (M 3,840 / F 7,680),
  `fast_value_rows` off; the built `SearchConfig` the same; **`stats.json` games equal the setting**;
- every stored row a 100-sim full-search row with a policy target;
- **realised full-ply share** rows / (games × mean plies after book) in **M [0.235, 0.265], F [0.110, 0.135]**;
- window [g−1, g], `window_rows` = Σ (stored − held-out rows); architecture `models/s256x8.json`;
- realised lr [lr, lr] and value-head lr [lr/4, lr/4] (lr = 1e-3 for VE, 5e-4 for VH, on both lines);
- train restored g−1's raw `model.pt`; collect played g−1's `model_avg.pt`; no warmup ramp;
- exact-once, presentations 2, snapshot at update 125, realised `scheduled_exact_once` with every window row drawn once;
- EMA (decay 0.996, start share 0, every update) carried from g−1's sealed state, `total_updates` = g−1's + updates
  (F116 carries M115's state, copied whole by the prepare);
- resign: every key at its registered value in the collect settings and in `stats.json`'s resign record; the record's
  games equal the line's games; `games.jsonl` resigned / triggered / played-out counts equal the record's; every resigned
  game not played out, at or below the threshold, scored a loss for the side that triggered; **resigned share in
  [0.15, 0.90]**, **played-out share of triggered in [0.06, 0.14]**;
- `run_config.json` changes exactly VL2's five for M's line (M) or those five + F's one (F);
- against M115 (same pin): train settings identical; collect settings identical (M) or differing in `full_prob` and
  `games` only, at 0.125 / 7,680 (F); the resign and Stockfish keys new at the pin all present at their values.

**False-resign stop** (each line): pooled played-out-wrong over its generations from 116; Wilson LB95 > 0.025 →
**M: exit 13** (the run stops); **F: F stops** (no more F generations; F's word STOPPED (false resign); M continues and
the main-line word is still read).

## Stages

| Stage | What | Seal |
|---|---|---|
| −1 | VL2's decision (exit 9 if none usable), M115 sealed and last, nothing called `run_VFE2`, disk need | `start.json` |
| 1 | `run_VFE2` from M's 0–115 (lean; `prepare_run_VFE2.sh`) | `run_VFE2/prepared_from_M115.json` |
| 4 | the equal-cost loop | `k.json` |
| 5 | pilot (walks), re-check, rung | `rungs.json` |
| 6 | deciding cells, re-checks, rung / K re-derived, rule | `rule.json` |
| 7 | reported readings | `arms.log` |

(Stage numbers are VL2's; VL2's stage 0, bring-ups and gate are removed.)

## Readiness, exit codes, waiter, recovery

**Readiness** (`check_VFE2_ready.sh`, before every phase and cell; its sha256 is checked by the driver at start): the
launcher, prepare and rule files are the registered ones, and so are `va_vl2_rule.py`, `va_vi_rule.py`,
`va_next_rule.py`, `deq_rule.py`, `ladder2_rule.py`, `anchor_rule.py`, the ladder3 file and `models/s256x8.json`; both
pin worktrees at their pins, clean, extensions built; VL2's `rule.json` parses; this PR merged; no STOP_ALL; no other
bank stage running (no live `run_*/launcher.pid` except `run_VFE2`'s — **the main line's run dir is not exempt**; no live
`arms_*.pid` except `arms_VFE2.pid`; no other process running a bank script).

| Code | Meaning |
|---|---|
| 0 | done, or STOP_ALL |
| 1 | a phase or cell failed with free disk at or above the floor; a schedule, plan, rule or report step that cannot be computed — retryable |
| 3 | not ready; a second driver running; memory short (< 20 GiB available before a phase) — retryable |
| 8 | GPU not idle through every retry — retryable |
| 9 | refused input, **not retryable**: VL2 has no usable sealed decision (unfinished, stopped, no or unreadable `rule.json`, words and `main_line_next` disagreeing, its re-derivation differing, VL<K>); M's run beyond 115, or `run_VFE2` / `run_VFE2.partial` existing at the first start; a prepare refusal or a leftover `run_VFE2.partial`; a launcher refusal (its 2 or 9); free disk below the run's need at the start, below 10 GiB before a phase, or below 10 GiB after any failure; the openings file; an unsealed net; a dry-run override on the registered bank |
| 10 | PAUSED, not retryable: a per-run STOP / PAUSE marker left a generation unsealed (remove it, rerun) |
| 12 | INVALID: a cell fails its check; `k.json` / `rungs.json` disagrees with its re-derivation; the pilot cannot converge |
| 13 | STOPPED, not retryable: a generation failed validity (after its phase, at the schedule's end for every line through its last sealed generation, or at the rule); M's false-resign stop |

**For the coordinator's waiter:** arm name **`VFE2`**. The waiter runs `./run_VFE2.sh` from the bank, retries exit 1, 3
or 8 at most 8 times, 10 minutes apart, and stops on 0, 9, 10, 12, 13. Lines start `VFE2:` in `arms.log`; the
terminal line is `VFE2: finished: …` or one of `VFE2: STOPPED …`, `VFE2: INVALID …`, `VFE2: REFUSED …`,
`VFE2: PAUSED …`. Pid file `arms_VFE2.pid`; output `launch_VFE2.out`; output dir `run_VFE2next`.

**No registered stop uses 1, 3 or 8.** Every `exit` in the final `run_VFE2.sh` was listed and matched to its code
(`exit 0` at 1 site (`stop_all`; the normal end also exits 0), `exit 1` at 7 (one inside `failed`, called from 2 places, which exits 9 instead when free disk is below the floor; the other six are a schedule, disk-need, pilot-plan, plan, rule or report step that cannot be computed: CPU only, no GPU spent on a retry), `exit 3` at 3, `exit 8` at 3, `exit 9` at 19, `exit 10` at 1, `exit 12` at 9, `exit 13` at 5). A rerun after any registered stop re-derives the same condition and exits the same way (scenarios
`lastgen_invalid`, `prepfail`, `disk_midrun`, the `vl2_*` cases). Exit 8 (the GPU gate) is skipped in a dry run and is
not exercised. **Worst case:** a condition that persists ends after 8 attempts, ≈ 80 minutes of waiting plus at most
one failed phase each (≈ 1.2 GPU-h).

**Recovery.** No live-deployment change. A rerun after 1 / 3 / 8 resumes: sealed generations and cells are skipped and
re-validated; only an unfinished phase or cell replays. **The main line is not rolled back by anything here.** On a stop
inside M's own run (`run_VE` or `run_VH`) the coordinator decides about M's generations 116+; on a stop inside F,
`run_VFE2` is this run's alone. If the coordinator abandons the run, M's generations 116+ are still a valid
continuation of the main line (validated per generation).

## Cost

GPU hours and wall hours by stage (`va_vfe2_rule.py cost`; cells at VI's realised 1.94 / 2.80 min per chunk):

| stage | GPU hours (low) | GPU hours (high) | wall hours (low) | wall hours (high) |
|---|---|---|---|---|
| start (VL2's decision re-derived), prepare run_VFE2 (CPU and disk only) | 0.00 | 0.00 | 0.05 | 0.30 |
| M, 36 generations (registered 6.7-6.8 min each; 7.4-8.0 min of wall with checks) | 4.02 | 4.08 | 4.44 | 4.80 |
| F, about 27-28 generations within M's registered cost (registered 8.6-9.0 min each) | 3.87 | 4.20 | 4.28 | 4.90 |
| pilot (2 nets x 2 chunks x 2 depths, 2-3 rungs) | 0.63 | 0.95 | 0.63 | 0.95 |
| deciding cells: M and F, 16 chunks each at both depths | 2.53 | 2.53 | 2.53 | 2.53 |
| the start net M115 on all 16 chunks (12 if VL2's rung is chosen: its 4 cells reused) | 0.95 | 1.26 | 0.95 | 1.26 |
| re-checks of every read cell (twice), K / rung re-derivations, rule, report (CPU) | 0.00 | 0.00 | 0.10 | 0.30 |
| total, sequential | 12.0 | 13.0 | 13.0 | 15.0 |

The brief's ≈ 12 GPU-h estimate is reproduced at the low end; the cells (Departures 4) add ≈ 1 h at the high end.

**Disk** (`va_vfe2_rule.py need-gib`): see Departures 1.

| Item (registered, GiB) | Estimate | Basis |
|---|---|---|
| M 116–151 | 36 × 0.58 = 20.9 | VE80, VE81, VH80: 591 MiB each |
| F (30 generations budgeted) | 30 × 0.60 = 18.0 | the same weights; twice the `games.jsonl` |
| `run_VFE2` lean copy | 8.0 | 1.7 records, 0.6 for 115 whole, 5.6 for the carried EMA states 68–114 (Departures 2) |
| floor | 10.0 | |
| **Total at the first start** | **56.9** | |

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; not installed; none launched)

Banked in this PR under [`source/2026-12-13-rl-scratch-gumbel-vfe2-fast-moves-equal-cost/`](source/2026-12-13-rl-scratch-gumbel-vfe2-fast-moves-equal-cost/)
with a `.txt` suffix. Install each without the suffix; the sha256 is the same.

| New file (bank name) | Derived from | sha256 |
|---|---|---|
| `run_VFE2.sh` | `run_VL2.sh` (`820104494fbb…`): stage 0, the bring-ups and the gate removed; two lines M / F; gate, retry, cell runner, cell check, re-check and resume units unchanged | `6c37c9cccfeb1248cef64901b73754b02d594454cfc842b7c5d1c944c4680459` |
| `check_VFE2_ready.sh` | `check_VL2_ready.sh` (`68588da27fbf…`): `REC_PR` = this PR; pins `va_vl2_rule.py`; drops `s384x10` and the replay pin; exempts only `run_VFE2` / `arms_VFE2.pid` | `f70ac0409c9c24afe0ed61fcfe59430fda2004166d6a142abd39b986f40fda32` |
| `va_vfe2_rule.py` | new; imports `va_vl2_rule.py` (and through it `va_vi_rule.py` and the four pinned rule files), all unchanged | `4f4b18146d2e5014c0045b6436f6f746714904a3efa701bb2d5b50351aeafbb1` |
| `launch_scratch_VFE2.sh` | `launch_scratch_VL2.sh` (`f0060099…`): the loop stage only; F = M's flags + `--full-prob 0.125 --games 7680`; replay, bench and sampler stages removed | `bef6d19cf01b58a85ce56ea4b867c0718650172882f76480f1b24c4478bb15e7` |
| `prepare_run_VFE2.sh` | `prepare_run_VL.sh` (`2f070b4bf38a…`): fork 115, destination `run_VFE2`, loop pin checked for 80–115, VE's / VH's five changes; the VW branch dropped | `a9cec388ab72ed10216adee2891ebedccf02e04bacfeb34a8fea0cd2fbfa1752` |

The readiness check also pins (unchanged bank files): `va_vl2_rule.py` `4f810918…`, `va_vi_rule.py` `d2c70d11…`,
`va_next_rule.py` `d9f4ac07…`, `deq_rule.py` `901268c3…`, `ladder2_rule.py` `50f62394…`, `anchor_rule.py` `e0eb86a7…`,
`openings_ladder3/ladder3_2400.jsonl` `88f57a51…`, `models/s256x8.json` `7027c360…`.

**Diff size against VL2's files** (lines added / removed by `diff`):

| File | VL2's file | lines (VFE2 / VL2) | added | removed |
|---|---|---|---|---|
| `run_VFE2.sh` | `run_VL2.sh` | 296 / 364 | 59 | 127 |
| `check_VFE2_ready.sh` | `check_VL2_ready.sh` | 94 / 96 | 28 | 30 |
| `launch_scratch_VFE2.sh` | `launch_scratch_VL2.sh` | 149 / 268 | 34 | 153 |
| `prepare_run_VFE2.sh` | `prepare_run_VL.sh` | 224 / 221 | 57 | 54 |
| `va_vfe2_rule.py` | `va_vl2_rule.py` | 999 / 1387 | 342 | 730 |

`va_vfe2_rule.py` is a new module that imports `va_vl2_rule.py` and reuses its helpers (resign record, Wilson, cost basis, cells, spec check); its diff against `va_vl2_rule.py` is a size measure only, not an edit of it. Checked by function: the launcher's `gate`, `retry8`, `pincheck`, `lockrun` and `jget` are byte-identical to VL2's; the driver's `gate`, `retry8`, `net_sha`, `check_cell` and `preflight` are identical with `VL2` / `VFE2` names normalised, `run_cell` differs only in `--pgn-event scratch-vfe2`, `recheck` and `failed` only in their comments.

## Every check that reads an artefact: proven on a real artefact, or not

`real_artifacts_check.py` runs the registered rule functions on scratch copies of real bank artefacts (the bank is read
only; nothing is run from it), with only the generation constants and pins pointed at the real runs:

| Check (rule function) | Real artefact | Result |
|---|---|---|
| `valid_gen` M, every clause (value head, w_wdl, average seal, pin, collect settings, SearchConfig, games, 100-sim rows, share band, window, window rows, architecture, lr, raw restore, collect played the average, warmup, exact-once settings and realised, EMA settings and carry, the six resign clauses, `run_config.json`, the cross-check) | VE81, VE82 against base VE80 (lr 1e-3) | **proven** (ok) |
| the same, M = VH | VH81, VH82, VH83 against base VH80 (lr 5e-4, VH's change) | **proven** (ok) |
| negative control: F's clauses on an M collect | VE81, VH81 | **proven**: fail on exactly the F-specific clauses |
| F's shape clauses: collect settings at 0.125 / 7,680, SearchConfig 0.125, `stats.json` games 7,680, every row a 100-sim row, share in [0.110, 0.135], window, window rows, `run_config.json` change = F_CHANGE, the cross-check's `cdiff == [full_prob, games]` at the F values | VFE51–60 (run_VFE, no resign, VA recipe) | **proven** (the 8 non-F clauses fail as expected: VFE has no EMA, no resign, an older pin) |
| `F_CHANGE` equals run_VFE's recorded change | `run_VFE/loop/run_config.json` | **proven** |
| `gen_cost` (registered cost) | VE80, VE81 | **proven**: 6.778 / 13.454 cumulative, as VL2's schedule printed |
| `resign_pool` / `resign_stopped` | VE80–81 | **proven**: 8 / 552, Wilson [0.0074, 0.0283], as VL2 printed |
| `gen_minutes` (timeline) | `run_VE/timeline.txt` | **proven**: 80: 6.73, 81: 6.57, 82: 7.22 min |
| `mechanism` (every reading) | VE80–82 | **proven** (prints; values in `real_artifacts.out`) |
| `vl2_decision` | the real bank now | **proven** for the unfinished case (refuses: no `VL2: finished:` line); the finished case **unproven on the real bank** (VL2 has not finished) — proven on VL2's own driver's output in stub banks |
| `vl2.decide` re-derivation | VL2's stub outcome banks | stub only (VL2's own code wrote and re-reads them) |
| F's resign clauses at 7,680 games; F's resigned / played-out bands; F's share with resign | none exists | **unproven** — hybrid stub (VE80 + VE81's real games, 7,680 lines, summed resign record); bands kept wide (Departures 5) |
| F's `run_config.json` with six changes | none exists | **unproven** — the five are proven on real VE/VH, the sixth's format on run_VFE |
| F116's EMA carried from the copied M115 state | none exists | **unproven** — the prepare copies M115's `weight_average_state.pt` whole and checks its sha (prepare dry run); F116's own validity check proves it on the GPU |
| anchor cells (`va_next_rule.py check`), the pilot / rung, the estimator | VI's and VL2's real cells (their records) | unchanged code; proven there, not re-run here |
| `prepare_run_VFE2.sh` | synthetic runs built from real VE80/VE81 manifests (`synth_run_m.py`) | stub only |
| launcher argv | VL2's own installed launcher under the same stub home | **proven** equal (below) |

## Dry runs (CPU only, 2 cores, nice 19; scratch stub banks; the real driver, rule, launcher, prepare and check)

Harnesses and outputs in the source directory (local paths replaced by placeholders `<SCRATCH>`, `<CPU_PY>`,
`<VL_SCRATCH>`, `<BANK>`, `<HOME>`). The stub banks of VL2's three outcomes (`vl2out/ve115`, `vh115`, `vl`) were made by
**VL2's own registered driver and rule** (`vl2dry.sh`, `vl2_all.sh`) on VL's dry base bank, so VFE2 reads VL2's real
output schema: ve115 → `VE115` (VL BRING-UP SHORT, VH NOT RESOLVED), vh115 → `VH115` (VH HELPS), vl → `VL12`
(VL HELPS, VH ADOPT).

**The stub match** (`fake_match.py`) scores each net at `XF_ELO[line@sims] + slope × (g − 115)` (slope 1 at 100 sims,
1.5 at 256) against the rung's Elo, with real binomial noise per game, and writes VI-format cells that pass
`anchor_rule.check`. At equal base Elo F (fewer generations) is therefore ≈ 9–14 below M at the readout. **The stub
launcher** (`fake_launcher.py`) writes generations from the real VE81 records (M) or the hybrid F records, with the
registered settings, seals and chains, and injects one fault per scenario.

**Scenarios: 70 / 70 PASS** (`scenarios.sh`, `scenarios.out`; each line: name, wanted and actual exit, the driver's
last line):

| Group | Scenarios | Result |
|---|---|---|
| VL2's outcomes end to end | `happy_ve` (VL2 → VE115; F +30 over M → **F ADOPT, next F142**, K 27), `happy_vh` (VL2 → VH115; F −10 → **F HARM, next VH151**), `vl_adopted` (VL2 → VL12 → exit 9) | PASS |
| the schedule | 63 phase starts in each happy run re-checked against the costs they printed: 0 not the least-cost choice; first phase M (tie at 0); K 27 sealed and re-derived; five walk probes (train / K 2 / K 2 / tie to the earlier K 1 / train) | PASS |
| F not read | `f_unread` (F's costs ×12 → K 3 → F UNREAD, next VE151), `band` (F +600 → F 0.86 / 0.94 at the chosen rung → UNREAD, main line UNREAD) | PASS |
| F's false-resign stop | `f_falsestop` (F stops at F118, no `k.json`, word STOPPED (false resign); M runs to 151; exit 0, next VE151) | PASS |
| VL2 has no usable decision (exit 9) | unfinished, stopped (STOPPED line, no `rule.json`), no `rule.json`, `main_line_next` edited, words edited consistently (re-derivation differs), a VL2 cell edited, a VL2 generation edited (VL2's own rule refuses to re-derive) | 7 × PASS |
| first-start refusals (exit 9) | M's run holds 116; `run_VFE2` exists; 40 GiB free against the 56.9 needed | 3 × PASS |
| validity (exit 13) | 16 M faults (no resign, pin, raw init, played raw, train settings leak, collect settings leak, `run_config`, games, full_prob, window, rows, lr, warmup, no EMA carry, resign counts, architecture), M's false-resign stop, 14 F faults (no change recorded, pin, games, full_prob, share, no resign, settings leaks, lr, played raw, raw init, no carry, `run_config`, resign counts), F's lr under M = VH | 32 × PASS, each naming line, generation and clause |
| resume | loop failure (exit 1 → rerun resumes at M120, no second prepare → exit 0); PAUSE (10 → rerun from F118 → 0); an invalid pilot cell (12 → rerun replays it → 0, no generation re-trained); an invalid deciding cell (12 → 0); a finished run rerun (0 generations, 0 cells) | PASS |
| seals (exit 12) | `k.json` K edited; `rungs.json` rung edited | 2 × PASS |
| refusals and stops | launcher refusal 9 and 2 (→ 9); prepare failure (9) and its leftover `.partial` on the rerun (9); not ready (3); memory 10 GiB (3); STOP_ALL (0); disk falling to 5 GiB mid-run (9, rerun 9) | PASS |
| a line's last generation invalid | M151 invalid (13); rerun 13 again, no cell, no `rule.json` | PASS |
| net guard | VE115, VE151, F116, F142 allowed; VE114, VE152, F115, F152, VH120 (M is VE), VE0116, F0120, ve120, full-width digits, VL12, FL0, VA79 refused | PASS |

The installed files in every dry bank are byte-identical to the scratch apparatus (`dry.sh` copies them on every run).

**VL2's outcome banks** (`vl2_all.out`): VL2's own driver and rule from its registered files, VL's stub tools: ve115 →
VE115, vh115 → VH115, vl → VL12, each rc 0.

**Mutants: 88 / 91 caught** (`mutants.py`, `mutants_pass1.py`, `mutants.out`; `probe_banks.py` builds the probe-only
banks). Each mutant is one textual change of `va_vfe2_rule.py`; it is caught if any read-only probe's output or exit
code differs from the original's. Probes: the words at 20 boundaries, the walk, `cost`, and the rule's own commands
(`rule-dry`, `k-check`, `seal-k` on a sealed `k.json`, `next`, `rung-select`, `plan-pilot`, `resign-stop`, `plan`,
`reads`, `report`, `need-gib`, `revalidate`, `start` on resumed banks, `net`, `valid`, `vl2-decision`) on the finished
scenario banks, every validity-fault bank at its faulty generation, VL2's outcome banks and every tampered one, and
probe banks: one validity clause broken per generation (M124–141, F125–131), an exact pilot tie, four schedule states,
F trained past its sealed K, `start.json` altered, F stopped with `k.json` sealed, a Stockfish key changed in M115 and
M116 alike, VL2's `start.json` naming VA.

The mutants cover every word and consequence branch (F word, paired mean of depths, ADOPT / HARM in the consequence,
F's next net, M's next net, main word and its start net, band, blocks, deciding nets, K ≥ 4, the stop), the pilot
(tie, direction, start rung, VL2's vs VI's rungs, the nets), the schedule and walk (tie order, least cost, the cost
formula's three terms and fixed part, the walk's tie and stop rule, F's cap, M's count, MSTOP, a stopped F, F after K,
`k-check`'s tie and overrun clause, `k.json`'s content), the false-resign stop (threshold, LB vs UB, pool range), every
validity clause (35 mutants: one per clause, plus F's shape, F's band and VH's lr), the re-validation and the rule's
refusal, every `vl2-decision` clause, the start seal, the net guard (5), the cells' sources (2) and the disk need (2).

Pass 1 ran every mutant against the first 167 probes: 80 / 91. Its 11 survivors were re-run against all 178 probes
(11 added for them): 8 more caught. **The 3 survivors, each equivalent on every reachable state:**

1. `k-check: ties to the later generation` — `k_rederive` ties only when two cumulative costs (sums of measured floats)
   are exactly equidistant from T; the walk's identical tie rule is caught by the walk probes.
2. `valid: cross-check F values dropped` — redundant: the collect-settings clause already pins F's `full_prob` 0.125
   and `games` 7,680 exactly.
3. `VL2's cells reused for every net` — no VFE2 net name (M116–151, F116–151) occurs among VL2's cells (VL2 played
   nets ≤ 115, VL<k> and FL0), so searching VL2's directory for them finds nothing either way.

Not mutated: the first-start refusals inside `start` (M's run beyond 115, `run_VFE2` existing) — a probe there would
write `start.json`; they are exercised by scenarios `m_beyond` and `f_exists`.

**Launcher** (`launcher_test.sh`, `.out`): the real `launch_scratch_VFE2.sh` and, for reference, VL2's installed
`launch_scratch_VL2.sh`, under a stub home (stub python logging argv, a fake `nvidia-smi` printing an idle GPU; the gate
code runs unchanged). `gate`, `retry8`, `pincheck`, `lockrun` and `jget` are byte-identical to VL2's. Argv, token by
token, generation and run dir masked: **VFE2 M116 (VE) = VL2 M81; VFE2 M116 (VH) = VL2 VH81; M117 = M116; F116 − M116 =
`--games 7680` (3840), `--full-prob 0.125` (0.25), `--allow-config-change`; F117 − M117 = games and full_prob only.**
M's `run_config.json` stays at 5 changes; F's becomes 6 at F116 and stays. Refusals: generation 115 or 152, an unknown
arm, no generation, the dropped bench and replay stages (2 each); M with 4 changes, F with 7, M115 missing, start.json
naming VA, no start.json (9 each); F with no `run_VFE2`, and with one lacking `prepared_from_M115.json` (9 each).

**Prepare** (`prepare_dry.sh`, `.out`: **17 / 17 PASS**): the real `prepare_run_VFE2.sh` on synthetic main-line runs
0–115 (`synth_run_m.py`, built from real VE80 / VE81 manifests; lean below 67 for VE as VI left it, below 79 for VH as
VL2 left it): builds from VE and from VH (generation 115 whole, its row store only for 115, 47 carried EMA states kept
below 115, every `games.jsonl`, `prepared_from_M115.json` = F / line / 115); refuses an existing `run_VFE2`, a source
holding 116, a sixth change, `run_VH` holding VE's changes, generation 115's row store or EMA state altered after
sealing, a dirty VL2 train, a VL2 collect at VA's pin, `start.json` naming VA or nothing, and VE named with only
`run_VH` present. **Inherited limit** (`prepare_run_VL.sh`'s, unchanged): a lean generation's shard meta file altered in
the source is copied and compared with the source, not the seal (the seal covers the absent row store) — reported as
"want 0".

**Readiness** (`ready_dry.sh`, `.out`: **25 / 25 PASS**): the FINAL `check_VFE2_ready.sh` (placeholders filled,
byte-identical to the registered file; the merge test faked) on a stub bank holding the final apparatus and the real
pinned files: READY with everything in place, with this run's own live pid files, and with a stale `arms_VL2.pid`; NOT
READY with a live `run_VE` / `run_VH` launcher, a live `arms_VL2.pid`, another process running a bank script, each of
the 11 pinned files edited, no VL2 `rule.json`, STOP_ALL, the PR not merged, an unfilled PR number, a missing pin
worktree, and a clean checkout without built extensions.

**What ran on which files.** The scenarios, mutants and launcher / prepare tests ran on the apparatus with its
placeholders (`__REC_PR__`, `__CHECK_SHA__`, …); the registered files differ from those only in the five filled lines
(`fill.sh`): `CHECK_SHA` in `run_VFE2.sh`, `REC_PR` / `LVL_SHA` / `P_SHA` / `R_SHA` in `check_VFE2_ready.sh`. Dry runs
skip the `CHECK_SHA` test (it applies to the registered bank only), so the behaviour tested is the registered
behaviour. `happy_ve_driver.out` is the first full happy run, made before the lean copy's disk estimate was raised from
1.5 to 8.0 GiB (its start line reads 50.4 GiB; `happy_vh_driver.out` and the `disk_start` scenario read the registered
56.9).

**Power** (`power_sim.py`, `.out`) and **real artefacts** (`real_artifacts_check.py`, `.out`: 0 FAILED) as above.

## What is unverifiable without the GPU

- F's first real generation: the collect at `--full-prob 0.125 --games 7680` **with resign**, its share, its resigned and
  played-out shares, its 6th `run_config.json` change, and F116's EMA carried from the copied M115 state. The stubs and
  VFE's real (no-resign) generations bound it; F116's own validity check is the proof, and it stops the run (exit 13)
  if anything is off.
- `--full-prob 0.125 --games 7680` at the loop pin `4acb64300`: arm VFE ran them at `5bc99931f`. A flag accepted and
  ignored would show at F116 as a `SearchConfig`, `stats.json` games or share-band failure (exit 13).
- The realised K (from F's realised costs); the dry run's 27 rests on a hybrid stub.
- VL2's real `rule.json` (VL2 has not finished): proven only on VL2's own driver's output in stub banks.
- The GPU gate (exit 8) and the cells' wall time.

## Confounds and limits

- **One seed, one opening book, one horizon** (F ≈ 27 generations against M's 36 from one start net).
- **Equal registered cost is a count model**, not measured GPU time (VFE's wall-clock check against it: 0.975). The
  realised wall per line is reported.
- **The last-four-generations reading compares nets at different generation numbers** (F at ≈ 139–142, M at 148–151):
  that is the equal-cost design, not a defect.
- **If M is VH115**, both lines run at lr 5e-4; F's result is then conditional on VH's setting.
- **ADOPT is an operating choice, not a strength claim** (P(ADOPT or HELPS | true 0) ≈ 0.26–0.30).
- The main-line word reads M148–151 against M115, one start net on every block: its snapshot noise does not average.

## Corrections after the independent review (apparatus unchanged)

These correct statements made above; no apparatus file, threshold or rule changed.

- **Disk (Departures 1) is out of date.** Session scratch outside the bank was cleared after that paragraph was
  written; the bank had ≈ 104 GiB free with 46 VL2 phases left, so ≈ 77 GiB is expected when VL2 ends against the
  56.9 GiB the first start needs. No bank data needs to be removed; `run_VL2next/bringup` and `run_VLnext` stay. Free
  space is re-read immediately before the install.
- **The table row claiming F's cross-check `cdiff == [full_prob, games]` was "proven on VFE51–60" was not true of the
  author's script** (that clause sat in its expected-fail set). The reviewer proved it separately on real artefacts:
  VFE51 against VA51 and VFE60 against VA60 differ in the collect settings in exactly `full_prob` and `games` and in
  the train settings in nothing; VH85 against VE85 shows no run-directory path leaking into the settings.
- **Confound added: the cost model slightly favours F.** Wall minutes per registered minute were 1.001 for VA, 1.024
  for VFE and 1.022 for VF, so at equal registered cost F receives about 2.3 % more GPU time (roughly 0.6 of a
  generation). The realised wall time per line is reported with the verdict.
- **Expect K ≈ 25–26, not 27.** At full-search share 0.125 resign fires later and saves fewer plies, so an F generation
  should cost about 9.5 registered minutes. K is whatever the realised costs give; nothing in the rule depends on 27.
- **F does not store twice M's rows per generation.** With twice the games at half the full-search share it stores
  about 1.1–1.25× M's rows; the two-generation, each-row-once window is arm VFE's registered recipe.
- **Already proven, listed above as unproven:** F116's carried cross-generation average, raw restore and ledger
  rebuild use the same lean-copy fork at the same pin as VH80, which sealed valid on the GPU with the carried state.

## Record of the session

Registered by the author agent; reviewed by a separate, non-author review agent (comment on the PR). Not launched.

## Verdict (2026-12-14): **F NOT RESOLVED**, main line **CONTINUED IMPROVEMENT**, by the registered rule; the main line continues from **VH151** unchanged

The driver (`run_VFE2.sh`) ran 2026-12-13 17:32:27 → 2026-12-14 08:00:48 EST (14.47 h of wall) in one attempt
(`run_VFE2  attempt 1 rc=0`). Its last line:
`VFE2: finished: VFE2 rule (mechanical): F NOT RESOLVED; main line CONTINUED IMPROVEMENT; next main-line net VH151`.

**What VL2's decision set up.** VL2 named VH115, so M is `run_VH` and both lines ran at lr 5e-4 (VH's setting). As
registered under Confounds, F's result is conditional on that setting.

### Validity, the schedule and K

- **All 62 phases passed validity** (36 M, 26 F). No INVALID, STOPPED, REFUSED or PAUSED line and no exit 12 or 13
  appears in the log.
  - M: 3,840 games every generation, full-ply share 0.2466–0.2497, resigned share 0.611–0.649, played-out share of
    triggered games 0.089–0.109.
  - F: 7,680 games every generation, full-ply share 0.1234–0.1250 (band [0.110, 0.135]), resigned share 0.505–0.537,
    played-out share 0.092–0.112.
  - Realised lr [5e-4, 5e-4] on both lines.
- **Train settings were identical between F g and M g** for every generation 116–141 (paths excluded). The collect
  configs differ only in `full_prob`, `games` and `playout_cap_fraction` (the search dataclass's copy of `full_prob`).
  Both lines ran at the loop pin `4acb64300`, clean.
- **Equal registered cost.** M's 36 generations cost **241.1** registered minutes (6.59–6.82 each). F's 26 cost **242.5**
  (9.19–9.47 each; 1.39× M's per generation).
  - K = 26 (F116–F141): the cumulative cost nearest M's total is 242.49 at 26 against 233.18 at 25. This agrees with
    `k.json`, and the re-derivation matches every per-generation cost to 10⁻⁹.
  - The review's expected K of 25–26 held; the registration's first estimate was 27.
- **Realised compute** (collect active seconds + train wall, summed from the sealed records) was M **212.1 min**
  against F **222.4 min**: F received about 4.9 % more active compute. The registered +2.3 % confound was measured in
  wall minutes; on that measure (collect + train wall from the run timelines, the gate-wait generations M125, F124
  and F135 set to the median overhead) M took 262.1 min and F 260.0 (F −0.8 %), because F's 26 launches pay fewer
  per-generation fixed costs than M's 36. F got more active compute but not more GPU-held time.

### The two match-gate refusals

Two cells were refused once by the match's own GPU gate, and both retried and completed:

- `pilot_e2050_VH151_s100_c18` at 03:20:11;
- `e2500_VH149_s256_c2` at 05:05:06.

**The cause.** In both cases the gate could not read the file descriptors of a process with an empty command line
(permission denied). That is the exiting-process race that #1969 addresses on main; #1969 merged after both refusals.

**No games were affected.** In each `match.log` the refusal is followed by exactly one gate `OK` (line 10), and the
first game-progress line comes after it (line 41). The script also checked all 108 cells read:

- every pair of every chunk appears exactly once per colour;
- every summary's W / D / L equals its games;
- **no two cells hold byte-identical games files** (108 distinct sha256).

**The loop's own GPU gate also refused** 5 times at F124 and F135 and once at M125. Those waits sit inside the launch
spans (F124's collect + train span is 20.4 min against about 10), not in the compute. The registered cost is
count-based and unaffected.

### The pilot and the rungs

The pilot read VH151 and F141 on pairs 1,800–1,999:

- **100 sims**, from VL2's e2050: e2050 0.619 (VH151 0.616, F141 0.623) → e2200 0.392 (0.396 / 0.388). Nearest 0.5 is
  **e2200**.
- **256 sims**, from VL2's e2500: e2500 0.539 (VH151 0.556, F141 0.521). The mean is above 0.5, but **e2500 is the
  ladder's top rung**, so the walk ended there unbracketed.

Both agree with `rungs.json`. The driver re-checked 12 cells before the rung choice and 108 before the rule; none was
replayed.

### F − M: NOT RESOLVED

**Pairing.** Block j = VI's block of generation 76 + j. Chunks (0, 1, 8, 9): F138 vs VH148; (2, 3, 10, 11): F139 vs
VH149; (4, 5, 12, 13): F140 vs VH150; (6, 7, 14, 15): F141 vs VH151. The main-line start net VH115 plays every block.

**Pooled scores over 1,600 pairs**, all inside [0.25, 0.75]:

- at 100 sims vs e2200: F 0.393, M 0.400, VH115 0.350;
- at 256 sims vs e2500: F 0.523, M 0.529, VH115 0.474.

| Contrast (last four generations pooled) | 100 sims vs e2200 | 256 sims vs e2500 | Mean of depths (paired) | First clause that holds | Word |
|---|---|---|---|---|---|
| **F(138–141) − M(148–151)** | **−5.4 [−22.1, +11.4]** (SE 8.5) | **−4.2 [−20.4, +11.9]** (SE 8.2) | −4.8 [−16.3, +6.7] (SE 5.9) | HELPS no (LB95 −22.1 / −20.4); ADOPT no (mean −4.8 ≤ +5); HARM no (UB95 +11.4 / +11.9); so NOT RESOLVED | **NOT RESOLVED** |
| **M(148–151) − VH115** (main line) | **+37.1 [+20.3, +53.9]** (SE 8.6) | **+38.0 [+21.7, +54.4]** (SE 8.3) | +37.6 [+26.1, +49.1] | CONTINUED IMPROVEMENT: LB95 > 0 at both depths | **CONTINUED IMPROVEMENT** |
| F(138–141) − VH115 (reported, not registered) | +31.8 [+15.1, +48.4] | +33.8 [+17.7, +49.9] | +32.8 | | |

**Per block (j0–j3):**

- F − M: +1.8, +20.2, **0.0**, −43.4 at 100 sims (Cochran Q 7.36 on 3 df, p 0.061); −8.3, −10.9, +2.2, **0.0** at
  256 (Q 0.45, p 0.930).
- M − VH115: +5.0, +40.7, +37.7, +65.2 at 100 (Q 6.24, p 0.101); +43.5, +30.9, +39.1, +38.7 at 256 (Q 0.30, p 0.960).

**The two exact-zero blocks are real ties, checked game by game:**

- **100 sims, j2 (F140 vs VH150, chunks 4, 5, 12, 13):** F W/D/L 278 / 63 / 459 and M 283 / 53 / 464. Both total
  309.5 points of 800.
- **256 sims, j3 (F141 vs VH151, chunks 6, 7, 14, 15):** F 390 / 74 / 336 and M 383 / 88 / 329. Both total 427.0
  points.
- Equal totals make the Elo difference exactly 0. The games are not copies:
  - the two nets' sha256 differ;
  - the games files differ;
  - only 367 and 341 of the 800 games, and 110 and 105 of the 400 pair scores, coincide.
- A score total is a multiple of half a point, so with nets this close an exact tie in one block of eight is not
  unusual.

**The registered consequence (verbatim):** "NOT RESOLVED, HARM, UNREAD, STOPPED | the main line continues from **M151**
unchanged; F's setting is not adopted". `rule.json` names VH151. **The full-search share stays 0.25 and a generation
stays at 3,840 games.**

**What the run does and does not show about F.**

- It does not show F stronger, and it does not show F weaker. Both intervals include zero, and so does the mean of
  depths [−16.3, +6.7].
- The pair-sampling intervals exclude an F advantage larger than about +11 at either depth, and larger than +7 on the
  mean of depths. These are not snapshot-noise intervals.
- **The 100-sim spread comes from one block.** j3 (F141 vs VH151) reads −43.4. The lowest block against the mean of the
  other three gives p 0.011, and 0.043 after ×4 for having picked the lowest; Cochran's Q gives p 0.061. Without j3,
  F − M at 100 sims is +7.3, and without any other block it is −7.1 to −13.9.
  - In j3, VH151 reads −48.1 Elo against e2200 and F141 −91.5. VH151 is the best of M's four blocks (−73.6 to −80.0).
    F141 is the worst of F's (−53.4 to −80.0).
  - At 256 the same block reads 0.0.
  - Per-block scatter of this size has appeared in every recent run. The word does not depend on it: the rule pools the
    four blocks.
- **Opening halves:** F − M reads +11.7 [−12.2, +35.6] on rows 0–799 and −22.1 [−45.6, +1.4] on rows 800–1599 at 100
  sims; −1.1 and −7.4 at 256. None excludes zero.

**Two equal-cost fast-move tests, both NOT RESOLVED.**

- **Arm VFE** (2026-12-11; VFE60 − VA63, VA recipe without resign, the carried EMA or the exact-once sampler, from
  VA50, rungs e1750 / e2050) read +36.9 [+20.3, +53.5] at 100 sims and +8.0 [−9.3, +25.4] at 256.
- **VFE2** (today's recipe from VH115, rungs e2200 / e2500) reads −5.4 [−22.1, +11.4] and −4.2 [−20.4, +11.9].
- **What they do support.** The 100-sim lead VFE showed did not reproduce in VFE2: the two 100-sim intervals do not
  overlap. As a post-hoc heterogeneity reading only (not registered; different rungs at both depths), VFE − VFE2 is
  +42.3 (SE 12.0, z 3.5) at 100 sims and +12.2 (SE 12.1) at 256.
- **What they do not support.**
  - Neither test, alone or together, supports adopting the setting.
  - Nothing here says which reading was wrong, or that the setting harms. The two tests differ in recipe (resign, the
    carried EMA, exact-once sampling), start net, generation horizon, lr and rungs.
  - Neither registration provides for pooling them, and they are not pooled into a new estimate here.
- **The setting remains unadopted.** At 256 sims neither test excludes zero, and the points are +8.0 and −4.2.

### The main line at lr 5e-4, and the step-or-slope question left by VL2

**The registered reading** M148–151 − VH115 is **+37.1 [+20.3, +53.9]** at 100 sims (e2200) and **+38.0 [+21.7, +54.4]**
at 256 (e2500): CONTINUED IMPROVEMENT. Over 34.5 generations (113.5 → 149.5) that is:

| Pace (Elo per generation) | 100 sims | 256 sims (e2500 both times) |
|---|---|---|
| **VH line at 5e-4, VH115 → VH148–151 (this run)** | **+1.08 [+0.59, +1.56]** (e2200) | **+1.10 [+0.63, +1.58]** |
| VL2: 1e-3 line, VE79 → VE112–115 (confounded at generation 80) | +1.46 (e2050) | +1.55 |
| VL2: VH line at 5e-4, VE79 → VH112–115 | +2.52 (e2050) | +2.69 |
| this pace − the 1e-3 pace (independent nets; SE) | −0.38 (0.35) | −0.45 (0.34) |
| this pace − VH's own pace over 80–113.5 (SE) | −1.45 (0.35) | −1.58 (0.34) |

VL2's VH − M gap was +36.6 / +39.2, about 25 generations of the 1e-3 line's pace.

**Comparability.**

- **256 sims is the cleaner comparison.** Both runs read it on the same rung, e2500.
- **At 100 sims the rung changed** from e2050 (VL2) to e2200 (now). Elo differences read through a Stockfish limiter
  rung are not guaranteed to be the same size on another rung: VI could not separate a pace change from a rung effect
  between e2050 and e2200. So the 100-sim comparison carries an unquantified rung term.
- **Stage confounds every row.** The paces cover different generation spans (79 → 113.5, then 115 → 149.5). Per-
  generation gains here have usually shrunk as a line ages, so a lower later pace is expected even at a fixed lr.

**What the data say.**

- **The pace at 5e-4 has slowed.** The VH line gained +1.1 a generation from 115 on, against +2.5–2.7 over 80–113.5.
  The drop is outside pair-sampling error (about 4 SE at each depth).
- **Against the 1e-3 line's earlier pace the difference is not resolved:** −0.38 (SE 0.35) and −0.45 (SE 0.34).
- **VL2's pre-stated check fires neither way.** It said: if this reading is flat (PLATEAU), the drop bought a step; if it
  continues at about M's 1e-3 pace or better (about +50 / +54 over 34.5 generations), a slope is not ruled out. The
  reading is CONTINUED IMPROVEMENT, not PLATEAU. Its points (+37.1 / +38.0) sit below the 1e-3 bar, with upper bounds
  (+53.9 / +54.4) that reach it.
- **So the data do not separate a one-time step from a sustained faster slope.** The VH line's front-loaded gain
  (+37–39 over M by generation 112–115, then a pace no faster than the 1e-3 line's earlier one) is consistent with a
  step, and equally with a slope if a 1e-3 line would have slowed with age as much; **VFE2 has no 1e-3 control line**.
- **What would answer it:** a 1e-3 line run beside the 5e-4 line over the same generations, from the same start net,
  read at both depths on the same rungs. For example, an arm that raises the lr back to 1e-3 from VH151 at equal cost.
  A slope predicts the 5e-4 line stays ahead; a step predicts the two lines converge or the 1e-3 arm pulls ahead.
- **The owner's position stands.** On 2026-12-07 the owner judged it too early to drop the learning rate permanently.
  This run neither confirms nor refutes the drop as a lasting change; the main line runs at 5e-4 as an operating
  choice.

**Elo per GPU-hour (reported only).** M's launches held the GPU 8.11 min a generation (gate waits included). The
34.5 generations come to 4.66 GPU-h, so +37.1 / +38.0 is **+8.0 / +8.2 Elo per GPU-hour**. VL2's VH line read +19.6 /
+20.9 over 80–113.5 (its endpoint gain ÷ GPU-hours, not a rate; 100 sims on e2050).

### Headroom at 256 sims (flag only)

- **The 256-sim pilot ended at the ladder's top rung, unbracketed.** VH151 scored 0.556 and F141 0.521 on e2500.
- **At e2500 the pooled deciding scores were 0.529 (M) and 0.523 (F).** The start net VH115 read 0.474, and VH151's own
  block 0.534 (+23.5 Elo).
- **The band's upper edge (0.75) is about +191 Elo above the rung.** At about +1.1 Elo a generation the main line stays
  inside the band for some time, but every later 256-sim reading will sit above 0.5. The Elo SE per pair grows from 1.0×
  at 0.5 to 1.04× at 0.6 and 1.33× at 0.75, and the pilot can no longer pick a rung near 0.5.
- **The next ruler needs rungs above e2500 at 256 sims.** This record flags the need and does not design the ruler.

### False resign (pooled per line, Wilson 95 %, stop if LB > 0.025)

- **M (VH116–151):** 109 / 9,581 = 0.0114 [0.0094, 0.0137].
- **F (F116–141):** 112 / 11,505 = 0.0097 [0.0081, 0.0117].

`stats.json` and `games.jsonl` give identical counts. Both lines are far from the stop.

### Mechanism (the owner's requirement; observations, not causes)

From the sealed manifests, metrics, `stats.json` and `games.jsonl`: M over VH116–151, F over F116–141. "F − M" is the
mean over the matched generation numbers 116–141 of the per-generation difference, ± its SE across generations. Held-out
losses are **each line's own held-out rows** (Departures 6): F's come from different games, with half the search plies,
so a held-out difference mixes the net with the rows.

| Reading (per generation) | M mean [min, max] | F mean [min, max] | F − M (116–141) |
|---|---|---|---|
| games | 3,840 | 7,680 | +3,840 |
| stored rows (all 100-sim policy rows) | 70,132 [68,606, 71,816] | 74,800 [73,555, 76,307] | +4,571 ± 220 (1.07×) |
| rows per game | 18.26 | 9.74 | −8.55 |
| realised full-ply share | 0.2480 | 0.1241 | −0.1239 |
| updates per phase / window rows | 260.7 / 133.2 k | 277.8 / 142.0 k | +16.8 / +8.6 k |
| mean game plies (`games.jsonl`) | 89.03 | 93.91 | +4.75 ± 0.23 |
| draw rate | 0.0989 | 0.1002 | +0.0023 ± 0.0011 |
| resigned share / triggered share | 0.629 / 0.698 | 0.518 / 0.576 | −0.112 / −0.124 |
| played-out share of triggered | 0.0992 | 0.1001 | +0.0004 |
| mate share / tablebase-adjudicated share | 0.174 / 0.179 | 0.240 / 0.225 | +0.065 / +0.046 |
| prior entropy (collect) | 1.303 | 1.286 | −0.020 ± 0.003 |
| KL(search target ‖ prior) | 1.208 | 1.176 | −0.036 ± 0.003 |
| prior top-1 = search top-1 | 0.540 | 0.547 | +0.008 ± 0.001 |
| own held-out policy CE, raw / average | 1.412 / 1.378 | 1.392 / 1.359 | −0.021 / −0.022 (± 0.004) |
| own held-out value NLL, raw / average | 0.767 / 0.758 | 0.728 / 0.721 | −0.043 / −0.041 (± 0.009) |
| train policy / WDL loss | 1.314 / 0.753 | 1.293 / 0.719 | −0.024 / −0.033 |
| probe KL(previous → new), the same 2,048-row probe | 0.0595 | 0.0630 | +0.0038 ± 0.0016 |
| L2 raw → EMA average / value-head step norm | 18.72 / 0.511 | 18.57 / 0.523 | −0.16 / +0.010 |
| gradient norm, mean / zclip rate | 1.554 / 0.056 | 1.534 / 0.051 | −0.021 / −0.005 |
| registered cost / measured compute (min) | 6.70 / 5.89 | 9.33 / 8.55 | +2.62 / +2.62 |

**What differs** (observed):

- **The game distribution.** F's games are longer (+4.75 plies), resign less often (−11 points of resigned share) and
  end more often in mate or tablebase adjudication. That fits fewer full-search moves reaching −0.9 later, but it is not
  tested here.
- **More rows and more updates.** F stores 1.07× M's rows per generation and trains 1.07× the updates. That is close
  to the registration's "about the same rows" and below the review's 1.1–1.25× estimate.
- **Own-row losses and the prior.** F's own held-out value NLL is lower by about 0.04 and its policy CE by about 0.02.
  Its collect prior is slightly sharper and closer to its search. F's rows come from different positions, so none of
  this is a like-for-like fit comparison.

**What does not differ:**

- the update size per phase (probe KL, raw-to-EMA distance, value-head step and gradient norms are within a few
  percent);
- the draw rate and the played-out share;
- the realised lr.

**None of these proxies predicted strength.** F's lower own-row losses sit beside a NOT RESOLVED Elo reading at both
depths.

### Cost (actual)

| Stage (EST) | Span | GPU-held h (start → rc / done in `arms.log`) |
|---|---|---|
| Start checks + `run_VFE2` lean prepare | 12-13 17:32:27 → 17:33:29 | 0.00 |
| M 36 generations / F 26 generations (interleaved; launch spans include gate waits) | 17:33:29 → 12-14 03:19:15 | 4.86 / 4.83 |
| K seal and re-derivation | 03:19:15 → 03:19:25 | 0.00 |
| Pilot (12 cells) + re-check + rung | 03:20:07 → 03:51:02 | 0.39 |
| Deciding cells (64) + the start net VH115 (28; VL2's 4 at e2500 reused) + re-check + rule + report | 03:51:45 → 08:00:48 | 2.17 + 0.92 |
| **Total** | 12-13 17:32:27 → 12-14 08:00:48 | **13.18 GPU-held of 14.47 wall** |

The registered estimate was 12.0–13.0 GPU-h and 13.0–15.0 h of wall. The generation spans (M 4.86, F 4.83) exceed the
registered 4.02–4.08 and 3.87–4.20 because they include checks and the loop's gate waits. Measured compute was 3.54 h
(M) and 3.71 h (F).

### Confounds and what is unverifiable

- **One seed, one start net (VH115), one horizon** (F26 against M36 generations, read at F138–141 against M148–151 by
  design).
- **Both lines run at lr 5e-4**, so F's reading is conditional on VH's setting (registered).
- **Equal registered cost is a count model.** Active compute favoured F by about 4.9 %; collect + train wall net of
  gate waits did not (F −0.8 %). Either way the arm did not read ahead.
- **The ruler is self-consistent, not external** (Stockfish `UCI_LimitStrength` rungs at 4,096 nodes). At 256 sims it is
  at its top rung.
- **The mechanism's held-out losses are own-row and not comparable across lines.** No common-rows evaluation exists in
  this apparatus (Departures 6), and none was run here: it would need model inference.
- **Snapshot noise is not in the rule's intervals.** With τ = 10 per net, as registered, both depths' F − M intervals
  only widen.
- **Unverifiable from these records:** whether F's gain or loss would appear at a longer horizon, and whether the 100-
  sim pace comparison across rungs e2050 / e2200 is biased.

### Reproduction

The script ran from a scratch directory on CPU only (2 cores, nice 19, the lint-ci-pin Python 3.13). It reads the bank
read-only, by absolute path, and was not run from a bank path:

```bash
python -I rederive_vfe2.py <the run bank> <out dir> > <out dir>/rederive_vfe2.log
```

**Result: everything reproduces.**

- The script re-checked all 108 cells: the 104 cells of this run and VL2's 4 VH115 cells at e2500.
- The registered costs and K agree with `k.json`; the pilot walk and rungs with `rungs.json`.
- F − M, the main-line reading, per block included, both words and the consequence agree with `rule.json` to 10⁻⁶.
- The halves, the pooled false-resign counts and the hours agree with the driver's lines.
- Pair bootstrap (4,000, within blocks): F − M [−22.0, +10.9] and [−20.1, +11.8]; M − VH115 [+20.9, +54.1] and
  [+21.7, +54.8].

Analysis directory `analysis_vfe2_verdict_20261214/` (built outside the bank, installed read-only by the coordinator;
`SHA256SUMS` sha256 `25e0dc1a2a30a4fa18eb7da1d0fe3e9743a70f1b0c76d02e3801fb66cc70e693`):

| File | sha256 |
|---|---|
| `README.txt` | `f3117195176b442b22533bd0638d153de408c02519456411f871c8a7ecf9f766` |
| `inputs_sha256.txt` (739 files read + 9 weight files hashed in place, bank-relative paths) | `3e9dce6070bb8515eec524249782f3b2e75e5f08a76ea65a09553c6c42ebced9` |
| `rederive_vfe2.json` | `955eec18fd1c3eaef9019ba90270cd6b8e7fe20791c3a9153771e1f78d7fa8e1` |
| `rederive_vfe2.log` | `be231cfdd1ce254360dba062fc8c9706c4ae9136799c5a585e003eb98e426f00` |
| `rederive_vfe2.py` | `60739e0803897f0d2f851b18041b6e479956f2afad3c52f6dbe74c6fa0f4f62c` |
| `vfe2_arms_log_lines.txt` (the 600 ` VFE2: ` lines of `arms.log`) | `912137572e9a6a66f08bf2392beea557c5614ebc689040681a9fb8495db70fcb` |

The per-game observations stay where the run wrote them: the cells' `games_*.jsonl` under `run_VFE2next/cells/`
(VL2's VH115 cells under `run_VL2next/cells/`) and each generation's `collect/games.jsonl` in `run_VH` and `run_VFE2`.
Each is pinned by sha256 in `inputs_sha256.txt`.
