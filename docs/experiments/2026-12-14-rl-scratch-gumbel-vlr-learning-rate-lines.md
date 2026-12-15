# 2026-12-14: RL — run VLR: three learning-rate lines (5e-4 / 1e-3 / 2.5e-4) from the main line's newest net after VGR, with a step-vs-slope reading (registered; not launched)

[Scheduling amendment](2026-12-15-rl-scratch-handoff-spacing.md) for clean handoffs after the coordinator's boundary stop. Decisions and producer pins stay unchanged.

Bank: `rl-scratch-gumbel-20261206`. This record launches nothing. The coordinator installs the apparatus and queues the
driver behind run VGR ([record](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md)). The driver refuses to start until
VGR has finished with a sealed decision, and while any other bank stage or driver is running.

**Disk: the run fits. Need at the first start: 108.6 GiB (VGR's G not adopted) or 80.7 GiB (G adopted). The bank's
filesystem had 351.0 GiB free at 08:5x on 2026-12-14 with VGR live; VGR's remaining generations need ≈ 40 GiB more.**

**What this decides.**

1. **H − M and Q − M:** whether the main line's learning rate changes. All three lines start from the same net, the
   same NAdamW state, the same EMA state and the same replay window. Only the learning rate differs: M 5e-4 (the main
   line, unchanged), H 1e-3, Q 2.5e-4.
2. **The main line M** advances N generations from the start net whatever H and Q read.
3. **Step vs slope** (registered, decides nothing): whether an lr effect, if any, appears as an early step that then
   holds, or as a rate that keeps diverging.

**Why this run exists.** VFE2's verdict (#1972) read the main line at 5e-4 as CONTINUED IMPROVEMENT, +37.1 [+20.3, +53.9]
at 100 sims and +38.0 [+21.7, +54.4] at 256 over 36 generations: about +1.1 Elo a generation. The learning rate has not
been varied since VL2's VH arm halved it (1e-3 → 5e-4, HELPS at both depths). This run asks whether 5e-4 is still the
right rate at the main line's current age, in both directions, at the main line's own recipe and cost.

**Hypothesis.** One of the two neighbouring learning rates (1e-3 or 2.5e-4) gives stronger nets than 5e-4 after N
generations from the same state.
**Control.** M: the main line itself (5e-4), interleaved with H and Q on the same GPU, equal generations.
**Yardstick (one, deciding).** For each arm X ∈ {H, Q}: X(B+N−3 … B+N) − M(B+N−3 … B+N), VI's paired per-block estimator
pooled over VI's four 400-pair blocks, at 100 and 256 sims (co-primary) against the Stockfish rung a never-reused pilot
picks. An lr replaces 5e-4 only on HELPS (LB95 > 0 at both depths; Departures 4). The exact command (the driver
runs it):

```
python -I va_vlr_rule.py rule run_VLRnext <bank>
```

## Departures from the brief, and points the coordinator should look at

Each is also in the hand-back.

1. **N on the larger net is 24, not 36.** The brief asks for 36 generations per line unless the whole run exceeds
   ≈ 24 GPU-h on the larger net. At 36 it would be 27.1–31.9 GPU-h on s256x12. 24 is the largest equal length whose
   cost range is centred at or below 24 GPU-h: 21.7–25.9 (Cost; 25 would be 22.2–26.4). The strict bounds are 20 (every
   cost at its high end) and 29 (every cost at its low end). The s256x8 start keeps 36: 23.2–25.0 GPU-h.
2. **The early pool costs 3.8 GPU-h (s256x8) or 4.4–5.1 (s256x12).** It is kept. Without it the run is 19.4–21.2 /
   17.3–20.7 GPU-h. A cheaper alternative, not registered: an early pool on two of VI's four blocks (generations
   B+9 and B+10, 8 chunks per line per depth) halves that cost. Its SE rises by √2, so SLOPE would need |Δ| ≳ 45
   instead of ≳ 35 for even odds.
3. **The STEP vs SLOPE intervals include snapshot noise; the arm words do not (as VI's).** With pair-only SEs the
   simulated false-SLOPE rate at a true Δ of 0 was 0.13–0.21. With VI's registered τ = 10 Elo per net per depth (κ = 1:
   τ²/2 on a gap's variance, τ² on Δ's) it is 0.05 (κ = 1) and 0.02 (κ = 0). The arm words keep VI's pair-only SEs
   unchanged, as the brief asks.
4. **The decision is HELPS only (changed on the coordinator's instruction, 2026-12-14, before review).** The first
   draft used VI's arm words, including the non-inferiority word ADOPT. That draft changed the main line's lr in
   0.39–0.44 of null runs. ADOPT exists for changes that are cheaper or simpler than the control (resign, averaging),
   and a learning rate is neither. Now H or Q replaces 5e-4 **only on HELPS**: LB95 > 0 at both depths. That is the
   bar VL2's VH line cleared when it was adopted (VL2's registered VH words were VI's arm words; VH read HELPS at both
   depths). There is no ADOPT path for an lr here: VI's ADOPT region reads NOT RESOLVED, and M stays. Under a null an
   lr change is now adopted in **0.008–0.028 of runs** (0.004–0.014 per arm). Power is in Power.
5. **VGR's G may be adopted one generation past K.** VGR's equal-cost walk can train G<K+1> before it decides K
   (`va_vgr_rule.k_rederive` accepts it). When VGR adopts G<K>, a sealed G<K+1> in `run_VGR` is M's first generation
   here. It was trained from G<K> by the same recipe at the same pin and is validated like every M generation. Anything
   past K+1 is refused. Without this, a plausible VGR outcome would refuse VLR's first start (scenarios `g_overshoot`,
   `g_overshoot2`).
6. **Pins unchanged; #1969 not taken.** Moving the loop pin (4acb64300) to a commit with #1969 would change the code
   that trains every generation in the middle of the main line, and proving every commit between them
   function-identical for the loop is not quick. The pins stay. The gate race #1969 fixes surfaced as the loop's own
   exit 8. The launcher's `retry8` (20 retries, each behind the shell gate) and the driver's `retry8` for cells absorb
   it, exactly as they absorbed VFE2's six refusals. `retry_check.sh` drives both registered bodies (Evidence).
7. **The value head's lr moves with the lr.** The recipe's value-head multiplier (×0.25) is a step hook, not a
   parameter group. So H's value head trains at 2.5e-4 and Q's at 6.25e-5. "The lr" here means the whole recipe's lr
   with the value head at its fixed fraction. Arm V separated these knobs only at 1e-3.

## Lines and settings

| Line | Run dir | Generations | Change from the start net's recipe |
|---|---|---|---|
| M | the main line's own: `run_VH` (start VH187) or `run_VGR` (start G<K>) | B+1 … B+N | none |
| H | `run_VLRH` (`prepare_run_VLR.sh H`: a lean copy of M's run at B) | B+1 … B+N | `--lr 1e-3` |
| Q | `run_VLRQ` (`prepare_run_VLR.sh Q`) | B+1 … B+N | `--lr 2.5e-4` |

**The start net** is what VGR's sealed `rule.json` names as `main_line_next`, read mechanically and re-derived through
`va_vgr_rule.decide` at the first start:

- VGR's G not adopted (NOT RESOLVED, HARM, UNREAD, STOPPED) → **VH187** in `run_VH`, s256x8, N = 36;
- G HELPS or ADOPT → **G<K>** in `run_VGR`, s256x12, N = 24.

Anything else is refused (exit 9): VGR not finished, a `rule.json` whose `main_line_next` does not follow from G's
word, a VGR start other than VH151, a G<K> outside 4–40, a rule that does not re-derive.

**Every line uses launch_scratch_VGR.sh's strings for the main line:** VI's VE recipe + VG's resign + `--lr 5e-4
--reapply-optimizer-hparams`. On the G line, also VGR's pinned hand-off arguments (`--init-checkpoint
run_VGR/grown/model.pt --init-optimizer-state checkpoint --warmup-steps 0`). The loop does not read them past
generation 1. H and Q differ only in `--lr`, plus `--allow-config-change` at their first launch, which records exactly
one change, `{"lr": {"was": 0.0005, "now": X}}`. The launcher test shows the argv token by token.

**How the fork carries the optimizer, and what a changed lr does to NAdamW** (read at the loop pin 4acb64300):

- H's and Q's first train restores B's raw `model.pt` *and* B's trainer checkpoint (`--optimizer-state continue`):
  NAdam's `exp_avg`, `exp_avg_sq`, `step` and `mu_product`, and the flat scheduler (CosineAnnealingWarmRestarts with
  T_0 = 1e9). `load_state_dict` restores the saved lr (5e-4). Then `--reapply-optimizer-hparams` calls
  `set_peak_lr(X)`: it rescales the param groups' lr, the scheduler's `base_lrs` and `_last_lr`, and sets `eta_min` to
  X. The flat schedule therefore cannot drift back to 5e-4.
- None of NAdam's state depends on the lr. The moments are gradient statistics, and `mu_product` is the momentum-decay
  schedule (`momentum_decay` 4e-3), driven by the step count. So the first H step at 1e-3 uses exactly the moments M's
  first step at 5e-4 uses: the update direction is the same and its size doubles (Q: halves).
- Decoupled weight decay is lr × 1e-4 per step, read live, so it doubles in H and halves in Q. This is part of the
  treatment and is not separable from it.
- The warmup is inactive: the restored step is far past 500 (VH) and the G line's warmup is 0.
- The EMA (decay 0.996 per update) does not depend on the lr. Its state is carried from B as in M.
- **The real precedent:** VL2's VH80 forked VE79 the same way at 1e-3 → 5e-4. Its records show `optimizer_continue_check`
  = {reapplied: true, differed: {peak_lr, lr_floor: 0.001 → 0.0005}}, then VH81 {reapplied: false, differed: {}}, and
  realised param-group lr [5e-4, 5e-4] from VH80 on. Every lr clause below is proven on those records.

## Validity: every generation of every line (consumer-side)

VGR's M clauses unchanged (value head 0.25 and w_wdl 0.25; average sealed; pin clean; collect settings 100 / 16 / 0.25
/ 6 / 3,840 / no fast-value rows; SearchConfig; games; 100-sim rows; full-ply share in [0.235, 0.265]; window
[g−1, g] and its rows; architecture = `models/<arch>.json` and the collect's; `averaged_numel` 16,001,237 (s256x8) or
22,106,869 (s256x12); exact-once with 2 presentations and a snapshot at 125; the EMA settings and its carried state;
train restored g−1's raw net and trainer checkpoint; the collect played g−1's average; no warmup ramp; the optimizer
continued; VG's resign checks), with the arch and the lr per line, plus these lr clauses:

| Clause | Every generation of line X (lr X) |
|---|---|
| configured lr | train settings `lr` = X |
| **realised lr** | `realised_lr_param_groups` = [X, X] **and** the value head's `final_effective_lr` = [X/4, X/4] |
| realised scheduler | `config.realised.optimizer`: `base_lrs` = [X, X], `param_group_lr` = [X, X], `peak_lr` = `lr_floor` = `eta_min` = X |
| re-applied at the fork | H / Q at B+1: `optimizer_continue_check.reapplied` true and `differed` exactly {peak_lr, lr_floor: 5e-4 → X}; every other generation of every line: reapplied false, differed {} |
| the fork's start | H / Q: the copy's generation-B train and collect manifests are byte-identical to the source's |
| run_config | M: the changes VGR left (`run_VH`: VL2's five; `run_VGR`: none); H / Q: those, then exactly `{"lr": {"was": 0.0005, "now": X}}` |
| cross-check | train settings differ from the start net's in nothing (M) or in `lr` only (H / Q); collect settings identical |

lr values compare to 1e-9 relative: `set_peak_lr` rescales by a ratio, which may differ in the last bit. An lr that is
accepted and ignored differs by ×2 or ×4.

**Validity is checked after every phase, re-checked for every line before and after the schedule, and again by the
rule.** An invalid generation stops the run (exit 13). M's false-resign stop (pooled played-out-wrong, Wilson LB >
0.025) stops the run (exit 13). H's or Q's stops that line only: its word is STOPPED (false resign).

## The schedule

Equal generations, interleaved. Before every training phase `va_vlr_rule.py next` names the open line with the fewest
sealed generations; ties go M, H, Q. So the lines advance M, H, Q, M, H, Q, … and a line stopped by its false-resign
stop drops out. Both forks are prepared (CPU and disk only) before the first phase.

## Yardstick and the deciding cells

As VFE2's and VGR's, with three lines and one more pool:

- **Late pool** (deciding): each read line's generations B+N−3 … B+N on VI's four blocks, block j playing generation
  B+N−3+j, at both depths.
- **Early pool** (step vs slope only): each line's generations **B+9 … B+12** (the 9th–12th after the fork) on the same
  four blocks, block j playing B+9+j, at both depths, on the same rung.
- **The start net** plays all 16 chunks for the main-line word. VGR's cells of it are reused where the rung is VGR's.
- **Each cell** is `bt4_node_odds_match.py` at the ladder pin with `--pgn-event scratch-vlr`. Everything else equals
  VGR's `run_cell`, followed by `anchor_rule.check`. Every cell read is re-checked before the rung choice and again
  before the rule.
- **Rung:** one per depth for every pool and line, fixed by a never-reused pilot. The three lines' last nets play
  chunks 18–19, starting at **VGR's chosen rung**, walking toward a mean of 0.5 on the extended ladder. Ties go to the
  stronger rung. Sealed in `rungs.json` (which also records whether the walk was bracketed) and re-derived before the
  rule. Band [0.25, 0.75].

### The ladder, extended upward

VFE2's 256-sim pilot read 0.539 at e2500, the top rung, unbracketed. The main line has gained ≈ +38 since, and H or Q
may gain more. The ladder therefore gets four more rungs, nominally 150 UCI_Elo apart as before: **e2650, e2800,
e2950, e3100**. Each is
4,096 nodes with `UCI_LimitStrength true` and `UCI_Elo N`, exactly e2500's definition with only the Elo changed. The
pinned binary (`run_anchor/bin/stockfish`, sha256 `2764e7ef…`, "Stockfish dev-20260420-ed651aab") prints `option name
UCI_Elo type spin default 1320 min 1320 max 3190` to `uci` (run on a copy, CPU only), so all four lie inside its range.

**At 4,096 nodes the new rungs are compressed, not 150 Elo apart** (the PR #1975 reviewer's measurement).

- **Method:** on a copy of the pinned binary (CPU, one thread, each rung's exact options at `go nodes 4096`, 400
  ladder opening-end positions), each rung's move agreement with full-strength Stockfish at 65,536 nodes. There is
  one limiter sample per position, so this is a proxy, not an Elo measurement.

  | rung | e2350 | e2500 | e2650 | e2800 | e2950 | e3100 | unhandicapped 4,096 nodes |
  |---|---|---|---|---|---|---|---|
  | agreement | 0.388 | 0.432 | 0.430 | 0.445 | 0.460 | 0.463 | 0.647 |

- **Reading:** the four new rungs move agreement by about 0.03 in total, against 0.18 from e3100 to unhandicapped
  4,096-node Stockfish. e3100 is well short of unhandicapped.
- **Consequence: the four rungs add little headroom above e2500.** The reading stays protected. Contrasts are paired
  scores at one chosen rung inside the [0.25, 0.75] band, and a line that outruns e3100 reads UNREAD (scenario
  `top_unbracketed`).
- **Follow-up, before the run after VLR:** a properly spaced ladder above e2500, built from unhandicapped Stockfish at
  stepped node counts (for example an unhandicapped `n4096` rung above e3100, then more nodes).

**What changes and what does not.**

- **The ladder pin does not change.** `bt4_node_odds_match.py` at e1ee5c606 takes the rung as `--engine-option`
  strings and `--lc0-nodes`. A new Elo value is a new argument, not new code.
- **Only the list is longer.** `va_vlr_rule.py` appends the four rungs to `anchor_rule.LADDER` in-process, the same
  pattern `deq_rule.py` and `va_next_rule.py` used to add e2200–e2500. It serves the driver its own `ladder` and
  `check` commands, so both the match arguments and the cell check see the extended list. `anchor_rule.py` and every
  other pinned file are unchanged.
- **Every existing rung's definition is unchanged** (proven: VLR's `ladder` rows for e1600–e2500 equal the pinned
  rules'; a real VFE2 cell checks valid through VLR's `check` exactly as through `va_next_rule`'s).
- **Reused cells stay valid.** VGR's cells of the start net are reused only at VGR's rung, whose definition is
  unchanged, and the driver re-checks each before reading it.
- At the top of the extended ladder (e3100, still well short of unhandicapped 4,096-node Stockfish; see the table
  above) the walk stops and `rungs.json` records "UNBRACKETED" (scenario `top_unbracketed`). A line outside
  [0.25, 0.75] at the chosen rung reads UNREAD.

### Rule (pre-committed, mechanical)

```
python -I va_vlr_rule.py rule run_VLRnext <bank>
```

**H − M and Q − M** (late pools): VI's arm words (`va_vi_rule.arm_word`) **with the non-inferiority word ADOPT
removed** (`va_vlr_rule.lr_word`; Departures 4). They are preceded by two states:

| Word | Condition |
|---|---|
| STOPPED (false resign) | the arm's false-resign stop fired |
| UNREAD | the arm did not complete N generations, a block's cells missing, or a line outside [0.25, 0.75] at the chosen rung |
| HELPS | LB95 > 0 at **both** depths (VL2's adoption bar for its VH lr line) |
| HARM (at this horizon) | UB95 < 0 at either depth |
| NOT RESOLVED | otherwise, including VI's ADOPT region (mean-of-depths point > +5 with neither UB95 < 0): not an adoption path for an lr |

**Consequence (registered, every outcome).** An lr replaces 5e-4 only on HELPS:

| Words | The main line continues from |
|---|---|
| neither arm HELPS (HARM, NOT RESOLVED, UNREAD, STOPPED) | **M(B+N)** at 5e-4, its own run, unchanged |
| exactly one arm HELPS | that arm's **X(B+N)** at its lr (`run_VLRH` / `run_VLRQ`), the recipe otherwise unchanged |
| both HELPS | the larger paired mean-of-depths point estimate; an exact tie → M(B+N) unchanged |

The STEP / SLOPE words below are descriptive and never move the main line.

**The main line:** M(late) − B with VI's main-line words (CONTINUED IMPROVEMENT / PLATEAU (UB95 < +20 at both depths) /
NOT RESOLVED). Decides nothing.

**STEP vs SLOPE** (registered; decides nothing). Per arm X, from the same cells' estimator:

- gap_early = X(early) − M(early), gap_late = X(late) − M(late): each VI's paired per-block contrast, per depth and as
  the paired mean of depths;
- Δ = gap_late − gap_early. Its SE² = SE_late² + SE_early²: the two pools share no cell and no net;
- the words read the **mean of depths**, with snapshot noise added (Departures 3: τ²/2 to a gap's variance, τ² to
  Δ's):

| Word | Condition |
|---|---|
| UNREAD | either pool unread (a line stopped or out of band, a block missing) |
| SLOPE (X gains on M) / SLOPE (X loses ground to M) | Δ's 95 % interval excludes 0 (above / below) |
| STEP (X ahead) / STEP (X behind) | Δ's interval includes 0 and gap_early's excludes 0 (above / below) |
| NOT SEPARATED | otherwise |

The per-depth gaps and Δ are reported beside the word. A SLOPE says the lines diverge between the 12th and the N-th
generation. A STEP says the gap was already there by the 9th–12th and did not change measurably after.

`rule.json` records the words, the diffs per depth and their mean, the early gaps, Δ (with and without snapshot
noise), the rungs, N, the start net, `main_line_next`, `adopted_arm` and the consequence. The driver's last line is
`VLR: finished: VLR rule (mechanical): H <word>; Q <word>; main line <word>; step vs slope: H <word>; Q <word>; next
main-line net <net>`.

**Reported only:** every contrast (late and early) split by ladder3 half; each line's registered cost and pooled
false-resign rate; the mechanism readings per line (realised lr, games, stored rows, mean plies after book, resigned
share, updates, window rows, own held-out policy CE and value NLL, collect + train minutes, registered cost; mean
[min, max]); every generation's validity line.

## Power (simulated: `power_sim.py`, 100,000 draws per row)

Inputs are VFE2's realised block SEs: 8.5 Elo per four-generation pool contrast per depth (VFE2 read 8.5 / 8.2;
mean of depths 5.9). Snapshot noise is τ = 10 per net per depth (VI's registered value), at κ = 1 (fully shared
across depths) and κ = 0.

**Arm words, one arm** (true late gap equal at both depths). P(adopted) = P(HELPS); VI's ADOPT column is shown only
to say what the first draft would have adopted:

| true gap | P(HELPS) = P(adopted) | P(VI's ADOPT; now NOT RESOLVED) | P(HARM) | P(NOT RESOLVED, VI) |
|---|---|---|---|---|
| −30 | 0.000 | 0.000 | 0.97–0.99 | 0.01–0.03 |
| −15 | 0.000 | 0.01 | 0.62–0.69 | 0.31–0.37 |
| 0 | **0.005–0.014** | 0.25–0.28 | 0.12–0.13 | 0.59–0.61 |
| +10 | 0.08–0.12 | 0.58–0.66 | 0.02 | 0.25–0.28 |
| +20 | 0.38–0.45 | 0.50–0.59 | 0.00 | 0.03–0.05 |
| +25 | **0.60–0.64** | 0.34–0.40 | 0.00 | 0.01 |
| +30 | 0.79–0.81 | 0.19–0.21 | 0.00 | 0.00 |
| +37 | **0.94** | 0.06 | 0.00 | 0.00 |

**The consequence with two arms** (shared M cells; HELPS only; both HELPS → the larger mean of depths). The last
column is the first draft's rule (HELPS or ADOPT):

| true H − M | true Q − M | P(M continues) | P(H adopted) | P(Q adopted) | first draft: P(M continues) |
|---|---|---|---|---|---|
| 0 | 0 | **0.97–0.99** | 0.004–0.014 | 0.004–0.014 | 0.56–0.61 |
| +25 | 0 | 0.36–0.40 | **0.60–0.64** | 0.00 | 0.01 |
| +37 | 0 | 0.06–0.07 | **0.94** | 0.00 | 0.00 |
| 0 | +25 | 0.36–0.40 | 0.00 | 0.60–0.64 | 0.01 |
| 0 | +37 | 0.06–0.07 | 0.00 | 0.94 | 0.00 |
| +25 | +25 | 0.20–0.22 | 0.39–0.40 | 0.39–0.40 | 0.00 |
| +37 | +25 | 0.04–0.05 | 0.87–0.89 | 0.07–0.09 | 0.00 |
| +20 | +10 | 0.53–0.60 | 0.37–0.42 | 0.03–0.05 | 0.02–0.04 |
| +10 | −10 | 0.88–0.93 | 0.08–0.12 | 0.00 | 0.26–0.29 |
| −20 | −20 | 1.00 | 0.00 | 0.00 | 0.99–1.00 |

**False adoption under the null:** 0.004–0.014 per arm; 0.008–0.028 for the run (either arm). **Power to adopt a true
gain at both depths:** +25 Elo 0.60–0.64; +37 Elo 0.94. The price is a real +10 to +20 gain, which now mostly reads
NOT RESOLVED and keeps 5e-4. That is accepted: a +10 lr effect is not worth moving the main line on.

**STEP vs SLOPE** (mean of depths, snapshot noise in the intervals):

| true early gap | true Δ | P(STEP) | P(SLOPE, true sign) | P(SLOPE, wrong sign) | P(NOT SEPARATED) |
|---|---|---|---|---|---|
| 0 | 0 | 0.01–0.03 | — | 0.02–0.05 | 0.92–0.97 |
| ±20 | 0 | 0.55–0.58 | — | 0.02–0.05 | 0.40 |
| −37 | 0 | 0.94–0.97 | — | 0.02–0.05 | 0.01 |
| 0 | ±20 | 0.01–0.03 | 0.30–0.33 | 0.00 | 0.64–0.69 |
| 0 | −30 | 0.01–0.03 | 0.63–0.65 | 0.00 | 0.34–0.35 |
| 0 | −40 | 0.01–0.02 | 0.86–0.90 | 0.00 | 0.09–0.12 |
| −20 | −20 | 0.50–0.52 | 0.30–0.33 | 0.00 | 0.17–0.18 |

**Read honestly:** the step-vs-slope reading resolves a slope only if the lines diverge by ≳ 30 Elo between the 12th
and the N-th generation (≈ 1.3 Elo a generation over 24 generations on s256x8). VFE2's measured pace was ≈ 1.1 a
generation for the whole main line, and lr effects on pace are plausibly a fraction of that. **NOT SEPARATED is the
expected outcome unless the effect is large.** A step of ≈ 20 at both pools reads STEP about half the time.
**On the G branch (N 24)** the early pool (B+9 … B+12) and the late pool (B+21 … B+24) are centred only 12 generations
apart. The same ≈ 30-Elo Δ then needs **≈ 2.5 Elo a generation** of divergence to resolve SLOPE.

## Stages

| Stage | What | Seal |
|---|---|---|
| −1 | VGR's decision (exit 9 if none usable), the start net sealed and last (or VGR's G<K+1>), no `run_VLRH` / `run_VLRQ`, M's run_config as VGR left it, disk need | `start.json` |
| 1 | `run_VLRH`, `run_VLRQ`: lean copies of M's run at B (`prepare_run_VLR.sh`, CPU and disk) | `run_VLR<X>/prepared_from_<net>.json` |
| 4 | the interleaved loop | — |
| 5 | pilot (walks), re-check, rung | `rungs.json` |
| 6 | late, early and start-net cells, re-checks, rung re-derived, rule | `rule.json` |
| 7 | reported readings | `arms.log` |

## Readiness, exit codes, waiter, recovery

**Readiness** (`check_VLR_ready.sh`, before every prepare, phase and cell; its sha256 is checked by the driver at start)
requires:

- the launcher, prepare and rule files are the registered ones, and so are `va_vgr_rule.py`, `va_vfe2_rule.py`,
  `va_vl2_rule.py`, `va_vi_rule.py`, `va_next_rule.py`, `deq_rule.py`, `ladder2_rule.py`, `anchor_rule.py`, the
  ladder3 file, `models/s256x8.json` and `models/s256x12.json`;
- the loop pin's and the ladder pin's worktrees at their pins, clean, with `_lc0_ext` / `_mcts_tree` built for the
  production python (VGR's replay and grow-tool pins are not needed);
- VGR's `rule.json` parses;
- this PR merged;
- no STOP_ALL;
- no other bank stage running: no live `run_*/launcher.pid` except `run_VLRH`'s and `run_VLRQ`'s (**the main line's
  run dir is not exempt**), no live `arms_*.pid` except `arms_VLR.pid`, no other process running a bank script;
- no dry-run override set on the registered bank.

| Code | Meaning |
|---|---|
| 0 | done, or STOP_ALL |
| 1 | a phase or cell failed with free disk at or above the floor; a schedule, plan, rule or report step that cannot be computed — retryable |
| 3 | not ready; a second driver running; memory short (< 20 GiB available before a phase) — retryable |
| 8 | GPU not idle through every retry — retryable |
| 9 | refused input, **not retryable**: VGR has no usable sealed decision; M's run beyond B (other than VGR's G<K+1>), `run_VLRH` / `run_VLRQ` (or `.partial`) existing, or M's changes not VGR's, at the first start; a prepare refusal or a leftover `.partial`; a launcher refusal (its 2 or 9); free disk below the run's need at the start, below 10 GiB before a phase, or below 10 GiB after any failure; the openings file; an unsealed net; a dry-run override on the registered bank |
| 10 | PAUSED, not retryable: a per-run STOP / PAUSE marker left a generation unsealed (remove it, rerun) |
| 12 | INVALID: `start.json`'s pins differ on resume; `rungs.json` disagrees with its re-derivation; a cell fails its check; the pilot cannot converge |
| 13 | STOPPED, not retryable: a generation failed validity (after its phase, before / after the schedule, or at the rule); M's false-resign stop |

**For the coordinator's waiter:** arm name **`VLR`**.

- The waiter runs `./run_VLR.sh` from the bank. It retries exit 1, 3 or 8 at most 8 times, 10 minutes apart, and stops
  on 0, 9, 10, 12 and 13.
- **Chain VLR on VGR's waiter, never on VGR's driver pid** (as VGR on VFE2's): "no `VGR: finished:` line" at VLR's
  first start then means VGR will not finish without the coordinator, and exit 9 is right.
- Lines start `VLR:` in `arms.log`. Pid file `arms_VLR.pid`; output `launch_VLR.out`; output dir `run_VLRnext`.

**Recovery.** No live-deployment change, no shared yaml.

- A rerun after 1 / 3 / 8 resumes: sealed generations and cells are skipped and re-validated; only an unfinished
  phase or cell replays.
- **The main line is not rolled back by anything here.** M's generations are the main line's continuation at its own
  recipe whatever H and Q read (validated per generation). `run_VLRH` / `run_VLRQ` are this run's alone; abandoning
  the run leaves them for archiving by literal path.
- The consequence changes only which net and lr the main line continues from. Reverting an adopted lr = continuing
  from M(B+N) at 5e-4, which this run keeps sealed.

## Cost

GPU hours by stage (`va_vlr_rule.py cost`; a generation's GPU-held minutes with checks: s256x8 7.6–8.2 (VFE2's M
8.11; VGR's VH152 / VH153 8.05 / 7.90 driver-to-driver), s256x12 9.0–10.0 (VGR's stage 0: ρ 0.825, u 0.801; G1, a
one-collect window, 8.3); cells at VI's realised 1.94 / 2.80 min per chunk, an s256x12 cell ×1.15–1.35):

| stage | s256x8 start (VH187, N 36): low | high | s256x12 start (G<K>, N 24): low | high |
|---|---|---|---|---|
| M, H, Q generations | 13.68 | 14.76 | 10.80 | 12.00 |
| pilot (3 nets × 2 chunks × 2 depths, 2–3 rungs per depth) | 0.95 | 1.42 | 1.09 | 1.92 |
| late pools: 3 lines × 16 chunks × 2 depths (deciding) | 3.79 | 3.79 | 4.36 | 5.12 |
| early pools: 3 lines × 16 chunks × 2 depths (step vs slope) | 3.79 | 3.79 | 4.36 | 5.12 |
| the start net on 16 chunks (12 if VGR's rung is chosen) | 0.95 | 1.26 | 1.09 | 1.71 |
| start, two lean copies, re-checks, rule, report (CPU and disk) | 0 | 0 | 0 | 0 |
| **total** | **23.2** | **25.0** | **21.7** | **25.9** |
| without the early pools | 19.4 | 21.2 | 17.3 | 20.7 |

**M's measured phase time sits at the top of the s256x8 band** (the PR #1975 reviewer, from VGR's recent real
generations).

| | M (s256x8), min | G (s256x12), min |
|---|---|---|
| Measured mean | 8.15 | 9.13 |
| Measured max | 9.02 | — |
| Registered band | 7.6–8.2 | 9.0–10.0 |

- **If every M, H and Q phase costs 8.15–9.02 min,** the s256x8 generations cost 14.67–16.24 GPU-h instead of
  13.68–14.76. The s256x8 total becomes **≈ 24.2–26.5 GPU-h**, or 20.4–22.7 without the early pools.
- **The G line stays inside its band.** Its total is unchanged.
- The run's registered cost is used only for the report. No rule reads it, so this changes no word.

Wall hours exceed GPU hours by the CPU stages (≈ 0.5 h: the two copies, VGR's re-derivation, re-checks).

**Disk** (`va_vlr_rule.py need-gib` at the first start; GiB):

| Item | s256x8 | s256x12 | Basis |
|---|---|---|---|
| generations | 3 × 36 × 0.58 = 62.6 | 3 × 24 × 0.76 = 54.7 | VH152 593 MiB (606,716 KiB); G1 753 MiB |
| two lean fork copies | 2 × 18.0 | 2 × 8.0 | run_VFE2's real lean copy of run_VH 0–114 = 7.16 GiB; + 72 lean generations × ≈ 0.13 (EMA state 122 MiB each) + VH187 0.58 ≈ 17.1; run_VGR: ≤ 39 × 0.18 (EMA 169 MiB) + G<K> 0.74 ≤ 7.8 |
| floor | 10 | 10 | |
| **total** | **108.6** | **80.7** | |

351.0 GiB were free with VGR live; VGR's remaining ≈ 40 GiB leaves ≈ 310 GiB, about 3× the larger need. The driver
checks the need at the first start (exit 9 if short: scenarios `disk_start`, `disk_start_g`) and the 10 GiB floor before
every phase and after any failure (`disk_midrun`).

## Apparatus (bank `rl-scratch-gumbel-20261206`; new files only; not installed; none launched)

Banked in this PR under
[`source/2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines/`](source/2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines/)
with a `.txt` suffix. Install each without the suffix; the sha256 is the same.

| File | sha256 | What it is |
|---|---|---|
| `run_VLR.sh` | `e821acffe27461b0914ebfb16cf9a1ba6f828605ff3f76e9af4d39d9847d6a61` | the driver: start, the two forks, the interleaved loop, pilot, cells, rule, report; it pins `check_VLR_ready.sh` by sha256 |
| `check_VLR_ready.sh` | `05e520194c41b4678b78c6da6f4e38ad769a946ed2343d75c72f95ef20e82f0f` | readiness: 14 pinned files, two pinned worktrees and their extensions, VGR's `rule.json`, live pids, STOP_ALL, this PR merged |
| `va_vlr_rule.py` | `0fbe3cc21e186ac16440ef2209e75b607d7dd2f50b016f0049ea029138f57a84` | the rule: VGR's decision, the start, validity, the schedule, the extended ladder, the pilot, words, step vs slope, consequence, report, cost |
| `launch_scratch_VLR.sh` | `34b66da2ca27002c1ce5b8f11274037bb1f12032d93dd9a0bd9b17717877afde` | the launcher: M, H and Q generations |
| `prepare_run_VLR.sh` | `cdafcea7c595652d6092587fa1929e610ba37badbc4c1049bc9a84b7a3a89666` | the fork copy: `run_VLR<X>.partial`, every sealed output re-hashed, pins, changes, then the rename |

`fill.sh <PR>` fills `REC_PR`, `LVL_SHA`, `P_SHA` and `R_SHA` in `check_VLR_ready.sh` and then `CHECK_SHA` in
`run_VLR.sh`. The source directory holds exactly these bytes (`cmp` in `ship.sh`).

`fill.sh` is idempotent after #1975 (Codex on #1975, thread 4918799765). It rewrites every pinned assignment whatever
its current value, so a second run over already-filled files cannot leave a stale `CHECK_SHA`. The #1975 version
substituted placeholders only, so a second run would have left the old value there and the driver would exit 9.

- `fill_test.sh` / `fill_test.out` test it: fill, change the readiness file, then fill again from the filled files. The
  chain stays consistent; the #1975 version, as the negative control, leaves `CHECK_SHA` stale.
- The new `fill.sh` reproduces the five registered files byte for byte.
- The committed and installed chains were already consistent: the coordinator checked them on #1975.

The readiness check also pins these unchanged bank files: `va_vgr_rule.py` (`555f906f…`), `va_vfe2_rule.py`
(`4f4b1814…`), `va_vl2_rule.py` (`4f810918…`), `va_vi_rule.py` (`d2c70d11…`), `va_next_rule.py` (`d9f4ac07…`),
`deq_rule.py` (`901268c3…`), `ladder2_rule.py` (`50f62394…`), `anchor_rule.py` (`e0eb86a7…`),
`openings_ladder3/ladder3_2400.jsonl` (`88f57a51…`), `models/s256x8.json` (`7027c360…`), `models/s256x12.json`
(`c4da0e94…`).

**Derived files.** `launch_scratch_VLR.sh`'s `tl`, `gate`, `retry8`, `pincheck`, `lockrun` and `jget` are
byte-identical to `launch_scratch_VGR.sh`'s (`units_check.py` in the evidence). `run_VLR.sh` is `run_VGR.sh` with stage 0 and
the grow removed, the two fork prepares added, `RN` = the VLR rule (its extended `ladder` / `check`), `--pgn-event
scratch-vlr`, and VLR names. `prepare_run_VLR.sh` is `prepare_run_VFE2.sh` with the changes its header lists.
`check_VLR_ready.sh` is `check_VGR_ready.sh` with this run's files and two pins.

## Evidence

All runs: CPU only, cores 30–31, `nice 19`, scratch stub banks. VGR was live in the bank throughout. Nothing was run
from a bank path, every bank read was read-only, and **the gate-neutral check (`gate_neutral_check.sh`: the stub
wrapper is not GPU work to the shared gate's own argv and device clauses; round 1's argv as the negative control) ran
and passed before every harness batch** (`batch1.sh`, `batch2.sh`, the mutant passes). Every output named below is in
the source directory with a `.txt` suffix.

**Stub banks of VGR's outcomes, made by VGR's own registered driver and rule** (`make_vgr_outcomes.sh`, `vgr_dry.sh`:
VGR's installed `run_VGR.sh` / `va_vgr_rule.py` on VFE2's VH151 outcome bank, with VGR's own stub launcher and match):
`vgr_vh` (G NOT RESOLVED → VH187) and `vgr_g` (G HELPS, K 31 → G31).

**Driver scenarios** (`scenarios.sh`: the real `run_VLR.sh` and `va_vlr_rule.py` with every file they import; a stub
launcher, prepare, match and readiness; cores 30–31): **95 result lines, all PASS** across the first three outputs; then 10 / 10 decision scenarios on the changed rule.

- **`scenarios_part1.out`:** 73 PASS and 1 FAIL. I edited `scenarios.sh` while bash was reading it, so the first pass
  stopped at the resume group.
- **`scenarios_part2.out`:** the groups the first pass had not reached, from the unedited file. 20 PASS and 1 FAIL.
- **`scenarios_part3.out`:** 2 PASS.

Both FAILs were harness defects, and only the harness was changed:

- `g_overshoot` FAILED because the stub prepare still refused generation B+1 for G, unlike the real prepare
  (`prepare_dry.out` proves the real rule). Its record was also given the two fields the real loop writes. Re-run in
  part 2: PASS.
- `resume_early` FAILED because the fault named chunk c4, which no net plays, so the fault never fired. It now uses
  Q197's first played chunk. Re-run in part 3: exit 12, then 0 on the rerun, which replayed only the bad cell and the
  cells not yet played (11).

- **`scenarios_part4.out` (after the decision change to HELPS only):** the decision scenarios re-run on the new rule,
  10 / 10 PASS. These are the words group plus three new scenarios in VI's ADOPT region. `viw.py` prints VI's own
  arm_word on the same diffs beside each:
  - `h_small` (H +13.5 mean, 100-sim LB +1.0, 256-sim LB −6.0): VI would say ADOPT. Here H reads NOT RESOLVED, and M
    continues (VH223).
  - `q_one_depth` (Q +35.1 mean, resolved at 100 only): VI ADOPT. Here Q reads NOT RESOLVED and M continues, even though
    Q's step word reads STEP (ahead).
  - `h_helps_q_one_depth` (H HELPS at +37.0; Q at a larger +49.1 but one depth only, VI ADOPT): H223 is adopted.
  - The seven earlier word scenarios read as before: `both_help` → Q223 (the larger mean); `h_step` / `h_slope` → H223.
  - `rule_recheck.out`: the new rule on every finished bank, against the words the first rule sealed.

- **Outcomes.**
  - `happy_vh`: VH187, s256x8, 36 a line. 248 of VGR's sealed cells were re-checked and reused; VLR played 24 start-net
    cells. The pilot walked up to e2650.
  - `happy_g`: G31, s256x12, 24 a line.
  - `g_overshoot`: VGR's walk left G32. M's first generation is G32, and the run finishes at G55.
  - `g_overshoot2`: G33 is refused (exit 9).
- **Every word.**
  - `h_step`: H HELPS / STEP.
  - `h_slope`: H HELPS / SLOPE.
  - `q_harm`: Q HARM / STEP behind.
  - `q_loses`: Q HARM / SLOPE, losing ground.
  - `both_help`: the larger mean is adopted (Q223).
  - `top_unbracketed`: the pilot runs off the top of the ladder at e3100, so every word is UNREAD.
  - `h_band`: H is UNREAD out of band.
  - `h_falsestop`: H is STOPPED (false resign) and read UNREAD; M and Q continue.
  - A tampered `rungs.json` exits 12.
- **VGR has no usable decision (exit 9 each).**
  - unfinished; no `rule.json`;
  - an edited `main_line_next`; edited words (VH and G);
  - K_G 2; a different VGR start;
  - an edited consequence;
  - a VGR generation edited after its rule (VGR's own rule refuses to re-derive);
  - a run_config change in `run_VH` or `run_VGR`. VGR's re-derivation refuses this before VLR's own first-start clause
    is reached; that clause is a second guard. Mutants cover it.
- **First start (exit 9).** Refused for:
  - a generation beyond the start net;
  - `run_VLRH` existing; `run_VLRQ.partial` existing;
  - disk short (VH and G).
- **Resume against start.json's pins (exit 12).** Each of the following is refused on resume, and the first run before
  it exits 1:
  - VGR's `rule.json`;
  - the start seal;
  - the run_config changes.
- **The fork prepare.**
  - A failing prepare exits 9, and its rerun also exits 9.
- **Validity faults (exit 13, naming line, generation and check).** 38 cases, including:
  - lr ignored (H, Q, and G-line H);
  - not re-applied;
  - the scheduler;
  - the value-head lr;
  - differed;
  - a wrong or missing run_config change;
  - the fork's manifests;
  - every VGR clause on M.
- **Resume at every stage.**
  - A loop failure (exit 1), a pause (10), and a wrong pilot or early-pool cell (12) are each followed by a rerun that
    exits 0.
- **Refusals and stops.**
  - launcher exit 9 and exit 2 → 9;
  - not ready → 3;
  - memory → 3;
  - STOP_ALL → 0;
  - disk mid-run → 9, twice;
  - a line's last generation invalid → 13, twice, with no cell and no `rule.json`.
- **The net guard** on both start nets.

**The gate race** (`retry_check.sh`, `retry_check.out`): both registered `retry8` bodies are extracted verbatim from
the final files and run with a stub command and a stub gate. **12 / 12 PASS**:

- rc 8, 8, 0 → 0 after 2 retries;
- 22 × rc 8 → 8 after 20 retries;
- rc 1 → 1 with no retry;
- gate refused → 8;
- rc 8 then 9 → 9.

**Launcher** (`launcher_test.sh`, `launcher_test.out`: the real `launch_scratch_VLR.sh` and VGR's installed
`launch_scratch_VGR.sh` under a stub home, an argv-neutral stub python): **every case PASS**.

- M never records a change (`run_VH` keeps 5, `run_VGR` 0).
- H's and Q's first launch records exactly one (6 / 1), and never again.
- 18 refusals: MAX_GEN outside B+1 … B+N; an unknown arm; an empty MAX_GEN; change counts 7, 4 and 6 on M; no
  `prepared_from`; a recipe, base, N, arch, line or run not the registered pair; a G base outside 4–40; no start.json;
  G's `grown/model.pt` missing.
- **The argv, token by token:** VLR M188 = VGR's M152 and VLR M25 (G24) = VGR's G2, with no difference after masking
  the generation and run. H − M = `--lr 1e-3` for `5e-4`, plus `--allow-config-change` at the first launch only; Q − M
  likewise with `2.5e-4`.

**Derived units** (`units_check.py`, `units.out`): the launcher's `tl`, `gate`, `retry8`, `pincheck`, `lockrun` and
`jget` are byte-identical to `launch_scratch_VGR.sh`'s. The driver's `gate`, `retry8`, `check_cell`, `recheck`,
`failed`, `preflight`, `cells`, `stop_all`, `free_gib`, `mem_gib` and `lt` are byte-identical to `run_VGR.sh`'s, and
`net_sha`, `run_cell`, `launcher_rc` and `ready` are identical with names normalised.

**The real prepare** (`prepare_dry.sh`, `prepare_dry.out`: `prepare_run_VLR.sh` on synthetic sources in a stub bank,
small files with the loop's own tree hashes): **23 / 23 PASS**.

- The VH source (fork 81; generations 0–79 at arm VA's pin, recorded as `run_VE`'s paths) and the G source (fork 3)
  copy: generation B whole, below B lean (no weights, no row stores, meta files byte-identical), `omitted_outputs.json`,
  the seal; the source untouched.
- Refused: an existing destination or `.partial`; a tampered output (the `.partial` is kept); a wrong pin on either
  side of 79/80; a dirty G collect; generation B+1 in `run_VH`; generation B+2 in `run_VGR` (B+1 is allowed: VGR's
  walk); an extra run_config change on either source; the collect shape; B without `model_avg`; no start.json; a line
  not VH / G; an unsealed stage; the registered bank with a dry-run override.

**Readiness** (`ready_dry.sh`, `ready_dry.out`: the FINAL `check_VLR_ready.sh` on a stub bank): **every case PASS**.
READY with this run's own live pids. NOT READY for:

- a live `run_VH` / `run_VGR` launcher or `arms_VGR.pid`; a live process running a bank script;
- each of the 14 pinned files edited;
- no VGR `rule.json`; STOP_ALL; the PR not merged or unfilled;
- a missing worktree, or one without extensions for the production python.

**Real artefacts** (`real_artifacts_check.py`, `real_artifacts.out`: read-only copies of the real bank's records, at
10:5x on 2026-12-14 with VGR live): **ALL PROVEN**.

- **M's clauses hold on real generations:**
  - VGR's real VH152–VH160 against VH151: 9 / 9;
  - VGR's real G2–G7 against G1 (s256x12): 6 / 6.
- **The fork clauses hold on the real precedent** (VL2's VH80 / VH81: 1e-3 → 5e-4 by `--reapply-optimizer-hparams`), read
  as an lr fork:
  - every lr clause holds on both: re-applied, differed exactly {peak_lr, lr_floor}, then nothing; the realised lr,
    value-head lr and scheduler; the fork's generation-79 manifests byte-identical to `run_VE`'s;
  - the one exception is the start-net cross-check, which sees VH's two other recorded keys.
- **Negative controls:** VH80 read as a 1e-3 fork fails 5 clauses; VH152 read as H152 fails 6.
- **VGR's decision on the real bank** is refused now (VGR has not finished).
- **The cost and resign inputs:**
  - the cost basis from VGR's real `stage0.json`;
  - `gen_cost` against the timeline;
  - the false-resign pool.
- **The prepare's verify on the real `run_VH` (fork 81) and `run_VGR` (fork 1):** every sealed output's sha256, the
  pins, the run_config changes and the collect shape. The only finding is "generation B+1 exists" (the sources are
  live).
- **The ladder:**
  - the pinned binary's `uci` gives UCI_Elo 1320–3190, so e2650–e3100 lie inside;
  - the new rows equal e2500's with only UCI_Elo changed;
  - VFE2's real cell `e2500_VH151_s256_c14` re-checks valid through VLR's extended ladder, and fails when claimed as e2650.

**Second pass before install** (`second_pass.sh`, for the coordinator). I ran it once as a smoke test from this
source directory while VGR was unfinished (`second_pass_smoke.out`): rc 0, ALL PROVEN, with VGR's decision refused
as expected. Once VGR's `finished:` line is in `arms.log`, it reruns the same checks on VGR's finished files, using the
bank's rule files at their pinned sha256 and the production python. It also proves:

- VGR's real sealed decision, re-derived;
- the start net it names, with nothing beyond it but G<K+1>;
- the disk need against the free space.

Exit 0 means install.

**Mutants** (`mutants.py` on the final `va_vlr_rule.py`). The tool has 139 single-text mutants after the decision change, each
anchored exactly once, and 351 read-only probes:

- the words and step words at their boundaries, cost and ladder;
- the rule's own commands on every finished dry bank;
- `valid` at every validity-fault bank's faulty generation;
- `vgr-decision` on every VGR outcome and tampered bank;
- `start` on every pin and first-start bank;
- the net guard;
- FRESH probes: a hard-link copy of `happy_vh` with one edit;
- PYI probes: the mutated rule imported and one function called. They include stubbed-decision `start` calls that reach
  start()'s own first-start clauses, which VGR's re-derivation otherwise screens.

Commands that can write (`start`, `rung-select`) run on private hard-link copies, so a writing mutant cannot change the
banks that later probes read. The original was run twice with identical outputs.

- **Targeted pass, before the push:** the lr, fork, start, step-vs-slope, N and early-pool mutants, 67 of them.
  - `mutants_targeted.out`: 62 CAUGHT and 3 SURVIVED. I stopped the pass at 65 of 67, because the last two were running
    all 319 probes.
    - `valid: fork clause on M` is **equivalent**. For M the clause compares M's own generation-B manifests with
      themselves, so it always holds, and `valid` prints only failing clauses. It was removed with that reason in the
      file.
    - Two new PYI probes cover the other three survivors and the two unrun mutants: `near(True, 1.0)`, and `decide()`
      with stubbed contrasts that are resolved on pair-only SEs but not with snapshot noise. A third, `step_word` with a
      missing delta, also covers them.
  - `mutants_targeted2.out`: those four, scoped to the new probes, **4 / 4 CAUGHT**.
  - **No survivor remains in the targeted set.**
- **After the decision change to HELPS only** (`mutants_decision.out`, then `mutants_decision2.out`): the 18
  decision mutants, against the 322 probes then in the tool.
  - Removed: 3 mutants of the old HELPS-or-ADOPT `pick_next`.
  - Added: 7, which adopt on ADOPT, on NOT RESOLVED or on anything but HARM; keep ADOPT in `lr_word` or read it as
    HELPS; and use VI's arm word in `decide` or in the `words` command.
  - First pass: 15 / 18 CAUGHT.
  - Survivors and their fixes:
    - `decide: VI's arm word`: no probe read an ADOPT-region bank. The three new banks are now probed by the rule's
      commands.
    - `pick: no rounding`: there was no near-tie probe. One was added: 20.0 against 20.0 + 1e-12 → tie → M.
    - `decide: M not required complete`: there was no rule probe on an incomplete M. A FRESH probe was added: M one
      generation short → the rule refuses.
  - The three survivors, scoped to their new probes: **3 / 3 CAUGHT**. No decision mutant survives.
- **The review's four survivors** (PR #1975 review, NIT-6; `mutants_review.out`). Each was reconstructed as a mutant
  and given a harness-only probe, with no apparatus change. Scoped to the four new probes: **4 / 4 CAUGHT**.
  - **R6** (n_gens fixed at 36 at the `vgr_decision` site): a PYI probe prints `vgr_decision` on VGR's G31 outcome bank,
    where `n_gens` must be 24. On the real path this mutant would also fail later, with exit 9 at the launcher's
    registered pair check.
  - **R9** (K_G cap widened): a PYI probe runs `vgr_decision` on copies of that bank with K_G 3 / 4 / 40 / 41. The
    expected results are refused / G4 / "G40 not sealed" / refused.
  - **R11** (band check on the arm's line only): a PYI probe runs `read_contrast` with stubbed pools. M out of band with
    the arm in band must read UNREAD at both depths.
  - **R14** (top rung unbracketed at exactly 0.5): a PYI probe runs `rung_select` at e3100 / e1600 at 0.5, 0.6 and 0.4.
    Exactly 0.5 at either end is bracketed.

  The `vgr-decision` command's output is unchanged: printing `n_gens` there would have changed an apparatus file.
- **The one full pass on the final files** (`mutants.out`): **142 / 143 CAUGHT, 1 SURVIVED**. It ran on the final
  `va_vlr_rule.py` (0fbe3cc2…), the file installed from #1975. The tool had 143 mutants and 355 probes, the
  review's four included. It finished at 19:59.
  - **A first start crashed, my error** (`mutants_crashed.out`: 14 / 14 CAUGHT before it died). It was started at
    16:58 on the same rule. At 17:29 I ran an anchor-only check of the tool beside it, and that check removed the
    shared working directory before returning. The harness is fixed: the anchor check now touches no file, and a
    scoped pass can take its own `MUT_DIR`. The pass was restarted at 17:37 and is the one reported here.
  - **The survivor: `dirs: VGR's cells for every net`.** It widens `dirs_for` so every net, not only the start net,
    looks for its cells in VGR's cells directory first.
    - It is **equivalent on every reachable bank**, so it is a missing probe and not a rule defect.
    - A cell is found by its exact name (`<rung>_<net>_s<sims>_c<chunk>`). VGR's cells name only VH152–VH187 and G up
      to K. Apart from the start net, VLR reads no net that has a cell there: VH188+, H*, Q*, and G<K+1>…, which
      VGR's walk plays no cells for.
    - Disposition, agreed with the coordinator: **no apparatus change**. The installed rule is unchanged.
    - A FRESH probe now plants a DONE cell named for a VLR net (`e2050_VH220_s100_c0`) in VGR's cells directory, and
      `reads` must keep listing this run's own cell. Scoped run (`mutants_dirs.out`): **2 / 2 CAUGHT**, this survivor
      and its sibling `dirs: VGR's cells not reused`.
  - **No survivor remains.** All 143 mutants are now caught: 142 in the full pass, plus the survivor in
    `mutants_dirs.out`.

**Power** (`power_sim.py`, `power_sim.out`) and **cost** (`va_vlr_rule.py cost`, `cost.out`): the tables above.


## What is unverifiable without the GPU

- The H and Q forks' first generations on the real loop: the lr clauses are proven on VL2's real VH80 fork (1e-3 →
  5e-4), not on a 5e-4 → 1e-3 or 5e-4 → 2.5e-4 fork. Each generation's own validity check proves them on the GPU.
- s256x12 generation wall time (9.0–10.0 min assumed): VGR's G2+ will measure it before VLR starts (`second_pass.sh`).
- Whether a line lands outside [0.25, 0.75] at the chosen rung (UNREAD), and whether e3100 is still beatable.

## Confounds and limits

- **The EMA carries over.** H's and Q's playing nets at B+1 are EMA averages whose state started at B: with ≈ 260
  updates a generation, 0.996^260 ≈ 0.35 of B+1's average is pre-fork weight; by B+3 ≈ 4 %. The early pool
  (B+9 …) is past it.
- **H's and Q's first window digests rows made at 5e-4.** Their B+1 window is [B, B+1]: B's rows are M's, and B+1's
  collect is played by B's average, the same net M's B+1 collect plays (same settings and seed; they diverge only by
  GPU non-determinism). The lines' data differ from B+2 on.
- **Weight decay and the value head's lr move with the lr** (Departures 7). NAdamW's decoupled weight decay scales
  with lr (lr × 1e-4 per step), so each line also has a different effective decay, as VL2's VH line did. The
  value-head ratio stays 0.25 of each line's lr.
- **Horizon:** the words compare the lines after N generations, not at convergence; a higher lr that wins early and
  plateaus, or a lower one that wins late, is read at N only. The step-vs-slope reading is the registered guard, and it
  is weak (Power).
- **Snapshot noise** (τ ≈ 10) is in the truth, not in the arm words' intervals (as VI).
- **The contrast SE ignores shared openings** (PR #1975 review, NIT-2). VI's paired estimator treats the two lines'
  cells as independent (`diff_of`). In fact they play the same openings, so the positive correlation makes the
  reported SE **conservative** (too wide).
- **The snapshot-noise term ignores correlation between adjacent pooled generations.** The EMA links neighbouring
  nets, and the reviewer estimates that this makes the snapshot variance of a four-generation pool ≈ 1.7× the
  independent τ² value. That makes the STEP / SLOPE intervals somewhat **anti-conservative** (too narrow) on that term.
- **Known limit: the realised-lr clause reads optimizer state at phase end only** (NIT-1).
  - A loop that ran its first updates at the old lr and later ones at X would pass.
  - The pinned loop cannot do this. The reviewer proved, on a real VH178 under the pin, that update 1 already runs at
    X (H/M step-norm ratio 2.000000, Q/M 0.500000).
  - The reviewer's loop mutant "no base_lrs rescale" (lr falls back mid-phase) is caught at phase end.
  - No apparatus change.
- **Known limit: the readiness check's pid test is `/proc/<pid>` existence alone** (NIT-3). A stale pid file whose pid
  has been reused (e.g. the bank's week-old `arms_K.pid`) gives a false "running": a transient exit 3, which the
  waiter retries. It cannot strand the run. Archiving the stale pid file removes it. No apparatus change.
- **One data-affecting change per arm.** Interleaving on one GPU shares wall-clock conditions across lines.
- **Null adoptions:** 0.008–0.028 per run under HELPS-only (Departures 4; the first draft's 0.39–0.44 is withdrawn).

## Record of the session

Author: an agent session (this PR). A non-author reviewer follows. Nothing was installed or launched. VGR was live in
the bank throughout: nothing was run from a bank path, every bank read was read-only, stub banks lived in scratch, and
every stub ran argv-neutral on two reserved cores, after the gate-neutral check.
