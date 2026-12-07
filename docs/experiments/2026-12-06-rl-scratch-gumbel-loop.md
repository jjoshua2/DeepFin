# 2026-12-06: RL — a plain Gumbel self-play loop from random weights (**READ 2026-12-07: NO-SUCCESS by the per-step clause; c_scale 1.0 beat 0.1 by +521 / +759 at generation 4; +456 over generation 1 by generation 11**)

**Amendment 1 (at the end) governs where it differs from the text below**: 100 simulations instead of 64, two
arms on c_scale (1.0 and 0.1), the net and the arm-choice rule. The body is kept as first registered.

Owner direction (2026-12-06): "I want a rl loop that works more than knowing why everything that doesn't work
breaks. I expect most things not to work but I expect simple loops like gumbel paper proved to work. Maybe we should
try doing gumbel more thoroughly from scratch if we can't get it working from improved sl base? And once its working
then try further improving like using katago tweaks like fast moves and lc0 tweaks like diff focus?"

Every RL record since 2026-11-19 fine-tunes the SL base, where one generation moves strength by about 5–20 Elo and
each read needs thousands of games. From random weights a working loop should gain hundreds of Elo per early
generation, so a 400-game match resolves each step. This record asks only whether the plain loop works here.

## Hypothesis and control

- **Hypothesis**: on this codebase a plain Gumbel self-play loop from random weights gains strength every generation,
  by a margin far outside the 400-game error bars.
- **Control**: the previous generation (each step is net N vs net N−1, same search on both seats).

## Design

Driver: `scripts/simple_rl_loop.py run --random-init --model-config <json> --no-eval`, one generation per call,
then the launcher's own arenas. Launcher, glue and model configs live in the operations bank
`rl-scratch-gumbel-20261206` (README there); code runs from a detached worktree at main `7617972af`.

- **Net**: the SL base's architecture family (175-plane `v2_threats` input, `lc0_1858` policy, the same heads,
  per-layer Smolgen, deepnorm), resized. Unique-storage parameter counts after `init_run` on CPU:
  `s256x8` (embed 256, 8 layers, 8 heads) **16,001,237**; `s384x10` (384, 10, 12) **28,059,661** (the SL base:
  61,444,448). Per-layer Smolgen is about half of `s256x8`'s parameters (dense1 + dense2 + generator ≈ 9.5 M). The
  launcher's `pilot` stage measures both; the coordinator picks one and records it in an amendment here.
- **Search**: **64 sims, this loop's choice** (the owner's): the paper's chess and 19×19 Go runs used n = 400 per
  move for Gumbel and the baseline; its 2–200-simulation results are 9×9 Go only, evaluated at 800, and that
  small-board evidence is the reason to expect a weak net to learn from few simulations. From the paper
  (Danihelka et al. 2022) / mctx: m = topk 16, c_visit 50, min-max rescale of the completed Q to [0, 1], policy
  temperature 1, no playout cap (`--full-prob 1.0`), Gumbel scale 1 on every move (`--root-noise 1
  --root-noise-after 1`), play the sequential-halving survivor (`--temp-start 0 --temp-floor 0`), fresh tree every
  move (`--no-tree-reuse`). **c_scale 0.1** (see deviations). Virtual-loss weight 1 (the batched-descent default;
  mctx runs simulations one at a time). Corrected rules: `--draw-rule threefold --repetition-draw in_tree_twofold`.
  The block is the launcher's SETTINGS; the paper-conformance audit reconciles it before launch, and it cannot
  change after launch.
- **Data**: openings from the shared TRAIN/EVAL split used since RL run 1 (8-move + 2-move books, `cycle`
  sampling); Syzygy (production pair) in search and adjudication, per the owner's tablebase rule — on this strict
  route a game unresolved at 450 plies stores **no rows**, so its share is banked (`cap_share`). Stockfish runs only
  as the handle `play_batch` requires (1 node); no target uses it.
- **Loop shape**: many short generations. `GAMES = floor(plies_per_hour × 0.5 h / plies_per_game)`: plies/hour
  from the pilot's throughput cells (fixed sims make a ply's cost nearly independent of the weights), plies/game from
  the pilot's one cell at the real 450-ply cap (192 games from random weights; it also measures `cap_share`).
  Target: collect + train + match ≤ 1–1.5 h. Prior: the 61 M SL base ran 551 k plies/h at 3 × 128, 64 sims, full
  plies (phase B arm C). **Policy**: short early generations are expected to be enough for +50 Elo per step;
  generation size is re-planned upward only when a step stops clearing +50, through the launcher's
  `ALLOW_CHANGE=1` (recorded in the run's pinned config).
- **Window and views**: `--presentations 2`, the exact-once scheduler: each stored row is presented exactly twice in
  its life, in its own generation's phase and the next one, shuffled, without replacement; a mirror is one of those
  two presentations, never a third, and rows with castling rights are not mirrored. The replay window is therefore
  the last two generations. Updates per phase = (rows of gen N + gen N−1, minus the 5 % held-out games) / 512.
- **Optimizer**: NAdamW (betas 0.9/0.98, decay 1e-4 on weights), batch 512, peak **1e-3**, linear warmup from 0
  over 500 steps in generation 1 only (`--optimizer-state continue` carries moments and schedule across phases;
  checked in a CPU smoke: generation 2 resumed the step counter and finished at the peak, so warmup is not
  restarted), then flat; zclip. Sources: the SL base, this family from
  scratch, ran Aurora with matrix 6e-4 and AdamW groups at 3e-5 for 680 k steps; the RL rates on that base (3e-6 to
  9e-6) are its annealed floor. A loop of about 3–10 k updates per phase cannot use either. 1e-3 is the usual AdamW
  peak for a 10–30 M transformer, and a third of the 0.003 this project recorded as model-destroying (61 M net).
- **Off**: value = game outcome only (`--value-outcome-weight 1 --value-search-weight 0`); no KL anchor, no SL mix,
  no recalibration or bake, no bounds stage, no SF weight anywhere.

## Deciding yardstick (one)

Step k = generation k vs generation k−1, 400 games (200 EVAL openings, both colours, pair = unit), 64 sims, both
seats on the loop's search, corrected rules. The arena plays move temperature 0.1 with root noise off on both seats
(stated explicitly below); the collect plays the paper's selection, noise on and temperature 0. Run by the
launcher after each generation:

```bash
PYTHONPATH=. python -u scripts/arena_standard.py --mode matched_sims --search-shape training --sims 64 \
  --games 400 --openings <split>/eval.pgn --opening-plies 16 --max-plies 600 --on-max-plies draw \
  --draw-rule threefold --temperature 0.1 \
  --cand-gumbel c_scale=0.1,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold \
  --ref-gumbel c_scale=0.1,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold \
  --no-gumbel-noise --compile off --syzygy <production pair> --max-concurrent-games 128 --eval-max-batch 4096 \
  --device cuda --seed 2026120602 \
  --candidate <loop>/gen_<k>/train/model.pt --reference <loop>/gen_<k-1>/train/model.pt \
  --pgn-candidate-name cand_gen_<k> --pgn-reference-name ref_vs_prev_s64 --label scratch_g<k>_vs_prev_s64 \
  --pause-marker <loop>/PAUSE --out <arena>/results.jsonl --pgn-out <arena>/games.pgn \
  --games-out <arena>/games.jsonl
```

`<k>` is zero-padded to four digits; `<arena>` is `<run>/arenas/g<k>_vs_prev_s64`; generation 0's model is
`<loop>/gen_0000/model.pt`. The `--cand-gumbel`/`--ref-gumbel` overrides matter: `--search-shape training` alone
reads the production yaml (whose c_scale happens to be 0.1, with the old `any_twofold` repetition rule), and the
loop's built-in `evaluate` stage passes neither. Elo and 95 % CI
come from the pentanomial pair counts (the arena's formula, recomputed by `scratch_glue.py readout`).

Secondary, reported only: at generations 6, 11, 16, … N vs N−5 at 256 sims and N vs generation 1 at 64 sims (the
absolute scale); N vs the SL base at 64 sims once the loop is within reach of it (`SL_ANCHOR=1`, an amendment).
Step 1 (generation 1 vs random weights) is reported only: its Elo is unbounded.

## Pre-committed rule

- **SUCCESS**: steps 2–6 each have LB95 > 0, AND the sum of the step 2–11 point estimates is ≥ +300 Elo.
- **KILL / diagnose**: two consecutive steps among 2–6 with UB95 < +20. Stop the loop, diagnose from the
  mechanism readings and banked games; no new settings are tried inside this record.
- Otherwise NO-SUCCESS once SUCCESS cannot be met (the loop may run to step 11 for the readings), else RUNNING.
  The launcher exits on a KILL readout; SUCCESS does not stop it.
- **Cap HOLD**: if generation 1's `cap_share` (games unresolved at 450 plies, which store no rows) exceeds
  **0.50**, the loop stops before generation 2 for the coordinator to re-plan (recorded as an amendment). A
  generation that discards more than half its games is a hold, not a silent bias.
- Readout horizon: step 11 (11 generations). Budget: pilot ≈ 0.6 GPU-h; ≤ 1.5 GPU-h per generation; ≈ 17 GPU-h to
  the readout, plus ≈ 1 GPU-h of secondary matches.

## Mechanism readings (every generation, from the run's own manifests; `run/readout.json`)

Policy entropy and target entropy (collect), KL(target ‖ prior), draw and decisive rate, mean game length and
`cap_share`, held-out policy CE and value NLL before/after the phase (held-out = 5 % of each window's games),
probe KL previous → new, realised LR per group, collect and train wall time. Expect the target to be sharper
than the prior early (σ = (c_visit + max N) · c_scale · q̂ on a min-max-rescaled q̂ adds at most ≈ +5–8 logits at
c_scale 0.1; at c_scale 1.0 the CPU smoke at 8 sims gave target entropy 0.04 vs prior 3.2, near one-hot targets
from a random net's noisy Q, which is why 1.0 was not kept).

## Recovery

Each generation keeps its collect (games, shards, manifests), its trainer checkpoint (weights, optimizer and
scheduler state) and its arenas; sampling order and RNG streams are re-derived from the pinned seed and the
presentation ledger. Resume = rerun the launcher: sealed stages are skipped, an unfinished arena is replayed whole.
`run/loop/STOP` drains a running collect without bias. Nothing touches the live run or the SL-base chains.

## Deviations from the paper, and confounds

- **c_scale 0.1 with the min-max rescale on**: the mctx default, not the paper text's 1.0 (the text gives c_visit 50,
  c_scale 1.0 for Go and chess, 0.1 for Atari; whether its chess runs rescaled Q is not verified; 1.0 on a rescaled Q
  is attested by neither source). It is also this codebase's production value. To be reconciled with the
  conformance audit before launch; tuning c_scale and simulations is the first follow-up once the loop works.
- 64 simulations instead of the paper's 400 for chess (above).
- Openings from books instead of the start position; Syzygy adjudication and in-search probes; capped games dropped
  (strict route); virtual loss 1; discrete generations with a two-generation window instead of a continuous replay
  buffer; the arena's temperature 0.1 / noise-off selection versus the collect's noise-on temperature 0.

Each is a property of this loop, not a variable under test. One run, one seed.

## Next, one at a time, once it works (each its own record before launch)

1. **Arm 2 (SL-start control)**: the same small net trained briefly on banked Stockfish-labelled data to about the
   strength this loop (arm 1) reaches after a few generations, then the identical loop from it. Reading: if arm 2
   stalls or dips while arm 1 climbed through that level, the supervised start itself is the obstacle (the owner's
   "local basin" hypothesis); if both climb alike, it is not. Registered here as a follow-up only.
2. Tune c_scale and simulations (see deviations).
3. KataGo playout-cap randomisation (`--full-prob`, `--fast-sims`), same rule shape vs this loop's chain.
4. lc0-style diff focus.

## Amendment 1 (2026-12-06, before launch): two arms on c_scale, 100 simulations, net size, audit

Owner, after reading the conformance audit: "Well maybe we should try 1 since they changed default for chess on
purpose probably? Unless they did that first and changed the others. I think if we start from random the number wont
matter mych until it gets stronger maybe. Maybe start with 100?" (read as: c_scale 1.0, 100 simulations).

**What changes (nothing was launched under the original settings):**

- **Simulations: 100** for collection and for the deciding step matches (the record's 64 is replaced; the paper's
  chess runs used 400). Secondary matches stay at 256.
- **Two arms, identical except c_scale**, same seed, same random generation-0 weights, same games per generation:
  **arm P** c_scale **1.0** (the paper text's value for chess and Go) and **arm M** c_scale **0.1** (the mctx
  default, the record's original setting). Both keep the min-max rescale of completed Q (the mctx form, which the
  audit found this search matches in form). The step matches of each arm play both seats at that arm's c_scale.
- **Why two arms and not one**: on a rescaled Q the best-to-worst gap is always the full range, so c_scale 1.0 puts
  at least 50 logits between the best and worst root move whatever the real difference; whether the paper's chess
  runs rescaled is not verified (the appendix was not read). The pilot's c_scale-0.1 cells from random weights gave
  target entropy 2.32 against prior entropy 3.38 (KL(target ‖ prior) 1.00). The coordinator expects 1.0 to be too
  sharp from random weights; the owner expects the scale to matter little that early. The arms decide.
- **Order and length**: P to generation 4, then M to generation 4, then one head-to-head; the winner continues to
  generation 11 and the other arm stops, banked.
- **Net: `s256x8`** (16,001,237 parameters), collect shape 6 processes × 128 games. Pilot at 64 sims, 120-ply
  games from random weights: `s256x8` 544 k plies/h at 3 × 128 and 595 k at 6 × 128 (peak 12,756 MiB);
  `s384x10` at 3 × 128 ran 398 k plies/h, 1.37× slower per ply than `s256x8`. The smaller net is chosen for
  generations per hour.
- **Games per generation**: the record's formula at 0.5 h, with plies/hour scaled by 64/100 from the pilot's 64-sim
  measurement (≈ 381 k plies/h, an estimate, not a measurement at 100 sims) and plies/game from the pilot's cap
  cell. The number is the launcher's `GAMES`, pinned in each arm's `run_config.json` and reported with the verdict.

**Rule (replaces nothing; adds the arm choice):**

- Each arm is read by the record's own clauses on its steps: KILL = two consecutive steps among 2–6 with
  UB95 < +20 (inside the first four generations that means steps 2–3 or 3–4). A killed arm stops; the other
  continues without a head-to-head. Both killed = the record's diagnose clause.
- **Head-to-head** (both arms at generation 4): P's generation-4 net (candidate) vs M's (reference), the record's
  yardstick command at 100 sims, 400 games, played twice — once with both seats at c_scale 1.0, once with both at
  0.1 (a net is trained toward its own arm's targets, so neither search is neutral). **Winner = the sign of the sum
  of the two point estimates; a sum of exactly 0, or an undefined one (a match scored 100 % or 0 %), goes to M**
  (the record's original setting). This is a selection rule for which arm continues, not a strength claim; the
  write-up reports both intervals and says "not resolved" for any match whose 95 % interval contains 0. An arm with
  a step whose LB95 ≤ 0 but no KILL still enters the head-to-head.
- **Cap hold**: the record's generation-1 `cap_share` > 0.50 hold applies to each arm's own generation 1. Arm P
  runs first; a re-plan after a hold is recorded as an amendment and applies to both arms alike (arm M is not
  launched under settings arm P could not use), so the arms stay identical except c_scale.
- The winner's steps 2–11 are then judged by the record's SUCCESS / NO-SUCCESS rule, unchanged.

Budget: ≈ 0.75 GPU-h per generation (collect ≈ 0.5 h, train, one 400-game match), so ≈ 3 GPU-h per arm to
generation 4, ≈ 0.3 GPU-h head-to-head, ≈ 5 GPU-h for the winner's generations 5–11.

**Confounds added**: the losing arm's c_scale is not re-tested later in the run; sequential arms share one seed, so
a difference at generation 4 is one sample per arm (the step matches inside each arm are the stronger reading); the
C sequential-halving schedule at 100 sims and 16 candidates gives cumulative visits 1, 4, 11, 27 per surviving move
where mctx's schedule gives 1, 4, 10, 28 (computed from the audit's two formulas; at 64 sims they agree).

**Conformance audit (GPT-6.2 Sol, read-only, on the pinned code; banked as
`reviews/gumbel_paper_conformance_sol.md` in the operations bank).** No flag in the SETTINGS block changes because
of it. It confirms: the sequential-halving allocation at 64 sims / 16 candidates equals mctx's (1, 2, 4, 8); the
root completed-Q mix, the σ form with c_visit 50, the non-root selection rule and the stored target formula
(softmax of log-prior + σ over all searched legal moves, no top-k truncation) match mctx in form; the planned
flags give Gumbel scale 1 with no second sampling of the played move. Deviations it adds to the list above, all
needing code and all left in place:

- tactical root shortcuts stay on: a mate in one is played with a one-hot target before any simulation, drawn or
  claimable-draw moves can be pruned from a root whose raw value is positive, solved roots return proof targets;
- inside the tree, unvisited children are valued with the node's running mean (W/N), not its raw network value;
- sequential halving keeps ceil(r/2) and rounds visits differently from mctx away from 64 sims / 16 candidates;
- transposition donors can supply priors and running Q to a fresh node; virtual-loss batching evaluates several
  descents on stale statistics;
- the stored target is float16 (very low-mass legal moves can drop to zero); the value loss is cross-entropy on
  win/draw/loss, not a squared error on a scalar; inputs are 175 planes with engineered features, mirrored with
  probability 0.5 when no castling rights remain.

The audit's own closest-to-the-paper flag set also asks for 400 sims, start-position-only openings, no mirroring,
virtual loss 0 and a 512-ply cap; none is adopted here (owner: 100 sims now, tune after the loop works; the rest
are the record's stated properties of this loop). Its statements about the paper's appendix are the auditor's
recollection and were not checked against the text.

## Launch note and verdict (2026-12-07): arms P and M — **NO-SUCCESS** by the registered rule; c_scale 1.0 chosen

**Launched** 2026-12-07 00:01 from pin `7617972af`, bank `rl-scratch-gumbel-20261206`. Settings as Amendment 1:
`s256x8`, 100 sims, 6 × 128 collect, **`GAMES = 1536`** (two waves of 768 slots; the formula gave 1,551 with the
pilot's cap cell: 595 k plies/h × 64/100 × 0.5 h / 122.8 plies per game). Pilot cap cell (192 games from random
weights at the 450-ply cap): `cap_share` 0.000, 122.8 plies per game after the book, 45 % tablebase-adjudicated.
All three arms' generation-0 weights are tensor-identical (the files differ only in metadata). Launcher idle check:
utilisation < 10 % (the pinned gate's own limit; the desktop idled at 2–11 %), with retry when the pinned gate
refuses.

**Amendment 1 wording corrected here**: the head-to-head tie-break sends only a sum of exactly 0 or an undefined
sum (+∞ − ∞) to M; a positive or +∞ sum is P (as the launcher's glue implemented). The index line's "≈ 17 GPU-h"
predated Amendment 1.

**GPU time (wall, one job at a time)**: P generations 1–4 2.44 h; M generations 1–4 3.05 h; head-to-head 0.19 h;
P generations 5–11 5.13 h; total **10.8 h**. The owner's CPU jobs shared the machine from about 00:07 (collection
ran 298–372 k plies/h in generations 2–11 against 455 k in generation 1, before they started).

**Arm choice (head-to-head at generation 4, 400 games each, 100 sims)**: P − M = **+520.9 [+455.1, +621.8]** with
both seats at c_scale 1.0 and **+759.1 [+653.0, +1060.7]** at 0.1. Sum +1,280 → **P continues**. Both intervals
exclude 0: at generation 4 the c_scale 1.0 arm is the stronger net under either search. The coordinator's
expectation (1.0 too sharp from random weights) was wrong; the owner's call was right. The claim holds at
generation 4 only: P's lead comes from generation 1 (+700 against +30 over random weights); over steps 2–4 arm M
gained more (+603 against +262) and its last step was still +68. Which c_scale is ahead later was not measured.

| Gen | Arm P step Elo [95 %] | rows | draw | target H | held-out policy CE | train value loss | held-out value NLL | updates |
|---|---|---|---|---|---|---|---|---|
| 1 | +700 [+602, +929] (vs random; reported only) | 160,006 | 0.115 | 0.25 | 2.625 | 0.867 | 0.805 | 297 |
| 2 | +90 [+56, +125] | 123,315 | 0.070 | 0.25 | 2.382 | 0.669 | 0.693 | 525 |
| 3 | +166 [+128, +208] | 120,845 | 0.057 | 0.33 | 2.643 | 0.448 | 1.339 | 455 |
| 4 | +6 [−26, +38] | 115,540 | 0.024 | 0.34 | 2.567 | 0.277 | 0.739 | 441 |
| 5 | +2 [−33, +37] | 116,655 | 0.040 | 0.37 | 2.528 | 0.238 | 0.899 | 433 |
| 6 | +72 [+38, +108] | 118,827 | 0.035 | 0.44 | 2.606 | 0.204 | 1.583 | 439 |
| 7 | 0 [−35, +35] | 115,374 | 0.033 | 0.48 | 2.620 | 0.194 | 0.897 | 436 |
| 8 | −20 [−55, +15] | 118,873 | 0.033 | 0.49 | 2.635 | 0.182 | 1.388 | 436 |
| 9 | +151 [+116, +190] | 117,357 | 0.034 | 0.57 | 2.654 | 0.179 | 1.330 | 442 |
| 10 | −100 [−137, −65] | 118,401 | 0.029 | 0.48 | 2.550 | 0.173 | 1.084 | 441 |
| 11 | +94 [+61, +130] | 127,823 | 0.038 | 0.53 | 2.576 | 0.166 | 1.401 | 457 |

Secondary (reported only): generation 6 vs 1 at 256 sims +352 [+305, +412], at 100 sims +348 [+300, +410];
generation 11 vs 6 at 256 sims **+61 [+28, +94]**; generation 11 vs 1 at 100 sims +456 [+399, +537].

Arm M (c_scale 0.1), steps 1–4: +30 [−4, +64] (vs random), +321 [+276, +376], +214 [+175, +258], +68 [+35, +101];
target entropy 1.87 → 1.58; held-out value NLL 0.91, 1.36, 1.93, 1.23 against training value loss 0.86, 0.49,
0.28, 0.22. Stopped at generation 4 by the arm rule (no KILL).

**Verdict (arm P, the registered rule)**: **NO-SUCCESS** — steps 4 and 5 have LB95 ≤ 0 (+6 [−26, +38],
+2 [−33, +37]). The sum of steps 2–11 is +462, above the +300 bar; the per-step clause is what fails. No KILL
(no two consecutive steps among 2–6 with UB95 < +20: step 4's UB95 is +38).

**Mechanism reading**:
- The loop learns fast from random weights (about +260 over steps 2–3 on top of generation 1), then gains slowly
  with large alternating steps: steps 7–11 are 0, −20, +151, −100, +94 (sum +125), and generation 11 beats
  generation 6 by +61 [+28, +94] at 256 sims. It is still improving, not flat: the direct 256-sim match gives
  +12 per generation (interval +6 to +19); the sum of the five 100-sim step matches gives +25 per generation and
  the difference of the two matches against generation 1 gives +22 (neither is a direct 11-vs-6 match at
  100 sims). Single steps are unreliable as a progress measure at this stage.
- **The value head memorises games.** Mean training value loss per phase falls monotonically 0.87 → 0.17 while
  value NLL on held-out games is 0.69 at generation 2 and then 0.74–1.58, above a uniform guess (1.10) at
  generations 3, 6, 8, 9 and 11, moving by up to 0.7 between consecutive generations. A generation is about
  118 k rows from 1,536 games (≈ 77 positions per game sharing one outcome label), each presented twice, in a
  window of about 3,000 games. Arm M shows the same gap. Held-out policy CE is no lower after generation 2
  (2.38; 2.53–2.65 after), but the target also got softer (entropy 0.25 → 0.5), which raises CE on its own;
  KL(target ‖ prior) at collection fell from 2.60 at generation 2 to 2.04 at generation 11, so the policy is
  still absorbing the search.
- c_scale: at 1.0 the stored target is near one-hot from the first generation (entropy 0.25 against a prior of
  2.9) and generation 1 is +700 over random; at 0.1 (entropy 1.9) generation 1 is +30 [−4, +64]. Why the sharp
  target is worth so much in the first generation is not established (a conjecture: it passes on the early
  tactical and tablebase signal almost undiluted; nothing banked separates those positions).

**Follow-up registered**: [2026-12-07 playout-cap arm K](2026-12-07-rl-scratch-gumbel-playout-cap.md) (more games,
fewer rows per game), launched 2026-12-07 10:50 against arm P's generation-10 and generation-11 nets.
