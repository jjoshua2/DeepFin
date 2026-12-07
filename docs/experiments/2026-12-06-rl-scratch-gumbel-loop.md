# 2026-12-06: RL — a plain Gumbel self-play loop from random weights (registered, not launched)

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
- **Search** (Danihelka et al. 2022 values where a flag exists): 64 sims, m = topk 16, c_visit 50, c_scale 1.0,
  min-max Q rescale (as mctx), policy temperature 1, no playout cap (`--full-prob 1.0`), Gumbel scale 1 on every move
  (`--root-noise 1 --root-noise-after 1`), play the sequential-halving survivor (`--temp-start 0 --temp-floor 0`),
  fresh tree every move (`--no-tree-reuse`), virtual-loss weight 1 (the batched-descent default; mctx runs
  simulations one at a time). Corrected rules: `--draw-rule threefold --repetition-draw in_tree_twofold`. The block
  is the launcher's SETTINGS; a separate paper-conformance audit reconciles it before launch.
- **Data**: openings from the shared TRAIN/EVAL split used since RL run 1 (8-move + 2-move books, `cycle`
  sampling); Syzygy (production pair) in search and adjudication, per the owner's tablebase rule — on this strict
  route a game unresolved at 450 plies stores **no rows**, so its share is banked (`cap_share`). Stockfish runs only
  as the handle `play_batch` requires (1 node); no target uses it.
- **Loop shape**: many short generations. `GAMES = floor(plies_per_hour × 0.75 h / 200 plies)`, plies/hour from the
  pilot (fixed sims make a ply's cost nearly independent of the weights; 200 plies/game is a prior for weak nets,
  re-planned once from gens 1–2 if a collect falls outside 0.5–1.1 h). Target: collect + train + match ≤ 1.5 h.
  Prior: the 61 M SL base ran 551 k plies/h at 3 × 128, 64 sims, full plies (phase B arm C).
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
seats on the loop's search, corrected rules, no root noise. Run by the launcher after each generation:

```bash
PYTHONPATH=. python -u scripts/arena_standard.py --mode matched_sims --search-shape training --sims 64 \
  --games 400 --openings <split>/eval.pgn --opening-plies 16 --max-plies 600 --on-max-plies draw \
  --draw-rule threefold \
  --cand-gumbel c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold \
  --ref-gumbel  c_scale=1.0,c_visit=50,topk=16,policy_temp=1.0,repetition_draw=in_tree_twofold \
  --no-gumbel-noise --compile off --syzygy <production pair> --max-concurrent-games 128 --eval-max-batch 4096 \
  --device cuda --seed 2026120602 --candidate <loop>/gen_<k>/train/model.pt \
  --reference <loop>/gen_<k-1>/train/model.pt --out <run>/arenas/g<k>_vs_prev_s64/results.jsonl ...
```

The `--cand-gumbel`/`--ref-gumbel` overrides matter: `--search-shape training` alone reads c_scale 0.1 and the old
repetition rule from the production yaml, and the loop's built-in `evaluate` stage passes neither. Elo and 95 % CI
come from the pentanomial pair counts (the arena's formula, recomputed by `scratch_glue.py readout`).

Secondary, reported only: at generations 6, 11, 16, … N vs N−5 at 256 sims and N vs generation 1 at 64 sims (the
absolute scale); N vs the SL base at 64 sims once the loop is within reach of it (`SL_ANCHOR=1`, an amendment).
Step 1 (generation 1 vs random weights) is reported only: its Elo is unbounded.

## Pre-committed rule

- **SUCCESS**: steps 2–6 each have LB95 > 0, AND the sum of the step 2–11 point estimates is ≥ +300 Elo.
- **KILL / diagnose**: two consecutive steps among 2–6 with UB95 < +20. Stop the loop, diagnose from the
  mechanism readings and banked games; no new settings are tried inside this record.
- Otherwise NO-SUCCESS once SUCCESS cannot be met (the loop may run to step 11 for the readings), else RUNNING.
- Readout horizon: step 11 (11 generations). Budget: pilot ≈ 0.5 GPU-h; ≤ 1.5 GPU-h per generation; ≈ 17 GPU-h to
  the readout, plus ≈ 1 GPU-h of secondary matches.

## Mechanism readings (every generation, from the run's own manifests; `run/readout.json`)

Policy entropy and target entropy (collect), KL(target ‖ prior), draw and decisive rate, mean game length and
`cap_share`, held-out policy CE and value NLL before/after the phase (held-out = 5 % of each window's games),
probe KL previous → new, realised LR per group, collect and train wall time. Expect the target to be far sharper
than the prior early (c_scale 1 on a min-max-rescaled Q gives up to ≈ +50 logits; the CPU smoke at 8 sims gave
target entropy 0.04 vs prior 3.2): read that as the paper's improved policy, not as a fault, unless policy entropy
collapses with no strength gain.

## Recovery

Each generation keeps its collect (games, shards, manifests), its trainer checkpoint (weights, optimizer and
scheduler state) and its arenas; sampling order and RNG streams are re-derived from the pinned seed and the
presentation ledger. Resume = rerun the launcher: sealed stages are skipped, an unfinished arena is replayed whole.
`run/loop/STOP` drains a running collect without bias. Nothing touches the live run or the SL-base chains.

## Deviations from the paper, and confounds

Openings from books instead of the start position; Syzygy adjudication and in-search probes; capped games dropped
(strict route); virtual loss 1; discrete generations with a two-generation window instead of a continuous replay
buffer. Each is a property of this loop, not a variable under test. One run, one seed.

## Next, one at a time, only after SUCCESS

1. KataGo playout-cap randomisation (`--full-prob`, `--fast-sims`), same rule shape vs this loop's chain.
2. lc0-style diff focus. Each gets its own record.
