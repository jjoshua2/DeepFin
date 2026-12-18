# 2026-12-18 · Plan · KataGo techniques on the scratch net, then deeper collection, then Gumbel vs PUCT

**Plan, not a registration.** It fixes the order of work after [VM](2026-12-17-rl-scratch-vm-main-line.md), the
arms, and the reading rules each registration must copy. No GPU work starts from this file: every run below gets
its own record, merged before launch, with the exact commands of the code it pins.

**Owner direction (2026-12-18).** The project does not go the SL-only or outside-data route: no further SL-base
experiments ([SLP](2026-12-17-rl-slp-sl-base-scratch-recipe.md) stays DROP). Stockfish-mix games stay parked
([VS10](2026-12-10-rl-scratch-gumbel-arm-vs10-stockfish-tenth.md): harm at one depth, not adopted). The gap to
close is hundreds of Elo, so a difference of about 8 Elo does not matter and arms are chosen and sized to show a
clear gain. Order: (1) KataGo techniques as arms on the scratch net, (2) double the collection searches,
(3) check Gumbel against PUCT at 256 and 400 searches.

## What the scratch recipe trains today

Read from the code at `1cc654cb8` and the settings VM carries.

- **Two loss terms only**: the main policy (cross-entropy on the completed-Q improved policy, rows from full
  searches) at weight 1, and win/draw/loss on the one-hot game result at `w_wdl` 0.25 with square-root game
  weighting. `chess_anti_engine/simple_rl/learn.py` passes `w_soft`, `w_future`, `w_moves_left`,
  `w_categorical`, `w_sf_eval`, `w_volatility` and every Stockfish-target weight to the trainer as the constant
  0.0, and does not load those targets.
- **Soft-policy, future-policy and moves-left targets are written into every row by collection and never
  trained.** The heads exist in the net. The old production config trains them (`w_soft` 1.0, `w_future` 0.01,
  `w_moves_left` 0.02); the scratch loop was registered as "a plain Gumbel-paper loop first"
  ([2026-12-06](2026-12-06-rl-scratch-gumbel-loop.md)) and they were never switched on.
- **Collection**: Gumbel, 100 searches on full moves, 16 on fast moves, full share 0.25, 16 candidates, `c_visit`
  50, `c_scale` 1.0, no tree reuse, root noise on full moves only, move temperature 0, resign at −0.9 with 10%
  play-through, tablebase adjudication, 3,840 games a generation. **A fast move stores no row at all**, so the
  value head trains on about a quarter of the positions played.
- **Replay**: two generations, every row presented exactly twice, uniform.

## KataGo techniques: status and judgement

| Technique | In the repo | In the scratch recipe | Judgement |
|---|---|---|---|
| Playout-cap randomisation | yes | **on** ([arm K](2026-12-07-rl-scratch-gumbel-playout-cap.md)) | nothing to do |
| Value training on fast-move positions | yes (`--fast-value-rows`) | off; arm VR was withdrawn before launch | **arm F** |
| Auxiliary soft policy target | target stored, head exists | off (weight fixed at 0) | **arm A** |
| Auxiliary future-policy target | target stored (own move two plies on), head exists | off (weight fixed at 0) | **arm A** |
| Policy-surprise weighting | signal stored in every row; old production samples by it | no consumer | **arm S** |
| Short-term value targets | no | – | **arm T**, second wave (needs new row fields, heads and a loss) |
| Forced playouts and policy-target pruning | no | – | **not applicable under Gumbel**, see below |
| Value-error head, uncertainty-weighted playouts, optimistic policy, subtree value bias | no | – | not now: search-side changes that need a new head first |
| Growing replay window | no | fixed two generations | not now: the four-generation window read HARM ([VW](2026-12-11-rl-scratch-gumbel-interleaved-arms-ve-vw.md)) |
| Moves-left head (lc0, not KataGo) | target stored, head exists | off | flag added with arm A, stays 0: it was 0.001% of the old production loss and has no ablation |

**Forced playouts and policy-target pruning.** KataGo forces a minimum number of visits onto root moves that
Dirichlet noise selected, then removes those forced visits from the visit-count target. Both repair a
visit-count target under PUCT. The scratch loop has neither problem: the root samples its candidates without
replacement, sequential halving gives every sampled candidate visits by construction, and the target is the
softmax of prior logits plus completed Q over all legal moves, not visit counts. There is no visit-count
distortion to prune. They become relevant only if step 3 ends with PUCT collection.

**Search value in the value target** (`--value-search-weight`) is not on the list. It is not a KataGo technique,
and on the SL base it lost: search-only −15.78 [−20.28, −11.29], half-and-half −4.95 [−9.35, −0.55] at 64
searches. Arm T is different: auxiliary heads on averaged *future* search values, main value target unchanged.

## Step 1 · KataGo arms (run VK)

All lines fork from the newest sealed main-line generation with full state and are interleaved generation by
generation, the control being the main line itself (convention of
[2026-12-11](2026-12-11-rl-scratch-gumbel-interleaved-arms-ve-vw.md)). 3,840 games a generation in every line.

| Line | Change against M | Cost against M |
|---|---|---|
| **M** | none (control, the main line continuing) | 1 |
| **A** | auxiliary policy targets on: soft policy at temperature 4, weight 1.0; future policy, weight 0.15 | about 1 |
| **S** | policy term of each row weighted `0.5 + 0.5 · KL_i / mean KL`, KL(search target ‖ prior) recomputed from the stored prior and target, mean taken over the generation's policy rows | about 1 |
| **F** | fast moves also store a value-only row (`--fast-value-rows`) | about 4× the rows in the learn step; measured, see below |
| **T** (wave 2) | auxiliary heads on exponentially averaged future search values at short horizons | about 1 |

Choices that the registration must state as fixed before launch, with the reason:

- **A, soft weight 1.0 and not KataGo's 8.** Weight 1.0 is the only value this codebase has run; 8 would cut the
  value term's share of the trunk gradient several-fold on a line whose value settings were tuned at the current
  shares. The first generation's realised trunk-gradient share of each term is reported. Temperature 4 is
  KataGo's; the stored target is at 2.0, so collection gets a setting for it whose default leaves M's rows
  byte-identical.
- **A, future policy as stored.** It is the mover's own move two plies on, taken from that ply's search whether
  full or fast (about three in four are fast). KataGo's is the opponent's next move. Stated, not changed.
- **S, policy term only.** KataGo weights the whole row; here the value term already carries the square-root
  game weight and stays untouched. Weights are not capped; the registration reports their distribution.
- **F at equal time.** Its learn step costs more, so F is read by the equal-time rule of
  [VHD](2026-12-15-rl-scratch-gumbel-vhd-head-step.md): F runs the number of generations that fits M's elapsed
  time. A and S are expected within 5% of M's time; if not, the same rule applies to them.
- **T is built while wave 1 runs** and is registered separately. It needs per-ply future values in finalize
  (which sees every ply, fast ones included), new heads, and therefore a fork that adds parameters.

**Size.** 24 generations for M, A and S. Wave 1 is about 11 GPU hours of generations and about 4 of matches.

**Yardstick.** The Stockfish panel of [VM](2026-12-17-rl-scratch-vm-main-line.md) and
[VLR](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md): last four generations of each line, 400 opening
pairs a block, 1,600 pairs a line at each depth, rung from a never-reused pilot, validity bands unchanged.
**256 searches decides; 100 is reported.** A line difference on this panel has an interval of about ±16.

**Rule, per arm against M at 256 searches.**

- **CLEAR GAIN**: lower bound above zero. The arm is adopted into the main line.
- **HARM**: upper bound below zero. Dropped.
- **NO CLEAR GAIN**: anything else. The lever stays off. This is deliberate: an arm that cannot show itself on
  a ±16 panel is not what this plan is looking for.

Three arms share one control, so the chance that at least one reads CLEAR GAIN with no true effect is about 7%.
A gain therefore counts as established only when it repeats: wave 2 forks from the best adopted line, and its
control carries the adopted lever. If two arms read CLEAR GAIN, wave 2 adds a line with both.

**Mechanism readings, deciding nothing**: per-term loss and trunk-gradient shares, policy entropy of target and
prior, value calibration by `scripts/value_regret.py` conventions of the VLW record, rows per generation,
learn-step seconds.

## Step 2 · Double the collection searches (run VH2)

Fast 16 → 32 and full 100 → 200, everything else as the main line then stands. Registered after step 1's
verdict, because it forks from whatever the main line then is.

What is already known:

- Doubling **both** has never been run. Every depth arm raised full moves to 256 and left fast moves at 16.
- Those arms, at generations 21–67: +47.6 [+23.3, +71.8] at 256 searches at equal generations
  ([fork VA/VD](2026-12-10-rl-scratch-gumbel-after-va-extension-3.md)), but +9.0 [−5.1, +23.1] at equal cost
  ([depth at equal cost](2026-12-10-rl-scratch-gumbel-depth-equal-cost.md)), read NOT RESOLVED, "the 100-sim
  recipe stays on cost". None has run since generation 67, nor under resign, the playing average, the current
  learning rate or heads-only collection.
- With 16 candidates, a 16-search fast move considers 8 candidates and a 32-search one considers 16; fast moves
  are three quarters of the moves played, so this changes the games, not only the targets.
- `c_scale` stays 1.0. The target sharpens with visit count at fixed `c_scale`; that is part of the treatment
  and is reported (target entropy), not corrected. Sharpening without depth lost
  ([arm Q](2026-12-08-rl-scratch-gumbel-equal-compute-and-arm-q.md)).
- At 200 searches the collector's own memory check refuses six processes of 128 games (about 32 GiB against 27
  usable); four processes fit. The process count sets the random streams, so it is part of the line's settings.

**Design.** Two interleaved lines, M and H, same elapsed time; H runs fewer generations (expected cost about
1.9× a generation). **Deciding reading: equal time at 256 searches**, same panel and the same three verdict
words. The equal-generation difference is reported beside it, because the two have disagreed before and the
owner may weigh generations over hours.

## Step 3 · Gumbel vs PUCT at 256 and 400 searches

The Gumbel paper's claim is about training: at a few hundred searches a Gumbel learner and a PUCT learner end
up close, and Gumbel wins below that. What exists here:

- **No PUCT collector.** PUCT was retired from self-play and matches on 2026-11-14 and is refused at every
  boundary. It survives in the UCI engine only (batched virtual-loss PUCT, visit-leader move, no root noise, no
  policy-target output).
- **One same-net comparison on record**, offline and on old production nets at 256 searches (ledger,
  2026-07-24): PUCT-minus-Gumbel expected regret +11.64 cp [+5.27, +18.21] on one checkpoint and +5.26
  [−3.99, +13.51] on the other; no game match was ever played.

So the check has two stages, and only the first is cheap.

- **3a · play strength, same net (run GP).** The UCI engine with one net on both sides, Gumbel against PUCT, at
  256 and at 400 nodes, through `scripts/match_vs_uci.py`. It answers "is our PUCT as strong a *player* as our
  Gumbel at these counts". It does not answer the training question. Stated limits: the UCI Gumbel uses the
  play shape (not the training shape), and the PUCT gather size must be set small enough that 256 nodes is not
  one or two batches. Needs no new search code; can run whenever the GPU is free, including before step 1.
- **3b · training comparison.** Needs a PUCT self-play driver (many games at once, root noise, temperature,
  visit-count target) and then forced playouts and target pruning with it. That is a build of days, not hours.
  **It is started only if step 2 adopts the deeper collection and 3a does not show PUCT clearly weaker**, and
  the owner confirms the build.

## Order and what fills the GPU

1. VM ends; its end matches and verdict.
2. While the arm code is written and reviewed: the main line continues from VM's final boundary (the short
   continuation VM's record already provides for), and run GP (3a) when it is registered.
3. Run VK wave 1 (M, A, S, F) from the newest sealed main-line generation.
4. Wave 2: T, and the repeat of any gain.
5. Run VH2. Then the 3b decision.

Every run pins a commit that contains the supervisor fix of #2040.

## Confounds and limits

- Arms in one wave differ by one lever each, but each line plays its own games, so a difference is the lever
  plus its effect on the data it then trains on. That is the quantity of interest.
- Snapshot noise between nets (about 10 Elo per net) is not in the panel's intervals.
- The panel's Stockfish rungs and direct matches between scratch nets have disagreed before; the rule above
  reads the panel only.
- The 256-search ruler was near its top rung at generation 151; the pilot picks the rung again for each run.
