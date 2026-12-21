# 2026-12-18 · Plan · KataGo techniques on the scratch net, then deeper collection, then Gumbel vs PUCT

**Plan, not a registration.** It fixes the order of work after [VM](2026-12-17-rl-scratch-vm-main-line.md), the
arms, and the reading rules each registration must copy. No GPU work starts from this file: every run below gets
its own record, merged before launch, with the exact commands of the code it pins.

**Amendment, 2026-12-18 (before any launch).** Step 1's arms A8 and A1 (soft and future policy targets together,
soft weight 8 or 1) are replaced by one lever per line: A (soft target alone, weight 1) and U (future target
alone, weight 0.15), beside M and S. The owner decided this on the pre-launch gradient shares: at soft weight 8
the soft term takes about three quarters of the trunk gradient and the value term's share falls about four-fold.
The family of three arms, the bound and the false-positive statement are unchanged; if both A and U read CLEAR
GAIN, wave 2 adds the pair. The registration is [VK](2026-12-18-rl-scratch-vk-katago-arms.md); the body below is
left as written.

**2026-12-19:** step 1 wave 1 read: no arm adopted (A and U NO CLEAR GAIN, S UNREAD on elapsed time;
[VK's verdict](2026-12-18-rl-scratch-vk-katago-arms.md#verdict-on-2026-12-19)); wave 2 runs as part of
[VN](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md) (registered, not launched).

**2026-12-20:** wave 2 and step 2 read in VN: neither the short-term value target (arm T) nor the deeper collection (32
/ 200 searches) reads CLEAR GAIN at equal time, so neither is adopted, the main line stays M, and step 3b's first
condition is not met ([VN's
verdict](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md#verdict-on-2026-12-20)). Step 2's question gets one
second and last look, over three times the length, in [VO](2026-12-20-rl-scratch-vo-deeper-collection-second-look.md)
(registered, not launched).

**2026-12-21:** that second look was not taken. VO was amended before its launch to compare a corrected Gumbel search (F)
with the main line, and F reads CLEAR GAIN at 256 searches, played with F's own search ([VO's
verdict](2026-12-20-rl-scratch-vo-deeper-collection-second-look.md#verdict-on-2026-12-21)). Step 2's question stays open.

**Owner direction (2026-12-18).** The project does not go the SL-only or outside-data route: no further SL-base
experiments ([SLP](2026-12-17-rl-slp-sl-base-scratch-recipe.md) stays DROP). Stockfish-mix games stay parked
([VS10](2026-12-10-rl-scratch-gumbel-arm-vs10-stockfish-tenth.md): harm at one depth, not adopted). The gap to
close is hundreds of Elo, so a difference of about 8 Elo does not matter and arms are chosen and sized to show a
clear gain. Order: (1) KataGo techniques as arms on the scratch net, (2) double the collection searches,
(3) check Gumbel against PUCT at 256 and 400 searches.

**Reading convention for every run below: 256 searches decides, 100 is reported** (the owner's rule since
2026-12-17, as in VM). Records up to 2026-12-16, including VHD whose equal-time rule is reused here, held both
depths co-primary; that is not carried over.

## What the scratch recipe trains today

Read from the code at `1cc654cb8` and the settings VM carries.

- **Two loss terms only**: the main policy (cross-entropy on the completed-Q improved policy, rows from full
  searches) at weight 1, and win/draw/loss on the one-hot game result at `w_wdl` 0.25 with square-root game
  weighting. `chess_anti_engine/simple_rl/learn.py` passes `w_soft`, `w_future`, `w_moves_left`,
  `w_categorical`, `w_sf_eval`, `w_volatility` and every Stockfish-target weight to the trainer as the constant
  0.0, and does not load those targets.
- **Soft-policy, future-policy and moves-left targets are written into every row by collection and never
  trained.** The heads exist in the net. The old production config trains them (`w_soft` 1.0, `w_future` 0.01,
  `w_moves_left` 0.02); the scratch loop was registered as a plain Gumbel self-play loop with value on the game
  outcome only and nothing else on ([2026-12-06](2026-12-06-rl-scratch-gumbel-loop.md)), and they were never
  switched on.
- **Collection**: Gumbel, 100 searches on full moves, 16 on fast moves, full share 0.25, 16 candidates, `c_visit`
  50, `c_scale` 1.0, no tree reuse, root noise on full moves only, move temperature 0, resign at −0.9 with 10%
  play-through, tablebase adjudication, 3,840 games a generation. A fast move stores no row.
- **Replay**: two generations, every row presented exactly twice, uniform.

## KataGo techniques: status and judgement

KataGo's own statements, read on 2026-12-18 from the paper (arXiv 1902.10565) and the project's methods notes:
the paper's ablations put each technique at a 1.25× to 1.65× training-time factor to equal strength (playout cap
1.37×, forced playouts with target pruning 1.25×, auxiliary policy targets 1.30×); the notes call policy-surprise
weighting "one of the larger improvements" between two runs and say the soft policy target "appears to greatly
improves the speed of learning of the policy", both without a number; for short-term value targets they claim
nets "train slightly faster". None of this is a measurement on chess or under Gumbel.

| Technique | In the repo | In the scratch recipe | Judgement |
|---|---|---|---|
| Playout-cap randomisation | yes | **on** ([arm K](2026-12-07-rl-scratch-gumbel-playout-cap.md)), as KataGo runs it: only full-search moves are recorded | nothing to do |
| Auxiliary soft policy target | target stored, head exists | off (weight fixed at 0) | **arms A8, A1** |
| Auxiliary future-policy target | target stored (own move two plies on), head exists | off (weight fixed at 0) | **arms A8, A1** |
| Policy-surprise weighting | signal stored in every row; old production samples by it | no consumer | **arm S** |
| Short-term value targets | no | – | **arm T**, second wave (needs new row fields, heads and a loss) |
| Forced playouts and policy-target pruning | no | – | **not applicable under Gumbel**, see below |
| Subtree value bias correction | no | – | not now: a search-side change, and none is in this step |
| Value-error head, uncertainty-weighted playouts, optimistic policy | no | – | not now: search-side changes that need a new head first; arm T's heads are their prerequisite |
| Growing replay window | no | fixed two generations | not now: the four-generation window read HARM ([VW](2026-12-11-rl-scratch-gumbel-interleaved-arms-ve-vw.md)) |
| Moves-left head (lc0, not KataGo) | target stored, head exists | off | setting added with arm A, stays 0: it was 0.001% of the old production loss |
| Value rows from fast moves (this repo's option, not KataGo) | yes (`--fast-value-rows`) | off | not run, see below |

**Forced playouts and policy-target pruning.** KataGo gives every root child that has any visits a minimum
number of forced visits, in proportion to the square root of its noised prior times the total, and then
subtracts those extra visits from the visit-count target unless the move proved good. Both repair a visit-count
target under PUCT with Dirichlet noise. The scratch root is built differently: on full moves it samples its
candidates without replacement, sequential halving gives every sampled candidate at least one visit, and the
target is the softmax of prior logits plus transformed completed Q over all legal moves, not visit counts. So
there are no forced visits to add and no visit counts to prune. What Gumbel keeps is its own low-visit problem:
at 100 searches and 16 candidates the rounds give 1, 3, 7 and 16 visits, so half the candidates end on one
visit and that single-visit Q enters the target at full scale. Neither KataGo technique addresses that; more
searches (step 2) does. They become relevant only if step 3 ends with PUCT collection.

**Value rows from fast moves** are not part of KataGo's design: its paper records only full-search moves, and
its later notes record a fast-search position only when the search result was very surprising. Here the option
exists, and its one registration ([VR](2026-12-11-rl-scratch-gumbel-arm-vr-fast-value-rows.md)) was withdrawn
before launch. Two reasons hold today. The flag alone is not one lever: at batch 512 it means about four times
the optimizer steps a generation for every parameter, a quarter of the policy rows in each batch, four times
the weight decay and a four times shorter averaging horizon per generation; holding steps constant needs batch
2048, which is its own change. And its premise was withdrawn: the held-out minus train value gap was +0.015.
It is not in this plan.

**Search value in the value target** (`--value-search-weight`) is not on the list. It is not a KataGo technique,
and on the SL base it lost against the policy-only parent at 64 searches: search-only −15.78 [−20.28, −11.29],
half-and-half −4.95 [−9.35, −0.55]
([value follow-up](2026-11-27-rl-value-followup-after-deep-fast.md)). Arm T is different: auxiliary heads on
averaged *future* search values, main value target unchanged.

## Step 1 · KataGo arms (run VK)

All lines fork from the newest sealed main-line generation with full state and are interleaved generation by
generation, the control being the main line itself (convention of
[2026-12-11](2026-12-11-rl-scratch-gumbel-interleaved-arms-ve-vw.md)). 3,840 games a generation in every line.
Collection settings are identical in every line of wave 1; the lines differ in the learn step only.

| Line | Change against M | Cost against M |
|---|---|---|
| **M** | none (control, the main line continuing) | 1 |
| **A8** | soft policy at temperature 4, weight 8; future policy, weight 0.15 (KataGo's published values) | about 1 |
| **A1** | as A8 with soft weight 1 | about 1 |
| **S** | main policy term of each row weighted `0.5 + 0.5 · KL_i / mean KL` | about 1 |
| **T** (wave 2) | auxiliary heads on exponentially averaged future search values at short horizons | about 1 |

Choices that the registration must state as fixed before launch, with the reason:

- **A is two levers on purpose.** Soft policy and future policy are switched on together, as KataGo runs them;
  the plan does not spend a line on telling them apart. A reading on A8 or A1 is a reading on the pair.
- **A, two soft weights.** KataGo's notes give weight 8 because the soft term's gradients are much smaller than
  the main policy's. Weight 1 is the only value this codebase has run, and 8 could dilute the value term's share
  of the trunk gradient on a line whose value settings were tuned at the current shares. One line each; the
  first generation's trunk-gradient share of every term is reported, with the norms of the two auxiliary heads
  at the fork (they have had no gradient for about 350 generations).
- **A, soft target derived in the learn step** from the stored main target at temperature 4, so collection and
  stored rows are the same as M's. Under Gumbel the main target already covers every legal move through
  completed Q, so it is denser than the visit-count target KataGo's claim was made on.
- **A, future policy as stored.** It is the mover's own move two plies on, taken from that ply's search whether
  full or fast (about three in four are fast). KataGo's is the opponent's reply on the next move. Stated, not
  changed.
- **S, three stated differences from KataGo.** KataGo resamples whole rows by this weight, measures surprise
  against the noised prior, and lets very surprising fast-search positions into the data. Here the weight
  multiplies the main policy term only (the value term already carries the square-root game weight), the prior
  is the stored root prior, and fast moves still store nothing. KL is KL(search target ‖ prior), recomputed from
  the stored fields; the mean is over the policy rows of the row's own collected generation, so a row has the
  same weight in both presentations. Weights are not capped; their distribution is reported.
- **Equal time.** A8, A1 and S are expected within 5% of M's elapsed time. If one is not, it is read by the
  equal-time rule of [VHD](2026-12-15-rl-scratch-gumbel-vhd-head-step.md) at 256 searches.
- **T is built while wave 1 runs** and is registered separately. It needs per-ply future values in finalize
  (which sees every ply, fast ones included), new heads, and therefore a fork that adds parameters. KataGo's own
  claim for it is small; its second use is as the prerequisite for the uncertainty techniques in the table.

**Size.** 24 generations a line. Wave 1 is about 9 to 12 GPU hours of generations for the four lines, M included
(VM's generations took about 5.6 minutes, VHD's lines about 2.9 hours each), and about 4 of matches.

**Yardstick.** The Stockfish panel of [VM](2026-12-17-rl-scratch-vm-main-line.md) and
[VLR](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md): last four generations of each line, 400 opening
pairs a block, 1,600 pairs a line at each depth, rung from a never-reused pilot, validity bands unchanged. A
line difference on this panel has an opening-sampling interval of about ±16.

**Rule, per arm against M at 256 searches.** The panel's interval does not hold the difference between two
snapshots of one line (about 10 Elo a net in VLR's estimate, 50 Elo² on a difference). The rule adds it: with
panel standard error `SE`, the bound is `1.96 · sqrt(SE² + 50)`, about ±21.

- **CLEAR GAIN**: point minus bound above zero. The arm becomes the main line.
- **HARM**: point plus bound below zero. Dropped.
- **NO CLEAR GAIN**: anything else. The lever stays off. This is deliberate: an arm that cannot show itself on
  this panel is not what the plan is looking for.

Three arms share one control. With the wider bound the chance that at least one reads CLEAR GAIN with no true
effect is about 7%; on the opening-sampling interval alone it would have been 15–20%. A gain still counts as
established only when it repeats, and that needs a line without the lever: **wave 2 keeps M running** beside
the adopted line W, 24 more generations each, and the gain is established if W − M reads CLEAR GAIN again on
wave 2's own panel. That is a second reading of the same two lineages on new nets and new games, not an
independent fork; the registration says so. New levers in wave 2 (T, or A with S if both read CLEAR GAIN) are
lines forked from W and are read against W.

**Mechanism readings, deciding nothing**: per-term loss and trunk-gradient shares, auxiliary head norms, policy
entropy of target and prior, surprise-weight distribution, value calibration as in the VLW record, rows per
generation, learn-step seconds.

## Step 2 · Double the collection searches (run VH2)

Fast 16 → 32 and full 100 → 200, everything else as the main line then stands. Registered after step 1's
verdict, because it forks from whatever the main line then is.

What is already known:

- Doubling **both** has never been run. Every depth arm raised full moves to 256 and left fast moves at 16.
- Those arms, at generations 21–67: the fork read +47.6 [+23.3, +71.8] at 256 searches and +16.4 [−8.0, +40.8]
  at 100 at equal generations, NOT RESOLVED under its two-depth rule
  ([fork VA/VD](2026-12-10-rl-scratch-gumbel-after-va-extension-3.md)); at equal cost +9.0 [−5.1, +23.1] at 256,
  NOT RESOLVED, "the 100-sim recipe stays on cost"
  ([depth at equal cost](2026-12-10-rl-scratch-gumbel-depth-equal-cost.md)). None has run since generation 67,
  nor under resign, the playing average, the current learning rate or heads-only collection.
- With 16 candidates, a 16-search fast move considers 8 candidates and a 32-search one considers 16; fast moves
  are three quarters of the moves played, so this changes the games, not only the targets.
- `c_scale` stays 1.0. The target sharpens with visit count at fixed `c_scale`; that is part of the treatment
  and is reported (target entropy), not corrected. Sharpening the target at 100 searches did not reproduce the
  depth gain ([arm Q](2026-12-08-rl-scratch-gumbel-equal-compute-and-arm-q.md), read DEPTH NEEDED).
- At 200 searches the collector's own memory check refuses six processes of 128 games (about 32 GiB charged
  against about 26 usable); four processes fit (about 21 GiB). The process count sets the random streams, so H
  differs from M in process count as well as in searches. Stated, forced by memory.

**Design.** Two interleaved lines, M and H, same elapsed time: M 24 generations, H the number that fits
(expected about 13 at about 1.9× a generation; with M at 24 the two elapsed times can be matched within VHD's
5%). **Deciding reading: equal time at 256 searches**, same panel, same bound and the same three verdict words.
The equal-generation difference is reported beside it, because the two have disagreed before and the owner may
weigh generations over hours.

## Step 3 · Gumbel vs PUCT at 256 and 400 searches

The Gumbel paper's claim is about training: at a few hundred searches a Gumbel learner and a PUCT learner end
up close, and Gumbel wins below that. What exists here:

- **No PUCT collector.** PUCT was retired from self-play and matches on 2026-11-14 and the collector's search
  settings refuse it. It survives in the UCI engine only (batched virtual-loss PUCT, visit-leader move, no root
  noise, no policy-target output).
- **One same-net comparison on record**, offline and on old production nets at 256 searches (ledger,
  2026-07-24), and it points both ways. As a *target*, PUCT's visit distribution had higher expected regret:
  PUCT minus Gumbel +11.64 cp [+5.27, +18.21] on one checkpoint and +5.26 [−3.99, +13.51] on the other, which
  the entry attributes to the visit target being diffuse (entropy 1.22 / 1.25 nats against 0.20 / 0.22). As a
  *move*, PUCT's most-visited move was better than the Gumbel target's top move: −13.86 cp [−26.55, −3.07] and
  −6.93 [−14.25, +0.48]. No game match was ever played.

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
3. Run VK wave 1 (M, A8, A1, S) from the newest sealed main-line generation.
4. Wave 2: M and the adopted line continue (the repeat of any gain), with T forked from the adopted line.
5. Run VH2. Then the 3b decision.

Every run pins a commit that contains the supervisor fix of #2040.

## Confounds and limits

- KataGo's reported gains are training-speed factors of 1.25× to 1.65× a technique on Go. On a line that gains
  a few tens of Elo over 24 generations (an assumption until VM is read), a factor of that size is a gain below
  the bound: an arm with a true +10 reads CLEAR GAIN about one time in seven. Step 1 can find a technique that
  does clearly more than that here; it is unlikely to detect, and cannot rank, techniques that do only what
  KataGo reports.
- Lines in one wave differ in the learn step only, but each line plays its own games, so a difference is the
  lever plus its effect on the data it then trains on. That is the quantity of interest. A8 and A1 carry two
  levers each (above).
- The snapshot term in the bound is VLR's estimate, not re-measured; VHD's blocks at 256 spread more than their
  own standard errors (between-block SD 29 against about 16).
- The panel's Stockfish rungs and direct matches between scratch nets have disagreed before; the rule above
  reads the panel only.
- The 256-search ruler was near its top rung at generation 151; the pilot picks the rung again for each run.
