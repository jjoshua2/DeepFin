# 2026-12-20 · VO · Does a corrected Gumbel search in collection clearly help the scratch main line?

**Registration, amended before any GPU work. Not launched.** Merged on 2026-12-20 as a comparison of doubled collection
search (H) against the main line; [amended the same day](#amendment-of-2026-12-20-line-f-in-place-of-h), before any
permit, claim or GPU job, to compare a corrected search (F) instead. Nothing is launched by this record; a coordinator
who did not write it reviews, merges and starts it. It follows
[VN](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md) and continues VN's main line M from where it ended.
Mechanics are VN's; what differs is written here.

**No pre-launch smoke was run: it is [waived](#the-smoke-is-waived), not passed** (`SMOKE_WAIVED` in
[`scripts/vo_checks.py`](../../scripts/vo_checks.py)). **Open before launch:** the two values of F, fixed by the
coordinator after the GPU games of 2026-12-20; and the claim's CPU checks on the sealed VN run, at the merged revision and
with torch, [before the permit is written](#before-the-permit-is-written).

## Amendment of 2026-12-20: line F in place of H

### What changed, and why

| | As first merged (#2058) | Now |
|---|---|---|
| Lines that run | M and H (32 / 200 searches) | **M and F** (M's searches on a fixed Q scale and, where `F_BATCH` is not 0, in smaller batches) |
| H | second and last look | **off, not taken** |
| L (half the learning rate) | off, pending the owner | **off: the owner declined it on 2026-12-20** |
| Deciding contrast | H − M | **F − M** |
| Search that plays the panel | the loop's | **F's scale decides; the loop's is reported** |
| Consequence | a new main line only on CLEAR GAIN | F also on the better point estimate, [rule below](#what-each-outcome-leads-to) |
| Panels | 1 | 2, [one deciding and one reported](#reading-it) |

- **Why.** At 256 equal nodes with one net, PUCT beat our Gumbel search by about 365 Elo (400 games). The offline diagnosis blames
  the scale of Q: the search divides the children's Q by their own spread (min-max) *and* uses `c_scale` 1.0, so
  a small, noisy difference in value is stretched to the full range and overrules the policy. Dividing by a fixed 2.0,
  the whole range of Q, removed about 45% of the Stockfish loss per move offline (0.0259 to 0.0140 at 256 nodes, 200 positions).
  By the review of #2060, a later check on 597 new positions found about 21%.
- **Why not H now.** H doubles the searches of a search with that fault, and by its own rule this would have been its
  last look. Its verdict would have been about the old search. H is neither closed nor read; a later run of it is a new
  registration and still counts as its second look.
- **Why L is off.** The owner declined another learning-rate line (passed on by the coordinator, 2026-12-20) and asked for search
  and target work first, because the compute should go to changes that could bring much larger gains.
- **What stays in force as first written:** [the parent](#the-parent) with what must stay on disk, [openings and
  seeds](#openings-and-seeds-across-unequal-forks), [elapsed time](#elapsed-time), [code and commands](#code-and-commands),
  the stops, [recovery](#recovery), the estimator, the bound and the words. **What no longer applies** is kept
  under [the first registration](#the-first-registration-m-and-h-superseded) and marked there.

### Lines

<!-- REGISTERED VALUES (checked against the code by tests/test_vo_record.py) -->

| Quantity | Value |
|---|---|
| Lines that run | M, F |
| M | VN's M, generations 400–447 (48), learning rate 0.00025 |
| F | VN's M, generations 400–447 (48), learning rate 0.00025 |
| `F_FLOOR` (F's `q_spread_floor`; M's is 1e-08) | 2.0 |
| `F_BATCH` (F's `gumbel_target_batch`; M's is 0) | 64 |
| `F_TOPK` (F's `topk`; M's is 16) | 16 |
| `SMOKE_WAIVED` (no smoke was run) | True |
| Elapsed time counted from generation | 375 |
| Generation jobs | 96 |
| Claim disk, GiB | 82.6 |
| GPU hours of generations (F's pace is an estimate) | 10.6–12.3 |
| Deciding panel, cells / GPU hours | 96 / 3.6 |
| Reported panel, cells / GPU hours | 64 / 2.4 |
| Pilot chunks | 18, 19 |

<!-- END OF THE REGISTERED VALUES -->

- **M**: unchanged. 3,840 games a generation at 16 / 100 searches, two-generation replay, learning rate 2.5e-4, value-head
  rate ×0.5, playing average 0.996, resign on.
- **F**: M's recipe with the scale changed and, where `F_BATCH` is not 0 or `F_TOPK` not 16, the batch or the width too. Each
  changes the search that plays every self-play move, and through it the stored policy target and the stored search value:
  - **The scale.** `q_spread_floor` 2.0: the completed Q is divided by max(spread, 2.0), and the spread of Q in [−1, 1] is
    never above 2, so the divisor is fixed. The same number goes to the root halving, the interior rule and the stored target.
  - **The batch.** `gumbel_target_batch`, a collect setting new in this change. It counts leaves over **all 128 boards** of a
    search call, not per game; it is not the engine's `MinibatchSize`. At 0, M's value (1,024 leaves), a process evaluates several
    visits of a halving round at once. With a smaller batch it evaluates after fewer, so later visits see fresher results.
  - **The width.** `topk`, the number of root moves the halving starts with (`F_TOPK`). At 16, M's, nothing changes; 8 is
    the narrower search. *Added 2026-12-20 while VO was held, before it launched.*
- **Why the batch may change with the scale.** Offline at 100 searches (768 positions) the fixed scale alone moved the
  target's expected Stockfish loss by −0.0015 ± 0.0020, which is not resolved; with the smallest batch as well it was
  −0.0049 ± 0.0027 (0.0260 to 0.0211). The review of #2060 measured the same 0.0211 at a batch of 64 and at 1. So at 64 or 1,
  F is one intervention, "the corrected search", and no line separates its parts. At 0, F tests the fixed scale alone.
- **F's values are the coordinator's to fix before launch**, from the GPU games of 2026-12-20: one commit that changes
  `F_FLOOR`, `F_BATCH` and `F_TOPK` in [`scripts/vo_checks.py`](../../scripts/vo_checks.py) and the rows above. What the
  candidates cost is [in the table below](#what-a-generation-of-f-costs). A floor below 1.0, a batch above 256 or a topk other than
  16 outside 2 to 8 is refused, because the live proof could not tell it from M's, and so is a change of any other collect
  setting, which nothing here proves. At M's own value a setting counts as unchanged; all at M's is refused.

**What the batch does to the evaluator.** Simulated on positions of VN's M-399 games with all 128 boards live (a quarter at 100
searches, a stub net). The last column prices GPU time alone, with the model fitted to VN (0.95 ms a forward, 23 µs a row):

| `F_BATCH` | Evaluator calls a ply | Forwards a round of 128 moves | GPU time of the collect against M |
|---:|---:|---:|---:|
| 0 | 0.069 | 15.4 | – |
| 256 | 0.120 | 18.3 | +4% |
| 128 | 0.160 | 23.4 | +9% |
| 64 | 0.218 | 30.9 | +14% |
| 32 | 0.275 | 38.2 | +21% |
| 16 | 0.308 | 42.4 | +24% |
| 1 | 0.557 | 74.2 | +54% |

With 32 full boards a round of the halving has at least 64 leaves a visit, so 64 already evaluates after nearly every visit.
Below it, mostly small calls of boards with few moves are added. **The fixed scale alone also raises the calls.** At a batch of 0
the review of #2060 measured +18% (+10% to +28%) with the real net and as much with a stub; the simulation here gives
0 to +3%. Why the two stubs differ is not known, and the real net's figure is the one to expect. Neither value
changes the leaf buffer or the memory charge: both follow the largest single request, which is the same.

#### What a generation of F costs

GPU time alone is too low an estimate: a process also waits for its own calls and has its own CPU work between them. A model of
the whole collect is better: M-399's real games with their emptying end, searches on a stub net, six processes at one GPU
queue, 1.2 to 3.0 ms of CPU a ply (the low end fits VN's two lines best). It puts M's collect at 266 to 271 s, where VN
measured 249 to 278 in its last nine. Still an estimate, not a timing:

| `F_FLOOR`, `F_BATCH`, `F_TOPK` | Calls a ply against M's | Seconds a generation above M's | GPU hours of generations | Deciding panel, cells / GPU hours |
|---|---|---:|---:|---:|
| 2.0, 64, 16 | near 2.6 | +79 to +152 | 10.6–12.3 | 96 / 3.6 |
| 2.0, 64, 8 | near 2.6 | +79 to +152 | 10.6–12.3 | 96 / 3.6 |
| 2.0, 1, 16 | near 8 | +229 to +294 | 12.6–14.2 | 96 / 3.6 |
| 2.0, 0, 16 | 1.0 to 1.3 | 0 to +15 | 9.5–10.5 | 64–96 / 2.4–3.6 |

The last row's seconds are a judgement, not a model result: the model gives none, and the upper end allows for the review's
+28%. The calls of the first row are the review's estimate (the model gives 2.8). The second row was not simulated: it copies
the first, because a full move evaluates as many leaves at either width (one a search), and the batch of 64 sets the calls. At
topk 8 the leaf buffer, and with it the evaluator's batch capacity, halves (2,048 rows instead of 4,096); the memory charge does
not change.

**Schedule.** M and F alternate, one generation each, from generation 400 to 447 (`vo_checks.schedule`).

### The live proof that F's search acted

A setting in a manifest proves nothing about the search. Every generation of **both** lines is therefore checked by the child and
the supervisor on what only the search can have left ([`scripts/vo_search.py`](../../scripts/vo_search.py)); a failure
rejects the generation, which ends the run. The numbers go into the generation's row (`lever.collect.search`).

1. **The stored targets.** From every shard, the full-search rows of one block of 512 are rebuilt from their stored
   root (log prior, child visits and Q, the net's value), once with the line's registered floor and once with the other one.
   At least 99% must equal the stored target (within 0.01 on every move) at the registered floor, and on at least 10%
   the two must differ by more than 0.05.
2. **The halving inside the C search.** A shared setting could reach the target and not the search. So the kept move is compared with
   the most visited other move, scored by each rule. Only Gumbel noise can put the kept move behind under the rule the
   search ran, and for two given moves it exceeds 8 logits about once in 3,000 (the kept move is one of up to 16, so this is no
   bound; the measured rates are below). F's kept moves must often be that far behind *by M's rule* and almost never
   by their own; M's almost never by M's.
3. **The batch.** Evaluator calls a ply, from the evaluator's own counters, against the line's generation 399. M: within 0.8 to 1.25.
   F with `F_BATCH` at 0: within 0.8 to 1.4, because the fixed scale alone raises them. F with a smaller batch: above 1.4,
   so more than the scale alone can show. This proves that a smaller batch acted, not which one: 256, 64 and 1 all pass.
4. **The width**, read only in a run in which a line changes `topk`, from every full row of every shard. A search at topk k
   considers min(k, legal) root moves and at 100 searches visits each of them, so no full row of a line may show more than
   its topk visited root children, and at least 90% of its rows with more legal moves than its topk must show exactly
   topk. A line at M's 16 must show more than 8 on at least 90% of its rows with 9 or more legal moves, and a narrower
   line must have more legal moves than its topk on at least half its rows, so that the cap is seen to bind. On VN's M and H (32,488 rows of 12 sealed generations, 2026-12-20) every row showed exactly min(16, legal)
   visited root children, and 91 to 92% had 9 or more legal moves. The proof itself, on all 68,869 rows of M-399 and all
   66,917 of H-388, passed at 16 and refused 8 and 4.
5. **The batch capacity** the collect realised must be the one the line's own settings ask for (2 × the 128 boards of a
   search call × topk rows): 4,096 for every line until now, 2,048 at topk 8. Until this change it was a fixed 4,096.

Measured on the CPU before registration. M's column is VN's M, 24 sealed generations and 70,695 rows. The fixed columns are 556
full-budget searches of the M-399 net on positions from its own games, through the collector's search call:

| | M's rule | Fixed 2.0 | Fixed 1.0 | Required |
|---|---:|---:|---:|---|
| Targets equal at the line's own floor | 100% in every generation | 100% | 100% | at least 99% |
| Rows on which the two floors differ by more than 0.05 | 46–51% | 47% | 28% | at least 10% |
| Kept move more than 8 logits behind, by M's rule | 0.01%, worst generation 0.03% | 2.9% | 1.8% | M at most 0.2%, F at least 0.4% |
| The same by the line's own rule | – | 0 of 556 | 0 of 556 | at most 0.2% |

VN's M-399 read as if it had been F's is refused: 39% of its targets are equal at 2.0.

A small real collect at a floor of 2.0 and a batch of 64 from the M-399 net, through the whole collector on the CPU (10 games, at most 34 plies,
317 rows, every move a full search), passes the checks of the scale: every target is equal at 2.0 and 37% at 1e-8, and the kept move is
more than 8 logits behind by M's rule in 2.8% of rows. The CPU keeps no evaluator counters, so the batch was not read from it.
The same at topk 8 (2.0, 64, 8; 10 games, 332 rows, 2026-12-20) passes both the scale and the width. Every target is equal at
2.0 and 28% at 1e-8; the two floors are apart on 55% of rows (at least 10% required); the kept move is more than 8 logits behind
by M's rule in 9.1% (at least 0.4%) and by its own in none. No row has more than 8 visited root children, and all of the 97% of
rows with more than 8 legal moves have exactly 8. Read as topk 16 or as 7, it is refused.

Rows whose visited children's Q differ by less than 0.001 are left out (about 1%, decided positions): there the min-max
target is rounding noise of the stored values and rebuilds under no rule.

### What the common start gives

M-400 and F-400 start from the same net, the same openings and the same seeds, and since both lines use the same generation
numbers they also draw the same openings and seeds in every later generation.

- **It gives** a comparison of the two first collects without a difference in net or openings: game length, resignations,
  target entropy, the share of moves that differ from the prior's. It also means that no opening favours one line.
- **It does not give** paired games. The two searches soon choose different moves, and from there the games have nothing in
  common. So there is no check that the first collects are equal, as L's would have had to be. From generation 401 the
  nets differ too. The panel's standard error is not smaller for it: each line is still one training lineage.
- **F's first learn step is half old.** The replay holds two generations, so F-400 trains half on M-399's rows with M's
  targets. From F-401 on, all rows are F's.

### Reading it

After the end seal, the same four-against-four panel as VN's (estimator, opponents, chunks 0–15, bound, pilot rule), played
**twice, each time by both lines with one search**. Each panel has its own pilot, rungs, cells and decision file.

| Panel | Search, for both lines | Role |
|---|---|---|
| `fixed` | the loop's player with `q_spread_floor` = `F_FLOOR`, and `topk` = `F_TOPK` only if F changes it | **decides** |
| `stock` | the loop's player, as in every earlier panel | reported |

- **Deciding reading: F − M at 256 simulations in the `fixed` panel, at equal elapsed time** from generation 375 (VN's time
  match and its 10% tolerance). As far as F is slower per generation, its four are earlier generations than M's.
- **Reported, deciding nothing:** 100 simulations (apart from the HARM clause below); the same contrast at **equal generations**,
  444–447 of both, in the `fixed` panel; and the whole `stock` panel at equal time.
- **Why F's scale decides.** It is the search we would play with if the scale is corrected, and the old one overrules the
  policy, which is the thing F's targets are meant to improve. **This favours F**: its nets were trained on
  that search's games, so `fixed` is F's home and `stock` is M's. Both are printed side by side, and a verdict that holds
  only at home is written down as that.
- **The batch is not part of either panel.** The panel's player keeps the default batch, the same for both lines.
- **The width is part of the deciding panel only if F changes it.** At `F_TOPK` 16 both panels play topk 16; at 8 the
  `fixed` panel plays topk 8 for both lines, and `stock` keeps 16.
- `stock` costs 2.4 GPU hours and nothing waits for it. It is played after `fixed`, when the GPU is free.
- If `F_FLOOR` is set to M's 1e-8 and `F_TOPK` is 16, the two searches are one, and `stock` alone is played and decides.
  At 1e-8 with a topk below 16 they differ in the width alone, and `fixed` decides.

### What each outcome leads to

Fixed now, from the `fixed` panel (`next_main_line` and `basis` in its decision file):

| F − M at 256 | Next main line |
|---|---|
| **CLEAR GAIN** (point − bound > 0), and 100 does not say HARM | **F**, continued from its own last net. The fixed scale becomes the default of later collects and panels. |
| **NO CLEAR GAIN**, point above 0, and 100 does not say HARM | **F, as a preference and not as a finding.** The record says "not resolved". |
| **CLEAR GAIN** or **NO CLEAR GAIN**, and 100 says HARM | **M.** After a CLEAR GAIN the two depths contradict each other, and that is looked into before anything else is changed. |
| **NO CLEAR GAIN**, point at or below 0 | **M.** The fixed scale may still be used for play, on the evidence of matches. |
| **HARM** (point + bound < 0) | **M.** The corrected search is not used for collection at this strength. |
| **UNREAD** | **M.** No reading was taken; anything further needs its own registration. |

**UNREAD at 100 counts as not HARM**: a reading at 100 outside its validity band takes nothing away from the one at 256.

The second and third rows are the rule the coordinator set for this amendment: without a clear difference take the better point
estimate at 256, unless the other node count shows clear harm. Since the review of #2060 the harm clause holds for a CLEAR GAIN too.
**What the rule costs:** with no true effect F is taken half the time. Before the harm clause, which can only lower the last
column, and with the panel's standard deviation of
10.7 Elo (the same for both lines):

| True lead of F over M | CLEAR GAIN | F taken |
|---:|---:|---:|
| −20 | 0% | 3% |
| −10 | 0% | 17% |
| 0 | 2.5% | 50% |
| +10 | 15% | 83% |
| +20 | 47% | 97% |
| +30 | 80% | 100% |

So a wrong choice is likely only between nearly equal lines, where little is lost. An effect near 8 Elo will not be resolved,
and need not be. The run is worth its time for an effect of +30 or more.

### Do earlier results depend on this fault?

Partly. Every collect and every panel of the scratch line until now used min-max with its `c_scale`, so each verdict compares nets that
were trained and played under it. As comparisons under that search they stand; none says anything about a fixed scale. Two
need care:

- **"`c_scale` 1.0 beat 0.1 by +521 / +759 at generation 4"** ([2026-12-06](2026-12-06-rl-scratch-gumbel-loop.md)) was measured under
  min-max only, at a very weak net. It is no evidence for 1.0 over 0.1 on a fixed scale, nor for min-max.
- **Deeper collection** (VD, D and H) doubled the searches of a search that let small value differences overrule the policy.
  What they read is about that search.

### Confounds

- **Where `F_BATCH` is not 0, two settings change at once**, as said above. If F wins, the parts are not separated; that
  would be a later run. Where `F_TOPK` is below 16 the width changes as well, and the deciding panel plays it too, so a
  win is the bundle's, at its own width, and not the scale's.
- **The resignation rule reads the kept move's value**, which the fixed scale overrates less. F may resign at another rate. Each
  line's false-resignation rate is measured on its own played-through games, and the stop applies as in VN.
- **F's collect may take longer.** That is inside the deciding reading, which is at equal time.

### Not shown without a GPU

- F's real calls a ply, pace and memory in six GPU processes. The counts above are simulated. For any batch that may be
  registered at least 1.5 times M's calls are expected, against the proof's bound of 1.4.
- A panel cell with the `fixed` search on the GPU. The player's options and the audit of its settings record are tested on the CPU.
- A collect and a learn step from M-399 with F's settings at this revision.
- At topk 8: the collect's realised batch capacity of 2,048 and its pace. The proofs of the scale and the width pass on a
  small CPU collect of the real net at (2.0, 64, 8) (above); no GPU collect at topk 8 has been run.
- *Closed by the review of #2060:* the live proof under the producer's interpreter, in which the child runs it. On two sealed
  generations of M it gave the same numbers there as under the supervisor's.

## The first registration (M and H), superseded

**Kept as merged in #2058.** Superseded by the amendment: this section down to *Not built here*, and below it *Deciding yardstick*
(contrast and number of panels), *Power, honestly*, *Consequences* and the H parts of *First generations*. The other sections are in force for M and F.

### This is H's second look, and the last (superseded)

- **Why it is taken: because the first was positive.** [VN](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md#verdict-on-2026-12-20)
  read H − M at +15.89 Elo [−5.08, +36.87] at 256 searches and −3.29 [−24.92, +18.34] at 100: NO CLEAR GAIN. A
  negative first reading would not have been followed up. A first look followed up because it was
  positive is on average too high, so +15.89 is not a fair estimate of H's effect.
- **VN's games stay out of the verdict.** Only nets this run makes are read, on games this run's panel plays. VN's
  scores are neither pooled with it nor read by `vo_panel.py`. A time match that would need one of VN's nets is UNREAD.
- **There is no third look.** Whatever this run reads, doubled collection search is not tried again at this strength
  with this recipe.
- **False positives.** With no true effect this reading says CLEAR GAIN about 2.5% of the time. Over the two looks
  together H's chance was at most 5%.

### Hypothesis (superseded)

Collecting at 32 searches on fast moves and 200 on full moves, instead of 16 and 100, yields a clearly stronger net
**in the same elapsed time**, counted from generation 375 where the two lines split, although it buys about half the
generations. M is the control and the main line; its progress is the larger part of what the GPU time buys.

### Lines as first registered (superseded)

M as now. H: VN's H, generations 389–417 (29), learning rate 0.00025. L, off: VN's M, generations 400–447 (48), learning rate
0.000125. H's generations followed rounds 2, 4, 5, 7, 9, 10, 12, 14, 15, 17, 19, 20, 22, 24, 25, 27, 29, 30, 32, 34, 35, 37, 39,
40, 42, 44, 45, 47 and 48. With M and H: 77 generation jobs, 70.5 GiB at the claim, 9.6–10.4 GPU hours of generations, a panel of
64 cells and 2.4 hours. With L: 125 jobs, 106.2 GiB, 14.4–15.5 hours, 96–128 cells and 3.6–4.8 hours.

- **M**: unchanged. 3,840 games a generation at 16 / 100 searches, two-generation replay, learning rate 2.5e-4, value-head
  rate ×0.5, playing average 0.996, resign on, the gradient probe of VK.
- **H**: unchanged. M's recipe with 32 / 200 searches and, forced by memory, four collect processes instead of six.
- **The lines fork at different generations**: M (and now F) from VN's M-399, H from VN's H-388, each with its full state (raw net
  and optimizer, averages, replay window, presentation history, opening cursor, dup sketch, openings-seen set) into its
  own private copy under a new directory `VO-<YYYYMMDD>`. Copies are new inodes. Nothing is written in the parent.
- **H has 29 generations** because, with VN's 13, its total elapsed time then ends near M's 72 at VN's paces (385 s a
  generation of M, 654 s of H; after VN's restart 357 and 603).
- **Interleave.** Rounds 1 to 48 run one generation of M each (then L's, when it runs). H's k-th generation follows
  round ⌈48·k / 29⌉. Both lines end with the last round (`vo_checks.schedule`).

The table lives once in the code: `TABLE` in [`scripts/vo_checks.py`](../../scripts/vo_checks.py). A row may change
collect settings (with the recorded fields that show them) and lower the learning rate. Any other train setting is
refused, because it would need code that proves it acted. `ON`, beside it, names the rows that run.

### Openings and seeds across unequal forks

A line must never draw an opening position, or play a seed, that its lineage already used. Both follow the line's own
generation number and its own cursor, never M's:

- **Openings.** Each line continues the opening cursor in its own last VN collect manifest. Each book is walked pass
  after pass in a new order, so an opening comes back in a later pass, as it always has; a place in a pass is drawn once.
- **Seeds** are functions of the generation number (and, for collection, of the process and the process count).
- **At the claim**, before the permit is used, `vo_checks.unused_draws` reads every retained manifest of each line's
  whole lineage and refuses unless the fork is the lineage's last generation, the line starts at the furthest place the
  lineage reached in every book, and none of the seeds of the generations to come was ever recorded in it. On the
  sealed VN run this holds for M, H and L (read-only check, 2026-12-20: 3,591 recorded seeds in M's lineage and 3,466
  in H's; none of the 384 and 174 to come is among them).
- **Across lines** the openings repeat by design: H's generation g draws the openings M drew at g. So H 389–399 plays
  openings that M played in VN, in another line, with other seeds. That is VN's own arrangement.
- **In every generation** the child and the supervisor check that the collect began at its line's previous cursor and used
  that generation's seeds, as in VN.

### Line L (off: declined by the owner on 2026-12-20)

L is M with the learning rate halved to 1.25e-4 at the fork; the value head keeps ×0.5 of it, so 6.25e-5. **It does not run.**
Its row and its checks stay in the code. As first written, had it been approved:

- **Applied once.** The restored optimizer carries M's rate. Generation 400 replaces it, and its record must say exactly
  that (`reapplied`, with the old and the new rate and nothing else differing). Every later generation must carry the
  rate in the optimizer state and re-apply nothing.
- **Proven live.** Every generation's check reads the rate from the optimizer itself: the trunk's parameter groups, the
  schedule's floor, and the value head's effective rate. They are stored in the generation's row (`lever.rates`) for
  every line. A generation at another rate is rejected.
- **Read** against M like H, with the same bound and words. L's first collect must be M's, game for game
  (`first_generation_games`): they start from the same average, cursor and seeds.

### Not built here

The design's third line R (a policy target stored without the min-max rescale) is not in this run. F's fixed scale acts on
the same fault, in the search as well as in the target.

## The parent

The permit has VN's fields; `run` is named `VO-<YYYYMMDD>` and `parent` is
`{"run": "<the sealed VN run>", "end_sha256": "ae8011e8…9031", "decision": {"file": "<VN's decision.json, beside its
cells>", "sha256": "35f7a3fd…4988"}}` with the full digests of VN's
[verdict](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md#verdict-on-2026-12-20).

**Checked at every `run`, `resume` and `verify`, from VN's own files:** the end seal, the start and prepared seals, the
registered table of VN; its decision, recounted by VN's panel code from the sealed cells, which must keep M as the main
line; for each line used, every generation's seal, manifests, producer pin and cursor chain; VN's registered settings,
collect shape, levers absent or live and outputs at the last generation; and a known job time for every generation.

**No longer re-checked, because VK and VM are to be archived.** These rest on what VN's supervisor checked and sealed:

- that VN's copies of generation 375 and earlier equal VK's files. VN's start record names the digests of VK's generation-375
  manifests, and VN's copies are checked against those, not against VK;
- VK's end seal, its decision and its recount. VN's start record names their digests and they are copied into this
  run's start record as `grandparent`; nothing recomputes them;
- that VK's generation 375 carried VK's registered settings with its levers live, and that no VN file was a hard link to one
  of VK's;
- anything of VM or earlier.

**Must stay on disk at their paths, unchanged and with their file times, until this run has ended, been verified and
been read.** Each is read again at every `resume` and `verify`; a missing one blocks both, and at a resume a missing
input of the identity check ends the run for good (`stopped.json`).

| What | Read by |
|---|---|
| The VN run directory, whole (line T's nets too) | parent check, decision recount, recheck of the lineage copies |
| VN's panel directory, whole | decision recount |
| In the scratch bank: the `openings_ladder3` book, `run_anchor`'s Stockfish binary, the stored results in `run_x_V_V` | decision recount, and this run's panel |
| In the scratch bank: **`run_VLRQ` generation 247**, both manifests and `train/model_avg.pt` | identity check |
| `VSC-20261216`: `end.json` and the whole `0_2_T` collect | identity check |
| The RL run 1 pilot's `openings/` directory | `train.jsonl` at every generation check; its summary and manifest at the identity collect |
| The permit and its `.used` marker; the pinned worktree with the native modules of both interpreters; both interpreters; the Syzygy tables | every command and every child |

**VK, VM, VM2's job folder and their panels are not read by VO.** Both statements were observed with an audit hook on file
opens during a parent check, an identity check and the checks of H-388 and M-399 on the sealed VN run (2026-12-20); the
last two rows also rest on the code. Two notes for archiving:

- **Loss bounds are file times.** An archived copy of VN or VO must keep them to the nanosecond, or `verify` rejects it.
- VN's own `verify` still needs VK at its original path, and VK's needs VM.

## Elapsed time

**Counted from generation 375.** Every match uses a line's job time from 376 on: VN's sealed times, copied into this
run's start record at the claim (M 9,237.3 s for 24 generations, H 8,507.7 s for 13), then this run's own.

**Interrupted attempts stay out of the match, as registered in VN**, and the loss is now visible. A job that a host or
supervisor loss ends leaves no record, so VN's counters read 0 for the restart during H's generation 383.
This supervisor reports such jobs (`host_losses` in the end seal and in `verify`, and one line at the resume): the job,
the attempt, and bounds read from the files that are left. The lower bound runs from the open request to the last file
the child wrote; the upper one to the host's next boot, or to the next attempt if the host stayed up. A request that
is missing or damaged leaves the start unknown: the bounds widen back to the last recorded job, and a loss that no file
names counts towards every line's upper bound. Files that cannot be read never stop a run. On the sealed VN run the report
gives **506 to 689 s for H-383**, the figures of VN's verdict, and they are in this run's start record.

Beside every match the panel prints, deciding nothing, which generations the same rule would have named with every lost
attempt charged (`if_losses_charged`, at both bounds). The upper one is null when a loss names no job, because it cannot
be placed. At VN's paces VN's loss moves either side's four by at most two generations.

**What a host crash can leave.** A receipt must not survive a crash without what it vouches for. So these go to the disk
first: the open request before the child starts, the launch log before the job record that holds its digest, **a
generation's nets and averaging state before its `phase.json`**, and the lineage copies before `prepared.json`. Every
supervisor record is synced with its directory. In VN a crash within about 25 seconds of a generation's end could have
kept the receipt and lost the nets, which ends a run. File contents and names are as in VN.

A job that had finished when the host went down is sealed at the resume only on one admitted launch log and, when the
open request parses, only if it is exactly that job's. A missing or damaged request leaves its time unknown, and then the
contrast is unread on time. An error in reading the request ends that resume, not the run.

VN's and VK's sealed runs keep their own counters, and verify at their own pins as before.

## Code and commands

[Supervisor](../../scripts/vo_control.py), [generation child](../../scripts/rl_vo_phase.py),
[table, parent, draws, losses and generation checks](../../scripts/vo_checks.py), [panel](../../scripts/vo_panel.py).
They run VN's walk, recovery, child, audit and panel code. VN's four scripts now take the run's names, table and checks as
parameters, with VN's as defaults, and its supervisor syncs its records and treats a damaged open request as a missing
one; VN's own tests pass unchanged except for one helper's arguments. The operator's two read-only commands are in
[`scripts/vo_operator.py`](../../scripts/vo_operator.py).

ROOT is a clean worktree at the pinned revision, CPU_PY a CPython 3.13 with CPU-only PyTorch.

```sh
"$CPU_PY" -IB "$ROOT/scripts/vo_control.py" run    --permit "$PERMIT" --sha256 "$PERMIT_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vo_control.py" resume --permit "$PERMIT" --sha256 "$PERMIT_SHA" --start-sha256 "$START_SHA"
"$CPU_PY" -IB "$ROOT/scripts/vo_control.py" verify --permit "$PERMIT" --sha256 "$PERMIT_SHA" --end-sha256 "$END_SHA"
```

The identity collect before the first generation, the gate, the stops (exit 13 and 75), the false-resignation rule (M's
is terminal, another line's ends that line only), the 96 h wall budget and the ban on bulk disk work on the run's disk
are VN's. **A rejected generation is terminal for the whole run**, the main line included.

**Disk.** The claim needs the sum of the lineage copies (5.63 GiB for M and as much for F, measured on VN),
1 GiB, 640 MiB for every generation job, 300 MiB and the 10 GiB floor: the figure in the table. The supervisor measures
again and refuses below it.

## The smoke is waived

**No pre-launch smoke was run and none passed.** The coordinator waived it on 2026-12-20, on the advice of the independent
review of #2058. **The waiver was given for M and H, before F existed; the coordinator has confirmed it for F as well**
(2026-12-20, with the review of #2060). Its GPU jobs would have been M-400 and F-400 on the real VN boundaries, and those are this
run's first two generation jobs. A fault they can show costs about 15 minutes of GPU time either way.

**What skipping risks:** a spent permit, about 11 GiB of lineage copies, and a new run name for the next try. It does not
touch VN's results, and no later work is lost.

**Not shown by any test:** a real collect and learn step from VN's boundaries at this revision. The tests use synthetic
parents.

### Before the permit is written

The claim's own CPU checks are run on the sealed VN run from the merged, pinned worktree. `run` makes the same checks
again before it uses the permit; this finds a refusal before a permit exists.

```sh
"$CPU_PY" -IB "$ROOT/scripts/vo_operator.py" before-permit --run "$NEW_RUN" --bank "$BANK" --gpu-python "$PY" --vsc "$VSC" \
  --parent "$VN" --end-sha256 "$VN_END" --decision "$VN_PANEL/decision.json" --decision-sha256 "$VN_DECISION" > "$CHECKED"
```

`CPU_PY` is the supervisor's interpreter, `NEW_RUN` the `VO-<YYYYMMDD>` directory to come, `CHECKED` a new file outside the run
and the bank. It starts no job, makes no directory and takes no permit. It checks, in this order: the identity
check's reference files; the source pin and native modules; VN and its recounted decision; every line's settings through
this revision's classes; the draws; the free disk against the claim's need. Exit 0 means that all passed. With too little
disk it still prints its output, with `passed` false, and exits 1. `permit` in the output is the content of the permit it
checked: the permit is written from that and nothing else.

It takes about a minute: 52 s on 2026-12-20 without the part that needs torch, which comes near the end and only builds
the settings objects. In that run, on the sealed VN run, the reference files, the parent, the draws and the disk figure
passed. Left to this command: the source pin and native modules of the pinned worktree. *Amended:* the settings round trip passed
on its own for M and F on VN's real M-399 manifests (2026-12-20, CPU, with F at 2.0 and 64); this command runs it again.

### First generations, read as the smoke

Read **M-400, F-400, M-401 and F-401** as soon as each is sealed:

```sh
"$CPU_PY" -IB "$ROOT/scripts/vo_operator.py" first --run "$RUN"
```

It reads sealed files only and prints one line for each line's first two generations, with what is
registered beside what the generation recorded. Exit 0 means that at least one is there and all are as registered.

| | M-400 | F-400 | M-401, F-401 |
|---|---|---|---|
| `after`, and `opens_at` equal to that generation's end | VN's M-399 | VN's M-399 | M-400, F-400 |
| `processes` | 6 | 6 | 6 |
| `searches_set`, full / fast | 100 / 16 | 100 / 16 | 100 / 16 |
| `search_set`: `q_spread_floor`, `gumbel_target_batch` | 1e-8, 0 | F's two values | as the line's first |
| `search_shown.scale`: `target_is_this_floors` | at least 0.99 | at least 0.99 | the same |
| `search_shown.scale`: `kept_move_far_behind_by_legacy` | about 0 | about 0.03 at 2.0 | as the line's first |
| `search_shown.batch`: `ratio` | about 1 | near 2.6 at a batch of 64, near 8 at 1, 1.0 to 1.3 at 0 | as the line's first |
| `search_shown.width` (only if F changes `topk`) | `most_visited` 16, `more_than_8_visited_where_9_legal` about 1 | `most_visited` at most F's topk | as the line's first |
| `stored_rows_by_searches` | all at 100 | all at 100 | all at 100 |
| `rates`, trunk / value head | 2.5e-4 / 1.25e-4 | the same | the same |
| `reapplied` | false | false | false |
| `previous_revision` | VN's | VN's | this run's |
| `network_chunks_a_ply` | about 0.078 | not predicted | as the line's first |

The child and the supervisor reject a generation that differs in any of these except the last row, and a rejection ends the
run, so the reading confirms and does not gate. A value in the last row that has moved by more than 5% from the one before
the fork is written down with its cause before the run is read; for F a move is expected, because it searches and evaluates
differently. **Also compare F-400's elapsed time with M-400's** against [the estimate](#what-a-generation-of-f-costs) for F's two
values, and write both down.

## Deciding yardstick

*Amended: the contrast is F − M, there are two panels, and F has an equal-generation reading ([Reading it](#reading-it)). The
time match, the bound, the words, the pilot openings and the command block are in force for both panels.*

After the end seal, VN's Stockfish panel ([`scripts/vo_panel.py`](../../scripts/vo_panel.py)): four consecutive nets of
the arm against four of M, 1,600 opening pairs a side a depth, the same estimator, opponents, chunks 0–15 and bound.

- **Deciding contrast (superseded): H − M at 256 searches.** (And L − M, if L runs.) No other contrast decides.
- **Time match: VN's rule** (`vn_panel.match_time`) on the totals from generation 375. t\* is the smaller total; on each side
  g is the generation whose cumulative time is nearest t\* (a tie goes to the later), and g−3 … g are read. UNREAD when
  the remaining gap exceeds 10% of t\*, when a job's time is unknown, or when the four are not all this run's own nets.
- **Bound** `1.96 · sqrt(SE² + 50)`, about ±21 Elo. Words: **CLEAR GAIN** (point − bound > 0), **HARM** (point + bound <
  0), **NO CLEAR GAIN** otherwise, **UNREAD** as in VN (a missing cell, a validity band, a false-resignation stop, time).
- **Reported, deciding nothing:** 100 searches and the plain ±1.96·SE intervals. There is **no equal-generation reading** of H: M's
  nets at H's generation numbers are VN's. M's pace against VN's M-396–399 can be taken from the two sealed panels when
  the rungs agree.
- **Read `times` before the pilot.** It needs the end seal only. An amendment for a contrast unread on time is registered
  before any game is played, or the contrast stays UNREAD.

**Pilot: chunks 18 and 19, a stated reuse.** The opponent level per depth is chosen by VK's rule from each line's last
generation on openings 1800–1999. VN said the next registration must name its source. **No chunk of the 2,400-opening
book is strictly unused.** 18–19 were pilot chunks of VL2, VFE2, VGR, VLR and VHD, and arm VG's panel of 2026-12-11
played all 24 chunks with far older nets. They were played by no line of VM, VK or VN, whose pilots took 16–17, 20–21
and 22–23, and they are not in this panel. VM2, which had registered them, was never launched and is now
[withdrawn](2026-12-18-rl-scratch-vm2-main-line-continuation.md). A pilot only picks the opponent's level, so the reuse
cannot move the verdict beyond that choice.

`W` is a clean worktree at the run's revision, `PY` the producer interpreter, `RUN` the sealed run, `END` its end seal,
`BANK` the scratch bank, `O` a directory outside both. **`O` names the panel:** the block is run once with `O` ending in
`/fixed`, which decides, and later once with `O` ending in `/stock`, which is reported. Any other name is refused.

```bash
set -euo pipefail
: "${W:?}" "${PY:?}" "${RUN:?}" "${END:?}" "${BANK:?}" "${O:?}"
cd "$W"; [[ -z "$(git status --porcelain)" ]]; mkdir -p "$O"
P() { PYTHONPATH="$W" "$PY" scripts/vo_panel.py "$@" --run "$RUN" --bank "$BANK" --out "$O" --end-sha256 "$END"; }
cell() {  # cell <label> [rungs-json]: skip if sealed; retry a clean gate refusal; stop on any other failure
  local label=$1 rungs=${2:-} d args n k log rc
  if [[ $label == pilot_* ]]; then d="$O/pilot/$label"; else d="$O/cells/$label"; fi
  [[ -e "$d/DONE" ]] && return 0
  args=$(P argv --label "$label" ${rungs:+--rungs "$rungs"})  # a plain assignment: set -e stops on failure
  mapfile -t A <<< "$args"
  for n in $(seq 1 30); do
    k=0; while [[ -e "$O/$label.$k.log" ]]; do k=$((k + 1)); done  # never overwrite an earlier run's log
    log="$O/$label.$k.log"; rc=0
    PYTHONPATH="$W" "$PY" -Bsu scripts/bt4_node_odds_match.py "${A[@]}" > "$log" 2>&1 || rc=$?
    if (( rc == 0 )); then P seal --label "$label" ${rungs:+--rungs "$rungs"}; return 0; fi
    if (( rc == 8 )) && ! compgen -G "$d/games_*" > /dev/null && ! compgen -G "$d/settings_*" > /dev/null; then
      sleep 20; continue  # refused at the gate before any work: not an attempt
    fi
    echo "cell $label: exit $rc (log $log); left unsealed, stopping" >&2; exit 1
  done
  echo "cell $label: GPU gate refused 30 times; rerun the block later" >&2; exit 1
}
next() { P pilot | "$PY" -c "import json,sys;print(json.load(sys.stdin)['$1'].get('next',''))"; }
plan() {  # plan pilot <depth> <rung> | plan panel <rungs-json>: the registered labels, in order
  PYTHONPATH="$W" "$PY" -c "import json,sys;from pathlib import Path;from scripts import vo_panel as v
s=v._start(Path(sys.argv[1]), dict(v.START_RUNG), sys.argv[2])
rows=v.pilot_rows(s, sys.argv[4], sys.argv[5]) if sys.argv[3]=='pilot' else v.plan(s, json.loads(sys.argv[4]), v.search_of(Path(sys.argv[5])))
print(' '.join(r['label'] for r in rows))" "$RUN" "$END" "$@" "$O"
}
# Before any game: the time match from the end seal. A contrast unread on time stops the block here (exit 1); rerun
# with TIMES_READ=1 once its amendment, or the decision to leave it unread, is registered.
[[ -n "${TIMES_READ:-}" ]] || P times
# Pilot: play the cells of each rung `P pilot` names as "next", until both depths say "chosen".
for s in 100 256; do
  rung=$(next "$s")
  while [[ -n "$rung" ]]; do
    labels=$(plan pilot "$s" "$rung")
    for label in $labels; do cell "$label"; done
    rung=$(next "$s")
  done
done
RUNGS=$(P pilot | "$PY" -c "import json,sys;d=json.load(sys.stdin);print(json.dumps({s:d[s]['chosen'] for s in d}))")
# Panel: every registered cell, then the decision.
labels=$(plan panel "$RUNGS")
for label in $labels; do cell "$label" "$RUNGS"; done
P decide --rungs "$RUNGS" --decision-out "$O/decision.json"  # exit 1 = an arm is UNREAD, still written
```

`P check --rungs "$RUNGS" --decision-out "$O/decision.json"` recounts the decision.

## Power, honestly

*Amended: written for H. The table is the bound's and holds for F; F's own odds are [above](#what-each-outcome-leads-to).*

The chance that the deciding reading says CLEAR GAIN, with VN's standard error of 8 Elo (bound ±20.9):

| True lead of H over M at the end | Chance of CLEAR GAIN |
|---|---:|
| 0 | 2.5% |
| +10 | 15% |
| +15 | 29% |
| +20 | 47% |
| +30 | 80% |

- **If H is ahead by a fixed step of about +15, this run will most likely miss it** (29%). More generations do not help a
  fixed step, and 80% power needs a true lead of about +30.
- **The run is worth doing only for the case that H improves faster**, so that the lead has grown over three times the time.
  If VN's point were exact and the lead were a rate, it would end at about +39 (gains falling with the logarithm of the
  generation count) to +49 (linear), read as CLEAR GAIN in at least 95% of cases. That assumes the point of a look chosen for
  being positive. A straight line through M's panel readings puts H about +10 ahead in VN instead (exploratory, from the
  design note); then the end is about +25 to +31 and the chance 65 to 83%.
- **So NO CLEAR GAIN is likely even if H is somewhat better.** It closes the question by rule, not by evidence of no effect.

## Consequences

*Superseded for this run by [What each outcome leads to](#what-each-outcome-leads-to), except the kill rule at the end.*

Fixed now, from the 256-search word of H − M:

- **CLEAR GAIN**: H becomes the next main line (`next_main_line`), continued from its own last generation. A 64 / 400 step
  against 32 / 200 may then be registered, and the PUCT collector (step 3b of the
  [plan](2026-12-18-rl-scratch-katago-arms-then-depth-plan.md)) is put to the owner. The word at 100 is printed beside it:
  a gain at 256 alone is a reason to change how games are collected and not a claim of strength at every depth.
- **NO CLEAR GAIN or HARM**: doubled collection search is closed at this strength, with no third look. M is the main line, and
  step 3b stays closed under the plan.
- **UNREAD**: no reading was taken. M stays the main line and anything further needs its own registration.
- If L ran: CLEAR GAIN makes 1.25e-4 the main line's rate. If both arms gain, the one with the larger point at 256 is the
  next main line, and the two together are a later registration (`combine`).

**Kill rule while it runs:** VN's stops only. No strength match is played during the run. After rounds 2, 12, 24 and 36 the
operator writes down each line's elapsed time from the `health` lines; no drift calls for a change.

## Recovery

A paused or interrupted run continues with `resume`, at the first unsealed job, whichever line it belongs to. A terminal
stop leaves VN's boundaries untouched, and a corrected run forks them again into a new `VO-<date>` directory under a
new permit. `verify` prints a `continue_from` boundary for every line. No existing supervisor accepts a VO run as parent.

## Confounds and limits

*Written for H. The points on the panel openings, this machine's time, the revision and the single seed hold for F; F's own
are [above](#confounds).*

- **The panel openings are VN's** (chunks 0–15). New nets and new games, but whatever these openings favour in H against M
  is partly the same in both looks, so this is not a fully independent repeat. M and H are also the same two lineages.
- **H differs from M in process count as well as in searches** (four against six). No line isolates it.
- **Equal time holds at the last of the four nets.** H's nets are further apart in time than M's, so averaged over the four
  H has had about one generation of M's less of it: under 1 Elo at the main line's rate, as in VN.
- **Elapsed time is this machine's**, and VN's part of it spans a restart after which every line ran 11 to 14% faster.
  Interleaving spreads such changes over both lines.
- **The revision changes at the fork.** Since VN's pin nothing changed in the collect or the learn step
  (`chess_anti_engine/simple_rl/`); the PUCT search, its UCI options and the C extension that the collect also uses did
  (#2054). *Amended: the collect has gained the setting `gumbel_target_batch`, which at 0, M's value, hands the search the
  same configuration as before.* The identity collect covers the default collect path. Nothing compares H's four-process path with VN's beyond
  the per-generation checks.
- **The 32 searches on fast moves are set, not observed.** The audit computes its simulation total from the settings. Only
  the 200 is observed, from the stored rows' budget. The nearest observation is the number of network chunks evaluated
  a ply: 0.169 to 0.171 in VN's 13 generations of H against 0.077 to 0.078 in its 24 of M. By the configured totals a
  fall to 16 would take about 16% off H's.
- One run, one seed, one fork a line; Stockfish at two settings is the only opponent; the snapshot term in the bound is an
  earlier run's estimate.

## Departures from the design note

The design (an operator's note of 2026-12-20, not in the repository) was checked against the sealed files. Where this
registration differs:

- **Its pilot source is not unused.** "Never a deciding cell" does not hold for 18–19 (VG's panel), and no chunk is
  strictly unused. They are registered as a stated reuse.
- **Claim disk** is 70.5 and 106.2 GiB, measured, against its 75 and 110.
- **Its direct-match screen of H (drop H below +10) is not registered.** It would read VN's nets, and so be a further look
  at the data that motivated this one. A coordinator who wants it registers it before playing it.
- **R and its audit are not built**; L is in the table and off.
- *Amended:* a later note of the same day (also not in the repository) proposed line F with the fixed scale alone. F may also have a
  smaller batch, because the offline gain in target quality was resolved only with both.
- **A matched four that reaches into VN's nets is UNREAD**; the design does not say.
