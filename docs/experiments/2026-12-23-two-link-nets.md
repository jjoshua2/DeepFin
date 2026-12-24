# 2026-12-23 · LK · Two small nets with attention links: without weighting by the piece, and with BT6's own weighting

**Withdrawn on 2026-12-24, before any net trained: [no net of this run trains](#withdrawn-on-2026-12-24-no-net-of-this-run-trains).** The long line now plays with a forward that refuses both nets, and no small net at our cost promises the 10 Elo that would matter.

The registration follows as it was written, with its amendments.

**Registration, before any training. Not launched, and not before run WF has ended.** The options of `bt6w` came with #2162. The tool and its tests are below. **The cost of the nets on the card was read on 2026-12-24: [`free` with 8 blocks and `bt6w` with 6 train](#the-reading-2026-12-24-free8-and-bt6w6-train).**
It trains new nets on rows that are already banked. It changes no run and plays no training games.

## Why

- The owner wants a small net of our own on the pattern of lc0's BT6. [Run BTS](2026-12-23-small-bt6.md) tried one, `b6`. It has lost by a limit on its attention scores, not by a loss.
- **`b6` was our own variant.** In BT6 the query and key of a piece weight only the 34 attack channels. In `b6` they weighted 16 mixed channels too, and those became most of the links' size. Its heads looked at 3 to 6 squares, those of our other nets at 17 to 34.
- **What sharpens the attention is the size of the weighted links.** At equal size BT6's weighting sharpened it as much, in a net that was trained the other way. So BT6's form is no shown cure.
- **The weighting is also the dear part:** 7 blocks take 0.92 of our time for a search without it and 1.23 with it ([the shapes](2026-12-23-cost-of-net-shapes.md)).

## The nets

Both are 256 wide with 8 heads, keep our input and our heads, and have links instead of smolgen, a gate on the attention output, a sigmoid-gated feed-forward and a norm before each part. New in both: one norm between the input stage and the first block, as in BT6.

| Net | Links | Blocks | Cost `c`, by a count | Learned numbers |
|---|---|---:|---:|---:|
| **`free`** | all 50 channels by one number a head and channel, no query and key | 8 (or 9) | 0.97 (1.07) | 6.97M (7.50M) |
| **`bt6w`** | the 34 attack channels weighted by query and key, the 16 mixed ones by one number; a learned factor per head on the whole score | 6 (or 7) | 1.00 (1.12 to 1.13) | 6.02M (6.56M) |

`ours` has 8 blocks and 16.00M numbers. The options for `bt6w` and the norm are in #2162.

**Hypothesis, for each net by itself.** Trained from new weights on the same 5.2M rows, each seen once, it has a held-out policy loss lower than ours by at least 0.010 nats, and then plays at least 30 Elo stronger at equal searches.

**What speaks against `free`**

- **Its links cannot react to the piece.** The 34 channels say that a piece attacks a square, and for which side, but not whether it is a queen or a pawn. Only query and key could add that.
- In small test nets of CeresTrain every replacement of smolgen lost much policy, while value held (commit `90baae096`: 1149 puzzle points; fixed tables 827 to 887, tables mixed by the position 922 to 1005).
- BT6 itself uses the weighting strongly. Estimated from its trained weights alone, a channel moves a score by 0.3 to 0.7 through the query (median of a block, eight blocks read). Through the constant it is under 0.5 in most blocks even for the strongest channel, and at most 1.0.

**What speaks against `bt6w`**

- It has two blocks fewer than `ours`.
- Its links may grow as large as those of `b6`.
- **It is BT6's weighting, not BT6's whole attention.** In the trained BT6 the pair memory and the gate after the softmax weigh more than the mixed channels that we keep. They do not fit into our time: `e6`, with one simple memory update, cost 1.39.

## What still differs from BT6

Compared term by term with BT6's public code (lepned/CeresTrain, `bt6_net.py`) by the author, and checked by a second reader. `b6`'s record had left this list out.

| Part | BT6 | `bt6w` | Verdict |
|---|---|---|---|
| pair memory, five updates with a triplet part | yes | no | wanted, only for its price |
| factor on the score from the memory ("door") | yes | no | wanted, only for its price: one more product a block |
| gate after the softmax from the memory | yes | no | wanted, only for its price: not possible in the fused attention |
| a missing previous position | every attack counts as new | none does | wanted |
| input stage; policy, value and error heads | BT6's | ours | wanted: only the trunk differs from the control |
| policy link | divided by the square root of the width | not divided | wanted, without effect: at most 0.04 of a score in `b6` |
| epsilon of the norms | 0.001 | 0.00001 | wanted, without effect at our activations |
| the feed-forward's gate has a bias | no | yes | wanted: both halves come from one product |
| precision of the softmax and of the mix | float32 | bf16 sums, PyTorch's fused attention | wanted, for speed |
| start values | normal; the input layer larger | uniform with the same variance; the input layer 2.4 times smaller in variance | wanted, evened out by the new norm |
| size | 24 blocks, 1024 wide, 32 heads | 6 blocks, 256 wide, 8 heads | wanted |
| optimizer | not published. CeresTrain's nets with BT6's parts: no decay on link tables, a head is scaled back above a score of 60 | ours, no decay on link tables, nothing scales a head back | wanted: the readings below watch it instead |

`free` differs in one more point: no query and key in the links, and no factor per head.

## Before the training: cost on the card

One cell with the tool of the [cost of net shapes](2026-12-23-cost-of-net-shapes.md), about two minutes: `ours`, `k`, `b7`, and `free` and `bt6w` with both numbers of blocks. The costs above are counts, and such counts were up to 6% off for a generation before, and up to 9% for a search. `c = 0.82 × search + 0.18 × update`, as in BTS.

- **Each net gets the larger number of blocks if its `c` is at most 1.05, else the smaller one.** A net whose smaller form is above 1.05 does not train, and the other goes on alone. There is no second reading because the first came out just above.
- **The reading counts only if** `k` and `b7` come out within 3% of BTS's 0.914 and 1.226 for a search, the rounds of each net agree within 3%, its two training passes within 6%, and the captured graphs of the nets with links give the plain outputs. If it does not count, the cause is looked for and the cell runs once more. If that fails too, the run is INVALID and nothing trains.

### The reading, 2026-12-24: `free8` and `bt6w6` train

**Both forms train, each with its smaller number of blocks.** The reading counts, and the choice is the registered rule's.

| Against `ours` | GPU time of a search | time of an update | **`c`** | by a count before | 1.05 or less? |
|---|---:|---:|---:|---:|---|
| **`free8`** | 1.013 | 0.79 | **0.972** | 0.97 | **yes, it trains** |
| `free9` | 1.098 | 0.84 | 1.051 | 1.07 | no |
| **`bt6w6`** | 1.111 | 0.77 | **1.049** | 1.00 | **yes, it trains** |
| `bt6w7` | 1.243 | 0.83 | 1.169 | 1.12 to 1.13 | no |
| `k` (BTS: 0.914 for a search) | 0.917 | 1 | 0.932 | | |
| `b7` (BTS: 1.226 for a search) | 1.229 | 0.78 | 1.148 | | |

- **Why it counts:** `k` and `b7` came out within 0.4% of BTS. The rounds of each net agree within 0.4%, its two training passes within 1.2%. No reading had launch gaps. The captured graphs of all five nets with links give exactly the plain outputs.
- **Two nets lie close to the limit.** `bt6w6` is 0.0005 under it and `free9` 0.0011 above. Single rounds fall on both sides: three of six put `bt6w6` above 1.05, and one of six puts `free9` below. The median of the rounds decides, and there is no second reading.
- **The count beforehand** was within 2% for `free` and 4 to 5% too low for `bt6w`.
- **The match,** if it comes to one, goes on from +30 Elo for `free8` and from +37.7 for `bt6w6`.
- **Memory:** a plain training pass takes at most 4,510 MiB for `free8` and 3,984 for `bt6w6` (`ours`: 4,540).

**Evidence:** [`cost.json`](source/2026-12-23-two-link-nets/cost.json), as the cell wrote it, with every single time. The run starts only if this file equals the one in its bank.

## Design

Rows, order, rates, flags, scorer, checks and deciding games are those of BTS.

- **The controls are BTS's nets, not trained again:** `ours_1`, `ours_2` and `ours_3`. BTS has trained all three. The seeds are the same (2026122301, 2026122311, 2026122312), so nets of one seed see the same rows in the same order.
- **The code is younger than BTS's, so the controls are checked before anything trains.** #2162 shows that a net of our kind computes the same, not that it trains the same; files of the training have changed since. Two checks, a few minutes on the card: the first generation of each control, trained again on this run's
  code, must end on the hash that their own run sealed (BN's for `ours_1`, BTS's for the other two; BN and BTS ran on different commits), and `ours_1` scored again must give BTS's scores, all to the last bit. If one fails, the controls are trained again on this run's code, seed by seed.
  The hash is that of the averaged net after the first generation: `a2885a69f7b965a5…` for `ours_1`, `8c88786eb0d3a814…` for `ours_2`, `03ada2080dc7ef17…` for `ours_3`. The file of the raw weights holds the number of the process that wrote it, so its hash never repeats.
- **`free` and `bt6w` of one seed train beside each other,** by the rules of [`side_by_side.py`](2026-12-23-nets-side-by-side.md).

**Points 2 and 3 of the rule below were changed on 2026-12-23, before any net trained: [nobody wins before the third seed](#amendment-of-2026-12-23-wins-needs-three-seeds).** The text here is the first one.

**The rule in loss** is BTS's, except that each net goes by itself. D = the net's held-out policy loss minus ours, on the held-out rows of generations 488 to 495, averaged over the seeds.

1. One seed each. A net with D of +0.010 or more **LOSES**.
2. A second seed of what is left. **WINS:** D at most −0.010, its interval below zero, and the value loss not worse by more than 0.003. **LOSES:** the interval above zero.
3. A net in between gets a third seed, also when the other has won. Then WINS or LOSES by the same rule, or **NOT SHOWN**.
4. When both words stand: if a net has won, the one with the lowest D plays the match.

**The match decides,** with BTS's settings: 256 searches each, 400 opening pairs with both colours, both nets from the first seed, a seed of its own (2026122341).

| Outcome | When | What follows |
|---|---|---|
| **GO ON** | at least +30 Elo, and more for a net that costs more than ours: 30 + 160 ln `c` | a take-out run (which parts matter), and a record for catching up with the main line |
| **STOP** | below that | the lead in loss is not shown in play. It does not show that the net is no better: see the limits |
| **NO WINNER** | no net has won in loss | by the words of the two nets, see below |
| **INVALID** | a check fails, the cost could not be read twice, or two matches ended without a result | no reading; find the cause first |
| **TOO DEAR** | both nets are above 1.05 with the smaller number of blocks | nothing trains, and nothing is said about either form |

**What NO WINNER means for the links**

- **Both nets trained, and both LOSE without a warning** (below): links are dropped at our size and time. The next try would need BT6's memory and a faster kernel for it.
- **Only one net LOSES without a warning,** and the other stays open or was too dear: that one form is dropped at our size and time, the other is not.
- **A net LOSES with a warning, or its training broke:** this form, with links as large as they grew here, is no better. The form stays open. A way to keep the links small needs a record of its own.
- **NOT SHOWN:** open. The interval is quoted, and there are no more seeds in this run.
- **`bt6w` was too dear to train:** nothing is said about BT6's weighting.

**Chance of a false win** by the first rule (the amendment has the numbers of the new one). For two nets that are truly as good as ours, some net wins in loss in 0.0, 0.1, 1.2 and 4.2% of cases, for a scatter between seeds of 0.002, 0.003, 0.005 and 0.008 (6,000 made-up runs each). The match is new evidence.

**The deciding command** is `python -IBu lk_tool.py read --run <bank>/run --inputs <bank>/inputs --out <bank>/run/decision.json`. [The tool](source/2026-12-23-two-link-nets/lk_tool.py.txt) loads BTS's and adds these two nets, the controls by hash and the readings below;
its tests are in `tests/test_two_link_nets_record.py`.

**The run ends by itself.** BTS could not have ended while the rule still asked for a net that nobody would train. Here one function says where the run stands: the one step that is owed, or the outcome. The driver does that step and asks again; the deciding command prints what the same function says.
A failed step is owed again. When a step is owed a third time without any progress, the driver ends, and the reading says NOT FINISHED and which step it was.

**Reported, no verdict:** `bt6w` minus `free`, seed by seed. It says what the weighting is worth at equal time. The gap between new and trained rows, as in BTS.

## Health of the attention: a warning, and a stop only for a burst

After every generation, for each block, on the same 256 held-out rows:

- **squares** = e to the mean entropy of the attention weights,
- **saturated** = the share of views (one head on one square of one position) with more than 0.99 on one square,
- the largest absolute score.

| Weight averages, over all blocks | squares, lowest block | saturated, highest block |
|---|---:|---:|
| `ours`, windows 18, 53 and 71 | 17.6 to 19.7 | 0.3 to 0.8% |
| `k`, windows 18, 53 and 71 | 17.3 to 18 | 0.3 to 1.1% |
| `b6`, windows 18 and 29 | 3.4 to 3.9 | 25 to 26% |

- **Warning:** a block under 10 squares or above 3% saturated, in the weight averages. All readings are written down. **Only the one after a net's last generation counts for its word,** in any of its seeds, because no healthy net was read before window 18.
  A warning stops nothing, because nobody knows whether sharp attention costs strength.
- **Stop, only for a burst.** For each block, the largest absolute score of the live weights on 512 held-out rows, as in BTS. A net stops when a block is above 100 and also above three times its value in any of the three generations before, from the sixth
  generation on; or, in any generation, when a score is not a number. The trainer itself fails on a gradient that is not a number. The generation is then trained once more, and a second time in the same place stops the net too.
  It has then lost, and the record says "broke". The largest rise over three generations was under 2 times in `b6` and in `k`. The net that broke in CeresTrain went from 26 to 12,277.
- **BTS's limit of 60 no longer holds.** The tool gets a test that a net with a score of 80 trains on.

## Price

| Card hours | expected |
|---|---:|
| cost cell | 0.05 |
| one seed of both nets, beside each other | 1.2 to 1.6 |
| a second seed, and a third | 1.2 to 1.9 each (more with a control that BTS has not trained) |
| check of the controls, losses | 0.2 |
| match | 0.35 to 0.5 |
| **both nets lose with the first seed** | **1.5 to 2** |
| a net wins with two seeds and plays the match (by the first rule only) | 3 to 4 |
| **a net wins with three seeds and plays the match** | **4.5 to 6** |

(`b6_1` and `k_1` took 94 minutes together on a machine that was full with other work; `b6_1` ended after 29 of 71 generations.)

**Recovery.** The run writes only into its own bank. After a stop the same command goes on at the first unfinished generation.

## Limits

- **What was known when this was written:** `k_1` minus `ours_1` is +0.0092 in policy loss. The author had not opened any loss of `b6`. The nets were chosen for their form and their time, and because of what BTS showed about attention scores.
- **One match cannot show a small gain.** If a training's luck is 10 Elo a net, as run WF assumes, the match has a standard error of about 18 Elo. A net that is truly 20 Elo better then reaches +30 in about 3 of 10 cases.
- **`ours_1` is the control in BN, BTS and here,** also in the match. Its luck is in all of them.
- **The rates are tuned for our net,** which has its norms after each part.
- **The nets differ in two things at once,** blocks and weighting, because the comparison is at equal time.
- **If WF changes our net first,** these controls are no longer the net to beat. The rule in loss stays; the opponent of the match would need an amendment before anything trains. The same holds if BTS ends with GO ON for `k`.
- The nets are far weaker than the main line. A GO ON is no claim about it.

## Amendment of 2026-12-23: WINS needs three seeds

**The rule was changed after BTS's scatter was read, and before any net of this run was trained.** Its cost cell had not run either. The first rule stays in the text above.

**Why.** [BTS](2026-12-23-small-bt6.md#verdict-2026-12-23-no-winner) ended with NO WINNER. The losses of one kind of net differed there by 0.0043 from seed to seed, more than expected. At that scatter the first rule's interval is about ±0.019 wide with two seeds and ±0.013 with three.
But the two nets of one seed see the same rows in the same order, and there they went up and down together: the difference between them varied by only 0.0024 from seed to seed. The first rule does not use that.

**The rule now:**

1. **One seed each.** A net with D of +0.010 or more **LOSES**. As before.
2. **A second seed** of what is left. **LOSES:** the interval of the first rule above zero. As before. No net wins here.
3. **A third seed** of what is left. The interval is now taken over the three differences, seed by seed. **WINS:** D at most −0.010, this interval below zero, and the value loss not worse by more than 0.003. **LOSES:** this interval above zero. Everything else is **NOT SHOWN**.
4. If a net has won, the one with the lowest D plays the match. As before.

**The interval over three differences** is 4.303 times their standard deviation divided by √3, and 1.96 standard errors over whole games, added in squares. 4.303 is Student's t for three values at 95%. It holds whether or not the nets of a seed go together; only its width depends on that.
The interval of the first rule is written down beside it.

**An early end cannot make a false win.** It only takes nets out, and a win is always read from all three seeds.

**What the new rule can see,** worked out for differences that scatter normally, with BTS's error of the games (0.00125), and for a net whose value loss is not worse:

| Spread of the difference from seed to seed | true lead that wins in 80% of cases | a true lead of 0.010 wins in | of 0.015 | some net wins although both are only as good as ours |
|---|---:|---:|---:|---:|
| **0.0024, as in BTS (three pairs only)** | **0.012** | 48% | 99% | under 0.01% |
| **0.0047, twice as large** | **0.016** | 33% | 75% | 0.05% |
| 0.008 | 0.026 | 19% | 40% | 1.0% |

- **The spread is the weak point.** It comes from three pairs of BTS, and nets with links may scatter differently.
- **What the change buys** (20,000 made-up runs each, scatter 0.0043 as in BTS): with a spread of 0.0024 a true lead of 0.012 wins in 84% of cases instead of 59%, and one of 0.015 in 99% instead of 80%. With a spread of 0.0047 it buys nothing: 52% and 75% by both rules.
- **A true lead of just 0.010 wins in less than half of the cases** by either rule, because the measured lead must be 0.010 too.
- **A net that is only as good as ours LOSES** in about 2% of cases (4% at the larger spread).

**What it costs:** a net that would have won with two seeds needs a third one, 1.2 to 1.9 card hours. A hopeless net costs what it did.

**`k` of BTS** would read LOSES by this interval. Its word stays NOT SHOWN, because BTS is judged by its own rule.

BTS had no winner, so `ours` stays the net to beat here, unless WF changes that.

### Looked at again on 2026-12-24, before any net trained: the rule stays

[Run WF](2026-12-23-wide-flat-net.md) ended with NO WINNER, so `ours` stays the net to beat. Its differences varied by 0.0062 from seed to seed, those of BTS by 0.0024; both runs together give 0.0047. So this rule was worked out again for a spread of 0.004 and 0.006,
beside one with an extension: a net that leads by at least 0.010 after three seeds but is NOT SHOWN gets two more, and so does ours. To hold the false wins at today's level, Student's t for three seeds would then be 5.5 and for five seeds 3.5.

| True lead | worth in Elo, by BN / by VL2 | wins now, spread 0.004 / 0.006 | wins with the extension | `free8`: GO ON now / with the extension, spread 0.006, by BN |
|---:|---:|---:|---:|---:|
| 0.005 | 5 / 10 | 2% / 4% | 2% / 4% | 0% / 0% |
| 0.010 | 10 / 21 | 37% / 25% | 45% / 38% | 3% / 5% |
| 0.015 | 16 / 31 | 85% / 58% | 97% / 86% | 12% / 18% |
| 0.020 | 21 / 41 | 97% / 80% | 100% / 99% | 24% / 30% |
| 0.030 | 31 / 62 | 100% / 97% | 100% / 100% | 51% / 53% |

(100,000 made-up runs a cell, the condition on the value loss taken as met. BN: 0.0365 nats went with +38 Elo. VL2: 0.033 nats with 68. GO ON: the match's line of +30 Elo, with the standard error of 18 from the limits above. For `bt6w6` the line is +37.7 and the chances are lower.)

**The rule stays, because the extension does not pay.** The coordinator plans with 20 Elo as the smallest gain worth paying for. (That is a planning choice. The owner has said only that about 8 Elo does not matter.) By BN's ratio, which comes from the same rows, one pass and nets from new weights, the present rule finds a lead of 20 Elo in 78 to 96% of cases. **At the upper end of BN's own interval (+59 Elo) it is only 41 to 65%:** there 20 Elo is a lead of 0.012, and the extension would find it in 63 to 79%.
But after that the line of the match decides, and more seeds do not move it: a net that is truly 20 Elo better passes it in about 3 of 10 cases.
The extension would cost about 1.7 to 3.8 card hours each time it is used. **If VL2's ratio is the right one, this is the wrong choice:** a lead of 0.015 would then be worth 31 Elo, and the extension would raise its chance of GO ON from 30 to 45%. So NOT SHOWN is no proof against a net.

## Withdrawn on 2026-12-24: no net of this run trains

**Run LK does not start, and no other small net trains in its place.** Only its cost cell has run. Numbers are marked **[M]** measured, **[C]** calculated, **[G]** guessed. All calculations are in [`compiled_price.py`](source/2026-12-23-two-link-nets/compiled_price.py.txt).

- **The price is out of date.** At generation 616 the long line went over to the [compiled forward](2026-12-24-rl-long-line-compiled-forward.md), and that refuses both nets [M]. `free8` would cost 1.29 of our generation and `bt6w6` 1.37 [C], not 0.97 and 1.05.
- **The bar is far above what such nets show.** A gain under 10 Elo hardly matters. At our cost, 10 Elo against Stockfish take a lead of 0.019 nats in policy [C]. No net at our cost promises more than about 0.010. 384 × 6 promises 0.012 to 0.016, but costs more.
- **New: the net with links of run BTS was ahead when it was stopped,** by 0.006 nats, though with a worse value loss [M]. Nobody had read that. So links are no dead end, but they do not reach the bar.
- **384 × 5 with today's smolgen is the best net that can play compiled today.** It is worth about +2 to +11 Elo [C]. That is too little for a run of its own.

### What the nets cost now

A generation against ours, both compiled [C]. The ranges cover a card that is in use for 59 to 71% of play; run FK measured 66 to 71%.

| Net | Taken by the compiled forward? [M] | If it gains from compiling as ours does | By its arithmetic, an upper bound |
|---|---|---:|---:|
| **384 × 5, today's smolgen** | **yes** | 0.97 | 1.00 to 1.01 |
| 384 × 6, today's smolgen | yes | 1.01 to 1.02 | 1.05 to 1.08 |
| 384 × 8, today's smolgen (run CU's net) | yes | 1.11 to 1.15 | 1.17 to 1.24 |
| `free`, 8 / 10 / 11 blocks | no | 0.97 to 0.99 / 1.02 to 1.04 / 1.05 to 1.06 | not known |
| `bt6w`, 6 / 7 / 8 blocks | no | 1.00 / 1.03 to 1.05 / 1.06 to 1.09 | not known |
| a fixed table a head for smolgen, 256 × 8 | no | 0.89 to 0.93 | 0.92 to 0.94 |
| the same, 384 × 8 | no | 0.96 to 1.01 | 1.07 to 1.11 |

- **With a fast form of their own,** `free` could have 10 blocks and `bt6w` 7 within the limit of 1.05, if links gain from compiling as much as our net. Nobody has timed that. Such a form would have to be written first.
- **With today's forward,** which is all that nets with links have, the model puts even our own net at 1.3. The clock said 1.26. So 1.29 and 1.37 are a little too high.
- **384 × 5 was never timed.** Its time is that of 384 × 8, times what fewer blocks saved with the small smolgen. That the forward takes it was tried on the CPU: the outputs lie within 0.000001 of the plain net's [M].
- **The nets with tables are a count,** not a reading. The training code has no such table either, only a coarse fixed bias.

### What `b6` had learned, read for the first time

BTS stopped `b6_1` after 29 of its 71 windows, at the limit on attention scores. Its losses up to there lay unread in its bank. The reason to keep them closed ended with BTS's verdict. The author of this section read them before writing the decision. `b6_1` saw the same rows in the same order as `ours_1`.

| Loss on new rows minus ours, mean over windows [M] | Policy, 10 to 18 | **20 to 29** | 63 to 71 | Value, 20 to 29 | 63 to 71 |
|---|---:|---:|---:|---:|---:|
| **`b6_1`** | +0.0101 | **−0.0061** | stopped | **+0.0055** | stopped |
| `k`, three seeds | +0.0283 | +0.0143 | +0.0111 | −0.0008 | +0.0030 |
| 384 × 6 with the small smolgen, three seeds | +0.0144 | +0.0014 | −0.0005 | 0.0000 | +0.0018 |
| 384 × 12 (run BN) | −0.0310 | −0.0364 | −0.0362 | −0.0052 | −0.0013 |

- **The middle foretells the end.** In the seven nets that ended, the policy difference over the last windows lay 0.0021 below that over windows 20 to 29, give or take 0.0026. So `b6_1` was heading for about −0.008 in policy and +0.008 in value [C].
- **By this run's rule it would not have won.** The lead is under 0.010, and the value loss is worse by more than 0.003.
- **It had 6 blocks and 6.1M learned numbers against 16.0M,** and its attention was very sharp. Its policy was not worse all the same.
- **How weak this is:** one seed, and seeds differ by about 0.006. The windows were chosen because `b6_1` ended there; windows 10 to 18 foretell the end badly. A net with links may go on differently from the others. The losses are the training loop's own, not those of the deciding rows; in the six nets that have both, the two differ by at most 0.0012.

### Why no net trains

| Net | Expected lead in policy, nats | Worth in the long run, its cost taken off, by BN's ratio | by VL2's |
|---|---:|---:|---:|
| **384 × 5** | 0.008 to 0.010 | **+2 to +11** | +6 to +16 |
| 384 × 6 | 0.012 to 0.016 | −5 to +6 | +1 to +14 |
| links as good as `b6_1`, at a cost of 0.98 to 1.05 [G] | 0.008 | −4 to +8, less for the value loss | +1 to +12, the same |
| tables, 256 × 8 | −0.033 to −0.016 | −8 to +10 | −24 to +1 |
| tables, 384 × 8 | −0.014 to +0.008 | −25 to +11 | −32 to +15 |

(Elo against Stockfish [C]. A lead goes with the logarithm of the numbers in the blocks, by run BN, or by the width alone in run WF. BN: 0.0365 nats went with 38 Elo in a direct match. VL2: 0.033 with 68. Half of a direct lead is left against Stockfish. The cost is taken off by the growth law, 160 Elo for each e-fold. What tables lose against smolgen, 0.016 to 0.033, is the step from a fixed relative bias to one that depends on the position in tables 5 and 7 of the [Chessformer paper](https://arxiv.org/html/2605.19091), with nets of 4 to 5M numbers.)

BN's ratio is the nearer one: nets from new weights on these same rows. By VL2's, 10 Elo would take 0.010 nats.

- **A clear gain is unlikely.** 384 × 5 is worth 10 Elo or more with a chance of 19% by BN's ratio and 50% by VL2's, and 20 or more with 1% and 12% [C, from guessed spreads].
- **A test would seldom show it.** By this run's rule it would win in loss in 27% of cases.
- **A win could not be used by itself.** The net would first have to catch up on the line's rows and win a match there, 5.8 to 11.1 card hours by [run CU](2026-12-24-catch-up-larger-net.md). That run judges grown nets and so answers the question better than one pass from new weights.
- **So a test is worth about 1 to 3 Elo two weeks later,** with its 2.6 card hours and the catching up taken off. Even a test that always told the truth would be worth only 3 to 7.
- **The line takes no other net now.** Its record allows no change on the way.

### What stays

- **A proposal for run CU, which changes nothing there.** By this scale 384 × 5 is a better buy than CU's 384 × 8: by BN's ratio at every reading at which the line goes on, by VL2's above a reading of about +53. CU's cost cell has not run. It could time 384 × 5 as well, and an amendment there, written before the reading at generation 975, could say which of the two the test trains.
- **If links are asked again,** for a small net after BT6 for its own sake, it takes a new registration. The form with evidence behind it is `b6`'s, not `free` or `bt6w`. A fast form and its time on the card come first.
- **A shorter test of shapes:** stop at window 29. That takes 41% of the training, and its error of 0.0026 is small beside the 0.006 by which seeds differ. So the same card time buys more seeds. This rests on three shapes, none of them with links.
- **The bank keeps its HOLD.** The tool and its tests stay as they are. No code was written: a fast form has no use while no such net plays.

### Not checked

- **The card.** No net of another width and none with links has been timed compiled.
- **What a value loss worse by 0.008 costs in play.**
- **Later growth.** One pass does not tell whether another shape goes on learning for longer.
- **More players.** If [run P8](2026-12-24-player-count.md) puts eight on the card, it is fuller, and nets that need more of its time cost more than here.
