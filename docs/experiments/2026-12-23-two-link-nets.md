# 2026-12-23 · LK · Two small nets with attention links: without weighting by the piece, and with BT6's own weighting

**Registration, before any training. Not launched, and not before run WF has ended.** The tool, its tests and the cost of the nets on the card follow as later commits and must be on `main` before a launch.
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
- In small test nets of CeresTrain every fixed replacement of smolgen lost much policy, while value held (commit `90baae096`: 1149 puzzle points against 827 to 1005).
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

One cell with the tool of the [cost of net shapes](2026-12-23-cost-of-net-shapes.md), about two minutes: `ours`, `k`, `b7`, and `free` and `bt6w` with both numbers of blocks. `c = 0.82 × search + 0.18 × update`, as in BTS.

- **Each net gets the larger number of blocks if its `c` is at most 1.05, else the smaller one.** A net whose smaller form is above 1.05 does not train. There is no second reading because the first came out just above.
- **The reading counts only if** `k` and `b7` come out within 3% of BTS's 0.914 and 1.226 for a search, the rounds of each net agree within 3%, its two training passes within 6%, and the captured graphs of the nets with links give the plain outputs.

## Design

Rows, order, rates, flags, scorer, checks and deciding games are those of BTS.

- **The controls are BTS's nets, not trained again:** `ours_1`, and `ours_2` and `ours_3` where BTS has trained them. A missing one is trained here. The seeds are the same (2026122301, 2026122311, 2026122312), so nets of one seed see the same rows in the same order.
- **The code is younger than BTS's.** Nets without the new options are the same to the last bit (#2162), and the tool checks the controls by their sealed hashes.
- **`free` and `bt6w` of one seed train beside each other,** by the rules of [`side_by_side.py`](2026-12-23-nets-side-by-side.md).

**The rule in loss is BTS's.** D = the net's held-out policy loss minus ours, on the held-out rows of generations 488 to 495, averaged over the seeds.

1. One seed each. A net with D of +0.010 or more has lost.
2. A second seed of what is left. **WINS:** D at most −0.010, its interval below zero, and the value loss not worse by more than 0.003. **LOSES:** the interval above zero.
3. In between, if no net has won: a third seed. Then WINS, LOSES or **NOT SHOWN**.
4. If a net has won, the one with the lowest D plays the match.

**The match decides,** with BTS's settings: 256 searches each, 400 opening pairs with both colours, both nets from the first seed, a seed of its own.

| Outcome | When | What follows |
|---|---|---|
| **GO ON** | at least +30 Elo, and more for a net that costs more than ours: 30 + 160 ln `c` | a take-out run (which parts matter), and a record for catching up with the main line |
| **STOP** | below that | the loss did not carry over into play |
| **NO WINNER** | no net has won in loss | links are dropped at our size and time. The next try would need BT6's memory and a faster kernel for it |
| **INVALID** | a check fails | no reading; find the cause first |

**Chance of a false win.** For two nets that are truly as good as ours, some net wins in loss in 0.0 to 3.7% of cases, depending on the scatter between seeds (BTS's calculation). The match is new evidence.

**The deciding command** will be `python -IBu lk_tool.py read --run <bank>/run --inputs <bank>/inputs --out <bank>/run/decision.json`. The tool is BTS's with these two nets, the controls by hash and the readings below.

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

- **Warning:** a block under 10 squares or above 3% saturated. It is written down with the losses. **It stops nothing and changes no verdict,** because nobody knows whether sharp attention costs strength. If a net with a warning loses, the verdict says so, and the form is not called refuted.
- **Stop:** a score that is not a number, or a largest score above 100 that is also more than three times that of the generation before, from the sixth generation on. The net has then lost, and the record says "broke". The largest step from the sixth
  generation on was 1.39 times, in `b6` and in `k`. The net that broke in CeresTrain went from 26 to 12,277.

## Price

| Card hours | expected |
|---|---:|
| cost cell | 0.05 |
| one seed of both nets, beside each other | 1.2 to 1.6 |
| second seed (with `ours_2`, if BTS has not trained it) | 1.2 to 1.9 |
| losses | 0.1 |
| match | 0.35 to 0.5 |
| **both nets lose with the first seed** | **about 1.5** |
| **a net wins and plays the match** | **3 to 4** |

(`b6_1` and `k_1` took 94 minutes together on a machine that was full with other work; `b6_1` ended after 29 of 71 generations.)

**Recovery.** The run writes only into its own bank. After a stop the same command goes on at the first unfinished generation.

## Limits

- **What was known when this was written:** `k_1` minus `ours_1` is +0.0092 in policy loss. The author had not opened any loss of `b6`. The nets were chosen for their form and their time, and because of what BTS showed about attention scores.
- **The rates are tuned for our net,** which has its norms after each part.
- **The nets differ in two things at once,** blocks and weighting, because the comparison is at equal time.
- **If WF changes our net first,** these controls are no longer the net to beat. The rule in loss stays; the opponent of the match would need an amendment before anything trains.
- The nets are far weaker than the main line. A GO ON is no claim about it.
