# 2026-12-23 · WF · Does a wide, flat net learn more than ours at the same cost?

**Finished on 2026-12-24: [NO WINNER](#verdict-2026-12-24-no-winner).** The wide, flat net showed no lead over ours at the same cost. No match was played, and our shape stays.

The registration follows as it was written, with its amendment.

**Registration, before any training. Not launched.** Someone who did not write this record reviews it, and a coordinator starts it. It changes no run and plays no training games. It trains new nets on rows that are already
banked. **The design of the nets and the opponent of the matches depend on run BTS.** The branch was first written down on 2026-12-23 at 14:56. After a review it was made unambiguous at about 15:10. **Both came before any loss of BTS's nets was read;** the commits of this file show it.

**Amended on the same day, after BTS had ended and before any net of this run trained:** a win in loss needs three seeds, and `big` is not trained. The [amendment](#amendment-of-2026-12-23-wins-needs-three-seeds-and-big-is-not-trained) is what counts where the text below says something else.

## Why

- [BN](2026-12-23-bigger-net-stage1.md#verdict-on-2026-12-23) showed that a larger net learns more from the same rows. It did not show that this pays: a generation cost 1.56 times as much.
- [Width was cheaper than depth](2026-12-23-cost-of-net-shapes.md) on the card, for one shape of each at about 14M learned numbers. With a small smolgen, a net that is 384 wide with 6 blocks should cost what ours costs, and has 1.7 times the numbers in its blocks. **There any real lead is a gain.**
- No net with fewer than 8 blocks has been read on this line; BTS's `b6` is the first. Four more blocks on a trained net brought nothing ([VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md#verdict-on-2026-12-15), [GR](2026-12-21-grow-12-blocks-replay.md#verdict-on-2026-12-23)).

**Hypothesis.** Trained from new weights on the same rows, each seen once, a net that is wider and flatter than ours, at about the same cost of a generation, has a held-out policy loss lower by at least 0.010 nats, and then plays stronger at equal searches (line: +24 Elo from 800 pairs).

**What speaks against it.** Two blocks fewer are two steps fewer in which squares can pass information on.

## The nets

| | `ours` (control) | `flat` | `big` |
|---|---|---|---|
| Width × blocks | 256 × 8 | 384 × 6 | 384 × 8 |
| Smolgen | today's | small (16 / 128 / 64), as BTS's `k` | small |
| Expected cost of a generation `c`, at most | 1 | 1.02 | 1.31 (measured) |
| Question | | does width pay at equal cost? | does it pay to make the net larger as well? |

A head keeps 32 numbers. Everything else is ours. The table shows the small smolgen; the branch below may choose another design.

### The branch: which design

BTS asks whether something cheaper can stand in place of smolgen. Its final `decision.json` decides here. **Read the table from the top; the first row that fits counts:**

| BTS ends with | Design | `flat`: the most blocks with `c` at most 1.05, of | `big` | The matches are against |
|---|---|---|---|---|
| 1. GO ON for `swap` | **this run waits** and is amended first | | | |
| 2. **GO ON for `b6`** | links and gates, as `b6` | 384 × 5, 384 × 4 (expected 1.18, 1.01) | 384 × 6 (1.36) | **`b6`** |
| 3. **GO ON for `k`** | small smolgen | 384 × 6, 384 × 5 (expected 1.02, 0.88) | 384 × 8 (1.31) | **`k`** |
| 4. **`k` LOSES** in loss; or `k` has played its match, and the interval of the match lies wholly below zero | today's smolgen | 384 × 6, 384 × 5 (expected 1.10, 0.94) | 384 × 8 (1.41) | `ours` |
| 5. **every other STOP or NO WINNER** | small smolgen, because it is cheaper | 384 × 6, 384 × 5 (expected 1.02, 0.88) | 384 × 8 (1.31) | `ours` |

- **Only GO ON, STOP and NO WINNER are ends of BTS.** INVALID is none: then this run waits until the cause is found and BTS has an end. If BTS is given up without one, this record is amended first.
- **If BTS has a winner, that net is the one to beat.** The matches of step 2 are then played against it instead of `ours`, by the same lines. `ours` stays the control for the loss.
- **Added at 16:15 on the same day, before any loss was read:** BTS has dropped `swap`, and `b6` has lost there by its limit on attention scores. So only rows 3 to 5 can still occur. The table stays as it is.
- **As long as BTS has no final decision, nothing of this run trains.**
- **`flat` is measured first,** by the card's time, in the same slot, with the tool and the method of the [shapes' record](2026-12-23-cost-of-net-shapes.md): `c` = 0.82 × time per search + 0.18 × time per update. The nets of the row above, ours and `k` are measured together. `k` and `big` are known and
  must come out within 3%, else the reading does not count and the cause is looked for. One reading that counts decides. A shape above 1.05 drops out and gets no second try; the next one in the table takes its place. If none is left, `flat` drops out and `big` alone goes on.

## Design

Rows, order, updates, rates, flags, scorer, deciding games, openings and match settings are those of [run BN](2026-12-23-bigger-net-stage1.md): the main line's 71 banked generations between 421 and 495, one pass, 9,606 updates of 512, rate 1e-3 and then 2.5e-4 for the last 18
generations. Seeds are BTS's: 2026122301, 2026122311, 2026122312. A seed fixes the new weights and the order of the rows.

**The control for the loss** is always `ours`: with the first seed BN's `small`, with the later seeds BTS's `ours`, if BTS trained it. Nets of earlier runs are read where they lie and not trained again. That also holds for a winner of BTS.

## Step 1: which net learns more

**D** = the net's held-out policy loss minus ours, as in BTS: the same rows, the same interval, averaged over the seeds. **`big` starts 0.020 behind:** its D of the policy is counted 0.020 higher, because it costs more. The value loss is not shifted. After that each net goes by the same rule, **and each by itself:** what one net does never ends or prolongs the other's training.

1. **One seed each.** A net with a counted D of +0.010 or more has lost and gets no second seed.
2. **A second seed** of ours and of every net that is left.

| Word, from two seeds | When, for the counted D |
|---|---|
| **WINS** | at most −0.010, its interval below zero, and the value loss not worse by more than 0.003 |
| **LOSES** | the interval above zero |
| in between | everything else. The net gets a third seed, and so does ours. Then WINS by the same rule, or LOSES, or **NOT SHOWN** |

**A net whose training breaks has lost** (added on 2026-12-23 after the review of the tool, before any training of this run; [run LK](2026-12-23-two-link-nets.md) has the same rule). The trainer stops at a gradient that is not a number. The generation is then trained once more. A second time in the same
generation ends the net, whichever seed it is, and the reading says why. So it cannot keep the other net from its seeds. If this happens to a control, the run stops and this record is amended first.

So `flat` needs a lead of 0.010, and `big` one of 0.030. By BN's ratio (0.0365 nats went with +38 Elo) 0.030 is worth about +31 Elo. That is a filter before the match, not the price of `big`.

## Step 2: the matches, which decide

**Every net that has won in loss plays the opponent named in the branch** (`ours`, or BTS's winner), 256 searches each, 400 opening pairs with both colours, with BN's runner, settings, openings and checks.

**Every match that is owed a second time is played by the nets of the second seed on both sides,** so one lucky seed cannot pass. The two nets are judged by different rules, because different mistakes are dear:

| | `flat` | `big` |
|---|---|---|
| The dear mistake | to miss a real lead, because it costs at most 5% more | to adopt a net that does not pay |
| First match, seed 1: go on to the second from | +10 | +50 |
| Second match, seed 2: **GO ON** when | both matches pooled (800 pairs) give **at least +24**, and their interval lies above zero | both pooled give **at least +50**, and their interval lies above zero |

- The pooled result counts all 800 pairs. Both matches use the same 400 openings with other seeds, so the interval is taken over the openings: about ±15 Elo. It covers the games alone. At a pooled +24 or more it lies above zero almost by itself.
- **`flat` gets no surcharge for its cost.** At the highest `c` that is allowed, 1.05, it needs a direct lead of about 7 to 10 Elo over `ours` after one pass. Against `k`, which is cheaper than ours, it needs 13 to 19 at the expected cost and 17 to 25 at 1.05. So at 1.05 the line does not cover the need in every case, and the record for catching up has to look at the cost again. The line of +24 is a measured lead, not a true one.
- **Why +50 for `big`.** By BN's conversion (160 ln `c`, twice that in direct matches, divided by 1.5 to 2.2 after one pass) it needs 40 to 58 Elo over `ours` at `c` = 1.31, 45 to 65 at 1.36 and 50 to 74 at 1.41, and about as much over a winner of BTS (41 to 73). +50 lies at the lower end of some of these. It is kept because `c` by the card is an upper bound.

| Outcome of a net | Rule | What follows |
|---|---|---|
| **GO ON** | the rule above | a record of its own for catching up with the main line. If both nets go on, `flat` is taken, because it is cheaper; `big` may later play against `flat` |
| **NOT SHOWN IN PLAY** | short of a line, but the interval of all its games lies above zero (pooled: from about +15) | it plays better, but the lead that was asked is not shown. The numbers are reported. The net is not used without a new record |
| **STOP** | short of a line, and the interval holds zero or lies below | the lead in loss did not carry over into play |
| **NO WINNER** (the run) | no net has won in loss | no match. Our shape stays, or that of BTS's winner |
| **INVALID** (the run) | a check fails, or a match has ended twice without a result | no reading; find the cause first |

### The chance of a false pass

400 pairs have a standard error of 10.9 Elo. The luck of one training is taken as 10 Elo, as in BN. A match holds two trained nets, so the luck of the difference is 14; together 17.9 for one match, and 12.6 for the mean of two. A net reaches GO ON, counting the matches alone:

| True lead | 0 | +15 | +30 | +45 | +60 |
|---|---:|---:|---:|---:|---:|
| **`flat`: +10, then pooled +24** | **2.6%** | 22% | **66%** | 94% | 99.6% |
| **`big`: +50, then pooled +50** | 0.00% | 0.2% | 4% | 25% | 65% |

- **Two nets that play no better than their opponent: one of them passes in 2.6% of cases.** All of it comes from `flat`.
- **The rule in loss stands before that.** A net without any lead in loss comes to a match in about 2.5% of cases, because its interval must lie below zero (a little more with a third seed). The whole rule passes such a net less often than that. The 2.6% is for a net that does lead in loss but plays no better.
- **The lines came before these numbers.** They were set at 14:59 for two aims, at most about 1% without a lead and at least 70% at +30, and with 10 Elo for the difference of two nets. A review showed that 10 Elo is the luck of one net. With 14 no line meets both aims: +20 gives 4.9% and 74%, +29 gives 1.0% and 52%. The lines stay as the middle between them, by decision of the coordinator, before any loss was read.
- The line of the first match hardly matters to these numbers. It saves a second match for a net that shows nothing.
- **The luck of a training is an assumption and not a measurement.** With 5 Elo a net, the two numbers for `flat` are 0.4% and 73%, with 15 Elo 6.8% and 60%. If BTS's second seeds give a better number before this run starts, it goes into this table. **The lines do not move.**

## How the run goes

1. **Before the slot,** on the CPU: this record and its tool are on main, BTS has its final decision, the untrained nets are made, and the chain is proven with tiny nets.
2. **In the slot:** the shapes' cost, a short trial of the match with two tiny nets, the pairs for the recorded pass if it is allowed, the first seeds of both nets, losses, second seeds, losses, matches, reading. Every step goes on after a stop.

**The nets of a round train beside each other,** through [`side_by_side.py`](2026-12-23-nets-side-by-side.md), at most three. In its cell on the card, nets trained that way ended on the same bits as alone. The rules of BTS's [amendment](2026-12-23-small-bt6.md) hold here too: a net that fails does not touch the others and then goes on alone.

**The recorded training pass** ([its record](2026-12-23-recorded-training-pass.md)) saves time, and only time. This run may use it if the second timing of that record adopts it for test runs. The adoption covers only shapes whose equal bits have been shown, and the nets here are new shapes. So, before the first round:

- **A pair for every new shape:** one short training of two generations plain and one with graphs, new nets of the same seed. All shapes train at the same time, first all plain, then all with graphs. `ours` takes part only if this run has to train it.
- **A net trains with graphs only if its pair agrees:** the same rows in the same order; every value of weights, optimizer, average and its state equal; all updates replayed but two a window, and all of the average; and less time than plain. Otherwise it trains plainly. The decision is made once, before the first net, and holds for all seeds of the shape.
- **Every window is checked** against that decision when the run is read, and the reading says which shape trained how.
- **Price and gain, estimated:** about 5 minutes of the card once. It should save 15 to 20 minutes in every round on a full machine and about 5 on a quiet one. So the pairs pay from the first round on.

**Tools.** BTS's and BN's tools are taken as they are. The run's own tool, [`wf_tool.py`](source/2026-12-23-wide-flat-net/wf_tool.py.txt), replaces only what the shapes and the rule above force.

### Card time

| Path | Steps | Hours |
|---|---|---:|
| **both nets lose at once** | shapes and trial, first seeds, losses | **1.2 to 2.5** |
| no winner after three seeds, no match | the same with three rounds of training | 3.2 to 7.1 |
| **`flat` wins and plays both matches** | two rounds of training, two matches | **2.9 to 5.8** |
| both nets win and play all four matches | two rounds of training, four matches | 3.6 to 6.8 |
| the longest path | three rounds of training, four matches | 4.7 to 9.1 |

The lower numbers are for a quiet machine, the upper ones for a full one. A round of two nets beside each other is taken as 1.0 to 2.3 hours (BTS's first round is on course for about 1.2), a match as 0.35 to 0.5. All of this is without the recorded pass; it would add 0.1 hours once and take about a quarter off a round on a full machine. If BTS has not trained `ours` with the second seed, the second round has three nets and takes a little longer.

## Amendment of 2026-12-23: WINS needs three seeds, and `big` is not trained

**The rule was changed after BTS's scatter was read, and before any net of this run was trained.** Its cost had not been measured either. The first rule stays in the text above.

**Why.** [BTS](2026-12-23-small-bt6.md) ended with NO WINNER. The losses of one kind of net differed there by 0.0043 from seed to seed, more than expected. At that scatter the first rule's interval is about ±0.019 wide with two seeds and ±0.013 with three.
But the two nets of one seed see the same rows in the same order, and there they went up and down together: the difference between them varied by only 0.0024 from seed to seed. The first rule does not use that. [Run LK](2026-12-23-two-link-nets.md) changes its rule in the same way.

**The rule now,** for each net by itself and for its counted D:

1. **One seed.** A net with D of +0.010 or more **LOSES**. As before.
2. **A second and a third seed** of what is left. After two seeds no net is judged, whatever its losses say.
3. **With three seeds** the interval is taken over the three differences, seed by seed. **WINS:** D at most −0.010, this interval below zero, and the value loss not worse by more than 0.003. **LOSES:** this interval above zero. Everything else is **NOT SHOWN**.

**The interval over three differences** is 4.303 times their standard deviation divided by √3, and 1.96 standard errors over whole games, added in squares. 4.303 is Student's t for three values at 95%. It holds whether or not the nets of a seed go together; only its width depends on that.
The interval of the first rule is written down beside it.

**A net that is in question alone trains its second and third seed beside each other,** because it needs both to win. **If a stop or a failure lets only one of them end, the other one stays owed** and nothing is judged before it has ended. The only exception is a net whose training breaks: it has lost, as above.

**Here WF differs from LK,** which still lets a net lose after two seeds, because its nets train one seed at a time. In WF such a reading would depend on when somebody stops the run. A first form of this amendment had it, and a review found the fault. Leaving it out can only cost card time and cannot make a false win. The matches, their seeds and their lines stay.

**What the new rule can see** (400,000 made-up runs each, scatter 0.0043 as in BTS, value loss not worse). Chance that `flat` wins in loss:

| Spread of the difference from seed to seed | true lead 0 | 0.005 | 0.010 | 0.0125 | 0.015 | 0.020 |
|---|---:|---:|---:|---:|---:|---:|
| **0.0024, as in BTS (three pairs only)** | 0.00% | 0.4% | **48%** | 89% | 99% | 100% |
| 0.0047, twice as large | 0.03% | 2.7% | 33% | 57% | 75% | 93% |

By the first rule, a true lead of 0.010 won in 33% of cases and one of 0.015 in 79%, at the spread of BTS. A true lead of just 0.010 cannot win in more than about half, because the measured lead must be 0.010 too.

### `big` is not trained

- **It needs a measured lead of 0.030:** 0.010 for the rule and the 0.020 that it starts behind. At a true lead of 0.010 or 0.020 it wins in 0.0% of cases, at 0.030 in 48%, at 0.035 in 99%.
- **By the scale below it would lead by about 0.012:** 0.024 for its size, less 0.012 for the small smolgen. That wins in 0.0% of cases.
- **What it needs is out of reach.** The small smolgen cost BTS's `k` 0.012. So the size of `big` alone would have to bring about 0.042. BN's larger net, just as wide, with 12 blocks and today's smolgen, brought 0.0365.
- **It is still timed on the card,** because its known cost checks the reading. Its rules stay in the tool. If `flat` wins, a larger net of that kind can get a record of its own.
- If no shape of `flat` is cheap enough, nothing trains and the run ends with NO WINNER.

### Which row of the branch holds

BTS's word for `k` is NOT SHOWN. **So row 5 holds: nets with the small smolgen, against `ours`.** The seed-by-seed reading would make `k` a loser (+0.0118 [+0.0054, +0.0181]), and that would be row 4, today's smolgen. But that reading was chosen after the numbers were known, and `k`'s cost and loss about cancel. **So the registered branch stays.**

"About cancel" depends on the ratio. `k`'s lower cost is worth about 12 Elo. Its loss is worth about 12 by BN's ratio and about 24 by VL2's, which BTS's verdict quotes beside it; then the saving makes up for half of the loss. The decision does not hang on this: the branch was registered before the losses were read.

**`flat` therefore carries a handicap of about 0.012.** To win, its width has to bring about 0.022.

### What I expect, and what a loss would mean

By a rough scale, `flat` leads by about 0.004: BN's loss against the logarithm of the numbers in the blocks gives 0.016 for its size, and the small smolgen takes 0.012 of that. One pair of nets stands behind this scale. **My guess is now a chance of 20 to 25% that `flat` wins in loss (35% before BTS) and about 7% that it goes on (15% before).**

**D of `flat` minus D of BTS's `k` is reported for every seed that has ended,** also after an early loss. Both have the same smolgen, the same seeds and the same control, so this difference shows what width in place of two blocks does by itself. From one seed it is a single pair and uncertain by about 0.005.

| If `flat` does not win | |
|---|---|
| **closed** | the design question of this run: a net 384 wide with 6 (or 5) blocks and the small smolgen, at about our cost of a generation, is no replacement for ours by the evidence of one pass at today's rates. Our shape stays, and no further net of this kind is tried by this rule |
| **open: width with today's smolgen** | 384 × 5 is expected at 0.94 of our cost and has no handicap. If `flat` leads `k` by 0.010 or more and still does not win, this is the next net to ask about. If it does not even lead `k`, this run gives no reason to ask it. That does not close the question: the two nets do not cost the same (about 1.00 and 0.93), and a difference near zero is uncertain by 0.006 or more. In between, the lead is too small for a run of its own |
| **open in any case** | other learning rates for wide nets, more than one pass, nets that choose their own games, and links in place of smolgen (run LK) |

### Card time now

| Path | Steps | Hours |
|---|---|---:|
| **`flat` loses at once** | shapes and trial, its first seed alone, losses | **0.9 to 1.8** |
| three seeds, no match | the same, and the second and third seed beside each other | 1.9 to 4.1 |
| **`flat` wins and plays both matches,** the longest path | the same, and two matches | **2.6 to 5.1** |

BTS has trained all three controls. A net alone is taken as 0.65 to 1.6 hours, everything else as in the table above.

**The recorded pass is not used:** its second timing read "ADOPTION: no". So no pairs are made, and every net trains plainly.

**BTS played no match,** so there is no better number for the luck of a training in Elo. The table of false passes stays. The rule in loss now lets a net without any lead through in 0.03% of cases or fewer, in place of the 2.5% named there.

## Checked on the CPU, before anything runs on the card

**With tiny nets** (24 wide in place of 384, every block and option as registered), on about 2,000 rows from each of four banked generations, 16 updates a net:

| Step | What was seen |
|---|---|
| the same nets as BTS's code | tiny `ours` and `k`, trained by this run's tool and code, are equal to those of BTS's proof in all 1,477 tensors each (weights, optimizer, average) and in every other value. So is tiny `ours` trained by BN's commit, which trained the control of the first seed. **The same comparison is made again with the commit that is pinned for the launch;** without it the run cannot be prepared |
| the branch | as long as BTS still owes a match, the step for the shapes refuses. With GO ON for `k` it makes and times the nets of row 3, with GO ON for `b6` those of row 2 |
| training, losses, reading | 384 × 6 and 384 × 8 went through first, second and third seeds to the written verdict, and no check failed. The verdict was NO WINNER; nets this small and short say nothing about the real ones |
| the pair for the recorded pass | with a stand-in for the recorder, both halves were equal in every value. The stand-in is slower than plain training, so the shape was refused as "not faster", as it should be |
| plain, recorded and stopped | for the rest of the proof the switch was set by hand, and 384 × 6 trained with the stand-in. The same net trained plainly, stopped after two generations and continued, ended equal to it in all 1,161 tensors and every other value |
| the drivers, with stand-ins for every program | twenty cases, each ended as this record says: the usual way with and without pairs, a net that fails, a gradient that is not a number once, twice and in a control, a match that ends without a result once and twice, a gate that refuses, STOP and TERM during a round, STOP during a pair, a pair that cannot be made, nets of an earlier run that are missing or whose folder has gone, a changed worktree. After every failure the driver writes a reading before it ends |

**The rule** is tested on made-up losses and matches: every end of BTS, every word, which seed or match is owed next, the pooled interval, the table of false passes, and the checks that make a reading INVALID.

**Not checked, because no CPU can:** the cost and the memory of the two nets on the card, the real recorder with their shapes, and the match's runner with such nets. The slot begins with the first, the pairs settle the second, and the trial match the third.

## Confounds

- **The control was trained in earlier runs,** on earlier commits. The order of its rows is compared with the new nets', and tiny nets trained by BN's, by BTS's and by this run's commit must end on equal bits before the launch.
- **Two things change at once in `flat`:** width and depth. With the small or no smolgen there is a third. This run asks whether the whole net is better than ours, not which part does it. BTS's `k` shows what the small smolgen does alone.
- **The learning rates are today's net's.** A wider net may want others. None is tried.
- **`ours` with the first seed is the control in BN, in BTS and here.** Its luck is in the differences of all three runs. So the first match against `ours` is not independent of theirs.
- **Side by side** has been shown for nets of up to 16M learned numbers. `big` with today's smolgen has 23.3M. The memory limit of each net then guards the others.
- **One pass over banked rows is not the loop.** The nets do not choose their own games here.
- **The speed is the card's alone.** By the clock it is read in a quiet hour before any net is adopted, also after GO ON.

**Recovery.** The run writes only into its own bank. The long line is held for the slot and goes on from its last generation.

**Guess, before the run,** for matches against `ours`: `flat` wins in loss with a chance of 35% and goes on with 15%. `big` wins in loss with 15% and goes on with 7%.

## Verdict, 2026-12-24: NO WINNER

**`flat` showed no lead over our net, so no match was played, and our shape stays.** `flat` is 384 wide with 6 blocks and the small smolgen. Its word is NOT SHOWN. The deciding command gave this at 03:25, and all of the tool's checks passed. The reading came out the same when it was worked out again
from the losses of every row with separate code.

| Loss on new rows | `ours` | `flat` | `flat` minus `ours`, seed by seed | mean |
|---|---:|---:|---|---:|
| policy | 1.3962 | 1.3958 | +0.0066, −0.0027, −0.0052 | **−0.0005 [−0.0161, +0.0152]** |
| value | 0.8002 | 0.8011 | +0.0004, +0.0018, +0.0004 | +0.0009 |

- **The rule asked for a lead of 0.010; the measured one is 0.0005.** The guess before the run was a lead of 0.004 and a chance of 20 to 25% to win in loss.
- **That is not proof that the two are equal.** The interval still holds a true lead of 0.010, and a deficit of 0.010 as well. The interval of the first rule is [−0.0111, +0.0102] and gives the same word.
- **No trend:** after 18, 36, 53 and 71 generations the mean difference was +0.0044, −0.0001, +0.0022 and −0.0005.

### Width against depth at equal cost

**Together with BTS:** at our net's cost of a generation, a net that is half again as wide with two blocks fewer, and a small smolgen, ends level with ours, so this run shows no gain from trading depth and smolgen for width. Between the two nets with the small smolgen the wide, flat one was better with all three seeds, by 0.012
on average, but it costs 9% more and the interval includes zero: a hint that width is worth more than the two blocks, and not a finding.

| Policy loss, both with the small smolgen | BTS's `k`, 256 × 8 | `flat`, 384 × 6 | `flat` minus `k`, seed by seed | mean |
|---|---:|---:|---|---:|
| on new rows | 1.4080 | 1.3958 | −0.0026, −0.0165, −0.0175 | **−0.0122 [−0.0331, +0.0087]** |
| cost of a generation | 0.93 | 1.02 | | |

This comparison was registered as a report without a verdict. No deeper net at our cost has been trained, so nothing here says what more depth would do.

### The scatter: plan with 0.006

**The difference between the two nets of one seed varied by 0.0062 from seed to seed,** 2.6 times as much as in BTS (0.0024). In BTS the two nets of a seed went up and down together. Here they did not: `ours` was best with the first seed and `flat` worst with it. BTS's number rested on three pairs, and so does this one: a ratio this large
comes up by chance in about one case of four, so it is not shown that the scatter is really larger. But 0.006 is also what two nets give that do not go together and each scatter by BTS's 0.0043.

At a spread of 0.0062 the amended rule sees less than its table says (400,000 made-up runs each). Chance to win in loss:

| Seeds | true lead 0 | 0.005 | 0.010 | 0.015 | 0.020 |
|---|---:|---:|---:|---:|---:|
| **3, as here** | 0.2% | 4% | **25%** | 56% | 78% |
| 4 | 0.1% | 5% | 39% | 83% | 98% |
| 6 | 0.0% | 4% | 49% | 96% | 100% |

**Later runs with new nets should plan with a spread of about 0.006.** That includes [run LK](2026-12-23-two-link-nets.md), which has the same interval. Its table already covers this: it has rows for 0.0047 and for 0.008. This record changes nothing there: if LK's rule or its seeds are to change, its own record has to say so before its first net trains.

### What else the numbers say

- **A net with 1.7 times the numbers in its blocks learned hardly more by heart.** The loss on new rows is higher than on trained rows by 0.0449 in `flat`, 0.0435 in `ours` and 0.0424 in `k`.
- **A sharp attention was no sign of a bad net here,** in the one net that had it. The largest attention score of `k384x6_3` was above 60 in 58 of 71 generations and reached 99.9 in the 13th. Against `ours`, this was the best seed. A limit of 60, as BTS had it for links, would have struck it out.
- **The cost came out as expected:** `flat` 1.015, 384 × 5 with the small smolgen 0.869, `big` 1.307. The two known nets were within 1% of their known times. An update is counted by its launches, as registered. By the card alone a training pass of `flat` takes 1.25 times as long as ours. If that
  decided, a generation of `flat` would cost 1.09, above the limit of 1.05. That could only speak against `flat`.

### What follows

- **Closed:** a net 384 wide with 6 (or 5) blocks and the small smolgen is no replacement for ours by the evidence of one pass at today's rates.
- **The next net to ask about is 384 × 5 with today's smolgen.** (Added on 2026-12-24: priced with the compiled forward, it [gets no run of its own](2026-12-23-two-link-nets.md#why-no-net-trains).) The registered condition is met: `flat` leads `k` by 0.010 or more on average and did not win. This starts nothing. By the scale above that net would lead ours by about 0.010, at an expected 0.94 of our cost. With three seeds it would win in loss in about one case in four, and
  with this rule more seeds bring that to no more than one in two. So its record needs another rule before any net trains, for example one that asks for less because the net is cheaper.
- **Open as before:** other learning rates for wide nets, more than one pass, nets that choose their own games, and links in place of smolgen (run LK). LK's opponent stays `ours`, because WF has no winner.

**The run:** 1 hour 47 minutes from the first step to the reading; the estimate for this path was 1.9 to 4.1 hours. The first seed trained alone for 48 minutes, the second and third beside each other for 51. Every step ended at its first start. The three controls were scored again and gave the same losses as in BTS, to the bit. The two nets of each seed were
served the same 4,900,947 rows in the same order, each row once, in 9,606 updates.

**Evidence:** [`decision.json`](source/2026-12-23-wide-flat-net/decision.json), as the deciding command wrote it (sha256 `2866b0e19e538b38…`). [`readings.json`](source/2026-12-23-wide-flat-net/readings.json) has the losses of every net after 18, 36, 53 and 71 generations and the readings of the cost; the tests work out the numbers of this verdict from it.
[`identities.json`](source/2026-12-23-wide-flat-net/identities.json) has size and sha256 of the raw files, which stay in the bank `WIDE-FLAT-20261223`, a folder below the external operations folder. The tool that ran is [the one in this folder](source/2026-12-23-wide-flat-net/wf_tool.py.txt), at commit `0e74960e69f2c05c131a40b39b6c3748fa6e112e`.
