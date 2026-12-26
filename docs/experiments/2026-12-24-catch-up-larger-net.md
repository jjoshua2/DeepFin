# 2026-12-24 · CU · Does a larger net that has caught up on the long line's rows lead the line's net by enough to take its place?

**NOT DUE (2026-12-26).** The long line's reading at generation 975 is +128.3 Elo [107.4, 149.2], and the test was due only below +70. Nothing is trained. [Verdict](#verdict).

**Registration, before any training.** Whether the test is due is decided by the long line's reading at generation 975, and the threshold for it, **+70**, was fixed in this record before that panel was played. A coordinator who did not write it
starts every part. Two parts run on the card: a [cost cell](#the-cost-cell) before the reading, about 27 minutes, 45 at most, and [the test](#the-test) itself, only if it is due.

**[Amended on 2026-12-24](#amendment-of-2026-12-24-before-the-reading-at-975-the-line-of-the-match-a-look-halfway-the-rows-and-the-tool), still before that panel:** a lower line of the match, a match whatever the loss says, a look halfway, all 400 generations, one showing after a switch, and the tool. Where the amendment differs, it counts.
**[Note of 2026-12-25](#note-of-2026-12-25-before-the-reading-at-975-other-jobs-on-the-card-and-a-shorter-setup), before that panel too:** what the test does when another job takes the card, and a setup of minutes. It changes no net, row, limit or word.

**In short:** the compiled forward makes a larger net much cheaper than run BN measured. Our measured lead still does not pay for one while the line grows as it has. If the line slows down, it may.

Numbers are marked: **[M]** measured, **[C]** calculated, **[G]** guessed.

## Why: when should the long line move to a larger net?

### Two currencies

The growth law counts Elo in matches **against Stockfish**: about 160 for each factor of 2.72 in generations [C, fitted to the line's matches]. The +38 of 384 × 12 in [run BN](2026-12-23-bigger-net-stage1.md#verdict-on-2026-12-23) came from a **direct** match between our nets [M], and those show about twice as much (slope 0.50 [0.26, 0.73]) [M].
So +38 is worth about **19 against Stockfish** (10 to 28) [C]. For 384 × 8, which has not been trained, about **13** is expected: BN's lead scaled by the logarithm of the numbers in the blocks [G].

### What a generation costs, ours = 1

| | Today's forward [C] | Compiled forward [C] |
|---|---:|---:|
| 384 × 12 | 1.83 (BN measured 1.56 on a full machine [M]) | **1.32 to 1.45** |
| 384 × 8, today's smolgen | 1.32 | **1.10 to 1.16** |
| 384 × 6, small smolgen ([run WF](2026-12-23-wide-flat-net.md)) | 1.02 | 0.99 to 1.01 |

- **Why it falls:** with today's forward the card is busy for most of play, with the compiled one for about 60% of it [C]. The players' own work then sets much of the time, and it is the same for every net.
- **Method:** a queue of six players and one card, set to [the proof by the clock](2026-12-24-compiled-forward-clock.md). The model gives 1.28 times as many generations a day with the compiled forward; the proof measured 1.259 [1.118, 1.411] [M].
- **On a fuller machine** the players are slower and a larger net costs less still: 1.15 to 1.27 for 384 × 12 and 1.04 to 1.09 for 384 × 8 [C].
- **No net of width 384 has been timed compiled.** The low number assumes that a wide net gains as much from compiling as ours, the high one that its time follows the arithmetic. The cost cell settles this.

### When a switch pays

Assumed: 222 generations a day (the median of the line's log times 1.259) [C], a switch that takes 6 hours [G], and a gain that stays the same at equal generations [G]. The table gives the generation from which on a switch is ahead 14 days later [C]:

| Gain against Stockfish | 384 × 8 at 1.13 | 384 × 12 at 1.39 | 384 × 12 at 1.56 |
|---|---|---|---|
| 20 | 353, so about even from now on | 4,653 | 6,690 |
| 38 | any | 1,206 | 2,338 |
| 60 | any | any | 574 |

- **To stay ahead for good** the gain has to reach 160 × ln(cost): 20 for 384 × 8 and 53 for 384 × 12 [C]. The expected 13 and 19 fall short. The lead would have to grow while the net catches up. BN's lead in loss did not grow over its one pass [M].
- **A wrong switch,** given up after 480 generations, loses 2.4 days (384 × 8) or 3.0 days (384 × 12): 71 or 83 Elo of growth at that moment, of which 23 or 29 are still missing two weeks after the switch [C]. That is why a test comes first.
- **If the growth slows, a larger net pays sooner,** because lost generations are worth less. With the expected gains 384 × 8 breaks even at a day-two reading of +72 and 384 × 12 at +39 [C]. These are soft numbers: with gains of 7 to 19 and 10 to 28 and the costs of the table they run from +32 to +135 and from +18 to +69 [C].

### How to switch

**Retrain from new weights on the line's rows; do not grow the present net.**

- **Growing brought nothing, twice [M]:** four more blocks on a trained net gave +0.3 [−12, +12] Elo at equal cost ([VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md#verdict-on-2026-12-15)) and a loss worse by 0.0041 ([GR](2026-12-21-grow-12-blocks-replay.md#verdict-on-2026-12-23)). Growing in width is untested, and the code refuses it.
- **New weights gave the only gain [M],** in BN: one pass over 4.9M rows. [VL2](2026-12-12-rl-scratch-gumbel-larger-net-vl.md) showed 2.6M rows twice and ended 51 and 84 Elo short of the line; our own size by the same route ended just as short. So the net needs one pass over many more rows.
- **The rows** have to carry today's targets. Those of generations 400 on do; the older ones in the archive have much sharper targets from the old Q scale, and the tool that rebuilds targets does not offer today's scale.

## The long line

The line runs as [LL](2026-12-23-rl-scratch-long-line.md) up to generation 615 and is to go on from there as LM with the compiled forward, by a record of its own from another author (#2188). If LM cannot start, LL goes on, and nothing changes here but the first condition [below](#conditions). **Its reading of day two stays what it was:** the mean strength of generations 972 to 975 minus that of 492 to 495, against Stockfish at 256 searches, as a
point estimate, good to about ±21 Elo. The law forecasts +108, a dying rate at its best fit +66 ([LL's record, with VP's reading in the fit](2026-12-23-rl-scratch-long-line.md#what-vps-verdict-adds)). So the threshold does not separate the two; it says whether a larger net can pay.

## When the test is due

| Reading at generation 975 | Growth for each e-fold | What follows |
|---|---:|---|
| **+70 or more** | 103 or more | **no test and no switch.** The word is NOT DUE |
| **below +70** | below 103 | the test is due. It starts only on the coordinator's word |
| UNREAD | | nothing. The test waits for the repeated reading |

- **The threshold does not move after a reading,** neither that of 975 nor the cost cell's. +70 is where 384 × 8 about breaks even with the expected gain.
- **If the reading comes later,** because a link closed early or the first one was UNREAD, everything here goes by the last generation **G** of its later four; the plan is G = 975. The threshold is then the same growth over the longer stretch: **103 × ln((G − 1.5) / 493.5)**, so +70 at 975 and +82 at 1,095. The test's rows,
  its held-out generations and its opponent move with G as well (see [the test](#the-test)). So nobody chooses after a reading.
- **Below +40 the line ends by its own rule.** Then a switch means that the next line starts with the larger net. Nothing else changes here.

## The cost cell

**Question:** how long does a generation take with 384 × 8 and with 384 × 12, both with today's smolgen, compiled, by the clock?

| Net | Trained? | Play |
|---|---|---|
| 256 × 8, 384 × 8, 384 × 12 | no | 1,536 games each, cut at 48 plies, so that all six processes stay full and strength does not matter (as in BN) |
| 256 × 8, 384 × 12: BN's `small` and `large` | yes | 1,536 whole games each |

- Everything else is the line's own setting. Every net plays twice, first in this order and then backwards.
- **The deciding number is the time a search,** from the moment when the last process has its net ready, over that of 256 × 8.
- **The trained nets decide for 384 × 12.** Untrained nets overstated its cost in BN (1.75 against 1.58 for a search [M]). There is no trained 384 × 8, so its excess over 1 is scaled by the same factor.
- **A generation in seconds** = 190 × time a search + start + 41 × time an update + 45. 190 s is the play of our net in the proof [M], 41 and 45 s are the line's training and the rest [M]. The start is measured here. An update is counted by its launches: 1 for 8 blocks, 1.33 for 12 [M].
- **The two rounds of a ratio are averaged.** A slow drift of the machine moves them in opposite directions and cancels. If they differ by more than 7%, the one that makes the larger net dearer counts.
- **UNREAD** if a cell is missing, was paused, ran another forward, compiled programs anew or played other games than the table says. The same command then lays the whole round aside and plays its five cells again, because a single cell played in a later gap would meet another machine than its partners. Also if the nets do not take longer in the order of their size; then the upper bounds of the study count.

```bash
python -B costcell.py run  --out <bank>/run --pin <worktree>      # the driver; it reads at its end
python -B costcell.py read --out <bank>/run                       # the deciding command
```

**Price:** about 27 minutes, 45 at most, of the card [G]. About 5 of them make the programs for three shapes once, about 8 go to the starts of the processes.

**When:** in any gap in which the line stands for another reason, before generation 972. The line is not held for this cell, because its costs matter only for the decision at 975.

### What each cost would change

Written before the cell. The first columns replace those of the table under "When a switch pays"; the last two set the test.

| Cost of 384 × 8 | Gain needed for good, by the law | Breaks even at a reading of | Lead after 14 days if the gain is 20 / 38 / 60 | Line of the match | The test |
|---:|---:|---:|---|---:|---|
| 1.05 | 8 | +181 | +12 / +30 / +52 | +40 | as registered |
| 1.10 | 15 | +93 | +6 / +24 / +46 | +40 | as registered |
| **1.13, as assumed** | 20 | +72 | +3 / +21 / +43 | **+40** | as registered |
| 1.16 | 24 | +60 | +0 / +18 / +40 | +50 | as registered |
| 1.20 | 29 | +48 | −4 / +14 / +36 | +60 | as registered |
| above 1.206 | over 30 | below +48 | | over +60 | not without an amendment made before the reading at 975 |

| Cost of 384 × 12 | Gain needed for good, by the law | Breaks even at a reading of | Lead after 14 days if the gain is 20 / 38 / 60 |
|---:|---:|---:|---|
| 1.20 | 29 | +71 | −4 / +14 / +36 |
| 1.32 | 44 | +46 | −15 / +3 / +25 |
| **1.39, as assumed** | 53 | +39 | −20 / −2 / +20 |
| 1.45 | 59 | +35 | −25 / −7 / +15 |
| 1.56 | 71 | +29 | −33 / −15 / +7 |

- **The line of the match** is twice the need by the law, because it is a direct match, in steps of 5 and at least +40.
- **It is strict on purpose.** It counts with the law's 160, although the test only runs after a reading below 103. If growth has really slowed that far, a lead of 25 would be even at a reading of +70 and one of 18 at +50, for a cost of 1.13 [C]. But a reading is only good to about ±21 Elo, and a wrong switch loses days.
  A net with exactly the expected lead (+26 in the direct match) therefore passes in only about 11% of cases [C].
- **384 × 12 never takes the place of 384 × 8 by itself.** If it costs at most 1.06 times as much, its larger expected gain (6 Elo more) outweighs the cost at the growth of the threshold. The cell's reading then says that an amendment is worth writing, before the long line's reading.
- **The costs are written into this record before the panel of the reading is played.** If there are none by then, the upper bounds of the study count: 384 × 8 at 1.16, so a line of +50.

### Checked on the CPU, before the card

- **The whole cell with tiny nets,** in a sandbox without the card: the real compiler and the driver of the clock proof, programs for three shapes, ten cells of 16 short games, the reading. Every cell ended well, ran compiled, and found its programs on disk. On the busy processor two readings of one net lay 8 and 13% apart. The first form of
  the rule called that UNREAD, and a second start could not have repaired it; hence the rule above.
- **The five real nets fit the fast forward:** finite in fp16, and at most 0.0013 (prior) and 0.0007 (value) from the exact network at 64 positions, where 0.010 and 0.006 are allowed.
- **Not checked, because no CPU can:** the time and the memory of the wide nets' programs on the card.

## The test

**Hypothesis.** A net of 384 × 8 with today's smolgen, trained from new weights on the line's last 400 generations up to the reading, leads the line's net at equal searches by at least the line of the match.

| | |
|---|---|
| Net | 384 × 8, 12 heads, today's smolgen, 23.3M learned numbers. New weights |
| Rows | the 400 generations up to G, as planned 576 to 975, each row once: about 28M rows and 54,000 updates of 512 [C]. A generation that shares a game with a later one is left out, as in BN |
| Learning rate | BN's schedule, stretched: 1e-3 with 500 updates of warm-up, and 2.5e-4 for the last 100 generations |
| Everything else | the line's own training settings, by BN's tool |
| Control | the line's own averaged net after generation G |
| Seeds | weights and order of the rows 2026122401, match 2026122402 |

1. **Has it caught up?** The held-out policy loss on the last 8 generations up to G, as planned 968 to 975, averaged nets. If the new net's is more than **0.015** above the line's, no match is played. In VL2 a gap of 0.033 went with about 68 Elo [M], so 0.015 is about 30 [C]. The rows carry the line's own judgement and favour it, so the limit is not zero.
2. **The match:** 256 searches each, the line's play settings, openings that meet neither the training books nor those of the panels, both colours. **First 400 opening pairs; below +10 the test ends.** Otherwise 1,200 more, and all 1,600 count together.

| Word | When | What follows |
|---|---|---|
| **SWITCH MAY BE REGISTERED** | the 1,600 pairs give at least the line of the match (+40 at the assumed cost), and their interval lies above zero | a record of its own for a line that goes on with this net |
| **BELOW THE LINE** | their interval lies above zero, but the point is below the line | the line keeps its net. The new one is stronger at equal searches, but not by enough to be sure that it pays. It is kept as a candidate for the engine, where a match at equal time decides |
| **STOP** | the first 400 pairs below +10, or the interval holds zero or lies below | the line keeps its net |
| **NOT CAUGHT UP** | step 1 | no match. It says nothing about size, only that 400 generations were not enough |
| **NOT DUE** | the reading was at the threshold (+70 at G = 975) or above | nothing is trained. Asking again needs a new record |
| **INVALID** | a check of BN's tool fails, or a number is missing | no reading; find the cause first |

**The deciding command,** from the test's own tool: `python -IBu cu_tool.py read --run <bank>/run --inputs <bank>/inputs --out <bank>/run/decision.json`. **The tool is not written yet.** It takes BN's tool as it is, with this plan and this rule. It comes with its tests and a review of its own if the test is due, and nothing starts without it.

**What the match can see.** 1,600 pairs have a standard error of 5.5 Elo, and the luck of one training is taken as 10 [G]. Chance of SWITCH MAY BE REGISTERED [C]:

| True lead in direct matches | 0 | 10 | 25 | 40 | 55 | 70 |
|---|---:|---:|---:|---:|---:|---:|
| line at +40 | 0% | 0% | 9% | 50% | 91% | 100% |
| line at +50 | 0% | 0% | 1% | 19% | 67% | 96% |
| line at +60 | 0% | 0% | 0% | 4% | 33% | 81% |

**Price:**

| | Card hours [C] |
|---|---:|
| Training, 400 generations at 47 s (quiet) to 80 s (full machine) | 5.2 to 8.9 |
| Losses | 0.1 |
| The first 400 pairs | 0.5 |
| 1,200 more | 1.3 to 1.6 |
| **All** | **5.8 to 11.1** |

The line stands still meanwhile. Seven hours cost it 65 generations: 10 Elo at once and 3 after two weeks [C]. The training can be stopped between any two generations and goes on there.

**This test takes the place of part B of [BN's plan](2026-12-23-bigger-net-stage1.md),** which also let a net catch up on the line's rows, but in the gaps between links, with a limit of 0.010 nats and a match at equal time that decides.

**My expectation [G]:** the test becomes due in 40% of cases, and if it is played, the net passes in 20%.

## Conditions

- **The compiled forward is on the line.** Without it 384 × 8 costs 1.32, needs 44 Elo instead of 20, and this test is not due.
- **The rows are there.** The training rows of generation 576 and later stay on the run's disk until the test is decided or not due, by the coordinator's decision of 2026-12-24: LM's packer gets `--rows-from 576` (#2188). Up to 975 that is about 51 GB. **Rows restored from the external archive count as well,**
  if the packer's `restore` finds them equal to the sealed digests. If neither gives all 400 generations, the test does not start.
- **The line's own record allows no change of net.** So nothing here changes the running line, and a switch needs a new record.

## What may mislead

- **The factor of two** between direct matches and matches against Stockfish is rough, and it stands in the line of the match.
- **The gain of 384 × 8 is scaled, not measured,** and one seed stands behind the +38 it comes from.
- **The growth law** cannot be told from a dying rate after generation 187. That is why the reading decides whether the test is due.
- **Off-policy rows.** The new net learns from games that another net chose. VL2 showed that this route can fall short for reasons that have nothing to do with size. NOT CAUGHT UP is therefore no word on size.
- **One pass, one seed, one shape,** and learning rates that are today's net's.
- **Speed at play.** The match is at equal searches. The switch is about self-play, where the cost is counted in generations. For the engine a match at equal time would have to follow.
- **The cost cell reads a larger net a little too cheap.** The last games of a short run leave the card half empty, and a cell plays 1,536 games, not the 3,840 of a generation. In VGR such a run read 1.21 where the loop had 1.26 [M]. The same share of error would make 1.16 out of 1.13 for 384 × 8, so a line of +50 instead of +40,
  and 1.47 out of 1.39 for 384 × 12 [C]. The rule takes the costs as read; the strict line has to cover this.
- **The cost cell runs on the machine as it is.** With slower players a larger net looks cheaper. The load is written down with every cell.

**Confounds:** from generation 616 on the line's rows come from the compiled forward, the same network with other rounding. Both sides of every comparison here see the same rows.

**Recovery:** both parts write only into banks of their own. The line is held and goes on from its last generation.

## Files

- [`costcell.py`](source/2026-12-24-catch-up-larger-net/costcell.py.txt): the cost cell, the rule for what a cost changes, and the rule of the test (`due`, `generations` and `word`), which the test's tool will use. Its driver is that of [the proof by the clock](source/2026-12-24-compiled-forward-clock/clocktest.py.txt), unchanged.
- [`study.py`](source/2026-12-24-catch-up-larger-net/study.py.txt): every calculated number above. It reads only what lies in this repository.
- `tests/test_catch_up_record.py` ties both to the text.

## Amendment of 2026-12-24, before the reading at 975: the line of the match, a look halfway, the rows, and the tool

**Written while the long line was at generation 640, and changed after its review at generation 719: nothing of the reading's panel had been played, the cost cell had not run, and nothing had trained.** Where it differs from the text above, this section counts. After the reading nothing may change.

| | Registered above | Now |
|---|---|---|
| Line of the match | twice the need at a growth of 160, at least +40; +50 without the cost cell | **twice the need at a growth of 81, at least +20; +25 without the cost cell** |
| Loss limit of 0.015 | beyond it no match is played | **the match is played whatever the loss says; the limit only names a first part below +10** |
| Look halfway | none | **after generation 200 of the 400: the training ends if the net is hopelessly behind** |
| Generations that share a game | the earlier one is left out | **none is left out** |
| Showings after a switch | not said | **one, as in the test** |
| 384 × 5 ([small nets at our cost, #2194](2026-12-23-two-link-nets.md)) | | **no part of this test** |
| The test's tool | not written | [`cu_tool.py`](source/2026-12-24-catch-up-larger-net/cu_tool.py.txt) |

**Unchanged:** the threshold of +70 and what is due when, the net, its rows, seeds and rates, the first 400 pairs and their +10, the interval above zero, the highest cost of 1.206, the names of the words. "At least +40" in the rule of the words now reads "at least the line of the match".

### The line of the match

The registered line counts with a growth of 160 Elo an e-fold, although the test runs only if the reading shows less than 103. Its reason was caution: a reading is good to about ±21, and a wrong switch loses days. I weighed both.

**The line is now twice the need at a growth of 81,** in steps of 5, at least +20. 81 is the growth of a reading of +55, the middle of the readings from +40 to +70. Direct Elo [C]:

| Cost of 384 × 8 | Twice the need if the line grows on as up to a reading of +40 | of +55 | of +70 | Line of the match |
|---:|---:|---:|---:|---:|
| 1.05 | 6 | 8 | 10 | **+20** |
| 1.10 | 11 | 15 | 20 | **+20** |
| 1.13 | 14 | 20 | 25 | **+20** |
| 1.16 | 17 | 24 | 31 | **+25** |
| 1.20 | 21 | 30 | 38 | **+30** |

What a switch is worth against Stockfish two weeks later, on average over all tests that are played, with the line at +20 / at +40 [C]:

| Gain expected of the net | growth from now on 40 an e-fold | 81 | 103 | 160, as if the reading had been bad luck |
|---:|---:|---:|---:|---:|
| 0 | +0.6 / +0.1 | +0.1 / +0.1 | −0.2 / +0.0 | −1.0 / −0.0 |
| 6 | +2.5 / +0.8 | +1.2 / +0.5 | +0.5 / +0.4 | −1.4 / +0.0 |
| 13, as registered | +7.5 / +3.5 | +4.9 / +2.6 | +3.5 / +2.1 | −0.1 / +0.8 |
| 22 | +17.0 / +12.6 | +13.2 / +10.1 | +11.2 / +8.8 | +5.9 / +5.3 |

- **+20 is better wherever the growth has slowed and the net has any gain to expect.** It costs up to 1.4 Elo if the line in truth still grows at 160. After a reading of 40 to 70 two studies of today, not in this repository, expect a growth of 17 to 90 an e-fold, by model [C].
- **A net with exactly the expected lead (+26) passes in 68% of cases instead of 11%.** That was the fault of the old line: the test would have said no to the net that it was made for. Over the whole spread of what the net may bring, a match now passes in 62% of cases instead of 22% [C, from guessed spreads].
- **A net without any lead passes in 4% of cases.** The interval above zero and the first 400 pairs stay, so chance alone rarely gets through:

| True lead in direct matches | 0 | 10 | 25 | 40 | 55 | 70 |
|---|---:|---:|---:|---:|---:|---:|
| line at +20 | 4% | 18% | 65% | 95% | 100% | 100% |
| line at +25 | 1% | 9% | 49% | 90% | 99% | 100% |
| line at +30 | 0% | 4% | 33% | 81% | 99% | 100% |

- **The lower line leaves less room for the cell's own error.** The cell reads a larger net a little too cheap: 1.16 may stand behind 1.13, and the line would then have to be +25 instead of +20. The strict line was to cover this. I accept those 5 Elo: the worth above is counted over costs from 1.08 to 1.20.

**The cost cell still prints the old line** (`line_of_the_match` in its `decision.json`), because its script is sealed. Its costs count, its line does not. The test's tool works the new line out from the costs, and writes it down before anything trains. Just below the highest cost, from 1.204 to 1.206, it is +35.

### The loss does not decide whether the match is played

As registered, a net that lies more than 0.015 nats behind the line's plays no match. My first form of this amendment kept that, because such a net loses its match by VL2's and by BN's ratio of loss to Elo. The review showed that this is wrong: **a net that is as strong as the line's still reads worse on the line's own rows**, because their targets come from the line's own net and its search.

- **Measured in a study of today, not in this repository; I ran its reader again on the stored losses [M]:** BN's two nets lie 0.025 ± 0.011 nats further behind the line's net on the line's own rows than on those of a sister line. Two nets of about equal strength, each on the other's rows, lie 0.060 ± 0.007 behind. The net of this test is of the first kind, but nobody has measured one after 400 generations.
- **So the limit would refuse a net that is level with the line's.** What it would do to the chance of a pass, over the spread of what the net may bring and with the line at +20 [C]:

| Direct Elo for a nat | without the limit | with it, and an advantage of 0.025 | of 0.036, one error more | of 0.060 |
|---|---:|---:|---:|---:|
| BN: 38 for 0.0365 | 62% | 61% | 53% | 13% |
| VL2: 68 for 0.033, as if direct | 62% | 50% | 20% | 0% |
| VL2, doubled, because those 68 are against Stockfish | 62% | 26% | 2% | 0% |

- **The price is lopsided.** The limit saves the first 400 pairs: half an hour, 0.1 Elo two weeks later. It can throw away the whole +4.9 that the test is worth, after 5 to 9 hours of training are paid. By BN's ratio and the middle reading it costs next to nothing, but nobody knows which row and which column hold.
- **The limit was no idle guess.** VL2's net lay 0.033 behind and did lose by about 68. A net beyond the limit may well lose, and then the first 400 pairs say so.

**So every net that passes the look plays the first 400 pairs. Below +10 the test ends as before.** The word is then NOT CAUGHT UP if the loss lies more than 0.015 behind, and STOP otherwise. Both leave the line its net. From +10 on the loss plays no part. It is reported with its interval, and a net just beyond the limit may be level: the name is a hint, no finding.

The chances and the worth in this amendment never counted the limit, so they stand.

### The look

**After generation 200 of the 400** the tool compares the new net with the line, without a game and without the card: each time the averaged net after a generation against the line's own averaged net of the same generation, on the same held-out rows, over the last 10 generations. If the new net's policy loss lies more than **0.14** nats above, **the training ends** and the word is NOT CAUGHT UP.

- **Where 0.14 comes from.** The gap has to fall to about 0.015 in the second half: with the advantage of 0.025 a net that leads by +20 reads 0.006 to 0.020 behind, by the three ratios above [C]. Carried on by power laws, BN's two gaps shrink to 0.40 to 0.65 of their size between windows 200 and 400 [C], and the drop of the rate then takes off 0.015 (BN after 18 windows [C]) to 0.060 nats (the line's own two cuts took off 0.066 together [M], with other rows and showings). With both spread evenly over these ranges the chance to catch up is [C]:

| Behind at the look, nats | 0.06 | 0.08 | 0.09 | 0.10 | 0.12 | 0.14 | 0.16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chance to end within 0.015 | 94% | 73% | 62% | 50% | 27% | 11% | 3% |
| Chance to end where a lead of +20 reads, over the three ratios and the error of the advantage | 85% | 68% | 58% | 48% | 29% | 15% | 6% |

- The second half costs 2.6 to 4.5 hours of the card. That is worth paying from a chance of 2% (a line that hardly grows) to 17% (growth 81) on [C]. By both rows 0.14 lies between.
- **It will hardly ever act.** For 384 × 8 BN's curves foretell between 0.04 and 0.08 at the look [C]. It guards against a training that goes wrong. A study of today proposed 0.09; from there the net still has better than an even chance, so I do not follow it.
- **Whether the net ends within 0.015 nobody knows.** The forecasts made today run from 8% to 99% for a miss, because BN's nets had only 18 generations at the low rate. That is one more reason not to let this limit decide.

### No generation is left out for a shared game

**The registered sentence would throw away a quarter of the rows.** An opening line that ends a move later is now and then played twice in the same way, and both generations then hold the same game. I counted the ids: 48 times in generations 400 to 638, with 917,617 different games, one came back that an earlier generation held already, with at most 8 rows each. The sentence would leave out 42 of these 239 generations [M]; in BN's 75 it left out four. It grows faster than the number of generations: in 400 about 135 games come back, and about 109 generations would go [C].

So all 400 generations train, and the few rows of such a game are shown once for each generation that holds it. A game is held out or trained on by its id, so it is on the same side everywhere. The plan lists these games by name. Every other shared game is still refused, and so are two generations with more than 3 games in common, because then one is a copy of the other.

### After a switch: each row once

**A record that switches the line to this net shows each row once,** because this test says nothing about two showings. The line shows each row twice today.

- **A larger net has led only where each row was shown once:** by 0.0365 nats in BN. With two showings VL2's lead was 0.011 on average and 0.003 at its end, and GR's grown net was worse by 0.0041 [M]. These differ in more than the showings, so it is a warning, no proof.
- **The running line cannot change its showings.** `learn.py` refuses a generation that was shown more often than the setting says, after the training and before the seal. The new net starts a lineage of its own, as it does in this test, and there one showing is allowed from the first generation on.
- **Half as many updates at the same rate also act like a lower rate,** which the owner has declined for the line. So the new record sets rate and showings together, and asks him.
- **The cost falls too:** 1.03 to 1.09 of today's generation instead of 1.10 to 1.16 [C]. The line of the match does not count that, because our net could be shown its rows once as well.
- A record that wants two showings has to show first that the lead survives them, on held-out rows.

### 384 × 5 is no part of this test

[#2194](2026-12-23-two-link-nets.md#withdrawn-on-2026-12-24-no-net-of-this-run-trains) withdrew the small nets and left a proposal: this test could train 384 × 5 in place of 384 × 8, because that net is the better buy. **If a net could be taken as it is, I agree, by BN's ratio of loss to Elo. But only a test can say yes, and through this one 384 × 8 is worth more.**

| Net | Lead expected in the direct match | Worth if taken without a test, at a growth of 81 | Passes +20 | Worth through this test, at a growth of 59 | 81 | 103 | 160 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 384 × 5 | 9 | +5.2 | 16% | +1.5 | +1.5 | +1.5 | +1.6 |
| 384 × 5 | 19 | +10.2 | 44% | +5.2 | +5.3 | +5.4 | +5.6 |
| 384 × 8 | 22 | +2.6 | 55% | +3.4 | +2.1 | +0.9 | −2.3 |
| 384 × 8 | 44 | +13.6 | 98% | +15.4 | +13.2 | +11.0 | +5.4 |

The leads are #2194's, the first of each net by BN's ratio, the second by VL2's. Its scale is a little lower than this record's, which expects 26 of 384 × 8. The worth is again Elo against Stockfish after two weeks [C]. The cost of 384 × 5 (0.97 to 1.01) is calculated, never timed.

- **This match cannot see 384 × 5.** A lead of 9 to 19 is hardly more than the luck of one training (10) and the error of 1,600 pairs (5.5).
- **Its worth does not depend on the growth of the line,** because it costs no more than our net. So the reading at 975 says nothing about when to test it.
- **384 × 8 is ahead by both ratios up to a reading of about +55.** Near +70 384 × 5 is a little ahead by BN's ratio, and 384 × 8 is well ahead by VL2's.
- Training both would take about three quarters of the training hours again. Whoever wants 384 × 5 needs a record of its own, with a test that can see such a lead.

### The tool

It uses BN's tool as it is for the training, the losses, the match and the recount, and `costcell.py` for the rule. Its steps, in this order: `plan` (rows, net, openings), `settings`, `setup`, `due` (the reading and the costs; without DUE nothing trains), `trial`, `train` up to the look, `train` to the end, `score`, `match --part first`, `match --part rest`, `read`. **The deciding command stays the one registered.** Its first lines say how to give each step.

- **`plan` and `setup` need only the processor and can run while the panel of the reading is played.** `plan` never loads torch. `setup` does, and when it saves the new net torch asks whether there is a card. Under WSL2 that question alone opens the card's device until the process ends, and the GPU gate would refuse the panel's cells. So `setup` hides the card from itself first.
  Tried with the CUDA build of torch 2.10, the line's own code, the registered net and two of the line's real generations, in a sandbox without the card, every opened file traced [M]: before this change `setup` asked for the device once, now never. On the real machine a look at the process's open files (`/proc/<pid>/fd`) must show no `/dev/dxg`; it has not been tried there.
- `setup` hashes every row twice, about an hour for the 400 generations [C, from the review's 4 to 5.5 s for each]. The panel plays at equal searches, so this can only slow it. `setup` and `train` write a small `tb` folder into the folder they are started in, so that one must be writable.
- `due` writes once and for good. It therefore wants either the cost cell's file (`--costs`) or the word that there is none (`--no-costs`).
- `plan` takes each generation from the link that played it. By now the rows lie in links of LL, of LM and, from generation 856 on, of [LO](2026-12-24-rl-long-line-newer-pin.md), so all three names are given. If one is missing, it refuses.
- The openings are the lines after the first 400 of BN's own book of 2,400, which avoids the training books and those of the panels. BN's match used the first 400.
- **Tried on the CPU [M]:** a small net (64 × 2) went the whole way from `plan` to `read` on 24,099 real rows, whole games from generations 612 to 619, with the stop at the look. On the line's real folders `plan` found the rows of all generations from 576 to 649 and five shared games.
  The match has no setting that differs from the panel's, and the training none that differs from what the line sealed with generation 649.
  The registered net itself (23.3M learned numbers) was set up and trained one shortened generation with the registered settings. The match runner played six short pairs twice, as the trial and as the first part, and the reader took both.
- **Not checked, because no CPU can:** time and memory of the training of 384 × 8 on the card, and the match at its real size.
- `tests/test_catch_up_tool.py` sends a tiny net through the whole tool and plants a fault for each check. [`amend.py`](source/2026-12-24-catch-up-larger-net/amend.py.txt) holds every calculated number of this section, with [BN's gaps](source/2026-12-24-catch-up-larger-net/bn_behind.json).

## Note of 2026-12-25, before the reading at 975: other jobs on the card, and a shorter setup

**Written while the long line was at generation 901: no game of the reading's panel had been played, and nothing had trained.** Net, rows, rates, seeds, openings, limits and words stay as they are.

Jobs of another project now take nearly all of the card's memory for some minutes at a time, several times a day. This record did not say what the test does then:

- **The training waits for the card,** as long as it takes. If it breaks off, it goes on after the last sealed generation and trains the one in progress again from its start. Nothing that a generation draws depends on the break, so the same net comes out. With a tiny net on the processor, five breaks in the middle of generations left every net the same, byte for byte [M]. On the card this has not been tried.
- **A part of the match that breaks off beside such a job, or is stopped from outside, counts for nothing.** It is laid aside whole and played anew from its first game, with the same openings and the same seed. The test never reads the results of its games, so none can drop out because it was long, or because it was lost.
- **New: such a try is not counted.** The tool gives a part up after two tries without a result. That was meant for faults of our own, and for those it stays. **If the card's memory runs out and nobody else was seen on the card, that counts as our own fault.**
- **How another job is known:** the bank's driver, which is not on main, looks who holds the card several times a minute and again after a failure. It lays aside only the try that it has just begun itself. After three such breaks in a row it raises an alarm and goes on.
- **A person could look before stopping a part,** because the match runner's own log shows a running score. Whoever stops a part must not have looked at it. The tool refuses to lay a part aside once all its games are finished, and for every part begun anew `read` gives the reason and the number of finished games.

**`setup` takes minutes instead of an hour.** It read every row twice. The new step `hash` reads each generation once, slowly, while the line still plays, and compares it with the digest that its collect sealed. `setup` then only asks whether the files are still the same, and reads itself what `hash` has not read. The training compares each generation again right before it uses it, as before.

**The rows take about 69 GiB on the disk** [C, from five measured generations]. The 51 GB above are their content.

**No part of this test** are the changes that studies of today propose for a net that catches up: a value weight of 1.0 with half of the value target from the stored search, an extra output that names the piece on every square, blocks of unequal size, and 384 × 5. Each is another net or another training and needs a record of its own.

## The costs, read

**Not read (2026-12-26).** The cost cell was not played before the reading, and since the test is NOT DUE nothing waits for it. Run WC reads 1.23 [1.18, 1.28] for 384 × 8 on a quiet machine; by the decision below that does not count here.

*Before the panel stood here:* Open. If the cost cell is not played before the panel, the cost is 1.16 and the line of the match **+25**, as the amendment says. *Decided on 2026-12-25, before the panel:* the ratio of run WC, below, does not count here.

**Note of 2026-12-25. It changes nothing above.** [Run WC](2026-12-25-wider-net-cost.md) is to time 384 × 8 too, beside 384 × 5 and 384 × 6, on whole games that are the same for every net. This section takes the numbers of this record's own cell. If WC is played and this cell is not, whether WC's ratio may stand here is for an amendment, made before the reading at 975.

## Verdict

**NOT DUE (2026-12-26).** [The long line's reading at generation 975](2026-12-24-rl-long-line-newer-pin.md#the-reading-at-a-975) is +128.3 Elo [107.4, 149.2] at 256 searches. The threshold, fixed before that panel, was +70: from there on there is no test and no switch. No net was trained, and no game was played.

- **It does not say that a larger net is no better.** It says that the line grows too fast at present for our measured lead to pay for one.
- **Asking again needs a new record.** New since then are the prices of three wider nets by the clock, in [run WC](2026-12-25-wider-net-cost.md#verdict), and how far a net raised on stored games stands behind the line, in [run RM](2026-12-25-route-match.md#verdict).
