# 2026-12-23 · BN · Does a clearly larger net learn more from the same rows? Stage 1

**[Verdict on 2026-12-23](#verdict-on-2026-12-23): GO ON, between the two lines, by the lead in loss.** From the same rows and updates the larger net plays better at equal
searches: +37.9 [+16.6, +59.3] Elo. **That it pays for its time is not shown:** it would need more than that.

**Launched 2026-12-23 08:30, read 12:38.** The registration below is unchanged apart from its "Not launched" status. Where it says that nothing has run yet, it speaks of the time
before the launch. It changes no run and plays no training games. It trains two new nets on rows that are already banked.

## Why

- The owner asks why a larger net does not help us, when published work says that larger nets get more out of each position.
- We have never tested it fairly. [VL2](2026-12-12-rl-scratch-gumbel-larger-net-vl.md#the-gate-bring-up-short-decided-2026-12-13-0229)
  trained a net of 28.1M parameters from new weights on 32 generations and fell 51 to 84 Elo short of the main line. **Today's size
  by the same route fell equally short** (−59 and −69), so the route was too short for both. [VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md#verdict-on-2026-12-15)
  and [GR](2026-12-21-grow-12-blocks-replay.md) only added four blocks to a trained net (+38% parameters).
- VL2 showed each row twice, and its large net fitted its own training rows 0.03 to 0.05 nats better than the small one, but new rows
  hardly better. An older test of ours, on other data, found a net of 3.2 times the size 0.039 nats better when each row was seen
  once, 0.013 at three times, and worse at five. So this run shows each row once, and twice as many different rows.

**Hypothesis.** Trained from new weights on the same 5.2M rows, each seen once, the larger net plays clearly better than today's size
at equal searches: by at least half of what it must gain in the end to pay for its cost.

## The two nets

| | `small` | `large` |
|---|---:|---:|
| Width × blocks, heads | 256 × 8, 8 | 384 × 12, 12 |
| Parameters, by unique storage | 16.00M | 32.80M (2.05 times) |
| in smolgen (attention bias made from the position) | 9.57M (60%) | 17.06M (52%) |
| in the blocks themselves | 3.69M (23%) | 12.43M (38%) |
| in the two value heads | 2.16M (13%) | 2.20M (7%) |
| in the rest | 0.57M (4%) | 1.11M (3%) |
| Arithmetic for one position | 1 | 3.0 |

**So "twice the size" is 3.4 times the blocks, which do nearly all the arithmetic, 1.8 times smolgen, and the same value heads.** Every
other setting of the architecture is equal; a head keeps 32 numbers.

## Design

| | |
|---|---|
| Rows | the main line's banked generations 421 to 447 (line F) and 448 to 495 (line A), without 426, 430, 446 and 471: 71 generations, 5.16M rows |
| Left out | each of the four shares one game with a later generation, and the replay refuses a game that two sources hold |
| Not used | line B (its value target is a blend), line H (deeper search) and VO's M (old Q scale): other targets, another distribution |
| Passes | one: each row is presented once, in the order of the generations, about 9,570 updates of 512 rows. VL2 made 10,308 |
| Learning rate | 1e-3 with 500 updates of warm-up; 2.5e-4 for the last 18 generations. VL2 never lowered it |
| Everything else | line A's own settings at generation 495. The tool compares every setting with that generation's manifest and refuses a difference, except for the seed, the learning rate, the passes, and two readings that change no update |
| Seeds | one for each net, the same number: the order of the rows is the same for both |
| Which net plays | the weight average (decay 0.996) after the last generation, as everywhere |

- **How the rate is lowered.** The tool calls the loop's own training phase one generation at a time, as GR did, with the lower rate from
  the 54th on. Optimizer state and weight average carry over. This is not the `replay` command, which cannot resume or change the rate;
  the setup uses that command's own checks and its schedule.
- **It can be stopped between any two generations** and goes on there. The two nets are separate steps.
- **Recovery.** The run writes only into its own bank and reads the main line's rows; it changes no net, no row and no setting of any other run, so nothing has to be put back. After a crash the same command goes on: a net at its first
  unfinished generation, speed and losses from their beginning, the match as described below.

## Readings, in order

1. **Speed.** Both trained nets play 1,536 games of line A's self-play, six processes of 128 boards, in the order small, large, large, small. Searches a second give `t`, the time of
   a search in the large net against the small one. The training logs give `u`, the same for an update. Every reading stores the machine's load before and after it.
2. **Losses** on the held-out games of generations 488 to 495, which no net of this run trained on, after 18, 36, 53 and 71 generations. A-495 is
   scored too, for reference only: the rows carry its own line's judgement, which favours it.
3. **The match, which decides:** large against small, averaged nets, 256 searches each, 400 opening pairs with both colours, search settings of VP's
   panel (`c_scale` 1, fixed Q scale 2.0, temperature 0.1, no noise). VP's panel runner plays only against an engine, so this uses the project's runner for matches
   between our own nets, `arena_standard.py`. The launch check compares the settings of both nets with those that a cell of VP's panel recorded, and the reading compares every search setting
   again. The openings are new: 400 lines that meet neither the training books nor the books of VP's panel and the long line's.
4. **Reported only:** the speed of untrained nets of five shapes (below).

Before the first net trains, two tiny nets play a two-minute trial of the match on the GPU, and the reader checks the result. If that fails, nothing is trained. The runner and all search settings are the real ones, but
it plays 6 pairs with 4 searches, cut at 40 plies. It does not try the memory or the speed of the real match. Before every launch a tiny net also plays a few short games on the CPU with the settings of the speed step, so that a
missing engine or a refused setting shows before the GPU is taken.

**The deciding command:**

```bash
python -IBu bn_tool.py read --run <bank>/run --inputs <bank>/inputs --out <bank>/run/decision.json
```

The tool is [`bn_tool.py.txt`](source/2026-12-23-bigger-net-stage1/bn_tool.py.txt); the bank `BIGGER-NET-20261223` runs a byte-identical copy.

## The rule

**What a larger net must bring.** Its searches and updates are slower, so a generation costs `c = 0.88 t + 0.12 u` times as much (88% of a
generation's time was collection in VGR). By the growth law, about 160 Elo for each factor 2.72 in generations, it must be **`need = 160 ln c`** Elo stronger at
equal searches to make up for the lost generations. With the planned `t` = 1.84 and `u` = 1.73 that is 96.

**The two lines come from the measured speed, by formula:**

- **go on from** `max(30, half of need, rounded to 5)`
- **stop up to** 20 below that

Both nets' speed is measured before the match. The tool then writes both lines to a file, and that file's digest is stored with the match's command before the first game. The reading is INVALID if the
lines or the speed changed after the first game.

**The speed counts only from a quiet machine.** Other work on the processors adds the same seconds to both nets, so the large one looks cheap and the lines fall. Line A made 37,500 to 39,600 searches and
6.4 to 7.8 updates a second in its last quiet generations; the long line, beside other jobs, makes 24,700 to 28,300 and 2.7 to 3.4. So if `small` makes under 33,000 searches or under 6 updates a second, or if the two readings of a net differ by more than
7%, **the lines are at least the planned +50 and +30.** They may still be higher. The reading then says "measured on a full machine", with the load and the direction of the error: the true `t` is probably higher. Other test jobs are asked to pause for
the speed step, but the owner's own programs go on. **Stage 2 does not start on such a number:** the speed is measured again in a quiet hour first.

What the formula gives:

| `t` | 1.5 | 1.6 | **1.84** | 2.0 | 2.2 |
|---|---:|---:|---:|---:|---:|
| need (`u` = 1.73) | 68 | 77 | **96** | 108 | 122 |
| go on from | +35 | +40 | **+50** | +55 | +60 |
| stop up to | +15 | +20 | **+30** | +35 | +40 |

| Outcome | Rule | What follows |
|---|---|---|
| **GO ON** | the match's point estimate is at or above the upper line; or it is between the lines and the large net's policy loss is lower by at least 0.015 nats | stage 2 is registered (below) |
| **STOP** | the point estimate is at or below the lower line; or between the lines without that loss; or **the large net's policy loss is not at least 0.005 lower: then no match is played** | no larger net at our present scale |
| **INVALID** | a check fails | no reading; find the cause first |

### Why not +30

The first draft said +30 to go on and +20 to stop. That cannot be defended for a net that needs about 96.

- Stage 2 would give the large net three to five times the updates of stage 1. If a lead grows with the logarithm of the updates, counted from the first 1,000 to
  2,500, it grows by a factor of 1.5 to 2.2 in that time. This is an assumption; VL2's lead in loss did not grow at all. A lead of +30 would then end between +45 and +66 and fail. A lead of half the
  need can just reach it.
- **Half is still generous, and GO ON is no forecast that the net will pay.** "Can just reach it" holds only if direct Elo count in full. But the need is counted in matches against Stockfish, and direct matches between our nets have shown
  about twice as much. By these numbers a direct lead of about +90 to +130 in stage 1 would be needed. GO ON at +50 says only that the next stage is worth its price.
- Under +30, 400 pairs cannot tell a lead from nothing. So the line never goes below that.
- 0.005 nats for a match is low on purpose: VL2's large net led by 0.011 on average, and by 0.003 at the end, without any gain in Elo.

### What it can resolve

400 pairs give about ±22 Elo (1,600 pairs had a standard error of 5.6). One training run of a net adds luck of its own, taken here as 10 Elo; together one standard error is 15. With the lines at +50 and +30:

| True lead | 0 | 20 | 40 | 60 | 80 |
|---|---:|---:|---:|---:|---:|
| at or above +50 | 0% | 2% | 25% | 75% | 98% |
| between, the loss decides | 2% | 23% | 50% | 23% | 2% |
| at or below +30 | 98% | 75% | 25% | 2% | 0% |

**So the match separates "about nothing" (0 to 20) from "about enough" (60 and more), and nothing finer.** It cannot tell +50 from +30. A result between the lines says only that the lead is
probably between 10 and 70. There the held-out loss decides, because it is the sharper measure of the two, though not one of strength.

### What a STOP says, and what not

- **It says:** from 5.2M rows, a net of twice the size does not gain enough over today's to expect that it pays for its time at our present scale.
- **It does not say** that size never helps us. There is one seed for each net, one shape, and one amount of data. A larger net may need more rows before it leads. The published results are for
  nets trained close to the end.
- **A GO ON is no strength claim** about the main line. Both nets will be far weaker than A-495.

**Guess, before the run:** +10 to +20, and STOP with a chance of about 80%.

## Checks before the reading

Equal updates; the same rows in the same order; the planned rate at the end of every generation; optimizer carried; no held-out row presented; both nets still learned after the 18th generation;
the scorer reproduces the loop's own held-out reading to 0.001; the speed was measured with the nets that play, and the large one was not faster. The match: both
nets' digests on the right seats, the openings' digest, 400 pairs of different openings, no cut or resumed game log, every search setting, at most 1% of games at the ply cap, and a recount that agrees with the result row and the PGN.
A match that ends without a result is played again whole, once, and never resumed.

## Proof on the CPU, before the launch

Two tiny nets (16 wide with 1 block, 48 wide with 2) went through the whole chain with the run's own tool, on one shard of each of eight banked generations of both lines, on 2026-12-23:

- **A stop costs nothing.** A net that was stopped after its first generation and killed inside its seventh, then finished, equals an uninterrupted one in every weight, both the raw net and the average.
- **The rate falls as planned**, from the seventh of eight generations on; optimizer, update count and average carry on.
- **The setup refuses** a game that two sources hold, and a source whose bytes changed.
- Speed, losses, the lines of the rule and the five shapes run to their end. The reading gives no verdict without the match. HOLD and STOP end a step before its next generation.
- The first try of the speed step failed: all four tiny games of one reading were cut before their end, and a collection without a finished game is an error. The real step lets games run to 450 plies. A shape that fails is now
  recorded, and the others go on.

**Not part of this proof: the match and its trial**, because their runner may start only while the GPU is this run's. The review played 12 games with the tool's match command and two tiny nets on the CPU, and the reader read them. On the GPU the
trial at the start of the run is the first use.

## Price

| | GPU minutes, expected (range) |
|---|---:|
| trial of the match with tiny nets | 2 (1 to 4) |
| train `small` | 37 (30 to 72) |
| train `large` | 57 (48 to 96) |
| speed of both, twice | 11 (9 to 18) |
| losses | 4 (2 to 6) |
| match | 21 (17 to 30) |
| five shapes, reported | 7 (6 to 12) |
| **all** | **about 2.3 hours (1.9 to 4.0)** |

The expected times are for a quiet machine. Beside today's other jobs an update takes the long line more than twice as long as it took line A, and the upper ends allow for that.

The rows are read into memory shortly before the gap. The match and everything else that uses the GPU runs only while the long line is held. The line must be held for that time: it loses no generation. It falls behind by about 13 generations at its present pace (22 at the quiet machine's), 4 to 7 Elo by the growth law.

## The five shapes

Untrained nets, 768 games each, cut at 48 plies after the opening so that every process stays full and strength plays no part: 256 × 8, 384 × 8, 256 × 16, 384 × 12, 512 × 8. They show what
depth and width cost here. **They decide nothing.** They also run after a STOP.

| | Parameters | smolgen | blocks |
|---|---:|---:|---:|
| 256 × 8 | 16.0M | 9.6M | 3.7M |
| 384 × 8 | 23.3M | 11.7M | 8.3M |
| 256 × 16 | 28.2M | 18.1M | 7.4M |
| 384 × 12 | 32.8M | 17.1M | 12.4M |
| 512 × 8 | 32.6M | 13.9M | 14.7M |

## Only after GO ON

Both parts need their own record before they start.

**A. Which shape?** Published sources do not compare depth with width, nor sizes of the value head. Smolgen brought +83 Elo at about 4M parameters, and its flattening layer can be replaced by average pooling
for about 0.2 points of policy accuracy ([Chessformer](https://arxiv.org/abs/2605.19091)). So train these on the same rows as `small` and `large`, at about the speed of `large`; the measured speeds fix the exact sizes:

| Shape | Parameters | smolgen / blocks | Question |
|---|---:|---:|---|
| 512 × 8 | 32.6M | 13.9M / 14.7M | wide and shallow |
| 256 × 24 | 40.4M | 26.6M / 11.1M | narrow and deep |
| 384 × 12, pooled smolgen | 27.5M | 11.8M / 12.4M | are the 5.3M parameters of the flattening layer worth anything? |

Pooling saves parameters but hardly any time, because the arithmetic is in the blocks. Putting the saved parameters into the blocks gives 384 × 14 (31.4M), which would be about a seventh slower than `large`. It is the fourth
shape if pooling costs nothing. Read held-out policy and value loss first. Only the best shape plays a match against `large`, and only if its policy loss is at least 0.005 lower. **Price: about 1 GPU hour a shape and
0.45 for the match, 3.5 hours for three.**

**B. Catching up.** The chosen net goes on learning from the long line's new rows, one pass, in the gaps between links: 18,000 to 40,000 more updates, two or three links, 2 to 4 GPU hours. Stop if its loss gap to the line's net has not halved after two links. At a gap of
0.010 nats or less: 1,600 pairs at equal searches and 1,600 at equal time, about 2.3 GPU hours. **The match at equal time decides.**

Part A comes first, because part B would otherwise be paid twice.

## Limits

- The benchmark reads `t` about 4% too low: in VGR it gave 1.21, and the loop itself 1.26, because the last games of a short run leave the GPU half empty. That is 7 Elo less need. The shares 0.88 and 0.12 are VGR's too; line A's last
  generations have 81% collection, 11% updates and 8% that does not depend on the net, which is 6 Elo less than the formula says. The two errors point in opposite directions and cancel within 2 Elo for `t` from 1.5 to 2.2, so the formula stays simple.
- One seed a net. A lucky start can move the result by 10 Elo or more.
- The fall of the learning rate at the end is new for a net from new weights here. It is the same for both.
- The learning rates are today's net's. A larger net may want others. None is tried.
- `need` rests on the growth law. After generation 187 the data cannot tell that law from a rate that dies out.
- The factor two between direct matches and matches against Stockfish is rough (slope 0.50 [0.26, 0.73]) and comes from nets that were close to each other.

## Verdict on 2026-12-23

**GO ON.** Large minus small is **+37.9 [+16.6, +59.3] Elo** at 256 searches each: 381 games won, 125 drawn, 294 lost, in 400 opening pairs.

**The match did not decide this alone.** The lines, sealed before the first game, were +50 to go on and +30 to stop. The result lies between them, and there the held-out policy
loss decides. The large net's is lower by +0.0365 [+0.0322, +0.0408] nats; the rule asks for 0.015. **With a lead under 0.015 the same match would have read STOP.**

- **What is shown.** From the same rows and the same number of updates, each row seen once, the larger net plays better at equal searches. It is the first of our size tests on the
  scratch line that shows this. Only [VL2](2026-12-12-rl-scratch-gumbel-larger-net-vl.md) had asked the same question in play, and did not resolve it. [VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md#verdict-on-2026-12-15)
  compared at equal cost, with fewer updates for the larger net, and [GR](2026-12-21-grow-12-blocks-replay.md#verdict-on-2026-12-23) read the loss only.
- **What is not shown: that it pays.** By its measured speed a generation costs the large net 1.56 times as much, and the tool's need for that is +71. The whole interval lies below
  +71. With the 10 Elo that the registration allows for the luck of one training run it becomes [+9, +67], still below. On a quiet machine the need is probably higher.

The rule, its lines and the meaning of the words were registered before the launch. The sentences of this section were written with the result known.

**Evidence.** [`decision.json`](source/2026-12-23-bigger-net-stage1/decision.json) is the reading as the tool wrote it. [`identity.json`](source/2026-12-23-bigger-net-stage1/identity.json) holds
the hashes of what it rests on, both nets' training losses, the results of all 400 pairs, and the speed of the five shapes. The files themselves are in the bank `BIGGER-NET-20261223`, outside the
repository. The sha256 of `identity.json` is `c9966fcf04c198b6486e252164c7fc6679033c8ca497f8e7574ae87b113a93b8`.

### +71 and +37.9 are not the same currency

- **The opponent.** The need comes from the growth law, which was measured in matches against Stockfish. This match was played directly between the two nets, and direct matches between our nets have shown about twice as much
  (slope 0.50 [0.26, 0.73]). So the need is about **+142 in direct Elo** (97 to 273 over that interval). Or the other way round: +37.9 is worth about +19 against Stockfish (10 to 28).
- **The time.** The need is meant for a net that has caught up with the main line. This match came after one pass from new weights. The registration assumed, without proof, that a lead grows by a factor of 1.5 to 2.2 until
  the end of stage 2. Then about **+64 to +95 in direct Elo** would be needed now, and +44 to +182 over the whole range of the slope.
  The measured +37.9 is below even the +44. The upper end of its interval, +59.3, is not.
- **What the need leaves out.** It only makes up for the lost generations. To play better in the same time, the net must also make up for about 1.6 times fewer searches.

### The speed was measured on a full machine

| | small | large | small / large |
|---|---:|---:|---:|
| Searches a second, first pair | 25,042 | 16,190 | 1.55 |
| Searches a second, second pair | 25,858 | 15,933 | 1.62 |
| **Time per search, `t`** | | | **1.58** |
| Updates a second in the training, `u` | 3.29 | 2.42 | 1.36 |
| **Cost of a generation, `c`** | | | **1.56** |

- **The load stood between 29 and 61** and changed during the readings. Today's net made 25,444 searches a second; on a quiet machine it makes at least 33,000. So the tool used its floor of +50 and +30.
- **The error makes the large net look too cheap.** Other work adds about the same seconds to both nets, so the true `t` is probably higher. Two other readings are higher: 1.84, extrapolated from earlier quiet runs, and 1.75, from the untrained
  nets below. The second was read on the same full machine and says nothing about the load. At the planned cost the need is +96 instead of +71.
- **The floor made the rule stricter here.** The formula alone would have given +35 and +15, and the match alone would have read GO ON.
- **A quiet reading could turn the word.** At the planned 1.84 it stays. From about `t` = 2.1 on (2.15 with the `u` measured here), the formula gives +60 and +40, and this match would be a STOP. So the speed is read again in a quiet hour before any stage 2, as registered.
- **Added later on 2026-12-23: the card alone takes 2.19 times as long** for a search with an untrained net of `large`'s shape ([measurement](2026-12-23-cost-of-net-shapes.md)). That is an upper bound, because it leaves out the players' work on the processor. So the
  true `t` probably lies between about 1.58 and 2.19, and GO ON would have been a STOP from 2.15 on. The word stands as read. The reading by the clock in a quiet hour is still to be made.

### The losses

On 29,940 held-out rows of generations 488 to 495, weight averages:

| After generation | 18 | 36 | 53 | 71 |
|---|---:|---:|---:|---:|
| Policy loss, small | 1.6821 | 1.5348 | 1.4655 | 1.3932 |
| Policy loss, large | 1.6493 | 1.5005 | 1.4360 | 1.3567 |
| **Lead of the large net, policy** | +0.0328 [+0.0291, +0.0366] | +0.0342 [+0.0301, +0.0384] | +0.0295 [+0.0253, +0.0336] | **+0.0365 [+0.0322, +0.0408]** |
| Value loss, small | 0.8899 | 0.8437 | 0.8195 | 0.8008 |
| Value loss, large | 0.8861 | 0.8397 | 0.8221 | 0.8002 |
| **Lead of the large net, value** | +0.0037 [+0.0013, +0.0062] | +0.0040 [+0.0005, +0.0075] | −0.0026 [−0.0066, +0.0015] | **+0.0006 [−0.0035, +0.0046]** |

- **The lead in policy did not fade.** VL2's had shrunk to 0.003 at its end. It is 26% of the small net's distance to A-495, which reads 1.2501.
- **No gain in value is shown at the end.** After 18 and 36 generations the large net led in value too, by 0.004, with both intervals above zero. By generation 53 that lead was gone. A small one is not ruled out: the upper end is 31% of the small net's distance to A-495 (0.7857).
- **The training losses say the same** (not registered, no interval). Each row is new to the net when it is trained on, so they are a second reading on far more rows, of the raw nets. Over the last 18 generations the large net
  led by 0.0328 in policy and was behind by 0.0013 in value. The rows are new, but not all the games: a net has seen other rows of the same games. So the value reading is less clean than the held-out one.

**An observation only, for a later choice of shape.** The two nets have nearly the same value heads (2.16M and 2.20M numbers) and very different trunks (3.4 times the blocks); the policy heads grew too, from 0.47M to 0.95M. The larger net helped the policy all the way, and the value
only in the first half. So something other than the trunk may hold the value back later on: the heads, their halved step, or the noise in the results of games. This run cannot tell these apart. It suggests to ask about the value heads as a question of its own.

### The five shapes, reported only

Untrained nets, 768 short games each, load 39 to 47. One reading each, on the same full machine:

| Shape | 256 × 8 | 384 × 8 | 256 × 16 | 512 × 8 | 384 × 12 |
|---|---:|---:|---:|---:|---:|
| Searches a second | 24,090 | 18,513 | 15,708 | 14,631 | 13,792 |
| Time per search | 1 | 1.30 | 1.53 | 1.65 | 1.75 |

They decide nothing, and the direction of their error is the same.

### The checks, all passed

| Check | Found |
|---|---|
| Generations and updates | 71 and 9,606 in each net, in every generation the planned number |
| Rows | 4,900,947 for each net, the same in the same order, each once |
| Held-out rows presented | none |
| Learning rate | 0.001 up to generation 53, 0.00025 from generation 54 |
| Optimizer | carried in 70 of 71 generations, new in the first |
| Scorer against the loop's own reading | policy and value equal within 1e-7 (limit 0.001) |
| Speed | measured with the two nets that played; the large one was slower |
| Match | first try, whole; 400 different openings; every search setting as in VP's panel; no game cut at 600 plies |
| Lines of the rule | sealed before the first game, and unchanged |
| Files of the bank | unchanged since the launch |

Beyond the registered checks, the Elo and its interval were computed again from the game log without the tool's reader, and agree.

### The run

- **2026-12-23, 08:30 to 12:45**, in one go, at the pin `3e3e72b56`. Training until 11:48, speed until 12:03, losses until 12:06, match 12:07 to 12:38, then the shapes.
- **Cost: 4.3 GPU-hours**, above the registered range of 1.9 to 4.0. The small net trained for 87 minutes (range 30 to 72), the large one for 110 (48 to 96), and the match took 31 (17 to 30).
- **Both nets trained beside other programs, and the load changed.** The comparison holds the rows and the updates equal, not the time. So the load does not touch the losses or the match. It does touch `u` and `t`.
- **The guess before the run was wrong:** it said +10 to +20, and STOP with a chance of about 80%.

### What follows

- **Stage 2 may be registered.** The rule says no more than that. It is no forecast that the larger net will pay, and by the numbers above it is not on course to.
- **First comes the clean speed** in a quiet hour. Then the next step gets a record of its own, with its own threshold.
- **No claim about the main line.** Both nets are far weaker than A-495: their policy losses are 0.143 and 0.107 behind it.
- **One seed for each net, one large shape, one amount of data.**
