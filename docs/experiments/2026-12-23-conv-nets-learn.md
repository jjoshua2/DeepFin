# 2026-12-23 · CV · Do two small convolutional nets learn enough to pay for their speed?

**Draft of a registration. Not launched, and it cannot be launched yet.** Three things are missing: the test of the compiled forward, the code of the two nets, and this run's tool. The rule below is written before any of these nets has trained. Someone who did not write this record reviews it, and a coordinator starts it.
It trains new nets on rows that are already banked. It changes no run and plays no training games.

## Why

- [The forward test](2026-12-23-faster-self-play-forward.md#verdict) read GO ON for two convolutional shapes: 6 × 224 gave 2.92 times as many rows a second as our net, 12 × 160 gave 2.55 times. The rule of that test asks for this run.
- Both were untrained. Nobody knows what they learn from our rows.

**Hypothesis, for each net by itself.** Trained from new weights on the same rows, each seen once, it is weaker than ours at equal searches, but by less than its speed is worth, and it is stronger than ours at equal time.

**What speaks against it**

- **The nets are small:** 7.2M learned numbers against 16.0M. In the blocks alone they have more than ours (about 5.5M against 3.7M); the rest of ours is mostly smolgen.
- **A convolution sees one square further in each layer.** Bishops, rooks and queens act across the whole board. Attention sees it at once.
- **Smaller has not been better here.** BTS's `k`, with half of our numbers, was behind by 0.012 nats in policy, and BN's larger net was ahead by 0.037.
- **The speed may not reach the games.** A model of play gives 1.07 to 1.26 times as many generations a day for 6 × 224 on a quiet machine. The first estimate, 1.31 to 1.49, is probably too high.

## What must come first

1. **The compiled forward has its verdict.** If our own net can be played compiled, that is the net to beat, and the speeds below are taken against it. At the two batch sizes that were timed, 6 × 224 is then only 1.3 to 1.5 times as fast on the card, and 12 × 160 1.1 to 1.3 times.
2. **The nets exist in the package,** off by default, with their own review:
   - **Batch norm.** The measured speed takes it as folded into the weights for play. Our weight averaging refuses nets with batch norm. So the averaged net needs its statistics worked out anew, from a fixed set of training rows, before it is scored or plays. Another norm would not be folded and would cost speed; then the speed is measured again.
   - The folded net and the unfolded one must give the same answers, and training must run in bf16 without a fallback.
3. **The clock.** [BN's cell](2026-12-23-bigger-net-stage1.md#the-five-shapes) for untrained nets, 768 short games a net, twice in turn, in a quiet hour: ours in its fastest allowed form, and both shapes. It gives `t`, the time per search against ours. The training of one generation gives `u`, the time per update. As in BTS, a generation costs `c = 0.82 t + 0.18 u`.

**A net with `c` above 0.90 is not trained.** Its speed is then worth less than 17 Elo in the long run (160 ln 1/`c`), the least that the forward test asked for. If that holds for both, the run ends with **TOO LITTLE SPEED**.

## The nets

| | `ours` (control) | `c6` | `c12` |
|---|---|---|---|
| Trunk | 256 × 8, attention with smolgen | 6 blocks × 224 channels | 12 blocks × 160 channels |
| Learned numbers | 16.0M | 7.2M | 7.2M |
| Rows a second, untrained, six processes | 1 | 2.92 | 2.55 |

A block is two 3 × 3 convolutions with batch norm around which the input is added. In every second block the mean and the maximum of a quarter of the channels go back into all of them. Input and heads are ours.

## Design

Rows, order, updates, rates, flags, scorer and held-out games are those of [run BTS](2026-12-23-small-bt6.md#design): 71 banked generations between 421 and 495, one pass, 9,606 updates of 512. Seeds are BTS's: 2026122301, 2026122311, 2026122312.

- **The controls are `ours_1`, `ours_2` and `ours_3`,** which BN and BTS have trained. Before anything trains, they are checked as in [run LK](2026-12-23-two-link-nets.md#design): the first generation of each, trained again on this run's code, must end on the sealed hash.
- **Nets of a round train beside each other,** by the rules of [`side_by_side.py`](2026-12-23-nets-side-by-side.md).
- **A net whose training breaks twice in the same generation has lost,** as in WF and LK.

## Step 1: loss

**A shape may be behind in loss, but only by what its speed can pay for.** The largest such lag, `L`, comes from `c` by the most generous conversions that this line has used:

- A cheaper generation is worth 160 ln(1/`c`) Elo in the long run. After one pass it covers a deficit of 320 ln(1/`c`) divided by 1.5 to 2.2 in direct matches ([BN](2026-12-23-bigger-net-stage1.md), [WF](2026-12-23-wide-flat-net.md)).
- 0.0365 nats of policy loss went with 38 Elo in BN. VL2's ratio was twice as many Elo a nat, and with it `L` would be half as large.

| Generations a day | `c` | worth in the long run | deficit it covers now | `L` |
|---:|---:|---:|---:|---:|
| × 1.12 | 0.89 | 18 Elo | 16 to 24 Elo | 0.023 |
| × 1.20 | 0.83 | 29 Elo | 27 to 39 Elo | 0.037 |
| × 1.30 | 0.77 | 42 Elo | 38 to 56 Elo | 0.054 |
| × 1.39 | 0.72 | 53 Elo | 48 to 70 Elo | 0.067 |

The rows from × 1.30 on lie above what the model of play expects. **`L` = 0.00096 × 320 ln(1/`c`) / 1.5.** It is fixed when the clock has been read and before the first training.

D = the shape's held-out policy loss minus ours, on the same rows. The rule has three seeds, as [WF's amendment](2026-12-23-wide-flat-net.md) has it, because one kind of net differs by 0.0043 from seed to seed:

1. **One seed of each.** D of `L` + 0.010 or more: **LOSES**.
2. **The second and third seed of what is left,** beside each other. The interval is taken over the three differences, seed by seed: 4.303 times their standard deviation divided by √3, and 1.96 standard errors over whole games, added in squares.

| Word, from three seeds | When |
|---|---|
| **MAY PLAY** | the mean of D is at most `L` |
| **LOSES** | the whole interval lies above `L` |
| **NOT SHOWN** | everything else; no match |

This is a filter and not a win. The value loss is reported and has no line of its own, because the matches measure both.

## Step 2: matches, which decide

Every shape that may play meets `ours`, with BN's runner, settings, openings and checks: 400 opening pairs with both colours, nets of the first seed; then the same again with the nets of the second seed.

| Match | Searches a move | Question |
|---|---|---|
| **equal time** | ours 256, the shape 256 / `t` | does it play better in the same time? |
| **equal searches** | 256 each | how much worse is each of its games as training material? |

1. **Equal time, first seed.** Below +10 Elo the net **STOPS**.
2. **Equal searches, first seed. Then both matches with the second seed.** Each kind is pooled over 800 pairs, with the interval over the openings.

| Outcome of a net | Rule | What follows |
|---|---|---|
| **GO ON** | equal time: at least +24, interval above zero. **And** equal searches: a deficit of at most 320 ln(1/`c`) / 2.2, the strict end of the table | a record for catching up with the main line |
| **ONLY IN PLAY** | the first holds, the second does not | a faster engine from the same rows, but no net for the loop. Nothing changes without a new record |
| **ONLY IN THE LOOP** | the second holds, the first does not | reported. It would have to show itself in games that it chose itself |
| **STOP** | neither holds, or step 1 ended it | this shape is dropped at our size and time |

**The run as a whole:** NO WINNER if no net goes on. TOO LITTLE SPEED if no net trained. INVALID if a check fails or a match ends twice without a result. If both go on, the one with the better pooled result at equal time is taken.

**Chance of a false pass.** By WF's table, a net that is truly equal at equal time passes the lines of +10 and then +24 in 2.6% of cases, and one that is 30 Elo better in 66%. The second condition makes both smaller. This takes the luck of one training as 10 Elo, which is an assumption.

**What is not decided here.** Both nets learn from games that our net chose. Whether a convolutional net keeps up when it plays its own games, no replay can show.

## Card time

The lower numbers are for a quiet machine, the upper ones for a full one. BTS's pairs of nets took 74, 94 and 106 minutes on a full one; the new nets launch fewer kernels, but loading and copying stay the same.

| Step | Hours |
|---|---:|
| clock and check of the controls | 0.3 to 0.4 |
| first seed of both nets, beside each other | 0.8 to 1.8 |
| losses, each time | 0.1 |
| second and third seed of one net, beside each other | 0.8 to 1.8 |
| both matches of one net, one seed | 0.75 to 1.2 |

| Path | Hours |
|---|---:|
| **the clock says too little speed** | **0.3 to 0.4** |
| **both nets lose with the first seed** | **1.2 to 2.3** |
| one net goes to three seeds, no match | 2.1 to 4.2 |
| **one net goes all the way** | **3.6 to 6.6** |
| both nets go all the way, the longest path | 5.9 to 10.8 |

**Guess, before anything ran:** if the compiled forward works, the clock ends this run with a chance of about two in three. If a net trains, it goes on with a chance of about 10%.

## Confounds and limits

- **The rates and the optimizer are tuned for our net.** A convolutional net may want others. None is tried.
- **`c` rests on untrained nets and short games.** The games of a trained net are longer or shorter. Before any adoption, self-play is timed with the trained net.
- **Equal time holds for self-play's way of asking the card,** many games at once. For one game on a clock the ratio is another.
- **The conversions from loss to Elo** rest on two pairs of nets of our own kind. A convolutional net may turn the same loss into other play. That is why the loss only filters, by the generous ratio.
- **`ours_1` is the control in BN, BTS, WF, LK and here.** Its luck is in all of them.
- **If WF or LK changes our net first,** the controls and the opponent need an amendment before anything trains.

**Recovery.** The run writes only into its own bank. After a stop the same command goes on at the first unfinished step.

## Verdict

Open.
