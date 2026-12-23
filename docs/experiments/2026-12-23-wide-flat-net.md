# 2026-12-23 · WF · Does a wide, flat net learn more than ours at the same cost?

**Registration, before any training. Not launched.** Someone who did not write this record reviews it, and a coordinator starts it. It changes no run and plays no training games. It trains new nets on rows that are already
banked. **The design of the nets depends on run BTS. The branch for each outcome was written down on 2026-12-23 at 14:56, before any loss of BTS's nets was read;** the first commit of this file holds it.

## Why

- [BN](2026-12-23-bigger-net-stage1.md#verdict-on-2026-12-23) showed that a larger net learns more from the same rows. It did not show that this pays: a generation cost 1.56 times as much.
- [Width is cheaper than depth](2026-12-23-cost-of-net-shapes.md) on the card. With a small smolgen, a net that is 384 wide with 6 blocks should cost what ours costs, and has 1.7 times the numbers in its blocks. **There any real lead is a gain.**
- We have never tried fewer blocks. Four more blocks on a trained net brought nothing ([VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md#verdict-on-2026-12-15), [GR](2026-12-21-grow-12-blocks-replay.md#verdict-on-2026-12-23)).

**Hypothesis.** Trained from new weights on the same rows, each seen once, a net that is wider and flatter than ours, at about the same cost of a generation, has a held-out policy loss lower by at least 0.010 nats, and then plays stronger at equal searches (line: +24 Elo from 800 pairs).

**What speaks against it.** Two blocks fewer are two steps fewer in which squares can pass information on. In lc0's BT6 most of the growth went into depth.

## The nets

| | `ours` (control) | `flat` | `big` |
|---|---|---|---|
| Width × blocks | 256 × 8 | 384 × 6 | 384 × 8 |
| Smolgen | today's | small (16 / 128 / 64), as BTS's `k` | small |
| Expected cost of a generation `c`, at most | 1 | 1.02 | 1.31 (measured) |
| Question | | does width pay at equal cost? | does it pay to make the net larger as well? |

A head keeps 32 numbers. Everything else is ours.

### The branch: which design

BTS asks whether something cheaper can stand in place of smolgen. Its final `decision.json` decides here:

| BTS ends with | Design | `flat`: the most blocks with `c` at most 1.05, of | `big` |
|---|---|---|---|
| **GO ON for a net with links (`b6`)** | links and gates, as `b6` | 384 × 5, 384 × 4 (expected 1.18, 1.01) | 384 × 6 (1.36) |
| **`k` LOSES** in loss, and no GO ON for a net with links | today's smolgen | 384 × 6, 384 × 5 (expected 1.10, 0.94) | 384 × 8 (1.41) |
| **anything else**: `k` wins, is not shown, or BTS is INVALID | small smolgen | 384 × 6, 384 × 5 (expected 1.02, 0.88) | 384 × 8 (1.31) |
| GO ON for `swap` | this run is amended first | | |

- **As long as BTS has no final decision, nothing of this run trains.**
- **`flat` is measured first,** by the card's time, in the same slot, with the tool and the method of the [shapes' record](2026-12-23-cost-of-net-shapes.md): `c` = 0.82 × time per search + 0.18 × time per update. The nets of the row above, ours and `k` are measured together. `k` and `big` are known and
  must come out within 3%, else the reading does not count and the cause is looked for. One reading that counts decides. A shape above 1.05 drops out and gets no second try; the next one in the table takes its place. If none is left, `flat` drops out and `big` alone goes on.

## Design

Rows, order, updates, rates, flags, scorer, deciding games, openings and match settings are those of [run BN](2026-12-23-bigger-net-stage1.md): the main line's 71 banked generations between 421 and 495, one pass, 9,606 updates of 512, rate 1e-3 and then 2.5e-4 for the last 18
generations. Seeds are BTS's: 2026122301, 2026122311, 2026122312. A seed fixes the new weights and the order of the rows.

**The control:** `ours` with the first seed is BN's `small`, with the later seeds BTS's `ours`, if BTS trained it. It is read where it lies and not trained again.

## Step 1: which net learns more

**D** = the net's held-out policy loss minus ours, as in BTS: the same rows, the same interval, averaged over the seeds. **`big` starts 0.020 behind:** its D is counted 0.020 higher, because it costs more. After that both nets go by the same rule:

1. **One seed each.** A net with a counted D of +0.010 or more has lost and gets no second seed.
2. **A second seed** of ours and of every net that is left.

| Word, from two seeds | When, for the counted D |
|---|---|
| **WINS** | at most −0.010, its interval below zero, and the value loss not worse by more than 0.003 |
| **LOSES** | the interval above zero |
| in between | everything else. If no net has won: a third seed of it and of ours. Then WINS by the same rule, or LOSES, or **NOT SHOWN** |

So `flat` needs a lead of 0.010, and `big` one of 0.030.

## Step 2: the matches, which decide

**Every net that has won in loss plays ours,** 256 searches each, 400 opening pairs with both colours, with BN's runner, settings, openings and checks.

**Every match that is owed a second time is played by the nets of the second seed,** so one lucky seed cannot pass. The two nets are judged by different rules, because different mistakes are dear:

| | `flat` | `big` |
|---|---|---|
| The dear mistake | to miss a real lead, because it costs nothing extra | to adopt a net that does not pay |
| First match, seed 1: go on to the second from | +10 | +50 |
| Second match, seed 2: **GO ON** when | both matches pooled (800 pairs) give **at least +24**, and their interval lies above zero | both pooled give **at least +50**, and their interval lies above zero |

- The pooled result counts all 800 pairs of both matches. Its interval is that of the games alone, about ±15 Elo.
- Both matches use the same 400 openings, with other seeds.
- **`flat` gets no surcharge for its cost.** At the highest `c` that is allowed, 1.05, it needs a direct lead of about 7 to 10 Elo after one pass. The line is above that.

| Outcome | Rule | What follows |
|---|---|---|
| **GO ON** | the rule above | a record of its own for catching up with the main line. If both nets go on, `flat` is taken, because it costs nothing extra; `big` may later play against `flat` |
| **STOP** | the first match or both together fall short | the lead in loss did not carry over into play |
| **NO WINNER** | no net has won in loss | no match. Our shape stays |
| **INVALID** | a check fails | no reading; find the cause first |

### The chance of a false pass

400 pairs have a standard error of 10.9 Elo. The luck of one training is taken as 10 Elo, as in BN; together 14.8, and 10.5 for the mean of two seeds. A net reaches GO ON, counting the matches alone:

| True lead | 0 | +15 | +30 | +45 | +60 |
|---|---:|---:|---:|---:|---:|
| **`flat`: +10, then pooled +24** | **1.0%** | 19% | **70%** | 97% | 99.9% |
| **`big`: +50, then pooled +50** | 0.00% | 0.02% | 2% | 23% | 70% |

- **Two nets without any true lead: one of them passes in 1.0% of cases.** All of it comes from `flat`.
- **Why +24 and not +20.** Two aims were set for `flat` before the lines: a net without a lead passes in at most about 1%, and a true +30 in at least 70%. Pooled +20 gives 2.5% and 80%, so it misses the first aim. +24 is the lowest whole line that keeps it. +25 gives 0.8% and 67%, and misses the second.
- The line of the first match hardly matters to these numbers. With +10 a net without a true lead plays the second match in 25% of cases, with 0 in 50%.
- **The luck of a training, 10 Elo, is an assumption and not a measurement.** With 5 Elo the two numbers for `flat` are 0.2% and 75%, with 15 Elo 3.1% and 65%. If BTS's second seeds give a better number before this run starts, it goes into this table. **The lines do not move.**
- The rule in loss comes on top and makes a false pass rarer still. It is not counted, because a lucky training is lucky in both.

## How the run goes

1. **Before the slot,** on the CPU: this record and its tool are on main, BTS has its final decision, the untrained nets are made, and the chain is proven with tiny nets.
2. **In the slot:** the shapes' cost, a short trial of the match with two tiny nets, the first seeds of both nets, losses, second seeds, losses, matches, reading. Every step goes on after a stop.

**The nets of a round train beside each other,** through [`side_by_side.py`](2026-12-23-nets-side-by-side.md), at most three. In its cell on the card, nets trained that way ended on the same bits as alone. The rules of BTS's [amendment](2026-12-23-small-bt6.md) hold here too: a net that fails does not touch the others and then goes on alone.

**The recorded training pass** ([its record](2026-12-23-recorded-training-pass.md)) may be used for all nets of this run, if its second timing on the card passes before the first net is set up. It has been shown on the card that a net trained that way ends on equal bits, so the result does not depend on it, only the time. The choice is sealed before the first setup, and the reading says which net was trained how.

**Tools.** BTS's and BN's tools are taken as they are. The run's own tool replaces only what the shapes and the rule above force. It comes with this record before the launch.

### Card time

| Path | Steps | Hours |
|---|---|---:|
| **both nets lose at once** | shapes and trial, first seeds, losses | **1.2 to 2.5** |
| no winner after three seeds, no match | the same with three rounds of training | 3.3 to 7.2 |
| **`flat` wins and plays both matches** | two rounds of training, two matches | **2.9 to 5.8** |
| both nets win and play all four matches | two rounds of training, four matches | 3.6 to 6.8 |

The lower numbers are for a quiet machine, the upper ones for a full one. A round of two nets beside each other is taken as 1.0 to 2.3 hours, a match as 0.35 to 0.5. If BTS has not trained `ours` with the second seed, the second round has three nets and takes a little longer.

## Confounds

- **The control was trained in earlier runs,** on earlier commits. The order of its rows is compared with the new nets', and a tiny net trained by the old and by the new commit must end on equal bits before the launch.
- **Two things change at once in `flat`:** width and depth. With the small or no smolgen there is a third. This run asks whether the whole net is better than ours, not which part does it. BTS's `k` shows what the small smolgen does alone.
- **One pass over banked rows is not the loop.** The nets do not choose their own games here.
- **The speed is the card's alone.** By the clock it is read in a quiet hour before any net is adopted, also after GO ON.

**Recovery.** The run writes only into its own bank. The long line is held for the slot and goes on from its last generation.

**Guess, before the run:** `flat` wins in loss with a chance of 35% and goes on with 15%. `big` wins in loss with 15% and goes on with 7%.

## Verdict

Open.
