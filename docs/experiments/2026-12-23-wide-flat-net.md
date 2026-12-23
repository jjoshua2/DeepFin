# 2026-12-23 · WF · Does a wide, flat net learn more than ours at the same cost?

**Registration, before any training. Not launched.** Someone who did not write this record reviews it, and a coordinator starts it. It changes no run and plays no training games. It trains new nets on rows that are already
banked. **The design of the nets depends on run BTS. The branch for each outcome was written down on 2026-12-23 at 14:56, before any loss of BTS's nets was read;** the first commit of this file holds it.

## Why

- [BN](2026-12-23-bigger-net-stage1.md#verdict-on-2026-12-23) showed that a larger net learns more from the same rows. It did not show that this pays: a generation cost 1.56 times as much.
- [Width is cheaper than depth](2026-12-23-cost-of-net-shapes.md) on the card. With a small smolgen, a net that is 384 wide with 6 blocks should cost what ours costs, and has 1.7 times the numbers in its blocks. **There any real lead is a gain.**
- We have never tried fewer blocks. Four more blocks on a trained net brought nothing ([VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md#verdict-on-2026-12-15), [GR](2026-12-21-grow-12-blocks-replay.md#verdict-on-2026-12-23)).

**Hypothesis.** Trained from new weights on the same rows, each seen once, a net that is wider and flatter than ours, at about the same cost of a generation, has a held-out policy loss lower by at least 0.010 nats, and then plays at least 30 Elo stronger at equal searches.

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
- **`flat` is measured first,** by the card's time, in the same slot, with the tool of the [shapes' record](2026-12-23-cost-of-net-shapes.md). One reading decides. A shape above 1.05 drops out and gets no second try; the next one in the table takes its place. If none is left, `flat` drops out and `big` alone goes on.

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

- **Its line:** `flat` +30, and more if it costs more than ours: 30 + 160 ln `c` (+33 at 1.02, +38 at 1.05). `big` +50.
- **Two matches, so that one lucky seed cannot pass.** First the nets of the first seed. Only if the point estimate reaches the line, the nets of the second seed play another 400 pairs. **GO ON needs the mean of both at or above the line.**

| Outcome | Rule | What follows |
|---|---|---|
| **GO ON** | the first match and the mean of both reach the line | a record of its own for catching up with the main line. If both nets go on, `flat` is taken, because it costs nothing extra; `big` may later play against `flat` |
| **STOP** | the first match or the mean falls short | the lead in loss did not carry over into play |
| **NO WINNER** | no net has won in loss | no match. Our shape stays |
| **INVALID** | a check fails | no reading; find the cause first |

### The chance of a false pass

400 pairs have a standard error of 10.9 Elo. The luck of one training is taken as 10 Elo, as in BN; together 14.8, and 10.5 for the mean of two seeds. A net reaches GO ON, counting the matches alone:

| True lead | 0 | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `flat`, line +33, one match alone | 1.3% | 6% | 19% | 42% | 68% | 88% | 97% |
| **`flat`, both matches** | **0.04%** | 0.9% | 7% | 28% | 61% | 86% | 96% |
| **`big`, line +50, both matches** | 0.00% | 0.00% | 0.1% | 2% | 12% | 37% | 70% |

- **Two nets without any true lead pass together in at most 0.1% of cases,** also at the lowest line of +30 (0.13% for one net). With one match it would be 2.2%.
- The rule in loss comes on top and makes a false pass rarer still. It is not counted, because a lucky training is lucky in both.
- **The price of this:** a true +30 passes in only 28% of cases. That is meant: a lead that small is not worth a change of the main line's net.

**Guess, before the run:** `flat` wins in loss with a chance of 35% and goes on with 15%. `big` wins in loss with 15% and goes on with 7%.
