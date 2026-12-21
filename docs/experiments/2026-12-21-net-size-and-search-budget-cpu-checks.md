# 2026-12-21 · CPU checks · Is the scratch net too small for its targets, and would fewer searches a move do?

**Read on 2026-12-21. Neither question gets GPU time now.**

- **A larger net: not shown to be needed.** The net misses its policy targets by 0.79 nats. Search noise explains about 0.11 of that,
  at most about 0.16. A gap of 0.68 nats remains, but no evidence here says a larger net would close it.
- **Fewer searches: closed as a GPU question.** No budget at about two thirds of today's searches or fewer passed the rule. 64 searches came very close.

These are offline checks on the CPU. No game was played and nothing was trained, so neither is a result about playing strength.

## The two questions

The scratch loop trains a small chess net (256 wide, 8 blocks, 16.0M parameters) on its own games. A quarter of the moves get a full search
of 100 simulations. The policy target is built from that search and stored. The other moves get a fast search of 16.
The current main line is F, from [run VO](2026-12-20-rl-scratch-vo-deeper-collection-second-look.md#verdict-on-2026-12-21).

1. **Is the net too small?** Its policy loss sits about 0.75 nats above the entropy of its targets. That could be search noise, which no net
   can fit, or a real gap in the fit.
2. **Would fewer searches do?** If 64 or 50 searches gave equally good targets, the loop could play more games an hour.

## Rules, written before the searches

**Noise floor.** Search each position 8 times with independent noise. The floor is the entropy of the mean target minus the mean entropy of the
targets. No function of the position can score below it.
- Gap of 0.15 nats or less: size is not the limit now.
- Larger gap: it can be under-fitting, or just the search's improvement over the net. Old stored targets, scored by later nets, are the test.
  If the gap to them stops falling well above the floor, a fit limit exists: size, step size or data.
- Validity: repeated searches must differ from the stored targets by no more than they differ from each other.

**Target quality.** Two yardsticks, on positions where Stockfish has scored every legal move (30,000 nodes a move):
- **E**, the expected Stockfish loss under the target, in win-probability units;
- **NLL**, minus the log of the target's mass on moves within 0.01 of the best.

A budget has **parity** with 100 searches if the upper 95% bound of its change is at most +0.0015 on E and at most +0.10 on NLL. It is
**worse** if a lower bound is above zero. Anything else is **unresolved**. Fast moves use the E margin alone.

All intervals are 95% bootstraps over games. The net is F-447's average, SHA256 `d0d769c6…`. The search code is main at `5b4941eed`, with
line F's settings and 128 boards sharing one tree, as in collection.

## Result 1: policy loss and its noise floor

| Positions | Loss above target entropy (nats) | Noise floor | Gap |
|---|---|---|---|
| **765 from held-out games** (never trained on) | **0.787 [0.733, 0.844]** | **0.106 [0.093, 0.121]** | **0.681 [0.632, 0.735]** |
| 256 from trained games | 0.674 [0.589, 0.764] | 0.114 [0.091, 0.141] | 0.561 [0.485, 0.639] |

The gap is well above 0.15, so the second part of the rule applies. Later nets do move toward old targets, by 0.08 nats in 26 to 36
generations. They drift away from them by more, so the gap to them grows by 0.04 to 0.06. By the rule, a fit limit exists.

**Why size is not the first suspect:**
- **Same rows, equal updates, two sizes.** These are the replay nets of [run VL2](2026-12-12-rl-scratch-gumbel-larger-net-vl.md). The larger
  has 1.75 times the parameters. Larger minus smaller: E +0.0015 [−0.0004, +0.0034]; loss on F-447's targets +0.008 [−0.029, +0.047] nats.
- **Twelve blocks against eight in the loop.** [Run VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md#verdict-on-2026-12-15) read
  −2.49 Elo [−19.54, +14.56] at 100 simulations and +3.10 [−13.19, +19.38] at 256, at equal cost. Not resolved.
- **The net memorises**, see below. That points to generalisation rather than to a lack of room. This is an inference.

## Result 2: target quality by search budget

797 positions from 399 games, four seeds a budget. Changes are against 100 / 16. "FB" returns results after every visit (target batch 1).

| Full / fast searches | Change in E | Change in NLL | NLL at equal sharpness (reported) | Reading | Games an hour (modelled) |
|---|---|---|---|---|---:|
| 200 / 32 | −0.0016 [−0.0033, −0.0001] | +0.02 [−0.12, +0.15] | −0.19 [−0.29, −0.09] | unresolved, E lower | ×0.61 |
| **100 / 16, today** | E = 0.0202 | NLL = 1.86 | 1.63 | – | ×1 |
| 64 / 12 | +0.0002 [−0.0013, +0.0016] | −0.09 [−0.18, +0.01] | +0.05 [−0.02, +0.13] | unresolved | ×1.29 |
| 50 / 8 | +0.0010 [−0.0006, +0.0026] | +0.01 [−0.12, +0.13] | +0.17 [+0.07, +0.28] | unresolved | ×1.51 |
| 32 / 8 | +0.0066 [+0.0042, +0.0092] | +0.08 [−0.07, +0.23] | +0.31 [+0.17, +0.44] | worse | ×1.76 |
| FB 100 / 16 | −0.0002 [−0.0011, +0.0005] | +0.01 [−0.03, +0.06] | +0.01 [−0.03, +0.04] | parity | ×0.93 |
| FB 64 / 12 | +0.0007 [−0.0007, +0.0022] | −0.03 [−0.12, +0.06] | +0.10 [+0.03, +0.17] | unresolved | ×1.23 |
| FB 50 / 8 | +0.0016 [+0.0001, +0.0031] | +0.01 [−0.10, +0.12] | +0.17 [+0.08, +0.27] | worse | ×1.44 |

- Fewer visits make a target softer, and that alone flatters NLL. The equal-sharpness column removes the effect by capping visits at 8 in both.
- **Fast moves** show no trend from 8 to 32 searches. Against 16, the loss of the played move changes by +0.0010 [−0.0017, +0.0038] at 8 and by
  +0.0015 [+0.0001, +0.0030] at 12. So 64 / 12 also fails on its fast moves.
- **A training run could not settle 64 searches either.** The loop's strength has grown by about 160 Elo per e-fold of generations. That model
  gives 64 / 12 about +4 Elo after 48 generations. The loop's panels have a bound of about ±21.

## Two findings that matter beyond these questions

**(a) The net fits its own training rows, not new ones.** On rows F-447 had trained on, it scores 0.112 nats [0.073, 0.152] better than F-439,
which had not seen them (256 rows). On held-out rows of the same generations it is no better: +0.011 [−0.032, +0.053] (196 rows). A falling
training loss is therefore not, by itself, evidence of a better net.

**(b) Targets still improve from 100 to 200 searches.** Expected loss falls by about 8%. This is only just resolved: against eight seeds of the
baseline instead of four it is −0.0015 [−0.0031, +0.0000]. NLL at equal sharpness improves clearly.

- **Deeper collection stays open.** [Run VN](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md#verdict-on-2026-12-20) read 200 / 32
  against 100 / 16 at equal time, with the older search: +15.89 Elo [−5.08, +36.87] at 256 simulations (deciding) and −3.29 [−24.92, +18.34] at 100.
  Its word is NO CLEAR GAIN, and it calls the question open.
- **The growth model is not evidence against it.** The model charges 200 searches about −80 Elo in the long run, for speed alone. It assumes that
  better targets are worth nothing, which is the very thing in question.

## What would reopen each question

- **A larger net.** Train a larger and a same-size net from F's newest net on the same banked window, with equal updates. Compare their
  policy loss on held-out games. Estimated cost: about 0.8 GPU-hours without games, about 2 with a panel. A clearly lower
  held-out loss for the larger net reopens the question. A lower training loss alone does not, because of finding (a).
- **64 searches.** About twice as many positions with Stockfish scores. The number of positions limits the precision, not the number of seeds. This
  needs only the CPU. Parity on E and NLL, with fast moves at 16 or also at parity, reopens it.

## Limits

- **The validity rule failed at first.** With the search's own noise only, repeats differed from each other by 0.093 (total variation) but from the
  stored targets by 0.144. The GPU's rounding also moves the search. Adding evaluator noise of that size gave 0.121 against 0.139, a
  borderline pass, and the table uses it. That noise is modelled, not measured by repeated GPU searches. Without it the floor is 0.088.
- **Four seeds were added after the first look.** 64 searches had missed parity on E by 0.0001. Seeds 5 to 8 for four of the budgets did not change any
  reading. The table shows the planned four seeds.
- **Other additions during the work:** the comparison of two net sizes, the memorisation comparison, and the split of the old-target test into
  movement and drift were not in the first plan.
- **The evidence on size is thin.** The two replay nets were young, about 10,000 updates from scratch. No mature larger net has trained on F's rows.
- **Target quality is not playing strength.** E rewards sharp targets and NLL rewards soft ones. The Stockfish positions come from an older net's games.
- **Rates are modelled** from the collect times of VO and VN. Target batch 1 has no GPU timing yet.

**Bank:** `CPU-CHECKS-C8-C11-20261221`, with the plan, the scripts, every search (visits, values and target by position, game, budget and seed) and
the readouts. SHA256 of its `SHA256SUMS`: `0ff60c890d5e2aac4d1780fc28730710d74430450e6c67a4f161c7bd54a74be1`.
