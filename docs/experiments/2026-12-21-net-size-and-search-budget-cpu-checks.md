# 2026-12-21 · CPU checks · Is the scratch net too small for its targets, and would fewer searches a move do?

**Read on 2026-12-21. Neither question gets GPU time now.**

- **A larger net: no GPU arm now, and the size question stays open.** The net misses its policy targets by 0.79 nats. Search noise explains
  about 0.11 of that, and 0.20 with every upward correction. By the rule below the rest means that some fit limit exists. These checks cannot
  say whether it is size. Spending no GPU time on it now is a choice of priority, not a finding.
- **Fewer searches: closed as a GPU question.** No budget at about two thirds of today's searches or fewer passed the rule. 64 searches came very close.

These are offline checks on the CPU. No game was played and nothing was trained, so neither is a result about playing strength.

## The two questions

The scratch loop trains a small chess net (256 wide, 8 blocks, 16.0M parameters) on its own games. A quarter of the moves get a full search
of 100 simulations. The policy target is built from that search and stored. The other moves get a fast search of 16.
The current main line is F, from [run VO](2026-12-20-rl-scratch-vo-deeper-collection-second-look.md#verdict-on-2026-12-21).

1. **Is the net too small?** Its policy loss sits about 0.75 nats above the entropy of its targets. That could be search noise, which no net
   can fit, or a real gap in the fit.
2. **Would fewer searches do?** If 64 or 50 searches gave equally good targets, the loop could play more games an hour.

## Rules, written before the main searches

**Noise floor.** Search each position 8 times with independent noise. The floor is the entropy of the mean target minus the mean entropy of the
targets. No function of the position can score below it.
- Gap of 0.15 nats or less: size is not the limit now.
- Larger gap: it can be under-fitting, or just the search's improvement over the net. Old stored targets, scored by later nets, are the test.
  If the gap to them stops falling well above the floor, a fit limit exists: size, step size or data.
- Validity: repeated searches must differ from the stored targets by no more than they differ from each other.

**Value.** The outcome's own noise cannot be measured this way. Planned readings: the spread of the search value, and squared errors against outcomes.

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

768 held-out positions were drawn. Three are left out because at least one of their searches ended without storing statistics.

**How the floor was estimated.** With few repeats the plain estimate is too low: 0.090 at 8. The table extrapolates it from 4 and 8 repeats. A
leave-one-out predictor gives 0.136 as an upper estimate. Two things raise the noise in training a little: the stored targets scatter more than
these repeats (×1.20), and the training window mixes the targets of two nets (×1.23). Scaled for both, 0.106 becomes 0.16 and 0.136 becomes 0.20.
All of these are far below 0.79.

**By the rule, a fit limit exists.** The gap is above 0.15. Later nets move toward old targets, by 0.08 nats in 26 to 36 generations, but drift away
from them by more, so the gap to them grows by 0.04 to 0.06. Two cautions apply:
- The target is built from the net's own prior, so a gap remains at any size.
- A net can also move away from old 100-search targets because it has improved.

**The memorised part is small.** About 0.12 of the 0.68 is missing on trained rows, see finding (a). The other 0.56 is there on trained rows too. It can be the
search's lead over the prior, small steps with one or two passes a row, or a lack of room. This check cannot tell them apart.

### What is known about size

No test so far could show whether size limits today's net.

- **[Run VL2](2026-12-12-rl-scratch-gumbel-larger-net-vl.md): two sizes, same rows, equal updates, but young nets.** The larger has 1.75 times the
  parameters. Larger minus smaller: E +0.0015 [−0.0004, +0.0034]; loss on F-447's targets +0.008 [−0.029, +0.047] nats. Both nets were about 10,000
  updates old. At the smaller size, F-447 is better than the small one by 0.020 in E, and by 0.65 nats on those targets, which are its own. So room was not the limit at
  that age, and equal results say nothing about a mature net. That run's record says the same: its comparison says "nothing" about the larger
  net, and the question "is not answered by this run".
- **[Run VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md#verdict-on-2026-12-15): a mature net grown from 8 to 12 blocks, about even in play.** At
  equal cost, 31 generations of the grown line against 36 of the eight-block line read −2.49 Elo [−19.54, +14.56] at 100 simulations and +3.10
  [−13.19, +19.38] at 256. This covers strength at equal cost over that horizon, with the growth step included. It does not cover a longer
  horizon, an equal training history, the corrected search, or a net as old as F-447: it started from generation 151. A gain of up to about
  +19 at 256 stays open.
- **A gain that appears only in a mature, larger net is not excluded.** The current size is still improving: E fell by 0.0022 [0.0008, 0.0037] from F-401 to F-447.

### Value

- Squared error against outcomes, held-out positions: 0.610 [0.562, 0.662] for the net and 0.559 [0.514, 0.608] for one search's value. The difference is
  0.051 [0.032, 0.072]. The net misses at least that much. Between seeds the search value spreads by 0.03.
- **A lead that favours the larger net.** In the VL2 pair its value error against Stockfish is smaller: −0.0109 [−0.020, −0.002], p about 0.015,
  unadjusted, one of four readings of that pair. On game outcomes the pair shows no such gain: +0.010 [−0.009, +0.029] in squared error. It is a lead, not a
  finding, and these are the same young nets.
- F's value error against Stockfish did not change from F-401 to F-447: 0.000 [−0.008, +0.008].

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

- Fewer visits make a target softer, and that alone flatters NLL. The equal-sharpness column reduces this by capping visits at 8 in both arms. It does
  not remove it: the entropies still run from 0.51 at 200 searches to 0.46 at 50. Scaling whole targets to equal entropy instead gives
  −0.11 [−0.24, +0.02] for 200 searches.
- **Fast moves** show no trend from 8 to 32 searches. Against 16, the loss of the played move changes by +0.0010 [−0.0017, +0.0038] at 8 and by
  +0.0015 [+0.0001, +0.0030] at 12. So 64 / 12 also fails on its fast moves.
- **A training run could not settle 64 searches either.** The loop's panels have a bound of about ±21 Elo. The growth model below expects +4 after 48 generations.

**The growth model, for speed alone.** Strength grows by about 160 Elo each time the number of generations grows by a factor of e. This is a fit from an
unpublished design note. It agrees with [run VM](2026-12-17-rl-scratch-vm-main-line.md#verdict-on-2026-12-18), where it gives +57 and the panel read +59.92.

| Full / fast searches | After 48 generations | Long run |
|---|---:|---:|
| 64 / 12 | +4 | +41 |
| 50 / 8 | +8 | +66 |
| 200 / 32 | −6 | −80 |

The model gives target quality no value. So neither its plus figures nor its minus figures are evidence about strength.

## Two findings that matter beyond these questions

**(a) Over eight generations the net improved on its own training rows, and not on new ones.** On rows F-447 had trained on, it scores 0.112 nats
[0.073, 0.152] better than F-439, which had not seen them (256 rows). On held-out rows of the same generations it is no better: +0.011 [−0.032, +0.053] (196
rows). A falling training loss is therefore not, by itself, evidence of a better net. Over longer spans new rows do improve: F-447 is better
than F-431 by 0.035 nats [0.010, 0.059] on all 768 held-out rows.

**(b) Targets probably still improve from 100 to 200 searches.** Expected loss falls by about 8%. By the rule this is unresolved, and against eight
seeds of the baseline instead of four the bound is at zero: −0.0015 [−0.0031, +0.0000]. Two other readings point the same way: FB at 200 / 32 (−0.0019
[−0.0035, −0.0004], two seeds) and NLL at equal sharpness, as far as that correction holds.

- **Deeper collection stays open.** [Run VN](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md#verdict-on-2026-12-20) read 200 / 32
  against 100 / 16 at equal time, with the older search: +15.89 Elo [−5.08, +36.87] at 256 simulations (deciding) and −3.29 [−24.92, +18.34] at 100.
  Its word is NO CLEAR GAIN, and it calls the question open.
- **The model's −80 is not evidence against it.** The model charges for speed and assumes that better targets are worth nothing, which is the very
  thing in question.

## What would reopen each question

- **A larger net: a test on a mature net.** Start from F-423. Grow a copy to 12 blocks with the existing growth tool, which keeps the function. Train the copy and the
  eight-block original on F's banked generations 424 to 447, with equal updates. F-423 has never seen those rows. Compare the policy loss on their
  held-out games, and the value error. Estimated cost: about 1.5 GPU-hours for both arms, at the pace of VL2's replays, and about 0.5 more for a direct
  match of 800 pairs. A clearly lower held-out loss for the larger net reopens the question. A lower training loss alone does not, because of finding (a).
- **64 searches.** About twice as many positions with Stockfish scores. The number of positions limits the precision, not the number of seeds. This
  needs only the CPU. Parity on E and NLL, with fast moves at 16 or also at parity, reopens it.

## Limits

- **The validity rule was not passed.** It was tried three times, by total variation to the stored targets against that between repeats. Without
  tablebase probes: 0.154 against 0.086. With them: 0.144 against 0.093. With evaluator noise added: 0.139 against 0.121, a difference of 0.018
  [0.000, 0.038], which is a narrow failure. The table uses the last version. The noise was sized from a separate comparison of GPU and CPU outputs, not
  tuned to pass. It is modelled, not measured by repeated GPU searches. The scaling of the floor above allows for the mismatch, and the conclusion does not depend on it.
- **When the rules were written.** The plan was created at 15:20:03, just before the first validity searches. The time it states, 15:25, is wrong. It was
  extended later, so file times cannot prove its first wording. The searches behind both results began after 15:47.
- **Four seeds were added after the first look.** 64 searches had missed parity on E by 0.0001. Seeds 5 to 8 for four of the budgets did not change any
  reading. The table shows the planned four seeds.
- **Other additions during the work:** the comparison of two net sizes, the memorisation comparison, and the split of the old-target test into
  movement and drift were not in the first plan.
- **Target quality is not playing strength.** E rewards sharp targets and NLL rewards soft ones. The Stockfish positions come from an older net's games.
- **Rates are modelled** from the collect times of VO and VN. Target batch 1 has no GPU timing yet.

**Bank:** `operations/CPU-CHECKS-C8-C11-20261221`, with the plan, the scripts, every search (visits, values and target by position, game, budget and seed) and
the readouts. SHA256 of its `SHA256SUMS`: `0ff60c890d5e2aac4d1780fc28730710d74430450e6c67a4f161c7bd54a74be1`. The readings added after review are in its
`addendum` folder; SHA256 of that folder's `SHA256SUMS`: `7628567cfd214d5a9332264e7b127e9fafec4170a4f33da578bec9169f9b6b41`.
