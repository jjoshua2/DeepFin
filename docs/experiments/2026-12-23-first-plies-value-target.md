# 2026-12-23 · Which value should the first plies after a corrected start be taught?

**Read 2026-12-23. A measurement on the CPU: no net was trained and nothing in the main line changes.** Two groups that were planned on it, U and U4, are
[dropped](#decision) before any GPU time: by the projection below they would not have reached their mark.

## Question

[Run HS](2026-12-22-hard-starts-replay.md) began games right after Stockfish's better move at our own mistakes (group S) and taught the games' results. The owner proposed a softer
lesson for the first plies after such a start: the average of Stockfish's value and our own. Group U would have been S with that target on the rows less than x plies after the start.
U4 would have shown those rows four times instead of twice. Three things had to be known first: how many such rows there are, how much of the lesson they carry, and which value is right there.

## The rows

S has 135,525 rows from 12,930 start games in 12 generations. Few of them are early, because only plies with a full search are stored (about one in four). "Lesson" is the sum of
result minus the net's raw value, with each row's weight in the loss (one over the square root of its game's rows). Its intervals are 95 %, by game.

| Rows less than x plies after the start | Rows a generation | Share of all rows | Share of S's lesson |
|---:|---:|---:|---:|
| 4 | 1,078 | 1.5 % | 63 % [54, 77] |
| **8** | **2,103** | **3.0 %** | **82 % [71, 98]** |
| 12 | 3,064 | 4.3 % | 89 % [79, 105] |

At x = 8 the marked rows have 4.7 % of the value loss's weight. Expected score of the side that made the better move, on 1,200 of these rows drawn at random:

| Value | Mean |
|---|---:|
| the net's raw value | 0.404 ± 0.007 |
| our search value (100 searches, as stored) | 0.467 ± 0.007 |
| Stockfish at 20,000 nodes, on the scale of our results | 0.501 ± 0.008 |
| result of the game | 0.493 ± 0.013 |

So the results already average about what Stockfish says. A blend removes noise from the lesson but adds no correction.

## Two judges, two answers

Stockfish's values were put on the scale of line F's own results before anything was compared (a logistic fit for each phase of the game, from group T's preparation).

**Judge 1: Stockfish with 1,000,000 nodes,** 300 of the rows, mean distance in expected score [95 %]:

| Value | Distance |
|---|---:|
| the net's raw value | 0.167 [0.151, 0.183] |
| our search value | 0.105 [0.096, 0.115] |
| Stockfish, 2,000 nodes | 0.062 [0.055, 0.071] |
| Stockfish, 5,000 nodes | 0.049 [0.044, 0.055] |
| Stockfish, 20,000 nodes | 0.036 [0.032, 0.041] |
| Stockfish, 100,000 nodes | 0.021 [0.019, 0.024] |
| half 20,000 nodes, half our search value | 0.066 [0.061, 0.072] |

The best share of our own value beside 20,000 nodes is −0.06 [−0.13, +0.02]: none. The average lies about as far off as a label with a tenth of the nodes.

**Judge 2: the results of the games,** all 1,200 rows (1,154 games), squared error against that of Stockfish at 20,000 nodes [95 %, by game]:

| Value | Difference |
|---|---:|
| the net's raw value | +0.0299 [+0.0211, +0.0385] |
| our search value | −0.0029 [−0.0084, +0.0026] |
| **half and half** | **−0.0052 [−0.0081, −0.0024]** |

Here the best share of our own value is 0.59 [0.41, 0.78].

**Neither judge is neutral.**

- The first one is Stockfish itself. Values that share its habits look better to it.
- In the second one our own net plays the game on from the row. Its value knows its own later mistakes, and Stockfish's does not.
- So the first asks for the value of the position, the second for the result that our net will get from it. Which of the two is the better target is open.

**What it says about weak labels.** The owner's worry was that Stockfish at few nodes caps the value head. By the first judge even 2,000 nodes are better than our search. By the
second one, 20,000 nodes are not shown to be better than our search. So nothing here shows that the label's strength is the limit today, but the case against it rests on the first judge
alone. It can also change as the net grows, hence the rule below.

## Why U and U4 are dropped

These are projections from run HS, in proportion to the dose, not measurements. They follow the mean of the target only. That the average is also less noisy than a result is not in them.

- **U − S:** about −0.0007 at S's own starts, where HS resolved ±0.003. Nothing could have been seen.
- **U4 − O** (O is plain self-play)**:** about 1.7 times S's lesson. At S's own starts that would show (about +0.016).
- **At the 596 mistakes that decide, U4 stays far below the mark of +0.010.** S − O of the margin is −0.0001 [−0.0026, +0.0024]. Times 1.7, even the upper end gives only +0.004.
- **The reason:** S raised the value after the better move and after the wrong move alike (+0.0032 and +0.0033 over O). No row of S, U or U4 shows a position after the wrong move. Group T,
  which is planned, has such rows.

## The price of start games

S lost a sixth of its ordinary rows. Its policy loss on held-out ordinary rows is above O's by +0.0034 [+0.0017, +0.0051] after window 8 and +0.0018 [−0.0000, +0.0035] after 12.
P, HS's placebo, lost the same sixth to games that began after sound moves. S − P is +0.0012 [−0.0005, +0.0028] and +0.0009 [−0.0008, +0.0027]. So the lesson itself is not shown to cost
anything. The data cannot separate "fewer ordinary rows" from "start games of any kind".

## Proposed rule for the label's nodes in a live version

**Nodes of a label = 16 times the node count that our net at 256 simulations draws level with, and never below 20,000.** This is a proposal; nothing uses it.

- **Today:** line A scored 0.62 against 1,024 nodes. On [the ladder](2026-12-14-stockfish-ladder-spacing-above-e2500.md) that is level with about 1,320 nodes, so about 21,000 a label.
- **Growth:** from 1,024 to 4,096 nodes the ladder gains 419 Elo. So 100 Elo more of our net ask for about 1.4 times the nodes.
- **Why 16:** it keeps today's 20,000 nodes, whose distance is about a third of our search's. No other factor was tested.
- **Cost at 20,000 nodes:** 0.21 s a label (one core at low priority on a busy machine). A generation with 960 start games has about 1,870 rows at x = 8, so 400 core-seconds.
- **With a full search on each of the first 8 plies** there would be about 7,470 such rows. That costs 5 % more searches, gives 9 % more rows, and takes 1,600 core-seconds of labels.

## What earlier work does and does not show

- **The old loop's stalled value head** (ledger, 2026-08-12, "the SF teacher is not the bottleneck"): the head lay 57.7 cp from the ruler, its Stockfish labels at 200,000 nodes 16.1 cp. So the
  stall is no evidence that the labels were too weak. A later entry of the same day corrects the reading: 31 % of the trained target was our own search value, which was off in a constant
  direction, so part of the gap was an error of the target. That is a mechanism, not a comparison, and the 31 % was kept.
- **A direct comparison in the old loop points for the average** (ledger, 2026-08-06, "TIER-4"; Elo against the common starting net, 200 games each):

  | Value target | Elo [95 %] |
  |---|---:|
  | Stockfish alone | −65.0 [−111.7, −20.6] |
  | 0.69 Stockfish and 0.31 our own search | −15.6 [−57.8, +26.1] |

  It is weak evidence. The intervals overlap, so it gives an order only. It is one rig and one seed, only the value was trained, and neither target made the net stronger. Our own search alone was
  bad in the wave before (−145.1 [−194.4, −100.9], with the auxiliary value heads still on). So it speaks for our own value as the smaller part, not for as much of it as possible.
- **In supervised training a half share of another teacher helped.** [V50 against SF100](2026-09-13-combined35m-value-transfer.md): replacing half of Stockfish's value gave +31.3 Elo [+8.5, +54.3]
  over 512 games. This is the stronger result of the two, but the other half was BT4, a stronger net than ours, and not our own value. It is one seed.
- **Supervised training without any Stockfish value** is not settled. [Selected-E against D](2026-09-28-selected-e-vs-d-direct-strict-readout.md) is −19.0 Elo [−33.4, −4.7], inconclusive by its own rule,
  and it also changed other parts of the recipe. [E against D](2026-09-27-factorial58-d-e-phase-arena.md) asked about phases of the game, not about strength.
- **Taken together:** the first two comparisons point for averaging with Stockfish's value, each with one seed. Half of our own value with half of the game's result, another mixture, has shown no
  gain: [run VP's line B](2026-12-21-rl-scratch-vp-value-blend-and-deeper-search.md#verdict-on-2026-12-22) −6.0 Elo [−27.1, +15.1] at 256 simulations, and in [the follow-up of 2026-11-28](2026-11-27-rl-value-followup-after-deep-fast.md)
  the result alone was +5.7 [−0.6, +11.9] ahead of the blend at 64. Neither is resolved.
- **"The value head memorises its games"** was a reason for the blend in the first plan. It is withdrawn: [arm VR's record](2026-12-11-rl-scratch-gumbel-arm-vr-fast-value-rows.md) had already
  withdrawn it for the scratch line.

## Decision

By the coordinator, 2026-12-23:

1. **U and U4 are dropped as designed.**
2. **Copies beyond the trainer's limit are allowed in offline replay tests only.** The trainer refuses more than two presentations of a row (`MAX_PRESENTATIONS = 2` in
   `chess_anti_engine/simple_rl/replay.py`) and counts by game id, so copies under new ids pass it unseen. A test that uses them says so in its record, counts by source position, refuses more
   than four, and puts the shares in its evidence file. A live line may not do it without a reviewed change of the trainer.
3. **If group T carries over, T's rows with the averaged target come next.** The second judge and the two comparisons above speak for it. Nothing is built yet. (Added later that day: it did not, [the word is HARM](2026-12-23-taught-mistakes.md#verdict-on-2026-12-23), so this is not started.) It would need:
   - **Positions:** T's own, about 42,000 lessons of four rows, so about 167,000 rows. No new choice, the same stores and order.
   - **Search:** our own value for each row, from the net that T starts from, at 100 searches without noise. That is about 17 million simulations.
   - **Its GPU time:** 7 to 23 minutes at the 12,000 to 40,000 simulations a second that self-play reaches. The speed on fixed positions has to be measured first.
   - **Labels:** none new. Stockfish's part is T's own label. The share is still to be fixed: the owner proposed half, the old loop's comparison had 0.31 of our own.
   - **Training:** five runs. Group O's five took two hours.

## Limits

- One net family (line F, generations 436 to 447), one kind of start, rows less than 8 plies after it.
- The sample holds Stockfish's expected score for each row, **not the raw centipawns or mates**, so another conversion needs new searches.
- Our search value is the stored one, with 100 searches and the noise of self-play.

**Files:** `~/chess-artifacts/operations/FIRST-PLIES-20261223/sample/` (rows, labels at every node count, scripts); its list of hashes, `SAMPLE-SHA256SUMS`, begins `31462bf5db50d8ca`.
