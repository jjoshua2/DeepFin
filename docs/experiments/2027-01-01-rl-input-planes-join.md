# 2027-01-01 · IP · Does the long line's net learn more when 144 ready-made planes join its input?

**CLOSED (2027-01-02).** The gain is −0.0025 nats of policy loss (standard error over games 0.0003); it needed +0.005 not to be closed and +0.015 for a second step. After 32 generations the net with the 144 planes is slightly worse than the line's own. Ready-made planes of this kind are closed for the running net. **This does not say that a new net would gain nothing from them.**

One net goes on from the line's raw net of generation 2895 and learns the line's next 32 generations again, with 144 more input planes that begin at zero weight. The control is what the line itself made of the same rows. One number decides, a policy loss. About 35 to 42 minutes of the card, in a pause in which the line stands still anyway.

**Hypothesis:** the planes lower the net's policy loss on games that it has not learned by at least 0.015 nats, about 8 Elo. **Expected is the opposite, nine times in ten [G]:** a gain under 0.005.

[M] measured, [C] calculated, [G] guessed. Losses are in nats, smaller is better. 0.0365 nats of policy were worth 19 Elo in [run BN](2026-12-23-bigger-net-stage1.md) [M], so 0.015 is about 8 Elo and 0.005 about 3 [C].

## Verdict

Read by [the limits](#the-deciding-number), which were not changed after the start. One training, one order of the rows.

| | C, the line's own net | W, with the planes | C minus W, standard error over games |
|---|---:|---:|---:|
| **Policy loss: decides** | 1.1621 | 1.1646 | **−0.0025** ± 0.0003 |
| Value loss | | | −0.00004 ± 0.00016 |

196,512 rows of 9,998 games that neither net has learned. With the error of the games alone the gain lies in [−0.0030, −0.0020] (95%) [C]. A gain of 0.005 is far outside that, and outside it still with the 0.001 by which two trainings differ. On run BN's scale −0.0025 is about −1 Elo [C].

**Reported only. These change no word:**

| | Nats |
|---|---:|
| 1. W with the planes of another game: its policy loss minus that of C | +0.0094 ± 0.0003 |
| 2. The gain where one side wins a man by taking (107,886 rows) | −0.0014 ± 0.0004 |
| 2. The gain everywhere else (88,626 rows) | −0.0038 ± 0.0004 |
| The gain on each window's held-out games, mean of windows 1 to 8, 9 to 16, 17 to 24, 25 to 32 | −0.0006, −0.0017, −0.0014, −0.0013 |

**What it says**

- **The planes gave the running net no gain.** That was expected, nine times in ten. There is no step 2, and nothing of the line changes.
- **W does use them.** With another game's planes it loses 0.0069 more than with its own (0.0094 less the 0.0025 by which it trails C). By the rule fixed beforehand this is the case in which the net leans on the planes for a part of its work and has not turned the room, if there is any, into something else. But wrong planes contradict the board: the number shows that W reads them, not what it has given up for them.
- **No sign of freed capacity.** It should have shown where the planes do not speak directly. There W is further behind, not ahead.
- **The value did not move.**
- **No sign that more windows were on the way to a gain.** On the held-out games W is behind in every quarter, and −0.0014 and −0.0013 in the last two are no growing gain.

**What it does not say**

- **That the planes do harm.** W trails by more than the error of the games, and by more than the 0.0000 and 0.0006 of run FV's two nets. But it is one training. Whether the planes' content, the joining itself (new columns with a warm-up) or the luck of this training did it was not tested: that would have been the arm with another game's planes, which belongs to step 2. The rows also favour the line's own net a little.
- **That ready-made planes cannot free capacity,** or that a net from new weights would gain nothing. The line's net had spent its capacity before; [the section on that](#does-a-ready-made-plane-free-capacity) said so before the run. The fair test described there stays open, as one more arm when a new net is trained anyway.
- **That W had settled.** The new columns were still growing at the end: their size was 2.0, 2.9, 3.4 and 3.9 after windows 8, 16, 24 and 32 [M].
- **Anything about playing strength.** No game was played.

**The first answer was INVALID.** The reader wanted 10,000 games among the judged rows and found 9,998. Two of the chosen games are short mates without a stored row, so the fault was the reader's. It was [amended](#amendment-of-2027-01-02-the-games-that-are-read) before any number was seen, reviewed by another agent, and then given once. The nets and their losses are those of the one run.

**The run:** the proof gave all 2,439 values of the line's generation 2896 bit for bit, and every other check held. 31 minutes of the card in place of the 35 to 42 expected: 61 s for the proof, 27 min 40 s for W (51 s a window), 2 min 12 s for the judging. 4.6 GiB of the card. In the first window the gradient clip acted on 5.0% of W's updates and on 5.3% without the planes [M], so it was not at work more often. Losses: sha256 `a77ac777698e6dba759a1d8e13b7345031e68fbbb5fafe951278b82dc3f3bdfc`; reader: `f1d878d4af805b904e03bbb27fe99473581a86a02dd17749836a69abebec22a1`.

## Why ask at all

The planes contain nothing that the net could not work out: each follows from the 175 planes that it gets today. A round of processor studies at the end of December asked whether such ready-made facts still help.

- **For a finished net they seem to bring nothing.** All cheap facts of a position together foretell 0.10% [−0.03, +0.23] of the value error of the line's net, and nothing of its policy error [M].
- **For small nets from new weights they help.** 64 wide and 3 blocks deep, 196,608 showings: 144 planes beside today's design lower the policy loss by 0.032 (two seeds) [M]. They bring nearly as much when they join late, at zero weight, a small net that has learned without them: 0.029 [0.023, 0.035] (two seeds) [M].
- **Between the two nobody has looked.** The first finding asks a net that no longer learns, the second a net that has seen little. In this loop no net of real size has yet learned with a new plane.

**The 144 planes:** the first man on each of the eight lines from every square, by kind and colour (96); attacking knights (16); squares from which the other side could give check safely (4); squares seen through one man (6); what a capture wins or loses by exchanges (2); passed pawns and their way (8); material counts and bishops of different colours (11); men that give check (1).

## Design

| | |
|---|---|
| Start | the line's raw net of generation 2895 with its optimizer and running average. It learns generations 2896 to 2927: 2.3M rows, each shown twice, 32 windows |
| **C**, control | **the line's own averaged net of generation 2927.** It costs nothing |
| **W** | the same learning phase, with the line's code, settings, seed, rows, order, mirror coins and number of updates. Its input layer has 144 columns more |
| The new columns | begin at zero, with no optimizer state, and get a warm-up of their own over 500 updates, the line's own length for a new net |
| Read on | 10,000 games of generations 2928 to 2937, 1,000 each, chosen by a hash of their numbers. Neither net has learned them. Both nets are running averages |

- **Before its first step W is the line's net.** The new columns are a tensor of their own beside the old weight, and the layer adds the two products. So with zeros there every answer is the same to the last bit; a single wider matrix would not promise that. For the real net this was checked on the processor, over 2,048 rows, in full and in half-size numbers, and the first layer's answers were of the size that was asked for [M]; on the card it is checked again before the first step.
- **The start is another one than the plan of 2026-12-31 named.** That was a generation between 2415 and 2535. The line has thinned those, and 2895 is the first one of which everything is still there. Nothing else in the plan moved.

## The deciding number

**The gain: the mean policy loss of C minus that of W over the rows of those 10,000 games.**

```bash
python -IBu ip_tool.py read --inputs I --run R --out R/decision.json
```

| Word | When | What follows |
|---|---|---|
| **CLOSED** | the gain is under 0.005 | ready-made planes of this kind are closed for the running net |
| **ENDS** | 0.005 up to 0.015 | real, but not worth its price: the planes would cost the line 2 to 8 Elo of speed [C]. It ends here, too |
| **STEP 2** | 0.015 or more | the owner is asked. Step 2 is not allowed by this record: W with the planes of another game, and C, W and that arm in another order, 1.8 card hours; to go on it needs a mean gain of 0.015, 0.012 of it over the planes of another game, and a value loss at most 0.002 worse. Then games before anybody builds |
| **INVALID** | a check failed | no number is shown. Find the fault, repeat |

**No word starts anything or is a claim of playing strength.**

**How sharp is it?** Two trainings from one start differ by about 0.001 [C]. In [run FV](2026-12-26-fast-value.md) two nets that learned the line's rows in the line's order stood 0.0000 and 0.0006 behind the line's own [M]. So 0.005 is clearly visible, and no second seed is needed for a "closed". The standard error over games is printed beside the gain; the limits are applied to the gain itself.

## Does a ready-made plane free capacity?

The question behind this test: a net can learn any feature by itself, but a feature that it learns uses some of its width and depth, and that room is then missing for what nobody can write down. If so, planes that bring the feature for nothing should free the room.

**What this test can say.** If W gains, the planes were worth something to a net of this size that had already made its own versions of them. That would be the strongest sign one could get here, because the net would have had to rebuild.

**What it cannot say.** The line's net had learned from about 430M showings when it reached generation 2895 [C]. It has spent its capacity. W learns for 32 generations more, about 1% of that, at the line's low rate. To free room it would have to lean on the new planes, unlearn its own versions and fill the room with something else. Nothing promises that this happens in 32 generations. **So CLOSED closes the planes for the running net; it does not show that the idea of freed capacity is wrong, nor that a new net would gain nothing.**

**Two secondary readings, fixed now. They decide nothing and change no word:**

1. **Has anything been handed over?** W is read once more with the planes of another game. That policy loss minus the loss of C says how much W leans on the planes. Near zero: W ignores them, and no room can have been freed. Clearly above zero beside a gain near zero: W uses them in place of its own work, and the room, if any, has not been filled yet.
2. **Where does the gain lie?** The gain is split into positions in which one side wins a man by an exchange (about 56% of the line's rows [M]), where the planes speak directly, and all others. Freed capacity would show in the others too; a mere shortcut would show only in the first.

The reading also prints the value loss and, for each quarter of the 32 windows, the gain on the held-out games of the window. A gain that still grows in the last quarter would say that 32 windows are too few.

**What a fair test would be.** New nets of the real size from new weights, with and without the planes, everything else equal, at least three seeds each, over the replay that run BN used. Capacity makes two forecasts that a mere head start does not: the lead does not melt while the nets learn on, and it is larger in a smaller net. So a second pair of nets with half the width belongs to it.

- **Cost [C]:** 3.5 to 7 card hours for three seeds at the real size, 1 to 2 more for the small pair. To raise such a net to the line's level takes 8 to 13 card hours more for each arm, and only that would say what remains at the end.
- **Sensitivity [C]:** new nets differ by luck. Three seeds see a lead of 0.012 to 0.016 nats, 6 to 8 Elo; the comparison of the two sizes sees only 0.017 to 0.023. A true effect of 3 Elo would stay unseen.
- **What is known already:** in a published series of chess nets ready-made sums gave +109 and +64 Elo to nets of 8,000 and 16,000 weights and +0.5 to one of 123,000. The line's net has 16.0M. This speaks for a head start that fades with size, but those nets had another design.

It is not proposed here. It makes sense as one more arm when a net from new weights is trained anyway.

## Checks, each of which makes the run INVALID

1. **The proof, before W:** one window by the same code without the planes gives the line's own generation 2896 bit for bit: weights, optimizer, averages and the order of the rows.
2. **Before its first step the widened net gives the answers of the line's net bit for bit,** in full numbers and in the half-size ones of the trainer; the check also looks in which numbers its first layer really ran. And it is connected: with other weights in the new columns the answers move.
3. **The first update of W has exactly the losses of the proof's first update,** in the trainer itself, with the same mirror coins.
4. **In every window** the rows and their order, the number of updates and the mirror's counts are those of the line's own window; no held-out row is shown; the optimizer was carried on; every row had planes; the new columns took part in every update with the warm-up that was due; and they are not zero at the end.
5. **The planes beside a row are its own.** They were worked out from the row's stored input after that input's hash was compared; the loader compares the hashes again; and in every batch their count of men is compared with the row's own.
6. The losses are those of the two final nets, and exactly 10,000 games were read. *(Amended on 2027-01-02: [exactly those of them that have a stored row](#amendment-of-2027-01-02-the-games-that-are-read).)*
7. **The planes were not ignored in the judging:** W's policy loss with its own planes and with another game's may not be equal in every row. Without this check such a fault would read as CLOSED, the word that is expected anyway.

**The planes themselves** are compared in the tests with a second calculation from python-chess's own attack tables, on positions of random games and on their mirror images. The same calculation over 1,600 real rows of four generations found none that differs by more than the rounding of half-size numbers (0.0002) [M].

## Amendment of 2027-01-02: the games that are read

Written after the run was played and before any of its numbers was seen. **The limits, the deciding number, the chosen games, the nets and the judged rows stay as they were. Nothing is trained or judged again.**

- **What happened:** the run was played to its end, and the reading said INVALID, "9998 games were read". With INVALID the reader shows no loss and no gain.
- **What was wrong:** the reader, not the run. 1,000 games a generation are chosen from the list of games, and the check demanded 10,000 of them among the judged rows. A game only has a row for a move that was searched 100 times. Two of the chosen games, one of generation 2928 and one of generation 2935, ended before they had such a move: they have a result and no row, so no loss can name them.
- **How it was found:** from the numbers of the games and the lists of games alone. No loss was opened for it. The mend was made the same way, by somebody who has seen no number of this run.
- **What the check demands now:** for each generation by itself, the judged rows are of exactly the chosen games that have at least one stored row, game by game. That is 9,998 games: 999 of generation 2928, 999 of 2935 and 1,000 of each other one. It is no tolerance: one game missing, one too many, one in the place of another, or one under another generation makes the run INVALID as before. The reader takes the games from the list that was sealed before the run.
- **What the two games change:** nothing in the gain. It is a mean over rows, and they have none.
- **Nothing else in the reader was changed.** The deciding command is the same, given with the amended file.

## The run

- **Before the card, done on 2027-01-01 on one processor thread:** the start and the rows of 43 finished generations were copied out of the line's folders (6.0 GB, one archive a generation, each checked against the digests that the line sealed) in under 5 minutes, and the planes of 2,683,719 rows were worked out from them in 14 (0.5 GB) [M]. All 42 later generations were made with one set of settings and one revision of the code. The sealed plan has sha256 `9f7841260a1d00c389afc11209bb0dcdc3430b64fd27807359db42ec06796ccb`.
- **On the card [C]:** the proof 1 to 2 minutes, W 31 to 37, the reading 2, so 35 to 42 together; after 90 it ends by itself. Run FV needed 48 to 60 s for such a window [M]. Batches of 319 planes take about 10 s a window more: a batch takes about 20 ms on the processor, and every window builds all of them twice [C].
- **Memory [C]:** about 5 GiB of the card and 10 of the machine. Run FV's control took 4.6 GiB [M].
- **It starts only while the line is held,** through the repository's normal gate, and not beside another job of ours.
- **Recovery:** nothing to put back. It reads copies, writes only into its own bank, `INPUT-PLANES-20270101`, and changes no setting, link or hold of the line. A stop costs the window in progress, about a minute; the same start goes on after the last finished window.
- **Production defaults stay as they are.** The wider layer and the planes exist only inside the tool. After a pass the line would need C code for most of the planes, new compiled programs, a new pin and a table that allows it.

## Confounds and limits

- **The rows are games of the line's own net,** so they favour C a little: W's own mistakes never come back to it. The 0.0006 above is the size of that.
- **The gradient clip sees the new columns.** It goes by the size of the whole gradient. In the real first update, worked out on the processor in full numbers, the new columns made the gradient 1.5% longer, and the clip, which was at work there, made that of the old weights 2.7% smaller. The factor was the same for the old input layer as for all old weights together, to nine digits, so nothing else had moved [M]. The optimizer divides by the size of past gradients, so most of such a factor falls out again [C]. It belongs to what joining means, but it is not information.
- **One start, one seed, one net.** The order of the rows is the line's.
- **The price is not charged to the number:** planes cost the players time, −2 to −8 Elo [C]. That is why a gain between 0.005 and 0.015 ends too.
- **A jump shows here, a slow gain does not.** 32 generations are about two hours of the line.
- **The held-out games of each window** pick nothing; they only draw the curve.

Tool: [`ip_tool.py.txt`](source/2027-01-01-rl-input-planes-join/ip_tool.py.txt) and [`fact_planes.py.txt`](source/2027-01-01-rl-input-planes-join/fact_planes.py.txt), beside [FV's](source/2026-12-26-fast-value/fv_tool.py.txt), [BN's](source/2026-12-23-bigger-net-stage1/bn_tool.py.txt) and [the grow run's](source/2026-12-21-grow-12-blocks-replay/gr_tool.py.txt), byte for byte. `tests/test_input_planes_tool.py` sends a small net through all of it and plants a fault for each check.
