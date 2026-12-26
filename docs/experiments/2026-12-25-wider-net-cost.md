# 2026-12-25 · WC · What does a net of width 384 cost in the long line, with the compiled forward?

**384 × 5 is IN; 384 × 6 and 384 × 8 are IN ONLY WITH PROOF (2026-12-26).** In this test a generation takes 1.004, 1.061 and 1.232 times as long as with today's net. [Verdict](#verdict).

One cell of about 33 minutes on the card, 45 at most, on copies of sealed generations of the [long line](2026-12-24-rl-long-line-compiled-forward.md). It trains nothing that any run uses and says nothing about strength. Its words decide which of three wider nets may enter the design round, the test of learning that is to choose the line's next net. That round has no record yet.

Numbers are marked: **[M]** measured, **[C]** calculated, **[G]** guessed.

## Verdict

Read by [the rule](#the-rule-fixed-before-the-start), which was not changed after the start. The seconds are measured; the ratios and the Elo that a doubling must bring are calculated from them.

| Net | A generation in the two rounds, s | Ratio | A doubling must bring, Elo | Word |
|---|---:|---:|---:|---|
| 256 × 8 | 253.7, 253.2 | 1 | | |
| 384 × 5 | 250.8, 258.1 | 1.004 [0.965, 1.044] | 1.6 [−15.0, 18.2] | **IN** |
| 384 × 6 | 268.7, 269.2 | 1.061 [1.020, 1.104] | 15.2 [5.1, 25.3] | **IN ONLY WITH PROOF** |
| 384 × 8 | 307.3, 317.0 | 1.232 [1.184, 1.281] | 32.6 [26.5, 38.8] | **IN ONLY WITH PROOF** |

- **All eight cells counted at the first try,** and every net played the sealed games. The run took 32 minutes in the night of 12-26. A first launch on 12-25 was refused by the GPU gate, because another project's job had the card; nothing was played then.
- **384 × 6 misses IN by a hair:** the upper end of its range needs 25.3, and the limit is 25. The rule goes by the range and not by the middle. So it stays out until a test of learning shows that a doubling is worth 25.3.
- **384 × 8 needs such a proof for 38.8.** Its lower end needs 26.5, so it is not near IN here.
- **The range is about ±4%,** where ±1.3% was hoped for at best. Two nets were slower in the second round, 384 × 5 by 2.9% and 384 × 8 by 3.2%; the other two gave the same seconds twice, within 0.2%. The cause is not known. With ±1.3% the word of 384 × 6 would have been IN [C].
- **The machine was not quiet.** Other programs used 2.2 to 3.7 processors in every cell, nearly all of it under the name `python3`; whose they were the files do not say. The two cells that were slower in the second round had the least of it, 2.3 and 2.2, so this is not why they were slow.
- **My expectation was wrong for 384 × 6,** which I had expected IN. It was right for the other two.
- **The prices at the top** were 0.96 to 0.98, 1.02 to 1.07 and 1.16 to 1.26. The last two hold what was measured, the first does not: 384 × 5 costs as much as today's net and not less.
- **Calculated afterwards:** the rule counts with 160 Elo for each e-fold of generations. [The line's reading at A-975](2026-12-24-rl-long-line-newer-pin.md#the-reading-at-a-975) gives 189. With that every need above is 1.18 times as large, and all three words are the same.

**Still to do before the design round:** the ratio of 384 × 8 at the line's usual load, by both models, as [below](#what-it-cannot-show). The models expect it to be lower than the one here. But they take these cells for a quiet machine, and that they were not. Nobody has calculated it yet.

| Readings without a verdict | 256 × 8 | 384 × 5 | 384 × 6 | 384 × 8 |
|---|---:|---:|---:|---:|
| Whole play, s | 138.8, 139.2 | 142.6, 147.4 | 157.3, 158.5 | 190.3, 195.3 |
| Learn step, s | 44.7, 43.9 | 38.0, 40.6 | 41.3, 40.5 | 46.8, 51.6 |
| The card's own time of a generation, today's net = 1 | 1 | 1.005 | 1.102 | 1.355 |
| The whole card at the most, GiB | 9.0 | 9.3 | 9.5 | 10.2 |
| Elo in the long run if a doubling is worth 12 / 25 / 38 / 55 / 80 | 0 | +4 / +9 / +14 / +20 / +30 | −2 / +6 / +14 / +25 / +40 | −21 / −8 / +6 / +23 / +48 |

**Evidence.** [`decision.json`](source/2026-12-25-wider-net-cost/decision.json) is the reading as the program wrote it. [`identity.json`](source/2026-12-25-wider-net-cost/identity.json) holds the hashes of the cells, the start and length of each, the card's memory in it and the other programs beside it. The files themselves are in the bank `WIDTH-COST-20261225`, outside the repository. The sha256 of `identity.json` is `c47b8797e7db4b337f10ab5379f57cd34b251b48ba60acf026677b42e9522bec`.

## Why

A larger net learns more from a row and makes a generation longer. By the line's growth law a net with which a generation takes `r` times as long loses 160 × ln `r` Elo against Stockfish in the long run [C]. So the price decides which net is worth a test, and **nobody has timed a net of width 384 with the compiled forward.** The prices in use are calculated and do not agree: for 384 × 8 [run CU](2026-12-24-catch-up-larger-net.md) has 1.10 to 1.16 generations, a later calculation 1.16 to 1.26.

| Net, today's block with smolgen in every block | Arithmetic of a row, today's net = 1 [C] | A generation, today's = 1 [C] |
|---|---:|---:|
| 384 × 5 | 1.30 | 0.96 to 0.98 |
| 384 × 6 | 1.54 | 1.02 to 1.07 |
| 384 × 8 | 2.03 | 1.16 to 1.26 |

## Every net plays the same games

**Free games would not be a fair clock.** Another net plays other moves. Its games end sooner or later by mate, by the resign rule or by the tablebases, and they lead to positions with more or fewer legal moves. A collect of one net can then be longer than that of another only because its games are.

**So every net plays the line's own sealed games.** At each ply the player searches the position with its own net, with 100 or 16 searches as the line did there, and with the same noise. Then it plays the line's move, whatever it has found itself. The collect can do this already: after a kill it repeats its games in this way. So all cells have the same positions, searches, ends and rows.

- **The journal that this needs is counted again from the sealed games.** Each game has its own stream of random numbers: one number a ply for full or fast search, and in a full search one for each root move. A wrong count shows at once, because the next plies would not come out as full or fast as the stored rows say. All 296,383 searched plies of generation 642 came out right [M].
- **What still differs is the tree.** Other answers lead the search to other leaves, so the number of evaluations a search can differ a little. It is printed for every cell.
- **A cell counts only if its games are the sealed ones.** Moves, ends and rows are compared. Nothing that ends a game depends on the net here, so all should agree; up to 0.2% of the plies or rows may differ without harm to a clock.

## The four nets

**Random weights would not do.** Such a net has a flat prior and searches other trees. In [run BN](2026-12-23-bigger-net-stage1.md) untrained nets made 384 × 12 look dearer than trained ones did, 1.75 against 1.58 times ours for a search [M]. Nobody has trained a net of these three shapes.

**So the line's own net is carried into the wider shapes.** It is the net that played generation 642. It sits in the first 256 of the 384 directions, in 8 of the 12 heads and in 384 of the 576 feed-forward units. All other weights are zero, which costs the card the same. The layer norms are corrected for the added directions. The two shorter nets leave out those blocks that the line's net misses least, and then one number, the sharpness of the policy, is set so that their prior is as sharp as the line's.

| Net | What it is | Same first move as the line's net | Entropy of the prior, nats | Value, mean distance |
|---|---|---:|---:|---:|
| 256 × 8 | the line's net itself | | 1.13 | |
| 384 × 8 | the whole net | 96% | 1.14 | 0.01 |
| 384 × 6 | the net without blocks 3 and 4 | 64% | 1.14 | 0.16 |
| 384 × 5 | the net without blocks 3, 4 and 6 | 55% | 1.14 | 0.22 |

All [M], on 256 positions of that generation. The two shorter ones are weak nets. That does not matter here, because they do not choose the moves.

## The run

| Step | What it does | Minutes, about [C] |
|---|---|---:|
| 4 fills | make the compiled programs of each net, which the cells then find on disk. The card's time of a forward of every batch size, with nobody else there, is measured here | 5 |
| 8 cells | **collect:** six players of 128 boards play 2,304 of the 3,840 games of generation 642, the first 384 of each player, three for every board. **Learn step:** the line's own for that generation, 276 updates of 512 rows with all its readings, from the cell's net | 27 |

**Order: `384x8 384x6 384x5 256x8 | 256x8 384x5 384x6 384x8`.** The second round is the mirror of the first, so a steady drift of the machine cancels. If the time runs out, a wide net loses its second cell and not today's net.

- **Everything else is the line's:** players, boards, searches, resign rule, compiled forward, rows, learning rate, batch. The code is the line's next pin, `c099c9813` ([LO](2026-12-24-rl-long-line-newer-pin.md)). As in the line, torch is loaded and the older rows are read while the players play.
- **Two things differ from the line's learn step, the same for all nets:** the optimizer is fresh, and the record of older presentations holds one generation instead of 641. That record is read on the processor.

## From the cells to the ratio

- **Whole play** = the play of the cell, from the players' first moves (their mean) to the end of the last player, plus the 1,536 games that were left out. These would be played while all boards are full. Their searches are known from the sealed rows. Times the evaluations a search of this cell, divided by its evaluations a second while all boards were full, they give the seconds that are missing. As a check of the sum: six players of today's net needed 145 to 146 s of play for a whole generation in [P8](2026-12-24-player-count.md) [M].
- **A generation** = load + whole play + learn step + 30.7 s.
  - The load is the median of all cells, because it was the noisiest part of P8: 18.5 to 36.6 s from the start of a collect to its players' first moves (their mean), over the eight cells with six and eight players [M]. That it hardly depends on the net is a guess, because nobody has loaded a compiled net of width 384 on the card yet [G]. Each cell's own load is printed. *Corrected on 2026-12-25, before the start: "14 to 31 s" stood here. That is the time until the nets were ready, 13.7 to 31.9 s with the cell of one player included.*
  - The learn step runs from the start of the trainer's construction to its last reading.
  - 30.7 s is what no net changes: sealing, copying rows, checks, the change of jobs. It is the median of 29 generations of the line [M].
- **The ratio** of a net is its generation over that of 256 × 8, as the geometric mean of the two rounds.
- **Its error:** the logarithm of a cell's generation is taken as net + round + chance. Eight cells leave three degrees of freedom for the chance. The range is 95%, with Student's t (3.182) and a scatter of at least 0.4%, which is what four quiet collects in P8 had. With that scatter it is ±1.3%, with 1% it is ±3.2%.

## The rule, fixed before the start

A net pays if W × log2(arithmetic) is more than 160 × ln(ratio), where W is what twice the arithmetic brings at equal searches, in Elo against Stockfish. W is the unknown:

- **12 [5, 19]** is the only measurement: BN's 384 × 12, after few rows [C from M].
- **27 to 37** if that lead grows with the logarithm of the rows up to the planned switch [C].
- **55 [25, 80]** is the guess of the study that calculated the prices above [G].

So a net that needs at most 25 is a good bet, and one that needs more than 38 is not.

| Net | Arithmetic | Ratio at which it needs 25 | Ratio at which it needs 38 |
|---|---:|---:|---:|
| 384 × 5 | 1.30 | 1.061 | 1.094 |
| 384 × 6 | 1.54 | 1.102 | 1.159 |
| 384 × 8 | 2.03 | 1.173 | 1.275 |

| Word, for each net | When | What follows |
|---|---|---|
| **IN** | the upper end of its range needs at most 25 | it goes into the design round |
| **OUT** | the lower end needs more than 38 | it does not |
| **IN ONLY WITH PROOF** | anything between | it goes in only if a test of learning first shows that a doubling is worth what the upper end of its range needs |
| **NOT USABLE** | the card was above 24 GiB with nobody else on it | out. The other nets are measured to the end |
| **UNREAD** | one of its two cells is missing or does not count, or one of 256 × 8, or fewer than two wide nets have both | no word. The same command plays all of it again |

**A cell does not count** if it did not finish, was paused, ran another net or another forward, compiled programs anew, did not play the sealed games, made another number of updates, or was not watched for the card's memory. It is played once more at once. A net whose cell does not count twice is left out, and the run ends as soon as no net can get a word any more. Another job on the card ends it too; it is looked for every 5 s and after every cell.

**A word is not played away.** A launch is refused once every net has a word, and the first word of a net stands.

**An example** with made-up seconds:

| Net | A generation in the two rounds, s | Ratio | Word |
|---|---:|---:|---|
| 256 × 8 | 270, 272 | 1 | |
| 384 × 5 | 269, 268 | 0.991 [0.969, 1.013] | IN |
| 384 × 6 | 288, 284 | 1.055 [1.032, 1.079] | IN |
| 384 × 8 | 322, 324 | 1.192 [1.165, 1.219] | IN ONLY WITH PROOF |

**My expectation [G]:** IN for 384 × 5 and 384 × 6. For 384 × 8 IN ONLY WITH PROOF in two of three cases, else IN.

## Readings without a verdict

- For every cell: evaluations a second over the whole play and with all boards full, seconds of play and learn step, evaluations a search, the size of the batches, the prior's entropy.
- **Memory:** the whole card at the most in the collect and in the learn step, and what a player and the trainer hold themselves.
- **The card's own time** of a generation, from the forwards alone and the batch sizes that were played. It counts no waiting.
- The Elo that each net would bring in the long run if a doubling were worth 12, 25, 38, 55 or 80, by the measured ratio.

## What it cannot show

- **Strength, or how well a wide net learns.** That is for the design round.
- **Two lanes.** The words hold for today's order, one crew at a time. If [run SC](2026-12-24-share-card.md) leads to two crews at once, the card has less idle time to hide a larger net in. The ratio then lies between the one here and that of the card's own time, and it has to be calculated with SC's formula before the design round uses it. *(SC ended without a word on 2026-12-26.)*
- **The line's usual load.** During this cell no side job of ours runs, while beside the line some often do. Slower players hide part of a larger net's cost, so the line's ratios are lower than these. *Added on 2026-12-25, before the start:* for 384 × 8 the difference is larger than this cell's error, ±1.3% at best, and it reaches across the limit for IN, 1.173:

  | A generation with 384 × 8, today's net = 1 [C] | Quiet machine, as in this cell | The line's usual load |
  |---|---:|---:|
  | The check of the study that the prices at the top come from | 1.22 to 1.26 | 1.16 to 1.18 |
  | The model of this record's reviewer | 1.16 to 1.20 | 1.07 to 1.13 |

  - Both models take P8's cells for the quiet machine, with 145.5 s of play. For the usual load the first takes collects of 199 s, the second 163 to 170 s of play. LM needed 175.5 s of play at the median of A-616 to A-832, and 164 to 186 s in the middle half [M]. The 1.16 to 1.26 at the top are the first model's two machines together. The first is in the bank `NEXT-NET-20261225`, the second in `WIDTH-COST-LOAD-20261225`.
  - **The design round goes by the line as it runs, at its usual load.** So an IN ONLY WITH PROOF for 384 × 8 is read together with a ratio calculated for that load: by both models, set to what this cell measures, with today's net at the median play of LO's generations sealed before the gap. An IN of this cell holds at the usual load too.
  - 384 × 5 and 384 × 6 are IN on both machines by both models. **No limit and no word changes.**
- **The rest of LO's generation.** The 30.7 s are LM's. LO is estimated to save 3 to 20 s a generation, the same for every net. With 10 s less, a ratio that is read here as 1.19 would be 1.20 [C].
- **Other blocks.** Nets with a small smolgen or with tables in some blocks are cheaper. They are not timed here.
- **The compiled time of a trained wide net.** The arithmetic is the same, the trees are not. That is why evaluations a search are printed.
- **Rare things:** a freeze, a slow start, a hot card.

## Beside run CU

CU has a cost cell of its own for 384 × 8 and 384 × 12. It is registered but was never played, and its number sets the line of CU's match. This cell changes nothing there. If this one is played and CU's is not, whether the ratio from here may stand there is for an amendment in CU's record, made before the long line's reading at generation 975.

## The start, and a stop

- **In a gap of the line,** which the coordinator opens and closes: the one after generation 855, or a later one. 33 minutes cost the line about seven generations, 1.3 Elo by the growth law [C]. The run works on copies and reads or writes nothing of the line.
- **`launch.sh` refuses** while the bank is on HOLD, while the line is not held, while another job of ours is on the card or at the processor, if a script, the code or a copy is not the sealed one, or without a passed rehearsal of exactly these scripts.
- **The rehearsal** is the whole driver on the processor, in a sandbox without the card: a tiny line of three generations is played and learned, its games are counted again, four tiny nets are made of its net, and all eight cells run with the compiled forward.
- **It passed on 2026-12-25 [M]:** all eight cells counted at the first try, and every net played the tiny line's games to the last move. Then `launch.sh`, the driver and the real GPU gate were played through in such a sandbox, with stand-ins for the card and the children: another job before the start, one that comes and leaves, a stop, a net that fills the card, and a launch after the words. With the real copies each net passed the collect's own check of the half precision, and each learn step accepted its rows.
- **Memory:** 24 GiB on the whole card end a cell. The collect asks for 21.2 GiB before it lets six players of a net start that it does not know, and gets them if everything else holds less than about 10 GiB.
- **Recovery:** the line needs none, it goes on from its last sealed generation. After a stop without words the same command begins again in a new folder.
- **The deciding command** is `python -B widthcost.py read --out <bank>/run-<n>`. The run itself ends with it.

## Files

[`widthcost.py.txt`](source/2026-12-25-wider-net-cost/widthcost.py.txt) is the driver, the rule and the reading, [`forced.py.txt`](source/2026-12-25-wider-net-cost/forced.py.txt) what runs inside a player, [`mkinputs.py.txt`](source/2026-12-25-wider-net-cost/mkinputs.py.txt) makes the copies and counts the games again, [`mknets.py.txt`](source/2026-12-25-wider-net-cost/mknets.py.txt) makes the nets. The looks at the card and the machine come from the harness of the [eight-player test](2026-12-24-player-count.md), unchanged. `tests/test_width_cost_record.py` works the example and the limits out by hand, compares the counted games with the journal that a real collect wrote, and lets another net play them again.
