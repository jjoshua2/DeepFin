# 2026-12-26 · FV · Does the value learn more when the fast moves teach it the game's result?

**NO LARGE JUMP SEEN, RATE UNREAD (2026-12-26).** After 32 windows the net with 50% of the positions leads its control by +6.1 direct Elo [−14.2, +26.3]; it needed +23.1. The net with 100% stands at −6.5 [−27.5, +14.5]; it needed +70.9. **This closes nothing about a faster rate of learning.** The line stays at 25%.

In self-play every fourth move is searched 100 times and stored for training. The other three, searched 16 times, are thrown away. This run trains the [long line's](2026-12-24-rl-long-line-newer-pin.md) net again on 32 of its stored generations and lets the fast moves teach the value head the result of their game, and nothing else. Two nets with 50% and 100% of the positions each play a control with today's 25%.

**It can show a jump, not a faster rate.** If every generation taught 25% more, these 32 windows would show about +3 Elo, which no match can see. So its likeliest word, NO LARGE JUMP SEEN, closes nothing.

## Verdict

Read by [the rule](#price-bar-and-rule-fixed-before-any-game), which was not changed after the start. The word comes from one seed.

| Against the control, 256 searches | Won / drawn / lost | Lead, direct Elo | Bar | Below the bar by |
|---|---:|---:|---:|---:|
| H, 50% of the positions | 309 / 196 / 295 | **+6.1 [−14.2, +26.3]** | +23.1 | 17.1 |
| A, 100% | 292 / 201 / 307 | **−6.5 [−27.5, +14.5]** | +70.9 | 77.4 |

- **No second seed.** The rule gives one to a net that is at most 12 below its bar. K was not due either.
- **All checks passed.** Without added rows the run gave the line's A-934 bit for bit. Window 934 gave each net bit for bit again, in every cell and in the training. No cell and no match was laid aside.
- **Counted a second time** from the results in the games' PGN files: the same wins, draws, losses, leads and errors.
- **The card was held for 2 h 41 min,** not 1.5 to 2.0 hours. The three nets did not fit together, so A trained by itself for an hour.

### What the word means

- **Neither net was seen to jump far enough in 32 windows to pay for its time by A-2175.** That is all it says.
- **It does not say that fast moves teach nothing.** A faster rate cannot be seen here: 25% more from every generation would show as about +3. To break even a generation has to teach 4.4% more with H and, by the sealed clock, 43.0% more with A.
- **It does not rule H out.** The interval of H reaches above its bar. The rule stops here only because H is more than 12 below it.
- **The intervals hold the games only.** The luck of one training is not in them.

### What the clock measured, and why A looks so dear

A's updates counted 115.6 s against 32.6 for the control. Expected were 14.1 s more, not 83. **Two thirds of the 115.6 s are no work of the card. The trainer was waiting for its next batch** [measured, from the trainer's own log]:

| Seconds of the updates | Whole | Waiting for the next batch | Work on the card |
|---|---:|---:|---:|
| C, window 934, two cells | 32.8, 32.3 | 3.0, 3.0 | 29.3, 28.6 |
| H, window 934, two cells | 37.3, 37.6 | 5.4, 5.3 | 31.5, 31.8 |
| A, window 934, three cells | 128.4, 101.5, 115.6 | 89.6, 62.8, 76.8 | 38.2, 38.1, 38.2 |
| A, window 934 again, an hour later in its training | 53.0 | 14.2 | 38.2 |
| A, all 32 windows of its training: median [least, most] | 49.9 [44.0, 99.0] | 10.5 [6.8, 60.3] | 38.1 [36.5, 42.8] |

- **It is not the larger batch on the card.** 1,280 rows in place of 512 cost about 9 s of the card's work in each window, slow or quick.
- **It is not another net or job on the card.** The card's work took 38.2, 38.1 and 38.2 s, however long the window took; somebody else on the card would have stretched it. The cells also ran one after the other, and A had the card for itself in its training too. The GPU gate and the driver saw no other job, but while a cell runs the driver cannot see a program of Windows.
- **It is not the card's memory.** A held 16.5 GiB, H 8.9 and C 4.5; calculated were 10.4, 6.5 and 4.6. But window 934 held as much when it took 53 s as when it took 128.
- **The cause stays open.** The wait holds three things: one thread puts the batch together, its memory is pinned, and the copy to the card is started. The trainer can time them apart, but that switch was off. The run did not write down how busy the processor was. With batches of the same size one window waited 7 s and another 60, so the size alone does not explain it.

**The bar of A is therefore too high, and the word does not hang on it.** With the seconds of A's own training, 49.9 at the median and 54.0 on average, the bar would be about +38 to +40 and the break-even 14.5 to 16.2% [calculated afterwards]. A stands far below that as well, and more than 12 below, so no second seed would have followed. The sealed bar stays the registered one. **Before anything trains with all fast moves, this wait has to be understood.** H's cells and windows waited 5 to 9 s throughout, so H's bar is not touched.

### Reported, not deciding

On 10,000 games of generations 966 to 975, which no net here has seen, loss minus the control's (one standard error):

| | Value, all moves | Value, stored moves only | Policy, stored moves |
|---|---:|---:|---:|
| Control | 0.8051 | 0.7998 | 1.2418 |
| H | −0.00132 (0.00018) | −0.00064 (0.00021) | +0.00004 (0.00027) |
| A | −0.00161 (0.00026) | −0.00027 (0.00029) | +0.00057 (0.00027) |

- **The errors hold the games only, not the luck of a training.** Five replays of one recipe scattered by 0.0005 a net in value loss after 12 windows [M, from the stored losses of the five nets O in [run HS](2026-12-22-hard-starts-replay.md)]. That is about 0.0007 for the difference of two nets [C]. Those replays had different orders of the rows and these nets share one, so the scatter here may be smaller. Nobody has measured it.
- **In this one training the value loss was lower with the fast moves,** by about 0.2%. Over all moves the differences are about twice that scatter; on the stored moves alone they lie below it. So this is a sign and no proof that the value learned from them.
- **Whether all fast moves teach more than one for each stored row cannot be said.** Over all moves A and H differ by 0.0003, less than that scatter.
- **No net learned its games by heart more than the control.** Held-out minus training value loss, as logged: C +0.0475, H +0.0440, A +0.0436. These are not alike: the training loss of H and A holds fast moves too, the held-out loss only stored ones, and fast moves are harder (0.807 against 0.800 for the control on the unseen games). On like rows H and A would stand at about +0.046 and +0.048 [C], so all three are about equal.
- Losses do not rank nets of different recipes, so none of this is a verdict.

**Evidence.** [`decision.json`](source/2026-12-26-fast-value/decision.json) is the reading as the tool wrote it, with the sealed clock. [`identity.json`](source/2026-12-26-fast-value/identity.json) holds the hashes of what it rests on, among them the three nets that played and the PGN files, the results of all 400 pairs of each match, and the seconds of every cell and every training window, split into waiting and work on the card. The files themselves are in the bank `FAST-VALUE-20261226`, outside the repository. The sha256 of `identity.json` is `9ff00100d6bf70c12f115823adf63e5981ae6555f06be152580f97681f8aa117`.

Numbers are marked: **[M]** measured, **[C]** calculated, **[G]** guessed, **[R]** read in another record. "Direct" Elo is from matches between our own nets; Elo against Stockfish is about half of that.

## Why

- The idea was registered as [arm VR](2026-12-11-rl-scratch-gumbel-arm-vr-fast-value-rows.md) and withdrawn before it ran. There the fast moves were ordinary rows: they made more updates and thinned the policy's rows. Here the policy's rows, the updates and the optimizer's settings stay the control's.
- The fast moves cost no search. Encoding them and learning from them costs time, though, and in the line time is generations.
- **What speaks for a gain [R]:** in a small copy one fast move a stored row cut the value's error by 5.3%, every fast move by 2.7 to 4.7%.
- **What speaks for little [R]:** twice the games for the value at the same cost, a stronger form of the same idea, read +8.0 [−9.3, +25.4] and −4.2 [−20.4, +11.9] against Stockfish at 256 searches (runs VFE and VFE2). VFE's direct games read +34.4 [+11.5, +57.7].

**Hypothesis.** A net that also learns from fast moves leads the control by more than their time costs by A-2175, where the next net is due and every setting is opened again.

## The nets

| | C, the control | H | A | K, only after H PAYS |
|---|---|---|---|---|
| Positions that teach | 25%, as today | 50% | 100% | 25% |
| Rows an update | 512 stored | 512 stored + about 256 fast | 512 stored + about 760 fast | 512 stored + about 256 of the stored ones once more |
| What the added rows teach | – | the game's result | the game's result | the game's result |

**The same in all of them:** the start, A-933 with its optimizer and averages; the windows, generations 934 to 965; the line's own settings; the updates, about 275 a window; the 512 stored rows of each update, their order and their mirror coins; the code, the line's own pin `c099c9813`, for training and matches.

- **A fast move is shown once, a stored row twice.** In H a third of the value's push comes from fast moves, in A 60%. Half of a game's fast moves go into the window of their own generation and half into the next one, so they are as old as the stored rows beside them.
- **H takes as many fast moves from each game as it has stored rows,** at random. The choice is a hash of the game and the move, so every net and seed takes the same ones, and H's are among A's.
- **The policy learns what it learns in C.** It is averaged over the rows that have a policy. The loss is scaled so that each stored row keeps the weight that it has in C, also in the short last batch.
- **The value is averaged over all rows,** each weighted by one over the square root of its game's rows, stored and added ones together. The push stays as large and becomes less noisy. The useful part of the value head's step may grow by up to 1.22 (H) and 1.58 (A) times [C]. By runs FILL (+0.4 [−10.5, +11.4] direct) and VHD (+11.4 [−4.3, +27.1] against Stockfish) that is worth at most about 3 and 8 direct Elo [C].
- **The 5% of the games that are held out teach nothing,** their fast moves included.
- **Games without a result teach nothing** either. The ply cap cuts about one game in 11,000, and the loop stores no move of it.
- **The rows are rebuilt from the games' move lists.** At every stored move of every game the rebuilt planes, legal moves and result must be the stored row's, bit for bit, or no row of that generation is made.

## Price, bar and rule, fixed before any game

**P is what a setting costs the line until A-2175, in direct Elo:** `2 × 189 × ln(2175 / (975 + 1200 / r))`, where `r` is how many times as long a generation takes.

- **189 Elo against Stockfish** for each factor e of generations comes from the line's reading at A-975: +128.3 [107.4, 149.2] at 256 searches over A-495 [M]. Earlier readings gave 153 to 167. The higher number makes the bars higher.
- **A generation takes 230 s:** the line's 239.8 s [M] with players that [load ahead](2026-12-25-players-load-ahead.md).
- **The added seconds of the updates are measured** before the first game: window 934 of C, H and A, each alone on the card, in the order C H A A H C.
- **The other seconds are fixed numbers a row,** because this run's store holds every fast move and is read whole, which a live form would not do:
  - *Loading:* 57 µs for each row shown, measured on a busy processor with only the shown rows in the store. On a quieter one it was 35 µs, or 52 µs of processor time [M]; the line loads its own rows in 30 µs each, half of them read ahead [M]. The highest number is taken. It makes the bars higher by about 1 (H) and 3 (A) than 35 µs would.
  - *Encoding during play:* 0.11 ms a move over six players [C].
- **Two cells of the same net may be up to 5% apart** in the seconds of their updates; then their mean counts. If they are further apart, that net gets a third cell, and the middle one of the three counts counts. In an earlier timed run on this card such twins were 1, 2, 12 and 14% apart [M]. One second of the clock moves a bar by about 0.7 Elo.
- **A cell beside which another job was seen on the card does not count,** even if it ended well. It is laid aside and done again; after the fifth time in one launch the run stops and says so.

**The bar is 0.8 × (20 + P) direct Elo:** a gain of 20 after the price, of which 32 windows show about four fifths [C]. With the seconds expected now [C]:

| | Added seconds a generation | P | Bar |
|---|---:|---:|---:|
| H | 10.0 s | 8.8 | +23.0 |
| A | 30.0 s | 24.9 | +35.9 |

Of the seconds, 4.7 (H) and 14.1 (A) are updates, 4.0 and 12.0 loading, 1.3 and 3.9 encoding. As a rate, which this run cannot see, a generation has to teach 4.3% more with H and 13.0% more with A to break even.

All nets get equal updates, not equal time on the card. The extra time is charged in the bar instead.

**Deciding yardstick: the mean raw lead over the control of two seeds, in direct Elo,** from 400 pairs each at 256 searches.

```bash
python -IBu fv_tool.py read --inputs I --run R --out R/decision.json
```

1. **Seed 1:** C, H and A train at the same time. Then H and A each play C.
2. **Seed 2, for one net only:** the one that stands best against its bar, if it is at most 12 below it. It has a control of its own and 400 new pairs.

| Word | When | What follows |
|---|---|---|
| **PAYS** | the mean of both seeds reaches the bar | **If H pays,** K trains and plays H1, about an hour of the card. If H1 leads K by at least half of H's mean lead: the new positions matter, and a form for the live line gets a record of its own. If not, a larger value batch of stored rows is enough, and play needs no new rows. **If A pays,** K is not trained: it answers for H only, see the limits |
| **NO LARGE JUMP SEEN, RATE UNREAD** | anything else | Nothing is closed. The leads and their intervals are printed |
| **INVALID** | a check failed, or a match failed twice by itself | No number is shown. Find the fault, repeat |

**No word starts anything or is a claim of strength.** That needs 100 and 256 searches. The live line cannot do H today: its switch `fast_value_rows` stores every fast move as an ordinary row, which is VR's form. H needs new code and a new pin.

**How often the rule says PAYS [C from G]** (one match ±13 as one standard error, the luck of one training 7):

| True raw lead of H / A | 0 / 0 | 8 / 8 | 16 / 16 | 28 / 16 | 28 / 28 | 38 / 53 |
|---|---:|---:|---:|---:|---:|---:|
| H PAYS | 2% | 9% | 23% | 60% | 53% | 44% |
| A PAYS | 0% | 1% | 3% | 2% | 12% | 52% |

**My expectation [G]:** H leads by +12, somewhere from +4 to +40, and pays in about one case of five; A pays in one of twenty.

## The run

- **Data:** the line's stored generations 933 to 975, read only. Training seeds 2026122601 and 2026122602.
- **Openings:** BN's book (sha256 `5a4e168fce22727153ec7ee8ade6876e91057e4355123988b0fd54fe7ed08588`), lines 1 to 400 for seed 1 and lines 2,001 to 2,400 for seed 2. **Both sets have been played once by other matches:** lines 1 to 400 by [run BN](2026-12-23-bigger-net-stage1.md), lines 2,001 to 2,400 by [run RM](2026-12-25-route-match.md). That harms nothing here: no training has seen them, no net or setting of this run was chosen on them, and each net and its control play the same ones. Lines 401 to 2,000 stay free for the next net's final.
- **The matches** have run BN's command, settings and reader: 256 searches, no noise, tablebases, 400 pairs with both colours, 128 games at once.
- **Before the card:** the stored rows of 43 generations are copied (8 GB, because the line lets go of its old ones), and their fast moves become rows, about an hour of one processor thread and 5 GB.
- **On the card [C]:** 1.5 to 2.0 hours with the first seed, 0.9 to 1.3 more with the second, about 1 for K.
- **Memory [C]:** 4.6 GiB for C [M], about 6.5 for H and 10.4 for A. The clock's cells measure all three. If they do not fit together with 5% to spare, A trains by itself, which changes no net.
- **Jobs of another project:** every step waits for a free card. What breaks off beside such a job, or is stopped from outside, does not count: a window is trained again, and a match is laid aside unread and begun anew with the same openings and seed.
- **Recovery:** nothing to put back. The run reads copies of the line's rows and writes only into its own bank, `FAST-VALUE-20261226`. The same launch goes on after a stop.

**Checks, each of which makes the run INVALID:**

- Without added rows and with the line's own seed, window 934 gives the line's A-934 bit for bit: weights, optimizer, averages and the order of the rows.
- The same window gives the same net twice alone, and once more beside the others.
- In every window the trainer's own counts say: policy rows = the stored rows shown, value rows = stored and added ones. Order, coins and updates are the control's, no held-out row is shown, and each added row is shown once, as planned beforehand.
- The first update's policy loss is the control's within 0.1%. An added row that lacks its mark "no policy" is refused; the loader would have filled it in with "has one".
- BN's checks of a match, and the price sealed before its first game.

**Reported, not deciding:** value and policy loss on 10,000 games of generations 966 to 975, which no net here has seen; held-out minus training value loss beside the control's, because a net that learns its games by heart failed once before; and the shares of the trunk's gradient, which are read from the stored rows only. Losses do not rank nets of different recipes [R].

## Confounds and limits

- **The nets do not play their own training games.** All windows are games of the line's net, so a net's own mistakes never come back to it.
- **The value's batch grows with its rows.** Only K separates that from the new positions, and **K answers for H only:** it has H's number of added rows, about a third of A's. For A's number it would have to show each stored row about three times more, which would also test learning by heart. If A pays, that question stays open and needs a record of its own.
- **The mean label moves:** for the side to move it is +0.027 over the stored rows and lower over the fast ones [M]. It is part of what the fast moves bring, but another thing than more information.
- **One start and one net.** A younger or larger net may gain more or less.
- **The clock runs with the card alone,** the line does not.
- **Half of a generation's fast moves at each end** fall outside: A shows every fast move of 934 to 964, but only half of those of 933 and 965.
- **Not checked, because no processor can:** the memory and the time of H and A, and the proof against A-934 on the card. *(The run has read all three: [verdict](#verdict).)*

Tool: [`fv_tool.py.txt`](source/2026-12-26-fast-value/fv_tool.py.txt), beside [BN's](source/2026-12-23-bigger-net-stage1/bn_tool.py.txt) and [the grow run's](source/2026-12-21-grow-12-blocks-replay/gr_tool.py.txt), byte for byte. `tests/test_fast_value_tool.py` sends a small net through all of it and plants a fault for each check.
