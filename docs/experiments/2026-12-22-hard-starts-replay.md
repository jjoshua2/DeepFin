# 2026-12-22 · HS · Does self-play from Stockfish's move at our own mistakes teach a correction that carries over?

**[Verdict on 2026-12-23](#verdict-on-2026-12-23): DOES NOT.** No gain is shown, and one of +0.010 is ruled out at this precision. S − P of the margin is +0.0009 [−0.0015,
+0.0033]. No arm.

Written with the result known: S hardly took up the lesson even at the starts of its own training games, about 4% of the way from P to Stockfish. So "does not carry over" is only
half of the finding ([additions](#additions-written-with-the-result-known)).

**[Extra readings on 2026-12-23](#extra-readings-on-2026-12-23): nothing beyond plain self-play.** S − O of the margin is −0.0001 [−0.0026, +0.0024], P − O −0.0010 [−0.0034,
+0.0014]. The move that S chooses with 256 searches is not shown to be better either (−0.0013 [−0.0060, +0.0034]). The word stays.

**Launched 2026-12-22 21:03, read 2026-12-23 02:00.** The registration below is unchanged apart from its "Not launched" status and one dated correction in [the second
addendum](#second-addendum-mistakes-made-at-256-searches-2026-12-22-2104). Where it says that nothing is launched or made yet, it speaks of the time before the launch.

**Registration.** A coordinator who did not write this record reviewed it, merged it and
started it. It changes no setting of any run. It plays short games with nets that already exist and trains copies of one of
them. Nothing it makes enters the main line. An [addendum](#addendum-two-extra-readings-registered-before-the-launch-2026-12-22) registers two extra
readings. They leave the rule and the outcome word alone, and add one condition before a live arm is recommended.

## Why

- A CPU study of 2026-12-21 and its independent review looked at line F's own mistakes. After the move that Stockfish prefers, F's
  net rates the side that made it too low, by 0.13 in expected score. New self-play games from there end as Stockfish says, not
  as the net says.
- Ordinary self-play does not correct this. In 15 generations F closed 0.004 [−0.006, +0.015] of that gap. It rarely plays the
  better move, so it rarely sees the result.
- An arm that starts part of its games right after the better move would show the net those results. The review found the open
  question: **does the net learn from them, and does the correction hold at positions that it never visited?** Training on the
  banked games moved the value at their own mistakes by only 2.7% [0.3, 6.0] of the way to the result.
- A live arm would answer that late and in Elo. This test asks it directly, for about 2.5 GPU-hours.

**Hypothesis.** A net trained with such games separates the better move from the wrong one, at mistakes from other games, by at
least 0.010 more in expected score than a net trained with equally many games that began after sound moves.

## Design

| | S | P (placebo) |
|---|---|---|
| Start | line F's generation 435, raw weights | the same |
| Ordinary rows | F's banked generations 436 to 447, five of the six shards of each | the same rows |
| The sixth shard | games that began right after **Stockfish's better move at a mistake** | games that began right after **Stockfish's move at a sound move** |
| Rows, updates, order | 12 windows of the loop's own training phase | equal, window by window |
| Runs | five, seeds 2026122201, 2026122202, 2026122203, 2026122204, 2026122205 | five, the same seeds |

- **One in six rows is replaced** (about 17%), another shard each generation. The live arm would give a quarter of its games to
  the list, and such games are shorter, so about the same share of rows.
- **They weigh more than their rows.** F's recipe weighs a game in the value loss by the square root of its rows, so short games count
  for more. By F's game lengths the start games will carry about 21% of the value loss in S and 20% in P. The mixing step measures this in both groups. If
  S and P differ by more than 0.03, it stops before any training.
- **Same places.** The new shard holds exactly as many training rows in S as in P. At one seed both groups therefore fill the same
  places of every batch, and all other rows are identical. Without that, two groups could differ by the order of rows alone.
- **Settings:** line F's own, as in [run GR](2026-12-21-grow-12-blocks-replay.md), whose tool this one uses for them. The
  optimizer starts fresh in every run, with the usual 500 warm-up updates. The first window holds one generation.
- **Line F's net of generation 447 is shown beside the result and decides nothing.** It trained on F's own sixth shard, and with an
  optimizer that went on, so it differs from S in more than the starts.

### The start lists

Both lists are made on the CPU before the run, from F's banked games of the two generations before the one that is replaced.

1. **Search.** Stockfish looks at every ply after the opening with 2,000 nodes. Where the move played seems to lose 0.08 or more, it
   looks again with 20,000. A **mistake** loses 0.10 or more there. A **sound move** is a randomly drawn one that is not
   Stockfish's first choice and loses at most 0.02 in both looks. Two starts from one game lie at least 8 plies apart.
2. **S.** The game's moves up to the mistake, then Stockfish's move. A start is kept if the net that will play it still rates that
   move at least 0.10 below Stockfish (53% are).
3. **P.** For each S start, the unused sound move of the same phase (at least 23 men, 13 to 22, 7 to 12) with the nearest Stockfish
   value. It also begins right after Stockfish's move. It is not vetted.
4. At most 1,500 starts a group and generation, 1,368 to 1,500 in fact. No line is used twice, and no game gives starts to two lists.
   Every start has passed the collector's own check of a line, so no bad row can stop the collection.

**The list files.** One file a generation holds every start with its group, the banked game it comes from, the ply, the move played,
Stockfish's move, the value and the loss at 20,000 nodes, and the net's raw value. Their hashes are below. The deciding positions are kept apart: no list takes a
game that gave one, or a start that reaches the same position.

**The study chose its mistakes differently**, by a jump in the net's own search value that Stockfish then confirmed. Line F banked no
search values for its fast moves, and its raw values do not find the same moves: of 64 picks only 21 were the same. Stockfish alone finds
56% of the clear errors, and 87% of its picks are right. The study's selector found 24%, with 86% right, for twice the CPU time
a right pick. What this means for a live arm is [below](#after-a-pass-what-a-live-arm-still-needs).

### The games are played once

F's own nets play both lists, each generation's list by the net that played that generation, with F's own settings (play seed 2026122200). S and P games are
played side by side in one collection. All five seeds of a group train on the same games.

- **What it saves:** about 3.4 GPU-hours, against ten lines that play their own start games.
- **What it changes against a live arm:** the starts are F's mistakes and not the trained net's own; no run plays with what it has
  learned, so nothing can build up over generations; and all five seeds share one draw of games. **Luck in that draw is not in
  the interval, and nothing here measures it** (see the interval below).

## The deciding yardstick

**The margin:** the net's raw value after Stockfish's better move minus its raw value after the wrong move, for the side that
moves, in expected score (0 to 1). No search is involved. It is read at **596 mistakes from F's generations 428 to 433**, one a game.

**D** is the margin of S minus the margin of P after window 12, averaged over the five seeds, with the nets' weight averages. The command, on the CPU:

```bash
python -IBu hs_tool.py read --bank <bank> --out <bank>/run/decision.json
```

- **The interval** is run GR's: 1.96 sampling errors from 10,000 resamples of whole games, and the scatter between runs of one
  group times 2.306 × √(2/5), added in quadrature. Always five seeds a group, so the plain t value for eight degrees of freedom
  holds. GR's 3.6 pays for choosing the third pair by the scatter, which this test does not do.
- **The interval leaves out the draw of the start games**, which all five seeds share. Without that effect a true gain of zero passes in 0 to 2% of
  runs. If two draws differed by 0.002 (standard deviation, for each group), it would pass in 1 to 3%; by 0.003, in 3 to 5%; by 0.004, in 6 to 7% (the review's
  simulation). How large the effect is, is unknown.
- **Why not "repeats fewer old errors".** The review showed that any change of the net lowers that number, also a change for the
  worse. On the margin the weaker sibling line M and F are close (M +0.003 [−0.003, +0.008]).
- **For scale.** At F-435 the margin is −0.052 and Stockfish's is +0.216. The net rates the better move 0.113 too low and the wrong one 0.154 too
  high, and has the order right at 30% of these mistakes. A margin higher by 0.010 everywhere would make that 35%, by 0.020 41%. Line F's
  own margin rose by 0.010 from generation 431 to 447, but only by 0.003 [−0.001, +0.007] over the generations replayed here, 435 to 447.

### The deciding positions were confirmed by other judges

The selector is Stockfish, so a second look by the same search would confirm little. Each drawn pick was therefore searched again:

1. by the same Stockfish in a process of its own, with an empty 256 MB hash before every search and a million nodes, 50 times the selector's: once
   freely, once for each of the two moves alone. The wrong move had to lose 0.10 or more, and Stockfish's first choice at most 0.03;
2. at mistakes also by **Stockfish 14.1**, a 2021 version with another net, with a million nodes for each move. It had to put the better move
   above the wrong one.

| Of the 746 mistakes drawn | |
|---|---:|
| confirmed, and used | 596 (80%) |
| the move played loses less than 0.10 | 96 (13%); in 73 of them it still loses 0.05 or more |
| Stockfish's first choice turns out more than 0.03 below the best | 54 (7%) |
| Stockfish 14.1 disagrees about the order | 0 of the 596 |

Of the 758 sound moves drawn 605 were confirmed, with at most 0.03 lost by either move. 494 of them are used, each matched to a mistake of the
same phase; their Stockfish values differ by 0.019 on average.

### Guards against harm

The first three are S minus P after window 12, the fourth is S against the start, F-435. They are read before D.

| Guard | Read on | Broken when the difference |
|---|---|---|
| Policy loss | ordinary held-out rows of generations 440 to 447 | reaches +0.0075 nats |
| Value loss | the same rows | reaches +0.0075 nats |
| Mean raw value | the same rows | reaches ±0.005 expected score |
| Distance from Stockfish at sound moves | 494 sound moves from generations 428 to 433, matched to the mistakes | reaches +0.005 more than F-435's (below) |

- The third asks whether the net has become too optimistic for one side in general.
- **The fourth asks whether the net has lost its judgement of sound moves.** At each of them it takes the distance between S's margin and Stockfish's, and
  compares the mean with F-435's (0.053). Today's nets rate Stockfish's move too low there as well, by 0.03 on average, so a rise first brings them nearer. Past
  Stockfish's margin, or with values that scatter more, the distance grows. S minus P would be the wrong measure: P trains on just such moves and may improve there
  without any fault in S. It is reported.
- **They can be resolved.** 0.0075 nats is the policy loss that F gained on these rows in its last eight generations. Between F's nets of
  generations 423, 431, 439 and 447 the value loss varied by 0.002 (standard deviation) and the mean raw value by 0.001. The distance of F's and M's later nets differs from
  F-435's by −0.004 to +0.001, with a sampling error of 0.002. F-435 would reach the limit if every margin rose by about 0.06, or if each of its values got a fresh error of about 0.02 (standard deviation).
- The difference counts. For the first three its interval is shown beside it. An interval that has to stay inside the limit would raise false alarms at the
  scatter expected here.
- **The rows are ordinary games only**, from the five shards that both groups kept. Start games that the loop would hold out are left out of
  the rows altogether, so no held-out loss here includes them.

## Outcomes

Read from the top; the first rule that fits gives the word.

| Word | Rule | What it leads to |
|---|---|---|
| **INVALID** | a check below fails | No reading: D is neither printed nor written. Find the cause first. |
| **HARM** | a guard is broken | No arm in this form, whatever D says. The broken guard says what to change first: the share, or the vet that keeps only positions rated too low. |
| **CARRIES OVER** | the interval lies above zero, and D is at least +0.010 | Measure what the lists cost a running collector (below). If that is at most 10%, register a live arm. |
| **DOES NOT** | the interval's upper end is below +0.010 | No arm. |
| **UNRESOLVED** | everything else | No second draw by rule. The numbers go to the owner with a recommendation. |

- **Why +0.010 and not more.** The first draft asked for +0.020 as a point limit, which would have turned down half of all runs with a true gain of
  exactly +0.020. It was lowered before anything was read. A wrong "no" drops a promising idea; a wrong "yes" only costs a live arm that is judged on
  its own.
- **A pass that does not improve the order counts as a change of calibration.** Pulling every value towards 0.5 raises D without putting one pair of moves in the right
  order. At D = +0.010 that would cost about 0.014 nats of value loss, so the guard stops it, but up to about +0.006 of a pass could come from it. So if the interval of "order right"
  (S minus P) does not lie above zero, the word stays, the tool says so beside it, and the arm goes to the owner for a decision instead of being recommended.
- **A pass is not a strength claim.** It says that the correction reaches positions that were not visited. The live arm still has to
  show Elo, and by the review's figures a panel of the usual size finds a true +20 in only 46% of cases.

**Power**, simulated with a sampling error of 0.0025. Each cell gives CARRIES OVER / UNRESOLVED / DOES NOT in percent.

| True gain | scatter 0.004 | 0.006 | 0.009 |
|---:|---:|---:|---:|
| 0 | 0 / 25 / 75 | 1 / 47 / 52 | 2 / 68 / 30 |
| +0.010 | 50 / 48 / 2 | 44 / 54 / 2 | 29 / 68 / 2 |
| +0.020 | 100 / 0 / 0 | 98 / 2 / 0 | 82 / 18 / 0 |
| +0.030 | 100 / 0 / 0 | 100 / 0 / 0 | 99 / 1 / 0 |

**Why five seeds and not three.** The start games are played only once, so two more seeds cost about 45 minutes. The interval shrinks to about
0.7 of its width. Three seeds gave, at a scatter of 0.006, 1 / 69 / 30 for no gain and 81 / 19 / 0 for +0.020.

The scatter between runs is unknown until the run. No two runs of one recipe exist to measure it on. Two readings bound the guess: lines F and M, which trained apart
for 24 generations with different searches, differ by 0.003 to 0.004 on this yardstick; and F's own margin varied by 0.004 (standard deviation)
between nets four generations apart. My guess is 0.003 to 0.006, where a true +0.020 is found in at least 98% of runs. **A true gain of exactly
+0.010 passes in at most half of all runs, with any number of seeds**, because the estimate has to reach the same number.

**Checks before D is read.** Every run has 12 sealed windows with the planned and equal updates and a carried optimizer. At each seed
S and P filled the same places in the same order, and the seeds in five orders. No held-out row was presented. All runs started at the
same held-out loss. The scorer reproduces the loop's own held-out reading to 0.001. The deciding positions are the pinned ones. And P
learned: on the ordinary held-out rows it covers at least half of F's way from 435 to 447.

After INVALID: repair the fault, note it in the bank with the date, move `run/decision.json` aside under a name that says INVALID, launch
again. Only an INVALID file may be moved.

**Reported, not deciding:** the values after the better and after the wrong move separately, the share of mistakes at which the
order is right, S minus P of the margin at the sound moves, the same contrasts after windows 4 and 8, and all of it for F-435, F-447 and Stockfish. Also
the raw value at 480 starts of each group whose games were played for training, which helps to tell "not learned" from "learned, but not carried over". The
start position itself is often not among the training rows: some of the games are held out, and only part of the plies become rows.

## Stops

- `HOLD` in the bank keeps the run from starting. Only the coordinator removes it.
- `STOP` in the bank ends it at the next generation or window. The same launch command goes on from there.
- The driver stops by itself when a stage fails, when the start games fill less than 80% of the places, or when a stage passes its wall limit
  (play 90 minutes, an arm 30, the scoring 20).
- Another GPU job makes a stage wait: ten minutes a try, 18 tries.

## Cost

| Stage | Where | Expected |
|---|---|---|
| Lists and deciding positions | one CPU core, before the run | about 7 core-hours |
| Start games, 12 generations | GPU | about 30 min |
| The two groups' rows | CPU | about 6 min |
| Ten runs of 12 windows | GPU | about 112 min |
| Scoring | GPU | about 5 min |

**About 2.5 GPU-hours** (range 2.0 to 3.5). F's own phases on these generations are the basis: a collection took 308 s for 3,840 games, a training phase 67 s (median, 160 s at worst), of which this run leaves
out the process start, the snapshot and the gradient probe. So about 55 s a window is expected. Disk: about 7 GB. Start nothing
else on the GPU meanwhile: `hs_tool.py` is not in the GPU gate's list of entry points, so another launcher cannot see it while a stage loads.

## Commands

The tool is [`hs_tool.py.txt`](source/2026-12-22-hard-starts-replay/hs_tool.py.txt). The bank `HARD-REPLAY-20261222` runs a byte-identical
copy, beside a byte-identical copy of GR's [`gr_tool.py.txt`](source/2026-12-21-grow-12-blocks-replay/gr_tool.py.txt).

| Step | Command |
|---|---|
| Before the run, CPU (done) | `cpu.sh find --only deciding`, `cpu.sh deciding`, `cpu.sh find`, `cpu.sh lists` |
| The plan, the hashes and a dry check, once run VP has ended | `bash <bank>/finish.sh` |
| Check without starting | `DRY=1 bash <bank>/launch.sh` |
| Start, or go on after a stop | `bash <bank>/launch.sh` |
| What it runs, in order | `hs_tool.py play`, `mix`, `setup` for ten arms, `train` S_1, P_1, S_2, P_2 and so on to P_5, `score`, `read` |

## After a pass: what a live arm still needs

- **Its price in CPU time, which this selector changes.** Stockfish alone, looking for mistakes only, takes 0.65 core-seconds a banked game and finds 1.74 mistakes in each (120 games of generation
  446). With half of them passing the vet, 960 starts (a quarter of a generation) need about 1,100 games and **720 core-seconds a generation**, 480
  starts 360. A generation lasts about 374 s, so that is two cores, or one, kept busy. The study's selector was priced at 1,700 to 3,000 core-seconds for
  960 starts.
- **No search values from the collector.** The study's selector needed the search value of every move in the game record. Stockfish alone
  needs only the moves, which are there already.
- **A measurement beside a running collector**, after run VP or in a quiet stretch: six collections of 1,920 games by F-447, in turn with and
  without the list maker on the free cores beside them, about 18 GPU-minutes. If the collector gets more than 10% slower, halve the share or stop.
- **A start list in the collector:** built and merged (#2115). The review of that change left four points for the arm's record: state
  the start games' share of the value loss beside their share of the rows; compare held-out losses on book games only; say which count the
  false-resignation stop reads, since list games may resign wrongly more often; and require that each generation took as many
  starts as it wanted.

**Starting after both moves** is a possible later test and is left out here. After the wrong move the net is off by more
(0.154 against 0.113 after the better one, at the deciding positions). But ordinary games do play that move, and F does correct it there, by 0.033 in 15
generations. And self-play from there punishes the mistake only in part, so its results teach a weaker lesson. It is worth a test
only if S passes and the wrong move turns out to be what still keeps the order wrong.

## The frozen inputs

The twelve lists were finished on 2026-12-22 at 09:30, before anything of this run had been played or trained.

| File | Pairs | sha256 |
|---|---:|---|
| `starts_436.jsonl` | 1,497 | `02cace60bcd558e1e2ade86085773aff9d13c5554572d0327c14c0f912d5c118` |
| `starts_437.jsonl` | 1,500 | `93391a6d6aa9b525536a5c99655f95efc540d15b4ec00a13d86ce82bca3791e9` |
| `starts_438.jsonl` | 1,500 | `7a717276f9faf55fed8975c7b3fe858abda0b5021524394dc054f4722180b199` |
| `starts_439.jsonl` | 1,500 | `d4da57b186b7af9210b714f0e4a918978668b90b006e831c7b7be14d7d4b3365` |
| `starts_440.jsonl` | 1,492 | `6d1b2cdf6c9b51c07154f84a329806dcfe8d4d4178b76368dd38fe47fac59cd5` |
| `starts_441.jsonl` | 1,459 | `231274261ccd9e3ebbdddd9edaa32b2f76b97699e4572454ac8ae78214382343` |
| `starts_442.jsonl` | 1,454 | `6665406de8df0af34f0a8ad373b88f842cde225dfde52cc05a34a94ade3ca59e` |
| `starts_443.jsonl` | 1,412 | `162ac4e09adacc98ea5b05314fdab492af615917a33e184cd14b33069b717e1d` |
| `starts_444.jsonl` | 1,458 | `21525a4a320c7761339f546006662d162dc74b059b936d1018146d40be2accf6` |
| `starts_445.jsonl` | 1,470 | `82355e3c98dbb716b8bb58a626e6ace67be7699174b23922a855a913ea30a523` |
| `starts_446.jsonl` | 1,368 | `b0aa06f27932def6e7c9872e233cfcdf97472a34a2d322bd9703674089176bbc` |
| `starts_447.jsonl` | 1,500 | `3586bfe483c9b403f30a373dc8e27983a6f918e34f4ca80f02ae39c9ca2e1e36` |
| `deciding.jsonl` | 596 mistakes, 494 sound moves | `52da17b13453eac438a252b82c2a564289de4c911c61e240e372d9b8d4b3efdc` |

- **The two groups' starts, on average:** Stockfish's value 0.500 (S) and 0.502 (P), 19.3 and 19.8 men, ply 63 and 59. The matched values differ by 0.014 on
  average and by 0.150 at most. The net's raw value is 0.292 at S's starts and 0.449 at P's: that is the vet at work.
- **S's games will probably be shorter.** In the banked games 37 plies followed S's starts and 45 followed P's. If the new games are as long, S needs about 1,280 games
  for the shard's rows and P about 1,050. The lists then suffice in every generation (S reaches 108% to 122% of the places), and the start games carry 21% of the
  value loss in S and 20% in P.
- **Left out:** five starts that share a game or a position with the deciding set.
- **Checked by a separate script:** the vet at every S start, the pairing, the deciding set's games and positions, no line used twice, and no game in two
  lists. Eight positions occur two or three times, reached by different moves.
- **`plan.json` is still to be made.** It holds these hashes, the constants of the registered plan, and the hashes of F's banked rows and nets. Making it reads all those
  rows, about 190,000 small files, which the rules of run VP do not allow while VP plays. `finish.sh` makes it when VP has ended, and stops if one of its
  hashes differs from this table. The launch refuses without it, and checks every hash in it again.
- **The review's second look** checked all pairs and hashes with code of its own, and recomputed the raw values of 320 starts with a separate implementation of the net. In a deeper search (200,000
  nodes) of a random sample the move played still loses 0.10 or more at 88% of 94 S starts, and at none of 93 P starts.

## Recovery

Nothing live depends on this run, so there is nothing to roll back. At most one generation of games or one window is lost by a stop. The
per-row losses and per-position values of every scored net are banked, so a corrected reading needs no new training.

## Limits

- **Fit is not strength.** A better ordered pair of values need not change a move at 256 searches.
- **Twelve generations without feedback.** An effect that needs longer, or needs the net's own new mistakes, is not seen.
- **Stockfish names and confirms the mistakes.** Two versions with different nets are better than one, but both are Stockfish. The results
  of the review's 118 new games, which agree with it, are support of another kind.
- **S differs from P in two ways:** its games follow mistakes, and it holds only starts that the net rates too low, as the live arm would. A pass cannot say
  whether the mistake or the underrated start matters. The guards look for the optimism that the second could cause.
- **P teaches some of the same correction.** 34% of P's starts are also rated at least 0.10 too low. The mean gap to Stockfish is 0.208 at S's starts and 0.054 at P's. So D probably
  understates what S would do against ordinary games: a pass is safer for it, and a DOES NOT is weaker.
- **One draw of start games serves all seeds**, and its luck is outside the interval.
- The sixth shard of F's rows is missing from both groups, and both saw slightly fewer ordinary rows than F did.

## Proven before launch, on the CPU

**The whole path with a tiny net** (two blocks), every stage with this tool: 8,069 real rows (part of two shards from each of generations 436 to
439), real games for the lists, four generations. It ran twice from the start with three
seeds a group. The fourth and fifth seed were added to the second pass when the design went from three to five.

- **Rows.** Each of the 3,496 new rows equals the row that was played: input, policy target and result. S holds only games from S starts and P only
  games from P starts. No start game of the held-out 5% is among them, and the kept shard is line F's own.
- **Equal terms.** S and P had the same number of new rows in every generation and 21 updates in every run. At each seed they filled the same places
  in the same order, and the five seeds gave five orders. All ten runs began at the same held-out loss.
- **Weight in the value loss:** 27.5% for S and 27.4% for P, at 30% of the rows.
- **Stops.** The games were killed in their second generation and one run in its third window; both went on from what was sealed. The two passes, killed
  at different moments, ended with the same games and the same weights in all six runs that both had, bit for bit.
- **The brake works.** With lists too short for the places, `mix` stopped before any training.
- **Scorer.** It reproduces the loop's own held-out reading of all 20 nets to 2e-7.
- **The reader** gave a word and an interval, marked as a proof run without a decision. The repository's test plants each failure and each broken guard, and covers the choice of the
  starts and which games reach which group.

**The real inputs.** The deciding positions and the start lists were made with this tool. The settings check found no difference from generation 447's
training beyond those that run GR allows.

**Not proven.** Nothing ran on a GPU: speed, memory and mixed precision are taken from line F, whose collection and training these are. The GPU's
Python 3.10 has only compiled the tool. The scatter of real runs is unknown.

## Addendum: two extra readings, registered before the launch (2026-12-22)

The owner asked for them. **Both are reports: the rule, the guards and the outcome word above stay as they are.** When this was written no start game had been played and nothing
had been trained.

**One consequence is added.** After CARRIES OVER the rule leads to a live arm if the lists cost a running collector at most 10%. From now on that arm is recommended only if
S − O is clearly above zero too (below). Otherwise it goes to the owner with this result.

Both begin after the ten registered runs, once `run/decision.json` is written. They get a tool and a folder of their own. The registered tool,
plan and lists are not touched. After INVALID neither is read until the run has been repaired.

### Group O: the main line's own games

**Why.** P teaches part of the same correction (Limits). So DOES NOT can mean that neither group learned anything, or that both did. O tells
these two apart.

**What.** Five more runs, O_1 to O_5, with the same starting net, seeds, 12 windows and settings. Their sixth shard is F's own, the one that the
start games replaced in S and P.

**The same places.** O's sixth shard holds that shard's training rows in stored order, as many as the start games gave S and P (`new_rows`), and none of its held-out rows. S and P have none there
either. So rows, updates and order are equal in all three groups at each seed. If the start games fill the whole shard (`new_rows` equals `places`), O trains on every training row of F's
shard. That is expected in each generation, since S's lists reach 108% to 122% of the places. If they fall short, O loses the same number of rows as S and P. The reading applies the registered checks to S
and O and to P and O, among them the order of the places, and gives no S − O and no P − O if one fails.

**Reported:** S − O and P − O of the margin after window 12 at the 596 mistakes, each with the interval of D. Beside them the two values
apart, "order right", the distance at the sound moves, and the policy and value loss of O.

**O differs from S in more than the mistakes.** S's sixth shard begins in the middle of a game, after a move by Stockfish. Its games are shorter, so it has more rows from the middle and the end of
games, and they weigh more in the value loss (about 21% against 17%). F's shard, like the lists, is one draw that serves all five seeds. The interval leaves that luck out.

#### What S − O can mean

**"Clearly above zero"** asks for three things: the interval of the margin lies above zero, the difference is at least +0.010, and the interval of "order right" lies above zero too. If only the
last is missing, the gain is named a change of calibration and does not count as clearly above zero. The first row that fits counts.

| Word | S − O | P − O | Reading |
|---|---|---|---|
| any but INVALID | interval below zero | any | At these positions the start games teach less than plain self-play. This is said first, right beside the word. |
| HARM | any other | any | The broken guard decides. P − O and O's losses only show whether P has the same fault. |
| CARRIES OVER | clearly above zero | any | S beats the placebo and plain self-play. The live arm to which the rule leads is recommended. |
| CARRIES OVER | not clearly above zero | any | S beats P, but is not shown to beat what the main line does anyway. The rule's next step stays, the cost measurement. The live arm goes to the owner and is not recommended. |
| **DOES NOT** | **clearly above zero** | **clearly above zero** | **Both kinds of start games teach something that plain self-play does not, and choosing mistakes adds less than 0.010 to it.** See below. |
| DOES NOT | clearly above zero | not clearly above zero | The two stand on different sides of a line, but D says that they are close. No claim. |
| DOES NOT | not clearly above zero | any | S is not shown to teach more than plain self-play. No arm, as the word says. |
| UNRESOLVED | clearly above zero | clearly above zero | To the owner, as registered. This speaks for start games. Whether they have to follow mistakes stays open. |
| UNRESOLVED | clearly above zero | not clearly above zero | To the owner, as registered. This speaks for a live arm. |
| UNRESOLVED | not clearly above zero | any | To the owner, as registered. Nothing here speaks for a live arm. |

If the interval of P − O lies below zero, D is partly P's loss and not S's gain. That is said beside every word, and S − O is then the number to quote for S.

**The case in bold.** The word stays DOES NOT, and there is no arm of S's kind on the strength of this run. What it would justify is a new test of starts after sound moves, with its own
registration. Such starts need no mistake, but they still need Stockfish, to find its move and to show that the move played was sound. Three things would stay open, and the report has to name them:

- P is not free of S's correction, since 34% of its starts are underrated too. So it could be these starts that teach.
- Both groups see more positions right after a Stockfish move than O does, and the deciding positions are of that kind.
- Both have more rows from the middle and the end of games, and a larger weight in the value loss. That alone could raise the margin, without any move by Stockfish.

D is S − O minus P − O, so the three numbers are not independent evidence.

### The searched move

**Why.** The margin is read without search. This reading asks whether the engine also chooses better moves.

- **Nets:** the weight averages after window 12 of S, P and O (15 nets), and F-435 and F-447.
- **Search:** the main line's own, with 100 and with 256 searches and without root noise. One search a net, position and budget, at the 596 mistakes and the 494 sound
  moves.
- **Loss of the chosen move:** Stockfish's value of the better move minus its value of the chosen one, in expected score for the side that moves. Each move is searched
  alone, by a Stockfish in a process of its own, with an empty hash and a million nodes, as for the deciding positions.
- **The first number** is S − O of the mean loss at 256 searches over the 596 mistakes. Below zero means that S's moves lose less.
- **Beside it:** S − P, the same at 100 searches, the sound moves, and the mistakes split by how the banked game had chosen the move: 508 were fast
  moves (16 searches), 88 were moves with 100 searches. All with the interval of D, over the same five seeds.

**Only S − O and S − P count.** The losses of F-435 and F-447 are printed for scale and are no evidence. The mistakes are F's own, and any net that has moved away from F repeats fewer of them. In the
first study's searches at such mistakes the mean loss was 0.146 for the net that had made them, 0.150 for the same net with another seed, 0.119 for F-447, and 0.118 for a net
15 generations *older*.

**S − O is not free of this effect either.** If S has moved further from F-435 than O has, its loss falls for that reason alone. Two things are therefore reported beside the first number:

- how often the move of S, P and O differs from F-435's at the same number of searches;
- the loss at the sound moves. "S chooses better moves" is said only if the interval of the first number lies below zero and S's mean loss at the sound moves is not higher than O's.

This reading has no limit and gets no word. How small a difference it resolves is not known beforehand. With many numbers side by side, one interval that misses zero proves
little, so the first number is named here.

### Cost of both

| Part | Where | Expected |
|---|---|---|
| O's five runs | GPU | about 56 min |
| Scoring O, and the searches of 17 nets | GPU | about 10 min |
| Stockfish on the chosen moves | one CPU core | 1 to 2 hours |

The tool is written while the registered runs are on the GPU, proven on the CPU with the tiny net, and reviewed before it runs.

## Second addendum: mistakes made at 256 searches (2026-12-22, 21:04)

A report. It decides nothing and changes nothing above. The set was confirmed before run HS started, and this text was written down before the run had trained its first net. Its
review added two things while the start games were still being played: when the last sentence may be used, and that there is one opponent.

**Why.** 508 of the 596 deciding mistakes were fast moves with 16 searches. In matches the engine moves with 256. There it makes clear mistakes less than half as often: the finder
names 1.17 a hundred moves in matches at 256 searches, and 2.68 among the fast moves of self-play. (Other positions and another opponent play a part in that too, not only the
searches.) 85% of S's starts follow a fast move too. Does a correction learned from them reach the mistakes that cost points in matches?

**The set.** HS's own finder went through 643 banked match games that F-438 to F-441 and F-444 to F-447 played with 256 searches, all against one opponent, Stockfish (dev-20260420)
with 1,024 nodes a move, and named 360 mistakes by F's side. One was left out because an earlier game had given the same position. No start of a list and no deciding position
equals one of them, before the move, after the better move or after the wrong one, and none of them lies on the way to one of the 35,220 starts of both groups. One random mistake a
game was drawn, 257 in all. Each was confirmed like the deciding positions: a million nodes for a free search and for each of the two moves alone, and Stockfish 14.1 for their
order.

(Corrected on 2026-12-23, when HS was read: the first version called the opponent lc0, after the name of a field in the games' settings. So Stockfish was the opponent and, in
separate and deeper searches, also the judge. The set, its hash and what may be said are unchanged.)

| Of the 257 drawn | |
|---|---:|
| confirmed, and used | 192 (75%) |
| the move played loses less than 0.10 | 49 (19%) |
| Stockfish's first choice turns out more than 0.03 below the best | 16 (6%) |

The 192 mistakes come from as many games and from 178 openings: a match plays each opening with both colours, and several nets played the same ones. So the interval resamples whole
openings, and games of one opening stay together. The confirmed set, with the number of the opening at each mistake, has the sha256
`10782cf5bf18595b591eef67535869815e2e14511c47abb99bbcec1b0408743f`.

**Reported** for S, P and O after window 12, as S − P and S − O with the interval of D:

- the margin and the share of mistakes at which the order of the two moves is right;
- the loss of the move that each net chooses with 256 searches, without root noise, by the same million-node search as in the first addendum.

**S − P is the cleaner contrast here.** The nets that made these mistakes had trained on all six of F's own shards, as O does. So O resembles them more than S and P do, and may
repeat more of their mistakes for that reason alone. S and P are equally unlike them.

**What may be said.** After CARRIES OVER: "the correction reaches these mistakes", but only if the intervals of S − P lie above zero for the margin and for the right order.
Otherwise it is not shown. That would not mean that it stops short of them: the set has 192 mistakes instead of 596, so its sampling error is about 1.8 times as large. After any
other word the numbers are given without this sentence, since the run has then shown no correction that could reach anything.

This adds less than a minute of GPU time to the searches, and about 20 minutes of Stockfish on one core.

## Verdict on 2026-12-23

**DOES NOT:** no gain is shown, and one of +0.010 is ruled out at this precision. S − P of the margin is +0.0009 [−0.0015, +0.0033]. No arm.

The sentences of this section were written before the result existed. A script chose them by the registered word and filled in the numbers. Two things are later: the
[additions](#additions-written-with-the-result-known) at the end, and the two counts of games under "The run", which the script had tripled because the log held the mixing step
three times.

**Evidence.** [`decision.json`](source/2026-12-22-hard-starts-replay/decision.json) is the registered reading as the tool wrote it: every contrast after windows 4, 8 and 12, with
the mean of each of the ten runs. [`identity.json`](source/2026-12-22-hard-starts-replay/identity.json) names what it rests on:

- the bank `HARD-REPLAY-20261222`, outside the repository, with the played games, the nets, the driver's log and the values of every scored net position by position;
- the sha256 of the plan, the deciding set, the twelve lists, the last seal and net of each of the ten runs, and all score files;
- the start games, rows and replaced shard of every generation in both groups, and the scorer's readings beside the loop's own;
- the numbers of the additions that `decision.json` does not hold.

### The deciding reading

The margin is the raw value after the better move minus the raw value after the wrong one, in expected score.

| Margin after window 12 | Value |
|---|---:|
| **D = S − P, at 596 mistakes** | **+0.0009 [−0.0015, +0.0033]** |
| S, mean of five runs | −0.0482 |
| P, mean of five runs | −0.0491 |
| F-435, where all runs began | −0.0516 |
| F-447, the main line | −0.0484 |
| Stockfish | +0.2157 |

D is 0% of the distance that is left between P and Stockfish. The sampling error is 0.0011, and two runs of one group scatter by 0.0008, below my guess of 0.003 to 0.006.

| Seed | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| S | −0.0491 | −0.0474 | −0.0489 | −0.0484 | −0.0472 |
| P | −0.0499 | −0.0483 | −0.0498 | −0.0482 | −0.0491 |
| S − P | +0.0008 | +0.0009 | +0.0009 | −0.0002 | +0.0019 |

### The guards, read before D

| Guard | Difference | Limit | |
|---|---:|---:|---|
| Policy loss, S − P | +0.0009 [−0.0008, +0.0027] | +0.0075 | held |
| Value loss, S − P | −0.0018 [−0.0051, +0.0015] | +0.0075 | held |
| Mean raw value, S − P | −0.0001 [−0.0009, +0.0006] | ±0.005 | held |
| Distance from Stockfish at sound moves, S − F-435 | −0.0013 | +0.005 | held |

At the sound moves the distance from Stockfish's margin is 0.0519 for S, 0.0522 for P and 0.0532 for F-435.

### Reported beside it

| S − P after window 12 | Difference |
|---|---:|
| value after the better move | +0.0023 [−0.0001, +0.0048] |
| value after the wrong move | +0.0015 [−0.0009, +0.0038] |
| mistakes with the right order | −0.7 [−2.7, +1.2] percentage points |
| margin at the sound moves | −0.0002 [−0.0018, +0.0014] |
| value at 480 S starts from the training | +0.0082 [+0.0052, +0.0112] |
| value at 480 P starts from the training | +0.0005 [−0.0015, +0.0024] |

| Margin, S − P after window | Difference |
|---|---:|
| 4 | +0.0013 [−0.0003, +0.0029] |
| 8 | +0.0013 [−0.0008, +0.0033] |
| 12 | +0.0009 [−0.0015, +0.0033] |

- **Order:** It is not shown that S has the right order more often than P.
- **S learned at its own starts.** At 480 starts whose games were in S's training, S rates the side that made the better move higher than P does, by +0.0082 [+0.0052, +0.0112]. So
  the lesson was taken up where it was taught; the question is only how far it reaches.
- **Where D comes from:** D is the change after the better move (+0.0023) minus the change after the wrong one (+0.0015). Two changes of the same sign and size would be optimism
  for the side that has just moved, and no better judgement of the moves.

### What follows

- **No arm.** The interval's upper end is below +0.010.
- **This "no" is weaker than a "yes" would have been.** P teaches part of the same correction, since 34% of its starts are also rated too low. So the word can mean that neither
  group learned to separate the moves, or that both did. Group O tells these apart, and that is what it was registered for.
- **What it does not refute:** starts at both sides of a mistake, a larger share, or more generations. None of them was tested, and none is supported by this run.
- **The recipe is still the main line's.** Run VP adopted neither of its changes, so this reading holds for the recipe that goes on.

### The run

- **Launched 2026-12-22 21:03**, read 2026-12-23 02:00, at the pin `53784920c`. 4.5 hours on the GPU; about 2.5 were expected.
- **Start games:** 38 minutes for twelve generations; about 30 were expected.
- **Places:** every place of the replaced shards was filled in all twelve generations, with 12,930 games in S and 11,066 in P. Start games were 16.0% of the rows and 20.2% (S) and
  19.1% (P) of the value loss.
- **A window took 100 s** (median of 120).
- **Stages that waited or were started again:** 1; ended with an error: S_2 rc=8, S_4 rc=124, P_4 rc=124.
- **All registered checks passed.** Every run made 3,058 updates.
- **`plan.json`** was made on 2026-12-22 at 14:55 by `finish.sh`, after run VP had ended its training, with the hashes of [the table](#the-frozen-inputs).

**Not read yet:** group O, the searched move and the second set of positions. They can start now and follow as a dated addition. They cannot change the word.

### Additions, written with the result known

2026-12-23, 02:04. They change neither the word nor what follows from it.

**1. The net hardly took up the lesson even where it had seen it.** "Does not carry over" is only half of the finding.

| Raw value for the side that has just moved, after window 12 | At 480 S starts from the training | After the better move, at the 596 mistakes |
|---|---:|---:|
| F-435, where all runs began | 0.3228 | 0.4175 |
| P | 0.3188 | 0.4141 |
| S | 0.3271 | 0.4165 |
| **S − P** | **+0.0082 [+0.0052, +0.0112]** | **+0.0023 [−0.0001, +0.0048]** |
| Stockfish | 0.5251 | 0.5306 |
| S − P as a share of the gap between P and Stockfish | 4% | 2% |

- **The games did hold the lesson.** Over all 17,610 games played from S's starts, of which 12,930 gave S its rows, the side that had made the better move scored 0.499 ± 0.007.
  Stockfish had said 0.500 there, and the net 0.292. At the 480 starts of the table the score was 0.552 ± 0.041.
- **The sentence above, that the lesson was taken up where it was taught, was too generous.** S did learn something there, since the interval lies above zero, but very little. With
  so little learned, this run says little about how far a well learned correction would reach.
- **It agrees with the study before this run:** training on the banked games had moved the value at their own mistakes by 2.7% [0.3, 6.0] of the way to the result.
- **Whether more windows would teach more is open.** The number at the 480 starts was +0.0025 after window 4, +0.0055 after window 8 and +0.0082 after window 12. New starts are
  enough to explain that rise: each window adds those of one generation, so after window 4 only a third of them had been trained on. The 160 starts of generations 436 to 439 alone
  went from +0.0037 to +0.0086 between windows 4 and 12, by +0.0049 [−0.0019, +0.0117], which neither shows nor rules out that the same starts go on rising. D itself did not rise
  (+0.0013, +0.0013, +0.0009).
- **Why so little was learned is not known.** The net saw each row only twice, in its own window and in the next one (those of generation 447 once), as in the main line. That, the
  share of start games, the number of windows and the weight of the value loss were all fixed here.
- "From the training" means that their games were played for it. The start position itself is often not among the rows, as registered.

**2. The run was slow and was interrupted three times.** Other jobs filled the machine. A full window took 47 to 223 seconds, where 55 had been expected.

- **S_2** was refused by the GPU gate at 22:18, before it had trained anything, and started ten minutes later.
- **S_4** reached its limit of 1,800 seconds at 00:25 in window 11, and **P_4** at 01:05 in window 12. Both stops ended the drive, as registered. The same launch command went on
  from the last sealed window: S_4 trained window 11 again and then window 12, and P_4 trained window 12 again.
- **The two resumed runs count like the others.** The unfinished window was thrown away and trained afresh from the sealed weights and optimizer. All registered checks hold for
  them: the planned updates, an optimizer that was carried on, and at seed 4 the same places in the same order in S and P. So the window 11 that S_4 trained again served the same
  order as that of P_4, which was not interrupted. Time plays no part in the training itself, which is a fixed number of updates.
- **Their numbers do not stand out in a way that matters.** At seed 4, S − P of the margin is the lowest of the five, −0.0002 against +0.0008 to +0.0019, and at S's own starts it
  is +0.0084 against +0.0074 to +0.0090. P_4 has the highest value loss of its group, by 0.0007. Without seed 4 the mean of D would be +0.0011, still far below +0.010.
- **Not shown:** that a resumed run ends bit for bit where an uninterrupted one would. That was shown on the CPU with a tiny net, not on the GPU.

**3. No live arm, as registered.** The extra readings were started at 02:01. S − O and P − O follow from them, and the word stays whatever they say.

## Extra readings on 2026-12-23

**Neither kind of start games is shown to teach more than plain self-play. The word stays DOES NOT, and there is no arm.** These are the reports that both addenda registered. The
rules used here are theirs; the text was written with the results known (2026-12-23, 06:03; the points of its review were added at 06:11).

**Evidence.** [`extra.json`](source/2026-12-22-hard-starts-replay/extra.json) is the report as the tool wrote it.
[`identity_extra.json`](source/2026-12-22-hard-starts-replay/identity_extra.json) names what it rests on in the bank `HS-EXTRA-20261222`: O's rows and nets, the scores, the
searches of all 17 nets, and Stockfish's judgements. It also holds the counts of the [last table](#how-many-of-the-mistakes-are-still-made).

### Group O: plain self-play

| After window 12 | S − O | P − O |
|---|---:|---:|
| **margin at the 596 mistakes** | **−0.0001 [−0.0026, +0.0024]** | **−0.0010 [−0.0034, +0.0014]** |
| mistakes with the right order | −0.2 [−2.1, +1.8] percentage points | +0.6 [−1.2, +2.3] percentage points |
| value after the better move | +0.0032 [+0.0008, +0.0056] | +0.0009 [−0.0015, +0.0032] |
| value after the wrong move | +0.0033 [+0.0008, +0.0059] | +0.0019 [−0.0008, +0.0046] |
| margin at the sound moves | +0.0016 [−0.0002, +0.0034] | +0.0017 [−0.0000, +0.0035] |
| value at 480 S starts from the training | +0.0095 [+0.0065, +0.0125] | +0.0012 [−0.0015, +0.0040] |
| policy loss | +0.0018 [−0.0000, +0.0035] | +0.0008 [−0.0008, +0.0024] |
| value loss | −0.0022 [−0.0053, +0.0008] | −0.0004 [−0.0029, +0.0020] |
| mean raw value | −0.0005 [−0.0014, +0.0003] | −0.0004 [−0.0013, +0.0005] |

| Margin | F-435 | S | P | O | F-447 | Stockfish |
|---|---:|---:|---:|---:|---:|---:|
| at the 596 mistakes | −0.0516 | −0.0482 | −0.0491 | −0.0480 | −0.0484 | +0.2157 |

- **The registered reading:** S − O and P − O are both not clearly above zero. "S is not shown to teach more than plain self-play. No arm, as the word says."
- **This answers the question that DOES NOT had left open.** S and P are alike because neither is shown to gain anything over the main line's own games, and not because both did.
  Gains over O of more than +0.0024 for S and +0.0014 for P are ruled out at this precision, so it is also ruled out that both had learned the +0.010 that was asked for. All three
  groups moved up from F-435 by a similar amount: S by +0.0035, P by +0.0026, O by +0.0036.
- **No separate test of starts after sound moves.** It would have needed S − O and P − O both clearly above zero.
- **S rates both moves higher than O does, by the same amount** (+0.0032 and +0.0033, both intervals above zero). That is a little more optimism for the side that has just moved,
  and no better judgement between the moves.
- **At its own training starts S learned as little against O as against P:** +0.0095 [+0.0065, +0.0125], or 5% of the way from O to Stockfish.
- **There are signs of a small price on ordinary rows.** The policy loss of S is above O's by +0.0034 [+0.0017, +0.0051] after window 8 and by +0.0018 [−0.0000, +0.0035] after
  window 12. P − O is +0.0013 [+0.0002, +0.0025] after window 4, +0.0022 [+0.0006, +0.0039] after window 8 and +0.0008 [−0.0008, +0.0024] after window 12. All of this lies below
  the guard's 0.0075, but the guard compared S with P, so it could not show a price that both pay.
- The distance from Stockfish at the sound moves is 0.0519 for S, 0.0524 for O and 0.0532 for F-435.

### The searched move

Loss of the chosen move in expected score. Below zero means that S's moves lose less.

| Searches | Positions | S − O | S − P | Mean loss S / P / O | Moves other than F-435's, S / P / O |
|---:|---|---:|---:|---:|---:|
| 256 | 596 mistakes | **−0.0013 [−0.0060, +0.0034]** | −0.0014 [−0.0055, +0.0026] | 0.0602 / 0.0616 / 0.0615 | 34% / 36% / 35% |
| 256 | 508 fast moves among them | −0.0023 [−0.0070, +0.0024] | −0.0022 [−0.0060, +0.0016] | 0.0553 / 0.0575 / 0.0576 | 34% / 35% / 34% |
| 256 | 88 with 100 searches | +0.0045 [−0.0120, +0.0210] | +0.0030 [−0.0136, +0.0197] | 0.0885 / 0.0854 / 0.0839 | 39% / 40% / 44% |
| 256 | 494 sound moves | −0.0010 [−0.0024, +0.0004] | −0.0004 [−0.0018, +0.0010] | 0.0044 / 0.0048 / 0.0054 | 37% / 38% / 37% |
| 100 | 596 mistakes | −0.0012 [−0.0057, +0.0032] | −0.0030 [−0.0079, +0.0019] | 0.0784 / 0.0815 / 0.0797 | 36% / 37% / 37% |
| 100 | 508 fast moves among them | −0.0003 [−0.0047, +0.0041] | −0.0040 [−0.0087, +0.0007] | 0.0721 / 0.0761 / 0.0724 | 35% / 36% / 35% |
| 100 | 88 with 100 searches | −0.0067 [−0.0198, +0.0064] | +0.0023 [−0.0117, +0.0164] | 0.1149 / 0.1125 / 0.1216 | 43% / 39% / 45% |
| 100 | 494 sound moves | −0.0003 [−0.0014, +0.0007] | −0.0006 [−0.0015, +0.0003] | 0.0041 / 0.0048 / 0.0045 | 31% / 31% / 32% |

**It is not shown that S chooses better moves than O.** The first number, in bold, is −0.0013 [−0.0060, +0.0034]. No interval of the table misses zero. Even the lower end of the
first number, −0.0060, would be only 10% of O's mean loss.

### The second set: mistakes made in matches at 256 searches

| At the 192 mistakes, from 178 openings | S − P | S − O |
|---|---:|---:|
| margin | +0.0024 [−0.0016, +0.0064] | +0.0021 [−0.0019, +0.0061] |
| mistakes with the right order | +4.8 [+1.8, +7.8] percentage points | +1.7 [−1.5, +4.8] percentage points |
| loss of the chosen move, 256 searches | −0.0044 [−0.0156, +0.0068] | −0.0074 [−0.0190, +0.0041] |

**The right order in S − P, +4.8 [+1.8, +7.8] percentage points, is no finding**, although its interval lies clear of zero and S − P is the contrast that the addendum calls the
cleaner one here.

- The addendum allows a claim only after CARRIES OVER, and only if the margin lies above zero too. The word is DOES NOT, and the margin's interval includes zero.
- The report holds 82 intervals, and 9 of them miss zero. Chance alone would give about 4, though they are not independent. Among the other 8 are S's values at its own training
  starts after windows 8 and 12, where a difference was to be expected. This interval lies further out than most, 3.1 standard errors from zero. Chance gives one that far out in
  about one of six reports of this size. At the 596 mistakes, three times as many, S has the right order no more often than P.
- Against O the difference is +1.7 [−1.5, +4.8] percentage points. The right order is found at 48.0% of the mistakes by S, 46.4% by O, 45.8% by F-435 and 43.2% by P. So part of the
  difference is a low P.

### How many of the mistakes are still made?

The owner asked this first: how many of the 596 are still wrong at 256 searches? "Still wrong" means here that the move chosen by the net's search loses 0.10 or more, the limit by
which the mistakes were confirmed. The table was made after the readings, from the same banked searches and judgements. It is a report and decides nothing. 10 of the 596 and 4 of
the 192 lose slightly less than 0.10 by this measure even if they are repeated, because they were confirmed against the best of three searches. So the shares may be low by one or
two points at most.

| Positions | F-435, 100 searches | F-447, 100 searches | F-435, 256 searches | F-447, 256 searches |
|---|---:|---:|---:|---:|
| 596 mistakes of self-play | 217 (36% ± 4) | 218 (37% ± 4) | 169 (28% ± 4) | 166 (28% ± 4) |
| 508 of them, fast moves | 166 (33% ± 4) | 168 (33% ± 4) | 131 (26% ± 4) | 130 (26% ± 4) |
| 88 of them, 100 searches | 51 (58% ± 10) | 50 (57% ± 10) | 38 (43% ± 10) | 36 (41% ± 10) |
| 192 mistakes from matches | not searched | not searched | 103 (54% ± 7) | 109 (57% ± 7) |

- **At 256 searches somewhat more than a quarter of the 596 are still wrong,** and about a quarter of those that were fast moves with 16 searches. At 100 searches it is more than a
  third, and a third.
- **Of the mistakes from matches more than half are still wrong** at the 256 searches with which they were made. At this set only 256 searches were registered and run. F-447 made
  28 of these mistakes itself, and it shares 7 more with F-441.
- **The two nets agree although they are twelve generations apart.** But neither made the 596 mistakes, which come from generations 428 to 433. A net repeats fewer of another net's
  mistakes than of its own, so the shares are probably low for a net's own mistakes.
- The searches ran without root noise and without a tree from earlier moves, one for each position.

### The run of the extra readings

- **Started 2026-12-23 at 02:01, read at 05:52.** The GPU stages took 2.2 hours, until 04:21; about 1.1 had been expected. The five O runs took 19 to 28 minutes each. Nothing was
  stopped or started again.
- **All registered checks passed** for S against O and for P against O. O's sixth shard is F's own, with every training row of it in all twelve generations, since the start games
  had filled all places.
- **Stockfish judged 1,333 chosen moves anew,** a million nodes each, in 1.5 hours on one core.
- **GPU memory was no problem in the search:** 0.39 GiB stayed reserved after the last of the 17 nets.
