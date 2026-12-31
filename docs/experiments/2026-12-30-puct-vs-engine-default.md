# 2026-12-30 · PD · Does our PUCT with 800 nodes play stronger than the engine's default search at equal time?

**Registered before any game. Not launched. The plan was changed on 2026-12-31 after a review, also before any game.** One net plays itself
through UCI: our PUCT search with 800 nodes against the engine as it starts, which gets as many nodes as take the same time. After 30 opening
pairs the match ends if PUCT is clearly behind; else it goes on to 100. It is about the engine's play only: nothing is trained, no setting of
any run changes, and no reading of the training line uses this search. A coordinator who did not write this record reviews, merges and starts
it, in a planned gap of the line.

**What the review changed.** The first plan had a cell at equal nodes in front, with a bar of +50 Elo. No result of it could change anything:
it only opened the question of equal time, and a pass at +50 would almost surely have been lost there ([why](#why-equal-time-at-once)). That
cell is gone. Also new are a pace cell at 25,600 nodes, longer times in the table, the reason for the net, and a look at the training line's
marker before every cell.

[M] measured, [C] calculated, [G] guessed. Intervals are 95 %.

## Why a new record

[Match PF](2026-12-21-puct-vs-fb-equal-nodes.md) is registered and still unread, but it does not cover the question. It plays PUCT against
**FB**, a repaired form of the training loop's search, at 100 and 256 nodes, with a net of generation 447, to decide on a PUCT collector.
The engine's default is another search, and it was never played against PUCT at any node count. PF stays as it is: no opening of its books is
used here.

## What the earlier numbers say, checked

I counted the banked games again with a script that shares no code with the readers.

| PUCT against | Nodes | Pairs | Elo | Time a move, PUCT over the other |
|---|---:|---:|---:|---:|
| the loop's search of that day | 256 | 200 | +365 [+323, +418] [M] | 4.4 [M] |
| the same | 400 | 200 | +372 [+329, +427] [M] | 6.1 [M] |
| **F**, the loop's search with a fixed value scale | 256 | 100 | **+127 [+84, +174]** [M] | 4.2 [M] |
| the engine's default | any | – | never played | – |

- **The +127 is right, but it is not about the default.** F takes 16 root moves, the default 32. A value difference of 1 counts at F's root
  about 55 logits against the policy at 256 nodes and 118 at 800 [C], and 25 and more below it. In the default it counts about 47 at the root
  at any depth and 5 to 10 below it ([table](2026-12-23-uci-search-switches.md#what-is-played)). Which of the two plays better at 800 nodes is
  not known.
- **The outside numbers are weaker evidence than they look.** The project pfyhr/chessbot reads PUCT +263 ± 67 over its Gumbel search at 800
  nodes and +392 ± 105 at 3,200, 100 games each. Its Gumbel search weighs values linearly with the visits. Our engine left that shape
  in June, because the weight explodes with the nodes. So a part of these gaps is a fault that we have already repaired.
- **One thing speaks for PUCT:** the default's scale was tuned at 8,000 nodes. In June's puzzle test at 256 nodes a scale four times as large
  solved 69 % against 60 % [M]. So at 800 the default is probably not at its best.
- **One thing speaks against a large gap:** at 12 positions both seats chose the same move 11 times [M, [below](#seen-on-the-processor)]. Twelve are few.
- **My odds** [G]: ahead at equal time 1 in 10. (At equal nodes: at least +100 2 in 5, at least +200 1 in 8. The list of ideas that asked for this
  match had 1 in 2 and 1 in 5. Nothing of ours stands behind either above 400 nodes.)

**Hypothesis.** PUCT with 800 nodes is stronger than the default with the nodes that take the same time. The default spreads a round's visits over
many moves that are already refuted; PUCT follows the best line and looks deeper. **The likely end is that it is not,** and then the default stays.

### Why equal time at once

- **PUCT asks the network far more often.** Counted on the processor with the real engine and this net, new trees: PUCT with 800 nodes makes 77 calls a move, the
  default 13.5 with 800 (6 positions each) and 23.5 with 3,200 (2 positions) [M, by the reviewer; my own 12 positions gave 74 and 12]. With a small net the
  default's calls grow 3.2 times from 3,200 to 12,800 nodes and 1.8 times from there to 25,600 [M, 6 positions], so with this net to about 75 and 140 [C].
- **So equal time lies far above 800 nodes for the default:** at about 12,800 if a call costs the same whatever its size, at about 4,500 if a call with 140 positions
  costs 2.5 times one with 10 [C from a G]. That is 2.5 to 4 doublings. The pace cells measure it.
- **A doubling is worth much.** The loop's search gained 94 Elo from 256 to 512 nodes [C, from the +59.3 and −34.3 of the
  [search bench](2026-12-20-gumbel-search-bench.md)]. Even at 50 a doubling [G], PUCT would have to be 125 to 200 Elo ahead at equal nodes to break even.
- **What is given up:** the lead at equal nodes stays unknown. It would tell how good the method is, and no decision waits for it. The 100 opening lines that were
  meant for it stay unplayed, for the match that would follow a lead.

## What is played

**Net:** the playing average of generation 2175, sha256 `f3fbed8d0abf57fa41e260236d8a8eabc9815cc675232082b35dffebbb215026`, on both seats.

- **Why the line's net and not the SL base,** which the [record of the search switches](2026-12-23-uci-search-switches.md#what-is-played) called the one the engine
  would play with. Two days after that record was written the owner decided that [the line stays pure self-play and the SL base is a yardstick and no
  route](2026-12-24-unit-link.md#what-follows). I read that as: the engine's own net will be one of the line. This is its newest that was read. The earlier matches of
  our PUCT used nets of the same line and size too, so their numbers can be set beside this one.
- **What that costs:** the result holds for this net. The SL base is larger, so a call costs more and equal time may lie elsewhere. A match that may change the
  default must be played with the net that the engine then plays with, and its record must name it.

| Seat | Options on top of the engine's start |
|---|---|
| **A, PUCT** | `UseVL=true`, `VLGather=32`, `VLStopAtPending=true`, `PUCVPendingMode=virtual-mean`, `VLossWeight=1` (GP's [fair seat](2026-12-18-uci-gumbel-vs-puct-play.md#the-fair-puct-seat), unchanged) |
| **B, the control: the engine's default** | none |

- Both also get the production tablebases and a `Threads` value. `Threads` changes no search; the engine answers it with the name of the
  search path that it really runs.
- **The code** is main at `a86fb9eed79e3d16ad8ffb16dab71e4ae56a3d65`. It holds #2243, so both seats use the same repetition rule
  (`in_tree_twofold`). In the matches of the table above the two seats had different rules.
- PUCT's constants are lc0's and were never tuned. No noise, trees kept from move to move, threefold, 600 plies at most.
- **Openings:** 100 lines, played with both colours, the first 30 before the look. They come from the 202 lines of the loop's held-out set that are left after the
  lines played in GP, GPF, SB and SB2, SB's held book and PF's three books. The tool's `books` mode makes them; the launcher checks their hashes.
  The other 100 are the spare book.
- Both searches are deterministic, so the opening is the only source of variation, and the interval covers the book.

| Cell | PUCT's nodes | Default's nodes | Pairs | Read from | Wall limit |
|---|---:|---:|---:|---:|---:|
| smoke | 800 | 800 | the same line in each of six slots | all | 20 min |
| `pace800`, `pace3200`, `pace12800`, `pace25600` | 800 | 800, 3,200, 12,800, 25,600 | 1 each | all | – |
| **`time1`**, up to the look | 800 | as many as take PUCT's time | 30 | 20 pairs | 50 min |
| **`time2`**, the rest | 800 | the same | 70 | 30 pairs | 90 min |

At a wall limit no further pair is started. The pairs under way are played to their end, so a cell takes a few minutes more than its limit.

## The rule, fixed before any game

**The one deciding measure is PUCT minus the default at equal time,** over all opening pairs of `time1` and `time2` together, with its 95 % interval.
There is one look, after `time1`, and it can only end the match against PUCT. The command, with `O` the run's folder:

```sh
"$PY" "$O/pd_read.py" decide "$O"
```

| Verdict | When | What follows |
|---|---|---|
| **NOT AHEAD AT EQUAL TIME, SEEN AT THE LOOK** | after `time1` the interval's upper end is below 0 | the default stays, PUCT stays an option; `time2` is not played. PUCT is worth another look only with cheaper network calls |
| **THE LOOK LETS IT GO ON** | any other reading of `time1` | `time2` is played. No verdict yet, also if PUCT is clearly ahead here |
| **NOT AHEAD AT EQUAL TIME** | the lower end over all pairs is 0 or below | as in the first row |
| **AHEAD AT EQUAL TIME** | the lower end over all pairs is above 0, and the default had PUCT's time | a match at the engine's own working point is registered: a clock, one engine a side, the net that the engine then plays with. Only that one may change the default |
| **AHEAD, BUT WITH MORE TIME THAN THE DEFAULT** | the same, but PUCT was slower even than 25,600 nodes of the default | equal time stays open and the default stays. More nodes for the default need a record of their own |
| **UNREAD** | a cell failed a check | no statement. The reason is found first, then the cell is played again. An UNREAD cell shows no score |

**What this can show** [C], at a spread of 0.31 a pair (earlier matches had 0.29 to 0.33): near zero about ±78 Elo after 30 pairs and ±42 after 100.

| True difference at equal time | −150 | −100 | −50 | 0 | +50 | +100 |
|---|---:|---:|---:|---:|---:|---:|
| The match ends at the look [C] | 95 % | 69 % | 24 % | 2.5 % | < 1 % | < 1 % |
| AHEAD at the end [C] | < 1 % | < 1 % | < 1 % | 2 % | 64 % | 99 % |

A small lead can be missed. That is accepted: a search that is only a little better would not be worth a new default with other constants.

### Amendment of 2026-12-31, before any game: a stricter look

Decided by the coordinator after the second review. No cell of this run had been played, not even the smoke. Everything else in this record stays.

- **The match starts with the look:** the first start ends after `time1`. `time2` needs a start of its own.
- **`time2` is not played if the estimate at the look is below 0,** also when its interval still reaches above 0. The estimate is the first of the three numbers of
  `elo` for `time1` in the decision file. An even score is not below 0.
- **The word for that case is NOT AHEAD AT THE LOOK.** The engine's default stays, as in the table's first row. That row still holds when the whole interval is below 0.
- **No program enforces this.** This amendment changes neither launcher nor reader. In that case the reader still says "THE LOOK LETS IT GO
  ON: PLAY THE REST"; then this amendment counts, and whoever runs the match does not start `time2`.
- It can only end the match against PUCT, never for it.

| True difference at equal time | −150 | −100 | −50 | 0 | +50 | +100 |
|---|---:|---:|---:|---:|---:|---:|
| The match ends at the look, with this amendment [C] | > 99 % | 99 % | 90 % | 50 % | 10 % | 1 % |
| AHEAD at the end, with this amendment [C] | < 1 % | < 1 % | < 1 % | 2 % | 61 % | 99 % |

These two rows take the place of those in the table above, at the same spread of 0.31 a pair. So the price is about 2.5 points of the chance to see a true +50 [C].

### Amendment of 2026-12-31, before any game: one reported fault makes a cell UNREAD

Written after another review, before any cell of this run was played. It changes the reader, and in the launcher only the reader's hash. The [hashes](#commands-and-files) are the new ones.

- **What was missing.** An engine that plays a move without a finished search says so in a UCI info string during that move. python-chess logs no such string; the harness
  banks the last one of each move in `info.jsonl`. The reader looked for faults in the log only. Most of them also leave an error in the log or no node count, and were
  seen that way. This one was not: `search incomplete reason=solved_root_without_move_witness`, which only the default's search can report. Its move keeps the node count of an earlier update, and the
  reader lets up to 1 % of the default's moves have fewer nodes without a reason. I made the pinned engine report it, with a stand-in for the search: 640 of 800 nodes, the
  message in the info string, nothing in the log [M].
- **Now** the reader looks through the banked info strings of both seats before it takes PUCT's counts, with the same words as in the log, and also for a search that stopped because its
  tree was full and for tablebases that were switched off. **One such message and the cell is UNREAD.**
- **Why no small number is allowed.** This record already said that no engine may report a fault. Such a move is weaker, and the message above comes from the default alone, so
  letting some pass would help PUCT. And it should cost little: the earlier matches of our two searches (GPF, SB, PF) have none on 98,955 moves, 49,317 of them by the search path that the default uses [M].
  That still allows up to one in 16,000 moves, or 0.5 in the about 8,500 moves of the default here [C].
- **If it happens,** the same cell played again will most likely show it again, because both searches are deterministic. What to do then needs an amendment of its own, and nobody will know
  the score when it is written, because an UNREAD cell shows none.
- **The 1 % stays** for moves of the default with fewer nodes about which the engine says nothing. PUCT is allowed none.
- **What is still not seen:** the harness keeps only the last info string of a move. The engine leaves out PUCT's counts when a search did not end, so that the fault comes last. But a
  warning during a PUCT search that did end, such as a batch size that had to be compiled first, is covered by the counts.

## How equal time is found

The time of a move in the counted cells is not the engine's: six games share the machine and the net is not compiled. So:

1. **Four pace cells**, one after the other, one game at a time, with the compiled engine. PUCT has 800 nodes, the default 800, 3,200, 12,800 and 25,600.
   The mean seconds of a full move are taken, without each engine's first two moves of a game.
2. **The default's nodes for `time1` and `time2`** are read off a straight line in log nodes and log seconds between these points, rounded down to 50.
   I expect 4,500 to 12,800 [C, [above](#why-equal-time-at-once)]. If even 25,600 nodes are faster than PUCT, the default gets 25,600. PUCT then has more time, and a
   lead does not count as one at equal time.
3. The two cells are played at these fixed nodes, six games at a time. The machine's load can therefore change no move.

The pace cells use the compile mode `reduce-overhead`. The engine's own mode picks its kernels by trials, which took about two minutes for each
batch size from an empty cache [M, #1721], so half an hour of the card. Both seats have the same command, so the ratio of their times should
hardly depend on it [G].

## The search that ran is the one that was asked for

`UseVL` can be accepted and then play Gumbel, if the net's client has only one slot (the shared network process of
[UQ](2026-12-23-uci-search-switches.md) has one). So here every engine has its own net, and the reader gives no estimate unless:

- **each engine, by its process id, names its path:** `path=pucv` on all PUCT seats, `path=gumbel` on all others;
- **every full PUCT move has its own count line** (`pucv search nodes=800 … stop_at_pending=true pending=virtual-mean vloss=1 gather=32`), with
  800 evaluations and terminal leaves together and none repeated, and **no other move has one**;
- PUCT's engines confirmed the five options and the default's engines took none;
- every move ran its full nodes or has one of GPF's reasons not to (a mate in one, a tablebase answer, a sole move, a proven root);
- engine commands, net, nodes, colours, openings, draw rule and terminations are the registered ones, no engine reported a fault, in the log or in the last info string of a
  move, and the GPU gate passed on an idle card.

The smoke plays one line in all six slots at once. All six must give the same two games, move for move, with the same counts.

## Seen on the processor

The real engine at the pin with this net, on a CPU build of torch, both seats started as above:

- **The paths are the right ones:** `path=pucv` and `path=gumbel`. The engine's own list of the values that its search reads (`searchconfig`) gives for the
  default `Topk` 32, `CScale` 0.025, `CVisit` 50, `CScaleRoot` 7, `CVisitRoot` 900, `QVisitExpRoot` −1, `QSpreadFloor` 1e-8, `MinibatchSize` 0, `VLossWeight` 3, and
  for PUCT `CPuct` 1.75, `CPuctFactor` 3.89, `CPuctBase` 38739, `FpuReduction` 0.33, `VLossWeight` 1. Both have `RepetitionDraw` `in_tree_twofold`.
- **12 positions** from plies 16 to 60 of banked games, 800 nodes, new trees: PUCT made 74 forwards a move (54 to 129), the default 12 (10 to 13) [M].
  24 were planned; the probe's time limit ended it at half.
- **The changed plan was rehearsed** [M] with its launcher, reader, harness, engine and tablebases, but with a small untrained net, one slot, PUCT with 200 nodes, the default
  timed with 100 to 800 and played with 150, 2 pairs up to the look and 2 after it, and a look that always lets the match go on.
  - The line's marker (a stand-in) was taken away during the first pace cell: that cell was played to its end and read, and no other was started.
  - A stop in the middle of `time1` left no process. The same command then played that cell again and went on to the end.
  - All seven cells read clean, and each engine named its path. A further start played nothing.
- **Not rehearsed with the real engine:** several slots at once, and anything on the card. The test below plays the whole run with three slots and scripted engines; the
  reviewer played four games at the real sizes (800 against 3,350 nodes) with the small net on the first plan's launcher, and 268 of 268 full PUCT moves had a good count
  line. The smoke is the first proof on the card.

## Time on the card

| Part | Minutes | From |
|---|---:|---|
| smoke | 4 to 6 | [C] |
| pace cells, with a first compilation | 20 to 30 | [G] |
| `time1`, 30 pairs | 18 to 46 | [C] 122 to 157 calls for a move of each seat, 21 to 41 ms a call [M, in the earlier matches], 85 plies, six slots |
| **Up to the look** | **40 to 85** | |
| `time2`, 70 pairs | 42 to 100 | [C] the same; the wall limit is 90 |
| **To the end** | **85 to 185** | |

If the match has to be split over two gaps, it is split at the look.

Twelve engines take about 20 GB of the card and 17 GB of the machine's memory [C, from PF's one engine].

## Limits

- One net against itself, at PUCT's 800 nodes. The engine has many thousands in a real game. That is why no result here changes the default.
- PUCT's constants are untuned and the default's were tuned at 8,000 nodes. The match compares the two as they are, not the two methods at their best.
- A default with 16 root moves may be better at this depth (an outside project reads +89 ± 41 at 400 nodes). It is not played: the question is the
  engine as it is.
- 100 unused lines of this set are left after this match, the spare book. The match after the next needs another set.

## Commands and files

The run's folder has the pin's worktree, the net, the books and these files, and its `run.sh` starts them: `STAGE=setup`, `1`, `2`.
**Recovery:** a cell that was stopped or cut off is moved aside and played again from its start; cells with a reading are kept. So a stop costs the time of
the cell that is being played, at most that of `time2`. Nothing else is touched, so there is nothing to undo.

**Beside the training line:** the run has the card only while the line's marker lies there. `run.sh` looks at it before every attempt and the launcher before every
cell; if it has gone, nothing more is started and the exit code is 9.

| File | sha256 |
|---|---|
| [`pd.sh.txt`](source/2026-12-30-puct-vs-engine-default/pd.sh.txt), the launcher | `d94dfd9155b48f098a78107a66fd7397da1c451e1456ebc8b0af731cbfd30abe` |
| [`pd_read.py.txt`](source/2026-12-30-puct-vs-engine-default/pd_read.py.txt), books, checks and rule | `d36e72ae7b7e647e98f263cfccf40f0090cf64c196406aba93c229ba9fb8c141` |
| `book_spare.txt`, not played in this run | `25f24b2e6dd7d17b4a2cda5f2f619e89fadcef032a18086094e3d7f692ce88df` |
| `book_time.txt` | `b2096cec59eb9c44105a20fe20e90e21ed420e5fec3d2314e89e86b894309c41` |
| `book_smoke.txt` | `f955bf992a4f386132d4abb1cfc3d85c7b039432af5093f75cd96b0cce60f1ea` |
| `book_pace.txt` | `eca3a9c583cefb532b58198fcaef243f78c92c7a1c19036fc6c48c11ea4da8b5` |

[`tests/test_puct_vs_default_cell.py`](../../tests/test_puct_vs_default_cell.py) plays the whole run with the real harness and scripted engines,
changes the banked files one by one and sees the reader refuse, and holds the rule and the estimate to known values.
