# 2026-12-30 · PD · Does our PUCT play stronger than the engine's default search at 800 nodes, and at equal time?

**Registered before any game. Not launched.** One net plays itself through UCI: our PUCT search against the engine as it starts.
Part 1 is one cell at equal nodes. Part 2, at equal time, is played only if part 1 is clear. It is about the engine's play only: nothing
is trained, no setting of any run changes, and no reading of the training line uses this search. A coordinator who did not write this record
reviews, merges and starts it, in a planned gap of the line.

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
- **My odds** [G]: at least +50 at equal nodes 1 in 2, at least +100 2 in 5, at least +200 1 in 8; ahead at equal time 1 in 5. The list of ideas that
  asked for this cell had +100 at 1 in 2 and +200 at 1 in 5. Nothing of ours stands behind either above 400 nodes.

**Hypothesis.** At 800 nodes PUCT is at least 50 Elo stronger than the default. The default spreads a round's visits over many moves that are
already refuted; PUCT follows the best line and looks deeper.

## What is played

**Net:** the playing average of generation 2175, sha256 `f3fbed8d0abf57fa41e260236d8a8eabc9815cc675232082b35dffebbb215026`, on both seats.

| Seat | Options on top of the engine's start |
|---|---|
| **A, PUCT** | `UseVL=true`, `VLGather=32`, `VLStopAtPending=true`, `PUCVPendingMode=virtual-mean`, `VLossWeight=1` (GP's [fair seat](2026-12-18-uci-gumbel-vs-puct-play.md#the-fair-puct-seat), unchanged) |
| **B, the control: the engine's default** | none |

- Both also get the production tablebases and a `Threads` value. `Threads` changes no search; the engine answers it with the name of the
  search path that it really runs.
- **The code** is main at `a86fb9eed79e3d16ad8ffb16dab71e4ae56a3d65`. It holds #2243, so both seats use the same repetition rule
  (`in_tree_twofold`). In the matches of the table above the two seats had different rules.
- PUCT's constants are lc0's and were never tuned. No noise, trees kept from move to move, threefold, 600 plies at most.
- **Openings:** 100 lines for each part, played with both colours. They are the 202 lines of the loop's held-out set that are left after the
  lines played in GP, GPF, SB and SB2, SB's held book and PF's three books. The tool's `books` mode makes them; the launcher checks their hashes.
- Both searches are deterministic, so the opening is the only source of variation, and the interval covers the book.

| Cell | PUCT's nodes | Default's nodes | Pairs | Read from | Wall limit |
|---|---:|---:|---:|---:|---:|
| smoke | 800 | 800 | the same line in each of six slots | all | 20 min |
| **1: `nodes`** | 800 | 800 | 100 | 60 pairs | 90 min |
| 2: `pace800`, `pace3200`, `pace12800` | 800 | 800, 3,200, 12,800 | 1 each | all | 15 min each |
| 2: `time` | 800 | as many as take PUCT's time | 100 | 60 pairs | 90 min |

## The rule, fixed before any game

**The one deciding measure is the cell `nodes`:** PUCT minus the default, over opening pairs. The command, with `O` the run's folder:

```sh
"$PY" "$O/pd_read.py" decide "$O"
```

| Verdict | When | What follows |
|---|---|---|
| **CLEARLY AHEAD AT EQUAL NODES** | the interval's lower end is above 0 **and** the estimate is at least **+50** | part 2. Nothing changes yet |
| **NOT CLEARLY AHEAD AT EQUAL NODES** | any other reading | the default stays, PUCT stays an option. No part 2 and no cell at 3,200 nodes |
| **AHEAD AT EQUAL TIME** | part 2's lower end is above 0, and the default had PUCT's time | a match at the engine's own working point is registered: a clock, one engine a side. Only that one may change the default |
| **AHEAD, BUT WITH MORE TIME THAN THE DEFAULT** | part 2's lower end is above 0, but PUCT was slower even than 12,800 nodes of the default | equal time stays open and the default stays. More nodes for the default need a record of their own |
| **AHEAD AT EQUAL NODES, NOT AT EQUAL TIME** | any other reading of part 2 | the default stays. PUCT is worth another look only with cheaper network calls |
| **UNREAD** | a cell failed a check | no statement. The reason is found first, then the cell is played again. An UNREAD cell shows no score |

- **Why +50.** PUCT needs several times the default's time for the same nodes, and the default gets stronger with that time. A lead below 50
  would hardly outlive that, and part 2 costs more than an hour of the card.
- **What 100 pairs can show** [C]: about ±45 Elo near zero and ±48 near +100, at the spread of 0.29 to 0.33 a pair of earlier matches.

| True lead at equal nodes | 0 | +50 | +100 | +150 |
|---|---:|---:|---:|---:|
| Chance of CLEARLY AHEAD [C] | 1 % | 50 % | 99 % | > 99 % |

## Equal time, the second question

Time in part 1 is recorded for every move, but it is not the engine's: six games share the machine and the net is not compiled. So:

1. **Three pace cells**, one after the other, one game at a time, with the compiled engine. PUCT has 800 nodes, the default 800, 3,200 and 12,800.
   The mean seconds of a full move are taken, without each engine's first two moves of a game.
2. **The default's nodes for the cell `time`** are read off a straight line in log nodes and log seconds between these points, rounded down to 50.
   If even 12,800 nodes are faster than PUCT, it gets 12,800. PUCT then has more time, and a lead does not count as one at equal time.
3. The cell itself is played at these fixed nodes, six games at a time like part 1. The machine's load can therefore change no move.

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
- engine commands, net, nodes, colours, openings, draw rule and terminations are the registered ones, no engine reported a fault, and the GPU gate
  passed on an idle card.

The smoke plays one line in all six slots at once. All six must give the same two games, move for move, with the same counts.

## Seen on the processor

The real engine at the pin with this net, on a CPU build of torch, both seats started as above:

- **The paths are the right ones:** `path=pucv` and `path=gumbel`. The engine's own list of the values that its search reads (`searchconfig`) gives for the
  default `Topk` 32, `CScale` 0.025, `CVisit` 50, `CScaleRoot` 7, `CVisitRoot` 900, `QVisitExpRoot` −1, `QSpreadFloor` 1e-8, `MinibatchSize` 0, `VLossWeight` 3, and
  for PUCT `CPuct` 1.75, `CPuctFactor` 3.89, `CPuctBase` 38739, `FpuReduction` 0.33, `VLossWeight` 1. Both have `RepetitionDraw` `in_tree_twofold`.
- **12 positions** from plies 16 to 60 of banked games, 800 nodes, new trees: PUCT made 74 forwards a move (54 to 129), the default 12 (10 to 13) [M].
  24 were planned; the probe's time limit ended it at half.
- **The run was rehearsed** [M] with its launcher, reader, harness, engine and tablebases, but with a small untrained net, one slot, 24 nodes and 2 pairs, and
  with a rule that opens part 2 whatever part 1 reads. A stop in the middle of `nodes` left no process, and the same command played that cell again. All five
  cells that were played read clean, and each engine named its path.
- **Not rehearsed with the real engine:** the cell `time` (at these sizes the default was the slower seat, so the rule left it out), several slots at once, and
  anything on the card. The test below plays `time` and three slots with scripted engines; the smoke is the first proof on the card.

## Time on the card

| Part | Minutes | From |
|---|---:|---|
| smoke | 4 to 6 | [C] |
| `nodes` | **45 to 85** | [C] 86 forwards for a move of each seat, 21 to 41 ms a forward [M, in the earlier matches], 85 plies, six slots |
| **Part 1** | **50 to 90, likely about 60** | the smoke tells which |
| pace cells, with a first compilation | 15 to 20 | [G] |
| `time` | 55 to 90 | [C] at 3,200 to 6,400 nodes for the default [G]; the wall limit is 90 |
| **Part 2** | **70 to 110** | |

Twelve engines take about 20 GB of the card and 17 GB of the machine's memory [C, from PF's one engine].

## Limits

- One net against itself, at 800 nodes. The engine has many thousands in a real game. That is why no result here changes the default.
- PUCT's constants are untuned and the default's were tuned at 8,000 nodes. The match compares the two as they are, not the two methods at their best.
- A default with 16 root moves may be better at this depth (an outside project reads +89 ± 41 at 400 nodes). It is not played: the question is the
  engine as it is.
- The openings are the last unused lines of this set. A further match needs another set.

## Commands and files

The run's folder has the pin's worktree, the net, the books and these files, and its `run.sh` starts them: `STAGE=setup`, `1`, `2`.
**Recovery:** a cell that was stopped or cut off is moved aside and played again from its start; cells with a reading are kept. Nothing else is touched,
so there is nothing to undo.

| File | sha256 |
|---|---|
| [`pd.sh.txt`](source/2026-12-30-puct-vs-engine-default/pd.sh.txt), the launcher | `46bb977261ab2f398887660a47a93ac58b9236231dfcd1b5f1aa959dd1357249` |
| [`pd_read.py.txt`](source/2026-12-30-puct-vs-engine-default/pd_read.py.txt), books, checks and rule | `60913775cb8a055e519bfb0bca6b8dc73381efce498a7979868044258419cfb4` |
| `book_nodes.txt` | `25f24b2e6dd7d17b4a2cda5f2f619e89fadcef032a18086094e3d7f692ce88df` |
| `book_time.txt` | `b2096cec59eb9c44105a20fe20e90e21ed420e5fec3d2314e89e86b894309c41` |
| `book_smoke.txt` | `f955bf992a4f386132d4abb1cfc3d85c7b039432af5093f75cd96b0cce60f1ea` |
| `book_pace.txt` | `eca3a9c583cefb532b58198fcaef243f78c92c7a1c19036fc6c48c11ea4da8b5` |

[`tests/test_puct_vs_default_cell.py`](../../tests/test_puct_vs_default_cell.py) plays both parts with the real harness and scripted engines,
changes the banked files one by one and sees the reader refuse, and holds the rule and the estimate to known values.
