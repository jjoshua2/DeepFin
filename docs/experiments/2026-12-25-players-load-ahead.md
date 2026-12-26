# The next generation's players load while the trainer works

**BUILT, OFF. Its clock test (LA) says LOAD AHEAD (2026-12-26): 1.044 times today's generations a day, where 1.04 was asked.** The next table of a line may ask for it. [The margin is thin](#how-thin-the-margin-is), and [other programs ran beside it](#what-else-ran-on-the-machine).

The rule of the test was [changed](#changed-on-2026-12-25-before-the-first-reading) before anything was read. In a line made
in [blocks](2026-12-24-generations-in-blocks.md) the players of the next generation can now start while the generation before it still learns. They load everything that does not depend on
the new net, wait, and get their net when it is sealed and checked. The order of the work is today's, so every game is the same, bit for bit. **Calculated: 20 to 25 s less a generation, 1.07
to 1.09 times as many a day.** No line was to ask for it before the clock test below had passed on the card.

Every number here says whether it was measured, calculated or guessed.

With one word more in the table the players do not wait but [begin to play](2026-12-26-learner-beside-play.md), with an older net. That is another recipe; this one is not.

## Verdict of the clock test

**LOAD AHEAD: a mean of 1.044 over four pairs, and the mark is 1.04.** Read by [the rule](#the-clock-test-la) as it stood before the first reading. The first round was split, 1.044 and 1.031, so the second one was played, as the rule says. All of it took 34 minutes. Everything
here is measured unless it says otherwise.

| Pair | Generation | Today's order, s | Players ahead, s | Times the generations a day | Of today's start not counted, s |
| --- | --- | --- | --- | --- | --- |
| `A0` `T0` | 642 | 239.8 | 229.7 | 1.044 | 20.7 |
| `T1` `A1` | 643 | 228.4 | 221.4 | 1.031 | 6.3 |
| `T2` `A2` | 642 | 232.7 | 222.3 | 1.046 | 7.3 |
| `A3` `T3` | 643 | 233.1 | 221.5 | 1.052 | 9.7 |
| **mean** | | 233.5 | 223.7 | **1.044** | 11.0 |

- **The same games, rows and nets.** All eight collects are the line's own, and in all eight learn steps none of 2,439 values differs from the line's net.
- **It saves 9.8 s that count, not the 20 to 25 that were calculated.** Today's start counts for 19 s at most; with players ahead 8.4 s of it stay, where about 4 were guessed. The change from one job to the next is 1.5 s shorter. But the learn step ends 3.1 s later beside
  players that load.
- **The line may gain more than the test counts.** Its own starts take 23.1 s in the median. With these in place of the 19 the mean would be 1.06, and with the whole starts of these four cells, 25 to 40 s, it would be 1.09 [calculated afterwards; neither changes the word].
- **Memory:** 13.9 GiB on the whole card at the most. Six waiting players hold about 5,960 MiB, and the claim charges 6,384.

### How thin the margin is

- **The mean lies 0.004 above the mark, and its 95% range is 1.030 to 1.058** [calculated from the scatter of the four pairs, Student's t]. So loading ahead does gain something. That it truly gains 1.04 has about three chances in four [calculated]. The rule goes by the mean, and the word stands.
- **One cell can turn it.** `T0` took 7 s longer than `T2` for the same work, spread over its whole play, and nobody knows why. With the seconds of `T2` in its place the mean would be 1.036. But its partner `A0` took 7 s longer than `A2` too, in its start and its learn step. If both
  of the first two cells are replaced, the mean is 1.044 again [calculated].
- **Plans should count on 1.03 to 1.06,** not on the 1.07 to 1.09 above.

### What else ran on the machine

The machine was to be quiet, and it was not. The driver stops only for other jobs on the card. **The load of other programs** is one of the registered readings, in processors, on average over each cell:

| | `A0` | `T0` | `T1` | `A1` | `T2` | `A2` | `A3` | `T3` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all other programs | 3.2 | 2.7 | 1.1 | 0.3 | 3.0 | 3.4 | 3.8 | 3.3 |
| of it `python3` | 3.0 | 2.6 | 0.7 | – | 2.7 | 3.1 | 3.7 | 3.2 |

- **About 3 processors were busy in six of the eight cells.** Nearly all of that ran under the name `python3`. Whose it was the files do not say.
- **The pair with the least of it has the lowest gain:** `T1` `A1` gives 1.031, the other three 1.048 in the mean. One pair proves nothing. But it may be that loading ahead gains less on a quieter machine, and then the gain there may lie below the mark.
- **In `T1` a `git` ran too,** 0.36 processors or about 86 s of processor time. It made a cell of today's order slower, if anything, and so works for the word.
- **A search of our own ran from 01:30:48 to about 01:32:52,** by the note of the agent that started it: over the whole folder of run files, with up to two minutes of one processor and heavy reading from the disk. These are the last 95 s of `A1` and the first 28 s of `T2`. A process
  of the agent's program shows in these two cells only, with about 31 and 7 s of processor time; that is probably the search.
  - **In `A1` it cannot have made the word.** A slower cell with players ahead makes the gain smaller. There is no trace of it either: `A1` took 221.4 s, and `A3` took 221.5 for the same work.
  - **In `T2` it works for the word.** What can be seen is small: the first 125 updates of `T2`, which end at its 28th second, took 16.1 s, and those of the other three cells of today's order 14.6 to 15.2. That is 1.5 s at the most, and without them the mean is still 1.042. After the
    search `T2` was not slow: its play took 143 s, that of `A2` and `T0` 145 and 150 with the same games.
  - **Without the two pairs that it touched the mean is 1.048,** and without the pair of `T2` alone 1.043 [calculated].
- **Some small jobs of the same agent,** about 20 s of one thread in all by its note, ran in `A0`, `T0` and `A1`, most of them in `T0`, where they too work for the word. They took a few seconds each, and `T0` was slow through its whole play, not only then.

**How much of this the word can bear: about 3.2 s, for all four cells of today's order together** [calculated]. If other programs made these four slower by that much in all, and the cells with players ahead not at all, the mean without them is 1.04. The search, the small jobs, the `git` and the
`python3` all draw on this one sum. What slowed the cells with players ahead counts the other way, and in three of the four pairs these had slightly more load beside them. How large the sum is cannot be read from the logs.

**So the word stands by the rule, and its margin is thin.** The search alone did not make it. That everything else together did not, nobody can show.

**Evidence.** [`decision.json`](source/2026-12-25-players-load-ahead/decision.json) is the reading as the program wrote it. [`identity.json`](source/2026-12-25-players-load-ahead/identity.json) holds when each part of a cell began and ended, the seconds of its updates, the other programs beside it, and the hashes of its logs. The files themselves are in the bank `PLAYERS-AHEAD-20261225`, outside the repository. The sha256 of `identity.json` is `13d6455268cb3c75da15dfc113a644bab1f989c49f4d9578fc7bbdc3e367ae15`.

## What it is

One more word in a table's block: `"block": {"generations": 12, "lanes": 1, "players_ahead": true}`. A table without it runs as before and keeps its digest.

1. The supervisor names the next generation's job to the block's conductor together with the one that starts now.
2. As soon as the running job has sealed its collect, its own players have ended. The conductor then looks at the card, at the machine's memory and for a HOLD, and starts the next job.
3. That job passes the gate as every job of the block does, loads torch and starts its players. They load the code, the tablebases, the card and the compiled programs with the net, the positions and the settings
   of the collect that has just been sealed. Then all of them wait. No check is made ahead, and nothing is written into the run.
4. When the generation before is sealed and the supervisor has checked it, the supervisor asks for the next job as it always did. The conductor looks at the card and tells the waiting job to go on.
   From there on it is the job that it would be if it started then: the same checks in the same order, its log, its folder.
5. Its collect draws the openings and hands every player its part. The player reads the net from its file, writes the weights into the programs that already run, compares every one, and lets the
   programs answer the same test positions as after any start. Only then does it play.

The code: `chess_anti_engine/simple_rl/players_ahead.py` (the players), `Ahead` in `scripts/rl_run_block.py` (the conductor's side), `goes_ahead` in `scripts/rl_run_phase.py` (the job's side).

### Why the games are the same

- A player's random numbers come from its seed and the number of the game, and the seed is set after its part has come. The openings' cursor is read from the sealed collect of the generation
  before, at the same point as today.
- The weights of the search net are made from the checkpoint by the same code. They are copied to where the programs read them, and compared one by one.
- The player takes a checkpoint only if the file has the digest that the job has read from the sealed net. It knows no other net but the one it loaded with, and it cannot play without its
  part.
- If the settings, the number of players or the run's folder differ from those it has loaded for, the collect is refused.

### What it costs in memory

On the card, in MiB. The first four are measured by earlier records, the others are calculated from them.

| what | six players | eight |
| --- | --- | --- |
| the idle card; the gate allows up to 4,608 | 3,425 to 3,837 | same |
| one waiting player: the most that one takes at play ([P8](2026-12-24-player-count.md)) | 1,064 | 1,064 |
| the learn step above the idle card ([nets side by side](2026-12-23-nets-side-by-side.md)) | 5,020 | 5,020 |
| what may be used of the card's 32,607: 83 % | 27,064 | 27,064 |
| the players while they wait | 6,384 | 8,512 |
| the players and the learn step, with half as much again as a margin | 17,106 | 20,298 |
| with the fullest idle card that the gate allows | 21,714 | 24,906 |

- **The claim refuses** a table whose players or net are not the measured ones, and one that does not fit by the last line. The numbers go into the start record.
- **The conductor looks again** before it starts players: what is in use now, with the players and the learn step on top, must stay below the 27,064 MiB, and of the machine's memory 45 GiB must be
  free for six players: the 20 without which the supervisor starts no job, 18 for the players and 7 for the learn step (both measured in the line). If not, the generation starts in its turn, and its log says why.
- **Before it lets them go on** it compares the memory in use with the idle ceiling and the waiting players' share. If more is in use, somebody else is there: the block is over.
- **The collect's own check** asks a loaded crew only for the margin, because what was measured is in use already.

### What ends players that wait

| what happens | what follows |
| --- | --- |
| the learn step fails, or its job is lost | the block ends and the waiting job with it. A resume starts cold |
| a HOLD | the waiting job ends within half a second, the running generation comes to its end, and nothing starts until the HOLD is gone |
| a PAUSE, or the owner's play script, which lays both down | the supervisor stops the whole process group of the block at its next look, a quarter of a second later: the job that runs, the one that waits, and all players. A player has no handler that could delay it |
| the conductor is lost | the kernel ends the waiting job with it, and its players with that |
| the supervisor is lost | the conductor ends the waiting job at its next look |
| the machine has less than 20 GiB free | the waiting job ends and gives its memory back, so that the supervisor need not pause the run; the next generation starts in its turn |
| the waiting job is lost | the next generation starts in its turn, and its log holds the last words of the lost job, marked |
| one waiting player is lost | the others are ended, and the job starts its players anew in its turn, and says so |
| the compiled programs are due to be made anew | the job waits without players, and its collect makes the programs as today |
| the first generation of a block | starts cold, as today |

### What the receipts say

- The log of every generation in such a block has one line `RUN_AHEAD`: how many players had loaded and how long that took, or why none had.
- `stats.json` and every player's record say `loaded_ahead`: the digest of the net it had loaded with, the seconds of loading, and the seconds it waited.
- The job record and the end seal have `players_ahead`. The supervisor compares the three at every record and again in a recount: all players or none, and each loaded with the net that played the generation before.

## What it can save

Medians of 119 generations of the line, without blocks [measured], and what becomes of them:

| part of a generation | s | with players ahead |
| --- | --- | --- |
| the supervisor between two jobs | 5.1 | stays |
| the job's start to the gate | 6.4 | the block saves about 4.3 of it; the rest falls into the learn step |
| the gate to the collect | 3.3 | about 2 fall into the learn step (guessed) |
| the collect's start to the last player's first move | 23.9 | about 4 stay: the net, its weights, the test answers (guessed) |
| the play, the seal, the learn step, the receipt | 246 | stay |

So **20 to 25 s** by this step alone [calculated]. A generation takes 284 s in the median of 206 of the line, and 260 s in that of the quietest 13 in a row [measured]. With one cold start in
every block of 12 that makes **1.07 to 1.09 times** as many generations a day [calculated]. This record first said up to 1.11, for a quiet hour of 245 s; but only the three quickest in a row
were as short as that. All of these are generations of LM. LO's newer code may be 3 to 20 s quicker [estimate of #2199], and then the same seconds are a larger share. The plan's figure for
this step was 1.15. It assumed that the play begins right after the last update. The 12.4 s between them, the receipt (7.3) and the supervisor's check (5.1), are what the players still wait
for here, on purpose: they get no net that is not sealed and checked. Handing it over at the seal of the learn step is a possible next step, with a rule of its own for a generation that is
refused after its players have begun.

## The proof on the processor

A tiny net, and the real supervisor, conductor, jobs and players as processes that find, stop and outlive each other (`tests/block_tiny.py`, as for the blocks). Not real are the card
(numbers from a file), the identity collect, and the limits that a tiny net cannot meet. Compared is the content of every file of every generation: games, openings, rows, nets with the optimizer's
state, what was presented, and the reports without their clocks.

- **Three generations, two players, the loaded net** (`tests/test_run_block_line.py`, in every test run): a block whose players load ahead holds the same as single jobs. In the second and
  the third generation both players had loaded ahead, each with the net that the generation before played.
- **One collect by itself** (`tests/test_players_ahead.py`, in every test run): the same games and rows as processes that start with the net, for the loaded net and for the one that torch
  compiles. With the older net the games are others, so the comparison can see one. The folder of the compiled programs is taken away once the players have loaded, so they must have loaded
  them. Other settings, a net file with another digest and a lost link are refused, and nothing is sealed.
- **The conductor by itself** (`tests/test_run_block.py`, in every test run): each reason not to start a job ahead, and whatever can end one that waits, the loss of the supervisor too. The
  real supervisor names the right job, the seal that it has to wait for, and the run's own HOLD. What the waiting job does before its turn has a test of its own. The gate's own rules look at
  the card between two jobs while the waiting job and a process of it hold the device: they are the block's own, and anybody else there ends the block.
- **The slow part** of the line test, which no default run holds: a block of four with four players and the compiled net; three lines of four that lose a process twelve times, while players
  load, while they wait, at their turn and at the start of their collect; and a HOLD and a PAUSE while they wait. All five passed once, each alone on a machine of the repository's checks
  (run 51757299148, the code of commit 19e20115b): ten minutes for the compiled one, four for each other.
- **Planted faults.** 44, one at a time in a copy of the code, and the tests beside them see every one: 13 in the players, 6 in the weights and the programs, 15 in the conductor, the
  supervisor and the gate, 7 in the claim and the audit, 3 in the job (runs 51748753116 and 51762608684). One of them showed a job that would stand at its exit for ever if it never used the
  players that had loaded for it. No path leads there, and now it would end all the same.
- **After the review: 23 more by the reviewer and 14 for the newer tests** (runs 51803023599, 51803654082 and 51804836963). Four of the reviewer's were seen by nobody at first. None of them
  changes a game: nothing is loaded ahead but the process; a second network is built in place of the loaded one; the seed is set before a player's part comes; and a job that waits is left to
  its own guards when its block ends. Each of them has a test now. One of the 14, a slow start that is left out of a cell of `A`, was not seen at first either; now it is.

## The clock test LA

**Hypothesis.** On the card a generation ends 20 to 25 s sooner when the next one's players load beside the learn step, with the same games and the same net.

**What is played.** Sealed generations 641 to 643 of the line, on copies. LM made them; when the test runs the line is [LO](2026-12-24-rl-long-line-newer-pin.md), with the same settings and
newer code that plays the same games. A cell is the line's time from the seal of one collect to the seal of the next: the learn step of a generation (641 or 642) and then the whole collect
of the next (642 or 643), as two jobs of one block. The conductor and everything about the waiting job is the line's own code; only the supervisor's and the job's checks between two
generations are left out, 12 s in either order [calculated].

- `T`, today's order in a block: the second job starts when the first has ended.
- `A`, players ahead: the conductor starts it beside the learn step.

**The control** is `T` of the same half, on the same card, minutes apart, and it plays the same games. The order is A T T A, one half after the other in opposite directions, so that a steady
drift cancels. What is slow only at the beginning of the test is in a cell of `A`, and counts against it.

**The one number that decides:** the seconds of a cell, with the 12 s that no cell has. In a cell of `T` the start of the players, from the beginning of the collect to their first moves on
average, counts for 19 s at most: so long it takes when nothing is cold. For each half `T / A`, and the mean of the two.

```bash
bash <bank>/launch.sh         # in a gap of the line; the word is the last line of run.log and "verdict" in run-<n>/decision.json
```

**The rule, fixed before the run.**

| word | when | what follows |
| --- | --- | --- |
| LOAD AHEAD | the mean is at least **1.04** | the line's next table may ask for `players_ahead`, once this change is reviewed |
| TODAY'S ORDER | the mean is below 1.04 | it stays off. It is worth less than half of what was calculated, and not worth one more way to fail |
| DOES NOT FIT | the conductor's own looks refuse the players for memory, or the card passes 24 GiB | the claim's numbers are wrong. It stays off until they are measured anew |
| NOT THE SAME DATA | a cell gives other games or rows than the line sealed; or a learn step ends on another net beside the players, while alone it ends on the line's | no line uses it until the difference is explained here |
| UNREAD | anything else: a stop, another job on the card, a cell with a fault | the same command plays all of it again |

If one half is above the mark and the other below, four more cells are played, T A A T, and the mean of all four pairs decides. A word is never played away.

**How sure is that.** Two cells of the same work differ by chance. The pairs of P8 give 1.4 % for a cell; 2 % is a guess on the careful side. With these a true 1.00 passes once in a hundred
runs at most, a true 1.02 in 4 to 12, and the 1.07 to 1.09 that are expected in 96 or more, however slowly the first players start [calculated; the table is in the next section].

**Cost.** About 22 minutes of the card: 80 s for the programs [measured in P8], four cells of 270 to 300 s and the gate [calculated]. 41 with the second round, which a true 1.07 needs in 14
to 27 of a hundred runs and a true 1.09 in 2 to 9, and 45 at most. That is five generations of the line, 0.04 to 0.2 Elo two weeks later [calculated in the plan]. If it passes it has paid
for itself after about 55 generations, four hours. Cells that stop soon after the first moves would take less than half of it [calculated]. But then no cell would show that the players play
the sealed games on the card, nor that they play them as fast.

**Kill rule.** The driver stops by itself when the card passes 24 GiB, when it cannot be read for 20 s, when less than 8 GiB of the machine's memory are free, when a job takes longer than
its limit, and at 45 minutes.

**Recovery.** It writes only into its own folder. Whatever ends the driver, the block ends with it, and the log names the two commands that give the card back to the line. The line's state is not touched.

**Readings without a verdict:** when each part of a cell began and ended, the start of the players in every cell and how much of it did not count, how long the players waited, the memory on
the card with waiting players against the 6,384 MiB of the claim, the learn step beside loading players against alone, and the load of other programs.

**Confounds.** The line is LO by then, at c099c9813. The test's code is newer: main with the blocks, and this change. Of the code that a generation plays and learns with nothing else differs
between the two, and LO's table names LM's settings [both compared key by key and file by file]. LO's supervisor starts its jobs with `NUMPY_MADVISE_HUGEPAGE=0`, and every cell here runs
with it; P8 did, LM does not. So a cell of `T` is a generation of LO in a block, and not one of LM. If it gives other games than LM sealed, the code differs and not the order, and the word
is NOT THE SAME DATA all the same.

### Changed on 2026-12-25, before the first reading

Nothing of LA has been played. An independent review of the change found that the test, as it was registered first, could favour loading ahead.

**What was wrong.** After a gap, when the programs of the compiled forward have just been made anew, the first starts of players are slow. LA begins like that. All of these are measured:

- In P8 the players of the first cell made their first moves 33.6 s after the collect had begun, those of the three later cells with six after 18.5, 18.8 and 19.1 s.
- The line had its programs made twice. Once the first two starts took 35 and 31 s up to the last ready net, and the third 19 s. The other time the first four took 38, 40, 39 and 33 s, in an
  hour in which everything was slow.
- The play after a slow start is as fast as after any other: in P8 146.3 s, against 145.0 to 145.7 s. The older form of the line, which did not compile its network, had no slow starts after
  its gaps.

The cause is not known. The players of P8's slow cells used about 12 s more of processor time in their starts, so they work and do not wait.

In today's order a start is on the clock; beside a learn step it costs nothing. As registered first, the order was T A A T, and all of a start counted. A start that is 15 s slower in the
first cell would have raised the mean by 2.7 %, and in both cells of `T` by 5.4 % [calculated]. The line has such starts only at the beginning of a link, so this is no gain that it could
keep.

**What is changed.**

1. In a cell of `T` no more than 19 s of the players' start count. In a cell of `A` all of it does.
2. The first round is A T T A, and the second T A A T. Before, it was the other way round. The learn step can be slow at the beginning too: after two of the line's four gaps of more than
   half an hour the first one came to its updates 3 and 5 s later than the next three did, after the other two not clearly [measured].

The first can only lower the number that decides. The second puts whatever else is slow at the beginning on the side of loading ahead. Mark, words, limits and cells are the same, and the
test takes no longer.

**What that does to the word.** Shares of runs that say LOAD AHEAD, in per cent, by the true gain. The two numbers are for cells that spread by 1.4 and by 2 %. A slow start takes 15 s more;
"another slow part" is 4 s more in the first cell of the run. Calculated with the driver's own rule, 20,000 made-up runs for each number
(`source/2026-12-25-players-load-ahead/shares.py.txt`, its output beside it).

| rule | slow at the beginning | 1.00 | 1.02 | 1.04 | 1.07 | 1.09 |
| --- | --- | --- | --- | --- | --- | --- |
| as registered first | nothing is slow | 0.1 to 0.8 | 4.0 to 11.0 | 50.3 to 50.5 | 96.2 to 99.4 | 99.8 to 100.0 |
| as registered first | the first two starts | 2.3 to 8.2 | 34.0 to 41.8 | 86.1 to 92.6 | 99.9 to 100.0 | 100.0 to 100.0 |
| as registered first | every start | 82.0 to 90.2 | 98.3 to 99.8 | 99.9 to 100.0 | 100.0 to 100.0 | 100.0 to 100.0 |
| as registered first | the first two starts, and another slow part | 3.5 to 11.4 | 45.2 to 50.1 | 90.5 to 96.4 | 100.0 to 100.0 | 100.0 to 100.0 |
| now | nothing is slow | 0.1 to 0.8 | 4.2 to 10.8 | 50.5 to 50.5 | 96.3 to 99.4 | 99.8 to 100.0 |
| now | the first two starts | 0.1 to 0.8 | 4.3 to 11.2 | 51.1 to 51.3 | 96.4 to 99.4 | 99.8 to 100.0 |
| now | every start | 0.1 to 0.9 | 4.7 to 11.8 | 52.2 to 53.1 | 96.6 to 99.5 | 99.8 to 100.0 |
| now | the first two starts, and another slow part | 0.0 to 0.3 | 1.4 to 6.2 | 34.3 to 39.1 | 93.1 to 97.8 | 99.4 to 99.9 |

**Why not the two simpler ways.** A crew that starts before the first cell and does not count would not have cured it: in P8 and in the line the second start was about as slow as the first.
And if a pair did not count whose cell of `T` started slowly, nearly every test after a gap would need the second round, 19 minutes more.

**What it costs.** In a busy hour a start takes the line longer than 19 s: 23.1 s in the median of 208 collects. What loading ahead saves there beyond 19 s does not count here.

## Not checked

- *(Written before the clock test, which has since played six players on the card: [verdict](#verdict-of-the-clock-test).)* Nothing ran on the card. The seconds are calculated. What a waiting player holds there is taken from players at play, and what a learn step takes from another test of the same net; the two were never side by side.
- Six players were never started ahead, only two and four, on the processor.
- A player that hangs while it loads is waited for without a limit, as one that hangs at its start today.
- The kills were tried with the loaded net and two players, not with the compiled one: who ends whom does not depend on it.
