# 2026-12-24 · P8 · Does a generation of self-play end sooner with eight players of 128 games than with six?

**NO GAIN SHOWN (2026-12-25): eight players seal 1.027 times as many games an hour as six [0.995, 1.061]. That is 1.017 times as many generations a day [0.997, 1.038].** The long line and its successor [LO](2026-12-24-rl-long-line-newer-pin.md#the-place-for-eight-players) stay at six players.

Four sealed generations of the long line were collected again on copies, each once by six and once by eight players, with the compiled forward. The run took 29 minutes in a gap of the line. No cell failed and none was played twice. Nothing was trained.

## Verdict

Read by [the rule](#the-rule-fixed-before-the-start), which was not changed after the start.

| Generation | Six, s | Eight, s | Sealed games an hour, six / eight | Eight over six |
|---|---:|---:|---:|---:|
| 533 | 183.6 | 173.9 | 75,280 / 79,492 | 1.056 |
| 534 | 167.5 | 163.9 | 82,546 / 84,344 | 1.022 |
| 535 | 168.2 | 167.2 | 82,193 / 82,677 | 1.006 |
| 536 | 168.0 | 163.7 | 82,292 / 84,466 | 1.026 |
| **Geometric mean** | | | | **1.027 [0.995, 1.061]** |

- **GO asked for 1.065 in the middle. The whole range lies below that.** Its upper end is also below 1.12, so the word is not NOT DECIDED.
- **Counted a second time** from the collects' own time stamps and their lists of games, by a program that uses neither the driver nor its decision: 1.028 [0.994, 1.063], the same word.
- **The clock can be read.** Six players gave the known games in all four generations. Both halves of a pair started from the same 3,840 openings. No cell was paused, compiled a program anew or had another job of the card beside it.
- **The registered expectation was too high:** a middle of about 1.08, and GO about even.

### Where the gain goes

| Mean of four collects, s | Six | Eight |
|---|---:|---:|
| Until the first moves | 22.5 | 28.4 |
| From there to the last player's end | 145.5 | 134.8 |
| The rest: seal, call and return | 3.8 | 3.9 |
| **Whole collect** | **171.8** | **167.2** |

- **In play eight are faster:** they search 1.09 times as many rows a second [1.08, 1.10].
- **The start eats more than half of it.** The last net is ready about 1 s later, but the first moves come 6 s later. That is the mean over the players: the first of eight moves 2.7 s later than the first of six, the last one 6.9 s later. Why was not looked for.
- **The card had little idle time left.** While all players play, nvidia-smi shows it in use for 88% of the time with six and 93% with eight. That window opens 3 s after the last net is ready, when some of the eight have not moved yet. From the last player's first move on it is 88% with six and 94 to 95% with eight. The 56 to 66% under [Why](#why) are means over whole collects, with their start and their end. That is only a part of the difference: over whole collects the six players here read 67 to 74%.
- **So each player gets slower.** It waits 1.38 times as long for the card a row, and its own time a row grows by a factor of 1.12 [1.10, 1.14].

### Deviations

- **Both arms ran with `NUMPY_MADVISE_HUGEPAGE=0`,** so numpy asks for no 2 MiB pages. The registration does not name this switch, and the cells do not record it; it was set at the start for the whole run. The line's next version will run with it (#2199), LM does not. It was the same in all cells, but equal settings need not act equally on six and on eight processes. Its effect on the ratio was not measured.
- **An unrelated job of the machine's owner ran all the time.** The programs of others took 3.1 to 3.7 processors in each cell, 3.3 on average. All but 0.1 to 0.2 of that stands under one program's name, `python3`, which any script has. So the cells do not show whose job it was; that rests on the word of those who ran the test. The registration allows such a job. It took about as much beside eight players (3.2) as beside six (3.4). That does not show that eight suffer no more from it than six, so on a machine without it the ratio may be another.
- **The common lock of our side jobs was held by the launcher,** so that none could start. `SKIP` named it, because the start otherwise refuses while any lock is in use.

### What follows

- **Six players stay,** in LM and in LO. [LO's place for eight](2026-12-24-rl-long-line-newer-pin.md#the-place-for-eight-players) stays empty.
- **No second run.** More pairs could narrow the range, but the middle that would pay for a change is outside it.
- **Eight players do fit.** The whole card peaked at 11,866 MiB, 1,024 a player, so the charge of 1,064 covers them. At least 60 GiB of the machine's memory stayed free. The charge stays in the code, and nobody uses it for more than six.
- **Narrow rows are not built.** They would save 0.31 ms a full batch, and 0.5 was asked for.

### What this does to our forecasts

**Plans that counted on faster play from more players now count 1.0 for them.** The best guess is 1.03 in the collect.

| Forecast | Now |
|---|---|
| Eight players alone, [this record's model](#why): 1.05 to 1.19 times the games an hour while a player's own time grows by up to a fifth | **Too high.** The own time grew by 1.12, where the model says about 1.08 to 1.12. The clock says 1.027. The model has the gain in play about right. Its description says nothing of a longer start |
| Eight players among the later, faster loops ([#2200](https://github.com/jjoshua2/DeepFin/pull/2200)) | Drops out |
| Two crews at once, 1.47 to 1.55 times the generations a day ([#2205](https://github.com/jjoshua2/DeepFin/pull/2205), calculated) | **Open, and to be read with more doubt.** Its gain comes mostly from the time in which nobody plays, about 115 s a generation. P8 did not measure that. But it also comes from a model of the card, and the card has less room beside a playing crew than "two thirds in use" suggests. That test's own cells decide |
| A learn step beside play, 1.25 times (#2205, calculated too) | Open, as above |
| Pace of the line with six players | Unchanged |

**Evidence:** [`readings.json`](source/2026-12-24-player-count/readings.json) holds the cells as the rule reads them, and the tests apply the registered rule to them again. The second program is [`recount.py.txt`](source/2026-12-24-player-count/recount.py.txt), its output [`recount.out.txt`](source/2026-12-24-player-count/recount.out.txt). The first moves of the first and the last player, the card's use from then on and the name of the largest program were read from the same logs and added on 2026-12-25. The bank is `PLAYER-COUNT-20261224`.

## The registration

*From here on the text is the registration, as it was before the start.*

Four sealed generations of the long line are collected again on copies, each once by six and once by eight players, with the compiled forward. Nothing is trained.

## Why

With the compiled forward ([run FK](2026-12-24-compiled-forward-clock.md)) the card waits for the players: nvidia-smi showed it 56 to 66% in use during FK's five compiled collects. A profile of one player on the processor (the closing comment of #2192) found no single large waste left in a player's own code. So the next question is whether more players fill the card.

**Earlier measurements do not answer it.** All of them had another net, another forward and other searches:

| When | Net, forward, searches | Players × games | Result |
|---|---|---|---|
| 2026-11-20 | SL base, eager, 16 | 4 × 128, 8 × 64, 6 × 96, 8 × 96 | 8,489, 9,689, 9,754, 7,599 rows a second. The last filled 95% of the card's memory and was slower |
| 2026-12-07 | our net, eager, 100 / 16 | 6 × 128 | 40,559, 26,476 and 12,107 rows a second in three readings of the same shape |
| 2026-12-20 | our net, 100 / 16 | 6 × 192, 4 × 256, 3 × 384, 7 × 144 | planned, never run |

They say that more players help while the card has time and memory to spare, and that one reading of one shape is no baseline.

**What a model expects.** Real game lengths of generation 536 with their emptying end, the calls of a real player, one card that serves them in turn. The unknown is how much a player's own time a row grows when eight share the processor and the memory:

| Own time a row with eight players | Sealed games an hour, eight over six |
|---|---:|
| as with six | 1.12 to 1.19 |
| × 1.1 | 1.09 to 1.13 |
| × 1.2 | 1.05 to 1.07 |
| × 1.33 | 1.00 to 1.01 |

## The run

`S` is the line's own form, six players. `E` has eight and differs in `collect_procs` alone. A pair plays the same generation: the same net, opening list, seed and settings, those of the line's generations 533 to 536, with `lean16_compiled`. Both run the same code: the pin of the long line's link LM and one commit more, the memory charge below.

| Cell | What it does | Minutes, about |
|---|---|---:|
| `copy` | a reading: 512 rows of policy from the card to pinned memory at 4,672 and at 1,858 columns, and the widening on the card | 0.5 |
| `fill` | makes the compiled programs that all later cells find on disk. Not in the clock | 1.5 |
| **`S0 E0 E1 S1 S2 E2 E3 S3`, decide** | generations 533 to 536, 3,840 games each | 33 |
| `A3` | a reading: one player alone on the card with 640 games. Only if time is left | 3 |

- **The games of `S` are known.** Run FK sealed them for these four generations with this forward.
- **The games of `E` cannot be the same.** A player's seed names the number of players. They start from the same openings, each once, which is checked.
- **A pair counts only if it was played in one go.** After a stop between its halves both are played again. FK's five compiled collects took 199 to 250 s, and the same games took 250 and 223 s half an hour apart, so a half from another hour is no partner. The lone half is kept under a new name and not counted.
- **A finished cell with a problem is played once more,** at once. The first one is kept under a new name with its games, and the verdict names it.
- **The run ends where no further cell can change its word:** when a problem comes again, when six players gave other games than the known, or when eight did not fit. The last is never played again, so a second try cannot take NOT USABLE away.
- **Cells of other code or scripts are set aside before anything is played,** so a launch that cannot begin has no word of an older one.
- **A quiet processor, as far as it is ours.** Our agents start no side job during the run, and the start refuses while one of theirs is running. The owner's own jobs go on. The machine's mean load and the processors that every other program used are written down for each collect, as a reading.
- **`E0` is also the proof of memory.** The card is looked at once a second. Above 24 GiB the cell is stopped, nothing more is played, and the answer is NOT USABLE. If another job is found on the card then, the run is only unread. If the card cannot be read for 20 s, the cell is stopped too, as unread.

## The rule, fixed before the start

**The deciding number is sealed games an hour over whole collects,** from the call to its return, with the players' start and the seal. `r` is that of `E` over that of `S`, the geometric mean of the four pairs, with its 95% range.

| Word | When | What follows |
|---|---|---|
| **GO** | the middle is at least 1.065 and the lower end at least 1.00 | a record of its own proposes eight players for the line, with the peak measured here in the memory charge |
| **NOT DECIDED** | neither GO nor SLOWER, and the upper end is above 1.12 | the line stays at six for now. This is no evidence against eight: the range has not ruled out what the model expects |
| **NO GAIN SHOWN** | neither GO nor SLOWER, and the upper end is at most 1.12 | the line stays at six |
| **SLOWER** | the upper end is below 1.00 | the line stays at six |
| **NOT USABLE** | the card passed 24 GiB in a cell of `E` with nobody else on it, or less than 20 GiB of the machine's memory stayed free in one, whoever took it. This goes before the clock | the line stays at six, and the charge for eight is taken back |
| **UNREAD** | a cell of `S` gives other games than the known, or a cell did not finish, was paused, had another job beside it, compiled programs anew, was not watched for memory all the time, was made by other code or scripts than the first, or did not start from its partner's openings | the same command plays what is missing, always whole pairs. If `S` gave other games, or a cell kept its problem when it was played again, that is explained first |

**Why 1.065.** A collect takes about 225 s of a generation's 357 s, so 1.065 times the games an hour are 1.04 times the generations a day (357 / (132 + 225 / r)). Below that a change of the line is not worth its new checks.

**My expectation:** the middle at about 1.08, GO about even. How often the rule can say GO depends on how much a pair's ratio spreads. By the reviewer's simulation, a true 1.12 is GO in all runs at 3%, in 83% at 5%, in 70% at 6% and in 48% at 8%; a true 1.08 in 78, 49, 38 and 25%. Neighbouring compiled cells of FK differed by 3, 8 and 11%.

## Readings without a verdict

- **Card memory** by nvidia-smi once a second and by each player's own allocator, **host memory** of each player and the least left free, in both forms.
- **A player's own time a live row, by parts, in both forms and alone.** A bench without the card shows 38 µs a row, but FK's clock fits 70 to 85. The timers (`timers.py`) are put round the collect's functions from outside, in every cell alike, and their own cost is written down. They split a player's time into the wait for the card, the launch of a forward, C, Python, finishing games and tablebases. Eight against six against alone shows what the players cost each other. Alone against the bench shows the calls into CUDA and Python 3.10 together.
- **The copy.** Handing over the net's own 1,858 columns would save a full batch the widening and the difference of the two copies. **Narrow rows are built only if that is at least 0.5 ms.** The copies are also given alone.

## Card memory: a charge of its own

The collect refuses eight players today: it charges 3.5 GiB a player, a fit of November at 64 searches with another forward, so 28.3 GiB of 26.4 usable. FK's five compiled collects with six players peaked at 9,809 MiB on the whole card, 3,425 of it without players: 1,064 a player.

- **What that peak is:** nvidia-smi's `memory.used`, read every 2.1 s, 92 to 116 times a collect. A shorter peak would not be seen. The allocator's own peak was not recorded; this run records it.
- **Compiling at the start** was done by one process before the players began, 1,184 MiB above the idle card.
- **The new charge** is 1.5 times 1,064 MiB a player, 12.5 GiB for eight. What the card holds at that moment comes off its usable part, so another job still counts.
- **It holds only for this shape:** `lean16_compiled`, this net by shape and parameter count, 512-row chunks, topk 16, at most 128 games a player, 100 searches and 8 players. Everything else keeps the old charge.
- **Six players are measured; eight are not until this run.** After the merge a line's next pin asks for 9.4 GiB instead of 21.2 with its six players. No line plays with eight on this charge before a decision of its own after this run.

## What 1,024 games in flight instead of 768 change in the data

**The recipe stays the same; the games are other draws of it.**

- **No selection by length.** A generation has the same 3,840 openings in both forms, every game is played to its end, and the seal refuses a collect with a game missing. Long games are neither dropped nor cut, so the mix of lengths, results and stored rows has the same expectation.
- **One net for all.** Every game of a generation is played by the same net from its first move to its last, so more games in flight make no older rows.
- **Other games.** Each player has another seed and another share of the openings. The first generation with eight players cannot be compared with one of six game by game. An identity check stays at six.
- **Other batches.** The net's answers differ in the last digits with the size of a batch, as they do now from ply to ply.
- **The order in the sealed files** changes, eight shards instead of six. The learner draws its own order over the whole window.
- **The end of a generation is longer in share, not in data.** From the lengths of the four generations: with six players 768 games (20%) are in flight when the last opening is dealt, and some boards stand empty in 35 to 43% of the turns. With eight it is 1,024 games (27%) and 43 to 49%. That costs card time and is part of the clock.
- **A stopped collect.** The line's supervisor never goes on with a partial generation: it moves it aside and plays it whole, so nothing changes but the work lost. A resume by hand would play up to 1,024 games again instead of 768, with their moves so far forced.

The run prints rows, plies a game with their error, draws, resignations and tablebase results of both forms.

## What a GO would still need

The line pins six players in three places: the table of the parent's collect, the seeds in the checks of a sealed generation, and the band for evaluator calls a ply. The supervisor's own memory check does not know the net and would go on refusing eight. All of that belongs to the record that proposes it.

## Changes before the start

On 2026-12-24, after the reviews and before any reading: whole pairs only, one repeat for a cell with a problem, an end where the word is settled, no word of an older run, the word NOT DECIDED, the quiet processor and the reading of other programs. Too little free memory of the machine now counts in a cell of `E` that did not finish, too, as the table says. The deciding number, its limits and the order of the cells are those of the first version.

## Files

The driver, the timers and the copy test, as they will run: [`playcount.py.txt`](source/2026-12-24-player-count/playcount.py.txt), [`timers.py.txt`](source/2026-12-24-player-count/timers.py.txt), [`copytime.py.txt`](source/2026-12-24-player-count/copytime.py.txt). `tests/test_player_count_record.py` holds the rule against made-up runs, plays the driver with stand-in cells, and holds the timers against a small real collect. The start refuses while the bank is on HOLD, while the line is not held, while another job of ours is on the card, or if a file differs from the sealed ones.
