# 2026-12-24 · SC · Can the long line play two generations at once, or learn while it plays?

**REGISTERED on 2026-12-24. Four launches on 12-25 and 12-26 gave no word for a setting.** The last one found other games. The [note of 2026-12-26](#note-of-2026-12-26) says why, and what changes before the next launch. One cell of at most 45 minutes on the card, on copies of sealed generations of the [long line](2026-12-24-rl-long-line-compiled-forward.md). It trains nothing that any run uses. Its word chooses the order of work for the line's next design. **A fifth launch ended without a word too, because readings of the card took up to 50 s. There is no sixth: [the program itself](2026-12-26-beside-play-on-the-card.md) is timed in its place.**

**ENDED WITHOUT A WORD (2026-12-26).** The fifth launch, in the form of that note, is UNREAD, and there is no sixth. That is a fault of the instrument and no verdict on sharing the card: [run-5](#run-5-the-last-launch).

## Why

A generation of the line takes about 300 s (median of A-617 to A-640). In about 115 of them nobody plays: the job starts, the players load, the last rows are sealed and checked, the net is trained. While they play, the card is in use for about two thirds of the time. Two ways to use what is left:

| Setting | At the same time | The net that plays generation g | Generations a day, calculated |
|---|---|---|---:|
| **Today's order** | nothing | that of g − 1 | 1 |
| **Learner beside play** | a crew of six players and the learn step of the generation before | that of g − 2 | × 1.25 [1.19, 1.33] |
| **Two lanes** | two whole jobs, half a generation apart | that of g − 2 | × 1.47 to 1.55 [1.3, 1.7] |

- **The figures come from a model of the card.** Nobody has measured two crews, or a crew and a trainer, on this card with the compiled forward.
- **Older loops lost by sharing.** In August a training step took 1.54 times as long beside self-play, in April an iteration 450 instead of 170 s. Those loads filled the card alone; one crew of today does not.
- **On 2026-12-07 five of six players once waited for the sixth.** The cause was never found.
- **What it is worth.** By the line's growth law (160 Elo against Stockfish for each factor e in generations) 1.25 times the pace is about 35 Elo in the end, 1.5 times about 65.

## The run

*This is the form of 2026-12-24. The [note of 2026-12-26](#note-of-2026-12-26) changes three things in it: no launch makes programs, the second crew starts after 45 s, and the two cells of the leaf cache are left out.*

Two halves, on the line's generations 642 and 643. Each cell plays or learns what the line has sealed, so every result is known beforehand.

| Cell | What it does | Minutes, about |
|---|---|---:|
| `fill` | makes the compiled programs that all later cells find on disk. Not in the clock | 2 |
| **`S`** | one crew of six players collects the generation alone. Then the learn step of the generation before it runs alone | 5 |
| **`T`** | two crews, the second 120 s after the first | 6.5 |
| **`L`** | one crew, and the learn step of the generation before, started together | 4.5 |
| `D` | one crew with the leaf cache at 16,384 entries. A reading, only if time is left | 4 |

**Order: `S0 T0 L0 L1 T1 S1 D1 D0`.** The second half is the mirror of the first, so a steady drift of the machine moves the two in opposite directions, and their mean hardly at all.

- **Code: the line's pin and one commit more** (`331081833` on `f865790e8`), which changes only what the memory check charges for a crew with the compiled forward. The line's own pin charges 21.2 GiB for six players and would let a second crew start only while everything else on the card takes less than about 4.0 GiB (3.4 now). A program with two lanes needs that commit as well. That the play is still the line's is shown by the games.
- **Both crews of `T` play the same generation,** in separate folders. So `S` of that half says exactly how much work each of them had, and the games of both are known.
- **The learn step is the whole of it:** the rows of two generations, the ledger over all earlier ones, 274 and 276 updates, the readings and the seal. As in the line, the older rows are read while a crew plays, outside the learn step's clock.
- **No 2 MiB pages for numpy** (`NUMPY_MADVISE_HUGEPAGE=0`), as the line's jobs have it from the next pin on ([#2199](https://github.com/jjoshua2/DeepFin/pull/2199)). LM still asks for them, and on a machine whose memory is full of files the kernel then stalls by chance. In 88 generations of LM the learn step copied its rows in 3 to 19 s. Here the copy of generation 642 took 18 s with these pages and 5 s without, tried once each on the busy machine. Such waits stand in the learn step's clock and leave the card idle, so they would add noise and flatter a second crew. The switch changes no game and no net, and every one of them is compared here.
- **Nothing runs past the 45 minutes.** A cell has to end a minute earlier, because the look at its games and nets takes about half a minute (27 to 40 s on files of the line, at a busy hour). Whatever still runs when the time is up is ended, and the word is read from what is there by then.
- **All times are stamps of the line's own code.** One thing is added: each player's turns are written down from outside (`turnlog.py`).

## The numbers of a half

| | From | Meaning |
|---|---|---|
| `w` | `S` | seconds of play of a crew alone, from its players' first moves (their mean) to the end of the last player |
| `r` | `T` | the work a second of two crews together while both play, one crew alone = 1 |
| `v` | `L` | a crew's speed beside the learn step, alone = 1 |
| `q` | `T` | a crew's speed while another crew loads, alone = 1 |
| learn step | `S`, `L` | seconds from the word to the sealed net, alone and beside a crew |
| `rest` | `T`, `L` | what a job does without its own crew's play: load beside a playing crew, seal, check, learn beside a playing crew |

**The three speeds are read from the players' turns, inside one cell.** The games are equal, so turn number k of a player is the same work in every cell. The work of a crew between two moments is the time that `S` needed for the same turns, the mean of its players. Its speed is taken over that of a crew alone in the same cell: in `T` the first crew before the second is started and the second after the first has ended, in `L` the crew after the learn step. So it does not matter if the machine is slower in `T` or `L` than it was in `S`. A time alone counts from 5 s on; if a cell has none, `S` stands for the crew alone. A cell in which one of the three speeds was read for less than 5 s does not count. On made-up crews with uneven players, noisy turns and a drift of 7% in half an hour the three speeds are found within 1%.

**Seconds a generation** of one program that makes blocks of 12 generations and passes the GPU gate once:

- **Today's order** = the whole collect of `S` + check + learn step alone.
- **Learner beside play** = load + `w` + seal + what the crew loses, `1 − v` of the seconds in which it plays beside the check and the learn step; or check + learn step beside a crew if that is longer. To that comes the block's last check and learn step / 12.
- **Two lanes** = `rest + (w + lost − rest) / r + rest / 12`, with `lost = (1 − v) · (check + learn step beside a crew) + (1 − q) · load`. While one lane rests, the other plays alone. All other play happens while both play. This holds if the program keeps the lanes apart, so that they never rest at the same time: two trainers at once are not measured here. So if `w + lost` were shorter than `rest`, the crew would wait, and the middle part is then 0.

Two errors of the last sum are known. They are of 1 to 2% each and have opposite signs: in `L` the crew still loads during the first part of the learn step, so the step is a little faster than beside play; and `v`, which is read during the updates, is charged for the check and the reading of rows too, which hardly use the card.

Here check 5 s is what the line's job does beside these cells: it audits its collect and its learn step and writes the receipt. In the line's logs (medians of 29 generations) its job spends 6.5 s between the seal of the collect and the trainer, without the copying of rows, and 1.8 s after its last reading. A part of both is the learn step's own and is measured here, so 5 s is an estimate. The reading names the exact figure of every cell. With 2 or 8 s in its place, no ratio of two settings in the example below moves by more than 1%.

**An example.** `S`: first moves at 27 s, played at 187, sealed at 190, learn step 65 s. `T`: the first crew plays from 27 to 226 and is sealed at 229, the second is started at 120 and plays from 148 to 347. `L`: play from 28 to 194, sealed at 197, learn step 75 s. Then `w` is 160. In the 78 s in which both crews played they did 78 s of `S`'s work, so `r` is 1.00. In the 47 s beside the learn step the crew did 41 s of work, so `v` is 0.87. The loading cost nothing, `q` is 1. `rest` is 28 + 3 + 5 + 75 = 111.

| Today's order | Learner beside play | Two lanes |
|---:|---:|---:|
| 260 | 203 | 179 |

## The rule, fixed before the start

**A step up must give at least 1.065 times the generations a day of every simpler setting** (10 Elo by the growth law). The order from simple to fast is that of the table above. The mean of the two halves decides, setting by setting; the word of each half is printed beside it. With the example's other numbers, two lanes need `r` of about 0.84.

The net that plays is one generation older in both new settings. That should cost about 2% of the growth (calculated, not measured) and is inside the margin.

| Word | When | What follows |
|---|---|---|
| **TWO LANES** | they give at least 1.065 times the generations a day of both others | a program that runs two generation jobs half a generation apart is built and proven on the processor. A record of its own takes it into the line |
| **LEARNER BESIDE PLAY** | else, if it gives at least 1.065 times those of today's order | the same program, but a crew starts only when the generation before it is sealed |
| **TODAY'S ORDER** | else | nothing shares the card. What is left is to load the next players while the trainer works, which changes no game (about 1.15 times, calculated) |
| **NOT USABLE** | the card was above 24 GiB in `T` or `L`, with nobody else on it | today's order stays, and this is not played again |
| **NOT THE SAME DATA** | a crew in `S`, `T` or `L` gave other games or rows than the line sealed, whatever became of the rest of its cell. Or the learn step ended beside a crew on another net than the line's, while alone it ended on the line's in both halves | nothing shares the card until the difference is explained here |
| **UNREAD** | a cell did not finish, was paused, had another job of the card beside it, ran another forward, compiled programs anew, was not watched for memory all the time, did not do all that belongs to it, made another number of turns than the same crew in the half's other cells, or shared the card too briefly to read a speed; or the time was up | no word. A new launch plays all of it again |

**My expectation:** `r` between 0.85 and 1.2, `v` about 0.9, TWO LANES in two of three cases, else LEARNER BESIDE PLAY.

**No bad word is played away:**

- **NOT USABLE and NOT THE SAME DATA end the run as soon as they are known,** also if they come from the first try of a cell that was then played again, or from a cell that did not finish. Another net is judged after `S1`. Only then is it known that the card repeats the learn step alone in both halves, and the word cannot change any more.
- **What was seen is on the disk at once,** before the driver does anything else. So a stop at any moment takes no bad word away. If the driver ends before it could ask the gate who else was there, a card above 24 GiB counts as NOT USABLE.
- **A cell with a problem of its own is played once more, at once.** The first try is kept under a new name, and the verdict names it. A second problem ends the run as UNREAD.
- **Every launch has its own folder and is read by itself.** So a word of an older launch cannot be printed as that of the newest. The verdict names the older launches.
- **A launch is refused if an older one has a word.** After NOT THE SAME DATA it is refused until a person has written the cause beside that run.
- **The word is written down and printed before the readings and again after them.** A reading that breaks says so and hides nothing. A run that is stopped still prints its word.

## Same games, same net

- **Games:** the digest over all rows of a collect and that of its list of games, against those of the line's sealed generation. Games depend on the net, the openings, the seeds and the settings, not on the time: [run FK](2026-12-24-compiled-forward-clock.md) and the check before the line's change gave the same games three times, with programs compiled twice. *(Corrected on 12-26: they depend on the compiled programs too. That two makings gave the same games was chance.)*
- **Net:** every number that the learn step leaves in the net, its average, the optimizer and the average's state, and the order in which the rows were shown. The card [repeats a training bit for bit](2026-12-23-recorded-training-pass.md). If the learn step alone does not end on the line's net in both halves, the nets say nothing about sharing. Then only the clock counts, and the verdict says so.
- **Leaf cache:** it takes answers from other batches, so the last digits may differ and other games may follow. `D` must play the same openings to their end with a cache that finds something. Its rows, plies and draws are printed beside those of `S`, without a test.

## Readings without a verdict

- **Silent players.** Every player that makes no turn for 5 s after its first one is named, with the time, the length, and how many of the others at play moved meanwhile. In a cell that was cut off the time runs until then, so a player that fell silent for good is named too.
- **`r` and `v` a second way,** from the stamps alone and against `S`: each second that a crew needed beyond `w` is taken off. Beside them, how much slower the machine was in `T` and `L` than in `S`, and a crew's speed during each part of the learn step.
- **The card's memory** once a second, its use in percent, the machine's load and free memory, and the processors that every other program used.
- **Where the time goes:** loading, sealing, the parts of the learn step.
- **The leaf cache:** share of hits (15 to 19% expected) and time a ply against `S`. By a calculation it is worth 1.02 to 1.04 times the generations a day.

## Memory

- **Expected on the card:** 3.4 GiB for the idle card, 6.2 for a crew (3.7 and 6.0 in P8), 4.9 for the trainer. So 15.8 GiB with two crews and 14.5 with a crew and the trainer. The parts are measured, the sums are not.
- **The card is looked at once a second. Above 24 GiB the cell is stopped.** If it cannot be read for 20 s, the cell is stopped too, as unread *(since 12-26: for 60 s while two crews run)*. So it is with less than 8 GiB of the machine's memory free.
- **If the gate names another job on the card after a cell, the run ends as UNREAD,** even if that job leaves a moment later. If it only finds memory or load that nobody accounts for, it is asked for up to two minutes, because our own memory may need a moment to be given back.

## What it cannot show

- **A rare freeze.** Two crews meet here for a few minutes in all. A program that shares the card needs its own watch over silent players.
- **What the older net costs in strength.** No match can show 2%.
- **A program's own losses:** its starts, its audits side by side, the lanes drifting together. That is for the program's own test.
- **Crews of eight.** The word here holds for crews of six. [P8](2026-12-24-player-count.md) was played on 2026-12-25, before this run, and ended with NO GAIN SHOWN: the line stays at six players. Should it ever play with more, one crew uses more of the card, a second one finds less, and this has to be measured again.
- **A slow start.** In P8 the players of the first two cells needed 31 s to be ready, in the seven later ones 14 to 20 s. The cause is not known. The mirrored order does not take such a start away. If `S0` begins like that, today's order looks about 7 s longer in the mean of the halves, or 3%, which is less than half of the margin. The reading names the time that every crew took to load.
- **The line's next pin.** From A-855 on the line may go on as [LO](2026-12-24-rl-long-line-newer-pin.md), with the same games in an estimated 3 to 20 s less a generation. This run has that pin's page setting and LM's code. So a player still syncs its list of games to the disk after every game, about 5 s in all.
- **The line's usual company.** During the cell our own agents start nothing, while beside the line they often keep some processors busy, which slows the players. All cells are alike in this, but both the seconds and the gain can differ from the line's. The owner's jobs run on and are written down.

## The start, and a stop

- **In a gap of the line,** which the coordinator opens and closes. 45 minutes cost it about nine generations, 2 Elo by the growth law. Nothing of the line is written or read: the run works on copies.
- **`launch.sh` refuses** while the bank is on HOLD, while the line is not held, while another job of ours is on the card or at the processor, if a script, the code or a copy is not the sealed one, or if the whole driver was not rehearsed with exactly these scripts.
- **The rehearsal** runs the whole driver on the processor, in a sandbox without the card: a tiny line of four generations with the compiled forward and real learn steps, all nine cells, then planted faults.
- **After a stop without a word** the same command begins again in a new folder. A cell that a person cut off is not looked at. The line itself needs no recovery: it goes on from its last sealed generation.
- **The deciding command** is `sharecard.py read --out run-<n>`; the run itself ends with it.

## Note of 2026-12-26

**Written after run-3 and run-4, before any further run.** Half 0 of run-3 was known by then: 270, 207 and 203 s a generation for today's order, the learner beside play and two lanes, with `r` 1.12. **The marks of the rule and all its words stay as they are.** The new run plays both halves again and takes nothing over.

### The four launches

| Launch | Word | What ended it |
|---|---|---|
| run-1, 12-25 13:40 | UNREAD | a job of the owner on the card, during `S0` |
| run-2, 12-25 13:49 | UNREAD | the same, while the programs were made |
| run-3, 12-26 00:04 | UNREAD | half 0 was read. Then `T1` had a problem twice: the card's memory went unread for 20 s, and in the second try the two crews were never at play together |
| run-4, 12-26 00:34 | NOT THE SAME DATA | `S0` gave other games than the line sealed |

### Why run-4 gave other games

**Its compiled programs were others.** `S0` is a crew alone on the card, so sharing was not the cause. When torch compiles the network, it measures for each batch size whether the first matrix product is faster with the 175 input planes padded to 176, and pads if it is at least 1.1 times as fast. A stopwatch decides, anew at every making. In run-4 the product of 512 rows took 0.140 ms without padding, and torch left it so. In 13 other makings of these programs it took 0.053 to 0.069 ms, and torch padded. The network is the same, but the last digits of its answers are not.

| Answers in run-4's `S0`, against those of the sealed collect [measured] | Compared | Different |
|---|---:|---:|
| roots, where both used the same smaller program | 50,998 | 0 |
| leaves, where both used the same smaller program | 2,433 | 0 |
| leaves from the program for 512 rows | 285,870 | 15.4% |

The differences reach 0.006 at most and lean to no side. But a search can turn on one of them: 1,885 of the 3,840 games parted from the sealed ones.

- **Games depend on the programs,** beside the net, the openings, the seeds and the settings. In 4 of 14 makings at least one choice was not the usual one.
- **Sharing the card changed nothing.** The programs of run-3 had the usual choices. All seven collects of its finished cells gave the sealed games, four of them with a second crew on the card and two beside the learn step. Its three learn steps ended on the line's net, two of them beside a crew [measured].
- **The line takes no harm.** A link makes its programs once and keeps them, also over a stop. But its generations can be played again bit for bit only with those very programs.

### What changes

1. **No launch makes programs.** Every cell uses a copy of those with which the line played both generations. A launch is refused if the copy is not the sealed one, or was made for another torch, Python or network code. With these programs one other game, row or number is NOT THE SAME DATA, as before. If `S0` gives other games again, the explanation above is wrong or not the whole of it, and nothing shares the card until the rest is found.
2. **A cell that writes among the programs does not count.** A crew counts the programs it finds on the disk, but not the kernels inside them. Triton keeps those in files that its lists name by their full path. In a copy these lists would lead back to the line's folder or, once that is gone, to a new compilation without a word. So each launch gets a copy whose lists name its own files. After a cell that wrote there all the same, the next one gets a new copy.
3. **The second crew starts 45 s after the first, not 120.** Beside a playing crew the second one needed 55 to 58 s to its first moves. After 120 s, both crews were at play together for 11 s in `T0` and never in `T1` [measured]. The table is worked out from the turns of run-3. For the old lag the same calculation gives 13 s and none.

   | Second crew starts after | Both at play, as in run-3 | if it loads 20 s longer | and all play 4% faster |
   |---:|---:|---:|---:|
   | 120 s | 0 to 22 s | 0 | 0 |
   | 75 s | 52 to 102 s | 23 to 73 s | 15 to 64 s |
   | **45 s** | **106 to 156 s** | **77 to 127 s** | **69 to 118 s** |

   The ranges cover both generations, and the quickest and the slowest start of a first crew. A crew is still alone for 28 to 79 s of the cell.
4. **The joint speed of two crews counts from 30 s on, not 5.** The other two speeds stay at 5 s.
5. **While two crews run, the card's memory may go unread for 60 s, not 20.** In run-3 a second crew that loaded beside a playing one held the reading up for 11, 20 and 14 s. The most that was ever read in these cells is 15.1 GiB, and the limit stays at 24. As soon as one of the two crews has ended, 20 s are the limit again.
6. **A game ends the run at once.** The line's script that frees the card for a game touches a file, and the driver looks at that file all the time. The word is then UNREAD.
7. **The two cells of the leaf cache are left out.** They would keep the card for eight more minutes, and the rule does not need them.

Expected: 29 minutes, or 35 if one cell has to be played twice; 45 at most, as before. If `S0` gives other games, the run ends after five.

### What half 0 says

**Its 270 s are about 17 too long.** The graphics driver keeps a store of finished code beside the programs, and it was not yet full when `S0` began: 73 files were added while the crew loaded. Its players moved first after 42 s on average, in `L0` and `L1` after 25 and 23. The line shows the same. In the first two generations after its programs were made the first moves came after 31 to 44 s, later after 23 to 28 (medians of four links) [measured; that the store is the cause is inferred]. The slow first cells of [P8](2026-12-24-player-count.md) would fit too. The sealed copy brings the line's full store along. So `S0` should start like the other cells now, and today's order is no longer put at a disadvantage.

With a usual start half 0 gives 253, 207 and 203 s [calculated]. That is LEARNER BESIDE PLAY at 1.22 times today's generations a day, and two lanes at only 1.02 times those of the learner beside play. **My expectation now:** LEARNER BESIDE PLAY in nine of ten runs that end with a word for a setting.

### What the line gains if the word is LEARNER BESIDE PLAY

**About 1.22 times as many generations a day by half 0,** which is 32 Elo in the end by the growth law, less about 2% of the growth for the older net [calculated]. The players that load ahead ([#2207](https://github.com/jjoshua2/DeepFin/pull/2207)) passed their clock test on 12-26 with 1.044 against the mark 1.04. The two gains do not add up, because in both of them the next crew loads beside the learn step. For a line that has the first, 1.17 times or 25 Elo are left.

**Two pull requests are still missing, and neither is open.** (Later on 2026-12-26: the program of point 1 is [built, and off](2026-12-26-learner-beside-play.md).) Main has the [blocks](2026-12-24-generations-in-blocks.md) ([#2203](https://github.com/jjoshua2/DeepFin/pull/2203)), the players that load ahead, and the memory charge for a second crew ([#2193](https://github.com/jjoshua2/DeepFin/pull/2193)).

1. **The program.** It is the middle setting in the [design of the second lane](2026-12-24-generations-in-blocks.md#the-second-lane-a-design-not-built). A crew that has loaded ahead begins at once with the net of g − 2, where it now waits for that of g − 1. With it come that design's guards: the net and the opening cursor that a collect expects, the order of the seals, the check of the parent before the learn step, the rule when old rows may be packed, and a supervisor that holds two open requests. Today the code refuses a second lane as not built. The proof on the processor is points 2 to 4 of the design.
2. **The record and the table of the next link.** It asks for the block, for `players_ahead` and for the older net. That changes the recipe and not only the speed, so the record has to say it. Before the first claim one block of four runs on copies on the card (point 5 of the design).

### The rehearsal of this form

`launch.sh`, every script beside it and the pin's GPU gate run in a sandbox without the card, in a gap that the line's own script opens. Stand-ins take the place of the crews and the learn step; they play by the clock with known speeds, which the driver has to find again. The scenes: a whole run in which `T1` breaks once and the card goes unread for 36 s, other games in `S0`, a job of the owner during a cell and at the start, a game while two crews play, a wrong copy, and a full card. Triton's own code looks for the 141 real kernels there too: it finds all of them in a launch's copy, and none in a plain one.

The tiny line on the processor was not played again. What a crew and a learn step do has not changed since run-3 and run-4, where both ran on the card, except that no crew makes programs any more.

Of 26 faults planted in a copy of the driver the tests saw 25. The last one was a game that comes between two cells; since then a test sees that too.

## Run-5, the last launch

**UNREAD (2026-12-26, 07:33 to 07:48).** The driver asks for the card's memory once a second and ends a cell when it gets no answer for 20 s, or for 60 s while two crews run. That ended three of the four tries:

| Try | Lasted | How it ended |
|---|---:|---|
| `S0`, first | 52 s | no answer for 20 s, one crew on the card |
| `S0`, second | 255 s | finished |
| `T0`, first | 237 s | no answer for 20 s. The first crew was through, the second played alone |
| `T0`, second | 311 s | the same |

`L0` and the whole second half were not played. The answers came every 1.1 s at the median, but six times only after 22 to 50 s; the two longest gaps were 50.4 s each.

**This is a fault of the instrument, and no verdict on sharing the card.** An answer that fails to come says nothing about the crews, which played on. It does not take two crews either: on the same morning [run FV](2026-12-26-fast-value.md) asked in the same way, and 11 times got no answer within 20 s while one net trained alone, but never while two nets trained together. Why the answers stall is not known.

**What the finished parts show [measured]:**

- **The line's own programs gave the line's own games.** Three whole collects, `S0` and the first crew in both tries of `T0`, have the sealed games and rows. So the [explanation of run-4's other games](#why-run-4-gave-other-games) has held where it could be tested.
- **The learn step alone ended on the line's net:** none of 2,439 values differs.
- **`S0` no longer starts late.** Its players moved first after 27 s on average, in run-3 after 42.

**`T0` would not have counted with a readable card either.** The second crew needed 126 to 138 s from its start to its first moves, where run-3 had 55 to 58. By then the first crew had made its last moves, so the two were never at play together, and the rule wants 30 s. The table [above](#what-changes) had promised at least 69. The longest gaps in the card's answers fall into the same minutes. Whether one held up the other is not known.

**No further launch.** The question goes to a timing test of the real program, the [learner beside play](2026-12-26-learner-beside-play.md) ([#2219](https://github.com/jjoshua2/DeepFin/pull/2219)), on copies of the line. That test needs a record of its own. Until it has a word, today's order stays. Two lanes stay unmeasured but for the 11 s in which two crews played together in run-3.

**Evidence.** [`decision.json`](source/2026-12-24-share-card/run-5/decision.json) is the reading as the driver wrote it. [`readings.json`](source/2026-12-24-share-card/run-5/readings.json) holds the four tries: their seconds, the first and last moves of every player, the digests of the finished collects beside the line's, the long gaps in the card's answers, and the hashes of the files that all this was read from. The files themselves are in the bank `SHARE-CARD-20261226`, outside the repository. The sha256 of `readings.json` is `aa3dbf8d8746c4a43913f55599754ed4c17a3f8bfd75d01b352decdba4a8e5f6`.

## Files

[`sharecard.py.txt`](source/2026-12-24-share-card/sharecard.py.txt) is the driver, its children and the rule, [`turnlog.py.txt`](source/2026-12-24-share-card/turnlog.py.txt) the log of the turns. The looks at the card and the machine come from the harness of the [eight-player test](2026-12-24-player-count.md), unchanged. `tests/test_share_card_record.py` works the example by hand, holds the seconds of two lanes against a block worked through in small steps, and plays the driver with stand-in children.
