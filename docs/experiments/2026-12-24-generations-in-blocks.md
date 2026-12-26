# Generations in blocks: the conductor, first step of a faster loop

**BUILT, OFF (2026-12-24). Nothing was launched, and no line has asked for it.** A line's table can now ask for blocks: up to `generations`
jobs, one after the other in today's order, under one pass of the GPU gate. On the processor, with a tiny net, the bits are the same as without blocks,
also after a kill at every stage. **By itself this saves little**, some four or five seconds of the gate's sampling out of about 279 a generation
(calculated from the gate's code, not timed on the card). It is the frame for a second lane, whose design is below and which is not built.

## What it is

A conductor (`scripts/rl_run_block.py`) stands between the supervisor and the jobs. It passes the gate once, holds the GPU device open and no
memory on it, and starts the generations' jobs when the supervisor asks for the next one. The rules are in `scripts/run_block.py`.

- **The jobs are today's.** Same program, same command line, same folder, log, input, signals and environment. New for a job is only its parent and
  that it inherits the gate's pass. It checks that its parent is the conductor of a block of its own run, and that one's parent the supervisor of the attempt.
- **Every generation keeps its own request, job record, seals, manifests and receipt**, and the supervisor checks it before the next one starts.
  So the walk, the recovery, the time report, the packer and the recount cover a block without a change. Its place in the block stands in its log
  and in its record, and both a live walk and a recount check that it begins a block with a full pass of the gate or follows on the one before it.
- **The card is looked at before every further job**, because the gate does not run again: the memory in use against the idle ceiling of the gate, and who holds
  the device. No job of the block runs then, so its own share is zero. If the card is not the block's own, the block is over, and the next
  generation asks the gate, which refuses or shares as ever. After a shared pass every generation asks the gate anew.
- **A HOLD lets the job that runs come to its end.** Then the conductor ends, which frees the device, and nothing starts until the HOLD is gone.
- **What ends a block ends nothing else.** A block is over when it has made its generations, when a job failed or left a process behind, at a pause, a HOLD
  or a refusal. The next generation begins a new one.

The setting is a group of the table, `"block": {"generations": 12, "lanes": 1}`. A table without it runs as before and keeps its digest. `lanes: 2` is refused
with the words "the second lane is not built".

## What happens when a process is lost

| lost | when | what follows |
| --- | --- | --- |
| the supervisor | at any time | the job ends at its next look at its parents, as today; the conductor starts nothing more. A resume seals a finished job from its output, and plays an unfinished one again |
| the conductor | before the first move | its job is ended with it: a pause, at most three for a job, as for a job that ends then today |
| the conductor | later | a counted failure, as for a job that dies then today: a resume plays it again |
| the conductor | after its job had finished | new: the generation is sealed from its output after the same checks as any other, and the walk goes on |
| the job | at any time | as today. So a job that is killed after it has written its receipt still ends the run for good |

## What is different from a line without blocks

- **Between two generations the card is not free.** Without blocks the gate of another program can slip in there. Inside a block every other gate refuses until
  the block is over. A HOLD ends it after the generation that runs.
- **The utilisation is sampled once a block.** A program that computes on the card, takes less than 512 MiB and is not seen among this system's processes (one on the
  Windows side) would not be noticed until the next block.
- One process more, without torch, for as long as the block lives.

## The proof on the processor

A tiny net, and the real supervisor, conductor and jobs as processes that find, stop and outlive each other (`tests/block_tiny.py`). Not real are the card
(numbers from a file, a device that every host has), the identity collect, and the limits that a tiny net cannot meet. Compared is the content of every file
of every generation: games, openings, rows, nets with the optimizer's state, what was presented, and the reports without their clocks.

- **Two generations, one collect process, the loaded net** (`tests/test_run_block_line.py`, in every test run): a block that lost its conductor in the middle of a
  play and its supervisor just before the second record holds the same as two single jobs.
- **Four generations, four collect processes, the net that torch compiles** (the slow part of that file). It ran once, in the repository's checks at commit
  `79ef95d35`, which took the mark `slow` off for that run; the commit after it puts the mark back. All of it passed:
  - One block of four, made by one conductor, holds the same as four single jobs.
  - Two more lines in blocks of four lost a process 23 times, at 16 stages from the gate to the check of a sealed generation: the supervisor, the conductor, the job, or
    all of them with what the job had started. Every loss ended as the table above says, and after the resumes both lines hold the same as the single jobs.
  - A HOLD in the first generation and foreign memory on the card in the second: each let the generation that played come to its end, and then no process of the block was
    left. The gate refused the next generation as long as the memory was in use. The line holds the same as the single jobs.
- **The conductor on CPython 3.10.12**, with which a real run starts it, where the tests use 3.13: tried by hand, with jobs of a few lines, and again after the repairs below. It made three in a block and the
  fourth in a new one, and with foreign memory on the card the block was over and the gate refused the next. The review below ran the program that way too, started by the
  supervisor's own `launch`, in a sandbox without the card (nvidia-smi was a script). From its start to its pass a job took 4.3 s alone, 4.5 s as the first of a block and 0.2 s as a further one.
- **The comparison can see a difference**: between one generation and the next of the same line each of its 16 kinds of item differs. In a second pair of such lines, made on another
  machine, every value of the reports was compared as well. Only clocks, rates, the run's own path, and digests of files that hold such or are never written the same way twice differ.

## Found by a review, and repaired

An independent review of this step (2026-12-24, in its pull request) found two faults. Both show only in a line whose table asks for blocks.

- **A stop between two lines of the conductor.** It wrote `RUN_BLOCK` and `RUN_GPU` into a further job's log one after the other. A stop between the two left a log that every resume refused, and
  the link could not be closed either before its hours were over. The stop has to come while the conductor looks at the card, about a second of a generation. Of such stops 17 of 95 tore the log in the
  review's trial, and 3 of 84 in a second one. The two lines are one write now: none of 86, none of 77. What shows it for good is a test in which the kernel ends the conductor with its first
  write into the log: the resume goes on, and with two writes it did not.
- **A log that hid the wait for the GPU.** Every try that the gate refused, about one a minute, added the line "the block is over after 1 of at most N generations". So the last line was no
  longer "waiting for N min: the GPU", by which a watch sees that another job keeps the card. Nothing is said now of a block whose first job was refused, by the gate or by the job itself. The running
  line's watch script, unchanged but for a look every 2 s, gave that alarm beside the repaired supervisor, and not beside the old one.

## The second lane: a design, not built

**Since 2026-12-26 the simpler form is built, and off:** [the next generation's players begin while the trainer works](2026-12-26-learner-beside-play.md), with one open request. The design below is for two crews at once.

The study behind this step (2026-12-24, not in the repository) finds that nobody plays for 44 % of a generation, and calculates that two jobs at a time, half a generation
apart, make 1.55 times as many generations [1.45, 1.70]. Its price is that generation *g* is played by the net of *g − 2*. All of that is calculated: two crews have never played
on this card at once with the compiled forward. A second look with a model of its own, not written up yet, arrives at less: 1.47 times [1.3, 1.6]. *(Since then the [card-sharing test](2026-12-24-share-card.md) had two crews at play together for 11 s; it ended without a word on 2026-12-26.)* What follows is what the second lane needs beside this frame.

**Order.** With two lanes job *g* starts when job *g − 2* has ended, and crew *g* makes its first move at least 100 to 130 s after crew *g − 1*. A middle setting, the learner
beside the play, starts it when job *g − 2* has ended and *g − 1* is sealed. Both use the net of *g − 2*, so they must give the same bits, and the overlap can be turned back at any time.

**Which net plays.** The average of generation max(*g − 2*, *b*), where *b* is the last generation of the link before. So the first two generations of a link are both played by the parent's net,
no learn step is empty, and no row is shown more or less often than today. The table must say it, and the collect's check must expect that net: today it expects *g − 1*. The collect's manifest names
the net and its digest already. The learn step still starts from the raw net and the optimizer of *g − 1*. The first link that does so changes the recipe, not only the speed, and its record has to say that.

**Opening cursor.** `collect.previous_cursor` takes the place in the opening list from the sealed manifest of *g − 1*, which does not exist when crew *g* starts. Its value follows without it: the draw is a function of the
book, the settings, the generation's number and the cursor before it. So draw *g − 1*'s list once more from the sealed cursor of *g − 2*, with the settings of *g − 1*, and take the cursor after it. When *g − 1* is sealed,
its manifest must hold the same cursor, and *g* may not be sealed before that comparison. Saved games of unfinished boards (`carry_games`) make the draw depend on how *g − 1* ended: with two lanes they are refused.
A list of starts beside the book (`--start-lines`) has a place of its own, which also comes from the sealed collect of *g − 1*; the draw refuses an unsealed one. No table can ask for such a list today. One that does needs the same step for it, or is refused too.

**Seeds.** Nothing changes. The seeds of the collect's processes, the openings and the learn step are functions of the run's seed, the generation's number, the process and the number of processes, not of the net or of the clock.

**Order guards.**

1. *Seal g after seal g − 1.* The repeat statistics and the list of openings seen (`dup_sketch_before`, `openings_seen_before`) read what *g − 1* left. If that is missing they are rebuilt from the sealed collects **without a word**, so a seal out of
   order would pass and be wrong. The guard must refuse, not rebuild.
2. *Learn g after the receipt of g − 1*, and after the supervisor's check of it. The check of the parent's net, optimizer, presentation and seals (`check_parent`) moves from the job's start to this point; what the collect needs of *g − 2* is checked at the start.
3. *The older rows.* `ReadAhead` assumes that everything but the new generation is sealed before the collect starts. It may read *g − 1*'s rows only once they are sealed.
4. *The compiled programs.* A collect empties their folder and fills it again when it finds it unfit: another version, or more than 2 GiB. Under two crews one would take it from the other. The choice belongs before the first crew of a block, and nobody may empty it later.
5. *The supervisor* knows one open request, and refuses a job that began before the last one ended. It must hold two, let *g* begin after the end of *g − 2*, still record and check in the order of the generations, move two unfinished ones aside after a stop, and
   count the time of the line once where two jobs overlap: today its time report adds the jobs' times up. And the parallel audit, which ends today before a job starts, would always run beside a crew.
6. *The card.* Before each crew the conductor compares the memory in use with the idle card **and its own known share**, a crew or a learn step, which is what this step's look does with a share of zero.

**The rule for old rows.** *In the learn step nothing changes*: phase *g* shows the rows of *g − 1* and *g*, each row twice in all. They are only one generation older when they are learned, which the study prices at about 2 % of growth. *On the disk* a rule is needed
before the first such run: a generation takes 585 MB, so 490 a day fill 286 GB, and without the packer the free space of the system disk would last 17 hours. No row may be moved while a learn step can still read it: not those of *g − 1* and *g − 2* while job *g* lives, and
not those of a link's last generation before the next link has learned from them. What becomes of older rows (packed, moved to the archive, or deleted with their digests kept) is the owner's decision.

**What has to be proved, in this order.**

1. On the card, on copies: one crew alone, two crews 120 s apart, a crew beside a learn step, each twice. If two crews together do less than 0.8 of what each would do alone, only the middle setting is worth building.
2. On the processor, with a tiny net and the real jobs: five generations made one after the other with the older net, by the middle setting and by two lanes with random delays, give the same digests of games, starts, rows, nets and presentations.
3. A kill of each process at each stage in each lane, and the same digests after the resume. A stop loses at most two unfinished generations.
4. Planted faults: a seal out of order, a cursor from the wrong generation, the net of *g − 1* in place of *g − 2*, a learn step before the receipt, rows read before their seal, the programs' folder emptied beside a crew. Each must be refused.
5. On the card, on copies: one block of four in at most 200 s a generation, with the card's memory watched (calculated: 16.2 GB for two crews).

**An order that keeps today's bits** deserves a look first: start job *g*'s processes and load their programs while job *g − 1* is still learning, and give them the net when its receipt is there. Generation *g* is then still played by *g − 1*'s net, so there is no price in growth and no
change of the recipe, and it needs only this frame, guard 4 and the first half of guard 5. The second look calculates 1.15 times as many generations for it; nothing of it is measured. **Built on 2026-12-25, off, with a clock test of its own: [the next generation's players load while the
trainer works](2026-12-25-players-load-ahead.md).** On 2026-12-26 that test said [LOAD AHEAD](2026-12-25-players-load-ahead.md#verdict-of-the-clock-test): 1.044 times, by a thin margin.

## Not checked

- Nothing ran on the card. The time that a block saves there is not measured, and the look between two generations has only read made-up numbers.
- After the run at `79ef95d35` the program changed in three places: the two repairs above, and the HOLD. The supervisor looked for one twice before a job, and one laid between the two looks would have
  made it wait with the conductor still on the card. Now the block ends inside the wait. The fast tests cover all three, but the four generations were not made again.
- Four collect processes, not six, and at most four generations in a block, not twelve.
- Every stage lost a process, but not every process was lost at every stage. A single collect process that is lost while its job goes on was not tried inside a block.
- The identity collect is a stand-in. A pass beside a foreign job was tried with the gate's real rules and made-up jobs, not with a net.
- No table asks for blocks. The line that runs now allows no change on the way. The next one, [LO](2026-12-24-rl-long-line-newer-pin.md), would need a dated amendment of its table before
  its first claim, and a line that has begun another table.
