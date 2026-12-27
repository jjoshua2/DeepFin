# The next generation's players begin while the trainer works

**BUILT. It changes the recipe: every generation is played by an older net.** A table can ask for it, and one that does not is as before.

**Note of 2026-12-27: it has run on the card, together with four other settings, and [the set passed](2026-12-26-beside-play-whole-set.md#the-reading).** [`LQ`](2026-12-27-rl-long-line-whole-set.md) is the first table of the line that asks for it. `trainer_first` acted in all eight generations
that began early. What is said below about the card was written before that. The older net's price in games is still not measured.

It is the program that the word LEARNER BESIDE PLAY of the [card-sharing test](2026-12-24-share-card.md) would call for. That test has no word, and [a test of this program itself](2026-12-26-beside-play-on-the-card.md) takes its place. Its first launch is UNREAD, and [it is planned anew, together with the other settings](2026-12-26-beside-play-whole-set.md). Until that one has a word nothing here says that a line should use it.
The [design of the second lane](2026-12-24-generations-in-blocks.md#the-second-lane-a-design-not-built) asks for a supervisor with two open requests. This setting does not need one: the job that is
[started ahead](2026-12-25-players-load-ahead.md) today loads its players and waits, and here its players also play before its turn. It seals nothing before its turn.

**The card-sharing test has since [ended without a word](2026-12-24-share-card.md#run-5-the-last-launch) (2026-12-26).** Its question goes to a timing test of this program on copies of the line.

Every number here says whether it was measured, calculated or guessed.

## What it is

One more word in a table's block: `"block": {"generations": 12, "lanes": 1, "players_ahead": true, "older_net": true}`. Without `players_ahead` it is refused, because it would only make the net older.
So is a claim whose games could not begin early: those that go on from the generation before, start from a list of positions, or are played against Stockfish.

**The record of a run whose table has it must say that this is a change of the recipe,** beside whatever else the run changes, and that its nets compare with the line's earlier ones only across that change.

### What plays when

| time after the seal of collect g, about | job g, the one that was asked for | job g + 1, started ahead |
| --- | --- | --- |
| 0 s | checks its collect, then learns | starts, loads its players |
| 25 s | learns | its players play, with the net of g − 1 |
| 115 to 120 s | the learn step ends; receipt; the supervisor's check | play goes on |
| 125 to 135 s | over | **its turn:** the supervisor asks for it, it draws its plan again and compares, makes all the checks of a job's start, among them the parent's nets, and reads the older rows |
| 180 to 190 s | | the play ends, its collect is sealed, job g + 2 is started ahead |

The learn step beside a crew ended 114 and 117 s after the crew's start, and the play 185 and 179 s after it (run 3 of that test, half 0, cells `L0` and `L1`) [measured]. The checks before and after are the line's
medians. So the turn comes some 45 s before the play ends [calculated], and the order costs no waiting. By the test's own model a generation takes 207 s with this setting in half 0, against 253 with today's order.

### Which net, which rows

- **Generation g is played by the average of generation max(g − 2, b)**, where b is the last one before the link (`net_of` in `scripts/run_checks.py`, the only place that says so). The number of the generation
  decides, and nothing that happened to the machine: it holds for the first job of a block, after a stop, and for a generation whose early play was lost. The first two of a link are played by its parent's net.
- **That net is sealed and checked when it is used.** The supervisor asks for job g only after its check of g − 1, and only then can job g + 1 be started ahead.
- **The learn step is unchanged.** Phase g starts from the raw net, the optimizer and the average of g − 1, and shows the rows of g − 1 and g.
- **The opening cursor, the repeat sketch and the openings seen come from the sealed collect of g**, which is there before job g + 1 starts. Nothing is worked out in advance.
- **Price:** the rows are one net older when they are learned, about 2% of the growth [calculated in the study behind the second lane, not measured].

### What is sealed in which order

Collect g, learn step g, receipt g, the supervisor's record and check of g, **then** the turn of g + 1, collect g + 1, and so on: today's order. Before its turn job g + 1 has written only `early.json` and its players'
unsealed files, in its own folder. `early.json` says that all of this is early play; the job removes it when it goes on with it at its turn. A folder with that file and with nothing sealed, trained or rejected in it is the only one that the supervisor
accepts in a job's place.

## The three questions

### 1. Which net really played a generation?

Every player reads the net's file itself and writes the digest of what it has read into each of its shards. The sealed collect covers the shards. The audit works out which net was due, reads the digest of that
net from the receipt and the manifest of its own generation, compares it with the file, and then asks for both:

- the collect was **planned** with that file and that digest;
- the **players** of all shards name that digest and no other.

It is the same audit in the job, in the supervisor and in a recount. It refuses g − 1 where g − 2 was due, every other net of the neighbourhood too, and in a run that did not ask for the older net it wants g − 1 as before. The sealed row of
the generation says which one it was (`net`).

### 2. Can play by another plan get in?

At its turn the job draws its openings, seeds, settings and net again from what is sealed by then, and compares all of it with what its players were given. If anything differs, the players are ended, their play is
moved aside, and the job plays the generation from the start. Its log then has, for example:

    RUN_AHEAD {"thrown_away": {"seconds": 84.2, "to": "early/A-1467_a00"}, "why": "it was played by another plan than the one at its turn, which differs in plan.opening_cursor_before"}

What those players had said stands in that log too, each line with `ahead: ` before it, so nobody takes their first moves for the job's.

The collect compares a second time before it seals. A difference there is a fault of the program: it fails and seals nothing.

### 3. What if players die or hang before the turn?

- **A player that dies** is noticed at once: its job ends the others and itself, and the conductor starts the job anew in its turn. One that dies at the very moment of the turn is found by the job, which then plays anew. Either way the
  generation's log says which player it was and with which exit code, the line's log says at the end of that generation what was thrown away and why, and no failure is counted.
- **A player that hangs** is waited for without a limit, as today. The generation before it is not held up; the line stands still from the turn on. The supervisor looks at the players' files every five seconds.
  One at play writes at every turn of its network. When it has written nothing for two minutes, or for five while it loads, the line's log gets

      SILENT PLAYERS: A-1467: player 3 has written nothing for 124 s. Nothing is stopped for that

  again every ten minutes, and a line when it goes on. This is so before the turn and after it, but only in a run with `older_net`.

## A break or a stop

| when | what follows |
| --- | --- |
| a player or job g + 1 is lost before its turn | the rest of it is ended. In its turn it plays from the start, with the same net |
| a player or job g + 1 is lost after its turn | as today: a counted failure if a first move had been played, and a resume plays g + 1 again |
| job g fails or is rejected, or the supervisor refuses g | the block ends and job g + 1 with it. A resume plays both again; a refusal is final, as today |
| the conductor or the supervisor is lost | both jobs end, as the waiting one does today. If g had its receipt it is sealed from its output |
| HOLD (a gap; `play.sh soon`) before the turn of g + 1 | g + 1 is ended at the conductor's next look, a quarter of a second later, and g comes to its end. Up to about 130 s of the work of g + 1 are lost [calculated] |
| HOLD after the turn of g + 1 | g + 1 comes to its end and nothing is started ahead |
| PAUSE (`play.sh`) | the whole process group is stopped, both jobs with it |

**Early play that lost its job is never continued.** It is moved aside whole and never deleted, once nothing is left that could still write there: by the conductor before it starts the job anew (`early/`), by a
resume (`aside/`), or by a close. If a process of the lost job does not end within two seconds, the block is over, and with it every process of it. That is looked at just before
the move, also when the job is lost while the conductor asks for the card's memory, which can last for two minutes. The replay has the same net, cursor, seeds and settings, so it gives the
same games and rows.

**The time of thrown-away play is in the accounts.** The end record has a list `thrown_away`: the generation, the attempt, the seconds, and whether its job had already had its turn. A recount works it out again from what
lies there, and `verify` shows the sum. The line's log says it at the end of the generation that was played anew, or at a resume. The seconds are in no job's time, because they ran beside the job of the
generation before. So the job times still add up to the time of the line, and generations a day come from them as before. A collect's own `wall_seconds` begin with the play, also before the turn; `played_ahead`
beside it says how much of that was early.

**So `early/` and `aside/` of a run must stay as they are, for as long as anybody may want to `verify` it.** The end record's seconds are worked out from the times of the files there, to a tenth of a second. If a folder is
deleted or thinned, or comes back from an archive with whole seconds, the recount finds other numbers and refuses the whole run [read; a deleted folder tried]. An archive must keep the full file times. The
line's packer names neither [read].

## Memory on the card and in the machine

A crew and the learn step together read 13.8 to 14.2 GiB in `L0` and `L1`, the idle card included, and a crew alone 9.0 [measured]. The claim of `players_ahead` already charges players at play beside a learn step, and the
conductor's look at a turn already allows for them: 6,384 MiB above the idle ceiling, where 6,140 were read. Two crews never meet.

**The machine's memory** is from the same runs of the card-sharing test, as what was free at a cell's start, or at most in it, less the least that was free. A crew fills it while it plays, because the players keep their rows until the seal:

| cell | taken since the start [measured] | against the most that was free |
| --- | --- | --- |
| a crew alone, then the learn step (`S0`), launches 1, 3 and 4 | 26.8, 29.7 and 29.3 GiB, at or near the end of the play | 27.7, 29.8 and 29.4 |
| a crew and a learn step side by side (`L0`, `L1`), launch 3 | 23.6 and 23.3 GiB | 25.6 and 25.9 |

Before players start early the conductor wanted 45 GiB free: the supervisor's floor of 20, and 25 for six players and a learn step. The 25 are too few for a play to its end. Nothing would have broken: the floor is looked at
only before a job starts and while one waits or plays early, and those cells began with 90 to 94 GiB free. But with just 45 free at the start some 15 would have been left at the end of the play. **With `older_net` it is now 51 GiB**
(`EARLY_PLAY_HOST_GIB` in `scripts/run_checks.py`), so that the floor stays free to the seal [calculated]. Players that only wait still need 45.

## Why no second request is needed

| guard in the design of the second lane | here |
| --- | --- |
| seal g after g − 1 | follows from the turn |
| cursor of a collect that is not sealed yet | does not arise |
| check of the parent before the learn step | today's check, at the turn, and so before the seal |
| older rows read before their seal | the reading starts at the turn |
| one crew empties the other's compiled programs | never two collects at once |
| two open requests, two jobs moved aside, overlapping times | one request, and job times that add up to the line's time |
| when old rows may be packed | unchanged: the packer deletes nothing of a link that is not sealed and verified, and keeps its last two generations until the next link is verified too |

It would give nothing away unless a learn step with its checks took longer than the play beside it. Two lanes need the big form; half 0 puts them at 1.02 times this setting.

## When the card answers late

On 2026-12-26 requests that change what a process holds on the card (a new context, more memory, the end of a process, a status query) waited up to some minutes in the machine's graphics driver, while programs that had
everything went on computing. In the first launch of [the test on the card](2026-12-26-beside-play-on-the-card.md) two trainers that were made beside a crew at work took 196 and 304 s for it, against 2 s, and one snapshot
stood 125 s where it loads the net before [measured]. What makes the driver so slow is not known. Two changes keep such an hour from costing the generation, and neither changes a bit.

**Nobody of the run asks `nvidia-smi` while its own players play early.** The conductor's look at a turn and the collect's own look need an answer of the driver, and one that came too late ended the block and threw the
early play away. Players that already play on the card have shown that there is room for them. The job's log says `"not_asked": "its players play already"` and `"memory_used_mib": null`. This belongs to `older_net`;
without early play every look is as before. **It is left out only while players really play:** the conductor sees that by the folder which they make first. A crew that still loads, waits for the trainer or was lost is no
reason not to ask.

**What this look no longer sees.** The conductor still looks for processes of others that hold the card, which needs no answer of the driver. That finds every job inside this Linux system. A program of the Windows
side has no process there, and only the memory shows it. If it takes much, the next look for room after a seal refuses early players from about 9.7 GiB in use on, and then the turn asks again. **One that takes about 1.6 to
7 GiB stays unseen until the block ends** [both calculated, by the review]; with blocks of twelve that is most of an hour. Before, every turn looked. What it costs is speed, and memory that the test's own readings of the card
would show; no bit changes.

**`"trainer_first": true` in the block, a word of its own that needs `older_net`: the next crew loads, and plays its first batch when the learn step beside it has made its first update.** The conductor reads that from
the learn step's own stamp and tells the crew. By then the trainer has its context and its memory, and it has already loaded the net that its snapshot and its end compare with. Without the word it loads that net where it
is first needed, in the middle of play. If the update is not heard of before the turn, the crew has loaded ahead and plays in its turn. **Then the line pays for the older net and gets nothing for it, so it is said and
counted:** the job's log and the supervisor's give the reason, the audit refuses a generation without early play whose log gives none, and the end record and every recount name how often it happened, and why (`not_early`).
The same holds for early play that did not begin for any other reason. The conductor sends the word to every job that it has started ahead. One that has no players who could begin passes over it.

| time after the seal of collect g, on a quiet machine | |
| --- | --- |
| the first update of learn step g | 21 to 23 s [measured in the line and in the test's quiet cells] |
| the next crew has loaded | 25 to 27 s [measured] |
| what the crew waits | 0 to 3 s of the 52 to 60 that early play saves [calculated] |

It does not help against a driver that answers late when the players leave, or when the learn step's process ends beside play. **And neither of the two does anything for a line without early play:** there the trainer is made when nobody
plays, and every look at the card stays as it is. What such a line loses at the end of its plays is another matter
([players without torch's compile helpers](https://github.com/jjoshua2/DeepFin/pull/2225)).

## The proof on the processor

A tiny net, and the real supervisor, conductor, jobs and players as processes that find, stop and outlive each other (`tests/block_tiny.py`, as for the blocks and the players that load ahead). Not real are the card
(numbers from a file), the identity collect, and the limits that a tiny net cannot meet; the audit of the collect that has the production sizes in it is one of these, and was only read. Compared is the content of every file
of every generation: games, openings, rows, nets with the optimizer's state, what was presented, and the reports without their clocks. **The control** is the same line with the same older net, in which every job
starts in its turn, because the machine seems to have too little memory free for players ahead. In every line the net of every generation is looked up in the manifest and in all shards.

- **Three generations, undisturbed** (`tests/test_run_older_net.py`, in every test run): the same as the control. The second and the third had begun before their turn. Without the flag the first generation has the
  same rows and the second has others, so the comparison can see the older net.
- **Losses in every test run:** a player that is killed when it has just been told what to play; one that hangs from the start and is killed at its job's turn; and players that were given another plan than the one at the turn. Each time the play lies
  aside, the log says why, the generation is played in its turn, and the nets and rows are the control's.
- **Broken off at every point** (the slow part, which no default run holds): four lines of four generations lose a process fourteen times. While players load; when they have been told what to play; when their first game has ended;
  at the turn; in play after the turn; when the job after its turn has passed the gate; when all is played; when the collect is sealed; at the receipt; and the learn step beside early play. Lost are the player, the job, the conductor, the supervisor, or
  all of them. Every line ends with the control's nets and rows, a recount agrees, and the thrown-away play in the end record is exactly what the breaks must have left.
- **A HOLD, a PAUSE and a player that hangs** (slow part): the HOLD ends the early job while the learn step beside it is held, and that generation comes to its end; the PAUSE ends both; the player that hangs is named while the learn step before it
  still runs, the line waits at its turn, and when the player is let go the line ends with the same nets and rows.
- **Four generations with four players and the compiled net** (slow part): the same as its own control.
- **Planted faults:** 61, one at a time, in the choice of the net and its audit, the accounts, the conductor, the players, the line and the turn. Each is seen by the test that was named for it beforehand. Two were not
  seen at first (the collect's clock starting at the turn; a player that has played being called silent), and their tests were sharpened.

All of it ran on GitHub's machines: the slow part and the faults in run 51951273042, on a side branch that differs from this one only in the script that plants them and in its workflow.

**After the review** ([its findings](https://github.com/jjoshua2/DeepFin/pull/2219#issuecomment-8096363376)): the conductor looks again who is left when a job is lost during the look at the card. A job that is killed
while it makes its folder leaves a hidden `.gen_NNNN.new` with nothing played in it; it now goes when its generation is played, also in its turn. Four faults that the reviewer planted had passed every test. Each has a test
now: early play of a generation that a resume recovered is not lost; the log says that a job goes on before the mark goes; a recount takes nothing but early play for an empty folder; and the audit refuses early play in a run
without the flag. And one change that the reviewer did not ask for: when `nvidia-smi` does not answer in its 20 s, the conductor asks up to three times whether there is room for early players, not once. This also holds for
players that only load ahead.

**For the look that is left out and for `trainer_first`:** in every test run, three generations of the tiny line with the word have the control's nets and rows, each crew's first move lies after the first update and
before the receipt of the learn step beside it, and a conductor that never hears of the trainer gives a line that plays in its turns, with the same bits, asks the card at each of them and counts them. A line that
loses a player while it loads hears the word too, plays that generation in its turn and the next one early. A learn step that loads the net before first starts its updates from the
same random state and writes the same files.

## Not checked

- **`trainer_first` on the card.** That a trainer which is made before the crew plays is not held up later is read from two learn steps, not tested.
- **Nothing of this has run on the card.** What a generation takes there comes from one half of one launch of the card-sharing test, whose crews and learn steps were the line's but whose order was the test's own.
  Before a link asks for it, one block of four has to run on copies on the card, as the design of the second lane wanted for its own form.
- Whether the older rows are read in time. The reading starts at the turn, with some 45 s of play left, where today it has the whole play. What is not read by then is waited for before the learn step.
- The price of the older net. Only a line that runs with it, read against its past growth, can show it.
- The compiled programs are made anew now and then. The generation that does so has no early play, as it has no players that load ahead today.
- Whether a crew can hang beside a learn step for hours on end.
- The disk: thrown-away play stays where it was moved to, and has to (see above): at most one generation's unsealed files each time.
