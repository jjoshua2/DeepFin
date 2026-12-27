# Is a generation of the long line shorter when the next one's players begin beside the learn step?

**UNREAD (2026-12-26).** The one launch was stopped after 70 minutes with one of its four cells whole: jobs of other projects had slowed the machine so far that it could not end inside its 100 minutes. No ratio
was read, and `older_net` stays off. [What happened](#verdict). The test is planned anew, with another order of cells and a stop that comes earlier, in [a record of its own](2026-12-26-beside-play-again.md), and that plan was replaced by [the test of the whole set](2026-12-26-beside-play-whole-set.md);
nothing of this launch counts there.

What follows down to the verdict is the registration as it stood at the launch. The program of [the players that begin early](2026-12-26-learner-beside-play.md) on the card for the first time, on copies: the line's own supervisor, conductor, jobs and
players, at production size. It takes the place of the [card-sharing test](2026-12-24-share-card.md), whose fifth launch ended without a word because readings of the card took up to 50 s. That test had a model of
the program; this one times the program.

Every number here says whether it was measured, calculated or guessed.

## The two settings

| | table | what it is |
| --- | --- | --- |
| **today** | [`TD`](2026-12-26-beside-play-on-the-card-today.md) | LO's table as the line plays it now. **The line plays without blocks:** every generation is a job of its own that asks the gate by itself |
| **new** | `BP`, below | the same, in blocks of four, with `players_ahead` and `older_net` |

The two tables differ in the block and in nothing else, and today's differs from LO's only in its length, its beginning and its readings (a test holds both). So the new setting carries three changes at once: the block, the
loading ahead and the early play. That is what a line would adopt. **Loading ahead alone is not played.** It was read before (1.044 against blocks without it, [LA](2026-12-25-players-load-ahead.md) [measured]), and a third
link would cost some 20 more minutes of the card [calculated].

Both links go on from the end of LO's first link, generation 975, and make generations 976 to 983: 3,840 games each, with all that LO's table says. The line has made the same eight itself. They are thrown away
after the reading. Nothing is written into the line's folders, and the line reads nothing of this.

## What plays, and what does not

Every job, check, seal, start and stop is the program's own: its registered command `resume`. Three things around it are the test's
(the tool as it played: `git show 9818be93b:docs/experiments/source/2026-12-26-beside-play-on-the-card/besideplay.py.txt`; the file has since become [the repeat's](2026-12-26-beside-play-again.md)):

- **The claim.** The program refuses a link where another one already goes on from the same parent, and LO's second link does. The rule is right for the line, so it is not touched. The test makes its two claims with
  the program's own code, but without that one question (`run_chain.may_claim`), in a folder of its own, and before the launch copies the parent into them (processor and disk only). From then on each is a link whose supervisor
  was paused before its first job.
- **The compiled programs.** Each link gets a copy of those with which LO's second link plays, before the launch. Torch makes other programs from one compilation to the next, and then other games: that was found in the
  card-sharing test's fourth launch. With them nothing is compiled anew, and generation 976 can be compared with the line's own.
- **The order.** Only one supervisor may live at a time, because the gate takes a second one for a job on the card. The driver lays the run's HOLD when the last job of a cell has been let in, waits for that generation's check, and
  pauses the run.

## The cells

Four cells of four generations: **new, today, today, new.** The new setting goes first, so what is slow only at the beginning counts against it. A cell lasts from the moment at which the supervisor asks for its first job
to that at which it has checked its last one. The identity check of each link and the checks of a resume lie outside the cells. So does the change from one block to the next; the change from one job to the next is left out
once in each of today's cells too.

The first generation of a cell and the later ones are also reported apart. In the new setting the first has no early play, because nobody ran before it.

## The deciding number

**Seconds a generation over whole cells: today's mean divided by the new one's.** One command prints it and the word: `besideplay.py read --out <launch>`.

**The mark is 1.10.** The older net costs about 2% of the growth [calculated, not measured]. Against the other choice, blocks with loading ahead alone (1.017 × 1.044 = 1.062 [calculated and measured]), the new setting must
therefore reach 1.084 to be level. At 1.10 it still pays with a price of 3.5%.

| word | when | what follows |
| --- | --- | --- |
| **NOT THE SAME DATA** | another net played a generation than was due; or generation 976 has other games or rows in one setting than in the other or, in today's, than in the line; or early play was thrown away because the plan at the turn was another one | no line uses it until the difference is explained here |
| **UNREAD** | the launch was stopped; a cell is not whole; a job failed; another job was on the card, by name; early play was lost for a reason that is neither in another row nor in the next paragraph | all of it again, in new folders. First read why |
| **DOES NOT FIT** | the card held more than 24 GiB in all, or players were not started early for want of memory | `older_net` stays off until its memory is measured anew |
| **LEARNER BESIDE PLAY** | 1.10 or more | the next table may ask for blocks of 12 with both; its record must say that this changes the recipe |
| **LOAD AHEAD ALONE** | below 1.10 | the next table may ask for blocks of 12 with `players_ahead`, as LA allowed; `older_net` stays off |

The first row that holds decides. **Early play that is lost only because the card did not answer in time is no failure:** its time counts, it is named, and the cell goes on. The line would lose it in the same way.
The same holds for two other losses that the line would have too: the gate let the first job of a block in on a card in use and could name nobody, after which the block ends with that job; or a bare `nvidia-smi` was at work at
the moment of a look.

**What to expect [calculated]:** 262 s against about 222 s in blocks of four, a ratio of 1.18. A block of 12 would save a little more, because only its first generation has no early play. That number is printed and does not decide.

**How sure:** on the line's own generations, cut into cells in this order, the ratio of two equal settings scattered with a standard deviation of 2.2% (LO's second link) and 3.4% (its first), and 5.8 to 7.9% in LM, beside which other
work ran on the processor [calculated from measured times]. On a quiet machine LA's four pairs scattered by 0.9%. So expect ±2 to ±4.5% at 95%: enough to tell 1.18 from the mark, not enough to tell 1.10 from 1.08.

## The same data, as far as the settings allow

- **Which net played:** every shard names the net that its player loaded. It must be the one that is due: that of g − 1 today, that of max(g − 2, 975) in the new setting.
- **Generation 976** is played by the net of 975 in both settings. Its games and its decoded rows must be equal in both, and its games equal to those of the line.
- **From 977 on** the new setting plays older nets, so its games differ, as they should. Today's should stay those of the line. Where they do not, the word says nothing about it, but the generation is named: whether the
  card repeats a training bit for bit over eight generations is not known.
- Rows, games, refusals, failed jobs and thrown-away play of every generation are printed.

## The instrument

**The card is read inside the driver's own process, once a second, by the driver's library (NVML).** `nvidia-smi` is a process that holds the card's device, and the program would take it for another job. An answer that takes
5 s or more is written down. **No reading ends anything,** however long it takes, and none at all is written down too. What protects the machine are the program's own limits: each player's cap on the card, the room that it wants before
it starts players early (51 GiB of the machine's memory), and the free memory below which its supervisor pauses.

A launch ends early for these reasons only: another job on the card, by name (the gate refuses because of it, or lets a job in beside it); four refusals of one job for another reason than a late answer; a supervisor that ends
by itself; the owner's `play.sh` or the end of the gap; a HOLD in the bank; a signal; 100 minutes. Then the run is paused, which ends its players at once. **After any break everything begins anew,** with two new links. Nothing of a broken launch counts.

**`OK shared` alone names nobody.** The gate says it also when one sample shows 10% of load or more and no process accounts for it, as a busy desktop does. Nine jobs of the line passed like this from 2026-12-23 on [counted by the
reviewer]. The launch goes on then, and the reading lists each case. It ends only where the gate names somebody (`shared with:`). A bare `nvidia-smi` does not count as another job; the line's own driver leaves it out as well.

**The parent must still be there.** Every start of a link reads the whole lineage again in the parent's folder. When the line's next link is sealed and verified, its packer may delete those files. The check before a launch
therefore looks for each of them, by a list that was made with the program's own inventory (`besideplay.py lineage`).

### Which checks of the program itself read the card, and what a slow answer does to them

| where | how long it waits | when no answer comes |
| --- | --- | --- |
| the gate, before every job of today's line and at the start of a block | 20 s for each of its readings | the job is refused and asked for again after 20 s. No failure is counted |
| the conductor, before each further job of a block (`still_alone`) | five times 20 s | the block is over. **Early play of that generation is thrown away**, and it is played in its turn |
| the conductor, before it starts players early (`no_room`) | two readings of 20 s, tried three times (once until 2026-12-26) | after the third time the next generation has no early play |
| the collect's note of the card's memory | 30 s | it asks torch instead |

Nothing wrong can be sealed by any of them; they cost time. In 886 job logs of the line there is not one failed reading [measured], because its gate asks while nothing plays. The conductor's looks come **while players work**, and there
the fifth launch of the card-sharing test had gaps of more than 10 s for 36% of its time, with two of 50 s [measured]; the four before it for 0 to 3%. It does not take two crews: on the same morning eleven readings
ran out of their 20 s while one net trained alone (run FV). So this test also shows how often early play is lost that way.

### What is written down beside the time

- **Each crew:** when its players were ready, when all had moved, when its turn came and when they had played, in seconds after the seal of the generation before. A crew that begins early starts within a second of that seal.
- **Each training:** how long it waited for batches (`batch_prefetch_wait_s`, which the program always prints) and how long the older rows took to read. The switch that splits that wait in three
  (`prefetch_split_timing`) stays off: the program fixes it in its code, and a test that turned it on would not run the line's program.
- **The machine, every five seconds:** the processors in use by the test and by everybody else, who took the most of the rest, what the disk read and wrote, and for which share of the time some process waited for a processor
  or for the disk. Programs outside this Linux system are not seen.

**When the gain is gone.** A crew that has its first moves a second later ends its play a second later, and so does the generation [calculated: the most that it can cost]. Beside a learn step the first moves came 24 and 26 s after
the start of the crew (`L0`, `L1`), and in the line they come 111 s after the seal before [both measured]. With 262 s today and 207 for a later generation of the new setting, blocks of four fall below the mark when the
first moves come later than 48 s after the seal, and have no gain at all from 80 s on; blocks of 12 at 54 and 80 s. The second crew that needed 126 to 138 s on the morning of 2026-12-26 loaded beside a crew at play, not
beside a learn step. The reading works these limits out again from its own times.

## Time and disk

About 80 minutes of the card [calculated]: two identity checks 9, today's cells 35, the new ones 30, the starts 5 or 6. Without any gain it would be 85, and on a slower machine 90 or more. **The limit is 100.** It was 90 until
the review of 2026-12-26, which would have cut off the bad answer first; it was raised before any number of this test was seen. Before it some 10 minutes without the card for the two claims and copies. They
take 38 GB. They must be deleted before the line gets the card back, because its next claim needs the room; the small files of both runs are kept.

## Recovery

Nothing to recover: the line's folders are only read, and its next link does not know of this one. If the program shows a fault here, the setting stays off, and it is off now in every table of the line.

## What this does not show

- Nothing about strength. That the older net costs about 2% of the growth is calculated; a line that adopts it must be read by its own panel.
- One hour on one day. A machine with other work on the processor may give another ratio.
- Not how a block of 12 or a link of 480 generations behaves.
- The rehearsal drives the same tool over a tiny line on a processor (`tests/test_beside_play_tool.py`). NVML's answers can be tried only on the card.

## The table of the new setting

| value | registered |
| --- | --- |
| `name` | `"BP"` |
| `record` | `"docs/experiments/2026-12-26-beside-play-on-the-card.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LO-01"` |
| `parent.line` | `"A"` |
| `parent.chosen_by` | `"anew"` |
| `parent.last_reading` | `[30.0, null]` |
| `base_settings.sims` | `100` |
| `base_settings.fast_sims` | `16` |
| `base_settings.collect_procs` | `6` |
| `base_settings.gumbel_leaf_cache_entries` | `0` |
| `base_settings.resign_threshold` | `-0.93` |
| `base_settings.value_search_weight` | `0.0` |
| `run_change.forward_form` | `"lean16_compiled"` |
| `chain.links` | `2` |
| `chain.days` | `2` |
| `chain.readings` | `[]` |
| `chain.band` | `[0.45, 0.58]` |
| `control` | `"A"` |
| `lines.A.generations` | `8` |
| `lines.A.change` | `{}` |
| `lines.A.limits.measured_at.fork.sims` | `100` |
| `lines.A.limits.measured_at.fork.fast_sims` | `16` |
| `lines.A.limits.measured_at.fork.collect_procs` | `6` |
| `lines.A.limits.measured_at.fork.gumbel_leaf_cache_entries` | `0` |
| `lines.A.limits.measured_at.fork.resign_threshold` | `-0.93` |
| `lines.A.limits.measured_at.fork.value_search_weight` | `0.0` |
| `lines.A.limits.measured_at.line.sims` | `100` |
| `lines.A.limits.measured_at.line.fast_sims` | `16` |
| `lines.A.limits.measured_at.line.collect_procs` | `6` |
| `lines.A.limits.measured_at.line.gumbel_leaf_cache_entries` | `0` |
| `lines.A.limits.measured_at.line.resign_threshold` | `-0.93` |
| `lines.A.limits.measured_at.line.value_search_weight` | `0.0` |
| `lines.A.limits.calls.least` | `0.8` |
| `lines.A.limits.calls.most` | `1.25` |
| `lines.A.limits.full_visits_min` | `0.95` |
| `value_drift` | `null` |
| `disk.floor_gib` | `40` |
| `disk.claim_min_gib` | `120` |
| `panel.book.file` | `"openings_ll/panel_2400.jsonl"` |
| `panel.book.sha256` | `"6b2e1c6921f4988fbc523626cf14ca913efeaaf7f8667341c0895907e015f5c4"` |
| `panel.ladder` | `["n512", "n768", "n1024", "n1536", "n2048", "n3072", "n4096"]` |
| `panel.start_rungs.100` | `"n768"` |
| `panel.start_rungs.256` | `"n1536"` |
| `panel.pilot_chunks` | `[16, 17]` |
| `panel.order` | `[]` |
| `block.generations` | `4` |
| `block.lanes` | `1` |
| `block.players_ahead` | `true` |
| `block.older_net` | `true` |

## Verdict

**UNREAD.** Launched on 2026-12-26 at 12:45 from commit 9818be93b, stopped at 13:55 by a HOLD in its folder. The lock of the side jobs that use no card was allowed to stay in use during it (`SKIP`), so
such a job of our own may have run beside it. The first cell (new, 976 to 979) was whole and the second (today) had three of its four generations. By the rule above a stopped launch
is UNREAD, and nothing in this section is a word about the setting.

**The cause: other projects' jobs.** In the first quarter of an hour they used 4 to 6 processors, in the ten minutes after it 19 to 26, and then 7 to 10 [measured, every five seconds]. Toward the end one of them held 37 GB of memory: that was seen
once by hand, at 13:54 in the list of processes, and is not in the test's files. They hold the machine's free memory, which fell from 95 to 34 GiB [measured]. A check of the load before the launch would have let this one begin. At the pace of the second cell the four cells could not have ended before the limit [calculated].

**A rule that was added before the launch**, and before any number was seen. It lay in the test's folder, not in this record:

> if the word is LOAD AHEAD ALONE and early play was lost only through late answers of the card, a gate that named nobody, or a bare `nvidia-smi`, the word keeps `older_net` off for now and closes nothing. The record then
> names the number lost, and the test may be repeated.

It was not needed: the word is UNREAD, and no early play was lost. It holds for the repeat too.

### What the launch showed, only to describe

| from one seal to the next | setting | seconds | others' processors, mean | share of the time in which the card owed a late answer |
| --- | --- | --- | --- | --- |
| 976 to 977 | new | 230 | 4.9 | 51% |
| 977 to 978 | new | 333 | 12.3 | 59% |
| 978 to 979 | new | 470 | 23.6 | 77% |
| 976, 977, 978, each from check to check | today | 417, 415, 432 | 9.1, 9.6, 8.8 | 65%, 61%, 59% |

All of it is measured. The two settings played beside different loads, so these rows cannot be divided by each other.

- **The program did what it should.** Three of three early plays were used, every net was the one that was due, and both settings played the same games in 976. No job failed.
- **The trainer hardly worked while the next crew played.** In 977 it took 196 s to make the trainer and in 978 304 s, against 2 s in a job alone. Both times it was done just when the next crew's players had left the card. In
  976 the learn step stood still for about 124 s between its two training windows, until 977's players had finished. The updates themselves took their usual time [all measured]. So play and learning ran largely one after
  the other, and the cycle even beside a small load was 230 s where 205 had been calculated.
- **The card's answers hung in the same way** during nearly every play phase, up to 203 s, in today's cells too, and came back when the players left. **The cause is not known,** nor whether the test's own reading of the card once a second has a part in it.
  In the card-sharing test the learn step beside play took 84 to 89 s without any of this (`L0`, `L1`, on 2026-12-26 between 0:17 and 0:25), read as often. But there the trainer was made before the crew's first move, so
  that test never showed a trainer that is made beside players at work.
- **Two readings, one second apart, showed 27,889 MiB** on the card. All others stayed below 14.4 GiB. It was probably a job of another project that lays its hand on most of the card when it starts [guessed]. By the rule
  above these two seconds would have given DOES NOT FIT.
- The two identity checks took 260 and 655 s, against 270 calculated.

**What this means for the gain that was expected.** If the trainer keeps standing still beside a crew, the calculated 1.18 is too high: with a cycle of 230 s and 255 s today a block of 12 gives 1.10 [calculated].
