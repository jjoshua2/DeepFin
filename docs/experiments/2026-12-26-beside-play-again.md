# Players that begin beside the learn step, on the card again: in pairs that a drifting load cannot spoil

**NOT LAUNCHED, AND REPLACED (2026-12-26)** by [the test of the whole set](2026-12-26-beside-play-whole-set.md): the program has changed since, and the line should change once for everything. No pair was played. What follows is the plan as it was registered.

**REGISTERED (2026-12-26), not launched.** The first launch of [this test](2026-12-26-beside-play-on-the-card.md) is UNREAD: other projects' jobs slowed the machine, and the load changed from cell to cell. The question
and the two settings are the same. New are the order of the cells, the way they are compared, the condition for a start, and a stop that comes as soon as the plan can no longer end in time. **This record stands by itself:**
no time of the first launch goes into its word, and what is said of that launch here explains the plan and nothing else.

**The launch waits (2026-12-26).** The trainer that stood still in the first launch waited for answers of the card. Such waits also came in the running line on that day, without players that begin early: a new process, more memory, the
end of a process and status queries went unanswered for up to minutes while other processes computed. **Which reader or program is the cause, if one of them is, is not known.** In the two generations of the line that could be looked at
closely no status query was open when the wait began, so the queries are rather another victim. The program may still change for such hours. The plan below then holds for the changed program, with its commit named here. If this test's own
reader of the card has to go too, the row DOES NOT FIT has nothing left to read, and that rule needs a new look before the launch.

Every number here says whether it was measured, calculated or guessed.

## The two settings

| | table | what it is |
| --- | --- | --- |
| **today** | [`TR`](2026-12-26-beside-play-again-today.md) | LO's table as the line plays it now, without blocks: every generation is a job of its own |
| **new** | `BR`, below | the same in blocks of three, with `players_ahead` and `older_net` |

They differ in the block and in nothing else (a test holds that). The new setting carries three changes at once, as a line would adopt them: the block, the loading ahead and the early play. Loading ahead alone is not
played; it was read as 1.044 against blocks without it ([LA](2026-12-25-players-load-ahead.md) [measured]).

Both links go on from the end of the line's second link, generation 1095, on copies. The line writes nothing for this and reads nothing of it. Every job, check, seal, start and stop is the program's own
(as it was registered: `git show 9e54d15ff:docs/experiments/source/2026-12-26-beside-play-on-the-card/besideplay.py.txt`; the file has since become [the next test's](source/2026-12-26-beside-play-whole-set/besideplay.py.txt)). The compiled programs are those with which the line's second link plays. The line's third link compiles its own, so its games are not compared with these.

**The parent has no reading of its own at that end:** the line's next panel is due later. The two links therefore go on in the line's chain, as its third link does, with a permit that names no reading.

## The steps

1. The identity check of the new setting's link, then that of today's. They come first, so that both are out of the way and tell how fast the machine is.
2. **Pairs of short cells: new, today, new, today, new, today,** and a fourth pair if it fits into the time. A new cell is one block of three generations, today's is two generations.

**The first generation of every cell is left out, in both settings.** A supervisor has just started then, and what is slow only after a start would count for one side: with 5 s more in today's cells alone, a true ratio of 1.062
would read as 1.081, and with 10 s as 1.100 [calculated]. Such a cost exists: in the line's second link the first moves came after 47 to 50 s in the first three generations and after about 38 s later [measured, by the review]. The reading still
prints when each generation moved first, also those that are left out.

## What is compared

- **A cycle** of the new setting: from the seal of one generation to the seal of the next. That is what every generation of a block adds, but the first. A new cell gives two of them.
- **A generation of today's:** the second of its cell, from check to check, as the line lives through it.
- **A pair:** the mean cycle of a new cell, divided by the mean of its neighbours: today's cell after it and the one before. So a load that rises or falls steadily drops out. Only the first pair has one neighbour.
  Its counted generation of today's comes about 12 minutes after its new cycles. If the machine gets 10% slower in each pair's time, that alone makes a true 1.062 read as 1.083, and a true 1.10 as 1.122 [calculated, by the review]:
  a load that rises counts for the new setting. **Near the mark a word can turn on that alone:** with 5% in each pair's time and no other scatter, three pairs give LEARNER BESIDE PLAY at a true 1.09, and with a load that
  falls as fast NOT DECIDED up to a true 1.11 [calculated]. At a true 1.062 a steady rise of up to 15% never gives it. So the word is read beside the times of today's cells, which the reading prints one by one.
- **The ratio** is that of a block of twelve, the length that a line would use: `12 / (1 + 11 q)`, with `q` the pair's quotient. The first generation of a block has no early play and takes what it takes today.

**The deciding number** is the ratio of the mean logarithm of `q` over the whole pairs that are not left out, with bounds by how the pairs scatter (Student's t, as for eight of ten). **They hold the truth in about seven of ten tests, not in eight,**
because two neighbouring pairs share a cell of today's: in 70% of 20,000 made-up tests,
in 66 to 69% of the windows of the line's own quiet hours, and in 83 to 90% of the loaded ones [calculated]. One command prints all of it and the word: `besideplay.py read --out <launch>`. It also prints today's time and the cycles beside the time of each whole new cell, so that a part of the cost that the cycles do not show would be seen.

**The mark is 1.10,** as before. Level is 1.084: blocks with loading ahead alone give 1.062 [calculated and measured], and the older net costs about 2% of the growth [calculated, not measured].

| word | when | what follows |
| --- | --- | --- |
| **NOT THE SAME DATA** | another net played a generation than was due; or generation 1096 has other games or rows in one setting than in the other; or early play was thrown away because the plan at the turn was another one | no line uses it until the difference is explained here |
| **UNREAD** | fewer than three pairs are whole; the launch was stopped, but for the case below; a job failed; another job was on the card, by name; early play was lost for a reason that is not named below | all of it again, in new folders. First read why |
| **DOES NOT FIT** | in at least two pairs the card held more than 24 GiB in two readings in a row during one job of the new setting, or players were not begun early for want of memory | `older_net` stays off until its memory is measured anew |
| **LEARNER BESIDE PLAY** | the ratio is at least 1.10 and its lower bound at least 1.084 | the next table may ask for blocks of 12 with both; its record must say that this changes the recipe |
| **LOAD AHEAD ALONE** | the upper bound is below 1.10 | the next table may ask for blocks of 12 with `players_ahead`, as LA allowed; `older_net` stays off |
| **NOT DECIDED** | anything else | `older_net` stays off, and this closes nothing. A repeat counts by itself |

The first row that holds decides. Four things are said beforehand:

- **Early play that is lost through a late answer of the card, a gate that names nobody, or a bare `nvidia-smi` is no failure.** Its time counts and it is named. If the word is then LOAD AHEAD ALONE, it keeps `older_net` off for
  now and closes nothing. That rule was added before the first launch, and it holds here.
- **Memory in other jobs' hands is no word about the setting.** When early play is refused because the machine's memory is short while others hold more than 10 GiB of it, that pair is left out: it has no quotient,
  and neither its full card nor its lost play counts for DOES NOT FIT. The first two rows of the table still hold for it: other data, a failed job and another job on the card are faults in any pair. Its cell of today's setting stays the
  neighbour of the next pair. What the others hold is read for the
  time in which the conductor can refuse: from the seal of the generation before for 61 s, or up to the generation's turn if it ended players that it had started already. The most in that time counts. With fewer than three others
  the word is UNREAD.
- **One full pair is no word either,** nor is a single reading, or one between two jobs. In the first launch two readings, one second apart and between two jobs, showed 27.9 GiB, probably of another project's job [guessed]. A full
  pair is named, and a second one would decide. A pair that was broken off counts here with what is known of it: play that was refused, and the card's memory if its cell of the new setting is whole.
- **A fourth pair that is broken off does not spoil three whole ones,** if the limit of 100 minutes or the owner's `play.sh` ended the launch. Neither has to do with what was measured. Any other stop is UNREAD.

## How sure

From the line's own generations, 2026-12-24 to 12-26: cut into cells in this order, with two settings that are really the same, and with the true ratio then laid over them [calculated from measured times]. The windows overlap,
so these shares are rough. **Loaded** are the windows that lie mostly between 15:00 and 19:00 on 12-24 or between 9:00 and 15:00 on 12-25; all others are quiet.

| | standard deviation of the ratio near 1.18 | true ratio 1.18: LEARNER BESIDE PLAY / NOT DECIDED | true ratio 1.10 | true ratio 1.05: LOAD AHEAD ALONE / NOT DECIDED | true ratio 1.00 |
| --- | --- | --- | --- | --- | --- |
| 4 pairs, quiet hours | 0.030 | 95% / 5% | 28% BESIDE, 19% ALONE, 53% open | 76% / 24% | 98% ALONE |
| 4 pairs, loaded hours | 0.042 | 71% / 29% | 8%, 6%, 86% | 38% / 62% | 72% |
| 3 pairs, quiet hours | 0.035 | 90% / 10% | 26%, 17%, 57% | 61% / 38% | 91% |
| 3 pairs, loaded hours | 0.052 | 56% / 44% | 8%, 12%, 81% | 36% / 64% | 56% |

A false LEARNER BESIDE PLAY came in 1% of the windows or fewer at a true 1.05, and in 0 to 3% at 1.062, the value of loading ahead alone. **None of these hours was loaded as heavily as the first launch,** where others used up to
26 processors in the mean of five minutes. There the bounds will be wider, and the word may be NOT DECIDED. The two generations of today's cells cost a little precision against one (quiet, four pairs: 0.026), because the counted
one lies further from the cell before it; a bias that no bound shows would cost more.

The gain itself may be smaller than was calculated for the first launch (1.18): there the trainer stood still for most of the time in which the next crew played, and a cycle took 230 s where 205 had been expected, even beside a
small load. With 230 s against 255 a block of twelve gives 1.10, which this test cannot tell from the mark. **The reading therefore prints for every generation** how long the learn step took, how long of it went into making the
trainer, and for which share of each cell the card owed a late answer.

## On a quiet machine and beside a load

Beside a load, play waits for processors, and the saving may be another one. So they are kept apart: each pair carries the processors that others used meanwhile. **Up to 6 it is called quiet, above that loaded.** The reading
prints the ratio and the seconds saved in a generation for the quiet and the loaded pairs, each by itself. The word is made of all pairs, and whoever uses it must say beside which load it was read. Two or three pairs of one kind
have wide bounds: a difference between the kinds is a hint, not a finding.

## Before a start, and when it stops

**A launch begins only if,** for one minute before it, other jobs use at most **6 processors** in the mean, and **82 GiB** of the machine's memory are free (a crew takes up to 30, and the program wants 51 beside it before it starts
players early). Everything that was in the way of the first launch still is: a job on the card, a HOLD, a changed file, a parent whose files are gone.

**The first launch would have passed this condition:** its load came ten minutes later. So the driver also works out, all the time, when three pairs would be whole: the seconds that each step takes on a quiet machine, times how much
slower the last two steps were, or the present one, if it is slower already. **When that lies beyond the limit, it stops at once.** By the first launch's own times that would have been in the second identity check, after some 13
minutes of the card instead of 70 [calculated]. So the machine may be a third slower than a quiet one for three pairs, and a twentieth for four.

It ends early for these other reasons only: another job on the card, by name; four refusals of one job for another reason than a late answer; a supervisor that ends by itself; the owner's `play.sh` or the end of the gap; a HOLD in
the test's folder; a signal; 100 minutes. Then the run is paused, which ends its players at once. After any break everything begins anew.

## The instrument

The driver reads the card in its own process by the driver's library, **every five seconds.** In the first launch it was once a second. Whether those readings had a part in the late answers is being looked into, and the launch waits
for it; both settings are read alike. No reading ends anything. Every five seconds it also writes down the processors in use by the test and by everybody else, the memory in the others' hands, the disk, and for which share of the time some
process waited.

## The parent's files

Every start of a link reads the lineage again in the parent's folder. The line's packer deletes there in two steps: the large files of all but the last two generations, when the next link has its copy; the last two and the copy of the
earlier ones, when the next link is sealed and verified. **After the first step a link can still be made:** the first launch's parent was in that state [measured]. So nothing has to be changed in the line, if the test ends before the
line's third link is sealed and verified. The check before a launch looks for each of the files, by a list that `parent.sh` makes when the parent is sealed. **If they are gone this test is over before it began.**
Both tables go on from the line's second link (`parent.kind`), and the marks, the generations and the count of links are that link's. A start from the third link is another test: it needs new tables and a new record. `parent.sh` refuses
every other parent. It can only be given again for the same link, and links that `prepare.sh` made for another end seal of it are refused, by the check and by `prepare.sh`.

## Time and disk

On a quiet machine **74 minutes of the card for three pairs and 95 for four** [calculated: identity checks 4.5 each, a new cell 11, one of today's 8.5, each start 0.75]. The limit is 100. Beforehand some 10 minutes without the card for the
two claims and copies. They take some 40 GB and must be deleted before the line gets the card back; the small files are kept.

## Recovery

Nothing to recover: the line's folders are only read. The setting is off in every table of the line.

## What this does not show

- Nothing about strength. That the older net costs about 2% of the growth is calculated.
- One or two hours on one day, beside the load that there was.
- Not how a block of 12 or a link of 480 generations behaves. The ratio for 12 is calculated from cycles inside blocks of three.
- Not why the card answers late and the trainer stands still while a crew plays. That is looked into by itself, before this launch.

## The table of the new setting

| value | registered |
| --- | --- |
| `name` | `"BR"` |
| `record` | `"docs/experiments/2026-12-26-beside-play-again.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LO-02"` |
| `parent.line` | `"A"` |
| `parent.chosen_by` | `"continues"` |
| `base_settings.sims` | `100` |
| `base_settings.fast_sims` | `16` |
| `base_settings.collect_procs` | `6` |
| `base_settings.gumbel_leaf_cache_entries` | `0` |
| `base_settings.resign_threshold` | `-0.93` |
| `base_settings.value_search_weight` | `0.0` |
| `run_change.forward_form` | `"lean16_compiled"` |
| `chain.links` | `64` |
| `chain.days` | `9` |
| `chain.readings` | `[{"generations": 480, "least": 40.0}, {"generations": 480, "least": 30.0}]` |
| `chain.band` | `[0.45, 0.58]` |
| `control` | `"A"` |
| `lines.A.generations` | `15` |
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
| `block.generations` | `3` |
| `block.lanes` | `1` |
| `block.players_ahead` | `true` |
| `block.older_net` | `true` |

The reading will be added here.
