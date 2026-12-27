# Everything that shortens a generation of the long line, switched on together and timed on the card

**REGISTERED (2026-12-26), not launched.** It takes the place of [the repeat](2026-12-26-beside-play-again.md) of the test of players that begin beside the learn step, which is not launched any more: the program has changed since. The
question is now whether **the whole set** pays for one change of the line. [If it passes](#after-a-pass-one-new-line), one new line takes all of it. If not, the line goes on as it is.

**It is meant for a quiet machine, after the owner's restart of the computer.** In the evening of 2026-12-26 the ends of processes that hold the card hung for half a minute in each generation, and why is not known.
This record stands by itself: no time of an earlier launch goes into its word.

Every number here says whether it was measured, calculated or guessed.

## The two settings

| | table | what it is |
| --- | --- | --- |
| **today** | [`TW`](2026-12-26-beside-play-whole-set-today.md) | LO's table as the line plays it now: every generation is a job of its own |
| **new** | `BW`, below | the same with the whole set |

| the set | what it does | does it change a game? |
| --- | --- | --- |
| blocks, with `players_ahead` | several generations share one pass of the GPU gate, and the next players [load while the trainer works](2026-12-25-players-load-ahead.md) | no |
| `older_net` | they also [begin to play then](2026-12-26-learner-beside-play.md), with the net of the generation before the last | **yes: this is a change of the recipe** |
| `trainer_first` | they begin when the trainer has made its first update | no |
| `seal_beside_ends` | the collect is [sealed while its players still end](2026-12-26-seal-beside-the-players-ends.md) | no |
| `forward_helpers: false` | the players have none of [torch's compile helpers](2026-12-26-players-without-compile-helpers.md) | no |

**The test times the set as a whole and none of its parts.** The reading prints beside each generation what can be seen of them: how long the players took to end and how long the job waited for that, how long the trainer took to be made,
and when the next players moved first.

Both links go on from the end of the line's third link, generation 1215, on copies. The line writes nothing for this and reads nothing of it. Every job, check, seal, start and stop is the program's own
([source](source/2026-12-26-beside-play-whole-set/besideplay.py.txt)). The parent has no reading of its own at that end, so the two links go on in the line's chain, as its fourth link does.

## Before the pairs: does the new program play the same games?

Three checks, and each can only stop the test:

1. **The known games, about six minutes of the card** ([source](source/2026-12-26-beside-play-whole-set/known.py.txt)). Generation 533 is collected once more at the new pin, by players without helpers, sealed while they end, with programs that are compiled
   anew and then copied. Its content has to have the digest that this generation has always had with the compiled net (`0baa086c2a0444e8…`, 74,258 rows; so at three pins [measured]). `launch.sh` refuses without the answer SAME at its own pin.
2. **The line's own generation 1216.** Today's setting plays it with the programs of the line's fourth link, from the same net. Its games have to be those that the line sealed, byte for byte.
3. **The same generation in the new setting.** It is played by the same net there, so its games and rows have to be the same too. That shows on the card that nothing in the set but the older net changes a game.

## The steps

1. The identity check of the new setting's link, then that of today's. They come first, so that both are out of the way and tell how fast the machine is.
2. **Pairs of short cells: new, today, new, today, new, today,** and a fourth pair if it fits into the time. A new cell is one block of three generations, today's is two generations.

**The first generation of every cell is left out, in both settings,** because a supervisor has just started then, and what is slow only after a start would count for one side.

## What is compared

- **A cycle** of the new setting: from the seal of one generation to the seal of the next. That is what every generation of a block adds, but the first. A new cell gives two of them. With the set on a collect is sealed before its
  players have ended; that shifts both seals alike.
- **A generation of today's:** the second of its cell, from check to check, as the line lives through it.
- **A pair:** the mean cycle of a new cell, divided by the mean of its neighbours: today's cell after it and the one before. So a load that rises or falls steadily drops out. Only the first pair has one neighbour.
  Its counted generation of today's comes about 12 minutes after its new cycles, so a load that rises counts for the new setting: with 5 to 15% in each pair's time and no other scatter it passes from a true ratio of 1.089 to 1.098 on, and with a load that falls by 5% only from 1.111 to 1.119 [calculated].
  So the word is read beside the times of today's cells, which the reading prints one by one.
- **The ratio** is that of a block of twelve, the length that a line would use: `12 / (1 + 11 q)`, with `q` the pair's quotient. The first generation of a block has no early play and takes what it takes today.

**The deciding number** is the ratio of the mean logarithm of `q` over the whole pairs that are not left out, with bounds by how the pairs scatter (Student's t, as for eight of ten; they hold the truth in about seven of ten tests, because
two neighbouring pairs share a cell). One command prints all of it and the word: `besideplay.py read --out <launch>`.

**The mark is 1.10,** as in the tests before. **The lower bound has to reach 1.09,** where it was 1.084: that is what the set has to give before the older net is worth its price. Without that net the rest of the set gives 1.069 (loading ahead
1.062 [measured, and worked out for twelve], the ends about 1.8 of 253 s [measured]), and the older net costs about 2% of the growth: 1.069 / 0.98 = 1.091.

**These 2% are only calculated. Nobody has measured in games what the older net costs,** and this test does not measure it either: it times generations and plays no net against another. If the true price is higher, a pass is worth less than the table [below](#what-a-saving-would-pay) says: at a ratio of 1.10 the gain is gone when the older net costs about 9% of the growth [calculated].

| word | when | what follows |
| --- | --- | --- |
| **NOT THE SAME DATA** | another net played a generation than was due; or generation 1216 has other games or rows in one setting than in the other, or other games in today's setting than the line sealed; or early play was thrown away because the plan at the turn was another one | no line uses the set until the difference is explained here |
| **UNREAD** | fewer than three pairs are whole; the launch was stopped, but for the case below; a job failed; another job was on the card, by name; early play was lost for a reason that is not named below | all of it again, in new folders. First read why |
| **DOES NOT FIT** | in at least two pairs the card held more than 24 GiB in two readings in a row during one job of the new setting, or players were not begun early for want of memory | `older_net` stays off until its memory is measured anew |
| **THE WHOLE SET** | the ratio is at least 1.10 and its lower bound at least 1.09 | [one new line](#after-a-pass-one-new-line) takes all of it at the next change of link |
| **NOT WITH THE OLDER NET** | the upper bound is below 1.10 | `older_net` and `trainer_first` stay off and the line goes on as it is. The rest of the set was not timed by itself; whether it is worth a line is a decision of its own |
| **NOT DECIDED** | anything else | the line goes on as it is, and this closes nothing. A repeat counts by itself |

The first row that holds decides. Four things are said beforehand:

- **Early play that is lost through a late answer of the card, a gate that names nobody, or a bare `nvidia-smi` is no failure.** Its time counts and it is named. **The same holds when the trainer beside it made its first update too late,**
  so that the players waited for their turn: that is how `trainer_first` works, and the time that it costs belongs to the set. If the word is then NOT WITH THE OLDER NET, it closes nothing.
- **Memory in other jobs' hands is no word about the setting.** When early play is refused because the machine's memory is short while others hold more than 10 GiB of it, that pair is left out: it has no quotient, and neither its full card
  nor its lost play counts for DOES NOT FIT. The first two rows still hold for it, and its cell of today's stays the neighbour of the next pair. With fewer than three others the word is UNREAD.
- **One full pair is no word either,** nor is a single reading, or one between two jobs. A full pair is named, and a second one would decide. A pair that was broken off counts here with what is known of it.
- **A fourth pair that is broken off does not spoil three whole ones,** if the limit of 100 minutes or the owner's `play.sh` ended the launch. Any other stop is UNREAD.

## How sure

From the line's own generations, 2026-12-24 to 12-26: cut into cells in this order, with two settings that are really the same, and with the true ratio then laid over them [calculated from measured times]. The windows overlap, so the shares
are rough. **Quiet** are the windows whose median generation took at most 285 s; the line's fastest link had 246. Each cell of the table: THE WHOLE SET / NOT WITH THE OLDER NET / NOT DECIDED.

| | standard deviation of the ratio | true ratio 1.00 | 1.07 | 1.10 | 1.13 | 1.16 | 1.20 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 pairs, quiet (238 windows) | 0.03 | 0 / 98 / 2% | 4 / 48 / 48% | 27 / 20 / 53% | 63 / 2 / 35% | 88 / 0 / 12% | 97 / 0 / 3% |
| 3 pairs, quiet (253) | 0.035 | 0 / 94 / 6% | 3 / 46 / 51% | 23 / 18 / 59% | 53 / 3 / 45% | 78 / 0 / 22% | 93 / 0 / 7% |
| 4 pairs, slower (109) | 0.035 | 0 / 80 / 20% | 1 / 28 / 72% | 9 / 7 / 83% | 39 / 1 / 60% | 72 / 0 / 28% | 83 / 0 / 17% |
| 3 pairs, slower (122) | 0.045 | 0 / 63 / 37% | 2 / 23 / 75% | 9 / 10 / 81% | 27 / 2 / 71% | 55 / 0 / 45% | 70 / 0 / 30% |

**What is expected** [calculated from cycles that were measured with parts of the set]: a cycle of 205 s against 253 gives 1.21, one of 215 gives 1.16. In the first launch a cycle took 230 s, with a trainer that stood still beside the next
players. That gives 1.09. `trainer_first` was built against it and has never run on the card. If it does not help, the test will not pass.

## What a saving would pay

After the end of the line's fourth link, generation 1335, there are 840 generations left to A-2175. On a quiet machine they take 61 hours today, at the 261 s of the line's second link [calculated].

| ratio | saved to A-2175 | after 2% more generations for the older net (that price is calculated, not measured) |
| --- | --- | --- |
| 1.02 | 1.5 h | about nothing |
| **1.10, the mark** | 5.5 h | 4.4 h |
| 1.16 | 8.4 h | 7.3 h |
| 1.20 | 10.1 h | 9.1 h |

- **The change of the line itself costs about a quarter of an hour of the card:** less than eight minutes without a generation, as at the last change of table [measured], and six for the known games if the pin is not this test's.
- **This test costs about 1.75 hours of the card.** So the two together are paid from a ratio of about 1.055 on. The mark is higher because of the older net's price, which is only calculated, and because the set without that net would
  give most of 1.07 with the recipe unchanged.
- **If the slow hours of 2026-12-26 come back** the ends of the players are worth more: 688 s of the line's second link could have been hidden, and 354 s of the first 17 generations of its third [calculated from its logs].

## Before a start, and when it stops

**A launch begins only if,** for one minute before it, other jobs use at most **6 processors** in the mean, and **82 GiB** of the machine's memory are free (a crew takes up to 30, and the program wants 51 beside it before it starts players
early). A job on the card, a HOLD, a changed file, a parent whose files are gone, or known games that were not played or were others stand in its way too.

**The driver works out all the time when three pairs would be whole:** the seconds that each step takes on a quiet machine, times how much slower the last two steps were, or the present one, if it is slower already. **When that lies beyond
the limit, it stops at once.** So the machine may be a third slower than a quiet one for three pairs, and a twentieth for four. In the evening of 2026-12-26 the line took 1.6 times its quiet time: there this test would have stopped by itself.

It ends early for these other reasons only: another job on the card, by name; four refusals of one job for another reason than a late answer; a supervisor that ends by itself; the owner's `play.sh` or the end of the gap; a HOLD in
the test's folder; a signal; 100 minutes. Then the run is paused, which ends its players at once. After any break everything begins anew.

**The instrument** reads the card in its own process by the driver's library, every five seconds, in both settings alike. No reading ends anything. Every five seconds it also writes down the processors in use by the test and by everybody else,
the memory in the others' hands, the disk, and for which share of the time some process waited. Each pair carries the processors that others used: up to 6 it is called quiet, above that loaded, and both kinds are printed apart too.

## When, and how long

**From the first sealed generation of the line's fourth link until that link is sealed and verified,** in a gap between two generations. Before that there are no programs and no games to compare with; after it the line's packer deletes files of
the parent that every start reads. The check before a launch looks for each of them. On a quiet machine that window is about nine hours long [calculated].

| step | card | without the card |
| --- | --- | --- |
| the parent is named and the programs copied; two claims and copies, 40 GB | | about 12 min |
| the line comes to the end of its generation | up to 5 min, it plays | |
| the known games | 6 min [measured] | |
| **the test: three pairs, or four** | **74 or 95 min** [calculated], 100 at most | |
| the word; the copies are deleted; the line goes on | 3 min, idle | |
| **together, on a quiet machine** | **about 83 or 104 min** | |

## After a pass: one new line

**THE WHOLE SET leads to one new table, `LQ`, that goes on from the end of the line's link then running, with all of the set and blocks of twelve.** Nothing else changes: seeds, searches, openings, window, training, readings with their limits, the
nine days and the end at A-2175 are LO's. The reading at A-1455 stays due with its limit of +30.

LO's own record allows newer code without a table, but not this: the set stands in the table, and the older net is a change of the recipe. **`LQ`'s record must say so,** and that its nets compare with the line's earlier ones only across that change.
[LP](2026-12-24-rl-long-line-after-2175.md) and its bridge then need names that come later in the alphabet than `LQ`, and another parent, by a dated note there before their claim.

| | step | takes | when |
| --- | --- | --- | --- |
| 1 | the verdict is written here | 10 min | with the word |
| 2 | `LQ`'s table, record and tests; review; merge | one pass of the checks and one review | at once after the word |
| 3 | its pin is built. If the program is the one of this test, the known games are not asked again | about 10 min of processor [measured] | after the merge |
| 4 | two small generations at LO's pin and at the new one, with the older net off: the same games, rows and nets | up to 15 min of processor | after 3 |
| 5 | the list of what differs between the two pins is read by somebody who did not write it | | beside 4 |
| 6 | the line's driver is told to wait after its link (`HOLD-BY-PERSON`) | | when the last ten generations of the link begin, and only if 2 to 5 are done |
| 7 | the link is sealed, and its verify runs on beside the next steps | | at the change of link |
| 8 | if step 3 found another program: the known games | 6 min of the card | in the hold |
| 9 | LO's driver is ended, its packer and books are taken over, the line's permit is written, `LQ`'s first link is claimed | less than 8 min to the first generation [measured at the change to LO] | in the hold |
| 10 | the first block is looked at: every generation but its first began early, `not_early` is empty, the audit names the older net | about 45 min, the line plays | after 9 |
| 11 | `LO-REVOKED` is laid beside the links | | after the first sealed generation |

**The next change of link after the window of this test is A-1335.** If steps 2 to 5 are not done by then, nothing waits: LO's next link starts by itself as it is, and the change comes at A-1455, after that reading.

**The way back,** before `LQ` has sealed a generation: LO's next link at LO's pin and permit, once `LQ`'s first link is closed or its folder moved. Afterwards: a table with a later name that goes on from `LQ`'s last sealed link without the set.

## Tests

In every test run, on the processor. Two tiny links with the settings of both tables are claimed, driven through two pairs by the program's own command, and read; the overlap and the wait for the trainer are on in one of them, the compiled net is not.
The known games are rehearsed with a tiny compiled net: programs made anew, copied, played from the copy without helpers and sealed while the players end, with the content of a collect that was made the usual way. A launch without that answer, with other
programs than the line's link has, or from another parent is refused. The two tables differ in the set and in nothing else, and go on from the line's third link by the program's own rule.

The claim's own checks accepted both tables on the line's real second link, which stood in for the third while that one was still being made (2026-12-26) [tried].

## Recovery

Nothing to recover: the line's folders are only read. The set is off in every table of the line.

## What this does not show

- **Nothing about strength.** That the older net costs about 2% of the growth is only calculated and was never measured in games. The first that can show it is the line itself with the set on, by its readings against its past growth, and only roughly:
  one reading has an interval of about 21 Elo to either side, and 2% of the growth between two readings is about 1 to 3 Elo.
- **Not what each part of the set saves,** and not whether the set without the older net would pay.
- One or two hours on one day, beside the load that there was.
- Not how a block of 12 or a link of 120 generations behaves. The ratio for 12 is calculated from cycles inside blocks of three.
- Not whether slow hours come back.

## The table of the new setting

| value | registered |
| --- | --- |
| `name` | `"BW"` |
| `record` | `"docs/experiments/2026-12-26-beside-play-whole-set.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LO-03"` |
| `parent.line` | `"A"` |
| `parent.chosen_by` | `"continues"` |
| `base_settings.sims` | `100` |
| `base_settings.fast_sims` | `16` |
| `base_settings.collect_procs` | `6` |
| `base_settings.gumbel_leaf_cache_entries` | `0` |
| `base_settings.resign_threshold` | `-0.93` |
| `base_settings.value_search_weight` | `0.0` |
| `run_change.forward_form` | `"lean16_compiled"` |
| `run_change.forward_helpers` | `false` |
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
| `seal_beside_ends` | `true` |
| `block.generations` | `3` |
| `block.lanes` | `1` |
| `block.players_ahead` | `true` |
| `block.older_net` | `true` |
| `block.trainer_first` | `true` |

The reading will be added here.
