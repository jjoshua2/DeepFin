# Everything that shortens a generation of the long line, switched on together and timed on the card

**THE WHOLE SET (2026-12-27): the ratio is 1.161 in blocks of twelve, between 1.143 and 1.180, over four quiet pairs.** That is at least the mark of 1.10, and the lower bound reaches its level of 1.098. [The reading](#the-reading) has the numbers,
and a reason to expect only about 1.12 from the line. What follows is one new line, [`LQ`](2026-12-27-rl-long-line-whole-set.md).

Registered on 2026-12-26, before the launch. It takes the place of [the repeat](2026-12-26-beside-play-again.md) of the test of players that begin beside the learn step, which is not launched any more: the program has changed since. The
question is now whether **the whole set** pays for one change of the line. [If it passes](#after-a-pass-one-new-line), one new line takes all of it. If not, the line goes on as it is.
The same test can time [a smaller set](#which-of-the-two-sets-is-played) in its place, the one without the older net.

**It is meant for a quiet machine, after the owner's restart of the computer.** In the evening of 2026-12-26 the ends of processes that hold the card hung for half a minute in each generation, and why is not known.
This record stands by itself: no time of an earlier launch goes into its word.

Every number here says whether it was measured, calculated or guessed.

## The two settings

| | table | what it is |
| --- | --- | --- |
| **today** | [`TW`](2026-12-26-beside-play-whole-set-today.md) | LO's table as the line plays it now: every generation is a job of its own |
| **new** | `BW`, below | the same with the whole set |
| or, in its place | [`BV`](2026-12-26-beside-play-smaller-set.md) | the same with the whole set but for `older_net` and `trainer_first` |

| the set | what it does | does it change a game? |
| --- | --- | --- |
| blocks, with `players_ahead` | several generations share one pass of the GPU gate, and the next players [load while the trainer works](2026-12-25-players-load-ahead.md) | no |
| `older_net` | they also [begin to play then](2026-12-26-learner-beside-play.md), with the net of the generation before the last | **yes: this is a change of the recipe** |
| `trainer_first` | they begin when the trainer has made its first update | no |
| `seal_beside_ends` | the collect is [sealed while its players still end](2026-12-26-seal-beside-the-players-ends.md) | no |
| `forward_helpers: false` | the players have none of [torch's compile helpers](2026-12-26-players-without-compile-helpers.md) | no |

### Which of the two sets is played

**The whole set, `BW`, unless a probe says before the launch that a trainer cannot work beside players.** The older net pays only if players can play while the trainer works. In the first launch the trainer stood still beside them. `trainer_first` was
built against that and has never run on the card. A probe that was prepared on 2026-12-26 asks for six to nine minutes of the card whether it helps. If its word is NOTHING GOES ON BESIDE PLAY or THE ONE IN PLACE STOOD, the smaller set is played. The choice is one word in the test's `pin.env`, `SET=BW` or `SET=BV`, and is made
before `prepare.sh`. A launch plays one of them, and its numbers go into no word about the other.

**What is expected,** seconds a generation in blocks of twelve:

| | a quiet machine | players that end slowly, as in the line's third link |
| --- | --- | --- |
| today | 253 [measured, the median of 184 generations] | 400 [measured, of 25] |
| the smaller set | 238 to 243 [calculated] | 354 to 369 [calculated for the ends, guessed for the loading] |
| the whole set, if the trainer works beside play | 188 to 200 [calculated from one measured pair of cells; that it works is a guess] | 291 to 304 [guessed] |
| the whole set, if it stands still as in the first launch | 224 to 232 [calculated from one measured generation] | about 340 [guessed] |

So the whole set should save 17 to 22% over the smaller one in the good case, and 3 to 7% in the bad one.

**The test times a set as a whole and none of its parts.** The reading prints beside each generation what can be seen of them: how long the players took to end and how long the job waited for that, how long the trainer took to be made,
and when the next players moved first.

Both links go on from the end of the line's third link, generation 1215, on copies. The line writes nothing for this and reads nothing of it. Every job, check, seal, start and stop is the program's own
([source](source/2026-12-26-beside-play-whole-set/besideplay.py.txt)). The parent has no reading of its own at that end, so the two links go on in the line's chain, as its fourth link does.

## Before the pairs: does the new program play the same games?

Three checks, and each can only stop the test:

1. **The known games, six minutes of the card, or up to eighteen** ([source](source/2026-12-26-beside-play-whole-set/known.py.txt)). Generation 533 is collected once more at the new pin, by players without helpers, sealed while they end, with programs that are compiled
   anew and then copied. Its content has to have the digest that this generation has always had with the compiled net (`0baa086c2a0444e8…`, 74,258 rows; so at three pins [measured]). `launch.sh` refuses without the answer SAME at its own pin.
   **Other games mean another program only after three makings.** A stopwatch in torch decides a part of the choices when programs are made. In the [card-sharing test](2026-12-24-share-card.md) 4 of 14 makings had at least one unusual choice, and one of
   these gave other games [measured]. So after other games the programs are made anew and the generation is played again, by the same command. Three such makings of a good program in a row would be a chance of 2 in 100 even if every
   unusual choice gave other games [calculated]. SAME is an answer at once.
   Every making that gave other games is kept in the test's folder, and the check before a launch names it.
2. **The line's own generation 1216.** Today's setting plays it with the programs of the line's fourth link, from the same net. Its games have to be those that the line sealed, byte for byte.
3. **The same generation in the new setting.** It is played by the same net there, so its games and rows have to be the same too. This generation begins its block, so nobody has loaded ahead or begun early for it. **It shows on the card
   that the seal beside the ends and players without helpers change no game, and no more than that.** That loading ahead changes none was shown on the card by [run LA](2026-12-25-players-load-ahead.md). The games of players that
   began early have been compared on the processor only. The rows are compared between the two settings and not with the line's.

Later generations are compared in the same way where the same net plays them in both settings. **With the smaller set every generation is due to the same net in both settings.** So if another net plays one of them, one setting has learned something
else, and the word is NOT THE SAME DATA. The one exception: today's setting itself has parted from the line's own games by that generation. Then the card did not repeat a training, and the reading says so.

## The steps

1. The identity check of the new setting's link, then that of today's. They come first, so that both are out of the way and tell how fast the machine is.
2. **Pairs of short cells: new, today, new, today, new, today,** and a fourth pair if it fits into the time. A new cell is one block of three generations, today's is two generations.

**The first generation of every cell is left out, in both settings,** because a supervisor has just started then, and what is slow only after a start would count for one side.

## What is compared

- **A cycle** of the new setting: from the seal of one generation to the seal of the next. That is what every generation of a block adds, but the first. A new cell gives two of them. With the set on a collect is sealed before its
  players have ended; that shifts both seals alike.
- **A generation of today's:** the second of its cell, from check to check, as the line lives through it.
- **A pair:** the mean cycle of a new cell, divided by the mean of its neighbours: today's cell after it and the one before. So a load that rises or falls steadily drops out. Only the first pair has one neighbour.
  Its counted generation of today's comes about 12 minutes after its new cycles, so a load that rises counts for the new setting: with 5 to 15% in each pair's time and no other scatter the whole set passes from a true ratio of 1.089 to 1.098 on, and with a load that falls by 5% only from 1.111 to 1.119 [calculated].
  **The smaller set is moved more by it, because it saves less.** Without any other scatter it passes from a true ratio of 1.028 to 1.030 on with a rise of 5%, from 1.017 to 1.020 with 10%, from 1.005 to 1.011 with 15%, and only from 1.051 to 1.053 with a fall of 5% [calculated].
  Over the line's own quiet hours a set that saves nothing passes in about 5% of the tests without a drift, in 8 to 11% with a rise of 5% in each pair's time, and in 18 to 21% with one of 10% [calculated].
  So the word is read beside the times of today's cells, which the reading prints one by one.
- **The ratio** is that of a block of twelve, the length that a line would use: `12 / (1 + 11 q)`, with `q` the pair's quotient. The first generation of a block has no early play and takes what it takes today.

**The deciding number** is the ratio of the mean logarithm of `q` over the whole pairs that are not left out, with bounds by how the pairs scatter (Student's t, as for eight of ten; they hold the truth in about seven of ten tests, because
two neighbouring pairs share a cell). One command prints all of it and the word: `besideplay.py read --out <launch>`.

**For the whole set the mark is 1.10,** as in the tests before, **and the lower bound has to reach a level that the test works out from its own cells of today's setting:** what the same set would give in these hours without the older net,
divided by 0.98 for that net's calculated price, and never less than 1.09.

- **Why it is worked out:** the overlap hides the players' ends, with the older net or without it. So the longer they take, the more of a ratio is not the older net's. A generation of today's hides the seconds from its last game to the last player's
  end, but no more than the job's work between that end and the making of the trainer.
- **How:** loading ahead gives 1.062 in blocks of twelve [calculated from the 1.044 for a generation that run LA measured, between 1.030 and 1.058, and from the line's own slower starts]. The hidden share of a generation, the mean over
  the pairs, comes on top. The width of LA's interval is not in the level.

| hidden in each generation | the set without the older net | what the lower bound has to reach |
| --- | --- | --- |
| 1.8 s of 253 (quiet) | 1.069 | 1.091 |
| 3.9 s | 1.078 | 1.10 |
| 9 s | 1.10 | 1.12 |
| 20 s | 1.15 | 1.17 |

All of this table is calculated. When the ends are slow, the level is the bar and no longer the mark.

**The older net's price of 2% of the growth is only calculated. Nobody has measured in games what it costs,** and this test does not measure it either: it times generations and plays no net against another. **So the reading prints up to which price the
older net pays,** by the ratio and by its lower bound, against the same set without it. In a quiet hour a ratio of 1.10 pays only while that net costs less than 2.8% of the growth, and one of 1.09 below 1.9% [calculated]. If the set gives no more than it would without that net, the reading says "at no price".

**A pass also asks that early play took place** in more than half of the generations that could begin early, of the pairs that count. Otherwise the word is NOT DECIDED, because what was saved does not come from it. A pass says in how many it did.

**That `trainer_first` acted is checked, too:** in each generation that began early, the first move has to come after the first update of the generation before, by the stamps in both logs. One that does not, or a stamp that is missing, makes the launch UNREAD.

**For the smaller set the mark is 1.04, and the lower bound has to reach 1.00.** It changes no game, so there is no price in strength. The test and the change of the line are paid from 1.034 on [calculated, [below](#what-a-saving-would-pay)].
It has no early play; what has to have taken place in more than half of the generations is loading ahead.

**A pass of the smaller set is NOT DECIDED if today's cells grew slower by more than 6% from pair to pair,** by the first and the last of them. The reading prints that trend for both sets. The limit was chosen before any launch, from the line's own quiet hours
[calculated, the share of tests that pass with three pairs, and with four]:

| | no limit | not more than 6% slower | not more than 6% slower or faster |
| --- | --- | --- | --- |
| saves nothing, no drift | 5%, 4% | 5%, 4% | 4%, 4% |
| saves nothing, a rise of 5% | 11%, 8% | 9%, 7% | 9%, 7% |
| saves nothing, a rise of 10% | 20%, 18% | 2%, 3% | 2%, 3% |
| saves nothing, a rise of 15% | 28%, 27% | 1%, 0% | 1%, 0% |
| a true 1.055, no drift | 59%, 69% | 58%, 68% | 53%, 67% |
| a true 1.055, a rise of 5% | 74%, 81% | 50%, 62% | 49%, 62% |
| a true 1.055, a fall of 5% | 42%, 52% | 42%, 52% | 20%, 30% |

So a rise of 10% is caught, and where nothing drifts that costs next to no honest pass. A rise of 5% is not told from chance: without any drift the trend itself scatters by 4% from pair to pair with three pairs. **A load that falls ends no pass,** because it only makes one harder; it is printed.
A false pass here costs a change of the line, a quarter of an hour, and no strength.

| word | when | what follows |
| --- | --- | --- |
| **NOT THE SAME DATA** | another net played a generation than was due; or a generation that the same net played in both settings, 1216 at the least, has other games or rows in one than in the other; or, with the smaller set, another net plays a generation in one than in the other, unless today's setting has parted from the line's games by then; or 1216 has other games in today's setting than the line sealed; or early play was thrown away because the plan at the turn was another one | no line uses the set until the difference is explained here |
| **UNREAD** | fewer than three pairs are whole; the launch was stopped, but for the case below; a job failed; another job was on the card, by name; early play was lost for a reason that is not named below; players began early before the trainer's first update; today's logs do not say how long the players took to end | all of it again, in new folders. First read why |
| **DOES NOT FIT** | in at least two pairs the card held more than 24 GiB in two readings in a row during one job of the new setting, or players were not begun early for want of memory | nobody loads or plays ahead in the line until the memory is measured anew |
| **THE WHOLE SET** | the ratio is at least 1.10, its lower bound reaches the level, and early play took place in more than half of the generations that could | [one new line](#after-a-pass-one-new-line) takes all of it at the next change of link |
| **NOT WITH THE OLDER NET** | the upper bound is below 1.10, or below the level where that is higher | `older_net` and `trainer_first` stay off and the line goes on as it is. The rest of the set was not timed by itself; whether it is worth a line is a decision of its own |
| **NOT DECIDED** | anything else | the line goes on as it is, and this closes nothing. A repeat counts by itself |

The first row that holds decides. **For the smaller set** read "loaded ahead" for "begun early". Its two words are **WITHOUT THE OLDER NET** (the ratio is at least 1.04, its lower bound at least 1.00, most crews loaded ahead, and today's cells grew slower by at most 6% from pair to pair: one new line takes the
smaller set) and **NOT WORTH A CHANGE** (the upper bound is below 1.04: the line goes on as it is).

Four things are said beforehand:

- **Early play that is lost through a late answer of the card, a gate that names nobody, or a bare `nvidia-smi` is no failure.** Its time counts and it is named. **The same holds when the trainer beside it made its first update too late,**
  so that the players waited for their turn: that is how `trainer_first` works, and the time that it costs belongs to the set. If the word is then NOT WITH THE OLDER NET, it closes nothing. A pass names it, too.
- **Memory in other jobs' hands is no word about the setting.** When early play is refused because the machine's memory is short while others hold more than 10 GiB of it, that pair is left out: it has no quotient, and neither its full card
  nor its lost play counts for DOES NOT FIT. What others held is looked up when the program looks for room: when the players of the generation before have ended, which with the overlap is after its seal. The first two rows still hold for it, and its cell of today's stays the neighbour of the next pair. With fewer than three others the word is UNREAD.
- **One full pair is no word either,** nor is a single reading, or one between two jobs. A full pair is named, and a second one would decide. A pair that was broken off counts here with what is known of it.
- **A fourth pair that is broken off does not spoil three whole ones,** if the limit of 100 minutes or the owner's `play.sh` ended the launch. Any other stop is UNREAD.

## How sure

From the line's own generations, 2026-12-24 to 12-26: cut into cells in this order, with two settings that are really the same, and with the true ratio then laid over them [calculated from measured times]. The windows overlap, so the shares
are rough. **Quiet** are the windows whose median generation took at most 285 s; the line's fastest link had 246. Each cell of the table: THE WHOLE SET / NOT WITH THE OLDER NET / NOT DECIDED.

The level is worked out in every window from its own ends; its median is 1.091, in the slower ones 1.092.

| the whole set | standard deviation of the ratio | true ratio 1.00 | 1.07 | 1.10 | 1.13 | 1.16 | 1.20 | 1.25 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 pairs, quiet (238 windows) | 0.03 | 0 / 98 / 2% | 3 / 48 / 49% | 24 / 20 / 55% | 61 / 2 / 37% | 86 / 0 / 14% | 96 / 0 / 4% | 99 / 0 / 1% |
| 3 pairs, quiet (253) | 0.035 | 0 / 94 / 6% | 2 / 46 / 52% | 21 / 18 / 60% | 49 / 3 / 49% | 77 / 0 / 23% | 93 / 0 / 7% | 97 / 0 / 3% |
| 4 pairs, slower (117) | 0.04 | 0 / 81 / 19% | 0 / 31 / 69% | 7 / 9 / 85% | 34 / 1 / 65% | 66 / 0 / 34% | 78 / 0 / 22% | 95 / 0 / 5% |
| 3 pairs, slower (132) | 0.045 | 0 / 66 / 34% | 2 / 23 / 74% | 8 / 11 / 82% | 23 / 2 / 76% | 48 / 0 / 52% | 66 / 0 / 34% | 84 / 0 / 16% |

| the smaller set: WITHOUT THE OLDER NET / NOT WORTH A CHANGE / NOT DECIDED | true ratio 1.00 | 1.02 | 1.04 | 1.055 | 1.07 | 1.10 |
| --- | --- | --- | --- | --- | --- | --- |
| 4 pairs, quiet | 4 / 68 / 28% | 20 / 40 / 40% | 45 / 20 / 35% | 68 / 5 / 26% | 83 / 2 / 15% | 95 / 0 / 5% |
| 3 pairs, quiet | 5 / 57 / 38% | 21 / 38 / 40% | 40 / 18 / 42% | 58 / 6 / 37% | 74 / 3 / 23% | 89 / 0 / 11% |

**Hours with ends of 20 s, as in the line's third link, are hardly covered:** only 8 of the 117 and 13 of the 132 slower windows have such ends, and they overlap.

**The ends scatter too, and with them the whole set's level.** It rests on three or four generations of today's. In made-up hours in which ends are slow now and then, that turned up to 16% of the words, in both directions [calculated by the review]. So the
reading prints the ends of every generation, and a word whose level rests on one slow end has to be read with that beside it.

**What the ratios of the [table above](#which-of-the-two-sets-is-played) are** [calculated]: the whole set gives 1.27 to 1.35 on a quiet machine if the trainer works beside play, and 1.09 to 1.13 if it stands still. In that case the word can be any of the
three. The smaller set gives 1.04 to 1.07.

## What a saving would pay

After the end of the line's fourth link, generation 1335, there are 840 generations left to A-2175. On a quiet machine they take 61 hours today, at the 261 s of the line's second link [calculated].

| ratio | saved to A-2175 | after 2% more generations for the older net (that price is calculated, not measured) |
| --- | --- | --- |
| 1.02 | 1.2 h | nothing |
| 1.034 | 2.0 h | 0.8 h |
| **1.04, the smaller set's mark** | 2.3 h | it has no older net |
| 1.055 | 3.2 h | 2.0 h |
| **1.10, the whole set's mark** | 5.5 h | 4.4 h |
| 1.16 | 8.4 h | 7.3 h |
| 1.20 | 10.1 h | 9.1 h |
| 1.27 | 12.9 h | 12.0 h |

- **The change of the line itself costs about a quarter of an hour of the card:** less than eight minutes without a generation, as at the last change of table [measured], and six for the known games if the pin is not this test's.
- **This test costs about 1.75 hours of the card.** So the two together are paid from a ratio of about 1.055 on with the older net, and from 1.034 on without it. The whole set's mark is higher because the older net's price is only calculated, and
  because the smaller set would give most of 1.07 with the recipe unchanged.
- **If the slow hours of 2026-12-26 come back** the ends of the players are worth more: 688 s of the line's second link could have been hidden, and 354 s of the first 17 generations of its third [calculated from its logs].

## Before a start, and when it stops

**A launch begins only if,** for one minute before it, other jobs use at most **6 processors** in the mean, and **82 GiB** of the machine's memory are free (a crew takes up to 30, and the program wants 51 beside it before it starts players
early). A job on the card, a HOLD, a changed file, a parent whose files are gone, or known games that were not played or were others stand in its way too. Before the two links are claimed **140 GiB of the disk have to be free:** each claim wants 120, and the first one's copy takes about 17.

**The driver works out all the time when three pairs would be whole:** the seconds that each step takes on a quiet machine, times how much slower the last two steps were, or the present one, if it is slower already. **When that lies beyond
the limit, it stops at once.** So with the whole set the machine may be a third slower than a quiet one for three pairs, and a twentieth for four. In the evening of 2026-12-26 the line took 1.6 times its quiet time: there this test would have stopped by itself.

It ends early for these other reasons only: another job on the card, by name; four refusals of one job for another reason than a late answer; a supervisor that ends by itself; the owner's `play.sh` or the end of the gap; a HOLD in
the test's folder; a signal; 100 minutes. Then the run is paused, which ends its players at once. After any break everything begins anew.

**The instrument** reads the card in its own process by the driver's library, every five seconds, in both settings alike. No reading ends anything. Every five seconds it also writes down the processors in use by the test and by everybody else,
the memory in the others' hands, the disk, and for which share of the time some process waited. Each pair carries the processors that others used: up to 6 it is called quiet, above that loaded, and both kinds are printed apart too.

## When, and how long

**From the first sealed generation of the line's fourth link until that link is sealed and verified,** in a gap between two generations. Before that there are no programs and no games to compare with; after it the line's packer deletes files of
the parent that every start reads. The check before a launch looks for each of them. On a quiet machine that window is about nine hours long [calculated].

**It really opens only when the line's packer has thinned the links before.** Just after generation 1216 about 123 GiB of the disk will be free [calculated], and 140 are wanted. The copies take about 33 GiB at first and 45 after four pairs [calculated].
**They have to be gone before the fourth link ends,** because the line's next claim needs that room.

**No command names a folder of the line's links.** The line's program finds its own processes by their command lines, so one that named a link would hold up a resume of the line. `parent.sh` finds the third and the fourth link by itself.

| step | card | without the card |
| --- | --- | --- |
| the parent is named and the programs copied; two claims and copies, 33 GiB | | about 12 min |
| the line comes to the end of its generation | up to 5 min, it plays | |
| the known games | 6 min [measured], 18 at most | |
| **the test: three pairs, or four** | **74 or 95 min** [calculated], with the smaller set 77 or 99; 100 at most | |
| the word; the copies are deleted; the line goes on | 3 min, idle | |
| **together, on a quiet machine** | **about 83 or 104 min** | |

**With the smaller set expect three pairs:** four take 99 of the 100 minutes, so they fit only if nothing is slower than calculated. At a true ratio of 1.055 three pairs pass in 58% of the tests [calculated].

## After a pass: one new line

**After WITHOUT THE OLDER NET** the same steps lead to an `LQ` with the smaller set. Its recipe is LO's, so what is said below about the older net does not hold for it.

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

In every test run, on the processor. Two tiny links with the settings of both tables are claimed, driven through two pairs by the program's own command, and read; the overlap and the wait for the trainer are on in one of them, the compiled net is not. The same is done with the smaller set.
The known games are rehearsed with a tiny compiled net: programs made anew, copied, played from the copy without helpers and sealed while the players end, with the content of a collect that was made the usual way (since 2026-12-27 both with one thread, [why](2026-12-27-rl-long-line-whole-set.md#a-test-that-failed-and-why)). A launch without that answer, with other
programs than the line's link has, or from another parent is refused. Each of the two sets differs from today's table in the set and in nothing else, and go on from the line's third link by the program's own rule.

`parent.sh`'s search and the claim's own checks accepted all three tables on the line's real second link, which stood in for the third while that one was still being made (2026-12-26) [tried].

## Recovery

Nothing to recover: the line's folders are only read. The set is off in every table of the line.

## What this does not show

- **Nothing about strength.** That the older net costs about 2% of the growth is only calculated and was never measured in games. The first that can show it is the line itself with the set on, by its readings against its past growth, and only roughly:
  one reading has an interval of about 21 Elo to either side, and 2% of the growth between two readings is about 1 to 3 Elo.
- **Not what each part of the set saves.** What the whole set would give without the older net is calculated in the reading, not measured: from what loading ahead gave in run LA, in a quiet hour, and from the ends in these cells.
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

## The reading

**THE WHOLE SET, by the rule above.** Run 1 went from 11:41 to 13:21 on 2026-12-27, in a gap of the line, with the whole set (`SET=BW`). The known games came before it, from 11:28 to 11:38. All of this section is measured where nothing else is said.

| pair | a cycle of the new setting | a generation of today's, the mean of the neighbours | ratio in blocks of 12 | processors used by others |
| --- | --- | --- | --- | --- |
| 1 | 206.9 s | 240.2 s | 1.145 | 3.8 |
| 2 | 203.9 s | 244.4 s | 1.179 | 3.7 |
| 3 | 205.6 s | 247.3 s | 1.183 | 3.6 |
| 4 | 214.8 s | 247.6 s | 1.138 | 3.8 |
| **together** | | | **1.161 [1.143, 1.180]** | all four are quiet |

| what the rule asks | read |
| --- | --- |
| a ratio of at least 1.10 | 1.161 |
| a lower bound that reaches the level, worked out from these cells | 1.143, and the level is 1.098 |
| early play in more than half of the generations that could | in 8 of 8 |
| no first move before the first update of the trainer beside it | the first moves came 3.6 to 5.8 s after it |
| at least three whole pairs, no failed job, no other job on the card | four; none; none |
| the same net plays the same games and rows in both settings | generation 1216, the one that both settings played with the same net |
| today's setting plays the line's own games in generation 1216 | in all eight generations, 1216 to 1223 |

- **The known games: the first making of the programs gave other games, the second gave the same.** The rule allows three makings, so the answer is SAME (digest `0baa086c2a0444e8…`, 74,258 rows). The first making is kept in the test's folder. The two settings
  themselves ran with the programs of the line's fourth link, and there the games were the line's own.
- **Today's cells** took 240.2, 248.6, 246.0 and 249.1 s: 1.2% slower from pair to pair. The whole set has no limit for that, and it is far from the 10% that could make a pass by itself.
- **The ends of today's players** took 1.6 to 5.3 s, so the level does not rest on one slow end. Without the older net the set would have given 1.076 [calculated: 1.062 for loading ahead, and 3.3 s of ends that the overlap hides].
- **Memory:** the card held at most 14.0 GiB in the new setting and 8.6 in today's; the limit was 24. The machine always had 63 GiB or more free.

**The card's readings.** 753 were taken, one about every five seconds. **94 of them took 5 s or more, the slowest 98 s.** For 37 to 53% of a cell's time the card owed an answer that came late, in both settings. No answer came too late for the program: nothing was
stopped or lost by it. Why the driver answers so late is still not known.

### What to expect from the line: about 1.12

**This part was calculated after the reading and is no part of the word.** The rule takes the mean of the two cycles of a cell. They are not alike:

| | first cycle | second cycle |
| --- | --- | --- |
| cells 1 to 4 | 197, 193, 195, 208 s | 217, 215, 216, 222 s |
| the first update of the trainer after the seal of its own generation | 20 to 21 s | 42 to 47 s |

The next crew waits for that first update, so the later it comes, the longer the cycle. The first generation of a block has read the older rows while it played. One that began early reads them only at its turn, and its trainer is later. **A block of twelve has one first
cycle and ten later ones.** If those are all like the second one, the ratio in blocks of twelve is **1.124 [1.110, 1.137]** [calculated; that the later ones are like the second is likely and not measured]. The word would be the same: that is above the mark and above the level.

| | by the rule, 1.161 | with ten later cycles, 1.124 |
| --- | --- | --- |
| saved over 840 generations at 261 s [calculated] | 8.4 h | 6.7 h |
| the same after 2% more generations for the older net [calculated] | 7.4 h | 5.6 h |
| the older net pays while it costs less than [calculated] | 7.3% of the growth, by the lower bound 5.8% | 4.2% of the growth, by the lower bound 3.1% |

**The mistake is in the rule: the mean of a cell's two cycles gives the first one half of the weight, and in a block of twelve it has one eleventh.** It was not seen before the launch. The first block of twelve in the line shows the later cycles for the first time.

### The probe, played just before

The probe that [chooses the set](#which-of-the-two-sets-is-played) ran on the card on 2026-12-27 from 11:15. Its word is **THE TRAINER MUST COME FIRST.** Six players computed all the time. **Of six trainers that were made beside them each one waited, for 180 to 306 s, until the probe ended:**
four without a query to the card, two with one. The one that was made with nobody beside it waited 1.4 s at most. The one that stood in place before the players came made 660 learn steps beside them, half of them within 0.17 s, the longest in 0.69 s. So `trainer_first` is needed,
and it is enough for this, and the whole set was played.

### What the reading does not show

What [stands above](#what-this-does-not-show) still holds. Nothing here is about strength, the older net's price of 2% is still only calculated, and an hour and a half on one quiet day says nothing about the slow hours.

**Sources:** `run.log` has the sha256 `179c0acbfe02b20249b3b0705cf0f0049ff0ebe8dc70b91ca6d8258eb92e6f16`, `decision.json` `4d085387e80fd3d0d8f1d89d754e88547df4c349647d6b51f9cc7a590c8a9534`, the probe's word `d549dce47d6a2ec7012b9f109bb2ce9a39a0d6a058627f49dd4458b1ff314240`.
The program was `ac163f015`. The two links were deleted after the reading; their records, logs, statistics and manifests are kept.
