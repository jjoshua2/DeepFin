# The learner beside play, with one open request

**DESIGN, NOTHING BUILT (2026-12-26).** It is the program that the word LEARNER BESIDE PLAY of the [card-sharing test](2026-12-24-share-card.md) would call for. That test has no word yet.
The [design of the second lane](2026-12-24-generations-in-blocks.md#the-second-lane-a-design-not-built) asks for a supervisor with two open requests. This setting does not need one.
The job that is [started ahead](2026-12-25-players-load-ahead.md) today loads its players and waits. Here its players also play before its turn, and it seals nothing before its turn.

## What plays when

| time after the seal of collect g, about | job g, the one that was asked for | job g + 1, started ahead |
| --- | --- | --- |
| 0 s | checks its collect, then learns | starts, loads its players |
| 25 s | learns | its players play, with the net of g − 1 |
| 115 to 120 s | the learn step ends; receipt; the supervisor's check | play goes on |
| 125 to 135 s | over | **its turn:** the supervisor asks for it, it makes all the checks of a job's start, among them the parent's nets, and reads the older rows |
| 180 to 190 s | | the play ends, its collect is sealed, job g + 2 is started ahead |

The learn step beside a crew ended 114 and 117 s after the crew's start, and the play 185 and 179 s after it (half 0, cells `L0` and `L1`) [measured]. The checks before and after are the line's medians.
So the turn comes some 45 s before the play ends [calculated], and the order costs no waiting. The seconds a generation are those of the test's setting: 207 in half 0, against 253 for today's order.

## Which net, which rows

- **Generation g is played by the average of generation max(g − 2, b)**, where b is the last one before the link. This always holds in such a run: also for the first job of a block, after a stop, and for a
  generation whose early play was lost. So the net never depends on what happened to the machine.
- **That net is sealed and checked when it is used.** The supervisor asks for job g only after its check of g − 1, and only then can job g + 1 be started ahead.
- **The learn step is unchanged.** Phase g starts from the raw net, the optimizer and the average of g − 1, and shows the rows of g − 1 and g.
- **The opening cursor, the repeat sketch and the openings seen come from the sealed collect of g**, which is there before job g + 1 starts. Nothing has to be worked out in advance.
- **Price:** the rows are one net older when they are learned, about 2% of the growth [calculated in the study, not measured]. It changes the recipe, so the table has to say it, and so does the record of the first link.

## What is sealed in which order

Collect g, learn step g, receipt g, the supervisor's record and check of g, **then** the turn of g + 1, collect g + 1, and so on: today's order. Before its turn job g + 1 writes only its players' unsealed files in
its own folder. At its turn it draws the openings again from the sealed files and compares its whole plan (openings, seeds, settings, net) with what its players were given. Any difference is refused.

## A break or a stop

| when | what follows |
| --- | --- |
| a player or job g + 1 is lost before its turn | the rest of it is ended. In its turn it plays from the start, with the same net |
| the same after its turn | as today: a counted failure, and a resume plays g + 1 again |
| job g fails or is rejected, or the supervisor refuses g | the block ends and job g + 1 with it. A resume plays both again; a refusal is final, as today |
| the conductor or the supervisor is lost | both jobs end, as the waiting one does today. If g had its receipt it is sealed from its output |
| HOLD (a gap; `play.sh soon`) before the turn of g + 1 | g comes to its end, g + 1 is ended at once: up to about 130 s of its work are lost |
| HOLD after the turn of g + 1 | g + 1 comes to its end and nothing is started ahead of its turn |
| PAUSE (`play.sh`) | the whole process group is stopped, both jobs with it |

**Early play is never continued.** Unfinished play that is found is moved aside whole, never deleted, once all processes that could still write there have ended. One place does this: the conductor, before it starts
a job. The replay uses the same net, cursor, seeds and compiled programs, so it gives the same games and rows.

## Memory on the card

A crew and the learn step together read 13.8 to 14.2 GiB in `L0` and `L1`, the idle card included, and a crew alone 9.0 [measured]. The claim of `players_ahead` already charges players at play beside a learn step, and the
conductor's look at a turn already allows for them: 6,384 MiB above the idle ceiling, where 6,140 were read. Two crews never meet.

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

## What has to be built

- **The table:** a new flag in `block`, refused without `players_ahead`. Left out, no digest changes.
- **The net:** one function that names the net of a generation, used by the job, the audit, the supervisor and the recount.
- **The job:** its crew gets its part before the turn, and the job watches it while it waits. `collect_generation` takes a crew that plays already. Its clock starts with the play.
- **The conductor and the supervisor:** the leftovers as above. The supervisor accepts a folder before a job's turn only if nothing in it is sealed.
- **The log** says how long the crew had played before its turn, or why it had not, and the supervisor compares that with the sealed collect.

**Planted faults that a test must see:** the net of g − 1 or g − 3; that rule left out for the first job of a block or after a resume; a seal before the turn; the comparison of the plans left out; early play continued; a
player that still writes when the replay begins; a folder with a sealed collect accepted; the flag without effect.

**Rehearsal** on the processor with the tiny net and the real processes: the same line with single jobs and the older net, in blocks undisturbed, and broken off at every stage above. All must give the same nets and rows.

## Not checked

- Nothing of this is built or has run. What it rests on was read in the code, except the numbers marked as measured, which come from one half of one launch.
- Whether a crew can hang beside a learn step for hours on end. As today, a player that hangs is waited for without a limit.
