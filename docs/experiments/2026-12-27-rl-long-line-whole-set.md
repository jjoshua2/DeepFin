# 2026-12-27 · LQ · The long line goes on from A-1335 with everything that shortens a generation

**[Ran from 2026-12-27 to 2026-12-28](#the-start), A-1336 to A-1695.** [`LS`](2026-12-28-rl-long-line-job-stays.md) goes on from there and changes no game. **[The reading at A-1455](#the-reading-at-a-1455) let the line go on:** +67.3 Elo [46.9, 87.8] at 256 searches, across this change of the recipe.

**LQ changes the recipe: every generation is played by an older net.** Until now generation g was played by the net of g − 1. In LQ it is played by the net of g − 2, because its players begin while the net of g − 1 is still trained.
What that costs is **about 2% of the growth. That number is calculated and not measured,** and [no reading here can measure it](#what-lq-does-not-show).

**What this is about.** The scratch main line runs as [LO](2026-12-24-rl-long-line-newer-pin.md). [A test on the card](2026-12-26-beside-play-whole-set.md#the-reading) switched on together everything that shortens a generation, and its word is THE WHOLE SET. By that test's record one new
line then takes all of it at a change of link. LQ is that line.

- **New is the set, and nothing else:** [five settings](#the-set), in blocks of twelve generations.
- **Everything else is LO's:** the seeds, the searches, the openings, the window, the training, the net, the six players, the compiled forward, both readings with their limits, the opponents, the nine days, and all rules on [links](2026-12-23-rl-scratch-long-line.md#links),
  [stops](2026-12-23-rl-scratch-long-line.md#live-proofs-and-stops), [pauses](2026-12-23-rl-scratch-long-line.md#pauses-refusals-and-failures) and [disk](2026-12-23-rl-scratch-long-line.md#disk), with the notes and amendments that stand in LL's, LM's and LO's records when LQ is claimed.

| | LO | LQ |
|---|---|---|
| Starts from | A-855 | **A-1335,** the last generation of LO's link 4 |
| Links | 11 of 120 generations | 7 of 120, so both end at A-2175 |
| The net that plays generation g | g − 1 | **g − 2,** and in the first two generations of a link the last one of the link before |
| Day four: 1,452–1,455 minus 972–975, goes on from +30 at 256 | after link 5 | **after link 1** |
| The closing reading: 2,172–2,175 minus 1,452–1,455, [+30 again](2026-12-24-rl-long-line-after-2175.md) | after link 11 | after link 7 |
| Everything else | | the same |

**The permit of the line says 7 links; the table says 8.** The code asks every table for room for both readings, four links each, also when the line has held the first one already. Only the permit ends the line at A-2175.

**If LQ is not ready when A-1335 is sealed, nothing waits.** LO's link 5 starts by itself at LO's pin, and the reading at A-1455 is LO's. LQ then starts from A-1455, by a dated amendment of `parent.kind` (`LO-05`), with 6 links in its permit.

**LO ends without a closing reading** when LQ goes on, as LL and LM did, because LQ takes over its chain and its readings.

## The set

| Setting | What it does | Another game? |
|---|---|---|
| `block`: 12 generations, `players_ahead` | Twelve generations share one pass of the GPU gate, and the next players [load while the trainer works](2026-12-25-players-load-ahead.md) | no |
| `older_net` | They also [begin to play then](2026-12-26-learner-beside-play.md), with the net of the generation before the last | **yes, this is the change of the recipe** |
| `trainer_first` | They begin when the trainer has made its first update. Without that a new trainer [can stand still beside players for minutes](2026-12-26-beside-play-whole-set.md#the-probe-played-just-before) | no |
| `seal_beside_ends` | The collect is [sealed while its players still end](2026-12-26-seal-beside-the-players-ends.md) | no |
| `forward_helpers: false` | The players have none of [torch's compile helpers](2026-12-26-players-without-compile-helpers.md) | no |

"No" means: the same net with the same seed plays the same games. That is shown on the card for one generation of the line (1216) and on the processor for whole tiny lines. LQ's games are other ones than LO's would have been, because another net plays them.

## Hypothesis, control and yardstick

**Hypothesis:** the line makes its generations about 1.12 times as fast, and each brings nearly as much strength as before.

**The control for the time** is LO's own setting in the test's cells: 246 s a generation. **There is no control for the strength.** A line without the set beside this one would cost days of the card.

### The time

| | seconds |
|---|---|
| A generation in LO's setting [measured in the test, mean of four] | 246 |
| The first cycle of a block, seal to seal [measured, mean of four] | 198 |
| Every later cycle [measured only as the second one, mean of four] | 217 |
| **A generation in a block of twelve** [calculated] | **about 218** |
| A block of twelve [calculated] | about 44 minutes |
| A link of 120, without its claim and its first programs [calculated] | about 7.3 hours, in place of 8.2 |

**The first block is looked at by a person,** once it is over, about 45 minutes after the first generation begins:

1. Every generation but the block's first began early, and none says why not (`not_early` is empty).
2. The audit names the net of g − 2 for each generation from the third on, and LO's last net for the first two.
3. The later cycles, the third to the eleventh, are near 217 s. **If their median is above 235 s the set saves less than about 5%** [calculated], and the reason is looked for in the logs. Nothing is stopped for that.
4. **The trainer came first:** the first move of each generation that began early lies after the first update of the trainer beside it. In the test it came 3.6 to 5.8 s after it, in 8 of 8 [measured]. Both stamps are in the jobs' logs (`collect_first_move`, `first_update`).
   Every other part of the set is audited by the line itself. For `trainer_first` there is only this look.

**`scripts/line_pace.py` cannot compare LO with LQ.** It counts a generation as quiet when an update of its trainer took at most 140 ms. Beside players it took 261 to 547 ms in the test, and 127 to 141 without them [measured]. So it would find no quiet generation in LQ.

**The rule for the link:** the older net costs strength in every generation, but it saves time only in those that begin early. **If in link 1 fewer than half of the generations that could begin early did,** the line [goes back](#the-way-back) at the next change of link. Without a
pause 110 of the 120 can. The supervisor's log and the receipts give the count and the reasons.

### The strength

**The deciding yardstick is LO's reading at A-1455, unchanged:** the nets 1,452–1,455 minus 972–975 at 256 searches, both against the same Stockfish on the same openings. **At +30 Elo or more the line goes on, below it ends.** The command is [LL's](2026-12-23-rl-scratch-long-line.md#commands), with
LQ's link 1 as `R`:

```bash
python scripts/run_reading.py decide --run R --bank B --out O --end-sha256 E --decision-out O/decision.json
```

- **It is due when LQ's link 1 is sealed.** The newer four nets are LQ's, the older four are LO's, from its link 1. The program finds both by the links of the chain.
- **It compares across the change.** Of the 480 generations between the two groups of nets 360 were LO's and 120 are LQ's. So LQ's nets compare with the line's earlier ones only across the change of the recipe, and every sentence about this reading has to say so.
- **The games of 972–975 are taken from the reading at A-975** if the pilot chooses the same opponent, as LO's record has it. They were played at LO's pin. So [nothing in the yardstick may differ between the two pins](#before-the-first-claim).
- **A reading below +30 is judged by [LP's record](2026-12-24-rl-long-line-after-2175.md), as it would be for LO.** It is no finding against the older net: at 2% that net would have cost less than 1 Elo by then [calculated].

The closing reading at A-2175 has the older net in all of its 720 generations.

## What LQ does not show

- **Not what the older net costs.** 2% of the growth between two readings is 1 to 3 Elo, and one reading has an interval of about 21 Elo to either side. A price of 2% is lost in that. Only a large one would show, and then the reading could not say that it is this one.
- **Not what each setting saves.** The set was timed as a whole, and the line uses it as a whole.
- **Not the ratio of the times by itself.** LO's and LQ's generations do not run beside the same other jobs. The test is the measurement for that.

**When the older net pays:** as long as it costs less than about 4% of the growth, by the lower bound 3% [calculated from the test, with ten later cycles in a block]. The test's own rule gave 7% and 6%.

## Before the first claim

LO's record says what [a later pin](2026-12-24-rl-long-line-newer-pin.md#later-pins) has to prove. The same is asked here of everything but the set.

| Check | Where | Passed when |
|---|---|---|
| Two small generations at LO's pin and at the new one, with the older net off | CPU | equal games, rows, nets, averages and optimizers |
| The list of what differs between the two pins in all that the job, the supervisor, the audit, the readings and the match program run | read by somebody who wrote none of it | nothing in it changes a game, a row, the training or the yardstick, but for the set |
| The compiled forward plays its known games, by players without helpers whose collect is sealed beside their ends | the card, in the hold after A-1335: six minutes, and up to 18 | the content of generation 533 has the known digest, at the first, second or third making of the programs |
| Today's forward plays its known games | the claim's identity collect | equal games |
| Memory | the machine | 51 GiB free when players are to begin early. With less they play in their turn, and that generation saves nothing |
| Room on the disk | the claim | the claim says what it needs |
| The packer knows the new name | its command, `--name` | it names `LQ` beside the lines before it. Without that no link of LQ is packed or thinned, and LO's last link is not thinned either: about 70 GB a link |

**The known games are asked again, although the test asked them:** LQ's program is not quite the test's (`ac163f015`). One file of it is repaired, [see below](#a-fault-that-was-found-before-the-start). No player runs that file, but the test's record says that another program has to play them, and that rule stays as it is.

**What is known beforehand:**

- **With LO's setting the test's program does on the card what LO's pin does.** It played the line's generations 1216 to 1223 byte for byte, and each of the last seven was played by a net that it had trained itself [measured].
- **A link with the set was claimed from the line's real link 3** by the test's own table, and the supervisor checked its twelve generations [measured].
- **The packer leaves what a link with the older net needs.** A resume of the next link looks at the net that played the last generation of the one before, and that is the third net from its end. The packer keeps the averaged nets of a link's last sixteen generations for the readings, so it is there. A tiny line resumes its second link with the set
  after such a thinning in the tests, and refuses when fewer nets are kept.
- **At the test's pin the first making of the compiled programs gave other games in the known generation, and the second gave the same.** Every link of the line makes its programs anew in its first generation, so each link since LM may have had such a making.
  That is another rounding and not a wrong net: every process compares its compiled net with the exact one before it plays.

**The first block is no reading and stops nothing by itself.** If something in it is wrong, a person pauses the line.

### A fault that was found before the start

**At the test's program LQ's second link would have been refused, and so would the way back from any link of LQ.**

- **What:** a collect that is sealed beside its players' ends has one file more, `players_ended.json`. A claim copies the last generation of its parent, and it refuses a parent with a file that no manifest names. So nothing could have gone on from a link with the set.
- **Why no test saw it:** the timing test made no link after a link with the set, and the tiny lines in the tests used a stand-in for that rule. It was found when a tiny line was made to walk through several links.
- **The repair** (`scripts/vm_checks.py`): that one file is copied and bound by its digest, like all others. Any other unknown file is still refused.
- **The tests:** all tiny lines use the real rule now (the follow-up of 2026-12-27; at first only those made by real processes and the packer's did). One of them goes from a link without the set through three with it and back to one without it, by the real claim, supervisor, jobs and recount.
  It plays without the compiled forward. That and `forward_helpers` go through a change of link and back in a tiny line of their own (`tests/test_run_goes_on.py`).
- **Read for the same reason:** the other checks that the tiny lines replace. The real recipe check passes on the manifests of the test's last generation with the set [tried]. No second fault was found.

### A test that failed, and why

**The rehearsal of the known games failed once on GitHub before LQ was merged. The cause lay in the test and not in the program** (found by the reviewer, 2026-12-27). The test compares a usual collect with the games of the program. The one computed with two threads and the other with one, and on two kinds
of processor (Intel Xeon 6973P-C and 6975P-C) that rounds differently. Both compute with one thread now, and the test compares the counts on every processor. The line was never touched by this: every job there gets one thread, and its net runs on the card.

## The way back

- **Before LQ has sealed a generation:** LO's link 5 is claimed from A-1335 at LO's pin `c099c9813` and under LO's permit. That pin sees whether a link of LQ went on from there. If LQ's link 1 got further than its claim, it must have stopped for good and be closed (`run_control.py close`, with LO's pin as the one that goes on).
  One that was only paused cannot be closed; its folder is moved away, with a dated note here.
- **Once LQ's link 1 has sealed its first generation,** a person puts `LO-REVOKED` beside the links.
- **After that,** back to LO's setting by a table that `continues` from LQ's last sealed link: no `block`, no `seal_beside_ends`, and `run_change` names `forward_form` as now and `forward_helpers: true`. Its name comes later in the alphabet than `LQ`, so `LR`. Its first generation is played by LQ's last net, and every
  generation by the net before it, as in LO. A tiny line walks this way in the tests, after three links with the set.

**What follows after A-2175** is [LP's record](2026-12-24-rl-long-line-after-2175.md), with later names and another parent (the note of 2026-12-27 there).

**Later pins** come in by [LO's rule](2026-12-24-rl-long-line-newer-pin.md#later-pins). The two small generations are then compared with the set on, too.

## Amendment of 2026-12-28: a pin at which the learn step carries its count on

**Not in the line yet, and no generation is made with it so far.** Written before pull request 2232 was merged. Changed once since, on the same day, after [its review](https://github.com/jjoshua2/DeepFin/pull/2232): when it may come in, what a lasting difference costs, and which seal the acceptance means.

**When it may come in:** at the change of link **after the reading at A-1455,** so with LQ's link 2 and A-1456, or at the one at A-1575, with link 3 and A-1576. The first of the two at which all proofs are there is taken. If one is missing, that link starts at LQ's first pin. The reading at A-1455 is played at the
pin of the link that it reads, link 1, so the new pin does not touch it.

**What it is about.** Before each learn step the job counts from the sealed records of all earlier phases how often every row has been presented. That took 22 s of one thread at generation 1390 [measured, on the line's own records, reading only], and it grows by about 2.5 s in 100 generations. In LO it was hidden
behind play. In LQ the games are played before the job's turn, so from the second generation of a block on the learn step waits for the count, and the next players wait for the learn step's first update.

**What comes in:** such a generation takes the same answer from the sealed record of the generation before it. The first generation of every block still counts from all records, behind its play, and compares. The new pin says in each train manifest (`ledger_read`) and in the job's log which of the two it did, and
why, when it could not carry the answer on ([how it works](../simple_rl_loop.md#collect-processes)).

**Why [the rule for later pins](2026-12-24-rl-long-line-newer-pin.md#later-pins) allows it:** the games, the rows, their order, what the learn step computes and what a reading plays stay as they are. Two things are for the second reader to judge:

- **A learn step can fail for a new reason:** when the first generation of a block finds that the count and the carried answer differ. No limit, stop or audit of the line changes by that. A difference means that a sealed record is wrong or the code is. [What that costs](#what-a-lasting-difference-costs) stands below.
- **The records of all earlier phases are checked against their digests once in a block,** and no longer in every generation. In between only the record of the generation before is checked.

**No value of the table changes.** The line gets a new permit with the new pin.

| Proof, before the claim | Passed when |
|---|---|
| Two small generations at both pins on the CPU, with the older net off | equal games, rows, nets, averages, optimizers and `metrics.json` (without its clocks) |
| The same with the set on: a tiny line at the old pin, one that changes to the new pin between its links, and one that changes back | all of that is equal in all six generations, and the new pin counted, carried and carried |
| The line's own records: both ways before the same learn step | equal histograms, counts and cursor |
| The same by hand on the last sealed record, reading only, between the end seal of the link before and the claim | equal. **A difference leaves the link at the old pin** |
| A replay on the card, and the list of differences for a second reader | as the rule has them |

### What a lasting difference costs

**It ends the link, and nobody is asked in between.** The comparison gives the same answer every time. By [LL's rules](2026-12-23-rl-scratch-long-line.md#pauses-refusals-and-failures) the line resumes by itself after a job's first failure, the job counts and compares again, and its second failure ends the link for good. A difference that
does not come again, as after a read that went wrong once, costs that pause, and the generation is played again. It counts as a failure all the same, and the fourth one in a link ends the link, whatever the causes.

- **The way on:** a person looks at the records and closes the link (`run_control.py close`, cause `failures`). A running link cannot change its pin, so a new link goes on at LQ's first pin, which always counts and compares nothing. A link that had made no generation yet is named as skipped in the line's permit. The first
  generation of the new link seals histograms from its own count, so from there on the two ways agree again.
- **A wrong histogram of an old generation is enough to stop the line, although it changes no row and no weight.** Every record passes the histograms of all generations on. At its end every learn step looks at those of all finished generations, at both pins, and fails when one does not say "every trainable row twice". The new
  comparison also stops the line for the faults that this check lets pass, such as a wrong count of held-out rows.
- **How likely it is:** the review compared all 1,004,653 histograms of older generations in the records of generations 1 to 1419, made at 15 pins, with those of the generation before. All were equal [measured].

### When it is accepted

**Read is the first block at the new pin that made all twelve generations,** by the `RUN_BLOCK` lines of its jobs (index 0 to 11), whatever ended the ones before it. If nothing breaks it, that is the link's first block, from A-1456 or from A-1576 on. The medians of every broken block before it are stated beside, as far as it has cycles.

A block's medians are over its second to eleventh cycles, because the first one never waited for the count.

| Median | Before | The medians of LQ's first five blocks [measured] | Accepted at |
|---|---|---|---|
| from a collect's seal to the first update of its trainer | 46 s | 45.5 to 46.4 s | at most **28 s** |
| from a collect's seal to the next one's | 238 s | 229 to 248 s | at most **225 s** |

**"Seal" is the seal of the collect in both rows:** the stamp `collect_sealed` in the job's log, and `first_update` for the first update. It is not the receipt of the generation, after which the supervisor writes `validated`.

- **Both have to hold. The first one shows the repair,** because nothing else moved it by a second in five blocks. The second one also moves with the other jobs on the machine: one of the five blocks was at 229 s without the repair.
- If the first one holds and the second does not, the repair works and something else is slower; that is said here, and the pin stays.
- **If the first one does not hold,** the ways in `ledger_read` say whether the answer was carried. If it was not, the pin goes back at the next change of link or is repaired. No generation is wrong for that: a record that cannot be carried on is counted, as before.
- Neither median says anything about strength.

**The way back:** the next link at LQ's first pin, by another permit. That pin does not read `ledger_read`, and its own count uses the same sealed files.

## What ends LQ

A reading below its limit, the last link of the permit, the end of the nine days (counted from **LL's** first claim, so on 2027-01-01 at 06:09), `LQ-REVOKED`, a stop that `close` does not allow, or a failing compiled forward, each as in LM's and LO's records.

## Confounds

- **The older net and the new code come in at the same generation.** The checks above are there so that only the net is left.
- **The change lies between the two groups of nets of the reading at A-1455.**
- LO's and LL's own [confounds](2026-12-23-rl-scratch-long-line.md#confounds).

## Budget and recovery

About 51 hours of the card for the 840 generations [calculated], where LO's setting would take 57, and the panels of the two readings. A `play.sh` in the middle of a block can lose the generation in progress and the early play of the next one. Recovery is
[LL's](2026-12-23-rl-scratch-long-line.md#recovery): every link's end seal is a point to go back to.

## Registered values

They stand in `scripts/runs/lq.py`, which takes LO's table and changes the name, the record, the parent, the number of links and the set. A test compares the table with this block, and the claim refuses when they differ.

| value | registered |
| --- | --- |
| `name` | `"LQ"` |
| `record` | `"docs/experiments/2026-12-27-rl-long-line-whole-set.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LO-04"` |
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
| `chain.links` | `8` |
| `chain.days` | `9` |
| `chain.readings` | `[{"generations": 480, "least": 40.0}, {"generations": 480, "least": 30.0}]` |
| `chain.band` | `[0.45, 0.58]` |
| `control` | `"A"` |
| `lines.A.generations` | `120` |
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
| `block.generations` | `12` |
| `block.lanes` | `1` |
| `block.players_ahead` | `true` |
| `block.older_net` | `true` |
| `block.trainer_first` | `true` |

## The start

- **2026-12-27, 19:44:** claimed from A-1335. Three links were made and sealed, the last one on 2026-12-28 at 21:52.
- **The reading at A-1455 let the line go on:** +67.3 Elo [46.9, 87.8] at 256 searches, where +30 was needed, and +75.0 [53.5, 96.4] at 100, across the change of the recipe. [The reading](#the-reading-at-a-1455) stands at the end.
- **Link 3 stopped twice,** on 2026-12-28 at 18:37 and 19:42, most likely by [another program's question to the card](2026-12-28-job-stays.md#the-line-met-it-too). Each time it was started again and lost one unfinished play.
- **After link 3 the line changed to [`LS`](2026-12-28-rl-long-line-job-stays.md#the-start).** So LQ's links 4 to 7 are not claimed, and the closing reading is LS's.

## Verdict

Two of the line's readings are made, and both let it go on. LQ has the second one. The closing reading is [`LS`](2026-12-28-rl-long-line-job-stays.md)'s.

### The reading at A-1455

**+67.3 Elo [46.9, 87.8] at 256 searches, where +30 was needed: the line goes on (2026-12-28).** The nets 1,452–1,455 minus 972–975, on 1,600 openings with both colours, both sides against the same Stockfish. Read by [LL's rule](2026-12-23-rl-scratch-long-line.md#the-rule), which was not changed.

**It compares across the change of the recipe.** Of the 480 generations between the two groups of nets 360 were LO's and 120 LQ's. In LQ an older net plays. The gain since the fork, below, reaches across that change too.

| Searches | Stockfish's nodes | Score of 1,452–1,455 | Score of 972–975 | Gain in Elo | Limit |
|---|---:|---:|---:|---:|---|
| **256, decides** | 2,048 | 0.600 | 0.504 | **+67.3 [46.9, 87.8]** | +30, passed |
| 100 | 768 | 0.698 | 0.600 | +75.0 [53.5, 96.4] | none |

- **No cell is missing.** The newer four nets played 32 cells with 6,400 games, on 2026-12-28 from 04:04 to 05:26. The 32 cells of 972–975 are those of [the reading at A-975](2026-12-24-rl-long-line-newer-pin.md#the-reading-at-a-975), as the rule has it. So there was no pilot, and the opponents are the same as there.
- **The line has gained 195.6 Elo [174.5, 216.8] since the fork, A-495,** at 256 searches: the nets 1,452–1,455 minus 492–495, 960 generations apart. At 100 searches it is +188.0 [166.4, 209.7]. The nets 972–975 do not stand in these two numbers, which are reported and decide nothing.
- **That is 181 Elo ± 20 for each e-fold of generations** at 256 searches, and 174 ± 20 at 100. LL's record calls this slope over all 960 generations the number to keep. The fit before the line began was 158 ± 34. The stretch since A-975 alone gives 168 ± 51.
- **The first 480 generations gave +128.3, the second 480 gave +67.3** at 256 searches. That is 0.52 times as much [0.33, 0.77]. At 100 searches it is 0.66 times [0.43, 0.98]. By the logarithm it would be 0.59 times. That lies inside both ranges, so the reading neither confirms nor contradicts the logarithm. The ranges allow for the nets 972–975, which stand in both gains.
- **Both hypotheses had a forecast** for this stretch [before the line began](2026-12-23-rl-scratch-long-line.md#what-vps-verdict-adds). The logarithm gave +64 [50, 77] and fits. A dying rate at its best fit gave +12 [9, 14] and does not. A slower one does: of any length that fitted then, they gave +25 [2, 214].
- **The four blocks** at 256 give +84.1, +72.0, +56.7 and +56.6, at 100 searches +87.5, +60.6, +56.8 and +95.0.

**What it does not say**

- **Nothing for or against the older net.** Its price is calculated as 2% of the growth, and [that is lost in the interval](#what-lq-does-not-show) of about 20 Elo to either side.
- **A pass is no confirmation of the logarithm.** LL's record fixed that beforehand: about half of the dying rates that fitted then pass both readings.
- **The two readings are not independent.** If 972–975 are lucky nets, the first reading is too high and this one too low by the same amount. The gain since the fork is free of that. But it counts from the same four nets of the fork as the first reading, and [whether these are weak or strong for their age](2026-12-24-rl-long-line-newer-pin.md#the-reading-at-a-975) is not known.
- **Nothing about time.** It counts generations and not hours, so it does not say what the set has saved.

**What follows:** LQ's link 2 was claimed at 05:38, after a card test in the gap. The next reading is the closing one at A-2175, after LS's link 4: 2,172–2,175 minus 1,452–1,455, with [+30 again](2026-12-24-rl-long-line-after-2175.md#which-reading-leads-to-which-form).

- **At 100 searches it may need a stronger opponent.** The newer four already score 0.698 there. Above 0.75 both fours are played again on the next one, and 45 Elo more are enough for that. At 256 it would take 121.
- **The larger net of [run CU](2026-12-24-catch-up-larger-net.md#verdict) stays not due.** Its threshold of +70 belongs to the reading at A-975, not to this one.

**Who calculated these numbers**

- **The line's own program,** in the decision file: the scores, the gains and the intervals of the table, the gain since the fork at 256 searches, and that the line goes on.
- **The author, and the reviewer with a program of their own:** everything else that is calculated here from the games, so the gain since the fork at 100 searches, the four blocks, the Elo for each e-fold, the ratio of the two gains, and the Elo up to a score of 0.75. Their numbers agree.
- **Only the ranges of the ratio differ, by 0.01 at most.** The author has them from a formula, the reviewer from drawing the openings anew: [0.34, 0.76] at 256 searches and [0.42, 0.98] at 100.
- **Both also counted the decision file's gains a second time** from the 19,200 single games of all three groups of nets. They are the same.

**Evidence.** [`reading-a-1455.json`](2026-12-27-rl-long-line-whole-set/reading-a-1455.json) holds the decision file, the result of every new cell and the hashes of its games, and apart from them the author's four blocks and gain since the fork at 100 searches. The cells of 972–975 and of the fork's nets stand in [`reading-a-975.json`](2026-12-24-rl-long-line-newer-pin/reading-a-975.json). The files themselves are in the banks `LONG-LINE-LQ-20261227` and `LONG-LINE-LO-20261224`, outside the repository. The sha256 of `reading-a-1455.json` is `9c9fcbff591f21ebb0acf0cf50a60b5d684de8f3d5575633f16518dbd3b3058a`.
