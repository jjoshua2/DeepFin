# 2026-12-28 · LS · The long line goes on with one job for each block

**[Ran from 2026-12-28 to 2026-12-30](#the-start), A-1696 to A-2175,** after [card test 2](2026-12-28-job-stays.md#verdict) had said GO ON. **[The first blocks were read on 2026-12-29: LS stays](#the-first-blocks-ls-stays).** **[The closing reading](#the-closing-reading-at-a-2175) gave +51.1 Elo [30.6, 71.5] at 256 searches, so the line goes on unchanged.** What was to begin after it had been registered before: [`LV`](2026-12-29-rl-long-line-goes-on.md) from +30 on, [`LW`](2026-12-29-rl-long-line-bridge.md) below. So `LV` runs now.

**LS changes no game, no row and no net.** It is [`LQ`](2026-12-27-rl-long-line-whole-set.md) with two more keys in its blocks: `trainer_holds` and `stays: "at_seal"`. One job then makes a block of twelve generations with the same trainer process and the same six players.

**Why it needs a name of its own:** every permit and every link hold the digest of their table, and links of one name have one table. So a new key comes in as LQ came in after LO, at a change of link, by a new table that `continues`.

| | LQ | LS |
|---|---|---|
| Starts from | A-1335 | **A-1695,** the last generation of LQ's link 3 |
| Links | 7 of 120 generations | 4 of 120 in the permit, so both end at A-2175. The table says 8, as LQ's does |
| The net that plays generation g | g − 2 | the same |
| The closing reading: 2,172–2,175 minus 1,452–1,455, +30 | after link 7 | after link 4 |
| Everything else, with every rule and amendment in LQ's record | | the same |

**If it is not ready when A-1695 is sealed, nothing waits.** LQ's link 4 starts by itself. The line can then change at A-1815, with [`LT`](2026-12-28-rl-long-line-job-stays-later.md): the same table after `LQ-04`, with 3 links in its permit. Only one of the two is ever claimed.

## Hypothesis, control and yardstick

**Hypothesis:** the line makes 1.23 to 1.27 times as many generations a day [calculated], and the same ones.

**The control for the time** is LQ's last link before the change, by the same command. **For the strength none is needed:** the games are those that LQ would have played.

### The first block

About 40 minutes after A-1696 began, a person looks at it. **The rule, fixed beforehand:**

| what | must be | otherwise |
|---|---|---|
| Blocks that ended early (`BLOCKS CUT SHORT`, `the block is over after` fewer than 12). An end by a game, a hold or a person's stop [is none](#amendment-of-2026-12-28-the-first-block-and-the-way-back) | none in the first block | look at the reason. At a memory limit: the limits are looked at before the next link. If three of the first five blocks end early: back to LQ's table at the next change of link |
| `asked_in_step` of the trainer in the `health` lines | 0 | named in the record. It changes no bit |
| The median from seal to seal, third to eleventh cycle | at most 0.91 times that of LQ's last two blocks, with the driver [in the same state](2026-12-28-job-stays.md#the-state-of-the-driver); [how it is read](#amendment-of-2026-12-28-the-first-block-and-the-way-back) | the line goes on, because no generation is wrong. If the first five whole blocks are all above it: back at the next change of link, unless LS is more than 10 % slower than card test 2 was and the cause is found and removed by then |
| The twelfth generation, played again by new processes | the same games and rows | the link is stopped, and the cause is found first |

**The last row is needed only after the word SHORT GO ON.** It costs six minutes of the card, in the first gap that comes anyway. After GO ON card test 2 has compared twelve generations already.

## Before the first claim

1. Card test 2 has said GO ON or SHORT GO ON (since run-1: [GO ON](#second-amendment-of-2026-12-28-the-pin)), and somebody who did not write it has read it.
2. **The line's pin is the very commit at which it said so,** and that commit is in main. The test has then made LQ's games, rows and nets at this pin, and no other proof of the pin is needed. With any other commit the proofs of LQ's own change of pin are due: known games on the card, and two small generations.
3. The new kit's watch looks for `BLOCKS CUT SHORT` in the driver's log.

## The way back

- **Before LS has sealed a generation:** LQ's link 4 is claimed from A-1695, at LQ's pin and under its permit, as LQ's record says for LO. A link of LS that got further than its claim is [moved away first](#amendment-of-2026-12-28-the-first-block-and-the-way-back).
- **After that:** a table that `continues` from LS's last sealed link and has LQ's `block`, so without `trainer_holds` and `stays`. It is [`LU`](2026-12-28-rl-long-line-back.md). No game changes by that either. A test takes this way.
- **In the middle of a link** there is none, and none is needed: a block that ends early goes on with a new one.

## What ends LS

What ends LQ, by LQ's record: a reading below its limit, the last link of the permit, the nine days from LL's first claim (2027-01-01 at 06:09), `LS-REVOKED`, or a stop that `close` does not allow.

## Budget and recovery

About 22 hours of the card for 480 generations [calculated], where LQ takes about 29. Every link's end seal is a point to go back to. A `play.sh` in the middle of a block loses the generation in progress and the early play beside it, as in LQ.

## Amendment of 2026-12-28: the first block, and the way back

Made before the first claim and before card test 2 had its word, after a second reader had looked at the kit.

**The pin** ([since moved](#second-amendment-of-2026-12-28-the-pin)) is 3380432df, the merge of the pull request that built `stays`. Card test 2 runs at that commit. What follows changes the kit and this record, and no program.

**The time (third row of the table) is read by `pace.py` in the kit,** in these words:

- It is the median of the third to the eleventh cycle from seal to seal, for each whole block of LS.
- It is held against the mean of the same median of LQ's last two whole blocks in which the driver was quick, which means at most 255 s. LS's block fits at 0.91 of that or less.
- **One block above the limit says nothing.** LS's own cycles cannot show the state of the driver, because the mark of 255 s is one for LQ.
- **If the first five whole blocks are all above it,** one comparison decides what follows: the mean of their five medians, against the median of card test 2's third to eleventh cycle, or of those among them that the test made.
  - **At most 1.10 times the test's:** the setting gains too little. Back at the next change of link.
  - **More than that:** the driver or something new costs the time, not the setting. The cause is looked for until the next change of link. **If it is not found and removed by then: back.** If it is, it is written here with its evidence, and the next five whole blocks are read against 0.91 again. If all five are above it, LS goes back at the change of link after them, whatever the cause.

**Early ends (first row):** `BLOCKS CUT SHORT` counts memory limits only. The kit's `watch.sh` now also raises an alarm when three of the last five blocks ended early, for whatever reason but a game, a hold or a person's stop. **The row's rule counts in the same way:** a block that ended by one of these three is one of the five, but no early end. Three early ends among the first five blocks mean back at the next change of link.

**The way back before LS has sealed a generation has one step more.** LQ's pin refuses its link 4 as long as LS's link lies beside it and got further than its claim, and a link that was only paused cannot be closed. `put-aside.sh` in the kit moves its folder away, whole. It refuses once LS has sealed a generation, and it deletes nothing. A dated note here belongs to it.

**The way back after that is registered:** [`LU`](2026-12-28-rl-long-line-back.md), after `LS-01`.

**The room:** the claim wants about 141 GiB, and about 155 are forecast at A-1695 [both calculated]. So the 20 GB of copies of card test 2 go before the change.

## Second amendment of 2026-12-28: the pin

[Run-1 of card test 2](2026-12-28-job-stays.md#run-1-unread) is UNREAD. Its block was cut, most likely by another program's question to the card, and the end of that block failed. Both are repaired.

- **LS begins only after run-2 has made its whole block, so after GO ON.** SHORT GO ON, which this record accepts elsewhere, is not enough this time: that run-1 is UNREAD and not THE BLOCK BROKE was [decided after the run](2026-12-28-job-stays.md#run-1-unread).
- **The pin is no longer 3380432df, but the commit of run-2:** the merge of the pull request with the repairs. "Before the first claim" holds for that one.
- **What changed in the program** since 3380432df: the look between two generations, the end of a block, what a conductor says that fails, the parent in the test's own table, and the table `LU`.
- **A query by `nvidia-smi` is meant to end no block any more.** Its line stands in the generation's log. ([On 2026-12-29 one most likely did](#a-block-that-ended-early-in-link-4).)
- **Until the card is free after a block's end it may now take up to four minutes,** when a player stands in the driver. The supervisor then says how long it took.

## Registered values

They stand in `scripts/runs/ls.py`.

| value | registered |
| --- | --- |
| `name` | `"LS"` |
| `record` | `"docs/experiments/2026-12-28-rl-long-line-job-stays.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LQ-03"` |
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
| `block.trainer_holds` | `true` |
| `block.stays` | `"at_seal"` |

## The start

- **2026-12-28, 22:56:** card test 2 says [GO ON](2026-12-28-job-stays.md#verdict), a whole block. A second reader has read it by 22:58.
- **22:59:43:** LS's driver begins. It claims link 1 from A-1695, at 4be799724, the commit of that test. The permit has 4 links and 9 days.
- **23:12:37:** A-1696 begins.
- **2026-12-29, about 21:26: a block of link 4 ended early,** after 4 of its 12 generations, A-2057 to A-2060. [What the log says, and why](#a-block-that-ended-early-in-link-4).
- **2026-12-30, 03:46:** link 4 is sealed, and with it A-2175. All four links of the permit are made.

### A block that ended early in link 4

Added on 2026-12-30. The driver's log of 2026-12-29, about 21:26, word for word:

```text
the block is over after 4 of at most 12 generations: cannot read the fds of pid 762928 (<empty cmdline>): [Errno 13] Permission denied: '/proc/762928/fd'; its GPU use cannot be checked
it took 31 s until all processes of the block had ended
```

- **No generation was lost.** All 120 of the link are sealed, each one by its first job. A new block began with A-2061.
- **About three and a half minutes were lost** [calculated]. A-2061 was sealed 406 s after the generation before it. The nine around it that began no block took 194 s in the median. **The author of this record calculated these three numbers from the jobs' records, and nobody else has checked them.** 170 s of play for A-2061 that had begun early were thrown away.
- **The cause is likely and not proven: a query by `nvidia-smi`.** The author of this record had started it by mistake, with a check on the CPU that asks the card for its memory. It had no answer after 20 s and was killed. The check ended at 21:27:02, in the same second as the last process of the block. The process that the log names was gone before anybody could look at it.
- **The weak spot is a process that is just dying.** Its command line is empty by then, and its open files cannot be read. The look between two generations waits about a tenth of a second for its end. If it is still there, the block ends, because nobody can say that it does not hold the card. The killed query seems to have hung in the driver for longer than that. The exception for such queries is not even asked, because the look comes to it only after it has read the open files.
- **This is to be repaired at a later pin.** [`LV`](2026-12-29-rl-long-line-goes-on.md) runs with the same look.

## The first blocks: LS stays

Read on 2026-12-29, after five whole blocks, A-1697 to A-1756, by the rule [fixed before the first claim](#the-first-block).

| what | the rule | what was seen [measured] |
| --- | --- | --- |
| The median from seal to seal, third to eleventh cycle | at most 207.85 s. That is 0.91 of 228.40, the mean of LQ's last two quick whole blocks (225.72 and 231.08) | 208.29, 179.74, 179.47, 173.35 and 187.90 s: **four of five fit.** The first is above by 0.44 s |
| `asked_in_step` | 0 | 0 in all 55 generations that have it. The six that begin a block count from the first update on, and that is 0 too |
| Blocks that ended early | none in the first block; three of the first five mean back | **one:** the first, after one generation ([below](#the-first-block-ended-early)) |
| The twelfth generation by new processes | only after SHORT GO ON | not needed |

**So LS stays.** One block above the limit says nothing by the rule; only five of five would have.

**Who checked these numbers,** and those [below](#how-much-faster-it-is):

- **The five medians and LQ's two:** the author, with a separate program, from the logs of the jobs. The coordinator read the same with `pace.py`: 208, 180, 179, 173 and 188 s, and 226 and 231. That program is the kit's, and the author of this record wrote it.
- **The seconds a generation:** the author, and the coordinator with a script of their own from the records of the jobs. For LS the coordinator has 213.0, 190.7, 194.2, 183.9 and 192.8, and for LQ's blocks 211 to 244.
- **LQ's six single values, that the driver was quick in all six, and the start of A-1696:** calculated by the author, not checked by a second person.
- **The reviewer** could not check any of these. He checked the rest of this section against the drivers' logs and the code. By the driver's log alone he got at most 197 s a generation for A-1697 to A-1768. That fits, but it is a mean and no proof.

### The first block ended early

A-1696 stood alone in its block. The reason in the log: "no players that stay: the compiled programs are due to be made anew: there was none". A new link has no compiled programs yet. Its first generation makes them, with players that do not stay, and the block with players that stay begins after it.

**By the letter this is an early end:** fewer than twelve generations, and neither a game nor a hold nor a person's stop. So "none in the first block" was not met, and the rule asks for a look at the reason. This is the look:

- It is no memory limit and no fault, but how a link begins. **It will come once in every link.** Card test 2 could not show it, because its copy had the programs already.
- It is one early end among the first five blocks, and three would mean back. The other four, and the one after them, made all twelve.
- It costs one more start of a block, a little over two minutes [calculated: the first generation of a block takes about 321 s, a cycle inside it 186].

### How much faster it is

**About 1.17 times as fast as LQ's last link, and not the 1.23 to 1.27 that had been calculated.** By the wall clock, from the end of the block before to a block's own end, divided by its twelve generations:

| | seconds a generation [measured] | mean |
| --- | --- | --- |
| LS, the five whole blocks | 213, 191, 194, 184, 193 | 194.9 |
| LQ's link 3, the six that followed another block without a stop | 211, 233, 244, 224, 223, 238 | 228.9 |

- **The two were not measured at the same time.** LQ's blocks ran in the afternoon and evening, with the driver quick in all of them, LS's in the night after. What state the driver was in then, [LS's own cycles cannot show](#amendment-of-2026-12-28-the-first-block-and-the-way-back).
- **At this pace** 480 generations take about 26 hours, and not the 22 of [the budget](#budget-and-recovery) [calculated].
- **`validated A-… after … s` in the driver's log is not this time.** It is how long that generation's job had its turn. Most of the play lies before the turn, so the line says about 140 s where a generation takes 180.

## Verdict

**The first blocks: LS stays (2026-12-29).** **[The closing reading](#the-closing-reading-at-a-2175): the line goes on unchanged, as [`LV`](2026-12-29-rl-long-line-goes-on.md) (2026-12-30).**

### The closing reading at A-2175

**+51.1 Elo [30.6, 71.5] at 256 searches, where +30 was needed: the line goes on unchanged (2026-12-30).** The nets 2,172–2,175 minus 1,452–1,455, on 1,600 openings with both colours, both sides against the same Stockfish. It is read by [LL's rule](2026-12-23-rl-scratch-long-line.md#the-closing-reading). What follows from it was fixed in [the plan](2026-12-24-rl-long-line-after-2175.md#which-reading-leads-to-which-form).

**It spans 720 generations, and the reading before it spanned 480.** So the two gains cannot be compared as they stand. By the logarithm the two stretches are equally long, 0.40 e-folds each. That is why the limit is +30 again.

| Searches | Stockfish's nodes | Score of 2,172–2,175 | Score of 1,452–1,455 | Gain in Elo | Limit |
|---|---:|---:|---:|---:|---|
| **256, decides** | 2,048 | 0.668 | 0.600 | **+51.1 [30.6, 71.5]** | +30, passed |
| 100 | 1,024 | 0.684 | 0.597 | +66.5 [45.3, 87.7] | none |

**What had been expected** for this distance, before any reading:

| If the line | Gain |
|---|---:|
| grows by the logarithm, 160 Elo an e-fold ([the plan](2026-12-24-rl-long-line-after-2175.md#which-reading-leads-to-which-form)) | +64 |
| the same, by the fit of [LL's record](2026-12-23-rl-scratch-long-line.md#the-closing-reading) | +61 ± 14 |
| grows half as fast (the plan) | +32 |
| is dying at the rate that fitted best (LL's record) | about +1 |

- **The result lies between the logarithm and half of it, and its interval holds both.** So the reading does not tell these two apart.
- **It does not fit the best-fitting dying rate.** Slower dying rates it does not exclude.

### Is the growth slower than before?

**That is not established.** At 256 searches, where all readings had the same opponent:

| Stretch | Generations | E-folds | Gain in Elo | Elo an e-fold |
|---|---:|---:|---:|---:|
| A-495 to A-975 | 480 | 0.68 | +128.3 [107.4, 149.2] | 189 ± 31 |
| A-975 to A-1455 | 480 | 0.40 | +67.3 [46.9, 87.8] | 168 ± 51 |
| **A-1455 to A-2175** | **720** | 0.40 | +51.1 [30.6, 71.5] | 127 ± 51 |
| All three | 1,680 | 1.48 | +246.7 [225.5, 268.0] | 166 ± 14 |

- **The points fall from one stretch to the next, but the differences may be chance.** The last one is −41 [−129, +47] Elo an e-fold against the one before, and −54 [−117, +9] against the first two together (181 ± 20). Both ranges contain 0. They allow for the nets 1,452–1,455, which stand on both sides of the comparison.
- **Neighbouring stretches pull against each other.** If 1,452–1,455 are lucky nets, the stretch before is too high and this one too low by the same amount. The gain over all three is free of that.
- **At 100 searches there is no such table,** because [the opponent changed](#how-long-it-took), and LL's record does not compare readings against different opponents.

### How long it took

**2 hours and 15 minutes, from 03:46 to 06:01 on 2026-12-30, because a second opponent was needed at 100 searches.** The plan had 1.3 to 3.8 hours for it.

- **The first 32 cells took 80 minutes,** until 05:06. That is the short end of the plan, and all that is played when no second opponent is needed.
- **Then the newer four had scored 0.759 at 100 searches against 768 nodes.** Above 0.75 both fours are played again at that depth against the next opponent, by [LL's rule](2026-12-23-rl-scratch-long-line.md#the-opponent). [The reading at A-1455](2026-12-27-rl-long-line-whole-set.md#the-reading-at-a-1455) had said that this may come. These 32 cells against 1,024 nodes took 54 minutes.
- **The driver's log shows no other delay:** no cell failed, and none had to wait for the card.
- **So 64 cells with 12,800 games were played, and none is missing.** The 16 cells of 1,452–1,455 at 256 searches are those of the reading at A-1455.
- **Against 768 nodes the gain is +53.4 [31.0, 75.8].** It does not count, because that score was above 0.75.

### What else it says, and what it does not

- **The line has gained 246.7 Elo [225.5, 268.0] since the fork, A-495,** at 256 searches, over 1,680 generations. This decides nothing.
- **The four blocks** at 256 searches give +39.4, +56.0, +37.3 and +71.6, at 100 +56.5, +70.8, +71.9 and +66.8.
- **A pass is no confirmation of the logarithm.** By the plan a line that grows half as fast passes this limit in 58% of the cases.
- **It says nothing about `stays` or the older net.** `stays` changes no game, and the older net has played in all 720 generations. In the table of the stretches it plays only from A-1336 on, with a calculated price of 2% of the growth.
- **It says nothing about time.** It counts generations and not hours.

**What follows:** [`LV`](2026-12-29-rl-long-line-goes-on.md#the-start) began at 06:02. Its first reading is due at A-3255, with +30 again.

**Who calculated these numbers**

- **The line's own program,** in the decision file: the scores, the gains and the intervals of the first table, and that no cell is missing.
- **The author:** everything else that is calculated here from the games, so the gain since the fork, the gain against 768 nodes, the blocks, the Elo an e-fold and their differences. The ranges of the two differences come from a formula. Drawing the openings anew gives [−131, +48] and [−119, +9].
- **The author also counted the decision file's gains a second time** from the single games. They are the same.
- **Nobody else had checked these numbers when this was written.**

**Evidence.** [`reading-a-2175.json`](2026-12-28-rl-long-line-job-stays/reading-a-2175.json) holds the decision file, the result of every new cell and the hashes of its games, and apart from them the author's numbers. The older cells stand in [`reading-a-1455.json`](2026-12-27-rl-long-line-whole-set/reading-a-1455.json) and [`reading-a-975.json`](2026-12-24-rl-long-line-newer-pin/reading-a-975.json). The files themselves are in the bank `LONG-LINE-LS-20261228`, outside the repository. The sha256 of `reading-a-2175.json` is `f13b2053cb6314e6d3a92e07730d7d48f32b91ffaf3cb6a61c0c5969f5166637`.
