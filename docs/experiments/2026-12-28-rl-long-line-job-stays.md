# 2026-12-28 · LS · The long line goes on with one job for each block

**Registration. Not launched, and it must not be before [card test 2](2026-12-28-job-stays.md) has said GO ON.** SHORT GO ON is [no longer enough](#second-amendment-of-2026-12-28-the-pin) since run-1. A coordinator who did not write it starts the run.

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
- **A query by `nvidia-smi` is meant to end no block any more.** Its line stands in the generation's log.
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

Not yet.

## Verdict

Open.
