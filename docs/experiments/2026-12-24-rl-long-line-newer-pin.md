# 2026-12-24 · LO · The long line goes on from A-855 at a newer pin, with a place for eight players

**Registration. Not launched.** This record must be merged before the first claim. A coordinator who did not write it starts the run.

**Note of 2026-12-25: LO runs since 12:19.** It was claimed from the end seal of LM's link 2 at A-855, with the values below and six players. [What the change took, the first generations and the first resume](#the-start-on-2026-12-25) stand at the end. No reading of strength is due before A-975.

**Note of 2026-12-26: the reading at A-975 is made, and the line goes on.** The nets 972–975 are 128.3 Elo [107.4, 149.2] stronger than the fork's 492–495 at 256 searches; the limit was +40. [The reading](#the-reading-at-a-975) stands at the end.

**Note of 2026-12-27, before the reading at A-1455: from A-1335 on the line may go on as [LQ](2026-12-27-rl-long-line-whole-set.md)** (registered, not launched). LQ switches on everything that shortens a generation, and one part of it changes the recipe: every generation is played by the net of the one before the last. All else is LO's, also the
reading at A-1455 with its limit of +30. If LQ is not ready when link 4 is sealed, link 5 runs here as it is. The way back to LO from A-1335 stands in LQ's record.

**Note of 2026-12-29: so it came.** The line has run as LQ from A-1336 on, and [the reading at A-1455](2026-12-27-rl-long-line-whole-set.md#the-reading-at-a-1455) let it go on. That reading compares across the change of the recipe.

**What this is about.** The scratch main line runs as [LM](2026-12-24-rl-long-line-compiled-forward.md), and LM's record allows no change on the way. Faster code that plays the very same games could therefore not come in without a new table each time. LO is that table once, and it says how later code comes in without another one.

- **The recipe stays.** No change of the seeds, the searches, the openings, the window, the training or the net.
- **The question stays.** Fork (A-495), generations that count, both readings with their limits, openings, opponents, the nine days and all rules on [links](2026-12-23-rl-scratch-long-line.md#links), [stops](2026-12-23-rl-scratch-long-line.md#live-proofs-and-stops), [pauses](2026-12-23-rl-scratch-long-line.md#pauses-refusals-and-failures) and [disk](2026-12-23-rl-scratch-long-line.md#disk) are LL's and LM's, with the notes and amendments that stand in LM's record when LO is claimed.
- **New are three things:** a newer pin, [a place for eight players](#the-place-for-eight-players), and [a rule for later pins](#later-pins).

| | LM | LO |
|---|---|---|
| Starts from | A-615 | A-855, the last generation of LM's link 2 |
| Links | 13 of 120 generations | 11 of 120, so both end at A-2175 |
| Day two: 972–975 minus the fork's 492–495, goes on from +40 at 256 | after link 3 | **after link 1** |
| Day four: 1,452–1,455 minus 972–975, goes on from +30 at 256 | after link 7 | **after link 5** |
| Players | 6 | 6, or 8 by the rule below |
| Everything else | | the same |

**The deciding command** is LL's, with a link of LO as `R`:

```bash
python scripts/run_reading.py decide --run R --bank B --out O --end-sha256 E --decision-out O/decision.json
```

**LM's driver is ended before anybody lifts the hold** in which it waits after A-855. A driver that still runs would claim LM's link 3 at once. Nothing would be played twice, because LO's claim is refused then, but the change would be lost until A-975.

**If LO is not ready when A-855 is sealed, nothing waits.** LM's link 3 runs at LM's pin. LO can then start after it, from A-975, by a dated amendment of `parent.kind` (`LM-03`) and `chain.links` (10).

**LM ends without a closing reading** when LO goes on, as LL did, because LO takes over its fork and its readings.

## What the first pin brings

The pin is main after the merge of this record and of #2199.

| Change | Games and rows | Expected |
|---|---|---|
| #2199: no 2 MiB pages for numpy, one disk sync of `games.jsonl` in place of one a game | the same | 3 to 20 s a generation [estimate of its author] |
| #2193: the collect charges the compiled players the memory they were measured at | the same | none with six players; without it eight are refused |
| This record's code (below) | the same | the line can run beside other work on the card with less free memory |

**The code of this record**

- **A chain may change the number of players** (`run_change.collect_procs`), and nothing else of the recipe table. Until now it could change the forward only.
- **A chain may keep the forward of the one before.** It has to name it. Until now a new table had to change it.
- **The claim asks for the memory that the collect will ask for.** It used the old fit, 28.3 GiB for eight players, where the collect asks for 12.5.
- **The claim's look at used seeds** counts the players that the link will have. The number of players is part of every player's seed.
- **The same for a job that starts beside other work on the card.** With the fit such a job needs 25.2 GiB free with six players and 32.3 with eight, more than the card has. So with eight players the line would have paused whenever anybody else used the card. Now it is 15.4 and 18.5 GiB.
  - **So with six players, too, the line runs beside larger jobs of others than before.** The coordinator wants that: the owner's jobs may share the card as long as the memory is enough.
  - **The margin:** half of the measured peak of the players on top of it, and 6 GiB. The collect itself keeps 17% of the card free, 5.4 GiB, so what passes here passes there too. The learn step in the same job takes less than the players: 4.7 GiB at its peak in [run VK's check](2026-12-18-rl-scratch-vk-katago-arms.md). That is an older pin; at this one it was not measured.
  - **The identity collect at the start of every link still needs 25.4 GiB,** as in run VP. It plays with today's forward, whatever the line uses.
  - **If another job grows and the memory runs out all the same,** the job ends, the generation is played again, and after three such pauses the next start asks for the card alone, as before.

## The place for eight players

**With eight players a generation has the same recipe and other games.** Each player has its own seed and share of the openings, and both follow from the number of players. [P8](2026-12-24-player-count.md) says what stays the same and what does not.

**Note of 2026-12-25, before LO's first claim: it stays empty.** [P8's word](2026-12-24-player-count.md#verdict) is NO GAIN SHOWN: 1.027 times the sealed games an hour [0.995, 1.061]. Point 1 below is not met, so LO plays with six players and no value of the block changes.

**It is filled only before LO's first claim, by a dated amendment here, and only if all of this holds:**

1. **P8's word is GO** by its own rule. NOT DECIDED, NO GAIN SHOWN, SLOWER, NOT USABLE and UNREAD all leave the line at six.
2. **The charge covers the peak that P8 measured with eight.** If a player took more than the 1,064 MiB that stand in the code, the constant is raised first.
3. **LO's own limits hold on P8's four generations with eight players:** evaluator calls a move between 0.9 and 1.1 times those of the same generation with six (LO allows 0.8 to 1.25 against its fork), and at least 95% of the full rows with exactly the line's visits.

The amendment changes `PLAYERS` in `scripts/runs/lo.py` to 8, and with it two rows of the block below: `run_change.collect_procs` is added with `8`, and `lines.A.limits.measured_at.line.collect_procs` becomes `8`. A test holds that nothing else changes.

**Afterwards the number of players changes only by another table.** So day two is read on a line that played 120 of its 480 generations with eight, or none.

## Later pins

LL allowed another pin only for a repair without which the line cannot go on, and LM allowed none. **LO allows newer code at a change of link when it is proven to change nothing in the data and nothing in the yardstick:**

1. **What may come in:** repairs and faster code that leave the games, the rows and the training as they are.
2. **What may not,** whatever it gains. Each of these needs a table:
   - **Anything that plays other games or rounds otherwise:** the leaf cache, another forward, another number of players, another torch, two generations at a time.
   - **Anything that changes what the learn step computes,** or the order in which it sees the rows. On the card this cannot be proven equal: [the same training repeated there gave another net](2026-11-22-rl-run1-gen2-results.md), with another recipe and an older pin. How the step loads its rows or writes its files may change.
   - **Anything that changes the yardstick:** what a reading plays or how it counts (the match program, the engine's search, the opponents, the openings), and every limit, stop and audit. The reading at A-1455 takes the games of 972 to 975 from the reading before. With other code in between, the difference would stand in the +30.
3. **The proof, before the claim:**

| Proof | Passed when |
|---|---|
| **A replay on the card at the new pin:** the self-play of the last generation before the change, from the same net, openings and seeds. In the hold between two links, about five minutes | `games.jsonl` is equal byte for byte, and `content_digest` gives the same digest for the rows. Not the files of the rows themselves: they hold the time at which they were written |
| **Two small generations at both pins on the CPU** | equal games and rows by the same measure, equal nets, averages and optimizers |
| **The list of what differs between the two pins** in everything that the job, the supervisor, the audit, the readings and the match program run, with a word on each | somebody who did not write the changes has read the list and the proofs, and finds nothing of point 2 in it |

   **What is there for it:** the comparison on the CPU, and a replay of generation 533 with inputs laid out for it. For the last generation before a change, its net and manifests have to be laid out in the same way and its digest taken from the sealed files.
4. **The change is a new permit of the line** (a new file with the new pin). No table changes. The old checkout stays until the line has ended.
5. **A proof that fails or is missing** leaves the next link at the old pin. The line does not wait for a pin.
6. **The verdict names every pin with its first generation,** and a dated note here says what came in.

If a fault shows up after such a change, the next link goes back to the pin before by another permit.

## Back

- **Before LO has sealed a generation:** LM's link 3 is claimed from A-855 at LM's pin and under LM's permit. That pin asks whether a link of LO went on from there. If LO's link 1 got further than its claim, it must have stopped for good and be closed (`run_control.py close`). One that was only paused cannot be closed; its folder is moved away, with a dated note here.
- **Once LO's link 1 has sealed its first generation,** a person puts `LM-REVOKED` beside the links.
- **After that,** back to six players or to today's forward by a table that `continues` from LO's last sealed link.
  - **Note of 2026-12-25, before LO's first claim: this table is not called `LN`.** LM's record keeps that name for the way back to today's forward, and it holds for a way back from a link of LM. The packer sorts the links by name and takes the last one for the newest. `LN` comes before `LO`, so it would look at LO's ended link and no longer pause for a slow line. That costs pace and no data.
  - **It gets a name that comes later in the alphabet than all names used before it,** and what follows it (`LP` or a bridge) a still later one, by a dated amendment.

## What follows after A-2175

[LP](2026-12-24-rl-long-line-after-2175.md) (a record of its own) says what the line does when its table or its growth ends. **The two meet in three places:**

- **LP's parent.** Its table names LM's link 13. When LO runs, that is LO's link 11, by the dated amendment that LP's record provides for. The bridge from A-975 begins at `LO-01`, the one from A-1455 at `LO-05`.
- **Faster loops.** What leaves games, rows, training and readings as they are (LP's "blocks", if that is proven) may come in under [the rule for later pins](#later-pins). The leaf cache and two lanes need the table that LP describes.
- **The disk plan** is LP's.

## Registered values

They stand in `scripts/runs/lo.py`, which takes LM's table and changes the name, the record, the parent and the number of links. A test compares the table with this block, and the claim refuses when they differ.

| value | registered |
| --- | --- |
| `name` | `"LO"` |
| `record` | `"docs/experiments/2026-12-24-rl-long-line-newer-pin.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LM-02"` |
| `parent.line` | `"A"` |
| `parent.chosen_by` | `"continues"` |
| `base_settings.sims` | `100` |
| `base_settings.fast_sims` | `16` |
| `base_settings.collect_procs` | `6` |
| `base_settings.gumbel_leaf_cache_entries` | `0` |
| `base_settings.resign_threshold` | `-0.93` |
| `base_settings.value_search_weight` | `0.0` |
| `run_change.forward_form` | `"lean16_compiled"` |
| `chain.links` | `11` |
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

## Before the first claim

| Check | Where | Passed when |
|---|---|---|
| A tiny line by the real code goes on with more players, in two links | tests, CPU | only the number of players changes in the settings, every opening is played once, and the claim refuses a table that names another number for its base line |
| Training at the new pin and at LM's | two small generations at both pins, CPU | equal games, rows, nets, averages and optimizers |
| LO's claim on LM's running link, as if its newest generation were the last | CPU | every check passes, and no setting changes |
| The compiled forward plays its known games at the new pin | the card, about six minutes, in the hold after A-855 or in an earlier one | generation 533 gives the digest of FK's cells |
| Today's forward plays its known games | the claim's identity collect | equal games |
| Room | the claim | about 128 GiB |

**If the known games differ, LO is not claimed** and LM's link 3 runs.

## What ends LO

A reading below its limit, the last link, the end of the nine days (counted from **LL's** first claim), `LO-REVOKED`, a stop that `close` does not allow, or a failing compiled forward, each as in LM's record. Whether LM's forward pays is LM's own reading and is not asked again here.

## A reading's cells beside other jobs on the card

**Note of 2026-12-25, before any reading of the line.** Jobs of another project now take nearly all of the card's memory for some minutes at a time, several times a day. LL's record says [what the supervisor does then](2026-12-23-rl-scratch-long-line.md#pauses-refusals-and-failures). It says nothing about the cells of a reading. This is what the driver does with them:

- **No cell starts while such a job holds the card.** The driver asks again every minute, for as long as it takes.
- **A cell that breaks off counts for nothing.** It is put aside whole and played anew from its first game, on the same openings and with the same seed. None of its games is kept, and nothing reads them. So no game can drop out because it was long, or because it was lost.
- **New: a try that breaks off beside another job is not counted.** The driver gives a cell up after three failed tries. At 256 searches the reading is then UNREAD, and the next one comes 120 generations later. That limit was meant for faults of our own, and for those it stays.
- **How the driver knows:** it looks who holds the card, four times a minute and again after a failure. Its own cells, `nvidia-smi` and a verify with the card hidden are no other job. It also looks in the failed cell's log for a lack of memory. A cell needs about a quarter of the card, so alone it cannot run out.
- **After five such tries of one cell it writes an alarm** and goes on trying.

No net, opponent, opening, search or limit changes. Both sides play by counts and not by the clock, so a slow cell is worth the same as a fast one.

## Confounds

- **The code changes at A-855,** and maybe later. The proofs above are for that.
- **With eight players the games are other draws from A-856 on.** The recipe is the same, so no step in strength is expected. A step would stand in the reading of day two and could not be told apart from growth.
- **The time of a generation changes for other reasons too.** Generations of LM and LO do not run beside the same other jobs, so their ratio measures neither #2199 nor the players. P8 is the measurement for those.
- LL's own [confounds](2026-12-23-rl-scratch-long-line.md#confounds).

## Budget and recovery

About nine to ten hours a link, as LM. To day two 10 GPU hours from A-855 and the panel; to day four 40 more and its panel. Recovery is [LL's](2026-12-23-rl-scratch-long-line.md#recovery): every link's end seal is a point to go back to.

## The start on 2026-12-25

The coordinator ran the change of line. The pin is `c099c9813`: main after the merge of this record and of #2199.

**The change**

| Time | What |
|---|---|
| 12-24, 23:37 | in the gap between LM's two links, the compiled forward plays its known games at the new pin: the digest and the 74,258 rows of FK's cells |
| 12:18 | A-855 is sealed, and LM's link 2 with it. Its verify begins and runs beside LO |
| 12:19 | LO's link 1 is claimed; 127.8 GiB were needed and 175.5 free |
| 12:23 | the identity collect has played the same games with today's forward |
| 12:25 | A-856 begins |
| 12:32 | A-856 is sealed. All six processes ran 7 of 7 programs compiled, which were made in 93 s. The optimiser and the average went on from A-855's step |
| 13:12 | LM's link 2 is verified |

- **Less than eight minutes without a generation,** against 37 at the change from LL to LM. The known games were asked before, and the verify no longer holds up the next link.
- **`LM-REVOKED` lies beside the links** since 12:34, so LM's link 3 can no longer be claimed.
- **The recipe shows no change** in the first 21 generations: 0.99 to 1.02 times the fork's evaluator calls a move, at least 99.87% of the full rows with exactly 100 visits, and 49 wrong resignations in 5,217 games that were played out as a check.
- **The collect now asks for 9.4 GiB on the card instead of 21.2,** with the same six players (#2193).

**The first generations: no gain in speed can be seen yet**

| | LM, A-836 to A-855 | LO, A-864 to A-868 and A-871 to A-876 | LM − LO |
|---|---|---|---|
| Generations | 20 | 11 | |
| From seal to seal, mean | 299 s | 295 s | 4 s [−6, 15] |
| The same, median | 301 s | 292 s | 9 s |
| Until all six processes have their net | 22.5 s | 25.7 s | −3 s |
| From there until all six processes have ended | 184 s | 177 s | 7 s |

- **This is no measurement of #2199.** Its author expects 3 to 20 s a generation. The interval holds most of that range, and it also holds no gain at all. It takes the generations as independent, and LM's neighbours resemble each other, so it is somewhat too narrow. LM's whole link 2 had a median of 289 s.
- **The gain is not steady.** The five generations before A-869 took 291 s each, the six after A-870 took 298 s, as long as LM's twenty.
- **Other work of ours beside the line costs more than the gain that is looked for.** A job took 323 to 345 s in A-860 to A-862, with the verify and side jobs beside it, and 269 to 280 s in A-864 to A-866. That is up to about 60 s a generation, from three generations against three, chosen after looking. How much of it is the verify's is not known. Since 13:32 only one thread of side jobs is allowed.
- **The ten generations that are left out were chosen after looking.** With A-863, which ran beside the verify for only 97 of its 308 s, the difference is 2 s. All of them are in [first-generations.json](2026-12-24-rl-long-line-newer-pin/first-generations.json).

| Left out | From seal to seal | Why |
|---|---|---|
| A-856 | 855 s | with the claim, the identity collect and the making of the programs |
| A-857 to A-863, without A-859 | 320 to 366 s | the verify of LM's link 2 ran beside them until 13:12, and other side jobs of ours. The verify took 54 minutes, where link 1's took 29 |
| A-859 | 549 s | also beside the verify. Most of the loss, about 160 s, is slow games (slowest player 374 s), and the cause of that is not known: its neighbours ran beside the verify too and were not slowed like that. Its window was copied in 33.8 s instead of about 5; that is likely the verify, which was reading the disk |
| A-869 | 1,243 s | the card was lent out from 13:40 to 13:53. The job itself took 284 s |
| A-870 | 903 s | **the games were as fast as ever** (slowest player 185 s, all rows written by 14:03:57). After them everything was slow: 201 s until the player processes had ended (usually about 3), 197 s to build the trainer (2), 86 s from there to the updates (5), 181 s for the updates (41) |

- **A-870 was likely slowed by a job of another project on the card; this is not shown for all of it.**
  - **During the updates it fits a measurement:** in the second half of them the card's own clock shows 63 s for the forward, against about 7 normally.
  - **The coordinator saw such jobs on the card** at 13:47, from 13:50 to 13:53, and at 14:15 in a run that had begun at about 14:13. They took nearly all of its memory each time. These sightings were made by hand and stand in no log.
  - **From 14:04 to 14:13 nobody looked.** The checks at the start of A-870 and of A-871 (14:15:46) found the card free.
- **With all of that the twenty generations after A-856 took 398 s each** (133 minutes, 16 of them for the pause and the resume). That is the pace that counts for the calendar. The two slow ones cost about 14 minutes together.

**The first resume of the line with the audits side by side** (after the pause, with 13 sealed generations)

- **142 s from the record of the attempt to its first job,** 157 s from the driver's decision. LL needed 260 s with 12 sealed generations and 1,039 s with 41, also counted from the record, when one process audited them one after another.
- **The eight processes had finished after about 32 s.** For the other 110 s only the supervisor worked, on one thread. By the code it then compares the identity collect and reads the inherited lineage in full twice, the parent's originals and the copies (24,825 files, 11.4 GiB each). The samples fit that: it read 17 GiB from the disk in the last 90 s.
- **What a resume near the end of a link takes cannot be said from this one.** Most of the 13 generations were still in memory: these hold 7.0 GiB, and the eight processes read 1.5 GiB from the disk. After a hundred generations most will not be in memory.

## Verdict

Open. The first of the two readings lets the line go on.

### The reading at A-975

**+128.3 Elo [107.4, 149.2] at 256 searches: the line goes on (2026-12-26).** The nets 972–975 minus the fork's 492–495, on 1,600 openings with both colours, both sides against the same Stockfish. Read by [LL's rule](2026-12-23-rl-scratch-long-line.md#the-rule), which was not changed.

| Searches | Stockfish's nodes | Score of 972–975 | Score of 492–495 | Gain in Elo | Limit |
|---|---:|---:|---:|---:|---|
| **256, decides** | 2,048 | 0.504 | 0.327 | **+128.3 [107.4, 149.2]** | +40, passed |
| 100 | 768 | 0.600 | 0.440 | +113.1 [92.3, 133.8] | none |

- **No cell is missing,** 64 cells with 12,800 games. Counted a second time from the games' own results, the scores and gains are the same.
- **The four blocks** at 256 give +129, +136, +147 and +101, at 100 searches +95, +143, +116 and +99.
- **The pilot** took 768 nodes at 100 searches (score 0.574). At 256 the 1,536 nodes were too weak (0.594, above the band), so it took 2,048 (0.466).
- **That is 189 Elo ± 31 for each e-fold of generations** at 256 searches, and 166 ± 31 at 100 [calculated]. The fit before was 158 ± 34.
- **Both hypotheses had [forecast](2026-12-23-rl-scratch-long-line.md#what-vps-verdict-adds) less:** the logarithm +108 [85, 131], a dying rate at its best fit +66 [52, 80]. The logarithm fits. The dying rate at its best fit does not, but a slower one does: of any length that fitted before, they gave +94 [29, 256].

**What it does not say**

- **A pass is no confirmation of the logarithm.** LL's record fixed that beforehand.
- **It is no independent second sign.** The nets 612–615 [read high](2026-12-24-unit-link.md#nets-612615-minus-492495) over the same four nets of the fork. If these four are weak for their age, both readings are too high for that reason. LL's record [expected the opposite](2026-12-23-rl-scratch-long-line.md#confounds): these four had read high over line F, and then the reading here is about 5 too small. Which of the two holds is not known.
- **If 972–975 are lucky nets, the next reading pays for it,** because it counts from them.

**What follows:** link 2 was claimed at 02:03, after the tests of that night. The next reading is due at A-1455, with the limit +30 over the nets 972–975. The larger net of [run CU](2026-12-24-catch-up-larger-net.md#verdict) is not due, because the reading is above +70.

**Evidence.** [`reading-a-975.json`](2026-12-24-rl-long-line-newer-pin/reading-a-975.json) holds the decision file, the result of every cell, the hashes of its games and the four blocks. The files themselves are in the bank `LONG-LINE-LO-20261224`, outside the repository. The sha256 of `reading-a-975.json` is `eb3082bcd13bf8c1077c1bd88b3dfa7f1540a253b04e6025d77a387354b2d8e6`.
