# 2026-12-24 · LM · The long line goes on with the compiled forward

**Registration. Not launched.** This record must be merged before the first claim. A coordinator who did not write it starts the run.

**Note of 2026-12-24: LM runs since 13:40.** It was claimed from the end seal of LL's link 1 at A-615, with the values below. [What the change took, the first generations and a correction](#the-start-on-2026-12-24) stand at the end.

**Note of 2026-12-25: link 1 is sealed at A-735. The compiled forward PAYS by the registered reading of the speed, and both looks at link 1's answers are GOOD.** [The numbers](#link-1-the-speed-at-a-735-and-the-answers-so-far) stand at the end. No reading of strength is due before A-975.

**Note of 2026-12-26: the reading at A-975 is made, and [the line goes on](2026-12-24-rl-long-line-newer-pin.md#the-reading-at-a-975).** By then it ran as LO.

**Note of 2026-12-24, before any reading of the line:** from A-855 on the line may go on as [LO](2026-12-24-rl-long-line-newer-pin.md), with the same recipe and readings at a newer pin. LM then ends at the seal of its link 2 without a closing reading. If LO is not ready, LM's link 3 runs. `LN` stays the name of [the way back](#back-to-todays-forward) from a link of LM. From a link of LO that table [needs a later name](2026-12-24-rl-long-line-newer-pin.md#back).

**Note of 2026-12-25: so it came.** LM's link 2 is sealed at A-855 and verified, and [LO runs since 12:19](2026-12-24-rl-long-line-newer-pin.md#the-start-on-2026-12-25). LM claims no further link and ends without a closing reading.

**Amended on the same day:** [the speed is read in quiet hours, and the answers are looked up after play](#amendment-2026-12-24-the-speed-is-read-in-quiet-hours-and-the-answers-are-looked-up-after-play).

**Note of 2026-12-25, before any reading of the line:** [UL](2026-12-24-unit-link.md#nets-612615-minus-492495) has played the nets 612–615 against Stockfish beside the fork's 492–495, on other openings than the readings: +79 Elo [43, 114], where the logarithm gives +34 and the dying rate +28.
It decides nothing here, and both limits stay. The reading of day two uses the same nets 492–495: if they are weak for their age, both numbers are too high for the same reason. LL's record [expects the opposite](2026-12-23-rl-scratch-long-line.md#confounds), about 5 Elo of luck in these four nets; then both are about 5 too small. The same cell puts the SL base 483 Elo [440, 527] ahead of the nets 612–615, provisionally (537 [491, 583] when read at a single opponent).

**What this is about.** [LL](2026-12-23-rl-scratch-long-line.md) lets the scratch main line run alone for days, to see whether its strength keeps growing. [Run FK](2026-12-24-compiled-forward-clock.md) has shown since that whole generations of
self-play are faster when torch compiles the network (`--forward-form lean16_compiled`). LL allows no change on the way, so it ends at the seal of its first link, A-615, and LM goes on from there with the compiled forward.

- **One change:** how the network runs in self-play. No change of the recipe, the seeds, the openings, the searches or the training.
- **The games do become others.** The compiled network rounds differently, so searches with close scores choose other moves. Its answers are closer to the exact network than today's ([FC](2026-12-24-compiled-forward.md#verdict)).
- **LM takes over LL's question.** The fork (A-495), the generations that count, both readings with their limits, the openings and the opponents are LL's. Day two still compares the nets 972–975 with 492–495.
- **Expected gain:** about 1.2 times as many generations a day.

## Decisions of the coordinator

Made on 2026-12-24, before any reading of either line:

- **LL ends at the seal of link 1 without a closing reading,** because LM takes over its fork and its registered panel comparison (972–975 against 492–495). It ends for a faster forward and not for a result.
- **LM starts at A-615.** If its code is not proven when link 1 ends, the line waits up to three hours. After that LL's link 2 runs, and LM can start at a later change of link only with a changed record.

## Hypothesis, control and yardstick

- **The question about strength is LL's,** with its hypotheses, [its yardstick](2026-12-23-rl-scratch-long-line.md#deciding-yardstick) and [its rule](2026-12-23-rl-scratch-long-line.md#the-rule): the gain at 256 simulations, below +40 on day two or below +30 on day four the line ends. The control is the fork itself.
- **The hypothesis about speed:** a generation of LM takes about 1/1.2 of the time of one of LL. FK measured 1.259 [1.118, 1.411] for whole generations. The gain was smaller when other jobs used the processor (about 1.19 in the two pairs with more load, 1.33 in the two with less), because the compiled forward leaves the card waiting for the processor.
- **The speed decides nothing about strength,** and a reading says nothing about the forward: there is no second line without it.

| Reading | When | Compares | Goes on from |
|---|---|---|---|
| Day two | after LM's link 3 (A-975) | 972–975 with the fork's 492–495 | +40 at 256 |
| Day four | after LM's link 7 (A-1455) | 1,452–1,455 with 972–975 | +30 at 256 |

**The commands** are [LL's](2026-12-23-rl-scratch-long-line.md#commands), with a link of LM as `R`. The deciding one:

```bash
python scripts/run_reading.py decide --run R --bank B --out O --end-sha256 E --decision-out O/decision.json
```

The matches play both sides with today's forward, as in every panel before. So the switch cannot give one side of a reading another arithmetic.

## The line

| | LL | LM |
|---|---|---|
| Starts from | A-495, VP's last generation | A-615, the last generation of LL's link 1 |
| Network in self-play | the loaded net | **rewritten and compiled by torch** (`lean16_compiled`) |
| Links | 14 of 120 generations | 13 of 120 generations, so both end at A-2175 |
| Days | nine from the first claim | the same nine, from **LL's** first claim |
| Everything else | | the same |

Everything LL's record says about [links](2026-12-23-rl-scratch-long-line.md#links), [stops](2026-12-23-rl-scratch-long-line.md#live-proofs-and-stops), [pauses](2026-12-23-rl-scratch-long-line.md#pauses-refusals-and-failures) and [disk](2026-12-23-rl-scratch-long-line.md#disk) holds here too, under the name LM.
**Nothing else may be changed on the way.**

**Note of 2026-12-24, before any reading of the line:** what follows A-2175, or an earlier end, stands in [a record of its own](2026-12-24-rl-long-line-after-2175.md). It changes nothing in LM. It gives the closing reading a use: from +30 on the line goes on unchanged as LP, below that single changes follow.

### Registered values

They stand in `scripts/runs/lm.py`, which takes LL's table and changes five entries: the name, the record, the parent, the forward and the number of links. A test compares the table with this block.

| value | registered |
| --- | --- |
| `name` | `"LM"` |
| `record` | `"docs/experiments/2026-12-24-rl-long-line-compiled-forward.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"LL-01"` |
| `parent.line` | `"A"` |
| `parent.chosen_by` | `"continues"` |
| `base_settings.sims` | `100` |
| `base_settings.fast_sims` | `16` |
| `base_settings.collect_procs` | `6` |
| `base_settings.gumbel_leaf_cache_entries` | `0` |
| `base_settings.resign_threshold` | `-0.93` |
| `base_settings.value_search_weight` | `0.0` |
| `run_change.forward_form` | `"lean16_compiled"` |
| `chain.links` | `13` |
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

## Live proofs of the forward

- **Each process checks its compiled network before it plays,** on 512 positions against the exact network. Above the limits it plays nothing ([where they come from](../simple_rl_loop.md)).
- **Each generation's audit reads which form every process ran,** that nothing fell back to uncompiled code, and that every batch size has its program. Another form than the registered one rejects the generation. The sealed row keeps the largest differences from the exact network.
- **All of LL's proofs stay as they are.** On FK's eight sealed collects they pass for both forms: 0.993 to 1.007 evaluator calls a move against the fork (allowed 0.8 to 1.25), and 99.87 to 99.90% of the full rows with exactly the line's visits (at least 95%).

## What ends LM

- **A reading below its limit,** the last link, the end of the nine days, or `LM-REVOKED`, as in LL.
- **A stop of a link** that `close` does not allow, as in LL.
- **The compiled forward fails:** its check before play refuses twice in a link, or an audit finds another form. Then the line [falls back](#back-to-todays-forward). Since the [amendment](#what-follows-from-a-fault) also: the answers in play are wrong in two generations in a row.
- **It does not pay.** Replaced by the [amendment](#amendment-2026-12-24-the-speed-is-read-in-quiet-hours-and-the-answers-are-looked-up-after-play), because it could not fail on a quiet machine. The first rule was: if the median time of the generations 616–735 is not below that of LL's 496–615, the coordinator decides at the change of link whether the line falls back. A shorter look does not count, because the machine's other work changes from hour to hour.

### Back to today's forward

**A new link with the switch off.** Never within a link, and never by itself.

- **Before LM has sealed a generation:** LL's link 2 is claimed from A-615, at LL's pin and under LL's permit. LL's record then goes on as if LM had not been. If LM's link 1 got further than its claim, it is closed first. LL's pin does not know LM and asks for neither.
- **Once LM's link 1 has sealed its first generation,** a person puts `LL-REVOKED` beside the links. LL's pin would otherwise let LL's link 2 go on from A-615 a second time.
- **After that:** a table `LN` whose parent is the last sealed link of LM, with `forward_form` `module` and everything else as here. It needs its values and a dated note in this record, and no new code: the tests walk this way back too. A link that stopped is closed first, for the causes that LL's record allows and for the pin of LN's first link.
- **A link that made no generation is passed by,** once it is closed, and LN goes on from the link before it. That is the likely case, because the programs are made once in every link: a network that no longer compiles stops there. The tests walk this case.

The readings go on across this change as they do across the first one. The verdict names both changes with their generations.

## Before the first claim

| Check | Where | Passed when |
|---|---|---|
| A tiny line by the real code: LL, two links of LM, back to today's forward | tests, CPU | each link goes on from the one before, a failed job resumes, and a collect with another form is rejected |
| Training is the same at the new pin as at LL's | two small generations at both pins, CPU | equal rows and equal weights |
| The compiled forward plays its known games at the new pin | the card, about six minutes, in the hold at the end of link 1 | generation 533 gives the digest of FK's cells F0 and `again` |
| Today's forward plays its known games at the new pin | the claim's identity collect, as in every claim | equal games |
| Room | the claim | what it works out itself, about 125 GiB |

**Done on 2026-12-24, before the merge:**

- **The tiny line passes.**
- **Training is equal.** Two generations of six games with the line's own architecture and recipe, from the same random weights: the same games and rows, and the same net, optimizer and average after both. The CPU shows this for the code that both pins share. It cannot show it for the card.
- **LM's checks at the claim pass on LL's running link,** as if its newest generation had been the last. The only setting that changes is `forward_form`.

**What follows from the checks:**

- **If the known games differ, LM is not claimed.** LL's link 2 runs instead.
- **The hold costs no reading of sealed generations,** because it lies between two links and no link is resumed.

## Disk

- **The programs** of the compiled network take about 0.6 GiB a link, at most 2. They are made once a link, in about a minute and a half, and are no part of the seal. They may be deleted when a link is sealed.
- **LM's second claim needs room that LL's link 1 holds.** The packer now takes both names (`--name LL,LM`) with one archive and one set of books. So LL's link 1 is thinned by the registered rule: once it is verified and LM's link 1 has its copy, all generations but its last two go. Nothing is deleted before the coordinator has allowed it.
- **The training rows of generation 576 and later stay on the run's disk** (`--rows-from 576`), because a catch-up test of a larger net is to read 576 to 975. The coordinator decided this on 2026-12-24. Everything is on the external drive as well.

## Confounds

- **The forward changes at A-615,** a quarter of the way to day two. If it changed the strength of the net, that would stand in the reading of day two and could not be told apart from growth. Nothing points to it: FK's four pairs show no difference in draws, length, entropies or wrong resignations beyond chance.
- **The code changes with it.** LM runs from a later pin than LL's link 1. The checks above are for that.
- **The time changes for other reasons too.** Generations of LL and LM did not run beside the same other jobs, so their ratio is no measurement of the forward. FK is.
- LL's own [confounds](2026-12-23-rl-scratch-long-line.md#confounds).

## Budget

On a quiet machine about ten hours a link instead of 12, at 1.2. To day two 30 GPU hours from A-615 and the panel; to day four 40 more and its panel.

## The start on 2026-12-24

The coordinator ran the change of line. The pin is `f865790e8`: main after the merge of this record and of two more pull requests, of which only #2191 changed code (the supervisor's `verify` command).

**The change**

| Time | What |
|---|---|
| 13:09 | A-615 is sealed, and LL's link 1 with it |
| 13:33 | that link is verified. The card was idle until here |
| 13:39 | **the compiled forward plays its known games at the new pin:** the digest and the 74,258 rows of FK's cells, every program from the disk |
| 13:40 | LM's link 1 is claimed; 124.7 GiB were needed and 169 free |
| 13:44 | the identity collect plays the same games with today's forward |
| 13:46 | A-616 begins |
| 13:52 | A-616 is sealed. All six processes ran 7 of 7 programs compiled, without a break. The optimiser and the average went on from A-615's step |

- **37 minutes without a generation,** 24 of them for the verify of LL's link. From LM's link 2 on, a verify runs beside the next link (#2191).
- **`LL-REVOKED` lies beside the links** since A-616 was sealed, so LL's link 2 can no longer be claimed.

**The first generations**

A-617 to A-630 against LL's last twenty, A-596 to A-615. A-616 is left out because it also made the programs, in 86 s. LL's last twenty and not its whole link, because LL itself had become faster on that day: about 440 s a generation until 08:36, about 345 s from 11:19 on. The cause
is not known. The games and the training both became faster, so it was not the recipe.

| | LL, A-596 to A-615 | LM, A-617 to A-630 | LL / LM |
|---|---|---|---|
| From seal to seal, mean | 347 s | 287 s | **1.21** [1.15, 1.27] |
| The same, median | 344 s | 279 s | 1.23 |
| Generations a day at that pace | 249 | 301 | |
| Collect, mean | 273 s | 201 s | 1.36 |
| – until all six processes have their net | 4 s | 23 s | |
| – from there to the last game | 270 s | 178 s | 1.52 |
| Training and everything else in the job | 69 s | 80 s | 0.85 |

- **The gain is the expected one,** about 1.2 times as many generations a day. Without breaks and changes of link, that is.
- **The interval is too narrow.** It takes the generations as independent, and they are not: LM needed 310 s a generation between 14:06 and 14:37 and 268 s after that. With that dependence it is about [1.10, 1.32].
- **The start of the compiled net costs 19 s in every generation,** about 7% of it. Hardly a game is played in that time. So the games themselves run 1.5 times as fast, and the collect 1.36 times.
- **The rest took 12 s longer than in LL's last hours, most likely because of other work on the machine and not because of the new pin.** It is the start of the job, the loading of the window, the updates and the readings after them; the forward has no part in those.
  - **The code of the loading, the updates and the readings does the same with LM's settings at both pins.** What was added there is switched off, and the test above found equal weights. In the packer's pause (below) the loading alone took 17 s against 11 s.
  - **The start of the job does cost about half a second more at the new pin:** the GPU gate now looks at all processes a second time after it has passed.
  - **LL alone varied far more:** between 62 and 200 s in its one link. Its last two generations, A-614 and A-615, already took 82 and 95 s, while the twenty-four before them took 62 to 72 s.
  - **The best values that LM reached in each part add up to 66 s, LL's to 62 s.** So the pin explains at most about 4 s. That is a rough bound: it assumes that the machine was as quiet in LM's best moments as in LL's.
  - **The packer is not enough as a cause.** It paused from 14:37 to 15:00, and in the five generations of that pause these parts still took 78 s. What the other jobs on the machine did was not recorded.
- **These numbers decide nothing.** Whether LM pays is decided by [the median of the whole link](#what-ends-lm), 616–735 against LL's 496–615. That has become a weak test: LL's median is 437 s from seal to seal, because of its slow hours, and LL's own last twenty would pass it with today's forward. The [amendment](#amendment-2026-12-24-the-speed-is-read-in-quiet-hours-and-the-answers-are-looked-up-after-play) below takes its place.

The seconds of every generation are in [first-generations.json](2026-12-24-rl-long-line-compiled-forward/first-generations.json).

**Correction to [Back to today's forward](#back-to-todays-forward).** It says of the way back before LM's first sealed generation: "If LM's link 1 got further than its claim, it is closed first." That was wrong. `run_control.py close` takes only a link that stopped for good or whose hours are over, and that way
back needed no close: LM's supervisor is ended, and LL's link 2 is claimed at LL's pin, which does not know LM. The case is past, since A-616 is sealed. What the section says about a later way back is right.

## Amendment, 2026-12-24: the speed is read in quiet hours, and the answers are looked up after play

**Written before the reading at A-735, while LM played its first generations.** Two checks change. The recipe, the readings of strength and their limits do not, and nothing changes in the running link.

**Completed on the same day after the review,** when LM had sealed A-649. New are the reading over all hours, the longer hold for a second reading, what follows from two faults in a row, and who looks whether the check still runs. No limit was changed.

### The speed

**The first rule could not see that the gain is gone.** LL's median over 496–615 is 425 s, most likely because of other work on the machine: all parts of a generation became faster together in the minutes in which another long job ended. In quiet hours the same forward took 336 s.
So LM would have passed without any gain on a quiet machine, and could have failed with a good one on a busy machine.

**This rule takes the place of "It does not pay" under [What ends LM](#what-ends-lm):**

- **A generation is quiet** when its own training, and that of the generations right before and after it, took at most 140 ms an update. Both lines train the same net by the same recipe, so this time shows how busy the machine was. It sorts the hours; it corrects no single generation.
- **It pays** when the median time of LM's quiet generations (`ns`, the job alone, not from seal to seal) is at least 1.10 times as fast as that of LL's, which is 336.0 s. So the limit is 305.5 s.
- **It does not pay** when the median is above the limit. Then the coordinator decides at the change of link whether the line falls back.
- **With fewer than 20 quiet generations of LM all its generations are read, quiet or not.** Other work on the machine can only make a generation slower. So if the median of all of them is at or below 305.5 s, it pays. If it is above, nothing follows, because the busy hours may be the cause.
- **Otherwise it is not read.** That is no pass. The coordinator then holds our own side jobs for 30 generations in a row of the next link, about two and a half hours, and reads it at that link's end (`--last 855`). Thirty give 28 quiet ones if all goes well, so two busy ones among them do no harm. If it cannot be
  read then either, the verdict on the speed is "unread", and the coordinator decides at that change of link whether the line falls back.

```bash
python scripts/line_pace.py --before LL/line.log --after LM/line.log --last 735
```

`LL` and `LM` are the folders of the two lines' drivers. The words are `PAYS`, `DOES NOT PAY` and `NOT READ`. A generation whose time the supervisor could not know (`"ns": null`) stands in no median. Its training was timed, so it still says whether its neighbours were quiet.

**Where the numbers come from.** All of them come from LL's log and from FK:

| Quiet up to | LL's quiet generations | Their median |
|---|---:|---:|
| 136 ms | 15 | 335.3 s |
| 138 ms | 21 | 336.5 s |
| **140 ms** | **25, from A-585 to A-612** | **336.0 s** |
| 145 ms | 28 | 336.5 s |

- **The neighbours are asked** because one generation alone may train fast in a busy hour: A-509, A-510, A-572, A-575 and A-578 trained at 138 to 144 ms and took 355 to 393 s.
- **1.10 times** lies between no gain and what FK measured, 1.259 [1.118, 1.411]. FK gained 1.33 in its quieter pairs and 1.19 in its busier ones. So a line that gains only 1.10 in quiet hours gains almost nothing in busy ones.
- **The check can fail:** LL's log read against itself gives `DOES NOT PAY`.
- **If the training itself has another speed at LM's pin,** the check errs on the safe side. Slower training leaves no generation quiet, and the word is `NOT READ`. Faster training lets busier hours in, and they only make LM look slower.

**Known when the limits were set:** the generations 616–623 took 252 to 316 s, A-616 with the making of the programs 369 s. They trained at 144 to 178 ms an update, so none of them is quiet.

**Known when the reading over all hours was added:** the generations up to A-649. One of the 34 was quiet, so the first form of this rule would probably have stayed unread. Their median is 292 s, and the new part would say `PAYS` if it were read there. So `PAYS` was the likely word when it was written. Two things keep it a check:

- **It can still fail.** The median of 120 generations needs about 60 at or below 305.5 s, and there were 23. If the gain were lost from here on, there would hardly be another one: the fastest of LL's 120 took 330.8 s.
- **The limit is the old one,** from LL's quiet hours. LL itself could not pass it in any hours.

**What it does not show:** what the forward alone does. The code changed with it ([Confounds](#confounds)), and FK is the measurement. The making of the programs, 86 s once a link, is less than a second a generation and is left out.

### The answers in play

**What was missing.** Each process compares its network with the exact one before its first game: on 512 opening positions, by means. A fault that comes later, or only in positions with few men, or in few answers, would show in no check of the line.

**The sealed rows hold the answers.** `scripts/sealed_answers.py` draws about 720 searched positions and 1,900 leaves of a sealed generation. It builds their boards again from the games and computes them with the exact network on the CPU, in about 40 seconds with two threads.

| Distance from the exact network | Compiled forward, seen | Today's forward, seen | Net of a generation earlier | Allowed, compiled | Allowed, today's |
|---|---:|---:|---:|---:|---:|
| moves' probabilities, mean | 0.0011–0.0014 | 0.0066 | 0.040 | 0.0035 | 0.012 |
| W − L, mean | 0.0006–0.0013 | 0.0039–0.0044 | 0.020–0.027 | 0.003 | 0.010 |
| moves' probabilities, largest | 0.007 | 0.027 | 0.15 | 0.10 | 0.20 |
| W − L, largest | 0.008 | 0.032 | 0.16 | 0.05 | 0.15 |

- **Seen** are readings of this program: LM's A-617, A-618, A-621, A-622, A-625 and A-631 and FK's F at 533 to 535; for today's forward LL's A-600; the older net is A-621 against the net of A-619 instead of A-620.
- **The rounding differs from net to net.** By the check before play, A-617 was the furthest off of LM's first 20 nets in W − L. In play its mean was 0.0013, nearly twice that of A-618. The limit is more than twice as wide.
- **If one answer in 500 is lost** (the search stores it as a draw), one look shows it with 97% probability.
- **It reads the first generation it finds of every link, and then one in 24.** The form that the collect says it ran decides which limits hold. A form without limits is not checked, and that is said.

#### What follows from a fault

Nothing stops by itself. The coordinator reads the next sealed generation too (`--generation`). A single fault is looked into and noted here. **Two in a row count as "the compiled forward fails"** under [What ends LM](#what-ends-lm), and then:

1. **The line is held at once** (`LM-HOLD`). The generation in play ends, and no other begins. It does not play on to the end of the link.
2. **The first bad generation is looked for,** backwards with `--generation`. That reads any link of the table, also while the line is held.
3. **`LN` starts from no generation later than the last good one.** Today's code offers one such start: the sealed end of the last link without a bad generation (LL's link 1, A-615, as long as LM's own link 1 is not whole). `close` does not know this cause, so it is the kind of stop that
   [LL's record](2026-12-23-rl-scratch-long-line.md#recovery) describes. A dated amendment here says what was wrong, the link's supervisor is ended, and its folder is moved away. That loses the good generations of the link as well. The amendment may instead name a change of the code that lets `close` end the link at its last good generation.

#### How it runs beside the line

Nothing is installed in the line's folders or in its pin. It needs a checkout of its own, with the extensions built for a Python whose torch has no CUDA, and a folder `B` of its own:

```bash
(while :; do CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 nice -n 19 python -B scripts/sealed_answers.py --links DIR --name LM --books B || exit; sleep 300; done)
```

- **It is silent when all is well** and leaves its numbers in `B`. It ends at a fault (3) or when it could not look (2), and the end is the signal. The loop passes that code on. When the line goes on under another table, it is started again with that name.
- **A loop that has died is just as silent.** So the coordinator looks at the newest file in `B` at every change of link, and after a restart of the machine or of his session. If it is more than 25 generations older than the newest sealed one, the loop does not run and is started again.
- **It opens the run's files for reading only,** does not use the card, and waits while `LM-HOLD` or `CPU-QUIET` lies beside the links.

## Link 1: the speed at A-735, and the answers so far

Read on 2026-12-25 by [the amended rules](#amendment-2026-12-24-the-speed-is-read-in-quiet-hours-and-the-answers-are-looked-up-after-play), which were not changed since.

**The seal and the gap.** Link 1 was sealed with A-735 on 12-24 at 23:32 (end seal `7dff4a15a6eaee768db28d2381598b3744f7e03a34b73e7f37a2af009c8d502d`), and the line then stood still until link 2 was claimed at 02:23, while the check of LO's known games, [UL](2026-12-24-unit-link.md), [E0](2026-12-24-early-lc0-nets.md) and [P8](2026-12-24-player-count.md) had the card.

### The speed: PAYS

```
before: 120 generations, 496 to 615; quiet 25, median 336.0 s; all whose time is known 120, median 424.7 s
after : 120 generations, 616 to 735; quiet 14, median 251.6 s; all whose time is known 120, median 283.4 s
PAYS: 283.4 s over all hours against 336.0 s in quiet hours, 1.185 times as fast; the limit is 305.5 s (1.1 times)
```

- **It was read over all hours,** because only 14 generations of LM were quiet and 20 are needed. The rule allows that in this direction only: other work can make a generation slower and not faster.
- **94 of the 120 generations were at or below the limit.** LL's fastest one took 330.8 s.
- **In its 14 quiet generations LM took 251.6 s,** 1.34 times as fast as LL in quiet hours. They are too few to be the reading.
- **The line does not fall back for its speed,** and no hold of our side jobs is needed for a second reading.
- **`PAYS` was the likely word** when the reading over all hours was written, as the amendment says. It does not show what the forward alone does: the code changed with it, and FK is the measurement.

### The answers in play: two looks, both GOOD

| Generation | Roots and leaves | Moves' probabilities, mean (allowed 0.0035) | Largest (0.10) | W − L, mean, roots / leaves (0.003) | Largest (0.05) |
|---|---:|---:|---:|---:|---:|
| A-691 | 717 and 1,932 | 0.0011 | 0.005 | 0.0008 / 0.0008 | 0.008 |
| A-715 | 719 and 1,980 | 0.0012 | 0.006 | 0.0010 / 0.0008 | 0.006 |

- **No fault and no answer far off.** Both looks were made a second time for this note, with the same numbers.
- **The loop began at A-691.** Before that stand the author's readings, the last at A-631. Between those two nobody looked, and the check says nothing about generations that it did not read.

The seconds and the milliseconds an update of all 240 generations, and both looks, are in [link-1.json](2026-12-24-rl-long-line-compiled-forward/link-1.json).
