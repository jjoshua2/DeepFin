# 2026-12-23 · LL · Does the scratch main line keep growing when it simply runs for days?

**Registration. Not launched.** This record must be merged before the run starts. The code is on main already (#2114, #2126 and #2127), and the table with the registered values comes with this record. A coordinator who did not write it
reviews, merges and starts the run. The hypotheses, the yardstick, the limits and the forecasts were written on 2026-12-22 before VP's panel was read; [what VP's verdict adds](#what-vps-verdict-adds) stands in a section of its own.

**Note of 2026-12-24: LL ends at the seal of its first link, A-615, and [LM](2026-12-24-rl-long-line-compiled-forward.md) goes on from there.** It ends for a faster forward in self-play and not for a result: no reading of it was made, and it gets no closing reading. The coordinator
decided this before any reading. LM takes over the fork, both readings and their limits. If LM cannot be claimed in time, LL goes on with its link 2, and this note says so.

**Note of 2026-12-25: how far the SL base is, in this line's unit.** [UL](2026-12-24-unit-link.md#verdict) let the SL base, the nets 612–615 and the fork's 492–495 play the same openings against the same Stockfish.

- **The SL base is 483 Elo [440, 527] ahead of the nets 612–615** at 256 searches. **This is provisional:** it rests on a step between two opponents that failed its check by a hair. Read at a single opponent it is 537 [491, 583]. By this record's logarithm the line is level 50 days [23, 104] after A-615, or 71 [31, 159] at the single opponent; if the rate is dying, never.
- **This takes the place of "+800 in 250 to 470 days"** in the study that the fits below come from (`operations/BIG-LEVERS-20261222`). There a distance from direct matches was put into the law, which counts against Stockfish. The fits themselves are not touched.
- **The nets 612–615 read +79 [43, 114] over 492–495,** where the logarithm gives +34 and the dying rate +28. **It is no reading of this line and changes no limit.** [What it says and what it does not](2026-12-24-unit-link.md#nets-612615-minus-492495) stands there. The reading at 975 uses the same nets 492–495, so the two are not independent.

**Note of 2026-12-26: day two is read, and the line goes on.** +128.3 Elo [107.4, 149.2] at 256 simulations, where the limit was +40. The numbers stand in [LO's record](2026-12-24-rl-long-line-newer-pin.md#the-reading-at-a-975), because the line runs as LO by now.

**Note of 2026-12-29: day four is read, and the line goes on.** +67.3 Elo [46.9, 87.8] at 256 simulations, where the limit was +30. Since the fork it is +195.6 [174.5, 216.8]. The numbers stand in [LQ's record](2026-12-27-rl-long-line-whole-set.md#the-reading-at-a-1455), because the line ran as LQ by then. Both compare across a change of the recipe: from A-1336 on an older net plays.

**Note of 2026-12-30: the closing reading is made.** +51.1 Elo [30.6, 71.5] at 256 simulations for 1,455 to 2,175, where the forecasts [below](#the-closing-reading) are +61 ± 14 and about +1. The numbers stand in [LS's record](2026-12-28-rl-long-line-job-stays.md#the-closing-reading-at-a-2175). The line goes on unchanged as [`LV`](2026-12-29-rl-long-line-goes-on.md).

**What this is about.** The scratch loop trains a chess net from nothing but its own games. In the last days most of its time went into testing changes: from 12-18 to 12-21 the main line itself had about 14% of
the hours. Few of the changes helped. This run changes nothing. It lets the main line run alone for days and asks one question: does its strength keep growing as it has?

- **One line, no arm.** It continues line A, which [VP](2026-12-21-rl-scratch-vp-value-blend-and-deeper-search.md#verdict-on-2026-12-22) names as the next main line, with A's settings.
- **The control is the fork itself:** A's last four nets in VP, 492–495, played again in the same panel.
- **The outside anchor is Stockfish** at a fixed number of nodes, the same for both sides of a reading.
- **Two readings can end it:** one after about two days, one after about four. Passing them does not confirm that growth goes on: [a dying rate passes the first one more often than not](#deciding-yardstick), and about half of the possible dying rates pass both.

## Hypotheses

- **Growth goes on by the logarithm.** Each time the number of generations grows by a factor of e (an "e-fold"), the net gains 150 to 170 Elo at 256 simulations, as it has so far.
- **Alternative: the rate is dying.** The gain of each further generation shrinks towards nothing, and the line is close to its end strength.

**Both fit what has been played since generation 79.** Eight stretches of the main line, each read against Stockfish at 256 simulations:

| Generations (middle of the nets read) | Gain in Elo [95%] | Record |
|---|---:|---|
| 79 to 113.5 | +53.5 [+37.0, +70.0] | [VL](2026-12-12-rl-scratch-gumbel-larger-net-vl.md) |
| 115 to 149.5 | +38.0 [+21.7, +54.4] | [VFE2](2026-12-13-rl-scratch-gumbel-vfe2-fast-moves-equal-cost.md) |
| 151 to 185.5 | +15.4 [−0.6, +31.4] | [VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md) |
| 187 to 245.5, less the step of the halved learning rate (+28.8) | +48.5 | [VCP](2026-12-15-rl-scratch-gumbel-vcp-cumulative-progress.md), [VLR](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md) |
| 245.5 to 349.5 | +59.9 [+44.6, +75.2] | [VM](2026-12-17-rl-scratch-vm-main-line.md) |
| 349.5 to 373.5 | +17.6 [+2.1, +33.2] | [VK](2026-12-18-rl-scratch-vk-katago-arms.md) |
| 373.5 to 397.5 | +10.2 [−10.9, +31.2] | [VN](2026-12-19-rl-scratch-vn-short-value-and-deeper-collection.md) |
| 397.5 to 445.5, still with the old search | −0.4 [−21.2, +20.3] | [VO](2026-12-20-rl-scratch-vo-deeper-collection-second-look.md) |

The intervals are the plain ones (±1.96 · SE), except in the last two rows: there they hold an allowance of 50 for the difference between two nets of one line. Without it they are [−5.9, +26.3] and [−16.0, +15.3], and the fits use those.

- **The logarithm:** 152 ± 34 Elo an e-fold (χ² 5.5 with 7 degrees of freedom). With the five earlier stretches from generation 26 on it is 170 ± 28.
- **A dying rate:** the gain of a generation falls by a factor of e every 215 generations (χ² 4.8). The data allow 140 to 467.
- **Ruled out:** a constant gain a generation (χ² 16.1 from generation 79 on, 69 from generation 26 on).

**What speaks for the logarithm.** Taken from generation 26 on it fits much better than a dying rate (χ² 11 against 20), and it holds through several changes of the recipe. **What speaks for a dying rate.** The last
stretch gained nothing that could be measured. It ran with the old search, whose fault VO repaired.

### What VP's verdict adds

Read after the forecasts and limits below were fixed: **A gained +38.0 Elo [+17.2, +58.8] over F at 256 simulations** (445.5 to 493.5, with the repaired search; +33.3 [+12.1, +54.4] at 100). The logarithm had forecast +15.6 ± 3.5. One reading does not show that growth has sped up. With this
stretch as a ninth one the two hypotheses still fit equally well, and both forecast more:

| Fit from generation 79 on, 256 simulations | χ² (8 degrees of freedom) | Day two | Day four | Goes on after day two | Still goes on after day four |
|---|---:|---:|---:|---:|---:|
| Logarithm, 158 ± 34 an e-fold | 9.8 | +108 [85, 131] | +64 [50, 77] | 100% | 99.6% |
| Dying rate at its best fit, 276 generations (164 to 1,026) | 10.2 | +66 [52, 80] | +12 [9, 14] | 98% | 4% |
| **Dying rate, any length that fits** | – | +94 [29, 256] | +25 [2, 214] | **91%** | **47%** |

The chances include the uncertainty of each fit.

- **Both readings test a dying rate less than was thought.** Before VP the rule ended a dying rate of any length by day four in 83% of the cases. With VP's reading in the fit it is 53%. Only at the best fit does day four still separate the two hypotheses.
- **So a pass at day four does not show that growth follows the logarithm.** It shows that running still paid.
- **The limits stay as they were fixed.** They ask whether running pays, not which hypothesis is right. The tables below are the ones from before VP's reading.
- **From generation 26 on** the logarithm still fits much better (χ² 15.0 against 28.5).

## The line

| | |
|---|---|
| Name | `LL`; the runs are `LL-01-<date>`, `LL-02-<date>` and so on. The line keeps its letter from VP, so the first new generation is A-496 |
| Starts from | A-495, VP's last sealed generation of line A |
| Changes | **none** |
| Length | links of 120 generations of 3,840 games, at most 14 links and nine days |
| Self-play | 100 / 16 searches, 6 processes of 128 boards, resignation at −0.93, no Stockfish labels |
| Search | Q scale at the floor of 2.0, target batch 64, 16 root candidates |
| Value target | the game's result alone |
| Learning rate | 2.5e-4, and 1.25e-4 for the value head |
| Net, window, averaging | as in VP |

**Nothing may be changed on the way:** not the learning rate, the searches, the window or the net. A change would put a step of its own into the readings. The one exception is a [repair at a change of link](#confounds).
Everything else ends this record and needs another one.

### Links

The line is a chain of ordinary sealed runs. Each link is one run with one line, and the next link starts from its last generation.

| Link | Generations | Then |
|---|---|---|
| 1, 2, 3 | 496–615, 616–735, 736–855 | the next link |
| **4** | **856–975** | **the reading of day two** |
| 5, 6, 7 | 976–1,095, 1,096–1,215, 1,216–1,335 | the next link |
| **8** | **1,336–1,455** | **the reading of day four** |
| 9 to 14 | 1,456–2,175 | the next link |

- **Why links.** The end seal of a link is a checkpoint that later links build on. A resume has to check one link and not the whole line. Between two links there is a place for a panel, for a repair and for a second line.
- **Days are counted in generations, not in hours.** "Day two" is the first change of link with at least 480 generations since the fork. "Day four" is the first one with at least 480 since the reading of day two. The newest link must have made at least four generations itself. With whole
  links that is after links 4 and 8. If a link is closed early, the reading comes one link later, and the limits stay as they are.
- **`close`** turns a link that has stopped for good into a shorter link, so that the next one can start from it. The program closes at the last sound generation, and nobody chooses it. What is set aside is named in the end
  record, and nothing is deleted. Each use needs its own permit from the coordinator, with the link, the cause, the new pin and the digest of the stop's record. After a close the count of wrong resignations carries over into the
  next link, and that link's start record names the close.
  - **Allowed for three causes only:** the number of failures, the end of the link's own hours, or a generation that the job's own check rejected and a new pin explains.
  - **Refused** after a stop for wrong resignations or for a collect that differs on replay, and when a sealed generation no longer passes its audit.
  - **A second close for the same cause** needs an amendment to this record.
  - **The next link runs at the pin that the close's permit names.** The line's permit can allow another one, but never the pin at which a generation was rejected.
- **A link without a sealed generation can be skipped.** The next link then starts from the same parent under the next number, and the line's permit names the skipped one. If the link got further than its claim, it must be closed first,
  for one of the same three causes and with the same kind of permit. It gets a record of the close and no end seal. A link that has sealed a generation cannot be skipped, so skipping is no way round a stop.
- **One permit holds for the whole line.** It names the table, the pin, the folder in which all links lie, the number of links and of days, and what the coordinator has allowed: links skipped, another pin after a close, going on after a
  second UNREAD. A change is a new file. A file `LL-REVOKED` beside the links stops every later claim under any permit. It does not stop a link that is running.
- **Nine days after the first claim no further link starts.** If day four has not been read by then, one last reading is still played, [the one that is due or a closing one](#the-closing-reading).

### Registered values

They stand in `scripts/runs/ll.py`. A test compares that table with this block, and the claim refuses when they differ. One table holds for all links.

| value | registered |
| --- | --- |
| `name` | `"LL"` |
| `record` | `"docs/experiments/2026-12-23-rl-scratch-long-line.md"` |
| `smoke_waived` | `true` |
| `parent.kind` | `"VP"` |
| `parent.line` | `"A"` |
| `parent.chosen_by` | `"rule"` |
| `base_settings.sims` | `100` |
| `base_settings.fast_sims` | `16` |
| `base_settings.collect_procs` | `6` |
| `base_settings.gumbel_leaf_cache_entries` | `0` |
| `base_settings.resign_threshold` | `-0.93` |
| `base_settings.value_search_weight` | `0.0` |
| `run_change` | `{}` |
| `chain.links` | `14` |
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

- **Chosen after VP's result was known:** line A and its fork (by VP's own rule), A's settings with it, the first opponents (1,536 nodes at 256, because of A's score) and the 120 GiB. **Fixed before:** both readings with their limits, the band, the number of links and
  days, the openings and the limits of the live proofs. The length of a link was planned as 120 generations before and confirmed after.
- **Room at a claim:** the claim works out what the link needs, about 123 GiB for the first, and takes the larger of that and `claim_min_gib`. So the 120 decide nothing here; they are only the least that the code asks for.
- **`smoke_waived`** means here: [replaced by three checks](#before-the-launch).

## Deciding yardstick

**One number decides, at two points in time: the gain at 256 simulations, as a point estimate.**

**A pass is not a confirmation, neither at day two nor at day four.** Day two hardly tests the dying rate: at its best fit (+42) a dying rate still passes the limit of +40 in 57% of the cases, and [with VP's reading in the fit](#what-vps-verdict-adds) (+66) in nearly all. The reading only
stops a line that has nearly stopped already. Day four separates the two hypotheses at the dying rate's best fit, +61 against +4. If its length is left open, about half of the dying rates pass day four as well. Nobody should quote either pass as a sign that growth goes on by the
logarithm.

- **A reading** is the mean strength of four consecutive nets minus that of four earlier ones, on 1,600 openings, each played with both colours. The estimator is VP's.
- **Day two:** the last four nets of link 4 (972–975) minus the fork's last four (492–495).
- **Day four:** the last four nets of link 8 (1,452–1,455) minus those of day two (972–975).
- **Both sides play with the line's own search** (floor 2.0, 16 candidates, the default batch).
- **Openings:** `openings_ll/panel_2400.jsonl` in the scratch bank, 2,400 lines. None of them stands in the books of VP's panel, of the ladder or of training. Both days play the same 1,600.
- **Precision:** about ±21 Elo a reading (1.96 · √(SE² + 50), with SE about 8). The 50 allows for the difference between two nets of the same line.
- **The commands** are [below](#commands). `decide` writes the decision file with the point, the interval and `goes_on`.

### The rule

Fixed by the coordinator on 2026-12-22, before VP's verdict was known. So were the closing reading and the repeated reading.

| Reading at 256 | Point | `goes_on` | What follows |
|---|---|---|---|
| **Day two** | +40 or more | true | the line goes on by itself |
| | **below +40** | **false** | **the line ends** at that generation |
| **Day four**, the gain since day two | +30 or more | true | the line goes on by itself, to link 14 at most |
| | **below +30** | **false** | **the line ends** at that generation |
| Either | UNREAD | null | no rule applies: the line goes on, and the same reading is due again at the next change of link. After a second UNREAD in a row the line waits for the coordinator |

- **The next link's claim checks it.** It recounts the decision file. After a reading below its limit it refuses, and no permit can overrule that.
- **UNREAD:** a cell at 256 is missing, or a four's score at 256 is still outside 0.25 to 0.75 after the second opponent. If that happens only at 100, the reading at 256 still decides.
- **A reading that is repeated later keeps its limit.** It then spans more generations than planned (600 instead of 480), so it is a little easier to pass and says less: the logarithm gives +121 instead of +104 there, the dying rate +44 instead of +42.
- **100 simulations stand beside it and decide nothing,** whatever they say.
- **The point decides, not the interval.** A reading of +38 [+17, +59] ends the line, although it does not show that the gain is below +40. That is meant. The rule asks whether running still pays better than other work. It
  does not ask whether a hypothesis is refuted.
- **"The line ends"** means that no further link starts. Its last sealed generation is the main line, and what comes next needs its own record. It does not mean that the net has got worse.
- **The line may be ended at any time for a reason other than its score.** The verdict then gives the reason and what had been read by then.

### The closing reading

The line can also end because its links or its nine days are used up, or because a person revokes its permit. Then one last reading is played: the last four nets of the last sealed link minus the four of the reading before (or the fork's, if there was none).

- **After link 14** it only describes and decides nothing. From generation 1,455 to 2,175 the logarithm forecasts +61 ± 14, the dying rate about +1.
- **If the nine days are over before day four was read,** the last reading decides what comes next, and not whether the line goes on: no further link starts, whatever it says.
  - If day two or day four is due by then, it is played as usual. Its decision file still says `goes_on` true or false by the limits, but that word starts nothing.
  - If none is due, the closing reading is played over the generations there are. It has no limits, and its file has no `goes_on`. The verdict gives the number of generations and both forecasts for that distance.
- **It needs at least four generations of the newest link itself,** and the program refuses it otherwise. If the line ends on a link that was closed after one to three generations, the closing reading is played at the end of the link before, unless that one has been read already.
- **It does not need the line's permit,** so it can be played after the nine days. The claim of a link refuses its file by name.
- **Same openings, opponent and estimator** as the other readings. It takes one to two hours, or up to four if both depths need another opponent.

### The opponent

One Stockfish a depth, at a fixed number of nodes (512 to 4,096), the same for both sides of a reading.

- **Day two has a pilot.** It plays only the newest net, on openings 1600–1799, and looks for a score of **0.45 to 0.58**. Above that it tries the next stronger opponent, below it the next weaker one. If none fits, or after four
  steps, it takes the one whose score was nearest to 0.515. It starts at 768 nodes for 100 simulations and at 1,536 for 256.
- **Why 1,536 nodes at 256.** VP's A 492–495 already scored 0.620 against 1,024 nodes, above the pilot's band, and the line should be stronger by day two. At 100 they scored 0.440 against 768.
- **Then both fours are played there.** If a four's score is outside **0.25 to 0.75** at a depth, both fours are played again at that depth against the next opponent, once, and that opponent decides.
- **Day four has no pilot.** It takes day two's last opponent at each depth, and the cells of 972–975 are used again. The rule for a score outside 0.25 to 0.75 is the same, and then both fours are played again.
- **Readings against different opponents are not compared with each other.** Only the two sides within one reading are.
- **Why the band is low.** The line is expected to get stronger. If the newest net scores 0.45 to 0.58 on day two, the logarithm puts the fork's four at about 0.31 to 0.43 and those of day four at about 0.54 to 0.66, all inside.

### What the two hypotheses forecast

Computed on 2026-12-22 from the eight stretches above, for these generations, and confirmed by the reviewer of the study they come from. They hold for a line with one recipe: a step from what VP adopts is not in them.

| At 256 simulations | Day two (493.5 to 973.5) | Day four (973.5 to 1,453.5) |
|---|---:|---:|
| **Logarithm,** 152 ± 34 an e-fold | **+104 ± 23** | **+61 ± 14** |
| at 150 / at 170 an e-fold | +102 / +115 | +60 / +68 |
| **Dying rate,** 215 generations | **+42** | **+4** |
| the ends of its range, 140 / 467 generations | +14 / +116 | 0 / +41 |
| **The rule's limit** | **+40** | **+30** |

At 100 simulations, for comparison only: logarithm +93 ± 24 and +55 ± 14, dying rate +36 and +4.

### How often the rule is right

One reading has a standard deviation of 10.7 Elo. The nets of day two stand in both readings, and the table allows for that.

| True gain by day two / from there to day four | Goes on after day two | Still goes on after day four |
|---|---:|---:|
| +104 / +61, the logarithm | 100% | 99.8% |
| +75 / +45 | 99.9% | 92% |
| +60 / +35 | 97% | 65% |
| +42 / +4, the dying rate | 57% | 0.1% |
| +20 / +5 | 3% | 0% |

With the uncertainty of the fits themselves (the reviewer's figures, from before VP's reading; [with it](#what-vps-verdict-adds) the last row reads 9% and 53%):

| Curve | Ends at day two | Ends by day four |
|---|---:|---:|
| Logarithm, from generation 79 on | 0% | 0.7% |
| Any exponent, from 79 on: +116 [61, 206], then +72 [30, 167] | 0.4% | 5% |
| Any exponent, from 187 on: +61 [20, 200], then +25 [4, 168] | 26% | 56% |
| Dying rate, 215 generations | 44% | 99.9% |
| Dying rate, any length: +53 [17, 190], then +8 [1, 122] | 31% | 83% |

- **A wrong hope is likely to cost four days, not two,** because day two lets a dying rate pass more often than not.
- **A rate that dies very slowly looks like the logarithm** until day four and beyond. This run cannot tell the two apart, and for its purpose it need not.
- **Luck at day two costs at day four.** If the four nets at generation 975 happen to be strong, day two reads too high and day four too low by the same amount. The errors of the two readings are correlated at −0.5.

### Reported, deciding nothing

- **The whole gain,** the nets of day four minus the fork's. The nets of day two do not stand in it, so it has ±21 like one reading. It needs no further game if both fours met the same opponent. If they did not, the sum of the two readings is given instead, with about ±26.
- **The slope over all 960 generations,** in Elo an e-fold. They are 1.08 e-folds, so ±21 Elo give about ±19 on the slope. **This is the number to keep,** whatever the rule says.
- Both readings at 100 simulations and the plain ±1.96·SE intervals. `decide` writes them. The slope and the four blocks of each reading are computed for the verdict from the sealed cells.
- Once a link: seconds a generation, resignations, draws, losses, target entropy and evaluator calls.

## What a result does not show

- **Anything about a change.** There is no arm. It does not say whether another search, value target, learning rate or net would grow faster.
- **That the logarithm holds, if the line passes day four.** With a true gain of +60 and then +35 it passes both readings two times in three, and [about half of the dying rates](#what-vps-verdict-adds) pass both.
- **That the rate is dying, if the line ends at day two.** With a true gain of +40 it ends half of the time.
- **What limits the growth,** if it ends: the targets, the net, the window or the learning rate.
- **How strong the net is in general.** Stockfish at one node count a depth is the only opponent. A strength claim needs both 100 and 256 outside their error bars.
- **That another line would do the same.** One line, one seed, one fork, and ±21 Elo each time.
- **That running beats testing.** Nothing is run against it.

## Live proofs and stops

They are VP's, for one line and without the reading of value drift. Each generation's own job checks the [proofs](2026-12-21-rl-scratch-vp-value-blend-and-deeper-search.md#live-proofs), and the supervisor checks them again.

| Limit | Value | Line A in VP |
|---|---|---|
| Wrong resignations, lower 95% limit | above 2.5% stops the link | 0.87% at its end (124 of 11,922) |
| Share of resigned games | 15 to 90% | 57.9% |
| Evaluator calls a move, against the link's own fork | 0.8 to 1.25 | 0.98 to 1.01 |
| Stored targets equal at the floor of 2.0 / telling the two scales apart | at least 99% / at least 10% | 100% / 47 to 54% |
| Full rows with exactly the line's visits | at least 95% | 99.85 to 99.92% |
| Learning rates read from the optimizer | 2.5e-4 and 1.25e-4 | equal |

- **Value drift is not read in this run,** and nothing can stop for it. The code reads it only for a line with the blended value target. A's largest in VP was 0.015.
- **One line means that every stop ends the link.** A person looks at it before anything goes on.
- **Two limits start anew with each link.** The wrong resignations are counted from the link's first generation (except after a `close`), and the calls are compared with the link's own fork. A slow drift over many links would pass both. So the
  coordinator writes down both numbers for the whole line at every change of link, against A-495.
- **At every change of link** the kit also compares the first training phase with the last one before it: the counts of the optimizer's steps and of the averaging must go on. If they do not, it raises an alarm for a person.
- **No alarm sees a loss of strength.** [VP's record](2026-12-21-rl-scratch-vp-value-blend-and-deeper-search.md#stops) says why. Only the two readings would.

## Pauses, refusals and failures

**Time decides nothing here.** The readings count generations. A slow hour, a pause or a day without the GPU makes the line later. It changes neither the nets that are read nor the rule.

- **Another job on the GPU:** the supervisor waits as long as the link has hours. Each link has 96 from its claim, eight times what it needs. If they run out, the link ends, and `close` is allowed.
- **The owner wants the machine:** `play.sh` frees the GPU within seconds and loses at most the generation in progress. `play.sh soon` waits for its end and loses nothing. `back.sh` goes on after the audit.
- **A pause for disk, memory or clock, or a job's first failure:** the line resumes by itself. After five in a row without a new generation it waits for a person.
- **A job that ends before it has played a game** (no GPU, no memory) is tried again after ten minutes. Three times this counts as a pause and not as a failure. The next such end is final for the link, and `close` is allowed. The end record counts these.
- **A job that fails after it has played:** its second failure, or the fourth in a link, ends the link. A person looks, then `close` if it is allowed.
- **A failed `verify` stops nothing by itself.** It runs in the background after each link's end, and neither the next link nor a reading waits for it. If it fails, the kit raises an alarm, nothing of that link is deleted, and the line runs on. A person
  looks for the cause, and the verdict names it.
- **Host restart:** one command by hand. Nothing starts at boot.
- **Every pause, failure and restart is written down** with its time and the generation that ran.

## Disk

A generation takes about 0.6 GB, so a day about 150 GB and a week about 1 TB. So `run_pack.py` packs every generation to the external drive, and most of it goes from the run's disk later.

| Of a generation | Size | In the end |
|---|---:|---|
| Net with optimizer, averaging state and snapshots | 373 MB | to the external drive |
| Training rows | 128 MB | to the external drive |
| Averaged net | 64 MB | the last sixteen of every link stay, for the readings |
| Manifests, statistics, games, receipts | 13 MB | stay |

- **Packing** runs from the start of the line. A generation is packed when the next one is sealed. Every file is checked against its sealed digest when it is read here and again when it is read back from the drive, and the pack is read once more three hours later or after that.
- **Nothing is deleted before a person has written the file `DELETE-ALLOWED`.** The packer asks for it before every single file, and it reads a generation's pack in full again right before that generation goes. The coordinator writes it after link 1 is
  verified, link 2 has its copy, and one generation has been restored from the drive as a trial.
- **First thinning:** once a link is verified and the next one has its copy, the large files of all its generations but the last two go.
- **Second thinning:** once the next link is sealed and verified as well, the last two and the link's own copy of its parent go. A later `verify` of that link, or of the next one, needs `restore` first.
- **What stays proves the rest:** end seal, receipt, manifest, and the digest of every moved file with the archive that holds it.
- **The nets of the readings are never deleted** before the verdict: the fork's four, 972–975 and 1,452–1,455.
- **Below 40 GiB the line pauses,** and a claim needs about 123 GiB and 1.5 more for each link before it. If the external drive is away, packing stops with a warning, and the line runs on until then.

## Recovery

- **Every link's end seal is a point to go back to.** The last two generations of the last sealed link stay whole on the run's disk until the next link is sealed and verified. Everything older is on the external drive.
- **If a link stops for a cause that `close` allows,** its sound generations are sealed, and the next link starts from the last of them.
- **If it stops for another cause** (wrong resignations, a failed audit), the line stands at the link before. Going on from there needs a dated amendment to this record that says what was wrong. The amendment alone is not enough:
  the code allows no claim while the stopped link's folder lies beside the others. So it also needs a change of the code, or the coordinator's decision to move that folder away. The amendment names which.
  - **Moving the folder away removes the stopped link from the chain.** The next link's start record does not name it, and its wrong resignations are not counted on. The amendment has to say both.
- **If the line ends or is given up,** its last sealed generation is the main line. A-495 and the averaged nets at every link's end stay until the next run has been read, so the main line can also go back to one of them.
- **Nothing else depends on this run.** It touches no live training, no production configuration and no file of another run.

## Confounds

- **The owner's jobs and games** pause the line or slow it. They change its time and not its games: a collect plays the same games whatever runs beside it.
- **Disk work** (packing, deleting, the copy at a change of link) slows single generations. It waits when the last five generations are 3% slower than the link's median.
- **A new pin at a change of link.** The code may change there for one reason only: a repair without which the line cannot go on. It must be shown to leave games and training rows as they were, by replaying the last
  generation before the change. The verdict names every pin with its first generation. A repair that does change games or rows is a change of the recipe, and this record ends there.
- **The fork's nets may be better than their neighbours.** Nets 492–495 read +38 over F, more than either hypothesis had forecast. Under either fit about +5 of that is expected to be the luck of these four nets, so day two should
  read about 5 too small. The allowance of 50 widens the interval for that, but the rule goes by the point.
- **The opponent may change between the days.** Elo differences against two opponents need not agree exactly. Within a reading both sides always meet the same one.
- **Book passes.** About 74 of the 1,680 generations begin a new pass through an opening book, so openings come back.
- **The learning rate stays.** The two earlier halvings each brought a step ([+39](2026-12-12-rl-scratch-gumbel-larger-net-vl.md) and [+29](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md)). So a dying rate here could be the end of what this learning rate gives, and not of the line. The run does not separate the two.

## A second line later

If [run HS](2026-12-22-hard-starts-replay.md) says CARRIES OVER, a second line with starts from the line's own mistakes may join **at a change of link**, by its own record. It then shares the GPU, and the long line gets about half
of it. The rule above does not change, because it counts generations. The readings of this record say nothing about the second line.

## Budget

| | GPU hours |
|---|---:|
| A link of 120 generations at about 350 s | 11.7 |
| To day two: four links, with about 9 min a change of link | 47 |
| Panel of day two: pilot and 64 cells; up to 128 cells if both depths need another opponent | 3 to 6 |
| From there to day four | 47 |
| Panel of day four: 32 cells, up to 96 if both depths need another opponent | 1.3 to 3.8 |
| **To the end of day four** | **98 to 104** |
| Links 9 to 14 | 71 |
| Closing reading | 1.3 to 3.8 |

Undisturbed, about 170 to 179 hours in all. The owner's use of the machine comes on top, and the nine days (216 hours) leave about a day and a half for it.

## Commands

The kit's driver gives every command. A person starts it once, after [the conditions](#before-the-launch):

```bash
bash back.sh        # starts or goes on; also after a game, a pause for a person or a host restart
bash play.sh        # frees the GPU now; `play.sh soon` waits for the end of the generation
```

What the driver runs, from the worktree of the pin (every file named with its sha256):

```bash
python scripts/run_control.py run    --permit P --sha256 S                       # claims a link and runs it to its end seal
python scripts/run_control.py resume --permit P --sha256 S --start-sha256 T
python scripts/run_control.py verify --permit P --sha256 S --end-sha256 E

# A reading: R is the link at whose end it is due, O its own folder, B the scratch bank
python scripts/run_reading.py next   --run R --bank B --out O --end-sha256 E     # the cells to play; again after them, until there is none
python scripts/run_reading.py argv   --run R --bank B --out O --end-sha256 E --label L
python scripts/run_reading.py seal   --run R --bank B --out O --end-sha256 E --label L
python scripts/run_reading.py decide --run R --bank B --out O --end-sha256 E --decision-out O/decision.json   # the deciding yardstick
python scripts/run_reading.py check  --run R --bank B --out O --end-sha256 E --decision-out O/decision.json   # recounts it
```

The closing reading takes `--closing` as well. Only a person gives `run_control.py close`, with a permit of its own.

## Before the launch

1. **VP's verdict is merged,** and it names line A.
2. **The code is merged:** the run table (#2114), the links with their readings and `close` (#2126) and the packer (#2127), all on main since 2026-12-22. Before its merge the code reproduced the start record of VP's first part, VP's end seal and the decision of its panel. [What the new pin changes](#the-pin) is below.
3. **The table and this record hold the same values,** checked by a test.
4. **The line's permit** names the table, the pin, the links' folder, at most 14 links and nine days. Each link's own permit names it by its digest.
5. **The openings** stand in the bank with the digest named here (done), and none of them ends where one of VP's panel does. The claim checks that.
6. **Room on the disk** for a full link, its copy and the floor of 40 GiB: about 123 GiB at the first claim. `before-permit` prints the exact number.
7. **The checks from the inside** (rows, search, the net that plays, one training step) have passed on the pin, on the CPU. Their reviewer runs them.
8. **In place of a separate smoke run** the three checks below. This is no blanket waiver.

**What stands in place of a smoke run**

| Check | When | By whom |
|---|---|---|
| A tiny walk on the CPU through two links, with a change of link, a `close` and a resume | before the merge of the code | its tests |
| The claim's identity collect, on the GPU and with the real nets: a sealed collect is replayed and must give the same games | at the claim, before the first generation | the program |
| A look at the first sealed generation, and one at the first change of link. The line does not wait for it | after the start | the coordinator, with a dated note in this record |

The table still says `smoke_waived: true`, because the code knows only this value or a refusal of the claim. Here it means "replaced by these three checks" and nothing more.

### The pin

VP ran at `1f181c72b`. The line runs at the merge commit that brings this record and its table to main; the permit names it. **The line may start at the new pin on two conditions:**

1. **Both pins make the same generations. Met on the CPU, for line A's settings.** The author of the code let both make the same two generations from A-495: 4 games of at most 60 plies, 2 collect processes, one optimizer step a phase. Of
   1,069 files 1,052 are identical, and so are all 1,199 tensors of both generations' nets with their optimizer state, and the averaged nets. The other 17 files hold clocks, paths and digests of paths.
2. **The identity collect of link 1 gives the known digests. Open until the claim.** It plays the 3,840 games of a sealed collect of 12-16 again on the GPU. If it differs, the link stops for good.

What was compared is #2126 at `663578d7b`. From there to main at `03170e1e3` nothing in the package `chess_anti_engine/` has changed. In `scripts/` only `run_close.py`, `run_control.py` and `run_reading.py` have, and the packer is new. This record's own
merge adds the table `scripts/runs/ll.py`. **No other change to the package or the scripts may come between that and the pin.**

| What differs between the pins | In this line |
|---|---|
| One evaluator shared by the collect processes | not active, no setting turns it on |
| Start lines (games from given positions) | not active, their share is 0 |
| The default of the search's Q scale is 2.0 | not active, the line and the identity collect name theirs |
| `collect.py`: the collect with its own evaluator now stands inside a condition, beside the shared one | **active,** the same statements in the same order |
| `inference.py`: the forward on captured graphs is split into two functions | **active,** the same operations in the same order |
| `learn.py`: refuses or reports a phase whose hold-out leaves nothing to train or to hold out | **active,** it changes no row |
| `game_weighting.py`: one line moved into a function | **active,** the same value |
| The GPU gate can share the card with another job | **active,** it decides when a job starts and not what it computes |
| `uci/`: names for a timeout | not used by the line |
| The C sources; the code of the net, the search, the replay window and the optimizer | no difference |

**What the two conditions do not cover:**

- **Captured graphs on the GPU with the line's own search.** The comparison ran on the CPU, and the identity collect plays with the old Q scale (1e-8) and not with the line's 2.0. That the split of `inference.py` changes nothing under the line's search follows from the code and from
  these two together. No test shows it directly.
- **Anything that shows only at full size.** The comparison is 4 short games and two optimizer steps.

**At every change of link** the claim checks again: a clean checkout at the pin with fresh builds, the link before sealed, the permit, a reading that is due and has not ended the line, the last generation inside the limits, and the disk.

## Where the numbers come from

- **The growth fits** are weighted least squares over the readings in the table. They allow for the nets that neighbouring stretches share and for 10 Elo between two nets of the same line. The reviewer of a study on larger levers made
  them (2026-12-22, `operations/BIG-LEVERS-20261222/review/`; its days to "+800" are withdrawn, see the note of 2026-12-25 at the top). The forecasts for this line's generations come from the same code with this line's numbers (`operations/LONG-LINE-RECORD-20261222/`: `forecast.py` by the author of this record, `longline.py` by the reviewer). `with_vp.py` and `longline_vp.py` add VP's stretch to both.
- **Seconds a generation and shares** are line A's in VP. **Sizes on disk** and the times of a change of link are from the design (`operations/LONG-LINE-20261222/DESIGN.md`).
- **Seconds a panel cell** (143 with everything around it) are VO's.
- **The comparison of the pins** was run by the author of the code, and nobody has repeated it. The author of this record checked the list of differences against the two revisions.
