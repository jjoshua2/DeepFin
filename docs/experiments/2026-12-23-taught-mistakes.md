# 2026-12-23 · HT · If our mistakes are taught as strongly as this loop allows, does the correction reach mistakes that the net has not seen?

**HARM (2026-12-23): no match, no arm.** The policy loss on ordinary positions rose by 0.0175, where 0.0075 was allowed. The margin alone would read DOES NOT: +0.0054 [+0.0018, +0.0090], where +0.010 was asked for. Even on the boards that it was
taught, the value head hardly learned to tell the better move from the wrong one. See [the verdict](#verdict-on-2026-12-23). It says nothing about a larger net or a larger dose. Everything from "Why" to "Limits" was written before the run.

## Why

- [Run HS](2026-12-22-hard-starts-replay.md#verdict-on-2026-12-23) let the net train on games that began after Stockfish's move at line F's mistakes. **DOES NOT:** the net was not shown to
  separate the better move from the wrong one any better than the placebo did (+0.0009 [−0.0015, +0.0033]), and [not better than plain self-play either](2026-12-22-hard-starts-replay.md#extra-readings-on-2026-12-23).
- But it hardly learned the lesson at all. Even at the starts of its own training games it moved about 4% of the way. Each start gave one game result, a very noisy label, and the net saw it twice.
- So the question behind it is still open: **can a correction at our mistakes carry over to unseen mistakes at all?** This test makes the lesson as strong as the loop allows without a change of its code.

**Hypothesis.** A net that is taught line F's mistakes directly, with Stockfish's value and move, separates the better move from the wrong one at mistakes from other games by at least 0.010 more in expected
score than group O, which had the same self-play rows and no lesson.

## Design

| | T | O (banked) |
|---|---|---|
| Start | line F's generation 435, raw weights | the same |
| Ordinary rows | F's banked generations 436 to 447, as O trained on them | the same rows |
| In addition | **the taught rows** below | nothing |
| Windows | 12, the loop's own training phase | the same |
| Runs | five, seeds 2026122201 to 2026122205 | five, the same seeds |

Group O was trained as part of [run HS's extra readings](2026-12-22-hard-starts-replay.md#group-o-plain-self-play). It is used as it is.

### What is taught

- **Which positions.** Every mistake in HS's twelve found lists that may be used: 32,976 of 34,921. A mistake is a move of F's own games that loses 0.10 or more in expected score at 20,000 nodes. HS used about a third of
  them, only those whose better move the net still underrated. This test takes all.
- **No board is taught twice under two names.** Where two games reach the same position, only the first one is taught, a mistake before a sound move. This drops 32. Another 211 are dropped because Stockfish's reply ends the game or reaches a judging position.
- **Sound moves too,** one for every four mistakes (8,244), in exactly the same form. They show the net pairs of moves that are equally good.
- **Left out,** as before: the games and all positions of both sets that judge (the 596 mistakes with their 494 sound moves, and the 192 mistakes from matches). Also left out are all of F's held-out games, because two guards are
  read on them.
- **Four rows a position,** each with its real move history:

| row | side to move | value target | policy target |
|---|---|---|---|
| before the mistake | the side that erred | Stockfish's value of its better move | Stockfish's better move |
| after the better move | the opponent | the same value, seen from the other side | none |
| after the move played | the opponent | Stockfish's value of the move played, seen from the other side | none |
| after Stockfish's reply to that | the side that erred | the value of the move played | none |

- **Why the fourth row.** After a mistake the side to move stands better. Without this row the taught rows would tell the net that the side to move is better in general (a mean target of 0.56 instead of 0.50). With it their mean is exactly 0.5.
- **The values are the banked ones** of the finder, 20,000 nodes. They are good enough: over 746 judged mistakes the mean loss is 0.185 there and 0.191 with a million nodes, so choosing mistakes by this value did not inflate it. A single
  value is off by 0.04 to 0.06, where a game result is off by about 0.45. Only the reply needed new searches (20,000 nodes each).

### Where T differs from S

HS's group S saw only positions after the **better** move, and their game results. It never saw one after the move played. S raised the net's value after the better move by 0.0032 over O, and after the wrong move by 0.0033: the net rated the side that had
just moved higher in general, and the margin did not change. T holds both sides of every pair, one row after each move, so here the net can learn the difference itself. The reading reports the better and the wrong move separately.

### The scale of the values

Stockfish's expected score is not the scale of our value head. Among 33,891 sound moves of F's games, positions that Stockfish puts at 0.71 brought F 0.82, and positions at 0.25 brought 0.13. Taught as they are, the labels would
pull the net's values towards 0.5, and that alone raises the margin (see [below](#what-could-fake-a-pass)).

So each value is put on the scale of F's own results. With x the log odds of Stockfish's value, a win has the chance 1 / (1 + exp(c − a·x)), a loss 1 / (1 + exp(c + a·x)), and a draw the rest:

| men before the mistake | a | c | the same fit on HS's placebo games |
|---|---:|---:|---|
| 23 or more | 1.565 | 0.198 | 1.616, 0.288 |
| 13 to 22 | 2.215 | 0.509 | 2.196, 0.687 |
| 12 or fewer | 3.434 | 1.769 | 3.273, 1.725 |

The fit uses the results after sound moves. After mistakes F's results are less extreme (a between 0.98 and 1.28), because both sides err there. That is the misjudgement which the lesson is to correct, so it is not built into the labels.

### The dose

- **Four presentations of every taught row, all on top of O's rows.** Each position lies in two of the twelve generations, five or six apart, and the loop presents each stored row in two windows. HS's starts were presented twice, in
  the place of ordinary rows.
- **O's rows lose nothing.** They are the same rows, presented as often. The loop weighs a value row by one over the square root of its game's length. Five taught positions share a game number, so a taught row weighs 0.99 of what an ordinary one does. Taught
  rows are about 30% of the rows in the first eleven generations and carry 30 to 31% of the value loss there. One policy row in ten is a taught one.
- **The copies pass a check of the trainer unseen, on purpose.** The replay code refuses more than two presentations of a game (`MAX_PRESENTATIONS = 2`) and counts them by game number. It guards against a store that is listed twice by mistake. Here a
  second copy is the point, so the copies carry numbers of their own. The coordinator allowed this for this offline test, and the four presentations are the owner's decision. The tool counts by position instead: `mix` refuses more than four, and the reading
  counts what every run really presented. That count goes into the evidence file. As no board stands in two taught rows, four is the number for each board as well. **Never in a live line.**
- **O's rows may hold the same position.** Where F had searched the mistaken move in full, the position before it is also an ordinary row with its game result. Those presentations come on top, as they do in O.
- **Repeats and not weights.** The loop's value loss is a weighted mean, so a larger weight for the taught rows would take that much from the ordinary ones. Copies add training steps instead.
- **T therefore makes more updates than O,** 4,345 against 3,058. This cannot be separated from the lesson without a third group, but it can be bounded: O's own margin rose by 0.0036 over all its 3,058 updates, so 1,287 more at that pace give about 0.0015.
  That is far below the 0.010 asked for. It does count for the match after a pass, see [below](#what-comes-after).

### How a row gets its own value target

The pinned trainer needs no change. It is told to train on the rows' stored search value (`--value-outcome-weight 0 --value-search-weight 1 --value-search-source stored_search_wdl`). Where a row has none, its loss takes the game result instead. So the
copies of O's rows lose their stored search value, and the taught rows carry their target there. All other settings are line F's, and the tool refuses to start otherwise.

## The deciding yardstick

**The margin**, exactly as in [run HS](2026-12-22-hard-starts-replay.md#the-deciding-yardstick): the net's raw value after Stockfish's better move minus its raw value after the wrong move, in expected score, at the same **596 mistakes** from F's generations 428 to
433. **D** is T minus O after window 12, averaged over the five seeds, with the same interval. The command, on the CPU:

```bash
python -IBu hs_teach.py read --hs <run HS's bank> --extra <group O's bank> --bank <this bank>
```

**T learns from Stockfish and is judged by Stockfish.** A pass shows that a correction carries over to unseen positions. It shows nothing about playing strength.

**Guards, with HS's limits, T against O.** With rows on top and more updates, forgetting ordinary play is the danger here, so they matter more than in HS. Any of these makes the word HARM:

| guard | limit |
|---|---|
| policy loss on F's ordinary held-out rows | higher by 0.0075 or more |
| value loss on the same rows | higher by 0.0075 or more |
| mean value on the same rows | moved by 0.005 or more, either way |
| distance from Stockfish's margin at the 494 sound moves | larger by 0.005 or more than F-435's |

### The rule

The first line that fits gives the word.

1. **INVALID:** a check fails (group O's rows, scorer, equal updates within a group, the same start, the seals, the trainer's flags, the share of rows that the trainer's loss found without a target). No number is shown. Repair and repeat.
2. **HARM:** a guard is broken.
3. **CARRIES OVER:** D is at least +0.010 and its interval lies above zero.
4. **DOES NOT:** the interval's upper end is below +0.010.
5. **UNRESOLVED:** anything else.

### Did the net take the lesson in?

O's and T's final nets are also read at 480 of the mistakes that T was taught (and at 120 of its sound moves). **The lesson counts as taken in if T has gone at least 25% of the way** from O's margin to the taught margin there. In HS this number was about 4%.

### What each outcome means

| word | and | what it says | what follows |
|---|---|---|---|
| CARRIES OVER | the order of the two moves is better, and the margin rose more at the mistakes than at the sound moves | The correction reaches unseen mistakes, as Stockfish judges them. | The [match](#what-comes-after) |
| CARRIES OVER | the order is not shown to be better | Only a change of calibration is shown. | No match; the owner decides |
| CARRIES OVER | the order is better, but the margin is not shown to rise more at the mistakes than at the sound moves | Only distrust of the net's own favourites is shown. | No match; the owner decides |
| DOES NOT | lesson taken in | **Closed for this net size and this number of mistakes.** The net learned the corrections where they were taught, and less than +0.010 of it reached other mistakes. More visits are not the missing piece. | No arm |
| DOES NOT | lesson not taken in | **Closed at this dose only.** The net did not even learn them where they were taught. A larger dose or a larger net stays open. | No arm |
| HARM | | The lesson costs too much on ordinary positions. The reading says what the margin alone would have given, and that answers the question of this test. | No match, no arm |
| UNRESOLVED | | The interval holds both. | The owner decides; no match |

"Better" and "more" mean that the lower end of the interval lies above zero. **DOES NOT means less than +0.010, not nothing:** if D's interval lies above zero, the reading says that the margin did rise, but by less than asked for.

DOES NOT says nothing about many more mistakes. A live line would find new ones every generation, and this test teaches about 33,000 from twelve. DOES NOT closes nothing about other lessons: labels on ordinary positions, a larger net, or a search that finds the mistakes while it plays.

### What could fake a pass

- **Flatter values.** At the 596 mistakes the nets still have a negative margin (about −0.05), so pulling every value 10% closer to 0.5 raises it by 0.005. Three things stand against this: the scale of the labels, the order of the two moves, which HS's rule already
  asks for, and a reported second margin with every net brought to the same spread of values on ordinary rows.
- **Distrust of its own favourites.** Every taught move was F's own choice, and four of five were mistakes. So the cheapest thing to learn is to rate every move of its own a little lower. The margin at the 596 mistakes would then rise, and at the 494 sound moves just as
  much. **The fourth guard does not catch this:** today's margin at the sound moves is −0.029 and Stockfish's is +0.003, so such a shift brings the net nearer to Stockfish there, up to a shift of about 0.06. That is why the match also needs **D minus the same
  difference at the sound moves**, with its interval above zero. Whole games are drawn for it, as for D. On the banked groups its interval is ±0.003 wide (S − O −0.0017, P − O −0.0027). A blind shift of 0.015 on S's scores leaves it unchanged.
- **More updates:** see [the dose](#the-dose).

### Reported beside it, deciding nothing

- the move that T chooses with 256 searches at the 596 mistakes and the 494 sound moves, and what it loses, against O's banked moves; the same nets, search and judge as in HS's extra readings;
- the second set, the 192 mistakes made in matches: margin, order, and the loss of the chosen move;
- the log odds that the raw policy gives the better move against the wrong one, at taught positions and at both sets;
- all readings after windows 4 and 8.

## What comes after

**After CARRIES OVER with a better order: a match, and no live arm without it.** T's five final nets and O's five play the same outside opponent, Stockfish at 1,024 nodes, at 256 searches, as in [run VO's panel](2026-12-20-rl-scratch-vo-deeper-collection-second-look.md).

- **Size:** 400 openings with both colours for each net, the same openings for T and O: 8,000 games, about 2.1 GPU-hours at the panel's pace.
- **What it can resolve:** in VO's panel four nets a side with 3,200 games each gave a standard error of 7.9 Elo. Five a side with 4,000 games each should give about 7.1, so an interval of about ±16 Elo. A true gain of 23 Elo is seen four times in five. **A gain
  of 10 would mostly stay open.**
- **Rule:** a live arm is proposed only if the interval of T − O lies above zero. T's nets have had more updates than O's, so even then the arm has to be run at equal time, and that arm decides.
- The match gets its own short record before it is played.

**Another label, also only after a pass (the owner's idea):** T's rows with the average of Stockfish's value and our own search value. A sample of start games suggests why: against the results of our own games the average predicts better than Stockfish alone,
against a deep Stockfish search it does not. It would be a run of its own with its own record. Nothing is built for it.

A second dose (two presentations) is not planned. It would be worth its time only after a pass, to make a live arm cheaper.

## The guess before anything is seen

Written on 2026-12-23 before any run. **The most likely single word is CARRIES OVER, but at less than even odds.** The author's guess for D is about +0.009, with +0.002 to +0.017 as a likely range.

| word | chance |
|---|---:|
| CARRIES OVER | 35%, of which a quarter with a rise that is no larger at the mistakes than at the sound moves |
| DOES NOT | 25% |
| HARM, most likely by the policy loss | 25% |
| UNRESOLVED | 15% |

At its own positions T should go 25 to 40% of the way. The reason for the caution: in twelve generations plain self-play moved the margin by only 0.0036, and most mistakes are single tactics that look alike to a value head only in part.

## Cost and stops

- **GPU:** an update took 0.23 s in the fastest of the earlier runs and 0.35 to 0.55 s in group O's, which ran beside other work. T makes about 1.42 times as many updates as O. So five runs take **1.4 to 2.8 hours**, and scoring and searching about ten minutes more.
  Heavy CPU work beside it can double that (0.85 s was the slowest). A run is stopped after 90 minutes.
- **CPU:** the replies (about two hours) and the rows (about an hour) are made before the slot, by one process at nice 19. After the GPU is free, Stockfish judges the newly chosen moves for about 20 minutes.
- **Stops:** `HOLD` or `STOP` in the bank ends the drive at the next window. A new launch goes on after what is sealed. A stage that the GPU gate refuses is tried again after ten minutes, six times at most.
- **Before each GPU stage** the check refuses if the long line is not held, the larger net's run is still open, anything else holds the GPU, a tool is not the merged one, or the plan is not the registered one.
- **Recovery:** nothing to undo. Only this run's own bank is written.

## Proven before launch, on the CPU

All stages ran in order on tiny nets, on the banks of the proofs of run HS and of group O: four generations, five seeds, 602 taught positions.

- **The changed flags alone change nothing.** O's rows without any taught row, trained with T's flags, gave the same net as the banked tiny O run, bit for bit: all 116 averaged tensors after windows 2 and 4, and all 413 tensors of the last checkpoint with its
  optimizer. So a row without a target trains on its game result exactly as before.
- **The taught rows are encoded as F's own.** 1,190 positions that F had stored itself were rebuilt from their moves by the tool. Inputs, legal moves, hashes, types and the index of the move played were equal in every row.
- **The loss found the targets.** The trainer warns how large a share of the rows had no target of their own. In all 20 windows of the proof that share equals the one counted from the stores and the lists of presented rows, to the fourth decimal. The reading checks this for
  every window of the real runs too; the trainer's own summary field cannot show it, because it only repeats the setting.
- **The dose is real.** By the trainer's own lists of presented rows, each of the five runs presented all 2,408 taught rows exactly four times. The mean target of the taught rows is exactly 0.5.
- **The reading runs to its end,** with every line that this record names. In this proof the rule itself gives INVALID, because group O's tiny nets cover 49.7% of the way of the tiny main line and HS's check asks for 50%. The same happened in the proof of
  the extra readings; the real group O covers 93% and passes. With this one check left out, all others pass and all numbers print. They mean nothing for nets of this size.
- **The new searches agree with the banked values:** over all 41,861 the value of the move played correlates at 0.99 with the finder's.
- **Tests:** `tests/test_taught_mistakes.py`, 38 cases. 36 faults were planted in the tool one at a time, among them swapped values, the wrong move as target, judging positions let in, a fifth presentation, a skipped check and a skipped comparison with the sound moves. The tests catch every one.

Not proven here: the GPU stages at full size. They are HS's own commands with the three flags changed, and the drive stops at the first check that fails.

## The frozen inputs

| | |
|---|---:|
| positions taught | 41,220: 32,976 mistakes and 8,244 sound moves |
| rows, each on a board of its own | 164,880 |
| taught margin, better move minus the move played | 0.254 at mistakes, 0.005 at sound moves |
| mean value target | exactly 0.5 in every generation |
| rows in the twelve generations | 1,179,516: O's 849,756 and 329,760 taught ones (each stored twice) |
| planned presentations of a taught row | 4 |
| updates a run | 4,345 (O: 3,058) |

- **Checked after they were made,** by a script of its own: every ordinary row equals O's in every field but the stored search value; every position is stored twice; no board stands in two taught rows; none is a judging position; no taught game number is a held-out one.
- **Hashes (sha256):** the plan `09db91ac3bd1483f5b5349521638cb800b3481dbfaaecf83b3274cce5d906b3d`, the list of taught positions `0c4cc406d7c438b9f9f15fd3e9ee25b03ff7d85307affa065db9ee45e74741e0`, the record of T's twelve stores
  `af7830a15e85a8f86a8deeb96a83b84fbe9a07247b6f7310e211dd420bc13b5c`. The launch checks them, and each run hashes every store again before it starts.
- The plan was written again after the 25% line had been added to it. All twelve lists of positions came out the same, so the replies searched for the first plan are valid.

## Limits

- **One start and one draw of games and lists.** The interval holds the scatter between training seeds and between the judging games. It does not hold another draw of mistakes or another start net.
- **The mistakes are F's, found by Stockfish,** from generations 434 to 446. T trains from generation 435, so it is also taught mistakes of later nets. A live arm could only teach what it has already played.
- **The taught values come from the same engine that judges the 596** (there with a million nodes, and with an older Stockfish as second judge). Errors that both share would count as learning.
- **Only one net size.** What a larger net would do with the same lesson is not tested.

## Verdict on 2026-12-23

**HARM. The lesson costs too much on ordinary positions. No match, no arm.** Two guards are broken, the policy loss and the mean value. The margin alone would read DOES NOT, and that answers the question of this test: the margin did rise at unseen mistakes, but by less than the 0.010 asked for.

**Evidence.** [`decision.json`](source/2026-12-23-taught-mistakes/decision.json) is the registered reading as the tool wrote it. The tool is run HS's, so the file calls T "S" and O "P". [`identity.json`](source/2026-12-23-taught-mistakes/identity.json) names what
it rests on. No check failed, and in all five runs every taught row was presented exactly four times.

**How it ran.** A second driver trained the runs, three beside each other and then two, through [`side_by_side.py`](2026-12-23-nets-side-by-side.md). Three nets trained that way end on the same bits as alone. Commands, checks and rule stayed as registered. It took 93 minutes of GPU time.

### The guards

| T − O after window 12 | difference | limit | |
|---|---:|---:|---|
| **policy loss** | **+0.0175 [+0.0151, +0.0199]** | +0.0075 | **broken** |
| value loss | −0.0045 [−0.0091, +0.0001] | +0.0075 | held |
| **mean value** | **−0.0056 [−0.0068, −0.0044]** | ±0.005 | **broken** |
| distance from Stockfish at sound moves, T − F-435 | −0.0015 | +0.005 | held |

- **The policy loss decides.** It was over the limit after window 4 (+0.0078) and after window 8 (+0.0152) too. On these rows F-435 has 1.2889, O 1.2598 and T 1.2773. So T kept 40% of what twelve generations of self-play brought O. An [extra reading](#read-on-2026-12-23-1605) finds no harmless reason for it.
- **The mean value alone would not show damage.** Computed after the result: the side to move scored 0.511 ± 0.005 in these games. O says 0.518 and T 0.512, so T moved towards the results. The taught rows have a mean target of exactly 0.5, which probably explains the shift.

### The deciding reading

| Margin after window 12, at the 596 mistakes | value |
|---|---:|
| **D = T − O** | **+0.0054 [+0.0018, +0.0090]** |
| T, five runs | −0.0422, −0.0426, −0.0427, −0.0429, −0.0428 |
| O, five runs | −0.0486, −0.0476, −0.0490, −0.0465, −0.0486 |
| F-435, where all runs began | −0.0516 |
| Stockfish | +0.2157 |

| T − O after window 12 | difference |
|---|---:|
| value after the better move | +0.0148 [+0.0114, +0.0183] |
| value after the wrong move | +0.0094 [+0.0060, +0.0128] |
| mistakes with the right order | +3.7 [+1.2, +6.1] percentage points, from 31.1% |
| margin at the sound moves | +0.0023 [+0.0002, +0.0043] |
| rise at the mistakes beyond the rise at the sound moves | +0.0031 [−0.0010, +0.0072] |
| margin with all nets on one scale | +0.0048 [+0.0011, +0.0084] |
| margin at the second set, 192 mistakes from matches | +0.0096 [+0.0016, +0.0176] |

D was +0.0055 after window 4 and +0.0061 after window 8. So it did not grow with the dose, while the policy loss did.

### What the value head took in

**It did not take the lesson in, by the registered line:** at 480 of the mistakes that T was taught, the margin went 4% [3%, 5%] of the way to the taught one. 25% was asked for.

| Raw value for the side that has just moved, at taught mistakes | O | T | T − O | taught |
|---|---:|---:|---:|---:|
| after the better move | 0.4104 | 0.4309 | +0.0205 [+0.0166, +0.0244] | 0.5256 |
| after the move played | 0.4537 | 0.4623 | +0.0086 [+0.0051, +0.0121] | 0.2727 |
| margin | −0.0433 | −0.0313 | +0.0119 [+0.0081, +0.0157] | +0.2529 |

The two upper rows and everything in the list below were computed after the result, from the banked scores and games. The ± there hold the draw of the positions, not the scatter between seeds.

- **Plainly:** T had labels that are nearly exact, each four times, for both moves. It still rates the wrong move above the better one, on average even at these very boards.
- **What it did learn lies on the better move.** Part of both rises is the shift of the mean value that broke its guard: on ordinary rows with the same value and about the same ply, the side that has just moved rose by 0.008 and 0.007 as well. Beyond that the value rose by
  0.012 ± 0.004 after the better move and by 0.002 ± 0.003 after the move played. That second value should have fallen by 0.18, so it did not take in its label at all. At the 596 mistakes it looks alike: 0.007 ± 0.003 and 0.002 ± 0.003.
- **The lesson fades.** The margin rose by 0.021 at mistakes last shown in window 12, by 0.012 at those of window 10 and by 0.002 at those of window 7. Windows 11 and 12 against 7 and 8: +0.012 ± 0.008, and above zero in all five runs. But even the freshest boards went only 7% of the
  way, so fading does not explain the miss of the 25% line.
- **So noisy labels were not all that held the lesson back in run HS.** With them gone, and with twice the presentations, the two moves are still hardly told apart: at these boards the order is right in 39.2% of the cases, against 35.5% for O.
- **A comparison above has to be corrected.** The record puts HS's 4% beside the 25% line, but that 4% was read on the value after the better move and not on the margin. On HS's own measure, at its 480 starts (443 of them were taught to T too), T went 14% of the way from O to
  Stockfish and S 5%. (Counted from P, as HS did, S has the 4% and T 13%.) The stronger lesson did move that value about three times as far. T differs from S in labels, dose and number of positions at once, so this does not say which of them did it.

**What is left as an explanation.** This run cannot tell these apart, and all may hold:

1. **The pull on the value head is weak.** Its learning rate is half of the body's, and the value loss weighs a quarter of the policy loss.
2. **One look may not be enough.** The two boards differ by one move, and many mistakes only show after some moves of calculation.
3. **Other rows overwrite the lesson.** About 70% of the rows are ordinary ones, about other boards, and the lesson does fade. They do not teach the opposite: after the taught mistakes the side that erred scored only 0.322 ± 0.005 in F's own games. The taught value is 0.273, and O says 0.45 at the 480.

**What does not follow.** Nothing about a larger net, a larger dose or many more mistakes. Nor that a value head cannot learn this. Labels on ordinary positions are another question too.

### Reported only: the policy and the searched move

**These decide nothing, and they do not weigh against the verdict.**

| T − O after window 12 | taught mistakes | the 596 mistakes | 192 mistakes from matches | 494 sound moves |
|---|---:|---:|---:|---:|
| log odds of Stockfish's move against the move played, raw policy | +1.12 [+1.00, +1.23] | +0.22 [+0.17, +0.27] | +0.15 [+0.06, +0.24] | +0.13 [+0.08, +0.18] |
| loss of the move chosen with 256 searches | not searched | −0.0088 [−0.0141, −0.0034] | −0.018 [−0.030, −0.006] | −0.0011 [−0.0023, +0.0001] |
| the same loss for O | | 0.0615 | 0.1307 | 0.0054 |

- **The policy did take the lesson in,** and some of it reached mistakes that T had not seen. At the taught mistakes the log odds rose from −1.35 to −0.23, so on average it still prefers the wrong move, but only just.
- **The selection flatters T.** These positions were chosen because the move of F, or of our net in a match, was wrong there. Any net that merely moves away from F's choices gains at them.
- **Part of it is just such a move away.** At the sound moves both moves are equally good, and there the policy shifted from F's move to Stockfish's too, by 0.13 against 0.22 at the mistakes. (This cell was computed after the result, from the banked scores.) The chosen move loses no
  less there. What the shift costs on ordinary positions is the policy loss above.
- So this is no sign of playing strength, and by the rule no match follows.

### The guess and what came

| | guess | result |
|---|---|---|
| word | CARRIES OVER 35%, DOES NOT 25%, HARM 25%, UNRESOLVED 15% | HARM |
| why HARM, if it comes | the policy loss | the policy loss, and also the mean value |
| D | about +0.009, likely +0.002 to +0.017 | +0.0054: inside the range, below its middle |
| way gone at its own positions | 25 to 40% | 4%: far off |

The guess took it for granted that a net learns what it is shown four times. For the value head that was wrong.

## Exploratory: what the rise of the policy loss is made of

**This decides nothing and does not reopen the verdict.** The coordinator asked for it after the result was known: HARM, by a policy loss that is 0.0175 higher than O's. The plan below was written and committed before any of its numbers was computed.

**The question.** How much of the 0.0175 is only a sharper or flatter policy, and how much is a shift from the moves of F's own search towards Stockfish's? Neither would mean that T's net knows less about ordinary positions. What is left over would.

**What is read,** on the CPU, from the ten banked final nets, with [`hs_policy.py`](source/2026-12-23-taught-mistakes/hs_policy.py.txt):

- **Rows:** the 4,534 of the 22,904 held-out rows whose game number ends in 0 or 1. All of them would take more than two hours.
- **Stockfish's move** on each of these rows: 20,000 nodes, as in the finder.
- **Sharper or flatter:** the policy loss of every net after one factor on its logits that suits it best, fitted on the other half of the games. Also the entropy.
- **Agreement:** how often the net's first move is the stored target's first move, and how often it is Stockfish's.
- **The split.** O's net is changed as little as possible to imitate T's net of the same seed: by one factor on all logits, by one bonus on Stockfish's move, and by both together. The policy loss of each imitation says how much of the rise that kind of change brings.
- **Where the rise lies:** on rows where the target's first move is Stockfish's, and on the others.

Each difference is T − O with the interval of the deciding reading.

**The guess.** T's policy is sharper, because a taught row names a single move. Factor and bonus together explain less than half of the rise.

### Read on 2026-12-23, 16:05

**Neither a flatter policy nor a shift towards Stockfish's moves explains the rise.** T's policy fits F's search less well on ordinary positions, and that is a real loss of fit. The verdict stays as it is.

[`policy_reading.json`](source/2026-12-23-taught-mistakes/policy_reading.json) holds every number. The losses of all ten nets agree with the run's own scorer to 0.00002 a row.

| T − O on 4,534 rows of 246 games | difference |
|---|---:|
| policy loss | +0.0164 [+0.0108, +0.0220] |
| policy loss, each net with its own best factor | +0.0168 [+0.0113, +0.0223] |
| entropy | +0.0496 [+0.0457, +0.0536] |
| first move is the target's | −0.5 [−1.2, +0.3] percentage points, from 59.4% |
| first move is Stockfish's | +0.3 [−0.2, +0.8] percentage points, from 44.4% |
| policy loss where the target's first move is Stockfish's (2,361 rows) | +0.0101 [+0.0034, +0.0168] |
| policy loss on the other 2,173 rows | +0.0233 [+0.0148, +0.0318] |

| O's net, changed to imitate T's | what that does to its policy loss |
|---|---:|
| flatter, by one factor of 0.92 | +0.0010 [−0.0008, +0.0029] |
| a bonus on Stockfish's move, of −0.02 | +0.0030 [+0.0022, +0.0038] |
| both, a factor of 0.91 and a bonus of +0.06 | −0.0066 [−0.0088, −0.0044] |

- **T is flatter and not sharper.** That costs almost nothing, because O's policy is a little too sharp for these targets. With its own best factor for each net the rise is as large as before.
- **Once T's flatter policy is allowed for, it does lean towards Stockfish's move, but only slightly.** Both changes together would have lowered the loss, since that move is also the target's first move on 52% of the rows. So they explain none of the rise.
- **The loss rose on both kinds of rows,** also where the target and Stockfish name the same move. A mere shift towards Stockfish would have lowered it there.
- **The guess was wrong about the direction** (sharper) and right that the two changes explain less than half.

**Limits.** The loss measures how well a net predicts F's own search, not how well it plays. No clear change is shown in how often the first move is the target's or Stockfish's. The split knows one factor and one move of Stockfish's a row, so a lean towards other good moves would count as "left over".
