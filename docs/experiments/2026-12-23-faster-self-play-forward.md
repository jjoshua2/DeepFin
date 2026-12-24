# 2026-12-23 · FF · Is the network forward of self-play 1.5 times as fast when the same network is written differently?

**Ended on 2026-12-23: NO for the rewritten forward, GO ON for two of three convolutional shapes, and a compiled form as the better lead. See the [verdict](#verdict).** The text up to there is the registration, written before anything ran on the GPU. Forwards and single searches only: no game is played, no net is trained, no run is changed.
A second part with its own switch and its own rule measures three convolutional nets, untrained, for their speed.

## Why

- Self-play replays captured CUDA graphs of the plain, uncompiled forward. About half of its time follows the card's time of that forward.
- Today's forward launches 549 kernels. It moves 32 MB of memory for a position, and only 354 million multiply-adds. Most of the kernels are casts between number formats, and steps that could be one.
- A test of this was prepared on 2026-12-22 and never ran. This record replaces it.

**Hypothesis.** The same weights, in a forward with a third of the kernels and in fp16 throughout, give at least 1.5 times as many rows a second in self-play's own evaluator, and their answers are at least as near to the exact network as today's.

**Control.** Today's network in the same evaluator, in the same session.

## What a faster forward can bring

For four nets that are slower than ours, both times are known: that of a forward on the card ([the shapes' record](2026-12-23-cost-of-net-shapes.md)) and that of play by the clock ([run BN's record](2026-12-23-bigger-net-stage1.md#the-five-shapes): one reading from a quiet machine, the others from a full one).
**Between 46% and 63% of the time of play follows the card.** With that share:

| Forward | generations a day, quiet machine (284 of 360 s are play) | full machine, as on 2026-12-23 (416 of 616 s) |
|---|---:|---:|
| × 1.25 | × 1.08 to 1.11 | × 1.07 to 1.09 |
| **× 1.5** | **× 1.14 to 1.20** | **× 1.12 to 1.17** |
| × 1.75 | × 1.18 to 1.27 | × 1.15 to 1.22 |
| × 2 | × 1.22 to 1.33 | × 1.18 to 1.27 |

An earlier estimate of ours, × 1.22 to 1.33 for a forward 1.5 times as fast, was too high: it took nearly all of play as waiting for the card. The share is read from slower nets; for a faster one it may be smaller.

## Which ways of writing the forward get a place

The bounds come from fits of measured card times (16 nets, up to five batch sizes) to kernels, bytes moved and multiply-adds. With all three, eight nets like ours are met within 3% (up to 256 rows) and 8% (up to 512); this gives the lower ends. Bytes alone, or bytes and kernels, are 7 to 15% off and give the upper ends.
Generations are for the quiet machine.

| Way | Kernels | MB a position | Forward | Generations, at most | Place |
|---|---:|---:|---:|---:|---|
| today | 549 | 32 | 1 | 1 | control |
| **`lean16`**: everything in fp16 | 180 | 13 | × 1.7 to 2.5 | × 1.42 | **yes** |
| `lean`: today's formats, fewer kernels | 266 | 19 | × 1.4 to 1.7 | × 1.26 | yes: the fall-back if fp16 fails |
| larger rows for a replay | 549 | 32 | up to × 1.08 (measured: 256 rows are the best size) | × 1.04 | no |
| another attention kernel, even if it cost nothing | 525 | 29 | × 1.08 to 1.13 | × 1.06 | no |
| only the attention bias in bf16 | 556 | 29 | × 1.04 to 1.12 | × 1.06 | no: `lean` has it |
| everything in bf16, not rewritten | 281 | 19 | × 1.4 to 1.7 | × 1.25 | no: slower than `lean16`, and twice today's rounding error |
| perfect fusion of all steps between the matrix products (`torch.compile`, TensorRT) | 83 | 7 | × 2.3 to 5 | × 1.66 | one look, for information |

- **`lean16`.** fp16 has 11 significant bits, bf16 has 8, and the card multiplies both equally fast. Its range is no danger here: the largest number inside the net, over 256 real positions, is 449 (the limit is 65,504). Queries, keys and values come from one product, the relation term is folded into
  smolgen's last weights, and one kernel normalises the bias instead of five.
- **`torch.compile`** cannot decide anything here, whatever its speed. Every collect process would compile or load 13 batch sizes in every generation, six processes at once; a few seconds for each eat the whole gain. It would need graphs packaged beforehand whose weights are exchanged. The cell `fused` shows
  whether that work could pay.
- **TensorRT** is not installed, and its PyTorch bridge has no build for our CUDA version. It would need a new engine or refitted weights in every generation. Its best case is the same row as `torch.compile`'s.
- **FP8** stays out: it damaged the policy.

## The run

Every arm is the collect's own evaluator (captured graphs, pinned copies, one wait) around the same weights, the averaged net that played generation 489. Only the code of the network differs ([`fastnet.py`](source/2026-12-23-faster-self-play-forward/fastnet.py.txt)).

| Cell | What it does | Minutes |
|---|---|---:|
| `one_today`, `one_lean`, `one_lean16` | one process: whole calls and the card's time of a replay at seven batch sizes; the answers on 4,096 stored positions | 2 |
| `refs` | the answers of the exact network (fp32), and of today's code with fp16 instead of bf16 | 0.5 |
| `search` | a search of 100 from 2,048 real positions, one a game, with the line's search settings; every arm gets the same random numbers | 2 to 4 |
| **`mix1`, decides** | six processes at once play the line's own order of batch sizes (63% of the forwards have 128 rows or fewer); nine crews, three for each arm, two windows of 8 s each | 7 |
| second part, only with its switch | see below | 3 to 14 |
| `flat`, `fused`, `parts` | for information: `lean16` on a net 384 wide with 6 blocks; compiled graphs at two sizes; where today's time goes | up to 9 |

**About 14 minutes to the verdict and 20 in all, 30 at most. With the second part about 34 in all, 45 at most.** On a full machine the start of the processes takes longer.

## The rule, fixed before the start

**The deciding number** is `x`: rows a second of an arm over today's, both with six processes, from the means of whole crews. Its range is a 95% interval with at least 1% scatter between crews, so at least ±2.3%.

```bash
python -B fwdtest.py read --out <bank>/run      # the driver runs it at its end; it prints VERDICT and NEXT
```

| Word | When | What follows |
|---|---|---|
| **YES** | the whole range is at 1.5 or more, and the answers pass | a switch in the collect's evaluator, off by default; four generations of self-play each way by the clock. The main line takes it up only with a record of its own (below) |
| **SMALLER GAIN** | the whole range is at 1.25 or more, and the answers pass | the same switch, when nobody has to wait for it. No work on compiled graphs, unless `fused` shows 1.25 times more than `lean16` |
| **NOT RESOLVED** | the range crosses 1.5, or 1.25 | the deciding cell once more (8 minutes), at most twice, and refused after any other word; all are read together. Still open after the third: the lower word |
| **NO** | the whole range is below 1.25, or the answers fail | today's forward stays. If only the answers failed, a form with some parts in a finer format would be a new test |
| **UNREAD** | a check below fails, or a cell is missing | no verdict. Also when an arm is too slow anyway. Missing cells: the same command. A finished cell at fault: `REDO="<cell>"` sets it aside and plays it anew, and is refused after any other word |

If both arms pass, the better word counts, then the faster arm.

**The long line cannot simply switch.** Its record allows new code at a change of link only if games and rows stay as they were ([its confounds](2026-12-23-rl-scratch-long-line.md#confounds)). Another rounding changes some games, as another seed would. So a faster form begins with a new record, from a sealed end of that line.

### How far the answers may move

Everything is measured against the exact network (fp32), because today's path is not exact either. **An arm passes if it is about as near to the exact network as today's path, with which every game of the line was played.**

| Reading | Limit | Today, on the CPU | For comparison: one generation of training |
|---|---|---:|---:|
| prior over the legal moves, mean total variation distance, 4,096 positions | 1.25 × today's, and 0.010 | 0.006 | 0.044 |
| value (win minus loss), mean difference | 1.25 × today's, and 0.006 | 0.004 | 0.026 |
| prior, largest distance at one position | 0.10 | 0.02 | |
| value, largest difference | 0.10 | 0.02 | 0.16 |
| positions where the best prior move changes | 1.25 × today's + 8 | 1.2% | 4.9% |
| **moves chosen by a search of 100** that are the exact network's, 2,048 roots | today's share − 1.5 points | 24 of 24 | |
| answers inside these searches that are not numbers | none | none | |
| policy target of these searches, mean total variation distance | 1.25 × today's | 0.030 | |

The two caps on the largest difference are there for errors that are rare and gross: an arm that is exact except at 1% of the positions would pass every mean. The means' caps allow about a quarter of what one generation of training changes. The search also runs once with other random numbers: that shows how little a move means that flips here.

### When nothing may be read

- The deciding cell lacks a crew or a window, or another job was on the card after a crew.
- Today's graph is more than 10% away from its known time on the card (3.975 ms for 256 rows, 8.601 ms for 512).
- Today's values are more than 0.003 from those that the collect itself stored at these positions.
- The answers were compared on fewer than 4,096 positions or 2,048 searches.
- A process did not run what its arm says: other code, other number format, or batches outside the captured graphs. Every process reports it.
- With today's path the card gives less than 95% of the 38,900 real rows a second that play itself takes from it on a quiet machine. A card that waits for the processor can hide a gain, and it can also make one: then the launches count, and the rewritten form has fewer.
- Six processes gain more than 1.10 times what the card's time alone allows (`one_today` over the arm's cell, over the line's batch sizes). Copies and launches do not shrink with the net, so something else made the difference.
- A cell was made by other code. Every cell holds the digest of the test's files and the commit of the network's code. Another one is neither kept nor read.

**Stops.** The GPU gate is asked before every cell and after every crew, without its override; a foreign process ends the run. A marker file or TERM stops it at the next cell or at once. Nothing begins after the time limit, and a cell or crew that reaches it is ended there and stays unfinished.

**Recovery.** The run writes only into its own bank and changes no code in use. The same command does the missing cells. An unfinished deciding cell is played anew as a whole. After a repair of the code all cells are played anew, and the old ones are set aside, not deleted.

## Second part, with its own switch: would a convolutional net be faster still?

Convolutions move little memory, and memory is what holds today's net up. Three shapes ([`shapes.py`](source/2026-12-23-faster-self-play-forward/shapes.py.txt)), **untrained, for their speed only**: a 3 × 3 convolution on the 175 planes; blocks of two 3 × 3 convolutions, where every second block feeds the mean and the maximum of a quarter
of its channels back; then 64 tokens of 256, and today's policy and value heads. bf16, channels last, batch norm taken as folded into the weights. Heads and attention blocks are written as in `lean16`, or the shapes would lose for the wrong reason.

| Shape | Parameters | Kernels | MB a position | Million multiply-adds | Forward, expected |
|---|---:|---:|---:|---:|---:|
| 6 blocks × 224 channels | 7.2M | 65 | 3 | 390 | × 1.9 to 3.0 |
| 12 × 160 | 7.2M | 110 | 4 | 390 | × 1.6 to 2.6 |
| 4 × 256, then two of today's attention blocks with small smolgen | 8.4M | 90 | 6 | 417 | × 1.3 to 2.4 |

The multiply-adds are as many as in today's net, so the gain ends where the arithmetic begins. How fast this card convolves so small a board nobody has measured; that is the open number.

1. **Each shape alone** (3 minutes): the card's time at the seven batch sizes, weighted by the line's own mix, once with cuDNN's own choice of algorithms and once with timed ones. The faster setting counts.
2. **Six processes** (up to 11 minutes): today's net, the best rewritten form that keeps the answers, and the shapes that can still reach the lines. Copies do not shrink with the net, so whole calls gain less than the forward; a shape whose card time is below 95% of a line is out at once. Three crews an arm. The checks of the first part hold here too.

**Rule.** A shape goes on only if its whole range is at **2.0 times today's net and at 2.0 times the best rewritten form**, both with six processes. If no rewritten form keeps the answers, the first line alone counts.

| Word | What follows |
|---|---|
| **GO ON** | a record of its own: the shape and today's net learn the same banked rows from new weights, then play each other at equal searches |
| **STOP** | no convolutional net |
| **UNREAD** | the first part is unread, or a cell is missing: no verdict |

**Why both lines stand at 2.0.** Twice today's net means × 1.22 to 1.33 generations a day on a quiet machine and × 1.18 to 1.27 on a full one. But the fair comparison is the rewritten form, which needs no training. The second line was first proposed at 1.4. If the rewritten form gives 1.75, that would add only
× 1.08 to 1.12 (quiet) or × 1.06 to 1.09 (full). By the growth law (160 Elo × ln of the generations) this is 10 to 17 Elo in the long run, less than one of our matches can resolve, and a net half as large must first lose less than that. At 2.0 it is × 1.14 to 1.22 and × 1.11 to 1.17, **worth 17 to 32 Elo**.
A shape then needs about 3.5 times today's speed, more than expected of any of the three; STOP is the likely result.

## Confounds and limits

- **A full machine.** The six processes hardly compute, so the card should be the limit. The arms alternate, so a changing load touches all alike. If the processors do slow the crews, the gain can come out too small or too large, and the two checks of the card's pace above are there to say UNREAD.
- **No games.** The players' own work is missing. The generations above are an estimate; only self-play by the clock can confirm it, and nothing is adopted before that.
- **The searches** leave out tablebase probes at the leaves, for all arms.
- **Other nets.** `lean16` covers nets with smolgen, also a small one. Nets with attention links are refused by the code and need their own version; what is learnt here about fp16 and casts holds for them too. Their costs against ours would have to be measured again after a YES.
- **Strength** is not measured. The limits above stand in for it. For the shapes nothing stands in for it.
- **fp16 and later nets.** A net that grew numbers above 65,504 would break. The switch would have to check this for every new net.
- Two arms have a chance to pass, and three shapes. With the scatter expected here that does not matter.

## What had to change in the test of 2026-12-22

It could not have started. It took every lock of another bank for a GPU job, also those of the long line's driver, which stay held in a gap, and the common lock of the processor jobs. It did not ask whether the line was held. Its code was older than the attention links, and its two
cells on other shapes have been answered meanwhile by [the shapes' record](2026-12-23-cost-of-net-shapes.md). It had no fp16, no check of whole searches, and its rule went by a model of play that the slower nets do not bear out.

## Checked on the CPU

- **The same network.** In fp32 the rewritten code gives the original's outputs (tests: a tiny net with every folded term switched on; and 128 real positions with the real weights). Each folded term is changed in turn, and the rewrite follows. Nets of another design are refused.
- **The shapes** compute what this record says: a tiny one is worked out by hand in fp32 beside its bf16 code.
- **Both rules** are tested on made-up runs: every word, and one planted failure for each check. Twenty-three faults planted in the code are all noticed.
- **Rounding, with the card's number formats by hand,** 128 real positions against fp32: today 0.0062 (prior) and 0.0042 (value); `lean` 0.0063 and 0.0043; **`lean16` 0.0014 and 0.0009.**
- **The whole driver** ran through on the CPU with tiny sizes, both parts, down to the reading. It said UNREAD, as it must: the CPU's speed is not the card's. That was before the reviews; the repaired parts ran again one by one.
- **Whole searches** of 100 from 24 real positions, against the exact network: today's path and `lean16` chose its move all 24 times. The policy targets were 0.030 off with today's path and 0.012 with `lean16`. The exact network itself with other random numbers chose the same move 20 times, with targets 0.027 off.
- **The lines that need a card** ran against stand-ins for graphs, streams and events. The compiler takes `lean16` as a whole.
- **Not checkable without the card:** its speeds, fp16 and convolution kernels inside captured graphs, cuDNN's timed choice before a capture, and the memory of six processes.

## Verdict

**Read on 2026-12-23. The run took 22 minutes of the card, 20:13 to 20:35.**

- **First part: NO.** The better form, `lean16`, gives 1.12 times as many rows a second as today's forward [1.09, 1.14]; 1.25 was the least. Its answers pass every limit. **Today's forward stays.**
- **Second part: GO ON** for 6 × 224 and 12 × 160, **STOP** for 4 × 256 with attention.
- **Two of our expectations were wrong.** We expected `lean16` at 1.7 to 2.5, and we expected every shape to stop.
- **The GO ON is flattered by our own second line.** It compares the shapes with `lean16`, and `lean16` turned out slow. The same net compiled takes about half of its time at 170 and 512 rows, the two sizes that were timed. That removes most of the shapes' lead there. So the compiled form should be tested before any shape learns.

### First part

| | Card alone | Six processes | Answers | Word |
|---|---:|---:|---|---|
| `lean` | × 1.05 | × 1.06 [1.04, 1.09] | as good as today's | NO |
| `lean16` | × 1.16 | **× 1.12 [1.09, 1.14]** | as good as today's | **NO** |

| Distance from the exact network | Limit | today | `lean` | `lean16` |
|---|---:|---:|---:|---:|
| prior, mean | 0.0079 | 0.0063 | 0.0061 | **0.0014** |
| value, mean | 0.0054 | 0.0043 | 0.0043 | **0.0008** |
| best prior move changed, of 4,096 | 63 | 44 | 36 | **6** |
| same move after a search of 100 | 93.4% | 94.9% | 95.5% | **98.6%** |
| policy target of these searches | 0.065 | 0.052 | 0.048 | **0.015** |

- **No check failed.** Today's path gave 44,300 real rows a second. All 1.1 million answers inside the searches were numbers. Today's graphs took 9.6% (256 rows) and 7.0% (512 rows) longer than their known time. That is close to the limit of 10%.
- **Why `lean16` fell short is open.** A line through 64 and 512 rows splits a forward into a fixed part and a part for the rows:

  | | Kernels | Fixed, ms | For 100 rows, ms | Replays still waiting at the last launch, up to 256 rows (median) | Launch of a call, six processes, ms |
  |---|---:|---:|---:|---:|---:|
  | today | 549 | 0.74 | 1.65 | all | 1.1 |
  | `lean` | 266 | 0.40 | 1.75 | all | 1.1 |
  | `lean16` | 180 | **1.11** | **1.10** | **37 to 57%** | **2.0** |

- **`lean16` needs a third less time for the rows, but its fixed part is larger than today's, with a third of the kernels.** Its captured graph is also slow to launch. Whether both have one cause is not known. The card did not run dry in these readings: replays were still waiting at the last launch. So the NO holds for `lean16` as it was built. With `lean`'s fixed part the same line would give about × 1.46 on the card alone. That is an extrapolation, not a result. It is worth a short look in step 2 below.
- **For `lean` the estimate failed in the part for the rows:** it saved no time there.
- **`lean16` rounds four times less than today's forward.** That alone is no reason to change: nobody has shown that today's rounding costs strength.
- The cell `parts` is not used. It found gaps between the kernels, so its shares are not the card's.

### Second part

| Shape | Card alone, today = 1 | Six processes, against today | against `lean16` | Word |
|---|---:|---:|---:|---|
| 6 × 224 | × 3.10 | **× 2.92 [2.82, 3.02]** | × 2.59 [2.50, 2.69] | **GO ON** |
| 12 × 160 | × 2.79 | **× 2.55 [2.49, 2.61]** | × 2.26 [2.21, 2.31] | **GO ON** |
| 4 × 256 + 2 attention blocks | × 2.36 | × 2.17 [2.12, 2.22] | × 1.92 [1.88, 1.97] | STOP |

We had expected 1.9 to 3.0, 1.6 to 2.6 and 1.3 to 2.4 for the card alone. The first two came out above that. The larger error was the other one: a shape was thought to need 3.5 times today's speed, because `lean16` was expected at 1.75. It needed 2.24.

### Does something flatter the shapes?

| Question | Answer |
|---|---|
| Untrained weights | **No.** The kernels and their sizes do not depend on the weights. The card's clock was the same after every crew (2,805 to 2,850 MHz) |
| The `tuned` setting | **No.** Both settings take the same time within 1% on the card; the choice between them was chance |
| Warm-up | **No, the other way.** The first crew of 6 × 224 was 3 to 4% slower than the later two |
| **Batch norm folded into the weights** | **Yes, if such a net cannot be trained here.** Our weight averaging refuses nets with batch norm today. Another norm is not folded and costs time in play |
| The card ran 7 to 10% slower than its known pace for today's graphs | **Not known.** If that did not touch convolutions, their factors are up to 10% too high. Both would still pass, 12 × 160 against `lean16` only just (2.01) |
| **The second line** | **Yes.** See "the compiled form" below |
| **What the nets can learn** | **Not measured.** They have 7.2M numbers against 16.0M. Much of ours is smolgen; in the blocks alone the shapes have more than our 3.7M |
| **Generations a day** | **Yes, probably.** The printed × 1.23 to 1.49 rests on nets that were slower than ours. See below |

**Do 2.9 times as many rows carry over?** Only in part. On a quiet machine play already takes 38,900 rows a second, about 81% of what the card gives at its known pace. A faster net soon waits for the players instead. A simple model of six players who queue for one card, set to that 81%, gives for a quiet machine:

| Forward | Play | Generations a day |
|---|---:|---:|
| × 2.3 (about the compiled `lean16`) | × 1.08 to 1.31 | × 1.06 to 1.23 |
| **× 2.92 (6 × 224)** | × 1.10 to 1.36 | **× 1.08 to 1.26** |
| infinitely fast | × 1.16 to 1.49 | × 1.12 to 1.35 |

- The lower ends are for players who all work in step, the upper ends for work of random length.
- **The model fits the one reading by the clock from a quiet machine:** for a net with 1.46 times the card's time it says × 1.18 to 1.28, and the clock said 1.21 and 1.26. So the truth is probably below the printed × 1.31 to 1.49.
- **On a full machine it fails that test.** There play uses about 62% of the card, by the line's own counts, and the model says × 1.05 to 1.17 where the clock said 1.30. Set to that one reading, it gives × 1.07 to 1.21 for 6 × 224, in place of the printed × 1.26 to 1.39.
- **Only the clock can tell, and that takes a few minutes:** [run BN's cell](2026-12-23-bigger-net-stage1.md#the-five-shapes) for untrained nets plays 768 short games a shape.

### Outside the rule: the compiled form is a real lead

The cell `fused` was for information. It timed `lean16` and today's net through `torch.compile`, at two batch sizes. Its own way of timing reads 4 and 7% lower than the replays above, for the same captured `lean16`. The table puts everything on the scale of the replays:

| Milliseconds a forward | 170 rows | 512 rows |
|---|---:|---:|
| today's graphs, as played | 3.26 | 9.20 |
| `lean16`, captured graph | 2.88 | 6.72 |
| today's net, compiled | 1.83 | 5.98 |
| **`lean16`, compiled** | **1.50** | **3.75** |
| 6 × 224 | 1.01 | 2.86 |
| 12 × 160 | 1.33 | 3.00 |

- **At these two sizes it is the same net at 2.2 to 2.5 times today's speed,** by the card alone. Nothing has to be learnt again. Against the captured `lean16` it is 1.92 and 1.79 times as fast; the registration asked for 1.25 before any work on compiled graphs.
- **6 × 224 is only 1.3 to 1.5 times as fast as that, and 12 × 160 1.1 to 1.3 times.** Neither would have passed the second line against it.
- **If the compiled form keeps 2.2 with six processes, 6 × 224 would add at most about × 1.08 generations to it, or 13 Elo in the long run.** We had asked for 17 before a smaller net may try.
- **Not shown:** the compiled form's answers, its speed with six processes, and the other eleven batch sizes of the line. 63% of the line's forwards have at most 128 rows, and nothing compiled was timed there.
- **What stands in its way is the start.** A size took 16 to 21 seconds to compile. A collect uses 13 sizes in six new processes in every generation. The project's own packages (`scripts/build_aot_packages.py`) are compiled once and take new weights; they have run in production before.

### What follows

1. **Today's forward stays.** No switch is written.
2. **Next, by a record of its own:** the compiled `lean16`, first its answers, its speed with six processes at the line's own sizes, and why the captured `lean16` launches slowly; then real self-play by the clock, with the two shapes in BN's cell beside it.
3. **The learning test of the two shapes gets its record, as the rule says, and waits for step 2.** If the compiled form works, it is the net that a shape has to beat.

**Evidence.** [`readings.json`](source/2026-12-23-faster-self-play-forward/readings.json) holds every crew, the card's times, the answers and the hashes of the run's files. The tests compute both words again from it. The bank is `FORWARD-SPEED-20261223`.
