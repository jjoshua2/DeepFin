# 2026-12-21 · GR · Does the mature net learn faster per update with twelve blocks than with eight?

**[Verdict on 2026-12-23](#verdict-on-2026-12-23): NOT WORTH ITS COST.** The gain is smaller than 0.011 nats. This does not show
that twelve blocks cost more than they bring. Grown minus small is +0.0041 [+0.0011, +0.0071] nats of held-out policy loss. No arm
for size now; the question stays open.

**Launched 2026-12-22 04:24, read 2026-12-23 06:07.** The registration below is unchanged apart from its "Not launched" status.
Where it says that nothing has run yet, it speaks of the time before the launch.

**Registration, before any training.** A coordinator who did not write this record had it reviewed, merged it and
started it. It changes no setting of any run, plays no games and collects nothing. It trains copies of one net on rows that are
already banked.

## Why

- Our net has 8 blocks and 16.0M parameters. The
  [CPU checks of the same day](2026-12-21-net-size-and-search-budget-cpu-checks.md) (#2101) left the question of size open: the net's
  held-out policy loss stays 0.68 nats [0.63, 0.74] above the noise floor of its own targets, and nothing measured there says
  whether a larger net would close part of it.
- The one test of depth on this line was early. [VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md#verdict-on-2026-12-15)
  grew the net to 12 blocks at generation 151 and read +0.30 Elo [−11.7, +12.3] at equal cost. The line is now at generation
  447. A net that has taken in three times the data may have more use for depth.
- A live arm costs about 2.5 GPU-hours for 24 generations of one line, before any match. The banked rows give a cheaper first
  look.

**Hypothesis.** From the same weights, on the same rows and with equal updates, the 12-block net reaches a lower held-out
policy loss than the 8-block net on the newest rows, by at least 0.011 nats after 24 windows.

## Design

| | `small` (control) | `grown` |
|---|---|---|
| Start | line F's generation 423, raw weights | the same weights, grown from 8 to 12 blocks (new blocks after 1, 3, 5 and 7, as in VGR) |
| Parameters | 16.0M | 22.1M |
| Rows | F's banked generations 424 to 447, in order | the same rows in the same order |
| Updates | 24 windows of the loop's own training phase, 6,214 in all | equal, window by window |
| Runs | shuffle seeds 2026122101 and 2026122102; 2026122103 only if [the scatter asks for it](#the-third-pair) | the same seeds; each run has its own growth seed too |

- **Why generation 423.** F-447 has trained on these rows, so neither it nor a copy of it can start here. F-447 is no control
  either: the stored targets come from its own line. It is scored for reference only.
- **Growth changes no output.** `scripts/grow_checkpoint.py` checks this on 1,024 of these rows (512 in double
  precision). In double precision, with the LayerNorm epsilon at zero, all heads agree to about 6e-14. The written nets agree with F-423 to 2.6e-4 on every head. The
  reader also refuses the run if the runs' held-out losses before the first update differ by more than 0.001.
- **Recipe.** Generation 447's own settings: NAdamW at 2.5e-4, batch 512, each row presented twice over a two-generation
  window, value loss weight 0.25, value-head rate × 0.5, `sqrt` game weighting, and a weight average with decay 0.996. The tool
  compares every setting with generation 447's manifest and refuses a difference. Only three may differ: the shuffle seed, the
  mid-phase snapshot and the gradient probe. The last two are readings and change no update.
- **Optimizer state: fresh for every run.** Carrying it would favour the control, because the new blocks have no state to
  carry. All runs therefore repeat the 500-update warm-up (about the first two and a half windows), and all start a new weight
  average.
- **First window.** It holds generation 424 only, so it has half the updates, in all runs. Generation 447 is presented once.
- **One shared game.** Of the 92,151 games, one has the same id in two generations (430 and 435): the same opening, over one
  move later, one row. The replay's guard against copied collects refuses any shared id. The tool names this game as the only
  exception, so its one position is presented four times, as it was in line F. Any other shared id still stops the setup.

## The deciding yardstick

Held-out policy loss: the mean cross entropy to the stored search target, over the held-out rows of **generations 440 to 447**:
28,044 rows from 1,512 games. The loop holds out 5% of games by a hash of the game's id, so no phase of F or of this run ever
trained on them. The nets scored are the weight averages after window 24. The command, on the CPU:

```bash
python -IBu gr_tool.py read --run <bank>/run --inputs <bank>/inputs --out <bank>/run/decision.json
```

The tool is [`gr_tool.py.txt`](source/2026-12-21-grow-12-blocks-replay/gr_tool.py.txt); the bank `GROW-REPLAY-20261221` runs a
byte-identical copy.

- **Why the newest rows.** Nets of this line get better on the newest targets and worse on older ones. On the held-out rows of
  all 24 generations the two cancel: there F-447 is no better than F-431 (+0.003 [−0.005, +0.011], from the review's sample of
  one game in eight). A net that was simply some generations ahead would read about zero on them. The first version of this
  record decided on all 24 generations; its review found the fault before launch.
- **D** = grown − small, averaged over the seeds, row by row on the same rows.
- **The interval** adds two errors in quadrature: 1.96 standard errors from 10,000 resamples of whole games, and the scatter
  between runs of one net times a quantile, 4.303 with two seed pairs and 3.6 with three.
- **The scatter is measured in this run.** It is unknown today. It is the standard deviation of one run's loss, pooled over the
  two nets. D's error from it is scatter × √(2 / pairs).
- **The interval is on the wide side.** It treats the runs as independent. In the CPU proof most of the shuffle's effect was
  shared by both nets at one seed, and pairing removes that part from D.

### The third pair

After the first two pairs the command `gr_tool.py scatter` reads the scatter alone. **If the scatter is above 0.002, a third
seed pair is played**, and all three pairs are read. If not, two pairs decide. The command shows and stores only the scatter,
never D, and it runs before `read`. The driver obeys it, `train` refuses a third pair that it did not ask for, and `read`
refuses a run with the wrong number of pairs. The trainer's log and the score files do hold each run's losses, but nobody
chooses here: the limit is registered and the driver applies it.

**Does choosing by the scatter keep the interval honest? Not with the plain t values.** D itself stays unbiased, because the
scatter of the first pairs says nothing about D's error. But stopping when the scatter *looks* small keeps the runs whose
scatter was underestimated. With 4.303 and 2.776 the interval covers the truth in as little as 93% of runs. So the three-pair
quantile is 3.6 instead of 2.776. By simulation the procedure then covers at least 95% for any scatter that both nets share, as
long as the games' error is 0.001 or more (94.6% at worst if it were zero; about 0.002 is expected here).

That assumes that both nets scatter about equally. If `grown` scattered three times as much as `small` (0.003 against 0.001),
coverage would be 94.7% to 96.2%; at five times (0.005 against 0.001), 91.4% to 93.7%. Both ranges are for a games' error of
0.001 to 0.002. Over all the scatters tried, the lowest values are 92.7% and 90.5%.

That holds for the procedure as a whole. If the true scatter were as large as 0.005, 15% of runs would still stop after two
pairs, and those intervals would cover only 79%.

**Power**, simulated with a games' error of 0.002. Each cell gives WORTH / NOT WORTH / UNRESOLVED in percent.

| True scatter (third pair played) | True D | two pairs read | three pairs read |
|---|---:|---:|---:|
| 0.001 (2%) | 0 | 0 / 98 / 2 | 0 / 98 / 2 |
| | −0.011 | 1 / 1 / 98 | 0 / 0 / 100 |
| | −0.020 | 91 / 0 / 9 | 88 / 0 / 12 |
| | −0.030 | 100 / 0 / 0 | 100 / 0 / 0 |
| 0.002 (37%) | 0 | 0 / 91 / 9 | 0 / 84 / 16 |
| | −0.011 | 2 / 2 / 96 | 0 / 0 / 100 |
| | −0.020 | 77 / 0 / 23 | 63 / 0 / 37 |
| | −0.030 | 100 / 0 / 0 | 100 / 0 / 0 |
| 0.003 (64%) | 0 | 0 / 85 / 15 | 0 / 59 / 41 |
| | −0.011 | 4 / 4 / 92 | 0 / 0 / 99 |
| | −0.020 | 70 / 0 / 30 | 39 / 0 / 61 |
| | −0.030 | 100 / 0 / 0 | 98 / 0 / 2 |
| 0.005 (85%) | 0 | 0 / 76 / 24 | 0 / 27 / 73 |
| | −0.011 | 11 / 11 / 79 | 1 / 1 / 99 |
| | −0.020 | 64 / 0 / 36 | 17 / 0 / 83 |
| | −0.030 | 98 / 0 / 2 | 73 / 0 / 27 |

A true difference at the threshold reads UNRESOLVED by design.

## The threshold: a deliberately high bar

- Twelve blocks make a generation about 18% dearer: about 440 s against 374 s, from VGR's measured speed ratios (searches
  0.825, updates 0.801) and today's timings.
- 24 generations with 12 blocks therefore take the time of 28.2 with 8 blocks. The control could use that time for 4.2 more.
- **The pace on the deciding rows**, measured for this record on all of them with the tool's own scorer (F's averages, 95%
  intervals over games):

| Difference in policy loss | nats | worth of 4.2 generations at that pace |
|---|---:|---:|
| F-447 − F-431 (16 generations) | −0.0399 [−0.0442, −0.0358] | **−0.0106 [−0.0117, −0.0095]** |
| F-447 − F-439 (the last 8 of them) | −0.0075 [−0.0112, −0.0037] | −0.0040 [−0.0059, −0.0020] |
| F-447 − F-423 (all 24) | −0.0545 [−0.0591, −0.0500] | −0.0096 [−0.0104, −0.0088] |

**Threshold: −0.011 nats.** It is the pace over 16 generations, rounded. It stays where it is whatever this run shows about the
pace.

**It is not a break-even.** That pace starts from F-431, which had not yet reached these rows. Both nets of this run will have
trained through them. The second review measured what four more generations change then: F at generation g minus F at g − 4, on
the held-out rows of the eight generations up to g (its sample of one game in eight).

| g | 435 | 439 | 443 | 447 | mean |
|---|---:|---:|---:|---:|---:|
| Difference in policy loss | +0.012 | +0.005 | +0.009 | +0.001 | **+0.007 [+0.003, +0.011]** |

So once a net has trained through the rows, more generations do not lower this loss. The time that twelve blocks cost would buy
the control about nothing on this yardstick, although it would still get stronger. No pace on fixed rows gives a true break-even.

**What the bar does**, simulated with a games' error of 0.002. The three numbers are for a true scatter of 0.001 / 0.002 / 0.003:

| True D | reads NOT WORTH | reads WORTH |
|---:|---:|---:|
| −0.004 | 71% / 48% / 32% | 0 / 0 / 0 |
| −0.008 | 16% / 10% / 8% | 0 / 0 / 0 |
| −0.015 | 0 / 0 / 0 | 27% / 16% / 12% |
| −0.020 | 0 / 0 / 0 | 91% / 72% / 50% |

Only a large gain passes: −0.020 is 37% of all that F learned on these rows in 24 generations. A smaller gain may be real, and
worth its cost, and still not pass.

## Outcomes

| Outcome | Rule | What it leads to |
|---|---|---|
| **WORTH ITS COST** | the whole interval is at or below −0.011 | Register an 800-pair match at 256 searches between the averages after window 24 of the first seed's pair, `grown_1` against `small_1` (about 0.5 GPU-hours; it resolves about ±16 Elo, see below). Only if that is won, register a live arm at equal time. |
| **NOT WORTH ITS COST** | the whole interval is above −0.011 | **The gain is smaller than 0.011 nats. This does not show that twelve blocks cost more than they bring.** No arm for size now, and this test is not repeated. The question stays open. |
| **UNRESOLVED** | the interval contains −0.011 | No support for spending more. No further seed is added; a longer test needs its own record. |
| **INVALID** | a check below fails | No reading: D is neither printed nor written. Find the cause first. |

**The readout states beside the word whether the whole interval lies below zero**, that is, whether twelve blocks learned more
per update at all. The tool prints no line for this. It is read from the upper end of the printed interval.

**What the match can resolve.** 800 pairs at 256 searches read about ±16 Elo when two nets of this line
[met before](2026-12-17-rl-scratch-sqrt-weighting-match.md#verdict-on-2026-12-17). At that precision a true gain of 23 Elo is
found in 80% of matches, 10 Elo in about 23% and 5 Elo in about 10%. A D of −0.020 is worth about 5 Elo if F's pace on these
rows and [run VM](2026-12-17-rl-scratch-vm-main-line.md)'s 0.6 Elo a generation carry over. So a match that is not won says
little about a gain of that size.

**After INVALID.** The driver's log still ends with "done, rc=0", because a reading was written. The word in `decision.json`
decides, not the exit code. If the fault can be repaired:

1. Repair it, and write a dated note in the bank that says what was wrong and what was changed.
2. Move `run/decision.json` aside by hand, under a name that says INVALID and the date. The preflight refuses a relaunch while
   the file is there.
3. Launch again. Sealed windows are kept, and the reading is made afresh.

Only an INVALID file may be moved. Any other word is final.

**Checks before D is read.** Every run has 24 sealed windows with equal updates and a carried optimizer. All runs saw the same
rows; the two nets saw them in the same order at each seed, and the seeds in different orders. No held-out row was presented.
The nets of all runs started at the same held-out loss. The scorer reproduces the loop's own held-out reading of every scored
net to 0.001. The number of pairs is the one that the scatter asks for. And the control learned: on the deciding rows it covers
at least half of the way from F-423 to F-447 (F-431 covers 27% of it and F-439 86%).

**Reported, not deciding.** The same contrast on the held-out rows of all 24 generations, which shows how much of the older
targets each net keeps; the contrasts after windows 12 and 18; the loss of the value head on the game outcomes; the control's own
pace over the last six windows.

## Cost

About **1.9 GPU-hours** (range 1.6 to 2.3): four runs one after another, then about 5 minutes of scoring. **With the third pair
about 2.8** (2.4 to 3.6).

- F's own training phases on these generations took 64 to 160 s each, 78 s on average, of which 33 s are updates. This run
  leaves out the process start, the snapshot and the gradient probe of each phase, so about 60 s a window is expected for
  8 blocks and 70 s for 12.
- An earlier estimate of 117 s a window, from VL2's bring-ups, was for older code.
- The second seed of both nets is about half of the cost. It is the only way to know the scatter.
- **Start nothing else on the GPU while this runs.** `gr_tool.py` is not in the GPU gate's list of entry points, so another
  launcher cannot see it while a stage is loading. Adding it would not help: the other runs' pinned code has the old list, and
  the tool's CPU stages would then count as GPU work.
- Each run has a wall limit of 50 minutes and the scoring one of 20. Disk: about 5 GB.

## Recovery

- Nothing live depends on this run, so there is nothing to roll back.
- A run that is stopped goes on at its first unsealed window, with the same command. At most one window is lost.
- The per-row losses of every scored net are banked with their game ids, so a corrected reading needs no new training.

## Limits

- **It cannot show a gain that needs more than 24 generations**, or one that comes from the larger net's own games.
- **The rows lean towards eight blocks.** Nets with eight blocks chose the moves and made the targets.
- **The threshold is no break-even**, neither on this loss nor in the long run. The lasting cost of slower generations is about
  26 Elo if progress stays logarithmic. Passing is a reason to go on testing, not to switch.
- **A null lowers the priority of size and does not close the question.**
- **Fit is not strength.** A lower policy loss does not show that a net plays better.
- Four blocks more at 256 wide is one way to add size. Width is not tested.
- **The pace is not a constant.** Fixed rows favour nets of their own time, so a pace read on them mixes learning with fitting
  the current targets. D has the same mixture, but the exchange between the two is approximate.
- The scatter rests on two or three pairs, so the interval is wide on purpose. A true gain just past the threshold will
  probably read UNRESOLVED.

## Proven before launch, on the CPU

**The whole sequence, with a tiny net.** A two-block net was trained, grown to four blocks and sent through this tool, byte for
byte: 47,605 real rows (one shard from each of generations 424 to 427), four windows, three seeds of both nets. The scatter
limit was lowered for this proof so that the third pair was owed.

- **Same start.** The grown and the parent net read the same held-out loss before the first update, 2.72061, to 3e-8.
- **Equal updates, same rows.** 158 updates in each of the six runs. At one seed both nets saw the rows in the same order; the
  three seeds gave three orders.
- **Held-out split.** None of the 2,311 held-out rows was ever presented. Each of the other 45,294 rows was.
- **Third pair.** It was refused before the scatter had asked for it. Until it was trained, the reading was INVALID and showed no
  D. After a stop in its middle, scoring left it out and training went on to the end. Then three pairs were read with 3.6.
- **Scorer.** It reproduces the loop's own held-out reading of all 18 nets to 2e-7.

**Resume, with the first version of the tool.** A run that was stopped after window 1 and killed after window 2 ended at the
same weights, bit for bit, as a run that was never stopped. So did a run whose last window was cut before its seal, with
half-written files left behind. This was not repeated: the only change to the training code since then is the refusal of a third
pair that was not asked for.

**The real inputs.** All three 12-block nets pass the growth tool's checks. The registered flags give generation 447's settings
with no difference beyond the three allowed ones, and a changed learning rate is caught. All 24 sources match the hashes that
their manifests sealed. The six run directories are set up, with 6,214 updates each.

**Not proven.** Nothing ran on a GPU: speed, memory and mixed precision are taken from VGR and from line F, whose training phase
this is. VGR's 12-block net took 9.0 GiB in training. The GPU's Python 3.10 has only compiled the tool, not run it. The real
nets' scatter is unknown.

## Verdict on 2026-12-23

**NOT WORTH ITS COST:** the gain is smaller than 0.011 nats. This does not show that twelve blocks cost more than they bring.
D, grown − small after window 24, is +0.0041 [+0.0011, +0.0071] nats, and the whole interval lies above the threshold of −0.011.
No arm for size now, and this test is not repeated. The question of size stays open.

**Does the whole interval lie below zero? No.** The registration asks for this beside the word. The upper end is +0.0071, so a gain
per update is not shown. The whole interval lies above zero: after 24 windows the larger net's held-out loss is slightly higher.

**An observation that was not registered:** the larger net fitted the rows it trained on better, and the held-out rows worse. Its
training policy loss was lower in every window from 9 on, at both seeds, and by 0.006 in the last one
([below](#the-training-loss-not-registered)). This suggests testing size together with fewer presentations of each row, or with more
fresh rows.

The rule, the word and its meaning were registered before the launch. The sentences of this section were written with the result
known.

**Evidence.** [`decision.json`](source/2026-12-21-grow-12-blocks-replay/decision.json) is the reading as the tool wrote it, with
every contrast after windows 12, 18 and 24. [`identity.json`](source/2026-12-21-grow-12-blocks-replay/identity.json) holds the
hashes of what it rests on: the plan, the starting nets, the last seal and net of each run, the rows each run was served, and
all score files. The files themselves are in the bank `GROW-REPLAY-20261221`, outside the repository. `identity.json` was made
from them on 2026-12-23; its own sha256 is `6aaadcf2ac0380cd519731c22059c42a012cb69aedcb3bdbe7e9887b2d3c42c2`.

### The deciding reading

Held-out policy loss on the 28,044 rows (1,512 games) of generations 440 to 447, after window 24:

| Net | seed 1 | seed 2 | mean |
|---|---:|---:|---:|
| `small`, 8 blocks | 1.2629 | 1.2616 | 1.2622 |
| `grown`, 12 blocks | 1.2662 | 1.2666 | 1.2664 |
| **D = grown − small** | +0.0033 | +0.0050 | **+0.0041 [+0.0011, +0.0071]** |

For scale: F-423, where all runs began, reads 1.3126, and F-447 reads 1.2581.

- **Two pairs decide.** The scatter of one run is 0.0007, below the limit of 0.002, so the third pair was not played. The command
  `scatter` settled this before D was read.
- **The interval** is ±0.0030. Most of it is the scatter times 4.303. The games' standard error is 0.0005.
- **The high bar did not make the word.** With a threshold of zero it would have been the same.

### Reported beside it

| Grown − small after window | 12 | 18 | 24 |
|---|---:|---:|---:|
| Policy loss, generations 440 to 447 (24 decides) | +0.0014 [+0.0005, +0.0024] | +0.0026 [+0.0008, +0.0045] | +0.0041 [+0.0011, +0.0071] |
| Policy loss, all 24 generations | +0.0012 [+0.0005, +0.0019] | +0.0024 [+0.0014, +0.0034] | +0.0044 [+0.0016, +0.0072] |
| Value loss, generations 440 to 447 | +0.0002 [−0.0012, +0.0016] | +0.0001 [−0.0032, +0.0035] | −0.0000 [−0.0033, +0.0033] |
| Value loss, all 24 generations | +0.0001 [−0.0002, +0.0003] | +0.0001 [−0.0015, +0.0016] | −0.0001 [−0.0011, +0.0009] |

- **The gap did not close.** The measured difference in policy loss is larger after window 24 than after window 12. What more
  windows would do was not tested.
- **On all 24 generations** (82,962 rows, 4,477 games) the difference is about the same. So the larger net did not keep the older
  targets better either.
- **No difference in the value loss is shown.**
- **The control no longer improved.** Its loss on the deciding rows rose by 0.0007 over the last six windows, from 1.2615 to
  1.2622. (The tool stores the fall a window, −0.0001.) The second review had measured the same of line F, and it is why the
  threshold is no break-even.

### The training loss, not registered

The review of this verdict added this comparison. It has no interval and decides nothing. The loss is the training policy loss of
each window, from the sealed manifests; at each seed both nets saw the same rows in the same order.

| Grown − small, mean over windows | 1 to 8 | 9 to 16 | 17 to 24 | 24 alone |
|---|---:|---:|---:|---:|
| Seed 1 | +0.0004 | −0.0015 | −0.0042 | −0.0056 |
| Seed 2 | +0.0005 | −0.0018 | −0.0051 | −0.0066 |

- **The two losses move apart.** The larger net's advantage on the rows it trained on grew, and so did its disadvantage on the
  held-out rows.
- **What it suggests:** testing size together with fewer presentations of each row, or with more fresh rows. Here nearly every row
  was presented twice. This is a lead and no result: whether either would help was not tested.

### The checks, all passed

| Check | Found |
|---|---|
| Sealed windows | 24 of 24 in each of the four runs |
| Updates | 6,214 in each run, in every window the planned number |
| Optimizer | fresh in window 1, carried in the other 23 |
| Rows | the same in all four runs |
| Order | the same for both nets at each seed, different between the seeds |
| Held-out rows presented | none |
| Loss before the first update | policy 1.3073 and value 0.8428 in all four, at most 6e-8 apart (limit 0.001) |
| Scorer against the loop's own reading | 12 nets: policy equal, value within 8e-8 (limit 0.001) |
| Number of pairs | two, as the scatter asks |
| The control learned | it covers 92% of the way from F-423 to F-447 (at least half was asked); `grown` covers 85% |
| Plan | the registered one; all 24 sources unchanged before the scoring |

Beyond the registered checks, all twelve contrasts of the table above were computed again from the banked losses without the
tool's reader. The differences agree, and the ends of the intervals agree to 4e-6 with other random draws.

### The run

- **Training: 2026-12-22, 04:25 to 06:33**, in the order `small_1`, `grown_1`, `small_2`, `grown_2`, at the pin `53784920c`. Every
  run made its 24 windows in one go; none was resumed.
- **23 hours lie between the training and the scoring.** At 06:33 the machine check refused the scoring, because run VP's panel was
  still to be played. Ten minutes later the driver found the coordinator's STOP, set to leave the GPU to run VP, and ended. (The log
  says only "HOLD or STOP present"; the coordinator confirmed the rest.) The same launch command went on at 05:55 on
  2026-12-23. It found all four runs complete, trained nothing, scored from 05:57 to 06:06 and read at 06:07.
- **The gap cannot have changed the reading.** The nets were sealed with their hashes when their windows ended, and the scored nets
  have the same hashes. The scorer also reproduces the held-out losses that the loop read during the training. Those losses stood
  in the trainer's log during the gap, but nothing was left to choose: the rows, the rule and the limit for a third pair were
  registered.
- **After the registration two files of the bank changed**, on 2026-12-22 before the launch: the launcher's preflight, and its line
  in `SHA256SUMS`. The preflight learned the locks of other jobs and when run VP counts as finished. The tool, the plan and the
  inputs stayed as they were.
- **Cost: about 2.3 GPU-hours**, 2.1 of them training. That is the upper end of the expected 1.6 to 2.3.
- **The times do not measure the cost of twelve blocks.** A window took 58, 83, 83 and 98 seconds (medians, in the order of the
  runs), so the second 8-block run was as slow as the first 12-block run. The 18% in the threshold still comes from VGR.

### What follows

- **No arm for size now, and this test is not repeated**, as registered.
- **The question of size stays open.** The larger net started from the small one: its four new blocks changed no output at
  first. It had only 24 windows to use them, on rows that 8-block nets had made. Not tested: longer training, a larger net
  trained from scratch, a wider net, and games that a larger net plays itself.
- **This is fit, not strength.** No game was played.
