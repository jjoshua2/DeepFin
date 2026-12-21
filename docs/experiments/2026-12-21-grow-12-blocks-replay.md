# 2026-12-21 · GR · Does the mature net learn faster per update with twelve blocks than with eight?

**Registration, before any training. Not launched.** A coordinator who did not write this record reviews it, merges it and
starts it. It changes no setting of any run, plays no games and collects nothing. It trains copies of one net on rows that are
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
policy loss than the 8-block net, by at least 0.010 nats after 24 windows.

## Design

| | `small` (control) | `grown` |
|---|---|---|
| Start | line F's generation 423, raw weights | the same weights, grown from 8 to 12 blocks (new blocks after 1, 3, 5 and 7, as in VGR) |
| Parameters | 16.0M | 22.1M |
| Rows | F's banked generations 424 to 447, in order | the same rows in the same order |
| Updates | 24 windows of the loop's own training phase, 6,214 in all | equal, window by window |
| Runs | shuffle seeds 2026122101 and 2026122102 | the same two seeds; each run has its own growth seed too |

- **Why generation 423.** F-447 has trained on these rows, so neither it nor a copy of it can start here. F-447 is no control
  either: the stored targets come from its own line. It is scored for reference only.
- **Growth changes no output.** `scripts/grow_checkpoint.py` checks this on 1,024 of these rows (512 in double
  precision). In double precision, with the LayerNorm epsilon at zero, all heads agree to about 6e-14. The written nets agree with F-423 to 2.6e-4 on every head. The
  reader also refuses the run if the four runs' held-out losses before the first update differ by more than 0.001.
- **Recipe.** Generation 447's own settings: NAdamW at 2.5e-4, batch 512, each row presented twice over a two-generation
  window, value loss weight 0.25, value-head rate × 0.5, `sqrt` game weighting, and a weight average with decay 0.996. The tool
  compares every setting with generation 447's manifest and refuses a difference. Only three may differ: the shuffle seed, the
  mid-phase snapshot and the gradient probe. The last two are readings and change no update.
- **Optimizer state: fresh for all four runs.** Carrying it would favour the control, because the new blocks have no state to
  carry. All runs therefore repeat the 500-update warm-up (about the first two and a half windows), and all start a new weight
  average.
- **First window.** It holds generation 424 only, so it has half the updates, in all runs. Generation 447 is presented once.
- **One shared game.** Of the 92,151 games, one has the same id in two generations (430 and 435): the same opening, over one
  move later, one row. The replay's guard against copied collects refuses any shared id. The tool names this game as the only
  exception, so its one position is presented four times, as it was in line F. Any other shared id still stops the setup.

## The deciding yardstick

Held-out policy loss: the mean cross entropy to the stored search target, over all held-out rows of generations 424 to 447.
These are 82,962 rows from 4,477 games. The loop holds out 5% of games by a hash of the game's id, so no phase of F or of
this run ever trained on them. The nets scored are the weight averages after window 24. The command, on the CPU:

```bash
python -IBu gr_tool.py read --run <bank>/run --inputs <bank>/inputs --out <bank>/run/decision.json
```

The tool is [`gr_tool.py.txt`](source/2026-12-21-grow-12-blocks-replay/gr_tool.py.txt); the bank `GROW-REPLAY-20261221` runs a
byte-identical copy.

- **D** = grown − small, averaged over the two seeds, row by row on the same rows.
- **The interval** adds two errors in quadrature. One is 1.96 standard errors from 10,000 resamples of whole games. The other
  is 4.303 times the scatter between runs.
- **The interval is on the wide side.** It treats the four runs as independent. In the CPU proof most of the shuffle's effect
  was shared by both nets at one seed, and pairing removes that part from D. An interval from the two paired differences alone
  would rest on one degree of freedom, so the wider one is registered. The reader prints both seeds' differences.
- **The scatter is measured in this run.** It is unknown today. The two `small` runs differ only in their shuffle, and the two
  `grown` runs in shuffle and growth seed. With differences d₁ and d₂ inside the two pairs, the scatter is
  √((d₁² + d₂²) / 4), which is also the standard error that it gives D. Two pairs are two degrees of freedom, hence 4.303.

## The threshold, fixed now from the cost

- Twelve blocks make a generation about 18% dearer: about 440 s against 374 s, from VGR's measured speed ratios (searches
  0.825, updates 0.801) and today's timings.
- 24 generations with 12 blocks therefore take the time of 28.3 with 8 blocks. The control could use that time for 4.3 more.
- The main line's held-out policy loss fell by 0.035 nats [0.010, 0.059] over 16 generations (F-431 to F-447, #2101), or 0.0022
  a generation. 4.3 generations are worth 0.0094.
- **Threshold: −0.010 nats.** The pace is known only roughly (its interval would allow 0.003 to 0.016). The threshold stays at
  0.010 whatever this run shows about the pace.

| Outcome | Rule | What it leads to |
|---|---|---|
| **WORTH ITS COST** | the whole interval is at or below −0.010 | Register an 800-pair match, `grown` against `small`, at 256 searches (about 0.5 GPU-hours). Only if that is won, register a live arm at equal time. |
| **NOT WORTH ITS COST** | the whole interval is above −0.010 | Net size goes behind the other levers. No GPU time for it unless the main line gives new evidence. |
| **UNRESOLVED** | the interval contains −0.010 | No support for spending more. No seed is added to this run; a longer test needs its own record. |
| **INVALID** | a check below fails | No reading of D. Find the cause first. |

**Checks before D is read.** Every run has 24 sealed windows with equal updates. All runs saw the same rows, and the two nets
saw them in the same order at each seed. No held-out row was presented. The scorer reproduces the loop's own held-out reading of
every scored net to 0.001. The control learned: its loss covers at least half of the way from F-423's to F-447's.

**Reported, not deciding.** The same contrast after windows 12 and 18; the loss of the value head on the game outcomes; the
control's own pace over the last six windows.

## Cost

About **1.9 GPU-hours** (range 1.6 to 2.3): four runs one after another, then about 5 minutes of scoring.

- F's own training phases on these generations took 64 to 160 s each, 78 s on average, of which 33 s are updates. This run
  leaves out the process start, the snapshot and the gradient probe of each phase, so about 60 s a window is expected for
  8 blocks and 70 s for 12.
- An earlier estimate of 117 s a window, from VL2's bring-ups, was for older code.
- The second seed of both nets is about half of the cost. It is the only way to know the scatter.
- Each run has a wall limit of 50 minutes and the scoring one of 20. Disk: about 4 GB.

## Recovery

- Nothing live depends on this run, so there is nothing to roll back.
- A run that is stopped goes on at its first unsealed window, with the same command. At most one window is lost.
- The per-row losses of every scored net are banked with their game ids, so a corrected reading needs no new training.

## Limits

- **It cannot show a gain that needs more than 24 generations**, or one that comes from the larger net's own games.
- **The rows lean towards eight blocks.** Nets with eight blocks chose the moves and made the targets.
- **The threshold is break-even over these 24 generations.** The lasting cost of slower generations is larger: about 26 Elo if
  progress stays logarithmic. Passing is a reason to go on testing, not to switch.
- **A null lowers the priority of size and does not close the question.**
- **Fit is not strength.** A lower policy loss does not show that a net plays better.
- Four blocks more at 256 wide is one way to add size. Width is not tested.
- The scatter rests on two pairs, so the interval is wide on purpose. A true gain just past the threshold will probably read
  UNRESOLVED.

## Proven before launch, on the CPU

**The path, with a tiny net.** A two-block net was trained, grown to four blocks and sent through the same tool, byte for byte:
47,605 real rows (one shard from each of generations 424 to 427), four windows, two seeds of both nets.

- **Same start.** The grown and the parent net read the same held-out loss before the first update, 2.72061, to 2e-8.
- **Equal updates, same rows.** 158 updates in each run. At one seed both nets saw the rows in the same order; the other seed
  gave another order.
- **Held-out split.** None of the 2,311 held-out rows was ever presented. Each of the other 45,294 rows was.
- **Resume.** A run that was stopped after window 1 and killed after window 2 ended at the same weights, bit for bit, as a run
  that was never stopped. So did a run whose last window was cut before its seal, with half-written files left behind.
- **Scorer.** It reproduces the loop's own held-out reading of all twelve nets to 1e-7.

**The real inputs.** Both 12-block nets pass the growth tool's checks. The registered flags give generation 447's settings with
no difference beyond the three allowed ones, and a changed learning rate is caught. All 24 sources match the hashes that their
manifests sealed. The four run directories are set up, with 6,214 updates each.

**Not proven.** Nothing ran on a GPU: speed, memory and mixed precision are taken from VGR and from line F, whose training phase
this is. VGR's 12-block net took 9.0 GiB in training. The GPU's Python 3.10 has only compiled the tool, not run it. The real
nets' scatter is unknown.
