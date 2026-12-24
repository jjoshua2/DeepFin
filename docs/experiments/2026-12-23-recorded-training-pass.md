# 2026-12-23 · Does a training pass recorded as one CUDA graph train the same net, faster?

**CORRECT, BUT TOO LITTLE GAIN in both timings (2026-12-23), by the registered rules. The switch stays off, also for test runs with several nets, and there is no third timing**
(`--cuda-graphs` of the scratch loop, `cuda_graphs` in its settings).

- **The bits are right:** on the card all eleven nets with recorded passes ended equal to the plain ones, in every value.
- **[First timing](#verdict), each net alone:** the main line's net trains 2.19 times as many updates a second, the small net with links 1.49 times. The rule asked for 1.5 from both.
- **[Second timing](#verdict-of-the-second-timing), three nets at once:** the whole windows took 1.47 and 1.02 times less time in the two pairs, 1.25 in the median. The verdict asked for 1.5, the adoption for 1.1 in each pair.

## Why

The scratch loop's trainer keeps the card about 20% busy. One update of the main line's net (16.0M numbers) launches these kernels one by one from one Python thread:

| Part of an update | Launches |
|---|---:|
| forward pass and loss | 885 |
| backward pass | 681 |
| gradient norm | about 230 |
| optimizer and value head's step scale | about 85 |
| average of the weights | 542 |

(Counted on the CPU for a batch of 512 rows; views are left out.) A CUDA graph records the launches once and repeats them as one.

**Hypothesis.** With the pass and the average recorded, a net trains at least 1.5 times as many updates a second, and ends on the same bits.

## How

- `train/pass_graph.py` records forward pass, loss, backward pass and gradient norm of one update. It repeats them for every batch of the same shape, loss weights and scale. Any other update runs as before; so do the
  first one of a window and its short last batch.
- **The host may read nothing in a recorded pass.** The loss refuses value labels that claim to be real and are not finite, and reads their count for it. In a recorded pass
  this count is read with the gradient norm, before the optimizer's step.
- The clip, the optimizer's step and the learning rate are not recorded. They run as before, on the recorded gradients.
- The update of the weight average is a recording of its own.
- The memory of the recording is given back at the end of each training window.
- **Refused:** gradient accumulation, a KL anchor, the sibling term, Muon and Aurora, dropout, a compiled model, a device other than CUDA.
- The phase's summary counts the updates that were recorded, replayed and run plainly, and the average's own. The switch is pinned in a run's configuration.
- A window is one call of the trainer. A phase with a snapshot in the middle has two, so four plain updates instead of two. The cell below has no snapshot.

**A misleading message is gone with it.** Every training said "no graphs captured; running eager" after ten updates, although nobody had asked for `torch.compile`, whose probe it is. The probe now speaks only of a compiled model.

## The GPU cell

Two real generations of the main line, about 266 updates a net, each net in the [program for several nets](2026-12-23-nets-side-by-side.md): `ours` (16.0M numbers) and `links`, a small net after lc0's BT6.

| Step | Trains |
|---|---|
| 1 to 4, each alone | `ours1` plain, `oursg1` with graphs, `links1` plain, `linksg1` with graphs |
| 5, together | `oursg2`, `oursg3`, `linksg2`, all with graphs |
| 6 and 7, only if weights differ | `ours2` plain, `links2` plain: does the card repeat a training at all? |

```sh
bash "$BANK/cell.sh" prepare   # CPU, before the gap
bash "$BANK/cell.sh" run       # about nine minutes on an otherwise unused card; it ends with the reading
```

**The rule, fixed before the start:**

- **USE IT:** every net with graphs was given the plain one's rows in the same order and ended as the plain one; it replayed all updates but two a window, and all of the average; and alone, both nets made at least 1.5 times as many updates a second.
- **CORRECT, BUT TOO LITTLE GAIN:** all but the last.
- **DO NOT USE IT:** anything else.

"Ended as" has the meaning of the [other cell](2026-12-23-nets-side-by-side.md#the-gpu-cell): equal in every value of weights, optimizer and average. Only if the plain net does not
repeat itself on this card either, a distance of at most twice the plain net's own.

**Confounds.** The machine's load is not controlled. A busy processor slows the plain trainer more than the one with graphs, so the gain on a quiet machine is smaller.

**Recovery.** The cell writes only into its own bank. The switch is off everywhere else.

## Verdict

**CORRECT, BUT TOO LITTLE GAIN** (2026-12-23, 14:32 to 14:42, at commit 95cfb8545, whose code is the merged one). Steps 1 to 5 ran; the controls were not needed.

| Clause | Reading |
|---|---|
| the same net | `oursg1`, `oursg2` and `oursg3` equal `ours1` in all 2,434 entries, `linksg1` and `linksg2` equal `links1` in all 1,416 |
| the same rows in the same order | yes, for all five |
| replayed | 131 of 133 and 132 of 134 updates of the pass, and every update of the average, in all five |
| updates a second, alone, with graphs against plain | `ours` 8.13 / 3.72 = **2.19**; `links` 6.26 / 4.20 = **1.49**, below the line of 1.5 |

| Net | Updates a second in its two windows | Seconds of the two whole windows | Torch reserved at the most |
|---|---|---|---|
| `ours1`, plain, alone | 3.51, 3.94 | 61.9, 56.4 | 4,376 MiB |
| `oursg1`, alone | 7.90, 8.37 | 40.3, 38.0 | 4,666 MiB |
| `links1`, plain, alone | 3.97, 4.46 | 59.9, 51.0 | 5,764 MiB |
| `linksg1`, alone | 5.60, 7.10 | 49.8, 40.9 | 5,988 MiB |
| `oursg2`, beside two | 6.13, 6.51 | 48.4, 46.2 | 4,666 MiB |
| `oursg3`, beside two | 6.12, 6.50 | 48.4, 45.8 | 4,666 MiB |
| `linksg2`, beside two | 4.74, 6.27 | 53.0, 43.0 | 5,988 MiB |

- **Files.** The [reader's whole output](source/2026-12-23-recorded-training-pass/reading.txt). The observations lie in the bank `~/chess-artifacts/operations/STEP-GRAPH-20261223/`
  (`$BANK` above): `run/cell.log` (sha256 `0ed627a1…6042bd56e`), `run/card.txt` (`3c536b80…242624626`), the checkpoints of all nets, and the list of the cell's own files,
  `SHA256SUMS` (`d1bc9354…f14a39d4`).
- **A mistake in `cell.sh`: the cell did not read itself.** It started the reader with a Python flag (`-I`) that hides the file beside it, so `cell.log` ends with an import error and
  "reading rc 1". The same reader, unchanged, was then run by hand on the untouched folder, and a second time by another reader of this record, with the same verdict.
- **Limits of the gain.** Each net was timed once in each form, and 1.49 is close to the line. The machine was busy (load 14 to 18 with one net, 18 to 26 with three).
- **Seen afterwards, and not part of the rule: the first update of a process.** The pass runs plainly there; only the average is recorded. It weighs much in windows of 134 updates. For `links` it took 4.0 seconds
  in the plain run and 8.8 in the one with graphs; in the other cell, without graphs, 5.2 and 13.0. Without it the gains are 2.34 (`ours`) and 1.76 (`links`).
- **What a whole window gains is less,** because loading, copying and the readings after it stay as they are: 1.51 times less time for `ours`, 1.22 for `links`. That is about 20 and 10 seconds a window.
- **With the program for several nets,** not part of the rule: the windows of the three nets with graphs together took 3.6 times less time than the plain ones one after another.
  The other cell read 2.18 for three plain nets, in another hour.
- **Not shown:** a phase with a snapshot in the middle, longer trainings, other shapes, and a quiet machine.

## Second timing: three nets at once

**Registered on 2026-12-23, after the cell above had been read, and before any new number.**

**Why again, and why only this.** Test runs spend most of their card time on training, with up to three nets at once in the [program for several nets](2026-12-23-nets-side-by-side.md). Whether they take the
switch is the one open decision. The cell above asked another question: each net alone. The long line keeps its pinned code whatever comes out, and tests with a single net are rare, so neither is asked again.

**What was known when the two lines were drawn:**

| Gain with graphs | Whole windows | Updates a second |
|---|---:|---:|
| `ours` alone (cell above) | 1.51 | 2.19 |
| `links` alone (cell above) | 1.22 | 1.49 |
| three nets at once: graphs here, plain in the [other cell](2026-12-23-nets-side-by-side.md#verdict) two hours earlier | 96.0 s against 217.0 s: 2.26 | 5.4 to 6.3 against 2.9 to 3.2 |

The last line compares two hours, and the earlier one was slower. For the same plain nets alone, the updates took 1.10 (`ours`) and 1.08 (`links`) times longer in it, and everything outside the updates 1.75 and 1.80
times. With the two parts scaled apart, three plain nets would need 134 s in the later hour if the time outside the updates is as with graphs, and 155 s if it scales as it did for the nets alone. Against 96.0 s that is a
gain of **1.4 to 1.6: the line of 1.5 lies in the middle of what is expected,** and the cell may well end on either side of it.

**Why 1.5, and why 1.1.** 1.5 is the line of both earlier cells and was not fitted to these numbers. 1.1 is the least saving for which the switch is worth its price: no later change of the loss or the net may let the
host read anything inside a pass, and that shows only on a card.

**Hypothesis.** Two nets of the main line's shape and one with links, trained at once with recorded passes, need at least 1.5 times less time than without, and end on the same bits.

| Step | Trains at once |
|---|---|
| 1 | `ours1`, `ours2`, `links1`, plain |
| 2 | `oursg1`, `oursg2`, `linksg1`, with graphs |
| 3 | `oursg3`, `oursg4`, `linksg2`, with graphs |
| 4 | `ours3`, `ours4`, `links2`, plain |

The nets, their rows and their settings are those of the cell above. New runs only.

**The deciding command** (about ten minutes on an otherwise unused card; it ends with the [reading](source/2026-12-23-recorded-training-pass/read_pairs.py.txt)):

```sh
bash "$BANK2/cell.sh" prepare   # CPU, before the gap
bash "$BANK2/cell.sh" run
```

**What is measured.** The whole window: loading its rows, its updates, and the readings after it (`wall_seconds` of the tool's `window` lines). That is what a test run spends. A net's two windows are added, and a step
takes as long as its slowest net. Step 1 against 2 and step 4 against 3 are the two pairs; the gain is their median. The updates a second are reported beside it and decide nothing.

**The rule, fixed before the start, has two readings.**

**The adoption decides what is done.** Test runs that train several nets through `side_by_side.py`, and nothing else, take the switch if

- every net ran as the verdict below asks for: the same rows, the same bits, the right replays;
- each of the two pairs, not only their median, takes at least 1.1 times less time with graphs; and
- in both steps with graphs the card never held more memory, the desktop's included, than the three nets were allowed together (their limits and 1,024 MiB a process).

**It holds for the two shapes of this cell, with its loss settings, without a snapshot inside a phase.** Another shape, a snapshot, other loss settings or changed training code first shows equal bits: one short training
plain, and one with graphs.

If the cell ends with a verdict and one of these is missing, the switch stays off, and there is no third timing.

**This clause was added after the estimate of 1.4 to 1.6 was known, so it will very probably pass.** Where the bits are equal, it decides about time and not about a result: the one question left is
whether the saving is worth the switch, and 1.5 was never derived from that. But test runs with graphs have no plain net to be compared with. Only the limit above, to what has shown equal bits, keeps the clause to time.

**The verdict is the reading at the line of both earlier cells,** and is reported as it was registered:

- **USE IT:** every net was given the same rows in the same order; every net with graphs ended equal in every value to the plain ones,
  replayed all updates but two a window, and all of the average; no plain net recorded anything; and the gain is at least 1.5.
- **CORRECT, BUT TOO LITTLE GAIN:** all but the last.
- **DO NOT USE IT:** anything else.
- **A net with graphs that fails by itself** (not because someone stopped the cell or the net) also means DO NOT USE IT, even if the others are stopped after it.
  A step that is ended at its limit of 15 minutes counts as stopped.
- **No verdict:** a step is not complete for another reason, or the plain nets of one kind differ among themselves. Then the cause is written into this record first, and the cell may run once more, whole. A second
  end without a verdict closes the question: the switch stays off.

DO NOT USE IT and no verdict mean no adoption.

**Confounds.** The machine's load is not controlled. A busy processor slows the plain trainers more than those with graphs, so load raises the gain; the log keeps the load of every second. The order plain, graphs,
graphs, plain takes a steady drift out. Two pairs give no error bar: a gain close to the line is decided by the rule, not shown.

**Rehearsal.** The script that runs on the card has run on the CPU from its preparation to the verdict (`cell.sh rehearse`), with two tiny shapes in place of the two nets and the tests' stand-in for the recorder:
all twelve nets equal, on the same rows, with every replay that the rule asks for, and a verdict at the end. The times of the rehearsal mean nothing, because the stand-in is slow. The first cell could not read
itself because this step was missing.

**Files.** The bank is `~/chess-artifacts/operations/STEP-GRAPH-PAIRS-20261223/` (`$BANK2` above). Its list of the cell's own files, `SHA256SUMS`, has the sha256
`aaecce672d962838214b678eb8d9c6896065743666dedd6a241dc930807fe1b1`.

**Recovery.** The cell writes only into its own bank. The switch is off everywhere else.

### Verdict of the second timing

**CORRECT, BUT TOO LITTLE GAIN, and no adoption** (2026-12-23, 20:06 to 20:13, at commit 209afa504, which is on main). All four steps ran to their end, and the cell read itself.

| Clause | Reading |
|---|---|
| the same net | all six nets with graphs equal the plain ones: `ours` in all 2,434 entries, `links` in all 1,416. The plain nets of one kind are equal among themselves |
| the same rows in the same order | yes, for all twelve |
| replayed | 131 of 133 and 132 of 134 updates of the pass, and every update of the average, in all six; the plain nets recorded nothing |
| time of the whole windows, plain against graphs | 124.1 / 84.3 s = **1.472** and 72.7 / 71.2 s = **1.021**; median **1.247**, below 1.5 |
| adoption: each pair at least 1.1 | **no**, the second pair is below |
| adoption: memory of the card | at most 20,931 MiB, of 26,072 allowed |

**What follows.** Test runs with several nets train plainly. The rule excludes a third timing.

| Step | Slower `ours`: whole windows = updates + rest | `links`: whole windows = updates + rest | Updates a second, `ours` and `links` | Mean load |
|---|---:|---:|---|---:|
| 1, plain | 124.1 = 64.3 + 59.8 s | 114.3 = 56.5 + 57.8 s | 4.21, 4.16 and 4.73 | 16 |
| 2, graphs | 84.3 = 42.0 + 42.3 s | 84.0 = 44.8 + 39.2 s | 6.37, 6.40 and 5.97 | 22 |
| 3, graphs | 71.2 = 38.3 + 32.9 s | 71.2 = 44.6 + 26.6 s | 6.99, 7.06 and 5.99 | 25 |
| 4, plain | 72.7 = 50.6 + 22.1 s | 68.8 = 47.4 + 21.4 s | 5.40, 5.29 and 5.64 | 14 |

"The rest" is everything else in a window: copying the rows, building the trainer, the wait before the first update, and the readings after the last.

**Everything below was seen afterwards and decides nothing.**

**Why the pairs differ: mostly the first launch, and that looks more like load than like a cold start.** Step 1 took 51.4 s longer than step 4, which trains the same plain nets. The two steps with graphs
differ by 13.1 s. The parts of step 1 below are those of its slowest net.

- **The libraries had just been in use.** Run [BTS](2026-12-23-small-bt6.md) had trained on the card with the same Python environment until 19:56:28, ten minutes earlier, and one of its two nets had the shape of `ours`.
- **19.3 of the 51.4 s lie in the second window.** By then the processes had run for 70 s and trained a whole window. The updates of its three nets still took 1.26 to 1.37 times longer there than in step 4.
- **Copying the rows was slow (6.4 and 7.2 s in the two windows, 2.6 and 2.4 in step 4), but cold files are not the likely cause.** Step 2 read the same files again two minutes later and needed 8.4 and 4.2 s.
- **A cold start could explain the 32.1 s of the first window at the most.** 21 of them are two waits: before the first update (12.6 s against 1.7), and in the readings after the updates (13.9 against 3.7). The
  first update was slow too (3.9 s against 1.9), as after a cold start. But three nets waited 11.6 s before their first update in the [other cell](2026-12-23-nets-side-by-side.md) as well, where four
  trainers had started together in the second launch; the very first launch there, a single net, waited 4.8 s.
- **The known disturbance explains the smaller part at the most.** Three CPU trainers of another job (below) ended at 20:07:05. Of the 51.4 s, 33.8 came after the first update at 20:06:57: the second of the two waits and
  the whole second window lie after their end.
- **Which load it was is not known.** The load average does not show it: it was higher in both steps with graphs. It counts threads that run, or wait for the processor or the disk, as a mean over about a minute;
  it does not show how busy the memory is.

**The reading does not hang on it.** Any time taken off step 1 only lowers the gain: without the 32.1 s the first pair would read 1.09 and the median 1.06. And the second pair alone rules out the adoption.

**The second pair was uneven the other way.** Step 3 ran at a higher load average than step 4 (25 against 14). The recording leaves "the rest" as it is (first cell, alone: 45.4 s with graphs against 46.3 plain, and
48.0 against 47.2), but here the rest took longer in the step with graphs: 10.8 s for `ours`, which saved 12.3 s in its updates, and 5.2 s for `links`, which saved 2.8 and so was slower with graphs. With an equal rest the
pair would have read 1.10 (that of step 4) to 1.17 (that of step 3), at the line of the adoption or a little above it. So the cell does not show that the switch saves nothing; it shows a saving too small and too
unsteady for the lines drawn before it.

**The expected 1.4 to 1.6 was too high.** It was scaled from hours in which the trainers ran slowly. In step 4 each of three plain nets made more updates a second (5.3 to 5.6) than one alone in the first cell (3.7 and 4.2).
The switch takes work from the processor, so it gains least when the processor is quick.

**Confounds.**

- Three tiny CPU trainers of another job (one thread each, lowest priority) ran until 20:07:05, during the first 45 s of step 1.
- Other programs kept about ten threads busy throughout. The load in the table includes the cell's own trainers.
- The order plain, graphs, graphs, plain takes out a steady drift. This one was not steady: 124, 84, 71 and 73 s.
- Two pairs give no error bar.

**Files.** The [reader's whole output](source/2026-12-23-recorded-training-pass/reading_pairs.txt). The observations lie in the bank `$BANK2`: `run/cell.log` (sha256 `98fef668…f366fae31`), `run/card.txt`
(`59a9bd37…bc8a121af`), and the checkpoints of all twelve nets.
