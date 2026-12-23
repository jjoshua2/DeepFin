# 2026-12-23 · Does a training pass recorded as one CUDA graph train the same net, faster?

**CORRECT, BUT TOO LITTLE GAIN (2026-12-23), by the registered rule.** On the card all five nets with recorded passes end on the same bits as the plain ones. The main line's net trains 2.19 times
as many updates a second, the small net with links 1.49 times; the rule asked for 1.5 from both. The switch stays off by default (`--cuda-graphs` of the scratch loop, `cuda_graphs` in its settings).
[Verdict](#verdict).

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
- **Seen afterwards, and not part of the rule: the first update of a process.** It is a plain one, before anything is recorded, and weighs much in windows of 134 updates. For `links` it took 4.0 seconds
  in the plain run and 8.8 in the one with graphs; in the other cell, without graphs, 5.2 and 13.0. Without it the gains are 2.33 (`ours`) and 1.76 (`links`).
- **What a whole window gains is less,** because loading, copying and the readings after it stay as they are: 1.51 times less time for `ours`, 1.22 for `links`. That is about 20 and 10 seconds a window.
- **With the program for several nets,** not part of the rule: the windows of the three nets with graphs together took 3.6 times less time than the plain ones one after another.
  The other cell read 2.18 for three plain nets, in another hour.
- **Not shown:** a phase with a snapshot in the middle, longer trainings, other shapes, and a quiet machine.
