# 2026-12-23 · Does a training pass recorded as one CUDA graph train the same net, faster?

**Shown on the CPU with a stand-in for the recorder, which notes every call, refuses reads by the host and replays without Python. The GPU cell below is registered, NOT launched. The switch is off by default
(`--cuda-graphs` of the scratch loop, `cuda_graphs` in its settings).**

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

Open.
