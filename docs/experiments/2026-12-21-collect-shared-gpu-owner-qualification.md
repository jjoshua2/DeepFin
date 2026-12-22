# OWN · Does one process that owns the GPU make the collect faster, and does merging the processes' requests add to it?

**REGISTERED, NOT launched (2026-12-21).** It is played after run [VP](2026-12-21-rl-scratch-vp-value-blend-and-deeper-search.md). These must hold before the start:

- this record is on main, and [its inputs are pinned](#inputs-pinned-before-the-start) by a dated line;
- #2087 (the shared owner) and #2112 (the benchmark's `gpu-tests`, control range and bars below) are on main. The run uses a clean detached worktree at main at or after both merges (the sha goes into the readout), with the extensions built for the GPU interpreter;
- **a CPU-quiet window** lasts from step 1 to step 5: no run is live, and none of our other jobs computes on the machine, neither on the GPU nor on the CPU. The benchmark's own GPU gate refuses a busy card before every step that uses it; nothing refuses a busy CPU, so the operator sees to it, and the readout gives the load before each cell.

No number of this experiment exists yet: nothing in #2087 has run on a GPU.

## Question

Today every collect process loads the net and runs its own evaluator: six CUDA contexts, six sets of buffers, and small batches that take turns on one card. `--collect-evaluator shared` (#2087, default off) keeps the searches in CPU-only processes and lets one owner process run the network for all of them. Two levers, read one after the other:

1. **`shared`, without coalescing.** The owner forwards every request alone, with the rows and chunks the per-process evaluator would use. The games and rows must therefore be the same; only the time may change.
2. **Coalescing on top** (`--collect-coalesce-rows auto`). The owner merges the queued requests of several processes into one forward. A row then shares its bf16 forward with other rows, so its output may move a little.

**Hypothesis.** One context instead of six, and no host copy of a row (the owner page-locks the workers' shared memory and copies by DMA), cut the time of a generation by at least 5%. Merged batches cut at least another 5%, and move the search no more than another batch composition of the same search does.

**Why it might not.** Six contexts overlap their host work; one owner serves one request at a time, so without coalescing it can be the slower one. Coalescing pays only where a forward's cost is mostly fixed: in the owner loop on the CPU, with a stub network, it handled 25% more rows per second at 6 ms + 1 µs a row and 6% fewer at 2 ms + 5 µs a row. Neither figure carries to the GPU.

## Settings and inputs

The main line's own collect as run VP plays it, unchanged except for the mode:

| | |
|---|---|
| Settings | `config.settings` of the collect manifest of **VP line A's last sealed generation** at the time of the start. Expected: fixed Q scale (`q_spread_floor` 2.0), gumbel target batch 64, topk 16, 100 / 16 simulations, a quarter of the plies in full, 6 processes × 128 boards, 512-row forward chunks, `in_tree_twofold`, tree reuse off, leaf cache off, **no Stockfish labels** (`sf_labels` false, `sf_nodes` 1), **resignation at −0.93**, 3,840 games |
| Network | that generation's playing average, `train/model_avg.pt` |
| Openings | the TRAIN book that manifest names |

Line A is read whichever line VP adopts. B's collect has the same settings. H's does not (200 / 32 simulations, 4 processes): if H becomes the main line, this reading does not carry over to it.

Every cell is a fresh generation 1 in its own directory: the same openings, dealt to the same processes in the same order, with the same per-game random streams.

### Inputs, pinned before the start

VP is still running, so its last generation does not exist yet. **A dated line under this table fills in every row before the start**, and the settings above as the manifest really records them:

| Input | sha256 |
|---|---|
| Generation `$GEN` (line A, number) | – |
| `$GEN/collect/manifest.json` | *to be pinned* |
| `$GEN/train/model_avg.pt` | *to be pinned* |
| `$BOOK` | *to be pinned* |

```sh
sha256sum "$GEN/collect/manifest.json" "$GEN/train/model_avg.pt" "$BOOK"
```

### The control, and the pace it must keep

**Control.** The per-process collect of the same settings and seed, in the same repeat. **Null control:** the two per-process repeats against each other. They tell whether a collect is repeatable at all on this card (without that, no identity can be read), and how far apart two equal collects are in wall time.

**Why the control needs a bound.** Two controls that are 7.2% slow bring a `shared` that changes nothing to its bar of 6.7%, and the spread between them shows nothing if both are slowed alike. So a control counts only at the pace of a quiet machine.

- **The reference** is the pace per row, seconds of play (`stats.active_seconds`) over stored rows, of the sixteen undisturbed collects 417–432 of line F in run VO. `$CONTROL` is those sixteen manifests. Their median is **3.979 ms a row**. Hashing the sixteen sha256 values, in order and one a line, gives `f4856af55e985e1197536179634369b497c90b0672d24a82fa68f379ba384b24`.
- **A per-process cell is accepted at 0.90 to 1.05 of it**, 3.581 to 4.178 ms a row. Outside that, step 2 ends and no speed is read. The range reaches less far up than down on purpose: a slowed control flatters the new modes, a fast one only hides a gain.
- **It is corrected for nothing.** F resigned at −0.90 and stored Stockfish labels, line A does neither, and VP's code is newer. The step accepts these two settings as different, records them, and refuses a manifest with any other difference or one given twice.
- **What the range does.** On F's and M's collects [below](#what-two-repeats-can-tell-apart), each against its own line's median, with both controls slowed by the same 0 to 15% and a `shared` that changes nothing: at most 0.4% of the choices pass the range and read ADOPT, at the worst slowdown. A control that is not slowed passes in all choices with F's scatter and in 88% with M's.

**The pace may be set anew once, by a dated line before the start**, if line A's pace on a quiet machine turns out to be another one, for example because it stores no Stockfish labels. Then `$CONTROL` becomes at least 8 collects of line A that were made with the CPU quiet, named by number and hash. It is decided before any cell of this qualification is played, and not after. This may well be needed: line A's first five collects in VP took 1.04 to 1.09 of the reference, but beside other CPU work, so they say nothing about a quiet machine.

## Steps

`$GEN` is line A's pinned generation, `$BOOK` the openings, `$CONTROL` the reference's manifests, `$OUT` an empty directory outside the checkout.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=.
export CAE_COLLECT_OWNER_TRANSPORT=direct   # an owner that cannot run it fails, it never falls back
export CAE_COLLECT_OWNER_TIMEOUT_S=300      # a hung owner fails the cell after 5 minutes, not 30
IN="--checkpoint $GEN/train/model_avg.pt --openings $BOOK --settings-json $GEN/collect/manifest.json"

# 1. The owner loop on the device: every reply against evaluate_inplace. A skipped test is a failure.
"$GPU_PY" scripts/bench_collect_owner.py gpu-tests --out "$OUT/tests"

# 2. Identity, null control, wall time, VRAM: a warm-up, then per-process, shared, coalesced, and coalesced, per-process, shared.
"$GPU_PY" scripts/bench_collect_owner.py collect $IN --control-manifests $CONTROL --repeats 2 \
  --warmup-games 768 --vram-ceiling-mib 6144 --out "$OUT/collect"

# 3. The owner killed in the middle of a 768-game collect, which is then resumed.
"$GPU_PY" scripts/bench_collect_owner.py kill-resume $IN --out "$OUT/kill"

# 4. The drift of coalescing at the same 768 games' positions.
"$GPU_PY" scripts/bench_collect_owner.py drift $IN --vram-ceiling-mib 6144 --out "$OUT/drift"

# 5. The deciding command.
"$GPU_PY" scripts/bench_collect_owner.py verdict --collect "$OUT/collect" --drift "$OUT/drift" --kill "$OUT/kill"
```

| Step | Runs when |
|---|---|
| 1 | always, first |
| 2 | step 1 exited 0 |
| 3 | step 2 exited 0, or 4 (only coalescing failed) |
| 4 | steps 2 and 3 exited 0 |
| 5 | step 2 has written its `bench.json`, whatever the other steps did |

**Step 3 stands before step 4 so that coalescing cannot take `shared`'s verdict with it.** `shared` needs steps 2 and 3 only. If coalescing drifts too far, or goes over the memory ceiling, that is a verdict on coalescing.

**What each step shows**

1. The eleven CUDA tests of the owner and of the chunked forwards, behind the GPU gate. Four of them run the owner's loop, with both transports, with and without coalescing, over shared memory the owner has page-locked itself. Without coalescing each reply must be the same bits as `evaluate_inplace` of the same rows; with coalescing, within two bf16 steps at the output's largest magnitude. The step fails unless every one passed.
2. `shared` must have the content digest (every stored array and `games.jsonl`) of its repeat's per-process collect. Wall time is that of the whole `collect_generation` call. The warm-up is in no reading. Control and `shared` alternate, so a slow spell cannot fall on both controls and spare the `shared` cell between them.
3. The owner gets SIGKILL once a process has committed games. Passed if the collect fails unsealed, no process and no shared-memory segment is left, the card's used memory returns to within 512 MiB of its starting value within two minutes, and the same command seals all 768 games and kept committed ones. (`rows_per_shard` is 500 in this step, so that games are committed early.) Without a memory reading before the start it does not start at all.
4. One per-process collect journals its games. Four replays force those games' moves, full/fast choices and noise, and search every ply again under their own settings, so all rows sit at the same (game, ply):
   - `x-same`, the same settings: checks the replay itself (every replay must hold the reference's positions and moves);
   - `x-chunks`, the same requests forwarded at most 32 rows at a time: the batch-composition noise the lever is judged against;
   - `x-coalesced`: the lever;
   - `x-control`, target batch 1, a known change of the search: shows whether the gate can see one. Reported, never deciding.

## Decision rule (written before any number exists)

`verdict` applies this rule; its numbers are `RULE` in the benchmark, and the VRAM ceiling is the flag of steps 2 and 4. **Cut** = 1 − the geometric mean over the two repeats of wall(mode) / wall(base). **Spread** = the larger per-process wall time over the smaller, minus 1.

### The bar is 5% of a generation

A faster collect is worth what it saves of a **generation**, and the training step does not get faster. The benchmark times collects only, so the bar is converted with the collect's share of a generation: **74.2%**, 282.5 of 380.7 s, the means of the sixteen undisturbed generations 417–432 of line F in run VO. Everything else in a generation is taken to last as long as before.

| Question | Bar, of a generation | The same, of the collect |
|---|---|---|
| `shared` against per-process | 5% | **6.7%** of the per-process collect |
| Coalescing against `shared` | 5% of the generation with `shared` | **6.9%** of the `shared` collect if `shared` just meets its bar, 7.0% if it cut 15%: the collect is by then a smaller part of the generation |
| Both together, against per-process, if `shared` alone was not adopted for its speed | 9.75% (both steps' bars at once: 1 − 0.95²) | **13.1%** of the per-process collect |

The share is fixed here and is not measured again. Without Stockfish labels VP's collect may be a slightly smaller part of its generation than F's was, so the true bar may lie a little higher.

### `shared` without coalescing, in this order

| Verdict | When |
|---|---|
| UNREAD | the two per-process collects differ in content (identity cannot be read); or the run is not the configuration under test: a transport other than `direct`, forwards without a graph for want of graph slots (`eager_over_max_graphs` above 0), a cell that began with more than 512 MiB of extra VRAM in use, or a per-process or `shared` cell without a VRAM reading |
| **REJECT** | `shared` differs from per-process in content while the null control does not; or its VRAM peak is over the ceiling; or step 3 fails |
| UNREAD | a per-process cell outside the accepted pace; missing cells of the two modes; no reference pace or no memory ceiling given; no result of step 3, or no memory reading after its kill |
| **ADOPT** | cut ≥ its bar, faster in both repeats, and cut > spread |
| UNREAD | cut ≥ its bar without the other two; or cut below it with a spread of 6.7% or more |
| NOT ADOPTED | cut below its bar otherwise |

A fault in a coalesced cell does not enter this table, with one exception: a cell that began with extra VRAM in use, because something was then on the card.

### Coalescing on top, in this order

| Verdict | When |
|---|---|
| UNREAD | its own cells have a transport or graph fault or no VRAM reading; or any cell of step 2 began with more than 512 MiB of extra VRAM in use |
| **REJECT** | its VRAM peak in step 2 is over the ceiling. Its other cells are then not played, `shared`'s are |
| UNREAD | `shared` is UNREAD or REJECT for a reason other than speed; or a coalesced cell is missing |
| **REJECT** | VRAM over the ceiling in step 4 |
| UNREAD | no result of step 4, a replay without a VRAM reading, or one that does not hold exactly the reference's positions |
| **REJECT** | drift above the tolerance, whatever the speed |
| UNREAD | no memory ceiling given in step 4 |
| **ADOPT** | cut against `shared` ≥ its bar, faster in both repeats, and cut > spread. If `shared` alone was not adopted for its speed, the cut against per-process must also meet the bar for both together |
| UNREAD / NOT ADOPTED | as above |

**Drift tolerance:** that of the [speed-lever qualification](2026-12-21-speed-lever-gpu-qualification.md). Over the rows with a policy target, `x-coalesced`'s mean total variation of the policy target ≤ 1.25 × `x-chunks`'s + 0.001, and its chosen-move disagreement ≤ 1.25 × `x-chunks`'s + 0.005. If `x-control` stays inside the tolerance, the verdict says that the gate's sensitivity was not shown. `verdict` prints the drift of every replay beside its words, and for every cell of step 2 its wall time, its pace against the reference, the load before it and its memory.

**One difference from that qualification: the noise replay.** It uses the same search at half the boards. That is pure batch noise only at its target batch of 1. The main line's target batch of 64 is counted over all boards of a process, so half the boards means more visits per board before any result is back, which is another search: on the CPU, where a row's output does not depend on its batch, a half-board replay still moved one row of 112. Smaller forward chunks change only which rows share a forward and how large it is. **That their noise is not larger than that of ordinary batches is an assumption:** forwards of at most 32 rows run on other graph sizes than the collect's, and nobody has measured what that does to a row. If it does more than coalescing's own batches, the tolerance is too wide. So the readout gives `x-chunks`'s drift as a number of its own, next to the lever's and to `x-control`'s. The probe fails if the forwards were not in fact split.

**VRAM ceiling:** 6,144 MiB above the cell's starting reading. The collect's own estimate is 3.5 GiB for one such process and 21.2 GiB for six; an owner that needs far more than one process defeats the purpose.

**What an ADOPT changes.** The next run of the main line registered after the readout passes the flags; no default changes, and VP stays as registered, with the shared owner off. A REJECT for identity also takes `collect_evaluator` out of the settings that count as execution-only for `--collect-from` and for pooled windows.

## What two repeats can tell apart

The time of a collect differs between generations of one line. The nets and games differ too, so this is an upper estimate for two equal collects. From run VO:

| Line, generations | Mean play time | Standard deviation | Range | Pairs more than 5% apart |
|---|---:|---:|---|---:|
| F, 417–432 (undisturbed) | 282.5 s | 1.2% | 277–288 s | 0 of 120 |
| M, 417–432 (undisturbed) | 261.2 s | 2.5% | 252–280 s | 19 of 120 |
| F, all of 400–447 (other jobs beside some) | – | 47.8% | up to 1,265 s | 13 of 47 neighbours |
| M, all of 400–447 (other jobs beside some) | – | 25.3% | up to 611 s | 18 of 47 neighbours |

The rule for `shared` was replayed on the sixteen undisturbed collects of each line: every ordered choice of four stands for the two per-process and the two `shared` cells, and the latter are shortened by a true cut. Share of the choices that read ADOPT:

| True cut of the collect | 0% | 3% | 4% | 5% | 6% | 6.7% | 7% | 8% | 9% | 10% | 12% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| With F's scatter | 0% | 0% | 0% | 7% | 27% | 50% | 59% | 86% | 98% | 100% | 100% |
| With M's scatter | 0% | 4% | 9% | 19% | 34% | 48% | 52% | 70% | 83% | 92% | 99% |

- **Two repeats can tell a cut of 8 to 10% of the collect from no cut at all. They cannot tell 4% from 6%.** A cut exactly at the bar is adopted about half the time.
- **So NOT ADOPTED does not mean that the cut is below the bar.** The readout gives the cut, both repeats and the spread, and claims no more than that.
- **Coalescing on top** has nearly the same bar and the same number of cells, so about the same power. The scatter of coalesced cells is not known.
- **A steady drift is not cancelled.** Each control is played right before its `shared`. If every cell took 1% longer than the one before it, the cut of `shared` would read one point too small, and one point too large if every cell got faster. The range above bounds how far a control can be off; the warm-up takes the first start out.
- The number of repeats stays at two. The spread is a largest value over a smallest one, so it grows with more repeats, and this rule was not checked for them.

## What stops the run

- Any non-zero exit of steps 1 to 4, except that step 3 also follows an exit of 4 from step 2. Step 2 ends at once, without playing the remaining cells, on a transport other than `direct` or a VRAM peak over the ceiling in a `shared` cell, on a `shared` or per-process cell without a VRAM reading, on a cell that starts with more than 512 MiB of extra VRAM in use, and on a per-process cell outside the accepted pace. A transport fault, a missing reading or too much VRAM in a coalesced cell drops only the other coalesced cell. Step 2 plays on after an identity failure, because only the second per-process cell can say how to read it.
- A failed collect. Nothing is retried blindly.
- **Step 2 is played at most twice in all.** The one repeat is allowed after a control outside the accepted pace, and after a step 2 that was interrupted or failed before it wrote its `bench.json`. Each cell prints its time when it ends, so whoever stops the step has seen part of the answer: such a stop **counts as the one repeat**. The cause is found and removed first. The whole step runs again into a new directory, with the same inputs and the same `$CONTROL`. **The second readout decides, whatever it says.** The first one's cells are reported beside it.
- The time limit below.
- By hand: SIGTERM or SIGKILL to the benchmark ends its collect and every process under it.

## Cost and recovery

**GPU time: about 50 minutes; stop at 2 hours.** Step 1 takes about 3 minutes; step 2 a 1.5-minute warm-up and six cells of about 5 minutes; step 3 about 4 minutes; step 4 five 768-game cells, about 10 minutes together (the batch-1 control is the slow one, and its cost is not measured).

**Disk:** a generation is about 0.2 GB, under 2 GB in all. After the readout the `run/` directories can go; `gpu_tests.json`, `bench.json`, `drift.json`, `kill_resume.json`, each cell's `cell.json` and `games.jsonl`, and the journals are kept.

**Recovery.** Nothing persistent changes: no default, run or manifest outside `$OUT`. An interrupted step is run again whole into a new directory, and what it had printed is reported; for step 2 that is [the one repeat](#what-stops-the-run). A comparison never mixes cells of two runs.

## Confounds and limits

- **One host, one net, one shape** (6 × 128 boards, target batch 64). At target batch 1, which the speed-lever qualification tests, requests are smaller and more frequent, and both levers would need their own reading.
- **The leaf cache is off here.** If that qualification adopts it, `shared` with the cache needs an identity run of its own: the workers' caches bind to the owner's network, which so far only the CPU tests cover. With the cache on there is also a known gap: if the driver stops after the last worker finished and before the owner's last check of its network, the next attempt seals without that check.
- **Coalesced cells need not play the same games**, and need not repeat from the seed: which rows share a forward depends on arrival times. Their work differs by chance; over 3,840 games that is expected to be well under 2%. Rows per second are reported beside the wall time and decide nothing.
- **Drain.** The timings include the drain of one generation, where batches are small.
- **Foreign load.** The card is checked before every step that uses it, and its used memory before every cell of step 2; the CPU load is recorded with each cell but not checked. The quiet window, the accepted pace and the null control's spread are the guards. None of them sees a load that slows only the `shared` cells; that would hide a gain.
- **No strength reading.** Wall time and drift do not establish playing strength.
