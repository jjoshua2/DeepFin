# OWN · Does one process that owns the GPU make the collect faster, and does merging the processes' requests add to it?

**REGISTERED, NOT launched (2026-12-21).** Three things must hold before launch:
- this record is on main;
- #2087 is merged, and the run uses a clean detached worktree at main at or after that merge (the sha goes into the readout), with the extensions built for the GPU interpreter;
- nothing else uses the GPU or much of the CPU: a pause window. The benchmark's own GPU gate refuses a busy card.

No number of this experiment exists yet: nothing in #2087 has run on a GPU.

## Question

Today every collect process loads the net and runs its own evaluator: six CUDA contexts, six sets of buffers, and small batches that take turns on one card. `--collect-evaluator shared` (#2087, default off) keeps the searches in CPU-only processes and lets one owner process run the network for all of them. Two levers, read one after the other:

1. **`shared`, without coalescing.** The owner forwards every request alone, with the rows and chunks the per-process evaluator would use. The games and rows must therefore be the same; only the time may change.
2. **Coalescing on top** (`--collect-coalesce-rows auto`). The owner merges the queued requests of several processes into one forward. A row then shares its bf16 forward with other rows, so its output may move a little.

**Hypothesis.** One context instead of six, and no host copy of a row (the owner page-locks the workers' shared memory and copies by DMA), cut the collect's wall time by at least 5%. Merged batches cut at least another 5%, and move the search no more than another batch composition of the same search does.

**Why it might not.** Six contexts overlap their host work; one owner serves one request at a time, so without coalescing it can be the slower one. Coalescing pays only where a forward's cost is mostly fixed: in the owner loop on the CPU, with a stub network, it handled 25% more rows per second at 6 ms + 1 µs a row and 6% fewer at 2 ms + 5 µs a row. Neither figure carries to the GPU.

## Settings and inputs

The main line's own collect, unchanged except for the mode:

| | |
|---|---|
| Settings | `config.settings` of line F's generation 447 collect manifest (sha256 `a1b3e282d41044455ee08af4456671cc08e9b64257af81fd8115edd67463e733`): fixed Q scale (`q_spread_floor` 2.0), gumbel target batch 64, topk 16, 100 / 16 simulations, a quarter of the plies in full, 6 processes × 128 boards, 512-row forward chunks, `in_tree_twofold`, tree reuse off, leaf cache off, 3,840 games |
| Network | F-447's `model_avg.pt` (sha256 `d0d769c6af1b0755ab83a631113fdc0b26f8b5b4e717c7edf6fb67a0d3143970`) |
| Openings | the TRAIN book of that manifest (sha256 `1a98416db7263005da0412403267e722b8b0e814c2569728ee77e35421bcef1f`) |

Every cell is a fresh generation 1 in its own directory: the same openings, dealt to the same processes in the same order, with the same per-game random streams.

**Control.** The per-process collect of the same settings and seed, in the same repeat. **Null control:** the two per-process repeats against each other. They tell whether a collect is repeatable at all on this card (without that, no identity can be read), and how far apart two equal collects are in wall time. For scale: line F's last four generations took 275 to 282 s of play each, with four different nets.

## Steps

`$F447` is line F's generation 447 directory, `$BOOK` the openings, `$OUT` an empty directory outside the checkout. Each step runs only if the one before it exited 0, except that step 5 reads whatever exists.

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=.
export CAE_COLLECT_OWNER_TRANSPORT=direct   # an owner that cannot run it fails, it never falls back
export CAE_COLLECT_OWNER_TIMEOUT_S=300      # a hung owner fails the cell after 5 minutes, not 30
IN="--checkpoint $F447/train/model_avg.pt --openings $BOOK --settings-json $F447/collect/manifest.json"

# 1. The owner loop on the device: every reply against evaluate_inplace. No test may be skipped.
CAE_TEST_GPU=1 "$GPU_PY" -m pytest -rs -k cuda \
  tests/test_simple_rl_shared_owner_device.py tests/test_forward_chunking.py

# 2. Identity, null control, wall time, VRAM: a warm-up, then per-process, shared, coalesced and the reverse.
"$GPU_PY" scripts/bench_collect_owner.py collect $IN --repeats 2 --warmup-games 768 \
  --vram-ceiling-mib 6144 --out "$OUT/collect"

# 3. The drift of coalescing at the same 768 games' positions.
"$GPU_PY" scripts/bench_collect_owner.py drift $IN --vram-ceiling-mib 6144 --out "$OUT/drift"

# 4. The owner killed in the middle of a 768-game collect, which is then resumed.
"$GPU_PY" scripts/bench_collect_owner.py kill-resume $IN --out "$OUT/kill"

# 5. The deciding command.
"$GPU_PY" scripts/bench_collect_owner.py verdict --collect "$OUT/collect" --drift "$OUT/drift" --kill "$OUT/kill"
```

**What each step shows**

1. Four cases, both transports with and without coalescing, over shared memory the owner has page-locked itself. Without coalescing each reply must be the same bits as `evaluate_inplace` of the same rows; with coalescing, within two bf16 steps at the output's largest magnitude.
2. `shared` must have the content digest (every stored array and `games.jsonl`) of its repeat's per-process collect. Wall time is that of the whole `collect_generation` call. The warm-up is in no reading.
3. One per-process collect journals its games. Four replays force those games' moves, full/fast choices and noise, and search every ply again under their own settings, so all rows sit at the same (game, ply):
   - `x-same`, the same settings: checks the replay itself (every replay must hold the reference's positions and moves);
   - `x-chunks`, the same requests forwarded at most 32 rows at a time: the batch-composition noise the lever is judged against;
   - `x-coalesced`: the lever;
   - `x-control`, target batch 1, a known change of the search: shows whether the gate can see one. Reported, never deciding.
4. The owner gets SIGKILL once a process has committed games. Passed if the collect fails unsealed, no process and no shared-memory segment is left, the card's used memory returns to within 512 MiB of its starting value within two minutes, and the same command seals all 768 games and kept committed ones. (`rows_per_shard` is 500 in this step, so that games are committed early.)

## Decision rule (written before any number exists)

`verdict` applies this rule; its 5% and the drift numbers are `RULE` in the benchmark, and the VRAM ceiling is the flag of steps 2 and 3. **Cut** = 1 − the geometric mean over the two repeats of wall(mode) / wall(base). **Spread** = the larger per-process wall time over the smaller, minus 1.

**`shared` without coalescing**, in this order:

| Verdict | When |
|---|---|
| UNREAD | the two per-process collects differ in content (identity cannot be read); or the run is not the configuration under test: a transport other than `direct`, forwards without a graph for want of graph slots (`eager_over_max_graphs` above 0), a cell that began with more than 512 MiB of extra VRAM in use, no VRAM reading, or missing cells |
| **REJECT** | `shared` differs from per-process in content while the null control does not; or its VRAM peak is over the ceiling; or step 4 fails |
| **ADOPT** | cut against per-process ≥ 5%, faster in both repeats, and cut > spread |
| UNREAD | cut ≥ 5% without the other two; or cut < 5% with a spread of 5% or more |
| NOT ADOPTED | cut < 5% otherwise |

**Coalescing on top** is read only if `shared` is correct (no UNREAD or REJECT for a reason other than speed):

| Verdict | When |
|---|---|
| UNREAD | its own cells have a transport or graph fault; or a replay does not hold exactly the reference's positions |
| **REJECT** | drift above the tolerance, whatever the speed; or VRAM over the ceiling, in step 2 or 3 |
| **ADOPT** | cut against `shared` ≥ 5%, faster in both repeats, and cut > spread. If `shared` alone was not adopted for its speed, the cut against per-process must also be ≥ 9.75% (both steps' bars at once: 1 − 0.95²) |
| UNREAD / NOT ADOPTED | as above |

**Drift tolerance:** that of the [speed-lever qualification](2026-12-21-speed-lever-gpu-qualification.md). Over the rows with a policy target, `x-coalesced`'s mean total variation of the policy target ≤ 1.25 × `x-chunks`'s + 0.001, and its chosen-move disagreement ≤ 1.25 × `x-chunks`'s + 0.005. If `x-control` stays inside the tolerance, the verdict says that the gate's sensitivity was not shown.

**One difference from that qualification: the noise replay.** It uses the same search at half the boards. That is pure batch noise only at its target batch of 1. The main line's target batch of 64 is counted over all boards of a process, so half the boards means more visits per board before any result is back, which is another search: on the CPU, where a row's output does not depend on its batch, a half-board replay still moved one row of 112. Smaller forward chunks change only which rows share a forward, so the noise is not overstated and the tolerance not widened. The probe fails if the forwards were not in fact split.

**VRAM ceiling:** 6,144 MiB above the cell's starting reading. The collect's own estimate is 3.5 GiB for one such process and 21.2 GiB for six; an owner that needs far more than one process defeats the purpose.

**What an ADOPT changes.** The next run of the main line registered after the readout passes the flags; no default changes, and run [VP](2026-12-21-rl-scratch-vp-value-blend-and-deeper-search.md), registered with the shared owner off, stays as registered. A REJECT for identity also takes `collect_evaluator` out of the settings that count as execution-only for `--collect-from` and for pooled windows.

## What stops the run

- Any non-zero exit of steps 1 to 4. Step 2 ends at once, without playing the remaining cells, on a transport other than `direct`, a VRAM peak over the ceiling, or a cell that starts with more than 512 MiB of extra VRAM in use. It plays on after an identity failure, because only the second per-process cell can say how to read it.
- A failed collect. Nothing is retried blindly.
- The time limit below.
- By hand: SIGTERM or SIGKILL to the benchmark ends its collect and every process under it.

## Cost and recovery

**GPU time: about 50 minutes; stop at 2 hours.** Step 1 takes about 3 minutes; step 2 a 1.5-minute warm-up and six cells of about 5 minutes; step 3 five 768-game cells, about 10 minutes together (the batch-1 control is the slow one, and its cost is not measured); step 4 about 4 minutes.

**Disk:** a generation is about 0.2 GB, under 2 GB in all. After the readout the `run/` directories can go; `bench.json`, `drift.json`, `kill_resume.json`, each cell's `cell.json` and `games.jsonl`, and the journals are kept.

**Recovery.** Nothing persistent changes: no default, run or manifest outside `$OUT`. An interrupted step is run again whole into a new directory; a comparison never mixes cells of two runs.

## Confounds and limits

- **One host, one net, one shape** (6 × 128 boards, target batch 64). At target batch 1, which the speed-lever qualification tests, requests are smaller and more frequent, and both levers would need their own reading.
- **The leaf cache is off here.** If that qualification adopts it, `shared` with the cache needs an identity run of its own: the workers' caches bind to the owner's network, which so far only the CPU tests cover.
- **Coalesced cells need not play the same games**, and need not repeat from the seed: which rows share a forward depends on arrival times. Their work differs by chance; over 3,840 games that is expected to be well under 2%. Rows per second are reported beside the wall time and decide nothing.
- **Drain.** The timings include the drain of one generation, where batches are small.
- **Foreign load.** The card is checked before every step, and its used memory before every cell of step 2; the CPU load is recorded with each cell but not checked. The null control's spread is the guard.
- **No strength reading.** Wall time and drift do not establish playing strength.
