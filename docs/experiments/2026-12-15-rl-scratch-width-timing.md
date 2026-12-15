# 2026-12-15 · Is selective width faster on the GPU?

**Conditional timing registration.** The [CPU screen](2026-12-15-rl-scratch-optional-width.md#verdict-on-2026-12-15) assigned extra width to 26.64% of the test positions. Its loss reduction cleared the nomination threshold. Routing incurs costs of its own, and fixed CUDA graph shapes make us pay for unused capacity. This study tests whether the warmed evaluator actually saves time.

The hypothesis is that the frozen selector can save at least 1% of service time against **both** ways to run the wider network on **both** request sequences. A pass warrants work on production overflow handling and representative traces. Playing strength, leaf quality, data generation speed and deployment remain open questions.

## What runs

Use the reviewed merge of this registration and its [operating instructions](source/2026-12-15-rl-scratch-width-timing/README.md). Pin the evaluator, collector, actor, precision and arena sources to the versions at `99065c272caf0302ce3d005fbd71e33c3a9913e2`. Check every file in the private CPU study against the inventory with SHA-256 `2c59a787483d6892ce2a96f0c731c73846f37de33a69abe726f25319c63362a3` before device use and at the end. The only study inputs used to compute outputs are the frozen VH197 actor, optional weights, fit, threshold and six original VH204–209 panels of 3,072 boards. Check every row against its recorded selection before casting to FP32. Use legal masks for validation. Preserve row order and ignore any saved predictions and targets.

Each path and mode gets its own eager model and evaluator. Use evaluation mode with only the policy and WDL heads, zero volatility usage and one traversal of all eight blocks. Let h be the input to the original 384-unit Mish feed-forward network F in zero-based block 5. Keep the residual scale 0.5 and second normalization. The only change is how this block runs.

| Mode | Computation |
|---|---|
| Short | F(h) alone, the original actor. Descriptive baseline. |
| Split | F(h) plus the trained optional network E(h) everywhere. |
| Concat | A single 768-unit layer everywhere. Concatenate incoming projections and biases, join outgoing columns and add outgoing biases once in FP32 before capture. |
| Route | Run F on every board. Score each independently on the device. Execute E on a fixed number of rows and use only the selected outputs. |

For Route take the FP32 mean over 64 tokens. Apply the sealed affine predictor in FP64 and select scores strictly above the frozen cutoff. An exact tie, nonfinite score or excess demand invalidates the whole attempt. A persistent device flag records faults across replays. Each physical graph of N real rows runs E on C = N rows when N < 64 and otherwise ceil(N/2). Stable partition by prefix sum puts selected rows first. Gather C rows, mask spare results and scatter to the original unique indices. At C = N use the mask directly. No other board influences the decision. No host score, dynamic filtering, fallback or skipped batch is allowed. The timed forward includes selection, packing, extra computation, unpacking and the stored mask and scores, and the fault and row counters. Its outputs stay inside the test.

## Fixed requests

Split each generation into consecutive halves of 1,536 boards. Each of the resulting 12 blocks visits both paths using the same rows. Use the real one-slot collection and two-slot arena evaluator factories with BF16 autocast, FP32 pinned inputs, 4,672 policy and three WDL logits, 4,096 maximum batch and 512 maximum rows per graph and chunk. Disable relations, compact legal transport, padding to compiled buckets and tracing.

| Path | Requests in order | Physical graph sizes | Extra rows billed to Route |
|---|---|---|---:|
| Collection | Synchronous 128 with output copy, then async 384 and 1,024, draining each | 128, 384, 512, 512 | 768 |
| Node odds | Async 100, two simultaneous requests of 680 on separate slots, then 12 and 64 individually | 100, 512, 168, 512, 168, 12, 64 | 774 |

Collection uses concurrency 128 and top-k 16. Each evaluator shares one asynchronous stream across slots. The synchronous collection root uses the calling stream. Submit both 680 requests before either wait. Drain every wave before reusing a slot. Each input is a saved full-search position. The shapes exercise tails, repeated graphs on distinct rows and one- and two-slot service. The panel omits search, live padding, other workers, Stockfish overlap and the actual distribution of leaf positions.

## When a measurement counts

1. Verify the CPU structure tests, including FP32 and BF16 projections, sparse and dense controls, empty and full masks, ties and overflow. Compute uncaptured FP32 feature means without TF32 for the same rows and chunk shapes. Warm each mode and path twice on block 0. During graph capture verify actual BF16 projection shapes including both extra projections. Remove the hooks before timing. Refuse wrong graph sets, recaptures or eager fallbacks.
2. Before and after timing run all requests and separately replay every physical chunk. Require identical output bytes for each chunk, its slice of the grouped response and a separate eager BF16 model at the same shape. Require identical pre/post evidence. Check action mapping, finite logits and all invalid-action sentinels. Save features, scores, decisions, compact logits, raw output digests and row counts.
3. Recompute decisions independently on the host from the original actor's BF16-run features reduced in FP32. Check the actual mask bits copied inside the graph against those decisions. Require identical masks and FP64 scores within the reduction tolerance in `scripts/width_numerics.py`. Reject exact ties. On each path require at most 2% disagreement with the FP32 decisions and coverage of 20–30% pooled and 15–35% within each generation. Report margins and every disagreement.
4. Skipped outputs must equal Short exactly. Compare Route against Split on selected boards and Concat against Split everywhere. Compute total variation, half the L1 distance, on legal policy softmaxes and separately on WDL softmaxes in FP64. Require mean ≤0.01, nearest-rank 99th percentile ≤0.05 and maximum ≤0.10 for each comparison, head and path. Record maximum logit errors and top-choice changes.
5. At every timed slot boundary verify graph replay counts, chunk splits, completion, fault flags, selected rows, executed rows, live rows and the last live response per slot against the warm reference. No host score reads inside a timed slot. Any violation, incomplete evidence, release failure or exceeded budget makes the attempt **UNREAD**. Preserve the attempt without reading partial ratios.

## Single decision

The [schedule and scoring code](../../scripts/width_panel.py) fixes plan SHA-256 `a635074e586dbca4f004d9ec6be89b4831c0249ce4d027720213e14d180f253b`. Alternate which path runs first by block. Rotate the four-mode order, then append its reverse. Each slot repeats one whole sequence three times. Measure monotonic nanoseconds just before copying the first prepared host slice through the final completion wait. Include input staging, replays, transfers and waits. Exclude preparation, capture, audits and logging. Keep every slot without trimming or adaptive stopping.

Each mode gets 221,184 timed rows. Total work is 192 slots, 884,736 rows, 2,304 calls and 3,168 graph replays. Route bills 55,296 extra collection rows and 55,728 extra node-odds rows. The CPU screen's arithmetic model leaves only 2.38% and 2.36% savings against always-wide before selection and movement. Report actual and spare rows by generation and path.

Within each path and block, sum the two slot durations per mode. Divide Route time by the faster of Split and Concat. Take the worse ratio across paths per block. **Q is the tenth smallest of 12 such ratios.** Use exact fractions. Q ≤ 0.99 gives **FAST_PATH**, meaning at least ten blocks saved at least 1% against both controls on both paths. Otherwise report **NO_SCREEN_PASS**. Report all paired ratios and ranges, Short times, startup, memory and overall resource use. This threshold measures repeatability on a fixed panel. A smaller benefit could go undetected.

The sole deciding command after a complete independent audit is

```bash
"$CPU_PY" -IB "$ROOT/scripts/width_panel.py" score "$OUT/intervals.json"
```

This command checks interval structure and computes the conditional score. A score alone has no standing. Verify raw evidence and the full time envelope, obtain an independent reconstruction and require non-author review of the result.

## Admission and recovery

At most one private attempt after the CPU width verdict and independent audit, VLR and VHD audited outcomes and waiter exits, and VCP audited completion or documented ineligibility. Reserve VCP's window first. Require a clean pinned runtime, explicit permit, clear controls and a fresh ordinary GPU gate. No prequeue, gate overrides or retries. If less than 20 uninterrupted minutes are available before Wednesday 2026-12-16 22:00 EST, leave the job unrun.

The external CPU supervisor owns one child. Its 1,200-second limit includes source checks, gate, setup, capture, timing, validation, sealing, teardown and release. Stop normal work at 1,080 seconds, reserve time for release and stop on either pause marker. Preserve failure logs. A later attempt requires a new registration. Seal the raw panel, journal, supervisor records, runtime and independent verification in a new private inventory with an external digest. No change to live settings, training or search follows directly from this result.
