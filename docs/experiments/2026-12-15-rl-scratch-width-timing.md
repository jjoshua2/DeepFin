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

## Verdict on 2026-12-16

**NO_SCREEN_PASS.** Selective width saved at least 1% against both dense controls on both paths in **0 of 12 blocks**. The rule required 10. The tenth smallest worst ratio was **Q = 227724424/223031657 ≈ 1.02104** against a limit of 0.99. Only the first collection block cleared 1% against both controls on its own. No node-odds block did. The best joint result saved about 0.50%.

The selector used the optional outputs for about 27% of boards, but fixed graph sizes still ran the extra layer on roughly half. This implementation failed the timing screen on these requests. The test cannot separate the cost of routing from the other costs of service. It leaves smaller gains, other shapes, representative search throughput and playing strength open. Keep training and deployment unchanged.

### Paired service times

Each row covers one consecutive half of the indicated generation, with **a** first and **b** second. Each time sums both slots of three passes each. Ratios below one favor Route. Worst takes the largest of the four ratios in the row. Short is descriptive. The [192 original intervals](results/2026-12-16-rl-scratch-width-timing/intervals.json) and [exact paired results](results/2026-12-16-rl-scratch-width-timing/summary.json) retain nanosecond precision.

| Half | Collection Short ms | Route / Split | Route / Concat | Node odds Short ms | Route / Split | Route / Concat | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| 204a | 224.793 | 0.98641 | 0.96102 | 226.978 | 0.97894 | 1.01646 | 1.01646 |
| 204b | 224.066 | 1.00048 | 1.01067 | 221.492 | 1.00712 | 1.01263 | 1.01263 |
| 205a | 225.310 | 0.98638 | 0.99105 | 231.887 | 1.01181 | 1.00712 | 1.01181 |
| 205b | 223.136 | 1.01080 | 1.02104 | 225.238 | 1.00195 | 0.98613 | 1.02104 |
| 206a | 223.934 | 0.99505 | 1.00424 | 230.643 | 0.98581 | 1.03047 | 1.03047 |
| 206b | 225.006 | 0.99095 | 0.99165 | 224.815 | 0.99735 | 1.01604 | 1.01604 |
| 207a | 222.369 | 1.01022 | 1.00800 | 232.887 | 1.00546 | 1.02144 | 1.02144 |
| 207b | 224.165 | 0.98130 | 1.00219 | 224.330 | 0.99247 | 0.99665 | 1.00219 |
| 208a | 226.970 | 0.99202 | 0.97720 | 225.289 | 0.99502 | 0.97996 | 0.99502 |
| 208b | 224.936 | 1.00301 | 0.99213 | 227.510 | 0.99724 | 0.97799 | 1.00301 |
| 209a | 224.393 | 0.98359 | 1.01086 | 224.438 | 0.99916 | 1.01166 | 1.01166 |
| 209b | 219.557 | 0.99443 | 1.01311 | 231.947 | 1.01853 | 1.00904 | 1.01853 |
| Min | 219.557 | 0.98130 | 0.96102 | 221.492 | 0.97894 | 0.97799 | 0.99502 |
| Max | 226.970 | 1.01080 | 1.02104 | 232.887 | 1.01853 | 1.03047 | 1.03047 |

### Routing and capacity

Each path presented the same 18,432 boards. On every timed pass, Route executed the optional computation for the selected rows plus spare rows whose extra outputs it discarded. Each generation contributed 3,072 boards and six timed passes per path. Pooled and per-generation coverage stayed within 20–30% and 15–35%, respectively.

| VH | Collection coverage | Selected / spare per pass | Selected / spare timed | Node odds coverage | Selected / spare per pass | Selected / spare timed |
|---|---:|---:|---:|---:|---:|---:|
| 204 | 25.55% | 785 / 751 | 4,710 / 4,506 | 25.52% | 784 / 764 | 4,704 / 4,584 |
| 205 | 25.78% | 792 / 744 | 4,752 / 4,464 | 25.72% | 790 / 758 | 4,740 / 4,548 |
| 206 | 26.66% | 819 / 717 | 4,914 / 4,302 | 26.66% | 819 / 729 | 4,914 / 4,374 |
| 207 | 26.40% | 811 / 725 | 4,866 / 4,350 | 26.33% | 809 / 739 | 4,854 / 4,434 |
| 208 | 27.99% | 860 / 676 | 5,160 / 4,056 | 27.96% | 859 / 689 | 5,154 / 4,134 |
| 209 | 27.25% | 837 / 699 | 5,022 / 4,194 | 27.25% | 837 / 711 | 5,022 / 4,266 |
| All | 26.61% | 4,904 / 4,312 | 29,424 / 25,872 | 26.57% | 4,898 / 4,390 | 29,388 / 26,340 |

Both FP32 references selected the same 4,910 boards. Relative to the corresponding FP32 decisions, collection changed 32 (0.174%, 13 added and 19 removed) and node odds changed 30 (0.163%, 9 added and 21 removed), below the 2% limit. The two BF16 paths differed on 12 boards. [The disagreement table](results/2026-12-16-rl-scratch-width-timing/disagreements.csv) reports signed margins for the union of 37 rows. Indices start at zero. Positive margin means selected.

On each path, the minimum absolute distance to the cutoff was 2.06547 × 10⁻⁶ for FP32 and 5.13505 × 10⁻⁸ for both the host BF16-feature reference and device score. Every mask bit matched the host decision on the same features. Maximum absolute FP64 score differences were 4.16334 × 10⁻¹⁷ for collection and 3.46945 × 10⁻¹⁷ for node odds. All respected the row bound of 258 times FP64 machine epsilon times the sum of absolute products and absolute intercept. No ties, nonfinite scores or capacity overruns occurred.

### Output checks

Route matched Short byte for byte on skipped rows. Against Split on selected rows, Route had zero mean, 99th percentile and maximum total variation, zero maximum absolute logit error and zero top-choice changes on both heads and paths. The table compares Concat with Split on all 18,432 rows per path. Legal policy and WDL softmaxes used FP64. The corresponding total variation limits were 0.01, 0.05 and 0.10. The 99th percentile used nearest rank. Maximum absolute errors cover the entire head.

| Path | Head | Mean TV | 99th percentile TV | Max TV | Max absolute logit error | Top choices changed |
|---|---|---:|---:|---:|---:|---:|
| Collection | Policy | 0.002540 | 0.008425 | 0.017692 | 0.166058 | 73 |
| Collection | WDL | 0.000605 | 0.002483 | 0.004858 | 0.125000 | 27 |
| Node odds | Policy | 0.002549 | 0.008492 | 0.017692 | 0.166058 | 69 |
| Node odds | WDL | 0.000568 | 0.002413 | 0.007470 | 0.125000 | 28 |

### Execution and verification

The one approved attempt used registration merge `2eeb74c64305eb5129c1c658ab268a0566294f8a`, a GeForce RTX 5090, CUDA 12.8, PyTorch 2.10.0+cu128, Python 3.10.12 and NumPy 2.2.6. The fresh ordinary gate passed. Peak allocated and reserved device memory were 1,473.73 and 5,500 MiB. The supervisor recorded **134.274 seconds** (0.03730 elapsed GPU job hours), within the 1,200-second budget. Startup through the first audit took 66.094 s. The timed phase spanned 23.624 s, including 21.786 s inside service intervals. The study recheck finished 131.319 s after startup, within the 1,080-second limit for normal work. The final interval includes sealing and child exit.

| Admission | Setup and FP32 reference | Warmup and capture | First audit | Timed phase | Second audit | Study recheck | Seal and exit |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5.286 s | 10.152 s | 10.267 s | 40.390 s | 23.624 s | 41.277 s | 0.324 s | 2.955 s |

Each mode served 110,592 rows on each path. Collection used 216 calls and 288 graph replays per mode, node odds 360 calls and 504 replays. Together the four modes timed 884,736 rows, 2,304 calls and 3,168 replays. Route executed 55,296 extra collection rows and 55,728 extra node-odds rows. Each evaluator captured its three or five registered shapes, 32 graphs overall, without recapture or eager fallback. The producer checked BF16 projections, eager and grouped output bytes, completions and fault flags. Pre- and post-audit evidence matched. The registered replay and a separate CPU reader agreed with the deciding command. The independent check reconstructed all 132 physical chunks, routing, numerical limits, counters, slot tails and exact timing contrasts from sealed files. It did not repeat GPU execution.

The private panel inventory SHA-256 is `0516bb03da7e8d93be2a961ea20a782c1b0f1c12b2413602898d7740b038a20f`. The linked summary records the permit, supervisor exit, raw inputs to the score, replay and independent proof identities. For a score-only check, use the original intervals above with the registered scoring command. That calculation alone cannot verify the completion, numerical or resource guards.

The complete private evidence includes the child’s raw panel, the study inputs, both CPU checks, supervisor records and runtime receipts. The archive contains 219 verified files. Its SHA256 is `5aff5de9f4a0deccfdb6cb09b0dc514ffb8bebdc38aea9ec2e3761319e0e4b23`. The separate inventory and verification package `analysis_width_timing_20261216` has SHA256SUMS digest `710ebbe4500b388c52083cbedf3774e6c0742064e37b0809d6751372dbfd7285`.
