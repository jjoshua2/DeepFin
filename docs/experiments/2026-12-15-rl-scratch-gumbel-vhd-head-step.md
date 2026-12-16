# 2026-12-15 · VHD · Increasing the WDL head step at equal elapsed collection and training time

[Scheduling amendment](2026-12-15-rl-scratch-handoff-spacing.md) for clean handoffs after the coordinator's boundary stop. Decisions and producer pins stay unchanged.

**Registration #1982. [Verdict on 2026-12-16](#verdict-on-2026-12-16) · NOT RESOLVED. Continue Q247.** Bank `rl-scratch-gumbel-20261206`, new evidence directory `run_VHDnext`. The record, the calibrated Stockfish ladder and the exact apparatus must be merged on main before launch. [Source and CPU checks](source/2026-12-15-rl-scratch-gumbel-vhd-head-step/README.md).

## Question

Does increasing only the WDL head step multiplier from 0.25 to 0.5 improve the playing strength of the line that [VLR](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md) selects? The head may adapt too slowly now that self-play and the global learning rate have changed. An alternative explanation is that a small head step still prevents unstable value predictions. Increasing it could hurt even if held-out value loss falls.

[Arm V](2026-12-07-rl-scratch-gumbel-value-head-arm-v.md) changed the multiplier and the loss weight together. The [generation 15 screens](2026-12-08-rl-scratch-gumbel-generation-15-screens.md) left the isolated head effect unresolved on a collapsing line. A new single-phase fit screen would not answer the question about a continuing mature line. The CPU check instead tests whether the intervention takes effect after a real optimizer restore.

## Decision

M continues the newest VLR-selected model in its existing directory. T forks its entire continuation state and changes only `--value-head-lr-mult` to 0.5. Compare the last four averages of T through its equal-time generation K with the last four averages of M. The only deciding yardstick is the paired difference in Elo through the common Stockfish opponent, T minus M, at 100 and 256 simulations as co-primary depths. The driver runs this command in the bank with the Python executable set to CPython 3.10. The final argument is the bank path.

```sh
python -IB va_vhd_rule.py rule run_VHDnext .
```

Both depths must be readable. HELPS requires both 95% lower limits strictly above zero. HARM requires either upper limit strictly below zero. Every other readable result is NOT RESOLVED. The anchor rule marks a line in a block as saturated if its score is strictly below 0.10 or strictly above 0.90, or its Elo standard error is unavailable. A missing depth, saturated block, or pooled score outside [0.25, 0.75] for either line at either depth is UNREAD. Missing or invalid evidence prevents a decision. Only HELPS moves the main line to T at B+K. Otherwise the completed valid M line stays at B+N. There is no noninferiority adoption. A stopped or invalid M has no successor from this comparison. No partial pools, retries to change a result, or early decisions on strength.

## One change and how to check it

The initial decision is mechanical. Check VLR's completion in the log, VGR ancestry and both raw and averaged VLR starting hashes against their original train manifest, rederive VLR's rung choice and full rule with the original VLR ladder, then verify the named model and its EMA and raw checkpoint by SHA256. Start only if the selected generation B is newest and the new fork does not exist. Use CPython 3.10 for exact comparison with the predecessor's serialized decision. Keep exact equality. Later Python versions can produce slightly different floating-point results. Freeze the parent configuration, manifests, checkpoint and replay hashes, rungs, decision and time budget in `start.json`. Recompute those values on resume and before the final decision.

- VLR's sealed start is VH187. The parent directory is `run_VH` for M at 0.0005, `run_VLRH` at 0.001 or `run_VLRQ` at 0.00025. The eight-block VH family therefore applies and B is 223. The harness also tests the unused twelve-block G branch. B is VLR's terminal generation. T always uses `run_VHDT`. Its fork copies generation B whole, earlier manifests, logs, metadata and EMA state, the pinned configuration and the probe. Verify whole outputs against their seals, retained shard metadata against the source and the historical pins. Resolve inherited references including the original VH or G directory when H or Q won. Reject links in the fork, including inside B. Verify the latest replay collection at B and at the selected continuation. Require the exact starts and games files and each row shard and its metadata, with the paths and SHA256 digests in the collection manifest. The shard digest covers relative filenames and file hashes in sorted order. Keep this collection with its checkpoint, trainer state and EMA.
- Continue flat NAdamW at the selected scalar rate with unchanged moments, group layout and scheduler. Keep `--w-wdl 0.25`, EMA 0.996, two-generation exact-once replay, batch 512, snapshot at 125, 3,840 games, six processes, concurrency 128, Gumbel 100 simulations with 0.25 full share and 16 otherwise, and the registered resignation settings. No loop matches. Both use the same opening stream and seeds. Their self-play data can diverge.
- Use loop pin `4acb64300261f975c75b44ca8926d9194c442d0e`. At that pin `scripts/simple_rl_loop.py` lines 246, 652–689 and 1032–1037 carry the flag and record the one T change. In `chess_anti_engine/simple_rl/learn.py` lines 1734–1758 restore the optimizer. Lines 1219–1241, 1264–1306 and 2343 implement and measure the post-step interpolation of the six WDL tensors. It scales the full computed update, including decoupled weight decay. Later gradients and moments can diverge.
- Each generation must pass VLR's continuation checks adapted to its parent and multiplier. Require clean pinned collect and train, identical collect settings, expected architecture and unique parameter count, 3,840 games and full-only 100-simulation policy rows, stored share in [0.235, 0.265], exact replay generation keys g−1 and g and their manifest hashes, one draw per window row, EMA carried from the preceding seal, raw model and trainer restored, collect using the preceding average, uninterrupted trainer steps and no optimizer hyperparameter reapplication. Require both optimizer groups at the chosen rate and head peak and final rates at that rate times the multiplier. The live hook must scale all 1,081,987 WDL parameters on every update. Require the aggregate applied/computed norm ratio to match the registered multiplier within 0.0001 and the two norms to reproduce the recorded ratio. T must have exactly the extra head change. Compare all train settings with B.
- Check resignation records against the actual game outcomes and game digest. Keep the inherited trigger, played-out and game-share guards. Count a played-through trigger as wrong if its side did not lose, including an unresolved game. On each line pool its new generations through every boundary. Stop the line when the Wilson 95% lower bound on wrong / played out exceeds 0.025 (z = 1.96). M stops the comparison. A stopped T reads STOPPED (false resign), even if it would otherwise have been the surplus generation. Complete M without evaluation in that case.

## Time and scheduling

Freeze N on the first start before training. Count from the start of the parent check to the earlier of 20 wall hours or **Wednesday 2026-12-16 22:00 EST**. The selector uses whole Unix seconds. Use 24 M generations with at least 14.5 hours on eight blocks or 15.5 on twelve. Otherwise use 16 with at least 12 or 13 hours respectively. With less time, refuse. No shortening a live experiment. Reserve 30 minutes before preparing the fork, 20 before starting a generation and ten before a cell. Require strictly more than each reserve. After readiness and immediately before preparing the fork, check STOP_ALL, exact disk and RAM floors and the 30-minute reserve again. Check again after every outer GPU wait, including retries. Check the generation reserve at the start stamp and again when reconstructing the timeline. The boundary checks cannot guarantee a wall cutoff if a stage stalls. Do not interrupt in-flight writes. Stop before another stage when time expires. An incomplete comparison is UNREAD. The 22:00 cutoff leaves an hour for final checks and hand-back. A driver invoked after the absolute cutoff exits 14 before readiness. Gates can still wait up to ten minutes and the waiter can sleep for ten minutes following a retryable failure.

A prior estimate from [VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md) is about 8–9 minutes per generation including checks. Two lines of 24 take roughly 6.5–7.5 hours, two of 16 roughly 4.3–5 hours. At 2.5–3.5 minutes per cell the 64 deciding and 8–32 pilot cells take about 3–5.6 hours. Allow further time for ancestry, gates, preparation and readout. Opponent speed, host load and gate delays remain uncertain. At first start reserve 12 GiB plus 24 GiB for the VH-family copy or 12 for G, plus 0.65 or 0.85 GiB per remaining generation to the caps. At N=24 that is 71.1 or 69.9 GiB. Require at least 10 GiB free and 20 GiB available RAM before each new stage and again after the outer gate on each attempt. A disk refusal exits 9 and a RAM refusal exits 3.

Each launch writes paired, timestamped monotonic start and exit records to its line's `timeline.txt`. Sum the elapsed times of all attempts through the successful collect and train, including failed work and the process's own startup and gate. The outer idle-gate waits, gaps between attempts, copy, validation and evaluation do not count. The measure approximates elapsed GPU reservation time. It cannot measure device utilization. Start the open line with lower cumulative elapsed time, ties M. M closes at N. Stop T when M is complete and cumulative T reaches M or T reaches 5N/4. Reconstruct the entire order from the timelines, sealed generations and safety stops. Reject unmatched or overlapping intervals and inconsistent accounting.

Seal `k.json` with the nearest T prefix to M's final time, ties earlier. At most one generation can lie beyond K. Keep that surplus checkpoint on disk. Exclude it from the pools and the continuation decision. Never silently substitute B+K+1 for B+K. If T hits the cap short, K < 4, or the selected time gap exceeds 5% of M, read UNREAD and use no match budget. Re-derive K before evaluation and decision.

## Matches and uncertainty

Use match pin `e1ee5c606cdf0953c6f98df6bacffb73f88f768f`, the same two Syzygy sets for both players, cold Stockfish dev-20260420-ed651aab, one thread, Hash 16, eight processes and the [new ladder](2026-12-14-stockfish-ladder-spacing-above-e2500.md) order. Keep VLR's sealed ladder3 opening file, main seed 2026120814, threefold and 600-ply cap. Check binary, opening, search, model and settings identities. Verify colour halves and actual opening histories per row, reconstructed scores, summaries and requested nodes. Require exactly one positive integer node report per opponent turn, inferred from the root side, opening length, engine colour and post-opening plies. A game with zero opponent turns must have zero reports. Require a nonempty cell pool with median within 10% of the request. Accept only rules, syzygy or max_plies terminations. Check played moves against the ply count, with a 600-ply maximum and exactly 600 on a cap termination. An unresolved max-plies game contributes a draw under the anchor rule. The engine summary itself excludes unresolved games. Seal each validated cell's settings, games and summary digests in its DONE marker.

Use VLR's order through e2500, then n512, n768, n1024, n1536, n2048, n3072 and n4096. These upper rungs use full strength with the indicated number of nodes. The calibration against Stockfish does not determine a network's rating. At each depth use the new ladder's start_rung on the previous rung. Retain e1600 through e2500, map e2650, e2800, e2950 and e3100 to e2500, and refuse unknown names. Use both final nets on pilot chunks 18 and 19, each 100 opening pairs, never reused for deciding. Walk stronger if the equally pooled net score exceeds 0.5 and weaker if below. Stop on equality, a revisit, the ladder end or four tested rungs per depth. Pick the closest visited score to 0.5, rounding distance to nine places and breaking ties stronger. Report an unbracketed pilot. The deciding score band remains binding. Seal `rungs.json` before any deciding game and rederive it at readout.

The four successive nets of each line play chunks (0,1,8,9), (2,3,10,11), (4,5,12,13), (6,7,14,15), respectively, at both depths. This gives 400 paired openings per block and 1,600 per depth through a shared opponent. In each block transform each score p to 400 log10(p/(1−p)), then subtract M from T. Compute a delta-method SE on the paired per-opening influences, retaining colour pairing. Pool the four differences equally. The SE is the square root of the sum of squared block SEs divided by four. Limits use ±1.96 SE. The paired depth mean, split halves and between-block spread are descriptive. The intervals condition on one training trajectory and this ladder.

## Reporting and recovery

Use `mechanism.json` to compare the first three and final four generations of each line. Report learning rates, computed and applied head norms, updates, replay rows, EMA carry, held-out value NLL and policy CE, games, rows and post-book plies, resignation outcomes, pilot and deciding costs, the timing gap at K and any surplus. Held-out rows change with self-play. These are mechanism readings. Recompute all verdict numbers from raw cells and publish a separate, sealed analysis.

Only the registered waiter may repeat a driver attempt. Within an attempt the generation launcher and match driver can retry gate exit 8, with the same GPU and resource checks. Retain the original pins and GPU gates. Exit 1, 3 or 8 is retryable. An invalid generation, safety stop, failed seal, time limit, incompatible parent, partial fork or disk refusal requires inspection. Use STOP_ALL only between attempts. It cannot pause a running collection. For a stop between collection and training use the line’s loop/STOP marker. A loop/PAUSE can hold active workers, and that time counts. After a stop, verify the driver log and sealed output before inferring completion. Preserve logs, timeline, raw weights, optimizer, RNG, sampler, scheduler, EMA, replay and snapshots together. Never overwrite installed files. Preserve a partial fork under a distinct name after inspection. Resume the same line at its first unsealed phase using the loop's normal verification. A missing time interval prevents automatic recovery. Keep incomplete cell attempts separately. A complete cell with a summary but no marker is checked and sealed without replay. Recheck every deciding and pilot cell and the selected continuation files before reading the decision.

## Verification before registration

The real VGR decision reproduced exactly with CPython 3.10.12, and its digest matched VLR's start. CPython 3.13.15 changed 30 numeric fields by at most 2.85 × 10⁻¹⁴. The CPU fixtures exercised a synthetic H winner on VH and a synthetic Q winner on G. Each passed 129 checks including every predecessor rung and independent recomputation of the paired gaps and standard errors, plus 36 resource, reserve and stop checks. The preparation tests include a simulated delay at the deadline. Each panel also tests the driver entry guard one second before, at and after the absolute cutoff, plus a malformed clock reading. The real loop parser accepted all 80 captured attempts with only the scratch path prefix normalized. Per panel the harness caught four altered flag sets and the parser accepted 18 reconstructed combinations of initializer, scalar rate and launch state.

Eight authentic continuation generations, two replay collections and separate VGR pilot and deciding cells passed the consumer checks. All 37 ladder probes passed. The full successor validator accepted a synthetic 200-game cell on each upper rung and rejected all 21 altered cells. The proposed upper order and eight fitted rating and interval triples matched the separate CPU calibration. Twelve throwaway CPU updates from restored optimizer states realized the intended multipliers within 0.00000008. These checks establish neither expected strength nor throughput. These CPU tests used the final driver and checker built with registration #1982 and the calibrated ladder from #1981. The driver entry guard also refused the cutoff, a later retry and an unreadable clock. Recheck the actual VLR decision at its seal.

### Sealed inputs

Use the [installer digests](source/2026-12-15-rl-scratch-gumbel-vhd-head-step/staged.sha256.txt) to verify the five VHD files and the calibrated ladder from #1981. The [verification log](source/2026-12-15-rl-scratch-gumbel-vhd-head-step/evidence.txt) records the synthetic controls and frozen-data checks.

## Verdict on 2026-12-16

**NOT RESOLVED. Continue Q247 at 0.00025 with the WDL head multiplier at 0.25.** Doubling the head step produced small positive estimates at both depths. Both intervals include zero. The registered rule requires both lower bounds to be positive to change the recipe. Neither depth establishes harm.

### Playing strength

M denotes the continuation of Q223. T shares that parent and doubles only the WDL step multiplier. The pilot and decision used different openings. Both pilots bracketed 50%. The 100-simulation pilot visited e2200 (54.94%) and e2350 (49.56%). The 256-simulation pilot visited e2500 (63.44%), n512 (59.25%) and n768 (42.69%). The last two use full-strength Stockfish at the indicated node limits.

| Simulations | Rung | M W/D/L | T W/D/L | M / T score | T − M Elo | Paired SE | 95% interval |
|---|---|---|---|---|---:|---:|---|
| 100 | e2350 | 1362/256/1582 | 1420/212/1568 | 46.56% / 47.69% | +7.85 | 8.25 | −8.32 to +24.02 |
| 256 | n768 | 1221/271/1708 | 1281/252/1667 | 42.39% / 43.97% | +11.38 | 8.01 | −4.31 to +27.08 |

The 12,800 deciding games covered generations 244–247 on both lines, 400 opening pairs per block and 1,600 pairs per line at each depth. The paired depth mean was +9.62 Elo (−1.54 to +20.77). Each block had its own pair set. At 256 simulations the first block favored M, while the next three favored T. The 100-simulation split also changed sign. These diagnostics illustrate the uncertainty in one training trajectory.

| Simulations | T − M by successive block (Elo) | Between-block SD | First / second opening half (Elo) |
|---|---|---:|---|
| 100 | +7.41, 0.00, +17.46, +6.53 | 7.21 | +20.28 / −4.55 |
| 256 | −29.82, +26.78, +11.46, +37.12 | 29.42 | +10.72 / +11.93 |

### Mechanism and cost

The initial self-play game files matched byte for byte. Both trainers resumed at step 62,687 with 41,600 EMA updates, the same learning rate in both groups and no optimizer hyperparameter reapplication. The applied-to-computed step ratios averaged 0.250000 and 0.500000. The effective WDL rates were 0.0000625 and 0.000125. Computed step norms were similar. The larger multiplier moved the intended tensors. The change in strength remains uncertain.

| Line and generations | Updates | Replay rows | EMA count at end | Mean computed / applied norm | Held-out WDL NLL before → after | Policy CE before → after | Mean plies after book |
|---|---:|---:|---:|---|---|---|---:|
| M 224–226 | 783 | 399,926 | 42,383 | 1.00961 / 0.25240 | 0.77627 → 0.77996 | 1.36160 → 1.36533 | 74.00 |
| M 244–247 | 1,027 | 525,245 | 47,861 | 1.00185 / 0.25046 | 0.75030 → 0.75299 | 1.32906 → 1.32350 | 72.49 |
| T 224–226 | 786 | 401,258 | 42,386 | 1.00781 / 0.50391 | 0.77123 → 0.76876 | 1.35431 → 1.35108 | 74.11 |
| T 244–247 | 1,047 | 534,631 | 47,889 | 1.00793 / 0.50396 | 0.76861 → 0.76612 | 1.33570 → 1.32820 | 74.12 |

These are unweighted means across generations for losses, norms and game length. The counts are sums except the ending EMA count. Replay windows overlap. Across the last four phases, mean WDL loss rose on M and fell on T. The positions held out change with each line's self-play, so these changes cannot identify a causal strength mechanism.

| Line | Games | Stored rows | Updates | Replay draws | Triggered / resigned | Wrong / played out | Wilson 95% limits |
|---|---:|---:|---:|---:|---|---|---|
| M | 92,160 | 1,683,814 | 6,261 | 3,200,152 | 64,672 / 58,072 | 72 / 6,600 | 0.867% to 1.372% |
| T | 92,160 | 1,690,249 | 6,289 | 3,212,386 | 64,341 / 57,813 | 70 / 6,528 | 0.850% to 1.353% |

No cumulative prefix hit the safety stop. N = K = 24 with no surplus. T took 82.80 seconds longer (+0.798%). The 48 successful generation jobs took 2.8806 h on M and 2.9036 h on T. The 20 pilot cells (4,000 games) took 0.6103 engine hours, the 64 deciding cells 1.8395. **8.2340 GPU job hours** by those clocks, including zero failed attempts. Counting full match dispatch intervals gives 8.4634 h. Driver wall time was 8.6961 h. The 48 training and 84 match admissions had no refusals. The 83 intervals between match completion and next dispatch totaled 266 seconds, median 3 seconds. These elapsed clocks include host work and do not measure kernel occupancy.

### Evidence and verification

A separate implementation reproduced the time match, pilot, paired contrasts, safety prefixes, head steps, EMA and continuation from the sealed inputs. Independent board replay checked all 16,800 games, 1,699,286 played plies and the starting histories. There were 850,132 positive Stockfish turn reports and no unresolved caps. Material qualified 6,194 endings for tablebase adjudication. The independent replay did not reprobe tablebase results.

- The bank contains `run_VHDnext` and `analysis_vhd_verdict_20261216`. The original rule SHA256 is `7de9023030147ecf6912377e63b73254a53698f60218ac39bc63a087d68d0d58`. The independent SHA256SUMS digest is `2e70cf33968b8b36990033ef15c74691024d92ab0c4faf08ab73e748b542ad88`.
- The separate admission audit `analysis_vhd_admission_20261216` has SHA256SUMS digest `02fabe4bcc4e424fbf4c6c60e90f20f945a8417ab49e3a9701b498d4fb8fa4bc`. The non-author recount `proof-vhd` has digest `56f446ef3a9d8db99f37c0c5d0342a4f76e75e3af8df0495b96b6ed3c37d6b0c`.
- [Decision and continuation identities](results/2026-12-16-rl-scratch-vhd/Result.json), [generations](results/2026-12-16-rl-scratch-vhd/Generations.json), [cells](results/2026-12-16-rl-scratch-vhd/Cells.json) and [independent reader](results/2026-12-16-rl-scratch-vhd/readout.py.txt) reproduce the compact evidence. Restore the reader outside the bank. Supply the six-file staged manifest with SHA256 `e8a8ee3339f933889b2598c97084723f1c1dec3dde8d3b3442a27d0dfcee1c2c` and use isolated CPython 3.10. Set `CPU_PAIR` to two available core numbers separated by a comma. The portable reader checks the frozen tablebase pair by digest. Its script bytes differ from the archived reader. Compare the three linked JSON files byte for byte.

```sh
nice -n 19 taskset -c "$CPU_PAIR" "$SEAL_PY" -IB readout.py "$BANK" "$NEW_OUT" --manifest "$REGISTERED_SHA256"
(cd "$NEW_OUT" && sha256sum -c SHA256SUMS)
```
