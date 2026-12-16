# Cumulative progress from VH187 through the VHD control (VCP)

**Registration #1987. Completed on 2026-12-16.** Measurement only. This comparison changes no model, training decision, recipe or successor.

## Question

Did the eight-block line improve over the full 52 or 60 generations after VH187? Hold the starting EMA fixed and use the four final control averages after the [learning-rate study](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md) and [head-step study](2026-12-15-rl-scratch-gumbel-vhd-head-step.md). Measure VHD M even if T wins. The hypothesis is that M improved at **both 100 and 256 simulations**. Reuse all comparable games. Play only missing baseline cells if the complete panel fits.

The single deciding command uses isolated CPython 3.10 after the production driver has sealed the observations and result. It independently re-enters the same decision function, rechecks raw cells and requires agreement with the seal. The final argument is the bank.

```sh
python -IB va_vcp_rule.py rule run_VCPnext .
```

Use the [apparatus and rebuild instructions](source/2026-12-15-rl-scratch-gumbel-vcp-cumulative-progress/README.md). The program re-derives the [VHD](2026-12-15-rl-scratch-gumbel-vhd-head-step.md) and VLR decisions with their original code and ladder orders, including VHD's parent, time horizon, eligibility, safety and mechanism checks. VGR's rule and VH187 ancestry must agree with its [frozen analysis](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md). Require all three independent audit manifests, verified VHD status, VLR pass with no missing cells, and VHD K state READ with all 64 deciding cells. Stop without a strength finding if the required panel was never played. A score-band failure specific to T leaves this question eligible.

## What counts

VLR starts at VH187. Use whichever terminal branch VLR selected. Report the actual choice, parent hashes and scalar rate. H and Q must satisfy VLR's two-depth HELPS rule. If both qualify choose the larger paired mean rounded to nine decimals. A tie or neither qualifying retains M.

| VLR selection | Parent | Rate | Continuing directory |
|---|---|---:|---|
| M | VH223 | 0.0005 | run_VH |
| H | H223 | 0.001 | run_VLRH |
| Q | Q223 | 0.00025 | run_VLRQ |

VHD M continues the chosen line with the original 0.25 head multiplier. Take its sealed horizon N from the start record. At N = 16 use M236–239. At N = 24 use M244–247. Always use the M cell labels. Neither T, its equal-time prefix nor an extra T generation enters. The mean distance from the baseline is 50.5 or 58.5 generations. This measures the realized path through learning-rate selection, even if the new main line after VHD is T.

At each depth take VHD's sealed rung from its own pilot. Never reuse pilot openings. For block j = 0 through 3 use the corresponding increasing M generation and the same VH187 on Ladder 3 chunks (0,1,8,9), (2,3,10,11), (4,5,12,13), (6,7,14,15) respectively. Each chunk c is 100 pairs starting at index 100c and contains both colors. Require all 1,600 pairs for each side per depth. Keep VHD's 32 M cells. For VH187 apply the following rule separately at each depth.

| VHD rung | VGR | VLR | New |
|---|---:|---:|---:|
| Same as VGR and VLR | 4 | 12 | 0 |
| Same as VLR alone | 0 | 16 | 0 |
| Same as VGR alone | 4 | 0 | 12 |
| Neither | 0 | 0 | 16 |

VGR supplies only chunks 6, 7, 14 and 15 at e2200 for 100 or e2500 for 256. VLR may already have counted these same games. Count them once. An upper e-rung mapped to e2500 for pilot initialization remains a different opponent. Every [new node rung](2026-12-14-stockfish-ladder-spacing-above-e2500.md) needs 16 baseline cells at that depth. No interpolation, changed rungs, substitute opponents, repeated successful cells or replacement of lost historical data.

Also report **selected VLR late minus VHD M late** only if both depths have identical VLR and VHD rungs and eligible pools. Match generations 220–223 on the selected branch to the four corresponding VHD M blocks. Positive favors the earlier pool. This diagnostic costs no new games and has no deciding threshold.

## Estimator and interpretation

The primary signed difference is **VHD M late minus VH187**. In each 400-pair block let x be one opening's mean engine score over both colors. Score an unresolved 600-ply cap as a draw. Let p be the mean of x and f(p) = 400 log10(p/(1−p)). Subtract the two block Elo estimates. Compute the standard error as the sample SD across the 400 paired differences of f′(p)(x−p) divided by 20. Average the four block gaps equally. Use sqrt(sum of squared block standard errors)/4 and limits of ±1.96 standard errors. No independent-arm fallback, pooling across opponents or combined-depth override.

Apply VI's main-line rule once. Invalid evidence prevents a decision. An incomplete panel, a block with either score below 0.10 or above 0.90 or lacking an Elo standard error, or a depth with either full pool outside [0.25, 0.75] is UNREAD. Otherwise use this order.

1. **CONTINUED IMPROVEMENT** if both lower limits exceed zero.
2. **PLATEAU** if both upper limits are strictly below +20 Elo. This excludes a +20 gain over the measured horizon at each depth. It includes declines and cannot establish stationarity.
3. **NOT RESOLVED** otherwise.

The [VGR planning simulation](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md#power-simulated-with-the-rule-as-computed-power_simpy) used this four-versus-one structure. Paired-only standard errors of 8.55 and 8.83 imply half-widths near 17 Elo. Independent snapshot SD of 10 per net adds about 11.2 Elo spread outside those intervals. Across the two simulated correlations, improvement at both depths was declared 1.3–4.9%, 9.7–18.4%, 34.2–44.4%, 67.3–72.9% and 95.3–95.7% of the time for equal true gains of 0, +10, +20, +30 and +45. These are planning analogues. They omit selection, changing opponents and adjacent EMA correlation.

Fixing VHD M regardless of the head result avoids selecting it for a favorable T comparison. VGR retained VH187, VLR selected a rate on these openings, and VHD's disjoint pilot used both M and T to choose the opponent. Selection noise could persist into the primary and inflate the earlier-minus-later diagnostic. The intervals describe opening variation for this trajectory and these opponents. Reused openings, correlated snapshots, time-separated matches, a single starting checkpoint and randomized handicapped moves limit generalization. No causal recipe conclusion, slope estimate or independent replication follows.

## Checks and budget

Use the same arena producer at `e1ee5c606cdf0953c6f98df6bacffb73f88f768f` and the same model, search, book, Stockfish and tablebase verification as VHD. The VH187 train manifest SHA256 is `3b445bc9b2aa37faa35b15264f6e4c4ea100e703a195d4ca2e4078973e0e9568` and its averaged model SHA256 is `7759906aadb0e5bc6cf56aaeda21c48d5218988ee93c537710d6df589192aa60`. Recheck every role by identity and digest. VGR and VLR have empty completion markers. Check the original markers and prior independent input inventories, then validate byte-identical scratch copies of settings, games and summary under VHD's stricter checks. VHD and fresh cells require digest markers. Match recorded settings exactly across corresponding cells except separately verified label, checkpoint, digest and timestamp. Check both colors, opening identities and histories, outcomes, terminations, node reports per turn, median node count within 10%, game counts and summaries. Preserve unresolved counts separately. The producer excludes unresolved games from its own summary score.

No advance queue. Require registration on main and separate successful parent audits, then a new immutable authorization with the reviewed audit manifest digests and the actual exited VHD waiter PID. For any supplemental driver used by VLR or VHD, separately verify its registration, exact files, authorization, waiter and clocks before issuing this authorization. The original VHD package remains required and VCP retains its own gate cadence. A plan check reports the count. With no new cells use the CPU-only path. Otherwise admit the full roster or stop. A known inherited band or saturation failure prevents spending. A fresh partial panel never decides whether to continue.

Freeze missing cells in block, listed chunk, then 100-before-256 order. At most 32 new cells or 6,400 games. For each depth take the 15th smallest of the 16 VHD M deciding times, measured in seconds from the preceding completed cell's done stamp through this M done stamp, including outer waits. Require timezone-aware stamps in nondecreasing order through the VHD log. Every cell must finish strictly after its own unique start, and the preceding completion must exist before deriving an M duration. Reject ambiguous or reversed intervals before computing percentiles. Multiply by 1.25, round up and floor the per-cell budgets at 240 and 360 seconds respectively. At admission require strictly more than 1,800 seconds plus all missing cell budgets until **2026-12-16 22:00 EST**. The minimum entry window for 32 cells is 190 minutes. For zero cells retain ten minutes. Elapsed stalls can consume the allowance.

Before each fresh attempt require strictly more than 600 seconds plus all remaining budgets including the current cell. Recheck after readiness and every gate, including retries, and immediately before launch. Keep VHD's three consecutive passing samples spaced by 20-second sleeps and the producer gate. Each outer poll loop allows at most thirty sleeps (600 seconds). Query and check time is additional. Repeated gate calls and waiter retries can take longer. The wall-clock reserve applies throughout. Require at least 12 GiB free disk at fresh admission and 10 GiB free disk and 20 GiB available RAM at each attempt. Honor STOP_ALL. Never interrupt an in-flight write. Complete only the already running cell if it overruns.

Only the registered waiter may retry driver exits 1, 3 or 8. Within an attempt a gate refusal may retry up to 20 times under the same safeguards. Use the registered waiter's exact shell, source digest, bank working directory and arguments. Retain failed attempts separately. Require integer wall seconds and strictly increasing integer monotonic nanoseconds. In each journal wall time cannot go backwards. Every interval's elapsed times must agree to strictly less than two seconds.

Record each admitted cell attempt in `jobs.jsonl` from before per-cell readiness through the outer gate, model checks, producer, and validation of a successful cell before its marker. Include every retry and closed failure, even a gate refusal with no producer. Record producer launch attempts separately in `attempts.jsonl`. Require each producer interval to fit within its own job on both clocks with matching label and return code. A job without a producer must have failed. Reject unmatched, unclosed or overlapping intervals. Seal both journal digests at readout.

Report **new_job_hours** as the sum of all enclosing monotonic job intervals. Report producer_attempt_hours as the nested total, guard_and_check_hours as the difference and failed_job_hours as the failed subset of the enclosing total. These measures overlap. Exclude one-time admission and parent checks, between-attempt gaps, waiter sleeps and the final re-audit from job hours. Report these separately from logs and elapsed stamps. All job counters are zero for full reuse. These intervals measure reserved job time, with no inference about active GPU cycles.

A terminal rule is read-only. Re-derive all cells, chronology and the decision and require equality with the existing seal. In its absence, require every previously sealed cell in order. Only the next job can have an unsealed directory. Allow an interruption before the start stamp with just an empty directory or empty log. Preserve an incomplete attempt only after a recorded failed exit. Recover a complete summary only after its successful exit, without replay. A later unmarked directory blocks launching earlier jobs. An unclosed interval, mismatched digest, missing historical cell, unexpected order or stale output halts automatic recovery. Re-derive and seal all source identities, attempt timings and the full decision. Report new job hours including failed attempts, waits and any overrun separately from the inherited parent costs. Preserve game counts, split halves and block spread. Require a separate sealed raw recount and independent review before publication. Report any refusal or incomplete panel with its reason.

## Verdict on 2026-12-16

**CONTINUED IMPROVEMENT.** Q244–247 gained **57.05 Elo at 100 simulations** and **77.30 Elo at 256** over VH187. Both paired lower bounds exceed zero. The comparison leaves the main line at Q247. It measures the combined progress along this path and cannot apportion it between more training and the lower learning rate.

### What changed

VLR selected Q223 at 0.00025. VHD M continued this eight-block line for 24 generations with the original 0.25 WDL head multiplier. The last four averaged nets are 57–60 generations from VH187, mean 58.5. The endpoint is the prespecified control. The [VHD decision](2026-12-15-rl-scratch-gumbel-vhd-head-step.md#verdict-on-2026-12-16) independently retained that same line. [Parent checkpoint, average and averaging-state hashes](results/2026-12-16-rl-scratch-vcp/Result.json) bind the fork to Q223.

Neither earlier baseline used these rungs. All 6,400 VH187 games were new. All 6,400 matching M games came from the VHD decision. At each depth 1,600 opening pairs per side contributed, with no unresolved games. Every block and pool passed the score checks. The optional VLR late versus VHD late comparison was ineligible because the rungs differed.

| Sims | Opponent | VH187 W/D/L | M W/D/L | VH187 → M score | Paired SE | M − VH187 Elo and 95% interval |
|---|---|---|---|---|---:|---|
| 100 | e2350 | 1117/234/1849 | 1362/256/1582 | 38.56% → 46.56% | 8.58 | +57.05 [+40.24, +73.86] |
| 256 | n768 | 914/222/2064 | 1221/271/1708 | 32.03% → 42.39% | 8.53 | +77.30 [+60.58, +94.02] |

| Sims | G244, G245, G246, G247 gaps in Elo | Block SD | Opening indices 0–799 | Opening indices 800–1599 |
|---|---|---:|---|---|
| 100 | +74.51, +60.61, +40.49, +52.60 | 14.28 | +45.49 [+21.29, +69.69] | +68.62 [+45.24, +91.99] |
| 256 | +107.72, +45.76, +93.46, +62.25 | 28.33 | +94.73 [+70.79, +118.68] | +60.58 [+37.15, +84.01] |

Gains appeared with both colors. At 100 simulations the White score went from 44.88% to 50.50% and Black from 32.25% to 42.63%. At 256 they went from 38.00% to 48.06% and 26.06% to 36.72%. All n768 cells reported a median of 768 nodes. Block sizes, depths and opponents were fixed within each contrast. The variation across blocks includes different openings. The confidence intervals cover opening variation conditional on this trajectory. Prior rate selection, correlated averages, time-separated matches and a single starting net limit generalization.

### Time and verification

The new jobs took 1.390492 h, including 1.027527 h in producers and 0.362965 h in readiness, gates and other checks. All 32 succeeded on the first attempt. There were zero failed hours, retry sleeps or overruns. The launch loop took 5,086 s (1.413 h). Admission took 40 s, the jobs spanned 5,007 s including 2 whole seconds outside attempts, and final verification took 39 s. Another 305 s elapsed between VHD completion and loop start. No inherited cell time is charged again. The separate [VGR](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md), [VLR](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md) and VHD records cover their own clocks. These are elapsed intervals including host work. GPU kernel time is unknown.

The registered command reproduced the unchanged rule seal `12bdfdc350b4b62cca86432105fca9e6910867ce03670a8277b0956944206ec3`. Two independent implementations agreed on the contrasts, controls, counts, limits and clocks. Separate board replay checked all new games, 638,545 played plies and 2,193 Syzygy endings with WDL and DTZ probes. It checked the recorded outcomes without rerunning the engines.

- The raw audit `analysis_vcp_verdict_20261216` has SHA256SUMS digest `8eff354e06eff61c1099dea9d8b76e24f55136dc975506570e11a4976372e486`. The independent archive `analysis_vcp_independent_20261216` has digest `439bb4cec5ae716e36a2f922be1fb07e43b4c4fcebacb338825bbbcabb570ad0`.
- To check the public arithmetic, save [cell totals](results/2026-12-16-rl-scratch-vcp/Cells.json), [paired scores](results/2026-12-16-rl-scratch-vcp/Pairs.json), [result](results/2026-12-16-rl-scratch-vcp/Result.json) and [reader](results/2026-12-16-rl-scratch-vcp/recount.py.txt) together. Run `python3.10 -IB recount.py.txt` in that directory. B denotes VH187 and M denotes the late controls. Each array is ordered by opening index. This check starts from recorded scores and totals. The complete audit additionally verifies raw games, predecessor seals and admission records.
