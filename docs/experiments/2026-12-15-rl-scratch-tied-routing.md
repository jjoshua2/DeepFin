# 2026-12-15 · Can the first six blocks tell when four more will help?

**[BELOW_SCREEN_SIZE](#verdict-on-2026-12-15).** Routing 25.3% of positions through the repeat gave a measured gain of −0.000102 nat per board over count-matched random selection. The upper confidence limit was +0.000161 nat per board, below the +0.002 required to nominate timing.

## Preregistration

The hypothesis is that a linear function of the board's intermediate tokens can identify boards where repeating the middle four blocks reduces prediction loss. The test compares this rule with uniform random assignment of exactly the same number of extra passes in each generation. A positive result would justify measuring routing cost. This experiment makes no strength, production or GPU scheduling decision.

[Growing from eight to twelve blocks](2026-12-13-rl-scratch-gumbel-vgr-depth-growth.md) left the playing advantage unresolved at both search depths. Comparing separately trained networks also mixes extra depth with lineage and different training histories. Here the early and full predictions on a board come from **one set of weights**. A second arm with independent copies of the repeated blocks checks what depends on sharing weights. A shorter control detects damage to the early exit from training two exits jointly.

## Single decision

For each input, let **L** be legal masked policy cross-entropy against the stored search target plus 0.25 times WDL negative log likelihood against the recorded side-to-move result. Use natural logs and renormalize the stored policy in float64. Let **d** equal short L minus full L. The ideal board to repeat has positive d. A difficult board may still get worse.

For generation g, r is each board's frozen 0/1 routing decision and p is its generation's mean r. The one primary statistic **G** is the unweighted average across six generations of **mean((r − p) × d)** for the tied arm. This equals the expected loss of count-matched random routing minus the measured routed loss, in nats per original input. Matching the count separately per generation removes effects of changes in the stream's difficulty. There is no random baseline Monte Carlo error.

Take 10,000 paired bootstrap draws with NumPy default_rng seed 20261216. Resample as many opening IDs as observed with replacement, keeping every test appearance of each sampled opening together. Recompute denominators and matched fractions within each generation. Keep models, score and cutoff frozen. Use the 2.5th and 97.5th percentiles with linear interpolation. An empty generation invalidates the calculation.

Apply the first matching row after all validity checks.

| Condition | Primary word |
|---|---|
| Fewer than 64 gate-active updates, or pooled median absolute d below 0.001 nat | `WEAK_INTERVENTION` |
| Overall routed share outside [20%, 30%], or any generation outside [15%, 35%] | `COVERAGE_MISS` |
| G ≥ +0.002 nat, lower 95% limit > 0, at least four positive generation gains, and routed mean L strictly below both the same model's always-short L and plain short-only L | `NOMINATE_TIMING_ONLY` |
| Upper 95% limit < +0.002 nat | `BELOW_SCREEN_SIZE` |
| Otherwise | `INCONCLUSIVE` |

Only the tied arm can nominate a timing test. The untied arm receives the same descriptive calculations. An untied arm that matches or improves on tied loss at similar coverage weakens the case that accuracy requires sharing. Report block applications and trainable parameter counts per arm, with joint elapsed time. No second selector, threshold adjustment, stopping look, arm switch or new primary comparison on these cohorts.

The 0.002 threshold is a practical screen size without an Elo mapping. With 18,432 independent rows, a conventional two-sided 5% test of zero would have approximately 80% power for +0.002 if the row influence standard deviation were about 0.097 nat. Clustering and the extra nomination conditions make success harder. The interval conditions on this teacher stream, fitted network, seed and horizon. It omits variation from retraining. Expect at most a small effect, with an inconclusive result quite plausible.

## Chronological inputs

Use the unchanged main line M of [VLR](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md) in bank `rl-scratch-gumbel-20261206`, run VH. Collect uses the previous averaged actor and Gumbel search at 100 simulations on full positions. Each generation contains 3,840 games. These are self-play targets and outcomes. They measure prediction on this stream, with possible resignation bias and errors in search supervision.

| Role | Sealed collect generations | Boards |
|---|---|---:|
| Adapt each model once | VH188 | 3,072 |
| Estimate benefit from intermediate features | VH189 | 3,072 |
| Fix an operating point from scores alone | VH190 | 1,536 |
| Test once with both exits on every row | VH191 through VH196 | 6 × 3,072 |

1. Wait for complete collect and train manifests through VH196. Use clean producer `4acb64300261f975c75b44ca8926d9194c442d0e` and the registered recipe digests, including 5e−4 realized rates, exact-once two-generation training and continued optimizer. Require exactly the two expected generation inputs. Check the applied step delta and drawn row totals against the summary and counts. Require the two presentation histograms to show all prior and current trainable rows used twice and once respectively over their lifetimes to date, with no holdout presentations. Verify VH187 and VH188 manifest pins, then the actor, raw model, EMA carry, prior collect and step chain. Verify the games, start list, complete shard trees and three training artifacts by digest. Recheck the source inventory after extraction. The exact checks and hashes are in [records.py](source/2026-12-15-rl-scratch-tied-routing/records.py.txt).
2. Hold out opening IDs across adaptation, score fit, calibration and test. At most one game per opening per generation. A test opening may recur across test generations. Exclude encoded-position hashes found in all 1,122 VH1–187 metadata files or any previously selected row. Recompute the 64-bit BLAKE2b input hash and save a SHA-256 over each selected float16 input, including history. An apparent 64-bit collision is an exclusion. Prior play can still include the same opening or a related board.
3. In ascending generation order, rank games by SHA-256 of a JSON array containing `tied-router-v1/game`, VH, generation, opening ID, game ID and zero-based index in the game file. Take the first eligible games to quota. Select one eligible row per game by the same rule with domain `row` and appended shard and row indices. Preserve this order. Verify game counts and row, ply, opening and result joins.
4. Require a recorded legal mask, policy and full budget of 100, at least two legal moves and no tablebase policy override. The policy must be finite and nonnegative, have no illegal mass and sum to one within 0.002. Retain one-hot targets, requiring one-hot support if root statistics are absent. Verify WDL from the game result and ply parity. Score the stored target. Rebuilding from compressed roots serves only as a diagnostic.
5. Seal all panels before any study forward. Pin adapted weights before score fitting, coefficients before calibration and cutoffs before testing. The subsequent VH actors continue independently along the source line. No study model affects their positions or targets.

## One additional pass

Start all arms from VH187's averaged actor. The train manifest SHA-256 is `3b445bc9b2aa37faa35b15264f6e4c4ea100e703a195d4ca2e4078973e0e9568` and the average is `7759906aadb0e5bc6cf56aaeda21c48d5218988ee93c537710d6df589192aa60`. Convert the trusted sealed stage via [the two-pass converter](../tied_checkpoint_conversion.md) at `971afd3a4ee64c768b02a9e468fe832e20b97adc`. Verify its four-file seal. Initialize fresh optimizers for this short adaptation of the averaged model. There is no training-loop resume, replay sampler or EMA update in this screen.

Let h be the tokens after blocks 0 through 5. Both exits use the same final blocks 6 and 7 and the same heads. The short exit takes h. The full exit takes **h + a × (F(h) − h)**, with scalar a initialized at zero. F revisits blocks 2 through 5. Use one repeat because a second zero-gated repeat initially sees the same tokens and supplies a redundant gate derivative. Freeze the embedding, blocks 0, 1, 6 and 7, all Smolgen generators, bias scales and heads. Recompute token-dependent biases on every visit. Gradients pass through the frozen computations.

| Arm | Trainable parameters | Objective |
|---|---:|---|
| Tied, primary | 1,845,761 | Mean of short and full L, shared blocks 2–5 and signed gate |
| Untied, descriptive | 3,691,521 | Same loss, rows and updates, with separately trainable, initially identical copies for the second visit |
| Plain short-only | 1,845,760 | Short L on the same rows, updating just blocks 2–5 |
| Original | 0 | Unadapted original actor as reference |

Use CPU FP32, one thread, seed 20261215, a shared fixed NumPy permutation, 96 consecutive updates of 32 distinct examples, and the final weights. No augmentation or checkpoint selection. Use AdamW with block rate 5e−5, gate rate 0.01, betas (0.9, 0.98), epsilon 1e−7 and zero weight decay. Clip the joint norm of block gradients at 1, excluding the gate. Clamp the gate to [−0.25, +0.25] after each step. Both two-exit arms perform the same block calls, with more parameter storage and optimizer state in the untied arm. The plain control costs less.

A gate-active update requires pre-step |a| ≥ 0.001 and finite nonzero gradient norm at the repeated output. At zero the extra branch receives no gradient. The untied copy has at most 95 active updates. Verify zero initial branch gradient and no first-step change to the copy. Record gate value and derivative, clamping, branch gradient, residual ratio, pre-clip norm and block update sizes. This brief adaptation cannot rank long-run scaling.

## Per-board rule and implementation checks

For each two-exit arm fit a separate ridge regression on VH189 to predict d from the 256 channel means of h over 64 tokens. Use population standardization from VH189, drop standard deviations below 1e−6, center d and minimize mean squared error plus the squared coefficient norm with unpenalized intercept. Fold scaling into a single affine map. The score sees only the intermediate features. Choosing a route requires neither exit's prediction.

Take the smallest score among the top quarter of VH190, ordered by score and the domain-separated `tie` hash of the board hash. Carry that fixed pair of thresholds pointwise to test, routing at or above the pair in lexicographic order. Use no test quantiles or batch ranking. A constant feature matrix fails the fit. Record fit rank, retained channels, effective degrees of freedom excluding the intercept, score spread and cutoff ties.

Require exact initial exit equality and exact agreement in evaluation mode with the public tied one- and two-pass calls before and after adaptation. Verify clone values and storage independence. For both paired arms in every test generation, use the first 32 rows to check an actual route. Gather selected token rows, visit the four blocks only on those rows, scatter the gated changes back in original order and execute the suffix once. Also force empty, full, one-board and alternating selection. Check exact block and Smolgen call order and row counts, distinguishing untied copies from first-visit modules even when their outputs agree. Require identical output shapes and a finite maximum absolute error ≤ 1e−4 separately for policy and WDL logits against dense exits. The primary estimate uses both dense exits on every test board.

Report the policy and weighted WDL contributions, generation gains, confidence limits, opening cluster counts and effective count, within-generation Spearman rank and benefit by score decile. Include an independent hashed count-matched selector, a hindsight upper bound from the K best observed d values, fraction captured, and losses under both constant exits, routing, expected random, plain and original. Hindsight uses noisy realized outcomes.

Report routed and missed policy top-choice conflicts, WDL mismatches, confident (≥0.8) agreements and errors, fixes and new mistakes, and absolute expected-score errors ≥1 on the [−1,1] scale. Include missed positive d, routed benefit and random expectation. Repeat descriptive gains on non-resigned games, recorded-root rows, non-one-hot targets and rows with matching reconstructed policy argmax and maximum target discrepancy ≤0.002. Keep the frozen rule on all subsets.

## Cost, custody and recovery

At 25% routed the ideal trunk executes nine block applications per board versus eight always-short or twelve always-full. The extra score uses a reduction over 64 × 256 values and an affine dot product. Actual savings depend on gather/scatter, synchronization, padding and small-batch efficiency. These full-search roots cannot establish coverage on the many leaves or fast moves. Dense measurements here give no GPU throughput or Elo estimate.

Budget one CPU thread at low priority, roughly one to two wall hours including I/O, capped at four hours, 6 GiB output and 6 GiB high-water RSS. The checks run between batches and stages, including just before sealing. They are admission limits for a valid result, so one operation may overshoot. No GPU work, live recipe changes or games. Preserve the independent registered queue.

The [archive and replay instructions](source/2026-12-15-rl-scratch-tied-routing/README.md) define the environment variables. The source inventory `APP_SEAL` is `c32df36c1951ce70826ad8bc4d6a77901afdd2233f8f029795ec6c2d31f340c2`. The deciding command after registration and source checks is

```bash
nice -n 19 taskset -c "$CORES" "$CPU_PY" -IB "$SRC/study.py" run --archive "$ARCHIVE" --loop "$LOOP" --out "$OUT"
```

Keep the external inventory digest and all stage locks. Require independent numerical replay of the saved logits, routes and opening draws, plus a non-author review before publishing a conclusion. A missing seal, incomplete quota, source change, budget breach, nonfinite value or failed check means **INCOMPLETE**. Wait for any missing source seals. Retain interrupted or failed output separately. An infrastructure interruption may be retried from the beginning with identical inputs, code, seed and remaining budget in a new directory, without inspecting partial gains. Document any code correction before rerunning. Reuse sealed observations for estimator corrections. Never substitute generations or retune on these tests.

## Verdict on 2026-12-15

**BELOW_SCREEN_SIZE.** The score sent 4,666 of 18,432 held-out boards through the extra four blocks. It gained **−0.000102 nat per board** over assigning those passes at random within each generation. The paired 95% interval [−0.000359, +0.000161] includes zero and its upper limit is below the registered +0.002. No GPU timing trial is nominated.

The extra pass changed the predictions. The score failed to identify which changes would help. The tied model's short exit had lower mean loss than either always repeating or routing. Replacing the second visit with independently trainable copies gave a similar result. These are prediction losses on self-play roots after 96 updates. Fixed-depth RL, additional width, inference speed on search leaves and playing strength remain open.

### Did extra work pay for itself?

The unit is natural-log loss per original input. Smaller losses and larger gains are better. The random comparison is exact in expectation. The hash row is one independent count-matched assignment. Hindsight uses the best observed changes, including outcome noise. It is an upper bound for this sample.

| Measurement | Tied | Untied, descriptive |
|---|---:|---:|
| Routed share | 25.31% | 25.24% |
| Always short | 1.545450 | 1.545469 |
| Always full | 1.546456 | 1.546648 |
| Random assignment | 1.545702 | 1.545763 |
| Learned assignment | 1.545804 | 1.545874 |
| Gain vs random | −0.000102 | −0.000111 |
| 95% interval | [−0.000359, +0.000161] | [−0.000378, +0.000163] |
| Policy contribution | −0.0001033 | −0.0001024 |
| Weighted WDL contribution | +0.0000017 | −0.0000082 |
| Hash gain | +0.000076 | +0.000080 |
| Hindsight gain | +0.012873 | +0.013350 |
| Fraction captured | −0.79% | −0.83% |

The unadapted actor scored 1.549313. Adapting only the short path gave 1.545498. The tied rule lost 0.000306 nat per board against that cheaper control. Of 8,901 boards with positive observed benefit, it selected 2,277, close to the random expectation of 2,253.1. Those boards gained 56.88 nats in total. The other 2,389 selected boards lost 63.40. The rule left 202.04 nats of positive changes unselected. Knowing which boards would gain requires predicting the sign and size of an uncertain change.

Each row below covers 3,072 games. Each triple gives the number routed, the Spearman correlation of score with observed benefit, and gain in **thousandths of a nat**. The 18,432 test opening IDs were distinct, giving 18,432 effective clusters for the 10,000 paired draws.

| Generation | Tied | Untied |
|---|---:|---:|
| VH191 | 814 / +0.007 / +0.190 | 821 / +0.007 / +0.240 |
| VH192 | 782 / −0.031 / −0.477 | 772 / −0.032 / −0.456 |
| VH193 | 740 / −0.009 / −0.282 | 751 / −0.011 / −0.424 |
| VH194 | 758 / −0.008 / −0.258 | 754 / −0.006 / −0.318 |
| VH195 | 792 / +0.000 / −0.015 | 781 / +0.003 / +0.060 |
| VH196 | 780 / +0.016 / +0.232 | 774 / +0.013 / +0.234 |

Only two tied gains were positive. Mean tied benefits by increasing score decile in the same units were −0.51, −0.52, −2.60, −0.22, −1.18, +0.20, −0.86, −1.73, −2.20 and −0.43. Both regressions retained all 256 channels at rank 256. Effective degrees of freedom were 40.94 each. Calibration score standard deviations were 0.004734 and 0.005038. The cutoffs were −0.001302 and −0.001494, with one board at each boundary. The quota therefore included boards for which the score itself predicted a loss.

### Which mistakes changed?

A policy conflict means the short exit chose a move outside the target's tied maxima. WDL uses the recorded result. Confidence is at least 0.8 on the short prediction. The groups overlap.

| Tied arm | Routed | Missed | Expected routed at random |
|---|---:|---:|---:|
| Policy conflict | 1,917 | 6,307 | 2,082.0 |
| Confident policy conflict | 98 | 393 | 124.4 |
| Confident policy agreement | 1,129 | 2,722 | 974.9 |
| WDL mismatch | 1,326 | 4,591 | 1,497.3 |
| Confident WDL mismatch | 86 | 185 | 68.6 |
| Confident WDL agreement | 1,471 | 2,971 | 1,124.9 |
| Absolute expected-score error ≥ 1 | 862 | 3,485 | 1,100.1 |

Always repeating would fix 103 policy choices and break 124. Routing realized 24 fixes and 32 new mistakes. For WDL the corresponding numbers were 98 and 113 with full repetition, 21 and 25 with routing. Neither arm flipped a confident prediction between right and wrong. Excluding resignations gave a tied gain of −0.000181 on 6,716 rows. Restricting to recorded roots gave −0.000095 on 18,247, excluding one-hot targets gave −0.000114 on 14,740, and requiring stable reconstructed targets gave −0.000104 on 18,130. These cuts preserve the frozen score and cutoff.

### Intervention and cost

Both gates were active on 94 of 96 updates and never hit the clamp. They finished at −0.06445 and −0.06633. The signed gate ended up subtracting a small fraction of the repeat residual. Median absolute loss changes of 0.01710 and 0.01761 cleared the 0.001 floor. The initial extra branch gradient and untied copy's first update were zero as required.

Tied and untied adaptation trained 1,845,761 and 3,691,521 parameters respectively, out of 16,001,238 and 17,846,998. The plain control trained 1,845,760. A paired forward used 14 block applications per board with the shared prefix and two suffix calls. The plain path used eight. Sparse execution would average 9.013 and 9.010 applications against eight always short and twelve always full. On all 60 physical routing checks across the two arms and six test generations, the largest absolute logit discrepancy was 0.00000477. The subset checks account for actual block rows. Dense exits supplied the primary observations.

The single CPU run took 39 minutes 53 seconds end to end, including preparation, all arms and sealing. Peak resident memory reached 1.41 GiB. No games or GPU hours were spent on this study. Hardware timing would have to include routing, padding and synchronization. The inference mix in search and the effects of longer training can differ from this one frozen stream.

### Evidence

- [Full numerical report](results/2026-12-15-rl-scratch-tied-routing/report.json) includes both arms' per-generation deciles, event counts, missed benefits, random expectations, losses and sensitivity cuts. [Subset checks](results/2026-12-15-rl-scratch-tied-routing/subset.json) and [resource measurements](results/2026-12-15-rl-scratch-tied-routing/cost.json) are from the same seal.
- Registration commit `91881304b7b72d958f707a3620d44179ef5c4ac3`. The private evidence set `analysis_route_screen_20261215` preserves the 73-entry study inventory, raw observations, models, locks, run log and independent checks. The study inventory SHA-256 is `232f018921f2dcfeebeb14de81e8381e70397d0f333ac5fad4509233f00e854d`.
- The registered replay reproduced the result. A separate NumPy implementation refit both scores by singular value decomposition, matched all 36,864 held-out decisions and reproduced both gains and all interval endpoints within 2 × 10⁻¹⁸. Its inventory SHA-256 is `87c56540cdab566b61846ba9e33d88488ec052a4257aef3abc1b194954ac0f92`.
- A source audit reconstructed all 26,112 selections in order from 631,483 rows across 54 shards. It excluded 10,439 historical matches using 14,370,015 metadata entries. Replaying all selected games verified the board tensors, legal masks, final positions and side-to-move labels. The audit accepted recorded tablebase outcomes. The VH187 average carried over all 278 tensors exactly with one new zero gate.
