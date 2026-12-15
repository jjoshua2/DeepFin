# 2026-12-15 · Can a wider feed-forward layer help selected boards?

**[NOMINATE_TIMING_ONLY](#verdict-on-2026-12-15)** on 18,432 held-out positions. The [previous screen](2026-12-15-rl-scratch-tied-routing.md) found a gain below the chosen screen size for routing an extra pass through four blocks. This study asks a separate question on fresh games. Can a cheap signal at a single layer predict the benefit of another 384 Mish units there? Success would justify a routing cost measurement. It carries no playing-strength or deployment decision.

## One intervention

Freeze VH197's eight-block, 256-channel averaged actor, including both heads. In zero-based block 5 let h be the 64 tokens after attention and the first normalization. Keep the original 384-unit feed-forward network F. Add a parallel 256 → 384 → 256 network E with Mish between the two affine maps. Use the original second layer normalization on **h + 0.5 × (F(h) + r × E(h))**, where r selects the board. At r = 0 skip E entirely. This short prediction is the original actor. At r = 1 the layer is equivalent to a single 768-unit feed-forward network with concatenated incoming rows, concatenated outgoing columns and summed output biases.

Initialize E with the CPU PyTorch linear defaults, resetting the seed to 20261215 immediately before construction, then zero the final weight and bias. Train only E on all adaptation rows with r = 1. The selector learns where those added parameters help. There is no separate short training, search, replay window update or new EMA.

Use FP32, a single NumPy default_rng permutation with seed 20261215 and 288 steps of 32 distinct examples, once through 9,216 rows. Use AdamW at 0.0005, betas (0.9, 0.98), epsilon 1e−7, zero weight decay and joint gradient norm clipping at 1. Take the last update. Count steps where both weight matrices change. The hidden weight must stay fixed on step one because the final projection starts at zero. Verify the actor's state digest and absence of actor gradients.

## Fresh cohorts

Use the 5e−4 main VH line of [VLR](2026-12-14-rl-scratch-gumbel-vlr-learning-rate-lines.md) from bank `rl-scratch-gumbel-20261206`. Pin VH197's train manifest to `843ec9de84c6087d9787313ad9c201e135d094a6c795b547b4ab8a9c58e02c88` and its averaged model to `c5530714b048f8f1b50e63010ccc8182c08cb49659a09c9eb12ca2ea89ca1197`. Require clean producer `4acb64300261f975c75b44ca8926d9194c442d0e`, the same collector, realized optimizer, two-generation presentation schedule, parent and EMA chain, and complete sealed stages through VH209. Exact VH197–198 and history pins are in the appendix.

| Sealed collects | Purpose | Boards |
|---|---|---:|
| VH198–200 | Adapt E | 9,216 |
| VH201–202 | Fit one benefit predictor | 6,144 |
| VH203 | Fix its cutoff from features alone | 3,072 |
| VH204–209 | Test once | 18,432 |

Apply [the original deterministic panel rules](2026-12-15-rl-scratch-tied-routing.md#chronological-inputs) at 3,072 games per generation, one board per game. Require **distinct opening IDs across all 12 generations**. Exclude the 26,112 earlier study openings, using only IDs from the prior selection files under output seal `232f018921f2dcfeebeb14de81e8381e70397d0f333ac5fad4509233f00e854d`. Exclude encoded position hashes in VH1–197 and all previous selections. The actor may still have seen related positions. No previous study predictions, outcomes or test estimates enter this fit or comparison.

Use full 100-simulation positions with policy and legal mask, at least two legal moves and no tablebase policy override. Check game joins, WDL perspective, legal support, policy normalization and one-hot exceptions. Keep the stored targets. Freeze the entire panel before model evaluation, final weights before score fitting, coefficients before calibration and cutoff before testing. Stop on any short quota.

## Deciding comparison

Let L be legal masked cross-entropy against the renormalized stored policy plus 0.25 times side-to-move WDL negative log likelihood, in nats. Compute d = short L − wide L. Fit centered ridge regression to d on pooled VH201–202 using the channel means of h. Standardize with population moments, dropping standard deviations below 1e−6. Use mean squared error plus squared coefficient norm and a free intercept. Fold scaling into the affine score. Calibrate to the largest quarter of VH203 scores with the earlier deterministic board-hash tie rule. Use that pointwise cutoff as-is. Neither final prediction is available to the routing rule. No other selector or threshold gets a test reading.

**G** is the equal mean across the six test generations of **mean((r − p) × d)**, with p the observed routing fraction within that generation. It measures improvement per original board over the expected uniform random selector spending precisely the same number of extra evaluations in each cohort. Resample complete opening IDs with replacement 10,000 times with seed 20261216, recomputing generation denominators and p. Use two-sided linear percentile 95% limits with frozen weights, fit and threshold.

Apply the first matching condition.

| Condition | Word |
|---|---|
| Fewer than 192 steps change both matrices, or pooled median absolute d < 0.001 | `WEAK_INTERVENTION` |
| Coverage outside [20%, 30%] overall or [15%, 35%] in any generation | `COVERAGE_MISS` |
| G ≥ +0.002, lower 95% limit > 0, at least four positive generation gains, and routed mean L strictly below always-short | `NOMINATE_TIMING_ONLY` |
| Upper 95% limit < +0.002 | `BELOW_SCREEN_SIZE` |
| Otherwise | `INCONCLUSIVE` |

The fourth row rules out the target magnitude for this rule and stream. At 18,432 independent rows a conventional two-sided 5% test of zero has roughly 80% power at +0.002 if the per-row influence standard deviation is about 0.097 nat. The additional point threshold alone limits nomination probability to about half at that true effect under symmetric error. The interval omits seed and retraining variation. These self-play targets and recorded results can include search and resignation errors.

Report generation effects, ranks, score deciles, policy and weighted WDL contributions, confident errors and fixes, hindsight bound, a count-matched hashed control and the earlier label sensitivities. Compare always-wide loss descriptively with always-short and routed loss. Keep this experiment separate from the prior screen.

## Execution, cost and recovery

Run the real sparse route on every test batch, gathering selected boards, computing E only there, scattering in the original order and evaluating the suffix once. Check physical module row counts and the original residual and normalization. Require exact initial parity and exact short agreement with the actor on control batches. Compare routed normalized tokens and both logits with dense references within 1e−4. On the first 32 boards per test cohort also check the concatenated wider layer and force empty, full, single-board and alternating masks.

The extra 197,248 parameters cost 12,582,912 multiply-accumulates per selected board or 3,145,728 per input at 25%. A simple eight-block estimate for the base attention and FFN matrix products is 251,658,240. Routing at 25% can save at most 3.57% of the always-wide total **in that arithmetic model** before token reduction, a 256-term score, tie handling, gathering, padding or synchronization. This omits Smolgen, heads and memory effects. Physical timing on search leaves could reverse the saving.

Use the [appendix](source/2026-12-15-rl-scratch-optional-width/README.md) and source archive `971afd3a4ee64c768b02a9e468fe832e20b97adc`. The appendix inventory `APP_SEAL` is `74867efb4499ad79cdfe8245caf43a344c776941c359854422f1f8111905bc6d`. After merge and all source seals, the deciding command is

```bash
nice -n 19 taskset -c "$CORES" "$CPU_PY" -IB "$SRC/width.py" run --archive "$ARCHIVE" --loop "$LOOP" --old "$OLD" --out "$OUT"
```

Budget one CPU thread, roughly one hour plus I/O, at most four wall hours, under 6 GiB peak RSS and under 6 GiB output. Limits are checked between batches and stages and before sealing. A single operation can overshoot. A failed check, missing seal, nonfinite result or budget breach means **INCOMPLETE**. Preserve the attempt. Retry an infrastructure failure only from identical inputs and code in a new directory within the remaining budget, without looking at partial gains. Record corrections before reruns and reuse sealed observations for estimator fixes. Require independent replay and non-author review before interpreting the result.

## Verdict on 2026-12-15

**NOMINATE_TIMING_ONLY.** The selector used the extra 384 units on 4,910 of 18,432 held-out boards (26.64%). Compared with random routing at the same per-generation count, it reduced loss by **0.006367 nat per input** [0.005052, 0.007675]. All six generations improved. The next question is whether computing the selection and dispatching a smaller batch costs less than running the wide layer on every board. This screen establishes no GPU speedup or playing-strength result.

| VH generation | Extra branch calls in 3,072 boards | Coverage | Gain over random | Rank correlation |
|---|---:|---:|---:|---:|
| 204 | 785 | 25.55% | +0.007745 | +0.0464 |
| 205 | 795 | 25.88% | +0.008281 | +0.0470 |
| 206 | 822 | 26.76% | +0.004623 | −0.0028 |
| 207 | 812 | 26.43% | +0.004761 | +0.0153 |
| 208 | 859 | 27.96% | +0.006119 | +0.0288 |
| 209 | 837 | 27.25% | +0.006673 | +0.0396 |

Both matrices changed on 287 of 288 updates. Only the first hidden update stayed zero, as expected from initialization. Median absolute loss change was 0.074001. This clears the intervention floors of 192 steps and 0.001 nat. All coverage checks passed. Gain exceeded 0.002, the resampled lower bound exceeded zero, six generations exceeded the required four positive readings, and routed loss was below always-short.

| Allocation | Mean loss in nats |
|---|---:|
| Always short | 1.571325 |
| Random at the observed counts, in expectation | 1.569311 |
| Always wide | 1.563758 |
| Frozen selector | 1.562944 |

The 0.000815 difference from always-wide is descriptive. Only the comparison with count-matched random routing has the registered interval. These are full-search self-play positions with stored targets. Search leaves, including fast moves and padded batches, can have a different distribution.

### Where width helped

Policy contributed +0.005986 nat (94.0%) and weighted WDL +0.000381. Within each generation, grouping by increasing selector score gave the following mean benefit of extra width, averaged equally across generations. Most of the separation came from the top two deciles.

| Score decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Short minus wide | −.00368 | −.00486 | −.00298 | +.00206 | −.00247 | +.00218 | −.00150 | +.00768 | +.02396 | +.05536 |

A descriptive recount split the saved predictions by the original decision. Selected positions averaged 34.7 legal moves and 1.595 nats of short policy loss, compared with 29.2 and 1.327 on skipped positions. Widening reduced combined loss by 0.03146 on average on selected boards and increased it by 0.00111 on skipped boards. Only 2,145 of 4,910 selected boards improved. Larger gains on a minority of boards outweighed the losses. The selector identified where extra capacity paid on average, with weak rank correlations across individual boards.

The count-matched hash control yielded −0.000629. Choosing the best boards in hindsight at the same counts would give +0.057646. The selector captured 11.0% of that bound. Recomputing coverage within each retained group gave +0.007262 excluding one-hot targets (14,669 boards), +0.006490 with root priors (18,237), +0.006531 with stable reconstructions (18,151) and +0.005329 excluding resignations (7,034).

### Did it fix confident mistakes?

Confidence means a short prediction of at least 0.8. A policy conflict means its chosen move lies outside all maxima of the stored policy. WDL uses the recorded result. These groups overlap.

| Short prediction | Routed | Skipped | Expected routed at random |
|---|---:|---:|---:|
| Policy conflict | 2,435 | 5,929 | 2,228.0 |
| Confident policy conflict | 194 | 346 | 143.8 |
| WDL mismatch | 2,069 | 3,865 | 1,580.9 |
| Confident WDL mismatch | 15 | 247 | 69.7 |
| Absolute expected-score error ≥ 1 | 1,758 | 2,598 | 1,160.5 |

Routing fixed 84 top policy choices and broke 81. For WDL it fixed 105 and broke 100. Always widening fixed 303 and broke 335 for policy, and fixed 338 and broke 400 for WDL. Neither allocation flipped a confident prediction between correct and incorrect. Most of the gain is in probability assignments. In particular, the selector missed 247 of 262 confident WDL errors.

### Execution and evidence

The actor stayed frozen. All 576 routed batches matched the corresponding dense paths exactly on normalized tokens and logits. Maximum logit difference for the concatenated wide check was 0.00000763. At the observed coverage the extra layer used 3,351,893 multiply-accumulates per input on average. The arithmetic model above leaves only 3.49% of the always-wide total to save before scheduling costs. The single registered CPU run took 28 minutes 38 seconds, peaked at 1.20 GiB resident memory and used zero GPU hours. No new games were played.

- The [numerical report](results/2026-12-15-rl-scratch-optional-width/report.json) contains the cohort deciles, overlapping event counts and sensitivity cuts. The [descriptive split](results/2026-12-15-rl-scratch-optional-width/subsets.json) and [recount](results/2026-12-15-rl-scratch-optional-width/recount.py.txt) use only sealed outputs and the unchanged decision. The [resource record](results/2026-12-15-rl-scratch-optional-width/cost.json) covers the original study.
- Registration merge `c7274a397ac6f52dd98fb618bfa67f99340d6d73`. Private evidence set `analysis_width_screen_20261215` preserves the frozen inputs, actor, optional layer, observations, fit, calibration, locks, run logs and independent checks. Study inventory SHA-256 `2c59a787483d6892ce2a96f0c731c73846f37de33a69abe726f25319c63362a3`.
- The registered replay matched. A non-author reconstruction checked every selected row and opening against 838,062 raw rows and the prior exclusions, refit the predictor by singular value decomposition and repeated all 10,000 opening resamples. The largest discrepancy across 434 floating-point fields was below 8 × 10⁻¹³.
- Across all cohorts the reviewer replayed 36,864 games, checked 1,131,093 legal-move entries and confirmed all 7,078 natural results. Resignations and adjudications were used as recorded. Physical replay matched 27,648 feature vectors, 24,576 predictions per exit and all 576 sparse batches. The reviewer used the saved optional weights without independently repeating the optimizer steps.
