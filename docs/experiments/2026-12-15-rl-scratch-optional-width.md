# 2026-12-15 · Can a wider feed-forward layer help selected boards?

**CPU mechanism screen · preregistration · no width study result yet.** The [previous screen](2026-12-15-rl-scratch-tied-routing.md) found a gain below the chosen screen size for routing an extra pass through four blocks. This study asks a separate question on fresh games. Can a cheap signal at a single layer predict the benefit of another 384 Mish units there? Success would justify a routing cost measurement. It carries no playing-strength or deployment decision.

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
