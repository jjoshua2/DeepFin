# DeepFin looped middle-block pilot (draft, not approved to launch)

## Question

Can repeating two middle transformer blocks improve play more than spending the same move time on additional tree search? This is an opt-in architecture experiment, not an adoption decision. Leave the current self-play line, training artifacts, and production defaults alone.

## Control and variants

The current VA scratch line uses `s256x8`: width 256, eight blocks, eight heads, and 16,001,237 parameters. The original 11-block proposal is a separate candidate for a verified older checkpoint, not the control for this pilot. See the [scratch-loop record](2026-12-06-rl-scratch-gumbel-loop.md).

| Arm | Unique blocks | Executed blocks | Comparison |
| --- | ---: | ---: | --- |
| A | 8 | 8 | Current network shape, trained as a matched control |
| B | 8 | 8 or 10 | Repeat middle blocks 4–5 (one-based) as a shared two-block group |
| C | 8 | 8 or 10 | B, with the pre-loop representation fed back on the extra pass; follow-up if B is stable |
| D | 10 | 10 | Same width, additional independent blocks; compute-depth control, not an exact runtime match |

Train B with useful one- and two-pass outputs. Start with fixed budgets and a predeclared mix of one- and two-pass batches; no learned gate. Report whether a one-pass warm start exactly preserves the reference checkpoint before finetuning, and whether it remains competitive afterwards. Additional passes on ordinary leaves and extrapolation beyond trained depth are separate follow-ups. Prefer a fixed second-pass root evaluation with one-pass leaves for the initial search comparison, once the engine path is verified.

## Implementation and bounded validation

- Keep the default path identical. Reuse the actual block instances, including the corresponding per-layer attention-bias modules; recompute state-dependent biases on each pass. Do not add parameters by cloning the blocks. Check DeepNorm scaling and gradient flow rather than changing the legacy path.
- Establish CPU parity with the same state dictionary at one pass; test two-pass head shapes, finite outputs and gradients, shared weights and unchanged parameter count. Exercise the standard forward and legal-move policy entry points or explicitly reject unsupported combinations.
- If evaluation supports multiple pass counts, separate their result identities wherever inference can be cached or captured. Reject unsupported callers rather than treating architectural work as proof of runtime support.
- Start with saved, compatible labeled positions, split by whole game. Use identical source data, label semantics, and recorded initialization and seeds. Compare matched data exposure first; report actual training cost and use equal training budgets for any decision about the full training recipe. Report policy loss and value calibration on a frozen natural holdout, with a second label source where available. These are screening metrics, not Elo.

## Promotion, cost and recovery

Before spending GPU time, register the exact checkpoints, seeds, data hashes, sample sizes, time controls and minimum worthwhile effect. Profile batch-one search and realistic collection batches; do not infer actual latency from block counts. If profiling passes, record fixed-node results at 1, 100 and 256 evaluations separately from the deciding **equal-wall-clock** comparisons. Use paired, color-swapped openings sampled across the book, fixed draw rules and fixed opponents. At equal time, let the ordinary net spend its remaining time on additional nodes. Require a repeatable gain against the matched eight-block control before adopting, and separately check whether the ten-block control buys more for its cost. No launch or promotion is authorized by this draft.

Stop before an arena if legacy parity, checkpoint compatibility, finite-gradient checks, or a predeclared time/memory cap fails. Use independent run directories and sealed checkpoints; failed arms do not replace the live model. A null or imprecise result leaves the current model unchanged. A later size increase requires evidence that it improves equal-time play enough to justify the training cost, not simply that this line reached a plateau.

Prior work: [Stability and Generalization in Looped Transformers](https://arxiv.org/abs/2604.15259) reports chess-puzzle experiments, not engine Elo. [Learning to Reason with Neural Networks: Generalization with Iterative Backtracking](https://arxiv.org/abs/2202.05826) motivates checking input recall and useful intermediate predictions. Neither establishes a DeepFin strength gain.
