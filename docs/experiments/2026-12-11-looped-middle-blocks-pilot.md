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

## Fixed-pass model implementation

Pass `middle_block_passes=2` to an eager `ChessNet` call or to `forward_legal_policy` or `forward_legal_policy_rows`. The keyword defaults to `1`. Two passes require eight uniform-width blocks with per-layer Smolgen and execute blocks `1, 2, 3, 4, 5, 4, 5, 6, 7, 8`. Each execution uses the original block and its Smolgen instance, which recomputes the attention bias from the current tokens. Training-mode gradient checkpointing uses the same non-reentrant checkpoint call for each execution. Both pass counts use the original eight-block DeepNorm initialization and residual scaling.

The pass count lives on the call, so both passes load the same architecture metadata and state dictionary. The two-pass guard covers engine inference-only mode, `torch.compile`, `torch.export`, TorchScript tracing, and CUDA graph capture.

## Bounded CPU validation

The scratch-run initializer (`scripts.simple_rl_loop.init_run`) wrote a seeded `s256x8` checkpoint at draft head `8a08012f58df2ae3abfa0e0a06b3eca1bdd60b53`. Loading that same checkpoint through `load_model_from_checkpoint`, both default and explicit one-pass calls matched all 20 forward tensors and 271 parameter gradient tensors bit for bit on two encoded boards. This included dense, legal-count, legal-row, and inference-only outputs. The state keys and the unique parameter count of 16,001,237 matched.

`python -m pytest tests/test_looped_middle_blocks.py` checks block and Smolgen execution order, finite outputs and gradients, gradient-checkpointing parity, agreement between dense and legal outputs, and refusal to capture a two-pass call after compiling a one-pass call. An untied ten-execution reference with the same DeepNorm constants and dropout disabled checks the forward outputs and that each shared block and Smolgen gradient equals the sum of its untied contributions. Detaching the weights of a repeated block or Smolgen on its second execution triggered the gradient check while preserving the outputs.

The checks used Python 3.13.15 and PyTorch 2.14.0+cpu. Production checkpoints, physical CUDA graph capture, and playing strength remain unverified.

## Eager root-only UCI pilot

Use `--no-compile --root-middle-block-passes 2` on a single device to run ten block executions at a neural root on arm B. The ordinary leaf evaluator still runs eight. Use `--no-compile --root-middle-block-passes 1` for the matched eight-block and untied ten-block controls. A normal engine invocation uses the existing one-pass path. The pilot uses classic Gumbel search and refuses `UseVL=true`.

Both explicit settings preserve an identical root across chunks and start a fresh tree when the board advances by a move. This gives each searched root its own policy, value, and visits. A promoted leaf would carry visits and value statistics from its leaf evaluation. The dedicated eager evaluator calls the checkpoint model directly. The pilot root cache keys the result by FEN, move history, and pass count. The batch evaluator cache serves leaves through the existing path.

CPU checks with a seeded `s256x8` checkpoint exercised the UCI startup and native search. The tests trace the ten root block calls and the eight calls per leaf forward. Both root cache call orders match fresh references, including with a warm leaf cache. The same-position cache preserves the policy, WDL, and tablebase-probed bit across tree resets. Against draft head `fbf3a7e2f27c5c7159309afc35534e0818f15afe`, three fixed-node CPU searches with the flag omitted matched root policy, WDL, visits, and search results bit for bit.

## Staged training and search

Train B with useful one- and two-pass outputs. Predeclare a mix of fixed one- and two-pass batches, and test whether the warm-started one-pass output remains competitive after finetuning. Start with saved, compatible labeled positions, split by whole game. Use identical source data, label semantics, and recorded initialization and seeds. Compare matched data exposure first. Report actual training cost and use equal training budgets for any decision about the full training recipe. Report policy loss and value calibration on a frozen natural holdout, with a second label source where available.

The equal-wall-clock match remains staged. Its two seats need separate UCI arguments and the same fresh-tree policy. `arena_standard.py --mode matched_time` currently shares `--uci-args` across seats. `match_vs_uci.py` accepts separate engine commands. A learned halting head, variable-depth leaves, input recall, and more than two passes are follow-ups.

## Promotion, cost and recovery

Before spending GPU time, register the exact checkpoints, seeds, data hashes, sample sizes, time controls and minimum worthwhile effect. Profile batch-one search and realistic collection batches; do not infer actual latency from block counts. If profiling passes, record fixed-node results at 1, 100 and 256 evaluations separately from the deciding **equal-wall-clock** comparisons. Use paired, color-swapped openings sampled across the book, fixed draw rules and fixed opponents. At equal time, let the ordinary net spend its remaining time on additional nodes. Require a repeatable gain against the matched eight-block control before adopting, and separately check whether the ten-block control buys more for its cost. No launch or promotion is authorized by this draft.

Stop before an arena if legacy parity, checkpoint compatibility, finite-gradient checks, or a predeclared time/memory cap fails. Use independent run directories and sealed checkpoints; failed arms do not replace the live model. A null or imprecise result leaves the current model unchanged. A later size increase requires evidence that it improves equal-time play enough to justify the training cost, not simply that this line reached a plateau.

Prior work: [Stability and Generalization in Looped Transformers](https://arxiv.org/abs/2604.15259) reports chess-puzzle experiments, not engine Elo. [Recurrent-network study on input recall and intermediate supervision](https://arxiv.org/abs/2202.05826) motivates checking input recall and useful intermediate predictions. Neither establishes a DeepFin strength gain.
