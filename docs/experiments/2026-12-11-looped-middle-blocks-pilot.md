# DeepFin looped middle-block pilot (draft, not approved to launch)

## Question

At the same move clock, does a matched-trained network that repeats middle blocks 4–5 on every model evaluation play better than the ordinary eight-block network? The ordinary net can spend any time it saves on search. The root-only pilot isolates the effect of repeating the blocks on a fresh root evaluation.

## Control and variants

The `s256x8` VA scratch control has width 256, eight blocks, eight heads, and 16,001,237 parameters. The 11-block design is an older candidate. See the [scratch-loop record](2026-12-06-rl-scratch-gumbel-loop.md).

| Arm | Unique blocks | Executed blocks | Comparison |
| --- | ---: | ---: | --- |
| A | 8 | 8 | Current network shape, trained as a matched control |
| B | 8 | 10 | Repeat the shared blocks 4–5 (one-based) throughout training and play |
| C | 8 | 10 | Future input-recall variant that feeds the pre-loop representation back on the extra pass |
| D | 10 | 10 | Optional same-width depth control with two additional independent blocks and separately measured cost |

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

## What the match records establish

- The shipped single-device UCI path is classic Gumbel with `Topk=32`, `ChunkSims=2048`, `MaxBatch=1024`, `EvalCacheEntries=0`, zero Gumbel noise, temperature 1, and `UseVL=false`. Its descent uses `c_scale=0.025` and `c_visit=50`. The root uses the logarithmic transform with `c_visit_root=900` and `c_scale_root=7`. Compilation defaults to `max-autotune`. [UCI settings](../TCEC_SETUP.md#3-command-lines)
- An older UCI tuning receipt records a 40-game DeepFin self-match at 8,000 simulations with `c_scale` 0.025 versus 0.1. Its full arguments, per-move work, and opening schedule are unavailable in the receipt. [Tuning commit](https://github.com/jjoshua2/DeepFin/commit/12d71bf5a55c186f89e8fb006ad2b0b1523f7301)
- A completed 60+1 baseline used the older compiled R5 PUCT engine with two walkers, gather one, max batch 1024, cache off, and a clock in place of a node quota. The older 30+0.1 Rofchade panel logged 386 DeepFin moves with a median 345 and a maximum 69,078 **engine-reported nodes**. Measured 20k/100k throughput profiles are separate fixed-budget runs. [60+1 baseline](2026-11-14-a39-sf-timed-baseline.md) · [Rofchade receipt](evidence/rl-week-one-20261112/engineering-panel-readout.json) · [Throughput profiles](../search_eval_paths.md#41-measured-on-main-75d063c97-idle-gpu-2026-11-21)
- The planned TCEC setup targets four GPUs. Multiple listed devices normally enable pooled PUCT with virtual loss. `--search-parallel gumbel` selects root-parallel Gumbel. The selected match mode, complete command, checkpoint, clock, and actual visits and evaluations per move for a current four-GPU match remain unverified. [UCI setup](../TCEC_SETUP.md#3-command-lines) · [Search path record](../search_and_encode_paths.md#target-architecture)

## Classic Gumbel root coverage on CPU

Each chunk selects up to `min(Topk, searched legal moves, ceil(chunk simulations / 2))` candidates, with a minimum of two in the nontrivial small-budget case. It ranks by log prior plus configured Gumbel noise and halves the field within that chunk. The next chunk selects candidates again and can reuse the root tree and its accumulated visits. On the same root with noise zero, unchanged priors and legal moves, and enough budget to fill TopK, it starts from the same shortlist. The cached neural root prior thus affects which moves enter every chunk. Search updates the values and visits within that set. An allocated root child can still have zero visits. [Classic native wrapper](../../chess_anti_engine/mcts/gumbel_c.py)

The CPU probe used the real UCI evaluator factory and native search worker at `f6ebb61e6c9a1e80f885a9e7e0a56b4c96c8007b`, with seed 1924, a randomly initialized `s256x8`, two Torch threads, and the compiled C halving revision 3 with room for 64 candidates. It captured the initial shortlist and positive root-child visit deltas for each chunk. A model hook counted actual forwards and submitted rows, including padding. The native dispatch counter also counted non-padding leaf rows in the 1,024-node runs. Each case made one standalone batch-one root forward. The archive includes exact moves, histories, per-chunk deltas, and checkpoint identity. [Probe source](source/2026-12-11-looped-middle-blocks-pilot/root_chunk_probe.py.txt) · [Short runs](source/2026-12-11-looped-middle-blocks-pilot/root_chunks_1024.json) · [Default-chunk runs](source/2026-12-11-looped-middle-blocks-pilot/root_chunks_2048.json)

| Position and settings | Legal | Distinct admitted and visited | Requested / observed visits | Live / submitted leaf rows | Leaf forwards |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived Cheese position, TopK 32, 4 × 256 | 49 | 32 | 1,024 / 1,024 | 1,024 / 1,152 | 20 |
| Closed middlegame, TopK 32, 4 × 256 | 41 | 32 | 1,024 / 1,024 | 1,024 / 1,152 | 20 |
| Archived Ruy Lopez, TopK 32, 4 × 256 | 27 | 27 | 1,024 / 1,024 | 1,024 / 1,232 | 25 |
| Start position, TopK 32, 4 × 256 | 20 | 20 | 1,024 / 1,024 | 1,024 / 1,344 | 25 |
| Kiwipete, TopK 64, 4 × 256 | 48 | 48 | 1,024 / 1,024 | 1,024 / 1,408 | 24 |
| Kiwipete, TopK 32 and seeded noise 1, 4 × 256 | 48 | 48 across chunks | 1,024 / 1,024 | 1,024 / 1,152 | 20 |
| Kiwipete, TopK 32, 16 × 2,048 | 48 | 32 | 32,768 / 32,768 | unrecorded / 38,944 | 81 |
| Closed middlegame, TopK 32, 4 × 2,048 | 41 | 32 | 8,192 / 8,192 | unrecorded / 9,760 | 21 |
| Archived Ruy Lopez, TopK 32, 4 × 2,048 | 27 | 27 | 8,192 / 8,192 | unrecorded / 10,292 | 26 |
| Start position, TopK 32, 4 × 2,048 | 20 | 20 | 8,192 / 8,192 | unrecorded / 10,144 | 21 |

The deterministic wide cases re-admitted the same moves on successive chunks. In the 32,768-visit Kiwipete run the 32 admitted moves finished with 192 to 3,208 visits apiece and the other 16 stayed at zero, including `e1g1`. In the noise control the per-chunk width stayed at 32. Of those 32, 21, 28, and 31 were repeat admissions on chunks 2–4. Eight moves on chunk 3 and nine on chunk 4 received visits after sitting out the previous chunk. The equality of requested nodes, visits, and non-padding leaf rows in the six short cases came from the observed runs. Engine nodes, terminal or cached work, model batches, and padded rows are different counters. These results establish the cap for the measured classic path. Coverage and work at million-node scale and on either multi-GPU search remain unverified.

## Eager all-positions UCI pilot

Use `--no-compile --middle-block-passes 2` on one device for ten block executions on every neural forward. Use `--no-compile --middle-block-passes 1` for the matched one-pass seat. Both use the ordinary root and leaf evaluator, time manager, and tree reuse, including promotion of a searched leaf to the next root. Each seat fixes its pass count before building evaluators and inference caches. Evaluator rebuilds keep that count. The existing root-only flag is mutually exclusive. Both fixed-pass startup flags require eager single-device inference. The all-positions evaluator also refuses compiled-bucket and CUDA graph setup.

CPU UCI tests load a seeded checkpoint and trace the blocks during real native search. Default and explicit one-pass execute 8 blocks at both root and leaves. Root-only two-pass executes 10 and 8. All-positions two-pass executes 10 and 10. The tests compare the dense and legal-policy outputs, keep each seat's results in its own cache, and promote an expanded leaf with either all-positions pass count. CPU compact requests still use the evaluator's existing dense-gather implementation. GPU compact execution and timings remain unverified.

The model, evaluator, UCI and match-driver regression selection passed 1,376 cases with 11 CUDA graph tests skipped. It covered cache and evaluator rebuilding, dynamic relations, the matched legal-policy routes, and the compiled-default UCI smoke. [UCI pilot tests](../../tests/test_uci_looped_root.py)

Three fresh 64-node UCI searches on the start, archived Cheese and archived Ruy Lopez positions matched the prior draft, the current default, and the explicit one-pass mode on reported nodes, depth, move, score and principal variation. [One-pass parity receipt](source/2026-12-11-looped-middle-blocks-pilot/uci_one_pass_parity.json)

The CPU `scripts/match_vs_uci.py` smoke used independent UCI commands, the same initialized checkpoint, `ChunkSims=32`, `MaxBatch=64`, and a common 10 seconds plus 300 ms per move. Its off-clock warmup targeted 32 nodes per seat and recorded 64 and 32 nodes for one- and two-pass respectively. The driver then swapped colors at the same archived Ruy Lopez opening. It recorded four legal moves with 16 reported nodes each and both games hit the two-ply smoke limit. This qualifies the timed entry point and pass-count wiring. [Move log](source/2026-12-11-looped-middle-blocks-pilot/paired_cpu_smoke.csv)

## Prerequisites for an equal-clock match

1. **Freeze the training comparison.** Pin the code, initialization, seeds, optimizer and schedule, data hashes, label semantics, and exposure for both arms. Train A with one pass and B with two passes and supervision after the final executed block. Freeze the natural holdout by whole game before fitting, including source and label versions. Report policy loss, WDL loss and calibration, actual training cost, and a separate wide-position diagnostic. The holdout and trained checkpoints have yet to be selected. The mixed-pass objective, optional untied depth control, input recall, halting head, and variable-depth leaves remain separate follow-ups.
2. **Qualify the intended runtime.** Freeze the target device, runtime/precision, model and evaluator identities, search mode, search parameters, cache/reuse rules, and tablebase coverage. The directly supported comparison is one device with both modes eager. Use off-clock warmups. Trace 8 versus 10 executions on root and leaf calls, verify the distinct settings in the two UCI seat commands, and measure batch-one and representative search batch p50/p95 latency and peak allocated/reserved memory. Get the representative sizes from the target search. Log visits, non-padding and submitted neural rows, calls, elapsed time, and overrun or fallback events. Freeze resource caps with headroom on the intended device before training or clocked evidence.
3. **Freeze the paired match.** An initial clock proposal is 60 seconds plus 1 second per move, anchored to the older timed baseline. Use shared clocks, no fixed nodes, strict clocks and the same adjudication for both seats. Freeze a disjoint opening book, color-swapped schedule, draw and forfeit rules, host budget, and the fixed number of completed pairs before seeing candidate play. Keep root-only and fixed-node tests as diagnostics. `match_vs_uci.py` supports the separate commands and shared clock. [Evaluation protocol](../eval_protocol.md)
4. **Predeclare the threshold and sample.** Proposed worthwhile gain is +20 Elo. Plan a fixed sample from an independent opening-pair variance estimate at the chosen clock and search, targeting a 95% interval half-width of at most 20 Elo near parity. For planning only, the worst-case pair-score variance of 0.25 gives roughly 1,160 pairs under a normal approximation. Use pentanomial pair counts and the two-sided paired interval for the readout. Advance if the estimate reaches +20 Elo and the lower bound clears zero. An upper bound below +20 Elo rules out the proposed worthwhile gain at this setting. Other outcomes are inconclusive under this decision rule.

The next decision is to freeze the intended single-device runtime, holdout, clock and paired sample before authorizing trained checkpoints or profiling. A four-GPU or compiled target first needs a separately qualified fixed-pass runtime. Stop the comparison if parity, gradient checks, measured clock or memory limits, or completion of the predeclared paired sample fails. Keep sealed checkpoints and outputs in isolated run directories.

Prior work: [Stability and Generalization in Looped Transformers](https://arxiv.org/abs/2604.15259) reports chess-puzzle experiments, not engine Elo. [Recurrent-network study on input recall and intermediate supervision](https://arxiv.org/abs/2202.05826) motivates checking input recall and useful intermediate predictions. Neither establishes a DeepFin strength gain.
