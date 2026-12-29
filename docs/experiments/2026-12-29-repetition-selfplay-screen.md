# 2026-12-29 · Does the repetition rule in self-play change what the net learns?

## Registration before training

[Issue #1581](https://github.com/jjoshua2/DeepFin/issues/1581) concerns a position seen once before the root.
A losing player may learn to repeat it even though the opponent can deviate. [UQ](2026-12-23-uci-search-switches.md)
measured a search change on a fixed net (+3.7 Elo, interval −12.1 to +19.5). The
[SLP pilot](2026-12-17-rl-slp-sl-base-scratch-recipe.md) collected with the new rule and evaluated with the old
one. Neither isolates the effect of learning from the new targets.

**Hypothesis.** Training with `in_tree_twofold` improves play against training with `any_twofold`. Change only
the self-play search rule. Keep the game-end rule at threefold. Both nets use the same corrected search in
the arena. The main line, its data and its defaults stay untouched.

**Scope and budget.** CPU screen on DeepFin `263a03ccd6ea7c8efa644f0c4ad009c564234fbe`. The production
checkpoint and opening books are absent. Use the real simple RL collector, trainer and paired arena with the
32-wide one-block test architecture. Disable Stockfish labels, opponents and tablebases. The mandatory unused
engine handle must fail on any label query. No launch on the training host.

- First check the mechanism on held-out histories with a frozen evaluator. Verify that the old search can
  assign a draw to a losing repeat and the new search removes that proof. Stop if this check fails.
- Three matched initializations (1581, 1582, 1583). Each net gets one generation of 128 games, 16 simulations,
  top 8, C scale 1, Q spread floor 2, no tree reuse, root noise 1, 48-ply cap. Use 64 updates of 64 examples
  sampled with replacement at a flat 0.001 learning rate. Confirm identical starting weights within each pair.
- To increase exposure, generate legal queen and rook endings from seed 20261229. Half the starts have a
  four-ply reversible cycle and half have a fresh history. Hold out 96 distinct positions with the same mix,
  shared across seeds. Exclude overlaps by the first four FEN fields. No selection by a search score.
- Each trained pair plays all 96 held-out positions in both colors at 16 simulations with noise off and
  `in_tree_twofold` on both seats. The match cap is 64 plies. No tuning or second look. Allow 20 CPU-host
  minutes for the screen. Restart an interrupted job from the same settings. Missing pairs, missing seeds
  or different initial weights leave the screen unread.

**Decision.** Score a win as 1, draw as ½. Average the corrected arm's scores over colors and seeds per
opening. Resample the 96 openings 20,000 times with seed 1581 and report the percentile 95% interval on
mean score minus 50%. Advance to a full-model trial only if its lower bound exceeds zero and all three
seed scores exceed 50%. The reverse is evidence of harm in this screen. Otherwise the result is inconclusive.
Report the two history subsets and decisive counts descriptively. The interval conditions on these three
initializations. The enriched positions and short training horizon cannot establish production Elo.

## Result

**Inconclusive.** Training with the corrected search scored **51.22%** against the legacy arm.
The paired 95% interval for the difference from 50% is **−0.17 to +2.52 percentage points**.
Only one of the three initializations finished ahead. Neither decision threshold was met.
Keep the existing training default and do not launch a larger run on this evidence.

| Initialization or subset | Wins | Draws | Losses | Corrected score |
|---|---:|---:|---:|---:|
| 1581 | 26 | 159 | 7 | 54.95% |
| 1582 | 24 | 142 | 26 | 49.48% |
| 1583 | 5 | 179 | 8 | 49.22% |
| All | 55 | 480 | 41 | 51.22% |
| Fresh history, all seeds | 30 | 236 | 22 | 51.39% |
| Prior cycle, all seeds | 25 | 244 | 19 | 51.04% |

The lead came entirely from seed 1581. The two other seeds together lost five more games
than they won. Of 576 games, 355 reached the 64-ply limit and were drawn. The remaining
221 ended under the game rules. The tiny networks often failed to convert a material
advantage. These short, deliberately enriched games say little about strength on ordinary
openings. The interval captures variation across openings for these three nets per arm.
It does not cover the uncertainty from choosing new initializations.

### Did the training data change?

The [frozen search tests](../../tests/test_repetition_draw_rule.py) passed before training.
In the losing knight example, the legacy rule gives the repeat over 90% of the policy target
and a draw value. The corrected search gives it less than half and scores the root below −0.5.
Both rules recognize a genuine threefold.

I also compared the first recorded policy target for each of the first 64 concurrent games
per seed, before play diverged. This exploratory check uses total variation distance,
half the sum of absolute differences between the two normalized distributions.

| Starting history | Paired targets | Distance over 0.0001 | Mean distance | Different first moves |
|---|---:|---:|---:|---:|
| Prior cycle | 98 | 54 | 0.00427 | 2 |
| Fresh | 94 | 0 | 0 | 0 |

All 189 pairs with saved root priors had equal priors. The other three fresh starts had no
prior saved on either side. A change in the policy target can be small enough to leave the
played move unchanged. The prevalence here is artificial. An [older audit of played
games](2026-11-19-twofold-repetition-as-proven-draw.md) found that 1.11% of searched
plies played a twofold, which is a different measure from a change in a target.

### Another effect of the same switch

**The rule also changes which stored search values can be reused.** I checked the six
collectors' counters after the readout. No arm reused a played subtree or hit the neural
leaf cache. The separate transposition table still held search results from earlier roots.

| Training rule | Structural hits | Reused values, by seed | Total reused |
|---|---:|---:|---:|
| `any_twofold` | 25,796 | 3,944 / 1,566 / 2,650 | 8,160 |
| `in_tree_twofold` | 30,295 | 0 / 0 / 0 | 0 |

Under the corrected rule, a search value from outside the current root's subtree can
depend on a different repetition history. The [native search](../../chess_anti_engine/mcts/_mcts_tree.c)
rejects such a value even when the position and network input match.
The [donor tests](../../tests/test_repetition_draw_rule.py) check both this exclusion
and valid reuse inside the root. The counters group all context rejections together.
They do not identify which individual moves were affected.

The comparison measures the training effect of the entire switch. To isolate false draws
alone in a future test, restrict both arms to donors inside the current root, then vary
only the terminal rule. Turning off subtree reuse alone does not provide that control.

### What to hold fixed

At the tested revision, the scratch loop could collect with `in_tree_twofold` and then
silently evaluate both seats with `any_twofold` from the training search template.
The [SLP record](2026-12-17-rl-slp-sl-base-scratch-recipe.md) documents that combination.
This comparison bypassed the implicit choice by naming identical search settings for
both arena seats. For a new training comparison, fix `--eval-repetition-draw in_tree_twofold`
in **both** runs and vary only `--repetition-draw`. Keep the game-end rule fixed too.
See the [loop guide](../simple_rl_loop.md) for the handling of existing runs.

### Evidence and reproduction

The registration above was frozen locally before training. Its SHA-256 through the newline
after “production Elo.” was `9826579e4f82b465266ce2a24a8ffbc6ae3f1a68f4a929f4969338371e1cc8bb`.
All six collections completed for 768 self-play games. The legacy collection for seed 1583
was interrupted under memory pressure during a concurrent test suite. I restarted it with
the same settings before its match. No seed or completed pair was dropped or replaced.
The reader checked matched starting tensors, settings, start order, generation and checkpoint
hashes, complete game logs, both colors and identical arena searches. Arena temperature was
0.1. All runs used the CPU build without tablebases or external labels.

[Game scores](source/2026-12-29-repetition-selfplay-screen/games.csv) use zero-based
[opening indices](source/2026-12-29-repetition-selfplay-screen/heldout.txt) with cycles
at odd indices. Half zero has the corrected arm playing White.
[Identities and settings](source/2026-12-29-repetition-selfplay-screen/identities.json)
identify the original scratch checkpoints and logs. The compact [first target comparison](source/2026-12-29-repetition-selfplay-screen/targets.csv)
uses training opening IDs. Full training shards and model files were temporary local data.

Recompute the decision from the saved observations with Python and NumPy, from the repository root.

```sh
S="$PWD/docs/experiments/source/2026-12-29-repetition-selfplay-screen"
python "$S/read.py.txt" --read-csv "$S/games.csv"
```

For a new run, keep that absolute `S` and switch to a clean checkout of the registered
commit. Use the locked CPU environment and freshly built native extensions. The reader
checks the source revision. Use a new temporary directory outside the checkout each time.

```sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_MMAP_THRESHOLD_=131072
RUN=$(mktemp -d)
timeout 1200 python -u "$S/screen.py.txt" "$RUN"
python "$S/read.py.txt" "$RUN" "$RUN/evidence"
python "$S/targets.py.txt" "$RUN" "$RUN/evidence/targets.csv"
```
