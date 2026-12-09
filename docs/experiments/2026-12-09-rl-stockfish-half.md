# RL: 50% CPU Stockfish games

**Draft. Not authorized to launch.** This is a new arm, not a change to the
running chain. No 20% or 80% arm is proposed here.

## Question and comparison

Does replacing half the games with CPU Stockfish opposition improve the next
averaged checkpoint more per measured RTX 5090 hour than the existing
zero-Stockfish-game recipe? More independent finished outcomes and more
outcome-labelled positions per hour are plausible; a CPU bottleneck, smaller
DeepFin search batches, shorter games, or a lower win rate could erase the gain.

Use an existing sealed pure-self-play segment as control only if the same
starting actor, optimizer lineage, opening policy, training schedule, budget,
and artifacts can all be verified. Otherwise register a matched control before
launch. Hold draw/tablebase rules, search, playout caps, collection sampling,
weight averaging, optimizer and value settings fixed. At a common endpoint,
include collection and training GPU time, not just neural search calls. Bank
actual CPU and GPU wall times, game counts by opponent and color, W/D/L, and
retained value and policy rows, including unique games per GPU-hour and censored
games. Compare checkpoint at the largest completed equal-time horizon; do not
select a generation after seeing match scores.

Match effective training batch size **and** accumulation (the mixed policy
arm requires one accumulation step). A historical pure control that used
a different setup is not a matched control. The old pure collector runs
cheap Stockfish label queries even when their loss weights are zero; this
mixed arm skips that unused background label work. During any later approved
preflight, measure label query counts and queue wait separately from CPU
opponent time, and report the difference. An equal-GPU-time win would still
support the complete recipe. Isolating the effect of opponent positions
requires matched label scheduling or evidence that the overhead is negligible.

## Implementation

The finite collector routes the CPU seat through the existing curriculum
path (`selfplay/stockfish_turn.py`, `within_regret_candidates` and
`_choose_curriculum_opponent_move`). It samples uniformly among legal MultiPV
moves within the specified drop in Stockfish's predicted win score
(`win + draw/2`, not centipawns). Pin a recent CPU-efficient Stockfish
executable by SHA-256 and record its version/options, worker count, node
budget, MultiPV, fixed regret window and tablebase identity. Choose a competitive
window in a separate preflight; no adaptive window in the deciding run.
Stockfish uses the existing pool with a cold search for each opponent move.

For each four doled games per process, two are ordinary self-play and two
use Stockfish, one with DeepFin as each color. The doled index, not the
recycled slot or game completion order, determines assignment. Original
opening and game seed machinery is retained. The mixed arm preserves completed
shards after interruption; it restarts unfinished games from their original
indices rather than trying to replay a journal that only records DeepFin
moves. This is not a promise of byte-for-byte identity across different batch
shapes. A run may not change its arm on resume.

On the Stockfish turn, encode the pre-move position without DeepFin search
and keep only the outcome from that side's perspective. The existing
`has_policy` mask excludes the row from policy numerator and denominator;
it is still eligible for value loss. No Stockfish policy/eval teaching target
is created. Existing pure self-play defaults remain unchanged. Mixed mode
requires Syzygy, does not support the experimental resignation rule, and uses
one accumulation step when the policy loss is enabled. No launch profile or
authorization file is included.

## Readout and gate

At 256 simulations, run both checkpoints against the same frozen panel with
paired colors on openings disjoint from training. Include a Stockfish
configuration not used for collection and at least one independently developed
engine, neither tuned against the candidate after play starts. Keep 100
simulations and direct DeepFin play as secondary. Report per-opponent results
and draw rates. Primary statistic: equally weighted difference in match score
across the pinned opponents at equal compute, with a 95% interval clustered by
opening pair (including both models and all opponents in a resample). Convert
to a descriptive Elo margin alongside raw scores. Advance only if the lower
bound is above zero and at least one independent engine is positive without a
resolved loss on another. If the upper bound is at or below zero, stop; otherwise
report unresolved. A favorable result against only the training Stockfish is
not evidence of transfer.

Before launch, freeze actor/optimizer and held-out bundle hashes, node and
window settings, workers, baseline and finite compute limit. Time a short
owner-approved qualification to set that limit and calculate the game count
and detectable margin for the paired matches, without peeking at candidate
strength. Refuse bad hash, failed engine, invalid move or mismatched game
seat; never substitute random play for an illegal engine reply. Park at the
first sealed checkpoint and stop until the precommitted evaluation is read.
