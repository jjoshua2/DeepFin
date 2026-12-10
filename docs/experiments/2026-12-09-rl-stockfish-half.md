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

Match effective training batch size **and** accumulation. Pure seats retain
VA's P1 label scheduling and single-PV engine at `--sf-nodes 1` in both arms.
DeepFin's plies in mixed games use the same label path. Stockfish's moves use
their own pool and node budget. Mix only the opponent
in the first arm. Compare at equal completed-game exposure and report equal
compute separately.

## Implementation

The finite collector routes the CPU seat through the existing curriculum
path (`selfplay/stockfish_turn.py`, `within_regret_candidates` and
`_choose_curriculum_opponent_move`). It samples uniformly among legal MultiPV
moves within the specified drop in Stockfish's predicted win score
(`win + draw/2`, not centipawns). Pin a recent CPU-efficient Stockfish
executable by SHA-256 and record its version/options, worker count, node
budget, MultiPV, fixed regret window and tablebase identity. Choose a competitive
window in a separate preflight. Stockfish uses the existing pool with a cold
search for each opponent move. The production binary identity is
`2764e7ef36bee844347586c8025ba81464315352128ef250f8c609f76044a68e`.

For each four doled games per process, two are ordinary self-play and two
use Stockfish, one with DeepFin as each color. The doled index, not the
recycled slot or game completion order, determines assignment. Original
opening and game seed machinery is retained. Both Stockfish arms seal blocks
in game-index order. Each worker plays its assigned slice at the block's
fixed handicap. Resume keeps completed worker slices and replays incomplete
slices from their original openings and seeds. The next network batch waits
for the previous set of Stockfish replies.

The later `--sf-opponent-value-rows` arm keeps outcomes from Stockfish's
perspective at its pre-move positions. These rows pass the shard schema with
a masked policy placeholder and are marked `played_by_stockfish` in the row
sidecar. With policy loss enabled, this arm requires one accumulation step.
The independent resignation flags apply to DeepFin's full searches in mixed
games. Calibrate them with playthrough before using resignation to end games.

Each mixed collect seals `stockfish_opponent.json` with W/D/L and unresolved
games by DeepFin colour, per-move summaries, and the score and handicap of
every block. PV rank and regret exclude legal bestmove fallback replies because
the usable set was empty. Regret histograms use right-inclusive bins of width
0.005 with a separate zero bin. Games resolved by a rule are scored as recorded.
Capped unresolved games are counted separately and have no controller score.

The adaptive arm adds `--sf-opponent-pid` and starts at the calibrated fixed
handicap. It advances the shared controller only at the end of a full scheduled
block. Recipes use the same block size, including the default of 120 Stockfish
games. An undersized last block has a readout and no controller update.
The summary seals the controller state for the next generation. Ordinary doled
Stockfish games carry an explicit eligibility tag, and harvested seeds remain
excluded. `--sf-opponent-pid-nodes` enables the later node stage and defaults off.
Compare the handicap trajectory at similar held scores as an internal strength
signal. Check transfer with the same fixed outside ruler.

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
