# RL: Variable share of CPU Stockfish games

**Draft. Not authorized to launch** (the registered arm is its own record). The proposed training arm assigns about 10% of games to Stockfish.

## Question and comparison

Does replacing one in ten games with CPU Stockfish opposition improve the next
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
their own pool and node budget. The fixed-handicap arm leaves value rows,
adaptive difficulty and resignation off. Compare at equal completed-game
exposure and report equal compute separately.

## Implementation

The finite collector routes the CPU seat through the existing curriculum
path (`selfplay/stockfish_turn.py`, `within_regret_candidates` and
`_choose_curriculum_opponent_move`). At zero regret it plays the engine's
legal UCI `bestmove`, including when several PVs have the top WDL score.
At positive regret it samples uniformly among all legal MultiPV moves
within the specified drop in Stockfish's predicted win score
(`win + draw/2`), including every PV tied at the top. Pin a recent CPU-efficient Stockfish
executable by SHA-256 and record its version/options, worker count, node
budget, MultiPV, fixed regret window and tablebase identity. Choose a competitive
window in a separate preflight. Stockfish uses the existing pool with a cold
search for each opponent move. The production binary identity is
`2764e7ef36bee844347586c8025ba81464315352128ef250f8c609f76044a68e`.

The opponent is off by default. `--sf-opponent-one-in N` takes an integer
`N >= 1`. Each process plays groups of `2N` doled games. The final two games
in each group use Stockfish, first with DeepFin as White and then as Black.
Each process needs a positive multiple of `2N` games. For example, 3,840
games across six processes gives 640 per process, a multiple of 20 at
`N=10`. `--sf-opponent-half` is an alias for `--sf-opponent-one-in 2`.
The mixed collector uses the existing opening sampler and
per-game RNG seeding. In the parity check, pure-game rows matched the
switches-off run on every shared field while no opening repeated within a
process. The C search shares a transposition table across games in each
worker's play batch. Turning an earlier game into a Stockfish game can leave
a position unsearched by the net, so a pure game can take a different path
when it reaches that opening again. In the independent review, game index 13
diverged on its first move.

Stockfish collects seal blocks in game-index order. The driver interleaves
whole `2N`-game groups across processes to assign generation game indices.
A block of `B` Stockfish games covers `B * N` consecutive indices. A positive,
even `--sf-opponent-block-games B` keeps block edges on group boundaries, so
every process receives complete groups even when the block is uneven across
processes. The final block can contain fewer groups. Each worker plays its
assigned slice at the block's fixed handicap. With multiple collect processes,
every block spawns fresh workers. With one, the driver runs the block inline.
Both paths reload the actor and build a fresh search tree and transposition
table every block. The number of collect processes is part of the arm. It
changes the opening slices, per-game RNG streams and shared search state, and
one process and two processes produced different trajectories. Mixed mode
disables the game journal. After a kill, resume keeps completed worker-blocks
and replays each incomplete worker-block in full from its assigned openings
and seeds. The next network batch waits for the previous set of Stockfish
replies. DeepFin rows in Stockfish games carry the existing `sf_played_*`
fields when a Stockfish reply was recorded.

The later `--sf-opponent-value-rows` arm keeps outcomes from Stockfish's
perspective at its pre-move positions. These rows pass the shard schema with
a masked policy placeholder and are marked `played_by_stockfish` in the row
sidecar. With policy loss enabled, this arm requires one accumulation step.
The independent resignation flags apply to DeepFin's full searches in mixed
games. Calibrate them with playthrough before using resignation to end games.

`--sf-opponent-no-train-rows` keeps the same games, move observations and
controller inputs while dropping every row from games against Stockfish.
The game receipts report zero written rows for those games.
Compare it with the switch off to test the contribution of training on those
games at a fixed share. The switch defaults off and is mutually exclusive
with `--sf-opponent-value-rows`.

At every enabled share, generation and block meters in `stockfish_opponent.json` report
Stockfish games assigned, finished (including capped games) and unresolved,
DeepFin W/D/L by colour, and realized move rank and regret. Each block records
regret, nodes and MultiPV. The generation lists the distinct handicaps it used.
Read the per-block measurements under `blocks[].meter`. The existing block
`score` still uses the games eligible for the controller.
Meter score is the mean over resolved games, with scores 1, ½ and 0 for DeepFin
wins, draws and losses. Its standard error is the sample standard deviation
of those per-game scores divided by the square root of their count. The
standard error is null below two resolved games and the score is null at zero.
This is a descriptive game-level estimate. PV rank is by win score, with ties
sharing rank. PV rank and regret use played moves within the usable PV set.
Regret histograms use right-inclusive bins of width 0.005 with
a separate zero bin. The same schema applies whether the collect retains or
drops training rows from Stockfish games.

The adaptive arm adds `--sf-opponent-pid` and starts at the calibrated fixed
handicap. It advances the shared controller only at the end of a full scheduled
block. For 3,840 games at one in ten, set `--sf-opponent-block-games 384` for one
worker round and one observation per generation. This removes the extra worker
startup and drain rounds. Collect wall time still needs measurement. The
collector default is 120 Stockfish games, and an undersized last block has a
readout and no controller update. Ordinary doled Stockfish games carry an
explicit eligibility tag, and harvested seeds remain excluded.

The draft one-block settings are `--sf-opponent-pid-max-step 0.04`,
`--sf-opponent-pid-ema-alpha 1.0` and `--sf-opponent-pid-emergency-ease-step 0.02`,
for an arm whose starting regret comes from a calibration.
`python -m scripts.simulate_stockfish_block_pid` compares ten generations per
seed on 200 seeds, using Elo-logistic synthetic scores, 30% draws at balance,
0/5/10 Elo growth per generation, 50/150/400 Elo per 0.1 regret, and starts at
balance and 0.1 on either side. Averaged over all 27 scenarios, mean absolute
generation score error was 12.34 percentage points at one block with legacy
dynamics, 7.39 at 0.04 / 1.0 / 0.02 and 7.30 at 0.08 / 1.0 / 0.02; four blocks
with legacy dynamics gave 5.49. Two thirds of those scenarios start 0.1 away
from balance, which is what a larger step is good at. The independent review
stratified the same model and seeds by start: within 0.05 of balance the error
was 4.05 points at step 0.04 against 4.57 at 0.08, and with the start drawn
from a modelled seven-cell calibration (192 games per cell) 3.22 against 3.71,
with 2.4% against 5.4% of generations more than 10 points off. At 400 Elo per
0.1 regret a 0.08 step from an exact start left 13% of generations more than
10 points off. Step 0.04 still recovers a missed calibration faster than the
legacy step. A wider emergency step (0.04) helps too-hard starts but one false
trigger then costs about 6 points over the next three generations against
about 4; at step 0.08 the emergency branch pre-empting a larger fitted ease is
a controller limitation to fix in code rather than tune around. No one-block
setting tracks well from a start 0.1 off on the steepest slope: calibrate the
initial regret against the frozen actor before using this recipe.

The summary seals the controller state for the next generation and records
the three effective tuning values (`regret_max_step`, `ema_alpha`,
`regret_emergency_ease_step`) in every controller collect, defaults included
(0.01, 0.03 and 0.01). The emergency increment
applies when raw score plus 1.5 standard errors falls below target and is
limited by the max step. `--sf-opponent-pid-nodes` enables the later node stage
and defaults off. Compare the handicap trajectory at similar scores as an
internal strength signal. Check transfer with the same fixed outside ruler.

## Fixed-handicap calibration

Use one frozen actor, one opening split, the same seed and actor search
settings for the whole sweep. Set `PYTHON` to the collector interpreter,
`FROZEN_ACTOR` to its input checkpoint, `OPENINGS_DIR` to a split with
`train.jsonl`, and `CAL_ROOT` to the destination for the five runs. Supply
the pinned `STOCKFISH`, its `STOCKFISH_SHA256`, and the full `SYZYGY` path
list. Set `SIMS`, `TOPK` and `BOOK_MIX` to the arm's intended settings and
`CPU_SET` to the CPU affinity for the calibration.

The command is the smoke-test shape: four games per cell. A registered
calibration sets its own grid, games per cell and openings in its record.

```bash
(
set -e
for regret in 0.0 0.05 0.1 0.2 0.4; do
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    nice -n 19 taskset -c "$CPU_SET" "$PYTHON" scripts/simple_rl_loop.py collect \
    --run-dir "$CAL_ROOT/regret-$regret" --generation 1 \
    --init-checkpoint "$FROZEN_ACTOR" --openings-dir "$OPENINGS_DIR" \
    --device cpu --threads 1 --seed 42 --games 4 --collect-procs 1 \
    --concurrency 2 --sims "$SIMS" --topk "$TOPK" --max-plies 450 --book-mix "$BOOK_MIX" \
    --syzygy "$SYZYGY" --sf-path "$STOCKFISH" --sf-opponent-sha256 "$STOCKFISH_SHA256" \
    --sf-opponent-one-in 1 --sf-opponent-no-train-rows --sf-opponent-block-games 4 \
    --sf-opponent-regret "$regret" --sf-opponent-nodes 5000 \
    --sf-opponent-multipv 40 --sf-opponent-workers 1
done
)
```

The `collect` subcommand seals the game receipts, empty shard directory and
`stockfish_opponent.json` under each run's `gen_0001/collect`. The manifest
records zero rows and zero shards. Both colours play Stockfish. Omitting
`--sf-opponent-pid` keeps regret fixed. At zero regret the calibration plays
the engine's legal UCI `bestmove`, including when several PVs tie in WDL.
Use the zero cell to measure score against the pinned 5,000-node,
MultiPV 40 engine. Use the other cells to bracket .50 and increase the even
game count as needed for a useful precision. Report unresolved counts along
with each score.

## CPU budget for a one-in-ten generation

The proposed arm uses `--sf-opponent-nodes 5000 --sf-opponent-multipv 40`.
At 68.5 replies per Stockfish game and 85 ms per reply, 384 Stockfish games
require 26,304 replies and 37.26 core-minutes. Six single-thread engines take
6.21 minutes under ideal utilization. The six-process setting that fits
under a six-minute budget is `--sf-opponent-workers 2` (12 engines, 3.11
minutes of ideal reply work). Actual generation wall time also includes
worker startup, labels, network play and synchronization between replies.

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
