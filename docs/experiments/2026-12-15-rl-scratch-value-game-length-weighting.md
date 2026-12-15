# 2026-12-15 · Does weighting the value loss by game help the value head?

**Status: registered, nothing run.** Stage 1 (three offline replays and a held-out screen) is ready to run on an idle
GPU. Stage 2 (a strength match) runs only if the screen reads PROMISING for some arm. Nothing here touches a running
job, a live config or a default: the flag is opt-in and `position` (the default) leaves training bit-identical.

## Question

Does the value head learn better when each game, rather than each position, carries the value loss? Three arms
differ only in the per-row weight on the WDL value term (`--value-game-weighting`):

| Arm | Weight on each usable value row of a game with n such rows | Each game's total value weight |
|---|---|---|
| `position` (control, today's loss) | 1 | n |
| `sqrt` | 1/√n | √n |
| `game` | 1/n | 1 |

n is the number of value rows the whole game contributes to training after every filter (network-turn rows with a
value target, as the trainer counts them), never the count inside a minibatch. The weights are scaled so their mean
over each phase's value rows is exactly 1.0, so on average over a phase the value term's scale and its share against
the policy loss are unchanged. Rows, the policy loss, sampling, optimizer, number of updates and seeds are identical
across arms; only the value term's per-row weight moves.

### The existing cap (`--value-rows-per-game`), an optional fourth arm

The owner asked (2026-12-15) how this compares with the cap from PR #1468, then chose not to run it by default:
`sqrt` is the expected winner, and the cap is close to a noisier `game`. It stays available as an optional arm
(`cap8`, below), not in the default commands.

- **Long games' total.** Above R value rows, `--value-rows-per-game R` gives every game the same total weight, as
  `game` does; at or below R it leaves a game at its full count, as `position` does. So the cap sits between
  `position` and `game`, with its bend at R.
- **Which positions carry it.** `game` spreads a long game's weight over all its positions; the cap puts it on R
  positions chosen by a hash of (game, ply) and drops the rest from the value term (the same R in both presentations).
  With labels correlated within a game the spread version is the less noisy at equal per-game weight; Kish's effective
  row count in the `weights` report measures the difference on the real replay.
- **In VS10's data** its Stockfish games carry 10.0 (wins) to 17.1 (draws) value rows a game, so a cap of 8 bites mildly on almost
  every one, and hard on long self-play games.
- **They cannot stack.** Settings validation refuses `--value-game-weighting` other than `position` together with
  `--value-rows-per-game > 0`, so no arm can correct twice.
- **If the control pinned a cap, the control is the cap.** Stage 0 reads `run_VS3`'s pinned `value_rows_per_game`
  and stops if it is not 0: the three arms as defined would then not share the control's value rows (and the two
  weighting arms would be refused). The records show no cap on the scratch line (arm V's screen tried
  `--value-rows-per-game 8` on one phase and the line kept every row); the check makes that a fact before any GPU time.

## Motivation, and what it does not show

The owner's observation from arm VS10 (one game in ten against handicapped Stockfish, PR #1946): the 52,101 rows of
Stockfish games carried a value-target mean of **−0.166** although DeepFin scored **0.515** in those games, because
losses supply more positions than wins (wins 1,695 games at 10.0 value rows each, losses 1,581 games at 16.2). Counted
by game the mean outcome is about +0.03. That is motivation, not evidence that length bias caused VS10's strength
result: the two numbers are marginal means under two weightings, and VS10's registered mechanism readings found the
value head *less* optimistic than its floor, not more.

The stronger argument for the test is statistical. Positions of one game share one outcome label, so they are far
from independent. [The games-not-rows amendment](2026-11-21-rl-run1-amendment-games-not-rows.md) measured an
intraclass correlation of about 0.6 for the game outcome, a design effect near 63 at 105 rows a game and an effective
sample of about 1.7 positions per game. Under that model the minimum-variance weight per row is 1/(1 + (n − 1)ρ),
which is close to 1/n for long games: today's loss spends most of its value signal on repeating the outcome of the
longest games. Either `sqrt` (a compromise) or `game` could therefore generalise better across games. Either could
also be worse: long games are where late, decisive mistakes and endgames live, and down-weighting them removes
signal the search uses.

**A point to keep in mind when reading:** a scheme trained on game-weighted loss is expected, by construction, to
look better on game-weighted held-out loss. That is why the screen requires the arm not to be worse per position
either, and why only a strength match can nominate a change.

## Departures from, and additions to, the owner's brief

1. **Normalisation is per phase, not over the whole replay.** Each replay window (a training phase) normalises its
   own value rows to mean 1.0. The mean over every presentation in the replay is then also 1.0, and on average over
   a phase the value-loss scale equals the control's. A single batch can sit above or below 1 (under `game`, a batch
   heavy in long-game rows sits below). A single replay-wide constant would let the scale drift between windows with
   their mix of game lengths. The `weights` report gives the replay-wide view. Each window's train-loss columns are
   the weighted loss, so they are not comparable across arms; held-out metrics are.
2. **The replay starts from a checkpoint with its optimizer state.** `simple_rl_loop.py replay` gains
   `--init-checkpoint` (exactly one of it and `--model-config`), so all three arms start from VA50's raw net and
   NAdamW state and replay arm VS10's own collects 51–60. The control `position` arm is therefore close to a re-run of
   VS 51–60's training (not identical: a different seed, and window 1 is generation 51 alone).
3. **The recipe is copied mechanically.** `value_game_weighting_screen.py train-flags` writes the train flags `run_VS3`
   pinned in its `run_config.json`, parses them back and refuses unless every pinned value is reproduced. The three
   flags an arm sets itself are left out.
4. **Game ids and counts are verified, and a mismatch is a refusal, not a warning.** For every source collect and
   every phase: no game id in more than one shard, no repeated (game, ply), shard row counts equal to `games.jsonl`'s
   `rows` for every game, no game id in two window generations, and each phase's train rows hold whole games.
5. **Every held-out metric is reported both row-weighted and game-weighted**, and each arm minus the control is
   computed on the same rows with a game-cluster bootstrap. Groups: all, short / long (split at the median value rows
   per game), length bins, row outcome (the position's own result), game result by opponent, and opponent
   (Stockfish / self-play).
6. **Calibration** is read as expected score (pW − pL) against outcome score, with bias and a ten-bin expected
   calibration error, beside NLL and Brier.
7. **Outcome breakdowns use the label.** Splitting held-out rows by the game's result is a breakdown by the target
   itself; it shows where each arm moved, never a causal reading.

## Stage 0 · CPU: verify the replay and report the weights

Reads only. Refusal of any check stops the experiment before any GPU time.

## Stage 1 · GPU: three replays and the held-out screen

### Settings

- **Code pin:** `main` at or after the merge of the PR that adds `--value-game-weighting` (record the sha at launch),
  in a clean detached worktree with the production extensions built.
- **Start:** `run_VA/loop/gen_0050/train/model.pt` (VA50's raw net with its optimizer state; `run_VS3` started from it).
- **Replay:** `run_VS3/loop/gen_0051/collect` … `gen_0060/collect`, in order. With `--presentations 2`, window k
  trains sources k−1 and k, so window 1 trains generation 51 alone in every arm.
- **Recipe:** `run_VS3`'s pinned train flags (via `train-flags`), plus `--init-optimizer-state checkpoint
  --warmup-steps 0` (as every continuation from a checkpoint) and the arm's `--value-game-weighting`.
- **Seed:** 2026121501 for every arm.
- **Held-out set:** each source's own held-out whole games (`is_holdout_game` at the source's `holdout_frac`), which no
  arm presents.

### Commands

Run on the training host, only when the GPU is idle (`replay` and `eval` both refuse beside a GPU job; nothing here
pauses or interrupts one). `$PY` is the production venv's python. Every output goes to a new directory in the bank.

```bash
B=$HOME/chess-artifacts/operations/rl-scratch-gumbel-20261206
W=$HOME/projects/chess-worktrees/vgw-20261215
O=$B/vgw_20261215
PIN=<sha of main including this PR>

git -C <main checkout> worktree add --detach "$W" "$PIN"
(cd "$W" && "$PY" scripts/build_production_extensions.py)

set -euo pipefail   # any failed step or check below stops the script before GPU time
mkdir -p "$O"
for g in $(seq 51 60); do printf '%s\n' "$B/run_VS3/loop/gen_$(printf %04d "$g")/collect"; done > "$O/sources.txt"
test -f "$B/run_VA/loop/gen_0050/train/model.pt"
test -f "$B/run_VS3/loop/run_config.json"
xargs -n1 test -d < "$O/sources.txt"
echo paths ok

cd "$W"
# Stage 0 (CPU)
"$PY" scripts/value_game_weighting_screen.py train-flags --run-config "$B/run_VS3/loop/run_config.json" --out "$O/flags.txt"
"$PY" scripts/value_game_weighting_screen.py weights --sources-file "$O/sources.txt" --out "$O/weights.json"
mapfile -t FLAGS < "$O/flags.txt"
i=$(printf '%s\n' "${FLAGS[@]}" | grep -nx -- '--value-rows-per-game' | cut -d: -f1 || true)
if [ -n "$i" ] && [ "${FLAGS[$i]}" = 0 ]; then echo "no cap pinned"
else echo "STOP: run_VS3 pinned a value-row cap (amend the record before any arm)"; exit 1; fi

# Stage 1 (GPU): one arm at a time
for arm in position sqrt game; do
  "$PY" scripts/simple_rl_loop.py replay --out-dir "$O/arm_$arm" --sources-file "$O/sources.txt" \
    --init-checkpoint "$B/run_VA/loop/gen_0050/train/model.pt" --seed 2026121501 --device cuda \
    "${FLAGS[@]}" --init-optimizer-state checkpoint --warmup-steps 0 --value-game-weighting "$arm"
done

# The screen: playing nets (deciding), then raw nets (reported)
"$PY" scripts/value_game_weighting_screen.py eval --sources-file "$O/sources.txt" --device cuda --control position \
  --model position="$O/arm_position/model_avg.pt" --model sqrt="$O/arm_sqrt/model_avg.pt" \
  --model game="$O/arm_game/model_avg.pt" --out "$O/eval_avg.json"
"$PY" scripts/value_game_weighting_screen.py eval --sources-file "$O/sources.txt" --device cuda --control position \
  --model position="$O/arm_position/model.pt" --model sqrt="$O/arm_sqrt/model.pt" \
  --model game="$O/arm_game/model.pt" --out "$O/eval_raw.json"
```

**Optional fourth arm, `cap8`** (not run by default): add `--value-rows-per-game 8` to the `weights` command (its
weights are then reported beside the schemes), train it with the same loop body and
`--value-rows-per-game 8` in place of `--value-game-weighting "$arm"`, into `$O/arm_cap8`, and add
`--model cap8="$O/arm_cap8/model_avg.pt"` (or `model.pt`) to each `eval`. It is read by the same rule as the other
arms.

**Duplicate game ids.** Game ids are content hashes, so two identical games share one id (each collect counts them
in `stats.duplicate_game_ids`). The weighting cannot split such rows by game, so `weights` refuses a repeated id
inside a collect (and the replay already refuses one across collects). If stage 0 stops on it, the experiment stops:
the fix is an amendment that names the games, never a silent merge of their rows.

If `run_VS3`'s collects or VA50's checkpoint sit elsewhere than these paths, stop and correct the paths in an
amendment: the sources must be VS 51–60 and the start must be the net `run_VS3` started from (its `run_config.json`
`init_checkpoint`). If the GPU gate refuses, wait; never pass `--allow-busy-gpu`.

### Validity (checked before any verdict; a failure makes the stage INVALID, not a negative result)

- `train-flags` and `weights` exited 0; `weights.json` reads `rows match` for every source; the cap check printed
  `no cap pinned`.
- In each `replay_manifest.json`: `settings_requested` differs between arms only in `value_game_weighting` (absent
  for `position`; with the optional `cap8`, only in `value_rows_per_game`); `realised_differs` is empty in every
  arm, and `flags.value_game_weighting.realised` / `flags.value_rows_per_game.realised` (read off every window's
  train record) equal the arm's setting; `totals.updates` and `totals.rows_presented` are equal across arms;
  `sources` and the init checkpoint's sha256 are equal across arms.
- In every phase's train manifest of the `sqrt` and `game` arms, `summary.value_game_weighting.realised_mean_weight`
  is 1 within 1e-4 (the trainer's own check) and its verification block covers every window generation.
- `eval_avg.json` and `eval_raw.json` report the same `heldout_games` and `heldout_value_rows`.

### Deciding rule (on `eval_avg.json`, the playing nets)

For each arm against `position`, on all held-out value rows, from the game-cluster bootstrap's 95% intervals of the
NLL difference (arm − control):

- **HARMFUL** if the row-weighted lower bound is above +0.002 nat: the arm is resolved worse per position by more
  than the tolerance.
- **PROMISING** if the game-weighted upper bound is below 0 **and** the row-weighted upper bound is below +0.002 nat:
  better per game and not resolved worse per position beyond the tolerance.
- **NEUTRAL** otherwise.

The script prints this word as `screen_verdict`. The +0.002 nat tolerance is a judgment call: small against the
value NLL's spread across generations, large against the bootstrap noise expected on several thousand held-out games.
If more than one arm reads PROMISING, stage 2 takes the one with the smaller row-weighted NLL difference (a tie goes
to `sqrt`, then `game`, then `cap8` if it ran: `sqrt` moves the weights least, and the cap drops rows from the
value term). No arm PROMISING: the flag stays off and this record closes with the readout.

Reported, deciding nothing: the raw nets' screen; Brier, bias and calibration error; every group's paired
differences (short / long, length bins, outcome, opponent); the weight report.

## Stage 2 · gated: a strength match at equal cost

Only if stage 1 names a PROMISING arm X. Arm X and the control trained the same rows with the same number of updates
on the same net, so their training cost is equal; the match plays both at the same simulation count.

- **Primary:** X's playing net against the control's at 256 simulations, `matched_sims` with the training search
  shape, 1,600 games = 800 opening pairs from the loop's unseen evaluation openings (`eval.pgn` in `run_VS3`'s
  openings dir), each opening played with both colours, Syzygy tablebases on, the collect's draw rule.
- **Reported:** the same at 100 simulations, 800 games.
- **Rule:** HELPS if the 256-simulation pentanomial lower 95% bound is above 0; HARM if the upper bound is below 0;
  NOT RESOLVED otherwise. HELPS nominates an in-loop arm (a new record, measured through Stockfish like every recipe
  arm); it does not adopt the setting. Direct matches have disagreed with the Stockfish ruler before (arm VF), so the
  match is a gate, not a strength claim.

```bash
OPEN=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["settings"]["openings_dir"])' "$B/run_VS3/loop/run_config.json")
RULE=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["settings"]["draw_rule"])' "$B/run_VS3/loop/run_config.json")
TB=$("$PY" -m chess_anti_engine.utils.syzygy)   # the production pair; check it lists both dirs
X=sqrt   # or game (or cap8): the arm stage 1 named
for sims_games in 256:1600 100:800; do
  sims=${sims_games%:*}; games=${sims_games#*:}
  "$PY" scripts/arena_standard.py --candidate "$O/arm_$X/model_avg.pt" --reference "$O/arm_position/model_avg.pt" \
    --mode matched_sims --search-shape training --sims "$sims" --games "$games" \
    --openings "$OPEN/eval.pgn" --opening-plies 16 --draw-rule "$RULE" --syzygy "$TB" \
    --device cuda --seed 2026121502 --label "vgw-$X-vs-position-$sims" \
    --out "$O/match_$sims.jsonl" --games-out "$O/match_${sims}_games.jsonl" || break
done
```

Check `openings_dir` and `draw_rule` against `run_VS3`'s config before the run. A relative `openings_dir` is relative
to the main checkout.

## Budget, horizon and recovery

- **Compute (estimates, not measured):** stage 0 a few CPU minutes; stage 1 about 0.3–0.7 GPU-hours per arm (ten
  windows of VS-sized phases) and a few minutes for each screen pass; stage 2, if it runs, about 1–3 GPU-hours.
- **Disk:** three replay output dirs of checkpoints, a few GB in all.
- **Horizon:** one replay of ten generations. A NEUTRAL or HARMFUL screen is conditional on this net, this data and
  this horizon.
- **Recovery:** nothing live is read for writing. A failed or partial replay leaves a dir without
  `replay_manifest.json`; rerun that arm into a new `--out-dir` (the replay refuses an existing one).

## Readout

Not run.
