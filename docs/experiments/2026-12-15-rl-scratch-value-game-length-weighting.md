# 2026-12-15 · Does weighting the value loss by game help the value head?

**Registration amended on 2026-12-16, before training.** After merge and Stage 0 verification, Stage 1 runs three offline
replays and a held-out screen on an idle GPU. Stage 2 (a strength match) runs only if the screen reads PROMISING for an arm.
The flag is opt-in and `position` keeps the existing training behavior.

The original Stage 0 command refused four recorded changes on the actual VS3 configuration. This amendment
verifies all ten train manifests before accepting them and pins the raw VA50 initializer through VS51's train
inputs. It also requires complete replay evidence and saves the held-out logits. The arms, seeds, data,
thresholds, tie order and strength rule remain unchanged.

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
over each phase's value rows is 1.0. The weighted loss and gradient can still change. All arms use the same
rows, policy-loss formula, sampling, optimizer, update count and seeds.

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
   own value rows to mean 1.0. The mean over every presentation in the replay is then also 1.0. A single batch can sit
   above or below 1 (under `game`, a batch heavy in long-game rows sits below). A single replay-wide constant
   would let the scale drift between windows with their mix of game lengths. The `weights` report gives the
   replay-wide view. Each window reports its weighted training loss. Use the held-out metrics to compare arms.
2. **Start from VA50's raw model and NAdamW state.** The VS3 loop inherited generation 50. Its run configuration
   has `init_checkpoint: null` because it records the original initialization. The generation 51 train manifest
   binds *both* `init_checkpoint` and `prev_trainer_checkpoint` to the SHA256 of VA50's raw model,
   `9872245ec476ff8c87c1b2dd2e0432ce002e3de75027271aa668340d65da77b1`.
   The replay uses a different seed. Its first window contains only generation 51.
3. **Reconstruct the train recipe from the VS3 seals.** The pinned run has four changes to training flags,
   `snapshot_updates=125`, `value_head_lr_mult=0.25`, `w_wdl=0.25` and `weight_average=tail`.
   `--accept-changes` requires a matching run configuration and the same normalized settings in every train
   manifest from generations 51–60. The replay sets its own weighting, optimizer initialization and warmup.
   Row packing is an unpinned execution option and stays at its default.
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

Use a CPU-only interpreter. Check source order and hashes, the generation 51 initializer, normalized train
settings and the replay source and snapshot schedule. Validate every game count and record the training
weights. Any failed command stops the sequence before the GPU stage.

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

Use a clean, detached worktree at the exact merged commit containing this amendment. Build all six native
extensions for both CPython 3.13 (CPU) and 3.10 (GPU) in that same worktree and verify both sets before
launch, as in the [tied-panel registration](2026-12-16-rl-scratch-tied-panel.md).
Set `W` to that worktree, `PIN` to the full commit, `CPU` to the CPU-only interpreter and `PY` to the production
interpreter. Set `B` to the archival root and `O` to a new absolute output directory. Use a fresh output name
for a new attempt. Keep the bank idle throughout. Neither the run nor these commands pause other jobs.
Run the complete block as a Bash script. A failed check, gate, replay or evaluation exits immediately.

```bash
set -euo pipefail
[[ ! -v CAE_ALLOW_BUSY_GPU && ! -v CAE_GPU_GATE_PASSED && ! -v CAE_GPU_GATE_TEST ]]
: "${W:?}" "${PIN:?}" "${B:?}" "${O:?}" "${CPU:?}" "${PY:?}"
[[ "$W" == /* && "$B" == /* && "$O" == /* ]]
cd "$W"
head=$(git rev-parse HEAD)
changes=$(git status --porcelain)
[[ "$head" == "$PIN" && -z "$changes" ]]
[[ ! -e "$B/STOP_ALL" ]]
mkdir "$O"
arms=(position sqrt game)
cap=0
case "${VGW_CAP8:-0}" in
  0) ;;
  1) arms+=(cap8); cap=8 ;;
  *) exit 2 ;;
esac
CFG="$B/run_VS3/loop/run_config.json"
INIT="$B/run_VA/loop/gen_0050/train/model.pt"
[[ -s "$CFG" && -s "$INIT" ]]
for g in {51..60}; do
  printf -v store '%s/run_VS3/loop/gen_%04d/collect' "$B" "$g"
  [[ -s "$store/manifest.json" && -s "$store/../train/manifest.json" ]]
  printf '%s\n' "$store"
done > "$O/sources.txt"

# Stage 0. The registered mode checks the full plan without training or inference.
"$CPU" scripts/value_game_weighting_screen.py train-flags --run-config "$CFG" \
  --accept-changes --registered-sources "$O/sources.txt" --out "$O/flags.txt"
"$CPU" scripts/value_game_weighting_screen.py weights --registered \
  --sources-file "$O/sources.txt" --value-rows-per-game "$cap" --out "$O/weights.json"
[[ -s "$O/flags.txt" && -s "$O/weights.json" ]]
mapfile -t FLAGS < "$O/flags.txt"

# Stage 1. Never evaluate a partial replay.
for arm in "${arms[@]}"; do
  options=(--value-game-weighting "$arm")
  if [[ "$arm" == cap8 ]]; then options=(--value-rows-per-game 8); fi
  [[ ! -e "$B/STOP_ALL" ]]
  "$PY" scripts/simple_rl_loop.py replay --out-dir "$O/arm_$arm" --sources-file "$O/sources.txt" \
    --init-checkpoint "$INIT" --seed 2026121501 --device cuda "${FLAGS[@]}" \
    --init-optimizer-state checkpoint --warmup-steps 0 "${options[@]}"
  [[ -s "$O/arm_$arm/replay_manifest.json" && -s "$O/arm_$arm/model.pt" && -s "$O/arm_$arm/model_avg.pt" ]]
done

for role in average raw; do
  [[ ! -e "$B/STOP_ALL" ]]
  case "$role" in
    average) model=model_avg.pt; report=eval_avg.json ;;
    raw) model=model.pt; report=eval_raw.json ;;
  esac
  models=()
  for arm in "${arms[@]}"; do models+=(--model "$arm=$O/arm_$arm/$model"); done
  "$PY" scripts/value_game_weighting_screen.py eval --registered "$role" \
    --sources-file "$O/sources.txt" --device cuda --control position \
    "${models[@]}" --out "$O/$report"
  [[ -s "$O/$report" && -s "$O/${report%.json}.npz" ]]
done
```

**Optional fourth arm.** Set `VGW_CAP8=1` before Stage 0 to include `cap8` in the weight report, training,
both evaluations and the same Stage 2 selection rule. The default is three arms. Freeze this choice before
training and keep it unchanged through recovery.

**Duplicate game ids.** Game ids are content hashes, so two identical games share one id (each collect counts them
in `stats.duplicate_game_ids`). The weighting cannot split such rows by game, so `weights` refuses a repeated id
inside a collect (and the replay already refuses one across collects). If stage 0 stops on it, the experiment stops:
the fix is an amendment that names the games, never a silent merge of their rows.

If any path differs, stop and amend this record. A gate refusal requires a later idle opportunity.
The two registered evaluations check the same ordered sources, holdout masks, replay lineage and output
hashes before loading contenders. Unregistered comparisons emit only `exploratory_verdict`.

Each registered report records `logits_sha256` for the adjacent `eval_avg.npz` or `eval_raw.npz`.
Keep these files for independent replay of every metric and interval. They contain all held-out plies in
source and shard order, with zero-based `source`, original `game_id` and `ply`, the network-turn mask
`value`, outcome `target` and a three-column WDL logit array per arm. The deciding rows use `value`.
Check the source identities and reproduce the screen from the retained logits before proceeding to Stage 2.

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

Only if stage 1 names a PROMISING arm X. The replay arms use the same architecture, rows and update count.
Record elapsed costs separately. The match plays both at the same simulation count.

- **Primary:** X's playing net against the control's at 256 simulations, `matched_sims` with the training search
  shape, 1,600 games = 800 opening pairs from the loop's unseen evaluation openings (`eval.pgn` in `run_VS3`'s
  openings dir), each opening played with both colours, Syzygy tablebases on, the collect's draw rule.
- **Reported:** the same at 100 simulations, 800 games.
- **Rule:** HELPS if the 256-simulation pentanomial lower 95% bound is above 0; HARM if the upper bound is below 0;
  NOT RESOLVED otherwise. HELPS nominates an in-loop arm (a new record, measured through Stockfish like every recipe
  arm); it does not adopt the setting. Direct matches have disagreed with the Stockfish ruler before (arm VF), so the
  match is a gate, not a strength claim.

Use the same environment and worktree after the validity checks. VS3 records the threefold rule and an
absolute openings directory. Its split summary gives a 16-ply cap and 4,000 evaluation lines. Use the
recorded tablebase pair. No default challenger is assumed.

```bash
set -euo pipefail
[[ ! -v CAE_ALLOW_BUSY_GPU && ! -v CAE_GPU_GATE_PASSED && ! -v CAE_GPU_GATE_TEST ]]
: "${W:?}" "${PIN:?}" "${B:?}" "${O:?}" "${CPU:?}" "${PY:?}"
cd "$W"
head=$(git rev-parse HEAD)
changes=$(git status --porcelain)
[[ "$head" == "$PIN" && -z "$changes" && ! -e "$B/STOP_ALL" ]]
CFG="$B/run_VS3/loop/run_config.json"
X=$("$CPU" - "$O" "$PIN" "$CFG" <<'PY'
import hashlib, json, sys
from pathlib import Path
from chess_anti_engine.simple_rl.openings import verify_split
from chess_anti_engine.simple_rl.game_weighting import screen_verdict
from chess_anti_engine.utils.syzygy import require_tablebases
out, pin, cfg = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
def require(ok):
    if not ok:
        raise SystemExit("invalid evidence for Stage 2")
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
require(digest(cfg) == "05cb5c2d910b29a95f26476b3ca71fd8a76c1c586c26756412b5d78dc4255c48")
settings = json.loads(cfg.read_text())["settings"]
openings = Path(settings["openings_dir"])
require(openings.is_absolute() and settings["draw_rule"] == "threefold")
require((openings / "manifest.json").is_file())
verify_split(openings, files=("eval.pgn", "summary.json"))
require(json.loads((openings / "summary.json").read_text())["eval_max_plies"] == 16)
require_tablebases(settings["syzygy"])
avg, raw = [json.loads((out / f"eval_{key}.json").read_text()) for key in ("avg", "raw")]
require(avg["registered_role"] == "average" and raw["registered_role"] == "raw")
for key in ("heldout_games", "heldout_value_rows"):
    require(avg[key] == raw[key] > 0)
require(avg["custody"]["split_sha256"] == raw["custody"]["split_sha256"])
require(avg["custody"]["presentations"] == raw["custody"]["presentations"])
cap = json.loads((out / "weights.json").read_text())["value_rows_per_game_cap"]
require(cap is None or cap["r"] == 8)
challengers = ["sqrt", "game"] + (["cap8"] if cap else [])
for report, role in ((avg, "avg"), (raw, "raw")):
    require(report["logits_sha256"] == digest(out / f"eval_{role}.npz"))
    require(report["custody"]["evaluator"] == {
        "git": {"sha": pin, "dirty": False}, "device": "cuda", "gate": "OK", "batch": 1024, "seed": 0, "bootstrap": 2000})
    require(set(report["custody"]["arms"]) == {"position", *challengers})
    require(set(report["paired_vs_control"]) == set(challengers))
    require(report["screen_verdict"] == {
        x: screen_verdict(report["paired_vs_control"][x]["all"]) for x in challengers})
for label in ["position", *challengers]:
    arm = out / f"arm_{label}"
    for report, filename in ((avg, "model_avg.pt"), (raw, "model.pt")):
        require(report["custody"]["git"]["sha"] == pin)
        info = report["custody"]["arms"][label]
        require(info["replay_sha256"] == digest(arm / "replay_manifest.json"))
        require(info["model_sha256"] == digest(arm / filename))
choices = [x for x in challengers if avg["screen_verdict"][x] == "PROMISING"]
if choices:
    print(min(choices, key=lambda x: avg["paired_vs_control"][x]["all"]["nll"]["row_weighted"]["diff"]))
PY
)
if [[ -n "$X" ]]; then
  OPEN=$("$CPU" -c 'import json,sys; print(json.load(open(sys.argv[1]))["settings"]["openings_dir"])' "$CFG")
  RULE=$("$CPU" -c 'import json,sys; print(json.load(open(sys.argv[1]))["settings"]["draw_rule"])' "$CFG")
  TB=$("$CPU" -c 'import json,sys; print(json.load(open(sys.argv[1]))["settings"]["syzygy"])' "$CFG")
  [[ -s "$OPEN/eval.pgn" && "$RULE" == threefold && -n "$TB" ]]
  for sims_games in 256:1600 100:800; do
    sims=${sims_games%:*}
    games=${sims_games#*:}
    [[ ! -e "$B/STOP_ALL" && ! -e "$O/match_$sims.jsonl" && ! -e "$O/match_${sims}_games.jsonl" ]]
    PYTHONPATH="$W" "$PY" scripts/arena_standard.py --candidate "$O/arm_$X/model_avg.pt" --reference "$O/arm_position/model_avg.pt" \
      --mode matched_sims --search-shape training --sims "$sims" --games "$games" \
      --openings "$OPEN/eval.pgn" --opening-plies 16 --draw-rule "$RULE" --syzygy "$TB" \
      --device cuda --seed 2026121502 --label "vgw-$X-vs-position-$sims" \
      --out "$O/match_$sims.jsonl" --games-out "$O/match_${sims}_games.jsonl"
  done
fi
```

## Budget, horizon and recovery

- **Compute (estimates, not measured):** stage 0 a few CPU minutes; stage 1 about 0.3–0.7 GPU-hours per arm (ten
  windows of VS-sized phases) and a few minutes for each screen pass; stage 2, if it runs, about 1–3 GPU-hours.
- **Disk:** three replay output directories by default, four with the cap. Allow about 10 GiB
  or 14 GiB respectively before scratch files and any failed attempts, using the
  [297 MiB per generation measurement](2026-12-12-rl-scratch-gumbel-larger-net-vl.md)
  and an allowance for initial and final copies.
- **Horizon:** one replay of ten generations. A NEUTRAL or HARMFUL screen is conditional on this net, this data and
  this horizon.
- **Recovery.** Keep all failed artifacts. A partial replay has no `replay_manifest.json`. Restart only the
  missing arm in a fresh directory after rechecking the same pins. Supply its actual output directory to both
  registered evaluations and the match checks. Never append to a partial match or reuse an invalid report.

## Readout on 2026-12-16

**Keep position weighting.** Square-root weighting was **NEUTRAL** and equal-game weighting was **HARMFUL** on this screen. Neither qualified for the direct match. Stage 2 therefore did not run. No playing-strength comparison follows from these loss measurements.

### Deciding comparison

All three replays started from the same VA50 model and optimizer state. The playing nets are tail averages. The held-out set contained 42,753 value rows from 1,920 games. Each entry below is the difference in WDL negative log likelihood from position weighting in nats, with the paired 95% interval from 2,000 whole-game resamples. Lower is better.

| Arm | Per game | Per position | Decision |
|---|---|---|---|
| sqrt | −0.000326 [−0.001453, +0.000750] | +0.001336 [+0.000221, +0.002422] | NEUTRAL |
| game | +0.000706 [−0.001541, +0.002894] | +0.004500 [+0.002242, +0.006891] | HARMFUL |

The square-root estimate favored the challenger per game, but its upper limit crossed zero. Its per-position interval excluded zero in the unfavorable direction and straddled the +0.002 harm threshold. Both conditions for PROMISING failed. Equal-game weighting exceeded the harm threshold even at its lower limit. The raw checkpoints gave the same two classifications. Their per-position differences were +0.002448 and +0.008392.

### Why the aggregate changed

Both challengers performed better on short games and worse on long games. The short and long groups split at the held-out median of 22 usable value rows per game. The following per-position comparisons are descriptive. The last group is a subset of the preceding one.

| Usable rows per game | Games | Positions | sqrt minus position | game minus position |
|---|---:|---:|---:|---:|
| Up to 22 | 1,005 | 15,655 | −0.002288 | −0.003580 |
| Over 22 | 915 | 27,098 | +0.003429 | +0.009167 |
| 41–80 | 63 | 2,981 | +0.012969 | +0.030833 |

Across all ten training sources there were 797,369 usable rows in 36,467 games. The weighted mean outcome on Stockfish rows moved from −0.162 to −0.069 and +0.034. Even with that shift, held-out Stockfish per-position NLL changed by +0.001124 and +0.004410. Both intervals included zero. These estimates use only 203 opponent games. Outcome strata condition on the label. No causal claim about game length or individual moves follows.

| Weight | Kish effective train rows | Game NLL | Position NLL | Position Brier | Score bias | Score ECE |
|---|---:|---:|---:|---:|---:|---:|
| position | 797,369 | 0.641566 | 0.661719 | 0.388691 | +0.009974 | 0.015495 |
| sqrt | 761,626 | 0.641240 | 0.663054 | 0.389261 | +0.010680 | 0.016794 |
| game | 615,390 | 0.642272 | 0.666218 | 0.390662 | +0.013185 | 0.022150 |

Bias and ten-bin ECE use the per-position expected outcome score. The Kish counts describe weight concentration across the pooled training sources, without correcting for correlations within games. Actual weighting normalized each training phase separately.

### Verification and cost

The clean producer revision was `35cdeb620dfd9ec7160644845a917ddfb4a116f2`. The three arms shared ten ordered windows. Each arm made 1,513,751 presentations and 2,963 updates. No cap was pinned or tested. All source counts matched. The held-out split SHA256 was `b73b40077751ed1e9dfe55601149fe2188ac9e5d2a43a33bf7e6c7c7eb0c0a53`. The independent audit checked source trees, checkpoint hashes, every presentation ledger, augmentation metadata, optimizer continuity, phase weights and retained row identities. It reproduced the all-row and all-game metrics, bootstrap intervals and empty selection from both sets of saved logits. Individual mirror draws were not logged.

| Replay | Whole GPU job (s) | Train stages (s) | Trainer clock (s) |
|---|---:|---:|---:|
| position | 1,353.28 | 1,085.41 | 535.06 |
| sqrt | 1,419.69 | 1,142.72 | 545.41 |
| game | 1,362.01 | 1,091.36 | 545.70 |

These clocks are nested. The two evaluations took 122.78 and 123.72 seconds. The five fresh GPU admissions succeeded without retries. Total GPU job time was **1.2171 h**, including host work. The full sequence took 1.2449 h including CPU checks. Inter-job gaps after the first GPU launch were 0.02–0.03 seconds. No kernel occupancy measurement was made. One sequential run per arm cannot establish a throughput difference.

[Independent result and timing](results/2026-12-16-rl-scratch-vgw/Result.json) and [complete group metrics and paired differences](results/2026-12-16-rl-scratch-vgw/Groups.json) accompany the sealed raw evidence. The private audit `analysis_vgw_verdict_20261216` includes the input list, three replay manifests, all five admission logs, both sets of logits and the independent reader. Its SHA256SUMS digest is `d7394e738523a6ca84f76284a4a80aab3c73433e773b21d64862f14ac51963da`. These conclusions apply to this checkpoint, data and ten-window horizon.
