# RL: sibling-ordering term on fast-volume G1's rows, compact plan store (registered, not launched)

Bank `~/chess-artifacts/operations/rl-sibling-compact/` (new, prefix `SC/`; created by the operator). Read only: the
fast-volume bank `FV/` (`rt_G1`, G1's train record, `G1_baked.pt`, its verdict files, `gpu_guard_fv.sh`, the launcher's
definitions) and the value-anchor instruments. Code: the plan store in this PR. Matches at the pin `d08b03adb`.

**Up front:** if the deep-SF ordering reading improves but the 64-sim match does not resolve, the result is reported as
**"value head improved, strength not resolved"**. It is not a strength claim and not a failure of the idea.

## Question and design (one variable)

Does a sibling-ordering value term, trained on the search's ≥ 2-visit root children, make fast-volume G1 stronger at
64 sims?
- **Arm S**: G1's exact recipe plus the term. Same init (SL base), same `rt_G1` rows each once, same seed and order,
  L3 cosine-phase from 9e-6, outcome-only value, no-rescale policy target, then the same recalibration procedure (fit
  vs the SL base, baked). Term flags: `--sibling-loss order --sibling-order-margin 0.0556 --sibling-order-min-dq 0.0203
  --sibling-unit pairs --sibling-rows 128 --sibling-chunk-pairs 64 --w-sibling W --sibling-dir $SC/store`.
- **W**: the step-0 share rule at s = 0.50, measured on G1's recipe at the SL base before launch
  (`sibling_store_probe.py share`, 4 batches: the first 4 updates of the real plan) and sealed into `SC/SHA256SUMS`.
  The rule is w = s/(1−s) × ‖g_WDL(value_wdl)‖ / ‖g_term(w=1)(value_wdl)‖, rounded. The commands read W from
  `SC/share.json`, never by hand.
- **Control**: fast-volume G1 itself, not retrained: `FV/run/G1_baked.pt` by sha256, recorded by the launcher, which
  refuses unless G1's verdict files `FV/run/decision_1.json` and `FV/run/contrast_G1_SL.json` exist.

## Deciding yardstick and rule (pre-committed)

- **Yardstick**: S_baked vs G1_baked at 64 sims, seat-balanced, 6,400 games per seat (12,800), on the proof's openings
  with look seed 2026120101. It uses fv's own `vs` / `contrast_fv.py` (`SC/contrast_S_G1.json → E_arm.elo_ci95`).
- **Rule**: **better** iff LB95 > 0; **damage** iff UB95 < 0; otherwise **not resolved**.
- **Mechanism readings, beside the verdict, not deciding** (S, G1, SL base; revision 7's instruments at the pin, by
  sha256): value-head ordering accuracy vs deep SF 8M on the 2,433 leak-free rl-audit rows (38,705 clear+ pairs), each
  net minus G1 paired by pair, 2,000 game-clustered resamples; 1-ply value regret (`scripts/value_regret.py`, frozen
  set); raw-policy deep-SF regret.
- **Take-effect, from the consumer** (VOID on a miss): S's `metrics.json → summary.sibling` shows pairs > 0 on every
  update, `active_pairs` and `child_positions` counted, `chunk_pairs` 64, w = W and `sidecars.source` =
  `simple_rl_sibling_plan_store`; and S's train-manifest settings equal G1's except `w_sibling` and `sibling_*`.

## Code: the compact store, and why this form

`--plan-store` (`scripts/simple_rl_sibling_pairs.py`) writes design **(iv)**.
- **What it writes**: only the pairs the term reads in this single exact-once phase, in plan order: one Blosc/zstd
  blob per update (about 254 pairs) plus one for the hold-out probe (`simple_rl/sibling_store.py` reader,
  `sibling_store_build.py` builder). The reader maps update i to blob i; a resume needs nothing new.
- **Why (iv) and not (ii)**: (iv) is the smaller reviewed surface. Its builder reuses the materialiser's pass 1 and
  encoder unchanged. Its reader is a decompress, and nothing in the training process encodes boards or switches the
  repetition-plane regime. (ii) would put game replay and C encoding (about 500 children per step) inside the training
  step, plus a process-global encoder regime in the trainer.
- **The cost of (iv)** is that a store fits ONE plan. The trainer therefore refuses it unless the plan digest
  (sha256 of every batch's row keys in served order) computed from the trainer's OWN sampler equals the store's. It
  also refuses a different collect, hold-out split, `--sibling-rows`, unit, a partial store or a changed file. It then
  re-derives every update's pair range from its own batches.
- **Oracle**: `tests/test_simple_rl_sibling_store.py` trains the same phase through `train_generation` from the raw
  sidecar and from the store. Every child tensor, dq and min-visits value of every step and of the probe is
  byte-equal, and the weights are bit-identical. Mutant "the replay never rewinds within a game" fails it (call 2
  differs). Real data (12-01, CPU, not banked): a 40-update store of the pilot collect (bridged moves) vs the banked
  pilot v2 sidecar, by row key: 11,162 pairs (10,138 trained + 1,024 probe), 0 mismatches; 61× smaller than raw.
- **Unchanged**: the raw sidecar path and `--w-sibling 0` (the store is reached only inside `build_sibling_term`). No
  new `TrainerConfig` or `TrainSettings` field.

**Train-sha / match-sha split.** S trains at `TSHA`, the main commit that merges this PR (or a later one passing these
checks); fits, bakes, arenas and instruments run at the pin `d08b03adb`, as G1's did. The match cannot see
training-side code: arenas load only the baked `.pt` files through the pin's `arena_standard.py`, model and encoder.
For the training side, `git diff --quiet d08b03adb $TSHA -- chess_anti_engine/{train,model,encoding,moves,replay,utils}
chess_anti_engine/uci/model_loader.py chess_anti_engine/simple_rl/{collect,common,sibling}.py scripts/simple_rl_loop.py`
must exit 0, and `git diff d08b03adb $TSHA -- chess_anti_engine/simple_rl/learn.py` must equal this PR's `learn.py`
diff. (At main `28baf4e67` the pin→main diff in `chess_anti_engine/` touches only the inference modules,
`mcts/gumbel_c.py`, `selfplay/stockfish_turn.py` and `uci/device_guard.py`; the trainer imports none of them.) So S − G1
carries no trainer-code difference besides the term.

## Pre-launch steps (operator; `TW` = a worktree at `TSHA` with extensions built, `PY` the venv)

```bash
FV=~/chess-artifacts/operations/rl-fast-volume; D=$FV/run; SC=~/chess-artifacts/operations/rl-sibling-compact
SL=~/chess-artifacts/operations/rl-run1-pilot/sl_base.pt
# ARGS = exactly what launch_fv.sh [313a9bdf] train_g 1 passes: "$(cflags 1) $TRAIN $(arm_flags) $(lrflags)"
sib() { echo "--w-sibling $1 --sibling-loss order --sibling-order-margin 0.0556 --sibling-order-min-dq 0.0203 \
  --sibling-unit pairs --sibling-rows 128 --sibling-chunk-pairs 64 --sibling-dir $SC/store"; }
# P1 store (CPU, after retarget_1; --run-seed = G1's --seed, SEED_C1; --seed 0 = the pair seed)
cd $TW && CUDA_VISIBLE_DEVICES= PYTHONPATH=. nice -n 19 ionice -c3 $PY -u scripts/simple_rl_sibling_pairs.py \
  --collect $D/rt_G1/gen_0001/collect --out $SC/store/gen_0001 --plan-store --generation 1 --batch-size 512 \
  --run-seed 2026113041 --sibling-rows 128 --k 2 --min-visits 2 --seed 0 --holdout-frac 0.05 > $SC/store.log 2>&1
# P2 leakage (CPU, numpy): audit game ids vs rt_G1 game ids, and audit inputs vs rt_G1 row x_hash; both must be 0
CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY - $D/rt_G1/gen_0001/collect > $SC/leakage.json <<'PY'
import json, sys, numpy as np, pathlib as p
from chess_anti_engine.simple_rl.collect import generation_shards, shard_row_meta, x_hash
RC = p.Path.home() / "chess-artifacts/operations/rl-claude-20261119"; c = p.Path(sys.argv[1])
P = np.load(RC / "rl-audit/positions.npz")
rows = [int(r) for r in (RC / "search-compose/leakfree_rows.txt").read_text().split()]
ga = {str(P["game_id"][r]) for r in rows}
gc = {str(json.loads(l)["game_id"]) for l in (c / "games.jsonl").read_text().splitlines() if l.strip()}
hc = set(np.concatenate([shard_row_meta(s)["x_hash"] for s in generation_shards(c)]).tolist())
shared_x = sorted({str(P["game_id"][r]) for r in rows if int(x_hash(P["x"][r])) in hc})
print(json.dumps({"audit_rows": len(rows), "shared_game_ids": len(ga & gc), "games_with_shared_inputs": shared_x}))
sys.exit(0 if not (ga & gc) and not shared_x else 1)
PY
# P3 W (CPU fp32, train RAM floor; the first 4 updates of the real plan at the SL base)
cd $TW && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=. nice -n 19 $PY -u scripts/sibling_store_probe.py share \
  $SC/share.json 4 $SL $D/rt_G1 -- $ARGS $(sib 1)
W=$($PY -c "import json; print(json.load(open('$SC/share.json'))['w'])")   # sealed into SC/SHA256SUMS here
# P4 3-update GPU smoke (alone on the card, under the guard): per-update peak; ABORT = peak reserved > 0.85 x total
cd $TW && PYTHONPATH=. $PY -u scripts/sibling_store_probe.py steps $SC/smoke3.json 3 $SL $D/rt_G1 -- $ARGS $(sib $W)
# P5 50-update step time (median wall of updates 6..50; also per-update peaks)
cd $TW && PYTHONPATH=. $PY -u scripts/sibling_store_probe.py steps $SC/steps50.json 50 $SL $D/rt_G1 -- $ARGS $(sib $W)
```

HOLD (the owner decides) on a non-zero exit from P1–P5, a smoke ABORT, or a P5 median step above 1.5 s (revision 6
measured about 0.85 s with the term, about 0.29 s without).

## Launcher `SC/launch_sc.sh` (built by the operator, sha-pinned in `SC/SHA256SUMS` before launch)

It is `launch_fv.sh` [313a9bdf] reduced to S's steps, with these changes:
- **Bank**: `D=$SC`.
- **Guard**: a copy of `gpu_guard_fv.sh` [417ff6c1] as `gpu_guard_sc.sh`, with stage `sc`, this bank (release
  file, guard.log, its own lock), and fv's launch lock taken read-only. Revision 2's idle rule is unchanged: cap 6,144,
  band −512/+1,536, utilisation < 20 %.
- **Preconditions**: refuse unless `decision_1.json` and `contrast_G1_SL.json` exist in `FV/run`; record
  `sha256sum $FV/run/G1_baked.pt` and `$FV/run/rt_G1/gen_0001/collect/manifest.json`; refuse unless P1–P5 passed.
- **Train**, at `TSHA`: `simple_rl_loop.py run --run-dir $SC/arm_S --collect-from $D/rt_G1 --generations 1 $ARGS
  $(sib $W) --snapshot-updates <G1's, from FV/run/plan_G1.json> --pause-marker $SC/STOP`. Then the take-effect and
  same-recipe checks.
- **At the pin**: lib23's `fits` and `bake_arm` with `ARMS=S KC=$SL COLLECT=<fv's>`; `recal_bounds_fv.py` with G1's
  anchor; then `vs $FV/run/G1_baked.pt $SC rSG1 1 2026120101 6400 64 f $SC/S_baked.pt` and `contrast_fv.py 64 --arm S
  --out $SC/contrast_S_G1.json --base $FV/run/G1_baked.pt --look 2026120101 S=<A log>,<B log>`.
- **Then** the three mechanism readings.

## Confounds

1. **One strength, one seed, one generation.** The order form's share is a starting share. It decays as pairs become
   ordered, so "not resolved" cannot separate "no effect" from "too weak or inert". The counters show only whether
   the term was active.
2. **The teacher is the SL base's own 64-sim search** on fast-volume games, at about 7.6 eligible children per root
   (not full-width). A null says nothing about full-width roots, more visits or later generations.
3. **The control was trained separately**, in the proof run. S − G1 carries GPU run-to-run nondeterminism on top of
   the term. That is small against an SE of about 2.6 Elo, but not zero.
4. **Strength vs value-head quality.** An ordering gain on the deep-SF audit set without a 64-sim gain means the value
   head improved where search does not use it. The rule calls that "not resolved" (the statement up front).
5. **Audit-set leakage** against the fast-volume games is checked by P2, by game id and by exact input (`x_hash`, which
   matches only under the same encoding). A position reached with different history would not be caught.

## Cost and recovery

- **CPU**: P1 scaled from the pilot check (pass 1 1,198 s per 762k rows; pass 2 about 0.25 s per update) about 65 +
  20 min for 2.49M rows and 4,860 updates; P3 about 0.2 h with the window loaded as the trainer loads it.
- **GPU, about 4 h**: P4–P5 about 0.1, train about 1.2 (4,860 updates × about 0.85 s), fits and bake about 0.35,
  match about 2, instruments about 0.35.
- **Recovery**: S is a separate run directory and nothing deployed reads it. A crash resumes from S's snapshots; the
  store needs nothing on resume. An OOM is retried at `--sibling-chunk-pairs 32` (memory only, gradient-equivalent).
- **Disk**: about 740 B per pair at the pilot's ratio, so about 1 GB for about 1.23M pairs, on `/`.
