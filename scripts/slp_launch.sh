#!/bin/bash
# SLP launcher: the scratch loop's recipe started from the SL base. Record:
# docs/experiments/2026-12-17-rl-slp-sl-base-scratch-recipe.md (read it first; it is the registration).
#
# Steps, each skipped when its output is complete (so a relaunch resumes):
#   1. openings   seeded opening files for the matches            (CPU)
#   2. bench      short collects to pick the collect shape         (GPU; the rule is slp_checks.choose_shape)
#   3. run 1-3    scripts/simple_rl_loop.py run, generations 1-3   (GPU; its own gate, STOP/PAUSE, resume)
#   4. early      generation 3 EMA vs SL base, 800 games, 64 sims  (GPU) + slp_checks.py early (CPU)
#   5. run 4-8    the same loop command with --generations 8       (GPU)
#   6. final      generation 8 EMA vs SL base: 2,000 games at 256 sims, 800 at 64 (GPU) + slp_checks.py final
#
# Required environment (no defaults, so nothing machine-specific is committed):
#   SLP_ROOT     clean detached worktree at SLP_PIN with the native modules built for SLP_GPU_PY
#   SLP_PIN      the full commit SLP_ROOT must be at (this PR's merge commit)
#   SLP_RUN      new output directory outside every checkout and bank
#   SLP_GPU_PY   the CUDA python the loop runs on (the scratch line's)
#   SLP_W_WDL    0.25 or 0.1, chosen by the record's rule before the first launch; pinned at the first launch
#   SLP_SL_BASE  sl_base.pt (sha256 checked)
#   SLP_OPENINGS the opening split directory (train.jsonl / eval.jsonl)
#   SLP_SYZYGY   the production Syzygy pair, colon-separated
#   SLP_SF       the Stockfish binary the scratch line passes as --sf-path
# Stop between steps / at the loop's next stage boundary: touch "$SLP_RUN/loop/STOP" (remove it to resume).
# Pause collects and matches in place: touch "$SLP_RUN/loop/PAUSE".
# Exit codes: 0 done (verdict in $SLP_RUN/verdict.json); 3 registered early stop or no bench shape fits;
#   4 the loop stopped on STOP/PAUSE; 8 a GPU gate refused (relaunch later); 75 STOP before a step;
#   90-97 refusals before any work (see each message); otherwise the failing child's code.
set -euo pipefail
SL_SHA=a39f900c944477c4ecf7f56cf0e1a6dd9486b67e5c2abb00973254e4bb6749b0
DISK_FLOOR_GIB=30
MATCH_SEED=2026121703
for v in SLP_ROOT SLP_PIN SLP_RUN SLP_GPU_PY SLP_W_WDL SLP_SL_BASE SLP_OPENINGS SLP_SYZYGY SLP_SF; do
  [ -n "${!v:-}" ] || { echo "REFUSED: $v is not set"; exit 90; }; done
ROOT=$SLP_ROOT RUN=$SLP_RUN PY=$SLP_GPU_PY
LOOP=$RUN/loop
cd "$ROOT"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
cpu() { CUDA_VISIBLE_DEVICES= "$PY" -I scripts/slp_checks.py "$@"; }
log() { echo "$(date -Is) $*" | tee -a "$RUN/timeline.txt"; }

# ---------------------------------------------------------------- refusals (before anything is written)
[ "$(git rev-parse HEAD)" = "$SLP_PIN" ] || { echo "REFUSED: $ROOT is not at SLP_PIN"; exit 91; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "REFUSED: $ROOT is dirty"; exit 91; }
case "$SLP_W_WDL" in 0.25|0.1) ;; *) echo "REFUSED: SLP_W_WDL must be 0.25 or 0.1"; exit 92;; esac
if [ -e "$RUN/w_wdl" ] && [ "$(cat "$RUN/w_wdl")" != "$SLP_W_WDL" ]; then
  echo "REFUSED: this run was launched with w_wdl $(cat "$RUN/w_wdl")"; exit 92; fi
echo "$SL_SHA  $SLP_SL_BASE" | sha256sum -c --quiet || { echo "REFUSED: SLP_SL_BASE is not the SL base"; exit 93; }
CUDA_VISIBLE_DEVICES= "$PY" -c 'import importlib
for m in ("encoding._features_ext", "encoding._lc0_ext", "encoding._perft_ext", "mcts._mcts_tree",
          "nnue._nnue_ext", "tb._tb_ext"):
    importlib.import_module("chess_anti_engine." + m)' || { echo "REFUSED: native modules not built for $PY"; exit 94; }
case "$RUN" in "$ROOT"*|*/operations/rl-scratch-gumbel-*) echo "REFUSED: SLP_RUN must be a new directory outside ROOT and the bank"; exit 95;; esac
disk_ok() { local free; free=$(df -BG --output=avail "$(dirname "$RUN")" | tail -1 | tr -dc 0-9)
  [ "$free" -ge "$DISK_FLOOR_GIB" ] || { log "DISK: ${free} GiB free < ${DISK_FLOOR_GIB} GiB floor before $1"; exit 96; }; }
stop_check() { [ ! -e "$LOOP/STOP" ] || { log "STOP before $1"; exit 75; }; }

mkdir -p "$RUN" "$LOOP"
[ -e "$RUN/w_wdl" ] || echo "$SLP_W_WDL" > "$RUN/w_wdl"
log "launch pin=$SLP_PIN w_wdl=$SLP_W_WDL launcher=$(sha256sum "$0" | cut -c1-16)"

flags() {  # flags <procs> <concurrency> [games]
  local extra=(); [ $# -ge 3 ] && extra=(--games "$3")
  mapfile -d '' FLAGS < <(cpu flags --sl-base "$SLP_SL_BASE" --openings-dir "$SLP_OPENINGS" --syzygy "$SLP_SYZYGY" \
    --sf-path "$SLP_SF" --w-wdl "$SLP_W_WDL" --procs "$1" --concurrency "$2" "${extra[@]}")
  [ "${#FLAGS[@]}" -gt 40 ] || { log "flags: empty"; exit 97; }; }

# ---------------------------------------------------------------- 1. openings
[ -s "$RUN/openings.json" ] || cpu openings --eval-jsonl "$SLP_OPENINGS/eval.jsonl" --out-dir "$RUN/openings" > "$RUN/openings.json"

# ---------------------------------------------------------------- 2. bench
peak_sampler() { while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; sleep 2; done; }
bench_one() {  # bench_one <procs> <concurrency>
  local k=$1 c=$2 d="$RUN/bench/k${1}_c${2}" rc=0 sampler peak gph
  [ -s "$d/result.json" ] && return 0
  stop_check "bench $k x $c"; disk_ok "bench $k x $c"
  [ ! -e "$d" ] || mv "$d" "$RUN/bench/aborted_$(date +%s)_k${k}_c${c}"
  mkdir -p "$d"
  CUDA_VISIBLE_DEVICES= "$PY" -m chess_anti_engine.utils.gpu_gate --tool slp_bench --device cuda --for-pid $$ \
    > "$d/gate.log" 2>&1 || { log "GATE refused bench $k x $c"; exit 8; }
  flags "$k" "$c" $((2 * k * c))
  peak_sampler > "$d/mem.txt" & sampler=$!
  "$PY" -u scripts/simple_rl_loop.py collect --run-dir "$d/run" --generation 1 "${FLAGS[@]}" > "$d/collect.log" 2>&1 || rc=$?
  kill "$sampler" 2>/dev/null || true
  peak=$(awk '$1 ~ /^[0-9]+$/ && $1 > m {m = $1} END {print (m == "" ? "null" : m)}' "$d/mem.txt")
  gph=$(CUDA_VISIBLE_DEVICES= "$PY" -I -c 'import json,sys; from pathlib import Path; sys.path.insert(0, ".")
from scripts.slp_checks import collect_games_per_hour as f; print(json.dumps(f(Path(sys.argv[1]))))' "$d/run/gen_0001/collect")
  echo "{\"procs\": $k, \"concurrency\": $c, \"rc\": $rc, \"peak_mib\": $peak, \"games_per_hour\": $gph}" > "$d/result.json"
  log "bench $k x $c rc=$rc peak=${peak}MiB games/h=$gph"
  # The bench's generation-0 file is a byte copy of the SL base: remove it once verified as one (disk).
  if echo "$SL_SHA  $d/run/gen_0000/model.pt" | sha256sum -c --quiet 2>/dev/null; then rm -f "$d/run/gen_0000/model.pt"; fi; }
if [ ! -s "$RUN/shape.json" ]; then
  for s in "3 128" "4 96" "4 128"; do bench_one $s; done
  cat "$RUN"/bench/k*_c*/result.json | "$PY" -c 'import json,sys; print(json.dumps([json.loads(l) for l in sys.stdin]))' > "$RUN/bench/results.json"
  if ! cpu shape --results "$RUN/bench/results.json" > "$RUN/bench/shape.json"; then
    bench_one 2 128
    cat "$RUN"/bench/k*_c*/result.json | "$PY" -c 'import json,sys; print(json.dumps([json.loads(l) for l in sys.stdin]))' > "$RUN/bench/results.json"
    cpu shape --results "$RUN/bench/results.json" > "$RUN/bench/shape.json" || { log "no bench shape fits"; exit 3; }
  fi
  mv "$RUN/bench/shape.json" "$RUN/shape.json"
fi
read -r K C < <("$PY" -c 'import json,sys; print(*json.load(open(sys.argv[1]))["shape"])' "$RUN/shape.json")
log "collect shape $K x $C"
flags "$K" "$C"

# ---------------------------------------------------------------- loop
run_to() {  # run_to <generations>
  [ -s "$LOOP/gen_$(printf %04d "$1")/train/manifest.json" ] && return 0
  stop_check "run to $1"; disk_ok "run to $1"
  local rc=0
  "$PY" -u scripts/simple_rl_loop.py run --run-dir "$LOOP" --generations "$1" "${FLAGS[@]}" >> "$RUN/loop.log" 2>&1 || rc=$?
  log "run to $1 rc=$rc"
  [ "$rc" = 0 ] || exit "$rc"; }

match() {  # match <label> <sims> <games> <openings file> <candidate>
  local l=$1 d="$RUN/matches/$1" rc=0
  if [ -s "$d/results.jsonl" ] && [ -e "$d/exit" ] && [ "$(cut -d' ' -f1 "$d/exit")" = 0 ]; then return 0; fi
  stop_check "match $l"; disk_ok "match $l"
  [ ! -e "$d" ] || mv "$d" "$RUN/matches/aborted_$(date +%s)_$l"   # a partial match is replayed, never resumed
  mkdir -p "$d"
  "$PY" -u scripts/arena_standard.py --mode matched_sims --sims "$2" --search-shape training --no-gumbel-noise \
    --compile off --openings-fen "$4" --games "$3" --max-plies 600 --on-max-plies draw --draw-rule threefold \
    --syzygy "$SLP_SYZYGY" --max-concurrent-games 128 --eval-max-batch 4096 --device cuda --seed "$MATCH_SEED" \
    --candidate "$5" --reference "$SLP_SL_BASE" --label "slp_$l" --pause-marker "$LOOP/PAUSE" \
    --games-out "$d/games.jsonl" --pgn-out "$d/games.pgn" --out "$d/results.jsonl" > "$d/arena.log" 2>&1 || rc=$?
  echo "$rc $(date -Is)" > "$d/exit"
  log "match $l rc=$rc $(grep -E '^\[arena\] (score|Elo)' "$d/arena.log" 2>/dev/null | tr '\n' ' ' | cut -c1-160)"
  [ "$rc" = 0 ] || exit "$rc"; }

# ---------------------------------------------------------------- 3-4. generations 1-3, early stop
run_to 3
if [ ! -s "$RUN/early.json" ]; then
  match early64 64 800 "$RUN/openings/early.txt" "$LOOP/gen_0003/train/model_avg.pt"
  rc=0; cpu early --run-dir "$LOOP" --sl-base-sha "$SL_SHA" --openings-dir "$RUN/openings" --matches "$RUN/matches" \
    > "$RUN/early.json.tmp" || rc=$?
  [ "$rc" = 0 ] || [ "$rc" = 3 ] || { log "early check failed rc=$rc"; exit "$rc"; }
  mv "$RUN/early.json.tmp" "$RUN/early.json"
fi
log "early: $(cut -c1-300 "$RUN/early.json")"
if grep -q '"decision": "STOP"' "$RUN/early.json"; then log "registered early STOP"; exit 3; fi

# ---------------------------------------------------------------- 5-6. generations 4-8, final
run_to 8
match final256 256 2000 "$RUN/openings/final.txt" "$LOOP/gen_0008/train/model_avg.pt"
match report64 64 800 "$RUN/openings/report64.txt" "$LOOP/gen_0008/train/model_avg.pt"
cpu final --run-dir "$LOOP" --sl-base-sha "$SL_SHA" --openings-dir "$RUN/openings" --matches "$RUN/matches" > "$RUN/verdict.json"
log "verdict: $(cut -c1-300 "$RUN/verdict.json")"
