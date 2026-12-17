#!/bin/bash
# SLP launcher: the scratch loop's recipe started from the SL base. Record:
# docs/experiments/2026-12-17-rl-slp-sl-base-scratch-recipe.md (read it first; it is the registration).
#
# Steps, each skipped when its output is complete (so a relaunch resumes):
#   1. openings   seeded opening files for the matches            (CPU)
#   2. bench      short collects to pick the collect shape         (GPU; the rule is slp_checks.choose_shape)
#   3. gen 1-3    scripts/simple_rl_loop.py run, ONE generation per call, so every collect starts in a fresh
#                 driver as the bench's did (the driver keeps its training memory otherwise)
#   4. early      generation 3 EMA vs SL base, 800 games, 64 sims  (GPU) + slp_checks.py early (CPU)
#   5. gen 4-8    as step 3
#   6. final      generation 8 EMA vs SL base: 2,000 games at 256 sims, 800 at 64 (GPU) + slp_checks.py final
# Every GPU step (each bench collect, each generation, each match) first passes a fresh GPU gate with the card
# visible; a refusal exits 8 and nothing has started. The loop and the arena also gate themselves.
#
# Required environment (no defaults, so nothing machine-specific is committed):
#   SLP_ROOT     clean detached worktree at SLP_PIN with the native modules built for SLP_GPU_PY
#   SLP_PIN      the full commit SLP_ROOT must be at (this PR's merge commit)
#   SLP_RUN      new output directory (absolute) outside every checkout and bank
#   SLP_GPU_PY   the CUDA python the loop runs on (the scratch line's)
#   SLP_W_WDL    0.25 or 0.1, chosen by the record's rule before the first launch; pinned at the first launch
#   SLP_SL_BASE  sl_base.pt (sha256 checked)
#   SLP_OPENINGS the opening split directory (train.jsonl / eval.jsonl)
#   SLP_SYZYGY   the production Syzygy pair, colon-separated
#   SLP_SF       the Stockfish binary the scratch line passes as --sf-path
# STOP: touch "$SLP_RUN/loop/STOP". The loop stops at its next stage boundary, the launcher before its next step
#   (exit 4 or 75); remove it and relaunch to continue.
# PAUSE: touch "$SLP_RUN/loop/PAUSE". A collect or match holds in place; at a stage boundary the loop exits and the
#   launcher waits, polling, then continues by itself once the file is removed. No relaunch is needed.
# Exit codes: 0 done (verdict in $SLP_RUN/verdict.json); 3 registered early stop; 4 the loop stopped on STOP;
#   8 a GPU gate refused (relaunch later); 75 STOP before a step; 78 no bench shape fits; 82 test stubs misused;
#   90-97 refusals before any work (see each message); otherwise the failing child's code (a failed bench shape
#   or match is moved aside and replayed on relaunch).
set -euo pipefail
SL_SHA=a39f900c944477c4ecf7f56cf0e1a6dd9486b67e5c2abb00973254e4bb6749b0
DISK_FLOOR_GIB=30
MATCH_SEED=2026121703
PAUSE_POLL_S=${SLP_PAUSE_POLL_S:-30}
for v in SLP_ROOT SLP_PIN SLP_RUN SLP_GPU_PY SLP_W_WDL SLP_SL_BASE SLP_OPENINGS SLP_SYZYGY SLP_SF; do
  [ -n "${!v:-}" ] || { echo "REFUSED: $v is not set"; exit 90; }; done
case "$SLP_RUN" in /*) ;; *) echo "REFUSED: SLP_RUN must be an absolute path"; exit 95;; esac
ROOT=$SLP_ROOT RUN=$SLP_RUN PY=$SLP_GPU_PY
LOOP=$RUN/loop
# The GPU entry points. tests/test_slp_launch.py replaces them with neutrally named stubs; that is honoured only
# when the stub directory says so, and then the SL base digest is the stub's.
GATE_DIR=scripts
LOOP_CMD=("$PY" -u scripts/simple_rl_loop.py)
ARENA_CMD=("$PY" -u scripts/arena_standard.py)
SMI=nvidia-smi
NATIVE_CHECK=1
if [ -n "${SLP_TEST_STUBS:-}" ]; then
  [ -e "$SLP_TEST_STUBS/STUBS_ONLY" ] || { echo "REFUSED: SLP_TEST_STUBS without its marker"; exit 82; }
  GATE_DIR=$SLP_TEST_STUBS LOOP_CMD=("$SLP_TEST_STUBS/loop_stub") ARENA_CMD=("$SLP_TEST_STUBS/pairs_stub")
  SMI=$SLP_TEST_STUBS/smi_stub SL_SHA=$(cat "$SLP_TEST_STUBS/sl_sha") NATIVE_CHECK= DISK_FLOOR_GIB=0
fi
cd "$ROOT"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
cpu() { CUDA_VISIBLE_DEVICES= "$PY" -I scripts/slp_checks.py "$@"; }
log() { echo "$(date -Is) $*" | tee -a "$RUN/timeline.txt"; }
SAMPLER=
stop_sampler() { if [ -n "$SAMPLER" ]; then kill "$SAMPLER" 2>/dev/null || true; wait "$SAMPLER" 2>/dev/null || true; fi; SAMPLER=; }
trap stop_sampler EXIT
trap 'stop_sampler; exit 143' TERM INT HUP

# ---------------------------------------------------------------- refusals (before anything is written)
[ "$(git rev-parse HEAD)" = "$SLP_PIN" ] || { echo "REFUSED: $ROOT is not at SLP_PIN"; exit 91; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "REFUSED: $ROOT is dirty"; exit 91; }
case "$SLP_W_WDL" in 0.25|0.1) ;; *) echo "REFUSED: SLP_W_WDL must be 0.25 or 0.1"; exit 92;; esac
if [ -e "$RUN/w_wdl" ] && [ "$(cat "$RUN/w_wdl")" != "$SLP_W_WDL" ]; then
  echo "REFUSED: this run was launched with w_wdl $(cat "$RUN/w_wdl")"; exit 92; fi
echo "$SL_SHA  $SLP_SL_BASE" | sha256sum -c --quiet || { echo "REFUSED: SLP_SL_BASE is not the SL base"; exit 93; }
if [ -n "$NATIVE_CHECK" ]; then
  CUDA_VISIBLE_DEVICES= "$PY" -c 'import importlib
for m in ("encoding._features_ext", "encoding._lc0_ext", "encoding._perft_ext", "mcts._mcts_tree",
          "nnue._nnue_ext", "tb._tb_ext"):
    importlib.import_module("chess_anti_engine." + m)' || { echo "REFUSED: native modules not built for $PY"; exit 94; }
fi
case "$RUN" in "$ROOT"*|*/operations/rl-scratch-gumbel-*) echo "REFUSED: SLP_RUN must be a new directory outside ROOT and the bank"; exit 95;; esac
disk_ok() { local free; free=$(df -BG --output=avail "$(dirname "$RUN")" | tail -1 | tr -dc 0-9)
  [ "$free" -ge "$DISK_FLOOR_GIB" ] || { log "DISK: ${free} GiB free < ${DISK_FLOOR_GIB} GiB floor before $1"; exit 96; }; }
stop_check() { [ ! -e "$LOOP/STOP" ] || { log "STOP before $1"; exit 75; }; }
wait_pause() {  # hold while PAUSE exists (STOP still stops)
  local said=
  while [ -e "$LOOP/PAUSE" ]; do
    stop_check "$1"
    [ -n "$said" ] || { log "PAUSE before $1: waiting"; said=1; }
    sleep "$PAUSE_POLL_S"
  done
  [ -z "$said" ] || log "PAUSE removed: continuing with $1"; }
GATE_ENV=
gate() {  # gate <what>: a fresh GPU gate with the card visible; refusal = exit 8, before any GPU work. The pass
  # marker goes only into the next child's environment (that child then passes as "OK inherited"); it is never
  # exported, so the launcher's own next gate probes again.
  local rc=0
  GATE_ENV=$(PYTHON="$PY" bash "$GATE_DIR/gpu_gate.sh" --tool slp_launch --for-pid $$ 2>>"$RUN/gate.log") || rc=$?
  [ "$rc" = 0 ] || { log "GATE refused before $1 (rc=$rc)"; exit 8; }
  log "gate passed before $1"; }
before() { wait_pause "$1"; stop_check "$1"; disk_ok "$1"; gate "$1"; }
sample_memory() {  # sample_memory <file>: card memory.used every 2 s until stop_sampler
  stop_sampler
  ( while :; do "$SMI" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; sleep 2; done ) >> "$1" &
  SAMPLER=$!; }

mkdir -p "$RUN" "$LOOP" "$RUN/mem"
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
bench_one() {  # bench_one <procs> <concurrency>
  local k=$1 c=$2 d="$RUN/bench/k${1}_c${2}" rc=0 peak gph oom=false
  [ -s "$d/result.json" ] && return 0
  mkdir -p "$RUN/bench"
  [ ! -e "$d" ] || mv "$d" "$RUN/bench/aborted_$(date +%s)_k${k}_c${c}"
  before "bench $k x $c"
  mkdir -p "$d"
  flags "$k" "$c" $((2 * k * c))
  sample_memory "$d/mem.txt"
  env ${GATE_ENV:+"$GATE_ENV"} "${LOOP_CMD[@]}" collect --run-dir "$d/run" --generation 1 --pause-marker "$LOOP/PAUSE" "${FLAGS[@]}" \
    > "$d/collect.log" 2>&1 || rc=$?
  stop_sampler
  peak=$(awk '$1 ~ /^[0-9]+$/ && $1 > m {m = $1} END {print (m == "" ? "null" : m)}' "$d/mem.txt")
  if [ "$rc" != 0 ]; then
    # Out of memory (torch's error, or the collect's own memory check refusing the shape) is a result for this
    # shape; anything else (a kill, a crash) is not: leave the directory to be moved aside and replayed.
    if grep -qE 'CUDA out of memory|OutOfMemoryError|GiB of GPU memory \(.*is usable' "$d/collect.log"; then oom=true
    else log "bench $k x $c failed rc=$rc (not out of memory): replayed on relaunch"; exit "$rc"; fi
  fi
  gph=$(CUDA_VISIBLE_DEVICES= "$PY" -I -c 'import json,sys; from pathlib import Path; sys.path.insert(0, ".")
from scripts.slp_checks import collect_games_per_hour as f; print(json.dumps(f(Path(sys.argv[1]))))' "$d/run/gen_0001/collect")
  echo "{\"procs\": $k, \"concurrency\": $c, \"rc\": $rc, \"oom\": $oom, \"peak_mib\": $peak, \"games_per_hour\": $gph}" \
    > "$d/result.json"
  log "bench $k x $c rc=$rc oom=$oom peak=${peak}MiB games/h=$gph"
  # The bench's generation-0 file is a byte copy of the SL base: remove it once verified as one (disk).
  if [ -e "$d/run/gen_0000/model.pt" ] && echo "$SL_SHA  $d/run/gen_0000/model.pt" | sha256sum -c --quiet >/dev/null 2>&1; then
    rm -f "$d/run/gen_0000/model.pt"; fi; }
bench_results() {
  cat "$RUN"/bench/k*_c*/result.json | "$PY" -c 'import json,sys; print(json.dumps([json.loads(l) for l in sys.stdin]))' \
    > "$RUN/bench/results.json"; }
if [ ! -s "$RUN/shape.json" ]; then
  for s in "3 128" "4 96" "4 128"; do bench_one $s; done
  bench_results
  if ! cpu shape --results "$RUN/bench/results.json" > "$RUN/bench/shape.json"; then
    bench_one 2 128
    bench_results
    cpu shape --results "$RUN/bench/results.json" > "$RUN/bench/shape.json" || { log "no bench shape fits"; exit 78; }
  fi
  mv "$RUN/bench/shape.json" "$RUN/shape.json"
fi
read -r K C < <("$PY" -c 'import json,sys; print(*json.load(open(sys.argv[1]))["shape"])' "$RUN/shape.json")
log "collect shape $K x $C"
flags "$K" "$C"

# ---------------------------------------------------------------- loop
gen_done() { [ -s "$LOOP/gen_$(printf %04d "$1")/train/manifest.json" ]; }
run_gen() {  # run_gen <g>: one generation in a fresh driver (generations is exempt from the run's pinned config)
  local g=$1 rc
  while ! gen_done "$g"; do
    before "generation $g"
    rc=0
    sample_memory "$RUN/mem/gen_$(printf %04d "$g").txt"
    env ${GATE_ENV:+"$GATE_ENV"} "${LOOP_CMD[@]}" run --run-dir "$LOOP" --generations "$g" "${FLAGS[@]}" >> "$RUN/loop.log" 2>&1 || rc=$?
    stop_sampler
    log "generation $g rc=$rc"
    if [ "$rc" = 4 ] && [ -e "$LOOP/PAUSE" ] && [ ! -e "$LOOP/STOP" ]; then continue; fi  # paused: wait, then go on
    [ "$rc" = 0 ] || exit "$rc"
    gen_done "$g" || { log "generation $g: the loop exited 0 without a sealed train stage"; exit 97; }
  done; }

match() {  # match <label> <sims> <games> <openings file> <candidate>
  local l=$1 d="$RUN/matches/$1" rc=0
  if [ -s "$d/results.jsonl" ] && [ -e "$d/exit" ] && [ "$(cut -d' ' -f1 "$d/exit")" = 0 ]; then return 0; fi
  mkdir -p "$RUN/matches"
  [ ! -e "$d" ] || mv "$d" "$RUN/matches/aborted_$(date +%s)_$l"   # a partial match is replayed, never resumed
  before "match $l"
  mkdir -p "$d"
  env ${GATE_ENV:+"$GATE_ENV"} "${ARENA_CMD[@]}" --mode matched_sims --sims "$2" --search-shape training --no-gumbel-noise \
    --compile off --openings-fen "$4" --games "$3" --max-plies 600 --on-max-plies draw --draw-rule threefold \
    --syzygy "$SLP_SYZYGY" --max-concurrent-games 128 --eval-max-batch 4096 --device cuda --seed "$MATCH_SEED" \
    --candidate "$5" --reference "$SLP_SL_BASE" --label "slp_$l" --pause-marker "$LOOP/PAUSE" \
    --games-out "$d/games.jsonl" --pgn-out "$d/games.pgn" --out "$d/results.jsonl" > "$d/arena.log" 2>&1 || rc=$?
  echo "$rc $(date -Is)" > "$d/exit"
  log "match $l rc=$rc $(grep -E '^\[arena\] (score|Elo)' "$d/arena.log" 2>/dev/null | tr '\n' ' ' | cut -c1-160)"
  [ "$rc" = 0 ] || exit "$rc"; }

# ---------------------------------------------------------------- 3-4. generations 1-3, early stop
for g in 1 2 3; do run_gen "$g"; done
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
for g in 4 5 6 7 8; do run_gen "$g"; done
match final256 256 2000 "$RUN/openings/final.txt" "$LOOP/gen_0008/train/model_avg.pt"
match report64 64 800 "$RUN/openings/report64.txt" "$LOOP/gen_0008/train/model_avg.pt"
cpu final --run-dir "$LOOP" --sl-base-sha "$SL_SHA" --openings-dir "$RUN/openings" --matches "$RUN/matches" \
  > "$RUN/verdict.json.tmp"
mv "$RUN/verdict.json.tmp" "$RUN/verdict.json"
log "verdict: $(cut -c1-300 "$RUN/verdict.json")"
