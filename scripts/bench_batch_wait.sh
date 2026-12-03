#!/bin/bash
set -euo pipefail

ROOT="${CHESS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
ALLOW_BUSY=()
while [ $# -gt 0 ]; do
  case "$1" in
    --allow-busy-gpu)
      [ $# -ge 2 ] || { echo "--allow-busy-gpu needs a REASON" >&2; exit 2; }
      ALLOW_BUSY=(--allow-busy-gpu "$2"); shift 2;;
    *) echo "unknown arg: $1 (only --allow-busy-gpu REASON)" >&2; exit 2;;
  esac
done
# GPU launch gate (docs/operations.md "GPU launch gate"): this benchmark starts a full training driver
# beside it, so it must never start beside a running GPU job by accident. It runs in a SCRATCH
# work dir with its own server and replay roots (a fresh run over the production work_dir would
# prune it, and run.py now refuses that), and on cleanup stops only its own driver's session --
# never `ray stop --force`, which stopped every Ray job on the host.
_gate=$(bash "$ROOT/scripts/gpu_gate.sh" --tool bench_batch_wait --for-pid $$ ${ALLOW_BUSY[@]+"${ALLOW_BUSY[@]}"}) || exit $?
[ -z "$_gate" ] || export "$_gate"
SOURCE_CONFIG="${BENCH_BATCH_WAIT_CONFIG:-$ROOT/configs/pbt2_small.yaml}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/bench_batch_wait.XXXXXX")"   # kept afterwards; nothing here deletes it
BROKER_LOG="${BENCH_BATCH_WAIT_BROKER_LOG:-$WORK/server/shared_broker.out}"
TMP_CONFIG="$(mktemp "${TMPDIR:-/tmp}/bench_batch_wait.XXXXXX.yaml")"
# shellcheck source=scripts/run_session_lib.sh
. "$ROOT/scripts/run_session_lib.sh"
PID=""

cleanup_child() {
  if [ -n "$PID" ]; then
    local members
    members=$(cae_session_pids "$PID")   # the driver was started with setsid: its session is this run
    # shellcheck disable=SC2086
    kill -TERM $members 2>/dev/null || true
    sleep 5
    members=$(cae_session_pids "$PID")
    # shellcheck disable=SC2086
    [ -z "$members" ] || kill -9 $members 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
    PID=""
  fi
}

cleanup() {
  cleanup_child
  rm -f -- "$TMP_CONFIG"
}
trap cleanup EXIT

cp "$SOURCE_CONFIG" "$TMP_CONFIG"
sed -i "s/distributed_inference_use_compile:.*/distributed_inference_use_compile: false/" "$TMP_CONFIG"
sed -i "s/distributed_worker_use_compile:.*/distributed_worker_use_compile: false/" "$TMP_CONFIG"
# Absent keys default under --work-dir (scratch); present ones are repointed, indentation kept.
sed -i -e "s#^\([[:space:]]*\)distributed_server_root_override:.*#\1distributed_server_root_override: $WORK/server#" \
       -e "s#^\([[:space:]]*\)tune_replay_root_override:.*#\1tune_replay_root_override: $WORK/replay#" "$TMP_CONFIG"

cd "$ROOT"
echo "wait_ms | avg_batch | pos/s"
echo "--------|-----------|------"

for WAIT_MS in 0.0 0.5 1.0 2.0 5.0 10.0; do
  sed -i "s/distributed_inference_batch_wait_ms:.*/distributed_inference_batch_wait_ms: $WAIT_MS/" "$TMP_CONFIG"

  PYTHONPATH=. setsid python3 -m chess_anti_engine.run --config "$TMP_CONFIG" --mode tune \
    --work-dir "$WORK/run_$WAIT_MS" >/dev/null 2>&1 &
  PID=$!

  sleep 15
  sleep 10
  AVG=$(tail -3 "$BROKER_LOG" 2>/dev/null | awk 'match($0, /avg [0-9.]+/) {v=substr($0, RSTART+4, RLENGTH-4); sum+=v; n++} END {if(n>0) printf "%.0f", sum/n; else print "?"}')
  PPS=$(tail -3 "$BROKER_LOG" 2>/dev/null | awk 'match($0, /[0-9.]+ pos\/s/) {v=substr($0, RSTART, RLENGTH-6); sum+=v; n++} END {if(n>0) printf "%.0f", sum/n; else print "?"}')

  printf "%5s   | %6s    | %s\n" "$WAIT_MS" "$AVG" "$PPS"

  cleanup_child
  sleep 2
done

echo "Done. Source config was not modified: $SOURCE_CONFIG; scratch runs are in $WORK"
