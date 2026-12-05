#!/bin/bash
# TCEC throughput autotune — find the best nps (sims/s) configuration for
# THIS machine. Time on one GPU at the default NODES/REPEATS, DERIVED from the
# config counts (not measured): ~20-25 minutes (phase A, 9 classic configs:
# ~10-12 min including the one-time compile; phase B, 12 UseVL configs: ~8-12
# min — each config starts a fresh engine). Phase C adds ~10 min per GPU-count
# step. THROUGHPUT ONLY, not strength.
#
#   bash scripts/tcec_autotune.sh --checkpoint /path/to/trainer.pt
#   bash scripts/tcec_autotune.sh --checkpoint /path/to/trainer.pt --devices cuda:0,cuda:1
#
# Phases (each prints per-config sims/s; the summary at the end names the winner):
#   A  batching sweep     — predefined (chunk_sims, topk, max_batch) grid, single GPU
#   B  UseVL sweep        — single-GPU batched PUCT (UseVL) gather sweep (the walker
#                           pool and its sweep are deleted, #1786)
#   C  multi-GPU sweep    — only when --devices lists 2+ GPUs (PUCV gather modes)
#
# The FIRST search triggers a one-time torch.compile (~2 min on a cold cache)
# — that is expected, included in the budget, and cached for later runs.
# Please run on an otherwise idle GPU and paste the full output back to us.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=.

CHECKPOINT=""
DEVICES=""
NODES="${NODES:-20000}"
REPEATS="${REPEATS:-2}"
ALLOW_BUSY=()
while [ $# -gt 0 ]; do
  case "$1" in
    --checkpoint) CHECKPOINT="$2"; shift 2;;
    --devices)    DEVICES="$2"; shift 2;;
    --allow-busy-gpu)
      [ $# -ge 2 ] || { echo "--allow-busy-gpu needs a REASON" >&2; exit 2; }
      ALLOW_BUSY=(--allow-busy-gpu "$2"); shift 2;;
    *) echo "unknown arg: $1"; exit 2;;
  esac
done
[ -n "$CHECKPOINT" ] && [ -f "$CHECKPOINT" ] || { echo "--checkpoint /path/to/trainer.pt is required"; exit 2; }
# GPU launch gate (docs/operations.md "GPU launch gate"): refuse beside a running GPU job unless
# --allow-busy-gpu "<reason>" is given. Gated once here; the bench children pass as "OK inherited".
_gate=$(bash scripts/gpu_gate.sh --tool tcec_autotune --for-pid $$ ${ALLOW_BUSY[@]+"${ALLOW_BUSY[@]}"}) || exit $?
[ -z "$_gate" ] || export "$_gate"

OUT="tcec_autotune_$(date '+%Y%m%d_%H%M').log"
say() { echo "[autotune $(date '+%H:%M:%S')] $*" | tee -a "$OUT"; }
say "checkpoint=$CHECKPOINT devices=${DEVICES:-cuda:0} nodes=$NODES repeats=$REPEATS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | tee -a "$OUT"

say "=== phase A: batching sweep (includes one-time compile on the first config) ==="
python3 scripts/bench_uci_engine.py --checkpoint "$CHECKPOINT" --device cuda \
  --sweep --nodes "$NODES" --repeats "$REPEATS" 2>&1 | tee -a "$OUT"

say "=== phase B: single-GPU UseVL sweep ==="
python3 scripts/bench_uci_engine.py --checkpoint "$CHECKPOINT" --device cuda \
  --single-pucv-sweep --nodes "$NODES" --repeats "$REPEATS" 2>&1 | tee -a "$OUT"

if [ -n "$DEVICES" ] && echo "$DEVICES" | grep -q ","; then
  # Scaling curve, not one point: sweep prefixes of the device list
  # (2, 4, then all N) so we see where multi-GPU stops paying.
  NDEV=$(echo "$DEVICES" | tr ',' '\n' | wc -l)
  for take in 2 4 "$NDEV"; do
    [ "$take" -gt "$NDEV" ] && continue
    SUBSET=$(echo "$DEVICES" | cut -d, -f1-"$take")
    [ "$take" -lt 2 ] && continue
    say "=== phase C: multi-GPU PUCV sweep ($take GPUs: $SUBSET) ==="
    python3 scripts/bench_uci_engine.py --checkpoint "$CHECKPOINT" \
      --devices "$SUBSET" --pucv-sweep --nodes "$NODES" --repeats "$REPEATS" 2>&1 | tee -a "$OUT"
    [ "$take" = "$NDEV" ] && break
  done
else
  say "phase C skipped (pass --devices cuda:0,...,cuda:7 to test multi-GPU scaling)"
fi

say "=== done — full log: $OUT ==="
say "Summary: mean sims/s over the bench positions, per config, highest first."
say "THROUGHPUT ONLY, NOT STRENGTH: classic Gumbel (A), single-GPU UseVL batched PUCT (B) and"
say "the multi-GPU PUCV pool (C) are different searches; a higher sims/s does not make one"
say "stronger — compare by an arena."
# One row per config: its mean sims/s, or CRASHED when it printed no position
# line (it failed or timed out before its first search) -- never left out.
_rows() {
  awk -v want="$1" '
    function flush() {
      if (cfg == "") return
      if (n) { if (want == "ok") printf "%10.1f  [%s] %s\n", sum / n, cph, cfg }
      else if (want == "crashed") printf "   CRASHED  [%s] %s  (no position line: failed or timed out before its first search)\n", cph, cfg
    }
    /=== phase A/ { ph = "A classic Gumbel" }
    /=== phase B/ { ph = "B UseVL (1 GPU)" }
    /=== phase C/ { ph = "C multi-GPU PUCV pool" }
    /^## / { flush(); cfg = substr($0, 4); cph = ph; sum = 0; n = 0 }
    /sims\/s avg=/ { v = $0; sub(/.*sims\/s avg= */, "", v); sub(/ .*/, "", v); sum += v; n++ }
    END { flush() }
  ' "$OUT"
}
_rows ok | sort -rn | head -12 | tee -a "$OUT" || true
_rows crashed | tee -a "$OUT" || true
say "Please send the whole $OUT file back; we will reply with the exact engine command line to register."
