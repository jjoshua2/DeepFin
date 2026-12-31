#!/usr/bin/env bash
# Review: the real gate as a real process on a runner with a made-up device, a counting nvidia-smi and real processes beside it. As root (the
# runner's own user has a systemd whose open files cannot be read). No GPU is here.
set -uo pipefail
out=$(mktemp -d)
mknod -m 666 /dev/dxg c 1 7
mkdir "$out/bin" "$out/tools"
printf '#!/bin/sh\necho "$1" >> %s/asked\ncase "$1" in --query-gpu=memory.used) echo ${MEM:-2000};; *) echo ${UTIL:-0};; esac\n' "$out" > "$out/bin/nvidia-smi"
chmod +x "$out/bin/nvidia-smi"
export PATH="$out/bin:$PATH" HOME="$out"
unset CUDA_VISIBLE_DEVICES CAE_GPU_GATE_TEST CAE_ALLOW_BUSY_GPU CAE_GPU_GATE_PASSED || true
bad=0
gate() { # what, wanted exit code, wanted number of calls, arguments
  : > "$out/asked"; local code=0 what=$1 want=$2 calls=$3 t0 t1; shift 3
  t0=$(date +%s.%N)
  bash scripts/gpu_gate.sh --tool side_check "$@" 2> "$out/said" || code=$?
  t1=$(date +%s.%N)
  echo "== $what: exit $code, nvidia-smi started $(wc -l < "$out/asked") times, $(awk "BEGIN{printf \"%.1f\", $t1-$t0}") s"; cut -c1-220 "$out/said"
  { [ "$code" = "$want" ] && [ "$(wc -l < "$out/asked")" = "$calls" ]; } || { echo "   NOT AS WANTED (exit $want, $calls calls)"; bad=1; }
}
gate "nobody" 0 6
MEM=30000 UTIL=97 gate "nobody seen, a busy card" 8 2

# a job that only its name tells: it does not hold the device
name=$(python - <<'PY'
from chess_anti_engine.utils.gpu_entry_points import GPU_ENTRY_POINT_NAMES
print(sorted(n for n in GPU_ENTRY_POINT_NAMES if n.endswith(".py"))[0])
PY
)
echo "import time; time.sleep(600)" > "$out/tools/$name"
python "$out/tools/$name" & listed=$!
sleep 0.5
MEM=30000 UTIL=97 gate "a listed job that does not hold the device, a busy card" 8 0
kill "$listed"; wait "$listed" 2>/dev/null

# someone who comes while the card is asked
(sleep 3; exec sleep 600 3< /dev/dxg) & late=$!
gate "a holder that comes during the samples" 8 6
kill "$late"; wait "$late" 2>/dev/null

# one goes and another comes: the last look has to see it
(exec sleep 2 3< /dev/dxg) &
(sleep 6; exec sleep 600 3< /dev/dxg) & next=$!
gate "one that ends after 2 s, and another that comes after 6 s" 8 6
kill "$next"; wait "$next" 2>/dev/null

# two gates at one moment, as two tools through require_gpu_idle, which holds the device
: > "$out/asked"
for i in 1 2; do
  python -c "
import sys
from chess_anti_engine.utils.gpu_gate import require_gpu_idle
import time
print('$i', require_gpu_idle('tool$i', device='cuda').status, flush=True); time.sleep(3)" > "$out/two$i" 2>&1 & eval "p$i=$!"
done
wait "$p1"; c1=$?; wait "$p2"; c2=$?
echo "== two tools at one moment: exits $c1 and $c2"; cat "$out/two1" "$out/two2" | cut -c1-260
[ "$c1" = 0 ] && [ "$c2" = 0 ] && { echo "   BOTH PASSED"; bad=1; }
rm -f /dev/dxg
exit $bad
