#!/usr/bin/env bash
# The real gate, its shell wrapper and /proc, on a runner that gets a made-up GPU device (a node of /dev/full), one process that holds it
# and an nvidia-smi that notes every call. No GPU is here.
set -euo pipefail
out=$(mktemp -d)
sudo mknod -m 666 /dev/dxg c 1 7
mkdir "$out/bin"
printf '#!/bin/sh\necho "$1" >> %s/asked\ncase "$1" in --query-gpu=memory.used) echo 2000;; *) echo 0;; esac\n' "$out" > "$out/bin/nvidia-smi"
chmod +x "$out/bin/nvidia-smi"
export PATH="$out/bin:$PATH" HOME="$out"
unset CUDA_VISIBLE_DEVICES || true
gate() { # what, wanted exit code, wanted number of calls, arguments
  : > "$out/asked"; local code=0 what=$1 want=$2 calls=$3; shift 3
  bash scripts/gpu_gate.sh --tool side_check "$@" 2> "$out/said" || code=$?
  echo "$what: exit $code, nvidia-smi started $(wc -l < "$out/asked") times"; cut -c1-200 "$out/said"
  [ "$code" = "$want" ] && [ "$(wc -l < "$out/asked")" = "$calls" ]
}
python -c "import os, sys; print(oct(os.stat('/dev/dxg').st_mode), sys.version)"
gate "nobody holds the device" 0 6
sleep 3600 3< /dev/dxg & holder=$!
gate "a process holds it" 8 0
gate "a process holds it, with the override" 0 6 --allow-busy-gpu "side check"
cp chess_anti_engine/utils/gpu_gate.py "$out/new.py"
cp checks_n1/gate_of_main.txt chess_anti_engine/utils/gpu_gate.py
gate "a process holds it, main's gate" 8 6
cp "$out/new.py" chess_anti_engine/utils/gpu_gate.py
(sleep 2; kill "$holder") &
gate "a process that ends after two seconds" 0 6
sleep 3600 3< /dev/dxg & holder=$!
echo "the gate's tests beside that holder"
python -m pytest -q -p no:cacheprovider tests/test_gpu_gate.py tests/test_gpu_gate_take_effect.py tests/test_gpu_gate_processes_first.py
kill "$holder"
