#!/bin/bash
# The same tiny line three times, on one machine with one thread a process: both links at the old pin, the second link at the new one (the change of link), and the first
# link at the new pin and the second at the old one (the way back). All bits of all six generations have to be equal.
set -eu
OLD=a15da0ea4d7376668200008cba6d16eca2896a98 HERE=$PWD OUT=$(mktemp -d)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
git worktree add -q --detach "$OUT/old-pin" "$OLD"
git worktree add -q --detach "$OUT/new-pin" HEAD
for t in old-pin new-pin; do  # the C sources are the same at both, so are the extensions
  git diff --quiet "$OLD" HEAD -- 'chess_anti_engine/*.c' 'chess_anti_engine/*.h' setup.py
  find chess_anti_engine -name '*.so' -exec cp --parents {} "$OUT/$t/" \;
done
git -C "$OUT/new-pin" log --oneline -1
make() { python -u "$HERE/tests/two_pins.py" "$@"; }
cd "$OUT"
make first old-pin stays; make next old-pin stays
make first old-pin changes; make next new-pin changes
make first new-pin goes-back; make next old-pin goes-back
make compare stays changes goes-back
