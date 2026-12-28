#!/bin/bash
# Side branch only: two generations without the key by main before the change and by the change, each in its own process, twice by the change as a control.
set -eu
base=50352d32d9193a21cdd085ae0efc5df132bbfba8
git worktree add -q --detach ../base "$base"
(cd chess_anti_engine && find . -name '*.so' -print0) | while IFS= read -r -d '' f; do cp "chess_anti_engine/$f" "../base/chess_anti_engine/$f"; done
cp tests/same_default_learns.py ../base/tests/
export OMP_NUM_THREADS=1
out=$(mktemp -d)
(cd ../base && PYTHONPATH=$PWD python -B tests/same_default_learns.py learns "$out/before")
PYTHONPATH=$PWD python -B tests/same_default_learns.py learns "$out/after"
PYTHONPATH=$PWD python -B tests/same_default_learns.py learns "$out/again"
PYTHONPATH=$PWD python -B tests/same_default_learns.py same "$out/after" "$out/again"
PYTHONPATH=$PWD python -B tests/same_default_learns.py same "$out/before" "$out/after"
