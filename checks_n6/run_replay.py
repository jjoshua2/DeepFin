"""main's manager.py against this branch's, in turn, each run in a new process."""
import os
import subprocess
import sys
from pathlib import Path

target = Path("chess_anti_engine/selfplay/manager.py")
head, main = target.read_text(), Path("checks_n6/manager_main.txt").read_text()
assert head != main
env = {**os.environ, "OMP_NUM_THREADS": "1", "NUMPY_MADVISE_HUGEPAGE": "0", "PYTHONPATH": "."}
bad = 0
for args, plies, order in ((["256"], "450", ["main", "head", "head", "main", "main", "head"]), (["128", "800", "800"], "22", ["main", "head"])):
    seen = set()
    env["REPLAY_PLIES"] = plies
    for arm in order:
        target.write_text(main if arm == "main" else head)
        r = subprocess.run([sys.executable, "-B", "checks_n6/replay.py", arm, *args], env=env, text=True, capture_output=True, check=False)
        print("\n".join(x for x in r.stdout.splitlines() if not x.startswith(("MAX_PLY", "[mcts]"))), r.stderr[-3000:] if r.returncode else "", flush=True)
        bad += r.returncode != 0
        seen.add(r.stdout.split("digest ")[1].split()[0] if r.returncode == 0 else "failed")
    target.write_text(head)
    print("EQUAL GAMES AND ROWS" if len(seen) == 1 else f"DIFFERENT: {seen}", flush=True)
    bad += len(seen) != 1
sys.exit(bool(bad))
