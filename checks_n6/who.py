"""Which of the shard's files makes tests/test_trainer_holds_rehearsal.py fail? Main's manager.py, so nothing of the pull request runs."""
import os
import subprocess
import sys
import time
from pathlib import Path

T = "tests/test_trainer_holds_rehearsal.py"
one = T + "::test_a_rehearsal_with_real_learn_steps_and_real_players"
files = Path("checks_n6/shard6.txt").read_text().split()
if sys.argv[1] != "head":
    Path("chess_anti_engine/selfplay/manager.py").write_text(Path("checks_n6/manager_main.txt").read_text())
print(subprocess.run(["git", "diff", "--stat", "origin/main", "--", "chess_anti_engine", "scripts", "tests"], text=True, capture_output=True).stdout)
env = {**os.environ, "CAE_TEST_THREADS": "auto", "CAE_EXPECT_SLIDER_BACKEND": "magic", "PYTHONPATH": "."}
end = time.time() + 48 * 60


def fails(some: list[str], what: str, last: str = one) -> bool:
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-s", "-p", "checks_n6.state_plugin", "-m", "(not slow) and serial", "--tb=line", "-q", *some, *([last] if last else [])],
                       env=env, text=True, capture_output=True)
    lines = r.stdout.splitlines()
    bad = any(x.startswith("FAILED " + one) for x in lines)
    print("FAILS " if bad else "passes", what, f"{time.time() - t:.0f} s", [x for x in lines if x.startswith("STATE")][:1], [x[-160:] for x in lines if "OTHER NET" in x or "GO ON ->" in x][:1], lines[-1:], [x for x in lines if " passed" in x][-1:], flush=True)
    return bad


before = files[:files.index(T)]
print(subprocess.run("lscpu | grep -E 'Model name|^CPU\\(s\\)|Flags' | cut -c1-1500", shell=True, text=True, capture_output=True).stdout)
if sys.argv[1] == "head":
    sys.exit(fails(files, "the whole shard as CI runs it, with the pull request's code and one more word in the rehearsal's environment", ""))
fails([], "alone")
if sys.argv[1] == "main":
    sys.exit(not fails(files, "the whole shard as CI runs it, with main's manager.py", ""))
if fails(before, f"all {len(before)} files before it"):
    if sys.argv[1] == "who":
        while len(before) > 1 and time.time() < end:
            half = len(before) // 2
            a, b = before[:half], before[half:]
            if fails(a, f"{len(a)} files, {a[0]} to {a[-1]}"):
                before = a
            elif fails(b, f"{len(b)} files, {b[0]} to {b[-1]}"):
                before = b
            else:
                break
        print("LEFT", before)
