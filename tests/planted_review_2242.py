"""This branch only: a reviewer's faults in what a failing conductor says. First the pull request's own tests, then with the reviewer's."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "scripts/rl_run_block.py"
SAYS = "    except Exception as exc:\n        says_failed(exc)\n        raise\n"
KEPT, NOW = "    finally:\n        if kept is not None:\n            kept.ends()\n", "    finally:\n        for x in (now, after):\n"
FINAL = "            writes_to(os.devnull)  # the log is final\n"
FAULTS = [
    ("NO FAULT", FINAL + "            says(code=code, goes_on=goes_on)\n", FINAL + "            says(code=code, goes_on=goes_on)\n"),
    ("it says nothing", "    with contextlib.suppress(OSError):  # the supervisor has ended\n        says(over=why, why=why)\n", "    del why\n"),
    ("only the answer to a request", "says(over=why, why=why)", "says(over=why)"),
    ("only the reason of a job's end", "says(over=why, why=why)", "says(why=why)"),
    ("a line break in the reason", "gpu_gate.one_line(f'its conductor failed: {type(exc).__name__}: {exc}')", "f'its conductor failed: {type(exc).__name__}: {exc}'"),
    ("a job that stays is ended first", SAYS + KEPT, SAYS.replace("        says_failed", "        kept.ends()\n        says_failed") + KEPT),
    ("a failure passes for a good end, stays", SAYS + KEPT, SAYS.replace("        raise\n", "") + KEPT),
    ("a failure passes for a good end", SAYS + NOW, SAYS.replace("        raise\n", "") + NOW),
    ("the final log is written to", FINAL + "            says(code=code, goes_on=goes_on)\n", "            says(code=code, goes_on=goes_on)\n"),
    ("the final log is written to, stays", FINAL + "            says(code=code, goes_on=goes_on, why=kept.why)\n", "            says(code=code, goes_on=goes_on, why=kept.why)\n"),
]
OWN, MINE = ["tests/test_run_block.py", "tests/test_run_stays.py", "-k", "conductor_that_fails"], ["tests/test_review_says_2242.py"]
text = FILE.read_text()
for name, there, fault in FAULTS:
    assert text.count(there) == 1, (name, text.count(there))
if sys.argv[1:] != ["plants"]:
    for name, there, fault in FAULTS:
        FILE.write_text(text.replace(there, fault))
        try:
            codes = [subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=no", "-m", "", "-p", "no:cacheprovider", *x], cwd=ROOT, capture_output=True, text=True, check=False, timeout=900) for x in (OWN, MINE)]
        finally:
            FILE.write_text(text)
        print(f"FAULT {name}: by the pull request's tests {'SEEN' if codes[0].returncode == 1 else f'NOT SEEN ({codes[0].returncode})'}, by mine {'SEEN' if codes[1].returncode == 1 else f'not seen ({codes[1].returncode})'}", flush=True)
