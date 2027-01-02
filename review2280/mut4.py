"""Planted faults in OA's extra script: one replacement at a time, the tests of the further rates, and the file put back."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(sys.argv[1])
ONLY = {int(x) for x in sys.argv[2].split(",")}
F = ROOT / "docs/experiments/source/2027-01-01-optimizer-arms/oa_extra.py.txt"
M = {
    "none": ("", ""),
    "owed also after a PASS at once": ('    if word == "PASS" and not close:', "    if False:"),
    "owed also after a PASS of Aurora": (' and oa.kind_of(readings[0]["matrix_arm"]) == "muon"', ""),
    "twice the rate first": ('(f"aurora_{oa.RATES[i - 1]}", f"aurora_{oa.RATES[i + 1]}")', '(f"aurora_{oa.RATES[i + 1]}", f"aurora_{oa.RATES[i - 1]}")'),
    "a rate of the session is owed again": (" if arm not in ran)", ")"),
    "from the last Aurora rate, not the borrowed one": ('ran[0].split("_")', 'ran[-1].split("_")'),
    "INVALID is taken for an end": ('not in ("PASS", "STOP")', 'not in ("PASS", "STOP", "INVALID")'),
    "the decision is not compared with the scores": (' or decision["readings"] != json.loads(json.dumps(readings))', ""),
    "an arm of other first weights is trained": ('if not seal.exists() or not json.loads(seal.read_text())["starts_from_the_banked_weights"]:', "if False:"),
    "a step that is not due is done": ('if (now := step_of(run, plan, arms)) != (a.command, a.arm if a.command == "train" else ""):', 'if (now := step_of(run, plan, arms)) is None:'),
    "a broken arm waits for its scores": ('        if not oa.failed(run, arm, plan["first"]) and not oa.score_file', "        if not oa.score_file"),
    "the report overwrites the decision": ('REPORT = "extra_aurora.json"', 'REPORT = "decision.json"'),
    "goes on after HOLD or a refusal": ('        if rc or command == "read":\n            return rc', '        if command == "read":\n            return rc'),
    "another tool is accepted": ("!= TOOL_SHA256:", "is None:"),
    "a lead with the wrong sign": ("oa.lead_of(run, arm, other, first, loss)", "oa.lead_of(run, other, arm, first, loss)"),
    "the problems of an arm are not reported": ('"problems": oa.problems(run, plan, {arm: first})', '"problems": []'),
}
env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "CAE_TEST_THREADS": "1"}
for i, (name, (old, new)) in enumerate(M.items()):
    if i not in ONLY:
        continue
    before = F.read_bytes()
    text = before.decode()
    if old and text.count(old) != 1:
        print(i, name, "NOT PLANTED:", text.count(old), "places", flush=True)
        continue
    t0 = time.time()
    try:
        if old:
            F.write_text(text.replace(old, new))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "--basetemp", os.environ["RUNNER_TEMP"] + "/pt4",
                            "tests/test_optimizer_arms_tool.py", "-k", "further or owed", "--deselect",
                            "tests/test_optimizer_arms_tool.py::test_the_record_names_the_scripts_that_lie_there"],
                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=900, check=False)
    finally:
        F.write_bytes(before)
    tail = [x for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))][:2] or r.stdout.splitlines()[-1:]
    print(i, name, "| CAUGHT" if r.returncode == 1 else "| passes" if r.returncode == 0 else f"| rc {r.returncode}", f"{time.time() - t0:.0f}s |",
          " / ".join(x[:200] for x in tail), flush=True)
