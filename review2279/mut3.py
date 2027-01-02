"""Planted faults for the lines that changed in OA's tool: one replacement at a time, the tool's tests without -x, and the file put back."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(sys.argv[1])
ONLY = {int(x) for x in sys.argv[2].split(",")}
F = ROOT / "docs/experiments/source/2027-01-01-optimizer-arms/oa_tool.py.txt"
GATE = "    bn.gate(device)     # first: a setup that is still missing is made here and opens the card's device too\n"
SETUP = '    run_dir, plan, arm = c["run_dir"], c["plan"], setup(c)\n'
M = {
    "none": ("", ""),
    "setup does not refuse the card's torch": ("    if cuda := card_build():\n", "    if cuda := None:\n"),
    "every torch counts as the processor's": ('.with_name("version.py")))["cuda"]', '.with_name("version.py")))["cuda"] and None'),
    "the gate only after the setup": (GATE + SETUP, SETUP + GATE),
    "no gate before the training": (GATE, ""),
    "no gate before the scoring": ("    bn.gate(a.device)\n    out = run", "    out = run"),
    "HOLD not looked at between windows": ('        if stopped(c["run"]):\n            say(stage="train", arm=c["arm"], stopped=f"before window',
                                           '        if False:\n            say(stage="train", arm=c["arm"], stopped=f"before window'),
    "the session goes on after a failed step": ('        if rc or command == "read":\n            return rc', '        if command == "read":\n            return rc'),
    "the identity is always equal": ('{"equal": not unequal, "differences": unequal}', '{"equal": True, "differences": []}'),
    "the identity looks at nothing": ('    unequal = unlike(window_record(bank_train(c["plan"], 1)), window_record(c["run_dir"] / "gen_0001" / "train"), "window 1")', "    unequal = []"),
    "the other first weights are no problem": ('if not seal["starts_from_the_banked_weights"]:', "if False:"),
    "the scores of another net are no problem": ('if str(z["net_sha256"]) != net_of(run, plan, arm, window)[1]:', "if False:"),
    "the raw net is scored": ('train / "model_avg.pt", json.loads((train / "manifest.json").read_text())["outputs"]["model_avg"]["sha256"]',
                              'train / "model.pt", json.loads((train / "manifest.json").read_text())["outputs"]["model"]["sha256"]'),
    "an arm may differ from the control elsewhere": ("if arm != CONTROL and differs != DIFFERS[kind_of(arm)]:", "if False:"),
    "Aurora's fp32 unchecked": ('{"aurora_wide_polar": True, "aurora_polar_dtype": "fp32"} if kind', '{"aurora_wide_polar": True} if kind'),
    "Aurora only when Muon is not behind": ('    do((third if math.isinf(levels[muon]["policy"]) else muon).replace("muon", "aurora"))\n',
                                            '    if levels[muon]["policy"] <= levels[CONTROL]["policy"]:\n        do((third if math.isinf(levels[muon]["policy"]) else muon).replace("muon", "aurora"))\n'),
    "a second further rate": ("more, one_more_rate = arm, False", "more, one_more_rate = arm, arm not in levels and len(levels) < 7"),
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
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "--basetemp", os.environ["RUNNER_TEMP"] + "/pt3",
                            "tests/test_optimizer_arms_tool.py"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900, check=False)
    finally:
        F.write_bytes(before)
    tail = [x for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))][:2] or r.stdout.splitlines()[-1:]
    print(i, name, "| CAUGHT" if r.returncode == 1 else "| passes" if r.returncode == 0 else f"| rc {r.returncode}", f"{time.time() - t0:.0f}s |",
          " / ".join(x[:200] for x in tail), flush=True)
