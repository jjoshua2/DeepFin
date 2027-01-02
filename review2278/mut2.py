"""Planted faults for OA's tool: one replacement at a time in the review worktree, its tests, and the file put back."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(sys.argv[1])
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
LIMIT = float(sys.argv[3]) if len(sys.argv) > 3 else 3000
F = "docs/experiments/source/2027-01-01-optimizer-arms/oa_tool.py.txt"
M = {
    "none": ("", ""),
    "the value does not count": ('value_ok = value["lead"] >= -RULE["value"]', "value_ok = True"),
    "PASS without its interval": (' and policy["low"] > RULE["pass_low"]', ""),
    "lead turned round for the value": ("d = (y[kind] - x[kind])[use]", 'd = (y[kind] - x[kind])[use] * (1 if kind == "ce" else -1)'),
    "a broken arm counts as no arm": ('return {"policy": math.inf, "value": math.inf}', 'return {"policy": 1.7, "value": 0.9}'),
    "Aurora at the first rate, not at Muon's best": ('do((third if math.isinf(levels[muon]["policy"]) else muon).replace("muon", "aurora"))', 'do("aurora_5e-3")'),
    "the further rate on the wrong side": ('way = 1 if levels[f"muon_{tried[at + 1]}"]["policy"] < levels', 'way = -1 if levels[f"muon_{tried[at + 1]}"]["policy"] < levels'),
    "PASS after two rates of NAdamW": ("if len(tried) < 3:", "if len(tried) < 2:"),
    "the identity is always equal": ('{"equal": not unequal, "differences": unequal}', '{"equal": True, "differences": []}'),
    "the identity looks at nothing": ("    unequal = unlike(window_record(bank_train(c[\"plan\"], 1)), window_record(c[\"run_dir\"] / \"gen_0001\" / \"train\"), \"window 1\")", "    unequal = []"),
    "the raw net is scored": ('train / "model_avg.pt", json.loads((train / "manifest.json").read_text())["outputs"]["model_avg"]["sha256"]',
                              'train / "model.pt", json.loads((train / "manifest.json").read_text())["outputs"]["model"]["sha256"]'),
    "HOLD not looked at between windows": ('        if stopped(c["run"]):\n            say(stage="train", arm=c["arm"], stopped=f"before window', '        if False:\n            say(stage="train", arm=c["arm"], stopped=f"before window'),
    "no gate before the training": ("    bn.gate(device)\n    for p in arm", "    for p in arm"),
    "no gate before the scoring": ("    bn.gate(a.device)\n    out = run", "    out = run"),
    "Aurora's wide rule unchecked": ('{"aurora_wide_polar": True, "aurora_polar_dtype": "fp32"} if kind', '{"aurora_polar_dtype": "fp32"} if kind'),
    "Aurora's fp32 unchecked": ('{"aurora_wide_polar": True, "aurora_polar_dtype": "fp32"} if kind', '{"aurora_wide_polar": True} if kind'),
    "Aurora's arms without fp32": ('"--aurora-wide-polar", "--aurora-polar-dtype", "fp32"),', '"--aurora-wide-polar"),'),
    "an arm may differ from the control elsewhere": ("if arm != CONTROL and differs != DIFFERS[kind_of(arm)]:", "if False:"),
    "Aurora's arms without the published rule": ('"aurora": ("--optimizer", "aurora", *SPLIT, "--aurora-wide-polar"),', '"aurora": ("--optimizer", "aurora", *SPLIT),'),
    "every arm with the same matrix rate": ('str(round(rate_of(arm) / plan["lr"], 9))', 'str(5.0)'),
    "warm-up ignored when the rates are read": ("min(1.0, done / warm)", "1.0"),
    "the other weights are no problem": ('if not seal["starts_from_the_banked_weights"]:', "if False:"),
    "the session goes on after a failed step": ("        if rc or command == \"read\":\n            return rc", "        if command == \"read\":\n            return rc"),
}
env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMPY_MADVISE_HUGEPAGE": "0", "PYTHONDONTWRITEBYTECODE": "1",
       "CAE_TEST_THREADS": "1"}
t_start = time.time()
path = ROOT / F
for i, (name, (old, new)) in enumerate(M.items()):
    if ONLY and str(i) not in ONLY:
        continue
    if time.time() - t_start > LIMIT:
        print("stopped before", i, name, flush=True)
        break
    before = path.read_bytes()
    text = before.decode()
    if old and text.count(old) != 1:
        print(i, name, "NOT PLANTED:", text.count(old), "places", flush=True)
        continue
    t0 = time.time()
    try:
        if old:
            path.write_text(text.replace(old, new))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "--basetemp", os.environ["RUNNER_TEMP"] + "/pt2",
                            "tests/test_optimizer_arms_tool.py", *(["--deselect", "tests/test_optimizer_arms_tool.py::test_leaving_out_rates_of_nadamw_never_changes_the_first_word"] if os.environ.get("SKIP_RED") else [])], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600, check=False)
    finally:
        path.write_bytes(before)
    tail = [x for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))][:2] + r.stdout.splitlines()[-1:]
    print(i, name, "| CAUGHT" if r.returncode == 1 else "| passes" if r.returncode == 0 else f"| rc {r.returncode}", f"{time.time() - t0:.0f}s |",
          " / ".join(x[:170] for x in tail), flush=True)
