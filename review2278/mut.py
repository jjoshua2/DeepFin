"""Planted faults for the settings' tests: one replacement at a time in the review worktree, the tests, and the file put back."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(sys.argv[1])
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
T = "chess_anti_engine/train/"
L = "chess_anti_engine/simple_rl/learn.py"
M = {
    "none": (T + "muon.py", "", ""),
    "one layer's generators left out": (T + "trainer.py", 'name.startswith(("layer_smolgens.", "smolgen."))',
                                        'name.startswith(("layer_smolgens.", "smolgen.")) and not name.startswith("layer_smolgens.1.")'),
    "the generators' biases and norms too": (T + "trainer.py", "return param.ndim >= 2 and name.startswith((", "return name.startswith(("),
    "the shared scope leaves out the wide ones": (T + "trainer.py", 'return param.ndim >= 2 and name.startswith((',
                                                  'return param.ndim >= 2 and param.shape[0] >= param.shape[1] and name.startswith(('),
    "momentum not passed to Muon": (T + "trainer.py", "MuonWithAuxAdam(param_groups, muon_momentum=matrix_momentum)", "MuonWithAuxAdam(param_groups)"),
    "momentum not passed to Aurora": (T + "trainer.py", "aurora_momentum=matrix_momentum,", ""),
    "no-decay tensors stay on AdamW (Muon)": (T + "trainer.py", '"weight_decay": 0.0, "use_muon": False, "lr": float(lr), **aux}',
                                              '"weight_decay": 0.0, "use_muon": False, "lr": float(lr)}'),
    "NAdamW aux without decay": (T + "aux_nadamw.py", 'weight_decay=float(group.get("weight_decay", 0.0))', "weight_decay=0.0"),
    "NAdamW aux coupled decay": (T + "aux_nadamw.py", "decoupled_weight_decay=True", "decoupled_weight_decay=False"),
    "NAdamW aux at 0.999 of the rate": (T + "aux_nadamw.py", 'lr=float(group["lr"])', 'lr=float(group["lr"]) * 0.999'),
    "Muon steps the NAdamW tensors twice": (T + "muon.py", "                nadamw_group_step(self.state, group)\n                continue\n",
                                            "                nadamw_group_step(self.state, group)\n                nadamw_group_step(self.state, group)\n                continue\n"),
    "wide rule on by default": (T + "aurora.py", "if orig_rows == orig_cols or (wide_polar and orig_rows < orig_cols):", "if orig_rows <= orig_cols:"),
    "wide rule for tall ones": (T + "aurora.py", "(wide_polar and orig_rows < orig_cols)", "(wide_polar and orig_rows > orig_cols)"),
    "the recording forgets the wide rule": (T + "aurora.py", "                wide_polar=wide_polar,\n                check_finite=False,\n            )\n\n        warmup_stream",
                                            "                check_finite=False,\n            )\n\n        warmup_stream"),
    "the host scalars stay on the card": (T + "trainer.py", "not (whole or runs_nadamw(group))", "not whole"),
    "the restore hook is not registered": (T + "trainer.py", "            if aux:\n                self.opt.register_load_state_dict_post_hook(_restore_nadam_host_scalars)\n", ""),
    "off is not re-applied": (T + "trainer.py", "if key not in hparams and group.pop(key, None) is not None:", "if False:"),
    "the loop forgets the settings": (L, "        **{k: getattr(settings, k) for k in SPLIT_SETTINGS if getattr(settings, k) != LEVER_OFF_SETTINGS[k]},\n", ""),
    "the class is read as AdamW": (L, 'return "muon" if g["use_muon"] else str(g.get("aux_optimizer", "adamw"))', 'return "muon" if g["use_muon"] else "adamw"'),
    "a donor with NAdamW aux is carried over silently": (L, 'for k in ("aux_optimizer", "aurora_wide_polar") if g.get(k)', 'for k in ("aurora_wide_polar",) if g.get(k)'),
    "the value head's step is not scaled under Muon": (L, "    return ValueHeadStepScale(trainer.opt, value_head_parameters(trainer.model), float(settings.value_head_lr_mult))",
                                                       "    return None if \"use_muon\" in trainer.opt.param_groups[0] else ValueHeadStepScale(trainer.opt, value_head_parameters(trainer.model), float(settings.value_head_lr_mult))"),
}
env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMPY_MADVISE_HUGEPAGE": "0", "PYTHONDONTWRITEBYTECODE": "1",
       "CAE_TEST_THREADS": "1"}
t_start = time.time()
for i, (name, (file, old, new)) in enumerate(M.items()):
    if ONLY and str(i) not in ONLY:
        continue
    if time.time() - t_start > 3000:
        print("stopped before", i, name, flush=True)
        break
    path = ROOT / file
    before = path.read_bytes()
    text = before.decode()
    if old and text.count(old) != 1:
        print(i, name, "NOT PLANTED:", text.count(old), "places", flush=True)
        continue
    t0 = time.time()
    try:
        if old:
            path.write_text(text.replace(old, new))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "--basetemp", os.environ["RUNNER_TEMP"] + "/pt",
                            "tests/test_matrix_optimizer_settings.py"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600, check=False)
    finally:
        path.write_bytes(before)
    tail = [x for x in r.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))][:2] + r.stdout.splitlines()[-1:]
    print(i, name, "| CAUGHT" if r.returncode == 1 else "| passes" if r.returncode == 0 else f"| rc {r.returncode}", f"{time.time() - t0:.0f}s |",
          " / ".join(x[:170] for x in tail), flush=True)
