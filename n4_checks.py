"""Side branch only. Equal training bits against main, and planted faults that the new tests must see."""
from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
from pathlib import Path

TRAINER = Path("chess_anti_engine/train/trainer.py")
TESTS = "tests/test_trainer_decay_setting.py"

DIGEST = '''
import hashlib, sys
import numpy as np, torch
from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer
from tests.simple_rl_helpers import tiny_model_config
from tests.test_simple_rl_learn import _scheduled
torch.set_num_threads(1)
def run(decay=None, **kw):
    torch.manual_seed(3)
    t = build_trainer(tiny_model_config(), TrainSettings(device="cpu", mirror_prob=0.0, grad_clip="zclip", **kw), log_dir=None)
    if decay is not None:
        t.opt.param_groups[0]["weight_decay"] = decay
    t.train_steps(_scheduled(120, [np.arange(4 * i, 4 * i + 4) for i in range(30)]), batch_size=4, steps=30)
    h = hashlib.sha256()
    for v in t.model.state_dict().values():
        h.update(v.detach().cpu().numpy().tobytes())
    for s in t.opt.state.values():
        for k in sorted(s):
            if torch.is_tensor(s[k]):
                h.update(s[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16], [g["weight_decay"] for g in t.opt.param_groups]
line = dict(optimizer="nadamw", lr=2.5e-4, warmup_steps=0)
print("line", *run(**line))
print("line-decay-0", *run(decay=0.0, **line))
for name in ("nadamw", "adamw", "aurora"):
    print(name + "-fast", *run(optimizer=name, lr=1e-2, warmup_steps=0))
print("nadamw-fast-decay-0", *run(decay=0.0, optimizer="nadamw", lr=1e-2, warmup_steps=0))
'''

bad: list[str] = []


def digests() -> dict[str, str]:
    out = subprocess.run([sys.executable, "-c", DIGEST], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "."})
    print(out.stdout, out.stderr[-1500:] if out.returncode else "")
    if out.returncode:
        bad.append("digest run failed")
    names = ("line", "nadamw", "adamw", "aurora")
    return dict(line.split(" ", 1) for line in out.stdout.splitlines() if line.startswith(names))


new = TRAINER.read_text()
old = subprocess.run(["git", "show", f"origin/main:{TRAINER}"], capture_output=True, text=True, check=True).stdout
assert old != new
print("== this branch")
a = digests()
TRAINER.write_text(old)
print("== main's trainer")
b = digests()
code = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", TESTS]).returncode
print("new tests on main's trainer: exit", code)
if code != 1:
    bad.append("the new tests pass on main's trainer")
TRAINER.write_text(new)
print("equal:", a == b, "| the fast digest sees decay:", a.get("nadamw-fast") != a.get("nadamw-fast-decay-0"),
      "| the line's decay rounds away:", a.get("line", "").split()[:1] == a.get("line-decay-0", "").split()[:1])
if a != b or not a:
    bad.append("bits differ")

FAULTS = {
    "fixed decay": ('"weight_decay": aux_weight_decay}', '"weight_decay": 1e-4}'),
    "wrong setting": ('"weight_decay": aux_weight_decay}', '"weight_decay": matrix_weight_decay}'),
    "default 0 in the constructor": ("aux_weight_decay: float = 1e-4", "aux_weight_decay: float = 0.0"),
    "config key dropped": ('"aux_weight_decay": float(config.get("aux_weight_decay", 1e-4)),', '"aux_weight_decay": 1e-4,'),
    "no warning": ("if matrix_weight_decay != 1e-4 and (", "if False and ("),
    "warning always": ("if matrix_weight_decay != 1e-4 and (", "if True and ("),
    "soap scope forgotten": ('optimizer != "soap" or matrix_optimizer_scope in ("default", "", "legacy")', "True"),
}
for name, (was, now) in FAULTS.items():
    assert new.count(was) == 1, (name, new.count(was))
    TRAINER.write_text(new.replace(was, now))
    code = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "--tb=no", TESTS],
                          stdout=subprocess.DEVNULL).returncode
    print("fault", name, "-> exit", code)
    if code != 1:
        bad.append(f"fault not seen: {name}")
TRAINER.write_text(new)

# Each reader without one field, one at a time. No file is changed.
import chess_anti_engine.model as M  # noqa: E402
import tests.test_model_config_readers as T  # noqa: E402

for reader, fn in (("manifest", M.model_config_from_manifest_dict), ("checkpoint", M.model_config_from_manifest_dict),
                   ("flat", M.model_config_from_flat_config)):
    source = inspect.getsource(fn)
    seen = 0
    for field in T.FIELDS:
        tree = ast.parse(source)
        call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Call))
        kept = [k for k in call.keywords if k.arg != field]
        assert len(kept) == len(call.keywords) - 1, field
        call.keywords = kept
        scope = dict(vars(M))
        exec(compile(tree, "mutant", "exec"), scope)  # noqa: S102
        T.READERS[reader] = (scope[fn.__name__], T.READERS[reader][1])
        if field in T.FIXED:
            continue
        try:
            T.test_the_reader_takes_over_the_field(reader, field)
        except AssertionError:
            seen += 1
        else:
            bad.append(f"{reader} without {field} is not seen")
        T.READERS[reader] = (fn, T.READERS[reader][1])
    print(reader, "fields left out and seen:", seen, "of", len(T.FIELDS) - len(T.FIXED))

print("BAD" if bad else "ALL SEEN", bad)
sys.exit(bool(bad))
