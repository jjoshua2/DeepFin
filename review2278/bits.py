"""Two phases of the loop's own train_generation (fresh, then continue), on the code of argv[1]; writes hashes of the whole sealed
checkpoint (weights, optimizer, scheduler, every other entry) and the recorded config. argv[3] optional: a folder of first phases made by the
OTHER tree, from which the second phase then continues."""
import hashlib
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

tree, out = sys.argv[1], Path(sys.argv[2])
other = Path(sys.argv[3]) if len(sys.argv) > 3 else None
sys.path.insert(0, tree)
import numpy as np
import torch

torch.set_num_threads(1)
import chess_anti_engine
assert chess_anti_engine.__file__.startswith(tree)
from chess_anti_engine.model import ARCH_SCHEMA_VERSION, ModelConfig
from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer
from chess_anti_engine.uci.model_loader import model_config_from_arch
from tests.simple_rl_helpers import TINY_ARCH
from tests.test_simple_rl_learn import _write_generation

cfg = model_config_from_arch({"_schema_version": ARCH_SCHEMA_VERSION, **asdict(ModelConfig()), **TINY_ARCH, "num_layers": 2, "ffn_mult": 1.5,
                              "smolgen_mode": "per_layer"})
BASE = {"device": "cpu", "lr": 1e-3, "batch_size": 8, "holdout_frac": 0.0, "window": 1, "grad_clip": "zclip", "value_head_lr_mult": 0.5,
        "warmup_steps": 3, "optimizer_state": "continue", "weight_average": "ema", "weight_average_decay": 0.9, "mirror_prob": 0.5}
CASES = {"nadamw": {}, "muon": {"optimizer": "muon", "matrix_optimizer_scope": "block_all", "matrix_lr_multiplier": 5.0},
         "aurora": {"optimizer": "aurora", "matrix_optimizer_scope": "block_all", "matrix_lr_multiplier": 5.0},
         "aurora_pe": {"optimizer": "aurora", "matrix_optimizer_scope": "mlp_out", "aurora_polar_method": "polar_express", "aurora_polar_steps": 8,
                       "aurora_polar_dtype": "fp16", "aurora_pp_iterations": 3, "aurora_pp_beta": 0.25}}


def feed(h, v, path=""):
    if torch.is_tensor(v):
        h.update(f"{path}{v.dtype}{tuple(v.shape)}{v.device}".encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(v, dict):
        for k in sorted(v, key=str):
            h.update(str(k).encode())
            feed(h, v[k])
    elif isinstance(v, (list, tuple)):
        h.update(type(v).__name__.encode())
        for x in v:
            feed(h, x)
    elif isinstance(v, np.ndarray):
        h.update(str(v.dtype).encode() + v.tobytes())
    else:
        h.update(repr(v).encode())


def digest(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    res = {}
    for k in sorted(saved):
        h = hashlib.sha256()
        feed(h, saved[k])
        res[k] = h.hexdigest()[:16]
    return res


result = {}
for name, kw in CASES.items():
    run = out / name
    if run.exists():
        shutil.rmtree(run)
    (run / "gen_0000").mkdir(parents=True)
    torch.manual_seed(5)
    build_trainer(cfg, TrainSettings(device="cpu"), log_dir=None).save(run / "gen_0000" / "model.pt")
    for g in (1, 2):
        _write_generation(run, g, 64)
    s = TrainSettings(**BASE, **kw)
    s.validate()
    if other is None:
        torch.manual_seed(7)
        learn.train_generation(run_dir=run, generation=1, init_checkpoint=run / "gen_0000" / "model.pt", prev_trainer_checkpoint=None, settings=s)
    else:
        shutil.rmtree(run)
        shutil.copytree(other / name, run)
        shutil.rmtree(run / "gen_0002" / "train", ignore_errors=True)
    torch.manual_seed(8)
    first = run / "gen_0001" / "train" / "model.pt"
    learn.train_generation(run_dir=run, generation=2, init_checkpoint=run / "gen_0000" / "model.pt", prev_trainer_checkpoint=first, settings=s)
    m = {g: json.loads((run / f"gen_{g:04d}" / "train" / "manifest.json").read_text()) for g in (1, 2)}
    result[name] = {**{f"gen{g}": digest(run / f"gen_{g:04d}" / "train" / "model.pt") for g in (1, 2)},
                    "config": {g: hashlib.sha256(json.dumps({k: m[g]["config"][k] for k in ("settings", "realised")}, sort_keys=True,
                                                           default=str).replace(str(out), "").encode()).hexdigest()[:16] for g in (1, 2)},
                    "losses": {g: m[g]["summary"]["losses"] for g in (1, 2)}, "updates": {g: m[g]["summary"]["updates"] for g in (1, 2)},
                    "continued": m[2]["summary"]["optimizer_continued"], "value_ratio": m[2]["summary"]["value_head_lr"]["realised_step_ratio"]}
    print(name, json.dumps({k: result[name][k] for k in ("updates", "continued", "value_ratio", "config")}), flush=True)
(out / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True))
