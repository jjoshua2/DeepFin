"""Which tensors of today's net are in the matrix group of block_all_smolgen? Read off the live optimizer, by module identity."""
import json
import sys

sys.path.insert(0, sys.argv[1])
NET = sys.argv[2]
import torch

torch.set_num_threads(1)
import chess_anti_engine
assert chess_anti_engine.__file__.startswith(sys.argv[1])
from chess_anti_engine.model.transformer import Smolgen
from chess_anti_engine.simple_rl import learn
from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer
from chess_anti_engine.uci.model_loader import model_config_from_arch

arch = json.load(open(NET))
from chess_anti_engine.model import ARCH_SCHEMA_VERSION
cfg = model_config_from_arch({"_schema_version": ARCH_SCHEMA_VERSION, **arch}) if "_schema_version" not in arch else model_config_from_arch(arch)
for opt in ("muon", "aurora"):
    torch.manual_seed(1)
    s = TrainSettings(device="cpu", optimizer=opt, matrix_optimizer_scope="block_all_smolgen", aux_optimizer="nadamw",
                      matrix_lr_multiplier=5.0, value_head_lr_mult=0.5, lr=1e-3, **({"aurora_wide_polar": True} if opt == "aurora" else {}))
    s.validate()
    t = build_trainer(cfg, s, log_dir=None)
    names = {id(p): n for n, p in t.model.named_parameters()}
    by = [[names[id(p)] for p in g["params"]] for g in t.opt.param_groups]
    assert sorted(sum(by, [])) == sorted(n for n, p in t.model.named_parameters() if p.requires_grad)
    matrix = {n for g, x in zip(t.opt.param_groups, by) if g.get("use_muon") or g.get("use_aurora") for n in x}
    params = dict(t.model.named_parameters())
    smol = {names[id(p)] for m in t.model.modules() if isinstance(m, Smolgen) for p in m.parameters()}
    total = sum(p.numel() for p in params.values())
    print(opt, "matrix tensors", len(matrix), "numbers", sum(params[n].numel() for n in matrix), "of", total,
          round(sum(params[n].numel() for n in matrix) / total, 4), "groups", [len(x) for x in by])
    print("  smolgen tensors by module class:", len(smol), "of ndim>=2:", len({n for n in smol if params[n].ndim >= 2}))
    print("  smolgen matrices missing from the group:", sorted(n for n in smol if params[n].ndim >= 2 and n not in matrix))
    print("  non-matrices in the group:", [n for n in matrix if params[n].ndim != 2])
    print("  members outside blocks and Smolgen modules:", sorted(n for n in matrix if not n.startswith("blocks.") and n not in smol))
    print("  value head in the group:", [n for n in matrix if n.startswith("value")])
    if opt == "muon":
        shapes = {}
        for n in matrix:
            shapes.setdefault(tuple(params[n].shape), []).append(n)
        for k, v in sorted(shapes.items()):
            print("   ", k, len(v), sorted(v)[0], "init rms %.4f" % float(params[sorted(v)[0]].pow(2).mean().sqrt()))
        rest = sorted(((params[n].numel(), n, tuple(params[n].shape)) for n in params if n not in matrix and params[n].ndim >= 2), reverse=True)
        print("  ndim>=2 outside:", rest[:24])
