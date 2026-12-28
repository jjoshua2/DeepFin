"""Side branch only: two generations learned without the key, by whatever checkout stands on PYTHONPATH; and the comparison of two such folders.

    python tests/same_default_learns.py learns <new folder>
    python tests/same_default_learns.py same <folder> <folder>
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


def learns(at: Path) -> None:
    from chess_anti_engine.simple_rl import learn
    from tests.test_simple_rl_weight_average import _COMMON, _phase_run

    print(learn.__file__)
    for name, more in (("plain", {}), ("line", {"weight_average": "ema", "snapshot_updates": (3,), "trunk_grad_probe": True, "value_game_weighting": "sqrt"})):
        run = _phase_run(at / name)
        for g in (1, 2):
            before = run / ("gen_0000/model.pt" if g == 1 else "gen_0001/train/model.pt")
            learn.train_generation(run_dir=run, generation=g, init_checkpoint=before, prev_trainer_checkpoint=None if g == 1 else before,
                                   settings=learn.TrainSettings(**_COMMON, **more), previous_first=name == "line")


def leaves(x: Any, at: str = "") -> Any:
    """Every value with its place, so that nothing is left out unseen."""
    if isinstance(x, (dict, list)) and x:
        for k, v in x.items() if isinstance(x, dict) else enumerate(x):
            yield from leaves(v, f"{at}/{k}")
    else:
        yield at, x


def same(a: Path, b: Path) -> int:
    import numpy as np
    import torch

    from tests.test_simple_rl_aux_surprise import _same

    files = [sorted(str(p.relative_to(x)) for p in x.rglob("*") if p.is_file()) for x in (a, b)]
    assert files[0] == files[1]
    looked = {"pt": 0, "npz": 0, "json": 0}
    others: set[str] = set()
    for name in files[0]:
        p, q = a / name, b / name
        if name.endswith(".pt"):
            x, y = (torch.load(r, map_location="cpu", weights_only=False) for r in (p, q))
            for z in (x, y):
                if isinstance(z, dict):
                    z.pop("pid", None)
            assert _same(x, y), name
        elif name.endswith(".npz"):
            with np.load(p) as x, np.load(q) as y:
                assert _same({k: x[k] for k in x}, {k: y[k] for k in y}), name
        elif name.endswith(".json"):
            x, y = (dict(leaves(json.loads(r.read_text().replace(str(at), "")))) for r, at in ((p, a), (q, b)))
            assert list(x) == list(y), (name, set(x) ^ set(y))
            for k in x:
                if x[k] != y[k]:
                    others.add(f"{p.name}: {re.sub(r'[0-9]+', '#', k)}")
        else:
            continue
        looked[name.rpartition(".")[2]] += 1
    print("the same places in the same order:", looked, "Values that differ:", *sorted(others), sep="\n  ")
    assert all(looked.values())
    return 0


if __name__ == "__main__":
    sys.exit(same(Path(sys.argv[2]), Path(sys.argv[3])) if sys.argv[1] == "same" else learns(Path(sys.argv[2])))
