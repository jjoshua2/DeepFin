"""Two generations trained with the line's settings (small numbers, a CPU), by main's learner and by the changed one: the same
bits. This branch only. ``python tests/same_phase.py`` compares; ``... train <dir> <how>`` is one training."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LEARN = ROOT / "chess_anti_engine/simple_rl/learn.py"
BASE = "a86fb9eed79e3d16ad8ffb16dab71e4ae56a3d65"  # main, where the change begins


def train(where: Path, how: str) -> None:
    from dataclasses import replace

    import numpy as np
    import torch

    from chess_anti_engine.simple_rl import learn
    from tests.simple_rl_helpers import save_tiny_checkpoint
    from tests.test_learner_refusals import LINE
    from tests.test_simple_rl_learn import _write_generation
    from tests.test_simple_rl_value_game_weighting import _relabel

    torch.set_num_threads(1)
    run = where / "run"
    (run / "gen_0000").mkdir(parents=True)
    net = save_tiny_checkpoint(run / "gen_0000" / "model.pt")
    settings = replace(learn.TrainSettings(**LINE), device="cpu", use_amp=False, batch_size=8, holdout_frac=0.25,
                       snapshot_updates=(2,), warmup_steps=4)
    before = None
    for g in (1, 2):
        _write_generation(run, g, 48)
        _relabel(run / f"gen_{g:04d}" / "collect", 1000 * g + np.repeat(np.arange(12), 4))
        learn.train_generation(run_dir=run, generation=g, init_checkpoint=before or net, prev_trainer_checkpoint=before,
                               settings=settings, resume_files=how == "by hand", previous_first=how != "by hand")
        before = run / f"gen_{g:04d}" / "train" / "model.pt"


def leaves(x: Any, at: str = "") -> dict[str, Any]:
    if isinstance(x, dict):
        return {k: v for name, sub in x.items() for k, v in leaves(sub, f"{at}/{name}").items()}
    if isinstance(x, list):
        return {k: v for i, sub in enumerate(x) for k, v in leaves(sub, f"{at}/{i}").items()}
    return {at: x}


def contents(path: Path) -> str:
    """The digest of everything in a checkpoint: Trainer.save's file itself differs from one run of main to the next."""
    import hashlib

    import torch

    h = hashlib.sha256()

    def add(x: Any, at: str) -> None:
        if isinstance(x, dict):
            for k in x:
                add(x[k], f"{at}/{k}")
        elif isinstance(x, (list, tuple)):
            for i, y in enumerate(x):
                add(y, f"{at}/{i}")
        else:
            h.update(f"{at}:{type(x).__name__}:".encode())
            h.update(x.contiguous().numpy().tobytes() if torch.is_tensor(x) else repr(x).encode())
    add(torch.load(path, map_location="cpu", weights_only=False), "")
    return h.hexdigest()


def reads(run: Path) -> dict[str, Any]:
    import hashlib

    out: dict[str, Any] = {"probe": hashlib.sha256((run / "probe.npz").read_bytes()).hexdigest()}
    for g in (1, 2):
        d = run / f"gen_{g:04d}" / "train"
        out |= leaves(json.loads((d / "manifest.json").read_text()), f"{g}/manifest")
        out |= leaves(json.loads((d / "metrics.json").read_text()), f"{g}/metrics")
        out[f"{g}/whole net"] = contents(d / "model.pt")
        out[f"{g}/files"] = sorted(str(p.relative_to(d)) for p in d.rglob("*"))
    return out


def main() -> int:
    new = LEARN.read_text()
    old = subprocess.run(["git", "show", f"{BASE}:chess_anti_engine/simple_rl/learn.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert old != new
    where, bad = Path(tempfile.gettempdir()) / "same_phase", 0
    for how in ("as the line", "by hand"):
        got = {}
        for name, text in (("main", old), ("main again", old), ("changed", new)):
            shutil.rmtree(where, ignore_errors=True)
            LEARN.write_text(text)
            try:
                subprocess.run([sys.executable, __file__, "train", str(where), how], cwd=ROOT, check=True)
            finally:
                LEARN.write_text(new)
            got[name] = reads(where / "run")
        a, b, c = got["main"], got["main again"], got["changed"]
        assert set(a) == set(b)
        clock = {k for k in a if a[k] != b[k]}
        moved = {k for k in set(a) | set(c) if a.get(k) != c.get(k)}
        shas = sorted(k for k in a if "/manifest/outputs/" in k and k.endswith("/sha256") and "/outputs/model/" not in k)
        assert len(shas) == 10, shas
        shas += ["1/whole net", "2/whole net"]
        print(f"{how}: {len(a)} values; {len(clock)} differ between two runs of main (times): {sorted(clock)}")
        print(f"{how}: main against the change: {sorted(moved - clock - {'1/manifest/git/dirty', '2/manifest/git/dirty'})} differ besides; "
              f"{len(shas)} sealed files (the nets of the trainer by their contents) and the probe equal: {all(a[k] == c[k] for k in [*shas, 'probe'])}", flush=True)
        bad += bool(moved - clock - {"1/manifest/git/dirty", "2/manifest/git/dirty"}) or any(a[k] != c[k] for k in [*shas, "probe"])
    return int(bool(bad))


if __name__ == "__main__":
    if sys.argv[1:2] == ["train"]:
        train(Path(sys.argv[2]), sys.argv[3])
    else:
        sys.exit(main())
