"""This branch only: how often is a collect with the compiled net on a processor another one than its twin, and what differs then?"""
import json
import os
import shutil
from pathlib import Path

import numpy as np

from chess_anti_engine.replay.shard import load_shard_arrays
from chess_anti_engine.simple_rl import collect
from scripts.simple_rl_collect_gates import _shards, content_digest
from tests.simple_rl_helpers import quiet_stockfish
from tests.test_collect_compiled_forward import _collect, _settings


def _arrays(gen):
    out = {}
    for s in _shards(gen):
        a, _ = load_shard_arrays(s, lazy=False, validate=True)
        out |= {f"{s.name}/{k}": np.asarray(a[k]) for k in a}
        with np.load(s.with_name(s.name.replace(".zarr", ".meta.npz"))) as z:
            out |= {f"{s.name}/meta/{k}": z[k] for k in z.files}
    return out


def _programs(run):
    root = run / "forward-cache"
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def test_twins(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(collect, "_open_stockfish", quiet_stockfish)
    first, seen = None, {}
    for k in range(int(os.environ["TIMES"])):
        given = tmp_path / f"g{k}"
        given.mkdir()
        for g in (1, 2):
            stats, gen = _collect(given, _settings(eval_chunk_rows=96, games=2), g)
        d = content_digest(gen)["content_sha256"]
        seen[d] = seen.get(d, 0) + 1
        now = {"digest": d, "arrays": _arrays(gen), "programs": _programs(given / "run"), "nets": {g: content(given / f"net{g}.pt") for g in (1, 2)},
               "said": [p.get("compiled_forward") for p in stats["procs"]], "games": (gen / "games.jsonl").read_text()}
        with capsys.disabled():
            print(k, d[:12], stats["rows"], flush=True)
            if first is None:
                first = now
                print(json.dumps(now["said"]), len(now["programs"]))
            elif d != first["digest"]:
                print("OTHER. nets the same:", now["nets"] == first["nets"], "games file the same:", now["games"] == first["games"], json.dumps(now["said"]))
                print("programs only in the first:", sorted(set(first["programs"]) - set(now["programs"]))[:8], "only here:", sorted(set(now["programs"]) - set(first["programs"]))[:8])
                for name in sorted(set(first["arrays"]) | set(now["arrays"])):
                    a, b = first["arrays"].get(name), now["arrays"].get(name)
                    if a is None or b is None or a.shape != b.shape:
                        print("  ", name, None if a is None else a.shape, None if b is None else b.shape)
                    elif a.tobytes() != b.tobytes():
                        rows = np.flatnonzero((a != b).reshape(len(a), -1).any(1)) if a.ndim else []
                        far = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.dtype.kind in "fiub" else None
                        print("  ", name, a.dtype, a.shape, "rows", rows[:10], len(rows), "most", far)
        shutil.rmtree(given)
    with capsys.disabled():
        print("digests:", seen)
    assert len(seen) == 1


def content(path: Path) -> str:
    import hashlib

    import torch

    h = hashlib.sha256()
    state = torch.load(path, map_location="cpu", weights_only=False)

    def walk(x):
        if isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode())
                walk(x[k])
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
        elif isinstance(x, torch.Tensor):
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(repr(x).encode())
    walk(state)
    return h.hexdigest()[:16]
