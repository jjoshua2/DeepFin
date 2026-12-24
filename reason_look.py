"""THROWAWAY: what each generation of the walk stored, and what the net of the last one says in both forms."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from chess_anti_engine.model.fast_forward import FastForward
from chess_anti_engine.replay.shard import open_shard_arrays
from chess_anti_engine.simple_rl.compiled_forward import exact_answers
from chess_anti_engine.uci.model_loader import enable_search_heads_only, load_model_from_checkpoint
from scripts import vo_search


def shards(collect):
    return sorted((collect / "shards").glob("shard_*.zarr"))


def stored(collect):
    games = [json.loads(line) for line in (collect / "games.jsonl").read_text().splitlines()]
    parts = [vo_search._rows(s) for s in shards(collect)]
    spread = np.array([np.ptp(q[v > 0]) for a in parts for v, q in zip(a["root_child_visits"], a["root_child_q"], strict=True)])
    value = np.concatenate([a["root_net_value"] for a in parts])
    how = ("games", len(games), "resigned", sum(g["resign"] is not None for g in games), "decided", sum(g["result"] != "1/2-1/2" for g in games),
           "stored rows", sum(g["rows"] for g in games), "looked at", len(spread), "under the cut", int((spread < vo_search.SPREAD_MIN).sum()))
    return " ".join(map(str, how)), [float(f"{x:.3g}") for x in np.quantile(spread, [0, .1, .5, .9])], [float(f"{x:.3g}") for x in np.quantile(value, [0, .5, 1])]


def q_of(wdl):
    p = torch.softmax(torch.from_numpy(np.asarray(wdl, dtype=np.float32)), 1).numpy()
    return p[:, 0] - p[:, 2]


def both_forms(collect):
    checkpoint = json.loads((collect / "manifest.json").read_text())["inputs"]["checkpoint"]["path"]
    parts = []
    for s in shards(collect):
        with open_shard_arrays(s, lazy=True, validate=False) as (arrays, _):
            parts.append(np.asarray(arrays["x"][:]))
    x = np.concatenate(parts).astype(np.float32)
    today = q_of(exact_answers(load_model_from_checkpoint(Path(checkpoint), device="cpu").eval(), x, "cpu")[1])
    model = load_model_from_checkpoint(Path(checkpoint), device="cpu").eval()
    enable_search_heads_only(model, volatility=False)
    fast = FastForward(model)
    with torch.no_grad():
        other = q_of(torch.cat([fast(torch.from_numpy(x[i:i + 64]))["wdl"].float() for i in range(0, len(x), 64)]).numpy())
    return f"net {'/'.join(Path(checkpoint).parts[-5:])} on {len(x)} positions: value today {today.min():.5f} to {today.max():.5f} (sd {today.std():.6f}), " \
           f"rewritten {other.min():.5f} to {other.max():.5f} (sd {other.std():.6f}), largest difference {np.abs(today - other).max():.2e}"


def as_repaired(collect):
    vo_search.SPREAD_MIN, vo_search.BEHIND_LEGACY_MIN = 1e-5, 0.0
    try:
        return vo_search.scale_shown("A", collect, 2.0)
    except ValueError as exc:
        return f"REFUSED {exc}"
    finally:
        vo_search.SPREAD_MIN, vo_search.BEHIND_LEGACY_MIN = 1e-3, 0.004


if __name__ == "__main__":
    for root in sys.argv[1:]:
        seen: dict[str, Path] = {}
        for c in sorted((c.parent for c in Path(root).glob("*/A/loop/gen_*/collect/stats.json")), key=lambda c: ("LL LM LN".index(c.parts[-5][:2]), c)):
            seen.setdefault(c.parent.name, c)  # a later link holds copies of the earlier ones' generations
        for c in seen.values():
            print(c.parts[-5][:5], c.parent.name, *stored(c), flush=True)
            print("    repaired:", as_repaired(c), flush=True)
            if c.parts[-5][:2] != "LL":
                print("   ", both_forms(c), flush=True)
