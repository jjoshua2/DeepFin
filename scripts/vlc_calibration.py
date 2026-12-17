"""VLC value calibration: every line's four final averages and Q247 on one common held-out set.

Reported, deciding nothing. Calibration does not judge playing strength.

The held-out set is the held-out whole games (the trainer's own 5% split) of each evaluated line's last
four generations, pooled. The GPU child only banks the WDL logits with their rows (``logits.npz``) and
writes ``done.json``; the supervisor computes the report from that file on the CPU, and ``verify``
recomputes it. Metrics come from ``simple_rl/game_weighting.py``: WDL NLL, Brier, expected-score bias
and ten-bin expected-score ECE, per position (row-weighted) and per game (each game once), with
whole-game bootstrap intervals for W minus M and L minus M.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from chess_anti_engine.simple_rl import game_weighting as gw
from scripts.tied_prepare import check, sha

LOGITS = "logits.npz"
DONE = "done.json"
REPLICATES = 2000
SEED = 0
METRICS = ("nll", "brier", "bias")


def models(run: Path, bank: Path, finals: dict[str, list[int]]) -> dict[str, Path]:
    """Name -> playing average: each evaluated line's final four, then Q247."""
    from scripts.vlc_checks import BASE, SOURCE

    out = {f"{line}{g}": run / line / f"loop/gen_{g:04d}/train/model_avg.pt" for line, gens in finals.items()
           for g in gens}
    out[f"Q{BASE}"] = bank / SOURCE / f"loop/gen_{BASE:04d}/train/model_avg.pt"
    return out


def sources(run: Path, finals: dict[str, list[int]]) -> list[Path]:
    return [run / line / f"loop/gen_{g:04d}/collect" for line, gens in finals.items() for g in gens]


def evaluate(run: Path, bank: Path, finals: dict[str, list[int]], out: Path, device: str = "cuda") -> None:
    """GPU child: forward every model over the pooled held-out rows and bank the logits. Never overwrites."""
    from chess_anti_engine.simple_rl.learn import _forward
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint
    from scripts.value_game_weighting_screen import VALUE_KEYS, _combine, _load, _source_tables

    nets = models(run, bank, finals)
    digests = {name: sha(path) for name, path in nets.items()}
    srcs = _source_tables(sources(run, finals))
    loaded = {name: load_model_from_checkpoint(path, device=device) for name, path in nets.items()}
    parts, logits = [], {name: [] for name in nets}
    for s in srcs:
        rows = _load(s, held=True, keys=("x", *VALUE_KEYS))
        for name, model in loaded.items():
            logits[name].append(_forward(model, rows["x"], device, batch=1024)[1])
        del rows["x"]
        parts.append(rows)
    c = _combine(srcs, parts)
    ply = np.concatenate([s["table"].ply[s["held"]] for s in srcs])
    arrays = {f"logits_{name}": np.concatenate(v).astype(np.float32) for name, v in logits.items()}
    out.mkdir()
    payload: dict[str, Any] = {"game": c["game"], "game_source": c["game_source"], "game_ids": c["game_ids"],
                               "ply": ply, "value": c["value"], "target": c["target"], **arrays}
    with (out / LOGITS).open("xb") as f:
        np.savez(f, **payload)
    done = {"models": digests, "sources": [str(p) for p in sources(run, finals)], "logits_sha256": sha(out / LOGITS)}
    with (out / DONE).open("x") as f:
        json.dump(done, f, sort_keys=True)


def _ece_bootstrap(game: np.ndarray, mask: np.ndarray, arm: dict, control: dict, how: str) -> dict[str, Any]:
    """Whole-game bootstrap of the ECE difference (arm minus control), same draws as paired_bootstrap's seed."""
    local, _, _ = gw.dense_game_index(np.zeros(int(mask.sum()), np.int64), game[mask])
    n_games = int(local.max()) + 1
    rng = np.random.default_rng(SEED)

    def ece(m: dict, counts: np.ndarray) -> float:
        e, s = m["expected_score"][mask], m["outcome_score"][mask]
        w = counts[local].astype(np.float64)
        if how == "game":
            per = np.bincount(local, minlength=n_games).astype(np.float64)
            w = w / per[local]
        bins = np.clip(((e + 1.0) / 2.0 * gw.ECE_BINS).astype(np.int64), 0, gw.ECE_BINS - 1)
        wb = np.bincount(bins, weights=w, minlength=gw.ECE_BINS)
        diff = np.bincount(bins, weights=w * e, minlength=gw.ECE_BINS) - np.bincount(bins, weights=w * s,
                                                                                    minlength=gw.ECE_BINS)
        return float(np.abs(diff[wb > 0]).sum() / w.sum())

    ones = np.ones(n_games, np.int64)
    point = ece(arm, ones) - ece(control, ones)
    draws = []
    for _ in range(REPLICATES):
        k = np.bincount(rng.integers(0, n_games, n_games), minlength=n_games)
        draws.append(ece(arm, k) - ece(control, k))
    return {"diff": point, "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]}


def report(folder: Path, finals: dict[str, list[int]]) -> dict[str, Any]:
    """The calibration report, recomputed from the banked logits alone. CPU only."""
    done = json.loads((folder / DONE).read_bytes())
    check(done["logits_sha256"] == sha(folder / LOGITS), "calibration logits changed")
    with np.load(folder / LOGITS) as z:
        data = {k: z[k] for k in z.files}
    game, value, target = data["game"], gw.binary_mask(data["value"], len(data["game"])), data["target"]
    check(bool(value.any()), "no held-out value rows")
    names = sorted(k[len("logits_"):] for k in data if k.startswith("logits_"))
    check(set(names) == set(done["models"]), "calibration model roster")
    rows = {name: gw.row_value_metrics(data[f"logits_{name}"], target) for name in names}
    per_model = {name: {how: gw.calibration_summary(game, value, rows[name], how) for how in ("row", "game")}
                 for name in names}
    # A line's row metrics: the mean over its four final averages.
    line_rows = {}
    for line, gens in finals.items():
        members = [rows[f"{line}{g}"] for g in gens]
        line_rows[line] = {k: np.mean([m[k] for m in members], axis=0) for k in members[0]}
    per_line = {line: {how: gw.calibration_summary(game, value, m, how) for how in ("row", "game")}
                for line, m in line_rows.items()}
    paired = {}
    for line in sorted(set(finals) - {"M"}):
        p = gw.paired_bootstrap(game, value, line_rows[line], line_rows["M"], replicates=REPLICATES, seed=SEED,
                                metrics=METRICS)
        p["ece_expected_score"] = {
            "row_weighted": _ece_bootstrap(game, value, line_rows[line], line_rows["M"], "row"),
            "game_weighted": _ece_bootstrap(game, value, line_rows[line], line_rows["M"], "game"),
        }
        paired[f"{line}-M"] = p
    shares = {}
    for line in finals:
        idx = [i for i, src in enumerate(done["sources"]) if f"/{line}/loop/" in src]
        shares[line] = int(np.isin(data["game_source"][game][value], idx).sum())
    return {
        "schema": "VLC_CALIBRATION_V1",
        "note": "calibration does not judge playing strength; reported, deciding nothing",
        "target": "game outcome (wdl_target) on network-turn rows of held-out whole games",
        "logits_sha256": done["logits_sha256"],
        "models": done["models"],
        "heldout_games": int(np.unique(game[value]).size),
        "heldout_value_rows": int(value.sum()),
        "value_rows_by_line": shares,
        "per_model": per_model,
        "per_line": per_line,
        "paired": paired,
        "bootstrap": {"replicates": REPLICATES, "seed": SEED, "unit": "whole game"},
    }


def digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
