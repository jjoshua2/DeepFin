"""Readout of a two-leg BT4 node-odds contrast: (arm vs BT4) - (control vs BT4), paired by opening.

Reads the chunk files ``bt4_node_odds_match.py`` writes (``games_<leg>_c<NN>.jsonl`` + ``summary_<leg>_c<NN>.json``).
Only chunks with a summary (complete) in BOTH legs are read, so a stopped run reads balanced legs and a
partial chunk is never mixed in. Each leg's score is the mean of our points over its finished games; Elo is
the logistic map of that score. The contrast is Elo(arm) - Elo(control). Its 95 % interval is a percentile
bootstrap over opening pairs drawn jointly for both legs (the same pair ids in each resample), so the
correlation between legs through the opening is kept. Unresolved games (``*``) are not scored and are counted.

The registered rule (docs/experiments/2026-12-03-g1-vs-bt4-independent-reference.md) applies only when every
planned chunk is complete in both legs; otherwise the verdict is ``INCOMPLETE`` and the numbers are reported.

usage: bt4_node_odds_readout.py GAMES_DIR --control SL --arm G1 --chunks 20 --out readout.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

BOOTSTRAP_SEED = 20261203
BOOTSTRAP_N = 10_000
UNRESOLVED_FLAG_FRAC = 0.01
SUMMARY_RE = re.compile(r"^summary_(?P<leg>.+)_c(?P<chunk>\d+)\.json$")


def elo(score: float) -> float:
    """Logistic Elo of a score in (0, 1); +-inf at the ends."""
    if score <= 0.0:
        return -math.inf
    if score >= 1.0:
        return math.inf
    return 400.0 * math.log10(score / (1.0 - score))


def complete_chunks(games_dir: Path, leg: str) -> set[int]:
    out = set()
    for p in games_dir.glob(f"summary_{leg}_c*.json"):
        m = SUMMARY_RE.match(p.name)
        if m and m.group("leg") == leg:
            out.add(int(m.group("chunk")))
    return out


def load_leg(games_dir: Path, leg: str, chunks: Sequence[int]) -> list[dict[str, Any]]:
    rows = []
    for k in chunks:
        with open(games_dir / f"games_{leg}_c{k:02d}.jsonl", encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    return rows


def pair_points(rows: Sequence[Mapping[str, Any]]) -> dict[int, tuple[float, int]]:
    """pair_id -> (sum of our points, finished games); unresolved games add nothing."""
    acc: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        entry = acc[int(r["pair_id"])]  # a pair with only unresolved games still exists (0 games)
        if r.get("our_score") is not None:
            entry[0] += float(r["our_score"])
            entry[1] += 1
    return {k: (v[0], int(v[1])) for k, v in acc.items()}


def leg_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    scores = [r["our_score"] for r in rows if r.get("our_score") is not None]
    n = len(scores)
    s = float(np.mean(scores)) if n else float("nan")
    return {
        "games": len(rows), "finished": n, "unresolved": len(rows) - n,
        "unresolved_flag": (len(rows) - n) > UNRESOLVED_FLAG_FRAC * max(1, len(rows)),
        "W": sum(x == 1.0 for x in scores), "D": sum(x == 0.5 for x in scores), "L": sum(x == 0.0 for x in scores),
        "draw_rate": (sum(x == 0.5 for x in scores) / n) if n else float("nan"),
        "score": s, "elo_vs_bt4": elo(s) if n else float("nan"),
    }


def bootstrap_contrast(
    control: Mapping[int, tuple[float, int]], arm: Mapping[int, tuple[float, int]], *,
    n: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Point and 95 % percentile intervals, resampling the pair ids both legs share."""
    ids = sorted(set(control) & set(arm))
    if not ids:
        raise ValueError("no opening pair is in both legs")
    c = np.array([control[i] for i in ids], dtype=float)
    a = np.array([arm[i] for i in ids], dtype=float)

    def elos(cs: np.ndarray, as_: np.ndarray) -> tuple[float, float]:
        return elo(cs[0] / cs[1]), elo(as_[0] / as_[1])

    ec, ea = elos(c.sum(0), a.sum(0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n, len(ids)))
    cs, as_ = c[idx].sum(1), a[idx].sum(1)          # (n, 2): points, games
    sc, sa = cs[:, 0] / cs[:, 1], as_[:, 0] / as_[:, 1]
    with np.errstate(divide="ignore"):
        bc = 400.0 * np.log10(sc / (1.0 - sc))
        ba = 400.0 * np.log10(sa / (1.0 - sa))
    diff = ba - bc

    def ci(x: np.ndarray) -> list[float]:
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    return {
        "pairs": len(ids), "contrast": ea - ec, "contrast_ci95": ci(diff),
        "control_elo": ec, "control_elo_ci95": ci(bc), "arm_elo": ea, "arm_elo_ci95": ci(ba),
        "bootstrap_n": n, "bootstrap_seed": seed, "resampling_unit": "opening pair (joint across legs)",
    }


def verdict(lo: float, hi: float, *, complete: bool) -> str:
    if not complete:
        return "INCOMPLETE"
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "UNREAD: no finite interval (a leg has no finished game in some resample)"
    if lo > 0:
        return "gain holds vs an independent reference"
    if hi < 0:
        return "inverts: the self-play gain is ruler-specific"
    return f"NOT RESOLVED (half-width {(hi - lo) / 2:.1f} Elo)"


def json_safe(x: Any) -> Any:
    """Non-finite floats (no finished game, a 0 or 1 score) become null: strict JSON, never ``NaN``."""
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def readout(games_dir: Path, control: str, arm: str, planned_chunks: int) -> dict[str, Any]:
    both = sorted(complete_chunks(games_dir, control) & complete_chunks(games_dir, arm))
    rows_c, rows_a = load_leg(games_dir, control, both), load_leg(games_dir, arm, both)
    boot: dict[str, Any]
    if both:
        boot = bootstrap_contrast(pair_points(rows_c), pair_points(rows_a))
    else:  # stopped before any chunk finished in both legs: still a readout, never a crash
        boot = {"pairs": 0, "contrast": math.nan, "contrast_ci95": [math.nan, math.nan],
                "control_elo": math.nan, "control_elo_ci95": [math.nan, math.nan],
                "arm_elo": math.nan, "arm_elo_ci95": [math.nan, math.nan]}
    complete = bool(both) and len(both) == planned_chunks and set(both) == set(range(planned_chunks))
    lo, hi = boot["contrast_ci95"]
    replication = [r for r in rows_c if int(r["pair_id"]) < 200]
    return {
        "control": control, "arm": arm, "planned_chunks": planned_chunks, "chunks_read": both,
        "complete": complete, "verdict": verdict(lo, hi, complete=complete), **boot,
        "legs": {control: leg_stats(rows_c), arm: leg_stats(rows_a)},
        "report_only": {
            "control_pairs_0_199": leg_stats(replication) if replication else None,
            "banked_sl_s64_n1_pairs_0_199": {"score": 0.49375, "games": 400, "note":
                                             "2026-11-21 bank, seed 20261121, claimable draw rule, older code"},
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("games_dir", type=Path)
    ap.add_argument("--control", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--chunks", type=int, required=True, help="planned chunks per leg (c00 .. c<N-1>)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    out = readout(args.games_dir, args.control, args.arm, args.chunks)
    args.out.write_text(json.dumps(json_safe(out), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(json_safe({k: out[k] for k in ("verdict", "contrast", "contrast_ci95", "pairs", "complete")})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
