#!/usr/bin/env python3
"""Readouts for moving RL work to a new Torch/CUDA stack (docs/operations.md, "Moving RL work to a
new Torch/CUDA stack"). CPU only: it compares files that other runs wrote and loads no model.

    PYTHONPATH=. python scripts/stack_equivalence.py forward A.npz B.npz --rows ROWS.npz \
        [--mask MASK.npz:KEY [--mask-invert]] [--name base] --out pair.json
    PYTHONPATH=. python scripts/stack_equivalence.py search <collect A> <collect B> --out pair.json
    PYTHONPATH=. python scripts/stack_equivalence.py judge --repeat old_vs_old.json \
        --candidate new_vs_old.json [--multiple 3]

``forward`` reads two ``rl_audit_score.py forward`` outputs (``pol_<name>`` / ``wdl_<name>``),
refuses either one unless it was forwarded on these exact rows, and reports policy (legal softmax)
and WDL disagreement on the rows the mask keeps.

``search`` joins two collects' fresh-root rows (``root_start_visits == 0``) on
``(opening_id, ply_index, x_hash)`` and reports disagreement in ``root_child_visits``,
``root_log_prior`` and ``root_net_wdl``, the outputs of the production collect evaluator. Until
the first numerical divergence the two collects play the same positions, so every game's first
fresh root joins. The judged figures use those first roots; later joined rows are reported only.

``judge`` holds a candidate pair (new stack vs old) to a repeat pair (old stack vs old stack, the
same rows and the same readout). Each disagreement figure must be at most ``--multiple`` times
the repeat's. No tolerance is fixed in advance. A repeat figure of exactly 0 with a non-zero
candidate figure cannot be scaled. The verdict is then DEGENERATE_REPEAT (exit 2), and the repeat
is re-run with a kernel-shape perturbation, as the operations section describes.
Exit 0 PASS, 1 FAIL, 2 DEGENERATE_REPEAT.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT_FIELDS = ("root_child_visits", "root_log_prior", "root_net_wdl", "root_start_visits")


def _softmax(z: np.ndarray, legal: np.ndarray | None = None) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if legal is not None:
        z = np.where(legal, z, -np.inf)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward_pair(a: dict[str, np.ndarray], b: dict[str, np.ndarray], legal: np.ndarray, keep: np.ndarray,
                 name: str = "base") -> dict[str, Any]:
    """Disagreement between two forwards of one net on the kept audit rows."""
    pol_a, pol_b = a[f"pol_{name}"], b[f"pol_{name}"]
    wdl_a, wdl_b = a[f"wdl_{name}"], b[f"wdl_{name}"]
    pa, pb = _softmax(pol_a, legal)[keep], _softmax(pol_b, legal)[keep]
    wa, wb = _softmax(wdl_a)[keep], _softmax(wdl_b)[keep]
    dp, dw = np.abs(pa - pb), np.abs(wa - wb)
    return {
        "kind": "forward",
        "rows": int(keep.sum()),
        "bitwise_equal": bool(np.array_equal(pol_a[keep], pol_b[keep]) and np.array_equal(wdl_a[keep], wdl_b[keep])),
        "disagreement": {
            "argmax_disagreement": float(np.mean(pa.argmax(1) != pb.argmax(1))),
            "policy_max_abs": float(dp.max()),
            "policy_mean_abs": float(dp.mean()),
            "wdl_max_abs": float(dw.max()),
            "wdl_mean_abs": float(dw.mean()),
        },
    }


def _fresh_roots(collect_dir: Path) -> dict[tuple[str, int, int], dict[str, np.ndarray]]:
    from chess_anti_engine.replay.shard import load_shard_arrays
    from chess_anti_engine.simple_rl.common import resolve_collect_dir

    shards = sorted((resolve_collect_dir(collect_dir) / "shards").glob("shard_*.zarr"))
    if not shards:
        raise SystemExit(f"no shards under {collect_dir}")
    out: dict[tuple[str, int, int], dict[str, np.ndarray]] = {}
    for s in shards:
        arrs, _ = load_shard_arrays(s, lazy=False, validate=True)
        missing = [k for k in ROOT_FIELDS if k not in arrs]
        if missing:
            raise SystemExit(f"{s}: no {missing}; this readout needs the collect's root statistics")
        cols = {k: np.asarray(arrs[k]) for k in ROOT_FIELDS}
        with np.load(s.with_name(s.name.replace(".zarr", ".meta.npz"))) as m:
            oid, ply, xh = m["opening_id"], m["ply_index"], m["x_hash"]
        for i in np.flatnonzero(cols["root_start_visits"] == 0):
            out[(str(oid[i]), int(ply[i]), int(xh[i]))] = {k: v[i] for k, v in cols.items()}
    return out


def _root_stats(a: dict, b: dict, keys: list[tuple[str, int, int]]) -> dict[str, Any]:
    va = np.stack([a[k]["root_child_visits"] for k in keys]).astype(np.float64)
    vb = np.stack([b[k]["root_child_visits"] for k in keys]).astype(np.float64)
    pa = np.clip(va, 0, None) / np.maximum(np.clip(va, 0, None).sum(1, keepdims=True), 1)
    pb = np.clip(vb, 0, None) / np.maximum(np.clip(vb, 0, None).sum(1, keepdims=True), 1)
    la = np.stack([a[k]["root_log_prior"] for k in keys]).astype(np.float64)
    lb = np.stack([b[k]["root_log_prior"] for k in keys]).astype(np.float64)
    fa, fb = np.isfinite(la), np.isfinite(lb)
    both = fa & fb
    wa = np.stack([a[k]["root_net_wdl"] for k in keys]).astype(np.float64)
    wb = np.stack([b[k]["root_net_wdl"] for k in keys]).astype(np.float64)
    return {
        "rows": len(keys),
        "visits_bitwise_equal": bool(np.array_equal(va, vb)),
        "disagreement": {
            "top_visit_disagreement": float(np.mean(va.argmax(1) != vb.argmax(1))),
            "visit_mean_tv": float(0.5 * np.abs(pa - pb).sum(1).mean()),
            "log_prior_max_abs": float(np.abs(np.where(both, la - lb, 0.0)).max()),
            "prior_support_mismatch_rows": float(np.mean((fa != fb).any(1))),
            "wdl_max_abs": float(np.abs(wa - wb).max()),
        },
    }


def search_pair(a: dict, b: dict) -> dict[str, Any]:
    keys = sorted(set(a) & set(b))
    if not keys:
        raise SystemExit("no fresh root joins on (opening_id, ply_index, x_hash): not the same openings and seed")
    first: dict[str, tuple[str, int, int]] = {}
    for k in keys:
        if k[0] not in first or k[1] < first[k[0]][1]:
            first[k[0]] = k
    judged = _root_stats(a, b, sorted(first.values()))
    return {"kind": "search", "rows": judged["rows"], "visits_bitwise_equal": judged["visits_bitwise_equal"],
            "disagreement": judged["disagreement"],
            "all_joined_reported_only": _root_stats(a, b, keys),
            "unjoined_fresh_roots": {"a": len(set(a) - set(b)), "b": len(set(b) - set(a))}}


def judge(repeat: dict[str, Any], candidate: dict[str, Any], multiple: float) -> dict[str, Any]:
    if repeat.get("kind") != candidate.get("kind"):
        raise SystemExit(f"repeat is a {repeat.get('kind')} readout, candidate a {candidate.get('kind')} one")
    if repeat.get("rows_sha256") != candidate.get("rows_sha256"):
        raise SystemExit("repeat and candidate were read on different rows")
    per: dict[str, dict[str, Any]] = {}
    for name, r in repeat["disagreement"].items():
        c = float(candidate["disagreement"][name])
        r = float(r)
        if c <= multiple * r:
            status = "ok"
        elif r == 0.0:
            status = "degenerate"
        else:
            status = "fail"
        per[name] = {"repeat": r, "candidate": c, "limit": multiple * r, "status": status}
    statuses = {v["status"] for v in per.values()}
    verdict = "FAIL" if "fail" in statuses else ("DEGENERATE_REPEAT" if "degenerate" in statuses else "PASS")
    return {"kind": repeat["kind"], "multiple": multiple, "verdict": verdict, "figures": per}


EXIT = {"PASS": 0, "FAIL": 1, "DEGENERATE_REPEAT": 2}


def _write(obj: dict[str, Any], out: str | None) -> None:
    text = json.dumps(obj, indent=1, sort_keys=True)
    if out:
        Path(out).write_text(text + "\n")
    print(text)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forward")
    f.add_argument("a")
    f.add_argument("b")
    f.add_argument("--rows", required=True)
    f.add_argument("--mask", default=None, metavar="FILE.npz:KEY")
    f.add_argument("--mask-invert", action="store_true", help="keep rows where the mask is false (e.g. leak)")
    f.add_argument("--name", default="base")
    f.add_argument("--out", default=None)
    s = sub.add_parser("search")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--out", default=None)
    j = sub.add_parser("judge")
    j.add_argument("--repeat", required=True)
    j.add_argument("--candidate", required=True)
    j.add_argument("--multiple", type=float, default=3.0)
    a = p.parse_args(argv)

    if a.cmd == "forward":
        from scripts.rl_audit_score import load_priors, load_rows

        rows = load_rows(Path(a.rows), a.mask, invert=a.mask_invert)
        res = forward_pair(load_priors(Path(a.a), rows), load_priors(Path(a.b), rows),
                           rows["legal"].astype(bool), rows["_keep"], a.name)
        res["rows_sha256"] = rows["_record"]["rows_sha256"]
        res["inputs"] = {"a": a.a, "b": a.b, "rows": rows["_record"]}
        _write(res, a.out)
        return 0
    if a.cmd == "search":
        res = search_pair(_fresh_roots(Path(a.a)), _fresh_roots(Path(a.b)))
        res["rows_sha256"] = None  # collects are matched by the join itself
        res["inputs"] = {"a": a.a, "b": a.b}
        _write(res, a.out)
        return 0
    res = judge(json.loads(Path(a.repeat).read_text()), json.loads(Path(a.candidate).read_text()), a.multiple)
    _write(res, None)
    return EXIT[res["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
