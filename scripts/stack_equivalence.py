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
``(opening_id, ply_index, x_hash)`` (rows whose ``has_root_*`` flags are all set; an opening played
by more than one game is excluded, since the key cannot tell its games apart) and reports disagreement in ``root_child_visits``,
``root_log_prior`` and ``root_net_wdl``, the outputs of the production collect evaluator. Until
the first numerical divergence the two collects play the same positions, so every game's first
fresh root joins. The judged figures use those first roots; later joined rows are reported only.

``judge`` holds a candidate pair (new stack vs old) to a repeat pair (old stack vs old stack, the
same rows and the same readout; both pairs must have judged the same row selection, i.e. the same
mask or the same joined roots). Each disagreement figure must be at most ``--multiple`` times
the repeat's (``--multiple`` 3 is a proposed default, pending the owner). No tolerance is fixed in
advance. ``--figures a,b`` judges a named subset. A repeat figure of exactly 0 with a non-zero
candidate figure cannot be scaled. The verdict is then DEGENERATE_REPEAT, and the repeat is re-run
with a kernel-shape perturbation, as the operations section describes. A failing figure outranks a
degenerate one. Inputs that cannot be judged are refused: different kinds, rows or selections, the
same readout as both pairs, no figures, unequal figure sets, or unknown ``--figures``.
Exit 0 PASS, 1 FAIL, 2 REFUSED, 3 DEGENERATE_REPEAT.
"""
from __future__ import annotations

import argparse
import hashlib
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
        "selection_sha256": hashlib.sha256(np.flatnonzero(keep).astype(np.int64).tobytes()).hexdigest(),
        "bitwise_equal": bool(np.array_equal(pol_a[keep], pol_b[keep]) and np.array_equal(wdl_a[keep], wdl_b[keep])),
        "disagreement": {
            "argmax_disagreement": float(np.mean(pa.argmax(1) != pb.argmax(1))),
            "policy_max_abs": float(dp.max()),
            "policy_mean_abs": float(dp.mean()),
            "wdl_max_abs": float(dw.max()),
            "wdl_mean_abs": float(dw.mean()),
        },
    }


def _fresh_roots(collect_dir: Path) -> tuple[dict[tuple[str, int, int], dict[str, np.ndarray]], int]:
    """(fresh roots of single-occurrence openings keyed for the join, openings excluded as repeated)."""
    from chess_anti_engine.replay.shard import load_shard_arrays
    from chess_anti_engine.simple_rl.common import resolve_collect_dir

    shards = sorted((resolve_collect_dir(collect_dir) / "shards").glob("shard_*.zarr"))
    if not shards:
        raise SystemExit(f"no shards under {collect_dir}")
    found: list[tuple[tuple[str, int, int], int, dict[str, np.ndarray]]] = []
    for s in shards:
        arrs, _ = load_shard_arrays(s, lazy=False, validate=True)
        missing = [k for k in ROOT_FIELDS if k not in arrs]
        if missing:
            raise SystemExit(f"{s}: no {missing}; this readout needs the collect's root statistics")
        cols = {k: np.asarray(arrs[k]) for k in ROOT_FIELDS}
        flags = {k: np.asarray(arrs[f"has_{k}"]) if f"has_{k}" in arrs else None for k in ROOT_FIELDS}
        with np.load(s.with_name(s.name.replace(".zarr", ".meta.npz"))) as m:
            oid, ply, xh, gid = m["opening_id"], m["ply_index"], m["x_hash"], m["game_id"]
        found.extend(((str(oid[i]), int(ply[i]), int(xh[i])), int(gid[i]), {k: v[i] for k, v in cols.items()})
                     for i in fresh_root_rows(cols, flags))
    keep, repeated = single_occurrence([(k, g) for k, g, _ in found])
    return {k: row for (k, _, row), ok in zip(found, keep) if ok}, repeated


def single_occurrence(keyed: list[tuple[tuple[str, int, int], int]]) -> tuple[list[bool], int]:
    """Keep only rows of openings played by exactly one game, with a key seen once.

    A book cycled within one collect gives several games the same first root, but each game draws its
    own noise stream, and which occurrences a collect keeps can differ between collects. The join key
    cannot tell those games apart, so such an opening is dropped from both the join and the first-root
    grouping. Returns (keep per row, number of openings excluded)."""
    games: dict[str, set[int]] = {}
    seen: dict[tuple[str, int, int], int] = {}
    for key, gid in keyed:
        games.setdefault(key[0], set()).add(gid)
        seen[key] = seen.get(key, 0) + 1
    bad = {o for o, g in games.items() if len(g) > 1} | {k[0] for k, n in seen.items() if n > 1}
    return [key[0] not in bad for key, _ in keyed], len(bad)


def fresh_root_rows(cols: dict[str, np.ndarray], flags: dict[str, np.ndarray | None]) -> np.ndarray:
    """Rows whose root statistics were recorded and whose search started from 0 visits.

    The loader zero-fills an absent optional field (solved roots and resumed records carry no root
    statistics), so ``root_start_visits == 0`` alone would admit dummy zeros as an observed search.
    Every field's ``has_*`` flag must be set; a field without a flag array is refused."""
    absent = [k for k, f in flags.items() if f is None]
    if absent:
        raise SystemExit(f"no has_* flag for {absent}: cannot tell recorded root statistics from fill")
    present = np.logical_and.reduce([np.asarray(f).astype(bool) for f in flags.values() if f is not None])
    return np.flatnonzero(present & (cols["root_start_visits"] == 0))


def _root_stats(a: dict, b: dict, keys: list[tuple[str, int, int]]) -> dict[str, Any]:
    va = np.stack([a[k]["root_child_visits"] for k in keys]).astype(np.float64)
    vb = np.stack([b[k]["root_child_visits"] for k in keys]).astype(np.float64)
    pa = np.clip(va, 0, None) / np.maximum(np.clip(va, 0, None).sum(1, keepdims=True), 1)
    pb = np.clip(vb, 0, None) / np.maximum(np.clip(vb, 0, None).sum(1, keepdims=True), 1)
    la = np.stack([a[k]["root_log_prior"] for k in keys]).astype(np.float64)
    lb = np.stack([b[k]["root_log_prior"] for k in keys]).astype(np.float64)
    # The searched support is where root_child_visits >= 0 (as _kl_target_prior in
    # simple_rl_collect_gates.py); root_log_prior is zero-filled outside it, so it cannot say.
    fa, fb = va >= 0, vb >= 0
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


def search_pair(a: dict, b: dict, repeated: tuple[int, int] = (0, 0)) -> dict[str, Any]:
    keys = sorted(set(a) & set(b))
    if not keys:
        raise SystemExit("no fresh root joins on (opening_id, ply_index, x_hash): not the same openings and seed")
    first: dict[str, tuple[str, int, int]] = {}
    for k in keys:
        if k[0] not in first or k[1] < first[k[0]][1]:
            first[k[0]] = k
    judged_keys = sorted(first.values())
    judged = _root_stats(a, b, judged_keys)
    return {"kind": "search", "rows": judged["rows"], "visits_bitwise_equal": judged["visits_bitwise_equal"],
            "selection_sha256": hashlib.sha256(json.dumps(judged_keys).encode()).hexdigest(),
            "disagreement": judged["disagreement"],
            "all_joined_reported_only": _root_stats(a, b, keys),
            "unjoined_fresh_roots": {"a": len(set(a) - set(b)), "b": len(set(b) - set(a))},
            "openings_excluded_as_repeated": {"a": repeated[0], "b": repeated[1]}}


class Refused(Exception):
    """``judge`` cannot form a verdict from these inputs (exit 2); the reason is the message."""


def judge(repeat: dict[str, Any], candidate: dict[str, Any], multiple: float,
          figures: list[str] | None = None) -> dict[str, Any]:
    if repeat.get("kind") != candidate.get("kind"):
        raise Refused(f"repeat is a {repeat.get('kind')} readout, candidate a {candidate.get('kind')} one")
    if repeat.get("rows_sha256") != candidate.get("rows_sha256"):
        raise Refused("repeat and candidate were read on different rows")
    if repeat.get("selection_sha256") is None or repeat.get("selection_sha256") != candidate.get("selection_sha256"):
        raise Refused("repeat and candidate judged different row selections (mask / joined roots)")
    if repeat.get("inputs") is not None and repeat.get("inputs") == candidate.get("inputs"):
        raise Refused("repeat and candidate are the same readout (same inputs): pass old-vs-old and new-vs-old")
    rep, cand = dict(repeat.get("disagreement") or {}), dict(candidate.get("disagreement") or {})
    if not rep:
        raise Refused("no disagreement figures to judge")
    if set(rep) != set(cand):
        raise Refused(f"figure sets differ: repeat only {sorted(set(rep) - set(cand))}, "
                      f"candidate only {sorted(set(cand) - set(rep))}")
    if figures is not None:
        unknown = sorted(set(figures) - set(rep))
        if not figures or unknown:
            raise Refused(f"--figures names unknown or empty: {unknown or figures} (known: {sorted(rep)})")
        rep = {k: rep[k] for k in figures}
    per: dict[str, dict[str, Any]] = {}
    for name, r in rep.items():
        c = float(cand[name])
        r = float(r)
        if c <= multiple * r:
            status = "ok"
        elif r == 0.0:
            status = "degenerate"
        else:
            status = "fail"
        per[name] = {"repeat": r, "candidate": c, "limit": multiple * r, "status": status}
    statuses = {v["status"] for v in per.values()}
    # A real failure outranks an unscalable zero: rerunning the repeat cannot rescue a figure that already fails.
    verdict = "FAIL" if "fail" in statuses else ("DEGENERATE_REPEAT" if "degenerate" in statuses else "PASS")
    return {"kind": repeat["kind"], "multiple": multiple, "figures_judged": sorted(per), "verdict": verdict,
            "figures": per}


EXIT = {"PASS": 0, "FAIL": 1, "REFUSED": 2, "DEGENERATE_REPEAT": 3}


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
    j.add_argument("--multiple", type=float, default=3.0,
                   help="proposed default, pending the owner (docs/operations.md)")
    j.add_argument("--figures", default=None, metavar="A,B",
                   help="judge only these disagreement figures (unknown names are refused)")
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
        (ra, xa), (rb, xb) = _fresh_roots(Path(a.a)), _fresh_roots(Path(a.b))
        res = search_pair(ra, rb, (xa, xb))
        res["rows_sha256"] = None  # collects are matched by the join itself
        res["inputs"] = {"a": a.a, "b": a.b}
        _write(res, a.out)
        return 0
    try:
        if Path(a.repeat).resolve() == Path(a.candidate).resolve():
            raise Refused("--repeat and --candidate are the same file")
        figures = None if a.figures is None else [f.strip() for f in a.figures.split(",") if f.strip()]
        res = judge(json.loads(Path(a.repeat).read_text()), json.loads(Path(a.candidate).read_text()), a.multiple,
                    figures)
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return EXIT["REFUSED"]
    _write(res, None)
    return EXIT[res["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
