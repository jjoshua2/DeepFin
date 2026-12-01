#!/usr/bin/env python3
"""Materialise sibling child pairs from a sealed simple_rl collect (CPU only).

    PYTHONPATH=. python scripts/simple_rl_sibling_pairs.py --collect RUN/gen_0001/collect \
        --out SIBLING_DIR/gen_0001 [--k 2] [--min-visits 2] [--seed 0] [--holdout-frac 0.05]
    PYTHONPATH=. python scripts/simple_rl_sibling_pairs.py --collect RUN/gen_0001/collect --self-check 20
    PYTHONPATH=. python scripts/simple_rl_sibling_pairs.py --collect RUN/gen_0001/collect \
        --out STORE_DIR/gen_0001 --plan-store --generation 1 --batch-size 512 --run-seed SEED [--sibling-rows 128]

The default mode writes one sidecar directory per shard plus ``sibling_manifest.json``.
The trainer reads it with ``--w-sibling W --sibling-dir SIBLING_DIR``. Every game is
rebuilt and every root's hash is checked before anything is written. A collect that
cannot be rebuilt is refused, and the exit code is 2.

``--plan-store`` writes the compact form instead (``chess_anti_engine/simple_rl/sibling_store.py``,
built by ``sibling_store_build.py``). It holds only the pairs the term will read in ONE
single-generation exact-once phase, in plan order, Blosc-compressed, one blob per update.
``--batch-size``, ``--run-seed`` and ``--sibling-rows`` must be that run's ``--batch-size``,
``--seed`` and ``--sibling-rows``. The trainer refuses the store when its own realised plan
differs (plan digest). Read it with the same ``--sibling-dir STORE_DIR``.

``--self-check N`` rebuilds N games and compares each rebuilt root, and each played
child, byte for byte with the stored inputs. It exits 1 on any mismatch.

The rebuild rule, the pair choice and the training loss are documented in
``chess_anti_engine/simple_rl/sibling.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only: nothing here needs a GPU


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collect", required=True, help="a sealed collect directory (gen_<g>/collect)")
    p.add_argument("--out", default=None, help="sidecar directory to create (must not exist)")
    p.add_argument("--k", type=int, default=2, help="pairs per row (default 2; --unit pairs)")
    p.add_argument("--unit", choices=("pairs", "roots"), default="pairs",
                   help="pairs (default; version-2 pair sidecar) or roots (list sidecar: every eligible child of each "
                        "root with at least two; read with --sibling-unit roots)")
    p.add_argument("--min-visits", type=float, default=2.0, help="minimum visits of both children (default 2)")
    p.add_argument("--seed", type=int, default=0, help="pair-choice seed; the RNG is keyed by (seed, game, ply)")
    p.add_argument("--holdout-frac", type=float, default=0.05,
                   help="hold-out split flagged per pair (must equal the learner's --holdout-frac)")
    p.add_argument("--shards", default=None, help="comma-separated shard indices (a partial sidecar; the "
                                                   "trainer refuses it -- for measurement only)")
    p.add_argument("--self-check", type=int, default=None, metavar="N",
                   help="rebuild N games and compare roots and played children byte for byte; write nothing")
    st = p.add_argument_group("--plan-store")
    st.add_argument("--plan-store", action="store_true",
                    help="write the plan-ordered compressed store of one phase (sibling_store.py), not the raw sidecar")
    st.add_argument("--generation", type=int, default=None, help="the generation the phase trains (required)")
    st.add_argument("--batch-size", type=int, default=None, help="the run's --batch-size (required)")
    st.add_argument("--run-seed", type=int, default=None, help="the run's --seed (required; not the pair --seed)")
    st.add_argument("--sibling-rows", type=int, default=128, help="the run's --sibling-rows (default 128)")
    st.add_argument("--max-updates", type=int, default=None,
                    help="write only the first N updates (an incomplete store the trainer refuses; measurement only)")
    a = p.parse_args(argv)
    from chess_anti_engine.simple_rl.sibling import CollectNotRebuildable, materialise, self_check

    if a.plan_store:
        missing = [f for f, v in (("--generation", a.generation), ("--batch-size", a.batch_size),
                                  ("--run-seed", a.run_seed), ("--out", a.out)) if v is None]
        if missing:
            p.error(f"--plan-store needs {', '.join(missing)}")
        if a.unit != "pairs" or a.shards is not None or a.self_check is not None:
            p.error("--plan-store writes the pair unit of every shard; --unit roots / --shards / --self-check refused")
        from chess_anti_engine.simple_rl.sibling_store_build import build_plan_store

        try:
            man = build_plan_store(Path(a.collect), Path(a.out), generation=a.generation, batch_size=a.batch_size,
                                   run_seed=a.run_seed, rows=a.sibling_rows, k=a.k, min_visits=a.min_visits,
                                   pair_seed=a.seed, holdout_frac=a.holdout_frac, max_updates=a.max_updates,
                                   log=lambda m: print(m, flush=True))
        except CollectNotRebuildable as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({k: man[k] for k in ("plan", "totals", "peak_rss_mib", "wall_seconds", "complete")}, indent=1))
        return 0
    elif any(v is not None for v in (a.generation, a.batch_size, a.run_seed, a.max_updates)) or a.sibling_rows != 128:
        p.error("--generation / --batch-size / --run-seed / --sibling-rows / --max-updates are read only with --plan-store")
    try:
        if a.self_check is not None:
            res = self_check(Path(a.collect), games=int(a.self_check), seed=int(a.seed))
            print(json.dumps(res, indent=1))
            return 0 if res["ok"] else 1
        if not a.out:
            p.error("--out is required unless --self-check is given")
        shards = None if a.shards is None else [int(x) for x in a.shards.split(",") if x.strip()]
        man = materialise(Path(a.collect), Path(a.out), k=a.k, min_visits=a.min_visits, seed=a.seed,
                          holdout_frac=a.holdout_frac, shards=shards, log=lambda m: print(m, flush=True), unit=a.unit)
    except CollectNotRebuildable as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: man[k] for k in ("totals", "peak_rss_mib", "wall_seconds", "complete")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
