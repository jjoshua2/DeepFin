"""SLP CPU rehearsal: run the registered loop flags for two tiny generations from the real SL base, in-process.

Record: docs/experiments/2026-12-17-rl-slp-sl-base-scratch-recipe.md ("CPU rehearsal"). CPU only (it refuses a
visible CUDA device). It calls ``scripts.simple_rl_loop.main`` in this process with ``slp_checks.loop_flags``,
changing only device, games, collect shape, batch size and the held-out share, then reads what each setting became from
the CONSUMERS: the train manifests (written from the live trainer and optimizer), the collect process records,
and the search config the collect builds from the pinned settings. Prints one JSON report; exit 1 if any
registered setting did not take effect.

usage: CUDA_VISIBLE_DEVICES= PYTHONPATH=. python scripts/slp_rehearsal.py --out <new dir> --sl-base <sl_base.pt>
       --openings-dir <split> --syzygy <pair> --sf-path <stockfish> [--w-wdl 0.25]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.slp_checks import EMA_DECAY, LR, VALUE_HEAD_LR_MULT, loop_flags

# Production max plies (a capped game yields no rows); a large held-out share so held-out metrics are exercised.
TINY: dict[str, int] = {"games": 8, "procs": 1, "concurrency": 8, "max_plies": 450, "batch_size": 16}
TINY_HOLDOUT_FRAC = 0.3


def _close(a: float, b: float, rel: float = 1e-6) -> bool:
    return abs(float(a) - float(b)) <= rel * max(abs(float(a)), abs(float(b)), 1e-30)


def search_config(run_dir: Path, argv: list[str]) -> dict[str, Any]:
    """The GumbelConfig the collect builds for its search, from the flags as the loop parses them."""
    from dataclasses import asdict

    from chess_anti_engine.simple_rl import collect
    from scripts import simple_rl_loop as loop

    a = loop.parser().parse_args(argv)
    settings = loop.collect_settings(a)
    arch = collect._arch(run_dir / "gen_0000" / "model.pt")
    cfg = collect.build_configs(settings, arch, Path(a.openings_dir) / "train.jsonl")
    search = cfg["search"]
    return {"settings": settings.recorded_settings(),
            "search": {k: v for k, v in asdict(search).items() if not callable(v)}}


def check(run_dir: Path, w_wdl: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    failed: list[str] = []

    def expect(name: str, ok: bool, seen: Any) -> None:
        out.setdefault("checks", {})[name] = {"ok": bool(ok), "seen": seen}
        if not ok:
            failed.append(name)

    for g in (1, 2):
        t = json.loads((run_dir / f"gen_{g:04d}" / "train" / "manifest.json").read_text())["summary"]
        c = json.loads((run_dir / f"gen_{g:04d}" / "collect" / "manifest.json").read_text())
        ro = t["realised_optimizer"]
        table = ro["param_group_table"]
        expect(f"g{g}.optimizer_class", ro["optimizer_class"].lower().startswith("aurora"), ro["optimizer_class"])
        lrs = [row["lr"] for row in table]
        mult = lrs[0] / lrs[2]
        expect(f"g{g}.aux_lr", all(_close(x, LR) for x in lrs[1:4]), lrs)
        expect(f"g{g}.matrix_lr_multiplier_20", _close(mult, 20.0), mult)
        expect(f"g{g}.flat", _close(ro["lr_floor"], LR) and _close(ro["peak_lr"], LR),
               {"peak": ro["peak_lr"], "floor": ro["lr_floor"], "schedule": ro["lr_schedule"]})
        expect(f"g{g}.aurora_knobs_from_sl_base",
               table[0].get("aurora_pp_iterations") == 3 and table[0].get("aurora_polar_steps") == 8
               and _close(table[0].get("aurora_pp_beta"), 0.25) and table[0].get("aurora_polar_dtype") == "fp16",
               {k: table[0].get(k) for k in ("aurora_pp_iterations", "aurora_pp_beta", "aurora_polar_steps",
                                              "aurora_polar_method", "aurora_polar_dtype")})
        expect(f"g{g}.zclip", ro["grad_clip"]["mode"] == "zclip", ro["grad_clip"])
        vh = t["value_head_lr"]
        expect(f"g{g}.value_head_mult", vh["applied"] and _close(vh["mult"], VALUE_HEAD_LR_MULT)
               and vh["realised_step_ratio"] is not None and abs(vh["realised_step_ratio"] - VALUE_HEAD_LR_MULT) < 1e-4,
               {k: vh.get(k) for k in ("mult", "param_groups", "peak_effective_lr", "realised_step_ratio",
                                       "steps_scaled", "scaled_tensors", "head_numel")})
        expect(f"g{g}.w_wdl", _close(t["realised_w_wdl"], w_wdl), t["realised_w_wdl"])
        vg = t.get("value_game_weighting") or {}
        expect(f"g{g}.sqrt_weighting", vg.get("scheme") == "sqrt", vg)
        wa = t["weight_average"]
        expect(f"g{g}.ema", wa["mode"] == "ema" and _close(wa["decay"], EMA_DECAY)
               and (g == 1 or wa["initialised_from"] == "carried_state"),
               {k: wa.get(k) for k in ("mode", "decay", "initialised_from", "points", "total_updates", "sha256")})
        expect(f"g{g}.optimizer_state", (t["optimizer_continued"] is (g > 1))
               and t["optimizer_from_init_checkpoint"] is None,
               {"continued": t["optimizer_continued"], "from_init": t["optimizer_from_init_checkpoint"]})
        # Each collect process records whether its evaluated model was heads-only (read off the model itself);
        # the sealed manifest keeps the common value.
        heads = c["stats"].get("search_heads_only_realised")
        expect(f"g{g}.heads_only", heads is True, heads)
        actor = c["inputs"].get("checkpoint") or c["inputs"].get("actor") or {}
        out.setdefault("actors", {})[g] = actor
        expect(f"g{g}.resign_stats", isinstance(c["stats"].get("resign"), dict),
               {k: (c["stats"].get("resign") or {}).get(k) for k in ("threshold", "playthrough", "played_out")})
    # generation 2 is played by generation 1's EMA net, and trained from its raw net
    g1 = json.loads((run_dir / "gen_0001" / "train" / "manifest.json").read_text())["summary"]["weight_average"]
    actor2 = json.dumps(out["actors"].get(2), default=str)
    expect("g2.actor_is_g1_ema", g1["sha256"] in actor2, {"g1_ema": g1["sha256"], "g2_actor": out["actors"].get(2)})
    out["failed"] = failed
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    for k in ("sl-base", "openings-dir", "syzygy", "sf-path"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--w-wdl", default="0.25")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--recheck", action="store_true", help="re-read an existing rehearsal's outputs; play nothing")
    p.add_argument("--one-generation-per-call", action="store_true",
                   help="run generation 1 and generation 2 in two loop calls, as the launcher does (compare the "
                        "report's EMA digests with a one-call rehearsal's: equal digests show nothing is lost)")
    a = p.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise SystemExit("run with CUDA_VISIBLE_DEVICES= (set and empty): this rehearsal is CPU only")
    if a.out.exists() != a.recheck:
        raise SystemExit(f"{a.out}: give a new directory (or an existing one with --recheck)")
    from scripts import simple_rl_loop as loop

    flags = loop_flags(sl_base=a.sl_base, openings_dir=a.openings_dir, syzygy=a.syzygy, sf_path=a.sf_path,
                       w_wdl=a.w_wdl, procs=TINY["procs"], concurrency=TINY["concurrency"], device="cpu",
                       games=TINY["games"], max_plies=TINY["max_plies"], batch_size=TINY["batch_size"],
                       holdout_frac=TINY_HOLDOUT_FRAC)
    run_dir = a.out / "run"
    calls = ("1", "2") if a.one_generation_per_call else ("2",)
    run_argv: list[str] = []
    rc = 0
    for gens in calls:
        run_argv = ["run", "--run-dir", str(run_dir), "--generations", gens, "--threads", str(a.threads), *flags]
        if not a.recheck and rc == 0:
            rc = loop.main(run_argv)
    report: dict[str, Any] = {"loop_rc": rc, "calls": list(calls), "tiny": {**TINY, "holdout_frac": TINY_HOLDOUT_FRAC}, "argv": run_argv}
    if rc == 0:
        report["collect_search"] = search_config(run_dir, run_argv)
        report.update(check(run_dir, float(a.w_wdl)))
    (a.out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps({k: report.get(k) for k in ("loop_rc", "failed")}, default=str), flush=True)
    return 0 if rc == 0 and not report.get("failed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
