#!/usr/bin/env python3
"""Pre-launch probes of the sibling term on a plan store, through the phase's own construction.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=. python scripts/sibling_store_probe.py share OUT.json B INIT.pt RUN_DIR \
        -- <simple_rl_loop run flags>
    PYTHONPATH=. python scripts/sibling_store_probe.py steps OUT.json N INIT.pt RUN_DIR [--allow-busy-gpu REASON] \
        -- <simple_rl_loop run flags>

Both modes parse the run's EXACT flags (``simple_rl_loop.train_settings``). They build the phase as
``train_generation`` does:
- ``load_window`` over RUN_DIR's generation 1 and ``prepare_targets``;
- the full ``plan_batches`` plan with the run seed, and a ``ScheduledSampler`` over it;
- ``build_trainer`` with INIT's weights;
- the term from ``learn.build_sibling_term``.

So a plan store is checked against this plan exactly as in training. RUN_DIR is a run dir whose ``gen_0001/collect``
is the phase's collect (for an arm trained with ``--collect-from SRC``, SRC itself). Nothing is written into it.

``share`` (CPU, fp32, no optimizer step; ``--w-sibling 1`` required) runs the first B batches of the plan. For each
one it calls the trainer's penalty hook on the trainer's own outputs and batch, and takes the value-head gradient of
two things: the root loss without the policy term (``compute_loss`` with ``w_policy`` 0, i.e. the recipe's WDL term)
and the production term at w = 1 (its own chunked backward). It then aborts the step. The output is per-batch and
pooled L2 norms on ``value_wdl`` with the per-batch ratio's spread, plus w = s / (1 - s) x mean |g_WDL| / mean |g_term|
at s = ``SIBLING_SHARE`` (default 0.50), to 2 significant figures. This is the registered step-0 share rule. ``share``
is CPU only: it refuses a visible GPU (``CUDA_VISIBLE_DEVICES`` must be set and empty) and passes the GPU gate as
cpu-only. A ratio that rounds to 0 exits 4 with ``w`` null: no W is written, and the launch is refused.

``steps`` (the training device) runs N updates one at a time. After each one it appends a JSON line to OUT.jsonl:
the CUDA peak reserved and allocated memory since the start in GiB, the update's wall time, and the term's own
per-step counters (pairs, mean loss, active pairs, child positions), read from the consumer. OUT.json then holds the
verdict. ABORT (exit 3) iff peak reserved > 0.85 x the device's total. Otherwise PASS, with the median wall of
updates 6..N. ``steps`` calls the repo's GPU launch gate (``require_gpu_idle``) on the run's device before anything
loads.

Both modes record ``repo_modules``: every repo file loaded in the process after the phase is built and stepped (the
train-only import closure, for the launcher's pin-to-train-commit diff). Refuses to overwrite OUT.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ABORT_FRAC = 0.85
REPO = Path(__file__).resolve().parents[1]


def repo_modules() -> list[str]:
    """Repo-relative paths of every loaded module file under this checkout (sorted)."""
    out = set()
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        try:
            rel = Path(f).resolve().relative_to(REPO)
        except ValueError:
            continue
        if rel.parts[0] in ("chess_anti_engine", "scripts"):
            out.add(str(rel))
    return sorted(out)


def two_sig(x: float) -> float:
    """``x`` to 2 significant figures (0.0 for 0)."""
    return float(f"{x:.2g}")


def _phase(out: Path, init: Path, run_dir: Path, flags: list[str], *, cpu: bool) -> dict[str, Any]:
    from chess_anti_engine.simple_rl.common import seed_for
    from chess_anti_engine.simple_rl.learn import (
        ScheduledSampler, build_sibling_term, build_trainer, load_arch_config, load_weights, load_window,
        phase_generations, plan_batches, prepare_targets,
    )
    from scripts.simple_rl_loop import parser, train_settings

    probe_run = out.parent / f"{out.stem}.run"   # the parser needs a run dir; nothing is written into it
    a = parser().parse_args(["run", "--run-dir", str(probe_run), "--generations", "1", *flags])
    settings = train_settings(a, probe_run)
    if cpu:
        settings = dataclasses.replace(settings, device="cpu", use_amp=False)
    if float(settings.w_sibling) <= 0 or phase_generations(1, settings) != [1]:
        sys.exit("the probe needs --w-sibling > 0 and a single-generation phase")
    train_rows, _hold, gens, row_ids = load_window(run_dir, 1, settings)
    train_rows, _ = prepare_targets(train_rows, settings)
    seed = seed_for(settings.seed, "train", 1)
    batches, _ = plan_batches(int(row_ids.shape[0]), batch_size=int(settings.batch_size), sl_frac=0.0, sl_available=0,
                              rng=np.random.default_rng(seed), accum_steps=int(settings.accum_steps))
    # The planned run's rule, from its flags (train_settings), as train_generation passes it.
    sampler = ScheduledSampler(train_rows, batches, rng=np.random.default_rng(seed ^ 0x5A5A),
                               mirror_rule=settings.mirror_rule)
    _arch, cfg = load_arch_config(init)
    trainer = build_trainer(cfg, settings, log_dir=None,
                            phase_updates=None if settings.lr_schedule == "flat" else len(batches))
    load_weights(trainer, init)
    term, store = build_sibling_term(settings, trainer=trainer, sampler=sampler, run_dir=run_dir, gens=gens,
                                     row_ids=row_ids, generation=1)
    return {"settings": settings, "trainer": trainer, "sampler": sampler, "term": term, "store": store,
            "updates": len(batches)}


class _Done(Exception):
    pass


def share(out: Path, b: int, init: Path, run_dir: Path, flags: list[str]) -> int:
    import torch

    from chess_anti_engine.train.losses import compute_loss

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    ph = _phase(out, init, run_dir, flags, cpu=True)
    trainer, term = ph["trainer"], ph["term"]
    if float(term.w) != 1.0:
        sys.exit(f"share measures the term at w = 1; the term was built with w = {term.w} (pass --w-sibling 1)")
    s = float(os.environ.get("SIBLING_SHARE", "0.5"))
    model = trainer.model
    vparams = [p for n, p in model.named_parameters() if n.startswith("value_wdl.")]
    if not vparams:
        sys.exit("the model has no value_wdl parameters")
    rows: list[dict[str, Any]] = []

    class Capture:
        def penalty(self, outputs: dict[str, Any], batch: dict[str, Any]) -> None:
            kw: dict[str, Any] = dict(trainer._loss_kwargs)
            kw["w_policy"] = 0.0
            root = compute_loss(outputs, batch, **kw)["total"]
            g_root = torch.autograd.grad(root, vparams, retain_graph=True, allow_unused=True)
            term.penalty(outputs, batch)   # the production term at w 1: its chunked backward fills .grad
            g_term = [p.grad for p in vparams]

            def norm(gs: Any) -> float:
                flat = [g.float().reshape(-1) for g in gs if g is not None]
                return float(torch.cat(flat).norm()) if flat else 0.0
            rows.append({"root_wdl_loss": float(root.detach()), "grad_norm_root_wdl": norm(g_root),
                         "grad_norm_term_w1": norm(g_term), "term_step": list(term.per_step[-1]),
                         "term_step_detail": term.per_step_detail[-1]})
            raise _Done

    setattr(trainer, "_frozen_policy_anchor", Capture())   # the penalty hook, as attach_anchor installs it
    for i in range(int(b)):
        model.zero_grad(set_to_none=True)
        try:
            trainer.train_steps(ph["sampler"], batch_size=int(ph["settings"].batch_size), steps=1)
            sys.exit("the penalty hook did not run")
        except _Done:
            pass
        print(i, json.dumps(rows[-1]), flush=True)
    root = float(np.mean([r["grad_norm_root_wdl"] for r in rows]))
    term_n = float(np.mean([r["grad_norm_term_w1"] for r in rows]))
    ratios = [r["grad_norm_root_wdl"] / r["grad_norm_term_w1"] for r in rows if r["grad_norm_term_w1"] > 0]
    raw = s / (1 - s) * root / term_n if term_n > 0 else 0.0
    w = two_sig(raw)
    res = {"mode": "share", "batches": rows, "share_s": s, "pooled_grad_norm_root_wdl": root,
           "pooled_grad_norm_term_w1": term_n, "w_unrounded": raw, "w": w if w > 0 else None,
           "per_batch_ratio": {"n": len(ratios), "min": min(ratios, default=None), "max": max(ratios, default=None),
                               "median": float(np.median(ratios)) if ratios else None,
                               "cv": float(np.std(ratios) / np.mean(ratios)) if ratios else None},
           "rule": "w = s/(1-s) x mean|g_WDL(value_wdl)| / mean|g_term(w=1)(value_wdl)|, 2 significant figures",
           "repo_modules": repo_modules(), "store": ph["store"].record, "updates_in_plan": ph["updates"],
           "flags": flags, "init": str(init)}
    with out.open("x") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("pooled_grad_norm_root_wdl", "pooled_grad_norm_term_w1", "w")}))
    if res["w"] is None:
        print("share: the ratio rounds to 0: no W; the launch is refused and the record amended", file=sys.stderr)
        return 4
    return 0


def steps(out: Path, n: int, init: Path, run_dir: Path, flags: list[str]) -> int:
    import torch

    from chess_anti_engine.simple_rl.learn import attach_anchor

    ph = _phase(out, init, run_dir, flags, cpu=False)
    settings, trainer, term = ph["settings"], ph["trainer"], ph["term"]
    cuda = str(settings.device).startswith("cuda")
    attach_anchor(trainer, term)
    total = torch.cuda.get_device_properties(0).total_memory / 2**30 if cuda else None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    lines = out.with_suffix(".jsonl")
    walls, peak = [], 0.0
    with lines.open("x") as fh:
        for i in range(int(n)):
            t = time.perf_counter()
            trainer.train_steps(ph["sampler"], batch_size=int(settings.batch_size), steps=1)
            if cuda:
                torch.cuda.synchronize()
            wall = time.perf_counter() - t
            walls.append(wall)
            rec: dict[str, Any] = {"update": i + 1, "wall_s": wall, "term_step": list(term.per_step[-1]),
                                   "term_step_detail": term.per_step_detail[-1], "term_w": term.w,
                                   "term_chunk_pairs": term.chunk_pairs}
            if cuda:
                rec["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
                rec["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
                peak = max(peak, rec["peak_reserved_gib"])
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            print(json.dumps(rec), flush=True)
    abort = bool(cuda and total is not None and peak > ABORT_FRAC * total)
    res = {"mode": "steps", "updates": int(n), "device": settings.device, "peak_reserved_gib": peak if cuda else None,
           "device_total_gib": total, "abort_frac": ABORT_FRAC, "verdict": "ABORT" if abort else "PASS",
           "median_wall_s_updates_6_on": float(np.median(walls[5:])) if len(walls) > 5 else None,
           "term_summary": {k: v for k, v in term.summary().items() if k not in ("per_step", "per_step_detail")},
           "repo_modules": repo_modules(), "store": ph["store"].record, "flags": flags, "init": str(init)}
    with out.open("x") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("verdict", "peak_reserved_gib", "median_wall_s_updates_6_on")}))
    return 3 if abort else 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    from chess_anti_engine.utils.gpu_gate import add_allow_busy_gpu_argument, require_gpu_idle

    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        sys.exit(__doc__)
    cut = argv.index("--")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("share", "steps"))
    p.add_argument("out")
    p.add_argument("count", type=int)
    p.add_argument("init")
    p.add_argument("run_dir")
    add_allow_busy_gpu_argument(p)
    a = p.parse_args(argv[:cut])
    flags = argv[cut + 1:]
    out = Path(a.out)
    if out.exists() or out.with_suffix(".jsonl").exists():
        sys.exit(f"refusing to overwrite {out}")
    if a.mode == "share":
        if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
            sys.exit("share is CPU only: run it with CUDA_VISIBLE_DEVICES= (set and empty)")
        require_gpu_idle("sibling_store_probe", allow_reason=a.allow_busy_gpu, device="cpu")
    else:
        from scripts.simple_rl_loop import parser   # the run's own --device, as train_settings will read it

        dev = parser().parse_args(["run", "--run-dir", str(out.parent), "--generations", "1", *flags]).device
        require_gpu_idle("sibling_store_probe", allow_reason=a.allow_busy_gpu, device=str(dev))
    out.parent.mkdir(parents=True, exist_ok=True)
    fn = share if a.mode == "share" else steps
    return fn(out, int(a.count), Path(a.init), Path(a.run_dir), flags)


if __name__ == "__main__":
    raise SystemExit(main())
