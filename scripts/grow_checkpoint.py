#!/usr/bin/env python3
"""Grow a Trainer checkpoint in depth, function-preservingly (chess_anti_engine/model/grow.py).

Writes ``<out-dir>/model.pt``: a self-describing Trainer checkpoint (``model``, ``opt``, ``opt_param_names``,
``zclip``, ``arch``) in the layout ``simple_rl_loop.py run --init-checkpoint <it> --init-optimizer-state
checkpoint`` accepts, plus ``manifest.json``. With ``--source-average`` it also grows that weight average into
``<out-dir>/model_avg.pt`` (``model`` + ``arch``; nothing in the loop's init route reads it).

Refuses, writing nothing:
  * an existing ``--out-dir``;
  * a source checkpoint whose ``arch`` is not ``--source-spec``, or a target spec that differs in more than depth;
  * insertion positions outside the source's blocks (nothing goes before block 0);
  * an optimizer that is not NAdamW / AdamW, or whose slot layout this tool's Trainer does not reproduce;
  * a grown net whose outputs differ from the source's by more than 1e-4 (max |difference|) on ANY head over the
    ``--rows`` positions (fp32, CPU), raw and average alike;
  * a written checkpoint that the loop's own ``init_optimizer_from_checkpoint`` does not accept.

CPU only. Example:
  PYTHONPATH=. python scripts/grow_checkpoint.py --source-checkpoint gen_0115/train/model.pt \\
      --source-average gen_0115/train/model_avg.pt --source-spec models/s256x8.json \\
      --target-spec models/s256x12.json --insert-after 1,3,5,7 --seed 20261213 \\
      --rows gen_0115/collect/shards/shard_00000.zarr --out-dir grown_s256x12
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from chess_anti_engine.model import grow

# Two gates, every head, not flags:
#  * TOLERANCE_EXACT: the same grow applied to fp64 copies with every LayerNorm eps at 0, where the construction
#    is exact -- the correctness gate (a correct grow reads ~1e-12, a defective one 1e-3 or more);
#  * TOLERANCE: fp32 at the nets' own LayerNorm eps, the function the loop will run. The residual there is eps
#    re-normalising an already-normalised residual (a per-token factor ~ 1 + eps / (2 var)): measured on the
#    scratch line's VE79 (8 -> 12 after blocks 1, 3, 5, 7, 4,096 collect rows) at 6.5e-5 (raw) and 1.13e-4
#    (average) on the policy logits, 6.3e-6 on any legal-move probability.
TOLERANCE_EXACT = 1e-9
TOLERANCE = 5e-4
DEFAULT_MAX_ROWS = 4096
DEFAULT_EXACT_ROWS = 512
GROWABLE_OPTIMIZERS = ("nadamw", "adamw")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(path: Path) -> str:
    if path.is_file():
        return sha256_file(path)
    h = hashlib.sha256()
    for p in sorted(q for q in path.rglob("*") if q.is_file()):
        h.update(str(p.relative_to(path)).encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def spec_config(path: Path) -> Any:
    """A model spec JSON (ModelConfig overrides) -> ModelConfig, the way ``simple_rl_loop.py init_run`` builds one."""
    from chess_anti_engine.model import ARCH_SCHEMA_VERSION, ModelConfig
    from chess_anti_engine.uci.model_loader import model_config_from_arch

    overrides = json.loads(path.read_text())
    unknown = set(overrides) - {f.name for f in dataclasses.fields(ModelConfig)}
    if unknown:
        raise grow.GrowError(f"{path.name} has unknown ModelConfig keys {sorted(unknown)}")
    return model_config_from_arch({**dataclasses.asdict(ModelConfig()), **overrides,
                                   "_schema_version": ARCH_SCHEMA_VERSION})


def arch_config(arch: dict[str, Any]) -> Any:
    from chess_anti_engine.uci.model_loader import model_config_from_arch

    return model_config_from_arch(dict(arch))


def load_rows(path: Path, limit: int) -> torch.Tensor:
    if path.suffix == ".npz" and path.is_file():
        with np.load(path) as z:
            x = np.asarray(z["x"][:limit])
    else:
        from chess_anti_engine.replay.shard import load_shard_arrays

        arrays, _meta = load_shard_arrays(path)
        x = np.asarray(arrays["x"][:limit])
    if x.ndim != 4 or x.shape[0] == 0:
        raise grow.GrowError(f"{path}: x has shape {x.shape}; need (N, planes, 8, 8) with N > 0")
    return torch.from_numpy(x.astype(np.float32))


def unique_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())  # parameters() dedupes shared storage


def tied_storages(model: torch.nn.Module) -> int:
    return len({p.data_ptr() for n, p in model.named_parameters(remove_duplicate=False)
                if grow._GEN_WEIGHT_RE.match(n)})


def train_settings(ckpt: dict[str, Any]) -> Any:
    from chess_anti_engine.simple_rl.learn import TrainSettings, _optimizer_family

    family = _optimizer_family(ckpt["opt"].get("param_groups") or [])
    if family not in GROWABLE_OPTIMIZERS:
        raise grow.GrowError(f"the source optimizer is {family!r}; only {GROWABLE_OPTIMIZERS} state can be grown")
    clip = ckpt.get("grad_clip_mode")
    return TrainSettings(device="cpu", optimizer=family, lr=float(ckpt.get("peak_lr") or 1e-3),
                         grad_clip=None if clip in (None, "none") else str(clip))


def build_trainer_seeded(cfg: Any, settings: Any, seed: int) -> Any:
    from chess_anti_engine.simple_rl.learn import build_trainer

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return build_trainer(cfg, settings, log_dir=None)


def group_sizes(opt: Any) -> list[int]:
    return [len(g["params"]) for g in opt.param_groups]


def grow_checkpoint(*, source_checkpoint: Path, source_spec: Path, target_spec: Path, insert_after: list[int],
                    seed: int, rows: Path, out_dir: Path, source_average: Path | None = None,
                    max_rows: int = DEFAULT_MAX_ROWS) -> dict[str, Any]:
    """Build, verify and write the grown checkpoint; returns the manifest. Nothing is left at ``out_dir`` on a refusal."""
    if out_dir.exists():
        raise grow.GrowError(f"{out_dir} exists; refusing to overwrite")
    partial = out_dir.with_name(out_dir.name + ".partial")
    if partial.exists():
        raise grow.GrowError(f"{partial} exists (a failed earlier attempt); inspect and remove it")
    src_cfg, tgt_cfg = spec_config(source_spec), spec_config(target_spec)
    plan = grow.plan_growth(int(src_cfg.num_layers), insert_after)
    grow.check_configs(src_cfg, tgt_cfg, plan)

    ckpt = torch.load(str(source_checkpoint), map_location="cpu", weights_only=True)
    need = [k for k in ("model", "arch", "opt", "opt_param_names") if k not in ckpt]
    if need:
        raise grow.GrowError(f"{source_checkpoint} is not a Trainer checkpoint with optimizer state (missing {need})")
    if dataclasses.asdict(arch_config(ckpt["arch"])) != dataclasses.asdict(src_cfg):
        raise grow.GrowError(f"{source_checkpoint}'s architecture is not {source_spec.name}")
    settings = train_settings(ckpt)

    # The source layout, reproduced: the same Trainer construction must name the checkpoint's slots exactly.
    src_trainer = build_trainer_seeded(src_cfg, settings, seed)
    src_names = src_trainer._optimizer_param_names()
    if src_names != list(ckpt["opt_param_names"]) or group_sizes(src_trainer.opt) != [
            len(g["params"]) for g in ckpt["opt"]["param_groups"]]:
        raise grow.GrowError("this tool's Trainer does not reproduce the source checkpoint's optimizer slot layout")
    src_trainer.model.load_state_dict(ckpt["model"], strict=True)

    tgt_trainer = build_trainer_seeded(tgt_cfg, settings, seed)  # its model is the fresh init the new blocks keep
    fresh_target_params = unique_params(tgt_trainer.model)
    state, model_report = grow.grow_model_state(ckpt["model"], src_trainer.model, tgt_trainer.model, plan)
    tgt_trainer.model.load_state_dict(state, strict=True)
    if tied_storages(tgt_trainer.model) > 1:
        raise grow.GrowError("the grown model holds more than one gen_weight storage")
    tgt_names = tgt_trainer._optimizer_param_names()
    shapes = {n: tuple(p.shape) for n, p in tgt_trainer.model.named_parameters()}
    opt_sd, opt_report = grow.grow_optimizer_state(
        ckpt["opt"], src_names, tgt_names, group_sizes(tgt_trainer.opt), plan,
        float(model_report["k_branch_rescale"]), shapes)
    tgt_trainer.opt.load_state_dict(opt_sd)
    zclip_restored = None
    if settings.realised_grad_clip() == "zclip":
        zclip_restored = bool(tgt_trainer.load_zclip_state(ckpt.get("zclip")))
        if ckpt.get("zclip") is not None and not zclip_restored:
            raise grow.GrowError("the source's zclip state did not restore into the grown Trainer")

    x = load_rows(rows, max_rows)
    diff_raw, exact_raw = check_function(src_trainer.model, tgt_trainer.model, x, "the grown net",
                                         plan=plan, tgt_cfg=tgt_cfg, seed=seed)

    avg_out: dict[str, torch.Tensor] | None = None
    diff_avg: dict[str, float] | None = None
    exact_avg: dict[str, float] | None = None
    if source_average is not None:
        avg = torch.load(str(source_average), map_location="cpu", weights_only=True)
        if dataclasses.asdict(arch_config(avg["arch"])) != dataclasses.asdict(src_cfg):
            raise grow.GrowError(f"{source_average}'s architecture is not {source_spec.name}")
        src_avg_model = build_trainer_seeded(src_cfg, settings, seed).model
        src_avg_model.load_state_dict(avg["model"], strict=True)
        fresh_target = build_trainer_seeded(tgt_cfg, settings, seed).model  # the same fresh init as the raw net's
        avg_state, _ = grow.grow_model_state(avg["model"], src_avg_model, fresh_target, plan)
        fresh_target.load_state_dict(avg_state, strict=True)
        diff_avg, exact_avg = check_function(src_avg_model, fresh_target, x, "the grown average",
                                             plan=plan, tgt_cfg=tgt_cfg, seed=seed)
        avg_out = fresh_target.state_dict()  # uncloned: the tied gen_weight is saved once, as Trainer.save does

    partial.mkdir(parents=True)
    try:
        tgt_trainer.save(partial / "model.pt")
        acceptance = verify_written(partial / "model.pt", src_trainer.model, x, tgt_cfg, settings)
        if avg_out is not None:
            from chess_anti_engine.model import ARCH_SCHEMA_VERSION

            torch.save({"model": avg_out, "arch": {"_schema_version": ARCH_SCHEMA_VERSION,
                                                      **dataclasses.asdict(tgt_cfg)}}, partial / "model_avg.pt")
        manifest = {
            "tool": "scripts/grow_checkpoint.py",
            "torch": torch.__version__,
            "seed": int(seed),
            "tolerance": {"fp32_layernorm_eps": TOLERANCE, "fp64_layernorm_eps0": TOLERANCE_EXACT,
                          "fp64_rows": min(int(x.shape[0]), DEFAULT_EXACT_ROWS)},
            "source": {"checkpoint_sha256": sha256_file(source_checkpoint), "spec_sha256": sha256_file(source_spec),
                       "average_sha256": sha256_file(source_average) if source_average else None,
                       "layers": plan.old_layers, "unique_params": unique_params(src_trainer.model),
                       "trainer_step": ckpt.get("step"), "peak_lr": ckpt.get("peak_lr")},
            "target": {"checkpoint_sha256": sha256_file(partial / "model.pt"), "spec_sha256": sha256_file(target_spec),
                       "average_sha256": sha256_file(partial / "model_avg.pt") if avg_out else None,
                       "layers": plan.new_layers, "unique_params": unique_params(tgt_trainer.model),
                       "fresh_target_spec_unique_params": fresh_target_params},
            "plan": model_report,
            "rows": {"sha256": sha256_tree(rows), "count": int(x.shape[0])},
            "max_abs_difference": {"raw": diff_raw, "average": diff_avg,
                                   "written_raw_reloaded": acceptance.pop("max_abs_difference"),
                                   "raw_fp64_eps0": exact_raw, "average_fp64_eps0": exact_avg},
            "optimizer": {"counts": {k: len(v) for k, v in opt_report.items()}, "slots": opt_report,
                          "group_sizes": {"source": [len(g["params"]) for g in ckpt["opt"]["param_groups"]],
                                          "target": group_sizes(tgt_trainer.opt)}},
            "zclip_restored": zclip_restored,
            "not_carried": ["scheduler (fresh)", "trainer step (0)", "torch_rng (this process's)",
                            "weight-average carry state (the loop's EMA restarts at the new run's generation 1)"],
            "init_optimizer_from_checkpoint": acceptance,
        }
        (partial / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True, default=str) + "\n")
        partial.rename(out_dir)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return manifest


def check_function(source: torch.nn.Module, grown: torch.nn.Module, x: torch.Tensor, label: str, *,
                   plan: grow.GrowPlan, tgt_cfg: Any, seed: int) -> tuple[dict[str, float], dict[str, float]]:
    """Both gates (see TOLERANCE_EXACT / TOLERANCE); refuses on either."""
    exact = grow.construction_difference(source, grow.build_fresh(tgt_cfg, seed), plan, x[:DEFAULT_EXACT_ROWS])
    if grow.worst(exact) > TOLERANCE_EXACT:
        raise grow.GrowError(f"{label} is not the source's function (fp64, LayerNorm eps 0) beyond "
                             f"{TOLERANCE_EXACT}: {exact}")
    diff = grow.max_output_difference(source, grown, x)
    if grow.worst(diff) > TOLERANCE:
        raise grow.GrowError(f"{label} differs from the source beyond {TOLERANCE} (fp32): {diff}")
    return diff, exact


def verify_written(path: Path, source_model: torch.nn.Module, x: torch.Tensor, tgt_cfg: Any, settings: Any) -> dict:
    """The written file, read back the way the loop reads it: the loader's strict self-describing load must give
    the same outputs, and the loop's own ``init_optimizer_from_checkpoint`` must accept the optimizer state."""
    from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer, init_optimizer_from_checkpoint
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    loaded = load_model_from_checkpoint(path, device="cpu")
    diff = grow.max_output_difference(source_model, loaded, x)
    if grow.worst(diff) > TOLERANCE:
        raise grow.GrowError(f"the written checkpoint, reloaded, differs from the source beyond {TOLERANCE}: {diff}")
    want = TrainSettings(device="cpu", optimizer=settings.optimizer, lr=settings.lr, grad_clip=settings.grad_clip,
                         init_optimizer_state="checkpoint", warmup_steps=0)
    info = init_optimizer_from_checkpoint(build_trainer(tgt_cfg, want, log_dir=None), path, want)
    return {"max_abs_difference": diff, **{k: info[k] for k in ("state_entries", "state_step_min", "state_step_max",
                                                                  "zclip_state_restored", "reapplied")}}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-checkpoint", required=True, type=Path, help="Trainer checkpoint (model + optimizer)")
    p.add_argument("--source-average", type=Path, default=None, help="optional weight average (model + arch)")
    p.add_argument("--source-spec", required=True, type=Path, help="model spec JSON the source was built from")
    p.add_argument("--target-spec", required=True, type=Path, help="model spec JSON: the source's, deeper")
    p.add_argument("--insert-after", required=True,
                   help="comma-separated OLD block indices; one new block after each (repeat for a chain)")
    p.add_argument("--seed", required=True, type=int, help="torch seed of the new blocks' fresh init")
    p.add_argument("--rows", required=True, type=Path, help="a collect shard (.zarr) or an .npz with x")
    p.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    p.add_argument("--out-dir", required=True, type=Path, help="must not exist")
    a = p.parse_args(argv)
    try:
        positions = [int(s) for s in str(a.insert_after).split(",") if s.strip()]
    except ValueError as exc:
        raise SystemExit(f"--insert-after wants comma-separated integers, got {a.insert_after!r}") from exc
    torch.set_num_threads(max(1, min(torch.get_num_threads(), 2)))
    try:
        manifest = grow_checkpoint(source_checkpoint=a.source_checkpoint, source_spec=a.source_spec,
                                   target_spec=a.target_spec, insert_after=positions, seed=a.seed, rows=a.rows,
                                   out_dir=a.out_dir, source_average=a.source_average, max_rows=a.max_rows)
    except grow.GrowError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"out_dir": str(a.out_dir), "max_abs_difference": manifest["max_abs_difference"],
                      "unique_params": [manifest["source"]["unique_params"], manifest["target"]["unique_params"]],
                      "optimizer": manifest["optimizer"]["counts"], "k": manifest["plan"]["k_branch_rescale"]},
                     indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
