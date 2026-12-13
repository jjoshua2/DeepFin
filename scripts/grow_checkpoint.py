#!/usr/bin/env python3
"""Grow a Trainer checkpoint in depth, function-preservingly (chess_anti_engine/model/grow.py).

Writes ``<out-dir>/model.pt``: a self-describing Trainer checkpoint (``model``, ``opt``, ``opt_param_names``,
``zclip``, ``arch``) in the layout ``simple_rl_loop.py run --init-checkpoint <it> --init-optimizer-state
checkpoint`` accepts, plus ``manifest.json``. With ``--source-average`` it also grows that weight average into
``<out-dir>/model_avg.pt`` (``model`` + ``arch``; nothing in the loop's init route reads it).

Every check below runs on the files READ BACK from disk after writing (the manifest hashes are of those files):
  * architecture: the written ``arch`` is the target spec;
  * tensors: every written weight equals the grow redone in fp64 from the source file, to fp32 rounding (relative
    deviation <= 1e-6);
  * function, on every output head over the ``--rows`` positions (CPU):
      - the grow redone on fp64 copies with every LayerNorm eps at 0 (where it is exact) agrees with the source to
        <= 1e-9 (a correct grow reads ~1e-14; a construction defect 1e-3 or more);
      - the written net, loaded by the loop's loader in fp32 at its own eps, agrees with the source to <= 5e-4
        (the eps residual: 6.5e-5 raw, 1.13e-4 average on the scratch line's VE79 grown 8 -> 12; <= 6.3e-6 on any
        legal-move probability);
    the raw net against the source checkpoint, the average against the source average;
  * optimizer: every written slot equals the source slot it comes from (re-derived here independently of
    grow.py: moments of the k-scaled tensors / k and / k**2), every other slot is stateless, the param-group
    hyperparameters are the source's verbatim, the zclip state is the source's, and the loop's own
    ``init_optimizer_from_checkpoint`` accepts the file (adopting its groups);
  * nothing non-finite anywhere (source weights, optimizer state, outputs).
Any failure removes the output and exits 2. Also refused: an existing ``--out-dir``; a source checkpoint or average
whose ``arch`` is not ``--source-spec``; a target spec that differs in more than depth; positions outside the
source's blocks (nothing goes before block 0); an optimizer other than NAdamW / AdamW, or a slot layout this tool's
Trainer does not reproduce; ``--max-rows`` < 1. Source checkpoint keys that are not carried are listed (manifest
``dropped_source_keys`` and stderr).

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
import re
import shutil
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from chess_anti_engine.model import grow

TOLERANCE_EXACT = 1e-9   # fp64 regrow, every LayerNorm eps 0, every head
TOLERANCE = 5e-4         # the written net in fp32 at its own eps, every head
TENSOR_RTOL = 1e-6       # written weights / moments vs their fp64 re-derivation (fp32 rounding)
DEFAULT_MAX_ROWS = 4096
DEFAULT_EXACT_ROWS = 512
GROWABLE_OPTIMIZERS = ("nadamw", "adamw")
#: Source checkpoint keys the grown file carries (``model`` / ``opt`` / ``opt_param_names`` / ``arch`` transformed).
CARRIED_KEYS = ("model", "opt", "opt_param_names", "arch", "zclip", "grad_clip_mode", "peak_lr")
#: Keys the grown Trainer writes afresh (the loop's init route adopts none of them).
REPLACED_KEYS = ("scheduler", "step", "torch_rng", "scheduler_class", "fresh_rl_donor_provenance")
_LAYERED = re.compile(r"^(blocks|layer_smolgens)\.(\d+)\.(.+)$")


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


def same_arch(arch: dict[str, Any], cfg: Any) -> bool:
    from chess_anti_engine.uci.model_loader import model_config_from_arch

    return dataclasses.asdict(model_config_from_arch(dict(arch))) == dataclasses.asdict(cfg)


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


def group_sizes(groups: list[dict[str, Any]]) -> list[int]:
    return [len(g["params"]) for g in groups]


def group_hparams(groups: list[dict[str, Any]]) -> list[str]:
    return [repr(sorted((k, v) for k, v in g.items() if k != "params")) for g in groups]


def write_raw(trainer: Any, path: Path) -> None:
    trainer.save(path)


def write_average(state: dict[str, torch.Tensor], cfg: Any, path: Path) -> None:
    from chess_anti_engine.model import ARCH_SCHEMA_VERSION

    torch.save({"model": state, "arch": {"_schema_version": ARCH_SCHEMA_VERSION, **dataclasses.asdict(cfg)}}, path)


# ---------------------------------------------------------------------------------------------------------------------
# verification of what was written
# ---------------------------------------------------------------------------------------------------------------------

def check_function(source: torch.nn.Module, grown: torch.nn.Module, x: torch.Tensor, label: str, *,
                   plan: grow.GrowPlan, tgt_cfg: Any, seed: int) -> tuple[dict[str, float], dict[str, float]]:
    """Both function gates (TOLERANCE_EXACT on the fp64 regrow of ``source``, TOLERANCE on ``grown``)."""
    exact = grow.construction_difference(source, grow.build_fresh(tgt_cfg, seed), plan, x[:DEFAULT_EXACT_ROWS])
    if grow.worst(exact) > TOLERANCE_EXACT:
        raise grow.GrowError(f"{label}: the grow is not the source's function (fp64, LayerNorm eps 0) within "
                             f"{TOLERANCE_EXACT}: {exact}")
    diff = grow.max_output_difference(source, grown, x)
    if grow.worst(diff) > TOLERANCE:
        raise grow.GrowError(f"{label} differs from the source beyond {TOLERANCE} (fp32): {diff}")
    return diff, exact


def check_written_model(path: Path, source_state: dict[str, torch.Tensor], source_model: torch.nn.Module,
                        x: torch.Tensor, label: str, *, plan: grow.GrowPlan, tgt_cfg: Any,
                        seed: int) -> dict[str, Any]:
    """Read ``path`` back: its arch, every tensor against the fp64 re-derivation, both function gates."""
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if not same_arch(payload["arch"], tgt_cfg):
        raise grow.GrowError(f"{label}: the written arch is not the target spec")
    written = payload["model"]
    grow.require_finite(written, f"{label} (written)")
    _, _, expected = grow.exact_regrow(source_model, grow.build_fresh(tgt_cfg, seed), plan)
    # the regrow's source must be the source FILE's tensors
    if grow.state_deviation(dict(source_model.state_dict()), dict(source_state))[0] != 0.0:
        raise grow.GrowError(f"{label}: the in-process source differs from the source file")
    dev, at = grow.state_deviation(dict(written), expected)
    if not dev <= TENSOR_RTOL:
        raise grow.GrowError(f"{label}: written tensor {at} deviates from the fp64 re-derivation by {dev:.3g} "
                             f"(> {TENSOR_RTOL})")
    loaded = load_model_from_checkpoint(path, device="cpu")
    diff, exact = check_function(source_model, loaded, x, label, plan=plan, tgt_cfg=tgt_cfg, seed=seed)
    return {"max_abs_difference_fp32": diff, "max_abs_difference_fp64_eps0_regrow": exact,
            "max_relative_tensor_deviation": dev, "sha256": sha256_file(path)}


def expected_slots(source: dict[str, Any], plan: grow.GrowPlan, k: float) -> dict[str, dict[str, Any]]:
    """Target parameter name -> the optimizer slot it must hold, derived source -> target (the reverse of
    grow.source_param_for, written independently of it)."""
    o2n = plan.old_to_new()
    carrier = {j: chain[-1] for j, chain in plan.chains().items()}
    out: dict[str, dict[str, Any]] = {}
    state = source["opt"]["state"]
    for i, name in enumerate(source["opt_param_names"]):
        st = state.get(i, state.get(str(i)))
        if st is None:
            continue
        st = {key: (v.clone() if torch.is_tensor(v) else v) for key, v in st.items()}
        m = _LAYERED.match(name)
        if name in grow.PER_LAYER_ROW_PARAMS:
            for key in ("exp_avg", "exp_avg_sq"):
                old = st[key]
                new = torch.zeros((plan.new_layers, *old.shape[1:]), dtype=old.dtype)
                new[[o2n[j] for j in range(plan.old_layers)]] = old
                st[key] = new
            out[name] = st
        elif m:
            kind, j, rest = m.group(1), int(m.group(2)), m.group(3)
            if kind == "blocks" and rest.startswith("ln2.") and j in carrier:
                out[f"blocks.{carrier[j]}.{rest}"] = st
                continue
            if kind == "blocks" and rest in grow.BRANCH_OUTPUT_SUFFIXES:
                st["exp_avg"] = st["exp_avg"] / k
                st["exp_avg_sq"] = st["exp_avg_sq"] / (k * k)
            out[f"{kind}.{o2n[j]}.{rest}"] = st
        else:
            out[name] = st
    return out


def check_written_optimizer(path: Path, source: dict[str, Any], plan: grow.GrowPlan, k: float, names: list[str],
                            sizes: list[int], settings: Any, tgt_cfg: Any) -> dict[str, Any]:
    """Read ``path`` back: slot names and sizes, every slot against ``expected_slots``, groups, zclip, and the
    loop's own acceptance."""
    from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer, init_optimizer_from_checkpoint

    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if list(payload.get("opt_param_names") or []) != names or group_sizes(payload["opt"]["param_groups"]) != sizes:
        raise grow.GrowError("the written optimizer slot layout is not the grown Trainer's")
    if group_hparams(payload["opt"]["param_groups"]) != group_hparams(source["opt"]["param_groups"]):
        raise grow.GrowError("the written optimizer group hyperparameters are not the source's")
    if source.get("zclip") is not None and payload.get("zclip") != source["zclip"]:
        raise grow.GrowError(f"the written zclip state {payload.get('zclip')} is not the source's {source['zclip']}")
    expected = expected_slots(source, plan, k)
    state = payload["opt"]["state"]
    for i, name in enumerate(names):
        got = state.get(i, state.get(str(i)))
        want = expected.pop(name, None)
        if want is None:
            if got is not None:
                raise grow.GrowError(f"written optimizer slot {name} has state; a new parameter must have none")
            continue
        if got is None or set(got) != set(want):
            raise grow.GrowError(f"written optimizer slot {name} holds {None if got is None else sorted(got)}, "
                                 f"expected {sorted(want)}")
        grow.require_finite(got, f"written optimizer slot {name}")
        for key, v in want.items():
            if torch.is_tensor(v):
                dev, _ = grow.state_deviation({key: got[key]}, {key: v})
                if not dev <= TENSOR_RTOL:
                    raise grow.GrowError(f"written optimizer slot {name}.{key} deviates by {dev:.3g}")
            elif got[key] != v:
                raise grow.GrowError(f"written optimizer slot {name}.{key} is {got[key]!r}, expected {v!r}")
    if expected:
        raise grow.GrowError(f"source optimizer slots missing from the written file: {sorted(expected)[:8]}")
    # The loop's own consumer (byte-identical at the scratch loop pin), adopting the groups the file carries: a
    # run with other optimizer flags is the loop's own refusal to make, not this tool's.
    want_settings = TrainSettings(device="cpu", optimizer=settings.optimizer, lr=settings.lr,
                                  grad_clip=settings.grad_clip, init_optimizer_state="checkpoint", warmup_steps=0,
                                  adopt_checkpoint_optimizer_hparams=True)
    info = init_optimizer_from_checkpoint(build_trainer(tgt_cfg, want_settings, log_dir=None), path, want_settings)
    if source.get("zclip") is not None and settings.realised_grad_clip() == "zclip" and not info["zclip_state_restored"]:
        raise grow.GrowError("the loop's init route did not restore the written zclip state")
    return {k2: info[k2] for k2 in ("state_entries", "state_step_min", "state_step_max", "zclip_state_restored",
                                    "group_resolution")} | {"sha256": sha256_file(path)}


# ---------------------------------------------------------------------------------------------------------------------
# the tool
# ---------------------------------------------------------------------------------------------------------------------

def grow_checkpoint(*, source_checkpoint: Path, source_spec: Path, target_spec: Path, insert_after: list[int],
                    seed: int, rows: Path, out_dir: Path, source_average: Path | None = None,
                    max_rows: int = DEFAULT_MAX_ROWS) -> dict[str, Any]:
    """Build, write, read back and verify the grown checkpoint; returns the manifest. Nothing is left at
    ``out_dir`` on a refusal."""
    if int(max_rows) < 1:
        raise grow.GrowError(f"--max-rows must be at least 1, got {max_rows}")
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
    if not same_arch(ckpt["arch"], src_cfg):
        raise grow.GrowError(f"{source_checkpoint}'s architecture is not {source_spec.name}")
    dropped = sorted(k for k in ckpt if k not in CARRIED_KEYS)
    if dropped:
        print(f"grow_checkpoint: source keys not carried (the grown Trainer writes its own "
              f"{[k for k in dropped if k in REPLACED_KEYS]}; dropped {[k for k in dropped if k not in REPLACED_KEYS]})",
              file=sys.stderr)
    settings = train_settings(ckpt)

    # The source layout, reproduced: the same Trainer construction must name the checkpoint's slots exactly.
    src_trainer = build_trainer_seeded(src_cfg, settings, seed)
    src_names = src_trainer._optimizer_param_names()
    if src_names != list(ckpt["opt_param_names"]) or group_sizes(src_trainer.opt.param_groups) != group_sizes(
            ckpt["opt"]["param_groups"]):
        raise grow.GrowError("this tool's Trainer does not reproduce the source checkpoint's optimizer slot layout")
    src_trainer.model.load_state_dict(ckpt["model"], strict=True)

    tgt_trainer = build_trainer_seeded(tgt_cfg, settings, seed)
    fresh_target_params = unique_params(tgt_trainer.model)
    state, model_report = grow.grow_model_state(ckpt["model"], src_trainer.model, grow.build_fresh(tgt_cfg, seed),
                                                plan)
    tgt_trainer.model.load_state_dict(state, strict=True)
    if tied_storages(tgt_trainer.model) > 1:
        raise grow.GrowError("the grown model holds more than one gen_weight storage")
    tgt_names = tgt_trainer._optimizer_param_names()
    shapes = {n: tuple(p.shape) for n, p in tgt_trainer.model.named_parameters()}
    k = float(model_report["k_branch_rescale"])
    opt_sd, opt_report = grow.grow_optimizer_state(ckpt["opt"], src_names, tgt_names,
                                                   group_sizes(tgt_trainer.opt.param_groups), plan, k, shapes)
    tgt_trainer.opt.load_state_dict(opt_sd)
    if (settings.realised_grad_clip() == "zclip" and ckpt.get("zclip") is not None
            and not tgt_trainer.load_zclip_state(ckpt["zclip"])):
        raise grow.GrowError("the source's zclip state did not restore into the grown Trainer")

    avg: dict[str, Any] | None = None
    src_avg_model: torch.nn.Module | None = None
    avg_state: dict[str, torch.Tensor] | None = None
    if source_average is not None:
        avg_payload: dict[str, Any] = torch.load(str(source_average), map_location="cpu", weights_only=True)
        if not same_arch(avg_payload["arch"], src_cfg):
            raise grow.GrowError(f"{source_average}'s architecture is not {source_spec.name}")
        avg_model: torch.nn.Module = build_trainer_seeded(src_cfg, settings, seed).model
        avg_model.load_state_dict(avg_payload["model"], strict=True)
        avg_target = grow.build_fresh(tgt_cfg, seed)
        avg_state_raw, _ = grow.grow_model_state(avg_payload["model"], avg_model, avg_target, plan)
        avg_target.load_state_dict(avg_state_raw, strict=True)
        avg_state = avg_target.state_dict()  # uncloned: the tied gen_weight is saved once, as Trainer.save does
        avg, src_avg_model = avg_payload, avg_model

    x = load_rows(rows, max_rows)
    partial.mkdir(parents=True)
    try:
        write_raw(tgt_trainer, partial / "model.pt")
        if avg_state is not None:
            write_average(avg_state, tgt_cfg, partial / "model_avg.pt")
        raw_check = check_written_model(partial / "model.pt", ckpt["model"], src_trainer.model, x, "the grown net",
                                        plan=plan, tgt_cfg=tgt_cfg, seed=seed)
        avg_check = None
        if avg is not None and src_avg_model is not None:
            avg_check = check_written_model(partial / "model_avg.pt", avg["model"], src_avg_model, x,
                                            "the grown average", plan=plan, tgt_cfg=tgt_cfg, seed=seed)
        opt_check = check_written_optimizer(partial / "model.pt", ckpt, plan, k, tgt_names,
                                            group_sizes(tgt_trainer.opt.param_groups), settings, tgt_cfg)
        manifest: dict[str, Any] = {
            "tool": "scripts/grow_checkpoint.py",
            "torch": torch.__version__,
            "seed": int(seed),
            "tolerance": {"fp32_layernorm_eps": TOLERANCE, "fp64_layernorm_eps0_regrow": TOLERANCE_EXACT,
                          "fp64_rows": min(int(x.shape[0]), DEFAULT_EXACT_ROWS), "tensor_rtol": TENSOR_RTOL},
            "source": {"checkpoint_sha256": sha256_file(source_checkpoint), "spec_sha256": sha256_file(source_spec),
                       "average_sha256": sha256_file(source_average) if source_average else None,
                       "layers": plan.old_layers, "unique_params": unique_params(src_trainer.model),
                       "trainer_step": ckpt.get("step"), "peak_lr": ckpt.get("peak_lr")},
            "target": {"checkpoint_sha256": raw_check["sha256"], "spec_sha256": sha256_file(target_spec),
                       "average_sha256": avg_check["sha256"] if avg_check else None,
                       "layers": plan.new_layers, "unique_params": unique_params(tgt_trainer.model),
                       "fresh_target_spec_unique_params": fresh_target_params},
            "plan": model_report,
            "rows": {"sha256": sha256_tree(rows), "count": int(x.shape[0])},
            "written_raw": raw_check,
            "written_average": avg_check,
            "optimizer": {"counts": {k2: len(v) for k2, v in opt_report.items()}, "slots": opt_report,
                          "group_sizes": {"source": group_sizes(ckpt["opt"]["param_groups"]),
                                          "target": group_sizes(tgt_trainer.opt.param_groups)},
                          "written": opt_check},
            "zclip_carried": ckpt.get("zclip") is not None,
            "dropped_source_keys": {"replaced_by_the_grown_trainer": [k2 for k2 in dropped if k2 in REPLACED_KEYS],
                                    "dropped": [k2 for k2 in dropped if k2 not in REPLACED_KEYS]},
            "not_carried": "scheduler, trainer step and torch RNG are the grown Trainer's own (the loop's init "
                           "route adopts none of them); the loop's weight-average carry state is not grown (its "
                           "EMA restarts at the new run's generation 1)",
        }
        if manifest["target"]["checkpoint_sha256"] != sha256_file(partial / "model.pt"):
            raise grow.GrowError("the written model.pt changed while it was verified")
        (partial / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True, default=str) + "\n")
        partial.rename(out_dir)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return manifest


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
    summary = {"raw": manifest["written_raw"], "average": manifest["written_average"]}
    print(json.dumps({"out_dir": str(a.out_dir), "written": summary,
                      "unique_params": [manifest["source"]["unique_params"], manifest["target"]["unique_params"]],
                      "optimizer": manifest["optimizer"]["counts"], "k": manifest["plan"]["k_branch_rescale"]},
                     indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
