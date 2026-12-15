"""Convert a trusted, sealed v20 train stage into a separate tied-middle-four bundle.

For the flat NAdamW scratch line only. Never load untrusted checkpoints. A digest
authenticates bytes only if the expected digest came from a trusted source.
This does not fork a run or make generation-zero initialization an exact resume.
See docs/tied_checkpoint_conversion.md.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from chess_anti_engine.model import TiedPassModelConfig, checkpoint_arch
from chess_anti_engine.simple_rl import weight_average as wavg
from chess_anti_engine.simple_rl.common import sha256_file
from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer
from chess_anti_engine.uci.model_loader import model_config_from_arch

_GATE = "loop_gates"
_FILES = {
    wavg.RAW_OUTPUT: wavg.RAW_MODEL_FILE,
    wavg.AVERAGE_OUTPUT: wavg.AVERAGE_MODEL_FILE,
    wavg.AVERAGE_STATE_OUTPUT: wavg.AVERAGE_STATE_FILE,
}
# These optional heads have never received gradients on the scratch line.
_AUX = (
    "policy_soft.",
    "policy_sf.",
    "policy_future.",
    "value_sf_eval.",
    "value_categorical_coupled.",
    "value_categorical.",
    "volatility.",
    "sf_volatility.",
    "moves_left.",
)


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _tensor(value: Any, ref: torch.Tensor, key: str, storage: dict[int, str]) -> None:
    """Reserve a full storage per independent tensor. Shared model keys are checked separately."""
    _require(
        isinstance(value, torch.Tensor)
        and value.device.type == "cpu"
        and value.layout == torch.strided
        and value.shape == ref.shape
        and value.dtype == ref.dtype
        and value.is_contiguous()
        and not value.is_neg()
        and value.numel() > 0
        and value.untyped_storage().nbytes() == value.numel() * value.element_size()
        and bool(torch.isfinite(value).all()),
        f"bad tensor {key}",
    )
    other = storage.setdefault(value.data_ptr(), key)
    _require(other == key, f"unexpected storage alias between {other} and {key}")


def _remap(raw: dict, trainer: Any, storage: dict[int, str]) -> tuple[dict, list[str]]:
    """The exact resume path is positional. Obtain the destination order from the actual Trainer."""
    saved = raw["opt"]
    _require(set(saved) == {"state", "param_groups"}, "unexpected optimizer format")
    old = raw.get("opt_param_names")
    names = trainer._optimizer_param_names()
    if names is None or not isinstance(old, list):
        raise ValueError("missing optimizer name table")
    _require(
        names.count(_GATE) == 1
        and len(set(names)) == len(names)
        and old == [name for name in names if name != _GATE],
        "noncanonical NAdamW name table",
    )
    dest = {name: i for i, name in enumerate(names)}
    fresh = trainer.opt.state_dict()["param_groups"]
    _require(len(fresh) == len(saved["param_groups"]) == 2, "unexpected NAdamW split")
    groups = []
    pos = 0
    for src, target in zip(saved["param_groups"], fresh, strict=True):
        ids = target["params"]
        _require(
            all(type(i) is int and 0 <= i < len(old) for i in src["params"])
            and src["params"] == list(range(pos, pos + len(src["params"])))
            and [old[i] for i in src["params"]] == [names[i] for i in ids if names[i] != _GATE],
            "broken optimizer group order",
        )
        _require(
            dict(src, params=ids) == target and src["decoupled_weight_decay"] is True,
            "NAdamW hyperparameters differ from the flat recipe",
        )
        if dest[_GATE] in ids:
            _require(src["weight_decay"] == 0, "gate is in a decayed group")
        groups.append(dict(src, params=ids))
        pos += len(src["params"])
    slots = saved["state"]
    _require(all(type(k) is int and 0 <= k < len(old) for k in slots), "unknown NAdamW slot")
    mapped = {}
    for i, name in enumerate(old):
        if name.startswith(_AUX):
            _require(i not in slots, f"unexpected active auxiliary head {name}")
            continue
        _require(i in slots, f"missing active NAdamW slot {name}")
        state = slots[i]
        _require(set(state) == {"step", "mu_product", "exp_avg", "exp_avg_sq"}, f"wrong NAdamW state {name}")
        for key in ("step", "mu_product"):
            _tensor(state[key], torch.empty((), dtype=torch.float32), f"opt.{name}.{key}", storage)
        step = float(state["step"])
        _require(
            step > 0 and step.is_integer() and 0 <= float(state["mu_product"]) <= 1, f"invalid NAdamW clock {name}"
        )
        for key in ("exp_avg", "exp_avg_sq"):
            _tensor(state[key], raw["model"][name], f"opt.{name}.{key}", storage)
        _require(bool((state["exp_avg_sq"] >= 0).all()), f"negative second moment {name}")
        mapped[dest[name]] = state
    # A new parameter gets a new NAdam clock when its first gradient arrives.
    return {"state": mapped, "param_groups": groups}, names


def _validate_resume(raw: dict, trainer: Any, storage: dict[int, str]) -> None:
    _require(
        type(raw["step"]) is int
        and raw["step"] > 0
        and raw["grad_clip_mode"] == "zclip"
        and isinstance(raw.get("torch_rng"), dict)
        and raw.keys() == {
            "arch", "model", "step", "scheduler_class", "scheduler", "zclip", "grad_clip_mode",
            "torch_rng", "opt", "opt_param_names", "peak_lr", "fresh_rl_donor_provenance",
        },
        "incomplete or unsupported trainer state",
    )
    rng = raw["torch_rng"]
    _require(
        "torch_cpu" in rng and rng.keys() <= {"torch_cpu", "torch_cuda"}
        and isinstance(rng.get("torch_cuda", []), list),
        "invalid RNG record",
    )
    _tensor(rng["torch_cpu"], torch.get_rng_state(), "CPU RNG", storage)
    # Validate the bytes without disturbing the caller's generator.
    try:
        torch.Generator(device="cpu").set_state(rng["torch_cpu"])
    except RuntimeError as exc:
        raise ValueError("unrestorable CPU RNG record") from exc
    # CUDA generator records are opaque on CPU. Never install them here.
    for i, state in enumerate(rng.get("torch_cuda", [])):
        _tensor(state, torch.empty(16, dtype=torch.uint8), f"CUDA RNG {i}", storage)
    _require(
        trainer.load_zclip_state(raw["zclip"]) and trainer.zclip_state_dict() == raw["zclip"],
        "ZClip cannot round-trip",
    )
    schedule = raw["scheduler"]
    epoch = schedule["last_epoch"]
    template = trainer._scheduler.state_dict()
    _require(
        raw["scheduler_class"] == type(trainer._scheduler).__name__
        and type(epoch) is int
        and 0 <= epoch < raw["step"]
        and epoch < template["T_i"]
        and schedule == dict(template, last_epoch=epoch, T_cur=epoch),
        "expected a flat, unrestarted scheduler",
    )


def _expand_weights(
    model: Any, raw: dict, avg: dict, carry: dict, storage: dict[int, str],
) -> tuple[dict, dict, dict]:
    _require(
        carry.keys() == {"mode", "accumulator", "total_updates", "generation", "decay", "tensors"}
        and carry["mode"] == "ema"
        and carry["accumulator"] == wavg.CARRY_FORMAT
        and type(carry["total_updates"]) is int
        and carry["total_updates"] > 0
        and type(carry["generation"]) is int
        and carry["generation"] > 0
        and 0 < carry["decay"] < 1,
        "invalid EMA carry format or counters",
    )
    refs = model.state_dict(keep_vars=True)
    keys = set(refs) - {_GATE}
    _require(raw.keys() == avg.keys() == keys, "raw or averaged model keys differ")
    tensors = carry["tensors"]
    seen = {}
    correction = 1 - carry["decay"] ** carry["total_updates"]
    for key, ref in refs.items():
        if key == _GATE:
            continue
        first = seen.setdefault(id(ref), key)
        # WeightAverage tracks one accumulator per distinct live object. Both
        # snapshots must reproduce precisely that alias graph, even for equal values.
        for role, state in (("raw", raw), ("avg", avg)):
            _tensor(state[key], ref, f"{role}.{first}", storage)
            _require(state[key].data_ptr() == state[first].data_ptr(), f"broken tied alias {role}.{key}")
        if key != first:
            continue
        if ref.is_floating_point():
            _require(key in tensors, f"missing EMA key {key}")
            _tensor(tensors[key], ref.detach().double(), f"EMA {key}", storage)
            _require(
                torch.equal((tensors[key] / correction).to(ref.dtype), avg[key]),
                f"average does not match EMA {key}",
            )
        else:
            _require(torch.equal(raw[key], avg[key]), f"unexpected non-floating EMA {key}")
    _require(set(tensors) == {k for k in seen.values() if refs[k].is_floating_point()}, "extra EMA keys")

    def expanded(values: dict) -> dict:
        return {k: torch.zeros_like(refs[k]) if k == _GATE else values[k] for k in refs}

    ema = {_GATE: torch.zeros_like(refs[_GATE], dtype=torch.float64), **tensors}
    return expanded(raw), expanded(avg), dict(carry, tensors=ema)


def _require_cpu_build() -> None:
    # The source manifest may describe CUDA training. Conversion never uses
    # its device, even to validate the saved CUDA RNG bytes.
    _require(torch.version.cuda is None and torch.version.hip is None, "conversion requires a CPU build of torch")


def convert_payloads(raw: dict, average: dict, carry: dict, *, passes: int) -> dict:
    """Convert a verified triple offline. Inherited tensors share storage with the inputs."""
    _require_cpu_build()
    _require(type(passes) is int and passes in (2, 3), "expected two or three passes")
    _require(average.keys() == {"arch", "model"}, "unexpected averaged payload")
    arch = raw["arch"]
    _require(arch == average["arch"] and arch["_schema_version"] == 20, "expected matching v20 architectures")
    source = model_config_from_arch(arch)
    _require(
        checkpoint_arch(source) == arch
        and source.kind == "transformer"
        and type(source.num_layers) is int and source.num_layers in (8, 12)
        and source.embed_dim_by_layer is None,
        "expected a complete fixed-width 8- or 12-layer parent",
    )
    cfg = TiedPassModelConfig(
        **asdict(source), loop_start=(source.num_layers - 4) // 2, loop_length=4, loop_passes=passes
    )
    target = checkpoint_arch(cfg)
    _require(target["_schema_version"] == 21 and model_config_from_arch(target) == cfg, "invalid tied schema")
    lr = raw["peak_lr"]
    _require(type(lr) is float and math.isfinite(lr) and lr > 0, "invalid peak LR")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(0)
        settings = TrainSettings(device="cpu", optimizer="nadamw", lr=lr, grad_clip="zclip")
        trainer = build_trainer(cfg, settings, log_dir=None)
        storage: dict[int, str] = {}
        _validate_resume(raw, trainer, storage)
        weights, published, ema = _expand_weights(trainer.model, raw["model"], average["model"], carry, storage)
        opt, names = _remap(raw, trainer, storage)
    return {
        "model": dict(raw, arch=target, model=weights, opt=opt, opt_param_names=names),
        "model_avg": dict(average, arch=target, model=published),
        "weight_average_state": ema,
    }


def _load_verified(path: Path, expected: str) -> dict:
    data = path.read_bytes()
    _require(hashlib.sha256(data).hexdigest() == expected, f"SHA mismatch {path.name}")
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def _read_parent(train_dir: Path, manifest_sha256: str) -> tuple[dict, dict, dict, dict, dict]:
    data = (train_dir / "manifest.json").read_bytes()
    _require(hashlib.sha256(data).hexdigest() == manifest_sha256, "train manifest SHA mismatch")
    manifest = json.loads(data)
    _require(
        manifest["schema"] == "SIMPLE_RL_STAGE_V1"
        and manifest["stage"] == "train"
        and wavg.recorded_mode(manifest) == "ema"
        and re.fullmatch("[0-9a-f]{40}", manifest["git"]["sha"]) is not None
        and manifest["git"]["dirty"] is False,
        "expected a sealed EMA train stage with a clean producer revision",
    )
    # Never follow paths supplied by a manifest. The names and roles are fixed.
    src = {file: manifest["outputs"][k]["sha256"] for k, file in _FILES.items()}
    raw, avg, carry = (_load_verified(train_dir / file, sha) for file, sha in src.items())
    summary = manifest["summary"]
    settings = manifest["config"]["settings"]
    ema = summary["weight_average"]
    updates = summary["updates"]
    previous = ema["carried_from"]
    _require(
        json.loads(json.dumps(raw["arch"])) == manifest["config"]["arch"]
        and (not str(settings["device"]).startswith("cuda") or bool(raw["torch_rng"].get("torch_cuda")))
        and settings["optimizer"] == "nadamw" and settings["grad_clip"] == "zclip"
        and settings["lr_schedule"] == "flat" and settings["lr"] == raw["peak_lr"]
        and type(settings["warmup_steps"]) is int and settings["warmup_steps"] >= 0
        and type(updates) is int and updates > 0 and summary["start_step"] >= 0
        and raw["step"] == summary["end_step"] == summary["start_step"] + updates
        and raw["scheduler"]["last_epoch"] == raw["step"] - settings["warmup_steps"] - 1
        and manifest["generation"] == carry["generation"]
        and ema["sha256"] == src[wavg.AVERAGE_MODEL_FILE]
        and ema["mode"] == carry["mode"]
        and ema["decay"] == carry["decay"] == settings["weight_average_decay"]
        and ema["steps_seen"] == ema["points"] == updates == manifest["counts"]["updates"]
        and ema["total_updates"] == carry["total_updates"]
        == updates + (0 if previous is None else previous["total_updates"]),
        "parent manifest disagrees with payloads",
    )
    return manifest, src, raw, avg, carry


def convert_sealed(train_dir: Path, output_dir: Path, *, manifest_sha256: str, passes: int) -> dict:
    """Create a new offline bundle. Only SHA256SUMS marks completion."""
    _require_cpu_build()
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)
    _require(not output_dir.resolve().is_relative_to(train_dir.resolve()), "output inside parent train directory")
    manifest, src, raw, avg, carry = _read_parent(train_dir, manifest_sha256)
    converted = convert_payloads(raw, avg, carry, passes=passes)
    output_dir.mkdir(mode=0o700)
    digests = {}
    for role, filename in _FILES.items():
        path = output_dir / filename
        with path.open("xb") as handle:
            torch.save(converted[role], handle)
        digests[filename] = sha256_file(path)
    out = converted["model"]
    lineage = {
        "conversion": "tied_middle_four_v1",
        "converter_sha256": sha256_file(Path(__file__)),
        "torch_version": str(torch.__version__),
        "parent_manifest_sha256": manifest_sha256,
        "parent_git_sha": manifest["git"]["sha"],
        "parent_generation": carry["generation"],
        "inputs_sha256": src,
        "outputs_sha256": digests,
        "arch": out["arch"],
        "step": out["step"],
        "peak_lr": out["peak_lr"],
        "warmup_steps": manifest["config"]["settings"]["warmup_steps"],
        "scheduler_last_epoch": out["scheduler"]["last_epoch"],
        "ema_updates": carry["total_updates"],
        "ema_decay": carry["decay"],
        "optimizer_slots_preserved": len(out["opt"]["state"]),
        "optimizer_steps": sorted({int(s["step"]) for s in out["opt"]["state"].values()}),
        "zero_gate_slot": out["opt_param_names"].index(_GATE),
    }
    record = output_dir / "conversion.json"
    with record.open("x", encoding="utf-8") as handle:
        json.dump(lineage, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    sums = {**digests, record.name: sha256_file(record)}
    # Publish the entire seal at once without replacing an existing file.
    pending = output_dir / ".SHA256SUMS.pending"
    with pending.open("x", encoding="ascii") as handle:
        for filename, digest in sums.items():
            handle.write(f"{digest}  {filename}\n")
    (output_dir / "SHA256SUMS").hardlink_to(pending)
    pending.unlink()
    return lineage


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", required=True, type=Path, help="trusted sealed source stage")
    parser.add_argument("--manifest-sha256", required=True, help="independently pinned train manifest digest")
    parser.add_argument("--passes", required=True, type=int, choices=(2, 3))
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory in an existing parent")
    args = parser.parse_args(argv)
    try:
        # Keep stdout usable as an external checksum record, separate from Trainer diagnostics.
        with redirect_stdout(sys.stderr):
            convert_sealed(args.train_dir, args.output_dir, manifest_sha256=args.manifest_sha256, passes=args.passes)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(f"conversion refused ({type(exc).__name__}): {exc}")
    print(f"{sha256_file(args.output_dir / 'SHA256SUMS')}  SHA256SUMS")


if __name__ == "__main__":
    main()
