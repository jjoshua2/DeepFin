"""CPU-only conversion checks. All optimizer moments and EMA observations are synthetic."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from chess_anti_engine.model import ModelConfig, TiedPassModelConfig, checkpoint_arch, infer_input_planes
from chess_anti_engine.simple_rl.common import sha256_file
from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer, continue_optimizer
from chess_anti_engine.simple_rl.weight_average import CARRY_FORMAT, WeightAverage, load_carry_state
from chess_anti_engine.uci.model_loader import load_model_from_checkpoint, model_config_from_arch
from scripts.convert_tied_checkpoint import convert_payloads, convert_sealed, main


def _parent(layers: int = 8) -> tuple[dict, dict, dict]:
    cfg = ModelConfig(
        embed_dim=16, num_heads=2, num_layers=layers, smolgen_mode="per_layer",
        smolgen_hidden_channels=4, smolgen_hidden_sz=16, smolgen_gen_sz=16,
        categorical_head_coupled=True,
    )
    trainer = build_trainer(cfg, _settings(), log_dir=None)
    # Reproduce the post-warmup group LRs at the recorded scheduler phase without training.
    trainer.step = 36
    trainer._update_lr()
    names = trainer._optimizer_param_names()
    weights = trainer.model.state_dict()
    arch = checkpoint_arch(cfg)
    opt = trainer.opt.state_dict()
    # Deliberately nonuniform clocks and gaps, with equal-shaped tensors distinguishable by value.
    opt["state"] = {
        i: {
            "step": torch.tensor(float(77 + i)),
            "mu_product": torch.tensor(0.4),
            "exp_avg": torch.full_like(weights[k], i + 1),
            "exp_avg_sq": torch.full_like(weights[k], i + 2),
        }
        for i, k in enumerate(names)
        if not k.startswith(("policy_soft.", "policy_sf.", "policy_future.", "value_sf_eval.",
                             "value_categorical_coupled.", "volatility.", "sf_volatility.", "moves_left."))
    }
    raw = {
        "arch": arch, "model": weights, "opt": opt, "opt_param_names": names,
        "step": 37, "peak_lr": 0.0005, "fresh_rl_donor_provenance": None,
        "scheduler_class": type(trainer._scheduler).__name__,
        "scheduler": trainer._scheduler.state_dict(),
        "grad_clip_mode": "zclip",
        "zclip": dict(trainer.zclip_state_dict(), initialized=True, mean=1.4, var=0.1),
        "torch_rng": {"torch_cpu": torch.get_rng_state(), "torch_cuda": [torch.arange(16, dtype=torch.uint8)]},
    }
    # Force a nontrivial bias correction, an average distinct from raw and a shared generator weight.
    tracker = WeightAverage(trainer.model, mode="ema", updates=1, decay=0.5)
    carry = {
        "mode": "ema", "accumulator": CARRY_FORMAT, "total_updates": 2, "generation": 13, "decay": 0.5,
        "tensors": {k: weights[k].double() * -0.75 for k in tracker.keys},
    }
    avg = {"arch": arch, "model": _average(trainer.model, carry)}
    return raw, avg, carry


def _settings() -> TrainSettings:
    return TrainSettings(device="cpu", optimizer="nadamw", lr=0.0005, grad_clip="zclip",
                         warmup_steps=5, optimizer_state="continue")


def _average(model: Any, carry: dict) -> dict:
    return WeightAverage(model, mode="ema", updates=1, decay=carry["decay"], start=carry["tensors"],
                         start_total=carry["total_updates"]).state_dict(model)


def _seal(path: Path, layers: int = 8) -> dict:
    path.mkdir()
    raw, avg, carry = _parent(layers)
    outputs = {}
    for name, data in (("model", raw), ("model_avg", avg), ("weight_average_state", carry)):
        dest = path / f"{name}.pt"
        torch.save(data, dest)
        outputs[name] = {"sha256": sha256_file(dest)}
    manifest = {
        "schema": "SIMPLE_RL_STAGE_V1", "stage": "train", "generation": 13, "counts": {"updates": 1},
        "git": {"sha": "a" * 40, "dirty": False},
        "config": {"arch": raw["arch"], "settings": {
            "device": "cuda", "optimizer": "nadamw", "grad_clip": "zclip", "warmup_steps": 5,
            "lr_schedule": "flat", "lr": 0.0005, "weight_average": "ema", "weight_average_decay": 0.5,
        }},
        "outputs": outputs,
        "summary": {
            "start_step": 36, "end_step": 37, "updates": 1,
            "weight_average": {
                "sha256": outputs["model_avg"]["sha256"], "mode": "ema", "decay": 0.5, "total_updates": 2,
                "steps_seen": 1, "points": 1, "carried_from": {"total_updates": 1},
            },
        },
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def _same(left: Any, right: Any) -> None:
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for k in left:
            _same(left[k], right[k])
    elif isinstance(left, list):
        for a, b in zip(left, right, strict=True):
            _same(a, b)
    elif isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype
        assert torch.equal(left, right)
    else:
        assert left == right


@pytest.mark.parametrize(("layers", "passes"), [(8, 2), (12, 3)])
def test_sealed_conversion_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str], layers: int, passes: int) -> None:
    parent, dst = tmp_path / "source", tmp_path / "dest"
    manifest = _seal(parent, layers)
    sha = sha256_file(parent / "manifest.json")
    before = torch.get_rng_state()
    main(["--train-dir", str(parent), "--output-dir", str(dst), "--manifest-sha256", sha, "--passes", str(passes)])
    assert torch.equal(before, torch.get_rng_state())
    assert capsys.readouterr().out.endswith(f"{sha256_file(dst / 'SHA256SUMS')}  SHA256SUMS\n")
    assert not (dst / "manifest.json").exists()
    lineage = json.loads((dst / "conversion.json").read_text())
    assert lineage["parent_manifest_sha256"] == sha == sha256_file(parent / "manifest.json")
    assert lineage["parent_generation"] == 13
    assert lineage["optimizer_slots_preserved"] > 0
    inputs = {f"{k}.pt": v["sha256"] for k, v in manifest["outputs"].items()}
    assert lineage["inputs_sha256"] == inputs == {name: sha256_file(parent / name) for name in inputs}
    outputs = {name: sha256_file(dst / name) for name in inputs}
    assert lineage["outputs_sha256"] == outputs
    sums = {name: digest for digest, name in (line.split() for line in (dst / "SHA256SUMS").read_text().splitlines())}
    assert sums == {**outputs, "conversion.json": sha256_file(dst / "conversion.json")}

    raw = torch.load(parent / "model.pt", weights_only=True, map_location="cpu")
    new = torch.load(dst / "model.pt", weights_only=True, map_location="cpu")
    cfg = model_config_from_arch(new["arch"])
    assert isinstance(cfg, TiedPassModelConfig)
    assert (cfg.loop_start, cfg.loop_length, cfg.loop_passes) == ((layers - 4) // 2, 4, passes)
    assert new["arch"]["_schema_version"] == 21
    assert json.loads(json.dumps(new["arch"])) == lineage["arch"]
    trainer = build_trainer(cfg, _settings(), log_dir=None)
    report = continue_optimizer(trainer, dst / "model.pt", _settings())
    assert not report["differed"]
    assert not report["group_differed"]
    assert not report["reapplied"]
    _same(trainer._checkpoint_torch_rng, raw["torch_rng"])
    _same(trainer.zclip_state_dict(), raw["zclip"])
    _same(trainer._scheduler.state_dict(), raw["scheduler"])
    assert trainer.step == raw["step"]
    assert trainer._optimizer_param_names() == new["opt_param_names"]
    params = dict(trainer.model.named_parameters())
    assert params["loop_gates"] not in trainer.opt.state
    assert len(trainer.opt.state) == len(raw["opt"]["state"]) == lineage["optimizer_slots_preserved"]
    assert lineage["zero_gate_slot"] in new["opt"]["param_groups"][1]["params"]
    assert new["opt"]["param_groups"][1]["weight_decay"] == 0
    for i, key in enumerate(raw["opt_param_names"]):
        _same(raw["opt"]["state"].get(i), trainer.opt.state.get(params[key]))

    carry = load_carry_state(dst / "weight_average_state.pt")
    _same(carry["tensors"]["loop_gates"], torch.zeros(passes - 1, dtype=torch.float64))
    original = load_carry_state(parent / "weight_average_state.pt")
    _same(original, dict(carry, tensors={k: t for k, t in carry["tensors"].items() if k != "loop_gates"}))
    _same(_average(trainer.model, carry), torch.load(dst / "model_avg.pt", weights_only=True)["model"])

    x = torch.randn(2, infer_input_planes(cfg.input_extra_features), 8, 8)
    for name in ("model.pt", "model_avg.pt"):
        state = torch.load(dst / name, weights_only=True)["model"]
        _same(state.pop("loop_gates"), torch.zeros(passes - 1))
        _same(state, torch.load(parent / name, weights_only=True)["model"])
        assert state["layer_smolgens.0.gen_weight.weight"].data_ptr() == state["layer_smolgens.1.gen_weight.weight"].data_ptr()
        base = load_model_from_checkpoint(parent / name, require_complete=True)
        tied = load_model_from_checkpoint(dst / name, require_complete=True)
        with torch.inference_mode():
            _same(base(x), tied(x))


def test_reject_corrupt_or_incompatible_payloads() -> None:
    r, a, e = _parent()
    opt = r["opt"]
    state = opt["state"]
    names = r["opt_param_names"]
    key = names[0]
    alias = "layer_smolgens.1.gen_weight.weight"

    def altered(**changes: Any) -> dict:
        return dict(r, opt=dict(opt, state={**state, 0: dict(state[0], **changes)}))

    groups = opt["param_groups"]
    cases: list[tuple[str, dict, dict, dict, Any]] = [
        ("passes", r, a, e, 1),
        ("passes", r, a, e, 2.0),
        ("architectures", r, dict(a, arch={}), e, 2),
        ("name table", dict(r, opt_param_names=[names[1], names[0], *names[2:]]), a, e, 2),
        ("name table", dict(r, opt_param_names=names[1:]), a, e, 2),
        ("group order", dict(r, opt=dict(opt, param_groups=[dict(groups[0], params=[0, 0]), groups[1]])), a, e, 2),
        ("group order", dict(r, opt=dict(opt, param_groups=groups[::-1])), a, e, 2),
        ("group order", dict(r, opt=dict(opt, param_groups=[
            dict(groups[0], params=groups[0]["params"][1:]), groups[1]])), a, e, 2),
        ("hyperparameters", dict(r, opt=dict(opt, param_groups=[
            dict(groups[0], decoupled_weight_decay=False), groups[1]])), a, e, 2),
        ("unknown NAdamW", dict(r, opt=dict(opt, state={**state, 10001: state[0]})), a, e, 2),
        ("missing active", dict(r, opt=dict(opt, state={i: v for i, v in state.items() if i})), a, e, 2),
        ("exp_avg", altered(exp_avg=torch.zeros(99)), a, e, 2),
        ("second moment", altered(exp_avg_sq=-state[0]["exp_avg_sq"]), a, e, 2),
        ("storage alias", altered(exp_avg=state[0]["exp_avg_sq"]), a, e, 2),
        ("storage alias", altered(exp_avg=r["model"][key]), a, e, 2),
        ("clock", altered(step=torch.tensor(0.0)), a, e, 2),
        ("scheduler", dict(r, scheduler=dict(r["scheduler"], T_cur=0)), a, e, 2),
        ("RNG", dict(r, torch_rng={}), a, e, 2),
        ("CPU RNG", dict(r, torch_rng={"torch_cpu": torch.zeros_like(torch.get_rng_state())}), a, e, 2),
        ("CUDA RNG", dict(r, torch_rng=dict(r["torch_rng"], torch_cuda=[torch.zeros(1)])), a, e, 2),
        ("ZClip", dict(r, zclip=None), a, e, 2),
        ("EMA carry", r, a, dict(e, total_updates=0), 2),
        ("EMA key", r, a, dict(e, tensors={}), 2),
        ("EMA", r, a, dict(e, tensors={**e["tensors"], key: e["tensors"][key] + 1}), 2),
        ("model keys", dict(r, model={k: v for k, v in r["model"].items() if k != key}), a, e, 2),
        ("tied alias", dict(r, model={**r["model"], alias: r["model"][alias].clone()}), a, e, 2),
        ("tied alias", r, dict(a, model={**a["model"], alias: a["model"][alias].clone()}), e, 2),
        ("bad tensor", dict(r, model={**r["model"], key: torch.full_like(r["model"][key], float("nan"))}), a, e, 2),
    ]
    for reason, raw, avg, carry, passes in cases:
        with pytest.raises(ValueError, match=reason):
            convert_payloads(raw, avg, carry, passes=passes)


def test_refuse_corrupt_seals_and_overwrite(tmp_path: Path) -> None:
    src, dst = tmp_path / "src", tmp_path / "dst"
    m = _seal(src)
    path = src / "manifest.json"
    sha = sha256_file(path)
    with pytest.raises(ValueError, match="manifest SHA"):
        convert_sealed(src, dst, manifest_sha256="0" * 64, passes=2)
    with pytest.raises(ValueError, match="inside parent"):
        convert_sealed(src, src / "other", manifest_sha256=sha, passes=2)
    for role in m["outputs"]:
        checkpoint = src / f"{role}.pt"
        good = checkpoint.read_bytes()
        checkpoint.write_bytes(b"broken")
        with pytest.raises(ValueError, match=f"SHA mismatch {role}"):
            convert_sealed(src, dst, manifest_sha256=sha, passes=2)
        checkpoint.write_bytes(good)
    m["summary"]["end_step"] += 1
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError, match="manifest disagrees"):
        convert_sealed(src, dst, manifest_sha256=sha256_file(path), passes=2)
    assert not dst.exists()
    m["summary"]["end_step"] -= 1
    path.write_text(json.dumps(m))
    assert sha256_file(path) == sha
    dst.mkdir()
    (dst / "model.pt").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        convert_sealed(src, dst, manifest_sha256=sha, passes=2)
    assert (dst / "model.pt").read_bytes() == b"keep"


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_refuse_accelerator_build_before_opening_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str,
) -> None:
    monkeypatch.setattr(torch.version, backend, "test")
    with pytest.raises(ValueError, match="CPU build"):
        convert_sealed(tmp_path / "missing", tmp_path / "out", manifest_sha256="0" * 64, passes=2)
    with pytest.raises(ValueError, match="CPU build"):
        convert_payloads({}, {}, {}, passes=2)
    assert not (tmp_path / "out").exists()
