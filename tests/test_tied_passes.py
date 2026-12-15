"""Tied segments for scratch RL. The ablation runs fewer visits to the same weights."""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import pytest
import torch

from chess_anti_engine.inference import model_config_identity_key
from chess_anti_engine.model import (
    ModelConfig, TiedPassModelConfig, build_model, checkpoint_arch, infer_input_planes,
    model_config_from_flat_config, model_config_from_manifest_dict, model_config_to_manifest_dict,
    resume_model_config_from_arch,
)
from chess_anti_engine.model.grow import GrowError, check_configs, check_structure, plan_growth
from chess_anti_engine.model.transformer import ChessNet
from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer, continue_optimizer
from chess_anti_engine.simple_rl.weight_average import WeightAverage
from chess_anti_engine.uci.model_loader import load_model_from_checkpoint, model_config_from_arch


def _base() -> ModelConfig:
    return ModelConfig(
        num_layers=4, embed_dim=16, num_heads=2, ffn_mult=1.5, smolgen_mode="per_layer",
        smolgen_hidden_channels=4, smolgen_hidden_sz=16, smolgen_gen_sz=16,
        smolgen_bias_scale="layer_head", use_deepnorm=True, phase_smolgen=True,
    )


def _tied(passes: int = 3) -> TiedPassModelConfig:
    return TiedPassModelConfig(**asdict(_base()), loop_start=1, loop_length=2, loop_passes=passes)


def _inputs() -> torch.Tensor:
    return torch.randn(2, infer_input_planes(_base().input_extra_features), 8, 8)


@pytest.mark.parametrize("passes", [2, 3])
def test_legacy_state_and_zero_gates_preserve_every_head(passes: int) -> None:
    torch.manual_seed(123)
    plain = build_model(_base()).eval()
    torch.manual_seed(123)
    tied = cast(ChessNet, build_model(_tied(passes))).eval()
    assert tied.loop_gates is not None
    assert torch.equal(tied.loop_gates, torch.zeros(passes - 1))
    assert set(tied.state_dict()) == set(plain.state_dict()) | {"loop_gates"}
    assert sum(p.numel() for p in tied.parameters()) - sum(p.numel() for p in plain.parameters()) == passes - 1
    for key, tensor in plain.state_dict().items():
        assert torch.equal(tensor, tied.state_dict()[key]), key
    x = _inputs()
    reference, actual = plain(x), tied(x)
    assert actual.keys() == reference.keys()
    for key, expected in reference.items():
        assert torch.equal(expected, actual[key]), key
    tied.train()
    tied(x)["wdl"].sum().backward()
    grad = tied.loop_gates.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert (grad != 0).all()


def test_each_pass_reads_updated_tokens_and_backpropagates_through_the_same_blocks() -> None:
    torch.manual_seed(44)
    cfg = replace(_tied(), use_dynamic_relations=True, arc_attention_bias="basic",
                  embed_dim_by_layer=(12, 16, 16, 20))
    net = cast(ChessNet, build_model(cfg))
    assert net.loop_gates is not None
    assert net.layer_smolgens is not None
    assert net.dynamic_relation_weight is not None
    with torch.no_grad():
        net.loop_gates.copy_(torch.tensor([0.25, 0.75]))
        net.dynamic_relation_weight.normal_()
    sequence: list[int] = []
    blocks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    biases: list[tuple[torch.Tensor, torch.Tensor]] = []

    def record(block: Any, args: tuple, result: torch.Tensor) -> None:
        sequence.append(list(net.blocks).index(block))
        blocks.append((args[0], args[1], result))
        result.retain_grad()

    def record_bias(_module: Any, args: tuple, result: torch.Tensor) -> None:
        biases.append((args[0], result))

    for module in net.blocks:
        module.register_forward_hook(record)
    for module in net.layer_smolgens:
        module.register_forward_hook(record_bias)
    relations = torch.randint(2, (2, 5, 64, 64), dtype=torch.uint8)
    result = net(_inputs(), relations=relations)
    assert sequence == [0, 1, 2, 1, 2, 1, 2, 3]
    assert blocks[3][0] is blocks[2][2]
    expected_mid = blocks[2][2] + 0.25 * (blocks[4][2] - blocks[2][2])
    assert torch.equal(blocks[5][0], expected_mid)
    expected_end = expected_mid + 0.75 * (blocks[6][2] - expected_mid)
    assert torch.equal(blocks[7][0], net.width_adapters[2](expected_end))
    for i, (tokens, actual, _), (source, bias) in zip(sequence, blocks, biases, strict=True):
        assert tokens is source
        expected = net._attention_bias_for_layer(i, bias, dtype=tokens.dtype, device=tokens.device)
        assert expected is not None
        dyn = torch.einsum("hk,bkft->bhft", net.dynamic_relation_weight[i], relations.float())
        torch.testing.assert_close(actual, expected + dyn)
    result["wdl"].sum().backward()
    for _, _, out in blocks:
        assert out.grad is not None
        assert out.grad.abs().sum() > 0


def test_eval_override_reaches_dense_inference_and_both_legal_paths() -> None:
    torch.manual_seed(16)
    net = cast(ChessNet, build_model(replace(_tied(), smolgen_mode="shared")))
    assert net.smolgen is not None
    assert net.loop_gates is not None
    x = _inputs()
    with pytest.raises(ValueError, match="eval_passes"):
        net(x, eval_passes=1)
    net.eval()
    for invalid in (0, True, 4, 2.0):
        with pytest.raises(ValueError, match="eval_passes"):
            net(x, eval_passes=invalid)
    seen: list[torch.Tensor] = []
    net.smolgen.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    with torch.no_grad():
        net.loop_gates.fill_(0.5)
        full = net(x)
        assert len(seen) == 3
        assert not torch.equal(seen[1], seen[2])
        two = net(x, eval_passes=2)
        one = net(x, eval_passes=1)
        assert len(seen) == 6
        assert not torch.equal(one["wdl"], two["wdl"])
        assert not torch.equal(two["wdl"], full["wdl"])
        net._inference_only = True
        assert torch.equal(net(x)["wdl"], full["wdl"])
        assert torch.equal(net(x, eval_passes=1)["policy_own"], one["policy_own"])
        flat = torch.tensor([0, 1, 2, 3])
        for layout in ({"legal_counts": torch.tensor([2, 2])}, {"legal_rows": torch.tensor([0, 0, 1, 1])}):
            assert torch.equal(net(x, legal_flat=flat, **layout)["wdl"], full["wdl"])
            assert torch.equal(net(x, legal_flat=flat, **layout, eval_passes=2)["wdl"], two["wdl"])


def test_arch_identity_and_strict_versions(tmp_path: Path) -> None:
    from scripts.simple_rl_loop import random_init_arch

    ordinary = checkpoint_arch(_base())
    assert ordinary == {"_schema_version": 20, **asdict(_base())}
    assert "loop_passes" not in model_config_to_manifest_dict(_base())
    assert model_config_from_arch(ordinary) == _base()
    cfg = _tied()
    arch = checkpoint_arch(cfg)
    assert arch["_schema_version"] == 21
    assert model_config_from_arch(arch) == cfg
    assert resume_model_config_from_arch(arch, _base()) == cfg
    assert model_config_from_manifest_dict(model_config_to_manifest_dict(cfg)) == cfg
    assert model_config_from_flat_config(asdict(cfg)) == cfg
    path = tmp_path / "loop.json"
    path.write_text(json.dumps(asdict(cfg)))
    raw, parsed = random_init_arch(model_config=str(path), arch_from=None)
    assert parsed == cfg
    assert raw["_schema_version"] == 21
    for other in (_base(), _tied(2), replace(cfg, loop_start=0), replace(cfg, loop_length=1)):
        assert model_config_identity_key(other) != model_config_identity_key(cfg)
    for invalid in ({**ordinary, "_schema_version": 21}, {**arch, "_schema_version": 20},
                    {**arch, "_schema_version": 22}, {k: v for k, v in arch.items() if k != "loop_length"}):
        with pytest.raises(ValueError, match=r"loop|schema|tied"):
            model_config_from_arch(invalid)
        with pytest.raises(ValueError, match=r"loop|schema|tied"):
            resume_model_config_from_arch(invalid, _base())


def test_gate_is_optimized_and_served_with_ema_and_resume(tmp_path: Path) -> None:
    torch.manual_seed(27)
    cfg = replace(_tied(), use_gradient_checkpointing=True)
    settings = TrainSettings(device="cpu", optimizer="nadamw", lr=5e-4, optimizer_state="continue")
    trainer = build_trainer(cfg, settings, log_dir=tmp_path)
    model = trainer.model
    gate = model.loop_gates
    groups = [g for g in trainer.opt.param_groups for p in g["params"] if p is gate]
    assert len(groups) == 1
    assert groups[0]["weight_decay"] == 0
    avg = WeightAverage(model, mode="ema", updates=2, decay=0.5).attach(trainer.opt)
    x = _inputs()
    gates = []
    for _ in range(2):
        trainer.opt.zero_grad()
        model(x)["wdl"].sum().backward()
        trainer.opt.step()
        gates.append(gate.detach().clone())
    avg.remove()
    assert (gates[0] != 0).all()
    assert not torch.equal(gates[0], gates[1])
    averaged = avg.state_dict(model)
    torch.testing.assert_close(averaged["loop_gates"], (gates[0] + 2 * gates[1]) / 3)
    path = tmp_path / "trainer.pt"
    trainer.save(path)
    assert torch.load(path, weights_only=True)["arch"] == checkpoint_arch(cfg)
    resumed = build_trainer(cfg, settings, log_dir=tmp_path)
    continue_optimizer(resumed, path, settings)
    assert torch.equal(resumed.model.loop_gates, gate)
    saved = trainer.opt.state[gate]
    restored = resumed.opt.state[resumed.model.loop_gates]
    assert saved.keys() == restored.keys()
    assert saved["step"] == restored["step"] == 2
    assert torch.equal(saved["exp_avg"], restored["exp_avg"])
    trainer.writer.close()
    resumed.writer.close()
    model.eval()
    loaded = load_model_from_checkpoint(path, device="cpu")
    assert torch.equal(loaded(x)["wdl"], model(x)["wdl"])
    torch.save({"arch": checkpoint_arch(cfg), "model": averaged}, path)
    loaded_avg = load_model_from_checkpoint(path, device="cpu")
    assert torch.equal(loaded_avg.state_dict()["loop_gates"], averaged["loop_gates"])


def test_invalid_specs_and_incompatible_topologies_are_rejected() -> None:
    cfg = _tied()
    for bad in ({"loop_start": -1}, {"loop_start": True}, {"loop_length": 0}, {"loop_length": 4},
                {"loop_passes": 4}, {"loop_passes": 1}, {"loop_passes": 2.0}, {"kind": "tiny"}):
        with pytest.raises(ValueError, match=r"loop|schema|tied"):
            replace(cfg, **bad)
    with pytest.raises(ValueError, match="equal block widths"):
        build_model(replace(cfg, embed_dim_by_layer=(16, 12, 16, 16)))
    with pytest.raises(ValueError, match="shared Smolgen"):
        build_model(replace(cfg, smolgen_mode="shared", embed_dim_by_layer=(12, 16, 16, 16)))
    model = cast(ChessNet, build_model(cfg))
    with pytest.raises(GrowError, match="tied"):
        check_structure(model)
    with pytest.raises(GrowError, match="tied"):
        check_configs(cfg, replace(cfg, num_layers=5), plan_growth(4, [1]))
    model.resid_channel_dropout = 0.1
    with pytest.raises(ValueError, match="dropout"):
        model(_inputs())


def test_ordinary_runtime_config_stays_compatible_with_both_union_proofs(tmp_path: Path) -> None:
    from scripts import core_selfplay_union_stored_row_once_proof as plain
    from scripts import core_selfplay_union_policy_anchor_stored_row_once_proof as anchored

    trainer = build_trainer(_base(), TrainSettings(device="cpu"), log_dir=tmp_path)
    try:
        arch = checkpoint_arch(_base())
        facts = plain.model_facts(trainer, torch, arch)
        anchor = anchored.actual_model_facts(trainer.model, torch, arch)
        runtime = facts["actual_model_configuration"]
        assert runtime == anchor["actual_model_configuration"]
        assert not any(k.startswith("loop_") for k in runtime)
        tied = cast(ChessNet, build_model(_tied()))
        assert asdict(tied.cfg)["loop_passes"] == 3
        assert model_config_identity_key(trainer.model.cfg) != model_config_identity_key(tied.cfg)
    finally:
        trainer.writer.close()


def test_checkpoint_rewriters_keep_tied_version_and_trained_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from scripts import reinit_value_heads, shrink_ffn_checkpoint

    cfg = _tied()
    state = build_model(cfg).state_dict()
    state["loop_gates"].copy_(torch.tensor([0.25, 0.75]))
    path = tmp_path / "seeds" / "slot_000" / "trainer.pt"
    path.parent.mkdir(parents=True)
    torch.save({"model": state, "arch": checkpoint_arch(cfg)}, path)
    monkeypatch.setattr(sys, "argv", ["reinit_value_heads", str(tmp_path)])
    reinit_value_heads.main()
    reinitialized = torch.load(path, map_location="cpu", weights_only=True)
    assert model_config_from_arch(reinitialized["arch"]) == cfg
    assert torch.equal(load_model_from_checkpoint(path).state_dict()["loop_gates"], state["loop_gates"])
    assert not torch.equal(reinitialized["model"]["value_wdl.net.2.weight"], state["value_wdl.net.2.weight"])
    shrunk, target, _ = shrink_ffn_checkpoint.shrink_checkpoint(
        reinitialized, ckpt_path=path, target_schedule=(1.0,) * cfg.num_layers,
    )
    assert target.ffn_mult == 1.0
    assert shrunk["arch"]["_schema_version"] == 21
    assert model_config_from_arch(shrunk["arch"]) == target
    torch.save(shrunk, path)
    assert torch.equal(load_model_from_checkpoint(path).state_dict()["loop_gates"], state["loop_gates"])


def test_tolerant_load_refuses_gate_drift_before_copy() -> None:
    from chess_anti_engine.model import load_state_dict_tolerant

    plain = build_model(_base())
    tied = build_model(_tied())
    for target, source in ((plain, tied), (tied, plain), (tied, build_model(_tied(2)))):
        before = target.state_dict()["embed.weight"].clone()
        with pytest.raises(ValueError, match="loop_gates mismatch"):
            load_state_dict_tolerant(target, {"_orig_mod." + k: v for k, v in source.state_dict().items()})
        assert torch.equal(target.state_dict()["embed.weight"], before)


def test_aot_build_and_rebind_refuse_tied_models_before_export_or_device_access(tmp_path: Path) -> None:
    from chess_anti_engine.inference import build_aot_constants
    from scripts import build_aot_packages as aot

    tied = build_model(_tied())
    state = tied.state_dict()
    plain = build_model(_base()).state_dict()
    path = tmp_path / "source.pt"
    for payload in (state, {"model": plain, "arch": checkpoint_arch(_tied())},
                    {"model": {"_orig_mod.loop_gates": state["loop_gates"]}}):
        torch.save(payload, path)
        with pytest.raises(ValueError, match=r"AOT.*tied"):
            aot.load_checkpoint_state_dict(path)
    for cfg, source in ((_base(), state), (_tied(), plain)):
        with pytest.raises(ValueError, match=r"AOT.*tied"):
            aot.build_reference_model(cfg, source, device="cpu")
    out = tmp_path / "package.pt2"
    with pytest.raises(ValueError, match=r"AOT.*tied"):
        aot.compile_bucket_package(tied, bucket=1, input_planes=175, out_path=out,
                                   inductor_configs={}, state_dict=plain)
    assert not out.exists()
    for weights, keys in ((state, ["embed.weight"]), (plain, ["loop_gates"]),
                          ({"module._orig_mod.loop_gates": state["loop_gates"]}, [])):
        with pytest.raises(ValueError, match=r"AOT.*tied"):
            build_aot_constants(weights, keys, device="cpu")


@pytest.mark.parametrize("aot", [False, True])
def test_serving_rejects_tied_drift_before_constructing_model(tmp_path: Path, aot: bool) -> None:
    from types import SimpleNamespace

    from chess_anti_engine.inference import SlotBroker, _SlotLayout
    from chess_anti_engine.worker import WorkerSession

    path = tmp_path / "latest_model.pt"
    broker = object.__new__(SlotBroker)
    broker._aot_models = {1: object()} if aot else {}
    broker._model = None
    broker._layout = _SlotLayout.compute(1, infer_input_planes(_base().input_extra_features))
    broker.publish_dir = tmp_path
    worker = object.__new__(WorkerSession)
    worker.args = SimpleNamespace(aot_dir="packages" if aot else None)
    pairs = ((_base(), _tied()), (_tied(), _base())) if aot else ((_tied(), replace(_tied(), loop_start=0)),)
    expected = r"AOT.*tied" if aot else "tied segment mismatch"
    for cfg, embedded in pairs:
        broker._manifest_cache = None
        manifest = {"model": {"sha256": "a"}, "model_config": model_config_to_manifest_dict(cfg)}
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
        model = build_model(_base() if aot else embedded)
        torch.save({"model": model.state_dict(), "arch": checkpoint_arch(embedded)}, path)
        with pytest.raises(ValueError, match=expected):
            broker._ensure_model()
        with pytest.raises(ValueError, match=expected):
            worker._load_and_compile_model(path, cfg, label="test", sha_short="a")


def test_shared_broker_rejects_same_shape_tied_drift(tmp_path: Path) -> None:
    from chess_anti_engine.inference import SharedSlotBroker

    broker = object.__new__(SharedSlotBroker)
    broker.server_root = tmp_path
    broker._trial_manifest_sigs = {}
    broker._trial_shas = {}
    broker._model_config_key = None
    publish = tmp_path / "trials" / "test" / "publish"
    publish.mkdir(parents=True)
    manifest = {"model": {"sha256": "a"}, "model_config": model_config_to_manifest_dict(_tied())}
    (publish / "manifest.json").write_text(json.dumps(manifest))
    cfg = replace(_tied(), loop_length=1)
    torch.save({"model": build_model(cfg).state_dict(), "arch": checkpoint_arch(cfg)}, publish / "latest_model.pt")
    with pytest.raises(ValueError, match="tied segment mismatch"):
        broker._load_trial_weights("test")
    assert not broker._trial_shas


@pytest.mark.parametrize("field", ["loop_start", "loop_length"])
def test_same_shape_state_cannot_redirect_tied_segment(tmp_path: Path, field: str) -> None:
    from chess_anti_engine import arena
    from chess_anti_engine.simple_rl.learn import load_weights
    from chess_anti_engine.tune.trainable_init import _load_model_only

    path = tmp_path / "trainer.pt"
    cfg = _tied()
    state = build_model(cfg).state_dict()
    torch.save({"model": state, "arch": checkpoint_arch(cfg)}, path)
    other = replace(cfg, loop_start=0) if field == "loop_start" else replace(cfg, loop_length=1)
    with pytest.raises(ValueError, match="tied segment mismatch"):
        load_model_from_checkpoint(path, model_config=other, require_complete=False)
    trainer = build_trainer(other, TrainSettings(device="cpu"), log_dir=tmp_path)
    try:
        before = trainer.model.state_dict()["embed.weight"].clone()
        for exact in (False, True):
            with pytest.raises(ValueError, match="tied segment mismatch"):
                trainer.load(path, exact_resume=exact)
        with pytest.raises(ValueError, match="tied segment mismatch"):
            load_weights(trainer, path)
        with pytest.raises(ValueError, match="tied segment mismatch"):
            _load_model_only(path, trainer, device="cpu", label="test")
        with pytest.raises(ValueError, match="tied segment mismatch"):
            arena._load_state_dict(path, trainer.model)
        assert torch.equal(before, trainer.model.state_dict()["embed.weight"])
    finally:
        trainer.writer.close()
