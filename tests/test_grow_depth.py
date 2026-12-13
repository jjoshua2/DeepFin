"""Function-preserving depth growth (chess_anti_engine/model/grow.py, scripts/grow_checkpoint.py).

The nets here are the scratch loop's architecture family (``S256X8``'s switches: deepnorm, per-layer Smolgen with
a shared generator, per-layer-per-head Smolgen scale, relation basis, split QKV, linear policy embedding, coupled
categorical head) at toy width, with every LayerNorm gamma/beta, bias and per-layer scale perturbed away from its
init: on a freshly built net the LayerNorm move would be invisible (identity affines everywhere).
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from chess_anti_engine.model import ARCH_SCHEMA_VERSION, ModelConfig, build_model
from chess_anti_engine.model import grow
from chess_anti_engine.uci.model_loader import model_config_from_arch
from tests.test_simple_rl_value_head_lr import S256X8, S256X8_PARAMS

# S256X8 at toy width. history_rep_fix is an input-encoding switch (no parameter), off as in the CLI harness.
TOY: dict[str, Any] = {**S256X8, "embed_dim": 32, "num_heads": 2, "num_layers": 2, "smolgen_hidden_channels": 4,
                       "smolgen_hidden_sz": 16, "smolgen_gen_sz": 16, "aux_policy_head_dim": 16,
                       "history_rep_fix": False}
#: s256x8 grown to 12 blocks: unique-storage parameter count of a fresh s256x12 (CPU, 2026-12-13).
S256X12_PARAMS = 22_106_869


def _cfg(spec: dict[str, Any], **over: Any) -> Any:
    return model_config_from_arch({"_schema_version": ARCH_SCHEMA_VERSION, **dataclasses.asdict(ModelConfig()),
                                   **spec, **over})


def _perturbed(cfg: Any, seed: int = 0) -> Any:
    """A built net with every 1-D parameter (LayerNorm affines, biases, scales) and the zero-init relation weights
    moved off their init, so every term of the construction is exercised."""
    torch.manual_seed(seed)
    m = build_model(cfg)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.ndim <= 1 or "relation_weight" in name or name == "smolgen_layer_head_scale":
                p.add_(torch.randn_like(p) * 0.3)
    return m.eval()


def _x(n: int = 48, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, 175, 8, 8, generator=g) < 0.12).float()


def _grow(src: Any, src_cfg: Any, positions: tuple[int, ...], seed: int = 5) -> tuple[Any, dict]:
    plan = grow.plan_growth(int(src_cfg.num_layers), positions)
    tgt_cfg = dataclasses.replace(src_cfg, num_layers=plan.new_layers)
    grow.check_configs(src_cfg, tgt_cfg, plan)
    tgt: Any = grow.build_fresh(tgt_cfg, seed).to(dtype=next(src.parameters()).dtype)  # fp64 grows in fp64
    state, report = grow.grow_model_state(src.state_dict(), src, tgt, plan)
    tgt.load_state_dict(state, strict=True)
    return tgt.eval(), report


PLANS = [(1,), (0,), (0, 1), (1, 1), (0, 0, 1)]


@pytest.mark.parametrize("positions", PLANS)
def test_grown_net_computes_the_source_function_fp32(positions: tuple[int, ...]) -> None:
    cfg = _cfg(TOY)
    src = _perturbed(cfg)
    grown, report = _grow(src, cfg, positions)
    diff = grow.max_output_difference(src, grown, _x())
    assert set(diff) >= {"policy_own", "wdl", "policy_soft", "policy_sf", "policy_future", "sf_eval", "categorical",
                         "volatility", "sf_volatility", "moves_left"}
    assert max(diff.values()) <= 1e-4, diff
    assert report["k_branch_rescale"] == pytest.approx(((2 + len(positions)) / 2) ** 0.25, rel=1e-12)


def _layernorm_eps_zero(m: nn.Module) -> None:
    for mod in m.modules():
        if isinstance(mod, nn.LayerNorm):
            mod.eps = 0.0


@pytest.mark.parametrize("positions", PLANS)
def test_grown_net_is_exact_in_fp64_with_layernorm_eps_zero(positions: tuple[int, ...]) -> None:
    """The fp32 residual is LayerNorm eps (and fp32 rounding of the k-scaled weights) and nothing else: grown in
    fp64 with eps 0, the construction is exact."""
    cfg = _cfg(TOY)
    src = _perturbed(cfg).double()
    grown, _ = _grow(src, cfg, positions)
    grown = grown.double()
    _layernorm_eps_zero(src)
    _layernorm_eps_zero(grown)
    diff = grow.max_output_difference(src, grown, _x().double())
    assert max(diff.values()) <= 1e-10, diff


def _break_ln_move(grown: nn.Module, report: dict) -> None:
    sd = grown.state_dict()
    with torch.no_grad():
        for pred, carrier in report["ln2_moved"].items():
            for p in ("weight", "bias"):
                sd[f"blocks.{pred}.ln2.{p}"].copy_(sd[f"blocks.{carrier}.ln2.{p}"])
                sd[f"blocks.{carrier}.ln2.{p}"].fill_(1.0 if p == "weight" else 0.0)


def _break_rescale(grown: nn.Module, report: dict) -> None:
    sd = grown.state_dict()
    new = set(report["new_blocks"])
    with torch.no_grad():
        for name, t in sd.items():
            parts = name.split(".", 2)
            if parts[0] == "blocks" and int(parts[1]) not in new and parts[2] in grow.BRANCH_OUTPUT_SUFFIXES:
                t.div_(report["k_branch_rescale"])


@pytest.mark.parametrize(("breaker", "floor"), [(_break_ln_move, 1e-2), (_break_rescale, 1e-3)])
def test_each_ingredient_is_needed(breaker: Any, floor: float) -> None:
    """Without the LayerNorm move, or without the deepnorm rescale, the grown net is a different function."""
    cfg = _cfg(TOY)
    src = _perturbed(cfg)
    grown, report = _grow(src, cfg, (0, 1))
    breaker(grown, report)
    assert max(grow.max_output_difference(src, grown, _x()).values()) > floor


def test_refusals() -> None:
    cfg = _cfg(TOY)
    with pytest.raises(grow.GrowError, match="before block 0"):
        grow.plan_growth(2, [-1])
    with pytest.raises(grow.GrowError, match=r"outside 0\.\.1"):
        grow.plan_growth(2, [2])
    with pytest.raises(grow.GrowError, match="no insertion positions"):
        grow.plan_growth(2, [])
    plan = grow.plan_growth(2, [1])
    with pytest.raises(grow.GrowError, match="more than depth"):
        grow.check_configs(cfg, dataclasses.replace(cfg, num_layers=3, ffn_mult=2.0), plan)
    with pytest.raises(grow.GrowError, match="make 3"):
        grow.check_configs(cfg, dataclasses.replace(cfg, num_layers=4), plan)
    sched = _cfg(TOY, embed_dim_by_layer=[32, 32])
    with pytest.raises(grow.GrowError, match="embed_dim_by_layer"):
        grow.check_configs(sched, dataclasses.replace(sched, num_layers=3, embed_dim_by_layer=(32, 32, 32)), plan)
    tiny = _cfg({"kind": "tiny"})
    with pytest.raises(grow.GrowError, match="transformer"):
        grow.check_configs(tiny, tiny, plan)

    src = _perturbed(cfg)
    tgt = grow.build_fresh(dataclasses.replace(cfg, num_layers=3), 0)
    state = dict(src.state_dict())
    state["blocks.0.extra.weight"] = torch.zeros(1)
    with pytest.raises(grow.GrowError, match="unknown"):
        grow.grow_model_state(state, src, tgt, plan)
    state = dict(src.state_dict())
    del state["blocks.1.ln2.bias"]
    with pytest.raises(grow.GrowError, match="missing"):
        grow.grow_model_state(state, src, tgt, plan)
    state = {k: v.clone() for k, v in src.state_dict().items()}
    state["layer_smolgens.1.gen_weight.weight"] += 1.0
    with pytest.raises(grow.GrowError, match="tie is broken"):
        grow.grow_model_state(state, src, tgt, plan)
    with pytest.raises(grow.GrowError, match="ChessNet"):
        grow.check_structure(build_model(tiny))


def test_a_non_post_norm_block_is_refused() -> None:
    cfg = _cfg(TOY)
    src = _perturbed(cfg)
    src.blocks[1].ln2 = nn.RMSNorm(32)  # stands in for any other block form
    with pytest.raises(grow.GrowError, match=r"affine nn\.LayerNorm"):
        grow.check_structure(src)


def _loss(out: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack([(v.float() ** 2).mean() for v in out.values()]).sum()


def test_new_blocks_train_from_step_one() -> None:
    """Zero-init cuts the forward path, not the gradient: the zeroed projections get gradient at step 0, everything
    upstream of them (exactly zero at step 0) gets gradient after one optimizer step."""
    cfg = _cfg(TOY)
    src = _perturbed(cfg)
    grown, report = _grow(src, cfg, (0, 1))
    grown.train()
    params = dict(grown.named_parameters())
    _loss(grown(_x(16))).backward()
    upstream = ("q_proj.weight", "k_proj.weight", "v_proj.weight", "ffn.0.weight")
    for n in report["new_blocks"]:
        for w in ("out_proj.weight", "ffn.2.weight"):
            g = params[f"blocks.{n}.{w}"].grad
            assert g is not None, (n, w)
            assert float(g.abs().max()) > 0, (n, w)
        for w in upstream:
            g = params[f"blocks.{n}.{w}"].grad
            assert g is None or float(g.abs().max()) == 0.0, (n, w)
        g = params[f"layer_smolgens.{n}.dense1.weight"].grad
        assert g is None or float(g.abs().max()) == 0.0
    torch.optim.NAdam(grown.parameters(), lr=1e-3, betas=(0.9, 0.98), decoupled_weight_decay=True).step()
    grown.zero_grad()
    _loss(grown(_x(16))).backward()
    for n in report["new_blocks"]:
        for name in (*(f"blocks.{n}.{w}" for w in (*upstream, "out_proj.weight", "ffn.2.weight")),
                     f"layer_smolgens.{n}.dense1.weight"):
            g = params[name].grad
            assert g is not None, name
            assert float(g.abs().max()) > 0, name


def test_one_generator_storage_holding_the_sources_tensor() -> None:
    cfg = _cfg(TOY)
    src = _perturbed(cfg)
    grown, _ = _grow(src, cfg, (0, 1, 1))
    slots = [p for n, p in grown.named_parameters(remove_duplicate=False) if grow._GEN_WEIGHT_RE.match(n)]
    assert len(slots) == 5
    assert len({p.data_ptr() for p in slots}) == 1
    assert torch.equal(slots[0], src.layer_smolgens[0].gen_weight.weight)


def test_new_per_layer_rows_keep_the_fresh_init_and_old_rows_move() -> None:
    cfg = _cfg(TOY)
    src = _perturbed(cfg)
    grown, _ = _grow(src, cfg, (0,))
    fresh: Any = grow.build_fresh(dataclasses.replace(cfg, num_layers=3), 5)
    got, old = grown.smolgen_layer_head_scale, src.smolgen_layer_head_scale
    assert torch.equal(got[0], old[0])
    assert torch.equal(got[2], old[1])
    assert torch.equal(got[1], fresh.smolgen_layer_head_scale[1])  # ones: a fresh layer's scale


def test_s256x12_parameter_count_equals_a_fresh_build() -> None:
    """Counted by unique storage (tests/test_param_count.py): the tied generator counts once."""
    cfg = _cfg(S256X8)
    torch.manual_seed(0)
    src = build_model(cfg)
    assert sum(p.numel() for p in src.parameters()) == S256X8_PARAMS
    grown, _ = _grow(src, cfg, (1, 3, 5, 7))
    fresh = build_model(dataclasses.replace(cfg, num_layers=12))
    count = sum(p.numel() for p in grown.parameters())
    assert count == sum(p.numel() for p in fresh.parameters()) == S256X12_PARAMS


def test_value_head_parameters_are_unchanged() -> None:
    from chess_anti_engine.simple_rl.learn import value_head_parameters

    cfg = _cfg(TOY)
    src = _perturbed(cfg)
    grown, _ = _grow(src, cfg, (0, 1))
    names = [n for n, _ in value_head_parameters(src)]
    assert names == [n for n, _ in value_head_parameters(grown)]
    for (n, a), (_, b) in zip(value_head_parameters(src), value_head_parameters(grown), strict=True):
        assert torch.equal(a, b), n


# ---------------------------------------------------------------------------------------------------------------------
# the checkpoint tool and the loop's --init-optimizer-state checkpoint route
# ---------------------------------------------------------------------------------------------------------------------

def _spec_file(path: Path, **over: Any) -> Path:
    path.write_text(json.dumps({**TOY, **over}))
    return path


def _source_checkpoint(path: Path) -> Path:
    """A Trainer checkpoint of the toy spec with real optimizer moments (two steps) and perturbed weights."""
    from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer

    trainer = build_trainer(_cfg(TOY), TrainSettings(device="cpu", lr=1e-3), log_dir=None)
    trainer.model.load_state_dict(_perturbed(_cfg(TOY)).state_dict())
    for _ in range(2):
        for p in trainer.model.parameters():
            p.grad = torch.randn_like(p) * 1e-3
        trainer.opt.step()
    trainer.save(path)
    return path


def _rows(path: Path) -> Path:
    np.savez(path, x=_x(40).numpy().astype(np.float16))
    return path


def _tool(tmp_path: Path, out: str = "grown", positions: tuple[int, ...] = (0, 1)) -> tuple[Path, dict]:
    from scripts.grow_checkpoint import grow_checkpoint

    src = tmp_path / "src.pt"
    if not src.exists():
        _source_checkpoint(src)
        torch.save({"model": torch.load(src, weights_only=True)["model"],
                    "arch": torch.load(src, weights_only=True)["arch"]}, tmp_path / "src_avg.pt")
    manifest = grow_checkpoint(
        source_checkpoint=src, source_spec=_spec_file(tmp_path / "s.json"),
        target_spec=_spec_file(tmp_path / "t.json", num_layers=2 + len(positions)), insert_after=list(positions),
        seed=11, rows=_rows(tmp_path / "rows.npz"), out_dir=tmp_path / out, source_average=tmp_path / "src_avg.pt")
    return tmp_path / out, manifest


def test_tool_writes_a_checkpoint_the_loop_init_route_accepts(tmp_path: Path) -> None:
    """``init_optimizer_from_checkpoint`` is the function the loop pin 4acb64300 calls at generation 1; it (with
    check_init_optimizer_source, load_weights, _resolve_group_diff, build_trainer) is byte-identical at that pin and
    on main, so main's copy is the pin's."""
    from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer, init_optimizer_from_checkpoint

    out, manifest = _tool(tmp_path)
    assert sorted(p.name for p in out.iterdir()) == ["manifest.json", "model.pt", "model_avg.pt"]
    assert manifest["max_abs_difference"]["raw"]["policy_own"] <= 1e-4
    assert max(manifest["max_abs_difference"]["average"].values()) <= 1e-4
    avg = torch.load(out / "model_avg.pt", map_location="cpu", weights_only=True)["model"]
    tied = [t for n, t in avg.items() if grow._GEN_WEIGHT_RE.match(n)]
    assert len(tied) == 4
    assert len({t.untyped_storage().data_ptr() for t in tied}) == 1  # saved once
    want = TrainSettings(device="cpu", lr=1e-3, init_optimizer_state="checkpoint", warmup_steps=0)
    payload = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    trainer = build_trainer(model_config_from_arch(payload["arch"]), want, log_dir=None)
    info = init_optimizer_from_checkpoint(trainer, out / "model.pt", want)
    assert info["state_step_min"] == info["state_step_max"] == 2
    assert payload["arch"]["num_layers"] == 4
    assert manifest["target"]["unique_params"] == manifest["target"]["fresh_target_spec_unique_params"]

    # Slot by slot, against the source's moments.
    src = torch.load(tmp_path / "src.pt", map_location="cpu", weights_only=True)
    s_state = {n: src["opt"]["state"][i] for i, n in enumerate(src["opt_param_names"]) if i in src["opt"]["state"]}
    t_state = {n: payload["opt"]["state"].get(i) for i, n in enumerate(payload["opt_param_names"])}
    k = manifest["plan"]["k_branch_rescale"]
    # positions (0, 1) on 2 blocks: old 0 -> 0, new 1, old 1 -> 2, new 3; ln2 of 0 moves to 1, of 2 to 3.
    assert torch.equal(t_state["blocks.2.q_proj.weight"]["exp_avg"], s_state["blocks.1.q_proj.weight"]["exp_avg"])
    for key, power in (("exp_avg", 1), ("exp_avg_sq", 2)):
        assert torch.allclose(t_state["blocks.2.out_proj.weight"][key],
                              s_state["blocks.1.out_proj.weight"][key] / k ** power, rtol=1e-6, atol=0)
    assert torch.equal(t_state["blocks.1.ln2.weight"]["exp_avg_sq"], s_state["blocks.0.ln2.weight"]["exp_avg_sq"])
    assert torch.equal(t_state["blocks.3.ln2.bias"]["exp_avg"], s_state["blocks.1.ln2.bias"]["exp_avg"])
    for fresh in ("blocks.0.ln2.weight", "blocks.2.ln2.bias", "blocks.1.q_proj.weight", "blocks.3.ffn.2.weight",
                  "layer_smolgens.1.dense1.weight"):
        assert t_state[fresh] is None, fresh
    rows = t_state["smolgen_layer_head_scale"]["exp_avg"]
    assert torch.equal(rows[2], s_state["smolgen_layer_head_scale"]["exp_avg"][1])
    assert float(rows[1].abs().max()) == 0.0
    counts = manifest["optimizer"]["counts"]
    assert (counts["no_source_state"], counts["rescaled"], counts["moved_ln2"]) == (0, 8, 4)


def test_tool_refuses_and_leaves_nothing(tmp_path: Path) -> None:
    from scripts.grow_checkpoint import grow_checkpoint, main

    _tool(tmp_path)
    with pytest.raises(grow.GrowError, match="exists"):
        _tool(tmp_path)
    _spec_file(tmp_path / "t3.json", num_layers=3)
    with pytest.raises(grow.GrowError, match="architecture is not"):  # a consistent spec pair, not the checkpoint's
        grow_checkpoint(source_checkpoint=tmp_path / "src.pt", source_spec=_spec_file(tmp_path / "w.json", ffn_mult=2.0),
                        target_spec=_spec_file(tmp_path / "t3w.json", num_layers=3, ffn_mult=2.0), insert_after=[1],
                        seed=1, rows=tmp_path / "rows.npz", out_dir=tmp_path / "other")
    assert not (tmp_path / "other").exists()
    assert not (tmp_path / "other.partial").exists()
    assert main(["--source-checkpoint", str(tmp_path / "src.pt"), "--source-spec", str(tmp_path / "s.json"),
                 "--target-spec", str(tmp_path / "t3.json"), "--insert-after", "-1", "--seed", "1",
                 "--rows", str(tmp_path / "rows.npz"), "--out-dir", str(tmp_path / "other")]) == 2
    assert not (tmp_path / "other").exists()


def test_tool_refuses_non_adam_state() -> None:
    plan = grow.plan_growth(1, [0])
    opt = {"state": {0: {"step": torch.tensor(1.0), "momentum_buffer": torch.zeros(1)}},
           "param_groups": [{"params": [0], "lr": 1e-3}]}
    with pytest.raises(grow.GrowError, match="Adam-family"):
        grow.grow_optimizer_state(opt, ["a"], ["a"], [1], plan, 1.0, {"a": (1,)})


def test_the_loop_trains_a_grown_checkpoint_at_generation_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end on CPU: a grown toy checkpoint enters ``simple_rl_loop.py run --init-checkpoint ...
    --init-optimizer-state checkpoint --warmup-steps 0``; generation 1 collects with it and trains it, its old
    parameters' moments come from the checkpoint, and the held-out loss falls."""
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _argv, _setup

    out, _ = _tool(tmp_path)
    openings, model_config = _setup(tmp_path, monkeypatch)
    argv = _argv(tmp_path / "run", openings, model_config)
    argv[argv.index("--generations") + 1] = "1"
    i = argv.index("--random-init")
    argv[i:i + 1] = ["--init-checkpoint", str(out / "model.pt")]
    del argv[argv.index("--model-config"):argv.index("--model-config") + 2]
    assert simple_rl_loop.main([*argv, "--init-optimizer-state", "checkpoint", "--warmup-steps", "0"]) == 0
    summary = json.loads((tmp_path / "run" / "gen_0001" / "train" / "metrics.json").read_text())["summary"]
    init = summary["optimizer_from_init_checkpoint"]
    assert init is not None
    assert init["state_step_max"] == 2
    trained = torch.load(tmp_path / "run" / "gen_0001" / "train" / "model.pt", map_location="cpu", weights_only=True)
    assert trained["arch"]["num_layers"] == 4
    assert float(trained["model"]["blocks.1.out_proj.weight"].abs().max()) > 0  # the new block trained
    before, after = summary["heldout_before"], summary["heldout_after"]
    assert after["policy_ce"] + after["value_nll"] < before["policy_ce"] + before["value_nll"], (before, after)
