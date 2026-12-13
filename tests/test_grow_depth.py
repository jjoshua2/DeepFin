"""Function-preserving depth growth (chess_anti_engine/model/grow.py, scripts/grow_checkpoint.py).

The nets here are the scratch loop's architecture family (``S256X8``'s switches: deepnorm, per-layer Smolgen with
a shared generator, per-layer-per-head Smolgen scale, relation basis, split QKV, linear policy embedding, coupled
categorical head) at toy width, with every LayerNorm gamma/beta, bias and per-layer scale perturbed away from its
init: on a freshly built net the LayerNorm move would be invisible (identity affines everywhere).
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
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


def test_a_nan_output_is_never_a_small_difference() -> None:
    """``max(0.0, nan)`` is 0.0: a NaN head must still read as the worst difference, not as agreement."""
    cfg = _cfg(TOY)
    src = _perturbed(cfg)
    bad = _perturbed(cfg)
    with torch.no_grad():
        bad.value_wdl.net[-1].bias.fill_(float("nan"))
    diff = grow.max_output_difference(src, bad, _x(), batch=16)
    assert diff["wdl"] != diff["wdl"]  # NaN survives every batch
    assert grow.worst(diff) == float("inf")
    assert grow.worst({"a": float("inf")}) == float("inf")


def test_non_finite_source_weights_or_moments_are_refused() -> None:
    cfg = _cfg(TOY)
    src = _perturbed(cfg)
    plan = grow.plan_growth(2, [1])
    tgt = grow.build_fresh(dataclasses.replace(cfg, num_layers=3), 0)
    for bad in (float("nan"), float("inf")):
        state = {k: v.clone() for k, v in src.state_dict().items()}
        state["blocks.0.ffn.0.weight"][0, 0] = bad
        with pytest.raises(grow.GrowError, match="non-finite"):
            grow.grow_model_state(state, src, tgt, plan)
        opt = {"state": {0: {"step": torch.tensor(1.0), "exp_avg": torch.tensor([bad]),
                             "exp_avg_sq": torch.ones(1)}}, "param_groups": [{"params": [0], "lr": 1e-3}]}
        with pytest.raises(grow.GrowError, match="non-finite"):
            grow.grow_optimizer_state(opt, ["a"], ["a"], [1], plan, 1.0, {"a": (1,)})


# ---------------------------------------------------------------------------------------------------------------------
# the checkpoint tool and the loop's --init-optimizer-state checkpoint route
# ---------------------------------------------------------------------------------------------------------------------

def _spec_file(path: Path, **over: Any) -> Path:
    path.write_text(json.dumps({**TOY, **over}))
    return path


def _rows(path: Path) -> Path:
    np.savez(path, x=_x(40).numpy().astype(np.float16))
    return path


#: The scratch main line's train options (launch_scratch_* strings), at toy scale.
MAINLINE_TRAIN = ["--grad-clip", "zclip", "--value-head-lr-mult", "0.25", "--w-wdl", "0.25",
                  "--weight-average", "ema", "--weight-average-decay", "0.996"]


def _loop_argv(run: Path, openings: Path, spec: Path, *, games: int) -> list[str]:
    from tests.test_simple_rl_resume import _argv

    argv = _argv(run, openings, spec)
    argv[argv.index("--generations") + 1] = "1"
    argv[argv.index("--games") + 1] = str(games)
    argv[argv.index("--batch-size") + 1] = "4"
    return [*argv, *MAINLINE_TRAIN]


@pytest.fixture(scope="module")
def mainline(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """A toy source trained BY THE LOOP with the main line's options (zclip past its 25-step warmup, value-head LR
    x0.25, w_wdl 0.25, the carried EMA 0.996), so its average differs from its raw weights."""
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _setup

    tmp = tmp_path_factory.mktemp("mainline")
    spec = _spec_file(tmp / "s.json")
    with pytest.MonkeyPatch.context() as mp:
        openings, _ = _setup(tmp, mp)
        assert simple_rl_loop.main(_loop_argv(tmp / "run", openings, spec, games=8)) == 0
    train = tmp / "run" / "gen_0001" / "train"
    raw = torch.load(train / "model.pt", map_location="cpu", weights_only=True)
    assert raw["zclip"]["initialized"], raw["zclip"]  # past zclip's warmup: a real EMA to carry
    assert raw["grad_clip_mode"] == "zclip"
    return {"raw": train / "model.pt", "avg": train / "model_avg.pt", "spec": spec, "openings": openings,
            "rows": _rows(tmp / "rows.npz")}


def _tool(m: dict[str, Path], out: Path, *, positions: tuple[int, ...] = (0, 1), raw: Path | None = None,
          avg: Path | None = None) -> dict:
    from scripts.grow_checkpoint import grow_checkpoint

    target = _spec_file(out.parent / f"{out.name}_t.json", num_layers=2 + len(positions))
    return grow_checkpoint(source_checkpoint=raw or m["raw"], source_spec=m["spec"], target_spec=target,
                           insert_after=list(positions), seed=11, rows=m["rows"], out_dir=out,
                           source_average=avg or m["avg"])


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _outputs(path: Path) -> dict[str, torch.Tensor]:
    from chess_anti_engine.uci.model_loader import load_model_from_checkpoint

    with torch.no_grad():
        return load_model_from_checkpoint(path, device="cpu").eval()(_x(40))


def test_tool_writes_a_checkpoint_the_loop_init_route_accepts(mainline: dict[str, Path], tmp_path: Path) -> None:
    """``init_optimizer_from_checkpoint`` is the function the loop pin 4acb64300 calls at generation 1; it (with
    check_init_optimizer_source, load_weights, _resolve_group_diff, build_trainer) is byte-identical at that pin and
    on main, so main's copy is the pin's."""
    from chess_anti_engine.simple_rl.learn import TrainSettings, build_trainer, init_optimizer_from_checkpoint

    out = tmp_path / "grown"
    manifest = _tool(mainline, out)
    assert sorted(p.name for p in out.iterdir()) == ["manifest.json", "model.pt", "model_avg.pt"]
    # The manifest hashes ARE the written files'.
    assert manifest["target"]["checkpoint_sha256"] == _sha(out / "model.pt")
    assert manifest["target"]["average_sha256"] == _sha(out / "model_avg.pt")
    assert manifest["source"]["checkpoint_sha256"] == _sha(mainline["raw"])
    for part in ("written_raw", "written_average"):
        assert grow.worst(manifest[part]["max_abs_difference_fp32"]) <= 5e-4
        assert grow.worst(manifest[part]["max_abs_difference_fp64_eps0_regrow"]) <= 1e-9
        assert manifest[part]["max_relative_tensor_deviation"] <= 1e-6
    # The average is the AVERAGE grown: it computes the source average's function, not the raw net's.
    src_raw, src_avg = _outputs(mainline["raw"]), _outputs(mainline["avg"])
    got_raw, got_avg = _outputs(out / "model.pt"), _outputs(out / "model_avg.pt")
    assert float((src_raw["wdl"] - src_avg["wdl"]).abs().max()) > 1e-3  # the fixture's two nets differ
    for key in src_raw:
        assert float((got_avg[key] - src_avg[key]).abs().max()) <= 5e-4, key
        assert float((got_raw[key] - src_raw[key]).abs().max()) <= 5e-4, key
    avg_payload = torch.load(out / "model_avg.pt", map_location="cpu", weights_only=True)
    tied = [t for n, t in avg_payload["model"].items() if grow._GEN_WEIGHT_RE.match(n)]
    assert len(tied) == 4
    assert len({t.untyped_storage().data_ptr() for t in tied}) == 1  # saved once

    src = torch.load(mainline["raw"], map_location="cpu", weights_only=True)
    payload = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    assert payload["zclip"] == src["zclip"]  # the source's adaptive clip state, carried
    assert payload["arch"]["num_layers"] == 4
    assert manifest["target"]["unique_params"] == manifest["target"]["fresh_target_spec_unique_params"]
    steps = [int(st["step"]) for st in src["opt"]["state"].values()]
    written = manifest["optimizer"]["written"]
    assert (written["state_step_min"], written["state_step_max"]) == (min(steps), max(steps))
    assert written["zclip_state_restored"] is True
    want = TrainSettings(device="cpu", lr=1e-3, grad_clip="zclip", init_optimizer_state="checkpoint", warmup_steps=0)
    info = init_optimizer_from_checkpoint(build_trainer(_cfg(TOY, num_layers=4), want, log_dir=None),
                                          out / "model.pt", want)  # the loop's flags, without adopting groups
    assert info["state_step_max"] == max(steps)
    assert info["zclip_state_restored"] is True

    # Slot by slot, against the source's moments.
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
    assert (counts["rescaled"], counts["moved_ln2"]) == (8, 4)


def _corrupt_file(path: Path, edit: Any) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    edit(payload)
    torch.save(payload, path)


def _shift_value_head(payload: dict) -> None:
    payload["model"]["value_wdl.net.2.bias"] = payload["model"]["value_wdl.net.2.bias"] + 1e-2


def _drop_zclip(payload: dict) -> None:
    payload.pop("zclip")


def _alter_zclip(payload: dict) -> None:
    payload["zclip"] = {**payload["zclip"], "mean": float(payload["zclip"]["mean"]) * 2.0}


def _alter_group(payload: dict) -> None:
    payload["opt"]["param_groups"][0]["weight_decay"] = 0.123


def _state_on_a_new_slot(payload: dict) -> None:
    """Gives the new block's q_proj (positions (0, 1): block 1 is new) a copy of old block 0's q_proj state."""
    names, state = payload["opt_param_names"], payload["opt"]["state"]
    old = state[names.index("blocks.0.q_proj.weight")]
    state[names.index("blocks.1.q_proj.weight")] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in old.items()}


def _shifted_loader(real: Any) -> Any:
    """The loop's loader returning a net that differs in function from the file (in-memory objects untouched)."""
    def load(*a: Any, **kw: Any) -> Any:
        model = real(*a, **kw)
        with torch.no_grad():
            model.value_wdl.net[2].bias.add_(1e-3)
        return model
    return load


def _defect_write_raw(edit: Any) -> Any:
    from scripts import grow_checkpoint as gc

    real = gc.write_raw

    def write(trainer: Any, path: Path) -> None:
        real(trainer, path)
        _corrupt_file(path, edit)
    return write


def _swap_average(real: Any) -> Any:
    """Writes the RAW grown net's tensors as the average (the file a wrong wiring would produce)."""
    def write(_state: dict, cfg: Any, path: Path) -> None:
        real(torch.load(path.parent / "model.pt", map_location="cpu", weights_only=True)["model"], cfg, path)
    return write


def _bad_rescale(real: Any) -> Any:
    def wrapped(*a: Any, **kw: Any) -> Any:
        sd, report = real(*a, **kw)
        slot = next(iter(report["rescaled"]))
        names = a[2]
        sd["state"][names.index(slot)]["exp_avg_sq"] = sd["state"][names.index(slot)]["exp_avg_sq"] * a[5]
        return sd, report
    return wrapped


@pytest.mark.parametrize(("defect", "match"), [
    ("raw_tensor", "deviates from the fp64 re-derivation"),
    ("swapped_average", "the grown average"),
    ("dropped_zclip", "zclip"),
    ("optimizer_rescale", "written optimizer slot"),
    ("loop_refuses", "the loop's acceptance refused"),
    ("altered_zclip", "zclip state .* is not the source's"),
    ("altered_group", "group hyperparameters are not the source's"),
    ("state_on_new_slot", "a new parameter must have none"),
    ("loader_differs", r"the grown net differs from the source beyond 0\.0005 \(fp32\)"),
])
def test_tool_refuses_a_defect_in_what_it_wrote(mainline: dict[str, Path], tmp_path: Path,
                                                monkeypatch: pytest.MonkeyPatch, defect: str, match: str) -> None:
    """The read-back checks REFUSE: a corrupted weight, the raw net written as the average, a dropped or altered
    zclip state, altered group hyperparameters, a wrong optimizer rescale, optimizer state on a new
    parameter, a written file the loop's loader reads as another function (the fp32 gate on the read-back file), a file the loop's own init route refuses -- each removes the output."""
    from scripts import grow_checkpoint as gc

    if defect == "raw_tensor":
        monkeypatch.setattr(gc, "write_raw", _defect_write_raw(_shift_value_head))
    elif defect == "swapped_average":
        monkeypatch.setattr(gc, "write_average", _swap_average(gc.write_average))
    elif defect == "dropped_zclip":
        monkeypatch.setattr(gc, "write_raw", _defect_write_raw(_drop_zclip))
    elif defect == "altered_zclip":
        monkeypatch.setattr(gc, "write_raw", _defect_write_raw(_alter_zclip))
    elif defect == "altered_group":
        monkeypatch.setattr(gc, "write_raw", _defect_write_raw(_alter_group))
    elif defect == "state_on_new_slot":
        monkeypatch.setattr(gc, "write_raw", _defect_write_raw(_state_on_a_new_slot))
    elif defect == "loader_differs":
        from chess_anti_engine.uci import model_loader

        monkeypatch.setattr(model_loader, "load_model_from_checkpoint",
                            _shifted_loader(model_loader.load_model_from_checkpoint))
    elif defect == "loop_refuses":
        from chess_anti_engine.simple_rl import learn

        def refuse(*_a: Any, **_kw: Any) -> Any:
            raise grow.GrowError("the loop's acceptance refused")
        monkeypatch.setattr(learn, "init_optimizer_from_checkpoint", refuse)
    else:
        monkeypatch.setattr(grow, "grow_optimizer_state", _bad_rescale(grow.grow_optimizer_state))
    with pytest.raises(grow.GrowError, match=match):
        _tool(mainline, tmp_path / "grown")
    assert not (tmp_path / "grown").exists()
    assert not (tmp_path / "grown.partial").exists()


def test_each_function_gate_refuses_on_every_head(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gates themselves: a 1e-3 shift in the VALUE head alone fails the fp32 gate (5e-4); a 1e-7 construction
    defect, invisible to the fp32 gate, fails the fp64 regrow gate (1e-9); a NaN head fails both."""
    from scripts.grow_checkpoint import check_function

    cfg = _cfg(TOY)
    src = _perturbed(cfg)
    grown, _ = _grow(src, cfg, (0, 1), seed=11)
    plan, tgt_cfg = grow.plan_growth(2, [0, 1]), _cfg(TOY, num_layers=4)
    diff, exact = check_function(src, grown, _x(), "ok", plan=plan, tgt_cfg=tgt_cfg, seed=11)
    assert grow.worst(exact) <= 1e-12
    assert grow.worst(diff) <= 1e-4

    shifted = copy.deepcopy(grown)
    with torch.no_grad():
        shifted.value_wdl.net[2].bias.add_(1e-3)
    with pytest.raises(grow.GrowError, match=r"differs from the source beyond 0\.0005"):
        check_function(src, shifted, _x(), "shifted", plan=plan, tgt_cfg=tgt_cfg, seed=11)
    nan = copy.deepcopy(grown)
    with torch.no_grad():
        nan.value_wdl.net[2].bias.fill_(float("nan"))
    with pytest.raises(grow.GrowError, match="differs from the source"):
        check_function(src, nan, _x(), "nan", plan=plan, tgt_cfg=tgt_cfg, seed=11)

    real = grow.grow_model_state

    def slightly_wrong(*a: Any, **kw: Any) -> Any:
        state, report = real(*a, **kw)
        state["value_wdl.net.2.weight"] = state["value_wdl.net.2.weight"] + 1e-7
        return state, report
    monkeypatch.setattr(grow, "grow_model_state", slightly_wrong)
    with pytest.raises(grow.GrowError, match=r"fp64, LayerNorm eps 0"):
        check_function(src, grown, _x(), "defect", plan=plan, tgt_cfg=tgt_cfg, seed=11)


def test_tool_refuses_inputs(mainline: dict[str, Path], tmp_path: Path) -> None:
    from scripts.grow_checkpoint import grow_checkpoint, main

    _tool(mainline, tmp_path / "grown")
    with pytest.raises(grow.GrowError, match="exists"):
        _tool(mainline, tmp_path / "grown")
    kw: dict[str, Any] = {"source_checkpoint": mainline["raw"], "insert_after": [1], "seed": 1,
                          "rows": mainline["rows"], "out_dir": tmp_path / "other"}
    with pytest.raises(grow.GrowError, match="architecture is not"):  # a consistent spec pair, not the checkpoint's
        grow_checkpoint(source_spec=_spec_file(tmp_path / "w.json", ffn_mult=2.0),
                        target_spec=_spec_file(tmp_path / "t3w.json", num_layers=3, ffn_mult=2.0), **kw)
    t3 = _spec_file(tmp_path / "t3.json", num_layers=3)
    # An average of another architecture.
    other = tmp_path / "other_avg.pt"
    payload = torch.load(mainline["avg"], map_location="cpu", weights_only=True)
    torch.save({"model": payload["model"], "arch": {**payload["arch"], "smolgen_bias_norm": "none"}}, other)
    with pytest.raises(grow.GrowError, match=r"other_avg\.pt's architecture is not"):
        grow_checkpoint(source_spec=mainline["spec"], target_spec=t3, source_average=other, **kw)
    # Non-finite source weights; non-finite source moments.
    for name, edit in (("nan_w.pt", lambda p: p["model"]["blocks.0.ffn.0.weight"].__setitem__((0, 0), float("nan"))),
                       ("inf_m.pt", lambda p: next(iter(p["opt"]["state"].values()))["exp_avg"].view(-1).__setitem__(
                           0, float("inf")))):
        bad = tmp_path / name
        payload = torch.load(mainline["raw"], map_location="cpu", weights_only=True)
        edit(payload)
        torch.save(payload, bad)
        bad_kw: dict[str, Any] = {**kw, "source_checkpoint": bad}
        with pytest.raises(grow.GrowError, match="non-finite"):
            grow_checkpoint(source_spec=mainline["spec"], target_spec=t3, **bad_kw)
    with pytest.raises(grow.GrowError, match="at least 1"):
        grow_checkpoint(source_spec=mainline["spec"], target_spec=t3, max_rows=-3, **kw)
    assert not (tmp_path / "other").exists()
    assert not (tmp_path / "other.partial").exists()
    base = ["--source-checkpoint", str(mainline["raw"]), "--source-spec", str(mainline["spec"]),
            "--target-spec", str(t3), "--seed", "1", "--rows", str(mainline["rows"]), "--out-dir", str(tmp_path / "o")]
    assert main([*base, "--insert-after", "-1"]) == 2
    assert main([*base, "--insert-after", "1", "--max-rows", "0"]) == 2
    assert not (tmp_path / "o").exists()


def test_tool_refuses_non_adam_state() -> None:
    plan = grow.plan_growth(1, [0])
    opt = {"state": {0: {"step": torch.tensor(1.0), "momentum_buffer": torch.zeros(1)}},
           "param_groups": [{"params": [0], "lr": 1e-3}]}
    with pytest.raises(grow.GrowError, match="Adam-family"):
        grow.grow_optimizer_state(opt, ["a"], ["a"], [1], plan, 1.0, {"a": (1,)})


def test_non_default_group_hyperparameters_are_carried_and_extra_keys_listed(
        mainline: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A source whose groups carry a non-default weight decay grows (the groups are copied verbatim and the loop's
    acceptance adopts them), and a key the tool does not carry is listed, never silently dropped."""
    src = torch.load(mainline["raw"], map_location="cpu", weights_only=True)
    for g in src["opt"]["param_groups"]:
        if g["weight_decay"] > 0:
            g["weight_decay"] = 3e-4
    src["some_future_key"] = {"x": 1}
    custom = tmp_path / "custom.pt"
    torch.save(src, custom)
    manifest = _tool(mainline, tmp_path / "grown", raw=custom)
    written = torch.load(tmp_path / "grown" / "model.pt", map_location="cpu", weights_only=True)
    assert sorted(g["weight_decay"] for g in written["opt"]["param_groups"]) == [0.0, 3e-4]
    assert manifest["dropped_source_keys"]["dropped"] == ["some_future_key"]
    assert "scheduler" in manifest["dropped_source_keys"]["replaced_by_the_grown_trainer"]
    assert "some_future_key" in capsys.readouterr().err


def test_the_loop_trains_a_grown_checkpoint_at_generation_one(mainline: dict[str, Path], tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end on CPU: a source trained by the loop with the main line's options is grown and enters
    ``simple_rl_loop.py run --init-checkpoint ... --init-optimizer-state checkpoint --warmup-steps 0`` with the same
    options; generation 1 collects with it and trains it, its old parameters' moments come from the checkpoint,
    zclip is restored, the value-head LR multiplier and the EMA run, and old and new blocks both move."""
    from scripts import simple_rl_loop
    from tests.test_simple_rl_resume import _setup

    _tool(mainline, tmp_path / "grown")
    openings, _ = _setup(tmp_path, monkeypatch)
    argv = _loop_argv(tmp_path / "run", openings, mainline["spec"], games=8)
    argv[argv.index("--holdout-frac") + 1] = "0.5"  # game ids are hashed: hold out enough of 8 games to measure
    i = argv.index("--random-init")
    argv[i:i + 1] = ["--init-checkpoint", str(tmp_path / "grown" / "model.pt")]
    del argv[argv.index("--model-config"):argv.index("--model-config") + 2]
    assert simple_rl_loop.main([*argv, "--init-optimizer-state", "checkpoint", "--warmup-steps", "0"]) == 0
    train = tmp_path / "run" / "gen_0001" / "train"
    summary = json.loads((train / "metrics.json").read_text())["summary"]
    init = summary["optimizer_from_init_checkpoint"]
    src_steps = [int(st["step"]) for st in torch.load(mainline["raw"], map_location="cpu",
                                                     weights_only=True)["opt"]["state"].values()]
    assert init is not None
    assert init["state_step_max"] == max(src_steps)
    assert init["zclip_state_restored"] is True
    trained = torch.load(train / "model.pt", map_location="cpu", weights_only=True)
    assert trained["arch"]["num_layers"] == 4
    assert float(trained["model"]["blocks.1.out_proj.weight"].abs().max()) > 0  # the new block trained
    assert (train / "model_avg.pt").is_file()  # the EMA ran
    # Every loss is finite and the held-out read moved; whether 8 toy draws lower a 58-row held-out loss is noise
    # (test_new_blocks_train_from_step_one shows the grown net's loss falls on a fixed batch).
    assert all(math.isfinite(v) for v in summary["losses"].values()), summary["losses"]
    before, after = summary["heldout_before"], summary["heldout_after"]
    assert before["rows"] > 0, before
    assert math.isfinite(after["policy_ce"]), after
    assert after["policy_ce"] != before["policy_ce"], (before, after)
    grown = torch.load(tmp_path / "grown" / "model.pt", map_location="cpu", weights_only=True)["model"]
    # Old and new blocks both train, including the new block's upstream tensors and its new Smolgen, which first
    # receive gradient at the second update (out_proj alone gets gradient at step 0 even if they were dead).
    for name in ("blocks.0.q_proj.weight", "blocks.1.out_proj.weight", "blocks.1.q_proj.weight",
                 "layer_smolgens.1.dense1.weight"):
        assert not torch.equal(trained["model"][name], grown[name]), name
